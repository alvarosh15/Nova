//! JPEG 2000 Part 1, ITU-T T.800, for ISO 32000-1 §7.4.9.
//! JP2 metadata and the raw codestream share the same bounded decoding path.
use crate::{NovaResult, invalid, limit};
use markers::{Component, Grid, Rect, Tile};

mod boxes;
mod markers;
mod packet;
#[cfg(test)]
mod tests;
mod tier1;
mod wavelet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JpxColorSpace {
    Gray,
    Rgb,
    Srgb,
    Sycc,
    Cmyk,
    Unknown,
}

/// Interleaved 8-bit channels in row-major order, including any opacity channels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedJpx {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    pub bits_per_component: u8,
    pub color_space: JpxColorSpace,
    pub data: Vec<u8>,
}

/// Decode a raw Part 1 codestream or a single JP2 image. The output cap
/// applies to expanded 8-bit pixels, including palette and opacity channels.
/// Temporary storage, tile count, code-blocks and work have independent caps.
pub fn decode_jpx_image(input: &[u8], max_output: usize) -> NovaResult<DecodedJpx> {
    decode(input, max_output, u64::MAX, usize::MAX)
}

/// Decode at the coarsest JPEG 2000 resolution meeting both minima.
/// A zero minimum requests full resolution. The limit covers returned
/// samples and decoder workspace, including the full-grid packet headers.
/// The source grid, block count and work have independent hard caps.
pub fn decode_jpx_image_scaled(
    data: &[u8],
    max_output: usize,
    min_width: usize,
    min_height: usize,
) -> NovaResult<DecodedJpx> {
    decode_with_mapping(
        data,
        max_output,
        u64::MAX,
        max_output,
        false,
        (min_width, min_height),
    )
}

/// Decode a JPX image for a PDF /Indexed colour space (ISO 32000-1 §7.4.9).
/// Return one byte per index, without scaling sub-byte samples or applying
/// the JP2 palette. The PDF lookup table supplies the actual colours.
/// Use [`decode_jpx_image`] when the PDF does not specify /Indexed.
pub fn decode_jpx_indexed(input: &[u8], max_output: usize) -> NovaResult<DecodedJpx> {
    decode_with_mapping(input, max_output, u64::MAX, usize::MAX, true, (0, 0))
}

/// Return the interleaved samples from [`decode_jpx_image`].
pub fn decode_jpx(input: &[u8], max_output: usize) -> NovaResult<Vec<u8>> {
    Ok(decode_jpx_image(input, max_output)?.data)
}

const MAX_COMPONENTS: usize = 16;
const MAX_TILES: usize = 4096;
const MAX_BLOCKS: u64 = 262_144;
const MAX_PACKETS: u64 = 4_194_304;
// A code-block contains at most 4096 samples. Also cap the expanded
// geometry even if a component is subsampled or omitted by a JP2 mapping.
const MAX_SOURCE_SAMPLES: u64 = MAX_BLOCKS * 4096;
const MAX_MEMORY: usize = 1024 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> NovaResult<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| invalid("short JPX data"))?;
        self.0 = tail;
        Ok(head)
    }
    fn byte(&mut self) -> NovaResult<u8> {
        Ok(self.take(1)?[0])
    }
    fn short(&mut self) -> NovaResult<u16> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }
    fn word(&mut self) -> NovaResult<u32> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn done(self) -> NovaResult<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(invalid("unexpected trailing JPX data"))
        }
    }
}

fn filled<T: Clone>(n: usize, value: T) -> NovaResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| limit())?;
    out.resize(n, value);
    Ok(out)
}

struct Limits {
    memory: usize,
    blocks: u64,
    packets: u64,
    visits: u64,
    operations: u64,
}
impl Limits {
    fn charge(&mut self, bytes: usize) -> NovaResult<()> {
        self.memory = self.memory.checked_sub(bytes).ok_or_else(limit)?;
        Ok(())
    }
    fn work(&mut self, count: u64) -> NovaResult<()> {
        self.operations = self.operations.checked_sub(count).ok_or_else(limit)?;
        Ok(())
    }
}

pub(crate) fn decode(
    input: &[u8],
    max: usize,
    pixels: u64,
    memory: usize,
) -> NovaResult<DecodedJpx> {
    decode_with_mapping(input, max, pixels, memory, false, (0, 0))
}

fn decode_with_mapping(
    input: &[u8],
    max: usize,
    pixels: u64,
    memory: usize,
    indexed: bool,
    minimum: (usize, usize),
) -> NovaResult<DecodedJpx> {
    let mut limits = Limits {
        memory: memory.min(MAX_MEMORY),
        blocks: MAX_BLOCKS,
        packets: MAX_PACKETS,
        visits: 32_000_000,
        operations: 2_000_000_000,
    };
    let (stream, mut mapping) = boxes::parse(input, &mut limits)?;
    let mut stream = Reader(stream);
    let mut grid = markers::size(&mut stream)?;
    let explicit_mapping = !mapping.channels.is_empty();
    if indexed {
        mapping.use_pdf_palette(&grid)?;
    } else {
        mapping.validate(&grid)?;
    }
    let area = grid.image.area();
    let channels = mapping.channels.len();
    // Bound the source grid independently of the output. This also
    // bounds full-resolution offsets used while parsing the packet headers.
    let components = grid.components.len().max(channels);
    let full = explicit_mapping || minimum.0 == 0 || minimum.1 == 0;
    if area > pixels
        || area > MAX_SOURCE_SAMPLES / components as u64
        || (full && area > (max / components) as u64)
    {
        return Err(limit());
    }
    let mut tiles = markers::headers(stream, &grid, &mut limits)?;
    let reduce = if explicit_mapping {
        0
    } else {
        reduction(grid.image, &tiles, minimum)
    };
    let factor = 1u64 << reduce;
    grid.image = grid.image.scale(factor, factor);
    let output = grid.image.area() as usize;
    if output > max / components {
        return Err(limit());
    }
    limits.charge(output * channels)?;
    // Count aligned partitions across *all* tiles before materializing any
    // precincts, code-blocks, wavelet planes or output samples.
    for tile in &tiles {
        packet::preflight(tile, reduce, &mut limits)?;
    }
    let mut data = filled(output * channels, 0u8)?;
    let threads = if tiles.len() > 1 && area >= 131072 {
        nova_core::pool::default_threads().min(8)
    } else {
        1
    };
    let mut remaining = tiles.as_mut_slice();
    while !remaining.is_empty() {
        let available = limits.memory;
        if threads > 1 && remaining.len() > 1 {
            let count = lift_tiles(
                remaining,
                reduce,
                threads,
                &mut limits,
                &mapping,
                &grid,
                &mut data,
            )?;
            if count > 0 {
                remaining = &mut remaining[count..];
                continue;
            }
        }
        let (tile, rest) = remaining.split_first_mut().ok_or_else(limit)?;
        remaining = rest;
        let prepared = packet::prepare(tile, reduce, &mut limits)?;
        if packet::separate_planes(tile, 0) {
            packet::reconstruct_separately(tile, prepared, |i, plane| {
                mapping.write_plane(grid.image, tile, i, plane, &mut data);
            })?;
            limits.memory = available;
            continue;
        }
        let mut planes = packet::reconstruct(tile, prepared, Some(&mut limits))?;
        // Each component needs one lifting row or column. Packet
        // scratch has been released, and independent planes can run
        // concurrently when their combined scratch fits.
        let scratch = tile
            .components
            .iter()
            .map(|c| c.bounds.width().max(c.bounds.height()) as u64 * 8)
            .sum::<u64>();
        if tile.bounds.area() >= 32768 && planes.len() > 1 && scratch <= limits.memory as u64 {
            let errors: [std::sync::OnceLock<NovaResult<()>>; MAX_COMPONENTS] =
                std::array::from_fn(|_| std::sync::OnceLock::new());
            nova_core::pool::par_chunks_mut(
                &mut planes,
                1,
                nova_core::pool::default_threads().min(4),
                |i, p| {
                    errors[i].get_or_init(|| wavelet::inverse(&mut p[0], &tile.components[i]));
                },
            );
            for result in errors.into_iter().take(planes.len()) {
                result.into_inner().ok_or_else(limit)??;
            }
        } else {
            for (plane, component) in planes.iter_mut().zip(&tile.components) {
                wavelet::inverse(plane, component)?;
            }
        }
        if tile.mct {
            wavelet::inverse_color(&mut planes, tile.components[0].coding.reversible);
        }
        mapping.write(grid.image, tile, &planes, &mut data);
        limits.memory = available;
    }
    let color_space = mapping.finish(&mut data);
    Ok(DecodedJpx {
        width: grid.image.width() as u32,
        height: grid.image.height() as u32,
        components: channels as u8,
        bits_per_component: 8,
        color_space,
        data,
    })
}

fn reduction(image: Rect, tiles: &[Tile<'_>], (w, h): (usize, usize)) -> u8 {
    if w == 0 || h == 0 {
        return 0;
    }
    let levels = tiles[0].components[0].coding.levels;
    if tiles
        .iter()
        .flat_map(|t| &t.components)
        .any(|c| c.source.dx != 1 || c.source.dy != 1 || c.coding.levels != levels)
    {
        return 0;
    }
    // Annex B rounds absolute endpoints separately. At an unaligned
    // image origin only use levels that still cover the requested grid.
    (1..=levels)
        .rev()
        .find(|&r| {
            let factor = 1u64 << r;
            let rect = image.scale(factor, factor);
            rect.width() >= w
                && rect.height() >= h
                && rect.width() as u64 == (image.width() as u64).div_ceil(factor)
                && rect.height() as u64 == (image.height() as u64).div_ceil(factor)
        })
        .unwrap_or(0)
}

// Charge packets and all Tier-1 work in order, then reconstruct whole
// tiles concurrently without nested thread pools or block result copies.
// Preserve the original write order for subsampled grids.
fn lift_tiles(
    tiles: &mut [Tile<'_>],
    reduce: u8,
    threads: usize,
    limits: &mut Limits,
    mapping: &boxes::Mapping,
    grid: &Grid,
    data: &mut [u8],
) -> NovaResult<usize> {
    let available = limits.memory;
    let mut space = available;
    // Include clipped edge tiles in the same queue. A few rows of
    // tiles let workers balance sparse and densely coded regions.
    let mut allowances = [0; 64];
    let packed = grid.components.iter().all(|c| c.dx == 1 && c.dy == 1);
    let channels = mapping.channels.len();
    let mut batch = 0;
    for (slot, tile) in allowances.iter_mut().zip(tiles.iter()).take(threads * 8) {
        let Some(bytes) = packet::batch_bytes(tile, reduce) else {
            break;
        };
        let pixels = if packed {
            let factor = 1u64 << reduce;
            tile.bounds.scale(factor, factor).area() as usize * channels
        } else {
            0
        };
        let Some(left) = space.checked_sub(bytes).and_then(|n| n.checked_sub(pixels)) else {
            break;
        };
        *slot = bytes;
        space = left;
        batch += 1;
    }
    if batch < 2 {
        return Ok(0);
    }
    let group = &mut tiles[..batch];
    let mut jobs = Vec::with_capacity(batch);
    for (i, tile) in group.iter_mut().enumerate() {
        limits.memory = allowances[i];
        let prepared = packet::prepare(tile, reduce, limits);
        let failed = prepared.is_err();
        jobs.push(std::sync::Mutex::new((Some(prepared), None)));
        // Preserve the first error in tile order, including a Tier-1
        // failure preceding a malformed packet in a later tile.
        if failed {
            break;
        }
    }
    enum Output {
        Pixels(Vec<u8>),
        Planes(Vec<Vec<f64>>),
    }
    nova_core::pool::par_for_range(jobs.len(), threads, |i| {
        let tile = &group[i];
        let mut job = jobs[i].lock().unwrap_or_else(|e| e.into_inner());
        let (prepared, result) = &mut *job;
        *result = Some((|| -> NovaResult<_> {
            let mut planes = packet::reconstruct(tile, prepared.take().ok_or_else(limit)??, None)?;
            for (plane, component) in planes.iter_mut().zip(&tile.components) {
                wavelet::inverse(plane, component)?;
            }
            if tile.mct {
                wavelet::inverse_color(&mut planes, tile.components[0].coding.reversible);
            }
            if packed {
                let mut pixels = filled(tile.bounds.area() as usize * channels, 0)?;
                mapping.write(tile.bounds, tile, &planes, &mut pixels);
                Ok(Output::Pixels(pixels))
            } else {
                Ok(Output::Planes(planes))
            }
        })());
    });
    for (tile, job) in group.iter().zip(jobs) {
        match job
            .into_inner()
            .map_err(|_| limit())?
            .1
            .ok_or_else(limit)??
        {
            Output::Planes(planes) => mapping.write(grid.image, tile, &planes, data),
            Output::Pixels(pixels) if !pixels.is_empty() => {
                let row = tile.bounds.width() * channels;
                let x = (tile.bounds.x0 - grid.image.x0) as usize;
                let y = (tile.bounds.y0 - grid.image.y0) as usize;
                for (i, src) in pixels.chunks_exact(row).enumerate() {
                    let at = ((y + i) * grid.image.width() + x) * channels;
                    data[at..at + row].copy_from_slice(src);
                }
            }
            Output::Pixels(_) => {}
        }
    }
    limits.memory = available;
    Ok(batch)
}
