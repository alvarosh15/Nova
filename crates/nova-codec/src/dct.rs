//! ISO 32000-1 §7.4.8 and ITU-T T.81, Huffman DCT processes.
//! Coefficients and quantizers stay in transmission (zig-zag) order until IDCT.
use crate::{NovaResult, invalid, limit};
mod entropy;
mod raster;
use entropy::Huffman;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DctParams {
    pub color_transform: Option<i32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedJpeg {
    pub width: u32,
    pub height: u32,
    pub components: u8,
    pub data: Vec<u8>,
}

pub fn decode_dct(input: &[u8], params: &DctParams, max_output: usize) -> NovaResult<Vec<u8>> {
    Ok(decode_dct_image(input, params, max_output)?.data)
}

/// The limit includes the padded coefficient planes plus the interleaved output.
pub fn decode_dct_image(
    input: &[u8],
    params: &DctParams,
    max_output: usize,
) -> NovaResult<DecodedJpeg> {
    decode_dct_image_scaled(input, params, max_output, 0)
}

/// Decode at 1/1, 1/2, 1/4 or 1/8 resolution, rounding dimensions up.
/// Shifts above three select 1/8. Sequential scans use a low-frequency
/// approximation. Progressive or unusual sampling falls back to a box
/// average of full-resolution pixels. Charge the retained coefficients
/// and output, including full-size storage for that fallback.
pub fn decode_dct_image_scaled(
    input: &[u8],
    params: &DctParams,
    max_output: usize,
    scale_shift: u8,
) -> NovaResult<DecodedJpeg> {
    decode_scaled(input, params, max_output, u64::MAX, scale_shift.min(3))
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> NovaResult<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| invalid("truncated JPEG"))?;
        self.0 = tail;
        Ok(head)
    }
    fn byte(&mut self) -> NovaResult<u8> {
        Ok(self.take(1)?[0])
    }
    fn word(&mut self) -> NovaResult<usize> {
        let pair = self.take(2)?;
        Ok(u16::from_be_bytes([pair[0], pair[1]]) as usize)
    }
    fn marker(&mut self) -> NovaResult<u8> {
        if self.byte()? != 0xff {
            return Err(invalid("expected JPEG marker"));
        }
        loop {
            let code = self.byte()?;
            if code != 0xff {
                return Ok(code);
            }
        }
    }
    fn segment(&mut self) -> NovaResult<Self> {
        let n = self
            .word()?
            .checked_sub(2)
            .ok_or_else(|| invalid("invalid JPEG segment length"))?;
        Ok(Self(self.take(n)?))
    }
    fn end(&self) -> NovaResult<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(invalid("extra JPEG segment bytes"))
        }
    }
}

/// Walk the JPEG marker grammar independently of the raster decoder,
/// which may finish as soon as the last sequential MCU is available.
pub(super) fn prefix_len(input: &[u8]) -> NovaResult<usize> {
    let mut r = Reader(input);
    if r.marker()? != 0xd8 {
        return Err(invalid("missing JPEG SOI"));
    }
    let mut entropy = false;
    loop {
        if entropy {
            let n =
                r.0.iter()
                    .position(|&b| b == 0xff)
                    .ok_or_else(|| invalid("missing JPEG EOI"))?;
            r.take(n)?;
        }
        let marker = r.marker()?;
        match marker {
            0x00 | 0xd0..=0xd7 if entropy => continue, // stuffing or restart
            0x01 => continue,                          // standalone TEM
            0xd9 => return Ok(input.len() - r.0.len()),
            0x00 | 0xd0..=0xd8 => return Err(invalid("unexpected JPEG marker")),
            _ => {
                r.segment()?;
                entropy = marker == 0xda;
            }
        }
    }
}

type Block = [i16; 64];
type Quant = [u16; 64];

#[derive(Default)]
struct Tables {
    quant: [Option<Quant>; 4],
    dc: [Option<Huffman>; 4],
    ac: [Option<Huffman>; 4],
    restart: usize,
}

impl Tables {
    fn define(&mut self, marker: u8, mut s: Reader<'_>) -> NovaResult<()> {
        while !s.0.is_empty() {
            let tag = s.byte()?;
            let id = (tag & 15) as usize;
            if id >= 4 || tag >> 4 > 1 {
                return Err(invalid("bad JPEG table selector"));
            }
            if marker == 0xdb {
                let mut table = [0; 64];
                for entry in &mut table {
                    *entry = if tag < 16 {
                        s.byte()? as u16
                    } else {
                        s.word()? as u16
                    };
                    if *entry == 0 {
                        return Err(invalid("zero JPEG quantizer"));
                    }
                }
                self.quant[id] = Some(table);
            } else {
                let tables = if tag < 16 { &mut self.dc } else { &mut self.ac };
                tables[id] = Some(Huffman::read(&mut s)?);
            }
        }
        Ok(())
    }
}

struct Plane {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    quant: Option<Quant>,
    stride: usize,
    block_count: usize,
    blocks: Vec<Block>,
    // Reduced sequential scans keep only the upper-left frequency square.
    reduced: Vec<i16>,
    // Last transmitted low bit for each spectral coefficient.
    low: [Option<u8>; 64],
    // Bitmask of AC spectral indices (1..=63) with any nonzero coefficient in this plane.
    ac_nonzero_mask: u64,
}

struct Frame {
    progressive: bool,
    precision: u8,
    width: usize,
    height: usize,
    max_h: usize,
    max_v: usize,
    mcus_x: usize,
    mcus_y: usize,
    output_len: usize,
    coefficient_budget: usize,
    shift: u8,
    scan_work: u64,
    max_scan_work: u64,
    planes: Vec<Plane>,
}

impl Frame {
    fn read(
        marker: u8,
        mut s: Reader<'_>,
        max: usize,
        pixel_limit: u64,
        shift: u8,
    ) -> NovaResult<Self> {
        let precision = s.byte()?;
        let height = s.word()?;
        let width = s.word()?;
        let count = s.byte()? as usize;
        if !(precision == 8 || (precision == 12 && marker != 0xc0))
            || width == 0
            || height == 0
            || !matches!(count, 1 | 3 | 4)
        {
            return Err(invalid("unsupported JPEG frame parameters"));
        }
        if width as u64 * height as u64 > pixel_limit {
            return Err(limit());
        }
        let mut planes: Vec<Plane> = Vec::with_capacity(count);
        let (mut max_h, mut max_v) = (1, 1);
        for _ in 0..count {
            let id = s.byte()?;
            let sampling = s.byte()? as usize;
            let (h, v) = (sampling >> 4, sampling & 15);
            let tq = s.byte()? as usize;
            if !(1..=4).contains(&h)
                || !(1..=4).contains(&v)
                || tq >= 4
                || planes.iter().any(|p| p.id == id)
            {
                return Err(invalid("invalid JPEG frame component"));
            }
            max_h = max_h.max(h);
            max_v = max_v.max(v);
            planes.push(Plane {
                id,
                h,
                v,
                tq,
                quant: None,
                stride: 0,
                block_count: 0,
                blocks: Vec::new(),
                reduced: Vec::new(),
                low: [None; 64],
                ac_nonzero_mask: 0,
            });
        }
        s.end()?;
        let mcus_x = width.div_ceil(8 * max_h);
        let mcus_y = height.div_ceil(8 * max_v);
        let shift = if marker != 0xc2 && max_h <= 2 && max_v <= 2 {
            shift
        } else {
            0
        };
        let factor = 1 << shift;
        let output_len = width
            .div_ceil(factor)
            .checked_mul(height.div_ceil(factor))
            .and_then(|n| n.checked_mul(count))
            .filter(|&n| n <= max)
            .ok_or_else(limit)?;
        let coefficient_budget = max - output_len;
        let mut remaining = coefficient_budget;
        let mut total_blocks = 0u64;
        for plane in &mut planes {
            plane.stride = mcus_x * plane.h;
            plane.block_count = plane
                .stride
                .checked_mul(mcus_y * plane.v)
                .ok_or_else(limit)?;
            total_blocks = total_blocks
                .checked_add(plane.block_count as u64)
                .ok_or_else(limit)?;
            let bytes = plane
                .block_count
                .checked_mul(size_of::<Block>() >> (2 * shift))
                .ok_or_else(limit)?;
            remaining = remaining.checked_sub(bytes).ok_or_else(limit)?;
        }
        let max_scan_work = total_blocks.saturating_mul(64).max(1_000_000);
        Ok(Self {
            progressive: marker == 0xc2,
            precision,
            width,
            height,
            max_h,
            max_v,
            mcus_x,
            mcus_y,
            output_len,
            coefficient_budget,
            shift,
            scan_work: 0,
            max_scan_work,
            planes,
        })
    }
}

pub(super) fn decode(
    input: &[u8],
    params: &DctParams,
    max: usize,
    pixel_limit: u64,
) -> NovaResult<DecodedJpeg> {
    decode_scaled(input, params, max, pixel_limit, 0)
}

fn decode_scaled(
    input: &[u8],
    params: &DctParams,
    max: usize,
    pixel_limit: u64,
    shift: u8,
) -> NovaResult<DecodedJpeg> {
    let mut r = Reader(input);
    if r.marker()? != 0xd8 {
        return Err(invalid("missing JPEG SOI"));
    }
    let mut frame = None;
    let mut tables = Tables::default();
    let mut scans = 0;
    let mut adobe = None;
    loop {
        let marker = r.marker()?;
        match marker {
            0xc0..=0xc2 if frame.is_none() => {
                let f = Frame::read(marker, r.segment()?, max, pixel_limit, shift)?;
                frame = Some(f);
            }
            0xc4 | 0xdb => tables.define(marker, r.segment()?)?,
            0xdd => {
                let mut s = r.segment()?;
                tables.restart = s.word()?;
                s.end()?;
            }
            0xda => {
                scans += 1;
                // At most 4 components × 64 coefficients × 14 bit planes,
                // even if each was sent in a separate legal scan.
                if scans > 4 * 64 * 14 {
                    return Err(limit());
                }
                let f = frame
                    .as_mut()
                    .ok_or_else(|| invalid("JPEG scan without frame"))?;
                let header = r.segment()?;
                if let Some(image) =
                    f.scan(header, &mut r, &tables, f.convert_color(params, adobe))?
                {
                    return Ok(image);
                }
                // A sequential frame is complete once every component has
                // supplied its full scan. Some cameras append metadata in
                // place of EOI. Keep marker and restart checks inside scans
                // strict, and never infer the last progressive refinement.
                if !f.progressive
                    && f.planes.iter().all(|p| p.low[0].is_some())
                    && r.0.first() != Some(&0xff)
                {
                    break;
                }
            }
            0xe0..=0xef | 0xfe => {
                let app = r.segment()?.0;
                if marker == 0xee && app.len() >= 12 && app.starts_with(b"Adobe") {
                    adobe = Some(app[11]);
                }
            }
            0xd9 => break,
            _ => return Err(invalid("unexpected or unsupported JPEG marker")),
        }
    }
    let frame = frame.ok_or_else(|| invalid("missing JPEG frame"))?;
    let fallback = shift != 0 && frame.shift == 0;
    let mut image = frame.render(params, adobe)?;
    if fallback {
        image.box_reduce(1 << shift);
    }
    Ok(image)
}

#[cfg(test)]
mod tests;
