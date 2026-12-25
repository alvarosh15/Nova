//! Row-at-a-time Flate reconstruction and continuous box integration.
//! The lattice is in units of 1/dst_width by 1/dst_height of a source
//! pixel, so every overlap is an integer and every box has area src_w*src_h.

use std::io::Read;

use crate::{
    Budget, FlateDecoder, NovaError, NovaResult, PredictorParams, invalid, limit, unfilter_png_row,
};

/// Interleaved 8-bit image samples, in source component order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamingImageSpec {
    pub src_width: u32,
    pub src_height: u32,
    pub components: u8,
    pub bits_per_component: u8,
    pub predictor: Option<PredictorParams>,
    pub dst_width: u32,
    pub dst_height: u32,
}

struct Layout {
    row_bytes: usize,
    encoded_bytes: usize,
    samples: usize,
    area: u64,
    predictor: u32,
}

impl Layout {
    fn new(s: &StreamingImageSpec, budget: &Budget) -> NovaResult<Self> {
        if s.bits_per_component != 8 || !matches!(s.components, 1 | 3 | 4) {
            return Err(NovaError::Unsupported(
                "streaming image sample format".into(),
            ));
        }
        let area = u64::from(s.src_width) * u64::from(s.src_height);
        let pixels = u64::from(s.dst_width) * u64::from(s.dst_height);
        if area == 0 || pixels == 0 {
            return Err(invalid("empty streaming image"));
        }
        if s.dst_width > s.src_width || s.dst_height > s.src_height {
            return Err(NovaError::Unsupported("streaming image enlargement".into()));
        }
        // Every partial sum must be an exactly representable f64 integer.
        if area > budget.max_image_pixels || area > (1u64 << 53) / 255 {
            return Err(limit());
        }
        let predictor = match s.predictor {
            None | Some(PredictorParams { predictor: 1, .. }) => 1,
            Some(p)
                if matches!(p.predictor, 2 | 10..=15)
                    && p.colors == u32::from(s.components)
                    && p.columns == s.src_width
                    && p.bits_per_component == 8 =>
            {
                p.predictor
            }
            _ => return Err(invalid("incompatible streaming image predictor")),
        };
        let row = u64::from(s.src_width) * u64::from(s.components);
        let encoded = (row + u64::from(predictor >= 10))
            .checked_mul(u64::from(s.src_height))
            .ok_or_else(limit)?;
        let encoded_bytes = usize::try_from(encoded).map_err(|_| limit())?;
        let row_bytes = usize::try_from(row).map_err(|_| limit())?;
        let samples = usize::try_from(pixels)
            .ok()
            .and_then(|n| n.checked_mul(usize::from(s.components)))
            .ok_or_else(limit)?;
        // Both rows are released before allocating the final byte buffer.
        let rows = row_bytes.checked_mul(2).ok_or_else(limit)?;
        let peak = samples
            .checked_mul(size_of::<f64>())
            .and_then(|n| n.checked_add(rows.max(samples)))
            .ok_or_else(limit)?;
        if peak > budget.max_memory_bytes || samples > budget.max_stream_output_bytes {
            return Err(limit());
        }
        Ok(Self {
            row_bytes,
            encoded_bytes,
            samples,
            area,
            predictor,
        })
    }
}

fn read_exact<R: Read>(decoder: &mut FlateDecoder<R>, mut buf: &mut [u8]) -> NovaResult<()> {
    while !buf.is_empty() {
        let n = decoder.read_chunk(buf)?;
        if n == 0 {
            return Err(invalid("incomplete streaming image row"));
        }
        buf = &mut buf[n..];
    }
    Ok(())
}

// Grow each of the two rows only as input arrives. A short stream with
// a very wide declared row cannot force us to touch that whole allocation.
fn read_row<R: Read>(
    decoder: &mut FlateDecoder<R>,
    row: &mut Vec<u8>,
    size: usize,
) -> NovaResult<()> {
    if row.len() == size {
        return read_exact(decoder, row);
    }
    while row.len() < size {
        let start = row.len();
        let n = (size - start).min(64 << 10);
        crate::reserve(row, n, size)?;
        row.resize(start + n, 0);
        read_exact(decoder, &mut row[start..])?;
    }
    Ok(())
}

/// Accumulate one source scanline, weighting only the two edge pixels
/// separately. Interior pixels have constant width and can be summed in bulk.
fn integrate<const C: usize>(row: &[u8], dst: &mut [f64], height: u64) {
    let (src, _) = row.as_chunks::<C>();
    let (boxes, _) = dst.as_chunks_mut::<C>();
    let sw = src.len() as u64;
    let dw = boxes.len() as u64;
    let mut left = 0;
    for pixel in boxes {
        let right = left + sw;
        let first = (left / dw) as usize;
        let last = ((right - 1) / dw) as usize;
        let mut sum = [0u64; C];
        if first == last {
            for c in 0..C {
                sum[c] = u64::from(src[first][c]) * sw;
            }
        } else {
            for sample in &src[first + 1..last] {
                for c in 0..C {
                    sum[c] += u64::from(sample[c]);
                }
            }
            let start_width = (first as u64 + 1) * dw - left;
            let end_width = right - last as u64 * dw;
            for c in 0..C {
                sum[c] = sum[c] * dw
                    + u64::from(src[first][c]) * start_width
                    + u64::from(src[last][c]) * end_width;
            }
        }
        for c in 0..C {
            pixel[c] += (sum[c] * height) as f64;
        }
        left = right;
    }
}

fn accumulate<R: Read>(
    reader: R,
    s: &StreamingImageSpec,
    layout: &Layout,
    sums: &mut Vec<f64>,
) -> NovaResult<()> {
    let mut decoder = FlateDecoder::new(reader, layout.encoded_bytes);
    let mut prev = Vec::new();
    let mut curr = Vec::new();
    let sh = u64::from(s.src_height);
    let dh = u64::from(s.dst_height);
    let stride = layout.samples / s.dst_height as usize;
    for y in 0..sh {
        let mut tag = [u8::from(layout.predictor == 2)];
        if layout.predictor >= 10 {
            read_exact(&mut decoder, &mut tag)?;
        }
        read_row(&mut decoder, &mut curr, layout.row_bytes)?;
        unfilter_png_row(tag[0], &mut curr, &prev, usize::from(s.components))?;
        if y == 0 {
            sums.try_reserve_exact(layout.samples)
                .map_err(|_| limit())?;
        }

        let top = y * dh;
        let bottom = top + dh;
        for dy in top / sh..=(bottom - 1) / sh {
            let height = bottom.min((dy + 1) * sh) - top.max(dy * sh);
            let start = dy as usize * stride;
            if sums.len() < start + stride {
                sums.resize(start + stride, 0.0);
            }
            let dst = &mut sums[start..start + stride];
            match s.components {
                1 => integrate::<1>(&curr, dst, height),
                3 => integrate::<3>(&curr, dst, height),
                _ => integrate::<4>(&curr, dst, height),
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    // Drain the decoder to surface late errors and reject even one excess byte.
    decoder.read_chunk(&mut [0])?;
    Ok(())
}

/// Stream an 8-bit Gray, RGB or CMYK Flate image into an area-averaged box.
/// Predictor rows must match the source layout. Each result is rounded to
/// the nearest byte, with ties rounded up. Neither axis may be enlarged.
///
/// The exact predicted source length and pixel budget bound inflation.
/// Only the returned bytes count against the materialized stream limit, so
/// the raw source may exceed that limit. Rows and sums use the memory budget.
pub fn stream_flate_downsample<R: Read>(
    reader: R,
    spec: &StreamingImageSpec,
    budget: &Budget,
) -> NovaResult<Vec<u8>> {
    let layout = Layout::new(spec, budget)?;
    let mut sums = Vec::new();
    accumulate(reader, spec, &layout, &mut sums)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(layout.samples)
        .map_err(|_| limit())?;
    for sum in sums {
        result.push(((sum as u64 + layout.area / 2) / layout.area) as u8);
    }
    Ok(result)
}
