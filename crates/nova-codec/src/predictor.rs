//! TIFF and PNG row reconstruction (ISO 32000-1 §7.4.4.4, RFC 2083 §6).
use crate::{NovaResult, PredictorParams, append, invalid, limit, reserve};

struct Layout {
    row: usize,
    pixel: usize,
    samples: usize,
    png: bool,
}

impl Layout {
    fn new(p: &PredictorParams, len: usize, max: usize) -> NovaResult<Self> {
        if !matches!(p.predictor, 2 | 10..=15)
            || p.columns == 0
            || p.colors == 0
            || !matches!(p.bits_per_component, 1 | 2 | 4 | 8 | 16)
        {
            return Err(invalid("invalid predictor parameters"));
        }
        let colors = p.colors as usize;
        let bits = p.bits_per_component as usize;
        let samples = colors.checked_mul(p.columns as usize).ok_or_else(limit)?;
        let row = samples.checked_mul(bits).ok_or_else(limit)?.div_ceil(8);
        let pixel = colors.checked_mul(bits).ok_or_else(limit)?.div_ceil(8);
        let png = p.predictor >= 10;
        let stride = row + usize::from(png);
        if row > max || len / stride * row > max {
            return Err(limit());
        }
        if !len.is_multiple_of(stride) {
            return Err(invalid("partial predictor row"));
        }
        Ok(Self {
            row,
            pixel,
            samples,
            png,
        })
    }

    fn decode(&self, out: &mut [u8], filter: u8, p: &PredictorParams) -> NovaResult<()> {
        let (prefix, row) = out.split_at_mut(out.len() - self.row);
        if self.png {
            let prev = &prefix[prefix.len().saturating_sub(self.row)..];
            unfilter_png_row(filter, row, prev, self.pixel)
        } else {
            tiff(
                row,
                self.samples,
                p.colors as usize,
                p.bits_per_component as usize,
            );
            Ok(())
        }
    }
}

pub fn apply_predictor(
    data: &[u8],
    params: &PredictorParams,
    max_output: usize,
) -> NovaResult<Vec<u8>> {
    let mut out = Vec::new();
    if params.predictor == 1 {
        append(&mut out, data, max_output)?;
        return Ok(out);
    }
    let layout = Layout::new(params, data.len(), max_output)?;
    let tag = usize::from(layout.png);
    let rows = data.chunks_exact(layout.row + tag);
    reserve(&mut out, rows.len() * layout.row, max_output)?;
    for encoded in rows {
        out.extend_from_slice(&encoded[tag..]);
        layout.decode(&mut out, encoded[0], params)?;
    }
    Ok(out)
}

// Compact over the PNG tags as we go, keeping the previous row in the output.
pub(crate) fn apply_in_place(
    data: &mut Vec<u8>,
    p: &PredictorParams,
    max: usize,
) -> NovaResult<()> {
    if p.predictor == 1 {
        return Ok(());
    }
    let layout = Layout::new(p, data.len(), max)?;
    let stride = layout.row + usize::from(layout.png);
    let mut written = 0;
    for start in (0..data.len()).step_by(stride) {
        let filter = data[start];
        if layout.png {
            data.copy_within(start + 1..start + stride, written);
        }
        written += layout.row;
        layout.decode(&mut data[..written], filter, p)?;
    }
    data.truncate(written);
    Ok(())
}

// Keep each left neighbour in a register instead of reloading the
// preceding pixel from the same buffer after every byte write.
fn sub<const C: usize>(row: &mut [u8]) {
    let (mut pixels, tail) = row.as_chunks_mut::<C>();
    let mut left = [0u8; C];
    let add = |pixel: &mut [u8; C], left: &mut [u8; C]| {
        for c in 0..C {
            left[c] = left[c].wrapping_add(pixel[c]);
        }
        *pixel = *left;
    };
    // Parallel prefix sum: four shifts accumulate 16 differences. Only
    // the carry between groups depends on the preceding group.
    if C == 1 {
        let (blocks, rest) = pixels.as_chunks_mut::<16>();
        for block in blocks {
            let mut sums = *block;
            for step in [1, 2, 4, 8] {
                let mut shifted = [[0u8; C]; 16];
                shifted[step..].copy_from_slice(&sums[..16 - step]);
                for (sum, offset) in sums.iter_mut().zip(shifted) {
                    sum[0] = sum[0].wrapping_add(offset[0]);
                }
            }
            for (dst, sum) in block.iter_mut().zip(sums) {
                dst[0] = left[0].wrapping_add(sum[0]);
            }
            left = block[15];
        }
        pixels = rest;
    }
    // A flat span in an RGB scan has all-zero differences. Solid
    // grey, including white margins, needs just one byte to fill it.
    if C == 3 {
        let (blocks, rest) = pixels.as_chunks_mut::<16>();
        for block in blocks {
            if block.as_flattened() == [0; 48] {
                if left[0] == left[1] && left[1] == left[2] {
                    block.as_flattened_mut().fill(left[0]);
                } else {
                    block.fill(left);
                }
            } else {
                for pixel in block {
                    add(pixel, &mut left);
                }
            }
        }
        pixels = rest;
    }
    for pixel in pixels {
        add(pixel, &mut left);
    }
    for (sample, prev) in tail.iter_mut().zip(left) {
        *sample = sample.wrapping_add(prev);
    }
}

fn tiff(row: &mut [u8], samples: usize, colors: usize, bits: usize) {
    // Each component wraps independently. Packed rows restart at the high
    // bit of a byte and may have padding after the final component.
    match bits {
        8 if colors == 1 => sub::<1>(row),
        8 if colors == 2 => sub::<2>(row),
        8 if colors == 3 => sub::<3>(row),
        8 if colors == 4 => sub::<4>(row),
        8 => {
            for i in colors..samples {
                row[i] = row[i].wrapping_add(row[i - colors]);
            }
        }
        16 => {
            for i in colors..samples {
                let pos = 2 * i;
                let prev = 2 * (i - colors);
                let a = u16::from_be_bytes([row[pos], row[pos + 1]]);
                let b = u16::from_be_bytes([row[prev], row[prev + 1]]);
                row[pos..pos + 2].copy_from_slice(&a.wrapping_add(b).to_be_bytes());
            }
        }
        _ => {
            let mask = (1u8 << bits) - 1;
            let shift = |i: usize| 8 - bits - (i * bits % 8);
            for i in colors..samples {
                let prev = i - colors;
                let left = (row[prev * bits / 8] >> shift(prev)) & mask;
                let byte = &mut row[i * bits / 8];
                let value = ((*byte >> shift(i)) & mask) + left;
                *byte = (*byte & !(mask << shift(i))) | ((value & mask) << shift(i));
            }
        }
    }
}

/// Reverse a PNG filter in place. Pass an empty previous row on the first
/// scanline. `bpp` is the byte width of a pixel, rounded up.
pub fn unfilter_png_row(filter: u8, row: &mut [u8], prev_row: &[u8], bpp: usize) -> NovaResult<()> {
    if bpp == 0 || bpp > row.len() || (!prev_row.is_empty() && prev_row.len() != row.len()) {
        return Err(invalid("invalid PNG row or pixel width"));
    }
    match filter {
        0 => return Ok(()),
        1 => {
            // Byte-aligned TIFF differencing and PNG Sub are identical.
            tiff(row, row.len(), bpp, 8);
            return Ok(());
        }
        2 => {
            for (byte, above) in row.iter_mut().zip(prev_row) {
                *byte = byte.wrapping_add(*above);
            }
            return Ok(());
        }
        4 if prev_row.is_empty() => {
            tiff(row, row.len(), bpp, 8);
            return Ok(());
        }
        3 | 4 if !prev_row.is_empty() && bpp <= 4 => {
            match bpp {
                1 => dependent::<1>(row, prev_row, filter),
                2 => dependent::<2>(row, prev_row, filter),
                3 => dependent::<3>(row, prev_row, filter),
                _ => dependent::<4>(row, prev_row, filter),
            }
            return Ok(());
        }
        3 | 4 => {}
        _ => return Err(invalid("invalid PNG filter")),
    }
    for i in 0..row.len() {
        let left = if i >= bpp { row[i - bpp] } else { 0 };
        let above = prev_row.get(i).copied().unwrap_or(0);
        let prediction = match filter {
            3 => ((u16::from(left) + u16::from(above)) / 2) as u8,
            _ => {
                let corner = if i >= bpp {
                    prev_row.get(i - bpp).copied().unwrap_or(0)
                } else {
                    0
                };
                paeth(left, above, corner)
            }
        };
        row[i] = row[i].wrapping_add(prediction);
    }
    Ok(())
}

fn dependent<const C: usize>(row: &mut [u8], prev: &[u8], filter: u8) {
    let (pixels, tail) = row.as_chunks_mut::<C>();
    let (above, rest) = prev.as_chunks::<C>();
    let mut left = [0u8; C];
    let mut corner = [0u8; C];
    if filter == 3 {
        for (pixel, up) in pixels.iter_mut().zip(above) {
            for c in 0..C {
                left[c] =
                    pixel[c].wrapping_add(((u16::from(left[c]) + u16::from(up[c])) >> 1) as u8);
            }
            *pixel = left;
        }
    } else {
        let add = |pixel: &mut [u8; C], up: &[u8; C], left: &mut [u8; C], corner: &mut [u8; C]| {
            for c in 0..C {
                left[c] = pixel[c].wrapping_add(paeth(left[c], up[c], corner[c]));
            }
            *corner = *up;
            *pixel = *left;
        };
        let (mut pixels, mut above) = (pixels, above);
        if C == 3 {
            let (blocks, remaining) = pixels.as_chunks_mut::<16>();
            let (tops, up_tail) = above.as_chunks::<16>();
            for (block, up) in blocks.iter_mut().zip(tops) {
                // With left equal to the corner Paeth predicts above.
                // Zero residuals preserve that invariant across the span.
                if left == corner && block.as_flattened() == [0; 48] {
                    *block = *up;
                    left = up[15];
                    corner = left;
                } else {
                    for (pixel, top) in block.iter_mut().zip(up) {
                        add(pixel, top, &mut left, &mut corner);
                    }
                }
            }
            pixels = remaining;
            above = up_tail;
        }
        for (pixel, up) in pixels.iter_mut().zip(above) {
            add(pixel, up, &mut left, &mut corner);
        }
    }
    for (c, (sample, &up)) in tail.iter_mut().zip(rest).enumerate() {
        let p = if filter == 3 {
            ((u16::from(left[c]) + u16::from(up)) >> 1) as u8
        } else {
            paeth(left[c], up, corner[c])
        };
        *sample = sample.wrapping_add(p);
    }
}

// Of the two neighbours, the one farther from the corner is nearer
// the Paeth estimate. The corner wins only in the open middle third
// between them. Equality at either threshold favours the neighbour.
#[inline]
fn paeth(left: u8, above: u8, corner: u8) -> u8 {
    let lo = left.min(above);
    let hi = left.max(above);
    let cut = 3 * i16::from(corner) - i16::from(above) - i16::from(left);
    let candidate = if cut >= i16::from(hi) { lo } else { corner };
    if cut <= i16::from(lo) { hi } else { candidate }
}

#[test]
fn grayscale_prefix_carries_wrap_into_the_next_group_and_tail() {
    for len in 15..=65 {
        let mut row: Vec<_> = (0..len).map(|i| (i * 37 + 251) as u8).collect();
        let mut expected = row.clone();
        for i in 1..len {
            expected[i] = expected[i].wrapping_add(expected[i - 1]);
        }
        unfilter_png_row(1, &mut row, &[], 1).unwrap();
        assert_eq!(row, expected);
    }
}
