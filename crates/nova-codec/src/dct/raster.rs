use super::{Block, DctParams, DecodedJpeg, Frame, Plane, Quant};
use crate::{NovaResult, invalid, limit};
use nova_core::pool;
use std::f64::consts::{PI, SQRT_2};

// T.81 A.3.3 zig-zag index -> row-major frequency index.
const ORDER: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub(super) type Matrix = [[f64; 8]; 8];

pub(super) fn basis() -> Matrix {
    std::array::from_fn(|x| {
        std::array::from_fn(|u| {
            if u == 0 {
                1.0
            } else {
                SQRT_2 * ((2 * x + 1) as f64 * u as f64 * PI / 16.0).cos()
            }
        })
    })
}

fn dot(a: &[f64; 8], b: &[f64; 8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Even/odd butterfly for T.81 A.3.3. Constants are round(2^18 *
// sqrt(2) * cos(k*pi/16)). Keep all 36 fractional bits through both
// passes, widening only the second pass. No intermediate rounding.
macro_rules! butterfly {
    ($row:expr) => {{
        let [a, b, c, d, e, f, g, h] = $row;
        let s = (a + e) * 262144;
        let t = (a - e) * 262144;
        let u = c * 342508 + g * 141871;
        let v = c * 141871 - g * 342508;
        let p = b * 363604 + d * 308249 + f * 205965 + h * 72325;
        let q = b * 308249 - d * 72325 - f * 363604 - h * 205965;
        let r = b * 205965 - d * 363604 + f * 72325 + h * 308249;
        let z = b * 72325 - d * 205965 + f * 308249 - h * 363604;
        [
            s + u + p,
            t + v + q,
            t - v + r,
            s - u + z,
            s - u - z,
            t - v - r,
            t + v - q,
            s + u - p,
        ]
    }};
}

// For extreme dequantized coefficients, or a sample within the Q18
// error bound of a half-integer, preserve the original rounding order.
#[cold]
fn exact(freq: &[[i32; 8]; 8], basis: &Matrix, x: usize, y: usize, shift: u8) -> i16 {
    let col = std::array::from_fn(|i| dot(&freq[i].map(f64::from), &basis[x]));
    (dot(&col, &basis[y]) / f64::from(1u32 << shift) + 128.)
        .round()
        .clamp(0., 255.) as i16
}

fn transform(block: &mut Block, q: &Quant, basis: &Matrix, precision: u8) {
    let end = if block[1..] == [0; 63] { 1 } else { 64 };
    transform_prefix(block, q, basis, precision, end);
}

#[inline]
fn dc_sample(coefficient: i16, quantizer: u16, precision: u8) -> i16 {
    let shift = precision - 5;
    let dc = i32::from(coefficient) * i32::from(quantizer);
    (128 + ((dc + (1 << (shift - 1))) >> shift)).clamp(0, 255) as i16
}

fn transform_prefix(block: &mut Block, q: &Quant, basis: &Matrix, precision: u8, end: usize) {
    let shift = precision - 5;
    if end == 1 {
        let sample = dc_sample(block[0], q[0], precision);
        block.fill(sample);
        return;
    }
    let mut freq = [[0i32; 8]; 8];
    let mut norm = 0u64;
    for (i, &natural) in ORDER[..end].iter().enumerate() {
        let v = i32::from(block[i]) * i32::from(q[i]);
        norm += u64::from(v.unsigned_abs());
        freq[natural / 8][natural % 8] = v;
    }
    if norm > i32::MAX as u64 / 363604 {
        // Reuse horizontal sums when the entire block needs the wide
        // path (notably 12-bit samples and 16-bit quantizers).
        for (x, b) in basis.iter().enumerate() {
            let col = std::array::from_fn(|i| dot(&freq[i].map(f64::from), b));
            for (y, by) in basis.iter().enumerate() {
                block[y * 8 + x] = (dot(&col, by) / f64::from(1u32 << shift) + 128.)
                    .round()
                    .clamp(0., 255.) as i16;
            }
        }
        return;
    }
    // Keep rows contiguous through both passes. Independent columns
    // share the same butterfly and rounding constants.
    let mut tmp = [[0i32; 8]; 8];
    for (dst, &row) in tmp.iter_mut().zip(&freq) {
        *dst = if row[1..] == [0; 7] {
            [row[0] << 18; 8]
        } else {
            butterfly!(row)
        };
    }
    let bits = shift + 36;
    // Each product of two basis factors differs by < 2/2^18.
    let error = (norm << 19) as i64;
    let mut ambiguous = 0u64;
    for x in 0..8 {
        let col: [i64; 8] = std::array::from_fn(|v| i64::from(tmp[v][x]));
        let values = butterfly!(col);
        for (y, value) in values.into_iter().enumerate() {
            let rounded = value + (1i64 << (bits - 1));
            let rem = (rounded + error) & ((1i64 << bits) - 1);
            ambiguous |= u64::from(rem <= 2 * error) << (y * 8 + x);
            block[y * 8 + x] = (128 + (rounded >> bits)).clamp(0, 255) as i16;
        }
    }
    while ambiguous != 0 {
        let i = ambiguous.trailing_zeros() as usize;
        block[i] = exact(&freq, basis, i % 8, i / 8, shift);
        ambiguous &= ambiguous - 1;
    }
}

#[inline]
fn rgb(y: i16, cb: i16, cr: i16) -> [u8; 3] {
    let y = (i32::from(y) << 16) + 32768;
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    [y + 91881 * cr, y - 22554 * cb - 46802 * cr, y + 116130 * cb]
        .map(|v| (v >> 16).clamp(0, 255) as u8)
}

#[inline]
fn samples(p: &Plane, x: usize, y: usize) -> &[i16] {
    let block = &p.blocks[y / 8 * p.stride + x / 8];
    &block[y % 8 * 8 + x % 8..]
}

impl Frame {
    pub(super) fn common_sampling(&self) -> bool {
        self.planes.len() == 3
            && self.max_h <= 2
            && self.max_v <= 2
            && self.planes[0].h == self.max_h
            && self.planes[0].v == self.max_v
            && self.planes[1..].iter().all(|p| p.h == 1 && p.v == 1)
    }

    pub(super) fn reconstruct<const H: usize>(
        &self,
        blocks: &mut [(Block, usize)],
        out: &mut [u8],
        basis: &Matrix,
        tables: &[Quant],
        convert: bool,
    ) {
        match self.shift {
            0 => self.stripe::<H, 8>(blocks, out, basis, tables, convert),
            1 => self.stripe::<H, 4>(blocks, out, basis, tables, convert),
            2 => self.stripe::<H, 2>(blocks, out, basis, tables, convert),
            _ => self.stripe::<H, 1>(blocks, out, basis, tables, convert),
        }
    }

    fn stripe<const H: usize, const N: usize>(
        &self,
        blocks: &mut [(Block, usize)],
        out: &mut [u8],
        basis: &Matrix,
        tables: &[Quant],
        convert: bool,
    ) {
        let (small, quant) = if N == 8 {
            ([[0; N]; N], [[0; 16]; 4])
        } else {
            reduced_tables::<N>(basis, tables, self.shift)
        };
        let indices = indices(self.shift);
        let idct = |block: &mut Block, end: usize, plane: usize| {
            if N == 8 {
                transform_prefix(block, &tables[plane], basis, self.precision, end);
            } else if end == 1 || N == 1 {
                let dc = dc_sample(block[0], tables[plane][0], self.precision);
                block[..N * N].fill(dc);
            } else {
                let square = &mut [0; 16][..N * N];
                for (v, &i) in square.iter_mut().zip(indices) {
                    *v = block[i];
                }
                reduced_idct::<N>(square, &quant[plane], &small, self.precision);
                block[..N * N].copy_from_slice(square);
            }
        };
        if tables.len() == 4 {
            self.write_four::<N>(blocks, out, tables, convert, idct);
        } else {
            self.color_stripe::<H, N>(blocks, out, tables, idct);
        }
    }

    fn write_four<const N: usize>(
        &self,
        blocks: &mut [(Block, usize)],
        out: &mut [u8],
        tables: &[Quant],
        convert: bool,
        idct: impl Fn(&mut Block, usize, usize),
    ) {
        let width = self.width.div_ceil(8 / N);
        for (rows, group) in out
            .chunks_mut(width * 4 * N)
            .zip(blocks.chunks_exact_mut(self.mcus_x * 4))
        {
            for (mx, mcu) in group.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                if mcu.iter().all(|(_, end)| *end == 1) {
                    let [a, b, c, k] = std::array::from_fn(|i| {
                        dc_sample(mcu[i].0[0], tables[i][0], self.precision)
                    });
                    let [a, b, c] = if convert {
                        rgb(a, b, c).map(|v| 255 - v)
                    } else {
                        [a, b, c].map(|v| v as u8)
                    };
                    let x = mx * N;
                    for row in rows.chunks_exact_mut(width * 4) {
                        row[4 * x..4 * (x + N).min(width)]
                            .as_chunks_mut::<4>()
                            .0
                            .fill([a, b, c, k as u8]);
                    }
                    continue;
                }
                for (i, (block, end)) in mcu.iter_mut().enumerate() {
                    idct(block, *end, i);
                }
                let x = mx * N;
                let end = (x + N).min(width);
                for (j, row) in rows.chunks_exact_mut(width * 4).enumerate() {
                    for (i, pixel) in row[4 * x..4 * end]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        let t = j * N + i;
                        let [a, b, c, k] = mcu.each_ref().map(|(block, _)| block[t]);
                        let [a, b, c] = if convert {
                            rgb(a, b, c).map(|v| 255 - v)
                        } else {
                            [a, b, c].map(|v| v as u8)
                        };
                        *pixel = [a, b, c, k as u8];
                    }
                }
            }
        }
    }

    // A row of interleaved MCUs in scan order, including edge padding.
    fn color_stripe<const H: usize, const N: usize>(
        &self,
        blocks: &mut [(Block, usize)],
        out: &mut [u8],
        tables: &[Quant],
        idct: impl Fn(&mut Block, usize, usize),
    ) {
        let width = self.width.div_ceil(8 / N);
        let row_bytes = width * 3;
        let lumas = self.max_v * H;
        for (row, group) in out
            .chunks_mut(N * self.max_v * row_bytes)
            .zip(blocks.chunks_exact_mut(self.mcus_x * (lumas + 2)))
        {
            for (mx, mcu) in group.chunks_exact_mut(lumas + 2).enumerate() {
                // No AC terms: each luma block and both chroma blocks
                // are constant. Convert once per visible luma block.
                if N >= 4 && mcu.iter().all(|(_, end)| *end == 1) {
                    let cb = dc_sample(mcu[lumas].0[0], tables[1][0], self.precision);
                    let cr = dc_sample(mcu[lumas + 1].0[0], tables[2][0], self.precision);
                    for (dy, rows) in row.chunks_mut(N * row_bytes).enumerate() {
                        for dx in 0..H {
                            let x = (mx * H + dx) * N;
                            if x >= width {
                                break;
                            }
                            let y = dc_sample(mcu[dy * H + dx].0[0], tables[0][0], self.precision);
                            let color = rgb(y, cb, cr);
                            for line in rows.chunks_exact_mut(row_bytes) {
                                line[3 * x..3 * (x + N).min(width)]
                                    .as_chunks_mut::<3>()
                                    .0
                                    .fill(color);
                            }
                        }
                    }
                    continue;
                }
                let (y, chroma) = mcu.split_at_mut(lumas);
                for (i, (block, end)) in chroma.iter_mut().enumerate() {
                    idct(block, *end, i + 1);
                }
                for (dy, rows) in row.chunks_mut(N * row_bytes).enumerate() {
                    for dx in 0..H {
                        let x = (mx * H + dx) * N;
                        if x >= width {
                            break;
                        }
                        let (block, end) = &mut y[dy * H + dx];
                        idct(block, *end, 0);
                        self.write_block::<H, N>(rows, x, dy, block, [&chroma[0].0, &chroma[1].0]);
                    }
                }
            }
        }
    }

    #[inline]
    fn write_block<const H: usize, const N: usize>(
        &self,
        rows: &mut [u8],
        x: usize,
        dy: usize,
        luma: &Block,
        [cb, cr]: [&Block; 2],
    ) {
        let width = self.width.div_ceil(8 / N);
        let dx = x / N % H;
        for (j, row) in rows.chunks_exact_mut(width * 3).enumerate() {
            let cy = (dy * N + j) / self.max_v;
            let y = &luma.as_chunks::<N>().0[j];
            let u = &cb.as_chunks::<N>().0[cy];
            let v = &cr.as_chunks::<N>().0[cy];
            let pixels = row[3 * x..].as_chunks_mut::<3>().0;
            // Keep the full-block loop fixed-size for vectorization.
            let color = |i: usize| {
                let c = (dx * N + i) / H;
                rgb(y[i], u[c], v[c])
            };
            if let Some(full) = pixels.first_chunk_mut::<N>() {
                *full = std::array::from_fn(color);
            } else {
                for (i, pixel) in pixels.iter_mut().enumerate() {
                    *pixel = color(i);
                }
            }
        }
    }

    // Reconstruct one MCU at a time into stack-local blocks and write
    // directly to the worker's output rows. No intermediate pixel planes.
    fn color_band<const H: usize>(
        &self,
        my: usize,
        out: &mut [u8],
        basis: &Matrix,
        tables: [&Quant; 3],
    ) {
        let row_bytes = self.width * 3;
        let decode = |plane: usize, x: usize, y: usize| {
            let p = &self.planes[plane];
            let mut block = p.blocks[y * p.stride + x];
            transform(&mut block, tables[plane], basis, self.precision);
            block
        };
        for mx in 0..self.mcus_x {
            let cb = decode(1, mx, my);
            let cr = decode(2, mx, my);
            for (dy, rows) in out.chunks_mut(8 * row_bytes).enumerate() {
                for dx in 0..H {
                    let x = (mx * H + dx) * 8;
                    if x >= self.width {
                        break;
                    }
                    let luma = decode(0, mx * H + dx, my * self.max_v + dy);
                    self.write_block::<H, 8>(rows, x, dy, &luma, [&cb, &cr]);
                }
            }
        }
    }

    // With equal sampling the four blocks cover the same rectangle.
    // Keep them local through conversion, including the untransformed K.
    fn four_band(
        &self,
        my: usize,
        out: &mut [u8],
        basis: &Matrix,
        tables: &[Quant],
        convert: bool,
    ) {
        let row_bytes = self.width * 4;
        for mx in 0..self.mcus_x {
            let [a, b, c, k] = std::array::from_fn(|i| {
                let p = &self.planes[i];
                let mut block = p.blocks[my * p.stride + mx];
                transform(&mut block, &tables[i], basis, self.precision);
                block
            });
            let x = mx * 8;
            let width = (self.width - x).min(8);
            for (j, row) in out.chunks_exact_mut(row_bytes).enumerate() {
                for (i, pixel) in row[4 * x..4 * (x + width)].chunks_exact_mut(4).enumerate() {
                    let t = j * 8 + i;
                    let [cyan, magenta, yellow] = if convert {
                        rgb(a[t], b[t], c[t]).map(|v| 255 - v)
                    } else {
                        [a[t], b[t], c[t]].map(|v| v as u8)
                    };
                    pixel.copy_from_slice(&[cyan, magenta, yellow, k[t] as u8]);
                }
            }
        }
    }

    pub(super) fn convert_color(&self, params: &DctParams, adobe: Option<u8>) -> bool {
        let count = self.planes.len();
        // An Adobe APP14 marker takes precedence over PDF ColorTransform.
        match (count, adobe) {
            (1, _) => false,
            (3, Some(t)) => t == 1,
            (4, Some(t)) => t == 2,
            // With neither APP14 nor /ColorTransform, follow the IJG
            // convention for literal R,G,B IDs and JFIF YCbCr for numeric IDs.
            (3, None) if params.color_transform.is_none() => {
                !self.planes.iter().map(|p| p.id).eq(*b"RGB")
            }
            _ => params.color_transform == Some(1),
        }
    }

    pub(super) fn render(
        mut self,
        params: &DctParams,
        adobe: Option<u8>,
    ) -> NovaResult<DecodedJpeg> {
        let basis = basis();
        let threads = if self.width * self.height >= 100_000 {
            pool::default_threads().min(8)
        } else {
            1
        };
        let mut quant = Vec::with_capacity(self.planes.len());
        for p in &self.planes {
            quant.push(
                p.quant
                    .ok_or_else(|| invalid("missing JPEG component scan"))?,
            );
            let rows = (self.height * p.v).div_ceil(8 * self.max_v);
            let cols = (self.width * p.h).div_ceil(8 * self.max_h);
            let blocks = if self.shift == 0 {
                p.blocks.len()
            } else {
                p.reduced.len() / (64 >> (2 * self.shift))
            };
            if blocks < (rows - 1) * p.stride + cols {
                return Err(invalid("missing JPEG block"));
            }
        }
        let count = self.planes.len();
        let convert_color = self.convert_color(params, adobe);
        match self.shift {
            1 => return self.reduced_image::<4>(&quant, convert_color, threads, &basis),
            2 => return self.reduced_image::<2>(&quant, convert_color, threads, &basis),
            3 => return self.reduced_image::<1>(&quant, convert_color, threads, &basis),
            _ => {}
        }
        let mut data = Vec::new();
        data.try_reserve_exact(self.output_len)
            .map_err(|_| limit())?;
        data.resize(self.output_len, 0);
        if count == 4 && self.max_h == 1 && self.max_v == 1 {
            pool::par_chunks_mut(&mut data, self.width * 32, threads, |my, rows| {
                self.four_band(my, rows, &basis, &quant, convert_color);
            });
        } else if convert_color && self.common_sampling() {
            let tables = [&quant[0], &quant[1], &quant[2]];
            pool::par_chunks_mut(
                &mut data,
                self.width * 24 * self.max_v,
                threads,
                |my, rows| {
                    if self.max_h == 1 {
                        self.color_band::<1>(my, rows, &basis, tables);
                    } else {
                        self.color_band::<2>(my, rows, &basis, tables);
                    }
                },
            );
        } else {
            for (p, q) in self.planes.iter_mut().zip(&quant) {
                pool::par_chunks_mut(&mut p.blocks, 512, threads, |_, blocks| {
                    for block in blocks {
                        transform(block, q, &basis, self.precision);
                    }
                });
            }
            pool::par_chunks_mut(&mut data, self.width * count, threads, |y, row| {
                if count == 1 {
                    for (i, chunk) in row.chunks_mut(8).enumerate() {
                        for (dst, &v) in chunk.iter_mut().zip(samples(&self.planes[0], i * 8, y)) {
                            *dst = v as u8;
                        }
                    }
                } else {
                    for (x, pixel) in row.chunks_exact_mut(count).enumerate() {
                        for (dst, p) in pixel.iter_mut().zip(&self.planes) {
                            *dst = samples(p, x * p.h / self.max_h, y * p.v / self.max_v)[0] as u8;
                        }
                        if convert_color {
                            let color = rgb(pixel[0].into(), pixel[1].into(), pixel[2].into());
                            pixel[..3].copy_from_slice(&if count == 4 {
                                color.map(|v| 255 - v)
                            } else {
                                color
                            });
                        }
                    }
                }
            });
        }
        Ok(DecodedJpeg {
            width: self.width as u32,
            height: self.height as u32,
            components: count as u8,
            data,
        })
    }
}

#[test]
fn integer_idct_matches_direct_cosine_synthesis() {
    let basis = basis();
    let mut state = 17u32;
    for precision in [8, 12] {
        for size in [1, 2, 8, 16, 32, 64] {
            for _ in 0..8 {
                let mut next = || {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 16) as u16
                };
                let q = std::array::from_fn(|_| 1 + next() % 10);
                let mut block = std::array::from_fn(|i| {
                    if i < size {
                        (next() % 51) as i16 - 25
                    } else {
                        0
                    }
                });
                let mut freq = [[0; 8]; 8];
                for (i, &natural) in ORDER.iter().enumerate() {
                    freq[natural / 8][natural % 8] = i32::from(q[i]) * i32::from(block[i]);
                }
                transform(&mut block, &q, &basis, precision);
                for (i, &value) in block.iter().enumerate() {
                    assert_eq!(value, exact(&freq, &basis, i % 8, i / 8, precision - 5));
                }
            }
        }
        let mut extreme = [i16::MIN; 64];
        transform(&mut extreme, &[u16::MAX; 64], &basis, precision);
        assert!(extreme.iter().all(|v| (0..=255).contains(v)));
    }
}

// Inverse zig-zag restricted to the top-left N x N square.
pub(super) fn indices(shift: u8) -> &'static [usize] {
    match shift {
        1 => &[0, 1, 5, 6, 2, 4, 7, 13, 3, 8, 12, 17, 9, 11, 18, 24],
        2 => &[0, 1, 2, 4],
        _ => &[0],
    }
}

// Average the T.81 cosine basis over each output footprint, discarding
// frequencies above the reduced Nyquist limit. Q12 keeps the two passes
// within i64 even for 16-bit quantizers: 16 * 2^31 * (sqrt(2)*4096)^2.
fn reduced_idct<const N: usize>(
    block: &mut [i16],
    q: &[i64; 16],
    basis: &[[i64; N]; N],
    precision: u8,
) {
    let shift = precision - 5;
    let dc = i64::from(block[0]) * q[0];
    if N == 1 || block[1..].iter().all(|&v| v == 0) {
        block.fill((128 + ((dc + (1 << (shift - 1))) >> shift)).clamp(0, 255) as i16);
        return;
    }
    let mut tmp = [[0i64; N]; N];
    for (v, row) in block.chunks_exact(N).enumerate() {
        let freq: [i64; N] = std::array::from_fn(|u| i64::from(row[u]) * q[v * N + u]);
        for (x, b) in basis.iter().enumerate() {
            tmp[x][v] = freq.iter().zip(b).map(|(a, b)| a * b).sum();
        }
    }
    let bits = shift + 24;
    for (y, b) in basis.iter().enumerate() {
        for (x, col) in tmp.iter().enumerate() {
            let value: i64 = col.iter().zip(b).map(|(a, b)| a * b).sum();
            block[y * N + x] = (128 + ((value + (1 << (bits - 1))) >> bits)).clamp(0, 255) as i16;
        }
    }
}

fn reduced_tables<const N: usize>(
    full: &Matrix,
    quant: &[Quant],
    shift: u8,
) -> ([[i64; N]; N], [[i64; 16]; 4]) {
    let factor = 8 / N;
    let basis = std::array::from_fn(|x| {
        std::array::from_fn(|u| {
            let sum: f64 = full[x * factor..][..factor].iter().map(|b| b[u]).sum();
            (sum * 4096. / factor as f64).round() as i64
        })
    });
    let mut tables = [[0i64; 16]; 4];
    for (q, table) in tables.iter_mut().zip(quant) {
        for (dst, &k) in q.iter_mut().zip(indices(shift)) {
            *dst = i64::from(table[k]);
        }
    }
    (basis, tables)
}

impl Frame {
    fn reduced_image<const N: usize>(
        self,
        quant: &[Quant],
        convert: bool,
        threads: usize,
        full: &Matrix,
    ) -> NovaResult<DecodedJpeg> {
        let factor = 8 / N;
        let width = self.width.div_ceil(factor);
        let height = self.height.div_ceil(factor);
        let count = self.planes.len();
        // Keep small reduced planes local. Thread startup dominates DC-only
        // reconstruction for even moderately sized input frames.
        let threads = threads.min(1 + width * height / 100_000);
        let (basis, tables) = reduced_tables::<N>(full, quant, self.shift);
        let mut data = Vec::new();
        // Full interleaved size was checked against the budget in Frame::read.
        let len = width * height * count;
        data.try_reserve_exact(len).map_err(|_| limit())?;
        data.resize(len, 0);
        // A band spans one MCU row. Reconstruct only visible blocks,
        // writing samples directly into the interleaved destination.
        let stride = width * count;
        pool::par_chunks_mut(&mut data, stride * N * self.max_v, threads, |my, band| {
            for (channel, p) in self.planes.iter().enumerate() {
                // In the reduced path each sampling ratio is 1 or 2.
                let hx = usize::from(p.h != self.max_h);
                let vy = usize::from(p.v != self.max_v);
                let span = N << hx;
                for (dy, rows) in band.chunks_mut(stride * (N << vy)).enumerate() {
                    let first = (my * p.v + dy) * p.stride;
                    for (bx, x) in (0..width).step_by(span).enumerate() {
                        let mut block = [0i16; 16];
                        let at = (first + bx) * N * N;
                        let block = &mut block[..N * N];
                        block.copy_from_slice(&p.reduced[at..at + N * N]);
                        reduced_idct::<N>(block, &tables[channel], &basis, self.precision);
                        let end = (x + span).min(width) * count;
                        for (y, row) in rows.chunks_exact_mut(stride).enumerate() {
                            let src = &block[(y >> vy) * N..];
                            for (i, pixel) in
                                row[x * count..end].chunks_exact_mut(count).enumerate()
                            {
                                pixel[channel] = src[i >> hx] as u8;
                            }
                        }
                    }
                }
            }
            if convert {
                for pixel in band.chunks_exact_mut(count) {
                    let color = rgb(pixel[0].into(), pixel[1].into(), pixel[2].into());
                    pixel[..3].copy_from_slice(&if count == 4 {
                        color.map(|v| 255 - v)
                    } else {
                        color
                    });
                }
            }
        });
        Ok(DecodedJpeg {
            width: width as u32,
            height: height as u32,
            components: count as u8,
            data,
        })
    }
}

impl DecodedJpeg {
    // The destination always precedes the next unread rectangle.
    pub(super) fn box_reduce(&mut self, factor: usize) {
        let (w, h, c) = (
            self.width as usize,
            self.height as usize,
            self.components as usize,
        );
        let mut dst = 0;
        for y in (0..h).step_by(factor) {
            for x in (0..w).step_by(factor) {
                let dx = factor.min(w - x);
                let dy = factor.min(h - y);
                let n = dx * dy;
                let mut sums = [0usize; 4];
                for j in y..y + dy {
                    for pixel in self.data[(j * w + x) * c..][..dx * c].chunks_exact(c) {
                        for (sum, &v) in sums.iter_mut().zip(pixel) {
                            *sum += usize::from(v);
                        }
                    }
                }
                for &sum in &sums[..c] {
                    self.data[dst] = ((sum + n / 2) / n) as u8;
                    dst += 1;
                }
            }
        }
        self.data.truncate(dst);
        self.width = w.div_ceil(factor) as u32;
        self.height = h.div_ceil(factor) as u32;
    }
}
