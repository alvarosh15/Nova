use super::{Block, DctParams, DecodedJpeg, Frame, Quant};
use crate::{NovaResult, invalid, limit};
use std::f64::consts::{PI, SQRT_2};

// T.81 A.3.3 zig-zag index -> row-major frequency index.
const ORDER: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

type Matrix = [[f64; 8]; 8];

fn basis() -> Matrix {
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

// Separable inverse transform, T.81 A.3.3. Reuse the coefficient block for
// spatial samples. For 12-bit input reduce to the public 8-bit sample format.
fn transform(block: &mut Block, q: &Quant, basis: &Matrix, precision: u8) {
    let scale = 1u16 << (precision - 8);
    let sample = |value: f64| {
        ((value / (8.0 * f64::from(scale)) + 128.0)
            .round()
            .clamp(0.0, 255.0)) as i16
    };
    if block[1..].iter().all(|&x| x == 0) {
        let dc = sample(f64::from(block[0]) * f64::from(q[0]));
        block.fill(dc);
        return;
    }
    let mut freq = [[0.0; 8]; 8];
    for (i, &natural) in ORDER.iter().enumerate() {
        freq[natural / 8][natural % 8] = f64::from(block[i]) * f64::from(q[i]);
    }
    let mut tmp = [[0.0; 8]; 8];
    for (v, row) in freq.iter().enumerate() {
        for (x, b) in basis.iter().enumerate() {
            tmp[x][v] = dot(row, b);
        }
    }
    for (y, b) in basis.iter().enumerate() {
        for (x, col) in tmp.iter().enumerate() {
            block[y * 8 + x] = sample(dot(col, b));
        }
    }
}

fn convert(p: &mut [u8]) {
    let y = f64::from(p[0]);
    let cb = f64::from(p[1]) - 128.0;
    let cr = f64::from(p[2]) - 128.0;
    let rgb = [
        y + 1.402 * cr,
        y - 0.344136 * cb - 0.714136 * cr,
        y + 1.772 * cb,
    ];
    for (i, value) in rgb.into_iter().enumerate() {
        let sample = value.round().clamp(0.0, 255.0) as u8;
        p[i] = if p.len() == 4 { 255 - sample } else { sample };
    }
}

impl Frame {
    pub(super) fn render(
        mut self,
        params: &DctParams,
        adobe: Option<u8>,
    ) -> NovaResult<DecodedJpeg> {
        let basis = basis();
        for p in &mut self.planes {
            let q = p
                .quant
                .as_ref()
                .ok_or_else(|| invalid("missing JPEG component scan"))?;
            for block in &mut p.blocks {
                transform(block, q, &basis, self.precision);
            }
        }
        let count = self.planes.len();
        // An Adobe APP14 marker takes precedence over PDF ColorTransform.
        let convert_color = match (count, adobe) {
            (1, _) => false,
            (3, Some(t)) => t == 1,
            (4, Some(t)) => t == 2,
            // Without an explicit PDF transform, respect the common SOF
            // convention for literal RGB. Numeric IDs still default to YCbCr.
            (3, None) if params.color_transform.is_none() => {
                !self.planes.iter().map(|p| p.id).eq(*b"RGB")
            }
            _ => params.color_transform == Some(1),
        };
        let mut data = Vec::new();
        data.try_reserve_exact(self.output_len)
            .map_err(|_| limit())?;
        for y in 0..self.height {
            for x in 0..self.width {
                let mut pixel = [0; 4];
                for (i, p) in self.planes.iter().enumerate() {
                    let sx = x * p.h / self.max_h;
                    let sy = y * p.v / self.max_v;
                    let index = sy / 8 * p.stride + sx / 8;
                    let block = p
                        .blocks
                        .get(index)
                        .ok_or_else(|| invalid("missing JPEG block"))?;
                    pixel[i] = block[sy % 8 * 8 + sx % 8] as u8;
                }
                let pixel = &mut pixel[..count];
                if convert_color {
                    convert(pixel);
                }
                data.extend_from_slice(pixel);
            }
        }
        Ok(DecodedJpeg {
            width: self.width as u32,
            height: self.height as u32,
            components: count as u8,
            data,
        })
    }
}
