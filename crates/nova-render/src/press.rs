//! Bytes of DeviceCMYK converted to sRGB, several pixels at a time.

use nova_color::{swop_ink_coverage, swop_inks_to_linear};

/// Pixels that are computed at a time.
const LANES: usize = 16;

/// What the inks of an image look like on paper.
#[derive(Clone)]
pub(crate) struct Press {
    /// How much paper each ink covers, after `/Decode`.
    areas: Vec<[f32; 256]>,
    /// The light that paper reflects is a sum with one term per combination of inks, which has the
    /// product of their areas. Bit `i` of the index stands for ink `i`.
    terms: [[f32; 3]; 16],
    /// Bytes of sRGB by linear light.
    light: Vec<u8>,
}

impl Press {
    /// `steps` has the minimum of each component and what each unit of its samples adds to it.
    pub(crate) fn new(steps: &[(f64, f64)], light: Vec<u8>) -> Self {
        let table = |&(lo, step): &(f64, f64)| {
            std::array::from_fn(|v| swop_ink_coverage(lo + v as f64 * step) as f32)
        };
        // Solid inks are out of the range of sRGB, but not half of them.
        let mut terms: [[f64; 3]; 16] = std::array::from_fn(|i| {
            let area = |ink: usize| if i >> ink & 1 == 1 { 0.5 } else { 0.0 };
            swop_inks_to_linear(std::array::from_fn(area))
        });
        let levels = (light.len() - 1) as f64;
        for ink in 0..4 {
            for i in (0..16).filter(|i| i >> ink & 1 == 1) {
                let without = terms[i ^ (1 << ink)];
                for (term, without) in terms[i].iter_mut().zip(without) {
                    *term = (*term - without) * 2.0;
                }
            }
        }
        Self {
            areas: steps.iter().map(table).collect(),
            terms: terms.map(|t| t.map(|v| (v * levels) as f32)),
            light,
        }
    }

    /// Converts four bytes per pixel.
    pub(crate) fn convert(&self, samples: &[u8], out: &mut [[u8; 4]]) {
        let mut last: (&[u8], [[u8; 4]; LANES]) = (&[], [[0; 4]; LANES]);
        for (out, samples) in out.chunks_mut(LANES).zip(samples.chunks(LANES * 4)) {
            // Many images have areas of a single colour, such as white.
            if samples != last.0 {
                last = (samples, self.pixels(samples));
            }
            out.copy_from_slice(&last.1[..out.len()]);
        }
    }

    fn pixels(&self, samples: &[u8]) -> [[u8; 4]; LANES] {
        let mut inks = [[0.0f32; LANES]; 4];
        for (i, pixel) in samples.chunks_exact(4).enumerate().take(LANES) {
            for (ink, (area, v)) in inks.iter_mut().zip(self.areas.iter().zip(pixel)) {
                ink[i] = area[usize::from(*v)];
            }
        }
        let mut out = [[255; 4]; LANES];
        for channel in 0..3 {
            let sums = add_terms(&self.terms.map(|t| t[channel]), &inks);
            for (px, v) in out.iter_mut().zip(sums) {
                px[channel] = self.light[usize::from(v).min(self.light.len() - 1)];
            }
        }
        out
    }
}

/// Sum of all the terms for each pixel, rounded.
#[inline(never)]
fn add_terms(terms: &[f32; 16], [c, m, y, k]: &[[f32; LANES]; 4]) -> [u16; LANES] {
    let t = terms;
    let mut out = [0; LANES];
    // Written in full because that way it is computed for several pixels at a time.
    for i in 0..LANES {
        let (c, m, y, k) = (c[i], m[i], y[i], k[i]);
        let light = (t[0] + t[1] * c + (t[2] + t[3] * c) * m)
            + (t[4] + t[5] * c + (t[6] + t[7] * c) * m) * y;
        let dark = (t[8] + t[9] * c + (t[10] + t[11] * c) * m)
            + (t[12] + t[13] * c + (t[14] + t[15] * c) * m) * y;
        out[i] = (light + dark * k + 0.5) as u16;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_color::{cmyk_to_srgb_swop, linear_to_srgb};

    #[test]
    fn bytes_are_the_same_as_converting_each_colour() {
        const LEVELS: usize = 4096;
        let byte = |v: f64| (v * 255.0 + 0.5) as u8;
        let light = (0..=LEVELS).map(|v| byte(linear_to_srgb(v as f64 / LEVELS as f64)));
        let light: Vec<u8> = light.collect();
        for backwards in [false, true] {
            let step = match backwards {
                false => (0.0, 1.0 / 255.0),
                true => (1.0, -1.0 / 255.0),
            };
            let press = Press::new(&[step; 4], light.clone());
            // All the combinations of some levels, with a row that ends inside of a group.
            let levels = [0u8, 1, 40, 128, 200, 254, 255];
            let samples: Vec<u8> = (0..levels.len().pow(4))
                .flat_map(|i| [1, 7, 49, 343].map(|n| levels[i / n % levels.len()]))
                .collect();
            let mut out = vec![[0; 4]; samples.len() / 4];
            press.convert(&samples, &mut out);
            for (px, s) in out.iter().zip(samples.chunks_exact(4)) {
                let ink = |i: usize| step.0 + f64::from(s[i]) * step.1;
                let expected = cmyk_to_srgb_swop(ink(0), ink(1), ink(2), ink(3)).map(byte);
                assert_eq!(px[3], 255);
                for (a, b) in px.iter().zip(expected) {
                    assert!(a.abs_diff(b) <= 1, "{s:?}: {px:?} {expected:?}");
                }
            }
            assert_eq!(out[if backwards { out.len() - 1 } else { 0 }], [255; 4]);
        }
    }
}
