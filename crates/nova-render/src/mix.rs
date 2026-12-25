//! Compositing of rows of pixels (ISO 32000-1 §11.3.6).
//!
//! `nova_color` has the general formula for every blend mode. The simplest modes, which are by far
//! the most used ones, are computed here several components at a time, with the same result.

use nova_color::{BlendMode, composite_src_over};

/// Composites the colour and alpha that `source` gives for each pixel over `pixels`: RGBA with
/// straight alpha.
pub(crate) fn composite(
    pixels: &mut [f32],
    mode: BlendMode,
    source: impl Fn(usize) -> ([f32; 3], f32),
) {
    match mode {
        BlendMode::Normal => each(pixels, source, |_, s| s),
        BlendMode::Multiply => each(pixels, source, |b, s| b * s),
        BlendMode::Screen => each(pixels, source, |b, s| b + s - b * s),
        BlendMode::Overlay => each(pixels, source, |b, s| hard_light(s, b)),
        BlendMode::Darken => each(pixels, source, f32::min),
        BlendMode::Lighten => each(pixels, source, f32::max),
        BlendMode::HardLight => each(pixels, source, hard_light),
        BlendMode::Difference => each(pixels, source, |b, s| (b - s).abs()),
        BlendMode::Exclusion => each(pixels, source, |b, s| b + s - 2.0 * b * s),
        _ => {
            for (i, px) in pixels.chunks_exact_mut(4).enumerate() {
                let (color, alpha) = source(i);
                if alpha <= 0.0 {
                    continue;
                }
                let below = [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])];
                let color = color.map(f64::from);
                let alpha = f64::from(alpha);
                let (rgb, alpha) = composite_src_over(below, f64::from(px[3]), color, alpha, mode);
                for (out, c) in px.iter_mut().zip(rgb) {
                    *out = c as f32;
                }
                px[3] = alpha as f32;
            }
        }
    }
}

#[inline(always)]
fn hard_light(b: f32, s: f32) -> f32 {
    let dark = 2.0 * b * s;
    let light = 1.0 - 2.0 * (1.0 - b) * (1.0 - s);
    if s <= 0.5 { dark } else { light }
}

#[inline(always)]
fn each(
    pixels: &mut [f32],
    source: impl Fn(usize) -> ([f32; 3], f32),
    blend: impl Fn(f32, f32) -> f32,
) {
    for (i, px) in pixels.chunks_exact_mut(4).enumerate() {
        let ([r, g, b], a) = source(i);
        let below = [px[0], px[1], px[2], px[3]];
        let alpha = a + below[3] * (1.0 - a);
        let share = if alpha > 0.0 { a / alpha } else { 0.0 };
        let over = |s: f32, b: f32| {
            let color = s + (blend(b, s) - s) * below[3];
            b + (color - b) * share
        };
        let result = [
            over(r, below[0]),
            over(g, below[1]),
            over(b, below[2]),
            alpha,
        ];
        px.copy_from_slice(&result);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_mode_follows_the_general_formula() {
        let levels = [0.0f32, 0.2, 0.5, 0.75, 1.0];
        let mut pixels = Vec::new();
        for r in levels {
            for g in levels {
                for a in levels {
                    pixels.extend([r, g, 1.0 - r, a]);
                }
            }
        }
        let modes = [
            "Normal",
            "Multiply",
            "Screen",
            "Overlay",
            "Darken",
            "Lighten",
            "ColorDodge",
            "ColorBurn",
            "HardLight",
            "SoftLight",
            "Difference",
            "Exclusion",
            "Hue",
            "Saturation",
            "Color",
            "Luminosity",
        ];
        for mode in modes.map(|m| BlendMode::from_name(m.as_bytes()).unwrap()) {
            for (alpha, color) in levels
                .iter()
                .flat_map(|a| [[0.3f32, 0.9, 0.0], [1.0, 0.5, 0.6]].map(|c| (*a, c)))
            {
                let mut found = pixels.clone();
                composite(&mut found, mode, |_| (color, alpha));
                for (px, below) in found.chunks_exact(4).zip(pixels.chunks_exact(4)) {
                    let rgb = [below[0], below[1], below[2]].map(f64::from);
                    let (rgb, a) = composite_src_over(
                        rgb,
                        f64::from(below[3]),
                        color.map(f64::from),
                        f64::from(alpha),
                        mode,
                    );
                    assert!((f64::from(px[3]) - a).abs() < 1e-6);
                    // The colour of what is transparent does not matter.
                    let same = px
                        .iter()
                        .zip(rgb)
                        .all(|(p, c)| (f64::from(*p) - c).abs() < 1e-6);
                    assert!(same || a == 0.0, "{mode:?} {below:?}: {px:?} {rgb:?}");
                }
            }
        }
    }
}
