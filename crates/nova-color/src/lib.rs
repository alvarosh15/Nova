//! PDF color spaces (ISO 32000-1 §8.6) and transparency blend modes / compositing (§11.3–§11.4).

#![forbid(unsafe_code)]

pub mod blend;
pub mod space;

pub use blend::{
    BlendMode, CmykKnockoutState, KnockoutState, blend_channel, blend_cmyk, blend_rgb, clip_color,
    composite_isolated_group, composite_knockout_step, composite_knockout_step_cmyk,
    composite_non_isolated_group, composite_src_over, composite_src_over_cmyk, lum,
    remove_group_backdrop, remove_group_backdrop_cmyk, sat, set_lum, set_sat,
};
pub use nova_core::{Budget, NovaError, NovaResult};
pub use space::{
    ColorSpace, D50_WHITE_POINT, D65_WHITE_POINT, cmyk_to_srgb, ink_coverage, inks_to_linear,
    linear_to_srgb, solid_inks_linear, srgb_to_cmyk, srgb_to_linear, xyz_to_srgb,
};

/// Non-premultiplied sRGB color with channels in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rgb {
    pub r: f64,
    pub g: f64,
    pub b: f64,
}

impl Rgb {
    pub const BLACK: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 0.0,
    };
    pub const WHITE: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 1.0,
    };

    pub const fn new(r: f64, g: f64, b: f64) -> Self {
        Self { r, g, b }
    }

    pub const fn from_array(rgb: [f64; 3]) -> Self {
        Self {
            r: rgb[0],
            g: rgb[1],
            b: rgb[2],
        }
    }

    pub const fn to_array(self) -> [f64; 3] {
        [self.r, self.g, self.b]
    }

    /// Clamps each channel to `[0.0, 1.0]`, replacing NaN with `0.0`.
    pub fn clamp(self) -> Self {
        Self {
            r: clamp01(self.r),
            g: clamp01(self.g),
            b: clamp01(self.b),
        }
    }

    /// Converts to packed 8-bit `[R, G, B]` with nearest-integer rounding.
    pub fn to_u8(self) -> [u8; 3] {
        rgb_to_u8(self.to_array())
    }
}

impl From<[f64; 3]> for Rgb {
    fn from(value: [f64; 3]) -> Self {
        Self::from_array(value)
    }
}

impl From<Rgb> for [f64; 3] {
    fn from(value: Rgb) -> Self {
        value.to_array()
    }
}

#[inline]
fn clamp01(v: f64) -> f64 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

/// Converts an `[f64; 3]` RGB triple in `[0.0, 1.0]` to 8-bit `[u8; 3]`.
#[inline]
pub fn rgb_to_u8(rgb: [f64; 3]) -> [u8; 3] {
    [
        (clamp01(rgb[0]) * 255.0 + 0.5) as u8,
        (clamp01(rgb[1]) * 255.0 + 0.5) as u8,
        (clamp01(rgb[2]) * 255.0 + 0.5) as u8,
    ]
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nova_ps::{ExponentialFunction, PdfFunction, PostScriptFunction, SampledFunction};

    use super::*;

    fn approx(a: f64, b: f64, eps: f64) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} ≈ {b} (diff {}, eps {eps})",
            (a - b).abs()
        );
    }

    fn approx_rgb(a: [f64; 3], b: [f64; 3], eps: f64) {
        for i in 0..3 {
            approx(a[i], b[i], eps);
        }
    }

    // ========================================================================
    // Rgb & Basic Device Color Spaces
    // ========================================================================

    #[test]
    fn rgb_to_u8_clamps_and_rounds() {
        assert_eq!(Rgb::new(0.0, 0.5, 1.0).to_u8(), [0, 128, 255]);
        assert_eq!(rgb_to_u8([-0.5, f64::NAN, 1.5]), [0, 0, 255]);
    }

    #[test]
    fn device_color_spaces_and_defaults() {
        let budget = Budget::default();

        assert_eq!(ColorSpace::DeviceGray.num_components(), 1);
        assert_eq!(ColorSpace::DeviceGray.default_color(), vec![0.0]);
        assert_eq!(
            ColorSpace::DeviceGray.to_rgb(&[0.4], &budget).unwrap(),
            [0.4, 0.4, 0.4]
        );

        assert_eq!(ColorSpace::DeviceRGB.num_components(), 3);
        assert_eq!(ColorSpace::DeviceRGB.default_color(), vec![0.0, 0.0, 0.0]);
        assert_eq!(
            ColorSpace::DeviceRGB
                .to_rgb(&[0.2, 0.5, 0.9], &budget)
                .unwrap(),
            [0.2, 0.5, 0.9]
        );

        // DeviceCMYK default is black (0, 0, 0, 1)!
        assert_eq!(ColorSpace::DeviceCMYK.num_components(), 4);
        assert_eq!(
            ColorSpace::DeviceCMYK.default_color(),
            vec![0.0, 0.0, 0.0, 1.0]
        );
        // Black ink on paper reflects some light: what L* 16 has over the L* 8.71 of the four inks,
        // relative to what the paper, L* 95, has over them.
        let y = |l_star: f64| ((l_star + 16.0) / 116.0).powi(3);
        let four_inks = 8.71 * 27.0 / 24389.0;
        let light = linear_to_srgb((y(16.0) - four_inks) / (y(95.0) - four_inks));
        let black = ColorSpace::DeviceCMYK.to_rgb(&ColorSpace::DeviceCMYK.default_color(), &budget);
        approx_rgb(black.unwrap(), [light; 3], 0.01);
        approx_rgb(
            ColorSpace::DeviceCMYK
                .to_rgb(&[0.0, 0.0, 0.0, 0.0], &budget)
                .unwrap(),
            [1.0, 1.0, 1.0],
            1e-12,
        );
        // Smoothness check: (0.6, 0, 0, 0.5) != (1.0, 0, 0, 0.5)
        let c1 = ColorSpace::DeviceCMYK
            .to_rgb(&[0.6, 0.0, 0.0, 0.5], &budget)
            .unwrap();
        let c2 = ColorSpace::DeviceCMYK
            .to_rgb(&[1.0, 0.0, 0.0, 0.5], &budget)
            .unwrap();
        assert!(c1[0] > c2[0] + 0.1, "{c1:?} {c2:?}");
    }

    // ========================================================================
    // Indexed, Separation, DeviceN, IccBased, Pattern
    // ========================================================================

    #[test]
    fn indexed_lookup_and_decode_remapping() {
        let budget = Budget::default();
        let cs = ColorSpace::Indexed {
            base: Box::new(ColorSpace::DeviceRGB),
            hival: 2,
            lookup: vec![255, 0, 0, 0, 255, 0, 0, 0, 255],
        };
        assert_eq!(cs.num_components(), 1);
        approx_rgb(cs.eval_index(0, &budget).unwrap(), [1.0, 0.0, 0.0], 1e-12);
        approx_rgb(cs.eval_index(1, &budget).unwrap(), [0.0, 1.0, 0.0], 1e-12);
        approx_rgb(cs.eval_index(2, &budget).unwrap(), [0.0, 0.0, 1.0], 1e-12);
        // Clamping above hival
        approx_rgb(cs.eval_index(99, &budget).unwrap(), [0.0, 0.0, 1.0], 1e-12);
        // /Decode remapping: 1-bit image with Decode [2, 0] flips sample 0 -> index 2, sample 1 -> index 0
        approx_rgb(
            cs.eval_indexed_sample(0, 1, Some((2.0, 0.0)), &budget)
                .unwrap(),
            [0.0, 0.0, 1.0],
            1e-12,
        );
        approx_rgb(
            cs.eval_indexed_sample(1, 1, Some((2.0, 0.0)), &budget)
                .unwrap(),
            [1.0, 0.0, 0.0],
            1e-12,
        );

        // Truncated lookup returns clean error instead of panicking
        let bad = ColorSpace::Indexed {
            base: Box::new(ColorSpace::DeviceRGB),
            hival: 5,
            lookup: vec![0, 0, 0],
        };
        assert!(bad.eval_index(3, &budget).is_err());

        // Indexed over Lab maps lookup bytes into [0..100, -100..100, -100..100]
        let indexed_lab = ColorSpace::Indexed {
            base: Box::new(ColorSpace::Lab {
                white_point: D65_WHITE_POINT,
                black_point: [0.0, 0.0, 0.0],
                range: [-100.0, 100.0, -100.0, 100.0],
            }),
            hival: 1,
            // Index 0: L*=0 (0), a*=0 (~128), b*=0 (~128); Index 1: L*=100 (255), a*=0 (128), b*=0 (128)
            lookup: vec![0, 128, 128, 255, 128, 128],
        };
        approx_rgb(
            indexed_lab.eval_index(0, &budget).unwrap(),
            [0.0, 0.0, 0.0],
            0.02,
        );
        approx_rgb(
            indexed_lab.eval_index(1, &budget).unwrap(),
            [1.0, 1.0, 1.0],
            0.02,
        );

        // Nested Indexed inside Indexed is rejected cleanly
        let nested_idx = ColorSpace::Indexed {
            base: Box::new(cs),
            hival: 0,
            lookup: vec![0],
        };
        assert!(nested_idx.eval_index(0, &budget).is_err());
    }

    #[test]
    fn separation_and_devicen_with_tint_transform() {
        let budget = Budget::default();
        // Pantone red -> RGB via Type 2 tint transform: tint 0 = white, tint 1 = red
        let tint_fn = Arc::new(PdfFunction::Exponential(
            ExponentialFunction::new(
                (0.0, 1.0),
                Some(vec![(0.0, 1.0); 3]),
                vec![1.0, 1.0, 1.0],
                vec![1.0, 0.0, 0.0],
                1.0,
            )
            .unwrap(),
        ));
        let sep = ColorSpace::Separation {
            name: b"PantoneRed".to_vec(),
            alternate: Box::new(ColorSpace::DeviceRGB),
            tint_transform: Arc::clone(&tint_fn),
        };
        assert_eq!(sep.default_color(), vec![1.0]);
        assert!(!sep.is_none_separation());
        approx_rgb(sep.to_rgb(&[0.5], &budget).unwrap(), [1.0, 0.5, 0.5], 1e-12);

        // /None separation
        let sep_none = ColorSpace::Separation {
            name: b"None".to_vec(),
            alternate: Box::new(ColorSpace::DeviceRGB),
            tint_transform: Arc::clone(&tint_fn),
        };
        assert!(sep_none.is_none_separation());
        approx_rgb(
            sep_none.to_rgb(&[1.0], &budget).unwrap(),
            [1.0, 1.0, 1.0],
            1e-12,
        );

        // /All separation
        let sep_all = ColorSpace::Separation {
            name: b"All".to_vec(),
            alternate: Box::new(ColorSpace::DeviceRGB),
            tint_transform: tint_fn,
        };
        approx_rgb(
            sep_all.to_rgb(&[0.75], &budget).unwrap(),
            [0.25, 0.25, 0.25],
            1e-12,
        );

        let registration = ColorSpace::Separation {
            name: b"All".to_vec(),
            alternate: Box::new(ColorSpace::DeviceCMYK),
            tint_transform: Arc::new(PdfFunction::Exponential(
                ExponentialFunction::new((0.0, 1.0), None, vec![0.0; 4], vec![1.0; 4], 1.0)
                    .unwrap(),
            )),
        };
        approx_rgb(
            registration.to_rgb(&[0.5], &budget).unwrap(),
            cmyk_to_srgb(0.5, 0.5, 0.5, 0.5),
            1e-12,
        );

        // DeviceN (2 colorants -> DeviceRGB via Type 4 PS function)
        let dn_fn = Arc::new(PdfFunction::PostScript(
            PostScriptFunction::parse(
                vec![(0.0, 1.0), (0.0, 1.0)],
                vec![(0.0, 1.0); 3],
                b"{ 1 exch sub exch 1 exch sub exch 0.5 }",
            )
            .unwrap(),
        ));
        let dn = ColorSpace::DeviceN {
            names: vec![b"Cyan".to_vec(), b"Yellow".to_vec()],
            alternate: Box::new(ColorSpace::DeviceRGB),
            tint_transform: dn_fn,
        };
        assert_eq!(dn.num_components(), 2);
        assert_eq!(dn.default_color(), vec![1.0, 1.0]);
        approx_rgb(
            dn.to_rgb(&[0.2, 0.4], &budget).unwrap(),
            [0.8, 0.6, 0.5],
            1e-12,
        );
    }

    #[test]
    fn devicen_with_none_colorant_and_zero_width_domain() {
        let budget = Budget::default();
        // Mirrors `/DeviceN [/Spot /None /Black] /DeviceCMYK` with Type 0 Domain [0 1 0 0 0 1].
        let samples = vec![
            0x00, 0x00, 0x00, 0x00, 0xff, 0x33, 0xb8, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x33,
            0xb8, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0x33, 0xb8, 0xff, 0x00, 0x00, 0x00, 0xff,
            0xff, 0x33, 0xb8, 0xff,
        ];
        let tint_fn = Arc::new(PdfFunction::Sampled(
            SampledFunction::new(
                vec![(0.0, 1.0), (0.0, 0.0), (0.0, 1.0)],
                vec![(0.0, 1.0); 4],
                vec![2, 2, 2],
                8,
                1,
                None,
                None,
                samples,
            )
            .unwrap(),
        ));
        let dn = ColorSpace::DeviceN {
            names: vec![b"Spot".to_vec(), b"None".to_vec(), b"Black".to_vec()],
            alternate: Box::new(ColorSpace::DeviceCMYK),
            tint_transform: tint_fn,
        };
        assert!(!dn.is_none_separation());
        let left = rgb_to_u8(dn.to_rgb(&[0.5, 0.0, 0.0], &budget).unwrap());
        let right = rgb_to_u8(dn.to_rgb(&[0.0, 0.0, 1.0], &budget).unwrap());
        let cmyk = |c: [f64; 4]| rgb_to_u8(cmyk_to_srgb(c[0], c[1], c[2], c[3]));
        // Half of the samples ff, 33, b8 and 00.
        assert_eq!(left, cmyk([0.5, 0.1, 184.0 / 510.0, 0.0]));
        assert_eq!(right, cmyk([0.0, 0.0, 0.0, 1.0]));
        // Non-zero tint on the `/None` channel with zero-width domain [0, 0] clamps cleanly.
        assert_eq!(
            rgb_to_u8(dn.to_rgb(&[0.5, 0.9, 0.0], &budget).unwrap()),
            left
        );
    }

    /// CIELAB (D50) of paper with some percentages of ink, relative to nothing but the perfect
    /// white, as instruments measure it.
    fn printed_lab(inks: [u32; 4]) -> [f64; 3] {
        // The paper and the black that `solid_inks_linear` takes as white and black.
        let g = |x: f64| x.powi(3);
        let paper = [g(111.0 / 116.0), g(111.0 / 116.0), g(111.0 / 116.0 + 0.01)];
        let f = 24.71 / 116.0;
        let black = [
            g(f - 0.07 / 500.0),
            g(f),
            (f - 2.06 / 200.0 - 4.0 / 29.0) * 108.0 / 841.0,
        ];
        let coverage: [f64; 4] =
            std::array::from_fn(|i| ink_coverage(i, f64::from(inks[i]) / 100.0));
        let areas = |i: usize| -> f64 {
            let area = |ink: usize| match i >> ink & 1 {
                0 => 1.0 - coverage[ink],
                _ => coverage[ink],
            };
            (0..4).map(area).product()
        };
        let mut rgb = [0.0; 3];
        for (i, solid) in solid_inks_linear().iter().enumerate() {
            for (sum, v) in rgb.iter_mut().zip(solid) {
                *sum += v * areas(i);
            }
        }
        // Linear sRGB to XYZ, already adapted to D50 (Bradford), as in the sRGB profile of the ICC.
        let to_xyz = [
            [0.4360747, 0.3850649, 0.1430804],
            [0.2225045, 0.7168786, 0.0606169],
            [0.0139322, 0.0971045, 0.7141733],
        ];
        let f: [f64; 3] = std::array::from_fn(|i| {
            let v: f64 = to_xyz[i].iter().zip(rgb).map(|(m, v)| m * v).sum();
            let t = v / D50_WHITE_POINT[i] * (paper[i] - black[i]) + black[i];
            if t > (6.0f64 / 29.0).powi(3) {
                t.cbrt()
            } else {
                t * 841.0 / 108.0 + 4.0 / 29.0
            }
        });
        [
            116.0 * f[1] - 16.0,
            500.0 * (f[0] - f[1]),
            200.0 * (f[1] - f[2]),
        ]
    }

    fn difference(a: [f64; 3], b: [f64; 3]) -> f64 {
        let squares = a.iter().zip(b).map(|(a, b)| (a - b).powi(2));
        squares.sum::<f64>().sqrt()
    }

    #[test]
    fn solid_inks_have_the_colours_of_iso_12647_2() {
        // Aims for coated paper, white backing, of ISO 12647-2:2004/Amd 1:2007, and overprints with
        // black of the characterization data FOGRA39L.
        for (inks, lab) in [
            ([0, 0, 0, 0], [95.0, 0.0, -2.0]),
            ([100, 0, 0, 0], [55.0, -37.0, -50.0]),
            ([0, 100, 0, 0], [48.0, 74.0, -3.0]),
            ([0, 0, 100, 0], [89.0, -5.0, 93.0]),
            ([0, 0, 0, 100], [16.0, 0.0, 0.0]),
            ([0, 100, 100, 0], [47.0, 68.0, 48.0]),
            ([100, 0, 100, 0], [50.0, -65.0, 27.0]),
            ([100, 100, 0, 0], [24.0, 22.0, -46.0]),
            ([100, 100, 100, 0], [23.0, 0.0, 0.0]),
            ([0, 100, 0, 100], [10.42, 13.93, 1.35]),
            ([100, 100, 100, 100], [8.71, -0.07, 2.06]),
        ] {
            let found = printed_lab(inks);
            assert!(difference(found, lab) < 0.05, "{inks:?}: {found:?} {lab:?}");
        }
    }

    #[test]
    fn tints_are_near_the_measured_ones() {
        // Patches of FOGRA39L. Over the 1617 of them, the mean difference is 2.7 and the largest 6.5.
        for (inks, lab) in [
            ([40, 0, 0, 0], [79.72, -12.53, -21.75]),
            ([80, 0, 0, 0], [62.55, -29.07, -42.07]),
            ([0, 40, 0, 0], [76.42, 25.78, -6.91]),
            ([0, 80, 0, 0], [55.80, 59.52, -5.94]),
            ([0, 0, 40, 0], [92.19, -3.47, 31.15]),
            ([0, 0, 0, 40], [69.28, 0.00, -1.35]),
            ([0, 0, 0, 80], [36.62, 0.00, -0.52]),
            ([20, 40, 0, 0], [70.28, 18.36, -14.99]),
            ([30, 30, 0, 0], [71.61, 7.76, -18.70]),
            ([20, 100, 0, 0], [43.06, 65.24, -11.94]),
        ] {
            let found = printed_lab(inks);
            assert!(difference(found, lab) < 6.5, "{inks:?}: {found:?} {lab:?}");
        }
        // The increase at 40 % that the registry gives too.
        for (ink, more) in [0.140, 0.123, 0.131, 0.160].into_iter().enumerate() {
            assert!((ink_coverage(ink, 0.4) - 0.4 - more).abs() < 0.01);
            assert_eq!([0.0, 1.0].map(|t| ink_coverage(ink, t)), [0.0, 1.0]);
        }
    }

    #[test]
    fn paper_is_white_and_all_the_inks_are_black() {
        let rgb = |c: [f64; 4]| rgb_to_u8(cmyk_to_srgb(c[0], c[1], c[2], c[3]));
        assert_eq!(rgb([0.0; 4]), [255; 3]);
        assert_eq!(rgb([1.0; 4]), [0; 3]);
        // Solid cyan is out of sRGB, but not its tints.
        assert_eq!(rgb([1.0, 0.0, 0.0, 0.0])[0], 0);
        let ramp = [0.0, 0.2, 0.4].map(|c| cmyk_to_srgb(c, 0.0, 0.0, 0.0));
        assert!(ramp.windows(2).all(|c| (0..3).all(|i| c[0][i] > c[1][i])));
        // Black ink is neutral.
        for k in 0..=10 {
            let [r, g, b] = rgb([0.0, 0.0, 0.0, f64::from(k) / 10.0]);
            assert!(r.abs_diff(g) <= 2 && g.abs_diff(b) <= 2, "{k}: {r} {g} {b}");
        }
    }

    #[test]
    fn inks_accept_any_number() {
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -3.0, 7.0] {
            for i in 0..4 {
                let mut inks = [0.3; 4];
                inks[i] = v;
                let rgb = cmyk_to_srgb(inks[0], inks[1], inks[2], inks[3]);
                assert!(
                    rgb.iter().all(|c| (0.0..=1.0).contains(c)),
                    "{inks:?} {rgb:?}"
                );
            }
        }
        // More ink is never lighter.
        for i in 0..4 {
            let sum = |t: u32| {
                let mut inks = [0.2; 4];
                inks[i] = f64::from(t) / 100.0;
                cmyk_to_srgb(inks[0], inks[1], inks[2], inks[3])
                    .iter()
                    .sum::<f64>()
            };
            assert!((0..100).all(|t| sum(t + 1) <= sum(t) + 1e-12), "ink {i}");
        }
    }

    #[test]
    fn srgb_transfer_round_trips() {
        for i in 0..=1000 {
            let v = f64::from(i) / 1000.0;
            approx(linear_to_srgb(srgb_to_linear(v)), v, 1e-6);
        }
        assert_eq!(srgb_to_linear(f64::NAN), 0.0);
    }

    #[test]
    fn lab_calgray_calrgb_icc_pattern() {
        let budget = Budget::default();

        // Lab white (L*=100, a*=0, b*=0) -> sRGB white for both D65 and D50 white points!
        let lab_d65 = ColorSpace::Lab {
            white_point: D65_WHITE_POINT,
            black_point: [0.0, 0.0, 0.0],
            range: [-100.0, 100.0, -100.0, 100.0],
        };
        approx_rgb(
            lab_d65.to_rgb(&[100.0, 0.0, 0.0], &budget).unwrap(),
            [1.0, 1.0, 1.0],
            1e-4,
        );
        approx_rgb(
            lab_d65.to_rgb(&[0.0, 0.0, 0.0], &budget).unwrap(),
            [0.0, 0.0, 0.0],
            1e-6,
        );
        let mid_gray = lab_d65.to_rgb(&[50.0, 0.0, 0.0], &budget).unwrap();
        approx_rgb(mid_gray, [0.4663, 0.4663, 0.4663], 1e-3);

        let lab_d50 = ColorSpace::Lab {
            white_point: D50_WHITE_POINT,
            black_point: [0.0, 0.0, 0.0],
            range: [-100.0, 100.0, -100.0, 100.0],
        };
        approx_rgb(
            lab_d50.to_rgb(&[100.0, 0.0, 0.0], &budget).unwrap(),
            [1.0, 1.0, 1.0],
            1e-4,
        );

        // CalGray neutral ramp
        let cal_gray = ColorSpace::CalGray {
            white_point: D50_WHITE_POINT,
            black_point: [0.0, 0.0, 0.0],
            gamma: 2.2,
        };
        approx_rgb(
            cal_gray.to_rgb(&[0.0], &budget).unwrap(),
            [0.0, 0.0, 0.0],
            1e-6,
        );
        approx_rgb(
            cal_gray.to_rgb(&[1.0], &budget).unwrap(),
            [1.0, 1.0, 1.0],
            1e-4,
        );
        let cg_mid = cal_gray.to_rgb(&[0.5], &budget).unwrap();
        approx(cg_mid[0], cg_mid[1], 1e-5);
        approx(cg_mid[1], cg_mid[2], 1e-5);

        // CalRGB with standard sRGB primaries & D65 white point
        let cal_rgb = ColorSpace::CalRGB {
            white_point: D65_WHITE_POINT,
            black_point: [0.0, 0.0, 0.0],
            gamma: [2.2, 2.2, 2.2],
            matrix: [
                0.4124564, 0.2126729, 0.0193339, 0.3575761, 0.7151522, 0.1191920, 0.1804375,
                0.0721750, 0.9503041,
            ],
        };
        approx_rgb(
            cal_rgb.to_rgb(&[1.0, 0.0, 0.0], &budget).unwrap(),
            [1.0, 0.0, 0.0],
            1e-3,
        );
        approx_rgb(
            cal_rgb.to_rgb(&[1.0, 1.0, 1.0], &budget).unwrap(),
            [1.0, 1.0, 1.0],
            1e-3,
        );

        // IccBased default alternate (§8.6.5.5: initial color is 0.0 in every component)
        let icc4 = ColorSpace::icc_based(4, None).unwrap();
        assert_eq!(icc4.num_components(), 4);
        assert_eq!(icc4.default_color(), vec![0.0, 0.0, 0.0, 0.0]);
        approx_rgb(
            icc4.to_rgb(&icc4.default_color(), &budget).unwrap(),
            [1.0, 1.0, 1.0],
            1e-6,
        );

        // Pattern colored vs uncolored
        let pat_colored = ColorSpace::Pattern { underlying: None };
        assert_eq!(pat_colored.num_components(), 0);
        assert!(pat_colored.to_rgb(&[], &budget).is_err());

        let pat_uncolored = ColorSpace::Pattern {
            underlying: Some(Box::new(ColorSpace::DeviceRGB)),
        };
        assert_eq!(pat_uncolored.num_components(), 3);
        approx_rgb(
            pat_uncolored.to_rgb(&[0.2, 0.4, 0.6], &budget).unwrap(),
            [0.2, 0.4, 0.6],
            1e-12,
        );
    }

    // ========================================================================
    // Blend Modes & Compositing (§11.3 & §11.4)
    // ========================================================================

    #[test]
    fn blend_mode_name_parsing() {
        let all_names: &[(&[u8], BlendMode, bool)] = &[
            (b"Normal", BlendMode::Normal, true),
            (b"Compatible", BlendMode::Normal, true),
            (b"Multiply", BlendMode::Multiply, true),
            (b"Screen", BlendMode::Screen, true),
            (b"Overlay", BlendMode::Overlay, true),
            (b"Darken", BlendMode::Darken, true),
            (b"Lighten", BlendMode::Lighten, true),
            (b"ColorDodge", BlendMode::ColorDodge, true),
            (b"ColorBurn", BlendMode::ColorBurn, true),
            (b"HardLight", BlendMode::HardLight, true),
            (b"SoftLight", BlendMode::SoftLight, true),
            (b"Difference", BlendMode::Difference, true),
            (b"Exclusion", BlendMode::Exclusion, true),
            (b"Hue", BlendMode::Hue, false),
            (b"Saturation", BlendMode::Saturation, false),
            (b"Color", BlendMode::Color, false),
            (b"Luminosity", BlendMode::Luminosity, false),
        ];
        for &(name, expected, sep) in all_names {
            let parsed = BlendMode::from_name(name).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.is_separable(), sep);
        }
        assert_eq!(BlendMode::from_name(b"UnknownMode"), None);
    }

    #[test]
    fn separable_blend_modes_exact_values() {
        approx(blend_channel(0.6, 0.4, BlendMode::Normal), 0.4, 1e-12);
        approx(blend_channel(0.6, 0.4, BlendMode::Multiply), 0.24, 1e-12);
        approx(blend_channel(0.6, 0.4, BlendMode::Screen), 0.76, 1e-12);
        approx(blend_channel(0.6, 0.4, BlendMode::Darken), 0.4, 1e-12);
        approx(blend_channel(0.6, 0.4, BlendMode::Lighten), 0.6, 1e-12);
        approx(blend_channel(0.6, 0.4, BlendMode::Difference), 0.2, 1e-12);
        approx(blend_channel(0.6, 0.4, BlendMode::Exclusion), 0.52, 1e-12);

        // Overlay(cb, cs) == HardLight(cs, cb)
        approx(
            blend_channel(0.3, 0.7, BlendMode::Overlay),
            blend_channel(0.7, 0.3, BlendMode::HardLight),
            1e-12,
        );
        approx(
            blend_channel(0.8, 0.4, BlendMode::Overlay),
            blend_channel(0.4, 0.8, BlendMode::HardLight),
            1e-12,
        );

        // ColorDodge & ColorBurn edge cases (no NaN/Inf)
        approx(blend_channel(0.0, 1.0, BlendMode::ColorDodge), 0.0, 1e-12);
        approx(blend_channel(0.5, 1.0, BlendMode::ColorDodge), 1.0, 1e-12);
        approx(blend_channel(0.25, 0.5, BlendMode::ColorDodge), 0.5, 1e-12);
        approx(blend_channel(1.0, 0.0, BlendMode::ColorBurn), 1.0, 1e-12);
        approx(blend_channel(0.5, 0.0, BlendMode::ColorBurn), 0.0, 1e-12);
        approx(blend_channel(0.75, 0.5, BlendMode::ColorBurn), 0.5, 1e-12);

        // SoftLight continuity at cb = 0.25 and cs = 0.5
        approx(blend_channel(0.25, 0.5, BlendMode::SoftLight), 0.25, 1e-12);
        let sl_low = blend_channel(0.25, 0.75, BlendMode::SoftLight);
        // D(0.25) = ((4 - 12)*0.25 + 4)*0.25 = 0.5 == sqrt(0.25)
        approx(sl_low, 0.25 + 0.5 * (0.5 - 0.25), 1e-12);
    }

    #[test]
    fn non_separable_blend_modes_preserve_invariants() {
        let cb = [0.2, 0.5, 0.8];
        let cs = [0.9, 0.3, 0.1];

        let c_hue = blend_rgb(cb, cs, BlendMode::Hue);
        approx(lum(c_hue), lum(cb), 1e-9);

        let c_sat = blend_rgb(cb, cs, BlendMode::Saturation);
        approx(lum(c_sat), lum(cb), 1e-9);

        let c_col = blend_rgb(cb, cs, BlendMode::Color);
        approx(lum(c_col), lum(cb), 1e-9);

        let c_lum = blend_rgb(cb, cs, BlendMode::Luminosity);
        approx(lum(c_lum), lum(cs), 1e-9);

        // ClipColor handles extreme luminance shifts without leaving [0, 1]
        let extreme = set_lum([1.0, 0.0, 0.0], 0.95);
        for ch in extreme {
            assert!((0.0..=1.0).contains(&ch));
        }
        approx(lum(extreme), 0.95, 1e-9);
    }

    #[test]
    fn compositing_src_over_and_transparency_groups() {
        // Source-over normal: 50% red over opaque white -> pink (1.0, 0.5, 0.5)
        let (rgb, a) = composite_src_over(
            [1.0, 1.0, 1.0],
            1.0,
            [1.0, 0.0, 0.0],
            0.5,
            BlendMode::Normal,
        );
        approx_rgb(rgb, [1.0, 0.5, 0.5], 1e-12);
        approx(a, 1.0, 1e-12);

        // Isolated group vs Non-isolated group with Multiply inside
        let page_bg = [0.8, 0.8, 0.8];
        // Isolated: starts over transparent, so Multiply inside sees no page_bg!
        let (iso_g, iso_a) = composite_src_over(
            [0.0, 0.0, 0.0],
            0.0,
            [0.5, 0.5, 0.5],
            0.5,
            BlendMode::Multiply,
        );
        let (iso_out, _) =
            composite_isolated_group(page_bg, 1.0, iso_g, iso_a, 1.0, BlendMode::Normal);
        // 0.5 * 0.8 + 0.5 * 0.5 = 0.65
        approx_rgb(iso_out, [0.65, 0.65, 0.65], 1e-12);

        // Non-isolated: starts over page_bg, so Multiply blends with 0.8 -> 0.4!
        let (ni_acc, _) =
            composite_src_over(page_bg, 1.0, [0.5, 0.5, 0.5], 0.5, BlendMode::Multiply);
        let (ni_out, _) =
            composite_non_isolated_group(page_bg, 1.0, ni_acc, 0.5, 1.0, BlendMode::Normal);
        // 0.5 * 0.8 + 0.5 * (0.8 * 0.5) = 0.6
        approx_rgb(ni_out, [0.6, 0.6, 0.6], 1e-12);

        // Non-isolated with outer group opacity 0.5
        let (ni_half, _) =
            composite_non_isolated_group(page_bg, 1.0, ni_acc, 0.5, 0.5, BlendMode::Normal);
        // eff_alpha = 0.25, group color removed = 0.4 -> 0.75*0.8 + 0.25*0.4 = 0.7
        approx_rgb(ni_half, [0.7, 0.7, 0.7], 1e-12);

        // Knockout group (isolated): second fully-covered object knocks out first completely!
        let mut ko = KnockoutState::new_isolated();
        ko = composite_knockout_step(
            ([0.0; 3], 0.0),
            ko,
            [1.0, 0.0, 0.0],
            1.0,
            0.8,
            BlendMode::Normal,
        );
        approx_rgb(ko.rgb, [1.0, 0.0, 0.0], 1e-12);
        approx(ko.group_alpha, 0.8, 1e-12);
        ko = composite_knockout_step(
            ([0.0; 3], 0.0),
            ko,
            [0.0, 0.0, 1.0],
            1.0,
            0.4,
            BlendMode::Normal,
        );
        // First red element is completely knocked out by blue element with shape 1.0!
        approx_rgb(ko.rgb, [0.0, 0.0, 1.0], 1e-12);
        approx(ko.group_alpha, 0.4, 1e-12);

        // Knockout group (non-isolated) over opaque white:
        // Second element (opacity 0.0, shape 1.0) knocks out first red element, revealing white backdrop!
        let mut ko_ni = KnockoutState::new_non_isolated([1.0, 1.0, 1.0], 1.0);
        ko_ni = composite_knockout_step(
            ([1.0, 1.0, 1.0], 1.0),
            ko_ni,
            [1.0, 0.0, 0.0],
            1.0,
            1.0,
            BlendMode::Normal,
        );
        approx_rgb(ko_ni.rgb, [1.0, 0.0, 0.0], 1e-12);
        ko_ni = composite_knockout_step(
            ([1.0, 1.0, 1.0], 1.0),
            ko_ni,
            [0.0, 0.0, 1.0],
            1.0,
            0.0,
            BlendMode::Normal,
        );
        approx_rgb(ko_ni.rgb, [1.0, 1.0, 1.0], 1e-12);
        approx(ko_ni.group_alpha, 0.0, 1e-12);
    }

    #[test]
    fn cmyk_subtractive_blending_and_compositing() {
        let budget = Budget::default();
        // §11.3.5.1: Screen in subtractive CMYK operates on complements -> B(cb, cs) = cb * cs.
        // Cyan (1,0,0,0) Screened over Black (0,0,0,1) produces paper White (0,0,0,0).
        let screened = blend_cmyk(
            [0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            BlendMode::Screen,
        );
        assert_eq!(screened, [0.0, 0.0, 0.0, 0.0]);

        // Multiply in subtractive CMYK -> cb + cs - cb * cs.
        // Cyan (1,0,0,0) Multiplied over Yellow (0,0,1,0) produces Green (1,0,1,0).
        let mult = blend_cmyk(
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            BlendMode::Multiply,
        );
        assert_eq!(mult, [1.0, 0.0, 1.0, 0.0]);

        // Darken takes max ink, Lighten takes min ink.
        let darken = blend_cmyk(
            [0.2, 0.8, 0.4, 0.1],
            [0.5, 0.3, 0.9, 0.0],
            BlendMode::Darken,
        );
        for (got, expected) in darken.iter().zip([0.5, 0.8, 0.9, 0.1]) {
            approx(*got, expected, 1e-12);
        }
        let lighten = blend_cmyk(
            [0.2, 0.8, 0.4, 0.1],
            [0.5, 0.3, 0.9, 0.0],
            BlendMode::Lighten,
        );
        for (got, expected) in lighten.iter().zip([0.2, 0.3, 0.4, 0.0]) {
            approx(*got, expected, 1e-12);
        }

        // Non-separable CMYK modes (§11.3.5.3 Table 137): K is preserved from backdrop
        // (Hue/Saturation/Color) or source (Luminosity).
        let c_color = blend_cmyk([0.2, 0.4, 0.6, 0.3], [0.8, 0.1, 0.2, 0.7], BlendMode::Color);
        approx(c_color[3], 0.3, 1e-12);
        let c_lum = blend_cmyk(
            [0.2, 0.4, 0.6, 0.3],
            [0.8, 0.1, 0.2, 0.7],
            BlendMode::Luminosity,
        );
        approx(c_lum[3], 0.7, 1e-12);

        // Source-over in CMYK with Screen.
        let (out, alpha) = composite_src_over_cmyk(
            [0.0, 0.0, 0.0, 1.0],
            1.0,
            [1.0, 0.0, 0.0, 0.0],
            1.0,
            BlendMode::Screen,
        );
        assert_eq!(out, [0.0, 0.0, 0.0, 0.0]);
        approx(alpha, 1.0, 1e-12);

        // ColorSpace::to_cmyk preserves DeviceCMYK, maps DeviceGray to K, and Separation /All to equal plates.
        assert_eq!(
            ColorSpace::DeviceCMYK
                .to_cmyk(&[0.25, 0.5, 0.75, 0.1], &budget)
                .unwrap(),
            [0.25, 0.5, 0.75, 0.1]
        );
        assert_eq!(
            ColorSpace::DeviceGray.to_cmyk(&[0.2], &budget).unwrap(),
            [0.0, 0.0, 0.0, 0.8]
        );
    }
}
