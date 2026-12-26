//! ICC profiles of RGB and gray spaces defined by tone curves (ICC.1:2010 §8.3 and §8.5), which
//! `/ICCBased` spaces embed (ISO 32000-1 §8.6.5.5).
//!
//! In these profiles the light of the components adds up: every component goes through its curve
//! and is multiplied by the colour of its primary. Profiles that only have multidimensional tables
//! are not interpreted.

use nova_color::{ColorSpace, D50_WHITE_POINT, D65_WHITE_POINT, linear_to_srgb};
use nova_ps::{PdfFunction, SampledFunction};
use std::sync::Arc;

/// Largest difference with a device space that is taken for the rounding of the profile.
const TOLERANCE: f64 = 2.0 / 255.0;
/// Points for each component of the functions that stand for profiles.
const RGB_GRID: usize = 17;
const GRAY_GRID: usize = 1024;
/// Intervals in which curves are compared, and entries of the longest table that is.
const STEPS: usize = 1024;
const MAX_ENTRIES: usize = 1 << 16;
/// Values that such a function can hold. The colours outside sRGB are cut after interpolating.
const EXTENT: (f64, f64) = (-1.0, 2.0);

type Matrix3 = [[f64; 3]; 3];

/// Tone curve from a component to light, both from 0 to 1.
#[derive(Debug, Clone, PartialEq)]
enum Curve {
    Gamma(f64),
    /// `parametricCurveType` in its most general form: `g a b c d e f`.
    Parametric([f64; 7]),
    Table(Vec<u16>),
}

impl Curve {
    fn at(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        let y = match self {
            Self::Gamma(gamma) => x.powf(*gamma),
            Self::Parametric([g, a, b, c, d, e, f]) => {
                if x >= *d {
                    (a * x + b).max(0.0).powf(*g) + e
                } else {
                    c * x + f
                }
            }
            Self::Table(values) => {
                let at = x * (values.len() - 1) as f64;
                let i = (at as usize).min(values.len() - 2);
                let (a, b) = (f64::from(values[i]), f64::from(values[i + 1]));
                (a + (b - a) * (at - i as f64)) / 65535.0
            }
        };
        if y.is_finite() {
            y.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Whether it goes through all of the `accepts` conditions: at the ends of `STEPS` intervals, and
    /// wherever the curve bends. It is monotonic from each of those values to the next one, so what
    /// happens between them differs from what is checked by one step at most.
    fn is_everywhere(&self, accepts: impl Fn(f64) -> bool) -> bool {
        let at = |i: usize, n: usize| i as f64 / n as f64;
        let bends = match self {
            Self::Gamma(_) => true,
            Self::Parametric([_, a, b, _, d, _, _]) => {
                // There may be a jump at the start of the power, and where its base is zero.
                let near = |v: f64| [v.next_down(), v, v.next_up()];
                let values = near(*d).into_iter().chain(near(-b / a));
                values.filter(|v| (0.0..=1.0).contains(v)).all(&accepts)
            }
            Self::Table(values) => {
                let last = values.len() - 1;
                last < MAX_ENTRIES && (0..=last).all(|i| accepts(at(i, last)))
            }
        };
        bends && (0..=STEPS).all(|i| accepts(at(i, STEPS)))
    }

    fn gamma(&self) -> Option<f64> {
        match self {
            Self::Gamma(gamma) => Some(*gamma),
            _ => None,
        }
    }
}

/// RGB space whose components add up in linear light.
#[derive(Debug, Clone)]
pub(crate) struct Additive {
    curves: [Curve; 3],
    /// Linear sRGB of each primary, by columns.
    primaries: Matrix3,
}

impl Additive {
    /// Space given by the XYZ of its primaries, relative to `white`.
    fn new(curves: [Curve; 3], xyz: [[f64; 3]; 3], white: [f64; 3]) -> Self {
        let to_srgb = xyz_to_linear(white);
        let columns = xyz.map(|primary| apply(&to_srgb, primary));
        Self {
            curves,
            primaries: std::array::from_fn(|i| columns.map(|c| c[i])),
        }
    }

    /// The same as a `/CalRGB` space (ISO 32000-1 §8.6.5.3).
    pub(crate) fn calibrated(space: &ColorSpace) -> Option<Self> {
        let ColorSpace::CalRGB {
            white_point,
            gamma,
            matrix: m,
            ..
        } = space
        else {
            return None;
        };
        let is_valid = |v: &f64| v.is_finite() && *v > 1e-12;
        if !gamma.iter().chain(white_point).all(is_valid) {
            return None;
        }
        let xyz = [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]];
        Some(Self::new(gamma.map(Curve::Gamma), xyz, *white_point))
    }

    /// Linear sRGB that `value` of a component adds to the colour.
    pub(crate) fn light(&self, component: usize, value: f64) -> [f64; 3] {
        let light = self.curves[component].at(value);
        self.primaries.map(|row| row[component] * light)
    }

    /// sRGB, without cutting the colours that it cannot show.
    fn to_srgb(&self, components: [f64; 3]) -> [f64; 3] {
        let light = [0, 1, 2].map(|c| self.light(c, components[c]));
        std::array::from_fn(|i| encode(light[0][i] + light[1][i] + light[2][i]))
    }
}

/// Transfer function of sRGB, extended to negative values by symmetry and above 1.
fn encode(light: f64) -> f64 {
    if light.abs() <= 1.0 {
        linear_to_srgb(light.abs()).copysign(light)
    } else {
        (1.055 * light.abs().powf(1.0 / 2.4) - 0.055).copysign(light)
    }
}

fn apply(m: &Matrix3, v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// XYZ relative to `white` to linear sRGB, with the chromatic adaptation of Bradford.
fn xyz_to_linear(white: [f64; 3]) -> Matrix3 {
    const CONES: Matrix3 = [
        [0.8951, 0.2664, -0.1614],
        [-0.7502, 1.7135, 0.0367],
        [0.0389, -0.0685, 1.0296],
    ];
    const FROM_CONES: Matrix3 = [
        [0.9869929, -0.1470543, 0.1599627],
        [0.4323053, 0.5183603, 0.0492912],
        [-0.0085287, 0.0400428, 0.9684867],
    ];
    const TO_LINEAR: Matrix3 = [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ];
    let (from, to) = (apply(&CONES, white), apply(&CONES, D65_WHITE_POINT));
    let basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let columns = basis.map(|xyz| {
        let cones = apply(&CONES, xyz);
        let adapted = std::array::from_fn(|i| match from[i].abs() > 1e-12 {
            true => cones[i] * to[i] / from[i],
            false => cones[i],
        });
        apply(&TO_LINEAR, apply(&FROM_CONES, adapted))
    });
    std::array::from_fn(|i| columns.map(|c| c[i]))
}

/// What an ICC profile means.
#[derive(Debug, Clone)]
pub(crate) struct Profile {
    pub(crate) space: ColorSpace,
    /// Exact definition of `space`, unless it is a device space.
    pub(crate) additive: Option<Arc<Additive>>,
}

impl Profile {
    /// `None` if the profile is damaged, of another kind, or not of `components` components.
    pub(crate) fn parse(data: &[u8], components: usize) -> Option<Self> {
        let space = data.get(16..20)?;
        // The connection space is always XYZ in profiles made of curves and primaries.
        if data.get(36..40)? != b"acsp" || data.get(20..24)? != b"XYZ " {
            return None;
        }
        match (space, components) {
            (b"RGB ", 3) => rgb(data),
            (b"GRAY", 1) => gray(data),
            _ => None,
        }
    }

    fn device(space: ColorSpace) -> Self {
        Self {
            space,
            additive: None,
        }
    }
}

fn rgb(data: &[u8]) -> Option<Profile> {
    let curve = |name| curve(tag(data, name)?);
    let curves = [curve(b"rTRC")?, curve(b"gTRC")?, curve(b"bTRC")?];
    let xyz = |name| {
        let value = tag(data, name)?;
        (value.get(..4)? == b"XYZ ").then_some(())?;
        Some([fixed(value, 8)?, fixed(value, 12)?, fixed(value, 16)?])
    };
    let xyz = [xyz(b"rXYZ")?, xyz(b"gXYZ")?, xyz(b"bXYZ")?];
    let additive = Additive::new(curves.clone(), xyz, D50_WHITE_POINT);
    if additive.primaries.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }

    let grid = |n: usize| {
        let at = move |i: usize| i as f64 / (n - 1) as f64;
        (0..n * n * n).map(move |i| [at(i % n), at(i / n % n), at(i / n / n)])
    };
    let is_same = |components: [f64; 3]| {
        let color = additive.to_srgb(components);
        let mut pairs = color.iter().zip(components);
        pairs.all(|(a, b)| (a.clamp(0.0, 1.0) - b).abs() <= TOLERANCE)
    };
    // The primaries are those of sRGB if a few mixtures are the same, and so are the curves if they
    // are at every value, each one on its own and all together.
    let is_srgb = grid(6).all(is_same)
        && (0..3)
            .filter(|c| !curves[..*c].contains(&curves[*c]))
            .all(|c| {
                curves[c].is_everywhere(|v| {
                    let alone = |i: usize| std::array::from_fn(|k| if k == i { v } else { 0.0 });
                    is_same([v; 3]) && (0..3).all(|i| is_same(alone(i)))
                })
            });
    if is_srgb {
        return Some(Profile::device(ColorSpace::DeviceRGB));
    }
    let gamma = [0, 1, 2].map(|c| curves[c].gamma());
    let space = if let [Some(r), Some(g), Some(b)] = gamma {
        let [r_xyz, g_xyz, b_xyz] = xyz;
        ColorSpace::CalRGB {
            white_point: D50_WHITE_POINT,
            black_point: [0.0; 3],
            gamma: [r, g, b],
            matrix: [r_xyz, g_xyz, b_xyz].concat().try_into().ok()?,
        }
    } else {
        let colors = grid(RGB_GRID).flat_map(|components| additive.to_srgb(components));
        ColorSpace::DeviceN {
            names: [&b"Red"[..], b"Green", b"Blue"].map(<[u8]>::to_vec).into(),
            alternate: Box::new(ColorSpace::DeviceRGB),
            tint_transform: sampled(&[RGB_GRID; 3], 3, colors)?,
        }
    };
    Some(Profile {
        space,
        additive: Some(Arc::new(additive)),
    })
}

fn gray(data: &[u8]) -> Option<Profile> {
    let curve = curve(tag(data, b"kTRC")?)?;
    let level = |i: usize, n: usize| encode(curve.at(i as f64 / n as f64));
    if curve.is_everywhere(|v| (encode(curve.at(v)) - v).abs() <= TOLERANCE) {
        return Some(Profile::device(ColorSpace::DeviceGray));
    }
    let space = match curve.gamma() {
        Some(gamma) => ColorSpace::CalGray {
            white_point: D50_WHITE_POINT,
            black_point: [0.0; 3],
            gamma,
        },
        None => ColorSpace::Separation {
            name: b"Gray".to_vec(),
            alternate: Box::new(ColorSpace::DeviceGray),
            tint_transform: sampled(
                &[GRAY_GRID],
                1,
                (0..GRAY_GRID).map(|i| level(i, GRAY_GRID - 1)),
            )?,
        },
    };
    Some(Profile::device(space))
}

/// Function given by its values on a grid, whose first input varies fastest.
fn sampled(
    grid: &[usize],
    outputs: usize,
    values: impl Iterator<Item = f64>,
) -> Option<Arc<PdfFunction>> {
    let (lo, hi) = EXTENT;
    let data = values
        .flat_map(|v| ((((v - lo) / (hi - lo)) * 65535.0 + 0.5) as u16).to_be_bytes())
        .collect();
    let function = SampledFunction::new(
        vec![(0.0, 1.0); grid.len()],
        vec![(0.0, 1.0); outputs],
        grid.iter().map(|n| *n as u32).collect(),
        16,
        1,
        None,
        Some(vec![EXTENT; outputs]),
        data,
    );
    Some(Arc::new(PdfFunction::Sampled(function.ok()?)))
}

/// Contents of a tag, type signature included.
fn tag<'a>(data: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    const TABLE: usize = 128;
    /// More than any profile has.
    const MAX_TAGS: usize = 1024;
    let count = (long(data, TABLE)? as usize).min(MAX_TAGS);
    let entries = data.get(TABLE + 4..)?.chunks_exact(12);
    let entry = entries.take(count).find(|entry| entry.starts_with(name))?;
    let (offset, size) = (long(entry, 4)? as usize, long(entry, 8)? as usize);
    let value = data.get(offset..)?;
    Some(&value[..size.min(value.len())])
}

fn curve(value: &[u8]) -> Option<Curve> {
    match value.get(..4)? {
        b"curv" => match long(value, 8)? as usize {
            0 => Some(Curve::Gamma(1.0)),
            1 => {
                let gamma = f64::from(short(value, 12)?) / 256.0;
                (gamma > 0.0).then_some(Curve::Gamma(gamma))
            }
            count => {
                let values = value.get(12..)?.get(..count.checked_mul(2)?)?;
                let values = values.chunks_exact(2);
                let values = values.map(|v| u16::from_be_bytes([v[0], v[1]]));
                Some(Curve::Table(values.collect()))
            }
        },
        b"para" => {
            let kind = short(value, 8)?;
            let p = |i: usize| fixed(value, 12 + 4 * i);
            let g = p(0)?;
            let all = match kind {
                0 if g > 0.0 => return Some(Curve::Gamma(g)),
                // Zero below -b/a, or the constant c.
                1 | 2 => {
                    let (a, b) = (p(1)?, p(2)?);
                    let c = if kind == 2 { p(3)? } else { 0.0 };
                    let d = if a == 0.0 { 0.0 } else { -b / a };
                    [g, a, b, 0.0, d, c, c]
                }
                3 => [g, p(1)?, p(2)?, p(3)?, p(4)?, 0.0, 0.0],
                4 => [g, p(1)?, p(2)?, p(3)?, p(4)?, p(5)?, p(6)?],
                _ => return None,
            };
            Some(Curve::Parametric(all))
        }
        _ => None,
    }
}

fn short(data: &[u8], at: usize) -> Option<u16> {
    let bytes = data.get(at..)?.first_chunk()?;
    Some(u16::from_be_bytes(*bytes))
}

fn long(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..)?.first_chunk()?;
    Some(u32::from_be_bytes(*bytes))
}

/// `s15Fixed16Number`.
fn fixed(data: &[u8], at: usize) -> Option<f64> {
    Some(f64::from(long(data, at)? as i32) / 65536.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::Budget;

    fn number(v: f64) -> [u8; 4] {
        ((v * 65536.0).round() as i32).to_be_bytes()
    }

    fn profile(space: &[u8; 4], tags: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut out = vec![0u8; 128];
        out[16..20].copy_from_slice(space);
        out[20..24].copy_from_slice(b"XYZ ");
        out[36..40].copy_from_slice(b"acsp");
        out.extend((tags.len() as u32).to_be_bytes());
        let mut at = out.len() + tags.len() * 12;
        for (name, value) in tags {
            out.extend(*name);
            out.extend((at as u32).to_be_bytes());
            out.extend((value.len() as u32).to_be_bytes());
            at += value.len();
        }
        tags.iter().for_each(|(_, value)| out.extend(value));
        out
    }

    fn xyz(v: [f64; 3]) -> Vec<u8> {
        [b"XYZ \0\0\0\0".to_vec(), v.map(number).concat()].concat()
    }

    fn table(values: &[u16]) -> Vec<u8> {
        let mut out = b"curv\0\0\0\0".to_vec();
        out.extend((values.len() as u32).to_be_bytes());
        out.extend(values.iter().flat_map(|v| v.to_be_bytes()));
        out
    }

    fn parametric(kind: u8, values: &[f64]) -> Vec<u8> {
        let mut out = b"para\0\0\0\0\0".to_vec();
        out.extend([kind, 0, 0]);
        out.extend(values.iter().flat_map(|v| number(*v)));
        out
    }

    const SRGB_CURVE: [f64; 5] = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045];
    const SRGB: [[f64; 3]; 3] = [
        [0.4360, 0.2225, 0.0139],
        [0.3851, 0.7169, 0.0971],
        [0.1431, 0.0606, 0.7139],
    ];
    const DISPLAY_P3: [[f64; 3]; 3] = [
        [0.5151, 0.2412, -0.0011],
        [0.2920, 0.6922, 0.0419],
        [0.1571, 0.0666, 0.7841],
    ];

    fn rgb_profile(primaries: [[f64; 3]; 3], curve: &[u8]) -> Vec<u8> {
        let [r, g, b] = primaries.map(xyz);
        let curve = || curve.to_vec();
        profile(
            b"RGB ",
            &[
                (b"rXYZ", r),
                (b"gXYZ", g),
                (b"bXYZ", b),
                (b"rTRC", curve()),
                (b"gTRC", curve()),
                (b"bTRC", curve()),
            ],
        )
    }

    fn assert_color(space: &ColorSpace, components: &[f64], expected: [f64; 3]) {
        let rgb = space.to_rgb(components, &Budget::default()).unwrap();
        for (a, b) in rgb.iter().zip(expected) {
            assert!(
                (a * 255.0 - b).abs() < 1.5,
                "{components:?}: {:?} != {expected:?}",
                rgb.map(|v| v * 255.0)
            );
        }
    }

    #[test]
    fn srgb_is_the_device_space() {
        let curve = parametric(3, &SRGB_CURVE);
        let found = Profile::parse(&rgb_profile(SRGB, &curve), 3).unwrap();
        assert_eq!(found.space, ColorSpace::DeviceRGB);
        assert!(found.additive.is_none());
        let levels: Vec<u16> = (0..1024)
            .map(|i| (nova_color::srgb_to_linear(f64::from(i) / 1023.0) * 65535.0) as u16)
            .collect();
        let found = Profile::parse(&rgb_profile(SRGB, &table(&levels)), 3).unwrap();
        assert_eq!(found.space, ColorSpace::DeviceRGB);
        let gray = profile(b"GRAY", &[(b"kTRC", table(&levels))]);
        let found = Profile::parse(&gray, 1).unwrap();
        assert_eq!(found.space, ColorSpace::DeviceGray);
    }

    #[test]
    fn a_single_different_value_makes_another_space() {
        let is_device = |curve: &[u8]| {
            let color = Profile::parse(&rgb_profile(SRGB, curve), 3).unwrap();
            let gray = Profile::parse(&profile(b"GRAY", &[(b"kTRC", curve.to_vec())]), 1).unwrap();
            let found = color.space == ColorSpace::DeviceRGB;
            assert_eq!(found, gray.space == ColorSpace::DeviceGray);
            assert_eq!(found, color.additive.is_none());
            found
        };
        let levels = |n: u32| -> Vec<u16> {
            let level = |i| nova_color::srgb_to_linear(f64::from(i) / f64::from(n - 1));
            (0..n)
                .map(|i| (level(i) * 65535.0).round() as u16)
                .collect()
        };
        for n in [256, 1000, 1024, 4096] {
            assert!(is_device(&table(&levels(n))), "{n} entries");
            for at in [1, 2, 77, 100, 201, n as usize - 2] {
                let mut other = levels(n);
                other[at] = if other[at] > 30_000 { 0 } else { 65_535 };
                assert!(!is_device(&table(&other)), "entry {at} of {n}");
            }
        }
        // Right at the ends only.
        assert!(!is_device(&table(&[0, 65_535])));
        assert!(!is_device(&table(&vec![0; MAX_ENTRIES + 1])));

        assert!(is_device(&parametric(3, &SRGB_CURVE)));
        // Nothing from 0 to 0.15, and a jump where both parts meet.
        let [g, a, b, c, d] = SRGB_CURVE;
        assert!(!is_device(&parametric(3, &[g, a, b, 0.0, 0.15])));
        assert!(!is_device(&parametric(4, &[g, a, b, c, d, 0.0, 0.05])));
    }

    #[test]
    fn linear_light_is_encoded() {
        let found = Profile::parse(&rgb_profile(SRGB, &table(&[])), 3).unwrap();
        assert!(matches!(found.space, ColorSpace::CalRGB { .. }));
        assert_color(&found.space, &[0.5, 0.5, 0.5], [187.5; 3]);
        assert_color(&found.space, &[1.0, 0.2140, 0.0], [255.0, 127.5, 0.0]);
        let gray = profile(b"GRAY", &[(b"kTRC", table(&[256]))]);
        let found = Profile::parse(&gray, 1).unwrap();
        assert_color(&found.space, &[0.5], [187.5; 3]);
    }

    #[test]
    fn wide_gamuts_are_converted_and_cut() {
        let curve = parametric(3, &SRGB_CURVE);
        let found = Profile::parse(&rgb_profile(DISPLAY_P3, &curve), 3).unwrap();
        // Known equivalences between Display P3 and sRGB.
        assert_color(&found.space, &[1.0, 1.0, 1.0], [255.0; 3]);
        assert_color(&found.space, &[1.0, 0.0, 0.0], [255.0, 0.0, 0.0]);
        let sixty = [0.6, 0.4, 0.4];
        let exact = found.additive.as_ref().unwrap().to_srgb(sixty);
        assert!(exact[0] > 0.62 && exact[1] < 0.4);
        assert_color(&found.space, &sixty, exact.map(|v| v * 255.0));
    }

    #[test]
    fn calibrated_spaces_agree_with_their_definition() {
        let space = ColorSpace::CalRGB {
            white_point: [0.9505, 1.0, 1.089],
            black_point: [0.0; 3],
            gamma: [2.2, 1.8, 2.0],
            matrix: [
                0.4124, 0.2126, 0.0193, 0.3576, 0.7152, 0.1192, 0.1805, 0.0722, 0.9505,
            ],
        };
        let additive = Additive::calibrated(&space).unwrap();
        for components in [[0.2, 0.5, 0.9], [1.0, 1.0, 1.0], [0.7, 0.1, 0.3]] {
            let rgb = additive
                .to_srgb(components)
                .map(|v| v.clamp(0.0, 1.0) * 255.0);
            assert_color(&space, &components, rgb);
        }
    }

    #[test]
    fn parametric_curves_follow_their_definitions() {
        let at = |kind, values: &[f64], x| curve(&parametric(kind, values)).unwrap().at(x);
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-4, "{a} != {b}");
        close(at(0, &[2.0], 0.5), 0.25);
        close(at(1, &[2.0, 2.0, -1.0], 0.75), 0.25);
        close(at(1, &[2.0, 2.0, -1.0], 0.25), 0.0);
        close(at(2, &[2.0, 2.0, -1.0, 0.125], 0.25), 0.125);
        close(at(2, &[2.0, 2.0, -1.0, 0.125], 0.75), 0.375);
        close(at(3, &SRGB_CURVE, 0.02), 0.02 / 12.92);
        close(at(4, &[1.0, 1.0, 0.0, 0.5, 0.5, 0.25, 0.125], 0.25), 0.25);
        close(at(4, &[1.0, 1.0, 0.0, 0.5, 0.5, 0.25, 0.125], 0.6), 0.85);
        assert!(curve(&parametric(9, &[1.0; 7])).is_none());
    }

    #[test]
    fn damaged_profiles_are_refused() {
        let good = rgb_profile(DISPLAY_P3, &table(&[0, 9000, 65535]));
        assert!(Profile::parse(&good, 3).is_some());
        assert!(Profile::parse(&good, 1).is_none());
        for end in 0..good.len() - 1 {
            let _ = Profile::parse(&good[..end], 3);
        }
        assert!(Profile::parse(&good[..good.len() - 1], 3).is_none());
        let mut huge = table(&[1, 2]);
        huge[8..12].fill(0xff);
        assert!(Profile::parse(&rgb_profile(SRGB, &huge), 3).is_none());
        for i in 0..good.len() {
            let mut broken = good.clone();
            broken[i] ^= 0xff;
            if let Some(found) = Profile::parse(&broken, 3) {
                found
                    .space
                    .to_rgb(&[0.3, 0.5, 0.7], &Budget::default())
                    .unwrap();
            }
        }
    }
}
