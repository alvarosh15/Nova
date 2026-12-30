//! ICC profiles for `/ICCBased` colour spaces (ISO 32000-1 §8.6.5.5):
//! - RGB and gray matrix/tone-curve profiles (ICC.1:2010 §8.3 and §8.5), and
//! - LUT-based CMYK, RGB, and gray profiles (`mft1`, `mft2`, and `mAB ` tags, ICC.1:2010 §10.8–§10.10)
//!   with either `XYZ ` or `Lab ` profile connection space.

use nova_color::{ColorSpace, D50_WHITE_POINT, D65_WHITE_POINT, cmyk_to_srgb, linear_to_srgb};
use nova_ps::{PdfFunction, SampledFunction};
use std::sync::Arc;

/// Largest difference with a device space that is taken for the rounding of the profile.
const TOLERANCE: f64 = 2.0 / 255.0;
/// Points for each component of the functions that stand for profiles.
const RGB_GRID: usize = 17;
const CMYK_GRID: usize = 9;
const GRAY_GRID: usize = 1024;
/// Intervals in which curves are compared, and entries of the longest table that is.
const STEPS: usize = 1024;
const MAX_ENTRIES: usize = 1 << 16;
/// Upper bound on total CLUT grid points to guard against hostile ICC profiles.
const MAX_CLUT_POINTS: usize = 1 << 21;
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pcs {
    Xyz,
    Lab,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LabEncoding {
    /// `mft1` (8-bit) and `mAB ` (v4 16-bit): `L*` in `[0, 100]`, `a*, b*` in `[-128, 127]`.
    V4,
    /// `mft2` (legacy v2 16-bit, ICC.1:2010 §10.8): `0xFF00 -> L*=100`, `0x8000 -> a*=b*=0`.
    LegacyV2,
}

impl Profile {
    /// `None` if the profile is damaged, of another kind, or not of `components` components.
    pub(crate) fn parse(data: &[u8], components: usize) -> Option<Self> {
        let space = data.get(16..20)?;
        let pcs = data.get(20..24)?;
        if data.get(36..40)? != b"acsp" {
            return None;
        }
        let pcs = match pcs {
            b"XYZ " => Pcs::Xyz,
            b"Lab " => Pcs::Lab,
            _ => return None,
        };
        match (space, components) {
            (b"RGB ", 3) => {
                if pcs == Pcs::Xyz
                    && let Some(profile) = rgb(data)
                {
                    return Some(profile);
                }
                lut_profile(data, pcs, 3)
            }
            (b"GRAY", 1) => {
                if pcs == Pcs::Xyz
                    && let Some(profile) = gray(data)
                {
                    return Some(profile);
                }
                lut_profile(data, pcs, 1)
            }
            (b"CMYK", 4) => lut_profile(data, pcs, 4),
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
        .flat_map(|v| {
            let clamped = if v.is_finite() { v.clamp(lo, hi) } else { 0.0 };
            ((((clamped - lo) / (hi - lo)) * 65535.0 + 0.5) as u16).to_be_bytes()
        })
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

/// CIELAB to CIE XYZ relative to D50 (ICC.1:2010 Annex A / CIE 15).
fn lab_to_xyz_d50([l_star, a_star, b_star]: [f64; 3]) -> [f64; 3] {
    let fy = (l_star + 16.0) / 116.0;
    let f_inv = |t: f64| {
        if t >= 6.0 / 29.0 {
            t * t * t
        } else {
            (108.0 / 841.0) * (t - 4.0 / 29.0)
        }
    };
    [
        D50_WHITE_POINT[0] * f_inv(fy + a_star / 500.0),
        D50_WHITE_POINT[1] * f_inv(fy),
        D50_WHITE_POINT[2] * f_inv(fy - b_star / 200.0),
    ]
}

/// Zero-copy multidimensional CLUT slice from an `mft1`, `mft2`, or `mAB ` tag.
struct Clut<'a> {
    grid: [usize; 4],
    channels: usize,
    precision: u8,
    data: &'a [u8],
}

impl<'a> Clut<'a> {
    fn parse(data: &'a [u8], grid: [usize; 4], channels: usize, precision: u8) -> Option<Self> {
        if !matches!(channels, 1 | 3 | 4) || !matches!(precision, 1 | 2) {
            return None;
        }
        let mut points = 1usize;
        for &g in &grid[..channels] {
            if g < 2 {
                return None;
            }
            points = points.checked_mul(g)?;
        }
        if points > MAX_CLUT_POINTS {
            return None;
        }
        let bytes = points.checked_mul(3)?.checked_mul(usize::from(precision))?;
        Some(Self {
            grid,
            channels,
            precision,
            data: data.get(..bytes)?,
        })
    }

    fn byte_len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn sample(&self, flat: usize) -> [f64; 3] {
        if self.precision == 1 {
            let base = flat * 3;
            [
                f64::from(self.data[base]) / 255.0,
                f64::from(self.data[base + 1]) / 255.0,
                f64::from(self.data[base + 2]) / 255.0,
            ]
        } else {
            let base = flat * 6;
            [
                f64::from(u16::from_be_bytes([self.data[base], self.data[base + 1]])) / 65535.0,
                f64::from(u16::from_be_bytes([
                    self.data[base + 2],
                    self.data[base + 3],
                ])) / 65535.0,
                f64::from(u16::from_be_bytes([
                    self.data[base + 4],
                    self.data[base + 5],
                ])) / 65535.0,
            ]
        }
    }

    /// Multilinear interpolation across `self.channels` dimensions.
    /// Per ICC.1 §10.8–§10.10, channel 0 varies least rapidly and the last varies most rapidly.
    fn eval(&self, input: &[f64]) -> [f64; 3] {
        let mut idx_lo = [0usize; 4];
        let mut frac = [0.0f64; 4];
        for c in 0..self.channels {
            let g = self.grid[c];
            let pos = input[c].clamp(0.0, 1.0) * (g - 1) as f64;
            let i = (pos as usize).min(g - 2);
            idx_lo[c] = i;
            frac[c] = pos - i as f64;
        }
        let mut out = [0.0f64; 3];
        for mask in 0..(1usize << self.channels) {
            let mut weight = 1.0;
            let mut flat = 0usize;
            for c in 0..self.channels {
                let bit = (mask >> c) & 1;
                flat = flat * self.grid[c] + idx_lo[c] + bit;
                weight *= if bit == 1 { frac[c] } else { 1.0 - frac[c] };
            }
            if weight == 0.0 {
                continue;
            }
            let sample = self.sample(flat);
            for o in 0..3 {
                out[o] += weight * sample[o];
            }
        }
        out
    }
}

/// Interpolates a 1D 8-bit table (`entries >= 2`) at `x in [0, 1]`.
#[inline]
fn interp_u8_table(table: &[u8], x: f64) -> f64 {
    let at = x.clamp(0.0, 1.0) * (table.len() - 1) as f64;
    let i = (at as usize).min(table.len() - 2);
    let (a, b) = (f64::from(table[i]), f64::from(table[i + 1]));
    (a + (b - a) * (at - i as f64)) / 255.0
}

/// Interpolates a 1D big-endian 16-bit table (`entries >= 2`) at `x in [0, 1]`.
#[inline]
fn interp_u16_table(table: &[u8], entries: usize, x: f64) -> f64 {
    let at = x.clamp(0.0, 1.0) * (entries - 1) as f64;
    let i = (at as usize).min(entries - 2);
    let a = f64::from(u16::from_be_bytes([table[i * 2], table[i * 2 + 1]]));
    let b = f64::from(u16::from_be_bytes([table[i * 2 + 2], table[i * 2 + 3]]));
    (a + (b - a) * (at - i as f64)) / 65535.0
}

/// Parsed `mAB ` (`lutAToBType`) pipeline stages.
struct MabLut<'a> {
    n_in: usize,
    a_curves: Option<Vec<Curve>>,
    clut: Option<Clut<'a>>,
    m_curves: Option<[Curve; 3]>,
    matrix: Option<[f64; 12]>,
    b_curves: Option<[Curve; 3]>,
}

/// Device-to-PCS LUT tag (`mft1`, `mft2`, or `mAB `).
enum Lut<'a> {
    Mft1 {
        n_in: usize,
        in_tables: &'a [u8],
        clut: Clut<'a>,
        out_tables: &'a [u8],
    },
    Mft2 {
        n_in: usize,
        n_in_entries: usize,
        n_out_entries: usize,
        in_tables: &'a [u8],
        clut: Clut<'a>,
        out_tables: &'a [u8],
    },
    Mab(Box<MabLut<'a>>),
}

impl<'a> Lut<'a> {
    fn parse(tag: &'a [u8], components: usize) -> Option<Self> {
        match tag.get(..4)? {
            b"mft1" => Self::parse_mft1(tag, components),
            b"mft2" => Self::parse_mft2(tag, components),
            b"mAB " => Self::parse_mab(tag, components),
            _ => None,
        }
    }

    fn parse_mft1(tag: &'a [u8], components: usize) -> Option<Self> {
        let n_in = usize::from(*tag.get(8)?);
        let n_out = usize::from(*tag.get(9)?);
        let grid_pts = usize::from(*tag.get(10)?);
        if n_in != components || n_out != 3 || grid_pts < 2 {
            return None;
        }
        let in_bytes = n_in.checked_mul(256)?;
        let in_end = 48usize.checked_add(in_bytes)?;
        let in_tables = tag.get(48..in_end)?;
        let clut = Clut::parse(tag.get(in_end..)?, [grid_pts; 4], n_in, 1)?;
        let out_start = in_end.checked_add(clut.byte_len())?;
        let out_end = out_start.checked_add(3 * 256)?;
        let out_tables = tag.get(out_start..out_end)?;
        Some(Self::Mft1 {
            n_in,
            in_tables,
            clut,
            out_tables,
        })
    }

    fn parse_mft2(tag: &'a [u8], components: usize) -> Option<Self> {
        let n_in = usize::from(*tag.get(8)?);
        let n_out = usize::from(*tag.get(9)?);
        let grid_pts = usize::from(*tag.get(10)?);
        if n_in != components || n_out != 3 || grid_pts < 2 {
            return None;
        }
        let n_in_entries = usize::from(short(tag, 48)?);
        let n_out_entries = usize::from(short(tag, 50)?);
        if !(2..=MAX_ENTRIES).contains(&n_in_entries) || !(2..=MAX_ENTRIES).contains(&n_out_entries)
        {
            return None;
        }
        let in_bytes = n_in.checked_mul(n_in_entries)?.checked_mul(2)?;
        let in_end = 52usize.checked_add(in_bytes)?;
        let in_tables = tag.get(52..in_end)?;
        let clut = Clut::parse(tag.get(in_end..)?, [grid_pts; 4], n_in, 2)?;
        let out_start = in_end.checked_add(clut.byte_len())?;
        let out_bytes = 3usize.checked_mul(n_out_entries)?.checked_mul(2)?;
        let out_end = out_start.checked_add(out_bytes)?;
        let out_tables = tag.get(out_start..out_end)?;
        Some(Self::Mft2 {
            n_in,
            n_in_entries,
            n_out_entries,
            in_tables,
            clut,
            out_tables,
        })
    }

    fn parse_mab(tag: &'a [u8], components: usize) -> Option<Self> {
        let n_in = usize::from(*tag.get(8)?);
        let n_out = usize::from(*tag.get(9)?);
        if n_in != components || n_out != 3 {
            return None;
        }
        let b_off = long(tag, 12)? as usize;
        let mat_off = long(tag, 16)? as usize;
        let m_off = long(tag, 20)? as usize;
        let clut_off = long(tag, 24)? as usize;
        let a_off = long(tag, 28)? as usize;

        if clut_off == 0 && n_in != n_out {
            return None;
        }
        let a_curves = if a_off != 0 {
            Some(parse_curve_list(tag, a_off, n_in)?)
        } else {
            None
        };
        let clut = if clut_off != 0 {
            let section = tag.get(clut_off..)?;
            if section.len() < 20 {
                return None;
            }
            let mut grid = [0usize; 4];
            for (c, slot) in grid.iter_mut().enumerate().take(n_in) {
                *slot = usize::from(section[c]);
            }
            let precision = section[16];
            Some(Clut::parse(section.get(20..)?, grid, n_in, precision)?)
        } else {
            None
        };
        let m_curves = if m_off != 0 {
            Some(parse_curve_list(tag, m_off, 3)?.try_into().ok()?)
        } else {
            None
        };
        let matrix = if mat_off != 0 {
            let mut m = [0.0f64; 12];
            for (i, slot) in m.iter_mut().enumerate() {
                let v = fixed(tag, mat_off.checked_add(i * 4)?)?;
                if !v.is_finite() {
                    return None;
                }
                *slot = v;
            }
            Some(m)
        } else {
            None
        };
        let b_curves = if b_off != 0 {
            Some(parse_curve_list(tag, b_off, 3)?.try_into().ok()?)
        } else {
            None
        };
        Some(Self::Mab(Box::new(MabLut {
            n_in,
            a_curves,
            clut,
            m_curves,
            matrix,
            b_curves,
        })))
    }

    fn lab_encoding(&self) -> LabEncoding {
        match self {
            Self::Mft2 { .. } => LabEncoding::LegacyV2,
            Self::Mft1 { .. } | Self::Mab(_) => LabEncoding::V4,
        }
    }

    fn eval(&self, input: &[f64]) -> [f64; 3] {
        match self {
            Self::Mft1 {
                n_in,
                in_tables,
                clut,
                out_tables,
            } => {
                let mut x = [0.0f64; 4];
                for c in 0..*n_in {
                    x[c] = interp_u8_table(&in_tables[c * 256..(c + 1) * 256], input[c]);
                }
                let mid = clut.eval(&x[..*n_in]);
                std::array::from_fn(|o| {
                    interp_u8_table(&out_tables[o * 256..(o + 1) * 256], mid[o])
                })
            }
            Self::Mft2 {
                n_in,
                n_in_entries,
                n_out_entries,
                in_tables,
                clut,
                out_tables,
            } => {
                let in_stride = n_in_entries * 2;
                let mut x = [0.0f64; 4];
                for c in 0..*n_in {
                    x[c] = interp_u16_table(
                        &in_tables[c * in_stride..(c + 1) * in_stride],
                        *n_in_entries,
                        input[c],
                    );
                }
                let mid = clut.eval(&x[..*n_in]);
                let out_stride = n_out_entries * 2;
                std::array::from_fn(|o| {
                    interp_u16_table(
                        &out_tables[o * out_stride..(o + 1) * out_stride],
                        *n_out_entries,
                        mid[o],
                    )
                })
            }
            Self::Mab(mab) => {
                let MabLut {
                    n_in,
                    a_curves,
                    clut,
                    m_curves,
                    matrix,
                    b_curves,
                } = &**mab;
                let mut x = [0.0f64; 4];
                for c in 0..*n_in {
                    x[c] = match a_curves {
                        Some(curves) => curves[c].at(input[c]),
                        None => input[c].clamp(0.0, 1.0),
                    };
                }
                let mut y = match clut {
                    Some(clut) => clut.eval(&x[..*n_in]),
                    None => [x[0], x[1], x[2]],
                };
                if let Some(curves) = m_curves {
                    for o in 0..3 {
                        y[o] = curves[o].at(y[o]);
                    }
                }
                if let Some(m) = matrix {
                    let [y0, y1, y2] = y;
                    y = [
                        (m[0] * y0 + m[1] * y1 + m[2] * y2 + m[9]).clamp(0.0, 1.0),
                        (m[3] * y0 + m[4] * y1 + m[5] * y2 + m[10]).clamp(0.0, 1.0),
                        (m[6] * y0 + m[7] * y1 + m[8] * y2 + m[11]).clamp(0.0, 1.0),
                    ];
                }
                if let Some(curves) = b_curves {
                    for o in 0..3 {
                        y[o] = curves[o].at(y[o]);
                    }
                }
                y
            }
        }
    }
}

fn parse_curve_list(tag: &[u8], start: usize, count: usize) -> Option<Vec<Curve>> {
    let mut out = Vec::with_capacity(count);
    let mut pos = start;
    for i in 0..count {
        let (c, len) = curve_with_len(tag.get(pos..)?)?;
        out.push(c);
        if i + 1 < count {
            let aligned = len.checked_add(3)? & !3;
            pos = pos.checked_add(aligned)?;
        }
    }
    Some(out)
}

fn lut_profile(data: &[u8], pcs: Pcs, components: usize) -> Option<Profile> {
    let lut = tag(data, b"A2B0")
        .and_then(|t| Lut::parse(t, components))
        .or_else(|| tag(data, b"A2B1").and_then(|t| Lut::parse(t, components)))?;
    let d50_to_linear = xyz_to_linear(D50_WHITE_POINT);
    let lab_enc = lut.lab_encoding();

    let to_srgb = |input: &[f64]| -> Option<[f64; 3]> {
        let raw = lut.eval(input);
        let xyz = match pcs {
            Pcs::Xyz => raw.map(|v| v * (65535.0 / 32768.0)),
            Pcs::Lab => {
                let lab = match lab_enc {
                    LabEncoding::LegacyV2 => [
                        raw[0] * (65535.0 * 100.0 / 65280.0),
                        raw[1] * (65535.0 / 256.0) - 128.0,
                        raw[2] * (65535.0 / 256.0) - 128.0,
                    ],
                    LabEncoding::V4 => [
                        raw[0] * 100.0,
                        raw[1] * 255.0 - 128.0,
                        raw[2] * 255.0 - 128.0,
                    ],
                };
                lab_to_xyz_d50(lab)
            }
        };
        let srgb = apply(&d50_to_linear, xyz).map(encode);
        srgb.iter().all(|v| v.is_finite()).then_some(srgb)
    };

    match components {
        4 => {
            let n = CMYK_GRID;
            let at = |i: usize| i as f64 / (n - 1) as f64;
            let mut values = Vec::with_capacity(n * n * n * n * 3);
            let mut is_device = true;
            for i in 0..n * n * n * n {
                let cmyk = [
                    at(i % n),
                    at(i / n % n),
                    at(i / (n * n) % n),
                    at(i / (n * n * n)),
                ];
                let srgb = to_srgb(&cmyk)?;
                if is_device {
                    let dev = cmyk_to_srgb(cmyk[0], cmyk[1], cmyk[2], cmyk[3]);
                    is_device = srgb
                        .iter()
                        .zip(dev)
                        .all(|(a, b)| (a.clamp(0.0, 1.0) - b).abs() <= TOLERANCE);
                }
                values.extend(srgb);
            }
            if is_device {
                return Some(Profile::device(ColorSpace::DeviceCMYK));
            }
            let space = ColorSpace::DeviceN {
                names: [&b"Cyan"[..], b"Magenta", b"Yellow", b"Black"]
                    .map(<[u8]>::to_vec)
                    .into(),
                alternate: Box::new(ColorSpace::DeviceRGB),
                tint_transform: sampled(&[n; 4], 3, values.into_iter())?,
            };
            Some(Profile::device(space))
        }
        3 => {
            let n = RGB_GRID;
            let at = |i: usize| i as f64 / (n - 1) as f64;
            let mut values = Vec::with_capacity(n * n * n * 3);
            let mut is_device = true;
            for i in 0..n * n * n {
                let rgb = [at(i % n), at(i / n % n), at(i / (n * n))];
                let srgb = to_srgb(&rgb)?;
                if is_device {
                    is_device = srgb
                        .iter()
                        .zip(rgb)
                        .all(|(a, b)| (a.clamp(0.0, 1.0) - b).abs() <= TOLERANCE);
                }
                values.extend(srgb);
            }
            if is_device {
                return Some(Profile::device(ColorSpace::DeviceRGB));
            }
            let space = ColorSpace::DeviceN {
                names: [&b"Red"[..], b"Green", b"Blue"].map(<[u8]>::to_vec).into(),
                alternate: Box::new(ColorSpace::DeviceRGB),
                tint_transform: sampled(&[n; 3], 3, values.into_iter())?,
            };
            Some(Profile::device(space))
        }
        1 => {
            let n = GRAY_GRID;
            let mut values = Vec::with_capacity(n * 3);
            let mut is_device = true;
            for i in 0..n {
                let g = i as f64 / (n - 1) as f64;
                let srgb = to_srgb(&[g])?;
                if is_device {
                    is_device = srgb
                        .iter()
                        .all(|a| (a.clamp(0.0, 1.0) - g).abs() <= TOLERANCE);
                }
                values.extend(srgb);
            }
            if is_device {
                return Some(Profile::device(ColorSpace::DeviceGray));
            }
            let space = ColorSpace::Separation {
                name: b"Gray".to_vec(),
                alternate: Box::new(ColorSpace::DeviceRGB),
                tint_transform: sampled(&[n], 3, values.into_iter())?,
            };
            Some(Profile::device(space))
        }
        _ => None,
    }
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
    curve_with_len(value).map(|(c, _)| c)
}

fn curve_with_len(value: &[u8]) -> Option<(Curve, usize)> {
    match value.get(..4)? {
        b"curv" => match long(value, 8)? as usize {
            0 => Some((Curve::Gamma(1.0), 12)),
            1 => {
                let gamma = f64::from(short(value, 12)?) / 256.0;
                (gamma > 0.0).then_some((Curve::Gamma(gamma), 14))
            }
            count => {
                let table_bytes = count.checked_mul(2)?;
                let values = value.get(12..)?.get(..table_bytes)?;
                let values = values
                    .chunks_exact(2)
                    .map(|v| u16::from_be_bytes([v[0], v[1]]))
                    .collect();
                Some((Curve::Table(values), 12usize.checked_add(table_bytes)?))
            }
        },
        b"para" => {
            let kind = short(value, 8)?;
            let p = |i: usize| fixed(value, 12 + 4 * i);
            let g = p(0)?;
            let (all, n_params) = match kind {
                0 if g > 0.0 => return Some((Curve::Gamma(g), 16)),
                // Zero below -b/a, or the constant c.
                1 => {
                    let (a, b) = (p(1)?, p(2)?);
                    let d = if a == 0.0 { 0.0 } else { -b / a };
                    ([g, a, b, 0.0, d, 0.0, 0.0], 3)
                }
                2 => {
                    let (a, b, c) = (p(1)?, p(2)?, p(3)?);
                    let d = if a == 0.0 { 0.0 } else { -b / a };
                    ([g, a, b, 0.0, d, c, c], 4)
                }
                3 => ([g, p(1)?, p(2)?, p(3)?, p(4)?, 0.0, 0.0], 5),
                4 => ([g, p(1)?, p(2)?, p(3)?, p(4)?, p(5)?, p(6)?], 7),
                _ => return None,
            };
            Some((Curve::Parametric(all), 12 + 4 * n_params))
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

    fn profile_with_pcs(space: &[u8; 4], pcs: &[u8; 4], tags: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut out = vec![0u8; 128];
        out[16..20].copy_from_slice(space);
        out[20..24].copy_from_slice(pcs);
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

    fn identity_matrix_bytes() -> Vec<u8> {
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            .into_iter()
            .flat_map(number)
            .collect()
    }

    fn lab_v2_u16(l: f64, a: f64, b: f64) -> [u16; 3] {
        [
            (l * 65280.0 / 100.0).round().clamp(0.0, 65535.0) as u16,
            ((a + 128.0) * 256.0).round().clamp(0.0, 65535.0) as u16,
            ((b + 128.0) * 256.0).round().clamp(0.0, 65535.0) as u16,
        ]
    }

    fn lab_v4_u16(l: f64, a: f64, b: f64) -> [u16; 3] {
        [
            (l * 65535.0 / 100.0).round().clamp(0.0, 65535.0) as u16,
            ((a + 128.0) * 65535.0 / 255.0).round().clamp(0.0, 65535.0) as u16,
            ((b + 128.0) * 65535.0 / 255.0).round().clamp(0.0, 65535.0) as u16,
        ]
    }

    fn xyz_u16(xyz: [f64; 3]) -> [u16; 3] {
        xyz.map(|v| (v * 32768.0).round().clamp(0.0, 65535.0) as u16)
    }

    fn build_mft2(n_in: u8, grid: u8, clut_fn: impl Fn(&[f64]) -> [u16; 3]) -> Vec<u8> {
        let mut out = b"mft2\0\0\0\0".to_vec();
        out.extend([n_in, 3, grid, 0]);
        out.extend(identity_matrix_bytes());
        out.extend(2u16.to_be_bytes());
        out.extend(2u16.to_be_bytes());
        for _ in 0..n_in {
            out.extend(0u16.to_be_bytes());
            out.extend(65535u16.to_be_bytes());
        }
        let g = usize::from(grid);
        let n = usize::from(n_in);
        let total = g.pow(n as u32);
        for flat in 0..total {
            let mut rem = flat;
            let mut coords = vec![0.0; n];
            for c in (0..n).rev() {
                coords[c] = (rem % g) as f64 / (g - 1) as f64;
                rem /= g;
            }
            for v in clut_fn(&coords) {
                out.extend(v.to_be_bytes());
            }
        }
        for _ in 0..3 {
            out.extend(0u16.to_be_bytes());
            out.extend(65535u16.to_be_bytes());
        }
        out
    }

    fn build_mft1(n_in: u8, grid: u8, clut_fn: impl Fn(&[f64]) -> [u8; 3]) -> Vec<u8> {
        let mut out = b"mft1\0\0\0\0".to_vec();
        out.extend([n_in, 3, grid, 0]);
        out.extend(identity_matrix_bytes());
        for _ in 0..n_in {
            out.extend(0u8..=255u8);
        }
        let g = usize::from(grid);
        let n = usize::from(n_in);
        let total = g.pow(n as u32);
        for flat in 0..total {
            let mut rem = flat;
            let mut coords = vec![0.0; n];
            for c in (0..n).rev() {
                coords[c] = (rem % g) as f64 / (g - 1) as f64;
                rem /= g;
            }
            out.extend(clut_fn(&coords));
        }
        for _ in 0..3 {
            out.extend(0u8..=255u8);
        }
        out
    }

    #[test]
    fn cmyk_mft2_lab_and_xyz_profiles() {
        // Legacy v2 16-bit Lab: C=0 -> paper white (L*=100, a*=0, b*=0), C=1 -> deep navy (L*=32, a*=7, b*=-39).
        let tag_lab = build_mft2(4, 2, |cmyk| {
            let c = cmyk[0];
            let k = cmyk[3];
            let l = (100.0 * (1.0 - 0.68 * c) * (1.0 - k)).max(0.0);
            let a = 7.0 * c * (1.0 - k);
            let b = -39.0 * c * (1.0 - k);
            lab_v2_u16(l, a, b)
        });
        let prof_lab = profile_with_pcs(b"CMYK", b"Lab ", &[(b"A2B0", tag_lab)]);
        let parsed = Profile::parse(&prof_lab, 4).unwrap();
        assert!(parsed.additive.is_none());
        assert_color(&parsed.space, &[0.0, 0.0, 0.0, 0.0], [255.0, 255.0, 255.0]);
        assert_color(&parsed.space, &[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]);
        let d50 = xyz_to_linear(D50_WHITE_POINT);
        let expected_navy = apply(&d50, lab_to_xyz_d50([32.0, 7.0, -39.0]))
            .map(|v| encode(v).clamp(0.0, 1.0) * 255.0);
        assert_color(&parsed.space, &[1.0, 0.0, 0.0, 0.0], expected_navy);

        // XYZ PCS: paper white = D50, pure M = sRGB red primary (D50).
        let tag_xyz = build_mft2(4, 2, |cmyk| {
            let m = cmyk[1];
            let k = cmyk[3];
            let xyz = std::array::from_fn(|i| {
                ((1.0 - m) * D50_WHITE_POINT[i] + m * SRGB[0][i]) * (1.0 - k)
            });
            xyz_u16(xyz)
        });
        let prof_xyz = profile_with_pcs(b"CMYK", b"XYZ ", &[(b"A2B0", tag_xyz)]);
        let parsed_xyz = Profile::parse(&prof_xyz, 4).unwrap();
        assert_color(
            &parsed_xyz.space,
            &[0.0, 0.0, 0.0, 0.0],
            [255.0, 255.0, 255.0],
        );
        assert_color(&parsed_xyz.space, &[0.0, 1.0, 0.0, 0.0], [255.0, 0.0, 0.0]);
        assert_color(&parsed_xyz.space, &[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]);
    }

    #[test]
    fn cmyk_mft1_lab_and_xyz_profiles() {
        let tag_lab = build_mft1(4, 2, |cmyk| {
            let y = cmyk[2];
            let k = cmyk[3];
            let l = ((100.0 * (1.0 - 0.1 * y) * (1.0 - k)) * 255.0 / 100.0).round() as u8;
            let a = 128u8;
            let b = (128.0 + 80.0 * y * (1.0 - k)).round().clamp(0.0, 255.0) as u8;
            [l, a, b]
        });
        let prof = profile_with_pcs(b"CMYK", b"Lab ", &[(b"A2B0", tag_lab)]);
        let parsed = Profile::parse(&prof, 4).unwrap();
        assert_color(&parsed.space, &[0.0, 0.0, 0.0, 0.0], [255.0, 255.0, 255.0]);
        assert_color(&parsed.space, &[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]);
        let d50 = xyz_to_linear(D50_WHITE_POINT);
        let expected_yellow = apply(&d50, lab_to_xyz_d50([90.0, 0.0, 80.0]))
            .map(|v| encode(v).clamp(0.0, 1.0) * 255.0);
        assert_color(&parsed.space, &[0.0, 0.0, 1.0, 0.0], expected_yellow);

        let q_blue = SRGB[2].map(|v| (v * 32768.0 / 257.0).round().clamp(0.0, 255.0) as u8);
        let tag_xyz = build_mft1(4, 2, |cmyk| {
            let c = cmyk[0];
            let xyz = std::array::from_fn(|i| (1.0 - c) * D50_WHITE_POINT[i] + c * SRGB[2][i]);
            xyz.map(|v| (v * 32768.0 / 257.0).round().clamp(0.0, 255.0) as u8)
        });
        let prof_xyz = profile_with_pcs(b"CMYK", b"XYZ ", &[(b"A2B1", tag_xyz)]);
        let parsed_xyz = Profile::parse(&prof_xyz, 4).unwrap();
        let expected_blue = apply(
            &d50,
            q_blue.map(|b| f64::from(b) / 255.0 * (65535.0 / 32768.0)),
        )
        .map(|v| encode(v).clamp(0.0, 1.0) * 255.0);
        assert_color(&parsed_xyz.space, &[1.0, 0.0, 0.0, 0.0], expected_blue);
    }

    #[test]
    fn mab_v4_cmyk_rgb_and_gray_lut_profiles() {
        // Build an ICC v4 `mAB ` CMYK -> Lab tag with A curves, asymmetric [2,3,2,2] 16-bit CLUT,
        // M curves, identity matrix, and B curves.
        let mut mab = b"mAB \0\0\0\0".to_vec();
        mab.extend([4u8, 3, 0, 0]);
        // Placeholders for B, Matrix, M, CLUT, A offsets (5 * 4 bytes).
        mab.extend([0u8; 20]);
        let pad4 = |buf: &mut Vec<u8>| {
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
        };
        let b_off = mab.len() as u32;
        for _ in 0..3 {
            mab.extend(table(&[]));
            pad4(&mut mab);
        }
        let mat_off = mab.len() as u32;
        mab.extend(identity_matrix_bytes());
        mab.extend([0.0, 0.0, 0.0].into_iter().flat_map(number));
        let m_off = mab.len() as u32;
        for _ in 0..3 {
            mab.extend(parametric(0, &[1.0]));
            pad4(&mut mab);
        }
        let clut_off = mab.len() as u32;
        let grid = [2usize, 3, 2, 2];
        let mut grid_hdr = [0u8; 20];
        for (i, &g) in grid.iter().enumerate() {
            grid_hdr[i] = g as u8;
        }
        grid_hdr[16] = 2; // 16-bit precision
        mab.extend(grid_hdr);
        for c in 0..grid[0] {
            for m in 0..grid[1] {
                for y in 0..grid[2] {
                    for k in 0..grid[3] {
                        let cf = c as f64 / (grid[0] - 1) as f64;
                        let mf = m as f64 / (grid[1] - 1) as f64;
                        let yf = y as f64 / (grid[2] - 1) as f64;
                        let kf = k as f64 / (grid[3] - 1) as f64;
                        let l = (100.0 * (1.0 - 0.5 * mf - 0.2 * cf) * (1.0 - kf)).max(0.0);
                        let a = 60.0 * mf * (1.0 - kf);
                        let b = 50.0 * (yf - cf) * (1.0 - kf);
                        for v in lab_v4_u16(l, a, b) {
                            mab.extend(v.to_be_bytes());
                        }
                    }
                }
            }
        }
        pad4(&mut mab);
        let a_off = mab.len() as u32;
        for _ in 0..4 {
            mab.extend(table(&[]));
            pad4(&mut mab);
        }
        mab[12..16].copy_from_slice(&b_off.to_be_bytes());
        mab[16..20].copy_from_slice(&mat_off.to_be_bytes());
        mab[20..24].copy_from_slice(&m_off.to_be_bytes());
        mab[24..28].copy_from_slice(&clut_off.to_be_bytes());
        mab[28..32].copy_from_slice(&a_off.to_be_bytes());

        let prof = profile_with_pcs(b"CMYK", b"Lab ", &[(b"A2B0", mab)]);
        let parsed = Profile::parse(&prof, 4).unwrap();
        assert_color(&parsed.space, &[0.0, 0.0, 0.0, 0.0], [255.0, 255.0, 255.0]);
        assert_color(&parsed.space, &[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]);
        let d50 = xyz_to_linear(D50_WHITE_POINT);
        let expected_magenta = apply(&d50, lab_to_xyz_d50([50.0, 60.0, 0.0]))
            .map(|v| encode(v).clamp(0.0, 1.0) * 255.0);
        assert_color(&parsed.space, &[0.0, 1.0, 0.0, 0.0], expected_magenta);

        // RGB LUT-only profile via A2B1 fallback (no rXYZ/rTRC, no A2B0).
        let rgb_lut = build_mft2(3, 2, |rgb| {
            let xyz = std::array::from_fn(|i| {
                rgb[0] * SRGB[0][i] + rgb[1] * SRGB[1][i] + rgb[2] * SRGB[2][i]
            });
            xyz_u16(xyz)
        });
        let rgb_prof = profile_with_pcs(b"RGB ", b"XYZ ", &[(b"A2B1", rgb_lut)]);
        let parsed_rgb = Profile::parse(&rgb_prof, 3).unwrap();
        assert_color(&parsed_rgb.space, &[1.0, 0.0, 0.0], [255.0, 0.0, 0.0]);
        assert_color(&parsed_rgb.space, &[0.0, 1.0, 0.0], [0.0, 255.0, 0.0]);

        // GRAY LUT-only profile with Lab PCS (no kTRC).
        let gray_lut = build_mft1(1, 2, |g| [(g[0] * 255.0).round() as u8, 128, 128]);
        let gray_prof = profile_with_pcs(b"GRAY", b"Lab ", &[(b"A2B0", gray_lut)]);
        let parsed_gray = Profile::parse(&gray_prof, 1).unwrap();
        assert_color(&parsed_gray.space, &[0.0], [0.0, 0.0, 0.0]);
        assert_color(&parsed_gray.space, &[1.0], [255.0, 255.0, 255.0]);
    }

    #[test]
    fn hostile_lut_profiles_are_refused() {
        // Oversized CLUT grid (255^4) must be rejected without allocating.
        let mut bomb = b"mft1\0\0\0\0".to_vec();
        bomb.extend([4u8, 3, 255, 0]);
        bomb.extend(vec![0u8; 4096]);
        assert!(
            Profile::parse(&profile_with_pcs(b"CMYK", b"Lab ", &[(b"A2B0", bomb)]), 4).is_none()
        );

        // Truncated mft2 tag.
        let good = build_mft2(4, 2, |_| [0, 0x8000, 0x8000]);
        assert!(
            Profile::parse(
                &profile_with_pcs(
                    b"CMYK",
                    b"Lab ",
                    &[(b"A2B0", good[..good.len() - 1].to_vec())]
                ),
                4
            )
            .is_none()
        );

        // Wrong channel count.
        assert!(
            Profile::parse(
                &profile_with_pcs(b"CMYK", b"Lab ", &[(b"A2B0", good.clone())]),
                3
            )
            .is_none()
        );

        // Invalid mAB with out-of-bounds offset and missing CLUT for 4->3.
        let mut bad_mab = b"mAB \0\0\0\0".to_vec();
        bad_mab.extend([4u8, 3, 0, 0]);
        bad_mab.extend(0xFFFF_FFFFu32.to_be_bytes());
        bad_mab.extend([0u8; 16]);
        assert!(
            Profile::parse(
                &profile_with_pcs(b"CMYK", b"Lab ", &[(b"A2B0", bad_mab)]),
                4
            )
            .is_none()
        );
    }
}
