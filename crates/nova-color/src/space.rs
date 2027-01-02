//! PDF Color Spaces per ISO 32000-1 §8.6.

use std::sync::{Arc, LazyLock};

use nova_core::{Budget, NovaError, NovaResult};
use nova_ps::PdfFunction;

/// Standard CIE D65 white point (2° observer, Y = 1.0).
pub const D65_WHITE_POINT: [f64; 3] = [0.95047, 1.00000, 1.08883];

/// Standard CIE D50 white point (2° observer, Y = 1.0).
pub const D50_WHITE_POINT: [f64; 3] = [0.96422, 1.00000, 0.82521];

/// Bradford chromatic adaptation cone-response matrix.
const BRADFORD: [[f64; 3]; 3] = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

const BRADFORD_INV: [[f64; 3]; 3] = invert_3x3(BRADFORD);

/// CIE XYZ (D65) -> linear sRGB matrix (IEC 61966-2-1).
const XYZ_D65_TO_LINEAR_SRGB: [[f64; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

const fn invert_3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];

    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);

    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];

    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let inv = 1.0 / det;

    [
        [c00 * inv, c10 * inv, c20 * inv],
        [c01 * inv, c11 * inv, c21 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ]
}

#[inline]
fn mul_mat3_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Converts CIE XYZ relative to `src_white_point` into sRGB `[0.0, 1.0]^3`
/// using Bradford chromatic adaptation to D65 and the IEC 61966-2-1 transfer function.
pub fn xyz_to_srgb(xyz: [f64; 3], src_white_point: [f64; 3]) -> [f64; 3] {
    let adapted = adapt_bradford_to_d65(xyz, src_white_point);
    let lin = mul_mat3_vec3(&XYZ_D65_TO_LINEAR_SRGB, adapted);
    [
        linear_to_srgb(lin[0]),
        linear_to_srgb(lin[1]),
        linear_to_srgb(lin[2]),
    ]
}

fn adapt_bradford_to_d65(xyz: [f64; 3], src_wp: [f64; 3]) -> [f64; 3] {
    if !src_wp.iter().all(|c| c.is_finite() && *c > 1e-12) {
        return xyz;
    }
    let src_cone = mul_mat3_vec3(&BRADFORD, src_wp);
    if src_cone.iter().any(|c| c.abs() < 1e-12) {
        return xyz;
    }
    let dst_cone = mul_mat3_vec3(&BRADFORD, D65_WHITE_POINT);
    let xyz_cone = mul_mat3_vec3(&BRADFORD, xyz);
    let scaled = [
        xyz_cone[0] * (dst_cone[0] / src_cone[0]),
        xyz_cone[1] * (dst_cone[1] / src_cone[1]),
        xyz_cone[2] * (dst_cone[2] / src_cone[2]),
    ];
    mul_mat3_vec3(&BRADFORD_INV, scaled)
}

/// Fast `sqrt`-indexed 2048-entry LUT for `1.055 * c^(1/2.4) - 0.055` (`u = sqrt(c)`),
/// keeping maximum error under `1.5e-7` across `(0.0031308, 1.0]` while avoiding `libm::pow`.
/// Stores the smooth power curve at every entry so interpolation never crosses the linear breakpoint.
const LINEAR_TO_SRGB_LUT_N: usize = 2048;
static LINEAR_TO_SRGB_LUT: LazyLock<[f64; LINEAR_TO_SRGB_LUT_N + 1]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let u = i as f64 / LINEAR_TO_SRGB_LUT_N as f64;
        let c = u * u;
        (1.055 * c.powf(1.0 / 2.4) - 0.055).clamp(0.0, 1.0)
    })
});

/// IEC 61966-2-1 linear sRGB -> sRGB transfer curve.
#[inline]
pub fn linear_to_srgb(c: f64) -> f64 {
    if !c.is_finite() {
        return 0.0;
    }
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        let lut = &*LINEAR_TO_SRGB_LUT;
        let pos = c.sqrt() * LINEAR_TO_SRGB_LUT_N as f64;
        let idx = (pos as usize).min(LINEAR_TO_SRGB_LUT_N - 1);
        let frac = pos - idx as f64;
        (lut[idx] + (lut[idx + 1] - lut[idx]) * frac).clamp(0.0, 1.0)
    }
}

/// Inverse of [`linear_to_srgb`].
#[inline]
pub fn srgb_to_linear(c: f64) -> f64 {
    let c = clamp01(c);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn clamp01(v: f64) -> f64 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

/// CIELAB coordinates (D50, 2° observer, white backing) of paper with each combination of solid
/// inks, indexed by `c + 2*m + 4*y + 8*k`.
///
/// They are the 16 patches with inks of 0 % and 100 % of the characterization data FOGRA39L
/// (Fogra, 2006), published in the CMYK registry of the ICC
/// (<https://registry.color.org/cmyk-registry/fogra39>). They stand for offset printing on coated
/// paper (types 1 and 2) according to ISO 12647-2:2004/Amd 1:2007, whose aims for the solids and
/// their overprints without black are the first eight.
const FOGRA39_SOLIDS: [[f64; 3]; 16] = [
    [95.00, 0.00, -2.00],    // 0000 paper
    [55.00, -37.00, -50.00], // 1000 C
    [48.00, 74.00, -3.00],   // 0100 M
    [24.00, 22.00, -46.00],  // 1100 CM
    [89.00, -5.00, 93.00],   // 0010 Y
    [50.00, -65.00, 27.00],  // 1010 CY
    [47.00, 68.00, 48.00],   // 0110 MY
    [23.00, 0.00, 0.00],     // 1110 CMY
    [16.00, 0.00, 0.00],     // 0001 K
    [10.41, -8.20, -10.25],  // 1001 CK
    [10.42, 13.93, 1.35],    // 0101 MK
    [7.88, 5.79, -5.94],     // 1101 CMK
    [15.71, -3.08, 11.68],   // 0011 YK
    [11.32, -12.88, 3.56],   // 1011 CYK
    [11.33, 8.61, 7.28],     // 0111 MYK
    [8.71, -0.07, 2.06],     // 1111 CMYK
];

/// Tone value increase of cyan, magenta, yellow and black at 50 %, which is how much more paper
/// their dots cover there: the colorimetric values that the registry gives for FOGRA39.
const FOGRA39_INCREASE: [f64; 4] = [0.150, 0.137, 0.144, 0.172];

/// CIELAB to XYZ relative to `white` (ISO 32000-1 §8.6.5.4, CIE 15).
fn lab_to_xyz([l_star, a_star, b_star]: [f64; 3], white: [f64; 3]) -> [f64; 3] {
    let m = (l_star + 16.0) / 116.0;
    let g = |x: f64| {
        if x >= 6.0 / 29.0 {
            x * x * x
        } else {
            (108.0 / 841.0) * (x - 4.0 / 29.0)
        }
    };
    [
        white[0] * g(m + a_star / 500.0),
        white[1] * g(m),
        white[2] * g(m - b_star / 200.0),
    ]
}

/// Linear light, in the primaries of sRGB, of [`FOGRA39_SOLIDS`], with the same indices.
///
/// The paper is the white of the page (media-relative colorimetry, ISO 32000-1 §8.6.5.8), and the
/// four inks together are its black: each of X, Y and Z is scaled so that both are exact, which is
/// what black point compensation does (ISO 18619). Then come the Bradford adaptation from D50 to
/// D65 and the matrix of IEC 61966-2-1.
///
/// Solid cyan and others are more saturated than what sRGB can show, and that matters for their
/// tints, which are inside, so nothing is clipped here.
static SOLID_INKS: LazyLock<[[f64; 3]; 16]> = LazyLock::new(|| {
    let solids = FOGRA39_SOLIDS.map(|lab| lab_to_xyz(lab, D50_WHITE_POINT));
    let (paper, black) = (solids[0], solids[15]);
    let linear = solids.map(|xyz| {
        let scale = |i: usize| D50_WHITE_POINT[i] * (xyz[i] - black[i]) / (paper[i] - black[i]);
        let adapted = adapt_bradford_to_d65(std::array::from_fn(scale), D50_WHITE_POINT);
        mul_mat3_vec3(&XYZ_D65_TO_LINEAR_SRGB, adapted)
    });
    // The matrix has seven digits, but nothing has to remain of that in the white of the page.
    linear.map(|rgb| std::array::from_fn(|i| rgb[i] / linear[0][i]))
});

/// Linear light, in the primaries of sRGB, reflected by paper with each combination of solid cyan,
/// magenta, yellow and black inks, indexed by `c + 2*m + 4*y + 8*k`. Some are out of `[0.0, 1.0]`.
pub fn solid_inks_linear() -> &'static [[f64; 3]; 16] {
    &SOLID_INKS
}

/// Area that `ink` (0 to 3 for cyan, magenta, yellow and black) covers on paper for a nominal
/// `tint` in `[0.0, 1.0]`. Dots spread when they are printed, most of all in the midtones.
///
/// The increase is a parabola, zero in paper and in solid ink, with the published value at 50 %.
/// At 40 % it is less than one point away from the other values of the registry.
#[inline]
pub fn ink_coverage(ink: usize, tint: f64) -> f64 {
    let t = clamp01(tint);
    t + 4.0 * FOGRA39_INCREASE[ink] * t * (1.0 - t)
}

/// Linear light, in the primaries of sRGB, reflected by paper with cyan, magenta, yellow and black
/// inks that cover the areas given by [`ink_coverage`]. Each combination of inks takes the area it
/// has when the dots of the four are placed independently (Neugebauer equations, with the areas of
/// Demichel), and their light adds up (Murray-Davies).
#[inline]
pub fn inks_to_linear(coverage: [f64; 4]) -> [f64; 3] {
    let solids = &*SOLID_INKS;
    let [c, m, y, k] = coverage;
    let (c0, m0, y0, k0) = (1.0 - c, 1.0 - m, 1.0 - y, 1.0 - k);
    let cm = [c0 * m0, c * m0, c0 * m, c * m];
    let yk = [y0 * k0, y * k0, y0 * k, y * k];
    let mut r = 0.0;
    let mut g = 0.0;
    let mut b = 0.0;
    for (yi, &wyk) in yk.iter().enumerate() {
        let base = yi * 4;
        for (ci, &wcm) in cm.iter().enumerate() {
            let w = wcm * wyk;
            let s = solids[base + ci];
            r += w * s[0];
            g += w * s[1];
            b += w * s[2];
        }
    }
    [clamp01(r), clamp01(g), clamp01(b)]
}

/// Converts `DeviceCMYK` `(c, m, y, k)` in `[0.0, 1.0]` to sRGB `[r, g, b]` as the inks of the
/// printing condition FOGRA39 (ISO 12647-2:2004/Amd 1:2007, offset on coated paper), with a
/// Neugebauer model of their 16 combinations and their published tone value increase.
#[inline]
pub fn cmyk_to_srgb(c: f64, m: f64, y: f64, k: f64) -> [f64; 3] {
    let tints = [c, m, y, k];
    let coverage = std::array::from_fn(|ink| ink_coverage(ink, tints[ink]));
    inks_to_linear(coverage).map(linear_to_srgb)
}

/// Precomputed inverse of [`cmyk_to_srgb`] (FOGRA39 Neugebauer model) as a 17×17×17 trilinear
/// LUT (`u16` little-endian `[c, m, y, k]` in `0..=65535`) generated by
/// `examples/gen_srgb_cmyk_lut.rs`. Embedded directly so first-call latency is zero.
const SRGB_TO_CMYK_LUT_N: usize = 17;
const SRGB_TO_CMYK_LUT: &[u8; SRGB_TO_CMYK_LUT_N * SRGB_TO_CMYK_LUT_N * SRGB_TO_CMYK_LUT_N * 8] =
    include_bytes!("srgb_to_cmyk_lut.bin");

#[inline]
fn srgb_to_cmyk_entry(ri: usize, gi: usize, bi: usize) -> [f64; 4] {
    const INV: f64 = 1.0 / 65535.0;
    let base = ((ri * SRGB_TO_CMYK_LUT_N + gi) * SRGB_TO_CMYK_LUT_N + bi) * 8;
    [
        f64::from(u16::from_le_bytes([
            SRGB_TO_CMYK_LUT[base],
            SRGB_TO_CMYK_LUT[base + 1],
        ])) * INV,
        f64::from(u16::from_le_bytes([
            SRGB_TO_CMYK_LUT[base + 2],
            SRGB_TO_CMYK_LUT[base + 3],
        ])) * INV,
        f64::from(u16::from_le_bytes([
            SRGB_TO_CMYK_LUT[base + 4],
            SRGB_TO_CMYK_LUT[base + 5],
        ])) * INV,
        f64::from(u16::from_le_bytes([
            SRGB_TO_CMYK_LUT[base + 6],
            SRGB_TO_CMYK_LUT[base + 7],
        ])) * INV,
    ]
}

/// Converts sRGB `[r, g, b]` in `[0.0, 1.0]` to `DeviceCMYK` `[c, m, y, k]` matching Nova's
/// FOGRA39 [`cmyk_to_srgb`] model so sRGB colors and rasters round-trip cleanly in CMYK groups.
#[inline]
pub fn srgb_to_cmyk(r: f64, g: f64, b: f64) -> [f64; 4] {
    const N: usize = SRGB_TO_CMYK_LUT_N;
    const SCALE: f64 = (N - 1) as f64;
    let r = clamp01(r);
    let g = clamp01(g);
    let b = clamp01(b);
    let fr = r * SCALE;
    let fg = g * SCALE;
    let fb = b * SCALE;
    let r0 = (fr as usize).min(N - 2);
    let g0 = (fg as usize).min(N - 2);
    let b0 = (fb as usize).min(N - 2);
    let tr = fr - r0 as f64;
    let tg = fg - g0 as f64;
    let tb = fb - b0 as f64;
    let c000 = srgb_to_cmyk_entry(r0, g0, b0);
    let c001 = srgb_to_cmyk_entry(r0, g0, b0 + 1);
    let c010 = srgb_to_cmyk_entry(r0, g0 + 1, b0);
    let c011 = srgb_to_cmyk_entry(r0, g0 + 1, b0 + 1);
    let c100 = srgb_to_cmyk_entry(r0 + 1, g0, b0);
    let c101 = srgb_to_cmyk_entry(r0 + 1, g0, b0 + 1);
    let c110 = srgb_to_cmyk_entry(r0 + 1, g0 + 1, b0);
    let c111 = srgb_to_cmyk_entry(r0 + 1, g0 + 1, b0 + 1);
    let mut out = [0.0; 4];
    for ch in 0..4 {
        let c00 = c000[ch] * (1.0 - tb) + c001[ch] * tb;
        let c01 = c010[ch] * (1.0 - tb) + c011[ch] * tb;
        let c10 = c100[ch] * (1.0 - tb) + c101[ch] * tb;
        let c11 = c110[ch] * (1.0 - tb) + c111[ch] * tb;
        let c0 = c00 * (1.0 - tg) + c01 * tg;
        let c1 = c10 * (1.0 - tg) + c11 * tg;
        out[ch] = clamp01(c0 * (1.0 - tr) + c1 * tr);
    }
    out
}

/// PDF Color Spaces (ISO 32000-1 §8.6).
#[derive(Debug, Clone, PartialEq)]
pub enum ColorSpace {
    /// 1 component in `[0, 1]` (0 = black, 1 = white).
    DeviceGray,
    /// 3 components `(R, G, B)` in `[0, 1]`.
    DeviceRGB,
    /// 4 components `(C, M, Y, K)` in `[0, 1]`. Initial color is `(0, 0, 0, 1)` (black).
    /// Without a profile, they are taken as the inks of FOGRA39 (see [`cmyk_to_srgb`]).
    DeviceCMYK,
    /// Indexed palette lookup into a `base` color space (§8.6.6.3).
    Indexed {
        base: Box<ColorSpace>,
        hival: u8,
        lookup: Vec<u8>,
    },
    /// Single colorant with tint transform to `alternate` (§8.6.6.4).
    Separation {
        name: Vec<u8>,
        alternate: Box<ColorSpace>,
        tint_transform: Arc<PdfFunction>,
    },
    /// Multi-colorant space with tint transform to `alternate` (§8.6.6.5).
    DeviceN {
        names: Vec<Vec<u8>>,
        alternate: Box<ColorSpace>,
        tint_transform: Arc<PdfFunction>,
    },
    /// CIE 1976 `L*a*b*` (§8.6.5.4). `range` is `[a_min, a_max, b_min, b_max]`.
    Lab {
        white_point: [f64; 3],
        black_point: [f64; 3],
        range: [f64; 4],
    },
    /// Calibrated grayscale (§8.6.5.2).
    CalGray {
        white_point: [f64; 3],
        black_point: [f64; 3],
        gamma: f64,
    },
    /// Calibrated RGB (§8.6.5.3). `matrix` is `[X_A, Y_A, Z_A, X_B, Y_B, Z_B, X_C, Y_C, Z_C]`.
    CalRGB {
        white_point: [f64; 3],
        black_point: [f64; 3],
        gamma: [f64; 3],
        matrix: [f64; 9],
    },
    /// ICC profile-based color space (§8.6.5.5) backed by its `alternate` color space.
    IccBased { n: u8, alternate: Box<ColorSpace> },
    /// Pattern color space (§8.7), optionally wrapping an underlying color space for uncolored patterns.
    Pattern { underlying: Option<Box<ColorSpace>> },
}

impl ColorSpace {
    /// Convenience constructor for `IccBased` with ISO 32000-1 Table 66 default alternates
    /// (`DeviceGray` for 1, `DeviceRGB` for 3, `DeviceCMYK` for 4).
    pub fn icc_based(n: u8, alternate: Option<ColorSpace>) -> NovaResult<Self> {
        let alt = match alternate {
            Some(cs) => {
                if cs.num_components() != usize::from(n) {
                    return Err(NovaError::Color(format!(
                        "IccBased: alternate has {} components, expected {n}",
                        cs.num_components()
                    )));
                }
                cs
            }
            None => match n {
                1 => Self::DeviceGray,
                3 => Self::DeviceRGB,
                4 => Self::DeviceCMYK,
                _ => {
                    return Err(NovaError::Color(format!(
                        "IccBased: invalid component count {n} (expected 1, 3, or 4)"
                    )));
                }
            },
        };
        Ok(Self::IccBased {
            n,
            alternate: Box::new(alt),
        })
    }

    /// Number of color components expected by this color space.
    pub fn num_components(&self) -> usize {
        match self {
            Self::DeviceGray
            | Self::Indexed { .. }
            | Self::Separation { .. }
            | Self::CalGray { .. } => 1,
            Self::DeviceRGB | Self::Lab { .. } | Self::CalRGB { .. } => 3,
            Self::DeviceCMYK => 4,
            Self::DeviceN { names, .. } => names.len(),
            Self::IccBased { n, .. } => usize::from(*n),
            Self::Pattern { underlying } => underlying.as_deref().map_or(0, Self::num_components),
        }
    }

    /// Initial / default color values per ISO 32000-1 §8.6.
    pub fn default_color(&self) -> Vec<f64> {
        match self {
            Self::DeviceGray | Self::Indexed { .. } | Self::CalGray { .. } => vec![0.0],
            Self::DeviceRGB | Self::CalRGB { .. } => vec![0.0, 0.0, 0.0],
            Self::DeviceCMYK => vec![0.0, 0.0, 0.0, 1.0],
            Self::Separation { .. } => vec![1.0],
            Self::DeviceN { names, .. } => vec![1.0; names.len()],
            Self::Lab { range, .. } => {
                let a_lo = range[0].min(range[1]);
                let a_hi = range[0].max(range[1]);
                let b_lo = range[2].min(range[3]);
                let b_hi = range[2].max(range[3]);
                vec![0.0, 0.0_f64.clamp(a_lo, a_hi), 0.0_f64.clamp(b_lo, b_hi)]
            }
            Self::IccBased { n, alternate } => {
                // ISO 32000-1 §8.6.5.5 Table 66: initial color is 0.0 for all components,
                // or the nearest value within Range if 0.0 is outside Range (even for N=4 CMYK).
                let ranges = alternate.component_ranges();
                if ranges.len() == usize::from(*n) {
                    ranges
                        .into_iter()
                        .map(|(lo, hi)| 0.0_f64.clamp(lo.min(hi), lo.max(hi)))
                        .collect()
                } else {
                    vec![0.0; usize::from(*n)]
                }
            }
            Self::Pattern { underlying } => underlying
                .as_deref()
                .map_or_else(Vec::new, Self::default_color),
        }
    }

    /// Valid component intervals `[min, max]` used when mapping `Indexed` lookup bytes
    /// into base color space components (ISO 32000-1 §8.6.6.3).
    pub fn component_ranges(&self) -> Vec<(f64, f64)> {
        match self {
            Self::Lab { range, .. } => {
                vec![(0.0, 100.0), (range[0], range[1]), (range[2], range[3])]
            }
            Self::IccBased { alternate, .. } => alternate.component_ranges(),
            Self::Indexed { hival, .. } => vec![(0.0, f64::from(*hival))],
            _ => vec![(0.0, 1.0); self.num_components()],
        }
    }

    /// Returns `true` if this color space is a `/None` `Separation` or a `DeviceN`
    /// where every colorant is `/None` (produces no visible marks per §8.6.6.4–§8.6.6.5).
    pub fn is_none_separation(&self) -> bool {
        match self {
            Self::Separation { name, .. } => name.as_slice() == b"None",
            Self::DeviceN { names, .. } => {
                !names.is_empty() && names.iter().all(|n| n.as_slice() == b"None")
            }
            _ => false,
        }
    }

    /// Converts a color in this color space to sRGB `[r, g, b]` with channels in `[0.0, 1.0]`.
    pub fn to_rgb(&self, components: &[f64], budget: &Budget) -> NovaResult<[f64; 3]> {
        self.to_rgb_with_depth(components, budget, 0)
    }

    /// Evaluates an `Indexed` color space at a specific integer `index` (clamped to `0..=hival`).
    pub fn eval_index(&self, index: u8, budget: &Budget) -> NovaResult<[f64; 3]> {
        self.eval_index_with_depth(index, budget, 0)
    }

    /// Decodes a raw `bits_per_component` image sample for an `Indexed` color space,
    /// applying optional `/Decode [d_min d_max]` remapping per ISO 32000-1 §8.9.5.2.
    pub fn decode_indexed_value(
        sample: u32,
        bits_per_component: u8,
        decode: Option<(f64, f64)>,
    ) -> f64 {
        let max_sample = if bits_per_component == 0 {
            1.0
        } else if bits_per_component >= 32 {
            f64::from(u32::MAX)
        } else {
            f64::from((1u32 << bits_per_component) - 1)
        };
        match decode {
            Some((d_min, d_max)) => {
                if max_sample == 0.0 {
                    d_min
                } else {
                    d_min + (f64::from(sample) / max_sample) * (d_max - d_min)
                }
            }
            None => f64::from(sample),
        }
    }

    /// Evaluates a raw image sample against an `Indexed` color space with optional `/Decode` remapping.
    pub fn eval_indexed_sample(
        &self,
        sample: u32,
        bits_per_component: u8,
        decode: Option<(f64, f64)>,
        budget: &Budget,
    ) -> NovaResult<[f64; 3]> {
        let decoded = Self::decode_indexed_value(sample, bits_per_component, decode);
        self.to_rgb(&[decoded], budget)
    }

    fn eval_index_with_depth(
        &self,
        index: u8,
        budget: &Budget,
        depth: usize,
    ) -> NovaResult<[f64; 3]> {
        if depth >= budget.max_recursion_depth {
            return Err(NovaError::LimitExceeded(
                "color space recursion depth exceeded".into(),
            ));
        }
        let Self::Indexed {
            base,
            hival,
            lookup,
        } = self
        else {
            return Err(NovaError::Color(
                "eval_index called on non-Indexed color space".into(),
            ));
        };

        if matches!(**base, Self::Indexed { .. } | Self::Pattern { .. }) {
            return Err(NovaError::Color(
                "Indexed base color space cannot be Indexed or Pattern".into(),
            ));
        }

        let idx = usize::from(index.min(*hival));
        let m = base.num_components();
        if m == 0 {
            return Err(NovaError::Color(
                "Indexed base color space has 0 components".into(),
            ));
        }
        let start = idx
            .checked_mul(m)
            .ok_or_else(|| NovaError::Color("Indexed lookup offset overflow".into()))?;
        let end = start
            .checked_add(m)
            .ok_or_else(|| NovaError::Color("Indexed lookup offset overflow".into()))?;
        if end > lookup.len() {
            return Err(NovaError::Color(format!(
                "Indexed lookup table truncated: need bytes [{start}..{end}], table len {}",
                lookup.len()
            )));
        }

        let ranges = base.component_ranges();
        let mut base_comps = Vec::with_capacity(m);
        for (byte, &(lo, hi)) in lookup[start..end].iter().zip(&ranges) {
            let t = f64::from(*byte) / 255.0;
            base_comps.push(lo + t * (hi - lo));
        }

        base.to_rgb_with_depth(&base_comps, budget, depth + 1)
    }

    fn to_rgb_with_depth(
        &self,
        components: &[f64],
        budget: &Budget,
        depth: usize,
    ) -> NovaResult<[f64; 3]> {
        if depth >= budget.max_recursion_depth {
            return Err(NovaError::LimitExceeded(
                "color space recursion depth exceeded".into(),
            ));
        }

        let expected = self.num_components();
        if components.len() != expected {
            return Err(NovaError::Color(format!(
                "color space expects {expected} component(s), got {}",
                components.len()
            )));
        }
        if components.iter().any(|c| c.is_nan()) {
            return Err(NovaError::Color("NaN color component".into()));
        }

        match self {
            Self::DeviceGray => {
                let g = clamp01(components[0]);
                Ok([g, g, g])
            }
            Self::DeviceRGB => Ok([
                clamp01(components[0]),
                clamp01(components[1]),
                clamp01(components[2]),
            ]),
            Self::DeviceCMYK => Ok(cmyk_to_srgb(
                components[0],
                components[1],
                components[2],
                components[3],
            )),
            Self::Indexed { hival, .. } => {
                let rounded = components[0].round();
                let clamped = rounded.clamp(0.0, f64::from(*hival)) as u8;
                self.eval_index_with_depth(clamped, budget, depth)
            }
            Self::Separation {
                name,
                alternate,
                tint_transform,
            } => {
                if name.as_slice() == b"None" {
                    return Ok([1.0, 1.0, 1.0]);
                }
                let t = clamp01(components[0]);
                if name.as_slice() == b"All" {
                    // Registration ink applies the same tint to every process plate of a
                    // 4-channel subtractive (CMYK or CMYK ICC) alternate space (§8.6.6.4).
                    if alternate.num_components() == 4 {
                        return alternate.to_rgb_with_depth(&[t, t, t, t], budget, depth + 1);
                    }
                    let v = 1.0 - t;
                    return Ok([v, v, v]);
                }
                let n_alt = alternate.num_components();
                let mut alt_comps = vec![0.0; n_alt];
                tint_transform.eval(&[t], &mut alt_comps, budget)?;
                alternate.to_rgb_with_depth(&alt_comps, budget, depth + 1)
            }
            Self::DeviceN {
                names,
                alternate,
                tint_transform,
            } => {
                if !names.is_empty() && names.iter().all(|n| n.as_slice() == b"None") {
                    return Ok([1.0, 1.0, 1.0]);
                }
                let clamped: Vec<f64> = components.iter().map(|&c| clamp01(c)).collect();
                let n_alt = alternate.num_components();
                let mut alt_comps = vec![0.0; n_alt];
                tint_transform.eval(&clamped, &mut alt_comps, budget)?;
                alternate.to_rgb_with_depth(&alt_comps, budget, depth + 1)
            }
            Self::Lab {
                white_point,
                black_point: _,
                range,
            } => {
                let l_star = components[0].clamp(0.0, 100.0);
                let a_lo = range[0].min(range[1]);
                let a_hi = range[0].max(range[1]);
                let b_lo = range[2].min(range[3]);
                let b_hi = range[2].max(range[3]);
                let a_star = components[1].clamp(a_lo, a_hi);
                let b_star = components[2].clamp(b_lo, b_hi);

                let xyz = lab_to_xyz([l_star, a_star, b_star], *white_point);
                Ok(xyz_to_srgb(xyz, *white_point))
            }
            Self::CalGray {
                white_point,
                black_point: _,
                gamma,
            } => {
                if !gamma.is_finite() || *gamma <= 0.0 {
                    return Err(NovaError::Color(format!("CalGray: invalid gamma {gamma}")));
                }
                let a = clamp01(components[0]);
                let ag = a.powf(*gamma);
                let xyz = [
                    white_point[0] * ag,
                    white_point[1] * ag,
                    white_point[2] * ag,
                ];
                Ok(xyz_to_srgb(xyz, *white_point))
            }
            Self::CalRGB {
                white_point,
                black_point: _,
                gamma,
                matrix,
            } => {
                for &g in gamma {
                    if !g.is_finite() || g <= 0.0 {
                        return Err(NovaError::Color(format!("CalRGB: invalid gamma {g}")));
                    }
                }
                let a = clamp01(components[0]).powf(gamma[0]);
                let b = clamp01(components[1]).powf(gamma[1]);
                let c = clamp01(components[2]).powf(gamma[2]);

                // ISO 32000-1 §8.6.5.3:
                // Matrix = [X_A Y_A Z_A X_B Y_B Z_B X_C Y_C Z_C]
                let xyz = [
                    matrix[0] * a + matrix[3] * b + matrix[6] * c,
                    matrix[1] * a + matrix[4] * b + matrix[7] * c,
                    matrix[2] * a + matrix[5] * b + matrix[8] * c,
                ];
                Ok(xyz_to_srgb(xyz, *white_point))
            }
            Self::IccBased { alternate, .. } => {
                alternate.to_rgb_with_depth(components, budget, depth + 1)
            }
            Self::Pattern { underlying } => match underlying {
                Some(cs) => cs.to_rgb_with_depth(components, budget, depth + 1),
                None => Err(NovaError::Color(
                    "colored Pattern color space cannot be converted directly to RGB".into(),
                )),
            },
        }
    }

    /// Converts color components in this space to `DeviceCMYK` `[c, m, y, k]` in `[0.0, 1.0]`
    /// for subtractive transparency group compositing (ISO 32000-1 §10.3 & §11.4.3).
    pub fn to_cmyk(&self, components: &[f64], budget: &Budget) -> NovaResult<[f64; 4]> {
        self.to_cmyk_with_depth(components, budget, 0)
    }

    fn to_cmyk_with_depth(
        &self,
        components: &[f64],
        budget: &Budget,
        depth: usize,
    ) -> NovaResult<[f64; 4]> {
        if depth >= budget.max_recursion_depth {
            return Err(NovaError::LimitExceeded(
                "color space recursion depth exceeded".into(),
            ));
        }
        let expected = self.num_components();
        if components.len() != expected {
            return Err(NovaError::Color(format!(
                "color space expects {expected} component(s), got {}",
                components.len()
            )));
        }
        if components.iter().any(|c| c.is_nan()) {
            return Err(NovaError::Color("NaN color component".into()));
        }
        match self {
            Self::DeviceCMYK => Ok([
                clamp01(components[0]),
                clamp01(components[1]),
                clamp01(components[2]),
                clamp01(components[3]),
            ]),
            Self::DeviceGray => Ok([0.0, 0.0, 0.0, 1.0 - clamp01(components[0])]),
            Self::IccBased { alternate, .. } => {
                alternate.to_cmyk_with_depth(components, budget, depth + 1)
            }
            Self::Separation {
                name,
                alternate,
                tint_transform,
            } => {
                if name.as_slice() == b"None" {
                    return Ok([0.0; 4]);
                }
                let t = clamp01(components[0]);
                if name.as_slice() == b"All" {
                    return Ok([t, t, t, t]);
                }
                let n_alt = alternate.num_components();
                let mut alt_comps = vec![0.0; n_alt];
                tint_transform.eval(&[t], &mut alt_comps, budget)?;
                alternate.to_cmyk_with_depth(&alt_comps, budget, depth + 1)
            }
            Self::DeviceN {
                names,
                alternate,
                tint_transform,
            } => {
                if !names.is_empty() && names.iter().all(|n| n.as_slice() == b"None") {
                    return Ok([0.0; 4]);
                }
                let clamped: Vec<f64> = components.iter().map(|&c| clamp01(c)).collect();
                let n_alt = alternate.num_components();
                let mut alt_comps = vec![0.0; n_alt];
                tint_transform.eval(&clamped, &mut alt_comps, budget)?;
                alternate.to_cmyk_with_depth(&alt_comps, budget, depth + 1)
            }
            Self::Indexed {
                base,
                hival,
                lookup,
            } => {
                let idx = components[0].round().clamp(0.0, f64::from(*hival)) as usize;
                let m = base.num_components();
                let start = idx * m;
                let end = start + m;
                if end > lookup.len() {
                    return Err(NovaError::Color(format!(
                        "Indexed lookup table truncated: need bytes [{start}..{end}], table len {}",
                        lookup.len()
                    )));
                }
                let ranges = base.component_ranges();
                let mut base_comps = Vec::with_capacity(m);
                for (byte, &(lo, hi)) in lookup[start..end].iter().zip(&ranges) {
                    base_comps.push(lo + (f64::from(*byte) / 255.0) * (hi - lo));
                }
                base.to_cmyk_with_depth(&base_comps, budget, depth + 1)
            }
            Self::Pattern { underlying } => match underlying {
                Some(cs) => cs.to_cmyk_with_depth(components, budget, depth + 1),
                None => Err(NovaError::Color(
                    "colored Pattern color space cannot be converted directly to CMYK".into(),
                )),
            },
            _ => {
                let rgb = self.to_rgb_with_depth(components, budget, depth)?;
                Ok(srgb_to_cmyk(rgb[0], rgb[1], rgb[2]))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bradford_inverse_is_exact() {
        for basis in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let roundtrip = mul_mat3_vec3(&BRADFORD, mul_mat3_vec3(&BRADFORD_INV, basis));
            for (got, expected) in roundtrip.iter().zip(basis) {
                assert!((got - expected).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn linear_to_srgb_lut_matches_exact_across_breakpoint() {
        let exact = |c: f64| {
            let c = c.clamp(0.0, 1.0);
            if c <= 0.0031308 {
                12.92 * c
            } else {
                1.055 * c.powf(1.0 / 2.4) - 0.055
            }
        };
        let mut max_err = 0.0f64;
        for &c in &[
            0.0,
            0.003130799999,
            0.0031308,
            0.003130800001,
            0.0031309,
            0.0032,
            0.01,
            0.1,
            0.5,
            1.0,
        ] {
            max_err = max_err.max((linear_to_srgb(c) - exact(c)).abs());
        }
        for i in 0..=10_000 {
            let c = i as f64 / 10_000.0;
            max_err = max_err.max((linear_to_srgb(c) - exact(c)).abs());
        }
        assert!(max_err < 1.5e-7, "max_err = {max_err:e}");
    }
}
