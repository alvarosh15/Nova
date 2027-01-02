//! ISO 32000-1 §11.3 & §11.4 Basic Compositing, Standard Blend Modes,
//! and Transparency Group Compositing (Isolated, Non-Isolated, Knockout).

/// All 16 standard PDF blend modes (ISO 32000-1 §11.3.5, Tables 136 & 137).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl BlendMode {
    /// Parses a PDF `/BM` name into a `BlendMode`, treating `Compatible` as `Normal`
    /// per ISO 32000-1 §11.3.5.
    pub fn from_name(name: &[u8]) -> Option<Self> {
        match name {
            b"Normal" | b"Compatible" => Some(Self::Normal),
            b"Multiply" => Some(Self::Multiply),
            b"Screen" => Some(Self::Screen),
            b"Overlay" => Some(Self::Overlay),
            b"Darken" => Some(Self::Darken),
            b"Lighten" => Some(Self::Lighten),
            b"ColorDodge" => Some(Self::ColorDodge),
            b"ColorBurn" => Some(Self::ColorBurn),
            b"HardLight" => Some(Self::HardLight),
            b"SoftLight" => Some(Self::SoftLight),
            b"Difference" => Some(Self::Difference),
            b"Exclusion" => Some(Self::Exclusion),
            b"Hue" => Some(Self::Hue),
            b"Saturation" => Some(Self::Saturation),
            b"Color" => Some(Self::Color),
            b"Luminosity" => Some(Self::Luminosity),
            _ => None,
        }
    }

    /// Returns `true` for the 12 separable blend modes (Table 136),
    /// and `false` for the 4 non-separable modes (Table 137).
    pub const fn is_separable(self) -> bool {
        !matches!(
            self,
            Self::Hue | Self::Saturation | Self::Color | Self::Luminosity
        )
    }
}

#[inline]
fn clamp01(v: f64) -> f64 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

/// Evaluates a separable blend function `B(cb, cs)` per ISO 32000-1 Table 136.
/// Non-separable modes fall back to `cs` here; use [`blend_rgb`] for full RGB blending.
#[inline]
pub fn blend_channel(cb: f64, cs: f64, mode: BlendMode) -> f64 {
    let cb = clamp01(cb);
    let cs = clamp01(cs);
    match mode {
        BlendMode::Normal => cs,
        BlendMode::Multiply => cb * cs,
        BlendMode::Screen => cb + cs - cb * cs,
        BlendMode::Overlay => hard_light(cs, cb),
        BlendMode::Darken => cb.min(cs),
        BlendMode::Lighten => cb.max(cs),
        BlendMode::ColorDodge => {
            if cb == 0.0 {
                0.0
            } else if cs == 1.0 {
                1.0
            } else {
                (cb / (1.0 - cs)).min(1.0)
            }
        }
        BlendMode::ColorBurn => {
            if cb == 1.0 {
                1.0
            } else if cs == 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - cb) / cs).min(1.0)
            }
        }
        BlendMode::HardLight => hard_light(cb, cs),
        BlendMode::SoftLight => {
            if cs <= 0.5 {
                cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
            } else {
                let d = if cb <= 0.25 {
                    ((16.0 * cb - 12.0) * cb + 4.0) * cb
                } else {
                    cb.sqrt()
                };
                cb + (2.0 * cs - 1.0) * (d - cb)
            }
        }
        BlendMode::Difference => (cb - cs).abs(),
        BlendMode::Exclusion => cb + cs - 2.0 * cb * cs,
        BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity => cs,
    }
}

#[inline]
fn hard_light(cb: f64, cs: f64) -> f64 {
    if cs <= 0.5 {
        2.0 * cb * cs
    } else {
        1.0 - 2.0 * (1.0 - cb) * (1.0 - cs)
    }
}

// ============================================================================
// Non-Separable Blend Mode Helpers (ISO 32000-1 §11.3.5, Table 137)
// ============================================================================

/// ISO 32000-1 §11.3.5 `Lum(C) = 0.3 * R + 0.59 * G + 0.11 * B`.
#[inline]
pub fn lum(c: [f64; 3]) -> f64 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

/// ISO 32000-1 §11.3.5 `ClipColor(C)`.
pub fn clip_color(mut c: [f64; 3]) -> [f64; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);

    if n < 0.0 {
        let denom = l - n;
        if denom > 0.0 {
            for ch in &mut c {
                *ch = l + ((*ch - l) * l) / denom;
            }
        }
    }
    if x > 1.0 {
        let denom = x - l;
        if denom > 0.0 {
            for ch in &mut c {
                *ch = l + ((*ch - l) * (1.0 - l)) / denom;
            }
        }
    }

    [clamp01(c[0]), clamp01(c[1]), clamp01(c[2])]
}

/// ISO 32000-1 §11.3.5 `SetLum(C, l)`.
#[inline]
pub fn set_lum(c: [f64; 3], l: f64) -> [f64; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

/// ISO 32000-1 §11.3.5 `Sat(C) = max(R, G, B) - min(R, G, B)`.
#[inline]
pub fn sat(c: [f64; 3]) -> f64 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

/// ISO 32000-1 §11.3.5 `SetSat(C, s)`.
pub fn set_sat(c: [f64; 3], s: f64) -> [f64; 3] {
    let mut idx = [0usize, 1, 2];
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    if c[idx[1]] > c[idx[2]] {
        idx.swap(1, 2);
    }
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }

    let i_min = idx[0];
    let i_mid = idx[1];
    let i_max = idx[2];

    let mut out = [0.0; 3];
    let diff = c[i_max] - c[i_min];
    if diff > 0.0 {
        out[i_mid] = ((c[i_mid] - c[i_min]) * s) / diff;
        out[i_max] = s;
    } else {
        out[i_mid] = 0.0;
        out[i_max] = 0.0;
    }
    out[i_min] = 0.0;
    out
}

/// Evaluates `B(cb, cs)` for any of the 16 standard PDF blend modes.
pub fn blend_rgb(cb: [f64; 3], cs: [f64; 3], mode: BlendMode) -> [f64; 3] {
    let cb = [clamp01(cb[0]), clamp01(cb[1]), clamp01(cb[2])];
    let cs = [clamp01(cs[0]), clamp01(cs[1]), clamp01(cs[2])];
    match mode {
        BlendMode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        BlendMode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        BlendMode::Color => set_lum(cs, lum(cb)),
        BlendMode::Luminosity => set_lum(cb, lum(cs)),
        _ => [
            blend_channel(cb[0], cs[0], mode),
            blend_channel(cb[1], cs[1], mode),
            blend_channel(cb[2], cs[2], mode),
        ],
    }
}

// ============================================================================
// Source-Over & Transparency Group Compositing (ISO 32000-1 §11.3.3 & §11.4)
// ============================================================================

/// Basic PDF source-over compositing (ISO 32000-1 §11.3.3).
///
/// Inputs and outputs are non-premultiplied RGB in `[0.0, 1.0]^3` and alpha in `[0.0, 1.0]`.
pub fn composite_src_over(
    backdrop_rgb: [f64; 3],
    backdrop_alpha: f64,
    src_rgb: [f64; 3],
    src_alpha: f64,
    mode: BlendMode,
) -> ([f64; 3], f64) {
    let ab = clamp01(backdrop_alpha);
    let as_ = clamp01(src_alpha);
    let cb = [
        clamp01(backdrop_rgb[0]),
        clamp01(backdrop_rgb[1]),
        clamp01(backdrop_rgb[2]),
    ];
    let cs = [
        clamp01(src_rgb[0]),
        clamp01(src_rgb[1]),
        clamp01(src_rgb[2]),
    ];

    let ar = ab + as_ - ab * as_;
    if ar <= 0.0 {
        return ([0.0, 0.0, 0.0], 0.0);
    }

    let blended = blend_rgb(cb, cs, mode);
    let inv_as = 1.0 - as_;
    let inv_ab = 1.0 - ab;
    let inv_ar = 1.0 / ar;

    let cr = [
        clamp01((inv_as * ab * cb[0] + inv_ab * as_ * cs[0] + ab * as_ * blended[0]) * inv_ar),
        clamp01((inv_as * ab * cb[1] + inv_ab * as_ * cs[1] + ab * as_ * blended[1]) * inv_ar),
        clamp01((inv_as * ab * cb[2] + inv_ab * as_ * cs[2] + ab * as_ * blended[2]) * inv_ar),
    ];

    (cr, clamp01(ar))
}

/// Removes the initial backdrop contribution from a non-isolated transparency group's
/// accumulated color per ISO 32000-1 §11.4.3:
///
/// `C_g = C_n + (C_n - C_0) * (alpha_0 * (1 - alpha_g) / alpha_g)`.
pub fn remove_group_backdrop(
    accumulated_rgb: [f64; 3],
    group_alpha: f64,
    initial_backdrop_rgb: [f64; 3],
    initial_backdrop_alpha: f64,
) -> [f64; 3] {
    let ag = clamp01(group_alpha);
    let a0 = clamp01(initial_backdrop_alpha);
    if ag <= 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    let factor = a0 * (1.0 - ag) / ag;
    [
        clamp01(accumulated_rgb[0] + (accumulated_rgb[0] - initial_backdrop_rgb[0]) * factor),
        clamp01(accumulated_rgb[1] + (accumulated_rgb[1] - initial_backdrop_rgb[1]) * factor),
        clamp01(accumulated_rgb[2] + (accumulated_rgb[2] - initial_backdrop_rgb[2]) * factor),
    ]
}

/// Composites a completed **isolated** transparency group `(group_rgb, group_alpha)` onto the
/// outer backdrop `(outer_rgb, outer_alpha)` with group opacity/mask `group_opacity` and
/// blend mode `group_mode` (ISO 32000-1 §11.4.5).
pub fn composite_isolated_group(
    outer_rgb: [f64; 3],
    outer_alpha: f64,
    group_rgb: [f64; 3],
    group_alpha: f64,
    group_opacity: f64,
    group_mode: BlendMode,
) -> ([f64; 3], f64) {
    let eff_alpha = clamp01(group_alpha) * clamp01(group_opacity);
    composite_src_over(outer_rgb, outer_alpha, group_rgb, eff_alpha, group_mode)
}

/// Composites a completed **non-isolated** transparency group onto its initial backdrop
/// `(initial_backdrop_rgb, initial_backdrop_alpha)` per ISO 32000-1 §11.4.3–§11.4.4.
///
/// `accumulated_rgb` is the final pixel color inside the group (initialized from `initial_backdrop_rgb`),
/// and `group_alpha` is the union of alphas of elements painted inside the group (initialized to `0.0`).
pub fn composite_non_isolated_group(
    initial_backdrop_rgb: [f64; 3],
    initial_backdrop_alpha: f64,
    accumulated_rgb: [f64; 3],
    group_alpha: f64,
    group_opacity: f64,
    group_mode: BlendMode,
) -> ([f64; 3], f64) {
    let ag = clamp01(group_alpha);
    let qg = clamp01(group_opacity);
    if ag <= 0.0 || qg <= 0.0 {
        return (
            [
                clamp01(initial_backdrop_rgb[0]),
                clamp01(initial_backdrop_rgb[1]),
                clamp01(initial_backdrop_rgb[2]),
            ],
            clamp01(initial_backdrop_alpha),
        );
    }
    let cg = remove_group_backdrop(
        accumulated_rgb,
        ag,
        initial_backdrop_rgb,
        initial_backdrop_alpha,
    );
    composite_src_over(
        initial_backdrop_rgb,
        initial_backdrop_alpha,
        cg,
        ag * qg,
        group_mode,
    )
}

/// Accumulated pixel state inside a PDF knockout transparency group (ISO 32000-1 §11.4.6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnockoutState {
    /// Current accumulated non-premultiplied RGB color.
    pub rgb: [f64; 3],
    /// Combined alpha `union(alpha_0, group_alpha)`.
    pub total_alpha: f64,
    /// Group-only accumulated alpha (initialized to `0.0`).
    pub group_alpha: f64,
}

impl KnockoutState {
    /// Initializes knockout group pixel state for an isolated group (`alpha_0 = 0`).
    pub const fn new_isolated() -> Self {
        Self {
            rgb: [0.0, 0.0, 0.0],
            total_alpha: 0.0,
            group_alpha: 0.0,
        }
    }

    /// Initializes knockout group pixel state for a non-isolated group over `(rgb, alpha)`.
    pub fn new_non_isolated(backdrop_rgb: [f64; 3], backdrop_alpha: f64) -> Self {
        Self {
            rgb: [
                clamp01(backdrop_rgb[0]),
                clamp01(backdrop_rgb[1]),
                clamp01(backdrop_rgb[2]),
            ],
            total_alpha: clamp01(backdrop_alpha),
            group_alpha: 0.0,
        }
    }
}

/// Composites one element inside a **knockout** transparency group (isolated or non-isolated)
/// per ISO 32000-1 §11.4.6.
///
/// The incoming element blends against `initial_backdrop` (NOT previous elements in the group)
/// with opacity `src_opacity`, and replaces previous group elements proportionally to its
/// shape/coverage `src_shape`.
pub fn composite_knockout_step(
    initial_backdrop: ([f64; 3], f64),
    prev: KnockoutState,
    src_rgb: [f64; 3],
    src_shape: f64,
    src_opacity: f64,
    mode: BlendMode,
) -> KnockoutState {
    let f_i = clamp01(src_shape);
    let q_i = clamp01(src_opacity);
    let (c_elem, a_elem) =
        composite_src_over(initial_backdrop.0, initial_backdrop.1, src_rgb, q_i, mode);

    let one_minus_f = 1.0 - f_i;
    let prev_a = clamp01(prev.total_alpha);
    let prev_ag = clamp01(prev.group_alpha);

    let new_group_alpha = clamp01(one_minus_f * prev_ag + f_i * q_i);
    let new_total_alpha = clamp01(one_minus_f * prev_a + f_i * a_elem);

    if new_total_alpha <= 0.0 {
        return KnockoutState {
            rgb: [0.0, 0.0, 0.0],
            total_alpha: 0.0,
            group_alpha: new_group_alpha,
        };
    }

    let inv_a = 1.0 / new_total_alpha;
    let w_prev = one_minus_f * prev_a;
    let w_elem = f_i * a_elem;
    let new_rgb = [
        clamp01((w_prev * prev.rgb[0] + w_elem * c_elem[0]) * inv_a),
        clamp01((w_prev * prev.rgb[1] + w_elem * c_elem[1]) * inv_a),
        clamp01((w_prev * prev.rgb[2] + w_elem * c_elem[2]) * inv_a),
    ];

    KnockoutState {
        rgb: new_rgb,
        total_alpha: new_total_alpha,
        group_alpha: new_group_alpha,
    }
}

// ============================================================================
// Subtractive CMYK Blending & Compositing (ISO 32000-1 §11.3.5.1 & §11.4.3)
// ============================================================================

/// Evaluates `B(cb, cs)` in a subtractive CMYK color space per ISO 32000-1 §11.3.5.1.
///
/// For separable blend modes, the additive blend function is applied to component complements
/// `(1 - c)` and the result is complemented back. For non-separable modes, CMYK is converted
/// to complement RGB, blended, and converted back to CMYK.
pub fn blend_cmyk(cb: [f64; 4], cs: [f64; 4], mode: BlendMode) -> [f64; 4] {
    let cb = cb.map(clamp01);
    let cs = cs.map(clamp01);
    if mode.is_separable() {
        return [
            1.0 - blend_channel(1.0 - cb[0], 1.0 - cs[0], mode),
            1.0 - blend_channel(1.0 - cb[1], 1.0 - cs[1], mode),
            1.0 - blend_channel(1.0 - cb[2], 1.0 - cs[2], mode),
            1.0 - blend_channel(1.0 - cb[3], 1.0 - cs[3], mode),
        ];
    }
    // ISO 32000-1 §11.3.5.3 Table 137: non-separable modes on subtractive CMYK
    // operate on the CMY complements independently and preserve backdrop K for
    // Hue, Saturation, and Color, or source K for Luminosity.
    let cb_cmy = [1.0 - cb[0], 1.0 - cb[1], 1.0 - cb[2]];
    let cs_cmy = [1.0 - cs[0], 1.0 - cs[1], 1.0 - cs[2]];
    let blended = blend_rgb(cb_cmy, cs_cmy, mode);
    let k = match mode {
        BlendMode::Luminosity => cs[3],
        _ => cb[3],
    };
    [
        clamp01(1.0 - blended[0]),
        clamp01(1.0 - blended[1]),
        clamp01(1.0 - blended[2]),
        clamp01(k),
    ]
}

/// Basic PDF source-over compositing in subtractive CMYK (ISO 32000-1 §11.3.3 & §11.3.5.1).
pub fn composite_src_over_cmyk(
    backdrop_cmyk: [f64; 4],
    backdrop_alpha: f64,
    src_cmyk: [f64; 4],
    src_alpha: f64,
    mode: BlendMode,
) -> ([f64; 4], f64) {
    let ab = clamp01(backdrop_alpha);
    let as_ = clamp01(src_alpha);
    let cb = backdrop_cmyk.map(clamp01);
    let cs = src_cmyk.map(clamp01);

    let ar = ab + as_ - ab * as_;
    if ar <= 0.0 {
        return ([0.0; 4], 0.0);
    }

    let blended = blend_cmyk(cb, cs, mode);
    let inv_as = 1.0 - as_;
    let inv_ab = 1.0 - ab;
    let inv_ar = 1.0 / ar;

    let cr = [
        clamp01((inv_as * ab * cb[0] + inv_ab * as_ * cs[0] + ab * as_ * blended[0]) * inv_ar),
        clamp01((inv_as * ab * cb[1] + inv_ab * as_ * cs[1] + ab * as_ * blended[1]) * inv_ar),
        clamp01((inv_as * ab * cb[2] + inv_ab * as_ * cs[2] + ab * as_ * blended[2]) * inv_ar),
        clamp01((inv_as * ab * cb[3] + inv_ab * as_ * cs[3] + ab * as_ * blended[3]) * inv_ar),
    ];

    (cr, clamp01(ar))
}

/// Removes initial backdrop contribution from a non-isolated CMYK group (§11.4.3).
pub fn remove_group_backdrop_cmyk(
    accumulated_cmyk: [f64; 4],
    group_alpha: f64,
    initial_backdrop_cmyk: [f64; 4],
    initial_backdrop_alpha: f64,
) -> [f64; 4] {
    let ag = clamp01(group_alpha);
    let a0 = clamp01(initial_backdrop_alpha);
    if ag <= 1e-12 {
        return [0.0; 4];
    }
    let factor = a0 * (1.0 - ag) / ag;
    [
        clamp01(accumulated_cmyk[0] + (accumulated_cmyk[0] - initial_backdrop_cmyk[0]) * factor),
        clamp01(accumulated_cmyk[1] + (accumulated_cmyk[1] - initial_backdrop_cmyk[1]) * factor),
        clamp01(accumulated_cmyk[2] + (accumulated_cmyk[2] - initial_backdrop_cmyk[2]) * factor),
        clamp01(accumulated_cmyk[3] + (accumulated_cmyk[3] - initial_backdrop_cmyk[3]) * factor),
    ]
}

/// Accumulated pixel state inside a CMYK knockout transparency group (§11.4.6).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CmykKnockoutState {
    pub cmyk: [f64; 4],
    pub total_alpha: f64,
    pub group_alpha: f64,
}

/// Composites one element inside a CMYK knockout transparency group (§11.4.6).
pub fn composite_knockout_step_cmyk(
    initial_backdrop: ([f64; 4], f64),
    prev: CmykKnockoutState,
    src_cmyk: [f64; 4],
    src_shape: f64,
    src_opacity: f64,
    mode: BlendMode,
) -> CmykKnockoutState {
    let f_i = clamp01(src_shape);
    let q_i = clamp01(src_opacity);
    let (c_elem, a_elem) =
        composite_src_over_cmyk(initial_backdrop.0, initial_backdrop.1, src_cmyk, q_i, mode);

    let one_minus_f = 1.0 - f_i;
    let prev_a = clamp01(prev.total_alpha);
    let prev_ag = clamp01(prev.group_alpha);

    let new_group_alpha = clamp01(one_minus_f * prev_ag + f_i * q_i);
    let new_total_alpha = clamp01(one_minus_f * prev_a + f_i * a_elem);

    if new_total_alpha <= 0.0 {
        return CmykKnockoutState {
            cmyk: [0.0; 4],
            total_alpha: 0.0,
            group_alpha: new_group_alpha,
        };
    }

    let inv_a = 1.0 / new_total_alpha;
    let w_prev = one_minus_f * prev_a;
    let w_elem = f_i * a_elem;
    let new_cmyk = [
        clamp01((w_prev * prev.cmyk[0] + w_elem * c_elem[0]) * inv_a),
        clamp01((w_prev * prev.cmyk[1] + w_elem * c_elem[1]) * inv_a),
        clamp01((w_prev * prev.cmyk[2] + w_elem * c_elem[2]) * inv_a),
        clamp01((w_prev * prev.cmyk[3] + w_elem * c_elem[3]) * inv_a),
    ];

    CmykKnockoutState {
        cmyk: new_cmyk,
        total_alpha: new_total_alpha,
        group_alpha: new_group_alpha,
    }
}
