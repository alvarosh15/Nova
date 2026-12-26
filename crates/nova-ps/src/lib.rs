//! PDF Functions (ISO 32000-1 §7.10):
//! - Type 0: Sampled functions (§7.10.2)
//! - Type 2: Exponential interpolation functions (§7.10.3)
//! - Type 3: Stitching functions (§7.10.4)
//! - Type 4: PostScript calculator functions (§7.10.5, Table 42)

#![forbid(unsafe_code)]

pub mod compiler;
pub(crate) mod fast_int;
pub(crate) mod flat_repeat;
pub mod ps;
pub mod sampled;

use std::sync::Arc;

pub use compiler::CompileStats;
pub use nova_core::{Budget, NovaError, NovaResult};
pub use ps::{DEFAULT_MAX_PARSE_DEPTH, PostScriptFunction, PsInstr, PsOp, PsProgram, PsValue};
pub use sampled::SampledFunction;

/// Linear interpolation per ISO 32000-1 §7.10.2:
/// maps `x` in `[x_min, x_max]` linearly to `[y_min, y_max]`.
#[inline]
pub fn interpolate(x: f64, x_min: f64, x_max: f64, y_min: f64, y_max: f64) -> f64 {
    let denom = x_max - x_min;
    if denom == 0.0 {
        y_min
    } else {
        y_min + (x - x_min) * (y_max - y_min) / denom
    }
}

pub(crate) fn validate_pairs(pairs: &[(f64, f64)], label: &str) -> NovaResult<()> {
    for &(lo, hi) in pairs {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(NovaError::Function(format!(
                "invalid {label} interval ({lo}, {hi})"
            )));
        }
    }
    Ok(())
}

/// A PDF Type 2 (Exponential Interpolation) function per ISO 32000-1 §7.10.3.
#[derive(Debug, Clone, PartialEq)]
pub struct ExponentialFunction {
    pub domain: (f64, f64),
    pub range: Option<Vec<(f64, f64)>>,
    pub c0: Vec<f64>,
    pub c1: Vec<f64>,
    pub n: f64,
}

impl ExponentialFunction {
    /// Constructs and validates a Type 2 exponential interpolation function.
    pub fn new(
        domain: (f64, f64),
        range: Option<Vec<(f64, f64)>>,
        c0: Vec<f64>,
        c1: Vec<f64>,
        n: f64,
    ) -> NovaResult<Self> {
        validate_pairs(&[domain], "Domain")?;
        if c0.is_empty() {
            return Err(NovaError::Function(
                "Type 2 function: C0 must not be empty".into(),
            ));
        }
        if c0.len() != c1.len() {
            return Err(NovaError::Function(format!(
                "Type 2 function: C0 length {} != C1 length {}",
                c0.len(),
                c1.len()
            )));
        }
        if !n.is_finite() {
            return Err(NovaError::Function(
                "Type 2 function: exponent N must be finite".into(),
            ));
        }
        for (&a, &b) in c0.iter().zip(&c1) {
            if !a.is_finite() || !b.is_finite() {
                return Err(NovaError::Function(
                    "Type 2 function: C0/C1 values must be finite".into(),
                ));
            }
        }
        if let Some(ref r) = range {
            if r.len() != c0.len() {
                return Err(NovaError::Function(format!(
                    "Type 2 function: Range length {} != C0 length {}",
                    r.len(),
                    c0.len()
                )));
            }
            validate_pairs(r, "Range")?;
        }
        Ok(Self {
            domain,
            range,
            c0,
            c1,
            n,
        })
    }

    pub fn num_outputs(&self) -> usize {
        self.c0.len()
    }

    pub fn eval(&self, inputs: &[f64], outputs: &mut [f64]) -> NovaResult<()> {
        if inputs.len() != 1 {
            return Err(NovaError::Function(format!(
                "Type 2 function: expected 1 input, got {}",
                inputs.len()
            )));
        }
        let n_out = self.c0.len();
        if outputs.len() != n_out {
            return Err(NovaError::Function(format!(
                "Type 2 function: expected {n_out} outputs, got {}",
                outputs.len()
            )));
        }
        let raw_x = inputs[0];
        if raw_x.is_nan() {
            return Err(NovaError::Function("Type 2 function: NaN input".into()));
        }
        let x = raw_x.clamp(self.domain.0, self.domain.1);
        let t = ps::safe_pow(x, self.n)?;

        for j in 0..n_out {
            let y = self.c0[j] + t * (self.c1[j] - self.c0[j]);
            if !y.is_finite() {
                return Err(NovaError::Function(
                    "Type 2 function: non-finite output".into(),
                ));
            }
            outputs[j] = match self.range {
                Some(ref r) => y.clamp(r[j].0, r[j].1),
                None => y,
            };
        }
        Ok(())
    }
}

/// A PDF Type 3 (Stitching) function per ISO 32000-1 §7.10.4.
#[derive(Debug, Clone, PartialEq)]
pub struct StitchingFunction {
    pub domain: (f64, f64),
    pub range: Option<Vec<(f64, f64)>>,
    pub functions: Vec<Arc<PdfFunction>>,
    pub bounds: Vec<f64>,
    pub encode: Vec<(f64, f64)>,
    num_outputs: usize,
}

impl StitchingFunction {
    /// Constructs and validates a Type 3 stitching function.
    pub fn new(
        domain: (f64, f64),
        range: Option<Vec<(f64, f64)>>,
        functions: Vec<Arc<PdfFunction>>,
        bounds: Vec<f64>,
        encode: Vec<(f64, f64)>,
    ) -> NovaResult<Self> {
        validate_pairs(&[domain], "Domain")?;
        if functions.is_empty() {
            return Err(NovaError::Function(
                "Type 3 function: Functions array must not be empty".into(),
            ));
        }
        let k = functions.len();
        if bounds.len() != k - 1 {
            return Err(NovaError::Function(format!(
                "Type 3 function: Bounds length {} != k - 1 ({})",
                bounds.len(),
                k - 1
            )));
        }
        if encode.len() != k {
            return Err(NovaError::Function(format!(
                "Type 3 function: Encode length {} != k ({k})",
                encode.len()
            )));
        }

        let mut prev = domain.0;
        for &b in &bounds {
            if !b.is_finite() || b < prev || b > domain.1 {
                return Err(NovaError::Function(format!(
                    "Type 3 function: invalid bound {b} for domain ({}, {})",
                    domain.0, domain.1
                )));
            }
            prev = b;
        }
        for &(e0, e1) in &encode {
            if !e0.is_finite() || !e1.is_finite() {
                return Err(NovaError::Function(
                    "Type 3 function: non-finite Encode value".into(),
                ));
            }
        }

        let num_outputs = functions[0].num_outputs();
        for (idx, f) in functions.iter().enumerate() {
            if f.num_inputs() != 1 {
                return Err(NovaError::Function(format!(
                    "Type 3 function: sub-function {idx} has {} inputs (expected 1)",
                    f.num_inputs()
                )));
            }
            if f.num_outputs() != num_outputs {
                return Err(NovaError::Function(format!(
                    "Type 3 function: sub-function {idx} has {} outputs (expected {num_outputs})",
                    f.num_outputs()
                )));
            }
        }

        if let Some(ref r) = range {
            if r.len() != num_outputs {
                return Err(NovaError::Function(format!(
                    "Type 3 function: Range length {} != outputs {num_outputs}",
                    r.len()
                )));
            }
            validate_pairs(r, "Range")?;
        }

        Ok(Self {
            domain,
            range,
            functions,
            bounds,
            encode,
            num_outputs,
        })
    }

    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    fn eval_with_depth(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
        budget: &Budget,
        depth: usize,
    ) -> NovaResult<()> {
        if depth >= budget.max_recursion_depth {
            return Err(NovaError::LimitExceeded(format!(
                "Type 3 stitching function recursion depth exceeded {}",
                budget.max_recursion_depth
            )));
        }
        if inputs.len() != 1 {
            return Err(NovaError::Function(format!(
                "Type 3 function: expected 1 input, got {}",
                inputs.len()
            )));
        }
        if outputs.len() != self.num_outputs {
            return Err(NovaError::Function(format!(
                "Type 3 function: expected {} outputs, got {}",
                self.num_outputs,
                outputs.len()
            )));
        }

        let raw_x = inputs[0];
        if raw_x.is_nan() {
            return Err(NovaError::Function("Type 3 function: NaN input".into()));
        }
        let x = raw_x.clamp(self.domain.0, self.domain.1);

        // Per ISO 32000-1 §7.10.4, find subdomain i:
        // [d0, bounds[0]), [bounds[0], bounds[1]), ..., [bounds[k-2], d1].
        let mut i = 0;
        while i < self.bounds.len() && x >= self.bounds[i] {
            i += 1;
        }
        let sub_lo = if i == 0 {
            self.domain.0
        } else {
            self.bounds[i - 1]
        };
        let sub_hi = if i == self.bounds.len() {
            self.domain.1
        } else {
            self.bounds[i]
        };

        let (enc0, enc1) = self.encode[i];
        let x_prime = interpolate(x, sub_lo, sub_hi, enc0, enc1);

        self.functions[i].eval_with_depth(&[x_prime], outputs, budget, depth + 1)?;

        if let Some(ref range) = self.range {
            for (out, &(r0, r1)) in outputs.iter_mut().zip(range) {
                *out = out.clamp(r0, r1);
            }
        }
        Ok(())
    }
}

/// Unified PDF Function representation (ISO 32000-1 §7.10).
#[derive(Debug, Clone, PartialEq)]
pub enum PdfFunction {
    /// Type 0: Sampled function (§7.10.2).
    Sampled(SampledFunction),
    /// Type 2: Exponential interpolation function (§7.10.3).
    Exponential(ExponentialFunction),
    /// Type 3: Stitching function (§7.10.4).
    Stitching(StitchingFunction),
    /// Type 4: PostScript calculator function (§7.10.5).
    PostScript(PostScriptFunction),
}

impl PdfFunction {
    /// Number of input values (`m`).
    pub fn num_inputs(&self) -> usize {
        match self {
            Self::Sampled(f) => f.num_inputs(),
            Self::Exponential(_) | Self::Stitching(_) => 1,
            Self::PostScript(f) => f.num_inputs(),
        }
    }

    /// Number of output values (`n`).
    pub fn num_outputs(&self) -> usize {
        match self {
            Self::Sampled(f) => f.num_outputs(),
            Self::Exponential(f) => f.num_outputs(),
            Self::Stitching(f) => f.num_outputs(),
            Self::PostScript(f) => f.num_outputs(),
        }
    }

    /// Evaluates the function at `inputs`, writing results into `outputs`.
    pub fn eval(&self, inputs: &[f64], outputs: &mut [f64], budget: &Budget) -> NovaResult<()> {
        self.eval_with_depth(inputs, outputs, budget, 0)
    }

    pub(crate) fn eval_with_depth(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
        budget: &Budget,
        depth: usize,
    ) -> NovaResult<()> {
        match self {
            Self::Sampled(f) => f.eval(inputs, outputs, budget),
            Self::Exponential(f) => f.eval(inputs, outputs),
            Self::Stitching(f) => f.eval_with_depth(inputs, outputs, budget, depth),
            Self::PostScript(f) => f.eval(inputs, outputs, budget),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, eps: f64) {
        assert!(
            (a - b).abs() <= eps,
            "expected {a} ≈ {b} (diff {}, eps {eps})",
            (a - b).abs()
        );
    }

    // ========================================================================
    // Type 0 (Sampled) Tests
    // ========================================================================

    #[test]
    fn type0_1d_8bit_linear_and_clamping() {
        let f = PdfFunction::Sampled(
            SampledFunction::new(
                vec![(0.0, 1.0)],
                vec![(0.0, 1.0), (-1.0, 1.0)],
                vec![3],
                8,
                1,
                None,
                None,
                vec![0, 0, 128, 255, 255, 128],
            )
            .unwrap(),
        );
        let budget = Budget::default();
        let mut out = [0.0; 2];

        // Exact sample points
        f.eval(&[0.0], &mut out, &budget).unwrap();
        approx(out[0], 0.0, 1e-12);
        approx(out[1], -1.0, 1e-12);

        f.eval(&[0.5], &mut out, &budget).unwrap();
        approx(out[0], 128.0 / 255.0, 1e-12);
        approx(out[1], 1.0, 1e-12);

        // Midpoint between sample 0 and sample 1
        f.eval(&[0.25], &mut out, &budget).unwrap();
        approx(out[0], 64.0 / 255.0, 1e-12);
        approx(out[1], 0.0, 1e-12);

        // Out-of-domain clamping
        f.eval(&[-5.0], &mut out, &budget).unwrap();
        approx(out[0], 0.0, 1e-12);
        f.eval(&[99.0], &mut out, &budget).unwrap();
        approx(out[0], 1.0, 1e-12);
    }

    #[test]
    fn type0_1d_cubic_reproduces_linear_and_endpoints() {
        let f = PdfFunction::Sampled(
            SampledFunction::new(
                vec![(0.0, 3.0)],
                vec![(0.0, 1.0)],
                vec![4],
                8,
                3,
                None,
                None,
                vec![0, 85, 170, 255],
            )
            .unwrap(),
        );
        let budget = Budget::default();
        let mut out = [0.0];
        for step in 0..=12 {
            let x = f64::from(step) * 0.25;
            f.eval(&[x], &mut out, &budget).unwrap();
            approx(out[0], x / 3.0, 1e-12);
        }
    }

    #[test]
    fn type0_custom_encode_decode_and_high_dim_guards() {
        let budget = Budget::default();
        let mut out = [0.0];

        // Custom reversed Encode and shifted Decode
        let f = SampledFunction::new(
            vec![(0.0, 10.0)],
            vec![(0.0, 1.0)],
            vec![2],
            8,
            1,
            Some(vec![(1.0, 0.0)]),
            Some(vec![(1.0, 0.0)]),
            vec![0, 255],
        )
        .unwrap();
        // x=0 -> encode=1 -> sample[1]=255 -> decode(255)=0.0
        f.eval(&[0.0], &mut out, &budget).unwrap();
        approx(out[0], 0.0, 1e-12);
        // x=10 -> encode=0 -> sample[0]=0 -> decode(0)=1.0
        f.eval(&[10.0], &mut out, &budget).unwrap();
        approx(out[0], 1.0, 1e-12);

        // Size = [1] single-sample table
        let f_one = SampledFunction::new(
            vec![(0.0, 1.0)],
            vec![(0.0, 1.0)],
            vec![1],
            8,
            1,
            None,
            None,
            vec![128],
        )
        .unwrap();
        f_one.eval(&[0.5], &mut out, &budget).unwrap();
        approx(out[0], 128.0 / 255.0, 1e-12);

        // 25D table with size=[1; 25] evaluates in O(1) without combinatorial blowup
        let f_hi_inert = SampledFunction::new(
            vec![(0.0, 1.0); 25],
            vec![(0.0, 1.0)],
            vec![1; 25],
            8,
            1,
            None,
            None,
            vec![255],
        )
        .unwrap();
        f_hi_inert.eval(&[0.5; 25], &mut out, &budget).unwrap();
        approx(out[0], 1.0, 1e-12);

        // NaN input rejected cleanly
        assert!(f_one.eval(&[f64::NAN], &mut out, &budget).is_err());
    }

    #[test]
    fn type0_all_bits_per_sample() {
        let budget = Budget::default();
        let mut out = [0.0];

        // 1-bit: 2 samples [0, 1] -> 0b0100_0000 = 0x40
        let f1 = SampledFunction::new(
            vec![(0.0, 1.0)],
            vec![(0.0, 1.0)],
            vec![2],
            1,
            1,
            None,
            None,
            vec![0x40],
        )
        .unwrap();
        f1.eval(&[0.5], &mut out, &budget).unwrap();
        approx(out[0], 0.5, 1e-12);

        // 2-bit: 4 samples [0, 1, 2, 3] -> 0b00_01_10_11 = 0x1B
        let f2 = SampledFunction::new(
            vec![(0.0, 3.0)],
            vec![(0.0, 3.0)],
            vec![4],
            2,
            1,
            None,
            None,
            vec![0x1B],
        )
        .unwrap();
        f2.eval(&[2.0], &mut out, &budget).unwrap();
        approx(out[0], 2.0, 1e-12);

        // 4-bit: 2 samples [3, 15] -> 0x3F
        let f4 = SampledFunction::new(
            vec![(0.0, 1.0)],
            vec![(0.0, 15.0)],
            vec![2],
            4,
            1,
            None,
            None,
            vec![0x3F],
        )
        .unwrap();
        f4.eval(&[0.5], &mut out, &budget).unwrap();
        approx(out[0], 9.0, 1e-12);

        // 12-bit: 2 samples [0x123, 0xABC] -> [0x12, 0x3A, 0xBC]
        let f12 = SampledFunction::new(
            vec![(0.0, 1.0)],
            vec![(0.0, 4095.0)],
            vec![2],
            12,
            1,
            None,
            None,
            vec![0x12, 0x3A, 0xBC],
        )
        .unwrap();
        f12.eval(&[0.0], &mut out, &budget).unwrap();
        approx(out[0], f64::from(0x123), 1e-12);
        f12.eval(&[1.0], &mut out, &budget).unwrap();
        approx(out[0], f64::from(0xABC), 1e-12);

        // 16-bit
        let f16 = SampledFunction::new(
            vec![(0.0, 1.0)],
            vec![(0.0, 1.0)],
            vec![2],
            16,
            1,
            None,
            None,
            vec![0x00, 0x00, 0xFF, 0xFF],
        )
        .unwrap();
        f16.eval(&[0.25], &mut out, &budget).unwrap();
        approx(out[0], 0.25, 1e-12);

        // 24-bit
        let f24 = SampledFunction::new(
            vec![(0.0, 1.0)],
            vec![(0.0, 1.0)],
            vec![2],
            24,
            1,
            None,
            None,
            vec![0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF],
        )
        .unwrap();
        f24.eval(&[0.75], &mut out, &budget).unwrap();
        approx(out[0], 0.75, 1e-12);

        // 32-bit
        let f32s = SampledFunction::new(
            vec![(0.0, 1.0)],
            vec![(0.0, 1.0)],
            vec![2],
            32,
            1,
            None,
            None,
            vec![0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF],
        )
        .unwrap();
        f32s.eval(&[0.5], &mut out, &budget).unwrap();
        approx(out[0], 0.5, 1e-12);
    }

    #[test]
    fn type0_2d_3d_4d_multilinear_dimension_order() {
        let budget = Budget::default();
        // 2D: Size=[2, 2], first dimension varies most rapidly:
        // (0,0)=0, (1,0)=100, (0,1)=200, (1,1)=255
        let f2 = SampledFunction::new(
            vec![(0.0, 1.0), (0.0, 1.0)],
            vec![(0.0, 255.0)],
            vec![2, 2],
            8,
            1,
            None,
            None,
            vec![0, 100, 200, 255],
        )
        .unwrap();
        let mut out = [0.0];
        f2.eval(&[1.0, 0.0], &mut out, &budget).unwrap();
        approx(out[0], 100.0, 1e-12);
        f2.eval(&[0.0, 1.0], &mut out, &budget).unwrap();
        approx(out[0], 200.0, 1e-12);
        f2.eval(&[0.5, 0.5], &mut out, &budget).unwrap();
        approx(out[0], (0.0 + 100.0 + 200.0 + 255.0) / 4.0, 1e-12);

        // 3D: f(x, y, z) = 10*x + 20*y + 40*z
        let mut s3 = Vec::new();
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    s3.push((10 * x + 20 * y + 40 * z) as u8);
                }
            }
        }
        let f3 = SampledFunction::new(
            vec![(0.0, 1.0); 3],
            vec![(0.0, 255.0)],
            vec![2, 2, 2],
            8,
            1,
            None,
            None,
            s3,
        )
        .unwrap();
        f3.eval(&[0.2, 0.5, 0.75], &mut out, &budget).unwrap();
        approx(out[0], 10.0 * 0.2 + 20.0 * 0.5 + 40.0 * 0.75, 1e-9);

        // 4D (general ND path): f(a,b,c,d) = 10a + 20b + 40c + 80d
        let mut s4 = Vec::new();
        for d in 0..2 {
            for c in 0..2 {
                for b in 0..2 {
                    for a in 0..2 {
                        s4.push((10 * a + 20 * b + 40 * c + 80 * d) as u8);
                    }
                }
            }
        }
        let f4 = SampledFunction::new(
            vec![(0.0, 1.0); 4],
            vec![(0.0, 255.0)],
            vec![2, 2, 2, 2],
            8,
            1,
            None,
            None,
            s4,
        )
        .unwrap();
        f4.eval(&[0.1, 0.25, 0.5, 0.8], &mut out, &budget).unwrap();
        approx(
            out[0],
            10.0 * 0.1 + 20.0 * 0.25 + 40.0 * 0.5 + 80.0 * 0.8,
            1e-9,
        );
    }

    #[test]
    fn type0_rejects_truncated_and_overflow() {
        assert!(
            SampledFunction::new(
                vec![(0.0, 1.0)],
                vec![(0.0, 1.0)],
                vec![10],
                8,
                1,
                None,
                None,
                vec![0; 5],
            )
            .is_err()
        );
        assert!(
            SampledFunction::new(
                vec![(0.0, 1.0); 4],
                vec![(0.0, 1.0)],
                vec![u32::MAX, u32::MAX, 2, 2],
                8,
                1,
                None,
                None,
                vec![],
            )
            .is_err()
        );
    }

    // ========================================================================
    // Type 2 (Exponential) Tests
    // ========================================================================

    #[test]
    fn type2_exponential_standard_and_edge_cases() {
        let budget = Budget::default();
        let f = PdfFunction::Exponential(
            ExponentialFunction::new(
                (0.0, 1.0),
                Some(vec![(0.0, 1.0), (0.0, 1.0)]),
                vec![0.0, 1.0],
                vec![1.0, 0.0],
                2.0,
            )
            .unwrap(),
        );
        let mut out = [0.0; 2];
        f.eval(&[0.5], &mut out, &budget).unwrap();
        approx(out[0], 0.25, 1e-12);
        approx(out[1], 0.75, 1e-12);

        // Zero base with N = 0.0 -> 1.0
        let f0 = PdfFunction::Exponential(
            ExponentialFunction::new((0.0, 1.0), None, vec![0.2], vec![0.8], 0.0).unwrap(),
        );
        let mut o1 = [0.0];
        f0.eval(&[0.0], &mut o1, &budget).unwrap();
        approx(o1[0], 0.8, 1e-12);

        // Negative base with integer exponent works cleanly
        let f_neg_int = PdfFunction::Exponential(
            ExponentialFunction::new((-2.0, 2.0), None, vec![0.0], vec![1.0], 3.0).unwrap(),
        );
        f_neg_int.eval(&[-2.0], &mut o1, &budget).unwrap();
        approx(o1[0], -8.0, 1e-12);

        // Negative base with fractional exponent returns clean Err (no NaN)
        let f_neg_frac = PdfFunction::Exponential(
            ExponentialFunction::new((-2.0, 2.0), None, vec![0.0], vec![1.0], 0.5).unwrap(),
        );
        assert!(f_neg_frac.eval(&[-1.0], &mut o1, &budget).is_err());

        // Zero base with negative exponent returns clean Err (no inf/NaN)
        let f_zero_neg = PdfFunction::Exponential(
            ExponentialFunction::new((0.0, 2.0), None, vec![0.0], vec![1.0], -1.0).unwrap(),
        );
        assert!(f_zero_neg.eval(&[0.0], &mut o1, &budget).is_err());
    }

    // ========================================================================
    // Type 3 (Stitching) Tests
    // ========================================================================

    #[test]
    fn type3_stitching_subdomains_and_recursion_guard() {
        let budget = Budget::default();
        let f_left = Arc::new(PdfFunction::Exponential(
            ExponentialFunction::new((0.0, 1.0), None, vec![0.0], vec![0.5], 1.0).unwrap(),
        ));
        let f_right = Arc::new(PdfFunction::Exponential(
            ExponentialFunction::new((0.0, 1.0), None, vec![0.5], vec![1.0], 1.0).unwrap(),
        ));
        let stitch = PdfFunction::Stitching(
            StitchingFunction::new(
                (0.0, 1.0),
                Some(vec![(0.0, 1.0)]),
                vec![f_left, f_right],
                vec![0.4],
                vec![(0.0, 1.0), (0.0, 1.0)],
            )
            .unwrap(),
        );
        let mut out = [0.0];
        stitch.eval(&[0.2], &mut out, &budget).unwrap();
        approx(out[0], 0.25, 1e-12);
        stitch.eval(&[0.4], &mut out, &budget).unwrap();
        approx(out[0], 0.5, 1e-12);
        stitch.eval(&[0.7], &mut out, &budget).unwrap();
        approx(out[0], 0.75, 1e-12);

        // Deeply nested stitching triggers Budget::max_recursion_depth cleanly
        let mut deep = Arc::new(PdfFunction::Exponential(
            ExponentialFunction::new((0.0, 1.0), None, vec![0.0], vec![1.0], 1.0).unwrap(),
        ));
        for _ in 0..10 {
            deep = Arc::new(PdfFunction::Stitching(
                StitchingFunction::new((0.0, 1.0), None, vec![deep], vec![], vec![(0.0, 1.0)])
                    .unwrap(),
            ));
        }
        let tight_budget = Budget {
            max_recursion_depth: 5,
            ..Budget::default()
        };
        assert!(matches!(
            deep.eval(&[0.5], &mut out, &tight_budget),
            Err(NovaError::LimitExceeded(_))
        ));
    }

    // ========================================================================
    // Type 4 (PostScript Calculator) Tests
    // ========================================================================

    fn eval_ps(
        code: &str,
        domain: Vec<(f64, f64)>,
        range: Vec<(f64, f64)>,
        inputs: &[f64],
    ) -> Vec<f64> {
        let f = PdfFunction::PostScript(
            PostScriptFunction::parse(domain, range.clone(), code.as_bytes()).unwrap(),
        );
        let mut out = vec![0.0; range.len()];
        f.eval(inputs, &mut out, &Budget::default()).unwrap();
        out
    }

    #[test]
    fn type4_arithmetic_and_trig() {
        // Basic arithmetic + comments
        let out = eval_ps(
            "{ % comment\n dup mul exch dup mul add sqrt }",
            vec![(-10.0, 10.0), (-10.0, 10.0)],
            vec![(0.0, 20.0)],
            &[3.0, 4.0],
        );
        approx(out[0], 5.0, 1e-12);

        // atan in degrees [0, 360)
        let out = eval_ps(
            "{ atan }",
            vec![(-100.0, 100.0), (-100.0, 100.0)],
            vec![(0.0, 360.0)],
            &[-100.0, 0.0],
        );
        approx(out[0], 270.0, 1e-12);

        let out = eval_ps(
            "{ dup sin exch cos }",
            vec![(0.0, 360.0)],
            vec![(-1.0, 1.0), (-1.0, 1.0)],
            &[90.0],
        );
        approx(out[0], 1.0, 1e-12);
        approx(out[1], 0.0, 1e-12);

        // round (PostScript tie-breaking toward +infinity!), ceiling, floor, truncate, cvi, cvr
        let out = eval_ps(
            "{ dup round exch dup ceiling exch dup floor exch truncate }",
            vec![(-10.0, 10.0)],
            vec![(-10.0, 10.0); 4],
            &[-6.5],
        );
        approx(out[0], -6.0, 1e-12); // PS round(-6.5) == -6.0
        approx(out[1], -6.0, 1e-12); // ceiling(-6.5) == -6.0
        approx(out[2], -7.0, 1e-12); // floor(-6.5) == -7.0
        approx(out[3], -6.0, 1e-12); // truncate(-6.5) == -6.0

        // idiv, mod, exp, ln, log, abs, neg, sub, div
        let out = eval_ps(
            "{ pop -7 3 idiv -7 3 mod 2 10 exp 100 log 2.718281828459045 ln }",
            vec![(0.0, 1.0)],
            vec![(-100.0, 2000.0); 5],
            &[0.0],
        );
        approx(out[0], -2.0, 1e-12);
        approx(out[1], -1.0, 1e-12);
        approx(out[2], 1024.0, 1e-12);
        approx(out[3], 2.0, 1e-12);
        approx(out[4], 1.0, 1e-12);
    }

    #[test]
    fn type4_bitwise_boolean_and_conditionals() {
        // bitshift: 7 3 bitshift = 56, 142 -3 bitshift = 17, -1 -24 bitshift = 255 (logical right shift!)
        let out = eval_ps(
            "{ pop 7 3 bitshift 142 -3 bitshift -1 -24 bitshift }",
            vec![(0.0, 1.0)],
            vec![(0.0, 1000.0); 3],
            &[0.0],
        );
        approx(out[0], 56.0, 1e-12);
        approx(out[1], 17.0, 1e-12);
        approx(out[2], 255.0, 1e-12);

        // Nested if / ifelse + relational + boolean ops
        let code = "{ dup 0.5 lt { 2 mul } { dup 0.75 ge { 1 exch sub 4 mul } { pop 0.5 } ifelse } ifelse }";
        let f = PdfFunction::PostScript(
            PostScriptFunction::parse(vec![(0.0, 1.0)], vec![(0.0, 1.0)], code.as_bytes()).unwrap(),
        );
        let mut out = [0.0];
        f.eval(&[0.2], &mut out, &Budget::default()).unwrap();
        approx(out[0], 0.4, 1e-12);
        f.eval(&[0.6], &mut out, &Budget::default()).unwrap();
        approx(out[0], 0.5, 1e-12);
        f.eval(&[0.8], &mut out, &Budget::default()).unwrap();
        approx(out[0], 0.8, 1e-12);

        // Bitwise and/or/xor/not on ints & logical on bools
        let out = eval_ps(
            "{ pop 12 10 and 12 10 or 12 10 xor 0 not true false xor { 1 } { 0 } ifelse }",
            vec![(0.0, 1.0)],
            vec![(-100.0, 100.0); 5],
            &[0.0],
        );
        approx(out[0], 8.0, 1e-12);
        approx(out[1], 14.0, 1e-12);
        approx(out[2], 6.0, 1e-12);
        approx(out[3], -1.0, 1e-12);
        approx(out[4], 1.0, 1e-12);
    }

    #[test]
    fn type4_stack_operators_copy_index_roll() {
        // (1) (2) (3) 3 1 roll -> (3) (1) (2)
        let out = eval_ps(
            "{ pop 1 2 3 3 1 roll }",
            vec![(0.0, 1.0)],
            vec![(0.0, 10.0); 3],
            &[0.0],
        );
        assert_eq!(out, vec![3.0, 1.0, 2.0]);

        // (1) (2) (3) 3 -1 roll -> (2) (3) (1)
        let out = eval_ps(
            "{ pop 1 2 3 3 -1 roll }",
            vec![(0.0, 1.0)],
            vec![(0.0, 10.0); 3],
            &[0.0],
        );
        assert_eq!(out, vec![2.0, 3.0, 1.0]);

        // index & copy
        let out = eval_ps(
            "{ pop 10 20 30 2 index 2 copy }",
            vec![(0.0, 1.0)],
            vec![(0.0, 100.0); 6],
            &[0.0],
        );
        assert_eq!(out, vec![10.0, 20.0, 30.0, 10.0, 30.0, 10.0]);
    }

    #[test]
    fn type4_hostile_safety_checks() {
        let budget = Budget {
            max_ps_stack: 8,
            max_ps_ops: 50,
            ..Budget::default()
        };
        let mut out = [0.0];

        // Division by zero
        let f_div0 =
            PostScriptFunction::parse(vec![(0.0, 1.0)], vec![(0.0, 1.0)], b"{ 0 div }").unwrap();
        assert!(f_div0.eval(&[1.0], &mut out, &budget).is_err());

        // Negative copy
        let f_neg_copy =
            PostScriptFunction::parse(vec![(0.0, 1.0)], vec![(0.0, 1.0)], b"{ -1 copy }").unwrap();
        assert!(f_neg_copy.eval(&[1.0], &mut out, &budget).is_err());

        // Out-of-range index
        let f_oob_idx =
            PostScriptFunction::parse(vec![(0.0, 1.0)], vec![(0.0, 1.0)], b"{ 99 index }").unwrap();
        assert!(f_oob_idx.eval(&[1.0], &mut out, &budget).is_err());

        // Stack overflow via dup
        let f_so = PostScriptFunction::parse(
            vec![(0.0, 1.0)],
            vec![(0.0, 1.0)],
            b"{ dup dup dup dup dup dup dup dup dup }",
        )
        .unwrap();
        assert!(matches!(
            f_so.eval(&[1.0], &mut out, &budget),
            Err(NovaError::LimitExceeded(_))
        ));

        // Roll with huge negative j (i32::MIN) does not panic or overflow
        let f_roll = PostScriptFunction::parse(
            vec![(0.0, 1.0)],
            vec![(0.0, 10.0)],
            b"{ 2 2 -2147483648 roll pop }",
        )
        .unwrap();
        f_roll.eval(&[1.0], &mut out, &budget).unwrap();
        approx(out[0], 1.0, 1e-12);

        // Ops budget exceeded
        let ops_code = format!("{{ {} }}", "dup pop ".repeat(40));
        let f_ops =
            PostScriptFunction::parse(vec![(0.0, 1.0)], vec![(0.0, 1.0)], ops_code.as_bytes())
                .unwrap();
        assert!(matches!(
            f_ops.eval(&[0.5], &mut out, &budget),
            Err(NovaError::LimitExceeded(_))
        ));

        // Deeply nested braces rejected cleanly by parser
        let deep_braces = format!("{}{}", "{ ".repeat(80), "}".repeat(80));
        assert!(matches!(
            PostScriptFunction::parse(vec![(0.0, 1.0)], vec![(0.0, 1.0)], deep_braces.as_bytes()),
            Err(NovaError::LimitExceeded(_))
        ));

        // Integer overflow promotion & edge arithmetic (no panics!)
        let promo = eval_ps(
            "{ pop 2147483647 1 add -2147483648 neg -2147483648 abs -2147483648 -1 mod 1 32 bitshift -1 -32 bitshift }",
            vec![(0.0, 1.0)],
            vec![(-1e12, 1e12); 6],
            &[0.0],
        );
        approx(promo[0], 2147483648.0, 1e-6);
        approx(promo[1], 2147483648.0, 1e-6);
        approx(promo[2], 2147483648.0, 1e-6);
        approx(promo[3], 0.0, 1e-12);
        approx(promo[4], 0.0, 1e-12);
        approx(promo[5], 0.0, 1e-12);

        // Remaining relational & error cases: eq, ne, gt, le, cvi, cvr, if
        let rel = eval_ps(
            "{ pop 5 5.0 eq { 1 } { 0 } ifelse 5 6 ne { 1 } { 0 } ifelse 6 5 gt { 1 } { 0 } ifelse 5 5 le { 1 } { 0 } ifelse 3.9 cvi cvr true { 1 add } if }",
            vec![(0.0, 1.0)],
            vec![(0.0, 10.0); 5],
            &[0.0],
        );
        assert_eq!(rel, vec![1.0, 1.0, 1.0, 1.0, 4.0]);

        for bad_code in [
            "{ pop -2147483648 -1 idiv }",
            "{ pop 0 0 atan }",
            "{ pop 0 ln }",
            "{ pop -1 log }",
            "{ pop -1 sqrt }",
            "{ pop 1e20 cvi }",
        ] {
            let f =
                PostScriptFunction::parse(vec![(0.0, 1.0)], vec![(0.0, 1.0)], bad_code.as_bytes())
                    .unwrap();
            assert!(f.eval(&[0.5], &mut out, &Budget::default()).is_err());
        }

        // Syntax errors
        for bad_syntax in [
            "1 2 add",
            "{ 1 2 add",
            "{ { 1 } }",
            "{ unknownop }",
            "{ 1 } trailing",
        ] {
            assert!(
                PostScriptFunction::parse(
                    vec![(0.0, 1.0)],
                    vec![(0.0, 1.0)],
                    bad_syntax.as_bytes(),
                )
                .is_err()
            );
        }
    }
}
