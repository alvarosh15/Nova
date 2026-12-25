//! ISO 32000-1 §7.10.2 Type 0 (Sampled) PDF Functions.

use nova_core::{Budget, NovaError, NovaResult};

use crate::{interpolate, validate_pairs};

/// A PDF Type 0 (Sampled) function.
#[derive(Debug, Clone, PartialEq)]
pub struct SampledFunction {
    pub domain: Vec<(f64, f64)>,
    pub range: Vec<(f64, f64)>,
    pub size: Vec<u32>,
    pub bits_per_sample: u8,
    pub order: u8,
    pub encode: Vec<(f64, f64)>,
    pub decode: Vec<(f64, f64)>,
    pub samples: Vec<u8>,
    strides: Vec<usize>,
}

impl SampledFunction {
    /// Constructs and validates a Type 0 sampled function per ISO 32000-1 §7.10.2.
    ///
    /// - `encode` defaults to `(0.0, (size[i] - 1) as f64)` when `None`.
    /// - `decode` defaults to `range` when `None`.
    /// - `order` must be `1` (linear) or `3` (cubic).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        domain: Vec<(f64, f64)>,
        range: Vec<(f64, f64)>,
        size: Vec<u32>,
        bits_per_sample: u8,
        order: u8,
        encode: Option<Vec<(f64, f64)>>,
        decode: Option<Vec<(f64, f64)>>,
        samples: Vec<u8>,
    ) -> NovaResult<Self> {
        if domain.is_empty() {
            return Err(NovaError::Function(
                "Type 0 function: Domain must not be empty".into(),
            ));
        }
        if range.is_empty() {
            return Err(NovaError::Function(
                "Type 0 function: Range must not be empty".into(),
            ));
        }
        validate_pairs(&domain, "Domain")?;
        validate_pairs(&range, "Range")?;

        let m = domain.len();
        let n = range.len();

        if size.len() != m {
            return Err(NovaError::Function(format!(
                "Type 0 function: Size length {} != Domain inputs {m}",
                size.len()
            )));
        }
        if !matches!(bits_per_sample, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32) {
            return Err(NovaError::Function(format!(
                "Type 0 function: invalid BitsPerSample {bits_per_sample}"
            )));
        }
        if !matches!(order, 1 | 3) {
            return Err(NovaError::Function(format!(
                "Type 0 function: invalid Order {order} (expected 1 or 3)"
            )));
        }

        let encode = match encode {
            Some(enc) => {
                if enc.len() != m {
                    return Err(NovaError::Function(format!(
                        "Type 0 function: Encode length {} != Domain inputs {m}",
                        enc.len()
                    )));
                }
                for &(a, b) in &enc {
                    if !a.is_finite() || !b.is_finite() {
                        return Err(NovaError::Function(
                            "Type 0 function: non-finite Encode value".into(),
                        ));
                    }
                }
                enc
            }
            None => size
                .iter()
                .map(|&s| (0.0, f64::from(s.saturating_sub(1))))
                .collect(),
        };

        let decode = match decode {
            Some(dec) => {
                if dec.len() != n {
                    return Err(NovaError::Function(format!(
                        "Type 0 function: Decode length {} != Range outputs {n}",
                        dec.len()
                    )));
                }
                for &(a, b) in &dec {
                    if !a.is_finite() || !b.is_finite() {
                        return Err(NovaError::Function(
                            "Type 0 function: non-finite Decode value".into(),
                        ));
                    }
                }
                dec
            }
            None => range.clone(),
        };

        // Compute strides (first input dimension varies most rapidly per ISO 32000-1 §7.10.2)
        // and verify total sample table size without overflow.
        let mut strides = Vec::with_capacity(m);
        let mut total_samples: usize = 1;
        for &s in &size {
            if s == 0 {
                return Err(NovaError::Function(
                    "Type 0 function: Size entry must be >= 1".into(),
                ));
            }
            strides.push(total_samples);
            total_samples = total_samples
                .checked_mul(s as usize)
                .ok_or_else(|| NovaError::LimitExceeded("Type 0 sample count overflow".into()))?;
        }

        let total_values = total_samples
            .checked_mul(n)
            .ok_or_else(|| NovaError::LimitExceeded("Type 0 sample value count overflow".into()))?;
        let total_bits = (total_values as u128)
            .checked_mul(u128::from(bits_per_sample))
            .ok_or_else(|| NovaError::LimitExceeded("Type 0 bit size overflow".into()))?;
        let required_bytes = usize::try_from(total_bits.div_ceil(8))
            .map_err(|_| NovaError::LimitExceeded("Type 0 byte size overflow".into()))?;

        if samples.len() < required_bytes {
            return Err(NovaError::Function(format!(
                "Type 0 function: sample table truncated ({} bytes < {required_bytes} required)",
                samples.len()
            )));
        }

        Ok(Self {
            domain,
            range,
            size,
            bits_per_sample,
            order,
            encode,
            decode,
            samples,
            strides,
        })
    }

    pub fn num_inputs(&self) -> usize {
        self.domain.len()
    }

    pub fn num_outputs(&self) -> usize {
        self.range.len()
    }

    /// Evaluates the sampled function for `inputs` into `outputs`.
    pub fn eval(&self, inputs: &[f64], outputs: &mut [f64], budget: &Budget) -> NovaResult<()> {
        let m = self.domain.len();
        let n = self.range.len();
        if inputs.len() != m {
            return Err(NovaError::Function(format!(
                "Type 0 function: expected {m} inputs, got {}",
                inputs.len()
            )));
        }
        if outputs.len() != n {
            return Err(NovaError::Function(format!(
                "Type 0 function: expected {n} outputs, got {}",
                outputs.len()
            )));
        }

        let max_sample = ((1u64 << self.bits_per_sample) - 1) as f64;

        match m {
            1 => self.eval_1d(inputs[0], outputs, max_sample),
            2 => self.eval_2d(inputs[0], inputs[1], outputs, max_sample),
            3 => self.eval_3d(inputs[0], inputs[1], inputs[2], outputs, max_sample),
            _ => self.eval_nd(inputs, outputs, max_sample, budget),
        }
    }

    #[inline]
    fn encode_coord(&self, dim: usize, raw_x: f64) -> NovaResult<(usize, usize, f64)> {
        if raw_x.is_nan() {
            return Err(NovaError::Function("Type 0 function: NaN input".into()));
        }
        let (d0, d1) = self.domain[dim];
        let x = raw_x.clamp(d0, d1);
        let (e0, e1) = self.encode[dim];
        let max_idx = (self.size[dim] - 1) as usize;
        let max_f = max_idx as f64;
        let e = interpolate(x, d0, d1, e0, e1).clamp(0.0, max_f);
        let k0 = (e.floor() as usize).min(max_idx);
        let k1 = (k0 + 1).min(max_idx);
        let frac = if k0 == k1 { 0.0 } else { e - (k0 as f64) };
        Ok((k0, k1, frac))
    }

    #[inline]
    fn finish_output(&self, j: usize, raw_val: f64, max_sample: f64) -> f64 {
        let (dec0, dec1) = self.decode[j];
        let y = interpolate(raw_val, 0.0, max_sample, dec0, dec1);
        let (r0, r1) = self.range[j];
        y.clamp(r0, r1)
    }

    fn eval_1d(&self, x0: f64, outputs: &mut [f64], max_sample: f64) -> NovaResult<()> {
        let (k0, k1, t) = self.encode_coord(0, x0)?;
        let n = self.range.len();
        let use_cubic = self.order == 3 && self.size[0] >= 4 && k0 != k1;

        if use_cubic {
            let max_k = (self.size[0] - 1) as usize;
            let t2 = t * t;
            let t3 = t2 * t;
            for (j, out) in outputs.iter_mut().enumerate().take(n) {
                let p1 = self.read_sample(k0, j);
                let p2 = self.read_sample(k1, j);
                let p0 = if k0 > 0 {
                    self.read_sample(k0 - 1, j)
                } else {
                    2.0 * p1 - p2
                };
                let p3 = if k0 + 2 <= max_k {
                    self.read_sample(k0 + 2, j)
                } else {
                    2.0 * p2 - p1
                };
                let val = 0.5
                    * ((2.0 * p1)
                        + (-p0 + p2) * t
                        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
                *out = self.finish_output(j, val, max_sample);
            }
        } else if k0 == k1 {
            for (j, out) in outputs.iter_mut().enumerate().take(n) {
                let v = self.read_sample(k0, j);
                *out = self.finish_output(j, v, max_sample);
            }
        } else {
            let omt = 1.0 - t;
            for (j, out) in outputs.iter_mut().enumerate().take(n) {
                let v0 = self.read_sample(k0, j);
                let v1 = self.read_sample(k1, j);
                let val = v0 * omt + v1 * t;
                *out = self.finish_output(j, val, max_sample);
            }
        }
        Ok(())
    }

    fn eval_2d(&self, x0: f64, x1: f64, outputs: &mut [f64], max_sample: f64) -> NovaResult<()> {
        let (i0, i1, tx) = self.encode_coord(0, x0)?;
        let (j0, j1, ty) = self.encode_coord(1, x1)?;
        let s1 = self.strides[1];
        let idx00 = i0 + j0 * s1;
        let idx10 = i1 + j0 * s1;
        let idx01 = i0 + j1 * s1;
        let idx11 = i1 + j1 * s1;
        let omx = 1.0 - tx;
        let omy = 1.0 - ty;
        let w00 = omx * omy;
        let w10 = tx * omy;
        let w01 = omx * ty;
        let w11 = tx * ty;

        for (c, out) in outputs.iter_mut().enumerate() {
            let val = self.read_sample(idx00, c) * w00
                + self.read_sample(idx10, c) * w10
                + self.read_sample(idx01, c) * w01
                + self.read_sample(idx11, c) * w11;
            *out = self.finish_output(c, val, max_sample);
        }
        Ok(())
    }

    fn eval_3d(
        &self,
        x0: f64,
        x1: f64,
        x2: f64,
        outputs: &mut [f64],
        max_sample: f64,
    ) -> NovaResult<()> {
        let (i0, i1, tx) = self.encode_coord(0, x0)?;
        let (j0, j1, ty) = self.encode_coord(1, x1)?;
        let (k0, k1, tz) = self.encode_coord(2, x2)?;
        let s1 = self.strides[1];
        let s2 = self.strides[2];

        let b00 = j0 * s1 + k0 * s2;
        let b10 = j1 * s1 + k0 * s2;
        let b01 = j0 * s1 + k1 * s2;
        let b11 = j1 * s1 + k1 * s2;

        let omx = 1.0 - tx;
        let omy = 1.0 - ty;
        let omz = 1.0 - tz;

        for (c, out) in outputs.iter_mut().enumerate() {
            let c00 = self.read_sample(i0 + b00, c) * omx + self.read_sample(i1 + b00, c) * tx;
            let c10 = self.read_sample(i0 + b10, c) * omx + self.read_sample(i1 + b10, c) * tx;
            let c01 = self.read_sample(i0 + b01, c) * omx + self.read_sample(i1 + b01, c) * tx;
            let c11 = self.read_sample(i0 + b11, c) * omx + self.read_sample(i1 + b11, c) * tx;

            let c0 = c00 * omy + c10 * ty;
            let c1 = c01 * omy + c11 * ty;
            let val = c0 * omz + c1 * tz;
            *out = self.finish_output(c, val, max_sample);
        }
        Ok(())
    }

    fn eval_nd(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
        max_sample: f64,
        budget: &Budget,
    ) -> NovaResult<()> {
        let m = self.domain.len();
        let mut base_idx: usize = 0;
        let mut active_strides = Vec::new();
        let mut active_fracs = Vec::new();

        for (dim, &raw_x) in inputs.iter().enumerate().take(m) {
            let (k0, k1, frac) = self.encode_coord(dim, raw_x)?;
            base_idx += k0 * self.strides[dim];
            if k0 != k1 && frac > 0.0 {
                active_strides.push(self.strides[dim]);
                active_fracs.push(frac);
            }
        }

        let active_dims = active_strides.len();
        if active_dims == 0 {
            for (c, out) in outputs.iter_mut().enumerate() {
                let val = self.read_sample(base_idx, c);
                *out = self.finish_output(c, val, max_sample);
            }
            return Ok(());
        }

        // Guard against combinatorial blowup (2^active_dims corners).
        if active_dims > 20 {
            return Err(NovaError::LimitExceeded(format!(
                "Type 0 function: {active_dims} active interpolation dimensions exceeds limit"
            )));
        }
        let num_corners = 1usize << active_dims;
        let work = num_corners.saturating_mul(self.range.len());
        if work > budget.max_ps_ops.max(4096) {
            return Err(NovaError::LimitExceeded(format!(
                "Type 0 function: N-D interpolation work {work} exceeds budget"
            )));
        }
        let buf_bytes = num_corners.saturating_mul(std::mem::size_of::<f64>());
        if buf_bytes > budget.max_memory_bytes {
            return Err(NovaError::LimitExceeded(
                "Type 0 function: N-D interpolation buffer exceeds memory budget".into(),
            ));
        }

        // Precompute corner sample indices once, then fold per output channel.
        let mut corner_indices = vec![base_idx; num_corners];
        for (bit, &stride) in active_strides.iter().enumerate() {
            let step = 1usize << bit;
            for corner in (0..num_corners).step_by(step * 2) {
                for offset in 0..step {
                    corner_indices[corner + step + offset] += stride;
                }
            }
        }

        let mut buf = vec![0.0_f64; num_corners];
        for (c, out) in outputs.iter_mut().enumerate() {
            for (slot, &s_idx) in buf.iter_mut().zip(&corner_indices) {
                *slot = self.read_sample(s_idx, c);
            }
            // Fold dimensions from highest bit down to bit 0.
            let mut half = num_corners;
            for &frac in active_fracs.iter().rev() {
                half >>= 1;
                let omf = 1.0 - frac;
                for i in 0..half {
                    buf[i] = buf[i] * omf + buf[i + half] * frac;
                }
            }
            *out = self.finish_output(c, buf[0], max_sample);
        }

        Ok(())
    }

    /// Reads the raw unsigned integer sample at `(sample_idx, out_idx)` as `f64`.
    #[inline]
    fn read_sample(&self, sample_idx: usize, out_idx: usize) -> f64 {
        let value_idx = sample_idx * self.range.len() + out_idx;
        let raw: u32 = match self.bits_per_sample {
            8 => u32::from(self.samples[value_idx]),
            16 => {
                let p = value_idx * 2;
                u32::from(u16::from_be_bytes([self.samples[p], self.samples[p + 1]]))
            }
            24 => {
                let p = value_idx * 3;
                (u32::from(self.samples[p]) << 16)
                    | (u32::from(self.samples[p + 1]) << 8)
                    | u32::from(self.samples[p + 2])
            }
            32 => {
                let p = value_idx * 4;
                u32::from_be_bytes([
                    self.samples[p],
                    self.samples[p + 1],
                    self.samples[p + 2],
                    self.samples[p + 3],
                ])
            }
            12 => {
                let bit_offset = value_idx * 12;
                let byte_idx = bit_offset / 8;
                let b0 = u32::from(self.samples[byte_idx]);
                let b1 = u32::from(self.samples[byte_idx + 1]);
                if bit_offset.is_multiple_of(8) {
                    (b0 << 4) | (b1 >> 4)
                } else {
                    ((b0 & 0x0F) << 8) | b1
                }
            }
            bps @ (1 | 2 | 4) => {
                let bit_offset = value_idx * usize::from(bps);
                let byte_idx = bit_offset / 8;
                let shift = 8 - usize::from(bps) - (bit_offset % 8);
                let mask = (1u32 << bps) - 1;
                (u32::from(self.samples[byte_idx]) >> shift) & mask
            }
            _ => unreachable!("validated bits_per_sample"),
        };
        f64::from(raw)
    }
}
