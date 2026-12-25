//! Separable synthesis (T.800 Annex F), inverse RCT and ICT (Annex G).
use super::{Component, NovaResult, filled, invalid};

pub(super) fn inverse(plane: &mut [f64], c: &Component<'_>) -> NovaResult<()> {
    if c.coding.levels == 0 || plane.is_empty() {
        return Ok(());
    }
    let stride = c.bounds.width();
    let mut scratch = filled(stride.max(c.bounds.height()), 0.)?;
    for level in (0..c.coding.levels).rev() {
        let rect = c.bounds.scale(1u64 << level, 1u64 << level);
        let (w, h) = (rect.width(), rect.height());
        if w == 0 || h == 0 {
            continue;
        }
        // The quadrants are packed low first. Interleave each axis at
        // synthesis time using the parity of the absolute resolution origin.
        for y in 0..h {
            line(
                &mut plane[y * stride..],
                1,
                &mut scratch[..w],
                (rect.x0 & 1) as usize,
                c.coding.reversible,
            )?;
        }
        for x in 0..w {
            line(
                &mut plane[x..],
                stride,
                &mut scratch[..h],
                (rect.y0 & 1) as usize,
                c.coding.reversible,
            )?;
        }
    }
    Ok(())
}

fn line(
    data: &mut [f64],
    stride: usize,
    tmp: &mut [f64],
    odd: usize,
    reversible: bool,
) -> NovaResult<()> {
    if tmp.len() == 1 {
        if odd != 0 {
            data[0] *= 0.5;
        }
        return Ok(());
    }
    let low = (tmp.len() + 1 - odd) / 2;
    for (i, s) in tmp.iter_mut().enumerate() {
        let j = if i % 2 == odd { i / 2 } else { low + i / 2 };
        *s = data[j * stride];
    }
    if reversible {
        // Keep enough headroom for both lifts and an exact f64 round trip.
        if tmp.iter().any(|v| v.abs() > (1u64 << 50) as f64) {
            return Err(invalid("JPX lifting overflow"));
        }
        for parity in [odd, 1 - odd] {
            for i in (parity..tmp.len()).step_by(2) {
                let (l, r) = neighbors(i, tmp.len());
                let sum = tmp[l] as i64 + tmp[r] as i64;
                let update = if parity == odd {
                    -((sum + 2) >> 2)
                } else {
                    sum >> 1
                };
                tmp[i] += update as f64;
            }
        }
    } else {
        const K: f64 = 1.230_174_104_914_001;
        for (i, s) in tmp.iter_mut().enumerate() {
            *s *= if i % 2 == odd { K } else { 1. / K };
        }
        for (parity, weight) in [
            (odd, -0.443_506_852_043_971),
            (1 - odd, -0.882_911_075_530_934),
            (odd, 0.052_980_118_572_961),
            (1 - odd, 1.586_134_342_059_924),
        ] {
            for i in (parity..tmp.len()).step_by(2) {
                let (l, r) = neighbors(i, tmp.len());
                tmp[i] += weight * (tmp[l] + tmp[r]);
            }
        }
    }
    for (i, &s) in tmp.iter().enumerate() {
        data[i * stride] = s;
    }
    Ok(())
}

// Whole-sample symmetric extension.
fn neighbors(i: usize, n: usize) -> (usize, usize) {
    (
        if i == 0 { 1 } else { i - 1 },
        if i + 1 == n { n - 2 } else { i + 1 },
    )
}

pub(super) fn inverse_color(planes: &mut [Vec<f64>], reversible: bool) {
    let [a, b, c, ..] = planes else { return };
    for ((y, u), v) in a.iter_mut().zip(b).zip(c) {
        let (r, g, blue) = if reversible {
            let g = *y - ((*u + *v) / 4.).floor();
            (*v + g, g, *u + g)
        } else {
            (
                *y + 1.402 * *v,
                *y - 0.344136 * *u - 0.714136 * *v,
                *y + 1.772 * *u,
            )
        };
        (*y, *u, *v) = (r, g, blue);
    }
}
