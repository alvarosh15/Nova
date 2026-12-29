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
        let odd_x = (rect.x0 & 1) as usize;
        let odd_y = (rect.y0 & 1) as usize;
        for row in plane.chunks_exact_mut(stride).take(h) {
            let row = &mut row[..w];
            synthesize(row, 1, odd_x, c.coding.reversible)?;
            let low = (w + 1 - odd_x) / 2;
            scratch[..w].copy_from_slice(row);
            let (lo, hi) = scratch[..w].split_at(low);
            let (a, b) = if odd_x == 0 { (lo, hi) } else { (hi, lo) };
            let (pairs, tail) = row.as_chunks_mut::<2>();
            for ((pair, &x), &y) in pairs.iter_mut().zip(a).zip(b) {
                *pair = [x, y];
            }
            if let Some(last) = tail.first_mut() {
                *last = a[w / 2];
            }
        }
        // Lift entire rows at once while the low and high bands are
        // still contiguous. At a reduced resolution each row contains
        // other subbands to the right, so process only the active width.
        let low = (h + 1 - odd_y) / 2;
        synthesize_rows(
            &mut plane[..h * stride],
            stride,
            w,
            odd_y,
            c.coding.reversible,
        )?;
        // Interleave with row swaps following the permutation
        // cycles. Reuse the column workspace as a visited set.
        let visited = &mut scratch[..h];
        visited.fill(0.);
        for start in 0..h {
            if visited[start] != 0. {
                continue;
            }
            let mut dst = start;
            loop {
                visited[dst] = 1.;
                let src = dst / 2 + if dst % 2 == odd_y { 0 } else { low };
                if src == start {
                    break;
                }
                let (left, right) = plane.split_at_mut(src.max(dst) * stride);
                let at = src.min(dst) * stride;
                left[at..at + w].swap_with_slice(&mut right[..w]);
                dst = src;
            }
        }
    }
    Ok(())
}

// The first and last samples use whole-sample symmetric extension.
// Between those edges, both source slices and the destination advance
// contiguously, for horizontal (one lane) and vertical passes alike.
#[inline]
fn lift(
    dst: &mut [f64],
    src: &[f64],
    lanes: usize,
    width: usize,
    parity: usize,
    update: impl Fn(f64, f64) -> f64,
) {
    if width != lanes {
        // At intermediate resolutions, lift directly across active row
        // prefixes. Skip the finer subbands in the rest of each row.
        let last = src.len() - lanes;
        for (i, row) in dst.chunks_exact_mut(lanes).enumerate() {
            let at = (i + parity) * lanes;
            let a = &src[at.saturating_sub(lanes)..][..width];
            let b = &src[at.min(last)..][..width];
            for ((d, &x), &y) in row[..width].iter_mut().zip(a).zip(b) {
                *d += update(x, y);
            }
        }
        return;
    }
    let first = (1 - parity) * lanes;
    let mid = src.len() - lanes;
    for (d, &v) in dst[..first].iter_mut().zip(src) {
        *d += update(v, v);
    }
    for ((d, &a), &b) in dst[first..first + mid]
        .iter_mut()
        .zip(src)
        .zip(&src[lanes..])
    {
        *d += update(a, b);
    }
    for (d, &v) in dst[first + mid..].iter_mut().zip(&src[mid..]) {
        *d += update(v, v);
    }
}

fn synthesize(data: &mut [f64], lanes: usize, odd: usize, reversible: bool) -> NovaResult<()> {
    synthesize_rows(data, lanes, lanes, odd, reversible)
}

fn synthesize_rows(
    data: &mut [f64],
    lanes: usize,
    width: usize,
    odd: usize,
    reversible: bool,
) -> NovaResult<()> {
    let n = data.len() / lanes;
    if n == 1 {
        if odd != 0 {
            for v in &mut data[..width] {
                *v *= 0.5;
            }
        }
        return Ok(());
    }
    if reversible
        && data
            .chunks_exact(lanes)
            .any(|row| row[..width].iter().any(|v| v.abs() > (1u64 << 50) as f64))
    {
        return Err(invalid("JPX lifting overflow"));
    }
    let (low, high) = data.split_at_mut(((n + 1 - odd) / 2) * lanes);
    if reversible {
        lift(low, high, lanes, width, odd, |a, b| {
            (-((a as i64 + b as i64 + 2) >> 2)) as f64
        });
        lift(high, low, lanes, width, 1 - odd, |a, b| {
            ((a as i64 + b as i64) >> 1) as f64
        });
    } else {
        const K: f64 = 1.230_174_104_914_001;
        for (band, factor) in [(&mut *low, K), (&mut *high, 1. / K)] {
            if lanes == width {
                for v in band {
                    *v *= factor;
                }
            } else {
                for row in band.chunks_exact_mut(lanes) {
                    for v in &mut row[..width] {
                        *v *= factor;
                    }
                }
            }
        }
        lift(low, high, lanes, width, odd, |a, b| {
            -0.443_506_852_043_971 * (a + b)
        });
        lift(high, low, lanes, width, 1 - odd, |a, b| {
            -0.882_911_075_530_934 * (a + b)
        });
        lift(low, high, lanes, width, odd, |a, b| {
            0.052_980_118_572_961 * (a + b)
        });
        lift(high, low, lanes, width, 1 - odd, |a, b| {
            1.586_134_342_059_924 * (a + b)
        });
    }
    Ok(())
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

#[test]
fn vertical_lifts_match_independent_columns_at_both_parities() {
    for h in 1..=17 {
        for odd in 0..=1 {
            for reversible in [false, true] {
                let input: Vec<f64> = (0..h * 7).map(|i| (i * 37 % 211) as f64 - 105.).collect();
                let mut packed = input.clone();
                synthesize(&mut packed, 7, odd, reversible).unwrap();
                let mut strided = input.clone();
                synthesize_rows(&mut strided, 7, 5, odd, reversible).unwrap();
                for i in 0..strided.len() {
                    assert_eq!(strided[i], if i % 7 < 5 { packed[i] } else { input[i] });
                }
                for x in 0..7 {
                    let mut line: Vec<_> = input.iter().skip(x).step_by(7).copied().collect();
                    synthesize(&mut line, 1, odd, reversible).unwrap();
                    for y in 0..h {
                        assert_eq!(packed[y * 7 + x], line[y]);
                    }
                }
            }
        }
    }
}
