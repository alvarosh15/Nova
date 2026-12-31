//! Curves turned into segments.
//!
//! The ends of the segments are not on the curve but slightly outside of it, so that the area that
//! each segment leaves at one side is the same as at the other. The coverage of a pixel is an
//! area, and that way it hardly depends on how many segments there are.

use nova_core::path::{Path, PathVerb, Polyline};
use nova_core::{Budget, NovaError, NovaResult, Point};

/// Parts in which the bend of a curve is measured.
const PARTS: usize = 8;
/// Segments from which a curve is halved to measure it better, and how many times.
const MAX_SEGMENTS: f64 = 24.0;
const MAX_DEPTH: u32 = 8;

fn minus(a: Point, b: Point) -> Point {
    Point::new(a.x - b.x, a.y - b.y)
}

fn cross(a: Point, b: Point) -> f64 {
    a.x * b.y - a.y * b.x
}

fn square(v: Point) -> f64 {
    v.x * v.x + v.y * v.y
}

/// Point between `a` and `b`.
fn mix(a: Point, b: Point, t: f64) -> Point {
    Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
}

/// Adds to `out` the ends of the segments that replace a curve, except its first point. They are
/// about `tolerance` away from it, at most. Curves that are not finite are ignored.
pub(crate) fn flatten(curve: [Point; 4], tolerance: f64, out: &mut Vec<Point>) {
    let [a, b, c, d] = curve;
    if curve.iter().all(|p| p.x.is_finite() && p.y.is_finite()) {
        if a == b && c == d {
            // It is straight, although it does not go at the same speed.
            return out.push(d);
        }
        halve(&Curve::new(curve), tolerance, 0, out);
    }
}

struct Curve {
    points: [Point; 4],
    /// Differences between consecutive points, and between consecutive differences.
    first: [Point; 3],
    second: [Point; 2],
}

impl Curve {
    fn new(points: [Point; 4]) -> Self {
        let [a, b, c, d] = points;
        let first = [minus(b, a), minus(c, b), minus(d, c)];
        let second = [minus(first[1], first[0]), minus(first[2], first[1])];
        Self {
            points,
            first,
            second,
        }
    }

    #[inline]
    fn at(&self, t: f64) -> Point {
        let [a, b, c, d] = self.points;
        let (ab, bc, cd) = (mix(a, b, t), mix(b, c, t), mix(c, d, t));
        mix(mix(ab, bc, t), mix(bc, cd, t), t)
    }

    /// First derivative only.
    #[inline]
    fn first_derivative(&self, t: f64) -> Point {
        let [a, b, c] = self.first;
        let u = 1.0 - t;
        let (i, j, k) = (3.0 * u * u, 6.0 * t * u, 3.0 * t * t);
        Point::new(i * a.x + j * b.x + k * c.x, i * a.y + j * b.y + k * c.y)
    }

    /// First and second derivatives.
    fn derivatives(&self, t: f64) -> (Point, Point) {
        let [p, q] = self.second;
        let u = 1.0 - t;
        let v = self.first_derivative(t);
        let (i, j) = (6.0 * u, 6.0 * t);
        let w = Point::new(i * p.x + j * q.x, i * p.y + j * q.y);
        (v, w)
    }

    fn halves(&self) -> [Self; 2] {
        let [a, b, c, d] = self.points;
        let (ab, bc, cd) = (mix(a, b, 0.5), mix(b, c, 0.5), mix(c, d, 0.5));
        let (abc, bcd) = (mix(ab, bc, 0.5), mix(bc, cd, 0.5));
        let middle = mix(abc, bcd, 0.5);
        [[a, ab, abc, middle], [middle, bcd, cd, d]].map(Self::new)
    }
}

fn halve(curve: &Curve, tolerance: f64, depth: u32, out: &mut Vec<Point>) {
    let end = curve.points[3];
    // In a step `h` a curve moves away from its chord `h² / 8` times its second derivative, at
    // most. A single segment has nowhere to move to, so it must be better than the rest.
    let most = 36.0 / 64.0 * square(curve.second[0]).max(square(curve.second[1]));
    if most <= 0.0625 * tolerance * tolerance {
        return out.push(end);
    }
    // The product of both derivatives is `18 ((1 - t)² i + t (1 - t) j + t² k)`.
    let [p, q, r] = curve.first;
    let product = [cross(p, q), cross(p, r), cross(q, r)];
    let turn = |t: f64| {
        let ([i, j, k], u) = (product, 1.0 - t);
        18.0 * (u * u * i + t * u * j + t * t * k).abs()
    };
    let bend = |t: f64| {
        let ([p, q], u) = (curve.second, 1.0 - t);
        36.0 * square(Point::new(u * p.x + t * q.x, u * p.y + t * q.y))
    };
    // Segments per unit of `t` that each part needs, times its length.
    let mut rates = [0.0; PARTS];
    let eight_tol = 8.0 * tolerance;
    let (mut turn0, mut bend0) = (turn(0.0), bend(0.0));
    for (i, rate) in rates.iter_mut().enumerate() {
        const PART: f64 = 1.0 / PARTS as f64;
        let (middle, end) = ((i as f64 + 0.5) * PART, (i + 1) as f64 * PART);
        let (turn1, bend1) = (turn(end), bend(end));
        let whole = bend0.max(bend1).sqrt();
        let most = turn0.max(turn1).max(turn(middle));
        let slowest = square(curve.first_derivative(middle)).sqrt() - whole * PART * 0.5;
        // Moving along the curve does not matter, except where it nearly stops, because it may
        // turn around.
        let across = match most < whole * slowest {
            true => most / slowest,
            false => whole,
        };
        *rate = (across / eight_tol).sqrt() * PART;
        (turn0, bend0) = (turn1, bend1);
    }
    let total: f64 = rates.iter().sum();
    if total > MAX_SEGMENTS && depth < MAX_DEPTH {
        for half in curve.halves() {
            halve(&half, tolerance, depth + 1, out);
        }
        return;
    }
    if total <= 0.5 {
        return out.push(end);
    }
    let count = total.min(MAX_SEGMENTS).ceil().max(2.0);
    let step = total / count;
    let (mut part, mut before) = (0, 0.0);
    // Where some segments end. It has to be called in order.
    let mut place = |segments: f64| {
        if segments >= count {
            return 1.0;
        }
        let target = step * segments;
        while part + 1 < PARTS && before + rates[part] < target {
            before += rates[part];
            part += 1;
        }
        let inside = ((target - before) / rates[part]).clamp(0.0, 1.0);
        (part as f64 + if inside.is_nan() { 0.0 } else { inside }) / PARTS as f64
    };
    // Between the curve and a chord there are two thirds of its height, and all the vertices but
    // two are shared.
    let share = count / (count - 1.0) / 12.0;
    let (mut last, mut t) = (0.0, place(1.0));
    for i in 1..count as usize {
        let next = place((i + 1) as f64);
        let p = curve.at(t);
        let (v, w) = curve.derivatives(t);
        let (step, speed) = (0.5 * (next - last), square(v));
        let away = share * step * step * cross(v, w) / speed;
        let limit = tolerance / speed.sqrt();
        out.push(match away.abs() <= limit {
            true => Point::new(p.x + v.y * away, p.y - v.x * away),
            false => p,
        });
        (last, t) = (t, next);
    }
    out.push(end);
}

/// The subpaths of a path without curves.
pub(crate) fn flatten_path(
    path: &Path,
    tolerance: f64,
    budget: &Budget,
) -> NovaResult<Vec<Polyline>> {
    let max_points = (budget.max_memory_bytes / 64).max(100_000);
    let mut lines = Vec::with_capacity(4);
    let mut points: Vec<Point> = Vec::with_capacity(16);
    let mut close = |points: &mut Vec<Point>, closed: bool| {
        if !points.is_empty() {
            let points = std::mem::replace(points, Vec::with_capacity(16));
            lines.push(Polyline { points, closed });
        }
    };
    let finite = |p: Point| (p.x.is_finite() && p.y.is_finite()).then_some(p);
    let mut total = 0;
    for verb in &path.verbs {
        let before = points.len();
        match *verb {
            PathVerb::MoveTo(p) => {
                close(&mut points, false);
                points.extend(finite(p));
                total += points.len();
                continue;
            }
            PathVerb::LineTo(p) => points.extend(finite(p)),
            PathVerb::CubicTo(b, c, d) => {
                if let Some(&a) = points.last() {
                    flatten([a, b, c, d], tolerance, &mut points);
                }
            }
            PathVerb::Close => {
                close(&mut points, true);
                continue;
            }
        }
        total += points.len() - before;
        if total > max_points {
            return Err(NovaError::LimitExceeded(
                "flattened path exceeds point budget".into(),
            ));
        }
    }
    close(&mut points, false);
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::path::flatten_cubic;

    const TOLERANCE: f64 = 1.0 / 64.0;

    fn noise(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 40) as f64 / (1u64 << 24) as f64
    }

    fn distance(p: Point, a: Point, b: Point) -> f64 {
        let (d, v) = (minus(b, a), minus(p, a));
        let t = (v.x * d.x + v.y * d.y) / square(d).max(1e-300);
        square(minus(p, mix(a, b, t.clamp(0.0, 1.0)))).sqrt()
    }

    fn area(points: impl Iterator<Item = Point>, start: Point) -> f64 {
        let mut last = start;
        let sum: f64 = points
            .map(|p| {
                cross(
                    minus(std::mem::replace(&mut last, p), start),
                    minus(p, start),
                )
            })
            .sum();
        sum * 0.5
    }

    #[test]
    fn segments_stay_close_to_the_curve() {
        let mut seed = 3;
        // Compared with halving each curve until its points are close enough to a chord.
        let (mut segments, mut halving) = (0, Vec::new());
        for case in 0..300 {
            let size = [2.0, 20.0, 300.0, 5000.0][case % 4];
            let mut points = [(); 4].map(|()| {
                let mut at = || noise(&mut seed) * size;
                Point::new(at(), at())
            });
            match case % 5 {
                0 => points[1] = points[0],
                1 => points[3] = points[0],
                // A quadratic one.
                2 => {
                    points[1] = mix(points[0], points[2], 2.0 / 3.0);
                    points[2] = mix(points[3], points[2], 2.0 / 3.0);
                }
                _ => {}
            }
            let curve = Curve::new(points);
            let mut out = vec![points[0]];
            flatten(points, TOLERANCE, &mut out);
            assert_eq!(out[out.len() - 1], points[3]);
            segments += out.len() - 1;
            let [a, b, c, d] = points;
            flatten_cubic(a, b, c, d, 2.0 * TOLERANCE, &mut halving);
            const SAMPLES: usize = 1000;
            let samples = (0..=SAMPLES).map(|i| curve.at(i as f64 / SAMPLES as f64));
            for p in samples.clone() {
                let segments = out.windows(2).map(|q| distance(p, q[0], q[1]));
                let away = segments.fold(f64::INFINITY, f64::min);
                assert!(away < TOLERANCE * 2.0, "case {case}: {away} {points:?}");
            }
            let error = area(out[1..].iter().copied(), points[0]) - area(samples, points[0]);
            let length: f64 = out
                .windows(2)
                .map(|p| square(minus(p[1], p[0])).sqrt())
                .sum();
            // Without moving the vertices it would be two thirds of the tolerance per pixel.
            assert!(
                error.abs() <= 0.2 * TOLERANCE * length + 5e-3,
                "case {case}: {error} in {length}"
            );
        }
        assert!(segments * 4 < halving.len() * 3, "{segments}");
    }

    #[test]
    fn extreme_curves_end() {
        let p = |x: f64, y: f64| Point::new(x, y);
        for size in [1e9, 1e150, 1e300] {
            let mut out = Vec::new();
            let curve = [p(0.0, 0.0), p(size, 0.0), p(0.0, size), p(size, size)];
            flatten(curve, TOLERANCE, &mut out);
            assert!(!out.is_empty() && out.len() < 10_000);
            assert!(out.iter().all(|p| !p.x.is_nan() && !p.y.is_nan()), "{size}");
        }
        let mut out = Vec::new();
        let curve = [p(0.0, 0.0), p(f64::NAN, 0.0), p(0.0, 1.0), p(1.0, 1.0)];
        flatten(curve, TOLERANCE, &mut out);
        assert!(out.is_empty());
        flatten([p(5.0, 5.0); 4], TOLERANCE, &mut out);
        assert_eq!(out, [p(5.0, 5.0)]);
    }

    #[test]
    fn curves_without_curvature_are_one_segment() {
        let p = |x: f64, y: f64| Point::new(x, y);
        let (a, b) = (p(3.0, 4.0), p(900.0, 512.5));
        let mut out = Vec::new();
        flatten([a, a, b, b], TOLERANCE, &mut out);
        assert_eq!(out, [b]);
        // With only one of its ends like that it may turn.
        for curve in [[a, a, p(20.0, 700.0), b], [a, p(20.0, 700.0), b, b]] {
            out.clear();
            flatten(curve, TOLERANCE, &mut out);
            assert!(out.len() > 4, "{out:?}");
        }
    }
}
