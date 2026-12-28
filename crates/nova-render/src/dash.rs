//! Line dash patterns (ISO 32000-1 §8.4.3.6).
//!
//! Only the dashes near the visible area are generated, whatever the length of the line, and their
//! positions come from the distance along the path, so they do not drift.

use nova_core::path::LineCap;
use nova_core::{NovaError, NovaResult, Point, Rect};

/// Length given to zero-length dashes, which keeps the direction of their caps.
const DOT: f64 = 1e-3;

/// Point of a line.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Vertex {
    pub(crate) at: Point,
    pub(crate) kind: Kind,
}

/// What there is at a point of a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// End of a segment, where there may be a join.
    Corner,
    /// Inner point of a curve, where the line has no join.
    Smooth,
    /// The same, so close to the previous point that it only tells how the curve leaves it.
    Leaving,
    /// The same, but it tells how the curve arrives at the next one.
    Arriving,
}

impl Vertex {
    pub(crate) const fn new(at: Point) -> Self {
        Self {
            at,
            kind: Kind::Corner,
        }
    }
}

/// Dash pattern with an even number of entries and a positive period.
pub(crate) struct Dashes {
    /// Start and end of each dash within the period.
    marks: Vec<(f64, f64)>,
    period: f64,
    phase: f64,
}

impl Dashes {
    /// `None` for solid lines, which includes invalid patterns.
    pub(crate) fn new(array: &[f64], phase: f64) -> Option<Self> {
        if array.iter().any(|d| !d.is_finite() || *d < 0.0) {
            return None;
        }
        // An odd number of entries alternates its meaning in each repetition.
        let repeats = 1 + array.len() % 2;
        let entries = array.len() * repeats;
        let mut marks = Vec::with_capacity(entries / 2 + 1);
        let mut at = 0.0;
        for (i, length) in array.iter().cycle().take(entries).enumerate() {
            if i % 2 == 0 {
                marks.push((at, at + length));
            }
            at += length;
        }
        let phase = phase.rem_euclid(at);
        (at > 0.0 && at.is_finite() && phase.is_finite()).then_some(Self {
            marks,
            period: at,
            phase,
        })
    }

    pub(crate) fn period(&self) -> f64 {
        self.period
    }

    /// Dashes in a period.
    pub(crate) fn count(&self) -> usize {
        self.marks.len()
    }

    /// Another pattern with this period that paints the same fraction of a line without caps, with a
    /// single dash.
    pub(crate) fn stretched(&self, period: f64) -> Self {
        let dashes: f64 = self.marks.iter().map(|m| m.1 - m.0).sum();
        Self {
            marks: vec![(0.0, dashes / self.period * period)],
            period,
            phase: self.phase / self.period * period,
        }
    }

    /// Most that any piece of a line, wherever it starts and ends, can be painted more or less than
    /// the average, as a length, if dashes have no caps. The difference grows by `1 - f` along
    /// dashes and falls by `f` along gaps, where `f` is the part of the period that dashes take, so
    /// it stays between two values that are no more than `f (1 - f)` periods apart.
    pub(crate) fn unevenness(&self) -> f64 {
        let dashes: f64 = self.marks.iter().map(|m| m.1 - m.0).sum();
        dashes * (1.0 - dashes / self.period).max(0.0)
    }

    /// Fraction of a long line that is painted, averaged across its width, when half of it is
    /// `half` and each dash ends in the given caps.
    pub(crate) fn painted_fraction(&self, cap: LineCap, half: f64) -> f64 {
        let ends = self.marks.iter().map(|m| m.1);
        let starts = self.marks.iter().skip(1).map(|m| m.0);
        let gaps = ends
            .zip(starts.chain([self.period + self.marks[0].0]))
            .map(|(end, start)| start - end);
        let left: f64 = match cap {
            LineCap::Butt => gaps.sum(),
            // Dashes grow by half the width at each end.
            LineCap::Square => gaps.map(|g| (g - 2.0 * half).max(0.0)).sum(),
            LineCap::Round => gaps.map(|g| round_gap(g, half)).sum(),
        };
        (1.0 - left / self.period).clamp(0.0, 1.0)
    }

    /// Calls `emit` with each dash of a line whose points are at most `margin` away from
    /// `visible`, measured in pixels, and whether it is closed. At least the dashes that reach that
    /// area are complete. `left` is the number of dashes that may still be tried.
    pub(crate) fn split(
        &self,
        line: &[Vertex],
        closed: bool,
        cap: LineCap,
        visible: Rect,
        left: &mut usize,
        mut emit: impl FnMut(&[Vertex], bool) -> NovaResult<()>,
    ) -> NovaResult<()> {
        let mut points = line.to_vec();
        if closed {
            points.extend(line.first().copied());
        }
        let length = |p: &[Vertex]| (p[1].at.x - p[0].at.x).hypot(p[1].at.y - p[0].at.y);
        let Some(last) = points.windows(2).rposition(|e| length(e) > 0.0) else {
            // A single point is painted if the pattern starts with a dash.
            let on = |(from, to): &(f64, f64)| *from <= self.phase && self.phase <= *to;
            if self.marks.iter().any(on) {
                emit(line, closed)?;
            }
            return Ok(());
        };
        let mut walked = 0.0;
        // Dash that reached the end of the previous edge, and its points so far.
        let mut open: Option<(f64, usize)> = None;
        let mut dash: Vec<Vertex> = Vec::new();
        for (i, edge) in points.windows(2).enumerate().take(last + 1) {
            let length = length(edge);
            if length <= 0.0 || !length.is_finite() {
                continue;
            }
            let (p, q) = (edge[0].at, edge[1].at);
            let at = |s: f64| {
                let t = s / length;
                Vertex::new(Point::new(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t))
            };
            let start = walked;
            walked += length;
            let Some((from, to)) = inside(p, q, visible) else {
                open = None;
                continue;
            };
            let (from, to) = (from * length, to * length);
            let first = ((start + from + self.phase) / self.period).floor();
            let end = ((start + to + self.phase) / self.period).floor();
            let count = (end - first + 1.0) * self.marks.len() as f64;
            if count.is_nan() || count > *left as f64 {
                return Err(NovaError::LimitExceeded(
                    "stroke with too many dashes".into(),
                ));
            }
            *left -= count as usize;
            let mut still_open = None;
            for k in 0..(end - first + 1.0) as usize {
                // Position of the period along the edge.
                let base = (first + k as f64) * self.period - self.phase - start;
                for (j, mark) in self.marks.iter().enumerate() {
                    let (a, b) = (base + mark.0, base + mark.1);
                    if a == b {
                        // Shared vertices belong to the edge that starts there.
                        let within = a >= 0.0 && (a < length || (i == last && a <= length));
                        if within && cap != LineCap::Butt {
                            emit(&[at(a), at(a + DOT)], false)?;
                        }
                        continue;
                    }
                    let (from, to) = (a.max(0.0), b.min(length));
                    if from >= to {
                        continue;
                    }
                    let key = (first + k as f64, j);
                    // A dash that goes on turns at the end of the edge.
                    let to = if b > length { edge[1] } else { at(to) };
                    if from == 0.0 && open == Some(key) {
                        dash.push(to);
                    } else {
                        if dash.len() > 1 {
                            emit(&dash, false)?;
                        }
                        dash.clear();
                        dash.extend([at(from), to]);
                    }
                    if b > length {
                        still_open = Some(key);
                    }
                }
            }
            open = still_open;
        }
        if dash.len() > 1 {
            emit(&dash, false)?;
        }
        Ok(())
    }
}

/// Average across the line of a gap of length `g` that two round caps of radius `r` reduce.
fn round_gap(g: f64, r: f64) -> f64 {
    if r <= 0.0 {
        return g;
    }
    // Where the caps do not meet, at a distance `v` from the axis, `g - 2 √(r² - v²)` is left.
    let from = (r * r - 0.25 * g * g).max(0.0).sqrt();
    // Integral of `√(r² - v²)` between `from` and `r`.
    let chord = (r * r - from * from).max(0.0).sqrt();
    let segment = 0.5 * (r * r * (from / r).clamp(0.0, 1.0).acos() - from * chord);
    ((g * (r - from) - 2.0 * segment) / r).max(0.0)
}

/// Part of the segment from `a` to `b` inside a rectangle, as fractions of its length.
fn inside(a: Point, b: Point, r: Rect) -> Option<(f64, f64)> {
    let (mut from, mut to) = (0.0f64, 1.0f64);
    for (p, q, lo, hi) in [(a.x, b.x, r.x0, r.x1), (a.y, b.y, r.y0, r.y1)] {
        let d = q - p;
        if d == 0.0 {
            if p < lo || p > hi {
                return None;
            }
            continue;
        }
        let (t0, t1) = ((lo - p) / d, (hi - p) / d);
        from = from.max(t0.min(t1));
        to = to.min(t0.max(t1));
    }
    (from <= to).then_some((from, to))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::path::Polyline;

    impl Dashes {
        fn apply(
            &self,
            lines: &[Polyline],
            cap: LineCap,
            visible: Rect,
            mut max: usize,
        ) -> NovaResult<Vec<Polyline>> {
            let mut out = Vec::new();
            for l in lines {
                let line: Vec<Vertex> = l.points.iter().map(|p| Vertex::new(*p)).collect();
                let emit = |points: &[Vertex], closed| {
                    let points = points.iter().map(|v| v.at).collect();
                    out.push(Polyline { points, closed });
                    Ok(())
                };
                self.split(&line, l.closed, cap, visible, &mut max, emit)?;
            }
            Ok(out)
        }
    }

    const EVERYWHERE: Rect = Rect {
        x0: -1e9,
        y0: -1e9,
        x1: 1e9,
        y1: 1e9,
    };

    fn line(points: &[(f64, f64)]) -> Vec<Polyline> {
        vec![Polyline {
            points: points.iter().map(|p| Point::new(p.0, p.1)).collect(),
            closed: false,
        }]
    }

    fn spans(dashes: &[Polyline]) -> Vec<(f64, f64)> {
        let round = |v: f64| (v * 100.0).round() / 100.0;
        let span = |d: &Polyline| (round(d.points[0].x), round(d.points[d.points.len() - 1].x));
        dashes.iter().map(span).collect()
    }

    #[test]
    fn unevenness_bounds_any_piece_of_a_line() {
        for array in [vec![1.0, 3.0], vec![0.2, 0.1, 2.0, 0.7], vec![5.0, 0.01]] {
            let dashes = Dashes::new(&array, 0.0).unwrap();
            let period: f64 = array.iter().sum();
            let part = array.iter().step_by(2).sum::<f64>() / period;
            // Paint from the start of the pattern up to each point, minus the average.
            let excess = |x: f64| {
                let (mut from, mut paint) = (0.0, 0.0);
                for pair in array.chunks(2) {
                    paint += (x - from).clamp(0.0, pair[0]);
                    from += pair[0] + pair[1];
                }
                paint - part * x
            };
            let values: Vec<f64> = (0..=1000)
                .map(|i| excess(f64::from(i) * period / 1000.0))
                .collect();
            let max = values.iter().copied().fold(f64::MIN, f64::max);
            let min = values.iter().copied().fold(f64::MAX, f64::min);
            let bound = dashes.unevenness();
            assert!(max - min <= bound + 1e-9, "{array:?}: {max} {min} {bound}");
        }
    }

    #[test]
    fn examples_of_table_56() {
        let l = line(&[(0.0, 0.0), (10.0, 0.0)]);
        let run = |array: &[f64], phase| {
            let dashes = Dashes::new(array, phase).unwrap();
            spans(&dashes.apply(&l, LineCap::Butt, EVERYWHERE, 100).unwrap())
        };
        assert_eq!(run(&[3.0], 0.0), [(0.0, 3.0), (6.0, 9.0)]);
        assert_eq!(run(&[2.0], 1.0), [(0.0, 1.0), (3.0, 5.0), (7.0, 9.0)]);
        assert_eq!(
            run(&[2.0, 1.0], 0.0),
            [(0.0, 2.0), (3.0, 5.0), (6.0, 8.0), (9.0, 10.0)]
        );
        assert_eq!(run(&[3.0, 5.0], 6.0), [(2.0, 5.0)]);
        assert_eq!(
            run(&[2.0, 3.0], 11.0),
            [(0.0, 1.0), (4.0, 6.0), (9.0, 10.0)]
        );
        assert!(Dashes::new(&[], 0.0).is_none());
        assert!(Dashes::new(&[0.0, 0.0], 0.0).is_none());
        assert!(Dashes::new(&[-1.0, 2.0], 0.0).is_none());
    }

    #[test]
    fn dots_include_the_one_at_the_start() {
        let dots = Dashes::new(&[0.0, 5.0], 0.0).unwrap();
        let l = line(&[(0.0, 0.0), (7.0, 0.0), (12.0, 0.0)]);
        let run = |cap| dots.apply(&l, cap, EVERYWHERE, 100).unwrap();
        assert_eq!(
            spans(&run(LineCap::Round)),
            [(0.0, 0.0), (5.0, 5.0), (10.0, 10.0)]
        );
        assert!(run(LineCap::Butt).is_empty());
    }

    #[test]
    fn dashes_turn_corners_in_one_piece() {
        let dashes = Dashes::new(&[4.0, 1.0], 0.0).unwrap();
        let l = line(&[(0.0, 0.0), (7.0, 0.0), (7.0, 20.0)]);
        let out = dashes.apply(&l, LineCap::Butt, EVERYWHERE, 100).unwrap();
        assert_eq!(out[1].points.len(), 3);
        assert_eq!(out[1].points[1].x, 7.0);
        assert_eq!(out[1].points[2].y, 2.0);
    }

    #[test]
    fn endless_lines_only_cost_what_is_visible() {
        let dashes = Dashes::new(&[5.0, 5.0], 0.0).unwrap();
        let l = line(&[(-1e12, 0.0), (1e12, 0.0)]);
        let window = Rect::new(0.0, -5.0, 100.0, 5.0);
        let out = dashes.apply(&l, LineCap::Butt, window, 100).unwrap();
        assert!((10..=12).contains(&out.len()));
        assert_eq!(spans(&out)[1], (10.0, 15.0));
        assert!(dashes.apply(&l, LineCap::Butt, EVERYWHERE, 100).is_err());
    }
}
