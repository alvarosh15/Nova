//! Line dash patterns (ISO 32000-1 §8.4.3.6).
//!
//! Only the dashes near the visible area are generated, whatever the length of the line, and their
//! positions come from the distance along the path, so they do not drift.

use nova_core::path::{LineCap, Polyline};
use nova_core::{NovaError, NovaResult, Point, Rect};

/// Length given to zero-length dashes, which keeps the direction of their caps.
const DOT: f64 = 1e-3;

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

    /// Dashes of some lines whose points are at most `margin` away from `visible`, measured in
    /// pixels. At least the dashes that reach that area are complete.
    pub(crate) fn apply(
        &self,
        lines: &[Polyline],
        cap: LineCap,
        visible: Rect,
        max_dashes: usize,
    ) -> NovaResult<Vec<Polyline>> {
        let mut out: Vec<Polyline> = Vec::new();
        for line in lines {
            let mut points = line.points.clone();
            if line.closed {
                points.extend(line.points.first().copied());
            }
            let length = |p: &[Point]| (p[1].x - p[0].x).hypot(p[1].y - p[0].y);
            let Some(last) = points.windows(2).rposition(|e| length(e) > 0.0) else {
                // A single point is painted if the pattern starts with a dash.
                let on = |(from, to): &(f64, f64)| *from <= self.phase && self.phase <= *to;
                if self.marks.iter().any(on) {
                    out.push(line.clone());
                }
                continue;
            };
            let mut walked = 0.0;
            // Dash that reached the end of the previous edge.
            let mut open: Option<(f64, usize)> = None;
            for (i, edge) in points.windows(2).enumerate().take(last + 1) {
                let length = length(edge);
                if length <= 0.0 || !length.is_finite() {
                    continue;
                }
                let at = |s: f64| {
                    let t = s / length;
                    Point::new(
                        edge[0].x + (edge[1].x - edge[0].x) * t,
                        edge[0].y + (edge[1].y - edge[0].y) * t,
                    )
                };
                let start = walked;
                walked += length;
                let Some((from, to)) = inside(edge[0], edge[1], visible) else {
                    open = None;
                    continue;
                };
                let (from, to) = (from * length, to * length);
                let first = ((start + from + self.phase) / self.period).floor();
                let end = ((start + to + self.phase) / self.period).floor();
                let count = (end - first + 1.0) * self.marks.len() as f64;
                if count.is_nan() || count + out.len() as f64 > max_dashes as f64 {
                    return Err(NovaError::LimitExceeded(
                        "stroke with too many dashes".into(),
                    ));
                }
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
                                out.push(Polyline {
                                    points: vec![at(a), at(a + DOT)],
                                    closed: false,
                                });
                            }
                            continue;
                        }
                        let (from, to) = (a.max(0.0), b.min(length));
                        if from >= to {
                            continue;
                        }
                        let key = (first + k as f64, j);
                        match out.last_mut() {
                            Some(dash) if from == 0.0 && open == Some(key) => {
                                dash.points.push(at(to));
                            }
                            _ => out.push(Polyline {
                                points: vec![at(from), at(to)],
                                closed: false,
                            }),
                        }
                        if b > length {
                            still_open = Some(key);
                        }
                    }
                }
                open = still_open;
            }
        }
        Ok(out)
    }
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
