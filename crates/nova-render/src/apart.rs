//! Strokes painted one after another that do not overlap.
//!
//! Each object is composited over the previous ones as if its position inside a pixel had nothing
//! to do with theirs: what covers half of the pixel hides half of everything below. If two shapes
//! lie side by side that is wrong, since together they leave nothing of the pixel, and a seam of the
//! background shows between them. The coverages of shapes that do not overlap add up.
//!
//! This is only done with consecutive straight strokes of the same colour in the `Normal` blend
//! mode, and only if a line separates each one from the others: see [`Row`]. The amounts painted may
//! differ, as in lines with dashes of different lengths, too fine to be seen.

use nova_core::path::{LineCap, PathVerb, StrokeStyle};
use nova_core::{Matrix, Point};
use std::collections::BTreeMap;

/// Units in a pixel of the positions that are compared.
const UNITS: f64 = (1u64 << 24) as f64;
/// Farthest position, in pixels.
const FARTHEST: f64 = (1u64 << 32) as f64;
/// Neighbours that share an edge overlap a little because of the decimals that they are written
/// with. It is accepted up to this fraction of the narrowest of both, and up to this number of
/// units, which are the 2048th part of a pixel.
///
/// That bounds the sum of all the overlaps in a pixel, however many strokes there are. Those of the
/// strokes that lie inside add up to the 1024th part of their widths, which is the 1024th part of
/// the pixel, and there is one more at each side: the 512th part of the pixel in total, which is
/// half a level out of 255.
const NARROWEST: i64 = 1024;
const MAX_OVERLAP: i64 = 1 << 13;

/// Vertices in device space of a rectangle that contains a stroke, the first two along one of the
/// sides of the line. `None` if the path is not a single segment.
pub(crate) fn hull(verbs: &[PathVerb], style: &StrokeStyle, matrix: Matrix) -> Option<[Point; 4]> {
    let [PathVerb::MoveTo(a), PathVerb::LineTo(b)] = *verbs else {
        return None;
    };
    let half = style.line_width * 0.5;
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let length = dx.hypot(dy);
    // The width of the thinnest line does not depend on the matrix.
    if !(half > 0.0 && length > 0.0 && half.is_finite() && length.is_finite()) {
        return None;
    }
    let (ux, uy) = (dx / length * half, dy / length * half);
    let cap = match style.line_cap {
        LineCap::Butt => 0.0,
        LineCap::Round | LineCap::Square => 1.0,
    };
    let corner = |p: Point, along: f64, side: f64| {
        let (x, y) = (ux * along - uy * side, uy * along + ux * side);
        matrix.transform_point(Point::new(p.x + x, p.y + y))
    };
    Some([
        corner(a, -cap, 1.0),
        corner(b, cap, 1.0),
        corner(b, cap, -1.0),
        corner(a, -cap, -1.0),
    ])
}

/// How a stroke follows the previous object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// It is not known to be apart from the previous ones, but the next ones could be from it.
    First,
    /// It does not overlap any of the row.
    Next,
}

/// Strokes that do not overlap, because their projections on an axis do not. There are as many as
/// a batch takes, at most.
#[derive(Default)]
pub(crate) struct Row {
    rgb: [f32; 3],
    /// Perpendicular to the first stroke.
    axis: (f64, f64),
    first: (i64, i64),
    /// Where the projection of each stroke starts and ends, if there are several.
    strips: BTreeMap<i64, i64>,
    is_open: bool,
}

impl Row {
    /// What comes next does not belong to the row.
    pub(crate) fn close(&mut self) {
        self.is_open = false;
    }

    /// Adds a stroke, or starts again with it if it cannot be added.
    pub(crate) fn add(&mut self, hull: [Point; 4], rgb: [f32; 3]) -> Option<Step> {
        if self.is_open
            && self.rgb == rgb
            && let Some(strip) = project(hull, self.axis)
            && self.insert(strip)
        {
            return Some(Step::Next);
        }
        self.is_open = false;
        let (dx, dy) = (hull[1].x - hull[0].x, hull[1].y - hull[0].y);
        let length = dx.hypot(dy);
        if !(length > 0.0 && length.is_finite()) {
            return None;
        }
        self.axis = (-dy / length, dx / length);
        self.first = project(hull, self.axis)?;
        self.rgb = rgb;
        self.strips.clear();
        self.is_open = true;
        Some(Step::First)
    }

    /// Returns whether the strip is apart from the others.
    fn insert(&mut self, strip: (i64, i64)) -> bool {
        if self.strips.is_empty() {
            let (first, second) = (self.first.min(strip), self.first.max(strip));
            if !are_apart(first, second) {
                return false;
            }
            self.strips.extend([first, second]);
            return true;
        }
        let below = self.strips.range(..=strip.0).next_back();
        let above = self.strips.range(strip.0..).next();
        let is_apart = below.is_none_or(|s| are_apart((*s.0, *s.1), strip))
            && above.is_none_or(|s| are_apart(strip, (*s.0, *s.1)));
        if is_apart {
            self.strips.insert(strip.0, strip.1);
        }
        is_apart
    }
}

/// Whether `b`, which does not start before `a`, does not start before the end of `a` either, or
/// nearly so.
fn are_apart(a: (i64, i64), b: (i64, i64)) -> bool {
    let narrowest = (a.1 - a.0).min(b.1 - b.0);
    a.1 - b.0 <= MAX_OVERLAP.min(narrowest / NARROWEST)
}

/// Smallest interval that contains the projection of a shape, if it is not too far.
fn project(hull: [Point; 4], (x, y): (f64, f64)) -> Option<(i64, i64)> {
    let at = hull.map(|p| p.x * x + p.y * y);
    let from = at.into_iter().fold(f64::INFINITY, f64::min);
    let to = at.into_iter().fold(f64::NEG_INFINITY, f64::max);
    let is_near = at.iter().all(|v| v.abs() < FARTHEST);
    is_near.then(|| ((from * UNITS).floor() as i64, (to * UNITS).ceil() as i64))
}

/// Amount of paint that a row of strokes has left in each pixel of a band.
#[derive(Default)]
pub(crate) struct Sums {
    values: Vec<f32>,
    touched: Vec<u32>,
}

impl Sums {
    /// Forgets everything, for a band of `pixels`.
    pub(crate) fn reset(&mut self, pixels: usize) {
        if self.values.len() < pixels {
            self.values.resize(pixels, 0.0);
        }
        for i in self.touched.drain(..) {
            self.values[i as usize] = 0.0;
        }
    }

    /// Adds a stroke that covers a fraction `cover` of a pixel and paints it with `alpha`. Returns
    /// the fraction that it covers of what the previous ones have left.
    ///
    /// The backdrop must keep `1 - sum - cover * alpha`, and `1 - sum` is what it has now.
    pub(crate) fn add(&mut self, pixel: usize, cover: f32, alpha: f32) -> f32 {
        let sum = &mut self.values[pixel];
        if *sum == 0.0 {
            self.touched.push(pixel as u32);
        }
        let left = 1.0 - *sum;
        *sum += cover * alpha;
        if left > cover { cover / left } else { 1.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INK: [f32; 3] = [0.0; 3];

    fn style(line_width: f64) -> StrokeStyle {
        StrokeStyle {
            line_width,
            ..StrokeStyle::default()
        }
    }

    fn line(a: (f64, f64), b: (f64, f64), width: f64) -> [Point; 4] {
        let verbs = [
            PathVerb::MoveTo(Point::new(a.0, a.1)),
            PathVerb::LineTo(Point::new(b.0, b.1)),
        ];
        hull(&verbs, &style(width), Matrix::IDENTITY).unwrap()
    }

    fn level(y: f64, width: f64) -> [Point; 4] {
        line((0.0, y), (100.0, y), width)
    }

    #[test]
    fn strokes_side_by_side_form_a_row_in_any_order() {
        let mut row = Row::default();
        assert_eq!(row.add(level(5.0, 1.0), INK), Some(Step::First));
        for y in [7.0, 6.0, 1.0, 4.0, 20.0, 3.0, 2.0] {
            assert_eq!(row.add(level(y, 1.0), INK), Some(Step::Next), "at {y}");
        }
        // It would lie over two of them, over one, and inside one.
        for (y, width) in [(5.5, 1.0), (8.0, 1.5), (20.0, 0.1)] {
            let mut row = Row::default();
            for y in [5.0, 6.0, 7.0, 20.0] {
                row.add(level(y, 1.0), INK);
            }
            assert_eq!(row.add(level(y, width), INK), Some(Step::First), "at {y}");
            // What it starts is a row of its own.
            assert_eq!(row.add(level(6.75, 0.5), INK), Some(Step::Next));
        }
    }

    #[test]
    fn rows_end_when_something_changes() {
        let mut row = Row::default();
        row.add(level(1.0, 1.0), INK);
        let other = [0.5, 0.0, 0.0];
        assert_eq!(row.add(level(2.0, 1.0), other), Some(Step::First));
        assert_eq!(row.add(level(3.0, 1.0), other), Some(Step::Next));
        row.close();
        assert_eq!(row.add(level(4.0, 1.0), other), Some(Step::First));
        // Strokes in other directions cannot be told apart across this one.
        assert_eq!(
            row.add(line((50.0, 0.0), (50.0, 50.0), 1.0), other),
            Some(Step::First)
        );
    }

    #[test]
    fn overlaps_of_the_last_decimals_do_not_count() {
        let mut row = Row::default();
        row.add(level(1.0, 1.0), INK);
        assert_eq!(row.add(level(2.0 - 4e-4, 1.0), INK), Some(Step::Next));
        assert_eq!(row.add(level(3.0 - 1e-3, 1.0), INK), Some(Step::First));
        // They are relative to the width: a thousand of these would hide each other.
        let mut row = Row::default();
        row.add(level(1.0, 1e-3), INK);
        assert_eq!(row.add(level(1.0 + 5e-4, 1e-3), INK), Some(Step::First));
        assert_eq!(row.add(level(1.0 + 5e-4, 1e-3), INK), Some(Step::First));
    }

    #[test]
    fn overlaps_do_not_add_up_to_anything_visible() {
        // Each stroke overlaps the previous one as much as it can.
        for width in [2.0, 1.0, 0.3, 0.01, 1e-3] {
            let mut row = Row::default();
            let (mut y, mut strips) = (1.0, Vec::new());
            row.add(level(y, width), INK);
            while y < 5.0 {
                let place = |overlap: f64| y + width * (1.0 - overlap);
                let tries = (0..200).rev().map(|i| place(f64::from(i) * 1e-5));
                let next = { tries }.find(|y| {
                    let mut other = Row::default();
                    other.add(level(place(1.0), width), INK);
                    other.add(level(*y, width), INK) == Some(Step::Next)
                });
                y = next.expect("strokes side by side form a row");
                assert_eq!(row.add(level(y, width), INK), Some(Step::Next));
                strips.push(y);
            }
            // The sum of what the strokes cover of any pixel is that of the pixel, or nearly so.
            for pixel in 0..40 {
                let from = 1.5 + f64::from(pixel) * 0.05;
                let cover = |y: &f64| {
                    let (a, b) = (y - width * 0.5, y + width * 0.5);
                    (b.min(from + 1.0) - a.max(from)).max(0.0)
                };
                let sum: f64 = strips.iter().map(cover).sum();
                assert!(sum < 1.0 + 1.0 / 510.0, "{sum} with a width of {width}");
            }
        }
    }

    #[test]
    fn hulls_contain_the_stroke() {
        let verbs = [
            PathVerb::MoveTo(Point::new(1.0, 2.0)),
            PathVerb::LineTo(Point::new(5.0, 2.0)),
        ];
        let turn = Matrix::new(0.0, 2.0, -2.0, 0.0, 10.0, 0.0);
        let square = StrokeStyle {
            line_cap: LineCap::Square,
            ..style(2.0)
        };
        let found = hull(&verbs, &square, turn).unwrap();
        let (xs, ys) = (found.map(|p| p.x), found.map(|p| p.y));
        let ends = |v: [f64; 4]| {
            (
                v.into_iter().fold(f64::MAX, f64::min),
                v.into_iter().fold(f64::MIN, f64::max),
            )
        };
        assert_eq!((ends(xs), ends(ys)), ((4.0, 8.0), (0.0, 12.0)));

        // Points, lines without width and other paths are left alone.
        assert!(hull(&verbs, &style(0.0), turn).is_none());
        assert!(hull(&verbs, &style(f64::INFINITY), turn).is_none());
        assert!(hull(&[verbs[0], verbs[0]], &style(1.0), turn).is_none());
        let point = [verbs[0], PathVerb::LineTo(Point::new(1.0, 2.0))];
        assert!(hull(&point, &style(1.0), turn).is_none());
        assert!(hull(&verbs[..1], &style(1.0), turn).is_none());
    }

    #[test]
    fn absurd_coordinates_do_not_form_rows() {
        let mut row = Row::default();
        for v in [f64::NAN, f64::INFINITY, 1e300, 1e10] {
            let far = [
                Point::new(0.0, v),
                Point::new(1.0, v),
                Point::new(1.0, -v),
                Point::new(0.0, -v),
            ];
            assert_eq!(row.add(far, INK), None, "with {v}");
            assert_eq!(row.add(level(1.0, 1.0), INK), Some(Step::First));
        }
        row.close();
        let flat = Matrix::new(0.0, 0.0, 0.0, 0.0, 3.0, 3.0);
        let verbs = [
            PathVerb::MoveTo(Point::new(0.0, 0.0)),
            PathVerb::LineTo(Point::new(5.0, 0.0)),
        ];
        assert_eq!(row.add(hull(&verbs, &style(1.0), flat).unwrap(), INK), None);
    }

    #[test]
    fn coverages_add_up_to_the_whole_pixel() {
        let mut sums = Sums::default();
        sums.reset(4);
        // What is left of the backdrop after compositing each one over the previous ones.
        let mut left = 1.0f32;
        for (cover, alpha) in [(0.25, 1.0), (0.5, 0.5), (0.125, 1.0), (0.125, 0.0)] {
            left *= 1.0 - sums.add(2, cover, alpha) * alpha;
        }
        assert!((left - (1.0 - 0.25 - 0.25 - 0.125)).abs() < 1e-6);
        // The pixel is full: the rest are rounding errors.
        assert_eq!(sums.add(1, 1.0, 1.0), 1.0);
        assert_eq!(sums.add(1, 1e-7, 1.0), 1.0);
        sums.reset(4);
        assert_eq!(sums.add(2, 0.5, 1.0), 0.5);
        assert_eq!(sums.add(1, 0.5, 1.0), 0.5);
    }
}
