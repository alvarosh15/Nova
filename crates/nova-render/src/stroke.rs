//! Outlines of strokes (ISO 32000-1 §8.4.3), as polygons whose union is the stroke.
//!
//! Consecutive segments share one polygon, a ribbon, as long as the result is the same as the union
//! of one rectangle and one join per segment. Curves become a few long polygons that way, instead
//! of hundreds of small ones that overlap at every joint.

use crate::dash::{Dashes, Vertex};
use crate::pattern::{corners, extent};
use crate::shape::Polygons;
use crate::tally::Strips;
use nova_core::path::{LineCap, LineJoin, PathVerb, StrokeStyle, flatten_cubic};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use std::f64::consts::{FRAC_PI_4, PI, TAU};

/// Largest distance in pixels between a curve and the segments that replace it.
const TOLERANCE: f64 = 1.0 / 30.0;
/// Dashes of one stroke.
const MAX_DASHES: usize = 4_000_000;
/// Dash patterns with a shorter period, in pixels, are painted as their average. A period cut by
/// the edge of a pixel changes its coverage by less than half a level out of 255.
const BLURRED_PERIOD: f64 = 1.0 / 512.0;
/// Segments of a ribbon. Short ribbons are easier to discard when they are out of sight.
const MAX_RIBBON: usize = 64;

/// Working memory, reused from one stroke to the next.
#[derive(Default)]
pub(crate) struct Scratch {
    line: Vec<Vertex>,
    curve: Vec<Point>,
    points: Vec<Vertex>,
    ribbon: Ribbon,
    device: Vec<Point>,
}

/// Adds to `out` the device-space polygons of a stroke, all with the same orientation. Returns the
/// fraction of that area that is painted, which is 1 except for extremely fine dash patterns.
///
/// Dashes that cannot reach `visible`, in device space, may be missing. `apart` receives boxes such
/// that, if they do not overlap, no point is inside more than one polygon, nor twice in the same.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stroke(
    verbs: &[PathVerb],
    style: &StrokeStyle,
    ctm: Matrix,
    visible: Rect,
    budget: &Budget,
    scratch: &mut Scratch,
    out: &mut impl Polygons,
    apart: Option<&mut Strips>,
) -> NovaResult<f64> {
    let scale = ctm.a.hypot(ctm.b).max(ctm.c.hypot(ctm.d));
    if scale <= 0.0 || !scale.is_finite() {
        return Ok(1.0);
    }
    // Lengths are measured in a uniformly scaled user space where one unit is about one pixel, so
    // the precision of curves and joins does not depend on the magnitude of the coordinates.
    let to_device = Matrix {
        a: ctm.a / scale,
        b: ctm.b / scale,
        c: ctm.c / scale,
        d: ctm.d / scale,
        ..ctm
    };
    // Zero stands for the thinnest line of the device: one pixel (§8.4.3.2).
    let hairline = style.line_width <= 0.0;
    let width = if hairline {
        1.0
    } else {
        style.line_width * scale
    };
    if !width.is_finite() {
        return Ok(1.0);
    }
    let array: Vec<f64> = style.dash_array.iter().map(|d| d * scale).collect();
    let mut dashes = Dashes::new(&array, style.dash_phase * scale);
    let mut painted = 1.0;
    let mut seen = extent(&corners(visible));
    if let Some(pattern) = &dashes {
        let Some(from_device) = to_device.invert() else {
            return Ok(1.0);
        };
        // Joins stick out up to the miter limit, caps and round joins half the width.
        let margin = width * style.miter_limit.max(2.0) + 2.0;
        seen = extent(&corners(visible).map(|p| from_device.transform_point(p)));
        seen = Rect {
            x0: seen.x0 - margin,
            y0: seen.y0 - margin,
            x1: seen.x1 + margin,
            y1: seen.y1 + margin,
        };
        if pattern.period() <= BLURRED_PERIOD {
            painted = pattern.painted_fraction(style.line_cap, width * 0.5);
            dashes = None;
        }
    }
    let blurred = painted < 1.0 || (dashes.is_none() && !array.is_empty());
    let Scratch {
        line,
        curve,
        points,
        ribbon,
        device,
    } = scratch;
    line.clear();
    let mut stroker = Stroker {
        out,
        half: width * 0.5,
        cap: style.line_cap,
        join: style.line_join,
        miter_limit: style.miter_limit.max(1.0),
        // One pixel wide in any direction, even if the matrix distorts.
        before: if hairline {
            to_device
        } else {
            Matrix::IDENTITY
        },
        after: if hairline {
            Matrix::IDENTITY
        } else {
            to_device
        },
        points,
        ribbon,
        device,
        apart,
    };
    let max_points = budget.max_memory_bytes / 256;
    let mut left = MAX_DASHES;
    let mut subpath = |line: &[Vertex], closed: bool| -> NovaResult<()> {
        match &dashes {
            // Every dash ends in caps, also where a closed subpath starts.
            None if blurred && closed && line.len() > 1 => {
                let mut open = line.to_vec();
                open.push(line[0]);
                stroker.line(&open, false)
            }
            None => stroker.line(line, closed),
            Some(dashes) => {
                let emit = |dash: &[Vertex], closed| stroker.line(dash, closed);
                dashes.split(line, closed, style.line_cap, seen, &mut left, emit)
            }
        }
    };
    let place = |p: Point| Point::new(p.x * scale, p.y * scale);
    let finite = |p: Point| (p.x.is_finite() && p.y.is_finite()).then_some(Vertex::new(p));
    for (i, verb) in verbs.iter().enumerate() {
        match *verb {
            PathVerb::MoveTo(p) => {
                if !line.is_empty() {
                    subpath(line, false)?;
                    line.clear();
                }
                // An `m` without segments leaves no marks, unlike a closed point (§8.5.3.2).
                if !matches!(verbs.get(i + 1), None | Some(PathVerb::MoveTo(_))) {
                    line.extend(finite(place(p)));
                }
            }
            PathVerb::LineTo(p) => line.extend(finite(place(p))),
            PathVerb::CubicTo(b, c, d) => {
                if let Some(a) = line.last() {
                    let points = [a.at, place(b), place(c), place(d)];
                    curve.clear();
                    flatten_curve(points, width * 0.5, curve);
                    let last = curve.len().saturating_sub(1);
                    line.extend(curve.iter().enumerate().map(|(i, p)| Vertex {
                        at: *p,
                        smooth: i < last,
                    }));
                }
            }
            PathVerb::Close => {
                if !line.is_empty() {
                    subpath(line, true)?;
                    line.clear();
                }
            }
        }
        if line.len() > max_points {
            return Err(NovaError::LimitExceeded(
                "flattened path exceeds point budget".into(),
            ));
        }
    }
    if !line.is_empty() {
        subpath(line, false)?;
    }
    Ok(painted)
}

/// Replaces a curve by segments, without its first point, for a line that is `half` wide at each
/// side. The first and last segments follow the tangents, which caps and joins depend on.
fn flatten_curve(curve: [Point; 4], half: f64, out: &mut Vec<Point>) {
    /// Length of the pieces that follow the tangents where the chords are not good enough.
    const STUB: f64 = 1e-3;
    let [a, b, c, d] = curve;
    let stub = |from: Point, controls: [Point; 3], next: Point| {
        let direction = |p: Point| {
            let (dx, dy) = (p.x - from.x, p.y - from.y);
            let length = dx.hypot(dy);
            (length > 4.0 * STUB).then(|| Point::new(dx / length, dy / length))
        };
        let tangent = controls.into_iter().find_map(direction)?;
        let chord = direction(next)?;
        let off = cross(tangent, chord).abs() * half > TOLERANCE * 0.5;
        off.then(|| along(from, tangent, STUB))
    };
    flatten_cubic(a, b, c, d, TOLERANCE, out);
    let Some(&first) = out.first() else {
        return;
    };
    let before = out.len().checked_sub(2).map_or(a, |i| out[i]);
    if let Some(p) = stub(d, [c, b, a], before) {
        out.insert(out.len() - 1, p);
    }
    if let Some(p) = stub(a, [b, c, d], first) {
        out.insert(0, p);
    }
}

fn dot(a: Point, b: Point) -> f64 {
    a.x * b.x + a.y * b.y
}

fn cross(a: Point, b: Point) -> f64 {
    a.x * b.y - a.y * b.x
}

/// `p + v * k`.
fn along(p: Point, v: Point, k: f64) -> Point {
    Point::new(p.x + v.x * k, p.y + v.y * k)
}

fn negated(v: Point) -> Point {
    Point::new(-v.x, -v.y)
}

/// Unit vector 90 degrees to the left.
fn normal(d: Point) -> Point {
    Point::new(-d.y, d.x)
}

/// Polygon being built: its right side forward and its left side to be walked backwards.
#[derive(Default)]
struct Ribbon {
    right: Vec<Point>,
    left: Vec<Point>,
    segments: usize,
    /// Length of the last segment that the joint at its start takes from each side.
    used: Setback,
}

impl Ribbon {
    /// Gets ready for the first segment of another polygon.
    fn clear(&mut self) {
        self.left.clear();
        self.right.clear();
        self.segments = 1;
        self.used = Setback::default();
    }
}

/// Lengths taken from the left and right sides of a segment by the joint at one of its ends.
#[derive(Default, Clone, Copy)]
struct Setback {
    left: f64,
    right: f64,
}

struct Stroker<'a, P: Polygons> {
    out: &'a mut P,
    half: f64,
    cap: LineCap,
    join: LineJoin,
    miter_limit: f64,
    /// Transformation of the line, and of its outline.
    before: Matrix,
    after: Matrix,
    points: &'a mut Vec<Vertex>,
    ribbon: &'a mut Ribbon,
    device: &'a mut Vec<Point>,
    apart: Option<&'a mut Strips>,
}

impl<P: Polygons> Stroker<'_, P> {
    /// `is_simple` tells that no point is twice inside of the polygon.
    fn emit(&mut self, points: &[Point], is_simple: bool) -> NovaResult<()> {
        if let Some(apart) = &mut self.apart {
            if is_simple {
                apart.add(extent(points));
            } else {
                apart.give_up();
            }
        }
        self.device.clear();
        let after = self.after;
        self.device
            .extend(points.iter().map(|p| after.transform_point(*p)));
        self.out.polygon(self.device)
    }

    /// Strokes one polyline.
    fn line(&mut self, line: &[Vertex], closed: bool) -> NovaResult<()> {
        let mut points = std::mem::take(self.points);
        points.clear();
        for v in line {
            let p = self.before.transform_point(v.at);
            let far = |q: &Vertex| (p.x - q.at.x).hypot(p.y - q.at.y) > 1e-12;
            if points.last().is_none_or(far) {
                points.push(Vertex { at: p, ..*v });
            }
        }
        if closed && points.len() > 1 {
            let (first, last) = (points[0].at, points[points.len() - 1].at);
            if (first.x - last.x).hypot(first.y - last.y) <= 1e-12 {
                points.pop();
            }
        }
        let result = match points[..] {
            [] => Ok(()),
            // Only round caps make a point visible (§8.4.3.3).
            [center] if self.cap == LineCap::Round => self.disc(center.at),
            [_] => Ok(()),
            _ => self.segments(&points, closed),
        };
        *self.points = points;
        result
    }

    fn disc(&mut self, center: Point) -> NovaResult<()> {
        let steps = arc_steps(self.half, TAU);
        let step = TAU / steps as f64;
        // Radius of the regular polygon with the area of the circle.
        let radius = self.half * (step / step.sin()).sqrt();
        let mut points = std::mem::take(&mut self.ribbon.right);
        points.clear();
        points.extend((0..steps).map(|i| {
            let (sin, cos) = (step * i as f64).sin_cos();
            along(center, Point::new(cos, sin), radius)
        }));
        let result = self.emit(&points, true);
        self.ribbon.right = points;
        result
    }

    /// Strokes a closed line with a single polygon: its outer side and, joined to it by a cut
    /// without area, its inner side. Returns false, without having painted anything, if some
    /// vertex needs a polygon of its own.
    fn ring(&mut self, points: &[Vertex]) -> NovaResult<bool> {
        let n = points.len();
        if !(3..=MAX_RIBBON).contains(&n) {
            return Ok(false);
        }
        let segment = |i: usize| {
            let (a, b) = (points[i % n].at, points[(i + 1) % n].at);
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let length = dx.hypot(dy);
            (Point::new(dx / length, dy / length), length)
        };
        self.ribbon.clear();
        let last = segment(n - 1);
        let mut before = last;
        let mut first = Setback::default();
        // The line is convex if it always turns to the same side and goes around once, that is, if
        // its direction starts to go up only once.
        let (mut left, mut right, mut rises) = (false, false, 0);
        for (i, &Vertex { at, smooth }) in points.iter().enumerate() {
            let next = segment(i);
            let kind = if smooth { LineJoin::Round } else { self.join };
            if !self.bend(at, before, next, kind) {
                return Ok(false);
            }
            if i == 0 {
                first = self.ribbon.used;
            }
            let turn = cross(before.0, next.0);
            left |= turn > 0.0;
            right |= turn < 0.0;
            rises += usize::from(before.0.y < 0.0 && next.0.y >= 0.0);
            before = next;
        }
        // The joints at both ends of the last segment, the first and last ones, have to fit too.
        let used = self.ribbon.used;
        let fits = |a: f64, b: f64| a == 0.0 || a + b <= last.1;
        if !fits(first.left, used.left) || !fits(first.right, used.right) {
            return Ok(false);
        }
        let mut ribbon = std::mem::take(self.ribbon);
        let start = ribbon.right[0];
        ribbon.right.push(start);
        ribbon.right.push(ribbon.left[0]);
        ribbon.right.extend(ribbon.left.drain(..).rev());
        let result = self.emit(&ribbon.right, left != right && rises == 1);
        *self.ribbon = ribbon;
        result.map(|()| true)
    }

    fn segments(&mut self, points: &[Vertex], closed: bool) -> NovaResult<()> {
        if closed && self.ring(points)? {
            return Ok(());
        }
        let n = points.len();
        let count = if closed { n } else { n - 1 };
        let segment = |i: usize| {
            let (a, b) = (points[i % n].at, points[(i + 1) % n].at);
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let length = dx.hypot(dy);
            (Point::new(dx / length, dy / length), length)
        };
        let first = segment(0);
        let (mut d, mut length) = first;
        if n > 2 || closed {
            // Several polygons, or one that may cross itself.
            self.apart.iter_mut().for_each(|a| a.give_up());
        }
        self.start(points[0].at, d, !closed);
        for i in 0..count {
            let Vertex { at: end, smooth } = points[(i + 1) % n];
            // The offset of a curve turns like a round join.
            let kind = if smooth { LineJoin::Round } else { self.join };
            if i + 1 == count {
                self.finish(end, d, !closed)?;
                if closed {
                    // Closed lines are cut at their first point, where only the join is missing.
                    self.join(end, d, first.0, kind)?;
                }
                break;
            }
            let (next, next_length) = segment(i + 1);
            if !self.bend(end, (d, length), (next, next_length), kind) {
                self.finish(end, d, false)?;
                self.join(end, d, next, kind)?;
                self.start(end, next, false);
            }
            (d, length) = (next, next_length);
        }
        Ok(())
    }

    /// Starts a ribbon at `p` in the direction `d`.
    fn start(&mut self, p: Point, d: Point, with_cap: bool) {
        let half = self.half;
        let n = normal(d);
        let ribbon = &mut *self.ribbon;
        ribbon.clear();
        let mut back = 0.0;
        if with_cap && self.cap == LineCap::Square {
            back = -half;
        }
        let p = along(p, d, back);
        ribbon.left.push(along(p, n, half));
        if with_cap && self.cap == LineCap::Round {
            // From the left side to the right one, around the back.
            arc(p, n, PI, half, &mut ribbon.right);
        }
        ribbon.right.push(along(p, n, -half));
    }

    /// Ends the ribbon at `p`, reached in the direction `d`.
    fn finish(&mut self, p: Point, d: Point, with_cap: bool) -> NovaResult<()> {
        let half = self.half;
        let n = normal(d);
        let mut ribbon = std::mem::take(self.ribbon);
        let mut ahead = 0.0;
        if with_cap && self.cap == LineCap::Square {
            ahead = half;
        }
        let p = along(p, d, ahead);
        ribbon.right.push(along(p, n, -half));
        if with_cap && self.cap == LineCap::Round {
            arc(p, negated(n), PI, half, &mut ribbon.right);
        }
        ribbon.right.push(along(p, n, half));
        ribbon.right.extend(ribbon.left.drain(..).rev());
        let result = self.emit(&ribbon.right, true);
        *self.ribbon = ribbon;
        result
    }

    /// Continues the ribbon through the vertex `p`, from a segment with some direction and length to
    /// the next one. Returns false, without changes, when that would not give the union of
    /// both segments and their join.
    fn bend(
        &mut self,
        p: Point,
        (d0, l0): (Point, f64),
        (d1, l1): (Point, f64),
        join: LineJoin,
    ) -> bool {
        let half = self.half;
        let (turn, straight) = (cross(d0, d1), dot(d0, d1).clamp(-1.0, 1.0));
        // Turns of more than 120 degrees are left out.
        if straight < -0.5 || self.ribbon.segments >= MAX_RIBBON {
            return false;
        }
        // The inner sides meet at this distance from the vertex. Each rectangle goes on beyond that
        // point, and that corner must fall inside the other rectangle.
        let setback = half * turn.abs() / (1.0 + straight);
        let reach = setback.max(half * turn.abs());
        if reach > l0 || reach > l1 {
            return false;
        }
        let used = self.ribbon.used;
        let inner = if turn > 0.0 { used.left } else { used.right };
        if inner + setback > l0 {
            return false;
        }
        let (n0, n1) = (normal(d0), normal(d1));
        // Where the lines at each side of both segments meet.
        let middle = Point::new(n0.x + n1.x, n0.y + n1.y);
        let k = half / (1.0 + straight);
        let ribbon = &mut *self.ribbon;
        let (outer, inner, side) = if turn > 0.0 {
            (&mut ribbon.right, &mut ribbon.left, -1.0)
        } else {
            (&mut ribbon.left, &mut ribbon.right, 1.0)
        };
        inner.push(along(p, middle, -side * k));
        let miter = 1.0 / ((1.0 + straight) * 0.5).sqrt();
        if turn.abs() < 1e-10 || (join == LineJoin::Miter && miter <= self.miter_limit) {
            outer.push(along(p, middle, side * k));
        } else {
            outer.push(along(p, n0, side * half));
            if join == LineJoin::Round {
                let angle = turn.atan2(straight);
                arc(p, Point::new(n0.x * side, n0.y * side), angle, half, outer);
            }
            outer.push(along(p, n1, side * half));
        }
        ribbon.segments += 1;
        ribbon.used = if turn > 0.0 {
            Setback {
                left: setback,
                right: 0.0,
            }
        } else {
            Setback {
                left: 0.0,
                right: setback,
            }
        };
        true
    }

    /// Join between two segments that do not share a ribbon, as a polygon of its own.
    fn join(&mut self, p: Point, d0: Point, d1: Point, join: LineJoin) -> NovaResult<()> {
        let half = self.half;
        let (turn, straight) = (cross(d0, d1), dot(d0, d1).clamp(-1.0, 1.0));
        if turn.abs() < 1e-10 && straight > 0.0 {
            return Ok(());
        }
        // The outer side is the right one in a turn to the left.
        let side = if turn > 0.0 { -1.0 } else { 1.0 };
        let (n0, n1) = (normal(d0), normal(d1));
        let (n0, n1) = (
            Point::new(n0.x * side, n0.y * side),
            Point::new(n1.x * side, n1.y * side),
        );
        let mut points = std::mem::take(&mut self.ribbon.right);
        points.clear();
        points.extend([p, along(p, n0, half)]);
        let sharpness = ((1.0 + straight) * 0.5).sqrt();
        match join {
            LineJoin::Round => {
                let angle = match turn.atan2(straight) {
                    a if a.abs() < PI => a,
                    _ => PI * -side,
                };
                arc(p, n0, angle, half, &mut points);
            }
            LineJoin::Miter
                if sharpness > 1e-9
                    && 1.0 / sharpness <= self.miter_limit
                    && turn.abs() > 1e-12 =>
            {
                let middle = Point::new(n0.x + n1.x, n0.y + n1.y);
                let tip = along(p, middle, half / (1.0 + straight));
                points.extend((tip.x.is_finite() && tip.y.is_finite()).then_some(tip));
            }
            _ => {}
        }
        points.push(along(p, n1, half));
        if side > 0.0 {
            points.reverse();
        }
        let result = self.emit(&points, true);
        self.ribbon.right = points;
        result
    }
}

/// Points between both ends of the arc around `center` that starts in the direction `from` and
/// turns by `angle`, so that the polygon they form with the center has the area of the sector.
fn arc(center: Point, from: Point, angle: f64, radius: f64, out: &mut Vec<Point>) {
    let steps = arc_steps(radius, angle.abs());
    if steps < 2 {
        return;
    }
    let step = angle / steps as f64;
    // Both ends stay on the arc. The points in between are at `k` times the radius, where
    // `(n - 2) k² + 2 k = |angle| / sin |step|`.
    let area = angle.abs() / step.abs().sin();
    let inner = (steps - 2) as f64;
    let k = area / (1.0 + (1.0 + inner * area).sqrt());
    for i in 1..steps {
        let (sin, cos) = (step * i as f64).sin_cos();
        let v = Point::new(from.x * cos - from.y * sin, from.x * sin + from.y * cos);
        out.push(along(center, v, radius * k));
    }
}

/// Segments that keep an arc within the tolerance, none of them longer than an eighth of a turn.
fn arc_steps(radius: f64, angle: f64) -> usize {
    if radius <= 0.0 || !radius.is_finite() {
        return 1;
    }
    let widest = 2.0 * (1.0 - (TOLERANCE / radius).min(0.5)).acos();
    ((angle / widest.min(FRAC_PI_4) - 1e-9).ceil() as usize).clamp(1, 4096)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::{CoverageMask, IRect, Winding, rasterize_mask};
    use nova_core::path::{Path, expand_stroke};

    const SIZE: i32 = 64;

    fn mask(outline: &Path) -> CoverageMask {
        let area = IRect::new(0, 0, SIZE, SIZE);
        let origin = [Point::new(0.0, 0.0)];
        rasterize_mask(outline, &origin, Winding::Union, area, &Budget::default()).unwrap()
    }

    fn outline(path: &Path, style: &StrokeStyle, ctm: Matrix) -> (Path, f64) {
        let mut out = Path::new();
        let area = Rect::new(0.0, 0.0, f64::from(SIZE), f64::from(SIZE));
        let budget = Budget::default();
        let scratch = &mut Scratch::default();
        let painted = stroke(
            &path.verbs,
            style,
            ctm,
            area,
            &budget,
            scratch,
            &mut out,
            None,
        )
        .unwrap();
        (out, painted)
    }

    /// Largest and mean difference with the union of one piece per segment, join and cap.
    fn difference(path: &Path, style: &StrokeStyle, ctm: Matrix) -> (f32, f32) {
        let ours = mask(&outline(path, style, ctm).0);
        // A finer tolerance, since both sides approximate curves.
        let fine = Matrix::new(ctm.a * 1e4, ctm.b * 1e4, ctm.c * 1e4, ctm.d * 1e4, 0.0, 0.0);
        let curved = |v: &PathVerb| matches!(v, PathVerb::CubicTo(..));
        let mut style = style.clone();
        if path.verbs.iter().any(curved) {
            // Inside a curve there are no joins, which is the same as round ones.
            style.line_join = LineJoin::Round;
        }
        let pieces = expand_stroke(path, &style, fine, &Budget::default()).unwrap();
        let pieces = mask(&pieces.transform(ctm));
        let (mut max, mut sum) = (0.0f32, 0.0);
        for y in 0..SIZE {
            for x in 0..SIZE {
                let d = (ours.get(x, y) - pieces.get(x, y)).abs();
                max = max.max(d);
                sum += d;
            }
        }
        (max, sum / (SIZE * SIZE) as f32)
    }

    fn noise(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 40) as f64 / (1u64 << 24) as f64
    }

    #[test]
    fn ribbons_equal_the_union_of_their_pieces() {
        let mut seed = 11;
        for case in 0..120 {
            let mut path = Path::new();
            let mut at = |spread: f64| 32.0 + (noise(&mut seed) - 0.5) * spread;
            let spread = [50.0, 12.0][case % 2];
            path.move_to(at(spread), at(spread));
            let join = LineJoin::from_pdf((case / 3 % 3) as i64);
            let segments = match join {
                LineJoin::Round => 1 + case % 7,
                _ if case % 3 == 0 => 1 + case % 7,
                _ => 1, // curves without corners
            };
            for _ in 0..segments {
                if case % 3 == 0 {
                    path.line_to(at(spread), at(spread));
                } else {
                    let p = [(); 6].map(|()| at(spread));
                    path.cubic_to(p[0], p[1], p[2], p[3], p[4], p[5]);
                }
            }
            if case % 5 == 0 && (segments > 1 || join == LineJoin::Round) {
                path.close();
            }
            let style = StrokeStyle {
                line_width: [0.3, 1.0, 4.0, 14.0][case % 4],
                line_cap: LineCap::from_pdf((case % 3) as i64),
                line_join: join,
                miter_limit: [10.0, 1.5][case / 9 % 2],
                ..StrokeStyle::default()
            };
            let ctm = match case % 4 {
                0 => Matrix::new(0.6, 0.3, -0.7, 0.4, 32.0, 0.0),
                1 => Matrix::new(1.0, 0.0, 0.0, -1.0, 0.0, 64.0),
                _ => Matrix::IDENTITY,
            };
            let (max, mean) = difference(&path, &style, ctm);
            // The mean comes from flattening curves within a tolerance, and vanishes with it.
            assert!(
                max < 0.08 && mean < 6e-4,
                "case {case}: {max} {mean}\n{path:?}\n{style:?}"
            );
        }
    }

    #[test]
    fn straight_outlines_are_exact() {
        // Without curves there is nothing to approximate.
        let mut seed = 5;
        for case in 0..60 {
            let mut path = Path::new();
            let mut at = || 32.0 + (noise(&mut seed) - 0.5) * 50.0;
            path.move_to(at(), at());
            for _ in 0..2 + case % 9 {
                path.line_to(at(), at());
            }
            if case % 2 == 0 {
                path.close();
            }
            let style = StrokeStyle {
                line_width: [0.5, 3.0, 9.0][case % 3],
                line_cap: [LineCap::Butt, LineCap::Square][case % 2],
                line_join: [LineJoin::Miter, LineJoin::Bevel][case / 2 % 2],
                miter_limit: 3.0,
                ..StrokeStyle::default()
            };
            let (max, _) = difference(&path, &style, Matrix::IDENTITY);
            assert!(max < 1e-4, "case {case}: {max}");
        }
    }

    #[test]
    fn small_dots_have_the_area_of_a_circle() {
        for width in [0.05, 0.7, 3.0, 20.0] {
            for length in [0.0, 5.0] {
                let mut path = Path::new();
                path.move_to(30.3, 30.6);
                path.line_to(30.3 + length, 30.6);
                let style = StrokeStyle {
                    line_width: width,
                    line_cap: LineCap::Round,
                    ..StrokeStyle::default()
                };
                let mask = mask(&outline(&path, &style, Matrix::IDENTITY).0);
                let area: f64 = mask.alpha.iter().map(|a| f64::from(*a)).sum();
                let expected = PI * width * width / 4.0 + length * width;
                assert!((area / expected - 1.0).abs() < 1e-3, "{width}: {area}");
            }
        }
    }

    #[test]
    fn extremely_fine_dashes_become_their_average() {
        let mut path = Path::new();
        path.move_to(4.0, 20.0);
        path.line_to(60.0, 20.0);
        let mut style = StrokeStyle {
            line_width: 8.0,
            dash_array: vec![1e-6, 3e-6],
            ..StrokeStyle::default()
        };
        assert_eq!(outline(&path, &style, Matrix::IDENTITY).1, 0.25);
        // Caps as wide as the line fill the gaps.
        style.line_cap = LineCap::Square;
        assert_eq!(outline(&path, &style, Matrix::IDENTITY).1, 1.0);
        style.line_cap = LineCap::Round;
        assert!(outline(&path, &style, Matrix::IDENTITY).1 > 0.9999);
        // Just above the limit both ways agree.
        style.line_cap = LineCap::Butt;
        let total = |period: f64| {
            let style = StrokeStyle {
                dash_array: vec![period * 0.25, period * 0.75],
                ..style.clone()
            };
            let (path, painted) = outline(&path, &style, Matrix::IDENTITY);
            let sum: f64 = mask(&path).alpha.iter().map(|a| f64::from(*a)).sum();
            sum * painted
        };
        assert!((total(1.0 / 500.0) - total(1.0 / 520.0)).abs() < 0.5);
    }

    #[test]
    fn lines_without_segments_leave_no_marks() {
        let style = StrokeStyle {
            line_width: 4.0,
            line_cap: LineCap::Round,
            ..StrokeStyle::default()
        };
        let mut path = Path::new();
        path.move_to(10.0, 10.0);
        path.move_to(20.0, 20.0);
        assert!(outline(&path, &style, Matrix::IDENTITY).0.is_empty());
        path.close();
        assert!(!outline(&path, &style, Matrix::IDENTITY).0.is_empty());
        let singular = Matrix::new(0.0, 0.0, 0.0, 0.0, 1.0, 1.0);
        assert!(outline(&path, &style, singular).0.is_empty());
    }

    #[test]
    fn closed_lines_are_a_single_polygon_when_they_can() {
        let polygon = |points: &[(f64, f64)]| {
            let mut path = Path::new();
            path.move_to(points[0].0, points[0].1);
            points[1..].iter().for_each(|p| path.line_to(p.0, p.1));
            path.close();
            path
        };
        let hexagon: Vec<(f64, f64)> = (0..6)
            .map(|i| (f64::from(i) * PI / 3.0 + 0.1).sin_cos())
            .map(|(y, x)| (32.0 + 20.0 * x, 32.0 + 20.0 * y))
            .collect();
        // It crosses itself, and turns by 90 degrees or so at every vertex.
        let bow = [
            (10.0, 10.0),
            (30.0, 28.0),
            (50.0, 10.0),
            (50.0, 40.0),
            (30.0, 22.0),
            (10.0, 40.0),
        ];
        let sharp = [(10.0, 10.0), (50.0, 12.0), (10.0, 14.0)];
        let count = |points: &[(f64, f64)], line_width: f64| {
            let style = StrokeStyle {
                line_width,
                ..StrokeStyle::default()
            };
            let path = polygon(points);
            let (max, _) = difference(&path, &style, Matrix::IDENTITY);
            assert!(max < 1e-4, "{points:?}: {max}");
            let mut strips = Strips::default();
            let (budget, scratch) = (Budget::default(), &mut Scratch::default());
            let (m, area) = (Matrix::IDENTITY, Rect::new(0.0, 0.0, 64.0, 64.0));
            let mut out = Path::new();
            let apart = Some(&mut strips);
            stroke(
                &path.verbs,
                &style,
                m,
                area,
                &budget,
                scratch,
                &mut out,
                apart,
            )
            .unwrap();
            let moves = out
                .verbs
                .iter()
                .filter(|v| matches!(v, PathVerb::MoveTo(_)));
            (moves.count(), strips.are_apart())
        };
        // Whether no point is twice inside is only known if it is convex.
        assert_eq!(count(&hexagon, 3.0), (1, true));
        let backwards: Vec<_> = hexagon.iter().rev().copied().collect();
        assert_eq!(count(&backwards, 3.0), (1, true));
        assert!(!count(&bow, 1.0).1);
        assert!(!count(&sharp, 3.0).1);
        // The inner sides do not reach each other.
        assert!(count(&hexagon, 38.0).0 >= 1);
    }
}
