//! Outlines of strokes (ISO 32000-1 §8.4.3), as polygons whose union is the stroke.
//!
//! Consecutive segments share one polygon, a ribbon, as long as the result is the same as the union
//! of one rectangle and one join per segment. Curves become a few long polygons that way, instead
//! of hundreds of small ones that overlap at every joint.

use crate::curve::flatten;
use crate::dash::{Dashes, Kind, Vertex};
use crate::pattern::{corners, extent};
use crate::raster::FLATNESS;
use crate::scan::BAND_ROWS;
use crate::shape::Polygons;
use crate::tally::Slope;
use crate::tally::Strips;
use nova_core::path::{LineCap, LineJoin, PathVerb, StrokeStyle};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use std::f64::consts::{FRAC_PI_4, PI, SQRT_2, TAU};
use std::ops::Range;

/// Largest distance in pixels between an arc and the segments that replace it.
const TOLERANCE: f64 = 1.0 / 30.0;
/// Dashes of one stroke.
const MAX_DASHES: usize = 4_000_000;
/// Nobody sees the dashes of patterns with a shorter period, in pixels, but only their average. A
/// period cut by the edge of a pixel changes its coverage by less than half a level out of 255.
const BLURRED_PERIOD: f64 = 1.0 / 512.0;
/// Period of the dashes that replace shorter ones where the average is not enough. A pixel has a
/// whole number of them, so what it cuts from one side it has on the other. With more of them, the
/// pixels where lines cross would have too many edges to compute their area exactly.
const COARSE_PERIOD: f64 = 1.0 / 10.0;
/// Bands of rows that all of those dashes may cross, one after another. The time that it takes to
/// paint them depends on it.
const MAX_COARSE_BANDS: f64 = 1e6;
/// Longer periods are too, where that is proved to change the coverage of any pixel by less than this.
const UNNOTICED: f64 = 0.5 / 255.0;
/// Lines of a path that are compared with each other to prove it.
const MAX_LINES: usize = 16;
/// Segments of a ribbon. Short ribbons are easier to discard when they are out of sight.
const MAX_RIBBON: usize = 64;
/// The same for closed lines that are painted as a whole.
const MAX_RING: usize = 512;
/// Pixels that nobody can tell apart.
const NOTICEABLE: f64 = 1.0 / 256.0;
/// Sharpest turn that is solved without a polygon of its own.
const MAX_TURN: f64 = TAU / 3.0;

/// How a curve arrives at a vertex of a line and how another one leaves it, as unit vectors. The
/// segments that replace them only follow those directions there. `STRAIGHT` stands for the
/// direction of the segment.
type Tangents = [Point; 2];
const STRAIGHT: Point = Point::new(0.0, 0.0);

/// Working memory, reused from one stroke to the next.
#[derive(Default)]
pub(crate) struct Scratch {
    line: Vec<Vertex>,
    curve: Vec<Point>,
    points: Vec<Vertex>,
    tangents: Vec<Tangents>,
    ribbon: Ribbon,
    device: Vec<Point>,
    joints: Joints,
    ring: Ring,
}

/// What the dash pattern of a stroke makes of its lines.
enum Dashing {
    /// Lines without dashes.
    Solid,
    /// Dashes so short that the line is painted whole, with this fraction of its opacity.
    Average(f64),
    Split(Dashes),
    /// Dashes that can neither be averaged nor painted one by one.
    TooMany,
}

impl Dashing {
    /// Lines are measured in a user space that `to_device` takes to pixels, `scale` times larger
    /// than the one of `verbs` and `style`. `width` is that of the line there, and dashes are only
    /// needed in `visible`, in device space.
    ///
    /// The average is right where each point is reached by one line at most. Where two of them
    /// cross, their dashes leave uncovered the product of what each one leaves, and not what one of
    /// them does.
    fn new(
        verbs: &[PathVerb],
        style: &StrokeStyle,
        scale: f64,
        width: f64,
        to_device: Matrix,
        visible: Rect,
    ) -> Self {
        let array: Vec<f64> = style.dash_array.iter().map(|d| d * scale).collect();
        let Some(pattern) = Dashes::new(&array, style.dash_phase * scale) else {
            return Self::Solid;
        };
        // A pixel sees a strip of the line between two cuts across it. Each line along the strip has
        // `unevenness` more or less paint than the average, and they are side by side in at most
        // the diagonal of the pixel, or in the width of the line. `stretch` is the most that the
        // matrix lengthens something, and it does not make any area larger.
        let stretch = stretch(to_device);
        let across = (SQRT_2 * stretch).min(width * stretch.max(1.0));
        // With caps it would not be so: round ones leave less paint near the sides, which a pixel
        // may see without the rest, and those of the ends of the line may belong to no dash.
        let is_even = style.line_cap == LineCap::Butt && pattern.unevenness() * across <= UNNOTICED;
        let half = width * 0.5;
        let is_blurred = pattern.period() <= BLURRED_PERIOD;
        let average = pattern.painted_fraction(style.line_cap, half);
        // Lines may overlap if they are solid. With caps they are, or almost: what is left between
        // two dashes is narrower than a period, so all of it, or all of the line, is too thin.
        let is_solid = style.line_cap != LineCap::Butt || average <= 0.0 || average >= 1.0;
        if is_blurred && is_solid || (is_blurred || is_even) && are_lines_apart(verbs, scale, half)
        {
            return Self::Average(average);
        }
        if style.line_cap == LineCap::Butt && pattern.period() < COARSE_PERIOD {
            // Hardly more than the fraction that they paint can be seen, so others with the same
            // one do.
            let length = reached(visible, to_device, style, width)
                .map_or(0.0, |seen| seen_length(verbs, scale, seen));
            let height = (width * stretch).min(visible.height());
            let bands = length / COARSE_PERIOD * (1.0 + height / f64::from(BAND_ROWS));
            if bands <= MAX_COARSE_BANDS {
                return Self::Split(pattern.stretched(COARSE_PERIOD));
            }
            if is_blurred {
                return Self::TooMany;
            }
        }
        Self::Split(pattern)
    }
}

/// Length of the longest image of a unit vector.
pub(crate) fn stretch(m: Matrix) -> f64 {
    let squares = m.a * m.a + m.b * m.b + m.c * m.c + m.d * m.d;
    let det = m.a * m.d - m.b * m.c;
    let root = (squares * squares - 4.0 * det * det).max(0.0).sqrt();
    ((squares + root) * 0.5).sqrt()
}

/// Whether a path is made of a few straight lines without joins that do not touch each other, not
/// even when they are `half` wide at each side and at the ends, `scale` times larger. In that case
/// no point is painted by dashes of different segments.
fn are_lines_apart(verbs: &[PathVerb], scale: f64, half: f64) -> bool {
    let mut boxes: [Rect; MAX_LINES] = [Rect::new(0.0, 0.0, 0.0, 0.0); MAX_LINES];
    let mut count = 0;
    let mut verbs = verbs.iter().peekable();
    while let Some(verb) = verbs.next() {
        let PathVerb::MoveTo(a) = *verb else {
            return false;
        };
        let Some(PathVerb::LineTo(b)) = verbs.peek() else {
            continue; // the last `m` of several, or an error found above
        };
        verbs.next();
        let far = half * SQRT_2;
        let r = Rect {
            x0: a.x.min(b.x) * scale - far,
            y0: a.y.min(b.y) * scale - far,
            x1: a.x.max(b.x) * scale + far,
            y1: a.y.max(b.y) * scale + far,
        };
        let is_apart = |o: &Rect| r.x1 < o.x0 || o.x1 < r.x0 || r.y1 < o.y0 || o.y1 < r.y0;
        if count == MAX_LINES || !boxes[..count].iter().all(is_apart) {
            return false;
        }
        boxes[count] = r;
        count += 1;
    }
    true
}

/// Matrix from the space where lines are measured, a uniformly scaled user space where one unit is
/// about one pixel, to device space, and that scale. The precision of curves and joins does not
/// depend on the magnitude of the coordinates there. `None` if nothing can be painted.
fn measured(ctm: Matrix) -> Option<(f64, Matrix)> {
    let scale = ctm.a.hypot(ctm.b).max(ctm.c.hypot(ctm.d));
    let to_device = Matrix {
        a: ctm.a / scale,
        b: ctm.b / scale,
        c: ctm.c / scale,
        d: ctm.d / scale,
        ..ctm
    };
    (scale > 0.0 && scale.is_finite()).then_some((scale, to_device))
}

/// Width of a line in that space. Zero stands for the thinnest line of the device: one pixel
/// (§8.4.3.2).
fn measured_width(style: &StrokeStyle, scale: f64) -> f64 {
    match style.line_width <= 0.0 {
        true => 1.0,
        false => style.line_width * scale,
    }
}

/// Part of the space where lines are measured whose dashes may reach `visible`. `None` if the
/// matrix has no inverse.
fn reached(visible: Rect, to_device: Matrix, style: &StrokeStyle, width: f64) -> Option<Rect> {
    let from_device = to_device.invert()?;
    // Joins stick out up to the miter limit, caps and round joins half the width.
    let margin = width * style.miter_limit.max(2.0) + 2.0;
    let seen = extent(&corners(visible).map(|p| from_device.transform_point(p)));
    Some(Rect {
        x0: seen.x0 - margin,
        y0: seen.y0 - margin,
        x1: seen.x1 + margin,
        y1: seen.y1 + margin,
    })
}

/// At least the length of the part of a path that is inside `seen`, `scale` times larger.
fn seen_length(verbs: &[PathVerb], scale: f64, seen: Rect) -> f64 {
    // No segment has more than this inside.
    let most = seen.width().hypot(seen.height());
    let mut length = 0.0;
    let (mut start, mut last) = (Point::new(0.0, 0.0), Point::new(0.0, 0.0));
    let mut go = |last: &mut Point, to: Point| {
        length += ((to.x - last.x).hypot(to.y - last.y) * scale).min(most);
        *last = to;
    };
    for verb in verbs {
        match *verb {
            PathVerb::MoveTo(p) => (start, last) = (p, p),
            PathVerb::LineTo(p) => go(&mut last, p),
            // A curve is not longer than its control polygon.
            PathVerb::CubicTo(b, c, d) => [b, c, d].into_iter().for_each(|p| go(&mut last, p)),
            PathVerb::Close => go(&mut last, start),
        }
    }
    length
}

/// How many segments of a path without dashes take as much memory, once there are outlines, as the
/// dashes that [`stroke`] makes, or fewer.
pub(crate) fn dash_load(
    verbs: &[PathVerb],
    style: &StrokeStyle,
    ctm: Matrix,
    visible: Rect,
) -> usize {
    if style.dash_array.is_empty() {
        return 0;
    }
    let Some((scale, to_device)) = measured(ctm) else {
        return 0;
    };
    let width = measured_width(style, scale);
    let dashing = Dashing::new(verbs, style, scale, width, to_device, visible);
    let Dashing::Split(dashes) = dashing else {
        return 0;
    };
    let Some(seen) = reached(visible, to_device, style, width) else {
        return 0;
    };
    let length = seen_length(verbs, scale, seen);
    let sides = match style.line_cap {
        LineCap::Round => 2 + 2 * arc_steps(width * 0.5, PI),
        _ => 4,
    };
    // Outlines are indexed by bands of rows, and each side is in all of those that it crosses.
    let height = (width * stretch(to_device)).min(visible.height());
    let weight = sides as f64 * 0.5 * (1.0 + height / f64::from(10 * BAND_ROWS));
    // More dashes are an error.
    let count = (length / dashes.period() * dashes.count() as f64).min(MAX_DASHES as f64);
    (count * weight) as usize
}

/// A solid, zero-length line has only its round cap. For small discs the
/// ordinary outline is an octagon. Give its vertices directly to the
/// small-polygon integrator, with the same area correction as `disc`.
pub(crate) fn small_disc(
    verbs: &[PathVerb],
    style: &StrokeStyle,
    matrix: Matrix,
) -> Option<[PathVerb; 8]> {
    let [PathVerb::MoveTo(a), PathVerb::LineTo(b)] = *verbs else {
        return None;
    };
    if a != b || style.line_cap != LineCap::Round || !style.dash_array.is_empty() {
        return None;
    }
    let (scale, after) = measured(matrix)?;
    let half = measured_width(style, scale) * 0.5;
    if !(half > 0.0 && half * (1.0 - (FRAC_PI_4 * 0.5).cos()) <= TOLERANCE) {
        return None;
    }
    let center = Point::new(a.x * scale, a.y * scale);
    let (center, after) = if style.line_width <= 0.0 {
        (after.transform_point(center), Matrix::IDENTITY)
    } else {
        (center, after)
    };
    static UNIT: std::sync::OnceLock<[Point; 8]> = std::sync::OnceLock::new();
    let unit = UNIT.get_or_init(|| {
        std::array::from_fn(|i| {
            let (sin, cos) = (FRAC_PI_4 * i as f64).sin_cos();
            Point::new(cos, sin)
        })
    });
    let radius = half * (FRAC_PI_4 / FRAC_PI_4.sin()).sqrt();
    Some(std::array::from_fn(|i| {
        let p = after.transform_point(along(center, unit[i], radius));
        if i == 0 {
            PathVerb::MoveTo(p)
        } else {
            PathVerb::LineTo(p)
        }
    }))
}

/// A row of many overlapping, shallow segments can need a piece for every
/// column of every edge. Limit concurrent scanner scratch without changing
/// the edges, the band boundaries or the coverage integrator.
pub(crate) fn crowded_mask(
    verbs: &[PathVerb],
    style: &StrokeStyle,
    ctm: Matrix,
    window: crate::raster::IRect,
    budget: &Budget,
    work: &crate::work::WorkMeter,
) -> NovaResult<Option<crate::raster::CoverageMask>> {
    use crate::pool::{bands, par_jobs, take};
    use crate::scan::{BandIndex, Scanner};
    use crate::shape::EdgeSink;
    use std::sync::atomic::{AtomicU64, Ordering};
    if window.is_empty() || !style.dash_array.is_empty() || verbs.len() < 16384 {
        return Ok(None);
    }
    let mut spans = 0usize;
    for pair in verbs.windows(2) {
        if let [
            PathVerb::MoveTo(a) | PathVerb::LineTo(a),
            PathVerb::LineTo(b),
        ] = pair
        {
            let (a, b) = (ctm.transform_point(*a), ctm.transform_point(*b));
            let left = a.x.min(b.x).max(f64::from(window.x0));
            let right = a.x.max(b.x).min(f64::from(window.x1));
            spans = spans.saturating_add((right - left) as usize);
        }
    }
    if spans < window.area().saturating_mul(64) {
        return Ok(None);
    }
    let mut edges = Vec::new();
    let mut sink = EdgeSink::new(&mut edges, Vec::new(), window, budget);
    stroke(
        verbs,
        style,
        ctm,
        window.to_rect(),
        budget,
        &mut Scratch::default(),
        &mut sink,
        None,
    )?;
    let rect = sink.rect().intersect(window);
    let mut mask = crate::raster::CoverageMask::filled(rect, 0.0, budget.max_memory_bytes)?;
    if !rect.is_empty() {
        let index = BandIndex::new(&edges, rect);
        let mut rest = &mut mask.alpha[..];
        let jobs = bands(rect)
            .map(|area| (area, take(&mut rest, area.area())))
            .collect();
        let used = AtomicU64::new(0);
        par_jobs(
            jobs,
            nova_core::pool::default_threads().min(3),
            Scanner::default,
            |scanner, (area, out)| {
                scanner.scan(
                    &edges,
                    index.as_ref(),
                    nova_core::path::FillRule::NonZero,
                    area,
                    |y, runs| {
                        let row = &mut out[(y - area.y0) as usize * area.width()..];
                        for r in runs {
                            row[(r.x0 - area.x0) as usize..(r.x1 - area.x0) as usize].fill(r.cover);
                        }
                    },
                );
                used.fetch_add(std::mem::take(&mut scanner.work), Ordering::Relaxed);
            },
        );
        work.charge(used.into_inner())?;
    }
    Ok(Some(mask))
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
    let Some((scale, to_device)) = measured(ctm) else {
        return Ok(1.0);
    };
    let hairline = style.line_width <= 0.0;
    let width = measured_width(style, scale);
    if !width.is_finite() {
        return Ok(1.0);
    }
    let mut dashes = None;
    let mut painted = 1.0;
    let mut seen = extent(&corners(visible));
    let mut blurred = false;
    if !style.dash_array.is_empty() {
        match Dashing::new(verbs, style, scale, width, to_device, visible) {
            Dashing::Solid => {}
            Dashing::Average(part) => (painted, blurred) = (part, true),
            Dashing::Split(pattern) => dashes = Some(pattern),
            Dashing::TooMany => {
                return Err(NovaError::LimitExceeded(
                    "stroke with too many dashes that may overlap".into(),
                ));
            }
        }
        if blurred || dashes.is_some() {
            let Some(reached) = reached(visible, to_device, style, width) else {
                return Ok(1.0);
            };
            seen = reached;
        }
    }
    let Scratch {
        line,
        curve,
        points,
        tangents,
        ribbon,
        device,
        joints,
        ring,
    } = scratch;
    line.clear();
    joints.clear();
    ring.clear();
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
        tangents,
        ribbon,
        device,
        joints,
        ring,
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
                    let (leaves, arrives) = flatten_curve(points, width * 0.5, curve);
                    let last = curve.len().saturating_sub(1);
                    line.extend(curve.iter().enumerate().map(|(i, p)| Vertex {
                        at: *p,
                        kind: match i {
                            _ if i == last => Kind::Corner,
                            0 if leaves => Kind::Leaving,
                            _ if arrives && i + 1 == last => Kind::Arriving,
                            _ => Kind::Smooth,
                        },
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

/// Vertex of the outline of the stroke of a rectangle.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Offset {
    /// Corner of the rectangle that it belongs to, and position relative to it in device space.
    pub(crate) corner: usize,
    pub(crate) at: Point,
    /// Side of the rectangle that is parallel to the segment that ends here, if there is one: 0 for
    /// those along the first axis of its user space and 1 for the others.
    pub(crate) side: Option<usize>,
    /// Direction of that segment.
    pub(crate) slope: Slope,
}

/// What the strokes of all the rectangles with some matrix and style have in common.
///
/// Their sides must follow the axes of user space. The outline goes around the outer side, and then
/// around the hole the other way, as the polygons of [`stroke`] do.
pub(crate) struct FrameStroke {
    matrix: Matrix,
    /// Size of the units of user space along each axis where lines are measured, and the shortest
    /// that the sides can be for the outline to be this one.
    scale: [f64; 2],
    reach: [f64; 2],
    /// Whether the outer side is the outline when there is no hole.
    is_square: bool,
    /// Half of the width, if the boxes of the outlines are to be measured like that.
    half: Option<f64>,
    outer: Vec<Offset>,
    inner: Vec<Offset>,
    /// Directions of the sides along each axis of user space.
    pub(crate) sides: [Slope; 2],
}

impl FrameStroke {
    /// `None` if the strokes have to be computed one by one.
    pub(crate) fn new(style: &StrokeStyle, ctm: Matrix) -> Option<Self> {
        // The same numbers as in `stroke`.
        let scale = ctm.a.hypot(ctm.b).max(ctm.c.hypot(ctm.d));
        let is_plain = style.dash_array.is_empty() && style.line_width.is_finite();
        if !is_plain || scale <= 0.0 || !scale.is_finite() {
            return None;
        }
        let place = Matrix::new(scale, 0.0, 0.0, scale, 0.0, 0.0);
        let to_device = Matrix {
            a: ctm.a / scale,
            b: ctm.b / scale,
            c: ctm.c / scale,
            d: ctm.d / scale,
            ..ctm
        };
        let is_hairline = style.line_width <= 0.0;
        let (before, after, half) = match is_hairline {
            true => (place.concat(to_device), Matrix::IDENTITY, 0.5),
            false => (place, to_device, style.line_width * scale * 0.5),
        };
        // Along each axis, and the directions of the sides in order.
        let axes = [
            Point::new(before.a, before.b),
            Point::new(before.c, before.d),
        ];
        let lengths = axes.map(|v| length(v.x, v.y));
        if !lengths.iter().all(|l| *l > 0.0 && l.is_finite()) || !half.is_finite() {
            return None;
        }
        let along = |i: usize| Point::new(axes[i].x / lengths[i], axes[i].y / lengths[i]);
        let turns = [along(0), along(1), negated(along(0)), negated(along(1))];
        let on_device =
            |v: Point| Point::new(v.x * after.a + v.y * after.c, v.x * after.b + v.y * after.d);
        let (mut outer, mut inner) = (Vec::new(), Vec::new());
        let mut reach = [0.0f64; 2];
        let mut is_left = false;
        for corner in 0..4 {
            let (d0, d1) = (turns[(corner + 3) % 4], turns[corner]);
            let turn = Turn::new(d0, d1, style.line_join, None);
            let joint = Joint::new(turn, half, style.miter_limit.max(1.0), Vec::new());
            let [before, after] = joint.reach?;
            // There is a joint like this one at the other end of each side.
            let [_, taken] = joint.setbacks;
            let both = 2.0 * taken.left.max(taken.right);
            reach[(corner + 3) % 2] = reach[(corner + 3) % 2].max(before).max(both);
            reach[corner % 2] = reach[corner % 2].max(after).max(both);
            is_left = joint.is_left;
            let offset = |v: &Point| Offset {
                corner,
                at: on_device(*v),
                side: None,
                slope: Slope::default(),
            };
            outer.extend(joint.outer.iter().map(offset));
            inner.push(offset(&joint.inner));
        }
        // The outer side goes to the left, and the hole to the right.
        match is_left {
            true => inner.reverse(),
            false => outer.reverse(),
        }
        let sides = [Slope::new(ctm.a, ctm.b), Slope::new(ctm.c, ctm.d)];
        for outline in [&mut outer, &mut inner] {
            let mut last = *outline.last()?;
            for v in outline {
                if v.corner == last.corner {
                    v.slope = Slope::new(v.at.x - last.at.x, v.at.y - last.at.y);
                } else {
                    let is_next = (last.corner + 1) % 4 == v.corner;
                    let side = if is_next { last.corner } else { v.corner } % 2;
                    (v.side, v.slope) = (Some(side), sides[side]);
                }
                last = *v;
            }
        }
        Some(Self {
            matrix: ctm,
            scale: lengths,
            reach,
            is_square: dot(turns[0], turns[1]) == 0.0,
            half: (!is_hairline).then_some(half),
            outer,
            inner,
            sides,
        })
    }

    /// Corners in device space of a rectangle with two opposite ones in user space, the second of
    /// which has the largest coordinates.
    #[inline(always)]
    pub(crate) fn corners(&self, [a, b]: [Point; 2]) -> [Point; 4] {
        let (w, h) = (b.x - a.x, b.y - a.y);
        let m = self.matrix;
        let o = m.transform_point(a);
        let (ux, uy, vx, vy) = (w * m.a, w * m.b, h * m.c, h * m.d);
        [
            o,
            Point::new(o.x + ux, o.y + uy),
            Point::new(o.x + ux + vx, o.y + uy + vy),
            Point::new(o.x + vx, o.y + vy),
        ]
    }

    /// Box of what the stroke paints in device space.
    #[inline(always)]
    pub(crate) fn device_box(&self, corners: &[Point; 4]) -> Rect {
        let mut r = Rect {
            x0: f64::INFINITY,
            y0: f64::INFINITY,
            x1: f64::NEG_INFINITY,
            y1: f64::NEG_INFINITY,
        };
        for o in &self.outer {
            let c = corners[o.corner & 3];
            let (x, y) = (c.x + o.at.x, c.y + o.at.y);
            r.x0 = r.x0.min(x);
            r.y0 = r.y0.min(y);
            r.x1 = r.x1.max(x);
            r.y1 = r.y1.max(y);
        }
        r
    }

    /// The outlines of the stroke of a rectangle, given like in [`FrameStroke::corners`], and a box
    /// comparable with those that [`stroke`] gives to its `apart`. `device` is its box in device
    /// space. `None` if it has to be computed in another way.
    #[inline(always)]
    pub(crate) fn outlines(
        &self,
        [a, b]: [Point; 2],
        device: Rect,
    ) -> Option<([&[Offset]; 2], Rect)> {
        let [u, v] = self.scale;
        let has_hole = (b.x - a.x) * u >= self.reach[0] && (b.y - a.y) * v >= self.reach[1];
        if !has_hole && !self.is_square {
            return None;
        }
        let bounds = self.half.map_or(device, |half| Rect {
            x0: a.x * u - half,
            y0: a.y * v - half,
            x1: b.x * u + half,
            y1: b.y * v + half,
        });
        let hole = if has_hole { &self.inner[..] } else { &[] };
        Some(([&self.outer, hole], bounds))
    }
}

/// Replaces a curve by segments, without its first point, for a line that is `half` wide at each
/// side. Returns whether its first and last segments only follow the tangents, which caps and joins
/// depend on.
fn flatten_curve(curve: [Point; 4], half: f64, out: &mut Vec<Point>) -> (bool, bool) {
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
        let off = cross(tangent, chord).abs() * half > FLATNESS * 0.25;
        off.then(|| along(from, tangent, STUB))
    };
    flatten(curve, FLATNESS, out);
    let Some(&first) = out.first() else {
        return (false, false);
    };
    let before = out.len().checked_sub(2).map_or(a, |i| out[i]);
    let (start, end) = (stub(a, [b, c, d], first), stub(d, [c, b, a], before));
    if let Some(p) = end {
        out.insert(out.len() - 1, p);
    }
    if let Some(p) = start {
        out.insert(0, p);
    }
    (start.is_some(), end.is_some())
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

/// Angle between two directions, positive when it goes to the left.
fn angle(a: Point, b: Point) -> f64 {
    cross(a, b).atan2(dot(a, b))
}

/// Length of a vector.
#[inline]
fn length(x: f64, y: f64) -> f64 {
    // Drawings are full of horizontal and vertical lines.
    match (x == 0.0, y == 0.0) {
        (true, _) => y.abs(),
        (_, true) => x.abs(),
        _ => x.hypot(y),
    }
}

/// Unit vector from a point to another one.
fn direction(a: Point, b: Point) -> Point {
    let (x, y) = (b.x - a.x, b.y - a.y);
    let length = length(x, y);
    match length > 0.0 && length.is_finite() {
        true => Point::new(x / length, y / length),
        false => STRAIGHT,
    }
}

/// Whether two points are further away than what could be a rounding error.
#[inline]
fn are_apart(a: Point, b: Point) -> bool {
    const NOTHING: f64 = 1e-12;
    let (x, y) = (a.x - b.x, a.y - b.y);
    x.abs() > NOTHING || y.abs() > NOTHING || x.hypot(y) > NOTHING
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

impl Setback {
    /// Whether both joints of a segment fit in it.
    fn fits(self, other: Self, length: f64) -> bool {
        self.left + other.left <= length && self.right + other.right <= length
    }
}

/// Change of direction of a line at a vertex.
#[derive(Clone, Copy, PartialEq)]
struct Turn {
    before: Point,
    after: Point,
    join: LineJoin,
    /// Directions between which there is a join. The rest of the turn belongs to curves.
    corner: Option<[Point; 2]>,
}

impl Turn {
    fn new(before: Point, after: Point, join: LineJoin, tangents: Option<&Tangents>) -> Self {
        let corner = tangents
            .filter(|t| **t != [STRAIGHT; 2])
            .map(|&[arrives, leaves]| {
                [
                    if arrives == STRAIGHT { before } else { arrives },
                    if leaves == STRAIGHT { after } else { leaves },
                ]
            });
        Self {
            before,
            after,
            join,
            corner,
        }
    }
}

impl Turn {
    /// Calls `out` with the vertices at both sides of the line, relative to that of the line. The
    /// inner side goes through the vertex, so the polygon is the sum of both rectangles and the
    /// join, and no point has less than one turn around it. The first argument of `out` tells
    /// those at the left.
    fn pass(self, half: f64, miter_limit: f64, mut out: impl FnMut(bool, Point)) {
        let mut corner = |d0: Point, d1: Point, kind: LineJoin| {
            let (sine, cosine) = (cross(d0, d1), dot(d0, d1));
            if sine.abs() < 1e-10 && cosine > 0.0 {
                return;
            }
            // The outer side is the right one in a turn to the left.
            let is_left = sine > 0.0;
            let side = if is_left { -half } else { half };
            let origin = Point::new(0.0, 0.0);
            for v in [
                along(origin, normal(d0), -side),
                origin,
                along(origin, normal(d1), -side),
            ] {
                out(is_left, v);
            }
            join(d0, d1, kind, side, miter_limit, |v| out(!is_left, v));
        };
        match self.corner {
            None => corner(self.before, self.after, self.join),
            Some([arrives, leaves]) => {
                corner(self.before, arrives, LineJoin::Round);
                corner(arrives, leaves, self.join);
                corner(leaves, self.after, LineJoin::Round);
            }
        }
    }
}

/// What a line does at a vertex, whatever its position.
struct Joint {
    turn: Turn,
    /// Shortest that the segments before and after may be. `None` if they cannot share a polygon.
    reach: Option<[f64; 2]>,
    /// Lengths taken from each of them.
    setbacks: [Setback; 2],
    is_left: bool,
    /// Whether the outer side has everything that is near the vertex, as in a round join.
    is_full: bool,
    /// Vertices at the inner and outer sides, relative to that of the line.
    inner: Point,
    outer: Vec<Point>,
}

impl Joint {
    fn new(turn: Turn, half: f64, miter_limit: f64, mut outer: Vec<Point>) -> Self {
        outer.clear();
        let (d0, d1) = (turn.before, turn.after);
        let (sine, cosine) = (cross(d0, d1), dot(d0, d1).clamp(-1.0, 1.0));
        let is_left = sine > 0.0;
        // The outer side is the right one in a turn to the left.
        let side = if is_left { -half } else { half };
        // The inner sides meet at this distance from the vertex. Each rectangle goes on beyond that
        // point, and that corner must fall inside the other rectangle.
        let setback = half * sine.abs() / (1.0 + cosine);
        let mut joint = Self {
            turn,
            reach: None,
            setbacks: [Setback::default(); 2],
            is_left,
            is_full: false,
            inner: meeting(d0, d1, -side),
            outer,
        };
        let is_full = |kind, [d0, d1]: [Point; 2]| match kind {
            LineJoin::Round => true,
            LineJoin::Miter => {
                let cosine = dot(d0, d1).clamp(-1.0, 1.0);
                1.0 / ((1.0 + cosine) * 0.5).sqrt() <= miter_limit
            }
            LineJoin::Bevel => false,
        };
        let mut taken = [0.0; 2];
        joint.reach = match turn.corner {
            None if cosine < MAX_TURN.cos() => None,
            None => {
                let out = |v| joint.outer.push(v);
                join(d0, d1, turn.join, side, miter_limit, out);
                joint.is_full = is_full(turn.join, [d0, d1]);
                Some([setback.max(half * sine.abs()); 2])
            }
            Some(corner) => {
                let limits = (side, miter_limit);
                let reach = curved(turn, corner, limits, &mut joint.outer, &mut taken);
                joint.is_full = taken == [0.0; 2] && is_full(turn.join, corner);
                reach.map(|reach| reach.map(|r| setback.max(r)))
            }
        };
        joint.setbacks = taken.map(|taken| match is_left {
            true => Setback {
                left: setback,
                right: taken,
            },
            false => Setback {
                left: taken,
                right: setback,
            },
        });
        joint
    }
}

/// Where the lines at a distance `side` to the left of two segments meet, relative to their common
/// end.
fn meeting(d0: Point, d1: Point, side: f64) -> Point {
    let (n0, n1) = (normal(d0), normal(d1));
    let k = side / (1.0 + dot(d0, d1).clamp(-1.0, 1.0));
    Point::new((n0.x + n1.x) * k, (n0.y + n1.y) * k)
}

/// Calls `out` with the outer side of a turn, which is at a distance `side` to the left of the line.
fn join(
    d0: Point,
    d1: Point,
    kind: LineJoin,
    side: f64,
    miter_limit: f64,
    mut out: impl FnMut(Point),
) {
    let (sine, cosine) = (cross(d0, d1), dot(d0, d1).clamp(-1.0, 1.0));
    let miter = 1.0 / ((1.0 + cosine) * 0.5).sqrt();
    let is_sharp = match kind {
        LineJoin::Miter => miter <= miter_limit && miter < 1e9,
        LineJoin::Round => side.abs() * (miter - 1.0) <= NOTICEABLE,
        LineJoin::Bevel => false,
    };
    if is_sharp || (sine.abs() < 1e-10 && cosine > 0.0) {
        return out(meeting(d0, d1, side));
    }
    let (n0, n1) = (normal(d0), normal(d1));
    let times = |v: Point, k: f64| Point::new(v.x * k, v.y * k);
    out(times(n0, side));
    if kind == LineJoin::Round {
        let angle = match sine.atan2(cosine) {
            angle if angle.abs() < PI => angle,
            _ => PI * -side.signum(),
        };
        arc(times(n0, side.signum()), angle, side.abs(), &mut out);
    }
    out(times(n1, side));
}

/// The same as `join` for a turn that is part of a curve before and after a corner, all of it at
/// the same point. Returns the shortest that the segments can be, and leaves in `taken` what the
/// outer side takes from them. `None` if that side is not so simple.
fn curved(
    turn: Turn,
    [a, b]: [Point; 2],
    (side, miter_limit): (f64, f64),
    outer: &mut Vec<Point>,
    taken: &mut [f64; 2],
) -> Option<[f64; 2]> {
    let (d0, d1) = (turn.before, turn.after);
    let half = side.abs();
    // Positive when they go the same way as the whole turn.
    let sign = if side < 0.0 { 1.0 } else { -1.0 };
    let turns = [angle(d0, a), angle(a, b), angle(b, d1)].map(|t| t * sign);
    let total = turns[0] + turns[1] + turns[2];
    if !(-1e-9..=MAX_TURN).contains(&total) || turns.iter().any(|t| t.abs() > MAX_TURN) {
        return None;
    }
    let mut add = |d0: Point, d1: Point, kind: LineJoin| {
        // Lines that meet do it wherever that is.
        let limit = if kind == turn.join {
            miter_limit
        } else {
            f64::INFINITY
        };
        join(d0, d1, kind, side, limit, |v| outer.push(v));
    };
    // Between a round join and any other one there is this much, and beyond the sides of a segment
    // where a curve comes back.
    let sagitta = |angle: f64| half * angle * angle;
    let back = -turns[0].min(turns[1]).min(turns[2]).min(0.0);
    let is_smooth = sagitta(turns[1]) * 0.125 + sagitta(back) * 0.5 <= NOTICEABLE;
    if turn.join == LineJoin::Round || is_smooth {
        add(d0, d1, LineJoin::Round);
    } else {
        let miter = 1.0 / (turns[1] * 0.5).cos();
        let is_miter = turn.join == LineJoin::Miter && miter <= miter_limit;
        let back = -turns[0].min(turns[2]);
        if turns[1] < 0.0 || back > 0.0 && (!is_miter || back > turns[1]) {
            return None;
        }
        // A curve that comes back leaves the corner inside of the other rectangle, and only the
        // lines beside both segments count, as in a miter join.
        let around = |angle: f64| match angle < 0.0 {
            true => (LineJoin::Miter, half * (-angle * 0.5).tan()),
            false => (LineJoin::Round, 0.0),
        };
        let (kinds, setbacks) = (around(turns[0]), around(turns[2]));
        *taken = [kinds.1, setbacks.1];
        add(d0, a, kinds.0);
        add(a, b, turn.join);
        add(b, d1, setbacks.0);
    }
    // The normals that are not between those of both segments must fall inside of one of them.
    let middle = turns[0] + turns[1];
    let first = turns[0].min(middle).min(0.0);
    let last = turns[0].max(middle).max(total);
    let depth = |angle: f64| half * angle.clamp(0.0, PI * 0.5).sin();
    Some([
        depth(last).max(depth(-first)),
        depth(total - first).max(depth(last - total)),
    ])
}

/// The last joints of a stroke. The shapes of a drawing usually have the same few directions.
struct Joints([Joint; 8]);

impl Default for Joints {
    fn default() -> Self {
        // No direction is equal to this one.
        let none = Point::new(f64::NAN, f64::NAN);
        Self(std::array::from_fn(|_| Joint {
            turn: Turn::new(none, none, LineJoin::Miter, None),
            reach: None,
            setbacks: [Setback::default(); 2],
            is_left: false,
            is_full: false,
            inner: none,
            outer: Vec::new(),
        }))
    }
}

impl Joints {
    fn clear(&mut self) {
        self.0.iter_mut().for_each(|j| j.turn.before.x = f64::NAN);
    }

    #[inline]
    fn get(&mut self, turn: Turn, half: f64, miter_limit: f64) -> &Joint {
        let (d0, d1) = (turn.before, turn.after);
        let bits = [d0.x, d0.y, d1.x, d1.y].map(f64::to_bits);
        let mixed = bits.into_iter().fold(0u64, |h, b| h.rotate_left(17) ^ b);
        let joint = &mut self.0[(mixed.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 61) as usize];
        if joint.turn != turn {
            let outer = std::mem::take(&mut joint.outer);
            *joint = Joint::new(turn, half, miter_limit, outer);
        }
        joint
    }
}

/// Outline of a closed line, a single polygon: its outer side and, joined to it by a cut without
/// area, its inner side. It is the same for all the lines with the same directions, however long
/// their segments are, which is what the copies of a symbol have in common.
#[derive(Default)]
struct Ring {
    /// Direction of each segment, and whether the vertex at its start is smooth.
    turns: Vec<(Point, bool)>,
    tangents: Vec<Tangents>,
    /// Shortest that each segment can be.
    reach: Vec<f64>,
    /// What the line does at each vertex, and the outer sides of all of them.
    bends: Vec<Bend>,
    corners: Vec<Point>,
    /// Vertex of the line that each one of the polygon belongs to, and position relative to it.
    outline: Vec<(u32, Point)>,
    /// Left side of the outline while it is being built, and how it is at each vertex.
    left: Vec<(u32, Point)>,
    inners: Vec<Inner>,
    /// Whether no point is twice inside of the polygon.
    is_simple: bool,
    /// Directions and lengths of the line that is being painted.
    line: Vec<(Point, bool)>,
    lengths: Vec<f64>,
}

/// A [`Joint`] of a [`Ring`].
struct Bend {
    reach: Option<[f64; 2]>,
    setbacks: [Setback; 2],
    is_left: bool,
    is_full: bool,
    inner: Point,
    /// Outer side, among the corners of the ring.
    outer: Range<usize>,
}

impl Bend {
    /// Length of the segments before and after that the inner side is short of.
    fn setback(&self) -> f64 {
        let [before, _] = self.setbacks;
        if self.is_left {
            before.left
        } else {
            before.right
        }
    }
}

/// How the inner side of a closed line goes by a vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Inner {
    /// Through the point where the sides of both segments meet, which they reach.
    Meets,
    /// Through the vertex, as in [`Turn::pass`].
    Passes,
    /// Between two segments, each one with only what is nearer to it than to the other.
    Shared,
}

impl Ring {
    fn clear(&mut self) {
        self.turns.clear();
    }

    /// Finds out the directions of a closed line, and returns whether they are the last ones.
    fn measure(&mut self, points: &[Vertex], tangents: &[Tangents]) -> bool {
        self.line.clear();
        self.lengths.clear();
        let mut is_known = self.turns.len() == points.len() && self.tangents == tangents;
        for (i, Vertex { at: a, kind }) in points.iter().enumerate() {
            let b = points[if i + 1 < points.len() { i + 1 } else { 0 }].at;
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let length = length(dx, dy);
            let turn = (Point::new(dx / length, dy / length), *kind != Kind::Corner);
            is_known = is_known && self.turns[i] == turn;
            self.line.push(turn);
            self.lengths.push(length);
        }
        is_known
    }

    /// Finds out what the line that has been measured does at each vertex.
    fn turn(
        &mut self,
        tangents: &[Tangents],
        joints: &mut Joints,
        join: LineJoin,
        half: f64,
        miter_limit: f64,
    ) {
        std::mem::swap(&mut self.turns, &mut self.line);
        self.tangents.clear();
        self.tangents.extend_from_slice(tangents);
        let turns = &self.turns;
        self.bends.clear();
        self.corners.clear();
        self.reach.clear();
        self.reach.resize(turns.len(), 0.0);
        // The line is convex if it always turns to the same side and goes around once, that is, if
        // its direction starts to go up only once.
        let (mut left, mut right, mut rises) = (false, false, 0);
        let mut before = turns.len() - 1;
        for (i, &(d1, smooth)) in turns.iter().enumerate() {
            let d0 = turns[before].0;
            let joint = joints.get(
                turn_of(d0, d1, smooth, join, tangents.get(i)),
                half,
                miter_limit,
            );
            let from = self.corners.len();
            self.corners.extend_from_slice(&joint.outer);
            self.bends.push(Bend {
                reach: joint.reach,
                setbacks: joint.setbacks,
                is_left: joint.is_left,
                is_full: joint.is_full,
                inner: joint.inner,
                outer: from..self.corners.len(),
            });
            for (i, reach) in [before, i].into_iter().zip(joint.reach.unwrap_or_default()) {
                self.reach[i] = self.reach[i].max(reach);
            }
            let turn = cross(d0, d1);
            left |= turn > 0.0;
            right |= turn < 0.0;
            rises += usize::from(d0.y < 0.0 && d1.y >= 0.0);
            before = i;
        }
        // The joints at both ends of each segment have to fit in it.
        for (i, reach) in self.reach.iter_mut().enumerate() {
            let next = &self.bends[(i + 1) % self.bends.len()];
            let (first, last) = (self.bends[i].setbacks[1], next.setbacks[0]);
            *reach = reach
                .max(first.left + last.left)
                .max(first.right + last.right);
            if next.reach.is_none() {
                *reach = f64::INFINITY;
            }
        }
        self.is_simple = left != right && rises == 1;
        self.outline.clear();
    }

    fn fits(&self) -> bool {
        let mut lengths = self.lengths.iter().zip(&self.reach);
        lengths.all(|(length, reach)| length >= reach)
    }

    /// Decides how the inner side goes by each vertex.
    fn choose(&mut self, half: f64) {
        let n = self.bends.len();
        let mut inners = std::mem::take(&mut self.inners);
        inners.clear();
        // Whether two consecutive joints fit in the segment between them.
        let share = |i: usize| {
            let (first, last) = (&self.bends[i], &self.bends[(i + 1) % n]);
            first.setbacks[1].fits(last.setbacks[0], self.lengths[i])
        };
        for i in 0..n {
            let (before, after) = (self.lengths[(i + n - 1) % n], self.lengths[i]);
            let reaches = |r: [f64; 2]| r[0] <= before && r[1] <= after;
            let meets = self.bends[i].reach.is_some_and(reaches)
                && (i == 0 || inners[i - 1] == Inner::Passes || share(i - 1))
                && (i + 1 < n || inners[0] == Inner::Passes || share(i));
            inners.push(if meets { Inner::Meets } else { Inner::Passes });
        }
        let is_curve = |b: &Bend| b.is_full && b.reach.is_some();
        if self.is_simple && self.bends.iter().all(is_curve) {
            // Any point inside of a convex line is nearer to one of its segments.
            inners.fill(Inner::Shared);
        } else if let Some(start) = inners.iter().position(|i| *i == Inner::Meets) {
            let mut i = start;
            while i < start + n {
                let is_short = |i: usize| inners[i % n] == Inner::Passes;
                let count = (i..start + n).take_while(|i| is_short(*i)).count();
                if count > 0
                    && let Some(range) = self.shared(i..i + count, &inners, half)
                {
                    range.for_each(|i| inners[i % n] = Inner::Shared);
                }
                i += count.max(1);
            }
        }
        self.inners = inners;
    }

    /// Vertices, `range` among them, whose segments can have on the inner side only what is nearer
    /// to them than to the others without anything missing from the union. They all turn to the same
    /// side, by less than half a turn, so what is at that side of all the segments, or lines `i`
    /// from the one before to the one after, is a convex region `K`.
    ///
    /// Let `q` be a point that a segment paints at that side. If it is in `K`, the nearest line to
    /// `q` has it in its share. If it is not, the point of `K` nearest to `q` is on some line, which
    /// has `q` at its outer side, or on a vertex, whose join has it. In both cases it is not further
    /// than half of the width. Only the first and last lines go on beyond their segments, so it has
    /// to be checked that no `q` is in front of what is not there.
    fn shared(&self, range: Range<usize>, inners: &[Inner], half: f64) -> Option<Range<usize>> {
        const MOST: usize = 32;
        let n = self.bends.len();
        let is_left = self.bends[range.start % n].is_left;
        let is_good = |i: usize| {
            let bend = &self.bends[i % n];
            bend.is_left == is_left && bend.is_full && bend.reach.is_some()
        };
        if !range.clone().all(is_good) {
            return None;
        }
        // One more turn, so that the start can go back.
        let Range { mut start, mut end } = (range.start + n)..(range.end + n);
        loop {
            // Vertices from `start` to `end`, and segments from the one before to the last.
            if end - start > MOST.min(n - 2) {
                return None;
            }
            let ahead = |i: usize| self.turns[i % n].0;
            let (first, last) = (ahead(start - 1), ahead(end - 1));
            let side = |d: Point| {
                if is_left {
                    normal(d)
                } else {
                    negated(normal(d))
                }
            };
            let mut at = Point::new(0.0, 0.0);
            // Position of the last vertex, relative to the first one.
            let mut total = at;
            for i in start..end {
                let d = ahead(i);
                if dot(side(first), d) < 0.0 {
                    return None;
                }
                if i + 1 < end {
                    total = along(total, d, self.lengths[i % n]);
                }
            }
            // How far what is painted goes in front of the first and last lines.
            let (mut back, mut front) = (0.0f64, 0.0f64);
            let mut reach = |q: Point| {
                back = back.max(-dot(q, first));
                let from_last = Point::new(q.x - total.x, q.y - total.y);
                front = front.max(dot(from_last, last));
            };
            let mut paints = |a: Point, b: Point, d: Point| {
                for p in [a, b] {
                    reach(p);
                    reach(along(p, side(d), half));
                }
            };
            let [taken, given] = [start, end - 1].map(|i| self.bends[i % n].setback());
            paints(along(at, first, -taken), at, first);
            for i in start..end - 1 {
                let d = ahead(i);
                let next = along(at, d, self.lengths[i % n]);
                paints(at, next, d);
                at = next;
            }
            paints(total, along(total, last, given), last);
            // What the joints at the other ends of both segments may take from them.
            let most = |setback: Setback| setback.left.max(setback.right);
            let before = most(self.bends[(start - 1) % n].setbacks[1]);
            let after = most(self.bends[end % n].setbacks[0]);
            let is_short = [
                back > self.lengths[(start - 1) % n] - before,
                front > self.lengths[(end - 1) % n] - after,
            ];
            let can_grow = |i: usize| inners[i % n] == Inner::Meets && is_good(i);
            match is_short {
                [false, false] => return Some(start..end),
                [true, _] if can_grow(start - 1) => start -= 1,
                [_, true] if can_grow(end) => end += 1,
                _ => return None,
            }
        }
    }

    /// Computes the outline.
    fn build(&mut self, join: LineJoin, half: f64, miter_limit: f64) {
        self.choose(half);
        let n = self.bends.len();
        let (right, left) = (&mut self.outline, &mut self.left);
        right.clear();
        left.clear();
        // How much of the width has its share of the segment after a vertex, if they do not have it
        // all.
        let bends = &self.bends;
        let part = |i: usize| {
            let j = (i + 1) % n;
            if [self.inners[i], self.inners[j]] != [Inner::Shared; 2] {
                return None;
            }
            let part = self.lengths[i] / (bends[i].setback() + bends[j].setback());
            (part < 1.0).then_some(part)
        };
        let mut is_whole = part(n - 1).is_none();
        for (i, bend) in bends.iter().enumerate() {
            let at = i as u32;
            let (d0, (d1, smooth)) = (self.turns[(i + n - 1) % n].0, self.turns[i]);
            if self.inners[i] == Inner::Passes {
                let turn = turn_of(d0, d1, smooth, join, self.tangents.get(i));
                turn.pass(half, miter_limit, |is_left, v| match is_left {
                    true => left.push((at, v)),
                    false => right.push((at, v)),
                });
                is_whole = true;
                continue;
            }
            let (inner, outer) = match bend.is_left {
                true => (&mut *left, &mut *right),
                false => (&mut *right, &mut *left),
            };
            outer.extend(self.corners[bend.outer.clone()].iter().map(|v| (at, *v)));
            let part = part(i);
            if is_whole || part.is_none() {
                inner.push((at, bend.inner));
            }
            is_whole = part.is_none();
            if let Some(part) = part {
                let side = if bend.is_left { half } else { -half };
                let ahead = along(Point::new(0.0, 0.0), d1, bend.setback() * part);
                inner.push((at, along(ahead, normal(d1), side * part)));
            }
        }
        // Both sides are closed, and joined by a cut.
        let ends = [right.first().copied(), left.first().copied()];
        right.extend(ends.into_iter().flatten());
        right.extend(left.drain(..).rev());
    }
}

/// Turn at a vertex of a line.
fn turn_of(
    d0: Point,
    d1: Point,
    smooth: bool,
    join: LineJoin,
    tangents: Option<&Tangents>,
) -> Turn {
    // The offset of a curve turns like a round join.
    let kind = if smooth { LineJoin::Round } else { join };
    Turn::new(d0, d1, kind, tangents)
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
    tangents: &'a mut Vec<Tangents>,
    ribbon: &'a mut Ribbon,
    device: &'a mut Vec<Point>,
    joints: &'a mut Joints,
    ring: &'a mut Ring,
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
        let mut tangents = std::mem::take(self.tangents);
        points.clear();
        tangents.clear();
        let mut arrives = STRAIGHT;
        for (i, v) in line.iter().enumerate() {
            let p = self.before.transform_point(v.at);
            match (v.kind, points.last(), line.get(i + 1)) {
                (Kind::Leaving, Some(from), _) => {
                    tangents.resize(points.len(), [STRAIGHT; 2]);
                    tangents[points.len() - 1][1] = direction(from.at, p);
                    continue;
                }
                (Kind::Arriving, _, Some(to)) => {
                    arrives = direction(p, self.before.transform_point(to.at));
                    continue;
                }
                _ => {}
            }
            if points.last().is_none_or(|q| are_apart(p, q.at)) {
                points.push(Vertex { at: p, ..*v });
            }
            if arrives != STRAIGHT {
                tangents.resize(points.len(), [STRAIGHT; 2]);
                tangents[points.len() - 1][0] = arrives;
                arrives = STRAIGHT;
            }
        }
        if !tangents.is_empty() {
            tangents.resize(points.len(), [STRAIGHT; 2]);
        }
        if closed && points.len() > 1 {
            let (first, last) = (points[0].at, points[points.len() - 1].at);
            if !are_apart(first, last) {
                points.pop();
                if let Some([arrives, _]) = tangents.pop() {
                    tangents[0][0] = arrives;
                }
            }
        }
        let result = match points[..] {
            [] => Ok(()),
            // Only round caps make a point visible (§8.4.3.3).
            [center] if self.cap == LineCap::Round => self.disc(center.at),
            [_] => Ok(()),
            _ => self.segments(&points, &tangents, closed),
        };
        *self.points = points;
        *self.tangents = tangents;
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

    /// Strokes a closed line with a single polygon. Returns false, without having painted anything,
    /// if it is too long or too short.
    fn ring(&mut self, points: &[Vertex], tangents: &[Tangents]) -> NovaResult<bool> {
        if !(3..MAX_RING).contains(&points.len()) {
            return Ok(false);
        }
        let (ring, joints) = (&mut *self.ring, &mut *self.joints);
        let is_known = ring.measure(points, tangents);
        if !is_known {
            ring.turn(tangents, joints, self.join, self.half, self.miter_limit);
        }
        let fits = ring.fits();
        if !is_known || !fits {
            ring.build(self.join, self.half, self.miter_limit);
            if !fits {
                // The outline is only good for the lengths of this line.
                ring.clear();
            }
        }
        let mut polygon = std::mem::take(&mut self.ribbon.right);
        polygon.clear();
        polygon.extend(ring.outline.iter().map(|&(i, v)| {
            let p = points[i as usize].at;
            Point::new(p.x + v.x, p.y + v.y)
        }));
        let is_simple = ring.is_simple && fits;
        let result = self.emit(&polygon, is_simple);
        self.ribbon.right = polygon;
        result.map(|()| true)
    }

    fn segments(
        &mut self,
        points: &[Vertex],
        tangents: &[Tangents],
        closed: bool,
    ) -> NovaResult<()> {
        // §8.4.3.4 specifies a full disc. Past the end of a short segment a
        // point in the disc is closer to the next vertex. On a closed line the
        // nearest vertex's rectangles and outer sector therefore suffice. On
        // an open line the nearest point can instead be a butt-capped end.
        // Measure before the device transform so the disc scales with the pen.
        if self.join == LineJoin::Round && !closed && self.cap == LineCap::Butt {
            for triple in points.windows(3) {
                let v = triple[1];
                let short = |q: Point| length(q.x - v.at.x, q.y - v.at.y) < self.half;
                if v.kind == Kind::Corner && (short(triple[0].at) || short(triple[2].at)) {
                    self.disc(v.at)?;
                }
            }
        }
        if closed && self.ring(points, tangents)? {
            return Ok(());
        }
        let n = points.len();
        let count = if closed { n } else { n - 1 };
        let segment = |i: usize| {
            let (a, b) = (points[i % n].at, points[(i + 1) % n].at);
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            let length = length(dx, dy);
            (Point::new(dx / length, dy / length), length)
        };
        let first = segment(0);
        let (mut d, mut length) = first;
        if n > 2 || closed || !tangents.is_empty() {
            // Several polygons, or one that may cross itself.
            self.apart.iter_mut().for_each(|a| a.give_up());
        }
        match tangents.first() {
            Some([_, leaves]) if !closed && *leaves != STRAIGHT => {
                self.start_towards(points[0].at, *leaves, first)?;
            }
            _ => self.start(points[0].at, d, !closed),
        }
        for i in 0..count {
            let at = (i + 1) % n;
            let Vertex { at: end, kind } = points[at];
            // The offset of a curve turns like a round join.
            let kind = match kind {
                Kind::Corner => self.join,
                _ => LineJoin::Round,
            };
            let tangents = tangents.get(at);
            if i + 1 == count {
                match tangents {
                    // Closed lines are cut at their first point, where only the join is missing.
                    _ if closed => {
                        self.pass(end, Turn::new(d, first.0, kind, tangents));
                        self.finish(end, first.0, false)?;
                    }
                    Some([arrives, _]) if *arrives != STRAIGHT => {
                        self.finish_towards(end, (d, length), *arrives)?;
                    }
                    _ => self.finish(end, d, true)?,
                }
                break;
            }
            let (next, next_length) = segment(i + 1);
            let turn = Turn::new(d, next, kind, tangents);
            if self.ribbon.segments >= MAX_RIBBON {
                self.pass(end, turn);
                self.finish(end, next, false)?;
                self.start(end, next, false);
            } else if !self.bend(end, turn, length, next_length) {
                self.pass(end, turn);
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
            arc(n, PI, half, |v| ribbon.right.push(along(p, v, 1.0)));
        }
        ribbon.right.push(along(p, n, -half));
    }

    /// Starts an open line at `p` with a curve that leaves it in one direction, although its first
    /// segment has another one.
    fn start_towards(
        &mut self,
        p: Point,
        leaves: Point,
        (d, length): (Point, f64),
    ) -> NovaResult<()> {
        let half = self.half;
        let is_near = dot(leaves, d) > 0.0;
        match self.cap {
            // The half of the circle that is missing falls inside of the segment.
            LineCap::Round if is_near && length >= half => self.start(p, d, true),
            LineCap::Butt if is_near => {
                self.start(p, d, false);
                let (n, angle) = (normal(leaves), angle(leaves, d));
                let (side, n) = match angle > 0.0 {
                    true => (&mut self.ribbon.right, negated(n)),
                    false => (&mut self.ribbon.left, n),
                };
                let corner = side.pop();
                side.extend([p, along(p, n, half)]);
                arc(n, angle, half, |v| side.push(along(p, v, 1.0)));
                side.extend(corner);
            }
            _ => {
                self.start(p, leaves, true);
                self.finish(p, leaves, false)?;
                self.fan(p, leaves, d)?;
                self.start(p, d, false);
            }
        }
        Ok(())
    }

    /// Ends the ribbon at `p`, reached in the direction `d`.
    fn finish(&mut self, p: Point, d: Point, with_cap: bool) -> NovaResult<()> {
        let half = self.half;
        let n = normal(d);
        let right = &mut self.ribbon.right;
        let mut ahead = 0.0;
        if with_cap && self.cap == LineCap::Square {
            ahead = half;
        }
        let p = along(p, d, ahead);
        right.push(along(p, n, -half));
        if with_cap && self.cap == LineCap::Round {
            arc(negated(n), PI, half, |v| right.push(along(p, v, 1.0)));
        }
        right.push(along(p, n, half));
        self.close()
    }

    /// The same for an open line whose last curve arrives at its end in another direction.
    fn finish_towards(
        &mut self,
        p: Point,
        (d, length): (Point, f64),
        arrives: Point,
    ) -> NovaResult<()> {
        let half = self.half;
        let is_near = dot(d, arrives) > 0.0;
        match self.cap {
            LineCap::Round if is_near && length >= half => self.finish(p, d, true),
            LineCap::Butt if is_near => {
                let (n0, n1) = (normal(d), normal(arrives));
                let angle = angle(d, arrives);
                let right = &mut self.ribbon.right;
                right.push(along(p, n0, -half));
                if angle > 0.0 {
                    let out = |v| right.push(along(p, v, 1.0));
                    arc(negated(n0), angle, half, out);
                    right.extend([along(p, n1, -half), p]);
                } else {
                    right.extend([p, along(p, n1, half)]);
                    arc(n1, -angle, half, |v| right.push(along(p, v, 1.0)));
                }
                right.push(along(p, n0, half));
                self.close()
            }
            _ => {
                self.finish(p, d, false)?;
                self.fan(p, d, arrives)?;
                self.start(p, arrives, false);
                self.finish(p, arrives, true)
            }
        }
    }

    /// Emits the ribbon, whose right side goes around its end.
    fn close(&mut self) -> NovaResult<()> {
        let mut ribbon = std::mem::take(self.ribbon);
        ribbon.right.extend(ribbon.left.drain(..).rev());
        let result = self.emit(&ribbon.right, true);
        *self.ribbon = ribbon;
        result
    }

    /// Continues the ribbon through the vertex `p`, from a segment with some length to the next
    /// one, without any part of its outline being inside of it. Returns false, without changes,
    /// when that would not give the union of both segments and their join.
    fn bend(&mut self, p: Point, turn: Turn, l0: f64, l1: f64) -> bool {
        let joint = self.joints.get(turn, self.half, self.miter_limit);
        let ribbon = &mut *self.ribbon;
        let [before, after] = joint.setbacks;
        if joint.reach.is_none_or(|r| r[0] > l0 || r[1] > l1) || !ribbon.used.fits(before, l0) {
            return false;
        }
        let (outer, inner) = match joint.is_left {
            true => (&mut ribbon.right, &mut ribbon.left),
            false => (&mut ribbon.left, &mut ribbon.right),
        };
        let place = |v: &Point| Point::new(p.x + v.x, p.y + v.y);
        inner.push(place(&joint.inner));
        outer.extend(joint.outer.iter().map(place));
        ribbon.segments += 1;
        ribbon.used = after;
        true
    }

    /// The same in any case.
    fn pass(&mut self, p: Point, turn: Turn) {
        let ribbon = &mut *self.ribbon;
        ribbon.segments += 1;
        ribbon.used = Setback::default();
        turn.pass(self.half, self.miter_limit, |is_left, v| {
            let side = if is_left {
                &mut ribbon.left
            } else {
                &mut ribbon.right
            };
            side.push(along(p, v, 1.0));
        });
    }

    /// Round join as a polygon of its own.
    fn fan(&mut self, p: Point, d0: Point, d1: Point) -> NovaResult<()> {
        let is_left = cross(d0, d1) > 0.0;
        let side = if is_left { -self.half } else { self.half };
        let mut points = std::mem::take(&mut self.ribbon.right);
        points.clear();
        points.extend([p, along(p, normal(d0), side)]);
        join(d0, d1, LineJoin::Round, side, self.miter_limit, |v| {
            points.push(along(p, v, 1.0));
        });
        points.push(along(p, normal(d1), side));
        if !is_left {
            points.reverse();
        }
        let result = self.emit(&points, true);
        self.ribbon.right = points;
        result
    }
}

/// Points between both ends of the arc that starts in the direction `from` and turns by `angle`,
/// relative to its center, so that the polygon they form with it has the area of the sector.
fn arc(from: Point, angle: f64, radius: f64, mut out: impl FnMut(Point)) {
    let steps = arc_steps(radius, angle.abs());
    if steps < 2 {
        return;
    }
    let step = angle / steps as f64;
    // Both ends stay on the arc. The points in between are at `k` times the radius, where
    // `(n - 2) k² + 2 k = |angle| / sin |step|`.
    let area = angle.abs() / step.abs().sin();
    let inner = (steps - 2) as f64;
    let k = radius * (area / (1.0 + (1.0 + inner * area).sqrt()));
    for i in 1..steps {
        let (sin, cos) = (step * i as f64).sin_cos();
        out(Point::new(
            (from.x * cos - from.y * sin) * k,
            (from.x * sin + from.y * cos) * k,
        ));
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

    #[test]
    fn small_round_point_matches_the_full_outline() {
        let mut path = Path::new();
        path.move_to(1.0, 2.0);
        path.line_to(1.0, 2.0);
        let ctm = Matrix::new(0.5, -0.1, 0.2, 0.3, 8.0, 12.0);
        let mut style = StrokeStyle {
            line_cap: LineCap::Round,
            ..StrokeStyle::default()
        };
        let disc = small_disc(&path.verbs, &style, ctm).unwrap();
        let (full, _) = outline(&path, &style, ctm);
        assert_eq!(&full.verbs[..8], &disc);
        style.dash_array = vec![2.0, 1.0];
        assert!(small_disc(&path.verbs, &style, ctm).is_none());
        style.dash_array.clear();
        style.line_cap = LineCap::Square;
        assert!(small_disc(&path.verbs, &style, ctm).is_none());
    }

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
    fn a_round_join_extends_past_the_butt_cap_of_a_short_dash() {
        let mut path = Path::new();
        path.move_to(4.0, 16.0);
        path.line_to(16.0, 16.0);
        path.line_to(16.0, 28.0);
        let style = StrokeStyle {
            line_width: 10.0,
            line_join: LineJoin::Round,
            line_cap: LineCap::Butt,
            dash_array: vec![13.0, 20.0],
            ..StrokeStyle::default()
        };
        // One unit of dash after the join. The disc reaches five units.
        for scale in [1.0, 2.0] {
            let ctm = Matrix::new(1.0, 0.0, 0.0, scale, 0.0, 0.0);
            let coverage = mask(&outline(&path, &style, ctm).0);
            assert_eq!(coverage.get(17, (19.0 * scale) as i32), 1.0);
            assert_eq!(coverage.get(17, (22.0 * scale) as i32), 0.0);
        }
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
    fn corners_between_curves_join_their_tangents() {
        let mut seed = 23;
        let mut noise = || noise(&mut seed);
        for case in 0..160 {
            let count = 2 + case % 3;
            let spread = [40.0, 9.0][case / 2 % 2];
            let mut near = |spread: f64| {
                let mut at = || 32.0 + (noise() - 0.5) * spread;
                Point::new(at(), at())
            };
            let ends: Vec<Point> = (0..=count).map(|_| near(spread)).collect();
            let curves: Vec<[Point; 4]> = (0..count)
                .map(|i| [ends[i], near(spread), near(spread), ends[i + 1]])
                .collect();
            let join = LineJoin::from_pdf((case % 3) as i64);
            let style = StrokeStyle {
                line_width: [0.4, 1.5, 5.0, 12.0][case % 4],
                line_join: join,
                miter_limit: 6.0,
                ..StrokeStyle::default()
            };
            let closed = case % 5 == 0;
            let add = |path: &mut Path, [a, b, c, d]: [Point; 4], goes_on: bool| {
                if !goes_on {
                    path.move_to(a.x, a.y);
                }
                path.cubic_to(b.x, b.y, c.x, c.y, d.x, d.y);
            };
            let mut whole = Path::new();
            for (i, curve) in curves.iter().enumerate() {
                let mut curve = *curve;
                if closed && i + 1 == count {
                    curve[3] = ends[0];
                }
                add(&mut whole, curve, i > 0);
            }
            if closed {
                whole.close();
            }
            // Each curve and each corner on its own.
            let mut pieces = Path::new();
            let mut last: Vec<[Point; 4]> = curves.clone();
            if closed {
                last[count - 1][3] = ends[0];
            }
            for (i, curve) in last.iter().enumerate() {
                let mut path = Path::new();
                add(&mut path, *curve, false);
                pieces
                    .verbs
                    .extend(outline(&path, &style, Matrix::IDENTITY).0.verbs);
                if i + 1 == count && !closed {
                    break;
                }
                let next = last[(i + 1) % count];
                let p = curve[3];
                let (d0, d1) = (direction(curve[2], p), direction(next[0], next[1]));
                let (from, to) = (along(p, d0, -1e-3), along(p, d1, 1e-3));
                let mut path = Path::new();
                path.move_to(from.x, from.y);
                path.line_to(p.x, p.y);
                path.line_to(to.x, to.y);
                pieces
                    .verbs
                    .extend(outline(&path, &style, Matrix::IDENTITY).0.verbs);
            }
            let whole = outline(&whole, &style, Matrix::IDENTITY).0;
            let (whole, pieces) = (mask(&whole), mask(&pieces));
            for (x, y) in (0..SIZE * SIZE).map(|i| (i % SIZE, i / SIZE)) {
                let (a, b) = (whole.get(x, y), pieces.get(x, y));
                assert!(
                    (a - b).abs() < 0.02,
                    "case {case} ({x},{y}): {a} {b} {style:?}\n{last:?}"
                );
            }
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
    fn closed_lines_with_tight_turns_miss_nothing() {
        let mut seed = 41;
        let mut shared = 0;
        for case in 0..400 {
            // Ovals of any proportions with dents, some of them with sharp turns.
            let count = 5 + case % 37;
            let (a, b) = (3.0 + noise(&mut seed) * 20.0, 0.3 + noise(&mut seed) * 14.0);
            let dent = [0.0, 0.05, 0.4, 1.5][case / 2 % 4];
            let mut path = Path::new();
            let mut points = Vec::new();
            for i in 0..count {
                let angle = TAU * (i as f64 + noise(&mut seed) * 0.8) / count as f64;
                let (sin, cos) = angle.sin_cos();
                let dented = 1.0 + (noise(&mut seed) - 0.5) * dent;
                let (x, y) = (a * cos * dented, b * sin * dented);
                points.push(Point::new(
                    32.0 + 0.8 * x - 0.6 * y,
                    32.0 + 0.6 * x + 0.8 * y,
                ));
            }
            if case % 3 == 0 {
                points.reverse();
            }
            path.move_to(points[0].x, points[0].y);
            points[1..].iter().for_each(|p| path.line_to(p.x, p.y));
            path.close();
            let style = StrokeStyle {
                line_width: [1.0, 2.5, 6.0, 15.0][case % 4],
                line_join: [LineJoin::Miter, LineJoin::Round, LineJoin::Bevel][case / 3 % 3],
                miter_limit: 4.0,
                ..StrokeStyle::default()
            };
            let mut scratch = Scratch::default();
            let area = Rect::new(0.0, 0.0, f64::from(SIZE), f64::from(SIZE));
            let budget = Budget::default();
            stroke(
                &path.verbs,
                &style,
                Matrix::IDENTITY,
                area,
                &budget,
                &mut scratch,
                &mut Path::new(),
                None,
            )
            .unwrap();
            let inners = &scratch.ring.inners;
            shared += inners.iter().filter(|i| **i == Inner::Shared).count();
            let (max, _) = difference(&path, &style, Matrix::IDENTITY);
            // Round joins are not made of the same segments.
            let limit = if style.line_join == LineJoin::Round {
                0.04
            } else {
                1e-4
            };
            assert!(
                max < limit,
                "case {case}: {max} {inners:?}\n{style:?}\n{points:?}"
            );
        }
        assert!(shared > 1000, "{shared}");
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

    const RECT: Rect = Rect {
        x0: 0.0,
        y0: 0.0,
        x1: 64.0,
        y1: 64.0,
    };

    /// Whether the dashes of a path are replaced by their average.
    fn is_averaged(path: &Path, style: &StrokeStyle, ctm: Matrix) -> bool {
        let (scale, to_device) = measured(ctm).unwrap();
        let width = measured_width(style, scale);
        matches!(
            Dashing::new(&path.verbs, style, scale, width, to_device, RECT),
            Dashing::Average(_)
        )
    }

    /// Adds the area of a convex polygon inside of each pixel.
    fn add_areas(polygon: &[Point], pixels: &mut [f64]) {
        /// Part of a polygon where `inside`, which is linear, is not negative.
        fn cut(polygon: &[Point], inside: impl Fn(Point) -> f64) -> Vec<Point> {
            let mut out = Vec::new();
            for (i, &p) in polygon.iter().enumerate() {
                let q = polygon[(i + 1) % polygon.len()];
                let (a, b) = (inside(p), inside(q));
                if a >= 0.0 {
                    out.push(p);
                }
                if (a < 0.0) != (b < 0.0) {
                    let t = a / (a - b);
                    out.push(Point::new(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t));
                }
            }
            out
        }
        let bounds = extent(polygon);
        let range = |from: f64, to: f64| from.floor().max(0.0) as i32..(to.ceil() as i32).min(SIZE);
        for y in range(bounds.y0, bounds.y1) {
            let row = cut(polygon, |p| p.y - f64::from(y));
            let row = cut(&row, |p| f64::from(y + 1) - p.y);
            for x in range(bounds.x0, bounds.x1) {
                let piece = cut(&row, |p| p.x - f64::from(x));
                let piece = cut(&piece, |p| f64::from(x + 1) - p.x);
                let mut twice = 0.0;
                for (i, p) in piece.iter().enumerate() {
                    // From a near point, not to lose digits.
                    let (o, q) = (piece[0], piece[(i + 1) % piece.len()]);
                    twice += (p.x - o.x) * (q.y - o.y) - (q.x - o.x) * (p.y - o.y);
                }
                pixels[(y * SIZE + x) as usize] += twice.abs() * 0.5;
            }
        }
    }

    #[test]
    fn averages_are_not_noticed_in_any_pixel() {
        let mut seed = 77;
        let mut longest = 0.0f64;
        for case in 0..150 {
            let mut at = || 32.0 + (noise(&mut seed) - 0.5) * 50.0;
            let (a, b) = (Point::new(at(), at()), Point::new(at(), at()));
            let width = 0.02 * 1.6f64.powi(case % 14);
            let part = [0.05, 0.3, 0.5, 0.85][case as usize % 4];
            let ctm = match case % 3 {
                0 => Matrix::IDENTITY,
                1 => Matrix::new(0.8, 0.6, -0.6, 0.8, 12.0, -10.0),
                _ => Matrix::new(1.0, 0.1, 0.4, 0.3, -3.0, 9.0),
            };
            let mut style = StrokeStyle {
                line_width: width,
                ..StrokeStyle::default()
            };
            let mut path = Path::new();
            path.move_to(a.x, a.y);
            path.line_to(b.x, b.y);
            // About the longest period that is averaged.
            let mut period = 1.0;
            loop {
                style.dash_array = vec![period * part, period * (1.0 - part)];
                if is_averaged(&path, &style, ctm) {
                    break;
                }
                period *= 0.93;
            }
            longest = longest.max(period);
            let (whole, painted) = outline(&path, &style, ctm);
            // The exact area of each dash in each pixel. No two dashes overlap.
            let length = (b.x - a.x).hypot(b.y - a.y);
            let along = Point::new((b.x - a.x) / length, (b.y - a.y) / length);
            let corner = |d: f64, side: f64| {
                let (x, y) = (a.x + along.x * d, a.y + along.y * d);
                let far = width * 0.5 * side;
                ctm.transform_point(Point::new(x - along.y * far, y + along.x * far))
            };
            let mut exact = vec![0.0; (SIZE * SIZE) as usize];
            for i in 0..(length / period).ceil() as usize {
                let from = i as f64 * period;
                let to = (from + period * part).min(length);
                let dash = [(from, -1.0), (to, -1.0), (to, 1.0), (from, 1.0)];
                add_areas(&dash.map(|(d, side)| corner(d, side)), &mut exact);
            }
            let whole = mask(&whole);
            let mut max = 0.0f64;
            for (i, exact) in exact.iter().enumerate() {
                let i = i as i32;
                let ours = f64::from(whole.get(i % SIZE, i / SIZE)) * painted;
                max = max.max((ours - exact).abs());
            }
            assert!(
                max <= UNNOTICED + 1e-5,
                "case {case}: {max}, period {period}, {style:?}"
            );
        }
        assert!(longest > 100.0 * BLURRED_PERIOD, "{longest}");
    }

    #[test]
    fn only_lines_apart_are_averaged_beyond_the_usual_limit() {
        // Of a line so thin that a period of a twentieth of a pixel is not noticed.
        let style = StrokeStyle {
            line_width: 0.05,
            dash_array: vec![0.02, 0.03],
            ..StrokeStyle::default()
        };
        let lines = |points: &[[f64; 4]]| {
            let mut path = Path::new();
            for [x0, y0, x1, y1] in points {
                path.move_to(*x0, *y0);
                path.line_to(*x1, *y1);
            }
            path
        };
        let check = |path: &Path, expected| {
            assert_eq!(is_averaged(path, &style, Matrix::IDENTITY), expected);
            let load = dash_load(&path.verbs, &style, Matrix::IDENTITY, RECT);
            assert_eq!(load == 0, expected);
        };
        check(&lines(&[[5.0, 5.0, 50.0, 9.0]]), true);
        check(
            &lines(&[[5.0, 5.0, 50.0, 9.0], [5.0, 20.0, 50.0, 30.0]]),
            true,
        );
        // Crossed, and one over the other: what is painted twice depends on the phase.
        check(
            &lines(&[[5.0, 5.0, 50.0, 50.0], [5.0, 50.0, 50.0, 5.0]]),
            false,
        );
        check(
            &lines(&[[5.0, 5.0, 50.0, 5.0], [6.0, 5.02, 40.0, 5.02]]),
            false,
        );
        // Joins are not painted as the rest of the line.
        let mut corner = lines(&[[5.0, 5.0, 50.0, 5.0]]);
        corner.line_to(50.0, 50.0);
        check(&corner, false);
        let mut closed = lines(&[[5.0, 5.0, 50.0, 5.0]]);
        closed.close();
        check(&closed, false);
        let mut curve = Path::new();
        curve.move_to(5.0, 5.0);
        curve.cubic_to(20.0, 5.0, 40.0, 20.0, 50.0, 50.0);
        check(&curve, false);
        // Too many to compare them.
        let row = |i: usize| [5.0, 3.0 * i as f64, 50.0, 3.0 * i as f64];
        check(&lines(&(0..MAX_LINES).map(row).collect::<Vec<_>>()), true);
        check(&lines(&(0..=MAX_LINES).map(row).collect::<Vec<_>>()), false);
        // Caps are not as even as the dashes.
        let line = lines(&[[5.0, 5.0, 50.0, 9.0]]);
        for line_cap in [LineCap::Round, LineCap::Square] {
            let style = StrokeStyle {
                line_cap,
                ..style.clone()
            };
            assert!(!is_averaged(&line, &style, Matrix::IDENTITY));
        }
    }

    #[test]
    fn fine_dashes_that_cross_paint_the_same_in_any_direction() {
        for [dash, gap] in [[1.0, 1.0], [1.0, 3.0], [3.0, 7.0], [9.0, 1.0]] {
            let part = dash / (dash + gap);
            let both = 1.0 - (1.0 - part) * (1.0 - part);
            let style = StrokeStyle {
                line_width: 12.0,
                dash_array: vec![dash * 1e-6, gap * 1e-6],
                ..StrokeStyle::default()
            };
            let (mut max, mut squares, mut count) = (0.0f64, 0.0, 0.0);
            for case in 0..48 {
                let (sin, cos) = (f64::from(case % 24) * PI / 48.0).sin_cos();
                let turned = Matrix::new(cos, sin, -sin, cos, 0.0, 0.0);
                // The dashes are not as fine in one direction as in the other.
                let squeeze = [1.0, 0.6][case as usize / 24];
                let ctm = Matrix::new(squeeze, 0.0, 0.0, 1.0, 32.3, 31.6);
                let mut path = Path::new();
                for (a, b) in [((-60.0, 0.0), (60.0, 0.0)), ((0.0, -60.0), (0.0, 60.0))] {
                    let place = |(x, y)| turned.transform_point(Point::new(x, y));
                    let (a, b) = (place(a), place(b));
                    path.move_to(a.x, a.y);
                    path.line_to(b.x, b.y);
                }
                let (whole, painted) = outline(&path, &style, ctm);
                assert_eq!(painted, 1.0);
                let mask = mask(&whole);
                for i in 0..98 {
                    let across = f64::from(i % 7) * 0.6 - 2.0;
                    let along = f64::from(i / 7 % 7) * 0.6 - 2.0;
                    let is_crossing = i < 49;
                    let along = if is_crossing { along } else { along + 16.0 };
                    let at = turned.transform_point(Point::new(along, across));
                    let at = ctm.transform_point(at);
                    let found = f64::from(mask.get(at.x as i32, at.y as i32));
                    let far = (found - if is_crossing { both } else { part }).abs() * 255.0;
                    max = max.max(far);
                    squares += far * far;
                    count += 1.0;
                }
            }
            let usual = f64::sqrt(squares / count);
            assert!(max < 5.0 && usual < 0.6, "{part}: {max} {usual}");
        }
    }

    #[test]
    fn fine_dashes_that_overlap_are_not_averaged() {
        let style = |dash_array: Vec<f64>| StrokeStyle {
            line_width: 16.0,
            dash_array,
            ..StrokeStyle::default()
        };
        let mut cross = Path::new();
        for (a, b) in [((0.0, 32.0), (64.0, 32.0)), ((32.0, 0.0), (32.0, 64.0))] {
            cross.move_to(a.0, a.1);
            cross.line_to(b.0, b.1);
        }
        let mut twice = Path::new();
        for _ in 0..2 {
            twice.move_to(0.0, 32.0);
            twice.line_to(64.0, 32.0);
        }
        let mut corner = Path::new();
        corner.move_to(8.0, 32.0);
        corner.line_to(32.0, 32.0);
        corner.line_to(32.0, 64.0);
        for (dashes, part) in [
            (vec![1e-3, 1e-3], 0.5),
            (vec![1e-9, 3e-9], 0.25),
            (vec![1e-4], 0.5),
            // What is dashed is measured along all the period.
            (vec![1e-6, 2e-6, 5e-6, 2e-6], 0.6),
        ] {
            let style = style(dashes);
            let at = |path: &Path, x: i32, y: i32| {
                let (whole, painted) = outline(path, &style, Matrix::IDENTITY);
                // The average of some pixels, which a dash may cut.
                let mask = mask(&whole);
                let near = (0..4).map(|i| f64::from(mask.get(x + i % 2, y + i / 2)));
                near.sum::<f64>() / 4.0 * painted
            };
            let check = |path: &Path, x, y, expected: f64| {
                let found = at(path, x, y);
                assert!(
                    (found - expected).abs() < 0.01,
                    "{part} at {x} {y}: {found} {expected}"
                );
            };
            let both = 1.0 - (1.0 - part) * (1.0 - part);
            check(&cross, 31, 31, both);
            check(&cross, 26, 37, both);
            check(&cross, 10, 31, part);
            check(&cross, 31, 50, part);
            // Dashes over themselves hide nothing else.
            check(&twice, 31, 31, part);
            // Both lines reach the inside of the corner, and only a dash the outside.
            check(&corner, 28, 36, both);
            check(&corner, 36, 27, 0.0);
            check(&corner, 12, 31, part);
        }
        // Solid lines can be over others.
        let mut solid = style(vec![1e-3, 0.0]);
        assert!(is_averaged(&cross, &solid, Matrix::IDENTITY));
        solid.dash_array = vec![5e-4, 5e-4];
        assert!(!is_averaged(&cross, &solid, Matrix::IDENTITY));
        for line_cap in [LineCap::Round, LineCap::Square] {
            solid.line_cap = line_cap;
            assert!(is_averaged(&cross, &solid, Matrix::IDENTITY));
        }
    }

    #[test]
    fn dashes_that_replace_fine_ones_are_limited() {
        let style = StrokeStyle {
            line_width: 0.5,
            dash_array: vec![1e-7, 1e-7],
            ..StrokeStyle::default()
        };
        let zigzag = |count: u32, far: f64| {
            let mut path = Path::new();
            path.move_to(2.0, 2.0);
            for i in 0..count {
                let y = 2.0 + 60.0 * f64::from(i) / f64::from(count);
                path.line_to(if i % 2 == 0 { far } else { 2.0 }, y);
            }
            path
        };
        // Much longer than what is seen.
        let (whole, _) = outline(&zigzag(10, 1e12), &style, Matrix::IDENTITY);
        let made = whole.verbs.iter();
        let made = made.filter(|v| matches!(v, PathVerb::MoveTo(_))).count();
        assert!((1000..20_000).contains(&made), "{made}");
        // With too much to be seen, or in lines so wide that each dash takes long.
        for (path, line_width) in [(zigzag(9000, 60.0), 0.5), (zigzag(2000, 60.0), 90.0)] {
            let style = StrokeStyle {
                line_width,
                ..style.clone()
            };
            let result = stroke(
                &path.verbs,
                &style,
                Matrix::IDENTITY,
                RECT,
                &Budget::default(),
                &mut Scratch::default(),
                &mut Path::new(),
                None,
            );
            assert!(matches!(result, Err(NovaError::LimitExceeded(_))));
            assert_eq!(dash_load(&path.verbs, &style, Matrix::IDENTITY, RECT), 0);
        }
    }

    #[test]
    fn a_dash_array_of_zeros_is_a_solid_line() {
        let mut path = Path::new();
        path.move_to(10.0, 10.0);
        path.line_to(50.0, 10.0);
        path.line_to(50.0, 50.0);
        path.close();
        let solid = StrokeStyle {
            line_width: 6.0,
            ..StrokeStyle::default()
        };
        let zeros = StrokeStyle {
            dash_array: vec![0.0, 0.0],
            ..solid.clone()
        };
        let expected = outline(&path, &solid, Matrix::IDENTITY);
        let found = outline(&path, &zeros, Matrix::IDENTITY);
        assert_eq!(found.0.verbs, expected.0.verbs);
        assert_eq!(found.1, 1.0);
        let visible = Rect::new(0.0, 0.0, 64.0, 64.0);
        assert_eq!(dash_load(&path.verbs, &zeros, Matrix::IDENTITY, visible), 0);
    }

    #[test]
    fn dashes_are_counted_before_they_are_made() {
        let visible = Rect::new(0.0, 0.0, 64.0, 64.0);
        let style = StrokeStyle {
            line_width: 2.0,
            dash_array: vec![0.05, 0.05],
            ..StrokeStyle::default()
        };
        let mut path = Path::new();
        path.move_to(2.0, 32.0);
        path.line_to(62.0, 32.0);
        let load = |path: &Path, ctm| dash_load(&path.verbs, &style, ctm, visible);
        let count = |path: &Path| {
            let made = outline(path, &style, Matrix::IDENTITY).0.verbs;
            made.iter()
                .filter(|v| matches!(v, PathVerb::MoveTo(_)))
                .count()
        };
        let (made, counted) = (count(&path), load(&path, Matrix::IDENTITY));
        assert!((500..=700).contains(&made), "{made}");
        assert!((made..=4 * made).contains(&counted), "{counted} for {made}");
        // What is out of sight is not made, and moving without painting makes nothing.
        let mut long = Path::new();
        long.move_to(-1e12, 32.0);
        long.move_to(1e12, 32.0);
        long.line_to(-1e12, 32.0);
        assert!(load(&long, Matrix::IDENTITY) < 10 * counted);
        // Whatever the numbers are, there is a limit.
        for ctm in [
            Matrix::new(1e300, 0.0, 0.0, 1e300, 0.0, 0.0),
            Matrix::new(1e-300, 0.0, 0.0, 1e300, 0.0, 0.0),
            Matrix::new(f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0),
            Matrix::new(f64::INFINITY, 0.0, 0.0, 1.0, 0.0, 0.0),
            Matrix::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        ] {
            assert!(load(&long, ctm) <= 100 * MAX_DASHES, "{ctm:?}");
        }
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
