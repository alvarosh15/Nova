//! 2D vector paths (`f64`), adaptive cubic Bézier flattening, dash generation,
//! and ISO 32000-1 §8.4.3 user-space stroke expansion (caps, joins, miter limit,
//! and degenerate zero-length round-cap disks).

use crate::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillRule {
    NonZero,
    EvenOdd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineCap {
    Butt = 0,
    Round = 1,
    Square = 2,
}

impl LineCap {
    pub fn from_pdf(v: i64) -> Self {
        match v {
            1 => Self::Round,
            2 => Self::Square,
            _ => Self::Butt,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineJoin {
    Miter = 0,
    Round = 1,
    Bevel = 2,
}

impl LineJoin {
    pub fn from_pdf(v: i64) -> Self {
        match v {
            1 => Self::Round,
            2 => Self::Bevel,
            _ => Self::Miter,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StrokeStyle {
    pub line_width: f64,
    pub line_cap: LineCap,
    pub line_join: LineJoin,
    pub miter_limit: f64,
    pub dash_array: Vec<f64>,
    pub dash_phase: f64,
}

impl Default for StrokeStyle {
    fn default() -> Self {
        Self {
            line_width: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 10.0,
            dash_array: Vec::new(),
            dash_phase: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PathVerb {
    MoveTo(Point),
    LineTo(Point),
    CubicTo(Point, Point, Point),
    Close,
}

/// Vector path stored in `f64` precision.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Path {
    pub verbs: Vec<PathVerb>,
    current: Option<Point>,
    subpath_start: Option<Point>,
}

impl Path {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.verbs.is_empty()
    }

    pub fn clear(&mut self) {
        self.verbs.clear();
        self.current = None;
        self.subpath_start = None;
    }

    pub fn current_point(&self) -> Option<Point> {
        self.current
    }

    #[inline]
    pub fn move_to(&mut self, x: f64, y: f64) {
        let p = Point::new(x, y);
        self.verbs.push(PathVerb::MoveTo(p));
        self.current = Some(p);
        self.subpath_start = Some(p);
    }

    #[inline]
    pub fn line_to(&mut self, x: f64, y: f64) {
        let p = Point::new(x, y);
        if self.current.is_none() {
            self.move_to(x, y);
            return;
        }
        self.verbs.push(PathVerb::LineTo(p));
        self.current = Some(p);
    }

    #[inline]
    pub fn cubic_to(&mut self, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64) {
        if self.current.is_none() {
            self.move_to(x1, y1);
        }
        let p1 = Point::new(x1, y1);
        let p2 = Point::new(x2, y2);
        let p3 = Point::new(x3, y3);
        self.verbs.push(PathVerb::CubicTo(p1, p2, p3));
        self.current = Some(p3);
    }

    #[inline]
    pub fn close(&mut self) {
        if let Some(start) = self.subpath_start {
            self.verbs.push(PathVerb::Close);
            self.current = Some(start);
        }
    }

    /// PDF `x y w h re` operator: `x y m, (x+w) y l, (x+w) (y+h) l, x (y+h) l, h`.
    pub fn push_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.move_to(x, y);
        self.line_to(x + w, y);
        self.line_to(x + w, y + h);
        self.line_to(x, y + h);
        self.close();
    }

    pub fn transform(&self, m: Matrix) -> Self {
        let mut out = Self {
            verbs: Vec::with_capacity(self.verbs.len()),
            current: self.current.map(|p| m.transform_point(p)),
            subpath_start: self.subpath_start.map(|p| m.transform_point(p)),
        };
        for &v in &self.verbs {
            let tv = match v {
                PathVerb::MoveTo(p) => PathVerb::MoveTo(m.transform_point(p)),
                PathVerb::LineTo(p) => PathVerb::LineTo(m.transform_point(p)),
                PathVerb::CubicTo(p1, p2, p3) => PathVerb::CubicTo(
                    m.transform_point(p1),
                    m.transform_point(p2),
                    m.transform_point(p3),
                ),
                PathVerb::Close => PathVerb::Close,
            };
            out.verbs.push(tv);
        }
        out
    }

    pub fn bounds(&self) -> Option<Rect> {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut any = false;
        let mut include = |p: Point| {
            if p.x.is_finite() && p.y.is_finite() {
                min_x = min_x.min(p.x);
                min_y = min_y.min(p.y);
                max_x = max_x.max(p.x);
                max_y = max_y.max(p.y);
                any = true;
            }
        };
        for &v in &self.verbs {
            match v {
                PathVerb::MoveTo(p) | PathVerb::LineTo(p) => include(p),
                PathVerb::CubicTo(p1, p2, p3) => {
                    include(p1);
                    include(p2);
                    include(p3);
                }
                PathVerb::Close => {}
            }
        }
        if any {
            Some(Rect {
                x0: min_x,
                y0: min_y,
                x1: max_x,
                y1: max_y,
            })
        } else {
            None
        }
    }
}

/// A flattened polyline subpath (already converted from Bézier curves to straight segments).
#[derive(Debug, Clone)]
pub struct Polyline {
    pub points: Vec<Point>,
    pub closed: bool,
}

const MAX_BEZIER_DEPTH: u32 = 12;

/// Shared by flattening, dashing, stroke scratch space and emitted polygons.
/// Charge capacity growth before asking the allocator, including spare slots.
struct GeometryBudget(usize);

impl GeometryBudget {
    fn exceeded() -> NovaError {
        NovaError::LimitExceeded("path geometry exceeds memory budget".into())
    }

    fn reserve<T>(&mut self, vec: &mut Vec<T>, count: usize) -> NovaResult<()> {
        let needed = vec.len().checked_add(count).ok_or_else(Self::exceeded)?;
        let cap = vec.capacity();
        if needed <= cap {
            return Ok(());
        }
        let available = self.0 / size_of::<T>();
        if needed - cap > available {
            return Err(Self::exceeded());
        }
        let growth = cap.max(needed - cap).min(available);
        self.0 -= growth * size_of::<T>();
        vec.try_reserve_exact(cap - vec.len() + growth)
            .map_err(|_| Self::exceeded())
    }

    fn push<T>(&mut self, vec: &mut Vec<T>, value: T) -> NovaResult<()> {
        self.reserve(vec, 1)?;
        vec.push(value);
        Ok(())
    }
}

/// Flatten a cubic Bézier curve into `out` (appending endpoints, excluding `p0`).
pub fn flatten_cubic(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    tolerance: f64,
    out: &mut Vec<Point>,
) {
    let Ok(()) = visit_cubic(p0, p1, p2, p3, tolerance, &mut |p| {
        out.push(p);
        Ok::<_, std::convert::Infallible>(())
    });
}

fn visit_cubic<E>(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    tolerance: f64,
    emit: &mut impl FnMut(Point) -> Result<(), E>,
) -> Result<(), E> {
    if !p0.x.is_finite()
        || !p0.y.is_finite()
        || !p1.x.is_finite()
        || !p1.y.is_finite()
        || !p2.x.is_finite()
        || !p2.y.is_finite()
        || !p3.x.is_finite()
        || !p3.y.is_finite()
    {
        return Ok(());
    }
    let tol = tolerance.max(1e-6);
    let tol2 = tol * tol * 16.0;
    flatten_cubic_rec(p0, p1, p2, p3, tol2, 0, emit)
}

fn flatten_cubic_rec<E>(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    tol2_16: f64,
    depth: u32,
    emit: &mut impl FnMut(Point) -> Result<(), E>,
) -> Result<(), E> {
    // Exact upper bound on deviation of cubic Bézier from chord p0->p3:
    // max_t |B(t) - L(t)| <= (3/4) * max(|p1 - (2p0+p3)/3|, |p2 - (p0+2p3)/3|)
    // Using 16 * d^2 <= tol2_16 avoids sqrt.
    let ux = 3.0 * p1.x - 2.0 * p0.x - p3.x;
    let uy = 3.0 * p1.y - 2.0 * p0.y - p3.y;
    let vx = 3.0 * p2.x - p0.x - 2.0 * p3.x;
    let vy = 3.0 * p2.y - p0.y - 2.0 * p3.y;
    let err = (ux * ux + uy * uy).max(vx * vx + vy * vy);

    if err <= tol2_16 || depth >= MAX_BEZIER_DEPTH {
        return emit(p3);
    }

    let p01 = midpoint(p0, p1);
    let p12 = midpoint(p1, p2);
    let p23 = midpoint(p2, p3);
    let p012 = midpoint(p01, p12);
    let p123 = midpoint(p12, p23);
    let p0123 = midpoint(p012, p123);

    flatten_cubic_rec(p0, p01, p012, p0123, tol2_16, depth + 1, emit)?;
    flatten_cubic_rec(p0123, p123, p23, p3, tol2_16, depth + 1, emit)
}

#[inline]
fn midpoint(a: Point, b: Point) -> Point {
    Point::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y))
}

/// Flattens a `Path` into polylines with the given flatness `tolerance` (in path coordinates).
pub fn flatten_path(path: &Path, tolerance: f64, budget: &Budget) -> NovaResult<Vec<Polyline>> {
    flatten_with_budget(
        path,
        tolerance,
        &mut GeometryBudget(budget.max_memory_bytes),
    )
}

fn flatten_with_budget(
    path: &Path,
    tolerance: f64,
    memory: &mut GeometryBudget,
) -> NovaResult<Vec<Polyline>> {
    let mut subpaths = Vec::new();
    let mut points = Vec::<Point>::new();
    for &verb in &path.verbs {
        if matches!(verb, PathVerb::MoveTo(_) | PathVerb::Close) && !points.is_empty() {
            memory.push(
                &mut subpaths,
                Polyline {
                    points: std::mem::take(&mut points),
                    closed: matches!(verb, PathVerb::Close),
                },
            )?;
        }
        match verb {
            PathVerb::MoveTo(p) | PathVerb::LineTo(p) => {
                if p.x.is_finite() && p.y.is_finite() {
                    memory.push(&mut points, p)?;
                }
            }
            PathVerb::CubicTo(p1, p2, p3) => {
                if let Some(&p0) = points.last() {
                    visit_cubic(p0, p1, p2, p3, tolerance, &mut |p| {
                        memory.push(&mut points, p)
                    })?;
                }
            }
            PathVerb::Close => {}
        }
    }
    if !points.is_empty() {
        memory.push(
            &mut subpaths,
            Polyline {
                points,
                closed: false,
            },
        )?;
    }
    Ok(subpaths)
}

/// Applies PDF dash pattern (`ISO 32000-1 §8.4.3.6`) to flattened polylines.
/// Returns `Ok(None)` if no dashing is needed (solid stroke).
/// Enforces a hard dash-segment cap to avoid hostile dash bombs.
pub fn apply_dashes(
    subpaths: &[Polyline],
    dash_array: &[f64],
    dash_phase: f64,
    max_segments: usize,
) -> NovaResult<Option<Vec<Polyline>>> {
    dash_with_budget(
        subpaths,
        dash_array,
        dash_phase,
        max_segments,
        &mut GeometryBudget(usize::MAX),
    )
}

fn dash_with_budget(
    subpaths: &[Polyline],
    dash_array: &[f64],
    dash_phase: f64,
    max_segments: usize,
    memory: &mut GeometryBudget,
) -> NovaResult<Option<Vec<Polyline>>> {
    if dash_array.is_empty() {
        return Ok(None);
    }
    // Validate finite non-negative entries and positive period.
    let mut pattern = Vec::new();
    let copies = if dash_array.len().is_multiple_of(2) {
        1
    } else {
        2
    };
    memory.reserve(
        &mut pattern,
        dash_array
            .len()
            .checked_mul(copies)
            .ok_or_else(GeometryBudget::exceeded)?,
    )?;
    for &d in dash_array {
        if !d.is_finite() || d < 0.0 {
            return Ok(None);
        }
        pattern.push(d);
    }
    if pattern.len() % 2 == 1 {
        let len = pattern.len();
        pattern.extend_from_within(0..len);
    }
    let period: f64 = pattern.iter().sum();
    if !period.is_finite() || period <= 0.0 {
        return Ok(None);
    }

    // Normalize starting phase into [0, period).
    let mut phase = dash_phase.rem_euclid(period);
    if !phase.is_finite() {
        phase = 0.0;
    }

    let mut start_idx = 0usize;
    while start_idx + 1 < pattern.len() && phase >= pattern[start_idx] {
        phase -= pattern[start_idx];
        start_idx += 1;
    }
    let start_rem = (pattern[start_idx] - phase).max(0.0);

    let mut out = Vec::new();
    let mut emit = |memory: &mut GeometryBudget, points: Vec<Point>, closed: bool| {
        if out.len() >= max_segments {
            return Err(NovaError::LimitExceeded(
                "dash expansion exceeded segment budget".into(),
            ));
        }
        memory.push(&mut out, Polyline { points, closed })
    };

    for sp in subpaths {
        if sp.points.is_empty() {
            continue;
        }
        if sp.points.len() == 1 {
            // Degenerate single point subpath: stays visible if dash starts ON.
            if start_idx.is_multiple_of(2) {
                let mut dot = Vec::new();
                memory.push(&mut dot, sp.points[0])?;
                emit(memory, dot, sp.closed)?;
            }
            continue;
        }

        let mut idx = start_idx;
        let mut rem = start_rem;
        let mut on = idx.is_multiple_of(2);
        let mut active: Vec<Point> = Vec::new();
        if on {
            memory.push(&mut active, sp.points[0])?;
        }

        let edge_count = if sp.closed {
            sp.points.len()
        } else {
            sp.points.len() - 1
        };

        for e in 0..edge_count {
            let a = sp.points[e];
            let b = sp.points[(e + 1) % sp.points.len()];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let seg_len = dx.hypot(dy);
            if !seg_len.is_finite() || seg_len <= 0.0 {
                continue;
            }
            let mut walked = 0.0;
            while walked < seg_len {
                let step = rem.min(seg_len - walked);
                let next_walked = walked + step;
                let t = (next_walked / seg_len).min(1.0);
                let pt = Point::new(a.x + dx * t, a.y + dy * t);
                if on {
                    if active.is_empty() {
                        let t0 = (walked / seg_len).min(1.0);
                        memory.push(&mut active, Point::new(a.x + dx * t0, a.y + dy * t0))?;
                    }
                    memory.push(&mut active, pt)?;
                }
                walked = next_walked;
                rem -= step;

                if rem <= 1e-12 {
                    if on && !active.is_empty() {
                        emit(memory, std::mem::take(&mut active), false)?;
                    }
                    // Advance pattern index (skip zero-length gaps/dashes safely, guarding full cycle).
                    let mut spins = 0;
                    loop {
                        idx = (idx + 1) % pattern.len();
                        on = idx.is_multiple_of(2);
                        rem = pattern[idx];
                        spins += 1;
                        if rem > 0.0 {
                            break;
                        }
                        if on {
                            // A zero-length ON dash paints a round-cap dot.
                            let mut dot = Vec::new();
                            memory.reserve(&mut dot, 2)?;
                            dot.extend([pt, pt]);
                            emit(memory, dot, false)?;
                        }
                        if spins >= pattern.len() {
                            break;
                        }
                    }
                    if on && walked < seg_len {
                        memory.push(&mut active, pt)?;
                    }
                }
            }
        }
        if on && !active.is_empty() {
            emit(memory, active, false)?;
        }
    }

    Ok(Some(out))
}

/// Expands a user-space path into filled outline polygons (ready to be transformed by CTM
/// and filled with `FillRule::NonZero`).
///
/// Follows ISO 32000-1 §8.4.3:
/// - Line width, caps, joins, miter limit, and dashes operate in user space so non-uniform
///   or skewed CTMs automatically transform the stroke accurately.
/// - Zero-length subpaths render a filled circle ONLY when `LineCap::Round` is set (§8.4.3.3).
pub fn expand_stroke(
    path: &Path,
    style: &StrokeStyle,
    ctm: Matrix,
    budget: &Budget,
) -> NovaResult<Path> {
    let mut out = Path::new();
    if path.is_empty() || !style.line_width.is_finite() || style.line_width < 0.0 {
        return Ok(out);
    }

    // Compute user-space flatness so device-space error stays <= ~0.2 px.
    let sx = ctm.a.hypot(ctm.b);
    let sy = ctm.c.hypot(ctm.d);
    let max_scale = sx.max(sy).max(1e-6);
    let user_tol = (0.2 / max_scale).clamp(1e-6, 1.0);

    // PDF hairline: line_width == 0 means 1 device pixel wide.
    let effective_width = if style.line_width == 0.0 {
        1.0 / max_scale
    } else {
        style.line_width
    };
    let half_w = 0.5 * effective_width;

    let mut memory = GeometryBudget(budget.max_memory_bytes);
    let flattened = flatten_with_budget(path, user_tol, &mut memory)?;
    let max_dashes = 2_000_000;
    let polylines = match dash_with_budget(
        &flattened,
        &style.dash_array,
        style.dash_phase,
        max_dashes,
        &mut memory,
    )? {
        Some(dashed) => dashed,
        None => flattened,
    };

    let mut outline = Outline {
        path: &mut out,
        memory,
    };
    for sp in &polylines {
        expand_polyline_stroke(sp, half_w, style, user_tol, &mut outline)?;
    }

    Ok(out)
}

struct Outline<'a> {
    path: &'a mut Path,
    memory: GeometryBudget,
}

impl Outline<'_> {
    fn piece(&mut self, verbs: usize) -> NovaResult<&mut Path> {
        self.memory.reserve(&mut self.path.verbs, verbs)?;
        Ok(self.path)
    }
}

fn expand_polyline_stroke(
    sp: &Polyline,
    half_w: f64,
    style: &StrokeStyle,
    tol: f64,
    out: &mut Outline<'_>,
) -> NovaResult<()> {
    if sp.points.is_empty() {
        return Ok(());
    }

    // Deduplicate consecutive identical points while detecting degenerate zero-length subpaths.
    let mut pts: Vec<Point> = Vec::new();
    out.memory.reserve(&mut pts, sp.points.len())?;
    for &p in &sp.points {
        if pts
            .last()
            .is_none_or(|&prev| (p.x - prev.x).hypot(p.y - prev.y) > 1e-12)
        {
            pts.push(p);
        }
    }
    if sp.closed
        && pts.len() > 1
        && (pts[0].x - pts[pts.len() - 1].x).hypot(pts[0].y - pts[pts.len() - 1].y) <= 1e-12
    {
        pts.pop();
    }

    // Degenerate zero-length subpath: ISO 32000-1 §8.4.3.3 — ONLY round caps paint a disk.
    if pts.len() < 2 {
        if style.line_cap == LineCap::Round {
            let c = pts[0];
            push_circle(out, c, half_w, tol)?;
        }
        return Ok(());
    }

    let n = pts.len();
    let seg_count = if sp.closed { n } else { n - 1 };

    // Unit direction and left-hand unit normal for each segment.
    let mut dirs: Vec<Point> = Vec::new();
    out.memory.reserve(&mut dirs, seg_count)?;
    let mut norms: Vec<Point> = Vec::new();
    out.memory.reserve(&mut norms, seg_count)?;
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = dx.hypot(dy).max(1e-15);
        let ux = dx / len;
        let uy = dy / len;
        dirs.push(Point::new(ux, uy));
        norms.push(Point::new(-uy, ux));
    }

    // Emit each straight segment as an offset quad + explicit joins & caps.
    // Using individual convex quads + join wedges + caps (all filled NonZero) avoids
    // self-intersecting offset loop artifacts on sharp acute corners!
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let nx = norms[i].x * half_w;
        let ny = norms[i].y * half_w;
        // Traverse the right edge forward and the left edge backward.
        let piece = out.piece(5)?;
        piece.move_to(a.x - nx, a.y - ny);
        piece.line_to(b.x - nx, b.y - ny);
        piece.line_to(b.x + nx, b.y + ny);
        piece.line_to(a.x + nx, a.y + ny);
        piece.close();
    }

    // Joins
    let join_count = if sp.closed { seg_count } else { seg_count - 1 };
    for i in 0..join_count {
        let prev = i;
        let next = (i + 1) % seg_count;
        let v = pts[(i + 1) % n];
        push_join(
            out,
            v,
            dirs[prev],
            norms[prev],
            dirs[next],
            norms[next],
            half_w,
            style.line_join,
            style.miter_limit,
            tol,
        )?;
    }

    // Caps on open subpaths
    if !sp.closed {
        let start = pts[0];
        let end = pts[n - 1];
        push_cap(
            out,
            start,
            Point::new(-dirs[0].x, -dirs[0].y),
            Point::new(-norms[0].x, -norms[0].y),
            half_w,
            style.line_cap,
            tol,
        )?;
        push_cap(
            out,
            end,
            dirs[seg_count - 1],
            norms[seg_count - 1],
            half_w,
            style.line_cap,
            tol,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_join(
    out: &mut Outline<'_>,
    v: Point,
    d0: Point,
    n0: Point,
    d1: Point,
    n1: Point,
    half_w: f64,
    join: LineJoin,
    miter_limit: f64,
    tol: f64,
) -> NovaResult<()> {
    // Cross product of d0 x d1 determines turn direction.
    let cross = d0.x * d1.y - d0.y * d1.x;
    let dot = (d0.x * d1.x + d0.y * d1.y).clamp(-1.0, 1.0);
    if cross.abs() < 1e-10 && dot > 0.0 {
        return Ok(()); // Collinear forward
    }

    // Outer side normals: if turning left (cross > 0), outer side is -n; if right (cross < 0), +n.
    let sign = if cross > 0.0 { -1.0 } else { 1.0 };
    let on0 = Point::new(n0.x * sign, n0.y * sign);
    let on1 = Point::new(n1.x * sign, n1.y * sign);
    let p0 = Point::new(v.x + on0.x * half_w, v.y + on0.y * half_w);
    let p1 = Point::new(v.x + on1.x * half_w, v.y + on1.y * half_w);

    match join {
        LineJoin::Bevel => {
            push_triangle(out, v, p0, p1)?;
        }
        LineJoin::Round => {
            push_arc_wedge(out, v, on0, on1, half_w, cross > 0.0, tol)?;
        }
        LineJoin::Miter => {
            // ISO 32000-1 §8.4.3.5: miter_length / line_width = 1 / sin(phi / 2),
            // where phi is interior angle between -d0 and d1: cos(phi) = -dot,
            // so sin(phi / 2) = sqrt((1 + dot) / 2).
            let sin_half = ((1.0 + dot) * 0.5).max(0.0).sqrt();
            if sin_half > 1e-9 && (1.0 / sin_half) <= miter_limit.max(1.0) {
                // Intersection of lines through p0 along d0 and through p1 along d1:
                // p0 + t * d0 = p1 + u * d1 => t = ((p1 - p0) x d1) / (d0 x d1)
                if cross.abs() > 1e-12 {
                    let t = ((p1.x - p0.x) * d1.y - (p1.y - p0.y) * d1.x) / cross;
                    let miter = Point::new(p0.x + t * d0.x, p0.y + t * d0.y);
                    if miter.x.is_finite() && miter.y.is_finite() {
                        push_quad_ccw(out, v, p0, miter, p1)?;
                        return Ok(());
                    }
                }
            }
            push_triangle(out, v, p0, p1)?;
        }
    }
    Ok(())
}

fn push_cap(
    out: &mut Outline<'_>,
    p: Point,
    dir: Point,
    norm: Point,
    half_w: f64,
    cap: LineCap,
    tol: f64,
) -> NovaResult<()> {
    match cap {
        LineCap::Butt => {}
        LineCap::Square => {
            let nx = norm.x * half_w;
            let ny = norm.y * half_w;
            let dx = dir.x * half_w;
            let dy = dir.y * half_w;
            let piece = out.piece(5)?;
            piece.move_to(p.x - nx, p.y - ny);
            piece.line_to(p.x - nx + dx, p.y - ny + dy);
            piece.line_to(p.x + nx + dx, p.y + ny + dy);
            piece.line_to(p.x + nx, p.y + ny);
            piece.close();
        }
        LineCap::Round => {
            let n_pos = norm;
            let n_neg = Point::new(-norm.x, -norm.y);
            // The outward semicircle runs clockwise from +norm to -norm.
            push_arc_wedge(out, p, n_pos, n_neg, half_w, false, tol)?;
        }
    }
    Ok(())
}

fn push_triangle(out: &mut Outline<'_>, a: Point, b: Point, c: Point) -> NovaResult<()> {
    let out = out.piece(4)?;
    let area2 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    out.move_to(a.x, a.y);
    if area2 >= 0.0 {
        out.line_to(b.x, b.y);
        out.line_to(c.x, c.y);
    } else {
        out.line_to(c.x, c.y);
        out.line_to(b.x, b.y);
    }
    out.close();
    Ok(())
}

fn push_quad_ccw(out: &mut Outline<'_>, a: Point, b: Point, c: Point, d: Point) -> NovaResult<()> {
    let out = out.piece(5)?;
    let area2 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    out.move_to(a.x, a.y);
    if area2 >= 0.0 {
        out.line_to(b.x, b.y);
        out.line_to(c.x, c.y);
        out.line_to(d.x, d.y);
    } else {
        out.line_to(d.x, d.y);
        out.line_to(c.x, c.y);
        out.line_to(b.x, b.y);
    }
    out.close();
    Ok(())
}

fn push_arc_wedge(
    out: &mut Outline<'_>,
    center: Point,
    n0: Point,
    n1: Point,
    radius: f64,
    ccw: bool,
    tol: f64,
) -> NovaResult<()> {
    let a0 = n0.y.atan2(n0.x);
    let a1 = n1.y.atan2(n1.x);
    let mut sweep = a1 - a0;
    if ccw {
        if sweep <= 0.0 {
            sweep += 2.0 * PI;
        }
    } else if sweep >= 0.0 {
        sweep -= 2.0 * PI;
    }

    let steps = arc_steps(radius, sweep.abs(), tol);
    let out = out.piece(steps + 3)?;
    out.move_to(center.x, center.y);
    if ccw {
        for i in 0..=steps {
            let ang = a0 + sweep * (i as f64 / steps as f64);
            out.line_to(center.x + radius * ang.cos(), center.y + radius * ang.sin());
        }
    } else {
        // Emit CCW so every stroke piece has consistent positive winding!
        for i in (0..=steps).rev() {
            let ang = a0 + sweep * (i as f64 / steps as f64);
            out.line_to(center.x + radius * ang.cos(), center.y + radius * ang.sin());
        }
    }
    out.close();
    Ok(())
}

fn push_circle(out: &mut Outline<'_>, center: Point, radius: f64, tol: f64) -> NovaResult<()> {
    let steps = arc_steps(radius, 2.0 * PI, tol).max(8);
    let out = out.piece(steps + 1)?;
    for i in 0..steps {
        let ang = 2.0 * PI * (i as f64 / steps as f64);
        let x = center.x + radius * ang.cos();
        let y = center.y + radius * ang.sin();
        if i == 0 {
            out.move_to(x, y);
        } else {
            out.line_to(x, y);
        }
    }
    out.close();
    Ok(())
}

fn arc_steps(radius: f64, abs_sweep: f64, tol: f64) -> usize {
    if radius <= 0.0 || !radius.is_finite() {
        return 1;
    }
    let ratio = (1.0 - (tol / radius).min(0.5)).clamp(-1.0, 1.0);
    let max_angle = (2.0 * ratio.acos()).max(0.05);
    ((abs_sweep / max_angle).ceil() as usize).clamp(2, 64)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Check each polygon's orientation and independently count signed
    // crossings at a probe in the overlap.
    fn winding(out: &Path, probe: Point, sign: f64) -> i32 {
        let polygons = flatten_path(out, 0.1, &Budget::default()).unwrap();
        let mut count = 0;
        for poly in polygons {
            assert!(poly.closed);
            let mut area = 0.;
            for (a, b) in poly.points.iter().zip(poly.points.iter().cycle().skip(1)) {
                area += a.x * b.y - a.y * b.x;
                let side = (b.x - a.x) * (probe.y - a.y) - (b.y - a.y) * (probe.x - a.x);
                if a.y <= probe.y && b.y > probe.y && side > 0. {
                    count += 1;
                }
                if a.y > probe.y && b.y <= probe.y && side < 0. {
                    count -= 1;
                }
            }
            assert!(area * sign > 0., "{poly:?}");
        }
        count
    }

    #[test]
    fn overlapping_round_caps_and_dot_preserve_coverage() {
        let mut path = Path::new();
        path.move_to(0., 0.);
        path.line_to(4., 0.);
        path.move_to(5., 0.);
        path.line_to(9., 0.);
        path.move_to(4.5, 0.);
        path.line_to(4.5, 0.);
        let style = StrokeStyle {
            line_width: 4.,
            line_cap: LineCap::Round,
            ..Default::default()
        };
        let out = expand_stroke(&path, &style, Matrix::IDENTITY, &Budget::default()).unwrap();
        assert_eq!(winding(&out, Point::new(4.5, 0.1), 1.), 3);
        assert_eq!(winding(&out, Point::new(3.75, 0.1), 1.), 3);
    }

    #[test]
    fn joins_and_reflected_self_crossings_have_consistent_winding() {
        let mut path = Path::new();
        path.move_to(-4., -4.);
        path.line_to(4., 4.);
        path.line_to(-4., 4.);
        path.line_to(4., -4.);
        path.line_to(4., -8.);
        let mirror = Matrix::new(-2., 0., 0., 1., 3., 1.);
        for line_join in [LineJoin::Miter, LineJoin::Bevel, LineJoin::Round] {
            for line_cap in [LineCap::Square, LineCap::Round] {
                let style = StrokeStyle {
                    line_width: 2.,
                    line_join,
                    line_cap,
                    ..Default::default()
                };
                let out = expand_stroke(&path, &style, mirror, &Budget::default()).unwrap();
                let probe = Point::new(0.1, 0.2);
                assert_eq!(winding(&out, probe, 1.), 2);
                assert_eq!(
                    winding(&out.transform(mirror), mirror.transform_point(probe), -1.),
                    -2
                );
            }
        }
    }

    #[test]
    fn geometry_allocations_share_the_callers_byte_limit() {
        let mut path = Path::new();
        path.move_to(0., 0.);
        path.line_to(100., 0.);
        let small = Budget {
            max_memory_bytes: 512,
            ..Budget::default()
        };
        assert!(flatten_path(&path, 0.1, &small).is_ok());
        let mut style = StrokeStyle {
            line_width: 10.,
            line_cap: LineCap::Round,
            ..Default::default()
        };
        assert!(matches!(
            expand_stroke(&path, &style, Matrix::IDENTITY, &small),
            Err(NovaError::LimitExceeded(_))
        ));
        style.dash_array = vec![0.01, 0.01];
        assert!(matches!(
            expand_stroke(&path, &style, Matrix::IDENTITY, &small),
            Err(NovaError::LimitExceeded(_))
        ));
        path.verbs.push(PathVerb::CubicTo(
            Point::new(0., 100.),
            Point::new(100., 100.),
            Point::new(0., 0.),
        ));
        assert!(matches!(
            flatten_path(&path, 1e-6, &small),
            Err(NovaError::LimitExceeded(_))
        ));
        let mut dot = Path::new();
        dot.move_to(0., 0.);
        let cap = Budget {
            max_memory_bytes: 64,
            ..Budget::default()
        };
        style.dash_array.clear();
        assert!(matches!(
            expand_stroke(&dot, &style, Matrix::IDENTITY, &cap),
            Err(NovaError::LimitExceeded(_))
        ));
    }

    #[test]
    fn dash_limit_includes_dots_and_partial_final_runs() {
        for points in [
            vec![Point::new(0., 0.)],
            vec![Point::new(0., 0.), Point::new(0.5, 0.)],
        ] {
            let sp = Polyline {
                points,
                closed: false,
            };
            assert!(matches!(
                apply_dashes(&[sp], &[1., 2.], 0., 0),
                Err(NovaError::LimitExceeded(_))
            ));
        }
    }

    #[test]
    fn zero_length_subpath_paints_only_with_round_cap() {
        let mut p = Path::new();
        p.move_to(10.0, 10.0);
        p.line_to(10.0, 10.0);

        let budget = Budget::default();
        let round_style = StrokeStyle {
            line_width: 4.0,
            line_cap: LineCap::Round,
            ..StrokeStyle::default()
        };
        let round_out = expand_stroke(&p, &round_style, Matrix::IDENTITY, &budget).unwrap();
        assert!(!round_out.is_empty());
        let b = round_out.bounds().unwrap();
        assert!((b.x0 - 8.0).abs() < 0.25 && (b.x1 - 12.0).abs() < 0.25);

        let butt_style = StrokeStyle {
            line_width: 4.0,
            line_cap: LineCap::Butt,
            ..StrokeStyle::default()
        };
        assert!(
            expand_stroke(&p, &butt_style, Matrix::IDENTITY, &budget)
                .unwrap()
                .is_empty()
        );

        let sq_style = StrokeStyle {
            line_width: 4.0,
            line_cap: LineCap::Square,
            ..StrokeStyle::default()
        };
        assert!(
            expand_stroke(&p, &sq_style, Matrix::IDENTITY, &budget)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn miter_limit_falls_back_to_bevel_on_acute_corner() {
        let mut p = Path::new();
        p.move_to(0.0, 0.0);
        p.line_to(100.0, 0.0);
        p.line_to(0.0, 10.0); // very sharp corner (~5.7 deg -> miter ratio ~20)

        let budget = Budget::default();
        let low_miter = StrokeStyle {
            line_width: 10.0,
            line_join: LineJoin::Miter,
            miter_limit: 2.0,
            ..StrokeStyle::default()
        };
        let high_miter = StrokeStyle {
            line_width: 10.0,
            line_join: LineJoin::Miter,
            miter_limit: 50.0,
            ..StrokeStyle::default()
        };
        let b_low = expand_stroke(&p, &low_miter, Matrix::IDENTITY, &budget)
            .unwrap()
            .bounds()
            .unwrap();
        let b_high = expand_stroke(&p, &high_miter, Matrix::IDENTITY, &budget)
            .unwrap()
            .bounds()
            .unwrap();
        // High miter spike extends far past x=100; low miter clips back to bevel near x=105.
        assert!(b_high.x1 > b_low.x1 + 50.0);
    }

    #[test]
    fn dashes_respect_phase_and_budget() {
        let sp = Polyline {
            points: vec![Point::new(0.0, 0.0), Point::new(100.0, 0.0)],
            closed: false,
        };
        let dashed = apply_dashes(std::slice::from_ref(&sp), &[10.0, 10.0], 0.0, 1000)
            .unwrap()
            .unwrap();
        assert_eq!(dashed.len(), 5);

        // Hostile tiny dash count triggers LimitExceeded cleanly.
        let err = apply_dashes(&[sp], &[1e-5, 1e-5], 0.0, 100);
        assert!(matches!(err, Err(NovaError::LimitExceeded(_))));
    }
}
