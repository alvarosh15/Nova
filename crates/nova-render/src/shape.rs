//! Paths turned into the edges that the scan converter follows.

use crate::curve::{flatten, flatten_path};
use crate::raster::{FLATNESS, IRect};
use crate::scan::{BandIndex, Edge, Points, Run, Scanner, band_of, inside};
use nova_core::path::{FillRule, Path, PathVerb};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};

/// Destination of closed polygons.
pub(crate) trait Polygons {
    fn polygon(&mut self, points: &[Point]) -> NovaResult<()>;
}

impl Polygons for Path {
    fn polygon(&mut self, points: &[Point]) -> NovaResult<()> {
        for (i, p) in points.iter().enumerate() {
            if i == 0 {
                self.move_to(p.x, p.y);
            } else {
                self.line_to(p.x, p.y);
            }
        }
        if !points.is_empty() {
            self.close();
        }
        Ok(())
    }
}

/// Destination of edges.
pub(crate) trait EdgeOut {
    fn edge(&mut self, edge: Edge);

    /// Adds the edges of a closed polygon, turned around if `dir` is -1.
    fn polygon(&mut self, points: &[Point], dir: i32) {
        let Some(&(mut a)) = points.last() else {
            return;
        };
        for &p in points {
            if a.y != p.y {
                let (top, bottom, dir) = if a.y < p.y { (a, p, dir) } else { (p, a, -dir) };
                self.edge(Edge {
                    x0: top.x,
                    y0: top.y,
                    x1: bottom.x,
                    y1: bottom.y,
                    dir,
                });
            }
            a = p;
        }
    }

    /// Edges that take memory.
    fn count(&self) -> usize;
}

impl EdgeOut for Vec<Edge> {
    fn edge(&mut self, edge: Edge) {
        self.push(edge);
    }

    fn count(&self) -> usize {
        self.len()
    }
}

/// Collects the edges of closed contours that may affect a window of the device.
///
/// What lies above, below or to the right of the window changes nothing inside it, and is dropped.
/// What lies to the left only matters for its winding number, so it is moved to the left side.
pub(crate) struct EdgeSink<'a, E: EdgeOut = Vec<Edge>> {
    edges: &'a mut E,
    max_edges: usize,
    window: Rect,
    /// Box of the contours that reach the window.
    seen: Option<Rect>,
    /// Points of the current contour.
    points: Vec<Point>,
}

impl<'a, E: EdgeOut> EdgeSink<'a, E> {
    /// `points` is a buffer to work with.
    pub(crate) fn new(
        edges: &'a mut E,
        points: Vec<Point>,
        window: IRect,
        budget: &Budget,
    ) -> Self {
        Self {
            edges,
            max_edges: budget.max_memory_bytes / (4 * size_of::<Edge>()),
            window: window.to_rect(),
            seen: None,
            points,
        }
    }

    /// Gives back the buffer.
    pub(crate) fn into_points(self) -> Vec<Point> {
        self.points
    }

    /// Pixels of the window that the contours may touch.
    pub(crate) fn rect(&self) -> IRect {
        self.seen.map_or(IRect::EMPTY, IRect::covering)
    }

    /// Box of the part of the contours that is in the window.
    pub(crate) fn bounds(&self) -> Option<Rect> {
        self.seen
    }

    /// Adds the subpaths of a path transformed by `m`. Filling closes them (§8.5.3.3.1).
    pub(crate) fn path(&mut self, verbs: &[PathVerb], m: Matrix) -> NovaResult<()> {
        let mut points = std::mem::take(&mut self.points);
        points.clear();
        let w = self.window;
        let mut result = Ok(());
        for verb in verbs {
            match *verb {
                PathVerb::MoveTo(p) => {
                    result = self.contour(&points, false);
                    points.clear();
                    points.extend(finite(m.transform_point(p)));
                }
                PathVerb::LineTo(p) => points.extend(finite(m.transform_point(p))),
                PathVerb::CubicTo(b, c, d) => {
                    let Some(&a) = points.last() else {
                        continue;
                    };
                    let [b, c, d] = [b, c, d].map(|p| m.transform_point(p));
                    let all = |f: fn(Point, Rect) -> bool| [a, b, c, d].iter().all(|p| f(*p, w));
                    // Beyond a side of the window the curve is worth the same as its chord.
                    let beyond = all(|p, w| p.y <= w.y0)
                        || all(|p, w| p.y >= w.y1)
                        || all(|p, w| p.x >= w.x1)
                        || all(|p, w| p.x <= w.x0);
                    if beyond {
                        points.extend(finite(d));
                    } else {
                        flatten([a, b, c, d], FLATNESS, &mut points);
                    }
                }
                PathVerb::Close => {
                    result = self.contour(&points, false);
                    points.clear();
                }
            }
            if points.len() > self.max_edges {
                result = Err(too_many_edges());
            }
            if result.is_err() {
                break;
            }
        }
        if result.is_ok() {
            result = self.contour(&points, false);
        }
        self.points = points;
        result
    }

    /// Adds a closed polygon, turned around if `reverse`.
    pub(crate) fn contour(&mut self, points: &[Point], reverse: bool) -> NovaResult<()> {
        if points.len() < 2 {
            return Ok(());
        }
        let first = points[0];
        let mut b = Rect {
            x0: first.x,
            y0: first.y,
            x1: first.x,
            y1: first.y,
        };
        for p in &points[1..] {
            b.x0 = b.x0.min(p.x);
            b.y0 = b.y0.min(p.y);
            b.x1 = b.x1.max(p.x);
            b.y1 = b.y1.max(p.y);
        }
        let w = self.window;
        // The part of a closed contour to the left of the window adds up to nothing.
        if b.y1 <= w.y0 || b.y0 >= w.y1 || b.x1 <= w.x0 || b.x0 >= w.x1 {
            return Ok(());
        }
        let seen = Rect {
            x0: b.x0.max(w.x0),
            y0: b.y0.max(w.y0),
            x1: b.x1.min(w.x1),
            y1: b.y1.min(w.y1),
        };
        self.seen = Some(self.seen.map_or(seen, |s| Rect {
            x0: s.x0.min(seen.x0),
            y0: s.y0.min(seen.y0),
            x1: s.x1.max(seen.x1),
            y1: s.y1.max(seen.y1),
        }));
        let dir = if reverse { -1 } else { 1 };
        if seen == b {
            self.edges.polygon(points, dir);
        } else {
            let mut a = points[points.len() - 1];
            for &p in points {
                self.clipped(a, p, dir);
                a = p;
            }
        }
        if self.edges.count() > self.max_edges {
            return Err(too_many_edges());
        }
        Ok(())
    }

    fn clipped(&mut self, a: Point, b: Point, dir: i32) {
        let w = self.window;
        let (p, q, dir) = if a.y < b.y { (a, b, dir) } else { (b, a, -dir) };
        let (y0, y1) = (p.y.max(w.y0), q.y.min(w.y1));
        let slope = (q.x - p.x) / (q.y - p.y);
        if y0 >= y1 || p.x.min(q.x) >= w.x1 || !slope.is_finite() {
            return;
        }
        let x_at = |y: f64| p.x + (y - p.y) * slope;
        let x0 = if y0 == p.y { p.x } else { x_at(y0) };
        let x1 = if y1 == q.y { q.x } else { x_at(y1) };
        if !x0.is_finite() || !x1.is_finite() || x0.min(x1) >= w.x1 {
            return;
        }
        let (x0, x1) = if x0.max(x1) <= w.x0 {
            (w.x0, w.x0)
        } else {
            (x0, x1)
        };
        self.edges.edge(Edge {
            x0,
            y0,
            x1,
            y1,
            dir,
        });
    }
}

impl<E: EdgeOut> Polygons for EdgeSink<'_, E> {
    fn polygon(&mut self, points: &[Point]) -> NovaResult<()> {
        self.contour(points, false)
    }
}

fn too_many_edges() -> NovaError {
    NovaError::LimitExceeded("path has too many edges".into())
}

fn finite(p: Point) -> Option<Point> {
    (p.x.is_finite() && p.y.is_finite()).then_some(p)
}

/// Positive or negative according to the orientation of a polygon.
pub(crate) fn signed_area(points: &[Point]) -> f64 {
    let Some(&o) = points.first() else {
        return 0.0;
    };
    points
        .windows(2)
        .map(|p| (p[0].x - o.x) * (p[1].y - o.y) - (p[1].x - o.x) * (p[0].y - o.y))
        .sum()
}

/// How the subpaths of a path define its interior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Winding {
    Fill(FillRule),
    /// Union of independent simple polygons whatever their orientation. Stroke outlines are sets
    /// of overlapping pieces, so opposite orientations must not cancel out.
    Union,
}

/// Area of the device ready to be scan converted.
#[derive(Debug)]
pub(crate) struct Shape {
    pub(crate) edges: Vec<Edge>,
    pub(crate) index: Option<BandIndex>,
    pub(crate) rule: FillRule,
    /// Pixels that it may touch, inside the window it was made for.
    pub(crate) rect: IRect,
}

impl Shape {
    /// Device-space `path` repeated at each of `offsets`, as seen through `window`.
    ///
    /// The copies are filled together as one path, so abutting copies leave no seam between them.
    pub(crate) fn new(
        path: &Path,
        offsets: &[Point],
        winding: Winding,
        window: IRect,
        budget: &Budget,
    ) -> NovaResult<Self> {
        let rule = match winding {
            Winding::Fill(rule) => rule,
            Winding::Union => FillRule::NonZero,
        };
        let mut edges = Vec::new();
        let mut rect = IRect::EMPTY;
        if !window.is_empty() {
            let mut sink = EdgeSink::new(&mut edges, Vec::new(), window, budget);
            match (offsets, winding) {
                ([only], Winding::Fill(_)) => {
                    let shift = Matrix::new(1.0, 0.0, 0.0, 1.0, only.x, only.y);
                    sink.path(&path.verbs, shift)?;
                }
                _ => copies(path, offsets, winding == Winding::Union, budget, &mut sink)?,
            }
            rect = sink.rect().intersect(window);
        }
        let index = BandIndex::new(&edges, rect);
        Ok(Self {
            edges,
            index,
            rule,
            rect,
        })
    }

    /// The rectangle that it is, up to the sides of `rect`, if it is one parallel to the axes.
    pub(crate) fn as_rect(&self) -> Option<Rect> {
        let (side, right) = match self.edges[..] {
            // The one that is missing is beyond the window.
            [side] => (side, f64::from(self.rect.x1)),
            [side, other]
                if side.dir != other.dir
                    && (side.y0, side.y1) == (other.y0, other.y1)
                    && other.x0 == other.x1 =>
            {
                (side, other.x0)
            }
            _ => return None,
        };
        (side.x0 == side.x1).then(|| Rect::new(side.x0, side.y0, right, side.y1))
    }

    /// Scan converts the rows of `area`, which lies inside one band.
    pub(crate) fn scan(&self, scanner: &mut Scanner, area: IRect, emit: impl FnMut(i32, &[Run])) {
        scanner.scan(&self.edges, self.index.as_ref(), self.rule, area, emit);
    }

    /// The same with the points of the pixels that each run takes.
    pub(crate) fn scan_points(
        &self,
        scanner: &mut Scanner,
        area: IRect,
        emit: impl FnMut(i32, &[Run], &[Points]),
    ) {
        scanner.scan_points(&self.edges, self.index.as_ref(), self.rule, area, emit);
    }

    pub(crate) fn byte_size(&self) -> usize {
        let index = self.index.as_ref().map_or(0, BandIndex::byte_size);
        self.edges.capacity() * size_of::<Edge>() + index
    }

    /// If no edge of this shape crosses `area` (which must lie within a single band) and the
    /// winding number contributed by edges strictly to the left of `area` is constant across
    /// `(area.y0, area.y1)`, returns `Some(true)` if `area` is completely inside or `Some(false)`
    /// if completely outside. Returns `None` if scan conversion is required.
    pub(crate) fn band_constant_inside(&self, area: IRect, work: &mut u64) -> Option<bool> {
        const SLACK: f64 = 1e-9;
        const MAX_LEFT_EVENTS: usize = 64;
        if area.is_empty() || area.intersect(self.rect).is_empty() {
            return Some(false);
        }
        let r = area.to_rect();
        let mut winding = 0i32;
        let mut events = [(0.0f64, 0i32); MAX_LEFT_EVENTS];
        let mut n_events = 0usize;
        let mut visited = 0u64;

        let mut visit = |e: &Edge| -> bool {
            visited += 1;
            if e.y1 <= r.y0 + SLACK || e.y0 >= r.y1 - SLACK || e.x0.min(e.x1) >= r.x1 - SLACK {
                return true;
            }
            if e.x0.max(e.x1) > r.x0 + SLACK {
                return false;
            }
            if e.y0 <= r.y0 + SLACK && e.y1 >= r.y1 - SLACK {
                winding += e.dir;
                return true;
            }
            if n_events + 2 > MAX_LEFT_EVENTS {
                return false;
            }
            events[n_events] = (e.y0.max(r.y0), e.dir);
            events[n_events + 1] = (e.y1.min(r.y1), -e.dir);
            n_events += 2;
            true
        };

        let mut crossed = false;
        if let Some(index) = &self.index {
            for &id in index.band(band_of(area.y0)) {
                if !visit(&self.edges[id as usize]) {
                    crossed = true;
                    break;
                }
            }
        } else if self.edges.len() <= 64 {
            for e in &self.edges {
                if !visit(e) {
                    crossed = true;
                    break;
                }
            }
        } else {
            return None;
        }
        *work += visited;
        if crossed {
            return None;
        }

        if n_events > 0 {
            let ev = &mut events[..n_events];
            ev.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut i = 0;
            while i < ev.len() {
                let y = ev[i].0;
                let mut delta = ev[i].1;
                i += 1;
                while i < ev.len() && (ev[i].0 - y).abs() <= SLACK {
                    delta += ev[i].1;
                    i += 1;
                }
                if y <= r.y0 + SLACK {
                    winding += delta;
                } else if y < r.y1 - SLACK && delta != 0 {
                    return None;
                }
            }
        }

        Some(inside(self.rule, winding))
    }
}

/// Whether some edges leave all the pixels of `area` inside. It may miss complicated cases.
pub(crate) fn covers(edges: &[Edge], rule: FillRule, area: IRect) -> bool {
    /// Coverage closer than this to a whole pixel counts as one.
    const SLACK: f64 = 1e-9;
    if edges.len() > 16 {
        return false;
    }
    let r = area.to_rect();
    let mut winding = 0;
    for e in edges {
        if e.y1 <= r.y0 + SLACK || e.y0 >= r.y1 - SLACK || e.x0.min(e.x1) >= r.x1 - SLACK {
            continue;
        }
        let beside = e.x0.max(e.x1) <= r.x0 + SLACK;
        if !beside || e.y0 > r.y0 + SLACK || e.y1 < r.y1 - SLACK {
            return false;
        }
        winding += e.dir;
    }
    !area.is_empty() && inside(rule, winding)
}

/// Adds the copies of a path, which is flattened only once.
fn copies(
    path: &Path,
    offsets: &[Point],
    union: bool,
    budget: &Budget,
    sink: &mut EdgeSink<'_>,
) -> NovaResult<()> {
    let lines = flatten_path(path, FLATNESS, budget)?;
    let reverse: Vec<bool> = lines
        .iter()
        .map(|l| union && signed_area(&l.points) < 0.0)
        .collect();
    let mut moved = Vec::new();
    for o in offsets {
        for (line, reverse) in lines.iter().zip(&reverse) {
            moved.clear();
            let points = line.points.iter();
            moved.extend(points.map(|p| Point::new(p.x + o.x, p.y + o.y)));
            sink.contour(&moved, *reverse)?;
        }
    }
    Ok(())
}
