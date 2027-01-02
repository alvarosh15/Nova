//! Chains of clipping paths (ISO 32000-1 §8.5.4).
//!
//! Every `W` adds a node that refers to the previous clip. Nothing is rasterized until something is
//! painted, and then only the bands of rows that are needed, as sparse runs: a chain of thousands
//! of clips costs in proportion to the outlines that are visible, not to the area they enclose.
//!
//! The coverage of an intersection is the product of the coverages if the outlines have nothing to
//! do with each other. Often they do: the same outline many times would end up leaving nothing of
//! the pixels that it crosses. Each clip also keeps which of some points of those pixels it takes,
//! and the coverage comes from the ones that all the clips have in common.

use crate::curve::flatten;
use crate::pool::{bands, par_jobs, take};
use crate::raster::{CoverageMask, FLATNESS, IRect, threads_for};
use crate::scan::{BAND_ROWS, Edge, Points, Run, Scanner, band_of, inside, intersect_runs};
use crate::shape::Shape;
use crate::transparency::SoftMaskValues;
use crate::work::WorkMeter;
use nova_core::path::PathVerb;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

/// Result of the clip up to one node: a mask, or nothing if it covers all of its bounds.
type Covered = Option<Arc<CoverageMask>>;

/// Memory to follow an edge along the rows of a band, and bands that may be followed at once. It is
/// not the number of threads of this machine, for the result not to depend on it.
const EDGE_IN_BAND_BYTES: usize = 256;
const BANDS_AT_ONCE: usize = 8;

/// Refuses a clip that would take too much memory: it has `edges`, that add up to `in_bands` if each
/// one counts in every band that it touches, and at most `densest` of them in one band.
fn check_edges(edges: usize, in_bands: usize, densest: usize, budget: &Budget) -> NovaResult<()> {
    let kept = edges.saturating_mul(size_of::<Edge>());
    let index = in_bands.saturating_mul(size_of::<u32>());
    let followed = densest.saturating_mul(EDGE_IN_BAND_BYTES * BANDS_AT_ONCE);
    if kept.saturating_add(index).saturating_add(followed) > budget.max_memory_bytes / 4 {
        return Err(NovaError::LimitExceeded("clip with too many edges".into()));
    }
    Ok(())
}

/// The same for the area of a clip.
pub(crate) fn check_shape(shape: &Shape, budget: &Budget) -> NovaResult<()> {
    let edges = shape.edges.len();
    let (in_bands, densest) = shape.index.as_ref().map_or((edges, edges), |index| {
        let bands = band_of(shape.rect.y0)..=band_of(shape.rect.y1 - 1);
        let in_bands = index.byte_size() / size_of::<u32>();
        let densest = bands.map(|band| index.count(band)).max();
        (in_bands, densest.unwrap_or(0))
    });
    check_edges(edges, in_bands, densest, budget)
}

/// Counts the edges that a path would have as a clip, to know whether there is memory for them
/// before taking it. The path may be given in many pieces.
pub(crate) struct EdgeCount<'a> {
    window: Rect,
    matrix: Matrix,
    budget: &'a Budget,
    edges: usize,
    in_bands: usize,
    /// Edges that start in each band of the window, minus those that ended in the previous one.
    changes: Vec<i64>,
    /// Where the subpath starts, and the current point, on the device.
    start: Point,
    current: Point,
    curve: Vec<Point>,
}

impl<'a> EdgeCount<'a> {
    /// `matrix` leads from the path to the device, seen through `window`.
    pub(crate) fn new(window: IRect, matrix: Matrix, budget: &'a Budget) -> Self {
        let bands = match window.is_empty() {
            true => 0,
            false => band_of(window.y1 - 1) - band_of(window.y0) + 1,
        };
        Self {
            window: window.to_rect(),
            matrix,
            budget,
            edges: 0,
            in_bands: 0,
            changes: vec![0; bands as usize + 1],
            start: Point::new(0.0, 0.0),
            current: Point::new(0.0, 0.0),
            curve: Vec::new(),
        }
    }

    /// Adds the next segments. It is an error if there are too many already.
    pub(crate) fn add(&mut self, verbs: &[PathVerb]) -> NovaResult<()> {
        /// Segments counted before looking at the limit again.
        const PIECE: usize = 1 << 12;
        for piece in verbs.chunks(PIECE) {
            for verb in piece {
                match *verb {
                    PathVerb::MoveTo(p) => {
                        self.line(self.start);
                        self.start = self.matrix.transform_point(p);
                        self.current = self.start;
                    }
                    PathVerb::LineTo(p) => self.line(self.matrix.transform_point(p)),
                    PathVerb::CubicTo(b, c, d) => {
                        let [b, c, d] = [b, c, d].map(|p| self.matrix.transform_point(p));
                        self.curve([self.current, b, c, d]);
                    }
                    PathVerb::Close => self.line(self.start),
                }
            }
            self.check()?;
        }
        Ok(())
    }

    fn check(&self) -> NovaResult<()> {
        let counts = self.changes.iter().scan(0, |count, change| {
            *count += change;
            Some(*count)
        });
        let densest = counts.max().unwrap_or(0) as usize;
        check_edges(self.edges, self.in_bands, densest, self.budget)
    }

    fn curve(&mut self, curve: [Point; 4]) {
        let w = self.window;
        let all = |f: fn(Point, Rect) -> bool| curve.iter().all(|p| f(*p, w));
        // Beyond a side of the window it is worth the same as its chord.
        let is_beside = all(|p, w| p.y <= w.y0)
            || all(|p, w| p.y >= w.y1)
            || all(|p, w| p.x <= w.x0)
            || all(|p, w| p.x >= w.x1);
        if is_beside || !all(|p, _| p.x.is_finite() && p.y.is_finite()) {
            return self.line(curve[3]);
        }
        let mut points = std::mem::take(&mut self.curve);
        points.clear();
        flatten(curve, FLATNESS, &mut points);
        points.iter().for_each(|p| self.line(*p));
        self.curve = points;
    }

    fn line(&mut self, to: Point) {
        let from = std::mem::replace(&mut self.current, to);
        let w = self.window;
        let (y0, y1) = (from.y.min(to.y).max(w.y0), from.y.max(to.y).min(w.y1));
        // Nothing that is not a number is less than anything.
        let is_seen = y0 < y1 && from.x.min(to.x) < w.x1;
        if !is_seen {
            return;
        }
        let band = |y: f64| band_of(y as i32) - band_of(w.y0 as i32);
        let (first, last) = (band(y0.floor()) as usize, band(y1.ceil() - 1.0) as usize);
        self.edges += 1;
        self.in_bands += last + 1 - first;
        self.changes[first] += 1;
        self.changes[last + 1] -= 1;
    }
}

/// What a node leaves of the previous clip.
#[derive(Debug)]
enum Cover {
    Shape(Shape),
    /// A soft mask multiplies coverage in the same way (§11.6.4.3).
    Soft(Arc<SoftMaskValues>),
}

/// What a node is made from.
#[derive(Debug, Default)]
struct Parent {
    node: Option<Arc<ClipNode>>,
    /// Whether there was one that nobody needs any more.
    is_released: bool,
}

/// Intersection of a clip with one more path.
#[derive(Debug)]
pub(crate) struct ClipNode {
    /// Released as soon as the coverage of the whole chain is known. Only whoever follows a chain
    /// looks at it, never those who compute rows.
    parent: Mutex<Parent>,
    cover: Cover,
    /// Pixels that the whole chain may cover.
    bounds: IRect,
    /// The rectangle that the whole chain leaves of them, if it is one parallel to the axes.
    frame: Option<Rect>,
    /// Whether there are only paths in the chain, and no soft masks.
    is_hard: bool,
    /// Nodes of the whole chain.
    depth: u32,
    /// Memory of the nodes of the chain that were needed when this one was made, itself included.
    chain_bytes: usize,
    /// Coverage of the whole chain, once it has been needed at once.
    covered: OnceLock<Covered>,
    /// Points of the pixels that `covered` has in part, by their position there, if they are known.
    points: OnceLock<Vec<(u32, Points)>>,
}

impl ClipNode {
    pub(crate) fn new(parent: Option<Arc<Self>>, shape: Shape, bounds: IRect) -> Self {
        let frame = shape.as_rect().and_then(|own| match &parent {
            Some(parent) => own.intersect(parent.frame?),
            None => Some(own),
        });
        let is_hard = parent.as_ref().is_none_or(|p| p.is_hard);
        Self::with_cover(parent, Cover::Shape(shape), bounds, frame, is_hard)
    }

    /// Node for what is painted through a soft mask.
    pub(crate) fn soft(
        parent: Option<Arc<Self>>,
        mask: Arc<SoftMaskValues>,
        bounds: IRect,
    ) -> Self {
        Self::with_cover(parent, Cover::Soft(mask), bounds, None, false)
    }

    fn with_cover(
        parent: Option<Arc<Self>>,
        cover: Cover,
        bounds: IRect,
        frame: Option<Rect>,
        is_hard: bool,
    ) -> Self {
        let above = parent.as_ref().map_or(0, |p| match p.covered.get() {
            Some(_) => p.byte_size(),
            None => p.chain_bytes,
        });
        let mut node = Self {
            depth: parent.as_ref().map_or(1, |p| p.depth.saturating_add(1)),
            chain_bytes: 0,
            parent: Mutex::new(Parent {
                node: parent,
                is_released: false,
            }),
            cover,
            bounds,
            frame,
            is_hard,
            covered: OnceLock::new(),
            points: OnceLock::new(),
        };
        node.chain_bytes = above.saturating_add(node.byte_size());
        node
    }

    /// Nodes that make up the clip, even if its coverage is already known.
    pub(crate) fn depth(&self) -> u32 {
        self.depth
    }

    /// Edges to follow in order to find out its coverage.
    fn edges(&self) -> usize {
        match &self.cover {
            Cover::Shape(shape) => shape.edges.len(),
            Cover::Soft(_) => 0,
        }
    }

    pub(crate) fn bounds(&self) -> IRect {
        self.bounds
    }

    pub(crate) fn is_hard(&self) -> bool {
        self.is_hard
    }

    /// Whether the clip is known to leave whole anything with some bounds, as seen in its pixels.
    pub(crate) fn holds(&self, bounds: Rect) -> bool {
        /// What rounding may move a side, in pixels. It is much less than a level of eight bits.
        const SLACK: f64 = 1.0 / 1024.0;
        self.frame.is_some_and(|frame| {
            // Bound the allowance separately on each axis for thin frames.
            let dx = SLACK.min((frame.x1 - frame.x0) / 4096.0);
            let dy = SLACK.min((frame.y1 - frame.y0) / 4096.0);
            bounds.x0 >= frame.x0 - dx
                && bounds.y0 >= frame.y0 - dy
                && bounds.x1 <= frame.x1 + dx
                && bounds.y1 <= frame.y1 + dy
        })
    }

    /// The node this one depends on, unless its own coverage is already known.
    pub(crate) fn parent(&self) -> Option<Arc<Self>> {
        match self.covered.get() {
            Some(_) => None,
            // If it has just been released, the coverage is known by now.
            None => self.made_from().node.clone(),
        }
    }

    fn made_from(&self) -> MutexGuard<'_, Parent> {
        self.parent.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Memory that waits to be summarized if something is painted through this clip after having
    /// done it through `last`. If that is not known, those around it may be waiting already.
    pub(crate) fn bytes_after(&self, last: Option<&Arc<Self>>) -> usize {
        let new = last.map_or(0, |last| self.chain_bytes.saturating_sub(last.chain_bytes));
        new.max(self.byte_size())
    }

    pub(crate) fn byte_size(&self) -> usize {
        let covered = match self.covered.get() {
            Some(Some(mask)) => mask.alpha.len() * size_of::<f32>(),
            _ => 0,
        };
        let own = match &self.cover {
            Cover::Shape(shape) => shape.byte_size(),
            Cover::Soft(mask) => mask.mask.alpha.len() * size_of::<f32>(),
        };
        let points = self.points.get().map_or(0, |p| size_of_val(&p[..]));
        size_of::<Self>() + own + covered + points
    }

    /// Whether two chains are known to be equal. Long ones are not compared.
    pub(crate) fn is_same(self: &Arc<Self>, other: &Arc<Self>) -> bool {
        const LINKS: usize = 8;
        const EDGES: usize = 1024;
        let (mut a, mut b) = (Arc::clone(self), Arc::clone(other));
        for _ in 0..LINKS {
            if Arc::ptr_eq(&a, &b) {
                return true;
            }
            let (Cover::Shape(p), Cover::Shape(q)) = (&a.cover, &b.cover) else {
                return false;
            };
            if p.edges.len() > EDGES || p.rule != q.rule || p.edges != q.edges {
                return false;
            }
            // One at a time: another thread may be comparing them the other way round.
            let above = |node: &Self| {
                let parent = node.made_from();
                (!parent.is_released).then(|| parent.node.clone())
            };
            match (above(&a), above(&b)) {
                (Some(None), Some(None)) => return true,
                (Some(Some(next_a)), Some(Some(next_b))) => (a, b) = (next_a, next_b),
                // What they were made from is not known any more.
                _ => return false,
            }
        }
        false
    }

    /// Records the coverage of the whole chain, given for the bounds of the node. The nodes it was
    /// made from are released, since nobody will look for them through this one.
    pub(crate) fn set_covered(&self, mask: CoverageMask) {
        let mask = (!mask.is_fully_covered()).then(|| Arc::new(mask));
        // Another value could only be the same one.
        let _ = self.covered.set(mask);
        let released = {
            let mut parent = self.made_from();
            parent.is_released |= parent.node.is_some();
            parent.node.take()
        };
        // It may be a long chain, and the lock is free by now.
        drop(released);
    }

    /// Records the points of the pixels that the coverage given next has in part.
    pub(crate) fn set_points(&self, mut points: Vec<(u32, Points)>) {
        points.sort_unstable_by_key(|p| p.0);
        let _ = self.points.set(points);
    }

    /// Adds the known coverage of row `y`, and its points if they are wanted.
    fn covered_row(&self, mask: &CoverageMask, y: i32, area: IRect, out: &mut ClipRows) {
        let row = mask.row(y, area.x0, area.x1);
        if !out.is_fine {
            return out.compress(area.x0, row);
        }
        let known = self.points.get().map_or(&[][..], |p| &p[..]);
        let start = (y - mask.rect.y0) as usize * mask.rect.width();
        let first = (start + (area.x0 - mask.rect.x0) as usize) as u32;
        let mut next = known.partition_point(|p| p.0 < first);
        for ((x, at), &cover) in (area.x0..).zip(first..).zip(row) {
            let points = match known.get(next) {
                Some(p) if p.0 == at => {
                    next += 1;
                    p.1
                }
                _ => Points::MAX,
            };
            let run = Run {
                x0: x,
                x1: x + 1,
                cover,
            };
            out.push(run, points);
        }
    }

    /// Computes the rows of the clip in `area`, inside one band, from those of its parent, which is
    /// the one that `parent` returns. With `is_fine` they have points, and so must their parents.
    pub(crate) fn rows(
        &self,
        parent: Option<&ClipRows>,
        is_fine: bool,
        area: IRect,
        scanner: &mut Scanner,
        out: &mut ClipRows,
    ) {
        let area = area.intersect(self.bounds);
        out.reset(area);
        out.is_fine = is_fine;
        out.is_hard = self.is_hard;
        match self.covered.get() {
            Some(Some(mask)) => {
                for y in area.y0..area.y1 {
                    out.start(y);
                    self.covered_row(mask, y, area, out);
                }
            }
            Some(None) => {
                for y in area.y0..area.y1 {
                    out.start(y);
                    out.runs.push(Run {
                        x0: area.x0,
                        x1: area.x1,
                        cover: 1.0,
                    });
                }
                out.points.resize(out.runs.len(), Points::MAX);
            }
            None => match &self.cover {
                Cover::Shape(shape) => cut_rows(shape, parent, area, scanner, out),
                Cover::Soft(mask) => {
                    let all = [Run {
                        x0: area.x0,
                        x1: area.x1,
                        cover: 1.0,
                    }];
                    for y in area.y0..area.y1 {
                        out.start(y);
                        let above = parent.map_or(&all[..], |parent| parent.row(y));
                        for run in above {
                            out.soften(mask, y, *run);
                        }
                    }
                }
            },
        }
        out.end();
        scanner.work += out.runs.len() as u64 + BAND_ROWS as u64;
    }

    /// Coverage of the whole chain. `None` when it is complete inside the bounds.
    pub(crate) fn mask(&self, budget: &Budget, work: &WorkMeter) -> NovaResult<Covered> {
        if let Some(covered) = self.covered.get() {
            return Ok(covered.clone());
        }
        // Nodes to compute, this one first.
        let mut above = Vec::new();
        let mut next = self.parent();
        while let Some(node) = next {
            next = node.parent();
            above.push(node);
        }
        let chain: Vec<&Self> = std::iter::once(self)
            .chain(above.iter().map(|node| &**node))
            .collect();
        let area = self.bounds;
        let mut mask = CoverageMask::filled(area, 0.0, budget.max_memory_bytes)?;
        let edges: usize = chain.iter().map(|n| n.edges()).sum();
        work.charge((area.area() + edges + chain.len() * area.height()) as u64)?;
        let mut rest = &mut mask.alpha[..];
        let jobs = bands(area).map(|b| (b, take(&mut rest, b.area())));
        let effort = area.area() / 4 + (edges + chain.len() * area.height()) * 8;
        let result = Mutex::new(Ok(()));
        par_jobs(
            jobs.collect(),
            threads_for(effort),
            || (Scanner::default(), ClipRows::default(), ClipRows::default()),
            |(scanner, rows, next), (band, out)| {
                for (i, node) in chain.iter().rev().enumerate() {
                    node.rows((i > 0).then_some(&*rows), false, band, scanner, next);
                    std::mem::swap(rows, next);
                }
                rows.fill(band, out);
                if let Err(e) = work.charge(std::mem::take(&mut scanner.work)) {
                    *result.lock().unwrap_or_else(PoisonError::into_inner) = Err(e);
                }
            },
        );
        result
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)?;
        self.set_covered(mask);
        Ok(self.covered.get().cloned().flatten())
    }
}

impl Drop for ClipNode {
    /// Releases the chain in a loop: it may be too long for a recursion.
    fn drop(&mut self) {
        let take = |node: &mut Self| {
            let parent = node.parent.get_mut();
            parent.unwrap_or_else(PoisonError::into_inner).node.take()
        };
        let mut next = take(self);
        while let Some(node) = next {
            next = Arc::into_inner(node).and_then(|mut node| take(&mut node));
        }
    }
}

/// What a shape does to the rows of a band of its parent, if it is known without following its
/// edges: a bit for each row.
struct Known {
    /// Those where it takes all that the parent has.
    whole: u32,
    /// Those where it has to be found out.
    cut: u32,
}

impl Known {
    /// `sides` tells where the parent starts and ends in each row, and it is empty where it has
    /// nothing.
    fn new(shape: &Shape, sides: &[[f64; 2]], top: i32, work: &mut u64) -> Self {
        /// Heights inside of a row where the edges to the left of the parent start or end.
        const MAX_EVENTS: usize = 64;
        let (top, bottom) = (f64::from(top), f64::from(top) + sides.len() as f64);
        let mut rest = 0u32;
        let (mut left, mut right) = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, [x0, x1]) in sides.iter().enumerate() {
            if x0 < x1 {
                rest |= 1 << i;
                (left, right) = (left.min(*x0), right.max(*x1));
            }
        }
        let wanted = rest;
        let mut winding = [0i32; BAND_ROWS as usize];
        // What changes in `winding` from each row to the next one.
        let mut changes = [0i32; BAND_ROWS as usize + 1];
        let mut events = [(0usize, 0.0f64, 0i32); MAX_EVENTS];
        let mut count = 0;
        let mut visit = |e: &Edge| {
            let (from, to) = (e.y0.max(top), e.y1.min(bottom));
            let (min, max) = (e.x0.min(e.x1), e.x0.max(e.x1));
            if from >= to || min >= right {
                return;
            }
            let (first, last) = ((from - top) as usize, (to - top).ceil() as usize);
            if max <= left && count + 2 <= MAX_EVENTS {
                // It is beside all the rows, and crosses the top of all but maybe the first one.
                let is_late = from > top + first as f64;
                if is_late {
                    events[count] = (first, from, e.dir);
                    count += 1;
                }
                if to < top + last as f64 {
                    events[count] = (last - 1, to, -e.dir);
                    count += 1;
                }
                changes[first + usize::from(is_late)] += e.dir;
                changes[last] -= e.dir;
                return;
            }
            let slope = (e.x1 - e.x0) / (e.y1 - e.y0);
            let x_at = |y: f64| (e.x0 + (y - e.y0) * slope).clamp(min, max);
            let mut above = x_at(from);
            for (i, &[x0, x1]) in sides.iter().enumerate().take(last).skip(first) {
                let row = top + i as f64;
                let (y0, y1) = (from.max(row), to.min(row + 1.0));
                let below = x_at(y1);
                let (near, far) = (above.min(below), above.max(below));
                above = below;
                if rest & 1 << i == 0 || near >= x1 {
                    continue;
                }
                let needed = usize::from(y0 > row) + usize::from(y1 < row + 1.0);
                // Not being a number is not being anywhere.
                let is_beside = far <= x0;
                if !is_beside || count + needed > MAX_EVENTS {
                    rest &= !(1 << i);
                    continue;
                }
                if y0 > row {
                    events[count] = (i, y0, e.dir);
                    count += 1;
                } else {
                    winding[i] += e.dir;
                }
                if y1 < row + 1.0 {
                    events[count] = (i, y1, -e.dir);
                    count += 1;
                }
            }
        };
        match &shape.index {
            Some(index) => {
                let ids = index.band(band_of(top as i32));
                *work += ids.len() as u64;
                ids.iter().for_each(|i| visit(&shape.edges[*i as usize]));
            }
            None => {
                *work += shape.edges.len() as u64;
                shape.edges.iter().for_each(visit);
            }
        }
        // A contour goes on where one of its edges ends. If it does not, something above or below
        // that height is not the same as the rest of the row.
        let events = &events[..count];
        for &(row, y, _) in events {
            let same = events.iter().filter(|e| e.0 == row && e.1 == y);
            if rest & 1 << row != 0 && same.map(|e| e.2).sum::<i32>() != 0 {
                rest &= !(1 << row);
            }
        }
        let mut all = 0;
        for (winding, change) in winding.iter_mut().zip(changes) {
            all += change;
            *winding += all;
        }
        let is_inside = |i: &usize| rest & 1 << i != 0 && inside(shape.rule, winding[*i]);
        Self {
            whole: (0..sides.len())
                .filter(is_inside)
                .fold(0, |w, i| w | 1 << i),
            cut: wanted & !rest,
        }
    }
}

/// Computes the rows that a shape leaves of those of `parent`, or of all the pixels of `area`.
fn cut_rows(
    shape: &Shape,
    parent: Option<&ClipRows>,
    area: IRect,
    scanner: &mut Scanner,
    out: &mut ClipRows,
) {
    let area = area.intersect(shape.rect);
    if area.is_empty() || parent.is_some_and(ClipRows::is_empty) {
        return;
    }
    let mut sides = [[0.0f64; 2]; BAND_ROWS as usize];
    let sides = &mut sides[..area.height()];
    for (y, sides) in (area.y0..).zip(&mut *sides) {
        let (x0, x1) = match parent {
            None => (area.x0, area.x1),
            Some(parent) => match parent.row(y) {
                [] => continue,
                [first, .., last] => (first.x0.max(area.x0), last.x1.min(area.x1)),
                [only] => (only.x0.max(area.x0), only.x1.min(area.x1)),
            },
        };
        *sides = [f64::from(x0), f64::from(x1)];
    }
    let known = match parent {
        Some(_) => Known::new(shape, sides, area.y0, &mut scanner.work),
        // There is nothing to gain from some of the rows, which are as wide as the band.
        None => {
            let all = u32::MAX >> (u32::BITS - area.height() as u32);
            let is_inside = shape.band_constant_inside(area, &mut scanner.work);
            Known {
                whole: if is_inside == Some(true) { all } else { 0 },
                cut: if is_inside.is_none() { all } else { 0 },
            }
        }
    };
    let row = |y: i32| 1u32 << (y - area.y0);
    // Rows that are as in the parent, until another one.
    let mut next = area.y0;
    let mut keep = |out: &mut ClipRows, until: i32| {
        while next < until {
            let rest = known.whole >> (next - area.y0);
            if rest == 0 {
                break;
            }
            let from = next + rest.trailing_zeros() as i32;
            let count = (rest >> rest.trailing_zeros()).trailing_ones() as i32;
            let to = until.min(from + count);
            if from < to {
                out.keep(parent, from..to, area);
            }
            next = to.max(from);
        }
        next = next.max(until + 1);
    };
    if known.cut != 0 {
        let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
        for (i, side) in sides.iter().enumerate() {
            if known.cut & 1 << i != 0 {
                (x0, x1) = (x0.min(side[0]), x1.max(side[1]));
            }
        }
        let scan_area = IRect {
            x0: x0 as i32,
            x1: x1 as i32,
            y0: area.y0 + known.cut.trailing_zeros() as i32,
            y1: area.y0 + (u32::BITS - known.cut.leading_zeros()) as i32,
        };
        if out.is_fine {
            shape.scan_points(scanner, scan_area, |y, runs, points| {
                if known.cut & row(y) == 0 {
                    return;
                }
                keep(out, y);
                out.start(y);
                match parent {
                    Some(parent) => out.meet(parent, y, runs, points),
                    None => {
                        out.runs.extend_from_slice(runs);
                        out.points.extend_from_slice(points);
                    }
                }
            });
        } else {
            shape.scan(scanner, scan_area, |y, runs| {
                if known.cut & row(y) == 0 {
                    return;
                }
                keep(out, y);
                out.start(y);
                match parent {
                    Some(parent) => intersect_runs(parent.row(y), runs, |r| out.runs.push(r)),
                    None => out.runs.extend_from_slice(runs),
                }
            });
        }
    }
    keep(out, area.y1);
}

/// Coverage of a clip in the rows of one band.
#[derive(Default)]
pub(crate) struct ClipRows {
    area: IRect,
    runs: Vec<Run>,
    /// Points that each run takes in its pixels, if `is_fine`.
    points: Vec<Points>,
    is_fine: bool,
    /// Whether it is an area, since nothing in it is soft.
    pub(crate) is_hard: bool,
    /// Whether what is inside is composited once with what is outside, instead of each object with
    /// what is below.
    pub(crate) is_apart: bool,
    /// Where the runs of each row start, plus the end of the last one.
    starts: [u32; BAND_ROWS as usize + 1],
    /// Rows started so far.
    rows: usize,
    /// A bit for each row that is exactly as in the parent.
    same: u32,
}

impl ClipRows {
    fn reset(&mut self, area: IRect) {
        self.area = area;
        self.runs.clear();
        self.points.clear();
        self.rows = 0;
        self.same = 0;
    }

    /// Adds all that `parent` has in some rows of `area`, or the whole rows if there is no parent.
    fn keep(&mut self, parent: Option<&Self>, rows: Range<i32>, area: IRect) {
        let Some(parent) = parent else {
            for y in rows {
                self.start(y);
                self.runs.push(Run {
                    x0: area.x0,
                    x1: area.x1,
                    cover: 1.0,
                });
                if self.is_fine {
                    self.points.push(Points::MAX);
                }
            }
            return;
        };
        let is_within = |y: i32| match parent.row(y) {
            [first, .., last] => first.x0 >= area.x0 && last.x1 <= area.x1,
            [only] => only.x0 >= area.x0 && only.x1 <= area.x1,
            [] => false,
        };
        if rows.clone().all(is_within) {
            // All at once: most of the clips of a long chain change nothing in most of the rows.
            let (from, to) = (
                parent.range(rows.start).start,
                parent.range(rows.end - 1).end,
            );
            let first = self.runs.len();
            for y in rows {
                self.start(y);
                let row = (y - self.area.y0) as usize;
                self.starts[row] = (first + parent.range(y).start - from) as u32;
                self.same |= 1 << (y - self.area.y0);
            }
            self.runs.extend_from_slice(&parent.runs[from..to]);
            if self.is_fine {
                self.points.extend_from_slice(&parent.points[from..to]);
            }
            return;
        }
        for y in rows {
            self.start(y);
            for (i, run) in parent.row(y).iter().enumerate() {
                let (x0, x1) = (run.x0.max(area.x0), run.x1.min(area.x1));
                if x0 < x1 {
                    self.runs.push(Run { x0, x1, ..*run });
                    if self.is_fine {
                        self.points.push(parent.row_points(y)[i]);
                    }
                }
            }
        }
    }

    /// Whether row `y` is known to be the one of the parent that it was computed from.
    #[inline]
    pub(crate) fn is_as_parent(&self, y: i32) -> bool {
        y >= self.area.y0 && y < self.area.y1 && self.same & 1 << (y - self.area.y0) != 0
    }

    /// Whether the clip leaves some pixels whole.
    #[inline]
    pub(crate) fn contains(&self, area: IRect) -> bool {
        (area.y0..area.y1).all(|y| {
            let mut runs = self.row(y).iter();
            runs.any(|r| r.x0 <= area.x0 && r.x1 >= area.x1 && r.cover >= 1.0)
        })
    }

    /// Adds some pixels with their points.
    fn push(&mut self, run: Run, points: Points) {
        if run.cover <= 0.0 {
            return;
        }
        // The previous row ends where this one starts.
        let is_first = self.starts[self.rows - 1] as usize == self.runs.len();
        if let (false, Some(last), Some(known)) =
            (is_first, self.runs.last_mut(), self.points.last())
            && last.x1 == run.x0
            && last.cover == run.cover
            && *known == points
        {
            last.x1 = run.x1;
            return;
        }
        self.runs.push(run);
        self.points.push(points);
    }

    /// Adds what row `y` of another clip and some runs have in common.
    fn meet(&mut self, other: &Self, y: i32, runs: &[Run], points: &[Points]) {
        let (above, above_points) = (other.row(y), other.row_points(y));
        let (mut i, mut j) = (0, 0);
        while let (Some(p), Some(q)) = (above.get(i), runs.get(j)) {
            let (x0, x1) = (p.x0.max(q.x0), p.x1.min(q.x1));
            if x0 < x1 {
                let (a, b) = (above_points[i], points[j]);
                let common = a & b;
                let cover = p.cover.min(q.cover);
                let cover = if common == a || common == b {
                    // One is inside the other.
                    cover
                } else {
                    cover.min(common.count_ones() as f32 / Points::BITS as f32)
                };
                self.push(Run { x0, x1, cover }, common);
            }
            if p.x1 <= q.x1 {
                i += 1;
            } else {
                j += 1;
            }
        }
    }

    /// Points of the pixels of row `y` that are inside in part, by their position in `area`.
    pub(crate) fn partial_points(&self, y: i32, area: IRect, out: &mut Vec<(u32, Points)>) {
        if y < area.y0 || y >= area.y1 {
            return;
        }
        let start = (y - area.y0) as usize * area.width();
        for (run, points) in self.row(y).iter().zip(self.row_points(y)) {
            let (x0, x1) = (run.x0.max(area.x0), run.x1.min(area.x1));
            if run.cover < 1.0 {
                out.extend((x0..x1).map(|x| ((start + (x - area.x0) as usize) as u32, *points)));
            }
        }
    }

    /// Starts row `y`. The ones skipped are empty.
    fn start(&mut self, y: i32) {
        let row = (y - self.area.y0) as usize;
        self.starts[self.rows..=row].fill(self.runs.len() as u32);
        self.rows = row + 1;
    }

    fn end(&mut self) {
        let rows = self.rows;
        self.starts[rows..].fill(self.runs.len() as u32);
    }

    /// Adds part of row `y` multiplied by a soft mask.
    fn soften(&mut self, soft: &SoftMaskValues, y: i32, run: Run) {
        let (x0, x1) = (run.x0.max(self.area.x0), run.x1.min(self.area.x1));
        let inner = soft.mask.rect.intersect(IRect::new(x0, y, x1, y + 1));
        let mut outside = |x0: i32, x1: i32| {
            let cover = run.cover * soft.outside;
            if x0 < x1 && cover > 0.0 {
                self.runs.push(Run { x0, x1, cover });
            }
        };
        if inner.is_empty() {
            return outside(x0, x1);
        }
        outside(x0, inner.x0);
        let from = self.runs.len();
        self.compress(inner.x0, soft.mask.row(y, inner.x0, inner.x1));
        if run.cover != 1.0 {
            self.runs[from..]
                .iter_mut()
                .for_each(|r| r.cover *= run.cover);
        }
        let x = inner.x1;
        let cover = run.cover * soft.outside;
        if x < x1 && cover > 0.0 {
            self.runs.push(Run { x0: x, x1, cover });
        }
    }

    /// Adds a row of a mask that starts at `x`.
    fn compress(&mut self, x: i32, row: &[f32]) {
        let mut from = 0;
        while from < row.len() {
            let cover = row[from];
            let same = row[from..].iter().take_while(|c| **c == cover).count();
            if cover > 0.0 {
                self.runs.push(Run {
                    x0: x + from as i32,
                    x1: x + (from + same) as i32,
                    cover,
                });
            }
            from += same;
        }
    }

    /// Whether nothing is inside.
    pub(crate) fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Whether nothing is inside beyond the sides of `area`, in any of its rows.
    pub(crate) fn is_within(&self, area: IRect) -> bool {
        let (x0, x1) = (self.area.x0, self.area.x1);
        x0 >= area.x0 && x1 <= area.x1
            || (area.y0..area.y1).all(|y| match self.row(y) {
                [] => true,
                [first, .., last] => first.x0 >= area.x0 && last.x1 <= area.x1,
                [only] => only.x0 >= area.x0 && only.x1 <= area.x1,
            })
    }

    pub(crate) fn row(&self, y: i32) -> &[Run] {
        &self.runs[self.range(y)]
    }

    fn row_points(&self, y: i32) -> &[Points] {
        self.points.get(self.range(y)).unwrap_or_default()
    }

    fn range(&self, y: i32) -> Range<usize> {
        if y < self.area.y0 || y >= self.area.y1 {
            return 0..0;
        }
        let row = (y - self.area.y0) as usize;
        self.starts[row] as usize..self.starts[row + 1] as usize
    }

    /// Writes the coverage of `area`, which starts at zero.
    pub(crate) fn fill(&self, area: IRect, out: &mut [f32]) {
        for (y, out) in (area.y0..area.y1).zip(out.chunks_exact_mut(area.width().max(1))) {
            for r in self.row(y) {
                let (x0, x1) = (r.x0.max(area.x0), r.x1.min(area.x1));
                if x0 < x1 {
                    out[(x0 - area.x0) as usize..(x1 - area.x0) as usize].fill(r.cover);
                }
            }
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.runs.capacity() * size_of::<Run>() + self.points.capacity() * size_of::<Points>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::Winding;
    use nova_core::Point;
    use nova_core::path::{FillRule, Path};

    fn shape(rect: [f64; 4], window: IRect) -> Shape {
        let mut path = Path::new();
        path.push_rect(rect[0], rect[1], rect[2], rect[3]);
        let origin = [Point::new(0.0, 0.0)];
        let rule = Winding::Fill(FillRule::NonZero);
        Shape::new(&path, &origin, rule, window, &Budget::default()).unwrap()
    }

    #[test]
    fn thin_clips_reject_relative_overflow() {
        let window = IRect::new(0, 0, 20, 20);
        let node = ClipNode::new(None, shape([1.0, 1.0, 0.001, 10.0], window), window);
        assert!(node.holds(Rect::new(1.0, 2.0, 1.001, 3.0)));
        assert!(!node.holds(Rect::new(0.9991, 2.0, 1.0019, 3.0)));
    }

    #[test]
    fn a_chain_of_boxes_holds_what_lies_inside_of_all() {
        let window = IRect::new(0, 0, 20, 20);
        let node = |parent, rect| ClipNode::new(parent, shape(rect, window), window);
        let outer = Arc::new(node(None, [2.2, 3.3, 10.0, 10.0]));
        assert!(outer.holds(Rect::new(2.2, 3.3, 12.2, 13.3)));
        assert!(!outer.holds(Rect::new(2.1, 3.3, 12.2, 13.3)));
        let inner = node(Some(Arc::clone(&outer)), [5.5, 0.0, 10.0, 7.0]);
        assert!(inner.holds(Rect::new(5.5, 3.3, 12.2, 7.0)));
        assert!(!inner.holds(Rect::new(5.0, 3.3, 12.2, 7.0)));
        assert!(!inner.holds(Rect::new(5.5, 3.3, 12.2, 7.1)));
        // Beyond the window nothing is seen.
        let wide = node(None, [-5.0, 1.5, 100.0, 2.0]);
        assert!(wide.holds(Rect::new(0.0, 1.5, 20.0, 3.5)));
        // Anything else is not known to hold anything.
        let mut path = Path::new();
        path.move_to(0.0, 0.0);
        path.line_to(20.0, 0.0);
        path.line_to(19.0, 20.0);
        path.line_to(0.0, 20.0);
        path.close();
        let (origin, rule) = ([Point::new(0.0, 0.0)], Winding::Fill(FillRule::NonZero));
        let shape = Shape::new(&path, &origin, rule, window, &Budget::default()).unwrap();
        let slanted = ClipNode::new(Some(outer), shape, window);
        assert!(!slanted.holds(Rect::new(5.0, 5.0, 6.0, 6.0)));
    }

    #[test]
    fn edges_are_counted_without_making_them() {
        let window = IRect::new(5, 7, 90, 300);
        let mut path = Path::new();
        for i in 0..400 {
            let x = f64::from(i * 37 % 100);
            path.move_to(x, f64::from(i * 53 % 350) - 20.0);
            path.line_to(x + 3.0, f64::from(i * 91 % 350) - 20.0);
            path.cubic_to(x, 5.0, x + 9.0, 60.0, x - 4.0, f64::from(i));
            path.close();
        }
        let budget = Budget::default();
        let turned = Matrix::new(0.6, 0.3, -0.1, 0.9, 40.0, -8.0);
        let mut count = EdgeCount::new(window, turned, &budget);
        // It does not matter where the path is cut.
        path.verbs.chunks(7).for_each(|v| count.add(v).unwrap());
        let shape = Shape::new(
            &path.transform(turned),
            &[Point::new(0.0, 0.0)],
            Winding::Fill(FillRule::NonZero),
            window,
            &budget,
        )
        .unwrap();
        let index = shape.index.as_ref().unwrap();
        let bands = band_of(window.y0)..=band_of(window.y1 - 1);
        let mut current = 0;
        for (band, change) in bands.zip(&count.changes) {
            current += change;
            let made = index.count(band) as i64;
            // Those of contours that are not seen at all are counted too.
            assert!(
                current >= made && current <= made + made / 8 + 4,
                "{current} {made}"
            );
        }
        assert!(count.edges >= shape.edges.len());
        check_shape(&shape, &budget).unwrap();
        let small = Budget {
            max_memory_bytes: 1 << 20,
            ..budget
        };
        assert!(check_shape(&shape, &small).is_err());
        assert!(
            EdgeCount::new(window, turned, &small)
                .add(&path.verbs)
                .is_err()
        );
    }

    #[test]
    fn long_chains_multiply_and_are_released() {
        let mut bounds = IRect::new(0, 0, 40, 40);
        let mut node = None;
        // The left side moves right by a pixel every ten clips.
        for i in 0..300_000 {
            let left = f64::from(i.min(200)) * 0.1;
            let shape = shape([left, 0.0, 40.0 - left, 39.5], bounds);
            bounds = bounds.intersect(shape.rect);
            node = Some(Arc::new(ClipNode::new(node, shape, bounds)));
        }
        let node = node.unwrap();
        assert_eq!(node.bounds(), IRect::new(20, 0, 40, 40));
        drop(node);

        let first = Arc::new(ClipNode::new(
            None,
            shape([1.5, 0.0, 9.0, 40.0], IRect::new(0, 0, 40, 40)),
            IRect::new(1, 0, 11, 40),
        ));
        let second = shape([1.25, 0.0, 4.5, 20.5], first.bounds());
        let rect = second.rect;
        let second = ClipNode::new(Some(first), second, rect);
        let work = WorkMeter::default();
        let mask = second.mask(&Budget::default(), &work).unwrap().unwrap();
        assert_eq!(mask.rect, IRect::new(1, 0, 6, 21));
        for (x, y, expected) in [
            (1, 3, 0.5 * 0.75),
            (2, 3, 1.0),
            (5, 3, 0.75),
            (2, 20, 0.5),
            (5, 20, 0.375),
        ] {
            assert_eq!(mask.get(x, y), expected);
        }
        // Later clips start from the known coverage.
        assert!(second.parent().is_none());
    }

    #[test]
    fn covered_chains_are_released() {
        let bounds = IRect::new(0, 0, 40, 40);
        let mut nodes = Vec::new();
        let mut last: Option<Arc<ClipNode>> = None;
        for i in 0..50 {
            let shape = shape([f64::from(i) * 0.1, 0.5, 30.0, 30.0], bounds);
            let before = last.clone();
            let node = Arc::new(ClipNode::new(last, shape, bounds));
            // A chain waits whole until something is painted through it.
            assert!(before.is_none_or(|before| node.chain_bytes > before.chain_bytes));
            assert!(node.parent().is_some() == (i > 0));
            nodes.push(Arc::downgrade(&node));
            last = Some(node);
        }
        let last = last.unwrap();
        let alone = Arc::new(ClipNode::new(
            None,
            shape([4.9, 0.5, 30.0, 30.0], bounds),
            bounds,
        ));
        assert_eq!(last.bytes_after(None), last.byte_size());
        assert!(last.bytes_after(Some(&alone)) > 40 * alone.byte_size());
        assert_eq!(nodes.iter().filter(|n| n.strong_count() > 0).count(), 50);
        let mask = last.mask(&Budget::default(), &WorkMeter::default());
        assert!(mask.unwrap().is_some());
        assert!(last.parent().is_none());
        assert_eq!(nodes.iter().filter(|n| n.strong_count() > 0).count(), 1);
        // Nobody can tell any more what it was made from.
        assert!(last.is_same(&last) && !last.is_same(&alone) && !alone.is_same(&last));
        // Only what is new counts after it.
        let next = ClipNode::new(Some(Arc::clone(&last)), shape([5.0; 4], bounds), bounds);
        assert_eq!(next.chain_bytes, last.byte_size() + next.byte_size());
    }

    #[test]
    fn rows_that_are_not_scanned_are_as_if_they_were() {
        let area = IRect::new(0, 16, 48, 32);
        let mut seed = 1u64;
        let mut random = |most: f64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 40) as f64 / f64::from(1 << 24) * most
        };
        let pixels = |rows: &ClipRows| {
            let mut all = vec![(0.0f32, 0); area.area()];
            for y in area.y0..area.y1 {
                for (run, points) in rows.row(y).iter().zip(rows.row_points(y)) {
                    for x in run.x0..run.x1 {
                        let at = (y - area.y0) as usize * area.width() + (x - area.x0) as usize;
                        all[at] = (run.cover, *points);
                    }
                }
            }
            all
        };
        let (mut same, mut whole) = (0, 0);
        for case in 0..400 {
            let rule = [FillRule::NonZero, FillRule::EvenOdd][case % 2];
            let (mut rows, mut scanner) = (ClipRows::default(), Scanner::default());
            let mut expected: Option<ClipRows> = None;
            for link in 0..12 {
                let mut path = Path::new();
                // Around the middle, with more or less corners, and some at whole heights.
                let corners = 3 + random(9.0) as usize;
                for i in 0..corners {
                    let angle = i as f64 / corners as f64 * std::f64::consts::TAU;
                    let radius = 10.0 + random(25.0);
                    let (x, y) = (24.0 + angle.cos() * radius, 24.0 + angle.sin() * radius);
                    let y = if random(1.0) < 0.3 { y.round() } else { y };
                    match i {
                        0 => path.move_to(x, y),
                        _ => path.line_to(x, y),
                    }
                }
                path.close();
                if link % 4 == 3 {
                    path.push_rect(random(20.0), 10.0 + random(8.0), 9.0, random(20.0));
                }
                let origin = [Point::new(0.0, 0.0)];
                let window = IRect::new(0, 0, 48, 48);
                let winding = Winding::Fill(rule);
                let shape = Shape::new(&path, &origin, winding, window, &Budget::default());
                let shape = shape.unwrap();
                let mut plain = ClipRows::default();
                plain.reset(area);
                plain.is_fine = true;
                shape.scan_points(
                    &mut scanner,
                    area.intersect(shape.rect),
                    |y, runs, points| {
                        plain.start(y);
                        match &expected {
                            Some(above) => plain.meet(above, y, runs, points),
                            None => {
                                plain.runs.extend_from_slice(runs);
                                plain.points.extend_from_slice(points);
                            }
                        }
                    },
                );
                plain.end();
                let node = ClipNode::new(None, shape, window);
                let mut next = ClipRows::default();
                let parent = (link > 0).then_some(&rows);
                node.rows(parent, true, area, &mut scanner, &mut next);
                assert_eq!(pixels(&next), pixels(&plain), "{case} {link}");
                for y in area.y0..area.y1 {
                    if next.is_as_parent(y) {
                        assert_eq!(next.row(y), rows.row(y));
                        assert_eq!(next.row_points(y), rows.row_points(y));
                        same += 1;
                    }
                }
                whole += usize::from(!next.is_empty());
                (rows, expected) = (next, Some(plain));
            }
        }
        // Otherwise it would prove nothing.
        assert!(same > 500 && whole > 500, "{same} {whole}");
    }

    /// Rows of a chain of clips, with their points.
    fn rows_of(shapes: impl IntoIterator<Item = Shape>, area: IRect) -> ClipRows {
        let (mut rows, mut next) = (ClipRows::default(), ClipRows::default());
        let mut scanner = Scanner::default();
        for (i, shape) in shapes.into_iter().enumerate() {
            let node = ClipNode::new(None, shape, area);
            node.rows(
                (i > 0).then_some(&rows),
                true,
                area,
                &mut scanner,
                &mut next,
            );
            std::mem::swap(&mut rows, &mut next);
        }
        rows
    }

    #[test]
    fn repeating_a_clip_takes_nothing_else_away() {
        let area = IRect::new(0, 0, 40, 16);
        let triangle = |right: f64| {
            let mut path = Path::new();
            path.move_to(2.3, 0.0);
            path.line_to(right, 3.7);
            path.line_to(9.1, 15.2);
            path.close();
            let origin = [Point::new(0.0, 0.0)];
            let rule = Winding::Fill(FillRule::NonZero);
            Shape::new(&path, &origin, rule, area, &Budget::default()).unwrap()
        };
        let once = rows_of([triangle(30.0)], area);
        let many = rows_of((0..500).map(|_| triangle(30.0)), area);
        assert_eq!(once.runs, many.runs);
        assert!(once.runs.iter().any(|r| r.cover < 1.0));
        // Nor do others around it.
        let around = (0..100).map(|i| triangle(35.0 - f64::from(i) * 0.05));
        let inside = rows_of(around.chain([triangle(30.0)]), area);
        assert_eq!(once.runs, inside.runs);
        // What two sides of a pixel have in common is nothing.
        let halves = [[0.0, 0.0, 5.5, 16.0], [5.5, 0.0, 9.0, 16.0]].map(|r| shape(r, area));
        assert!(rows_of(halves, area).is_empty());
    }

    #[test]
    fn band_constant_inside_handles_multi_segment_and_nonconvex_left_boundaries() {
        let window = IRect::new(0, 0, 100, 32);
        // Non-convex polygon with a multi-segment jagged left boundary (x in 5..15) and right
        // boundary at x = 90, enclosing [20..80] x [0..16].
        let mut path = Path::new();
        path.move_to(10.0, -4.0);
        path.line_to(5.0, 4.3);
        path.line_to(14.0, 8.7);
        path.line_to(6.0, 12.1);
        path.line_to(12.0, 20.0);
        path.line_to(90.0, 20.0);
        path.line_to(90.0, -4.0);
        path.close();
        let origin = [Point::new(0.0, 0.0)];
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let s = Shape::new(
                &path,
                &origin,
                Winding::Fill(rule),
                window,
                &Budget::default(),
            )
            .unwrap();
            // Strictly inside -> constant true even with multi-segment left boundary!
            let mut w = 0u64;
            assert_eq!(
                s.band_constant_inside(IRect::new(20, 0, 80, 16), &mut w),
                Some(true)
            );
            assert!(w > 0);
            // Strictly to the left -> constant false.
            assert_eq!(
                s.band_constant_inside(IRect::new(0, 0, 4, 16), &mut w),
                Some(false)
            );
            // Strictly to the right -> constant false.
            assert_eq!(
                s.band_constant_inside(IRect::new(92, 0, 100, 16), &mut w),
                Some(false)
            );
            // Crossing the left or right boundary -> None (needs scan conversion).
            assert_eq!(
                s.band_constant_inside(IRect::new(10, 0, 80, 16), &mut w),
                None
            );
            assert_eq!(
                s.band_constant_inside(IRect::new(20, 0, 95, 16), &mut w),
                None
            );
        }
    }
}
