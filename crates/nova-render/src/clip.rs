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
use crate::scan::{BAND_ROWS, Edge, Points, Run, Scanner, band_of, intersect_runs};
use crate::shape::Shape;
use crate::transparency::SoftMaskValues;
use crate::work::WorkMeter;
use nova_core::path::PathVerb;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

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

/// Intersection of a clip with one more path.
#[derive(Debug)]
pub(crate) struct ClipNode {
    parent: Option<Arc<ClipNode>>,
    cover: Cover,
    /// Pixels that the whole chain may cover.
    bounds: IRect,
    /// The rectangle that the whole chain leaves of them, if it is one parallel to the axes.
    frame: Option<Rect>,
    /// Whether there are only paths in the chain, and no soft masks.
    is_hard: bool,
    /// Nodes of the whole chain.
    depth: u32,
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
        Self {
            frame,
            is_hard: parent.as_ref().is_none_or(|p| p.is_hard),
            depth: Self::depth_in(parent.as_ref()),
            parent,
            cover: Cover::Shape(shape),
            bounds,
            covered: OnceLock::new(),
            points: OnceLock::new(),
        }
    }

    /// Node for what is painted through a soft mask.
    pub(crate) fn soft(
        parent: Option<Arc<Self>>,
        mask: Arc<SoftMaskValues>,
        bounds: IRect,
    ) -> Self {
        Self {
            depth: Self::depth_in(parent.as_ref()),
            parent,
            cover: Cover::Soft(mask),
            bounds,
            frame: None,
            is_hard: false,
            covered: OnceLock::new(),
            points: OnceLock::new(),
        }
    }

    /// Depth of a node made from `parent`.
    fn depth_in(parent: Option<&Arc<Self>>) -> u32 {
        parent.map_or(1, |p| p.depth.saturating_add(1))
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
    pub(crate) fn parent(&self) -> Option<&Arc<Self>> {
        match self.covered.get() {
            Some(_) => None,
            None => self.parent.as_ref(),
        }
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
        let (mut a, mut b) = (self, other);
        for _ in 0..LINKS {
            if Arc::ptr_eq(a, b) {
                return true;
            }
            let (Cover::Shape(p), Cover::Shape(q)) = (&a.cover, &b.cover) else {
                return false;
            };
            if p.edges.len() > EDGES || p.rule != q.rule || p.edges != q.edges {
                return false;
            }
            match (&a.parent, &b.parent) {
                (None, None) => return true,
                (Some(next_a), Some(next_b)) => (a, b) = (next_a, next_b),
                _ => return false,
            }
        }
        false
    }

    /// Records the coverage of the whole chain, given for the bounds of the node.
    pub(crate) fn set_covered(&self, mask: CoverageMask) {
        let mask = (!mask.is_fully_covered()).then(|| Arc::new(mask));
        // Another value could only be the same one.
        let _ = self.covered.set(mask);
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
                Cover::Shape(shape) => {
                    let scan_area = match parent {
                        Some(p) => area.intersect(p.active_bounds()),
                        None => area,
                    };
                    if !scan_area.is_empty() {
                        match shape.band_constant_inside(scan_area, &mut scanner.work) {
                            Some(true) => match parent {
                                Some(parent) => out.copy_from(parent, scan_area),
                                None => {
                                    for y in scan_area.y0..scan_area.y1 {
                                        out.start(y);
                                        out.runs.push(Run {
                                            x0: scan_area.x0,
                                            x1: scan_area.x1,
                                            cover: 1.0,
                                        });
                                    }
                                    if is_fine {
                                        out.points.resize(out.runs.len(), Points::MAX);
                                    }
                                }
                            },
                            Some(false) => {}
                            None if is_fine => {
                                shape.scan_points(scanner, scan_area, |y, runs, points| {
                                    out.start(y);
                                    match parent {
                                        Some(parent) => out.meet(parent, y, runs, points),
                                        None => {
                                            out.runs.extend_from_slice(runs);
                                            out.points.extend_from_slice(points);
                                        }
                                    }
                                });
                            }
                            None => shape.scan(scanner, scan_area, |y, runs| {
                                out.start(y);
                                match parent {
                                    Some(parent) => {
                                        intersect_runs(parent.row(y), runs, |r| out.runs.push(r))
                                    }
                                    None => out.runs.extend_from_slice(runs),
                                }
                            }),
                        }
                    }
                }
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
        let mut chain = vec![self];
        while let Some(parent) = chain[chain.len() - 1].parent() {
            chain.push(parent);
        }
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
        let mut next = self.parent.take();
        while let Some(node) = next {
            next = Arc::into_inner(node).and_then(|mut node| node.parent.take());
        }
    }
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
}

impl ClipRows {
    fn reset(&mut self, area: IRect) {
        self.area = area;
        self.runs.clear();
        self.points.clear();
        self.rows = 0;
    }

    /// Tight bounding box of all non-empty runs in this band.
    pub(crate) fn active_bounds(&self) -> IRect {
        if self.runs.is_empty() {
            return IRect::EMPTY;
        }
        let mut x0 = i32::MAX;
        let mut x1 = i32::MIN;
        let mut y0 = i32::MAX;
        let mut y1 = i32::MIN;
        for row in 0..self.area.height() {
            let start = self.starts[row] as usize;
            let end = self.starts[row + 1] as usize;
            if start < end {
                let y = self.area.y0 + row as i32;
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
                x0 = x0.min(self.runs[start].x0);
                x1 = x1.max(self.runs[end - 1].x1);
            }
        }
        if x0 < x1 && y0 < y1 {
            IRect::new(x0, y0, x1, y1)
        } else {
            IRect::EMPTY
        }
    }

    /// Copies the runs (and points, if `self.is_fine`) of `other` clipped to `area`.
    fn copy_from(&mut self, other: &Self, area: IRect) {
        if self.area == other.area && area == self.area && self.is_fine == other.is_fine {
            self.runs.extend_from_slice(&other.runs);
            if self.is_fine {
                self.points.extend_from_slice(&other.points);
            }
            self.starts = other.starts;
            self.rows = other.rows;
            return;
        }
        for y in area.y0..area.y1 {
            let runs = other.row(y);
            if runs.is_empty() {
                continue;
            }
            self.start(y);
            if self.is_fine {
                let pts = other.row_points(y);
                for (r, &p) in runs.iter().zip(pts) {
                    let (rx0, rx1) = (r.x0.max(area.x0), r.x1.min(area.x1));
                    if rx0 < rx1 {
                        self.runs.push(Run {
                            x0: rx0,
                            x1: rx1,
                            cover: r.cover,
                        });
                        self.points.push(p);
                    }
                }
            } else {
                for r in runs {
                    let (rx0, rx1) = (r.x0.max(area.x0), r.x1.min(area.x1));
                    if rx0 < rx1 {
                        self.runs.push(Run {
                            x0: rx0,
                            x1: rx1,
                            cover: r.cover,
                        });
                    }
                }
            }
        }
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
