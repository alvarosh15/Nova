//! Chains of clipping paths (ISO 32000-1 §8.5.4).
//!
//! Every `W` adds a node that refers to the previous clip. Nothing is rasterized until something is
//! painted, and then only the bands of rows that are needed, as sparse runs: a chain of thousands
//! of clips costs in proportion to the outlines that are visible, not to the area they enclose.

use crate::pool::{bands, par_jobs, take};
use crate::raster::{CoverageMask, IRect, threads_for};
use crate::scan::{BAND_ROWS, Run, Scanner, intersect_runs};
use crate::shape::Shape;
use crate::transparency::SoftMaskValues;
use crate::work::WorkMeter;
use nova_core::{Budget, NovaResult};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Result of the clip up to one node: a mask, or nothing if it covers all of its bounds.
type Covered = Option<Arc<CoverageMask>>;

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
    /// Coverage of the whole chain, once it has been needed at once.
    covered: OnceLock<Covered>,
}

impl ClipNode {
    pub(crate) fn new(parent: Option<Arc<Self>>, shape: Shape, bounds: IRect) -> Self {
        Self {
            parent,
            cover: Cover::Shape(shape),
            bounds,
            covered: OnceLock::new(),
        }
    }

    /// Node for what is painted through a soft mask.
    pub(crate) fn soft(
        parent: Option<Arc<Self>>,
        mask: Arc<SoftMaskValues>,
        bounds: IRect,
    ) -> Self {
        Self {
            parent,
            cover: Cover::Soft(mask),
            bounds,
            covered: OnceLock::new(),
        }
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
        size_of::<Self>() + own + covered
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

    /// Computes the rows of the clip in `area`, inside one band, from those of its parent, which is
    /// the one that `parent` returns.
    pub(crate) fn rows(
        &self,
        parent: Option<&ClipRows>,
        area: IRect,
        scanner: &mut Scanner,
        out: &mut ClipRows,
    ) {
        let area = area.intersect(self.bounds);
        out.reset(area);
        match self.covered.get() {
            Some(Some(mask)) => {
                for y in area.y0..area.y1 {
                    out.start(y);
                    out.compress(area.x0, mask.row(y, area.x0, area.x1));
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
            }
            None => match &self.cover {
                Cover::Shape(shape) => shape.scan(scanner, area, |y, runs| {
                    out.start(y);
                    match parent {
                        Some(parent) => intersect_runs(parent.row(y), runs, |r| out.runs.push(r)),
                        None => out.runs.extend_from_slice(runs),
                    }
                }),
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
                    node.rows((i > 0).then_some(&*rows), band, scanner, next);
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
    /// Where the runs of each row start, plus the end of the last one.
    starts: [u32; BAND_ROWS as usize + 1],
    /// Rows started so far.
    rows: usize,
}

impl ClipRows {
    fn reset(&mut self, area: IRect) {
        self.area = area;
        self.runs.clear();
        self.rows = 0;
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
        if y < self.area.y0 || y >= self.area.y1 {
            return &[];
        }
        let row = (y - self.area.y0) as usize;
        &self.runs[self.starts[row] as usize..self.starts[row + 1] as usize]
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
        self.runs.capacity() * size_of::<Run>()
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
}
