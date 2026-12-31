//! Glyphs that are painted many times.
//!
//! All the copies of a glyph with the same size and orientation share its outline, already turned
//! into lines, and only their position is their own.
//!
//! The outlines of nearly all the glyphs do not overlap themselves, so the winding number is never
//! other than zero and one, or minus one. Then the coverage of a pixel is the sum of what each line
//! adds on its own: the area to its right, with a sign. That needs no order at all. Whether an
//! outline is one of those is found out by comparing both ways of painting it.

use crate::pool::bands;
use crate::raster::IRect;
use crate::scan::{Edge, Scanner};
use crate::shape::EdgeSink;
use crate::text::Outline;
use nova_core::path::{FillRule, Path};
use nova_core::{Budget, Matrix, NovaResult, Point, Rect};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

/// Size in pixels from which a glyph is not flattened as a whole.
const MAX_SIDE: f64 = 4096.0;
/// Coverage smaller than any rounding error that matters.
const TINY: f64 = 1e-9;

/// Segment that is not horizontal.
struct Line {
    x0: f64,
    y0: f64,
    y1: f64,
    /// Horizontal distance per row.
    slope: f64,
    /// 1 when the contour goes down along the line, -1 when it goes up.
    dir: f64,
}

/// Outline turned into lines.
pub(crate) struct Flat {
    /// By the height where they start.
    lines: Vec<Line>,
    /// Height of the tallest one.
    tallest: f64,
    bounds: Rect,
}

/// Memory that each thread reuses.
#[derive(Default)]
pub(crate) struct Cells {
    /// What each pixel adds to the coverage of the ones that follow in its row.
    changes: Vec<f64>,
    row: Vec<f32>,
}

impl Flat {
    /// `None` if there is nothing to paint.
    fn new(
        path: &Path,
        matrix: Matrix,
        window: IRect,
        budget: &Budget,
    ) -> NovaResult<Option<Self>> {
        let mut edges: Vec<Edge> = Vec::new();
        EdgeSink::new(&mut edges, Vec::new(), window, budget).path(&path.verbs, matrix)?;
        Ok(Self::from_edges(&edges))
    }

    fn from_edges(edges: &[Edge]) -> Option<Self> {
        let first = edges.first()?;
        let mut bounds = Rect::new(first.x0, first.y0, first.x0, first.y0);
        let mut lines = Vec::with_capacity(edges.len());
        let mut tallest = 0.0f64;
        for e in edges {
            tallest = tallest.max(e.y1 - e.y0);
            bounds.x0 = bounds.x0.min(e.x0).min(e.x1);
            bounds.x1 = bounds.x1.max(e.x0).max(e.x1);
            bounds.y0 = bounds.y0.min(e.y0);
            bounds.y1 = bounds.y1.max(e.y1);
            lines.push(Line {
                x0: e.x0,
                y0: e.y0,
                y1: e.y1,
                slope: (e.x1 - e.x0) / (e.y1 - e.y0),
                dir: f64::from(e.dir),
            });
        }
        lines.sort_by(|a, b| a.y0.total_cmp(&b.y0));
        Some(Self {
            lines,
            tallest,
            bounds,
        })
    }

    /// Lines of the outline.
    pub(crate) fn len(&self) -> usize {
        self.lines.len()
    }

    /// Pixels that it touches at a position.
    pub(crate) fn rect(&self, at: Point) -> IRect {
        let b = self.bounds;
        IRect::covering(Rect {
            x0: b.x0 + at.x,
            y0: b.y0 + at.y,
            x1: b.x1 + at.x,
            y1: b.y1 + at.y,
        })
    }

    /// Calls `emit` with the coverage of each row of `area`, which goes from side to side of the
    /// glyph.
    pub(crate) fn scan(
        &self,
        at: Point,
        area: IRect,
        cells: &mut Cells,
        mut emit: impl FnMut(i32, &[f32]),
    ) {
        let Cells { changes, row } = cells;
        self.add_up(at, area, changes);
        let width = area.width();
        row.resize(width, 0.0);
        for (y, changes) in (area.y0..).zip(changes.chunks_exact(width + PAD)) {
            let mut sum = changes[0];
            let mut cover = cover_of(sum);
            let mut covers = row.chunks_exact_mut(4);
            let mut changes = changes[1..=width].chunks_exact(4);
            for (covers, changes) in (&mut covers).zip(&mut changes) {
                // Most of the pixels are like the previous one.
                if changes.iter().all(|c| *c == 0.0) {
                    covers.fill(cover);
                    continue;
                }
                for (out, change) in covers.iter_mut().zip(changes) {
                    sum += change;
                    *out = cover_of(sum);
                }
                cover = cover_of(sum);
            }
            let rest = covers.into_remainder().iter_mut();
            for (out, change) in rest.zip(changes.remainder()) {
                sum += change;
                *out = cover_of(sum);
            }
            emit(y, row);
        }
    }

    /// Lines that may cross some rows, given by heights relative to the glyph.
    #[inline]
    fn lines_between(&self, top: f64, bottom: f64) -> &[Line] {
        if top <= self.bounds.y0 && bottom >= self.bounds.y1 {
            return &self.lines;
        }
        // The slack is larger than any rounding error.
        let reach = self.tallest + 1.0;
        let from = self.lines.partition_point(|l| l.y0 < top - reach);
        let to = self.lines.partition_point(|l| l.y0 < bottom + 1.0);
        &self.lines[from..to.max(from)]
    }

    /// Whether no two lines cross and the winding number is never other than zero and one, or minus
    /// one. It may be so even if this returns `false`, which it does when in doubt.
    fn is_clearly_simple(&self) -> bool {
        /// Lines at one height.
        const MAX_ACROSS: usize = 32;
        /// Distance, in pixels, that rounding errors do not reach.
        const NEAR: f64 = 1e-9;
        let mut heights: Vec<f64> = self.lines.iter().flat_map(|l| [l.y0, l.y1]).collect();
        heights.sort_unstable_by(f64::total_cmp);
        heights.dedup();
        let mut coming = self.lines.iter().peekable();
        let mut across: Vec<&Line> = Vec::new();
        let mut sides: Vec<(f64, f64, f64)> = Vec::new();
        let (mut least, mut most) = (0.0f64, 0.0f64);
        // Between two heights the lines keep their order, unless they cross.
        for slab in heights.windows(2) {
            let (top, bottom) = (slab[0], slab[1]);
            across.retain(|l| l.y1 > top);
            while let Some(line) = coming.next_if(|l| l.y0 <= top) {
                across.push(line);
            }
            if across.len() > MAX_ACROSS {
                return false;
            }
            sides.clear();
            sides.extend(across.iter().map(|l| {
                let x_at = |y: f64| l.x0 + (y - l.y0) * l.slope;
                (x_at(top), x_at(bottom), l.dir)
            }));
            sides.sort_unstable_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
            let crosses = |p: &[(f64, f64, f64)]| p[1].0 < p[0].0 - NEAR || p[1].1 < p[0].1 - NEAR;
            if sides.windows(2).any(crosses) {
                return false;
            }
            let mut winding = 0.0;
            for side in &sides {
                winding += side.2;
                (least, most) = (least.min(winding), most.max(winding));
            }
            if winding != 0.0 || most - least > 1.0 {
                return false;
            }
        }
        true
    }

    /// Fills `changes`, with a column more to the left of `area` and two to the right.
    fn add_up(&self, at: Point, area: IRect, changes: &mut Vec<f64>) {
        let (stride, height) = (area.width() + PAD, area.height());
        let total = stride * height;
        changes.clear();
        changes.resize(total, 0.0);
        let (left, top) = (f64::from(area.x0 - 1), f64::from(area.y0));
        let bottom = height as f64;
        for line in self.lines_between(top - at.y, top - at.y + bottom) {
            // The rows are whole numbers, so subtracting one leaves no rounding error, and the
            // result of a row does not depend on where the area starts.
            let (y0, y1) = (line.y0 + at.y - top, line.y1 + at.y - top);
            if y1 <= 0.0 || y0 >= bottom {
                continue;
            }
            let start = line.x0 + at.x - left;
            let x_at = |y: f64| start + (y - y0) * line.slope;
            let (mut y, end) = (y0.max(0.0), y1.min(bottom));
            let mut x = if y == y0 { start } else { x_at(y) };
            let row = y as usize;
            let mut from = row * stride;
            let mut next_row = (row + 1) as f64;
            while y < end {
                let below = end.min(next_row);
                let next = x_at(below);
                if let Some(cells) = changes.get_mut(from..from + stride) {
                    add_segment(cells, x, next, (below - y) * line.dir);
                }
                (x, y) = (next, below);
                from += stride;
                next_row += 1.0;
            }
        }
    }
}

/// Coverage of a pixel, given the area to the right of the lines with their signs.
#[inline(always)]
fn cover_of(sum: f64) -> f32 {
    match sum.abs() {
        c if c < TINY => 0.0,
        c if c > 1.0 - TINY => 1.0,
        c => c as f32,
    }
}

/// Columns of [`Cells::changes`] that are not pixels.
const PAD: usize = 3;

/// Adds a segment that goes from one abscissa to another while it goes down `height`.
#[inline(always)]
fn add_segment(cells: &mut [f64], a: f64, b: f64, height: f64) {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    // Rounding errors may leave them a little outside, but never by a pixel.
    let first = lo as usize;
    let last = (hi as usize).min(cells.len() - 2);
    if first >= last {
        let first = first.min(last);
        let mean = 0.5 * (lo + hi) - first as f64;
        cells[first] += height * (1.0 - mean);
        cells[first + 1] += height * mean;
        return;
    }
    let per_column = height / (hi - lo);
    let in_first = (first + 1) as f64 - lo;
    // Total coverage of the previous column.
    let mut before = 0.5 * in_first * in_first * per_column;
    cells[first] += before;
    for (i, cell) in cells[first + 1..last].iter_mut().enumerate() {
        let cover = per_column * (in_first + i as f64 + 0.5);
        *cell += cover - before;
        before = cover;
    }
    let in_last = hi - last as f64;
    let above = per_column * (in_first + (last - first - 1) as f64);
    let cover = above + per_column * in_last * (1.0 - 0.5 * in_last);
    cells[last] += cover - before;
    cells[last + 1] += height - cover;
}

/// Whether the outline of a glyph does not overlap itself, so that [`Flat::scan`] paints it well.
pub(crate) fn is_simple(path: &Path, bounds: Rect, budget: &Budget) -> bool {
    const SIDE: f64 = 32.0;
    const MAX_LINES: usize = 4096;
    let (w, h) = (bounds.x1 - bounds.x0, bounds.y1 - bounds.y0);
    let scale = SIDE / w.max(h);
    if !scale.is_finite() || scale <= 0.0 {
        return false;
    }
    let matrix = Matrix::new(
        scale,
        0.0,
        0.0,
        scale,
        -bounds.x0 * scale,
        -bounds.y0 * scale,
    );
    let rect = IRect::covering(Rect::new(0.0, 0.0, w * scale, h * scale));
    let rect = rect.intersect(IRect::new(0, 0, SIDE as i32 + 1, SIDE as i32 + 1));
    let mut edges = Vec::new();
    let made = EdgeSink::new(&mut edges, Vec::new(), rect, budget).path(&path.verbs, matrix);
    if made.is_err() || edges.len() > MAX_LINES {
        return false;
    }
    let Some(flat) = Flat::from_edges(&edges) else {
        return true;
    };
    if flat.is_clearly_simple() {
        return true;
    }
    let mut scanner = Scanner::default();
    let mut changes = Vec::new();
    let mut exact = Vec::new();
    let (mut least, mut most) = (0.0f64, 0.0f64);
    for band in bands(rect) {
        flat.add_up(Point::new(0.0, 0.0), band, &mut changes);
        exact.clear();
        exact.resize(band.area(), 0.0f32);
        scanner.scan(&edges, None, FillRule::NonZero, band, |y, runs| {
            let start = (y - band.y0) as usize * band.width();
            for run in runs {
                let (x0, x1) = ((run.x0 - band.x0) as usize, (run.x1 - band.x0) as usize);
                exact[start + x0..start + x1].fill(run.cover);
            }
        });
        let rows = changes.chunks_exact(band.width() + PAD);
        for (changes, exact) in rows.zip(exact.chunks_exact(band.width())) {
            let mut sum = changes[0];
            for (change, exact) in changes[1..].iter().zip(exact) {
                sum += change;
                (least, most) = (least.min(sum), most.max(sum));
                // The exact coverage is kept with less precision.
                if (sum.abs() - f64::from(*exact)).abs() > 1e-6 {
                    return false;
                }
            }
        }
    }
    least > -TINY || most < TINY
}

/// Glyph with some size and orientation, wherever it is.
pub(crate) struct Stamp {
    outline: Arc<Outline>,
    /// Text space to device space, except for the position.
    matrix: Matrix,
    flat: OnceLock<Option<Flat>>,
    /// Whether some chunk of a batch counts what computing the lines costs.
    is_counted: AtomicBool,
}

impl Stamp {
    /// `bounds` are those of the outline transformed by `matrix`. `None` if they are too large.
    pub(crate) fn new(outline: &Arc<Outline>, matrix: Matrix, bounds: Rect) -> Option<Self> {
        let fits = bounds.x1 - bounds.x0 <= MAX_SIDE && bounds.y1 - bounds.y0 <= MAX_SIDE;
        fits.then(|| Self {
            outline: Arc::clone(outline),
            matrix,
            flat: OnceLock::new(),
            is_counted: AtomicBool::new(false),
        })
    }

    /// Segments whose lines have to be computed, the first time that it is called.
    pub(crate) fn count(&self) -> usize {
        // Most of the times it only reads.
        let is_counted = &self.is_counted;
        if is_counted.load(Ordering::Relaxed) || is_counted.swap(true, Ordering::Relaxed) {
            return 0;
        }
        self.path().verbs.len()
    }

    pub(crate) fn path(&self) -> &Path {
        &self.outline.path
    }

    pub(crate) fn matrix(&self, at: Point) -> Matrix {
        Matrix {
            e: at.x,
            f: at.y,
            ..self.matrix
        }
    }

    /// Its lines, if the outline does not overlap itself. They are computed the first time.
    pub(crate) fn flat(&self, budget: &Budget) -> Option<&Flat> {
        let flat = self.flat.get_or_init(|| {
            if !self.outline.is_simple(budget) {
                return None;
            }
            let bounds = crate::dots::bounds_on(self.matrix, self.outline.bounds);
            let window = IRect::covering(bounds);
            let window = IRect::new(window.x0 - 1, window.y0 - 1, window.x1 + 1, window.y1 + 1);
            // Without memory for it, the error is reported when it is painted in another way.
            Flat::new(&self.outline.path, self.matrix, window, budget).ok()?
        });
        flat.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ring with a slanted bar inside, turned or not.
    fn glyph(turned: bool) -> Path {
        let mut path = Path::new();
        let mut contour = |points: &[(f64, f64)]| {
            path.move_to(points[0].0, points[0].1);
            points[1..].iter().for_each(|p| path.line_to(p.0, p.1));
            path.close();
        };
        contour(&[(0.0, 0.0), (0.1, 0.9), (0.6, 1.0), (0.8, 0.1)]);
        // The other way around: a hole.
        contour(&[(0.1, 0.1), (0.7, 0.15), (0.55, 0.9), (0.15, 0.8)]);
        contour(&[(0.2, 0.2), (0.22, 0.5), (0.5, 0.75), (0.45, 0.4)]);
        if turned {
            return path.transform(Matrix::new(-1.0, 0.0, 0.0, 1.0, 1.0, 0.0));
        }
        path
    }

    fn outline(path: Path) -> Arc<Outline> {
        Arc::new(Outline::new(path).unwrap())
    }

    #[test]
    fn stamps_are_like_any_other_shape() {
        let budget = Budget::default();
        for turned in [false, true] {
            let outline = outline(glyph(turned));
            for (n, matrix) in [
                Matrix::new(9.0, 0.0, 0.0, -11.0, 0.0, 0.0),
                Matrix::new(60.3, 8.1, 3.0, -71.7, 0.0, 0.0),
                Matrix::new(0.4, 0.0, 0.0, 0.4, 0.0, 0.0),
            ]
            .into_iter()
            .enumerate()
            {
                let bounds = crate::dots::bounds_on(matrix, outline.bounds);
                let stamp = Stamp::new(&outline, matrix, bounds).unwrap();
                let flat = stamp.flat(&budget).expect("it does not overlap itself");
                for at in [Point::new(40.0, 90.0), Point::new(17.37, 81.99)] {
                    // Not all of its rows are seen.
                    let rect = flat.rect(at).intersect(IRect::new(-100, 30, 200, 95));
                    let mut edges = Vec::new();
                    EdgeSink::new(&mut edges, Vec::new(), rect, &budget)
                        .path(&stamp.path().verbs, stamp.matrix(at))
                        .unwrap();
                    for band in bands(rect) {
                        let mut exact = vec![0.0f32; band.area()];
                        let start = |y: i32| (y - band.y0) as usize * band.width();
                        let rule = FillRule::NonZero;
                        Scanner::default().scan(&edges, None, rule, band, |y, runs| {
                            for r in runs {
                                let (from, to) = (r.x0 - band.x0, r.x1 - band.x0);
                                exact[start(y)..][from as usize..to as usize].fill(r.cover);
                            }
                        });
                        let mut rows = 0;
                        flat.scan(at, band, &mut Cells::default(), |y, covers| {
                            rows += 1;
                            for (a, b) in covers.iter().zip(&exact[start(y)..]) {
                                assert!((a - b).abs() < 1e-5, "{n} {at:?} {y}: {a} != {b}");
                            }
                        });
                        assert_eq!(rows, band.height());
                    }
                }
            }
        }
    }

    #[test]
    fn outlines_that_overlap_themselves_are_not_stamped() {
        let budget = Budget::default();
        let overlapping = |x: f64, clockwise: bool| {
            let mut path = Path::new();
            path.push_rect(0.0, 0.0, 1.0, 1.0);
            path.move_to(x, 0.25);
            let (a, b) = ((x + 1.0, 0.25), (x, 0.75));
            let (first, last) = if clockwise { (b, a) } else { (a, b) };
            path.line_to(first.0, first.1);
            path.line_to(x + 1.0, 0.75);
            path.line_to(last.0, last.1);
            path.close();
            outline(path)
        };
        // With itself, with a hole that comes out of it, and with something apart.
        assert!(!overlapping(0.5, false).is_simple(&budget));
        assert!(!overlapping(0.5, true).is_simple(&budget));
        assert!(overlapping(1.5, false).is_simple(&budget));
        assert!(!overlapping(1.5, true).is_simple(&budget));
        assert!(outline(glyph(false)).is_simple(&budget));
        let too_large = Rect::new(0.0, 0.0, MAX_SIDE + 1.0, 1.0);
        assert!(Stamp::new(&outline(glyph(false)), Matrix::IDENTITY, too_large).is_none());
    }

    #[test]
    fn new_glyphs_are_counted_once() {
        let outline = outline(glyph(false));
        let bounds = Rect::new(0.0, 0.0, 9.0, 9.0);
        let stamp = Stamp::new(&outline, Matrix::IDENTITY, bounds).unwrap();
        assert_eq!(stamp.count(), outline.path.verbs.len());
        assert_eq!((stamp.count(), stamp.count()), (0, 0));
    }

    /// Lines of some closed contours.
    fn flat(contours: &[&[(f64, f64)]]) -> Flat {
        let mut edges = Vec::new();
        for contour in contours {
            for (i, a) in contour.iter().enumerate() {
                let b = contour[(i + 1) % contour.len()];
                let (from, to, dir) = if a.1 < b.1 { (*a, b, 1) } else { (b, *a, -1) };
                edges.extend((from.1 != to.1).then_some(Edge {
                    x0: from.0,
                    y0: from.1,
                    x1: to.0,
                    y1: to.1,
                    dir,
                }));
            }
        }
        Flat::from_edges(&edges).unwrap()
    }

    #[test]
    fn outlines_are_simple_without_a_doubt_only_if_they_are() {
        let square = [(1.0, 1.0), (9.0, 1.0), (9.0, 9.0), (1.0, 9.0)];
        let part = |x0: f64, x1: f64| [(x0, 3.0), (x1, 3.0), (x1, 6.0), (x0, 6.0)];
        let reversed = |mut points: [(f64, f64); 4]| {
            points.reverse();
            points
        };
        let is_simple = |contours: &[&[(f64, f64)]]| flat(contours).is_clearly_simple();
        assert!(is_simple(&[&square]) && is_simple(&[&reversed(square)]));
        // A hole, which may touch the edge.
        assert!(is_simple(&[&square, &reversed(part(2.0, 5.0))]));
        assert!(is_simple(&[&reversed(square), &part(1.0, 5.0)]));
        // Two apart, that may share an edge, and with opposite directions.
        assert!(is_simple(&[&part(0.0, 2.0), &part(2.0, 5.0)]));
        assert!(!is_simple(&[&part(0.0, 2.0), &reversed(part(3.0, 5.0))]));
        // One inside of the other, one that comes out, and one that crosses itself.
        assert!(!is_simple(&[&square, &part(2.0, 5.0)]));
        assert!(!is_simple(&[&square, &part(7.0, 12.0)]));
        assert!(!is_simple(&[&square, &reversed(part(7.0, 12.0))]));
        assert!(!is_simple(&[&[
            (0.0, 0.0),
            (5.0, 5.0),
            (5.0, 0.0),
            (0.0, 5.0)
        ]]));
        // Too many lines at the same height are left to the general way.
        let row: Vec<_> = (0..17)
            .map(|i| part(f64::from(i) * 3.0, f64::from(i) * 3.0 + 1.0))
            .collect();
        let row: Vec<&[(f64, f64)]> = row.iter().map(|p| &p[..]).collect();
        assert!(is_simple(&row[..16]) && !is_simple(&row));
        // Wherever each one of many random triangles and its hole are, the sum of their areas is
        // that of the shape only if they do not overlap.
        let mut seed = 77u64;
        let mut unit = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64
        };
        let budget = Budget::default();
        let (mut simple, mut others) = (0, 0);
        for _ in 0..3000 {
            let mut path = Path::new();
            for _ in 0..2 {
                let (x, y) = (unit() * 20.0, unit() * 20.0);
                let mut at = || (x + unit() * 12.0, y + unit() * 12.0);
                let first = at();
                path.move_to(first.0, first.1);
                for (x, y) in [at(), at()] {
                    path.line_to(x, y);
                }
                path.close();
            }
            let rect = IRect::new(0, 0, 33, 33);
            let mut edges = Vec::new();
            EdgeSink::new(&mut edges, Vec::new(), rect, &budget)
                .path(&path.verbs, Matrix::IDENTITY)
                .unwrap();
            let flat = Flat::from_edges(&edges).unwrap();
            if !flat.is_clearly_simple() {
                others += 1;
                continue;
            }
            simple += 1;
            let mut exact = vec![0.0f32; rect.area()];
            for band in bands(rect) {
                let rule = FillRule::NonZero;
                Scanner::default().scan(&edges, None, rule, band, |y, runs| {
                    for run in runs {
                        let row = &mut exact[y as usize * rect.width()..][..rect.width()];
                        row[run.x0 as usize..run.x1 as usize].fill(run.cover);
                    }
                });
            }
            flat.scan(
                Point::new(0.0, 0.0),
                rect,
                &mut Cells::default(),
                |y, row| {
                    let exact = &exact[y as usize * rect.width()..];
                    let error = row.iter().zip(exact).map(|(a, b)| (a - b).abs());
                    assert!(error.fold(0.0, f32::max) < 1e-5, "{path:?}");
                },
            );
        }
        assert!(simple > 300 && others > 300, "{simple} {others}");
    }
}
