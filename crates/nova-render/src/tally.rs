//! Coverage of crowded paths as a sum of signed areas.
//!
//! The scan converter finds out what is inside from the order of the edges in each pixel, which
//! takes long where thousands of them meet. When no point is inside more than one polygon there is
//! nothing to find out: the coverage of a pixel is the sum of the areas that each edge leaves to
//! its right, whatever their order. A [`Tally`] adds them up, and [`Strips`] proves that the
//! polygons do not overlap.
//!
//! The sums are of integers, so they do not depend on how the edges are shared out among threads.

use crate::curve::flatten;
use crate::pattern::extent;
use crate::pool::par_jobs;
use crate::raster::{CoverageMask, FLATNESS, IRect};
use crate::rope::{Cut, Segments};
use crate::scan::Edge;
use crate::shape::{EdgeOut, EdgeSink};
use crate::stroke::{Scratch, stroke};
use nova_core::path::{PathVerb, StrokeStyle};
use nova_core::pool::default_threads;
use nova_core::{Budget, Matrix, Point, Rect};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

/// Bits of the fraction of a pixel in the sums. They wrap around, which cancels out: the results
/// are between -1 and 1.
const BITS: u32 = 36;
const ONE: i64 = 1 << BITS;
/// Coverage that is only the rounding of many sums.
const NOTHING: f64 = 1e-6;
/// Paths with fewer segments are left to the scan converter, and those with few for the pixels
/// where they are.
const MIN_VERBS: usize = 1 << 13;
const PIXELS_PER_VERB: usize = 16;
/// Segments that each thread takes at a time.
const PART_VERBS: usize = 1 << 14;
/// Strips that boxes may form.
const MAX_STRIPS: usize = 1 << 14;

#[inline(always)]
fn to_fixed(v: f64) -> i64 {
    (v * ONE as f64).round_ties_even() as i64
}

/// Sums of a surface.
#[derive(Default)]
pub(crate) struct Tally {
    rect: IRect,
    /// For each pixel, how much larger its coverage is than that of the previous one.
    changes: Vec<i64>,
    /// Which rows have edges.
    used: Vec<bool>,
}

impl Tally {
    pub(crate) fn new(rect: IRect) -> Self {
        Self {
            rect,
            // Rows that are never used take no memory.
            changes: vec![0; rect.area()],
            used: vec![false; rect.height()],
        }
    }

    /// Starts again with a small surface, reusing memory.
    fn reset(&mut self, rect: IRect) {
        self.rect = rect;
        self.changes.clear();
        self.changes.resize(rect.area(), 0);
        self.used.clear();
        self.used.resize(rect.height(), false);
    }

    /// Position of a point relative to the surface.
    #[inline(always)]
    fn place(&self, p: Point) -> (f64, i64) {
        let end = self.used.len() as i64 * ONE;
        let y = to_fixed(p.y - f64::from(self.rect.y0)).clamp(0, end);
        (p.x - f64::from(self.rect.x0), y)
    }

    /// Rows with edges, and their positions.
    fn rows(&self) -> impl DoubleEndedIterator<Item = (usize, &[i64])> {
        let rows = self.changes.chunks_exact(self.rect.width().max(1));
        let rows = rows.zip(&self.used).enumerate();
        rows.filter_map(|(i, (row, used))| used.then_some((i, row)))
    }

    /// Coverage of a row.
    fn coverage(row: &[i64]) -> impl Iterator<Item = f32> {
        let mut sum = 0i64;
        row.iter().map(move |change| {
            sum = sum.wrapping_add(*change);
            // The orientation of the polygons is the same for all of them.
            let cover = (sum as f64 * (1.0 / ONE as f64)).abs().min(1.0);
            if cover < NOTHING { 0.0 } else { cover as f32 }
        })
    }

    /// Adds an edge that goes down `height` units inside the pixel `column`, where its average
    /// abscissa is `x`. It is negative if it goes up.
    #[inline(always)]
    fn add(row: &mut [i64], column: usize, x: f64, height: i64) {
        let own = (height as f64 * (1.0 - x)).round_ties_even() as i64;
        row[column] = row[column].wrapping_add(own);
        if let Some(next) = row.get_mut(column + 1) {
            *next = next.wrapping_add(height - own);
        }
    }

    /// Adds an edge between two points relative to the surface, both of them inside.
    #[inline(always)]
    fn line(&mut self, a: (f64, i64), b: (f64, i64)) {
        let (top, bottom) = (a.1.min(b.1), a.1.max(b.1));
        if top == bottom {
            return;
        }
        let row = (top >> BITS) as usize;
        let (left, right) = if a.0 <= b.0 { (a.0, b.0) } else { (b.0, a.0) };
        let column = left as usize;
        let width = self.rect.width();
        let is_small = (bottom - 1) >> BITS == top >> BITS
            && left >= 0.0
            && column < width
            && right <= (column + 1) as f64;
        if is_small {
            // Nearly all the edges of small shapes are inside of a pixel.
            let x = 0.5 * (left + right) - column as f64;
            self.used[row] = true;
            let row = &mut self.changes[row * width..][..width];
            return Self::add(row, column, x, b.1 - a.1);
        }
        self.long_line(a, b);
    }

    /// The same for any edge.
    fn long_line(&mut self, a: (f64, i64), b: (f64, i64)) {
        let ((x0, y0), (x1, y1), dir) = if a.1 < b.1 { (a, b, 1) } else { (b, a, -1) };
        let width = self.rect.width();
        let (first, last) = ((y0 >> BITS) as usize, ((y1 - 1) >> BITS) as usize);
        let column = x0 as usize;
        if x0 == x1 && x0 >= 0.0 && column < width {
            for i in first..=last {
                let row_top = (i as i64) << BITS;
                let height = (row_top + ONE).min(y1) - row_top.max(y0);
                self.used[i] = true;
                let row = &mut self.changes[i * width..][..width];
                Self::add(row, column, x0 - column as f64, dir * height);
            }
            return;
        }
        let slope = (x1 - x0) / (y1 - y0) as f64;
        let (min, max) = (x0.min(x1), x0.max(x1));
        let mut from = (x0, y0);
        for i in first..=last {
            let bottom = ((i as i64 + 1) << BITS).min(y1);
            let x = if bottom == y1 {
                x1
            } else {
                (x0 + (bottom - y0) as f64 * slope).clamp(min, max)
            };
            self.used[i] = true;
            let row = &mut self.changes[i * width..][..width];
            Self::piece(row, from, (x, bottom), dir);
            from = (x, bottom);
        }
    }

    /// Adds the piece of an edge inside a row, from `(x0, y0)` to `(x1, y1)`.
    fn piece(row: &mut [i64], (x0, y0): (f64, i64), (x1, y1): (f64, i64), dir: i64) {
        let width = row.len() as f64;
        let (left, right) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        if left >= width || y0 == y1 {
            return;
        }
        if right <= 0.0 {
            return Self::add(row, 0, 0.0, dir * (y1 - y0));
        }
        let column = left.max(0.0).floor();
        if left >= 0.0 && right <= column + 1.0 {
            let x = 0.5 * (left + right) - column;
            return Self::add(row, column as usize, x, dir * (y1 - y0));
        }
        // From left to right. What each pixel gets is the same going up or down.
        let slope = (y1 - y0) as f64 / (right - left);
        let total = y1 - y0;
        let height_at = |x: f64| (((x - left) * slope).round_ties_even() as i64).min(total);
        let (mut x, mut done) = (left, 0);
        if left < 0.0 {
            done = height_at(0.0);
            x = 0.0;
            Self::add(row, 0, 0.0, dir * done);
        }
        let mut column = x.floor();
        while column < width && x < right {
            let next = (column + 1.0).min(right);
            let height = match next == right {
                true => total,
                false => height_at(next).max(done),
            };
            let middle = 0.5 * (x + next) - column;
            Self::add(row, column as usize, middle, dir * (height - done));
            (x, done) = (next, height);
            column += 1.0;
        }
    }

    /// Adds the sums of another tally of the same surface.
    fn merge(&mut self, other: &Self) {
        let width = self.rect.width();
        for (i, row) in other.rows() {
            self.used[i] = true;
            for (a, b) in self.changes[i * width..].iter_mut().zip(row) {
                *a = a.wrapping_add(*b);
            }
        }
    }

    /// Coverage of the rows with edges.
    fn into_mask(self) -> CoverageMask {
        let mut used = self.rows().map(|(i, _)| i);
        let Some(first) = used.next() else {
            return CoverageMask::empty();
        };
        let last = used.next_back().unwrap_or(first);
        let rect = IRect {
            y0: self.rect.y0 + first as i32,
            y1: self.rect.y0 + last as i32 + 1,
            ..self.rect
        };
        let width = rect.width();
        let mut alpha = Vec::with_capacity(rect.area());
        for row in self.changes[first * width..][..rect.area()].chunks_exact(width) {
            alpha.extend(Self::coverage(row));
        }
        CoverageMask { rect, alpha }
    }
}

impl EdgeOut for Tally {
    fn edge(&mut self, e: Edge) {
        let points = [Point::new(e.x0, e.y0), Point::new(e.x1, e.y1)].map(|p| self.place(p));
        match e.dir {
            1 => self.line(points[0], points[1]),
            _ => self.line(points[1], points[0]),
        }
    }

    fn polygon(&mut self, points: &[Point], dir: i32) {
        let Some(last) = points.last() else {
            return;
        };
        let mut a = self.place(*last);
        for p in points {
            let b = self.place(*p);
            match dir {
                1 => self.line(a, b),
                _ => self.line(b, a),
            }
            a = b;
        }
    }

    fn count(&self) -> usize {
        0
    }
}

/// Coverage of contours so small that they touch four pixels at most.
#[derive(Default)]
pub(crate) struct Specks {
    tally: Tally,
    points: Vec<Point>,
}

impl Specks {
    /// Pixels touched by the interior of a path transformed by `m`, and coverage of each one.
    /// `None` unless they are inside `window` and the path is a single contour that goes around its
    /// middle once, so that both filling rules agree and its coverage is a sum of areas.
    pub(crate) fn fill(
        &mut self,
        verbs: &[PathVerb],
        m: Matrix,
        window: IRect,
    ) -> Option<(IRect, [f32; 4])> {
        const MAX_VERBS: usize = 32;
        const MAX_PIXELS: usize = 4;
        let (&PathVerb::MoveTo(start), rest) = verbs.split_first()? else {
            return None;
        };
        let rest = match rest.split_last()? {
            (PathVerb::Close, rest) => rest,
            _ => rest,
        };
        if rest.len() > MAX_VERBS {
            return None;
        }
        let start = m.transform_point(start);
        let near = |p: Point| {
            let p = m.transform_point(p);
            let max = MAX_PIXELS as f64;
            ((p.x - start.x).abs() < max && (p.y - start.y).abs() < max).then_some(p)
        };
        let points = &mut self.points;
        points.clear();
        points.push(start);
        for verb in rest {
            match *verb {
                PathVerb::LineTo(p) => points.push(near(p)?),
                PathVerb::CubicTo(b, c, d) => {
                    let a = points[points.len() - 1];
                    flatten([a, near(b)?, near(c)?, near(d)?], FLATNESS, points);
                }
                PathVerb::MoveTo(_) | PathVerb::Close => return None,
            }
        }
        let bounds = extent(points);
        let rect = IRect::covering(bounds);
        if rect.is_empty() || rect.area() > MAX_PIXELS || !window.contains(rect) {
            return None;
        }
        let area = area_around_middle(points)?;
        let mut alpha = [0.0; MAX_PIXELS];
        if rect.area() == 1 {
            alpha[0] = area.min(1.0) as f32;
            return Some((rect, alpha));
        }
        self.tally.reset(rect);
        self.tally.polygon(points, 1);
        let rows = self.tally.changes.chunks_exact(rect.width());
        for (out, row) in alpha.chunks_mut(rect.width()).zip(rows) {
            for (out, cover) in out.iter_mut().zip(Tally::coverage(row)) {
                *out = cover;
            }
        }
        Some((rect, alpha))
    }
}

/// Area of a polygon that goes around the average of its vertices exactly once, always in the same
/// direction. No point can be twice inside of such a polygon.
fn area_around_middle(points: &[Point]) -> Option<f64> {
    let share = 1.0 / points.len() as f64;
    let sum = points.iter().fold(Point::new(0.0, 0.0), |s, p| {
        Point::new(s.x + p.x, s.y + p.y)
    });
    let from_middle = |p: Point| Point::new(p.x - sum.x * share, p.y - sum.y * share);
    let (mut left, mut right, mut rises) = (false, false, 0);
    let mut area = 0.0;
    let mut a = from_middle(points[points.len() - 1]);
    for p in points {
        let b = from_middle(*p);
        if a == b {
            continue;
        }
        let cross = a.x * b.y - a.y * b.x;
        // The direction is not clear next to the middle.
        if cross.abs() < 1e-12 {
            return None;
        }
        left |= cross > 0.0;
        right |= cross < 0.0;
        rises += usize::from(a.y < 0.0 && b.y >= 0.0);
        area += cross;
        a = b;
    }
    (left != right && rises == 1).then_some(area.abs() * 0.5)
}

/// Consecutive boxes, each one entirely beyond the previous one along some axis.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Strip {
    along: (f64, f64),
    across: (f64, f64),
    /// 1 if the boxes go up along the axis, -1 if they go down, and 0 if there is only one.
    direction: i8,
}

impl Strip {
    /// Appends another strip, unless some of its boxes could overlap these ones.
    fn join(&mut self, next: &Self) -> bool {
        let up = self.along.1 < next.along.0 && self.direction >= 0 && next.direction >= 0;
        let down = next.along.1 < self.along.0 && self.direction <= 0 && next.direction <= 0;
        if !up && !down {
            return false;
        }
        self.along = match up {
            true => (self.along.0, next.along.1),
            false => (next.along.0, self.along.1),
        };
        self.across.0 = self.across.0.min(next.across.0);
        self.across.1 = self.across.1.max(next.across.1);
        self.direction = if up { 1 } else { -1 };
        true
    }
}

/// Proof that a sequence of boxes do not overlap: they form strips along one of the axes, and the
/// strips do not overlap across it. It may miss it if they come in some other order.
#[derive(Debug, Clone)]
pub(crate) struct Strips {
    /// Along each axis. `None` if there are too many.
    lists: [Option<Vec<Strip>>; 2],
}

impl Default for Strips {
    fn default() -> Self {
        Self {
            lists: [Some(Vec::new()), Some(Vec::new())],
        }
    }
}

impl Strips {
    pub(crate) fn add(&mut self, b: Rect) {
        let (x, y) = ((b.x0, b.x1), (b.y0, b.y1));
        for (list, (along, across)) in self.lists.iter_mut().zip([(x, y), (y, x)]) {
            let strip = Strip {
                along,
                across,
                direction: 0,
            };
            Self::push(list, strip);
        }
    }

    /// Something was added that may overlap anything.
    pub(crate) fn give_up(&mut self) {
        self.lists = [None, None];
    }

    pub(crate) fn is_hopeless(&self) -> bool {
        self.lists.iter().all(Option::is_none)
    }

    fn push(list: &mut Option<Vec<Strip>>, strip: Strip) {
        let Some(strips) = list else {
            return;
        };
        if strips.last_mut().is_some_and(|last| last.join(&strip)) {
            return;
        }
        if strips.len() >= MAX_STRIPS {
            *list = None;
            return;
        }
        strips.push(strip);
    }

    /// Adds the boxes that follow these ones.
    fn append(&mut self, next: Self) {
        for (list, next) in self.lists.iter_mut().zip(next.lists) {
            match next {
                Some(next) => next.into_iter().for_each(|s| Self::push(list, s)),
                None => *list = None,
            }
        }
    }

    pub(crate) fn are_apart(self) -> bool {
        self.lists.into_iter().flatten().any(|mut strips| {
            strips.sort_unstable_by(|a, b| a.across.0.total_cmp(&b.across.0));
            strips.windows(2).all(|s| s[0].across.1 < s[1].across.0)
        })
    }
}

/// Some subpaths of a path.
struct Part {
    verbs: Cut,
    strips: Strips,
    painted: f64,
}

/// Coverage of the stroke of a crowded path inside `window`, and fraction of it that is painted.
/// `None` if it does not pay, or if the outlines of its subpaths could overlap.
pub(crate) fn stroke_apart(
    path: Segments<'_>,
    style: &StrokeStyle,
    matrix: Matrix,
    window: IRect,
    budget: &Budget,
) -> Option<(CoverageMask, f64)> {
    if path.len() < MIN_VERBS
        || path.len().saturating_mul(PIXELS_PER_VERB) < window.area()
        || window.is_empty()
        || !style.dash_array.is_empty()
    {
        return None;
    }
    let parts = path.cut(PART_VERBS);
    let threads = default_threads().min(parts.len());
    if window
        .area()
        .saturating_mul(size_of::<i64>() * (threads + 1))
        > budget.max_memory_bytes
    {
        return None;
    }
    let mut parts: Vec<Part> = parts
        .into_iter()
        .map(|verbs| Part {
            verbs,
            strips: Strips::default(),
            painted: 1.0,
        })
        .collect();
    let hopeless = AtomicBool::new(false);
    let run = |part: &mut Part, sink: &mut EdgeSink<'_, Tally>, room: &mut (Scratch, Vec<_>)| {
        let (scratch, verbs) = room;
        let verbs = path.part(&part.verbs, verbs);
        let strips = Some(&mut part.strips);
        let seen = window.to_rect();
        match stroke(verbs, style, matrix, seen, budget, scratch, sink, strips) {
            Ok(painted) => part.painted = painted,
            // It is found again, always the same one, by who does it the other way.
            Err(_) => part.strips.give_up(),
        }
        if part.strips.is_hopeless() {
            hopeless.store(true, Ordering::Relaxed);
        }
    };
    let mut tallies: Vec<Tally> = (0..threads).map(|_| Tally::new(window)).collect();
    // What is close in the path is usually close in the drawing. Each thread takes the parts of its
    // own share, so that it only touches some of the rows, and then the last ones of the others.
    let share = parts.len().div_ceil(threads.max(1)).max(1);
    let shares: Vec<_> = parts.chunks_mut(share).map(|s| s.iter_mut()).collect();
    let shares: Vec<_> = shares.into_iter().map(Mutex::new).collect();
    let next = |own: usize| {
        let share = |i: usize| shares[i].lock().unwrap_or_else(PoisonError::into_inner);
        let first = share(own % shares.len()).next();
        let others = (1..shares.len()).map(|i| (own + i) % shares.len());
        first.or_else(|| others.into_iter().find_map(|i| share(i).next_back()))
    };
    par_jobs(
        tallies.iter_mut().enumerate().collect(),
        threads,
        || (),
        |(), (own, tally)| {
            let mut sink = EdgeSink::new(tally, Vec::new(), window, budget);
            let mut room = (Scratch::default(), Vec::new());
            while !hopeless.load(Ordering::Relaxed) {
                match next(own) {
                    Some(part) => run(part, &mut sink, &mut room),
                    None => return,
                }
            }
        },
    );
    if hopeless.into_inner() {
        return None;
    }
    let painted = parts.first()?.painted;
    let mut strips = Strips::default();
    for part in parts {
        strips.append(part.strips);
    }
    if !strips.are_apart() {
        return None;
    }
    let mut tallies = tallies.into_iter();
    let mut total = tallies.next()?;
    tallies.for_each(|t| total.merge(&t));
    Some((total.into_mask(), painted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::{Winding, rasterize_mask};
    use nova_core::path::{FillRule, LineJoin, Path};
    use std::f64::consts::TAU;

    struct Random(u64);

    impl Random {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    const WINDOW: IRect = IRect::new(-3, 2, 61, 50);

    fn exact(path: &Path, window: IRect) -> CoverageMask {
        let rule = Winding::Fill(FillRule::NonZero);
        let origin = [Point::new(0.0, 0.0)];
        rasterize_mask(path, &origin, rule, window, &Budget::default()).unwrap()
    }

    fn at(mask: &CoverageMask, x: i32, y: i32) -> f32 {
        let r = mask.rect;
        if x < r.x0 || x >= r.x1 || y < r.y0 || y >= r.y1 {
            return 0.0;
        }
        mask.alpha[(y - r.y0) as usize * r.width() + (x - r.x0) as usize]
    }

    #[track_caller]
    fn assert_same(a: &CoverageMask, b: &CoverageMask, window: IRect, tolerance: f32) {
        for y in window.y0..window.y1 {
            for x in window.x0..window.x1 {
                let (a, b) = (at(a, x, y), at(b, x, y));
                assert!((a - b).abs() <= tolerance, "pixel ({x}, {y}): {a} and {b}");
            }
        }
    }

    /// Polygon whose vertices go around a point in order.
    fn star(random: &mut Random, center: (f64, f64), size: f64, n: usize) -> Path {
        let mut path = Path::new();
        for i in 0..n {
            let angle = (i as f64 + 0.8 * random.unit()) / n as f64 * TAU;
            let radius = size * (0.3 + 0.7 * random.unit());
            let (x, y) = (
                center.0 + radius * angle.cos(),
                center.1 + radius * angle.sin(),
            );
            match i {
                0 => path.move_to(x, y),
                _ => path.line_to(x, y),
            }
        }
        path.close();
        path
    }

    #[test]
    fn sums_are_the_same_as_the_exact_coverage() {
        let mut random = Random(0x1234_5678_9ABC_DEF1);
        for scene in 0..200 {
            let size = [0.7, 5.0, 40.0, 300.0][scene % 4];
            let center = (random.unit() * 70.0 - 5.0, random.unit() * 50.0);
            let path = star(&mut random, center, size, 3 + scene % 7);
            let mut tally = Tally::new(WINDOW);
            let mut sink = EdgeSink::new(&mut tally, Vec::new(), WINDOW, &Budget::default());
            sink.path(&path.verbs, Matrix::IDENTITY).unwrap();
            assert_same(&tally.into_mask(), &exact(&path, WINDOW), WINDOW, 1e-5);
        }
    }

    #[test]
    fn specks_are_the_same_as_the_exact_coverage() {
        let mut random = Random(0xFEDC_BA98_7654_3211);
        let mut specks = Specks::default();
        let mut found = 0;
        for scene in 0..2000 {
            let center = (random.unit() * 60.0, 3.0 + random.unit() * 45.0);
            let size = random.unit() * 1.2;
            let path = star(&mut random, center, size, 3 + scene % 6);
            let Some((rect, alpha)) = specks.fill(&path.verbs, Matrix::IDENTITY, WINDOW) else {
                continue;
            };
            found += 1;
            let mask = CoverageMask {
                rect,
                alpha: alpha[..rect.area()].to_vec(),
            };
            assert_same(&mask, &exact(&path, WINDOW), WINDOW, 1e-5);
        }
        assert!(found > 1000, "only {found}");
    }

    #[test]
    fn specks_leave_other_shapes_to_the_scan_converter() {
        let mut specks = Specks::default();
        let mut fill = |points: &[(f64, f64)]| {
            let mut path = Path::new();
            path.move_to(points[0].0, points[0].1);
            points[1..].iter().for_each(|p| path.line_to(p.0, p.1));
            path.close();
            specks.fill(&path.verbs, Matrix::IDENTITY, WINDOW)
        };
        let square = [(5.25, 5.25), (5.75, 5.25), (5.75, 5.75), (5.25, 5.75)];
        assert_eq!(
            fill(&square),
            Some((IRect::new(5, 5, 6, 6), [0.25, 0.0, 0.0, 0.0]))
        );
        let bow_tie = [square[0], square[2], square[1], square[3]];
        assert_eq!(fill(&bow_tie), None);
        let twice: Vec<_> = square.iter().chain(&square).copied().collect();
        assert_eq!(fill(&twice), None);
        assert_eq!(fill(&[(5.1, 5.1), (9.5, 5.1), (9.5, 5.9)]), None);
        // It sticks out of the window.
        assert_eq!(fill(&[(-3.5, 5.1), (-2.5, 5.1), (-2.5, 5.9)]), None);
        assert_eq!(fill(&[(5.1, 5.1), (f64::NAN, 5.1), (5.5, 5.9)]), None);
        assert_eq!(fill(&[(5.1, 5.1), (5.5, 5.5)]), None);
    }

    #[test]
    fn boxes_are_proved_apart_only_if_they_are() {
        let proof = |boxes: &[(f64, f64)]| {
            let mut strips = Strips::default();
            for (x, y) in boxes {
                strips.add(Rect::new(*x, *y, x + 1.0, y + 1.0));
            }
            strips.are_apart()
        };
        // Row after row, one of them backwards.
        let row = |y: f64| (0..5).map(move |i| (f64::from(i) * 1.5, y));
        let mut grid: Vec<_> = row(0.0).chain(row(2.0)).chain(row(4.0)).collect();
        grid[5..10].reverse();
        assert!(proof(&grid));
        assert!(proof(&[]) && proof(&grid[..1]));
        for i in 0..grid.len() {
            let mut grid = grid.clone();
            grid.push((grid[i].0 + 0.5, grid[i].1 - 0.5));
            assert!(!proof(&grid), "over box {i}");
        }
        // Boxes that share a side could share a point.
        assert!(!proof(&[(0.0, 0.0), (1.0, 0.5)]));
        let mut strips = Strips::default();
        strips.give_up();
        assert!(strips.is_hopeless() && !strips.are_apart());
    }

    /// Small quadrilaterals in a grid, enough to be worth it.
    fn tiles(count: usize, step: f64) -> Path {
        let mut path = Path::new();
        let side = (count as f64).sqrt().ceil() as usize;
        for i in 0..count {
            let (x, y) = ((i % side) as f64 * step, (i / side) as f64 * step + 3.0);
            path.move_to(x, y);
            path.line_to(x + 0.6 * step, y + 0.1 * step);
            path.line_to(x + 0.5 * step, y + 0.7 * step);
            path.line_to(x + 0.1 * step, y + 0.6 * step);
            path.close();
        }
        path
    }

    fn exact_stroke(path: &Path, style: &StrokeStyle, budget: &Budget) -> CoverageMask {
        let mut outline = Path::new();
        let (seen, scratch) = (WINDOW.to_rect(), &mut Scratch::default());
        let m = Matrix::IDENTITY;
        stroke(
            &path.verbs,
            style,
            m,
            seen,
            budget,
            scratch,
            &mut outline,
            None,
        )
        .unwrap();
        let origin = [Point::new(0.0, 0.0)];
        rasterize_mask(&outline, &origin, Winding::Union, WINDOW, budget).unwrap()
    }

    #[test]
    fn crowded_strokes_that_do_not_overlap_are_summed() {
        let budget = Budget::default();
        let path = tiles(4000, 0.8);
        let style = StrokeStyle {
            line_width: 0.05,
            ..StrokeStyle::default()
        };
        let m = Matrix::IDENTITY;
        let (mask, painted) =
            stroke_apart(Segments::Verbs(&path.verbs), &style, m, WINDOW, &budget).unwrap();
        assert_eq!(painted, 1.0);
        assert_same(&mask, &exact_stroke(&path, &style, &budget), WINDOW, 1e-4);

        // The same path in none of these cases.
        let with = |change: &dyn Fn(&mut StrokeStyle)| {
            let mut style = style.clone();
            change(&mut style);
            stroke_apart(Segments::Verbs(&path.verbs), &style, m, WINDOW, &budget)
        };
        assert!(with(&|_| ()).is_some());
        assert!(with(&|s| s.line_width = 0.5).is_none(), "they overlap");
        assert!(with(&|s| s.dash_array = vec![0.1, 0.1]).is_none());
        assert!(with(&|s| s.line_join = LineJoin::Round).is_some());
        let few = &path.verbs[..5000];
        assert!(stroke_apart(Segments::Verbs(few), &style, m, WINDOW, &budget).is_none());
        let huge = IRect::new(0, 0, 5000, 5000);
        assert!(stroke_apart(Segments::Verbs(&path.verbs), &style, m, huge, &budget).is_none());
        let little = Budget {
            max_memory_bytes: 1000,
            ..budget
        };
        assert!(stroke_apart(Segments::Verbs(&path.verbs), &style, m, WINDOW, &little).is_none());
        // A single one drawn twice.
        let mut twice = path.clone();
        twice.verbs.extend_from_slice(&path.verbs[8000..8005]);
        assert!(stroke_apart(Segments::Verbs(&twice.verbs), &style, m, WINDOW, &budget).is_none());
    }
}
