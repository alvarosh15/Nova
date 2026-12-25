//! Device-space surfaces and the exact-area scanline rasterizer.
//!
//! Every pixel row is cut into horizontal slabs at the path vertices and edge crossings that fall
//! inside it. Between two cuts the edges are straight, keep their left-to-right order, and bound
//! trapezoids whose area inside each pixel has a closed form. The result is the exact area of the
//! filled region (non-zero or even-odd, self-intersections and overlaps included) in each pixel.
//!
//! Rows crossed by so many edges that exact cutting would not be affordable use a fixed number of
//! slabs instead, chosen only from the number of edges, so the output stays deterministic.

use nova_core::path::{FillRule, Path, flatten_path};
use nova_core::pool::{default_threads, par_chunks_mut};
use nova_core::{Budget, NovaError, NovaResult, Pixmap, Point, Rect};

/// Largest distance in pixels between a curve and its flattened form.
pub(crate) const FLATNESS: f64 = 0.03;
const BAND_ROWS: usize = 16;
/// Pixels (or edge equivalents) below which spawning threads costs more than it saves.
pub(crate) const PARALLEL_THRESHOLD: usize = 150_000;

/// Half-open rectangle of device pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IRect {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl IRect {
    pub const EMPTY: Self = Self::new(0, 0, 0, 0);

    pub const fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    /// Smallest pixel rectangle covering `r`. Coordinates saturate, NaN becomes 0.
    pub fn covering(r: Rect) -> Self {
        // Saturating well inside `i32` keeps widths and offsets representable.
        let cast = |v: f64| v.clamp(-1.0e9, 1.0e9) as i32;
        Self::new(
            cast(r.x0.floor()),
            cast(r.y0.floor()),
            cast(r.x1.ceil()),
            cast(r.y1.ceil()),
        )
    }

    pub const fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }

    pub const fn width(self) -> usize {
        if self.x1 > self.x0 {
            (self.x1 - self.x0) as usize
        } else {
            0
        }
    }

    pub const fn height(self) -> usize {
        if self.y1 > self.y0 {
            (self.y1 - self.y0) as usize
        } else {
            0
        }
    }

    pub const fn area(self) -> usize {
        self.width().saturating_mul(self.height())
    }

    pub fn to_rect(self) -> Rect {
        Rect {
            x0: f64::from(self.x0),
            y0: f64::from(self.y0),
            x1: f64::from(self.x1),
            y1: f64::from(self.y1),
        }
    }

    pub fn intersect(self, o: Self) -> Self {
        let r = Self::new(
            self.x0.max(o.x0),
            self.y0.max(o.y0),
            self.x1.min(o.x1),
            self.y1.min(o.y1),
        );
        if r.is_empty() { Self::EMPTY } else { r }
    }

    pub fn union(self, o: Self) -> Self {
        if self.is_empty() {
            return o;
        }
        if o.is_empty() {
            return self;
        }
        Self::new(
            self.x0.min(o.x0),
            self.y0.min(o.y0),
            self.x1.max(o.x1),
            self.y1.max(o.y1),
        )
    }

    pub fn contains(self, o: Self) -> bool {
        o.is_empty() || (self.x0 <= o.x0 && self.y0 <= o.y0 && self.x1 >= o.x1 && self.y1 >= o.y1)
    }
}

pub(crate) fn threads_for(work: usize) -> usize {
    if work >= PARALLEL_THRESHOLD {
        default_threads()
    } else {
        1
    }
}

/// Zeroed buffer of `rect.area() * per_pixel` floats, refused if it exceeds `max_bytes`.
fn alloc_floats(rect: IRect, per_pixel: usize, max_bytes: usize) -> NovaResult<Vec<f32>> {
    let floats = rect
        .area()
        .checked_mul(per_pixel)
        .filter(|n| {
            n.checked_mul(size_of::<f32>())
                .is_some_and(|b| b <= max_bytes)
        })
        .ok_or_else(|| {
            NovaError::LimitExceeded(format!(
                "surface of {}x{} pixels exceeds the memory budget",
                rect.width(),
                rect.height()
            ))
        })?;
    Ok(vec![0.0; floats])
}

/// Straight-alpha RGBA surface covering `rect` of device space, row-major and top-down.
#[derive(Debug, Clone)]
pub struct Canvas {
    pub rect: IRect,
    /// `[r, g, b, a]` per pixel, each in `[0, 1]`.
    pub data: Vec<f32>,
}

impl Canvas {
    pub fn transparent(rect: IRect, max_bytes: usize) -> NovaResult<Self> {
        Ok(Self {
            rect,
            data: alloc_floats(rect, 4, max_bytes)?,
        })
    }

    pub fn byte_size(&self) -> usize {
        self.data.len() * size_of::<f32>()
    }

    fn offset(&self, x: i32, y: i32) -> usize {
        ((y - self.rect.y0) as usize * self.rect.width() + (x - self.rect.x0) as usize) * 4
    }

    /// Pixels `x0..x1` of row `y`, all of which must be inside `rect`.
    pub fn row(&self, y: i32, x0: i32, x1: i32) -> &[f32] {
        let start = self.offset(x0, y);
        &self.data[start..start + (x1 - x0) as usize * 4]
    }

    /// Pixel value, transparent outside the canvas.
    pub fn pixel(&self, x: i32, y: i32) -> [f32; 4] {
        if self.rect.contains(IRect::new(x, y, x + 1, y + 1)) {
            let o = self.offset(x, y);
            [
                self.data[o],
                self.data[o + 1],
                self.data[o + 2],
                self.data[o + 3],
            ]
        } else {
            [0.0; 4]
        }
    }

    /// Composites the canvas over opaque white paper (ISO 32000-1 §11.4.7) and quantizes it.
    pub fn to_pixmap(&self, max_bytes: usize) -> NovaResult<Pixmap> {
        let (w, h) = (self.rect.width(), self.rect.height());
        let mut pm = Pixmap::new_white(w as u32, h as u32, max_bytes)?;
        let src = &self.data;
        par_chunks_mut(
            &mut pm.rgb,
            w.max(1) * 3 * BAND_ROWS,
            threads_for(w * h),
            |band, out| {
                let start = band * w * BAND_ROWS * 4;
                for (dst, px) in out.chunks_exact_mut(3).zip(src[start..].chunks_exact(4)) {
                    let a = px[3].clamp(0.0, 1.0);
                    for (d, c) in dst.iter_mut().zip(px) {
                        let v = c.clamp(0.0, 1.0) * a + (1.0 - a);
                        *d = (v * 255.0 + 0.5) as u8;
                    }
                }
            },
        );
        Ok(pm)
    }
}

/// Fractional coverage of the pixels of `rect`; everything outside is uncovered.
#[derive(Debug, Clone)]
pub struct CoverageMask {
    pub rect: IRect,
    pub alpha: Vec<f32>,
}

impl CoverageMask {
    pub const fn empty() -> Self {
        Self {
            rect: IRect::EMPTY,
            alpha: Vec::new(),
        }
    }

    pub fn filled(rect: IRect, value: f32, max_bytes: usize) -> NovaResult<Self> {
        let mut alpha = alloc_floats(rect, 1, max_bytes)?;
        alpha.fill(value);
        Ok(Self { rect, alpha })
    }

    /// Pixels `x0..x1` of row `y`, all of which must be inside `rect`.
    pub fn row(&self, y: i32, x0: i32, x1: i32) -> &[f32] {
        let start = (y - self.rect.y0) as usize * self.rect.width() + (x0 - self.rect.x0) as usize;
        &self.alpha[start..start + (x1 - x0) as usize]
    }

    /// Coverage of one pixel, zero outside `rect`.
    pub fn get(&self, x: i32, y: i32) -> f32 {
        if self.rect.contains(IRect::new(x, y, x + 1, y + 1)) {
            self.row(y, x, x + 1)[0]
        } else {
            0.0
        }
    }

    /// Product of both masks, defined on the intersection of their rectangles.
    pub fn intersect(&self, other: &Self, max_bytes: usize) -> NovaResult<Self> {
        let rect = self.rect.intersect(other.rect);
        let mut alpha = alloc_floats(rect, 1, max_bytes)?;
        if !rect.is_empty() {
            for (y, out) in (rect.y0..rect.y1).zip(alpha.chunks_exact_mut(rect.width())) {
                let a = self.row(y, rect.x0, rect.x1);
                let b = other.row(y, rect.x0, rect.x1);
                for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
                    *o = a * b;
                }
            }
        }
        Ok(Self { rect, alpha })
    }

    pub fn is_fully_covered(&self) -> bool {
        self.alpha.iter().all(|a| *a >= 1.0)
    }
}

/// How the subpaths of a path define its interior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Winding {
    Fill(FillRule),
    /// Union of independent simple polygons whatever their orientation. Stroke outlines are sets
    /// of overlapping quads, joins and caps, so opposite orientations must not cancel out.
    Union,
}

/// Non-horizontal segment with `y0 < y1`.
#[derive(Clone, Copy)]
struct Edge {
    y0: f64,
    y1: f64,
    /// Abscissa at `y0`.
    x0: f64,
    slope: f64,
    dir: i32,
}

impl Edge {
    fn x_at(&self, y: f64) -> f64 {
        self.x0 + (y - self.y0) * self.slope
    }
}

fn signed_area(points: &[Point]) -> f64 {
    let Some(&o) = points.first() else {
        return 0.0;
    };
    points
        .windows(2)
        .map(|p| (p[0].x - o.x) * (p[1].y - o.y) - (p[1].x - o.x) * (p[0].y - o.y))
        .sum()
}

/// The same polygons, all with the same orientation, so that a nonzero fill gives their union.
/// Meant for outlines made of straight segments, such as those of strokes.
pub(crate) fn orient_polygons(path: &Path, budget: &Budget) -> NovaResult<Path> {
    let mut out = Path::new();
    for polygon in flatten_path(path, FLATNESS, budget)? {
        let forward = signed_area(&polygon.points) >= 0.0;
        let count = polygon.points.len();
        for i in 0..count {
            let p = polygon.points[if forward { i } else { count - 1 - i }];
            if i == 0 {
                out.move_to(p.x, p.y);
            } else {
                out.line_to(p.x, p.y);
            }
        }
        out.close();
    }
    Ok(out)
}

/// Exact coverage of a device-space `path`, repeated at each of `offsets`, inside `bounds`.
///
/// The copies are filled together as one path, so abutting copies leave no seam between them.
pub fn rasterize_mask(
    path: &Path,
    offsets: &[Point],
    winding: Winding,
    bounds: IRect,
    budget: &Budget,
) -> NovaResult<CoverageMask> {
    if bounds.is_empty() || path.is_empty() || offsets.is_empty() {
        return Ok(CoverageMask::empty());
    }
    let polylines = flatten_path(path, FLATNESS, budget)?;

    // Extent of the copies, to allocate only what can be touched.
    let mut ext: Option<Rect> = None;
    for p in polylines.iter().flat_map(|s| &s.points) {
        let e = ext.get_or_insert(Rect::new(p.x, p.y, p.x, p.y));
        *e = Rect {
            x0: e.x0.min(p.x),
            y0: e.y0.min(p.y),
            x1: e.x1.max(p.x),
            y1: e.y1.max(p.y),
        };
    }
    let Some(ext) = ext else {
        return Ok(CoverageMask::empty());
    };
    let shifted = |o: &Point| Rect {
        x0: ext.x0 + o.x,
        y0: ext.y0 + o.y,
        x1: ext.x1 + o.x,
        y1: ext.y1 + o.y,
    };
    let visible = |o: &Point| IRect::covering(shifted(o)).intersect(bounds);
    let rect = offsets.iter().map(visible).fold(IRect::EMPTY, IRect::union);
    if rect.is_empty() {
        return Ok(CoverageMask::empty());
    }
    let mut mask = CoverageMask {
        rect,
        alpha: alloc_floats(rect, 1, budget.max_memory_bytes)?,
    };

    // Coordinates relative to `rect`.
    let (w, h) = (rect.width() as f64, rect.height() as f64);
    let (ox, oy) = (f64::from(rect.x0), f64::from(rect.y0));
    let max_edges = budget.max_memory_bytes / (4 * size_of::<Edge>());
    let mut edges: Vec<Edge> = Vec::new();
    for o in offsets.iter().filter(|o| !visible(o).is_empty()) {
        let (dx, dy) = (o.x - ox, o.y - oy);
        for line in &polylines {
            let pts = &line.points;
            let flip = winding == Winding::Union && signed_area(pts) < 0.0;
            for i in 0..pts.len() {
                // Filling closes every open subpath (§8.5.3.3.1).
                let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
                let (mut p, mut q, mut dir) = (a, b, if flip { -1 } else { 1 });
                if p.y > q.y {
                    (p, q, dir) = (q, p, -dir);
                }
                let (y0, y1) = (p.y + dy, q.y + dy);
                let slope = (q.x - p.x) / (q.y - p.y);
                // Nothing to the right of the mask can affect it.
                if y0 >= y1 || y1 <= 0.0 || y0 >= h || !slope.is_finite() || p.x.min(q.x) + dx >= w
                {
                    continue;
                }
                let top = y0.max(0.0);
                let x0 = p.x + dx + (top - y0) * slope;
                if !x0.is_finite() {
                    continue;
                }
                edges.push(Edge {
                    y0: top,
                    y1: y1.min(h),
                    x0,
                    slope,
                    dir,
                });
            }
        }
        if edges.len() > max_edges {
            return Err(NovaError::LimitExceeded("path has too many edges".into()));
        }
    }
    if edges.is_empty() {
        return Ok(mask);
    }

    edges.sort_unstable_by(|a, b| a.y0.total_cmp(&b.y0).then(a.x0.total_cmp(&b.x0)));
    let bands = rect.height().div_ceil(BAND_ROWS);
    let mut by_band: Vec<Vec<u32>> = vec![Vec::new(); bands];
    for (i, e) in edges.iter().enumerate() {
        let first = e.y0 as usize / BAND_ROWS;
        let last = ((e.y1.ceil() as usize).max(1) - 1) / BAND_ROWS;
        for band in &mut by_band[first.min(bands - 1)..=last.min(bands - 1)] {
            band.push(i as u32);
        }
    }
    let rule = match winding {
        Winding::Fill(rule) => rule,
        Winding::Union => FillRule::NonZero,
    };
    let width = rect.width();
    let work = rect.area().saturating_add(edges.len().saturating_mul(32));
    par_chunks_mut(
        &mut mask.alpha,
        BAND_ROWS * width,
        threads_for(work),
        |band, out| {
            if by_band[band].is_empty() {
                return;
            }
            let mut scan = Scan::new(width, rule);
            scan.band(band * BAND_ROWS, &edges, &by_band[band], out);
        },
    );
    Ok(mask)
}

/// Working memory for one band of rows.
struct Scan {
    width: usize,
    rule: FillRule,
    /// Differences between the coverage of consecutive pixels.
    acc: Vec<f64>,
    active: Vec<Edge>,
    cuts: Vec<f64>,
    /// `(x at the top, x at the bottom, direction)` of the edges crossing the current slab.
    items: Vec<(f64, f64, i32)>,
    pending: Vec<(f64, f64)>,
}

impl Scan {
    fn new(width: usize, rule: FillRule) -> Self {
        Self {
            width,
            rule,
            acc: vec![0.0; width + 2],
            active: Vec::new(),
            cuts: Vec::new(),
            items: Vec::new(),
            pending: Vec::new(),
        }
    }

    /// `ids` indexes `edges` in ascending `y0`.
    fn band(&mut self, first_row: usize, edges: &[Edge], ids: &[u32], out: &mut [f32]) {
        let mut next = 0;
        let mut repeatable = false;
        for r in 0..out.len() / self.width {
            let (top, bottom) = ((first_row + r) as f64, (first_row + r + 1) as f64);
            let before = self.active.len();
            self.active.retain(|e| e.y1 > top);
            let mut changed = self.active.len() != before;
            while let Some(e) = ids.get(next).map(|&i| &edges[i as usize]) {
                if e.y0 >= bottom {
                    break;
                }
                next += 1;
                if e.y1 > top {
                    self.active.push(*e);
                    changed = true;
                }
            }
            if self.active.is_empty() {
                repeatable = false;
                continue; // rows start out zeroed
            }
            let (done, rest) = out.split_at_mut(r * self.width);
            let row = &mut rest[..self.width];
            if repeatable && !changed && self.active.iter().all(|e| e.y1 >= bottom) {
                row.copy_from_slice(&done[done.len() - self.width..]);
                continue;
            }
            self.row(top, bottom, row);
            repeatable = self
                .active
                .iter()
                .all(|e| e.slope == 0.0 && e.y0 <= top && e.y1 >= bottom);
        }
    }

    fn row(&mut self, top: f64, bottom: f64, out: &mut [f32]) {
        self.cuts.clear();
        for y in self.active.iter().flat_map(|e| [e.y0, e.y1]) {
            if y > top && y < bottom {
                self.cuts.push(y);
            }
        }
        self.cuts.sort_unstable_by(f64::total_cmp);
        self.cuts.dedup();
        // Slabs that this many edges can afford.
        let max_slabs = (8192 / self.active.len()).clamp(4, 256);
        if self.cuts.len() < max_slabs {
            let mut splits = max_slabs - self.cuts.len();
            let mut from = top;
            for i in 0..=self.cuts.len() {
                let to = self.cuts.get(i).copied().unwrap_or(bottom);
                self.exact_slab(from, to, &mut splits);
                from = to;
            }
        } else {
            for i in 0..max_slabs {
                let from = top + i as f64 / max_slabs as f64;
                let to = top + (i + 1) as f64 / max_slabs as f64;
                self.collect(from, to);
                self.accumulate(to - from);
            }
        }
        let mut sum = 0.0;
        for (o, d) in out.iter_mut().zip(&mut self.acc) {
            sum += std::mem::take(d);
            *o = match sum {
                // Rounding residues of the running sum.
                s if s < 1e-9 => 0.0,
                s if s > 1.0 - 1e-9 => 1.0,
                s => s as f32,
            };
        }
        self.acc[self.width..].fill(0.0);
    }

    /// Fills `items` with the edges present in the middle of the slab, from left to right.
    fn collect(&mut self, from: f64, to: f64) {
        let mid = 0.5 * (from + to);
        self.items.clear();
        self.items.extend(
            self.active
                .iter()
                .filter(|e| e.y0 <= mid && e.y1 > mid)
                .map(|e| (e.x_at(from.max(e.y0)), e.x_at(to.min(e.y1)), e.dir)),
        );
        self.items
            .sort_unstable_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
    }

    /// Slab without vertices inside. It is cut further where edges cross, up to `splits` times.
    fn exact_slab(&mut self, from: f64, to: f64, splits: &mut usize) {
        self.pending.clear();
        self.pending.push((from, to));
        while let Some((from, to)) = self.pending.pop() {
            self.collect(from, to);
            let crossing = self.items.windows(2).find_map(|p| {
                let (d0, d1) = (p[1].0 - p[0].0, p[1].1 - p[0].1);
                // Order lost at the top or the bottom by a visible amount.
                (d0 < -1e-7 || d1 < -1e-7).then(|| from + (to - from) * (d0 / (d0 - d1)))
            });
            match crossing {
                Some(y) if *splits > 0 && y > from + 1e-9 && y < to - 1e-9 => {
                    *splits -= 1;
                    self.pending.push((from, y));
                    self.pending.push((y, to));
                }
                _ => self.accumulate(to - from),
            }
        }
    }

    fn accumulate(&mut self, height: f64) {
        let inside = |w: i32| match self.rule {
            FillRule::NonZero => w != 0,
            FillRule::EvenOdd => w & 1 != 0,
        };
        let mut winding = 0;
        for &(x_top, x_bottom, dir) in &self.items {
            let was = inside(winding);
            winding += dir;
            match (was, inside(winding)) {
                (false, true) => add_half_plane(&mut self.acc, self.width, x_top, x_bottom, height),
                (true, false) => {
                    add_half_plane(&mut self.acc, self.width, x_top, x_bottom, -height);
                }
                _ => {}
            }
        }
    }
}

/// Adds the area lying to the right of a segment that spans `height` of the row while its abscissa
/// goes from `xa` to `xb`.
fn add_half_plane(acc: &mut [f64], width: usize, xa: f64, xb: f64, height: f64) {
    let w = width as f64;
    let (mut lo, mut hi) = if xa <= xb { (xa, xb) } else { (xb, xa) };
    if lo >= w {
        return;
    }
    if hi <= 0.0 {
        acc[0] += height;
        return;
    }
    let mut height = height;
    if lo < 0.0 || hi > w {
        // Part of the segment is beyond a side: left of the row it covers everything, right of it
        // nothing.
        let per_x = height / (hi - lo);
        if lo < 0.0 {
            acc[0] += -lo * per_x;
            lo = 0.0;
        }
        hi = hi.min(w);
        height = (hi - lo) * per_x;
    }
    let first = (lo as usize).min(width - 1);
    let run = hi - lo;
    if hi <= (first + 1) as f64 {
        // Inside a single pixel: the mean abscissa decides.
        let covered = height * ((first + 1) as f64 - 0.5 * (lo + hi));
        acc[first] += covered;
        acc[first + 1] += height - covered;
        return;
    }
    // Area to the right of the segment and to the left of the abscissa `t`.
    let primitive = |t: f64| {
        if t >= hi {
            height * (t - hi + 0.5 * run)
        } else {
            height * (t - lo) * (t - lo) / (2.0 * run)
        }
    };
    let (mut at, mut covered) = (0.0, 0.0);
    let mut x = first;
    while (x as f64) < hi {
        let next_at = primitive((x + 1) as f64);
        let next = next_at - at;
        acc[x] += next - covered;
        (at, covered) = (next_at, next);
        x += 1;
    }
    acc[x] += height - covered;
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::Matrix;
    use nova_core::path::{LineCap, StrokeStyle, expand_stroke};

    const HERE: [Point; 1] = [Point::new(0.0, 0.0)];

    fn mask(path: &Path, winding: Winding, size: i32) -> CoverageMask {
        rasterize_mask(
            path,
            &HERE,
            winding,
            IRect::new(0, 0, size, size),
            &Budget::default(),
        )
        .unwrap()
    }

    fn fill(path: &Path, size: i32) -> CoverageMask {
        mask(path, Winding::Fill(FillRule::NonZero), size)
    }

    fn total(m: &CoverageMask) -> f64 {
        m.alpha.iter().map(|a| f64::from(*a)).sum()
    }

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }

    #[test]
    fn rectangle_coverage_is_exact_on_fractional_edges() {
        let mut p = Path::new();
        p.push_rect(1.25, 2.125, 3.5, 4.0); // x 1.25..4.75, y 2.125..6.125
        let m = fill(&p, 10);
        close(m.get(3, 4), 1.0);
        close(m.get(1, 4), 0.75);
        close(m.get(4, 4), 0.75);
        close(m.get(3, 2), 0.875);
        close(m.get(3, 6), 0.125);
        close(m.get(1, 2), 0.75 * 0.875);
        close(m.get(0, 4), 0.0);
        assert!((total(&m) - 14.0).abs() < 1e-5);
        assert_eq!(m.rect, IRect::new(1, 2, 5, 7));
    }

    #[test]
    fn slanted_edges_and_crossings_are_exact() {
        // Triangle: half of a 4x3 box.
        let mut p = Path::new();
        p.move_to(0.0, 0.0);
        p.line_to(4.0, 0.0);
        p.line_to(0.0, 3.0);
        assert!((total(&fill(&p, 8)) - 6.0).abs() < 1e-5);

        // Bow tie inside one pixel: two triangles of area 1/4 each.
        let mut p = Path::new();
        p.move_to(0.0, 0.0);
        p.line_to(1.0, 0.0);
        p.line_to(0.0, 1.0);
        p.line_to(1.0, 1.0);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            close(mask(&p, Winding::Fill(rule), 2).get(0, 0), 0.5);
        }
    }

    #[test]
    fn overlaps_and_holes_follow_the_fill_rule() {
        let mut p = Path::new();
        p.push_rect(0.0, 0.0, 40.0, 40.0);
        p.push_rect(10.0, 10.0, 20.0, 20.0);
        let m = mask(&p, Winding::Fill(FillRule::EvenOdd), 40);
        close(m.get(5, 5), 1.0);
        close(m.get(20, 20), 0.0);
        close(fill(&p, 40).get(20, 20), 1.0);

        // Painting the same half pixel six times still covers half of it.
        let mut p = Path::new();
        for _ in 0..6 {
            p.push_rect(10.0, 0.0, 0.5, 20.0);
        }
        close(fill(&p, 20).get(10, 10), 0.5);
    }

    #[test]
    fn copies_abut_without_seams() {
        let mut p = Path::new();
        p.push_rect(0.0, 0.0, 3.3, 3.3);
        let offsets: Vec<Point> = (0..9)
            .map(|i| Point::new(3.3 * f64::from(i % 3), 3.3 * f64::from(i / 3)))
            .collect();
        let m = rasterize_mask(
            &p,
            &offsets,
            Winding::Fill(FillRule::NonZero),
            IRect::new(0, 0, 10, 10),
            &Budget::default(),
        )
        .unwrap();
        for y in 0..9 {
            for x in 0..9 {
                close(m.get(x, y), 1.0);
            }
        }
        close(m.get(9, 0), 0.9);
    }

    #[test]
    fn stroke_pieces_never_cancel_out() {
        // The round cap of the second line lies on the body of the first one, and `expand_stroke`
        // orients caps and bodies differently.
        let mut p = Path::new();
        p.move_to(5.0, 30.0);
        p.line_to(55.0, 30.0);
        p.move_to(30.0, 30.0);
        p.line_to(30.0, 55.0);
        let style = StrokeStyle {
            line_width: 10.0,
            line_cap: LineCap::Round,
            ..StrokeStyle::default()
        };
        let outline = expand_stroke(&p, &style, Matrix::IDENTITY, &Budget::default()).unwrap();
        let m = mask(&outline, Winding::Union, 60);
        for x in 26..34 {
            for y in 25..35 {
                close(m.get(x, y), 1.0);
            }
        }
    }

    #[test]
    fn dense_rows_stay_accurate() {
        // 3000 half-pixel columns on 100 pixels: too many edges for exact slabs, but the average
        // coverage of overlapping copies is still right.
        let mut p = Path::new();
        for i in 0..3000 {
            let x = f64::from(i % 100);
            p.move_to(x, 0.1);
            p.line_to(x + 0.5, 0.1);
            p.line_to(x + 0.5, 9.9);
            p.line_to(x, 9.9);
            p.close();
        }
        let m = fill(&p, 100);
        close(m.get(50, 5), 0.5);
    }

    #[test]
    fn extreme_coordinates_are_harmless() {
        let mut p = Path::new();
        p.move_to(-1e300, -1e300);
        p.line_to(1e300, -1e300);
        p.line_to(1e300, 1e300);
        p.line_to(-1e300, 1e300);
        let _ = fill(&p, 16);
        let mut p = Path::new();
        p.push_rect(-1e9, -1e9, 2e9, 2e9);
        assert!(fill(&p, 16).is_fully_covered());
        let mut p = Path::new();
        p.move_to(f64::NAN, 1.0);
        p.line_to(f64::INFINITY, 3.0);
        assert!(fill(&p, 16).alpha.iter().all(|a| *a == 0.0));
    }

    #[test]
    fn surfaces_respect_the_memory_budget() {
        assert!(matches!(
            Canvas::transparent(IRect::new(0, 0, 1 << 20, 1 << 20), 1 << 30),
            Err(NovaError::LimitExceeded(_))
        ));
    }
}
