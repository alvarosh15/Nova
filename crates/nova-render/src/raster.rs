//! Device-space surfaces: pixels, colours and coverage.

use crate::curve::flatten_path;
use crate::pool::{bands, par_jobs, take};
use crate::scan::Scanner;
use crate::shape::{Shape, signed_area};
use nova_core::path::Path;
use nova_core::pool::{default_threads, par_chunks_mut};
use nova_core::{Budget, NovaError, NovaResult, Point, Rect};

pub use crate::shape::Winding;

/// Largest distance in pixels between a curve and its flattened form.
pub(crate) const FLATNESS: f64 = 1.0 / 64.0;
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
    /// Largest absolute coordinate retained when covering a shape.
    pub(crate) const MAX_COORD: i32 = 1_000_000_000;

    pub const EMPTY: Self = Self::new(0, 0, 0, 0);

    pub const fn new(x0: i32, y0: i32, x1: i32, y1: i32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    /// Smallest pixel rectangle covering `r`. Coordinates saturate, NaN becomes 0.
    pub fn covering(r: Rect) -> Self {
        // Saturating well inside `i32` keeps widths and offsets representable.
        let limit = f64::from(Self::MAX_COORD);
        let cast = |v: f64| v.clamp(-limit, limit) as i32;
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

/// Number of floats of a surface, refused if it exceeds `max_bytes`.
fn check_size(rect: IRect, per_pixel: usize, max_bytes: usize) -> NovaResult<usize> {
    rect.area()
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
        })
}

/// Zeroed buffer of `rect.area() * per_pixel` floats, refused if it exceeds `max_bytes`.
fn alloc_floats(rect: IRect, per_pixel: usize, max_bytes: usize) -> NovaResult<Vec<f32>> {
    Ok(vec![0.0; check_size(rect, per_pixel, max_bytes)?])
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

    /// Canvas without pixels, which [`Canvas::create`] adds. Fails if they would not fit.
    pub(crate) fn unpainted(rect: IRect, max_bytes: usize) -> NovaResult<Self> {
        check_size(rect, 4, max_bytes)?;
        Ok(Self {
            rect,
            data: Vec::new(),
        })
    }

    /// Creates the pixels, transparent, if they do not exist.
    pub(crate) fn create(&mut self) {
        if self.data.is_empty() {
            self.data = vec![0.0; self.rect.area() * 4];
        }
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
    pub(crate) fn print(&self, rgb: &mut [u8]) {
        let (w, h) = (self.rect.width(), self.rect.height());
        let src = &self.data;
        par_chunks_mut(
            rgb,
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
    let shape = Shape::new(path, offsets, winding, bounds, budget)?;
    let rect = shape.rect;
    if rect.is_empty() {
        return Ok(CoverageMask::empty());
    }
    let mut mask = CoverageMask {
        rect,
        alpha: alloc_floats(rect, 1, budget.max_memory_bytes)?,
    };
    let work = rect
        .area()
        .saturating_add(shape.edges.len().saturating_mul(32));
    let mut rest = &mut mask.alpha[..];
    let jobs = bands(rect).map(|area| (area, take(&mut rest, area.area())));
    par_jobs(
        jobs.collect(),
        threads_for(work),
        Scanner::default,
        |scanner, (area, out)| {
            shape.scan(scanner, area, |y, runs| {
                let row = &mut out[(y - area.y0) as usize * area.width()..];
                for r in runs {
                    row[(r.x0 - area.x0) as usize..(r.x1 - area.x0) as usize].fill(r.cover);
                }
            });
        },
    );
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::Matrix;
    use nova_core::path::{FillRule, LineCap, StrokeStyle, expand_stroke};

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
