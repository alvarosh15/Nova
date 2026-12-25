//! Patterns (ISO 32000-1 §8.7).
//!
//! The content of a tiling pattern runs once for all the visible tiles: each path is repeated at
//! every tile and filled as a single one, so abutting tiles leave no seams between them.

use crate::interpreter::{Ctx, Renderer};
use crate::raster::{Canvas, CoverageMask, FLATNESS, IRect, Winding, rasterize_mask, threads_for};
use crate::resources::{ExtGState, ResourceLoader, Resources};
use crate::shading::{Shading, render_shading};
use crate::state::{Clip, Color, GraphicsState, PatternPaint};
use crate::transparency::{AlphaMeaning, GroupKind, Layer, Source};
use nova_core::path::{FillRule, Path, flatten_path};
use nova_core::pool::par_chunks_mut;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_parse::{ObjRef, PdfObj, PdfStream};
use std::borrow::Cow;
use std::cell::OnceCell;
use std::rc::Rc;

/// Above this number of tiles, a single one is rendered at high resolution and then sampled.
const MAX_EXACT_TILES: f64 = 20_000.0;
/// Limits of the raster of that single tile, in samples per side.
const TILE_SAMPLES: (f64, f64) = (64.0, 1024.0);
/// Points sampled in each pixel, per side.
const SAMPLE_GRID: usize = 8;

fn bad(message: &str) -> NovaError {
    NovaError::Render(format!("pattern: {message}"))
}

/// Copies of the current content that are painted at once.
#[derive(Clone)]
pub(crate) struct Tiles {
    /// Displacement of each copy in device space.
    pub(crate) offsets: Rc<[Point]>,
    /// Area that the copy without displacement may paint: a parallelogram in device space.
    pub(crate) cell: Option<[Point; 4]>,
}

impl Tiles {
    pub(crate) fn single() -> Self {
        Self {
            offsets: Rc::new([Point::new(0.0, 0.0)]),
            cell: None,
        }
    }

    /// Whether the content is painted once, where it is and whole.
    pub(crate) fn is_single(&self) -> bool {
        self.cell.is_none() && *self.offsets == [Point::new(0.0, 0.0)]
    }

    /// Whether `points` lie inside the cell.
    pub(crate) fn holds(&self, points: &[Point]) -> bool {
        let Some(cell) = &self.cell else {
            return true;
        };
        half_planes(cell).iter().all(|(a, b)| {
            let length = (b.x - a.x).hypot(b.y - a.y);
            // Tolerance of a ten-thousandth of a pixel.
            points.iter().all(|p| side(*a, *b, *p) >= -1e-4 * length)
        })
    }

    /// Part of a device-space path that is inside the cell. Winding numbers do not change there.
    pub(crate) fn cut<'p>(&self, path: &'p Path, budget: &Budget) -> NovaResult<Cow<'p, Path>> {
        let (Some(cell), Some(bounds)) = (&self.cell, path.bounds()) else {
            return Ok(Cow::Borrowed(path));
        };
        if self.holds(&corners(bounds)) {
            return Ok(Cow::Borrowed(path));
        }
        let planes = half_planes(cell);
        let mut out = Path::new();
        for line in flatten_path(path, FLATNESS, budget)? {
            let mut polygon = line.points;
            for (a, b) in planes {
                polygon = cut_by_half_plane(&polygon, a, b);
            }
            for (i, p) in polygon.iter().enumerate() {
                if i == 0 {
                    out.move_to(p.x, p.y);
                } else {
                    out.line_to(p.x, p.y);
                }
            }
            if !polygon.is_empty() {
                out.close();
            }
        }
        Ok(Cow::Owned(out))
    }

    /// Coverage of the copy of the cell displaced by `offset`.
    pub(crate) fn cell_mask(
        &self,
        offset: Point,
        bounds: IRect,
        budget: &Budget,
    ) -> NovaResult<Option<CoverageMask>> {
        let Some(cell) = &self.cell else {
            return Ok(None);
        };
        let rule = Winding::Fill(FillRule::NonZero);
        rasterize_mask(&polygon(cell), &[offset], rule, bounds, budget).map(Some)
    }
}

pub(crate) fn corners(r: Rect) -> [Point; 4] {
    [
        Point::new(r.x0, r.y0),
        Point::new(r.x1, r.y0),
        Point::new(r.x1, r.y1),
        Point::new(r.x0, r.y1),
    ]
}

pub(crate) fn polygon(points: &[Point; 4]) -> Path {
    let mut path = Path::new();
    path.move_to(points[0].x, points[0].y);
    for p in &points[1..] {
        path.line_to(p.x, p.y);
    }
    path.close();
    path
}

/// Bounding box of some points.
pub(crate) fn extent(points: &[Point]) -> Rect {
    let mut r = Rect {
        x0: f64::INFINITY,
        y0: f64::INFINITY,
        x1: f64::NEG_INFINITY,
        y1: f64::NEG_INFINITY,
    };
    for p in points {
        r.x0 = r.x0.min(p.x);
        r.y0 = r.y0.min(p.y);
        r.x1 = r.x1.max(p.x);
        r.y1 = r.y1.max(p.y);
    }
    r
}

/// Positive when `p` is to the left of the line from `a` to `b`.
fn side(a: Point, b: Point, p: Point) -> f64 {
    (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
}

/// Sides of a parallelogram, with its interior to the left of each one.
fn half_planes(cell: &[Point; 4]) -> [(Point, Point); 4] {
    let [a, b, c, d] = *cell;
    if side(a, b, c) >= 0.0 {
        [(a, b), (b, c), (c, d), (d, a)]
    } else {
        [(b, a), (c, b), (d, c), (a, d)]
    }
}

/// Cuts a closed polygon (Sutherland and Hodgman). What is outside becomes edges along the line.
fn cut_by_half_plane(points: &[Point], a: Point, b: Point) -> Vec<Point> {
    let mut out = Vec::with_capacity(points.len() + 4);
    let Some(&last) = points.last() else {
        return out;
    };
    let (mut p, mut p_side) = (last, side(a, b, last));
    for &q in points {
        let q_side = side(a, b, q);
        if (p_side < 0.0) != (q_side < 0.0) {
            let t = p_side / (p_side - q_side);
            out.push(Point::new(p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t));
        }
        if q_side >= 0.0 {
            out.push(q);
        }
        (p, p_side) = (q, q_side);
    }
    out
}

pub(crate) enum Pattern {
    Tiling(TilingPattern),
    Shading(Box<ShadingPattern>),
}

/// Pattern of type 1 (Table 75).
pub(crate) struct TilingPattern {
    key: Option<ObjRef>,
    /// `/PaintType 2`: the content has no colours and takes the one given to `scn`.
    pub(crate) uncoloured: bool,
    bbox: Rect,
    step: (f64, f64),
    matrix: Matrix,
    /// Without its own resources, the cell uses those of the content that selects the pattern.
    resources: Option<Rc<Resources>>,
    stream: PdfStream,
    content: OnceCell<Vec<u8>>,
}

/// Pattern of type 2 (Table 76).
pub(crate) struct ShadingPattern {
    shading: Shading,
    matrix: Matrix,
    ext_gstate: Option<ExtGState>,
}

impl Pattern {
    pub(crate) fn load(
        loader: &ResourceLoader<'_>,
        obj: &PdfObj,
        resources: &Resources,
    ) -> NovaResult<Self> {
        let object = loader.doc.resolve(obj)?;
        let dict = object.as_dict().ok_or_else(|| bad("not a dictionary"))?;
        let matrix = loader.matrix(dict, "Matrix");
        match (loader.integer(dict, "PatternType"), &object) {
            (Some(2), _) => {
                let shading = dict.get("Shading").ok_or_else(|| bad("missing /Shading"))?;
                let ext_gstate = loader.doc.dict_get(dict, "ExtGState")?;
                Ok(Self::Shading(Box::new(ShadingPattern {
                    shading: loader.shading(shading, Some(resources))?,
                    matrix,
                    ext_gstate: ext_gstate
                        .as_dict()
                        .map(|d| loader.ext_gstate(d, Some(resources)))
                        .transpose()?,
                })))
            }
            (Some(1), PdfObj::Stream(stream)) => {
                let bbox = loader
                    .rect(dict, "BBox")
                    .ok_or_else(|| bad("missing /BBox"))?;
                // A step of zero is invalid. The size of the cell gives tiles side by side.
                let step = |key: &str, size: f64| {
                    let step = loader.number(dict, key).map(f64::abs);
                    step.filter(|s| *s > 0.0 && s.is_finite()).unwrap_or(size)
                };
                let own = loader.doc.dict_get(dict, "Resources")?;
                Ok(Self::Tiling(TilingPattern {
                    key: obj.as_ref(),
                    uncoloured: loader.integer(dict, "PaintType") == Some(2),
                    bbox,
                    step: (step("XStep", bbox.width()), step("YStep", bbox.height())),
                    matrix,
                    resources: own.as_dict().map(|r| Rc::new(Resources::new(r.clone()))),
                    stream: stream.clone(),
                    content: OnceCell::new(),
                }))
            }
            _ => Err(bad("invalid /PatternType")),
        }
    }

    /// Pattern space to the initial space of the content that uses it.
    pub(crate) fn matrix(&self) -> Matrix {
        match self {
            Self::Tiling(p) => p.matrix,
            Self::Shading(p) => p.matrix,
        }
    }

    pub(crate) fn is_uncoloured(&self) -> bool {
        matches!(self, Self::Tiling(p) if p.uncoloured)
    }
}

/// A tiling pattern ready to be painted.
struct Tiling<'a> {
    pattern: &'a TilingPattern,
    resources: &'a Rc<Resources>,
    /// Pattern space to device space.
    matrix: Matrix,
    /// Colour of uncoloured patterns.
    color: &'a Color,
}

/// Indices of the first and last tiles that may be visible along one axis.
fn tile_range(visible: (f64, f64), cell: (f64, f64), step: f64) -> (f64, f64) {
    // A tolerance keeps tiles that only touch the area out.
    let slack = 1e-9 * step;
    (
        ((visible.0 - cell.1 + slack) / step).ceil(),
        ((visible.1 - cell.0 - slack) / step).floor(),
    )
}

impl Renderer<'_> {
    /// Paints a pattern through `mask`. `offset` is the displacement of the tile being painted
    /// when the pattern is used inside the cell of another one.
    pub(crate) fn paint_pattern(
        &mut self,
        ctx: &Ctx,
        paint: &PatternPaint,
        color: &Color,
        offset: Point,
        mask: &CoverageMask,
        alpha: f64,
    ) -> NovaResult<()> {
        let gs = &*ctx.gs;
        let area = mask
            .rect
            .intersect(gs.clip.bounds)
            .intersect(self.layer.rect());
        if area.is_empty() {
            return Ok(());
        }
        let shift = Matrix::new(1.0, 0.0, 0.0, 1.0, offset.x, offset.y);
        let matrix = paint.matrix.concat(shift);
        match &*paint.pattern {
            Pattern::Shading(p) => {
                let (budget, work) = (&self.budget, &self.work);
                let clip = gs.clip.mask(budget, work)?;
                let through: Vec<_> = clip.as_deref().into_iter().chain([mask]).collect();
                let canvas =
                    render_shading(&p.shading, matrix, area, &through, true, budget, work)?;
                let source = Source::Raster(&canvas, AlphaMeaning::Shape);
                let Some(params) = &p.ext_gstate else {
                    return self.composite(gs, source, Some(mask), alpha);
                };
                let mut state = gs.clone();
                self.set_transparency(&mut state, params, &ctx.tiles);
                let alpha = params.fill_alpha.unwrap_or(alpha);
                self.composite(&state, source, Some(mask), alpha)
            }
            Pattern::Tiling(pattern) => {
                let tiling = Tiling {
                    pattern,
                    resources: pattern.resources.as_ref().unwrap_or(&ctx.resources),
                    matrix,
                    color,
                };
                let (canvas, shape) = self.render_tiles(&tiling, area, true)?;
                let meaning = shape
                    .as_ref()
                    .map_or(AlphaMeaning::Shape, AlphaMeaning::Both);
                self.composite(gs, Source::Raster(&canvas, meaning), Some(mask), alpha)
            }
        }
    }

    /// Tiles that cover `area`, as a transparency group (§11.6.7).
    fn render_tiles(
        &mut self,
        t: &Tiling<'_>,
        area: IRect,
        may_sample: bool,
    ) -> NovaResult<(Canvas, Option<CoverageMask>)> {
        let max = self.budget.max_memory_bytes;
        let bbox = t.pattern.bbox;
        let (dx, dy) = t.pattern.step;
        let inverse = t
            .matrix
            .invert()
            .filter(|_| bbox.width() > 0.0 && bbox.height() > 0.0);
        let Some(inverse) = inverse else {
            return Ok((Canvas::transparent(area, max)?, None)); // no area to paint
        };
        let seen = extent(&corners(area.to_rect()).map(|p| inverse.transform_point(p)));
        let (i0, i1) = tile_range((seen.x0, seen.x1), (bbox.x0, bbox.x1), dx);
        let (j0, j1) = tile_range((seen.y0, seen.y1), (bbox.y0, bbox.y1), dy);
        let count = (i1 - i0 + 1.0).max(0.0) * (j1 - j0 + 1.0).max(0.0);
        if !count.is_finite() {
            return Err(NovaError::LimitExceeded(
                "pattern with too many tiles".into(),
            ));
        }
        if count > MAX_EXACT_TILES {
            if !may_sample {
                return Err(NovaError::LimitExceeded(
                    "pattern with too many tiles".into(),
                ));
            }
            return Ok((self.sample_tiles(t, inverse, area)?, None));
        }

        // Tiles that overlap are painted in separate passes.
        let passes = |size: f64, step: f64| (size / step - 1e-9).ceil().max(1.0) as i64;
        let (px, py) = (passes(bbox.width(), dx), passes(bbox.height(), dy));
        let cell = corners(bbox).map(|p| t.matrix.transform_point(p));
        let around = extent(&cell);
        let mut groups: Vec<((i64, i64), Vec<Point>)> = Vec::new();
        for j in 0..(j1 - j0 + 1.0).max(0.0) as i64 {
            for i in 0..(i1 - i0 + 1.0).max(0.0) as i64 {
                let (x, y) = ((i0 + i as f64) * dx, (j0 + j as f64) * dy);
                let offset = Point::new(
                    x * t.matrix.a + y * t.matrix.c,
                    x * t.matrix.b + y * t.matrix.d,
                );
                let tile = Rect {
                    x0: around.x0 + offset.x,
                    y0: around.y0 + offset.y,
                    x1: around.x1 + offset.x,
                    y1: around.y1 + offset.y,
                };
                if IRect::covering(tile).intersect(area).is_empty() {
                    continue;
                }
                let pass = (j % py, i % px);
                match groups.binary_search_by(|(p, _)| p.cmp(&pass)) {
                    Ok(at) => groups[at].1.push(offset),
                    Err(at) => groups.insert(at, (pass, vec![offset])),
                }
            }
        }

        let kind = GroupKind {
            // Content that cannot see its backdrop does not need a copy of it.
            isolated: t.resources.is_plain(),
            knockout: false,
        };
        let layer = self.nested_layer(area, kind)?;
        self.in_layer(layer, |r| {
            for (_, offsets) in groups {
                let tiles = Tiles {
                    offsets: offsets.into(),
                    cell: Some(cell),
                };
                r.run_cell(t, area, tiles)?;
            }
            Ok(())
        })
    }

    fn run_cell(&mut self, t: &Tiling<'_>, area: IRect, tiles: Tiles) -> NovaResult<()> {
        let pattern = t.pattern;
        let content = match pattern.content.get() {
            Some(content) => content,
            None => {
                let decoded = self.loader.decode(&pattern.stream)?;
                pattern.content.get_or_init(|| decoded)
            }
        };
        let mut gs = GraphicsState::new(t.matrix, Clip::rect(area));
        if pattern.uncoloured {
            let color = Color {
                pattern: None,
                marks: true,
                ..t.color.clone()
            };
            gs.fill = color.clone();
            gs.stroke = color;
        }
        let mut ctx = Ctx::new(gs, Rc::clone(t.resources), tiles);
        ctx.color_locked = pattern.uncoloured;
        self.run_nested(pattern.key, &mut ctx, content)
    }

    /// Runs `f` on a new isolated surface that has its own device space.
    fn on_own_device<T>(
        &mut self,
        rect: IRect,
        f: impl FnOnce(&mut Self) -> NovaResult<T>,
    ) -> NovaResult<T> {
        let layer = Layer::isolated(rect, &self.budget)?;
        let device = std::mem::replace(&mut self.device, rect);
        let mut result = None;
        let done = self.in_layer(layer, |r| {
            result = Some(f(r)?);
            Ok(())
        });
        self.device = device;
        done?;
        result.ok_or_else(|| bad("tile not rendered"))
    }

    /// Fills `area` with very small tiles: renders one period of the pattern with several samples
    /// per device pixel and averages the samples that fall in each pixel.
    fn sample_tiles(&mut self, t: &Tiling<'_>, inverse: Matrix, area: IRect) -> NovaResult<Canvas> {
        let bbox = t.pattern.bbox;
        let (dx, dy) = t.pattern.step;
        // Size of a period in device pixels.
        let across = dx * t.matrix.a.hypot(t.matrix.b);
        let along = dy * t.matrix.c.hypot(t.matrix.d);
        let samples = |size: f64| (size * 16.0).ceil().clamp(TILE_SAMPLES.0, TILE_SAMPLES.1);
        let (w, h) = (samples(across), samples(along));
        let to_period = Matrix::new(
            w / dx,
            0.0,
            0.0,
            h / dy,
            -bbox.x0 * w / dx,
            -bbox.y0 * h / dy,
        );
        let period = IRect::new(0, 0, w as i32, h as i32);
        let single = Tiling {
            matrix: to_period,
            ..*t
        };
        let (mut period, _) =
            self.on_own_device(period, |r| r.render_tiles(&single, period, false))?;
        for px in period.data.chunks_exact_mut(4) {
            let a = px[3];
            px[..3].iter_mut().for_each(|c| *c *= a);
        }

        let mut canvas = Canvas::transparent(area, self.budget.max_memory_bytes)?;
        let finish = |sum: [f32; 4], count: f32, px: &mut [f32]| {
            if sum[3] > 0.0 {
                for (p, s) in px.iter_mut().zip(&sum[..3]) {
                    *p = (s / sum[3]).min(1.0);
                }
                px[3] = (sum[3] / count).min(1.0);
            }
        };
        if across < 0.5 && along < 0.5 {
            // Several periods fit in a pixel: every pixel is the average of the whole pattern.
            let mut sum = [0.0f64; 4];
            for px in period.data.chunks_exact(4) {
                for (s, c) in sum.iter_mut().zip(px) {
                    *s += f64::from(*c);
                }
            }
            let mut average = [0.0; 4];
            finish(sum.map(|s| s as f32), (w * h) as f32, &mut average);
            for px in canvas.data.chunks_exact_mut(4) {
                px.copy_from_slice(&average);
            }
            return Ok(canvas);
        }

        let points = SAMPLE_GRID * SAMPLE_GRID;
        self.work.charge((area.area() * points) as u64)?;
        let to_period = inverse.concat(to_period);
        let threads = threads_for(area.area().saturating_mul(points));
        let (columns, rows) = (w as usize, h as usize);
        par_chunks_mut(&mut canvas.data, area.width() * 4, threads, |row, out| {
            let y = f64::from(area.y0) + row as f64;
            for (column, px) in out.chunks_exact_mut(4).enumerate() {
                let x = f64::from(area.x0) + column as f64;
                let mut sum = [0.0f32; 4];
                for i in 0..points {
                    let at = |k: usize| (k as f64 + 0.5) / SAMPLE_GRID as f64;
                    let p = Point::new(x + at(i % SAMPLE_GRID), y + at(i / SAMPLE_GRID));
                    let p = to_period.transform_point(p);
                    let u = (p.x.rem_euclid(w) as usize).min(columns - 1);
                    let v = (p.y.rem_euclid(h) as usize).min(rows - 1);
                    let o = (v * columns + u) * 4;
                    for (s, c) in sum.iter_mut().zip(&period.data[o..o + 4]) {
                        *s += c;
                    }
                }
                finish(sum, points as f32, px);
            }
        });
        Ok(canvas)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiles(cell: Rect) -> Tiles {
        Tiles {
            cell: Some(corners(cell)),
            ..Tiles::single()
        }
    }

    fn area_of(path: &Path) -> f32 {
        let bounds = IRect::new(-50, -50, 50, 50);
        let rule = Winding::Fill(FillRule::EvenOdd);
        let origin = [Point::new(0.0, 0.0)];
        let mask = rasterize_mask(path, &origin, rule, bounds, &Budget::default()).unwrap();
        mask.alpha.iter().sum()
    }

    #[test]
    fn paths_are_cut_to_the_cell_and_keep_their_holes() {
        let t = tiles(Rect::new(0.0, 0.0, 10.0, 10.0));
        let budget = Budget::default();
        let mut ring = Path::new();
        ring.push_rect(-5.0, -5.0, 20.0, 10.0);
        ring.push_rect(-3.0, 1.0, 16.0, 2.0);
        // Inside the cell: 10 x 5 minus 10 x 2.
        assert!((area_of(&t.cut(&ring, &budget).unwrap()) - 30.0).abs() < 1e-3);

        let mut inner = Path::new();
        inner.push_rect(1.0, 1.0, 9.0, 9.0);
        assert!(matches!(t.cut(&inner, &budget).unwrap(), Cow::Borrowed(_)));
        let mut outside = Path::new();
        outside.push_rect(20.0, 0.0, 5.0, 5.0);
        assert_eq!(area_of(&t.cut(&outside, &budget).unwrap()), 0.0);
    }

    #[test]
    fn mirrored_cells_keep_their_interior() {
        let mut cell = corners(Rect::new(0.0, 0.0, 10.0, 10.0));
        cell.reverse();
        let t = Tiles {
            cell: Some(cell),
            ..Tiles::single()
        };
        let mut wide = Path::new();
        wide.push_rect(-5.0, 2.0, 20.0, 3.0);
        assert!((area_of(&t.cut(&wide, &Budget::default()).unwrap()) - 30.0).abs() < 1e-3);
    }

    #[test]
    fn only_visible_tiles_are_counted() {
        // Cells of 10 with a step of 20: 0..10, 20..30, 40..50.
        assert_eq!(tile_range((10.0, 40.0), (0.0, 10.0), 20.0), (1.0, 1.0));
        assert_eq!(tile_range((-5.0, 41.0), (0.0, 10.0), 20.0), (0.0, 2.0));
    }
}
