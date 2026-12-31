//! Patterns (ISO 32000-1 §8.7).
//!
//! The content of a tiling pattern runs once for all the visible tiles: each path is repeated at
//! every tile and filled as a single one, so abutting tiles leave no seams between them.
//!
//! That takes too long with too many tiles, and also when cells are painted with other patterns,
//! whose tiles multiply at every level. One period of the pattern is drawn then on a [`Texture`],
//! where the patterns inside may use the same method, and the page takes the average of what falls
//! in each pixel. Cells that blend with what is below them cannot be drawn apart: all their tiles
//! are painted, however many they are, within the limits of the page.

use crate::batch::{Batch, Paint};
use crate::curve::flatten_path;
use crate::interpreter::{Ctx, Renderer};
use crate::raster::{Canvas, CoverageMask, FLATNESS, IRect, Winding, rasterize_mask};
use crate::resources::{ExtGState, ResourceLoader, Resources};
use crate::shading::Shading;
use crate::state::{Clip, Color, GraphicsState, PatternPaint};
use crate::texture::{Placement, Resolution, Texture, draw, is_flat, size_on_device, to_unit};
use crate::transparency::{GroupKind, Layer};
use nova_core::path::{FillRule, Path};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_parse::{ObjRef, PdfObj, PdfStream};
use std::borrow::Cow;
use std::cell::OnceCell;
use std::rc::Rc;

/// Above this number of tiles, a single one is drawn at high resolution and then copied.
const MAX_EXACT_TILES: f64 = 20_000.0;
/// So are smaller cells than this, in pixels, when there are other patterns inside.
const SMALL_CELL: f64 = 32.0;
/// Rotated or skewed cells with nested patterns avoid internal antialiasing seams when copied.
const SMALL_TURNED_CELL: f64 = 128.0;
/// Above this number of passes, tiles that overlap are cut in pieces to need fewer.
const MAX_WHOLE_PASSES: usize = 256;
/// Work units for each tile when there are too many, and memory for each one and for each pass.
const TILE_COST: u64 = 256;
const TILE_BYTES: usize = 64;
const PASS_BYTES: usize = 256;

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
    pub(crate) resources: Option<Rc<Resources>>,
    stream: PdfStream,
    content: OnceCell<Vec<u8>>,
}

/// Pattern of type 2 (Table 76).
pub(crate) struct ShadingPattern {
    pub(crate) shading: Shading,
    matrix: Matrix,
    pub(crate) ext_gstate: Option<ExtGState>,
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

/// How to paint an area with a tiling pattern.
enum Tiled {
    Nothing,
    /// The tiles that may be seen, from first to last. The ones that overlap are in separate passes.
    Exact(Vec<Pass>),
    /// With copies of a texture.
    Copied(Copies),
}

/// Tiles painted at once, which do not overlap.
struct Pass {
    /// Displacements of the tiles in device space.
    offsets: Vec<Point>,
    /// Part of the cell that is painted, in pattern space.
    cell: Rect,
}

/// Copies of a cell that has been drawn apart.
#[derive(Clone, Copy)]
struct Copies {
    /// Device space to a space where every period takes a unit square.
    from_device: Matrix,
    resolution: Resolution,
    /// Whether the average colour is enough.
    flat: bool,
}

/// Cell of a pattern drawn apart.
#[derive(Clone)]
pub(crate) struct CellTexture {
    texture: Rc<Texture>,
    has_hairlines: bool,
}

/// Area that is painted with a pattern.
pub(crate) struct Covered {
    pub(crate) mask: CoverageMask,
    /// The path in device space that has that coverage, if it is known and simple. Areas painted
    /// one after another that share an edge leave no seam then, whatever they are painted with: see
    /// [`crate::mosaic`].
    pub(crate) outline: Option<(Path, FillRule)>,
}

impl From<CoverageMask> for Covered {
    fn from(mask: CoverageMask) -> Self {
        Self {
            mask,
            outline: None,
        }
    }
}

impl Covered {
    /// Adds to `batch` an item with this area.
    pub(crate) fn add_to(self, batch: &mut Batch, clip: &Clip, window: IRect, paint: Paint) {
        match self.outline {
            Some((path, rule)) => {
                let window = window.intersect(self.mask.rect);
                let verbs = Cow::Owned(path.verbs);
                batch.fill(verbs, Matrix::IDENTITY, rule, clip, window, paint);
            }
            None => batch.mask(self.mask, clip, window, paint),
        }
    }
}

/// What the texture of a pattern depends on.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct CellKey {
    pattern: ObjRef,
    size: (usize, usize),
    /// Texels per pixel of the page, bit by bit.
    detail: u64,
    /// Colour of uncoloured patterns, bit by bit.
    color: Option<[u32; 3]>,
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

impl Tiling<'_> {
    /// Size of a period in device pixels.
    fn period(&self) -> (f64, f64) {
        size_on_device(self.matrix, self.pattern.step)
    }

    /// Device space to a space where every period takes a unit square, the one at the origin from
    /// the corner of its cell. `None` if cells have no area.
    fn to_periods(&self) -> Option<Matrix> {
        let ((dx, dy), bbox) = (self.pattern.step, self.pattern.bbox);
        let period = Rect::new(bbox.x0, bbox.y0, bbox.x0 + dx, bbox.y0 + dy);
        to_unit(self.matrix, period).filter(|_| bbox.width() > 0.0 && bbox.height() > 0.0)
    }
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
        covered: Covered,
        alpha: f64,
    ) -> NovaResult<()> {
        let gs = &*ctx.gs;
        let mask = &covered.mask;
        let area = mask
            .rect
            .intersect(gs.clip.bounds)
            .intersect(self.layer.rect());
        // The bounds of a path may be in sight when the path itself is not.
        if area.is_empty() || mask.alpha.iter().all(|a| *a <= 0.0) {
            return Ok(());
        }
        let shift = Matrix::new(1.0, 0.0, 0.0, 1.0, offset.x, offset.y);
        let matrix = paint.matrix.concat(shift);
        let pattern = match &*paint.pattern {
            Pattern::Tiling(pattern) => pattern,
            Pattern::Shading(p) => {
                let (state, alpha) = self.shading_state(gs, p, alpha, &ctx.tiles);
                return self.paint_shading(
                    &state,
                    &p.shading,
                    matrix,
                    area,
                    true,
                    Some(covered.mask),
                    alpha,
                );
            }
        };
        let tiling = Tiling {
            pattern,
            resources: pattern.resources.as_ref().unwrap_or(&ctx.resources),
            matrix,
            color,
        };
        // The cells make up a transparency group (§11.6.7).
        match self.tiled(&tiling, area, true)? {
            Tiled::Nothing => Ok(()),
            Tiled::Exact(passes) => {
                // A non-isolated group composited as is gives the same result as its elements.
                let direct = alpha >= 1.0
                    && gs.is_opaque(false)
                    && gs.clip.node.is_none()
                    && !self.layer.needs_shape()
                    && (area.y0..area.y1)
                        .all(|y| mask.row(y, area.x0, area.x1).iter().all(|a| *a >= 1.0));
                if direct {
                    return self.run_cells(&tiling, area, passes);
                }
                let kind = GroupKind {
                    // Content that cannot see its backdrop does not need a copy of it.
                    isolated: !self.loader.may_blend(tiling.resources),
                    knockout: false,
                };
                let layer = self.nested_layer(area, kind)?;
                self.paint_group(gs, layer, Some(covered), alpha, |r| {
                    r.run_cells(&tiling, area, passes)
                })
            }
            Tiled::Copied(copies) if copies.flat => {
                let texture = self.cell_texture(&tiling, copies.resolution)?;
                self.paint_average(ctx, &texture, covered, alpha)
            }
            Tiled::Copied(copies) => {
                let texture = self.cell_texture(&tiling, copies.resolution)?;
                let place = Placement {
                    from_device: copies.from_device,
                    repeats: true,
                    resolution: copies.resolution,
                };
                let (max, work) = (self.budget.max_memory_bytes, &self.work);
                let canvas = draw(&texture, &place, area, Some(mask), max, work)?;
                self.paint_canvas(gs, canvas, Some(covered), alpha)
            }
        }
    }

    /// Decides how to cover `area`. Cells can only be copied if `may_copy`.
    fn tiled(&self, t: &Tiling<'_>, area: IRect, may_copy: bool) -> NovaResult<Tiled> {
        let bbox = t.pattern.bbox;
        let (dx, dy) = t.pattern.step;
        let Some(to_periods) = t.to_periods() else {
            return Ok(Tiled::Nothing); // no area to paint
        };
        let seen = extent(&corners(area.to_rect()).map(|p| to_periods.transform_point(p)));
        let (i0, i1) = tile_range((seen.x0, seen.x1), (0.0, bbox.width() / dx), 1.0);
        let (j0, j1) = tile_range((seen.y0, seen.y1), (0.0, bbox.height() / dy), 1.0);
        let count = (i1 - i0 + 1.0).max(0.0) * (j1 - j0 + 1.0).max(0.0);
        if count <= 0.0 {
            return Ok(Tiled::Nothing);
        }
        let (many, size) = (count.is_nan() || count > MAX_EXACT_TILES, t.period());
        // Content that blends with what is below looks different in each place.
        let may_copy = may_copy && !self.loader.may_blend(t.resources);
        if may_copy && (many || self.copies_pay(t, size)) {
            let flat = if self.detail.is_infinite() {
                is_flat(size, 1.0)
            } else {
                is_flat(size, self.detail)
            };
            return Ok(Tiled::Copied(Copies {
                from_device: to_periods,
                resolution: Resolution::for_tiling(size, self.detail, self.budget.max_memory_bytes),
                flat,
            }));
        }
        let too_many = || NovaError::LimitExceeded("pattern with too many tiles".into());
        if count.is_nan() {
            return Err(too_many());
        }
        if many {
            self.work.charge((count as u64).saturating_mul(TILE_COST))?;
        }

        let (ni, nj) = ((i1 - i0 + 1.0) as usize, (j1 - j0 + 1.0) as usize);
        let offset = |i: usize, j: usize| {
            let (x, y) = ((i0 + i as f64) * dx, (j0 + j as f64) * dy);
            Point::new(
                x * t.matrix.a + y * t.matrix.c,
                x * t.matrix.b + y * t.matrix.d,
            )
        };
        let mut passes = Vec::new();
        let mut add = |cell: Rect, tiles: &mut dyn Iterator<Item = (usize, usize)>| {
            let around = extent(&corners(cell).map(|p| t.matrix.transform_point(p)));
            let mut offsets: Vec<Point> = tiles.map(|(i, j)| offset(i, j)).collect();
            offsets.retain(|offset| {
                let tile = Rect {
                    x0: around.x0 + offset.x,
                    y0: around.y0 + offset.y,
                    x1: around.x1 + offset.x,
                    y1: around.y1 + offset.y,
                };
                !IRect::covering(tile).intersect(area).is_empty()
            });
            if !offsets.is_empty() {
                passes.push(Pass { offsets, cell });
            }
        };
        // How many tiles overlap along each axis.
        let overlap = |size: f64, step: f64| (size / step - 1e-9).ceil().max(1.0);
        let (most_x, most_y) = (overlap(bbox.width(), dx), overlap(bbox.height(), dy));
        let (px, py) = (
            most_x.min(ni as f64) as usize,
            most_y.min(nj as f64) as usize,
        );
        // The order of the tiles is up to each viewer (§8.7.3.1). The usual one is by rows, from
        // the first tile to the last, so the last ones are on top. The tiles of a pass do not
        // overlap, and all those before them that they overlap are in earlier passes.
        let (along, across) = (usize::from(px > 1), if py > 1 { px } else { 0 });
        let whole = (ni - 1) * along + (nj - 1) * across + 1;
        let bytes = ni.saturating_mul(nj).saturating_mul(TILE_BYTES);
        if bytes.saturating_add(whole.saturating_mul(PASS_BYTES)) > self.budget.max_memory_bytes {
            return Err(too_many());
        }
        if whole <= MAX_WHOLE_PASSES || most_x * most_y > 4.0 {
            let mut order: Vec<Vec<(usize, usize)>> = vec![Vec::new(); whole];
            for j in 0..nj {
                for i in 0..ni {
                    order[i * along + j * across].push((i, j));
                }
            }
            for tiles in order {
                add(bbox, &mut tiles.into_iter());
            }
        } else {
            // The same order at each point, with one pass for each tile that covers it. Shapes that
            // go from one piece to another are divided, so this may leave faint seams.
            let (px, py) = (most_x as usize, most_y as usize);
            for (a, b) in (0..py)
                .rev()
                .flat_map(|b| (0..px).rev().map(move |a| (a, b)))
            {
                let piece = |start: f64, end: f64, step: f64, i: usize| {
                    let from = start + step * i as f64;
                    (from.min(end), (from + step).min(end))
                };
                let (x0, x1) = piece(bbox.x0, bbox.x1, dx, a);
                let (y0, y1) = piece(bbox.y0, bbox.y1, dy, b);
                let mut tiles = (0..nj).flat_map(|j| (0..ni).map(move |i| (i, j)));
                add(Rect { x0, y0, x1, y1 }, &mut tiles);
            }
        }
        Ok(match passes.is_empty() {
            true => Tiled::Nothing,
            false => Tiled::Exact(passes),
        })
    }

    /// Whether cells of `size`, in pixels of the current device, are to be copied even if there are
    /// few, when that is possible at all. It has to be done only once.
    fn copies_pay(&self, t: &Tiling<'_>, size: (f64, f64)) -> bool {
        let m = t.matrix;
        let aligned = (m.b == 0.0 && m.c == 0.0) || (m.a == 0.0 && m.d == 0.0);
        let limit = if aligned {
            SMALL_CELL
        } else {
            SMALL_TURNED_CELL
        };
        let scale = if self.detail.is_finite() {
            limit * self.detail
        } else {
            limit
        };
        let small = size.0.max(size.1) < scale;
        let once = t.pattern.key.is_some() && t.pattern.resources.is_some();
        small
            && once
            && (self.loader.has_tiles(t.resources)
                || self.detail > 1.0 && is_flat(size, self.detail))
    }

    /// Runs the cell once for each pass, on the current layer.
    fn run_cells(&mut self, t: &Tiling<'_>, area: IRect, passes: Vec<Pass>) -> NovaResult<()> {
        let pattern = t.pattern;
        let content = match pattern.content.get() {
            Some(content) => content,
            None => {
                let decoded = self.loader.decode(&pattern.stream)?;
                pattern.content.get_or_init(|| decoded)
            }
        };
        for Pass { offsets, cell } in passes {
            let tiles = Tiles {
                offsets: offsets.into(),
                cell: Some(corners(cell).map(|p| t.matrix.transform_point(p))),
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
            self.run_nested(pattern.key, &mut ctx, content)?;
        }
        Ok(())
    }

    /// Paints through `mask` with the average colour of a texture.
    pub(crate) fn paint_average(
        &mut self,
        ctx: &Ctx,
        texture: &Texture,
        mut covered: Covered,
        alpha: f64,
    ) -> NovaResult<()> {
        let [r, g, b, a] = texture.average;
        if a < 1.0 {
            covered.outline = None;
            covered.mask.alpha.iter_mut().for_each(|v| *v *= a);
        }
        self.paint_solid(ctx, covered, [r, g, b], alpha)
    }

    /// Texture with one period of a pattern.
    fn cell_texture(&mut self, t: &Tiling<'_>, resolution: Resolution) -> NovaResult<Rc<Texture>> {
        let once = t.pattern.key.filter(|_| t.pattern.resources.is_some());
        let key = once.map(|pattern| CellKey {
            pattern,
            size: (resolution.width, resolution.height),
            detail: resolution.detail.to_bits(),
            color: t.pattern.uncoloured.then(|| t.color.rgb.map(f32::to_bits)),
        });
        if let Some(known) = key.as_ref().and_then(|k| self.cells.get(k)) {
            self.hairlines += u64::from(known.has_hairlines);
            return Ok(known.texture);
        }
        let hairlines = self.hairlines;
        let (dx, dy) = t.pattern.step;
        let (sx, sy) = (resolution.width as f64 / dx, resolution.height as f64 / dy);
        let bbox = t.pattern.bbox;
        let tiling = Tiling {
            matrix: Matrix::new(sx, 0.0, 0.0, sy, -bbox.x0 * sx, -bbox.y0 * sy),
            ..*t
        };
        let period = resolution.surface();
        let refused = self.refused;
        let kind = GroupKind {
            isolated: true,
            knockout: false,
        };
        let canvas = self.on_own_device(period, resolution.detail, kind, |r| {
            match r.tiled(&tiling, period, false)? {
                Tiled::Exact(passes) => r.run_cells(&tiling, period, passes),
                _ => Ok(()),
            }
        })?;
        let texture = Rc::new(Texture::new(canvas));
        // Content that is part of a cycle depends on where the cycle starts.
        if let Some(key) = key.filter(|_| refused == self.refused) {
            // Tiling cells are sampled at full rendered resolution, so no coarser levels are built.
            let weight = texture.finest_byte_size();
            let cell = CellTexture {
                texture: Rc::clone(&texture),
                has_hairlines: hairlines != self.hairlines,
            };
            self.cells.insert(key, cell, weight);
        }
        Ok(texture)
    }

    /// Runs `f` on a new surface that has its own device space, with `detail` pixels for each one of
    /// the page.
    pub(crate) fn on_own_device(
        &mut self,
        rect: IRect,
        detail: f64,
        kind: GroupKind,
        f: impl FnOnce(&mut Self) -> NovaResult<()>,
    ) -> NovaResult<Canvas> {
        let layer = Layer::isolated(rect, &self.budget)?.nested(rect, kind, &self.budget)?;
        let device = std::mem::replace(&mut self.device, rect);
        let detail = std::mem::replace(&mut self.detail, detail);
        let done = self.in_layer(layer, f);
        self.device = device;
        self.detail = detail;
        done.map(|(canvas, _)| canvas)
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

    fn build_pdf(objects: &[String]) -> Vec<u8> {
        let mut out = Vec::from(&b"%PDF-1.7\n"[..]);
        let mut offsets = vec![0usize];
        for (i, body) in objects.iter().enumerate() {
            offsets.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
        }
        let xref = out.len();
        out.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes(),
        );
        for off in &offsets[1..] {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                offsets.len()
            )
            .as_bytes(),
        );
        out
    }

    fn stream_obj(dict: &str, content: &str) -> String {
        format!(
            "<< {dict} /Length {} >>\nstream\n{content}\nendstream",
            content.len()
        )
    }

    #[test]
    fn subpixel_nested_pattern_preserves_spatial_masking() {
        use crate::{CodecStreamDecoder, render_page};
        use nova_parse::PdfDoc;
        use std::sync::Arc;

        // Outer sub-pixel pattern /P (0.2 px cell at 1000 px) paints only its left half [0, 0.5]
        // with inner pattern /Q, whose left half is light green and right half is purple.
        // Per ISO 32000-1 §8.7.3.1, /Q lives in /P's initial pattern space, so only /Q's left half
        // is visible inside /P's [0, 0.5] mask: 50% bg (20,200,154) + 50% left (227,240,194)
        // = (123.5, 220, 174).
        let page_content = "0.078431 0.78431 0.60392 rg 0 0 200 200 re f\n\
                            /Pattern cs /P scn 0 0 200 200 re f";
        let q_content = "0.8902 0.94118 0.76078 rg 0 0 0.5 1 re f\n\
                         0.47843 0.039216 0.73725 rg 0.5 0 0.5 1 re f";
        let two_level = build_pdf(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
             /Resources << /Pattern << /P 5 0 R >> >> /Contents 4 0 R >>"
                .into(),
            stream_obj("", page_content),
            stream_obj(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                 /BBox [0 0 1 1] /XStep 1 /YStep 1 /Matrix [0.04 0 0 0.04 0 0] \
                 /Resources << /Pattern << /Q 6 0 R >> >>",
                "/Pattern cs /Q scn 0 0 0.5 1 re f",
            ),
            stream_obj(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                 /BBox [0 0 1 1] /XStep 1 /YStep 1 /Resources << >>",
                q_content,
            ),
        ]);
        let doc =
            PdfDoc::from_bytes(two_level, Arc::new(CodecStreamDecoder), Budget::default()).unwrap();
        let page = render_page(&doc, 0, 1000).unwrap();
        let mid = (500 * 1000 + 500) * 3;
        let px = &page.pixmap.rgb[mid..mid + 3];
        assert!(
            px[0].abs_diff(124) <= 1 && px[1].abs_diff(220) <= 1 && px[2].abs_diff(174) <= 1,
            "2-level sub-pixel nested pattern got {px:?}, expected ~(124, 220, 174)"
        );

        // 3-level sub-pixel nested pattern (/P -> /Q -> /R), where /Q itself has nested tiles
        // inside /P's flat cell and must retain full spatial resolution rather than collapsing to
        // its 1x1 average.
        let three_level = build_pdf(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
             /Resources << /Pattern << /P 5 0 R >> >> /Contents 4 0 R >>"
                .into(),
            stream_obj("", page_content),
            stream_obj(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                 /BBox [0 0 1 1] /XStep 1 /YStep 1 /Matrix [0.04 0 0 0.04 0 0] \
                 /Resources << /Pattern << /Q 6 0 R >> >>",
                "/Pattern cs /Q scn 0 0 0.5 1 re f",
            ),
            stream_obj(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                 /BBox [0 0 1 1] /XStep 1 /YStep 1 \
                 /Resources << /Pattern << /R 7 0 R >> >>",
                "/Pattern cs /R scn 0 0 1 1 re f",
            ),
            stream_obj(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                 /BBox [0 0 1 1] /XStep 1 /YStep 1 /Resources << >>",
                q_content,
            ),
        ]);
        let doc3 = PdfDoc::from_bytes(three_level, Arc::new(CodecStreamDecoder), Budget::default())
            .unwrap();
        let page3 = render_page(&doc3, 0, 1000).unwrap();
        let px3 = &page3.pixmap.rgb[mid..mid + 3];
        assert!(
            px3[0].abs_diff(124) <= 1 && px3[1].abs_diff(220) <= 1 && px3[2].abs_diff(174) <= 1,
            "3-level sub-pixel nested pattern got {px3:?}, expected ~(124, 220, 174)"
        );

        // Sub-texel inner pattern (/Q at 0.001x inside /P's 64x64 cell => 0.064 texels < FLAT)
        // genuinely averages both halves of /Q: 50% bg (20,200,154) + 50% avg(Q) (174.5,125,191)
        // -> (97, 162, 172).
        let subtexel = build_pdf(&[
            "<< /Type /Catalog /Pages 2 0 R >>".into(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
             /Resources << /Pattern << /P 5 0 R >> >> /Contents 4 0 R >>"
                .into(),
            stream_obj("", page_content),
            stream_obj(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                 /BBox [0 0 1 1] /XStep 1 /YStep 1 /Matrix [0.04 0 0 0.04 0 0] \
                 /Resources << /Pattern << /Q 6 0 R >> >>",
                "/Pattern cs /Q scn 0 0 0.5 1 re f",
            ),
            stream_obj(
                "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 \
                 /BBox [0 0 1 1] /XStep 1 /YStep 1 /Matrix [0.001 0 0 0.001 0 0] \
                 /Resources << >>",
                q_content,
            ),
        ]);
        let doc_sub =
            PdfDoc::from_bytes(subtexel, Arc::new(CodecStreamDecoder), Budget::default()).unwrap();
        let page_sub = render_page(&doc_sub, 0, 1000).unwrap();
        let px_sub = &page_sub.pixmap.rgb[mid..mid + 3];
        assert!(
            px_sub[0].abs_diff(97) <= 1
                && px_sub[1].abs_diff(162) <= 1
                && px_sub[2].abs_diff(172) <= 1,
            "sub-texel inner pattern got {px_sub:?}, expected ~(97, 162, 172)"
        );
    }

    #[test]
    fn areas_with_patterns_that_share_an_edge_leave_no_seam() {
        use crate::{CodecStreamDecoder, render_page};
        use nova_parse::PdfDoc;
        use std::sync::Arc;

        // Two halves of the page with a slanted edge in common, each one with a pattern whose cells
        // are red. The cells are drawn in place, copied from a texture of their own because they
        // have other patterns inside, or so small that only their average is seen.
        let tiling = |step: f64, resources: &str, content: &str| {
            stream_obj(
                &format!(
                    "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 {step} {step}] \
                     /XStep {step} /YStep {step} /Resources << {resources} >>"
                ),
                content,
            )
        };
        let red = |step: f64| tiling(step, "", &format!("1 0 0 rg 0 0 {step} {step} re f"));
        let nested = tiling(
            4.0,
            "/Pattern << /R 5 0 R >>",
            "/Pattern cs /R scn 0 0 4 4 re f",
        );
        for (name, second) in [("exact", red(50.0)), ("copied", nested), ("flat", red(0.1))] {
            let file = build_pdf(&[
                "<< /Type /Catalog /Pages 2 0 R >>".into(),
                "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] \
                 /Resources << /Pattern << /P 5 0 R /Q 6 0 R >> >> /Contents 4 0 R >>"
                    .into(),
                stream_obj(
                    "",
                    "/Pattern cs /P scn 0 0 m 37 0 l 61 100 l 0 100 l f \
                     /Q scn 37 0 m 100 0 l 100 100 l 61 100 l f",
                ),
                red(50.0),
                second,
            ]);
            let doc =
                PdfDoc::from_bytes(file, Arc::new(CodecStreamDecoder), Budget::default()).unwrap();
            let page = render_page(&doc, 0, 100).unwrap();
            let worst = page.pixmap.rgb.chunks_exact(3).map(|px| px[1]).max();
            assert!(worst <= Some(3), "{name}: white shows through, {worst:?}");
        }
    }
}
