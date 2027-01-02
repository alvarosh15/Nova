//! Transparency groups that are painted many times (ISO 32000-1 §8.10 and §11.6.6).
//!
//! A form may invoke others several times, so a few nested ones take a time that grows without
//! limit. When running a group again costs much more than copying it, it is drawn once on a
//! [`Texture`], with copies of the groups inside, and composited from there as many times as needed.
//!
//! Blending an average is not the same as averaging what has been blended. The difference is small in
//! one object, but it adds up when groups that blend are inside of others many times over. Those are
//! painted at points: on a grid much finer than the pixels, where what is inside is taken at the
//! points of the grid without averaging it. Only the end result is averaged, once.
//!
//! Most of those groups do nothing but painting others. What they do is written down as a [`Recipe`],
//! by running them once on a small surface, and then several threads follow it on every tile. The
//! others are interpreted again for each tile.
//!
//! Lines without width are one pixel wide wherever they are painted (§8.4.3.2), so what has any of
//! them, at any depth, is not a smaller copy of anything. It always runs.

use crate::interpreter::{Ctx, Form, FormContent, Renderer};
use crate::pattern::{corners, extent, polygon};
use crate::pool::try_par_jobs;
use crate::raster::{Canvas, IRect, Winding, rasterize_mask};
use crate::resources::SoftMaskDict;
use crate::state::{Clip, GraphicsState, SoftMask};
use crate::texture::{
    Compact, Line, Placement, PointSource, Points, RUN, Resolution, Run, SmoothMask, Strips,
    Texture, average, draw, inside_unit, is_flat, settle, size_on_device, to_unit,
};
use crate::transparency::{GroupKind, Source, blend_multiplied};
use crate::work::WorkMeter;
use nova_color::BlendMode;
use nova_core::path::FillRule;
use nova_core::pool::default_threads;
use nova_core::{Matrix, NovaResult, Point, Rect};
use nova_parse::{Lexer, ObjRef, PdfDict, PdfObj, Token};
use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::ops::Range;
use std::rc::Rc;
use std::sync::{Arc, Weak};

/// Work units that a group has to take in a page before it is worth drawing it apart.
const MIN_WORK: u64 = 1 << 21;
/// How many times more expensive than a copy has to be running the group.
const MIN_GAIN: u64 = 8;
/// Work units for each copy, apart from those for its pixels.
const COPY_COST: u64 = 2048;
/// Texels that every pixel of a copy must have, per side, for it to be as sharp as the original.
const MIN_TEXELS: f64 = 2.0;

/// Times that a group has to invoke others, directly or not, to be painted at points: at least so
/// many, and so many for each different one.
const MIN_USES: u64 = 64;
const MIN_REPETITION: u64 = 8;
/// What is examined to find that out: different forms, bytes of each one and depth.
const MAX_COUNTED_FORMS: usize = 64;
const MAX_COUNTED_CONTENT: usize = 1 << 16;
const MAX_COUNTED_DEPTH: usize = 32;
/// Points of each pixel, per side, unless the area is so large that they would be more than the
/// limit. The average of what is different in each one of them, as it is after many levels, has an
/// error of that difference over the number of points per side.
/// Five full runs per pixel. The finer grid changes the number of tiles,
/// but not the maximum tile dimensions or the page work allowance.
const FINE_GRID: usize = 5 * RUN;
const MAX_FINE_POINTS: usize = 3 << 29;
/// The same for groups that have to be interpreted for every tile: as many points as levels of
/// coverage fit in eight bits.
const GRID: usize = 16;
const MAX_POINTS: usize = 1 << 28;
/// Points that are painted at once, about.
const TILE_POINTS: usize = 1 << 21;
/// Most of the work of a page that may go to painting at points, half of what it has, and part of
/// it that a tile may take besides four times its share. A group that needs more is painted as usual.
const MAX_POINT_WORK: u64 = WorkMeter::DEFAULT_LIMIT / 2;
const MAX_TILE_WORK: u64 = MAX_POINT_WORK / 8;
/// The same for the tiles that a recipe is followed on, which are much smaller.
const MAX_RECIPE_TILE_WORK: u64 = MAX_POINT_WORK >> 12;
/// Points per side of the tiles that a recipe is followed on, about: a few of them fit in the cache
/// of a processor.
const RECIPE_TILE: usize = 128;
/// Limits of the texels of a group that is drawn by following its recipe to be copied at points. Between
/// them, there is one for this many points to be painted, so that drawing them is a small part of the
/// work.
const PLATE_TEXELS: (usize, usize) = (4 << 20, 24 << 20);
const POINTS_PER_PLATE_TEXEL: usize = 48;
/// By how much they can be more than those that suit a copy, as a part of each side.
const MAX_PLATE_EXCESS: usize = 4;
/// Points blended by following a recipe that take a work unit, and units for each row of them and for
/// each step, even if there is nothing of it in the tile.
const POINTS_PER_UNIT: usize = 4;
const ROW_COST: usize = 4;
const STEP_COST: u64 = 8;
/// Different recipes that are written at most to paint a group, and steps of each one.
const MAX_RECIPES: usize = 256;
const MAX_STEPS: usize = 4096;
/// Size of the surface where the content of a group runs to write down what it does.
const NOTEPAD: f64 = 64.0;
/// Where the notes are, among the uses of the groups. The object number 0 is always free (§7.5.4).
const NOTES: ObjRef = ObjRef::new(0, u16::MAX);

/// A small visible part of a group can still be far from the origin. Keep
/// scaled tile coordinates within the range used to cover transformed boxes.
fn point_grid(area: IRect, points: usize, side: usize) -> usize {
    let far = [area.x0, area.x1, area.y0, area.y1]
        .into_iter()
        .map(i32::unsigned_abs)
        .fold(1, u32::max) as usize;
    let grid = (points / area.area().max(1)).isqrt().clamp(2, side);
    grid.min(IRect::MAX_COORD as usize / far)
}

/// What it has taken to paint a group in this page.
#[derive(Default)]
pub(crate) struct GroupUse {
    runs: u64,
    work: u64,
    /// Whether it has painted lines without width, itself or something that it invokes.
    has_hairlines: bool,
    /// Whether it is to be painted at points, once it is known.
    needs_points: Option<bool>,
    /// Whether something that is painted at points invokes it.
    is_inside: bool,
    /// Whether it paints something besides other groups.
    paints: bool,
    /// In that of `NOTES`, what the group whose recipe is being written has done so far.
    notes: Option<Box<Notes>>,
}

/// What a group does when all of it is to paint others, so that several threads can do it at once
/// without interpreting anything.
struct Recipe {
    steps: Vec<Step>,
}

/// One of the groups that a recipe paints.
struct Step {
    of: Ingredient,
    /// From the unit square that the box of the recipe takes to the one that this group takes, and
    /// the other way round.
    to_inside: Matrix,
    from_inside: Matrix,
    alpha: f32,
    mask: Option<Arc<SmoothMask>>,
    mode: BlendMode,
}

enum Ingredient {
    /// Drawn before.
    Texture(Arc<Compact>),
    Recipe(Arc<Recipe>),
}

/// Recipe that is being written.
struct Notes {
    steps: Vec<Step>,
    /// Whether the group has turned out to do something that no recipe can tell.
    failed: bool,
    /// Size of the pixels of the notepad, in those of the device where the recipe will be followed.
    scale: f64,
    /// Pixels of that device for each one of the page.
    detail: f64,
    /// From the notepad to the unit square that the box of the group takes, and the other way round.
    to_unit: Matrix,
    from_unit: Matrix,
    known: Known,
}

/// What can serve for several recipes.
#[derive(Default)]
struct Known {
    recipes: Vec<KnownRecipe>,
    /// Limit of the texels of each group that is drawn apart.
    plate_texels: usize,
    /// Dictionary, coordinates in the unit square of the group that uses it and values.
    masks: Vec<(Rc<SoftMaskDict>, Matrix, Option<Arc<SmoothMask>>)>,
    /// Weak references to plates currently retained by active enclosing recipe frames.
    retained: Vec<Weak<Compact>>,
}

struct KnownRecipe {
    form: ObjRef,
    /// Size on the device where it will be followed.
    size: (f64, f64),
    from: Rc<GraphicsState>,
    recipe: Arc<Recipe>,
}

/// What the texture of a group depends on, besides the state that it inherits.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct GroupKey {
    form: ObjRef,
    size: (usize, usize),
    /// Texels per pixel of the page, bit by bit.
    detail: u64,
    /// Whether what is inside was taken at points.
    at_points: bool,
}

impl GroupKey {
    fn new(form: ObjRef, resolution: &Resolution) -> Self {
        Self {
            form,
            size: (resolution.width, resolution.height),
            detail: resolution.detail.to_bits(),
            at_points: resolution.grid == 1,
        }
    }
}

/// Group drawn apart.
#[derive(Clone)]
pub(crate) struct GroupTexture {
    texels: Texels,
    /// State that its content started with.
    from: Rc<GraphicsState>,
}

impl GroupTexture {
    fn byte_size(&self) -> usize {
        match &self.texels {
            Texels::Averaged(texture) => texture.byte_size(),
            Texels::AtPoints(compact) => compact.byte_size(),
        }
    }
}

#[derive(Clone)]
enum Texels {
    /// To be averaged.
    Averaged(Rc<Texture>),
    /// To be taken at points.
    AtPoints(Arc<Compact>),
}

/// What some content does with groups.
#[derive(Clone, Copy, Default)]
struct Count {
    /// Times that it uses them, directly or not.
    uses: u64,
    /// Whether it paints something besides them.
    paints: bool,
    /// Whether it is one of them itself.
    is_group: bool,
}

impl Count {
    /// Adds what a form that it invokes does.
    fn add(&mut self, form: Self) {
        self.uses = self.uses.saturating_add(form.uses);
        self.paints |= form.paints && !form.is_group;
    }
}

/// Where the result of a group goes.
struct Place {
    bbox: Rect,
    /// Form space to device space.
    matrix: Matrix,
    kind: GroupKind,
    from_device: Matrix,
    /// Size of its box in pixels of the device.
    size: (f64, f64),
    area: IRect,
}

/// A copy of a group to be painted.
struct Copy {
    place: Place,
    resolution: Resolution,
    flat: bool,
}

impl Renderer<'_> {
    /// Work of the page so far, as if everything copied had been painted again and the groups that
    /// wait had been painted.
    fn work_without_copies(&mut self) -> NovaResult<u64> {
        self.layer.settle()?;
        let used = self.work.used().saturating_add(self.work_avoided);
        Ok(used.saturating_add(self.work_waiting))
    }

    /// Paints a form that is a group, running it or copying it.
    pub(crate) fn draw_group(&mut self, ctx: &Ctx, key: ObjRef, form: &Form) -> NovaResult<()> {
        if self.detail > 1.0 && self.paint_inside(ctx, key, form)? {
            return Ok(());
        }
        let copy = self.group_copy(ctx, key, form);
        if copy.is_none() && self.needs_points(ctx, key, form) {
            if self.paint_at_points(ctx, key, form)? {
                return Ok(());
            }
            self.group_uses.entry(key).or_default().needs_points = Some(false);
        }
        if let Some(copy) = copy
            && let Some(known) =
                self.group_texture(ctx, key, form, &copy.place, &copy.resolution)?
            && let Texels::Averaged(texture) = &known
        {
            let avoided = self
                .group_uses
                .get(&key)
                .map_or(0, |u| u.work / u.runs.max(1));
            self.work_avoided = self.work_avoided.saturating_add(avoided);
            return self.paint_copy(ctx, texture, &copy);
        }
        let before = self.work_without_copies()?;
        let hairlines = self.hairlines;
        self.run_form(ctx, Some(key), form)?;
        let work = self.work_without_copies()?.saturating_sub(before);
        let seen = self.group_uses.entry(key).or_default();
        seen.runs += 1;
        seen.has_hairlines |= hairlines != self.hairlines;
        seen.work = seen.work.saturating_add(work);
        Ok(())
    }

    /// How to paint the form as a copy, if it pays and the result has to be the same.
    fn group_copy(&self, ctx: &Ctx, key: ObjRef, form: &Form) -> Option<Copy> {
        let seen = self.group_uses.get(&key)?;
        if seen.work < MIN_WORK || seen.has_hairlines {
            return None;
        }
        let place = self.group_place(ctx, form)?;
        let size = place.size;
        let resolution = Resolution::new(size, self.detail);
        let flat = is_flat(size, self.detail);
        let sharp = |texels: usize, size: f64| texels as f64 >= size / self.detail * MIN_TEXELS;
        let is_sharp = sharp(resolution.columns, size.0) && sharp(resolution.rows, size.1);
        if !flat && !is_sharp {
            return None;
        }
        let cost = resolution.work(place.area).saturating_add(COPY_COST);
        (seen.work / seen.runs.max(1) >= cost.saturating_mul(MIN_GAIN)).then_some(Copy {
            place,
            resolution,
            flat,
        })
    }

    /// Where the result of a group goes, if it only depends on the group.
    fn group_place(&self, ctx: &Ctx, form: &Form) -> Option<Place> {
        let (bbox, kind, resources) = (form.bbox?, form.group?, form.resources.as_ref()?);
        let gs = &*ctx.gs;
        // Content that depends on what is painted below, or on where each copy goes, has to run.
        let alone = ctx.tiles.is_single()
            && !ctx.color_locked
            && !self.layer.needs_shape()
            && !self.layer.is_cmyk()
            && form.group_cmyk != Some(true)
            && gs.fill.pattern.is_none()
            && gs.stroke.pattern.is_none()
            && (kind.isolated || !self.loader.may_blend(resources));
        if !alone {
            return None;
        }
        let matrix = form.matrix.concat(gs.ctm);
        let quad = corners(bbox).map(|p| matrix.transform_point(p));
        Some(Place {
            bbox,
            matrix,
            kind,
            from_device: to_unit(matrix, bbox)?,
            size: size_on_device(matrix, (bbox.width(), bbox.height())),
            area: IRect::covering(extent(&quad))
                .intersect(gs.clip.bounds)
                .intersect(self.layer.rect()),
        })
    }

    /// Texture of a group, unless what it inherits now is different from what it was drawn with.
    fn group_texture(
        &mut self,
        ctx: &Ctx,
        key: ObjRef,
        form: &Form,
        place: &Place,
        resolution: &Resolution,
    ) -> NovaResult<Option<Texels>> {
        let group = GroupKey::new(key, resolution);
        let at_points = group.at_points;
        if let Some(known) = self.groups.get(&group) {
            let is_same = known.from.leads_to_same_group(&ctx.gs);
            return Ok(is_same.then_some(known.texels));
        }
        let (surface, bbox) = (resolution.surface(), place.bbox);
        let sx = resolution.width as f64 / bbox.width();
        let sy = resolution.height as f64 / bbox.height();
        let mut state = (*ctx.gs).clone();
        state.ctm = Matrix::new(sx, 0.0, 0.0, sy, -bbox.x0 * sx, -bbox.y0 * sy);
        state.clip = Clip::rect(surface);
        state.reset_transparency();
        let mut inner = ctx.nested(state, form.resources.as_ref());
        let (refused, hairlines) = (self.refused, self.hairlines);
        let kind = GroupKind {
            isolated: true,
            ..place.kind
        };
        let canvas = self.on_own_device(surface, resolution.detail, kind, |r| {
            r.run_content(Some(key), &mut inner, &form.content)
        })?;
        if hairlines != self.hairlines {
            // They were out of sight until now, or the width comes from who invokes the group.
            self.group_uses.entry(key).or_default().has_hairlines = true;
            return Ok(None);
        }
        if refused != self.refused {
            // Content that is part of a cycle depends on where the cycle starts.
            return Ok(None);
        }
        let texels = match at_points {
            true => Texels::AtPoints(Arc::new(Compact::new(
                &canvas,
                self.budget.max_memory_bytes,
            )?)),
            false => Texels::Averaged(Rc::new(Texture::new(canvas))),
        };
        let known = GroupTexture {
            texels: texels.clone(),
            from: ctx.gs.share(),
        };
        let weight = known.byte_size();
        self.groups.insert(group, known, weight);
        Ok(Some(texels))
    }

    /// Texels of a group that is made of others, which are to be taken at points. They are drawn by
    /// following its recipe, unless there are others that are good enough for its `size` on a device
    /// that has `detail` pixels for each one of the page. `None` if they would be too many, or if there
    /// is no recipe.
    fn plate(
        &mut self,
        ctx: &Ctx,
        key: ObjRef,
        form: &Form,
        place: &Place,
        (size, detail): ((f64, f64), f64),
        known: &mut Known,
    ) -> NovaResult<Option<Arc<Compact>>> {
        let Some(resolution) = Resolution::plate(size, detail, known.plate_texels) else {
            return Ok(None);
        };
        // Copies that are almost as large as each other share them.
        let fits = |known: usize, wanted: usize| {
            (wanted..=wanted + wanted / MAX_PLATE_EXCESS).contains(&known)
        };
        let group = GroupKey::new(key, &resolution);
        let serves = |known: &&GroupKey| {
            let details = f64::from_bits(known.detail) / resolution.detail;
            known.form == key
                && known.at_points
                && fits(known.size.0, resolution.width)
                && fits(known.size.1, resolution.height)
                && (0.5..=2.0).contains(&details)
        };
        // Whatever the order of the keys is, always the same one.
        let order = |known: &&GroupKey| (known.size, known.detail);
        let best = self.groups.keys().filter(serves).min_by_key(order).cloned();
        if let Some(found) = best.and_then(|best| self.groups.get(&best))
            && let Texels::AtPoints(texels) = found.texels
            && found.from.leads_to_same_group(&ctx.gs)
        {
            return Ok(Some(texels));
        }
        let (width, height) = (resolution.width as f64, resolution.height as f64);
        let (sx, sy) = (width / place.bbox.width(), height / place.bbox.height());
        let matrix = Matrix::new(sx, 0.0, 0.0, sy, -place.bbox.x0 * sx, -place.bbox.y0 * sy);
        let on = (matrix, 1.0, resolution.detail);
        let Some(recipe) = self.recipe(ctx, key, form, place, on, known)? else {
            return Ok(None);
        };
        let size = (resolution.width, resolution.height);
        let Some(needed) = Compact::checked_byte_size_for(size) else {
            return Ok(None);
        };
        let retained = retained_plate_bytes(Some(&recipe), known);
        let available = self
            .budget
            .max_memory_bytes
            .saturating_sub(self.layer_bytes)
            .saturating_sub(retained);
        if needed > available {
            return Ok(None);
        }
        // Evict cached textures so live retained plates + remaining cache + new plate stay in budget.
        self.groups.trim_to(available.saturating_sub(needed));
        let plate = cook(&recipe, size, available, &self.work);
        known.recipes.retain(|k| !Arc::ptr_eq(&k.recipe, &recipe));
        // Something that overlaps too much may still be drawn in another way, if there is work left.
        let Ok(plate) = plate else {
            return Ok(None);
        };
        let plate = Arc::new(plate);
        let made = GroupTexture {
            texels: Texels::AtPoints(Arc::clone(&plate)),
            from: ctx.gs.share(),
        };
        let weight = made.byte_size();
        self.groups.insert(group, made, weight);
        Ok(Some(plate))
    }

    /// Composites a copy of a group with the current state.
    fn paint_copy(&mut self, ctx: &Ctx, texture: &Texture, copy: &Copy) -> NovaResult<()> {
        let (gs, to) = (&*ctx.gs, &copy.place);
        let area = to.area;
        self.work.charge(COPY_COST)?;
        if area.is_empty() {
            return Ok(());
        }
        let max = self.budget.max_memory_bytes;
        if copy.flat {
            let quad = corners(to.bbox).map(|p| to.matrix.transform_point(p));
            let (path, origin) = (polygon(&quad), [Point::new(0.0, 0.0)]);
            let rule = Winding::Fill(FillRule::NonZero);
            let mask = rasterize_mask(&path, &origin, rule, area, &self.budget)?;
            return self.paint_average(ctx, texture, mask.into(), gs.fill_alpha);
        }
        let place = Placement {
            from_device: to.from_device,
            repeats: false,
            resolution: copy.resolution,
        };
        let canvas = draw(texture, &place, area, None, max, &self.work)?;
        self.paint_canvas(gs, canvas, None, gs.fill_alpha)
    }

    /// Whether a group blends, and is made of others that are much fewer than the times that they
    /// are used.
    fn needs_points(&mut self, ctx: &Ctx, key: ObjRef, form: &Form) -> bool {
        if self.detail != 1.0 {
            return false;
        }
        if let Some(known) = self.group_uses.get(&key).and_then(|u| u.needs_points) {
            return known;
        }
        let mut found = HashMap::new();
        let count = match (&form.content, &form.resources) {
            (FormContent::Memory(content), Some(resources))
                if self.loader.may_blend(resources) && self.group_place(ctx, form).is_some() =>
            {
                self.uses_inside(content, resources.dict(), &mut found, 0)
            }
            _ => None,
        };
        let needed = MIN_USES.max(found.len() as u64 * MIN_REPETITION);
        let needs = count.is_some_and(|count| count.uses >= needed);
        if needs {
            for (inside, count) in &found {
                let seen = self.group_uses.entry(*inside).or_default();
                seen.is_inside = true;
                seen.paints = count.paints;
            }
        }
        self.group_uses.entry(key).or_default().needs_points = Some(needs);
        needs
    }

    /// What some content does with groups. `None` if it is not worth finding out. `found` has that of
    /// the forms already seen.
    fn uses_inside(
        &self,
        content: &[u8],
        resources: &PdfDict,
        found: &mut HashMap<ObjRef, Count>,
        depth: usize,
    ) -> Option<Count> {
        if depth > MAX_COUNTED_DEPTH || content.len() > MAX_COUNTED_CONTENT {
            return None;
        }
        let doc = self.loader.doc;
        let objects = doc.dict_get(resources, "XObject").ok()?;
        let mut count = Count::default();
        let Some(objects) = objects.as_dict() else {
            count.paints = true; // or does nothing
            return Some(count);
        };
        let mut lexer = Lexer::new(content);
        let mut name = None;
        loop {
            match lexer.next_token().ok()? {
                Token::Eof => return Some(count),
                Token::Name(last) => name = Some(last),
                Token::Keyword(b"Do") => {
                    let Some(key) = name.take().and_then(|n| objects.get(&*n)?.as_ref()) else {
                        continue;
                    };
                    if let Some(known) = found.get(&key) {
                        count.add(*known);
                        continue;
                    }
                    let object = doc.resolve(&PdfObj::Ref(key)).ok()?;
                    let PdfObj::Stream(stream) = &object else {
                        continue;
                    };
                    let dict = &stream.dict;
                    if !dict.contains_key("BBox") {
                        count.paints = true; // an image
                        continue;
                    }
                    if found.len() >= MAX_COUNTED_FORMS
                        || stream.data_len > MAX_COUNTED_CONTENT as u64
                    {
                        return None;
                    }
                    // Nothing, if it contains itself.
                    found.insert(key, Count::default());
                    let own = doc.dict_get(dict, "Resources").ok()?;
                    let own = own.as_dict().unwrap_or(resources);
                    let inside = match self.loader.decode(stream) {
                        Ok(content) => self.uses_inside(&content, own, found, depth + 1),
                        Err(_) => None,
                    };
                    // What is long or damaged may be at the end of the chain, but not elsewhere.
                    let mut inside = inside.unwrap_or(Count {
                        paints: true,
                        ..Count::default()
                    });
                    inside.is_group = dict.contains_key("Group");
                    inside.uses = inside.uses.saturating_add(u64::from(inside.is_group));
                    found.insert(key, inside);
                    count.add(inside);
                }
                Token::Keyword(
                    b"f" | b"F" | b"f*" | b"B" | b"B*" | b"b" | b"b*" | b"S" | b"s" | b"sh" | b"Tj"
                    | b"TJ" | b"'" | b"\"" | b"BI",
                ) => {
                    name = None;
                    count.paints = true;
                }
                Token::Keyword(_) => name = None,
                _ => {}
            }
        }
    }

    /// Paints a group at points, by tiles. Returns `false`, without having painted anything, if it
    /// has to be painted as usual: because it takes too much, or to report its problems once.
    fn paint_at_points(&mut self, ctx: &Ctx, key: ObjRef, form: &Form) -> NovaResult<bool> {
        let used = self.work.used();
        let Some(place) = self
            .group_place(ctx, form)
            .filter(|_| used < MAX_POINT_WORK)
        else {
            return Ok(false);
        };
        let (area, warnings) = (place.area, self.warnings.len());
        if area.is_empty() {
            return Ok(true);
        }
        let grid = point_grid(area, MAX_FINE_POINTS, FINE_GRID);
        if grid < 2 {
            return Ok(false);
        }
        let mut candidates = [grid, grid.min(32), grid.div_ceil(2), GRID];
        candidates.sort_unstable_by(|a, b| b.cmp(a));
        let mut done = None;
        let mut total_spent = 0u64;
        let mut last = 0usize;
        for g in candidates {
            if g < 2 || g == last {
                continue;
            }
            last = g;
            let remaining = (MAX_POINT_WORK - used).saturating_sub(total_spent);
            if remaining == 0 {
                break;
            }
            let (attempt, spent) =
                self.with_work(remaining, |r| r.follow_recipe(ctx, key, form, &place, g));
            total_spent = total_spent.saturating_add(spent);
            if self.warnings.len() > warnings {
                break;
            }
            if let Ok(Some(canvas)) = attempt {
                done = Some(canvas);
                break;
            }
        }
        self.work.charge(total_spent)?;
        if self.warnings.len() > warnings {
            self.warnings.truncate(warnings);
            return Ok(false);
        }
        if let Some(canvas) = done {
            self.note_points(key, total_spent);
            self.paint_canvas(&ctx.gs, canvas, None, ctx.gs.fill_alpha)?;
            return Ok(true);
        }
        let used = self.work.used();
        if used >= MAX_POINT_WORK {
            return Ok(false);
        }
        let grid = point_grid(area, MAX_POINTS, GRID);
        let side = (TILE_POINTS.isqrt() / grid).max(1);
        let mut canvas = Canvas::transparent(area, self.budget.max_memory_bytes)?;
        let mut spent = 0;
        for y in (area.y0..area.y1).step_by(side) {
            for x in (area.x0..area.x1).step_by(side) {
                let tile = IRect::new(x, y, x + side as i32, y + side as i32).intersect(area);
                let left = MAX_POINT_WORK - used - spent;
                let share = MAX_POINT_WORK / area.area() as u64 * tile.area() as u64;
                let limit = left.min(MAX_TILE_WORK.saturating_add(share.saturating_mul(4)));
                let (done, work) = self.with_work(limit, |r| {
                    r.paint_tile(ctx, key, form, &place, (tile, grid), &mut canvas)
                });
                spent += work;
                if done.is_err() || self.warnings.len() > warnings {
                    self.warnings.truncate(warnings);
                    self.work.charge(spent)?;
                    return Ok(false);
                }
            }
        }
        self.work.charge(spent)?;
        self.note_points(key, spent);
        self.paint_canvas(&ctx.gs, canvas, None, ctx.gs.fill_alpha)?;
        Ok(true)
    }

    /// Remembers what it has taken to paint a group at points: the next time it may be better to copy
    /// it.
    fn note_points(&mut self, key: ObjRef, spent: u64) {
        let seen = self.group_uses.entry(key).or_default();
        seen.runs += 1;
        seen.work = seen.work.saturating_add(spent);
    }

    /// Runs `f` with some work of its own. Returns what it has taken too.
    fn with_work<T>(&mut self, limit: u64, f: impl FnOnce(&mut Self) -> T) -> (T, u64) {
        let work = std::mem::replace(&mut self.work, Arc::new(WorkMeter::new(limit)));
        let result = f(self);
        let own = std::mem::replace(&mut self.work, work);
        (result, own.used().min(limit))
    }

    /// Result of a group with `grid` points per side in each pixel, if there is a recipe for it.
    fn follow_recipe(
        &mut self,
        ctx: &Ctx,
        key: ObjRef,
        form: &Form,
        place: &Place,
        grid: usize,
    ) -> NovaResult<Option<Canvas>> {
        let area = place.area;
        let scale = grid as f64;
        let to_fine = Matrix::new(scale, 0.0, 0.0, scale, 0.0, 0.0);
        let matrix = place.matrix.concat(to_fine);
        let points = area.area().saturating_mul(grid * grid);
        let mut known = Known {
            plate_texels: (points / POINTS_PER_PLATE_TEXEL).clamp(PLATE_TEXELS.0, PLATE_TEXELS.1),
            ..Known::default()
        };
        let recipe = self.recipe(ctx, key, form, place, (matrix, 1.0, scale), &mut known)?;
        let Some(recipe) = recipe else {
            return Ok(None);
        };
        let mut canvas = Canvas::transparent(area, self.budget.max_memory_bytes)?;
        let from_fine = Matrix::new(1.0 / scale, 0.0, 0.0, 1.0 / scale, 0.0, 0.0);
        let from_device = from_fine.concat(place.from_device);
        let to_device = from_square(place.bbox).concat(matrix);
        let side = (RECIPE_TILE / grid).max(1);
        let work = &*self.work;
        let rows = canvas.data.chunks_mut(area.width() * side * 4);
        let jobs = (area.y0..area.y1).step_by(side).zip(rows).collect();
        try_par_jobs(jobs, default_threads(), Kitchen::default, |kitchen, job| {
            let (y, out) = job;
            for x in (area.x0..area.x1).step_by(side) {
                let tile = IRect::new(x, y, x + side as i32, y + side as i32).intersect(area);
                let by = grid as i32;
                let fine = IRect::new(tile.x0 * by, tile.y0 * by, tile.x1 * by, tile.y1 * by);
                let mut points = kitchen.surface(fine);
                // What takes too much is known soon, whatever the order of the tiles.
                let share = MAX_POINT_WORK / area.area() as u64 * tile.area() as u64;
                let limit = MAX_RECIPE_TILE_WORK.saturating_add(share.saturating_mul(4));
                let own = WorkMeter::new(limit);
                let matrices = (from_device, to_device);
                let any = kitchen.follow(&recipe, matrices, fine, &mut points, &own)?;
                work.charge(own.used())?;
                if any {
                    points.finish(fine, from_device, 1.0, None, &mut kitchen.factor);
                    let skipped = (tile.x0 - area.x0) as usize;
                    let out = &mut out[skipped * 4..];
                    points.average(
                        grid,
                        fine.x0,
                        tile.width(),
                        out,
                        area.width(),
                        &mut kitchen.sums,
                    );
                }
                kitchen.surfaces.push(points);
            }
            Ok(())
        })?;
        Ok(Some(canvas))
    }

    /// Recipe of a group placed by `matrix` on a device whose pixels have `scale` of those of the one
    /// where it will be followed, which has `detail` for each one of the page. `None` if it does
    /// anything else than painting others, or that cannot be known.
    fn recipe(
        &mut self,
        ctx: &Ctx,
        key: ObjRef,
        form: &Form,
        place: &Place,
        (matrix, scale, detail): (Matrix, f64, f64),
        known: &mut Known,
    ) -> NovaResult<Option<Arc<Recipe>>> {
        let sides = size_on_device(matrix, (place.bbox.width(), place.bbox.height()));
        let size = (sides.0 * scale, sides.1 * scale);
        let alike = |a: f64, b: f64| (a - b).abs() <= 1e-6 * a.max(b);
        let same = known.recipes.iter().find(|k| {
            k.form == key
                && alike(k.size.0, size.0)
                && alike(k.size.1, size.1)
                && k.from.leads_to_same_group(&ctx.gs)
        });
        if let Some(same) = same {
            return Ok(Some(Arc::clone(&same.recipe)));
        }
        if place.kind.knockout || known.recipes.len() >= MAX_RECIPES {
            return Ok(None);
        }
        // Its box takes all of the notepad.
        let quad = extent(&corners(place.bbox).map(|p| matrix.transform_point(p)));
        let by = NOTEPAD / quad.width().max(quad.height());
        let shrink = Matrix::new(by, 0.0, 0.0, by, -quad.x0 * by, -quad.y0 * by);
        let matrix = matrix.concat(shrink);
        let (Some(to_unit), true) = (to_unit(matrix, place.bbox), by.is_normal()) else {
            return Ok(None);
        };
        let notes = Notes {
            steps: Vec::new(),
            failed: false,
            scale: scale / by,
            detail,
            to_unit,
            from_unit: from_square(place.bbox).concat(matrix),
            known: std::mem::take(known),
        };
        let (refused, hairlines) = (self.refused, self.hairlines);
        let warnings = self.warnings.len();
        let pad = IRect::new(0, 0, NOTEPAD as i32, NOTEPAD as i32);
        let mut inner = Self::inside(ctx, form, matrix, pad);
        let kind = GroupKind {
            isolated: true,
            knockout: false,
        };
        self.group_uses.entry(NOTES).or_default().notes = Some(Box::new(notes));
        let left = self.on_own_device(pad, detail, kind, |r| {
            r.run_content(Some(key), &mut inner, &form.content)
        });
        let notes = self.group_uses.remove(&NOTES).and_then(|u| u.notes);
        let (left, Some(notes)) = (left?, notes) else {
            return Ok(None);
        };
        *known = notes.known;
        // Whatever is not a group has left a mark.
        let is_clean = left.data.chunks_exact(4).all(|px| px[3] == 0.0);
        let is_complete = refused == self.refused
            && hairlines == self.hairlines
            && warnings == self.warnings.len();
        if notes.failed || !is_clean || !is_complete {
            return Ok(None);
        }
        let recipe = Arc::new(Recipe { steps: notes.steps });
        known.recipes.push(KnownRecipe {
            form: key,
            size,
            from: ctx.gs.share(),
            recipe: Arc::clone(&recipe),
        });
        Ok(Some(recipe))
    }

    /// Writes down a group that is painted by the one whose recipe is being written.
    fn note(&mut self, ctx: &Ctx, key: ObjRef, form: &Form, notes: &mut Notes) -> NovaResult<()> {
        if notes.failed {
            return Ok(());
        }
        notes.failed = true;
        let gs = &*ctx.gs;
        let seen = self.group_uses.get(&key);
        let Some(paints) = seen.and_then(|s| (s.is_inside && !s.has_hairlines).then_some(s.paints))
        else {
            return Ok(());
        };
        let Some(place) = self.group_place(ctx, form) else {
            return Ok(());
        };
        let is_clipped = gs.clip.node.is_some() || gs.clip.bounds != self.layer.rect();
        if is_clipped || notes.steps.len() >= MAX_STEPS {
            return Ok(());
        }
        if place.area.is_empty() || gs.fill_alpha <= 0.0 {
            notes.failed = false;
            return Ok(());
        }
        let size = (place.size.0 * notes.scale, place.size.1 * notes.scale);
        let plate = match paints {
            true => None,
            false => {
                let on = (size, notes.detail);
                self.plate(ctx, key, form, &place, on, &mut notes.known)?
            }
        };
        let resolution = Resolution::at_points(size, notes.detail, paints);
        let of = match (plate, resolution) {
            (Some(plate), _) => Some(Ingredient::Texture(plate)),
            (None, Some(resolution)) => {
                let needed = Compact::checked_byte_size_for((resolution.width, resolution.height));
                let retained = retained_plate_bytes(None, &mut notes.known);
                let available = self
                    .budget
                    .max_memory_bytes
                    .saturating_sub(self.layer_bytes)
                    .saturating_sub(retained);
                let group = GroupKey::new(key, &resolution);
                let cached = self.groups.contains_key(&group);
                if !cached && needed.is_none_or(|b| b > available) {
                    None
                } else {
                    if !cached && let Some(b) = needed {
                        self.groups.trim_to(available.saturating_sub(b));
                    }
                    match self.group_texture(ctx, key, form, &place, &resolution)? {
                        Some(Texels::AtPoints(texels)) => Some(Ingredient::Texture(texels)),
                        _ => None,
                    }
                }
            }
            (None, None) => {
                let on = (place.matrix, notes.scale, notes.detail);
                let recipe = self.recipe(ctx, key, form, &place, on, &mut notes.known)?;
                recipe.map(Ingredient::Recipe)
            }
        };
        let Some(of) = of else {
            return Ok(());
        };
        if let Ingredient::Texture(ref texels) = of {
            notes.known.retained.push(Arc::downgrade(texels));
        }
        let mask = match &gs.soft_mask {
            Some(mask) => match self.smooth_mask(gs, mask, notes)? {
                Some(mask) => Some(mask),
                None => return Ok(()),
            },
            None => None,
        };
        notes.steps.push(Step {
            of,
            to_inside: notes.from_unit.concat(place.from_device),
            from_inside: from_square(place.bbox)
                .concat(place.matrix)
                .concat(notes.to_unit),
            alpha: gs.fill_alpha.min(1.0) as f32,
            mask,
            mode: gs.blend_mode,
        });
        notes.failed = false;
        Ok(())
    }

    /// Values of a soft mask on the box of the group whose recipe is being written, if they are smooth
    /// enough to be drawn apart.
    fn smooth_mask(
        &mut self,
        gs: &GraphicsState,
        mask: &SoftMask,
        notes: &mut Notes,
    ) -> NovaResult<Option<Arc<SmoothMask>>> {
        let ctm = mask.ctm.concat(notes.to_unit);
        let alike = |other: &Matrix| {
            let entries = |m: &Matrix| [m.a, m.b, m.c, m.d, m.e, m.f];
            let most = entries(&ctm).iter().fold(0.0f64, |a, b| a.max(b.abs()));
            let pairs = entries(&ctm).into_iter().zip(entries(other));
            pairs.into_iter().all(|(a, b)| (a - b).abs() <= 1e-9 * most)
        };
        let mut masks = notes.known.masks.iter();
        if let Some((.., same)) = masks.find(|(d, m, _)| Rc::ptr_eq(d, &mask.dict) && alike(m)) {
            return Ok(same.clone());
        }
        let mut found = None;
        if mask.tiles.is_single() {
            let hairlines = self.hairlines;
            for side in SmoothMask::SIDES {
                let to_side = Matrix::new(side as f64, 0.0, 0.0, side as f64, 0.0, 0.0);
                let area = IRect::new(0, 0, side as i32, side as i32);
                let mut state = gs.clone();
                state.clip = Clip::rect(area);
                let own = Rc::new(SoftMask {
                    dict: Rc::clone(&mask.dict),
                    ctm: ctm.concat(to_side),
                    tiles: mask.tiles.clone(),
                    values: OnceCell::new(),
                    clip: RefCell::default(),
                });
                state.soft_mask = Some(Rc::clone(&own));
                let kind = GroupKind {
                    isolated: true,
                    knockout: false,
                };
                // Painting anything through it makes it be rendered.
                self.on_own_device(area, notes.detail, kind, |r| {
                    r.composite(&state, Source::Solid([0.0; 3]), None, 1.0)
                })?;
                let Some(Some(values)) = own.values.get() else {
                    break;
                };
                if hairlines != self.hairlines {
                    break;
                }
                found = SmoothMask::new(side, values.dense(area)).map(Arc::new);
                if found.is_some() {
                    break;
                }
            }
        }
        let known = (Rc::clone(&mask.dict), ctm, found.clone());
        notes.known.masks.push(known);
        Ok(found)
    }

    /// Paints the pixels `tile` of a group with `grid` points per side in each one.
    fn paint_tile(
        &mut self,
        ctx: &Ctx,
        key: ObjRef,
        form: &Form,
        place: &Place,
        (tile, grid): (IRect, usize),
        out: &mut Canvas,
    ) -> NovaResult<()> {
        let (by, scale) = (grid as i32, grid as f64);
        let fine = IRect::new(tile.x0 * by, tile.y0 * by, tile.x1 * by, tile.y1 * by);
        let to_fine = Matrix::new(scale, 0.0, 0.0, scale, 0.0, 0.0);
        let mut inner = Self::inside(ctx, form, place.matrix.concat(to_fine), fine);
        let kind = GroupKind {
            isolated: true,
            ..place.kind
        };
        let drawn = self.on_own_device(fine, scale, kind, |r| {
            r.run_content(Some(key), &mut inner, &form.content)
        })?;
        let from_fine = Matrix::new(1.0 / scale, 0.0, 0.0, 1.0 / scale, 0.0, 0.0);
        let points = Points {
            from_device: from_fine.concat(place.from_device),
            from: PointSource::Canvas(&drawn),
        };
        average(&points, grid, tile, out);
        Ok(())
    }

    /// Context to run a group apart on the pixels of `area`.
    fn inside(ctx: &Ctx, form: &Form, matrix: Matrix, area: IRect) -> Ctx {
        let mut state = (*ctx.gs).clone();
        state.ctm = matrix;
        state.clip = Clip::rect(area);
        state.reset_transparency();
        ctx.nested(state, form.resources.as_ref())
    }

    /// Paints a group that is inside of one painted at points. Returns `false` if it has to be
    /// painted as usual.
    fn paint_inside(&mut self, ctx: &Ctx, key: ObjRef, form: &Form) -> NovaResult<bool> {
        if let Some(mut noted) = self.group_uses.remove(&NOTES) {
            // Meanwhile there are no notes, because other groups may be drawn.
            let result = match &mut noted.notes {
                Some(notes) => self.note(ctx, key, form, notes),
                None => Ok(()),
            };
            self.group_uses.insert(NOTES, noted);
            return result.map(|()| true);
        }
        let seen = self.group_uses.get(&key);
        if self.detail.is_infinite() || !seen.is_some_and(|s| s.is_inside && !s.has_hairlines) {
            return Ok(false);
        }
        let Some(place) = self.group_place(ctx, form) else {
            return Ok(false);
        };
        let area = place.area;
        if area.is_empty() {
            return Ok(true);
        }
        let paints = seen.is_some_and(|s| s.paints);
        let resolution = Resolution::at_points(place.size, self.detail, paints);
        let (texels, canvas);
        let from = match resolution {
            Some(resolution) => {
                let known = self.group_texture(ctx, key, form, &place, &resolution)?;
                let Some(Texels::AtPoints(known)) = known else {
                    return Ok(false);
                };
                texels = known;
                PointSource::Compact(&texels)
            }
            // It is too large to be drawn whole.
            None => {
                let kind = GroupKind {
                    isolated: true,
                    ..place.kind
                };
                let mut inner = Self::inside(ctx, form, place.matrix, area);
                let layer = self.nested_layer(area, kind)?;
                canvas = self
                    .on_device(area, |r| {
                        r.in_layer(layer, |r| {
                            r.run_content(Some(key), &mut inner, &form.content)
                        })
                    })?
                    .0;
                PointSource::Canvas(&canvas)
            }
        };
        let mut gs = (*ctx.gs).clone();
        gs.clip.bounds = area;
        // Only this group needs the values of the mask that are rendered now.
        gs.soft_mask = gs.soft_mask.map(|mask| {
            Rc::new(SoftMask {
                dict: Rc::clone(&mask.dict),
                ctm: mask.ctm,
                tiles: mask.tiles.clone(),
                values: OnceCell::new(),
                clip: RefCell::default(),
            })
        });
        let source = Source::Points(Points {
            from_device: place.from_device,
            from,
        });
        self.on_device(area, |r| r.composite(&gs, source, None, gs.fill_alpha))?;
        Ok(true)
    }

    /// Runs `f` as if the device had only the pixels of `area`, so soft masks are not rendered for
    /// the others.
    fn on_device<T>(
        &mut self,
        area: IRect,
        f: impl FnOnce(&mut Self) -> NovaResult<T>,
    ) -> NovaResult<T> {
        let device = std::mem::replace(&mut self.device, area);
        let result = f(self);
        self.device = device;
        result
    }
}

/// From the unit square to `area`.
fn from_square(area: Rect) -> Matrix {
    Matrix::new(area.width(), 0.0, 0.0, area.height(), area.x0, area.y0)
}

/// Total bytes of distinct live `Compact` plates currently kept alive by `recipe`, `known.recipes`,
/// and any enclosing active recipe frames tracked via `known.retained` (even after cache eviction).
fn retained_plate_bytes(recipe: Option<&Recipe>, known: &mut Known) -> usize {
    use std::collections::HashSet;

    fn visit_steps(
        steps: &[Step],
        seen_recipes: &mut HashSet<usize>,
        seen_plates: &mut HashSet<usize>,
        total: &mut usize,
    ) {
        for step in steps {
            match &step.of {
                Ingredient::Texture(plate) => {
                    if seen_plates.insert(Arc::as_ptr(plate) as usize) {
                        *total = total.saturating_add(plate.byte_size());
                    }
                }
                Ingredient::Recipe(sub) => {
                    if seen_recipes.insert(Arc::as_ptr(sub) as usize) {
                        visit_steps(&sub.steps, seen_recipes, seen_plates, total);
                    }
                }
            }
        }
    }

    let mut seen_recipes = HashSet::new();
    let mut seen_plates = HashSet::new();
    let mut total = 0usize;
    if let Some(recipe) = recipe {
        visit_steps(
            &recipe.steps,
            &mut seen_recipes,
            &mut seen_plates,
            &mut total,
        );
    }
    for entry in &known.recipes {
        if seen_recipes.insert(Arc::as_ptr(&entry.recipe) as usize) {
            visit_steps(
                &entry.recipe.steps,
                &mut seen_recipes,
                &mut seen_plates,
                &mut total,
            );
        }
    }
    known.retained.retain(|weak| {
        if let Some(plate) = weak.upgrade() {
            if seen_plates.insert(Arc::as_ptr(&plate) as usize) {
                total = total.saturating_add(plate.byte_size());
            }
            true
        } else {
            false
        }
    });
    total
}

/// Draws the texels of a group by following its recipe, each one of them at its centre.
fn cook(
    recipe: &Recipe,
    (width, height): (usize, usize),
    max_memory: usize,
    work: &WorkMeter,
) -> NovaResult<Compact> {
    let to_device = Matrix::new(width as f64, 0.0, 0.0, height as f64, 0.0, 0.0);
    let from_device = Matrix::new(1.0 / width as f64, 0.0, 0.0, 1.0 / height as f64, 0.0, 0.0);
    let draw = |kitchen: &mut Kitchen, x: usize, out: &mut Strips<'_>| {
        for y in (0..height).step_by(RECIPE_TILE) {
            let end = ((x + RECIPE_TILE).min(width), (y + RECIPE_TILE).min(height));
            let tile = IRect::new(x as i32, y as i32, end.0 as i32, end.1 as i32);
            let mut points = kitchen.surface(tile);
            let own = WorkMeter::new(MAX_RECIPE_TILE_WORK);
            let matrices = (from_device, to_device);
            let any = kitchen.follow(recipe, matrices, tile, &mut points, &own);
            work.charge(own.used())?;
            if any? {
                points.finish(tile, from_device, 1.0, None, &mut kitchen.factor);
                let runs = points.runs.iter().zip(&points.painted).enumerate();
                for (i, (run, _)) in runs.filter(|(_, (_, painted))| **painted) {
                    out.put(i % points.across, y + i / points.across, run);
                }
            }
            kitchen.surfaces.push(points);
        }
        Ok(())
    };
    Compact::draw(
        (width, height),
        RECIPE_TILE,
        max_memory,
        Kitchen::default,
        draw,
    )
}

/// Points of an area, by runs that start at multiples of their length in device space. That way those
/// of an area that is inside of another one match some of its own.
#[derive(Default)]
struct Surface {
    /// Where the first run starts, and how many there are in each row.
    x0: i32,
    y0: i32,
    across: usize,
    /// What there is in the runs that are not painted is left over from other areas.
    runs: Vec<Run>,
    painted: Vec<bool>,
}

impl Surface {
    /// Leaves it transparent, with the points of `area`.
    fn reset(&mut self, area: IRect) {
        let run = RUN as i32;
        self.x0 = area.x0.div_euclid(run) * run;
        self.y0 = area.y0;
        self.across = (area.x1 - self.x0).max(0) as usize;
        self.across = self.across.div_ceil(RUN);
        let count = self.across * area.height();
        if self.runs.len() < count {
            self.runs.resize(count, [[0.0; 4]; RUN]);
        }
        self.painted.clear();
        self.painted.resize(count, false);
    }

    /// Run where the point `x` of the row `y` is, and its place there.
    fn find(&self, x: i32, y: i32) -> (usize, usize) {
        let (column, row) = ((x - self.x0) as usize, (y - self.y0) as usize);
        (row * self.across + column / RUN, column % RUN)
    }

    /// Runs of the row `y` that have some point of `area`.
    fn across(&self, area: IRect, y: i32) -> Range<usize> {
        self.find(area.x0, y).0..self.find(area.x1 - 1, y).0 + 1
    }

    /// Whether there is nothing at all in the runs of `area`.
    fn is_clear(&self, area: IRect) -> bool {
        let mut rows = (area.y0..area.y1).map(|y| self.across(area, y));
        rows.all(|runs| !self.painted[runs].contains(&true))
    }

    /// Makes what is painted in `area`, which is a group and nothing else, be seen only in the unit
    /// square, with the opacity `alpha` and that of the mask. Both of them have their own space.
    fn finish(
        &mut self,
        area: IRect,
        from_device: Matrix,
        alpha: f32,
        mask: Option<(&SmoothMask, Matrix)>,
        factor: &mut Vec<f32>,
    ) {
        let all_inside = !area.is_empty() && {
            let (x0, x1) = (f64::from(area.x0) + 0.5, f64::from(area.x1 - 1) + 0.5);
            let (y0, y1) = (f64::from(area.y0) + 0.5, f64::from(area.y1 - 1) + 0.5);
            [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
                .iter()
                .all(|&(x, y)| {
                    let p = from_device.transform_point(Point::new(x, y));
                    p.x >= 0.0 && p.x < 1.0 && p.y >= 0.0 && p.y < 1.0
                })
        };
        if all_inside && alpha >= 1.0 && mask.is_none() {
            return;
        }
        let width = area.width();
        for y in area.y0..area.y1 {
            let runs = self.across(area, y);
            if !self.painted[runs.clone()].contains(&true) {
                continue;
            }
            let inside = if all_inside {
                0..width
            } else {
                inside_unit(from_device, y, area.x0, width)
            };
            if inside.is_empty() {
                self.painted[runs].fill(false);
                continue;
            }
            let (_, skipped) = self.find(area.x0, y);
            let inside = skipped + inside.start..skipped + inside.end;
            let (points, painted) = (&mut self.runs[runs.clone()], &self.painted[runs]);
            if inside.len() < width {
                let points = points.as_flattened_mut();
                points[..inside.start].fill([0.0; 4]);
                points[inside.end..].fill([0.0; 4]);
            }
            let count = painted.len() * RUN;
            let painted = points.iter_mut().zip(painted).enumerate();
            let painted = painted.filter(|(_, (_, painted))| **painted);
            if let Some((mask, from_device)) = mask {
                factor.clear();
                factor.resize(count, alpha);
                let first = f64::from(area.x0) + (inside.start as f64 - skipped as f64) + 0.5;
                let first = Point::new(first, f64::from(y) + 0.5);
                mask.multiply(from_device, first, &mut factor[inside]);
                let factor = factor.as_chunks().0;
                painted.for_each(|(i, (run, _))| dim(run, &factor[i]));
            } else if alpha < 1.0 {
                let components = painted.flat_map(|(_, (run, _))| run.as_flattened_mut());
                components.for_each(|c| *c *= alpha);
            }
        }
    }

    /// Puts in the first `width` pixels of `out`, whose rows are `stride` apart, the averages of `grid`
    /// by `grid` points in each one. The points start at `x`.
    fn average(
        &self,
        grid: usize,
        x: i32,
        width: usize,
        out: &mut [f32],
        stride: usize,
        sums: &mut Vec<Run>,
    ) {
        let skipped = (x - self.x0) as usize;
        if sums.len() < self.across {
            sums.resize(self.across, [[0.0f32; 4]; RUN]);
        }
        let sums = &mut sums[..self.across];
        let rows = self.painted.len() / self.across.max(1);
        for (first, out) in (0..rows).step_by(grid).zip(out.chunks_mut(stride * 4)) {
            sums.fill([[0.0; 4]; RUN]);
            // Those of each column first, many at once.
            for row in first..first + grid {
                let row = row * self.across..(row + 1) * self.across;
                let runs = self.runs[row.clone()].iter().zip(&self.painted[row]);
                for (sums, (run, painted)) in sums.iter_mut().zip(runs) {
                    if *painted {
                        add(sums, run);
                    }
                }
            }
            let columns = sums.as_flattened()[skipped..].chunks_exact(grid);
            for (px, columns) in out.chunks_exact_mut(4).zip(columns.take(width)) {
                let mut sum = [0.0f32; 4];
                for column in columns {
                    sum.iter_mut().zip(column).for_each(|(s, c)| *s += c);
                }
                px.copy_from_slice(&settle(sum, (grid * grid) as f32));
            }
        }
    }
}

/// Adds to each point of `sums` the one of `run`. This function and the next one are apart because
/// otherwise the compiler does not find out that it can take many components at once.
#[inline(never)]
fn add(sums: &mut Run, run: &Run) {
    for (sum, c) in sums.as_flattened_mut().iter_mut().zip(run.as_flattened()) {
        *sum += c;
    }
}

/// Multiplies each point by its factor.
#[inline(never)]
fn dim(run: &mut Run, factor: &[f32; RUN]) {
    for (point, factor) in run.iter_mut().zip(factor) {
        *point = point.map(|c| c * factor);
    }
}

/// Where the points that a step paints in a row come from.
enum Origin<'a> {
    Texture(Line<'a>),
    /// Runs of a surface and whether they are painted.
    Surface(&'a [Run], &'a [bool]),
}

/// What a thread needs to follow recipes.
#[derive(Default)]
struct Kitchen {
    /// Surfaces that are free.
    surfaces: Vec<Surface>,
    /// What is about to be blended, and the values of its mask.
    line: Vec<Run>,
    factor: Vec<f32>,
    /// Reusable row-sum buffer for [`Surface::average`].
    sums: Vec<Run>,
}

impl Kitchen {
    /// Transparent points for `area`.
    fn surface(&mut self, area: IRect) -> Surface {
        let mut surface = self.surfaces.pop().unwrap_or_default();
        surface.reset(area);
        surface
    }

    /// Paints on `out`, which has the points of `area`, what the recipe says. The matrices go from
    /// the device to the unit square that the recipe takes, and the other way round. Returns whether
    /// there is anything.
    fn follow(
        &mut self,
        recipe: &Recipe,
        (from_device, to_device): (Matrix, Matrix),
        area: IRect,
        out: &mut Surface,
        work: &WorkMeter,
    ) -> NovaResult<bool> {
        work.charge(recipe.steps.len() as u64 * STEP_COST)?;
        let mut is_painted = false;
        for step in &recipe.steps {
            let from = from_device.concat(step.to_inside);
            let to = step.from_inside.concat(to_device);
            let quad = corners(Rect::new(0.0, 0.0, 1.0, 1.0)).map(|p| to.transform_point(p));
            let part = IRect::covering(extent(&quad)).intersect(area);
            if part.is_empty() {
                continue;
            }
            let units = part.area() / POINTS_PER_UNIT + part.height() * ROW_COST;
            work.charge(units as u64)?;
            let mut inside = None;
            if let Ingredient::Recipe(recipe) = &step.of {
                if out.is_clear(part) {
                    // There is nothing to blend the group with, so it needs no surface of its own.
                    if self.follow(recipe, (from, to), part, out, work)? {
                        let mask = step.mask.as_ref().map(|mask| (&**mask, from_device));
                        out.finish(part, from, step.alpha, mask, &mut self.factor);
                        is_painted = true;
                    }
                    continue;
                }
                let mut surface = self.surface(part);
                let any = self.follow(recipe, (from, to), part, &mut surface, work)?;
                if !any {
                    self.surfaces.push(surface);
                    continue;
                }
                inside = Some(surface);
            }
            for y in part.y0..part.y1 {
                let found = inside_unit(from, y, part.x0, part.width());
                if found.is_empty() {
                    continue;
                }
                let (x, count) = (part.x0 + found.start as i32, found.len());
                let first = Point::new(f64::from(x) + 0.5, f64::from(y) + 0.5);
                let (at, skipped) = out.find(x, y);
                // The first run and the last one may have points out of the box.
                let ends = skipped..skipped + count;
                let runs = ends.end.div_ceil(RUN);
                let origin = match (&step.of, &inside) {
                    (Ingredient::Texture(texture), _) => {
                        Origin::Texture(texture.line(from, first, skipped))
                    }
                    (_, Some(surface)) => {
                        let (at, _) = surface.find(x, y);
                        Origin::Surface(&surface.runs[at..][..runs], &surface.painted[at..][..runs])
                    }
                    (_, None) => continue,
                };
                if let Origin::Surface(_, src_painted) = &origin
                    && !src_painted.contains(&true)
                {
                    continue;
                }
                let factor = step.mask.as_ref().map(|mask| {
                    self.factor.clear();
                    self.factor.resize(runs * RUN, 1.0);
                    mask.multiply(from_device, first, &mut self.factor[ends.clone()]);
                    self.factor.as_chunks::<RUN>().0
                });
                self.line.resize(self.line.len().max(runs), [[0.0; 4]; RUN]);
                let below = &mut out.runs[at..][..runs];
                let painted = &mut out.painted[at..][..runs];
                let line = &mut self.line[..runs];
                // Runs before this one that wait to be blended, all together.
                let mut waiting = 0;
                for i in 0..=runs {
                    let has_some = i < runs
                        && match &origin {
                            Origin::Texture(texels) => texels.has_some(i),
                            Origin::Surface(_, painted) => painted[i],
                        };
                    if has_some {
                        // Whatever the mode is, where nothing is painted there is nothing to blend
                        // with.
                        let own = if painted[i] {
                            &mut line[i]
                        } else {
                            &mut below[i]
                        };
                        let any = match &origin {
                            Origin::Texture(texels) => texels.take(i, step.alpha, own),
                            Origin::Surface(runs, _) => {
                                if step.alpha == 1.0 {
                                    *own = runs[i];
                                } else {
                                    *own = runs[i];
                                    dim(own, &[step.alpha; RUN]);
                                }
                                true
                            }
                        };
                        if any {
                            if i == 0 {
                                own[..skipped].fill([0.0; 4]);
                            }
                            if i + 1 == runs {
                                own[ends.end - i * RUN..].fill([0.0; 4]);
                            }
                            if let Some(factor) = factor {
                                dim(own, &factor[i]);
                            }
                            is_painted = true;
                            if painted[i] {
                                waiting += 1;
                                continue;
                            }
                            painted[i] = true;
                        }
                    }
                    if waiting > 0 {
                        let ready = i - waiting..i;
                        let below = below[ready.clone()].as_flattened_mut();
                        blend_multiplied(below, line[ready].as_flattened(), None, 1.0, step.mode);
                        waiting = 0;
                    }
                }
            }
            self.surfaces.extend(inside);
        }
        Ok(is_painted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CodecStreamDecoder, render_page_with_warnings};
    use nova_core::Budget;
    use nova_parse::PdfDoc;
    use std::fmt::Write;

    /// Colour of the pixel in the middle of a page of 64 by 64, where the form 10 is painted.
    fn middle(forms: &[String]) -> [u8; 3] {
        let middle = (32 * 64 + 32) * 3;
        page("/F Do", forms)[middle..middle + 3].try_into().unwrap()
    }

    /// Pixels of a page of 64 by 64 with some content, which can invoke the form 10 as `/F`. Forms are
    /// transparency groups on the square from 0 to 64 that can invoke the next one with that name.
    fn page(content: &str, forms: &[String]) -> Vec<u8> {
        let mut file = String::from("%PDF-1.7\n");
        let mut offsets = Vec::new();
        let mut add = |number: usize, body: String| {
            offsets.push((number, file.len()));
            write!(file, "{number} 0 obj\n{body}\nendobj\n").unwrap();
        };
        add(1, "<< /Type /Catalog /Pages 2 0 R >>".into());
        add(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into());
        add(
            3,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 64 64] /Contents 4 0 R \
             /Resources << /XObject << /F 10 0 R >> >> >>"
                .into(),
        );
        let length = content.len();
        add(
            4,
            format!("<< /Length {length} >>\nstream\n{content}\nendstream"),
        );
        // A soft mask that goes from one side to the other.
        add(
            5,
            "<< /ShadingType 2 /ColorSpace /DeviceGray /Coords [0 0 64 0] /Extend [true true] \
             /Function << /FunctionType 2 /Domain [0 1] /C0 [0.2] /C1 [1] /N 1 >> >>"
                .into(),
        );
        add(
            6,
            "<< /Type /XObject /Subtype /Form /BBox [0 0 64 64] /Length 5 \
             /Group << /S /Transparency /CS /DeviceGray >> \
             /Resources << /Shading << /S 5 0 R >> >> >>\nstream\n/S sh\nendstream"
                .into(),
        );
        let mask = "/SMask << /S /Luminosity /G 6 0 R >>";
        for (i, content) in forms.iter().enumerate() {
            let next = match i + 1 < forms.len() {
                true => format!("/XObject << /F {} 0 R >>", 11 + i),
                false => String::new(),
            };
            let body = format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 64 64] /Length {} \
                 /Group << /S /Transparency /I true >> \
                 /Resources << {next} /ExtGState << /D << /BM /Difference >> \
                 /L << /BM /Luminosity /ca 0.8 >> /M << /BM /Multiply {mask} >> >> >> >>\n\
                 stream\n{content}\nendstream",
                content.len()
            );
            add(10 + i, body);
        }
        let xref = file.len();
        file.push_str("xref\n0 1\n0000000000 65535 f \n");
        for (number, offset) in offsets {
            write!(file, "{number} 1\n{offset:010} 00000 n \n").unwrap();
        }
        write!(
            file,
            "trailer\n<< /Size 99 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
        )
        .unwrap();
        let decoder = Arc::new(CodecStreamDecoder);
        let doc = PdfDoc::from_bytes(file.into_bytes(), decoder, Budget::default()).unwrap();
        let (page, warnings) = render_page_with_warnings(&doc, 0, 64).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        page.pixmap.rgb
    }

    /// The next form four times, at half its size, side by side.
    fn quarters() -> String {
        [(0, 0), (32, 0), (0, 32), (32, 32)]
            .map(|(x, y)| format!("q .5 0 0 .5 {x} {y} cm /F Do Q "))
            .concat()
    }

    /// Black and white stripes, much thinner than a pixel after some levels.
    const STRIPES: &str = "1 g 0 0 32 64 re f 0 g 32 0 32 64 re f";

    #[test]
    fn point_density_is_limited_by_area_and_position() {
        let grid = |r| point_grid(r, MAX_FINE_POINTS, FINE_GRID);
        assert_eq!(grid(IRect::new(0, 0, 64, 64)), FINE_GRID);
        let large = IRect::new(0, 0, 4096, 4096);
        assert!(grid(large).pow(2) * large.area() <= MAX_FINE_POINTS);
        let far = IRect::MAX_COORD / 4;
        assert_eq!(grid(IRect::new(far - 1, 0, far, 1)), 4);
        assert_eq!(grid(IRect::new(-far, 0, 1 - far, 1)), 4);
        assert_eq!(grid(IRect::new(0, 0, 1, IRect::MAX_COORD)), 1);
    }

    #[test]
    fn nested_groups_are_blended_before_they_are_averaged() {
        // The difference with the mirrored stripes is white everywhere, but that of the averages is
        // black.
        let mut forms = vec!["/F Do q /D gs -1 0 0 1 64 0 cm /F Do Q".to_string()];
        forms.extend(std::iter::repeat_n(quarters(), 7));
        forms.push(STRIPES.into());
        let color = middle(&forms);
        assert!(color.iter().all(|c| *c >= 250), "{color:?}");
        // With themselves it is black.
        forms[0] = "/F Do q /D gs /F Do Q".into();
        let color = middle(&forms);
        assert!(color.iter().all(|c| *c <= 5), "{color:?}");
    }

    #[test]
    fn groups_that_take_too_much_are_painted_as_usual() {
        // Each one covers the whole page twenty times with the next one.
        let mut forms = vec!["/F Do ".repeat(20) + "/D gs /F Do"; 6];
        forms.push("1 0 0 rg 0 0 64 64 re f".into());
        // The difference of a colour with itself, after an even number of times.
        let color = middle(&forms);
        assert!(color == [0, 0, 0] || color == [255, 0, 0], "{color:?}");
    }

    #[test]
    fn recipes_that_take_too_much_are_soon_left() {
        let same = Matrix::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let mut canvas = Canvas::transparent(IRect::new(0, 0, 8, 8), 1 << 20).unwrap();
        canvas.data.fill(1.0);
        let mut of = Ingredient::Texture(Arc::new(Compact::new(&canvas, usize::MAX).unwrap()));
        // A hundred times the next one, ten times over. Half of them are out of sight.
        for _ in 0..10 {
            let step = |i: usize| Step {
                of: match &of {
                    Ingredient::Texture(texture) => Ingredient::Texture(Arc::clone(texture)),
                    Ingredient::Recipe(recipe) => Ingredient::Recipe(Arc::clone(recipe)),
                },
                to_inside: Matrix {
                    e: (i % 2) as f64 * 9.0,
                    ..same
                },
                from_inside: Matrix {
                    e: (i % 2) as f64 * -9.0,
                    ..same
                },
                alpha: 1.0,
                mask: None,
                mode: BlendMode::Difference,
            };
            let steps = (0..100).map(step).collect();
            of = Ingredient::Recipe(Arc::new(Recipe { steps }));
        }
        let Ingredient::Recipe(recipe) = of else {
            unreachable!()
        };
        let area = IRect::new(0, 0, 16, 16);
        let to_square = Matrix::new(1.0 / 16.0, 0.0, 0.0, 1.0 / 16.0, 0.0, 0.0);
        let from_square = Matrix::new(16.0, 0.0, 0.0, 16.0, 0.0, 0.0);
        let mut points = Surface::default();
        points.reset(area);
        let work = WorkMeter::new(1 << 20);
        let matrices = (to_square, from_square);
        let mut kitchen = Kitchen::default();
        let result = kitchen.follow(&recipe, matrices, area, &mut points, &work);
        assert!(result.is_err());
        // It does not go on once there is nothing left.
        assert!(work.used() < 1 << 21);
    }

    /// A group painted several times: whole, turned with a blend mode, and translucent in a corner.
    fn sample_recipe() -> Recipe {
        let mut canvas = Canvas::transparent(IRect::new(0, 0, 61, 47), 1 << 20).unwrap();
        for (i, px) in canvas.data.chunks_exact_mut(4).enumerate() {
            let (x, y) = (i % 61, i / 61);
            let alpha = if (x / 9 + y / 7) % 3 == 0 { 0.0 } else { 0.9 };
            px.copy_from_slice(&[x as f32 / 61.0, y as f32 / 47.0, 0.4, alpha]);
        }
        let texels = Arc::new(Compact::new(&canvas, usize::MAX).unwrap());
        let ramp = (0..256 * 256).map(|i| (i % 256) as f32 / 256.0).collect();
        let ramp = Arc::new(SmoothMask::new(256, ramp).unwrap());
        let step = |m: Matrix, alpha, mask, mode| Step {
            of: Ingredient::Texture(Arc::clone(&texels)),
            to_inside: m.invert().unwrap(),
            from_inside: m,
            alpha,
            mask,
            mode,
        };
        let steps = vec![
            step(
                Matrix::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0),
                1.0,
                None,
                BlendMode::Normal,
            ),
            step(
                Matrix::new(0.6, 0.2, -0.2, 0.6, 0.3, 0.1),
                1.0,
                Some(ramp),
                BlendMode::Difference,
            ),
            step(
                Matrix::new(0.5, 0.0, 0.0, 0.5, 0.5, 0.5),
                0.7,
                None,
                BlendMode::Screen,
            ),
        ];
        // And all of that twice, which needs a surface apart.
        let all = Arc::new(Recipe { steps });
        let twice = [
            (0.8, 0.0, BlendMode::Multiply),
            (0.7, 0.3, BlendMode::Luminosity),
        ];
        let steps = twice.map(|(by, at, mode)| {
            let m = Matrix::new(by, 0.05, -0.05, by, at, at);
            Step {
                of: Ingredient::Recipe(Arc::clone(&all)),
                ..step(m, 0.9, None, mode)
            }
        });
        Recipe {
            steps: steps.into(),
        }
    }

    #[test]
    fn plates_are_the_same_as_following_the_recipe() {
        let recipe = sample_recipe();
        // Neither side is a whole number of tiles, strips or squares.
        let (width, height) = (2 * RECIPE_TILE + 45, RECIPE_TILE + 27);
        let work = WorkMeter::default();
        let plate = cook(&recipe, (width, height), usize::MAX, &work).unwrap();
        assert!(work.used() > 0);
        let size = (width as f64, height as f64);
        let to_device = Matrix::new(size.0, 0.0, 0.0, size.1, 0.0, 0.0);
        let from_device = Matrix::new(1.0 / size.0, 0.0, 0.0, 1.0 / size.1, 0.0, 0.0);
        let area = IRect::new(0, 0, width as i32, height as i32);
        let mut kitchen = Kitchen::default();
        let mut whole = kitchen.surface(area);
        let matrices = (from_device, to_device);
        kitchen
            .follow(&recipe, matrices, area, &mut whole, &work)
            .unwrap();
        whole.finish(area, from_device, 1.0, None, &mut kitchen.factor);
        let mut painted = 0;
        for y in 0..height as i32 {
            let first = Point::new(0.5, f64::from(y) + 0.5);
            let line = plate.line(from_device, first, 0);
            for i in 0..width.div_ceil(RUN) {
                let mut found = [[0.0; 4]; RUN];
                let any = line.has_some(i) && line.take(i, 1.0, &mut found);
                let at = whole.find((i * RUN) as i32, y).0;
                let expected = match whole.painted[at] {
                    true => whole.runs[at],
                    false => [[0.0; 4]; RUN],
                };
                let count = RUN.min(width - i * RUN);
                let pairs = found.iter().zip(&expected).take(count);
                for (a, b) in pairs.flat_map(|(a, b)| a.iter().zip(b)) {
                    assert!((a - b).abs() < 2e-5, "{i} {y}: {a} {b}");
                }
                painted += usize::from(any);
            }
        }
        assert!(painted > 1000, "{painted}");
        // It stops if there is no work left.
        assert!(cook(&recipe, (width, height), usize::MAX, &WorkMeter::new(1000)).is_err());
        assert!(cook(&recipe, (width, height), 64, &WorkMeter::new(1 << 20)).is_err());
    }

    #[test]
    fn surfaces_are_cut_and_dimmed_where_they_are_painted() {
        let area = IRect::new(-11, 3, 30, 9);
        // The unit square takes the columns from -6 on, up to 22.
        let from_device = Matrix::new(1.0 / 28.0, 0.0, 0.0, 0.05, 6.0 / 28.0, 0.0);
        let ramp = (0..256 * 256).map(|i| (i % 256) as f32 / 256.0 + 1.0 / 512.0);
        let mask = SmoothMask::new(256, ramp.collect()).unwrap();
        for (alpha, mask) in [(1.0, None), (0.5, None), (0.5, Some(&mask))] {
            let mut surface = Surface::default();
            surface.reset(area);
            surface.painted.fill(true);
            surface.runs.fill([[0.8; 4]; RUN]);
            let masked = mask.map(|mask| (mask, from_device));
            surface.finish(area, from_device, alpha, masked, &mut Vec::new());
            for y in area.y0..area.y1 {
                for x in area.x0..area.x1 {
                    let (run, place) = surface.find(x, y);
                    let place_in_box = (f64::from(x) + 6.5) / 28.0;
                    let expected = match (-6..22).contains(&x) {
                        true if mask.is_some() => 0.4 * place_in_box as f32,
                        true => 0.8 * alpha,
                        false => 0.0,
                    };
                    let found = surface.runs[run][place];
                    let is_right = found.iter().all(|c| (c - expected).abs() < 2e-3);
                    assert!(is_right, "{alpha} {x} {y}: {found:?} {expected}");
                }
            }
        }
    }

    /// Groups that overlap, with several modes and a soft mask, down to some shapes.
    fn overlapping(before: &str) -> Vec<String> {
        let content = format!(
            "{before} {} q /D gs .4 .3 -.3 .4 30 10 cm /F Do Q q /M gs .6 0 0 .6 10 20 cm /F Do Q \
             q /L gs .5 -.1 .1 .5 5 9 cm /F Do Q",
            quarters()
        );
        let mut forms = vec![content; 5];
        forms.push("1 .5 0 rg 0 0 40 64 re f 0 .3 1 rg 20 20 40 30 re f".into());
        forms
    }

    #[test]
    fn recipes_lead_to_the_same_as_interpreting_every_tile() {
        // The clip leaves nothing out, but no recipe can tell it.
        let clip = "0 0 m 64 0 l 64 64 l 32 63.999 l 0 64 l h W n";
        let content = ".8 .3 -.3 .8 10 -5 cm /F Do";
        let pages = ["", clip].map(|before| page(content, &overlapping(before)));
        let differ = |(a, b): (&u8, &u8)| f64::from(a.abs_diff(*b));
        let mean = pages[0].iter().zip(&pages[1]).map(differ).sum::<f64>() / pages[0].len() as f64;
        assert!(mean < 0.75, "{mean}");
        let worst = pages[0]
            .iter()
            .zip(&pages[1])
            .map(differ)
            .fold(0.0, f64::max);
        assert!(worst <= 8.0, "{worst}");
        // There is something to be seen.
        assert!(pages[0].iter().filter(|c| (40..215).contains(*c)).count() > 2000);
    }

    #[test]
    fn nothing_is_seen_out_of_the_box_of_a_recipe() {
        // Inside of a square that is standing on a corner, there are others that are twice as large.
        let mut forms = vec!["2 0 0 2 -32 -32 cm /F Do ".repeat(3)];
        forms.extend(std::iter::repeat_n(quarters(), 4));
        forms.push("1 0 0 rg 0 0 64 64 re f".into());
        let pixels = page(".5 .5 -.5 .5 32 0 cm /F Do", &forms);
        for (i, px) in pixels.chunks_exact(3).enumerate() {
            let (x, y) = ((i % 64) as i32 * 2 - 63, (i / 64) as i32 * 2 - 63);
            match x.abs() + y.abs() {
                ..=60 => assert_eq!(px, [255, 0, 0], "{x} {y}"),
                68.. => assert_eq!(px, [255; 3], "{x} {y}"),
                _ => {}
            }
        }
    }

    #[test]
    fn retained_plate_bytes_tracks_enclosing_frames_after_eviction() {
        let mut canvas = Canvas::transparent(IRect::new(0, 0, 64, 64), 1 << 20).unwrap();
        canvas.data.fill(1.0);
        let p1 = Arc::new(Compact::new(&canvas, usize::MAX).unwrap());
        let p2 = Arc::new(Compact::new(&canvas, usize::MAX).unwrap());
        let sz = p1.byte_size();
        assert!(sz > 0);
        let mut known = Known::default();
        known.retained.push(Arc::downgrade(&p1));
        known.retained.push(Arc::downgrade(&p1)); // duplicate pointer counted once
        known.retained.push(Arc::downgrade(&p2));
        assert_eq!(retained_plate_bytes(None, &mut known), sz * 2);
        drop(p2);
        assert_eq!(retained_plate_bytes(None, &mut known), sz);
        assert_eq!(known.retained.len(), 2); // dead weak pruned
    }
}
