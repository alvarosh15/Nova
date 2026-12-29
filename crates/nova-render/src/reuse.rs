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
//! Lines without width are one pixel wide wherever they are painted (§8.4.3.2), so what has any of
//! them, at any depth, is not a smaller copy of anything. It always runs.

use crate::interpreter::{Ctx, Form, FormContent, Renderer};
use crate::pattern::{corners, extent, polygon};
use crate::raster::{Canvas, IRect, Winding, rasterize_mask};
use crate::state::{Clip, GraphicsState, SoftMask};
use crate::texture::{
    Placement, PointSource, Points, Resolution, Texture, average, draw, is_flat, size_on_device,
    to_unit,
};
use crate::transparency::{GroupKind, Source};
use crate::work::WorkMeter;
use nova_core::path::FillRule;
use nova_core::{Matrix, NovaResult, Point, Rect};
use nova_parse::{Lexer, ObjRef, PdfDict, PdfObj, Token};
use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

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
/// Points of each pixel, per side: as many as levels of coverage fit in eight bits, unless the area
/// is so large that they would be more than the limit.
const GRID: usize = 16;
const MAX_POINTS: usize = 1 << 28;
/// Points that are painted at once, about.
const TILE_POINTS: usize = 1 << 21;
/// Most of the work of a page that may go to painting at points, half of what it has, and part of
/// it that a tile may take besides four times its share. A group that needs more is painted as usual.
const MAX_POINT_WORK: u64 = WorkMeter::DEFAULT_LIMIT / 2;
const MAX_TILE_WORK: u64 = MAX_POINT_WORK / 8;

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

/// Group drawn apart.
#[derive(Clone)]
pub(crate) struct GroupTexture {
    texture: Rc<Texture>,
    /// State that its content started with.
    from: Rc<GraphicsState>,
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
        {
            let avoided = self
                .group_uses
                .get(&key)
                .map_or(0, |u| u.work / u.runs.max(1));
            self.work_avoided = self.work_avoided.saturating_add(avoided);
            return self.paint_copy(ctx, &known.texture, &copy);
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
    ) -> NovaResult<Option<GroupTexture>> {
        let at_points = resolution.grid == 1;
        let group = GroupKey {
            form: key,
            size: (resolution.width, resolution.height),
            detail: resolution.detail.to_bits(),
            at_points,
        };
        if let Some(known) = self.groups.get(&group) {
            return Ok(known.from.leads_to_same_group(&ctx.gs).then_some(known));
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
        let known = GroupTexture {
            texture: Rc::new(Texture::new(canvas)),
            from: ctx.gs.share(),
        };
        let weight = match at_points {
            true => known.texture.finest_byte_size(),
            false => known.texture.byte_size(),
        };
        self.groups.insert(group, known.clone(), weight);
        Ok(Some(known))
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
            return self.paint_average(ctx, texture, mask, gs.fill_alpha);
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
        let uses = match (&form.content, &form.resources) {
            (FormContent::Memory(content), Some(resources))
                if self.loader.may_blend(resources) && self.group_place(ctx, form).is_some() =>
            {
                self.uses_inside(content, resources.dict(), &mut found, 0)
            }
            _ => None,
        };
        let needed = MIN_USES.max(found.len() as u64 * MIN_REPETITION);
        let needs = uses.is_some_and(|uses| uses >= needed);
        if needs {
            for inside in found.keys() {
                self.group_uses.entry(*inside).or_default().is_inside = true;
            }
        }
        self.group_uses.entry(key).or_default().needs_points = Some(needs);
        needs
    }

    /// Times that some content uses groups, directly or not. `None` if it is not worth finding out.
    /// `found` has those of the forms already seen.
    fn uses_inside(
        &self,
        content: &[u8],
        resources: &PdfDict,
        found: &mut HashMap<ObjRef, u64>,
        depth: usize,
    ) -> Option<u64> {
        if depth > MAX_COUNTED_DEPTH || content.len() > MAX_COUNTED_CONTENT {
            return None;
        }
        let doc = self.loader.doc;
        let objects = doc.dict_get(resources, "XObject").ok()?;
        let Some(objects) = objects.as_dict() else {
            return Some(0);
        };
        let mut lexer = Lexer::new(content);
        let (mut name, mut uses) = (None, 0u64);
        loop {
            match lexer.next_token().ok()? {
                Token::Eof => return Some(uses),
                Token::Name(last) => name = Some(last),
                Token::Keyword(b"Do") => {
                    let Some(key) = name.take().and_then(|n| objects.get(&*n)?.as_ref()) else {
                        continue;
                    };
                    if let Some(known) = found.get(&key) {
                        uses = uses.saturating_add(*known);
                        continue;
                    }
                    let object = doc.resolve(&PdfObj::Ref(key)).ok()?;
                    let PdfObj::Stream(stream) = &object else {
                        continue;
                    };
                    let dict = &stream.dict;
                    if !dict.contains_key("BBox") {
                        continue; // an image
                    }
                    if found.len() >= MAX_COUNTED_FORMS
                        || stream.data_len > MAX_COUNTED_CONTENT as u64
                    {
                        return None;
                    }
                    // Nothing, if it contains itself.
                    found.insert(key, 0);
                    let own = doc.dict_get(dict, "Resources").ok()?;
                    let own = own.as_dict().unwrap_or(resources);
                    let count = match self.loader.decode(stream) {
                        Ok(content) => self.uses_inside(&content, own, found, depth + 1),
                        Err(_) => None,
                    };
                    // What is long or damaged may be at the end of the chain, but not elsewhere.
                    let count = count.unwrap_or(0);
                    let count = count.saturating_add(u64::from(dict.contains_key("Group")));
                    found.insert(key, count);
                    uses = uses.saturating_add(count);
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
        let grid = (MAX_POINTS / area.area()).isqrt().clamp(2, GRID);
        let side = (TILE_POINTS.isqrt() / grid).max(1);
        let mut canvas = Canvas::transparent(area, self.budget.max_memory_bytes)?;
        let mut spent = 0;
        for y in (area.y0..area.y1).step_by(side) {
            for x in (area.x0..area.x1).step_by(side) {
                let tile = IRect::new(x, y, x + side as i32, y + side as i32).intersect(area);
                let left = MAX_POINT_WORK - used - spent;
                let share = MAX_POINT_WORK / area.area() as u64 * tile.area() as u64;
                let limit = left.min(MAX_TILE_WORK.saturating_add(share.saturating_mul(4)));
                let meter = Arc::new(WorkMeter::new(limit));
                let work = std::mem::replace(&mut self.work, meter);
                let done = self.paint_tile(ctx, key, form, &place, (tile, grid), &mut canvas);
                let meter = std::mem::replace(&mut self.work, work);
                spent += meter.used().min(limit);
                if done.is_err() || self.warnings.len() > warnings {
                    self.warnings.truncate(warnings);
                    self.work.charge(spent)?;
                    return Ok(false);
                }
            }
        }
        self.work.charge(spent)?;
        // The next time it may be better to copy it.
        let seen = self.group_uses.entry(key).or_default();
        seen.runs += 1;
        seen.work = seen.work.saturating_add(spent);
        self.paint_canvas(&ctx.gs, canvas, None, ctx.gs.fill_alpha)?;
        Ok(true)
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
        let resolution = Resolution::at_points(place.size, self.detail);
        let (level, canvas);
        let from = match resolution {
            Some(resolution) => {
                let known = self.group_texture(ctx, key, form, &place, &resolution)?;
                let Some(known) = known else {
                    return Ok(false);
                };
                level = known.texture.level(resolution.columns, resolution.rows);
                PointSource::Level(&level)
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

#[cfg(test)]
mod tests {
    use crate::{CodecStreamDecoder, render_page_with_warnings};
    use nova_core::Budget;
    use nova_parse::PdfDoc;
    use std::fmt::Write;
    use std::sync::Arc;

    /// Colour of the pixel in the middle of a page of 64 by 64, where the form 10 is painted. Forms
    /// are transparency groups on the square from 0 to 64 that can invoke the next one as `/F`.
    fn middle(forms: &[String]) -> [u8; 3] {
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
        add(4, "<< /Length 5 >>\nstream\n/F Do\nendstream".into());
        for (i, content) in forms.iter().enumerate() {
            let next = match i + 1 < forms.len() {
                true => format!("/XObject << /F {} 0 R >>", 11 + i),
                false => String::new(),
            };
            let body = format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 64 64] /Length {} \
                 /Group << /S /Transparency /I true >> \
                 /Resources << {next} /ExtGState << /D << /BM /Difference >> >> >> >>\n\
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
        let middle = (32 * 64 + 32) * 3;
        page.pixmap.rgb[middle..middle + 3].try_into().unwrap()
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
        // Each one covers the whole page a hundred times with the next one.
        let mut forms = vec!["/F Do ".repeat(100) + "/D gs /F Do"; 6];
        forms.push("1 0 0 rg 0 0 64 64 re f".into());
        // The difference of a colour with itself, after an even number of times.
        let color = middle(&forms);
        assert!(color == [0, 0, 0] || color == [255, 0, 0], "{color:?}");
    }
}
