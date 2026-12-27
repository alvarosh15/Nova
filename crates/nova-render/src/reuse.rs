//! Transparency groups that are painted many times (ISO 32000-1 §8.10 and §11.6.6).
//!
//! A form may invoke others several times, so a few nested ones take a time that grows without
//! limit. When running a group again costs much more than copying it, it is drawn once on a
//! [`Texture`], with copies of the groups inside, and composited from there as many times as needed.
//!
//! Lines without width are one pixel wide wherever they are painted (§8.4.3.2), so what has any of
//! them, at any depth, is not a smaller copy of anything. It always runs.

use crate::interpreter::{Ctx, Form, Renderer};
use crate::pattern::{corners, extent, polygon};
use crate::raster::{IRect, Winding, rasterize_mask};
use crate::state::{Clip, GraphicsState};
use crate::texture::{Placement, Resolution, Texture, draw, is_flat, size_on_device, to_unit};
use crate::transparency::GroupKind;
use nova_core::path::FillRule;
use nova_core::{Matrix, NovaResult, Point, Rect};
use nova_parse::ObjRef;
use std::rc::Rc;

/// Work units that a group has to take in a page before it is worth drawing it apart.
const MIN_WORK: u64 = 1 << 21;
/// How many times more expensive than a copy has to be running the group.
const MIN_GAIN: u64 = 8;
/// Work units for each copy, apart from those for its pixels.
const COPY_COST: u64 = 2048;
/// Texels that every pixel of a copy must have, per side, for it to be as sharp as the original.
const MIN_TEXELS: f64 = 2.0;

/// What it has taken to paint a group in this page.
#[derive(Default)]
pub(crate) struct GroupUse {
    runs: u64,
    work: u64,
    /// Whether it has painted lines without width, itself or something that it invokes.
    has_hairlines: bool,
}

/// What the texture of a group depends on, besides the state that it inherits.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct GroupKey {
    form: ObjRef,
    size: (usize, usize),
    /// Texels per pixel of the page, bit by bit.
    detail: u64,
}

/// Group drawn apart.
#[derive(Clone)]
pub(crate) struct GroupTexture {
    texture: Rc<Texture>,
    /// State that its content started with.
    from: Rc<GraphicsState>,
}

/// A copy of a group to be painted.
struct Copy {
    bbox: Rect,
    /// Form space to device space.
    matrix: Matrix,
    kind: GroupKind,
    from_device: Matrix,
    resolution: Resolution,
    area: IRect,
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
        if let Some(copy) = self.group_copy(ctx, key, form)
            && let Some(known) = self.group_texture(ctx, key, form, &copy)?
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
        let from_device = to_unit(matrix, bbox)?;
        let quad = corners(bbox).map(|p| matrix.transform_point(p));
        let area = IRect::covering(extent(&quad))
            .intersect(gs.clip.bounds)
            .intersect(self.layer.rect());
        let size = size_on_device(matrix, (bbox.width(), bbox.height()));
        let resolution = Resolution::new(size, self.detail);
        let flat = is_flat(size, self.detail);
        let sharp = |texels: usize, size: f64| texels as f64 >= size / self.detail * MIN_TEXELS;
        let is_sharp = sharp(resolution.columns, size.0) && sharp(resolution.rows, size.1);
        if !flat && !is_sharp {
            return None;
        }
        let cost = resolution.work(area).saturating_add(COPY_COST);
        (seen.work / seen.runs.max(1) >= cost.saturating_mul(MIN_GAIN)).then_some(Copy {
            bbox,
            matrix,
            kind,
            from_device,
            resolution,
            area,
            flat,
        })
    }

    /// Texture of a group, unless what it inherits now is different from what it was drawn with.
    fn group_texture(
        &mut self,
        ctx: &Ctx,
        key: ObjRef,
        form: &Form,
        copy: &Copy,
    ) -> NovaResult<Option<GroupTexture>> {
        let resolution = &copy.resolution;
        let place = GroupKey {
            form: key,
            size: (resolution.width, resolution.height),
            detail: resolution.detail.to_bits(),
        };
        if let Some(known) = self.groups.get(&place) {
            return Ok(known.from.leads_to_same_group(&ctx.gs).then_some(known));
        }
        let (surface, bbox) = (resolution.surface(), copy.bbox);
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
            ..copy.kind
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
        let weight = known.texture.byte_size();
        self.groups.insert(place, known.clone(), weight);
        Ok(Some(known))
    }

    /// Composites a copy of a group with the current state.
    fn paint_copy(&mut self, ctx: &Ctx, texture: &Texture, copy: &Copy) -> NovaResult<()> {
        let (gs, area) = (&*ctx.gs, copy.area);
        self.work.charge(COPY_COST)?;
        if area.is_empty() {
            return Ok(());
        }
        let max = self.budget.max_memory_bytes;
        if copy.flat {
            let quad = corners(copy.bbox).map(|p| copy.matrix.transform_point(p));
            let (path, origin) = (polygon(&quad), [Point::new(0.0, 0.0)]);
            let rule = Winding::Fill(FillRule::NonZero);
            let mask = rasterize_mask(&path, &origin, rule, area, &self.budget)?;
            return self.paint_average(ctx, texture, mask, gs.fill_alpha);
        }
        let place = Placement {
            from_device: copy.from_device,
            repeats: false,
            resolution: copy.resolution,
        };
        let canvas = draw(texture, &place, area, None, max, &self.work)?;
        self.paint_canvas(gs, canvas, None, gs.fill_alpha)
    }
}
