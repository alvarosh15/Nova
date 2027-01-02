//! Text objects whose glyphs knock each other out (ISO 32000-1 §9.3.8, `/TK`).
//!
//! With text knockout, which is the default, all the glyphs between `BT` and `ET` are the elements of
//! a non-isolated knockout group that is composited as is: where two of them overlap only the last
//! one is seen, over what there was before the first one. That is the same as painting them one
//! after another if they are opaque, and that is how nearly all text is painted.
//!
//! Otherwise the strings wait in a [`TextObject`] until its end. Then only the glyphs that overlap
//! others painted in a different way need a group, as small as they allow. The ones painted alike are
//! filled together as a single path, whose area counts once.

use crate::dots::bounds_on;
use crate::interpreter::{Ctx, Renderer, is_fatal, painting};
use crate::op::Op;
use crate::pattern::Pattern;
use crate::raster::IRect;
use crate::state::{Clip, Color, GraphicsState};
use crate::tape::{Step, Tape};
use crate::text::{Font, Glyph, Outline, Type3Font};
use crate::transparency::{AlphaMeaning, GroupKind, Layer, Source};
use nova_color::BlendMode;
use nova_core::path::{FillRule, LineJoin, Path, PathVerb};
use nova_core::{Matrix, NovaResult, Rect};
use nova_parse::lexer::{is_regular, is_whitespace};
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

/// Segments of the glyphs that wait, and how many of them. A text object with more is painted in
/// several parts, each one over the previous ones.
const MAX_WAITING_VERBS: usize = 1 << 20;
const MAX_WAITING_GLYPHS: usize = 1 << 16;
/// Pairs of glyphs compared, for each one of them, to know which ones overlap.
const MAX_COMPARED: usize = 256;

/// Text object of a content stream, or the lack of one.
#[derive(Default)]
pub(crate) struct TextObject {
    is_open: bool,
    /// Value of `/TK` at the start. It cannot change until the end.
    knockout: bool,
    /// Whether strings wait for the end, because there may be some that is not opaque.
    waits: bool,
    /// Whether it depends on the operators that follow. Meanwhile strings wait.
    is_undecided: bool,
    shows: Vec<Show>,
    glyphs: usize,
    verbs: usize,
    /// Knockout group kept open across chunks when a translucent text object exceeds
    /// the in-memory waiting limits before `ET`.
    overflow: Option<OverflowGroup>,
}

struct OverflowGroup {
    layer: Layer,
    rect: IRect,
}

/// A string that waits.
struct Show {
    /// State before showing it.
    gs: Rc<GraphicsState>,
    glyphs: Vec<Glyph>,
}

impl TextObject {
    /// One that has started and only has opaque text.
    pub(crate) fn opaque(knockout: bool) -> Self {
        Self {
            is_open: true,
            knockout,
            ..Self::default()
        }
    }

    pub(crate) fn is_open(&self) -> bool {
        self.is_open
    }

    /// Whether the next strings may have to wait for the end of the object.
    pub(crate) fn waits(&self) -> bool {
        self.waits
    }

    #[inline]
    pub(crate) fn is_undecided(&self) -> bool {
        self.is_undecided
    }

    /// Tells whether something before its end may change how text is painted, besides its colour.
    pub(crate) fn decide(&mut self, may_change: bool) {
        self.is_undecided = false;
        self.waits = may_change || !self.shows.is_empty();
    }
}

/// Whether some operator from the start of `content` to the end of the text object may select a
/// graphics state or a pattern. It says yes if it does not find that end.
pub(crate) fn may_change(content: &[u8]) -> bool {
    let mut at = 0;
    // Whether the last token is a name.
    let mut named = false;
    while let Some(&first) = content.get(at) {
        let start = at;
        at += 1;
        match first {
            b if is_whitespace(b) => continue,
            b'%' => {
                while content.get(at).is_some_and(|b| !matches!(b, b'\n' | b'\r')) {
                    at += 1;
                }
                continue;
            }
            b'(' => {
                let mut depth = 1;
                while depth > 0 {
                    match content.get(at) {
                        None => return true,
                        Some(b'\\') => at += 1,
                        Some(b'(') => depth += 1,
                        Some(b')') => depth -= 1,
                        Some(_) => {}
                    }
                    at += 1;
                }
            }
            b'<' if content.get(at) == Some(&b'<') => at += 1,
            b'<' => {
                while content.get(at).is_some_and(|b| *b != b'>') {
                    at += 1;
                }
            }
            b if is_regular(b) || b == b'/' => {
                while content.get(at).is_some_and(|b| is_regular(*b)) {
                    at += 1;
                }
                match &content[start..at] {
                    b"ET" | b"BT" => return false,
                    // The data of an image may look like anything.
                    b"gs" | b"Q" | b"BI" => return true,
                    b"scn" | b"SCN" | b"sc" | b"SC" if named => return true,
                    _ => {}
                }
            }
            _ => {}
        }
        named = first == b'/';
    }
    true
}

/// The same for the steps of a tape after the first `from`.
pub(crate) fn steps_may_change(tape: &Tape, from: usize) -> bool {
    for step in &tape.steps[from..] {
        let Step::Operator {
            at,
            length,
            op,
            operands,
        } = step
        else {
            continue;
        };
        match op {
            Op::BeginText | Op::EndText => return false,
            Op::Restore => return true,
            Op::Color(_) => {
                let last = tape.args(operands).last();
                if last.is_some_and(|o| o.name().is_some()) {
                    return true;
                }
            }
            Op::Other if tape.name(*at, *length) == b"gs" => return true,
            _ => {}
        }
    }
    true
}

/// A glyph of a text object.
struct Element {
    /// State of its string.
    gs: Rc<GraphicsState>,
    shape: Shape,
    to_user: Matrix,
    /// Pixels where it should be, and all those where it may be.
    area: IRect,
    reach: IRect,
    /// Whether nothing is known about them, besides the clip.
    is_anywhere: bool,
    /// Whether a Type 3 glyph has at most one painting operator and cannot self-overlap.
    single_paint: bool,
    /// Whether most of its outline goes around in the positive direction.
    is_positive: bool,
}

enum Shape {
    Outline(Arc<Outline>),
    Type3(Glyph),
}

impl Element {
    /// Whether painting both as a single path is the same as knocking out the first one with the
    /// other.
    fn joins(&self, other: &Self) -> bool {
        let (Shape::Outline(_), Shape::Outline(_)) = (&self.shape, &other.shape) else {
            return false;
        };
        let (a, b) = (&*self.gs, &*other.gs);
        let how = painting(a.text.render_mode);
        if how != painting(b.text.render_mode) {
            return false;
        }
        let stroke = match how {
            // The interior of the second one goes over the stroke of the first one.
            (Some(_), true) => return false,
            (None, true) => true,
            // Windings in opposite directions would cancel out.
            _ if self.is_positive != other.is_positive => return false,
            _ => false,
        };
        // Where alpha is shape, what is below is only knocked out in part (§11.4.6).
        // A shading pattern's own ExtGState may also set alpha-is-shape.
        let pattern = if stroke { &a.stroke } else { &a.fill };
        let shading_gs = pattern
            .pattern
            .as_ref()
            .is_some_and(|p| matches!(&*p.pattern, Pattern::Shading(s) if s.ext_gstate.is_some()));
        !shading_gs && (!a.alpha_is_shape || a.is_opaque(true)) && a.paints_like(b, stroke)
    }
}

/// Twice the area enclosed by the points of a path, positive or negative.
fn turning(path: &Path) -> f64 {
    let (mut sum, mut start, mut last) = (0.0, None, None);
    let mut to = |p: nova_core::Point, starts: bool| {
        if starts {
            if let (Some(a), Some(b)) = (last, start) {
                sum += cross(a, b);
            }
            start = Some(p);
        } else if let Some(a) = last {
            sum += cross(a, p);
        }
        last = Some(p);
    };
    for verb in &path.verbs {
        match *verb {
            PathVerb::MoveTo(p) => to(p, true),
            PathVerb::LineTo(p) => to(p, false),
            PathVerb::CubicTo(a, b, c) => [a, b, c].into_iter().for_each(|p| to(p, false)),
            PathVerb::Close => {}
        }
    }
    if let (Some(a), Some(b)) = (last, start) {
        sum += cross(a, b);
    }
    sum
}

fn cross(a: nova_core::Point, b: nova_core::Point) -> f64 {
    a.x * b.y - a.y * b.x
}

/// Splits some areas in sets, so that none overlaps any of another set. They keep their order, and
/// each set goes where its first one does. When it takes too long there is only one set.
fn overlapping(areas: &[IRect]) -> Vec<Vec<usize>> {
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    let mut parents: Vec<usize> = (0..areas.len()).collect();
    let mut order = parents.clone();
    order.sort_by_key(|i| areas[*i].x0);
    let mut left = areas.len().saturating_mul(MAX_COMPARED);
    // Those that reach the column of the current one.
    let mut open: Vec<usize> = Vec::new();
    for i in order {
        let area = areas[i];
        open.retain(|j| areas[*j].x1 > area.x0);
        let Some(rest) = left.checked_sub(open.len()) else {
            return vec![(0..areas.len()).collect()];
        };
        left = rest;
        for &j in &open {
            if areas[j].y0 < area.y1 && area.y0 < areas[j].y1 {
                let (a, b) = (root(&mut parents, i), root(&mut parents, j));
                parents[a.max(b)] = a.min(b);
            }
        }
        open.push(i);
    }
    let mut sets: Vec<Vec<usize>> = Vec::new();
    let mut places = vec![0; areas.len()];
    for i in 0..areas.len() {
        // The root of each set is its first one.
        let first = root(&mut parents, i);
        if first == i {
            places[i] = sets.len();
            sets.push(vec![i]);
        } else {
            sets[places[first]].push(i);
        }
    }
    sets
}

impl Renderer<'_> {
    /// Starts a text object.
    pub(crate) fn begin_text(&mut self, ctx: &mut Ctx) -> NovaResult<()> {
        self.paint_text(ctx)?;
        ctx.text = TextObject::opaque(ctx.gs.text_knockout);
        if ctx.gs.text_knockout && !self.layer.is_knockout() {
            let waits = self.shows_through(ctx);
            let is_undecided = !waits && self.loader.may_show_through(&ctx.resources);
            ctx.text.waits = waits || is_undecided;
            ctx.text.is_undecided = is_undecided;
        }
        Ok(())
    }

    /// Whether something painted with the current state may let see what is below.
    fn shows_through(&self, ctx: &Ctx) -> bool {
        let gs = &*ctx.gs;
        let has_translucent_pattern = |color: &Color| match &color.pattern {
            None => false,
            Some(paint) => match &*paint.pattern {
                Pattern::Tiling(tiling) => {
                    let resources = tiling.resources.as_ref().unwrap_or(&ctx.resources);
                    self.loader.may_show_through(resources)
                }
                Pattern::Shading(shading) => shading.ext_gstate.is_some(),
            },
        };
        !gs.is_opaque(true)
            || has_translucent_pattern(&gs.fill)
            || has_translucent_pattern(&gs.stroke)
    }

    /// Whether the glyphs shown next have to wait for the ones that may knock them out.
    #[inline]
    pub(crate) fn text_waits(&self, ctx: &mut Ctx) -> bool {
        let knockout = match ctx.text.is_open {
            true => ctx.text.knockout,
            false => ctx.gs.text_knockout,
        };
        // In a knockout group they do it anyway.
        if !knockout || self.layer.is_knockout() {
            return false;
        }
        if ctx.text.waits {
            return true;
        }
        let waits = self.shows_through(ctx);
        ctx.text.waits = waits && ctx.text.is_open;
        waits
    }

    /// Shows glyphs that will be painted at the end of the text object. They are added to the clip
    /// now, if they have to.
    pub(crate) fn keep_glyphs(
        &mut self,
        ctx: &mut Ctx,
        font: &Font,
        glyphs: &[Glyph],
    ) -> NovaResult<()> {
        const MAX_WAITING_SHOWS: usize = 4_096;
        let is_seen = match font {
            Font::Outline(_) => painting(ctx.gs.text.render_mode) != (None, false),
            // Mode 3 is the only rendering mode that affects Type 3 glyphs (§9.3.6).
            Font::Type3(_) => ctx.gs.text.render_mode != 3,
        };
        let keep = is_seen && ctx.hidden == 0 && !glyphs.is_empty();
        let mut rest = glyphs;
        while !rest.is_empty() {
            let room = MAX_WAITING_GLYPHS.saturating_sub(ctx.text.glyphs).max(1);
            let take = if keep {
                rest.len().min(room)
            } else {
                rest.len()
            };
            let (chunk, tail) = rest.split_at(take);
            rest = tail;

            let gs = keep.then(|| ctx.gs.share());
            let mut verbs: usize = gs
                .as_ref()
                .map_or(0, |s| s.stroke_style.dash_array.len().saturating_mul(2));
            let result = self.place_glyphs(ctx, chunk, |r, ctx, glyph, to_user| {
                if let Font::Outline(font) = font
                    && let Some(outline) = font.outline(glyph, &r.budget)?
                {
                    verbs = verbs.saturating_add(outline.path.verbs.len());
                    if ctx.gs.text.render_mode >= 4 {
                        r.clip_outline(ctx, &outline.path.transform(to_user))?;
                    }
                }
                Ok(())
            });
            if result.as_ref().is_err_and(is_fatal) {
                return result;
            }
            if let Some(gs) = gs {
                let glyphs = chunk.to_vec();
                ctx.text.glyphs = ctx.text.glyphs.saturating_add(glyphs.len());
                ctx.text.verbs = ctx.text.verbs.saturating_add(verbs);
                ctx.text.shows.push(Show { gs, glyphs });
            }
            if ctx.text.glyphs >= MAX_WAITING_GLYPHS
                || ctx.text.verbs >= MAX_WAITING_VERBS
                || ctx.text.shows.len() >= MAX_WAITING_SHOWS
            {
                if ctx.text.is_open {
                    self.flush_text_chunk(ctx)?;
                } else {
                    self.paint_text(ctx)?;
                }
            }
            result?;
        }
        Ok(())
    }

    /// Flushes waiting shows into a persistent knockout group for an overflowing text object,
    /// preserving §9.3.8 knockout semantics across chunk boundaries without unbounded RAM.
    fn flush_text_chunk(&mut self, ctx: &mut Ctx) -> NovaResult<()> {
        let shows = std::mem::take(&mut ctx.text.shows);
        (ctx.text.glyphs, ctx.text.verbs) = (0, 0);
        if shows.is_empty() {
            return Ok(());
        }
        let current = ctx.gs.share();
        let hidden = std::mem::take(&mut ctx.hidden);
        if ctx.text.overflow.is_none()
            && !ctx.text.is_undecided
            && !self.loader.may_show_through(&ctx.resources)
        {
            let is_opaque = shows.iter().all(|show| {
                ctx.gs.replace(Rc::clone(&show.gs));
                !self.shows_through(ctx)
            });
            if is_opaque {
                let result = self.show_again(ctx, shows);
                ctx.gs.replace(current);
                ctx.hidden = hidden;
                return result;
            }
        }
        let overflow = match ctx.text.overflow.take() {
            Some(existing) => existing,
            None => {
                let rect = self.layer.rect();
                let kind = GroupKind {
                    isolated: false,
                    knockout: true,
                };
                match self.nested_layer(rect, kind) {
                    Ok(layer) => OverflowGroup { layer, rect },
                    Err(e) => {
                        ctx.gs.replace(current);
                        ctx.hidden = hidden;
                        return Err(e);
                    }
                }
            }
        };
        let layer_res = self.on_layer(overflow.layer, |r| r.paint_overflow_chunk(ctx, &shows));
        ctx.gs.replace(current);
        ctx.hidden = hidden;
        let layer = layer_res?;
        ctx.text.overflow = Some(OverflowGroup {
            layer,
            rect: overflow.rect,
        });
        Ok(())
    }

    /// Paints one chunk of waiting shows into the already-knockout overflow layer.
    fn paint_overflow_chunk(&mut self, ctx: &mut Ctx, shows: &[Show]) -> NovaResult<()> {
        let mut elements = Vec::new();
        for show in shows {
            if let Some(font) = &show.gs.text.font {
                self.add_elements(ctx, show, font, &mut elements)?;
            }
        }
        let refs: Vec<&Element> = elements.iter().collect();
        refs.chunk_by(|a, b| a.joins(b))
            .try_for_each(|run| self.paint_run(ctx, run))
    }

    /// Paints the glyphs that are waiting. It has to be done before painting anything else.
    #[inline]
    pub(crate) fn paint_text(&mut self, ctx: &mut Ctx) -> NovaResult<()> {
        match (ctx.text.shows.is_empty(), ctx.text.overflow.is_none()) {
            (true, true) => Ok(()),
            _ => self.paint_waiting(ctx),
        }
    }

    fn paint_waiting(&mut self, ctx: &mut Ctx) -> NovaResult<()> {
        let shows = std::mem::take(&mut ctx.text.shows);
        let overflow = ctx.text.overflow.take();
        (ctx.text.glyphs, ctx.text.verbs) = (0, 0);
        // It is the state of each string what matters.
        let current = ctx.gs.share();
        let hidden = std::mem::take(&mut ctx.hidden);
        let result = if let Some(overflow) = overflow {
            let layer_res = if shows.is_empty() {
                Ok(overflow.layer)
            } else {
                self.on_layer(overflow.layer, |r| r.paint_overflow_chunk(ctx, &shows))
            };
            layer_res.and_then(|layer| {
                let plain = GraphicsState::new(Matrix::IDENTITY, Clip::rect(overflow.rect));
                if layer.is_cmyk() && self.layer.is_cmyk() {
                    self.work.charge(layer.rect().area() as u64 * 3)?;
                    let (cmyk_buf, src_rect, painted, shape) = layer.finish_cmyk();
                    if cmyk_buf.is_empty() || painted.is_empty() {
                        return Ok(());
                    }
                    let meaning = shape
                        .as_ref()
                        .map_or(AlphaMeaning::Shape, AlphaMeaning::Both);
                    let source = Source::RasterCmyk(&cmyk_buf, src_rect, painted, meaning);
                    return self.composite(&plain, source, None, 1.0);
                }
                let (canvas, shape) = self.finish(layer)?;
                match &shape {
                    None => self.paint_canvas(&plain, canvas, None, 1.0),
                    Some(shape) => {
                        let source = Source::Raster(&canvas, AlphaMeaning::Both(shape));
                        self.composite(&plain, source, None, 1.0)
                    }
                }
            })
        } else {
            let is_opaque = shows.iter().all(|show| {
                ctx.gs.replace(Rc::clone(&show.gs));
                !self.shows_through(ctx)
            });
            match is_opaque {
                true => self.show_again(ctx, shows),
                false => self.knock_out(ctx, &shows),
            }
        };
        ctx.gs.replace(current);
        ctx.hidden = hidden;
        result
    }

    /// Paints strings one after another, exactly as if they had not waited.
    fn show_again(&mut self, ctx: &mut Ctx, shows: Vec<Show>) -> NovaResult<()> {
        for Show { gs, glyphs } in shows {
            let Some(font) = gs.text.font.clone() else {
                continue;
            };
            ctx.gs.replace(gs);
            let result = self.show_glyphs(ctx, &font, &glyphs, true);
            self.report(b"Tj", result)?;
        }
        Ok(())
    }

    /// Paints strings as a knockout group.
    fn knock_out(&mut self, ctx: &mut Ctx, shows: &[Show]) -> NovaResult<()> {
        let mut elements = Vec::new();
        // Those of each string, and their area.
        let mut strings = Vec::with_capacity(shows.len());
        for show in shows {
            let from = elements.len();
            if let Some(font) = &show.gs.text.font {
                self.add_elements(ctx, show, font, &mut elements)?;
            }
            let area = |all: IRect, element: &Element| all.union(element.area);
            let area = elements[from..].iter().fold(IRect::EMPTY, area);
            strings.push((from..elements.len(), area));
        }
        if elements.windows(2).all(|pair| pair[0].joins(&pair[1])) {
            // Several paths take less time than a very long one.
            let areas: Vec<IRect> = strings.iter().map(|(_, area)| *area).collect();
            for set in overlapping(&areas) {
                let set = set
                    .into_iter()
                    .flat_map(|i| &elements[strings[i].0.clone()]);
                self.paint_run(ctx, &set.collect::<Vec<_>>())?;
            }
            return Ok(());
        }
        let areas: Vec<IRect> = elements.iter().map(|e| e.area).collect();
        for set in overlapping(&areas) {
            let set: Vec<&Element> = set.into_iter().map(|i| &elements[i]).collect();
            if set.windows(2).all(|pair| pair[0].joins(pair[1])) {
                self.paint_run(ctx, &set)?;
                continue;
            }
            let rect = set
                .iter()
                .fold(IRect::EMPTY, |all, element| all.union(element.reach));
            let kind = GroupKind {
                // What is below does not change the result of the normal mode.
                isolated: !set.iter().any(|e| self.may_blend(ctx, e)),
                knockout: true,
            };
            let layer = self.nested_layer(rect, kind)?;
            let plain = GraphicsState::new(Matrix::IDENTITY, Clip::rect(rect));
            self.paint_group(&plain, layer, None, 1.0, |r| {
                set.chunk_by(|a, b| a.joins(b))
                    .try_for_each(|run| r.paint_run(ctx, run))
            })?;
        }
        Ok(())
    }

    /// Whether a glyph may see what is below because of its blend mode or those of its contents.
    fn may_blend(&self, ctx: &Ctx, element: &Element) -> bool {
        let gs = &*element.gs;
        let may_blend = |font: &Font| match font {
            Font::Type3(font) => {
                let resources = font.resources.as_ref().unwrap_or(&ctx.resources);
                self.loader.may_blend(resources)
            }
            Font::Outline(_) => false,
        };
        gs.blend_mode != BlendMode::Normal
            || gs.fill.pattern.is_some()
            || gs.stroke.pattern.is_some()
            || gs.text.font.as_deref().is_some_and(may_blend)
    }

    /// Finds the glyphs of a string that may be seen.
    fn add_elements(
        &mut self,
        ctx: &mut Ctx,
        show: &Show,
        font: &Font,
        out: &mut Vec<Element>,
    ) -> NovaResult<()> {
        let gs = &show.gs;
        ctx.gs.replace(Rc::clone(gs));
        let whole = gs.clip.bounds.intersect(self.layer.rect());
        let is_single = ctx.tiles.is_single();
        let (_, stroke) = painting(gs.text.render_mode);
        let margin = if stroke { self.stroke_reach(gs) } else { 0.0 };
        let result = self.place_glyphs(ctx, &show.glyphs, |r, _, glyph, to_user| {
            let to_device = to_user.concat(gs.ctm);
            let mut is_positive = true;
            let mut single_paint = false;
            // Where the glyph is, and how far from there it may have marks.
            let (shape, bounds) = match font {
                Font::Outline(font) => {
                    let Some(outline) = font.outline(glyph, &r.budget)? else {
                        return Ok(());
                    };
                    let bounds = grown(bounds_on(to_device, outline.bounds), margin, margin);
                    let det = to_user.a * to_user.d - to_user.b * to_user.c;
                    is_positive = turning(&outline.path) * det >= 0.0;
                    (Shape::Outline(outline), Some((bounds, bounds)))
                }
                Font::Type3(font) => {
                    let analyzed = match font.cached_bounds(glyph) {
                        Some(cached) => cached,
                        None => {
                            let Some(procedure) = font.procedure(&r.loader, glyph)? else {
                                return Ok(());
                            };
                            r.work.charge(procedure.content.len() as u64)?;
                            font.glyph_bounds(glyph, &procedure)
                        }
                    };
                    let to_device = font.matrix.concat(to_device);
                    single_paint = analyzed.single_paint;
                    if analyzed.exact && analyzed.rect.is_none() {
                        // Procedure produces no marks.
                        return Ok(());
                    }
                    let bounds = analyzed.rect.map(|declared| {
                        let b = bounds_on(to_device, declared);
                        if analyzed.exact {
                            (b, grown(b, 1.0, 1.0))
                        } else {
                            // Many declared `/FontBBox` values are not exact.
                            (b, grown(b, b.x1 - b.x0 + 1.0, b.y1 - b.y0 + 1.0))
                        }
                    });
                    (Shape::Type3(glyph), bounds)
                }
            };
            // There may be more copies of what is painted in the cells of a pattern.
            let pixels = |r: Rect| IRect::covering(r).intersect(whole);
            let (area, reach) = match bounds {
                Some((area, reach)) if is_single => (pixels(area), pixels(reach)),
                Some((area, _)) => (IRect::covering(area), whole),
                None => (whole, whole),
            };
            let is_anywhere = bounds.is_none();
            if !reach.is_empty() {
                out.push(Element {
                    gs: Rc::clone(gs),
                    shape,
                    to_user,
                    area,
                    reach,
                    is_anywhere,
                    single_paint,
                    is_positive,
                });
            }
            Ok(())
        });
        self.report(b"Tj", result)
    }

    /// Distance in pixels from a path that its stroke may reach.
    fn stroke_reach(&self, gs: &GraphicsState) -> f64 {
        let style = self.line_style(gs);
        let corner = match style.line_join {
            LineJoin::Miter => style.miter_limit.max(1.5),
            // A square cap reaches as far as its diagonal.
            _ => 1.5,
        };
        (style.line_width / 2.0 * crate::stroke::stretch(gs.ctm) * corner).max(1.0)
    }

    /// Paints some glyphs that join, or only one.
    fn paint_run(&mut self, ctx: &mut Ctx, run: &[&Element]) -> NovaResult<()> {
        let Some(first) = run.first() else {
            return Ok(());
        };
        ctx.gs.replace(Rc::clone(&first.gs));
        let result = match &first.shape {
            Shape::Type3(glyph) => match first.gs.text.font.as_deref() {
                Some(Font::Type3(font)) => self.paint_type3(ctx, font, *glyph, first),
                _ => Ok(()),
            },
            Shape::Outline(_) => {
                let total_verbs: usize = run
                    .iter()
                    .filter_map(|e| match &e.shape {
                        Shape::Outline(outline) => Some(outline.path.verbs.len()),
                        Shape::Type3(_) => None,
                    })
                    .sum();
                self.work.charge(total_verbs as u64)?;
                let (fill, stroke) = painting(first.gs.text.render_mode);
                let dedup = fill == Some(FillRule::NonZero) || (fill.is_none() && stroke);
                let mut seen = dedup.then(|| HashSet::with_capacity(run.len().min(64)));
                let mut path = Path::new();
                if !dedup {
                    path.verbs.reserve(total_verbs);
                }
                for element in run {
                    if let Shape::Outline(outline) = &element.shape {
                        if let Some(seen) = &mut seen {
                            let m = element.to_user;
                            let key = (
                                Arc::as_ptr(outline) as usize,
                                [m.a, m.b, m.c, m.d, m.e, m.f].map(f64::to_bits),
                            );
                            if !seen.insert(key) {
                                continue;
                            }
                        }
                        let placed = outline.path.transform(element.to_user);
                        path.verbs.extend(placed.verbs);
                    }
                }
                self.paint_shape(ctx, &path.verbs, fill, stroke)
            }
        };
        self.report(b"Tj", result)
    }

    /// Paints a glyph that is made of other objects. Among those that knock each other out, all of
    /// them are a single element. If the glyph does not say where it is, that would take a group as
    /// large as the page for each one: its objects are elements then, which only changes the result
    /// where they overlap and are not opaque.
    fn paint_type3(
        &mut self,
        ctx: &mut Ctx,
        font: &Type3Font,
        glyph: Glyph,
        element: &Element,
    ) -> NovaResult<()> {
        if !self.layer.is_knockout() || element.is_anywhere || element.single_paint {
            return self.show_type3(ctx, font, glyph, element.to_user);
        }
        let kind = GroupKind {
            isolated: !self.may_blend(ctx, element),
            knockout: false,
        };
        let layer = self.nested_layer(element.reach, kind)?;
        let plain = GraphicsState::new(Matrix::IDENTITY, Clip::rect(element.reach));
        self.paint_group(&plain, layer, None, 1.0, |r| {
            r.show_type3(ctx, font, glyph, element.to_user)
        })
    }
}

fn grown(r: Rect, x: f64, y: f64) -> Rect {
    Rect {
        x0: r.x0 - x,
        y0: r.y0 - y,
        x1: r.x1 + x,
        y1: r.y1 + y,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_may_change_before_the_end_of_the_text() {
        for (content, expected) in [
            ("/F 9 Tf (a) Tj ET /G gs", false),
            ("[(a) -3 (b)] TJ BT /G gs", false),
            ("(a) Tj /G gs (b) Tj ET", true),
            ("q (a) Tj Q ET", true),
            ("/P scn (a) Tj ET", true),
            ("0.5 0 0 /P SCN ET", true),
            ("0.5 0 0 scn (a) Tj ET", false),
            // Not inside of strings, names or comments.
            (
                "(a \\) gs \\( (Q) gs) Tj <41 42>Tj/gs 1 Tf % gs\n ET",
                false,
            ),
            ("(ET ) Tj /G gs ET", true),
            ("/T <</A(gs)/B<41>>> BDC (a) Tj EMC ET", false),
            ("% ET\r/G gs", true),
            // There may be anything after what is known.
            ("(a) Tj", true),
            ("(a", true),
            ("(a\\", true),
            ("<41", true),
            ("BI ID ET", true),
            ("", true),
        ] {
            assert_eq!(may_change(content.as_bytes()), expected, "{content}");
        }
    }

    #[test]
    fn only_areas_that_overlap_are_together() {
        let areas = [
            IRect::new(0, 0, 10, 10),
            IRect::new(30, 0, 40, 10),
            IRect::new(9, 9, 20, 20),
            // They only touch the others.
            IRect::new(10, 0, 20, 9),
            IRect::new(40, 0, 50, 10),
            IRect::new(19, 5, 31, 9),
            IRect::new(60, 0, 70, 10),
        ];
        let expected = [vec![0, 2], vec![1, 3, 5], vec![4], vec![6]];
        assert_eq!(overlapping(&areas), expected);
        assert!(overlapping(&[]).is_empty());
        // Too many to compare all of them.
        let crowd = vec![IRect::new(0, 0, 5, 5); 4 * MAX_COMPARED];
        assert_eq!(overlapping(&crowd).len(), 1);
    }

    #[test]
    fn direction_of_outlines() {
        let mut path = Path::new();
        path.push_rect(1.0, 1.0, 4.0, 4.0);
        assert_eq!(turning(&path), 32.0);
        let mirrored = path.transform(Matrix::new(-1.0, 0.0, 0.0, 1.0, 0.0, 0.0));
        assert_eq!(turning(&mirrored), -32.0);
        // A hole does not change it.
        path.move_to(2.0, 2.0);
        path.line_to(2.0, 3.0);
        path.line_to(3.0, 3.0);
        path.line_to(3.0, 2.0);
        assert_eq!(turning(&path), 30.0);
    }
}
