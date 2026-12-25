//! Content stream interpreter (ISO 32000-1 §7.8.2 and Annex A).
//!
//! Errors in one object of the page skip that object and leave a warning. Exceeding a limit of the
//! [`Budget`] or failing to read the file abort the page: its result would not be reliable.

use crate::dash::Dashes;
use crate::image::{Image, ImageData};
use crate::ocg::OptionalContent;
use crate::pattern::{Tiles, corners, extent, polygon};
use crate::raster::{CoverageMask, FLATNESS, IRect, Winding, rasterize_mask};
use crate::resources::{ExtGState, ResourceLoader, Resources, WeightedCache, device_space};
use crate::shading::render_shading;
use crate::state::{Clip, Color, GraphicsState, PatternPaint, SoftMask, StateStack};
use crate::text::{Font, Glyph, Outline, Type3Font};
use crate::transparency::{AlphaMeaning, Compositing, GroupKind, Layer, SoftMaskValues, Source};
use crate::work::{OPERATOR_COST, WorkMeter};
use nova_color::ColorSpace;
use nova_core::path::{
    FillRule, LineCap, LineJoin, Path, PathVerb, Polyline, StrokeStyle, expand_stroke, flatten_path,
};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_parse::lexer::{is_regular, is_whitespace};
use nova_parse::{
    Lexer, ObjRef, PageInfo, PdfDict, PdfDoc, PdfObj, PdfStream, RefMode, Token, parse_object_from,
};
use std::rc::Rc;
use std::sync::Arc;

/// Work units charged for each content stream that starts to run.
const STREAM_COST: u64 = 2048;
/// Operands kept for an operator. None takes more than 33.
const MAX_OPERANDS: usize = 1024;
/// Limit of segments of one path, about 2 GB.
const MAX_PATH_VERBS: usize = 1 << 25;
/// Segments of the glyphs of one string that are filled together.
const MAX_TEXT_VERBS: usize = 1 << 20;
const FORM_CACHE_BYTES: usize = 256 << 20;
const IMAGE_CACHE_BYTES: usize = 512 << 20;
/// Soft masks kept, each one the size of the page.
const MAX_CACHED_MASKS: usize = 8;
const MAX_WARNINGS: usize = 100;
/// Dashes of one stroke.
const MAX_DASHES: usize = 2_000_000;
/// Positions tried when looking for the end of an inline image by decoding its data.
const MAX_INLINE_ATTEMPTS: usize = 16;

fn bad(message: impl Into<String>) -> NovaError {
    NovaError::Render(message.into())
}

/// Whether an error invalidates the whole page instead of a single object.
pub(crate) fn is_fatal(e: &NovaError) -> bool {
    matches!(e, NovaError::LimitExceeded(_) | NovaError::Io(_))
}

/// State of one content stream while it runs.
pub(crate) struct Ctx {
    pub(crate) gs: StateStack,
    pub(crate) resources: Rc<Resources>,
    /// Matrix at the start of the stream, which pattern matrices are relative to (§8.7.3.1).
    base: Matrix,
    pub(crate) tiles: Tiles,
    /// Set in uncoloured patterns and glyphs, whose colour operators are ignored (§8.7.3.3).
    pub(crate) color_locked: bool,
    /// Whether this is the description of a Type 3 glyph.
    is_glyph: bool,
    /// Current path, in the user space of the current matrix.
    path: Path,
    /// `W` or `W*` seen since the last path-painting operator.
    pending_clip: Option<FillRule>,
    /// Open marked-content sequences, and whether each one hides its content.
    marked: Vec<bool>,
    hidden: usize,
    /// Glyphs added to the clipping path since `BT`, in device space.
    text_clip: Option<Path>,
    /// Depth of `BX`.
    compatibility: usize,
}

impl Ctx {
    pub(crate) fn new(gs: GraphicsState, resources: Rc<Resources>, tiles: Tiles) -> Self {
        Self {
            base: gs.ctm,
            gs: StateStack::new(gs),
            resources,
            tiles,
            color_locked: false,
            is_glyph: false,
            path: Path::new(),
            pending_clip: None,
            marked: Vec::new(),
            hidden: 0,
            text_clip: None,
            compatibility: 0,
        }
    }

    /// Context of a stream invoked from this one.
    fn nested(&self, gs: GraphicsState, resources: Option<&Rc<Resources>>) -> Self {
        let resources = Rc::clone(resources.unwrap_or(&self.resources));
        let mut ctx = Self::new(gs, resources, self.tiles.clone());
        ctx.color_locked = self.color_locked;
        ctx
    }

    /// Keeps the points of the path where they are after the matrix changes from `old`.
    fn keep_path_in_place(&mut self, old: Matrix) {
        if !self.path.is_empty()
            && old != self.gs.ctm
            && let Some(inverse) = self.gs.ctm.invert()
        {
            self.path = self.path.transform(old.concat(inverse));
        }
    }
}

/// Form XObject (Table 95) ready to run.
struct Form {
    matrix: Matrix,
    bbox: Option<Rect>,
    group: Option<GroupKind>,
    resources: Option<Rc<Resources>>,
    content: Vec<u8>,
}

/// Soft mask already rendered, with what it depends on.
struct CachedMask {
    mask: Rc<SoftMask>,
    device: IRect,
}

/// Everything shared by the content streams of a page.
pub(crate) struct Renderer<'a> {
    pub(crate) loader: ResourceLoader<'a>,
    pub(crate) budget: Budget,
    pub(crate) work: WorkMeter,
    /// Surface being painted: the page or the innermost group.
    pub(crate) layer: Layer,
    /// Whole area of the device, which soft masks are rendered for.
    pub(crate) device: IRect,
    pub(crate) warnings: Vec<String>,
    optional_content: OptionalContent,
    layer_bytes: usize,
    /// Streams being run, from the outermost one, to detect recursion.
    active: Vec<ObjRef>,
    depth: usize,
    forms: WeightedCache<ObjRef, Rc<Form>>,
    images: WeightedCache<ObjRef, Rc<Image>>,
    masks: Vec<CachedMask>,
}

fn translated(m: Matrix, by: Point) -> Matrix {
    Matrix {
        e: m.e + by.x,
        f: m.f + by.y,
        ..m
    }
}

fn unit_square(m: Matrix) -> [Point; 4] {
    corners(Rect::new(0.0, 0.0, 1.0, 1.0)).map(|p| m.transform_point(p))
}

/// The last `N` operands, which must be numbers.
fn numbers<const N: usize>(operands: &[PdfObj]) -> NovaResult<[f64; N]> {
    let missing = || bad(format!("operator needs {N} numbers"));
    let first = operands.len().checked_sub(N).ok_or_else(missing)?;
    let mut out = [0.0; N];
    for (o, v) in out.iter_mut().zip(&operands[first..]) {
        *o = v.as_f64().filter(|v| v.is_finite()).ok_or_else(missing)?;
    }
    Ok(out)
}

fn name(operands: &[PdfObj]) -> NovaResult<&[u8]> {
    let name = operands.last().and_then(PdfObj::as_name);
    name.ok_or_else(|| bad("operator needs a name"))
}

fn string(operands: &[PdfObj]) -> NovaResult<&[u8]> {
    let string = operands.last().and_then(PdfObj::as_str_bytes);
    string.ok_or_else(|| bad("operator needs a string"))
}

impl<'a> Renderer<'a> {
    pub(crate) fn new(doc: &'a PdfDoc, device: IRect) -> NovaResult<Self> {
        let budget = *doc.budget();
        Ok(Self {
            loader: ResourceLoader::new(doc, budget),
            layer: Layer::isolated(device, &budget)?,
            work: WorkMeter::default(),
            device,
            warnings: Vec::new(),
            optional_content: OptionalContent::from_catalog(doc),
            layer_bytes: 0,
            active: Vec::new(),
            depth: 0,
            forms: WeightedCache::new(FORM_CACHE_BYTES),
            images: WeightedCache::new(IMAGE_CACHE_BYTES),
            masks: Vec::new(),
            budget,
        })
    }

    pub(crate) fn warn(&mut self, message: impl Into<String>) {
        if self.warnings.len() < MAX_WARNINGS {
            self.warnings.push(message.into());
        }
    }

    /// Turns an error into a warning unless it is fatal.
    fn tolerate(&mut self, result: NovaResult<()>) -> NovaResult<()> {
        match result {
            Err(e) if !is_fatal(&e) => {
                self.warn(e.to_string());
                Ok(())
            }
            other => other,
        }
    }

    // ---- Page ---------------------------------------------------------------------------------

    /// Paints the content of a page and its annotations. `ctm` maps default user space to pixels.
    pub(crate) fn page(&mut self, page: &PageInfo, ctm: Matrix) -> NovaResult<()> {
        let content = self.page_content(page)?;
        let group = self.loader.doc.dict_get(&page.page_dict, "Group")?;
        let knockout = group.as_dict().and_then(|g| self.loader.boolean(g, "K"));
        let gs = GraphicsState::new(ctm, Clip::rect(self.device));
        let resources = Rc::new(Resources::new(page.resources.clone()));
        let mut ctx = Ctx::new(gs, resources, Tiles::single());
        if knockout == Some(true) {
            let kind = GroupKind {
                isolated: true,
                knockout: true,
            };
            let layer = self.layer.nested(self.device, kind, &self.budget)?;
            let gs = (*ctx.gs).clone();
            let (canvas, shape) =
                self.in_layer(layer, |r| r.run_nested(None, &mut ctx, &content))?;
            let meaning = shape
                .as_ref()
                .map_or(AlphaMeaning::Shape, AlphaMeaning::Both);
            self.composite(&gs, Source::Raster(&canvas, meaning), None, 1.0)?;
        } else {
            self.run_nested(None, &mut ctx, &content)?;
        }
        self.annotations(page, ctm)
    }

    /// Content streams of the page as a single one (§7.8.2). Damaged ones are left out.
    fn page_content(&mut self, page: &PageInfo) -> NovaResult<Vec<u8>> {
        let mut content = Vec::new();
        let mut first_error = None;
        let mut decoded_any = false;
        for stream in &page.content_streams {
            match self.loader.doc.stream_decoded_bytes(stream) {
                Ok(part) => {
                    let total = content.len().saturating_add(part.len());
                    if total > self.budget.max_stream_output_bytes {
                        return Err(NovaError::LimitExceeded("page content too long".into()));
                    }
                    decoded_any = true;
                    if content.is_empty() {
                        content = part;
                    } else {
                        content.extend_from_slice(&part);
                    }
                    content.push(b' ');
                }
                Err(e) if is_fatal(&e) => return Err(e),
                Err(e) => {
                    self.warn(format!("page content: {e}"));
                    first_error.get_or_insert(e);
                }
            }
        }
        match first_error {
            Some(e) if !decoded_any => Err(e),
            _ => Ok(content),
        }
    }

    /// Appearance streams of the visible annotations, in order (§12.5.5).
    fn annotations(&mut self, page: &PageInfo, ctm: Matrix) -> NovaResult<()> {
        let annotations = self.loader.doc.dict_get(&page.page_dict, "Annots")?;
        for annotation in annotations.as_array().unwrap_or_default() {
            let result = self.annotation(annotation, ctm);
            self.tolerate(result)?;
        }
        Ok(())
    }

    fn annotation(&mut self, annotation: &PdfObj, ctm: Matrix) -> NovaResult<()> {
        const HIDDEN: i64 = 1 << 1;
        const NO_VIEW: i64 = 1 << 5;
        let doc = self.loader.doc;
        let annotation = doc.resolve(annotation)?;
        let Some(dict) = annotation.as_dict() else {
            return Ok(());
        };
        let flags = self.loader.integer(dict, "F").unwrap_or(0);
        if flags & (HIDDEN | NO_VIEW) != 0 || !self.is_visible(dict.get("OC")) {
            return Ok(());
        }
        let appearances = doc.dict_get(dict, "AP")?;
        let Some(mut appearance) = appearances.as_dict().and_then(|a| a.get("N")).cloned() else {
            return Ok(());
        };
        let mut object = doc.resolve(&appearance)?;
        if let PdfObj::Dict(states) = &object {
            let state = doc.dict_get(dict, "AS")?;
            let Some(selected) = state.as_name().and_then(|s| states.get(s)) else {
                return Ok(());
            };
            appearance = selected.clone();
            object = doc.resolve(&appearance)?;
        }
        let (Some(stream), Some(rect)) = (object.as_stream(), self.loader.rect(dict, "Rect"))
        else {
            return Ok(());
        };
        let form = self.form(appearance.as_ref(), stream)?;
        let Some(bbox) = form.bbox else {
            return Err(bad("appearance stream without /BBox"));
        };
        // The bounding box of the transformed appearance must match the rectangle.
        let from = extent(&corners(bbox).map(|p| form.matrix.transform_point(p)));
        let scale = |to: f64, from: f64| if from > 0.0 { to / from } else { 1.0 };
        let sx = scale(rect.width(), from.width());
        let sy = scale(rect.height(), from.height());
        let fit = Matrix::new(
            sx,
            0.0,
            0.0,
            sy,
            rect.x0 - from.x0 * sx,
            rect.y0 - from.y0 * sy,
        );
        let gs = GraphicsState::new(fit.concat(ctm), Clip::rect(self.device));
        let ctx = Ctx::new(gs, Rc::new(Resources::default()), Tiles::single());
        self.draw_form(&ctx, appearance.as_ref(), &form)
    }

    fn is_visible(&self, oc: Option<&PdfObj>) -> bool {
        oc.is_none_or(|oc| self.optional_content.is_visible(self.loader.doc, oc))
    }

    // ---- Streams and groups -------------------------------------------------------------------

    /// Runs a content stream. `key` identifies it to detect that it invokes itself.
    pub(crate) fn run_nested(
        &mut self,
        key: Option<ObjRef>,
        ctx: &mut Ctx,
        content: &[u8],
    ) -> NovaResult<()> {
        if let Some(key) = key
            && self.active.contains(&key)
        {
            return Err(bad(format!("object {key} contains itself")));
        }
        if self.depth >= self.budget.max_recursion_depth {
            return Err(NovaError::LimitExceeded("content nested too deep".into()));
        }
        self.work.charge(STREAM_COST)?;
        self.depth += 1;
        self.active.extend(key);
        let result = self.run(ctx, content);
        if key.is_some() {
            self.active.pop();
        }
        self.depth -= 1;
        result
    }

    fn run(&mut self, ctx: &mut Ctx, content: &[u8]) -> NovaResult<()> {
        let mut lexer = Lexer::new(content);
        let mut operands: Vec<PdfObj> = Vec::new();
        loop {
            let start = lexer.pos();
            let token = match lexer.next_token() {
                Ok(token) => token,
                Err(e) => {
                    self.warn(e.to_string());
                    if lexer.pos() <= start {
                        lexer.set_pos(start + 1);
                    }
                    if lexer.pos() >= content.len() {
                        return Ok(());
                    }
                    continue;
                }
            };
            let operand = match token {
                Token::Eof => return Ok(()),
                Token::Keyword(b"true") => PdfObj::Bool(true),
                Token::Keyword(b"false") => PdfObj::Bool(false),
                Token::Keyword(b"null") => PdfObj::Null,
                Token::Keyword(operator) => {
                    self.work.charge(OPERATOR_COST)?;
                    let result = self.operator(ctx, operator, &operands, &mut lexer);
                    if let Err(e) = result {
                        if is_fatal(&e) {
                            return Err(e);
                        }
                        self.warn(format!("{}: {e}", String::from_utf8_lossy(operator)));
                    }
                    operands.clear();
                    continue;
                }
                Token::ArrayEnd | Token::DictEnd => continue,
                first => {
                    match parse_object_from(&mut lexer, first, &self.budget, RefMode::Forbid) {
                        Ok(object) => object,
                        Err(e) => {
                            self.tolerate(Err(e))?;
                            continue;
                        }
                    }
                }
            };
            if operands.len() >= MAX_OPERANDS {
                operands.drain(..MAX_OPERANDS / 2);
            }
            operands.push(operand);
        }
    }

    /// Runs `f` with `layer` as the surface to paint on and returns the result of the group.
    pub(crate) fn in_layer(
        &mut self,
        layer: Layer,
        f: impl FnOnce(&mut Self) -> NovaResult<()>,
    ) -> NovaResult<(crate::raster::Canvas, Option<CoverageMask>)> {
        let bytes = layer.byte_size();
        self.work.charge(layer.rect().area() as u64 * 4)?;
        if self.layer_bytes.saturating_add(bytes) > self.budget.max_memory_bytes {
            return Err(NovaError::LimitExceeded(
                "nested transparency groups need too much memory".into(),
            ));
        }
        self.layer_bytes += bytes;
        let parent = std::mem::replace(&mut self.layer, layer);
        let result = f(self);
        let layer = std::mem::replace(&mut self.layer, parent);
        self.layer_bytes -= bytes;
        result.map(|()| layer.finish())
    }

    /// Composites `source` with the transparency parameters of `gs`.
    pub(crate) fn composite(
        &mut self,
        gs: &GraphicsState,
        source: Source<'_>,
        coverage: Option<&CoverageMask>,
        alpha: f64,
    ) -> NovaResult<()> {
        let soft_mask = self.soft_mask(gs)?;
        let area = coverage.map_or(gs.clip.bounds, |c| c.rect);
        self.work
            .charge(area.intersect(self.layer.rect()).area() as u64)?;
        let with = Compositing {
            coverage,
            clip: &gs.clip,
            alpha,
            soft_mask: soft_mask.as_deref(),
            alpha_is_shape: gs.alpha_is_shape,
            mode: gs.blend_mode,
        };
        self.layer.paint(source, &with);
        Ok(())
    }

    fn soft_mask(&mut self, gs: &GraphicsState) -> NovaResult<Option<Rc<SoftMaskValues>>> {
        let Some(mask) = &gs.soft_mask else {
            return Ok(None);
        };
        let failed = || bad("object skipped because its soft mask could not be rendered");
        if let Some(values) = mask.values.get() {
            return values.clone().map(Some).ok_or_else(failed);
        }
        let known = self.masks.iter().find(|c| {
            c.device == self.device
                && Rc::ptr_eq(&c.mask.dict, &mask.dict)
                && c.mask.ctm == mask.ctm
                && Rc::ptr_eq(&c.mask.tiles.offsets, &mask.tiles.offsets)
        });
        let values = match known.and_then(|c| c.mask.values.get()) {
            Some(values) => values.clone(),
            None => {
                let rendered = match self.render_soft_mask(mask) {
                    Ok(values) => Some(Rc::new(values)),
                    Err(e) if is_fatal(&e) => return Err(e),
                    Err(e) => {
                        self.warn(format!("soft mask: {e}"));
                        None
                    }
                };
                if self.masks.len() >= MAX_CACHED_MASKS {
                    self.masks.remove(0);
                }
                self.masks.push(CachedMask {
                    mask: Rc::clone(mask),
                    device: self.device,
                });
                rendered
            }
        };
        mask.values
            .get_or_init(|| values)
            .clone()
            .map(Some)
            .ok_or_else(failed)
    }

    fn render_soft_mask(&mut self, mask: &SoftMask) -> NovaResult<SoftMaskValues> {
        let dict = &mask.dict;
        let form = self.form(dict.group_ref, &dict.group)?;
        let gs = GraphicsState::new(form.matrix.concat(mask.ctm), Clip::rect(self.device));
        let empty = Rc::new(Resources::default());
        let mut ctx = Ctx::new(gs, empty, mask.tiles.clone());
        if let Some(own) = &form.resources {
            ctx.resources = Rc::clone(own);
        }
        self.clip_to_box(&mut ctx, form.bbox)?;
        // Marks outside the group have no shape, so its area is enough.
        let layer = Layer::isolated(ctx.gs.clip.bounds, &self.budget)?;
        let (canvas, _) = self.in_layer(layer, |r| {
            r.run_nested(dict.group_ref, &mut ctx, &form.content)
        })?;
        SoftMaskValues::from_group(&canvas, dict.kind, dict.transfer.as_deref(), &self.budget)
    }

    // ---- Operators ----------------------------------------------------------------------------

    fn operator(
        &mut self,
        ctx: &mut Ctx,
        operator: &[u8],
        args: &[PdfObj],
        lexer: &mut Lexer<'_>,
    ) -> NovaResult<()> {
        match operator {
            // Graphics state.
            b"q" => ctx.gs.save()?,
            b"Q" => {
                let old = ctx.gs.ctm;
                if !ctx.gs.restore() {
                    return Err(bad("no saved graphics state"));
                }
                ctx.keep_path_in_place(old);
            }
            b"cm" => {
                let [a, b, c, d, e, f] = numbers(args)?;
                let old = ctx.gs.ctm;
                ctx.gs.edit().ctm = Matrix::new(a, b, c, d, e, f).concat(old);
                ctx.keep_path_in_place(old);
            }
            b"w" => ctx.gs.edit().stroke_style.line_width = numbers::<1>(args)?[0].abs(),
            b"J" => {
                ctx.gs.edit().stroke_style.line_cap =
                    LineCap::from_pdf(numbers::<1>(args)?[0] as i64);
            }
            b"j" => {
                ctx.gs.edit().stroke_style.line_join =
                    LineJoin::from_pdf(numbers::<1>(args)?[0] as i64);
            }
            b"M" => ctx.gs.edit().stroke_style.miter_limit = numbers::<1>(args)?[0],
            b"d" => {
                let [phase] = numbers(args)?;
                let array = args.len().checked_sub(2).and_then(|i| args[i].as_array());
                let array = array.ok_or_else(|| bad("missing dash array"))?;
                set_dash(
                    &mut ctx.gs.edit().stroke_style,
                    array.iter().filter_map(PdfObj::as_f64).collect(),
                    phase,
                );
            }
            b"ri" | b"i" => {}
            b"gs" => {
                let params = self.loader.named_ext_gstate(&ctx.resources, name(args)?)?;
                self.set_parameters(ctx, &params)?;
            }

            // Path construction.
            b"m" => {
                let [x, y] = numbers(args)?;
                ctx.path.move_to(x, y);
            }
            b"l" => {
                let [x, y] = numbers(args)?;
                start_segment(ctx)?;
                ctx.path.line_to(x, y);
            }
            b"c" => {
                let [x1, y1, x2, y2, x3, y3] = numbers(args)?;
                start_segment(ctx)?;
                ctx.path.cubic_to(x1, y1, x2, y2, x3, y3);
            }
            b"v" => {
                let [x2, y2, x3, y3] = numbers(args)?;
                let p = start_segment(ctx)?;
                ctx.path.cubic_to(p.x, p.y, x2, y2, x3, y3);
            }
            b"y" => {
                let [x1, y1, x3, y3] = numbers(args)?;
                start_segment(ctx)?;
                ctx.path.cubic_to(x1, y1, x3, y3, x3, y3);
            }
            b"h" => ctx.path.close(),
            b"re" => {
                let [x, y, w, h] = numbers(args)?;
                ctx.path.push_rect(x, y, w, h);
            }

            // Path painting.
            b"S" => self.paint_path(ctx, None, true)?,
            b"s" => {
                ctx.path.close();
                self.paint_path(ctx, None, true)?;
            }
            b"f" | b"F" => self.paint_path(ctx, Some(FillRule::NonZero), false)?,
            b"f*" => self.paint_path(ctx, Some(FillRule::EvenOdd), false)?,
            b"B" => self.paint_path(ctx, Some(FillRule::NonZero), true)?,
            b"B*" => self.paint_path(ctx, Some(FillRule::EvenOdd), true)?,
            b"b" => {
                ctx.path.close();
                self.paint_path(ctx, Some(FillRule::NonZero), true)?;
            }
            b"b*" => {
                ctx.path.close();
                self.paint_path(ctx, Some(FillRule::EvenOdd), true)?;
            }
            b"n" => self.paint_path(ctx, None, false)?,
            b"W" => ctx.pending_clip = Some(FillRule::NonZero),
            b"W*" => ctx.pending_clip = Some(FillRule::EvenOdd),

            // Colour.
            b"CS" | b"cs" | b"SC" | b"SCN" | b"sc" | b"scn" | b"G" | b"g" | b"RG" | b"rg"
            | b"K" | b"k" => {
                if !ctx.color_locked {
                    self.color_operator(ctx, operator, args)?;
                }
            }

            // Shadings, images and forms.
            b"sh" => self.shade(ctx, name(args)?)?,
            b"Do" => self.external_object(ctx, name(args)?)?,
            b"BI" => self.inline_image(ctx, lexer)?,

            // Text.
            b"BT" => {
                let text = &mut ctx.gs.edit().text;
                text.tm = Matrix::IDENTITY;
                text.tlm = Matrix::IDENTITY;
                ctx.text_clip = None;
            }
            b"ET" => {
                if let Some(path) = ctx.text_clip.take() {
                    self.clip(ctx, &path, Winding::Fill(FillRule::NonZero))?;
                }
            }
            b"Tc" => ctx.gs.edit().text.char_space = numbers::<1>(args)?[0],
            b"Tw" => ctx.gs.edit().text.word_space = numbers::<1>(args)?[0],
            b"Tz" => ctx.gs.edit().text.h_scale = numbers::<1>(args)?[0] / 100.0,
            b"TL" => ctx.gs.edit().text.leading = numbers::<1>(args)?[0],
            b"Ts" => ctx.gs.edit().text.rise = numbers::<1>(args)?[0],
            b"Tr" => ctx.gs.edit().text.render_mode = numbers::<1>(args)?[0].clamp(0.0, 7.0) as u8,
            b"Tf" => {
                let [size] = numbers(args)?;
                let font = args.len().checked_sub(2).and_then(|i| args[i].as_name());
                let font = font.ok_or_else(|| bad("missing font name"))?;
                let font = self.loader.named_font(&ctx.resources, font);
                self.set_font(ctx, font, size)?;
            }
            b"Td" => {
                let [x, y] = numbers(args)?;
                next_line(ctx, x, y);
            }
            b"TD" => {
                let [x, y] = numbers(args)?;
                ctx.gs.edit().text.leading = -y;
                next_line(ctx, x, y);
            }
            b"Tm" => {
                let [a, b, c, d, e, f] = numbers(args)?;
                let text = &mut ctx.gs.edit().text;
                text.tm = Matrix::new(a, b, c, d, e, f);
                text.tlm = text.tm;
            }
            b"T*" => next_line(ctx, 0.0, -ctx.gs.text.leading),
            b"Tj" => self.show_text(ctx, string(args)?)?,
            b"'" => {
                next_line(ctx, 0.0, -ctx.gs.text.leading);
                self.show_text(ctx, string(args)?)?;
            }
            b"\"" => {
                let text = string(args)?;
                let [word_space, char_space] = numbers(&args[..args.len() - 1])?;
                let state = &mut ctx.gs.edit().text;
                state.word_space = word_space;
                state.char_space = char_space;
                next_line(ctx, 0.0, -ctx.gs.text.leading);
                self.show_text(ctx, text)?;
            }
            b"TJ" => {
                let items = args.last().and_then(PdfObj::as_array);
                let items = items.ok_or_else(|| bad("operator needs an array"))?;
                for item in items {
                    if let Some(bytes) = item.as_str_bytes() {
                        self.show_text(ctx, bytes)?;
                    } else if let Some(gap) = item.as_f64().filter(|v| v.is_finite()) {
                        advance_text(ctx, -gap / 1000.0, 0.0);
                    }
                }
            }
            b"d0" | b"d1" if !ctx.is_glyph => return Err(bad("only allowed in Type 3 glyphs")),
            b"d0" => {}
            b"d1" => {
                // The glyph is a stencil for the current colour (Table 113).
                ctx.color_locked = true;
                let gs = ctx.gs.edit();
                gs.stroke = gs.fill.clone();
            }

            // Marked content.
            b"BMC" => ctx.marked.push(false),
            b"BDC" => {
                let hides = self.hides_content(ctx, args);
                ctx.marked.push(hides);
                ctx.hidden += usize::from(hides);
            }
            b"EMC" => {
                if ctx.marked.pop() == Some(true) {
                    ctx.hidden -= 1;
                }
            }
            b"MP" | b"DP" => {}
            b"BX" => ctx.compatibility += 1,
            b"EX" => ctx.compatibility = ctx.compatibility.saturating_sub(1),
            _ if ctx.compatibility > 0 => {}
            _ => return Err(bad("unknown operator")),
        }
        if ctx.path.verbs.len() > MAX_PATH_VERBS {
            return Err(NovaError::LimitExceeded(
                "path has too many segments".into(),
            ));
        }
        Ok(())
    }

    fn hides_content(&self, ctx: &Ctx, args: &[PdfObj]) -> bool {
        let [.., PdfObj::Name(tag), properties] = args else {
            return false;
        };
        if tag != b"OC" {
            return false;
        }
        let named;
        let properties = match properties {
            PdfObj::Name(name) => {
                match ctx.resources.entry(self.loader.doc, "Properties", name) {
                    Ok(entry) => named = entry,
                    Err(_) => return false,
                }
                &named
            }
            direct => direct,
        };
        !self.is_visible(Some(properties))
    }

    fn set_font(&mut self, ctx: &mut Ctx, font: NovaResult<Rc<Font>>, size: f64) -> NovaResult<()> {
        let text = &mut ctx.gs.edit().text;
        text.font_size = size;
        text.font = None;
        let font = font?;
        text.font = Some(Rc::clone(&font));
        if let Font::Outline(f) = &*font
            && let Some(note) = &f.note
            && !self.warnings.contains(note)
        {
            self.warn(note.clone());
        }
        Ok(())
    }

    fn set_parameters(&mut self, ctx: &mut Ctx, params: &ExtGState) -> NovaResult<()> {
        let tiles = ctx.tiles.clone();
        let gs = ctx.gs.edit();
        let style = &mut gs.stroke_style;
        if let Some(v) = params.line_width {
            style.line_width = v.abs();
        }
        style.line_cap = params.line_cap.unwrap_or(style.line_cap);
        style.line_join = params.line_join.unwrap_or(style.line_join);
        style.miter_limit = params.miter_limit.unwrap_or(style.miter_limit);
        if let Some((array, phase)) = &params.dash {
            set_dash(style, array.clone(), *phase);
        }
        self.set_transparency(gs, params, &tiles);
        if let Some((font, size)) = &params.font {
            let font = self.loader.font(font);
            self.set_font(ctx, font, *size)?;
        }
        Ok(())
    }

    /// Sets the transparency parameters present in `params`.
    pub(crate) fn set_transparency(
        &self,
        gs: &mut GraphicsState,
        params: &ExtGState,
        tiles: &Tiles,
    ) {
        gs.fill_alpha = params.fill_alpha.unwrap_or(gs.fill_alpha);
        gs.stroke_alpha = params.stroke_alpha.unwrap_or(gs.stroke_alpha);
        gs.alpha_is_shape = params.alpha_is_shape.unwrap_or(gs.alpha_is_shape);
        gs.blend_mode = params.blend_mode.unwrap_or(gs.blend_mode);
        if let Some(mask) = &params.soft_mask {
            gs.soft_mask = mask.as_ref().map(|dict| {
                Rc::new(SoftMask {
                    dict: Rc::clone(dict),
                    ctm: gs.ctm,
                    tiles: tiles.clone(),
                    values: Default::default(),
                })
            });
        }
    }

    // ---- Colour -------------------------------------------------------------------------------

    fn color_operator(
        &mut self,
        ctx: &mut Ctx,
        operator: &[u8],
        args: &[PdfObj],
    ) -> NovaResult<()> {
        let stroke = operator[0].is_ascii_uppercase();
        let budget = &self.budget;
        let device =
            |space, components: &[f64]| Color::new(Arc::new(space), components.to_vec(), budget);
        let color = match operator {
            b"G" | b"g" => device(ColorSpace::DeviceGray, &numbers::<1>(args)?)?,
            b"RG" | b"rg" => device(ColorSpace::DeviceRGB, &numbers::<3>(args)?)?,
            b"K" | b"k" => device(ColorSpace::DeviceCMYK, &numbers::<4>(args)?)?,
            b"CS" | b"cs" => {
                let space = name(args)?;
                let space = match device_space(space) {
                    Some(device) => Arc::new(device),
                    None => {
                        let space = PdfObj::Name(space.to_vec());
                        self.loader.color_space(&space, Some(&ctx.resources))?
                    }
                };
                Color::initial(space, budget)?
            }
            _ => {
                let current = if stroke { &ctx.gs.stroke } else { &ctx.gs.fill };
                let space = Arc::clone(&current.space);
                if let Some(PdfObj::Name(pattern)) = args.last() {
                    self.pattern_color(ctx, space, pattern, &args[..args.len() - 1])?
                } else {
                    let count = space.num_components();
                    let first = args.len().checked_sub(count).filter(|_| count > 0);
                    let first = first.ok_or_else(|| bad("wrong number of colour components"))?;
                    let components = args[first..].iter().map(PdfObj::as_f64);
                    let components: Option<Vec<f64>> = components.collect();
                    let components = components.ok_or_else(|| bad("invalid colour component"))?;
                    Color::new(space, components, budget)?
                }
            }
        };
        let gs = ctx.gs.edit();
        if stroke {
            gs.stroke = color;
        } else {
            gs.fill = color;
        }
        Ok(())
    }

    fn pattern_color(
        &self,
        ctx: &Ctx,
        space: Arc<ColorSpace>,
        name: &[u8],
        tint: &[PdfObj],
    ) -> NovaResult<Color> {
        let pattern = self.loader.named_pattern(&ctx.resources, name)?;
        let components: Vec<f64> = tint.iter().filter_map(PdfObj::as_f64).collect();
        let mut color = Color {
            space: Arc::clone(&space),
            components: components.clone(),
            rgb: [0.0; 3],
            marks: true,
            pattern: None,
        };
        if pattern.is_uncoloured() {
            let ColorSpace::Pattern {
                underlying: Some(base),
            } = &*space
            else {
                return Err(bad("uncoloured pattern without a colour space"));
            };
            let tint = Color::new(Arc::new((**base).clone()), components, &self.budget)?;
            color.rgb = tint.rgb;
            color.marks = tint.marks;
        }
        color.pattern = Some(PatternPaint {
            matrix: pattern.matrix().concat(ctx.base),
            pattern,
        });
        Ok(color)
    }

    // ---- Paths --------------------------------------------------------------------------------

    fn paint_path(
        &mut self,
        ctx: &mut Ctx,
        fill: Option<FillRule>,
        stroke: bool,
    ) -> NovaResult<()> {
        let path = std::mem::take(&mut ctx.path);
        let clip = ctx.pending_clip.take();
        let mut result = Ok(());
        if ctx.hidden == 0 && !path.is_empty() {
            result = self.paint_shape(ctx, &path, fill, stroke);
        }
        if let Some(rule) = clip
            && !path.is_empty()
        {
            let device = path.transform(ctx.gs.ctm);
            self.clip(ctx, &device, Winding::Fill(rule))?;
        }
        result
    }

    /// Coverage of a device-space path at the given copies, inside the current clip.
    fn coverage(
        &self,
        ctx: &Ctx,
        path: &Path,
        winding: Winding,
        offsets: &[Point],
    ) -> NovaResult<CoverageMask> {
        let bounds = ctx.gs.clip.bounds.intersect(self.layer.rect());
        if bounds.is_empty() {
            return Ok(CoverageMask::empty());
        }
        self.work
            .charge((path.verbs.len() as u64 * 16).saturating_mul(offsets.len() as u64))?;
        let path = ctx.tiles.cut(path, &self.budget)?;
        let mask = rasterize_mask(&path, offsets, winding, bounds, &self.budget)?;
        self.work.charge(mask.rect.area() as u64)?;
        Ok(mask)
    }

    /// Intersects the clip with a device-space path.
    fn clip(&mut self, ctx: &mut Ctx, path: &Path, winding: Winding) -> NovaResult<()> {
        let bounds = ctx.gs.clip.bounds;
        self.work
            .charge((path.verbs.len() * 16) as u64 * ctx.tiles.offsets.len() as u64)?;
        let path = ctx.tiles.cut(path, &self.budget)?;
        let mask = rasterize_mask(&path, &ctx.tiles.offsets, winding, bounds, &self.budget)?;
        self.work.charge(mask.rect.area() as u64)?;
        let clip = ctx.gs.clip.intersect(mask, &self.budget)?;
        ctx.gs.edit().clip = clip;
        Ok(())
    }

    fn clip_to_box(&mut self, ctx: &mut Ctx, bbox: Option<Rect>) -> NovaResult<()> {
        let Some(bbox) = bbox else {
            return Ok(());
        };
        let quad = corners(bbox).map(|p| ctx.gs.ctm.transform_point(p));
        self.clip(ctx, &polygon(&quad), Winding::Fill(FillRule::NonZero))
    }

    /// Fills and strokes a path given in user space.
    fn paint_shape(
        &mut self,
        ctx: &Ctx,
        path: &Path,
        fill: Option<FillRule>,
        stroke: bool,
    ) -> NovaResult<()> {
        let gs = &*ctx.gs;
        let interior = fill.map(|rule| (path.transform(gs.ctm), Winding::Fill(rule)));
        let outline = match stroke {
            true => {
                let visible = match &ctx.tiles.cell {
                    Some(cell) => extent(cell),
                    None => gs.clip.bounds.intersect(self.layer.rect()).to_rect(),
                };
                let outline =
                    stroke_outline(path, &gs.stroke_style, gs.ctm, visible, &self.budget)?;
                self.work.charge(outline.verbs.len() as u64 * 16)?;
                Some(outline)
            }
            false => None,
        };
        let (interior, outline) = match (interior, outline) {
            (Some(interior), Some(outline)) => (interior, outline),
            (Some((path, winding)), None) => return self.paint_area(ctx, &path, winding, false),
            (None, Some(outline)) => return self.paint_area(ctx, &outline, Winding::Union, true),
            (None, None) => return Ok(()),
        };
        let both = |r: &mut Self| {
            r.paint_area(ctx, &interior.0, interior.1, false)?;
            r.paint_area(ctx, &outline, Winding::Union, true)
        };
        if gs.is_opaque(true) && !self.layer.is_knockout() {
            return both(self);
        }
        // The stroke replaces the fill below it instead of being composited with it (§11.7.4.4).
        let mut rect = gs.clip.bounds.intersect(self.layer.rect());
        if let ([only], Some(a), Some(b)) =
            (&*ctx.tiles.offsets, interior.0.bounds(), outline.bounds())
        {
            let all = extent(&[corners(a), corners(b)].concat());
            rect = rect.intersect(IRect::covering(Rect {
                x0: all.x0 + only.x,
                y0: all.y0 + only.y,
                x1: all.x1 + only.x,
                y1: all.y1 + only.y,
            }));
        }
        if rect.is_empty() {
            return Ok(());
        }
        let kind = GroupKind {
            isolated: false,
            knockout: true,
        };
        let layer = self.layer.nested(rect, kind, &self.budget)?;
        let (canvas, shape) = self.in_layer(layer, both)?;
        let meaning = shape
            .as_ref()
            .map_or(AlphaMeaning::Shape, AlphaMeaning::Both);
        let plain = GraphicsState::new(gs.ctm, Clip::rect(rect));
        self.composite(&plain, Source::Raster(&canvas, meaning), None, 1.0)
    }

    /// Paints the area of a device-space path with the current colour or pattern.
    fn paint_area(
        &mut self,
        ctx: &Ctx,
        path: &Path,
        winding: Winding,
        stroke: bool,
    ) -> NovaResult<()> {
        let color = if stroke { &ctx.gs.stroke } else { &ctx.gs.fill };
        if !color.marks {
            return Ok(());
        }
        if color.pattern.is_none() {
            let mask = self.coverage(ctx, path, winding, &ctx.tiles.offsets)?;
            return self.paint_mask(ctx, &mask, Point::new(0.0, 0.0), stroke);
        }
        for offset in &*ctx.tiles.offsets {
            let mask = self.coverage(ctx, path, winding, &[*offset])?;
            self.paint_mask(ctx, &mask, *offset, stroke)?;
        }
        Ok(())
    }

    /// Paints through `mask` with the current colour or pattern. `offset` is the copy painted.
    fn paint_mask(
        &mut self,
        ctx: &Ctx,
        mask: &CoverageMask,
        offset: Point,
        stroke: bool,
    ) -> NovaResult<()> {
        let gs = &*ctx.gs;
        let (color, alpha) = match stroke {
            true => (&gs.stroke, gs.stroke_alpha),
            false => (&gs.fill, gs.fill_alpha),
        };
        if !color.marks || mask.rect.is_empty() {
            return Ok(());
        }
        match &color.pattern {
            Some(pattern) => self.paint_pattern(ctx, pattern, color, offset, mask, alpha),
            None => self.composite(gs, Source::Solid(color.rgb), Some(mask), alpha),
        }
    }

    fn shade(&mut self, ctx: &Ctx, name: &[u8]) -> NovaResult<()> {
        if ctx.hidden > 0 || ctx.color_locked {
            return Ok(());
        }
        let shading = self.loader.named_shading(&ctx.resources, name)?;
        let gs = &*ctx.gs;
        for offset in &*ctx.tiles.offsets {
            let ctm = translated(gs.ctm, *offset);
            let mut area = gs.clip.bounds.intersect(self.layer.rect());
            if let Some(bbox) = shading.bbox {
                let quad = corners(bbox).map(|p| ctm.transform_point(p));
                area = area.intersect(IRect::covering(extent(&quad)));
            }
            let cell = ctx.tiles.cell_mask(*offset, area, &self.budget)?;
            if let Some(cell) = &cell {
                area = area.intersect(cell.rect);
            }
            if area.is_empty() {
                continue;
            }
            let canvas = render_shading(&shading, ctm, area, false, &self.budget, &self.work)?;
            let source = Source::Raster(&canvas, AlphaMeaning::Shape);
            self.composite(gs, source, cell.as_ref(), gs.fill_alpha)?;
        }
        Ok(())
    }

    // ---- External objects ---------------------------------------------------------------------

    fn external_object(&mut self, ctx: &Ctx, name: &[u8]) -> NovaResult<()> {
        if ctx.hidden > 0 {
            return Ok(());
        }
        let doc = self.loader.doc;
        let object = ctx.resources.entry(doc, "XObject", name)?;
        let key = object.as_ref();
        let shared;
        let stream = match &object {
            PdfObj::Ref(r) => {
                shared = doc.resolve_ref(*r)?;
                shared.as_stream()
            }
            direct => direct.as_stream(),
        };
        let stream = stream.ok_or_else(|| bad("XObject is not a stream"))?;
        if !self.is_visible(stream.dict.get("OC")) {
            return Ok(());
        }
        match doc.dict_get(&stream.dict, "Subtype")?.as_name() {
            Some(b"Image") => {
                let cached = key.and_then(|k| self.images.get(&k));
                let image = match cached {
                    Some(image) => image,
                    None => {
                        let data = ImageData::Stream(stream);
                        let image = Image::load(&self.loader, data, Some(&ctx.resources))?;
                        let image = Rc::new(image);
                        if let Some(key) = key {
                            let weight = image.byte_size();
                            self.images.insert(key, Rc::clone(&image), weight);
                        }
                        image
                    }
                };
                self.draw_image(ctx, &image)
            }
            Some(b"Form") | None => {
                let form = self.form(key, stream)?;
                self.draw_form(ctx, key, &form)
            }
            Some(other) => Err(NovaError::Unsupported(format!(
                "XObject of type /{}",
                String::from_utf8_lossy(other)
            ))),
        }
    }

    fn form(&mut self, key: Option<ObjRef>, stream: &PdfStream) -> NovaResult<Rc<Form>> {
        if let Some(form) = key.and_then(|k| self.forms.get(&k)) {
            return Ok(form);
        }
        let doc = self.loader.doc;
        let dict = &stream.dict;
        let group = doc.dict_get(dict, "Group")?;
        let group = group.as_dict().map(|g| GroupKind {
            isolated: self.loader.boolean(g, "I") == Some(true),
            knockout: self.loader.boolean(g, "K") == Some(true),
        });
        let resources = doc.dict_get(dict, "Resources")?;
        let form = Rc::new(Form {
            matrix: self.loader.matrix(dict, "Matrix"),
            bbox: self.loader.rect(dict, "BBox"),
            group,
            resources: resources
                .as_dict()
                .map(|r| Rc::new(Resources::new(r.clone()))),
            content: doc.stream_decoded_bytes(stream)?,
        });
        if let Some(key) = key {
            let weight = form.content.len() + 1024;
            self.forms.insert(key, Rc::clone(&form), weight);
        }
        Ok(form)
    }

    /// Paints a form with the current state of `ctx` (§8.10 and §11.6.6).
    fn draw_form(&mut self, ctx: &Ctx, key: Option<ObjRef>, form: &Form) -> NovaResult<()> {
        let mut gs = (*ctx.gs).clone();
        gs.ctm = form.matrix.concat(gs.ctm);
        let mut inner = ctx.nested(gs, form.resources.as_ref());
        self.clip_to_box(&mut inner, form.bbox)?;
        let rect = inner.gs.clip.bounds.intersect(self.layer.rect());
        if rect.is_empty() {
            return Ok(());
        }
        let Some(kind) = form.group else {
            return self.run_nested(key, &mut inner, &form.content);
        };
        let outer = (*inner.gs).clone();
        let state = inner.gs.edit();
        state.reset_transparency();
        // A non-isolated group composited as is gives the same result as its elements on their own.
        let transparent = kind.isolated || kind.knockout || !outer.is_opaque(false);
        if !transparent && !self.layer.is_knockout() {
            return self.run_nested(key, &mut inner, &form.content);
        }
        state.clip = Clip::rect(rect);
        let layer = self.layer.nested(rect, kind, &self.budget)?;
        let (canvas, shape) =
            self.in_layer(layer, |r| r.run_nested(key, &mut inner, &form.content))?;
        let meaning = shape
            .as_ref()
            .map_or(AlphaMeaning::Shape, AlphaMeaning::Both);
        self.composite(
            &outer,
            Source::Raster(&canvas, meaning),
            None,
            outer.fill_alpha,
        )
    }

    // ---- Images -------------------------------------------------------------------------------

    fn draw_image(&mut self, ctx: &Ctx, image: &Image) -> NovaResult<()> {
        let gs = &*ctx.gs;
        let bounds = gs.clip.bounds.intersect(self.layer.rect());
        let fits = ctx.tiles.holds(&unit_square(gs.ctm));
        for offset in &*ctx.tiles.offsets {
            let ctm = translated(gs.ctm, *offset);
            let cell = match fits {
                true => None,
                false => ctx.tiles.cell_mask(*offset, bounds, &self.budget)?,
            };
            let within = |coverage: CoverageMask| match &cell {
                Some(cell) => coverage.intersect(cell, self.budget.max_memory_bytes),
                None => Ok(coverage),
            };
            if image.stencil {
                let coverage = image.stencil_coverage(ctm, bounds, &self.budget, &self.work)?;
                let coverage = within(coverage)?;
                self.paint_mask(ctx, &coverage, *offset, false)?;
                continue;
            }
            let Some(drawn) = image.draw(ctm, bounds, &self.budget, &self.work)? else {
                continue;
            };
            let coverage = within(drawn.coverage)?;
            let source = Source::Raster(&drawn.colors, AlphaMeaning::Opacity);
            if image.has_soft_mask() && gs.soft_mask.is_some() {
                // The mask of the image replaces the current one (§11.6.5.3).
                let mut gs = gs.clone();
                gs.soft_mask = None;
                self.composite(&gs, source, Some(&coverage), gs.fill_alpha)?;
            } else {
                self.composite(gs, source, Some(&coverage), gs.fill_alpha)?;
            }
        }
        Ok(())
    }

    /// `BI` … `ID` … `EI` (§8.9.7).
    fn inline_image(&mut self, ctx: &Ctx, lexer: &mut Lexer<'_>) -> NovaResult<()> {
        let mut dict = PdfDict::new();
        loop {
            match lexer.next_token()? {
                Token::Keyword(b"ID") => break,
                Token::Eof => return Err(bad("inline image without data")),
                Token::Name(key) => {
                    let key = full_key(&key).to_vec();
                    let value = match lexer.next_token()? {
                        Token::Keyword(b"ID") => break,
                        Token::Keyword(b"true") => PdfObj::Bool(true),
                        Token::Keyword(b"false") => PdfObj::Bool(false),
                        Token::Keyword(_) => continue,
                        first => parse_object_from(lexer, first, &self.budget, RefMode::Forbid)?,
                    };
                    dict.insert(key, value);
                }
                _ => {}
            }
        }
        // A single white-space character separates `ID` from the data; CR LF counts as one.
        let start = lexer.pos();
        let rest = lexer.rest();
        let skip = match rest {
            [b'\r', b'\n', ..] => 2,
            [first, ..] if is_whitespace(*first) => 1,
            _ => 0,
        };
        let rest = &rest[skip..];
        let Some((length, end)) = self.inline_data_end(ctx, &dict, rest)? else {
            lexer.set_pos(start + skip + rest.len());
            return Err(bad("inline image without EI"));
        };
        lexer.set_pos(start + skip + end);
        if ctx.hidden > 0 {
            return Ok(());
        }
        let data = ImageData::Inline(&dict, &rest[..length]);
        let image = Image::load(&self.loader, data, Some(&ctx.resources))?;
        self.draw_image(ctx, &image)
    }

    /// Length of the data of an inline image and position after its `EI`.
    ///
    /// The data may contain the bytes `EI`, so the candidates are checked against the length that
    /// the dictionary implies, decoding the data when it is encoded.
    fn inline_data_end(
        &self,
        ctx: &Ctx,
        dict: &PdfDict,
        data: &[u8],
    ) -> NovaResult<Option<(usize, usize)>> {
        let is_end = |at: usize| {
            data[at..].starts_with(b"EI") && !data.get(at + 2).is_some_and(|b| is_regular(*b))
        };
        // `EI` right after `length` bytes, or after some white space.
        let end_after = |length: usize| {
            let tail = data.get(length..)?;
            let blank = tail
                .iter()
                .take(16)
                .take_while(|b| is_whitespace(**b))
                .count();
            is_end(length + blank).then_some((length, length + blank + 2))
        };
        let expected = Image::expected_bytes(&self.loader, dict, Some(&ctx.resources));
        let encoded = dict
            .get("Filter")
            .is_some_and(|f| !f.is_null() && f.as_array().is_none_or(|a| !a.is_empty()));
        let declared = dict.get("Length").and_then(PdfObj::as_i64);
        let declared = declared.and_then(|l| usize::try_from(l).ok());
        let exact = if encoded {
            declared
        } else {
            expected.or(declared)
        };
        if let Some(end) = exact.and_then(end_after) {
            return Ok(Some(end));
        }

        let candidates = (0..data.len().saturating_sub(1))
            .filter(|&at| is_end(at) && (at == 0 || is_whitespace(data[at - 1])));
        let mut first = None;
        for at in candidates.take(MAX_INLINE_ATTEMPTS) {
            let length = at.saturating_sub(1);
            let end = (length, at + 2);
            if !encoded {
                if expected.is_none_or(|e| length >= e) {
                    return Ok(Some(end));
                }
                first.get_or_insert(end);
                continue;
            }
            self.work.charge(length as u64 * 4)?;
            let source = ImageData::Inline(dict, &data[..length]);
            match source.decoded_len(&self.loader) {
                Ok(n) if expected.is_none_or(|e| n >= e) => return Ok(Some(end)),
                Err(e) if is_fatal(&e) => return Err(e),
                _ => {
                    first.get_or_insert(end);
                }
            }
        }
        Ok(first)
    }

    // ---- Text ---------------------------------------------------------------------------------

    fn show_text(&mut self, ctx: &mut Ctx, bytes: &[u8]) -> NovaResult<()> {
        let font = ctx.gs.text.font.clone();
        let font = font.ok_or_else(|| bad("no usable font selected"))?;
        let glyphs = font.decode(bytes);
        self.work.charge(glyphs.len() as u64 * OPERATOR_COST)?;
        // Outlines not painted yet, in user space.
        let mut pending = Path::new();
        let mut result = Ok(());
        for glyph in glyphs {
            let text = &ctx.gs.text;
            let origin = Matrix::new(1.0, 0.0, 0.0, 1.0, -glyph.origin.x, -glyph.origin.y);
            let size = Matrix::new(
                text.font_size * text.h_scale,
                0.0,
                0.0,
                text.font_size,
                0.0,
                text.rise,
            );
            let to_user = origin.concat(size).concat(text.tm);
            let extra = text.char_space + if glyph.is_space { text.word_space } else { 0.0 };
            if ctx.hidden == 0 {
                let drawn = match &*font {
                    Font::Type3(f) => self.show_type3(ctx, f, glyph, to_user),
                    Font::Outline(f) => match f.outline(glyph, &self.budget) {
                        Ok(None) => Ok(()),
                        Ok(Some(glyph)) if self.show_dot(ctx, &glyph, to_user)? => Ok(()),
                        Ok(Some(glyph)) => {
                            pending.verbs.extend(glyph.path.transform(to_user).verbs);
                            // Overlapping glyphs count once when they are not opaque (§9.3.8).
                            if ctx.gs.is_opaque(true) || pending.verbs.len() > MAX_TEXT_VERBS {
                                let glyphs = std::mem::take(&mut pending);
                                self.show_outlines(ctx, &glyphs)
                            } else {
                                Ok(())
                            }
                        }
                        Err(e) => Err(e),
                    },
                };
                match drawn {
                    Err(e) if is_fatal(&e) => return Err(e),
                    // The remaining glyphs are shown and the first error is reported.
                    Err(e) if result.is_ok() => result = Err(e),
                    _ => {}
                }
            }
            advance_text(ctx, glyph.advance, extra);
        }
        if !pending.is_empty() {
            self.show_outlines(ctx, &pending)?;
        }
        result
    }

    /// Paints a glyph that is out of sight, or so small that only its area matters. Returns whether
    /// it was one of those.
    fn show_dot(&mut self, ctx: &Ctx, glyph: &Outline, to_user: Matrix) -> NovaResult<bool> {
        /// Where a smaller glyph is cut by the edge of a pixel changes its colour by less than one
        /// level out of 255.
        const DOT: f64 = 1.0 / 16.0;
        let gs = &*ctx.gs;
        let filled = gs.text.render_mode == 0 && gs.fill.pattern.is_none();
        let ([offset], None, true, true) = (
            &*ctx.tiles.offsets,
            &ctx.tiles.cell,
            filled,
            gs.is_opaque(false),
        ) else {
            return Ok(false);
        };
        let m = to_user.concat(gs.ctm);
        let b = extent(&corners(glyph.bounds).map(|p| m.transform_point(p)));
        let clip = gs.clip.bounds.intersect(self.layer.rect());
        let seen = clip.to_rect();
        let (x0, x1) = (b.x0 + offset.x, b.x1 + offset.x);
        let (y0, y1) = (b.y0 + offset.y, b.y1 + offset.y);
        if x1 <= seen.x0 || x0 >= seen.x1 || y1 <= seen.y0 || y0 >= seen.y1 {
            return Ok(true);
        }
        let rect = IRect::covering(Rect { x0, y0, x1, y1 });
        let is_dot = x1 - x0 <= DOT && y1 - y0 <= DOT;
        // Only finite bounds with some area pass.
        if !(x1 > x0 && y1 > y0 && (is_dot || rect.area() == 1) && clip.contains(rect)) {
            return Ok(false);
        }
        let area = glyph.area(&self.budget)? * (m.a * m.d - m.b * m.c).abs();
        let share = |pixel: i32, from: f64, to: f64| {
            let pixel = f64::from(pixel);
            (to.min(pixel + 1.0) - from.max(pixel)) / (to - from)
        };
        let mut alpha = Vec::with_capacity(rect.area());
        for y in rect.y0..rect.y1 {
            let row = area * share(y, y0, y1);
            alpha.extend(
                (rect.x0..rect.x1).map(|x| (row * share(x, x0, x1)).clamp(0.0, 1.0) as f32),
            );
        }
        self.paint_mask(ctx, &CoverageMask { rect, alpha }, *offset, false)?;
        Ok(true)
    }

    /// Paints glyph outlines, or adds them to the clip, according to the rendering mode (§9.3.6).
    fn show_outlines(&mut self, ctx: &mut Ctx, path: &Path) -> NovaResult<()> {
        let mode = ctx.gs.text.render_mode;
        let fill = matches!(mode, 0 | 2 | 4 | 6).then_some(FillRule::NonZero);
        let stroke = matches!(mode, 1 | 2 | 5 | 6);
        if mode >= 4 {
            let device = path.transform(ctx.gs.ctm);
            let clip = ctx.text_clip.get_or_insert_with(Path::new);
            clip.verbs.extend(device.verbs);
            if clip.verbs.len() > MAX_PATH_VERBS {
                return Err(NovaError::LimitExceeded("text clip too complex".into()));
            }
        }
        self.paint_shape(ctx, path, fill, stroke)
    }

    fn show_type3(
        &mut self,
        ctx: &Ctx,
        font: &Type3Font,
        glyph: Glyph,
        to_user: Matrix,
    ) -> NovaResult<()> {
        let Some(procedure) = font.procedure(&self.loader, glyph)? else {
            return Ok(());
        };
        let mut gs = (*ctx.gs).clone();
        gs.ctm = font.matrix.concat(to_user).concat(gs.ctm);
        let mut inner = ctx.nested(gs, font.resources.as_ref());
        inner.is_glyph = true;
        self.run_nested(procedure.key, &mut inner, &procedure.content)
    }
}

/// Current point for a new segment, which starts a subpath there if the last one is closed.
fn start_segment(ctx: &mut Ctx) -> NovaResult<Point> {
    let point = ctx.path.current_point();
    let point = point.ok_or_else(|| bad("path without a current point"))?;
    if let Some(PathVerb::Close) = ctx.path.verbs.last() {
        ctx.path.move_to(point.x, point.y);
    }
    Ok(point)
}

fn set_dash(style: &mut StrokeStyle, array: Vec<f64>, phase: f64) {
    style.dash_array = array;
    style.dash_phase = phase;
}

/// `Td`: moves to the start of the next line.
fn next_line(ctx: &mut Ctx, x: f64, y: f64) {
    let text = &mut ctx.gs.edit().text;
    text.tlm = Matrix::new(1.0, 0.0, 0.0, 1.0, x, y).concat(text.tlm);
    text.tm = text.tlm;
}

/// Moves the text position by `em` times the font size plus `extra` units (§9.4.4). Horizontal
/// scaling does not apply to vertical writing.
fn advance_text(ctx: &mut Ctx, em: f64, extra: f64) {
    let vertical = ctx.gs.text.font.as_ref().is_some_and(|f| f.is_vertical());
    let text = &mut ctx.gs.edit().text;
    let distance = em * text.font_size + extra;
    let (x, y) = match vertical {
        true => (0.0, distance),
        false => (distance * text.h_scale, 0.0),
    };
    text.tm = Matrix::new(1.0, 0.0, 0.0, 1.0, x, y).concat(text.tm);
}

/// Outline of a stroke in device space, as polygons whose union is the stroke. Dashes that cannot
/// reach `visible`, in device space, may be missing.
fn stroke_outline(
    path: &Path,
    style: &StrokeStyle,
    ctm: Matrix,
    visible: Rect,
    budget: &Budget,
) -> NovaResult<Path> {
    let scale = ctm.a.hypot(ctm.b).max(ctm.c.hypot(ctm.d));
    if scale <= 0.0 || !scale.is_finite() {
        return Ok(Path::new());
    }
    // Lengths are measured in a uniformly scaled user space where one unit is about one pixel, so
    // the precision of curves and joins does not depend on the magnitude of the coordinates.
    let to_pixels = Matrix::new(scale, 0.0, 0.0, scale, 0.0, 0.0);
    let to_device = Matrix {
        a: ctm.a / scale,
        b: ctm.b / scale,
        c: ctm.c / scale,
        d: ctm.d / scale,
        ..ctm
    };
    // `expand_stroke` allows an error of a fifth of a unit of the space it is given.
    let precision = |m: Matrix| Matrix::new(m.a * 6.0, m.b * 6.0, m.c * 6.0, m.d * 6.0, 0.0, 0.0);
    let hairline = style.line_width <= 0.0;
    let mut path = path.transform(to_pixels);
    // An `m` without segments leaves no marks, unlike a closed point (§8.5.3.2).
    let mut next = path.verbs.iter().skip(1);
    let used = path.verbs.iter().map(|verb| match (verb, next.next()) {
        (PathVerb::MoveTo(_), None | Some(PathVerb::MoveTo(_))) => None,
        (verb, _) => Some(*verb),
    });
    path.verbs = used.flatten().collect();
    let mut style = StrokeStyle {
        // Zero stands for the thinnest line of the device: one pixel (§8.4.3.2).
        line_width: if hairline {
            1.0
        } else {
            style.line_width * scale
        },
        ..style.clone()
    };
    let array: Vec<f64> = style.dash_array.drain(..).map(|d| d * scale).collect();
    if let Some(dashes) = Dashes::new(&array, style.dash_phase * scale) {
        let Some(from_device) = to_device.invert() else {
            return Ok(Path::new());
        };
        // Joins stick out up to the miter limit, caps and round joins half the width.
        let margin = style.line_width * style.miter_limit.max(2.0) + 2.0;
        let seen = extent(&corners(visible).map(|p| from_device.transform_point(p)));
        let seen = Rect {
            x0: seen.x0 - margin,
            y0: seen.y0 - margin,
            x1: seen.x1 + margin,
            y1: seen.y1 + margin,
        };
        let lines = flatten_path(&path, FLATNESS, budget)?;
        path = from_polylines(&dashes.apply(&lines, style.line_cap, seen, MAX_DASHES)?);
    }
    if hairline {
        // One pixel wide in any direction, even if the matrix distorts.
        return expand_stroke(
            &path.transform(to_device),
            &style,
            precision(Matrix::IDENTITY),
            budget,
        );
    }
    Ok(expand_stroke(&path, &style, precision(to_device), budget)?.transform(to_device))
}

fn from_polylines(lines: &[Polyline]) -> Path {
    let mut path = Path::new();
    for line in lines {
        for (i, p) in line.points.iter().enumerate() {
            if i == 0 {
                path.move_to(p.x, p.y);
            } else {
                path.line_to(p.x, p.y);
            }
        }
        if line.closed {
            path.close();
        }
    }
    path
}

/// Full name of an abbreviated key of an inline image (Table 93).
fn full_key(key: &[u8]) -> &[u8] {
    match key {
        b"BPC" => b"BitsPerComponent",
        b"CS" => b"ColorSpace",
        b"D" => b"Decode",
        b"DP" => b"DecodeParms",
        b"F" => b"Filter",
        b"H" => b"Height",
        b"IM" => b"ImageMask",
        b"I" => b"Interpolate",
        b"L" => b"Length",
        b"W" => b"Width",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec_bridge::CodecStreamDecoder;
    use crate::raster::IRect;

    /// Document whose page `content` draws object 5. The other objects are numbered from 5.
    fn document(content: &str, objects: &[String]) -> PdfDoc {
        let stream = |body: &str| format!("/Length {} >> stream\n{body}\nendstream", body.len());
        let fixed = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 10 10] /Contents 4 0 R /Resources << \
             /XObject << /F 5 0 R >> >> >>"
                .to_owned(),
            format!("<< {}", stream(content)),
        ];
        let mut file = String::from("%PDF-1.7\n");
        let mut table = String::from("0000000000 65535 f \n");
        let count = fixed.len() + objects.len() + 1;
        for (i, body) in fixed.iter().chain(objects).enumerate() {
            table.push_str(&format!("{:010} 00000 n \n", file.len()));
            file.push_str(&format!("{} 0 obj\n{body}\nendobj\n", i + 1));
        }
        let start = file.len();
        file.push_str(&format!(
            "xref\n0 {count}\n{table}trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF"
        ));
        let decoder = Arc::new(CodecStreamDecoder);
        PdfDoc::from_bytes(file.into_bytes(), decoder, Budget::default()).unwrap()
    }

    /// Forms from object 5 on, each of which draws the next one `copies` times.
    fn chain(length: usize, copies: usize) -> Vec<String> {
        let form = |i: usize| {
            let content = if i + 1 < length {
                "/F Do ".repeat(copies)
            } else {
                "0 0 5 5 re f".into()
            };
            format!(
                "<< /Subtype /Form /BBox [0 0 10 10] /Resources << /XObject << /F {} 0 R >> >> \
                 /Length {} >> stream\n{content}\nendstream",
                i + 6,
                content.len()
            )
        };
        (0..length).map(form).collect()
    }

    fn run(doc: &PdfDoc, limit: u64) -> NovaResult<Vec<String>> {
        let mut renderer = Renderer::new(doc, IRect::new(0, 0, 10, 10))?;
        renderer.work = WorkMeter::new(limit);
        renderer.page(&doc.page(0)?, Matrix::IDENTITY)?;
        Ok(std::mem::take(&mut renderer.warnings))
    }

    #[test]
    fn nested_forms_stop_at_the_work_limit() {
        // 10^20 forms in total, within the depth limit.
        let doc = document("/F Do", &chain(20, 10));
        let error = run(&doc, 1 << 22).unwrap_err();
        assert!(matches!(error, NovaError::LimitExceeded(_)), "{error}");
        // The same work limit is enough for a chain without repetitions.
        let doc = document("/F Do", &chain(20, 1));
        assert!(run(&doc, 1 << 22).unwrap().is_empty());
    }

    #[test]
    fn nesting_stops_at_the_depth_limit() {
        let doc = document("/F Do", &chain(100, 1));
        assert!(matches!(
            run(&doc, 1 << 30),
            Err(NovaError::LimitExceeded(_))
        ));
    }
}
