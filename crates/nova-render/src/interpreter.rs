//! Content stream interpreter (ISO 32000-1 §7.8.2 and Annex A).
//!
//! Errors in one object of the page skip that object and leave a warning. Exceeding a limit of the
//! [`Budget`] or failing to read the file abort the page: its result would not be reliable.

use crate::batch::{Chunk, Paint};
use crate::image::{Image, ImageData};
use crate::ocg::OptionalContent;
use crate::pattern::{Tiles, corners, extent, polygon};
use crate::raster::{CoverageMask, IRect, Winding, rasterize_mask};
use crate::resources::{ExtGState, ResourceLoader, Resources, WeightedCache, device_space};
use crate::shading::render_shading;
use crate::shape::Shape;
use crate::state::{Clip, Color, GraphicsState, PatternPaint, SoftMask, StateStack};
use crate::stream::{ContentOutcome, ContentPart, ContentReader, read_ahead};
use crate::stroke::{Scratch, stroke};
use crate::text::{Font, Glyph, Outline, Type3Font};
use crate::transparency::{AlphaMeaning, Compositing, GroupKind, Layer, SoftMaskValues, Source};
use crate::work::{OPERATOR_COST, WorkMeter};
use nova_color::ColorSpace;
use nova_core::path::{FillRule, LineCap, LineJoin, Path, PathVerb, StrokeStyle};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_parse::lexer::{is_regular, is_whitespace};
use nova_parse::{
    Lexer, ObjRef, PageInfo, PdfDict, PdfDoc, PdfObj, PdfStream, RefMode, Token, parse_object_from,
};
use std::io::Read;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};

/// Work units charged for each content stream that starts to run.
const STREAM_COST: u64 = 2048;
/// Pages whose content takes more bytes than these in the file are run while they are decoded.
const MAX_STORED_CONTENT: u64 = 256 << 10;
/// Bytes of decoded content examined at once in that case.
const CONTENT_WINDOW: usize = 1 << 20;
/// Operands kept for an operator. None takes more than 33.
const MAX_OPERANDS: usize = 1024;
/// Limit of segments of one path, about 2 GB.
const MAX_PATH_VERBS: usize = 1 << 25;
/// Segments of the glyphs of one string that are filled together.
const MAX_TEXT_VERBS: usize = 1 << 20;
const FORM_CACHE_BYTES: usize = 256 << 20;
const IMAGE_CACHE_BYTES: usize = 512 << 20;
/// Memory for what forms have painted, and length of the shortest form worth remembering.
const REPLAY_CACHE_BYTES: usize = 64 << 20;
const MIN_REPLAY_CONTENT: usize = 1024;
/// Everything kept from one page to the next is dropped when it may come to more than this.
const MAX_RETAINED_BYTES: usize = 64 << 20;
/// Soft masks kept, each one the size of the page.
const MAX_CACHED_MASKS: usize = 8;
const MAX_WARNINGS: usize = 100;
/// Positions tried when looking for the end of an inline image by decoding its data.
const MAX_INLINE_ATTEMPTS: usize = 16;

fn bad(message: impl Into<String>) -> NovaError {
    NovaError::Render(message.into())
}

/// Whether an error invalidates the whole page instead of a single object.
pub(crate) fn is_fatal(e: &NovaError) -> bool {
    matches!(e, NovaError::LimitExceeded(_) | NovaError::Io(_))
}

/// Where the data of an inline image end.
enum InlineEnd {
    /// Length of the data, and position after their `EI`.
    Found(usize, usize),
    Missing,
    /// It depends on content that is not in memory yet.
    Unknown,
}

/// Content streams of a page.
enum PageContent {
    Whole(Vec<u8>),
    /// To be decoded while they run.
    Long(Vec<ContentPart>),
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

/// What a form without a group added to the batch, to add it again without running it.
struct Replay {
    /// Everything that the result depends on.
    from: Invocation,
    chunks: Vec<Arc<Chunk>>,
    work: u64,
}

impl Replay {
    fn byte_size(&self) -> usize {
        let chunks = self.chunks.iter().map(|c| c.byte_size());
        1024 + chunks.sum::<usize>()
    }
}

/// Circumstances in which a form is painted.
struct Invocation {
    gs: Rc<GraphicsState>,
    /// Area of the group that it paints on.
    rect: IRect,
    color_locked: bool,
    /// Resources of the invoking stream, if the form has none of its own.
    resources: Option<Rc<Resources>>,
    /// Streams being run, which it cannot invoke, and how many more can be nested.
    active: Vec<ObjRef>,
    depth: usize,
}

impl Invocation {
    fn is_same(&self, other: &Self) -> bool {
        let Self {
            gs,
            rect,
            color_locked,
            resources,
            active,
            depth,
        } = self;
        let same_resources = match (resources, &other.resources) {
            (None, None) => true,
            (Some(a), Some(b)) => Rc::ptr_eq(a, b),
            _ => false,
        };
        *rect == other.rect
            && *color_locked == other.color_locked
            && *active == other.active
            && *depth == other.depth
            && same_resources
            && (Rc::ptr_eq(gs, &other.gs) && gs.soft_mask.is_none() || gs.is_same(&other.gs))
    }
}

/// A form and the matrix it is painted with, bit by bit.
type ReplayKey = (ObjRef, [u64; 6]);

/// Soft mask already rendered, with what it depends on.
struct CachedMask {
    mask: Rc<SoftMask>,
    device: IRect,
}

/// Image together with the resources that its colour space comes from, if it does not say it itself.
#[derive(Clone)]
struct KnownImage {
    image: Rc<Image>,
    resources: Option<Rc<Resources>>,
}

/// Everything shared by the content streams of a page, and what is useful for the next ones.
pub(crate) struct Renderer<'a> {
    pub(crate) loader: ResourceLoader<'a>,
    pub(crate) budget: Budget,
    pub(crate) work: WorkMeter,
    /// Surface being painted: the page or the innermost group.
    pub(crate) layer: Layer,
    /// Whole area of the device, which soft masks are rendered for.
    pub(crate) device: IRect,
    pub(crate) warnings: Vec<String>,
    /// Problems found, whether or not they ended up in `warnings`.
    problems: u64,
    optional_content: OptionalContent,
    layer_bytes: usize,
    /// Streams being run, from the outermost one, to detect recursion.
    active: Vec<ObjRef>,
    depth: usize,
    forms: WeightedCache<ObjRef, Rc<Form>>,
    images: WeightedCache<ObjRef, KnownImage>,
    masks: Vec<CachedMask>,
    replays: WeightedCache<ReplayKey, Rc<Replay>>,
    /// Resources of the last page, which usually serve for the next one too.
    page_resources: Option<Rc<Resources>>,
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
            problems: 0,
            optional_content: OptionalContent::from_catalog(doc),
            layer_bytes: 0,
            active: Vec::new(),
            depth: 0,
            forms: WeightedCache::new(FORM_CACHE_BYTES),
            images: WeightedCache::new(IMAGE_CACHE_BYTES),
            masks: Vec::new(),
            replays: WeightedCache::new(REPLAY_CACHE_BYTES),
            page_resources: None,
            budget,
        })
    }

    /// Gets ready for another page on a new surface. Only what does not depend on the page stays,
    /// so pages come out the same in any order.
    pub(crate) fn start_page(&mut self, device: IRect) -> NovaResult<()> {
        let retained = self.loader.retained();
        if retained > MAX_RETAINED_BYTES {
            *self = Self::new(self.loader.doc, device)?;
            return Ok(());
        }
        self.layer = Layer::isolated(device, &self.budget)?;
        self.device = device;
        self.work = WorkMeter::default();
        self.warnings.clear();
        self.problems = 0;
        self.layer_bytes = 0;
        self.active.clear();
        self.depth = 0;
        // Rendering them is part of the work of each page.
        self.masks.clear();
        self.replays.weigh(|r| r.byte_size());
        Ok(())
    }

    pub(crate) fn warn(&mut self, message: impl Into<String>) {
        self.problems += 1;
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
        let known = self.page_resources.take();
        let resources = match known.filter(|r| r.is_for(&page.resources)) {
            Some(known) => known,
            None => Rc::new(Resources::new(page.resources.clone())),
        };
        self.page_resources = Some(Rc::clone(&resources));
        let mut ctx = Ctx::new(gs, resources, Tiles::single());
        if knockout == Some(true) {
            let kind = GroupKind {
                isolated: true,
                knockout: true,
            };
            let layer = self.nested_layer(self.device, kind)?;
            let gs = (*ctx.gs).clone();
            let (canvas, shape) = self.in_layer(layer, |r| r.run_page(&mut ctx, content))?;
            let meaning = shape
                .as_ref()
                .map_or(AlphaMeaning::Shape, AlphaMeaning::Both);
            self.composite(&gs, Source::Raster(&canvas, meaning), None, 1.0)?;
        } else {
            self.run_page(&mut ctx, content)?;
        }
        self.annotations(page, ctm)
    }

    /// Content streams of the page as a single one (§7.8.2). Damaged ones are left out, or cut
    /// where the damage starts when they are decoded while they run.
    fn page_content(&mut self, page: &PageInfo) -> NovaResult<PageContent> {
        let streams = &page.content_streams;
        let stored = streams
            .iter()
            .fold(0u64, |n, s| n.saturating_add(s.data_len));
        if stored > MAX_STORED_CONTENT {
            let parts = streams.iter().map(|s| ContentPart::new(&self.loader, s));
            return Ok(PageContent::Long(parts.collect()));
        }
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
            _ => Ok(PageContent::Whole(content)),
        }
    }

    fn run_page(&mut self, ctx: &mut Ctx, content: PageContent) -> NovaResult<()> {
        let parts = match content {
            PageContent::Whole(content) => return self.run_nested(None, ctx, &content),
            PageContent::Long(parts) => parts,
        };
        let doc = self.loader.doc;
        let outcome = Mutex::new(ContentOutcome::default());
        std::thread::scope(|scope| {
            let mut content = read_ahead(scope, ContentReader::new(doc, parts, &outcome));
            self.nested(None, |r| r.run_long(ctx, &mut content, CONTENT_WINDOW))
        })?;
        let outcome = outcome.into_inner().unwrap_or_else(PoisonError::into_inner);
        for (i, e) in outcome.errors.into_iter().enumerate() {
            if is_fatal(&e) || (i == 0 && !outcome.decoded_any) {
                return Err(e);
            }
            self.warn(format!("page content: {e}"));
        }
        Ok(())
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
        self.nested(key, |r| {
            r.run(ctx, content, &mut Vec::new(), false).map(|_| ())
        })
    }

    /// Runs `f`, which runs the content stream identified by `key`, one level deeper.
    fn nested(
        &mut self,
        key: Option<ObjRef>,
        f: impl FnOnce(&mut Self) -> NovaResult<()>,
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
        let result = f(self);
        if key.is_some() {
            self.active.pop();
        }
        self.depth -= 1;
        result
    }

    /// Runs a content stream of any length, of which only a window of `usual` bytes is in memory.
    fn run_long(&mut self, ctx: &mut Ctx, content: &mut impl Read, usual: usize) -> NovaResult<()> {
        let mut window = Vec::new();
        let mut size = usual;
        let mut operands = Vec::new();
        loop {
            let known = window.len();
            let missing = size.saturating_sub(known) as u64;
            content.by_ref().take(missing).read_to_end(&mut window)?;
            let more = window.len() >= size;
            self.work.charge((window.len() - known) as u64)?;
            let used = self.run(ctx, &window, &mut operands, more)?;
            if !more {
                return Ok(());
            }
            window.drain(..used);
            // A token longer than the window needs a larger one.
            size = match used {
                0 => size * 2,
                _ => usual,
            };
            if size > self.budget.max_stream_output_bytes {
                return Err(NovaError::LimitExceeded("page content too long".into()));
            }
        }
    }

    /// Runs the operators of `content`. `operands` holds the ones read for the next operator.
    ///
    /// With `more`, `content` is the start of something longer. The run stops at the first token
    /// that could be different when seeing the rest, and returns its position.
    fn run(
        &mut self,
        ctx: &mut Ctx,
        content: &[u8],
        operands: &mut Vec<PdfObj>,
        more: bool,
    ) -> NovaResult<usize> {
        let mut lexer = Lexer::new(content);
        loop {
            let start = lexer.pos();
            let token = lexer.next_token();
            // Reading a token always looks at the byte after it, except when a delimiter ends it.
            if more && lexer.pos() >= content.len() {
                // White space can be forgotten, but the rest of a comment would look like tokens.
                let blank = content[start..].iter().all(|b| is_whitespace(*b));
                return Ok(if blank { content.len() } else { start });
            }
            let token = match token {
                Ok(token) => token,
                Err(e) => {
                    self.warn(e.to_string());
                    if lexer.pos() <= start {
                        lexer.set_pos(start + 1);
                    }
                    if lexer.pos() >= content.len() {
                        return Ok(content.len());
                    }
                    continue;
                }
            };
            let operand = match token {
                Token::Eof => return Ok(content.len()),
                Token::Keyword(b"true") => PdfObj::Bool(true),
                Token::Keyword(b"false") => PdfObj::Bool(false),
                Token::Keyword(b"null") => PdfObj::Null,
                Token::Keyword(operator) => {
                    self.work.charge(OPERATOR_COST)?;
                    let result = if operator == b"BI" {
                        match self.inline_image(ctx, &mut lexer, more) {
                            Ok(false) => return Ok(start),
                            result => result.map(|_| ()),
                        }
                    } else {
                        self.operator(ctx, operator, operands)
                    };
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
                    let object =
                        parse_object_from(&mut lexer, first, &self.budget, RefMode::Forbid);
                    if more && lexer.pos() >= content.len() {
                        return Ok(start);
                    }
                    match object {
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
        let result = f(self).and_then(|()| self.layer.flush(&self.budget, &self.work));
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
        let clip = gs.clip.mask(&self.budget, &self.work)?;
        self.layer.flush(&self.budget, &self.work)?;
        let area = coverage.map_or(gs.clip.bounds, |c| c.rect);
        self.work
            .charge(area.intersect(self.layer.rect()).area() as u64)?;
        let with = Compositing {
            coverage,
            bounds: gs.clip.bounds,
            clip: clip.as_deref(),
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

    fn operator(&mut self, ctx: &mut Ctx, operator: &[u8], args: &[PdfObj]) -> NovaResult<()> {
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
        {
            self.problems += 1;
            if !self.warnings.contains(note) {
                self.warn(note.clone());
            }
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
        let shape = Shape::new(&path, &ctx.tiles.offsets, winding, bounds, &self.budget)?;
        self.work
            .charge((shape.edges.len() + shape.rect.height()) as u64)?;
        let clip = ctx.gs.clip.intersect(shape);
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
        with_stroke: bool,
    ) -> NovaResult<()> {
        let gs = &*ctx.gs;
        let together = fill.is_some() && with_stroke && !gs.is_opaque(true);
        if !together
            && (fill.is_none() || self.can_wait(ctx, &gs.fill))
            && (!with_stroke || self.can_wait(ctx, &gs.stroke))
        {
            if let Some(rule) = fill {
                self.queue(ctx, &path.verbs, gs.ctm, Some(rule))?;
            }
            if with_stroke {
                self.queue(ctx, &path.verbs, gs.ctm, None)?;
            }
            return Ok(());
        }

        let interior = fill.map(|rule| (path.transform(gs.ctm), Winding::Fill(rule)));
        // Outline of the stroke and fraction of it that is painted.
        let outline = match with_stroke {
            true => {
                let visible = match &ctx.tiles.cell {
                    Some(cell) => extent(cell),
                    None => gs.clip.bounds.intersect(self.layer.rect()).to_rect(),
                };
                let mut outline = Path::new();
                let painted = stroke(
                    &path.verbs,
                    &gs.stroke_style,
                    gs.ctm,
                    visible,
                    &self.budget,
                    &mut Scratch::default(),
                    &mut outline,
                )?;
                self.work.charge(outline.verbs.len() as u64 * 16)?;
                Some((outline, painted))
            }
            false => None,
        };
        let fill_interior = |r: &mut Self| match &interior {
            Some((path, winding)) => r.paint_area(ctx, path, *winding, 1.0, false),
            None => Ok(()),
        };
        let paint_both = |r: &mut Self| {
            fill_interior(r)?;
            match &outline {
                Some((path, painted)) => r.paint_area(ctx, path, Winding::Union, *painted, true),
                None => Ok(()),
            }
        };
        let (true, false, Some(interior), Some((outline, _))) =
            (together, self.layer.is_knockout(), &interior, &outline)
        else {
            return paint_both(self);
        };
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
        let layer = self.nested_layer(rect, kind)?;
        let (canvas, shape) = self.in_layer(layer, paint_both)?;
        let meaning = shape
            .as_ref()
            .map_or(AlphaMeaning::Shape, AlphaMeaning::Both);
        let plain = GraphicsState::new(gs.ctm, Clip::rect(rect));
        self.composite(&plain, Source::Raster(&canvas, meaning), None, 1.0)
    }

    /// Group nested in the current one.
    pub(crate) fn nested_layer(&mut self, rect: IRect, kind: GroupKind) -> NovaResult<Layer> {
        if !kind.isolated {
            // It starts with what is painted below.
            self.layer.flush(&self.budget, &self.work)?;
        }
        self.layer.nested(rect, kind, &self.budget)
    }

    /// Whether what is painted with `color` can wait in the batch of the current group.
    fn can_wait(&mut self, ctx: &Ctx, color: &Color) -> bool {
        color.pattern.is_none()
            && ctx.gs.soft_mask.is_none()
            && ctx.tiles.is_single()
            && self.layer.batch().is_some()
    }

    /// Paint of the current state for strokes or for the rest of the objects.
    fn plain_paint(ctx: &Ctx, stroke: bool) -> Paint {
        let gs = &*ctx.gs;
        let (color, alpha) = match stroke {
            true => (&gs.stroke, gs.stroke_alpha),
            false => (&gs.fill, gs.fill_alpha),
        };
        Paint {
            rgb: color.rgb,
            alpha: if color.marks {
                alpha.min(1.0) as f32
            } else {
                0.0
            },
            mode: gs.blend_mode,
        }
    }

    /// Adds to the batch a path transformed by `matrix`, filled with some rule or stroked.
    fn queue(
        &mut self,
        ctx: &Ctx,
        verbs: &[PathVerb],
        matrix: Matrix,
        fill: Option<FillRule>,
    ) -> NovaResult<()> {
        let paint = Self::plain_paint(ctx, fill.is_none());
        let clip = &ctx.gs.clip;
        let window = clip.bounds.intersect(self.layer.rect());
        if window.is_empty() || paint.alpha <= 0.0 {
            return Ok(());
        }
        self.work.charge(verbs.len() as u64 * 16)?;
        if let Some(batch) = self.layer.batch() {
            match fill {
                Some(rule) => batch.fill(verbs, matrix, rule, clip, window, paint),
                None => {
                    let style = &ctx.gs.stroke_style;
                    batch.stroke(verbs, matrix, style, clip, window, paint);
                }
            }
        }
        self.paint_if_full()
    }

    fn paint_if_full(&mut self) -> NovaResult<()> {
        match self.layer.batch() {
            Some(batch) if batch.is_full() => self.layer.flush(&self.budget, &self.work),
            _ => Ok(()),
        }
    }

    /// Paints the area of a device-space path with the current colour or pattern. `painted` scales
    /// its coverage.
    fn paint_area(
        &mut self,
        ctx: &Ctx,
        path: &Path,
        winding: Winding,
        painted: f64,
        stroke: bool,
    ) -> NovaResult<()> {
        let color = if stroke { &ctx.gs.stroke } else { &ctx.gs.fill };
        if !color.marks {
            return Ok(());
        }
        let coverage = |r: &Self, offsets: &[Point]| {
            let mut mask = r.coverage(ctx, path, winding, offsets)?;
            if painted < 1.0 {
                mask.alpha.iter_mut().for_each(|a| *a *= painted as f32);
            }
            Ok::<_, NovaError>(mask)
        };
        if color.pattern.is_none() {
            let mask = coverage(self, &ctx.tiles.offsets)?;
            return self.paint_mask(ctx, mask, Point::new(0.0, 0.0), stroke);
        }
        for offset in &*ctx.tiles.offsets {
            let mask = coverage(self, &[*offset])?;
            self.paint_mask(ctx, mask, *offset, stroke)?;
        }
        Ok(())
    }

    /// Paints through `mask` with the current colour or pattern. `offset` is the copy painted.
    fn paint_mask(
        &mut self,
        ctx: &Ctx,
        mask: CoverageMask,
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
        if let Some(pattern) = &color.pattern {
            return self.paint_pattern(ctx, pattern, color, offset, &mask, alpha);
        }
        if gs.soft_mask.is_none()
            && let window = gs.clip.bounds.intersect(self.layer.rect())
            && let Some(batch) = self.layer.batch()
        {
            batch.mask(mask, &gs.clip, window, Self::plain_paint(ctx, stroke));
            return self.paint_if_full();
        }
        self.composite(gs, Source::Solid(color.rgb), Some(&mask), alpha)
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
            let clip = gs.clip.mask(&self.budget, &self.work)?;
            let through: Vec<&CoverageMask> = clip.as_deref().into_iter().chain(&cell).collect();
            let (budget, work) = (&self.budget, &self.work);
            let canvas = render_shading(&shading, ctm, area, &through, false, budget, work)?;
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
                let known = key.and_then(|k| self.images.get(&k));
                let known = known.filter(|k| {
                    let resources = k.resources.as_ref();
                    resources.is_none_or(|r| Rc::ptr_eq(r, &ctx.resources))
                });
                let mut image = match known {
                    Some(known) => self.settled(known.image)?,
                    None => {
                        let data = ImageData::Stream(stream);
                        Rc::new(Image::load(&self.loader, data, Some(&ctx.resources))?)
                    }
                };
                let result = self.draw_image(ctx, &mut image);
                if let Some(key) = key {
                    let weight = image.byte_size();
                    let resources = image.needs_resources.then(|| Rc::clone(&ctx.resources));
                    let known = KnownImage { image, resources };
                    self.images.insert(key, known, weight);
                }
                result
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
            content: self.loader.decode(stream)?,
        });
        if let Some(key) = key {
            let weight = form.content.len() + 1024;
            self.forms.insert(key, Rc::clone(&form), weight);
        }
        Ok(form)
    }

    /// Paints a form with the current state of `ctx`, from memory if it was already painted in the
    /// same circumstances. What it adds to the batch then is exactly what running it would.
    fn draw_form(&mut self, ctx: &Ctx, key: Option<ObjRef>, form: &Form) -> NovaResult<()> {
        let Some(key) = key.filter(|_| {
            form.group.is_none()
                && form.content.len() >= MIN_REPLAY_CONTENT
                && ctx.tiles.is_single()
                && ctx.gs.soft_mask.is_none()
                && ctx.gs.fill.pattern.is_none()
                && ctx.gs.stroke.pattern.is_none()
        }) else {
            return self.run_form(ctx, key, form);
        };
        let before = (self.layer.changes(), self.problems);
        let work = self.work.used();
        let from = Invocation {
            gs: ctx.gs.share(),
            rect: self.layer.rect(),
            color_locked: ctx.color_locked,
            resources: form.resources.is_none().then(|| Rc::clone(&ctx.resources)),
            active: self.active.clone(),
            depth: self.depth,
        };
        let m = ctx.gs.ctm;
        let place = (key, [m.a, m.b, m.c, m.d, m.e, m.f].map(f64::to_bits));
        let Some(batch) = self.layer.batch() else {
            return self.run_form(ctx, Some(key), form);
        };
        if let Some(known) = self.replays.get(&place)
            && known.from.is_same(&from)
        {
            batch.repeat(&known.chunks);
            self.work.charge(known.work)?;
            return self.paint_if_full();
        }
        let mark = batch.mark();
        self.run_form(ctx, Some(key), form)?;
        // If something was painted, the batch does not hold everything. Problems are to be
        // reported in every page.
        if before == (self.layer.changes(), self.problems)
            && let Some(batch) = self.layer.batch()
        {
            let replay = Replay {
                from,
                chunks: batch.since(mark),
                work: self.work.used() - work,
            };
            let weight = replay.byte_size();
            self.replays.insert(place, Rc::new(replay), weight);
        }
        Ok(())
    }

    /// Runs a form with the current state of `ctx` (§8.10 and §11.6.6).
    fn run_form(&mut self, ctx: &Ctx, key: Option<ObjRef>, form: &Form) -> NovaResult<()> {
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
        let layer = self.nested_layer(rect, kind)?;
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

    /// Image that is going to be drawn more than once, in memory if it fits there.
    fn settled(&self, image: Rc<Image>) -> NovaResult<Rc<Image>> {
        let limit = self.budget.max_stream_output_bytes.min(IMAGE_CACHE_BYTES);
        match image.streamed_bytes() {
            Some(bytes) if bytes <= limit => Ok(Rc::new(image.in_memory(self.loader.doc)?)),
            _ => Ok(image),
        }
    }

    /// Draws an image, which is replaced if it turns out to be better to have it in memory.
    fn draw_image(&mut self, ctx: &Ctx, image: &mut Rc<Image>) -> NovaResult<()> {
        if ctx.tiles.offsets.len() > 1 {
            *image = self.settled(Rc::clone(image))?;
        }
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
                let coverage = self.with_image(image, |r, image| {
                    image.stencil_coverage(ctm, bounds, r.loader.doc, &r.budget, &r.work)
                })?;
                let coverage = within(coverage)?;
                self.paint_mask(ctx, coverage, *offset, false)?;
                continue;
            }
            let drawn = self.with_image(image, |r, image| {
                image.draw(ctm, bounds, r.loader.doc, &r.budget, &r.work)
            })?;
            let Some(drawn) = drawn else {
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

    /// Runs `f`, once more with the image in memory if its data could not be decoded in pieces. The
    /// general way decides what to do with damaged data.
    fn with_image<T>(
        &self,
        image: &mut Rc<Image>,
        f: impl Fn(&Self, &Image) -> NovaResult<T>,
    ) -> NovaResult<T> {
        let result = f(self, image);
        match result {
            Err(e) if !is_fatal(&e) => {
                let settled = self.settled(Rc::clone(image))?;
                if Rc::ptr_eq(&settled, image) {
                    return Err(e);
                }
                *image = settled;
                f(self, image)
            }
            other => other,
        }
    }

    /// `BI` … `ID` … `EI` (§8.9.7).
    /// Draws an inline image whose `BI` has been read. With `more`, the content goes on after what
    /// `lexer` sees, and the result is `false`, without drawing anything, if it matters.
    fn inline_image(&mut self, ctx: &Ctx, lexer: &mut Lexer<'_>, more: bool) -> NovaResult<bool> {
        let dict = self.inline_dict(lexer);
        if more && lexer.rest().len() < 2 {
            return Ok(false);
        }
        let dict = dict?;
        // A single white-space character separates `ID` from the data; CR LF counts as one.
        let start = lexer.pos();
        let rest = lexer.rest();
        let skip = match rest {
            [b'\r', b'\n', ..] => 2,
            [first, ..] if is_whitespace(*first) => 1,
            _ => 0,
        };
        let rest = &rest[skip..];
        let (length, end) = match self.inline_data_end(ctx, &dict, rest, more)? {
            InlineEnd::Found(length, end) => (length, end),
            InlineEnd::Unknown => return Ok(false),
            InlineEnd::Missing => {
                lexer.set_pos(start + skip + rest.len());
                return Err(bad("inline image without EI"));
            }
        };
        lexer.set_pos(start + skip + end);
        if ctx.hidden == 0 {
            let data = ImageData::Inline(&dict, &rest[..length]);
            let image = Image::load(&self.loader, data, Some(&ctx.resources))?;
            self.draw_image(ctx, &mut Rc::new(image))?;
        }
        Ok(true)
    }

    /// Dictionary of an inline image, up to its `ID`.
    fn inline_dict(&self, lexer: &mut Lexer<'_>) -> NovaResult<PdfDict> {
        let mut dict = PdfDict::new();
        loop {
            match lexer.next_token()? {
                Token::Keyword(b"ID") => return Ok(dict),
                Token::Eof => return Err(bad("inline image without data")),
                Token::Name(key) => {
                    let key = full_key(&key).to_vec();
                    let value = match lexer.next_token()? {
                        Token::Keyword(b"ID") => return Ok(dict),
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
    }

    /// Length of the data of an inline image and position after its `EI`.
    ///
    /// The data may contain the bytes `EI`, so the candidates are checked against the length that
    /// the dictionary implies, decoding the data when it is encoded. With `more`, `data` is the
    /// start of something longer.
    fn inline_data_end(
        &self,
        ctx: &Ctx,
        dict: &PdfDict,
        data: &[u8],
        more: bool,
    ) -> NovaResult<InlineEnd> {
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
            is_end(length + blank).then_some(InlineEnd::Found(length, length + blank + 2))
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
        // White space, `EI` and the byte that shows where the operator ends.
        if more && exact.is_some_and(|length| length.saturating_add(16 + 3) > data.len()) {
            return Ok(InlineEnd::Unknown);
        }
        if let Some(end) = exact.and_then(end_after) {
            return Ok(end);
        }

        let candidates = (0..data.len().saturating_sub(1))
            .filter(|&at| is_end(at) && (at == 0 || is_whitespace(data[at - 1])));
        let mut first = None;
        let mut attempts = 0;
        for at in candidates.take(MAX_INLINE_ATTEMPTS) {
            if more && at + 2 >= data.len() {
                break;
            }
            attempts += 1;
            let length = at.saturating_sub(1);
            let end = InlineEnd::Found(length, at + 2);
            if !encoded {
                if expected.is_none_or(|e| length >= e) {
                    return Ok(end);
                }
                first.get_or_insert(end);
                continue;
            }
            self.work.charge(length as u64 * 4)?;
            let source = ImageData::Inline(dict, &data[..length]);
            match source.decoded_len(&self.loader) {
                Ok(n) if expected.is_none_or(|e| n >= e) => return Ok(end),
                Err(e) if is_fatal(&e) => return Err(e),
                _ => {
                    first.get_or_insert(end);
                }
            }
        }
        if more && attempts < MAX_INLINE_ATTEMPTS {
            return Ok(InlineEnd::Unknown);
        }
        Ok(first.unwrap_or(InlineEnd::Missing))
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
        self.paint_mask(ctx, CoverageMask { rect, alpha }, *offset, false)?;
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

    /// Pixels and warnings of a page whose content is `content`, read by windows of `window`
    /// bytes, or whole if it is zero.
    fn picture(content: &[u8], window: usize) -> (Vec<u8>, Vec<String>) {
        let doc = document("", &chain(1, 1));
        let mut renderer = Renderer::new(&doc, IRect::new(0, 0, 40, 40)).unwrap();
        let resources = doc.page(0).unwrap().resources.clone();
        let gs = GraphicsState::new(
            Matrix::new(4.0, 0.0, 0.0, 4.0, 0.0, 0.0),
            Clip::rect(renderer.device),
        );
        let mut ctx = Ctx::new(gs, Rc::new(Resources::new(resources)), Tiles::single());
        match window {
            0 => renderer.run_nested(None, &mut ctx, content),
            _ => renderer.run_long(&mut ctx, &mut &content[..], window),
        }
        .unwrap();
        let empty = Layer::isolated(IRect::EMPTY, &renderer.budget).unwrap();
        let layer = std::mem::replace(&mut renderer.layer, empty);
        let pixmap = layer.print(&renderer.budget, &renderer.work).unwrap();
        (pixmap.rgb, renderer.warnings)
    }

    #[test]
    fn content_can_be_cut_anywhere() {
        let cases: [&[u8]; 10] = [
            b"q 1 0 0 rg 0 0 5 5 re f Q % a comment ( with < things\n0 0 1 rg 5.25 5 +4 -.5 re\nf",
            // Strings and arrays with every kind of delimiter and escape.
            b"/Tag <</A [1 (a\\)(b\\051)) <41 4>] /B<<>>>> BDC 0 1 0 rg 1 1 3 3 re f* EMC\r",
            b"[1 2]0 d 0 0 1 RG 2 w 1 1 m 9 8 l S [] 0 d [(x\\\r\n) -2.5(y)] TJ 4 4 2 2 re f",
            // Data of an exact length that contain `EI`.
            b"q 5 0 0 5 1 1 cm BI /W 3 /H 3 /BPC 8 /CS /G ID \x20 EI EI  \xa0 EI Q 7 7 2 2 re f",
            b"q 5 0 0 5 1 1 cm BI/W 2/H 2/BPC 8/CS/RGB ID\r\nabcdefghijkl\nEI Q 7 7 2 2 re f",
            // Encoded data without a length, and with a false end.
            b"q 5 0 0 5 1 1 cm BI /W 2 /H 2 /BPC 8 /CS /G /F /AHx ID 10 40 80 c0> EI Q 7 7 2 2 re f",
            b"q 5 0 0 5 1 1 cm BI /W 2 /H 2 /BPC 8 /CS /G /F /AHx ID 10 EI 80 c0 ff> EI Q 1 0 0 rg \
              7 7 2 2 re f",
            // Damage: stray delimiters, unknown operators, missing operands, unterminated things.
            b"1 0 0 rg ) } 0 0 4 4 re f foo 1 2 m >> ] 5 /Name#20x gs 5 5 3 3 re f <</K [1 2} f (open",
            b"0 1 1 rg 0 0 9 9 re f BI /W 2 /H 2 /BPC 8 /CS /G ID ab 1 0 0 rg 0 0 3 3 re f",
            b"0 1 1 rg 0 0 9 9 re f BI /W 2 /H",
        ];
        for (i, content) in cases.iter().enumerate() {
            let whole = picture(content, 0);
            assert!(whole.0.iter().any(|v| *v != 255), "case {i}");
            for window in 1..=content.len() + 1 {
                let cut = picture(content, window);
                assert_eq!(cut.1, whole.1, "warnings of case {i}, {window} bytes");
                assert!(cut.0 == whole.0, "case {i}, {window} bytes");
            }
        }
    }

    #[test]
    fn a_long_token_needs_a_window_that_fits_in_the_limit() {
        let doc = document("", &chain(1, 1));
        let mut renderer = Renderer::new(&doc, IRect::new(0, 0, 10, 10)).unwrap();
        renderer.budget.max_stream_output_bytes = 1000;
        let mut run = |content: &[u8]| {
            let gs = GraphicsState::new(Matrix::IDENTITY, Clip::rect(renderer.device));
            let mut ctx = Ctx::new(gs, Rc::new(Resources::default()), Tiles::single());
            renderer.run_long(&mut ctx, &mut &content[..], 16)
        };
        let comment = |n: usize| {
            ["%", &"x".repeat(n), "\n0 0 1 1 re f"]
                .concat()
                .into_bytes()
        };
        // Much longer than the limit, in short tokens.
        run(&b"0 0 1 1 re f ".repeat(1000)).unwrap();
        run(&[b' '; 5000]).unwrap();
        run(&comment(500)).unwrap();
        let error = run(&comment(5000)).unwrap_err();
        assert!(matches!(error, NovaError::LimitExceeded(_)), "{error}");
    }
}
