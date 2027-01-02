//! Content stream interpreter (ISO 32000-1 §7.8.2 and Annex A).
//!
//! Errors in one object of the page skip that object and leave a warning. Exceeding a limit of the
//! [`Budget`] or failing to read the file abort the page: its result would not be reliable.

use crate::ahead::{DASH_COST, Done, Look, MAX_DASHES, Scene, Segment, Tint};
use crate::batch::{Chunk, Paint, PaintPool, SIMPLE};
use crate::clip::{EdgeCount, check_shape};
use crate::content::{
    Operand, Scanned, ShownText, forget_used, name, numbers, parse_operand, scan, skip_blank,
    string,
};
use crate::dots::{Line, Spacing, bounds_on, dot_rect, is_small, share_dot};
use crate::gallery::{Content, Gallery, ImageKey, Search, Watched};
use crate::gradient::Gradient;
use crate::image::{Image, ImageData};
use crate::ink::Ink;
use crate::knockout::{TextObject, may_change, steps_may_change};
use crate::ocg::OptionalContent;
use crate::pattern::{
    CellKey, CellTexture, Covered, Pattern, ShadingPattern, Tiles, corners, extent, polygon,
};
use crate::picture::{Picture, Place};
use crate::raster::{Canvas, CoverageMask, IRect, Winding, rasterize_mask};
use crate::resources::{ExtGState, ResourceLoader, Resources, WeightedCache};
use crate::reuse::{GroupKey, GroupTexture, GroupUse};
use crate::rope::{Rope, Strand};
use crate::shading::{Shading, render_shading};
use crate::shape::Shape;
use crate::state::{Clip, Color, GraphicsState, PatternPaint, SoftMask, StateStack, TextState};
use crate::stream::{CONTENT_AHEAD, ContentOutcome, ContentPart, ContentReader, read_ahead};
use crate::stroke::{Scratch, stroke};
use crate::tape::{Step, Tape, Tapes, read_tapes};
use crate::text::{Font, FontGlyphs, Glyph, Outline, OutlineFont, SharedFont, Type3Font};
use crate::texture::Compact;
use crate::transparency::{AlphaMeaning, Compositing, GroupKind, Layer, SoftMaskValues, Source};
use crate::work::{OPERATOR_COST, WorkMeter};
use nova_color::{BlendMode, ColorSpace};
use nova_core::path::{FillRule, LineCap, LineJoin, Path, PathVerb, StrokeStyle};
use nova_core::pool::default_threads;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_parse::lexer::{is_regular, is_whitespace};
use nova_parse::{
    Lexer, ObjRef, PageInfo, PdfDict, PdfDoc, PdfObj, PdfStream, RefMode, Token, parse_object_from,
};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::ops::Range;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::thread::Scope;

/// Work units charged for each content stream that starts to run.
const STREAM_COST: u64 = 2048;
/// Pages whose content takes more bytes than these in the file are run while they are decoded.
const MAX_STORED_CONTENT: u64 = 8 << 10;
/// Medium pages up to this stored size are decoded synchronously if their decoded size stays small,
/// avoiding spawning a reader thread and copying windows for ordinary pages.
const MAX_SYNC_STORED_CONTENT: u64 = 64 << 10;
const MAX_SYNC_DECODED_CONTENT: usize = 512 << 10;
/// Maximum indirect `/Resources` dictionaries cached by `ObjRef` in a session.
const MAX_CACHED_RESOURCES: usize = 512;
/// From this size the content is long, and it is better to take large pieces.
const LONG_CONTENT: u64 = 256 << 10;
/// Bytes of decoded content examined at once, when it is long and when it is not.
const LONG_WINDOW: usize = 1 << 19;
const SHORT_WINDOW: usize = 1 << 13;
/// Threads that read long content, and pieces of it that can wait to run.
const TAPE_READERS: usize = 6;
const TAPES_AHEAD: usize = 8;
/// Operands kept for an operator. None takes more than 33.
const MAX_OPERANDS: usize = 1024;
/// Limit of segments of one path, about 2 GB.
const MAX_PATH_VERBS: usize = 1 << 25;
/// Segments of a path that is moved instead of copied, and of one that is kept in pieces.
const HUGE_PATH: usize = 1 << 12;
const BIG_PATH: usize = 1 << 18;
/// Segments from which the edges of a clip are counted before making them.
const MIN_COUNTED_PATH: usize = 1 << 16;
const FORM_CACHE_BYTES: usize = 256 << 20;
const IMAGE_CACHE_BYTES: usize = 512 << 20;
/// Most bytes of the content of a form that is decoded before running it.
const MAX_FORM_IN_MEMORY: usize = 8 << 20;
/// Contents that run while other threads read them, one inside another. Deeper ones are decoded by
/// the thread that runs them, so that the number of threads does not grow with the depth.
const MAX_CONTENTS_AHEAD: usize = 3;
/// Contents that run one inside another. None of them is inside itself, so there is an end anyway:
/// what this limits is the stack, where the thread that paints has room for many more.
const MAX_NESTED_CONTENT: usize = 768;
/// Memory for what forms have painted, and length of the shortest form worth remembering.
const REPLAY_CACHE_BYTES: usize = 64 << 20;
const MIN_REPLAY_CONTENT: usize = 1024;
/// Memory for the cells of patterns drawn apart, and for groups.
const TEXTURE_CACHE_BYTES: usize = 256 << 20;
/// Everything kept from one page to the next is dropped when it may come to more than this.
const MAX_RETAINED_BYTES: usize = 64 << 20;
/// Soft masks kept, each one the size of the page.
const MAX_CACHED_MASKS: usize = 8;
const MAX_WARNINGS: usize = 100;
/// Positions tried when looking for the end of an inline image by decoding its data.
const MAX_INLINE_ATTEMPTS: usize = 16;
/// Bytes that have to look like content after an `EI` that is glued to the data.
const INLINE_LOOKAHEAD: usize = 16;

fn bad(message: impl Into<String>) -> NovaError {
    NovaError::Render(message.into())
}

/// Adds the segments of a strand to `out`.
fn unpack(strand: Arc<Strand>, out: &mut Vec<PathVerb>) {
    let mut rope = Rope::default();
    rope.push(strand);
    rope.unpack(out);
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
    /// To be decoded while they run, with the bytes to take at once.
    Parts(Vec<ContentPart>, usize),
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
    /// What goes before it if it is very long. The path is never empty then.
    rope: Rope,
    /// The pieces of `rope`.
    strands: Vec<Arc<Strand>>,
    /// `W` or `W*` seen since the last path-painting operator.
    pending_clip: Option<FillRule>,
    /// Open marked-content sequences, and whether each one hides its content.
    marked: Vec<bool>,
    pub(crate) hidden: usize,
    /// Glyphs added to the clipping path since `BT`, in device space.
    text_clip: Option<Path>,
    pub(crate) text: TextObject,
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
            rope: Rope::default(),
            strands: Vec::new(),
            pending_clip: None,
            marked: Vec::new(),
            hidden: 0,
            text_clip: None,
            text: TextObject::default(),
            compatibility: 0,
        }
    }

    /// Context of a stream invoked from this one.
    pub(crate) fn nested(&self, gs: GraphicsState, resources: Option<&Rc<Resources>>) -> Self {
        let resources = Rc::clone(resources.unwrap_or(&self.resources));
        let mut ctx = Self::new(gs, resources, self.tiles.clone());
        ctx.color_locked = self.color_locked;
        ctx
    }

    /// Leaves the whole path in the same place.
    fn gather_path(&mut self) {
        if !self.rope.is_empty() {
            let mut verbs = Vec::new();
            verbs.reserve_exact(self.rope.len() + self.path.verbs.len());
            self.rope = Rope::default();
            // Each one is released as soon as it has been copied.
            for strand in std::mem::take(&mut self.strands) {
                unpack(strand, &mut verbs);
            }
            verbs.append(&mut self.path.verbs);
            self.path.verbs = verbs;
        }
    }

    /// Moves the first `count` segments of the path to its rope.
    fn wind(&mut self, count: usize) {
        let segments = self.path.verbs.drain(..count);
        let strand = Arc::new(Strand::new(segments.as_slice()));
        drop(segments);
        self.strands.push(Arc::clone(&strand));
        self.rope.push(strand);
    }

    /// Appends many segments to the path, those of `strands` and `last`, and sets the start of its
    /// last subpath and its current point.
    fn add_strands(
        &mut self,
        strands: &[Arc<Strand>],
        last: &[PathVerb],
        start: Point,
        current: Point,
    ) {
        if !self.path.is_empty() {
            self.wind(self.path.verbs.len());
        }
        strands.iter().for_each(|s| self.rope.push(Arc::clone(s)));
        self.strands.extend_from_slice(strands);
        self.path.verbs.extend_from_slice(last);
        set_points(&mut self.path, start, current);
    }

    /// Fails if the path has so many edges that there is no memory for a clip made of them. Its
    /// segments, which take more, are not put together to know it.
    fn check_clip(&self, budget: &Budget) -> NovaResult<()> {
        if self.rope.len() + self.path.verbs.len() < MIN_COUNTED_PATH {
            return Ok(());
        }
        let mut count = EdgeCount::new(self.gs.clip.bounds, self.gs.ctm, budget);
        let mut verbs = Vec::new();
        for strand in &self.strands {
            verbs.clear();
            unpack(Arc::clone(strand), &mut verbs);
            count.add(&verbs)?;
        }
        count.add(&self.path.verbs)
    }

    /// Limits the length of the path, and the memory that it takes while it grows.
    fn check_path(&mut self) -> NovaResult<()> {
        let count = self.path.verbs.len();
        if self.rope.len() + count > MAX_PATH_VERBS {
            return Err(NovaError::LimitExceeded(
                "path has too many segments".into(),
            ));
        }
        if count >= BIG_PATH {
            // What comes next may depend on the last one.
            self.wind(count - 1);
        }
        Ok(())
    }

    /// Keeps the points of the path where they are after the matrix changes from `old`.
    fn keep_path_in_place(&mut self, old: Matrix) {
        if !self.path.is_empty()
            && old != self.gs.ctm
            && let Some(inverse) = self.gs.ctm.invert()
        {
            self.gather_path();
            self.path = self.path.transform(old.concat(inverse));
        }
    }
}

/// Form XObject (Table 95) ready to run.
pub(crate) struct Form {
    pub(crate) matrix: Matrix,
    pub(crate) bbox: Option<Rect>,
    pub(crate) group: Option<GroupKind>,
    /// Whether the `/Group` explicitly requests a subtractive CMYK compositing space
    /// (`Some(true)`), an additive space (`Some(false)`), or inherits (`None`).
    pub(crate) group_cmyk: Option<bool>,
    pub(crate) resources: Option<Rc<Resources>>,
    pub(crate) content: FormContent,
}

/// Content stream of a form.
pub(crate) enum FormContent {
    Memory(Vec<u8>),
    /// Long one, to be decoded each time that it runs.
    Stream(ContentPart),
}

impl FormContent {
    fn read(loader: &ResourceLoader<'_>, stream: &PdfStream) -> NovaResult<Self> {
        /// Most bytes that one may become with a single streamed filter.
        const MAX_RATIO: usize = 1032;
        let most = MAX_FORM_IN_MEMORY.min(loader.budget.max_stream_output_bytes);
        // Chained filters (e.g., `[/FlateDecode /FlateDecode]`) can expand far beyond `MAX_RATIO`.
        let multi_filter = matches!(
            stream.dict.get("Filter"),
            Some(PdfObj::Array(_) | PdfObj::Ref(_))
        );
        let part = (multi_filter || stream.data_len > (most / MAX_RATIO) as u64)
            .then(|| ContentPart::new(loader, stream))
            .filter(ContentPart::is_streamed);
        let Some(part) = part else {
            return loader.doc.stream_decoded_bytes(stream).map(Self::Memory);
        };
        if stream.data_len > LONG_CONTENT {
            return Ok(Self::Stream(part));
        }
        // Few bytes may still become too many.
        let mut content = Vec::new();
        let mut reader = part.open(loader.doc, false)?.take(most as u64 + 1);
        let result = reader.read_to_end(&mut content);
        if content.len() > most {
            return Ok(Self::Stream(part));
        }
        if result.is_err() {
            // The usual way decides what to do with damaged data.
            content = loader.doc.stream_decoded_bytes(stream)?;
        }
        Ok(Self::Memory(content))
    }

    /// Bytes that it keeps in memory.
    fn byte_size(&self) -> usize {
        match self {
            Self::Memory(content) => content.len(),
            Self::Stream(_) => 0,
        }
    }

    /// Whether what it paints is worth remembering.
    fn is_long(&self) -> bool {
        match self {
            Self::Memory(content) => content.len() >= MIN_REPLAY_CONTENT,
            Self::Stream(_) => true,
        }
    }
}

/// What a form without a group added to the batch, to add it again without running it.
struct Replay {
    /// Everything that the result depends on.
    from: Invocation,
    chunks: Vec<Arc<Chunk>>,
    work: u64,
    has_hairlines: bool,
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
    /// Area of the group that it paints on, and pixels there for each one of the page.
    rect: IRect,
    detail: f64,
    color_locked: bool,
    /// Resources of the invoking stream, if the form has none of its own.
    resources: Option<Rc<Resources>>,
    /// Streams and soft masks being run, which it cannot invoke, and how many more can be nested.
    active: Vec<ObjRef>,
    active_masks: Vec<ObjRef>,
    depth: usize,
}

impl Invocation {
    fn is_same(&self, other: &Self) -> bool {
        let Self {
            gs,
            rect,
            detail,
            color_locked,
            resources,
            active,
            active_masks,
            depth,
        } = self;
        let same_resources = match (resources, &other.resources) {
            (None, None) => true,
            (Some(a), Some(b)) => Rc::ptr_eq(a, b),
            _ => false,
        };
        *rect == other.rect
            && *detail == other.detail
            && *color_locked == other.color_locked
            && *active == other.active
            && *active_masks == other.active_masks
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
    detail: f64,
    has_hairlines: bool,
}

/// Image together with the resources that its colour space comes from, if it does not say it itself.
#[derive(Clone)]
struct KnownImage {
    image: Arc<Image>,
    resources: Option<Rc<Resources>>,
}

/// Font of the page that segments may use.
struct KnownFont {
    name: Vec<u8>,
    /// `None` if it could not be loaded.
    font: Option<Rc<Font>>,
    shared: Option<Arc<SharedFont>>,
}

/// Everything shared by the content streams of a page, and what is useful for the next ones.
pub(crate) struct Renderer<'a> {
    pub(crate) loader: ResourceLoader<'a>,
    pub(crate) budget: Budget,
    pub(crate) work: Arc<WorkMeter>,
    /// Surface being painted: the page or the innermost group.
    pub(crate) layer: Layer,
    /// Whole area of the device, which soft masks are rendered for.
    pub(crate) device: IRect,
    /// Pixels of the current device for each one of the page, per side: 1 except in what is drawn
    /// apart to be copied smaller, and infinity if only its average colour matters.
    pub(crate) detail: f64,
    pub(crate) warnings: Vec<String>,
    /// Problems found, whether or not they ended up in `warnings`.
    problems: u64,
    /// Streams that were not run because they were already running.
    pub(crate) refused: u64,
    /// Lines without width painted so far, or things that have some of them.
    pub(crate) hairlines: u64,
    optional_content: OptionalContent,
    pub(crate) layer_bytes: usize,
    /// Layers that enclose the current one, from the outermost one.
    below: Vec<Layer>,
    /// Streams being run, from the outermost one, to detect recursion. Those outside of the soft
    /// mask being rendered are not here, because the mask does not depend on where it is used.
    active: Vec<ObjRef>,
    /// Groups of the soft masks being rendered, from the outermost one, for the same reason.
    active_masks: Vec<ObjRef>,
    /// Of both.
    depth: usize,
    /// How many of them are being read by other threads.
    contents_ahead: usize,
    forms: WeightedCache<ObjRef, Rc<Form>>,
    images: WeightedCache<ImageKey, KnownImage>,
    /// Object references of images currently or recently cached, for fast gallery checks.
    known_image_refs: HashSet<ObjRef>,
    /// Persistent session worker pool and reusable rasterization buffers.
    pub(crate) pool: PaintPool,
    /// Images that are being decoded in other threads.
    gallery: Option<Arc<Gallery>>,
    masks: Vec<CachedMask>,
    replays: WeightedCache<ReplayKey, Rc<Replay>>,
    /// Cells of patterns and groups of this page drawn apart.
    pub(crate) cells: WeightedCache<CellKey, CellTexture>,
    pub(crate) groups: WeightedCache<GroupKey, GroupTexture>,
    /// Weak references to all live `Compact` plates allocated during this page.
    pub(crate) live_plates: Vec<Weak<Compact>>,
    pub(crate) group_uses: HashMap<ObjRef, GroupUse>,
    /// Work units that copying groups has avoided.
    pub(crate) work_avoided: u64,
    /// Estimation of the work of the groups that have been left to be painted later.
    pub(crate) work_waiting: u64,
    /// Resources of the last page, which usually serve for the next one too.
    page_resources: Option<Rc<Resources>>,
    /// Indirect `/Resources` dictionaries cached by reference across pages.
    resources_by_ref: HashMap<ObjRef, Rc<Resources>>,
    /// Buffer for the glyphs of a string.
    glyphs: Vec<Glyph>,
    /// Whether the batch is not going to be painted until the end of the segment that is running.
    is_in_segment: bool,
    /// Dashes painted since it started. If they are too many it does not wait that long. A segment
    /// like that never runs ahead, so it always gives the same result.
    dashes: usize,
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
impl<'a> Renderer<'a> {
    pub(crate) fn new(doc: &'a PdfDoc, device: IRect) -> NovaResult<Self> {
        let budget = *doc.budget();
        Ok(Self {
            loader: ResourceLoader::new(doc, budget),
            layer: Layer::isolated(device, &budget)?,
            work: Arc::default(),
            device,
            detail: 1.0,
            warnings: Vec::new(),
            problems: 0,
            refused: 0,
            hairlines: 0,
            optional_content: OptionalContent::from_catalog(doc),
            layer_bytes: 0,
            below: Vec::new(),
            active: Vec::new(),
            active_masks: Vec::new(),
            depth: 0,
            contents_ahead: 0,
            forms: WeightedCache::new(FORM_CACHE_BYTES),
            images: WeightedCache::new(IMAGE_CACHE_BYTES),
            known_image_refs: HashSet::new(),
            pool: PaintPool::new(),
            gallery: None,
            masks: Vec::new(),
            replays: WeightedCache::new(REPLAY_CACHE_BYTES),
            cells: WeightedCache::new(TEXTURE_CACHE_BYTES.min(budget.max_memory_bytes)),
            groups: WeightedCache::new(TEXTURE_CACHE_BYTES.min(budget.max_memory_bytes)),
            live_plates: Vec::new(),
            group_uses: HashMap::new(),
            work_avoided: 0,
            work_waiting: 0,
            page_resources: None,
            resources_by_ref: HashMap::new(),
            glyphs: Vec::new(),
            is_in_segment: false,
            dashes: 0,
            budget,
        })
    }

    /// Gets ready for another page on a new surface. Only what does not depend on the page stays,
    /// so pages come out the same in any order.
    pub(crate) fn start_page(&mut self, device: IRect) -> NovaResult<()> {
        let retained = self.loader.retained();
        if retained > MAX_RETAINED_BYTES {
            let mut fresh = Self::new(self.loader.doc, device)?;
            std::mem::swap(&mut self.pool, &mut fresh.pool);
            *self = fresh;
            return Ok(());
        }
        self.layer = Layer::isolated(device, &self.budget)?;
        self.device = device;
        self.detail = 1.0;
        self.work = Arc::default();
        self.warnings.clear();
        self.problems = 0;
        self.layer_bytes = 0;
        self.active.clear();
        self.active_masks.clear();
        self.depth = 0;
        self.contents_ahead = 0;
        // Rendering them is part of the work of each page.
        self.masks.clear();
        self.cells = WeightedCache::new(TEXTURE_CACHE_BYTES.min(self.budget.max_memory_bytes));
        self.groups = WeightedCache::new(TEXTURE_CACHE_BYTES.min(self.budget.max_memory_bytes));
        self.live_plates.clear();
        self.group_uses.clear();
        self.work_avoided = 0;
        self.work_waiting = 0;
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
        let resources = if let Some(r) = page.resources_ref
            && let Some(cached) = self.resources_by_ref.get(&r)
        {
            Rc::clone(cached)
        } else {
            let res = match known.filter(|r| r.is_for(&page.resources)) {
                Some(known) => known,
                None => Rc::new(Resources::new(page.resources.clone())),
            };
            if let Some(r) = page.resources_ref {
                if self.resources_by_ref.len() >= MAX_CACHED_RESOURCES {
                    self.resources_by_ref.clear();
                }
                self.resources_by_ref.insert(r, Rc::clone(&res));
            }
            res
        };
        let page_cmyk = group
            .as_dict()
            .and_then(|g| self.group_is_cmyk(g, &resources))
            .unwrap_or(false)
            && self.loader.may_blend(&resources);
        self.page_resources = Some(Rc::clone(&resources));
        let mut ctx = Ctx::new(gs, resources, Tiles::single());
        let has_annots = self
            .loader
            .doc
            .dict_get(&page.page_dict, "Annots")
            .ok()
            .and_then(|a| a.as_array().map(|arr| !arr.is_empty()))
            .unwrap_or(false);
        if page_cmyk && knockout != Some(true) && !has_annots {
            self.layer.enable_cmyk(&self.budget)?;
            let bytes = self.layer.byte_size();
            self.work.charge(self.device.area() as u64)?;
            if self.layer_bytes.saturating_add(bytes) > self.budget.max_memory_bytes {
                return Err(NovaError::LimitExceeded(
                    "nested transparency groups need too much memory".into(),
                ));
            }
            self.layer_bytes += bytes;
            let result = self.run_page(&mut ctx, content);
            self.layer_bytes -= bytes;
            result?;
        } else if knockout == Some(true) || page_cmyk {
            let kind = GroupKind {
                isolated: true,
                knockout: knockout == Some(true),
            };
            let layer = self.nested_layer_with_cs(self.device, kind, page_cmyk)?;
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
        match (page.damaged_contents, streams.len()) {
            (0, _) => {}
            (_, 0) => return Err(bad("no content stream of the page can be read")),
            (1, _) => self.warn("page content: a stream that cannot be read is left out"),
            (n, _) => self.warn(format!(
                "page content: {n} streams that cannot be read are left out"
            )),
        }
        let stored = streams
            .iter()
            .fold(0u64, |n, s| n.saturating_add(s.data_len));
        if stored > MAX_STORED_CONTENT {
            let parts: Vec<ContentPart> = streams
                .iter()
                .filter(|s| s.data_len != 0)
                .map(|s| ContentPart::new(&self.loader, s))
                .collect();
            // Medium streams (8..64 KB compressed) almost always expand to <512 KB.
            // Try decoding them synchronously within a hard cap to avoid spawning a reader thread
            // and copying sliding windows; fall back to streaming on large or damaged streams.
            if stored <= MAX_SYNC_STORED_CONTENT && parts.iter().all(ContentPart::is_streamed) {
                let limit = MAX_SYNC_DECODED_CONTENT.min(self.budget.max_stream_output_bytes);
                let mut content = Vec::new();
                let mut ok = true;
                for part in &parts {
                    let Ok(reader) = part.open(self.loader.doc, false) else {
                        ok = false;
                        break;
                    };
                    let remaining = limit.saturating_sub(content.len()) as u64 + 1;
                    if reader.take(remaining).read_to_end(&mut content).is_err()
                        || content.len() > limit
                    {
                        ok = false;
                        break;
                    }
                    content.push(b' ');
                }
                if ok {
                    return Ok(PageContent::Whole(content));
                }
            }
            let window = match stored {
                LONG_CONTENT.. => LONG_WINDOW,
                _ => SHORT_WINDOW,
            };
            return Ok(PageContent::Parts(parts, window));
        }
        let mut content = Vec::new();
        for stream in &page.content_streams {
            // Empty content contributes no operators, even when the producer
            // retained a filter on the placeholder stream.
            if stream.data_len == 0 {
                continue;
            }
            match self.loader.doc.stream_decoded_bytes(stream) {
                Ok(part) => {
                    let total = content.len().saturating_add(part.len());
                    if total > self.budget.max_stream_output_bytes {
                        return Err(NovaError::LimitExceeded("page content too long".into()));
                    }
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
                }
            }
        }
        Ok(PageContent::Whole(content))
    }

    fn run_page(&mut self, ctx: &mut Ctx, content: PageContent) -> NovaResult<()> {
        let doc = self.loader.doc;
        let want_gallery = Gallery::is_worthwhile(
            doc,
            ctx.resources.dict(),
            |r| self.loader.has_font(r),
            |r| self.forms.contains_key(&r) || self.known_image_refs.contains(&r),
        );
        let (parts, window) = match content {
            PageContent::Whole(content) => {
                if !want_gallery {
                    return self.run_nested(None, ctx, &content);
                }
                let resources = ctx.resources.dict().clone();
                let fonts = self.loader.known_fonts();
                let search = Search {
                    doc,
                    resources: &resources,
                    ctm: ctx.gs.ctm,
                    budget: self.budget,
                    fonts: &fonts,
                };
                let copy = Content::Whole(&content);
                return std::thread::scope(|scope| {
                    self.with_gallery(scope, search, copy, |r| r.run_nested(None, ctx, &content))
                });
            }
            PageContent::Parts(parts, window) => (parts, window),
        };
        let outcome = Mutex::new(ContentOutcome::default());
        if !want_gallery {
            std::thread::scope(|scope| {
                let reader = ContentReader::new(doc, parts, true, &outcome);
                self.nested(None, |r| r.run_ahead(scope, ctx, reader, window))
            })?;
            return self.report_content("page content", outcome);
        }
        let resources = ctx.resources.dict().clone();
        let fonts = self.loader.known_fonts();
        let search = Search {
            doc,
            resources: &resources,
            ctm: ctx.gs.ctm,
            budget: self.budget,
            fonts: &fonts,
        };
        std::thread::scope(|scope| {
            let reader = ContentReader::new(doc, parts, true, &outcome);
            let (reader, copy) = Watched::new(reader, &search);
            self.with_gallery(scope, search, copy, |r| {
                r.nested(None, |r| r.run_ahead(scope, ctx, reader, window))
            })
        })?;
        self.report_content("page content", outcome)
    }

    /// Runs content while threads of `scope` read it, `window` bytes at a time.
    fn run_ahead<'s>(
        &mut self,
        scope: &'s Scope<'s, '_>,
        ctx: &mut Ctx,
        reader: impl Read + Send + 's,
        window: usize,
    ) -> NovaResult<()> {
        self.contents_ahead += 1;
        let readers = default_threads().saturating_sub(1).min(TAPE_READERS);
        let result = if window < LONG_WINDOW || readers < 2 {
            let mut content = read_ahead(scope, reader, window, CONTENT_AHEAD);
            self.run_long(ctx, &mut content, window)
        } else {
            let budget = self.budget;
            let mut tapes = read_tapes(scope, reader, window, TAPES_AHEAD, readers, budget);
            self.run_tapes(ctx, &mut tapes)
        };
        self.contents_ahead -= 1;
        result
    }

    /// Reports what was wrong with the data of some content that has run. Fatal errors abort;
    /// non-fatal stream errors become warnings.
    fn report_content(&mut self, what: &str, outcome: Mutex<ContentOutcome>) -> NovaResult<()> {
        let outcome = outcome.into_inner().unwrap_or_else(PoisonError::into_inner);
        for e in outcome.errors {
            if is_fatal(&e) {
                return Err(e);
            }
            self.warn(format!("{what}: {e}"));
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
        // The appearance is a form, which may be in a group of its own (§8.11.3.3). If it is hidden,
        // there is no need to decode it.
        if !self.is_visible(stream.dict.get("OC")) {
            return Ok(());
        }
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

    /// Runs `f` while the images that `content` draws and the fonts that it uses are loaded in other
    /// threads.
    fn with_gallery<'scope, 'env: 'scope>(
        &mut self,
        scope: &'scope Scope<'scope, 'env>,
        search: Search<'env>,
        content: Content<'env>,
        f: impl FnOnce(&mut Self) -> NovaResult<()>,
    ) -> NovaResult<()> {
        /// Closes a gallery whatever happens, because its threads are waited for.
        struct Opened(Arc<Gallery>);
        impl Drop for Opened {
            fn drop(&mut self) {
                self.0.close();
            }
        }
        let known = self.images.keys().copied();
        let opened = Gallery::open(scope, search, content, known).map(Opened);
        self.gallery = opened.as_ref().map(|opened| Arc::clone(&opened.0));
        self.loader.set_gallery(self.gallery.clone());
        let result = f(self);
        self.gallery = None;
        self.loader.set_gallery(None);
        result
    }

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

    /// Runs the content of a form. A long one runs while it is decoded, up to its first damage.
    pub(crate) fn run_content(
        &mut self,
        key: Option<ObjRef>,
        ctx: &mut Ctx,
        content: &FormContent,
    ) -> NovaResult<()> {
        let part = match content {
            FormContent::Memory(content) => return self.run_nested(key, ctx, content),
            FormContent::Stream(part) => part,
        };
        let doc = self.loader.doc;
        let outcome = Mutex::new(ContentOutcome::default());
        let in_parallel = self.contents_ahead < MAX_CONTENTS_AHEAD;
        self.nested(key, |r| {
            let parts = vec![part.clone()];
            let mut reader = ContentReader::new(doc, parts, in_parallel, &outcome);
            match in_parallel {
                true => std::thread::scope(|scope| r.run_ahead(scope, ctx, reader, LONG_WINDOW)),
                false => r.run_long(ctx, &mut reader, LONG_WINDOW),
            }
        })?;
        self.report_content("form", outcome)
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
            self.refused += 1;
            return Err(bad(format!("object {key} contains itself")));
        }
        if self.depth >= MAX_NESTED_CONTENT {
            return Err(NovaError::LimitExceeded("content nested too deep".into()));
        }
        self.work.charge(STREAM_COST)?;
        self.depth += 1;
        self.active.extend(key);
        let is_in_segment = std::mem::take(&mut self.is_in_segment);
        let result = f(self);
        self.is_in_segment = is_in_segment;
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
            forget_used(&mut window, used);
            // A token longer than the window needs a larger one. The start of a comment has to leave
            // some room.
            size = usual.max(2).max(window.len() * 2);
            if size > self.budget.max_stream_output_bytes {
                return Err(NovaError::LimitExceeded("page content too long".into()));
            }
        }
    }

    /// Runs content that other threads read. The result is that of [`Renderer::run_long`].
    fn run_tapes(&mut self, ctx: &mut Ctx, tapes: &mut Tapes) -> NovaResult<()> {
        let mut operands = Vec::new();
        // Text to run as such, and how long it has to be for that to be of any use.
        let mut rest = Vec::new();
        let mut needed = 0;
        let mut fonts = Vec::new();
        tapes.publish(self.scene(ctx, &fonts));
        while let Some(mut tape) = tapes.next()? {
            self.work.charge(tape.text.len() as u64)?;
            // Tapes start where a token does only if nothing is left from the previous one.
            let done = match rest.is_empty() {
                true => {
                    let segments = std::mem::take(&mut tape.segments);
                    if self.run_tape(ctx, &tape, segments, &fonts, &mut operands)? {
                        // The next ones will probably be like the last one.
                        self.share_fonts(ctx, &tape.wanted, &mut fonts);
                        tapes.publish(self.scene(ctx, &fonts));
                    }
                    tape.end
                }
                false => 0,
            };
            rest.extend_from_slice(&tape.text[done..]);
            tapes.give_back(tape);
            if rest.is_empty() || rest.len() < needed {
                continue;
            }
            let used = self.run(ctx, &rest, &mut operands, true)?;
            forget_used(&mut rest, used);
            needed = if used == 0 { rest.len() * 2 } else { 0 };
            if needed > self.budget.max_stream_output_bytes {
                return Err(NovaError::LimitExceeded("page content too long".into()));
            }
        }
        self.run(ctx, &rest, &mut operands, false)?;
        Ok(())
    }

    /// What the next segments will be painted with, if they can run ahead.
    fn scene(&mut self, ctx: &Ctx, fonts: &[KnownFont]) -> Option<Scene> {
        let gs = &*ctx.gs;
        let text = &gs.text;
        self.runs_segments(ctx).then(|| Scene {
            look: Look {
                ctm: gs.ctm,
                fill: Tint::of(&gs.fill),
                stroke: Tint::of(&gs.stroke),
                style: gs.stroke_style.clone(),
                spacing: spacing(text),
                leading: text.leading,
                font: None,
                text: None,
            },
            clip: gs.clip.clone(),
            surface: self.layer.rect(),
            fonts: fonts
                .iter()
                .map(|f| (f.name.clone(), f.shared.clone()))
                .collect(),
        })
    }

    /// Whether segments that ran ahead may be right.
    fn runs_segments(&mut self, ctx: &Ctx) -> bool {
        let gs = &*ctx.gs;
        ctx.hidden == 0
            && !ctx.color_locked
            && gs.is_opaque(true)
            && gs.text.render_mode == 0
            && self.detail == 1.0
            && ctx.tiles.is_single()
            && self.layer.batch().is_some()
            // Segments only know the device spaces as such.
            && !self.loader.has_default_spaces(&ctx.resources)
    }

    /// Adds fonts to those that segments can use.
    fn share_fonts(&self, ctx: &Ctx, names: &[Vec<u8>], fonts: &mut Vec<KnownFont>) {
        /// Shared fonts are looked for one by one.
        const MAX_FONTS: usize = 64;
        for name in names {
            if fonts.len() >= MAX_FONTS || fonts.iter().any(|f| f.name == *name) {
                continue;
            }
            let font = self.loader.named_font(&ctx.resources, name).ok();
            fonts.push(KnownFont {
                name: name.clone(),
                shared: font.as_ref().and_then(|f| f.share(&self.budget)),
                font,
            });
        }
    }

    /// Whether the state in which a segment ran ahead is the current one. The step `end` of `tape`
    /// comes after it.
    fn is_right(&mut self, ctx: &Ctx, done: &Done, tape: &Tape, end: usize) -> bool {
        let gs = &*ctx.gs;
        let (scene, used) = (&done.scene, done.used);
        let look = &scene.look;
        let fill = Tint::of(&gs.fill);
        let has_same_space = |known: &Option<Tint>| match (known, &fill) {
            (Some(known), Some(fill)) => known.is_like(fill),
            _ => false,
        };
        self.runs_segments(ctx)
            && ctx.path.is_empty()
            && ctx.pending_clip.is_none()
            && ctx.text_clip.is_none()
            // Strings that wait for the end of their text object are not for segments.
            && !ctx.text.waits()
            && !(done.in_text == Some(true)
                && gs.text_knockout
                && self.loader.may_show_through(&ctx.resources)
                && steps_may_change(tape, end))
            && scene.surface == self.layer.rect()
            && look.ctm == gs.ctm
            && scene.clip.is(&gs.clip)
            && (!used.fill || has_same_space(&look.fill))
            && (!done.inherits_fill || fill.is_some_and(|fill| fill.visible().is_some()))
            && (!used.stroke || look.stroke.is_some() && look.stroke == Tint::of(&gs.stroke))
            // Segments do not apply device-dependent stroke adjustment.
            && (!used.style || !gs.stroke_adjust && look.style == gs.stroke_style)
            && (!used.spacing
                || look.spacing == spacing(&gs.text) && look.leading == gs.text.leading)
    }

    /// Does what a segment did ahead.
    fn accept(&mut self, ctx: &mut Ctx, done: Done, fonts: &[KnownFont]) -> NovaResult<()> {
        self.work.charge(done.work)?;
        let gs = ctx.gs.edit();
        let inherited = Tint::of(&gs.fill).and_then(|fill| fill.visible());
        let (look, set) = (done.look, done.set);
        gs.ctm = look.ctm;
        if let (true, Some(tint)) = (set.fill, look.fill) {
            tint.copy_to(&mut gs.fill, &self.budget)?;
        }
        if let (true, Some(tint)) = (set.stroke, look.stroke) {
            tint.copy_to(&mut gs.stroke, &self.budget)?;
        }
        if set.style {
            gs.stroke_style = look.style;
        }
        let text = &mut gs.text;
        if set.spacing {
            text.char_space = look.spacing.char_space;
            text.word_space = look.spacing.word_space;
            text.h_scale = look.spacing.h_scale;
            text.rise = look.spacing.rise;
            text.leading = look.leading;
        }
        if let Some((at, size)) = look.font {
            text.font = fonts.get(at).and_then(|f| f.font.clone());
            text.font_size = size;
        }
        if let Some((tm, tlm)) = look.text {
            (text.tm, text.tlm) = (tm, tlm);
        }
        match done.in_text {
            Some(true) => ctx.text = TextObject::opaque(ctx.gs.text_knockout),
            Some(false) => ctx.text = TextObject::default(),
            None => {}
        }
        if let Some(batch) = self.layer.batch() {
            batch.append(done.batch, inherited.unwrap_or_default());
        }
        Ok(())
    }

    /// Runs the steps of a tape, except for the segments that already ran. `operands` holds the
    /// ones read for the next operator. Returns whether some segment had to run again.
    fn run_tape(
        &mut self,
        ctx: &mut Ctx,
        tape: &Tape,
        segments: Vec<Segment>,
        fonts: &[KnownFont],
        operands: &mut Vec<Operand<'static>>,
    ) -> NovaResult<bool> {
        let mut args: Vec<Operand<'_>> = std::mem::take(operands);
        let mut work = 0;
        let mut at = 0;
        let mut missed = false;
        for Segment { steps, done } in segments {
            self.run_steps(ctx, tape, at..steps.start, &mut args, &mut work)?;
            at = steps.end;
            // Nothing in the result may depend on whether it ran ahead.
            if let Some(batch) = self.layer.batch() {
                batch.close();
            }
            match done.filter(|done| self.is_right(ctx, done, tape, steps.end)) {
                Some(done) => self.accept(ctx, done, fonts)?,
                None => {
                    missed = true;
                    self.is_in_segment = true;
                    self.dashes = 0;
                    let result = self.run_steps(ctx, tape, steps, &mut args, &mut work);
                    self.is_in_segment = false;
                    result?;
                }
            }
            if let Some(batch) = self.layer.batch() {
                batch.close();
            }
            self.paint_if_full()?;
        }
        self.run_steps(ctx, tape, at..tape.steps.len(), &mut args, &mut work)?;
        self.work.charge(work)?;
        for operand in tape.operands(&tape.left) {
            push_operand(&mut args, operand);
        }
        operands.extend(args.into_iter().map(Operand::into_owned));
        Ok(missed)
    }

    /// Runs some steps of a tape. `args` holds the operands read for the next operator, and `work`
    /// is that of the last ones.
    fn run_steps<'t>(
        &mut self,
        ctx: &mut Ctx,
        tape: &'t Tape,
        steps: Range<usize>,
        args: &mut Vec<Operand<'t>>,
        work: &mut u64,
    ) -> NovaResult<()> {
        let end = steps.end;
        let mut steps = tape.steps[steps].iter().peekable();
        while let Some(step) = steps.next() {
            let (at, length, range) = match step {
                Step::Operator {
                    at,
                    length,
                    operands,
                    ..
                } => (*at, *length, operands),
                Step::Path(path) => {
                    let path = tape.path(*path);
                    let (start, current) = (path.start, path.current);
                    *work += u64::from(path.operators) * OPERATOR_COST;
                    let verbs = tape.verbs(path);
                    if path.has_strands() {
                        ctx.add_strands(tape.strands(path), verbs, start, current);
                        ctx.check_path()?;
                        continue;
                    }
                    // Most paths are painted at once, without having to be kept.
                    if let Some(Step::Operator { at, length, op, .. }) = steps.peek()
                        && let operator = tape.name(*at, *length)
                        && let Some((fill, stroke)) = op.painting()
                        && ctx.path.is_empty()
                        && ctx.pending_clip.is_none()
                    {
                        steps.next();
                        self.charge_operator(operator, work)?;
                        if ctx.hidden == 0 {
                            self.paint_text(ctx)?;
                            let result = self.paint_shape(ctx, verbs, fill, stroke);
                            self.report(operator, result)?;
                        }
                        args.clear();
                        continue;
                    }
                    ctx.path.verbs.extend_from_slice(verbs);
                    set_points(&mut ctx.path, start, current);
                    ctx.check_path()?;
                    continue;
                }
            };
            for operand in tape.operands(range) {
                push_operand(args, operand);
            }
            let operator = tape.name(at, length);
            self.charge_operator(operator, work)?;
            let result = self.operator(ctx, operator, args);
            self.report(operator, result)?;
            if ctx.text.is_undecided() {
                ctx.text.decide(steps_may_change(tape, end - steps.len()));
            }
            args.clear();
        }
        Ok(())
    }

    /// Runs the operators of `content`. `operands` holds the ones read for the next operator.
    ///
    /// With `more`, `content` is the start of something longer. The run stops at the first token
    /// that could be different when seeing the rest, and returns its position.
    fn run(
        &mut self,
        ctx: &mut Ctx,
        content: &[u8],
        operands: &mut Vec<Operand<'static>>,
        more: bool,
    ) -> NovaResult<usize> {
        // Work of the last operators.
        let mut work = 0;
        let mut args: Vec<Operand<'_>> = std::mem::take(operands);
        let result = self.run_operators(ctx, content, &mut args, more, &mut work);
        operands.extend(args.into_iter().map(Operand::into_owned));
        self.work.charge(work)?;
        if !more && result.is_ok() {
            // The text object may lack its end.
            self.paint_text(ctx)?;
        }
        result
    }

    fn run_operators<'c>(
        &mut self,
        ctx: &mut Ctx,
        content: &'c [u8],
        operands: &mut Vec<Operand<'c>>,
        more: bool,
        work: &mut u64,
    ) -> NovaResult<usize> {
        let mut lexer = Lexer::new(content);
        loop {
            // Most tokens are read here.
            let mut at = lexer.pos();
            while let Some((scanned, next)) = scan(content, at) {
                match scanned {
                    Scanned::Operand(operand) => push_operand(operands, operand),
                    Scanned::Operator(b"BI") => break,
                    Scanned::Operator(operator) => {
                        self.charge_operator(operator, work)?;
                        let result = self.operator(ctx, operator, operands);
                        self.report(operator, result)?;
                        if ctx.text.is_undecided() {
                            ctx.text.decide(may_change(&content[next..]));
                        }
                        operands.clear();
                    }
                }
                at = next;
            }
            // White space and comments can be forgotten, but not the start of a comment that goes on:
            // its rest would look like tokens.
            let start = skip_blank(content, at);
            lexer.set_pos(start);
            let token = lexer.next_token();
            // Reading a token always looks at the byte after it, except when a delimiter ends it.
            if more && lexer.pos() >= content.len() {
                return Ok(start);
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
                    self.charge_operator(operator, work)?;
                    let result = if operator == b"BI" {
                        self.paint_text(ctx)?;
                        match self.inline_image(ctx, &mut lexer, more) {
                            Ok(false) => return Ok(start),
                            result => result.map(|_| ()),
                        }
                    } else {
                        self.operator(ctx, operator, operands)
                    };
                    self.report(operator, result)?;
                    if ctx.text.is_undecided() {
                        ctx.text.decide(may_change(lexer.rest()));
                    }
                    operands.clear();
                    continue;
                }
                Token::ArrayEnd | Token::DictEnd => continue,
                first => {
                    let object = parse_operand(&mut lexer, first, &self.budget, more);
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
            push_operand(operands, Operand::Object(operand));
        }
    }

    /// Charges the work of an operator, now or together with that of the next ones.
    fn charge_operator(&self, operator: &[u8], work: &mut u64) -> NovaResult<()> {
        *work += OPERATOR_COST;
        // The work of what is invoked is measured.
        if *work >= 256 * OPERATOR_COST || operator == b"Do" {
            self.work.charge(std::mem::take(work))?;
        }
        Ok(())
    }

    /// Turns the error of an operator into a warning unless it is fatal.
    pub(crate) fn report(&mut self, operator: &[u8], result: NovaResult<()>) -> NovaResult<()> {
        match result {
            Err(e) if !is_fatal(&e) => {
                self.warn(format!("{}: {e}", String::from_utf8_lossy(operator)));
                Ok(())
            }
            other => other,
        }
    }

    /// Runs `f` with `layer` as the surface to paint on, and gives it back.
    pub(crate) fn on_layer(
        &mut self,
        layer: Layer,
        f: impl FnOnce(&mut Self) -> NovaResult<()>,
    ) -> NovaResult<Layer> {
        let bytes = layer.byte_size();
        self.work.charge(layer.rect().area() as u64)?;
        if self.layer_bytes.saturating_add(bytes) > self.budget.max_memory_bytes {
            return Err(NovaError::LimitExceeded(
                "nested transparency groups need too much memory".into(),
            ));
        }
        self.layer_bytes += bytes;
        self.below.push(std::mem::replace(&mut self.layer, layer));
        let result = f(self);
        // Which error is reported does not depend on how fast each thread is.
        let result = self.layer.settle().and(result);
        self.layer_bytes -= bytes;
        let Some(parent) = self.below.pop() else {
            return Err(bad("transparency group without a parent")); // it was there
        };
        let layer = std::mem::replace(&mut self.layer, parent);
        result.map(|()| layer)
    }

    /// Paints what is waiting in the current layer.
    fn flush(&mut self) -> NovaResult<()> {
        self.reach_backdrop()?;
        self.layer.flush(&self.budget, &self.work)
    }

    /// Gives the current layer the pixels below it if it does not have them yet.
    fn reach_backdrop(&mut self) -> NovaResult<()> {
        let mut from = self.below.len();
        while from > 0 && self.below.get(from).unwrap_or(&self.layer).lacks_backdrop() {
            from -= 1;
        }
        for i in from..self.below.len() {
            let (enclosing, inside) = self.below.split_at_mut(i + 1);
            let above = inside.first_mut().unwrap_or(&mut self.layer);
            enclosing[i].flush(&self.budget, &self.work)?;
            above.copy_backdrop(&enclosing[i], &self.budget)?;
        }
        Ok(())
    }

    /// Pixels of a group nested in the current one, and its shape if it is needed.
    pub(crate) fn finish(
        &mut self,
        mut layer: Layer,
    ) -> NovaResult<(Canvas, Option<CoverageMask>)> {
        self.work.charge(layer.rect().area() as u64 * 3)?;
        if layer.lacks_backdrop() {
            self.flush()?;
            layer.copy_backdrop(&self.layer, &self.budget)?;
        }
        layer.flush(&self.budget, &self.work)?;
        Ok(layer.finish())
    }

    /// Runs `f` with `layer` as the surface to paint on and returns the result of the group.
    pub(crate) fn in_layer(
        &mut self,
        layer: Layer,
        f: impl FnOnce(&mut Self) -> NovaResult<()>,
    ) -> NovaResult<(Canvas, Option<CoverageMask>)> {
        let layer = self.on_layer(layer, f)?;
        self.finish(layer)
    }

    /// Paints with the state `gs` a group whose elements are what `f` paints on `layer`. If they
    /// can wait to be painted, so does the group.
    pub(crate) fn paint_group(
        &mut self,
        gs: &GraphicsState,
        layer: Layer,
        coverage: Option<Covered>,
        alpha: f64,
        f: impl FnOnce(&mut Self) -> NovaResult<()>,
    ) -> NovaResult<()> {
        let rect = layer.rect();
        let sees_below = layer.lacks_backdrop();
        let layer = self.on_layer(layer, f)?;
        let layer = if self.layer.batch().is_some() {
            match layer.into_waiting() {
                Ok(waiting) if waiting.is_empty() => return Ok(()),
                Ok(waiting) => {
                    let batch = self.layer.batch().unwrap();
                    let group = waiting.into_group(rect, sees_below, batch);
                    self.work_waiting = self.work_waiting.saturating_add(group.cost() as u64);
                    return self.paint_ink(gs, Ink::Group(group), coverage, alpha);
                }
                Err(layer) => *layer,
            }
        } else {
            layer
        };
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
            return self.composite(gs, source, coverage.as_ref().map(|c| &c.mask), alpha);
        }
        let (canvas, shape) = self.finish(layer)?;
        match &shape {
            None => self.paint_canvas(gs, canvas, coverage, alpha),
            Some(shape) => {
                let source = Source::Raster(&canvas, AlphaMeaning::Both(shape));
                self.composite(gs, source, coverage.as_ref().map(|c| &c.mask), alpha)
            }
        }
    }

    /// Paints some pixels whose alpha is their shape, through a mask if there is one.
    pub(crate) fn paint_canvas(
        &mut self,
        gs: &GraphicsState,
        canvas: Canvas,
        coverage: Option<Covered>,
        alpha: f64,
    ) -> NovaResult<()> {
        if self.layer.batch().is_some() {
            return self.paint_ink(gs, Ink::Canvas(canvas), coverage, alpha);
        }
        let source = Source::Raster(&canvas, AlphaMeaning::Shape);
        self.composite(gs, source, coverage.as_ref().map(|c| &c.mask), alpha)
    }

    /// Adds to the batch, which must exist, something that has its own colours.
    fn paint_ink(
        &mut self,
        gs: &GraphicsState,
        ink: Ink,
        coverage: Option<Covered>,
        alpha: f64,
    ) -> NovaResult<()> {
        let clip = self.clip_of(gs)?;
        let window = clip.bounds.intersect(self.layer.rect());
        let window = window.intersect(ink.rect());
        if window.is_empty() || alpha <= 0.0 {
            return Ok(());
        }
        let paint = Paint {
            rgb: [0.0; 3],
            alpha: alpha.min(1.0) as f32,
            mode: gs.blend_mode,
        };
        if let Some(batch) = self.layer.batch() {
            batch.with_ink(ink, |batch| match coverage {
                Some(covered) => covered.add_to(batch, &clip, window, paint),
                None => batch.window(&clip, window, paint),
            });
        }
        self.paint_if_full()
    }

    /// Clip for what is painted with the state `gs`, which includes its soft mask.
    fn clip_of(&mut self, gs: &GraphicsState) -> NovaResult<Clip> {
        let Some(mask) = &gs.soft_mask else {
            return Ok(gs.clip.clone());
        };
        if let Some((from, clip)) = &*mask.clip.borrow()
            && from.is(&gs.clip)
        {
            return Ok(clip.clone());
        }
        let Some(values) = self.soft_mask(gs)? else {
            return Ok(gs.clip.clone());
        };
        let clip = gs.clip.soften(&values);
        mask.clip.replace(Some((gs.clip.clone(), clip.clone())));
        Ok(clip)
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
        self.flush()?;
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

    fn soft_mask(&mut self, gs: &GraphicsState) -> NovaResult<Option<Arc<SoftMaskValues>>> {
        let Some(mask) = &gs.soft_mask else {
            return Ok(None);
        };
        let failed = || bad("object skipped because its soft mask could not be rendered");
        if let Some(values) = mask.values.get() {
            return values.clone().map(Some).ok_or_else(failed);
        }
        let known = self.masks.iter().find(|c| {
            c.device == self.device
                && c.detail == self.detail
                && Rc::ptr_eq(&c.mask.dict, &mask.dict)
                && c.mask.ctm == mask.ctm
                && Rc::ptr_eq(&c.mask.tiles.offsets, &mask.tiles.offsets)
        });
        let known = known.and_then(|c| Some((c.mask.values.get()?.clone(), c.has_hairlines)));
        let values = match known {
            Some((values, has_hairlines)) => {
                self.hairlines += u64::from(has_hairlines);
                values
            }
            None => {
                let group = mask.dict.group_ref;
                if group.is_some_and(|group| self.active_masks.contains(&group)) {
                    // It is only missing from what it is made of, so this is not to be remembered.
                    self.refused += 1;
                    self.warn("soft mask: it contains itself");
                    return Err(failed());
                }
                let hairlines = self.hairlines;
                self.active_masks.extend(group);
                // The group is painted apart from the object that it masks, even if they have
                // something in common (§11.5).
                let active = std::mem::take(&mut self.active);
                let result = self.render_soft_mask(mask);
                self.active = active;
                if group.is_some() {
                    self.active_masks.pop();
                }
                let rendered = match result {
                    Ok(values) => Some(Arc::new(values)),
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
                    detail: self.detail,
                    has_hairlines: hairlines != self.hairlines,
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
        let mask_cmyk = form.group_cmyk == Some(true) && self.loader.may_blend(&ctx.resources);
        let mask_knockout = form.group.is_some_and(|g| g.knockout);
        let layer = if mask_cmyk || mask_knockout {
            let root = Layer::isolated(ctx.gs.clip.bounds, &self.budget)?;
            let kind = GroupKind {
                isolated: true,
                knockout: mask_knockout,
            };
            root.nested_with_cs(ctx.gs.clip.bounds, kind, mask_cmyk, &self.budget)?
        } else {
            Layer::isolated(ctx.gs.clip.bounds, &self.budget)?
        };
        let rect = layer.rect();
        let layer = self.on_layer(layer, |r| {
            r.run_content(dict.group_ref, &mut ctx, &form.content)
        })?;
        let transfer = dict.transfer.as_deref();
        match layer.into_waiting() {
            Ok(group) => {
                let (budget, work) = (&self.budget, &self.work);
                SoftMaskValues::from_waiting(group, rect, dict.kind, transfer, budget, work)
            }
            Err(layer) => {
                let (canvas, _) = self.finish(*layer)?;
                SoftMaskValues::from_group(&canvas, dict.kind, transfer, &self.budget)
            }
        }
    }

    // ---- Operators ----------------------------------------------------------------------------

    fn operator(&mut self, ctx: &mut Ctx, operator: &[u8], args: &[Operand<'_>]) -> NovaResult<()> {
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
                let array = args.len().checked_sub(2).and_then(|i| args[i].array());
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
            b"sh" => {
                self.paint_text(ctx)?;
                self.shade(ctx, name(args)?)?;
            }
            b"Do" => {
                self.paint_text(ctx)?;
                self.external_object(ctx, name(args)?)?;
            }

            // Text.
            b"BT" => {
                let text = &mut ctx.gs.edit().text;
                text.tm = Matrix::IDENTITY;
                text.tlm = Matrix::IDENTITY;
                ctx.text_clip = None;
                self.begin_text(ctx)?;
            }
            b"ET" => {
                self.paint_text(ctx)?;
                ctx.text = TextObject::default();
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
                let font = args.len().checked_sub(2).and_then(|i| args[i].name());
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
            b"Tj" => self.show_items(ctx, [ShownText::Text(string(args)?)])?,
            b"'" => {
                next_line(ctx, 0.0, -ctx.gs.text.leading);
                self.show_items(ctx, [ShownText::Text(string(args)?)])?;
            }
            b"\"" => {
                let text = string(args)?;
                let [word_space, char_space] = numbers(&args[..args.len() - 1])?;
                let state = &mut ctx.gs.edit().text;
                state.word_space = word_space;
                state.char_space = char_space;
                next_line(ctx, 0.0, -ctx.gs.text.leading);
                self.show_items(ctx, [ShownText::Text(text)])?;
            }
            b"TJ" => {
                let items = args.last().and_then(Operand::shown);
                let items = items.ok_or_else(|| bad("operator needs an array"))?;
                self.show_items(ctx, items)?;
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
        ctx.check_path()
    }

    fn hides_content(&self, ctx: &Ctx, args: &[Operand<'_>]) -> bool {
        let [.., tag, properties] = args else {
            return false;
        };
        if tag.name() != Some(b"OC") {
            return false;
        }
        let named;
        let properties = match (properties.name(), properties) {
            (Some(name), _) => {
                match ctx.resources.entry(self.loader.doc, "Properties", name) {
                    Ok(entry) => named = entry,
                    Err(_) => return false,
                }
                &named
            }
            (None, direct) => match direct.object() {
                Some(direct) => direct,
                None => return false,
            },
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
        gs.stroke_adjust = params.stroke_adjust.unwrap_or(gs.stroke_adjust);
        gs.text_knockout = params.text_knockout.unwrap_or(gs.text_knockout);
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
                    clip: Default::default(),
                })
            });
        }
    }

    // ---- Colour -------------------------------------------------------------------------------

    fn color_operator(
        &mut self,
        ctx: &mut Ctx,
        operator: &[u8],
        args: &[Operand<'_>],
    ) -> NovaResult<()> {
        let stroke = operator[0].is_ascii_uppercase();
        let budget = &self.budget;
        let mut device = |space, components: &[f64]| {
            let default = self.loader.default_space(&space, &ctx.resources);
            let gs = ctx.gs.edit();
            let color = if stroke { &mut gs.stroke } else { &mut gs.fill };
            match default {
                Some(space) => *color = Color::new(space, components.to_vec(), budget)?,
                None => color.set_device(space, components, budget)?,
            }
            Ok(())
        };
        let color = match operator {
            b"G" | b"g" => return device(ColorSpace::DeviceGray, &numbers::<1>(args)?),
            b"RG" | b"rg" => return device(ColorSpace::DeviceRGB, &numbers::<3>(args)?),
            b"K" | b"k" => return device(ColorSpace::DeviceCMYK, &numbers::<4>(args)?),
            b"CS" | b"cs" => {
                let space = PdfObj::Name(name(args)?.to_vec());
                let space = self.loader.color_space(&space, Some(&ctx.resources))?;
                Color::initial(space, budget)?
            }
            _ => {
                let current = if stroke { &ctx.gs.stroke } else { &ctx.gs.fill };
                let space = Arc::clone(&current.space);
                if let Some(pattern) = args.last().and_then(Operand::name) {
                    self.pattern_color(ctx, space, pattern, &args[..args.len() - 1])?
                } else {
                    let count = space.num_components();
                    let first = args.len().checked_sub(count).filter(|_| count > 0);
                    let first = first.ok_or_else(|| bad("wrong number of colour components"))?;
                    let components = args[first..].iter().map(Operand::number);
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
        tint: &[Operand<'_>],
    ) -> NovaResult<Color> {
        let pattern = self.loader.named_pattern(&ctx.resources, name)?;
        let components: Vec<f64> = tint.iter().filter_map(Operand::number).collect();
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
        if fill.is_some() || stroke {
            self.paint_text(ctx)?;
        }
        if ctx.pending_clip.is_some() && ctx.tiles.is_single() {
            ctx.check_clip(&self.budget)?;
        }
        if !ctx.rope.is_empty() {
            // Dashes have to be counted first.
            let is_only_stroke = fill.is_none()
                && stroke
                && ctx.pending_clip.is_none()
                && ctx.gs.stroke_style.dash_array.is_empty();
            if is_only_stroke && ctx.hidden == 0 && self.can_wait(ctx, &ctx.gs.stroke) {
                let (mut rope, last) =
                    (std::mem::take(&mut ctx.rope), std::mem::take(&mut ctx.path));
                ctx.strands.clear();
                rope.push(Arc::new(Strand::new(&last.verbs)));
                return self.stroke_rope(ctx, rope);
            }
            ctx.gather_path();
        }
        let mut path = std::mem::take(&mut ctx.path);
        let clip = ctx.pending_clip.take();
        let mut result = Ok(());
        if ctx.hidden == 0 && !path.is_empty() {
            let is_last_use = clip.is_none() && fill.is_some() != stroke;
            if is_last_use && path.verbs.len() >= HUGE_PATH {
                return self.paint_huge(ctx, path, fill);
            }
        }
        // The clip changes after painting (§8.5.4), but what is painted may need to know it.
        let next = match clip.filter(|_| !path.is_empty()) {
            Some(rule) => {
                let device = path.transform(ctx.gs.ctm);
                Some(self.clipped(ctx, &device, Winding::Fill(rule)))
            }
            None => None,
        };
        if ctx.hidden == 0 && !path.is_empty() {
            result = match &next {
                Some(Ok(next)) if fill == clip && !stroke && self.can_wait(ctx, &ctx.gs.fill) => {
                    let verbs = Cow::Borrowed(&path.verbs[..]);
                    self.queue(ctx, verbs, ctx.gs.ctm, fill, Some(next))
                }
                _ => self.paint_shape(ctx, &path.verbs, fill, stroke),
            };
        }
        if let Some(next) = next {
            ctx.gs.edit().clip = next?;
        }
        if path.verbs.capacity() <= HUGE_PATH {
            // The next path will take a similar amount of memory.
            path.clear();
            ctx.path = path;
        }
        result
    }

    /// Fills or strokes a path that takes so much memory that it should not be copied.
    fn paint_huge(&mut self, ctx: &Ctx, path: Path, fill: Option<FillRule>) -> NovaResult<()> {
        let color = if fill.is_some() {
            &ctx.gs.fill
        } else {
            &ctx.gs.stroke
        };
        if !self.can_wait(ctx, color) {
            return self.paint_shape(ctx, &path.verbs, fill, fill.is_none());
        }
        if fill.is_none() {
            self.note_stroke(&ctx.gs);
            let window = ctx.gs.clip.bounds.intersect(self.layer.rect());
            let style = self.line_style(&ctx.gs);
            if let Some(mask) = crate::stroke::crowded_mask(
                &path.verbs,
                &style,
                ctx.gs.ctm,
                window,
                &self.budget,
                &self.work,
            )? {
                return self.paint_mask(ctx, mask.into(), Point::new(0.0, 0.0), true);
            }
        }
        self.queue(ctx, Cow::Owned(path.verbs), ctx.gs.ctm, fill, None)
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
        let clip = self.clipped(ctx, path, winding)?;
        ctx.gs.edit().clip = clip;
        Ok(())
    }

    /// The clip in use reduced to the area of a device-space path.
    fn clipped(&self, ctx: &Ctx, path: &Path, winding: Winding) -> NovaResult<Clip> {
        let bounds = ctx.gs.clip.bounds;
        self.work
            .charge((path.verbs.len() * 16) as u64 * ctx.tiles.offsets.len() as u64)?;
        let path = ctx.tiles.cut(path, &self.budget)?;
        let shape = Shape::new(&path, &ctx.tiles.offsets, winding, bounds, &self.budget)?;
        check_shape(&shape, &self.budget)?;
        self.work
            .charge((shape.edges.len() + shape.rect.height()) as u64)?;
        Ok(ctx.gs.clip.intersect(shape))
    }

    fn clip_to_box(&mut self, ctx: &mut Ctx, bbox: Option<Rect>) -> NovaResult<()> {
        let Some(bbox) = bbox else {
            return Ok(());
        };
        let quad = corners(bbox).map(|p| ctx.gs.ctm.transform_point(p));
        self.clip(ctx, &polygon(&quad), Winding::Fill(FillRule::NonZero))
    }

    /// Fills and strokes a path given in user space.
    pub(crate) fn paint_shape(
        &mut self,
        ctx: &Ctx,
        verbs: &[PathVerb],
        fill: Option<FillRule>,
        with_stroke: bool,
    ) -> NovaResult<()> {
        let gs = &*ctx.gs;
        if with_stroke {
            self.note_stroke(gs);
        }
        let together = fill.is_some() && with_stroke && !gs.is_opaque(true);
        if !together
            && (fill.is_none() || self.can_wait(ctx, &gs.fill))
            && (!with_stroke || self.can_wait(ctx, &gs.stroke))
        {
            if let Some(rule) = fill {
                self.queue(ctx, Cow::Borrowed(verbs), gs.ctm, Some(rule), None)?;
            }
            if with_stroke {
                self.queue(ctx, Cow::Borrowed(verbs), gs.ctm, None, None)?;
            }
            return Ok(());
        }

        let interior = fill.map(|rule| {
            let mut path = Path::new();
            path.verbs.extend_from_slice(verbs);
            (path.transform(gs.ctm), Winding::Fill(rule))
        });
        // Outline of the stroke and fraction of it that is painted.
        let outline = match with_stroke {
            true => {
                let visible = match &ctx.tiles.cell {
                    Some(cell) => extent(cell),
                    None => gs.clip.bounds.intersect(self.layer.rect()).to_rect(),
                };
                let mut outline = Path::new();
                let painted = stroke(
                    verbs,
                    &self.line_style(gs),
                    gs.ctm,
                    visible,
                    &self.budget,
                    &mut Scratch::default(),
                    &mut outline,
                    None,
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
            // What is below does not change the result.
            isolated: gs.blend_mode == BlendMode::Normal,
            knockout: true,
        };
        let layer = self.nested_layer(rect, kind)?;
        let plain = GraphicsState::new(gs.ctm, Clip::rect(rect));
        self.paint_group(&plain, layer, None, 1.0, paint_both)
    }

    /// Group nested in the current one, inheriting its compositing color space.
    pub(crate) fn nested_layer(&mut self, rect: IRect, kind: GroupKind) -> NovaResult<Layer> {
        self.nested_layer_with_cs(rect, kind, self.layer.is_cmyk())
    }

    /// Group nested in the current one with an explicit CMYK compositing flag.
    pub(crate) fn nested_layer_with_cs(
        &mut self,
        rect: IRect,
        kind: GroupKind,
        cmyk: bool,
    ) -> NovaResult<Layer> {
        if !cmyk && !kind.isolated && !kind.knockout && self.layer.batch().is_some() {
            return self.layer.nested_above(rect, &self.budget);
        }
        if !kind.isolated {
            // It starts with what is painted below.
            self.flush()?;
        }
        self.layer.nested_with_cs(rect, kind, cmyk, &self.budget)
    }

    /// Determines whether a `/Group` dictionary explicitly specifies a subtractive CMYK `/CS`.
    fn group_is_cmyk(&self, group: &PdfDict, resources: &Resources) -> Option<bool> {
        let cs = self.loader.doc.dict_get(group, "CS").ok()?;
        if matches!(cs, PdfObj::Null) {
            return None;
        }
        match cs.as_name() {
            Some(b"DeviceCMYK") => return Some(true),
            Some(b"DeviceRGB" | b"DeviceGray") => return Some(false),
            _ => {}
        }
        let space = self.loader.color_space(&cs, Some(resources)).ok()?;
        Some(matches!(
            &*space,
            ColorSpace::DeviceCMYK | ColorSpace::IccBased { n: 4, .. }
        ))
    }

    /// Remembers whether there are lines whose width depends on the device.
    fn note_stroke(&mut self, gs: &GraphicsState) {
        self.hairlines += u64::from(gs.stroke_adjust || gs.stroke_style.line_width <= 0.0);
    }

    /// Style of the strokes. The thinnest line of the page takes more than a pixel of what is drawn
    /// apart to be copied smaller (§8.4.3.2).
    pub(crate) fn line_style<'s>(&self, gs: &'s GraphicsState) -> Cow<'s, StrokeStyle> {
        let mut style = Cow::Borrowed(&gs.stroke_style);
        let scale = gs.ctm.a.hypot(gs.ctm.b).max(gs.ctm.c.hypot(gs.ctm.d));
        // Automatic stroke adjustment (§10.6.5): if even the widest
        // direction is below one page pixel, use a device hairline.
        // Leave wider strokes to the area-coverage rasterizer.
        if gs.stroke_adjust
            && style.line_width > 0.0
            && style.line_width * crate::stroke::stretch(gs.ctm) < self.detail
        {
            style.to_mut().line_width = 0.0;
        }
        if self.detail > 1.0 && style.line_width <= 0.0 && scale > 0.0 {
            let side = self.device.width().max(self.device.height());
            let width = self.detail.min(2.0 * side as f64);
            style.to_mut().line_width = width / scale;
        }
        style
    }

    /// Whether what is painted with `color` can wait in the batch of the current group.
    fn can_wait(&mut self, ctx: &Ctx, color: &Color) -> bool {
        color.pattern.is_none() && ctx.tiles.is_single() && self.layer.batch().is_some()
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

    /// Adds to the batch a path transformed by `matrix`, filled with some rule or stroked. `next` is
    /// the clip in use from then on, if it is its same area what makes it smaller.
    fn queue(
        &mut self,
        ctx: &Ctx,
        verbs: Cow<'_, [PathVerb]>,
        matrix: Matrix,
        fill: Option<FillRule>,
        next: Option<&Clip>,
    ) -> NovaResult<()> {
        let paint = Self::plain_paint(ctx, fill.is_none());
        let clip = &self.clip_of(&ctx.gs)?;
        // With a soft mask, what is painted has less than that.
        let twin = next
            .filter(|_| clip.is(&ctx.gs.clip))
            .and_then(|next| next.node.as_ref())
            .filter(|node| clip.node.as_ref().is_none_or(|own| !Arc::ptr_eq(own, node)));
        let window = clip.bounds.intersect(self.layer.rect());
        if window.is_empty() || paint.alpha <= 0.0 {
            return Ok(());
        }
        self.work.charge(verbs.len() as u64 * 16)?;
        let style = self.line_style(&ctx.gs);
        if let Some(batch) = self.layer.batch() {
            let dashes = match fill {
                Some(rule) => {
                    batch.with_twin(twin, |batch| {
                        batch.fill(verbs, matrix, rule, clip, window, paint);
                    });
                    0
                }
                None => batch.stroke(verbs, matrix, &style, clip, window, paint),
            };
            self.dashes = self.dashes.saturating_add(dashes);
            self.work.charge(dashes as u64 * DASH_COST)?;
        }
        self.paint_if_full()
    }

    /// Adds to the batch the stroke of a very long path.
    fn stroke_rope(&mut self, ctx: &Ctx, rope: Rope) -> NovaResult<()> {
        self.note_stroke(&ctx.gs);
        let paint = Self::plain_paint(ctx, true);
        let clip = &self.clip_of(&ctx.gs)?;
        let window = clip.bounds.intersect(self.layer.rect());
        if window.is_empty() || paint.alpha <= 0.0 {
            return Ok(());
        }
        self.work.charge(rope.len() as u64 * 16)?;
        let style = self.line_style(&ctx.gs);
        // Keep compressed paths compressed when even probing them is expensive.
        if rope.len().saturating_mul(size_of::<PathVerb>())
            <= (self.budget.max_memory_bytes / 8).min(64 << 20)
        {
            let mut verbs = Vec::new();
            rope.unpack(&mut verbs);
            if let Some(mask) = crate::stroke::crowded_mask(
                &verbs,
                &style,
                ctx.gs.ctm,
                window,
                &self.budget,
                &self.work,
            )? {
                return self.paint_mask(ctx, mask.into(), Point::new(0.0, 0.0), true);
            }
        }
        if let Some(batch) = self.layer.batch() {
            batch.stroke_rope(rope, ctx.gs.ctm, &style, clip, window, paint);
        }
        self.paint_if_full()
    }

    fn paint_if_full(&mut self) -> NovaResult<()> {
        if self.is_in_segment && self.dashes <= MAX_DASHES {
            return Ok(());
        }
        match self.layer.batch() {
            Some(batch) if batch.is_full() => {
                self.reach_backdrop()?;
                self.layer.paint_ahead(&self.budget, &self.work)
            }
            Some(batch) => {
                batch.prepare_ahead_with_pool(&self.budget, &self.pool);
                Ok(())
            }
            None => Ok(()),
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
        if painted >= 1.0 && self.paint_with_gradient(ctx, path, winding, stroke)? {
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
            return self.paint_mask(ctx, mask.into(), Point::new(0.0, 0.0), stroke);
        }
        for offset in &*ctx.tiles.offsets {
            let mask = coverage(self, &[*offset])?;
            let outline = match winding {
                Winding::Fill(rule) if painted >= 1.0 && path.verbs.len() <= SIMPLE + 2 => {
                    let path = ctx.tiles.cut(path, &self.budget)?;
                    let shift = Matrix::new(1.0, 0.0, 0.0, 1.0, offset.x, offset.y);
                    Some((path.transform(shift), rule))
                }
                _ => None,
            };
            self.paint_mask(ctx, Covered { mask, outline }, *offset, stroke)?;
        }
        Ok(())
    }

    /// Adds to the batch a device-space path painted with a shading pattern. Returns `false`,
    /// without doing anything, if that is not possible.
    fn paint_with_gradient(
        &mut self,
        ctx: &Ctx,
        path: &Path,
        winding: Winding,
        stroke: bool,
    ) -> NovaResult<bool> {
        let gs = &*ctx.gs;
        let (color, alpha) = match stroke {
            true => (&gs.stroke, gs.stroke_alpha),
            false => (&gs.fill, gs.fill_alpha),
        };
        let Some(pattern) = &color.pattern else {
            return Ok(false);
        };
        let (Pattern::Shading(shading), Some(bounds), true, true) = (
            &*pattern.pattern,
            path.bounds(),
            ctx.tiles.is_single(),
            self.layer.batch().is_some(),
        ) else {
            return Ok(false);
        };
        let (state, alpha) = self.shading_state(gs, shading, alpha, &ctx.tiles);
        let seen = state.clip.bounds.intersect(self.layer.rect());
        let area = IRect::covering(bounds).intersect(seen);
        if area.is_empty() {
            return Ok(true);
        }
        let found = self.gradient(&state, &shading.shading, pattern.matrix, area, true)?;
        let Some((gradient, clip)) = found else {
            return Ok(false);
        };
        self.work.charge(path.verbs.len() as u64 * 16)?;
        let mut state = state;
        if let Some(clip) = clip {
            state.to_mut().clip = clip;
        }
        let clip = self.clip_of(&state)?;
        let area = area.intersect(clip.bounds);
        let paint = Paint {
            rgb: [0.0; 3],
            alpha: alpha.min(1.0) as f32,
            mode: state.blend_mode,
        };
        let rule = match winding {
            Winding::Fill(rule) => rule,
            Winding::Union => FillRule::NonZero,
        };
        if !area.is_empty()
            && paint.alpha > 0.0
            && let Some(batch) = self.layer.batch()
        {
            batch.with_ink(Ink::Gradient(gradient), |batch| {
                let verbs = Cow::Borrowed(&path.verbs[..]);
                batch.fill(verbs, Matrix::IDENTITY, rule, &clip, area, paint);
            });
        }
        self.paint_if_full()?;
        Ok(true)
    }

    /// State and alpha to paint a shading pattern with, which may have parameters of its own.
    pub(crate) fn shading_state<'s>(
        &self,
        gs: &'s GraphicsState,
        pattern: &ShadingPattern,
        alpha: f64,
        tiles: &Tiles,
    ) -> (Cow<'s, GraphicsState>, f64) {
        let Some(params) = &pattern.ext_gstate else {
            return (Cow::Borrowed(gs), alpha);
        };
        let mut state = gs.clone();
        self.set_transparency(&mut state, params, tiles);
        (Cow::Owned(state), params.fill_alpha.unwrap_or(alpha))
    }

    /// Paints through `mask` with the current colour or pattern. `offset` is the copy painted.
    fn paint_mask(
        &mut self,
        ctx: &Ctx,
        covered: Covered,
        offset: Point,
        stroke: bool,
    ) -> NovaResult<()> {
        let gs = &*ctx.gs;
        let (color, alpha) = match stroke {
            true => (&gs.stroke, gs.stroke_alpha),
            false => (&gs.fill, gs.fill_alpha),
        };
        if !color.marks || covered.mask.rect.is_empty() {
            return Ok(());
        }
        if let Some(pattern) = &color.pattern {
            return self.paint_pattern(ctx, pattern, color, offset, covered, alpha);
        }
        if self.layer.is_cmyk() {
            let cmyk = color.to_cmyk(&self.budget)?;
            return self.composite(gs, Source::SolidCmyk(cmyk), Some(&covered.mask), alpha);
        }
        self.paint_solid(ctx, covered, color.rgb, alpha)
    }

    /// Paints through `mask` with a colour.
    pub(crate) fn paint_solid(
        &mut self,
        ctx: &Ctx,
        covered: Covered,
        rgb: [f32; 3],
        alpha: f64,
    ) -> NovaResult<()> {
        let gs = &*ctx.gs;
        if self.layer.batch().is_some()
            && let clip = self.clip_of(gs)?
            && let window = clip.bounds.intersect(self.layer.rect())
            && let Some(batch) = self.layer.batch()
        {
            let paint = Paint {
                rgb,
                alpha: alpha.min(1.0) as f32,
                mode: gs.blend_mode,
            };
            covered.add_to(batch, &clip, window, paint);
            return self.paint_if_full();
        }
        self.composite(gs, Source::Solid(rgb), Some(&covered.mask), alpha)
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
            self.paint_shading(gs, &shading, ctm, area, false, cell, gs.fill_alpha)?;
        }
        Ok(())
    }

    /// Paints a shading placed by `ctm` on `area`, through a mask if there is one.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paint_shading(
        &mut self,
        gs: &GraphicsState,
        shading: &Shading,
        ctm: Matrix,
        area: IRect,
        with_background: bool,
        coverage: Option<CoverageMask>,
        alpha: f64,
    ) -> NovaResult<()> {
        if let Some((gradient, clip)) = self.gradient(gs, shading, ctm, area, with_background)? {
            let ink = Ink::Gradient(gradient);
            let Some(clip) = clip else {
                return self.paint_ink(gs, ink, coverage.map(Covered::from), alpha);
            };
            let gs = GraphicsState { clip, ..gs.clone() };
            return self.paint_ink(&gs, ink, coverage.map(Covered::from), alpha);
        }
        let clip = gs.clip.mask(&self.budget, &self.work)?;
        let through: Vec<&CoverageMask> = clip.as_deref().into_iter().chain(&coverage).collect();
        let (budget, work) = (&self.budget, &self.work);
        let canvas = render_shading(shading, ctm, area, &through, with_background, budget, work)?;
        self.paint_canvas(gs, canvas, coverage.map(Covered::from), alpha)
    }

    /// Shading that can be computed while it is painted, if that is better, and the clip that
    /// includes its box if it has one.
    fn gradient(
        &mut self,
        gs: &GraphicsState,
        shading: &Shading,
        ctm: Matrix,
        area: IRect,
        with_background: bool,
    ) -> NovaResult<Option<(Gradient, Option<Clip>)>> {
        // The background is painted outside of the box too.
        let is_simple = shading.bbox.is_none() || !with_background || shading.background.is_none();
        if self.layer.batch().is_none() || !is_simple {
            return Ok(None);
        }
        let (budget, work) = (&self.budget, &self.work);
        let gradient = Gradient::new(shading, ctm, area, with_background, budget, work)?;
        let Some(gradient) = gradient else {
            return Ok(None);
        };
        let clip = match shading.bbox {
            None => None,
            Some(bbox) => {
                let path = polygon(&corners(bbox).map(|p| ctm.transform_point(p)));
                let origin = [Point::new(0.0, 0.0)];
                let rule = Winding::Fill(FillRule::NonZero);
                let shape = Shape::new(&path, &origin, rule, gs.clip.bounds, budget)?;
                Some(gs.clip.intersect(shape))
            }
        };
        Ok(Some((gradient, clip)))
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
                let halvings = Image::halvings(&self.loader, &stream.dict, ctx.gs.ctm);
                let key = key.map(|key| (key, halvings));
                let known = key.and_then(|k| self.images.get(&k));
                // Those of the gallery were loaded without knowing these resources.
                let space = stream.dict.get("ColorSpace");
                let is_replaced = self.loader.is_replaced(space, &ctx.resources);
                let known = known.filter(|k| match &k.resources {
                    Some(resources) => Rc::ptr_eq(resources, &ctx.resources),
                    None => !is_replaced,
                });
                let loaded = match (&known, key, &self.gallery) {
                    (None, Some(key), Some(gallery)) => gallery.image(key).filter(|_| !is_replaced),
                    _ => None,
                };
                let mut image = match (known, loaded) {
                    (Some(known), _) => self.settled(known.image)?,
                    (None, Some((image, _decoded))) => image,
                    (None, None) => {
                        let data = ImageData::Stream(stream);
                        let resources = Some(&*ctx.resources);
                        Arc::new(Image::load(&self.loader, data, resources, halvings)?)
                    }
                };
                let result = self.draw_image(ctx, &mut image);
                if let Some(key) = key {
                    let weight = image.byte_size();
                    let resources = image.needs_resources.then(|| Rc::clone(&ctx.resources));
                    let known = KnownImage { image, resources };
                    if self.known_image_refs.len() >= 4_096 {
                        self.known_image_refs.clear();
                    }
                    self.known_image_refs.insert(key.0);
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
        let group_obj = doc.dict_get(dict, "Group")?;
        let group = group_obj.as_dict().map(|g| GroupKind {
            isolated: self.loader.boolean(g, "I") == Some(true),
            knockout: self.loader.boolean(g, "K") == Some(true),
        });
        let res_ref = dict.get("Resources").and_then(PdfObj::as_ref);
        let resources = if let Some(r) = res_ref
            && let Some(cached) = self.resources_by_ref.get(&r)
        {
            Some(Rc::clone(cached))
        } else {
            let res = doc
                .dict_get(dict, "Resources")?
                .as_dict()
                .map(|r| Rc::new(Resources::new(r.clone())));
            if let (Some(r), Some(cached)) = (res_ref, &res) {
                if self.resources_by_ref.len() >= MAX_CACHED_RESOURCES {
                    self.resources_by_ref.clear();
                }
                self.resources_by_ref.insert(r, Rc::clone(cached));
            }
            res
        };
        let empty_res = Resources::default();
        let group_res = resources.as_deref().unwrap_or(&empty_res);
        let group_cmyk = group_obj
            .as_dict()
            .and_then(|g| self.group_is_cmyk(g, group_res));
        let form = Rc::new(Form {
            matrix: self.loader.matrix(dict, "Matrix"),
            bbox: self.loader.rect(dict, "BBox"),
            group,
            group_cmyk,
            resources,
            content: FormContent::read(&self.loader, stream)?,
        });
        if let Some(key) = key {
            let weight = form.content.byte_size() + 1024;
            self.forms.insert(key, Rc::clone(&form), weight);
        }
        Ok(form)
    }

    /// Paints a form with the current state of `ctx`, from memory if it was already painted in the
    /// same circumstances. What it adds to the batch then is exactly what running it would.
    fn draw_form(&mut self, ctx: &Ctx, key: Option<ObjRef>, form: &Form) -> NovaResult<()> {
        if let (Some(key), Some(_)) = (key, form.group) {
            return self.draw_group(ctx, key, form);
        }
        let Some(key) = key.filter(|_| {
            form.content.is_long()
                && ctx.tiles.is_single()
                && ctx.gs.soft_mask.is_none()
                && ctx.gs.fill.pattern.is_none()
                && ctx.gs.stroke.pattern.is_none()
        }) else {
            return self.run_form(ctx, key, form);
        };
        // The work of what is being painted now is not part of the form.
        self.layer.settle()?;
        let before = (self.layer.changes(), self.problems);
        let (work, hairlines) = (self.work.used(), self.hairlines);
        let from = Invocation {
            gs: ctx.gs.share(),
            rect: self.layer.rect(),
            detail: self.detail,
            color_locked: ctx.color_locked,
            resources: form.resources.is_none().then(|| Rc::clone(&ctx.resources)),
            active: self.active.clone(),
            active_masks: self.active_masks.clone(),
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
            self.hairlines += u64::from(known.has_hairlines);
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
                has_hairlines: hairlines != self.hairlines,
            };
            let weight = replay.byte_size();
            self.replays.insert(place, Rc::new(replay), weight);
        }
        Ok(())
    }

    /// Runs a form with the current state of `ctx` (§8.10 and §11.6.6).
    pub(crate) fn run_form(
        &mut self,
        ctx: &Ctx,
        key: Option<ObjRef>,
        form: &Form,
    ) -> NovaResult<()> {
        let mut gs = (*ctx.gs).clone();
        gs.ctm = form.matrix.concat(gs.ctm);
        let mut inner = ctx.nested(gs, form.resources.as_ref());
        self.clip_to_box(&mut inner, form.bbox)?;
        let rect = inner.gs.clip.bounds.intersect(self.layer.rect());
        if rect.is_empty() {
            return Ok(());
        }
        let Some(mut kind) = form.group else {
            return self.run_content(key, &mut inner, &form.content);
        };
        // An opaque object hides the previous ones in any kind of group.
        kind.knockout = kind.knockout && self.loader.may_show_through(&inner.resources);
        let outer = (*inner.gs).clone();
        let state = inner.gs.edit();
        state.reset_transparency();
        // What is painted below only matters to blend modes other than the normal one. A group that
        // sees the same as its elements and is composited as is gives the same result as them.
        let sees_backdrop = self.loader.may_blend(&inner.resources);
        // Only composite in subtractive CMYK when non-Normal blend modes may run in this group
        // (or we are already inside an active CMYK layer without an explicit additive override).
        let cmyk = match form.group_cmyk {
            Some(true) => sees_backdrop || self.layer.is_cmyk(),
            Some(false) => false,
            None => self.layer.is_cmyk(),
        };
        let cs_changes = cmyk != self.layer.is_cmyk();
        let transparent = kind.knockout
            || (kind.isolated && sees_backdrop)
            || !outer.is_opaque(false)
            || cs_changes;
        if !transparent && !self.layer.is_knockout() {
            return self.run_content(key, &mut inner, &form.content);
        }
        state.clip = Clip::rect(rect);
        let kind = GroupKind {
            isolated: kind.isolated || !sees_backdrop,
            ..kind
        };
        let layer = self.nested_layer_with_cs(rect, kind, cmyk)?;
        self.paint_group(&outer, layer, None, outer.fill_alpha, |r| {
            r.run_content(key, &mut inner, &form.content)
        })
    }

    // ---- Images -------------------------------------------------------------------------------

    /// Image that is going to be drawn more than once, in memory if it fits there.
    fn settled(&self, image: Arc<Image>) -> NovaResult<Arc<Image>> {
        let limit = self.budget.max_stream_output_bytes.min(IMAGE_CACHE_BYTES);
        match image.streamed_bytes() {
            Some(bytes) if bytes <= limit => Ok(Arc::new(image.in_memory(self.loader.doc)?)),
            _ => Ok(image),
        }
    }

    /// Draws an image, which is replaced if it turns out to be better to have it in memory.
    fn draw_image(&mut self, ctx: &Ctx, image: &mut Arc<Image>) -> NovaResult<()> {
        if ctx.tiles.offsets.len() > 1 {
            *image = self.settled(Arc::clone(image))?;
        }
        let mut gs = Cow::Borrowed(&*ctx.gs);
        if gs.soft_mask.is_some() && image.has_soft_mask() {
            // The mask of the image replaces the current one (§11.6.5.3).
            gs.to_mut().soft_mask = None;
        }
        let gs = &*gs;
        let bounds = gs.clip.bounds.intersect(self.layer.rect());
        let fits = ctx.tiles.holds(&unit_square(gs.ctm));
        let can_wait = fits && !(image.stencil && gs.fill.pattern.is_some());
        for offset in &*ctx.tiles.offsets {
            let picture = self.with_image(image, |r, image| {
                let place = Place {
                    ctm: translated(gs.ctm, *offset),
                    bounds,
                    tiled: !ctx.tiles.is_single(),
                    doc: r.loader.doc,
                    budget: &r.budget,
                    work: &r.work,
                };
                Picture::new(image, &place)
            })?;
            let Some(mut picture) = picture else {
                continue;
            };
            let mut paint = Self::plain_paint(ctx, false);
            if !image.stencil {
                paint.alpha = gs.fill_alpha.min(1.0) as f32;
            }
            if can_wait && self.layer.batch().is_some() {
                if paint.alpha > 0.0
                    && let mut clip = self.clip_of(gs)?
                    && let Some(batch) = self.layer.batch()
                {
                    // Intersect aligned edges geometrically before sampling.
                    // Multiplying two coverages at a shared edge leaves a seam.
                    if let Some(frame) = clip.frame
                        && let Some(path) = &mut picture.outline
                        && ((gs.ctm.b == 0.0 && gs.ctm.c == 0.0)
                            || (gs.ctm.a == 0.0 && gs.ctm.d == 0.0))
                    {
                        let Some(r) = path.bounds().and_then(|b| b.intersect(frame)) else {
                            continue;
                        };
                        *path = Path::new();
                        path.push_rect(r.x0, r.y0, r.width(), r.height());
                        clip = Clip::rect(clip.bounds);
                    }
                    batch.picture(picture, &clip, clip.bounds.intersect(bounds), paint);
                    self.paint_if_full()?;
                }
                continue;
            }
            let cell = match fits {
                true => None,
                false => ctx.tiles.cell_mask(*offset, bounds, &self.budget)?,
            };
            let within = |coverage: CoverageMask| match &cell {
                Some(cell) => coverage.intersect(cell, self.budget.max_memory_bytes),
                None => Ok(coverage),
            };
            if image.stencil {
                let coverage = within(picture.coverage(&self.budget)?)?;
                self.paint_mask(ctx, coverage.into(), *offset, false)?;
                continue;
            }
            let drawn = picture.draw(&self.budget)?;
            let coverage = within(drawn.coverage)?;
            if self.layer.batch().is_some() {
                self.paint_canvas(gs, drawn.colors, Some(coverage.into()), gs.fill_alpha)?;
                continue;
            }
            let source = Source::Raster(&drawn.colors, AlphaMeaning::Opacity);
            self.composite(gs, source, Some(&coverage), gs.fill_alpha)?;
        }
        Ok(())
    }

    /// Runs `f`, once more with the image in memory if its data could not be decoded in pieces. The
    /// general way decides what to do with damaged data.
    fn with_image<T>(
        &self,
        image: &mut Arc<Image>,
        f: impl Fn(&Self, &Arc<Image>) -> NovaResult<T>,
    ) -> NovaResult<T> {
        let result = f(self, image);
        match result {
            Err(e) if !is_fatal(&e) => {
                let settled = self.settled(Arc::clone(image))?;
                if Arc::ptr_eq(&settled, image) {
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
            let image = Image::load(&self.loader, data, Some(&ctx.resources), 0)?;
            self.draw_image(ctx, &mut Arc::new(image))?;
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
        use crate::inline_scan::{Scan, scan};
        match scan(&self.loader, dict, data, expected, more, &self.work)? {
            Scan::Found(n, end) => return Ok(InlineEnd::Found(n, end)),
            Scan::NeedMore => return Ok(InlineEnd::Unknown),
            Scan::Fallback => {}
        }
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

        // Some producers glue `EI` to the data. Then it has to be followed by what looks like more
        // content, since encoded data has any bytes.
        let is_text = |b: &u8| matches!(b, b'\t' | b'\n' | 12 | b'\r' | b' '..=b'~');
        let after = |at: usize| data[at + 2..].iter().take(INLINE_LOOKAHEAD);
        let is_content = |at: usize| {
            after(at).next().is_none_or(|b| is_whitespace(*b)) && after(at).all(is_text)
        };
        let candidates = (0..data.len().saturating_sub(1)).filter(|&at| is_end(at));
        let (mut first, mut glued) = (None, None);
        let mut attempts = 0;
        for at in candidates {
            if more && at + 2 >= data.len() || attempts == MAX_INLINE_ATTEMPTS {
                break;
            }
            let is_apart = at == 0 || is_whitespace(data[at - 1]);
            if !is_apart {
                if more && after(at).len() < INLINE_LOOKAHEAD {
                    break;
                }
                if !is_content(at) {
                    continue;
                }
            }
            attempts += 1;
            let length = if is_apart { at.saturating_sub(1) } else { at };
            let end = InlineEnd::Found(length, at + 2);
            let fallback = if is_apart { &mut first } else { &mut glued };
            if !encoded {
                if expected.is_none_or(|e| length >= e) {
                    return Ok(end);
                }
                fallback.get_or_insert(end);
                continue;
            }
            // What looks like white space may be the last byte of the data.
            for length in length..=at {
                self.work.charge(length as u64 * 4)?;
                let source = ImageData::Inline(dict, &data[..length]);
                match source.decoded_len(&self.loader) {
                    Ok(n) if expected.is_none_or(|e| n >= e) => {
                        return Ok(InlineEnd::Found(length, at + 2));
                    }
                    Err(e) if is_fatal(&e) => return Err(e),
                    _ => {}
                }
            }
            fallback.get_or_insert(end);
        }
        if more && attempts < MAX_INLINE_ATTEMPTS {
            return Ok(InlineEnd::Unknown);
        }
        Ok(first.or(glued).unwrap_or(InlineEnd::Missing))
    }

    // ---- Text ---------------------------------------------------------------------------------

    /// Shows the strings of an operator. Outside of a text object, they are one on their own.
    fn show_items<'t>(
        &mut self,
        ctx: &mut Ctx,
        items: impl IntoIterator<Item = ShownText<'t>>,
    ) -> NovaResult<()> {
        let result = items.into_iter().try_for_each(|item| match item {
            ShownText::Text(bytes) => self.show_text(ctx, bytes),
            ShownText::Gap(gap) => {
                advance_text(ctx, -gap / 1000.0, 0.0);
                Ok(())
            }
        });
        if !ctx.text.is_open() {
            self.paint_text(ctx)?;
        }
        result
    }

    fn show_text(&mut self, ctx: &mut Ctx, bytes: &[u8]) -> NovaResult<()> {
        let font = ctx.gs.text.font.clone();
        let font = font.ok_or_else(|| bad("no usable font selected"))?;
        // Glyphs may show text themselves, in a buffer of their own.
        let mut glyphs = std::mem::take(&mut self.glyphs);
        let mut rest = bytes;
        let result = (|| {
            while !rest.is_empty() {
                let (chunk, tail) = rest.split_at(font.chunk_len(rest));
                rest = tail;
                glyphs.clear();
                font.decode(chunk, &mut glyphs);
                self.work.charge(glyphs.len() as u64 * OPERATOR_COST)?;
                if self.text_waits(ctx) {
                    self.keep_glyphs(ctx, &font, &glyphs)?;
                } else {
                    self.show_glyphs(ctx, &font, &glyphs, false)?;
                }
            }
            Ok(())
        })();
        self.glyphs = glyphs;
        result
    }

    /// Paints glyphs, or adds them to the clip, one by one. With `is_again` they already are in the
    /// clip.
    pub(crate) fn show_glyphs(
        &mut self,
        ctx: &mut Ctx,
        font: &Font,
        glyphs: &[Glyph],
        is_again: bool,
    ) -> NovaResult<()> {
        if let Font::Outline(font) = font
            && self.is_plain_text(ctx)
        {
            return self.show_plain(ctx, font, glyphs);
        }
        self.place_glyphs(ctx, glyphs, |r, ctx, glyph, to_user| match font {
            Font::Type3(f) => r.show_type3(ctx, f, glyph, to_user),
            Font::Outline(f) => {
                let Some(glyph) = f.outline(glyph, &r.budget)? else {
                    return Ok(());
                };
                if r.show_dot(ctx, &glyph, to_user)? {
                    return Ok(());
                }
                let path = glyph.path.transform(to_user);
                if !is_again {
                    r.clip_outline(ctx, &path)?;
                }
                let (fill, stroke) = painting(ctx.gs.text.render_mode);
                r.paint_shape(ctx, &path.verbs, fill, stroke)
            }
        })
    }

    /// Moves the text position after each glyph, once `f` has got it with the matrix that takes it to
    /// user space. Hidden ones are left out. If some fail the others go on, and the first error is
    /// returned.
    pub(crate) fn place_glyphs(
        &mut self,
        ctx: &mut Ctx,
        glyphs: &[Glyph],
        mut f: impl FnMut(&mut Self, &mut Ctx, Glyph, Matrix) -> NovaResult<()>,
    ) -> NovaResult<()> {
        let mut result = Ok(());
        for &glyph in glyphs {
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
            // Invisible text still advances. Mode 3 is the only mode that affects Type 3 (§9.3.6).
            if ctx.hidden == 0 && text.render_mode != 3 {
                match f(self, ctx, glyph, to_user) {
                    Err(e) if is_fatal(&e) => return Err(e),
                    Err(e) if result.is_ok() => result = Err(e),
                    _ => {}
                }
            }
            advance_text(ctx, glyph.advance, extra);
        }
        result
    }

    /// Whether text is filled with an opaque colour and can wait in the batch.
    fn is_plain_text(&mut self, ctx: &Ctx) -> bool {
        let gs = &*ctx.gs;
        ctx.hidden == 0
            && gs.text.render_mode == 0
            && gs.fill.marks
            && gs.is_opaque(false)
            && self.can_wait(ctx, &gs.fill)
    }

    /// Paints plain text, and moves the text position after it.
    fn show_plain(
        &mut self,
        ctx: &mut Ctx,
        font: &OutlineFont,
        glyphs: &[Glyph],
    ) -> NovaResult<()> {
        let gs = &*ctx.gs;
        let line = Line::new(
            gs.text.tm.concat(gs.ctm),
            gs.text.font_size,
            spacing(&gs.text),
        );
        let surface = self.layer.rect();
        let paint = Self::plain_paint(ctx, false);
        let mut source = FontGlyphs::new(font, line.glyph, &self.budget);
        let Some(batch) = self.layer.batch() else {
            return Ok(()); // it was there
        };
        let mut work = 0;
        let (x, y) = line.paint(
            glyphs.iter().copied(),
            &mut source,
            font.is_vertical(),
            &gs.clip,
            surface,
            paint,
            batch,
            &mut work,
        )?;
        let failure = source.failure.take();
        drop(source);
        self.work.charge(work)?;
        let text = &mut ctx.gs.edit().text;
        text.tm = Matrix::new(1.0, 0.0, 0.0, 1.0, x, y).concat(text.tm);
        self.paint_if_full()?;
        failure.map_or(Ok(()), Err)
    }

    /// Paints a glyph that is out of sight, or so small that only its area matters. Returns whether
    /// it was one of those.
    fn show_dot(&mut self, ctx: &Ctx, glyph: &Outline, to_user: Matrix) -> NovaResult<bool> {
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
        let b = bounds_on(m, glyph.bounds);
        let b = Rect {
            x0: b.x0 + offset.x,
            y0: b.y0 + offset.y,
            x1: b.x1 + offset.x,
            y1: b.y1 + offset.y,
        };
        let clip = gs.clip.bounds.intersect(self.layer.rect());
        let seen = clip.to_rect();
        if b.x1 <= seen.x0 || b.x0 >= seen.x1 || b.y1 <= seen.y0 || b.y0 >= seen.y1 {
            return Ok(true);
        }
        if !is_small(b) {
            return Ok(false);
        }
        let area = glyph.area(&self.budget)? * (m.a * m.d - m.b * m.c).abs();
        let Some(rect) = dot_rect(b, area, clip) else {
            return Ok(false);
        };
        let mut alpha = Vec::with_capacity(rect.area());
        share_dot(rect, b, area, |_, _, a| alpha.push(a));
        self.paint_mask(ctx, CoverageMask { rect, alpha }.into(), *offset, false)?;
        Ok(true)
    }

    /// Adds a glyph outline to the clip, if the rendering mode asks for it (§9.3.6).
    pub(crate) fn clip_outline(&mut self, ctx: &mut Ctx, path: &Path) -> NovaResult<()> {
        if ctx.gs.text.render_mode < 4 {
            return Ok(());
        }
        let device = path.transform(ctx.gs.ctm);
        let clip = ctx.text_clip.get_or_insert_with(Path::new);
        clip.verbs.extend(device.verbs);
        if clip.verbs.len() > MAX_PATH_VERBS {
            return Err(NovaError::LimitExceeded("text clip too complex".into()));
        }
        Ok(())
    }

    pub(crate) fn show_type3(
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

/// Sets the start of the last subpath and the current point of a path.
fn set_points(path: &mut Path, start: Point, current: Point) {
    path.move_to(start.x, start.y);
    path.line_to(current.x, current.y);
    path.verbs.truncate(path.verbs.len() - 2);
}

/// How to fill the glyphs shown with a rendering mode, and whether to stroke them (§9.3.6).
pub(crate) fn painting(render_mode: u8) -> (Option<FillRule>, bool) {
    let fill = matches!(render_mode, 0 | 2 | 4 | 6).then_some(FillRule::NonZero);
    (fill, matches!(render_mode, 1 | 2 | 5 | 6))
}

/// Parameters of the text state that change where glyphs are.
fn spacing(text: &TextState) -> Spacing {
    Spacing {
        char_space: text.char_space,
        word_space: text.word_space,
        h_scale: text.h_scale,
        rise: text.rise,
    }
}

/// Adds an operand. Those that no operator could need are forgotten.
#[inline]
fn push_operand<'c>(operands: &mut Vec<Operand<'c>>, operand: Operand<'c>) {
    if operands.len() >= MAX_OPERANDS {
        operands.drain(..MAX_OPERANDS / 2);
    }
    operands.push(operand);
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
    use crate::paper::Paper;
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
        renderer.work = Arc::new(WorkMeter::new(limit));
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
        let run = |length| {
            let doc = document("/F Do", &chain(length, 1));
            // As much stack as the thread that paints has.
            let builder = std::thread::Builder::new().stack_size(64 << 20);
            std::thread::scope(|scope| {
                let handle = builder.spawn_scoped(scope, || run(&doc, 1 << 30));
                handle.unwrap().join().unwrap()
            })
        };
        assert!(run(MAX_NESTED_CONTENT - 1).unwrap().is_empty());
        assert!(matches!(
            run(MAX_NESTED_CONTENT + 1),
            Err(NovaError::LimitExceeded(_))
        ));
    }

    /// How the content of a page reaches the interpreter.
    #[derive(Debug, Clone, Copy)]
    enum Way {
        Whole,
        /// Windows of some bytes.
        Long(usize),
        /// Tapes made from pieces of some bytes.
        Tapes(usize),
    }

    /// Pixels, warnings and work.
    fn picture(content: &[u8], way: Way) -> (Vec<u8>, Vec<String>, u64) {
        let doc = document("", &chain(1, 1));
        let resources = doc.page(0).unwrap().resources.clone();
        picture_with(&doc, resources, content, way)
    }

    fn picture_with(
        doc: &PdfDoc,
        resources: PdfDict,
        content: &[u8],
        way: Way,
    ) -> (Vec<u8>, Vec<String>, u64) {
        let mut renderer = Renderer::new(doc, IRect::new(0, 0, 40, 40)).unwrap();
        let gs = GraphicsState::new(
            Matrix::new(4.0, 0.0, 0.0, 4.0, 0.0, 0.0),
            Clip::rect(renderer.device),
        );
        let mut ctx = Ctx::new(gs, Rc::new(Resources::new(resources)), Tiles::single());
        match way {
            Way::Whole => {
                renderer.work.charge(content.len() as u64).unwrap();
                renderer
                    .run(&mut ctx, content, &mut Vec::new(), false)
                    .map(|_| ())
            }
            Way::Long(window) => renderer.run_long(&mut ctx, &mut &content[..], window),
            Way::Tapes(size) => std::thread::scope(|scope| {
                let budget = renderer.budget;
                let mut tapes = read_tapes(scope, content, size, 3, 2, budget);
                renderer.run_tapes(&mut ctx, &mut tapes)
            }),
        }
        .unwrap();
        let work = renderer.work.used();
        let empty = Layer::isolated(IRect::EMPTY, &renderer.budget).unwrap();
        let layer = std::mem::replace(&mut renderer.layer, empty);
        let paper = Paper::made(renderer.device.width(), renderer.device.height(), 0);
        let pixmap = layer
            .print(paper, &renderer.budget, &renderer.work)
            .unwrap();
        (pixmap.rgb, renderer.warnings, work)
    }

    #[test]
    fn stroke_adjustment_follows_the_saved_state_and_paint_matrix() {
        let doc = document("", &[]);
        let mut renderer = Renderer::new(&doc, IRect::new(0, 0, 40, 40)).unwrap();
        let gs = GraphicsState::new(Matrix::IDENTITY, Clip::rect(renderer.device));
        let resources = Resources::new(doc.page(0).unwrap().resources.clone());
        let mut ctx = Ctx::new(gs, Rc::new(resources), Tiles::single());
        ctx.gs.edit().stroke_style.line_width = 0.25;
        ctx.gs.save().unwrap();
        let mut dict = PdfDict::new();
        dict.insert("SA", PdfObj::Bool(true));
        let params = renderer.loader.ext_gstate(&dict, None).unwrap();
        renderer.set_parameters(&mut ctx, &params).unwrap();
        renderer
            .set_parameters(&mut ctx, &ExtGState::default())
            .unwrap();
        assert_eq!(renderer.line_style(&ctx.gs).line_width, 0.0);
        // The stored width still applies when the CTM enlarges it.
        ctx.gs.edit().ctm = Matrix::new(0.0, -8.0, 8.0, 0.0, 0.0, 0.0);
        assert_eq!(renderer.line_style(&ctx.gs).line_width, 0.25);
        assert!(ctx.gs.restore());
        assert_eq!(renderer.line_style(&ctx.gs).line_width, 0.25);
    }

    #[test]
    fn content_can_be_cut_anywhere() {
        let cases: [&[u8]; 19] = [
            b"/Tag << /K %ignore\n [(foo%bar)(a(b%c)d)<25>%x\r 1] >> BDC 1 1 3 3 re f EMC \
              q 5 0 0 5 1 1 cm BI /W 4 /H 1 /BPC 8 /CS /G ID [%() EI Q",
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
            // Every way to build and use a path.
            b"0 0 m 9 0 l 9 9 l h 1 1 l 0 5 l f 1 0 0 rg 1 1 3 3 re 5 5 m 7 9 9 7 v 5 5 8 1 y h B* \
              0 1 0 RG 1 8 m 2 2 3 3 8 8 c S 0 0 1 rg 2 2 4 4 re W n 0 0 9 9 re F",
            // Paths that last: without painting them, across other operators and with errors.
            b"3 3 l 1 1 m 5 1 l 4 l q 2 0 0 1 0 0 cm 2 5 l Q 1 4 l W* 0 1 0 rg f 6 6 re h 5 9 m b \
              7 7 m 9 9 l 0 9 l s n h 1 1 l /N sh f",
            b"/OC /Hidden BDC 0 0 5 5 re f 3 3 m 9 9 l S EMC 1 1 1 0 k 0 0 m 5 0 l 5 5 l (a) f",
            // Operators inside of arrays that are closed, and of others that are not.
            b"[3 0 Tc 2 /x foo true]0 d 0 1 0 RG 2 w 1 1 m 9 8 l S [(a) 0 Tc (b) ET] TJ 4 4 2 2 re f",
            b"[(a) 1 0 0 rg 0 0 5 5 re f [(b) 0 0 1 rg 5 5 re 6 6 2 2 re f [1 [2 g]] 7 0 1 1 re f",
            // Data with `EI` glued to them, after others that only look like it.
            b"q 5 0 0 5 1 1 cm BI /W 2 /H 2 /BPC 8 /CS /G /F /RL ID \x03\x10EI \x80\x80EI Q 0 g \
              7 7 2 2 re f 1 1 m",
            b"q 5 0 0 5 1 1 cm BI /W 4 /H 1 /BPC 8 /CS /G /F /RL ID \xFD\x10\x80EI",
            // Comments one after another, with every end of line, between operands and never ended.
            b"%\r%% 9 9 9 rg (\r\n\n  %a\n1 0 0 rg % [ 1\n0 0 % 5 5\r 5 5 re%<<\nf\n%q\n%Q\n 0 g 6 6 2 2 \
              re f % 0 0 9 9 re f ",
        ];
        for (i, content) in cases.iter().enumerate() {
            let whole = picture(content, Way::Whole);
            assert!(whole.0.iter().any(|v| *v != 255), "case {i}");
            for size in 1..=content.len() + 1 {
                for way in [Way::Long(size), Way::Tapes(size)] {
                    let cut = picture(content, way);
                    assert_eq!(cut.1, whole.1, "warnings of case {i}, {way:?}");
                    assert!(cut.0 == whole.0, "case {i}, {way:?}");
                    // Limits apply to the same extent. Inline images may be tried several times.
                    let has_images = content.windows(2).any(|w| w == b"BI");
                    assert!(cut.2 == whole.2 || has_images, "work of case {i}, {way:?}");
                }
            }
        }
    }

    #[test]
    fn text_that_may_wait_can_be_cut_anywhere() {
        let fonts = "<< /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>";
        let states = "<< /T << /ca 0.5 >> /O << /ca 1 >> /N << /TK false >> /K << /TK true >> >>";
        let doc = document("", &[fonts.to_owned(), states.to_owned()]);
        let mut resources = PdfDict::new();
        for (category, number) in [("Font", 5), ("ExtGState", 6)] {
            resources.insert(category, PdfObj::Ref(ObjRef::new(number, 0)));
        }
        // Many things that can run ahead, some of them inside of a text object that goes on.
        let dots = "0 9 .1 .1 re f ".repeat(40);
        let one = |inside: &str| {
            format!(
                "{dots}BT /F 9 Tf 1 1 Td 1 0 0 rg (WW) Tj {inside} -3 0 Td 0 0 1 rg (WW) Tj ET \
                 {dots}/O gs /K gs 1 1 1 rg 0 0 10 10 re f "
            )
        };
        let last = "BT /F 9 Tf 1 1 Td 1 0 0 rg (WW) Tj /T gs 1 0 Td 0 1 0 rg (WW) Tj";
        for inside in ["", "/O gs", "/T gs", "q /T gs (W) Tj Q", "/N gs /T gs"] {
            let content = [&one(inside).repeat(12), last].concat();
            let last = [&one(inside), last].concat();
            let content = content.as_bytes();
            let picture = |content: &[u8], way| picture_with(&doc, resources.clone(), content, way);
            let whole = picture(content, Way::Whole);
            assert!(
                whole.0 == picture(last.as_bytes(), Way::Whole).0,
                "{inside}"
            );
            let text = one(inside).len();
            for way in [500, 1300, text / 3, text / 2 + 20, 4 * text].map(Way::Tapes) {
                let cut = picture(content, way);
                assert_eq!(cut.1, whole.1, "{inside}, {way:?}");
                assert!(cut.0 == whole.0, "{inside}, {way:?}");
                assert_eq!(cut.2, whole.2, "work of {inside}, {way:?}");
            }
            for at in 0..last.len().min(80) {
                let way = Way::Long(last.len() - at);
                assert!(
                    picture(last.as_bytes(), way).0 == whole.0,
                    "{inside}, {way:?}"
                );
            }
        }
    }

    #[test]
    fn many_dashes_are_painted_as_they_come() {
        // Each line has nearly 500 dashes, and all of them many more than can wait.
        let line = "0 0 1 RG [0.01 0.02] 0 d 1 w 0 0 m 10 10 l S 1 0 0 RG 0 10 m 10 0 l S ";
        let content = line.repeat(200);
        let content = content.as_bytes();
        let whole = picture(content, Way::Whole);
        assert!(whole.0.iter().any(|v| *v != 255));
        assert!(whole.2 > MAX_DASHES as u64 * DASH_COST, "{}", whole.2);
        for way in [Way::Long(100), Way::Tapes(100), Way::Tapes(5000)] {
            let cut = picture(content, way);
            assert_eq!(cut.1, whole.1, "{way:?}");
            assert!(cut.0 == whole.0, "{way:?}");
        }
        // They are work, as anything else.
        let doc = document("", &chain(1, 1));
        let mut renderer = Renderer::new(&doc, IRect::new(0, 0, 10, 10)).unwrap();
        renderer.work = Arc::new(WorkMeter::new(1 << 20));
        let gs = GraphicsState::new(Matrix::IDENTITY, Clip::rect(renderer.device));
        let mut ctx = Ctx::new(gs, Rc::new(Resources::default()), Tiles::single());
        let content = b"[0.01 0.02] 0 d 1 w 0 0 m 10 10 l S ".repeat(100);
        let result = renderer.run(&mut ctx, &content, &mut Vec::new(), false);
        assert!(matches!(result, Err(NovaError::LimitExceeded(_))));
    }

    #[test]
    fn a_long_token_needs_a_window_that_fits_in_the_limit() {
        let doc = document("", &chain(1, 1));
        let mut renderer = Renderer::new(&doc, IRect::new(0, 0, 10, 10)).unwrap();
        renderer.budget.max_stream_output_bytes = 1000;
        let mut run = |content: &[u8]| {
            let gs = GraphicsState::new(Matrix::IDENTITY, Clip::rect(renderer.device));
            let mut ctx = Ctx::new(gs, Rc::new(Resources::default()), Tiles::single());
            renderer.run_long(&mut ctx, &mut &content[..], 16)?;
            let mut ctx = Ctx::new(
                (*ctx.gs).clone(),
                Rc::new(Resources::default()),
                Tiles::single(),
            );
            std::thread::scope(|scope| {
                let mut tapes = read_tapes(scope, content, 16, 3, 2, renderer.budget);
                renderer.run_tapes(&mut ctx, &mut tapes)
            })
        };
        let comment = |n: usize| {
            ["%", &"x".repeat(n), "\n0 0 1 1 re f"]
                .concat()
                .into_bytes()
        };
        // Much longer than the limit, in short tokens.
        run(&b"0 0 1 1 re f ".repeat(1000)).unwrap();
        run(&[b' '; 5000]).unwrap();
        // A comment is not a token, whatever its length, and neither are many of them.
        for length in [500, 5000, 100_000] {
            run(&comment(length)).unwrap();
            let bomb = "x".repeat(length);
            run(format!("[(A) %{bomb}\n (B)] TJ").as_bytes()).unwrap();
            run(format!("<< /Key %{bomb}\r 1 >> /Tag BDC EMC").as_bytes()).unwrap();
        }
        run(&b"% short\n".repeat(5000)).unwrap();
        let string = |n: usize| {
            ["(", &"x".repeat(n), ") 0 0 1 1 re f"]
                .concat()
                .into_bytes()
        };
        run(&string(400)).unwrap();
        let error = run(&string(5000)).unwrap_err();
        assert!(matches!(error, NovaError::LimitExceeded(_)), "{error}");
    }

    #[test]
    fn fonts_and_images_are_built_once() {
        let image = "<< /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace \
                     /DeviceGray /Length 1 >> stream\na\nendstream";
        let font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
        let doc = document(
            "/F Do BT /Font 5 Tf (a) Tj ET",
            &[image.to_owned(), font.to_owned()],
        );
        let device = IRect::new(0, 0, 10, 10);
        let mut renderer = Renderer::new(&doc, device).unwrap();
        // The dictionary of each page is its own.
        let mut draw = |more: &str| {
            let mut page = doc.page(0).unwrap();
            let fonts = [("Font", 6), (more, 6)];
            let fonts = fonts.map(|(name, number)| {
                (
                    name.as_bytes().to_vec(),
                    PdfObj::Ref(ObjRef::new(number, 0)),
                )
            });
            let fonts = PdfDict::from_pairs(fonts.to_vec());
            page.resources.insert("Font", PdfObj::Dict(fonts));
            renderer.start_page(device).unwrap();
            renderer.page(&page, Matrix::IDENTITY).unwrap();
            assert_eq!(renderer.warnings, Vec::<String>::new());
            let image = renderer.images.get(&(ObjRef::new(5, 0), 0)).unwrap().image;
            let font = PdfObj::Ref(ObjRef::new(6, 0));
            (image, renderer.loader.font(&font).unwrap())
        };
        let (first, second) = (draw("One"), draw("Other"));
        assert!(Arc::ptr_eq(&first.0, &second.0));
        assert!(Rc::ptr_eq(&first.1, &second.1));
    }
}
