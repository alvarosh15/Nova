//! Painting operations that wait to be painted together.
//!
//! Filling or stroking with a plain colour only appends an item to a [`Batch`]. When the result is
//! needed, the outlines of all the items are computed in parallel, and then the surface is painted
//! in parallel too, by bands of rows that go through the items in order. The outcome is the same as
//! painting them one by one.
//!
//! Three things make crowded pages cheap:
//!
//! - Coverage and clips are sparse runs, so an item costs in proportion to its outline.
//! - Opaque interiors are kept as spans of colour and written when something else needs their
//!   pixels. What is hidden by a later opaque item is never written.
//! - Sealed chunks are immutable and can be painted again, in another page if necessary, without
//!   computing their outlines twice.

use crate::apart::{Row, Step, Sums, hull};
use crate::background::Outliner;
use crate::clip::{ClipNode, ClipRows};
use crate::pool::{bands, par_phases, take};
use crate::raster::{CoverageMask, IRect, threads_for};
use crate::scan::{BAND_ROWS, BandIndex, Edge, Run, Scanner, band_of, intersect_runs};
use crate::shape::{EdgeSink, covers};
use crate::state::Clip;
use crate::stroke::{Scratch, stroke};
use crate::tally::{Specks, stroke_apart};
use crate::work::WorkMeter;
use nova_color::{BlendMode, composite_src_over};
use nova_core::path::{FillRule, PathVerb, StrokeStyle};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// Segments and items that a chunk takes before another one is started. Chunks are the unit of
/// parallel work of the first phase. A curve counts as several segments.
const CHUNK_VERBS: usize = 512;
const CURVE: usize = 8;
const CHUNK_ITEMS: usize = 1024;
/// Chunks of a batch whose outlines are computed while the rest are being filled. In larger batches
/// it does not matter, since there is work for all the threads afterwards.
const CHUNKS_AHEAD: usize = 32;
/// Rows and runs kept of the coverage of a chunk that is repeated: some, plus those for each edge.
/// They take about the same memory as the edges.
const MIN_TRACE: usize = 1024;
const TRACE_PER_EDGE: usize = 4;
/// Size from which a batch is painted without waiting for more items.
const MAX_VERBS: usize = 1 << 20;
const MAX_ITEMS: usize = 1 << 18;
const MAX_MASK_BYTES: usize = 64 << 20;
/// Pixels of the shortest span that is worth keeping instead of writing it, and spans kept in a
/// row.
const MIN_SPAN: i32 = 24;
const MAX_SPANS: usize = 12;
/// Clips deeper than this are summarized when a batch is painted, so that the next one does not
/// have to go through them again.
const DEEP_CLIP: u32 = 32;
/// Memory for the clips of one band, for each thread.
const MAX_CLIP_BYTES: usize = 32 << 20;
/// Work units added up before they are reported.
const WORK_STEP: u64 = 1 << 14;

const NONE: u32 = u32::MAX;

/// Colour of an item and how it is composited.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Paint {
    pub(crate) rgb: [f32; 3],
    pub(crate) alpha: f32,
    pub(crate) mode: BlendMode,
}

/// Area of an item before its outline is computed.
enum Outline {
    Fill {
        verbs: Range<usize>,
        matrix: Matrix,
        rule: FillRule,
    },
    Stroke {
        verbs: Range<usize>,
        matrix: Matrix,
        style: usize,
    },
    /// Coverage of each pixel of the window, which has four at most.
    Pixels([f32; 4]),
    Mask(Arc<CoverageMask>),
}

struct Item {
    outline: Outline,
    /// Pixels where it may be visible.
    window: IRect,
    clip: u32,
    paint: Paint,
}

/// Contents of a chunk as they arrive.
#[derive(Default)]
struct Draft {
    verbs: Vec<PathVerb>,
    styles: Vec<StrokeStyle>,
    items: Vec<Item>,
}

/// Items of a chunk that do not overlap each other, one after another.
#[derive(Default)]
struct Rowed {
    ranges: Vec<Range<u32>>,
    /// The first range belongs with the last one of the previous chunk.
    continues: bool,
}

/// Area of an item ready to be painted.
enum Area {
    Edges {
        range: Range<usize>,
        index: Option<BandIndex>,
        rule: FillRule,
    },
    /// All the pixels of its rectangle.
    Full,
    Pixels([f32; 4]),
    Mask(Arc<CoverageMask>),
}

struct Part {
    /// Position of its item in the chunk.
    item: u32,
    area: Area,
    rect: IRect,
    clip: u32,
    paint: Paint,
}

/// Chunk whose outlines have been computed.
struct Ready {
    edges: Vec<Edge>,
    parts: Vec<Part>,
    first_band: i32,
    /// Items of each band: where they start in `ids`, plus the end of the last one.
    starts: Vec<u32>,
    ids: Vec<u32>,
}

impl Ready {
    fn new(draft: &Draft, budget: &Budget) -> NovaResult<Self> {
        let mut edges = Vec::new();
        let mut parts = Vec::with_capacity(draft.items.len());
        let mut scratch = Scratch::default();
        let mut specks = Specks::default();
        let mut points: Vec<Point> = Vec::new();
        for (position, item) in draft.items.iter().enumerate() {
            let mut paint = item.paint;
            let mut rect = item.window;
            let from = edges.len();
            let mut outline = |f: &mut dyn FnMut(&mut EdgeSink<'_>) -> NovaResult<()>| {
                let buffer = std::mem::take(&mut points);
                let mut sink = EdgeSink::new(&mut edges, buffer, rect, budget);
                let result = f(&mut sink);
                rect = sink.rect().intersect(rect);
                points = sink.into_points();
                result
            };
            let area = match &item.outline {
                Outline::Fill {
                    verbs,
                    matrix,
                    rule,
                } => {
                    let verbs = &draft.verbs[verbs.clone()];
                    if let Some((pixels, alpha)) = specks.fill(verbs, *matrix, item.window) {
                        rect = pixels;
                        Ok(Area::Pixels(alpha))
                    } else {
                        outline(&mut |sink| sink.path(verbs, *matrix))?;
                        Err(*rule)
                    }
                }
                Outline::Stroke {
                    verbs,
                    matrix,
                    style,
                } => {
                    let (verbs, style) = (&draft.verbs[verbs.clone()], &draft.styles[*style]);
                    let apart = stroke_apart(verbs, style, *matrix, item.window, budget);
                    if let Some((mask, painted)) = apart {
                        rect = mask.rect;
                        paint.alpha *= painted as f32;
                        Ok(Area::Mask(Arc::new(mask)))
                    } else {
                        let seen = item.window.to_rect();
                        outline(&mut |sink| {
                            let scratch = &mut scratch;
                            let painted =
                                stroke(verbs, style, *matrix, seen, budget, scratch, sink, None)?;
                            paint.alpha *= painted as f32;
                            Ok(())
                        })?;
                        Err(FillRule::NonZero)
                    }
                }
                Outline::Pixels(alpha) => Ok(Area::Pixels(*alpha)),
                Outline::Mask(mask) => Ok(Area::Mask(Arc::clone(mask))),
            };
            let area = match area {
                Ok(area) => area,
                Err(_) if from == edges.len() => continue,
                Err(rule) if covers(&edges[from..], rule, rect) => {
                    edges.truncate(from);
                    Area::Full
                }
                Err(rule) => Area::Edges {
                    range: from..edges.len(),
                    index: BandIndex::new(&edges[from..], rect),
                    rule,
                },
            };
            if !rect.is_empty() && paint.alpha > 0.0 {
                parts.push(Part {
                    item: position as u32,
                    area,
                    rect,
                    clip: item.clip,
                    paint,
                });
            }
        }
        // Outlines may be kept for a long time.
        edges.shrink_to_fit();

        let range = |r: IRect| band_of(r.y0)..=band_of(r.y1 - 1);
        let first_band = parts.iter().map(|p| *range(p.rect).start()).min();
        let last_band = parts.iter().map(|p| *range(p.rect).end()).max();
        let first_band = first_band.unwrap_or(0);
        let bands = last_band.map_or(0, |last| (last - first_band + 1) as usize);
        let mut starts = vec![0u32; bands + 1];
        for part in &parts {
            for band in range(part.rect) {
                starts[(band - first_band) as usize + 1] += 1;
            }
        }
        for i in 0..bands {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let mut ids = vec![0u32; starts[bands] as usize];
        for (i, part) in parts.iter().enumerate() {
            for band in range(part.rect) {
                let at = &mut next[(band - first_band) as usize];
                ids[*at as usize] = i as u32;
                *at += 1;
            }
        }
        Ok(Self {
            edges,
            parts,
            first_band,
            starts,
            ids,
        })
    }

    /// Items that touch a band, in order.
    fn band(&self, band: i32) -> &[u32] {
        let Ok(i) = usize::try_from(band - self.first_band) else {
            return &[];
        };
        match (self.starts.get(i), self.starts.get(i + 1)) {
            (Some(&from), Some(&to)) => &self.ids[from as usize..to as usize],
            _ => &[],
        }
    }

    /// Rough estimation of the memory it uses.
    fn byte_size(&self) -> usize {
        let index = |p: &Part| match &p.area {
            Area::Edges {
                index: Some(index), ..
            } => index.byte_size(),
            Area::Mask(mask) => mask.alpha.len() * size_of::<f32>(),
            _ => 0,
        };
        self.edges.capacity() * size_of::<Edge>()
            + self.parts.capacity() * size_of::<Part>()
            + self.parts.iter().map(index).sum::<usize>()
            + (self.starts.len() + self.ids.len()) * size_of::<u32>()
    }
}

/// Coverage of an item, kept to paint it more times.
struct Traced {
    rect: IRect,
    /// Where each row starts in `runs`, plus the end of the last one.
    starts: Vec<u32>,
    runs: Vec<Run>,
    /// What it takes to find out the coverage.
    work: u64,
}

impl Traced {
    /// `room` is the amount of rows and runs that may be kept, and it is `None` if they do not fit.
    fn new(edges: &[Edge], part: &Part, scanner: &mut Scanner, room: &mut usize) -> Option<Self> {
        let Area::Edges { range, index, rule } = &part.area else {
            return None;
        };
        let (rect, before) = (part.rect, scanner.work);
        let most = room.checked_sub(rect.height() + 1)?;
        let mut starts = Vec::with_capacity(rect.height() + 1);
        let mut runs = Vec::new();
        for band in bands(rect) {
            if runs.len() > most {
                return None;
            }
            scanner.scan(
                &edges[range.clone()],
                index.as_ref(),
                *rule,
                band,
                |y, found| {
                    // The rows skipped are empty.
                    starts.resize((y - rect.y0) as usize + 1, runs.len() as u32);
                    runs.extend_from_slice(found);
                },
            );
        }
        *room = most.checked_sub(runs.len())?;
        starts.resize(rect.height() + 1, runs.len() as u32);
        runs.shrink_to_fit();
        Some(Self {
            rect,
            starts,
            runs,
            work: scanner.work - before,
        })
    }

    fn row(&self, y: i32) -> &[Run] {
        let row = (y - self.rect.y0) as usize;
        &self.runs[self.starts[row] as usize..self.starts[row + 1] as usize]
    }
}

/// Clip used by the items of a chunk, with the position of the last one.
struct UsedClip {
    node: Arc<ClipNode>,
    last: u32,
}

/// Items that are never changed again.
pub(crate) struct Chunk {
    /// Emptied when the outlines are computed.
    draft: Mutex<Draft>,
    draft_bytes: usize,
    ready: OnceLock<Result<Ready, String>>,
    /// Whether it has been added to a batch again after painting it.
    is_repeated: AtomicBool,
    /// Coverage of its items, only if it is.
    traced: OnceLock<Vec<Option<Traced>>>,
    clips: Vec<UsedClip>,
    rowed: Rowed,
    count: u32,
    /// Estimation of the work it takes, in pixels.
    cost: usize,
}

impl Chunk {
    /// The only possible error is a limit exceeded, described by the message.
    fn ready(&self, budget: &Budget) -> &Result<Ready, String> {
        self.ready.get_or_init(|| {
            let mut draft = self.draft.lock().unwrap_or_else(PoisonError::into_inner);
            let draft = std::mem::take(&mut *draft);
            Ready::new(&draft, budget).map_err(|e| match e {
                NovaError::LimitExceeded(message) => message,
                other => other.to_string(),
            })
        })
    }

    /// Computes everything that painting it needs.
    fn prepare(&self, budget: &Budget) {
        if self.ready(budget).is_ok() && self.is_repeated.load(Ordering::Relaxed) {
            self.trace(budget, || false);
        }
    }

    /// Computes the coverage of its items, unless `is_late` says that nobody waits for it.
    pub(crate) fn trace(&self, budget: &Budget, is_late: impl Fn() -> bool) {
        let Ok(ready) = self.ready(budget) else {
            return; // reported when it is painted
        };
        if self.traced.get().is_some() {
            return;
        }
        let mut scanner = Scanner::default();
        let mut room = MIN_TRACE + ready.edges.len() * TRACE_PER_EDGE;
        let mut traced = Vec::with_capacity(ready.parts.len());
        for part in &ready.parts {
            if is_late() {
                return;
            }
            traced.push(Traced::new(&ready.edges, part, &mut scanner, &mut room));
        }
        // Another thread may have been faster, with the same result.
        let _ = self.traced.set(traced);
    }

    fn is_prepared(&self) -> bool {
        let is_traced = !self.is_repeated.load(Ordering::Relaxed) || self.traced.get().is_some();
        self.ready.get().is_some() && is_traced
    }

    pub(crate) fn byte_size(&self) -> usize {
        let traced = |t: &Traced| {
            t.runs.len() * size_of::<Run>()
                + t.starts.len() * size_of::<u32>()
                + size_of::<Traced>()
        };
        let traced: usize = self
            .traced
            .get()
            .map_or(0, |all| all.iter().flatten().map(traced).sum());
        let contents = match self.ready.get() {
            Some(Ok(ready)) => ready.byte_size(),
            // The edges take more than the curves they come from.
            _ => self.draft_bytes.saturating_mul(4),
        };
        let clips: usize = self.clips.iter().map(|c| c.node.byte_size()).sum();
        let rowed = self.rowed.ranges.len() * size_of::<Range<u32>>();
        size_of::<Self>() + contents + traced + clips + rowed
    }
}

/// Queue of items.
#[derive(Default)]
pub(crate) struct Batch {
    chunks: Vec<Arc<Chunk>>,
    draft: Draft,
    /// Segments in the draft, or as many as its curves are worth.
    segments: usize,
    clips: Vec<UsedClip>,
    rowed: Rowed,
    /// The last strokes, while they do not overlap.
    row: Row,
    cost: usize,
    /// Totals of the whole batch.
    verbs: usize,
    items: usize,
    mask_bytes: usize,
    /// Computes the outlines of the first chunks before they are needed.
    outliner: Option<Outliner>,
    /// Chunks that it knows about.
    sent: usize,
}

/// Where a batch is painted.
pub(crate) enum Target<'a> {
    /// Pixels with their current contents. `group_alpha` is empty in isolated groups.
    Canvas {
        colors: &'a mut [f32],
        group_alpha: &'a mut [f32],
    },
    /// Empty surface that ends up on white paper: 8 bits per component.
    Paper(&'a mut [u8]),
}

impl Batch {
    pub(crate) fn is_empty(&self) -> bool {
        self.chunks.is_empty() && self.draft.items.is_empty()
    }

    /// Whether it is time to paint it.
    pub(crate) fn is_full(&self) -> bool {
        self.verbs >= MAX_VERBS || self.items >= MAX_ITEMS || self.mask_bytes >= MAX_MASK_BYTES
    }

    /// Starts to compute the outlines of the chunks that are complete, if they are among the first
    /// ones. The result is the same whether it is called or not.
    pub(crate) fn prepare_ahead(&mut self, budget: &Budget) {
        while self.sent < self.chunks.len().min(CHUNKS_AHEAD) {
            if self.chunks[self.sent].is_prepared() {
                self.sent += 1;
                continue;
            }
            if self.outliner.is_none() {
                self.outliner = Outliner::start(*budget);
            }
            let Some(outliner) = &self.outliner else {
                self.sent = CHUNKS_AHEAD;
                return;
            };
            outliner.send(&self.chunks[self.sent]);
            self.sent += 1;
        }
    }

    fn push(&mut self, outline: Outline, clip: &Clip, window: IRect, paint: Paint, cost: usize) {
        let at = self.draft.items.len() as u32;
        let clip = match &clip.node {
            None => NONE,
            Some(node) => {
                let known = self.clips.last_mut();
                match known.filter(|c| Arc::ptr_eq(&c.node, node)) {
                    Some(known) => known.last = at,
                    None => self.clips.push(UsedClip {
                        node: Arc::clone(node),
                        last: at,
                    }),
                }
                self.clips.len() as u32 - 1
            }
        };
        self.draft.items.push(Item {
            outline,
            window,
            clip,
            paint,
        });
        self.items += 1;
        self.cost += cost + 256;
        if self.draft.items.len() >= CHUNK_ITEMS || self.segments >= CHUNK_VERBS {
            self.seal();
        }
    }

    fn copy(&mut self, verbs: Cow<'_, [PathVerb]>) -> Range<usize> {
        let is_curve = |v: &&PathVerb| matches!(v, PathVerb::CubicTo(..));
        self.verbs += verbs.len();
        self.segments += verbs.len() + verbs.iter().filter(is_curve).count() * (CURVE - 1);
        if let Cow::Owned(verbs) = verbs {
            // It gets a chunk for itself.
            let segments = self.segments;
            self.seal();
            self.segments = segments;
            self.draft.verbs = verbs;
            return 0..self.draft.verbs.len();
        }
        let draft = &mut self.draft;
        if draft.verbs.is_empty() && !self.chunks.is_empty() {
            // In crowded pages it will be filled.
            draft.verbs.reserve(CHUNK_VERBS + verbs.len());
        }
        let from = draft.verbs.len();
        draft.verbs.extend_from_slice(&verbs);
        from..draft.verbs.len()
    }

    /// Fills a path transformed by `matrix`.
    pub(crate) fn fill(
        &mut self,
        verbs: Cow<'_, [PathVerb]>,
        matrix: Matrix,
        rule: FillRule,
        clip: &Clip,
        window: IRect,
        paint: Paint,
    ) {
        let cost = verbs.len() * 128;
        let outline = Outline::Fill {
            verbs: self.copy(verbs),
            matrix,
            rule,
        };
        self.row.close();
        self.push(outline, clip, window, paint, cost);
    }

    /// Strokes a path given in the user space of `matrix`.
    pub(crate) fn stroke(
        &mut self,
        verbs: Cow<'_, [PathVerb]>,
        matrix: Matrix,
        style: &StrokeStyle,
        clip: &Clip,
        window: IRect,
        paint: Paint,
    ) {
        let cost = verbs.len() * 256;
        let hull = match paint.mode {
            BlendMode::Normal => hull(&verbs, style, matrix),
            _ => None,
        };
        let verbs = self.copy(verbs);
        if self.draft.styles.last() != Some(style) {
            self.draft.styles.push(style.clone());
        }
        let outline = Outline::Stroke {
            verbs,
            matrix,
            style: self.draft.styles.len() - 1,
        };
        match hull.and_then(|hull| self.row.add(hull, paint.rgb)) {
            None => self.row.close(),
            Some(step) => {
                let at = self.draft.items.len() as u32;
                let rowed = &mut self.rowed;
                match rowed.ranges.last_mut() {
                    Some(last) if step == Step::Next => last.end = at + 1,
                    last => {
                        // It is the first item of its chunk if the row comes from the last one.
                        rowed.continues |= last.is_none() && step == Step::Next;
                        rowed.ranges.push(at..at + 1);
                    }
                }
            }
        }
        self.push(outline, clip, window, paint, cost);
    }

    /// Paints through a mask that lies inside `window`, or is cut by it.
    pub(crate) fn mask(&mut self, mask: CoverageMask, clip: &Clip, window: IRect, paint: Paint) {
        let rect = mask.rect.intersect(window);
        if rect.is_empty() {
            return;
        }
        self.row.close();
        let cost = rect.area();
        let outline = if mask.alpha.len() <= 4 && rect == mask.rect {
            let mut alpha = [0.0; 4];
            alpha[..mask.alpha.len()].copy_from_slice(&mask.alpha);
            Outline::Pixels(alpha)
        } else {
            self.mask_bytes += mask.alpha.len() * size_of::<f32>();
            Outline::Mask(Arc::new(mask))
        };
        self.push(outline, clip, rect, paint, cost);
    }

    /// Paints a single pixel, which lies inside the clip bounds.
    pub(crate) fn pixel(&mut self, x: i32, y: i32, cover: f32, clip: &Clip, paint: Paint) {
        let rect = IRect::new(x, y, x + 1, y + 1);
        self.row.close();
        self.push(
            Outline::Pixels([cover, 0.0, 0.0, 0.0]),
            clip,
            rect,
            paint,
            1,
        );
    }

    /// Closes the current chunk.
    fn seal(&mut self) {
        if self.draft.items.is_empty() {
            return;
        }
        let draft = std::mem::take(&mut self.draft);
        self.segments = 0;
        let draft_bytes = draft.verbs.capacity() * size_of::<PathVerb>()
            + draft.items.capacity() * size_of::<Item>();
        self.chunks.push(Arc::new(Chunk {
            count: draft.items.len() as u32,
            draft: Mutex::new(draft),
            draft_bytes,
            ready: OnceLock::new(),
            is_repeated: AtomicBool::new(false),
            traced: OnceLock::new(),
            clips: std::mem::take(&mut self.clips),
            rowed: std::mem::take(&mut self.rowed),
            cost: std::mem::take(&mut self.cost),
        }));
    }

    /// Closes the current chunk so that it has nothing in common with the next one.
    fn close(&mut self) {
        self.seal();
        self.row.close();
    }

    /// Position from which [`Batch::since`] returns what is added next.
    pub(crate) fn mark(&mut self) -> usize {
        self.close();
        self.chunks.len()
    }

    /// Everything added since `mark` returned that position, provided that nothing has been
    /// painted.
    pub(crate) fn since(&mut self, mark: usize) -> Vec<Arc<Chunk>> {
        self.close();
        self.chunks[mark..].to_vec()
    }

    /// Adds again items that were added before.
    pub(crate) fn repeat(&mut self, chunks: &[Arc<Chunk>]) {
        self.close();
        self.items += chunks.iter().map(|c| c.count as usize).sum::<usize>();
        for chunk in chunks {
            // Its coverage is worth keeping.
            chunk.is_repeated.store(true, Ordering::Relaxed);
        }
        self.chunks.extend_from_slice(chunks);
    }

    /// Paints everything on `target`, which covers `rect`, and leaves the batch empty.
    pub(crate) fn paint(
        &mut self,
        rect: IRect,
        target: Target<'_>,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<()> {
        self.seal();
        let mut batch = std::mem::take(self);
        if let Some(outliner) = &mut batch.outliner {
            outliner.close();
        }
        let clips = Clips::new(&batch.chunks);
        let mut cost: usize = batch.chunks.iter().map(|c| c.cost).sum();
        if matches!(target, Target::Paper(_)) {
            cost += rect.area() / 4;
        }
        // Nothing follows on paper, so the clip in effect is not needed any more.
        let deep = match target {
            Target::Paper(_) => None,
            Target::Canvas { .. } => clips.deepest_in_use(),
        };
        let mut summary = match deep {
            Some(node) => {
                let max = budget.max_memory_bytes;
                Some(CoverageMask::filled(node.bounds, 0.0, max)?)
            }
            None => None,
        };

        let threads = threads_for(cost);
        let new = batch.chunks.iter().filter(|c| !c.is_prepared());
        let failure: Mutex<Option<NovaError>> = Mutex::new(None);
        let fail = |e: NovaError| {
            let mut failure = failure.lock().unwrap_or_else(PoisonError::into_inner);
            failure.get_or_insert(e);
        };
        let areas = || {
            // Which limit is reported does not depend on the order in which threads run.
            for chunk in &batch.chunks {
                if let Some(Err(message)) = chunk.ready.get() {
                    fail(NovaError::LimitExceeded(message.clone()));
                    return Vec::new();
                }
            }
            let mut jobs: Vec<(IRect, Target<'_>, &mut [f32])> = Vec::new();
            let mut target = target;
            let mut summary_rows = summary.as_mut().map_or(&mut [][..], |s| &mut s.alpha[..]);
            let areas = plan(&batch.chunks, rect, threads);
            for &(area, _) in &areas {
                let part = match &mut target {
                    Target::Canvas {
                        colors,
                        group_alpha,
                    } => Target::Canvas {
                        colors: take(colors, area.area() * 4),
                        group_alpha: take(group_alpha, area.area()),
                    },
                    Target::Paper(rgb) => Target::Paper(take(rgb, area.area() * 3)),
                };
                let rows = deep.map_or(0, |node| area.intersect(node.bounds).area());
                jobs.push((area, part, take(&mut summary_rows, rows)));
            }
            // The longest jobs go first, so that no thread is left alone with one at the end.
            let mut jobs: Vec<_> = jobs.into_iter().zip(areas.iter().map(|a| a.1)).collect();
            jobs.sort_by_key(|(_, cost)| Reverse(*cost));
            jobs
        };
        par_phases(
            new.collect(),
            threads,
            |chunk: &Arc<Chunk>| chunk.prepare(budget),
            areas,
            || Painter::new(&clips, rect, deep.map_or(NONE, |node| node.id)),
            |painter, ((area, target, summary), _)| {
                let result = painter.band(&batch.chunks, area, target, budget, work);
                let result = result.and_then(|()| {
                    if !summary.is_empty()
                        && let Some(node) = deep
                    {
                        let at = painter.clip(node.id, NONE, area)?;
                        painter.live[at].fill(area.intersect(node.bounds), summary);
                    }
                    painter.report(work)
                });
                if let Err(e) = result {
                    fail(e);
                }
            },
        );
        if let Some(e) = failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(e);
        }
        if let (Some(node), Some(mask)) = (deep, summary) {
            clips.nodes[node.id as usize].node.set_covered(mask);
        }
        Ok(())
    }
}

/// Splits `rect` into areas to paint in parallel, from top to bottom, each one inside a band, with
/// an estimation of the time they take.
fn plan(chunks: &[Arc<Chunk>], rect: IRect, threads: usize) -> Vec<(IRect, usize)> {
    /// Cost of an edge in pixels painted.
    const EDGE: usize = 128;
    let first = band_of(rect.y0);
    let mut plan: Vec<(IRect, usize)> = bands(rect).map(|b| (b, b.area())).collect();
    if threads <= 1 {
        return plan;
    }
    for chunk in chunks {
        let Some(Ok(ready)) = chunk.ready.get() else {
            continue;
        };
        for part in &ready.parts {
            let area = part.rect.intersect(rect);
            if area.is_empty() {
                continue;
            }
            for band in band_of(area.y0)..=band_of(area.y1 - 1) {
                let edges = match &part.area {
                    Area::Edges { index: Some(i), .. } => i.count(band),
                    Area::Edges { range, .. } => range.len(),
                    _ => 0,
                };
                plan[(band - first) as usize].1 += edges * EDGE + area.width() * 4;
            }
        }
    }
    let total: usize = plan.iter().map(|p| p.1).sum();
    let share = (total / (threads * 8)).max(1);
    let mut split = Vec::with_capacity(plan.len() * 2);
    for (area, cost) in plan {
        let parts = (cost / share + 1).min(area.height());
        let row = |i: usize| area.y0 + (i * area.height() / parts) as i32;
        split.extend((0..parts).map(|i| {
            let rows = IRect {
                y0: row(i),
                y1: row(i + 1),
                ..area
            };
            (rows, cost / parts)
        }));
    }
    split
}

/// Clips used by the chunks that are painted.
struct Clips<'a> {
    nodes: Vec<Used<'a>>,
    /// Identifier of each clip of each chunk.
    by_chunk: Vec<Vec<u32>>,
    /// Position of the first item of each chunk.
    first_item: Vec<u32>,
    /// Number of the first row of each chunk.
    first_row: Vec<u32>,
}

struct Used<'a> {
    node: &'a ClipNode,
    parent: u32,
    /// Clips of the batch made from this one.
    children: u32,
    /// Position of the last item that uses it directly.
    last: u32,
    depth: u32,
}

#[derive(Clone, Copy)]
struct Deep {
    id: u32,
    bounds: IRect,
}

impl<'a> Clips<'a> {
    fn new(chunks: &'a [Arc<Chunk>]) -> Self {
        let mut known: HashMap<*const ClipNode, u32> = HashMap::new();
        let mut clips = Self {
            nodes: Vec::new(),
            by_chunk: Vec::with_capacity(chunks.len()),
            first_item: Vec::with_capacity(chunks.len()),
            first_row: Vec::with_capacity(chunks.len()),
        };
        let mut position = 0u32;
        let mut row = 0u32;
        let mut path: Vec<&ClipNode> = Vec::new();
        for chunk in chunks {
            let mut ids = Vec::with_capacity(chunk.clips.len());
            for clip in &chunk.clips {
                // Ancestors that are not in the list yet.
                let mut at = Some(&*clip.node);
                let mut parent = NONE;
                while let Some(node) = at {
                    if let Some(&id) = known.get(&std::ptr::from_ref(node)) {
                        parent = id;
                        break;
                    }
                    path.push(node);
                    at = node.parent().map(|p| &**p);
                }
                while let Some(node) = path.pop() {
                    let id = clips.nodes.len() as u32;
                    let mut depth = 1;
                    if let Some(p) = clips.nodes.get_mut(parent as usize) {
                        p.children += 1;
                        depth = p.depth + 1;
                    }
                    clips.nodes.push(Used {
                        node,
                        parent,
                        children: 0,
                        last: 0,
                        depth,
                    });
                    known.insert(std::ptr::from_ref(node), id);
                    parent = id;
                }
                let used = &mut clips.nodes[parent as usize];
                used.last = used.last.max(position + clip.last);
                ids.push(parent);
            }
            clips.by_chunk.push(ids);
            clips.first_item.push(position);
            position += chunk.count;
            row -= u32::from(chunk.rowed.continues && row > 0);
            clips.first_row.push(row);
            row += chunk.rowed.ranges.len() as u32;
        }
        clips
    }

    /// The last clip used, if it is the end of a long chain.
    fn deepest_in_use(&self) -> Option<Deep> {
        let id = *self.by_chunk.last()?.last()?;
        let used = &self.nodes[id as usize];
        (used.depth > DEEP_CLIP).then(|| Deep {
            id,
            bounds: used.node.bounds(),
        })
    }
}

/// Opaque pixels of a row that have not been written.
#[derive(Clone, Copy)]
struct Span {
    x0: i32,
    x1: i32,
    rgb: [f32; 3],
}

/// Rows of a band being painted.
struct Rows<'t> {
    area: IRect,
    colors: &'t mut [f32],
    group_alpha: &'t mut [f32],
    /// Sorted and disjoint.
    spans: &'t mut [Vec<Span>],
    /// Range of the pixels written in each row.
    written: &'t mut [(i32, i32)],
    kept: &'t mut Vec<Span>,
    /// What the current row of strokes has painted.
    sums: &'t mut Sums,
    work: u64,
}

impl Rows<'_> {
    /// Writes opaque pixels.
    fn write(&mut self, row: usize, x0: i32, x1: i32, rgb: [f32; 3]) {
        if x0 >= x1 {
            return;
        }
        let start = row * self.area.width();
        let (from, to) = ((x0 - self.area.x0) as usize, (x1 - self.area.x0) as usize);
        let px = [rgb[0], rgb[1], rgb[2], 1.0];
        let colors = &mut self.colors[(start + from) * 4..(start + to) * 4];
        colors
            .chunks_exact_mut(4)
            .for_each(|c| c.copy_from_slice(&px));
        if !self.group_alpha.is_empty() {
            self.group_alpha[start + from..start + to].fill(1.0);
        }
        self.mark(row, x0, x1);
        self.work += (x1 - x0) as u64;
    }

    fn mark(&mut self, row: usize, x0: i32, x1: i32) {
        let written = &mut self.written[row];
        *written = (written.0.min(x0), written.1.max(x1));
    }

    /// Takes `x0..x1` out of the spans of a row, whose pixels are written if `write`.
    fn settle(&mut self, row: usize, x0: i32, x1: i32, write: bool) {
        if self.spans[row].iter().all(|s| s.x1 <= x0 || s.x0 >= x1) {
            return;
        }
        let mut spans = std::mem::take(&mut self.spans[row]);
        let mut kept = std::mem::take(self.kept);
        kept.clear();
        for s in spans.drain(..) {
            if s.x1 <= x0 || s.x0 >= x1 {
                kept.push(s);
                continue;
            }
            if write {
                self.write(row, s.x0.max(x0), s.x1.min(x1), s.rgb);
            }
            for part in [Span { x1: x0, ..s }, Span { x0: x1, ..s }] {
                if part.x1 - part.x0 >= MIN_SPAN && kept.len() < MAX_SPANS {
                    kept.push(part);
                } else {
                    self.write(row, part.x0, part.x1, part.rgb);
                }
            }
        }
        self.spans[row] = kept;
        *self.kept = spans;
    }

    /// Paints some pixels of row `y` with the same coverage. `settled` tells that no span is there.
    fn blend(&mut self, y: i32, run: Run, paint: &Paint, settled: bool) {
        let row = (y - self.area.y0) as usize;
        let Run { x0, x1, cover } = run;
        let a = cover * paint.alpha;
        self.work += 1;
        if paint.mode == BlendMode::Normal && a >= 1.0 {
            if settled {
                return self.write(row, x0, x1, paint.rgb);
            }
            self.settle(row, x0, x1, false);
            let spans = &mut self.spans[row];
            if x1 - x0 < MIN_SPAN || spans.len() >= MAX_SPANS {
                return self.write(row, x0, x1, paint.rgb);
            }
            let at = spans.partition_point(|s| s.x0 < x0);
            let rgb = paint.rgb;
            spans.insert(at, Span { x0, x1, rgb });
            return;
        }
        if a <= 0.0 {
            return;
        }
        if !settled {
            self.settle(row, x0, x1, true);
        }
        self.mark(row, x0, x1);
        self.work += (x1 - x0) as u64;
        let start = row * self.area.width();
        let from = start + (x0 - self.area.x0) as usize;
        let to = start + (x1 - self.area.x0) as usize;
        let colors = &mut self.colors[from * 4..to * 4];
        if paint.mode == BlendMode::Normal {
            for px in colors.chunks_exact_mut(4) {
                let kept = px[3] * (1.0 - a);
                let alpha = a + kept;
                for (out, c) in px[..3].iter_mut().zip(paint.rgb) {
                    *out = (*out * kept + c * a) / alpha;
                }
                px[3] = alpha;
            }
        } else {
            let color = paint.rgb.map(f64::from);
            for px in colors.chunks_exact_mut(4) {
                let below = [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])];
                let (rgb, alpha) =
                    composite_src_over(below, f64::from(px[3]), color, f64::from(a), paint.mode);
                for (out, c) in px.iter_mut().zip(rgb) {
                    *out = c as f32;
                }
                px[3] = alpha as f32;
            }
        }
        if !self.group_alpha.is_empty() {
            for g in &mut self.group_alpha[from..to] {
                *g += a - *g * a;
            }
        }
    }

    /// Paints some pixels with an object that does not overlap the previous ones of its row.
    fn blend_apart(&mut self, y: i32, run: Run, paint: &Paint) {
        if run.cover >= 1.0 {
            // There is no room for others.
            return self.blend(y, run, paint, false);
        }
        let start = (y - self.area.y0) as usize * self.area.width();
        for x in run.x0..run.x1 {
            let pixel = start + (x - self.area.x0) as usize;
            let cover = self.sums.add(pixel, run.cover, paint.alpha);
            let x1 = x + 1;
            self.blend(y, Run { x0: x, x1, cover }, paint, false);
        }
    }

    /// Paints a row of coverage through a clip. `is_rowed` tells that it does not overlap the
    /// previous objects of its row.
    fn blend_runs(
        &mut self,
        y: i32,
        runs: &[Run],
        clip: Option<&ClipRows>,
        paint: &Paint,
        is_rowed: bool,
    ) {
        if is_rowed {
            return match clip {
                Some(clip) => {
                    intersect_runs(runs, clip.row(y), |run| self.blend_apart(y, run, paint));
                }
                None => runs.iter().for_each(|r| self.blend_apart(y, *r, paint)),
            };
        }
        if let Some(clip) = clip {
            return intersect_runs(runs, clip.row(y), |run| self.blend(y, run, paint, false));
        }
        let mut i = 0;
        while i < runs.len() {
            // Short runs close to each other only disturb the spans once.
            let is_short = |run: &Run| run.x1 - run.x0 < MIN_SPAN;
            let mut j = i + 1;
            while is_short(&runs[j - 1])
                && let Some(next) = runs.get(j).filter(|r| is_short(r))
                && next.x0 - runs[j - 1].x1 < MIN_SPAN
            {
                j += 1;
            }
            let settled = j - i > 1;
            if settled {
                let row = (y - self.area.y0) as usize;
                self.settle(row, runs[i].x0, runs[j - 1].x1, true);
            }
            for run in &runs[i..j] {
                self.blend(y, *run, paint, settled);
            }
            i = j;
        }
    }
}

/// State of a thread while it paints bands.
struct Painter<'c> {
    clips: &'c Clips<'c>,
    /// Everything that is painted, in this band and the rest.
    rect: IRect,
    /// Clip whose rows are needed after the last item.
    last_clip: u32,
    scanner: Scanner,
    /// Position in `live` of the rows of each clip in the current band, or `NONE`.
    slots: Vec<u32>,
    /// Clips whose rows depend on each one and have not been computed yet.
    waiting: Vec<u32>,
    live: Vec<ClipRows>,
    /// Clip each element of `live` belongs to, or `NONE`.
    owner: Vec<u32>,
    free: Vec<u32>,
    path: Vec<u32>,
    clip_bytes: usize,
    spans: Vec<Vec<Span>>,
    written: Vec<(i32, i32)>,
    kept: Vec<Span>,
    sums: Sums,
    /// Pixels of a band when the target does not have them.
    colors: Vec<f32>,
    row: Vec<Run>,
    work: u64,
}

impl<'c> Painter<'c> {
    fn new(clips: &'c Clips<'c>, rect: IRect, last_clip: u32) -> Self {
        let rows = BAND_ROWS as usize;
        Self {
            clips,
            rect,
            last_clip,
            scanner: Scanner::default(),
            slots: Vec::new(),
            waiting: Vec::new(),
            live: Vec::new(),
            owner: Vec::new(),
            free: Vec::new(),
            path: Vec::new(),
            clip_bytes: 0,
            spans: vec![Vec::new(); rows],
            written: vec![(i32::MAX, i32::MIN); rows],
            kept: Vec::new(),
            sums: Sums::default(),
            colors: Vec::new(),
            row: Vec::new(),
            work: 0,
        }
    }

    fn report(&mut self, work: &WorkMeter) -> NovaResult<()> {
        self.work += std::mem::take(&mut self.scanner.work);
        work.charge(std::mem::take(&mut self.work))
    }

    /// Paints one band of the target.
    fn band(
        &mut self,
        chunks: &[Arc<Chunk>],
        area: IRect,
        target: Target<'_>,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<()> {
        self.reset_clips();
        let mut own = std::mem::take(&mut self.colors);
        let mut spans = std::mem::take(&mut self.spans);
        let mut written = std::mem::take(&mut self.written);
        let mut kept = std::mem::take(&mut self.kept);
        let mut sums = std::mem::take(&mut self.sums);
        let (colors, group_alpha, paper) = match target {
            Target::Canvas {
                colors,
                group_alpha,
            } => (colors, group_alpha, None),
            Target::Paper(rgb) => {
                own.resize(area.width() * BAND_ROWS as usize * 4, 0.0);
                (&mut own[..], &mut [][..], Some(rgb))
            }
        };
        let mut rows = Rows {
            area,
            colors,
            group_alpha,
            spans: &mut spans,
            written: &mut written,
            kept: &mut kept,
            sums: &mut sums,
            work: 0,
        };
        let result = self.items(chunks, &mut rows, budget, work);
        match paper {
            Some(rgb) => rows.print(rgb),
            None => rows.finish(),
        }
        self.colors = own;
        self.spans = spans;
        self.written = written;
        self.kept = kept;
        self.sums = sums;
        result
    }

    fn items(
        &mut self,
        chunks: &[Arc<Chunk>],
        rows: &mut Rows<'_>,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<()> {
        let band = band_of(rows.area.y0);
        let mut row = NONE;
        for (c, chunk) in chunks.iter().enumerate() {
            let Ok(ready) = chunk.ready(budget) else {
                return Ok(()); // reported by the caller
            };
            let clips = self.clips;
            let mut ranges = chunk
                .rowed
                .ranges
                .iter()
                .zip(clips.first_row[c]..)
                .peekable();
            // Strokes that are alone need no care.
            let previous = chunk.rowed.continues.then_some(clips.first_row[c]);
            let next = chunks.get(c + 1).filter(|c| c.rowed.continues);
            let next = next.map(|_| clips.first_row[c + 1]);
            for &i in ready.band(band) {
                let part = &ready.parts[i as usize];
                let area = part.rect.intersect(rows.area);
                if area.is_empty() {
                    continue;
                }
                let position = clips.first_item[c] + part.item;
                while ranges.next_if(|(r, _)| r.end <= part.item).is_some() {}
                let found = ranges.peek().filter(|(r, id)| {
                    let is_alone = r.len() == 1 && previous != Some(*id) && next != Some(*id);
                    r.start <= part.item && !is_alone
                });
                let is_rowed = found.is_some();
                if let Some((_, id)) = found
                    && *id != row
                {
                    row = *id;
                    rows.sums.reset(rows.area.width() * BAND_ROWS as usize);
                }
                let id = match part.clip {
                    NONE => NONE,
                    clip => clips.by_chunk[c][clip as usize],
                };
                let clip = match id {
                    NONE => None,
                    id => Some(self.clip(id, position, rows.area)?),
                };
                let traced = chunk.traced.get().and_then(|t| t[i as usize].as_ref());
                self.part(ready, part, traced, area, clip, is_rowed, rows);
                if id != NONE {
                    self.release(id, position);
                }
                self.work += std::mem::take(&mut rows.work) + area.height() as u64;
                if self.work + self.scanner.work >= WORK_STEP {
                    self.report(work)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn part(
        &mut self,
        ready: &Ready,
        part: &Part,
        traced: Option<&Traced>,
        area: IRect,
        clip: Option<usize>,
        is_rowed: bool,
        rows: &mut Rows<'_>,
    ) {
        let clip = clip.map(|at| &self.live[at]);
        let paint = &part.paint;
        // The work must be the same as when scanning, down to the last unit, so that limits do not
        // depend on what there was time to trace. It is known for the whole item.
        if let Some(traced) = traced
            && self.rect.contains(traced.rect)
        {
            for y in area.y0..area.y1 {
                let runs = traced.row(y);
                if !runs.is_empty() {
                    rows.blend_runs(y, runs, clip, paint, is_rowed);
                }
            }
            if area.y0 == traced.rect.y0 {
                self.work += traced.work;
            }
            return;
        }
        match &part.area {
            Area::Edges { range, index, rule } => {
                let edges = &ready.edges[range.clone()];
                self.scanner
                    .scan(edges, index.as_ref(), *rule, area, |y, runs| {
                        rows.blend_runs(y, runs, clip, paint, is_rowed);
                    });
            }
            Area::Full => {
                let all = [Run {
                    x0: area.x0,
                    x1: area.x1,
                    cover: 1.0,
                }];
                for y in area.y0..area.y1 {
                    rows.blend_runs(y, &all, clip, paint, is_rowed);
                }
            }
            Area::Pixels(_) | Area::Mask(_) => {
                let (alpha, rect) = match &part.area {
                    Area::Mask(mask) => (&mask.alpha[..], mask.rect),
                    Area::Pixels(alpha) => (&alpha[..], part.rect),
                    _ => return,
                };
                for y in area.y0..area.y1 {
                    let start = (y - rect.y0) as usize * rect.width();
                    let row = &alpha[start..start + rect.width()];
                    self.row.clear();
                    for x in area.x0..area.x1 {
                        let cover = row[(x - rect.x0) as usize];
                        if cover > 0.0 {
                            match self.row.last_mut() {
                                Some(r) if r.x1 == x && r.cover == cover => r.x1 = x + 1,
                                _ => self.row.push(Run {
                                    x0: x,
                                    x1: x + 1,
                                    cover,
                                }),
                            }
                        }
                    }
                    rows.blend_runs(y, &self.row, clip, paint, is_rowed);
                }
            }
        }
    }

    // ---- Clips --------------------------------------------------------------------------------

    fn reset_clips(&mut self) {
        self.slots.clear();
        self.slots.resize(self.clips.nodes.len(), NONE);
        self.waiting.clear();
        self.waiting
            .extend(self.clips.nodes.iter().map(|n| n.children));
        self.free.clear();
        self.free.extend(0..self.live.len() as u32);
        self.owner.fill(NONE);
    }

    /// Position in `live` of the rows of a clip in a band. `item` is the one that needs them.
    fn clip(&mut self, id: u32, item: u32, area: IRect) -> NovaResult<usize> {
        let found = self.slots[id as usize];
        if found != NONE {
            return Ok(found as usize);
        }
        if self.clip_bytes > MAX_CLIP_BYTES {
            // They are computed again if they turn out to be necessary.
            self.live.clear();
            self.owner.clear();
            self.free.clear();
            self.slots.fill(NONE);
            self.clip_bytes = 0;
        }
        let nodes = &self.clips.nodes;
        self.path.clear();
        let mut at = id;
        while at != NONE && self.slots[at as usize] == NONE {
            self.path.push(at);
            at = nodes[at as usize].parent;
        }
        let mut last = 0;
        while let Some(id) = self.path.pop() {
            let Used { node, parent, .. } = nodes[id as usize];
            let to = match self.free.pop() {
                Some(to) => to as usize,
                None => {
                    self.live.push(ClipRows::default());
                    self.owner.push(NONE);
                    self.live.len() - 1
                }
            };
            let mut rows = std::mem::take(&mut self.live[to]);
            let before = rows.capacity();
            let above = match parent {
                NONE => None,
                parent => Some(&self.live[self.slots[parent as usize] as usize]),
            };
            node.rows(above, area, &mut self.scanner, &mut rows);
            self.clip_bytes += rows.capacity() - before;
            self.live[to] = rows;
            self.owner[to] = id;
            self.slots[id as usize] = to as u32;
            if parent != NONE {
                let waiting = &mut self.waiting[parent as usize];
                *waiting = waiting.saturating_sub(1);
                self.release(parent, item);
            }
            last = to;
        }
        Ok(last)
    }

    /// Reuses the rows of a clip if nothing after `item` needs them.
    fn release(&mut self, id: u32, item: u32) {
        let at = self.slots[id as usize];
        let used = &self.clips.nodes[id as usize];
        let done = used.last <= item && (id != self.last_clip || item == NONE);
        if at != NONE && self.waiting[id as usize] == 0 && done {
            self.slots[id as usize] = NONE;
            self.owner[at as usize] = NONE;
            self.free.push(at);
        }
    }
}

impl Rows<'_> {
    /// Writes the pending pixels.
    fn finish(&mut self) {
        for row in 0..self.spans.len() {
            let mut spans = std::mem::take(&mut self.spans[row]);
            for s in spans.drain(..) {
                self.write(row, s.x0, s.x1, s.rgb);
            }
            self.spans[row] = spans;
            self.written[row] = (i32::MAX, i32::MIN);
        }
    }

    /// Writes the band over white paper with 8 bits per component, and empties it.
    fn print(&mut self, rgb: &mut [u8]) {
        let width = self.area.width();
        let level = |v: f32| (v * 255.0 + 0.5) as u8;
        for (row, out) in rgb.chunks_exact_mut(width * 3).enumerate() {
            let (from, to) = self.written[row];
            let (from, to) = (from.max(self.area.x0), to.min(self.area.x1));
            let column = |x: i32| (x - self.area.x0) as usize;
            let mut x = self.area.x0;
            let colors = &mut self.colors[row * width * 4..(row + 1) * width * 4];
            let mut gap = |x0: i32, x1: i32| {
                // Pixels outside the written range are white.
                let (a, b) = (x0.max(from).min(x1), x1.min(to).max(x0));
                let (a, b) = if a < b { (a, b) } else { (x1, x1) };
                out[column(x0) * 3..column(a) * 3].fill(255);
                out[column(b) * 3..column(x1) * 3].fill(255);
                let px = colors[column(a) * 4..column(b) * 4].chunks_exact(4);
                let out = out[column(a) * 3..column(b) * 3].chunks_exact_mut(3);
                for (out, px) in out.zip(px) {
                    let a = px[3].clamp(0.0, 1.0);
                    for (o, c) in out.iter_mut().zip(px) {
                        *o = level(c.clamp(0.0, 1.0) * a + (1.0 - a));
                    }
                }
            };
            for s in &self.spans[row] {
                gap(x, s.x0);
                x = s.x1;
            }
            gap(x, self.area.x1);
            for s in &self.spans[row] {
                let px = s.rgb.map(|c| level(c.clamp(0.0, 1.0)));
                let out = &mut out[column(s.x0) * 3..column(s.x1) * 3];
                out.chunks_exact_mut(3).for_each(|o| o.copy_from_slice(&px));
            }
            if from < to {
                colors[column(from) * 4..column(to) * 4].fill(0.0);
            }
            self.spans[row].clear();
            self.written[row] = (i32::MAX, i32::MIN);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::{Winding, rasterize_mask};
    use crate::shape::Shape;
    use crate::stroke::{Scratch, stroke};
    use crate::transparency::{Compositing, GroupKind, Layer, Source};
    use nova_core::path::{LineCap, LineJoin, Path};

    const RECT: IRect = IRect::new(-7, 3, 90, 85);
    const MODES: [BlendMode; 6] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Difference,
        BlendMode::SoftLight,
        BlendMode::Luminosity,
    ];

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }

        fn unit(&mut self) -> f64 {
            self.below(1 << 20) as f64 / f64::from(1 << 20)
        }

        fn point(&mut self) -> Point {
            Point::new(self.unit() * 120.0 - 20.0, self.unit() * 110.0 - 10.0)
        }

        /// Triangles, boxes, curves and shapes that cross themselves; many boxes are large.
        fn path(&mut self) -> Path {
            let mut path = Path::new();
            match self.below(4) {
                0 => {
                    let p = self.point();
                    let round = |v: f64| if v > 40.0 { v } else { v.round() };
                    let (w, h) = (self.unit() * 140.0, self.unit() * 140.0);
                    path.push_rect(round(p.x), round(p.y), round(w), round(h));
                }
                1 => path.push_rect(-50.0, -50.0, 300.0, 300.0),
                2 => {
                    let [p, a, b, q] = [0; 4].map(|_| self.point());
                    path.move_to(p.x, p.y);
                    path.cubic_to(a.x, a.y, b.x, b.y, q.x, q.y);
                    path.close();
                }
                _ => {
                    let p = self.point();
                    path.move_to(p.x, p.y);
                    for _ in 0..2 + self.below(4) {
                        let p = self.point();
                        path.line_to(p.x, p.y);
                    }
                    path.close();
                }
            }
            path
        }

        fn paint(&mut self) -> Paint {
            let opaque = self.below(2) == 0;
            Paint {
                rgb: [self.unit(), self.unit(), self.unit()].map(|v| v as f32),
                alpha: if opaque { 1.0 } else { self.unit() as f32 },
                mode: if opaque {
                    MODES[0]
                } else {
                    MODES[self.below(MODES.len())]
                },
            }
        }
    }

    /// Paints the same random items on two layers: `now` one at a time, and `later` all together
    /// except that sometimes the ones waiting are painted.
    fn paint_both(random: &mut Random, count: usize, now: &mut Layer, later: &mut Layer) {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let origin = [Point::new(0.0, 0.0)];
        let everything = Clip::rect(RECT);
        let mut clip = everything.clone();
        for _ in 0..count {
            match random.below(6) {
                0 => clip = everything.clone(),
                1 | 2 => {
                    let rule = Winding::Fill(FillRule::EvenOdd);
                    let path = random.path();
                    clip = clip
                        .intersect(Shape::new(&path, &origin, rule, clip.bounds, &budget).unwrap());
                }
                _ => {}
            }
            if clip.bounds.is_empty() {
                continue;
            }
            let (path, paint) = (random.path(), random.paint());
            let window = clip.bounds;
            let batch = later.batch().unwrap();
            let mask = |path: &Path, winding| {
                rasterize_mask(path, &origin, winding, window, &budget).unwrap()
            };
            let coverage = match random.below(4) {
                0 => {
                    let style = StrokeStyle {
                        line_width: random.unit() * 9.0,
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Bevel,
                        ..StrokeStyle::default()
                    };
                    batch.stroke(
                        Cow::Borrowed(&path.verbs),
                        Matrix::IDENTITY,
                        &style,
                        &clip,
                        window,
                        paint,
                    );
                    let mut outline = Path::new();
                    let painted = stroke(
                        &path.verbs,
                        &style,
                        Matrix::IDENTITY,
                        window.to_rect(),
                        &budget,
                        &mut Scratch::default(),
                        &mut outline,
                        None,
                    )
                    .unwrap();
                    let mut mask = mask(&outline, Winding::Union);
                    mask.alpha.iter_mut().for_each(|a| *a *= painted as f32);
                    mask
                }
                1 => {
                    let made = mask(&path, Winding::Fill(FillRule::NonZero));
                    let copy = mask(&path, Winding::Fill(FillRule::NonZero));
                    batch.mask(made, &clip, window, paint);
                    copy
                }
                _ => {
                    let rule = FillRule::NonZero;
                    batch.fill(
                        Cow::Borrowed(&path.verbs),
                        Matrix::IDENTITY,
                        rule,
                        &clip,
                        window,
                        paint,
                    );
                    mask(&path, Winding::Fill(rule))
                }
            };
            let clip_mask = clip.mask(&budget, &work).unwrap();
            let with = Compositing {
                coverage: Some(&coverage),
                bounds: clip.bounds,
                clip: clip_mask.as_deref(),
                alpha: f64::from(paint.alpha),
                soft_mask: None,
                alpha_is_shape: false,
                mode: paint.mode,
            };
            now.paint(Source::Solid(paint.rgb), &with);
            if random.below(40) == 0 {
                later.flush(&budget, &work).unwrap();
            }
        }
        later.flush(&budget, &work).unwrap();
    }

    fn assert_close(now: &[f32], later: &[f32], scene: u64) {
        assert_eq!(now.len(), later.len());
        for (i, (a, b)) in now.iter().zip(later).enumerate() {
            assert!(
                (a - b).abs() < 2e-5,
                "scene {scene}, value {i}: {a} now and {b} later"
            );
        }
    }

    /// Colours multiplied by alpha: without it they mean nothing.
    fn premultiplied(layer: Layer) -> Vec<f32> {
        let pixels = layer.finish().0.data;
        let pixels = pixels.chunks_exact(4);
        pixels
            .flat_map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
            .collect()
    }

    #[test]
    fn painting_later_changes_nothing() {
        let budget = Budget::default();
        for scene in 1..=60u64 {
            let count = [3, 30, 200][scene as usize % 3];
            let mut random = Random(scene.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut now = Layer::isolated(RECT, &budget).unwrap();
            let mut later = Layer::isolated(RECT, &budget).unwrap();
            paint_both(&mut random, count, &mut now, &mut later);

            // A group inside, which starts with what is below or with nothing.
            let kind = GroupKind {
                isolated: scene % 2 == 0,
                knockout: false,
            };
            let mut group_now = now.nested(RECT, kind, &budget).unwrap();
            let mut group_later = later.nested(RECT, kind, &budget).unwrap();
            paint_both(&mut random, count, &mut group_now, &mut group_later);
            assert_close(
                &premultiplied(group_now),
                &premultiplied(group_later),
                scene,
            );
            assert_close(&premultiplied(now), &premultiplied(later), scene);
        }
    }

    #[test]
    fn painting_on_paper_is_the_same_as_printing_the_layer() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        for scene in 1..=40u64 {
            let mut random = Random(scene.wrapping_mul(0xD1B5_4A32_D192_ED03));
            let mut layers = [0; 2].map(|_| Layer::isolated(RECT, &budget).unwrap());
            for _ in 0..[2, 20, 150][scene as usize % 3] {
                let (path, paint) = (random.path(), random.paint());
                let clip = Clip::rect(RECT);
                for layer in &mut layers {
                    let batch = layer.batch().unwrap();
                    let rule = FillRule::EvenOdd;
                    batch.fill(
                        Cow::Borrowed(&path.verbs),
                        Matrix::IDENTITY,
                        rule,
                        &clip,
                        RECT,
                        paint,
                    );
                }
            }
            let [direct, mut painted] = layers;
            painted.flush(&budget, &work).unwrap();
            let (direct, painted) = (
                direct.print(&budget, &work).unwrap(),
                painted.print(&budget, &work).unwrap(),
            );
            let most = direct
                .rgb
                .iter()
                .zip(&painted.rgb)
                .map(|(a, b)| a.abs_diff(*b))
                .max();
            // Rounding to levels may fall on the other side.
            assert!(most.unwrap() <= 1, "scene {scene}: {most:?}");
        }
    }

    /// Many items, some of them lines side by side. Large enough to be painted by many threads.
    fn crowd(random: &mut Random, batch: &mut Batch) {
        let clip = Clip::rect(RECT);
        for i in 0..400 {
            let (path, paint) = (random.path(), random.paint());
            let (rule, m) = (FillRule::NonZero, Matrix::IDENTITY);
            let verbs = match i % 7 {
                0 => Cow::Owned(path.verbs),
                _ => Cow::Borrowed(&path.verbs[..]),
            };
            batch.fill(verbs, m, rule, &clip, RECT, paint);
            if i % 50 == 0 {
                lines(
                    batch,
                    60,
                    Matrix::new(0.8, 0.6, -0.6, 0.8, 5.3, 1.1),
                    paint.rgb,
                );
            }
        }
    }

    /// Lines side by side, 0.7 wide, from the origin upwards. Even ones go first.
    fn lines(batch: &mut Batch, count: usize, matrix: Matrix, rgb: [f32; 3]) {
        let style = StrokeStyle {
            line_width: 0.7,
            ..StrokeStyle::default()
        };
        let paint = Paint {
            rgb,
            alpha: 1.0,
            mode: BlendMode::Normal,
        };
        for i in (0..count).step_by(2).chain((1..count).step_by(2)) {
            let mut path = Path::new();
            let y = (i as f64 + 0.5) * 0.7;
            path.move_to(0.0, y);
            path.line_to(50.0, y);
            let (verbs, clip) = (Cow::Borrowed(&path.verbs[..]), Clip::rect(RECT));
            batch.stroke(verbs, matrix, &style, &clip, RECT, paint);
        }
    }

    #[test]
    fn keeping_the_coverage_changes_neither_the_result_nor_the_work() {
        let budget = Budget::default();
        for scene in 1..=12u64 {
            let paint = |prepare: &dyn Fn(&mut Batch)| {
                let work = WorkMeter::default();
                let mut layer = Layer::isolated(RECT, &budget).unwrap();
                let batch = layer.batch().unwrap();
                crowd(&mut Random(scene * 0x9E37_79B9), batch);
                batch.close();
                prepare(batch);
                layer.flush(&budget, &work).unwrap();
                (layer.finish().0.data, work.used())
            };
            let plain = paint(&|_| ());
            // All of them, only some, and by other threads while the first ones are painted.
            let some = |n: usize| {
                paint(&move |batch: &mut Batch| {
                    let chunks = batch.chunks.iter().step_by(n);
                    chunks.for_each(|c| c.trace(&Budget::default(), || false));
                })
            };
            assert!(plain == some(1) && plain == some(3), "scene {scene}");
            assert!(plain == paint(&|b| b.prepare_ahead(&Budget::default())));
            // Nobody waits for them any more.
            let late = |b: &mut Batch| b.chunks[0].trace(&Budget::default(), || true);
            assert!(plain == paint(&late));

            // Painting the same chunks again, in another place.
            let mut chunks = Vec::new();
            let mut first = Batch::default();
            crowd(&mut Random(scene * 0x9E37_79B9), &mut first);
            let mark = first.mark();
            crowd(&mut Random(scene * 0x9E37_79B9), &mut first);
            chunks.extend(first.since(mark));
            let mut layer = Layer::isolated(RECT, &budget).unwrap();
            for _ in 0..2 {
                let work = WorkMeter::default();
                layer = Layer::isolated(RECT, &budget).unwrap();
                layer.batch().unwrap().repeat(&chunks);
                layer.flush(&budget, &work).unwrap();
                assert_eq!(work.used(), plain.1);
            }
            assert!(chunks.iter().all(|c| c.traced.get().is_some()));
            assert!(layer.finish().0.data == plain.0, "scene {scene}");
        }
    }

    #[test]
    fn little_coverage_is_kept() {
        // Two edges, but many rows.
        let mut batch = Batch::default();
        let tall = IRect::new(0, 0, 10, 100_000);
        let paint = Random(1).paint();
        let mut path = Path::new();
        path.push_rect(0.5, 0.5, 4.0, 99_000.0);
        let clip = Clip::rect(tall);
        for _ in 0..3 {
            let verbs = Cow::Borrowed(&path.verbs[..]);
            let (rule, m) = (FillRule::NonZero, Matrix::IDENTITY);
            batch.fill(verbs, m, rule, &clip, tall, paint);
        }
        let chunk = &batch.since(0)[0];
        let before = chunk.ready(&Budget::default()).is_ok();
        let bytes = chunk.byte_size();
        chunk.trace(&Budget::default(), || false);
        assert!(before && chunk.traced.get().unwrap().iter().all(Option::is_none));
        assert!(chunk.byte_size() < bytes + 1000);
    }

    #[test]
    fn lines_side_by_side_leave_no_seams() {
        let budget = Budget::default();
        let turned = Matrix::new(0.8, 0.6, -0.6, 0.8, 30.3, 5.1);
        let render = |add: &dyn Fn(&mut Batch)| {
            let mut layer = Layer::isolated(RECT, &budget).unwrap();
            add(layer.batch().unwrap());
            layer.flush(&budget, &WorkMeter::default()).unwrap();
            layer.finish().0.data
        };
        let rgb = [0.2, 0.4, 0.6];
        // More than what fits in a chunk.
        let count = 60;
        let rows = render(&|batch| {
            let far = Matrix::new(1.0, 0.0, 0.0, 1.0, 0.0, 1000.0);
            lines(batch, CHUNK_VERBS / 2 - 20, far, [0.0; 3]);
            lines(batch, count, turned, rgb);
            assert!(!batch.chunks.is_empty());
        });
        let whole = render(&|batch| {
            let mut path = Path::new();
            path.push_rect(0.0, 0.0, 50.0, count as f64 * 0.7);
            let paint = Paint {
                rgb,
                alpha: 1.0,
                mode: BlendMode::Normal,
            };
            let (rule, clip) = (FillRule::NonZero, Clip::rect(RECT));
            batch.fill(path.verbs.into(), turned, rule, &clip, RECT, paint);
        });
        let alphas = |data: &[f32]| data.iter().skip(3).step_by(4).copied().collect::<Vec<_>>();
        for (i, (a, b)) in alphas(&rows).into_iter().zip(alphas(&whole)).enumerate() {
            assert!((a - b).abs() < 1e-3, "pixel {i}: {a} instead of {b}");
        }

        // The same line twice does overlap.
        let twice = render(&|batch| {
            for _ in 0..2 {
                lines(batch, 1, Matrix::new(1.0, 0.0, 0.0, 1.0, 5.0, 10.0), rgb);
            }
        });
        let most = alphas(&twice).into_iter().fold(0.0, f32::max);
        assert!((most - (1.0 - 0.3 * 0.3)).abs() < 1e-3, "{most}");
    }
}
