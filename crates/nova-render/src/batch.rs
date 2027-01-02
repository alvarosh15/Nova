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
//! - Opaque interiors are kept as spans of colour that lie below the pixels of their row, and are
//!   added to them at the end. What is hidden by a later opaque item is never written.
//! - Sealed chunks are immutable and can be painted again, in another page if necessary, without
//!   computing their outlines twice.
//!
//! If clips multiplied the coverage of what is painted through them, each object would let a little
//! of what is below show along the edges of the clip. Two objects that cover the same edge would
//! already leave more of it than there is. The pixels at the edges keep the colour of what is inside
//! apart from that of what is outside, and both are put together once, in proportion to their areas,
//! when the clip is left. Clips inside each other are left one at a time, and those in use when a
//! batch ends are still so in the next one. See [`OpenRow`]. Only soft clips, which are not areas,
//! multiply, and those with a single object inside, where the result is the same as long as their
//! sides have nothing to do with each other. If the object lies inside of the clip, sides included,
//! it is painted as if there was no clip: that is what happens with a form whose `/BBox` is the
//! area that it fills, and otherwise nearly nothing would be left of one smaller than a pixel.
//!
//! The pixels at the edges below an item whose blend mode is not linear keep the colours at each side
//! of them for the same reason. See [`Fine`].
//!
//! A path that is filled and then becomes the clip has the same edges twice. If there is something
//! else inside, it is painted as all that the new clip has inside. See [`Batch::with_twin`].

use crate::apart::{Row, Step, Sums, hull};
use crate::background::Outliner;
use crate::clip::{ClipNode, ClipRows};
use crate::dots::Placed;
use crate::gradient::{Gradient, Shade};
use crate::ink::Ink;
use crate::mix;
use crate::mosaic::{Mosaic, Piece};
use crate::picture::{self, Picture};
use crate::pool::{bands, par_phases, take};
use crate::raster::{CoverageMask, IRect, threads_for};
use crate::rope::{Rope, Segments};
use crate::scan::{
    BAND_ROWS, BandIndex, Edge, Points, Run, Scanner, band_of, box_points, intersect_runs,
};
use crate::shape::{EdgeSink, covers};
use crate::stamp::{Cells, Stamp};
use crate::state::Clip;
use crate::stroke::{Scratch, dash_load, small_disc, stroke};
use crate::tally::{Speck, Specks, stroke_apart};
use crate::transparency::{SoftMaskKind, blend_multiplied};
use crate::work::WorkMeter;
use nova_color::{BlendMode, remove_group_backdrop};
use nova_core::path::{FillRule, PathVerb, StrokeStyle};
use nova_core::pool::default_threads;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::{Builder, JoinHandle};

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
const MAX_VERBS: usize = 1 << 18;
const MAX_ITEMS: usize = 1 << 16;
const MAX_MASK_BYTES: usize = 64 << 20;
const MAX_PICTURE_BYTES: usize = 512 << 20;
/// Memory of the clips that wait. Once a batch is painted, those that lead to the last one are not
/// needed any more.
const MAX_WAITING_CLIPS: usize = 6 << 20;
/// Pixels of the shortest span that is worth keeping instead of writing it, and spans kept in a
/// row.
const MIN_SPAN: i32 = 24;
const MAX_SPANS: usize = 12;
/// Clips deeper than this are summarized when a batch is painted, so that the next one does not
/// have to go through them again.
const DEEP_CLIP: u32 = 32;
/// Nested clips whose rows are kept until nothing inside of them is left to paint, so that they can
/// be entered at any moment. Deeper ones are only entered when something is painted right in them.
const MAX_HELD: u32 = 8;
/// Runs and pixels of the clips open in a row from which they are summarized.
const MAX_OPEN: usize = 1 << 12;
const MAX_KEPT: usize = 1 << 9;
/// Edges of the polygons that are simple enough to look at which points of the pixels they take.
/// More complex shapes seldom fit with others.
pub(crate) const SIMPLE: usize = 8;
/// Memory for the clips of one band, for each thread.
const MAX_CLIP_BYTES: usize = 32 << 20;
/// Work units added up before they are reported.
const WORK_STEP: u64 = 1 << 14;

/// Groups inside each other that can wait together.
const MAX_GROUP_DEPTH: usize = 8;

const NONE: u32 = u32::MAX;
/// Ink of the items with the colour that their chunk inherits.
const INHERITED: u32 = NONE - 1;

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
    /// Stroke of a path with too many segments to be among the rest.
    Rope {
        rope: Rope,
        matrix: Matrix,
        style: usize,
    },
    /// Glyph and its position.
    Stamp(Arc<Stamp>, Point),
    /// Coverage of each pixel of the window, which has four at most.
    Pixels([f32; 4]),
    Mask(Arc<CoverageMask>),
    Picture(Arc<Picture>),
    /// The whole window.
    Window,
}

struct Item {
    /// Position in the chunk, dots included.
    position: u32,
    outline: Outline,
    /// Pixels where it may be visible.
    window: IRect,
    clip: u32,
    /// The clip with its same area, among those of the chunk, or `NONE`.
    twin: u32,
    /// Where its colours come from, `NONE` for the one in `paint` or `INHERITED`.
    ink: u32,
    paint: Paint,
}

impl Item {
    /// Whether it may be a [`Dot`], if it is small enough.
    fn is_plain(&self) -> bool {
        self.ink >= INHERITED && self.paint.mode == BlendMode::Normal && self.twin == NONE
    }
}

/// Item with four pixels at most and a plain colour, in normal mode. Crowded pages have millions, so
/// each one takes a line of the caches at most.
#[derive(Clone, Copy)]
struct Dot {
    x: i32,
    y: i32,
    /// Position in the chunk, which is not longer than `CHUNK_ITEMS`.
    position: u16,
    /// Position of its clip in the chunk plus one, or 0.
    clip: u16,
    width: u8,
    height: u8,
    /// Whether it has the colour that its chunk inherits.
    inherits: bool,
    /// Of its pixels, row by row.
    cover: [f32; 4],
    /// Its sides, relative to the first pixel, or not a number if they are not known.
    bounds: [f32; 4],
    /// Whether its clip leaves it whole.
    is_held: bool,
    rgb: [f32; 3],
    alpha: f32,
}

impl Dot {
    /// `None` if it is not so simple. `node` is its clip.
    fn new(
        position: u32,
        speck: &Speck,
        ink: (u32, u32),
        node: Option<&Arc<ClipNode>>,
        paint: Paint,
    ) -> Option<Self> {
        let (clip, ink) = ink;
        let rect = speck.rect;
        if ink < INHERITED || paint.mode != BlendMode::Normal {
            return None;
        }
        Some(Self {
            position: u16::try_from(position).ok()?,
            clip: match clip {
                NONE => 0,
                clip => u16::try_from(clip + 1).ok()?,
            },
            x: rect.x0,
            y: rect.y0,
            width: rect.width() as u8,
            height: rect.height() as u8,
            inherits: ink == INHERITED,
            cover: speck.cover,
            bounds: speck.bounds.map_or([f32::NAN; 4], |b| {
                let (x, y) = (f64::from(rect.x0), f64::from(rect.y0));
                [b.x0 - x, b.y0 - y, b.x1 - x, b.y1 - y].map(|v| v as f32)
            }),
            is_held: is_held(node, speck.bounds),
            rgb: paint.rgb,
            alpha: paint.alpha,
        })
    }

    #[inline(always)]
    fn position(&self) -> u32 {
        u32::from(self.position)
    }

    /// Whether its sides are.
    #[inline(always)]
    fn is_known(&self) -> bool {
        !self.bounds[0].is_nan()
    }

    /// Its clip among those of the chunk, or `NONE`.
    #[inline(always)]
    fn clip(&self) -> u32 {
        u32::from(self.clip).wrapping_sub(1)
    }

    #[inline(always)]
    fn rect(&self) -> IRect {
        IRect {
            x0: self.x,
            y0: self.y,
            x1: self.x + i32::from(self.width),
            y1: self.y + i32::from(self.height),
        }
    }

    /// Coverage of one of its pixels.
    #[inline(always)]
    fn cover(&self, x: i32, y: i32) -> f32 {
        let at = (y - self.y) as usize * usize::from(self.width) + (x - self.x) as usize;
        self.cover[at & 3]
    }

    /// What it takes of one of its pixels, provided that its sides are known. Its points are those
    /// of its bounds, which is enough to tell apart the dots of a crowd.
    #[inline]
    fn piece(&self, x: i32, y: i32) -> Piece {
        let (column, row) = (x - self.x, y - self.y);
        let [x0, y0, x1, y1] = self.bounds;
        let inside = |v: f32, pixel: i32| (v - pixel as f32).clamp(0.0, 1.0);
        let [left, top, right, bottom] = [x0, y0, x1, y1].map(f64::from);
        Piece {
            cover: self.cover(x, y),
            points: box_points(Rect::new(left, top, right, bottom), column, row),
            bounds: [
                inside(x0, column),
                inside(y0, row),
                inside(x1, column),
                inside(y1, row),
            ],
            is_guess: true,
            is_dot: true,
        }
    }

    /// Its sides, if they are known.
    fn extent(&self) -> Option<Rect> {
        let (x, y) = (f64::from(self.x), f64::from(self.y));
        let [left, top, right, bottom] = self.bounds.map(f64::from);
        self.is_known()
            .then(|| Rect::new(x + left, y + top, x + right, y + bottom))
    }

    /// First and last bands that it touches.
    #[inline(always)]
    fn bands(&self) -> [i32; 2] {
        [
            band_of(self.y),
            band_of(self.y + i32::from(self.height) - 1),
        ]
    }
}

/// Whether a clip leaves whole what has some bounds, if they are known.
fn is_held(node: Option<&Arc<ClipNode>>, bounds: Option<Rect>) -> bool {
    node.zip(bounds).is_some_and(|(node, b)| node.holds(b))
}

/// Contents of a chunk as they arrive.
#[derive(Default)]
struct Draft {
    verbs: Vec<PathVerb>,
    styles: Vec<StrokeStyle>,
    items: Vec<Item>,
    /// The items that are nothing else, apart from the rest.
    dots: Vec<Dot>,
}

impl Draft {
    /// How many items there are of any kind.
    fn len(&self) -> usize {
        self.items.len() + self.dots.len()
    }
}

/// Outline of a solid line with round caps that is hardly longer than a point, and how many vertices
/// it has. It is the area that a [`small_disc`] goes over.
fn small_line(
    verbs: &[PathVerb],
    style: &StrokeStyle,
    matrix: Matrix,
) -> Option<([PathVerb; 10], usize)> {
    /// The sides of the disc are not exactly as far as half of the width: about a twentieth of it.
    /// This is the product of its radius and the length from which it could be noticed.
    const MOST: f64 = 1.0 / 64.0;
    let [PathVerb::MoveTo(a), PathVerb::LineTo(b)] = *verbs else {
        return None;
    };
    let mut outline = [PathVerb::Close; 10];
    let disc = small_disc(&[PathVerb::MoveTo(a), PathVerb::LineTo(a)], style, matrix);
    if a == b {
        outline[..8].copy_from_slice(&disc?);
        return Some((outline, 8));
    }
    let (from, to) = (matrix.transform_point(a), matrix.transform_point(b));
    let (x, y) = (to.x - from.x, to.y - from.y);
    // Nothing that is not a number is less than anything.
    let is_near = x.abs() + y.abs() < 1.0;
    if !is_near {
        return None;
    }
    let corners = disc?.map(|verb| match verb {
        PathVerb::MoveTo(p) | PathVerb::LineTo(p) => p,
        _ => from,
    });
    let radius = (corners[0].x - from.x).hypot(corners[0].y - from.y);
    let is_hardly_noticed = radius * x.hypot(y) <= MOST;
    if !is_hardly_noticed {
        return None;
    }
    // The sides that look ahead are at the end of the line, and the rest at the start.
    let turn = {
        let [o, p, q] = [corners[0], corners[1], corners[2]];
        (p.x - o.x) * (q.y - p.y) - (p.y - o.y) * (q.x - p.x)
    };
    let is_ahead = |i: usize| {
        let (p, q) = (corners[i % 8], corners[(i + 1) % 8]);
        ((q.y - p.y) * x - (q.x - p.x) * y) * turn.signum() > 0.0
    };
    let mut count = 0;
    let mut was_ahead = is_ahead(7);
    for (i, p) in corners.iter().enumerate() {
        let now = is_ahead(i);
        for at_end in [was_ahead, now]
            .into_iter()
            .take(1 + usize::from(was_ahead != now))
        {
            let p = match at_end {
                true => Point::new(p.x + x, p.y + y),
                false => *p,
            };
            *outline.get_mut(count)? = match count {
                0 => PathVerb::MoveTo(p),
                _ => PathVerb::LineTo(p),
            };
            count += 1;
        }
        was_ahead = now;
    }
    Some((outline, count))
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
        /// Whether it may be a piece of a [`Mosaic`].
        is_simple: bool,
    },
    /// Glyph whose outline does not overlap itself, and its position.
    Stamp(Arc<Stamp>, Point),
    /// All the pixels of its rectangle.
    Full,
    Pixels([f32; 4]),
    Mask(Arc<CoverageMask>),
    /// With the edges of its outline, unless it is its rectangle.
    Picture {
        picture: Arc<Picture>,
        outline: Option<(Range<usize>, Option<BandIndex>)>,
    },
}

struct Part {
    /// Position of its item in the chunk.
    item: u32,
    area: Area,
    rect: IRect,
    clip: u32,
    /// Box of what it paints, if it is known.
    bounds: Option<Rect>,
    /// Whether its clip leaves it whole.
    is_held: bool,
    twin: u32,
    ink: u32,
    paint: Paint,
}

/// Chunk whose outlines have been computed.
struct Ready {
    edges: Vec<Edge>,
    parts: Vec<Part>,
    /// Parts of each band.
    ids: Bands<u32>,
    /// Those of each band, in order. The ones between two bands are in both.
    dots: Bands<Dot>,
}

/// Elements sorted by the band of rows they belong to.
struct Bands<T> {
    first: i32,
    /// Where the ones of each band start, plus the end of the last one.
    starts: Vec<u32>,
    all: Vec<T>,
}

impl<T: Copy> Bands<T> {
    /// `bands` tells the first and last bands of each element.
    fn new(elements: Vec<T>, bands: impl Fn(&T) -> [i32; 2]) -> Self {
        let mut limits = elements.iter().map(&bands);
        let Some([mut first, mut last]) = limits.next() else {
            return Self {
                first: 0,
                starts: Vec::new(),
                all: elements,
            };
        };
        for [from, to] in limits {
            first = first.min(from);
            last = last.max(to);
        }
        if first == last {
            return Self {
                first,
                starts: vec![0, elements.len() as u32],
                all: elements,
            };
        }
        // Each count is two positions ahead, so that they end up where the bands start.
        let mut starts = vec![0u32; (last - first) as usize + 3];
        let places = |element: &T| {
            let [from, to] = bands(element);
            (from - first) as usize..=(to - first) as usize
        };
        for element in &elements {
            for band in places(element) {
                starts[band + 2] += 1;
            }
        }
        for i in 2..starts.len() {
            starts[i] += starts[i - 1];
        }
        let count = starts[starts.len() - 1] as usize;
        // A stream already ordered by band, with no straddling items,
        // needs just the offsets. Keep its original storage and paint order.
        if count == elements.len() && elements.iter().map(|e| bands(e)[0]).is_sorted() {
            starts.remove(0);
            return Self {
                first,
                starts,
                all: elements,
            };
        }
        let mut all = vec![elements[0]; count];
        for element in &elements {
            for band in places(element) {
                let at = &mut starts[band + 1];
                all[*at as usize] = *element;
                *at += 1;
            }
        }
        starts.pop();
        Self { first, starts, all }
    }

    fn band(&self, band: i32) -> &[T] {
        let Ok(i) = usize::try_from(band - self.first) else {
            return &[];
        };
        match (self.starts.get(i), self.starts.get(i + 1)) {
            (Some(&from), Some(&to)) => &self.all[from as usize..to as usize],
            _ => &[],
        }
    }

    fn byte_size(&self) -> usize {
        self.all.capacity() * size_of::<T>() + self.starts.capacity() * size_of::<u32>()
    }
}

/// A path can visit a distant contour and return along the same edges.
/// Opposite traversals have zero net winding under either fill rule.
/// A hash collision only loses an opportunity to cancel a pair.
fn cancel_retraced(edges: &mut [Edge]) -> usize {
    let size = edges.len().next_power_of_two().min(1 << 20);
    let mut slots = vec![u32::MAX; size];
    for i in 0..edges.len() {
        let e = edges[i];
        let hash = e.x0.to_bits()
            ^ e.x1.to_bits().rotate_left(17)
            ^ e.y0.to_bits().rotate_left(32)
            ^ e.y1.to_bits().rotate_left(49);
        let slot = (hash.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & (size - 1);
        let other = slots[slot] as usize;
        if other < i && edges[other] == (Edge { dir: -e.dir, ..e }) {
            edges[i].dir = 0;
            edges[other].dir = 0;
            slots[slot] = u32::MAX;
        } else {
            slots[slot] = i as u32;
        }
    }
    let mut kept = 0;
    for i in 0..edges.len() {
        if edges[i].dir != 0 {
            edges[kept] = edges[i];
            kept += 1;
        }
    }
    kept
}

impl Ready {
    /// `clips` and `inks` are those of the chunk.
    fn new(
        draft: Draft,
        clips: &[UsedClip],
        inks: &[Arc<Ink>],
        budget: &Budget,
    ) -> NovaResult<Self> {
        let mut edges = Vec::new();
        let mut dots = draft.dots;
        let mut more_dots = Vec::new();
        let mut parts = Vec::with_capacity(draft.items.len());
        let mut scratch = Scratch::default();
        let mut specks = Specks::default();
        let mut scanner = Scanner::default();
        let mut points: Vec<Point> = Vec::new();
        for item in &draft.items {
            // Pixels and points, if they are few.
            let mut small = None;
            // Box of what it paints, if it is known.
            let mut bounds = None;
            let mut paint = item.paint;
            let mut rect = item.window;
            let from = edges.len();
            let mut outline = |f: &mut dyn FnMut(&mut EdgeSink<'_>) -> NovaResult<()>| {
                let buffer = std::mem::take(&mut points);
                let mut sink = EdgeSink::new(&mut edges, buffer, rect, budget);
                let result = f(&mut sink);
                rect = sink.rect().intersect(rect);
                bounds = sink.bounds();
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
                    if let Some(speck) = specks.fill(verbs, *matrix, item.window) {
                        rect = speck.rect;
                        small = Some(speck);
                        Ok(Area::Pixels(speck.cover))
                    } else {
                        outline(&mut |sink| sink.path(verbs, *matrix))?;
                        if edges.len() - from >= 1 << 16 {
                            let kept = cancel_retraced(&mut edges[from..]);
                            edges.truncate(from + kept);
                        }
                        Err(*rule)
                    }
                }
                Outline::Stroke { matrix, style, .. } | Outline::Rope { matrix, style, .. } => {
                    let style = &draft.styles[*style];
                    let path = match &item.outline {
                        Outline::Stroke { verbs, .. } => {
                            Segments::Verbs(&draft.verbs[verbs.clone()])
                        }
                        Outline::Rope { rope, .. } => Segments::Rope(rope),
                        _ => continue,
                    };
                    let apart = stroke_apart(path, style, *matrix, item.window, budget);
                    if let Some((mask, painted)) = apart {
                        rect = mask.rect;
                        paint.alpha *= painted as f32;
                        Ok(Area::Mask(Arc::new(mask)))
                    } else {
                        let seen = item.window.to_rect();
                        let mut all = Vec::new();
                        let verbs = match path {
                            Segments::Verbs(verbs) => verbs,
                            Segments::Rope(rope) => {
                                rope.unpack(&mut all);
                                &all
                            }
                        };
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
                Outline::Stamp(stamp, at) => {
                    let flat = stamp.flat(budget);
                    let own = flat.map(|flat| flat.rect(*at));
                    // The sides of the window do not cut it.
                    let window = item.window;
                    match own.filter(|r| r.x0 >= window.x0 && r.x1 <= window.x1) {
                        Some(own) => {
                            rect = own.intersect(window);
                            Ok(Area::Stamp(Arc::clone(stamp), *at))
                        }
                        None => {
                            let verbs = &stamp.path().verbs;
                            outline(&mut |sink| sink.path(verbs, stamp.matrix(*at)))?;
                            Err(FillRule::NonZero)
                        }
                    }
                }
                Outline::Window => {
                    if let Some(Ink::Group(group)) = inks.get(item.ink as usize).map(|ink| &**ink) {
                        bounds = group.extent(budget);
                    }
                    Ok(Area::Full)
                }
                Outline::Pixels(alpha) => Ok(Area::Pixels(*alpha)),
                Outline::Mask(mask) => Ok(Area::Mask(Arc::clone(mask))),
                Outline::Picture(picture) => {
                    if let Some(path) = &picture.outline {
                        outline(&mut |sink| sink.path(&path.verbs, Matrix::IDENTITY))?;
                    }
                    let edges = &edges[from..];
                    let outline = picture
                        .outline
                        .as_ref()
                        .map(|_| (from..from + edges.len(), BandIndex::new(edges, rect)));
                    Ok(Area::Picture {
                        picture: Arc::clone(picture),
                        outline,
                    })
                }
            };
            let area = match area {
                Ok(area) => area,
                Err(_) if from == edges.len() => continue,
                Err(rule) if covers(&edges[from..], rule, rect) => {
                    edges.truncate(from);
                    Area::Full
                }
                Err(rule) if rect.area() <= Speck::MAX && item.is_plain() => {
                    let speck = Speck::scan(&edges[from..], rule, rect, &mut scanner);
                    edges.truncate(from);
                    small = Some(speck);
                    Area::Pixels(speck.cover)
                }
                Err(rule) => Area::Edges {
                    range: from..edges.len(),
                    index: BandIndex::new(&edges[from..], rect),
                    rule,
                    // Strokes seldom fit with others, unless they are together in a row.
                    is_simple: matches!(item.outline, Outline::Fill { .. })
                        && edges.len() - from <= SIMPLE,
                },
            };
            if rect.is_empty() || paint.alpha <= 0.0 {
                continue;
            }
            let position = item.position;
            let node = clips.get(item.clip as usize).map(|clip| &clip.node);
            let dot = match &area {
                Area::Pixels(cover) if item.twin == NONE => {
                    let speck = small.unwrap_or(Speck {
                        rect,
                        cover: *cover,
                        bounds: None,
                    });
                    Dot::new(position, &speck, (item.clip, item.ink), node, paint)
                }
                _ => None,
            };
            if let Some(dot) = dot {
                more_dots.push(dot);
            } else {
                parts.push(Part {
                    item: position,
                    area,
                    rect,
                    clip: item.clip,
                    bounds,
                    is_held: is_held(node, bounds),
                    twin: item.twin,
                    ink: item.ink,
                    paint,
                });
            }
        }
        // Outlines may be kept for a long time.
        edges.shrink_to_fit();
        parts.shrink_to_fit();
        if dots.is_empty() {
            dots = more_dots;
        } else if !more_dots.is_empty() {
            dots.append(&mut more_dots);
            dots.sort_by_key(|dot| dot.position);
        }
        let range = |i: &u32| {
            let rect = parts[*i as usize].rect;
            [band_of(rect.y0), band_of(rect.y1 - 1)]
        };
        Ok(Self {
            ids: Bands::new((0..parts.len() as u32).collect(), range),
            dots: Bands::new(dots, Dot::bands),
            edges,
            parts,
        })
    }

    /// Rough estimation of the memory it uses.
    fn byte_size(&self) -> usize {
        let index = |p: &Part| match &p.area {
            Area::Edges {
                index: Some(index), ..
            } => index.byte_size(),
            Area::Mask(mask) => mask.alpha.len() * size_of::<f32>(),
            Area::Picture { picture, .. } => picture.byte_size(),
            _ => 0,
        };
        self.edges.capacity() * size_of::<Edge>()
            + self.parts.capacity() * size_of::<Part>()
            + self.parts.iter().map(index).sum::<usize>()
            + self.ids.byte_size()
            + self.dots.byte_size()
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
        // If it is simple, its coverage is not all that matters.
        let Area::Edges {
            range,
            index,
            rule,
            is_simple: false,
        } = &part.area
        else {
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

/// Clip used by the items of a chunk, with the position of the last one and whether there are
/// several.
struct UsedClip {
    node: Arc<ClipNode>,
    last: u32,
    is_shared: bool,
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
    /// Clips with the area of an item, and its position.
    twins: Vec<(u32, Arc<ClipNode>)>,
    inks: Vec<Arc<Ink>>,
    /// Colour that was not known when some items were added.
    inherited: OnceLock<[f32; 3]>,
    rowed: Rowed,
    /// Whether some mode of its items [`is_curved`].
    is_curved: bool,
    count: u32,
    /// The same with the ones of the groups that wait in it.
    total: usize,
    /// Estimation of the work it takes, in pixels.
    cost: usize,
}

impl Chunk {
    /// The only possible error is a limit exceeded, described by the message.
    fn ready(&self, budget: &Budget) -> &Result<Ready, String> {
        self.ready.get_or_init(|| {
            let mut draft = self.draft.lock().unwrap_or_else(PoisonError::into_inner);
            let draft = std::mem::take(&mut *draft);
            Ready::new(draft, &self.clips, &self.inks, budget).map_err(|e| match e {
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
        let nodes = self.clips.iter().map(|c| &c.node);
        let nodes = nodes.chain(self.twins.iter().map(|t| &t.1));
        let clips: usize = nodes.map(|node| node.byte_size()).sum();
        let rowed = self.rowed.ranges.len() * size_of::<Range<u32>>();
        let inks: usize = self.inks.iter().map(|ink| ink.byte_size()).sum();
        size_of::<Self>() + contents + traced + clips + inks + rowed
    }
}

/// Transparency group whose items are painted, apart, when it is composited.
pub(crate) struct Group {
    pub(crate) rect: IRect,
    chunks: Vec<Arc<Chunk>>,
    size: Size,
    cost: usize,
    /// Groups inside each other, this one included.
    depth: usize,
    /// Whether its items are composited with what is below the group, which is not isolated
    /// (§11.4.4).
    sees_below: bool,
}

impl Group {
    /// Box of what it paints, if it is a single item. The coverage of several ones may add up to more
    /// than the area of the clip that is around them.
    fn extent(&self, budget: &Budget) -> Option<Rect> {
        let [chunk] = &self.chunks[..] else {
            return None;
        };
        if chunk.count != 1 {
            return None;
        }
        // What is wrong with it is reported when it is painted.
        let ready = chunk.ready(budget).as_ref().ok()?;
        match (&ready.parts[..], &ready.dots.all[..]) {
            ([part], []) => part.bounds,
            // Those between two bands are twice.
            ([], [dot, ..]) => dot.extent(),
            _ => None,
        }
    }

    pub(crate) fn cost(&self) -> usize {
        self.cost
    }

    pub(crate) fn byte_size(&self) -> usize {
        self.chunks.iter().map(|c| c.byte_size()).sum()
    }
}

/// Adds the chunks of a batch to `all`, with those of its groups before them.
fn every_chunk<'a>(chunks: &'a [Arc<Chunk>], all: &mut Vec<&'a Arc<Chunk>>) {
    for chunk in chunks {
        for ink in &chunk.inks {
            if let Ink::Group(group) = &**ink {
                every_chunk(&group.chunks, all);
            }
        }
        all.push(chunk);
    }
}

/// What takes memory or time in a batch, groups included.
#[derive(Clone, Copy, Default)]
struct Size {
    verbs: usize,
    items: usize,
    mask_bytes: usize,
    picture_bytes: usize,
    clip_bytes: usize,
}

impl Size {
    fn is_full(&self) -> bool {
        self.verbs >= MAX_VERBS
            || self.items >= MAX_ITEMS
            || self.mask_bytes >= MAX_MASK_BYTES
            || self.picture_bytes >= MAX_PICTURE_BYTES
            || self.clip_bytes >= MAX_WAITING_CLIPS
    }
}

/// Queue of items.
#[derive(Default)]
pub(crate) struct Batch {
    chunks: Vec<Arc<Chunk>>,
    draft: Draft,
    /// Where the colours of the items being added come from.
    ink: Option<Arc<Ink>>,
    /// Whether they come from whatever this batch is appended to.
    inherits: bool,
    /// Inks used by the draft, and items of its groups.
    inks: Vec<Arc<Ink>>,
    inner: usize,
    /// Most groups inside each other.
    depth: usize,
    /// Segments in the draft, or as many as its curves are worth.
    segments: usize,
    clips: Vec<UsedClip>,
    /// The last one of the previous chunk.
    last_clip: Option<Arc<ClipNode>>,
    twins: Vec<(u32, Arc<ClipNode>)>,
    /// Clip with the area of the item being added.
    twin: Option<Arc<ClipNode>>,
    rowed: Rowed,
    /// The last strokes, while they do not overlap.
    row: Row,
    cost: usize,
    /// Of the whole batch.
    size: Size,
    /// Computes the outlines of the first chunks before they are needed.
    outliner: Option<Outliner>,
    /// The same for the groups.
    others: Vec<Outliner>,
    /// Cancellation flag for chunks submitted to a session [`PaintPool`].
    stop_trace: Option<Arc<AtomicBool>>,
    /// Chunks that it knows about.
    sent: usize,
    /// To find out at once which fills are dots, if the batch is filled in a thread of its own.
    specks: Option<Box<Specks>>,
    /// Clips in use where it is painted, if there may be more batches.
    kept: Option<Arc<Kept>>,
}

/// Clips that were in use in each row when the last batch was painted.
#[derive(Default)]
pub(crate) struct Kept {
    rows: Mutex<Vec<KeptRow>>,
    /// Memory of the painters of the last batch, for the ones of the next one.
    painters: Mutex<Vec<PainterScratch>>,
}

/// `None` if there was not any, or if something else has been painted since then.
type KeptRow = Option<Box<KeptClips>>;

struct KeptClips {
    /// The clips of `open`, whose identifiers mean nothing in another batch.
    nodes: Vec<Arc<ClipNode>>,
    open: OpenRow,
    /// What each pixel of `open.left` had inside.
    inside: Vec<Sum>,
}

impl Kept {
    /// Some rows, from the first one of the surface, have been painted in another way.
    pub(crate) fn forget(&self, rows: Range<usize>) {
        let mut kept = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
        kept.iter_mut()
            .take(rows.end)
            .skip(rows.start)
            .for_each(|row| *row = None);
    }
}

/// Where a batch is painted.
pub(crate) enum Target<'a> {
    /// Pixels with their current contents. `group_alpha` is empty in isolated groups.
    Canvas {
        colors: &'a mut [f32],
        group_alpha: &'a mut [f32],
        /// Where the next batch may go on, for each row. It may be empty.
        mosaics: &'a mut [Mosaic],
    },
    /// Empty surface that ends up on white paper: 8 bits per component. The first `white` bytes
    /// already are.
    Paper { rgb: &'a mut [u8], white: usize },
    /// Empty surface of which only the values of a soft mask are wanted.
    Values {
        values: &'a mut [f32],
        kind: SoftMaskKind,
    },
}

impl Batch {
    pub(crate) fn is_empty(&self) -> bool {
        self.chunks.is_empty() && self.draft.len() == 0
    }

    /// Whether it is time to paint it.
    pub(crate) fn is_full(&self) -> bool {
        self.size.is_full()
    }

    /// Sets where to find the clips that were in use after the previous batch of the same surface, and
    /// where to leave its own. Without it, what is inside and outside of them is put together.
    pub(crate) fn follow(&mut self, kept: &Arc<Kept>) {
        self.kept = Some(Arc::clone(kept));
    }

    /// Empty batch to be filled in a thread with nothing else to do meanwhile.
    pub(crate) fn unhurried() -> Self {
        Self {
            specks: Some(Box::default()),
            ..Self::default()
        }
    }

    /// Whether it can be painted as part of another one, without a surface of its own.
    pub(crate) fn can_be_group(&self) -> bool {
        let size = Size {
            // What is around it will be painted soon, and it is not worth a surface.
            clip_bytes: 0,
            ..self.size
        };
        self.depth < MAX_GROUP_DEPTH && !size.is_full()
    }

    /// Turns what is waiting into a group that covers `rect`, to be painted in `other`. With
    /// `sees_below` it is not isolated.
    pub(crate) fn into_group(mut self, rect: IRect, sees_below: bool, other: &mut Self) -> Group {
        self.seal();
        if let Some(stop) = self.stop_trace.take() {
            stop.store(true, Ordering::Relaxed);
        }
        if let Some(mut outliner) = self.outliner.take() {
            outliner.close();
            other.others.push(outliner);
        }
        other.others.append(&mut self.others);
        Group {
            rect,
            cost: self.chunks.iter().map(|c| c.cost).sum::<usize>() + rect.area(),
            chunks: std::mem::take(&mut self.chunks),
            size: self.size,
            depth: self.depth + 1,
            sees_below,
        }
    }

    /// Starts to compute the outlines of the chunks that are complete, if they are among the first
    /// ones. The result is the same whether it is called or not.
    #[cfg_attr(not(test), allow(dead_code))]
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

    /// Like [`Batch::prepare_ahead`], submitting chunks to a persistent session [`PaintPool`]
    /// without spawning per-page OS threads.
    pub(crate) fn prepare_ahead_with_pool(&mut self, budget: &Budget, pool: &PaintPool) {
        if pool.max_workers == 0 {
            self.sent = CHUNKS_AHEAD;
            return;
        }
        while self.sent < self.chunks.len().min(CHUNKS_AHEAD) {
            if self.chunks[self.sent].is_prepared() {
                self.sent += 1;
                continue;
            }
            let stop = self.stop_trace.get_or_insert_with(Arc::default);
            pool.submit_trace(&self.chunks[self.sent], *budget, stop);
            self.sent += 1;
        }
    }

    /// Clip and ink of the next item.
    #[inline]
    fn clip_and_ink(&mut self, clip: &Clip) -> (u32, u32) {
        let at = self.draft.len() as u32;
        let clip = match &clip.node {
            None => NONE,
            Some(node) => {
                match self.clips.last_mut() {
                    Some(known) if Arc::ptr_eq(&known.node, node) => {
                        (known.last, known.is_shared) = (at, true);
                    }
                    last => {
                        let is_known = |last: &Arc<_>| Arc::ptr_eq(last, node);
                        // Painting before only releases the clips of long chains, and things that
                        // fit together are better painted at once.
                        if node.depth() > DEEP_CLIP
                            && !self.last_clip.as_ref().is_some_and(is_known)
                        {
                            let last = last.map(|known| &known.node);
                            let bytes = node.bytes_after(last.or(self.last_clip.as_ref()));
                            self.size.clip_bytes += bytes;
                        }
                        self.clips.push(UsedClip {
                            node: Arc::clone(node),
                            last: at,
                            is_shared: false,
                        });
                    }
                }
                self.clips.len() as u32 - 1
            }
        };
        let ink = match &self.ink {
            None if self.inherits => INHERITED,
            None => NONE,
            Some(ink) => {
                if !self.inks.last().is_some_and(|last| Arc::ptr_eq(last, ink)) {
                    self.inks.push(Arc::clone(ink));
                }
                self.inks.len() as u32 - 1
            }
        };
        (clip, ink)
    }

    fn push(&mut self, outline: Outline, clip: &Clip, window: IRect, paint: Paint, cost: usize) {
        let (clip, ink) = self.clip_and_ink(clip);
        let position = self.draft.len() as u32;
        let twin = match self.twin.take() {
            Some(node) => {
                self.twins.push((position, node));
                self.twins.len() as u32 - 1
            }
            None => NONE,
        };
        self.draft.items.push(Item {
            position,
            outline,
            window,
            clip,
            twin,
            ink,
            paint,
        });
        self.count_item(cost);
    }

    #[inline]
    fn count_item(&mut self, cost: usize) {
        self.size.items += 1;
        self.cost += cost + 256;
        if self.draft.len() >= CHUNK_ITEMS || self.segments >= CHUNK_VERBS {
            self.seal();
        }
    }

    fn copy(&mut self, verbs: Cow<'_, [PathVerb]>) -> Range<usize> {
        let is_curve = |v: &&PathVerb| matches!(v, PathVerb::CubicTo(..));
        self.size.verbs += verbs.len();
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

    /// Runs `add`, which adds one item with the colours of `ink`. The colour of its paint does not
    /// matter.
    pub(crate) fn with_ink(&mut self, ink: Ink, add: impl FnOnce(&mut Self)) {
        self.cost += ink.cost();
        let size = &mut self.size;
        match &ink {
            Ink::Group(group) => {
                size.verbs += group.size.verbs;
                size.items += group.size.items;
                size.mask_bytes += group.size.mask_bytes;
                size.clip_bytes += group.size.clip_bytes;
                size.picture_bytes = size.picture_bytes.saturating_add(group.size.picture_bytes);
                self.inner += group.size.items;
                self.depth = self.depth.max(group.depth);
            }
            _ => size.picture_bytes = size.picture_bytes.saturating_add(ink.byte_size()),
        }
        self.row.close();
        self.ink = Some(Arc::new(ink));
        add(self);
        self.ink = None;
    }

    /// Runs `add`, which adds one item with the same area as `twin`: the clip that comes next, made
    /// from the one of the item with the same path (§8.5.4).
    ///
    /// Where the path takes a part of a pixel, what is painted later through the clip lies exactly
    /// over the item. If the item were composited on its own, with its coverage, a part of it would
    /// show around what covers it.
    pub(crate) fn with_twin(&mut self, twin: Option<&Arc<ClipNode>>, add: impl FnOnce(&mut Self)) {
        self.twin = twin.cloned();
        add(self);
        self.twin = None;
    }

    /// Paints the whole window, except where the clip or the ink in use have nothing.
    pub(crate) fn window(&mut self, clip: &Clip, window: IRect, paint: Paint) {
        if !window.is_empty() {
            self.row.close();
            self.push(Outline::Window, clip, window, paint, 0);
        }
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
        if self.ink.is_none()
            && self.twin.is_none()
            && paint.mode == BlendMode::Normal
            && let Some(specks) = &mut self.specks
            && let Some(speck) = specks.fill(&verbs, matrix, window)
        {
            return self.pixels(&speck, clip, paint);
        }
        let cost = verbs.len() * 128;
        let outline = Outline::Fill {
            verbs: self.copy(verbs),
            matrix,
            rule,
        };
        self.row.close();
        self.push(outline, clip, window, paint, cost);
    }

    /// Paints a glyph with some size and orientation, given by `matrix`, at a position.
    pub(crate) fn glyph(
        &mut self,
        glyph: &Placed,
        matrix: Matrix,
        at: Point,
        clip: &Clip,
        window: IRect,
        paint: Paint,
    ) {
        let Some(stamp) = &glyph.stamp else {
            let verbs = Cow::Borrowed(&glyph.outline.path.verbs[..]);
            let matrix = Matrix {
                e: at.x,
                f: at.y,
                ..matrix
            };
            return self.fill(verbs, matrix, FillRule::NonZero, clip, window, paint);
        };
        // Glyphs that are new take much longer than the rest.
        self.segments += 2 + stamp.count();
        self.row.close();
        let cost = stamp.path().verbs.len() * 32;
        self.push(
            Outline::Stamp(Arc::clone(stamp), at),
            clip,
            window,
            paint,
            cost,
        );
    }

    /// Strokes a path given in the user space of `matrix`. Returns its [`dash_load`].
    pub(crate) fn stroke(
        &mut self,
        verbs: Cow<'_, [PathVerb]>,
        matrix: Matrix,
        style: &StrokeStyle,
        clip: &Clip,
        window: IRect,
        paint: Paint,
    ) -> usize {
        if self.ink.is_none()
            && self.twin.is_none()
            && paint.mode == BlendMode::Normal
            && let Some((outline, count)) = small_line(&verbs, style, matrix)
            && let Some(speck) = self.specks.get_or_insert_with(Box::default).fill(
                &outline[..count],
                Matrix::IDENTITY,
                window,
            )
        {
            self.size.verbs += verbs.len();
            self.segments += verbs.len();
            self.pixels(&speck, clip, paint);
            return 0;
        }
        let dashes = dash_load(&verbs, style, matrix, window.to_rect());
        let cost = (verbs.len() + dashes) * 256;
        let hull = match paint.mode {
            BlendMode::Normal => hull(&verbs, style, matrix),
            _ => None,
        };
        let verbs = self.copy(verbs);
        // Dashes take room once there are outlines, however short the path is.
        self.size.verbs += dashes;
        self.segments += dashes;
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
                let at = self.draft.len() as u32;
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
        dashes
    }

    /// The same as [`Batch::stroke`] for a very long path.
    pub(crate) fn stroke_rope(
        &mut self,
        rope: Rope,
        matrix: Matrix,
        style: &StrokeStyle,
        clip: &Clip,
        window: IRect,
        paint: Paint,
    ) {
        // It gets a chunk for itself.
        self.close();
        let count = rope.len();
        self.size.verbs += count;
        self.segments = count;
        self.draft.styles.push(style.clone());
        let outline = Outline::Rope {
            rope,
            matrix,
            style: 0,
        };
        self.push(outline, clip, window, paint, count * 256);
        self.seal();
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
            self.size.mask_bytes += mask.alpha.len() * size_of::<f32>();
            Outline::Mask(Arc::new(mask))
        };
        self.push(outline, clip, rect, paint, cost);
    }

    /// Paints an image. The colour of `paint` only matters in stencils.
    pub(crate) fn picture(&mut self, picture: Picture, clip: &Clip, window: IRect, paint: Paint) {
        let rect = picture.rect.intersect(window);
        if rect.is_empty() {
            return;
        }
        self.row.close();
        // Images are usually shared with a cache, but they may not last there.
        let bytes = &mut self.size.picture_bytes;
        *bytes = bytes.saturating_add(picture.byte_size());
        let cost = picture.cost;
        self.push(Outline::Picture(Arc::new(picture)), clip, rect, paint, cost);
    }

    /// Paints four pixels at most, which lie inside the clip bounds.
    pub(crate) fn pixels(&mut self, speck: &Speck, clip: &Clip, paint: Paint) {
        let Speck { rect, cover, .. } = *speck;
        debug_assert!(rect.area() <= cover.len());
        self.row.close();
        let ink = self.clip_and_ink(clip);
        let position = self.draft.len() as u32;
        let Some(dot) = Dot::new(position, speck, ink, clip.node.as_ref(), paint) else {
            return self.push(Outline::Pixels(cover), clip, rect, paint, rect.area());
        };
        if self.draft.dots.is_empty() && !self.chunks.is_empty() {
            // In crowded pages there will be more.
            self.draft.dots.reserve(CHUNK_ITEMS);
        }
        self.draft.dots.push(dot);
        self.count_item(rect.area());
    }

    /// Closes the current chunk.
    fn seal(&mut self) {
        if self.draft.len() == 0 {
            return;
        }
        let draft = std::mem::take(&mut self.draft);
        self.segments = 0;
        if let Some(clip) = self.clips.last() {
            self.last_clip = Some(Arc::clone(&clip.node));
        }
        let rope = |item: &Item| match &item.outline {
            Outline::Rope { rope, .. } => rope.byte_size(),
            _ => 0,
        };
        let draft_bytes = draft.verbs.capacity() * size_of::<PathVerb>()
            + draft.items.capacity() * size_of::<Item>()
            + draft.dots.capacity() * size_of::<Dot>()
            + draft.items.first().map_or(0, rope);
        self.chunks.push(Arc::new(Chunk {
            is_curved: draft.items.iter().any(|item| is_curved(item.paint.mode)),
            count: draft.len() as u32,
            total: draft.len() + std::mem::take(&mut self.inner),
            draft: Mutex::new(draft),
            draft_bytes,
            ready: OnceLock::new(),
            is_repeated: AtomicBool::new(false),
            traced: OnceLock::new(),
            clips: std::mem::take(&mut self.clips),
            twins: std::mem::take(&mut self.twins),
            inks: std::mem::take(&mut self.inks),
            inherited: OnceLock::new(),
            rowed: std::mem::take(&mut self.rowed),
            cost: std::mem::take(&mut self.cost),
        }));
    }

    /// Closes the current chunk so that it has nothing in common with the next one.
    pub(crate) fn close(&mut self) {
        self.seal();
        self.row.close();
    }

    /// Computes the outlines of the chunks that are complete.
    pub(crate) fn prepare(&mut self, budget: &Budget) {
        for chunk in &self.chunks[self.sent..] {
            chunk.prepare(budget);
        }
        self.sent = self.chunks.len();
    }

    /// Sets whether the colour of the next items is the one given to [`Batch::append`], instead of
    /// that of their paint.
    pub(crate) fn inherit(&mut self, inherits: bool) {
        self.inherits = inherits;
    }

    /// Adds the items of another batch, which has no groups. Those that inherit their colour get
    /// `rgb`.
    pub(crate) fn append(&mut self, mut other: Self, rgb: [f32; 3]) {
        self.close();
        other.close();
        for chunk in &other.chunks {
            // It does not have any yet.
            let _ = chunk.inherited.set(rgb);
        }
        let (size, added) = (&mut self.size, other.size);
        size.verbs += added.verbs;
        size.items += added.items;
        size.mask_bytes += added.mask_bytes;
        size.clip_bytes += added.clip_bytes;
        size.picture_bytes = size.picture_bytes.saturating_add(added.picture_bytes);
        self.chunks.append(&mut other.chunks);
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
        self.size.items += chunks.iter().map(|c| c.total).sum::<usize>();
        for chunk in chunks {
            for ink in &chunk.inks {
                if let Ink::Group(group) = &**ink {
                    self.depth = self.depth.max(group.depth);
                }
            }
            // Its coverage is worth keeping.
            chunk.is_repeated.store(true, Ordering::Relaxed);
        }
        self.chunks.extend_from_slice(chunks);
    }

    /// Paints everything on `target` using a persistent session [`PaintPool`] to avoid per-page
    /// thread spawning and painter buffer reallocations.
    pub(crate) fn paint_with_pool(
        &mut self,
        rect: IRect,
        target: Target<'_>,
        budget: &Budget,
        work: &Arc<WorkMeter>,
        pool: &PaintPool,
    ) -> NovaResult<()> {
        let Target::Paper { rgb, white } = target else {
            return self.paint(rect, target, budget, work);
        };
        self.seal();
        let mut batch = std::mem::take(self);
        if let Some(stop) = batch.stop_trace.take() {
            stop.store(true, Ordering::Relaxed);
        }
        for outliner in batch.outliner.iter_mut().chain(&mut batch.others) {
            outliner.close();
        }
        if batch.chunks.is_empty() {
            if white < rgb.len() {
                rgb[white..].fill(u8::MAX);
            }
            return Ok(());
        }
        pool.paint_paper(batch.chunks, rect, rgb, white, budget, work)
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
        if let Some(stop) = batch.stop_trace.take() {
            stop.store(true, Ordering::Relaxed);
        }
        for outliner in batch.outliner.iter_mut().chain(&mut batch.others) {
            outliner.close();
        }
        // Only a surface that will be painted again needs to know them.
        let follows = matches!(target, Target::Canvas { .. });
        let home = batch.kept.take();
        let shared = home.as_ref().filter(|_| follows);
        let mut shared = shared
            .as_ref()
            .map(|kept| kept.rows.lock().unwrap_or_else(PoisonError::into_inner));
        let before = shared.as_mut().map(|kept| std::mem::take(&mut **kept));
        let mut after: Vec<KeptRow> = Vec::new();
        if before.is_some() {
            after.resize_with(rect.height(), || None);
        }
        let clips = match &before {
            Some(before) => Clips::following(&batch.chunks, before),
            None => Clips::new(&batch.chunks),
        };
        let mut cost: usize = batch.chunks.iter().map(|c| c.cost).sum();
        // Nothing follows on an empty surface, so the clip in effect is not needed any more.
        let deep = match target {
            Target::Paper { .. } | Target::Values { .. } => {
                cost += rect.area() / 4;
                None
            }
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
        let mut every = Vec::with_capacity(batch.chunks.len());
        every_chunk(&batch.chunks, &mut every);
        let new = every.iter().copied().filter(|c| !c.is_prepared());
        let points: Mutex<Vec<(u32, Points)>> = Mutex::default();
        let failure: Mutex<Option<NovaError>> = Mutex::new(None);
        let fail = |e: NovaError| {
            let mut failure = failure.lock().unwrap_or_else(PoisonError::into_inner);
            failure.get_or_insert(e);
        };
        let areas = || {
            // Which limit is reported does not depend on the order in which threads run.
            for chunk in &every {
                if let Some(Err(message)) = chunk.ready.get() {
                    fail(NovaError::LimitExceeded(message.clone()));
                    return Vec::new();
                }
            }
            let mut jobs: Vec<(IRect, Target<'_>, &mut [f32], &mut [KeptRow])> = Vec::new();
            let mut kept = &mut after[..];
            let mut target = target;
            let mut summary_rows = summary.as_mut().map_or(&mut [][..], |s| &mut s.alpha[..]);
            let areas = plan(&batch.chunks, rect, threads);
            for &(area, _) in &areas {
                let part = match &mut target {
                    Target::Canvas {
                        colors,
                        group_alpha,
                        mosaics,
                    } => Target::Canvas {
                        colors: take(colors, area.area() * 4),
                        group_alpha: take(group_alpha, area.area()),
                        mosaics: take(mosaics, area.height()),
                    },
                    Target::Paper { rgb, white } => {
                        let rgb = take(rgb, area.area() * 3);
                        let done = rgb.len().min(*white);
                        *white -= done;
                        Target::Paper { rgb, white: done }
                    }
                    Target::Values { values, kind } => Target::Values {
                        values: take(values, area.area()),
                        kind: *kind,
                    },
                };
                let rows = deep.map_or(0, |node| area.intersect(node.bounds).area());
                let kept = take(&mut kept, area.height());
                jobs.push((area, part, take(&mut summary_rows, rows), kept));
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
            || {
                let last = deep.map_or(NONE, |node| node.id);
                let scratch = home.as_ref().and_then(|home| {
                    let mut painters = home.painters.lock();
                    painters.as_mut().map_or(None, |painters| painters.pop())
                });
                let kept = before.as_deref().unwrap_or_default();
                let scratch = scratch.unwrap_or_default();
                Lent {
                    painter: Some(Painter::from_scratch(scratch, &clips, rect, last, kept)),
                    home: home.as_deref(),
                }
            },
            |lent, ((area, target, summary, kept), _)| {
                let Some(painter) = &mut lent.painter else {
                    return;
                };
                let result = painter.band(&batch.chunks, area, target, kept, budget, work);
                let result = result.and_then(|()| {
                    if !summary.is_empty()
                        && let Some(node) = deep
                    {
                        let at = painter.clip(node.id, NONE, area)?;
                        painter.live[at].fill(area.intersect(node.bounds), summary);
                        let mut found = Vec::new();
                        for y in area.y0..area.y1 {
                            painter.live[at].partial_points(y, node.bounds, &mut found);
                        }
                        let mut points = points.lock().unwrap_or_else(PoisonError::into_inner);
                        points.append(&mut found);
                    }
                    painter.report(work)
                });
                if let Err(e) = result {
                    // Who knows how it was left.
                    lent.home = None;
                    fail(e);
                }
            },
        );
        if let Some(e) = failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
            return Err(e);
        }
        if let (Some(node), Some(mask)) = (deep, summary) {
            let used = &clips.nodes[node.id as usize];
            if used.is_fine {
                let points = points.into_inner().unwrap_or_else(PoisonError::into_inner);
                used.node.set_points(points);
            }
            clips.forget_outside(&mut after, rect, &mask, node.id);
            used.node.set_covered(mask);
        }
        if let Some(shared) = &mut shared {
            **shared = after;
        }
        Ok(())
    }
}

/// Splits `rect` into areas to paint in parallel, from top to bottom, each one inside a band, with
/// an estimation of the time they take.
fn plan(chunks: &[Arc<Chunk>], rect: IRect, threads: usize) -> Vec<(IRect, usize)> {
    /// Cost of an edge in pixels painted.
    const EDGE: usize = 128;
    const DOT: usize = 16;
    let first = band_of(rect.y0);
    let mut plan: Vec<(IRect, usize)> = bands(rect).map(|b| (b, b.area())).collect();
    if threads <= 1 {
        return plan;
    }
    for chunk in chunks {
        let Some(Ok(ready)) = chunk.ready.get() else {
            continue;
        };
        for (i, (_, cost)) in plan.iter_mut().enumerate() {
            *cost += ready.dots.band(first + i as i32).len() * DOT;
        }
        for part in &ready.parts {
            let area = part.rect.intersect(rect);
            if area.is_empty() {
                continue;
            }
            for band in band_of(area.y0)..=band_of(area.y1 - 1) {
                let cost = match &part.area {
                    Area::Edges { index: Some(i), .. } => i.count(band) * EDGE,
                    Area::Edges { range, .. } => range.len() * EDGE,
                    Area::Stamp(stamp, _) => stamp.path().verbs.len() * EDGE / 4,
                    Area::Picture { picture, .. } => {
                        picture.cost / picture.rect.height().max(1) * BAND_ROWS as usize
                    }
                    _ => 0,
                };
                let ink = chunk.inks.get(part.ink as usize).map_or(0, |ink| {
                    ink.cost() / ink.rect().height().max(1) * BAND_ROWS as usize
                });
                plan[(band - first) as usize].1 += cost + ink + area.width() * 4;
            }
        }
    }
    let total: usize = plan.iter().map(|p| p.1).sum();
    let share = (total / (threads * 8)).max(1);
    let mut split = Vec::with_capacity(plan.len() * 2);
    for (area, cost) in plan {
        // Each split repeats the setup of all paths in this band. Keep
        // complete bands when there are enough independent jobs already.
        let parts = if rect.height() >= threads * BAND_ROWS as usize * 4 {
            (cost / share / 4 + 1).min(area.height())
        } else {
            (cost / share + 1).min(area.height())
        };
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

/// Minimum non-empty band work before waking persistent worker threads for `Target::Paper`.
const PARALLEL_PAPER_THRESHOLD: usize = 24_000;
/// Maximum workers started proactively for background `prepare_ahead` outlining.
const TRACE_WORKERS: usize = 4;
/// Maximum recycled band RGB buffers kept in the pool across pages.
const MAX_BAND_BUFS: usize = 256;
const MAX_BAND_BUF_BYTES: usize = 256 << 10;

#[derive(Clone, Copy)]
struct BandJob {
    area: IRect,
    byte_offset: usize,
    byte_len: usize,
}

struct Phase1Task {
    chunks: Vec<Arc<Chunk>>,
    next: AtomicUsize,
    budget: Budget,
}

const MAX_DROP_QUEUE: usize = 4;
const MAX_TRACE_QUEUE: usize = 8;

struct Phase2Task {
    chunks: Arc<Vec<Arc<Chunk>>>,
    clips: Arc<Clips>,
    jobs: Vec<BandJob>,
    next: AtomicUsize,
    failed: AtomicBool,
    rect: IRect,
    budget: Budget,
    work: Arc<WorkMeter>,
    failure: Arc<Mutex<Option<NovaError>>>,
}

struct PoolInner {
    trace_queue: VecDeque<(Arc<Chunk>, Budget, Arc<AtomicBool>)>,
    /// Heavy page tasks dropped asynchronously on idle workers after `paint_paper` returns.
    drop_queue: Vec<Arc<Phase2Task>>,
    p1_gen: u64,
    p1_task: Option<Arc<Phase1Task>>,
    p1_workers_left: usize,
    p1_active: usize,
    p1_main_waiting: bool,
    p2_gen: u64,
    p2_task: Option<Arc<Phase2Task>>,
    p2_workers_left: usize,
    p2_active: usize,
    p2_main_waiting: bool,
    p2_done: Vec<(usize, Vec<u8>)>,
    band_bufs: Vec<Vec<u8>>,
    panicked: bool,
    shutdown: bool,
}

struct PoolState {
    inner: Mutex<PoolInner>,
    work_ready: Condvar,
    phase_done: Condvar,
}

/// Persistent worker pool and reusable per-thread scratch buffers owned by a [`Renderer`] for the
/// duration of a [`RenderSession`](crate::RenderSession). Every worker thread joins on drop.
pub(crate) struct PaintPool {
    state: Arc<PoolState>,
    threads: Mutex<Vec<JoinHandle<()>>>,
    max_workers: usize,
    main_scratch: Mutex<Option<PainterScratch>>,
}

impl PaintPool {
    pub(crate) fn new() -> Self {
        Self {
            state: Arc::new(PoolState {
                inner: Mutex::new(PoolInner {
                    trace_queue: VecDeque::new(),
                    drop_queue: Vec::new(),
                    p1_gen: 0,
                    p1_task: None,
                    p1_workers_left: 0,
                    p1_active: 0,
                    p1_main_waiting: false,
                    p2_gen: 0,
                    p2_task: None,
                    p2_workers_left: 0,
                    p2_active: 0,
                    p2_main_waiting: false,
                    p2_done: Vec::new(),
                    band_bufs: Vec::new(),
                    panicked: false,
                    shutdown: false,
                }),
                work_ready: Condvar::new(),
                phase_done: Condvar::new(),
            }),
            threads: Mutex::new(Vec::new()),
            max_workers: default_threads().saturating_sub(1),
            main_scratch: Mutex::new(Some(PainterScratch::default())),
        }
    }

    fn ensure_workers(&self, wanted: usize) -> usize {
        let target = wanted.min(self.max_workers);
        if target == 0 {
            return 0;
        }
        let mut threads = self.threads.lock().unwrap_or_else(PoisonError::into_inner);
        while threads.len() < target {
            let state = Arc::clone(&self.state);
            let spawned = Builder::new()
                .name("nova-worker".into())
                .spawn(move || worker_loop(state));
            match spawned {
                Ok(handle) => threads.push(handle),
                Err(_) => break,
            }
        }
        threads.len()
    }

    fn submit_trace(&self, chunk: &Arc<Chunk>, budget: Budget, stop: &Arc<AtomicBool>) {
        if self.max_workers == 0 || self.ensure_workers(TRACE_WORKERS) == 0 {
            return;
        }
        let mut g = self
            .state
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !g.panicked && !g.shutdown && g.trace_queue.len() < MAX_TRACE_QUEUE {
            g.trace_queue
                .push_back((Arc::clone(chunk), budget, Arc::clone(stop)));
            drop(g);
            self.state.work_ready.notify_one();
        }
    }

    fn run_phase1(&self, chunks: Vec<Arc<Chunk>>, budget: Budget) -> NovaResult<()> {
        let workers_needed = chunks.len().saturating_sub(1).min(self.max_workers);
        let _spawned = self.ensure_workers(workers_needed);
        let task = Arc::new(Phase1Task {
            chunks,
            next: AtomicUsize::new(0),
            budget,
        });
        {
            let mut g = self
                .state
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if g.panicked {
                return Err(NovaError::Render("worker thread panicked".into()));
            }
            g.p1_gen = g.p1_gen.wrapping_add(1);
            g.p1_task = Some(Arc::clone(&task));
            g.p1_workers_left = workers_needed;
        }
        self.state.work_ready.notify_all();
        loop {
            let idx = task.next.fetch_add(1, Ordering::Relaxed);
            let Some(chunk) = task.chunks.get(idx) else {
                break;
            };
            chunk.prepare(&budget);
        }
        let mut g = self
            .state
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        g.p1_workers_left = 0;
        if g.p1_active > 0 && !g.panicked {
            g.p1_main_waiting = true;
            g = self
                .state
                .phase_done
                .wait_while(g, |s| s.p1_active > 0 && !s.panicked)
                .unwrap_or_else(PoisonError::into_inner);
            g.p1_main_waiting = false;
        }
        g.p1_task = None;
        if g.panicked {
            return Err(NovaError::Render("worker thread panicked".into()));
        }
        Ok(())
    }

    fn paint_paper(
        &self,
        chunks: Vec<Arc<Chunk>>,
        rect: IRect,
        rgb: &mut [u8],
        white: usize,
        budget: &Budget,
        work: &Arc<WorkMeter>,
    ) -> NovaResult<()> {
        // Drop already-cancelled trace jobs so workers switch immediately to active painting.
        {
            let mut g = self
                .state
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if !g.trace_queue.is_empty() {
                g.trace_queue
                    .retain(|(_, _, stop)| !stop.load(Ordering::Relaxed));
            }
        }
        let mut every = Vec::with_capacity(chunks.len());
        every_chunk(&chunks, &mut every);
        let new: Vec<Arc<Chunk>> = every
            .iter()
            .copied()
            .filter(|c| !c.is_prepared())
            .cloned()
            .collect();
        if new.len() == 1 {
            new[0].prepare(budget);
        } else if new.len() >= 2 {
            self.run_phase1(new, *budget)?;
        }
        for chunk in &every {
            if let Some(Err(message)) = chunk.ready.get() {
                return Err(NovaError::LimitExceeded(message.clone()));
            }
        }

        let max_threads = default_threads();
        let PaperPlan {
            empty_ranges,
            mut jobs,
            content_cost,
        } = plan_paper(&chunks, rect, max_threads);
        if jobs.is_empty() {
            if self
                .state
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .panicked
            {
                return Err(NovaError::Render("worker thread panicked".into()));
            }
            if white < rgb.len() {
                rgb[white..].fill(u8::MAX);
            }
            return Ok(());
        }

        // Fast single-threaded path: writes directly into `rgb` with zero wakeup and zero copy.
        if max_threads <= 1 || jobs.len() <= 1 || content_cost < PARALLEL_PAPER_THRESHOLD {
            for (start, end) in empty_ranges {
                if end > white {
                    rgb[start.max(white)..end].fill(u8::MAX);
                }
            }
            let clips = Clips::new(&chunks);
            let mut guard = self
                .main_scratch
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let scratch = guard.take().unwrap_or_default();
            let mut painter = Painter::from_scratch(scratch, &clips, rect, NONE, &[]);
            let mut result = Ok(());
            for (job, _) in jobs {
                let slice = &mut rgb[job.byte_offset..job.byte_offset + job.byte_len];
                let band_white = white.saturating_sub(job.byte_offset).min(job.byte_len);
                let target = Target::Paper {
                    rgb: slice,
                    white: band_white,
                };
                result = painter
                    .band(&chunks, job.area, target, &mut [], budget, work)
                    .and_then(|()| painter.report(work));
                if result.is_err() {
                    break;
                }
            }
            let mut returned = painter.into_scratch();
            if result.is_err() {
                returned.sanitize_after_error();
            }
            *guard = Some(returned);
            if self
                .state
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .panicked
            {
                return Err(NovaError::Render("worker thread panicked".into()));
            }
            return result;
        }

        // Sort descending by cost so lock-free `next.fetch_add(1)` claims heaviest bands first.
        jobs.sort_unstable_by_key(|&(_, cost)| Reverse(cost));
        let band_jobs: Vec<BandJob> = jobs.into_iter().map(|(job, _)| job).collect();
        let workers_needed = (max_threads - 1).min(band_jobs.len() - 1);
        let spawned = self.ensure_workers(workers_needed);

        let clips = Arc::new(Clips::new(&chunks));
        let failure = Arc::new(Mutex::new(None));
        let task = Arc::new(Phase2Task {
            chunks: Arc::new(chunks),
            clips,
            jobs: band_jobs,
            next: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            rect,
            budget: *budget,
            work: Arc::clone(work),
            failure: Arc::clone(&failure),
        });
        {
            let mut g = self
                .state
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if g.panicked {
                return Err(NovaError::Render("worker thread panicked".into()));
            }
            g.p2_gen = g.p2_gen.wrapping_add(1);
            g.p2_task = Some(Arc::clone(&task));
            g.p2_workers_left = workers_needed;
            g.p2_done.clear();
        }
        self.state.work_ready.notify_all();

        // Overlap empty-band whitening on the main thread with workers rasterizing heavy bands.
        for (start, end) in empty_ranges {
            if end > white {
                rgb[start.max(white)..end].fill(u8::MAX);
            }
        }

        // Main thread paints remaining jobs directly into `rgb` (lock-free, zero band-buffer copy).
        {
            let mut guard = self
                .main_scratch
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let scratch = guard.take().unwrap_or_default();
            let mut painter = Painter::from_scratch(scratch, &task.clips, rect, NONE, &[]);
            let mut had_err = false;
            loop {
                if task.failed.load(Ordering::Relaxed) {
                    break;
                }
                let idx = task.next.fetch_add(1, Ordering::Relaxed);
                let Some(&job) = task.jobs.get(idx) else {
                    break;
                };
                let slice = &mut rgb[job.byte_offset..job.byte_offset + job.byte_len];
                let band_white = white.saturating_sub(job.byte_offset).min(job.byte_len);
                let target = Target::Paper {
                    rgb: slice,
                    white: band_white,
                };
                let res = painter
                    .band(&task.chunks, job.area, target, &mut [], budget, work)
                    .and_then(|()| painter.report(work));
                if let Err(e) = res {
                    let mut f = failure.lock().unwrap_or_else(PoisonError::into_inner);
                    f.get_or_insert(e);
                    task.failed.store(true, Ordering::Relaxed);
                    had_err = true;
                    break;
                }
            }
            let mut returned = painter.into_scratch();
            if had_err {
                returned.sanitize_after_error();
            }
            *guard = Some(returned);
        }

        let mut recycled = Vec::new();
        let panicked = loop {
            let (batch_done, active, panicked) = {
                let mut g = self
                    .state
                    .inner
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                g.p2_workers_left = 0;
                if g.p2_done.is_empty() && g.p2_active > 0 && !g.panicked {
                    g.p2_main_waiting = true;
                    g = self
                        .state
                        .phase_done
                        .wait_while(g, |s| {
                            s.p2_done.is_empty() && s.p2_active > 0 && !s.panicked
                        })
                        .unwrap_or_else(PoisonError::into_inner);
                    g.p2_main_waiting = false;
                }
                let done = std::mem::take(&mut g.p2_done);
                let active = g.p2_active;
                let panicked = g.panicked;
                if active == 0 || panicked {
                    g.p2_task = None;
                }
                (done, active, panicked)
            };
            let has_err = failure
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_some();
            for (byte_offset, buf) in batch_done {
                if !panicked && !has_err {
                    rgb[byte_offset..byte_offset + buf.len()].copy_from_slice(&buf);
                }
                recycled.push(buf);
            }
            if active == 0 || panicked {
                break panicked;
            }
        };
        // Recycle worker band buffers and offload heavy chunk/clip deallocation off the hot path.
        let offload_drop = spawned > 0 && !panicked && task.chunks.len() >= 4;
        if !recycled.is_empty() || offload_drop {
            let mut g = self
                .state
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for buf in recycled {
                if g.band_bufs.len() < MAX_BAND_BUFS && buf.capacity() <= MAX_BAND_BUF_BYTES {
                    g.band_bufs.push(buf);
                }
            }
            if offload_drop && !g.shutdown && g.drop_queue.len() < MAX_DROP_QUEUE {
                g.drop_queue.push(task);
                drop(g);
                self.state.work_ready.notify_one();
            }
        }
        if panicked {
            return Err(NovaError::Render("worker thread panicked".into()));
        }
        let err = failure
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        err.map_or(Ok(()), Err)
    }
}

impl Drop for PaintPool {
    fn drop(&mut self) {
        {
            let mut g = self
                .state
                .inner
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            g.shutdown = true;
            g.trace_queue.clear();
            g.drop_queue.clear();
            g.p1_workers_left = 0;
            g.p1_task = None;
            g.p2_workers_left = 0;
            g.p2_task = None;
        }
        self.state.work_ready.notify_all();
        let threads = self
            .threads
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        for handle in threads.drain(..) {
            let _ = handle.join();
        }
    }
}

enum WorkerJob {
    Phase1(Arc<Phase1Task>),
    Phase2(Arc<Phase2Task>, Vec<Vec<u8>>),
    Trace(Arc<Chunk>, Budget, Arc<AtomicBool>),
    DropTask(Arc<Phase2Task>),
}

/// Decrements active counter and marks `panicked` if a worker unwinds mid-job.
struct WorkerGuard<'a> {
    state: &'a PoolState,
    is_phase2: bool,
    armed: bool,
}

impl<'a> WorkerGuard<'a> {
    fn p1(state: &'a PoolState) -> Self {
        Self {
            state,
            is_phase2: false,
            armed: true,
        }
    }

    fn p2(state: &'a PoolState) -> Self {
        Self {
            state,
            is_phase2: true,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut g = self
            .state
            .inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if self.is_phase2 {
            g.p2_active = g.p2_active.saturating_sub(1);
        } else {
            g.p1_active = g.p1_active.saturating_sub(1);
        }
        if std::thread::panicking() {
            g.panicked = true;
            self.state.phase_done.notify_all();
        } else if (self.is_phase2 && g.p2_active == 0 && g.p2_main_waiting)
            || (!self.is_phase2 && g.p1_active == 0 && g.p1_main_waiting)
        {
            self.state.phase_done.notify_all();
        }
    }
}

fn worker_loop(state: Arc<PoolState>) {
    let mut scratch = Some(PainterScratch::default());
    let mut local_done: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut last_p1_gen = 0u64;
    let mut last_p2_gen = 0u64;
    loop {
        let work = {
            let mut g = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                if g.shutdown {
                    return;
                }
                if g.p2_gen != last_p2_gen
                    && g.p2_workers_left > 0
                    && let Some(task) = g.p2_task.as_ref()
                {
                    let task = Arc::clone(task);
                    let total_participants = g.p2_active + g.p2_workers_left + 1;
                    let take_n =
                        (task.jobs.len() / total_participants.max(1) + 2).min(g.band_bufs.len());
                    let split_at = g.band_bufs.len() - take_n;
                    let bufs = g.band_bufs.split_off(split_at);
                    last_p2_gen = g.p2_gen;
                    g.p2_workers_left -= 1;
                    g.p2_active += 1;
                    break WorkerJob::Phase2(task, bufs);
                }
                if g.p1_gen != last_p1_gen
                    && g.p1_workers_left > 0
                    && let Some(task) = g.p1_task.as_ref()
                {
                    let task = Arc::clone(task);
                    last_p1_gen = g.p1_gen;
                    g.p1_workers_left -= 1;
                    g.p1_active += 1;
                    break WorkerJob::Phase1(task);
                }
                if g.p2_task.is_none()
                    && g.p1_task.is_none()
                    && let Some(task) = g.drop_queue.pop()
                {
                    break WorkerJob::DropTask(task);
                }
                if g.p2_task.is_none()
                    && g.p1_task.is_none()
                    && let Some((chunk, budget, stop)) = g.trace_queue.pop_front()
                {
                    if !stop.load(Ordering::Relaxed) {
                        break WorkerJob::Trace(chunk, budget, stop);
                    }
                    continue;
                }
                g = state
                    .work_ready
                    .wait(g)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };
        match work {
            WorkerJob::Phase1(task) => {
                let _guard = WorkerGuard::p1(&state);
                loop {
                    let idx = task.next.fetch_add(1, Ordering::Relaxed);
                    let Some(chunk) = task.chunks.get(idx) else {
                        break;
                    };
                    chunk.prepare(&task.budget);
                }
            }
            WorkerJob::Phase2(task, mut local_bufs) => {
                let mut guard = WorkerGuard::p2(&state);
                local_done.clear();
                let mut painter = Painter::from_scratch(
                    scratch.take().unwrap_or_default(),
                    &task.clips,
                    task.rect,
                    NONE,
                    &[],
                );
                let mut had_err = false;
                loop {
                    if task.failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = task.next.fetch_add(1, Ordering::Relaxed);
                    let Some(&job) = task.jobs.get(idx) else {
                        break;
                    };
                    let mut buf = local_bufs.pop().unwrap_or_default();
                    buf.resize(job.byte_len, 0);
                    let target = Target::Paper {
                        rgb: &mut buf,
                        white: 0,
                    };
                    let res = painter
                        .band(
                            &task.chunks,
                            job.area,
                            target,
                            &mut [],
                            &task.budget,
                            &task.work,
                        )
                        .and_then(|()| painter.report(&task.work));
                    if let Err(e) = res {
                        let mut f = task.failure.lock().unwrap_or_else(PoisonError::into_inner);
                        f.get_or_insert(e);
                        task.failed.store(true, Ordering::Relaxed);
                        had_err = true;
                        local_bufs.push(buf);
                        break;
                    }
                    local_done.push((job.byte_offset, buf));
                }
                let mut returned = painter.into_scratch();
                if had_err {
                    returned.sanitize_after_error();
                }
                scratch = Some(returned);
                let mut g = state.inner.lock().unwrap_or_else(PoisonError::into_inner);
                let has_done = !local_done.is_empty();
                g.p2_done.append(&mut local_done);
                for buf in local_bufs.drain(..) {
                    if g.band_bufs.len() < MAX_BAND_BUFS && buf.capacity() <= MAX_BAND_BUF_BYTES {
                        g.band_bufs.push(buf);
                    }
                }
                g.p2_active -= 1;
                let notify = g.p2_main_waiting && (has_done || g.p2_active == 0);
                drop(g);
                guard.disarm();
                if notify {
                    state.phase_done.notify_all();
                }
            }
            WorkerJob::Trace(chunk, budget, stop) => {
                struct TraceGuard<'a>(&'a PoolState);
                impl Drop for TraceGuard<'_> {
                    fn drop(&mut self) {
                        if std::thread::panicking() {
                            let mut g = self.0.inner.lock().unwrap_or_else(PoisonError::into_inner);
                            g.panicked = true;
                            self.0.phase_done.notify_all();
                        }
                    }
                }
                let _guard = TraceGuard(&state);
                if !stop.load(Ordering::Relaxed) {
                    chunk.trace(&budget, || stop.load(Ordering::Relaxed));
                }
            }
            WorkerJob::DropTask(task) => {
                drop(task);
            }
        }
    }
}

struct PaperPlan {
    empty_ranges: Vec<(usize, usize)>,
    jobs: Vec<(BandJob, usize)>,
    content_cost: usize,
}

/// Plans `Target::Paper` rendering, separating completely empty bands (which only need white
/// pixels) from non-empty bands, and splitting heavy bands when running in parallel.
fn plan_paper(chunks: &[Arc<Chunk>], rect: IRect, threads: usize) -> PaperPlan {
    const EDGE: usize = 128;
    const DOT: usize = 16;
    let first = band_of(rect.y0);
    let mut plan: Vec<(IRect, usize, bool)> = bands(rect).map(|b| (b, 0, false)).collect();
    for chunk in chunks {
        let Some(Ok(ready)) = chunk.ready.get() else {
            continue;
        };
        for (i, (_, cost, has_content)) in plan.iter_mut().enumerate() {
            let dots = ready.dots.band(first + i as i32).len();
            if dots > 0 {
                *has_content = true;
                *cost += dots * DOT;
            }
        }
        for part in &ready.parts {
            let area = part.rect.intersect(rect);
            if area.is_empty() {
                continue;
            }
            for band in band_of(area.y0)..=band_of(area.y1 - 1) {
                let cost = match &part.area {
                    Area::Edges { index: Some(i), .. } => i.count(band) * EDGE,
                    Area::Edges { range, .. } => range.len() * EDGE,
                    Area::Stamp(stamp, _) => stamp.path().verbs.len() * EDGE / 4,
                    Area::Picture { picture, .. } => {
                        picture.cost / picture.rect.height().max(1) * BAND_ROWS as usize
                    }
                    _ => 0,
                };
                let ink = chunk.inks.get(part.ink as usize).map_or(0, |ink| {
                    ink.cost() / ink.rect().height().max(1) * BAND_ROWS as usize
                });
                let slot = &mut plan[(band - first) as usize];
                slot.1 += cost + ink + area.width() * 4;
                slot.2 = true;
            }
        }
    }

    let width = rect.width();
    let row_bytes = width * 3;
    let mut empty_ranges: Vec<(usize, usize)> = Vec::new();
    let mut non_empty: Vec<(IRect, usize)> = Vec::with_capacity(plan.len());
    let mut content_cost = 0usize;
    for (area, work, has_content) in plan {
        if !has_content {
            let start = (area.y0 - rect.y0) as usize * row_bytes;
            let end = start + area.height() * row_bytes;
            if let Some(last) = empty_ranges.last_mut()
                && last.1 == start
            {
                last.1 = end;
            } else {
                empty_ranges.push((start, end));
            }
        } else {
            let cost = area.area() + work;
            content_cost += cost;
            non_empty.push((area, cost));
        }
    }

    if threads <= 1 || content_cost < PARALLEL_PAPER_THRESHOLD {
        let jobs = non_empty
            .into_iter()
            .map(|(area, cost)| {
                let byte_offset = (area.y0 - rect.y0) as usize * row_bytes;
                let byte_len = area.height() * row_bytes;
                (
                    BandJob {
                        area,
                        byte_offset,
                        byte_len,
                    },
                    cost,
                )
            })
            .collect();
        return PaperPlan {
            empty_ranges,
            jobs,
            content_cost,
        };
    }

    let share = (content_cost / (threads * 8)).max(1);
    let mut split = Vec::with_capacity(non_empty.len() * 2);
    for (area, cost) in non_empty {
        let parts = if rect.height() >= threads * BAND_ROWS as usize * 4 {
            (cost / share / 4 + 1).min(area.height())
        } else {
            (cost / share + 1).min(area.height())
        };
        let row = |i: usize| area.y0 + (i * area.height() / parts) as i32;
        split.extend((0..parts).map(|i| {
            let rows = IRect {
                y0: row(i),
                y1: row(i + 1),
                ..area
            };
            let byte_offset = (rows.y0 - rect.y0) as usize * row_bytes;
            let byte_len = rows.height() * row_bytes;
            (
                BandJob {
                    area: rows,
                    byte_offset,
                    byte_len,
                },
                cost / parts,
            )
        }));
    }
    PaperPlan {
        empty_ranges,
        jobs: split,
        content_cost,
    }
}

/// Clips used by the chunks that are painted.
struct Clips {
    nodes: Vec<Used>,
    /// Identifier of each clip, by its address.
    known: HashMap<usize, u32>,
    /// Identifier of each clip of each chunk.
    by_chunk: Vec<Vec<u32>>,
    /// Those of the clips with the area of an item, or `NONE` if they do not matter.
    twins: Vec<Vec<u32>>,
    /// Position of the first item of each chunk.
    first_item: Vec<u32>,
    /// Number of the first row of each chunk.
    first_row: Vec<u32>,
    /// Clips of the groups that wait in each chunk, by the position of their ink.
    groups: Vec<Vec<Option<Clips>>>,
    /// Whether the points of all the hard ones are needed, for [`Fine`].
    is_fine: bool,
}

struct Used {
    node: Arc<ClipNode>,
    parent: u32,
    /// Clips of the batch made from this one.
    children: u32,
    /// Position of the last item that uses it directly or, if it is held, of the last one inside.
    last: u32,
    /// The same without what is inside, even if it is held.
    last_direct: u32,
    /// Clips that are entered right after this one.
    entered_inside: u32,
    depth: u32,
    /// Items that use it directly: none, one, or more.
    uses: u32,
    /// Whether the points of its pixels are needed.
    is_fine: bool,
    /// Whether what is inside is kept apart from what is outside. If there is only an item inside,
    /// multiplying its coverage is the same.
    is_apart: bool,
    /// The nearest clip it is made from that is entered before this one, because there is something
    /// else in it.
    outer: u32,
    /// How many of those there are, with this one if it is one of them.
    level: u32,
    /// Whether its rows are there as long as there is something to paint inside.
    is_held: bool,
}

impl Used {
    /// Whether it is entered on its own: something is painted right in it, or several clips are made
    /// from it.
    fn is_entered(&self) -> bool {
        self.is_apart && (self.uses > 0 || self.children > 1)
    }
}

fn address(node: &Arc<ClipNode>) -> usize {
    Arc::as_ptr(node) as usize
}

#[derive(Clone, Copy)]
struct Deep {
    id: u32,
    bounds: IRect,
}

impl Clips {
    fn new(chunks: &[Arc<Chunk>]) -> Self {
        let mut clips = Self::with_room(chunks.len());
        clips.add_chunks(chunks);
        clips.resolve_twins(chunks);
        clips.look_for_company(&[]);
        clips
    }

    /// The same if other batches may come before and after this one on the same surface.
    fn following(chunks: &[Arc<Chunk>], kept: &[KeptRow]) -> Self {
        let mut clips = Self::with_room(chunks.len());
        // Different clips of the rows, which are nearly always those of the row above.
        let mut lists: Vec<&[Arc<ClipNode>]> = Vec::new();
        for kept in kept.iter().flatten() {
            let is_same = |last: &&[Arc<ClipNode>]| {
                let mut both = last.iter().zip(&kept.nodes);
                last.len() == kept.nodes.len() && both.all(|(a, b)| Arc::ptr_eq(a, b))
            };
            if !lists.last().is_some_and(is_same) {
                lists.push(&kept.nodes);
            }
        }
        // The ones around others go first. Not all of them lead there, as those with a known coverage
        // do not refer to what they are made from.
        let mut nodes: Vec<&Arc<ClipNode>> = lists.iter().copied().flatten().collect();
        nodes.sort_by_key(|node| node.depth());
        for node in nodes {
            let id = clips.add(node);
            // Something was painted through it.
            clips.nodes[id as usize].uses = 2;
        }
        let pairs = lists.iter().flat_map(|list| list.windows(2));
        let id = |node: &Arc<ClipNode>| clips.known[&address(node)];
        let around: Vec<_> = pairs.map(|pair| (id(&pair[1]), id(&pair[0]))).collect();
        clips.add_chunks(chunks);
        // The area of the last item may be the clip of the next batch.
        if let Some(chunk) = chunks.last()
            && let Some((position, node)) = chunk.twins.last()
            && position + 1 == chunk.count
        {
            let id = clips.add(node);
            clips.nodes[id as usize].uses = 2;
        }
        clips.resolve_twins(chunks);
        // There may be more to paint in the last ones.
        let mut at = clips.last_used().unwrap_or(NONE);
        for _ in 0..DEEP_CLIP {
            let Some(used) = clips.nodes.get_mut(at as usize) else {
                break;
            };
            (used.uses, used.last) = (2, NONE);
            at = used.parent;
        }
        clips.look_for_company(&around);
        clips
    }

    /// Stops keeping the clips that `id` is made from in the rows of `rect` where it leaves nothing,
    /// as its `mask` tells. Nothing else may ever be painted there, and each one of them would hold
    /// the whole chain that leads to it.
    fn forget_outside(&self, kept: &mut [KeptRow], rect: IRect, mask: &CoverageMask, id: u32) {
        let is_around = |node: &Arc<ClipNode>| {
            let around = self.known.get(&address(node));
            around.is_some_and(|around| *around != id && self.is_made_from(id, *around))
        };
        // Nearly always the clip is the one of the row above.
        let mut last: Option<(usize, bool)> = None;
        for (y, row) in (rect.y0..).zip(kept) {
            let Some(node) = row.as_ref().and_then(|row| row.nodes.last()) else {
                continue;
            };
            let bounds = mask.rect;
            let is_empty = y < bounds.y0
                || y >= bounds.y1
                || mask.row(y, bounds.x0, bounds.x1).iter().all(|a| *a <= 0.0);
            if !is_empty {
                continue;
            }
            let at = address(node);
            let is_old = match last {
                Some((known, is_old)) if known == at => is_old,
                _ => is_around(node),
            };
            last = Some((at, is_old));
            if is_old {
                *row = None;
            }
        }
    }

    /// Whether the chain of a clip goes through another one.
    fn is_made_from(&self, id: u32, other: u32) -> bool {
        // Those a clip is made from are always before it.
        let mut at = id;
        while at != NONE && at > other {
            at = self.nodes[at as usize].parent;
        }
        at == other
    }

    fn with_room(chunks: usize) -> Self {
        Self {
            nodes: Vec::new(),
            known: HashMap::new(),
            by_chunk: Vec::with_capacity(chunks),
            twins: Vec::with_capacity(chunks),
            first_item: Vec::with_capacity(chunks),
            first_row: Vec::with_capacity(chunks),
            groups: Vec::with_capacity(chunks),
            is_fine: false,
        }
    }

    /// Identifier of a clip, which is added after the ones it is made from if it is not there.
    fn add(&mut self, node: &Arc<ClipNode>) -> u32 {
        // Ancestors that are not in the list yet.
        let mut path = Vec::new();
        let mut at = Some(Arc::clone(node));
        let mut parent = NONE;
        while let Some(node) = at {
            if let Some(&id) = self.known.get(&address(&node)) {
                parent = id;
                break;
            }
            at = node.parent();
            path.push(node);
        }
        while let Some(node) = path.pop() {
            let id = self.nodes.len() as u32;
            let mut depth = 1;
            if let Some(p) = self.nodes.get_mut(parent as usize) {
                p.children += 1;
                depth = p.depth + 1;
            }
            let addr = address(&node);
            self.nodes.push(Used {
                node,
                parent,
                children: 0,
                last: 0,
                last_direct: 0,
                entered_inside: 0,
                depth,
                uses: 0,
                is_fine: false,
                is_apart: false,
                outer: NONE,
                level: 0,
                is_held: false,
            });
            self.known.insert(addr, id);
            parent = id;
        }
        parent
    }

    fn add_chunks(&mut self, chunks: &[Arc<Chunk>]) {
        let mut position = 0u32;
        let mut row = 0u32;
        self.is_fine = chunks.iter().any(|chunk| chunk.is_curved);
        for chunk in chunks {
            let mut ids = Vec::with_capacity(chunk.clips.len());
            for clip in &chunk.clips {
                let id = self.add(&clip.node);
                let used = &mut self.nodes[id as usize];
                used.last = used.last.max(position + clip.last);
                used.uses = (used.uses + 1 + u32::from(clip.is_shared)).min(2);
                ids.push(id);
            }
            self.by_chunk.push(ids);
            let group = |ink: &Arc<Ink>| match &**ink {
                Ink::Group(group) => Some(Clips::new(&group.chunks)),
                _ => None,
            };
            self.groups.push(chunk.inks.iter().map(group).collect());
            self.first_item.push(position);
            position += chunk.count;
            row -= u32::from(chunk.rowed.continues && row > 0);
            self.first_row.push(row);
            row += chunk.rowed.ranges.len() as u32;
        }
    }

    /// Finds the items that are painted through the clip with their same area, which are those that
    /// have something else inside of it.
    fn resolve_twins(&mut self, chunks: &[Arc<Chunk>]) {
        for (chunk, first) in chunks.iter().zip(&self.first_item) {
            let mut ids = Vec::with_capacity(chunk.twins.len());
            for (position, node) in &chunk.twins {
                let id = self.known.get(&address(node)).copied();
                let id = id.filter(|id| {
                    let used = &self.nodes[*id as usize];
                    used.node.is_hard() && (used.uses > 0 || used.children > 0)
                });
                if let Some(id) = id {
                    let used = &mut self.nodes[id as usize];
                    used.last = used.last.max(first + position);
                    used.uses = (used.uses + 1).min(2);
                }
                ids.push(id.unwrap_or(NONE));
            }
            self.twins.push(ids);
        }
    }

    /// Finds out which clips have several items inside. `around` tells which clips some of them are
    /// inside of, besides what their parents say.
    fn look_for_company(&mut self, around: &[(u32, u32)]) {
        for &(id, outer) in around {
            debug_assert!(outer < id);
            let known = &mut self.nodes[id as usize].outer;
            *known = if *known == NONE {
                outer
            } else {
                outer.max(*known)
            };
        }
        // Whether nothing else is painted through what each one is made from.
        let mut is_alone: Vec<bool> = Vec::with_capacity(self.nodes.len());
        for i in 0..self.nodes.len() {
            let parent = self.nodes[i].parent;
            let above = self.nodes.get(parent as usize);
            is_alone.push(above.is_none_or(|above| {
                is_alone[parent as usize] && above.children == 1 && above.uses == 0
            }));
            let nearest = match above {
                Some(above) if above.is_entered() => parent,
                Some(above) => above.outer,
                None => NONE,
            };
            let used = &self.nodes[i];
            let outer = match (used.outer, nearest) {
                (NONE, outer) | (outer, NONE) => outer,
                (a, b) => a.max(b),
            };
            let level = self.nodes.get(outer as usize).map_or(0, |o| o.level);
            let used = &mut self.nodes[i];
            let is_hard = used.node.is_hard();
            used.is_apart = is_hard && !(is_alone[i] && used.children == 0 && used.uses == 1);
            used.is_fine = is_hard && (used.is_apart || used.depth > 1 || self.is_fine);
            used.outer = outer;
            used.level = level + u32::from(used.is_entered());
            used.is_held = used.is_entered() && used.level <= MAX_HELD;
            used.last_direct = used.last;
            let is_entered = used.is_entered();
            if let Some(outer) = self.nodes.get_mut(outer as usize) {
                outer.entered_inside += u32::from(is_entered);
            }
        }
        // Position of the last item inside of each one, which are after it.
        let mut last: Vec<u32> = self.nodes.iter().map(|used| used.last).collect();
        for (i, used) in self.nodes.iter_mut().enumerate().rev() {
            if used.is_held {
                used.last = last[i];
            }
            let inner = last[i];
            if let Some(outer) = last.get_mut(used.outer as usize) {
                *outer = inner.max(*outer);
            }
        }
    }

    /// Whether a clip is `ancestor` or is entered after it.
    fn descends(&self, id: u32, ancestor: u32) -> bool {
        // Clips come after the ones they are made from.
        let mut at = id;
        while at != NONE && at > ancestor {
            at = self.nodes[at as usize].outer;
        }
        at == ancestor
    }

    fn last_used(&self) -> Option<u32> {
        self.by_chunk.last()?.last().copied()
    }

    /// The last clip used, if it is the end of a long chain.
    fn deepest_in_use(&self) -> Option<Deep> {
        let id = self.last_used()?;
        let used = &self.nodes[id as usize];
        (used.depth > DEEP_CLIP).then(|| Deep {
            id,
            bounds: used.node.bounds(),
        })
    }
}

/// Opaque colour below some pixels of a row.
#[derive(Clone, Copy)]
struct Span {
    x0: i32,
    x1: i32,
    rgb: [f32; 3],
}

/// Set of the blocks of pixels of a row where something happens.
#[derive(Clone, Default)]
struct Blocks(Vec<u64>);

impl Blocks {
    /// Pixels of a block.
    const SIZE: usize = 16;

    /// Empties it, for a row of `width` pixels.
    fn clear(&mut self, width: usize) {
        self.0.clear();
        self.0.resize(width.div_ceil(Self::SIZE).div_ceil(64), 0);
    }

    fn fill(&mut self, width: usize) {
        self.clear(width);
        self.0.fill(u64::MAX);
    }

    /// Bits of a word that belong to the blocks `from..to`.
    #[inline(always)]
    fn mask(word: usize, from: usize, to: usize) -> u64 {
        let (from, to) = (
            from.max(word * 64) - word * 64,
            to.min(word * 64 + 64) - word * 64,
        );
        (u64::MAX << from) & (u64::MAX >> (64 - to))
    }

    /// Adds the blocks of the pixels `x0..x1`.
    #[inline]
    fn add(&mut self, x0: usize, x1: usize) {
        if x0 >= x1 {
            return;
        }
        let (from, to) = (x0 / Self::SIZE, (x1 - 1) / Self::SIZE + 1);
        for word in from / 64..=(to - 1) / 64 {
            self.0[word] |= Self::mask(word, from, to);
        }
    }

    /// Calls `f(from, to)` for each contiguous range of set blocks intersecting `x0..x1`.
    #[inline]
    fn for_each_set(&self, x0: usize, x1: usize, mut f: impl FnMut(usize, usize)) {
        if x0 >= x1 {
            return;
        }
        let (b0, b1) = (x0 / Self::SIZE, (x1 - 1) / Self::SIZE + 1);
        for word_idx in b0 / 64..=(b1 - 1) / 64 {
            let mut bits = self.0[word_idx] & Self::mask(word_idx, b0, b1);
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let shifted = bits >> tz;
                let ones = shifted.trailing_ones() as usize;
                let start_block = word_idx * 64 + tz;
                let end_block = start_block + ones;
                f(
                    (start_block * Self::SIZE).max(x0),
                    (end_block * Self::SIZE).min(x1),
                );
                let run_mask = if ones >= 64 {
                    u64::MAX
                } else {
                    ((1u64 << ones) - 1) << tz
                };
                bits &= !run_mask;
            }
        }
    }

    /// Takes out the blocks with all their pixels in `x0..x1`, in a row of `width`.
    fn remove_inside(&mut self, x0: usize, x1: usize, width: usize) {
        let from = x0.div_ceil(Self::SIZE);
        let to = if x1 >= width {
            width.div_ceil(Self::SIZE)
        } else {
            x1 / Self::SIZE
        };
        if from < to {
            for word in from / 64..=(to - 1) / 64 {
                self.0[word] &= !Self::mask(word, from, to);
            }
        }
    }

    /// Splits `x0..x1` into parts inside and outside of its blocks.
    fn for_each(&self, x0: usize, x1: usize, mut f: impl FnMut(usize, usize, bool)) {
        let mut x = x0;
        while x < x1 {
            let block = x / Self::SIZE;
            let word = self.0[block / 64] >> (block % 64);
            let is_in = word & 1 == 1;
            // Blocks like this one in the rest of the word.
            let same = if is_in {
                word.trailing_ones()
            } else {
                word.trailing_zeros()
            };
            let same = (same as usize).min(64 - block % 64);
            let mut end = block + same;
            while end.is_multiple_of(64)
                && end * Self::SIZE < x1
                && let next = self.0[end / 64]
                && next & 1 == u64::from(is_in)
            {
                end += if is_in {
                    next.trailing_ones()
                } else {
                    next.trailing_zeros()
                } as usize;
            }
            let to = (end * Self::SIZE).min(x1);
            f(x, to, is_in);
            x = to;
        }
    }
}

/// Where the pixels of an ink come from.
#[derive(Clone, Copy)]
enum Colors<'a> {
    Pixels {
        /// RGBA with straight alpha.
        pixels: &'a [f32],
        area: IRect,
        /// Blocks of each row whose pixels may not be transparent, or all of them.
        written: Option<&'a [Blocks]>,
        /// Whether all of them are opaque.
        is_opaque: bool,
    },
    Gradient(&'a Gradient),
}

/// Whether the result of a mode is not proportional to the colour below, so that blending the
/// average of two colours is not the average of blending each of them (§11.3.5).
fn is_curved(mode: BlendMode) -> bool {
    !matches!(
        mode,
        BlendMode::Normal
            | BlendMode::Multiply
            | BlendMode::Screen
            | BlendMode::Exclusion
            | BlendMode::HardLight
    )
}

/// Part of a pixel with a single colour.
#[derive(Clone, Copy, Default)]
struct Shard {
    points: Points,
    /// Its area, which is more exact than its points.
    area: f32,
    /// Clips in use that it is inside of, among those that cut the pixel.
    depth: u32,
    sum: Sum,
}

/// Shards that a pixel keeps, and those that it may have while something is painted on it.
const SHARDS: usize = 6;
const MAX_SHARDS: usize = 2 * SHARDS;

/// Shards of a pixel. They do not overlap.
#[derive(Clone, Copy)]
struct Shards {
    all: [Shard; MAX_SHARDS],
    count: usize,
    /// Clips in use that cut the pixel. What is painted falls on the shards inside of all of them.
    depth: u32,
    /// Whether the colour of the pixel comes from them. Until something needs to know them apart, it
    /// is the one it would have without them.
    is_used: bool,
}

impl Shards {
    fn new(sum: Sum) -> Self {
        let mut all = [Shard::default(); MAX_SHARDS];
        all[0] = Shard {
            points: Points::MAX,
            area: 1.0,
            depth: 0,
            sum,
        };
        Self {
            all,
            count: 1,
            depth: 0,
            is_used: false,
        }
    }

    /// Those that can be painted.
    fn inside(&mut self) -> impl Iterator<Item = &mut Shard> {
        let depth = self.depth;
        let all = self.all[..self.count].iter_mut();
        all.filter(move |shard| shard.depth == depth)
    }

    /// Cuts the ones inside so that some of them, whose bits are returned, are those that take
    /// `points`. They add up to `share` of the area. `Err` tells whether `points` has all of the
    /// others instead of none.
    fn cut(&mut self, points: Points, share: f32) -> Result<u32, bool> {
        let (mut a_in, mut a_out, mut a_split) = (0.0, 0.0, 0.0);
        let (mut taken_split, mut left_split) = (0.0, 0.0);
        for shard in self.inside() {
            let part = part_of(shard.points, points);
            if part >= 1.0 {
                a_in += shard.area;
            } else if part <= 0.0 {
                a_out += shard.area;
            } else {
                a_split += shard.area;
                taken_split += shard.area * part;
                left_split += shard.area * (1.0 - part);
            }
        }
        let total = a_in + a_out + a_split;
        let taken = a_in + taken_split;
        // What is left when a shard is cut in two is never less than this.
        let least = total / 1024.0;
        if taken <= least || total - taken <= least {
            return Err(taken > least);
        }
        // Only split shards are rescaled to match `share`; unsplit shards keep their exact areas.
        let (more, less) = if a_split > 0.0 && share > 0.0 && share < 1.0 {
            let want = share * total - a_in;
            if want > least && want < a_split - least {
                (want / taken_split, (a_split - want) / left_split)
            } else {
                (1.0, 1.0)
            }
        } else {
            (1.0, 1.0)
        };
        let mut found = 0;
        for i in 0..self.count {
            let shard = self.all[i];
            if shard.depth != self.depth {
                continue;
            }
            let part = part_of(shard.points, points);
            if part >= 1.0 {
                found |= 1 << i;
            } else if part > 0.0 {
                self.all[i] = Shard {
                    points: shard.points & !points,
                    area: shard.area * (1.0 - part) * less,
                    ..shard
                };
                self.all[self.count] = Shard {
                    points: shard.points & points,
                    area: shard.area * part * more,
                    ..shard
                };
                found |= 1 << self.count;
                self.count += 1;
            }
        }
        Ok(found)
    }

    /// Paints with some colour what `note` says of the pixel, or all of it. `a` is the coverage of
    /// the pixel times the opacity.
    fn paint(&mut self, note: Option<&Note>, rgb: [f32; 3], a: f32, mode: BlendMode) {
        // Where nothing is known about the shape its coverage is like more transparency.
        let (mut found, mut alpha) = (u32::MAX, a.min(1.0));
        let count = self.inside().count();
        if let Some(note) = note {
            let is_whole = count == self.count;
            let share = if is_whole { note.run.cover } else { 1.0 };
            match self.cut(note.points, share) {
                Ok(inside) => (found, alpha) = (inside, (a / note.run.cover).min(1.0)),
                // The clip leaves nothing of it.
                Err(false) if !is_whole => return,
                Err(true) if !is_whole => alpha = (a / note.run.cover).min(1.0),
                Err(_) => {}
            }
        }
        self.is_used |= is_curved(mode) && count > 1;
        let [r, g, b] = rgb.map(|c| c * alpha);
        let depth = self.depth;
        for (i, shard) in self.all[..self.count].iter_mut().enumerate() {
            if shard.depth != depth || found & (1 << i) == 0 {
                continue;
            }
            let [x, y, z, w, group] = shard.sum;
            let mut below = [[x, y, z, w]];
            blend_multiplied(&mut below, &[[r, g, b, alpha]], None, 1.0, mode);
            let [[x, y, z, w]] = below;
            shard.sum = [x, y, z, w, group + alpha - group * alpha];
        }
    }

    /// Something opaque covers all that is inside.
    fn cover(&mut self, rgb: [f32; 3]) {
        let mut whole = Shard {
            depth: self.depth,
            sum: [rgb[0], rgb[1], rgb[2], 1.0, 1.0],
            ..Shard::default()
        };
        let mut count = 0;
        for i in 0..self.count {
            let shard = self.all[i];
            if shard.depth == self.depth {
                whole.points |= shard.points;
                whole.area += shard.area;
            } else {
                self.all[count] = shard;
                count += 1;
            }
        }
        self.all[count] = whole;
        self.count = count + 1;
    }

    /// Enters a clip that takes `points` of what is inside, and `share` of its area.
    fn enter(&mut self, points: Points, share: f32) -> bool {
        let found = match self.cut(points, share) {
            Ok(found) => found,
            Err(true) => u32::MAX,
            Err(false) => return false,
        };
        for (i, shard) in self.all[..self.count].iter_mut().enumerate() {
            if shard.depth == self.depth && found & (1 << i) != 0 {
                shard.depth += 1;
            }
        }
        self.depth += 1;
        self.reduce()
    }

    /// Leaves some of the last clips. It is `false` if it was in fewer of them.
    fn leave(&mut self, clips: u32) -> bool {
        let Some(depth) = self.depth.checked_sub(clips) else {
            return false;
        };
        self.depth = depth;
        for shard in &mut self.all[..self.count] {
            shard.depth = shard.depth.min(depth);
        }
        true
    }

    /// Puts together the most similar ones until there are few. It is `false` if that would mix
    /// what is inside and outside of a clip.
    fn reduce(&mut self) -> bool {
        while self.count > SHARDS {
            let mut best = (f32::INFINITY, 0, 0);
            for i in 1..self.count {
                for j in 0..i {
                    let (a, b) = (&self.all[i], &self.all[j]);
                    let apart = a.sum.iter().zip(b.sum).map(|(a, b)| (a - b) * (a - b));
                    let error = apart.sum::<f32>() * a.area.min(b.area);
                    if a.depth == b.depth && error < best.0 {
                        best = (error, i, j);
                    }
                }
            }
            let (error, i, j) = best;
            if error == f32::INFINITY {
                return false;
            }
            let (a, b) = (self.all[i], &mut self.all[j]);
            let share = a.area / (a.area + b.area);
            b.points |= a.points;
            b.area += a.area;
            let sums = b.sum.iter_mut().zip(a.sum);
            sums.for_each(|(b, a)| *b += (a - *b) * share);
            self.count -= 1;
            self.all[i] = self.all[self.count];
        }
        true
    }

    /// What the pixel has inside of the clips.
    fn sum(&mut self) -> Sum {
        let (mut sum, mut area) = ([0.0; 5], 0.0);
        for shard in self.inside() {
            add(&mut sum, shard.sum.map(|s| s * shard.area));
            area += shard.area;
        }
        sum.map(|s| s / area)
    }
}

/// Fraction of some points that others have.
fn part_of(points: Points, others: Points) -> f32 {
    (points & others).count_ones() as f32 / points.count_ones().max(1) as f32
}

/// Points of a pixel that something takes in part, even if its edge lies between them all: slivers
/// are a point, so that what they show or hide has a colour of its own.
fn some_points(points: Points) -> Points {
    match points {
        0 => 1,
        Points::MAX => Points::MAX << 1,
        points => points,
    }
}

/// What an item takes of the pixels that are at one of its edges.
struct Note {
    run: Run,
    points: Points,
}

/// Pixels of a band whose parts are kept apart.
///
/// A pixel at the edge of a shape has the average of the colours at both sides. Most of the
/// modes that composite something over it give the average of the results, but for those that are
/// [`is_curved`] each point has to be blended before averaging the pixel. The difference of grey
/// with white and with black is the same grey, but with the average of both it is black: a dark
/// line along an edge that should not be seen at all.
///
/// That only matters below the items with one of those modes. In the pixels that they may touch, the
/// ones that the edge of an item or a clip crosses have [`Shards`] until something covers them or
/// the last of those items has been painted. Pages without such items do nothing of this. The
/// shards are forgotten if keeping them turns out to be too much work, which leaves the colour that
/// the pixels have by then. So does the end of a batch, and a group is a single colour for what is
/// around it.
#[derive(Default)]
struct Fine {
    /// Whether there is still some item that needs it.
    is_on: bool,
    /// Those items, as the positions of a chunk and one of its parts.
    items: Vec<(usize, u32)>,
    /// How many of them have been painted, and the same with the current one if it is among them.
    done: u32,
    begun: u32,
    /// Pixels of the band where it is needed.
    rect: IRect,
    left: i32,
    top: i32,
    width: usize,
    /// For each pixel, the position in `items` of the last one that needs it, from one on.
    last: Vec<u32>,
    /// Words of the pixels of a row in the next two.
    words: usize,
    wanted: Vec<u64>,
    found: Vec<u64>,
    /// Position in `cells` of the pixels in `found`.
    slots: Vec<u32>,
    cells: Vec<Shards>,
    free: Vec<u32>,
    /// Edges of the current item in each row.
    notes: Vec<Vec<Note>>,
    /// Points of the pixels of a row that a clip takes in part.
    points: Vec<(u32, Points)>,
    edges: Vec<Edge>,
    /// Pixels of each row that may still get shards, and shards that may still be painted. These do
    /// not depend on the other rows, which may be painted separately.
    room: [(u32, u64); BAND_ROWS as usize],
}

impl Fine {
    /// Pixels of a row that may have shards at once.
    const CELLS: u32 = 1 << 9;
    /// Most shards painted in a row, for each of its pixels.
    const WORK: u64 = 64;

    /// Gets ready for a band.
    fn start(&mut self, chunks: &[Arc<Chunk>], area: IRect, budget: &Budget) {
        self.is_on = false;
        self.rect = IRect::EMPTY;
        self.items.clear();
        for (c, chunk) in chunks.iter().enumerate().filter(|(_, c)| c.is_curved) {
            let Ok(ready) = chunk.ready(budget) else {
                return; // reported by the caller
            };
            let ids = ready.ids.band(band_of(area.y0)).iter();
            self.items.extend(ids.filter_map(|&i| {
                let part = &ready.parts[i as usize];
                let is_seen = !part.rect.intersect(area).is_empty();
                (is_curved(part.paint.mode) && is_seen).then_some((c, i))
            }));
        }
        if self.items.is_empty() {
            return;
        }
        self.clear(area);
        for at in (0..self.items.len()).rev() {
            let (c, i) = self.items[at];
            if let Ok(ready) = chunks[c].ready(budget) {
                self.want(ready.parts[i as usize].rect.intersect(area), at as u32 + 1);
            }
        }
        self.is_on = true;
    }

    /// Notes that an item is the current one.
    fn begin(&mut self, item: (usize, u32)) {
        let is_next = self.is_on && self.items.get(self.done as usize) == Some(&item);
        self.begun = self.done + u32::from(is_next);
    }

    /// Notes that the current item has been painted.
    fn end(&mut self) {
        self.done = self.begun;
        self.is_on &= (self.done as usize) < self.items.len();
    }

    fn clear(&mut self, area: IRect) {
        (self.left, self.top, self.width) = (area.x0, area.y0, area.width());
        self.words = area.width().div_ceil(64);
        for bits in [&mut self.wanted, &mut self.found] {
            bits.clear();
            bits.resize(self.words * BAND_ROWS as usize, 0);
        }
        for values in [&mut self.slots, &mut self.last] {
            values.clear();
            values.resize(self.width * BAND_ROWS as usize, NONE);
        }
        (self.done, self.begun) = (0, 0);
        self.cells.clear();
        self.free.clear();
        self.notes.resize_with(BAND_ROWS as usize, Vec::new);
        self.room = [(Self::CELLS, Self::WORK * self.width as u64); BAND_ROWS as usize];
    }

    /// Notes the pixels of an item, after those of the next ones.
    fn want(&mut self, rect: IRect, position: u32) {
        self.rect = self.rect.union(rect);
        let (from, to) = (self.column(rect.x0), self.column(rect.x1));
        let top = (rect.y0 - self.top) as usize;
        for row in top..top + rect.height() {
            for word in from / 64..to.div_ceil(64) {
                let wanted = &mut self.wanted[row * self.words + word];
                let mut new = Blocks::mask(word, from, to) & !*wanted;
                *wanted |= new;
                while new != 0 {
                    let column = word * 64 + new.trailing_zeros() as usize;
                    self.last[row * self.width + column] = position;
                    new &= new - 1;
                }
            }
        }
    }

    fn column(&self, x: i32) -> usize {
        (x - self.left) as usize
    }

    /// Whether some bits have that of a pixel.
    fn has(&self, bits: &[u64], row: usize, x: i32) -> bool {
        let column = self.column(x);
        bits[row * self.words + column / 64] & (1 << (column % 64)) != 0
    }

    /// The shards of a pixel. They are forgotten if no other item needs them.
    fn cell(&mut self, row: usize, x: i32) -> Option<&mut Shards> {
        let at = row * self.width + self.column(x);
        if self.last[at] <= self.done || self.room[row].1 == 0 {
            self.close(row, x);
        }
        let slot = self.slots[at];
        self.cells.get_mut(slot as usize)
    }

    /// First pixel with shards from `x` on, before `x1`.
    fn next(&self, row: usize, x: i32, x1: i32) -> Option<i32> {
        let (from, to) = (self.column(x), self.column(x1));
        let words = from / 64..to.div_ceil(64);
        let found = words.filter(|_| from < to).find_map(|word| {
            let bits = self.found[row * self.words + word] & Blocks::mask(word, from, to);
            (bits != 0).then(|| word * 64 + bits.trailing_zeros() as usize)
        });
        found.map(|column| self.left + column as i32)
    }

    /// Whether the edge of something in a pixel has to be known, and it was not until now.
    fn is_missing(&self, row: usize, x: i32) -> bool {
        self.has(&self.wanted, row, x)
            && self.last[row * self.width + self.column(x)] > self.begun
            && !self.has(&self.found, row, x)
            && self.room[row].0 > 0
            && self.room[row].1 > 0
    }

    /// Starts to keep the shards of a pixel, whose contents are given.
    fn open(&mut self, row: usize, x: i32, sum: Sum) {
        let slot = self.free.pop().unwrap_or(self.cells.len() as u32);
        match self.cells.get_mut(slot as usize) {
            Some(cell) => *cell = Shards::new(sum),
            None => self.cells.push(Shards::new(sum)),
        }
        self.room[row].0 -= 1;
        let column = self.column(x);
        self.slots[row * self.width + column] = slot;
        self.found[row * self.words + column / 64] |= 1 << (column % 64);
    }

    /// Notes that some shards of a row have been painted or cut.
    fn charge(&mut self, row: usize, shards: u64) {
        let room = &mut self.room[row].1;
        *room = room.saturating_sub(shards);
    }

    /// Forgets the shards of a pixel, whose colour is right.
    fn close(&mut self, row: usize, x: i32) {
        let column = self.column(x);
        self.found[row * self.words + column / 64] &= !(1 << (column % 64));
        let slot = std::mem::replace(&mut self.slots[row * self.width + column], NONE);
        if slot != NONE {
            self.free.push(slot);
            self.room[row].0 += 1;
        }
    }

    /// Notes the edges of a dot, which is the current item.
    fn note_dot(&mut self, dot: &Dot, area: IRect) {
        self.notes.iter_mut().for_each(Vec::clear);
        if !dot.is_known() || area.intersect(self.rect).is_empty() {
            return;
        }
        for y in area.y0..area.y1 {
            for x in area.x0..area.x1 {
                let (x1, piece) = (x + 1, dot.piece(x, y));
                let run = Run {
                    x0: x,
                    x1,
                    cover: piece.cover,
                };
                self.note(y, &[run], &[piece.points], None);
            }
        }
    }

    /// Retained heap capacity across all buffers of `Fine`, in bytes.
    fn retained_bytes(&self) -> usize {
        let notes: usize = self
            .notes
            .iter()
            .map(|row| row.capacity() * size_of::<Note>())
            .sum();
        self.items.capacity() * size_of::<(usize, u32)>()
            + self.last.capacity() * size_of::<u32>()
            + self.wanted.capacity() * size_of::<u64>()
            + self.found.capacity() * size_of::<u64>()
            + self.slots.capacity() * size_of::<u32>()
            + self.cells.capacity() * size_of::<Shards>()
            + self.free.capacity() * size_of::<u32>()
            + self.notes.capacity() * size_of::<Vec<Note>>()
            + notes
            + self.points.capacity() * size_of::<(u32, Points)>()
            + self.edges.capacity() * size_of::<Edge>()
    }

    /// Notes the edges of the current item in row `y`, or what is left of them by a clip that
    /// multiplies its coverage. Returns the number of run/pixel visits for work accounting.
    fn note(&mut self, y: i32, runs: &[Run], points: &[Points], clip: Option<&ClipRows>) -> u64 {
        let notes = &mut self.notes[(y - self.top) as usize];
        let mut work = 0u64;
        let mut add = |run: Run, points: Points, work: &mut u64| {
            *work += 1;
            if run.cover > 0.0 && run.cover < 1.0 {
                let points = some_points(points);
                notes.push(Note { run, points });
            }
        };
        let Some(clip) = clip else {
            let runs = runs.iter().zip(points);
            runs.for_each(|(run, points)| add(*run, *points, &mut work));
            return work;
        };
        let left = self.left;
        let area = IRect::new(left, y, left + self.width as i32, y + 1);
        self.points.clear();
        clip.partial_points(y, area, &mut self.points);
        let mut clip_row = clip.row(y);
        let mut clip_pts = &self.points[..];
        for (run, own) in runs.iter().zip(points) {
            while let Some(c) = clip_row.first()
                && c.x1 <= run.x0
            {
                clip_row = &clip_row[1..];
                work += 1;
            }
            for c in clip_row {
                if c.x0 >= run.x1 {
                    break;
                }
                let x0 = run.x0.max(c.x0);
                let x1 = run.x1.min(c.x1);
                let both = Run {
                    x0,
                    x1,
                    cover: run.cover * c.cover,
                };
                if both.cover == run.cover {
                    add(both, *own, &mut work);
                    continue;
                }
                for x in x0..x1 {
                    let at = (x - left) as u32;
                    while let Some(p) = clip_pts.first()
                        && p.0 < at
                    {
                        clip_pts = &clip_pts[1..];
                        work += 1;
                    }
                    let points = clip_pts
                        .first()
                        .filter(|p| p.0 == at)
                        .map_or(Points::MAX, |p| p.1);
                    add(
                        Run {
                            x0: x,
                            x1: x + 1,
                            ..both
                        },
                        *own & points,
                        &mut work,
                    );
                }
            }
        }
        work
    }
}

fn points_at(all: &[(u32, Points)], at: u32) -> Option<Points> {
    let i = all.binary_search_by_key(&at, |p| p.0).ok()?;
    Some(all[i].1)
}

fn note_at(notes: &[Note], x: i32) -> Option<&Note> {
    let i = notes.partition_point(|note| note.run.x1 <= x);
    notes.get(i).filter(|note| note.run.x0 <= x)
}

/// How the coverage of an item is painted.
#[derive(Clone, Copy)]
struct Brush<'a> {
    paint: &'a Paint,
    colors: Option<Colors<'a>>,
    /// Whether it does not overlap the previous objects of its row.
    is_rowed: bool,
}

/// Colour multiplied by its alpha, alpha, and alpha of the group.
type Sum = [f32; 5];

/// Clips in use in a row, each one inside of the previous one. The surface has what is inside of
/// the last one, whatever the area of the pixels that it takes, and here is what they left outside.
///
/// They are not the same in all the rows of a band because what is painted in some of them does not
/// change the others, which may not be painted together with them.
#[derive(Clone, Default)]
struct OpenRow {
    levels: Vec<Level>,
    /// Pixels of each clip, one after another.
    runs: Vec<Run>,
    /// Pixels that each clip takes less of than the previous one.
    left: Vec<Left>,
    /// Opaque colour that covers all that is inside of the last clip and has not been painted yet.
    /// Drawings that go through many clips often paint the same area again right afterwards, and
    /// then nobody sees it. Everything that uses the pixels of the row paints it before.
    pending: Option<[f32; 3]>,
}

/// Clip in use, and where its runs and pixels start.
#[derive(Clone, Copy)]
struct Level {
    id: u32,
    runs: usize,
    left: usize,
}

#[derive(Clone, Copy)]
struct Left {
    x: i32,
    /// Area of the pixel that is inside of the previous clip, and of this one.
    before: f32,
    after: f32,
    /// What there is between them, multiplied by its area.
    outside: Sum,
    /// How many clips left it, which are several once summarized.
    clips: u32,
}

impl OpenRow {
    /// The last clip, or `NONE`.
    #[inline]
    fn id(&self) -> u32 {
        self.levels.last().map_or(NONE, |level| level.id)
    }

    fn clear(&mut self) {
        self.levels.clear();
        self.runs.clear();
        self.left.clear();
        self.pending = None;
    }

    /// Turns all the clips into the last one if they take more than `most`. What each one left
    /// outside is outside of all of them from now on.
    fn summarize(&mut self, most: usize) {
        let Some(&last) = self.levels.last() else {
            return;
        };
        if self.levels.len() < 2 || self.runs.len() + self.left.len() <= most {
            return;
        }
        self.runs.drain(..last.runs);
        // The ones of each pixel stay in order.
        self.left.sort_by_key(|left| left.x);
        self.left.dedup_by(|next, left| {
            let is_same = next.x == left.x;
            if is_same {
                left.after = next.after;
                left.clips += next.clips;
                add(&mut left.outside, next.outside);
            }
            is_same
        });
        self.levels.clear();
        self.levels.push(Level {
            id: last.id,
            runs: 0,
            left: 0,
        });
    }
}

fn add(sum: &mut Sum, other: Sum) {
    sum.iter_mut().zip(other).for_each(|(s, o)| *s += o);
}

/// Rows of a band being painted.
struct Rows<'t> {
    area: IRect,
    /// What has been painted above the spans.
    colors: &'t mut [f32],
    group_alpha: &'t mut [f32],
    /// Sorted and disjoint.
    spans: &'t mut [Vec<Span>],
    /// Blocks of each row whose pixels may not be transparent in `colors`.
    written: &'t mut [Blocks],
    /// What the current row of strokes has painted.
    sums: &'t mut Sums,
    /// What was below the last polygons of each row.
    mosaics: &'t mut [Mosaic],
    /// Pixels of the gradient in use, and short runs that are being put together.
    shade: Shade,
    covers: Vec<f32>,
    fine: Fine,
    work: u64,
}

/// Calls `f` with the pixels that some runs and row `y` of a clip share, and their coverage.
fn through(runs: &[Run], clip: &ClipRows, y: i32, mut f: impl FnMut(Run)) {
    if !clip.is_apart {
        return intersect_runs(runs, clip.row(y), f);
    }
    // What is painted only sees the part of the pixels that is inside, whatever its area is.
    let row = clip.row(y);
    let mut from = 0;
    for run in runs {
        while row.get(from).is_some_and(|r| r.x1 <= run.x0) {
            from += 1;
        }
        let mut inside = row[from..].iter().take_while(|r| r.x0 < run.x1).peekable();
        while let Some(first) = inside.next() {
            let mut end = first.x1;
            while let Some(next) = inside.next_if(|r| r.x0 == end) {
                end = next.x1;
            }
            f(Run {
                x0: run.x0.max(first.x0),
                x1: run.x1.min(end),
                cover: run.cover,
            });
        }
    }
}

impl Rows<'_> {
    /// Starts to use a clip in row `y`, which lies inside of the last one in use.
    fn enter(&mut self, y: i32, open: &mut OpenRow, id: u32, clip: &ClipRows) {
        let runs = clip.row(y);
        if self.fine.is_on {
            self.fine.points.clear();
            let row = IRect {
                y0: y,
                y1: y + 1,
                ..self.area
            };
            clip.partial_points(y, row, &mut self.fine.points);
        }
        let all = [Run {
            x0: self.area.x0,
            x1: self.area.x1,
            cover: 1.0,
        }];
        let before = match open.levels.last() {
            Some(last) => &open.runs[last.runs..],
            None => &all[..],
        };
        let level = Level {
            id,
            runs: open.runs.len(),
            left: open.left.len(),
        };
        let mut from = 0;
        for run in runs.iter().filter(|run| run.cover < 1.0) {
            while before.get(from).is_some_and(|b| b.x1 <= run.x0) {
                from += 1;
            }
            for b in before[from..].iter().take_while(|b| b.x0 < run.x1) {
                if run.cover < b.cover {
                    let part = Run {
                        x0: run.x0.max(b.x0),
                        x1: run.x1.min(b.x1),
                        cover: run.cover,
                    };
                    self.leave_out(y, part, b.cover, &mut open.left);
                }
            }
        }
        self.work += (before.len() + runs.len()) as u64;
        open.runs.extend_from_slice(runs);
        open.levels.push(level);
    }

    /// Paints what covers the inside of the last clip in row `y`, if it has not been done yet.
    #[inline]
    fn settle(&mut self, y: i32, open: &mut OpenRow) {
        if let Some(rgb) = open.pending.take() {
            self.cover_inside(y, open, rgb);
        }
    }

    fn cover_inside(&mut self, y: i32, open: &OpenRow, rgb: [f32; 3]) {
        let Some(last) = open.levels.last() else {
            return;
        };
        self.mosaics[(y - self.area.y0) as usize].close();
        let paint = Paint {
            rgb,
            alpha: 1.0,
            mode: BlendMode::Normal,
        };
        for part in open.runs[last.runs..].chunk_by(|a, b| a.x1 == b.x0) {
            let whole = Run {
                x0: part[0].x0,
                x1: part[part.len() - 1].x1,
                cover: 1.0,
            };
            self.blend_run(y, whole, &paint);
        }
    }

    /// Notes what some pixels have before a clip takes `run` of them, when what is painted until now
    /// takes `before`.
    fn leave_out(&mut self, y: i32, run: Run, before: f32, left: &mut Vec<Left>) {
        let row = (y - self.area.y0) as usize;
        self.cut(row, run.x0, run.x1, true);
        self.forget(row, run.x0, run.x1);
        self.work += (run.x1 - run.x0) as u64;
        for x in run.x0..run.x1 {
            left.push(Left {
                x,
                before,
                after: run.cover,
                outside: self.sum(row, x).map(|s| s * (before - run.cover)),
                clips: 1,
            });
            if self.fine.is_on {
                self.enter_shards(row, x, run.cover / before);
            }
        }
    }

    /// Stops using the last clip in row `y`: what is inside and outside of it is put together, each
    /// one in proportion to its area.
    fn leave(&mut self, y: i32, open: &mut OpenRow) {
        if let Some(level) = open.levels.pop() {
            self.put_together(y, &open.left[level.left..], |_| {});
            open.runs.truncate(level.runs);
            open.left.truncate(level.left);
        }
    }

    /// The same for some pixels. `note` gets what each one had inside.
    fn put_together(&mut self, y: i32, left: &[Left], mut note: impl FnMut(Sum)) {
        let row = (y - self.area.y0) as usize;
        self.work += left.len() as u64;
        for part in left.chunk_by(|a, b| a.x + 1 == b.x) {
            let (x0, x1) = (part[0].x, part[part.len() - 1].x + 1);
            self.cut(row, x0, x1, true);
            self.forget(row, x0, x1);
            self.mark(row, x0, x1);
            for left in part {
                let inside = self.sum(row, left.x);
                note(inside);
                let mut sum = inside.map(|s| s * left.after);
                add(&mut sum, left.outside);
                self.set(row, left.x, sum.map(|s| s / left.before));
                if self.fine.is_on {
                    self.leave_shards(row, left.x, left.clips);
                }
            }
        }
    }

    /// Notes that a pixel is at the edge of a clip that leaves inside a part of what it has.
    fn enter_shards(&mut self, row: usize, x: i32, share: f32) {
        if self.fine.is_missing(row, x) {
            let sum = self.sum(row, x);
            self.fine.open(row, x, sum);
        }
        let points = points_at(&self.fine.points, (x - self.area.x0) as u32);
        let Some(cell) = self.fine.cell(row, x) else {
            return;
        };
        let cost = cell.count as u64;
        if !points.is_some_and(|points| cell.enter(some_points(points), share)) {
            self.fine.close(row, x);
        }
        self.work += cost;
        self.fine.charge(row, cost);
    }

    /// Notes that what a pixel has inside and outside of the last clips has been put together.
    fn leave_shards(&mut self, row: usize, x: i32, clips: u32) {
        let Some(cell) = self.fine.cell(row, x) else {
            return;
        };
        // Those that were opened inside do not know what there is outside.
        if !cell.leave(clips) {
            return self.fine.close(row, x);
        }
        if cell.is_used {
            let sum = cell.sum();
            self.set(row, x, sum);
        }
    }

    /// Gets ready for something that is about to be painted in some pixels.
    #[inline]
    fn before(&mut self, y: i32, x0: i32, x1: i32) {
        if self.fine.is_on {
            self.open_shards((y - self.area.y0) as usize, x0, x1);
        }
    }

    fn open_shards(&mut self, row: usize, x0: i32, x1: i32) {
        let notes = std::mem::take(&mut self.fine.notes[row]);
        let first = notes.partition_point(|note| note.run.x1 <= x0);
        for note in notes[first..].iter().take_while(|note| note.run.x0 < x1) {
            for x in note.run.x0.max(x0)..note.run.x1.min(x1) {
                if self.fine.is_missing(row, x) {
                    self.cut(row, x, x + 1, true);
                    let sum = self.sum(row, x);
                    self.fine.open(row, x, sum);
                }
            }
        }
        self.fine.notes[row] = notes;
    }

    /// Paints the shards of the pixels where something has just been painted. `source` gives the
    /// colour of each one from `x0` on, and its alpha times the coverage.
    #[inline]
    fn after(
        &mut self,
        y: i32,
        (x0, x1): (i32, i32),
        mode: BlendMode,
        source: impl Fn(usize) -> ([f32; 3], f32),
    ) {
        if self.fine.is_on {
            self.paint_shards((y - self.area.y0) as usize, (x0, x1), mode, source);
        }
    }

    fn paint_shards(
        &mut self,
        row: usize,
        (x0, x1): (i32, i32),
        mode: BlendMode,
        source: impl Fn(usize) -> ([f32; 3], f32),
    ) {
        let notes = std::mem::take(&mut self.fine.notes[row]);
        let mut next = x0;
        while let Some(x) = self.fine.next(row, next, x1) {
            next = x + 1;
            let (rgb, a) = source((x - x0) as usize);
            let Some(cell) = self.fine.cell(row, x).filter(|_| a > 0.0) else {
                continue;
            };
            let cost = cell.count as u64;
            self.work += cost;
            self.fine.charge(row, cost);
            let Some(cell) = self.fine.cell(row, x) else {
                continue;
            };
            if mode == BlendMode::Normal && a >= 1.0 {
                cell.cover(rgb);
                if cell.depth == 0 {
                    self.fine.close(row, x);
                }
                continue;
            }
            cell.paint(note_at(&notes, x), rgb, a, mode);
            if !cell.reduce() {
                self.fine.close(row, x);
                continue;
            }
            if cell.is_used {
                let sum = cell.sum();
                self.cut(row, x, x + 1, true);
                self.forget(row, x, x + 1);
                self.mark(row, x, x + 1);
                self.set(row, x, sum);
            }
        }
        self.fine.notes[row] = notes;
    }

    /// What a pixel has.
    #[inline]
    fn sum(&self, row: usize, x: i32) -> Sum {
        let at = row * self.area.width() + (x - self.area.x0) as usize;
        let px = &self.colors[at * 4..at * 4 + 4];
        let group = self.group_alpha.get(at).map_or(0.0, |g| *g);
        [px[0] * px[3], px[1] * px[3], px[2] * px[3], px[3], group]
    }

    #[inline]
    fn set(&mut self, row: usize, x: i32, [r, g, b, a, group]: Sum) {
        let at = row * self.area.width() + (x - self.area.x0) as usize;
        let color = |c: f32| if a > 0.0 { (c / a).min(1.0) } else { 0.0 };
        let px = [color(r), color(g), color(b), a.min(1.0)];
        self.colors[at * 4..at * 4 + 4].copy_from_slice(&px);
        if let Some(g) = self.group_alpha.get_mut(at) {
            *g = group.min(1.0);
        }
    }

    /// Goes on with the clips of a row where another batch left them.
    fn resume(&mut self, y: i32, kept: &KeptClips) {
        let row = (y - self.area.y0) as usize;
        // What was inside of each one has been put together from the last one to the first one.
        for (left, inside) in kept.open.left.iter().zip(&kept.inside) {
            self.set(row, left.x, *inside);
        }
        self.work += kept.open.left.len() as u64;
    }

    /// Puts together what is inside and outside of all the clips of row `y`, so that the surface can
    /// be used, and returns what another batch needs to go on with them. Those around `deep`, which
    /// is at the end of a long chain, are not kept apart: they would hold all of it.
    fn suspend(&mut self, y: i32, open: &mut OpenRow, clips: &Clips, deep: u32) -> KeptRow {
        self.settle(y, open);
        let is_deep = deep != NONE && open.id() == deep;
        open.summarize(if is_deep { 0 } else { MAX_KEPT });
        if open.levels.is_empty() {
            return None;
        }
        let node = |level: &Level| Arc::clone(&clips.nodes[level.id as usize].node);
        let mut inside = vec![[0.0; 5]; open.left.len()];
        let mut end = open.left.len();
        for level in open.levels.iter().rev() {
            let mut out = inside[level.left..end].iter_mut();
            self.put_together(y, &open.left[level.left..end], |sum| {
                if let Some(out) = out.next() {
                    *out = sum;
                }
            });
            end = level.left;
        }
        let kept = KeptClips {
            nodes: open.levels.iter().map(node).collect(),
            // It had room for much more, which serves for the next rows.
            open: open.clone(),
            inside,
        };
        open.clear();
        Some(Box::new(kept))
    }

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

    /// Something other than polygons is painted in the rows of `area` where `clip` leaves room for
    /// it, so what comes next in them has nothing to do with the last ones.
    fn close(&mut self, area: IRect, clip: Option<&ClipRows>) {
        for y in area.y0..area.y1 {
            if clip.is_none_or(|clip| !clip.row(y).is_empty()) {
                self.mosaics[(y - self.area.y0) as usize].close();
            }
        }
    }

    /// Pixels that no longer are what the last polygons left.
    fn forget(&mut self, row: usize, x0: i32, x1: i32) {
        let column = |x: i32| (x - self.area.x0) as usize;
        self.mosaics[row].forget(column(x0), column(x1));
    }

    fn mark(&mut self, row: usize, x0: i32, x1: i32) {
        let column = |x: i32| (x - self.area.x0) as usize;
        self.written[row].add(column(x0), column(x1));
    }

    /// Puts an opaque colour below some pixels.
    fn put_below(&mut self, row: usize, x0: i32, x1: i32, rgb: [f32; 3]) {
        if x0 >= x1 {
            return;
        }
        let start = row * self.area.width();
        let (from, to) = ((x0 - self.area.x0) as usize, (x1 - self.area.x0) as usize);
        let colors = &mut self.colors[start * 4..(start + self.area.width()) * 4];
        self.written[row].for_each(from, to, |from, to, is_written| {
            let pixels = colors[from * 4..to * 4].chunks_exact_mut(4);
            if !is_written {
                let px = [rgb[0], rgb[1], rgb[2], 1.0];
                return pixels.for_each(|c| c.copy_from_slice(&px));
            }
            for px in pixels {
                let a = px[3];
                for (c, below) in px.iter_mut().zip(rgb) {
                    *c = *c * a + below * (1.0 - a);
                }
                px[3] = 1.0;
            }
        });
        if !self.group_alpha.is_empty() {
            self.group_alpha[start + from..start + to].fill(1.0);
        }
        self.mosaics[row].put_below(from, to, rgb);
        self.mark(row, x0, x1);
        self.work += (x1 - x0) as u64;
    }

    /// Takes `x0..x1` out of the spans of a row. They are put below its pixels if `keep`.
    fn cut(&mut self, row: usize, x0: i32, x1: i32, keep: bool) {
        let mut i = 0;
        while let Some(&span) = self.spans[row].get(i)
            && span.x0 < x1
        {
            i += 1;
            if span.x1 <= x0 {
                continue;
            }
            if keep {
                self.put_below(row, span.x0.max(x0), span.x1.min(x1), span.rgb);
            }
            // What is left of it at each side.
            i -= 1;
            self.spans[row].remove(i);
            for part in [Span { x1: x0, ..span }, Span { x0: x1, ..span }] {
                if part.x1 - part.x0 >= MIN_SPAN && self.spans[row].len() < MAX_SPANS {
                    self.spans[row].insert(i, part);
                    i += 1;
                } else {
                    self.put_below(row, part.x0, part.x1, part.rgb);
                }
            }
        }
    }

    /// Paints some pixels of row `y` with the same coverage.
    fn blend(&mut self, y: i32, run: Run, paint: &Paint) {
        let (x0, x1, a) = (run.x0, run.x1, run.cover * paint.alpha);
        self.before(y, x0, x1);
        self.blend_run(y, run, paint);
        self.after(y, (x0, x1), paint.mode, |_| (paint.rgb, a));
    }

    /// The same without looking at the shards.
    #[inline]
    fn blend_run(&mut self, y: i32, run: Run, paint: &Paint) {
        let row = (y - self.area.y0) as usize;
        let Run { x0, x1, cover } = run;
        let a = cover * paint.alpha;
        self.work += 1;
        if paint.mode == BlendMode::Normal && a >= 1.0 {
            if x1 - x0 < MIN_SPAN || self.spans[row].len() >= MAX_SPANS {
                return self.write(row, x0, x1, paint.rgb);
            }
            // A succession of opaque fills through a nested clip often
            // replaces the same span. Retain its slot in the sorted list.
            if let [span] = self.spans[row].as_mut_slice()
                && span.x0 == x0
                && span.x1 == x1
            {
                span.rgb = paint.rgb;
                self.clear(row, x0, x1);
                return;
            }
            self.cut(row, x0, x1, false);
            self.clear(row, x0, x1);
            let spans = &mut self.spans[row];
            let at = spans.partition_point(|s| s.x0 < x0);
            let rgb = paint.rgb;
            spans.insert(at, Span { x0, x1, rgb });
            return;
        }
        if a <= 0.0 || x0 >= x1 {
            return;
        }
        if paint.mode != BlendMode::Normal {
            self.cut(row, x0, x1, true);
        }
        self.mark(row, x0, x1);
        self.work += (x1 - x0) as u64;
        let start = row * self.area.width();
        let from = start + (x0 - self.area.x0) as usize;
        let to = start + (x1 - self.area.x0) as usize;
        let colors = &mut self.colors[from * 4..to * 4];
        if paint.mode == BlendMode::Normal {
            blend_pixels(colors, paint.rgb, a);
        } else {
            mix::composite(colors, paint.mode, |_| (paint.rgb, a));
        }
        if !self.group_alpha.is_empty() {
            for g in &mut self.group_alpha[from..to] {
                *g += a - *g * a;
            }
        }
    }

    /// Paints the pixels of a dot that are in `area`, where nothing cuts them.
    #[inline]
    fn blend_dot(&mut self, area: IRect, dot: &Dot, paint: &Paint) {
        self.work += area.area() as u64;
        for y in area.y0..area.y1 {
            let row = (y - self.area.y0) as usize;
            let is_crowd = self.mosaics[row].follows(paint.rgb) && dot.is_known();
            let is_opaque_crowd = is_crowd && paint.alpha >= 1.0;
            let column = |x: i32| (x - self.area.x0) as usize;
            if is_opaque_crowd
                && !self.fine.is_on
                && (area.x0..area.x1).all(|x| {
                    dot.cover(x, y) < 1.0 && self.mosaics[row].is_taken(column(x), paint.rgb)
                })
            {
                // There is nothing left for the rest of the crowd.
                continue;
            }
            self.before(y, area.x0, area.x1);
            self.mark(row, area.x0, area.x1);
            for x in area.x0..area.x1 {
                let a = dot.cover(x, y) * paint.alpha;
                let column = (x - self.area.x0) as usize;
                if is_opaque_crowd && a < 1.0 && self.mosaics[row].is_taken(column, paint.rgb) {
                    continue;
                }
                if a >= 1.0 {
                    self.forget(row, x, x + 1);
                    self.write(row, x, x + 1, paint.rgb);
                } else if a > 0.0 {
                    let at = row * self.area.width() + (x - self.area.x0) as usize;
                    let px = &mut self.colors[at * 4..at * 4 + 4];
                    let mut group = self.group_alpha.get_mut(at);
                    let (rgb, alpha) = (paint.rgb, paint.alpha);
                    let mosaic = &mut self.mosaics[row];
                    if !is_crowd {
                        mosaic.forget_one(column);
                    } else if mosaic.paint(
                        column,
                        px,
                        group.as_deref_mut(),
                        dot.piece(x, y),
                        rgb,
                        alpha,
                    ) {
                        continue;
                    }
                    blend_pixel(px, rgb, a);
                    if let Some(g) = group {
                        *g += a - *g * a;
                    }
                }
            }
            self.after(y, (area.x0, area.x1), BlendMode::Normal, |i| {
                (paint.rgb, dot.cover(area.x0 + i as i32, y) * paint.alpha)
            });
        }
    }

    /// The same if a hard clip may cut them.
    fn blend_dot_through(&mut self, area: IRect, dot: &Dot, clip: &ClipRows, paint: &Paint) {
        for y in area.y0..area.y1 {
            if clip.row(y).is_empty() {
                continue;
            }
            let row = (y - self.area.y0) as usize;
            let is_crowd = self.mosaics[row].follows(paint.rgb) && dot.is_known();
            for x in area.x0..area.x1 {
                let (x1, cover) = (x + 1, dot.cover(x, y));
                if cover <= 0.0 {
                    continue;
                }
                through(&[Run { x0: x, x1, cover }], clip, y, |run| {
                    let piece = is_crowd.then(|| dot.piece(x, y));
                    let brush = Brush {
                        paint,
                        colors: None,
                        is_rowed: false,
                    };
                    self.blend_part(y, run, piece.filter(|_| run.cover == cover), &brush);
                });
            }
        }
    }

    /// Paints pixels of row `y` from `x0` on, each one with its coverage.
    fn blend_row(&mut self, y: i32, x0: i32, covers: &[f32], paint: &Paint) {
        if paint.mode == BlendMode::Normal {
            return self.blend_plain_row(y, x0, covers, paint);
        }
        self.blend_with(y, x0, covers.len(), paint.mode, |i| {
            (paint.rgb, covers[i] * paint.alpha)
        });
    }

    /// Paints `count` pixels of row `y` from `x0` on with the colour and alpha that `source` gives
    /// for each one.
    fn blend_with(
        &mut self,
        y: i32,
        x0: i32,
        count: usize,
        mode: BlendMode,
        source: impl Fn(usize) -> ([f32; 3], f32),
    ) {
        let row = (y - self.area.y0) as usize;
        let x1 = x0 + count as i32;
        self.before(y, x0, x1);
        if mode != BlendMode::Normal {
            self.cut(row, x0, x1, true);
        }
        self.mark(row, x0, x1);
        self.work += count as u64;
        let from = row * self.area.width() + (x0 - self.area.x0) as usize;
        let to = from + count;
        if !self.group_alpha.is_empty() {
            for (i, g) in self.group_alpha[from..to].iter_mut().enumerate() {
                let a = source(i).1;
                *g += a - *g * a;
            }
        }
        mix::composite(&mut self.colors[from * 4..to * 4], mode, &source);
        self.after(y, (x0, x1), mode, source);
    }

    /// The same as `blend_row` in normal mode.
    fn blend_plain_row(&mut self, y: i32, x0: i32, covers: &[f32], paint: &Paint) {
        let row = (y - self.area.y0) as usize;
        let x1 = x0 + covers.len() as i32;
        self.before(y, x0, x1);
        self.mark(row, x0, x1);
        self.work += covers.len() as u64;
        let from = row * self.area.width() + (x0 - self.area.x0) as usize;
        let to = from + covers.len();
        let mut colors = self.colors[from * 4..to * 4].chunks_exact_mut(16);
        let mut parts = covers.chunks_exact(4);
        let [r, g, b] = paint.rgb;
        let solid = [r, g, b, 1.0, r, g, b, 1.0, r, g, b, 1.0, r, g, b, 1.0];
        let is_opaque = paint.alpha >= 1.0;
        for (px, covers) in (&mut colors).zip(&mut parts) {
            // Most of the pixels are either outside or inside, and so are the ones around them.
            if covers == [0.0; 4] {
                continue;
            }
            if is_opaque && covers == [1.0; 4] {
                px.copy_from_slice(&solid);
                continue;
            }
            for (px, cover) in px.chunks_exact_mut(4).zip(covers) {
                if *cover > 0.0 {
                    blend_pixel(px, paint.rgb, cover * paint.alpha);
                }
            }
        }
        let rest = colors.into_remainder().chunks_exact_mut(4);
        for (px, cover) in rest.zip(parts.remainder()) {
            if *cover > 0.0 {
                blend_pixel(px, paint.rgb, cover * paint.alpha);
            }
        }
        if !self.group_alpha.is_empty() {
            for (g, cover) in self.group_alpha[from..to].iter_mut().zip(covers) {
                let a = cover * paint.alpha;
                *g += a - *g * a;
            }
        }
        self.after(y, (x0, x1), paint.mode, |i| {
            (paint.rgb, covers[i] * paint.alpha)
        });
    }

    /// Forgets some pixels, which something opaque has covered.
    fn clear(&mut self, row: usize, x0: i32, x1: i32) {
        let (from, to) = ((x0 - self.area.x0) as usize, (x1 - self.area.x0) as usize);
        let written = &mut self.written[row];
        let start = row * self.area.width();
        let colors = &mut self.colors[start * 4..(start + self.area.width()) * 4];
        let mut any = false;
        written.for_each_set(from, to, |from, to| {
            any = true;
            colors[from * 4..to * 4].fill(0.0);
        });
        if any {
            // Their work was counted when they were written.
            written.remove_inside(from, to, self.area.width());
        }
    }

    /// Paints some pixels of row `y`, each one with its colour: RGBA with straight alpha. `is_opaque`
    /// tells that all of them are.
    fn blend_colors(&mut self, y: i32, run: Run, source: &[f32], is_opaque: bool, paint: &Paint) {
        let row = (y - self.area.y0) as usize;
        let Run { x0, x1, cover } = run;
        let a = cover * paint.alpha;
        self.work += 1;
        if a <= 0.0 || x0 >= x1 {
            return;
        }
        if !(is_opaque && a >= 1.0 && paint.mode == BlendMode::Normal) {
            return self.blend_with(y, x0, (x1 - x0) as usize, paint.mode, |i| {
                let px = &source[i * 4..i * 4 + 4];
                ([px[0], px[1], px[2]], px[3] * a)
            });
        }
        self.mark(row, x0, x1);
        self.work += (x1 - x0) as u64;
        let start = row * self.area.width();
        let from = start + (x0 - self.area.x0) as usize;
        let to = start + (x1 - self.area.x0) as usize;
        self.colors[from * 4..to * 4].copy_from_slice(source);
        if !self.group_alpha.is_empty() {
            self.group_alpha[from..to].fill(1.0);
        }
        self.after(y, (x0, x1), paint.mode, |i| {
            ([0, 1, 2].map(|c| source[i * 4 + c]), 1.0)
        });
    }

    /// Colours of a rectangle for somebody to write all of them, opaque. From one row to the next
    /// one there is the width of the band.
    fn opaque_rect(&mut self, rect: IRect) -> &mut [f32] {
        let width = self.area.width();
        if rect.is_empty() {
            return &mut [];
        }
        for y in rect.y0..rect.y1 {
            let row = (y - self.area.y0) as usize;
            self.mark(row, rect.x0, rect.x1);
            while self.fine.is_on
                && let Some(x) = self.fine.next(row, rect.x0, rect.x1)
            {
                self.fine.close(row, x);
            }
        }
        // The same as painting it row by row.
        self.work += (rect.area() + rect.height()) as u64;
        let start = |y: i32| (y - self.area.y0) as usize * width;
        let from = start(rect.y0) + (rect.x0 - self.area.x0) as usize;
        let to = start(rect.y1 - 1) + (rect.x1 - self.area.x0) as usize;
        if !self.group_alpha.is_empty() {
            for row in self.group_alpha[from..to].chunks_mut(width) {
                row[..rect.width()].fill(1.0);
            }
        }
        &mut self.colors[from * 4..to * 4]
    }

    /// Paints some pixels with an object that does not overlap the previous ones of its row.
    fn blend_apart(&mut self, y: i32, run: Run, paint: &Paint) {
        if run.cover >= 1.0 {
            // There is no room for others.
            return self.blend(y, run, paint);
        }
        let start = (y - self.area.y0) as usize * self.area.width();
        for x in run.x0..run.x1 {
            let pixel = start + (x - self.area.x0) as usize;
            let cover = self.sums.add(pixel, run.cover, paint.alpha);
            let x1 = x + 1;
            self.before(y, x, x1);
            self.blend_run(y, Run { x0: x, x1, cover }, paint);
            // Their points already tell that they are apart.
            let a = run.cover * paint.alpha;
            self.after(y, (x, x1), paint.mode, |_| (paint.rgb, a));
        }
    }

    /// Paints what a clip leaves of some pixels. It is not known which points it takes of them if
    /// the clip cuts them.
    fn blend_part(&mut self, y: i32, run: Run, piece: Option<Piece>, brush: &Brush<'_>) {
        let paint = brush.paint;
        let piece = piece.filter(|_| run.cover < 1.0);
        match (piece, &brush.colors) {
            (Some(piece), None) => self.blend_piece(y, run, piece, |_| (paint.rgb, paint.alpha)),
            (Some(piece), Some(colors)) => {
                self.each_ink(y, run, colors, |rows, x0, pixels, _| {
                    let x1 = x0 + (pixels.len() / 4) as i32;
                    rows.blend_piece(y, Run { x0, x1, ..run }, piece, |i| {
                        let px = &pixels[i * 4..i * 4 + 4];
                        ([px[0], px[1], px[2]], px[3] * paint.alpha)
                    });
                });
            }
            (None, colors) => {
                self.forget((y - self.area.y0) as usize, run.x0, run.x1);
                match colors {
                    None => self.blend(y, run, paint),
                    Some(colors) => self.blend_ink(y, run, None, colors, paint),
                }
            }
        }
    }

    /// Paints some pixels with a polygon that takes the same of all of them, less than the whole,
    /// together with the previous polygons. `source` gives the colour and alpha of each one.
    #[inline]
    fn blend_piece(
        &mut self,
        y: i32,
        run: Run,
        piece: Piece,
        source: impl Fn(usize) -> ([f32; 3], f32),
    ) {
        let row = (y - self.area.y0) as usize;
        if run.cover <= 0.0 || run.x0 >= run.x1 {
            return;
        }
        self.before(y, run.x0, run.x1);
        self.mark(row, run.x0, run.x1);
        self.work += 2 * (run.x1 - run.x0) as u64;
        let start = row * self.area.width();
        let mosaic = &mut self.mosaics[row];
        for (i, x) in (run.x0..run.x1).enumerate() {
            let (rgb, alpha) = source(i);
            let a = run.cover * alpha;
            if a <= 0.0 {
                continue;
            }
            let column = (x - self.area.x0) as usize;
            let at = start + column;
            let px = &mut self.colors[at * 4..at * 4 + 4];
            let mut group = self.group_alpha.get_mut(at);
            if mosaic.paint(column, px, group.as_deref_mut(), piece, rgb, alpha) {
                continue;
            }
            blend_pixel(px, rgb, a);
            if let Some(g) = group {
                *g += a - *g * a;
            }
        }
        self.after(y, (run.x0, run.x1), BlendMode::Normal, |i| {
            let (rgb, alpha) = source(i);
            (rgb, run.cover * alpha)
        });
    }

    /// Paints some pixels, all of them with the coverage of `run` or each one with its own, from an
    /// ink.
    fn blend_ink(
        &mut self,
        y: i32,
        run: Run,
        covers: Option<&[f32]>,
        colors: &Colors<'_>,
        paint: &Paint,
    ) {
        self.each_ink(y, run, colors, |rows, x0, pixels, is_opaque| {
            let x1 = x0 + (pixels.len() / 4) as i32;
            let Some(covers) = covers else {
                return rows.blend_colors(y, Run { x0, x1, ..run }, pixels, is_opaque, paint);
            };
            let covers = &covers[(x0 - run.x0) as usize..(x1 - run.x0) as usize];
            rows.blend_with(y, x0, covers.len(), paint.mode, |i| {
                let px = &pixels[i * 4..i * 4 + 4];
                ([px[0], px[1], px[2]], px[3] * covers[i] * paint.alpha)
            });
        });
    }

    /// Runs `blend` with the colours of the pixels of `run`, from the one that it is given on, and
    /// whether all of them are opaque. Those where the ink has nothing are left out.
    fn each_ink(
        &mut self,
        y: i32,
        run: Run,
        colors: &Colors<'_>,
        mut blend: impl FnMut(&mut Self, i32, &[f32], bool),
    ) {
        match colors {
            Colors::Gradient(gradient) => {
                let mut shade = std::mem::take(&mut self.shade);
                let pixels = shade.row(gradient, y, run.x0, run.x1);
                blend(self, run.x0, pixels, gradient.is_opaque);
                self.shade = shade;
            }
            Colors::Pixels {
                pixels,
                area,
                written,
                is_opaque,
            } => {
                let (from, to) = ((run.x0 - area.x0) as usize, (run.x1 - area.x0) as usize);
                let row = (y - area.y0) as usize;
                let pixels = &pixels[row * area.width() * 4..][..area.width() * 4];
                let Some(written) = written else {
                    return blend(self, run.x0, &pixels[from * 4..to * 4], *is_opaque);
                };
                written[row].for_each(from, to, |from, to, is_written| {
                    if is_written {
                        let x0 = area.x0 + from as i32;
                        blend(self, x0, &pixels[from * 4..to * 4], false);
                    }
                });
            }
        }
    }

    /// Paints runs that are often short, putting together the ones that touch each other.
    fn blend_pieces(&mut self, y: i32, runs: &[Run], clip: Option<&ClipRows>, brush: &Brush<'_>) {
        const SHORT: i32 = 16;
        let mut covers = std::mem::take(&mut self.covers);
        covers.clear();
        let mut start = 0;
        let one = |rows: &mut Self, run: Run, covers: Option<&[f32]>| match &brush.colors {
            Some(colors) => rows.blend_ink(y, run, covers, colors, brush.paint),
            None => match covers {
                Some(covers) => rows.blend_row(y, run.x0, covers, brush.paint),
                None => rows.blend(y, run, brush.paint),
            },
        };
        let pieces = |rows: &mut Self, start: i32, covers: &mut Vec<f32>| {
            let whole = Run {
                x0: start,
                x1: start + covers.len() as i32,
                cover: 1.0,
            };
            match covers.len() {
                0 => {}
                1 => one(
                    rows,
                    Run {
                        cover: covers[0],
                        ..whole
                    },
                    None,
                ),
                _ => one(rows, whole, Some(covers)),
            }
            covers.clear();
        };
        let mut add = |run: Run| {
            let is_long = run.x1 - run.x0 >= SHORT;
            if is_long || run.x0 != start + covers.len() as i32 {
                pieces(self, start, &mut covers);
                start = run.x0;
            }
            if is_long {
                one(self, run, None);
                start = run.x1;
            } else {
                covers.resize(covers.len() + (run.x1 - run.x0) as usize, run.cover);
            }
        };
        match clip {
            Some(clip) => through(runs, clip, y, &mut add),
            None => runs.iter().for_each(|run| add(*run)),
        }
        pieces(self, start, &mut covers);
        self.covers = covers;
    }

    /// Paints a row of coverage through a clip.
    fn blend_runs(&mut self, y: i32, runs: &[Run], clip: Option<&ClipRows>, brush: &Brush<'_>) {
        /// Runs of a clip that is probably a soft mask.
        const MANY: usize = 32;
        let paint = brush.paint;
        let is_fine = clip.is_some_and(|clip| clip.row(y).len() >= MANY);
        if brush.colors.is_some() || is_fine && !brush.is_rowed {
            return self.blend_pieces(y, runs, clip, brush);
        }
        if brush.is_rowed {
            return match clip {
                Some(clip) => {
                    through(runs, clip, y, |run| self.blend_apart(y, run, paint));
                }
                None => runs.iter().for_each(|r| self.blend_apart(y, *r, paint)),
            };
        }
        match clip {
            Some(clip) => through(runs, clip, y, |run| self.blend(y, run, paint)),
            None => runs.iter().for_each(|run| self.blend(y, *run, paint)),
        }
    }
}

/// Adds a pixel at the end of a row of coverage.
#[inline]
fn add_pixel(row: &mut Vec<Run>, x: i32, cover: f32) {
    if cover > 0.0 {
        match row.last_mut() {
            Some(r) if r.x1 == x && r.cover == cover => r.x1 = x + 1,
            _ => row.push(Run {
                x0: x,
                x1: x + 1,
                cover,
            }),
        }
    }
}

/// State of a thread while it paints bands.
struct Painter<'c> {
    clips: &'c Clips,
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
    /// Clips whose inside is apart from what is outside in each row.
    open: Vec<OpenRow>,
    /// Rows with some clip.
    open_count: usize,
    /// Those that the previous batch left in each row of `rect`. It may be empty.
    kept: &'c [KeptRow],
    spans: Vec<Vec<Span>>,
    written: Vec<Blocks>,
    sums: Sums,
    mosaics: Vec<Mosaic>,
    /// Transparent pixels to paint a band apart, and room for the alpha of a group.
    colors: Vec<f32>,
    alphas: Vec<f32>,
    /// Pixels of a picture, and what computing them needs.
    pixels: Vec<f32>,
    scratch: picture::Scratch,
    row: Vec<Run>,
    cells: Cells,
    tints: Tints<'c>,
    shade: Shade,
    covers: Vec<f32>,
    fine: Fine,
    work: u64,
}

/// What computing the pixels of inks needs.
#[derive(Default)]
struct Tints<'c> {
    /// Painter of the groups that wait.
    painter: Option<Box<Painter<'c>>>,
    /// Recycled scratch for nested group painting before `painter` is constructed.
    scratch: Option<Box<PainterScratch>>,
}

impl<'c> Tints<'c> {
    /// Pixels of `ink` in `area`, which lies inside. `clips` are those of a group, and `below` is
    /// what it is painted on.
    fn colors<'a>(
        &'a mut self,
        ink: &'a Ink,
        clips: Option<&'c Clips>,
        area: IRect,
        below: &mut Rows<'_>,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<Colors<'a>> {
        Ok(match (ink, clips) {
            (Ink::Gradient(gradient), _) => Colors::Gradient(gradient),
            (Ink::Canvas(canvas), _) => Colors::Pixels {
                pixels: &canvas.data,
                area: canvas.rect,
                written: None,
                is_opaque: false,
            },
            (Ink::Group(group), clips) => {
                let clips = clips.ok_or_else(|| NovaError::Render("group without clips".into()))?;
                let painter = self.painter.get_or_insert_with(|| {
                    let scratch = self.scratch.take().map(|b| *b).unwrap_or_default();
                    Box::new(Painter::from_scratch(scratch, clips, group.rect, NONE, &[]))
                });
                (painter.clips, painter.rect) = (clips, group.rect);
                match group.sees_below {
                    true => painter.above(&group.chunks, area, below, budget, work)?,
                    false => painter.apart(&group.chunks, area, None, budget, work)?,
                }
                Colors::Pixels {
                    pixels: &painter.colors,
                    area,
                    written: Some(&painter.written),
                    is_opaque: false,
                }
            }
        })
    }

    /// Forgets the pixels of a group, and returns the work that they took.
    fn clear(&mut self, area: IRect) -> u64 {
        let Some(painter) = &mut self.painter else {
            return 0;
        };
        painter.wipe(area);
        std::mem::take(&mut painter.work) + std::mem::take(&mut painter.scanner.work)
    }
}

/// Reusable `'static` buffers owned by a thread across bands and pages of a session.
struct PainterScratch {
    scanner: Scanner,
    slots: Vec<u32>,
    waiting: Vec<u32>,
    live: Vec<ClipRows>,
    owner: Vec<u32>,
    free: Vec<u32>,
    path: Vec<u32>,
    clip_bytes: usize,
    open: Vec<OpenRow>,
    spans: Vec<Vec<Span>>,
    written: Vec<Blocks>,
    sums: Sums,
    mosaics: Vec<Mosaic>,
    colors: Vec<f32>,
    alphas: Vec<f32>,
    pixels: Vec<f32>,
    scratch: picture::Scratch,
    row: Vec<Run>,
    cells: Cells,
    nested: Option<Box<PainterScratch>>,
    shade: Shade,
    covers: Vec<f32>,
    fine: Fine,
}

/// Painter whose memory is left for the next batch.
struct Lent<'c, 'k> {
    painter: Option<Painter<'c>>,
    /// `None` if it is not to be used again.
    home: Option<&'k Kept>,
}

impl Drop for Lent<'_, '_> {
    fn drop(&mut self) {
        if let (Some(painter), Some(home), false) =
            (self.painter.take(), self.home, std::thread::panicking())
            && let Ok(mut painters) = home.painters.lock()
        {
            painters.push(painter.into_scratch());
        }
    }
}

impl Default for PainterScratch {
    fn default() -> Self {
        let rows = BAND_ROWS as usize;
        Self {
            scanner: Scanner::default(),
            slots: Vec::new(),
            waiting: Vec::new(),
            live: Vec::new(),
            owner: Vec::new(),
            free: Vec::new(),
            path: Vec::new(),
            clip_bytes: 0,
            open: vec![OpenRow::default(); rows],
            spans: vec![Vec::new(); rows],
            written: vec![Blocks::default(); rows],
            sums: Sums::default(),
            mosaics: (0..rows).map(|_| Mosaic::default()).collect(),
            colors: Vec::new(),
            alphas: Vec::new(),
            pixels: Vec::new(),
            scratch: picture::Scratch::default(),
            row: Vec::new(),
            cells: Cells::default(),
            nested: None,
            shade: Shade::default(),
            covers: Vec::new(),
            fine: Fine::default(),
        }
    }
}

impl PainterScratch {
    /// Clears all state that could remain dirty after an early-return error during band painting.
    fn sanitize_after_error(&mut self) {
        self.colors.fill(0.0);
        self.spans.iter_mut().for_each(Vec::clear);
        self.open.iter_mut().for_each(OpenRow::clear);
        self.live.clear();
        self.owner.clear();
        self.free.clear();
        self.slots.clear();
        self.clip_bytes = 0;
        self.scanner.work = 0;
        if let Some(nested) = &mut self.nested {
            nested.sanitize_after_error();
        }
    }

    /// Bounds retained memory after unusually wide pages (e.g., 4000px zoom).
    fn trim_retained(&mut self) {
        const MAX_FLOATS: usize = 1 << 20; // 4 MB per thread
        if self.clip_bytes > MAX_CLIP_BYTES / 4 {
            self.live.clear();
            self.owner.clear();
            self.free.clear();
            self.slots.clear();
            self.clip_bytes = 0;
        }
        if self.colors.capacity() > MAX_FLOATS {
            self.colors = Vec::new();
        }
        if self.alphas.capacity() > MAX_FLOATS / 4 {
            self.alphas = Vec::new();
        }
        if self.pixels.capacity() > MAX_FLOATS {
            self.pixels = Vec::new();
        }
        if self.fine.retained_bytes() > MAX_FLOATS {
            self.fine = Fine::default();
        }
        if let Some(nested) = &mut self.nested {
            nested.trim_retained();
        }
    }
}

impl<'c> Painter<'c> {
    #[cfg(test)]
    fn new(clips: &'c Clips, rect: IRect, last_clip: u32, kept: &'c [KeptRow]) -> Self {
        Self::from_scratch(PainterScratch::default(), clips, rect, last_clip, kept)
    }

    fn from_scratch(
        s: PainterScratch,
        clips: &'c Clips,
        rect: IRect,
        last_clip: u32,
        kept: &'c [KeptRow],
    ) -> Self {
        Self {
            clips,
            rect,
            last_clip,
            scanner: s.scanner,
            slots: s.slots,
            waiting: s.waiting,
            live: s.live,
            owner: s.owner,
            free: s.free,
            path: s.path,
            clip_bytes: s.clip_bytes,
            open: s.open,
            open_count: 0,
            kept,
            spans: s.spans,
            written: s.written,
            sums: s.sums,
            mosaics: s.mosaics,
            colors: s.colors,
            alphas: s.alphas,
            pixels: s.pixels,
            scratch: s.scratch,
            row: s.row,
            cells: s.cells,
            tints: Tints {
                painter: None,
                scratch: s.nested,
            },
            shade: s.shade,
            covers: s.covers,
            fine: s.fine,
            work: 0,
        }
    }

    fn into_scratch(mut self) -> PainterScratch {
        self.scanner.work = 0;
        let nested = match self.tints.painter {
            Some(p) => Some(Box::new(p.into_scratch())),
            None => self.tints.scratch,
        };
        let mut scratch = PainterScratch {
            scanner: self.scanner,
            slots: self.slots,
            waiting: self.waiting,
            live: self.live,
            owner: self.owner,
            free: self.free,
            path: self.path,
            clip_bytes: self.clip_bytes,
            open: self.open,
            spans: self.spans,
            written: self.written,
            sums: self.sums,
            mosaics: self.mosaics,
            colors: self.colors,
            alphas: self.alphas,
            pixels: self.pixels,
            scratch: self.scratch,
            row: self.row,
            cells: self.cells,
            nested,
            shade: self.shade,
            covers: self.covers,
            fine: self.fine,
        };
        scratch.trim_retained();
        scratch
    }
}

impl<'c> Painter<'c> {
    fn report(&mut self, work: &WorkMeter) -> NovaResult<()> {
        self.work += std::mem::take(&mut self.scanner.work);
        work.charge(std::mem::take(&mut self.work))
    }

    /// Paints one band of the target. The clips in use at the end are left in `kept`, if it is not
    /// empty.
    fn band(
        &mut self,
        chunks: &[Arc<Chunk>],
        area: IRect,
        target: Target<'_>,
        kept: &mut [KeptRow],
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<()> {
        match target {
            Target::Canvas {
                colors,
                group_alpha,
                mosaics,
            } => {
                let mut written = std::mem::take(&mut self.written);
                written.iter_mut().for_each(|w| w.fill(area.width()));
                let pixels = (colors, group_alpha, &mut written[..]);
                let result = self.paint(chunks, area, pixels, (mosaics, kept), None, budget, work);
                self.written = written;
                result
            }
            Target::Paper { rgb, white } => {
                let is_white = white == rgb.len();
                self.apart(chunks, area, Some((rgb, is_white)), budget, work)
            }
            Target::Values { values, kind } => {
                self.apart(chunks, area, None, budget, work)?;
                let width = area.width();
                let rows = self.colors.chunks_exact(width * 4).zip(&self.written);
                for (out, (row, written)) in values.chunks_exact_mut(width).zip(rows) {
                    written.for_each(0, width, |from, to, is_written| {
                        let out = &mut out[from..to];
                        if !is_written {
                            return out.fill(kind.outside());
                        }
                        for (out, px) in out.iter_mut().zip(row[from * 4..to * 4].chunks_exact(4)) {
                            *out = kind.value(px);
                        }
                    });
                }
                self.wipe(area);
                Ok(())
            }
        }
    }

    /// Paints one band on the pixels of this painter, which are transparent, and then on paper. If
    /// there is none they stay there, in the blocks that have been written, until `wipe`.
    fn apart(
        &mut self,
        chunks: &[Arc<Chunk>],
        area: IRect,
        paper: Option<(&mut [u8], bool)>,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<()> {
        let mut colors = std::mem::take(&mut self.colors);
        let mut written = std::mem::take(&mut self.written);
        colors.resize(area.width() * BAND_ROWS as usize * 4, 0.0);
        written.iter_mut().for_each(|w| w.clear(area.width()));
        let pixels = (&mut colors[..], &mut [][..], &mut written[..]);
        let result = self.paint(
            chunks,
            area,
            pixels,
            (&mut [], &mut []),
            paper,
            budget,
            work,
        );
        self.colors = colors;
        self.written = written;
        result
    }

    /// The same as `apart` for a group that is not isolated, painted on `below`. Its result does
    /// not include what was there.
    fn above(
        &mut self,
        chunks: &[Arc<Chunk>],
        area: IRect,
        below: &mut Rows<'_>,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<()> {
        let width = area.width();
        let mut colors = std::mem::take(&mut self.colors);
        let mut written = std::mem::take(&mut self.written);
        let mut alphas = std::mem::take(&mut self.alphas);
        colors.resize(width * BAND_ROWS as usize * 4, 0.0);
        alphas.clear();
        alphas.resize(width * BAND_ROWS as usize, 0.0);
        written.iter_mut().for_each(|w| w.clear(width));
        let left = (area.x0 - below.area.x0) as usize;
        for (y, row) in (area.y0..area.y1).zip(colors.chunks_exact_mut(width * 4)) {
            let at = (y - below.area.y0) as usize;
            below.cut(at, area.x0, area.x1, true);
            let from = &below.colors[(at * below.area.width() + left) * 4..][..width * 4];
            let written = &mut written[(y - area.y0) as usize];
            below.written[at].for_each(left, left + width, |x0, x1, is_written| {
                if is_written {
                    let (x0, x1) = (x0 - left, x1 - left);
                    row[x0 * 4..x1 * 4].copy_from_slice(&from[x0 * 4..x1 * 4]);
                    written.add(x0, x1);
                }
            });
        }
        let pixels = (&mut colors[..], &mut alphas[..], &mut written[..]);
        let result = self.paint(chunks, area, pixels, (&mut [], &mut []), None, budget, work);
        for (y, row) in (area.y0..area.y1).zip(colors.chunks_exact_mut(width * 4)) {
            let at = (y - below.area.y0) as usize;
            let from = &below.colors[(at * below.area.width() + left) * 4..][..width * 4];
            let row_alphas = &alphas[(y - area.y0) as usize * width..][..width];
            written[(y - area.y0) as usize].for_each(0, width, |x0, x1, is_written| {
                if is_written {
                    let pixels = row[x0 * 4..x1 * 4].chunks_exact_mut(4);
                    let from = from[x0 * 4..x1 * 4].chunks_exact(4);
                    for ((px, from), alpha) in pixels.zip(from).zip(&row_alphas[x0..x1]) {
                        take_out_backdrop(px, *alpha, from);
                    }
                }
            });
        }
        self.colors = colors;
        self.written = written;
        self.alphas = alphas;
        result
    }

    /// Leaves its pixels transparent after `apart` or `above`.
    fn wipe(&mut self, area: IRect) {
        let width = area.width();
        let rows = self.colors.chunks_exact_mut(width * 4);
        for (row, written) in rows.zip(&self.written).take(area.height()) {
            written.for_each(0, width, |from, to, is_written| {
                if is_written {
                    row[from * 4..to * 4].fill(0.0);
                }
            });
        }
    }

    /// Paints one band on some pixels: colours, alpha of the group and blocks written. The mosaics and
    /// clips are for the next batch, if there may be one.
    #[allow(clippy::too_many_arguments)]
    fn paint(
        &mut self,
        chunks: &[Arc<Chunk>],
        area: IRect,
        (colors, group_alpha, written): (&mut [f32], &mut [f32], &mut [Blocks]),
        (next_mosaics, next_clips): (&mut [Mosaic], &mut [KeptRow]),
        paper: Option<(&mut [u8], bool)>,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<()> {
        self.reset_clips();
        let mut own_mosaics = std::mem::take(&mut self.mosaics);
        let mut spans = std::mem::take(&mut self.spans);
        let mut sums = std::mem::take(&mut self.sums);
        let mosaics = if next_mosaics.is_empty() {
            own_mosaics.iter_mut().for_each(Mosaic::clear);
            &mut own_mosaics[..]
        } else {
            next_mosaics
        };
        let mut rows = Rows {
            area,
            colors,
            group_alpha,
            spans: &mut spans,
            written,
            sums: &mut sums,
            mosaics,
            shade: std::mem::take(&mut self.shade),
            covers: std::mem::take(&mut self.covers),
            fine: std::mem::take(&mut self.fine),
            work: 0,
        };
        self.open.iter_mut().for_each(OpenRow::clear);
        self.open_count = 0;
        self.resume_clips(&mut rows);
        let result = self.items(chunks, &mut rows, budget, work);
        for ((y, open), next) in (area.y0..).zip(&mut self.open).zip(next_clips) {
            *next = rows.suspend(y, open, self.clips, self.last_clip);
        }
        self.enter_clip(NONE, None, NONE, area, &mut rows);
        self.work += std::mem::take(&mut rows.work);
        match paper {
            Some((rgb, is_white)) => rows.print(rgb, is_white),
            None => rows.finish(),
        }
        self.shade = std::mem::take(&mut rows.shade);
        self.covers = std::mem::take(&mut rows.covers);
        self.fine = std::mem::take(&mut rows.fine);
        self.spans = spans;
        self.sums = sums;
        self.mosaics = own_mosaics;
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
        rows.fine.start(chunks, rows.area, budget);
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
            let mut dots = ready.dots.band(band);
            for &i in ready.ids.band(band) {
                let part = &ready.parts[i as usize];
                let before = match dots.first() {
                    Some(dot) if dot.position() < part.item => {
                        dots.partition_point(|dot| dot.position() < part.item)
                    }
                    _ => 0,
                };
                self.dots(&dots[..before], (c, chunk), rows, work)?;
                dots = &dots[before..];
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
                let twin = clips.twins[c].get(part.twin as usize).copied();
                let twin = twin.filter(|id| *id != NONE);
                let id = match (twin, part.clip) {
                    (Some(id), _) => id,
                    (None, NONE) => NONE,
                    (None, clip) => clips.by_chunk[c][clip as usize],
                };
                let clip = match id {
                    NONE => None,
                    id => Some(self.clip(id, position, rows.area)?),
                };
                let traced = chunk.traced.get().and_then(|t| t[i as usize].as_ref());
                let traced = traced.filter(|_| twin.is_none());
                let mut paint = part.paint;
                if part.ink == INHERITED
                    && let Some(rgb) = chunk.inherited.get()
                {
                    paint.rgb = *rgb;
                }
                rows.fine.begin((c, i));
                // Something opaque that covers the whole inside of a clip may wait.
                let is_cover = (twin.is_some() || matches!(part.area, Area::Full))
                    && paint.mode == BlendMode::Normal
                    && paint.alpha >= 1.0
                    && part.ink >= INHERITED
                    && !is_rowed
                    && !rows.fine.is_on;
                if is_cover
                    && let Some(at) = clip
                    && self.live[at].is_apart
                    && self.live[at].is_within(area)
                {
                    if !self.live[at].is_empty() {
                        self.enter_clip(id, clip, position, area, rows);
                        let first = (area.y0 - rows.area.y0) as usize;
                        let open = &mut self.open[first..first + area.height()];
                        for (y, open) in (area.y0..).zip(open) {
                            if !self.live[at].row(y).is_empty() {
                                open.pending = Some(paint.rgb);
                            }
                        }
                    }
                } else if clip.is_none_or(|at| !self.live[at].is_empty()) {
                    self.enter_clip(id, clip, position, area, rows);
                    self.settle(area, rows);
                    let mut tints = std::mem::take(&mut self.tints);
                    let ink = chunk.inks.get(part.ink as usize);
                    let colors = ink.map(|ink| {
                        let clips = clips.groups[c][part.ink as usize].as_ref();
                        tints.colors(ink, clips, area, rows, budget, work)
                    });
                    rows.shade.clear();
                    let brush = Brush {
                        paint: &paint,
                        colors: colors.transpose()?,
                        is_rowed,
                    };
                    let shape = match twin {
                        // All that the clip has inside.
                        Some(_) => &Area::Full,
                        None => &part.area,
                    };
                    // If there is something else in the clip, they are put together when it is left.
                    let clip = clip
                        .filter(|at| !part.is_held || twin.is_some() || self.live[*at].is_apart);
                    if rows.fine.is_on {
                        self.note(ready, shape, clip, area, rows, budget)?;
                    }
                    let part = (shape, part.rect);
                    self.part(ready, part, traced, area, clip, &brush, rows, budget)?;
                    if let Some(Ink::Group(_)) = ink.map(|ink| &**ink) {
                        self.work += tints.clear(area);
                    }
                    self.tints = tints;
                }
                rows.fine.end();
                if id != NONE {
                    self.release(id, position);
                }
                self.work += std::mem::take(&mut rows.work) + area.height() as u64;
                if self.work + self.scanner.work >= WORK_STEP {
                    self.report(work)?;
                }
            }
            self.dots(dots, (c, chunk), rows, work)?;
        }
        Ok(())
    }

    /// Paints some dots of the chunk in the position `c`.
    fn dots(
        &mut self,
        mut dots: &[Dot],
        (c, chunk): (usize, &Chunk),
        rows: &mut Rows<'_>,
        work: &WorkMeter,
    ) -> NovaResult<()> {
        let clips = self.clips;
        let inherited = chunk.inherited.get();
        while let Some(first) = dots.first() {
            let count = dots.iter().take_while(|dot| dot.clip == first.clip).count();
            let (now, rest) = dots.split_at(count);
            dots = rest;
            let position = clips.first_item[c] + now[count - 1].position();
            let id = match first.clip() {
                NONE => NONE,
                clip => clips.by_chunk[c][clip as usize],
            };
            let clip = match id {
                NONE => None,
                id => Some(self.clip(id, clips.first_item[c] + first.position(), rows.area)?),
            };
            let is_hidden = clip.is_some_and(|at| self.live[at].is_empty());
            for dot in now.iter().filter(|_| !is_hidden) {
                let area = dot.rect().intersect(rows.area);
                if area.is_empty() {
                    continue;
                }
                self.enter_clip(id, clip, position, area, rows);
                self.settle(area, rows);
                let live = clip.map(|at| &self.live[at]);
                let paint = Paint {
                    rgb: *inherited.filter(|_| dot.inherits).unwrap_or(&dot.rgb),
                    alpha: dot.alpha,
                    mode: BlendMode::Normal,
                };
                rows.work += area.height() as u64;
                if rows.fine.is_on {
                    rows.fine.note_dot(dot, area);
                }
                let is_whole =
                    |clip: &ClipRows| dot.is_held && !clip.is_apart || clip.contains(area);
                if live.is_none_or(is_whole) {
                    rows.blend_dot(area, dot, &paint);
                    continue;
                }
                if let Some(clip) = live.filter(|clip| clip.is_hard) {
                    rows.blend_dot_through(area, dot, clip, &paint);
                    continue;
                }
                // What a soft clip lets through is not an area.
                rows.close(area, live);
                let brush = Brush {
                    paint: &paint,
                    colors: None,
                    is_rowed: false,
                };
                for y in area.y0..area.y1 {
                    self.row.clear();
                    for x in area.x0..area.x1 {
                        add_pixel(&mut self.row, x, dot.cover(x, y));
                    }
                    rows.blend_runs(y, &self.row, live, &brush);
                }
            }
            if id != NONE {
                self.release(id, position);
            }
            self.work += std::mem::take(&mut rows.work);
            if self.work + self.scanner.work >= WORK_STEP {
                self.report(work)?;
            }
        }
        Ok(())
    }

    /// Notes the edges of an item for the pixels that need them. `clip` is the one that is not in
    /// use as such.
    fn note(
        &mut self,
        ready: &Ready,
        shape: &Area,
        clip: Option<usize>,
        area: IRect,
        rows: &mut Rows<'_>,
        budget: &Budget,
    ) -> NovaResult<()> {
        let fine = &mut rows.fine;
        let row_work = &mut rows.work;
        fine.notes.iter_mut().for_each(Vec::clear);
        let area = area.intersect(fine.rect);
        if area.is_empty() {
            return Ok(());
        }
        // What is soft is not an area, and the shards already know what is outside of the rest.
        let clip = clip.map(|at| &self.live[at]);
        let clip = clip.filter(|clip| clip.is_hard && !clip.is_apart);
        let mut edges = std::mem::take(&mut fine.edges);
        edges.clear();
        let (edges_of_shape, index, rule) = match shape {
            Area::Edges {
                range, index, rule, ..
            } => (&ready.edges[range.clone()], index.as_ref(), *rule),
            Area::Picture {
                outline: Some((range, index)),
                ..
            } => {
                let edges = &ready.edges[range.clone()];
                (edges, index.as_ref(), FillRule::NonZero)
            }
            Area::Stamp(stamp, at) => {
                let mut sink = EdgeSink::new(&mut edges, Vec::new(), area, budget);
                sink.path(&stamp.path().verbs, stamp.matrix(*at))?;
                (&edges[..], None, FillRule::NonZero)
            }
            // Only the clip cuts the pixels.
            Area::Full | Area::Picture { .. } => {
                let all = [Run {
                    x0: area.x0,
                    x1: area.x1,
                    cover: 1.0,
                }];
                if clip.is_some() {
                    for y in area.y0..area.y1 {
                        *row_work += fine.note(y, &all, &[Points::MAX], clip);
                    }
                }
                (&edges[..], None, FillRule::NonZero)
            }
            Area::Pixels(_) | Area::Mask(_) => (&edges[..], None, FillRule::NonZero),
        };
        if !edges_of_shape.is_empty() {
            let note = |y: i32, runs: &[Run], points: &[Points]| {
                *row_work += fine.note(y, runs, points, clip);
            };
            self.scanner
                .scan_points(edges_of_shape, index, rule, area, note);
        }
        fine.edges = edges;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn part(
        &mut self,
        ready: &Ready,
        (shape, rect): (&Area, IRect),
        traced: Option<&Traced>,
        area: IRect,
        clip: Option<usize>,
        brush: &Brush<'_>,
        rows: &mut Rows<'_>,
        budget: &Budget,
    ) -> NovaResult<()> {
        let clip = clip.map(|at| &self.live[at]);
        let paint = brush.paint;
        let is_piece = matches!(
            shape,
            Area::Edges {
                is_simple: true,
                ..
            }
        ) && paint.mode == BlendMode::Normal
            && !brush.is_rowed
            && clip.is_none_or(|clip| clip.is_hard);
        // A non-stencil image is a quadrilateral with a varying ink. Keep
        // its edge samples so adjoining strips share the boundary pixel.
        let image_piece = matches!(shape, Area::Picture { picture, outline: Some(_) } if !picture.is_stencil)
            && paint.mode == BlendMode::Normal
            && clip.is_none_or(|c| c.is_hard);
        let mut polygon = |rows: &mut Rows<'_>,
                           edges: &[Edge],
                           index: Option<&BandIndex>,
                           rule,
                           ink: &Brush<'_>| {
            self.scanner
                .scan_points(edges, index, rule, area, |y, runs, points| {
                    for (run, points) in runs.iter().zip(points) {
                        let piece = Piece::new(run.cover, *points);
                        match clip {
                            None => rows.blend_part(y, *run, Some(piece), ink),
                            Some(clip) => through(std::slice::from_ref(run), clip, y, |part| {
                                let piece = Some(piece).filter(|_| part.cover == run.cover);
                                rows.blend_part(y, part, piece, ink);
                            }),
                        }
                    }
                });
        };
        if !is_piece && !image_piece {
            rows.close(area, clip);
        } else if let Area::Edges {
            range, index, rule, ..
        } = shape
        {
            polygon(
                rows,
                &ready.edges[range.clone()],
                index.as_ref(),
                *rule,
                brush,
            );
            return Ok(());
        }
        // The work must be the same as when scanning, down to the last unit, so that limits do not
        // depend on what there was time to trace. It is known for the whole item.
        if let Some(traced) = traced
            && self.rect.contains(traced.rect)
        {
            for y in area.y0..area.y1 {
                let runs = traced.row(y);
                if !runs.is_empty() {
                    rows.blend_runs(y, runs, clip, brush);
                }
            }
            if area.y0 == traced.rect.y0 {
                self.work += traced.work;
            }
            return Ok(());
        }
        match shape {
            Area::Edges {
                range, index, rule, ..
            } => {
                let edges = &ready.edges[range.clone()];
                self.scanner
                    .scan(edges, index.as_ref(), *rule, area, |y, runs| {
                        rows.blend_runs(y, runs, clip, brush);
                    });
            }
            Area::Stamp(stamp, at) => {
                let Some(flat) = stamp.flat(budget) else {
                    return Ok(()); // it would not be here
                };
                if area.y0 == rect.y0 {
                    self.work += flat.len() as u64;
                }
                let is_plain = paint.mode == BlendMode::Normal && brush.colors.is_none();
                flat.scan(*at, area, &mut self.cells, |y, row| {
                    let row_area = IRect {
                        y0: y,
                        y1: y + 1,
                        ..area
                    };
                    if is_plain && clip.is_none_or(|clip| clip.contains(row_area)) {
                        return rows.blend_row(y, area.x0, row, paint);
                    }
                    self.row.clear();
                    for (x, cover) in (area.x0..).zip(row) {
                        add_pixel(&mut self.row, x, *cover);
                    }
                    rows.blend_runs(y, &self.row, clip, brush);
                });
            }
            Area::Full => {
                let all = [Run {
                    x0: area.x0,
                    x1: area.x1,
                    cover: 1.0,
                }];
                for y in area.y0..area.y1 {
                    rows.blend_runs(y, &all, clip, brush);
                }
            }
            Area::Pixels(_) | Area::Mask(_) => {
                let (alpha, rect) = match shape {
                    Area::Mask(mask) => (&mask.alpha[..], mask.rect),
                    Area::Pixels(alpha) => (&alpha[..], rect),
                    _ => return Ok(()),
                };
                for y in area.y0..area.y1 {
                    let start = (y - rect.y0) as usize * rect.width();
                    let row = &alpha[start..start + rect.width()];
                    self.row.clear();
                    for x in area.x0..area.x1 {
                        add_pixel(&mut self.row, x, row[(x - rect.x0) as usize]);
                    }
                    rows.blend_runs(y, &self.row, clip, brush);
                }
            }
            Area::Picture { picture, .. }
                if picture.is_opaque_rect()
                    && paint.alpha >= 1.0
                    && paint.mode == BlendMode::Normal
                    && clip.is_none_or(|clip| clip.contains(area)) =>
            {
                let pitch = rows.area.width();
                let out = rows.opaque_rect(area);
                picture.render_opaque(area, &mut self.scratch, out, pitch)?;
            }
            Area::Picture { picture, outline } => {
                let mut pixels = std::mem::take(&mut self.pixels);
                pixels.resize(area.area() * 4, 0.0);
                picture.render(area, &mut self.scratch, &mut pixels)?;
                let stencil = &mut self.row;
                let own = Brush {
                    paint,
                    colors: Some(Colors::Pixels {
                        pixels: &pixels,
                        area,
                        written: None,
                        is_opaque: picture.is_opaque,
                    }),
                    is_rowed: false,
                };
                if image_piece && let Some((range, index)) = outline {
                    polygon(
                        rows,
                        &ready.edges[range.clone()],
                        index.as_ref(),
                        FillRule::NonZero,
                        &own,
                    );
                    self.pixels = pixels;
                    return Ok(());
                }
                let mut blend = |y: i32, runs: &[Run]| {
                    if !picture.is_stencil {
                        return rows.blend_runs(y, runs, clip, &own);
                    }
                    let start = (y - area.y0) as usize * area.width() * 4;
                    let row = &pixels[start..start + area.width() * 4];
                    let from = |x: i32| (x - area.x0) as usize * 4;
                    stencil.clear();
                    for run in runs {
                        let colors = row[from(run.x0)..from(run.x1)].chunks_exact(4);
                        for (x, px) in (run.x0..).zip(colors) {
                            add_pixel(stencil, x, px[3] * run.cover);
                        }
                    }
                    rows.blend_runs(y, stencil, clip, brush);
                };
                match outline {
                    None => {
                        let all = [Run {
                            x0: area.x0,
                            x1: area.x1,
                            cover: 1.0,
                        }];
                        (area.y0..area.y1).for_each(|y| blend(y, &all));
                    }
                    Some((range, index)) => {
                        let edges = &ready.edges[range.clone()];
                        let rule = FillRule::NonZero;
                        self.scanner
                            .scan(edges, index.as_ref(), rule, area, |y, runs| blend(y, runs));
                    }
                }
                self.pixels = pixels;
            }
        }
        Ok(())
    }

    // ---- Clips --------------------------------------------------------------------------------

    /// Gets ready to paint in the rows of `area` through a clip, whose rows are at `at` in `live`.
    /// What is inside and outside of the one in use is put together, unless both are inside of it.
    #[inline]
    fn enter_clip(
        &mut self,
        id: u32,
        at: Option<usize>,
        item: u32,
        area: IRect,
        rows: &mut Rows<'_>,
    ) {
        let is_apart = at.is_some_and(|at| self.live[at].is_apart);
        if is_apart || self.open_count > 0 {
            self.change_clip(if is_apart { id } else { NONE }, at, item, area, rows);
        }
    }

    /// Paints what waits in the rows of `area`, because something else is about to use them.
    #[inline]
    fn settle(&mut self, area: IRect, rows: &mut Rows<'_>) {
        if self.open_count > 0 {
            for y in area.y0..area.y1 {
                rows.settle(y, &mut self.open[(y - rows.area.y0) as usize]);
            }
        }
    }

    fn change_clip(
        &mut self,
        id: u32,
        at: Option<usize>,
        item: u32,
        area: IRect,
        rows: &mut Rows<'_>,
    ) {
        let clip = at.map(|at| &self.live[at]);
        // Clips to enter before this one, from the last one, where `inside` is the last one in use.
        // It is nearly always the same in all the rows.
        let path = &mut self.path;
        let mut inside = None;
        for y in area.y0..area.y1 {
            let open = &mut self.open[(y - rows.area.y0) as usize];
            let after = clip.map_or(&[][..], |clip| clip.row(y));
            let mut last = open.id();
            if last == id || (clip.is_some() && after.is_empty()) {
                continue;
            }
            // Fast path: when entering an immediate unique child whose runs on this row are
            // identical to its parent and the parent has no remaining items, advance the open
            // level's id in place without copying runs or growing the level stack.
            if id != NONE
                && last != NONE
                && self.clips.nodes[id as usize].outer == last
                && self.clips.nodes[last as usize].entered_inside == 1
                && self.clips.nodes[last as usize].children <= 1
                && self.clips.nodes[last as usize].last_direct < item
                && let Some(top) = open.levels.last_mut()
                && (self.clips.nodes[id as usize].parent == last
                    && clip.is_some_and(|clip| clip.is_as_parent(y))
                    || &open.runs[top.runs..] == after)
            {
                top.id = id;
                continue;
            }
            rows.settle(y, open);
            self.open_count -= usize::from(last != NONE);
            while last != NONE && !self.clips.descends(id, last) {
                rows.leave(y, open);
                last = open.id();
            }
            if id != NONE && last != id {
                if inside != Some(last) {
                    inside = Some(last);
                    path.clear();
                    let mut at = self.clips.nodes[id as usize].outer;
                    while at != NONE && at != last {
                        let used = &self.clips.nodes[at as usize];
                        if used.is_held {
                            path.push(at);
                        }
                        at = used.outer;
                    }
                }
                open.summarize(MAX_OPEN);
                for &id in path.iter().rev() {
                    let at = self.slots[id as usize];
                    if at != NONE {
                        rows.enter(y, open, id, &self.live[at as usize]);
                    }
                }
                if let Some(clip) = clip {
                    rows.enter(y, open, id, clip);
                }
            }
            self.open_count += usize::from(id != NONE);
        }
    }

    /// Goes on in some rows with the clips that the previous batch left there.
    fn resume_clips(&mut self, rows: &mut Rows<'_>) {
        let first = (rows.area.y0 - self.rect.y0) as usize;
        let kept = self.kept.iter().skip(first).take(rows.area.height());
        for ((y, open), kept) in (rows.area.y0..).zip(&mut self.open).zip(kept) {
            let Some(kept) = kept else {
                continue;
            };
            open.clone_from(&kept.open);
            let mut last = NONE;
            let is_known = open
                .levels
                .iter_mut()
                .zip(&kept.nodes)
                .all(|(level, node)| {
                    let id = self.clips.known.get(&address(node)).copied();
                    level.id = id.unwrap_or(NONE);
                    let is_inside = last == NONE || self.clips.descends(level.id, last);
                    last = level.id;
                    last != NONE && is_inside
                });
            if is_known {
                rows.resume(y, kept);
                self.open_count += 1;
            } else {
                // The surface already has it put together.
                open.clear();
            }
        }
    }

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
            let Used {
                ref node,
                parent,
                is_fine,
                is_apart,
                ..
            } = nodes[id as usize];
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
            // The intersection with an empty parent is empty for the
            // entire band. Let the node reset its row storage as usual.
            let visible = if above.is_some_and(ClipRows::is_empty) {
                IRect::EMPTY
            } else {
                area
            };
            node.rows(above, is_fine, visible, &mut self.scanner, &mut rows);
            rows.is_apart = is_apart;
            self.clip_bytes += rows.capacity() - before;
            self.live[to] = rows;
            self.owner[to] = id;
            self.slots[id as usize] = to as u32;
            if parent != NONE {
                let waiting = &mut self.waiting[parent as usize];
                *waiting = waiting.saturating_sub(1);
                if !nodes[parent as usize].is_held {
                    self.release_one(parent, item);
                }
            }
            last = to;
        }
        Ok(last)
    }

    /// Reuses the rows of a clip, and those of the ones around it, if nothing after `item` needs
    /// them.
    fn release(&mut self, id: u32, item: u32) {
        let mut at = id;
        while at != NONE && self.release_one(at, item) {
            at = self.clips.nodes[at as usize].outer;
        }
    }

    fn release_one(&mut self, id: u32, item: u32) -> bool {
        let at = self.slots[id as usize];
        let used = &self.clips.nodes[id as usize];
        let done = used.last <= item && (id != self.last_clip || item == NONE);
        if at == NONE || self.waiting[id as usize] != 0 || !done {
            return false;
        }
        self.slots[id as usize] = NONE;
        self.owner[at as usize] = NONE;
        self.free.push(at);
        true
    }
}

impl Rows<'_> {
    /// Puts the spans below the pixels.
    fn finish(&mut self) {
        for row in 0..self.spans.len() {
            let mut spans = std::mem::take(&mut self.spans[row]);
            for s in spans.drain(..) {
                self.put_below(row, s.x0, s.x1, s.rgb);
            }
            self.spans[row] = spans;
        }
    }

    /// Writes the band over white paper with 8 bits per component, and empties it. If the paper
    /// `is_white` already, what is not painted stays as it is.
    fn print(&mut self, rgb: &mut [u8], is_white: bool) {
        let width = self.area.width();
        let column = |x: i32| (x - self.area.x0) as usize;
        for (row, out) in rgb.chunks_exact_mut(width * 3).enumerate() {
            let written = &mut self.written[row];
            let colors = &mut self.colors[row * width * 4..(row + 1) * width * 4];
            let mut part = |x0: i32, x1: i32, below: [f32; 3]| {
                written.for_each(column(x0), column(x1), |from, to, is_written| {
                    let out = &mut out[from * 3..to * 3];
                    match is_written {
                        true => {
                            let c = &mut colors[from * 4..to * 4];
                            print_over(out, c, below);
                            c.fill(0.0);
                        }
                        false if is_white && below == [1.0; 3] => {}
                        false => fill_paper(out, below),
                    }
                });
            };
            let mut x = self.area.x0;
            for s in &self.spans[row] {
                part(x, s.x0, [1.0; 3]);
                part(s.x0, s.x1, s.rgb);
                x = s.x1;
            }
            part(x, self.area.x1, [1.0; 3]);
            self.spans[row].clear();
        }
    }
}

/// Composites a colour in normal mode over a pixel with straight alpha.
#[inline(always)]
fn blend_pixel(px: &mut [f32], rgb: [f32; 3], a: f32) {
    let [r, g, b] = rgb;
    let below = px[3];
    if below <= 0.0 || a >= 1.0 {
        px.copy_from_slice(&[r, g, b, a.min(1.0)]);
        return;
    }
    let alpha = a + below * (1.0 - a);
    let share = a / alpha;
    for (out, c) in px.iter_mut().zip(rgb) {
        *out += (c - *out) * share;
    }
    px[3] = alpha;
}

/// The same as [`blend_pixel`] for each of some pixels.
fn blend_pixels(colors: &mut [f32], rgb: [f32; 3], a: f32) {
    // What it gives over opaque pixels, which are nearly all of those of a page.
    let alpha = a + (1.0 - a);
    let share = a / alpha;
    let [r, g, b] = rgb;
    let to = [r, g, b, 1.0, r, g, b, 1.0, r, g, b, 1.0, r, g, b, 1.0];
    let mut blocks = colors.chunks_exact_mut(16);
    for block in &mut blocks {
        if a < 1.0 && [block[3], block[7], block[11], block[15]] == [1.0; 4] {
            for (out, c) in block.iter_mut().zip(to) {
                *out += (c - *out) * share;
            }
            for px in block.chunks_exact_mut(4) {
                px[3] = alpha;
            }
        } else {
            for px in block.chunks_exact_mut(4) {
                blend_pixel(px, rgb, a);
            }
        }
    }
    for px in blocks.into_remainder().chunks_exact_mut(4) {
        blend_pixel(px, rgb, a);
    }
}

/// Turns a pixel accumulated by a non-isolated group into the result of the group: `alpha` and the
/// colour without the backdrop `from` (§11.4.3).
fn take_out_backdrop(px: &mut [f32], alpha: f32, from: &[f32]) {
    if alpha <= 0.0 {
        return px.fill(0.0);
    }
    if alpha < 1.0 && from[3] > 0.0 {
        let rgb = |px: &[f32]| [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])];
        let color = remove_group_backdrop(rgb(px), f64::from(alpha), rgb(from), f64::from(from[3]));
        for (out, c) in px.iter_mut().zip(color) {
            *out = c as f32;
        }
    }
    px[3] = alpha;
}

/// Component with 8 bits.
#[inline(always)]
fn level(v: f32) -> u8 {
    (v * 255.0 + 0.5) as u8
}

/// Fills some pixels of a row of paper.
fn fill_paper(out: &mut [u8], rgb: [f32; 3]) {
    let [r, g, b] = rgb.map(level);
    if r == g && g == b {
        return out.fill(r);
    }
    out.chunks_exact_mut(3)
        .for_each(|o| o.copy_from_slice(&[r, g, b]));
}

/// Writes in a row of paper some pixels painted over an opaque colour.
fn print_over(out: &mut [u8], colors: &[f32], below: [f32; 3]) {
    let [r, g, b] = below;
    // Without branches, so that several pixels can be computed at a time.
    for (out, px) in out.chunks_exact_mut(3).zip(colors.chunks_exact(4)) {
        let a = px[3];
        out[0] = level(r + (px[0] - r) * a);
        out[1] = level(g + (px[1] - g) * a);
        out[2] = level(b + (px[2] - b) * a);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mosaic;
    use crate::paper::Paper;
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

        /// Triangles, boxes, curves and shapes that cross themselves; many boxes are large or tiny.
        fn path(&mut self) -> Path {
            let mut path = Path::new();
            match self.below(5) {
                0 => {
                    let p = self.point();
                    let round = |v: f64| if v > 40.0 { v } else { v.round() };
                    let (w, h) = (self.unit() * 140.0, self.unit() * 140.0);
                    path.push_rect(round(p.x), round(p.y), round(w), round(h));
                }
                1 => path.push_rect(-50.0, -50.0, 300.0, 300.0),
                // Some that touch very few pixels.
                4 => {
                    for _ in 0..1 + self.below(2) {
                        let p = self.point();
                        let (w, h) = (self.unit() * 1.5, self.unit() * 1.5);
                        path.push_rect(p.x, p.y, w, h);
                    }
                }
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
    ///
    /// They are not the same where the edges of several items or clips meet, because only `later`
    /// knows how they lie inside of the pixel. Returns whether that happens in each pixel.
    fn paint_both(
        random: &mut Random,
        count: usize,
        now: &mut Layer,
        later: &mut Layer,
    ) -> Vec<bool> {
        let mut edges = vec![0; RECT.area()];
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
            for (i, edges) in edges.iter_mut().enumerate() {
                let x = RECT.x0 + (i % RECT.width()) as i32;
                let y = RECT.y0 + (i / RECT.width()) as i32;
                let inside = clip_mask.as_ref().map_or(1.0, |mask| mask.get(x, y));
                let is_partial = |cover: f32| cover > 0.0 && cover < 1.0;
                // The colours at both sides of an edge below are not known apart `now`.
                let is_blind = is_curved(paint.mode) && *edges > 0;
                *edges += 2 * usize::from(is_blind && coverage.get(x, y) > 0.0);
                *edges += usize::from(is_partial(coverage.get(x, y)));
                *edges += 2 * usize::from(is_partial(inside));
            }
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
        edges.into_iter().map(|count| count > 1).collect()
    }

    fn assert_close(now: &[f32], later: &[f32], except: &[bool], scene: u64) {
        assert_eq!(now.len(), later.len());
        for (i, (a, b)) in now.iter().zip(later).enumerate() {
            assert!(
                (a - b).abs() < 2e-5 || except.get(i / 4) == Some(&true),
                "scene {scene}, value {i}: {a} now and {b} later"
            );
        }
    }

    #[test]
    fn only_opposite_traversals_cancel() {
        let a = Edge {
            x0: 1.0,
            y0: 0.0,
            x1: 2.0,
            y1: 10.0,
            dir: 1,
        };
        let b = Edge { x0: 2.0, ..a };
        let mut edges = [a, b, a, Edge { dir: -1, ..a }];
        let kept = cancel_retraced(&mut edges);
        assert_eq!(&edges[..kept], &[a, b]);
    }

    #[test]
    fn ordered_bands_keep_their_storage_and_empty_gaps() {
        let items = vec![-3, -3, 0, 0, 1];
        let storage = items.as_ptr();
        let bands = Bands::new(items, |&i| [i, i]);
        assert_eq!(bands.all.as_ptr(), storage);
        assert_eq!(bands.band(-3), &[-3, -3]);
        assert_eq!(bands.band(-2), &[]);
        assert_eq!(bands.band(0), &[0, 0]);
        assert_eq!(bands.band(1), &[1]);
        assert_eq!(bands.band(2), &[]);
        let split = Bands::new(vec![2, 0, 1], |&i| [i, i + 1]);
        assert_eq!(split.band(2), &[2, 1]);
    }

    #[test]
    fn runs_of_pixels_are_blended_like_each_of_them() {
        let mut random = Random(9);
        for count in 0..40 {
            for a in [0.0, 1e-7, 0.3, 0.999_999_9, 1.0] {
                let mut together: Vec<f32> = Vec::new();
                for _ in 0..count {
                    // Most are opaque, and there are some empty ones.
                    let alpha = match random.below(12) {
                        0 => 0.0,
                        1 => random.unit() as f32,
                        _ => 1.0,
                    };
                    together.extend([(); 3].map(|()| random.unit() as f32));
                    together.push(alpha);
                }
                let mut apart = together.clone();
                let rgb = [0.1, 0.77, 1.0];
                blend_pixels(&mut together, rgb, a);
                for px in apart.chunks_exact_mut(4) {
                    blend_pixel(px, rgb, a);
                }
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&together), bits(&apart), "{count} pixels, {a}");
            }
        }
    }

    fn plain(rgb: [f32; 3]) -> Paint {
        Paint {
            rgb,
            alpha: 1.0,
            mode: BlendMode::Normal,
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
        let mut most_known = 0;
        for scene in 1..=60u64 {
            let count = [3, 30, 200][scene as usize % 3];
            let mut random = Random(scene.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut now = Layer::isolated(RECT, &budget).unwrap();
            let mut later = Layer::isolated(RECT, &budget).unwrap();
            let except = paint_both(&mut random, count, &mut now, &mut later);
            let known = except.iter().filter(|e| !**e).count();
            most_known = most_known.max(known);

            // A group inside, which starts with what is below or with nothing.
            let kind = GroupKind {
                isolated: scene % 2 == 0,
                knockout: false,
            };
            let mut group_now = now.nested(RECT, kind, &budget).unwrap();
            let mut group_later = later.nested(RECT, kind, &budget).unwrap();
            let more = paint_both(&mut random, count, &mut group_now, &mut group_later);
            // What was below shows through a group that is not isolated.
            let both: Vec<bool> = except.iter().zip(more).map(|(a, b)| *a || b).collect();
            let (now, later) = (premultiplied(now), premultiplied(later));
            assert_close(&now, &later, &except, scene);
            let (now, later) = (premultiplied(group_now), premultiplied(group_later));
            assert_close(&now, &later, &both, scene);
        }
        assert!(most_known > RECT.area() / 2, "{most_known}");
    }

    #[test]
    fn long_chains_of_clips_show_nothing_of_what_is_covered() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let origin = [Point::new(0.0, 0.0)];
        let paint = |rgb, alpha| Paint {
            rgb,
            alpha,
            mode: BlendMode::Normal,
        };
        // Whether something is painted below, and items painted between two flushes.
        for (has_paper, period) in [(true, 1000), (false, 1000), (true, 120), (false, 7)] {
            let mut layer = Layer::isolated(RECT, &budget).unwrap();
            let everything = Clip::rect(RECT);
            if has_paper {
                let batch = layer.batch().unwrap();
                batch.window(&everything, RECT, paint([0.0, 0.0, 1.0], 1.0));
            }
            // Always the same outline, with sides at different angles.
            let mut path = Path::new();
            path.move_to(10.3, 12.1);
            path.line_to(70.8, 20.4);
            path.line_to(41.5, 77.7);
            path.close();
            let rule = Winding::Fill(FillRule::NonZero);
            let shape = || Shape::new(&path, &origin, rule, RECT, &budget).unwrap();
            let mut clip = everything.clone();
            for i in 0..=400 {
                clip = clip.intersect(shape());
                // Red ones, and a green one at the end with some transparency.
                let last = paint([0.0, 1.0, 0.0], 0.5);
                let paint = if i < 400 {
                    paint([1.0, 0.0, 0.0], 1.0)
                } else {
                    last
                };
                layer.batch().unwrap().window(&clip, clip.bounds, paint);
                if i % period == period - 1 {
                    layer.flush(&budget, &work).unwrap();
                }
            }
            layer.flush(&budget, &work).unwrap();
            let once = rasterize_mask(&path, &origin, rule, RECT, &budget).unwrap();
            let found = premultiplied(layer);
            let width = RECT.width();
            for (i, px) in found.chunks_exact(4).enumerate() {
                let (x, y) = ((i % width) as i32, (i / width) as i32);
                let cover = once.get(RECT.x0 + x, RECT.y0 + y);
                let below = if has_paper { 1.0 - cover } else { 0.0 };
                let expected = [cover * 0.5, cover * 0.5, below, cover + below];
                let is_close = px.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-5);
                assert!(is_close, "({x},{y}): {px:?} != {expected:?}, {period}");
            }
        }
    }

    /// A shape with sides at several angles, so that all its rows have partial pixels.
    fn slanted(shrink: f64) -> Shape {
        let mut path = Path::new();
        path.move_to(10.3 + shrink, 12.1 + shrink);
        path.line_to(70.8 - shrink, 20.4 + shrink);
        path.line_to(41.5, 77.7 - shrink);
        path.close();
        let rule = Winding::Fill(FillRule::NonZero);
        let origin = [Point::new(0.0, 0.0)];
        Shape::new(&path, &origin, rule, RECT, &Budget::default()).unwrap()
    }

    #[test]
    fn clips_nested_up_to_any_level_can_be_used_again() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let everything = Clip::rect(RECT);
        // All of them have the same area, so they can be entered without leaving the previous one,
        // but only if nothing else is painted in that one. What is inside is composited apart.
        for levels in 1..=10usize {
            for returns in [false, true] {
                let mut layer = Layer::isolated(RECT, &budget).unwrap();
                let mut expected = [0.0f32; 4];
                let mut clips = vec![everything.clone()];
                let mut random = Random(levels as u64 * 77 + 5);
                let mut draw = |layer: &mut Layer, clip: &Clip, is_opaque: bool| {
                    let rgb = [0; 3].map(|_| random.unit() as f32);
                    let alpha = if is_opaque { 1.0 } else { 0.5 };
                    let mode = BlendMode::Normal;
                    let paint = Paint { rgb, alpha, mode };
                    layer.batch().unwrap().window(clip, clip.bounds, paint);
                    for (e, c) in expected.iter_mut().zip([rgb[0], rgb[1], rgb[2], 1.0]) {
                        *e = *e * (1.0 - alpha) + c * alpha;
                    }
                };
                for i in 0..levels {
                    let next = clips[i].intersect(slanted(0.0));
                    // Most of the opaque ones are never seen.
                    draw(&mut layer, &next, i % 3 != 2);
                    clips.push(next);
                }
                if returns {
                    for clip in clips[1..].iter().rev() {
                        draw(&mut layer, clip, false);
                    }
                }
                layer.flush(&budget, &work).unwrap();
                let cover = clips[1].node.as_ref().unwrap();
                let cover = cover.mask(&budget, &work).unwrap().unwrap();
                let found = premultiplied(layer);
                for (i, px) in found.chunks_exact(4).enumerate() {
                    let (x, y) = ((i % RECT.width()) as i32, (i / RECT.width()) as i32);
                    let a = cover.get(RECT.x0 + x, RECT.y0 + y);
                    let is_close = px
                        .iter()
                        .zip(expected)
                        .all(|(p, e)| (p - e * a).abs() < 1e-4);
                    assert!(
                        is_close,
                        "{levels} {returns} ({x},{y}): {px:?} {expected:?} {a}"
                    );
                }
            }
        }
    }

    #[test]
    fn hidden_covers_are_as_if_they_had_been_painted() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        // With a batch for each item nothing waits for the next one.
        let paint = |period: usize| {
            let mut layer = Layer::isolated(RECT, &budget).unwrap();
            let mut clip = Clip::rect(RECT);
            for i in 0..60usize {
                clip = clip.intersect(slanted(i as f64 * 0.11));
                let batch = layer.batch().unwrap();
                batch.window(&clip, clip.bounds, plain([(i % 2) as f32, 0.3, 0.7]));
                match i % 5 {
                    // Something that is not the whole of the clip, a dot, and a translucent cover.
                    0 => {
                        let path = rect_path(30.2, 25.0, 9.1, 20.4);
                        fill(batch, &path, Matrix::IDENTITY, &clip, [0.1, 0.9, 0.0]);
                    }
                    1 => {
                        let path = rect_path(40.2, 30.1, 0.5, 0.6);
                        fill(batch, &path, Matrix::IDENTITY, &clip, [0.0, 0.0, 0.0]);
                    }
                    2 => batch.window(
                        &clip,
                        clip.bounds,
                        Paint {
                            alpha: 0.25,
                            ..plain([1.0; 3])
                        },
                    ),
                    _ => {}
                }
                if i % period == period - 1 {
                    layer.flush(&budget, &work).unwrap();
                }
            }
            layer.flush(&budget, &work).unwrap();
            premultiplied(layer)
        };
        let together = paint(1000);
        assert!(together.iter().any(|v| *v > 0.0));
        for period in [1, 7] {
            assert_close(&together, &paint(period), &[], 0);
        }
    }

    #[test]
    fn clips_of_finished_batches_are_released() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let mut layer = Layer::isolated(RECT, &budget).unwrap();
        let mut clip = Clip::rect(RECT);
        let mut nodes = Vec::new();
        for i in 0..500 {
            // It leaves more and more rows, where nothing else is painted.
            clip = clip.intersect(slanted(f64::from(i) * 0.03));
            nodes.push(Arc::downgrade(clip.node.as_ref().unwrap()));
            layer
                .batch()
                .unwrap()
                .window(&clip, clip.bounds, plain([0.5; 3]));
            if i % 50 == 49 {
                layer.flush(&budget, &work).unwrap();
                let live = nodes.iter().filter(|node| node.strong_count() > 0).count();
                assert_eq!(live, 1, "after {i}");
                assert!(clip.node.as_ref().unwrap().parent().is_none());
            }
        }
    }

    #[test]
    fn batches_with_many_bytes_of_clips_are_full() {
        let mut batch = Batch::default();
        let mut clip = Clip::rect(RECT);
        let mut count = 0usize;
        while !batch.is_full() {
            clip = clip.intersect(slanted(0.0));
            batch.window(&clip, clip.bounds, plain([0.5; 3]));
            count += 1;
        }
        let bytes = clip.node.as_ref().unwrap().byte_size();
        assert!(batch.size.items < MAX_ITEMS);
        // Each one is counted once, wherever the chunks are cut.
        let counted = count - DEEP_CLIP as usize;
        assert!(counted.abs_diff(MAX_WAITING_CLIPS / bytes) <= 1 + count / 100);
        // The same clip takes nothing else, nor do those that are not in a long chain.
        let before = batch.size.clip_bytes;
        batch.window(&clip, clip.bounds, plain([0.5; 3]));
        for _ in 0..10 {
            let clip = Clip::rect(RECT).intersect(slanted(0.0));
            batch.window(&clip, clip.bounds, plain([0.5; 3]));
        }
        assert_eq!(batch.size.clip_bytes, before);
    }

    #[test]
    fn short_lines_are_like_their_strokes() {
        let (budget, origin) = (Budget::default(), [Point::new(0.0, 0.0)]);
        let style = StrokeStyle {
            line_width: 0.45,
            line_cap: LineCap::Round,
            ..StrokeStyle::default()
        };
        let mut random = Random(99);
        for i in 0..300 {
            let p = Point::new(10.0 + random.unit() * 9.0, 10.0 + random.unit() * 9.0);
            let (sin, cos) = (random.unit() * 7.0).sin_cos();
            let length = random.unit() * 0.03;
            let mut path = Path::new();
            path.move_to(p.x, p.y);
            path.line_to(p.x + cos * length, p.y + sin * length);
            // Reflections turn the other way round.
            let scale = if i % 2 == 0 { 0.9 } else { -0.9 };
            let m = Matrix::new(
                scale,
                0.0,
                0.0,
                0.9,
                if i % 2 == 0 { 0.0 } else { 40.0 },
                0.0,
            );
            let (outline, count) = small_line(&path.verbs, &style, m).unwrap();
            let speck = Specks::default().fill(&outline[..count], Matrix::IDENTITY, RECT);
            let Some(speck) = speck else {
                continue; // it touches more pixels
            };
            let mut stroked = Path::new();
            stroke(
                &path.verbs,
                &style,
                m,
                RECT.to_rect(),
                &budget,
                &mut Scratch::default(),
                &mut stroked,
                None,
            )
            .unwrap();
            let rule = Winding::Fill(FillRule::NonZero);
            let mask = rasterize_mask(&stroked, &origin, rule, RECT, &budget).unwrap();
            for y in speck.rect.y0..speck.rect.y1 {
                for x in speck.rect.x0..speck.rect.x1 {
                    let at = (y - speck.rect.y0) as usize * speck.rect.width();
                    let found = speck.cover[at + (x - speck.rect.x0) as usize];
                    let error = (found - mask.get(x, y)).abs();
                    assert!(error < 0.02, "{error} at {x} {y} in {i}");
                }
            }
        }
        // Nothing is said of longer ones, nor of those with other ends or dashes.
        let line = |x| {
            [
                PathVerb::MoveTo(origin[0]),
                PathVerb::LineTo(Point::new(x, 0.0)),
            ]
        };
        assert!(small_line(&line(0.5), &style, Matrix::IDENTITY).is_none());
        assert!(small_line(&line(f64::NAN), &style, Matrix::IDENTITY).is_none());
        let butt = StrokeStyle {
            line_cap: LineCap::Butt,
            ..style.clone()
        };
        assert!(small_line(&line(0.01), &butt, Matrix::IDENTITY).is_none());
    }

    #[test]
    fn dots_take_a_line_of_the_caches() {
        assert!(size_of::<Dot>() <= 64);
    }

    #[test]
    fn clips_go_on_in_the_next_batch() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let origin = [Point::new(0.0, 0.0)];
        let rule = Winding::Fill(FillRule::EvenOdd);
        for scene in 1..=40u64 {
            // Items after which what is waiting is painted, on a page or on a group.
            let paint = |period: usize, in_group: bool| {
                let mut random = Random(scene.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut layer = Layer::isolated(RECT, &budget).unwrap();
                if in_group {
                    let everything = Clip::rect(RECT);
                    let batch = layer.batch().unwrap();
                    batch.window(&everything, RECT, plain([0.2, 0.9, 0.4]));
                    layer.flush(&budget, &work).unwrap();
                    let kind = GroupKind {
                        isolated: false,
                        knockout: false,
                    };
                    layer = layer.nested(RECT, kind, &budget).unwrap();
                }
                // Clips are saved and restored, as `q` and `Q` do.
                let mut saved = vec![Clip::rect(RECT)];
                // Something has to be painted in the clips with the area of an item. Otherwise they
                // only matter if it is the last one of its batch, and then the pixels that the clip
                // around it cuts too are a little more exact.
                let mut is_twin = false;
                for i in 0..120 {
                    let clip = saved[saved.len() - 1].clone();
                    let path = random.path();
                    let mut paint = random.paint();
                    if is_curved(paint.mode) {
                        // What is below is only known by parts if it is in the same batch.
                        paint.mode = BlendMode::Exclusion;
                    }
                    let shape = Shape::new(&path, &origin, rule, clip.bounds, &budget).unwrap();
                    let batch = layer.batch().unwrap();
                    let verbs = Cow::Borrowed(&path.verbs[..]);
                    let m = Matrix::IDENTITY;
                    match random.below(8) {
                        _ if std::mem::take(&mut is_twin) => {
                            batch.window(&clip, clip.bounds, paint);
                        }
                        0 | 1 if saved.len() > 1 => {
                            saved.pop();
                        }
                        2 if saved.len() < 12 => saved.push(clip.intersect(shape)),
                        3 if saved.len() < 12 && !clip.bounds.is_empty() => {
                            let next = clip.intersect(shape);
                            let rule = FillRule::EvenOdd;
                            batch.with_twin(next.node.as_ref(), |batch| {
                                batch.fill(verbs, m, rule, &clip, clip.bounds, paint);
                            });
                            is_twin = !next.bounds.is_empty();
                            saved.push(next);
                        }
                        4 => batch.window(&clip, clip.bounds, paint),
                        _ if clip.bounds.is_empty() => {}
                        _ => batch.fill(verbs, m, FillRule::NonZero, &clip, clip.bounds, paint),
                    }
                    if i % period == period - 1 {
                        layer.flush(&budget, &work).unwrap();
                    }
                }
                layer.flush(&budget, &work).unwrap();
                premultiplied(layer)
            };
            for in_group in [false, true] {
                let together = paint(1000, in_group);
                for period in [1, 2, 13] {
                    let apart = paint(period, in_group);
                    assert_close(&together, &apart, &[], scene);
                }
            }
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
            let paper = |white| Paper::made(RECT.width(), RECT.height(), white);
            let white = random.below(RECT.area() * 6).min(RECT.area() * 3);
            let (direct, painted) = (
                direct.print(paper(white), &budget, &work).unwrap(),
                painted.print(paper(0), &budget, &work).unwrap(),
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

    /// Fills a path with an opaque colour through a clip.
    fn fill(batch: &mut Batch, path: &Path, m: Matrix, clip: &Clip, rgb: [f32; 3]) {
        let verbs = Cow::Borrowed(&path.verbs[..]);
        batch.fill(verbs, m, FillRule::NonZero, clip, clip.bounds, plain(rgb));
    }

    fn rect_path(x: f64, y: f64, width: f64, height: f64) -> Path {
        let mut path = Path::new();
        path.push_rect(x, y, width, height);
        path
    }

    #[test]
    fn tiles_of_any_colour_leave_no_seams() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let turned = Matrix::new(0.8, 0.6, -0.6, 0.8, 30.3, 5.1);
        let everything = Clip::rect(RECT);
        let size = 7.3;
        // Painted together and in several times.
        for period in [1000, 5] {
            let mut layer = Layer::isolated(RECT, &budget).unwrap();
            let batch = layer.batch().unwrap();
            // Green must not be seen.
            batch.window(&everything, RECT, plain([0.0, 1.0, 0.0]));
            let count = (30.0 / size) as i32;
            for i in 0..count * count {
                let (x, y) = (i % count, i / count);
                let rgb = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]][(x + y) as usize % 2];
                let tile = rect_path(f64::from(x) * size, f64::from(y) * size, size, size);
                fill(layer.batch().unwrap(), &tile, turned, &everything, rgb);
                if i % period == period - 1 {
                    layer.flush(&budget, &work).unwrap();
                }
            }
            layer.flush(&budget, &work).unwrap();
            let data = layer.finish().0.data;
            let side = f64::from(count) * size;
            let shape = rect_path(0.0, 0.0, side, side).transform(turned);
            let rule = Winding::Fill(FillRule::NonZero);
            let whole =
                rasterize_mask(&shape, &[Point::new(0.0, 0.0)], rule, RECT, &budget).unwrap();
            for (i, px) in data.chunks_exact(4).enumerate() {
                let x = RECT.x0 + (i % RECT.width()) as i32;
                let y = RECT.y0 + (i / RECT.width()) as i32;
                let green = 1.0 - whole.get(x, y);
                let error = (px[1] - green).abs();
                assert!(error < 0.02, "{px:?} {green} at {x} {y}, {period}");
            }
        }
    }

    #[test]
    fn crowds_of_dots_have_the_area_of_their_union() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let everything = Clip::rect(RECT);
        for period in [100_000, 777] {
            let mut layer = Layer::isolated(RECT, &budget).unwrap();
            let mut count = 0;
            for y in 0..60 {
                for x in 0..300 {
                    let dot =
                        rect_path(4.3 + f64::from(x) * 0.1, 9.6 + f64::from(y) * 0.1, 0.3, 0.3);
                    let batch = layer.batch().unwrap();
                    fill(batch, &dot, Matrix::IDENTITY, &everything, [0.0; 3]);
                    count += 1;
                    if count % period == 0 {
                        layer.flush(&budget, &work).unwrap();
                    }
                }
            }
            layer.flush(&budget, &work).unwrap();
            let data = layer.finish().0.data;
            let alpha = |x: i32, y: i32| {
                let at = (y - RECT.y0) as usize * RECT.width() + (x - RECT.x0) as usize;
                data[at * 4 + 3]
            };
            // From (4.3, 9.6) to (34.5, 15.8).
            for (x, y, expected) in [
                (20, 12, 1.0),
                (20, 9, 0.4),
                (20, 15, 0.8),
                (4, 12, 0.7),
                (34, 12, 0.5),
                (3, 12, 0.0),
            ] {
                let found = alpha(x, y);
                // There are four lines of points in a pixel.
                let error = (found - expected).abs();
                assert!(error < 0.125, "{found} at {x} {y}, {period}");
            }
        }
    }

    /// A slanted triangle.
    fn triangle() -> Clip {
        let mut path = Path::new();
        path.move_to(1.5, 5.5);
        path.line_to(80.5, 20.5);
        path.line_to(3.5, 70.5);
        path.close();
        let (rule, budget) = (Winding::Fill(FillRule::NonZero), Budget::default());
        let shape = Shape::new(&path, &[Point::new(0.0, 0.0)], rule, RECT, &budget).unwrap();
        Clip::rect(RECT).intersect(shape)
    }

    #[test]
    fn rows_do_not_depend_on_which_ones_are_painted_together() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let inside = triangle();
        let turned = Matrix::new(0.8, 0.6, -0.6, 0.8, 30.3, 5.1);
        // Tiles, crowds of dots and anything else, with and without a clip.
        let prepare = |random: &mut Random| {
            let mut batch = Batch::default();
            for i in 0..12 {
                let everything = Clip::rect(RECT);
                let clip = [&everything, &inside][i % 2];
                let paint = random.paint();
                for i in 0..200 {
                    let (x, y) = (f64::from(i % 20), f64::from(i / 20));
                    let tile = rect_path(x * 2.3, y * 2.3, 2.3, 2.3);
                    let rgb = [x as f32 / 20.0, y as f32 / 10.0, 0.5];
                    fill(&mut batch, &tile, turned, clip, rgb);
                    let dot = rect_path(4.0 + 0.1 * f64::from(i), 20.0 + y * 0.2, 0.3, 0.3);
                    fill(&mut batch, &dot, Matrix::IDENTITY, clip, paint.rgb);
                }
                let verbs = Cow::Owned(random.path().verbs);
                let rule = FillRule::EvenOdd;
                batch.fill(verbs, Matrix::IDENTITY, rule, clip, clip.bounds, paint);
            }
            batch.seal();
            batch.chunks.iter().for_each(|c| c.prepare(&budget));
            batch
        };
        for scene in 1..=6u64 {
            let mut random = Random(scene * 0x9E37_79B9);
            let batches = [prepare(&mut random), prepare(&mut random)];
            let paint = |height: usize| {
                let mut colors = vec![0.0; RECT.area() * 4];
                let mut group_alpha = vec![0.0; RECT.area()];
                let mut mosaics = mosaic::for_rows(RECT);
                for batch in &batches {
                    let clips = Clips::new(&batch.chunks);
                    let mut painter = Painter::new(&clips, RECT, NONE, &[]);
                    let (mut colors, mut group_alpha) = (&mut colors[..], &mut group_alpha[..]);
                    let mut mosaics = &mut mosaics[..];
                    for band in bands(RECT) {
                        for y0 in (band.y0..band.y1).step_by(height) {
                            let y1 = band.y1.min(y0 + height as i32);
                            let area = IRect { y0, y1, ..band };
                            let target = Target::Canvas {
                                colors: take(&mut colors, area.area() * 4),
                                group_alpha: take(&mut group_alpha, area.area()),
                                mosaics: take(&mut mosaics, area.height()),
                            };
                            let result =
                                painter.band(&batch.chunks, area, target, &mut [], &budget, &work);
                            result.unwrap();
                        }
                    }
                }
                (colors, group_alpha)
            };
            let whole = paint(BAND_ROWS as usize);
            for height in [1, 3, 7] {
                assert!(paint(height) == whole, "scene {scene}, {height} rows");
            }
        }
    }

    #[test]
    fn clips_with_one_item_or_with_several_are_the_same() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let inside = triangle();
        let mut random = Random(7);
        for scene in 0..40 {
            let (path, below, paint) = (random.path(), random.paint(), random.paint());
            let paint = Paint {
                mode: BlendMode::Normal,
                ..paint
            };
            let render = |is_alone: bool| {
                let mut layer = Layer::isolated(RECT, &budget).unwrap();
                let batch = layer.batch().unwrap();
                batch.window(&Clip::rect(RECT), RECT, plain(below.rgb));
                let verbs = Cow::Borrowed(&path.verbs[..]);
                let (rule, m) = (FillRule::NonZero, Matrix::IDENTITY);
                batch.fill(verbs, m, rule, &inside, inside.bounds, paint);
                if !is_alone {
                    // It only changes the first rows.
                    batch.window(&inside, IRect { y1: 9, ..RECT }, plain([0.0; 3]));
                }
                let clips = {
                    batch.seal();
                    Clips::new(&batch.chunks)
                };
                assert!(clips.nodes.iter().all(|used| used.is_apart != is_alone));
                layer.flush(&budget, &work).unwrap();
                layer.finish().0.data
            };
            let from = (9 - RECT.y0) as usize * RECT.width() * 4;
            let (one, several) = (render(true), render(false));
            assert_close(&one[from..], &several[from..], &[], scene);
        }
    }

    #[test]
    fn clips_of_wider_groups_have_room() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let clip = triangle();
        let mut layer = Layer::isolated(RECT, &budget).unwrap();
        // The same thread paints both, the narrow one first.
        for rect in [IRect::new(0, 5, 9, 60), RECT] {
            let mut inner = Batch::default();
            for rgb in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] {
                inner.window(&clip, clip.bounds.intersect(rect), plain(rgb));
            }
            let batch = layer.batch().unwrap();
            let group = inner.into_group(rect, false, batch);
            batch.with_ink(Ink::Group(group), |batch| {
                batch.window(&Clip::rect(RECT), rect, plain([0.0; 3]));
            });
        }
        layer.flush(&budget, &work).unwrap();
        let data = layer.finish().0.data;
        // The first colour does not show anywhere.
        assert!(data.chunks_exact(4).all(|px| px[0] * px[3] < 1e-6));
        assert!(data.chunks_exact(4).any(|px| px[3] > 0.0 && px[3] < 1.0));
        assert!(data.chunks_exact(4).any(|px| px[3] >= 1.0));
    }

    #[test]
    fn covering_what_is_painted_costs_nothing() {
        let budget = Budget::default();
        let count = 300;
        let work = WorkMeter::default();
        let mut layer = Layer::isolated(RECT, &budget).unwrap();
        let mut path = Path::new();
        path.push_rect(-50.0, -50.0, 300.0, 300.0);
        for i in 0..count {
            // Something that stays, so that not everything below is left out.
            let paint = Paint {
                rgb: [i as f32 / count as f32; 3],
                alpha: 1.0,
                mode: BlendMode::Normal,
            };
            let half = IRect::new(RECT.x0, RECT.y0, RECT.x1 - i % 50, RECT.y1);
            let (rule, clip) = (FillRule::NonZero, Clip::rect(half));
            let verbs = Cow::Borrowed(&path.verbs[..]);
            let batch = layer.batch().unwrap();
            batch.fill(verbs, Matrix::IDENTITY, rule, &clip, half, paint);
            layer.flush(&budget, &work).unwrap();
        }
        // Per row, and not per pixel.
        let per_row = work.used() / (count as u64 * RECT.height() as u64);
        assert!(per_row < 20, "{per_row}");
    }

    #[test]
    fn shards_cut_preserves_unsplit_exact_area() {
        let mask: Points = 0x0000_0000_FFFF_FFFF;
        let mut shards = Shards::new([1.0, 1.0, 1.0, 1.0, 1.0]);
        let first = shards.cut(mask, 0.54).unwrap();
        assert_eq!(shards.count, 2);
        let in_idx = first.trailing_zeros() as usize;
        assert!((shards.all[in_idx].area - 0.54).abs() < 1e-6);

        // A second edge with the exact same 64-point mask and 51% coverage must not shrink the
        // earlier 54% shard.
        let second = shards.cut(mask, 0.51).unwrap();
        assert_eq!(second, first);
        assert!((shards.all[in_idx].area - 0.54).abs() < 1e-6);
        let total: f32 = shards.inside().map(|s| s.area).sum();
        assert!((total - 1.0).abs() < 1e-6);
    }

    #[test]
    fn fine_retained_bytes_counts_all_buffers() {
        let mut fine = Fine::default();
        assert_eq!(fine.retained_bytes(), 0);
        fine.items.reserve(1024);
        fine.edges.reserve(1024);
        fine.notes.push(Vec::with_capacity(256));
        assert!(fine.cells.capacity() == 0);
        assert!(fine.retained_bytes() >= 1024 * size_of::<Edge>());
    }
}
