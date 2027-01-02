//! Exact scan conversion of polygons into sparse runs of coverage.
//!
//! Each row of pixels is swept from left to right. The edges that cross it are cut at the columns,
//! so every pixel only deals with the pieces that lie inside it. What happens to the left of a
//! pixel is summarized by its *front*: the winding number along its left side, as a function of
//! `y`. Between two cuts the pieces of a pixel are straight and keep their order, and bound
//! trapezoids whose area has a closed form. The result is the exact area of the filled region
//! (non-zero or even-odd, self-intersections and overlaps included) in each pixel, whatever the
//! number of edges elsewhere in the row.
//!
//! A pixel with dozens of edges that start and end at many different heights is integrated along
//! horizontal lines instead. For dense rows we accumulate winding changes on a
//! staggered grid. Isolated crowded pixels use sorted crossings. Grid overflows retry with wider counters.
//! Where a whole band is dense, the exact integral of the winding number tells how far off the
//! samples are, and corrects them (see [`correct`]). Each pixel stops taking lines there as soon as
//! they agree.
//!
//! All that is only needed in the rows that [`sweep`] does not solve.

use crate::raster::IRect;
use crate::sweep::{Active, Line, Measured, Room, Side};
use nova_core::Rect;
use nova_core::path::FillRule;

/// Rows of a band. Bands are aligned to multiples of this number in device space.
pub(crate) const BAND_ROWS: i32 = 16;
/// Pieces that a pixel may have to be cut at every vertex, however many heights they add up to.
const MAX_EXACT_PIECES: usize = 32;
/// Pieces of the longest chain that is looked for.
const MAX_CHAIN: usize = 16;
/// Heights that a pixel is cut at, however many pieces it has.
const MAX_EXACT_CUTS: usize = 16;
/// Lines that integrate a pixel times the average crossings per line, and limits of the former.
const LINE_BUDGET: usize = 65536;
const LINES: (usize, usize) = (16, 128);
/// The budget of the rows of a band that are integrated together, where crossings cost half.
const BAND_BUDGET: usize = 2 * LINE_BUDGET;
/// Crossings that a pixel is cut at. From then on, the order of its pieces between two cuts is the
/// one that they have in the middle, even if they cross there, so its coverage is approximate.
const MAX_CROSSINGS: usize = 128;
/// Average number of pieces per pixel from which a whole row is integrated along lines.
const DENSE_ROW: usize = 48;
/// Sides that are always followed in order, however narrow the area is.
const MAX_ORDERED: usize = 128;
/// Shapes with fewer edges are filtered on the fly instead of indexed by band.
const INDEXED_EDGES: usize = 256;

/// Band that contains row `y`.
pub(crate) const fn band_of(y: i32) -> i32 {
    y.div_euclid(BAND_ROWS)
}

/// Non-horizontal segment with `y0 < y1`, in device space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Edge {
    pub(crate) x0: f64,
    pub(crate) y0: f64,
    pub(crate) x1: f64,
    pub(crate) y1: f64,
    /// 1 when the contour goes down along the edge, -1 when it goes up.
    pub(crate) dir: i32,
}

/// Pixels `x0..x1` of a row, all with the same coverage, which is never zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Run {
    pub(crate) x0: i32,
    pub(crate) x1: i32,
    pub(crate) cover: f32,
}

/// Points of a pixel, sixteen in each of four lines, that some area takes.
pub(crate) type Points = u64;
const PER_LINE: i64 = 16;

/// Position of the first point of each line, in fractions of the distance to the next one. No two
/// of the 64 share an abscissa, so upright sides are told apart as well as any.
const SHIFTS: [f64; 4] = [0.125, 0.625, 0.375, 0.875];

/// Edges that touch each band of rows.
#[derive(Debug)]
pub(crate) struct BandIndex {
    first: i32,
    /// Where the list of each band starts in `ids`, plus the end of the last one.
    starts: Vec<u32>,
    ids: Vec<u32>,
}

impl BandIndex {
    /// `None` when there are so few edges or bands that it is not worth it.
    pub(crate) fn new(edges: &[Edge], rect: IRect) -> Option<Self> {
        let first = band_of(rect.y0);
        let bands = (band_of(rect.y1 - 1) - first + 1).max(0) as usize;
        if edges.len() < INDEXED_EDGES || bands < 2 {
            return None;
        }
        let range = |e: &Edge| {
            let from = band_of(e.y0.floor() as i32) - first;
            let to = band_of(e.y1.ceil() as i32 - 1) - first;
            let last = bands - 1;
            (from.max(0) as usize).min(last)..=(to.max(0) as usize).min(last)
        };
        let mut starts = vec![0u32; bands + 1];
        for e in edges {
            for band in range(e) {
                starts[band + 1] += 1;
            }
        }
        for i in 0..bands {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let mut ids = vec![0u32; starts[bands] as usize];
        for (i, e) in edges.iter().enumerate() {
            for band in range(e) {
                ids[next[band] as usize] = i as u32;
                next[band] += 1;
            }
        }
        Some(Self { first, starts, ids })
    }

    pub(crate) fn band(&self, band: i32) -> &[u32] {
        let Some(i) = band
            .checked_sub(self.first)
            .and_then(|d| usize::try_from(d).ok())
        else {
            return &[];
        };
        match (self.starts.get(i), self.starts.get(i + 1)) {
            (Some(&from), Some(&to)) => &self.ids[from as usize..to as usize],
            _ => &[],
        }
    }

    /// Number of edges that touch a band.
    pub(crate) fn count(&self, band: i32) -> usize {
        self.band(band).len()
    }

    pub(crate) fn byte_size(&self) -> usize {
        (self.starts.len() + self.ids.len()) * size_of::<u32>()
    }
}

/// Part of an edge inside a pixel, in coordinates relative to the pixel.
#[derive(Clone, Copy)]
struct Piece {
    y0: f64,
    y1: f64,
    /// Abscissas at `y0` and `y1`.
    x0: f64,
    x1: f64,
    dir: i32,
}

impl Piece {
    fn x_at(&self, y: f64) -> f64 {
        let height = self.y1 - self.y0;
        let t = if height > 0.0 {
            (y - self.y0) / height
        } else {
            0.0
        };
        self.x0 + (self.x1 - self.x0) * t
    }

    fn is_full(&self) -> bool {
        self.y0 == 0.0 && self.y1 == 1.0
    }

    fn mean(&self) -> f64 {
        0.5 * (self.x0 + self.x1)
    }
}

pub(crate) fn inside(rule: FillRule, winding: i32) -> bool {
    match rule {
        FillRule::NonZero => winding != 0,
        FillRule::EvenOdd => winding & 1 != 0,
    }
}

pub(crate) fn weight(rule: FillRule, winding: i32) -> f64 {
    if inside(rule, winding) { 1.0 } else { 0.0 }
}

/// Winding number along a vertical line that crosses a row: each entry holds from its `y` to the
/// next one. The first entry starts at zero.
#[derive(Default)]
struct Front {
    steps: Vec<(f64, i32)>,
    deltas: Vec<(f64, i32)>,
    merged: Vec<(f64, i32)>,
}

impl Front {
    fn reset(&mut self) {
        self.steps.clear();
        self.steps.push((0.0, 0));
    }

    /// The winding number, if it is the same in the whole row.
    fn constant(&self) -> Option<i32> {
        match self.steps[..] {
            [(_, winding)] => Some(winding),
            _ => None,
        }
    }

    fn end(&self, i: usize) -> f64 {
        self.steps.get(i + 1).map_or(1.0, |s| s.0)
    }

    /// Fraction of the line that is inside.
    fn cover(&self, rule: FillRule) -> f64 {
        let steps = self.steps.iter().enumerate();
        steps
            .map(|(i, (y, w))| weight(rule, *w) * (self.end(i) - y))
            .sum()
    }

    /// Adds `dir` between `y0` and `y1`.
    fn add(&mut self, y0: f64, y1: f64, dir: i32) {
        if y0 == 0.0 && y1 == 1.0 {
            self.steps.iter_mut().for_each(|s| s.1 += dir);
            return;
        }
        if let [(_, winding)] = self.steps[..] {
            if y0 > 0.0 {
                self.steps.push((y0, winding + dir));
            } else {
                self.steps[0].1 = winding + dir;
            }
            if y1 < 1.0 {
                self.steps.push((y1, winding));
            }
            return;
        }
        if let [(_, first), (cut, second)] = self.steps[..]
            && (y0 == 0.0 && y1 == cut && first + dir == second
                || y0 == cut && y1 == 1.0 && second + dir == first)
        {
            // What a contour does when it comes back to the pixel on the right.
            self.steps.pop();
            self.steps[0].1 = if y0 == 0.0 { second } else { first };
            return;
        }
        let mut i = self.steps.partition_point(|s| s.0 < y0);
        if self.steps.get(i).is_none_or(|s| s.0 != y0) {
            // `i` is never zero here because the first step starts at zero.
            self.steps.insert(i, (y0, self.steps[i - 1].1));
        }
        let start = i;
        while self.steps.get(i).is_some_and(|s| s.0 < y1) {
            self.steps[i].1 += dir;
            i += 1;
        }
        if y1 < 1.0 && self.steps.get(i).is_none_or(|s| s.0 != y1) {
            self.steps.insert(i, (y1, self.steps[i - 1].1 - dir));
        }
        if i < self.steps.len() && self.steps[i].1 == self.steps[i - 1].1 {
            self.steps.remove(i);
        }
        if start > 0 && self.steps[start].1 == self.steps[start - 1].1 {
            self.steps.remove(start);
        }
    }

    /// Same as calling `add` for each piece, in less time when there are many.
    fn add_all(&mut self, pieces: impl Iterator<Item = Piece>) {
        self.deltas.clear();
        for p in pieces {
            self.deltas.push((p.y0, p.dir));
            if p.y1 < 1.0 {
                self.deltas.push((p.y1, -p.dir));
            }
        }
        self.deltas.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        self.merged.clear();
        let (mut i, mut j) = (0, 0);
        let (mut base, mut change) = (0, 0);
        while i < self.steps.len() || j < self.deltas.len() {
            let a = self.steps.get(i).map_or(f64::INFINITY, |s| s.0);
            let b = self.deltas.get(j).map_or(f64::INFINITY, |s| s.0);
            let y = a.min(b);
            if a == y {
                base = self.steps[i].1;
                i += 1;
            }
            while self.deltas.get(j).is_some_and(|d| d.0 == y) {
                change += self.deltas[j].1;
                j += 1;
            }
            let winding = base + change;
            if self.merged.last().is_none_or(|s| s.1 != winding) {
                self.merged.push((y, winding));
            }
        }
        std::mem::swap(&mut self.steps, &mut self.merged);
    }
}

/// Points of a pixel that a box takes. If it lies between them, they are the nearest ones to the
/// middle of its height, along its width.
pub(crate) fn box_points(b: Rect, x: i32, y: i32) -> Points {
    let (x, y) = (f64::from(x), f64::from(y));
    let inside = |v: f64| v.clamp(0.0, 1.0);
    let (left, right) = (inside(b.x0 - x), inside(b.x1 - x));
    let (top, bottom) = (inside(b.y0 - y), inside(b.y1 - y));
    // First point of a line that is not to the left.
    let first = |x: f64, line: usize| (x * PER_LINE as f64 - SHIFTS[line]).ceil().max(0.0) as i64;
    let some = |from: i64, to: i64, line: usize| {
        ((1u64 << to) - (1u64 << from)) << (line * PER_LINE as usize)
    };
    let height = SHIFTS.len() as f64;
    let line = |y: f64| (y * height - 0.5).ceil().max(0.0) as usize;
    let points = (line(top)..line(bottom).min(SHIFTS.len())).fold(0, |points, line| {
        let to = first(right, line).min(PER_LINE);
        points | some(first(left, line).min(to), to, line)
    });
    if points != 0 {
        return points;
    }
    let line = ((0.5 * (top + bottom) * height) as usize).min(SHIFTS.len() - 1);
    let from = first(left, line).min(PER_LINE - 1);
    some(from, first(right, line).clamp(from + 1, PER_LINE), line)
}

/// Working memory of the scan converter, reused from one shape to the next.
#[derive(Default)]
pub(crate) struct Scanner {
    /// Edges of the band, one side after another.
    lines: Vec<Line>,
    /// The sides, their order by the row where they start, and those that cross the current row
    /// when there are few and when there are many.
    sides: Vec<Side>,
    order: Vec<u32>,
    active: Vec<Measured>,
    crowd: Vec<Side>,
    /// Lines that cross the current row.
    crossing: Vec<u32>,
    /// Winding multiplicities of identical lines for dense rows of this band.
    repeats: Vec<u8>,
    room: Room,
    pieces: Vec<Piece>,
    /// Column and index of each piece, to sort them.
    keys: Vec<u64>,
    starts: Vec<u32>,
    sorted: Vec<u64>,
    front: Front,
    cuts: Vec<f64>,
    /// Pieces of a pixel from top to bottom, with the inverse of their height, and those that
    /// cross the current slab.
    coming: Vec<(Piece, f64)>,
    crossed: Vec<(Piece, f64)>,
    /// `(x at the top, x at the bottom, direction)` of the pieces that cross a slab.
    items: Vec<(f64, f64, i32)>,
    pending: Vec<(f64, f64)>,
    line_crossings: Vec<Vec<u32>>,
    pixel_order: Vec<u64>,
    samples: Vec<[u64; WORDS + 1]>,
    /// Winding changes of a pixel, all zero between one pixel and the next.
    tile: Option<Box<Tile>>,
    wide: Vec<[i32; BINS + 1]>,
    wide_band: Vec<[i32; BAND_BINS + 1]>,
    columns: Vec<Vec<Span>>,
    /// What the edges of a row change in the integral of the winding number over each pixel, with
    /// respect to the one on its left.
    areas: Vec<f64>,
    runs: Vec<Run>,
    /// Room to separate some of them.
    split: Vec<Run>,
    /// Points of the pixels of each run, if they are wanted.
    points: Vec<Points>,
    wants_points: bool,
    /// Points where each line of them enters or leaves the shape, counted from the origin.
    ends: [Vec<(i64, i32)>; SHIFTS.len()],
    /// Work done, in edges and pieces of each row.
    pub(crate) work: u64,
}

impl Scanner {
    /// Calls `emit` with the runs of each row of `area` that the shape touches, in order. `area`
    /// must lie inside one band. Edges outside its rows are ignored.
    pub(crate) fn scan(
        &mut self,
        edges: &[Edge],
        index: Option<&BandIndex>,
        rule: FillRule,
        area: IRect,
        mut emit: impl FnMut(i32, &[Run]),
    ) {
        self.wants_points = false;
        self.scan_rows(edges, index, rule, area, &mut |y, runs, _| emit(y, runs));
    }

    /// The same as `scan`, together with the points of the pixels of each run. Those of runs that
    /// are complete are all inside, and all the pixels of a run have the same ones.
    pub(crate) fn scan_points(
        &mut self,
        edges: &[Edge],
        index: Option<&BandIndex>,
        rule: FillRule,
        area: IRect,
        mut emit: impl FnMut(i32, &[Run], &[Points]),
    ) {
        self.wants_points = true;
        self.scan_rows(edges, index, rule, area, &mut emit);
    }

    fn scan_rows(
        &mut self,
        edges: &[Edge],
        index: Option<&BandIndex>,
        rule: FillRule,
        area: IRect,
        emit: &mut impl FnMut(i32, &[Run], &[Points]),
    ) {
        if area.is_empty() {
            return;
        }
        if !self.wants_points
            && let Some(index) = index
        {
            let ids = index.band(band_of(area.y0));
            if ids.len() > (DENSE_ROW * area.width()).max(8192)
                && area.width() <= 8192
                && self.sample_band(edges, ids, rule, area, emit)
            {
                return;
            }
        }
        self.find_sides(edges, index, band_of(area.y0));
        // Sorting the sides of a tangle in each row would be of no use.
        if self.sides.len() > MAX_ORDERED.max(area.width()) {
            let mut crowd = std::mem::take(&mut self.crowd);
            self.sweep(rule, area, &mut crowd, emit);
            self.crowd = crowd;
        } else {
            let mut active = std::mem::take(&mut self.active);
            self.sweep(rule, area, &mut active, emit);
            self.active = active;
        }
    }

    /// Bypass side construction and sorting when every row in the band
    /// already needs the dense integrator. Only full-height edges inside
    /// the window count towards the lower bound on the number of pieces.
    fn sample_band(
        &mut self,
        edges: &[Edge],
        ids: &[u32],
        rule: FillRule,
        area: IRect,
        emit: &mut impl FnMut(i32, &[Run], &[Points]),
    ) -> bool {
        let first = band_of(area.y0) * BAND_ROWS;
        let last = first + BAND_ROWS;
        let (left, right) = (f64::from(area.x0), f64::from(area.x1));
        let mut heights = [[0.0; MAX_EXACT_CUTS + 1]; BAND_ROWS as usize];
        let mut counts = [0; BAND_ROWS as usize];
        let mut full = 0;
        let (first_f, last_f) = (f64::from(first), f64::from(last));
        for &id in ids {
            let e = edges[id as usize];
            if e.x0.min(e.x1) < left || e.x0.max(e.x1) > right {
                return false;
            }
        }
        let density = ids.len().div_ceil(area.width());
        let n = (BAND_BUDGET / density).clamp(LINES.0, MAX_BAND_LINES);
        // Halving the distance between lines must be possible until all of them are taken.
        let n = 1 << n.ilog2();
        let mut fronts = [0i32; MAX_BAND_LINES];
        let fronts = &mut fronts[..n];
        // Most edges cross the whole band, and take less room and time than the rest.
        let mut whole: Vec<Crossing> = Vec::with_capacity(ids.len());
        let mut parts: Vec<(Crossing, f64, f64)> = Vec::new();
        let size = ids.len().next_power_of_two().min(1 << 20);
        let mut slots = vec![u32::MAX; size];
        for &id in ids {
            let e = edges[id as usize];
            let slope = (e.x1 - e.x0) / (e.y1 - e.y0);
            if !slope.is_finite() {
                return false;
            }
            let (top, bottom) = (e.y0.max(first_f) - first_f, e.y1.min(last_f) - first_f);
            let x = e.x0 + (top + first_f - e.y0) * slope - left;
            if !x.is_finite() {
                return false;
            }
            let line = Crossing {
                x,
                slope,
                dir: e.dir,
            };
            let is_whole = e.y0 <= first_f && e.y1 >= last_f;
            if is_whole && e.x0.max(e.x1) < right {
                full += 1;
            } else {
                for y in [e.y0, e.y1] {
                    let row = y.floor() as i32;
                    if row >= first && row < last && y > f64::from(row) {
                        let j = (row - first) as usize;
                        let n = counts[j];
                        if n <= MAX_EXACT_CUTS && !heights[j][..n].contains(&y) {
                            heights[j][n] = y;
                            counts[j] += 1;
                        }
                    }
                }
            }
            if !is_whole {
                parts.push((line, top, bottom));
                continue;
            }
            let hash = x.to_bits() ^ slope.to_bits().rotate_left(17);
            let slot = (hash.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & (size - 1);
            if let Some(other) = whole.get_mut(slots[slot] as usize)
                && x == other.x
                && slope == other.slope
                && (other.dir + e.dir).abs() <= 64
            {
                other.dir += e.dir;
                continue;
            }
            slots[slot] = whole.len() as u32;
            whole.push(line);
        }
        if full <= DENSE_ROW * area.width() || counts.iter().any(|&n| n <= MAX_EXACT_CUTS) {
            return false;
        }
        drop(slots);
        whole.retain(|e| e.dir != 0);
        let width = area.width();
        let mut row = BandRow {
            columns: std::mem::take(&mut self.columns),
            areas: std::mem::take(&mut self.areas),
            width,
            lines: n as f64,
            spans: 0,
            steps: 0,
        };
        if row.columns.len() < width {
            row.columns.resize_with(width, Vec::new);
        }
        let mut done = true;
        for y in area.y0..area.y1 {
            row.clear();
            let at = f64::from(y - first);
            done = whole.iter().all(|e| row.add_whole(e, e.x + at * e.slope));
            done &= parts.iter().all(|(e, top, bottom)| {
                let (from, to) = (top.max(at), bottom.min(at + 1.0));
                from >= to || row.add(e, e.x + (from - top) * e.slope, from - at, to - at)
            });
            if !done {
                break;
            }
            self.work += ids.len() as u64 + row.steps;
            fronts.fill(0);
            self.runs.clear();
            let mut winding = 0.0;
            for (i, spans) in row.columns[..width].iter().enumerate() {
                winding += row.areas[i];
                let x = area.x0 + i as i32;
                let cover = if spans.is_empty() {
                    fronts.iter().filter(|&&w| inside(rule, w)).count() as f64 / n as f64
                } else {
                    self.span_grid(spans, rule, fronts, winding)
                };
                push_run(&mut self.runs, x, x + 1, cover);
            }
            if !self.runs.is_empty() {
                emit(y, &self.runs, &[]);
            }
        }
        let retained_spans: usize = row.columns.iter().map(Vec::capacity).sum();
        if retained_spans > 262_144 {
            for column in &mut row.columns {
                if column.capacity() > 256 {
                    column.clear();
                    column.shrink_to(256);
                }
            }
        }
        self.columns = row.columns;
        self.areas = row.areas;
        done
    }

    /// Coverage of one pixel of `sample_band`, given the exact integral of its winding number.
    /// Moves the fronts to its right side. It only takes as many lines as it needs, always at the
    /// same distance: each time that they are not enough, those in the middle are added.
    fn span_grid(&mut self, spans: &[Span], rule: FillRule, fronts: &mut [i32], area: f64) -> f64 {
        let n = fronts.len();
        let max_front = fronts.iter().fold(0i32, |m, &f| m.max(f.abs()));
        // What changes in the fronts from one line to the next.
        let mut changes = [0i32; MAX_BAND_LINES + 1];
        let mut max_delta = 0i32;
        let mut total_span_lines = 0usize;
        for span in spans {
            let dir = i32::from(span.dir);
            max_delta += dir.abs();
            changes[usize::from(span.start)] += dir;
            changes[usize::from(span.last) + 1] -= dir;
            total_span_lines += usize::from(span.last - span.start) + 1;
        }
        self.work += spans.len() as u64;
        if spans.is_empty() {
            let inside = fronts
                .iter()
                .filter(|&&f| match rule {
                    FillRule::NonZero => f != 0,
                    FillRule::EvenOdd => (f & 1) != 0,
                })
                .count();
            return inside as f64 / n as f64;
        }
        if max_front.saturating_add(max_delta) >= i32::from(i16::MAX) {
            self.wide_band.resize(n, [0; BAND_BINS + 1]);
            self.wide_band[..n].fill([0; BAND_BINS + 1]);
            let total = Span::scatter(spans, &mut self.wide_band[..n], |row, bin, dir| {
                row[bin] += dir
            });
            self.work += total as u64 / 8;
            return sum_wide(&self.wide_band, rule, fronts) / n as f64;
        }
        // Exact left/right side inside fractions and crossing density across all `n` lines,
        // preventing early stop when periodic thin features fall between sampled lines.
        let is_inside = |w: i32| match rule {
            FillRule::NonZero => w != 0,
            FillRule::EvenOdd => (w & 1) != 0,
        };
        let mut right_fronts = [0i32; MAX_BAND_LINES];
        let mut change = 0i32;
        let (mut true_left, mut true_right) = (0usize, 0usize);
        for (k, &left) in fronts.iter().enumerate() {
            change += changes[k];
            let right = left + change;
            right_fronts[k] = right;
            true_left += usize::from(is_inside(left));
            true_right += usize::from(is_inside(right));
        }
        let true_left_cov = true_left as f64 / n as f64;
        let true_right_cov = true_right as f64 / n as f64;
        let true_density = total_span_lines as f64 / n as f64;
        // The winding of a line stays below the sum, so this many samples add up without overflow.
        let group = (i32::from(i16::MAX) / (max_front + max_delta).max(1)) as usize;
        let mut sums: [Option<LineSum>; MAX_BAND_LINES] = [None; MAX_BAND_LINES];
        let tile = self
            .tile
            .get_or_insert_with(|| Box::new([[0; LANES]; TILE]));
        let stride = (n / LANES).max(1);
        let mut total = 0;
        let (mut sampled_left, mut sampled_right) = (0usize, 0usize);
        let mut cover = 0.0;
        for i in 0..stride {
            // In the order of the bits of `i` read backwards, each power of two of them leaves
            // the same distance between any two lines.
            let order = i.reverse_bits() >> 1 >> (usize::BITS - 1 - stride.ilog2());
            let first = order ^ (stride / 2);
            total += Span::scatter_tile(spans, tile, first, stride.ilog2());
            for k in (first..n).step_by(stride) {
                sampled_left += usize::from(is_inside(fronts[k]));
                sampled_right += usize::from(is_inside(right_fronts[k]));
            }
            let fronts = fronts[first..].iter().step_by(stride);
            let found = sums[first..].iter_mut().step_by(stride);
            sum_tile(tile, group, rule, fronts, found);
            // Going on is worth less the more lines there are already.
            let taken = (i + 1) * LANES;
            let error;
            (cover, error) = correct(sums[..n].iter().flatten(), area);
            let inv_taken = 1.0 / taken as f64;
            let side_tol = (1.5 * inv_taken).max(0.02);
            let left_ok = (true_left == 0 || sampled_left > 0)
                && (true_left == n || sampled_left < taken)
                && (sampled_left as f64 * inv_taken - true_left_cov).abs() <= side_tol;
            let right_ok = (true_right == 0 || sampled_right > 0)
                && (true_right == n || sampled_right < taken)
                && (sampled_right as f64 * inv_taken - true_right_cov).abs() <= side_tol;
            let density_ok = total > 0
                && (total as f64 * inv_taken - true_density).abs() <= 0.10 * true_density.max(1.0);
            if error <= (TOLERANCE * taken as f64).powi(2) && left_ok && right_ok && density_ok {
                break;
            }
        }
        fronts.copy_from_slice(&right_fronts[..n]);
        // A crossing takes about half as long as in the other integrators.
        self.work += total as u64 / 16;
        cover
    }

    /// Does what is left of `scan` when the sides have been found.
    fn sweep<A: Active>(
        &mut self,
        rule: FillRule,
        area: IRect,
        active: &mut Vec<A>,
        emit: &mut impl FnMut(i32, &[Run], &[Points]),
    ) {
        active.clear();
        let mut next = 0;
        let mut y = area.y0;
        while y < area.y1 {
            let (top, bottom) = (f64::from(y), f64::from(y + 1));
            active.retain(|s| s.side().last > y);
            let upcoming = loop {
                match self.order.get(next).map(|i| (*i, self.sides[*i as usize])) {
                    Some((id, side)) if side.first <= y => {
                        next += 1;
                        if side.last > y {
                            active.push(A::new(id, side));
                        }
                    }
                    other => break other.map(|(_, side)| side.first),
                }
            };
            if active.is_empty() {
                match upcoming {
                    Some(row) => y = row,
                    None => return,
                }
                continue;
            }
            let lines = &self.lines;
            active
                .iter_mut()
                .for_each(|s| s.side_mut().skip(lines, top));
            let before = self.work;
            self.runs.clear();
            let (room, runs) = (&mut self.room, &mut self.runs);
            match A::sweep(active, lines, (top, bottom), rule, area, room, runs) {
                Some(work) => self.work += work as u64,
                None => {
                    self.crossing.clear();
                    for side in active.iter().map(A::side) {
                        let count = side.in_row(&self.lines, bottom).len() as u32;
                        self.crossing.extend(side.at..side.at + count);
                    }
                    if A::IS_SORTED {
                        // How ties are solved may depend on the previous rows.
                        self.crossing.sort_unstable();
                    }
                    self.row(top, bottom, rule, area);
                }
            }
            let work = self.work - before;
            // Rows crossed by the same vertical edges from side to side are all equal.
            let mut same = y + 1;
            let crossing = active.iter().map(|s| &self.lines[s.side().at as usize]);
            if crossing.clone().all(|e| e.slope == 0.0 && e.y0 <= top) {
                let end = crossing.fold(f64::INFINITY, |m, e| m.min(e.y1));
                let next = upcoming.unwrap_or(area.y1);
                same = same.max((end as i32).min(next).min(area.y1));
            }
            // All of them count, wherever the area is cut.
            self.work += work * (same - y - 1) as u64;
            if !self.runs.is_empty() {
                if self.wants_points {
                    self.crossing.clear();
                    for side in active.iter().map(A::side) {
                        let count = side.in_row(&self.lines, bottom).len() as u32;
                        self.crossing.extend(side.at..side.at + count);
                    }
                    self.find_points(top, rule);
                }
                for row in y..same {
                    emit(row, &self.runs, &self.points);
                }
            }
            y = same;
        }
    }

    /// Fills `points` for the row that starts at `top`, whose lines and runs are known.
    fn find_points(&mut self, top: f64, rule: FillRule) {
        const LINES: usize = SHIFTS.len();
        self.work += self.crossing.len() as u64;
        self.points.clear();
        if self.runs.iter().all(|r| r.cover >= 1.0) {
            self.points.resize(self.runs.len(), Points::MAX);
            return;
        }
        if let [a, b] = self.crossing[..] {
            let bottom = top + 1.0;
            let [a, b] = [a, b].map(|i| self.lines[i as usize]);
            let is_whole = |e: &Line| e.y0 <= top && e.y1 >= bottom;
            // One of them is enough for any rule to be inside, and both to be outside.
            if is_whole(&a) && is_whole(&b) && a.dir + b.dir == 0 {
                return self.find_points_between(&a, &b, top);
            }
        }
        if self.crossing.len() > 2 && self.ordered_points(top, rule) {
            return;
        }
        self.points.clear();
        self.ends.iter_mut().for_each(Vec::clear);
        for i in &self.crossing {
            let e = &self.lines[*i as usize];
            let mut at = [0.0; LINES];
            for (line, (at, shift)) in at.iter_mut().zip(SHIFTS).enumerate() {
                let y = top + (line as f64 + 0.5) / LINES as f64;
                *at = (e.x_at(y) * PER_LINE as f64 - shift).ceil();
            }
            // The first line at or below some height.
            let line = |y: f64| ((y - top) * LINES as f64 - 0.5).ceil().max(0.0) as usize;
            let lines = line(e.y0).min(LINES)..line(e.y1).min(LINES);
            for (ends, at) in self.ends[lines.clone()].iter_mut().zip(&at[lines]) {
                ends.push((*at as i64, e.dir));
            }
        }
        for ends in &mut self.ends {
            if !ends.is_sorted_by_key(|e| e.0) {
                ends.sort_unstable_by_key(|e| e.0);
            }
        }
        self.split_runs();
        let known = |r: &Run| if r.cover >= 1.0 { Points::MAX } else { 0 };
        self.points.extend(self.runs.iter().map(known));
        for (line, ends) in self.ends.iter().enumerate() {
            let mut from = 0;
            let mut winding = 0;
            for (i, &(start, dir)) in ends.iter().enumerate() {
                winding += dir;
                if !inside(rule, winding) {
                    continue;
                }
                // What closes a shape at the right of the area is not here.
                let end = ends.get(i + 1).map_or(i64::MAX, |e| e.0);
                let first = |x: i32| i64::from(x) * PER_LINE;
                while self.runs.get(from).is_some_and(|r| first(r.x1) <= start) {
                    from += 1;
                }
                let runs = self.runs[from..].iter().zip(&mut self.points[from..]);
                for (run, points) in runs {
                    let x = first(run.x0);
                    if x >= end {
                        break;
                    }
                    if run.cover < 1.0 {
                        let (a, b) = ((start - x).max(0), end.saturating_sub(x).min(PER_LINE));
                        let taken = (1u64 << b.max(a)) - (1u64 << a);
                        *points |= taken << (line * PER_LINE as usize);
                    }
                }
            }
        }
    }

    /// If each partial pixel meets just one full-height edge, all four
    /// sample lines have the same ordering. Walk the runs once instead of
    /// building and sorting a separate crossing list for each sample line.
    fn ordered_points(&mut self, top: f64, rule: FillRule) -> bool {
        let mut winding = 0;
        let mut previous = f64::NEG_INFINITY;
        let mut runs = self.runs.iter().peekable();
        for &id in &self.crossing {
            let e = &self.lines[id as usize];
            if e.y0 > top || e.y1 < top + 1.0 {
                return false;
            }
            let a = e.x_at(top);
            let b = e.x_at(top + 1.0);
            let lo = a.min(b).floor();
            if lo < previous {
                return false;
            }
            previous = a.max(b).ceil();
            let before = inside(rule, winding);
            winding += e.dir;
            if before == inside(rule, winding) {
                continue;
            }
            let mut ends = [0i64; SHIFTS.len()];
            for (i, shift) in SHIFTS.into_iter().enumerate() {
                let y = top + (i as f64 + 0.5) / SHIFTS.len() as f64;
                ends[i] = (e.x_at(y) * PER_LINE as f64 - shift).ceil() as i64;
            }
            while let Some(run) = runs.next_if(|run| f64::from(run.x0) < previous) {
                if run.cover >= 1.0 {
                    self.points.push(Points::MAX);
                    continue;
                }
                if run.x1 - run.x0 != 1 || f64::from(run.x0) < lo {
                    return false;
                }
                let first = i64::from(run.x0) * PER_LINE;
                let left = ends.iter().rev().fold(0, |mask, end| {
                    let count = end.saturating_sub(first).clamp(0, PER_LINE);
                    (mask << PER_LINE) | ((1u64 << count) - 1)
                });
                self.points.push(if before { left } else { !left });
            }
        }
        for run in runs {
            if run.cover < 1.0 {
                return false;
            }
            self.points.push(Points::MAX);
        }
        true
    }

    /// The same if there is nothing else than what lies between two lines that cross all of it.
    fn find_points_between(&mut self, a: &Line, b: &Line, top: f64) {
        const LINES: usize = SHIFTS.len();
        let mut ends = [(0, 0); LINES];
        for (line, (ends, shift)) in ends.iter_mut().zip(SHIFTS).enumerate() {
            let y = top + (line as f64 + 0.5) / LINES as f64;
            let at = |e: &Line| (e.x_at(y) * PER_LINE as f64 - shift).ceil() as i64;
            let (a, b) = (at(a), at(b));
            *ends = (a.min(b), a.max(b));
        }
        let points = |x: i32| {
            let first = i64::from(x) * PER_LINE;
            let place = |end: i64| end.saturating_sub(first).clamp(0, PER_LINE);
            ends.iter().rev().fold(0, |points, (from, to)| {
                points << PER_LINE | ((1u64 << place(*to)) - (1u64 << place(*from)))
            })
        };
        // Whole pixels and single partial pixels need no splitting.
        if self.runs.iter().all(|r| r.cover >= 1.0 || r.x1 - r.x0 == 1) {
            self.points.extend(self.runs.iter().map(|r| {
                if r.cover >= 1.0 {
                    Points::MAX
                } else {
                    points(r.x0)
                }
            }));
            return;
        }
        let runs = std::mem::take(&mut self.runs);
        self.split.clear();
        for run in &runs {
            let (from, to) = (i64::from(run.x0) * PER_LINE, i64::from(run.x1) * PER_LINE);
            let is_within = |end: i64| from < end && end < to;
            if run.cover >= 1.0 {
                self.split.push(*run);
                self.points.push(Points::MAX);
            } else if run.x1 - run.x0 > 1 && ends.iter().any(|e| is_within(e.0) || is_within(e.1)) {
                for x0 in run.x0..run.x1 {
                    let x1 = x0 + 1;
                    self.split.push(Run { x0, x1, ..*run });
                    self.points.push(points(x0));
                }
            } else {
                self.split.push(*run);
                self.points.push(points(run.x0));
            }
        }
        self.runs = std::mem::replace(&mut self.split, runs);
    }

    /// Separates the pixels that have the same coverage but not the same points, because the shape
    /// starts or ends between them.
    fn split_runs(&mut self) {
        let has_ends = |run: &Run| {
            let (from, to) = (i64::from(run.x0) * PER_LINE, i64::from(run.x1) * PER_LINE);
            self.ends.iter().any(|ends| {
                let next = ends.partition_point(|e| e.0 <= from);
                ends.get(next).is_some_and(|e| e.0 < to)
            })
        };
        let is_mixed = |run: &Run| run.cover < 1.0 && run.x1 - run.x0 > 1 && has_ends(run);
        if !self.runs.iter().any(is_mixed) {
            return;
        }
        let mut split = std::mem::take(&mut self.split);
        split.clear();
        for run in &self.runs {
            match is_mixed(run) {
                true => split.extend((run.x0..run.x1).map(|x0| Run {
                    x0,
                    x1: x0 + 1,
                    ..*run
                })),
                false => split.push(*run),
            }
        }
        self.split = std::mem::replace(&mut self.runs, split);
    }

    /// Fills `lines` and `sides` with the edges of a band, and `order` with the latter by the row
    /// where they start. All the edges of the band count, because nothing in the result of a row,
    /// to the last bit, must depend on where the area is cut.
    fn find_sides(&mut self, edges: &[Edge], index: Option<&BandIndex>, band: i32) {
        self.lines.clear();
        self.sides.clear();
        let first = band * BAND_ROWS;
        let (top, bottom) = (f64::from(first), f64::from(first + BAND_ROWS));
        let (lines, sides) = (&mut self.lines, &mut self.sides);
        // First line of the current side, its direction, and the height where it goes on.
        let (mut start, mut dir, mut end) = (0, 0, f64::NAN);
        let mut close = |lines: &mut Vec<Line>, start: usize, dir: i32| {
            let range = start as u32..lines.len() as u32;
            let own = &mut lines[start..];
            if dir < 0 {
                own.reverse();
            }
            if let [highest, ..] = own {
                sides.push(Side {
                    at: range.start,
                    end: range.end,
                    dir,
                    first: (highest.y0.floor() as i32).max(first),
                    last: own[own.len() - 1].y1.ceil() as i32,
                });
            }
        };
        let mut add = |e: &Edge| {
            if e.y1 <= top || e.y0 >= bottom {
                return;
            }
            let (from, to) = if e.dir > 0 {
                (e.y0, e.y1)
            } else {
                (e.y1, e.y0)
            };
            if e.dir != dir || from != end {
                close(lines, start, dir);
                (start, dir) = (lines.len(), e.dir);
            }
            end = to;
            lines.push(Line::new(e));
        };
        match index {
            Some(index) => {
                for &i in index.band(band) {
                    add(&edges[i as usize]);
                }
            }
            None => edges.iter().for_each(&mut add),
        }
        close(&mut self.lines, start, dir);
        self.repeats.clear();
        // By first row, and otherwise as they come: neighbours in a contour stay together.
        let mut starts = [0usize; BAND_ROWS as usize + 1];
        for side in &self.sides {
            starts[(side.first - first) as usize + 1] += 1;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        self.order.clear();
        self.order.resize(self.sides.len(), 0);
        for (i, side) in self.sides.iter().enumerate() {
            let at = &mut starts[(side.first - first) as usize];
            self.order[*at] = i as u32;
            *at += 1;
        }
    }

    /// One winding increment per group of coincident, equally directed
    /// edges. A cache miss or collision merely leaves more work to do.
    fn count_repeats(&mut self) {
        let n = self.lines.len();
        let size = n.next_power_of_two().min(1 << 20);
        // Reuse the column counting workspace before sorting pieces.
        let slots = &mut self.starts;
        slots.clear();
        slots.resize(size, u32::MAX);
        self.repeats.resize(n, 1);
        for (i, line) in self.lines.iter().enumerate() {
            let hash = line.x0.to_bits()
                ^ line.x1.to_bits().rotate_left(17)
                ^ line.y0.to_bits().rotate_left(32)
                ^ line.y1.to_bits().rotate_left(49);
            let slot = (hash.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & (size - 1);
            let previous = slots[slot] as usize;
            if let Some(other) = self.lines.get(previous)
                && line.x0 == other.x0 && line.x1 == other.x1
                && line.y0 == other.y0 && line.y1 == other.y1 && line.dir == other.dir
                // One change cannot skip over the packed grid's guard bit.
                && self.repeats[previous] < 64
            {
                self.repeats[previous] += 1;
                self.repeats[i] = 0;
            } else {
                slots[slot] = i as u32;
            }
        }
    }

    /// Leaves in `runs` the coverage of the row between `top` and `bottom`, crossed in any way by the
    /// lines in `crossing`.
    fn row(&mut self, top: f64, bottom: f64, rule: FillRule, area: IRect) {
        self.runs.clear();
        let threshold = DENSE_ROW * area.width();
        // Only the dense integrator takes weighted edges. Clipping and
        // merging can leave too few pieces, in which case cut normally.
        let fold = self.crossing.len() > threshold && self.has_many_heights(top, bottom);
        if fold {
            if self.repeats.is_empty() {
                self.count_repeats();
            }
            self.cut_edges::<true>(top, bottom, area);
        }
        if !fold || self.pieces.len() <= threshold {
            self.cut_edges::<false>(top, bottom, area);
        }
        self.work += (self.crossing.len() + self.pieces.len()) as u64;
        self.sort_pieces(area);
        if self.pieces.len() > threshold && (fold || self.has_many_heights(top, bottom)) {
            return self.dense_row(rule, area);
        }
        self.front.reset();
        let mut x = area.x0;
        let mut outside = 0.0;
        let mut i = 0;
        while i < self.keys.len() {
            let column = (self.keys[i] >> 32) as u32;
            let mut j = i + 1;
            while self.keys.get(j).is_some_and(|k| (k >> 32) as u32 == column) {
                j += 1;
            }
            let at = area.x0 + column as i32;
            if at > x {
                push_run(&mut self.runs, x, at, outside);
            }
            let cover = self.pixel(i, j, rule);
            push_run(&mut self.runs, at, at + 1, cover);
            x = at + 1;
            i = j;
            outside = match self.front.constant() {
                Some(winding) => weight(rule, winding),
                None => self.front.cover(rule),
            };
        }
        if x < area.x1 {
            push_run(&mut self.runs, x, area.x1, outside);
        }
    }

    /// Cuts the active edges at the columns.
    fn cut_edges<const FOLD: bool>(&mut self, top: f64, bottom: f64, area: IRect) {
        self.pieces.clear();
        self.keys.clear();
        let (left, right) = (f64::from(area.x0), f64::from(area.x1));
        let (pieces, keys) = (&mut self.pieces, &mut self.keys);
        let mut push = |column: i32, y0: f64, y1: f64, x0: f64, x1: f64, dir: i32| {
            if y1 > y0 {
                keys.push(((column - area.x0) as u64) << 32 | pieces.len() as u64);
                pieces.push(Piece {
                    y0,
                    y1,
                    x0,
                    x1,
                    dir,
                });
            }
        };
        for i in &self.crossing {
            let e = &self.lines[*i as usize];
            let dir = if FOLD {
                e.dir * i32::from(self.repeats[*i as usize])
            } else {
                e.dir
            };
            if dir == 0 {
                continue;
            }
            let (from, to) = (e.y0.max(top), e.y1.min(bottom));
            let (mut y0, y1) = (from - top, to - top);
            let (xa, xb) = (e.x_at(from), e.x_at(to));
            let (lo, hi) = if xa <= xb { (xa, xb) } else { (xb, xa) };
            if lo >= right {
                continue; // nothing to the right of the area can affect it
            }
            if hi <= left {
                push(area.x0, y0, y1, 0.0, 0.0, dir);
                continue;
            }
            let column = lo.floor();
            if hi <= column + 1.0 && lo >= left {
                push(column as i32, y0, y1, xa - column, xb - column, dir);
                continue;
            }
            let inverse = (e.y1 - e.y0) / (e.x1 - e.x0);
            // Height at which the edge reaches the abscissa `x`.
            let y_at = |x: f64, after: f64| {
                let y = from - top + (x - xa) * inverse;
                y.max(after).min(y1)
            };
            let mut x = xa;
            if xa <= xb {
                if x < left {
                    let y = y_at(left, y0);
                    push(area.x0, y0, y, 0.0, 0.0, dir);
                    (x, y0) = (left, y);
                }
                let mut column = x.floor();
                while column + 1.0 < xb && column < right {
                    let y = y_at(column + 1.0, y0);
                    push(column as i32, y0, y, x - column, 1.0, dir);
                    column += 1.0;
                    (x, y0) = (column, y);
                }
                if column < right {
                    push(column as i32, y0, y1, x - column, xb - column, dir);
                }
            } else {
                if x > right {
                    y0 = y_at(right, y0);
                    x = right;
                }
                let mut column = x.ceil() - 1.0;
                while column > xb && column >= left {
                    let y = y_at(column, y0);
                    push(column as i32, y0, y, x - column, 0.0, dir);
                    (x, y0) = (column, y);
                    column -= 1.0;
                }
                if column >= left {
                    push(column as i32, y0, y1, x - column, xb - column, dir);
                } else {
                    push(area.x0, y0, y1, 0.0, 0.0, dir);
                }
            }
        }
    }

    /// Sorts `keys` by column. The order inside a column does not matter.
    fn sort_pieces(&mut self, area: IRect) {
        if self.keys.is_sorted() {
            return;
        }
        if self.keys.len() < 16 || self.keys.len() < area.width() / 8 {
            self.keys.sort_unstable();
            return;
        }
        self.starts.clear();
        self.starts.resize(area.width() + 1, 0);
        for k in &self.keys {
            self.starts[(k >> 32) as usize + 1] += 1;
        }
        for i in 1..self.starts.len() {
            self.starts[i] += self.starts[i - 1];
        }
        self.sorted.clear();
        self.sorted.resize(self.keys.len(), 0);
        for k in &self.keys {
            let at = &mut self.starts[(k >> 32) as usize];
            self.sorted[*at as usize] = *k;
            *at += 1;
        }
        std::mem::swap(&mut self.keys, &mut self.sorted);
    }

    fn piece(&self, i: usize) -> Piece {
        self.pieces[self.keys[i] as u32 as usize]
    }

    /// Coverage of the pixel whose pieces are `from..to`. Moves the front to its right side.
    fn pixel(&mut self, from: usize, to: usize, rule: FillRule) -> f64 {
        if let (Some(w), 1 | 2) = (self.front.constant(), to - from) {
            let p = self.piece(from);
            if to - from == 1 {
                if p.is_full() {
                    self.front.steps[0].1 = w + p.dir;
                    let m = p.mean();
                    return weight(rule, w) * m + weight(rule, w + p.dir) * (1.0 - m);
                }
            } else {
                let mut p = p;
                let mut q = self.piece(from + 1);
                if p.is_full() && q.is_full() {
                    if p.mean() > q.mean() {
                        (p, q) = (q, p);
                    }
                    if p.x0 <= q.x0 && p.x1 <= q.x1 {
                        let (between, after) = (w + p.dir, w + p.dir + q.dir);
                        self.front.steps[0].1 = after;
                        let (a, b) = (p.mean(), q.mean());
                        return weight(rule, w) * a
                            + weight(rule, between) * (b - a)
                            + weight(rule, after) * (1.0 - b);
                    }
                }
            }
        }
        if to - from <= MAX_CHAIN
            && let Some(cover) = self.chain(from, to, rule)
        {
            return cover;
        }
        self.find_cuts(from, to);
        if to - from > MAX_EXACT_PIECES {
            let cover = if self.cuts.len() <= MAX_EXACT_CUTS {
                self.exact(from, to, rule)
            } else {
                self.sampled(from, to, rule)
            };
            let pieces = &self.pieces;
            let keys = self.keys[from..to].iter();
            self.front.add_all(keys.map(|k| pieces[*k as u32 as usize]));
            return cover;
        }
        let cover = self.exact(from, to, rule);
        for i in from..to {
            let p = self.piece(i);
            self.front.add(p.y0, p.y1, p.dir);
        }
        cover
    }

    /// Pixel whose pieces all have the same direction and lie one below the other, which is what a
    /// contour leaves when it goes through. No horizontal line crosses two of them, so each one
    /// adds its area on its own. Otherwise it returns `None` and changes nothing.
    fn chain(&mut self, from: usize, to: usize, rule: FillRule) -> Option<f64> {
        let n = to - from;
        let mut order = [0u32; MAX_CHAIN];
        let dir = self.piece(from).dir;
        for i in 0..n {
            let id = self.keys[from + i] as u32;
            let p = &self.pieces[id as usize];
            if p.dir != dir {
                return None;
            }
            let mut j = i;
            while j > 0 && self.pieces[order[j - 1] as usize].y0 > p.y0 {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = id;
        }
        let order = &order[..n];
        let pieces = &self.pieces;
        let piece = |i: u32| &pieces[i as usize];
        if order.windows(2).any(|p| piece(p[0]).y1 > piece(p[1]).y0) {
            return None;
        }
        let cover = match self.front.constant() {
            Some(w) => {
                let (before, after) = (weight(rule, w), weight(rule, w + dir));
                let right = |i: &u32| (piece(*i).y1 - piece(*i).y0) * (1.0 - piece(*i).mean());
                before + (after - before) * order.iter().map(right).sum::<f64>()
            }
            None => {
                let start = self.front.cover(rule);
                let single = |i: &u32| self.change(piece(*i), rule);
                start + order.iter().map(single).sum::<f64>()
            }
        };
        let mut i = 0;
        while i < n {
            let (y0, mut y1) = (piece(order[i]).y0, piece(order[i]).y1);
            i += 1;
            while i < n && piece(order[i]).y0 == y1 {
                y1 = piece(order[i]).y1;
                i += 1;
            }
            self.front.add(y0, y1, dir);
        }
        Some(cover)
    }

    /// What a piece changes in the coverage of a pixel where no other one is at its height.
    fn change(&self, p: &Piece, rule: FillRule) -> f64 {
        let mut change = 0.0;
        for (i, &(start, w)) in self.front.steps.iter().enumerate() {
            let (lo, hi) = (start.max(p.y0), self.front.end(i).min(p.y1));
            let (before, after) = (weight(rule, w), weight(rule, w + p.dir));
            if lo < hi && before != after {
                let mean = 0.5 * (p.x_at(lo) + p.x_at(hi));
                change += (after - before) * (hi - lo) * (1.0 - mean);
            }
        }
        change
    }

    /// Fills `cuts` with the heights at which something changes in a pixel.
    fn find_cuts(&mut self, from: usize, to: usize) {
        self.cuts.clear();
        self.cuts.extend(self.front.steps.iter().map(|s| s.0));
        self.cuts.push(1.0);
        for i in from..to {
            let p = self.piece(i);
            self.cuts.extend([p.y0, p.y1]);
        }
        self.cuts.sort_unstable_by(f64::total_cmp);
        self.cuts.dedup_by(|b, a| *b - *a <= 1e-12);
    }

    /// Whether the edges of a row start or end at too many heights to cut it at all of them.
    fn has_many_heights(&mut self, top: f64, bottom: f64) -> bool {
        self.cuts.clear();
        for &i in &self.crossing {
            let line = &self.lines[i as usize];
            for y in [line.y0, line.y1] {
                if y > top && y < bottom && !self.cuts.contains(&y) {
                    if self.cuts.len() == MAX_EXACT_CUTS {
                        return true;
                    }
                    self.cuts.push(y);
                }
            }
        }
        false
    }

    /// Pixel cut at every vertex and crossing.
    fn exact(&mut self, from: usize, to: usize, rule: FillRule) -> f64 {
        self.coming.clear();
        for k in &self.keys[from..to] {
            let p = self.pieces[*k as u32 as usize];
            let inverse = 1.0 / (p.y1 - p.y0);
            self.coming.push((p, inverse));
        }
        self.coming
            .sort_unstable_by(|a, b| a.0.y0.total_cmp(&b.0.y0));
        self.crossed.clear();
        let mut next = 0;
        let mut crossings = MAX_CROSSINGS;
        let mut cover = 0.0;
        let mut step = 0;
        for i in 1..self.cuts.len() {
            let (y0, y1) = (self.cuts[i - 1], self.cuts[i]);
            // Heights closer than the tolerance of the cuts are at one side of the middle.
            let mid = 0.5 * (y0 + y1);
            while self.front.end(step) <= mid && step + 1 < self.front.steps.len() {
                step += 1;
            }
            let winding = self.front.steps[step].1;
            self.crossed.retain(|p| p.0.y1 > mid);
            while let Some(p) = self.coming.get(next).filter(|p| p.0.y0 < mid) {
                self.crossed.extend((p.0.y1 > mid).then_some(*p));
                next += 1;
            }
            self.work += self.crossed.len() as u64 / 4;
            self.pending.clear();
            self.pending.push((y0, y1));
            while let Some((y0, y1)) = self.pending.pop() {
                self.collect(y0, y1);
                let crossing = self.items.windows(2).find_map(|p| {
                    let (d0, d1) = (p[1].0 - p[0].0, p[1].1 - p[0].1);
                    // Order lost at the top or at the bottom by a visible amount.
                    (d0 < -1e-7 || d1 < -1e-7).then(|| y0 + (y1 - y0) * (d0 / (d0 - d1)))
                });
                match crossing {
                    Some(y) if crossings > 0 && y > y0 + 1e-9 && y < y1 - 1e-9 => {
                        crossings -= 1;
                        self.pending.push((y0, y));
                        self.pending.push((y, y1));
                    }
                    _ => cover += (y1 - y0) * slab(&self.items, winding, rule),
                }
            }
        }
        self.work += (MAX_CROSSINGS - crossings) as u64;
        cover
    }

    /// Fills `items` with the pieces that cross a slab without vertices, from left to right.
    fn collect(&mut self, y0: f64, y1: f64) {
        self.items.clear();
        self.items.extend(self.crossed.iter().map(|(p, inverse)| {
            let x_at = |y: f64| p.x0 + (p.x1 - p.x0) * ((y - p.y0) * inverse);
            (x_at(y0), x_at(y1), p.dir)
        }));
        if self.items.len() > 1 {
            self.items
                .sort_unstable_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
        }
    }

    /// Pixel with many pieces: average of its coverage along some horizontal lines.
    fn sampled(&mut self, from: usize, to: usize, rule: FillRule) -> f64 {
        let (mut height_sum, mut dx10, mut dx25, mut dx50) = (0.0, 0.0, 0.0, 0.0);
        for k in &self.keys[from..to] {
            let p = &self.pieces[*k as u32 as usize];
            let dy = p.y1 - p.y0;
            let dx = (p.x1 - p.x0).abs();
            height_sum += dy;
            if dx > 10.0 * dy {
                dx10 += dx;
                if dx > 25.0 * dy {
                    dx25 += dx;
                    if dx > 50.0 * dy {
                        dx50 += dx;
                    }
                }
            }
        }
        let lines = scan_lines(to - from, height_sum, dx10, dx25, dx50, 1.0);
        self.bucket_lines(from, to, lines);
        let mut cover = 0.0;
        let mut step = 0;
        for line in 0..lines {
            while sample_index(self.front.end(step), lines as f64) <= line
                && step + 1 < self.front.steps.len()
            {
                step += 1;
            }
            let mut winding = self.front.steps[step].1;
            cover += sweep_line(&mut self.line_crossings[line], rule, &mut winding);
        }
        cover / lines as f64
    }

    /// Scatters pieces `from..to` into per-scanline crossing buckets for `lines` horizontal lines.
    fn bucket_lines(&mut self, from: usize, to: usize, lines: usize) {
        const FP_SHIFT: u32 = 40;
        const FP_ONE: f64 = (1u64 << FP_SHIFT) as f64;
        const FP_MAX: i64 = 1i64 << FP_SHIFT;
        if self.line_crossings.len() < lines {
            self.line_crossings.resize_with(lines, Vec::new);
        }
        for bucket in &mut self.line_crossings[..lines] {
            bucket.clear();
        }
        // Pre-sort the pixel's pieces once by midpoint x so every scanline bucket is nearly sorted
        // and `sort_unstable` (driftsort) finishes in near-linear time.
        self.pixel_order.clear();
        for &k in &self.keys[from..to] {
            let idx = k as u32;
            let p = &self.pieces[idx as usize];
            let xmid = (((p.x0 + p.x1) * 0.5).clamp(0.0, 1.0) * 16_777_216.0) as u32;
            self.pixel_order
                .push((u64::from(xmid) << 32) | u64::from(idx));
        }
        self.pixel_order.sort_unstable();
        let lf = lines as f64;
        let inv_l = 1.0 / lf;
        let mut total = 0u64;
        for &entry in &self.pixel_order {
            let p = &self.pieces[entry as u32 as usize];
            let dir_bit = u32::from(p.dir > 0);
            if p.y0 == 0.0 && p.y1 == 1.0 {
                total += lines as u64;
                let slope = p.x1 - p.x0;
                let mut x_fp = ((p.x0 + 0.5 * inv_l * slope).clamp(0.0, 1.0) * FP_ONE) as i64;
                let step_fp = (slope * inv_l * FP_ONE) as i64;
                for bucket in &mut self.line_crossings[..lines] {
                    let q = (x_fp.clamp(0, FP_MAX) >> 16) as u32;
                    bucket.push(q << 1 | dir_bit);
                    x_fp += step_fp;
                }
                continue;
            }
            let l0 = sample_index(p.y0, lf);
            let l1 = sample_index(p.y1, lf);
            if l0 >= l1 {
                continue;
            }
            total += (l1 - l0) as u64;
            let inv_h = 1.0 / (p.y1 - p.y0);
            let slope = (p.x1 - p.x0) * inv_h;
            let y0 = (l0 as f64 + 0.5) * inv_l;
            let mut x_fp = ((p.x0 + (y0 - p.y0) * slope).clamp(0.0, 1.0) * FP_ONE) as i64;
            let step_fp = (slope * inv_l * FP_ONE) as i64;
            for bucket in &mut self.line_crossings[l0..l1] {
                let q = (x_fp.clamp(0, FP_MAX) >> 16) as u32;
                bucket.push(q << 1 | dir_bit);
                x_fp += step_fp;
            }
        }
        self.work += total / 8;
    }

    /// Integrate one crowded pixel without sorting the crossings of every line.
    /// Each byte counts the winding change from the start of its word to one
    /// horizontal sample. A crossing updates the remaining bytes in one add.
    /// Bit seven is a guard: on overflow we retry with full-width crossings
    /// before touching the fronts. The extra word carries changes at x = 1.
    #[inline(never)]
    fn grid(&mut self, from: usize, to: usize, rule: FillRule, fronts: &mut [i32]) -> Option<f64> {
        let lines = fronts.len();
        self.samples.resize(lines, [BIAS; WORDS + 1]);
        self.samples.as_flattened_mut().fill(BIAS);
        let mut overflow = 0;
        let total = scatter(
            &self.pieces,
            &self.keys[from..to],
            &mut self.samples,
            |row, bin, dir| {
                let word = &mut row[bin / 8];
                let change = (i64::from(dir) as u64).wrapping_mul(ONES);
                *word = word.wrapping_add(change << (8 * (bin % 8)));
                overflow |= *word;
            },
        );
        if overflow & HIGH != 0 {
            return None;
        }
        self.work += total as u64 / 8;
        Some(self.sum_grid(rule, fronts))
    }

    fn sum_grid(&self, rule: FillRule, fronts: &mut [i32]) -> f64 {
        const LO: u64 = 0x00ff_00ff_00ff_00ff;
        const PAIR_SUM: u64 = 0x0001_0001_0001_0001;
        let mut covered = 0u32;
        match rule {
            FillRule::NonZero => {
                for (row, front) in self.samples.iter().zip(fronts) {
                    let mut w = *front;
                    let mut hits = 0u64;
                    for &word in &row[..WORDS] {
                        // A byte represents zero iff it equals the bias minus the
                        // incoming winding. 128 cannot occur in a valid word.
                        let target = ((64 - w) as u32).min(128);
                        let diff = word ^ (u64::from(target) * ONES);
                        hits += (((diff & !HIGH) + !HIGH) | diff) >> 7 & ONES;
                        w += (word >> 56) as i32 - 64;
                    }
                    *front = w + (row[WORDS] >> 56) as i32 - 64;
                    let pairs = (hits & LO) + ((hits >> 8) & LO);
                    covered += (pairs.wrapping_mul(PAIR_SUM) >> 48) as u32;
                }
            }
            FillRule::EvenOdd => {
                for (row, front) in self.samples.iter().zip(fronts) {
                    let mut w = *front;
                    let mut hits = 0u64;
                    for &word in &row[..WORDS] {
                        hits += (word ^ ((w as u64 & 1) * ONES)) & ONES;
                        w += (word >> 56) as i32 - 64;
                    }
                    *front = w + (row[WORDS] >> 56) as i32 - 64;
                    let pairs = (hits & LO) + ((hits >> 8) & LO);
                    covered += (pairs.wrapping_mul(PAIR_SUM) >> 48) as u32;
                }
            }
        }
        covered as f64 / BINS as f64
    }

    /// Concentrated crossings can exhaust a packed counter. Accumulate
    /// differences with full-width counters on exactly the same sample grid.
    fn wide_grid(&mut self, from: usize, to: usize, rule: FillRule, fronts: &mut [i32]) -> f64 {
        self.wide.resize(fronts.len(), [0; BINS + 1]);
        self.wide.fill([0; BINS + 1]);
        let total = scatter(
            &self.pieces,
            &self.keys[from..to],
            &mut self.wide,
            |row, bin, dir| {
                row[bin] += dir;
            },
        );
        self.work += total as u64 / 8;
        sum_wide(&self.wide, rule, fronts)
    }

    /// Row in which nearly every pixel has many pieces.
    fn dense_row(&mut self, rule: FillRule, area: IRect) {
        let (mut height_sum, mut dx10, mut dx25, mut dx50) = (0.0, 0.0, 0.0, 0.0);
        for p in &self.pieces {
            let dy = (p.y1 - p.y0) * f64::from(p.dir.abs());
            let dx = (p.x1 - p.x0).abs() * f64::from(p.dir.abs());
            height_sum += dy;
            if dx > 10.0 * dy {
                dx10 += dx;
                if dx > 25.0 * dy {
                    dx25 += dx;
                    if dx > 50.0 * dy {
                        dx50 += dx;
                    }
                }
            }
        }
        let width = area.width() as f64;
        let average = (height_sum / width).ceil().max(1.0) as usize;
        // The grid trades horizontal precision for more lines, particularly
        // where shallow edges would otherwise fall between successive samples.
        const MAX_LINES: usize = 160;
        let desired = if dx50 > 0.06 * height_sum {
            MAX_LINES
        } else if dx25 > 0.06 * height_sum {
            112
        } else if dx10 > 0.06 * height_sum {
            96
        } else {
            88
        };
        let lines = desired.min((LINE_BUDGET / average).max(LINES.0));
        let mut fronts = [0i32; MAX_LINES];
        let fronts = &mut fronts[..lines];
        let mut x = area.x0;
        let mut i = 0;
        let inv_l = 1.0 / lines as f64;
        while i < self.keys.len() {
            let column = (self.keys[i] >> 32) as u32;
            let mut j = i + 1;
            while self.keys.get(j).is_some_and(|k| (k >> 32) as u32 == column) {
                j += 1;
            }
            let at = area.x0 + column as i32;
            if at > x {
                let inside_lines = fronts.iter().filter(|&&w| inside(rule, w)).count();
                push_run(&mut self.runs, x, at, inside_lines as f64 * inv_l);
            }
            // The sparse buckets encode only the sign of a crossing.
            let simple = j - i < DENSE_ROW && (i..j).all(|k| self.piece(k).dir.abs() == 1);
            let cover = if simple {
                self.bucket_lines(i, j, lines);
                let mut cover = 0.0;
                for (line, front) in fronts.iter_mut().enumerate() {
                    cover += sweep_line(&mut self.line_crossings[line], rule, front);
                }
                cover
            } else {
                self.grid(i, j, rule, fronts)
                    .unwrap_or_else(|| self.wide_grid(i, j, rule, fronts))
            };
            push_run(&mut self.runs, at, at + 1, cover * inv_l);
            x = at + 1;
            i = j;
        }
        if x < area.x1 {
            let inside_lines = fronts.iter().filter(|&&w| inside(rule, w)).count();
            push_run(&mut self.runs, x, area.x1, inside_lines as f64 * inv_l);
        }
    }
}

/// Lines inside, from the winding changes at the bins of each one. The last entry carries the
/// changes at x = 1.
fn sum_wide<const N: usize>(rows: &[[i32; N]], rule: FillRule, fronts: &mut [i32]) -> f64 {
    let mut covered = 0u32;
    for (row, front) in rows.iter().zip(fronts) {
        let mut w = *front;
        for &delta in &row[..N - 1] {
            w += delta;
            covered += u32::from(inside(rule, w));
        }
        *front = w + row[N - 1];
    }
    f64::from(covered) / (N - 1) as f64
}

/// Part of an edge in a band, relative to its top left corner.
struct Crossing {
    /// Abscissa where it starts.
    x: f64,
    slope: f64,
    dir: i32,
}

/// Spans and areas of a row of `sample_band`.
struct BandRow {
    columns: Vec<Vec<Span>>,
    /// What the edges change in the integral of the winding number over each pixel, with respect
    /// to the one on its left. The last two entries are what goes out of the area on the right.
    areas: Vec<f64>,
    width: usize,
    /// Lines in the row.
    lines: f64,
    spans: usize,
    /// Pixels that the edges cross.
    steps: u64,
}

impl BandRow {
    const MAX_SPANS: usize = 4_000_000;

    fn clear(&mut self) {
        for column in &mut self.columns[..self.width] {
            column.clear();
        }
        self.areas.clear();
        self.areas.resize(self.width + 2, 0.0);
        (self.spans, self.steps) = (0, 0);
    }

    /// First line at or below some height.
    #[inline(always)]
    fn line(&self, y: f64) -> i32 {
        (y * self.lines + 0.5) as i32
    }

    /// Adds an edge that crosses the whole row, from `x` at its top.
    #[inline(always)]
    fn add_whole(&mut self, e: &Crossing, x: f64) -> bool {
        self.add(e, x, 0.0, 1.0)
    }

    /// Adds the part of an edge between two heights of the row, given its abscissa at the first
    /// one. The area is exact: the edge is cut at the columns, wherever the lines are. Returns
    /// whether there is still room.
    #[inline(always)]
    fn add(&mut self, e: &Crossing, x: f64, top: f64, bottom: f64) -> bool {
        let last = self.width as f64;
        let a = x.clamp(0.0, last);
        let b = (x + (bottom - top) * e.slope).clamp(0.0, last);
        let dir = f64::from(e.dir);
        let (from, to) = (self.line(top), self.line(bottom));
        let step = e.slope / self.lines;
        // Abscissa of the line zero.
        let origin = x + (0.5 / self.lines - top) * e.slope;
        let (mut col, end) = (a as usize, b as usize);
        if col == end {
            self.piece(
                col,
                (bottom - top) * dir,
                0.5 * (a + b),
                (from, to),
                (origin, step),
                e.dir,
            );
            self.steps += 1;
            return self.spans <= Self::MAX_SPANS;
        }
        let inverse = 1.0 / e.slope;
        let (mut y, mut at, mut line) = (top, a, from);
        self.steps += 1;
        while col != end {
            // The side by which it leaves the column.
            let (side, next) = if end > col {
                (col + 1, col + 1)
            } else {
                (col, col - 1)
            };
            let side = side as f64;
            let down = (top + (side - x) * inverse).clamp(y, bottom);
            let until = self.line(down);
            self.piece(
                col,
                (down - y) * dir,
                0.5 * (at + side),
                (line, until),
                (origin, step),
                e.dir,
            );
            (y, at, line, col) = (down, side, until, next);
            self.steps += 1;
        }
        self.piece(
            col,
            (bottom - y) * dir,
            0.5 * (at + b),
            (line, to),
            (origin, step),
            e.dir,
        );
        self.spans <= Self::MAX_SPANS
    }

    /// Part of an edge in a column.
    #[inline(always)]
    fn piece(
        &mut self,
        col: usize,
        height: f64,
        mean: f64,
        (from, to): (i32, i32),
        (origin, step): (f64, f64),
        dir: i32,
    ) {
        let left = height * (mean - col as f64);
        if let Some([own, next]) = self.areas.get_mut(col..col + 2) {
            *own += height - left;
            *next += left;
        }
        if from >= to || col >= self.width {
            return;
        }
        let Some(column) = self.columns.get_mut(col) else {
            return;
        };
        self.spans += 1;
        if column.len() == column.capacity() {
            column.reserve_exact((column.len() / 2).max(32));
        }
        // What is added before rounding down goes from zero to one bin along the row, so that an
        // upright edge does not round the same way in every line.
        let turn = (1i32 << FRACTION) as f64 / self.lines;
        let at = (origin - col as f64 + f64::from(from) * step) * Span::SCALE
            + (f64::from(from) + 0.5) * turn;
        let step = step * Span::SCALE + turn;
        let end = at + f64::from(to - 1 - from) * step;
        let (mut at, mut step) = (at as i32, step as i32);
        if at < 0 || !(1.0..Span::END).contains(&end) {
            // Only rounding takes it out of the pixel.
            let middle = 0.5 * (f64::from(at) + end);
            (at, step) = (middle.clamp(0.0, Span::END - 1.0) as i32, 0);
        }
        column.push(Span {
            at,
            step,
            start: from as u8,
            last: (to - 1) as u8,
            dir: dir as i8,
        });
    }
}

/// Lines of a band that are added up at the same time.
const LANES: usize = 32;
/// Samples along each of them in a pixel. They cost little next to the crossings.
const BAND_BINS: usize = 1024;
/// Fractional bits of the position of a crossing, in bins.
const FRACTION: u32 = 30 - BAND_BINS.ilog2();
/// Limit of lines per row of pixels in a band.
const MAX_BAND_LINES: usize = 256;
/// Standard error of a pixel that is enough, for each line that it has taken. No image tells a
/// quarter of a level of gray, which is what it allows with all of them.
const TOLERANCE: f64 = 5.5e-4 / 128.0;
/// Winding changes of a pixel at each bin along some of its lines. With the lines side by side,
/// a step to the next bin is one addition for all of them.
type Tile = [[i16; LANES]; TILE];
/// The bin after the last one takes what lies at the right side of the pixel, and is not added up.
/// The rest are never used, but with them no index needs to be checked.
const TILE: usize = (1 << (32 - FRACTION)) + 1;
const PLACES: usize = (TILE - 1) * LANES;

/// Sums over the samples of a line in a pixel.
#[derive(Clone, Copy, Default)]
struct LineSum {
    /// How many are inside.
    hits: i32,
    /// Their winding numbers.
    winding: i32,
}

/// One value for each line of a tile. In small arrays, the compiler keeps each in a register.
type Lanes = [[i16; 8]; LANES / 8];

/// Adds up the lines of a tile, given the winding number at the left side of each. Leaves it clear.
/// No line may overflow after `group` samples.
fn sum_tile<'a>(
    tile: &mut Tile,
    group: usize,
    rule: FillRule,
    fronts: impl Iterator<Item = &'a i32>,
    sums: impl Iterator<Item = &'a mut Option<LineSum>>,
) {
    let mut windings: Lanes = Default::default();
    for (w, front) in windings.as_flattened_mut().iter_mut().zip(fronts) {
        *w = *front as i16;
    }
    let (bins, right) = tile.split_at_mut(BAND_BINS);
    right[0] = [0; LANES];
    let mut found = [LineSum::default(); LANES];
    for rows in bins.chunks_mut(group) {
        let (hits, totals) = match rule {
            FillRule::NonZero => sum_rows(rows, &mut windings, |w| i16::from(w != 0)),
            FillRule::EvenOdd => sum_rows(rows, &mut windings, |w| w & 1),
        };
        let added = hits.as_flattened().iter().zip(totals.as_flattened());
        for (sum, (hits, winding)) in found.iter_mut().zip(added) {
            sum.hits += i32::from(*hits);
            sum.winding += i32::from(*winding);
        }
    }
    sums.zip(found).for_each(|(sum, found)| *sum = Some(found));
}

/// Moves `windings` through some rows of a tile, and clears them. Returns, for each line, how
/// many samples are inside and the sum of their winding numbers. Apart from what converts them to
/// other types, because otherwise the compiler takes them one by one.
#[inline(never)]
fn sum_rows(
    rows: &mut [[i16; LANES]],
    windings: &mut Lanes,
    inside: impl Fn(i16) -> i16,
) -> (Lanes, Lanes) {
    let mut w = *windings;
    let mut hits: Lanes = Default::default();
    let mut totals: Lanes = Default::default();
    for row in rows {
        let (changes, _) = row.as_chunks::<8>();
        for (part, changes) in changes.iter().enumerate() {
            for i in 0..8 {
                w[part][i] = w[part][i].wrapping_add(changes[i]);
            }
            for i in 0..8 {
                totals[part][i] = totals[part][i].wrapping_add(w[part][i]);
            }
            for i in 0..8 {
                hits[part][i] = hits[part][i].wrapping_add(inside(w[part][i]));
            }
        }
        *row = [0; LANES];
    }
    *windings = w;
    (hits, totals)
}

/// Coverage of a pixel from the sums of its lines and the exact integral of its winding number.
///
/// The integral of the winding number is known without sampling it, so the error of the samples
/// in it is known too. Both functions jump at the same edges, those that nothing else covers, and
/// so do their errors, in a proportion that shows in how both change from one line to the next.
/// Taking that part out leaves the result exact (up to the fixed point) where nothing overlaps,
/// and touches nothing where the edges do not show.
///
/// Also returns an estimate of the variance of the result.
fn correct<'a>(lines: impl Iterator<Item = &'a LineSum>, area: f64) -> (f64, f64) {
    let (mut hits, mut winding, mut count) = (0i64, 0i64, 0i32);
    let (mut both, mut square, mut own) = (0.0, 0.0, 0.0);
    let mut previous: Option<&LineSum> = None;
    for line in lines {
        hits += i64::from(line.hits);
        winding += i64::from(line.winding);
        count += 1;
        if let Some(previous) = previous {
            let hits = f64::from(line.hits - previous.hits);
            let winding = f64::from(line.winding - previous.winding);
            both += hits * winding;
            square += winding * winding;
            own += hits * hits;
        }
        previous = Some(line);
    }
    let samples = f64::from(count) * BAND_BINS as f64;
    let cover = hits as f64 / samples;
    let missing = area - winding as f64 / samples;
    // From the squares of the changes to the variance of the mean of all the lines, as if they had
    // nothing to do with each other.
    let scale = 0.5 / (f64::from(count - 1) * f64::from(count) * (BAND_BINS * BAND_BINS) as f64);
    if both == 0.0 || square == 0.0 {
        return (cover, own * scale + missing * missing);
    }
    let beta = (both / square).clamp(-1.0, 1.0);
    let rest = (own - beta * (2.0 * both - beta * square)).max(0.0);
    // The proportion is not exact either.
    let error = rest * (scale + missing * missing / square);
    ((cover + beta * missing).clamp(0.0, 1.0), error)
}

/// A run of crossings in one pixel, in fixed point with 20 fractional bits per bin.
#[derive(Clone, Copy)]
struct Span {
    at: i32,
    step: i32,
    start: u8,
    last: u8,
    dir: i8,
}

impl Span {
    const SCALE: f64 = (1u32 << 30) as f64;
    /// Past the last place, at the right side of the pixel.
    const END: f64 = Self::SCALE + (1u32 << FRACTION) as f64;

    /// Lines that it crosses.
    fn lines(&self) -> std::ops::Range<usize> {
        usize::from(self.start)..usize::from(self.last) + 1
    }

    /// Adds the crossings with the lines of a tile: one of each `1 << shift` from line `first`.
    /// Returns how many there are.
    fn scatter_tile(spans: &[Self], tile: &mut Tile, first: usize, shift: u32) -> usize {
        let first = first as i32;
        let round = (1 << shift) - 1;
        let mut total = 0;
        for span in spans {
            let (start, last) = (i32::from(span.start), i32::from(span.last));
            let from = (start + round - first) >> shift;
            let to = (last + round + 1 - first) >> shift;
            if from >= to {
                continue;
            }
            total += (to - from) as usize;
            let skipped = (from << shift) + first - start;
            let mut at = span.at.wrapping_add(span.step.wrapping_mul(skipped));
            let step = span.step.wrapping_mul(1 << shift);
            let dir = i16::from(span.dir);
            let (mut lane, end) = (from as usize, to as usize);
            while lane + 8 <= end {
                add_lanes::<8>(tile, lane, &mut at, step, dir);
                lane += 8;
            }
            if lane + 4 <= end {
                add_lanes::<4>(tile, lane, &mut at, step, dir);
                lane += 4;
            }
            while lane < end {
                add_lanes::<1>(tile, lane, &mut at, step, dir);
                lane += 1;
            }
        }
        total
    }

    #[inline(always)]
    fn scatter<T>(
        spans: &[Self],
        rows: &mut [T],
        mut add: impl FnMut(&mut T, usize, i32),
    ) -> usize {
        let mut total = 0;
        for span in spans {
            let mut at = span.at;
            let dir = i32::from(span.dir);
            let slice = &mut rows[span.lines()];
            total += slice.len();
            let mut visit = |row: &mut T| {
                let bin = (at >> FRACTION).clamp(0, BAND_BINS as i32);
                add(row, bin as usize, dir);
                at = at.wrapping_add(span.step);
            };
            let (groups, tail) = slice.as_chunks_mut::<4>();
            for [a, b, c, d] in groups {
                visit(a);
                visit(b);
                visit(c);
                visit(d);
            }
            for row in tail {
                visit(row);
            }
        }
        total
    }
}

/// Adds `dir` at the places where an edge crosses `N` lines of a tile, and moves `at` to the next one.
#[inline(always)]
fn add_lanes<const N: usize>(tile: &mut Tile, lane: usize, at: &mut i32, step: i32, dir: i16) {
    // Counting from the first lane, all the places are known to be in the tile.
    let Some(places) = tile
        .as_flattened_mut()
        .get_mut(lane..)
        .and_then(|t| t.first_chunk_mut::<PLACES>())
    else {
        return;
    };
    for i in 0..N {
        let bin = (*at as u32 >> FRACTION) as usize;
        let change = &mut places[(bin * LANES + i) & (PLACES - 1)];
        *change = change.wrapping_add(dir);
        *at = at.wrapping_add(step);
    }
}

// One byte per sample. Keep fewer than 256 words so their per-byte
// counts can be added without carrying into the next byte.
const ONES: u64 = 0x0101_0101_0101_0101;
const HIGH: u64 = ONES * 128;
const BIAS: u64 = ONES * 64;
const WORDS: usize = 64;
const BINS: usize = WORDS * 8;
/// The sampling phase rotates by an odd multiple of 1/256 per line, so vertical edges need not
/// round the same way every time.
const PHASE: u32 = 159 << 24;

#[inline(always)]
fn scatter<T>(
    pieces: &[Piece],
    keys: &[u64],
    rows: &mut [T],
    mut add: impl FnMut(&mut T, usize, i32),
) -> usize {
    let lines = rows.len();
    let lf = lines as f64;

    let mut total = 0;
    for &key in keys {
        let p = &pieces[key as u32 as usize];
        let start = sample_index(p.y0, lf);
        let end = sample_index(p.y1, lf);
        if start >= end {
            continue;
        }
        let dx = (p.x1 - p.x0) / ((p.y1 - p.y0) * lf);
        let x = p.x0 + (start as f64 + 0.5 - p.y0 * lf) * dx;
        const SCALE: f64 = BINS as f64 * (1u64 << 32) as f64;
        let mut at = (x * SCALE) as i64;
        let step = (dx * SCALE) as i64;

        let mut phase = (start as u32).wrapping_mul(PHASE) | (1 << 23);
        let dir = p.dir;
        let mut visit = |row: &mut T| {
            let bin = (at.wrapping_add(i64::from(phase)) >> 32).clamp(0, BINS as i64) as usize;
            phase = phase.wrapping_add(PHASE);
            add(row, bin, dir);
            at = at.wrapping_add(step);
        };
        // Independent rows let the CPU overlap the indexed loads.
        let (groups, tail) = rows[start..end].as_chunks_mut::<4>();
        for [a, b, c, d] in groups {
            visit(a);
            visit(b);
            visit(c);
            visit(d);
        }
        for row in tail {
            visit(row);
        }
        total += end - start;
    }
    total
}

/// First midpoint at or below y, in a half-open piece. Use the same
/// rounding at shared boundaries even if the adjacent pixel retries.
fn sample_index(y: f64, lines: f64) -> usize {
    (y * lines - 0.5).ceil() as usize
}

/// Number of horizontal scanlines for `pieces` whose vertical and shallow-horizontal spans are
/// `(height_sum, dx10, dx25, dx50)`. Shallow pieces (`|dx/dy| >> 1`) have narrow vertical extent
/// relative to their horizontal span and require finer vertical sampling to avoid aliasing.
fn scan_lines(
    pieces: usize,
    height_sum: f64,
    dx10: f64,
    dx25: f64,
    dx50: f64,
    width: f64,
) -> usize {
    let base = height_sum.max(1.0);
    let per_pixel = (pieces as f64 / width).ceil().max(1.0) as usize;
    let standard = (8192 / per_pixel).clamp(20, 64);
    let shallow = if dx50 > 0.06 * base {
        128
    } else if dx25 > 0.06 * base {
        48
    } else if dx10 > 0.06 * base {
        32
    } else {
        20
    };
    let avg_per_line = (height_sum / width).ceil().max(1.0) as usize;
    let cap = (LINE_BUDGET / avg_per_line).clamp(LINES.0, LINES.1);
    standard.max(shallow).min(cap).max(LINES.0)
}

/// Fraction inside of a horizontal scanline from its fixed-point crossings. `winding` is the
/// winding number at its start, and becomes the one at its end.
fn sweep_line(crossings: &mut [u32], rule: FillRule, winding: &mut i32) -> f64 {
    const ONE: u32 = 1u32 << 24;
    if crossings.is_empty() {
        return weight(rule, *winding);
    }
    crossings.sort_unstable();
    let mut covered = 0u32;
    let mut at = 0u32;
    let mut w = *winding;
    match rule {
        FillRule::NonZero => {
            for &c in crossings.iter() {
                let x = c >> 1;
                if w != 0 {
                    covered += x - at;
                }
                at = x;
                w += ((c & 1) as i32) * 2 - 1;
            }
            if w != 0 {
                covered += ONE - at;
            }
        }
        FillRule::EvenOdd => {
            for &c in crossings.iter() {
                let x = c >> 1;
                if w & 1 != 0 {
                    covered += x - at;
                }
                at = x;
                w += ((c & 1) as i32) * 2 - 1;
            }
            if w & 1 != 0 {
                covered += ONE - at;
            }
        }
    }
    *winding = w;
    f64::from(covered) * (1.0 / ONE as f64)
}

/// Mean coverage of a slab crossed by `items`, which do not cross each other.
fn slab(items: &[(f64, f64, i32)], mut winding: i32, rule: FillRule) -> f64 {
    let (mut cover, mut at) = (0.0, 0.0);
    for (x0, x1, dir) in items {
        let mean = 0.5 * (x0 + x1);
        cover += weight(rule, winding) * (mean - at);
        at = mean;
        winding += dir;
    }
    cover + weight(rule, winding) * (1.0 - at)
}

pub(crate) fn push_run(runs: &mut Vec<Run>, x0: i32, x1: i32, cover: f64) {
    let cover = match cover {
        // Rounding residues.
        c if c < 1e-9 => return,
        c if c > 1.0 - 1e-9 => 1.0,
        c => c as f32,
    };
    match runs.last_mut() {
        Some(last) if last.x1 == x0 && last.cover == cover => last.x1 = x1,
        _ => runs.push(Run { x0, x1, cover }),
    }
}

/// Calls `f` with the pixels that two rows share and the product of their coverages.
pub(crate) fn intersect_runs(a: &[Run], b: &[Run], mut f: impl FnMut(Run)) {
    let (mut i, mut j) = (0, 0);
    while let (Some(p), Some(q)) = (a.get(i), b.get(j)) {
        let (x0, x1) = (p.x0.max(q.x0), p.x1.min(q.x1));
        if x0 < x1 {
            let cover = p.cover * q.cover;
            if cover > 0.0 {
                f(Run { x0, x1, cover });
            }
        }
        if p.x1 <= q.x1 {
            i += 1;
        } else {
            j += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_points_of_a_box_are_those_of_its_edges() {
        let mut scanner = Scanner::default();
        for (x0, y0, x1, y1) in [
            (0.1, 0.2, 1.7, 1.9),
            (0.3, 0.3, 0.62, 0.62),
            (0.0, 0.0, 2.0, 2.0),
            (0.95, 0.05, 1.05, 1.95),
        ] {
            for (x, y) in [(0, 0), (-7, 13)] {
                let (left, top) = (f64::from(x), f64::from(y));
                let b = Rect::new(x0 + left, y0 + top, x1 + left, y1 + top);
                let edges = contour(&[(b.x0, b.y0), (b.x1, b.y0), (b.x1, b.y1), (b.x0, b.y1)]);
                let area = IRect::new(x, y, x + 2, y + 2);
                scanner.scan_points(&edges, None, FillRule::NonZero, area, |y, runs, points| {
                    for (run, points) in runs.iter().zip(points) {
                        for x in run.x0..run.x1 {
                            assert_eq!(box_points(b, x, y), *points, "{b:?} {x} {y}");
                        }
                    }
                });
            }
        }
        let far = Rect::new(-f64::INFINITY, -1e300, 1e300, f64::INFINITY);
        assert_eq!(box_points(far, 3, 4), Points::MAX);
        let nowhere = Rect {
            x0: f64::NAN,
            ..far
        };
        assert_ne!(box_points(nowhere, i32::MIN, i32::MAX), 0);
    }

    #[test]
    fn shapes_may_end_beyond_an_area_with_negative_coordinates() {
        let mut scanner = Scanner::default();
        let edges = contour(&[(-9.5, 0.25), (99.0, 0.25), (99.0, 1.0), (-9.5, 1.0)]);
        let area = IRect::new(-12, 0, -5, 1);
        scanner.scan_points(&edges, None, FillRule::NonZero, area, |_, runs, points| {
            assert_eq!(runs.len(), 2);
            assert_eq!(points, [0xff00_ff00_ff00_0000, 0xffff_ffff_ffff_0000]);
        });
    }

    #[test]
    fn equal_coverage_does_not_mean_the_same_points() {
        let mut scanner = Scanner::default();
        // The right half of a pixel and the left half of the next one.
        let edges = contour(&[(0.5, 0.0), (1.5, 0.0), (1.5, 1.0), (0.5, 1.0)]);
        let mut found = Vec::new();
        let area = IRect::new(-2, 0, 40, 1);
        scanner.scan_points(&edges, None, FillRule::NonZero, area, |_, runs, points| {
            found.extend(runs.iter().copied().zip(points.iter().copied()));
        });
        let [(a, left), (b, right)] = found[..] else {
            panic!("{found:?}");
        };
        assert_eq!((a.x0, a.x1, b.x0, b.x1), (0, 1, 1, 2));
        assert_eq!((a.cover, b.cover), (0.5, 0.5));
        assert_eq!(
            (left, right),
            (0xff00_ff00_ff00_ff00, 0x00ff_00ff_00ff_00ff)
        );
        // There is no need to separate the ones that are the same.
        let edges = contour(&[(0.0, 0.0), (30.0, 0.0), (30.0, 0.5), (0.0, 0.5)]);
        scanner.scan_points(&edges, None, FillRule::NonZero, area, |_, runs, points| {
            assert_eq!((runs.len(), points), (1, &[0xffff_ffff][..]));
        });
    }

    #[test]
    fn slivers_take_the_nearest_points() {
        let points = |x0, y0, x1, y1| box_points(Rect { x0, y0, x1, y1 }, 5, 9);
        // At the bottom of the pixel, along its left half.
        assert_eq!(points(4.0, 9.95, 5.5, 12.0), 0xff << 48);
        assert_eq!(points(5.0, 8.0, 7.0, 9.01), 0xffff);
        for b in [
            points(5.9999, 9.5, 5.99991, 9.5001),
            points(6.0, 10.0, 6.0, 10.0),
            points(-1e300, f64::NAN, 1e300, 1e300),
        ] {
            assert!(b.count_ones() >= 1, "{b:x}");
        }
    }

    fn edge(x0: f64, y0: f64, x1: f64, y1: f64) -> Edge {
        if y0 < y1 {
            Edge {
                x0,
                y0,
                x1,
                y1,
                dir: 1,
            }
        } else {
            Edge {
                x0: x1,
                y0: y1,
                x1: x0,
                y1: y0,
                dir: -1,
            }
        }
    }

    fn contour(points: &[(f64, f64)]) -> Vec<Edge> {
        (0..points.len())
            .map(|i| (points[i], points[(i + 1) % points.len()]))
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, b)| edge(a.0, a.1, b.0, b.1))
            .collect()
    }

    /// Coverage of a 16 by 16 area, row by row.
    fn scan(edges: &[Edge], rule: FillRule) -> Vec<f64> {
        let mut out = vec![0.0; 256];
        let area = IRect::new(0, 0, 16, 16);
        Scanner::default().scan(edges, None, rule, area, |y, runs| {
            for r in runs {
                assert!(r.cover > 0.0 && r.x0 < r.x1);
                for x in r.x0..r.x1 {
                    out[(y * 16 + x) as usize] = f64::from(r.cover);
                }
            }
        });
        out
    }

    /// Coverage estimated by testing many points.
    fn brute(edges: &[Edge], rule: FillRule, x: i32, y: i32) -> f64 {
        const N: usize = 400;
        let mut hits = 0;
        for j in 0..N {
            let py = f64::from(y) + (j as f64 + 0.5) / N as f64;
            let crossing: Vec<(f64, i32)> = edges
                .iter()
                .filter(|e| e.y0 <= py && py < e.y1)
                .map(|e| {
                    let t = (py - e.y0) / (e.y1 - e.y0);
                    (e.x0 + (e.x1 - e.x0) * t, e.dir)
                })
                .collect();
            for i in 0..N {
                let px = f64::from(x) + (i as f64 + 0.5) / N as f64;
                let winding = crossing.iter().filter(|c| c.0 <= px).map(|c| c.1).sum();
                hits += usize::from(inside(rule, winding));
            }
        }
        hits as f64 / (N * N) as f64
    }

    /// Reproducible numbers in `0..1`.
    fn noise(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 40) as f64 / (1u64 << 24) as f64
    }

    #[test]
    fn random_polygons_match_point_sampling() {
        let mut seed = 7;
        for case in 0..60 {
            // From a triangle to a tangle, some of them leaving the area.
            let count = 3 + case % 14;
            let size = [4.0, 16.0, 40.0][case % 3];
            let points: Vec<(f64, f64)> = (0..count)
                .map(|_| {
                    let x = 8.0 + (noise(&mut seed) - 0.5) * size;
                    (x, 8.0 + (noise(&mut seed) - 0.5) * size)
                })
                .collect();
            let edges = contour(&points);
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let out = scan(&edges, rule);
                for _ in 0..6 {
                    let x = (noise(&mut seed) * 16.0) as i32;
                    let y = (noise(&mut seed) * 16.0) as i32;
                    let (got, expected) = (out[(y * 16 + x) as usize], brute(&edges, rule, x, y));
                    assert!(
                        (got - expected).abs() < 0.006,
                        "case {case} {rule:?} ({x},{y}): {got} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn points_are_inside_of_the_area() {
        let mut seed = 11;
        let mut partial = 0;
        for case in 0..60 {
            let count = 3 + case % 9;
            let mut points: Vec<(f64, f64)> = (0..count)
                .map(|_| (noise(&mut seed) * 24.0 - 4.0, noise(&mut seed) * 24.0 - 4.0))
                .collect();
            if case % 3 == 0 {
                // With upright sides, whose rows are repeated.
                points.extend([(3.3, -1.0), (3.3, 14.0), (12.6, 14.0), (12.6, -1.0)]);
            }
            let edges = contour(&points);
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let is_inside = |x: f64, y: f64| {
                    let left = edges.iter().filter(|e| {
                        let at = e.x0 + (y - e.y0) * (e.x1 - e.x0) / (e.y1 - e.y0);
                        e.y0 <= y && y < e.y1 && at <= x
                    });
                    inside(rule, left.map(|e| e.dir).sum())
                };
                let area = IRect::new(0, 0, 16, 16);
                let mut scanner = Scanner::default();
                scanner.scan_points(&edges, None, rule, area, |y, runs, points| {
                    assert_eq!(runs.len(), points.len());
                    for (run, points) in runs.iter().zip(points) {
                        if run.cover >= 1.0 {
                            assert_eq!(*points, Points::MAX);
                            continue;
                        }
                        for (line, shift) in SHIFTS.iter().enumerate() {
                            for i in 0..PER_LINE {
                                let x = f64::from(run.x0) + (i as f64 + shift) / PER_LINE as f64;
                                let y = f64::from(y) + (line as f64 + 0.5) / SHIFTS.len() as f64;
                                let bit = line as i64 * PER_LINE + i;
                                assert_eq!(points >> bit & 1 == 1, is_inside(x, y), "case {case}");
                            }
                        }
                        partial += 1;
                    }
                });
            }
        }
        assert!(partial > 1000, "{partial}");
    }

    #[test]
    fn crowded_pixels_match_point_sampling() {
        // Hundreds of slivers over a few pixels, which need the sampled path.
        let mut seed = 3;
        for count in [40, 300, 3000] {
            let mut edges = Vec::new();
            for _ in 0..count {
                let (x, y) = (4.0 + noise(&mut seed) * 4.0, 4.0 + noise(&mut seed) * 4.0);
                let mut corner = || {
                    let x = x + noise(&mut seed) * 0.5;
                    (x, y + noise(&mut seed) * 0.5)
                };
                edges.extend(contour(&[corner(), corner(), corner()]));
            }
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let out = scan(&edges, rule);
                for (x, y) in [(5, 5), (6, 4), (7, 7)] {
                    let (got, expected) = (out[(y * 16 + x) as usize], brute(&edges, rule, x, y));
                    assert!(
                        (got - expected).abs() < 0.03,
                        "{count} {rule:?} ({x},{y}): {got} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn dense_band_preserves_winding_and_row_cuts() {
        let mut edges = Vec::new();
        // Many different slopes in opposite pairs cancel exactly. Keep
        // their heights distinct to exercise the band integrator.
        for i in 0..2200 {
            let x = f64::from(i) / 2200.0;
            edges.push(edge(x, 0.0, 2.0 - x, 32.0));
            edges.push(edge(2.0 - x, 32.0, x, 0.0));
        }
        for y in 0..16 {
            for j in 1..=20 {
                let top = f64::from(y) + f64::from(j) / 32.0;
                edges.push(edge(0.5, top, 1.5, top + 0.125));
                edges.push(edge(1.5, top + 0.125, 0.5, top));
            }
        }
        for _ in 0..135 {
            edges.push(edge(0.25, 0.0, 0.25, 32.0));
            edges.push(edge(1.75, 32.0, 1.75, 0.0));
        }
        let ids = (0..edges.len() as u32).collect::<Vec<_>>();
        let mut scanner = Scanner::default();
        for rule in [FillRule::EvenOdd, FillRule::NonZero] {
            for (from, to) in [(0, 16), (2, 5)] {
                let mut next = from;
                let area = IRect::new(0, from, 2, to);
                assert!(
                    scanner.sample_band(&edges, &ids, rule, area, &mut |y, runs, _| {
                        assert_eq!(y, next);
                        next += 1;
                        assert_eq!(
                            runs,
                            &[Run {
                                x0: 0,
                                x1: 2,
                                cover: 0.75
                            }]
                        );
                    })
                );
                assert_eq!(next, to);
            }
        }
    }

    /// Edges of `count` slivers that go down through a band, all with the same direction, from
    /// `x(i)` at the top to `x(i) + lean(i)` at the bottom and `width` wide. Each one starts and
    /// ends at its own height, just outside or inside of the band.
    fn slivers(
        count: usize,
        width: f64,
        x: impl Fn(usize) -> f64,
        lean: impl Fn(usize) -> f64,
    ) -> Vec<Edge> {
        let mut edges = Vec::new();
        for i in 0..count {
            let (a, b) = (x(i), x(i) + lean(i));
            // One of each ten ends in the middle of a row.
            let bottom = if i % 10 == 0 {
                16.0 * (i as f64 + 0.5) / count as f64
            } else {
                17.0
            };
            let b = a + (b - a) * (bottom + 1.0) / 18.0;
            edges.push(edge(a, -1.0, b, bottom));
            edges.push(edge(b + width, bottom, a + width, -1.0));
        }
        edges
    }

    fn dense_covers(edges: &[Edge], rule: FillRule, width: i32) -> Vec<Vec<f64>> {
        let ids = (0..edges.len() as u32).collect::<Vec<_>>();
        let area = IRect::new(0, 0, width, 16);
        let mut rows = vec![vec![0.0; width as usize]; 16];
        let done = Scanner::default().sample_band(edges, &ids, rule, area, &mut |y, runs, _| {
            for run in runs {
                rows[y as usize][run.x0 as usize..run.x1 as usize].fill(f64::from(run.cover));
            }
        });
        assert!(done);
        rows
    }

    #[test]
    fn dense_bands_are_exact_where_nothing_overlaps() {
        // Far narrower than the distance between samples, and hardly aligned with them.
        let (count, width) = (4000, 1.3e-4);
        let edges = slivers(count, width, |i| 0.05 + i as f64 * 4.71e-4, |_| 1.0);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            for (y, row) in dense_covers(&edges, rule, 3).iter().enumerate() {
                let height = |i: usize| {
                    let e = &edges[2 * i];
                    (e.y1 - y as f64).clamp(0.0, 1.0)
                };
                let expected = (0..count).map(height).sum::<f64>() * width;
                let found = row.iter().sum::<f64>();
                assert!((found - expected).abs() < 1e-6, "{found} {expected}");
            }
        }
    }

    #[test]
    fn dense_pixels_with_huge_windings_use_wider_counters() {
        let mut seed = 5;
        // Upright edges on the samples, so both ways are exact.
        let spans = (0..300)
            .map(|i| {
                let bin = (noise(&mut seed) * BAND_BINS as f64) as i32;
                let start = (noise(&mut seed) * 40.0) as u8;
                Span {
                    at: bin << FRACTION,
                    step: 0,
                    start,
                    last: start + 23,
                    dir: if i % 3 == 0 { -1 } else { 1 },
                }
            })
            .collect::<Vec<_>>();
        let mut scanner = Scanner::default();
        let area = spans
            .iter()
            .map(|s| f64::from(s.dir) * 24.0 / 64.0 * (1.0 - f64::from(s.at) / Span::SCALE))
            .sum::<f64>();
        let mut fronts = [0; 64];
        let narrow = scanner.span_grid(&spans, FillRule::EvenOdd, &mut fronts, area);
        let mut high = [40_000; 64];
        let wide = scanner.span_grid(&spans, FillRule::EvenOdd, &mut high, area + 40_000.0);
        assert!((narrow - wide).abs() < 1e-9, "{narrow} {wide}");
        assert_eq!(fronts.map(|w| w + 40_000), high);
    }

    #[test]
    fn dense_bands_match_the_union_of_overlapping_slivers() {
        let mut seed = 77;
        let random = (0..6000).map(|_| noise(&mut seed)).collect::<Vec<_>>();
        let edges = slivers(
            3000,
            7e-4,
            |i| 0.1 + 1.6 * random[2 * i],
            |i| 1.1 * random[2 * i + 1],
        );
        let covers = dense_covers(&edges, FillRule::NonZero, 3);
        const LINES: usize = 400;
        let (mut sum, mut worst) = (0.0f64, 0.0f64);
        for (y, row) in covers.iter().enumerate().step_by(5) {
            let mut expected = [0.0; 3];
            for line in 0..LINES {
                let at = y as f64 + (line as f64 + 0.5) / LINES as f64;
                let mut crossings = edges
                    .iter()
                    .filter(|e| e.y0 <= at && at < e.y1)
                    .map(|e| {
                        let t = (at - e.y0) / (e.y1 - e.y0);
                        (e.x0 + (e.x1 - e.x0) * t, e.dir)
                    })
                    .collect::<Vec<_>>();
                crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut winding = 0;
                for pair in crossings.windows(2) {
                    winding += pair[0].1;
                    if winding != 0 {
                        for (x, sum) in expected.iter_mut().enumerate() {
                            let x = x as f64;
                            let inside = pair[1].0.min(x + 1.0) - pair[0].0.max(x);
                            *sum += inside.max(0.0) / LINES as f64;
                        }
                    }
                }
            }
            for (found, expected) in row.iter().zip(expected) {
                sum += (found - expected).powi(2);
                worst = worst.max((found - expected).abs());
            }
        }
        // Less than a quarter of a level of gray, and never as much as a whole one.
        let rms = (sum / 12.0).sqrt();
        assert!(rms < 1e-3 && worst < 1.0 / 255.0, "{rms} {worst}");
    }

    /// Coverage of a row by the exact lengths inside along many lines, without bins nor tiles.
    fn line_covers(edges: &[Edge], rule: FillRule, width: i32, y: i32) -> Vec<f64> {
        const LINES: usize = 400;
        let mut covers = vec![0.0; width as usize];
        for line in 0..LINES {
            let at = f64::from(y) + (line as f64 + 0.5) / LINES as f64;
            let mut crossings = edges
                .iter()
                .filter(|e| e.y0 <= at && at < e.y1)
                .map(|e| {
                    let t = (at - e.y0) / (e.y1 - e.y0);
                    (e.x0 + (e.x1 - e.x0) * t, e.dir)
                })
                .collect::<Vec<_>>();
            crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut winding = 0;
            let ends = crossings.iter().skip(1).map(|c| c.0);
            for (&(from, dir), to) in crossings.iter().zip(ends.chain([f64::from(width)])) {
                winding += dir;
                if inside(rule, winding) {
                    for x in from as usize..(to.ceil() as usize).min(covers.len()) {
                        let left = x as f64;
                        covers[x] += (to.min(left + 1.0) - from.max(left)).max(0.0) / LINES as f64;
                    }
                }
            }
        }
        covers
    }

    #[test]
    fn dense_bands_match_line_integration_with_both_rules() {
        // Slivers that lean less than a pixel in the band, a few, and several in each row.
        for (width, lean, sliver) in [(3, 0.9, 5e-4), (6, 4.0, 1e-3), (12, 10.0, 2e-3)] {
            let mut seed = 1234;
            let random = (0..12000).map(|_| noise(&mut seed)).collect::<Vec<_>>();
            let room = f64::from(width) - lean - 0.1;
            let edges = slivers(
                (500 * width as usize).max(3000),
                sliver,
                |i| {
                    // Half of them go the other way.
                    let x = room * random[(2 * i) % 12000];
                    if i % 2 == 0 { x } else { x + lean }
                },
                |i| {
                    let lean = lean * random[(2 * i + 1) % 12000];
                    if i % 2 == 0 { lean } else { -lean }
                },
            );
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let covers = dense_covers(&edges, rule, width);
                let (mut sum, mut worst, mut partial) = (0.0f64, 0.0f64, 0);
                for y in [0, 15] {
                    let expected = line_covers(&edges, rule, width, y);
                    for (found, expected) in covers[y as usize].iter().zip(expected) {
                        partial += usize::from(expected > 0.05 && expected < 0.95);
                        sum += (found - expected).powi(2);
                        worst = worst.max((found - expected).abs());
                    }
                }
                let rms = (sum / f64::from(2 * width)).sqrt();
                assert!(partial > 5, "{width} {rule:?}: {partial}");
                assert!(
                    rms < 1.5e-3 && worst < 1.5 / 255.0,
                    "{width} {rule:?}: {rms} {worst}"
                );
            }
        }
    }

    #[test]
    fn dense_bands_do_not_depend_on_where_they_are() {
        let mut seed = 9;
        let random = (0..6000).map(|_| noise(&mut seed)).collect::<Vec<_>>();
        let edges = slivers(
            3000,
            5e-4,
            |i| 0.1 + 1.7 * random[2 * i],
            |i| random[2 * i + 1],
        );
        let ids = (0..edges.len() as u32).collect::<Vec<_>>();
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let whole = dense_covers(&edges, rule, 3);
            // Only some of the rows, in the same band and in another one on the negative side.
            // There the coordinates round in another way, which may move a few samples.
            for (dx, dy, margin) in [(0, 0, 0.0), (-64, -32, 1e-3)] {
                let moved = edges
                    .iter()
                    .map(|e| Edge {
                        x0: e.x0 + f64::from(dx),
                        y0: e.y0 + f64::from(dy),
                        x1: e.x1 + f64::from(dx),
                        y1: e.y1 + f64::from(dy),
                        dir: e.dir,
                    })
                    .collect::<Vec<_>>();
                for (from, to) in [(0, 16), (0, 1), (5, 9), (15, 16)] {
                    let area = IRect::new(dx, from + dy, dx + 3, to + dy);
                    let mut rows = vec![[0.0; 3]; 16];
                    let mut emit = |y: i32, runs: &[Run], _: &[Points]| {
                        for run in runs {
                            let columns = (run.x0 - dx) as usize..(run.x1 - dx) as usize;
                            rows[(y - dy) as usize][columns].fill(f64::from(run.cover));
                        }
                    };
                    assert!(Scanner::default().sample_band(&moved, &ids, rule, area, &mut emit));
                    for (y, row) in rows.iter().enumerate() {
                        let inside = (from..to).contains(&(y as i32));
                        for (x, found) in row.iter().enumerate() {
                            let expected = if inside { whole[y][x] } else { 0.0 };
                            assert!(
                                (found - expected).abs() <= margin,
                                "{rule:?} {dx} ({x},{y}): {found} {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dense_bands_end_at_the_sides_of_the_area() {
        // Upright slivers, with the first and the last on the sides themselves.
        let (count, width) = (3000, 1.0 / 4096.0);
        let step = (2.0 - width) / (count - 1) as f64;
        let edges = slivers(count, width, |i| i as f64 * step, |_| 0.0);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            let covers = dense_covers(&edges, rule, 2);
            for (y, row) in covers.iter().enumerate() {
                let mut expected = [0.0; 2];
                for pair in edges.chunks_exact(2) {
                    let height = (pair[0].y1 - y as f64).clamp(0.0, 1.0);
                    for (x, sum) in expected.iter_mut().enumerate() {
                        let (from, to) = (pair[0].x0.max(x as f64), pair[1].x0);
                        *sum += height * (to.min(x as f64 + 1.0) - from).max(0.0);
                    }
                }
                for (found, expected) in row.iter().zip(expected) {
                    assert!((found - expected).abs() < 1e-6, "{y}: {found} {expected}");
                }
            }
            // Beyond them the band goes to the general path, and nothing of it may be emitted.
            let ids = (0..edges.len() as u32).collect::<Vec<_>>();
            let area = IRect::new(0, 0, 1, 16);
            let mut emit = |_: i32, _: &[Run], _: &[Points]| panic!();
            assert!(!Scanner::default().sample_band(&edges, &ids, rule, area, &mut emit));
        }
    }

    #[test]
    fn dense_bands_keep_any_winding() {
        // Pairs that cancel out, to cut all the rows at many heights.
        let mut cuts = Vec::new();
        for y in 0..16 {
            for j in 1..=20 {
                let top = f64::from(y) + f64::from(j) / 32.0;
                cuts.push(edge(0.5, top, 0.75, top + 0.125));
                cuts.push(edge(0.75, top + 0.125, 0.5, top));
            }
        }
        // Around the limits of the counters of a tile, and far beyond.
        for count in [127, 128, 16_383, 32_766, 32_767, 32_768, 70_001] {
            for down in [true, false] {
                let mut edges = cuts.clone();
                for _ in 0..count {
                    let (a, b) = if down { (-1.0, 17.0) } else { (17.0, -1.0) };
                    edges.push(edge(0.25, a, 0.25, b));
                    edges.push(edge(1.5, b, 1.5, a));
                }
                for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                    let expected = if inside(rule, count) {
                        [0.75, 0.5, 0.0]
                    } else {
                        [0.0; 3]
                    };
                    for row in dense_covers(&edges, rule, 3) {
                        for (found, expected) in row.iter().zip(expected) {
                            assert!(
                                (found - expected).abs() < 1e-6,
                                "{count} {rule:?}: {found} {expected}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lines_that_are_not_sampled_still_move_their_fronts() {
        let mut seed = 21;
        for n in [16usize, 32, 64, 128, 256] {
            let spans = (0..200)
                .map(|i| {
                    let a = (noise(&mut seed) * n as f64) as u8;
                    let b = (noise(&mut seed) * n as f64) as u8;
                    Span {
                        at: (noise(&mut seed) * Span::SCALE) as i32,
                        step: 0,
                        start: a.min(b),
                        last: a.max(b),
                        dir: [1, -1, 3, -64][i % 4],
                    }
                })
                .collect::<Vec<_>>();
            let area = spans
                .iter()
                .map(|s| {
                    let height = s.lines().len() as f64 / n as f64;
                    f64::from(s.dir) * height * (1.0 - f64::from(s.at) / Span::SCALE)
                })
                .sum::<f64>();
            // The last ones leave a single sample in each group, and need the wide counters.
            for front in [0, -5, 20_000, 40_000] {
                for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                    let mut fronts = vec![front; n];
                    let area = area + f64::from(front);
                    let cover = Scanner::default().span_grid(&spans, rule, &mut fronts, area);
                    assert!((0.0..=1.0).contains(&cover));
                    for (line, found) in fronts.iter().enumerate() {
                        let crossing = spans.iter().filter(|s| s.lines().contains(&line));
                        let change = crossing.map(|s| i32::from(s.dir)).sum::<i32>();
                        assert_eq!(*found, front + change, "{n} {line}");
                    }
                }
            }
        }
    }

    #[test]
    fn packed_lines_agree_with_sorted_crossings_and_detect_overflow() {
        let mut scanner = Scanner::default();
        let mut seed = 41;
        // All x coordinates are sample boundaries; no quantization error.
        for i in 0..200 {
            let x = (noise(&mut seed) * BINS as f64).round() / BINS as f64;
            scanner.keys.push(i);
            scanner.pieces.push(Piece {
                x0: x,
                x1: x,
                y0: 0.0,
                y1: noise(&mut seed),
                dir: if i % 2 == 0 { 1 } else { -1 },
            });
        }
        let mut initial = [-260, -65, -1, 0, 1, 62, 64, 256];
        for rule in [FillRule::EvenOdd, FillRule::NonZero] {
            let mut fronts = initial;
            let grid = scanner.grid(0, 200, rule, &mut fronts).unwrap();
            let mut expected = initial;
            scanner.bucket_lines(0, 200, expected.len());
            let mut sum = 0.0;
            for (bucket, w) in scanner.line_crossings.iter_mut().zip(&mut expected) {
                sum += sweep_line(bucket, rule, w);
            }
            assert_eq!(fronts, expected);
            assert_eq!(grid, sum);
        }
        // Many coincident edges need the full winding range. Retry with untouched fronts.
        for dir in [1, -1] {
            scanner.pieces.fill(Piece {
                x0: 0.25,
                x1: 0.25,
                y0: 0.0,
                y1: 1.0,
                dir,
            });
            let before = initial;
            assert_eq!(scanner.grid(0, 200, FillRule::NonZero, &mut initial), None);
            assert_eq!(before, initial);
        }
    }

    #[test]
    fn folding_coincident_edges_keeps_their_full_winding() {
        let mut scanner = Scanner::default();
        for (x, dir, count) in [
            (0.125, 1, 135),
            (0.25, -1, 135),
            (0.75, -1, 6),
            (0.875, 1, 6),
        ] {
            let mut e = edge(x, 0.0, x, 1.0);
            e.dir = dir;
            scanner
                .lines
                .extend(std::iter::repeat_n(Line::new(&e), count));
        }
        scanner.crossing = (0..scanner.lines.len() as u32).collect();
        scanner.count_repeats();
        let area = IRect::new(0, 0, 1, 1);
        scanner.cut_edges::<true>(0.0, 1.0, area);
        let n = scanner.keys.len();
        assert!(n < scanner.lines.len());
        for (rule, expected) in [(FillRule::NonZero, 0.25), (FillRule::EvenOdd, 0.125)] {
            let mut fronts = [0; 9];
            assert_eq!(scanner.grid(0, n, rule, &mut fronts), None);
            assert_eq!(scanner.wide_grid(0, n, rule, &mut fronts), expected * 9.0);
            assert_eq!(fronts, [0; 9]);
        }
    }

    #[test]
    fn weighted_and_unweighted_grids_match_on_sloped_edges() {
        let mut seed = 19;
        let mut scanner = Scanner::default();
        for _ in 0..50 {
            let (x0, x1) = (noise(&mut seed), noise(&mut seed));
            let e = edge(x0, noise(&mut seed) * 0.4, x1, 1.0);
            scanner.lines.extend(std::iter::repeat_n(Line::new(&e), 3));
        }
        scanner.crossing = (0..scanner.lines.len() as u32).collect();
        scanner.count_repeats();
        let area = IRect::new(0, 0, 1, 1);
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            scanner.cut_edges::<false>(0.0, 1.0, area);
            let mut expected = [-7; 13];
            let full = scanner.wide_grid(0, scanner.keys.len(), rule, &mut expected);
            scanner.cut_edges::<true>(0.0, 1.0, area);
            let mut fronts = [-7; 13];
            let folded = scanner.grid(0, scanner.keys.len(), rule, &mut fronts);
            assert_eq!(folded, Some(full));
            assert_eq!(fronts, expected);
        }
    }

    #[test]
    fn geometry_outside_the_area_only_counts_on_the_left() {
        let big = contour(&[
            (-100.0, -50.0),
            (100.0, -50.0),
            (100.0, 50.0),
            (-100.0, 50.0),
        ]);
        assert!(scan(&big, FillRule::NonZero).iter().all(|c| *c == 1.0));
        let left = contour(&[(-9.0, 0.0), (-2.0, 0.0), (-2.0, 9.0), (-9.0, 9.0)]);
        assert!(scan(&left, FillRule::NonZero).iter().all(|c| *c == 0.0));
        // A line that crosses every column within one row.
        let flat = contour(&[(-4.0, 3.1), (20.0, 3.9), (20.0, 5.0), (-4.0, 5.0)]);
        let out = scan(&flat, FillRule::NonZero);
        for x in 0..16 {
            let height = 3.1 + (f64::from(x) + 4.5) / 24.0 * 0.8;
            assert!((out[(3 * 16 + x) as usize] - (4.0 - height)).abs() < 1e-6);
            assert_eq!(out[(4 * 16 + x) as usize], 1.0);
        }
    }

    #[test]
    fn indexed_edges_give_the_same_result() {
        let mut edges = Vec::new();
        for i in 0..200 {
            let (x, y) = (f64::from(i % 14) + 0.3, f64::from(i) * 0.4);
            edges.extend(contour(&[(x, y), (x + 1.7, y), (x + 1.1, y + 2.9)]));
        }
        let rect = IRect::new(0, 0, 16, 96);
        let index = BandIndex::new(&edges, rect).unwrap();
        for band in 0..6 {
            let area = IRect::new(0, band * 16, 16, band * 16 + 16);
            let rows = |index| {
                let mut rows = Vec::new();
                Scanner::default().scan(&edges, index, FillRule::NonZero, area, |y, runs| {
                    rows.push((y, runs.to_vec()));
                });
                rows
            };
            assert_eq!(rows(None), rows(Some(&index)));
        }
    }

    #[test]
    fn runs_multiply() {
        let run = |x0, x1, cover| Run { x0, x1, cover };
        let a = [run(0, 4, 1.0), run(4, 5, 0.5), run(8, 12, 1.0)];
        let b = [run(2, 9, 0.5), run(11, 20, 1.0)];
        let mut out = Vec::new();
        intersect_runs(&a, &b, |r| out.push(r));
        let expected = [
            run(2, 4, 0.5),
            run(4, 5, 0.25),
            run(8, 9, 0.5),
            run(11, 12, 1.0),
        ];
        assert_eq!(out, expected);
    }

    #[test]
    fn rows_are_the_same_wherever_the_area_is_cut() {
        let mut seed = 77u64;
        let mut unit = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f64 / (1u64 << 24) as f64
        };
        for case in 0..60 {
            let n = [3, 12, 60, 400][case % 4];
            let (from, spread) = ([-16.0, 0.0][case / 4 % 2], [30.0, 6.0][case / 8 % 2]);
            let mut points: Vec<_> = (0..n)
                .map(|_| (unit() * spread, from + unit() * spread))
                .collect();
            if case % 5 == 0 {
                // With vertical sides, whose rows are repeated.
                points.extend([
                    (3.5, from),
                    (3.5, from + 20.0),
                    (9.5, from + 20.0),
                    (9.5, from),
                ]);
            }
            let edges = contour(&points);
            let y0 = from as i32;
            let scan = |cuts: &[i32]| {
                let mut scanner = Scanner::default();
                let mut rows = Vec::new();
                for cut in cuts.windows(2) {
                    let area = IRect::new(0, y0 + cut[0], 16, y0 + cut[1]);
                    let rule = FillRule::NonZero;
                    scanner.scan(&edges, None, rule, area, |y, runs| {
                        rows.push((y, runs.to_vec()))
                    });
                }
                (rows, scanner.work)
            };
            let whole = scan(&[0, 16]);
            assert_eq!(whole, scan(&[0, 5, 6, 16]), "case {case}");
            assert_eq!(whole, scan(&(0..=16).collect::<Vec<_>>()), "case {case}");
        }
    }

    #[test]
    fn both_ways_of_painting_a_row_agree() {
        let mut seed = 5;
        let mut simple = 0;
        for case in 0..200 {
            // Letters in miniature: contours around others, some of them touching, and tangles.
            let mut edges = Vec::new();
            for _ in 0..1 + case % 4 {
                let (x, y) = (noise(&mut seed) * 14.0, noise(&mut seed) * 14.0);
                let size = 1.0 + noise(&mut seed) * 12.0;
                let count = 3 + (noise(&mut seed) * 30.0) as usize;
                let turn = if noise(&mut seed) < 0.5 { 1.0 } else { -1.0 };
                let round = case % 3 == 0;
                let points: Vec<(f64, f64)> = (0..count)
                    .map(|i| {
                        let angle = turn * i as f64 / count as f64 * std::f64::consts::TAU;
                        let radius = size * (0.7 + 0.3 * noise(&mut seed));
                        let (px, py) = (x + radius * angle.cos(), y + radius * angle.sin());
                        if round {
                            (px.round(), py.round())
                        } else {
                            (px, py)
                        }
                    })
                    .collect();
                edges.extend(contour(&points));
            }
            let area = IRect::new(1, 0, 15, 16);
            for rule in [FillRule::NonZero, FillRule::EvenOdd] {
                let mut scanner = Scanner::default();
                scanner.find_sides(&edges, None, 0);
                let mut covers = [vec![0.0f32; 256], vec![0.0f32; 256]];
                let [ordered, general] = &mut covers;
                let fill = |out: &mut Vec<f32>, y: i32, runs: &[Run]| {
                    for r in runs {
                        out[(y * 16 + r.x0) as usize..(y * 16 + r.x1) as usize].fill(r.cover);
                    }
                };
                let mut active: Vec<Measured> = Vec::new();
                scanner.sweep(
                    rule,
                    area,
                    &mut active,
                    &mut |y, runs: &[Run], _: &[Points]| {
                        fill(ordered, y, runs);
                    },
                );
                let with_order = std::mem::take(&mut scanner.work);
                let mut crowd: Vec<Side> = Vec::new();
                scanner.sweep(
                    rule,
                    area,
                    &mut crowd,
                    &mut |y, runs: &[Run], _: &[Points]| {
                        fill(general, y, runs);
                    },
                );
                simple += usize::from(with_order != scanner.work);
                for (i, (a, b)) in ordered.iter().zip(general).enumerate() {
                    assert!(
                        (*a - *b).abs() < 1e-6,
                        "case {case} {rule:?} {i}: {a} != {b}"
                    );
                }
            }
        }
        // Many shapes have rows that are painted in each way.
        assert!(simple > 150, "{simple}");
    }
}
