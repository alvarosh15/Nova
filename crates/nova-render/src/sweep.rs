//! Rows of simple shapes.
//!
//! In nearly every row of a letter, or of a drawing, its sides go from top to bottom without
//! touching each other, or come in pairs that meet at an extreme of the contour. Then the winding
//! number between two sides is known without looking at each height, and what a side does to the
//! coverage of the pixels that it crosses is the area to its right. This is as exact as the general
//! method, and much faster.
//!
//! Where a few sides share some columns, only those are cut at the heights where something starts,
//! ends or crosses. Between two of them the lines keep their order, so each one does the same as if
//! it were alone.

use crate::raster::IRect;
use crate::scan::{Edge, Run, push_run, weight};
use nova_core::path::FillRule;

/// Edge prepared to be followed row by row.
#[derive(Clone, Copy)]
pub(crate) struct Line {
    pub(crate) x0: f64,
    pub(crate) y0: f64,
    pub(crate) x1: f64,
    pub(crate) y1: f64,
    /// Horizontal distance per row.
    pub(crate) slope: f64,
    /// Abscissas of the edge, which rounding must not exceed.
    min: f64,
    max: f64,
    pub(crate) dir: i32,
}

impl Line {
    pub(crate) fn new(e: &Edge) -> Self {
        Self {
            x0: e.x0,
            y0: e.y0,
            x1: e.x1,
            y1: e.y1,
            slope: (e.x1 - e.x0) / (e.y1 - e.y0),
            min: e.x0.min(e.x1),
            max: e.x0.max(e.x1),
            dir: e.dir,
        }
    }

    pub(crate) fn x_at(&self, y: f64) -> f64 {
        (self.x0 + (y - self.y0) * self.slope).clamp(self.min, self.max)
    }
}

/// Side of a shape: lines that go on from one another, always down or always up. It has one
/// abscissa at each height.
#[derive(Clone, Copy)]
pub(crate) struct Side {
    /// The line that crosses the top of the row, or the first one below it, and the end of the
    /// range of lines, which are sorted from top to bottom.
    pub(crate) at: u32,
    pub(crate) end: u32,
    pub(crate) dir: i32,
    /// Its first row, and the one after the last.
    pub(crate) first: i32,
    pub(crate) last: i32,
}

/// Side that crosses a row, with what it takes to follow it in order.
#[derive(Clone, Copy)]
pub(crate) struct Measured {
    side: Side,
    /// Position among all the sides.
    id: u32,
    /// Lines in the row.
    count: u32,
    /// Extent in the row. The heights are relative to its top.
    y0: f64,
    y1: f64,
    lo: f64,
    hi: f64,
}

impl Side {
    /// Skips the lines above a row that the side reaches.
    #[inline]
    pub(crate) fn skip(&mut self, lines: &[Line], top: f64) {
        while self.at + 1 < self.end && lines[self.at as usize].y1 <= top {
            self.at += 1;
        }
    }

    /// Lines in the row that ends at `bottom`.
    #[inline]
    pub(crate) fn in_row<'a>(&self, lines: &'a [Line], bottom: f64) -> &'a [Line] {
        let lines = &lines[self.at as usize..self.end as usize];
        // One is by far the most frequent.
        let more = lines[1..].iter().take_while(|e| e.y0 < bottom).count();
        &lines[..1 + more]
    }
}

/// Sides that cross a row, as they are kept from one to the next.
pub(crate) trait Active: Copy {
    /// Whether `sweep` changes their order.
    const IS_SORTED: bool;

    fn new(id: u32, side: Side) -> Self;
    fn side(&self) -> &Side;
    fn side_mut(&mut self) -> &mut Side;

    /// Leaves in `runs` the coverage of the row between `top` and `bottom`, and may sort `active`,
    /// which has the sides that cross it. Returns the lines and pixels it has dealt with, or `None`
    /// if the row is not simple. `room` is memory to work with.
    fn sweep(
        active: &mut [Self],
        lines: &[Line],
        rows: (f64, f64),
        rule: FillRule,
        area: IRect,
        room: &mut Room,
        runs: &mut Vec<Run>,
    ) -> Option<usize>;
}

/// When there are too many of them it is of no use to sort them in each row.
impl Active for Side {
    const IS_SORTED: bool = false;

    fn new(_: u32, side: Side) -> Self {
        side
    }

    fn side(&self) -> &Side {
        self
    }

    fn side_mut(&mut self) -> &mut Side {
        self
    }

    fn sweep(
        _: &mut [Self],
        _: &[Line],
        _: (f64, f64),
        _: FillRule,
        _: IRect,
        _: &mut Room,
        _: &mut Vec<Run>,
    ) -> Option<usize> {
        None
    }
}

impl Active for Measured {
    const IS_SORTED: bool = true;

    fn new(id: u32, side: Side) -> Self {
        Self {
            side,
            id,
            count: 0,
            y0: 0.0,
            y1: 0.0,
            lo: 0.0,
            hi: 0.0,
        }
    }

    fn side(&self) -> &Side {
        &self.side
    }

    fn side_mut(&mut self) -> &mut Side {
        &mut self.side
    }

    fn sweep(
        active: &mut [Self],
        lines: &[Line],
        rows: (f64, f64),
        rule: FillRule,
        area: IRect,
        room: &mut Room,
        runs: &mut Vec<Run>,
    ) -> Option<usize> {
        sweep(lines, active, rows, rule, area, room, runs)
    }
}

impl Measured {
    fn measure(&mut self, lines: &[Line], top: f64, bottom: f64) {
        let lines = self.side.in_row(lines, bottom);
        self.count = lines.len() as u32;
        (self.lo, self.hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for e in lines {
            let (a, b) = (e.x_at(e.y0.max(top)), e.x_at(e.y1.min(bottom)));
            self.lo = self.lo.min(a).min(b);
            self.hi = self.hi.max(a).max(b);
        }
        self.y0 = lines[0].y0.max(top) - top;
        self.y1 = lines[lines.len() - 1].y1.min(bottom) - top;
    }

    fn is_before(&self, other: &Self) -> bool {
        (self.lo, self.hi, self.id) < (other.lo, other.hi, other.id)
    }
}

fn sort(sides: &mut [Measured]) {
    const FEW: usize = 32;
    if sides.len() > FEW {
        if !sides.is_sorted_by(|a, b| a.is_before(b)) {
            sides.sort_unstable_by(|a, b| {
                let by_x = a.lo.total_cmp(&b.lo).then(a.hi.total_cmp(&b.hi));
                by_x.then(a.id.cmp(&b.id))
            });
        }
        return;
    }
    // They are nearly always in order after the previous row.
    for i in 1..sides.len() {
        let mut j = i;
        while j > 0 && sides[j].is_before(&sides[j - 1]) {
            sides.swap(j, j - 1);
            j -= 1;
        }
    }
}

/// Coverage of a row from left to right.
struct Pen<'a> {
    runs: &'a mut Vec<Run>,
    /// First pixel that is not in `runs`, and what is known about it.
    at: i32,
    cover: f64,
    /// Coverage from the next one on.
    level: f64,
}

impl Pen<'_> {
    fn go_to(&mut self, x: i32) {
        if x > self.at {
            push_run(self.runs, self.at, self.at + 1, self.cover);
            if x > self.at + 1 {
                push_run(self.runs, self.at + 1, x, self.level);
            }
            (self.at, self.cover) = (x, self.level);
        }
    }

    /// Adds what is in some columns from `first` on, times `change`. The coverage from there on is
    /// `level` or, if it is not known, what they add up to.
    fn add(&mut self, first: f64, cells: &[(f64, f64)], change: f64, level: Option<f64>) {
        self.go_to(first as i32);
        let before = self.level;
        // Height of what is to the left of a column.
        let mut above = 0.0;
        for (i, (to_the_right, height)) in cells.iter().enumerate() {
            if i > 0 {
                self.go_to(first as i32 + i as i32);
                self.cover = before;
            }
            self.cover += change * (above + to_the_right);
            above += height;
        }
        self.level = level.unwrap_or(before + change * above);
    }

    /// Goes through a side, whose lines in the row are `own`, that has no other in its columns.
    /// Returns how many lines and columns there are.
    #[inline(always)]
    fn cross(
        &mut self,
        side: &Measured,
        own: &[Line],
        (top, bottom): (f64, f64),
        change: f64,
        level: f64,
        room: &mut Room,
    ) -> usize {
        let height = side.y1 - side.y0;
        let first = side.lo.floor();
        let columns = ((side.hi.ceil() - first) as usize).max(1);
        let work = own.len() + columns;
        if change == 0.0 {
            return work;
        }
        if columns == 1 {
            self.go_to(first as i32);
            let mean = |e: &Line, from: f64, to: f64| 0.5 * (e.x_at(from) + e.x_at(to)) - first;
            self.cover += change
                * match own {
                    // Its abscissas are the extent of the side.
                    [_] => height * (1.0 - (0.5 * (side.lo + side.hi) - first)),
                    _ => own
                        .iter()
                        .map(|e| {
                            let (from, to) = (e.y0.max(top), e.y1.min(bottom));
                            (to - from) * (1.0 - mean(e, from, to))
                        })
                        .sum(),
                };
        } else if own.len() == 1 {
            self.go_to(first as i32);
            let before = self.level;
            let last = columns - 1;
            let per_column = height / (side.hi - side.lo);
            let in_first = first + 1.0 - side.lo;
            // Height of the side to the left of a column.
            let mut above = in_first * per_column;
            self.cover += change * above * (0.5 * in_first);
            for i in 1..columns {
                self.go_to(first as i32 + i as i32);
                let part = if i < last {
                    above += per_column;
                    above - 0.5 * per_column
                } else {
                    let in_last = side.hi - (first + last as f64);
                    above + (height - above) * (1.0 - 0.5 * in_last)
                };
                self.cover = before + change * part;
            }
        } else {
            let cells = &mut room.cells;
            cells.clear();
            cells.resize(columns, (0.0, 0.0));
            for e in own {
                let (from, to) = (e.y0.max(top), e.y1.min(bottom));
                add_segment(cells, first, e.x_at(from), e.x_at(to), to - from);
            }
            self.add(first, cells, change, None);
        }
        self.level = level;
        work
    }
}

/// Adds to `cells` the area to the right of a segment in each column from `first` on, and its
/// height, given its abscissas.
#[inline]
fn add_segment(cells: &mut [(f64, f64)], first: f64, a: f64, b: f64, height: f64) {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    // What runs along the right side of the last column is in it.
    let mut column = lo.floor().min(first + (cells.len() - 1) as f64);
    let mut i = (column - first) as usize;
    if hi <= column + 1.0 {
        let cell = &mut cells[i];
        cell.0 += height * (1.0 - (0.5 * (lo + hi) - column));
        cell.1 += height;
        return;
    }
    let per_column = height / (hi - lo);
    let mut x = lo;
    while x < hi {
        let next = (column + 1.0).min(hi);
        let part = (next - x) * per_column;
        let cell = &mut cells[i];
        cell.0 += part * (1.0 - (0.5 * (x + next) - column));
        cell.1 += part;
        (x, column) = (next, column + 1.0);
        i += 1;
    }
}

/// Memory to sweep a row.
#[derive(Default)]
pub(crate) struct Room {
    /// Area to the right and height of what is in each column.
    cells: Vec<(f64, f64)>,
    knot: Knot,
}

/// Part of a line in a row, with heights relative to its top.
#[derive(Clone, Copy)]
struct Strand {
    y0: f64,
    y1: f64,
    x0: f64,
    slope: f64,
    min: f64,
    max: f64,
    dir: i32,
    /// What crossing it changes in the coverage, and from what height on.
    change: f64,
    from: f64,
}

impl Strand {
    #[inline(always)]
    fn x_at(&self, y: f64) -> f64 {
        // Not `clamp`, which checks its limits.
        (self.x0 + (y - self.y0) * self.slope)
            .max(self.min)
            .min(self.max)
    }

    /// Adds to `cells` what is above `y` and has not been added yet.
    #[inline]
    fn flush(&mut self, y: f64, cells: &mut [(f64, f64)], first: f64) {
        if self.change != 0.0 && y > self.from {
            let (a, b) = (self.x_at(self.from), self.x_at(y));
            add_segment(cells, first, a, b, self.change * (y - self.from));
        }
        self.from = y;
    }
}

/// Sides of a row that share some columns.
#[derive(Default)]
struct Knot {
    /// From top to bottom.
    strands: Vec<Strand>,
    /// Heights at which something starts or ends.
    cuts: Vec<f64>,
    /// Strands that cross a slab from left to right, with their abscissas at both ends of it.
    across: Vec<(f64, f64, u32)>,
    pending: Vec<(f64, f64)>,
    /// How the winding number beyond the sides changes at each height.
    steps: Vec<(f64, i32)>,
}

impl Knot {
    /// Strands of the largest one, and crossings in it. The others are left to the general method.
    const MAX_STRANDS: usize = 96;
    const MAX_CROSSINGS: usize = 32;
    /// Heights that are the same but for rounding errors.
    const NEAR: f64 = 1e-12;

    /// Takes into account a side to the left of a point, and returns whether the winding number is
    /// the same at any height there.
    fn pass(&mut self, side: &Measured) -> bool {
        for (y, dir) in [(side.y0, side.side.dir), (side.y1, -side.side.dir)] {
            if y > 0.0 && y < 1.0 {
                match self.steps.iter_mut().find(|s| s.0 == y) {
                    Some(step) => step.1 += dir,
                    None => self.steps.push((y, dir)),
                }
            }
        }
        self.steps.iter().all(|s| s.1 == 0)
    }

    /// Adds to `cells`, whose first column is `first`, what some sides do to the coverage, if the
    /// winding number to their left is `winding`. Returns the amount of work done, or `None` if it
    /// is too much.
    fn untie(
        &mut self,
        lines: &[Line],
        sides: &[Measured],
        top: f64,
        (rule, winding): (FillRule, i32),
        cells: &mut [(f64, f64)],
        first: f64,
    ) -> Option<usize> {
        let (strands, cuts) = (&mut self.strands, &mut self.cuts);
        let (across, pending) = (&mut self.across, &mut self.pending);
        strands.clear();
        cuts.clear();
        across.clear();
        let count: usize = sides.iter().map(|s| s.count as usize).sum();
        if count > Self::MAX_STRANDS {
            return None;
        }
        for side in sides {
            for e in &lines[side.side.at as usize..][..side.count as usize] {
                let (from, to) = (e.y0.max(top), e.y1.min(top + 1.0));
                if from >= to {
                    continue;
                }
                let (a, b) = (e.x_at(from), e.x_at(to));
                let (y0, y1) = (from - top, to - top);
                cuts.extend([y0, y1]);
                strands.push(Strand {
                    y0,
                    y1,
                    x0: a,
                    slope: e.slope,
                    min: a.min(b),
                    max: a.max(b),
                    dir: side.side.dir,
                    change: 0.0,
                    from: y0,
                });
            }
        }
        sort_few(cuts, |a, b| a < b);
        cuts.dedup_by(|b, a| *b - *a <= Self::NEAR);
        sort_few(strands, |a, b| a.y0 < b.y0);
        let mut crossings = Self::MAX_CROSSINGS;
        let mut work = strands.len();
        let mut next = 0;
        for cut in cuts.windows(2) {
            // Heights closer than the tolerance of the cuts are at one side of the middle.
            let mid = 0.5 * (cut[0] + cut[1]);
            across.retain(|&(_, _, i)| {
                let strand = &mut strands[i as usize];
                let goes_on = strand.y1 > mid;
                if !goes_on {
                    strand.flush(strand.y1, cells, first);
                }
                goes_on
            });
            while let Some(strand) = strands.get(next).filter(|s| s.y0 < mid) {
                across.extend((strand.y1 > mid).then_some((0.0, 0.0, next as u32)));
                next += 1;
            }
            pending.push((cut[0], cut[1]));
            while let Some((y0, y1)) = pending.pop() {
                for (a, b, i) in across.iter_mut() {
                    let strand = &strands[*i as usize];
                    (*a, *b) = (strand.x_at(y0), strand.x_at(y1));
                }
                sort_few(across, |a, b| a.0 + a.1 < b.0 + b.1);
                work += across.len();
                let crossing = across.windows(2).find_map(|p| {
                    let (d0, d1) = (p[1].0 - p[0].0, p[1].1 - p[0].1);
                    // Order lost at the top or at the bottom by a visible amount.
                    (d0 < -1e-7 || d1 < -1e-7).then(|| y0 + (y1 - y0) * (d0 / (d0 - d1)))
                });
                if let Some(y) = crossing.filter(|y| *y > y0 + 1e-9 && *y < y1 - 1e-9) {
                    crossings = match crossings.checked_sub(1) {
                        Some(left) => left,
                        None => {
                            pending.clear();
                            return None;
                        }
                    };
                    pending.extend([(y, y1), (y0, y)]);
                    continue;
                }
                let mut before = winding;
                for &(_, _, i) in across.iter() {
                    let strand = &mut strands[i as usize];
                    let after = before + strand.dir;
                    let change = weight(rule, after) - weight(rule, before);
                    if change != strand.change {
                        strand.flush(y0, cells, first);
                        strand.change = change;
                    }
                    before = after;
                }
            }
        }
        for &(_, _, i) in across.iter() {
            let strand = &mut strands[i as usize];
            strand.flush(strand.y1, cells, first);
        }
        Some(work)
    }
}

/// Sorts elements that are few, or nearly in order.
#[inline]
fn sort_few<T: Copy>(all: &mut [T], is_before: impl Fn(&T, &T) -> bool) {
    for i in 1..all.len() {
        let element = all[i];
        let mut j = i;
        while j > 0 && is_before(&element, &all[j - 1]) {
            all[j] = all[j - 1];
            j -= 1;
        }
        all[j] = element;
    }
}

/// What [`Active::sweep`] does when there are few sides.
fn sweep(
    lines: &[Line],
    sides: &mut [Measured],
    (top, bottom): (f64, f64),
    rule: FillRule,
    area: IRect,
    room: &mut Room,
    runs: &mut Vec<Run>,
) -> Option<usize> {
    sides.iter_mut().for_each(|s| s.measure(lines, top, bottom));
    sort(sides);
    let (left, right) = (f64::from(area.x0), f64::from(area.x1));
    let mut pen = Pen {
        runs,
        at: area.x0,
        cover: weight(rule, 0),
        level: weight(rule, 0),
    };
    let mut winding = 0;
    let mut work = 0;
    // Nothing to the right of the area can affect it.
    let count = sides.iter().take_while(|s| s.lo < right).count();
    let mut rest = &sides[..count];
    while let Some(side) = rest.first() {
        if side.lo < left {
            return None;
        }
        let dir = side.side.dir;
        let is_alone = |n: usize| rest.get(n).is_none_or(|s| s.lo >= rest[n - 1].hi);
        let own = |s: &Measured| &lines[s.side.at as usize..][..s.count as usize];
        if side.y0 == 0.0 && side.y1 == 1.0 && is_alone(1) {
            if side.hi > right {
                return None;
            }
            let change = weight(rule, winding + dir) - weight(rule, winding);
            winding += dir;
            let level = weight(rule, winding);
            work += pen.cross(side, own(side), (top, bottom), change, level, room);
            rest = &rest[1..];
            continue;
        }
        // Two sides that meet at an extreme of the contour.
        if let Some(other) = rest.get(1)
            && (other.y0, other.y1, other.side.dir) == (side.y0, side.y1, -dir)
            && is_alone(1)
            && is_alone(2)
            && other.hi <= right
        {
            let change = weight(rule, winding + dir) - weight(rule, winding);
            let (before, height) = (weight(rule, winding), side.y1 - side.y0);
            let level = before + change * height;
            work += pen.cross(side, own(side), (top, bottom), change, level, room);
            work += pen.cross(other, own(other), (top, bottom), -change, before, room);
            rest = &rest[2..];
            continue;
        }
        let mut reached = side.hi;
        let mut after = winding + dir * i32::from(side.y0 == 0.0);
        let mut n = 1;
        room.knot.steps.clear();
        let mut is_even = room.knot.pass(side);
        while let Some(next) = rest.get(n).filter(|s| s.lo < reached || !is_even) {
            reached = reached.max(next.hi);
            after += next.side.dir * i32::from(next.y0 == 0.0);
            is_even = room.knot.pass(next);
            n += 1;
        }
        if reached > right {
            return None;
        }
        let first = side.lo.floor();
        let columns = ((reached.ceil() - first) as usize).max(1);
        let Room { cells, knot } = room;
        cells.clear();
        cells.resize(columns, (0.0, 0.0));
        work += knot.untie(lines, &rest[..n], top, (rule, winding), cells, first)? + columns;
        let level = is_even.then(|| weight(rule, after));
        pen.add(first, cells, 1.0, level);
        winding = after;
        rest = &rest[n..];
    }
    pen.go_to(area.x1);
    Some(work)
}
