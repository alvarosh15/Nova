//! Rows of simple shapes.
//!
//! In nearly every row of a letter, or of a drawing, its sides go from top to bottom without
//! touching each other, or come in pairs that meet at an extreme of the contour. Then the winding
//! number between two sides is known without looking at each height, and what a side does to the
//! coverage of the pixels that it crosses is the area to its right. This is as exact as the general
//! method, and much faster.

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
    /// if the row is not simple. `cells` is memory to work with.
    fn sweep(
        active: &mut [Self],
        lines: &[Line],
        rows: (f64, f64),
        rule: FillRule,
        area: IRect,
        cells: &mut Vec<(f64, f64)>,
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
        _: &mut Vec<(f64, f64)>,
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
        cells: &mut Vec<(f64, f64)>,
        runs: &mut Vec<Run>,
    ) -> Option<usize> {
        sweep(lines, active, rows, rule, area, cells, runs)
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

/// What [`Active::sweep`] does when there are few sides.
fn sweep(
    lines: &[Line],
    sides: &mut [Measured],
    (top, bottom): (f64, f64),
    rule: FillRule,
    area: IRect,
    cells: &mut Vec<(f64, f64)>,
    runs: &mut Vec<Run>,
) -> Option<usize> {
    sides.iter_mut().for_each(|s| s.measure(lines, top, bottom));
    sort(sides);
    let (mut reached, right) = (f64::from(area.x0), f64::from(area.x1));
    let mut pen = Pen {
        runs,
        at: area.x0,
        cover: weight(rule, 0),
        level: weight(rule, 0),
    };
    let mut winding = 0;
    // Extent and direction of a side that starts or ends in the row, until the one that it meets.
    let mut open: Option<(f64, f64, i32)> = None;
    let mut work = 0;
    for side in &*sides {
        if side.lo >= right {
            break; // nothing to the right of the area can affect it
        }
        if side.lo < reached || side.hi > right {
            return None;
        }
        reached = side.hi;
        let height = side.y1 - side.y0;
        let (change, level) = match open {
            None => {
                let after = winding + side.side.dir;
                let change = weight(rule, after) - weight(rule, winding);
                if side.y0 == 0.0 && side.y1 == 1.0 {
                    winding = after;
                    (change, weight(rule, winding))
                } else {
                    open = Some((side.y0, side.y1, side.side.dir));
                    (change, pen.level + change * height)
                }
            }
            Some((y0, y1, dir)) if (side.y0, side.y1, side.side.dir) == (y0, y1, -dir) => {
                open = None;
                let change = weight(rule, winding) - weight(rule, winding + dir);
                (change, weight(rule, winding))
            }
            Some(_) => return None,
        };
        let first = side.lo.floor();
        let columns = ((side.hi.ceil() - first) as usize).max(1);
        work += side.count as usize + columns;
        if change == 0.0 {
            continue;
        }
        pen.go_to(first as i32);
        let own = &lines[side.side.at as usize..][..side.count as usize];
        if columns == 1 {
            let mean = |e: &Line, from: f64, to: f64| 0.5 * (e.x_at(from) + e.x_at(to)) - first;
            pen.cover += change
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
            pen.level = level;
            continue;
        }
        let before = pen.level;
        let last = columns - 1;
        // Height of the side to the left of a column.
        let mut above = 0.0;
        if own.len() == 1 {
            let per_column = height / (side.hi - side.lo);
            let in_first = first + 1.0 - side.lo;
            above = in_first * per_column;
            pen.cover += change * above * (0.5 * in_first);
            for i in 1..columns {
                pen.go_to(first as i32 + i as i32);
                let part = if i < last {
                    above += per_column;
                    above - 0.5 * per_column
                } else {
                    let in_last = side.hi - (first + last as f64);
                    above + (height - above) * (1.0 - 0.5 * in_last)
                };
                pen.cover = before + change * part;
            }
        } else {
            cells.clear();
            cells.resize(columns, (0.0, 0.0));
            for e in own {
                let (from, to) = (e.y0.max(top), e.y1.min(bottom));
                add_segment(cells, first, e.x_at(from), e.x_at(to), to - from);
            }
            for (i, (to_the_right, height)) in cells.iter().enumerate() {
                if i > 0 {
                    pen.go_to(first as i32 + i as i32);
                    pen.cover = before;
                }
                pen.cover += change * (above + to_the_right);
                above += height;
            }
        }
        pen.level = level;
    }
    pen.go_to(area.x1);
    Some(work)
}
