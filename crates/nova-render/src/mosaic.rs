//! Shapes painted one after another that share pixels without overlapping, like the pieces of a
//! mosaic.
//!
//! Compositing takes the position of a shape inside a pixel as if it had nothing to do with that
//! of the previous ones. If two shapes meet in the middle of a pixel, the second one hides half of
//! the first one, and a quarter of what is below still shows: a seam between shapes that leave no
//! room for it. While the shapes that arrive are simple enough to know which points of the pixels
//! they take, what each pixel had before them is remembered, and a shape that takes other points
//! than the previous ones covers a part of that, and nothing of them.
//!
//! The opposite happens to crowds of dots of the same colour, much smaller than a pixel. A thousand
//! of them along a line leave the area of the line, but if each one hides its part of what the
//! previous ones have left, nothing is left in the end. Painting them has to be the same as painting
//! their union, so only the points that are new add something. Larger shapes that overlap are
//! composited one over another, as usual: a border drawn twice is darker, and it has to be so from
//! end to end, even if there is something in between that makes this forget the first one.
//!
//! Strokes do not take part in this. [`crate::apart::Row`] does something similar for them, whose
//! geometry proves that they are apart without looking at any pixel.

use crate::raster::IRect;
use crate::scan::Points;

/// What a shape takes of a pixel.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Piece {
    /// Fraction of its area.
    pub(crate) cover: f32,
    pub(crate) points: Points,
    /// Whether it lies between the points, and these are only the nearest ones. They may belong to
    /// its neighbours, so nothing is known to overlap it.
    pub(crate) is_guess: bool,
    /// Whether it belongs to something so small that it may be one of a crowd.
    pub(crate) is_dot: bool,
    /// Sides of a dot, relative to the pixel and inside it.
    pub(crate) bounds: Bounds,
}

/// Left, top, right and bottom.
pub(crate) type Bounds = [f32; 4];

fn area_of([x0, y0, x1, y1]: Bounds) -> f32 {
    (x1 - x0).max(0.0) * (y1 - y0).max(0.0)
}

impl Piece {
    /// Part of something large.
    pub(crate) fn new(cover: f32, points: Points) -> Self {
        Self {
            cover,
            points,
            is_guess: points == 0,
            is_dot: false,
            bounds: [0.0; 4],
        }
    }

    /// Most that it can add to an area that includes `other`: what is left of it without the least
    /// that they have in common, which is what their bounds have, except for the parts of them that
    /// each one leaves empty.
    fn beyond(&self, other: &Self) -> f32 {
        let empty = |piece: &Self| (area_of(piece.bounds) - piece.cover).max(0.0);
        let ([ax0, ay0, ax1, ay1], [bx0, by0, bx1, by1]) = (self.bounds, other.bounds);
        let common = area_of([ax0.max(bx0), ay0.max(by0), ax1.min(bx1), ay1.min(by1)]);
        self.cover - (common - empty(self) - empty(other)).clamp(0.0, self.cover)
    }
}

/// What a pixel had before the shapes that are in it. It takes one line of the caches.
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Cell {
    /// Fraction that the shapes take, and which points.
    sum: f32,
    points: Points,
    /// Those that are not a guess.
    known: Points,
    /// Whether all the shapes are opaque dots of the colour `rgb`.
    is_crowd: bool,
    rgb: [f32; 3],
    /// Colour multiplied by its alpha, alpha, and alpha of the group.
    below: [f32; 5],
}

/// Pixels in a block.
const COLUMNS: usize = 64;

/// Cells of some consecutive pixels.
#[derive(Default)]
struct Block {
    /// The ones that are valid, bit by bit.
    valid: u64,
    /// Empty until one of them is needed.
    cells: Vec<Cell>,
}

/// What is known about the pixels of a row. It can be left for the next shapes that are painted on
/// it.
///
/// Nothing is shared between rows, because which of them are painted together depends on the
/// number of threads.
pub(crate) struct Mosaic {
    /// Whether some pixel may be valid.
    is_used: bool,
    /// From left to right. Most rows have shapes only in a few places.
    blocks: Vec<Block>,
    /// Colour of the last dot.
    last: [f32; 3],
    /// Last dot painted in one of the even columns and in one of the odd ones, and which. If a pixel
    /// has a crowd and its column is here, this is the last dot of the crowd.
    previous: [Option<(usize, Piece)>; 2],
}

impl Default for Mosaic {
    fn default() -> Self {
        Self {
            is_used: false,
            blocks: Vec::new(),
            // It is not equal to any other.
            last: [f32::NAN; 3],
            previous: [None; 2],
        }
    }
}

/// Pixels of the largest surface where shapes go on from one batch to the next.
const MOST_KEPT: usize = 1 << 21;

/// One for each row of a surface, or none if it is too large to keep them.
pub(crate) fn for_rows(rect: IRect) -> Vec<Mosaic> {
    let rows = if rect.area() <= MOST_KEPT {
        rect.height()
    } else {
        0
    };
    (0..rows).map(|_| Mosaic::default()).collect()
}

/// Overlap of two neighbours that is accepted, as a fraction of the points of the smallest one.
/// They are written with a few decimals, and those are not always the same for both.
const MAX_OVERLAP: u32 = 16;
/// Most that a shape can cover of a pixel without any points: the space between two lines of them.
const SLIVER: f32 = 0.25;
/// Excess of the sum of coverages that is only rounding.
const SLACK: f32 = 1.0 / 64.0;

/// Area that a dot adds to the union of its crowd.
///
/// `points` are those of the crowd and `sum` its area, which is spread over the part of the pixel
/// that these stand for. The dot has the fraction `cover` of the pixel, shared equally among the
/// points `dot`. What falls on points that nobody had is new. The rest lies anywhere in the part of
/// the crowd, so it hides what is already there in proportion to how full that part is, as any
/// shape is composited over another one.
///
/// It is never more than `cover`, so the union never has more area than all its dots together, and
/// it does not go on growing beyond the part of the pixel where the dots fall.
fn added_area(points: Points, sum: f32, dot: Points, cover: f32) -> f32 {
    let part = points.count_ones() as f32 / Points::BITS as f32;
    let fullness = if part > 0.0 {
        (sum / part).min(1.0)
    } else {
        sum
    };
    let shared = match dot.count_ones() {
        0 => 1.0,
        count => (points & dot).count_ones() as f32 / count as f32,
    };
    cover * (1.0 - shared * fullness)
}

impl Mosaic {
    /// Something else is painted, or in another place: what comes next starts again.
    #[inline]
    pub(crate) fn close(&mut self) {
        if std::mem::take(&mut self.is_used) {
            self.blocks.iter_mut().for_each(|block| block.valid = 0);
        }
    }

    /// Gets ready for another row.
    pub(crate) fn clear(&mut self) {
        self.close();
        self.last = [f32::NAN; 3];
    }

    /// Whether a dot has the colour of the previous one, so it may be one of a crowd. The rest are
    /// not worth knowing which points they take.
    #[inline]
    pub(crate) fn follows(&mut self, rgb: [f32; 3]) -> bool {
        std::mem::replace(&mut self.last, rgb) == rgb
    }

    /// Blocks with some of the columns `from..to`, which must be some, and the bits of these.
    #[inline]
    fn blocks(&mut self, from: usize, to: usize) -> impl Iterator<Item = (&mut Block, u64)> {
        let count = if self.is_used {
            to.div_ceil(COLUMNS)
        } else {
            0
        };
        let blocks = self.blocks.iter_mut().enumerate().take(count);
        blocks.skip(from / COLUMNS).map(move |(i, block)| {
            let first = i * COLUMNS;
            let (from, to) = (from.max(first) - first, (to - first).min(COLUMNS));
            (
                block,
                u64::MAX << from & u64::MAX >> (u64::BITS as usize - to),
            )
        })
    }

    /// Forgets some pixels, because they have been changed.
    #[inline]
    pub(crate) fn forget(&mut self, from: usize, to: usize) {
        if from < to {
            self.blocks(from, to)
                .for_each(|(block, bits)| block.valid &= !bits);
        }
    }

    /// The same as `forget` with a single pixel.
    #[inline]
    pub(crate) fn forget_one(&mut self, column: usize) {
        if self.is_used
            && let Some(block) = self.blocks.get_mut(column / COLUMNS)
        {
            block.valid &= !(1 << (column % COLUMNS));
        }
    }

    /// Some pixels are the same as before, but with an opaque colour below them.
    pub(crate) fn put_below(&mut self, from: usize, to: usize, rgb: [f32; 3]) {
        if from >= to {
            return;
        }
        for (block, bits) in self.blocks(from, to) {
            let mut left = block.valid & bits;
            while left != 0 {
                let below = &mut block.cells[left.trailing_zeros() as usize].below;
                left &= left - 1;
                let share = 1.0 - below[3];
                for (below, c) in below.iter_mut().zip(rgb) {
                    *below += c * share;
                }
                (below[3], below[4]) = (1.0, 1.0);
            }
        }
    }

    /// Paints a pixel, `px` with straight alpha and the one of its group if there is any, with a
    /// shape that covers the fraction `cover` of it, less than the whole, and takes `points`.
    /// Returns false, without changes, if the shape has to be composited over everything that there
    /// is.
    #[inline]
    pub(crate) fn paint(
        &mut self,
        column: usize,
        px: &mut [f32],
        group: Option<&mut f32>,
        piece: Piece,
        rgb: [f32; 3],
        alpha: f32,
    ) -> bool {
        let (at, bit) = (column / COLUMNS, 1u64 << (column % COLUMNS));
        if self.blocks.len() <= at {
            self.blocks.resize_with(at + 1, Block::default);
        }
        self.is_used = true;
        let block = &mut self.blocks[at];
        if block.cells.is_empty() {
            block.cells.resize(COLUMNS, Cell::default());
        }
        let is_valid = block.valid & bit != 0;
        block.valid |= bit;
        let cell = &mut block.cells[column % COLUMNS];
        let Piece { cover, points, .. } = piece;
        let known = if piece.is_guess { 0 } else { points };
        let is_opaque_dot = piece.is_dot && alpha >= 1.0;
        let is_same = is_valid && is_opaque_dot && cell.is_crowd && cell.rgb == rgb;
        if is_same && cell.sum >= 1.0 {
            // There is nothing left for the rest of the crowd.
            return true;
        }
        let are_apart = |a: Points, b: Points| {
            let least = || a.count_ones().min(b.count_ones());
            a & b == 0 || (a & b).count_ones() * MAX_OVERLAP <= least()
        };
        let previous = match piece.is_dot {
            true => self.previous[column % 2].replace((column, piece)),
            false => None,
        };
        let is_apart = is_valid
            && match is_same {
                // It does not matter which ones overlap, only how much.
                true => points != 0 && are_apart(cell.points, points),
                // If there is no room for a guess, it is over the others and has to be seen.
                false => {
                    cell.sum + cover <= 1.0 + SLACK
                        && (!piece.is_guess || cover <= SLIVER)
                        && are_apart(cell.known, known)
                }
            };
        if !is_apart && !is_same {
            let a = px[3];
            *cell = Cell {
                sum: cover,
                points,
                known,
                is_crowd: is_opaque_dot,
                rgb,
                below: [
                    px[0] * a,
                    px[1] * a,
                    px[2] * a,
                    a,
                    group.map_or(0.0, |g| *g),
                ],
            };
            return false;
        }
        let added = match is_same {
            false => cover,
            true => {
                let previous = previous.filter(|p| p.0 == column);
                let most = previous.map_or(cover, |(_, other)| piece.beyond(&other));
                added_area(cell.points, cell.sum, points, cover).min(most)
            }
        };
        cell.points |= points;
        cell.known |= known;
        let cover = added.min(1.0 - cell.sum).max(0.0);
        let share = cover * alpha;
        cell.sum += cover;
        cell.is_crowd = is_same;
        let [below @ .., below_alpha, below_group] = cell.below;
        let before = px[3];
        let after = (before + share * (1.0 - below_alpha)).min(1.0);
        if after > 0.0 {
            for ((c, below), own) in px.iter_mut().zip(below).zip(rgb) {
                *c = ((*c * before + share * (own - below)) / after).clamp(0.0, 1.0);
            }
        }
        px[3] = after;
        if let Some(g) = group {
            *g = (*g + share * (1.0 - below_group)).min(1.0);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEFT: Points = 0x00ff_00ff_00ff_00ff;
    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const BLUE: [f32; 3] = [0.0, 0.0, 1.0];

    fn near(a: &[f32], b: &[f32]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6)
    }

    #[test]
    fn halves_leave_nothing_of_what_is_below() {
        for (below, group) in [([0.0, 1.0, 0.0, 1.0], 1.0), ([0.0; 4], 0.0)] {
            let mut mosaic = Mosaic::default();
            let mut g = group;
            let mut px = below;
            assert!(!mosaic.paint(1, &mut px, Some(&mut g), Piece::new(0.5, LEFT), RED, 1.0));
            // As anybody would composite the first one.
            px = match below[3] > 0.0 {
                true => [0.5, 0.5, 0.0, 1.0],
                false => [1.0, 0.0, 0.0, 0.5],
            };
            g = 0.5 + 0.5 * group;
            assert!(mosaic.paint(1, &mut px, Some(&mut g), Piece::new(0.5, !LEFT), BLUE, 1.0));
            assert!(near(&px, &[0.5, 0.0, 0.5, 1.0]), "{px:?}");
            assert!((g - 1.0).abs() < 1e-6);
            // One of the colours is below what comes next.
            assert!(!mosaic.paint(1, &mut px, Some(&mut g), Piece::new(0.5, LEFT), BLUE, 1.0));
        }
    }

    #[test]
    fn translucent_shapes_keep_their_part_of_what_is_below() {
        let mut mosaic = Mosaic::default();
        let mut px = [0.0, 1.0, 0.0, 1.0];
        assert!(!mosaic.paint(0, &mut px, None, Piece::new(0.5, LEFT), RED, 0.5));
        px = [0.25, 0.75, 0.0, 1.0];
        assert!(mosaic.paint(0, &mut px, None, Piece::new(0.5, !LEFT), BLUE, 0.5));
        assert!(near(&px, &[0.25, 0.5, 0.25, 1.0]), "{px:?}");
    }

    #[test]
    fn dots_of_one_colour_paint_their_union() {
        let mut mosaic = Mosaic::default();
        let dot = |cover, points| Piece {
            is_dot: true,
            ..Piece::new(cover, points)
        };
        let mut px = [0.0, 0.0, 1.0, 1.0];
        // A quarter of the pixel, displaced a bit each time, but never beyond its left half.
        let points = |i: u32| 0x000f_000f_000f_000f << (i % 5);
        assert!(!mosaic.paint(0, &mut px, None, dot(0.25, points(0)), RED, 1.0));
        px = [0.25, 0.0, 0.75, 1.0];
        for i in 1..100 {
            assert!(mosaic.paint(0, &mut px, None, dot(0.25, points(i)), RED, 1.0));
        }
        assert!(near(&px, &[0.5, 0.0, 0.5, 1.0]), "{px:?}");
        // All over the pixel, but with less area than what was left.
        for i in 0..4 {
            assert!(mosaic.paint(0, &mut px, None, dot(0.1, 0xf << (16 * i + 12)), RED, 1.0));
        }
        assert!(px[0] > 0.8 && px[0] < 0.901, "{px:?}");
        // Until there is nothing left.
        for i in 0..400 {
            let points = 0x0003_0003_0003_0003 << (i % 15);
            assert!(mosaic.paint(0, &mut px, None, dot(0.1, points), RED, 1.0));
        }
        assert!(near(&px, &[1.0, 0.0, 0.0, 1.0]), "{px:?}");
        // Translucent ones add up, and the rest is not painted twice.
        assert!(!mosaic.paint(0, &mut px, None, dot(0.25, points(0)), RED, 0.5));
        assert!(!mosaic.paint(0, &mut px, None, dot(0.25, points(0)), RED, 0.5));
        assert!(!mosaic.paint(0, &mut px, None, dot(0.25, points(0)), RED, 1.0));
        // Something larger is not one of them.
        assert!(mosaic.paint(0, &mut px, None, dot(0.25, points(0)), RED, 1.0));
        assert!(!mosaic.paint(0, &mut px, None, Piece::new(0.25, points(0)), RED, 1.0));
    }

    /// Squares or circles of a colour inside of a pixel, `size` wide. Returns what is painted, the
    /// area of their union, and the sum of their areas.
    fn crowd(size: f32, is_round: bool, places: impl Iterator<Item = [f32; 2]>) -> [f32; 3] {
        const GRID: usize = 512;
        let mut taken = vec![false; GRID * GRID];
        let mut mosaic = Mosaic::default();
        let mut px = [0.0f32, 0.0, 0.0, 1.0];
        let area = match is_round {
            true => size * size * std::f32::consts::FRAC_PI_4,
            false => size * size,
        };
        let mut sum = 0.0;
        for [x, y] in places {
            let bounds = [x, y, x + size, y + size];
            let [x0, y0, x1, y1] = bounds.map(f64::from);
            let piece = Piece {
                cover: area,
                points: crate::scan::box_points(nova_core::Rect::new(x0, y0, x1, y1), 0, 0),
                is_guess: true,
                is_dot: true,
                bounds,
            };
            if !mosaic.paint(0, &mut px, None, piece, RED, 1.0) {
                px[0] += (1.0 - px[0]) * area;
            }
            sum += area;
            assert!(px[0] <= sum * 1.001, "{px:?} {sum}");
            let cells = |from: f32| {
                let place = |v: f32| (v * GRID as f32 - 0.5).ceil() as usize;
                place(from)..place(from + size).min(GRID)
            };
            for row in cells(y) {
                for column in cells(x) {
                    let from = |cell: usize, start: f32| {
                        (cell as f32 + 0.5) / GRID as f32 - start - size * 0.5
                    };
                    let far = from(column, x).hypot(from(row, y));
                    taken[row * GRID + column] |= !is_round || far <= size * 0.5;
                }
            }
        }
        let union = taken.iter().filter(|t| **t).count() as f32 / (GRID * GRID) as f32;
        [px[0], union, sum]
    }

    #[test]
    fn crowds_never_have_more_area_than_their_dots() {
        let mut seed = 5u64;
        let mut random = move || {
            seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        for (size, is_round) in [(0.05f32, false), (0.1, true), (0.02, false), (0.06, true)] {
            for density in [0.02, 0.1, 0.3, 0.6, 1.0, 2.0, 6.0] {
                let count = (density / (size * size)).ceil() as usize;
                let (mut error, mut bias) = (0.0f32, 0.0);
                const PIXELS: usize = 24;
                for _ in 0..PIXELS {
                    let places = (0..count).map(|_| [(); 2].map(|()| random() * (1.0 - size)));
                    let [painted, union, _] = crowd(size, is_round, places);
                    error = error.max((painted - union).abs());
                    bias += (painted - union) / PIXELS as f32;
                }
                let case = format!("{size} {is_round} {density}: {error} {bias}");
                assert!(error < 0.1 && bias.abs() < 0.07, "{case}");
            }
        }
    }

    #[test]
    fn trails_of_dots_do_not_fill_what_is_beside_them() {
        // Each square almost over the previous one, along lines with several slopes.
        for slope in [0.0, 0.3, 0.8] {
            let places = (0..2000).map(|i| i as f32 / 2000.0 * 0.95);
            let places = places.map(|x| [x, 0.1 + x * slope]);
            let [painted, union, _] = crowd(0.05, false, places);
            assert!(painted > union * 0.9, "{slope}: {painted} {union}");
            assert!(painted < union * 1.5, "{slope}: {painted} {union}");
        }
    }

    #[test]
    fn what_is_unknown_starts_again() {
        let mut mosaic = Mosaic::default();
        let mut px = [0.5, 0.5, 0.5, 1.0];
        let paint = |mosaic: &mut Mosaic, px: &mut [f32; 4], points| {
            mosaic.paint(2, px, None, Piece::new(0.4, points), RED, 0.5)
        };
        assert!(!paint(&mut mosaic, &mut px, LEFT));
        mosaic.forget(2, 3);
        assert!(!paint(&mut mosaic, &mut px, LEFT));
        mosaic.forget_one(2);
        assert!(!paint(&mut mosaic, &mut px, LEFT));
        assert!(paint(&mut mosaic, &mut px, !LEFT));
        mosaic.close();
        assert!(!paint(&mut mosaic, &mut px, LEFT));
        // Out of the band.
        assert!(!mosaic.paint(70, &mut px, None, Piece::new(0.4, LEFT), RED, 1.0));
        mosaic.forget(5, 900);
        mosaic.forget_one(900);
    }

    #[test]
    fn slivers_fit_while_there_is_room() {
        let mut mosaic = Mosaic::default();
        let mut px = [0.0, 1.0, 0.0, 1.0];
        assert!(!mosaic.paint(0, &mut px, None, Piece::new(0.5, LEFT), RED, 1.0));
        px = [0.5, 0.5, 0.0, 1.0];
        // With points of the others, or without any.
        let sliver = |points| Piece {
            is_guess: true,
            ..Piece::new(0.125, points)
        };
        for points in [1, 0, 3, 0] {
            assert!(mosaic.paint(0, &mut px, None, sliver(points), BLUE, 1.0));
        }
        assert!(near(&px, &[0.5, 0.0, 0.5, 1.0]), "{px:?}");
        // This one is over them, and it has to be seen.
        assert!(!mosaic.paint(0, &mut px, None, sliver(1), BLUE, 1.0));
        // Its points do not prevent others from being beside it, but the ones that are known do.
        assert!(mosaic.paint(0, &mut px, None, Piece::new(0.4, LEFT), RED, 1.0));
        assert!(!mosaic.paint(0, &mut px, None, Piece::new(0.02, 1), BLUE, 1.0));
    }

    #[test]
    fn shapes_go_on_over_what_is_put_below() {
        let mut mosaic = Mosaic::default();
        let mut px = [0.0; 4];
        let first = Piece::new(0.5, LEFT);
        for column in [63, 65] {
            assert!(!mosaic.paint(column, &mut px, None, first, RED, 1.0));
        }
        mosaic.put_below(64, 90, [0.0, 1.0, 0.0]);
        for (column, before, after) in [
            (63, [1.0, 0.0, 0.0, 0.5], [0.5, 0.0, 0.5, 1.0]),
            (65, [0.5, 0.5, 0.0, 1.0], [0.5, 0.0, 0.5, 1.0]),
        ] {
            px = before;
            let second = Piece::new(0.5, !LEFT);
            assert!(mosaic.paint(column, &mut px, None, second, BLUE, 1.0));
            assert!(near(&px, &after), "{px:?}");
        }
    }

    #[test]
    fn crowds_start_with_two_dots_of_one_colour() {
        let mut mosaic = Mosaic::default();
        assert!(!mosaic.follows(RED));
        assert!(mosaic.follows(RED));
        assert!(!mosaic.follows(BLUE));
        assert!(!mosaic.follows(RED));
        // Whatever ends the shapes of a row does not end its crowds, but another row does.
        mosaic.close();
        assert!(mosaic.follows(RED));
        mosaic.clear();
        assert!(!mosaic.follows(RED));
    }

    #[test]
    fn large_surfaces_keep_nothing() {
        assert_eq!(for_rows(IRect::new(0, -5, 9, 35)).len(), 40);
        assert_eq!(for_rows(IRect::new(0, 0, 0, 0)).len(), 0);
        assert_eq!(for_rows(IRect::new(0, 0, 1 << 20, 3)).len(), 0);
    }
}
