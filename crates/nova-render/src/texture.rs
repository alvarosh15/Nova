//! Content drawn once on a surface of its own, and copied from there wherever it appears smaller.
//!
//! A [`Texture`] always has several texels per pixel of the copies, each one with the average of its
//! area, so the copies are as sharp as drawing the content at their size.

use crate::raster::{Canvas, CoverageMask, IRect, threads_for};
use crate::upright;
use crate::work::WorkMeter;
use nova_core::pool::par_chunks_mut;
use nova_core::{Matrix, NovaResult, Point, Rect};
use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;

/// Units per side of a texture, for the coordinates of textures that do not repeat.
const UNIT_BITS: u32 = 40;
/// Texels for each pixel of the page, per side.
const TEXELS: f64 = 16.0;
/// Points examined at most in each pixel of the page, per side. What a pixel takes of a texel is
/// anything, so they have to be more than the texels. Inside of a texture there is no need for so
/// many: whatever is there is averaged again.
const POINTS: usize = 32;
/// Work units of each pixel of a copy, at most. There are more points, but looking at one takes a
/// small fraction of what a unit does.
const MOST_WORK: usize = 64;
/// Limits of the size of a texture: per side, and logarithm of the total.
const MIN_SIDE: usize = 64;
const MAX_BITS: u32 = 20;
/// Tiling patterns use higher texel density and a 22-bit ceiling (2048x2048 max) so rotated nested
/// cells preserve sharp sub-pixel detail, paired with 16x16 bilinear page sampling (256 subpixels
/// matching 8-bit coverage precision).
const TILING_TEXELS: f64 = 64.0;
const TILING_POINTS: usize = 16;
const TILING_MAX_BITS: u32 = 22;
/// Limits of the sides of the textures that are copied at points. The smaller ones stand for groups
/// that are seen whole in a pixel, so their few points have to be a good sample of them: all of the
/// copies have the same error in their average colour, and it adds up from one to the next.
const MIN_POINT_SIDE: usize = 1024;
/// The same for groups that paint something besides other groups. Their texels are averages, so what
/// is blended above them is only right if they are much smaller than what there is to be seen.
const MIN_PAINTED_SIDE: usize = 2048;
const MAX_POINT_SIDE: usize = 2048;
/// Values that the detail of a texture may take between two powers of two. Copies of similar size
/// share the texture that way.
const DETAIL_STEPS: f64 = 4.0;
/// Contents smaller than this on both sides, in pixels, are seen as their average colour.
const FLAT: f64 = 0.5;
/// Coordinates further than this many textures away are not told apart.
const FAR: f64 = (1u64 << 22) as f64;

/// Texels of some size, with their colours multiplied by their alpha.
pub(crate) struct Level {
    /// Logarithms in base two of the number of columns and rows.
    columns: u32,
    rows: u32,
    texels: Vec<[f32; 4]>,
}

pub(crate) struct Texture {
    finest: Arc<Level>,
    /// The same with larger texels, made when they are needed.
    coarser: RefCell<Vec<Arc<Level>>>,
    /// Average colour, not multiplied by its alpha, and alpha.
    pub(crate) average: [f32; 4],
}

/// Where a texture goes.
pub(crate) struct Placement {
    /// From device space to a space where the texture takes the unit square.
    pub(crate) from_device: Matrix,
    /// Whether the texture fills the plane with copies of itself.
    pub(crate) repeats: bool,
    pub(crate) resolution: Resolution,
}

/// Resolution of the texture that suits copies of some size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Resolution {
    /// Texels that the copies need, powers of two.
    pub(crate) columns: usize,
    pub(crate) rows: usize,
    /// Size of the texture, which may be larger so that what is inside is not too small either.
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Texels for each pixel of the page, rounded. Infinity when only the average colour matters.
    pub(crate) detail: f64,
    /// Points to examine in each pixel of the copies, per side.
    pub(crate) grid: usize,
    /// Whether repeating non-upright copies should use bilinear texel interpolation.
    pub(crate) bilinear: bool,
}

impl Resolution {
    /// For copies of `size` pixels on a device that has `detail` pixels for each one of the page.
    pub(crate) fn new(size: (f64, f64), detail: f64) -> Self {
        Self::build(size, detail, TEXELS, MAX_BITS, POINTS, false, false)
    }

    /// Higher-fidelity resolution for tiling pattern cells, bounded by `max_memory_bytes`.
    pub(crate) fn for_tiling(size: (f64, f64), detail: f64, max_memory_bytes: usize) -> Self {
        let min_bits = (MIN_SIDE * MIN_SIDE).ilog2();
        let budget_texels = max_memory_bytes / (8 * size_of::<[f32; 4]>());
        let budget_bits = budget_texels.max(MIN_SIDE * MIN_SIDE).ilog2();
        let max_bits = TILING_MAX_BITS.min(budget_bits).max(min_bits);
        Self::build(
            size,
            detail,
            TILING_TEXELS,
            max_bits,
            TILING_POINTS,
            true,
            detail <= 1.0,
        )
    }

    /// For groups of `size` pixels that are copied at points, without averaging their texels, or
    /// `None` if the texture would have fewer texels than they have pixels. `paints` tells whether
    /// they have something besides other groups.
    pub(crate) fn at_points(size: (f64, f64), detail: f64, paints: bool) -> Option<Self> {
        let least = match paints {
            true => MIN_PAINTED_SIDE,
            false => MIN_POINT_SIDE,
        };
        // Halving the size has to halve the number of texels, whatever the rounding errors.
        let side = |size: f64| {
            let bits = (size.log2() - 1e-3).ceil().max(0.0) as u32;
            (bits <= MAX_POINT_SIDE.ilog2()).then(|| (1usize << bits).max(least))
        };
        let (width, height) = (side(size.0)?, side(size.1)?);
        let across = width as f64 * detail / size.0;
        let along = height as f64 * detail / size.1;
        Some(Self {
            columns: width,
            rows: height,
            width,
            height,
            detail: across.min(along).log2().round().exp2().max(2.0),
            grid: 1,
            bilinear: false,
        })
    }

    fn build(
        size: (f64, f64),
        detail: f64,
        texels_target: f64,
        max_bits: u32,
        points: usize,
        keep_rendered_size: bool,
        bilinear: bool,
    ) -> Self {
        let page_flat = is_flat(size, detail);
        let surface_flat = if detail.is_infinite() {
            is_flat(size, 1.0)
        } else {
            page_flat
        };
        // Halving the size has to halve the number of texels, whatever the rounding errors.
        let side = |size: f64| {
            let bits = (size / detail * texels_target).log2() - 0.25;
            1usize << bits.ceil().clamp(0.0, f64::from(max_bits)) as u32
        };
        let (mut columns, mut rows) = match page_flat {
            true => (1, 1),
            false => (side(size.0), side(size.1)),
        };
        while columns.max(MIN_SIDE) * rows.max(MIN_SIDE) > 1 << max_bits {
            match columns >= rows {
                true => columns /= 2,
                false => rows /= 2,
            }
        }
        let (width, height) = (columns.max(MIN_SIDE), rows.max(MIN_SIDE));
        if keep_rendered_size && !page_flat {
            columns = width;
            rows = height;
        } else if keep_rendered_size && !surface_flat {
            // Sub-page-pixel pattern rendered onto an upscaled parent cell canvas:
            // match the ripmap level to the child's actual texel span on this surface so spatial
            // masking within the parent cell stays accurate without minification aliasing.
            let surf = |s: f64, max_s: usize| {
                let bits = s.log2().ceil().clamp(0.0, f64::from(max_bits)) as u32;
                (1usize << bits).min(max_s)
            };
            columns = surf(size.0, width);
            rows = surf(size.1, height);
        }
        let detail_inside = match page_flat {
            true => f64::INFINITY,
            false => {
                let across = width as f64 * detail / size.0;
                let along = height as f64 * detail / size.1;
                let steps = (across.min(along).log2() * DETAIL_STEPS).round();
                (steps / DETAIL_STEPS).exp2().max(1.0)
            }
        };
        let texels = (columns as f64 / size.0).max(rows as f64 / size.1);
        let grid = match detail <= 1.0 {
            true => (points as f64).min(4.0 * texels),
            false if detail.is_infinite() => (4.0f64).min(2.0 * texels),
            false => (texels_target / detail).max(2.0 * texels),
        };
        Self {
            columns,
            rows,
            width,
            height,
            detail: detail_inside,
            grid: grid.ceil().clamp(2.0, points as f64) as usize,
            bilinear,
        }
    }

    /// Work units that it takes to copy the texture on `area`.
    pub(crate) fn work(&self, area: IRect) -> u64 {
        let points = (self.grid * self.grid).min(MOST_WORK);
        (area.area() as u64).saturating_mul(points as u64)
    }

    /// Surface where the texture is drawn.
    pub(crate) fn surface(&self) -> IRect {
        IRect::new(0, 0, self.width as i32, self.height as i32)
    }
}

/// Whether contents of `size` pixels are too small to be told apart on the page, when the device
/// has `detail` pixels for each one of it.
pub(crate) fn is_flat(size: (f64, f64), detail: f64) -> bool {
    size.0.max(size.1) < FLAT * detail
}

/// Size in pixels of the image of a rectangle of `size` by `m`.
pub(crate) fn size_on_device(m: Matrix, size: (f64, f64)) -> (f64, f64) {
    (size.0 * m.a.hypot(m.b), size.1 * m.c.hypot(m.d))
}

/// From device space to a space where the image of `area` by `m` takes the unit square, however
/// large or small `m` is. `None` if that image has no area.
pub(crate) fn to_unit(m: Matrix, area: Rect) -> Option<Matrix> {
    let (width, height) = (area.width(), area.height());
    let (across, along) = size_on_device(m, (width, height));
    if ![across, along].iter().all(|v| v.is_normal()) {
        return None;
    }
    // Directions of the sides.
    let (a, b) = (m.a * width / across, m.b * width / across);
    let (c, d) = (m.c * height / along, m.d * height / along);
    let sine = a * d - b * c;
    if sine.abs() <= 1e-12 {
        return None;
    }
    let (x, y) = (sine * across, sine * along);
    let (a, b, c, d) = (d / x, -b / y, -c / x, a / y);
    let e = -(m.e * a + m.f * c) - area.x0 / width;
    let f = -(m.e * b + m.f * d) - area.y0 / height;
    let finite = [a, b, c, d, e, f].iter().all(|v| v.is_finite());
    finite.then(|| Matrix::new(a, b, c, d, e, f))
}

impl Level {
    /// Number of columns and rows.
    pub(crate) fn size(&self) -> (usize, usize) {
        (1 << self.columns, 1 << self.rows)
    }

    pub(crate) fn row(&self, row: usize) -> &[[f32; 4]] {
        &self.texels[row << self.columns..][..1 << self.columns]
    }

    /// Puts in `out` the texels under the pixels `inside` of the row whose first one has its centre at
    /// `first`. All of them have to be inside of the texture.
    pub(crate) fn take(
        &self,
        from_device: Matrix,
        first: Point,
        inside: Range<usize>,
        out: &mut [[f32; 4]],
    ) {
        let m = from_device;
        let first = m.transform_point(first);
        let (columns, rows) = self.size();
        let one = (1u64 << UNIT_BITS) as f64;
        let units = |v: f64| (v.clamp(-FAR, FAR) * one) as i64;
        let skipped = inside.start as f64;
        let mut u = units(first.x + skipped * m.a);
        let mut v = units(first.y + skipped * m.b);
        let (du, dv) = (units(m.a), units(m.b));
        let (last_column, last_row) = (columns as i64 - 1, rows as i64 - 1);
        let (to_column, to_row) = (UNIT_BITS - self.columns, UNIT_BITS - self.rows);
        for texel in &mut out[inside] {
            // Rounding may leave the points of the border out by a hair.
            let column = (u >> to_column).clamp(0, last_column) as usize;
            let row = (v >> to_row).clamp(0, last_row) as usize;
            *texel = self.texels[(row << self.columns) | column];
            u = u.wrapping_add(du);
            v = v.wrapping_add(dv);
        }
    }

    /// Averages of the texels in groups, down to the given logarithms of columns and rows.
    fn reduced(&self, columns: u32, rows: u32) -> Self {
        let (columns, rows) = (columns.min(self.columns), rows.min(self.rows));
        let (dx, dy) = (self.columns - columns, self.rows - rows);
        let share = 1.0 / (1u64 << (dx + dy)) as f32;
        let mut texels = vec![[0.0f32; 4]; 1 << (columns + rows)];
        for (y, row) in self.texels.chunks_exact(1 << self.columns).enumerate() {
            let out = &mut texels[(y >> dy) << columns..][..1 << columns];
            for (group, out) in row.chunks_exact(1 << dx).zip(out) {
                for texel in group {
                    for (o, c) in out.iter_mut().zip(texel) {
                        *o += c;
                    }
                }
            }
        }
        for texel in &mut texels {
            texel.iter_mut().for_each(|c| *c *= share);
        }
        Self {
            columns,
            rows,
            texels,
        }
    }
}

/// Points that are looked after together: whether there is anything on them is known at once.
pub(crate) const RUN: usize = 8;

/// Some points of a row, with their colours multiplied by their alpha.
pub(crate) type Run = [[f32; 4]; RUN];

/// The texels of a [`Level`] to be taken by the thousand: half as large, and by blocks, so that those
/// that are close in any direction are so in memory too.
pub(crate) struct Compact {
    columns: u32,
    rows: u32,
    /// Each one with [`pack`].
    texels: Vec<u64>,
    /// For each square of `1 << NEAR` texels per side, whether there is something in it or in those
    /// around it.
    near: Vec<bool>,
}

impl Compact {
    /// Logarithm of the side of the blocks.
    const BLOCK: u32 = 3;
    const NEAR: u32 = 4;
    const ONE: f32 = 65535.0;

    pub(crate) fn new(level: &Level) -> Self {
        let columns = level.columns.max(Self::BLOCK);
        let rows = level.rows.max(Self::BLOCK);
        let mut texels = vec![0u64; 1 << (columns + rows)];
        let band = 1 << (columns + Self::BLOCK);
        par_chunks_mut(
            &mut texels,
            band,
            threads_for(1 << (columns + rows)),
            |i, out| {
                for y in 0..1usize << Self::BLOCK {
                    // The same texel several times where there are not enough.
                    let row = level.row(((i << Self::BLOCK) | y) >> (rows - level.rows));
                    for x in 0..1usize << columns {
                        let texel = row[x >> (columns - level.columns)];
                        out[Self::at(x as u32, y as u32, columns) as usize] =
                            pack(texel.map(|c| (c * Self::ONE).round() as u16));
                    }
                }
            },
        );
        let near = Self::find_near(&texels, columns, rows);
        Self {
            columns,
            rows,
            texels,
            near,
        }
    }

    fn find_near(texels: &[u64], columns: u32, rows: u32) -> Vec<bool> {
        let side = 1usize << (Self::NEAR - Self::BLOCK);
        let blocks = 1usize << (columns - Self::BLOCK);
        let across = blocks.div_ceil(side);
        let down = (1usize << (rows - Self::BLOCK)).div_ceil(side);
        let mut near = vec![false; across * down];
        for (i, block) in texels.chunks_exact(1 << (2 * Self::BLOCK)).enumerate() {
            if block.iter().any(|texel| *texel != 0) {
                let (x, y) = (i % blocks / side, i / blocks / side);
                for y in y.saturating_sub(1)..(y + 2).min(down) {
                    near[y * across..][x.saturating_sub(1)..(x + 2).min(across)].fill(true);
                }
            }
        }
        near
    }

    #[inline(always)]
    fn at(column: u32, row: u32, columns: u32) -> u32 {
        const INSIDE: u32 = (1 << Compact::BLOCK) - 1;
        ((row >> Self::BLOCK) << (columns + Self::BLOCK))
            | ((column >> Self::BLOCK) << (2 * Self::BLOCK))
            | ((row & INSIDE) << Self::BLOCK)
            | (column & INSIDE)
    }

    /// The texels under the pixels of a row. The one whose centre is `first` has the place `skipped`
    /// in the first run.
    pub(crate) fn line(&self, from_device: Matrix, first: Point, skipped: usize) -> Line<'_> {
        let m = from_device;
        let first = m.transform_point(first);
        // Texels, with a fraction. The rounding errors of each run start again.
        let units = |v: f64, bits: u32| {
            let one = f64::from(1u32 << bits) * f64::from(1u32 << Line::FRACTION);
            (v.clamp(-FAR, FAR) * one * Line::PRECISE) as i64
        };
        let step = (units(m.a, self.columns), units(m.b, self.rows));
        let back = |start: i64, step: i64| start.wrapping_sub(step.wrapping_mul(skipped as i64));
        let start = (
            back(units(first.x, self.columns), step.0),
            back(units(first.y, self.rows), step.1),
        );
        // Whether all the texels of a run are, from the one in the middle, no further than the side
        // of a square of `near`.
        let most = (1u32 << (Self::NEAR + Line::FRACTION)) / (RUN / 2) as u32;
        let is_dense = [step.0, step.1]
            .iter()
            .all(|s| Line::settle(*s).unsigned_abs() <= most);
        Line {
            of: self,
            start,
            step,
            is_dense,
        }
    }
}

/// Texels under a row of points.
pub(crate) struct Line<'a> {
    of: &'a Compact,
    start: (i64, i64),
    step: (i64, i64),
    is_dense: bool,
}

impl Line<'_> {
    // Keep 36 fractional bits between runs. Within a run, a 2048-wide texture
    // needs just 11 integer bits, so retain 16 fractional bits in i32. This
    // bounds drift from truncating the step to less than 1/8192 texel per run.
    const FRACTION: u32 = 16;
    const EXTRA: u32 = 36 - Self::FRACTION;
    const PRECISE: f64 = (1u64 << Self::EXTRA) as f64;

    #[inline(always)]
    fn settle(v: i64) -> i32 {
        (v >> Self::EXTRA).clamp(-(1 << 30), 1 << 30) as i32
    }

    /// Whether there may be something in a run.
    #[inline(always)]
    pub(crate) fn has_some(&self, run: usize) -> bool {
        if !self.is_dense {
            return true;
        }
        let middle = (run * RUN + RUN / 2) as i64;
        let place = |start: i64, step: i64, bits: u32| {
            let texel = Self::settle(start.wrapping_add(step.wrapping_mul(middle)));
            (texel >> Self::FRACTION).clamp(0, (1 << bits) - 1) as usize >> Compact::NEAR
        };
        let column = place(self.start.0, self.step.0, self.of.columns);
        let row = place(self.start.1, self.step.1, self.of.rows);
        let across = (1usize << self.of.columns).div_ceil(1 << Compact::NEAR);
        self.of.near.get(row * across + column) != Some(&false)
    }

    /// Puts in `out` the texels of a run, times `alpha`. Returns whether there is something in them.
    #[inline(always)]
    pub(crate) fn take(&self, run: usize, alpha: f32, out: &mut Run) -> bool {
        let Compact { columns, rows, .. } = self.of;
        let points = (run * RUN) as i64;
        let place = |start: i64, step: i64, bits: u32| {
            let first = Self::settle(start.wrapping_add(step.wrapping_mul(points)));
            let step = Self::settle(step);
            let end = first.wrapping_add(step.wrapping_mul(RUN as i32 - 1));
            let most = (1u32 << (bits + Self::FRACTION)) - 1;
            // Steps that are not so large cannot go round and come back.
            let is_inside = step.unsigned_abs() < 1 << 27 && (first as u32).max(end as u32) <= most;
            (first, step, is_inside, most)
        };
        let (x, dx, is_across, width) = place(self.start.0, self.step.0, *columns);
        let (y, dy, is_down, height) = place(self.start.1, self.step.1, *rows);
        let by = alpha / Compact::ONE;
        if is_across && is_down {
            return self.gather(by, out, |i| {
                let (x, y) = (x + dx * i, y + dy * i);
                (x as u32, y as u32)
            });
        }
        // Rounding may leave the points of the border out by a hair, and those out of the box may be
        // anywhere.
        self.gather(by, out, |i| {
            let x = x.wrapping_add(dx.wrapping_mul(i)).max(0) as u32;
            let y = y.wrapping_add(dy.wrapping_mul(i)).max(0) as u32;
            (x.min(width), y.min(height))
        })
    }

    /// Puts in `out`, times `by`, the texels at the coordinates that `place` gives for each one.
    #[inline(always)]
    fn gather(&self, by: f32, out: &mut Run, place: impl Fn(i32) -> (u32, u32)) -> bool {
        let mut any = 0;
        for (i, out) in (0i32..).zip(out) {
            let (x, y) = place(i);
            let (column, row) = (x >> Self::FRACTION, y >> Self::FRACTION);
            let texel = self.of.texels[Compact::at(column, row, self.of.columns) as usize];
            any |= texel;
            *out = unpack(texel).map(|c| f32::from(c) * by);
        }
        any != 0
    }
}

/// Four components that are read at once.
#[inline(always)]
fn pack([a, b, c, d]: [u16; 4]) -> u64 {
    u64::from(a) | u64::from(b) << 16 | u64::from(c) << 32 | u64::from(d) << 48
}

#[inline(always)]
fn unpack(v: u64) -> [u16; 4] {
    [
        v as u16,
        (v >> 16) as u16,
        (v >> 32) as u16,
        (v >> 48) as u16,
    ]
}

/// Values of a soft mask on the unit square, interpolated between them.
pub(crate) struct SmoothMask {
    side: usize,
    values: Vec<f32>,
}

impl SmoothMask {
    /// Sides to be tried, from the smallest one.
    pub(crate) const SIDES: [usize; 2] = [256, 1024];
    /// Error of the values of a mask that is good enough, at any point and on average, when they are
    /// predicted from half of the columns and rows. With all of them there are half or a quarter.
    const MOST_ERROR: f32 = 1.0 / 128.0;
    const MEAN_ERROR: f32 = 1.0 / 4096.0;
    /// Pixels of a row that are done at once if all of them take less than a square.
    const RUN: usize = 8;

    /// The `side` by `side` values at the centres of its squares, if what is between them can be told.
    pub(crate) fn new(side: usize, values: Vec<f32>) -> Option<Self> {
        if side < 4 || values.len() != side * side || !values.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (mut sum, mut worst) = (0.0f64, 0.0f32);
        let mut check = |value: f32, expected: f32| {
            let error = (value - expected).abs();
            sum += f64::from(error);
            worst = worst.max(error);
        };
        for y in (0..side - 2).step_by(2) {
            let rows = [0, 1, 2].map(|i| &values[(y + i) * side..][..side]);
            for x in (0..side - 2).step_by(2) {
                let [a, b, c, d] = [rows[0][x], rows[0][x + 2], rows[2][x], rows[2][x + 2]];
                check(rows[0][x + 1], (a + b) / 2.0);
                check(rows[1][x], (a + c) / 2.0);
                check(rows[1][x + 1], (a + b + c + d) / 4.0);
            }
        }
        let count = (side * side) as f64;
        let is_smooth = worst <= Self::MOST_ERROR && sum / count <= f64::from(Self::MEAN_ERROR);
        is_smooth.then_some(Self { side, values })
    }

    #[inline(always)]
    fn sample(&self, u: f32, v: f32, most: f32) -> f32 {
        let x = u.clamp(0.0, most);
        let y = v.clamp(0.0, most);
        let (column, row) = (x as usize, y as usize);
        let (fx, fy) = (x - column as f32, y - row as f32);
        let at = row * self.side + column;
        let values = &self.values;
        let a0 = values[at];
        let a1 = values[at + 1];
        let b0 = values[at + self.side];
        let b1 = values[at + self.side + 1];
        let above = a0 + (a1 - a0) * fx;
        let below = b0 + (b1 - b0) * fx;
        above + (below - above) * fy
    }

    /// Multiplies `out` by the values at the pixels that start with the one whose centre is `first`.
    pub(crate) fn multiply(&self, from_device: Matrix, first: Point, out: &mut [f32]) {
        if out.is_empty() {
            return;
        }
        let m = from_device;
        let first = m.transform_point(first);
        let side = self.side as f64;
        // Between the centres of the first square and the last one, both included.
        let most = (self.side - 1) as f32 - 1e-3;
        let (u, v) = ((first.x * side - 0.5) as f32, (first.y * side - 0.5) as f32);
        let (du, dv) = ((m.a * side) as f32, (m.b * side) as f32);
        if du.abs().max(dv.abs()) * Self::RUN as f32 > 1.0 {
            for (i, o) in out.iter_mut().enumerate() {
                let fi = i as f32;
                *o *= self.sample(u + fi * du, v + fi * dv, most);
            }
            return;
        }
        // What is closer than the values that are known can be interpolated too.
        let du_run = du * Self::RUN as f32;
        let dv_run = dv * Self::RUN as f32;
        let inv_run = 1.0 / Self::RUN as f32;
        let mut start = self.sample(u, v, most);
        let (mut xu, mut yv) = (u, v);
        for run in out.chunks_mut(Self::RUN) {
            xu += du_run;
            yv += dv_run;
            let end = self.sample(xu, yv, most);
            let step = (end - start) * inv_run;
            for (j, o) in run.iter_mut().enumerate() {
                *o *= start + j as f32 * step;
            }
            start = end;
        }
    }
}

/// Colour and alpha of the sum of `count` texels.
pub(crate) fn settle(sum: [f32; 4], count: f32) -> [f32; 4] {
    if sum[3] <= 0.0 {
        return [0.0; 4];
    }
    let [r, g, b, a] = sum;
    let color = |c: f32| (c / a).min(1.0);
    [color(r), color(g), color(b), (a / count).min(1.0)]
}

impl Texture {
    /// The contents of `canvas`, whose sides must be powers of two.
    pub(crate) fn new(canvas: Canvas) -> Self {
        let (width, height) = (canvas.rect.width(), canvas.rect.height());
        debug_assert!(width.is_power_of_two() && height.is_power_of_two());
        let mut sum = [0.0f64; 4];
        let mut multiplied = |px: &[f32]| {
            let texel = [px[0] * px[3], px[1] * px[3], px[2] * px[3], px[3]];
            for (s, c) in sum.iter_mut().zip(texel) {
                *s += f64::from(c);
            }
            texel
        };
        let texels = canvas.data.chunks_exact(4).map(&mut multiplied).collect();
        let count = (width * height) as f64;
        Self {
            average: settle(sum.map(|s| (s / count) as f32), 1.0),
            finest: Arc::new(Level {
                columns: width.ilog2(),
                rows: height.ilog2(),
                texels,
            }),
            coarser: RefCell::default(),
        }
    }

    pub(crate) fn byte_size(&self) -> usize {
        // The coarser levels take less than the finest one, all together, when both sides halve.
        size_of_val(&self.finest.texels[..]) * 2
    }

    /// Size of the finest level alone, for textures that are always sampled at full resolution.
    pub(crate) fn finest_byte_size(&self) -> usize {
        size_of_val(&self.finest.texels[..])
    }

    /// The level with the given number of columns and rows, powers of two, or the nearest one.
    pub(crate) fn level(&self, columns: usize, rows: usize) -> Arc<Level> {
        let finest = &self.finest;
        let columns = columns.max(1).ilog2().min(finest.columns);
        let rows = rows.max(1).ilog2().min(finest.rows);
        if (columns, rows) == (finest.columns, finest.rows) {
            return Arc::clone(finest);
        }
        let mut coarser = self.coarser.borrow_mut();
        if let Some(known) = coarser
            .iter()
            .find(|l| (l.columns, l.rows) == (columns, rows))
        {
            return Arc::clone(known);
        }
        let level = Arc::new(finest.reduced(columns, rows));
        coarser.push(Arc::clone(&level));
        level
    }
}

/// Copies `texture` on the pixels of `area`, except on those that `through` leaves out.
pub(crate) fn draw(
    texture: &Texture,
    place: &Placement,
    area: IRect,
    through: Option<&CoverageMask>,
    max_bytes: usize,
    work: &WorkMeter,
) -> NovaResult<Canvas> {
    let mut canvas = Canvas::transparent(area, max_bytes)?;
    if area.is_empty() {
        return Ok(canvas);
    }
    let resolution = &place.resolution;
    work.charge(resolution.work(area))?;
    let level = &*texture.level(resolution.columns, resolution.rows);
    if upright::copy(level, place, area, through, &mut canvas) {
        return Ok(canvas);
    }
    let Level { columns, rows, .. } = *level;
    if place.repeats {
        if resolution.bilinear && columns >= 1 && rows >= 1 {
            copy_bilinear_repeat(level, place, area, through, &mut canvas);
        } else {
            // A copy takes 2^64 units, so arithmetic wraps around where the next one starts.
            let units = |v: f64| ((v - v.floor()) * 18_446_744_073_709_551_616.0) as u64;
            let texel = |v: u64, bits: u32| (v >> 1 >> (63 - bits)) as usize;
            let find = |u, v| Some((texel(v, rows) << columns) | texel(u, columns));
            copy(level, place, area, through, &mut canvas, units, find);
        }
    } else {
        let one = (1u64 << UNIT_BITS) as f64;
        // Negative coordinates become very large ones.
        let units = |v: f64| ((v.clamp(-FAR, FAR) * one).floor() as i64) as u64;
        let texel = |v: u64, bits: u32| (v >> (UNIT_BITS - bits)) as usize;
        let find = |u: u64, v: u64| {
            ((u | v) >> UNIT_BITS == 0).then(|| (texel(v, rows) << columns) | texel(u, columns))
        };
        copy(level, place, area, through, &mut canvas, units, find);
    }
    Ok(canvas)
}

/// Which ones of the `count` pixels from `x0` on of the row `y` have their centre where `from_device`
/// takes it into the unit square.
pub(crate) fn inside_unit(from_device: Matrix, y: i32, x0: i32, count: usize) -> Range<usize> {
    let m = from_device;
    let first = m.transform_point(Point::new(f64::from(x0) + 0.5, f64::from(y) + 0.5));
    let mut inside = 0.0..count as f64;
    for (start, step) in [(first.x, m.a), (first.y, m.b)] {
        // Pixels `i` such that `start + i * step` is in the unit interval.
        let ends = [-start / step, (1.0 - start) / step];
        if ends.iter().any(|v| v.is_nan()) || step == 0.0 {
            if !(0.0..1.0).contains(&start) {
                return 0..0;
            }
            continue;
        }
        // Inverting the transforms of two adjacent groups can put their
        // shared edge a few ulps apart. Resolve ties toward the included
        // edge of [0, 1). In reverse order the interval is open on the left.
        const TIE: f64 = 1e-9; // in sample spacings
        let tie = if step < 0.0 { TIE } else { -TIE };
        inside.start = inside.start.max(ends[0].min(ends[1]) + tie);
        inside.end = inside.end.min(ends[0].max(ends[1]) + tie);
    }
    let inside = inside.start.ceil() as usize..inside.end.ceil() as usize;
    match inside.is_empty() {
        true => 0..0,
        false => inside,
    }
}

/// Result of a group to be taken at points, the centres of the pixels, without averaging anything.
#[derive(Clone, Copy)]
pub struct Points<'a> {
    /// From device space to a space where the box of the group takes the unit square.
    pub(crate) from_device: Matrix,
    pub(crate) from: PointSource<'a>,
}

#[derive(Clone, Copy)]
pub(crate) enum PointSource<'a> {
    /// Drawn on the unit square.
    Level(&'a Level),
    /// Drawn in device space, without cutting it to its box.
    Canvas(&'a Canvas),
}

impl Points<'_> {
    /// Finds the colours, multiplied by their alpha, of the pixels from `x0` on of the row `y`.
    /// Those out of the returned range have none.
    pub(crate) fn row(&self, y: i32, x0: i32, out: &mut [[f32; 4]]) -> Range<usize> {
        let mut inside = inside_unit(self.from_device, y, x0, out.len());
        if inside.is_empty() {
            return 0..0;
        }
        match self.from {
            PointSource::Level(level) => {
                let first = Point::new(f64::from(x0) + 0.5, f64::from(y) + 0.5);
                level.take(self.from_device, first, inside.clone(), out);
            }
            PointSource::Canvas(canvas) => {
                let rect = canvas.rect;
                if y < rect.y0 || y >= rect.y1 {
                    return 0..0;
                }
                let column = |x: i32| (i64::from(x) - i64::from(x0)).max(0) as usize;
                inside.start = inside.start.max(column(rect.x0));
                inside.end = inside.end.min(column(rect.x1));
                if inside.is_empty() {
                    return 0..0;
                }
                let (from, to) = (x0 + inside.start as i32, x0 + inside.end as i32);
                let pixels = canvas.row(y, from, to).chunks_exact(4);
                for (texel, px) in out[inside.clone()].iter_mut().zip(pixels) {
                    *texel = [px[0] * px[3], px[1] * px[3], px[2] * px[3], px[3]];
                }
            }
        }
        inside
    }
}

/// Puts in the pixels `tile` of `out` the averages of `points`, which are `grid` by `grid` in each
/// one.
pub(crate) fn average(points: &Points<'_>, grid: usize, tile: IRect, out: &mut Canvas) {
    let (rect, width) = (out.rect, out.rect.width());
    let skipped = (tile.x0 - rect.x0) as usize;
    let from = (tile.y0 - rect.y0) as usize * width * 4;
    let lines = &mut out.data[from..][..tile.height() * width * 4];
    let threads = threads_for(tile.area() * grid * grid);
    par_chunks_mut(lines, width * 4, threads, |row, out| {
        let mut sums = vec![[0.0f32; 4]; tile.width()];
        let mut line = vec![[0.0f32; 4]; tile.width() * grid];
        for i in 0..grid {
            let y = (tile.y0 + row as i32) * grid as i32 + i as i32;
            let found = points.row(y, tile.x0 * grid as i32, &mut line);
            line[..found.start].fill([0.0; 4]);
            line[found.end.max(found.start)..].fill([0.0; 4]);
            for (sum, group) in sums.iter_mut().zip(line.chunks_exact(grid)) {
                for texel in group {
                    for (s, c) in sum.iter_mut().zip(texel) {
                        *s += c;
                    }
                }
            }
        }
        let pixels = out[skipped * 4..].chunks_exact_mut(4);
        for (px, sum) in pixels.zip(sums) {
            px.copy_from_slice(&settle(sum, (grid * grid) as f32));
        }
    });
}

/// Averages at every pixel the texels that `find` gives for the coordinates of its points, which
/// `units` turns into integers.
fn copy(
    level: &Level,
    place: &Placement,
    area: IRect,
    through: Option<&CoverageMask>,
    canvas: &mut Canvas,
    units: impl Fn(f64) -> u64 + Sync,
    find: impl Fn(u64, u64) -> Option<usize> + Sync,
) {
    let m = place.from_device;
    let grid = place.resolution.grid.max(1);
    let count = grid * grid;
    let at = |k: usize| (k as f64 + 0.5) / grid as f64;
    // Displacement of each point from the corner of its pixel.
    let points: Vec<(u64, u64)> = (0..count)
        .map(|i| {
            let (x, y) = (at(i % grid), at(i / grid));
            (units(x * m.a + y * m.c), units(x * m.b + y * m.d))
        })
        .collect();
    let threads = threads_for(area.area().saturating_mul(count) / 8);
    par_chunks_mut(&mut canvas.data, area.width() * 4, threads, |row, out| {
        let y = area.y0 + row as i32;
        let covered = through.map(|mask| mask.row(y, area.x0, area.x1));
        for (column, px) in out.chunks_exact_mut(4).enumerate() {
            if covered.is_some_and(|c| c[column] <= 0.0) {
                continue;
            }
            let corner = Point::new(f64::from(area.x0) + column as f64, f64::from(y));
            let corner = m.transform_point(corner);
            let (u, v) = (units(corner.x), units(corner.y));
            let mut sum = [0.0f32; 4];
            for (du, dv) in &points {
                let Some(at) = find(u.wrapping_add(*du), v.wrapping_add(*dv)) else {
                    continue;
                };
                if let Some(texel) = level.texels.get(at) {
                    for (s, c) in sum.iter_mut().zip(texel) {
                        *s += c;
                    }
                }
            }
            px.copy_from_slice(&settle(sum, count as f32));
        }
    });
}

/// Averages bilinearly interpolated texels of a repeating power-of-two texture at every pixel,
/// using 64-bit wrapping fixed-point coordinates so period boundaries wrap without branching.
fn copy_bilinear_repeat(
    level: &Level,
    place: &Placement,
    area: IRect,
    through: Option<&CoverageMask>,
    canvas: &mut Canvas,
) {
    let m = place.from_device;
    let grid = place.resolution.grid.max(1);
    let count = grid * grid;
    let col_bits = level.columns;
    let row_bits = level.rows;
    let col_shift_r = 64 - col_bits;
    let row_shift_r = 64 - row_bits;
    let col_mask = (1usize << col_bits) - 1;
    let row_mask = (1usize << row_bits) - 1;
    let half_u = 1u64 << (63 - col_bits);
    let half_v = 1u64 << (63 - row_bits);
    let units = |v: f64| ((v - v.floor()) * 18_446_744_073_709_551_616.0) as u64;
    let at = |k: usize| (k as f64 + 0.5) / grid as f64;
    let points: Vec<(u64, u64)> = (0..count)
        .map(|i| {
            let (x, y) = (at(i % grid), at(i / grid));
            (units(x * m.a + y * m.c), units(x * m.b + y * m.d))
        })
        .collect();
    let texels = &level.texels;
    let threads = threads_for(area.area().saturating_mul(count) / 4);
    par_chunks_mut(&mut canvas.data, area.width() * 4, threads, |row, out| {
        let y = area.y0 + row as i32;
        let covered = through.map(|mask| mask.row(y, area.x0, area.x1));
        for (column, px) in out.chunks_exact_mut(4).enumerate() {
            if covered.is_some_and(|c| c[column] <= 0.0) {
                continue;
            }
            let corner = Point::new(f64::from(area.x0) + column as f64, f64::from(y));
            let corner = m.transform_point(corner);
            let u0 = units(corner.x).wrapping_sub(half_u);
            let v0 = units(corner.y).wrapping_sub(half_v);
            let mut sum = [0.0f32; 4];
            for &(du, dv) in &points {
                let uu = u0.wrapping_add(du);
                let vv = v0.wrapping_add(dv);
                let x0 = (uu >> col_shift_r) as usize;
                let y0 = (vv >> row_shift_r) as usize;
                let x1 = (x0 + 1) & col_mask;
                let y1 = (y0 + 1) & row_mask;
                let fu = ((uu << col_bits) >> 48) as f32 * (1.0 / 65536.0);
                let fv = ((vv << row_bits) >> 48) as f32 * (1.0 / 65536.0);
                let r0 = y0 << col_bits;
                let r1 = y1 << col_bits;
                let t00 = texels[r0 | x0];
                let t10 = texels[r0 | x1];
                let t01 = texels[r1 | x0];
                let t11 = texels[r1 | x1];
                let w11 = fu * fv;
                let w10 = fu - w11;
                let w01 = fv - w11;
                let w00 = 1.0 - fu - w01;
                sum[0] += t00[0] * w00 + t10[0] * w10 + t01[0] * w01 + t11[0] * w11;
                sum[1] += t00[1] * w00 + t10[1] * w10 + t01[1] * w01 + t11[1] * w11;
                sum[2] += t00[2] * w00 + t10[2] * w10 + t01[2] * w01 + t11[2] * w11;
                sum[3] += t00[3] * w00 + t10[3] * w10 + t01[3] * w01 + t11[3] * w11;
            }
            px.copy_from_slice(&settle(sum, count as f32));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::{Winding, rasterize_mask};
    use nova_core::Budget;
    use nova_core::path::{FillRule, Path};

    #[test]
    fn copies_are_never_enlarged() {
        for detail in [1.0, 2.0, 8.0, 64.0] {
            for (w, h) in [
                (0.6, 0.1),
                (3.0, 7.0),
                (32.0, 32.0),
                (500.0, 511.0),
                (9000.0, 0.3),
            ] {
                let r = Resolution::new((w * detail, h * detail), detail);
                assert!(r.width.is_power_of_two() && r.height.is_power_of_two());
                assert!(r.columns <= r.width && r.rows <= r.height);
                assert!(r.width * r.height <= 1 << MAX_BITS);
                let texels = (r.columns as f64 / w).min(r.rows as f64 / h);
                assert!(
                    texels >= if w < 1000.0 { 2.0 } else { 1.0 },
                    "{w} {h} {r:?}"
                );
                // What is inside has at least the detail that it is drawn with.
                let real = (r.width as f64 / w).min(r.height as f64 / h).max(1.0);
                assert!((0.9..1.1).contains(&(r.detail / real)), "{w} {h} {r:?}");
            }
        }
        let flat = Resolution::new((0.4, 0.3), 1.0);
        assert_eq!(
            (flat.columns, flat.width, flat.detail),
            (1, MIN_SIDE, f64::INFINITY)
        );
        // Nothing can be seen inside something that is flat.
        assert!(is_flat((1e30, 1e30), flat.detail));
        assert_eq!(
            Resolution::new((64.0, 64.0), flat.detail),
            Resolution { grid: 2, ..flat }
        );
    }

    #[test]
    fn matrices_of_any_scale_can_be_inverted() {
        for scale in [1e-40, 1e-16, 1.0, 1e19, 1e40] {
            let m = Matrix::new(
                0.6 * scale,
                0.8 * scale,
                -0.8 * scale,
                0.6 * scale,
                3.0,
                4.0,
            );
            let area = Rect::new(-10.0, 5.0, 90.0, 25.0);
            let unit = to_unit(m, area).unwrap();
            for (p, expected) in [
                (Point::new(-10.0, 5.0), (0.0, 0.0)),
                (Point::new(90.0, 5.0), (1.0, 0.0)),
                (Point::new(-10.0, 25.0), (0.0, 1.0)),
            ] {
                let q = unit.transform_point(m.transform_point(p));
                // The translation hides the smallest scales.
                if scale >= 1.0 {
                    assert!(
                        (q.x - expected.0).hypot(q.y - expected.1) < 1e-9,
                        "{scale} {q:?}"
                    );
                }
            }
        }
        let none = |a, b, c, d| {
            to_unit(
                Matrix::new(a, b, c, d, 0.0, 0.0),
                Rect::new(0.0, 0.0, 1.0, 1.0),
            )
        };
        assert!(none(1.0, 2.0, 2.0, 4.0).is_none());
        assert!(none(0.0, 0.0, 0.0, 1.0).is_none());
        assert!(none(f64::NAN, 0.0, 0.0, 1.0).is_none());
        assert!(none(f64::INFINITY, 0.0, 0.0, 1.0).is_none());
    }

    /// Texture of 4 x 2 texels: a red and transparent chequered board.
    fn board() -> Texture {
        let mut canvas = Canvas::transparent(IRect::new(0, 0, 4, 2), 1 << 20).unwrap();
        for (i, px) in canvas.data.chunks_exact_mut(4).enumerate() {
            if (i / 4 + i % 4) % 2 == 0 {
                px.copy_from_slice(&[1.0, 0.0, 0.0, 1.0]);
            }
        }
        Texture::new(canvas)
    }

    /// Copies `columns` x `rows` texels of the board, examining `grid` x `grid` points per pixel.
    fn copies(
        m: Matrix,
        repeats: bool,
        (columns, rows, grid): (usize, usize, usize),
        area: IRect,
        through: Option<&CoverageMask>,
    ) -> Canvas {
        let place = Placement {
            from_device: m,
            repeats,
            resolution: Resolution {
                columns,
                rows,
                grid,
                ..Resolution::new((1.0, 1.0), 1.0)
            },
        };
        draw(
            &board(),
            &place,
            area,
            through,
            1 << 20,
            &WorkMeter::default(),
        )
        .unwrap()
    }

    #[test]
    fn levels_keep_the_average() {
        let texture = board();
        assert_eq!(texture.average, [1.0, 0.0, 0.0, 0.5]);
        for (columns, rows) in [(4, 1), (2, 2), (2, 1), (1, 1)] {
            let level = texture.level(columns, rows);
            assert_eq!(level.texels.len(), columns * rows);
            assert!(level.texels.iter().all(|t| *t == [0.5, 0.0, 0.0, 0.5]));
            assert!(Arc::ptr_eq(&level, &texture.level(columns, rows)));
        }
        // More texels than there are.
        assert!(Arc::ptr_eq(&texture.level(64, 64), &texture.finest));
    }

    #[test]
    fn repeated_textures_fill_the_plane() {
        // A texel per pixel, displaced by whole textures and mirrored.
        let area = IRect::new(-9, -5, 9, 5);
        for (sign, shift) in [(1.0, 0.0), (1.0, 7.0), (-1.0, -3.0)] {
            let m = Matrix::new(sign / 4.0, 0.0, 0.0, 0.5, shift, 2.0);
            let canvas = copies(m, true, (4, 2, 1), area, None);
            for y in area.y0..area.y1 {
                for x in area.x0..area.x1 {
                    let column = if sign > 0.0 { x } else { -1 - x };
                    let red = (column + y).rem_euclid(2) == 0;
                    let expected = if red { [1.0, 0.0, 0.0, 1.0] } else { [0.0; 4] };
                    assert_eq!(canvas.pixel(x, y), expected, "{x} {y} {sign}");
                }
            }
        }
    }

    #[test]
    fn single_textures_end_at_their_edges() {
        let mask = CoverageMask::filled(IRect::new(-2, -2, 1, 5), 1.0, 1 << 20).unwrap();
        // The texture takes from (0.5, 0) to (2.5, 2).
        let m = Matrix::new(0.5, 0.0, 0.0, 0.5, -0.25, 0.0);
        let canvas = copies(m, false, (1, 1, 4), IRect::new(-2, -2, 5, 5), None);
        assert_eq!(canvas.pixel(0, 0), [1.0, 0.0, 0.0, 0.25]);
        assert_eq!(canvas.pixel(1, 1), [1.0, 0.0, 0.0, 0.5]);
        assert_eq!(canvas.pixel(2, 0), [1.0, 0.0, 0.0, 0.25]);
        for (x, y) in [(-1, 0), (3, 0), (0, -1), (1, 2), (4, 4)] {
            assert_eq!(canvas.pixel(x, y), [0.0; 4], "{x} {y}");
        }
        // Pixels outside the mask are not even looked at.
        let area = IRect::new(-2, -2, 1, 5);
        let masked = copies(m, false, (1, 1, 4), area, Some(&mask));
        assert_eq!(masked.pixel(0, 0), [1.0, 0.0, 0.0, 0.25]);
        let none = CoverageMask::filled(area, 0.0, 1 << 20).unwrap();
        let masked = copies(m, false, (1, 1, 4), area, Some(&none));
        assert!(masked.data.iter().all(|c| *c == 0.0));
    }

    #[test]
    fn extreme_placements_do_not_overflow() {
        let area = IRect::new(0, 0, 3, 3);
        for scale in [0.0, 1e-300, 1e18, 1e300, f64::INFINITY, f64::NAN] {
            for repeats in [true, false] {
                let m = Matrix::new(scale, 0.0, 0.0, -scale, scale, 0.0);
                let canvas = copies(m, repeats, (4, 2, 3), area, None);
                assert!(canvas.data.iter().all(|c| (0.0..=1.0).contains(c)));
            }
        }
    }

    #[test]
    fn slanted_edges_have_the_coverage_of_the_shape() {
        let mut canvas = Canvas::transparent(IRect::new(0, 0, 4, 4), 1 << 20).unwrap();
        canvas.data.fill(1.0);
        let texture = Texture::new(canvas);
        let area = IRect::new(0, 0, 40, 40);
        for (n, angle) in [0.1f64, 0.7, 1.2, 2.5].into_iter().enumerate() {
            for (w, h) in [(24.0, 9.0), (8.0, 3.5), (1.6, 14.0)] {
                let (sin, cos) = angle.sin_cos();
                let m = Matrix::new(w * cos, w * sin, -h * sin, h * cos, 20.3, 11.6);
                let place = Placement {
                    from_device: m.invert().unwrap(),
                    repeats: false,
                    resolution: Resolution::new((w, h), 1.0),
                };
                let work = WorkMeter::default();
                let found = draw(&texture, &place, area, None, 1 << 20, &work).unwrap();
                let mut path = Path::new();
                path.push_rect(0.0, 0.0, 1.0, 1.0);
                let rule = Winding::Fill(FillRule::NonZero);
                let origin = [Point::new(0.0, 0.0)];
                let exact =
                    rasterize_mask(&path.transform(m), &origin, rule, area, &Budget::default())
                        .unwrap();
                let mut sum = 0.0;
                for (i, px) in found.data.chunks_exact(4).enumerate() {
                    let (x, y) = ((i % 40) as i32, (i / 40) as i32);
                    let error = px[3] - exact.get(x, y);
                    sum += error;
                    assert!(error.abs() < 0.05, "{n} {w} {h} ({x}, {y}): {error}");
                }
                assert!(sum.abs() < 0.1, "{n} {w} {h}: {sum}");
            }
        }
    }

    #[test]
    fn tiling_resolution_keeps_rendered_detail_and_respects_budget() {
        let large_budget = 1usize << 30;
        let r_page = Resolution::for_tiling((10.0, 10.0), 1.0, large_budget);
        assert_eq!((r_page.columns, r_page.rows), (r_page.width, r_page.height));
        assert!(r_page.bilinear);
        assert!(r_page.width * r_page.height <= 1 << TILING_MAX_BITS);

        // Nested tiling cell keeps its full MIN_SIDE resolution and avoids double bilinear blur.
        let r_nested = Resolution::for_tiling((25.6, 25.6), 26.9, large_budget);
        assert_eq!(r_nested.columns, r_nested.width);
        assert_eq!(r_nested.rows, r_nested.height);
        assert!(!r_nested.bilinear);

        // Tight memory budgets clamp the texture ceiling down cleanly.
        let tiny = Resolution::for_tiling((100.0, 100.0), 1.0, 1 << 16);
        assert_eq!((tiny.width, tiny.height), (MIN_SIDE, MIN_SIDE));

        // Flat cells stay 1x1 logical with infinite inner detail.
        let flat = Resolution::for_tiling((0.2, 0.2), 1.0, large_budget);
        assert_eq!(
            (flat.columns, flat.rows, flat.detail),
            (1, 1, f64::INFINITY)
        );

        // Inside a flat parent (detail = inf), a child whose cell is >= FLAT on the parent surface
        // preserves full rendered resolution (so partial masks remain spatially accurate) while
        // keeping infinite inner detail for DAG cache sharing.
        let child = Resolution::for_tiling((64.0, 64.0), f64::INFINITY, large_budget);
        assert_eq!(
            (
                child.columns,
                child.rows,
                child.width,
                child.height,
                child.detail
            ),
            (MIN_SIDE, MIN_SIDE, MIN_SIDE, MIN_SIDE, f64::INFINITY)
        );

        // A child that is itself sub-texel on the parent surface still collapses to 1x1.
        let subtexel = Resolution::for_tiling((0.2, 0.2), f64::INFINITY, large_budget);
        assert_eq!(
            (subtexel.columns, subtexel.rows, subtexel.detail),
            (1, 1, f64::INFINITY)
        );
    }

    #[test]
    fn bilinear_repeat_interpolates_and_wraps_cleanly() {
        // 2x2 repeating texture with distinct colours at each texel.
        let mut canvas = Canvas::transparent(IRect::new(0, 0, 2, 2), 1 << 20).unwrap();
        let colors = [
            [1.0f32, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
        ];
        for (px, c) in canvas.data.chunks_exact_mut(4).zip(colors) {
            px.copy_from_slice(&c);
        }
        let texture = Texture::new(canvas);
        // Slightly rotated matrix so upright::copy defers to copy_bilinear_repeat.
        let (sin, cos) = (0.3f64).sin_cos();
        let m = Matrix::new(cos * 0.25, sin * 0.25, -sin * 0.25, cos * 0.25, 0.0, 0.0);
        let place = Placement {
            from_device: m,
            repeats: true,
            resolution: Resolution {
                columns: 2,
                rows: 2,
                width: 2,
                height: 2,
                grid: 8,
                bilinear: true,
                ..Resolution::new((4.0, 4.0), 1.0)
            },
        };
        let area = IRect::new(-4, -4, 4, 4);
        let out = draw(&texture, &place, area, None, 1 << 20, &WorkMeter::default()).unwrap();
        assert!(out.data.iter().all(|c| (0.0..=1.0).contains(c)));
        // Every pixel is fully opaque because all 4 texels have alpha 1.
        for px in out.data.chunks_exact(4) {
            assert!((px[3] - 1.0).abs() < 1e-4, "{px:?}");
        }
        // Extreme / NaN matrices never panic or produce out-of-range channels.
        for scale in [0.0, 1e-300, 1e300, f64::INFINITY, f64::NAN] {
            let bad = Placement {
                from_device: Matrix::new(scale, 1e-3, -1e-3, scale, scale, 0.0),
                ..place
            };
            let c = draw(
                &texture,
                &bad,
                IRect::new(0, 0, 2, 2),
                None,
                1 << 20,
                &WorkMeter::default(),
            )
            .unwrap();
            assert!(c.data.iter().all(|v| (0.0..=1.0).contains(v)));
        }
    }

    #[test]
    fn neighbouring_boxes_share_samples_on_the_edge() {
        let span = |a, e| inside_unit(Matrix::new(a, 0.0, 0.0, 1.0, e, 0.0), 0, 0, 8);
        // Pixel 4 is on the common edge, with independent rounding errors.
        assert_eq!(span(0.25, -0.125 + f64::EPSILON), 0..4);
        assert_eq!(span(0.25, -1.125 - f64::EPSILON), 4..8);
        assert_eq!(span(-0.25, 1.125), 1..5);
        assert_eq!(span(-0.25, 2.125), 5..8);
    }

    #[test]
    fn points_take_what_lies_under_them() {
        let texture = board();
        let level = texture.level(usize::MAX, usize::MAX);
        let (columns, rows) = level.size();
        let mut canvas = Canvas::transparent(IRect::new(1, 2, 30, 25), 1 << 20).unwrap();
        for (i, px) in canvas.data.chunks_exact_mut(4).enumerate() {
            px.copy_from_slice(&[(i % 7) as f32 / 7.0, 0.5, (i % 3) as f32 / 3.0, 0.25]);
        }
        for m in [
            Matrix::new(20.3, 0.0, 0.0, 17.1, 4.27, 3.31),
            Matrix::new(0.0, 14.6, -19.2, 0.0, 25.1, 2.9),
            Matrix::new(15.7, 6.1, -7.3, 13.9, 9.4, 1.2),
            Matrix::new(-900.0, 310.0, 280.0, 700.0, 80.0, -90.0),
        ] {
            let from_device = m.invert().unwrap();
            let unit = |x: i32, y: i32| {
                let center = Point::new(f64::from(x) + 0.5, f64::from(y) + 0.5);
                from_device.transform_point(center)
            };
            let is_inside = |p: Point| (0.0..1.0).contains(&p.x) && (0.0..1.0).contains(&p.y);
            for from in [PointSource::Level(&level), PointSource::Canvas(&canvas)] {
                let points = Points { from_device, from };
                for y in -5..40 {
                    let mut out = vec![[0.0; 4]; 50];
                    let found = points.row(y, -6, &mut out);
                    for (i, texel) in out.iter().enumerate() {
                        let x = i as i32 - 6;
                        let p = unit(x, y);
                        let expected = match from {
                            _ if !is_inside(p) => [0.0; 4],
                            PointSource::Level(level) => {
                                let column = (p.x * columns as f64) as usize;
                                level.row((p.y * rows as f64) as usize)[column]
                            }
                            PointSource::Canvas(canvas) => {
                                let [r, g, b, a] = canvas.pixel(x, y);
                                [r * a, g * a, b * a, a]
                            }
                        };
                        let texel = if found.contains(&i) { *texel } else { [0.0; 4] };
                        assert_eq!(texel, expected, "{m:?} at {x}, {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn averages_of_points_are_weighted_by_alpha() {
        let tile = IRect::new(2, 1, 4, 2);
        let mut fine = Canvas::transparent(IRect::new(4, 2, 8, 4), 1 << 20).unwrap();
        // One opaque red point and one translucent blue one in the first pixel.
        fine.data[..8].copy_from_slice(&[1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5]);
        let points = Points {
            from_device: Matrix::new(0.1, 0.0, 0.0, 0.1, 0.0, 0.0),
            from: PointSource::Canvas(&fine),
        };
        let mut out = Canvas::transparent(IRect::new(0, 0, 5, 3), 1 << 20).unwrap();
        average(&points, 2, tile, &mut out);
        assert_eq!(out.pixel(2, 1), [1.0 / 1.5, 0.0, 0.5 / 1.5, 1.5 / 4.0]);
        assert_eq!(out.data.iter().filter(|v| **v > 0.0).count(), 3);
    }

    #[test]
    fn textures_for_points_are_never_enlarged() {
        for size in [0.01, 1.0, 1023.0, 1024.0, 1025.0, 1500.0, 2048.0] {
            let resolution = Resolution::at_points((size, size / 3.0), 16.0, false).unwrap();
            assert!(resolution.width as f64 >= size.max(1024.0));
            assert_eq!((resolution.grid, resolution.columns), (1, resolution.width));
            let detail = resolution.width as f64 * 16.0 / size;
            assert!((resolution.detail / detail).log2().abs() <= 2.1, "{size}");
        }
        assert!(Resolution::at_points((2100.0, 4.0), 16.0, false).is_none());
    }

    #[test]
    fn compact_texels_are_the_same_ones() {
        for (width, height) in [(64, 16), (2, 128), (8, 8)] {
            let mut canvas = Canvas::transparent(IRect::new(0, 0, width, height), 1 << 24).unwrap();
            for (i, v) in canvas.data.iter_mut().enumerate() {
                *v = (i * 7919 % 1000) as f32 / 999.0;
            }
            let level = Texture::new(canvas).level(usize::MAX, usize::MAX);
            let compact = Compact::new(&level);
            let m = Matrix::new(0.009, 0.004, -0.004, 0.009, 0.2, 0.1);
            for y in 0..60 {
                let first = Point::new(3.5, f64::from(y) + 0.5);
                let (mut a, mut b) = ([[0.0; 4]; 50], [[[0.0; 4]; RUN]; 7]);
                level.take(m, first, 0..50, &mut a);
                let line = compact.line(m, first, 3);
                for (i, run) in b.iter_mut().enumerate() {
                    assert!(line.has_some(i));
                    assert!(line.take(i, 0.5, run));
                }
                let b = &b.as_flattened()[3..];
                for (a, b) in a.iter().flatten().zip(b.iter().flatten()) {
                    assert!((a * 0.5 - b).abs() < 1e-5, "{width}x{height}: {a} {b}");
                }
            }
        }
    }

    #[test]
    fn small_fractional_steps_keep_the_last_sample_on_the_right_texel() {
        let mut canvas = Canvas::transparent(IRect::new(0, 0, 8, 8), 1 << 20).unwrap();
        canvas.data[7 * 4..8 * 4].fill(1.0);
        let level = Texture::new(canvas).level(8, 8);
        let compact = Compact::new(&level);
        // The last sample is just past the boundary at 7. Dropping the
        // fractional step on every advance leaves it in the empty column.
        let step = (1.0 - 1.0 / 32768.0) / 8.0;
        let m = Matrix::new(step, 0.0, 0.0, 1.0, 0.0004 / 8.0, 0.0);
        let first = Point::new(0.0, 0.0);
        let mut expected = [[0.0; 4]; RUN];
        level.take(m, first, 0..RUN, &mut expected);
        let mut actual = [[0.0; 4]; RUN];
        assert!(compact.line(m, first, 0).take(0, 1.0, &mut actual));
        assert_eq!(actual, expected);
    }

    #[test]
    fn extreme_lines_do_not_overflow() {
        let compact = Compact::new(&board().level(usize::MAX, usize::MAX));
        for scale in [
            0.0,
            1e-300,
            1e4,
            65536.0,
            1e18,
            -1e300,
            f64::INFINITY,
            f64::NAN,
        ] {
            let m = Matrix::new(scale, 1.0, -1.0, scale, scale, 0.0);
            let line = compact.line(m, Point::new(1e6, -1e6), 7);
            for i in [0, 1, 1000] {
                line.has_some(i);
                line.take(i, 1.0, &mut [[0.0; 4]; RUN]);
            }
        }
    }

    #[test]
    fn empty_texels_are_told_without_taking_them() {
        let mut canvas = Canvas::transparent(IRect::new(0, 0, 128, 256), 1 << 24).unwrap();
        for (i, px) in canvas.data.chunks_exact_mut(4).enumerate() {
            let (x, y) = (i % 128, i / 128);
            if (x as i32 - 40).pow(2) + (y as i32 - 170).pow(2) < 60 {
                px.fill(1.0);
            }
        }
        let compact = Compact::new(&Texture::new(canvas).level(usize::MAX, usize::MAX));
        let mut skipped = 0;
        for scale in [0.3, 1.0, 3.9, 20.0] {
            let across = scale / 128.0;
            let m = Matrix::new(
                across * 0.8,
                across * 0.3,
                -across * 0.6,
                across * 0.4,
                0.3,
                0.2,
            );
            for y in -40..40 {
                let line = compact.line(m, Point::new(0.5, f64::from(y) + 0.5), 2);
                for i in 0..20 {
                    let any = line.take(i, 1.0, &mut [[0.0; 4]; RUN]);
                    let expected = line.has_some(i);
                    assert!(expected || !any, "{scale} {y} {i}");
                    skipped += usize::from(!expected);
                }
            }
        }
        assert!(skipped > 500, "{skipped}");
    }

    #[test]
    fn only_smooth_masks_are_interpolated() {
        let side = 256;
        let values = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f32> {
            let at = |i: usize| (i as f64 + 0.5) / side as f64;
            let all = (0..side * side).map(|i| f(at(i % side), at(i / side)) as f32);
            all.collect()
        };
        let wave = |x: f64, y: f64| 0.5 + 0.4 * (x * 5.0).sin() * (y * 3.0).cos();
        let mask = SmoothMask::new(side, values(&wave)).expect("it is smooth");
        assert!(SmoothMask::new(side, values(&|x, _| f64::from(x > 0.503))).is_none());
        assert!(SmoothMask::new(side, values(&|x, y| (x * 400.0).sin() * y)).is_none());
        // One by one and by runs, up to the edges.
        for scale in [0.0004, 0.01] {
            let count = (0.95 / scale) as usize;
            let m = Matrix::new(scale, scale / 50.0, 0.0, scale, 0.0, 0.0);
            for y in [0.0, 0.9 / scale] {
                let mut found = vec![0.5f32; count];
                let first = Point::new(0.5, y + 0.5);
                mask.multiply(m, first, &mut found);
                for (i, found) in found.iter().enumerate() {
                    let p = m.transform_point(Point::new(first.x + i as f64, first.y));
                    let error = f64::from(*found) - 0.5 * wave(p.x, p.y);
                    assert!(error.abs() < 0.004, "{scale} {p:?}: {error}");
                }
            }
        }
    }
}
