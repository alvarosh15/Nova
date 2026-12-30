//! Copies of textures whose sides are parallel to those of the pixels.
//!
//! What a pixel takes of each texel is then the product of what it takes along each axis. So its
//! colour is the exact average of the texels under its whole area, each one weighted by the area
//! that they share, and not that of the texels at some of its points. It takes less time too.

use crate::raster::{Canvas, CoverageMask, IRect, threads_for};
use crate::texture::{Level, Placement, settle};
use nova_core::{Matrix, pool::par_chunks_mut};
use std::ops::Range;

/// Texels that a pixel may take along an axis. Any other number is left to the general way.
const TAKEN: Range<f64> = 1e-3..256.0;
/// Pixels further than this from the origin are never painted.
const FAR: f64 = 65536.0;

/// Texels that a pixel takes along an axis, one after another.
#[derive(Clone, Copy, Default)]
struct Span {
    first: usize,
    count: usize,
    /// How much of the first one and of the last one, if there are several.
    ends: [f32; 2],
}

impl Span {
    fn new(from: f64, to: f64) -> Self {
        if from.is_nan() || to.is_nan() || from >= to {
            return Self::default();
        }
        let (first, end) = (from as usize, to.ceil() as usize);
        let count = end - first;
        let ends = match count {
            1 => [to - from, 0.0],
            _ => [(first + 1) as f64 - from, to - (end - 1) as f64],
        };
        Self {
            first,
            count,
            ends: ends.map(|v| v as f32),
        }
    }

    /// Without the texels that it takes in part, whose place is for the ones next to them.
    fn whole(mut self) -> Self {
        const WHOLE: f32 = 1.0 - 1e-6;
        if self.count > 2 && self.ends[0] < WHOLE {
            self.ends[0] += 1.0;
            self.first += 1;
            self.count -= 1;
        }
        if self.count > 2 && self.ends[1] < WHOLE {
            self.ends[1] += 1.0;
            self.count -= 1;
        }
        self
    }

    /// Sum of its texels.
    #[inline(always)]
    fn sum(&self, texels: impl Iterator<Item = [f32; 4]>) -> [f32; 4] {
        let mut sum = [0.0f32; 4];
        for (texel, weight) in texels.zip(self.weights()) {
            for (s, c) in sum.iter_mut().zip(texel) {
                *s += c * weight;
            }
        }
        sum
    }

    #[inline(always)]
    fn weights(&self) -> impl Iterator<Item = f32> {
        let (last, [first_weight, last_weight]) = (self.count.max(1) - 1, self.ends);
        (0..self.count).map(move |i| match i {
            0 => first_weight,
            i if i == last => last_weight,
            _ => 1.0,
        })
    }
}

/// What the pixels of an area take along an axis.
struct Axis {
    spans: Vec<Span>,
    /// Texels for each pixel, and in all.
    taken: f64,
    size: usize,
    repeats: bool,
    is_reversed: bool,
}

impl Axis {
    /// The pixel `i` starts at `start + i * step`, measured in textures of `size` texels.
    fn new(
        (start, step): (f64, f64),
        pixels: Range<i32>,
        size: usize,
        repeats: bool,
        is_whole: bool,
    ) -> Option<Self> {
        let texels = size as f64;
        let taken = step.abs() * texels;
        if !TAKEN.contains(&taken) || !start.is_finite() {
            return None;
        }
        let span = |i: i32| {
            let ends = [i, i + 1].map(|i| start + f64::from(i) * step);
            let (from, to) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
            let span = if repeats {
                let from = (from - from.floor()) * texels;
                Span::new(from, from + taken)
            } else {
                let [from, to] = [from, to].map(|v| (v * texels).clamp(0.0, texels));
                Span::new(from, to)
            };
            if is_whole { span.whole() } else { span }
        };
        Some(Self {
            spans: pixels.map(span).collect(),
            taken,
            size,
            repeats,
            is_reversed: step < 0.0,
        })
    }

    /// First texel that some pixels take, and how many are needed from there on to have those of
    /// each one together.
    fn reach(&self, pixels: Range<usize>) -> (usize, usize) {
        let spans = &self.spans[pixels];
        let (Some(first), Some(last)) = (spans.first(), spans.last()) else {
            return (0, 0);
        };
        let (first, last) = match self.is_reversed {
            true => (last, first),
            false => (first, last),
        };
        if !self.repeats {
            return (
                first.first,
                (last.first + last.count).max(first.first) - first.first,
            );
        }
        let length = (spans.len() as f64 * self.taken).ceil() as usize + 2;
        if length < self.size {
            return (first.first % self.size, length);
        }
        let most = spans.iter().map(|s| s.count).max().unwrap_or(0);
        (0, self.size + most)
    }
}

/// Whether what a texture of `size` texels paints may end where pixels do, along each axis.
///
/// If the copies measure a whole number of pixels, and start where one does, what ends at the border
/// of a pixel in one of them does so in all. The texels that lie on it are the average of both sides,
/// so the ones next to them, which are entirely inside of the pixel, are taken instead. Otherwise
/// such drawings, the only ones that are entirely sharp, would be seen in the next pixels too.
fn ends_with_pixels(from_device: Matrix, size: (usize, usize)) -> [bool; 2] {
    /// Side of the largest texels, in pixels, unless the texture has fewer than it should.
    const MOST: f64 = 0.15;
    const NEAR: f64 = 1e-6;
    let Some(m) = from_device.invert() else {
        return [false; 2];
    };
    let is_whole = |v: f64| (v - v.round()).abs() < NEAR;
    let (columns, rows) = (size.0 as f64, size.1 as f64);
    [(m.a, m.c, m.e), (m.b, m.d, m.f)].map(|(u, v, start)| {
        let texel = (u / columns).abs() + (v / rows).abs();
        texel < MOST && u.abs().min(v.abs()) < NEAR && [u, v, start].into_iter().all(is_whole)
    })
}

/// Does the same as the general way, or returns `false` without having done anything.
pub(crate) fn copy(
    level: &Level,
    place: &Placement,
    area: IRect,
    through: Option<&CoverageMask>,
    canvas: &mut Canvas,
) -> bool {
    let (m, repeats) = (place.from_device, place.repeats);
    let (columns, rows) = level.size();
    // Less than the thousandth part of a texel at any pixel.
    let is_lost = |v: f64, size: usize| v.abs() * FAR * size as f64 <= 1e-3;
    let is_upright = is_lost(m.c, columns) && is_lost(m.b, rows);
    let is_turned = is_lost(m.a, columns) && is_lost(m.d, rows);
    let whole = ends_with_pixels(m, (columns, rows));
    let (xs, ys) = (area.x0..area.x1, area.y0..area.y1);
    let (across, along) = match (is_upright, is_turned) {
        (true, _) => (
            Axis::new((m.e, m.a), xs, columns, repeats, whole[0]),
            Axis::new((m.f, m.d), ys, rows, repeats, whole[1]),
        ),
        (_, true) => (
            Axis::new((m.f, m.b), xs, rows, repeats, whole[0]),
            Axis::new((m.e, m.c), ys, columns, repeats, whole[1]),
        ),
        _ => return false,
    };
    let (Some(across), Some(along)) = (across, along) else {
        return false;
    };
    let total = (across.taken * along.taken) as f32;
    let threads = threads_for(area.area().saturating_mul(2));
    par_chunks_mut(&mut canvas.data, area.width() * 4, threads, |row, out| {
        let down = along.spans[row];
        let covered = through.map(|mask| mask.row(area.y0 + row as i32, area.x0, area.x1));
        let is_seen = |x: &usize| {
            covered.is_none_or(|c| c[*x] > 0.0) && across.spans[*x].count > 0 && down.count > 0
        };
        let Some(first) = (0..area.width()).find(is_seen) else {
            return;
        };
        let last = (first..area.width()).rfind(is_seen).unwrap_or(first);
        // First the texels of the row of pixels, with those along the other axis added up.
        let (start, length) = across.reach(first..last + 1);
        let mut line = vec![[0.0f32; 4]; length];
        if is_upright {
            for (i, weight) in down.weights().enumerate() {
                let texels = level.row((down.first + i) % rows);
                let mut at = start;
                let mut left = &mut line[..];
                while !left.is_empty() {
                    let (piece, rest) = left.split_at_mut(left.len().min(columns - at));
                    for (sum, texel) in piece.iter_mut().zip(&texels[at..]) {
                        for (s, c) in sum.iter_mut().zip(texel) {
                            *s += c * weight;
                        }
                    }
                    (left, at) = (rest, 0);
                }
            }
        } else {
            for (i, sum) in line.iter_mut().enumerate() {
                let texels = level.row((start + i) % rows);
                *sum = down.sum((0..down.count).map(|i| texels[(down.first + i) % columns]));
            }
        }
        for x in (first..=last).filter(is_seen) {
            let span = &across.spans[x];
            let at = (span.first + across.size - start) % across.size;
            if let Some(texels) = line.get(at..at + span.count) {
                let sum = span.sum(texels.iter().copied());
                out[x * 4..][..4].copy_from_slice(&settle(sum, total));
            }
        }
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture::{Resolution, Texture};
    use crate::work::WorkMeter;
    use nova_core::Point;

    fn noise(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 40) as f64 / (1u64 << 24) as f64
    }

    fn level(columns: usize, rows: usize, seed: &mut u64) -> std::sync::Arc<Level> {
        let rect = IRect::new(0, 0, columns as i32, rows as i32);
        let mut canvas = Canvas::transparent(rect, 1 << 24).unwrap();
        canvas.data.fill_with(|| noise(seed) as f32);
        Texture::new(canvas).level(columns, rows)
    }

    fn placement(to_device: Matrix, repeats: bool) -> Placement {
        Placement {
            from_device: to_device.invert().unwrap(),
            repeats,
            resolution: Resolution::new((9.0, 9.0), 1.0),
        }
    }

    /// Average of many points of a pixel, by the definition.
    fn expected(level: &Level, place: &Placement, x: i32, y: i32) -> [f64; 4] {
        const POINTS: usize = 160;
        let (columns, rows) = level.size();
        let mut sum = [0.0; 4];
        for i in 0..POINTS * POINTS {
            let at = |i: usize| (i as f64 + 0.5) / POINTS as f64;
            let p = Point::new(f64::from(x) + at(i % POINTS), f64::from(y) + at(i / POINTS));
            let mut p = place.from_device.transform_point(p);
            if place.repeats {
                p = Point::new(p.x - p.x.floor(), p.y - p.y.floor());
            } else if !(0.0..1.0).contains(&p.x) || !(0.0..1.0).contains(&p.y) {
                continue;
            }
            let column = ((p.x * columns as f64) as usize).min(columns - 1);
            let row = ((p.y * rows as f64) as usize).min(rows - 1);
            for (s, c) in sum.iter_mut().zip(level.row(row)[column]) {
                *s += f64::from(c);
            }
        }
        let alpha = sum[3].max(1e-300);
        let count = (POINTS * POINTS) as f64;
        [
            sum[0] / alpha,
            sum[1] / alpha,
            sum[2] / alpha,
            sum[3] / count,
        ]
    }

    #[test]
    fn pixels_are_the_mean_of_what_lies_under_them() {
        let mut seed = 5;
        // Texels larger and smaller than the pixels, mirrored and turned, that repeat or do not.
        let matrices = [
            Matrix::new(7.3, 0.0, 0.0, 5.9, 2.2, 1.7),
            Matrix::new(-3.1, 0.0, 0.0, 9.7, 8.4, 0.3),
            Matrix::new(0.0, 6.4, -4.7, 0.0, 9.1, 2.6),
            Matrix::new(0.0, -8.8, -7.9, 0.0, 10.5, 9.9),
            Matrix::new(31.7, 0.0, 0.0, 1.3, -11.0, 4.4),
            Matrix::new(0.0, 1.2, 40.3, 0.0, -13.7, 3.8),
        ];
        let area = IRect::new(-2, -1, 12, 11);
        for (columns, rows) in [(16, 16), (64, 4), (1, 2), (1, 1)] {
            let level = level(columns, rows, &mut seed);
            for (m, repeats) in matrices.iter().flat_map(|m| [(*m, true), (*m, false)]) {
                let place = placement(m, repeats);
                let mut canvas = Canvas::transparent(area, 1 << 20).unwrap();
                assert!(copy(&level, &place, area, None, &mut canvas));
                for y in (area.y0..area.y1).step_by(3) {
                    for x in (area.x0..area.x1).step_by(3) {
                        let found = canvas.pixel(x, y);
                        let wanted = expected(&level, &place, x, y);
                        for (c, (a, b)) in found.iter().zip(wanted).enumerate() {
                            // Colours without alpha mean little.
                            let error =
                                (f64::from(*a) - b).abs() * if c < 3 { wanted[3] } else { 1.0 };
                            assert!(
                                error < 0.012,
                                "{m:?} {repeats} {x} {y}: {found:?} {wanted:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rows_and_columns_are_the_same_wherever_the_area_is_cut() {
        let mut seed = 9;
        let level = level(64, 32, &mut seed);
        let area = IRect::new(-20, -9, 50, 41);
        let mut mask = CoverageMask::filled(area, 1.0, 1 << 20).unwrap();
        for alpha in &mut mask.alpha {
            *alpha = if noise(&mut seed) < 0.3 { 0.0 } else { 0.5 };
        }
        for m in [
            Matrix::new(6.1, 0.0, 0.0, -5.3, 2.2, 1.7),
            Matrix::new(8.0, 0.0, 0.0, 4.0, 3.0, 1.0),
            Matrix::new(0.0, 5.7, 4.9, 0.0, 9.1, 2.6),
            Matrix::new(90.0, 0.0, 0.0, 70.0, -30.0, -10.0),
        ] {
            for repeats in [true, false] {
                let place = placement(m, repeats);
                let draw = |area: IRect, through: Option<&CoverageMask>| {
                    let mut canvas = Canvas::transparent(area, 1 << 20).unwrap();
                    assert!(copy(&level, &place, area, through, &mut canvas));
                    canvas
                };
                let whole = draw(area, None);
                assert!(whole.data.iter().all(|c| (0.0..=1.0).contains(c)));
                for part in [
                    IRect::new(-20, -9, -19, -8),
                    IRect::new(-3, 0, 4, 41),
                    IRect::new(7, 13, 50, 14),
                ] {
                    let part_only = draw(part, None);
                    let through = draw(part, Some(&mask));
                    for y in part.y0..part.y1 {
                        for x in part.x0..part.x1 {
                            // To the last bit.
                            assert_eq!(part_only.pixel(x, y), whole.pixel(x, y), "{m:?} {x} {y}");
                            let expected = match mask.get(x, y) > 0.0 {
                                true => whole.pixel(x, y),
                                false => [0.0; 4],
                            };
                            assert_eq!(through.pixel(x, y), expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn whatever_is_not_upright_or_has_other_sizes_is_left_alone() {
        let level = level(16, 16, &mut 3);
        let area = IRect::new(0, 0, 9, 9);
        let tries = |from_device: Matrix| {
            let place = Placement {
                from_device,
                ..placement(Matrix::IDENTITY, true)
            };
            let mut canvas = Canvas::transparent(area, 1 << 20).unwrap();
            let done = copy(&level, &place, area, None, &mut canvas);
            assert!(done || canvas.data.iter().all(|c| *c == 0.0));
            done
        };
        assert!(tries(Matrix::new(0.1, 0.0, 0.0, 0.1, 0.0, 0.0)));
        // Rounding errors turn nothing.
        assert!(tries(Matrix::new(0.1, 1e-14, -1e-14, 0.1, 1e9, 0.0)));
        for (a, b, c, d) in [
            (0.1, 1e-4, 0.0, 0.1),
            (0.1, 0.1, -0.1, 0.1),
            (17.0, 0.0, 0.0, 0.1),
            (1e-6, 0.0, 0.0, 0.1),
            (0.0, 0.0, 0.0, 0.0),
            (1e300, 0.0, 0.0, 1e300),
            (f64::NAN, 0.0, 0.0, 0.1),
            (0.1, 0.0, 0.0, f64::INFINITY),
        ] {
            assert!(!tries(Matrix::new(a, b, c, d, 0.0, 0.0)), "{a} {b} {c} {d}");
        }
        assert!(!tries(Matrix::new(0.1, 0.0, 0.0, 0.1, f64::NAN, 0.0)));
        assert!(!tries(Matrix::new(0.1, 0.0, 0.0, 0.1, 0.0, f64::INFINITY)));
    }

    #[test]
    fn what_a_pixel_takes_of_each_texel() {
        let taken = |span: Span| (span.first, span.weights().collect::<Vec<_>>());
        assert_eq!(taken(Span::new(2.25, 2.75)), (2, vec![0.5]));
        assert_eq!(taken(Span::new(2.25, 4.0)), (2, vec![0.75, 1.0]));
        assert_eq!(taken(Span::new(2.75, 5.5)), (2, vec![0.25, 1.0, 1.0, 0.5]));
        assert_eq!(taken(Span::new(2.75, 5.5).whole()), (3, vec![1.25, 1.5]));
        assert_eq!(taken(Span::new(2.0, 5.0).whole()), (2, vec![1.0; 3]));
        // One of them has to be left.
        assert_eq!(taken(Span::new(2.5, 3.5).whole()), (2, vec![0.5; 2]));
        for (from, to) in [(3.0, 3.0), (4.0, 3.0), (f64::NAN, 3.0), (3.0, f64::NAN)] {
            assert_eq!(taken(Span::new(from, to)), (0, vec![]));
        }
    }

    #[test]
    fn what_ends_at_the_border_of_a_pixel_is_not_seen_in_the_next_one() {
        // Cells of 20 x 12 pixels where every other pixel is painted, in texels that do not fit in
        // the pixels.
        let resolution = Resolution::new((20.0, 12.0), 1.0);
        let (width, height) = (resolution.width, resolution.height);
        assert!(!width.is_multiple_of(20) && !height.is_multiple_of(12));
        let mut canvas = Canvas::transparent(resolution.surface(), 1 << 22).unwrap();
        // Length of the painted part of a texel along an axis with `n` pixels.
        let painted = |i: usize, texels: usize, n: usize, odd: usize| -> f64 {
            let per_texel = n as f64 / texels as f64;
            let (from, to) = (i as f64 * per_texel, (i + 1) as f64 * per_texel);
            let length = |p: usize| (to.min(p as f64 + 1.0) - from.max(p as f64)).max(0.0);
            let pixels = (0..n).filter(|p| p % 2 == odd);
            pixels.map(length).sum::<f64>() / per_texel
        };
        for (i, px) in canvas.data.chunks_exact_mut(4).enumerate() {
            let (x, y) = (i % width, i / width);
            let across = |odd| painted(x, width, 20, odd);
            let along = |odd| painted(y, height, 12, odd);
            let alpha = across(0) * along(0) + across(1) * along(1);
            px.copy_from_slice(&[1.0, 1.0, 1.0, alpha as f32]);
        }
        let texture = Texture::new(canvas);
        let area = IRect::new(-9, -4, 51, 41);
        let copy = |m: Matrix| {
            let from_device = m.invert().unwrap();
            let place = Placement {
                from_device,
                repeats: true,
                resolution,
            };
            let canvas =
                crate::texture::draw(&texture, &place, area, None, 1 << 20, &WorkMeter::default());
            (
                ends_with_pixels(from_device, (width, height)),
                canvas.unwrap(),
            )
        };
        for m in [
            Matrix::new(20.0, 0.0, 0.0, 12.0, 3.0, 2.0),
            Matrix::new(20.0, 0.0, 0.0, -12.0, -5.0, 8.0),
            Matrix::new(0.0, 20.0, 12.0, 0.0, 1.0, 6.0),
        ] {
            let (ends, found) = copy(m);
            assert_eq!(ends, [true; 2], "{m:?}");
            let alphas: Vec<f32> = found.data.chunks_exact(4).map(|px| px[3]).collect();
            assert!(alphas.iter().all(|a| *a == 0.0 || *a > 0.999), "{m:?}");
            let painted = alphas.iter().filter(|a| **a > 0.0).count();
            assert_eq!(painted, area.area() / 2, "{m:?}");
        }
        let turned = Matrix::new(12.0, 16.0, -7.2, 9.6, 0.0, 0.0);
        let moved = Matrix::new(20.0, 0.0, 0.0, 12.0, 0.5, 0.25);
        let scaled = Matrix::new(20.3, 0.0, 0.0, 12.2, 3.0, 2.0);
        for m in [turned, moved, scaled] {
            assert_eq!(copy(m).0, [false; 2], "{m:?}");
        }
        assert_eq!(
            ends_with_pixels(Matrix::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (64, 64)),
            [false; 2]
        );
    }
}
