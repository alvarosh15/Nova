//! Glyphs so small that only their area matters.

use crate::batch::{Batch, Paint};
use crate::raster::IRect;
use crate::stamp::Stamp;
use crate::state::Clip;
use crate::tally::Speck;
use crate::text::{Glyph, Outline};
use nova_core::{Budget, Matrix, NovaResult, Point, Rect};
use std::sync::Arc;

/// Where a glyph with less area is cut by the edge of a pixel changes its colour by less than one
/// level out of 255.
const DOT_AREA: f64 = 1.0 / 256.0;

/// Bounds of a rectangle transformed by `m`.
pub(crate) fn bounds_on(m: Matrix, r: Rect) -> Rect {
    let span = |a: f64, b: f64, c: f64| {
        let (x0, x1) = (a * r.x0, a * r.x1);
        let (y0, y1) = (b * r.y0, b * r.y1);
        (c + x0.min(x1) + y0.min(y1), c + x0.max(x1) + y0.max(y1))
    };
    let (x0, x1) = span(m.a, m.c, m.e);
    let (y0, y1) = span(m.b, m.d, m.f);
    Rect { x0, y0, x1, y1 }
}

/// Whether something with these bounds may be a dot, which depends on its area too.
pub(crate) fn is_small(b: Rect) -> bool {
    let (w, h) = (b.x1 - b.x0, b.y1 - b.y0);
    // Only finite bounds with some area pass.
    w > 0.0 && h > 0.0 && w <= 1.0 && h <= 1.0
}

/// Pixels of a small glyph with the bounds `b` if only its area matters.
#[inline]
pub(crate) fn dot_rect(b: Rect, area: f64, clip: IRect) -> Option<IRect> {
    let rect = IRect::covering(b);
    let fits = (area <= DOT_AREA || rect.area() == 1) && clip.contains(rect);
    fits.then_some(rect)
}

/// Shares out an area, spread evenly over the bounds `b`, among the pixels of `rect`.
#[inline]
pub(crate) fn share_dot(rect: IRect, b: Rect, area: f64, mut to: impl FnMut(i32, i32, f32)) {
    if rect.area() == 1 {
        return to(rect.x0, rect.y0, area.clamp(0.0, 1.0) as f32);
    }
    let share = |pixel: i32, from: f64, to: f64| {
        let pixel = f64::from(pixel);
        (to.min(pixel + 1.0) - from.max(pixel)) / (to - from)
    };
    for y in rect.y0..rect.y1 {
        let row = area * share(y, b.y0, b.y1);
        for x in rect.x0..rect.x1 {
            to(x, y, (row * share(x, b.x0, b.x1)).clamp(0.0, 1.0) as f32);
        }
    }
}

/// Coverage of the pixels where some dots of the same colour have fallen.
#[derive(Default)]
pub(crate) struct Dots {
    pixels: [(i32, i32, f32); 8],
    used: usize,
}

impl Dots {
    /// Adds a dot if it falls in the same pixel as the last one, which takes less time than
    /// [`Dots::add`].
    #[inline]
    pub(crate) fn add_one(&mut self, b: Rect, area: f64) -> bool {
        let Some(last) = self
            .used
            .checked_sub(1)
            .and_then(|i| self.pixels.get_mut(i))
        else {
            return false;
        };
        let (x, y) = (f64::from(last.0), f64::from(last.1));
        let fits = b.x0 >= x && b.x1 <= x + 1.0 && b.y0 >= y && b.y1 <= y + 1.0;
        if fits {
            let a = area.clamp(0.0, 1.0) as f32;
            last.2 += a - last.2 * a;
        }
        fits
    }

    /// Adds a dot. Returns false, without changes, if there is no room for its pixels.
    #[inline]
    pub(crate) fn add(&mut self, rect: IRect, b: Rect, area: f64) -> bool {
        if self.used + rect.area() > self.pixels.len() {
            return false;
        }
        share_dot(rect, b, area, |x, y, a| {
            let known = &mut self.pixels[..self.used];
            // The last ones are the most likely.
            match known.iter_mut().rev().find(|p| p.0 == x && p.1 == y) {
                Some((_, _, cover)) => *cover += a - *cover * a,
                None => {
                    self.pixels[self.used] = (x, y, a);
                    self.used += 1;
                }
            }
        });
        true
    }

    /// Moves the dots to a batch.
    pub(crate) fn paint(&mut self, batch: &mut Batch, clip: &Clip, paint: Paint) {
        let mut rest = &self.pixels[..self.used];
        while let [(x, y, _), ..] = *rest {
            let mut alpha = [0.0; 4];
            let mut count = 0;
            // Neighbours in a row go together.
            for (to, at) in alpha.iter_mut().zip(rest) {
                if (at.0 - count as i32, at.1) != (x, y) {
                    break;
                }
                *to = at.2;
                count += 1;
            }
            rest = &rest[count..];
            if alpha.iter().any(|a| *a > 0.0) {
                let rect = IRect::new(x, y, x + count as i32, y + 1);
                let speck = Speck {
                    rect,
                    cover: alpha,
                    bounds: None,
                };
                batch.pixels(&speck, clip, paint);
            }
        }
        self.used = 0;
    }
}

/// Glyph with some size and orientation, wherever it is.
#[derive(Clone)]
pub(crate) struct Placed {
    pub(crate) outline: Arc<Outline>,
    /// Relative to the position of the glyph.
    pub(crate) bounds: Rect,
    /// `None` if it is too large to be a dot.
    pub(crate) area: Option<f64>,
    /// How to paint it when it is not. `None` if it is huge.
    pub(crate) stamp: Option<Arc<Stamp>>,
}

impl Placed {
    /// `m` places the glyph anywhere.
    pub(crate) fn new(outline: &Arc<Outline>, m: Matrix, budget: &Budget) -> NovaResult<Self> {
        let m = Matrix {
            e: 0.0,
            f: 0.0,
            ..m
        };
        let bounds = bounds_on(m, outline.bounds);
        let area = match is_small(bounds) {
            true => Some(outline.area(budget)? * (m.a * m.d - m.b * m.c).abs()),
            false => None,
        };
        Ok(Self {
            outline: Arc::clone(outline),
            bounds,
            area,
            stamp: Stamp::new(outline, m, bounds).map(Arc::new),
        })
    }
}

/// Where the glyphs of a line come from.
pub(crate) trait GlyphSource {
    /// `None` if there is nothing to paint.
    fn place(&mut self, glyph: Glyph) -> NovaResult<Option<&Placed>>;
}

/// Parameters of the text state that change where glyphs are.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Spacing {
    pub(crate) char_space: f64,
    pub(crate) word_space: f64,
    /// Horizontal scaling as a factor.
    pub(crate) h_scale: f64,
    pub(crate) rise: f64,
}

/// Where a string is shown.
pub(crate) struct Line {
    /// Text space to device space.
    text: Matrix,
    /// Glyph space to device space at the start of the string.
    pub(crate) glyph: Matrix,
    size: f64,
    spacing: Spacing,
}

impl Line {
    pub(crate) fn new(text: Matrix, size: f64, spacing: Spacing) -> Self {
        let scale = Matrix::new(size * spacing.h_scale, 0.0, 0.0, size, 0.0, spacing.rise);
        Self {
            text,
            glyph: scale.concat(text),
            size,
            spacing,
        }
    }

    /// Paints glyphs with an opaque colour, and returns how far they reach in text space. Its work
    /// is added to `work`.
    ///
    /// The result is the same as painting them one by one: how several layers of an opaque colour
    /// cover a pixel does not depend on their order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paint(
        &self,
        glyphs: impl Iterator<Item = Glyph>,
        source: &mut impl GlyphSource,
        vertical: bool,
        clip: &Clip,
        surface: IRect,
        paint: Paint,
        batch: &mut Batch,
        work: &mut u64,
    ) -> NovaResult<(f64, f64)> {
        let (m, line, spacing) = (self.glyph, self.text, self.spacing);
        let window = clip.bounds.intersect(surface);
        let seen = window.to_rect();
        let (mut x, mut y) = (0.0, 0.0);
        let mut dots = Dots::default();
        for glyph in glyphs {
            if let Some(placed) = source.place(glyph)? {
                let at = Point::new(
                    m.e + x * line.a + y * line.c - glyph.origin.x * m.a - glyph.origin.y * m.c,
                    m.f + x * line.b + y * line.d - glyph.origin.x * m.b - glyph.origin.y * m.d,
                );
                let b = Rect {
                    x0: at.x + placed.bounds.x0,
                    y0: at.y + placed.bounds.y0,
                    x1: at.x + placed.bounds.x1,
                    y1: at.y + placed.bounds.y1,
                };
                let outside =
                    b.x1 <= seen.x0 || b.x0 >= seen.x1 || b.y1 <= seen.y0 || b.y0 >= seen.y1;
                if !outside && !placed.area.is_some_and(|area| dots.add_one(b, area)) {
                    let dot = placed.area.and_then(|a| Some((a, dot_rect(b, a, window)?)));
                    if let Some((area, rect)) = dot {
                        if !dots.add(rect, b, area) {
                            dots.paint(batch, clip, paint);
                            dots.add(rect, b, area);
                        }
                    } else {
                        *work += placed.outline.path.verbs.len() as u64 * 16;
                        batch.glyph(placed, m, at, clip, window, paint);
                    }
                }
            }
            let space = if glyph.is_space {
                spacing.word_space
            } else {
                0.0
            };
            let distance = glyph.advance * self.size + spacing.char_space + space;
            if vertical {
                y += distance;
            } else {
                x += distance * spacing.h_scale;
            }
        }
        dots.paint(batch, clip, paint);
        Ok((x, y))
    }
}

/// The last glyphs of a font that were shown with the same size and orientation.
#[derive(Default)]
pub(crate) struct PlacedGlyphs {
    matrix: [f64; 4],
    /// Changes with the matrix.
    generation: u32,
    /// Each glyph has one place, by the end of its number. The one that was there is forgotten.
    glyphs: Vec<Place>,
}

#[derive(Clone, Default)]
struct Place {
    generation: u32,
    id: u32,
    glyph: Option<Placed>,
}

impl PlacedGlyphs {
    const COUNT: usize = 512;

    /// Whether it has the glyphs shown with a matrix, whatever their position.
    pub(crate) fn is_for(&self, m: Matrix) -> bool {
        self.generation > 0 && self.matrix == [m.a, m.b, m.c, m.d]
    }

    /// Forgets everything unless the last matrix was the same, except for the position.
    pub(crate) fn start(&mut self, m: Matrix) {
        if self.is_for(m) {
            return;
        }
        self.matrix = [m.a, m.b, m.c, m.d];
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 || self.glyphs.is_empty() {
            self.generation = 1;
            self.glyphs.clear();
            self.glyphs.resize(Self::COUNT, Place::default());
        }
    }

    /// `Some(None)` is a glyph without area.
    #[inline]
    pub(crate) fn get(&self, id: u32) -> Option<Option<&Placed>> {
        self.find(id).map(|at| self.at(at))
    }

    /// Position of a glyph for [`PlacedGlyphs::at`], if it is there.
    #[inline]
    pub(crate) fn find(&self, id: u32) -> Option<usize> {
        let at = id as usize % Self::COUNT;
        let place = self.glyphs.get(at)?;
        (place.generation == self.generation && place.id == id).then_some(at)
    }

    /// `None` is a glyph without area.
    #[inline]
    pub(crate) fn at(&self, at: usize) -> Option<&Placed> {
        self.glyphs.get(at)?.glyph.as_ref()
    }

    pub(crate) fn insert(&mut self, id: u32, glyph: Option<Placed>) {
        if let Some(place) = self.glyphs.get_mut(id as usize % Self::COUNT) {
            *place = Place {
                generation: self.generation,
                id,
                glyph,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::path::Path;

    #[test]
    fn dots_are_shared_out_among_pixels() {
        let b = Rect::new(3.98, 6.95, 4.02, 7.0);
        let clip = IRect::new(0, 0, 10, 10);
        let rect = dot_rect(b, 0.002, clip).unwrap();
        assert_eq!(rect, IRect::new(3, 6, 5, 7));
        let mut shares = Vec::new();
        share_dot(rect, b, 0.002, |x, y, a| shares.push((x, y, a)));
        assert_eq!((shares[0].0, shares[1].0), (3, 4));
        assert!(shares.iter().all(|s| (s.2 - 0.001).abs() < 1e-6));
        // Too much area to share it out without looking at the shape, unless it is a single pixel.
        assert_eq!(dot_rect(b, 0.1, clip), None);
        assert!(dot_rect(Rect::new(3.1, 6.1, 3.9, 6.9), 0.4, clip).is_some());
        assert_eq!(dot_rect(b, 0.002, IRect::new(4, 0, 10, 10)), None);
    }

    #[test]
    fn placed_glyphs_go_by_their_matrix() {
        let mut path = Path::new();
        path.push_rect(0.0, 0.0, 1.0, 1.0);
        let glyph = Some(Placed {
            outline: Arc::new(Outline::new(path).unwrap()),
            bounds: Rect::new(0.0, 0.0, 0.5, 0.5),
            area: Some(0.1),
            stamp: None,
        });
        let mut glyphs = PlacedGlyphs::default();
        assert!(glyphs.get(7).is_none());
        glyphs.start(Matrix::new(0.0, 0.0, 0.0, 0.0, 1.0, 1.0));
        assert!(glyphs.get(7).is_none());
        glyphs.insert(7, glyph);
        glyphs.insert(8, None);
        assert!(glyphs.get(8 + PlacedGlyphs::COUNT as u32).is_none());
        glyphs.start(Matrix::new(0.0, 0.0, 0.0, 0.0, 2.0, 5.0));
        assert!(matches!(glyphs.get(7), Some(Some(_))));
        assert!(matches!(glyphs.get(8), Some(None)));
        glyphs.start(Matrix::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0));
        assert!(glyphs.get(7).is_none() && glyphs.get(8).is_none());
    }
}
