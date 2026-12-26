//! Paths of hundreds of thousands of segments, which take less memory here than as a [`Path`].
//!
//! Large drawings are often a few paths with millions of small shapes, each one read from many
//! pieces of content. A [`Rope`] puts together what each piece adds without moving it.
//!
//! [`Path`]: nova_core::path::Path

use nova_core::Point;
use nova_core::path::PathVerb;
use std::sync::Arc;

/// Kinds of segments.
const MOVE: u8 = 0;
const LINE: u8 = 1;
const CURVE: u8 = 2;
const CLOSE: u8 = 3;

/// Consecutive segments of a path.
#[derive(Debug, PartialEq)]
pub(crate) struct Strand {
    kinds: Vec<u8>,
    /// Those of each segment, one after another.
    points: Vec<Point>,
}

impl Strand {
    pub(crate) fn new(verbs: &[PathVerb]) -> Self {
        let mut kinds = Vec::with_capacity(verbs.len());
        let curves = verbs.iter().filter(|v| matches!(v, PathVerb::CubicTo(..)));
        let mut points = Vec::with_capacity(verbs.len() + curves.count() * 2);
        for verb in verbs {
            kinds.push(match *verb {
                PathVerb::MoveTo(p) => {
                    points.push(p);
                    MOVE
                }
                PathVerb::LineTo(p) => {
                    points.push(p);
                    LINE
                }
                PathVerb::CubicTo(a, b, c) => {
                    points.extend([a, b, c]);
                    CURVE
                }
                PathVerb::Close => CLOSE,
            });
        }
        Self { kinds, points }
    }

    /// Adds to `out` the `count` segments from `at` on, or those that there are.
    fn unpack(&self, at: &mut Place, count: usize, out: &mut Vec<PathVerb>) {
        let end = self.kinds.len().min(at.segment + count);
        let mut points = self.points[at.point..].iter();
        let mut next = || points.next().copied().unwrap_or(Point::new(0.0, 0.0));
        out.extend(self.kinds[at.segment..end].iter().map(|kind| match *kind {
            MOVE => PathVerb::MoveTo(next()),
            LINE => PathVerb::LineTo(next()),
            CURVE => PathVerb::CubicTo(next(), next(), next()),
            _ => PathVerb::Close,
        }));
        at.point = self.points.len() - points.len();
        at.segment = end;
    }
}

/// Position in a strand.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Place {
    segment: usize,
    point: usize,
}

/// Several strands, one after another.
#[derive(Debug, Default)]
pub(crate) struct Rope {
    strands: Vec<Arc<Strand>>,
    length: usize,
}

impl Rope {
    pub(crate) fn push(&mut self, strand: Arc<Strand>) {
        self.length += strand.kinds.len();
        self.strands.push(strand);
    }

    /// Number of segments.
    pub(crate) fn len(&self) -> usize {
        self.length
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.length == 0
    }

    pub(crate) fn byte_size(&self) -> usize {
        let size = |s: &Arc<Strand>| s.kinds.len() + s.points.len() * size_of::<Point>();
        self.strands.iter().map(size).sum()
    }

    /// Adds all its segments to `out`.
    pub(crate) fn unpack(&self, out: &mut Vec<PathVerb>) {
        out.reserve_exact(self.length);
        for strand in &self.strands {
            strand.unpack(&mut Place::default(), usize::MAX, out);
        }
    }

    fn cut(&self, size: usize) -> Vec<Cut> {
        let mut cuts = Vec::with_capacity(self.length / size.max(1) + 1);
        let mut cut = Cut::default();
        for (i, strand) in self.strands.iter().enumerate() {
            let mut at = Place::default();
            for kind in &strand.kinds {
                if *kind == MOVE && cut.count >= size {
                    cuts.push(cut);
                    cut = Cut {
                        strand: i,
                        from: at,
                        count: 0,
                    };
                }
                cut.count += 1;
                at.segment += 1;
                at.point += match *kind {
                    MOVE | LINE => 1,
                    CURVE => 3,
                    _ => 0,
                };
            }
        }
        if cut.count > 0 {
            cuts.push(cut);
        }
        cuts
    }
}

/// Some subpaths of a path.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Cut {
    strand: usize,
    from: Place,
    count: usize,
}

/// Segments of a path, wherever they are.
#[derive(Clone, Copy)]
pub(crate) enum Segments<'a> {
    Verbs(&'a [PathVerb]),
    Rope(&'a Rope),
}

impl<'a> Segments<'a> {
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Verbs(verbs) => verbs.len(),
            Self::Rope(rope) => rope.len(),
        }
    }

    /// Cuts the path before some of its subpaths, in parts of `size` segments or a few more.
    pub(crate) fn cut(self, size: usize) -> Vec<Cut> {
        let verbs = match self {
            Self::Verbs(verbs) => verbs,
            Self::Rope(rope) => return rope.cut(size),
        };
        let mut cuts = Vec::with_capacity(verbs.len() / size.max(1) + 1);
        let mut from = 0;
        while from < verbs.len() {
            let rest = verbs.get(from + size.max(1)..).unwrap_or_default();
            let next = rest.iter().position(|v| matches!(v, PathVerb::MoveTo(_)));
            let count = next.map_or(verbs.len() - from, |n| size.max(1) + n);
            cuts.push(Cut {
                from: Place {
                    segment: from,
                    point: 0,
                },
                count,
                ..Cut::default()
            });
            from += count;
        }
        cuts
    }

    /// The segments of one of its parts. `room` is memory to put them in.
    pub(crate) fn part<'r>(self, cut: &Cut, room: &'r mut Vec<PathVerb>) -> &'r [PathVerb]
    where
        'a: 'r,
    {
        match self {
            Self::Verbs(verbs) => &verbs[cut.from.segment..][..cut.count],
            Self::Rope(rope) => {
                room.clear();
                let mut at = cut.from;
                for strand in &rope.strands[cut.strand..] {
                    strand.unpack(&mut at, cut.count - room.len(), room);
                    if room.len() == cut.count {
                        break;
                    }
                    at = Place::default();
                }
                room
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shapes(count: usize) -> Vec<PathVerb> {
        let mut verbs = Vec::new();
        for i in 0..count {
            let p = |k: usize| Point::new((i * 10 + k) as f64, k as f64);
            verbs.extend([PathVerb::MoveTo(p(0)), PathVerb::LineTo(p(1))]);
            verbs.extend((0..i % 4).map(|k| PathVerb::CubicTo(p(k), p(k + 1), p(k + 2))));
            if i % 3 > 0 {
                verbs.push(PathVerb::Close);
            }
        }
        verbs
    }

    #[test]
    fn a_rope_is_the_same_path() {
        let verbs = shapes(40);
        for size in [1, 7, 50, 1000] {
            let mut rope = Rope::default();
            // The strands are cut anywhere.
            for part in verbs.chunks(size) {
                rope.push(Arc::new(Strand::new(part)));
            }
            assert_eq!(rope.len(), verbs.len());
            let mut all = Vec::new();
            rope.unpack(&mut all);
            assert_eq!(all, verbs);
        }
    }

    #[test]
    fn parts_start_with_a_subpath_and_add_up_to_the_path() {
        let verbs = shapes(60);
        for strand in [3, 64, 1000] {
            let mut rope = Rope::default();
            for part in verbs.chunks(strand) {
                rope.push(Arc::new(Strand::new(part)));
            }
            for size in [1, 10, 100, 1000] {
                let of = |segments: Segments<'_>| -> Vec<Vec<PathVerb>> {
                    let cuts = segments.cut(size);
                    let part = |c| segments.part(c, &mut Vec::new()).to_vec();
                    cuts.iter().map(part).collect()
                };
                let parts = of(Segments::Rope(&rope));
                assert_eq!(parts, of(Segments::Verbs(&verbs)));
                assert_eq!(parts.concat(), verbs);
                let starts = |p: &Vec<PathVerb>| matches!(p[0], PathVerb::MoveTo(_));
                assert!(parts.iter().all(starts));
                let last = parts.len() - 1;
                assert!(parts[..last].iter().all(|p| p.len() >= size));
            }
        }
        assert!(Segments::Rope(&Rope::default()).cut(5).is_empty());
    }
}
