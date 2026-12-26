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

/// Closed subpath that goes once around a rectangle with its sides along the axes.
///
/// Besides its corners it may have vertices in the middle of its sides, which only matter to know
/// what the segments were. There may be another abscissa and another ordinate because of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Frame {
    /// Smallest and largest abscissas, and the one in between.
    x: [f64; 3],
    y: [f64; 3],
    /// Four bits for each vertex, from the lowest ones: positions of its coordinates in `x` and `y`.
    /// They are followed by the number of vertices.
    code: u64,
}

impl Frame {
    /// Most vertices that it may have.
    const MAX: usize = 8;
    const COUNT: u32 = 4 * Self::MAX as u32;

    /// The subpath that `verbs` are, if it is one of these. `known` is the code of another one,
    /// which is likely to be the same.
    #[inline]
    pub(crate) fn new(verbs: &[PathVerb], known: u64) -> Option<Self> {
        let (&PathVerb::MoveTo(first), [lines @ .., PathVerb::Close]) = verbs.split_first()? else {
            return None;
        };
        if !(3..Self::MAX).contains(&lines.len()) {
            return None;
        }
        let mut points = [first; Self::MAX];
        let (mut x, mut y) = ([first.x; 3], [first.y; 3]);
        for (point, line) in points[1..].iter_mut().zip(lines) {
            let &PathVerb::LineTo(p) = line else {
                return None;
            };
            *point = p;
            x = [x[0].min(p.x), x[1].max(p.x), p.x];
            y = [y[0].min(p.y), y[1].max(p.y), p.y];
        }
        /// Position of a coordinate, and whether it is one of the sides.
        #[inline(always)]
        fn place(v: f64, all: &mut [f64; 3]) -> u64 {
            let side = u64::from(v == all[1]);
            if v != all[0] && v != all[1] {
                all[2] = v;
                return 2;
            }
            side
        }
        let mut code = 0;
        for p in points[..=lines.len()].iter().rev() {
            code = code << 4 | place(p.y, &mut y) << 2 | place(p.x, &mut x);
        }
        code |= (lines.len() as u64 + 1) << Self::COUNT;
        let frame = Self { x, y, code };
        // There may be more than one coordinate in between.
        let is_exact = (0..)
            .zip(&points[..=lines.len()])
            .all(|(i, p)| frame.vertex(i) == *p);
        (is_exact && (code == known || goes_around(code))).then_some(frame)
    }

    pub(crate) fn code(&self) -> u64 {
        self.code
    }

    /// Number of segments.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        (self.code >> Self::COUNT) as usize + 1
    }

    #[inline(always)]
    fn vertex(&self, i: u32) -> Point {
        let place = self.code >> (4 * i);
        let at = |v: &[f64; 3], place: u64| v[(place & 3).min(2) as usize];
        Point::new(at(&self.x, place), at(&self.y, place >> 2))
    }

    /// Two opposite corners.
    #[inline]
    pub(crate) fn corners(&self) -> [Point; 2] {
        [0, 1].map(|i| Point::new(self.x[i], self.y[i]))
    }

    /// Adds its segments to `out`.
    pub(crate) fn unpack(&self, out: &mut Vec<PathVerb>) {
        out.push(PathVerb::MoveTo(self.vertex(0)));
        out.extend((1..self.len() as u32 - 1).map(|i| PathVerb::LineTo(self.vertex(i))));
        out.push(PathVerb::Close);
    }
}

/// Whether the vertices of the code of a [`Frame`] go once around a rectangle.
fn goes_around(code: u64) -> bool {
    // On a square of two units, whose middle is the coordinate in between.
    let place = |i: u32| {
        let place = |bits: u32| [0i32, 2, 1, 1][(code >> (4 * i + bits) & 3) as usize];
        (place(0), place(2))
    };
    let count = (code >> Frame::COUNT) as u32;
    let (mut length, mut area) = (0, 0);
    let mut a = place(count - 1);
    for i in 0..count {
        let b = place(i);
        if a.0 != b.0 && a.1 != b.1 {
            return false;
        }
        length += (a.0 - b.0).abs() + (a.1 - b.1).abs();
        area += a.0 * b.1 - b.0 * a.1;
        a = b;
    }
    // Nothing else with this area has such a short outline.
    area.abs() == 8 && length == 8
}

/// Consecutive segments of a path.
#[derive(Debug, PartialEq)]
pub(crate) enum Strand {
    Any {
        kinds: Vec<u8>,
        /// Those of each segment, one after another.
        points: Vec<Point>,
    },
    /// Whole subpaths, and how many segments they have.
    Frames(Vec<Frame>, usize),
}

impl Strand {
    pub(crate) fn frames(frames: Vec<Frame>) -> Self {
        let count = frames.iter().map(Frame::len).sum();
        Self::Frames(frames, count)
    }

    /// Number of segments.
    fn len(&self) -> usize {
        match self {
            Self::Any { kinds, .. } => kinds.len(),
            Self::Frames(_, count) => *count,
        }
    }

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
        Self::Any { kinds, points }
    }

    /// Adds to `out` the `count` segments from `at` on, or those that there are.
    fn unpack(&self, at: &mut Place, count: usize, out: &mut Vec<PathVerb>) {
        let (kinds, all) = match self {
            Self::Any { kinds, points } => (kinds, points),
            Self::Frames(..) => {
                self.take_frames(at, count)
                    .iter()
                    .for_each(|f| f.unpack(out));
                return;
            }
        };
        let end = kinds.len().min(at.segment.saturating_add(count));
        let mut points = all[at.point..].iter();
        let mut next = || points.next().copied().unwrap_or(Point::new(0.0, 0.0));
        out.extend(kinds[at.segment..end].iter().map(|kind| match *kind {
            MOVE => PathVerb::MoveTo(next()),
            LINE => PathVerb::LineTo(next()),
            CURVE => PathVerb::CubicTo(next(), next(), next()),
            _ => PathVerb::Close,
        }));
        at.point = all.len() - points.len();
        at.segment = end;
    }

    /// The rectangles from `at` on with `count` segments, or those that there are.
    fn take_frames(&self, at: &mut Place, count: usize) -> &[Frame] {
        let Self::Frames(frames, _) = self else {
            return &[];
        };
        let from = at.segment;
        let mut left = count;
        while let Some(frame) = frames.get(at.segment)
            && left > 0
        {
            left = left.saturating_sub(frame.len());
            at.segment += 1;
        }
        &frames[from..at.segment]
    }
}

/// Position in a strand.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Place {
    /// Of the subpath if they are rectangles.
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
        self.length += strand.len();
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
        let size = |s: &Arc<Strand>| match &**s {
            Strand::Any { kinds, points } => kinds.len() + points.len() * size_of::<Point>(),
            Strand::Frames(frames, _) => frames.len() * size_of::<Frame>(),
        };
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
            let mut start = |at: Place, cut: &mut Cut| {
                if cut.count >= size {
                    let next = Cut {
                        strand: i,
                        from: at,
                        count: 0,
                    };
                    cuts.push(std::mem::replace(cut, next));
                }
            };
            let kinds = match &**strand {
                Strand::Any { kinds, .. } => kinds,
                Strand::Frames(frames, _) => {
                    for frame in frames {
                        start(at, &mut cut);
                        cut.count += frame.len();
                        at.segment += 1;
                    }
                    continue;
                }
            };
            for kind in kinds {
                if *kind == MOVE {
                    start(at, &mut cut);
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

    /// Calls `f` with the segments of one of its parts, in pieces with whole subpaths, until it
    /// fails. `room` is memory to put them in.
    pub(crate) fn part<E>(
        self,
        cut: &Cut,
        room: &mut Vec<PathVerb>,
        mut f: impl FnMut(Piece<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        let rope = match self {
            Self::Verbs(verbs) => {
                return f(Piece::Any(&verbs[cut.from.segment..][..cut.count]));
            }
            Self::Rope(rope) => rope,
        };
        room.clear();
        let mut at = cut.from;
        let mut left = cut.count;
        for strand in &rope.strands[cut.strand..] {
            if let Strand::Frames(..) = **strand {
                if !room.is_empty() {
                    f(Piece::Any(room))?;
                    room.clear();
                }
                let frames = strand.take_frames(&mut at, left);
                left = left.saturating_sub(frames.iter().map(Frame::len).sum());
                if !frames.is_empty() {
                    f(Piece::Frames(frames))?;
                }
            } else {
                let before = room.len();
                strand.unpack(&mut at, left, room);
                left -= room.len() - before;
            }
            if left == 0 {
                break;
            }
            at = Place::default();
        }
        match room.is_empty() {
            true => Ok(()),
            false => f(Piece::Any(room)),
        }
    }
}

/// Whole subpaths of a path.
#[derive(Clone, Copy)]
pub(crate) enum Piece<'a> {
    Any(&'a [PathVerb]),
    Frames(&'a [Frame]),
}

impl Piece<'_> {
    /// The same segments, in `room` if they are not there.
    pub(crate) fn verbs<'r>(&'r self, room: &'r mut Vec<PathVerb>) -> &'r [PathVerb] {
        match self {
            Self::Any(verbs) => verbs,
            Self::Frames(frames) => {
                room.clear();
                frames.iter().for_each(|frame| frame.unpack(room));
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
                    let part = |c| {
                        let mut all = Vec::new();
                        let add = |piece: Piece<'_>| {
                            all.extend_from_slice(piece.verbs(&mut Vec::new()));
                            Ok::<(), ()>(())
                        };
                        segments.part(c, &mut Vec::new(), add).unwrap();
                        all
                    };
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

    /// The segments of a line that goes through some points and is closed.
    fn closed(points: &[(f64, f64)]) -> Vec<PathVerb> {
        let mut verbs = vec![PathVerb::Close; points.len() + 1];
        for (i, (verb, (x, y))) in verbs.iter_mut().zip(points).enumerate() {
            let p = Point::new(*x, *y);
            *verb = match i {
                0 => PathVerb::MoveTo(p),
                _ => PathVerb::LineTo(p),
            };
        }
        verbs
    }

    #[test]
    fn only_rectangles_are_frames() {
        let (a, b, c, d) = ((1.0, 2.0), (4.0, 2.0), (4.0, 7.0), (1.0, 7.0));
        let frames: [&[(f64, f64)]; 11] = [
            &[a, b, c, d],
            &[c, b, a, d],
            &[b, c, d, a, b],
            &[(2.0, 2.0), b, c, d, a],
            &[d, a, (3.0, 2.0), b, c],
            &[a, b, (4.0, 3.0), c, d],
            &[a, (2.5, 2.0), b, c, (2.5, 7.0), d],
            &[a, (1.0, 5.0), d, c, b, a],
            &[(3.0, 2.0), b, (4.0, 3.0), c, d, a],
            &[(2.0, 2.0), b, (4.0, 5.0), c, d, a],
            &[a, (2.0, 2.0), b, (4.0, 3.0), c, (2.0, 7.0), d, (1.0, 3.0)],
        ];
        for points in frames {
            let verbs = closed(points);
            let frame = Frame::new(&verbs, 0).expect("it is a rectangle");
            assert_eq!(Frame::new(&verbs, frame.code()), Some(frame));
            let [p, q] = frame.corners();
            assert_eq!((p.x, p.y, q.x, q.y), (1.0, 2.0, 4.0, 7.0));
            let mut same = Vec::new();
            frame.unpack(&mut same);
            assert_eq!(same, verbs);
            assert_eq!(frame.len(), verbs.len());
        }
        let others: [&[(f64, f64)]; 12] = [
            &[a, b, c],
            &[a, b, c, (1.0, 6.0)],
            &[a, c, b, d],
            &[a, b, a, b],
            &[a, b, c, d, a, b, c],
            &[a, b, c, d, a, b, c, d],
            &[a, b, (4.0, 5.0), c, d, a, a, a, a],
            &[a, a, a, a],
            &[a, b, b, a],
            &[(2.0, 2.0), b, c, (3.0, 7.0), d, a],
            &[(2.5, 2.5), b, c, d, a],
            &[a, b, c, (2.5, 7.0), (2.5, 5.0), d],
        ];
        for points in others {
            assert_eq!(Frame::new(&closed(points), 0), None, "{points:?}");
        }
        let mut open = closed(&[a, b, c, d]);
        open.pop();
        assert_eq!(Frame::new(&open, 0), None);
        let p = Point::new(1.0, 7.0);
        let mut curved = closed(&[a, b, c, d]);
        curved[3] = PathVerb::CubicTo(p, p, p);
        assert_eq!(Frame::new(&curved, 0), None);
    }

    #[test]
    fn ropes_with_frames_are_the_same_path() {
        let mut rope = Rope::default();
        let mut verbs = Vec::new();
        for part in 0..6 {
            let mut frames = Vec::new();
            for i in 0..part * 9 {
                let (x, y) = (f64::from(i), f64::from(part));
                let mut points = vec![(x, y), (x + 0.5, y), (x + 0.5, y + 2.0), (x, y + 2.0)];
                if i % 2 == 0 {
                    points.push((x, y + 1.0));
                }
                let frame = closed(&points);
                frames.push(Frame::new(&frame, 0).unwrap());
                verbs.extend(frame);
            }
            rope.push(Arc::new(Strand::frames(frames)));
            // A subpath cut in two.
            let shape = &shapes(4)[..];
            for cut in [&shape[..5], &shape[5..]] {
                rope.push(Arc::new(Strand::new(cut)));
                verbs.extend_from_slice(cut);
            }
        }
        assert_eq!(rope.len(), verbs.len());
        let mut all = Vec::new();
        rope.unpack(&mut all);
        assert_eq!(all, verbs);
        for size in [1, 6, 40, 200, 10_000] {
            let of = |segments: Segments<'_>| {
                let mut parts = Vec::new();
                for cut in segments.cut(size) {
                    let mut part = Vec::new();
                    let add = |piece: Piece<'_>| {
                        let mut room = Vec::new();
                        let verbs = piece.verbs(&mut room);
                        assert!(matches!(verbs[0], PathVerb::MoveTo(_)));
                        part.extend_from_slice(verbs);
                        Ok::<(), ()>(())
                    };
                    segments.part(&cut, &mut Vec::new(), add).unwrap();
                    parts.push(part);
                }
                parts
            };
            let parts = of(Segments::Rope(&rope));
            assert_eq!(parts, of(Segments::Verbs(&verbs)));
            assert_eq!(parts.concat(), verbs);
        }
    }
}
