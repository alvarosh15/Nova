//! Long content read by several threads before it runs.
//!
//! Splitting content into tokens takes longer than running most of its operators. [`read_tapes`]
//! cuts it in pieces that other threads turn into [`Tape`]s: operators with their operands already
//! decoded, and runs of path segments that only have to be appended to the current path.
//!
//! Each piece is read as if a token started at its first byte, which only whoever runs the previous
//! one can tell. If it is not so, or there is something out of the ordinary, the text of the piece
//! is still there to be run as usual, and the result is always the same.

use crate::content::{Operand, Scanned, scan};
use nova_core::path::PathVerb;
use nova_core::{Budget, Point};
use nova_parse::lexer::{is_regular, is_whitespace};
use nova_parse::{Lexer, PdfObj, RefMode, Token, parse_object_from};
use std::io::{self, Read};
use std::ops::Range;
use std::sync::mpsc::{Receiver, Sender, channel, sync_channel};
use std::sync::{Mutex, PoisonError};
use std::thread::Scope;

/// How far back a good place to cut the content is looked for, at most.
const MAX_CUT: usize = 1 << 12;

/// Part of what a piece of content does.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Step {
    /// Operators that append segments, the first of which starts a subpath.
    Path {
        verbs: Range<u32>,
        /// Start of the last subpath and current point at the end.
        start: Point,
        current: Point,
        operators: u32,
    },
    /// Any other one: position of its name, and operands.
    Operator {
        at: u32,
        length: u8,
        operands: Range<u32>,
    },
}

/// Operand that refers to the text and to the objects of its tape.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Stored {
    Number(f64),
    Name(u32, u32),
    String(u32, u32),
    Object(u32),
}

/// A piece of content and what it does.
#[derive(Debug, Default)]
pub(crate) struct Tape {
    pub(crate) text: Vec<u8>,
    pub(crate) steps: Vec<Step>,
    operands: Vec<Stored>,
    objects: Vec<PdfObj>,
    pub(crate) verbs: Vec<PathVerb>,
    /// Operands after the last operator.
    pub(crate) left: Range<u32>,
    /// Position from which the text has to be run as such. All of it is in the steps if this is its
    /// length.
    pub(crate) end: usize,
}

/// The path that the last operators append segments to. It does the same as [`Path`], so that the
/// result is the same as running them one by one.
///
/// [`Path`]: nova_core::path::Path
#[derive(Default)]
struct Run {
    /// Start of the last subpath and current point. `None` if they are not known.
    points: Option<(Point, Point)>,
    /// First of its segments.
    from: usize,
    operators: u32,
}

impl Run {
    /// Appends the segments of a path construction operator. Returns false, without changes, if
    /// they depend on something that is not known here, or if they are an error.
    #[inline]
    fn add(&mut self, operator: &[u8], operands: &[Stored], verbs: &mut Vec<PathVerb>) -> bool {
        #[inline]
        fn last<const N: usize>(operands: &[Stored]) -> Option<[f64; N]> {
            let first = operands.len().checked_sub(N)?;
            let mut out = [0.0; N];
            for (o, v) in out.iter_mut().zip(&operands[first..]) {
                let Stored::Number(v) = v else {
                    return None;
                };
                *o = *v;
            }
            Some(out)
        }
        let from = verbs.len();
        let points = match operator {
            b"m" => last(operands).map(|[x, y]| {
                let p = Point::new(x, y);
                verbs.push(PathVerb::MoveTo(p));
                (p, p)
            }),
            b"re" => last(operands).map(|[x, y, w, h]| {
                let p = Point::new(x, y);
                verbs.extend([
                    PathVerb::MoveTo(p),
                    PathVerb::LineTo(Point::new(x + w, y)),
                    PathVerb::LineTo(Point::new(x + w, y + h)),
                    PathVerb::LineTo(Point::new(x, y + h)),
                    PathVerb::Close,
                ]);
                (p, p)
            }),
            _ => self.points.and_then(|(start, current)| {
                let segment = match operator {
                    b"l" => {
                        let [x, y] = last(operands)?;
                        PathVerb::LineTo(Point::new(x, y))
                    }
                    b"c" => {
                        let [x1, y1, x2, y2, x3, y3] = last(operands)?;
                        let (a, b) = (Point::new(x1, y1), Point::new(x2, y2));
                        PathVerb::CubicTo(a, b, Point::new(x3, y3))
                    }
                    b"v" => {
                        let [x2, y2, x3, y3] = last(operands)?;
                        PathVerb::CubicTo(current, Point::new(x2, y2), Point::new(x3, y3))
                    }
                    b"y" => {
                        let [x1, y1, x3, y3] = last(operands)?;
                        let end = Point::new(x3, y3);
                        PathVerb::CubicTo(Point::new(x1, y1), end, end)
                    }
                    b"h" => {
                        verbs.push(PathVerb::Close);
                        return Some((start, start));
                    }
                    _ => return None,
                };
                // A segment after a closed subpath starts another one in the same place.
                if let Some(PathVerb::Close) = verbs.last() {
                    verbs.push(PathVerb::MoveTo(current));
                }
                verbs.push(segment);
                match segment {
                    PathVerb::LineTo(p) | PathVerb::CubicTo(_, _, p) => Some((start, p)),
                    _ => None,
                }
            }),
        };
        if points.is_none() {
            return false;
        }
        self.points = points;
        if self.operators == 0 {
            self.from = from;
        }
        self.operators += 1;
        true
    }

    /// Finishes the run, since the path may change in other ways from here on.
    fn finish(&mut self, verbs: &[PathVerb], steps: &mut Vec<Step>) {
        if let (Some((start, current)), 1..) = (self.points, self.operators) {
            steps.push(Step::Path {
                verbs: self.from as u32..verbs.len() as u32,
                start,
                current,
                operators: self.operators,
            });
        }
        *self = Self::default();
    }
}

impl Tape {
    /// Reads `self.text`, whose length fits in 32 bits.
    fn read(&mut self, budget: &Budget) {
        let Self {
            text,
            steps,
            operands,
            objects,
            verbs,
            ..
        } = self;
        steps.clear();
        operands.clear();
        objects.clear();
        verbs.clear();
        let text = &text[..];
        let mut run = Run::default();
        // Operands of the next operator.
        let mut from = 0;
        let mut add = |operator: &[u8], at: usize, operands: &[Stored], from: &mut usize| {
            // The operands of the first one may be in the previous piece.
            let is_first = steps.is_empty() && run.operators == 0;
            if is_first || !run.add(operator, &operands[*from..], verbs) {
                run.finish(verbs, steps);
                steps.push(Step::Operator {
                    at: at as u32,
                    length: operator.len() as u8,
                    operands: *from as u32..operands.len() as u32,
                });
            }
            *from = operands.len();
        };

        let mut lexer = Lexer::new(text);
        self.end = 'read: loop {
            let mut at = lexer.pos();
            while let Some((scanned, next)) = scan(text, at) {
                match scanned {
                    Scanned::Operand(Operand::Number(v)) => operands.push(Stored::Number(v)),
                    // They end at `next`, a string with its parenthesis.
                    Scanned::Operand(Operand::Name(n)) => {
                        operands.push(Stored::Name((next - n.len()) as u32, next as u32));
                    }
                    Scanned::Operand(Operand::String(s)) => {
                        let end = next - 1;
                        operands.push(Stored::String((end - s.len()) as u32, end as u32));
                    }
                    Scanned::Operand(Operand::Object(_) | Operand::Shared(_))
                    | Scanned::Operator(b"BI") => {
                        break 'read at;
                    }
                    Scanned::Operator(operator) => {
                        add(operator, next - operator.len(), operands, &mut from);
                    }
                }
                at = next;
            }
            lexer.set_pos(at);

            let token = lexer.next_token();
            // The same rules as in the interpreter, which takes care of errors.
            if lexer.pos() >= text.len() {
                let blank = text[at..].iter().all(|b| is_whitespace(*b));
                break if blank { text.len() } else { at };
            }
            let object = match token {
                Err(_) | Ok(Token::Eof) => break at,
                Ok(Token::Keyword(b"true")) => PdfObj::Bool(true),
                Ok(Token::Keyword(b"false")) => PdfObj::Bool(false),
                Ok(Token::Keyword(b"null")) => PdfObj::Null,
                Ok(Token::Keyword(operator)) => {
                    let position = lexer.pos().wrapping_sub(operator.len());
                    let is_there = text.get(position..lexer.pos()) == Some(operator);
                    if operator == b"BI" || !is_there || operator.len() > usize::from(u8::MAX) {
                        break at;
                    }
                    add(operator, position, operands, &mut from);
                    continue;
                }
                Ok(Token::ArrayEnd | Token::DictEnd) => continue,
                Ok(first) => {
                    let object = parse_object_from(&mut lexer, first, budget, RefMode::Forbid);
                    match object {
                        Ok(object) if lexer.pos() < text.len() => object,
                        _ => break at,
                    }
                }
            };
            operands.push(Stored::Object(objects.len() as u32));
            objects.push(object);
        };
        run.finish(verbs, steps);
        self.left = from as u32..operands.len() as u32;
    }

    /// Operands in a range of the tape.
    pub(crate) fn operands(&self, range: &Range<u32>) -> impl Iterator<Item = Operand<'_>> {
        let stored = &self.operands[range.start as usize..range.end as usize];
        let slice = |from: u32, to: u32| &self.text[from as usize..to as usize];
        stored.iter().map(move |o| match *o {
            Stored::Number(v) => Operand::Number(v),
            Stored::Name(from, to) => Operand::Name(slice(from, to)),
            Stored::String(from, to) => Operand::String(slice(from, to)),
            Stored::Object(i) => Operand::Shared(&self.objects[i as usize]),
        })
    }
}

/// Tapes in the order of the content.
pub(crate) struct Tapes {
    ready: Receiver<io::Result<Receiver<Tape>>>,
    give_back: Sender<Tape>,
}

impl Tapes {
    /// The next one, or `None` at the end.
    pub(crate) fn next(&mut self) -> io::Result<Option<Tape>> {
        match self.ready.recv() {
            Err(_) => Ok(None),
            Ok(tape) => match tape?.recv() {
                Ok(tape) => Ok(Some(tape)),
                Err(_) => Err(io::Error::other("a thread that reads content failed")),
            },
        }
    }

    /// Lets the memory of a tape be used again.
    pub(crate) fn give_back(&self, tape: Tape) {
        let _ = self.give_back.send(tape);
    }
}

/// Starts to read `source` in threads of `scope`, which end when the result is dropped: one that
/// takes pieces of `size` bytes and `readers` that turn them into tapes. There are `ahead` pieces at
/// most waiting to run.
pub(crate) fn read_tapes<'s>(
    scope: &'s Scope<'s, '_>,
    mut source: impl Read + Send + 's,
    size: usize,
    ahead: usize,
    readers: usize,
    budget: Budget,
) -> Tapes {
    let size = size.clamp(1, u32::MAX as usize / 4);
    let max_cut = size.min(MAX_CUT);
    let (give_back, unused) = channel::<Tape>();
    for _ in 0..ahead.max(1) {
        let _ = give_back.send(Tape::default());
    }
    let (order, ready) = channel();
    let (jobs, queue) = sync_channel::<(Tape, Sender<Tape>)>(ahead.max(1));
    let queue = std::sync::Arc::new(Mutex::new(queue));
    for _ in 0..readers.max(1) {
        let queue = std::sync::Arc::clone(&queue);
        scope.spawn(move || {
            loop {
                let job = queue.lock().unwrap_or_else(PoisonError::into_inner).recv();
                let Ok((mut tape, done)) = job else {
                    return;
                };
                tape.read(&budget);
                // Nobody may be interested any more.
                let _ = done.send(tape);
            }
        });
    }
    scope.spawn(move || {
        // Start of the next piece, cut from the previous one.
        let mut rest: Vec<u8> = Vec::new();
        while let Ok(mut tape) = unused.recv() {
            let text = &mut tape.text;
            let mut filled = rest.len();
            text.resize(size + max_cut, 0);
            text[..filled].copy_from_slice(&rest);
            rest.clear();
            let result = loop {
                match source.read(&mut text[filled..]) {
                    Ok(0) => break Ok(()),
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => break Err(e),
                }
            };
            let is_last = filled < text.len() || result.is_err();
            text.truncate(filled);
            if !is_last {
                let cut = good_cut(text, max_cut);
                rest.extend_from_slice(&text[cut..]);
                text.truncate(cut);
            }
            if !text.is_empty() {
                let (done, tape_ready) = channel();
                if order.send(Ok(tape_ready)).is_err() || jobs.send((tape, done)).is_err() {
                    return;
                }
            }
            if let Err(e) = result {
                let _ = order.send(Err(e));
                return;
            }
            if is_last {
                return;
            }
        }
    });
    Tapes { ready, give_back }
}

/// Position in the last `max` bytes of `text` that is probably the start of an operand: after an operator and
/// white space, better if it is an end of line. Any position is right.
fn good_cut(text: &[u8], max: usize) -> usize {
    let from = text.len().saturating_sub(max).max(1);
    let after_operator = |at: usize| {
        let is_letter = |b: u8| b.is_ascii_alphabetic() || matches!(b, b'*' | b'\'' | b'"');
        let word = text[..at].iter().rev().take_while(|b| is_regular(**b));
        let word: Vec<u8> = word.take(4).copied().collect();
        (1..=3).contains(&word.len()) && word.iter().all(|b| is_letter(*b))
    };
    let find = |end: fn(&u8) -> bool| {
        let mut ends = (from..text.len()).rev().filter(|i| end(&text[*i]));
        ends.find(|i| after_operator(*i)).map(|i| i + 1)
    };
    let cut = find(|b| matches!(b, b'\n' | b'\r'));
    cut.or_else(|| find(|b| is_whitespace(*b)))
        .unwrap_or(text.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tape(text: &str) -> Tape {
        let mut tape = Tape {
            text: text.as_bytes().to_vec(),
            ..Tape::default()
        };
        tape.read(&Budget::default());
        tape
    }

    /// Names of the operators that are not part of a run of segments, and lengths of the runs.
    fn outline(tape: &Tape) -> Vec<String> {
        let step = |s: &Step| match s {
            Step::Path { operators, .. } => operators.to_string(),
            Step::Operator { at, length, .. } => {
                let name = &tape.text[*at as usize..][..usize::from(*length)];
                String::from_utf8_lossy(name).into_owned()
            }
        };
        tape.steps.iter().map(step).collect()
    }

    #[test]
    fn runs_of_segments_are_put_together() {
        let read = tape("q 1 2 m 3 4 l 5 6 7 8 v h 9 9 l 0 0 1 1 re f* 1 1 l 2 2 m 3 l 4 4 l S ");
        assert_eq!(outline(&read), ["q", "6", "f*", "l", "1", "l", "l", "S"]);
        assert_eq!(read.end, read.text.len());
        let Step::Path { start, current, .. } = &read.steps[1] else {
            panic!("a path was expected");
        };
        assert_eq!((start.x, current.x), (0.0, 0.0));
        let p = Point::new;
        assert_eq!(
            read.verbs[..6],
            [
                PathVerb::MoveTo(p(1.0, 2.0)),
                PathVerb::LineTo(p(3.0, 4.0)),
                PathVerb::CubicTo(p(3.0, 4.0), p(5.0, 6.0), p(7.0, 8.0)),
                PathVerb::Close,
                PathVerb::MoveTo(p(1.0, 2.0)),
                PathVerb::LineTo(p(9.0, 9.0)),
            ]
        );
    }

    #[test]
    fn the_first_operator_may_have_operands_elsewhere() {
        assert_eq!(outline(&tape("1 2 m 3 4 l ")), ["m", "l"]);
        assert_eq!(outline(&tape("0 0 m 1 2 m 3 4 l ")), ["m", "2"]);
    }

    #[test]
    fn operands_are_those_of_the_text() {
        let read = tape("/A#20b (x) [1 (y)] true -2.5 /C (z\\)) op 7 ");
        let Step::Operator { operands, .. } = &read.steps[0] else {
            panic!("an operator was expected");
        };
        let operands: Vec<_> = read.operands(operands).collect();
        assert_eq!(operands.len(), 7);
        assert_eq!(operands[0].name(), Some(&b"A b"[..]));
        assert_eq!(operands[1].string(), Some(&b"x"[..]));
        assert_eq!(operands[2].array().map(<[_]>::len), Some(2));
        assert_eq!(operands[4].number(), Some(-2.5));
        assert_eq!(operands[5].name(), Some(&b"C"[..]));
        assert_eq!(operands[6].string(), Some(&b"z)"[..]));
        let left: Vec<_> = read.operands(&read.left).collect();
        assert_eq!(left, [Operand::Number(7.0)]);
    }

    #[test]
    fn whatever_is_unusual_is_left_as_text() {
        for (text, end) in [
            ("q BI /W 1 ID x EI Q ", 1),
            ("q (open", 1),
            ("q Q", 1),
            ("q Q % comment", 3),
        ] {
            assert_eq!(tape(text).end, end, "{text}");
        }
    }

    #[test]
    fn content_is_cut_after_operators() {
        let text = b"1 2 m\n3 4 l 5 6 l\n7 8";
        assert_eq!(good_cut(text, 100), 18);
        assert_eq!(good_cut(b"1 2 m 3 4", 100), 6);
        assert_eq!(good_cut(b"1 2 m 3 4", 2), 9);
        assert_eq!(good_cut(b"12345678", 100), 8);
    }

    #[test]
    fn pieces_come_in_order_and_add_up_to_the_content() {
        let text: String = (0..500).map(|i| format!("{i} 0 m {i} 1 l\n")).collect();
        for (size, readers) in [(1, 1), (7, 3), (300, 2), (1 << 20, 4)] {
            std::thread::scope(|scope| {
                let source = text.as_bytes();
                let mut tapes = read_tapes(scope, source, size, 3, readers, Budget::default());
                let mut all = Vec::new();
                while let Some(tape) = tapes.next().unwrap() {
                    all.extend_from_slice(&tape.text);
                    tapes.give_back(tape);
                }
                assert!(all == text.as_bytes(), "pieces of {size} bytes");
            });
        }
        // Nobody waits for the rest.
        std::thread::scope(|scope| {
            let mut tapes = read_tapes(scope, text.as_bytes(), 10, 3, 2, Budget::default());
            assert!(tapes.next().unwrap().is_some());
        });
    }
}
