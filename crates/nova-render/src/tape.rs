//! Long content read by several threads before it runs.
//!
//! Splitting content into tokens takes longer than running most of its operators. [`read_tapes`]
//! cuts it in pieces that other threads turn into [`Tape`]s: operators with their operands already
//! decoded, and runs of path segments that only have to be appended to the current path.
//!
//! Each piece is read as if a token started at its first byte, which only whoever runs the previous
//! one can tell. If it is not so, or there is something out of the ordinary, the text of the piece
//! is still there to be run as usual, and the result is always the same.

use crate::ahead::{Runner, Scene, Segment, segments};
use crate::content::{
    Operand, SPACED, Scanned, Shown, parse_operand, scan, shown_array, skip_blank, spaced_number,
};
use crate::op::Op;
use crate::rope::{Frame, Strand};
use nova_core::path::PathVerb;
use nova_core::{Budget, Point};
use nova_parse::lexer::{is_regular, is_whitespace};
use nova_parse::{Lexer, PdfObj, Token};
use std::io::{self, Read};
use std::ops::Range;
use std::sync::mpsc::{Receiver, Sender, channel, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::Scope;

/// Segments of the shortest run that gets a strand.
const MIN_STRAND: usize = 1 << 13;
/// How far back a good place to cut the content is looked for, at most.
const MAX_CUT: usize = 1 << 12;

/// Part of what a piece of content does.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Step {
    /// Operators that append segments, the first of which starts a subpath: position among the
    /// paths.
    Path(u32),
    /// Any other one: position of its name, what it stands for, and operands.
    Operator {
        at: u32,
        length: u8,
        op: Op,
        operands: Range<u32>,
    },
}

/// Segments that some operators append to the current path.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Appended {
    /// If there are many, the first ones are here.
    strands: Range<u32>,
    /// At least one.
    verbs: Range<u32>,
    /// Start of the last subpath and current point at the end.
    pub(crate) start: Point,
    pub(crate) current: Point,
    pub(crate) operators: u32,
}

impl Appended {
    pub(crate) fn has_strands(&self) -> bool {
        !self.strands.is_empty()
    }
}

/// Operand that refers to the text and to the objects of its tape.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Stored {
    Number(f64),
    Name(u32, u32),
    String(u32, u32),
    Object(u32),
    /// Range of the elements shown.
    Shown(u32, u32),
}

/// A piece of content and what it does.
#[derive(Default)]
pub(crate) struct Tape {
    pub(crate) text: Vec<u8>,
    pub(crate) steps: Vec<Step>,
    paths: Vec<Appended>,
    operands: Vec<Stored>,
    objects: Vec<PdfObj>,
    shown: Vec<Shown>,
    verbs: Vec<PathVerb>,
    strands: Vec<Arc<Strand>>,
    /// Operands after the last operator.
    pub(crate) left: Range<u32>,
    /// Parts of the steps that may have run already.
    pub(crate) segments: Vec<Segment>,
    /// Fonts that would be needed to run more of them.
    pub(crate) wanted: Vec<Vec<u8>>,
    /// Frames of the longest strand of the last text read, since the next one may have as many.
    frames: usize,
    /// Position from which the text has to be run as such. All of it is in the steps if this is its
    /// length.
    pub(crate) end: usize,
}

/// Numbers read since the last operator, or since something that is not a number.
#[derive(Default)]
struct Numbers {
    values: [f64; 8],
    count: usize,
}

impl Numbers {
    #[inline(always)]
    fn last<const N: usize>(&self) -> Option<[f64; N]> {
        self.values[..self.count].last_chunk().copied()
    }

    /// Moves them to the operands.
    #[inline]
    fn flush(&mut self, operands: &mut Vec<Stored>) {
        operands.extend(self.values[..self.count].iter().map(|v| Stored::Number(*v)));
        self.count = 0;
    }

    #[inline(always)]
    fn push(&mut self, value: f64, operands: &mut Vec<Stored>) {
        if self.count == self.values.len() {
            self.flush(operands);
        }
        self.values[self.count] = value;
        self.count += 1;
    }
}

/// The path that the last operators append segments to. It does the same as [`Path`], so that the
/// result is the same as running them one by one.
///
/// Its segments are those in `strands`, those of `verbs` from `from` to `split`, `frames`, and the
/// rest of `verbs`.
///
/// [`Path`]: nova_core::path::Path
struct Run {
    /// Start of the last subpath and current point, unless there are no operators.
    start: Point,
    current: Point,
    /// First of its segments, and first of the last subpath.
    from: usize,
    subpath: usize,
    operators: u32,
    /// First of its strands.
    strands: usize,
    split: usize,
    frames: Vec<Frame>,
    /// Code of the last one, and how many segments they have.
    code: u64,
    framed: usize,
    /// Room to make for them at first, and the most that there have been.
    expected: usize,
    most: usize,
}

impl Run {
    fn new(expected: usize) -> Self {
        let origin = Point::new(0.0, 0.0);
        Self {
            start: origin,
            current: origin,
            from: 0,
            subpath: 0,
            operators: 0,
            strands: 0,
            split: 0,
            frames: Vec::new(),
            code: 0,
            framed: 0,
            expected,
            most: 0,
        }
    }

    /// Appends the segments of a path construction operator. Returns false, without changes, if
    /// they depend on something that is not known here, or if they are an error.
    #[inline]
    fn add(
        &mut self,
        operator: &[u8],
        numbers: &Numbers,
        verbs: &mut Vec<PathVerb>,
        strands: &mut Vec<Arc<Strand>>,
    ) -> bool {
        let from = verbs.len();
        match operator {
            b"m" => {
                let Some([x, y]) = numbers.last() else {
                    return false;
                };
                let p = Point::new(x, y);
                verbs.push(PathVerb::MoveTo(p));
                (self.start, self.current) = (p, p);
                self.subpath = from;
            }
            b"re" => {
                let Some([x, y, w, h]) = numbers.last() else {
                    return false;
                };
                let p = Point::new(x, y);
                verbs.extend(rectangle(x, y, w, h));
                (self.start, self.current) = (p, p);
                self.subpath = from;
            }
            _ if self.operators == 0 => return false,
            b"h" => {
                verbs.push(PathVerb::Close);
                self.current = self.start;
            }
            [operator] => {
                let Some((segment, end)) = self.segment(*operator, numbers) else {
                    return false;
                };
                // A segment after a closed subpath starts another one in the same place.
                self.reopen(verbs);
                verbs.push(segment);
                self.current = end;
            }
            _ => return false,
        }
        if self.operators == 0 {
            (self.from, self.split, self.strands) = (from, from, strands.len());
        }
        self.operators += 1;
        if let b"h" | b"re" = operator {
            self.look_for_frame(verbs, strands);
        }
        true
    }

    /// Starts another subpath if the last one is closed.
    #[inline(always)]
    fn reopen(&mut self, verbs: &mut Vec<PathVerb>) {
        // Those of the frames are.
        if verbs.len() == self.split && !self.frames.is_empty()
            || matches!(verbs.last(), Some(PathVerb::Close))
        {
            self.subpath = verbs.len();
            verbs.push(PathVerb::MoveTo(self.current));
        }
    }

    /// Turns the last subpath, which has just been closed, into a frame if it may be one of many.
    #[inline]
    fn look_for_frame(&mut self, verbs: &mut Vec<PathVerb>, strands: &mut Vec<Arc<Strand>>) {
        /// Shortest path that may have many.
        const LONG: u32 = 256;
        if self.operators < LONG {
            return;
        }
        let Some(frame) = Frame::new(&verbs[self.subpath..], self.code) else {
            return;
        };
        verbs.truncate(self.subpath);
        if self.subpath != self.split {
            self.settle(verbs, strands);
            self.split = verbs.len();
        }
        self.subpath = verbs.len();
        self.framed += frame.len();
        self.code = frame.code();
        if self.frames.capacity() == 0 {
            self.frames.reserve_exact(self.expected);
        }
        self.frames.push(frame);
    }

    /// Leaves the frames, after which other segments follow, in a strand or among the rest.
    fn settle(&mut self, verbs: &mut Vec<PathVerb>, strands: &mut Vec<Arc<Strand>>) {
        if self.frames.is_empty() {
            return;
        }
        let split = self.split;
        if self.framed >= MIN_STRAND {
            if split > self.from {
                strands.push(Arc::new(Strand::new(&verbs[self.from..split])));
                verbs.drain(self.from..split);
            }
            self.most = self.most.max(self.frames.len());
            strands.push(Arc::new(Strand::frames(std::mem::take(&mut self.frames))));
        } else {
            let rest = verbs.split_off(split);
            self.frames.iter().for_each(|frame| frame.unpack(verbs));
            verbs.extend(rest);
            self.frames.clear();
        }
        (self.split, self.framed) = (self.from, 0);
        self.subpath = verbs.len();
    }

    /// Segment that starts at the current point, and its end.
    #[inline(always)]
    fn segment(&self, operator: u8, numbers: &Numbers) -> Option<(PathVerb, Point)> {
        let cubic = |b, c, d| Some((PathVerb::CubicTo(b, c, d), d));
        match operator {
            b'l' => {
                let [x, y] = numbers.last()?;
                let end = Point::new(x, y);
                Some((PathVerb::LineTo(end), end))
            }
            b'c' => {
                let [x1, y1, x2, y2, x3, y3] = numbers.last()?;
                cubic(Point::new(x1, y1), Point::new(x2, y2), Point::new(x3, y3))
            }
            b'v' => {
                let [x2, y2, x3, y3] = numbers.last()?;
                cubic(self.current, Point::new(x2, y2), Point::new(x3, y3))
            }
            b'y' => {
                let [x1, y1, x3, y3] = numbers.last()?;
                let end = Point::new(x3, y3);
                cubic(Point::new(x1, y1), end, end)
            }
            _ => None,
        }
    }

    /// Appends the segments of the operators from `at` on, for as long as they are written as
    /// usual, and returns the position after the last one. The run must have some already.
    #[inline(never)]
    fn follow(
        &mut self,
        text: &[u8],
        mut at: usize,
        verbs: &mut Vec<PathVerb>,
        strands: &mut Vec<Arc<Strand>>,
    ) -> usize {
        let mut numbers = [0.0; 8];
        let mut count = 0;
        let mut next = at;
        while let Some(word) = text.get(next..).and_then(|t| t.first_chunk::<SPACED>()) {
            let [operator, after, last, ..] = *word;
            if matches!(operator, b'0'..=b'9' | b'-' | b'.') {
                let Some((value, length)) = spaced_number(word) else {
                    break;
                };
                numbers[count & 7] = value;
                count += 1;
                next += length;
                continue;
            }
            let [x1, y1, x2, y2, x3, y3, ..] = numbers;
            if (operator, after, count) == (b'r', b'e', 4) && matches!(last, b' ' | b'\n') {
                self.subpath = verbs.len();
                verbs.extend(rectangle(x1, y1, x2, y2));
                (self.start, self.current) = (Point::new(x1, y1), Point::new(x1, y1));
                self.operators += 1;
                self.look_for_frame(verbs, strands);
                count = 0;
                next += 3;
                at = next;
                continue;
            }
            if !matches!(after, b' ' | b'\n') {
                break;
            }
            let (a, b, c) = (Point::new(x1, y1), Point::new(x2, y2), Point::new(x3, y3));
            let (segment, end) = match (operator, count) {
                (b'l', 2) => (PathVerb::LineTo(a), a),
                (b'm', 2) => (PathVerb::MoveTo(a), a),
                (b'h', 0) => (PathVerb::Close, self.start),
                (b'c', 6) => (PathVerb::CubicTo(a, b, c), c),
                (b'v', 4) => (PathVerb::CubicTo(self.current, a, b), b),
                (b'y', 4) => (PathVerb::CubicTo(a, b, b), b),
                _ => break,
            };
            if operator == b'm' {
                self.start = a;
                self.subpath = verbs.len();
            } else if operator != b'h' {
                self.reopen(verbs);
            }
            verbs.push(segment);
            self.current = end;
            self.operators += 1;
            if operator == b'h' {
                self.look_for_frame(verbs, strands);
            }
            count = 0;
            next += 2;
            at = next;
        }
        at
    }

    /// Finishes the run, since the path may change in other ways from here on.
    fn finish(
        &mut self,
        verbs: &mut Vec<PathVerb>,
        strands: &mut Vec<Arc<Strand>>,
    ) -> Option<Appended> {
        if self.operators == 0 {
            return None;
        }
        if verbs.len() == self.split
            && let Some(frame) = self.frames.pop()
        {
            // Some segments have to be left.
            self.framed -= frame.len();
            frame.unpack(verbs);
        }
        self.settle(verbs, strands);
        let from = self.from;
        if verbs.len() > from + MIN_STRAND {
            let last = verbs.len() - 1;
            strands.push(Arc::new(Strand::new(&verbs[from..last])));
            verbs.drain(from..last);
        }
        Some(Appended {
            strands: self.strands as u32..strands.len() as u32,
            verbs: from as u32..verbs.len() as u32,
            start: self.start,
            current: self.current,
            operators: std::mem::take(&mut self.operators),
        })
    }
}

/// Segments of the operator `re`.
#[inline(always)]
fn rectangle(x: f64, y: f64, w: f64, h: f64) -> [PathVerb; 5] {
    [
        PathVerb::MoveTo(Point::new(x, y)),
        PathVerb::LineTo(Point::new(x + w, y)),
        PathVerb::LineTo(Point::new(x + w, y + h)),
        PathVerb::LineTo(Point::new(x, y + h)),
        PathVerb::Close,
    ]
}

impl Tape {
    /// Reads `self.text`, whose length fits in 32 bits.
    fn read(&mut self, budget: &Budget) {
        let Self {
            text,
            steps,
            paths,
            operands,
            objects,
            shown,
            verbs,
            strands,
            frames,
            ..
        } = self;
        strands.clear();
        steps.clear();
        paths.clear();
        operands.clear();
        objects.clear();
        shown.clear();
        verbs.clear();
        let text = &text[..];
        // Even the shortest frame takes longer than this.
        const MIN_FRAME: usize = 8;
        let mut run = Run::new((*frames).min(text.len() / MIN_FRAME));
        // Operands of the next operator: these ones and then the numbers.
        let mut from = 0;
        let mut numbers = Numbers::default();
        // Returns whether the operator is part of a run.
        let add = |run: &mut Run,
                   operator: &[u8],
                   at: usize,
                   numbers: &mut Numbers,
                   operands: &mut Vec<Stored>,
                   from: &mut usize,
                   steps: &mut Vec<Step>,
                   paths: &mut Vec<Appended>,
                   verbs: &mut Vec<PathVerb>,
                   strands: &mut Vec<Arc<Strand>>| {
            // The operands of the first one may be in the previous piece.
            let is_first = run.operators == 0 && steps.is_empty();
            if !is_first && run.add(operator, numbers, verbs, strands) {
                // Nobody will ask for its operands.
                numbers.count = 0;
                operands.truncate(*from);
                return true;
            }
            if let Some(path) = run.finish(verbs, strands) {
                steps.push(Step::Path(paths.len() as u32));
                paths.push(path);
            }
            numbers.flush(operands);
            steps.push(Step::Operator {
                at: at as u32,
                length: operator.len() as u8,
                op: Op::of(operator),
                operands: *from as u32..operands.len() as u32,
            });
            *from = operands.len();
            false
        };

        let mut lexer = Lexer::new(text);
        self.end = 'read: loop {
            let mut at = lexer.pos();
            loop {
                // Nearly everything is numbers and operators with a single letter.
                match text.get(at) {
                    Some(b'0'..=b'9' | b'-' | b'.') => {
                        let word = text[at..].first_chunk();
                        if let Some((value, length)) = word.and_then(spaced_number) {
                            numbers.push(value, operands);
                            at += length;
                            continue;
                        }
                    }
                    Some(b'+') if matches!(text.get(at + 1), Some(b'0'..=b'9' | b'.')) => {
                        let word = text[at + 1..].first_chunk();
                        if let Some((value, length)) = word.and_then(spaced_number) {
                            numbers.push(value, operands);
                            at += 1 + length;
                            continue;
                        }
                    }
                    Some(b' ' | b'\n') => {
                        at += 1;
                        continue;
                    }
                    Some(b'a'..=b'z' | b'A'..=b'Z')
                        if matches!(text.get(at + 1), Some(b' ' | b'\n')) =>
                    {
                        let operator = &text[at..=at];
                        let is_path = add(
                            &mut run,
                            operator,
                            at,
                            &mut numbers,
                            operands,
                            &mut from,
                            steps,
                            paths,
                            verbs,
                            strands,
                        );
                        at += 2;
                        if is_path {
                            at = run.follow(text, at, verbs, strands);
                        }
                        continue;
                    }
                    // The operators with two letters, but for inline images.
                    Some(b'A'..=b'Z' | b'a'..=b'z')
                        if matches!(text.get(at + 1), Some(b'A'..=b'Z' | b'a'..=b'z'))
                            && matches!(text.get(at + 2), Some(b' ' | b'\n' | b'/'))
                            && text[at..at + 2] != *b"BI" =>
                    {
                        let operator = &text[at..at + 2];
                        add(
                            &mut run,
                            operator,
                            at,
                            &mut numbers,
                            operands,
                            &mut from,
                            steps,
                            paths,
                            verbs,
                            strands,
                        );
                        // A slash also terminates an operator, but belongs to
                        // the following name.
                        at += if text[at + 2] == b'/' { 2 } else { 3 };
                        continue;
                    }
                    Some(b'[') => {
                        let from = shown.len() as u32;
                        if let Some(next) = shown_array(text, at + 1, shown) {
                            numbers.flush(operands);
                            operands.push(Stored::Shown(from, shown.len() as u32));
                            at = next;
                            continue;
                        }
                    }
                    _ => {}
                }
                let Some((scanned, next)) = scan(text, at) else {
                    break;
                };
                match scanned {
                    Scanned::Operand(Operand::Number(v)) => numbers.push(v, operands),
                    // They end at `next`, a string with its parenthesis.
                    Scanned::Operand(Operand::Name(n)) => {
                        numbers.flush(operands);
                        operands.push(Stored::Name((next - n.len()) as u32, next as u32));
                    }
                    Scanned::Operand(Operand::String(s)) => {
                        numbers.flush(operands);
                        let end = next - 1;
                        operands.push(Stored::String((end - s.len()) as u32, end as u32));
                    }
                    Scanned::Operand(_) | Scanned::Operator(b"BI") => break 'read at,
                    Scanned::Operator(operator) => {
                        let start = next - operator.len();
                        add(
                            &mut run,
                            operator,
                            start,
                            &mut numbers,
                            operands,
                            &mut from,
                            steps,
                            paths,
                            verbs,
                            strands,
                        );
                    }
                }
                at = next;
            }
            at = skip_blank(text, at);
            lexer.set_pos(at);

            let token = lexer.next_token();
            // The same rules as in the interpreter, which takes care of errors.
            if lexer.pos() >= text.len() {
                break at;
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
                    add(
                        &mut run,
                        operator,
                        position,
                        &mut numbers,
                        operands,
                        &mut from,
                        steps,
                        paths,
                        verbs,
                        strands,
                    );
                    continue;
                }
                Ok(Token::ArrayEnd | Token::DictEnd) => continue,
                Ok(first) => {
                    let object = parse_operand(&mut lexer, first, budget, false);
                    match object {
                        Ok(object) if lexer.pos() < text.len() => object,
                        _ => break at,
                    }
                }
            };
            numbers.flush(operands);
            operands.push(Stored::Object(objects.len() as u32));
            objects.push(object);
        };
        if let Some(path) = run.finish(verbs, strands) {
            steps.push(Step::Path(paths.len() as u32));
            paths.push(path);
        }
        numbers.flush(operands);
        *frames = run.most + run.most / 32;
        self.left = from as u32..operands.len() as u32;
    }

    /// Runs the segments as if the state at the start of each one were that of `scene`.
    fn run_ahead(&mut self, scene: Option<Arc<Scene>>, runner: &mut Runner, budget: &Budget) {
        let mut found = std::mem::take(&mut self.segments);
        let mut wanted = std::mem::take(&mut self.wanted);
        wanted.clear();
        segments(self, &mut found);
        if let Some(scene) = scene {
            runner.start();
            for segment in &mut found {
                let steps = segment.steps.clone();
                segment.done = runner.run(&scene, self, steps, budget, &mut wanted);
            }
        }
        (self.segments, self.wanted) = (found, wanted);
    }

    /// Segments of a step that is a path.
    #[inline]
    pub(crate) fn path(&self, position: u32) -> &Appended {
        &self.paths[position as usize]
    }

    #[inline]
    pub(crate) fn verbs(&self, path: &Appended) -> &[PathVerb] {
        &self.verbs[path.verbs.start as usize..path.verbs.end as usize]
    }

    pub(crate) fn strands(&self, path: &Appended) -> &[Arc<Strand>] {
        &self.strands[path.strands.start as usize..path.strands.end as usize]
    }

    /// Name of an operator.
    #[inline]
    pub(crate) fn name(&self, at: u32, length: u8) -> &[u8] {
        &self.text[at as usize..][..usize::from(length)]
    }

    /// Operands in a range of the tape.
    pub(crate) fn operands(
        &self,
        range: &Range<u32>,
    ) -> impl DoubleEndedIterator<Item = Operand<'_>> {
        self.args(range).all()
    }

    /// The same without looking at them yet.
    #[inline]
    pub(crate) fn args(&self, range: &Range<u32>) -> Args<'_> {
        Args {
            tape: self,
            stored: &self.operands[range.start as usize..range.end as usize],
        }
    }
}

/// Operands of an operator of a tape, which are only looked at when they are asked for.
#[derive(Clone, Copy)]
pub(crate) struct Args<'a> {
    tape: &'a Tape,
    stored: &'a [Stored],
}

impl<'a> Args<'a> {
    #[inline]
    fn operand(self, stored: &Stored) -> Operand<'a> {
        let tape = self.tape;
        let slice = |from: u32, to: u32| &tape.text[from as usize..to as usize];
        match *stored {
            Stored::Number(v) => Operand::Number(v),
            Stored::Name(from, to) => Operand::Name(slice(from, to)),
            Stored::String(from, to) => Operand::String(slice(from, to)),
            Stored::Object(i) => Operand::Shared(&tape.objects[i as usize]),
            Stored::Shown(from, to) => {
                Operand::Shown(&tape.shown[from as usize..to as usize], &tape.text)
            }
        }
    }

    pub(crate) fn all(self) -> impl DoubleEndedIterator<Item = Operand<'a>> {
        self.stored.iter().map(move |o| self.operand(o))
    }

    /// All of them but the last `count`, or `None` if there are not so many.
    #[inline]
    pub(crate) fn before(self, count: usize) -> Option<Self> {
        let count = self.stored.len().checked_sub(count)?;
        Some(Self {
            stored: &self.stored[..count],
            ..self
        })
    }

    pub(crate) fn last(self) -> Option<Operand<'a>> {
        self.stored.last().map(|o| self.operand(o))
    }

    /// The last `N`, if they are finite numbers.
    #[inline]
    pub(crate) fn numbers<const N: usize>(self) -> Option<[f64; N]> {
        let last: &[Stored; N] = self.stored.last_chunk()?;
        let mut out = [0.0; N];
        for (to, from) in out.iter_mut().zip(last) {
            let value = match from {
                Stored::Number(v) => *v,
                Stored::Object(i) => self.tape.objects[*i as usize].as_f64()?,
                _ => return None,
            };
            *to = Some(value).filter(|v| v.is_finite())?;
        }
        Some(out)
    }

    /// The last one, if it is a name.
    #[inline]
    pub(crate) fn name(self) -> Option<&'a [u8]> {
        match *self.stored.last()? {
            Stored::Name(from, to) => Some(&self.tape.text[from as usize..to as usize]),
            Stored::Object(i) => self.tape.objects[i as usize].as_name(),
            _ => None,
        }
    }

    /// The last one, if it is a string.
    #[inline]
    pub(crate) fn string(self) -> Option<&'a [u8]> {
        match *self.stored.last()? {
            Stored::String(from, to) => Some(&self.tape.text[from as usize..to as usize]),
            Stored::Object(i) => self.tape.objects[i as usize].as_str_bytes(),
            _ => None,
        }
    }
}

/// Tapes in the order of the content.
pub(crate) struct Tapes {
    ready: Receiver<io::Result<Receiver<Tape>>>,
    give_back: Sender<Tape>,
    /// What the readers are told that content is painted with.
    scene: Arc<Mutex<Option<Arc<Scene>>>>,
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

    /// Changes the state that segments are supposed to start with from now on.
    pub(crate) fn publish(&self, scene: Option<Scene>) {
        *self.scene.lock().unwrap_or_else(PoisonError::into_inner) = scene.map(Arc::new);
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
    let queue = Arc::new(Mutex::new(queue));
    let scene = Arc::new(Mutex::new(None));
    for _ in 0..readers.max(1) {
        let (queue, scene) = (Arc::clone(&queue), Arc::clone(&scene));
        scope.spawn(move || {
            let mut runner = Runner::default();
            loop {
                let job = queue.lock().unwrap_or_else(PoisonError::into_inner).recv();
                let Ok((mut tape, done)) = job else {
                    return;
                };
                tape.read(&budget);
                let scene = scene.lock().unwrap_or_else(PoisonError::into_inner).clone();
                tape.run_ahead(scene, &mut runner, &budget);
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
    Tapes {
        ready,
        give_back,
        scene,
    }
}

/// Position in the last `max` bytes of `text` that is probably the start of an operand: after an
/// operator and white space, better if it is an end of line. Where there are none, the start of a line
/// is at least not inside of a comment. Any position is right.
fn good_cut(text: &[u8], max: usize) -> usize {
    let from = text.len().saturating_sub(max).max(1);
    let after_operator = |at: usize| {
        let is_letter = |b: u8| b.is_ascii_alphabetic() || matches!(b, b'*' | b'\'' | b'"');
        let word = text[..at].iter().rev().take_while(|b| is_regular(**b));
        let mut length = 0;
        for &b in word.take(4) {
            if !is_letter(b) {
                return false;
            }
            length += 1;
        }
        (1..=3).contains(&length)
    };
    let find = |end: fn(&u8) -> bool| {
        let mut ends = (from..text.len()).rev().filter(|i| end(&text[*i]));
        ends.find(|i| after_operator(*i)).map(|i| i + 1)
    };
    let is_end = |b: &u8| matches!(b, b'\n' | b'\r');
    find(is_end)
        .or_else(|| find(|b| is_whitespace(*b)))
        .or_else(|| Some(text[from..].iter().rposition(is_end)? + from + 1))
        .unwrap_or(text.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::op::Op;
    use crate::rope::Rope;
    use nova_core::path::Path;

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
            Step::Path(path) => tape.path(*path).operators.to_string(),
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
        let Step::Path(path) = read.steps[1] else {
            panic!("a path was expected");
        };
        let path = read.path(path);
        assert_eq!((path.start.x, path.current.x), (0.0, 0.0));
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
    fn the_usual_white_space_only_saves_time() {
        // Operators and numbers with a carriage return after them are read one by one.
        let steps = |text: &str| {
            let read = tape(text);
            assert_eq!(read.end, text.len(), "{text}");
            // Arrays are the same if they show the same.
            let value = |o: Operand<'_>| {
                let shown = o
                    .shown()
                    .map(|items| format!("{:?}", items.collect::<Vec<_>>()));
                shown.unwrap_or_else(|| format!("{:?}", o.into_owned()))
            };
            let step = |s: &Step| match s {
                Step::Path(_) => (Op::Path, Vec::new()),
                Step::Operator { op, operands, .. } => {
                    (*op, read.operands(operands).map(value).collect())
                }
            };
            let steps: Vec<(Op, Vec<String>)> = read.steps.iter().map(step).collect();
            (outline(&read), steps, segments_of(&read))
        };
        for text in [
            "q BT /F 1 Tf +.5 +0. 0 -1.25 12345.678901 +7 Tm (a b) Tj [(c) -3 ] TJ T* ET Q ",
            "q +0.608 0.671 .82 rg 1 2 m 3 4 l 0 0 1 1 re f* +12345678.5 0 Td xy 1 w QQ B* ",
            "q 1 0 0 1 0 0 cm /P gs 0 0 9 9 re W n /X Do MP EM re 1 2 3 re S ",
        ] {
            let slow = text.replace(' ', "\r").replace("(a\rb)", "(a b)");
            assert_eq!(steps(text), steps(&slow), "{text}");
            assert_eq!(steps(&text.replace(' ', "\n")).0, steps(&slow).0, "{text}");
        }
        // A name may follow at once, and an operator may go on.
        let (names, all, _) = steps("BT/F 1 Tf/G 2 Tf BTx BT ");
        assert_eq!(names, ["BT", "Tf", "Tf", "BTx", "BT"]);
        assert_eq!(all[3].0, Op::Other);
        for text in ["q +-5 w ", "q + 5 w ", "q +. w "] {
            assert_eq!(tape(text).end, tape(&text.replace(' ', "\r")).end, "{text}");
        }
    }

    #[test]
    fn whatever_is_unusual_is_left_as_text() {
        for (text, end) in [
            ("q BI /W 1 ID x EI Q ", 1),
            ("q (open", 1),
            ("q Q", 1),
            ("q Q % comment", 3),
            ("0 0 m 1 1 l (open", 11),
        ] {
            let end = text.len() - text[end..].trim_start().len();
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

    /// Everything that the paths of a tape append.
    fn segments_of(tape: &Tape) -> Vec<PathVerb> {
        let mut out = Vec::new();
        for step in &tape.steps {
            if let Step::Path(path) = step {
                let path = tape.path(*path);
                let mut rope = Rope::default();
                let strands = tape.strands(path).iter();
                strands.for_each(|strand| rope.push(Arc::clone(strand)));
                rope.unpack(&mut out);
                assert!(!tape.verbs(path).is_empty());
                out.extend_from_slice(tape.verbs(path));
                assert_eq!(out.last(), tape.verbs(path).last());
            }
        }
        out
    }

    #[test]
    fn rectangles_of_long_paths_keep_their_segments_and_their_place() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut below = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 20) % n
        };
        // How many shapes of each path out of 64 are not rectangles.
        for (count, others) in [
            (200, 9),
            (900, 0),
            (900, 1),
            (6000, 0),
            (6000, 1),
            (9000, 40),
        ] {
            let mut path = Path::new();
            path.push_rect(0.0, 0.0, 1.0, 1.0);
            let mut text = String::from("q 0 0 1 1 re ");
            let mut start = (0.0, 0.0);
            for _ in 0..count {
                let [x, y] = [0; 2].map(|_| below(4000) as f64 / 8.0);
                let [w, h] = [0; 2].map(|_| below(40) as f64 / 8.0 - 1.0);
                let is_other = below(64) < others;
                match if is_other { below(4) } else { 4 + below(3) } {
                    // It starts where the last one was closed.
                    0 => {
                        if let Some(PathVerb::Close) = path.verbs.last() {
                            path.move_to(start.0, start.1);
                        }
                        path.line_to(x, y);
                        text += &format!("{x} {y} l\n");
                        continue;
                    }
                    1 => {
                        path.move_to(x, y);
                        path.cubic_to(w, h, x, w, h, y);
                        path.close();
                        text += &format!("{x} {y} m {w} {h} {x} {w} {h} {y} c h ");
                    }
                    2 => {
                        path.close();
                        text += "h ";
                        continue;
                    }
                    3 => {
                        path.move_to(x, y);
                        text += &format!("{x} {y} m\n");
                    }
                    4 => {
                        let corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)];
                        for (i, (x, y)) in corners.into_iter().enumerate() {
                            match i {
                                0 => path.move_to(x, y),
                                _ => path.line_to(x, y),
                            }
                            text += &format!("{x} {y} {}\n", if i == 0 { 'm' } else { 'l' });
                        }
                        path.close();
                        text += "h\n";
                    }
                    _ => {
                        path.push_rect(x, y, w, h);
                        // Sometimes not as usual.
                        let space = if below(50) == 0 { "  " } else { " " };
                        text += &format!("{x} {y} {w}{space}{h} re\n");
                    }
                }
                start = (x, y);
            }
            // The first operator of a tape is never part of a run.
            let mut read = tape(&text);
            assert_eq!(read.end, read.text.len());
            assert!(segments_of(&read) == path.verbs, "{count} with {others}");
            // The memory is used again.
            read.text.truncate(text.len() / 2);
            read.read(&Budget::default());
            let first = segments_of(&read);
            assert!(first[..] == path.verbs[..first.len()]);
            assert!(first.len() * 3 > path.verbs.len());
        }
    }

    #[test]
    fn consecutive_close_after_frame_settle_does_not_panic() {
        let mut text = String::from("q\n");
        for i in 0..2_000 {
            let x = (i % 100) as f64 * 2.0;
            let y = (i / 100) as f64 * 2.0;
            text += &format!("{x} {y} 1 1 re\n");
        }
        // Non-rectangular subpath, then a rectangle that triggers `settle`, then an immediate `h`.
        text += "0 0 m 5 5 l 0 5 l h\n";
        text += "10 10 2 2 re\n";
        text += "h\n";
        let read = tape(&text);
        assert_eq!(read.end, read.text.len());
        assert!(!segments_of(&read).is_empty());
    }
}
