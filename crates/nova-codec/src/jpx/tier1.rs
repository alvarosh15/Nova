//! Arithmetic decoding and coefficient bit modelling (T.800 Annexes C, D).
use super::markers::Step;
use super::packet::{Block, boundary};
use super::{NovaResult, invalid};
use crate::mq_states::STATES;

// A predictably terminated MQ segment fixes all emitted bytes. Track the
// interval origin in parallel with decoding to check D.4.2 exactly, without
// saving decisions or allocating a second codeword. A carry can only change
// the last buffered byte (Figure C.9).
struct Termination<'a> {
    remaining: &'a [u8],
    origin: u32,
    ct: u8,
    buffered: Option<u8>,
    mismatch: bool,
}
impl<'a> Termination<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            remaining: data,
            origin: 0,
            ct: 12,
            buffered: None,
            mismatch: false,
        }
    }
    fn emit(&mut self, byte: u8) {
        if let Some((&expected, rest)) = self.remaining.split_first() {
            self.mismatch |= byte != expected;
            self.remaining = rest;
        } else {
            self.mismatch = true;
        }
    }
    fn byte_out(&mut self) {
        let mut previous = self.buffered.unwrap_or(0);
        if previous != 255 && self.origin & (1 << 27) != 0 {
            previous += 1;
            self.origin &= (1 << 27) - 1;
        }
        if self.buffered.is_some() {
            self.emit(previous);
        }
        self.ct = if previous == 255 { 7 } else { 8 };
        let shift = 27 - self.ct;
        self.buffered = Some((self.origin >> shift) as u8);
        self.origin &= (1 << shift) - 1;
    }
    fn shift(&mut self) {
        self.origin <<= 1;
        self.ct -= 1;
        if self.ct == 0 {
            self.byte_out();
        }
    }
    fn check(mut self) -> NovaResult<()> {
        let mut bits = 12 - self.ct;
        while bits > 0 {
            self.origin <<= self.ct;
            self.byte_out();
            bits = bits.saturating_sub(self.ct);
        }
        if self.buffered != Some(255) {
            self.byte_out();
        }
        if self.mismatch || !self.remaining.is_empty() {
            return Err(invalid("invalid JPX predictable termination"));
        }
        Ok(())
    }
}

// C.3 convention: the lower interval has size Qe. Missing bytes are virtual
// FF fill, so a short codeword never reads the following segment.
struct Mq<'a> {
    data: &'a [u8],
    pos: usize,
    a: u32,
    c: u32,
    ct: u8,
    termination: Option<Termination<'a>>,
}
impl<'a> Mq<'a> {
    fn new(data: &'a [u8], predictable: bool) -> Self {
        let first = data.first().copied().unwrap_or(255);
        let mut mq = Self {
            data,
            pos: 0,
            a: 0x8000,
            c: u32::from(first) << 16,
            ct: 0,
            termination: predictable.then(|| Termination::new(data)),
        };
        mq.byte_in();
        mq.c <<= 7;
        mq.ct -= 7;
        mq
    }
    fn byte_in(&mut self) {
        let after_ff = self.data.get(self.pos).is_none_or(|&b| b == 255);
        let next = self.data.get(self.pos + 1).copied().unwrap_or(255);
        if after_ff && next > 0x8f {
            self.c = self.c.wrapping_add(0xff00);
            self.ct = 8;
        } else {
            self.pos += 1;
            self.ct = if after_ff { 7 } else { 8 };
            self.c = self.c.wrapping_add(u32::from(next) << (16 - self.ct));
        }
    }
    fn bit(&mut self, state: &mut u8) -> u8 {
        let (qe, nmps, nlps) = STATES[(*state & 127) as usize];
        let mps = *state & 128;
        self.a -= qe;
        let lower = (self.c >> 16) < qe;
        let lps = lower ^ (self.a < qe);
        if lower {
            self.a = qe;
        } else {
            self.c -= qe << 16;
            if let Some(t) = &mut self.termination {
                t.origin = t.origin.wrapping_add(qe);
            }
            if self.a >= 0x8000 {
                return mps >> 7;
            }
        }
        *state = mps ^ if lps { nlps } else { nmps };
        while self.a < 0x8000 {
            if self.ct == 0 {
                self.byte_in();
            }
            if let Some(t) = &mut self.termination {
                t.shift();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
        }
        (mps >> 7) ^ u8::from(lps)
    }
}

struct Raw<'a> {
    data: &'a [u8],
    byte: u8,
    left: u8,
    missing: bool,
}
impl Raw<'_> {
    fn bit(&mut self) -> u8 {
        if self.left == 0 {
            self.left = if self.byte == 255 { 7 } else { 8 };
            if let Some((&byte, rest)) = self.data.split_first() {
                self.byte = byte;
                self.data = rest;
            } else {
                self.byte = 255;
                self.missing = true;
            }
        }
        self.left -= 1;
        (self.byte >> self.left) & 1
    }
    fn check(&mut self) -> NovaResult<()> {
        if self.left == 0 && self.byte == 255 && self.data == [0x2a] {
            return Ok(());
        }
        if self.missing || !self.data.is_empty() || self.byte == 255 {
            return Err(invalid("invalid JPX raw termination"));
        }
        let mut expected = 0;
        while self.left != 0 {
            if self.bit() != expected {
                return Err(invalid("JPX raw padding mismatch"));
            }
            expected ^= 1;
        }
        Ok(())
    }
}
enum Decoder<'a> {
    Arithmetic(Mq<'a>),
    Bypass(Raw<'a>),
}
impl Decoder<'_> {
    fn bit(&mut self, state: &mut u8) -> u8 {
        match self {
            Self::Arithmetic(m) => m.bit(state),
            Self::Bypass(b) => b.bit(),
        }
    }
    fn check(&mut self, predictable: bool) -> NovaResult<()> {
        match self {
            Self::Arithmetic(m) => match m.termination.take() {
                Some(t) => t.check(),
                None => Ok(()),
            },
            Self::Bypass(b) if predictable => b.check(),
            _ => Ok(()),
        }
    }
}
fn initial() -> [u8; 19] {
    let mut contexts = [0; 19];
    contexts[0] = 4;
    contexts[17] = 3;
    contexts[18] = 46;
    contexts
}

#[derive(Clone, Copy, Default)]
struct Coefficient {
    magnitude: u64,
    sign: i8,
    visited: bool,
    refined: bool,
    shift: u8,
    low: u16,
    neighbors: u8,
}
impl Coefficient {
    fn update(&mut self, plane: u16, bit: u8) {
        if let Some(low) = plane.checked_sub(u16::from(self.shift)) {
            self.low = low;
            self.magnitude |= u64::from(bit) << low;
        }
    }
    fn value(self, step: Step) -> f64 {
        if self.sign == 0 {
            return 0.;
        }
        // E.1 midpoint reconstruction. A complete reversible coefficient
        // is exact. Maxshift background samples retain their low planes.
        let midpoint = if step.reversible && self.low == 0 {
            0.
        } else {
            (1u64 << self.low) as f64 * 0.5
        };
        f64::from(self.sign) * (self.magnitude as f64 + midpoint) * step.delta
    }
}

// T.800 Table D.1, indexed by horizontal, vertical and diagonal counts.
const CONTEXTS: [[u8; 128]; 4] = {
    let mut table = [[0; 128]; 4];
    let mut o = 0;
    while o < 4 {
        let mut i = 0;
        while i < 128 {
            let (h, v, d) = (i & 3, (i >> 2) & 3, i >> 4);
            let (h, v) = if o == 1 { (v, h) } else { (h, v) };
            table[o][i] = if o == 3 {
                match d {
                    0 | 1 => 3 * d + if h + v < 2 { h + v } else { 2 },
                    2 => 6 + (h + v != 0) as usize,
                    _ => 8,
                }
            } else {
                match (h, v) {
                    (0, 0) => {
                        if d < 2 {
                            d
                        } else {
                            2
                        }
                    }
                    (0, 1) => 3,
                    (0, _) => 4,
                    (1, 0) => 5 + (d != 0) as usize,
                    (1, _) => 7,
                    _ => 8,
                }
            } as u8;
            i += 1;
        }
        o += 1;
    }
    table
};

struct Model {
    stride: usize,
    cells: Vec<Coefficient>,
    states: [u8; 19],
    contexts: &'static [u8; 128],
    style: u8,
    roi: u8,
}
impl Model {
    // A coefficient becomes significant once. Maintain the three
    // neighbour counts incrementally in one byte (2+2+3 bits).
    fn mark_neighbors(&mut self, i: usize) {
        let s = self.stride;
        let cells = &mut self.cells[i - s - 1..=i + s + 1];
        cells[s].neighbors += 1;
        cells[s + 2].neighbors += 1;
        // Vertical stripe causality excludes contributions from below
        // the bottom row of a four-row stripe.
        if self.style & 8 == 0 || (i / s) % 4 != 1 {
            cells[0].neighbors += 16;
            cells[1].neighbors += 4;
            cells[2].neighbors += 16;
        }
        cells[2 * s].neighbors += 16;
        cells[2 * s + 1].neighbors += 4;
        cells[2 * s + 2].neighbors += 16;
    }
    fn significant(
        &mut self,
        i: usize,
        plane: u16,
        causal: bool,
        coder: &mut Decoder<'_>,
    ) -> NovaResult<()> {
        if plane >= 38 && plane < u16::from(self.roi) {
            return Err(invalid("JPX background coefficient exceeds precision"));
        }
        let negative = match coder {
            Decoder::Bypass(raw) => raw.bit(),
            Decoder::Arithmetic(mq) => {
                let sign = |k: usize| self.cells[k].sign;
                let h = (sign(i - 1) + sign(i + 1)).clamp(-1, 1);
                let v = (sign(i - self.stride) + if causal { 0 } else { sign(i + self.stride) })
                    .clamp(-1, 1);
                let predicted = h < 0 || (h == 0 && v < 0);
                let ctx = if h == 0 {
                    9 + v.unsigned_abs() as usize
                } else {
                    (12 + h * v) as usize
                };
                mq.bit(&mut self.states[ctx]) ^ u8::from(predicted)
            }
        };
        let cell = &mut self.cells[i];
        cell.sign = if negative == 0 { 1 } else { -1 };
        cell.shift = if plane >= u16::from(self.roi) {
            self.roi
        } else {
            0
        };
        cell.update(plane, 1);
        self.mark_neighbors(i);
        Ok(())
    }
    fn pass<const KIND: u16>(
        &mut self,
        block: &Block,
        pass: u16,
        decoder: &mut Decoder<'_>,
    ) -> NovaResult<()> {
        let plane = block.planes - 1 - pass.div_ceil(3);
        let kind = KIND; // cleanup, significance propagation, refinement
        let vsc = self.style & 8 != 0;
        for top in (0..block.h).step_by(4) {
            let count = (block.h - top).min(4);
            for x in 0..block.w {
                let first = (top + 1) * self.stride + x + 1;
                let mut start = 0;
                if kind == 0
                    && count == 4
                    && (0..4).all(|row| {
                        let i = first + row * self.stride;
                        let c = self.cells[i];
                        c.sign == 0 && !c.visited && c.neighbors == 0
                    })
                {
                    if decoder.bit(&mut self.states[17]) == 0 {
                        continue;
                    }
                    let high = decoder.bit(&mut self.states[18]);
                    let run = (2 * high + decoder.bit(&mut self.states[18])) as usize;
                    self.significant(first + run * self.stride, plane, vsc && run == 3, decoder)?;
                    start = run + 1;
                }
                for row in start..count {
                    let i = first + row * self.stride;
                    let causal = vsc && row == 3;
                    let c = self.cells[i];
                    if kind == 2 {
                        if c.sign != 0 && !c.visited {
                            let ctx = if c.refined {
                                16
                            } else {
                                14 + usize::from(c.neighbors != 0)
                            };
                            let bit = decoder.bit(&mut self.states[ctx]);
                            self.cells[i].update(plane, bit);
                            self.cells[i].refined = true;
                        }
                    } else if c.sign == 0 && !c.visited {
                        let ctx = self.contexts[c.neighbors as usize] as usize;
                        if kind == 1 && ctx == 0 {
                            continue;
                        }
                        if decoder.bit(&mut self.states[ctx]) != 0 {
                            self.significant(i, plane, causal, decoder)?;
                        }
                        self.cells[i].visited = kind == 1;
                    } else if kind == 0 {
                        self.cells[i].visited = false;
                    }
                }
            }
        }
        if kind == 0 && self.style & 32 != 0 {
            let mut symbol = 0;
            for _ in 0..4 {
                symbol = symbol * 2 + decoder.bit(&mut self.states[18]);
            }
            if symbol != 10 {
                return Err(invalid("JPX segmentation symbol mismatch"));
            }
        }
        if self.style & 2 != 0 {
            self.states = initial();
        }
        Ok(())
    }
}

pub(super) fn workspace(block: &Block) -> usize {
    (block.w + 2) * (block.h + 2) * size_of::<Coefficient>()
}

pub(super) fn decode(
    block: &Block,
    orientation: u8,
    step: Step,
    style: u8,
    out: &mut [f64],
    stride: usize,
    offset: usize,
) -> NovaResult<()> {
    let mut model = Model {
        stride: block.w + 2,
        cells: vec![Coefficient::default(); (block.w + 2) * (block.h + 2)],
        states: initial(),
        contexts: &CONTEXTS[orientation as usize],
        style,
        roi: step.roi,
    };
    let mut pass = 0;
    let mut start = 0;
    for &end in block.ends.iter().chain(std::iter::once(&block.bytes.len())) {
        if pass == block.passes {
            break;
        }
        let data = block
            .bytes
            .get(start..end)
            .ok_or_else(|| invalid("short JPX codeword"))?;
        let stop = boundary(style, pass).min(block.passes);
        // Truncation at a layer boundary can leave the last segment
        // unterminated. Only test ERTERM for a definite segment ending.
        let predictable =
            style & 16 != 0 && (stop == boundary(style, pass) || stop == 3 * block.planes - 2);
        let raw = style & 1 != 0 && pass >= 10 && !pass.is_multiple_of(3);
        if data
            .windows(2)
            .any(|p| p[0] == 255 && p[1] > if raw { 127 } else { 143 })
        {
            return Err(invalid("JPX marker in codeword"));
        }
        let mut decoder = if raw {
            Decoder::Bypass(Raw {
                data,
                byte: 0,
                left: 0,
                missing: false,
            })
        } else {
            Decoder::Arithmetic(Mq::new(data, predictable))
        };
        while pass < stop {
            match pass % 3 {
                0 => model.pass::<0>(block, pass, &mut decoder)?,
                1 => model.pass::<1>(block, pass, &mut decoder)?,
                _ => model.pass::<2>(block, pass, &mut decoder)?,
            }
            pass += 1;
        }
        decoder.check(predictable)?;
        start = end;
    }
    for y in 0..block.h {
        let row = offset + y * stride;
        for x in 0..block.w {
            out[row + x] = model.cells[(y + 1) * model.stride + x + 1].value(step);
        }
    }
    Ok(())
}
