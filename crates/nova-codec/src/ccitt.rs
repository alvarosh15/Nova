//! ISO 32000-1 §7.4.6. ITU-T T.4 §4 and T.6 §2 facsimile coding.
use crate::{NovaResult, invalid, limit, reserve};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CcittParams {
    pub k: i32,
    pub end_of_line: bool,
    pub encoded_byte_align: bool,
    pub columns: u32,
    pub rows: u32,
    pub end_of_block: bool,
    pub black_is_1: bool,
}

impl Default for CcittParams {
    fn default() -> Self {
        Self {
            k: 0,
            end_of_line: false,
            encoded_byte_align: false,
            columns: 1728,
            rows: 0,
            end_of_block: true,
            black_is_1: false,
        }
    }
}

// T.4 tables 2, 3a and 3b in run order. A leading sentinel retains
// significant zeroes. Compile to two small binary decoding trees.
type Tree = [[i16; 2]; 128];
const fn tree(codes: [u16; 104]) -> Tree {
    let mut nodes = [[0; 2]; 128];
    let mut next = 1;
    let mut i = 0;
    while i < codes.len() {
        let code = codes[i];
        let mut bit = 1 << (14 - code.leading_zeros());
        let mut node = 0;
        while bit != 0 {
            let branch = ((code & bit) != 0) as usize;
            if bit == 1 {
                let run = if i < 64 { i } else { (i - 63) * 64 };
                nodes[node][branch] = -1 - run as i16;
            } else {
                if nodes[node][branch] == 0 {
                    nodes[node][branch] = next;
                    next += 1;
                }
                node = nodes[node][branch] as usize;
            }
            bit >>= 1;
        }
        i += 1;
    }
    nodes
}

const WHITE: Tree = tree([
    0b1_00110101,
    0b1_000111,
    0b1_0111,
    0b1_1000,
    0b1_1011,
    0b1_1100,
    0b1_1110,
    0b1_1111,
    0b1_10011,
    0b1_10100,
    0b1_00111,
    0b1_01000,
    0b1_001000,
    0b1_000011,
    0b1_110100,
    0b1_110101,
    0b1_101010,
    0b1_101011,
    0b1_0100111,
    0b1_0001100,
    0b1_0001000,
    0b1_0010111,
    0b1_0000011,
    0b1_0000100,
    0b1_0101000,
    0b1_0101011,
    0b1_0010011,
    0b1_0100100,
    0b1_0011000,
    0b1_00000010,
    0b1_00000011,
    0b1_00011010,
    0b1_00011011,
    0b1_00010010,
    0b1_00010011,
    0b1_00010100,
    0b1_00010101,
    0b1_00010110,
    0b1_00010111,
    0b1_00101000,
    0b1_00101001,
    0b1_00101010,
    0b1_00101011,
    0b1_00101100,
    0b1_00101101,
    0b1_00000100,
    0b1_00000101,
    0b1_00001010,
    0b1_00001011,
    0b1_01010010,
    0b1_01010011,
    0b1_01010100,
    0b1_01010101,
    0b1_00100100,
    0b1_00100101,
    0b1_01011000,
    0b1_01011001,
    0b1_01011010,
    0b1_01011011,
    0b1_01001010,
    0b1_01001011,
    0b1_00110010,
    0b1_00110011,
    0b1_00110100,
    0b1_11011,
    0b1_10010,
    0b1_010111,
    0b1_0110111,
    0b1_00110110,
    0b1_00110111,
    0b1_01100100,
    0b1_01100101,
    0b1_01101000,
    0b1_01100111,
    0b1_011001100,
    0b1_011001101,
    0b1_011010010,
    0b1_011010011,
    0b1_011010100,
    0b1_011010101,
    0b1_011010110,
    0b1_011010111,
    0b1_011011000,
    0b1_011011001,
    0b1_011011010,
    0b1_011011011,
    0b1_010011000,
    0b1_010011001,
    0b1_010011010,
    0b1_011000,
    0b1_010011011,
    0b1_00000001000,
    0b1_00000001100,
    0b1_00000001101,
    0b1_000000010010,
    0b1_000000010011,
    0b1_000000010100,
    0b1_000000010101,
    0b1_000000010110,
    0b1_000000010111,
    0b1_000000011100,
    0b1_000000011101,
    0b1_000000011110,
    0b1_000000011111,
]);
const BLACK: Tree = tree([
    0b1_0000110111,
    0b1_010,
    0b1_11,
    0b1_10,
    0b1_011,
    0b1_0011,
    0b1_0010,
    0b1_00011,
    0b1_000101,
    0b1_000100,
    0b1_0000100,
    0b1_0000101,
    0b1_0000111,
    0b1_00000100,
    0b1_00000111,
    0b1_000011000,
    0b1_0000010111,
    0b1_0000011000,
    0b1_0000001000,
    0b1_00001100111,
    0b1_00001101000,
    0b1_00001101100,
    0b1_00000110111,
    0b1_00000101000,
    0b1_00000010111,
    0b1_00000011000,
    0b1_000011001010,
    0b1_000011001011,
    0b1_000011001100,
    0b1_000011001101,
    0b1_000001101000,
    0b1_000001101001,
    0b1_000001101010,
    0b1_000001101011,
    0b1_000011010010,
    0b1_000011010011,
    0b1_000011010100,
    0b1_000011010101,
    0b1_000011010110,
    0b1_000011010111,
    0b1_000001101100,
    0b1_000001101101,
    0b1_000011011010,
    0b1_000011011011,
    0b1_000001010100,
    0b1_000001010101,
    0b1_000001010110,
    0b1_000001010111,
    0b1_000001100100,
    0b1_000001100101,
    0b1_000001010010,
    0b1_000001010011,
    0b1_000000100100,
    0b1_000000110111,
    0b1_000000111000,
    0b1_000000100111,
    0b1_000000101000,
    0b1_000001011000,
    0b1_000001011001,
    0b1_000000101011,
    0b1_000000101100,
    0b1_000001011010,
    0b1_000001100110,
    0b1_000001100111,
    0b1_0000001111,
    0b1_000011001000,
    0b1_000011001001,
    0b1_000001011011,
    0b1_000000110011,
    0b1_000000110100,
    0b1_000000110101,
    0b1_0000001101100,
    0b1_0000001101101,
    0b1_0000001001010,
    0b1_0000001001011,
    0b1_0000001001100,
    0b1_0000001001101,
    0b1_0000001110010,
    0b1_0000001110011,
    0b1_0000001110100,
    0b1_0000001110101,
    0b1_0000001110110,
    0b1_0000001110111,
    0b1_0000001010010,
    0b1_0000001010011,
    0b1_0000001010100,
    0b1_0000001010101,
    0b1_0000001011010,
    0b1_0000001011011,
    0b1_0000001100100,
    0b1_0000001100101,
    0b1_00000001000,
    0b1_00000001100,
    0b1_00000001101,
    0b1_000000010010,
    0b1_000000010011,
    0b1_000000010100,
    0b1_000000010101,
    0b1_000000010110,
    0b1_000000010111,
    0b1_000000011100,
    0b1_000000011101,
    0b1_000000011110,
    0b1_000000011111,
]);

#[derive(Clone, Copy)]
struct Bits<'a> {
    input: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> NovaResult<bool> {
        let byte = self
            .input
            .get(self.pos / 8)
            .ok_or_else(|| invalid("truncated fax data"))?;
        let bit = byte & (128 >> (self.pos % 8)) != 0;
        self.pos += 1;
        Ok(bit)
    }

    fn eol(&mut self) -> bool {
        let mut probe = *self;
        while let Ok(bit) = probe.bit() {
            if bit {
                if probe.pos - self.pos >= 12 {
                    *self = probe;
                    return true;
                }
                break;
            }
        }
        false
    }

    fn run(&mut self, black: bool, remaining: usize) -> NovaResult<usize> {
        let table = if black { &BLACK } else { &WHITE };
        let mut total = 0;
        loop {
            let mut node = 0;
            loop {
                node = table[node as usize][self.bit()? as usize];
                if node == 0 {
                    return Err(invalid("invalid fax run code"));
                }
                if node < 0 {
                    break;
                }
            }
            let run = (-1 - node) as usize;
            if run > remaining - total {
                return Err(invalid("fax run exceeds Columns"));
            }
            total += run;
            if run < 64 {
                return Ok(total);
            }
        }
    }

    fn mode(&mut self) -> NovaResult<Mode> {
        // T.6 table 1. Extension codes are not ordinary 2-D modes.
        for zeros in 0..=5 {
            if self.bit()? {
                return Ok(match zeros {
                    0 => Mode::Vertical(0),
                    2 => Mode::Horizontal,
                    3 => Mode::Pass,
                    _ => {
                        let shift = if zeros == 1 { 1 } else { zeros - 2 };
                        Mode::Vertical(if self.bit()? { shift } else { -shift })
                    }
                });
            }
        }
        if self.bit()? && self.bit()? && self.bit()? && self.bit()? {
            return Ok(Mode::Uncompressed);
        }
        Err(invalid("invalid fax mode"))
    }

    fn uncompressed_1d(&mut self) -> bool {
        let mut probe = *self;
        if (0..12).all(|i| probe.bit().ok() == Some(i >= 8)) {
            *self = probe;
            return true;
        }
        false
    }
}

enum Mode {
    Uncompressed,
    Pass,
    Horizontal,
    Vertical(isize),
}

// Internally black is always 1. Search the preceding packed line directly,
// so the output itself provides all the reference storage.
fn next_color(row: &[u8], mut x: usize, width: usize, black: bool) -> usize {
    if row.is_empty() {
        return if black { width } else { x };
    }
    while x < width {
        let mask = if black { row[x / 8] } else { !row[x / 8] } & (0xff >> (x % 8));
        if mask != 0 {
            return (x / 8 * 8 + mask.leading_zeros() as usize).min(width);
        }
        x = (x / 8 + 1) * 8;
    }
    width
}

fn fill(row: &mut [u8], mut x: usize, end: usize, black: bool) {
    if !black {
        return;
    }
    while x < end {
        let n = (8 - x % 8).min(end - x);
        row[x / 8] |= (0xffu8 >> (8 - n)) << (8 - x % 8 - n);
        x += n;
    }
}

// The previous row is already in the output. Grow the current row on
// demand so a truncated first code cannot allocate a full huge scan line.
struct Raster {
    data: Vec<u8>,
    width: usize,
    stride: usize,
    limit: usize,
    start: usize,
    x: usize,
}
impl Raster {
    fn begin(&mut self) -> NovaResult<()> {
        self.start = self.data.len();
        self.x = 0;
        if self.stride > self.limit - self.start {
            return Err(limit());
        }
        Ok(())
    }

    fn put(&mut self, count: usize, black: bool) -> NovaResult<()> {
        if count > self.width - self.x {
            return Err(invalid("fax line overflow"));
        }
        let end = self.x + count;
        let need = self.start + end.div_ceil(8);
        if need > self.data.len() {
            let extra = need - self.data.len();
            reserve(&mut self.data, extra, self.limit)?;
            self.data.resize(need, 0);
        }
        fill(&mut self.data[self.start..], self.x, end, black);
        self.x = end;
        Ok(())
    }

    // T.4 table 5 and T.6 table 4. In T.6 a literal pattern can cross
    // a line boundary. An exit word carries the next coding colour.
    fn literals(&mut self, bits: &mut Bits<'_>) -> NovaResult<bool> {
        let before = (self.start, self.x);
        loop {
            let mut zeros = 0;
            while !bits.bit()? {
                zeros += 1;
                if zeros > 10 {
                    return Err(invalid("invalid fax literal"));
                }
            }
            let white = if zeros < 6 { zeros } else { zeros - 6 };
            for _ in 0..white {
                if self.x == self.width {
                    self.begin()?;
                }
                self.put(1, false)?;
            }
            if zeros >= 6 {
                if before == (self.start, self.x) {
                    return Err(invalid("empty fax literal"));
                }
                return bits.bit();
            }
            if zeros < 5 {
                if self.x == self.width {
                    self.begin()?;
                }
                self.put(1, true)?;
            }
        }
    }

    fn line(&mut self, bits: &mut Bits<'_>, one_d: bool, jbig2: bool) -> NovaResult<()> {
        self.begin()?;
        let mut black = false;
        let mut initial = true;
        let mut empty_run = false;
        while self.x < self.width {
            let start = (self.start, self.x);
            let pos = bits.pos;
            let run = one_d && !bits.uncompressed_1d();
            if run {
                let count = bits.run(black, self.width - self.x)?;
                self.put(count, black)?;
                black = !black;
            } else {
                let mode = if one_d {
                    Mode::Uncompressed
                } else {
                    bits.mode()?
                };
                match mode {
                    Mode::Uncompressed if jbig2 => {
                        return Err(invalid("extension in JBIG2 MMR data"));
                    }
                    Mode::Uncompressed => black = self.literals(bits)?,
                    Mode::Horizontal => {
                        let first = bits.run(black, self.width - self.x)?;
                        let second = bits.run(!black, self.width - self.x - first)?;
                        if first == 0 && second == 0 {
                            return Err(invalid("empty fax horizontal pair"));
                        }
                        self.put(first, black)?;
                        self.put(second, !black)?;
                    }
                    mode => {
                        let prev = &self.data[self.start.saturating_sub(self.stride)..self.start];
                        // b1 is strictly to the right of a0, except when
                        // a0 is the imaginary white pixel before the first pel.
                        let mut b1 = self.x;
                        if !initial {
                            b1 = next_color(prev, b1, self.width, black);
                        }
                        b1 = next_color(prev, b1, self.width, !black);
                        if let Mode::Vertical(d) = mode {
                            let end = b1
                                .checked_add_signed(d)
                                .filter(|&v| v >= self.x && v <= self.width)
                                .ok_or_else(|| invalid("invalid fax vertical displacement"))?;
                            self.put(end - self.x, black)?;
                            black = !black;
                        } else {
                            let end = next_color(prev, b1, self.width, black);
                            self.put(end - self.x, black)?;
                        }
                    }
                }
            }
            // Some T.4 writers split a long run by inserting a zero
            // run of the other colour. Each pair must still advance.
            let empty = (self.start, self.x) == start;
            if bits.pos <= pos || (empty && !initial && (!run || empty_run)) {
                return Err(invalid("non-advancing fax run"));
            }
            empty_run = empty;
            initial = false;
        }
        Ok(())
    }
}

/// T.88 §6.2.6. A gray-scale plane has an EOFB and byte alignment.
/// The caller has already checked the dimensions and charged the bitmap.
pub(super) fn jbig2_mmr(
    input: &[u8],
    width: usize,
    height: usize,
    eofb: bool,
) -> NovaResult<(Vec<u8>, usize)> {
    input.len().checked_mul(8).ok_or_else(limit)?;
    let stride = width.div_ceil(8);
    let mut bits = Bits { input, pos: 0 };
    let mut raster = Raster {
        data: Vec::new(),
        width,
        stride,
        limit: stride.checked_mul(height).ok_or_else(limit)?,
        start: 0,
        x: 0,
    };
    for _ in 0..height {
        raster.line(&mut bits, false, true)?;
    }
    if eofb {
        for i in 0..24 {
            if bits.bit()? != (i % 12 == 11) {
                return Err(invalid("missing JBIG2 MMR EOFB"));
            }
        }
    }
    Ok((raster.data, bits.pos.div_ceil(8)))
}

/// Return MSB-first packed scanlines with zero-filled trailing padding bits.
pub fn decode_ccitt(input: &[u8], p: &CcittParams, max_output: usize) -> NovaResult<Vec<u8>> {
    decode(input, p, max_output, u64::MAX)
}

pub(super) fn decode(
    input: &[u8],
    p: &CcittParams,
    max_output: usize,
    pixel_limit: u64,
) -> NovaResult<Vec<u8>> {
    Ok(decode_rows(input, p, max_output, pixel_limit, false)?.data)
}

// A bounded stream may use EOF to terminate the fax. An inline prefix
// must establish its own end from Rows or a complete RTC/EOFB.
pub(super) fn decode_rows(
    input: &[u8],
    p: &CcittParams,
    max_output: usize,
    pixel_limit: u64,
    prefix: bool,
) -> NovaResult<crate::DecodedPrefix> {
    if prefix && !p.end_of_block && p.rows == 0 {
        return Err(invalid("fax prefix requires Rows or EndOfBlock"));
    }
    let width = p.columns as usize;
    if width == 0 {
        return Err(invalid("zero fax Columns"));
    }
    let stride = width.div_ceil(8);
    let allowed_rows = usize::try_from(pixel_limit / u64::from(p.columns)).unwrap_or(usize::MAX);
    let mut max = max_output.min(allowed_rows.saturating_mul(stride));
    let needed = stride
        .checked_mul(p.rows.max(1) as usize)
        .filter(|&n| n <= max)
        .ok_or_else(limit)?;
    if (prefix || !p.end_of_block) && p.rows != 0 {
        max = needed;
    }
    let len = input.len().checked_mul(8).ok_or_else(limit)?;
    let mut bits = Bits { input, pos: 0 };
    let mut raster = Raster {
        data: Vec::new(),
        width,
        stride,
        limit: max,
        start: 0,
        x: 0,
    };
    loop {
        let rows = raster.data.len() / stride;
        let complete = p.rows != 0 && rows == p.rows as usize;
        if !p.end_of_block && complete {
            break;
        }
        if p.encoded_byte_align {
            bits.pos = bits.pos.next_multiple_of(8);
        }
        let row_end = bits;
        if len - bits.pos < 8 && (bits.pos == len || input[bits.pos / 8] << (bits.pos % 8) == 0) {
            if prefix && !complete {
                return Err(invalid("unterminated fax prefix"));
            }
            if p.end_of_block && p.rows != 0 && rows < p.rows as usize {
                return Err(invalid("missing fax rows"));
            }
            break;
        }
        let eol = bits.eol();
        if eol && p.end_of_block {
            let mut probe = bits;
            let count = if p.k < 0 { 2 } else { 6 };
            // Some T.4 writers flush a shortened RTC at EOF. Consecutive
            // EOLs cannot encode a scanline. Require at least two, followed
            // only by byte padding, so a damaged interior row still fails.
            let mut seen = 1;
            while seen < count && (p.k <= 0 || probe.bit().ok() == Some(true)) && probe.eol() {
                seen += 1;
            }
            // Some T.6 encoders flush only the first EOL of EOFB and
            // zero bits from the second. Accept this only at physical EOF
            // after every declared row, never while locating inline data.
            if !prefix
                && p.k < 0
                && complete
                && seen == 1
                && len - bits.pos < 12
                && (bits.pos..len).all(|i| input[i / 8] & (0x80 >> (i % 8)) == 0)
            {
                bits.pos = len;
                break;
            }
            if seen == count
                || (!prefix
                    && p.k == 0
                    && seen >= 2
                    && rows != 0
                    && rows >= p.rows as usize
                    && len - probe.pos < 8
                    && (probe.pos == len || input[probe.pos / 8] << (probe.pos % 8) == 0))
            {
                // In mixed mode each of the six EOLs carries a 1-D tag.
                if p.k > 0 && prefix && !probe.bit()? {
                    return Err(invalid("missing fax RTC tag"));
                }
                bits = probe;
                break;
            }
        }
        if prefix && complete {
            bits = row_end;
            break;
        }
        if p.end_of_line && !eol {
            return Err(invalid("missing fax EOL"));
        }
        let one_d = p.k == 0 || (p.k > 0 && bits.bit()?);
        raster.line(&mut bits, one_d, false)?;
    }
    let mut out = raster.data;
    if !p.black_is_1 {
        for row in out.chunks_exact_mut(stride) {
            for b in &mut *row {
                *b = !*b;
            }
            row[stride - 1] &= 0xff << ((8 - width % 8) % 8);
        }
    }
    Ok(crate::DecodedPrefix {
        data: out,
        consumed: bits.pos.div_ceil(8),
    })
}

#[cfg(test)]
mod tests;
