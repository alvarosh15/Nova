//! Streaming RFC 1950/1951 decoder. PDF compatibility permits raw DEFLATE
//! and missing or mismatched zlib checksums. Wrapped streams can also
//! end between complete compressed symbols or blocks after emitting data.
use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, Read};
use std::sync::OnceLock;

use crate::{NovaError, NovaResult, append, invalid, limit};

pub(crate) const WINDOW: usize = 1 << 15;

struct Bits<R> {
    source: BufReader<R>,
    pending: u64,
    count: u8,
    consumed: usize,
}

impl<R: Read> Bits<R> {
    fn new(source: R) -> Self {
        Self {
            source: BufReader::new(source),
            pending: 0,
            count: 0,
            consumed: 0,
        }
    }

    // Fill by whole bytes. Bits above count are ignored and may overlap
    // the first unconsumed byte in the reader on the next refill.
    fn refill(&mut self, n: u8) -> NovaResult<()> {
        while self.count < n {
            let bytes = match self.source.fill_buf() {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                other => other?,
            };
            let take = if let Some(word) = bytes.first_chunk::<8>() {
                self.pending |= u64::from_le_bytes(*word) << self.count;
                usize::from((64 - self.count) / 8)
            } else if let Some(&byte) = bytes.first() {
                self.pending |= u64::from(byte) << self.count;
                1
            } else {
                // A short final code can be complete even at raw EOF.
                break;
            };
            self.source.consume(take);
            self.count += (take * 8) as u8;
            self.consumed = self.consumed.wrapping_add(take);
        }
        Ok(())
    }

    #[inline]
    fn skip(&mut self, n: u8) -> NovaResult<()> {
        if self.count < n {
            return Err(invalid("truncated Flate stream"));
        }
        self.pending >>= n;
        self.count -= n;
        Ok(())
    }

    #[inline]
    fn take(&mut self, n: u8) -> NovaResult<u32> {
        if self.count < n {
            self.refill(n)?;
        }
        let value = self.pending as u32 & ((1 << n) - 1);
        self.skip(n)?;
        Ok(value)
    }

    fn align(&mut self) {
        self.pending >>= self.count % 8;
        self.count -= self.count % 8;
    }

    fn position(&self) -> usize {
        self.consumed
            .wrapping_mul(8)
            .wrapping_sub(usize::from(self.count))
    }

    fn header(&mut self) -> NovaResult<bool> {
        self.refill(16)?;
        if self.count < 16 {
            return Err(invalid("truncated Flate stream"));
        }
        let header = self.pending as u16;
        let [cmf, flags] = header.to_le_bytes();
        if cmf & 15 != 8 || cmf >> 4 > 7 || !header.swap_bytes().is_multiple_of(31) {
            return Ok(false);
        }
        if flags & 32 != 0 {
            return Err(NovaError::Unsupported("zlib preset dictionary".into()));
        }
        self.skip(16)?;
        Ok(true)
    }

    fn trailer(&mut self) -> NovaResult<Option<u32>> {
        self.align();
        self.refill(32)?;
        if self.count < 32 {
            return Ok(None);
        }
        let value = (self.pending as u32).swap_bytes();
        self.skip(32)?;
        Ok(Some(value))
    }
}

// A primary entry either consumes a complete code or selects one small
// secondary table. Both tables are indexed in wire (low bit first) order.
const ROOT_BITS: u8 = 10;

// Low byte: total width (zero for a missing leaf). Next byte: extra
// bits. High half: literal, EOB, 256 + length, or distance. Subtables
// use the reserved high bit of the width byte and store their offset.
#[derive(Clone, Copy)]
struct Entry(u32);

impl Default for Entry {
    fn default() -> Self {
        Self(u32::from(Self::RESERVED) << 16)
    }
}

#[derive(Clone, Copy)]
enum Alphabet {
    Counts,
    Literal,
    Distance,
}

impl Entry {
    const SUB: u32 = 128;
    const RESERVED: u16 = u16::MAX;

    fn leaf(kind: Alphabet, symbol: u16, len: u8) -> Self {
        // RFC 1951 §3.2.5. Precompute bases once per tree.
        let (base, extra) = match (kind, symbol) {
            (Alphabet::Counts, _) | (Alphabet::Literal, 0..=256) => (symbol, 0),
            (Alphabet::Literal, 257..=264) => (symbol + 2, 0),
            (Alphabet::Literal, 265..=284) => {
                let i = symbol - 257;
                let n = i / 4 - 1;
                (259 + ((4 + i % 4) << n), n)
            }
            (Alphabet::Literal, 285) => (514, 0),
            (Alphabet::Distance, 0..=3) => (symbol + 1, 0),
            (Alphabet::Distance, 4..=29) => {
                let n = symbol / 2 - 1;
                (1 + ((2 + symbol % 2) << n), n)
            }
            _ => (Self::RESERVED, 0),
        };
        Self(u32::from(base) << 16 | u32::from(extra) << 8 | (u32::from(len) + u32::from(extra)))
    }

    fn width(self) -> u8 {
        self.0 as u8
    }
    fn extra(self) -> u8 {
        (self.0 >> 8) as u8
    }
    fn base(self) -> u16 {
        (self.0 >> 16) as u16
    }

    #[inline]
    fn read(self, bits: &mut u64, count: &mut u8) -> usize {
        let n = self.width();
        let k = self.extra();
        let extra = (*bits >> (n - k)) as usize & ((1 << k) - 1);
        *bits >>= n;
        *count -= n;
        usize::from(self.base()) + extra
    }
}

// The common match path needs both the code width (to extract extra
// bits) and total width (to advance the stream). A zero entry leaves
// subtable and reserved codes to the checked decoder.
#[derive(Clone, Copy)]
struct Distance(u64);

impl Distance {
    fn new(entry: Entry) -> Self {
        if entry.0 & Entry::SUB != 0 || entry.base() == Entry::RESERVED {
            return Self(0);
        }
        let extra = entry.extra();
        Self(
            u64::from(entry.width())
                | (u64::from(entry.width() - extra) << 8)
                | (u64::from(entry.base()) << 16)
                | (((1u64 << extra) - 1) << 32),
        )
    }
    fn value(self, bits: u64) -> usize {
        let base = (self.0 >> 16) as u16;
        let code = (self.0 >> 8) as u8;
        usize::from(base) + ((bits >> code) & (self.0 >> 32)) as usize
    }
    fn width(self) -> u8 {
        self.0 as u8
    }
}

#[derive(Default)]
struct Tree {
    table: Vec<Entry>,
    root: u8,
    pairs: Option<Box<[u32; 1 << ROOT_BITS]>>,
    distances: Vec<Distance>,
    literals: Option<Box<[u32; 1 << ROOT_BITS]>>,
}

impl Tree {
    fn build(lengths: &[u8], kind: Alphabet) -> NovaResult<Self> {
        let mut count = [0u16; 16];
        let mut depth = 0;
        for &len in lengths {
            if len > 15 {
                return Err(invalid("invalid Huffman length"));
            }
            if len != 0 {
                count[len as usize] += 1;
                depth = depth.max(len);
            }
        }
        let mut end = 0u16;
        let mut next = [0u16; 16];
        for len in 1..=usize::from(depth) {
            next[len] = end * 2;
            end = next[len] + count[len];
            if end > 1 << len {
                return Err(invalid("oversubscribed Huffman tree"));
            }
        }
        if end != 1 << depth && (matches!(kind, Alphabet::Counts) || depth != 1) {
            return Err(invalid("incomplete Huffman tree"));
        }

        let root = depth.min(ROOT_BITS);
        let size = 1 << root;
        // In a complete tree every unused primary prefix needs exactly
        // one secondary table. Reserve them together before filling leaves.
        let mut table = if depth > root {
            let used = usize::from(next[root as usize] + count[root as usize]);
            let mut table = Vec::with_capacity(size + ((size - used) << (depth - root)));
            table.resize(size, Entry::default());
            table
        } else {
            vec![Entry::default(); size]
        };
        for (symbol, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let code = &mut next[len as usize];
            let wire = usize::from(code.reverse_bits() >> (16 - len));
            *code += 1;
            let leaf = Entry::leaf(kind, symbol as u16, len);
            if len <= root {
                let extra = leaf.extra();
                let fold = extra != 0 && len + extra <= root;
                for (suffix, slot) in table[wire..size].iter_mut().step_by(1 << len).enumerate() {
                    *slot = if fold {
                        let value = u32::from(leaf.base()) + (suffix as u32 & ((1 << extra) - 1));
                        Entry(value << 16 | u32::from(len + extra))
                    } else {
                        leaf
                    };
                }
            } else {
                let index = wire & (size - 1);
                // At most 288 symbols, at most 32 entries per subtable.
                let width = depth - root;
                if table[index].width() == 0 {
                    table[index] =
                        Entry((table.len() as u32) << 16 | u32::from(width) << 8 | Entry::SUB);
                    table.resize(table.len() + (1 << width), Entry::default());
                }
                let base = usize::from(table[index].base());
                let sub = &mut table[base..base + (1 << width)];
                for slot in sub[wire >> root..].iter_mut().step_by(1 << (len - root)) {
                    *slot = leaf;
                }
            }
        }
        Ok(Self {
            table,
            root,
            distances: Vec::new(),
            literals: None,
            pairs: None,
        })
    }

    // Literal-heavy and run-length streams have very short frequent codes.
    // Pack up to three complete literals per index. The low nibbles give
    // bits consumed and bytes produced. Zero takes the checked path.
    fn prepare_literals(&mut self) {
        // Longer codes never fit in pairs, so leave those trees on
        // the ordinary four-literal path.
        if !self
            .table
            .iter()
            .any(|e| e.base() < 256 && e.width() <= ROOT_BITS / 2)
        {
            return;
        }
        let mut words = Box::new([0u32; 1 << ROOT_BITS]);
        let mask = (1usize << self.root) - 1;
        for (i, word) in words.iter_mut().enumerate() {
            let mut used = 0;
            for k in 0..3 {
                let e = self.table[(i >> used) & mask];
                if e.base() >= 256 || used + e.width() > ROOT_BITS {
                    break;
                }
                used += e.width();
                *word = (*word & !255)
                    | ((e.base() as u32) << (8 + 8 * k))
                    | u32::from(used)
                    | ((k + 1) << 4);
            }
        }
        self.literals = Some(words);
    }

    // Pack two literals or an optional literal and a short length into a single
    // lookup. Both complete codes (including folded length extra bits)
    // must fit in the primary index. Zero falls back to the full decoder.
    // Low byte: bit count. Next byte: six bits of match length above
    // two bits of literal count. High half: up to two literal bytes.
    fn prepare_pairs(&mut self) {
        // For shallow trees repeat the root in the unused high bits.
        // Those bits can still be part of the second symbol.
        let mask = (1usize << self.root) - 1;
        let mut pairs = Box::new([0u32; 1 << ROOT_BITS]);
        for (i, pair) in pairs.iter_mut().enumerate() {
            let mut e = self.table[i & mask];
            let mut width = 0;
            let mut prefix = 0;
            if e.base() < 256 {
                width = e.width();
                prefix = (u32::from(e.base()) << 16) | 256;
                *pair = prefix | u32::from(width);
                e = self.table[(i >> width) & mask];
                if e.base() < 256 && e.width() + width <= ROOT_BITS {
                    *pair =
                        (u32::from(e.base()) << 24) | (prefix + 256) | u32::from(e.width() + width);
                    continue;
                }
            }
            if (259..=288).contains(&e.base()) && e.extra() == 0 && e.width() + width <= ROOT_BITS {
                *pair = prefix | ((u32::from(e.base()) - 256) << 10) | u32::from(e.width() + width);
            }
        }
        self.pairs = Some(pairs);
    }

    #[inline]
    fn resolve(&self, e: Entry, bits: u64) -> Entry {
        if e.0 & Entry::SUB == 0 {
            return e;
        }
        let sub = (bits >> self.root) as usize & ((1 << e.extra()) - 1);
        self.table[usize::from(e.base()) + sub]
    }

    #[inline]
    fn symbol(&self, bits: &mut Bits<impl Read>) -> NovaResult<u16> {
        if bits.count < self.root && bits.source.buffer().len() >= 2 {
            bits.refill(self.root)?;
        }
        loop {
            let index = bits.pending as usize & ((1 << self.root) - 1);
            let entry = *self
                .table
                .get(index)
                .ok_or_else(|| invalid("missing Huffman code"))?;
            let entry = self.resolve(entry, bits.pending);
            if entry.width() == 0 {
                return Err(invalid("invalid Huffman code"));
            }
            // Short codes occupy every suffix of their prefix. A partial
            // lookup is therefore conclusive once the leaf length fits.
            // Avoid a read past a complete raw EOB on a live input stream.
            let code_bits = entry.width() - entry.extra();
            if code_bits <= bits.count {
                bits.skip(code_bits)?;
                if entry.base() == Entry::RESERVED {
                    return Err(invalid("reserved DEFLATE code"));
                }
                return Ok(entry.base() + bits.take(entry.extra())? as u16);
            }
            let need = bits.count + 1;
            bits.refill(need)?;
            if bits.count < need {
                return Err(invalid("truncated Flate stream"));
            }
        }
    }
}

struct Trees {
    literal: Tree,
    distance: Tree,
}

impl Trees {
    fn prepare_matches(&mut self) {
        self.literal.prepare_pairs();
        self.distance.distances = self
            .distance
            .table
            .iter()
            .take(1 << self.distance.root)
            .copied()
            .map(Distance::new)
            .collect();
    }

    // Decode complete tokens using only buffered input. One word supplies
    // >=57 bits: enough for a maximum match (15+5+15+13) or four literals.
    // Leave EOB, invalid codes, unverified history and short tails untouched
    // for the checked streaming path. No speculative I/O or output overrun.
    #[inline(never)]
    fn batch<T: Copy + From<u8>, const LITERALS: bool>(
        &self,
        source: &mut Bits<impl Read>,
        buf: &mut [T],
        history: &[T],
        prior: (usize, usize),
        written: &mut usize,
    ) -> usize {
        let (produced, seeded) = prior;
        let mut required = 0;
        let mut input = source.source.buffer();
        let mut bits = source.pending;
        let mut count = source.count;
        let mut pos = *written;
        let lmask = (1usize << self.literal.root) - 1;
        let dmask = (1usize << self.distance.root) - 1;
        // A primary pair needs at most two primary indices and thirteen
        // distance extra bits. Refill for a full 48-bit match only when
        // leaving this fast path, so each load supplies more fresh bytes.
        let threshold = if !LITERALS && self.literal.pairs.is_some() {
            2 * ROOT_BITS + 13
        } else {
            48
        };
        let mut refill = |bits: &mut u64, count: &mut u8| {
            let Some(word) = input.first_chunk::<8>() else {
                return false;
            };
            *bits |= u64::from_le_bytes(*word) << *count;
            let take = (64 - *count) / 8;
            *count += 8 * take;
            input = &input[usize::from(take)..];
            true
        };
        while pos <= buf.len() - 258 {
            if count < threshold && !refill(&mut bits, &mut count) {
                break;
            }
            if LITERALS && let Some(words) = &self.literal.literals {
                let mut word = words[bits as usize & ((1 << ROOT_BITS) - 1)];
                if word != 0 {
                    for _ in 0..4 {
                        let width = word as u8 & 15;
                        buf[pos] = T::from((word >> 8) as u8);
                        buf[pos + 1] = T::from((word >> 16) as u8);
                        buf[pos + 2] = T::from((word >> 24) as u8);
                        pos += usize::from(word as u8 >> 4);
                        bits >>= width;
                        count -= width;
                        word = words[bits as usize & ((1 << ROOT_BITS) - 1)];
                        if word == 0 {
                            break;
                        }
                    }
                    continue;
                }
            }
            if !LITERALS && let Some(pairs) = &self.literal.pairs {
                let pair = pairs[bits as usize & ((1 << ROOT_BITS) - 1)];
                let next = bits >> (pair as u8);
                let len = ((pair >> 10) & 63) as usize;
                if len != 0 {
                    let Some(&d) = self.distance.distances.get(next as usize & dmask) else {
                        break;
                    };
                    let at = pos + ((pair >> 8) & 1) as usize;
                    let dist = d.value(next);
                    // Commit neither symbol until the full source prefix is
                    // available. A zero distance needs the checked decoder.
                    if dist >= len && dist <= at {
                        buf[pos] = T::from((pair >> 16) as u8);
                        buf.copy_within(at - dist..at - dist + 32, at);
                    } else {
                        let need = dist.saturating_sub(at).saturating_sub(produced);
                        if dist == 0 || need > seeded {
                            break;
                        }
                        required = required.max(need);
                        buf[pos] = T::from((pair >> 16) as u8);
                        copy_match(buf, at, len, dist, history, produced);
                    }
                    pos = at + len;
                    bits = next >> d.width();
                    count -= pair as u8 + d.width();
                    continue;
                } else if pair != 0 {
                    buf[pos] = T::from((pair >> 16) as u8);
                    buf[pos + 1] = T::from((pair >> 24) as u8);
                    pos += ((pair >> 8) & 3) as usize;
                    bits = next;
                    count -= pair as u8;
                    continue;
                }
            }
            if count < 48 && !refill(&mut bits, &mut count) {
                break;
            }
            // Subtables only exist at full root width, so their offsets
            // are >= 1024. Only a literal has a high half below 256.
            let entry = self.literal.table[bits as usize & lmask];
            if entry.0 < (256 << 16) {
                buf[pos] = T::from(entry.base() as u8);
                bits >>= entry.width();
                count -= entry.width();
                pos += 1;
                for _ in 0..3 {
                    let e = self.literal.table[bits as usize & lmask];
                    if e.0 >= (256 << 16) {
                        break;
                    }
                    buf[pos] = T::from(e.base() as u8);
                    bits >>= e.width();
                    count -= e.width();
                    pos += 1;
                }
                continue;
            }
            let e = self.literal.resolve(entry, bits);
            if e.base() < 256 {
                buf[pos] = T::from(e.base() as u8);
                bits >>= e.width();
                count -= e.width();
                pos += 1;
                continue;
            }
            if e.base() == 256 || e.base() == Entry::RESERVED {
                break;
            }
            let mut next = bits;
            let mut left = count;
            let len = if e.extra() == 0 {
                // Short lengths and those folded into the primary table
                // already have their full value.
                next >>= e.width();
                left -= e.width();
                usize::from(e.base()) - 256
            } else {
                e.read(&mut next, &mut left) - 256
            };
            let Some(&d) = self.distance.table.get(next as usize & dmask) else {
                break;
            };
            let d = self.distance.resolve(d, next);
            if d.base() == Entry::RESERVED {
                break;
            }
            let dist = d.read(&mut next, &mut left);
            if len <= 32 && dist >= len && dist <= pos {
                // A fixed-width copy avoids a call for short matches. Only
                // the first len bytes become part of the decoded prefix.
                buf.copy_within(pos - dist..pos - dist + 32, pos);
            } else if dist > pos {
                let need = (dist - pos).saturating_sub(produced);
                if need > seeded {
                    break;
                }
                required = required.max(need);
                copy_match(buf, pos, len, dist, history, produced);
            } else {
                copy_local(buf, pos, len, dist);
            }
            bits = next;
            count = left;
            pos += len;
        }
        let used = source.source.buffer().len() - input.len();
        source.source.consume(used);
        source.consumed = source.consumed.wrapping_add(used);
        source.pending = bits;
        source.count = count;
        *written = pos;
        required
    }

    fn dynamic(bits: &mut Bits<impl Read>) -> NovaResult<Self> {
        let lit = 257 + bits.take(5)? as usize;
        let dist = 1 + bits.take(5)? as usize;
        let codes = 4 + bits.take(4)? as usize;
        if lit > 286 {
            return Err(invalid("invalid HLIT"));
        }
        // Code-length alphabet transmission order, RFC 1951 §3.2.7.
        let order = [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ];
        let mut alphabet = [0; 19];
        for &i in &order[..codes] {
            alphabet[i] = bits.take(3)? as u8;
        }
        let lengths_tree = Tree::build(&alphabet, Alphabet::Counts)?;
        let mut lengths = Vec::with_capacity(lit + dist);
        while lengths.len() < lit + dist {
            let (len, repeat) = match lengths_tree.symbol(bits)? {
                n @ 0..=15 => (n as u8, 1),
                16 => (
                    *lengths
                        .last()
                        .ok_or_else(|| invalid("missing prior code length"))?,
                    3 + bits.take(2)?,
                ),
                17 => (0, 3 + bits.take(3)?),
                18 => (0, 11 + bits.take(7)?),
                _ => return Err(invalid("invalid code length symbol")),
            };
            let end = lengths.len() + repeat as usize;
            if end > lit + dist {
                return Err(invalid("Huffman length repeat overrun"));
            }
            lengths.resize(end, len);
        }
        if lengths[256] == 0 {
            return Err(invalid("missing end-of-block code"));
        }
        let distance = if lengths[lit..] == [0] {
            Tree::default() // Literal-only block. Any match will fail.
        } else {
            Tree::build(&lengths[lit..], Alphabet::Distance)?
        };
        Ok(Self {
            literal: Tree::build(&lengths[..lit], Alphabet::Literal)?,
            distance,
        })
    }
}

// Fixed canonical code lengths, RFC 1951 §3.2.6.
fn fixed() -> &'static Trees {
    static TABLES: OnceLock<Trees> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut lengths = [8; 288];
        lengths[144..256].fill(9);
        lengths[256..280].fill(7);
        let mut trees = Trees {
            literal: Tree::build(&lengths, Alphabet::Literal).expect("complete fixed literal tree"),
            distance: Tree::build(&[5; 32], Alphabet::Distance)
                .expect("complete fixed distance tree"),
        };
        trees.prepare_matches();
        trees
    })
}

// A fixed block has no distinctive header. Starting inside one, a run
// of valid fixed tokens may converge on the true code alignment. Walk
// just the widths, without expanding matches or trusting the guess.
// As for dynamic blocks, the previous segment must confirm the bit.
pub(crate) fn predict_fixed(input: &[u8]) -> Option<usize> {
    let table = &fixed().literal.table;
    let mut bit = 0;
    let mut start = 0;
    while let Some(bytes) = input.get(bit / 8..).and_then(|b| b.first_chunk::<4>()) {
        let bits = u32::from_le_bytes(*bytes) >> (bit % 8);
        let entry = table[bits as usize & 511];
        let width = entry.width();
        bit += usize::from(width);
        match entry.base() {
            0..=255 => {}
            256 => {
                if bit - start >= 1024 && (bits >> width) & 7 == 2 {
                    return Some(bit);
                }
                start = bit;
            }
            Entry::RESERVED => start = bit,
            _ => {
                let d = ((bits >> width) as u8).reverse_bits() >> 3;
                bit += 5 + usize::from((d / 2).saturating_sub(1));
                if d >= 30 {
                    start = bit;
                }
            }
        }
    }
    None
}

enum Block {
    Header,
    Stored(usize),
    Fixed,
    Dynamic(Trees),
    Paused,
    Done,
}

// The same block machine drives Read, the speculative u16 history pass
// and direct decoding into disjoint u8 output slices.
pub(crate) struct Deflate<R> {
    bits: Bits<R>,
    block: Block,
    last: bool,
    wrapped: bool,
    allow_eof: bool,
    distance: usize,
    remaining: usize,
    stop_bit: usize,
    seeded: usize,
    required_history: usize,
}

impl<'a> Deflate<&'a [u8]> {
    pub(crate) fn wrapper(input: &'a [u8]) -> NovaResult<bool> {
        Bits::new(input).header()
    }

    pub(crate) fn segment(
        input: &'a [u8],
        start: usize,
        stop_bit: usize,
        seeded: usize,
    ) -> NovaResult<Self> {
        let mut decoder = Self::new(
            input
                .get(start / 8..)
                .ok_or_else(|| invalid("invalid segment"))?,
        );
        decoder.bits.consumed = start / 8;
        decoder.bits.take((start % 8) as u8)?;
        decoder.stop_bit = stop_bit;
        decoder.seeded = seeded;
        Ok(decoder)
    }

    pub(crate) fn valid_dynamic_header(input: &'a [u8], start: usize) -> bool {
        Self::segment(input, start + 3, usize::MAX, 0)
            .and_then(|mut d| Trees::dynamic(&mut d.bits))
            .is_ok()
    }

    pub(crate) fn boundary(&self) -> (usize, bool, usize) {
        (self.bits.position(), self.last, self.required_history)
    }

    pub(crate) fn trailer(&mut self) -> NovaResult<Option<u32>> {
        self.bits.trailer()
    }
}

// BufReader bypasses its own storage for large reads into a byte output.
// The symbolic decoder widens buffered bytes without a temporary allocation.
pub(crate) trait Sample: Copy + From<u8> {
    fn stored(source: &mut BufReader<impl Read>, out: &mut [Self]) -> io::Result<usize>;
}

impl Sample for u8 {
    fn stored(source: &mut BufReader<impl Read>, out: &mut [Self]) -> io::Result<usize> {
        source.read(out)
    }
}

impl Sample for u16 {
    fn stored(source: &mut BufReader<impl Read>, out: &mut [Self]) -> io::Result<usize> {
        let input = source.fill_buf()?;
        let n = input.len().min(out.len());
        for (dst, &byte) in out[..n].iter_mut().zip(input) {
            *dst = u16::from(byte);
        }
        source.consume(n);
        Ok(n)
    }
}

impl<R: Read> Deflate<R> {
    fn new(source: R) -> Self {
        Self {
            bits: Bits::new(source),
            block: Block::Header,
            last: false,
            wrapped: false,
            allow_eof: true,
            distance: 0,
            remaining: 0,
            stop_bit: usize::MAX,
            seeded: 0,
            required_history: 0,
        }
    }

    pub(crate) fn begin_block(&mut self) -> NovaResult<()> {
        if self.last || (self.stop_bit != usize::MAX && self.bits.position() >= self.stop_bit) {
            self.block = if self.last {
                Block::Done
            } else {
                Block::Paused
            };
            return Ok(());
        }
        self.last = self.bits.take(1)? != 0;
        self.block = match self.bits.take(2)? {
            0 => {
                self.bits.align();
                let len = self.bits.take(16)?;
                if len ^ self.bits.take(16)? != 0xffff {
                    return Err(invalid("invalid stored block length"));
                }
                Block::Stored(len as usize)
            }
            1 => Block::Fixed,
            2 => {
                let mut trees = Trees::dynamic(&mut self.bits)?;
                if trees.distance.root <= 1 {
                    trees.literal.prepare_literals();
                } else {
                    trees.prepare_matches();
                }
                Block::Dynamic(trees)
            }
            _ => return Err(invalid("reserved DEFLATE block type")),
        };
        Ok(())
    }

    pub(crate) fn done(&self) -> bool {
        matches!(self.block, Block::Done | Block::Paused)
    }

    // 'written' also reports a valid prefix on error (Read contract).
    pub(crate) fn pump<T: Sample>(
        &mut self,
        buf: &mut [T],
        history: &[T],
        produced: usize,
        written: &mut usize,
    ) -> NovaResult<()> {
        while *written < buf.len() {
            if self.remaining != 0 {
                let n = self.remaining.min(buf.len() - *written);
                copy_match(buf, *written, n, self.distance, history, produced);
                *written += n;
                self.remaining -= n;
                continue;
            }
            // Some PDF writers stop at a sync flush or omit the end code.
            // Only recover at an exact byte boundary between symbols. Never
            // accept a short stored payload, partial match or malformed tree.
            if self.bits.count == 0
                && self.wrapped
                && self.allow_eof
                && (produced != 0 || *written != 0)
                && self.bits.source.buffer().is_empty()
                && matches!(self.block, Block::Fixed | Block::Dynamic(_) | Block::Header)
            {
                self.bits.refill(1)?;
                if self.bits.count == 0 {
                    self.block = Block::Done;
                    self.wrapped = false; // no trailer
                    break;
                }
            }
            let trees = match &mut self.block {
                Block::Done | Block::Paused => break,
                Block::Header => {
                    self.begin_block()?;
                    continue;
                }
                Block::Stored(0) => {
                    self.block = Block::Header;
                    continue;
                }
                Block::Stored(left) => {
                    if self.bits.count != 0 {
                        buf[*written] = T::from(self.bits.take(8)? as u8);
                        *written += 1;
                        *left -= 1;
                    } else {
                        // A partial byte above count still belongs to the
                        // reader. The direct copy consumes it here.
                        self.bits.pending = 0;
                        let n = (*left).min(buf.len() - *written);
                        let n = match T::stored(&mut self.bits.source, &mut buf[*written..][..n]) {
                            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                            Ok(0) => return Err(invalid("truncated Flate stream")),
                            other => other?,
                        };
                        self.bits.consumed = self.bits.consumed.wrapping_add(n);
                        *written += n;
                        *left -= n;
                    }
                    continue;
                }
                Block::Fixed => fixed(),
                Block::Dynamic(trees) => trees,
            };
            if buf.len() - *written >= 258 && self.bits.source.buffer().len() >= 8 {
                let before = *written;
                let required = if trees.literal.literals.is_some() {
                    trees.batch::<T, true>(
                        &mut self.bits,
                        buf,
                        history,
                        (produced, self.seeded),
                        written,
                    )
                } else {
                    trees.batch::<T, false>(
                        &mut self.bits,
                        buf,
                        history,
                        (produced, self.seeded),
                        written,
                    )
                };
                self.required_history = self.required_history.max(required);
                if *written != before {
                    continue;
                }
            }
            match trees.literal.symbol(&mut self.bits)? {
                code @ 0..=255 => {
                    buf[*written] = T::from(code as u8);
                    *written += 1;
                }
                256 => self.block = Block::Header,
                code => {
                    self.remaining = usize::from(code - 256);
                    let symbol = trees.distance.symbol(&mut self.bits)?;
                    self.distance = usize::from(symbol);
                    let prior = self.distance.saturating_sub(produced + *written);
                    self.required_history = self.required_history.max(prior);
                    if self.distance > history.len() || prior > self.seeded {
                        return Err(invalid("invalid DEFLATE back-reference"));
                    }
                }
            }
        }
        Ok(())
    }
}

// Read only the portion before this buffer from the circular history.
// A match can then double its own decoded prefix until the run is full.
#[inline]
fn copy_match<T: Copy>(
    buf: &mut [T],
    mut pos: usize,
    len: usize,
    dist: usize,
    history: &[T],
    produced: usize,
) {
    let end = pos + len;
    if dist > pos {
        let n = (dist - pos).min(len);
        let at = produced.wrapping_sub(dist - pos) & (history.len() - 1);
        let head = n.min(history.len() - at);
        buf[pos..pos + head].copy_from_slice(&history[at..at + head]);
        buf[pos + head..pos + n].copy_from_slice(&history[..n - head]);
        pos += n;
        if pos == end {
            return;
        }
    }
    copy_local(buf, pos, end - pos, dist);
}

#[inline]
fn copy_local<T: Copy>(buf: &mut [T], mut pos: usize, len: usize, dist: usize) {
    let end = pos + len;
    let from = pos - dist;
    if dist >= len {
        let (prior, out) = buf.split_at_mut(pos);
        out[..len].copy_from_slice(&prior[from..from + len]);
        return;
    }
    if dist == 1 {
        let value = buf[from];
        buf[pos..end].fill(value);
        return;
    }
    while pos < end {
        let n = (pos - from).min(end - pos);
        buf.copy_within(from..from + n, pos);
        pos += n;
    }
}

pub(crate) fn remember<T: Copy>(history: &mut [T], mut data: &[T], total: usize) {
    let size = history.len();
    if data.len() > size {
        data = &data[data.len() - size..];
    }
    let start = (total - data.len()) & (size - 1);
    let head = data.len().min(size - start);
    history[start..start + head].copy_from_slice(&data[..head]);
    history[..data.len() - head].copy_from_slice(&data[head..]);
}

const MOD: u32 = 65521;

pub(crate) struct Adler {
    a: u32,
    b: u32,
}

impl Adler {
    pub(crate) fn new() -> Self {
        Self { a: 1, b: 0 }
    }

    pub(crate) fn update(&mut self, data: &[u8]) {
        // With 5552 bytes of 0xff and a,b initially < MOD both sums fit u32.
        for part in data.chunks(5552) {
            // For a group of 16 bytes, each byte contributes to B for
            // the rest of that group and 16 times per subsequent group.
            // Independent lanes let the compiler vectorize the recurrence.
            let (groups, tail) = part.as_chunks::<16>();
            if !groups.is_empty() {
                let mut sums = [0u32; 16];
                let mut previous = [0u32; 16];
                for bytes in groups {
                    for i in 0..16 {
                        previous[i] += sums[i];
                        sums[i] += u32::from(bytes[i]);
                    }
                }
                self.b += self.a * (16 * groups.len() as u32);
                for i in 0..16 {
                    self.a += sums[i];
                    self.b += 16 * previous[i] + (16 - i as u32) * sums[i];
                }
            }
            for &byte in tail {
                self.a += u32::from(byte);
                self.b += self.a;
            }
            self.a %= MOD;
            self.b %= MOD;
        }
    }

    pub(crate) fn combine(&mut self, next: Self, len: usize) {
        let delta = (self.a + MOD - 1) % MOD;
        self.b = (self.b + next.b + delta * (len % MOD as usize) as u32) % MOD;
        self.a = (delta + next.a) % MOD;
    }

    pub(crate) fn value(&self) -> u32 {
        self.b << 16 | self.a
    }
}

/// A bounded streaming decoder. Read through EOF to check for errors
/// and consume any zlib trailer. The decoder buffers compressed input.
pub struct FlateDecoder<R: Read> {
    decoder: Deflate<R>,
    window: Vec<u8>,
    produced: usize,
    max_output: usize,
    adler: Option<Adler>,
    checksum: Option<bool>,
    error: Option<NovaError>,
}

impl<R: Read> FlateDecoder<R> {
    pub fn new(source: R, max_output: usize) -> Self {
        Self {
            decoder: Deflate::new(source),
            window: Vec::new(),
            produced: 0,
            max_output,
            adler: Some(Adler::new()),
            checksum: None,
            error: None,
        }
    }

    // Resume at a verified block boundary. History is in chronological
    // order and the source starts at the byte containing the next header.
    pub(crate) fn resume(
        source: R,
        max_output: usize,
        produced: usize,
        mut history: Vec<u8>,
        wrapped: bool,
        skip: u8,
    ) -> Self {
        let mut reader = Self::new(source, max_output);
        reader.produced = produced;
        // A resumed decoder consumes the trailer for EOF/error parity.
        // Its suffix checksum alone cannot verify the whole stream.
        reader.adler = None;
        history.rotate_right(produced % WINDOW);
        reader.window = history;
        reader.decoder.wrapped = wrapped;
        if let Err(e) = reader.decoder.bits.take(skip) {
            reader.decoder.block = Block::Done;
            reader.error = Some(e);
        }
        reader
    }

    /// Stop at the first block boundary after this many additional input
    /// bytes. Only the parallel reader uses this to skip an oversized job.
    pub(crate) fn stop_after(&mut self, bytes: usize) {
        self.decoder.stop_bit = self.decoder.bits.position() + bytes * 8;
    }

    pub(crate) fn paused(&self) -> bool {
        matches!(self.decoder.block, Block::Paused)
    }

    pub(crate) fn wrapped(&self) -> bool {
        self.decoder.wrapped
    }

    /// None for raw DEFLATE or when no complete trailer has been read.
    pub fn checksum_valid(&self) -> Option<bool> {
        self.checksum
    }

    fn advance(&mut self, buf: &mut [u8], written: &mut usize) -> NovaResult<()> {
        if self.window.is_empty() {
            self.decoder.wrapped = self.decoder.bits.header()?;
            // Some encoders understate CINFO. Keep the RFC 1951 maximum,
            // still rejecting any match before the start of actual output.
            self.window.resize(WINDOW, 0);
        }
        let n = buf.len().min(self.max_output - self.produced);
        self.decoder
            .pump(&mut buf[..n], &self.window, self.produced, written)?;
        self.produced += *written;
        remember(&mut self.window, &buf[..*written], self.produced);
        if self.decoder.wrapped
            && let Some(adler) = &mut self.adler
        {
            adler.update(&buf[..*written]);
        }
        if n == 0 {
            // At the cap, allow empty blocks and EOB but no further data.
            let mut probe = 0;
            self.decoder
                .pump(&mut [0u8], &self.window, self.produced, &mut probe)?;
            if probe != 0 {
                return Err(limit());
            }
        }
        if self.decoder.done() && self.decoder.wrapped && self.decoder.last {
            self.checksum = self
                .decoder
                .bits
                .trailer()?
                .zip(self.adler.as_ref())
                .map(|(value, adler)| value == adler.value());
        }
        Ok(())
    }

    pub(crate) fn read_chunk(&mut self, buf: &mut [u8]) -> NovaResult<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        if self.decoder.done() {
            return Ok(0);
        }
        let mut written = 0;
        if let Err(error) = self.advance(buf, &mut written) {
            // Return any valid prefix first and never resume a broken symbol.
            self.decoder.block = Block::Done;
            if written == 0 {
                return Err(error);
            }
            self.error = Some(error);
        }
        Ok(written)
    }
}

impl<R: Read> FlateDecoder<io::Chain<VecDeque<u8>, R>> {
    /// Undo both levels of prefetch, preserving the unconsumed portion of
    /// the first byte in wire order. The bits below skip are never read.
    pub(crate) fn into_paused(mut self) -> (VecDeque<u8>, R, Vec<u8>, usize, usize) {
        debug_assert!(self.paused());
        self.window.rotate_left(self.produced % WINDOW);
        let bits = self.decoder.bits;
        let skip = bits.position() % 8;
        let count = usize::from(bits.count).div_ceil(8);
        let prefix = (bits.pending << skip).to_le_bytes();
        let reader = bits.source;
        let buffered = reader.buffer().to_vec();
        let (mut replay, source) = reader.into_inner().into_inner();
        for &byte in prefix[..count].iter().chain(&buffered).rev() {
            replay.push_front(byte);
        }
        (replay, source, self.window, self.produced, skip)
    }
}

impl<R: Read> Read for FlateDecoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_chunk(buf).map_err(|err| match err {
            NovaError::Io(e) => e,
            other => io::Error::new(io::ErrorKind::InvalidData, other),
        })
    }
}

pub(crate) fn sequential(input: &[u8], max_output: usize) -> NovaResult<Vec<u8>> {
    Ok(decode_bytes::<true>(input, max_output, false)?.data)
}

// For boundary checks discard each chunk after updating history and
// Adler-32. No output-sized allocation is needed to locate the next token.
pub(super) fn decode_bytes<const COLLECT: bool>(
    input: &[u8],
    max_output: usize,
    prefix: bool,
) -> NovaResult<crate::DecodedPrefix> {
    let mut decoder = FlateDecoder::new(input, max_output);
    // Compatibility recovery at EOF cannot prove a prefix boundary.
    decoder.decoder.allow_eof = !prefix;
    let mut out = Vec::new();
    let mut chunk = [0; 32768];
    loop {
        let n = decoder.read_chunk(&mut chunk)?;
        if n == 0 {
            // The bit reader and BufReader both prefetch. Count only
            // whole bytes touched by the final symbol and its padding.
            let bits = &decoder.decoder.bits;
            let mut consumed = bits.consumed - usize::from(bits.count / 8);
            // PDF producers sometimes omit the wrapper checksum. In
            // that case the four bytes read as Adler belong to the PDF.
            if decoder.checksum_valid() == Some(false) {
                consumed -= 4;
            }
            return Ok(crate::DecodedPrefix {
                data: out,
                consumed,
            });
        }
        if COLLECT {
            append(&mut out, &chunk[..n], max_output)?;
        }
    }
}

pub fn decode_flate(input: &[u8], max_output: usize) -> NovaResult<Vec<u8>> {
    crate::flate_par::decode_flate_parallel(input, max_output)
}

#[test]
fn primary_distances_match_checked_codes() {
    // All RFC 1951 distance codes at both extremes of the extra field.
    for width in 1..=ROOT_BITS {
        for symbol in 0..30 {
            let entry = Entry::leaf(Alphabet::Distance, symbol, width);
            let d = Distance::new(entry);
            for bits in [0, u64::MAX, 0x5555_aaaa] {
                let (mut input, mut count) = (bits, 64);
                assert_eq!(d.value(bits), entry.read(&mut input, &mut count));
                assert_eq!(d.width(), 64 - count);
            }
        }
    }
    for entry in [
        Entry::default(),
        Entry(Entry::SUB),
        Entry::leaf(Alphabet::Distance, 30, 5),
    ] {
        let d = Distance::new(entry);
        assert_eq!((d.value(u64::MAX), d.width()), (0, 0));
    }
}

#[cfg(test)]
mod pair_tests {
    use super::*;

    #[test]
    fn shallow_root_pairs_use_the_next_codes_bits() {
        let mut lengths = [0; 258];
        // One-bit literal, two-bit EOB and length three.
        lengths[65] = 1;
        lengths[256] = 2;
        lengths[257] = 2;
        let mut tree = Tree::build(&lengths, Alphabet::Literal).unwrap();
        tree.prepare_pairs();
        let pairs = tree.pairs.unwrap();
        for (i, &pair) in pairs.iter().enumerate() {
            let expected = match i & 7 {
                0 | 4 => (65 << 24) | (65 << 16) | 512 | 2,
                2 => (65 << 16) | 256 | 1,
                1 | 5 => 0,
                3 | 7 => (3 << 10) | 2,
                6 => (3 << 10) | (65 << 16) | 256 | 3,
                _ => unreachable!(),
            };
            assert_eq!(pair, expected);
        }
    }
}
