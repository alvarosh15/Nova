//! T.88 Annex B and §7.4.3.1.7.
use super::{Limits, Reader, standard::TABLES};
use crate::{NovaResult, invalid, limit};
use std::sync::OnceLock;

pub(super) struct Bits<'a> {
    data: &'a [u8],
    used: u8,
}

impl<'a> Bits<'a> {
    pub(super) fn new(data: &'a [u8]) -> Self {
        Self { data, used: 0 }
    }

    pub(super) fn read(&mut self, n: u8) -> NovaResult<u32> {
        let mut v = 0;
        for _ in 0..n {
            let b = self
                .data
                .first()
                .ok_or_else(|| invalid("truncated JBIG2 Huffman code"))?;
            v = (v << 1) | u32::from((b >> (7 - self.used)) & 1);
            self.used += 1;
            if self.used == 8 {
                self.data = &self.data[1..];
                self.used = 0;
            }
        }
        Ok(v)
    }

    pub(super) fn block(&mut self, n: usize) -> NovaResult<&'a [u8]> {
        if self.used != 0 {
            self.data = &self.data[1..];
            self.used = 0;
        }
        let (data, rest) = self
            .data
            .split_at_checked(n)
            .ok_or_else(|| invalid("short JBIG2 block"))?;
        self.data = rest;
        Ok(data)
    }
}

pub(super) struct Table {
    counts: Vec<usize>,
    oob: bool,
    lines: Vec<(u8, i8, i64)>,
}

impl Table {
    // At each depth, the first 'count' available nodes are leaves in
    // transmission order. Keeping counts avoids a 2^prefix_length table
    // and also accommodates custom prefix lengths greater than 32.
    fn build(mut lines: Vec<(u8, i8, i64)>) -> NovaResult<Self> {
        lines.retain(|l| l.0 != 0);
        lines.sort_by_key(|l| l.0);
        let max = lines
            .last()
            .ok_or_else(|| invalid("empty JBIG2 Huffman table"))?
            .0;
        let mut counts = vec![0usize; max as usize];
        for &(len, _, _) in &lines {
            counts[len as usize - 1] += 1;
        }
        let mut free = 1usize;
        for &count in &counts {
            free = free
                .saturating_mul(2)
                .checked_sub(count)
                .ok_or_else(|| invalid("oversubscribed JBIG2 Huffman table"))?;
        }
        let oob = lines.iter().any(|line| line.1 == 33);
        Ok(Self { counts, lines, oob })
    }

    pub(super) fn standard(n: usize) -> NovaResult<&'static Self> {
        static STANDARD: OnceLock<[Option<Table>; 15]> = OnceLock::new();
        STANDARD
            .get_or_init(|| TABLES.map(|lines| Self::build(lines.to_vec()).ok()))
            .get(n.wrapping_sub(1))
            .and_then(Option::as_ref)
            .ok_or_else(|| invalid("invalid JBIG2 standard table"))
    }

    pub(super) fn has_oob(&self) -> bool {
        self.oob
    }

    pub(super) fn decode(&self, bits: &mut Bits<'_>) -> NovaResult<Option<i64>> {
        let mut skip = 0usize;
        let mut base = 0;
        for &count in &self.counts {
            skip = skip.checked_mul(2).ok_or_else(limit)? + bits.read(1)? as usize;
            if skip < count {
                let (_, range, value) = self.lines[base + skip];
                return Ok(match range {
                    33 => None,
                    -32 => Some(value - i64::from(bits.read(32)?)),
                    n => Some(value + i64::from(bits.read(n as u8)?)),
                });
            }
            skip -= count;
            base += count;
        }
        Err(invalid("invalid JBIG2 Huffman prefix"))
    }

    pub(super) fn number(&self, bits: &mut Bits<'_>) -> NovaResult<i64> {
        self.decode(bits)?
            .ok_or_else(|| invalid("unexpected JBIG2 OOB"))
    }

    pub(super) fn custom(mut r: Reader<'_>, limits: &mut Limits) -> NovaResult<Self> {
        let flags = r.byte()?;
        let p = ((flags >> 1) & 7) + 1;
        let range = ((flags >> 4) & 7) + 1;
        let low = r.signed()?;
        let high = r.signed()?;
        if low >= high || flags & 128 != 0 {
            return Err(invalid("bad JBIG2 table bounds"));
        }
        let mut bits = Bits::new(r.0);
        let mut start = low;
        let mut lines = Vec::new();
        limits.charge(2304)?;
        while start < high {
            if lines.len() >= 65536 {
                return Err(limit());
            }
            limits.charge(48)?;
            let prefix = bits.read(p)? as u8;
            let size = bits.read(range)?;
            if size > 32 {
                return Err(invalid("invalid JBIG2 Huffman range"));
            }
            lines.push((prefix, size as i8, start));
            start += 1i64 << size;
        }
        lines.push((bits.read(p)? as u8, -32, low - 1));
        lines.push((bits.read(p)? as u8, 32, high));
        if flags & 1 != 0 {
            lines.push((bits.read(p)? as u8, 33, 0));
        }
        Self::build(lines)
    }

    pub(super) fn symbol_ids(
        bits: &mut Bits<'_>,
        total: usize,
        limits: &mut Limits,
    ) -> NovaResult<Self> {
        limits.charge(total.checked_mul(48).ok_or_else(limit)?)?;
        let mut runs = Vec::new();
        for n in 0..35 {
            runs.push((bits.read(4)? as u8, 0, n));
        }
        let codes = Self::build(runs)?;
        let mut lines = Vec::new();
        let mut last = None;
        while lines.len() < total {
            let (len, repeat) = match codes.number(bits)? {
                32 => (
                    last.ok_or_else(|| invalid("missing JBIG2 code length"))?,
                    3 + bits.read(2)?,
                ),
                33 => (0, 3 + bits.read(3)?),
                34 => (0, 11 + bits.read(7)?),
                n => (n as u8, 1),
            };
            if repeat as usize > total - lines.len() {
                return Err(invalid("JBIG2 symbol ID run overflow"));
            }
            for _ in 0..repeat {
                lines.push((len, 0, lines.len() as i64));
            }
            last = Some(len);
        }
        bits.block(0)?;
        Self::build(lines)
    }
}
