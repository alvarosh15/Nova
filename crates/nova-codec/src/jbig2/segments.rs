//! T.88 §7.2, Annex D. Index borrowed payloads before resolving references.
use super::{Limits, Reader};
use crate::{NovaResult, invalid, limit};

pub(super) struct Segment<'a> {
    pub number: u32,
    pub kind: u8,
    pub page: u32,
    pub refs: Vec<u32>,
    length: u32,
    pub data: &'a [u8],
    pub rows: Option<u32>,
}

impl<'a> Segment<'a> {
    fn header(r: &mut Reader<'a>, limits: &mut Limits) -> NovaResult<Self> {
        limits.charge(384)?;
        let number = r.word()?;
        let flags = r.byte()?;
        let first = r.byte()?;
        let n = match first >> 5 {
            7 => {
                let n = (usize::from(first & 31) << 24)
                    | (usize::from(r.byte()?) << 16)
                    | (usize::from(r.byte()?) << 8)
                    | usize::from(r.byte()?);
                if n > 65536 {
                    return Err(limit());
                }
                r.take((n + 1).div_ceil(8))?;
                n
            }
            5 | 6 => return Err(invalid("invalid JBIG2 reference count")),
            n => usize::from(n),
        };
        limits.references = limits.references.checked_sub(n).ok_or_else(limit)?;
        limits.charge(n * 24)?;
        let mut refs = Vec::new();
        for _ in 0..n {
            let id = match number {
                0..=256 => u32::from(r.byte()?),
                257..=65536 => u32::from(r.short()?),
                _ => r.word()?,
            };
            // Strictly decreasing edges are a topological ordering. No
            // recursion or graph walk is needed, even for long chains.
            if id >= number {
                return Err(invalid("cyclic or forward JBIG2 reference"));
            }
            refs.push(id);
        }
        let page = if flags & 64 != 0 {
            r.word()?
        } else {
            u32::from(r.byte()?)
        };
        let length = r.word()?;
        Ok(Self {
            number,
            kind: flags & 63,
            page,
            refs,
            length,
            data: &[],
            rows: None,
        })
    }

    fn payload(&mut self, r: &mut Reader<'a>, limits: &Limits) -> NovaResult<()> {
        if self.length != u32::MAX {
            let len = self.length as usize;
            if matches!(
                self.kind,
                4 | 6 | 7 | 20 | 22 | 23 | 36 | 38 | 39 | 40 | 42 | 43 | 48
            ) {
                let mut probe = Reader(&r.0[..len.min(r.0.len())]);
                if self.kind == 48 {
                    probe.page_size(limits)?;
                } else {
                    probe.size(limits)?;
                }
            }
            self.data = r.take(len)?;
            return Ok(());
        }
        if !matches!(self.kind, 38 | 39) {
            return Err(invalid("invalid unknown JBIG2 length"));
        }
        let mut probe = Reader(r.0);
        probe.width(limits)?;
        let height = probe.word()?;
        probe.take(9)?;
        let flags = probe.byte()?;
        let mmr = flags & 1 != 0;
        if !mmr {
            probe.take(if flags & 6 == 0 { 8 } else { 2 })?;
        }
        let marker = if mmr { [0, 0] } else { [255, 172] };
        let pos = probe
            .0
            .windows(2)
            .position(|w| w == marker)
            .ok_or_else(|| invalid("missing JBIG2 end marker"))?;
        let len = r.0.len() - probe.0.len() + pos;
        let bytes = r.take(len + 2)?;
        self.data = if mmr { &bytes[..len] } else { bytes };
        let rows = r.word()?;
        if rows > height {
            return Err(invalid("JBIG2 row count exceeds height"));
        }
        self.rows = Some(rows);
        Ok(())
    }
}

pub(super) fn parse<'a>(
    input: &'a [u8],
    segments: &mut Vec<Segment<'a>>,
    limits: &mut Limits,
) -> NovaResult<()> {
    let mut r = Reader(input);
    let mut random = false;
    if input.starts_with(b"\x97JB2\r\n\x1a\n") {
        r.take(8)?;
        let flags = r.byte()?;
        random = flags & 1 == 0;
        if flags & 2 == 0 {
            r.word()?;
        }
    }
    let first = segments.len();
    let mut eof = false;
    while !r.0.is_empty() && !eof {
        if segments.len() >= 65536 {
            return Err(limit());
        }
        let mut segment = Segment::header(&mut r, limits)?;
        if !random {
            segment.payload(&mut r, limits)?;
        }
        eof = segment.kind == 51;
        segments.push(segment);
    }
    if random {
        if !eof {
            return Err(invalid("missing JBIG2 random access EOF"));
        }
        for seg in &mut segments[first..] {
            seg.payload(&mut r, limits)?;
        }
    }
    if !r.0.is_empty() {
        return Err(invalid("trailing JBIG2 data"));
    }
    Ok(())
}
