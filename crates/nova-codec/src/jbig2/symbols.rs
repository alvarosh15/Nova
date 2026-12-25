//! T.88 §§6.4–6.5 and §§7.4.2–7.4.3. A dictionary aggregation
//! invokes the same strip decoder as a text region, with Table 17 defaults.
use super::{
    Bitmap, Limits, Reader, Size, Value,
    huffman::{Bits, Table},
    mq::Mq,
    regions::{Generic, Refinement},
};
use crate::{NovaResult, invalid, limit};
use std::rc::Rc;

const MAX_SYMBOLS: usize = 1 << 18;

type Symbols = Vec<Rc<Bitmap>>;

pub(super) struct Dictionary {
    exports: Symbols,
    saved: Option<Box<Contexts>>,
}

#[derive(Clone)]
struct Contexts {
    direct: Option<Generic>,
    refinement: Option<Refinement>,
    gb: Vec<u8>,
    gr: Vec<u8>,
}

impl Contexts {
    fn new(
        direct: Option<Generic>,
        refinement: Option<Refinement>,
        saved: Option<&Self>,
        limits: &mut Limits,
    ) -> NovaResult<Self> {
        let n = if refinement.is_none() {
            direct.map_or(0, Generic::contexts)
        } else {
            0
        };
        let m = refinement.map_or(0, Refinement::contexts);
        limits.charge(n + m)?;
        if let Some(old) = saved {
            if old.direct != direct || old.refinement != refinement {
                return Err(invalid("incompatible JBIG2 bitmap contexts"));
            }
            return Ok(old.clone());
        }
        Ok(Self {
            direct,
            refinement,
            gb: vec![0; n],
            gr: vec![0; m],
        })
    }
}

struct Imports<'a> {
    symbols: Symbols,
    tables: Vec<&'a Table>,
    saved: Option<&'a Contexts>,
}

fn imports<'a>(refs: &[&'a Value], limits: &mut Limits) -> NovaResult<Imports<'a>> {
    let mut symbols = Vec::new();
    let mut tables = Vec::new();
    let mut saved = None;
    for value in refs {
        match value {
            Value::Symbols(dict) => {
                if dict.exports.len() > MAX_SYMBOLS - symbols.len() {
                    return Err(limit());
                }
                limits.charge(dict.exports.len() * 32)?;
                symbols.extend(dict.exports.iter().cloned());
                saved = dict.saved.as_deref();
            }
            Value::Table(t) if tables.len() < 8 => tables.push(t),
            _ => return Err(invalid("invalid JBIG2 dictionary reference")),
        }
    }
    Ok(Imports {
        symbols,
        tables,
        saved,
    })
}

// One bank of 512 states per Annex A procedure. BmSize and RSize
// are used only by the Huffman variant.
#[derive(Clone, Copy)]
enum Field {
    Dh,
    Dw,
    Ex,
    Ai,
    Ds,
    Dx,
    Dy,
    It,
    Ri,
    Rdw,
    Rdh,
    Dt,
    Fs,
    BmSize,
    RSize,
}
use Field::*;

enum Coding<'a> {
    Arithmetic {
        mq: Mq<'a>,
        integers: Vec<[u8; 512]>,
        ids: Vec<u8>,
    },
    Huffman {
        bits: Bits<'a>,
        tables: [&'a Table; 15],
        ids: Option<Table>,
        width: u8,
    },
}

impl<'a> Coding<'a> {
    fn arithmetic(data: &'a [u8], total: usize, limits: &mut Limits) -> NovaResult<Self> {
        let mq = Mq::new(data)?;
        let nodes = total.next_power_of_two();
        limits.charge(nodes + 15 * 512)?;
        Ok(Self::Arithmetic {
            mq,
            integers: vec![[0; 512]; 15],
            ids: vec![0; nodes],
        })
    }

    fn huffman(
        data: &'a [u8],
        total: usize,
        custom: Vec<&'a Table>,
        dictionary: bool,
        flags: u16,
        limits: &mut Limits,
    ) -> NovaResult<Self> {
        let mut bits = Bits::new(data);
        let mut supplied = custom.into_iter();
        let mut tables = [Table::standard(1)?; 15];
        let mut choose =
            |field: Field, selector: u16, first: usize, count: u16| -> NovaResult<()> {
                let t = if selector == 3 {
                    supplied
                        .next()
                        .ok_or_else(|| invalid("missing JBIG2 code table"))?
                } else if selector < count {
                    Table::standard(first + selector as usize)?
                } else {
                    return Err(invalid("reserved JBIG2 Huffman selector"));
                };
                if t.has_oob() != matches!(field, Dw | Ds) {
                    return Err(invalid("incompatible JBIG2 Huffman table"));
                }
                tables[field as usize] = t;
                Ok(())
            };
        let ids = if dictionary {
            choose(Dh, (flags >> 2) & 3, 4, 2)?;
            choose(Dw, (flags >> 4) & 3, 2, 2)?;
            choose(BmSize, ((flags >> 6) & 1) * 3, 1, 1)?;
            choose(Ai, ((flags >> 7) & 1) * 3, 1, 1)?;
            choose(Fs, 0, 6, 2)?;
            choose(Ds, 0, 8, 3)?;
            choose(Dt, 0, 11, 3)?;
            for field in [Rdw, Rdh, Dx, Dy] {
                choose(field, 0, 15, 1)?;
            }
            None
        } else {
            choose(Fs, flags & 3, 6, 2)?;
            choose(Ds, (flags >> 2) & 3, 8, 3)?;
            choose(Dt, (flags >> 4) & 3, 11, 3)?;
            for (shift, field) in [(6, Rdw), (8, Rdh), (10, Dx), (12, Dy)] {
                choose(field, (flags >> shift) & 3, 14, 2)?;
            }
            choose(RSize, ((flags >> 14) & 1) * 3, 1, 1)?;
            Some(Table::symbol_ids(&mut bits, total, limits)?)
        };
        if supplied.next().is_some() {
            return Err(invalid("extra JBIG2 Huffman table"));
        }
        let width = total.next_power_of_two().ilog2().max(1) as u8;
        Ok(Self::Huffman {
            bits,
            tables,
            ids,
            width,
        })
    }

    fn value(&mut self, field: Field) -> NovaResult<Option<i64>> {
        match self {
            Self::Arithmetic { mq, integers, .. } => Ok(mq.integer(&mut integers[field as usize])),
            Self::Huffman { bits, tables, .. } => tables[field as usize].decode(bits),
        }
    }

    fn number(&mut self, field: Field) -> NovaResult<i64> {
        self.value(field)?
            .ok_or_else(|| invalid("unexpected JBIG2 integer OOB"))
    }

    fn count(&mut self, field: Field) -> NovaResult<usize> {
        usize::try_from(self.number(field)?).map_err(|_| invalid("invalid JBIG2 count"))
    }

    fn small(&mut self, field: Field, width: u8) -> NovaResult<i64> {
        if width == 0 {
            return Ok(0);
        }
        let n = match self {
            Self::Arithmetic { .. } => self.number(field)?,
            Self::Huffman { bits, .. } => i64::from(bits.read(width)?),
        };
        if !(0..1 << width).contains(&n) {
            return Err(invalid("invalid JBIG2 instance field"));
        }
        Ok(n)
    }

    fn symbol<'s>(&mut self, symbols: &'s Symbols) -> NovaResult<&'s Bitmap> {
        let id = match self {
            Self::Arithmetic { mq, ids, .. } => mq.id(ids),
            Self::Huffman {
                bits, ids, width, ..
            } => match ids {
                Some(t) => t.number(bits)? as usize,
                None => bits.read(*width)? as usize,
            },
        };
        symbols
            .get(id)
            .map(Rc::as_ref)
            .ok_or_else(|| invalid("bad JBIG2 symbol ID"))
    }

    fn refine(
        &mut self,
        reference: &Bitmap,
        fixed: Option<Size>,
        contexts: &mut Contexts,
        limits: &mut Limits,
    ) -> NovaResult<Bitmap> {
        let template = contexts
            .refinement
            .ok_or_else(|| invalid("missing JBIG2 refinement template"))?;
        let (size, dw, dh) = if let Some(size) = fixed {
            (size, 0, 0)
        } else {
            let (dw, dh) = (self.number(Rdw)?, self.number(Rdh)?);
            (
                Size {
                    w: dimension(reference.size.w, dw)?,
                    h: dimension(reference.size.h, dh)?,
                },
                dw,
                dh,
            )
        };
        size.checked(limits)?;
        let offset = ((dw >> 1) + self.number(Dx)?, (dh >> 1) + self.number(Dy)?);
        let mut local;
        let mq = match self {
            Self::Arithmetic { mq, .. } => mq,
            Self::Huffman { bits, tables, .. } => {
                let len =
                    usize::try_from(tables[RSize as usize].number(bits)?).map_err(|_| limit())?;
                local = Mq::new(bits.block(len)?)?;
                &mut local
            }
        };
        template.decode(
            size,
            reference,
            offset,
            false,
            (mq, &mut contexts.gr),
            limits,
        )
    }
}

fn dimension(old: usize, delta: i64) -> NovaResult<usize> {
    let value = (old as i64).checked_add(delta).ok_or_else(limit)?;
    if value <= 0 {
        return Err(invalid("invalid JBIG2 symbol dimension"));
    }
    usize::try_from(value).map_err(|_| limit())
}

struct Text {
    size: Size,
    count: usize,
    flags: u16,
}

impl Text {
    fn paint(
        &self,
        coding: &mut Coding<'_>,
        symbols: &Symbols,
        contexts: &mut Contexts,
        limits: &mut Limits,
    ) -> NovaResult<Bitmap> {
        limits.instances = limits.instances.checked_sub(self.count).ok_or_else(limit)?;
        let flags = self.flags;
        let log = ((flags >> 2) & 3) as u8;
        let strips = 1i64 << log;
        let bottom = flags & 16 == 0;
        let right = flags & 32 != 0;
        let transposed = flags & 64 != 0;
        let op = ((flags >> 7) & 3) as u8;
        let ds = i64::from(((flags << 1) as i16) >> 11);
        let mut dst = Bitmap::new(self.size, flags & 512 != 0, limits)?;
        let mut t = -coding.number(Dt)? * strips;
        let mut first = 0i64;
        let mut left = self.count;
        // Decoded values have at most 32 additional bits. Even summed over
        // all 2^21 allowed instances with eight-row strips, they fit i64.
        while left != 0 {
            t += coding.number(Dt)? * strips;
            first += coding.number(Fs)?;
            let mut s = first;
            loop {
                left = left
                    .checked_sub(1)
                    .ok_or_else(|| invalid("excess JBIG2 instances"))?;
                let ti = t + coding.small(It, log)?;
                let base = coding.symbol(symbols)?;
                let refined;
                let glyph = if flags & 2 != 0 && coding.small(Ri, 1)? != 0 {
                    refined = coding.refine(base, None, contexts, limits)?;
                    &refined
                } else {
                    base
                };
                // The pre-placement advance cancels the corresponding
                // corner offset along S. Advance S exactly once per glyph.
                let w = glyph.size.w as i64 - 1;
                let h = glyph.size.h as i64 - 1;
                let (x, y) = if transposed {
                    (if right { ti - w } else { ti }, s)
                } else {
                    (s, if bottom { ti - h } else { ti })
                };
                dst.draw(glyph, x, y, op, limits)?;
                let Some(delta) = coding.value(Ds)? else {
                    break;
                };
                s += delta + ds + if transposed { h } else { w };
            }
        }
        Ok(dst)
    }
}

pub(super) fn text(
    mut r: Reader<'_>,
    size: Size,
    refs: &[&Value],
    limits: &mut Limits,
) -> NovaResult<Bitmap> {
    let flags = r.short()?;
    let huff = flags & 1 != 0;
    let selectors = if huff { r.short()? } else { 0 };
    let refinement = if flags & 2 != 0 {
        Some(Refinement::read(&mut r, flags & 0x8000 != 0)?)
    } else {
        None
    };
    let count = r.word()? as usize;
    if count > limits.instances {
        return Err(limit());
    }
    let Imports {
        symbols, tables, ..
    } = imports(refs, limits)?;
    if count == 0 {
        return Bitmap::new(size, flags & 512 != 0, limits);
    }
    if symbols.is_empty() {
        return Err(invalid("empty JBIG2 text dictionary"));
    }
    let mut contexts = Contexts::new(None, refinement, None, limits)?;
    let mut coding = if huff {
        Coding::huffman(r.0, symbols.len(), tables, false, selectors, limits)?
    } else {
        Coding::arithmetic(r.0, symbols.len(), limits)?
    };
    Text { size, count, flags }.paint(&mut coding, &symbols, &mut contexts, limits)
}

fn collective(
    coding: &mut Coding<'_>,
    widths: &[usize],
    height: usize,
    symbols: &mut Symbols,
    limits: &mut Limits,
) -> NovaResult<()> {
    let w = widths
        .iter()
        .try_fold(0usize, |x, &v| x.checked_add(v))
        .ok_or_else(limit)?;
    let size = Size { w, h: height };
    let bytes = size.checked(limits)?;
    let encoded = coding.count(BmSize)?;
    let Coding::Huffman { bits, .. } = coding else {
        return Err(invalid("expected JBIG2 Huffman coding"));
    };
    let full = if encoded == 0 {
        let data = bits.block(bytes)?;
        size.allocate(limits)?;
        Bitmap {
            size,
            data: data.to_vec(),
        }
    } else {
        Bitmap::mmr(size, &mut bits.block(encoded)?, false, limits)?
    };
    let mut x = 0;
    for &w in widths {
        symbols.push(Rc::new(full.crop(Size { w, h: height }, x, 0, limits)?));
        x += w as i64;
    }
    Ok(())
}

fn aggregate(
    size: Size,
    symbols: &Symbols,
    coding: &mut Coding<'_>,
    contexts: &mut Contexts,
    limits: &mut Limits,
) -> NovaResult<Bitmap> {
    let count = coding.count(Ai)?;
    match count {
        0 => Err(invalid("empty JBIG2 aggregate")),
        1 => {
            let base = coding.symbol(symbols)?;
            coding.refine(base, Some(size), contexts, limits)
        }
        // Table 17 specifies TOPLEFT, one row per strip and refinement enabled.
        _ => Text {
            size,
            count,
            flags: 0x12,
        }
        .paint(coding, symbols, contexts, limits),
    }
}

fn export(coding: &mut Coding<'_>, symbols: &Symbols, expected: usize) -> NovaResult<Symbols> {
    let mut exports = Vec::new();
    let mut start = 0;
    let mut select = false;
    // A zero run may select the first symbol or split a run. Bound
    // redundant toggles even when MQ has reached its virtual fill bits.
    for _ in 0..=2 * symbols.len() + 16 {
        if start == symbols.len() {
            if exports.len() != expected {
                return Err(invalid("JBIG2 exported count mismatch"));
            }
            return Ok(exports);
        }
        let count = coding.count(Ex)?;
        if count > symbols.len() - start {
            return Err(invalid("JBIG2 export run overflow"));
        }
        let end = start + count;
        if select {
            if count > expected - exports.len() {
                return Err(invalid("excess JBIG2 exports"));
            }
            exports.extend(symbols[start..end].iter().cloned());
        }
        select = !select;
        start = end;
    }
    Err(limit())
}

pub(super) fn dictionary(
    mut r: Reader<'_>,
    refs: &[&Value],
    limits: &mut Limits,
) -> NovaResult<Dictionary> {
    let flags = r.short()?;
    let huff = flags & 1 != 0;
    let agg = flags & 2 != 0;
    // Locate the counts without interpreting the AT offsets yet. Reject
    // impossible allocation requests before any dictionary setup.
    let template = ((flags >> 10) & 3) as u8;
    let direct_bytes = if huff {
        0
    } else if template == 0 {
        8
    } else {
        2
    };
    let refine_bytes = if agg && flags & 4096 == 0 { 4 } else { 0 };
    let mut at = Reader(r.take(direct_bytes + refine_bytes)?);
    let expected = r.word()? as usize;
    if expected > MAX_SYMBOLS {
        return Err(limit());
    }
    let new = r.word()? as usize;
    if new > MAX_SYMBOLS {
        return Err(limit());
    }
    let direct = if huff {
        None
    } else {
        Some(Generic::read(&mut at, template)?)
    };
    let refinement = if agg {
        Some(Refinement::read(&mut at, flags & 4096 != 0)?)
    } else {
        None
    };
    let Imports {
        mut symbols,
        tables,
        saved,
    } = imports(refs, limits)?;
    let total = symbols
        .len()
        .checked_add(new)
        .filter(|&n| n <= MAX_SYMBOLS)
        .ok_or_else(limit)?;
    if expected > total {
        return Err(invalid("impossible JBIG2 export count"));
    }
    // Count metadata, Rc allocations, width lists and exports. Grow the
    // actual vectors only as individual symbols are decoded.
    limits.charge(new * 128 + expected * 16)?;
    let initial = if flags & 256 != 0 {
        Some(saved.ok_or_else(|| invalid("missing JBIG2 saved contexts"))?)
    } else {
        None
    };
    let mut contexts = Contexts::new(direct, refinement, initial, limits)?;
    let mut coding = if huff {
        Coding::huffman(r.0, total, tables, true, flags, limits)?
    } else {
        Coding::arithmetic(r.0, total, limits)?
    };

    let mut height = 0;
    let mut widths = Vec::new();
    while symbols.len() < total {
        height = dimension(height, coding.number(Dh)?)?;
        let mut width = 0;
        let first = symbols.len();
        widths.clear();
        while let Some(dw) = coding.value(Dw)? {
            if symbols.len() + widths.len() >= total {
                return Err(invalid("excess JBIG2 symbols"));
            }
            width = dimension(width, dw)?;
            let size = Size {
                w: width,
                h: height,
            };
            size.checked(limits)?;
            if huff && !agg {
                widths.push(width);
                continue;
            }
            let image = if agg {
                aggregate(size, &symbols, &mut coding, &mut contexts, limits)?
            } else if let (Some(template), Coding::Arithmetic { mq, .. }) = (direct, &mut coding) {
                template.decode(size, mq, &mut contexts.gb, false, None, limits)?
            } else {
                return Err(invalid("invalid JBIG2 symbol coding"));
            };
            symbols.push(Rc::new(image));
        }
        if !widths.is_empty() {
            collective(&mut coding, &widths, height, &mut symbols, limits)?;
        }
        if first == symbols.len() {
            return Err(invalid("empty JBIG2 height class"));
        }
    }
    let exports = export(&mut coding, &symbols, expected)?;
    Ok(Dictionary {
        exports,
        saved: (flags & 512 != 0).then(|| Box::new(contexts)),
    })
}
