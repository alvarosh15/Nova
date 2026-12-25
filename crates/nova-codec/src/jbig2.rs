//! Single-image JBIG2 decoding for PDF (ISO 32000-1 §7.4.7, ITU-T T.88).
//! All working bitmaps use one for foreground. PDF samples are complemented
//! only after the final composition, including the last byte of each row.
use crate::{NovaError, NovaResult, invalid, limit};
use std::collections::BTreeMap;

mod bitmap;
mod halftone;
mod huffman;
mod mq;
mod regions;
mod segments;
mod standard;
mod symbols;

use bitmap::{Bitmap, Size};
use segments::Segment;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Jbig2Params {
    /// Already decoded bytes of the optional /JBIG2Globals stream.
    pub globals: Option<Vec<u8>>,
}

/// Decode the first page as MSB-first bytes, with a byte boundary at each
/// row and 0 for black. Embedded streams may omit end-of-page and EOF.
pub fn decode_jbig2(
    input: &[u8],
    globals: Option<&[u8]>,
    max_output: usize,
) -> NovaResult<Vec<u8>> {
    decode(input, globals, max_output, u64::MAX, usize::MAX)
}

// Charge cumulative allocations, including temporary bitmap copies. A pixel
// cap alone does not bound repeated overlays or highly compressed symbol runs.
struct Limits {
    output: usize,
    pixels: usize,
    memory: usize,
    operations: usize,
    references: usize,
    instances: usize,
}

impl Limits {
    fn charge(&mut self, n: usize) -> NovaResult<()> {
        self.memory = self.memory.checked_sub(n).ok_or_else(limit)?;
        Ok(())
    }
    fn states(&mut self, n: usize) -> NovaResult<Vec<u8>> {
        self.charge(n)?;
        Ok(vec![0; n])
    }
    fn work(&mut self, n: usize) -> NovaResult<()> {
        self.operations = self.operations.checked_sub(n).ok_or_else(limit)?;
        Ok(())
    }
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> NovaResult<&'a [u8]> {
        let (part, rest) = self
            .0
            .split_at_checked(n)
            .ok_or_else(|| invalid("truncated JBIG2 segment"))?;
        self.0 = rest;
        Ok(part)
    }
    fn byte(&mut self) -> NovaResult<u8> {
        Ok(self.take(1)?[0])
    }
    fn short(&mut self) -> NovaResult<u16> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }
    fn word(&mut self) -> NovaResult<u32> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn signed(&mut self) -> NovaResult<i64> {
        Ok(i64::from(self.word()? as i32))
    }
    fn width(&mut self, limits: &Limits) -> NovaResult<usize> {
        let w = self.word()? as usize;
        Size { w, h: 1 }.checked(limits)?;
        Ok(w)
    }
    fn size(&mut self, limits: &Limits) -> NovaResult<Size> {
        let size = Size {
            w: self.width(limits)?,
            h: self.word()? as usize,
        };
        size.checked(limits)?;
        Ok(size)
    }
    fn page_size(&mut self, limits: &Limits) -> NovaResult<Size> {
        let w = self.width(limits)?;
        let h = self.word()?;
        if h == u32::MAX {
            return Ok(Size { w, h: 0 });
        }
        let size = Size { w, h: h as usize };
        size.checked(limits)?;
        Ok(size)
    }
}

enum Value {
    None,
    Region(Bitmap),
    Symbols(symbols::Dictionary),
    Patterns(halftone::Patterns),
    Table(huffman::Table),
}

struct Page {
    bitmap: Bitmap,
    flags: u8,
    dynamic: bool,
    stripe: usize,
    striped: bool,
    region_end: usize,
    region_floor: usize,
    ended: bool,
}

impl Page {
    fn read(mut r: Reader<'_>, limits: &mut Limits) -> NovaResult<Self> {
        let size = r.page_size(limits)?;
        r.take(8)?;
        let flags = r.byte()?;
        let stripe = r.short()?;
        if !r.0.is_empty() || flags & 128 != 0 {
            return Err(invalid("invalid JBIG2 page information"));
        }
        let dynamic = size.h == 0;
        if dynamic && stripe & 0x8000 == 0 {
            return Err(invalid("unknown JBIG2 height without stripes"));
        }
        let bitmap = if dynamic {
            Bitmap {
                size,
                data: Vec::new(),
            }
        } else {
            Bitmap::new(size, flags & 4 != 0, limits)?
        };
        Ok(Self {
            bitmap,
            flags,
            dynamic,
            stripe: 0,
            striped: stripe & 0x8000 != 0,
            region_end: 0,
            region_floor: 0,
            ended: false,
        })
    }

    fn extend(&mut self, height: usize, limits: &mut Limits) -> NovaResult<()> {
        if self.dynamic {
            self.bitmap.extend(height, self.flags & 4 != 0, limits)?;
        }
        Ok(())
    }

    fn end_stripe(&mut self, mut r: Reader<'_>, limits: &mut Limits) -> NovaResult<()> {
        let end = (r.word()? as usize).checked_add(1).ok_or_else(limit)?;
        Size {
            w: self.bitmap.size.w,
            h: end,
        }
        .checked(limits)?;
        if !r.0.is_empty()
            || end <= self.stripe
            || (!self.dynamic && end > self.bitmap.size.h)
            || (self.dynamic && end < self.bitmap.size.h)
        {
            return Err(invalid("invalid JBIG2 stripe boundary"));
        }
        self.extend(end, limits)?;
        // Some fixed-height striped streams give the first row of the
        // next stripe instead of the last row of the previous stripe.
        // Permit that boundary only if still blank. The EOS markers
        // themselves must continue to advance monotonically.
        self.region_floor =
            if self.striped && !self.dynamic && end > self.stripe + 1 && self.region_end < end {
                end - 1
            } else {
                end
            };
        self.stripe = end;
        Ok(())
    }

    fn region(
        &mut self,
        seg: &Segment<'_>,
        refs: &[&Value],
        limits: &mut Limits,
    ) -> NovaResult<Value> {
        let mut r = Reader(seg.data);
        let w = r.width(limits)?;
        let declared = r.word()?;
        let h = seg.rows.unwrap_or(declared) as usize;
        let size = Size { w, h };
        size.checked(limits)?;
        let (x, y) = (r.signed()?, r.signed()?);
        let external = r.byte()?;
        if external > 4 {
            return Err(invalid("invalid JBIG2 external operator"));
        }
        let immediate = seg.kind & 2 != 0;
        if immediate {
            if self.region_floor != 0 && y < self.region_floor as i64 {
                return Err(invalid("JBIG2 stripe revisited"));
            }
            let end = (y + h as i64).max(0) as usize;
            self.region_end = self.region_end.max(end);
            self.extend(end, limits)?;
        }
        let image = match seg.kind {
            4 | 6 | 7 => symbols::text(r, size, refs, limits)?,
            20 | 22 | 23 => {
                let [Value::Patterns(patterns)] = refs else {
                    return Err(invalid("missing JBIG2 patterns"));
                };
                halftone::region(r, size, patterns, limits)?
            }
            36 | 38 | 39 if refs.is_empty() => {
                regions::generic(r, size, seg.rows.is_some(), limits)?
            }
            40 | 42 | 43 => {
                let crop;
                let reference = match refs {
                    [Value::Region(bitmap)] => bitmap,
                    [] if immediate => {
                        crop = self.bitmap.crop(size, x, y, limits)?;
                        &crop
                    }
                    _ => return Err(invalid("bad JBIG2 refinement reference")),
                };
                regions::refinement(r, size, reference, limits)?
            }
            _ => return Err(invalid("invalid JBIG2 region references")),
        };
        if !immediate {
            return Ok(Value::Region(image));
        }
        let op = if self.flags & 64 != 0 || seg.kind >= 40 {
            external
        } else {
            (self.flags >> 3) & 3
        };
        self.bitmap.draw(&image, x, y, op, limits)?;
        Ok(Value::None)
    }
}

pub(super) fn decode(
    input: &[u8],
    globals: Option<&[u8]>,
    output: usize,
    pixels: u64,
    memory: usize,
) -> NovaResult<Vec<u8>> {
    let mut limits = Limits {
        output: output.min(memory),
        pixels: pixels.min(1 << 28) as usize,
        memory: memory.min(256 << 20),
        operations: 1 << 30,
        references: 1 << 20,
        instances: 1 << 21,
    };
    let mut segments = Vec::new();
    if let Some(data) = globals {
        segments::parse(data, &mut segments, &mut limits)?;
        if segments.iter().any(|s| s.page != 0) {
            return Err(invalid("page segment in JBIG2Globals"));
        }
    }
    segments::parse(input, &mut segments, &mut limits)?;
    segments.sort_unstable_by_key(|s| s.number);
    if segments.windows(2).any(|s| s[0].number == s[1].number) {
        return Err(invalid("duplicate JBIG2 segment"));
    }
    let selected = segments.iter().find(|s| s.kind == 48).map(|s| s.page);
    let mut cache = BTreeMap::new();
    let mut page: Option<Page> = None;
    for seg in segments {
        if seg.page != 0 && selected.is_some_and(|id| id != seg.page) {
            continue;
        }
        let mut refs = Vec::new();
        for number in &seg.refs {
            let (origin, value) = cache
                .get(number)
                .ok_or_else(|| invalid("unresolved JBIG2 reference"))?;
            if *origin != 0 && *origin != seg.page {
                return Err(invalid("cross-page JBIG2 reference"));
            }
            refs.push(value);
        }
        let mut r = Reader(seg.data);
        let value = match seg.kind {
            0 => Value::Symbols(symbols::dictionary(r, &refs, &mut limits)?),
            16 if refs.is_empty() => Value::Patterns(halftone::patterns(r, &mut limits)?),
            48 if refs.is_empty() && page.is_none() && seg.page != 0 => {
                page = Some(Page::read(r, &mut limits)?);
                Value::None
            }
            4 | 6 | 7 | 20 | 22 | 23 | 36 | 38 | 39 | 40 | 42 | 43 | 49 | 50 if seg.page != 0 => {
                let p = page
                    .as_mut()
                    .filter(|p| !p.ended)
                    .ok_or_else(|| invalid("no active JBIG2 page"))?;
                match seg.kind {
                    49 if refs.is_empty() && r.0.is_empty() => {
                        p.ended = true;
                        Value::None
                    }
                    50 if refs.is_empty() => {
                        p.end_stripe(r, &mut limits)?;
                        Value::None
                    }
                    _ => p.region(&seg, &refs, &mut limits)?,
                }
            }
            51 if seg.page == 0 && refs.is_empty() && seg.data.is_empty() => Value::None,
            52 if refs.is_empty() => Value::None,
            53 if refs.is_empty() => Value::Table(huffman::Table::custom(r, &mut limits)?),
            62 if r.word()? & 0x8000_0000 == 0 => Value::None,
            _ => {
                return Err(NovaError::Unsupported(format!(
                    "JBIG2 segment {}",
                    seg.kind
                )));
            }
        };
        cache.insert(seg.number, (seg.page, value));
    }
    let page = page.ok_or_else(|| invalid("missing JBIG2 page information"))?;
    if page.dynamic && (page.stripe == 0 || page.stripe != page.bitmap.size.h) {
        return Err(invalid("missing JBIG2 final stripe"));
    }
    let mut out = page.bitmap.data;
    for byte in &mut out {
        *byte = !*byte;
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
