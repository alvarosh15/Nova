//! Predefined CMaps of the Adobe-Japan1, Adobe-GB1, Adobe-CNS1 and Adobe-Korea1 character
//! collections (ISO 32000-1 §9.7.5.2, Table 118).
//!
//! `cmap_tables.bin` has all the CMaps of these collections in Adobe's CMap Resources
//! (`adobe-type-tools/cmap-resources`, BSD-3-Clause; see `crates/nova-font/NOTICE`), packed by
//! `examples/pack_cmaps.rs`. For each one, with the numbers in big-endian order:
//! - length of its name and the name;
//! - a byte with the writing mode in bit 0 and the number of its [`CodeForm`] in the others;
//! - position, from 1, of the CMap that it is based on, always a previous one, or 0;
//! - number of codespace ranges and, for each one, its number of bytes, first code and last code;
//! - byte length of the notdef data, then for each range a code width byte, first code, last code
//!   and constant CID. The byte length, codes and CID use the variable-length integers below.
//!   These ranges include inherited definitions and always use the original encoded codes;
//! - length in four bytes of its CID ranges, and the ranges.
//!
//! The normal CID ranges are those that differ from the base. They go in groups with the number of bytes of
//! their codes, the number of ranges in two bytes, and for each range:
//! - the codes skipped since the previous one, times two, plus one if it has several codes;
//! - only if it has several, how many more than two; and
//! - the CID of the first code: in a byte below 0x80, as the difference, in 7 bits with sign, from
//!   the one that would follow the previous range; or in two, plus 0x8000. The CID 0 is for codes
//!   that the base has and this CMap does not.
//!
//! The first two are in groups of 7 bits, the lowest first, all but the last with the high bit set.
//!
//! The CMaps for Unicode encodings have code points instead of codes, as if they were UTF-32, so
//! those of a collection share their ranges.

use crate::cmap::CodeSpaceRange;
use std::sync::OnceLock;

static PACKED: &[u8] = include_bytes!("cmap_tables.bin");

/// What the codes of a CMap are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodeForm {
    /// Those of some legacy encoding.
    Legacy,
    Ucs2,
    Utf8,
    Utf16,
    Utf32,
}

/// Consecutive codes with consecutive CIDs, or all of them without a CID if `cid` is 0.
#[derive(Debug, Clone, Copy)]
struct Range {
    first: u32,
    last: u32,
    cid: u16,
}

/// Ranges in order, by number of bytes of the code minus one.
type Ranges = [Vec<Range>; 4];

/// A predefined CMap.
#[derive(Debug)]
pub(crate) struct PredefinedCMap {
    name: &'static str,
    pub(crate) wmode: u8,
    form: CodeForm,
    /// Position of the one that it is based on.
    base: Option<usize>,
    pub(crate) codespace_ranges: Vec<CodeSpaceRange>,
    notdef: &'static [u8],
    packed: &'static [u8],
    /// Unpacked the first time that they are needed.
    ranges: OnceLock<Ranges>,
}

/// Reads the packed file. What is missing is taken as zeros.
struct Reader(&'static [u8]);

impl Reader {
    fn take(&mut self, count: usize) -> &'static [u8] {
        let (taken, rest) = self.0.split_at(count.min(self.0.len()));
        self.0 = rest;
        taken
    }

    fn number(&mut self, bytes: usize) -> usize {
        let bytes = self.take(bytes).iter();
        bytes.fold(0, |n, b| n << 8 | usize::from(*b))
    }

    fn varint(&mut self) -> u64 {
        let (mut n, mut shift) = (0, 0);
        loop {
            let b = self.number(1) as u64;
            n |= (b & 0x7F) << shift;
            shift += 7;
            if b < 0x80 || shift > 28 {
                return n;
            }
        }
    }
}

fn all() -> &'static [PredefinedCMap] {
    static ALL: OnceLock<Vec<PredefinedCMap>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut reader = Reader(PACKED);
        let mut all = Vec::new();
        while !reader.0.is_empty() {
            let length = reader.number(1);
            let name = std::str::from_utf8(reader.take(length)).unwrap_or_default();
            let kind = reader.number(1);
            let base = reader.number(1).checked_sub(1);
            let codespace_ranges = (0..reader.number(1)).map(|_| {
                let length = reader.number(1).min(4);
                let (mut low_bytes, mut high_bytes) = ([0; 4], [0; 4]);
                for bytes in [&mut low_bytes, &mut high_bytes] {
                    let code = reader.take(length);
                    bytes[..code.len()].copy_from_slice(code);
                }
                CodeSpaceRange {
                    low_bytes,
                    high_bytes,
                    byte_len: length as u8,
                }
            });
            let codespace_ranges = codespace_ranges.collect();
            let notdef_length = reader.varint() as usize;
            let notdef = reader.take(notdef_length);
            let length = reader.number(4);
            all.push(PredefinedCMap {
                name,
                wmode: (kind & 1) as u8,
                form: match kind >> 1 {
                    1 => CodeForm::Ucs2,
                    2 => CodeForm::Utf8,
                    3 => CodeForm::Utf16,
                    4 => CodeForm::Utf32,
                    _ => CodeForm::Legacy,
                },
                base,
                codespace_ranges,
                notdef,
                packed: reader.take(length),
                ranges: OnceLock::new(),
            });
        }
        all
    })
}

fn unpack(packed: &'static [u8]) -> Ranges {
    let mut ranges = Ranges::default();
    let mut reader = Reader(packed);
    while !reader.0.is_empty() {
        let length = reader.number(1).clamp(1, 4);
        let count = reader.number(2);
        let (mut code, mut expected) = (0u32, 0i32);
        let group = (0..count).map(|_| {
            let skipped = reader.varint();
            let more = match skipped & 1 {
                1 => reader.varint() as u32 + 1,
                _ => 0,
            };
            let first = code.wrapping_add((skipped >> 1) as u32);
            let last = first.wrapping_add(more);
            let cid = match reader.number(1) {
                // Bit 6 is the sign.
                step @ 0..0x80 => expected + ((step as i32) ^ 0x40) - 0x40,
                high => ((high & 0x7F) << 8 | reader.number(1)) as i32,
            };
            code = last.wrapping_add(1);
            expected = if cid == 0 { 0 } else { cid + more as i32 + 1 };
            Range {
                first,
                last,
                cid: cid as u16,
            }
        });
        ranges[length - 1] = group.collect();
    }
    ranges
}

impl PredefinedCMap {
    pub(crate) fn find(name: &str) -> Option<&'static Self> {
        all().iter().find(|cmap| cmap.name == name)
    }

    fn ranges(&self) -> &Ranges {
        self.ranges.get_or_init(|| unpack(self.packed))
    }

    /// This CMap and the ones that it is based on.
    fn chain(&self) -> impl Iterator<Item = &Self> {
        std::iter::successors(Some(self), |cmap| all().get(cmap.base?))
    }

    /// Adobe's usecmap chain was resolved when packing. The compression base can be unrelated.
    pub(crate) fn notdef(&self, code: u32, byte_len: u8) -> Option<u32> {
        let mut reader = Reader(self.notdef);
        while !reader.0.is_empty() {
            let length = reader.number(1);
            let first = reader.varint() as u32;
            let last = reader.varint() as u32;
            let cid = reader.varint() as u32;
            if length == usize::from(byte_len) && (first..=last).contains(&code) {
                return Some(cid);
            }
        }
        None
    }

    /// `None` for codes without a CID.
    pub(crate) fn cid(&self, code: u32, byte_len: u8) -> Option<u32> {
        let (code, byte_len) = match self.form {
            CodeForm::Legacy => (code, byte_len),
            _ => (self.code_point(code, byte_len)?, 4),
        };
        self.cid_by_key(code, usize::from(byte_len).checked_sub(1)?)
    }

    fn cid_by_key(&self, code: u32, group: usize) -> Option<u32> {
        let cid = self.chain().find_map(|cmap| {
            let ranges = cmap.ranges().get(group)?;
            let after = ranges.partition_point(|range| range.first <= code);
            let range = ranges[..after].last().filter(|range| code <= range.last)?;
            Some(match range.cid {
                0 => 0,
                cid => u32::from(cid) + (code - range.first),
            })
        });
        cid.filter(|cid| *cid != 0)
    }

    /// Character of a code of a CMap for Unicode, whether it has a CID or not.
    pub(crate) fn character(&self, code: u32, byte_len: u8) -> Option<char> {
        char::from_u32(self.code_point(code, byte_len)?)
    }

    fn code_point(&self, code: u32, byte_len: u8) -> Option<u32> {
        let bytes = code.to_be_bytes();
        let bytes = bytes.get(4usize.checked_sub(usize::from(byte_len))?..)?;
        match (self.form, bytes) {
            (CodeForm::Ucs2 | CodeForm::Utf16, [_, _]) | (CodeForm::Utf32, [_, _, _, _]) => {
                Some(code)
            }
            (CodeForm::Utf16, [a, b, c, d]) => {
                let pair = [u16::from_be_bytes([*a, *b]), u16::from_be_bytes([*c, *d])];
                let c = char::decode_utf16(pair).next()?.ok()?;
                Some(u32::from(c))
            }
            (CodeForm::Utf8, _) => {
                let c = std::str::from_utf8(bytes).ok()?.chars().next()?;
                Some(u32::from(c))
            }
            _ => None,
        }
    }

    /// Calls `f` with each code point of a CMap for Unicode and its CID.
    fn for_each_character(&self, mut f: impl FnMut(char, u32)) {
        for cmap in self.chain() {
            for range in &cmap.ranges()[3] {
                for code in range.first..=range.last {
                    // Not the ones that a CMap based on this one changes.
                    let cid = self.cid_by_key(code, 3);
                    let own = u32::from(range.cid) + (code - range.first);
                    if range.cid != 0
                        && cid == Some(own)
                        && let Some(c) = char::from_u32(code)
                    {
                        f(c, own);
                    }
                }
            }
        }
    }
}

/// Characters by CID according to the CMaps for UTF-32 of a collection, whose names start with
/// `prefix`. The ones of horizontal writing go first, and of several with the same CID, the one that
/// is not there for compatibility with other character sets.
pub(crate) fn characters_by_cid(prefix: &str) -> Vec<Option<char>> {
    let order = |c: char| {
        let is_compatibility = matches!(c,
            '\u{A0}' | '\u{AD}' | '\u{2E80}'..='\u{2FDF}' | '\u{F900}'..='\u{FAFF}'
            | '\u{2F800}'..='\u{2FA1F}');
        (is_compatibility, c)
    };
    let mut characters: Vec<Option<char>> = Vec::new();
    for mode in ["H", "V"] {
        let Some(cmap) = PredefinedCMap::find(&format!("{prefix}-UTF32-{mode}")) else {
            continue;
        };
        let mut found: Vec<Option<char>> = Vec::new();
        cmap.for_each_character(|c, cid| {
            // Private characters say nothing.
            if matches!(c, '\u{E000}'..='\u{F8FF}') {
                return;
            }
            let at = cid as usize;
            if at >= found.len() {
                found.resize(at + 1, None);
            }
            if found[at].is_none_or(|other| order(c) < order(other)) {
                found[at] = Some(c);
            }
        });
        if characters.len() < found.len() {
            characters.resize(found.len(), None);
        }
        for (known, found) in characters.iter_mut().zip(found) {
            *known = known.or(found);
        }
    }
    characters
}
