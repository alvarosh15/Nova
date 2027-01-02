//! Cross-reference information (ISO 32000-1 §7.5.4, §7.5.5 and §7.5.8).
//!
//! Large tables are kept in their on-disk form and entries are decoded when looked up, so opening
//! a file with millions of objects costs no more than opening a small one.

use crate::lexer::{
    Lexer, RefMode, Token, is_whitespace, parse_error, parse_object, parse_object_from,
};
use crate::loader::{Loader, Miss};
use crate::object::{PdfDict, PdfObj};
use crate::source::find_bytes;
use nova_core::{NovaError, NovaResult};
use std::collections::{HashMap, HashSet};

/// Bytes of one classic entry: `nnnnnnnnnn ggggg n` plus a two-byte end of line.
const ENTRY_LEN: u64 = 20;
/// Sections up to this size are merged in a hash map; larger ones are read lazily.
const SMALL_SECTION: u64 = 4096;
/// Limit of lazily read sections, since a lookup may have to visit all of them.
const MAX_LAZY_LAYERS: usize = 64;
pub(crate) const MAX_MAPPED_ENTRIES: usize = 1 << 26;
/// Object numbers are `u32`, so no subsection may end beyond this.
const OBJ_NUM_END: u64 = 1 << 32;

/// Location of an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XrefEntry {
    Free,
    /// Uncompressed object at an absolute file offset.
    InFile {
        offset: u64,
        gen_num: u16,
    },
    /// Object number `index` of the object stream `container`.
    InStream {
        container: u32,
        index: u32,
    },
}

/// Contiguous object numbers of a cross-reference stream.
struct Run {
    start: u32,
    count: u64,
    first_row: u64,
}

struct StreamRows {
    /// Sorted by `start`, not overlapping.
    runs: Vec<Run>,
    widths: [usize; 3],
    data: Vec<u8>,
    /// Set for `/XRefStm`: its free entries say nothing about the classic section.
    ignore_free: bool,
}

impl StreamRows {
    /// Decodes row `row` (§7.5.8.3). `None` if out of range.
    fn entry(&self, row: u64) -> Option<XrefEntry> {
        let row_len = self.widths.iter().sum::<usize>();
        let start = usize::try_from(row).ok()?.checked_mul(row_len)?;
        let mut rest = self.data.get(start..start.checked_add(row_len)?)?;
        let mut field = |width: usize| {
            let (head, tail) = rest.split_at(width);
            rest = tail;
            head.iter().fold(0u64, |acc, &b| acc << 8 | u64::from(b))
        };
        let kind = if self.widths[0] == 0 {
            1
        } else {
            field(self.widths[0])
        };
        let (a, b) = (field(self.widths[1]), field(self.widths[2]));
        Some(match kind {
            1 => match u16::try_from(b) {
                Ok(gen_num) => XrefEntry::InFile { offset: a, gen_num },
                Err(_) => XrefEntry::Free,
            },
            2 => match (u32::try_from(a), u32::try_from(b)) {
                (Ok(container), Ok(index)) => XrefEntry::InStream { container, index },
                _ => XrefEntry::Free,
            },
            _ => XrefEntry::Free, // type 0, or an unknown type to be treated as null
        })
    }
}

enum Layer {
    Map(HashMap<u32, XrefEntry>),
    Classic { start: u32, count: u64, offset: u64 },
    Stream(StreamRows),
}

/// One cross-reference section, not yet merged in the table.
struct Section {
    layers: Vec<Layer>,
    dict: PdfDict,
}

/// Merged cross-reference table: layers ordered from the newest update to the oldest.
#[derive(Default)]
pub struct XrefTable {
    layers: Vec<Layer>,
    pub(crate) trailer: PdfDict,
    /// Added to every offset, for files with bytes before the `%PDF-` header.
    base: u64,
    /// Some older section could not be read, so missing objects may just be unknown.
    pub(crate) incomplete: bool,
    mapped: usize,
}

impl XrefTable {
    pub(crate) fn from_entries(entries: HashMap<u32, XrefEntry>, trailer: PdfDict) -> Self {
        Self {
            mapped: entries.len(),
            layers: vec![Layer::Map(entries)],
            trailer,
            ..Self::default()
        }
    }

    /// Overrides the entry of one object in a table built by [`XrefTable::from_entries`].
    pub(crate) fn set(&mut self, num: u32, entry: XrefEntry) {
        if let Some(Layer::Map(map)) = self.layers.first_mut() {
            map.insert(num, entry);
        }
    }

    /// Trailer dictionary of the newest section, completed with older ones.
    pub fn trailer(&self) -> &PdfDict {
        &self.trailer
    }

    /// Upper bound of the number of objects described by the table.
    pub fn entry_count(&self) -> u64 {
        self.layers
            .iter()
            .map(|layer| match layer {
                Layer::Map(map) => map.len() as u64,
                Layer::Classic { count, .. } => *count,
                Layer::Stream(rows) => rows.runs.iter().map(|r| r.count).sum(),
            })
            .fold(0, u64::saturating_add)
    }

    /// One dense stream, without overrides or missing older sections.
    pub(crate) fn dense_len(&self) -> Option<usize> {
        let [Layer::Stream(rows)] = self.layers.as_slice() else {
            return None;
        };
        let [run] = rows.runs.as_slice() else {
            return None;
        };
        if run.start != 0 || self.incomplete || rows.ignore_free {
            return None;
        }
        usize::try_from(run.count).ok()
    }

    pub(crate) fn lookup(&self, loader: &Loader, num: u32) -> Result<Option<XrefEntry>, Miss> {
        for layer in &self.layers {
            let found = match layer {
                Layer::Map(map) => map.get(&num).copied(),
                Layer::Classic {
                    start,
                    count,
                    offset,
                } => match num.checked_sub(*start) {
                    Some(i) if u64::from(i) < *count => {
                        let at = offset + u64::from(i) * ENTRY_LEN;
                        let window = loader.source.window(at, ENTRY_LEN as usize)?;
                        let entry = classic_entry(&window).ok_or_else(|| {
                            Miss::BadXref(parse_error(format!(
                                "malformed xref entry for object {num}"
                            )))
                        })?;
                        Some(entry)
                    }
                    _ => None,
                },
                Layer::Stream(rows) => {
                    let after = rows.runs.partition_point(|r| r.start <= num);
                    after
                        .checked_sub(1)
                        .map(|i| &rows.runs[i])
                        .filter(|r| u64::from(num - r.start) < r.count)
                        .and_then(|r| rows.entry(r.first_row + u64::from(num - r.start)))
                        .filter(|e| !(rows.ignore_free && *e == XrefEntry::Free))
                }
            };
            match found {
                None => {}
                // Offset 0 is the file header: such entries are placeholders for unused objects.
                Some(XrefEntry::InFile { offset: 0, .. }) => return Ok(Some(XrefEntry::Free)),
                Some(XrefEntry::InFile { offset, gen_num }) => {
                    let offset = offset.saturating_add(self.base);
                    return Ok(Some(XrefEntry::InFile { offset, gen_num }));
                }
                Some(entry) => return Ok(Some(entry)),
            }
        }
        Ok(None)
    }

    /// Adds an older section. Entries already known take precedence.
    fn push(&mut self, section: Section, max_mapped: usize) -> NovaResult<()> {
        for layer in section.layers {
            match layer {
                Layer::Map(new) => {
                    self.mapped = self.mapped.saturating_add(new.len());
                    if self.mapped > max_mapped {
                        return Err(NovaError::LimitExceeded("too many xref entries".into()));
                    }
                    if let Some(Layer::Map(last)) = self.layers.last_mut() {
                        for (num, entry) in new {
                            last.entry(num).or_insert(entry);
                        }
                    } else {
                        self.layers.push(Layer::Map(new));
                    }
                }
                lazy => self.layers.push(lazy),
            }
        }
        if self.trailer.is_empty() {
            self.trailer = section.dict;
        } else {
            for key in ["Root", "Info", "ID", "Encrypt"] {
                if let Some(value) = section.dict.get(key)
                    && !self.trailer.contains_key(key)
                {
                    self.trailer.insert(key, value.clone());
                }
            }
        }
        Ok(())
    }

    fn lazy_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| !matches!(l, Layer::Map(_)))
            .count()
    }
}

/// Parses a fixed-format classic entry (§7.5.4).
fn classic_entry(bytes: &[u8]) -> Option<XrefEntry> {
    let bytes = bytes.get(..ENTRY_LEN as usize)?;
    let number = |digits: &[u8]| {
        digits.iter().try_fold(0u64, |acc, b| {
            b.is_ascii_digit().then(|| acc * 10 + u64::from(b - b'0'))
        })
    };
    if bytes[10] != b' '
        || bytes[16] != b' '
        || !is_whitespace(bytes[18])
        || !is_whitespace(bytes[19])
    {
        return None;
    }
    let (offset, gen_num) = (number(&bytes[..10])?, number(&bytes[11..16])?);
    entry_from_fields(offset, gen_num, bytes[17])
}

fn entry_from_fields(offset: u64, gen_num: u64, kind: u8) -> Option<XrefEntry> {
    match kind {
        b'n' => Some(match u16::try_from(gen_num) {
            Ok(gen_num) => XrefEntry::InFile { offset, gen_num },
            Err(_) => XrefEntry::Free,
        }),
        b'f' => Some(XrefEntry::Free),
        _ => None,
    }
}

/// What follows in a classic section.
enum Part {
    Subsection {
        start: u64,
        count: u64,
        entries: usize,
    },
    Trailer(PdfDict),
}

impl Loader {
    /// Byte offset given by the last `startxref` (§7.5.5).
    pub(crate) fn find_startxref(&self) -> NovaResult<u64> {
        const KEYWORD: &[u8] = b"startxref";
        for tail_len in [4096u64 + 64, 256 * 1024] {
            let start = self.source.len().saturating_sub(tail_len);
            let tail = self.source.window(start, tail_len as usize)?;
            if let Some(at) = tail.windows(KEYWORD.len()).rposition(|w| w == KEYWORD) {
                let mut lexer = Lexer::at(&tail, at + KEYWORD.len());
                return match lexer.next_token()? {
                    Token::Int(offset) => {
                        u64::try_from(offset).map_err(|_| parse_error("negative startxref"))
                    }
                    _ => Err(parse_error("startxref without an offset")),
                };
            }
        }
        Err(parse_error("startxref not found"))
    }

    /// Reads the section at `start` and every older one reachable through `/Prev`.
    pub(crate) fn read_xref(&self, start: u64, base: u64) -> NovaResult<XrefTable> {
        let max_mapped = (self.budget.max_memory_bytes / 64).min(MAX_MAPPED_ENTRIES);
        let mut table = XrefTable {
            base,
            ..XrefTable::default()
        };
        let mut visited = HashSet::new();
        // Decoded bytes of all cross-reference streams together.
        let mut stream_bytes = 0usize;
        let mut next = Some(start);
        while let Some(offset) = next.take() {
            let Some(offset) = offset.checked_add(base) else {
                break;
            };
            if !visited.insert(offset) {
                break; // circular /Prev: everything reachable is already merged
            }
            let lazy_allowed = table.lazy_layers() < MAX_LAZY_LAYERS;
            let section =
                match self.read_section(offset, lazy_allowed, max_mapped, &mut stream_bytes) {
                    Ok(section) => section,
                    Err(e) if visited.len() == 1 => return Err(e),
                    Err(_) => {
                        table.incomplete = true;
                        break;
                    }
                };
            // Hybrid files (§7.5.8.4): objects hidden from old readers are free in the classic
            // section and in use in the stream, so the stream is consulted first.
            if let Some(value) = section.dict.get(b"XRefStm") {
                let hybrid = value
                    .as_i64()
                    .and_then(|v| u64::try_from(v).ok()?.checked_add(base))
                    .ok_or_else(|| parse_error("invalid /XRefStm"));
                match hybrid {
                    Ok(at) if !visited.insert(at) => {}
                    Ok(at) => match self.read_xref_stream(
                        at,
                        lazy_allowed,
                        max_mapped,
                        true,
                        &mut stream_bytes,
                    ) {
                        Ok(mut extra) => {
                            extra.dict = PdfDict::new();
                            table.push(extra, max_mapped)?;
                        }
                        Err(_) => table.incomplete = true,
                    },
                    Err(_) => table.incomplete = true,
                }
            }
            if let Some(prev) = section.dict.get(b"Prev") {
                next = prev.as_i64().and_then(|v| u64::try_from(v).ok());
                table.incomplete |= next.is_none();
            }
            table.push(section, max_mapped)?;
        }
        Ok(table)
    }

    fn read_section(
        &self,
        offset: u64,
        lazy_allowed: bool,
        max_mapped: usize,
        stream_bytes: &mut usize,
    ) -> NovaResult<Section> {
        let classic = self.lex_at(offset, &mut |lexer| {
            Ok((lexer.next_token()? == Token::Keyword(b"xref")).then(|| lexer.pos()))
        })?;
        match classic {
            Some(len) => self.read_classic(offset + len as u64, lazy_allowed, max_mapped),
            None => self.read_xref_stream(offset, lazy_allowed, max_mapped, false, stream_bytes),
        }
    }

    /// Classic section, from just after the `xref` keyword.
    fn read_classic(
        &self,
        mut pos: u64,
        lazy_allowed: bool,
        max_mapped: usize,
    ) -> NovaResult<Section> {
        let mut lazy = Vec::new();
        let mut map = HashMap::new();
        loop {
            let part = self.lex_at(pos, &mut |lexer| match lexer.next_token()? {
                Token::Keyword(b"trailer") => match parse_object(lexer, &self.budget)? {
                    PdfObj::Dict(dict) => Ok(Part::Trailer(dict)),
                    _ => Err(parse_error("trailer is not a dictionary")),
                },
                Token::Int(start) => {
                    let Token::Int(count) = lexer.next_token()? else {
                        return Err(parse_error("malformed xref subsection header"));
                    };
                    let (start, count) = subsection(start, count)?;
                    lexer.skip_whitespace();
                    Ok(Part::Subsection {
                        start,
                        count,
                        entries: lexer.pos(),
                    })
                }
                _ => Err(parse_error("malformed xref section")),
            })?;
            let (mut start, count, entries) = match part {
                Part::Trailer(dict) => {
                    // Order is irrelevant: subsections of one section never overlap (§7.5.4).
                    lazy.push(Layer::Map(map));
                    return Ok(Section { layers: lazy, dict });
                }
                Part::Subsection {
                    start,
                    count,
                    entries,
                } => (start, count, pos + entries as u64),
            };
            pos = entries;
            if count == 0 {
                continue;
            }
            // Some producers number from 1 a table that starts with the free-list head.
            if start == 1
                && self
                    .source
                    .window(entries, 18)?
                    .starts_with(b"0000000000 65535 f")
            {
                start = 0;
            }
            let start = start as u32; // validated by `subsection`
            if self.is_fixed_layout(entries, count)? {
                pos = entries + count * ENTRY_LEN;
                if lazy_allowed && lazy.len() < MAX_LAZY_LAYERS && count > SMALL_SECTION {
                    lazy.push(Layer::Classic {
                        start,
                        count,
                        offset: entries,
                    });
                    continue;
                }
                if self.map_fixed_entries(entries, start, count, max_mapped, &mut map)? {
                    continue;
                }
            }
            pos = self.map_loose_entries(entries, start, count, max_mapped, &mut map)?;
        }
    }

    /// Whether `count` 20-byte entries at `offset` fit in the file and end where the next
    /// subsection or the trailer begins. Each entry is still validated when it is read.
    fn is_fixed_layout(&self, offset: u64, count: u64) -> NovaResult<bool> {
        let Some(end) = count
            .checked_mul(ENTRY_LEN)
            .and_then(|len| len.checked_add(offset))
            .filter(|&end| end <= self.source.len())
        else {
            return Ok(false);
        };
        for at in [offset, end - ENTRY_LEN] {
            if classic_entry(&self.source.window(at, ENTRY_LEN as usize)?).is_none() {
                return Ok(false);
            }
        }
        let after = self.source.window(end, 64)?;
        let next = after.iter().take(64).find(|b| !is_whitespace(**b));
        Ok(next.is_none_or(|b| b.is_ascii_digit() || *b == b't'))
    }

    /// Reads fixed-layout entries into `map`. Returns false, possibly after adding some valid
    /// entries, if one is malformed.
    fn map_fixed_entries(
        &self,
        offset: u64,
        start: u32,
        count: u64,
        max_mapped: usize,
        map: &mut HashMap<u32, XrefEntry>,
    ) -> NovaResult<bool> {
        const BATCH: u64 = 4096;
        map.reserve((count.min(BATCH) as usize).min(max_mapped.saturating_sub(map.len())));
        let mut done = 0;
        while done < count {
            let batch = BATCH.min(count - done);
            let window = self
                .source
                .window(offset + done * ENTRY_LEN, (batch * ENTRY_LEN) as usize)?;
            for (i, bytes) in window
                .chunks_exact(ENTRY_LEN as usize)
                .take(batch as usize)
                .enumerate()
            {
                let Some(entry) = classic_entry(bytes) else {
                    return Ok(false);
                };
                insert_entry(map, start + (done + i as u64) as u32, entry, max_mapped)?;
            }
            done += batch;
        }
        Ok(true)
    }

    /// Token-based reading for entries that are not exactly 20 bytes long, or fewer than
    /// announced. Returns the position after the last entry.
    fn map_loose_entries(
        &self,
        mut pos: u64,
        start: u32,
        count: u64,
        max_mapped: usize,
        map: &mut HashMap<u32, XrefEntry>,
    ) -> NovaResult<u64> {
        const BATCH: u64 = 1024;
        let mut done = 0;
        while done < count {
            let batch = BATCH.min(count - done);
            let (entries, len) = self.lex_at(pos, &mut |lexer| {
                let mut entries = Vec::new();
                let mut end = 0;
                while (entries.len() as u64) < batch {
                    let Token::Int(offset) = lexer.next_token()? else {
                        break;
                    };
                    let Token::Int(gen_num) = lexer.next_token()? else {
                        return Err(parse_error("malformed xref entry"));
                    };
                    let kind = match lexer.next_token()? {
                        Token::Keyword(&[kind]) => kind,
                        Token::Int(_) => break, // that was the next subsection header
                        _ => return Err(parse_error("malformed xref entry")),
                    };
                    let entry = u64::try_from(offset)
                        .ok()
                        .zip(u64::try_from(gen_num).ok())
                        .and_then(|(offset, gen_num)| entry_from_fields(offset, gen_num, kind))
                        .ok_or_else(|| parse_error("malformed xref entry"))?;
                    entries.push(entry);
                    end = lexer.pos();
                }
                Ok((entries, end))
            })?;
            for (i, entry) in entries.iter().enumerate() {
                insert_entry(map, start + (done + i as u64) as u32, *entry, max_mapped)?;
            }
            pos += len as u64;
            if (entries.len() as u64) < batch {
                break;
            }
            done += batch;
        }
        Ok(pos)
    }

    /// Cross-reference stream (§7.5.8).
    fn read_xref_stream(
        &self,
        offset: u64,
        lazy_allowed: bool,
        max_mapped: usize,
        hybrid: bool,
        stream_bytes: &mut usize,
    ) -> NovaResult<Section> {
        // No table yet, so everything needed must be direct, as §7.5.8.2 requires.
        let none = XrefTable::default();
        let loaded = self.load_at(&none, offset).map_err(Miss::into_error)?;
        let Some((PdfObj::Stream(stream), _)) = loaded else {
            return Err(parse_error(format!(
                "no cross-reference section at offset {offset}"
            )));
        };
        let dict = &stream.dict;
        if dict.get(b"Type").and_then(PdfObj::as_name) != Some(b"XRef") {
            return Err(parse_error("cross-reference stream without /Type /XRef"));
        }
        let widths = xref_widths(dict)?;
        let row_len: usize = widths.iter().sum();
        let runs = xref_index(dict)?;
        let data = self.decode(&stream, &|o| Ok(o.clone()), 0)?;
        *stream_bytes = stream_bytes.saturating_add(data.len());
        if *stream_bytes > self.budget.max_memory_bytes {
            return Err(NovaError::LimitExceeded(
                "cross-reference streams too large".into(),
            ));
        }

        // Clamp to the rows actually present.
        let rows = (data.len() / row_len) as u64;
        let mut first_row = 0u64;
        let mut present = Vec::new();
        for (start, count) in runs {
            let count = count.min(rows - first_row);
            if count == 0 {
                continue;
            }
            present.push(Run {
                start: start as u32,
                count,
                first_row,
            });
            first_row += count;
        }
        let total = first_row;
        present.sort_by_key(|r| r.start);
        let overlapping = present
            .windows(2)
            .any(|w| u64::from(w[0].start) + w[0].count > u64::from(w[1].start));
        let table = StreamRows {
            runs: present,
            widths,
            data,
            ignore_free: hybrid,
        };
        let layer = if lazy_allowed && total > SMALL_SECTION && !overlapping {
            Layer::Stream(table)
        } else {
            let mut map = HashMap::with_capacity(total.min(SMALL_SECTION) as usize);
            for run in &table.runs {
                for i in 0..run.count {
                    match table.entry(run.first_row + i) {
                        Some(XrefEntry::Free) if hybrid => {}
                        Some(entry) => {
                            insert_entry(&mut map, run.start + i as u32, entry, max_mapped)?
                        }
                        None => break,
                    }
                }
            }
            Layer::Map(map)
        };
        Ok(Section {
            layers: vec![layer],
            dict: stream.dict,
        })
    }

    /// Position of the `%PDF-` header, which some files have after unrelated bytes.
    pub(crate) fn header_offset(&self) -> NovaResult<u64> {
        let head = self.source.window(0, 1024)?;
        let head = &head[..head.len().min(1024)];
        Ok(find_bytes(head, b"%PDF-").unwrap_or(0) as u64)
    }

    /// Dictionary of a trailer whose keyword ends at `offset`, if well formed.
    pub(crate) fn trailer_at(&self, offset: u64) -> Option<PdfDict> {
        let parsed = self.lex_at(offset, &mut |lexer| {
            let first = lexer.next_token()?;
            if first != Token::DictStart {
                return Err(parse_error("trailer is not a dictionary"));
            }
            parse_object_from(lexer, first, &self.budget, RefMode::Allow)
        });
        match parsed {
            Ok(PdfObj::Dict(dict)) => Some(dict),
            _ => None,
        }
    }
}

fn insert_entry(
    map: &mut HashMap<u32, XrefEntry>,
    num: u32,
    entry: XrefEntry,
    max_mapped: usize,
) -> NovaResult<()> {
    if map.len() >= max_mapped {
        return Err(NovaError::LimitExceeded("too many xref entries".into()));
    }
    map.entry(num).or_insert(entry);
    Ok(())
}

/// Validates a `start count` pair.
fn subsection(start: i64, count: i64) -> NovaResult<(u64, u64)> {
    let (Ok(start), Ok(count)) = (u64::try_from(start), u64::try_from(count)) else {
        return Err(parse_error("negative xref subsection"));
    };
    match start.checked_add(count) {
        Some(end) if start < OBJ_NUM_END && end <= OBJ_NUM_END => Ok((start, count)),
        _ => Err(parse_error(
            "xref subsection exceeds the object number range",
        )),
    }
}

/// `/W`: three field widths of at most eight bytes, not all zero.
fn xref_widths(dict: &PdfDict) -> NovaResult<[usize; 3]> {
    let invalid = || parse_error("invalid /W in cross-reference stream");
    let array = dict
        .get(b"W")
        .and_then(PdfObj::as_array)
        .ok_or_else(invalid)?;
    let mut widths = [0usize; 3];
    if array.len() != 3 {
        return Err(invalid());
    }
    for (slot, value) in widths.iter_mut().zip(array) {
        *slot = value
            .as_i64()
            .and_then(|w| usize::try_from(w).ok())
            .filter(|w| *w <= 8)
            .ok_or_else(invalid)?;
    }
    if widths[1] == 0 {
        return Err(invalid()); // covers all-zero rows; without field 2 nothing can be located
    }
    Ok(widths)
}

/// `/Index` pairs, defaulting to `[0 Size]`.
fn xref_index(dict: &PdfDict) -> NovaResult<Vec<(u64, u64)>> {
    let size = dict.get(b"Size").and_then(PdfObj::as_i64);
    let Some(index) = dict.get(b"Index") else {
        let size = size.ok_or_else(|| parse_error("cross-reference stream without /Size"))?;
        return Ok(vec![subsection(0, size)?]);
    };
    let invalid = || parse_error("invalid /Index in cross-reference stream");
    let array = index
        .as_array()
        .filter(|a| a.len() % 2 == 0)
        .ok_or_else(invalid)?;
    array
        .chunks_exact(2)
        .map(|pair| {
            let start = pair[0].as_i64().ok_or_else(invalid)?;
            let count = pair[1].as_i64().ok_or_else(invalid)?;
            subsection(start, count)
        })
        .collect()
}
