//! Rebuilds the cross-reference table of a damaged file by scanning it once for objects.
//!
//! The scan is linear in the file size: it only moves forward, and each `N G obj` header leads to
//! at most one inspection of the bytes up to its `stream` keyword.

use crate::lexer::{Lexer, is_regular, is_whitespace, parse_error, parse_object};
use crate::loader::Loader;
use crate::object::{ObjRef, PdfDict, PdfObj};
use crate::xref::{MAX_MAPPED_ENTRIES, XrefEntry, XrefTable};
use nova_core::{NovaError, NovaResult};
use std::collections::{HashMap, VecDeque};

const CHUNK: u64 = 1024 * 1024;
/// Context kept around each chunk: enough for `4294967295 65535 obj` with generous blanks.
const MARGIN: u64 = 64;
/// How many trailers, cross-reference streams or catalogs are remembered (the newest ones).
const MAX_CANDIDATES: usize = 64;
const MAX_STREAM_DICT: u64 = 1024 * 1024;

#[derive(Clone, Copy)]
struct Header {
    r: ObjRef,
    /// Offset of the object number.
    offset: u64,
    /// Offset just after `obj`.
    body: u64,
}

#[derive(Default)]
struct Scan {
    found: HashMap<u32, Header>,
    object_streams: Vec<Header>,
    trailers: VecDeque<(u64, PdfDict)>,
    trailer_offsets: VecDeque<u64>,
    catalogs: VecDeque<ObjRef>,
    /// Last header seen, until its `stream` keyword.
    current: Option<Header>,
    /// Headers seen after a `stream` whose end is unknown: discarded if `endstream` appears.
    tentative: Option<Vec<Header>>,
}

impl Scan {
    fn commit(&mut self) {
        for header in self.tentative.take().into_iter().flatten() {
            self.found.insert(header.r.obj_num, header);
        }
    }

    fn header(&mut self, header: Header) {
        self.current = Some(header);
        match &mut self.tentative {
            Some(pending) => pending.push(header),
            None => {
                self.found.insert(header.r.obj_num, header); // later definitions win
            }
        }
    }

    fn len(&self) -> usize {
        self.found.len() + self.tentative.as_ref().map_or(0, Vec::len)
    }
}

fn remember<T>(queue: &mut VecDeque<T>, value: T) {
    if queue.len() == MAX_CANDIDATES {
        queue.pop_front();
    }
    queue.push_back(value);
}

impl Loader {
    pub(crate) fn rebuild_xref(&self) -> NovaResult<XrefTable> {
        let scan = self.scan_objects()?;
        if scan.found.is_empty() {
            return Err(parse_error(
                "no objects found while rebuilding the xref table",
            ));
        }
        let entries = scan.found.values().map(|h| {
            (
                h.r.obj_num,
                XrefEntry::InFile {
                    offset: h.offset,
                    gen_num: h.r.gen_num,
                },
            )
        });
        let mut table = XrefTable::from_entries(entries.collect(), PdfDict::new());
        let hidden_catalog = self.add_compressed(&scan, &mut table);

        let mut trailers: Vec<(u64, PdfDict)> = scan.trailers.into_iter().collect();
        for offset in scan.trailer_offsets {
            trailers.extend(self.trailer_at(offset).map(|dict| (offset, dict)));
        }
        trailers.sort_by_key(|(offset, _)| *offset);
        let mut trailer = PdfDict::new();
        for (_, dict) in trailers.iter().rev() {
            for key in ["Root", "Info", "ID", "Encrypt"] {
                if let Some(value) = dict.get(key)
                    && !trailer.contains_key(key)
                {
                    trailer.insert(key, value.clone());
                }
            }
        }
        if !trailer.contains_key("Root")
            && let Some(root) = scan.catalogs.back().copied().or(hidden_catalog)
        {
            trailer.insert("Root", PdfObj::Ref(root));
        }
        table.trailer = trailer;
        Ok(table)
    }

    /// Adds the contents of every readable object stream; the newest definition of each object
    /// wins, judging by file position. Returns a catalog found inside one, if any.
    fn add_compressed(&self, scan: &Scan, table: &mut XrefTable) -> Option<ObjRef> {
        let mut catalog = None;
        let mut decoded = 0usize;
        let mut additions = HashMap::new();
        for container in &scan.object_streams {
            let num = container.r.obj_num;
            if scan
                .found
                .get(&num)
                .is_none_or(|h| h.offset != container.offset)
            {
                continue; // superseded by a later object with the same number
            }
            let Ok(stm) = self.object_stream(table, num) else {
                continue;
            };
            decoded = decoded.saturating_add(stm.decoded_len());
            if decoded > self.budget.max_memory_bytes {
                break;
            }
            for (index, &(object, _)) in stm.objects.iter().enumerate() {
                if scan
                    .found
                    .get(&object)
                    .is_some_and(|h| h.offset > container.offset)
                {
                    continue;
                }
                if additions.len() >= MAX_MAPPED_ENTRIES {
                    break;
                }
                additions.insert(
                    object,
                    XrefEntry::InStream {
                        container: num,
                        index: index as u32,
                    },
                );
            }
            if let Some(object) = stm.catalog_candidate() {
                catalog = Some(ObjRef::new(object, 0));
            }
        }
        for (object, entry) in additions {
            table.set(object, entry);
        }
        catalog
    }

    fn scan_objects(&self) -> NovaResult<Scan> {
        let max_objects = (self.budget.max_memory_bytes / 128).min(MAX_MAPPED_ENTRIES);
        let len = self.source.len();
        let mut scan = Scan::default();
        let mut pos = 0u64;
        while pos < len {
            let back = pos.min(MARGIN);
            let base = pos - back;
            let window = self.source.window(base, (back + CHUNK + MARGIN) as usize)?;
            let stop = (back + CHUNK.min(len - pos)) as usize;
            let mut i = back as usize;
            let mut resume = None;
            while i < stop {
                let rest = &window[i..];
                match rest[0] {
                    b'o' if rest.starts_with(b"obj") => {
                        if !rest.get(3).is_some_and(u8::is_ascii_alphabetic)
                            && let Some((r, start)) =
                                header_before(&window[i.saturating_sub(MARGIN as usize)..i])
                        {
                            let at = base + i as u64;
                            scan.header(Header {
                                r,
                                offset: at - start as u64,
                                body: at + 3,
                            });
                            if scan.len() > max_objects {
                                return Err(NovaError::LimitExceeded(
                                    "too many objects in file".into(),
                                ));
                            }
                        }
                        i += 3;
                    }
                    b'e' if rest.starts_with(b"endstream") => {
                        if scan.tentative.take().is_some() {
                            scan.current = None;
                        }
                        i += 9;
                    }
                    b's' if rest.starts_with(b"stream") => {
                        i += 6;
                        if let Some(end) = self.scan_stream(&mut scan, base + i as u64)? {
                            // The data was skipped as a whole thanks to a verified /Length.
                            i = match usize::try_from(end - base) {
                                Ok(next) if next < stop => next,
                                _ => {
                                    resume = Some(end);
                                    break;
                                }
                            };
                        }
                    }
                    b't' if scan.tentative.is_none() && rest.starts_with(b"trailer") => {
                        i += 7;
                        remember(&mut scan.trailer_offsets, base + i as u64);
                    }
                    b'/' if scan.tentative.is_none() && rest.starts_with(b"/Catalog") => {
                        i += 8;
                        if let Some(header) = scan.current {
                            remember(&mut scan.catalogs, header.r);
                        }
                    }
                    _ => i += 1,
                }
            }
            pos = resume.unwrap_or(base + i as u64);
        }
        scan.commit();
        Ok(scan)
    }

    /// Handles a `stream` keyword ending at `keyword_end`. Returns the end of the stream data if
    /// a direct `/Length` leads exactly to `endstream`.
    fn scan_stream(&self, scan: &mut Scan, keyword_end: u64) -> NovaResult<Option<u64>> {
        let Some(header) = scan.current.take() else {
            return Ok(None);
        };
        // These ranges never overlap between headers, which keeps the whole scan linear.
        let size = keyword_end - header.body;
        if size > MAX_STREAM_DICT {
            return Ok(None);
        }
        let window = self.source.window(header.body, size as usize + 2)?;
        let text = &window[..window.len().min(size as usize + 2)];
        let mut lexer = Lexer::new(text);
        let dict = match parse_object(&mut lexer, &self.budget) {
            Ok(PdfObj::Dict(dict)) if lexer.enter_stream() => dict,
            _ => return Ok(None), // the word was not a stream keyword
        };
        // A complete stream object: whatever preceded it was not inside another stream.
        scan.commit();
        match dict.get(b"Type").and_then(PdfObj::as_name) {
            Some(b"ObjStm") => scan.object_streams.push(header),
            Some(b"XRef") => remember(&mut scan.trailers, (header.offset, dict.clone())),
            _ => {}
        }
        let data = header.body + lexer.pos() as u64;
        let end = dict
            .get(b"Length")
            .and_then(PdfObj::as_i64)
            .and_then(|n| u64::try_from(n).ok()?.checked_add(data))
            .filter(|&end| end <= self.source.len());
        if let Some(end) = end {
            let tail = self.source.window(end, 16)?;
            let blanks = tail
                .iter()
                .take(4)
                .take_while(|b| is_whitespace(**b))
                .count();
            if tail[blanks..].starts_with(b"endstream") {
                return Ok(Some(end));
            }
        }
        scan.tentative = Some(Vec::new());
        Ok(None)
    }
}

/// Parses `N G ` at the end of `before` (the bytes preceding `obj`). Returns the reference and
/// the distance from the object number to the end of `before`.
fn header_before(before: &[u8]) -> Option<(ObjRef, usize)> {
    let blanks = |s: &[u8]| s.iter().rev().take_while(|b| is_whitespace(**b)).count();
    let number = |s: &[u8]| -> Option<(u64, usize)> {
        let digits = s.iter().rev().take_while(|b| b.is_ascii_digit()).count();
        if digits == 0 || digits > 10 {
            return None;
        }
        let value = s[s.len() - digits..]
            .iter()
            .fold(0u64, |acc, b| acc * 10 + u64::from(b - b'0'));
        Some((value, digits))
    };
    let mut rest = before;
    rest = &rest[..rest.len() - blanks(rest)];
    let (gen_num, digits) = number(rest)?;
    rest = &rest[..rest.len() - digits];
    let gap = blanks(rest);
    if gap == 0 {
        return None;
    }
    rest = &rest[..rest.len() - gap];
    let (obj_num, digits) = number(rest)?;
    rest = &rest[..rest.len() - digits];
    // `endobj12 0 obj` is tolerated; `1.5 0 obj` or `-3 0 obj` are not headers.
    if rest
        .last()
        .is_some_and(|b| is_regular(*b) && !b.is_ascii_alphabetic())
        || obj_num == 0
    {
        return None;
    }
    let r = ObjRef::new(u32::try_from(obj_num).ok()?, u16::try_from(gen_num).ok()?);
    Some((r, before.len() - rest.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_lookback() {
        let check = |s: &[u8]| header_before(s).map(|(r, n)| (r.obj_num, r.gen_num, n));
        assert_eq!(check(b"12 0 "), Some((12, 0, 5)));
        assert_eq!(check(b"endobj\n12 3\r\n"), Some((12, 3, 6)));
        assert_eq!(check(b"endobj12 0 "), Some((12, 0, 5)));
        assert_eq!(check(b"end"), None);
        assert_eq!(check(b"12 "), None);
        assert_eq!(check(b"-1 0 "), None);
        assert_eq!(check(b"99999999999 0 "), None);
        assert_eq!(check(b"4294967296 0 "), None);
        assert_eq!(check(b"1 65536 "), None);
        assert_eq!(check(b"0 0 "), None);
        assert_eq!(check(b""), None);
    }
}
