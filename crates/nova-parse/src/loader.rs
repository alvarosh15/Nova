//! Reads individual objects given a cross-reference table: object headers, stream extents and
//! compressed object streams. Holds no document-level policy (see `doc.rs`).

use crate::cache::GenCache;
use crate::crypt::SecurityState;
use crate::decode::StreamDecoder;
use crate::lexer::{Lexer, RefMode, Token, parse_error, parse_object_from};
use crate::object::{ObjRef, PdfDict, PdfObj, PdfStream};
use crate::source::{PdfSource, find_bytes};
use crate::xref::{XrefEntry, XrefTable};
use nova_core::{Budget, NovaError, NovaResult};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// First guess of an object's size; grows geometrically while the lexer runs out of bytes.
const INITIAL_WINDOW: usize = 1024;
/// Maximum decoded size of any single `/ObjStm` stream (guards against single-stream inflation bombs).
const MAX_OBJSTM_DECODE: usize = 64 * 1024 * 1024;
/// Total decoded `/ObjStm` cache capacity (`GenCache` keeps up to half in each generation, so
/// 1 GiB holds ~512 MiB of active working-set streams without thrashing on million-page trees).
const MAX_OBJSTM_CACHE: usize = 1024 * 1024 * 1024;
const PROBE_BYTES: usize = 512 * 1024;
const MAX_FILTERS: usize = 32;

/// Why an object could not be read.
pub(crate) enum Miss {
    /// The cross-reference entry is wrong: rebuilding the table may help.
    BadXref(NovaError),
    /// The object itself is unusable.
    Fail(NovaError),
}

impl From<NovaError> for Miss {
    fn from(e: NovaError) -> Self {
        Self::Fail(e)
    }
}

impl Miss {
    pub(crate) fn into_error(self) -> NovaError {
        match self {
            Self::BadXref(e) | Self::Fail(e) => e,
        }
    }
}

/// `Ok(None)` means the object does not exist, i.e. it is the null object (§7.3.10).
pub(crate) type Located<T> = Result<Option<T>, Miss>;

/// A parsed object and its approximate size in bytes.
pub(crate) type Loaded = (PdfObj, usize);

/// Callback over an object's bytes. The second argument is the file offset of the lexer's
/// buffer, or `None` inside an object stream. May run more than once, on ever larger buffers.
type OnObject<'f, T> = dyn FnMut(&mut Lexer<'_>, Option<u64>) -> NovaResult<T> + 'f;

pub(crate) struct Loader {
    pub(crate) source: PdfSource,
    pub(crate) decoder: Arc<dyn StreamDecoder>,
    pub(crate) budget: Budget,
    /// Document security state (set once `/Encrypt` is resolved in `PdfDoc::adopt`).
    pub(crate) security: Mutex<SecurityState>,
    /// Decoded object streams, keyed by file offset of the container.
    objstms: Mutex<GenCache<u64, Arc<ObjStm>>>,
    /// `from -> next endstream` results, so repeated fallback scans stay linear overall.
    endstreams: Mutex<BTreeMap<u64, Option<u64>>>,
}

/// Decoded object stream (§7.5.7).
pub(crate) struct ObjStm {
    /// Decoded body starting at `/First` (the ASCII header prefix is discarded).
    data: Box<[u8]>,
    /// `(object number, offset in data)` in stream order.
    pub(crate) objects: Box<[(u32, u32)]>,
    /// Indices into `objects` sorted by object number; built lazily if an xref index misses.
    by_number: OnceLock<Box<[u32]>>,
}

impl ObjStm {
    /// Object `num`, expected at `index`; falls back to a search if the index is wrong.
    fn locate(&self, num: u32, index: u32) -> Option<&[u8]> {
        let offset = match self.objects.get(index as usize) {
            Some(&(n, offset)) if n == num => offset,
            _ => {
                let by_number = self.by_number.get_or_init(|| {
                    let mut idx: Vec<u32> = (0..self.objects.len() as u32).collect();
                    idx.sort_by_key(|&i| self.objects[i as usize].0);
                    idx.into_boxed_slice()
                });
                let i = by_number
                    .binary_search_by_key(&num, |&i| self.objects[i as usize].0)
                    .ok()?;
                self.objects[by_number[i] as usize].1
            }
        };
        self.data.get(offset as usize..)
    }

    pub(crate) fn body_at(&self, offset: u32) -> Option<&[u8]> {
        self.data.get(offset as usize..)
    }

    pub(crate) fn decoded_len(&self) -> usize {
        self.data.len()
    }

    /// Number of the object whose text contains the last `/Catalog` name.
    pub(crate) fn catalog_candidate(&self) -> Option<u32> {
        let mut at = None;
        let mut from = 0;
        while let Some(i) = find_bytes(&self.data[from..], b"/Catalog") {
            at = Some(from + i);
            from += i + 8;
        }
        let at = at?;
        let before = self
            .objects
            .iter()
            .filter(|(_, offset)| (*offset as usize) <= at);
        before
            .max_by_key(|(_, offset)| *offset)
            .map(|(num, _)| *num)
    }
}

impl Loader {
    pub(crate) fn new(source: PdfSource, decoder: Arc<dyn StreamDecoder>, budget: Budget) -> Self {
        Self {
            source,
            decoder,
            budget,
            security: Mutex::new(SecurityState::None),
            objstms: Mutex::new(GenCache::new(
                (budget.max_memory_bytes / 2).min(MAX_OBJSTM_CACHE),
            )),
            endstreams: Mutex::new(BTreeMap::new()),
        }
    }

    /// Runs `f` on a lexer at `offset`, retrying with a larger view whenever the outcome depended
    /// on bytes past the end of the current one. Total bytes read stay within a constant factor
    /// of what `f` consumes.
    pub(crate) fn lex_at<T>(
        &self,
        offset: u64,
        f: &mut dyn FnMut(&mut Lexer<'_>) -> NovaResult<T>,
    ) -> NovaResult<T> {
        let mut want = INITIAL_WINDOW;
        loop {
            let window = self.source.window(offset, want)?;
            let mut lexer = Lexer::new(&window);
            let result = f(&mut lexer);
            let truncated = lexer.hit_end() && !window.at_eof();
            if truncated && !matches!(result, Err(NovaError::LimitExceeded(_))) {
                want = window.len().max(want).saturating_mul(8);
                continue;
            }
            return result;
        }
    }

    /// Runs `f` on the body of the object whose `N G obj` header is at `offset`.
    fn object_at<T>(
        &self,
        offset: u64,
        expected: Option<u32>,
        f: &mut OnObject<'_, T>,
    ) -> Located<T> {
        let found = self.lex_at(offset, &mut |lexer| {
            let header = (lexer.next_token(), lexer.next_token(), lexer.next_token());
            let (Ok(Token::Int(num)), Ok(Token::Int(_)), Ok(Token::Keyword(b"obj"))) = header
            else {
                return Ok(None);
            };
            if expected.is_some_and(|n| i64::from(n) != num) {
                return Ok(None);
            }
            f(lexer, Some(offset)).map(Some)
        })?;
        match found {
            Some(value) => Ok(Some(value)),
            None => Err(Miss::BadXref(parse_error(match expected {
                Some(n) => format!("object {n} not found at offset {offset}"),
                None => format!("no object at offset {offset}"),
            }))),
        }
    }

    /// Runs `f` on the body of object `r`. `objstm` permits looking inside object streams, which
    /// is off while reading an object stream itself (§7.5.7), making recursion impossible.
    pub(crate) fn with_object<T>(
        &self,
        table: &XrefTable,
        r: ObjRef,
        objstm: bool,
        f: &mut OnObject<'_, T>,
    ) -> Located<T> {
        match table.lookup(self, r.obj_num)? {
            None | Some(XrefEntry::Free) => Ok(None),
            Some(XrefEntry::InFile { offset, gen_num }) => {
                if gen_num != r.gen_num {
                    return Ok(None);
                }
                self.object_at(offset, Some(r.obj_num), f)
            }
            Some(XrefEntry::InStream { container, index }) => {
                if r.gen_num != 0 {
                    return Ok(None);
                }
                if !objstm {
                    return Err(Miss::BadXref(parse_error(format!(
                        "object {} may not be stored in an object stream",
                        r.obj_num
                    ))));
                }
                let stm = self.object_stream(table, container)?;
                let body = stm.locate(r.obj_num, index).ok_or_else(|| {
                    Miss::BadXref(parse_error(format!(
                        "object {} is not in object stream {container}",
                        r.obj_num
                    )))
                })?;
                Ok(Some(f(&mut Lexer::new(body), None)?))
            }
        }
    }

    /// Fully parses object `r`.
    pub(crate) fn load(&self, table: &XrefTable, r: ObjRef, objstm: bool) -> Located<Loaded> {
        let mut from_objstm = false;
        let parsed = self.with_object(table, r, objstm, &mut |lx, base| {
            from_objstm = base.is_none();
            self.parse_body(lx, base)
        })?;
        parsed
            .map(|p| self.finish(table, p, objstm, Some(r), from_objstm))
            .transpose()
    }

    /// Fully parses the object whose header is at `offset`, whatever its number.
    pub(crate) fn load_at(&self, table: &XrefTable, offset: u64) -> Located<Loaded> {
        let parsed = self.object_at(offset, None, &mut |lx, base| self.parse_body(lx, base))?;
        parsed
            .map(|p| self.finish(table, p, false, None, false))
            .transpose()
    }

    /// Object body, plus the offset of its stream data if it is a stream.
    fn parse_body(
        &self,
        lx: &mut Lexer<'_>,
        base: Option<u64>,
    ) -> NovaResult<(PdfObj, Option<u64>, usize)> {
        let start = lx.pos();
        let first = lx.next_token()?;
        if first == Token::Keyword(b"endobj") {
            return Ok((PdfObj::Null, None, 0));
        }
        let object = parse_object_from(lx, first, &self.budget, RefMode::Allow)?;
        let weight = lx.pos() - start;
        let data = match (&object, base) {
            (PdfObj::Dict(_), Some(base)) if lx.enter_stream() => Some(base + lx.pos() as u64),
            _ => None,
        };
        Ok((object, data, weight))
    }

    fn finish(
        &self,
        table: &XrefTable,
        (object, data, source_len): (PdfObj, Option<u64>, usize),
        objstm: bool,
        obj_ref: Option<ObjRef>,
        from_objstm: bool,
    ) -> Result<Loaded, Miss> {
        // In memory, small tokens such as `1 ` expand to a whole `PdfObj`.
        let weight = source_len.saturating_mul(12).saturating_add(128);
        let mut out = if let (PdfObj::Dict(dict), Some(data_offset)) = (&object, data) {
            let length = match dict.get(b"Length") {
                Some(PdfObj::Ref(r)) => self.load_int(table, *r, objstm),
                Some(other) => other.as_i64(),
                None => None,
            };
            let length = length.and_then(|n| u64::try_from(n).ok());
            let data_len = self.stream_extent(data_offset, length)?;
            PdfObj::Stream(PdfStream {
                dict: dict.clone(),
                data_offset,
                data_len,
                obj_ref,
            })
        } else {
            object
        };

        // Decrypt strings in direct/indirect file objects (objects inside an ObjStm are
        // decrypted as part of the ObjStm stream itself per ISO 32000-1 §7.6.1).
        if !from_objstm
            && let Some(r) = obj_ref
            && let SecurityState::Active(sec) = self.security_state()
        {
            sec.decrypt_object(&mut out, r, self.budget.max_recursion_depth)?;
        }

        Ok((out, weight))
    }

    pub(crate) fn security_state(&self) -> SecurityState {
        self.security
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn set_security(&self, sec: SecurityState) {
        *self.security.lock().unwrap_or_else(PoisonError::into_inner) = sec;
    }

    /// Integer object used as an indirect `/Length`. Never parses streams, so cannot recurse.
    fn load_int(&self, table: &XrefTable, r: ObjRef, objstm: bool) -> Option<i64> {
        self.with_object(table, r, objstm, &mut |lx, _| {
            Ok(match lx.next_token()? {
                Token::Int(n) => Some(n),
                _ => None,
            })
        })
        .ok()
        .flatten()
        .flatten()
    }

    /// Validates `/Length` against the `endstream` keyword, or finds that keyword by scanning
    /// when the value is missing or wrong. Never extends past the end of the file.
    fn stream_extent(&self, data: u64, length: Option<u64>) -> NovaResult<u64> {
        let available = self.source.len().saturating_sub(data);
        let length = length.filter(|&n| n <= available);
        if let Some(n) = length {
            let tail = self.source.window(data + n, 32)?;
            let skipped = tail
                .iter()
                .take(16)
                .take_while(|b| crate::lexer::is_whitespace(**b));
            let tail = &tail[skipped.count()..];
            if tail.starts_with(b"endstream") || tail.starts_with(b"endobj") {
                return Ok(n);
            }
        }
        let Some(end) = self.next_endstream(data)? else {
            return Ok(length.unwrap_or(available));
        };
        // The end-of-line marker before `endstream` is not part of the data.
        let before = end.saturating_sub(2).max(data);
        let tail = self.source.window(before, 2)?;
        let eol = match &tail[..(end - before) as usize] {
            b"\r\n" => 2,
            [.., b'\n' | b'\r'] => 1,
            _ => 0,
        };
        Ok(end - eol - data)
    }

    fn next_endstream(&self, from: u64) -> NovaResult<Option<u64>> {
        const KEYWORD: &[u8] = b"endstream";
        let mut memo = self
            .endstreams
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some((_, &found)) = memo.range(..=from).next_back()
            && found.is_none_or(|end| end >= from)
        {
            return Ok(found);
        }
        let known = memo
            .range(from..)
            .next()
            .map(|(&start, &found)| (start, found));
        let limit = known.map_or(u64::MAX, |(start, _)| start + KEYWORD.len() as u64 - 1);
        let found = match (self.source.find(KEYWORD, from, limit)?, known) {
            (Some(end), _) => Some(end),
            (None, Some((start, found))) => {
                memo.remove(&start); // superseded by the wider range
                found
            }
            (None, None) => None,
        };
        memo.insert(from, found);
        Ok(found)
    }

    pub(crate) fn probe_limit(&self) -> usize {
        (self.budget.max_memory_bytes / 2).min(MAX_OBJSTM_CACHE) / PROBE_BYTES
    }

    /// Speculation must not churn the normal cache, trigger repair, chase
    /// indirect lengths or run an arbitrary filter chain. Restrict it to
    /// small, self-contained Flate streams with a verified direct length.
    pub(crate) fn probe_container(&self, table: &XrefTable, container: u32) -> Option<Arc<ObjStm>> {
        let XrefEntry::InFile { offset, .. } = table.lookup(self, container).ok()?? else {
            return None;
        };
        if let Some(stm) = self
            .objstms
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&offset)
        {
            return (stm.data.len() <= PROBE_BYTES && stm.objects.len() <= 8192).then_some(stm);
        }
        let window = self.source.window(offset, INITIAL_WINDOW).ok()?;
        let mut lx = Lexer::new(&window[..window.len().min(INITIAL_WINDOW)]);
        if lx.next_token().ok()? != Token::Int(i64::from(container))
            || !matches!(lx.next_token(), Ok(Token::Int(_)))
            || lx.next_token().ok()? != Token::Keyword(b"obj")
        {
            return None;
        }
        let (PdfObj::Dict(dict), Some(data_offset), _) =
            self.parse_body(&mut lx, Some(offset)).ok()?
        else {
            return None;
        };
        let int = |key: &str| usize::try_from(dict.get(key)?.as_i64()?).ok();
        let (count, first, len) = (int("N")?, int("First")?, int("Length")?);
        if !(2..=8192).contains(&count)
            || first > PROBE_BYTES
            || len > PROBE_BYTES
            || dict.get("Type")?.as_name()? != b"ObjStm"
            || dict.get("Filter")?.as_name()? != b"FlateDecode"
            || dict.contains_key("DecodeParms")
            || dict.contains_key("F")
            || !matches!(self.security_state(), SecurityState::None)
        {
            return None;
        }
        let tail = self
            .source
            .window(data_offset.checked_add(len as u64)?, 32)
            .ok()?;
        let skip = tail
            .iter()
            .take(16)
            .take_while(|b| crate::lexer::is_whitespace(**b))
            .count();
        if !tail[skip..].starts_with(b"endstream") {
            return None;
        }
        let stream = PdfStream {
            dict,
            data_offset,
            data_len: len as u64,
            obj_ref: Some(ObjRef::new(container, 0)),
        };
        let limit = PROBE_BYTES
            .min(MAX_OBJSTM_DECODE)
            .min(self.budget.max_memory_bytes / 2);
        let data = self
            .decode_bounded(&stream, &|o| Ok(o.clone()), 0, limit)
            .ok()?;
        Some(Arc::new(parse_object_stream(data, count, first).ok()?))
    }

    /// Decoded object stream `container`.
    pub(crate) fn object_stream(
        &self,
        table: &XrefTable,
        container: u32,
    ) -> Result<Arc<ObjStm>, Miss> {
        let bad =
            |what: &str| Miss::BadXref(parse_error(format!("object stream {container}: {what}")));
        let Some(XrefEntry::InFile { offset, .. }) = table.lookup(self, container)? else {
            return Err(bad("container is not a regular object"));
        };
        let lock = || self.objstms.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(stm) = lock().get(&offset) {
            return Ok(stm);
        }
        let loaded = self.object_at(offset, Some(container), &mut |lx, base| {
            self.parse_body(lx, base)
        })?;
        let object = match loaded {
            Some(parsed) => {
                self.finish(table, parsed, false, Some(ObjRef::new(container, 0)), false)?
                    .0
            }
            None => PdfObj::Null,
        };
        let stream = object
            .as_stream()
            .ok_or_else(|| bad("container is not a stream"))?;
        if stream
            .dict
            .get(b"Type")
            .is_some_and(|t| t.as_name() != Some(b"ObjStm"))
        {
            return Err(bad("container has another /Type"));
        }
        let resolve = |o: &PdfObj| match o {
            PdfObj::Ref(r) => match self.load(table, *r, false) {
                Ok(found) => Ok(found.map_or(PdfObj::Null, |(object, _)| object)),
                Err(miss) => Err(miss.into_error()),
            },
            other => Ok(other.clone()),
        };
        let int = |key: &str| -> NovaResult<usize> {
            let value = stream.dict.get(key).map(&resolve).transpose()?;
            value
                .and_then(|v| v.as_i64())
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| parse_error(format!("object stream {container}: invalid /{key}")))
        };
        let (count, first) = (int("N")?, int("First")?);
        // Cap each individual object stream decode independently of the total cache capacity.
        let limit = (self.budget.max_memory_bytes / 2).min(MAX_OBJSTM_DECODE);
        let data = match self.object_prefix(stream, count, first, limit) {
            Some(data) => data,
            None => self.decode_bounded(stream, &resolve, 0, limit)?,
        };
        let stm = Arc::new(parse_object_stream(data, count, first)?);
        let weight = stm.data.len() + stm.objects.len() * size_of::<(u32, u32)>() + 64;
        lock().insert(offset, Arc::clone(&stm), weight);
        Ok(stm)
    }

    /// A single self-delimiting object needs no trailing padding (§7.5.7).
    /// Probe a small window only. Other filters, longer bodies and incomplete
    /// tokens go through the ordinary decoder and its full validation.
    fn object_prefix(
        &self,
        stream: &PdfStream,
        count: usize,
        first: usize,
        limit: usize,
    ) -> Option<Vec<u8>> {
        use std::io::Read;
        const WINDOW: usize = 4096;
        if count != 1
            || first >= WINDOW
            || limit.min(self.budget.max_stream_output_bytes) < WINDOW
            || stream.data_len < WINDOW as u64
            || !matches!(self.security_state(), SecurityState::None)
            || stream.dict.contains_key("F")
            || stream.dict.contains_key("DecodeParms")
            || stream.dict.get("Filter")?.as_name()? != b"FlateDecode"
        {
            return None;
        }
        let raw =
            crate::source::StreamReader::new(&self.source, stream.data_offset, stream.data_len);
        let mut data = vec![0; WINDOW];
        nova_codec::FlateDecoder::new(raw, limit)
            .read_exact(&mut data)
            .ok()?;
        let mut header = Lexer::new(&data[..first]);
        let (Token::Int(_), Token::Int(0)) = (header.next_token().ok()?, header.next_token().ok()?)
        else {
            return None;
        };
        let mut lexer = Lexer::new(&data[first..]);
        self.parse_body(&mut lexer, None).ok()?;
        if lexer.hit_end() {
            return None;
        }
        Some(data)
    }

    /// Raw bytes of a stream, bounded by the memory budget.
    pub(crate) fn raw_bytes(&self, stream: &PdfStream) -> NovaResult<Vec<u8>> {
        let len = usize::try_from(stream.data_len)
            .map_err(|_| NovaError::LimitExceeded("stream too large".into()))?;
        self.source.read_range(stream.data_offset, len)
    }

    /// Stream bytes after applying all its filters (§7.3.8.2, §7.4).
    pub(crate) fn decode(
        &self,
        stream: &PdfStream,
        resolve: &dyn Fn(&PdfObj) -> NovaResult<PdfObj>,
        depth: usize,
    ) -> NovaResult<Vec<u8>> {
        self.decode_bounded(stream, resolve, depth, self.budget.max_stream_output_bytes)
    }

    fn decode_bounded(
        &self,
        stream: &PdfStream,
        resolve: &dyn Fn(&PdfObj) -> NovaResult<PdfObj>,
        depth: usize,
        limit: usize,
    ) -> NovaResult<Vec<u8>> {
        if stream.dict.contains_key(b"F") {
            return Err(NovaError::Unsupported(
                "stream data in an external file".into(),
            ));
        }
        let (names, parms) = self.filters(&stream.dict, resolve, depth)?;
        let max_output = self.budget.max_stream_output_bytes.min(limit);
        let too_long =
            || NovaError::LimitExceeded(format!("stream decodes to more than {max_output} bytes"));
        let names_ref: Vec<&[u8]> = names.iter().map(Vec::as_slice).collect();
        let parms_ref: Vec<Option<&PdfDict>> = parms.iter().map(Option::as_ref).collect();
        // Strip leading /Crypt filter (already handled by `decrypt_stream_bytes` below).
        let (f_names, f_parms) = if names_ref.first().copied() == Some(b"Crypt") {
            (&names_ref[1..], &parms_ref[1..])
        } else {
            (names_ref.as_slice(), parms_ref.as_slice())
        };
        if names_ref.is_empty() && stream.data_len > max_output as u64 {
            return Err(too_long());
        }
        // Sole /Crypt streams produce at most their raw ciphertext length (AES-CBC may add up to
        // 32 bytes of IV + padding, so reject obviously oversized payloads before reading).
        if f_names.is_empty() && stream.data_len > (max_output as u64).saturating_add(32) {
            return Err(too_long());
        }
        let mut raw = self.raw_bytes(stream)?;
        let security = self.security_state();
        if let SecurityState::Active(ref sec) = security {
            raw = sec.decrypt_stream_bytes(stream, raw, &names_ref, &parms_ref)?;
        }
        if f_names.is_empty() {
            if raw.len() > max_output {
                return Err(too_long());
            }
            return Ok(raw);
        }
        let decoded = match self.decoder.decode_stream(
            &raw,
            f_names,
            f_parms,
            &Budget {
                max_stream_output_bytes: max_output,
                ..self.budget
            },
        ) {
            Ok(decoded) => decoded,
            // When `/Encrypt` itself was syntactically damaged or not a dictionary, streams may
            // still contain undecrypted ciphertext that fails filter decoding; yield empty bytes
            // rather than aborting page rendering, while preserving limit/I/O errors.
            Err(NovaError::Codec(_)) if matches!(security, SecurityState::Damaged) => {
                return Ok(Vec::new());
            }
            Err(e) => return Err(e),
        };
        if decoded.len() > max_output {
            return Err(too_long());
        }
        Ok(decoded)
    }

    #[allow(clippy::type_complexity)]
    fn filters(
        &self,
        dict: &PdfDict,
        resolve: &dyn Fn(&PdfObj) -> NovaResult<PdfObj>,
        depth: usize,
    ) -> NovaResult<(Vec<Vec<u8>>, Vec<Option<PdfDict>>)> {
        let get = |key: &[u8]| dict.get(key).map_or(Ok(PdfObj::Null), resolve);
        let invalid = || parse_error("invalid /Filter entry");
        let filters = match get(b"Filter")? {
            PdfObj::Null => return Ok((Vec::new(), Vec::new())),
            PdfObj::Array(items) => items,
            single => vec![single],
        };
        if filters.len() > MAX_FILTERS {
            return Err(NovaError::LimitExceeded("too many stream filters".into()));
        }
        let mut names = Vec::with_capacity(filters.len());
        for filter in &filters {
            match resolve(filter)? {
                PdfObj::Name(name) => names.push(name),
                _ => return Err(invalid()),
            }
        }
        let given = match get(b"DecodeParms")? {
            PdfObj::Array(items) => items,
            single => vec![single],
        };
        let mut parms = Vec::with_capacity(names.len());
        let mut decoded_streams: HashMap<ObjRef, Vec<u8>> = HashMap::new();
        let mut total_param_bytes = 0usize;
        let max_param_bytes = self.budget.max_stream_output_bytes;
        for (i, filter_name) in names.iter().enumerate() {
            let entry = given.get(i).map_or(Ok(PdfObj::Null), resolve)?;
            let PdfObj::Dict(entry) = entry else {
                parms.push(None);
                continue;
            };
            let is_jbig2 = filter_name.as_slice() == b"JBIG2Decode";
            let mut pairs = Vec::with_capacity(entry.len());
            for (key, raw_value) in entry.iter() {
                let needs_stream_decode = is_jbig2 && key == b"JBIG2Globals";
                let value = match resolve(raw_value)? {
                    PdfObj::Stream(inner) if needs_stream_decode => {
                        if depth != 0 {
                            return Err(parse_error("nested streams in decode parameters"));
                        }
                        let bytes = if let Some(obj_ref) = raw_value.as_ref() {
                            if let Some(cached) = decoded_streams.get(&obj_ref) {
                                cached.clone()
                            } else {
                                let decoded = self.decode(&inner, resolve, depth + 1)?;
                                decoded_streams.insert(obj_ref, decoded.clone());
                                decoded
                            }
                        } else {
                            self.decode(&inner, resolve, depth + 1)?
                        };
                        total_param_bytes = total_param_bytes
                            .checked_add(bytes.len())
                            .filter(|&n| n <= max_param_bytes)
                            .ok_or_else(|| {
                                NovaError::LimitExceeded(format!(
                                    "decode parameters exceed {max_param_bytes} bytes"
                                ))
                            })?;
                        PdfObj::String(bytes)
                    }
                    other => other,
                };
                pairs.push((key.to_vec(), value));
            }
            parms.push(Some(PdfDict::from_pairs(pairs)));
        }
        Ok((names, parms))
    }
}

/// Fast parser for standard object stream headers containing only whitespace and decimal integers.
/// Returns `None` on any comment or unusual token so the caller falls back to `Lexer`.
fn parse_objstm_header_fast(
    header: &[u8],
    count: usize,
    body_len: usize,
) -> Option<Vec<(u32, u32)>> {
    let mut objects = Vec::with_capacity(count);
    let mut pos = 0usize;
    let parse_u32 = |pos: &mut usize| -> Option<u32> {
        while let Some(&b) = header.get(*pos) {
            if crate::lexer::is_whitespace(b) {
                *pos += 1;
            } else {
                break;
            }
        }
        let start = *pos;
        let mut val = 0u64;
        while let Some(&b) = header.get(*pos) {
            if b.is_ascii_digit() {
                val = val.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
                *pos += 1;
            } else if crate::lexer::is_whitespace(b) {
                break;
            } else {
                return None;
            }
        }
        if *pos == start {
            return None;
        }
        u32::try_from(val).ok()
    };
    for _ in 0..count {
        let num = parse_u32(&mut pos)?;
        let offset = parse_u32(&mut pos)?;
        if offset as usize > body_len {
            return None;
        }
        objects.push((num, offset));
    }
    Some(objects)
}

/// Parses the `N` pairs of integers at the start of a decoded object stream.
fn parse_object_stream(data: Vec<u8>, count: usize, first: usize) -> NovaResult<ObjStm> {
    if first > data.len() {
        return Err(parse_error(
            "object stream /First is past the end of its data",
        ));
    }
    // Each pair takes at least four bytes (`1 0 `), except that the last blank is optional.
    if count > (first + 1) / 4 {
        return Err(parse_error("object stream /N does not fit before /First"));
    }
    let body_len = data.len() - first;
    if u32::try_from(body_len).is_err() {
        return Err(NovaError::LimitExceeded("object stream too large".into()));
    }
    let objects = match parse_objstm_header_fast(&data[..first], count, body_len) {
        Some(objects) => objects,
        None => {
            let mut lexer = Lexer::new(&data[..first]);
            let mut objects = Vec::with_capacity(count);
            for _ in 0..count {
                let (Token::Int(num), Token::Int(offset)) =
                    (lexer.next_token()?, lexer.next_token()?)
                else {
                    return Err(parse_error("malformed object stream header"));
                };
                match (u32::try_from(num), u32::try_from(offset)) {
                    (Ok(num), Ok(offset)) if (offset as usize) <= body_len => {
                        objects.push((num, offset));
                    }
                    _ => return Err(parse_error("object stream header value out of range")),
                }
            }
            objects
        }
    };
    let mut data = data;
    data.drain(..first);
    let body = data.into_boxed_slice();
    Ok(ObjStm {
        data: body,
        objects: objects.into_boxed_slice(),
        by_number: OnceLock::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_container_limit_is_local_to_decode() {
        let budget = Budget::default();
        let data = b"8 0 <<>>";
        let source = PdfSource::from_bytes(data.to_vec(), &budget);
        let loader = Loader::new(source, Arc::new(crate::NoopDecoder), budget);
        let stream = PdfStream {
            dict: PdfDict::new(),
            data_offset: 0,
            data_len: data.len() as u64,
            obj_ref: None,
        };
        let resolve = |o: &PdfObj| Ok(o.clone());
        assert!(matches!(
            loader.decode_bounded(&stream, &resolve, 0, 7),
            Err(NovaError::LimitExceeded(_))
        ));
        let decoded = loader.decode(&stream, &resolve, 0).unwrap();
        let container = parse_object_stream(decoded, 1, 4).unwrap();
        assert_eq!(container.locate(8, 0), Some(&b"<<>>"[..]));
    }
}
