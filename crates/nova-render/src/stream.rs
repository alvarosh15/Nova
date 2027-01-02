//! Streams that are used while they are decoded, without ever being whole in memory.
//!
//! [`read_ahead`] decompresses in a thread of its own. For images, [`RowReader`] separates the rows
//! in blocks and [`in_order`] processes them in other threads, which also undo most of the
//! prediction ([`RowBlock::complete`]). The results are combined in the order of the rows, so they
//! are the same as those of an image that is in memory.

use crate::image::Filters;
use crate::interpreter::is_fatal;
use crate::resources::ResourceLoader;
use nova_codec::{
    FilterSpec, FlateDecoder, FlateParams, ParallelFlateReader, RleReader, unfilter_png_row,
};
use nova_core::{NovaError, NovaResult};
use nova_parse::{PdfDoc, PdfStream};
use std::collections::BTreeMap;
use std::io::{self, Read};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, PoisonError};
use std::thread::Scope;

/// Bytes accepted after the last row, which some producers add.
const MAX_EXCESS: usize = 1 << 16;
/// Bytes of an image decoded at once, and chunks decoded before anybody asks for them. The time
/// that content takes varies a lot from one place to another, so more of it is kept waiting.
const CHUNK_BYTES: usize = 1 << 20;
const CHUNKS_AHEAD: usize = 4;
pub(crate) const CONTENT_AHEAD: usize = 64;

/// Reader whose data are prepared in another thread.
pub(crate) struct ReadAhead {
    chunks: Receiver<io::Result<Vec<u8>>>,
    give_back: Sender<Vec<u8>>,
    current: Vec<u8>,
    at: usize,
}

/// Starts to read `source` in a thread of `scope`, which ends when the reader is dropped. It gets
/// ahead by some `chunks` at most, of the given size.
pub(crate) fn read_ahead<'s>(
    scope: &'s Scope<'s, '_>,
    mut source: impl Read + Send + 's,
    chunk_bytes: usize,
    chunks: usize,
) -> ReadAhead {
    let (give_back, unused) = channel::<Vec<u8>>();
    let (send, received) = channel();
    for _ in 0..chunks {
        let _ = give_back.send(Vec::new());
    }
    scope.spawn(move || {
        while let Ok(mut chunk) = unused.recv() {
            chunk.resize(chunk_bytes, 0);
            let mut filled = 0;
            let result = loop {
                if filled == chunk_bytes {
                    break Ok(());
                }
                match source.read(&mut chunk[filled..]) {
                    Ok(0) => break Ok(()),
                    Ok(n) => filled += n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(e) => break Err(e),
                }
            };
            let is_last = filled < chunk_bytes;
            chunk.truncate(filled);
            // The other side may have lost interest.
            if filled > 0 && send.send(Ok(chunk)).is_err() {
                return;
            }
            if let Err(e) = result {
                let _ = send.send(Err(e));
                return;
            }
            if is_last {
                return;
            }
        }
    });
    ReadAhead {
        chunks: received,
        give_back,
        current: Vec::new(),
        at: 0,
    }
}

impl Read for ReadAhead {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.at == self.current.len() {
            let Ok(next) = self.chunks.recv() else {
                return Ok(0);
            };
            let used = std::mem::replace(&mut self.current, next?);
            self.at = 0;
            let _ = self.give_back.send(used);
        }
        let n = out.len().min(self.current.len() - self.at);
        out[..n].copy_from_slice(&self.current[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// Decoder of ASCII85 data (ISO 32000-1 §7.4.3) that only keeps a piece of them in memory. It
/// accepts the same data as the filter of `nova-codec`, and gives what there is before an error.
struct Ascii85<R> {
    source: R,
    input: Vec<u8>,
    /// Which bytes of `input` have been read from the source, and are still to be decoded.
    ready: Range<usize>,
    /// Digits of a group that is not complete, and how many.
    value: u64,
    count: u32,
    /// Whether the last character is the first one of the end mark.
    is_ending: bool,
    /// Set when there are no more data, with what is wrong with them.
    end: Option<Result<(), &'static str>>,
    /// Decoded bytes that nobody has read yet: the last ones of these.
    left: [u8; 4],
    left_count: usize,
}

impl<R: Read> Ascii85<R> {
    /// Characters taken at once.
    const INPUT: usize = 1 << 17;

    fn new(source: R) -> Self {
        Self {
            source,
            input: Vec::new(),
            ready: 0..0,
            value: 0,
            count: 0,
            is_ending: false,
            end: None,
            left: [0; 4],
            left_count: 0,
        }
    }

    /// Decodes some groups, or none only if the data end. Those that are not complete go to `left`.
    fn decode(&mut self, out: &mut [[u8; 4]]) -> io::Result<usize> {
        let mut done = 0;
        while done < out.len() && self.end.is_none() {
            if self.ready.is_empty() {
                if done > 0 {
                    break;
                }
                self.input.resize(Self::INPUT, 0);
                self.ready = 0..self.source.read(&mut self.input)?;
                if self.ready.is_empty() {
                    self.finish();
                    break;
                }
            }
            if self.count == 0 && !self.is_ending {
                // Nearly everything is lines of whole groups.
                let (groups, _) = self.input[self.ready.clone()].as_chunks::<5>();
                let before = done;
                for (group, out) in groups.iter().zip(&mut out[done..]) {
                    let digits = group.map(|c| c.wrapping_sub(b'!'));
                    let value = digits.iter().fold(0, |v, d| v * 85 + u64::from(*d));
                    let are_digits = digits.iter().fold(true, |all, d| all & (*d < 85));
                    let Some(value) = u32::try_from(value).ok().filter(|_| are_digits) else {
                        break;
                    };
                    *out = value.to_be_bytes();
                    done += 1;
                }
                self.ready.start += (done - before) * 5;
                if done == out.len() || self.ready.is_empty() {
                    continue;
                }
            }
            let byte = self.input[self.ready.start];
            self.ready.start += 1;
            if let Some(group) = self.push(byte) {
                out[done] = group;
                done += 1;
            }
        }
        Ok(done)
    }

    /// Takes a character, and returns the group that it completes.
    fn push(&mut self, byte: u8) -> Option<[u8; 4]> {
        match byte {
            b'>' if self.is_ending => {
                self.is_ending = false;
                self.finish();
            }
            _ if self.is_ending => self.finish(),
            b'~' => self.is_ending = true,
            b'z' if self.count == 0 => return Some([0; 4]),
            b'!'..=b'u' => {
                self.value = self.value * 85 + u64::from(byte - b'!');
                self.count += 1;
                if self.count == 5 {
                    self.count = 0;
                    let value = u32::try_from(std::mem::take(&mut self.value));
                    if value.is_err() {
                        self.end = Some(Err("ASCII85 tuple overflow"));
                    }
                    return value.ok().map(u32::to_be_bytes);
                }
            }
            0 | 9 | 10 | 12 | 13 | b' ' => {}
            _ => self.end = Some(Err("invalid ASCII85 digit or misplaced z")),
        }
        None
    }

    /// Ends the data, with what is left of them. A group of some digits has one byte less.
    fn finish(&mut self) {
        let missing = 5 - self.count;
        let value = (0..missing).fold(self.value, |value, _| value * 85 + 84);
        self.end = Some(match (self.is_ending, self.count, u32::try_from(value)) {
            (true, ..) => Err("invalid ASCII85 terminator"),
            (_, 0, _) => Ok(()),
            (_, 1, _) => Err("one-digit ASCII85 tail"),
            (.., Err(_)) => Err("ASCII85 tuple overflow"),
            (_, count, Ok(value)) => {
                self.left_count = count as usize - 1;
                let bytes = value.to_be_bytes();
                self.left[4 - self.left_count..].copy_from_slice(&bytes[..self.left_count]);
                Ok(())
            }
        });
    }
}

impl<R: Read> Read for Ascii85<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            if self.left_count > 0 {
                let n = out.len().min(self.left_count);
                out[..n].copy_from_slice(&self.left[4 - self.left_count..][..n]);
                self.left_count -= n;
                return Ok(n);
            }
            match self.end {
                Some(Ok(())) => return Ok(0),
                Some(Err(what)) => return Err(io::Error::new(io::ErrorKind::InvalidData, what)),
                None => {}
            }
            let (groups, _) = out.as_chunks_mut::<4>();
            if groups.is_empty() {
                let mut group = [[0; 4]];
                if self.decode(&mut group)? > 0 {
                    (self.left, self.left_count) = (group[0], 4);
                }
                continue;
            }
            let count = self.decode(groups)?;
            if count > 0 {
                return Ok(count * 4);
            }
        }
    }
}

/// Reader wrapper that enforces a hard byte output limit on any filter stage (including ASCII85)
/// and surfaces overflow as a typed [`io::ErrorKind::FileTooLarge`] error.
struct BoundedReader<R> {
    inner: R,
    remaining: usize,
}

impl<R> BoundedReader<R> {
    fn new(inner: R, max: usize) -> Self {
        Self {
            inner,
            remaining: max,
        }
    }
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let ask = out.len().min(self.remaining.saturating_add(1));
        let n = self.inner.read(&mut out[..ask])?;
        if n > self.remaining {
            self.remaining = 0;
            return Err(io::Error::new(
                io::ErrorKind::FileTooLarge,
                "stream decodes to more than allowed bytes",
            ));
        }
        self.remaining -= n;
        Ok(n)
    }
}

/// Streaming filter stage supported without materializing the full stream in memory.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Stage {
    Ascii85,
    Flate(FlateParams),
}

/// Filters of a stream that can be decoded in pieces (chains of ASCII85 and Flate).
#[derive(Debug, Clone, PartialEq)]
struct Coding {
    stages: Vec<Stage>,
}

impl Coding {
    /// Maximum length of a streamed filter chain.
    const MAX_STAGES: usize = 8;

    /// Coding of `stream`. `None` if it has other filters, is encrypted or its data are elsewhere.
    fn new(doc: &PdfDoc, stream: &PdfStream, filters: &[FilterSpec]) -> Option<Self> {
        if doc.is_encrypted() || stream.dict.contains_key("F") || filters.len() > Self::MAX_STAGES {
            return None;
        }
        let mut stages = Vec::with_capacity(filters.len());
        for (i, filter) in filters.iter().enumerate() {
            let is_last = i + 1 == filters.len();
            match filter {
                FilterSpec::Ascii85 => stages.push(Stage::Ascii85),
                FilterSpec::Flate(params) => {
                    // Intermediate predictors operate on encoded bytes rather than image rows.
                    if !is_last && params.predictor.is_some_and(|p| p.predictor != 1) {
                        return None;
                    }
                    stages.push(Stage::Flate(*params));
                }
                _ => return None,
            }
        }
        Some(Self { stages })
    }

    fn last_flate(&self) -> Option<FlateParams> {
        match self.stages.last() {
            Some(Stage::Flate(params)) => Some(*params),
            _ => None,
        }
    }

    /// Starts to decode `stream`, with other threads if it is long and `in_parallel`. It is an
    /// error if Flate gives more than `max` bytes. Its predictor is not undone.
    fn open<'a>(
        &self,
        doc: &'a PdfDoc,
        stream: &PdfStream,
        max: usize,
        in_parallel: bool,
    ) -> Box<dyn Read + Send + 'a> {
        /// Shortest data that several threads decompress.
        const LONG: u64 = 2 << 20;
        let (stored, length) = (doc.stream_raw_reader(stream), stream.data_len);
        let is_long = in_parallel && length >= LONG;
        let reader: Box<dyn Read + Send + 'a> = match self.stages.as_slice() {
            [] => Box::new(stored),
            [Stage::Ascii85] => Box::new(Ascii85::new(stored)),
            [Stage::Flate(_)] if is_long => Box::new(ParallelFlateReader::new(stored, length, max)),
            [Stage::Flate(_)] => Box::new(FlateDecoder::new(stored, max)),
            [Stage::Ascii85, Stage::Flate(_)] if is_long => {
                let approx = length.saturating_mul(4) / 5;
                Box::new(ParallelFlateReader::with_length_hint(
                    Ascii85::new(stored),
                    approx,
                    max,
                ))
            }
            [Stage::Ascii85, Stage::Flate(_)] => {
                Box::new(FlateDecoder::new(Ascii85::new(stored), max))
            }
            stages => {
                let mut reader: Box<dyn Read + Send + 'a> = Box::new(stored);
                for stage in stages {
                    reader = match stage {
                        Stage::Ascii85 => Box::new(BoundedReader::new(Ascii85::new(reader), max)),
                        Stage::Flate(_) => {
                            Box::new(BoundedReader::new(FlateDecoder::new(reader, max), max))
                        }
                    };
                }
                reader
            }
        };
        if max < usize::MAX {
            Box::new(BoundedReader::new(reader, max))
        } else {
            reader
        }
    }
}

/// A content stream and how to read it.
#[derive(Clone)]
pub(crate) struct ContentPart {
    stream: PdfStream,
    /// `None` if it has to be decoded in memory before reading it.
    coding: Option<Coding>,
}

impl ContentPart {
    pub(crate) fn new(loader: &ResourceLoader<'_>, stream: &PdfStream) -> Self {
        let filters = Filters::read(loader, &stream.dict).ok();
        let coding = filters.and_then(|f| Coding::new(loader.doc, stream, &f.specs()));
        let has_predictor = |coding: &Coding| {
            let predictor = coding.last_flate().and_then(|params| params.predictor);
            predictor.is_some_and(|p| p.predictor != 1)
        };
        Self {
            stream: stream.clone(),
            coding: coding.filter(|coding| !has_predictor(coding)),
        }
    }

    /// Whether it can be read without having all of it in memory.
    pub(crate) fn is_streamed(&self) -> bool {
        self.coding.is_some()
    }

    /// Reads it from the start, with the help of other threads if `in_parallel`.
    pub(crate) fn open<'a>(
        &self,
        doc: &'a PdfDoc,
        in_parallel: bool,
    ) -> NovaResult<Box<dyn Read + Send + 'a>> {
        // Cap streamed content decompression at 2 GiB per stream so multi-stage compression
        // bombs (e.g., nested FlateDecode inflating to tens of GiB) abort rapidly while
        // legitimate multi-hundred-MiB content streams still succeed in bounded memory.
        const MAX_STREAMED_CONTENT: usize = 2 << 30;
        Ok(match &self.coding {
            Some(coding) => coding.open(doc, &self.stream, MAX_STREAMED_CONTENT, in_parallel),
            None => Box::new(io::Cursor::new(doc.stream_decoded_bytes(&self.stream)?)),
        })
    }
}

/// What happened while reading some content.
#[derive(Default)]
pub(crate) struct ContentOutcome {
    pub(crate) errors: Vec<NovaError>,
    /// Whether some stream could be read, at least in part.
    pub(crate) decoded_any: bool,
}

/// Content streams one after another, with white space after each one. Each is read up
/// to its first damage.
pub(crate) struct ContentReader<'a> {
    doc: &'a PdfDoc,
    parts: std::vec::IntoIter<ContentPart>,
    current: Option<Box<dyn Read + Send + 'a>>,
    in_parallel: bool,
    decoded_any: bool,
    outcome: &'a Mutex<ContentOutcome>,
}

impl<'a> ContentReader<'a> {
    pub(crate) fn new(
        doc: &'a PdfDoc,
        parts: Vec<ContentPart>,
        in_parallel: bool,
        outcome: &'a Mutex<ContentOutcome>,
    ) -> Self {
        Self {
            doc,
            parts: parts.into_iter(),
            current: None,
            in_parallel,
            decoded_any: false,
            outcome,
        }
    }

    fn note(&self, f: impl FnOnce(&mut ContentOutcome)) {
        f(&mut self.outcome.lock().unwrap_or_else(PoisonError::into_inner));
    }
}

impl Read for ContentReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(current) = &mut self.current {
                let result = current.read(out);
                if result.is_ok() && !self.decoded_any {
                    self.decoded_any = true;
                    self.note(|o| o.decoded_any = true);
                }
                match result {
                    Ok(0) => {}
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        let err = damaged(e);
                        if is_fatal(&err) {
                            self.parts = Vec::new().into_iter();
                        }
                        self.note(|o| o.errors.push(err));
                    }
                    Ok(n) => return Ok(n),
                }
                self.current = None;
                out[0] = b' ';
                return Ok(1);
            }
            let Some(part) = self.parts.next() else {
                return Ok(0);
            };
            match part.open(self.doc, self.in_parallel) {
                Ok(reader) => self.current = Some(reader),
                Err(e) => {
                    if is_fatal(&e) {
                        self.parts = Vec::new().into_iter();
                    }
                    self.note(|o| o.errors.push(e));
                }
            }
        }
    }
}

/// What has to be undone in each row after decompressing it.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Prediction {
    None,
    /// Differences with the pixel on the left (TIFF predictor 2, 8 bits per component).
    Left,
    /// Each row starts with its PNG filter.
    Png,
}

/// Samples stored in a stream that can be decoded in pieces.
#[derive(Debug, Clone)]
pub(crate) struct StreamedRows {
    stream: PdfStream,
    coding: Coding,
    run_length: bool,
    prediction: Prediction,
    row_bytes: usize,
    /// Bytes per pixel, one at least.
    pixel_bytes: usize,
    rows: usize,
}

impl StreamedRows {
    /// `None` unless the filters of the stream are those of a [`Coding`], and the predictor works on
    /// the same rows as the image.
    pub(crate) fn new(
        doc: &PdfDoc,
        stream: &PdfStream,
        filters: &[FilterSpec],
        row_bytes: usize,
        rows: usize,
    ) -> Option<Self> {
        let (filters, run_length) = match filters {
            [prefix @ .., FilterSpec::RunLength] => (prefix, true),
            _ => (filters, false),
        };
        let coding = Coding::new(doc, stream, filters)?;
        let predictor = coding.last_flate().and_then(|params| params.predictor);
        let (prediction, pixel_bytes) = match predictor.filter(|p| p.predictor != 1) {
            None => (Prediction::None, 1),
            // A predictor on an intermediate Flate stage operates on
            // encoded runs, not on the final image rows.
            Some(_) if run_length => return None,
            Some(p) => {
                let pixel_bits = (p.colors as usize).checked_mul(p.bits_per_component as usize)?;
                let bits = pixel_bits.checked_mul(p.columns as usize)?;
                if bits.div_ceil(8) != row_bytes || pixel_bits == 0 {
                    return None;
                }
                let prediction = match p.predictor {
                    2 if p.bits_per_component == 8 => Prediction::Left,
                    10..=15 if matches!(p.bits_per_component, 1 | 2 | 4 | 8 | 16) => {
                        Prediction::Png
                    }
                    _ => return None,
                };
                (prediction, pixel_bits.div_ceil(8))
            }
        };
        Some(Self {
            stream: stream.clone(),
            coding,
            run_length,
            prediction,
            row_bytes,
            pixel_bytes,
            rows,
        })
    }

    /// Large runs are cheap to replay, and caching their expansion can
    /// consume hundreds of MiB even for a small compressed mask.
    pub(crate) fn cacheable_stream(&self) -> Option<&PdfStream> {
        (!self.run_length).then_some(&self.stream)
    }

    /// Size of the samples once decoded.
    pub(crate) fn len(&self) -> usize {
        self.row_bytes.saturating_mul(self.rows)
    }

    /// Memory that it takes to read them: what is decoded ahead, and the last row while it is
    /// replaced by the next one.
    pub(crate) fn reader_bytes(&self) -> usize {
        self.row_bytes
            .saturating_mul(2)
            .saturating_add(CHUNK_BYTES * CHUNKS_AHEAD)
    }

    /// Memory of a [`RowBlock`] with some rows, their filters and the row above them.
    pub(crate) fn block_bytes(&self, rows: usize) -> usize {
        let samples = rows.saturating_mul(self.row_bytes.saturating_add(1));
        samples.saturating_add(self.row_bytes)
    }

    /// Starts to decode the rows in a thread of `scope`.
    pub(crate) fn open<'s>(&self, doc: &'s PdfDoc, scope: &'s Scope<'s, '_>) -> RowReader {
        let tag = usize::from(self.prediction == Prediction::Png);
        let total = self.row_bytes.saturating_add(tag).saturating_mul(self.rows);
        let max = total.saturating_add(MAX_EXCESS);
        // Worst case: one length byte per literal, followed by EOD.
        let samples: Box<dyn Read + Send> = if self.run_length {
            let encoded = max.saturating_mul(2).saturating_add(1);
            let runs = self.coding.open(doc, &self.stream, encoded, true);
            Box::new(RleReader::new(runs, max))
        } else {
            self.coding.open(doc, &self.stream, max, true)
        };
        RowReader {
            input: read_ahead(scope, samples, CHUNK_BYTES, CHUNKS_AHEAD),
            prediction: self.prediction,
            row_bytes: self.row_bytes,
            pixel_bytes: self.pixel_bytes,
            left: self.rows,
            previous: Vec::new(),
        }
    }
}

/// Consecutive rows of an image. The prediction of the first ones may still have to be undone.
#[derive(Default)]
pub(crate) struct RowBlock {
    samples: Vec<u8>,
    row_bytes: usize,
    pixel_bytes: usize,
    /// PNG filters of the rows that are not complete, all of them valid.
    filters: Vec<u8>,
    /// The row above the first one, complete, unless there is none or it does not matter.
    above: Vec<u8>,
}

impl RowBlock {
    /// Undoes the prediction that is left. Does not need any other block.
    pub(crate) fn complete(&mut self) {
        let mut previous = &self.above[..];
        let rows = self.samples.chunks_exact_mut(self.row_bytes.max(1));
        for (row, filter) in rows.zip(self.filters.drain(..)) {
            let result = unfilter_png_row(filter, row, previous, self.pixel_bytes);
            debug_assert!(result.is_ok(), "the reader checks the filters");
            previous = row;
        }
    }

    /// The samples, which are only right once they are complete.
    pub(crate) fn samples(&self) -> &[u8] {
        &self.samples
    }
}

/// Reads rows from first to last.
pub(crate) struct RowReader {
    input: ReadAhead,
    prediction: Prediction,
    row_bytes: usize,
    pixel_bytes: usize,
    /// Rows that have not been read.
    left: usize,
    previous: Vec<u8>,
}

fn damaged(e: io::Error) -> NovaError {
    match e.kind() {
        io::ErrorKind::FileTooLarge => NovaError::LimitExceeded(e.to_string()),
        io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof => {
            NovaError::Codec(e.to_string())
        }
        _ => NovaError::Io(e),
    }
}

impl RowReader {
    /// Replaces `out` by the next `count` rows. There must be that many left.
    ///
    /// Only what the following rows depend on is decoded here: from the last row that does not
    /// depend on the one above. The rest is left for [`RowBlock::complete`].
    pub(crate) fn read(&mut self, count: usize, out: &mut RowBlock) -> NovaResult<()> {
        self.left = self.left.saturating_sub(count);
        out.samples.resize(count * self.row_bytes, 0);
        (out.row_bytes, out.pixel_bytes) = (self.row_bytes, self.pixel_bytes);
        out.filters.clear();
        out.above.clear();
        if self.prediction != Prediction::Png {
            self.input.read_exact(&mut out.samples).map_err(damaged)?;
            if self.prediction == Prediction::Left {
                // The PNG filter 1 is the same operation.
                out.filters.resize(count, 1);
            }
            return Ok(());
        }
        for row in out.samples.chunks_exact_mut(self.row_bytes) {
            let mut filter = [0];
            self.input.read_exact(&mut filter).map_err(damaged)?;
            self.input.read_exact(row).map_err(damaged)?;
            if filter[0] > 4 {
                return Err(NovaError::Codec("invalid PNG filter".into()));
            }
            out.filters.push(filter[0]);
        }
        let first = out.filters.iter().rposition(|f| *f <= 1).unwrap_or(0);
        let mut previous = &self.previous[..];
        let rows = out.samples.chunks_exact_mut(self.row_bytes).skip(first);
        for (row, filter) in rows.zip(out.filters.drain(first..)) {
            unfilter_png_row(filter, row, previous, self.pixel_bytes)?;
            previous = row;
        }
        // The block carries the old row to its worker. Refill the spare
        // returned by a previous worker instead of allocating every block.
        out.above.extend_from_slice(previous);
        std::mem::swap(&mut self.previous, &mut out.above);
        Ok(())
    }

    /// Reads and forgets `count` rows.
    pub(crate) fn skip(&mut self, count: usize) -> NovaResult<()> {
        let at_once = (CHUNK_BYTES / self.row_bytes.max(1)).max(1);
        let mut scratch = RowBlock::default();
        let mut rest = count;
        while rest > 0 {
            let n = rest.min(at_once);
            self.read(n, &mut scratch)?;
            rest -= n;
        }
        Ok(())
    }

    /// Checks that the rows not read are in good order, and that little follows them.
    pub(crate) fn finish(mut self) -> NovaResult<()> {
        self.skip(self.left)?;
        // Probe through the limit so a missing EOD or an oversized
        // run immediately after the allowed excess is still reported.
        let mut rest = self.input.take(MAX_EXCESS as u64 + 1);
        let mut buffer = [0u8; 4096];
        while rest.read(&mut buffer).map_err(damaged)? > 0 {}
        Ok(())
    }
}

/// Blocks that go through [`in_order`] at a time, at most.
pub(crate) fn blocks_at_once(threads: usize) -> usize {
    match threads.saturating_sub(1) {
        0 => 1,
        workers => workers * 2 + 1,
    }
}

/// Tells the producer of [`in_order`] that there is no use in going on. A thread that panics does it
/// too: its block does not come back, nor do those that wait for their turn behind it.
struct Alarm<'a, B> {
    has_stopped: &'a AtomicBool,
    /// Where the producer waits for blocks. It gets `None`.
    give_back: Sender<Option<B>>,
}

impl<B> Alarm<'_, B> {
    fn stop(&self) {
        self.has_stopped.store(true, Ordering::Release);
        let _ = self.give_back.send(None);
    }
}

impl<B> Drop for Alarm<'_, B> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.stop();
        }
    }
}

/// Produces blocks one after another, processes them in parallel, and combines the results in the
/// order in which they were produced.
///
/// `produce` runs in this thread. It fills the block it is given, which may have been used before,
/// and returns `false` when there are no more. `process` may change its block. Memory is bounded
/// because there is a fixed number of blocks ([`blocks_at_once`]), which are reused after combining
/// their results. Every thread ends before returning, also if one of them panics.
///
/// The error is the first one in the order of the blocks. Nothing is combined after it.
pub(crate) fn in_order<B: Default + Send, T: Send>(
    threads: usize,
    mut produce: impl FnMut(&mut B) -> NovaResult<bool>,
    process: impl Fn(&mut B) -> NovaResult<T> + Sync,
    mut combine: impl FnMut(&B, T) + Send,
) -> NovaResult<()> {
    let workers = threads.saturating_sub(1);
    if workers == 0 {
        let mut block = B::default();
        while produce(&mut block)? {
            let result = process(&mut block)?;
            combine(&block, result);
        }
        return Ok(());
    }

    struct Results<B, T, C> {
        next: usize,
        /// Those that arrived before their turn.
        early: BTreeMap<usize, (B, NovaResult<T>)>,
        failure: Option<NovaError>,
        combine: C,
    }
    let count = blocks_at_once(threads);
    let (give_back, unused) = channel::<Option<B>>();

    let has_stopped = AtomicBool::new(false);
    let results = Mutex::new(Results {
        next: 0,
        early: BTreeMap::new(),
        failure: None,
        combine: &mut combine,
    });
    for _ in 0..count {
        let _ = give_back.send(Some(B::default()));
    }
    let produced = std::thread::scope(|scope| {
        // Each worker sleeps on its own receiver. The pool of reusable
        // blocks bounds all queues together, even if a worker falls behind.
        let mut jobs = Vec::with_capacity(workers);
        for _ in 0..workers {
            let (send, queue) = channel::<(usize, B)>();
            jobs.push(send);
            let alarm = Alarm {
                has_stopped: &has_stopped,
                give_back: give_back.clone(),
            };
            let (results, process) = (&results, &process);
            scope.spawn(move || {
                while let Ok((position, mut block)) = queue.recv() {
                    if alarm.has_stopped.load(Ordering::Acquire) {
                        continue; // nobody wants what is left in the queue
                    }
                    let result = process(&mut block);
                    let mut results = results.lock().unwrap_or_else(PoisonError::into_inner);
                    let results = &mut *results;
                    if results.failure.is_some() {
                        continue;
                    }
                    results.early.insert(position, (block, result));
                    while let Some((block, result)) = results.early.remove(&results.next) {
                        match result {
                            Ok(result) => (results.combine)(&block, result),
                            Err(e) => {
                                results.failure = Some(e);
                                results.early.clear();
                                alarm.stop();
                                break;
                            }
                        }
                        results.next += 1;
                        let _ = alarm.give_back.send(Some(block));
                    }
                }
            });
        }
        // Without this one, waiting for a block ends if all the threads fail.
        drop(give_back);
        let mut position = 0;
        while let Ok(Some(mut block)) = unused.recv() {
            if has_stopped.load(Ordering::Acquire)
                || !produce(&mut block)?
                || jobs[position % workers].send((position, block)).is_err()
            {
                break;
            }
            position += 1;
        }
        // The threads finish what is left and end, also when `produce` fails.
        drop(jobs);
        Ok(())
    });
    // What was being processed goes before what could not be produced.
    let results = results.into_inner().unwrap_or_else(PoisonError::into_inner);
    results.failure.map_or(produced, Err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_are_combined_in_order() {
        for threads in [1, 2, 8] {
            let mut next = 0u64;
            let mut seen = Vec::new();
            let produce = |block: &mut u64| {
                *block = next;
                next += 1;
                Ok(next <= 500)
            };
            let process = |block: &mut u64| {
                // Uneven work, so that results arrive out of order.
                let steps = 0..(*block * 7919) % 5000;
                Ok(steps.fold(*block, |a, b| a ^ std::hint::black_box(b) ^ b))
            };
            in_order(threads, produce, process, |block, result| {
                assert_eq!(*block, result);
                seen.push(*block);
            })
            .unwrap();
            assert_eq!(seen, (0..500).collect::<Vec<u64>>());
        }
    }

    /// Decodes ASCII85 data that arrive in pieces of `piece` bytes, `size` bytes at a time. Returns
    /// what there is before the error, if there is one.
    fn ascii85_in_pieces(data: &[u8], piece: usize, size: usize) -> (Vec<u8>, bool) {
        struct Pieces<'a>(&'a [u8], usize);
        impl Read for Pieces<'_> {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                let n = self.1.min(out.len());
                self.0.read(&mut out[..n])
            }
        }
        let mut reader = Ascii85::new(Pieces(data, piece));
        let (mut found, mut buffer) = (Vec::new(), vec![0; size]);
        loop {
            match reader.read(&mut buffer) {
                Ok(0) => {
                    assert_eq!(reader.read(&mut buffer).unwrap(), 0);
                    return (found, true);
                }
                Ok(n) => found.extend(&buffer[..n]),
                Err(e) => {
                    assert_eq!(e.kind(), io::ErrorKind::InvalidData);
                    assert!(reader.read(&mut buffer).is_err());
                    return (found, false);
                }
            }
        }
    }

    #[test]
    fn ascii85_in_pieces_is_the_same_as_whole() {
        let long: Vec<u8> = (0..6000u32).map(|i| b'!' + (i * i % 71) as u8).collect();
        let lines: Vec<u8> = long
            .chunks(61)
            .flat_map(|l| [l, b"\r\n"].concat())
            .collect();
        let cases: [&[u8]; 28] = [
            b"",
            b"~>",
            b"  \n ~>",
            b"z~>",
            b"zz!!!!!z",
            b"87cURD]i,\"Ebo80~>",
            b"87cURD]i,\"Ebo80",
            b"87cUR D]i,\"\0Ebo8\x0c0~>ignored {}",
            b"87cURD]~>",
            b"87cURD]i~>",
            b"87cURD]i,~>",
            b"s8W-!~>",
            // Wrong.
            b"s8W-\"~>",
            b"uuuuu~>",
            b"uuuu~>",
            b"87cURD~>",
            b"87cUz~>",
            b"87cURz~>",
            b"87cUR~",
            b"87cUR~ >",
            b"87cUR~~>",
            b"87cURx87cUR~>",
            b"87cUR8x7cUR~>",
            b"87cUR87c\x80R~>",
            b"<~87cUR~>",
            b">",
            &long,
            &lines,
        ];
        for data in cases {
            let expected = nova_codec::decode_ascii85(data, usize::MAX);
            for piece in [1, 2, 3, 5, 7, 64, 100_000] {
                for size in [1, 2, 3, 4, 5, 6, 11, 4096] {
                    let (found, is_right) = ascii85_in_pieces(data, piece, size);
                    let case = String::from_utf8_lossy(&data[..data.len().min(30)]);
                    match &expected {
                        Ok(expected) => assert!(is_right && found == *expected, "{case}"),
                        Err(_) => assert!(!is_right, "{case}"),
                    }
                }
            }
        }
        // What there is before the damage is not lost.
        assert_eq!(ascii85_in_pieces(b"87cUR8x7cUR~>", 100, 100).0, b"Hell");
    }

    #[test]
    fn ascii85_takes_no_more_than_what_is_asked_for() {
        // Each character stands for four bytes, and there is no end of them.
        let mut reader = Ascii85::new(io::repeat(b'z'));
        let mut buffer = vec![1; 1 << 20];
        reader.read_exact(&mut buffer).unwrap();
        assert!(buffer.iter().all(|v| *v == 0));
        assert!(reader.input.capacity() <= Ascii85::<io::Repeat>::INPUT);
        // Neither does Flate, which has a limit of its own.
        let doc = crate::image::tests::document(&[(String::new(), b"z".repeat(3 << 20))]);
        let object = doc.resolve(&nova_parse::PdfObj::Ref(nova_parse::ObjRef::new(2, 0)));
        let object = object.unwrap();
        let filters = [
            FilterSpec::Ascii85,
            FilterSpec::Flate(FlateParams::default()),
        ];
        let stream = object.as_stream().unwrap();
        let coding = Coding::new(&doc, stream, &filters).unwrap();
        for in_parallel in [false, true] {
            let mut out = Vec::new();
            let mut reader = coding.open(&doc, stream, 1000, in_parallel);
            assert!(reader.read_to_end(&mut out).is_err());
            assert!(out.len() <= 1000);
        }
    }

    /// Rows of 6 bytes, with pixels of 3, as they are after decompressing them.
    fn reader(filters: &[u8], prediction: Prediction) -> RowReader {
        let mut data = Vec::new();
        for (y, filter) in filters.iter().enumerate() {
            if prediction == Prediction::Png {
                data.push(*filter);
            }
            data.extend((0..6).map(|x| (y * 37 + x * 11 + 5) as u8));
        }
        let (send, chunks) = channel();
        for piece in data.chunks(5) {
            send.send(Ok(piece.to_vec())).unwrap();
        }
        RowReader {
            input: ReadAhead {
                chunks,
                give_back: channel().0,
                current: Vec::new(),
                at: 0,
            },
            prediction,
            row_bytes: 6,
            pixel_bytes: 3,
            left: filters.len(),
            previous: Vec::new(),
        }
    }

    #[test]
    fn rows_are_the_same_whatever_the_blocks() {
        let mixed = [2, 4, 0, 1, 2, 3, 4, 4, 1, 3, 0, 0, 2];
        for (filters, prediction) in [
            (mixed, Prediction::Png),
            ([4; 13], Prediction::Png),
            ([1; 13], Prediction::Png),
            ([0; 13], Prediction::Left),
            ([0; 13], Prediction::None),
        ] {
            // One row after another, as they are defined.
            let mut expected: Vec<Vec<u8>> = Vec::new();
            for (y, filter) in filters.into_iter().enumerate() {
                let mut row: Vec<u8> = (0..6).map(|x| (y * 37 + x * 11 + 5) as u8).collect();
                let filter = if prediction == Prediction::Left {
                    1
                } else {
                    filter
                };
                let above = expected.last().map_or(&[][..], |r| &r[..]);
                if prediction != Prediction::None {
                    unfilter_png_row(filter, &mut row, above, 3).unwrap();
                }
                expected.push(row);
            }
            for count in 1..=13 {
                let mut rows = reader(&filters, prediction);
                // The blocks are completed after reading all of them, and the last one first.
                let mut blocks = Vec::new();
                while rows.left > 0 {
                    let mut block = RowBlock::default();
                    rows.read(count.min(rows.left), &mut block).unwrap();
                    blocks.push(block);
                }
                blocks.iter_mut().rev().for_each(RowBlock::complete);
                let found: Vec<u8> = blocks.iter().flat_map(|b| b.samples().to_vec()).collect();
                assert_eq!(found, expected.concat(), "{filters:?} by {count}");

                // Skipped rows still count for the next ones.
                let mut rows = reader(&filters, prediction);
                rows.skip(count).unwrap();
                let mut block = RowBlock::default();
                rows.read(13 - count, &mut block).unwrap();
                block.complete();
                assert_eq!(block.samples(), expected[count..].concat());
            }
        }
    }

    #[test]
    fn run_length_checks_the_terminator_after_the_last_row() {
        for tail in [&[][..], &[0, 3], &[128, 99]] {
            let mut data = [129, 7].repeat(1 + MAX_EXCESS / 128);
            data.extend(tail);
            let doc = crate::image::tests::document(&[(String::new(), data)]);
            let obj = doc
                .resolve(&nova_parse::PdfObj::Ref(nova_parse::ObjRef::new(2, 0)))
                .unwrap();
            let stream = obj.as_stream().unwrap();
            let rows = StreamedRows::new(&doc, stream, &[FilterSpec::RunLength], 16, 8).unwrap();
            std::thread::scope(|scope| {
                let mut reader = rows.open(&doc, scope);
                let mut block = RowBlock::default();
                reader.read(3, &mut block).unwrap();
                assert_eq!(block.samples(), &[7; 48]);
                assert_eq!(reader.finish().is_ok(), tail.first() == Some(&128));
            });
        }
    }

    #[test]
    fn reused_row_buffers_keep_the_right_history_while_workers_lag() {
        let mut rows = reader(&[2; 8], Prediction::Png);
        let mut blocks = [RowBlock::default(), RowBlock::default()];
        for start in [0, 4] {
            for block in &mut blocks {
                rows.read(2, block).unwrap();
            }
            for (index, block) in blocks.iter_mut().enumerate().rev() {
                block.complete();
                for (i, &sample) in block.samples().iter().enumerate() {
                    let y = start + index * 2 + i / 6;
                    let expected = (0..=y).fold(0u8, |sum, r| {
                        sum.wrapping_add((r * 37 + i % 6 * 11 + 5) as u8)
                    });
                    assert_eq!(sample, expected);
                }
            }
        }
        rows.finish().unwrap();
    }

    #[test]
    fn damaged_rows_are_errors_when_they_are_read() {
        let mut block = RowBlock::default();
        let result = reader(&[0, 5, 0], Prediction::Png).read(3, &mut block);
        assert!(matches!(result, Err(NovaError::Codec(_))));
        // What there is does not matter, but it must not panic.
        block.complete();
        let mut rows = reader(&[0, 2], Prediction::Png);
        rows.left = 9;
        assert!(rows.read(3, &mut block).is_err());
        block.complete();
    }

    #[test]
    fn errors_stop_the_production() {
        for threads in [1, 4] {
            let mut left = 10;
            let produce = |_: &mut ()| {
                left -= 1;
                match left {
                    0 => Err(NovaError::Codec("broken".into())),
                    _ => Ok(true),
                }
            };
            let mut combined = 0;
            let result = in_order(threads, produce, |_| Ok(()), |(), ()| combined += 1);
            assert!(matches!(result, Err(NovaError::Codec(_))));
            assert_eq!(combined, 9);
        }
    }

    /// Fills blocks with their positions, up to 500.
    fn positions() -> impl FnMut(&mut usize) -> NovaResult<bool> {
        let mut next = 0;
        move |block| {
            *block = next;
            next += 1;
            Ok(next <= 500)
        }
    }

    /// Runs `f` in another thread, which must end soon.
    fn in_time<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        let (send, result) = channel();
        std::thread::spawn(move || send.send(f()));
        let limit = std::time::Duration::from_secs(60);
        result.recv_timeout(limit).expect("it does not end")
    }

    #[test]
    fn a_thread_that_panics_does_not_block_the_rest() {
        // While processing a block, and while combining it, with the results in use.
        for in_process in [true, false] {
            for threads in [1, 2, 3, 8] {
                for position in [0, 3, 250, 499] {
                    let check = move |now: bool, block: usize| {
                        assert!(!now || block != position, "expected by the test");
                    };
                    let run = move || {
                        let process = |block: &mut usize| {
                            check(in_process, *block);
                            Ok(())
                        };
                        let combine = |block: &usize, ()| check(!in_process, *block);
                        in_order(threads, positions(), process, combine)
                    };
                    let result = in_time(move || std::panic::catch_unwind(run).is_err());
                    assert!(result, "block {position} with {threads} threads");
                }
            }
        }
    }

    #[test]
    fn the_first_block_that_fails_gives_the_error() {
        for threads in [1, 2, 8] {
            for _ in 0..20 {
                let mut combined = 0;
                let process = |block: &mut usize| match *block {
                    40 | 41 | 43 => Err(NovaError::Codec(format!("block {block}"))),
                    _ => Ok(()),
                };
                let result = in_order(threads, positions(), process, |_, ()| combined += 1);
                assert!(format!("{:?}", result.unwrap_err()).contains("block 40"));
                assert_eq!(combined, 40);
            }
        }
        // Also when the blocks end with an error a little later.
        let mut next = positions();
        let produce = |block: &mut usize| match next(block) {
            Ok(_) if *block == 45 => Err(NovaError::Codec("no more blocks".into())),
            other => other,
        };
        let process = |block: &mut usize| match *block {
            44 => Err(NovaError::Codec("block 44".into())),
            _ => Ok(()),
        };
        let result = in_order(8, produce, process, |_, ()| ());
        assert!(format!("{:?}", result.unwrap_err()).contains("block 44"));
    }
}
