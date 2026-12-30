//! Single-pass, bounded variant of the speculative splitter. Each worker
//! expands a segment with symbolic references to its preceding 32 KiB.
//! Only the final window depends on ordered resolution between workers.

use super::{Deflate, PARALLEL_THRESHOLD, SEARCH_BYTES, WINDOW};
use crate::FlateDecoder;
use std::collections::VecDeque;
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

const STRIDE: usize = 112 << 10;
const INPUT: usize = STRIDE + SEARCH_BYTES;
// Eight symbolic buffers (u16) and thirteen byte buffers, including
// the consumer, bound retained output to 43.5 MiB. Higher expansion
// uses the sequential reader until a verified block boundary.
const OUTPUT: usize = 1536 << 10;
const AHEAD: usize = 12;

// Only 256 + WINDOW entries are populated. Keeping an entry for
// every u16 lets the conversion loop index without per-symbol checks.
type Lookup = [u8; 1 << 16];

fn new_lookup() -> Arc<Lookup> {
    let mut lookup = vec![0; 1 << 16];
    for (i, b) in lookup[..256].iter_mut().enumerate() {
        *b = i as u8;
    }
    Arc::<[u8]>::from(lookup)
        .try_into()
        .expect("fixed lookup size")
}

#[derive(Default)]
struct Buffers {
    compressed: Vec<u8>,
    bytes: Vec<u8>,
    lookup: Option<Arc<Lookup>>,
}

struct Job {
    buffers: Buffers,
    previous: mpsc::Receiver<Boundary>,
    next: mpsc::Sender<Boundary>,
    batch_cancel: Arc<AtomicBool>,
    max: usize,
    cap: usize,
    send: mpsc::Sender<Chunk>,
}

struct Boundary {
    bit: usize,
    produced: usize,
    lookup: Arc<Lookup>,
}

struct Chunk {
    buffers: Buffers,
    result: Option<(usize, Arc<Lookup>)>,
}

fn expand<T: crate::flate::Sample>(
    mut machine: Deflate<&[u8]>,
    symbols: &mut Vec<T>,
    cap: usize,
    seed: &[T],
) -> Option<(usize, usize, usize)> {
    if symbols.capacity() < cap {
        symbols.try_reserve_exact(cap - symbols.len()).ok()?;
    }
    let mut n = 0;
    let mut size = symbols.len().max(INPUT).min(cap);
    loop {
        if symbols.len() < size {
            symbols.resize(size, T::from(0));
        }
        machine.pump(&mut symbols[..size], seed, 0, &mut n).ok()?;
        if machine.done() || size == cap {
            break;
        }
        // Keep the initialized portion of each reusable window close to
        // its high-water mark, even for an occasional long segment.
        size = (size + (256 << 10)).min(cap);
    }
    let (end, last, required) = machine.boundary();

    // Always leave the final block (including recovery and trailer reads)
    // to FlateDecoder. A block too large for either buffer also falls back.
    if !machine.done() || last {
        return None;
    }

    Some((end - STRIDE * 8, n, required))
}

fn resolve(out: &mut [u8], symbols: &[u16], lookup: &Lookup) {
    let (groups, tail) = symbols.as_chunks::<16>();
    let (lanes, rest) = out.as_chunks_mut::<16>();
    for (dst, src) in lanes.iter_mut().zip(groups) {
        let mut or = 0u16;
        for &v in src {
            or |= v;
        }
        if or < 256 {
            *dst = src.map(|v| v as u8);
        } else {
            *dst = src.map(|v| lookup[usize::from(v)]);
        }
    }
    for (byte, &symbol) in rest.iter_mut().zip(tail) {
        *byte = lookup[usize::from(symbol)];
    }
}

fn narrow(out: &mut [u8], symbols: &[u16]) {
    let (groups, tail) = symbols.as_chunks::<8>();
    let (lanes, rest) = out.as_chunks_mut::<8>();
    for (dst, src) in lanes.iter_mut().zip(groups) {
        *dst = src.map(|v| v as u8);
    }
    for (byte, &symbol) in rest.iter_mut().zip(tail) {
        *byte = symbol as u8;
    }
}

impl Job {
    fn run(
        &mut self,
        symbols: &mut Vec<u16>,
        seed: &[u16],
        cancel: &AtomicBool,
    ) -> Option<(usize, Arc<Lookup>)> {
        if cancel.load(Ordering::Relaxed) || self.batch_cancel.load(Ordering::Relaxed) {
            return None;
        }
        // Decode speculatively, but never trust a candidate until the
        // preceding worker proves its exact bit position. On a false
        // positive retry this window only, from the verified boundary.
        let known = match self.previous.try_recv() {
            Ok(b) => Some(b),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => return None,
        };
        let input = &self.buffers.compressed;
        // Once the starting boundary is known we can decode straight to
        // bytes. Otherwise reuse the first tree parsed by the predictor.
        let candidate = if known.is_none() {
            super::predict(input, STRIDE * 8)
        } else {
            None
        };
        if cancel.load(Ordering::Relaxed) || self.batch_cancel.load(Ordering::Relaxed) {
            return None;
        }
        let (guess, result) = match candidate {
            Some(super::Prediction {
                bit,
                decoder: Some(machine),
            }) => (Some(bit), expand(machine, symbols, self.cap, seed)),
            _ => (None, None),
        };
        let prior = known.or_else(|| self.previous.recv().ok())?;
        if cancel.load(Ordering::Relaxed) || self.batch_cancel.load(Ordering::Relaxed) {
            return None;
        }
        let direct = guess != Some(prior.bit);
        let (end, len, required) = if direct {
            let result = expand(
                Deflate::segment(input, prior.bit, STRIDE * 8, WINDOW).ok()?,
                &mut self.buffers.bytes,
                self.cap,
                &prior.lookup[256..256 + WINDOW],
            )?;
            self.buffers.bytes.truncate(result.1);
            result
        } else {
            result?
        };
        if required > prior.produced || len > self.max - prior.produced {
            return None;
        }

        // Resolve just the rolling window on the dependency chain. Even
        // a reference copied across many blocks is a single table lookup.
        // The consumer returns old tables with the spare buffer. A
        // slower worker may still be reading one to finish its prefix.
        let mut history = self
            .buffers
            .lookup
            .take()
            .filter(|table| Arc::strong_count(table) == 1)
            .unwrap_or_else(new_lookup);
        let next = Arc::get_mut(&mut history)?;
        let n = len.min(WINDOW);
        next[256..256 + WINDOW - n].copy_from_slice(&prior.lookup[256 + n..256 + WINDOW]);
        let convert = |dst: &mut [u8], src: &[u16]| {
            if required == 0 {
                narrow(dst, src);
            } else {
                resolve(dst, src, &prior.lookup);
            }
        };
        let suffix = &mut next[256 + WINDOW - n..256 + WINDOW];
        if direct {
            suffix.copy_from_slice(&self.buffers.bytes[len - n..]);
        } else {
            convert(suffix, &symbols[len - n..len]);
        }
        let _ = self.next.send(Boundary {
            bit: end,
            produced: prior.produced + len,
            lookup: Arc::clone(&history),
        });
        if !direct {
            let bytes = &mut self.buffers.bytes;
            if bytes.capacity() < len {
                bytes.try_reserve_exact(self.cap - bytes.len()).ok()?;
            }
            bytes.resize(len - n, 0);
            convert(bytes, &symbols[..len - n]);
            bytes.extend_from_slice(&history[256 + WINDOW - n..256 + WINDOW]);
        }
        Some((end, history))
    }
}

struct Pool {
    send: Option<mpsc::SyncSender<Job>>,
    cancel: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    fn new(workers: usize) -> io::Result<Self> {
        let (send, recv) = mpsc::sync_channel::<Job>(AHEAD);
        let recv = Arc::new(Mutex::new(recv));
        let cancel = Arc::new(AtomicBool::new(false));
        let mut pool = Self {
            send: Some(send),
            cancel: Arc::clone(&cancel),
            handles: Vec::new(),
        };
        for _ in 0..workers {
            let recv = Arc::clone(&recv);
            let cancel = Arc::clone(&cancel);
            pool.handles.push(thread::Builder::new().spawn(move || {
                let mut symbols = Vec::new();
                let seed: Vec<u16> = (256..256 + WINDOW as u16).collect();
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let job = recv.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok(mut job) = job else { break };
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let result = job.run(&mut symbols, &seed, &cancel);
                    let _ = job.send.send(Chunk {
                        buffers: job.buffers,
                        result,
                    });
                }
            })?);
        }
        Ok(pool)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.send.take();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

// Speculative I/O can encounter an error before we know whether the
// DEFLATE stream reaches that byte. Replay it in order, just like data.
struct Input<R> {
    // Keep a potentially large inline source buffer off the stack while
    // moving between the speculative pipeline and sequential tail.
    source: Box<io::Take<R>>,
    error: Option<io::Error>,
}
impl<R: Read> Read for Input<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        self.source.read(buf)
    }
}
type Tail<R> = FlateDecoder<io::Chain<VecDeque<u8>, Input<R>>>;

enum PrefixKind {
    /// Non-final fixed or dynamic block reached within `input`.
    Compressible,
    /// Valid non-final stored block(s) extend past `input`: stay sequential
    /// through the stored run without spawning a pool yet, then re-check.
    LongStored,
    /// Final block, invalid header, or truncated input: stay sequential.
    Sequential,
}

fn classify_prefix(input: &[u8], mut bit: usize) -> PrefixKind {
    let start_bit = bit;
    loop {
        let byte = bit / 8;
        let shift = bit % 8;
        let Some(&b0) = input.get(byte) else {
            return if bit > start_bit {
                PrefixKind::LongStored
            } else {
                PrefixKind::Sequential
            };
        };
        let header = if shift <= 5 {
            (b0 >> shift) & 7
        } else {
            let Some(&b1) = input.get(byte + 1) else {
                return if bit > start_bit {
                    PrefixKind::LongStored
                } else {
                    PrefixKind::Sequential
                };
            };
            (((u16::from(b1) << 8) | u16::from(b0)) >> shift) as u8 & 7
        };
        if header & 1 != 0 {
            return PrefixKind::Sequential;
        }
        match (header >> 1) & 3 {
            0 => {
                let aligned = (bit + 3).div_ceil(8);
                let Some(len_bytes) = input.get(aligned..aligned + 4) else {
                    return if bit > start_bit {
                        PrefixKind::LongStored
                    } else {
                        PrefixKind::Sequential
                    };
                };
                let len = u16::from_le_bytes([len_bytes[0], len_bytes[1]]);
                let nlen = u16::from_le_bytes([len_bytes[2], len_bytes[3]]);
                if len != !nlen {
                    return PrefixKind::Sequential;
                }
                let next_byte = aligned + 4 + usize::from(len);
                if next_byte >= input.len() {
                    return PrefixKind::LongStored;
                }
                bit = next_byte * 8;
            }
            1 | 2 => return PrefixKind::Compressible,
            _ => return PrefixKind::Sequential,
        }
    }
}

struct Pipeline<R> {
    pool: Option<Pool>,
    input: Input<R>,
    // Keep uncommitted input for lossless fallback on a non-seekable source.
    replay: VecDeque<u8>,
    pending: VecDeque<mpsc::Receiver<Chunk>>,
    batch_cancel: Arc<AtomicBool>,
    history: Option<Arc<Lookup>>,
    boundary: Option<mpsc::Receiver<Boundary>>,
    next_bit: usize,
    started: bool,
    may_restart: bool,
    wrapped: bool,
    produced: usize,
    max: usize,
    spare: Vec<Buffers>,
}

impl<R: Read> Pipeline<R> {
    fn enqueue(&mut self) -> bool {
        let start = self.pending.len() * STRIDE;
        let overlap = (self.replay.len() - start).min(INPUT);
        if self.input.source.limit() < (INPUT - overlap) as u64 {
            return false;
        }
        let mut buffers = self.spare.pop().unwrap_or_default();
        let input = &mut buffers.compressed;
        input.resize(INPUT, 0);
        // Windows overlap so a block starting before the nominal split
        // can finish in this worker, even across a non-byte-aligned EOB.
        if overlap != 0 {
            let (a, b) = self.replay.as_slices();
            let left = a.len().saturating_sub(start).min(overlap);
            if left > 0 {
                input[..left].copy_from_slice(&a[start..start + left]);
            }
            let right_start = start.saturating_sub(a.len());
            input[left..overlap].copy_from_slice(&b[right_start..right_start + overlap - left]);
        }
        let mut at = overlap;
        while at < INPUT {
            match self.input.source.read(&mut input[at..]) {
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                result @ (Ok(0) | Err(_)) => {
                    self.input.error = result.err();
                    self.input.source.set_limit(0);
                    self.replay.extend(&input[overlap..at]);
                    return false;
                }
                Ok(n) => at += n,
            }
        }
        self.replay.extend(&input[overlap..]);
        if !self.started {
            let Ok(wrapped) = Deflate::wrapper(input) else {
                return false;
            };
            self.wrapped = wrapped;
            self.next_bit = if wrapped { 16 } else { 0 };
            self.started = true;
        }
        if self.pool.is_none() {
            // Skip stored prefixes without spawning a pool so pure stored
            // streams stay sequential, while mixed streams starting with a
            // long stored run still resume parallel decoding once compressed
            // blocks begin.
            match classify_prefix(input, self.next_bit) {
                PrefixKind::Compressible => {
                    let workers = nova_core::pool::default_threads().min(8);
                    if workers > 1 {
                        self.pool = Pool::new(workers).ok();
                        self.may_restart = self.pool.is_some();
                    }
                }
                PrefixKind::LongStored => {
                    self.may_restart = true;
                    return false;
                }
                PrefixKind::Sequential => {
                    self.may_restart = false;
                    return false;
                }
            }
        }
        let Some(queue) = self.pool.as_ref().and_then(|pool| pool.send.as_ref()) else {
            return false;
        };
        let (send, recv) = mpsc::channel();
        let (next, boundary) = mpsc::channel();
        let previous = self.boundary.replace(boundary).unwrap_or_else(|| {
            let (send, recv) = mpsc::channel();
            let _ = send.send(Boundary {
                bit: self.next_bit,
                produced: self.produced,
                lookup: self.history.clone().unwrap_or_else(new_lookup),
            });
            recv
        });
        let job = Job {
            buffers,
            previous,
            next,
            batch_cancel: Arc::clone(&self.batch_cancel),
            max: self.max,
            cap: OUTPUT.min(self.max - self.produced),
            send,
        };
        if queue.send(job).is_err() {
            return false;
        }
        self.pending.push_back(recv);
        true
    }

    fn next(&mut self, out: &mut Vec<u8>) -> Option<()> {
        // One result receiver per job bounds both queues together.
        while self.pending.len() < AHEAD && self.produced < self.max && self.enqueue() {}
        let mut chunk = self.pending.pop_front()?.recv().ok()?;
        let Some((end, history)) = chunk.result else {
            self.spare.push(chunk.buffers);
            return None;
        };
        chunk.buffers.lookup = self.history.replace(history);
        std::mem::swap(out, &mut chunk.buffers.bytes);
        self.produced += out.len();
        self.next_bit = end;
        self.replay.drain(..STRIDE);
        self.spare.push(chunk.buffers);
        Some(())
    }

    fn fallback(mut self) -> Tail<R> {
        let Some(history) = self.history else {
            return FlateDecoder::new(self.replay.chain(self.input), self.max);
        };
        self.replay.drain(..self.next_bit / 8);
        FlateDecoder::resume(
            self.replay.chain(self.input),
            self.max,
            self.produced,
            history[256..256 + WINDOW].to_vec(),
            self.wrapped,
            (self.next_bit % 8) as u8,
        )
    }
}

struct Restart {
    pool: Option<Pool>,
    max: usize,
    spare: Vec<Buffers>,
    pending: VecDeque<mpsc::Receiver<Chunk>>,
}

// Keep the pool (or deferred-pool state) while an oversized or stored segment
// streams directly into the caller's buffer. Cancel any queued speculative
// jobs immediately so workers do not burn CPU on discarded work.
impl Restart {
    fn suspend<R: Read>(pipeline: &mut Pipeline<R>) -> Option<Self> {
        pipeline.batch_cancel.store(true, Ordering::Relaxed);
        if (pipeline.pool.is_some() || pipeline.may_restart)
            && pipeline.replay.len() >= STRIDE
            && pipeline.input.source.limit() > 0
            && pipeline.produced < pipeline.max
        {
            return Some(Restart {
                pool: pipeline.pool.take(),
                max: pipeline.max,
                spare: std::mem::take(&mut pipeline.spare),
                pending: std::mem::take(&mut pipeline.pending),
            });
        }
        None
    }

    fn resume<R: Read>(self, tail: Tail<R>) -> Pipeline<R> {
        let Self {
            pool,
            max,
            mut spare,
            pending,
        } = self;
        for rx in pending {
            if let Ok(chunk) = rx.recv() {
                spare.push(chunk.buffers);
            }
        }
        let wrapped = tail.wrapped();
        let (replay, input, window, produced, next_bit) = tail.into_paused();
        let mut history = new_lookup();
        Arc::get_mut(&mut history).unwrap()[256..256 + WINDOW].copy_from_slice(&window);
        let has_pool = pool.is_some();
        Pipeline {
            pool,
            input,
            replay,
            pending: VecDeque::new(),
            batch_cancel: Arc::new(AtomicBool::new(false)),
            history: Some(history),
            boundary: None,
            next_bit,
            started: true,
            may_restart: has_pool,
            wrapped,
            produced,
            max,
            spare,
        }
    }
}

/// A bounded, ordered zlib/raw DEFLATE reader for a length-delimited PDF
/// stream. Accepts a borrowed slice, a file or a PDF raw stream reader.
/// Input needs neither seeking nor a `'static` lifetime. The reader may
/// prefetch within the length passed to [`Self::new`], never past it.
/// For an already bounded source with an estimated compressed length,
/// use [`Self::with_length_hint`].
///
/// Streams below 2 MiB use [`FlateDecoder`] directly. Larger streams use
/// up to eight background workers and twelve queued chunks. Each worker
/// reuses a symbolic window and up to 1.5 Mi samples of scratch space.
/// Oversized blocks stream sequentially from the last verified boundary.
/// The worker pool resumes after the block. Dropping the reader joins all workers.
/// Read to EOF to detect malformed data or output in excess of `max_output`.
///
/// ```
/// use nova_codec::ParallelFlateReader;
/// use std::io::Read;
/// let bytes = [0x73, 0x04, 0x00];
/// let mut reader = ParallelFlateReader::new(&bytes[..], bytes.len() as u64, 1);
/// let mut decoded = Vec::new();
/// reader.read_to_end(&mut decoded).unwrap();
/// assert_eq!(decoded, b"A");
/// ```
pub struct ParallelFlateReader<R: Read> {
    pipeline: Option<Pipeline<R>>,
    tail: Option<Tail<R>>,
    restart: Option<Restart>,
    output: Vec<u8>,
    pos: usize,
}

impl<R: Read> ParallelFlateReader<R> {
    /// Read up to `compressed_len` input bytes and return at most `max_output` bytes.
    pub fn new(source: R, compressed_len: u64, max_output: usize) -> Self {
        Self::start(source.take(compressed_len), compressed_len, max_output)
    }

    /// Use `compressed_len` only to select parallel or sequential decoding.
    /// The caller must bound the source, e.g. an [`crate::Ascii85Reader`]
    /// over a length-delimited PDF stream. Neither whitespace nor `z` needs
    /// to be counted before estimating the length as four fifths of the input.
    pub fn with_length_hint(source: R, compressed_len: u64, max_output: usize) -> Self {
        Self::start(source.take(u64::MAX), compressed_len, max_output)
    }

    fn start(source: io::Take<R>, compressed_len: u64, max_output: usize) -> Self {
        let input = Input {
            source: Box::new(source),
            error: None,
        };
        let (pipeline, tail) =
            if compressed_len >= PARALLEL_THRESHOLD as u64 && max_output >= WINDOW {
                (
                    Some(Pipeline {
                        pool: None,
                        input,
                        replay: VecDeque::with_capacity(AHEAD * STRIDE + SEARCH_BYTES),
                        pending: VecDeque::new(),
                        batch_cancel: Arc::new(AtomicBool::new(false)),
                        history: None,
                        boundary: None,
                        next_bit: 0,
                        started: false,
                        may_restart: false,
                        wrapped: false,
                        produced: 0,
                        max: max_output,
                        spare: Vec::new(),
                    }),
                    None,
                )
            } else {
                (
                    None,
                    Some(FlateDecoder::new(VecDeque::new().chain(input), max_output)),
                )
            };
        Self {
            pipeline,
            tail,
            restart: None,
            output: vec![],
            pos: 0,
        }
    }
}
impl<R: Read> Read for ParallelFlateReader<R> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        while self.pos == self.output.len() {
            if let Some(tail) = &mut self.tail {
                let n = tail.read(dst)?;
                if !tail.paused() {
                    return Ok(n);
                }
                let state = self.restart.take().unwrap();
                self.pipeline = Some(state.resume(self.tail.take().unwrap()));
                if n > 0 {
                    return Ok(n);
                }
                continue;
            }
            if self
                .pipeline
                .as_mut()
                .unwrap()
                .next(&mut self.output)
                .is_none()
            {
                self.output.clear();
                let mut pipeline = self.pipeline.take().unwrap();
                self.restart = Restart::suspend(&mut pipeline);
                let mut tail = pipeline.fallback();
                if self.restart.is_some() {
                    tail.stop_after(STRIDE);
                }
                self.tail = Some(tail);
            }
            self.pos = 0;
        }
        let n = dst.len().min(self.output.len() - self.pos);
        dst[..n].copy_from_slice(&self.output[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}
