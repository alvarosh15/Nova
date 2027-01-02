//! Single-pass, bounded variant of the speculative splitter. Each worker
//! expands a segment with symbolic references to its preceding 32 KiB.
//! Only the reader verifies boundaries and resolves history, in wire order.

use super::{Deflate, PARALLEL_THRESHOLD, SEARCH_BYTES, WINDOW};
use crate::FlateDecoder;
use std::collections::VecDeque;
use std::io::{self, Read};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};

const STRIDE: usize = 160 << 10;
const INPUT: usize = STRIDE + SEARCH_BYTES;
// Twelve speculative u16 chunks and one decoded byte buffer bound
// pending output to 37.5 MiB. Oversized blocks stream sequentially.
const OUTPUT: usize = 1536 << 10;
const AHEAD: usize = 12;

// Only 256 + WINDOW entries are populated. Keeping an entry for
// every u16 lets the conversion loop index without per-symbol checks.
type Lookup = [u8; 1 << 16];

fn new_lookup() -> Box<Lookup> {
    let mut lookup = vec![0; 1 << 16];
    for (i, b) in lookup[..256].iter_mut().enumerate() {
        *b = i as u8;
    }
    lookup
        .into_boxed_slice()
        .try_into()
        .expect("fixed lookup size")
}

#[derive(Default)]
struct Buffers {
    compressed: Vec<u8>,
    symbols: Vec<u16>,
}

struct Job {
    buffers: Buffers,
    start: Option<usize>,
    cap: usize,
    send: mpsc::Sender<Chunk>,
}

struct Chunk {
    buffers: Buffers,
    result: Option<Speculation>,
}

struct Speculation {
    bit: usize,
    // None means the candidate did not fit or was invalid. There is no
    // reason to decode it again if the reader confirms its starting bit.
    segment: Option<(usize, usize, usize)>,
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
    fn run(&mut self, seed: &[u16]) -> Option<Speculation> {
        let input = &self.buffers.compressed;
        let (bit, machine) = if let Some(bit) = self.start {
            (bit, Deflate::segment(input, bit, STRIDE * 8, WINDOW).ok()?)
        } else if let Some(prediction) = super::predict(input, STRIDE * 8) {
            (prediction.bit, prediction.decoder?)
        } else {
            let bit = crate::flate::predict_fixed(&input[..SEARCH_BYTES])?;
            (bit, Deflate::segment(input, bit, STRIDE * 8, WINDOW).ok()?)
        };
        let segment = expand(machine, &mut self.buffers.symbols, self.cap, seed);
        Some(Speculation { bit, segment })
    }
}

impl Chunk {
    fn decode(
        &self,
        out: &mut Vec<u8>,
        start: usize,
        history: &Lookup,
        produced: usize,
        cap: usize,
    ) -> Option<usize> {
        if let Some(guess) = &self.result
            && guess.bit == start
        {
            let (end, len, required) = guess.segment?;
            if required > produced || len > cap {
                return None;
            }
            if out.capacity() < len {
                out.try_reserve_exact(cap - out.len()).ok()?;
            }
            out.resize(len, 0);
            let symbols = &self.buffers.symbols[..len];
            if required == 0 {
                narrow(out, symbols);
            } else {
                resolve(out, symbols, history);
            }
            return Some(end);
        }
        // A missing or false candidate affects only this segment. Decode
        // directly into bytes from the verified boundary and real history.
        let machine = Deflate::segment(&self.buffers.compressed, start, STRIDE * 8, WINDOW).ok()?;
        let (end, len, required) = expand(machine, out, cap, &history[256..256 + WINDOW])?;
        out.truncate(len);
        (required <= produced).then_some(end)
    }
}

// A worker waiting for input must release the queue lock. Only the producer
// enqueues jobs, and its pending receivers bound all queued and running work.
struct Queue {
    jobs: Mutex<Option<VecDeque<Job>>>,
    ready: Condvar,
}

impl Queue {
    fn pop(&self) -> Option<Job> {
        let jobs = self.jobs.lock().unwrap();
        let mut jobs = self
            .ready
            .wait_while(jobs, |jobs| jobs.as_ref().is_some_and(VecDeque::is_empty))
            .unwrap();
        jobs.as_mut()?.pop_front()
    }
}

struct Pool {
    queue: Arc<Queue>,
    handles: Vec<JoinHandle<()>>,
}

impl Pool {
    fn new(workers: usize) -> io::Result<Self> {
        let mut pool = Self {
            queue: Arc::new(Queue {
                jobs: Mutex::new(Some(VecDeque::with_capacity(AHEAD))),
                ready: Condvar::new(),
            }),
            handles: Vec::new(),
        };
        for _ in 0..workers {
            let queue = Arc::clone(&pool.queue);
            pool.handles.push(thread::Builder::new().spawn(move || {
                let seed: Vec<u16> = (256..256 + WINDOW as u16).collect();
                while let Some(mut job) = queue.pop() {
                    let result = job.run(&seed);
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
        self.queue.jobs.lock().unwrap().take();
        self.queue.ready.notify_all();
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
    history: Option<Box<Lookup>>,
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
        let Some(pool) = &self.pool else {
            return false;
        };
        let (send, recv) = mpsc::channel();
        let job = Job {
            buffers,
            start: self.pending.is_empty().then_some(self.next_bit),
            cap: OUTPUT.min(self.max - self.produced),
            send,
        };
        pool.queue
            .jobs
            .lock()
            .unwrap()
            .as_mut()
            .unwrap()
            .push_back(job);
        pool.queue.ready.notify_one();
        self.pending.push_back(recv);
        true
    }

    fn next(&mut self, out: &mut Vec<u8>) -> Option<()> {
        // One result receiver per job bounds both queues together.
        while self.pending.len() < AHEAD && self.produced < self.max && self.enqueue() {}
        let chunk = self.pending.pop_front()?.recv().ok()?;
        let initial = self.history.is_none();
        let history = self.history.get_or_insert_with(new_lookup);
        let result = chunk.decode(
            out,
            self.next_bit,
            history,
            self.produced,
            OUTPUT.min(self.max - self.produced),
        );
        self.spare.push(chunk.buffers);
        let Some(end) = result else {
            if initial {
                self.history = None;
            }
            return None;
        };
        let n = out.len().min(WINDOW);
        let h = &mut history[256..256 + WINDOW];
        h.copy_within(n.., 0);
        h[WINDOW - n..].copy_from_slice(&out[out.len() - n..]);
        self.produced += out.len();
        self.next_bit = end;
        self.replay.drain(..STRIDE);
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
    replay_len: usize,
    source_limit: u64,
    pool: Option<Pool>,
    max: usize,
    spare: Vec<Buffers>,
    pending: VecDeque<mpsc::Receiver<Chunk>>,
}

// Keep the pool (or deferred-pool state) while an oversized or stored segment
// streams directly into the caller's buffer. Later chunks can still make
// progress because their symbolic expansion needs no preceding history.
impl Restart {
    fn suspend<R: Read>(pipeline: &mut Pipeline<R>) -> Option<Self> {
        if (pipeline.pool.is_some() || pipeline.may_restart)
            && pipeline.replay.len() >= STRIDE
            && pipeline.input.source.limit() > 0
            && pipeline.produced < pipeline.max
        {
            return Some(Restart {
                replay_len: pipeline.replay.len(),
                source_limit: pipeline.input.source.limit(),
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
            mut pending,
            replay_len,
            source_limit,
        } = self;
        let wrapped = tail.wrapped();
        let (mut replay, input, window, produced, mut next_bit) = tail.into_paused();
        // Window zero already failed. If the sequential decoder stopped
        // inside a pending window, retain it and all later jobs. Count
        // consumed bytes only when no new input entered the replay queue.
        let consumed = replay_len.saturating_sub(replay.len());
        let index = consumed / STRIDE;
        let discard =
            if input.source.limit() == source_limit && (1..=pending.len()).contains(&index) {
                // Restore the window grid. The prefix is never read: both
                // direct retry and fallback start at the verified bit.
                let prefix = consumed % STRIDE;
                replay.resize(replay.len() + prefix, 0);
                replay.rotate_right(prefix);
                next_bit += prefix * 8;
                index - 1
            } else {
                pending.len()
            };
        for rx in pending.drain(..discard) {
            if let Ok(chunk) = rx.recv() {
                spare.push(chunk.buffers);
            }
        }
        let mut history = new_lookup();
        history[256..256 + WINDOW].copy_from_slice(&window);
        let has_pool = pool.is_some();
        Pipeline {
            pool,
            input,
            replay,
            pending,
            history: Some(history),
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
/// up to eight background workers and twelve queued chunks. Each chunk
/// reuses up to 1.5 Mi samples of scratch space.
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
                        history: None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_commit_checks_history_and_remaining_limit_before_resolving() {
        let mut history = new_lookup();
        history[256] = 91;
        history[256 + WINDOW - 1] = 13;
        let mut symbols = vec![256; 16];
        symbols.extend([255, 256 + WINDOW as u16 - 1]);
        let chunk = Chunk {
            buffers: Buffers {
                compressed: vec![],
                symbols,
            },
            result: Some(Speculation {
                bit: 7,
                segment: Some((3, 18, WINDOW)),
            }),
        };
        let mut out = vec![];
        assert_eq!(chunk.decode(&mut out, 7, &history, WINDOW - 1, 18), None);
        assert_eq!(chunk.decode(&mut out, 7, &history, WINDOW, 17), None);
        assert_eq!(chunk.decode(&mut out, 6, &history, WINDOW, 18), None);
        assert!(out.is_empty());
        assert_eq!(chunk.decode(&mut out, 7, &history, WINDOW, 18), Some(3));
        assert_eq!(out[..16], [91; 16]);
        assert_eq!(out[16..], [255, 13]);
    }
}
