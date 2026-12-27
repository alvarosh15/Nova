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
// Reuse scratch for up to 14x expansion. Beyond that grow on demand.
// Eight worker-local u16 buffers and thirteen u8 outputs (including the
// consumer) stay below the former ten 8 Mi-symbol buffer limit.
const INIT_OUTPUT: usize = 14 * STRIDE;
const OUTPUT: usize = 5 << 20;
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
    max: usize,
    cap: usize,
    send: mpsc::Sender<Option<Chunk>>,
}

struct Boundary {
    bit: usize,
    produced: usize,
    lookup: Arc<Lookup>,
}

struct Chunk {
    buffers: Buffers,
    end: usize,
    history: Arc<Lookup>,
}

fn expand(
    buffers: &Buffers,
    symbols: &mut Vec<u16>,
    start: usize,
    cap: usize,
    seed: &[u16],
    cancel: &AtomicBool,
) -> Option<(usize, usize, usize)> {
    let input = &buffers.compressed;
    let mut machine = Deflate::segment(input, start, STRIDE * 8, WINDOW).ok()?;
    let mut size = cap.min(INIT_OUTPUT);
    symbols.resize(size, 0);
    let mut n = 0;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        machine.pump(symbols, seed, 0, &mut n).ok()?;
        if machine.done() || size >= cap {
            break;
        }
        size = (size * 2).min(cap);
        symbols.try_reserve_exact(size - symbols.len()).ok()?;
        symbols.resize(size, 0);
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
    let (groups, tail) = symbols.as_chunks::<8>();
    let (lanes, rest) = out.as_chunks_mut::<8>();
    for (dst, src) in lanes.iter_mut().zip(groups) {
        *dst = src.map(|v| lookup[usize::from(v)]);
    }
    for (byte, &symbol) in rest.iter_mut().zip(tail) {
        *byte = lookup[usize::from(symbol)];
    }
}

impl Job {
    fn run(mut self, symbols: &mut Vec<u16>, seed: &[u16], cancel: &AtomicBool) -> Option<Chunk> {
        // Decode speculatively, but never trust a candidate until the
        // preceding worker proves its exact bit position. On a false
        // positive retry this window only, from the verified boundary.
        let known = match self.previous.try_recv() {
            Ok(b) => Some(b),
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => return None,
        };
        let guess = known
            .as_ref()
            .map(|b| b.bit)
            .or_else(|| super::predict(&self.buffers.compressed));
        let result =
            guess.and_then(|start| expand(&self.buffers, symbols, start, self.cap, seed, cancel));
        // FIFO dispatch means the predecessor has already started. A
        // failed or cancelled job drops its sender, waking its successor.
        let prior = known.or_else(|| self.previous.recv().ok())?;
        let (end, len, required) = if guess == Some(prior.bit) {
            result?
        } else {
            expand(&self.buffers, symbols, prior.bit, self.cap, seed, cancel)?
        };
        if required > prior.produced || len > self.max - prior.produced {
            return None;
        }
        let symbols = &symbols[..len];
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
        resolve(
            &mut next[256 + WINDOW - n..256 + WINDOW],
            &symbols[len - n..],
            &prior.lookup,
        );
        let _ = self.next.send(Boundary {
            bit: end,
            produced: prior.produced + len,
            lookup: Arc::clone(&history),
        });
        let bytes = &mut self.buffers.bytes;
        if bytes.capacity() < len {
            bytes
                .try_reserve_exact(len.max(INIT_OUTPUT.min(self.cap)) - bytes.len())
                .ok()?;
        }
        bytes.resize(len, 0);
        resolve(&mut bytes[..len - n], &symbols[..len - n], &prior.lookup);
        bytes[len - n..].copy_from_slice(&history[256 + WINDOW - n..256 + WINDOW]);
        Some(Chunk {
            buffers: self.buffers,
            end,
            history,
        })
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
                    let Ok(job) = job else { break };
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let send = job.send.clone();
                    let chunk = job.run(&mut symbols, &seed, &cancel);
                    if symbols.capacity() > INIT_OUTPUT {
                        symbols = Vec::new();
                    }
                    let _ = send.send(chunk);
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

struct Pipeline<R> {
    pool: Option<Pool>,
    input: Input<R>,
    // Keep uncommitted input for lossless fallback on a non-seekable source.
    replay: VecDeque<u8>,
    pending: VecDeque<mpsc::Receiver<Option<Chunk>>>,
    history: Option<Arc<Lookup>>,
    boundary: Option<mpsc::Receiver<Boundary>>,
    next_bit: usize,
    wrapped: bool,
    produced: usize,
    max: usize,
    spare: Buffers,
}

impl<R: Read> Pipeline<R> {
    fn enqueue(&mut self) -> bool {
        let overlap = if self.replay.is_empty() {
            0
        } else {
            SEARCH_BYTES
        };
        if self.input.source.limit() < (INPUT - overlap) as u64 {
            return false;
        }
        let mut buffers = std::mem::take(&mut self.spare);
        let input = &mut buffers.compressed;
        input.resize(INPUT, 0);
        // Windows overlap so a block starting before the nominal split
        // can finish in this worker, even across a non-byte-aligned EOB.
        if overlap != 0 {
            let (a, b) = self.replay.as_slices();
            let right = overlap.min(b.len());
            input[overlap - right..overlap].copy_from_slice(&b[b.len() - right..]);
            input[..overlap - right].copy_from_slice(&a[a.len() - (overlap - right)..]);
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
        let first = self.replay.is_empty() && self.history.is_none();
        self.replay.extend(&input[overlap..]);
        if first {
            let Ok(wrapped) = Deflate::wrapper(input) else {
                return false;
            };
            self.wrapped = wrapped;
            self.next_bit = if wrapped { 16 } else { 0 };
            // Stored blocks copy faster sequentially. Skip a short stored
            // prefix when deciding whether we have a dynamic stream, e.g.
            // after a sync flush. Fixed headers alone cannot be predicted.
            let mut prefix = &input[self.next_bit / 8..];
            while let Some(header) = prefix.first_chunk::<5>() {
                if header[0] & 6 != 0 {
                    break;
                }
                let len = u16::from_le_bytes([header[1], header[2]]);
                if header[0] & 1 != 0 || len != !u16::from_le_bytes([header[3], header[4]]) {
                    return false;
                }
                let Some(rest) = prefix.get(5 + usize::from(len)..) else {
                    return false;
                };
                prefix = rest;
            }
            if !matches!(prefix.first(), Some(b) if b & 7 == 4) {
                return false;
            }
            // Avoid spawning and immediately joining a whole pool for
            // stored-heavy streams and overestimated short inputs.
            let workers = nova_core::pool::default_threads().min(8);
            if workers > 1 {
                self.pool = Pool::new(workers).ok();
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
                produced: 0,
                lookup: new_lookup(),
            });
            recv
        });
        let job = Job {
            buffers,
            previous,
            next,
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
        let mut chunk = self.pending.pop_front()?.recv().ok()??;
        chunk.buffers.lookup = self.history.replace(chunk.history);
        std::mem::swap(out, &mut chunk.buffers.bytes);
        self.produced += out.len();
        self.next_bit = chunk.end;
        self.replay.drain(..STRIDE);
        let mut reuse = chunk.buffers;
        if reuse.bytes.capacity() > INIT_OUTPUT {
            reuse.bytes = Vec::new();
        }
        self.spare = reuse;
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

/// A bounded, ordered zlib/raw DEFLATE reader for a length-delimited PDF
/// stream. Accepts a borrowed slice, a file or a PDF raw stream reader.
/// Input needs neither seeking nor a `'static` lifetime. The reader may
/// prefetch within the length passed to [`Self::new`], never past it.
/// For an already bounded source with an estimated compressed length,
/// use [`Self::with_length_hint`].
///
/// Streams below 2 MiB use [`FlateDecoder`] directly. Larger streams use
/// up to eight background workers and twelve queued chunks. Each worker
/// reuses a symbolic window and up to 5 Mi samples of scratch space.
/// If speculation fails, sequential decoding resumes
/// at the last verified boundary. Dropping the reader joins all workers.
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
                        boundary: None,
                        next_bit: 0,
                        wrapped: false,
                        produced: 0,
                        max: max_output,
                        spare: Buffers::default(),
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
                return tail.read(dst);
            }
            if self
                .pipeline
                .as_mut()
                .unwrap()
                .next(&mut self.output)
                .is_none()
            {
                self.output.clear();
                self.tail = Some(self.pipeline.take().unwrap().fallback());
            }
            self.pos = 0;
        }
        let n = dst.len().min(self.output.len() - self.pos);
        dst[..n].copy_from_slice(&self.output[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}
