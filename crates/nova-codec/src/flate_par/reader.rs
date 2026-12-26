//! Single-pass, bounded variant of the speculative splitter. Each worker
//! expands a segment with symbolic references to its preceding 32 KiB.
//! Only the consumer resolves these references, in verified stream order.

use super::{Deflate, PARALLEL_THRESHOLD, SEARCH_BYTES, WINDOW, discover};
use crate::FlateDecoder;
use std::collections::VecDeque;
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};

const STRIDE: usize = 64 << 10;
const INPUT: usize = STRIDE + SEARCH_BYTES;
const INIT_OUTPUT: usize = 1 << 20;
const OUTPUT: usize = 8 << 20;
const AHEAD: usize = 10;

#[derive(Default)]
struct Buffers {
    compressed: Vec<u8>,
    symbols: Vec<u16>,
}

struct Job {
    buffers: Buffers,
    start: Option<usize>,
    cap: usize,
    send: mpsc::Sender<Option<Chunk>>,
}

struct Chunk {
    buffers: Buffers,
    start: usize,
    end: usize,
    required: usize,
    len: usize,
}

fn expand(
    mut buffers: Buffers,
    known: Option<usize>,
    cap: usize,
    seed: &[u16],
    cancel: &AtomicBool,
) -> Option<Chunk> {
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let input = &buffers.compressed;
    let start = match known {
        Some(bit) => bit,
        None => discover(input, 0)?,
    };
    let mut machine = Deflate::segment(input, start, STRIDE * 8, WINDOW).ok()?;
    let mut size = cap.min(INIT_OUTPUT);
    buffers.symbols.resize(size, 0);
    let mut n = 0;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        machine.pump(&mut buffers.symbols, seed, 0, &mut n).ok()?;
        if machine.done() || size >= cap {
            break;
        }
        size = (size * 2).min(cap);
        buffers.symbols.resize(size, 0);
    }
    let (end, last, required) = machine.boundary();

    // Always leave the final block (including recovery and trailer reads)
    // to FlateDecoder. A block too large for either buffer also falls back.
    if !machine.done() || last {
        return None;
    }

    Some(Chunk {
        buffers,
        start,
        end,
        required,
        len: n,
    })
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
                    let chunk = expand(job.buffers, job.start, job.cap, &seed, &cancel);
                    let _ = job.send.send(chunk);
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
    source: io::Take<R>,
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
    pool: Pool,
    input: Input<R>,
    // Keep uncommitted input for lossless fallback on a non-seekable source.
    replay: VecDeque<u8>,
    pending: VecDeque<mpsc::Receiver<Option<Chunk>>>,
    history: Vec<u8>,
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
        let first = self.replay.is_empty() && self.history.is_empty();
        self.replay.extend(&input[overlap..]);
        if first {
            let Ok(wrapped) = Deflate::wrapper(input) else {
                return false;
            };
            self.wrapped = wrapped;
            self.next_bit = if wrapped { 16 } else { 0 };
            if input[self.next_bit / 8] & 6 != 4 {
                return false;
            }
        }
        let (send, recv) = mpsc::channel();
        let job = Job {
            buffers,
            start: first.then_some(self.next_bit),
            cap: OUTPUT.min(self.max - self.produced),
            send,
        };
        if self.pool.send.as_ref().unwrap().send(job).is_err() {
            return false;
        }
        self.pending.push_back(recv);
        true
    }

    fn next(&mut self, out: &mut Vec<u8>) -> Option<()> {
        // One result receiver per job bounds both queues together.
        while self.pending.len() < AHEAD && self.produced < self.max && self.enqueue() {}
        // The previous block decoder, not a local header signature,
        // determines the exact bit position of the next trusted header.
        let result = self.pending.pop_front()?.recv().ok()?;
        let chunk = match result {
            Some(c) if c.start == self.next_bit => c,
            _ => {
                // A plausible header inside a payload can preempt the real
                // one. Retry only this window from the verified position.
                let seed: Vec<u16> = (256..256 + WINDOW as u16).collect();
                let buffers = Buffers {
                    compressed: self.replay.range(..INPUT).copied().collect(),
                    symbols: vec![],
                };
                expand(
                    buffers,
                    Some(self.next_bit),
                    OUTPUT.min(self.max - self.produced),
                    &seed,
                    &self.pool.cancel,
                )?
            }
        };
        if chunk.required > self.produced || chunk.len > self.max - self.produced {
            return None;
        }
        if self.history.is_empty() {
            // Direct lookup for every u16: 0..256 are literal values,
            // 256..256+WINDOW refer to the prior window, oldest first.
            self.history.resize(1 << 16, 0);
            for (i, b) in self.history[..256].iter_mut().enumerate() {
                *b = i as u8;
            }
        }
        let symbols = &chunk.buffers.symbols[..chunk.len];
        out.resize(symbols.len(), 0);
        let lookup = self.history.first_chunk::<65536>()?;
        // Long stretches are independent of the preceding window. Narrow
        // these with contiguous loads instead of per-byte table gathers.
        let (groups, tail) = symbols.as_chunks::<32>();
        let (dst, rest) = out.as_chunks_mut::<32>();
        for (bytes, group) in dst.iter_mut().zip(groups) {
            if group.iter().fold(0, |mask, &v| mask | v) < 256 {
                *bytes = group.map(|v| v as u8);
            } else {
                *bytes = group.map(|v| lookup[usize::from(v)]);
            }
        }
        for (byte, &symbol) in rest.iter_mut().zip(tail) {
            *byte = lookup[usize::from(symbol)];
        }
        let history = &mut self.history[256..256 + WINDOW];
        if out.len() >= WINDOW {
            history.copy_from_slice(&out[out.len() - WINDOW..]);
        } else {
            history.copy_within(out.len().., 0);
            history[WINDOW - out.len()..].copy_from_slice(out);
        }
        self.produced += out.len();
        self.next_bit = chunk.end - STRIDE * 8;
        self.replay.drain(..STRIDE);
        let mut reuse = chunk.buffers;
        if reuse.symbols.capacity() > INIT_OUTPUT {
            reuse.symbols = Vec::new();
        }
        self.spare = reuse;
        Some(())
    }

    fn fallback(mut self) -> Tail<R> {
        if self.history.is_empty() {
            return FlateDecoder::new(self.replay.chain(self.input), self.max);
        }
        self.replay.drain(..self.next_bit / 8);
        FlateDecoder::resume(
            self.replay.chain(self.input),
            self.max,
            self.produced,
            self.history[256..256 + WINDOW].to_vec(),
            self.wrapped,
            (self.next_bit % 8) as u8,
        )
    }
}

/// A bounded, ordered zlib/raw DEFLATE reader for a length-delimited PDF
/// stream. Accepts a borrowed slice, a file or a PDF raw stream reader.
/// Input needs neither seeking nor a `'static` lifetime. The reader may
/// prefetch within `compressed_len`, never past it.
///
/// Streams below 2 MiB use [`FlateDecoder`] directly. Larger streams use
/// up to eight background workers and ten initially 1 MiB chunks (two bytes per
/// symbolic sample). If speculation fails, sequential decoding resumes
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
        let input = Input {
            source: source.take(compressed_len),
            error: None,
        };
        let pool = if compressed_len >= PARALLEL_THRESHOLD as u64 && max_output >= WINDOW {
            let n = nova_core::pool::default_threads().min(8);
            if n > 1 { Pool::new(n).ok() } else { None }
        } else {
            None
        };
        let (pipeline, tail) = if let Some(pool) = pool {
            (
                Some(Pipeline {
                    pool,
                    input,
                    replay: VecDeque::with_capacity(AHEAD * STRIDE + SEARCH_BYTES),
                    pending: VecDeque::new(),
                    history: vec![],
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
