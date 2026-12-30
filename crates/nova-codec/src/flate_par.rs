//! Speculative RFC 1951 block splitting. A candidate is trusted only if
//! decoding from the previous boundary reaches precisely the same bit.
//! The first pass computes lengths and symbolic final windows. The second
//! writes disjoint slices of a single, exactly sized output allocation.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

mod reader;
pub use reader::ParallelFlateReader;

use crate::NovaResult;
use crate::flate::{Adler, Deflate, WINDOW, remember, sequential};

const PARALLEL_THRESHOLD: usize = 2 << 20;
const MIN_CHUNK: usize = 512 << 10;
const SEARCH_BYTES: usize = 80 << 10;

/// Decode a zlib or raw DEFLATE stream. Small streams and any unsuccessful
/// speculation use the same sequential decoder as streaming reads.
pub fn decode_flate_parallel(input: &[u8], max_output: usize) -> NovaResult<Vec<u8>> {
    if input.len() >= PARALLEL_THRESHOLD {
        let workers = nova_core::pool::default_threads().min(input.len() / MIN_CHUNK);
        if let Some(output) = speculate(input, max_output, workers) {
            return Ok(output);
        }
    }
    sequential(input, max_output)
}

// Check the code-length alphabet's Kraft sum before attempting a full
// header parse. This rejects almost all false positives without allocating.
fn possible_alphabet(header: u128) -> bool {
    if (header >> 3) & 31 > 29 {
        return false;
    }
    // Four 3-bit lengths per lookup. Zero lengths contribute nothing,
    // so mask out unused entries and pad the 19th length with a zero.
    static SUM: [u16; 4096] = {
        let mut table = [0; 4096];
        let mut i = 1;
        while i < table.len() {
            let len = i & 7;
            table[i] = table[i >> 3] + if len == 0 { 0 } else { 128 >> len };
            i += 1;
        }
        table
    };
    let count = 4 + ((header >> 13) & 15);
    let lengths = (header >> 17) as u64 & ((1 << (count * 3)) - 1);
    let part = |shift: u32| SUM[((lengths >> shift) & 4095) as usize];
    part(0) + part(12) + part(24) + part(36) + part(48) == 128
}

// Stricter screening for speculative dynamic headers: distance codes 30..=31
// are reserved in RFC 1951, and encoders trim trailing zero code-length entries
// when HCLEN > 0.
fn possible_dynamic(header: u128) -> bool {
    if (header >> 8) & 31 > 29 {
        return false;
    }
    let hclen = (header >> 13) & 15;
    if hclen != 0 && ((header >> (17 + (3 + hclen) * 3)) & 7) == 0 {
        return false;
    }
    possible_alphabet(header)
}

pub(crate) struct Prediction<'a> {
    pub(crate) bit: usize,
    decoder: Option<Deflate<&'a [u8]>>,
}

// Guess a boundary for streaming speculation. Checks all 32 bit alignments
// per 4-byte step for non-final byte-aligned stored blocks and non-final
// dynamic headers for full-window (25+ distance codes) and short/RLE/Huffman
// (1–2 distance codes) blocks. Other headers use the reader's verified retry.
pub(crate) fn predict(input: &[u8], stop: usize) -> Option<Prediction<'_>> {
    let mut attempts = 0;
    for i in (0..SEARCH_BYTES).step_by(4) {
        let bytes = input.get(i..i + 16)?;
        let word = u128::from_le_bytes(bytes.try_into().ok()?);
        let bits = word as u64;
        // Byte-aligned stored blocks may precede the next dynamic header.
        // Screen all four positions for LEN ^ NLEN == 0xffff together.
        // A candidate has zero BFINAL/BTYPE/padding bits and both complement
        // bytes match.
        let mismatch = !(bits ^ (bits >> 16));
        let check = ((mismatch >> 8) | (mismatch >> 16) | bits) as u32;
        let stored = check.wrapping_sub(0x01010101) & !check & 0x80808080;
        if stored != 0 {
            let bit = i * 8 + (stored.trailing_zeros() as usize & !7);
            let byte = bit / 8;
            let len = u16::from_le_bytes([input[byte + 1], input[byte + 2]]) as usize;
            let next_ok = input.get(byte + 5 + len).is_none_or(|&b| (b & 6) != 6);
            if next_ok
                && let Ok(mut machine) = Deflate::segment(input, bit, stop, WINDOW)
                && machine.begin_block().is_ok()
            {
                return Some(Prediction {
                    bit,
                    decoder: Some(machine),
                });
            }
        }
        let full = (bits >> 12) & (bits >> 11);
        let short = !((bits >> 9) | (bits >> 10) | (bits >> 11) | (bits >> 12));
        let mut phases =
            ((!bits) & (bits >> 2) & !(bits >> 1) & (bits >> 16) & (full | short)) as u32;

        while phases != 0 {
            let shift = phases.trailing_zeros() as usize;
            phases &= phases - 1;
            if possible_dynamic(word >> shift) {
                attempts += 1;
                if attempts > 512 {
                    return None;
                }
                let bit = i * 8 + shift;
                let mut machine = Deflate::segment(input, bit, stop, WINDOW).ok()?;
                if machine.begin_block().is_ok() {
                    return Some(Prediction {
                        bit,
                        decoder: Some(machine),
                    });
                }
            }
        }
    }
    None
}

// Search all eight bit phases for dynamic headers. Stored blocks also
// have a cheap recognizable signature if they begin on a byte boundary.
// Fixed blocks lack a distinctive header and can always use the fallback.
fn discover(input: &[u8], target: usize) -> Option<usize> {
    search(input, target, 0)
}

fn search(input: &[u8], target: usize, mut attempts: usize) -> Option<usize> {
    for (i, bytes) in input
        .get(target..)?
        .windows(16)
        .take(SEARCH_BYTES)
        .enumerate()
    {
        let bit = (target + i) * 8;
        if bytes[0] <= 1 && bytes[1] ^ bytes[3] == 255 && bytes[2] ^ bytes[4] == 255 {
            return Some(bit);
        }
        let word = u128::from_le_bytes(bytes.try_into().ok()?);
        // Only phases with BTYPE=10 can start dynamic blocks.
        let mut phases = ((word >> 2) & !(word >> 1)) as u8;
        while phases != 0 {
            let shift = phases.trailing_zeros() as usize;
            phases &= phases - 1;
            if possible_alphabet(word >> shift) {
                // Bound the cost of fabricated, almost-valid headers.
                attempts += 1;
                if attempts > 512 {
                    return None;
                }
                if Deflate::valid_dynamic_header(input, bit + shift) {
                    return Some(bit + shift);
                }
            }
        }
    }
    None
}

struct Segment {
    start: usize,
    end: usize,
    len: usize,
    required_history: usize,
    // 0..255 are decoded bytes, 256+i denotes byte i of the input window.
    tail: Vec<u16>,
    checksum: Option<u32>,
}

fn measure(
    input: &[u8],
    start: usize,
    stop: usize,
    wrapped: bool,
    remaining: &AtomicUsize,
) -> Option<Segment> {
    let mut decoder = Deflate::segment(input, start, stop, WINDOW).ok()?;
    let mut tail: Vec<u16> = (0..WINDOW).map(|i| 256 + i as u16).collect();
    let mut scratch = vec![0u16; WINDOW];
    let mut len = 0;
    while !decoder.done() {
        let mut n = 0;
        decoder.pump(&mut scratch, &tail, len, &mut n).ok()?;
        remaining
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_sub(n))
            .ok()?;
        len += n;
        remember(&mut tail, &scratch[..n], len);
    }
    let (end, last, required_history) = decoder.boundary();
    if last != (stop == usize::MAX) {
        return None;
    }
    let checksum = if last && wrapped {
        // Require a complete checksum here. Incomplete streams take
        // the same recovery path as streaming reads.
        Some(decoder.trailer().ok().flatten()?)
    } else {
        None
    };
    tail.rotate_left(len % WINDOW);
    Some(Segment {
        start,
        end,
        len,
        required_history,
        tail,
        checksum,
    })
}

fn scoped_map<I: Send, O: Send>(
    jobs: impl IntoIterator<Item = I>,
    f: impl Fn(I) -> Option<O> + Sync,
) -> Option<Vec<O>> {
    thread::scope(|scope| {
        let f = &f;
        let mut handles = Vec::new();
        for job in jobs {
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || f(job))
                    .ok()?,
            );
        }
        handles
            .into_iter()
            .map(|h| h.join().ok().flatten())
            .collect()
    })
}

pub(crate) fn speculate(input: &[u8], max: usize, workers: usize) -> Option<Vec<u8>> {
    if workers < 2 || max / workers < WINDOW || input.len().checked_mul(8).is_none() {
        return None;
    }
    let wrapped = Deflate::wrapper(input).ok()?;
    let stride = input.len() / workers;
    let remaining = AtomicUsize::new(max);
    let segments = scoped_map(0..workers, |i| {
        let start = if i == 0 {
            if wrapped { 16 } else { 0 }
        } else {
            discover(input, i * stride)?
        };
        let stop = if i + 1 == workers {
            usize::MAX
        } else {
            (i + 1) * stride * 8
        };
        if start >= stop {
            return None;
        }
        measure(input, start, stop, wrapped, &remaining)
    })?;
    if segments.windows(2).any(|s| s[0].end != s[1].start) {
        return None;
    }

    // Reject references before the stream start, including those which
    // were overwritten in the symbolic window, before allocating output.
    let mut total = 0usize;
    for segment in &segments {
        if segment.required_history > total {
            return None;
        }
        total = total.checked_add(segment.len)?;
    }
    if total > max {
        return None;
    }
    let checksum = segments.last()?.checksum;
    let mut output = Vec::new();
    output.try_reserve_exact(total).ok()?;
    output.resize(total, 0);
    let mut rest = output.as_mut_slice();
    let mut jobs = Vec::with_capacity(workers);
    let mut history = vec![0; WINDOW];
    for segment in segments {
        // Only a window per boundary needs sequential resolution, even
        // for transitive matches that span many blocks or entire chunks.
        let next = segment
            .tail
            .iter()
            .map(|&v| {
                if v < 256 {
                    v as u8
                } else {
                    history[usize::from(v - 256)]
                }
            })
            .collect();
        let available = (total - rest.len()).min(WINDOW);
        let (dst, suffix) = rest.split_at_mut(segment.len);
        jobs.push((segment.start, history, available, dst));
        rest = suffix;
        history = next;
    }

    let parts = scoped_map(jobs, |(start, history, available, dst)| {
        let mut decoder = Deflate::segment(input, start, usize::MAX, available).ok()?;
        let mut n = 0;
        decoder.pump(dst, &history, 0, &mut n).ok()?;
        if n != dst.len() {
            return None;
        }
        let mut adler = Adler::new();
        if checksum.is_some() {
            adler.update(dst);
        }
        Some((adler, n))
    })?;
    if let Some(expected) = checksum {
        let mut adler = Adler::new();
        for (part, len) in parts {
            adler.combine(part, len);
        }
        if adler.value() != expected {
            return None;
        }
    }
    Some(output)
}
