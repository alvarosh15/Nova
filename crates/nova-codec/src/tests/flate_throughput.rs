use super::{Writer, decode_flate, decode_flate_parallel};
use crate::{flate::sequential, flate_par::speculate};

use std::time::Instant;

// RFC 1951 §3.2.7. Each dynamic block starts with a length-258 match
// spanning the previous block, then alternates literal data and matches.
fn dynamic_stream(blocks: usize) -> (Vec<u8>, Vec<u8>) {
    dynamic_stream_with_distance(blocks, false)
}

fn dynamic_stream_with_distance(blocks: usize, full_window: bool) -> (Vec<u8>, Vec<u8>) {
    let last_distance = if full_window { 29 } else { 5 };
    let mut w = Writer::default();
    let mut plain = Vec::new();
    let mut state = 17u32;
    for block in 0..blocks {
        w.field(4 | u16::from(block + 1 == blocks), 3);
        w.field(29, 5);
        w.field(last_distance, 5);
        w.field(14, 4);
        // Code-length alphabet 0,1,7,8 each two bits.
        for i in 0..18 {
            w.field(if matches!(i, 3 | 4 | 5 | 17) { 2 } else { 0 }, 3);
        }
        // Literal symbols 0..126 use 7 bits. EOB and 285 use 8 bits.
        for i in 0..286 {
            w.huffman(
                match i {
                    0..=126 => 2,
                    256 | 285 => 3,
                    _ => 0,
                },
                2,
            );
        }
        for i in 0..=last_distance {
            w.huffman(u16::from(i == 0 || i == last_distance), 2);
        }
        for run in 0..80 {
            if !plain.is_empty() {
                w.huffman(255, 8);
                let distance = if run % 3 == 1 || (full_window && plain.len() < 32768) {
                    w.huffman(0, 1);
                    1
                } else if full_window {
                    w.huffman(1, 1);
                    w.field(8191, 13);
                    32768
                } else {
                    w.huffman(1, 1);
                    w.field(1, 1);
                    8
                };
                for _ in 0..258 {
                    plain.push(plain[plain.len() - distance]);
                }
            }
            for _ in 0..200 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = ((state >> 16) % 127) as u8;
                plain.push(v);
                w.huffman(u16::from(v), 7);
            }
        }
        w.huffman(254, 8);
    }
    let mut zlib = vec![0x78, 0x9c];
    zlib.extend(w.bytes);
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &plain {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    zlib.extend((b << 16 | a).to_be_bytes());
    (zlib, plain)
}

#[test]
#[ignore = "release throughput measurement"]
fn flate_throughput() {
    let (compressed, expected) = dynamic_stream(512);
    eprintln!(
        "{} compressed, {} output bytes",
        compressed.len(),
        expected.len()
    );
    let workers = nova_core::pool::default_threads().min(compressed.len() / (512 << 10));
    eprintln!("{workers} workers");
    if workers >= 2 {
        assert_eq!(
            speculate(&compressed, expected.len(), workers).as_deref(),
            Some(expected.as_slice())
        );
    }
    for (name, decode) in [
        ("sequential", sequential as fn(&[u8], usize) -> _),
        ("decode_flate", decode_flate),
        ("decode_flate_parallel", decode_flate_parallel),
    ] {
        let mut times = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            let got = decode(&compressed, expected.len()).unwrap();
            times.push(start.elapsed());
            assert_eq!(got, expected);
        }
        times.sort();
        eprintln!(
            "{name}: {:.1} MB/s (median of 5)",
            expected.len() as f64 / times[2].as_secs_f64() / 1e6
        );
    }
}

#[test]
fn dynamic_parallel_agrees_with_streaming_and_honors_cap() {
    let (mut compressed, plain) = dynamic_stream(160);
    assert!(compressed.len() >= 2 << 20);
    let expected = sequential(&compressed, plain.len()).unwrap();
    assert_eq!(expected, plain);
    // Exercise genuine speculation independently of host CPU count and
    // ensure a fallback cannot conceal missing cross-chunk dependencies.
    let actual = speculate(&compressed, plain.len(), 4).expect("aligned dynamic blocks");
    assert_eq!(actual, expected);
    assert!(actual.capacity() <= plain.len());
    assert_eq!(decode_flate(&compressed, plain.len()).unwrap(), expected);
    assert_eq!(
        decode_flate_parallel(&compressed, plain.len()).unwrap(),
        expected
    );

    let cap = plain.len() - 1;
    assert!(speculate(&compressed, cap, 4).is_none());
    assert!(matches!(
        decode_flate_parallel(&compressed, cap),
        Err(crate::NovaError::LimitExceeded(_))
    ));
    // The same matches also fit the smallest zlib CINFO window (256).
    compressed[..2].copy_from_slice(&[0x08, 0x1d]);
    assert_eq!(speculate(&compressed, plain.len(), 4).unwrap(), expected);

    // Bad or partial checksums force sequential verification of the payload.
    *compressed.last_mut().unwrap() ^= 1;
    assert!(speculate(&compressed, plain.len(), 4).is_none());
    assert_eq!(
        decode_flate_parallel(&compressed, plain.len()).unwrap(),
        expected
    );
    compressed.pop();
    assert!(speculate(&compressed, plain.len(), 4).is_none());
    assert_eq!(
        decode_flate_parallel(&compressed, plain.len()).unwrap(),
        expected
    );
}

#[test]
fn stored_blocks_and_false_alignment_fall_back_exactly() {
    // Includes an embedded valid-looking header at the halfway split,
    // which must not let a raw stream bypass boundary verification.
    let mut raw = Vec::new();
    for i in 0..39 {
        raw.extend(super::stored(&vec![i; 60_000], i == 38));
    }
    let size = 39 * 60_000;
    let expected = sequential(&raw, size).unwrap();
    assert_eq!(speculate(&raw, size, 2).unwrap(), expected);
    let middle = raw.len() / 2;
    raw[middle..middle + 5].copy_from_slice(&[0, 0, 0, 255, 255]);
    assert!(speculate(&raw, size, 2).is_none());
    assert_eq!(
        decode_flate_parallel(&raw, size).unwrap(),
        sequential(&raw, size).unwrap()
    );
}

#[test]
fn parallel_small_random_and_corrupt_inputs() {
    assert_eq!(decode_flate_parallel(&[3, 0], 0).unwrap(), b"");
    assert_eq!(
        decode_flate_parallel(&super::dynamic_run(4), 1033).unwrap(),
        vec![b'A'; 1033]
    );
    let mut state = 123u32;
    let mut random: Vec<u8> = (0..(2 << 20))
        .map(|_| {
            state = state.wrapping_mul(1103515245).wrapping_add(12345);
            (state >> 16) as u8
        })
        .collect();
    random[0] = 7; // Reserved RFC 1951 block type.
    for n in [0, 1, 16, 511, random.len()] {
        let parse = |r: crate::NovaResult<Vec<u8>>| r.unwrap_err().to_string();
        assert_eq!(
            parse(decode_flate_parallel(&random[..n], 1 << 20)),
            parse(sequential(&random[..n], 1 << 20))
        );
    }
}

#[test]
fn fifteen_bit_codes_and_short_raw_tail() {
    use std::io::Read;
    let mut w = Writer::default();
    w.field(5, 3);
    w.field(0, 5);
    w.field(0, 5);
    w.field(15, 4);
    // Fixed-width alphabet for lengths 0..15, no repeats.
    for i in 0..19 {
        w.field(if i < 3 { 0 } else { 4 }, 3);
    }
    for i in 0..258 {
        w.huffman(
            match i {
                0..=14 => i + 1,
                256 => 15,
                _ => 0,
            },
            4,
        );
    }
    // Exercise both the batch and the single-byte paths on the same
    // secondary-table lookups, including a partial final input word.
    let expected = (0..15).collect::<Vec<_>>().repeat(32);
    for _ in 0..32 {
        for len in 1..=15 {
            w.huffman((1 << len) - 2, len as u8);
        }
    }
    w.huffman(32767, 15);
    let mut decoder = super::FlateDecoder::new(super::OneByte(&w.bytes), expected.len());
    let mut actual = Vec::new();
    decoder.read_to_end(&mut actual).unwrap();
    assert_eq!(actual, expected);
    assert_eq!(decode_flate(&w.bytes, expected.len()).unwrap(), expected);
    assert!(decode_flate(&w.bytes[..w.bytes.len() - 1], expected.len()).is_err());
}

#[test]
fn markers_survive_entire_chunks_and_repeated_window_wraps() {
    // All matches have distance 8. Only the initial stored block contains
    // real bytes, so every later chunk depends transitively on its seed.
    let mut w = Writer::default();
    for block in 0..29 {
        w.field(4 | u16::from(block == 28), 3);
        w.field(29, 5);
        w.field(5, 5);
        w.field(14, 4);
        for i in 0..18 {
            w.field(if matches!(i, 2 | 3 | 15 | 17) { 2 } else { 0 }, 3);
        }
        // Code-length 1 for EOB, length 258 and distance symbol 5.
        for i in 0..292 {
            w.huffman(u16::from(matches!(i, 256 | 285 | 291)), 2);
        }
        for _ in 0..31 {
            w.huffman(1, 1);
            w.huffman(0, 1);
            w.field(1, 1);
        }
        w.huffman(0, 1);
    }
    let seed = b"abcdefgh";
    let size = seed.len() + 29 * 31 * 258;
    let mut input = super::stored(seed, false);
    input.extend(&w.bytes);
    let plain = speculate(&input, size, 4).expect("transitive raw history");
    assert_eq!(plain, sequential(&input, size).unwrap());
    assert!(plain.iter().zip(seed.iter().cycle()).all(|(a, b)| a == b));

    let mut short = super::stored(&seed[1..], false);
    short.extend(&w.bytes);
    assert!(speculate(&short, size, 4).is_none());
    assert!(sequential(&short, size).is_err());
}

#[test]
fn complete_raw_eob_does_not_request_more_input() {
    use std::io::{self, Read};
    struct HardEnd<'a>(&'a [u8]);
    impl Read for HardEnd<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.0.is_empty() {
                return Err(io::Error::other("read past final byte"));
            }
            self.0.read(&mut buf[..1])
        }
    }
    let mut w = Writer::default();
    w.field(3, 3);
    for _ in 0..5 {
        w.huffman(400, 9);
    }
    w.huffman(0, 7); // seven-bit EOB in final byte, nine-bit primary table
    let mut decoder = super::FlateDecoder::new(HardEnd(&w.bytes), 5);
    let mut plain = Vec::new();
    decoder.read_to_end(&mut plain).unwrap();
    assert_eq!(plain, [144; 5]);
}

#[test]
fn stored_copy_discards_partial_word_lookahead() {
    // The second 64-bit refill begins between bytes. Its last three bits
    // belong to the stored payload, which bypasses the bit buffer.
    let mut w = Writer::default();
    w.field(2, 3);
    for _ in 0..8 {
        w.huffman(48, 8);
    }
    w.huffman(0, 7);
    w.field(0, 3);
    w.field(0, 3); // stored byte alignment
    w.field(20, 16);
    w.field(!20, 16);
    w.bytes.extend([255; 20]);
    w.bytes.extend([3, 0]); // empty final fixed block
    let mut expected = vec![0; 8];
    expected.extend([255; 20]);
    assert_eq!(decode_flate(&w.bytes, 28).unwrap(), expected);
}

#[test]
#[ignore = "set FLATE_FILE, FLATE_OFFSET and FLATE_LENGTH to benchmark a file range"]
fn streaming_file_throughput() {
    use crate::{FlateDecoder, ParallelFlateReader};
    use std::io::{Read, Seek, SeekFrom};
    let number = |key| std::env::var(key).unwrap().parse::<u64>().unwrap();
    let len = number("FLATE_LENGTH");
    let source = || {
        let mut f = std::fs::File::open(std::env::var("FLATE_FILE").unwrap()).unwrap();
        f.seek(SeekFrom::Start(number("FLATE_OFFSET"))).unwrap();
        f.take(len)
    };
    let mut buf = vec![0; 256 << 10];
    let mut times = vec![];
    for _ in 0..3 {
        let start = Instant::now();
        let mut reader = ParallelFlateReader::new(source(), len, usize::MAX);
        let mut n = 0;
        loop {
            let got = reader.read(&mut buf).unwrap();
            if got == 0 {
                break;
            }
            std::hint::black_box(&buf[..got]);
            n += got;
        }
        times.push(start.elapsed());
        eprintln!("{n} bytes in {:?}", times.last().unwrap());
    }
    let mut seq = FlateDecoder::new(source(), usize::MAX);
    let mut par = ParallelFlateReader::new(source(), len, usize::MAX);
    let mut check = vec![0; buf.len()];
    loop {
        let n = seq.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        par.read_exact(&mut check[..n]).unwrap();
        assert_eq!(&check[..n], &buf[..n]);
    }
    assert_eq!(par.read(&mut buf).unwrap(), 0);
}

#[test]
fn streaming_parallel_dynamic_boundaries_limits_and_interrupted_input() {
    use crate::ParallelFlateReader;
    use std::io::{self, Read};

    let (wrapped, plain) = dynamic_stream(150);
    assert!(wrapped.len() >= 2 << 20);
    let raw = &wrapped[2..wrapped.len() - 4];
    // Both wrapped and raw streams cross bit-aligned block boundaries
    // and use history produced by the previous worker.
    for (input, cap) in [
        (wrapped.as_slice(), plain.len()),
        (raw, usize::MAX),
        (&wrapped[..wrapped.len() - 3], plain.len()),
        (&wrapped, 343_123),
        (&wrapped, plain.len() - 1),
    ] {
        let mut reader = ParallelFlateReader::new(input, input.len() as u64, cap);
        assert_eq!(reader.read(&mut []).unwrap(), 0);
        let mut buf = [0; 3019];
        let mut at = 0;
        loop {
            match reader.read(&mut buf) {
                Ok(0) => {
                    assert_eq!(at, plain.len());
                    break;
                }
                Ok(n) => {
                    assert!(at + n <= cap);
                    assert_eq!(&buf[..n], &plain[at..at + n]);
                    at += n;
                }
                Err(e) => {
                    assert_eq!(e.kind(), io::ErrorKind::InvalidData);
                    assert_eq!(at, cap);
                    assert!(cap < plain.len());
                    break;
                }
            }
        }
        assert_eq!(reader.read(&mut buf).unwrap(), 0);
    }

    struct Fault;
    impl Read for Fault {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("source stopped"))
        }
    }
    let source = wrapped[..1_234_567].chain(Fault);
    let mut reader = ParallelFlateReader::new(source, wrapped.len() as u64, usize::MAX);
    let mut prefix = vec![];
    let error = reader.read_to_end(&mut prefix).unwrap_err();
    assert_eq!(error.to_string(), "source stopped");
    assert!(!prefix.is_empty() && plain.starts_with(&prefix));

    // Early drop while speculative workers still have chunks queued.
    let mut reader = ParallelFlateReader::new(&wrapped[..], wrapped.len() as u64, usize::MAX);
    reader.read_exact(&mut [0; 1]).unwrap();
}

#[test]
fn streaming_parallel_small_stored_and_sync_flush() {
    use crate::ParallelFlateReader;
    use std::io::Read;
    let mut stream = vec![0x78, 0x9c];
    for _ in 0..33 {
        stream.extend(super::stored(&vec![42; 65535], false));
    }
    stream.extend(super::stored(&[], false));
    let len = stream.len();
    stream.extend_from_slice(b"outside stream");
    let mut source = stream.as_slice();
    let mut reader = ParallelFlateReader::new(&mut source, len as u64, usize::MAX);
    let mut decoded = vec![];
    reader.read_to_end(&mut decoded).unwrap();
    assert_eq!(decoded, vec![42; 33 * 65535]);
    drop(reader);
    assert_eq!(source, b"outside stream");
    let small = [0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0];
    let mut reader = ParallelFlateReader::new(&small[..], small.len() as u64, 5);
    decoded.clear();
    reader.read_to_end(&mut decoded).unwrap();
    assert_eq!(decoded, b"hello");
}

#[test]
fn fixed_batch_lengths_distances_and_split_matches() {
    use std::io::Read;
    let mut w = Writer::default();
    w.field(3, 3);
    let mut plain = Vec::new();
    for b in (0..=255u8).cycle().take(32768) {
        if b < 144 {
            w.huffman(48 + u16::from(b), 8);
        } else {
            w.huffman(400 + u16::from(b - 144), 9);
        }
        plain.push(b);
    }
    // Include folded extra bits, non-overlap, doubling, fill and a
    // maximum-distance reference into the wrapped circular window.
    for (d, bits, dist) in [
        (0, 0, 1),
        (1, 0, 2),
        (2, 0, 3),
        (3, 0, 4),
        (5, 1, 8),
        (7, 2, 16),
        (29, 13, 32768),
    ] {
        for (code, k, len) in [
            (257, 0, 3),
            (262, 0, 8),
            (265, 1, 12),
            (277, 4, 82),
            (284, 5, 258),
            (285, 0, 258),
        ] {
            if code < 280 {
                w.huffman(code - 256, 7);
            } else {
                w.huffman(192 + code - 280, 8);
            }
            w.field((1 << k) - 1, k);
            w.huffman(d, 5);
            w.field((1 << bits) - 1, bits);
            for _ in 0..len {
                plain.push(plain[plain.len() - dist]);
            }
        }
    }
    w.huffman(0, 7);
    for chunk in [7, 257, 258, 32768, 65536] {
        let mut reader = super::FlateDecoder::new(&w.bytes[..], plain.len());
        let mut got = vec![0; plain.len()];
        for out in got.chunks_mut(chunk) {
            reader.read_exact(out).unwrap();
        }
        assert_eq!(reader.read(&mut [0]).unwrap(), 0);
        assert!(got == plain);
    }
}

#[test]
fn batch_rejects_reserved_codes_after_a_valid_prefix() {
    use std::io::Read;
    for distance in [false, true] {
        let mut w = Writer::default();
        w.field(3, 3);
        for _ in 0..64 {
            w.huffman(48, 8);
        }
        if distance {
            w.huffman(1, 7);
            w.huffman(30, 5);
        } else {
            w.huffman(198, 8);
        }
        w.bytes.extend([0; 32]);
        let mut reader = super::FlateDecoder::new(&w.bytes[..], 1024);
        let mut got = [1; 1024];
        assert_eq!(reader.read(&mut got).unwrap(), 64);
        assert_eq!(&got[..64], &[0; 64]);
        assert!(reader.read(&mut got).is_err());
        assert_eq!(reader.read(&mut got).unwrap(), 0);
    }
}

#[test]
fn predicted_headers_and_full_distance_history() {
    use std::io::Read;
    let (wrapped, plain) = dynamic_stream_with_distance(150, true);
    assert!(wrapped.len() >= 2 << 20);
    // Each bit alignment in the wide candidate filter, including
    // headers whose code-length alphabet crosses a word boundary.
    for phase in 0..32 {
        let mut bytes = vec![0; 128 << 10];
        for (i, &byte) in wrapped[2..1026].iter().enumerate() {
            let at = i + phase / 8;
            let bits = u16::from(byte) << (phase % 8);
            bytes[at] |= bits as u8;
            bytes[at + 1] |= (bits >> 8) as u8;
        }
        assert_eq!(
            crate::flate_par::predict(&bytes, usize::MAX).map(|p| p.bit),
            Some(phase)
        );
    }
    let mut reader =
        crate::ParallelFlateReader::new(&wrapped[..], wrapped.len() as u64, plain.len());
    let mut actual = vec![];
    reader.read_to_end(&mut actual).unwrap();
    assert_eq!(actual, plain);
}

#[test]
fn dynamic_literal_length_pairs_verify_history_before_committing() {
    // A one-bit literal and a two-bit length can be decoded together.
    // The literal itself supplies history for the first distance-one copy.
    for bad in [false, true] {
        let mut w = Writer::default();
        w.field(5, 3);
        w.field(9, 5);
        w.field(4, 5);
        w.field(15, 4);
        for i in 0..19 {
            w.field(if i < 3 { 0 } else { 4 }, 3);
        }
        for i in 0..266 {
            w.huffman(
                match i {
                    65 => 1,
                    257 => 2,
                    258 => 3,
                    256 => 4,
                    259..=264 => i - 254,
                    265 => 10,
                    _ => 0,
                },
                4,
            );
        }
        for length in [1, 0, 0, 0, 1] {
            w.huffman(length, 4);
        }
        for i in 0..1024 {
            w.huffman(0, 1);
            w.huffman(2, 2);
            if i == 0 && !bad {
                w.huffman(0, 1);
            } else {
                w.huffman(1, 1);
                w.field(0, 1);
            }
        }
        w.huffman(14, 4);
        if bad {
            use std::io::Read;
            let mut reader = crate::FlateDecoder::new(w.bytes.as_slice(), 4096);
            let mut prefix = vec![];
            assert!(reader.read_to_end(&mut prefix).is_err());
            assert_eq!(prefix, b"A");
        } else {
            assert_eq!(decode_flate(&w.bytes, 4096).unwrap(), vec![b'A'; 4096]);
            assert!(decode_flate(&w.bytes, 4095).is_err());
        }
    }
}

// Mix byte-aligned stored data, fixed distance-one copies of the last
// stored literal and dynamic runs. Inject plausible false boundaries.
fn mixed_stream(blocks: usize, dynamic_prefix: bool) -> (Vec<u8>, Vec<u8>) {
    let mut w = Writer::default();
    let mut plain = Vec::new();
    if dynamic_prefix {
        // A short stored prefix followed by dynamic data exercises
        // speculation before the oversized run triggers fallback.
        w.bytes.extend(super::stored(&[], false));
        super::write_dynamic_run(&mut w, 128, false);
        plain.resize(1 + 128 * 258, b'A');
    }
    for block in 0..blocks {
        let byte = block as u8;
        let mut payload = vec![byte; 60_000];
        payload[32_000..32_005].copy_from_slice(&[0, 0, 0, 255, 255]);
        w.field(0, 3);
        w.used = 0; // align to the next byte
        w.bytes.extend(&super::stored(&payload, false)[1..]);
        plain.extend(payload);

        w.field(2, 3);
        for _ in 0..32 {
            w.huffman(197, 8);
            w.huffman(0, 5);
        }
        w.huffman(0, 7);
        plain.resize(plain.len() + 32 * 258, byte);

        // A wide smooth stripe forces a lossless transition from a
        // verified chunk to the sequential tail (>5 MiB expansion).
        let matches = if block == blocks / 2 { 21_000 } else { 512 };
        super::write_dynamic_run(&mut w, matches, block + 1 == blocks);
        plain.resize(plain.len() + 1 + 258 * matches, b'A');
    }
    (w.bytes, plain)
}

#[test]
fn ascii85_mixed_blocks_length_estimates_and_large_runs() {
    use crate::{Ascii85Reader, FlateDecoder, ParallelFlateReader, decode_ascii85};
    use std::io::Read;

    let (compressed, expected) = mixed_stream(40, true);
    let len = compressed.len() as u64;
    assert!(len * 95 / 100 >= 2 << 20);
    let encoded = super::ascii::encode85(&compressed);
    assert_eq!(
        decode_ascii85(&encoded, compressed.len()).unwrap(),
        compressed
    );
    let source = || Ascii85Reader::new(&encoded[..], compressed.len());
    let mut plain = Vec::new();
    FlateDecoder::new(source(), expected.len())
        .read_to_end(&mut plain)
        .unwrap();
    assert!(plain == expected);
    for hint in [
        len * 95 / 100,
        len * 105 / 100,
        encoded.len() as u64 * 4 / 5,
    ] {
        let mut reader = ParallelFlateReader::with_length_hint(source(), hint, expected.len());
        plain.clear();
        reader.read_to_end(&mut plain).unwrap();
        assert!(plain == expected);
    }
    let mut reader = ParallelFlateReader::with_length_hint(source(), len, expected.len() - 1);
    plain.clear();
    assert!(reader.read_to_end(&mut plain).is_err());
    assert!(plain == expected[..expected.len() - 1]);
}

#[test]
#[ignore = "release mixed stream throughput"]
fn mixed_throughput() {
    use crate::{FlateDecoder, ParallelFlateReader};
    use std::io::Read;
    let (src, plain) = mixed_stream(320, false);
    let mut dst = vec![0; 256 << 10];
    for _ in 0..4 {
        for parallel in [false, true] {
            let start = Instant::now();
            let mut r: Box<dyn Read> = if parallel {
                Box::new(ParallelFlateReader::new(
                    &src[..],
                    src.len() as u64,
                    plain.len(),
                ))
            } else {
                Box::new(FlateDecoder::new(&src[..], plain.len()))
            };
            let mut n = 0;
            loop {
                let m = r.read(&mut dst).unwrap();
                if m == 0 {
                    break;
                }
                std::hint::black_box(&dst[..m]);
                n += m;
            }
            eprintln!(
                "parallel={parallel} {} {} {:?}",
                src.len(),
                n,
                start.elapsed()
            );
            assert_eq!(n, plain.len());
        }
    }
}

#[test]
fn stored_header_before_dynamic_at_each_byte_alignment() {
    let (wrapped, _) = dynamic_stream_with_distance(1, true);
    for offset in 0..4 {
        let mut stream = vec![0x42; offset];
        stream.extend(super::stored(b"plain", false));
        stream.extend(&wrapped[2..]);
        assert_eq!(
            crate::flate_par::predict(&stream, usize::MAX).map(|p| p.bit),
            Some(8 * offset)
        );
    }
}

#[test]
fn resume_with_prefetched_bits_and_history_at_every_phase() {
    use crate::FlateDecoder;
    use std::{collections::VecDeque, io::Read};
    for phase in 0..8 {
        let mut w = Writer::default();
        w.field(2, 3);
        // Nine-bit literal codes shift the next header by one bit each.
        for _ in 0..phase {
            w.huffman(400, 9);
        }
        for _ in 0..32769 {
            w.huffman(48 + 65, 8);
        }
        w.huffman(0, 7);
        let expected_skip = w.used;
        w.field(3, 3);
        w.huffman(197, 8);
        w.huffman(29, 5);
        w.field(8191, 13);
        w.huffman(0, 7);
        for split in [17, w.bytes.len()] {
            let input = VecDeque::from(w.bytes[..split].to_vec()).chain(&w.bytes[split..]);
            let mut reader = FlateDecoder::new(input, usize::MAX);
            reader.stop_after(1024);
            let mut plain = Vec::new();
            reader.read_to_end(&mut plain).unwrap();
            assert!(reader.paused());
            let (replay, source, window, total, skip) = reader.into_paused();
            assert_eq!(skip, usize::from(expected_skip));
            assert_eq!(total, 32769 + phase);
            let mut next = FlateDecoder::resume(
                replay.chain(source),
                total + 258,
                total,
                window,
                false,
                skip as u8,
            );
            next.read_to_end(&mut plain).unwrap();
            assert_eq!(&plain[total..], &[65; 258]);
            assert_eq!(plain, sequential(&w.bytes, usize::MAX).unwrap());
        }
    }
}

#[test]
fn long_fixed_block_between_dynamic_and_stored_runs() {
    use crate::ParallelFlateReader;
    use std::io::Read;
    let mut w = Writer::default();
    super::write_dynamic_run(&mut w, 32, false);
    w.field(2, 3);
    for _ in 0..300_000 {
        w.huffman(49, 8);
    }
    w.huffman(0, 7);
    for i in 0..36 {
        w.field(u16::from(i == 35), 3);
        w.used = 0;
        w.bytes.extend(&super::stored(&vec![i; 65535], false)[1..]);
    }
    let expected = sequential(&w.bytes, usize::MAX).unwrap();
    let mut out = Vec::new();
    let mut reader = ParallelFlateReader::new(&w.bytes[..], w.bytes.len() as u64, expected.len());
    reader.read_to_end(&mut out).unwrap();
    assert!(out == expected);
    // An error in the resumed stream must preserve the same prefix.
    w.bytes.pop();
    out.clear();
    let mut reader = ParallelFlateReader::new(&w.bytes[..], w.bytes.len() as u64, expected.len());
    assert!(reader.read_to_end(&mut out).is_err());
    assert!(out == expected[..expected.len() - 1]);
}

#[test]
fn long_stored_prefix_resumes_parallel_dynamic_decoding() {
    use crate::ParallelFlateReader;
    use std::io::Read;
    // Start with >512 KiB of stored blocks (exceeding the initial prefetch window)
    // followed by >2 MiB of dynamic blocks in a zlib-wrapped stream.
    let (dyn_wrapped, dyn_plain) = dynamic_stream_with_distance(150, true);
    let mut stream = vec![0x78, 0x01];
    let mut expected = Vec::new();
    for i in 0u8..10 {
        let block = vec![i.wrapping_mul(37).wrapping_add(11); 65535];
        expected.extend_from_slice(&block);
        stream.extend_from_slice(&super::stored(&block, false));
    }
    // Strip the 2-byte zlib header and 4-byte adler trailer from dyn_wrapped,
    // then append a fresh combined zlib Adler-32 trailer.
    stream.extend_from_slice(&dyn_wrapped[2..dyn_wrapped.len() - 4]);
    expected.extend_from_slice(&dyn_plain);
    let mut adler = crate::flate::Adler::new();
    adler.update(&expected);
    stream.extend_from_slice(&adler.value().to_be_bytes());

    let mut out = Vec::new();
    let mut reader = ParallelFlateReader::new(&stream[..], stream.len() as u64, expected.len());
    reader.read_to_end(&mut out).unwrap();
    assert!(out == expected);
    // Verify pure stored multi-MiB streams also stay lossless and fast.
    let mut pure_stored = Vec::new();
    let mut stored_expected = Vec::new();
    for i in 0u8..40 {
        let block = vec![i; 65535];
        stored_expected.extend_from_slice(&block);
        pure_stored.extend_from_slice(&super::stored(&block, i == 39));
    }
    let mut out2 = Vec::new();
    let mut reader2 = ParallelFlateReader::new(
        &pure_stored[..],
        pure_stored.len() as u64,
        stored_expected.len(),
    );
    reader2.read_to_end(&mut out2).unwrap();
    assert!(out2 == stored_expected);
}

#[test]
fn fixed_predictor_walks_complete_tokens_and_requires_another_fixed_header() {
    // Start at a token inside a block. Vary the bit phase of its EOB by
    // including nine-bit literals, then a match with distance extra bits.
    for phase in 0..8 {
        let mut w = Writer::default();
        for _ in 0..200 {
            w.huffman(48 + 11, 8);
        }
        for _ in 0..phase {
            w.huffman(400, 9);
        }
        w.huffman(9, 7);
        w.field(1, 1);
        w.huffman(5, 5);
        w.field(1, 1);
        w.huffman(0, 7);
        let at = 200 * 8 + phase * 9 + 14 + 7;
        w.field(2, 3);
        w.bytes.extend([0; 8]);
        assert_eq!(crate::flate::predict_fixed(&w.bytes), Some(at));
        w.bytes[at / 8] |= 1 << (at % 8);
        assert_eq!(crate::flate::predict_fixed(&w.bytes), None);
    }
}
