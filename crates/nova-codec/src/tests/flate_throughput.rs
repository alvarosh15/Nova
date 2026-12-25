use super::{Writer, decode_flate, decode_flate_parallel};
use crate::{flate::sequential, flate_par::speculate};

use std::time::Instant;

// RFC 1951 §3.2.7. Each dynamic block starts with a length-258 match
// spanning the previous block, then alternates literal data and matches.
fn dynamic_stream(blocks: usize) -> (Vec<u8>, Vec<u8>) {
    let mut w = Writer::default();
    let mut plain = Vec::new();
    let mut state = 17u32;
    for block in 0..blocks {
        w.field(4 | u16::from(block + 1 == blocks), 3);
        w.field(29, 5);
        w.field(5, 5);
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
        for i in 0..6 {
            w.huffman(u16::from(i == 0 || i == 5), 2);
        }
        for run in 0..80 {
            if !plain.is_empty() {
                w.huffman(255, 8);
                let distance = if run % 3 == 1 {
                    w.huffman(0, 1);
                    1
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
    for len in 1..=15 {
        w.huffman((1 << len) - 2, len as u8);
    }
    w.huffman(32767, 15);
    let mut decoder = super::FlateDecoder::new(super::OneByte(&w.bytes), 15);
    let mut actual = Vec::new();
    decoder.read_to_end(&mut actual).unwrap();
    assert_eq!(actual, (0..15).collect::<Vec<_>>());
    assert!(decode_flate(&w.bytes[..w.bytes.len() - 1], 15).is_err());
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
