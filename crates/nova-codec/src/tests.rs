use super::*;
use std::io::{self, Read};

#[test]
fn ascii_hex_whitespace_padding_and_limits() {
    assert_eq!(
        decode_ascii_hex(b"\0a\tB\nc\r\x0c > ignored", 2).unwrap(),
        [0xab, 0xc0]
    );
    assert_eq!(
        decode_ascii_hex(b"0123456789ABCDEF", 8).unwrap(),
        0x0123456789abcdefu64.to_be_bytes()
    );
    assert!(decode_ascii_hex(b"x>", 10).is_err());
    assert!(decode_ascii_hex(b"001>", 1).is_err());
    assert!(decode_ascii_hex(b">", 0).unwrap().is_empty());
}

#[test]
fn ascii_hex_skips_junk_without_losing_nibble_alignment() {
    for input in [b"\x1a4!1]4\xff2?C>".as_slice(), b"4!14*2C", b"4142C>FF"] {
        assert_eq!(decode_ascii_hex(input, 3).unwrap(), [65, 66, 0xc0]);
        assert!(matches!(
            decode_ascii_hex(input, 2),
            Err(NovaError::LimitExceeded(_))
        ));
    }
}

#[test]
fn ascii85_tuples_and_partial_tails() {
    assert_eq!(decode_ascii85(b"87c UR\nDZ~>tail", 5).unwrap(), b"Hello");
    assert_eq!(decode_ascii85(b"z\0z~>", 8).unwrap(), [0; 8]);
    for digits in 2..=4 {
        assert_eq!(
            decode_ascii85(&b"!!!!"[..digits], 4).unwrap(),
            vec![0; digits - 1]
        );
    }
    assert_eq!(decode_ascii85(b"s8W-!~>", 4).unwrap(), [255; 4]);
    for input in [
        b"uuuuu".as_slice(),
        b"s8W-\"",
        b"!~>",
        b"!z",
        b"v",
        b"~",
        b"~x",
    ] {
        assert!(decode_ascii85(input, 32).is_err());
    }
    assert!(decode_ascii85(b"z", 3).is_err());
    assert!(decode_ascii85(b"!!!", 1).is_err());
}

#[test]
fn run_length_boundaries_and_errors() {
    let encoded = [0, 7, 255, 9, 129, 10, 128, 0];
    let mut expected = vec![7, 9, 9];
    expected.extend([10; 128]);
    assert_eq!(decode_run_length(&encoded, 131).unwrap(), expected);
    assert!(decode_run_length(&encoded, 130).is_err());
    let mut literal = vec![127];
    literal.extend(0..=128);
    assert_eq!(
        decode_run_length(&literal, 128).unwrap(),
        (0..128).collect::<Vec<_>>()
    );
    for bytes in [&[0u8][..], &[1, 0], &[129], &[0, 7], &[]] {
        assert!(decode_run_length(bytes, 10).is_err());
    }
}

fn params(predictor: u32, colors: u32, bits_per_component: u32, columns: u32) -> PredictorParams {
    PredictorParams {
        predictor,
        colors,
        bits_per_component,
        columns,
    }
}

#[test]
fn tiff_packed_components_wrap_and_keep_padding() {
    // Five 1-bit samples, then three untouched padding bits.
    assert_eq!(
        apply_predictor(&[0b1101_0101], &params(2, 1, 1, 5), 1).unwrap(),
        [0b1001_1101]
    );
    // Two 2-bit channels, two pixels: (3,1) + (2,3) = (1,0).
    assert_eq!(
        apply_predictor(&[0b1101_1011], &params(2, 2, 2, 2), 1).unwrap(),
        [0b1101_0100]
    );
    assert_eq!(
        apply_predictor(&[0xe3, 0x1a], &params(2, 1, 4, 3), 2).unwrap(),
        [0xe1, 0x2a]
    );
    assert_eq!(
        apply_predictor(&[0xfe, 0x34, 0x52], &params(2, 2, 4, 3), 3).unwrap(),
        [0xfe, 0x22, 0x74]
    );
}

#[test]
fn tiff_byte_and_word_samples_reset_each_row() {
    let data = [250, 5, 7, 10, 9, 254, 1, 2, 3, 4, 5, 6];
    assert_eq!(
        apply_predictor(&data, &params(2, 3, 8, 2), 12).unwrap(),
        [250, 5, 7, 4, 14, 5, 1, 2, 3, 5, 7, 9]
    );
    let data = [0xff, 0xff, 0, 0xff, 0, 2, 0, 1];
    assert_eq!(
        apply_predictor(&data, &params(2, 2, 16, 2), 8).unwrap(),
        [0xff, 0xff, 0, 0xff, 0, 1, 1, 0]
    );
    assert_eq!(
        apply_predictor(&data, &PredictorParams::default(), 8).unwrap(),
        data
    );
    assert!(apply_predictor(&data, &PredictorParams::default(), 7).is_err());
}

#[test]
fn png_all_row_filters_and_predictor_values() {
    let encoded = [
        0, 10, 20, 30, 1, 1, 2, 3, 2, 255, 1, 2, 3, 10, 20, 30, 4, 1, 2, 3,
    ];
    let expected = [10, 20, 30, 1, 3, 6, 0, 4, 8, 10, 27, 47, 11, 29, 50];
    for predictor in 10..=15 {
        let p = params(predictor, 1, 8, 3);
        assert_eq!(apply_predictor(&encoded, &p, 15).unwrap(), expected);
        let mut inplace = encoded.to_vec();
        predictor::apply_in_place(&mut inplace, &p, 20).unwrap();
        assert_eq!(inplace, expected);
    }
    let mut row = [255, 7, 8, 1, 2, 3];
    unfilter_png_row(1, &mut row, &[], 3).unwrap();
    assert_eq!(row, [255, 7, 8, 0, 9, 11]);
    let mut row = [128, 1];
    unfilter_png_row(3, &mut row, &[255; 2], 1).unwrap();
    assert_eq!(row, [255, 0]);
    // The upper-left pixel wins when left and above straddle it.
    let mut row = [246, 1];
    unfilter_png_row(4, &mut row, &[20, 30], 1).unwrap();
    assert_eq!(row, [10, 21]);
}

#[test]
fn predictor_dimensions_and_hostile_rows() {
    for p in [
        params(2, 0, 8, 1),
        params(2, 1, 0, 1),
        params(2, 1, 3, 1),
        params(2, 1, 8, 0),
        params(9, 1, 8, 1),
        params(15, u32::MAX, 16, u32::MAX),
        params(15, 1, 8, u32::MAX),
    ] {
        assert!(apply_predictor(&[], &p, 100).is_err());
    }
    assert!(apply_predictor(&[0, 1, 2], &params(15, 1, 8, 2), 1).is_err());
    assert!(apply_predictor(&[0, 1], &params(15, 1, 8, 2), 2).is_err());
    assert!(apply_predictor(&[1], &params(2, 1, 16, 1), 2).is_err());
    for (filter, bpp) in [(0, 0), (1, 3), (2, usize::MAX), (5, 1)] {
        assert!(unfilter_png_row(filter, &mut [0; 2], &[], bpp).is_err());
    }
    assert!(unfilter_png_row(0, &mut [0; 2], &[0], 1).is_err());
}

#[derive(Clone, Default)]
struct Writer {
    bytes: Vec<u8>,
    used: u8,
}

impl Writer {
    fn bit(&mut self, bit: u16, msb: bool) {
        if self.used == 0 {
            self.bytes.push(0);
        }
        let shift = if msb { 7 - self.used } else { self.used };
        *self.bytes.last_mut().unwrap() |= ((bit & 1) as u8) << shift;
        self.used = (self.used + 1) % 8;
    }

    fn lzw(&mut self, code: u16, width: u8) {
        for i in (0..width).rev() {
            self.bit(code >> i, true);
        }
    }

    fn field(&mut self, value: u16, width: u8) {
        for i in 0..width {
            self.bit(value >> i, false);
        }
    }

    fn huffman(&mut self, code: u16, width: u8) {
        for i in (0..width).rev() {
            self.bit(code >> i, false);
        }
    }
}

fn short_lzw(codes: &[u16]) -> Vec<u8> {
    let mut w = Writer::default();
    for &code in codes {
        w.lzw(code, 9);
    }
    w.bytes
}

#[test]
fn lzw_phrases_clear_and_unknown_next_code() {
    let encoded = short_lzw(&[256, 65, 66, 258, 260, 256, 97, 258, 257]);
    assert_eq!(decode_lzw(&encoded, true, 10).unwrap(), b"ABABABAaaa");
    assert!(decode_lzw(&encoded, true, 9).is_err());
    for codes in [
        &[256, 258, 257][..],
        &[65, 259, 257],
        &[256, 65, 66],
        &[65, 66, 256, 258, 257],
    ] {
        assert!(decode_lzw(&short_lzw(codes), true, 100).is_err());
    }
    assert!(LzwParams::default().early_change);
}

#[test]
fn lzw_terminal_width_changes() {
    for early in [true, false] {
        for width in 9..=11 {
            // Vary the leading clear codes to exercise all eight pad lengths.
            for clears in 1..=8 {
                let mut w = Writer::default();
                for _ in 0..clears {
                    w.lzw(256, 9);
                }
                let count = (1 << width) - usize::from(early) - 257;
                let plain: Vec<_> = (0..count).map(|i| i as u8).collect();
                for (i, &b) in plain.iter().enumerate() {
                    let bits = match i + usize::from(early) {
                        0..=254 => 9,
                        255..=766 => 10,
                        _ => 11,
                    };
                    w.lzw(b.into(), bits);
                }
                assert!(decode_lzw(&w.bytes, early, count + 32).is_err());
                if early && width >= 10 {
                    // A real wider dictionary code can begin with the old
                    // EOD bits. Its following code must still be decoded.
                    let mut longer = w.clone();
                    longer.lzw(514, width + 1);
                    longer.lzw(257, width + 1);
                    let mut expected = plain.clone();
                    expected.extend([0, 1]);
                    assert_eq!(
                        decode_lzw(&longer.bytes, true, count + 2).unwrap(),
                        expected
                    );
                }
                let mut short = w.clone();
                short.lzw(257, width);
                if early {
                    assert_eq!(decode_lzw(&short.bytes, true, count).unwrap(), plain);
                    if short.used != 0 {
                        *short.bytes.last_mut().unwrap() |= 1;
                        assert!(decode_lzw(&short.bytes, true, count + 32).is_err());
                    }
                } else {
                    assert!(decode_lzw(&short.bytes, false, count + 32).is_err());
                }
                short.bytes.pop();
                assert!(decode_lzw(&short.bytes, early, count + 32).is_err());

                w.lzw(257, width + 1);
                assert_eq!(decode_lzw(&w.bytes, early, count).unwrap(), plain);
                let last = w.bytes.pop().unwrap();
                assert!(decode_lzw(&w.bytes, early, count + 32).is_err());
                w.bytes.extend([last, 0, 0]);
                assert_eq!(decode_lzw(&w.bytes, early, count).unwrap(), plain);
            }
        }
    }
}

#[test]
fn lzw_all_widths_and_reset_after_full_dictionary() {
    for early in [true, false] {
        let mut w = Writer::default();
        w.lzw(256, 9);
        let expected: Vec<u8> = (0..4200).map(|i| i as u8).collect();
        for (i, &byte) in expected.iter().enumerate() {
            let width = match i + usize::from(early) {
                0..=254 => 9,
                255..=766 => 10,
                767..=1790 => 11,
                _ => 12,
            };
            w.lzw(byte.into(), width);
        }
        w.lzw(256, 12);
        w.lzw(257, 9);
        assert_eq!(decode_lzw(&w.bytes, early, 4200).unwrap(), expected);
    }
}

fn stored(payload: &[u8], last: bool) -> Vec<u8> {
    let len = u16::try_from(payload.len()).unwrap();
    let mut out = vec![u8::from(last)];
    out.extend(len.to_le_bytes());
    out.extend((!len).to_le_bytes());
    out.extend(payload);
    out
}

fn dynamic_header(w: &mut Writer) {
    write_dynamic_header(w, true);
}

fn write_dynamic_header(w: &mut Writer, last: bool) {
    w.field(4 | u16::from(last), 3);
    w.field(29, 5); // 286 literal/length symbols
    w.field(0, 5); // 1 distance symbol
    w.field(14, 4); // 18 code lengths
    // Alphabet 0,1,2,18 each with two-bit codes.
    for i in 0..18 {
        w.field(if matches!(i, 2 | 3 | 15 | 17) { 2 } else { 0 }, 3);
    }
}

fn dynamic_run(matches: usize) -> Vec<u8> {
    let mut w = Writer::default();
    write_dynamic_run(&mut w, matches, true);
    w.bytes
}

fn write_dynamic_run(w: &mut Writer, matches: usize, last: bool) {
    write_dynamic_header(w, last);
    // 'A' = 0, EOB = 10, length 258 = 11, distance 1 = 0.
    let zeros = |w: &mut Writer, count| {
        w.huffman(3, 2);
        w.field(count - 11u16, 7);
    };
    zeros(w, 65);
    w.huffman(1, 2);
    zeros(w, 138);
    zeros(w, 52);
    w.huffman(2, 2);
    zeros(w, 28);
    w.huffman(2, 2);
    w.huffman(1, 2);
    w.huffman(0, 1);
    for _ in 0..matches {
        w.huffman(3, 2);
        w.huffman(0, 1);
    }
    w.huffman(2, 2);
}

#[test]
fn flate_stored_fixed_and_zlib_trailers() {
    assert_eq!(decode_flate(&stored(b"plain", true), 5).unwrap(), b"plain");
    assert_eq!(decode_flate(&[3, 0], 0).unwrap(), b"");
    let mut wrapped = [
        0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15,
    ];
    assert_eq!(decode_flate(&wrapped[2..9], 5).unwrap(), b"hello");
    for valid in [true, false] {
        let mut reader = FlateDecoder::new(&wrapped[..], 5);
        let mut out = Vec::new();
        reader.read_to_end(&mut out).unwrap();
        assert_eq!(out, b"hello");
        assert_eq!(reader.checksum_valid(), Some(valid));
        assert_eq!(decode_flate(&wrapped, 5).unwrap(), b"hello");
        wrapped[12] ^= 1;
    }
    for end in 0..9 {
        assert!(decode_flate(&wrapped[..end], 100).is_err());
    }
    for end in 9..wrapped.len() {
        check_unfinished_zlib(&wrapped[..end], b"hello");
    }
    assert!(matches!(
        decode_flate(&[0x78, 0x20], 100),
        Err(NovaError::Unsupported(_))
    ));
}

fn check_unfinished_zlib(input: &[u8], expected: &[u8]) {
    let cap = expected.len();
    let mut reader = FlateDecoder::new(OneByte(input), cap);
    let mut out = Vec::new();
    reader.read_to_end(&mut out).unwrap();
    assert_eq!(out, expected);
    assert_eq!(reader.checksum_valid(), None);
    assert_eq!(decode_flate_parallel(input, cap).unwrap(), expected);
    let filters = [FilterSpec::Flate(FlateParams::default())];
    let budget = Budget {
        max_stream_output_bytes: cap,
        ..Default::default()
    };
    assert_eq!(
        decode_filter_chain(input, &filters, &budget).unwrap(),
        expected
    );
    assert!(matches!(
        decode_flate(input, cap - 1),
        Err(NovaError::LimitExceeded(_))
    ));
}

#[test]
fn flate_wrapped_eof_after_sync_flush_or_complete_symbol() {
    let mut sync = vec![0x78, 0x9c];
    sync.extend(stored(b"prefix", false));
    sync.extend(stored(b"", false));
    check_unfinished_zlib(&sync, b"prefix");
    assert!(decode_flate(&sync[2..], 6).is_err());
    // If more input follows the flush, it must be decoded and validated.
    sync.extend(stored(b"tail", true));
    check_unfinished_zlib(&sync, b"prefixtail");
    sync.pop();
    assert!(decode_flate(&sync, 10).is_err()); // short stored payload

    let mut w = Writer::default();
    w.field(3, 3);
    for _ in 0..5 {
        w.huffman(400, 9); // literal 144, exactly 48 bits including header
    }
    let mut wrapped = vec![0x78, 0x9c];
    wrapped.extend(&w.bytes);
    check_unfinished_zlib(&wrapped, &[144; 5]);
    assert!(decode_flate(&w.bytes, 5).is_err());
    wrapped.pop();
    assert!(decode_flate(&wrapped, 5).is_err()); // partial Huffman code
}

#[test]
fn flate_boundary_recovery_does_not_mask_io_or_block_errors() {
    struct Fault;
    impl Read for Fault {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("source failed"))
        }
    }
    let mut input = vec![0x78, 0x9c];
    input.extend(stored(b"prefix", false));
    let mut reader = FlateDecoder::new(input.as_slice().chain(Fault), 6);
    let mut out = Vec::new();
    let err = reader.read_to_end(&mut out).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::Other);
    assert_eq!(out, b"prefix");
    input.push(7); // reserved block type
    assert!(matches!(decode_flate(&input, 6), Err(NovaError::Codec(_))));
}

#[test]
fn flate_understated_window_still_requires_real_history() {
    let mut w = Writer::default();
    w.field(3, 3);
    w.huffman(1, 7); // length 3
    w.huffman(24, 5); // distance 4097
    w.field(0, 11);
    w.huffman(0, 7);
    for n in [4096, 4097] {
        let mut encoded = vec![0x48, 0x89]; // CINFO advertises 4096
        let mut plain = vec![0; n];
        plain[..3].copy_from_slice(b"ABC");
        encoded.extend(stored(&plain, false));
        encoded.extend(&w.bytes);
        if n == 4096 {
            assert!(
                matches!(decode_flate(&encoded, 4100), Err(NovaError::Codec(msg)) if msg.contains("back-reference"))
            );
        } else {
            plain.extend(b"ABC");
            check_unfinished_zlib(&encoded, &plain);
        }
    }
}

#[test]
fn flate_dynamic_overlap_and_bomb_limit() {
    let encoded = dynamic_run(1000);
    let len = 1 + 258 * 1000;
    assert_eq!(decode_flate(&encoded, len).unwrap(), vec![b'A'; len]);
    assert!(matches!(
        decode_flate(&encoded, 17),
        Err(NovaError::LimitExceeded(_))
    ));
    assert!(decode_flate(&encoded[..encoded.len() - 1], len).is_err());
    let mut decoder = FlateDecoder::new(encoded.as_slice(), 17);
    let mut buf = [0; 100];
    assert_eq!(decoder.read(&mut buf).unwrap(), 17);
    assert_eq!(decoder.read(&mut []).unwrap(), 0);
    let error = decoder.read(&mut buf).unwrap_err();
    assert!(matches!(
        error.get_ref().unwrap().downcast_ref::<NovaError>(),
        Some(NovaError::LimitExceeded(_))
    ));
    assert_eq!(decoder.read(&mut buf).unwrap(), 0);
}

struct OneByte<'a>(&'a [u8]);

impl Read for OneByte<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = buf.len().min(1);
        self.0.read(&mut buf[..n])
    }
}

#[test]
fn flate_stream_cross_block_history_and_window_wrap() {
    let mut expected: Vec<u8> = (0..32768).map(|i| (i % 251) as u8).collect();
    let mut encoded = stored(&expected, false);
    let mut w = Writer::default();
    w.field(2, 3); // non-final fixed block
    w.huffman(197, 8); // 285 = length 258
    w.huffman(29, 5); // maximum distance 32768
    w.field(8191, 13);
    expected.extend_from_within(..258);
    w.huffman(511, 9); // literal 255
    expected.push(255);
    w.huffman(13, 7); // 269 = length 19 + 2 extra bits
    w.field(2, 2);
    w.huffman(4, 5); // distance 5 + extra bit
    w.field(1, 1);
    for _ in 0..21 {
        expected.push(expected[expected.len() - 6]);
    }
    w.huffman(0, 7);
    w.field(3, 3); // final fixed block, not byte aligned
    w.huffman(48, 8);
    w.huffman(0, 7);
    expected.push(0);
    encoded.extend(w.bytes);
    let mut decoder = FlateDecoder::new(OneByte(&encoded), expected.len());
    let mut out = Vec::new();
    let mut buf = [0; 13];
    loop {
        let n = decoder.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        out.extend_from_slice(&buf[..n]);
    }
    assert_eq!(out, expected);
    assert_eq!(decoder.checksum_valid(), None);
    assert_eq!(decode_flate(&encoded, expected.len()).unwrap(), out);
}

#[test]
fn flate_invalid_blocks_matches_and_huffman_trees() {
    for input in [
        &[7, 0][..],
        &[1, 0, 0, 0, 0],
        &[1, 1, 0, 254, 255],
        &[3, 2, 0],
    ] {
        assert!(matches!(decode_flate(input, 128), Err(NovaError::Codec(_))));
    }
    for lengths in [[1, 1, 1, 0], [0; 4], [2, 2, 0, 0]] {
        let mut w = Writer::default();
        w.field(5, 3);
        w.field(0, 14);
        for len in lengths {
            w.field(len, 3);
        }
        assert!(
            matches!(decode_flate(&w.bytes,10),Err(NovaError::Codec(msg)) if msg.contains("Huffman tree"))
        );
    }
    let mut w = Writer::default();
    dynamic_header(&mut w);
    for _ in 0..3 {
        w.huffman(3, 2);
        w.field(127, 7);
    }
    assert!(
        matches!(decode_flate(&w.bytes,10),Err(NovaError::Codec(msg)) if msg.contains("overrun"))
    );
    let mut w = Writer::default();
    w.field(3, 3);
    w.huffman(1, 7); // length 3 without preceding data
    w.huffman(0, 5);
    assert!(
        matches!(decode_flate(&w.bytes,10),Err(NovaError::Codec(msg)) if msg.contains("back-reference"))
    );
}

#[test]
fn filter_chain_order_limits_and_predictor_dispatch() {
    let mut budget = Budget {
        max_stream_output_bytes: 4,
        ..Budget::default()
    };
    let filters = [FilterSpec::AsciiHex, FilterSpec::RunLength];
    assert_eq!(
        decode_filter_chain(b"fd4180>", &filters, &budget).unwrap(),
        b"AAAA"
    );
    assert_eq!(decode_filter_chain(b"abc", &[], &budget).unwrap(), b"abc");
    assert!(decode_filter_chain(b"abcde", &[], &budget).is_err());
    assert!(matches!(
        decode_filter(&[], &FilterSpec::Unsupported("test".into()), &budget),
        Err(NovaError::Unsupported(_))
    ));
    assert_eq!(
        decode_filter(b"z", &FilterSpec::Ascii85, &budget).unwrap(),
        [0; 4]
    );
    let predictor = Some(params(15, 1, 8, 1));
    let flate = FilterSpec::Flate(FlateParams { predictor });
    let lzw = FilterSpec::Lzw(LzwParams {
        predictor,
        ..LzwParams::default()
    });
    let encoded = stored(&[0, 2, 2, 3], true);
    assert_eq!(decode_filter(&encoded, &flate, &budget).unwrap(), [2, 5]);
    assert_eq!(
        decode_filter(&short_lzw(&[256, 0, 2, 2, 3, 257]), &lzw, &budget).unwrap(),
        [2, 5]
    );
    budget.max_stream_output_bytes = 3;
    assert!(decode_filter(&encoded, &flate, &budget).is_err());
    assert!(decode_filter_chain(b"fd4180>", &filters, &budget).is_err());
    budget.max_memory_bytes = 5;
    budget.max_stream_output_bytes = 10;
    assert!(decode_filter_chain(b"fd4180>", &filters, &budget).is_err());
}

#[test]
fn dynamic_literal_only_block_with_all_repeat_forms() {
    let mut w = Writer::default();
    w.field(5, 3);
    w.field(0, 5); // 257 literals/lengths
    w.field(0, 5); // one zero-length distance code
    w.field(10, 4);
    // Canonical code-length symbols: 0=00, 3=01, 16=10, 17=110, 18=111.
    for len in [2, 3, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2] {
        w.field(len, 3);
    }
    w.huffman(6, 3);
    w.field(0, 3); // three zero lengths
    w.huffman(1, 2);
    w.huffman(2, 2);
    w.field(3, 2); // repeat length 3 six more times
    for run in [138, 108] {
        w.huffman(7, 3);
        w.field(run - 11, 7);
    }
    w.huffman(1, 2); // EOB
    w.huffman(0, 2); // no distance codes
    for symbol in 0..8 {
        w.huffman(symbol, 3);
    }
    assert_eq!(decode_flate(&w.bytes, 7).unwrap(), [3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn flate_late_read_error_preserves_valid_prefix() {
    let mut encoded = stored(b"intact", false);
    encoded.push(7); // reserved block type
    let mut reader = FlateDecoder::new(encoded.as_slice(), 20);
    let mut out = Vec::new();
    let error = reader.read_to_end(&mut out).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert_eq!(out, b"intact");
    assert!(matches!(
        decode_flate(&encoded, 20),
        Err(NovaError::Codec(_))
    ));
}

mod ascii;
mod flate_throughput;
mod streaming_image;

#[test]
fn png_filters_match_scalar_reference_with_partial_pixels() {
    for bpp in 1..=7 {
        for size in bpp..=bpp + 65 {
            let prev: Vec<_> = (0..size).map(|i| (i * 53 + size * 71) as u8).collect();
            for above in [&[][..], prev.as_slice()] {
                for filter in 0..=4 {
                    let mut row: Vec<_> = (0..size).map(|i| (i * 97 + size * 31) as u8).collect();
                    let mut expected = row.clone();
                    for i in 0..size {
                        let a = if i >= bpp {
                            i32::from(expected[i - bpp])
                        } else {
                            0
                        };
                        let b = i32::from(above.get(i).copied().unwrap_or(0));
                        let c = if i >= bpp {
                            i32::from(above.get(i - bpp).copied().unwrap_or(0))
                        } else {
                            0
                        };
                        let p = match filter {
                            0 => 0,
                            1 => a,
                            2 => b,
                            3 => (a + b) / 2,
                            _ => [a, b, c]
                                .into_iter()
                                .min_by_key(|v| (a + b - c - v).abs())
                                .unwrap(),
                        };
                        expected[i] = expected[i].wrapping_add(p as u8);
                    }
                    unfilter_png_row(filter, &mut row, above, bpp).unwrap();
                    assert_eq!(row, expected);
                }
            }
        }
    }
}

mod prefix;

#[test]
fn rgb_flat_spans_preserve_state_across_blocks_and_partial_pixels() {
    for filter in [1, 4] {
        for first in [[0; 3], [255; 3], [32, 45, 73]] {
            let mut row = vec![0; 48 * 5 + 2];
            row[..3].copy_from_slice(&first);
            row[96..99].copy_from_slice(&[42, 200, 7]);
            let above: Vec<_> = (0..row.len()).map(|i| (i * 97) as u8).collect();
            let mut expected = row.clone();
            for i in 0..row.len() {
                let left = if i < 3 { 0 } else { expected[i - 3] };
                let corner = if i < 3 { 0 } else { above[i - 3] };
                let prediction = if filter == 1 {
                    left
                } else {
                    let [a, b, c] = [left, above[i], corner].map(i32::from);
                    [a, b, c]
                        .into_iter()
                        .min_by_key(|v| (a + b - c - v).abs())
                        .unwrap() as u8
                };
                expected[i] = expected[i].wrapping_add(prediction);
            }
            unfilter_png_row(filter, &mut row, &above, 3).unwrap();
            assert_eq!(row, expected);
        }
    }
}
