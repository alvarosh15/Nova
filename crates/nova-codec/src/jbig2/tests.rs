use super::*;
use crate::{Budget, FilterSpec, decode_filter};
use huffman::{Bits, Table};

fn dot_dictionary(retain: bool, at_x: u8) -> Vec<u8> {
    // Arithmetic template 2 with one exported 1x1 black glyph.
    // DH=1, DW=1, pixel=1, DW=OOB, export runs 0 and 1. The MQ code
    // selects the midpoint of the resulting interval before termination.
    let mut dict = vec![
        8 | (u8::from(retain) << 1),
        0,
        at_x,
        255,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        1,
    ];
    dict.extend([0x93, 0xfc, 0x81, 0x80, 0x3f, 0xff, 0xac]);
    segment(16, 0, 0, &[], &dict)
}

fn dot_page(refine: bool) -> Vec<u8> {
    let mut stream = segment(17, 48, 1, &[], &info(8, 3, 0));
    // Huffman text at the top left, optionally refined with zero size
    // and position deltas and a single black MQ-coded pixel.
    let mut text = one_symbol_text(if refine { 0x8013 } else { 0x11 }, 1);
    if refine {
        text.extend(pack("0 0 00 0000000 0 1 0 0 0 0 00011"));
        text.extend([0xac, 255, 172]);
        text.extend(pack("01"));
    } else {
        text.extend(pack("0 0 00 0000000 0 01"));
    }
    stream.extend(segment(18, 6, 1, &[16], &text));
    let mut line = region(8, 1, 0, 2, 0);
    line.push(1);
    line.extend(mmr_black());
    stream.extend(segment(19, 38, 1, &[], &line));
    stream
}

#[test]
fn arithmetic_glyph_huffman_text_and_mmr_rule() {
    let globals = dot_dictionary(false, 2);
    for refine in [false, true] {
        let page = dot_page(refine);
        let combined = [globals.as_slice(), &page].concat();
        assert_eq!(decode_jbig2(&combined, None, 3).unwrap(), [0x7f, 0xff, 0]);
        assert_eq!(
            decode_jbig2(&page, Some(&globals), 3).unwrap(),
            [0x7f, 0xff, 0]
        );
    }
}

#[test]
fn pdf_filter_global_dictionary_and_budgets() {
    let stream = &dot_page(true);
    let spec = FilterSpec::Jbig2(Jbig2Params {
        globals: Some(dot_dictionary(false, 2)),
    });
    let mut budget = Budget {
        max_stream_output_bytes: 3,
        max_image_pixels: 24,
        ..Default::default()
    };
    assert_eq!(
        decode_filter(stream, &spec, &budget).unwrap(),
        [0x7f, 0xff, 0]
    );
    assert!(decode_jbig2(stream, None, 3).is_err());
    budget.max_image_pixels -= 1;
    assert_limit(decode_filter(stream, &spec, &budget));
    budget.max_image_pixels += 1;
    budget.max_stream_output_bytes -= 1;
    assert_limit(decode_filter(stream, &spec, &budget));
    budget.max_stream_output_bytes += 1;
    budget.max_memory_bytes = 512;
    assert_limit(decode_filter(stream, &spec, &budget));
}

fn pack(code: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, c) in code.bytes().filter(|&c| c != b' ').enumerate() {
        if i % 8 == 0 {
            out.push(0);
        }
        assert!(c == b'0' || c == b'1');
        out[i / 8] |= (c - b'0') << (7 - i % 8);
    }
    out
}

#[test]
fn standard_huffman_codes_and_escapes() {
    for (i, (code, value)) in [
        ("10 00000001", 17),
        ("1110 111", 10),
        ("11111110 11111111", -1),
        ("11110 000000", 12),
        ("1111110 00000000", -255),
        ("1011 11111", -1),
        ("000 00000000", -512),
        ("1010", -1),
        ("010 1", 0),
        ("00 01", -1),
        ("1101 1", 6),
        ("1111010", 10),
        ("101 111", 14),
        ("111", 2),
        ("111100 10", -6),
    ]
    .into_iter()
    .enumerate()
    {
        let table = Table::standard(i + 1).unwrap();
        assert_eq!(
            table.number(&mut Bits::new(&pack(code))).unwrap(),
            value,
            "B.{}",
            i + 1
        );
        assert!(table.decode(&mut Bits::new(&[])).is_err());
    }
    for (n, code) in [
        (2, "111111"),
        (3, "111110"),
        (8, "01"),
        (9, "00"),
        (10, "10"),
    ] {
        assert_eq!(
            Table::standard(n)
                .unwrap()
                .decode(&mut Bits::new(&pack(code)))
                .unwrap(),
            None
        );
    }
    for (prefix, expected) in [("1111110", -28), ("1111111", 28)] {
        let data = pack(&format!("{prefix}{:032b}", 3));
        assert_eq!(
            Table::standard(15)
                .unwrap()
                .number(&mut Bits::new(&data))
                .unwrap(),
            expected
        );
    }
}

fn segment(n: u32, kind: u8, page: u32, refs: &[u32], data: &[u8]) -> Vec<u8> {
    let mut result = n.to_be_bytes().to_vec();
    result.push(kind | if page > 255 { 64 } else { 0 });
    if refs.len() <= 4 {
        result.push((refs.len() as u8) << 5);
    } else {
        result.extend((0xe0000000 | refs.len() as u32).to_be_bytes());
        result.extend(vec![0; (refs.len() + 1).div_ceil(8)]);
    }
    for id in refs {
        let bytes = id.to_be_bytes();
        result.extend(
            &bytes[if n <= 256 {
                3
            } else if n <= 65536 {
                2
            } else {
                0
            }..],
        );
    }
    if page > 255 {
        result.extend(page.to_be_bytes());
    } else {
        result.push(page as u8);
    }
    result.extend((data.len() as u32).to_be_bytes());
    result.extend(data);
    result
}

fn info(w: u32, h: u32, flags: u8) -> Vec<u8> {
    let mut bytes = w.to_be_bytes().to_vec();
    bytes.extend(h.to_be_bytes());
    bytes.extend([0; 8]);
    bytes.push(flags);
    bytes.extend(if h == u32::MAX { [128, 2] } else { [0, 0] });
    bytes
}

fn region(w: u32, h: u32, x: i32, y: i32, op: u8) -> Vec<u8> {
    let mut bytes = w.to_be_bytes().to_vec();
    bytes.extend(h.to_be_bytes());
    bytes.extend(x.to_be_bytes());
    bytes.extend(y.to_be_bytes());
    bytes.push(op);
    bytes
}

fn page(w: u32, h: u32, flags: u8) -> Vec<u8> {
    segment(1, 48, 1, &[], &info(w, h, flags))
}

fn mmr_black() -> Vec<u8> {
    // T.6 horizontal mode, white 0 followed by black 8.
    pack("001 00110101 000101")
}

#[test]
fn mmr_polarity_clipping_and_operators() {
    for (op, expected) in [(0, 0x03), (1, 0x0f), (2, 0x33), (3, 0x0c), (4, 0x03)] {
        let mut stream = page(8, 1, 64);
        let mut left = region(8, 1, -4, 0, 0);
        left.push(1);
        left.extend(mmr_black());
        stream.extend(segment(2, 39, 1, &[], &left));
        let mut right = region(8, 1, 2, 0, op);
        right.push(1);
        // H(white 0,black 4) and V(0).
        right.extend(pack("001 00110101 011 1"));
        stream.extend(segment(3, 38, 1, &[], &right));
        assert_eq!(
            decode_jbig2(&stream, None, 1).unwrap(),
            [expected],
            "op {op}"
        );
    }
    let mut stream = page(8, 1, 4 | (2 << 3));
    let mut image = region(8, 1, 0, 0, 0);
    image.push(1);
    image.extend(mmr_black());
    stream.extend(segment(2, 38, 1, &[], &image));
    assert_eq!(decode_jbig2(&stream, None, 1).unwrap(), [255]);
}

#[test]
fn generic_templates_with_moved_at_and_prediction() {
    for template in 0..4 {
        for prediction in [0, 8] {
            let mut stream = page(2, 1, 0);
            let mut data = region(2, 1, 0, 0, 0);
            data.extend([(template << 1) | prediction, 251, 0]);
            if template == 0 {
                data.extend([250, 0, 249, 0, 248, 0]);
            }
            // First decision is one. SLTP therefore copies the initial
            // white line, or without prediction the first pixel is black.
            data.extend([0xac, 0xff, 0xac]);
            stream.extend(segment(2, 38, 1, &[], &data));
            let expected = if prediction != 0 { 255 } else { 127 };
            assert_eq!(decode_jbig2(&stream, None, 1).unwrap(), [expected]);
        }
    }
}

#[test]
fn refinement_page_reference_and_intermediate_region() {
    for small in [0, 1] {
        let mut stream = page(8, 1, 0);
        let mut src = region(8, 1, 0, 0, 4);
        src.extend([1, 0x80]); // all white
        stream.extend(segment(2, 36, 1, &[], &src));
        let mut refined = region(8, 1, 0, 0, 4);
        refined.push(small | 2);
        if small == 0 {
            refined.extend([255, 255, 255, 255]);
        }
        refined.extend([0xac, 0xff, 0xac]);
        stream.extend(segment(3, 40, 1, &[2], &refined));
        stream.extend(segment(4, 42, 1, &[3], &refined));
        assert_eq!(decode_jbig2(&stream, None, 1).unwrap(), [255]);
        let mut replace = region(2, 1, 2, 0, 4);
        replace.extend([1, 0xac, 0xff, 0xac]);
        stream.extend(segment(5, 43, 1, &[], &replace));
        assert_eq!(decode_jbig2(&stream, None, 1).unwrap(), [0xdf]);
    }
}

#[test]
fn halftone_skip_mask_and_negative_grid_origin() {
    let mut stream = page(2, 1, 0);
    let mut patterns = vec![1, 1, 1, 0, 0, 0, 1]; // two one-pixel patterns
    patterns.extend(pack("001 000111 010")); // white 1, black 1
    stream.extend(segment(2, 16, 1, &[], &patterns));
    let mut half = region(2, 1, 0, 0, 0);
    half.push(8);
    for n in [3i32, 1, -256, 0] {
        half.extend(n.to_be_bytes());
    }
    half.extend([1, 0, 0, 0, 0xac, 0xff, 0xac]);
    stream.extend(segment(3, 22, 1, &[2], &half));
    assert_eq!(decode_jbig2(&stream, None, 1).unwrap(), [127]);
}

fn unknown(n: u32, data: &[u8], rows: u32) -> Vec<u8> {
    let mut seg = segment(n, 38, 1, &[], data);
    seg[7..11].fill(255);
    seg.extend(rows.to_be_bytes());
    seg
}

#[test]
fn striped_page_with_both_unknown_length_markers() {
    let mut stream = page(8, u32::MAX, 0);
    let mut a = region(8, u32::MAX, 0, 0, 0);
    a.push(1);
    a.extend(pack("001 00110101 000101 000000000001 000000000001"));
    a.extend([0, 0]);
    stream.extend(unknown(2, &a, 1));
    stream.extend(segment(3, 50, 1, &[], &1u32.to_be_bytes()));
    let mut b = region(2, 4, 0, 2, 0);
    b.extend([6, 2, 255, 0xac, 255, 0xac]);
    stream.extend(unknown(4, &b, 1));
    assert!(decode_jbig2(&stream, None, 4).is_err());
    stream.extend(segment(5, 50, 1, &[], &3u32.to_be_bytes()));
    stream.extend(segment(6, 49, 1, &[], &[]));
    assert_eq!(decode_jbig2(&stream, None, 4).unwrap(), [0, 255, 127, 255]);
    assert_limit(decode_jbig2(&stream, None, 3));
}

#[test]
fn random_access_long_page_and_reference_widths() {
    let mut result = b"\x97JB2\r\n\x1a\n\x02".to_vec();
    let mut data = Vec::new();
    for id in [0, 1, 2, 3, 4, 5] {
        result.extend(segment(id, 52, 0, &[], &[]));
    }
    let head = segment(256, 48, 1024, &[], &info(8, 1, 4));
    result.extend(&head[..14]);
    data.extend(&head[14..]);
    for n in [257, 65536, 65537] {
        let ext = segment(n, 62, 1024, &[0, 1, 2, 3, 4, 5, 256], &[0; 4]);
        result.extend(&ext[..ext.len() - 4]);
        data.extend([0; 4]);
    }
    result.extend(segment(65538, 51, 0, &[], &[]));
    result.extend(data);
    assert_eq!(decode_jbig2(&result, None, 1).unwrap(), [0]);
}

fn assert_limit(result: NovaResult<Vec<u8>>) {
    assert!(
        matches!(result, Err(NovaError::LimitExceeded(_))),
        "{result:?}"
    );
}

#[test]
fn jbig2_region_enorme() {
    for kind in [48, 36, 38, 42, 6, 23] {
        for bytes in [
            900_000_000u32.to_be_bytes().to_vec(),
            region(30_000, 30_000, 0, 0, 0),
        ] {
            let stream = segment(1, kind, 1, &[], &bytes);
            assert_limit(decode_jbig2(&stream, None, usize::MAX));
        }
    }
    assert_limit(decode_jbig2(&page(1, 1_000_000, 0), None, 125_000));
}

#[test]
fn jbig2_simbolos_miles() {
    for (exports, new) in [(0u32, 2_000_000_000u32), (2_000_000_000, 0), (0, u32::MAX)] {
        let mut data = vec![0, 1];
        data.extend(exports.to_be_bytes());
        data.extend(new.to_be_bytes());
        assert_limit(decode_jbig2(&segment(0, 0, 0, &[], &data), None, 1));
    }
    let mut text = region(1, 1, 0, 0, 0);
    text.extend([0, 0]);
    text.extend(u32::MAX.to_be_bytes());
    let mut stream = page(1, 1, 0);
    stream.extend(segment(2, 6, 1, &[], &text));
    assert_limit(decode_jbig2(&stream, None, 1));
}

#[test]
fn jbig2_ciclo() {
    for refs in [[2, 3], [3, 2], [0, 2]] {
        let mut stream = page(1, 1, 0);
        stream.extend(segment(2, 0, 1, &refs[..1], &[]));
        stream.extend(segment(3, 0, 1, &refs[1..], &[]));
        assert!(decode_jbig2(&stream, None, 32).is_err());
    }
    let mut stream = page(1, 1, 0);
    stream.extend(segment(1, 48, 1, &[], &info(1, 1, 0)));
    assert!(decode_jbig2(&stream, None, 32).is_err());
    assert_limit(decode_jbig2(&[0, 0, 0, 1, 0, 255, 255, 255, 255], None, 1));
}

#[test]
fn truncation_and_bad_markers() {
    let stream = page(8, 1, 0);
    for len in 0..stream.len() {
        assert!(decode_jbig2(&stream[..len], None, 1).is_err());
    }
    for tail in [&[1][..], &[1, 0], &[2, 3, 255, 0xac], &[6, 0, 0, 255, 172]] {
        let mut data = region(8, 1, 0, 0, 0);
        data.extend(tail);
        let mut bytes = stream.clone();
        bytes.extend(segment(2, 38, 1, &[], &data));
        assert!(decode_jbig2(&bytes, None, 1).is_err());
    }
    let mut data = region(8, 1, 0, 0, 0);
    data.extend([6, 2, 255, 255, 172]);
    for rows in [0, 2, u32::MAX] {
        let mut bytes = stream.clone();
        bytes.extend(unknown(2, &data, rows));
        assert!(decode_jbig2(&bytes, None, 1).is_err());
    }
}

fn table(flags: u8, low: i32, high: i32, code: &str) -> Vec<u8> {
    let mut t = vec![flags];
    t.extend(low.to_be_bytes());
    t.extend(high.to_be_bytes());
    t.extend(pack(code));
    segment(0, 53, 0, &[], &t)
}

fn diagonal_dictionary() -> Vec<u8> {
    // One two-row class. DH is 2 from the custom table, DW = 2,
    // OOB, then BMSIZE 0 and the uncompressed collective bitmap.
    let mut dictionary = vec![0, 13, 0, 0, 0, 1, 0, 0, 0, 1];
    dictionary.extend(pack("0 110 111111 00000"));
    dictionary.extend([128, 64]);
    dictionary.extend(pack("00000 00001"));
    segment(2, 0, 1, &[0], &dictionary)
}

fn one_symbol_text(flags: u16, count: u32) -> Vec<u8> {
    let mut data = region(8, 3, 0, 0, 0);
    data.extend(flags.to_be_bytes());
    data.extend([0, 0]);
    data.extend(count.to_be_bytes());
    // RUNCODE1 has a one-bit prefix, and is used once for ID 0.
    data.push(1);
    data.extend([0; 17]);
    data
}

#[test]
fn custom_code_table_and_transposed_text_corners() {
    let custom = table(0, 2, 3, "10 0 0");
    for corner in 0..4 {
        for transposed in [0, 64] {
            let mut stream = page(8, 3, 0);
            stream.extend(diagonal_dictionary());
            let mut data = one_symbol_text(5 | (corner << 4) | transposed, 1);
            // Initial and subsequent DT=1, first S=0, CURT=1, ID=0, OOB.
            data.extend(pack("0 0 00 0000000 1 0 01"));
            stream.extend(segment(3, 6, 1, &[2], &data));
            let expected = if transposed != 0 && corner < 2 {
                [0xbf, 0xdf, 255]
            } else if transposed == 0 && corner & 1 != 0 {
                [255, 0x7f, 0xbf]
            } else {
                [0x7f, 0xbf, 255]
            };
            assert_eq!(decode_jbig2(&stream, Some(&custom), 3).unwrap(), expected);
        }
    }
}

#[test]
fn huffman_refinement_block_with_alignment() {
    let mut stream = page(8, 3, 0);
    stream.extend(diagonal_dictionary());
    let mut data = one_symbol_text(0x8013, 1);
    data.extend(pack("0 0 00 0000000 0 1 0 0 0 0 00011"));
    data.extend([0xac, 255, 172]);
    data.extend(pack("01"));
    stream.extend(segment(3, 7, 1, &[2], &data));
    let out = decode_jbig2(&stream, Some(&table(0, 2, 3, "10 0 0")), 3).unwrap();
    assert_eq!(out[0], 0x7f);
    assert_eq!(out[2], 0xff);
}

#[test]
fn huffman_aggregation_and_export() {
    let mut stream = page(8, 3, 0);
    stream.extend(diagonal_dictionary());
    // One 4x2 symbol, composed of two copies of the imported 2x2.
    let mut dict = vec![0x10, 3, 0, 0, 0, 1, 0, 0, 0, 1];
    dict.extend(pack(
        "10 1110 001 00010 0 0 00 0000000 0 0 00 1 0 0 01 111111 00001 00001",
    ));
    stream.extend(segment(3, 0, 1, &[2], &dict));
    let mut data = one_symbol_text(0x11, 1);
    data.extend(pack("0 0 00 0000000 0 01"));
    stream.extend(segment(4, 6, 1, &[3], &data));
    assert_eq!(
        decode_jbig2(&stream, Some(&table(0, 2, 3, "10 0 0")), 3).unwrap(),
        [0x5f, 0xaf, 255]
    );
}

#[test]
fn malformed_huffman_tables() {
    let stream = page(1, 1, 0);
    for broken in [
        table(0, 1, 1, "10 0 0"),            // bounds
        table(0, 0, 1, "10 1 1"),            // three one-bit codes
        table(0, 0, 1, "00 0 0"),            // empty
        table(0, 0, 1, ""),                  // truncated
        table(0x70, 0, 1, "1 11111111 0 0"), // range shift 255
        table(0, 0, i32::MAX, "10"),         // truncated large table
    ] {
        assert!(decode_jbig2(&stream, Some(&broken), 1).is_err());
    }
    let mut missing = stream;
    missing.extend(diagonal_dictionary());
    assert!(decode_jbig2(&missing, None, 3).is_err());
    let bad_runs = [0xff; 20];
    assert!(
        Table::standard(1)
            .unwrap()
            .number(&mut Bits::new(&bad_runs[..1]))
            .is_err()
    );
}

#[test]
fn bounded_mutations_of_refined_glyph() {
    // Exercise bad prefix lengths, segment counts and coordinates while
    // retaining enough of a valid stream to reach the entropy decoders.
    let original = [dot_dictionary(false, 2), dot_page(true)].concat();
    let mut bytes = original.clone();
    for i in 0..original.len() {
        bytes[i] ^= 0xff;
        if let Ok(out) = decode_jbig2(&bytes, None, 448) {
            assert!(out.len() <= 448);
        }
        bytes[i] = original[i];
    }
}

#[test]
fn iso_32000_1_section_7_4_7_example_1() {
    // ISO 32000-1:2008 p. 33. PDF image stream and /JBIG2Globals.
    let data = b"000000013000010000001300000034000000420000000000
        00000040000000000002062000010000001e000000340000
        004200000000000000000200100000000231db51ce51ffac >";
    let globals = b"0000000000010000000032000003fffdff02fefefe000000
        01000000012ae225aea9a5a538b4d9999c5c8e56ef0f872
        7f2b53d4e37ef795cc5506dffac >";
    let spec = FilterSpec::Jbig2(Jbig2Params {
        globals: Some(crate::decode_ascii_hex(globals, 61).unwrap()),
    });
    let pixels =
        crate::decode_filter_chain(data, &[FilterSpec::AsciiHex, spec], &Budget::default())
            .unwrap();
    assert_eq!(pixels.len(), 7 * 66);
    // A single dictionary glyph is drawn twice, shifted by one
    // column and 26 rows. The last four bits on each row are padding.
    assert!(pixels[..17 * 7].iter().all(|&b| b == 255));
    assert_eq!(
        &pixels[17 * 7..18 * 7],
        &[255, 255, 0xfc, 0x0f, 255, 255, 255]
    );
    for row in pixels.chunks_exact(7) {
        assert_eq!(row[6] & 15, 15);
    }
    for y in 17..37 {
        let row = |j: usize| {
            pixels[j * 7..j * 7 + 7]
                .iter()
                .fold(0u64, |acc, &b| (acc << 8) | u64::from(!b))
        };
        assert_eq!(row(y) >> 1, row(y + 26));
    }
}

#[test]
fn aligned_and_clipped_composition_agrees_with_pixel_rules() {
    let mut limits = Limits {
        output: 1024,
        pixels: 8192,
        memory: 1 << 20,
        operations: 1 << 20,
        references: 0,
        instances: 0,
    };
    let src = Bitmap {
        size: Size { w: 19, h: 2 },
        data: vec![0xb7, 0x01, 0xda, 0x68, 0x4d, 0x04],
    };
    for x in -19..=27 {
        for op in 0..=4 {
            let mut dst = Bitmap {
                size: Size { w: 27, h: 1 },
                data: vec![0x12, 0x03, 0xff, 0xaf],
            };
            let mut expected = dst.data.clone();
            for i in 0..27 {
                if (0..19).contains(&(i - x)) {
                    let a = dst.get(i, 0) != 0;
                    let b = src.get(i - x, 1) != 0;
                    let bit = match op {
                        0 => a || b,
                        1 => a && b,
                        2 => a != b,
                        3 => a == b,
                        _ => b,
                    };
                    if bit != a {
                        expected[i as usize / 8] ^= 128 >> (i % 8);
                    }
                }
            }
            dst.draw(&src, x, -1, op, &mut limits).unwrap();
            assert_eq!(dst.data, expected, "x={x}, op={op}");
        }
    }
}

#[test]
fn segment_and_export_loop_limits() {
    let mut many = page(1, 1, 0);
    for id in 2u32..=65537 {
        many.extend(segment(id, 52, 0, &[], &[]));
    }
    assert_limit(decode_jbig2(&many, None, 1));
    let mut stream = page(8, 3, 0);
    stream.extend(diagonal_dictionary());
    // Repeated zero-length export runs must not keep toggling forever.
    let mut dictionary = vec![0, 1, 0, 0, 0, 1, 0, 0, 0, 0];
    dictionary.extend([0; 32]);
    stream.extend(segment(3, 0, 1, &[2], &dictionary));
    assert_limit(decode_jbig2(&stream, Some(&table(0, 2, 3, "10 0 0")), 3));
    let mut huge = vec![0; 14];
    huge.extend(2_000_000_000u32.to_be_bytes());
    assert_limit(decode_jbig2(&segment(0, 0, 0, &[], &huge), None, 128));
}

#[test]
fn retained_dictionary_contexts_must_match() {
    let globals = dot_dictionary(true, 2);
    let mut stream = segment(17, 48, 1, &[], &info(8, 8, 0));
    // Keep the template and import the saved GB statistics, re-export
    // the only input symbol without defining any more symbols.
    let mut dict = vec![9, 0, 2, 255, 0, 0, 0, 1, 0, 0, 0, 0];
    dict.extend([0xa3, 255, 172]); // IAEX runs 0 and 1
    stream.extend(segment(18, 0, 1, &[16], &dict));
    assert_eq!(decode_jbig2(&stream, Some(&globals), 8).unwrap(), [255; 8]);
    assert!(decode_jbig2(&stream, Some(&dot_dictionary(false, 2)), 8).is_err());
    assert!(decode_jbig2(&stream, Some(&dot_dictionary(true, 3)), 8).is_err());
}

#[test]
fn fixed_stripes_can_report_exclusive_boundary_but_cannot_repaint() {
    let mut header = info(8, 3, 0);
    header[17..].copy_from_slice(&[128, 3]);
    let black = |id, y| {
        let mut data = region(8, 1, 0, y, 0);
        data.push(1);
        data.extend(mmr_black());
        segment(id, 38, 1, &[], &data)
    };
    for first in [None, Some(0), Some(1)] {
        let mut stream = segment(1, 48, 1, &[], &header);
        if let Some(y) = first {
            stream.extend(black(2, y));
        }
        stream.extend(segment(3, 50, 1, &[], &1u32.to_be_bytes()));
        stream.extend(black(4, 1));
        let result = decode_jbig2(&stream, None, 3);
        if first == Some(1) {
            assert!(result.is_err());
        } else {
            assert_eq!(
                result.unwrap(),
                [if first.is_some() { 0 } else { 255 }, 0, 255]
            );
        }
    }
    // Fixed-height striped encoders may also emit an empty initial EndOfStripe
    // at y = 0 before the first region starting at y = 0.
    let mut initial_eos = segment(1, 48, 1, &[], &header);
    initial_eos.extend(segment(2, 50, 1, &[], &0u32.to_be_bytes()));
    initial_eos.extend(black(3, 0));
    assert_eq!(decode_jbig2(&initial_eos, None, 3).unwrap(), [0, 255, 255]);
}
