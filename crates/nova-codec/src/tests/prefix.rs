use super::*;

fn check(encoded: &[u8], filter: FilterSpec, plain: &[u8]) {
    let budget = Budget::default();
    for suffix in [b"EI".as_slice(), b"\r\nEI Q 1 0 0 rg", b" EI Q", b""] {
        let input = [encoded, suffix].concat();
        let decoded = decode_filter_prefix(&input, &filter, &budget).unwrap();
        assert_eq!(decoded.data, plain);
        assert_eq!(decoded.consumed, encoded.len());
        assert_eq!(
            encoded_prefix_len(&input, &filter, &budget).unwrap(),
            encoded.len()
        );
    }
}

#[test]
fn markers_and_bit_padding() {
    check(b"4 54 92>", FilterSpec::AsciiHex, b"EI ");
    check(b"87cURDZ~>", FilterSpec::Ascii85, b"Hello");
    check(b"\x04 EI \x80\x80", FilterSpec::RunLength, b" EI \x80");
    check(
        &short_lzw(&[256, 32, 69, 73, 32, 257]),
        FilterSpec::Lzw(Default::default()),
        b" EI ",
    );
    for (input, spec) in [
        (b"4142".as_slice(), FilterSpec::AsciiHex),
        (b"z~", FilterSpec::Ascii85),
        (b"\x00\x80", FilterSpec::RunLength),
        (b"\x80\x00", FilterSpec::Lzw(Default::default())),
    ] {
        assert!(decode_filter_prefix(input, &spec, &Budget::default()).is_err());
    }
}

#[test]
fn flate_final_bits_checksums_and_stored_block_prefetch() {
    let filter = FilterSpec::Flate(Default::default());
    let hello = b"\x78\x9c\xcbH\xcd\xc9\xc9\x07\0\x06\x2c\x02\x15";
    check(hello, filter.clone(), b"hello");
    check(&hello[..9], filter.clone(), b"hello");
    check(&hello[2..9], filter.clone(), b"hello");
    let payload = b" EI ".repeat(8192);
    check(&stored(&payload, true), filter.clone(), &payload);
    let wrapped = [b"\x78\x01".as_slice(), &stored(b"abc", true)].concat();
    check(&wrapped, filter.clone(), b"abc");
    let partial = [b"\x78\x01".as_slice(), &stored(b"abc", false)].concat();
    assert!(decode_filter_prefix(&partial, &filter, &Budget::default()).is_err());
    let budget = Budget {
        max_stream_output_bytes: 4,
        ..Default::default()
    };
    assert!(matches!(
        encoded_prefix_len(hello, &filter, &budget),
        Err(NovaError::LimitExceeded(_))
    ));
}

#[test]
fn chain_counts_only_outer_bytes_and_charges_both_buffers() {
    let ascii85 = b"GaurJc,n'4!!XtU'`~> EI Q";
    let chain = [FilterSpec::Ascii85, FilterSpec::Flate(Default::default())];
    let decoded = decode_filter_chain_prefix(ascii85, &chain, &Budget::default()).unwrap();
    assert_eq!(decoded.data, b"hello");
    assert_eq!(&ascii85[decoded.consumed..], b" EI Q");

    let encoded = b"010400fbff01010203>";
    let input = [encoded.as_slice(), b" EI Q"].concat();
    let p = params(15, 1, 8, 3);
    let filters = [
        FilterSpec::AsciiHex,
        FilterSpec::Flate(FlateParams { predictor: Some(p) }),
    ];
    let decoded = decode_filter_chain_prefix(&input, &filters, &Budget::default()).unwrap();
    assert_eq!(decoded.consumed, encoded.len());
    assert_eq!(decoded.data, [1, 3, 6]);
    let budget = Budget {
        max_memory_bytes: 12,
        ..Default::default()
    };
    assert!(matches!(
        decode_filter_chain_prefix(&input, &filters, &budget),
        Err(NovaError::LimitExceeded(_))
    ));
    check(&stored(&[1, 1, 2, 3], true), filters[1].clone(), &[1, 3, 6]);
    let fax = FilterSpec::Ccitt(CcittParams {
        columns: 8,
        rows: 1,
        end_of_block: false,
        ..Default::default()
    });
    let decoded =
        decode_filter_chain_prefix(b"98> EI", &[FilterSpec::AsciiHex, fax], &Budget::default())
            .unwrap();
    assert_eq!(decoded.consumed, 3);
    assert_eq!(decoded.data, [255]);
}

#[test]
fn stored_blocks_with_millions_of_false_end_tokens() {
    let block = b" EI".repeat(20_000);
    let mut input = Vec::new();
    for index in 0..150 {
        input.extend(stored(&block, index == 149));
    }
    let end = input.len();
    input.extend_from_slice(b" EI 1 0 0 rg");
    let filter = FilterSpec::Flate(Default::default());
    let budget = Budget::default();
    assert!(encoded_prefix_len(&input[..end - 1], &filter, &budget).is_err());
    assert_eq!(encoded_prefix_len(&input, &filter, &budget).unwrap(), end);
}

// The arena files are external. Keep the default suite independent of
// their location and run this check explicitly against the supplied PDFs.
#[test]
#[ignore = "set NOVA_PDF_FIXTURES to the arena out directory"]
fn arena_inline_images() {
    let root = std::path::PathBuf::from(std::env::var_os("NOVA_PDF_FIXTURES").unwrap());
    let budget = Budget::default();
    for (file, count, encoded, decoded) in [
        ("conforme/ei_millones", 1, 9_003_698, 9_003_000),
        ("hostil/en_linea_ei", 1, 9_000_701, 9_000_000),
        ("conforme/ei_en_flate", 1, 2210, 4096),
        ("conforme/ei_segunda_pagina", 35, 8862, 9_000_000),
        ("conforme/inline_con_nombre", 1, 40, 12288),
        ("conforme/ei_en_ccitt", 1, 658, 5000),
    ] {
        let pdf = std::fs::read(root.join(format!("{file}.pdf"))).unwrap();
        let mut seen = 0;
        for (i, _) in pdf
            .windows(8)
            .enumerate()
            .filter(|(_, s)| *s == b"\nstream\n")
        {
            let stream = &pdf[i + 8..];
            let end = stream.windows(9).position(|w| w == b"endstream").unwrap();
            let stream = &stream[..end];
            let content;
            let mut rest = if stream.starts_with(b"x") {
                content = decode_flate(stream, 10_000_000).unwrap();
                &content[..]
            } else {
                stream
            };
            while let Some(id) = rest.windows(4).position(|w| w == b" ID ") {
                let dict = &rest[..id];
                let data = &rest[id + 4..];
                let fax = dict.windows(4).any(|w| w == b"/CCF");
                let filter = if fax {
                    FilterSpec::Ccitt(CcittParams {
                        columns: 200,
                        rows: 200,
                        end_of_block: false,
                        ..Default::default()
                    })
                } else {
                    assert!(dict.windows(3).any(|w| w == b"/Fl"));
                    FilterSpec::Flate(Default::default())
                };
                let (size, samples) = if seen == 34 {
                    (2210, 4096)
                } else {
                    (encoded, decoded)
                };
                let n = encoded_prefix_len(data, &filter, &budget).unwrap();
                assert_eq!(n, size, "{file} image {seen}");
                assert!(data[n..].starts_with(if fax { b"\nEI" } else { b" EI" }));
                if seen == 0 || seen == 34 {
                    let prefix = decode_filter_prefix(data, &filter, &budget).unwrap();
                    assert_eq!((prefix.consumed, prefix.data.len()), (size, samples));
                }
                rest = &data[n + 3..];
                seen += 1;
            }
        }
        assert_eq!(seen, count, "{file}");
    }
}
