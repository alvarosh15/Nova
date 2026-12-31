use super::*;
use crate::{Budget, FilterSpec, NovaError, decode_filter};

fn pack(data: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, c) in data
        .bytes()
        .filter(|c| !c.is_ascii_whitespace())
        .enumerate()
    {
        if i % 8 == 0 {
            out.push(0);
        }
        out[i / 8] |= (c - b'0') << (7 - i % 8);
    }
    out
}

fn params(k: i32, rows: u32) -> CcittParams {
    CcittParams {
        columns: 8,
        k,
        rows,
        end_of_block: false,
        black_is_1: true,
        ..Default::default()
    }
}

#[test]
fn t4_polarity_makeup_and_padding() {
    // W2 B3 W3, then W0 B8.
    let bytes = pack("0111 10 1000 00110101 000101");
    let mut p = params(0, 2);
    assert_eq!(decode_ccitt(&bytes, &p, 2).unwrap(), [0x38, 0xff]);
    p.black_is_1 = false;
    assert_eq!(
        decode_filter(&bytes, &FilterSpec::Ccitt(p), &Budget::default()).unwrap(),
        [0xc7, 0]
    );
    p.columns = 65;
    p.rows = 1;
    assert_eq!(
        decode_ccitt(&pack("11011 000111"), &p, 9).unwrap(),
        [255, 255, 255, 255, 255, 255, 255, 255, 128]
    );
    p.columns = 2624;
    assert_eq!(
        decode_ccitt(&pack("000000011111 11011 00110101"), &p, 328).unwrap(),
        [255; 328]
    );
}

#[test]
fn t6_horizontal_vertical_pass_and_eofb() {
    // H(W2 B3) V0, copy, shift right one, pass the black run, EOFB.
    let bytes = pack("001 0111 10 1   111   011 011 1   0001 1   000000000001 000000000001");
    let mut p = params(-1, 0);
    p.end_of_block = true;
    assert_eq!(decode_ccitt(&bytes, &p, 4).unwrap(), [0x38, 0x38, 0x1c, 0]);
    p.black_is_1 = false;
    assert_eq!(
        decode_ccitt(&bytes, &p, 4).unwrap(),
        [0xc7, 0xc7, 0xe3, 0xff]
    );
    assert!(matches!(
        decode_ccitt(&bytes, &p, 3),
        Err(NovaError::LimitExceeded(_))
    ));
}

#[test]
fn t4_mixed_and_byte_alignment() {
    let mut p = params(2, 2);
    p.end_of_line = true;
    p.encoded_byte_align = true;
    let bytes = pack("000000000001 1 00110101 000101 00000   000000000001 0 11");
    assert_eq!(decode_ccitt(&bytes, &p, 2).unwrap(), [255, 255]);
    assert!(decode_ccitt(&[255], &p, 2).is_err());
    let mut p = params(0, 0);
    p.end_of_block = true;
    let bytes = pack(&format!("10011 {}", "000000000001".repeat(6)));
    assert_eq!(decode_ccitt(&bytes, &p, 1).unwrap(), [0]);
}

#[test]
fn rejects_stalled_truncated_and_huge_fax() {
    for (k, bits) in [
        (0, "00110101 0000110111"),
        (-1, "001 00110101 0000110111"),
        (-1, "0000000"),
        (0, "10100"),
        (0, "00000000"),
    ] {
        assert!(matches!(
            decode_ccitt(&pack(bits), &params(k, 1), 1),
            Err(NovaError::Codec(_))
        ));
    }
    let p = CcittParams {
        columns: u32::MAX,
        rows: u32::MAX,
        ..Default::default()
    };
    assert!(matches!(
        decode_ccitt(&[128], &p, 1 << 20),
        Err(NovaError::LimitExceeded(_))
    ));
}

#[test]
fn literal_extensions_and_image_budget() {
    let bytes = pack("000000001111 1 01 00000011 011 000111");
    // Literal black, white, black. Exit into B4 W1.
    assert_eq!(decode_ccitt(&bytes, &params(0, 1), 1).unwrap(), [0xbe]);
    let bytes = pack("0000001111 000001 01 001 00000010 1");
    // Five white, then WB and WWB on the second line.
    let mut p = params(-1, 2);
    p.columns = 5;
    assert_eq!(decode_ccitt(&bytes, &p, 2).unwrap(), [0, 0x48]);
    p.rows = 0;
    let budget = Budget {
        max_image_pixels: 9,
        ..Default::default()
    };
    assert!(matches!(
        decode_filter(&bytes, &FilterSpec::Ccitt(p), &budget),
        Err(NovaError::LimitExceeded(_))
    ));
}

#[test]
fn truncated_wide_row_fails_without_allocating_the_declared_width() {
    let p = CcittParams {
        columns: u32::MAX,
        ..params(0, 1)
    };
    assert!(matches!(
        decode_ccitt(&[0], &p, usize::MAX),
        Err(NovaError::Codec(_))
    ));
}

#[test]
fn shortened_t4_rtc_only_at_eof() {
    let mut p = params(0, 1);
    p.end_of_block = true;
    let rtc = "000000000001".repeat(3);
    let stream = format!("000000000001 10011 {rtc}");
    assert_eq!(decode_ccitt(&pack(&stream), &p, 2).unwrap(), [0]);
    assert!(decode_ccitt(&pack(&format!("{stream}10011")), &p, 2).is_err());
    p.rows = 2;
    assert!(decode_ccitt(&pack(&stream), &p, 2).is_err());
}

#[test]
fn prefix_counts_complete_rtc_eofb_and_aligned_rows() {
    let eol = "000000000001";
    for (k, rows, align, stream) in [
        (0, 0, false, format!("10011{}", eol.repeat(6))),
        (
            1,
            0,
            false,
            format!("{eol}110011{}", format!("{eol}1").repeat(6)),
        ),
        (-1, 1, false, format!("1{}", eol.repeat(2))),
        (-1, 0, true, format!("10000000{}", eol.repeat(2))),
        (0, 2, true, "10011000 10011".into()),
        (0, 1, false, "10011".into()),
    ] {
        let p = CcittParams {
            end_of_block: true,
            encoded_byte_align: align,
            ..params(k, rows)
        };
        let mut data = pack(&stream);
        let len = data.len();
        data.extend_from_slice(b"\r\nEI Q");
        let prefix =
            crate::decode_filter_prefix(&data, &FilterSpec::Ccitt(p), &Budget::default()).unwrap();
        assert_eq!(prefix.consumed, len);
        assert_eq!(prefix.data, vec![0; rows.max(1) as usize]);
    }
}

#[test]
fn t4_zero_white_run_splits_black_without_stalling() {
    // W0 B3 W0 B5. An isolated empty run is bounded by two real runs.
    let bytes = pack("00110101 10 00110101 0011");
    assert_eq!(decode_ccitt(&bytes, &params(0, 1), 1).unwrap(), [255]);
}

#[test]
fn t6_short_eofb_requires_complete_rows_and_zero_tail() {
    let mut p = params(-1, 1);
    p.end_of_block = true;
    let bytes = pack("1 000000000001 00000000");
    assert_eq!(decode_ccitt(&bytes, &p, 2).unwrap(), [0]);
    assert!(decode_ccitt(&pack("1 000000000001 00000001"), &p, 2).is_err());
    p.rows = 2;
    assert!(decode_ccitt(&bytes, &p, 2).is_err());
}
