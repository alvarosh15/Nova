use super::*;

fn chunks(mut reader: impl Read, size: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut buf = vec![0; size];
    loop {
        assert_eq!(reader.read(&mut [])?, 0);
        let n = reader.read(&mut buf)?;
        if n == 0 {
            assert_eq!(reader.read(&mut buf)?, 0);
            return Ok(out);
        }
        out.extend_from_slice(&buf[..n]);
    }
}

#[test]
fn ascii85_split_tuples_and_eod() {
    for input in [
        b"".as_slice(),
        b"~>x",
        b"87c UR\nDZ~>tail",
        b"z\0z~>",
        b"s8W-!~>",
        b"!!",
        b"!!!",
        b"!!!!",
        b"!!~>",
        b"!!!~>",
        b"!!!!~>",
        b"!!!!!87cUR\t\nz\x0c! !\r!!~>\xff",
    ] {
        let expected = decode_ascii85(input, usize::MAX).unwrap();
        for size in [1, 2, 3, 4, 7, 4096] {
            let exact = expected.len();
            assert_eq!(
                chunks(Ascii85Reader::new(OneByte(input), exact), size).unwrap(),
                expected
            );
            assert_eq!(
                chunks(Ascii85Reader::new(input, exact), size).unwrap(),
                expected
            );
            if exact > 0 {
                assert!(chunks(Ascii85Reader::new(input, exact - 1), size).is_err());
            }
        }
    }
}

#[test]
fn ascii85_errors_preserve_valid_prefix() {
    for bad in [
        b"uuuuu".as_slice(),
        b"uu",
        b"s8W-\"",
        b"!",
        b"!~>",
        b"!z",
        b"\xff",
        b"v",
        b"~",
        b"~x",
        b"~ >",
        b"!!!!z",
        b"\x0b",
    ] {
        let input = [b"87cUR".as_slice(), bad].concat();
        assert!(decode_ascii85(&input, 32).is_err());
        let mut reader = Ascii85Reader::new(&input[..], 32);
        let mut buf = [0; 32];
        assert_eq!(reader.read(&mut buf).unwrap(), 4);
        assert_eq!(&buf[..4], b"Hell");
        assert_eq!(
            reader.read(&mut buf).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(reader.read(&mut buf).unwrap(), 0);
        assert!(chunks(Ascii85Reader::new(OneByte(&input), 32), 1).is_err());
    }
}

#[test]
fn ascii85_zero_runs_stop_at_budget() {
    let mut source = io::repeat(b'z').take(300_000_000);
    let mut reader = Ascii85Reader::new(&mut source, 4099);
    let mut out = vec![];
    let error = reader.read_to_end(&mut out).unwrap_err();
    assert!(matches!(
        error.get_ref().unwrap().downcast_ref::<NovaError>(),
        Some(NovaError::LimitExceeded(_))
    ));
    assert_eq!(out, vec![0; 4096]);
    assert!(300_000_000 - source.limit() <= 64 << 10);
}

#[test]
fn ascii_hex_split_junk_and_odd_nibbles() {
    for input in [
        b"".as_slice(),
        b">xx",
        b"\0 \t\x0c\n",
        b"!!>",
        b"\xff",
        b"F",
        b"01234>",
        b"\x1a4!1]4\xff2?C>",
        b"4!14*2C",
        b"4142C>FF",
        b"\0a\tB\nc\r\x0c > ignored",
    ] {
        for cap in 0..=4 {
            let expected = decode_ascii_hex(input, cap).ok();
            assert_eq!(
                chunks(AsciiHexReader::new(OneByte(input), cap), 1).ok(),
                expected
            );
            assert_eq!(chunks(AsciiHexReader::new(input, cap), 8).ok(), expected);
        }
    }
}

pub(super) fn encode85(input: &[u8]) -> Vec<u8> {
    let mut result = Vec::new();
    for chunk in input.chunks(4) {
        let mut padded = [0; 4];
        padded[..chunk.len()].copy_from_slice(chunk);
        let mut n = u32::from_be_bytes(padded);
        if n == 0 && chunk.len() == 4 {
            result.push(b'z');
        } else {
            let mut digits = [0; 5];
            for d in digits.iter_mut().rev() {
                *d = b'!' + (n % 85) as u8;
                n /= 85;
            }
            result.extend(&digits[..chunk.len() + 1]);
        }
    }
    result.extend(b"~>");
    result
}

#[test]
fn ascii85_then_flate_small_stream() {
    let compressed = stored(b"hello world", true);
    let encoded = encode85(&compressed);
    let input = Ascii85Reader::new(OneByte(&encoded), compressed.len());
    assert_eq!(
        chunks(FlateDecoder::new(input, 11), 3).unwrap(),
        b"hello world"
    );
    let input = Ascii85Reader::new(&encoded[..], compressed.len());
    assert_eq!(
        chunks(ParallelFlateReader::with_length_hint(input, 1, 11), 5).unwrap(),
        b"hello world"
    );
}

#[test]
fn ascii85_refill_at_tilde_and_interrupted_source() {
    struct Interrupted<'a>(&'a [u8], bool);
    impl Read for Interrupted<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.1 = !self.1;
            if self.1 {
                Err(io::ErrorKind::Interrupted.into())
            } else {
                self.0.read(buf)
            }
        }
    }
    let mut raw = vec![b'!'; (64 << 10) - 1];
    raw.extend_from_slice(b"~>not part of the stream");
    let expected = decode_ascii85(&raw, usize::MAX).unwrap();
    let reader = Ascii85Reader::new(Interrupted(&raw, false), expected.len());
    assert_eq!(chunks(reader, 3019).unwrap(), expected);
}

#[test]
fn ascii85_packed_digit_validation_matches_scalar() {
    // All byte values in each lane, including carries, borrows, whitespace,
    // non-ASCII and overflow. Surround with valid groups to check alignment.
    for lane in 0..5 {
        for byte in 0..=255 {
            let mut input = *b"87cUR!u!u!87cUR~>";
            input[5 + lane] = byte;
            let expected = decode_ascii85(&input, 32);
            let actual = chunks(Ascii85Reader::new(&input[..], 32), 32);
            assert_eq!(actual.ok(), expected.ok(), "lane {lane}, byte {byte}");
        }
    }
}
