//! ASCIIHexDecode and ASCII85Decode (ISO 32000-1 §§7.4.2–3).
use std::io::{self, Read};

use crate::{NovaError, NovaResult, append, invalid, limit};

fn whitespace(byte: u8) -> bool {
    matches!(byte, 0 | 9 | 10 | 12 | 13 | 32)
}

fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

pub fn decode_ascii_hex(input: &[u8], max_output: usize) -> NovaResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut high = None;
    let mut junk = false;
    for &byte in input {
        if byte == b'>' {
            break;
        }
        let Some(digit) = hex_digit(byte) else {
            // Stray bytes do not consume a nibble.
            junk |= !whitespace(byte);
            continue;
        };
        if let Some(first) = high.take() {
            append(&mut out, &[first | digit], max_output)?;
        } else {
            high = Some(digit << 4);
        }
    }
    if let Some(first) = high {
        append(&mut out, &[first], max_output)?;
    }
    if junk && out.is_empty() {
        return Err(invalid("invalid ASCIIHex digit"));
    }
    Ok(out)
}

pub fn decode_ascii85(input: &[u8], max_output: usize) -> NovaResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut value = 0u64;
    let mut count = 0;
    let mut bytes = input.iter().copied();
    while let Some(byte) = bytes.next() {
        match byte {
            b'~' => {
                if bytes.next() != Some(b'>') {
                    return Err(invalid("invalid ASCII85 terminator"));
                }
                break;
            }
            b'z' if count == 0 => append(&mut out, &[0; 4], max_output)?,
            b'!'..=b'u' => {
                value = value * 85 + u64::from(byte - b'!');
                count += 1;
                if count == 5 {
                    append(&mut out, &tuple(value)?, max_output)?;
                    value = 0;
                    count = 0;
                }
            }
            b if whitespace(b) => continue,
            _ => return Err(invalid("invalid ASCII85 digit or misplaced z")),
        }
    }
    if count != 0 {
        append(&mut out, &tail(value, count)?[..count - 1], max_output)?;
    }
    Ok(out)
}

fn tail(mut value: u64, count: usize) -> NovaResult<[u8; 4]> {
    if count == 1 {
        return Err(invalid("one-digit ASCII85 tail"));
    }
    for _ in count..5 {
        value = value * 85 + 84;
    }
    tuple(value)
}

fn tuple(value: u64) -> NovaResult<[u8; 4]> {
    u32::try_from(value)
        .map(u32::to_be_bytes)
        .map_err(|_| invalid("ASCII85 tuple overflow"))
}

// Keep the input inline so neither reader needs a heap allocation. Once
// output is available, return it before doing another potentially blocking read.
struct Input<R> {
    inner: R,
    bytes: [u8; 64 << 10],
    pos: usize,
    end: usize,
    remaining: usize,
    done: bool,
    error: Option<NovaError>,
}

impl<R: Read> Input<R> {
    fn new(inner: R, max_output: usize) -> Self {
        Self {
            inner,
            bytes: [0; 64 << 10],
            pos: 0,
            end: 0,
            remaining: max_output,
            done: false,
            error: None,
        }
    }

    fn charge(&mut self, n: usize) -> NovaResult<()> {
        self.remaining = self.remaining.checked_sub(n).ok_or_else(limit)?;
        Ok(())
    }

    fn read_with(
        &mut self,
        dst: &mut [u8],
        mut decode: impl FnMut(&mut Self, &mut [u8]) -> NovaResult<usize>,
    ) -> io::Result<usize> {
        let mut written = 0;
        while written < dst.len() {
            if let Some(error) = self.error.take() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, error));
            }
            if self.done {
                break;
            }
            if self.pos == self.end {
                if written != 0 {
                    break;
                }
                self.end = match self.inner.read(&mut self.bytes) {
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    result => result?,
                };
                self.pos = 0;
                self.done = self.end == 0;
            }
            match decode(self, &mut dst[written..]) {
                Ok(n) => written += n,
                Err(error) => {
                    self.done = true;
                    if written == 0 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, error));
                    }
                    self.error = Some(error);
                    break;
                }
            }
        }
        Ok(written)
    }
}

/// Streaming PDF ASCIIHexDecode. Bound the source to the PDF stream since
/// reads may prefetch beyond `>`. Read through EOF to check the output cap.
pub struct AsciiHexReader<R: Read> {
    input: Input<R>,
    high: Option<u8>,
    junk: bool,
    any_digit: bool,
}

impl<R: Read> AsciiHexReader<R> {
    pub fn new(inner: R, max_output: usize) -> Self {
        Self {
            input: Input::new(inner, max_output),
            high: None,
            junk: false,
            any_digit: false,
        }
    }
}

impl<R: Read> Read for AsciiHexReader<R> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        self.input.read_with(dst, |input, out| {
            while input.pos < input.end {
                let b = input.bytes[input.pos];
                input.pos += 1;
                if b == b'>' {
                    input.done = true;
                    break;
                }
                let Some(digit) = hex_digit(b) else {
                    self.junk |= !whitespace(b);
                    continue;
                };
                self.any_digit = true;
                if let Some(high) = self.high.take() {
                    input.charge(1)?;
                    out[0] = high | digit;
                    return Ok(1);
                }
                self.high = Some(digit << 4);
            }
            if input.done {
                if let Some(high) = self.high.take() {
                    input.charge(1)?;
                    out[0] = high;
                    return Ok(1);
                }
                if self.junk && !self.any_digit {
                    return Err(invalid("invalid ASCIIHex digit"));
                }
            }
            Ok(0)
        })
    }
}

/// Streaming PDF ASCII85Decode. Bound the source to the PDF stream since
/// reads may prefetch beyond `~>`. Read through EOF to check the output cap.
pub struct Ascii85Reader<R: Read> {
    input: Input<R>,
    value: u64,
    count: usize,
    tilde: bool,
    pending: [u8; 4],
    left: usize,
}

impl<R: Read> Ascii85Reader<R> {
    pub fn new(inner: R, max_output: usize) -> Self {
        Self {
            input: Input::new(inner, max_output),
            value: 0,
            count: 0,
            tilde: false,
            pending: [0; 4],
            left: 0,
        }
    }
}

// Decode uninterrupted groups directly into the caller's buffer. Stop
// before any exceptional group so the scalar path handles it in order.
fn groups(src: &[u8], dst: &mut [u8]) -> usize {
    let mut n = 0;
    for (group, out) in src
        .as_chunks::<5>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        // Validate four ASCII lanes together. Non-ASCII sets the high
        // bit directly. Otherwise adding 10 flags bytes above 'u', and
        // the first byte below '!' sets its high bit on subtraction.
        let [a, b, c, d, e] = *group;
        let word = u32::from_le_bytes([a, b, c, d]);
        let digits = word.wrapping_sub(0x21212121);
        if (word | digits | word.wrapping_add(0x0a0a0a0a)) & 0x80808080 != 0
            || !(b'!'..=b'u').contains(&e)
        {
            break;
        }
        let [a, b, c, d] = digits.to_le_bytes().map(u64::from);
        let e = u64::from(e - b'!');
        let value = (a * 85 + b) * (85 * 85 * 85) + (c * 85 + d) * 85 + e;
        let Ok(value) = u32::try_from(value) else {
            break;
        };
        *out = value.to_be_bytes();
        n += 1;
    }
    n
}

impl<R: Read> Read for Ascii85Reader<R> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.left != 0 {
            let n = self.left.min(dst.len());
            dst[..n].copy_from_slice(&self.pending[..n]);
            self.pending.copy_within(n..self.left, 0);
            self.left -= n;
            return Ok(n);
        }
        self.input.read_with(dst, |input, out| {
            if self.count == 0 && !self.tilde {
                let cap = input.remaining.min(out.len());
                let n = groups(&input.bytes[input.pos..input.end], &mut out[..cap]);
                if n != 0 {
                    input.pos += 5 * n;
                    input.remaining -= 4 * n;
                    return Ok(4 * n);
                }
            }

            let (bytes, len) = loop {
                if input.pos == input.end {
                    if !input.done {
                        return Ok(0);
                    }
                    if self.tilde {
                        return Err(invalid("invalid ASCII85 terminator"));
                    }
                    if self.count == 0 {
                        return Ok(0);
                    }
                    break (tail(self.value, self.count)?, self.count - 1);
                }
                let b = input.bytes[input.pos];
                input.pos += 1;
                if self.tilde {
                    if b != b'>' {
                        return Err(invalid("invalid ASCII85 terminator"));
                    }
                    self.tilde = false;
                    input.done = true;
                    input.pos = input.end;
                    continue;
                }
                match b {
                    b'~' => self.tilde = true,
                    b'z' if self.count == 0 => break ([0; 4], 4),
                    b'!'..=b'u' => {
                        self.value = self.value * 85 + u64::from(b - b'!');
                        self.count += 1;
                        if self.count == 5 {
                            let bytes = tuple(self.value)?;
                            self.value = 0;
                            self.count = 0;
                            break (bytes, 4);
                        }
                    }
                    b if whitespace(b) => continue,
                    _ => return Err(invalid("invalid ASCII85 digit or misplaced z")),
                }
            };
            input.charge(len)?;
            let n = len.min(out.len());
            out[..n].copy_from_slice(&bytes[..n]);
            self.left = len - n;
            self.pending[..self.left].copy_from_slice(&bytes[n..len]);
            Ok(n)
        })
    }
}
