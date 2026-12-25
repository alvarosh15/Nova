//! ASCIIHexDecode and ASCII85Decode (ISO 32000-1 §§7.4.2–3).
use crate::{NovaResult, append, invalid};

fn whitespace(byte: u8) -> bool {
    matches!(byte, 0 | 9 | 10 | 12 | 13 | 32)
}

pub fn decode_ascii_hex(input: &[u8], max_output: usize) -> NovaResult<Vec<u8>> {
    let mut out = Vec::new();
    let mut high = None;
    let mut junk = false;
    for &byte in input {
        let digit = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            b'>' => break,
            b if whitespace(b) => continue,
            // Ignore stray bytes in damaged streams without consuming
            // a nibble. A nonempty stream of pure garbage is still invalid.
            _ => {
                junk = true;
                continue;
            }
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
    if count == 1 {
        return Err(invalid("one-digit ASCII85 tail"));
    }
    if count > 1 {
        for _ in count..5 {
            value = value * 85 + 84;
        }
        append(&mut out, &tuple(value)?[..count - 1], max_output)?;
    }
    Ok(out)
}

fn tuple(value: u64) -> NovaResult<[u8; 4]> {
    u32::try_from(value)
        .map(u32::to_be_bytes)
        .map_err(|_| invalid("ASCII85 tuple overflow"))
}
