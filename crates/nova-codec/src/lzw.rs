//! PDF LZWDecode (ISO 32000-1 §7.4.4). Codes are packed most significant bit first.
use crate::{NovaResult, append, invalid, reserve};

const CLEAR: usize = 256;
const EOD: usize = 257;
const FIRST: usize = 258;

#[derive(Clone, Copy, Default)]
struct Phrase {
    start: usize,
    len: usize,
}

pub fn decode_lzw(input: &[u8], early_change: bool, max_output: usize) -> NovaResult<Vec<u8>> {
    Ok(prefix(input, early_change, max_output)?.data)
}

pub(super) fn prefix(
    input: &[u8],
    early_change: bool,
    max_output: usize,
) -> NovaResult<crate::DecodedPrefix> {
    // Every new phrase is the preceding output phrase plus the first byte
    // of the current one. They are contiguous, so no prefix walk is needed.
    let mut table = vec![Phrase::default(); 4096];
    let mut next = FIRST;
    let mut previous: Option<Phrase> = None;
    let mut width = 9;
    let mut out = Vec::new();
    let mut bytes = input.iter();
    let mut bits = 0u32;
    let mut available = 0;
    loop {
        while available < width {
            let &byte = bytes
                .next()
                .ok_or_else(|| invalid("truncated LZW code or missing EOD"))?;
            bits = bits << 8 | u32::from(byte);
            available += 8;
        }
        available -= width;
        let code = (bits >> available) as usize & ((1 << width) - 1);
        let start = out.len();
        match code {
            CLEAR => {
                next = FIRST;
                previous = None;
                width = 9;
                continue;
            }
            EOD => {
                return Ok(crate::DecodedPrefix {
                    data: out,
                    consumed: input.len() - bytes.len(),
                });
            }
            0..=255 => append(&mut out, &[code as u8], max_output)?,
            _ if code < next => {
                let phrase = table[code];
                reserve(&mut out, phrase.len, max_output)?;
                out.extend_from_within(phrase.start..phrase.start + phrase.len);
            }
            _ if code == next => {
                // KwKwK: the encoder has just created the phrase we need.
                let prev = previous.ok_or_else(|| invalid("missing LZW prefix"))?;
                reserve(&mut out, prev.len + 1, max_output)?;
                out.extend_from_within(prev.start..start);
                out.push(out[prev.start]);
            }
            _ => return Err(invalid("undefined LZW code")),
        }
        if let Some(prev) = previous
            && next < table.len()
        {
            table[next] = Phrase {
                start: prev.start,
                len: prev.len + 1,
            };
            next += 1;
            if width < 12 && next + usize::from(early_change) == 1 << width {
                // A final phrase creates no new entry at the encoder.
                // Some EarlyChange encoders therefore write EOD at the
                // previous width. Accept only an exact terminal code and
                // zero fill to the byte boundary, never a prefix in data.
                if early_change && bytes.len() <= 2 {
                    let remaining = available + 8 * bytes.len();
                    if (width..width + 8).contains(&remaining) {
                        let tail = bytes.clone().fold(bits, |v, &b| (v << 8) | u32::from(b));
                        if tail & ((1 << remaining) - 1) == (EOD as u32) << (remaining - width) {
                            return Ok(crate::DecodedPrefix {
                                data: out,
                                consumed: input.len(),
                            });
                        }
                    }
                }
                width += 1;
            }
        }
        previous = Some(Phrase {
            start,
            len: out.len() - start,
        });
    }
}
