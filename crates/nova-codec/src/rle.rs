//! RunLengthDecode (ISO 32000-1 §7.4.5).
use crate::{NovaResult, append, invalid, reserve};

pub fn decode_run_length(input: &[u8], max_output: usize) -> NovaResult<Vec<u8>> {
    Ok(prefix(input, max_output)?.data)
}

pub(super) fn prefix(mut input: &[u8], max_output: usize) -> NovaResult<crate::DecodedPrefix> {
    let len = input.len();
    let mut out = Vec::new();
    while let Some((&control, rest)) = input.split_first() {
        match control {
            0..=127 => {
                let (literal, tail) = rest
                    .split_at_checked(control as usize + 1)
                    .ok_or_else(|| invalid("truncated RunLength literal"))?;
                append(&mut out, literal, max_output)?;
                input = tail;
            }
            128 => {
                return Ok(crate::DecodedPrefix {
                    data: out,
                    consumed: len - rest.len(),
                });
            }
            129..=255 => {
                let (&byte, tail) = rest
                    .split_first()
                    .ok_or_else(|| invalid("missing RunLength byte"))?;
                let count = 257 - control as usize;
                reserve(&mut out, count, max_output)?;
                out.resize(out.len() + count, byte);
                input = tail;
            }
        }
    }
    Err(invalid("missing RunLength EOD"))
}
