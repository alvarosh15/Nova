//! RunLengthDecode (ISO 32000-1 §7.4.5).
use crate::{NovaResult, append, invalid, reserve};
use std::io::{self, BufReader, Read};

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

/// Streaming RunLengthDecode. The source must be bounded to the PDF stream:
/// input may be buffered past EOD. Read to EOF to validate the terminator.
pub struct RleReader<R> {
    input: BufReader<R>,
    remaining: usize,
    run: [u8; 128],
    ready: std::ops::Range<usize>,
    done: bool,
}

impl<R: Read> RleReader<R> {
    pub fn new(inner: R, max_output: usize) -> Self {
        Self {
            input: BufReader::new(inner),
            remaining: max_output,
            run: [0; 128],
            ready: 0..0,
            done: false,
        }
    }

    // Validate an entire run before exposing any of it. A short packet
    // must not turn into a different control byte on a subsequent read.
    fn next_run(&mut self) -> io::Result<()> {
        self.done = true;
        let mut byte = [0];
        self.input.read_exact(&mut byte)?;
        let control = byte[0];
        let count = match control {
            0..=127 => control as usize + 1,
            128 => return Ok(()),
            _ => 257 - control as usize,
        };
        self.remaining = self
            .remaining
            .checked_sub(count)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, crate::limit()))?;
        if control < 128 {
            self.input.read_exact(&mut self.run[..count])?;
        } else {
            self.input.read_exact(&mut byte)?;
            self.run[..count].fill(byte[0]);
        }
        self.ready = 0..count;
        self.done = false;
        Ok(())
    }
}

impl<R: Read> Read for RleReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() || self.done {
            return Ok(0);
        }
        if self.ready.is_empty() {
            self.next_run()?;
        }
        let n = self.ready.len().min(out.len());
        out[..n].copy_from_slice(&self.run[self.ready.clone()][..n]);
        self.ready.start += n;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_span_short_reads_and_stop_at_eod() {
        struct Bytes<'a>(&'a [u8]);
        impl Read for Bytes<'_> {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                self.0.read(&mut out[..1])
            }
        }
        let mut data = vec![0, 128, 255, 17, 127];
        data.extend(0..128);
        data.extend([129, 42, 128, 127]); // trailing data after EOD
        let expected = decode_run_length(&data, 259).unwrap();
        for size in [1, 7, 127, 128, 4096] {
            let mut reader = RleReader::new(Bytes(&data), expected.len());
            let mut out = vec![0; expected.len()];
            for chunk in out.chunks_mut(size) {
                assert_eq!(reader.read(&mut []).unwrap(), 0);
                reader.read_exact(chunk).unwrap();
            }
            assert_eq!(out, expected);
            for _ in 0..2 {
                assert_eq!(reader.read(&mut [0]).unwrap(), 0);
            }
        }
    }

    #[test]
    fn rejects_incomplete_and_oversize_runs() {
        for (tail, limit) in [
            (&[][..], 2),  // no EOD
            (&[1, 42], 4), // truncated literal
            (&[129], 130), // missing repeated byte
            (&[129, 3, 128], 129),
            (&[0, 4, 128], 2),
        ] {
            let encoded = [&[255, 42][..], tail].concat();
            let mut reader = RleReader::new(&encoded[..], limit);
            let mut out = Vec::new();
            assert!(reader.read_to_end(&mut out).is_err());
            assert_eq!(out, [42, 42]);
        }
        assert_eq!(RleReader::new(&[128][..], 0).read(&mut [0]).unwrap(), 0);
    }
}
