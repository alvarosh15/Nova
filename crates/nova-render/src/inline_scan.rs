//! Exact inline-image framing (§8.9.7). Never try decoding a prefix for
//! each apparent EI in binary data. The interpreter grows an incomplete
//! content window geometrically, so retries cost linear time in total.
use crate::image::Filters;
use crate::interpreter::is_fatal;
use crate::resources::ResourceLoader;
use crate::work::WorkMeter;
use nova_codec::encoded_prefix_len;
use nova_core::{NovaError, NovaResult};
use nova_parse::PdfDict;
use nova_parse::lexer::{is_regular, is_whitespace};

pub(crate) enum Scan {
    Found(usize, usize),
    NeedMore,
    /// Keep the interpreter's recovery for malformed or unsupported streams.
    Fallback,
}

/// Start at the first sample or encoded byte after ID. For raw data,
/// Image::expected_bytes already resolves named colour spaces, checks
/// multiplication and rounds each row separately before multiplying by H.
/// With a filter array only the first stage frames the bytes in the PDF.
/// Image::load will apply the full chain to the resulting slice.
pub(crate) fn scan(
    loader: &ResourceLoader<'_>,
    dict: &PdfDict,
    data: &[u8],
    expected: Option<usize>,
    more: bool,
    work: &WorkMeter,
) -> NovaResult<Scan> {
    let filters = match Filters::read(loader, dict) {
        Ok(filters) => filters.specs(),
        Err(e) if is_fatal(&e) => return Err(e),
        Err(_) => return Ok(Scan::Fallback),
    };
    let Some(outer) = filters.first() else {
        return Ok(match expected {
            Some(n) => end_after(data, n, more),
            None => Scan::Fallback,
        });
    };
    let length = match encoded_prefix_len(data, outer, &loader.budget) {
        Ok(n) => n,
        Err(e) if is_fatal(&e) => return Err(e),
        Err(NovaError::Unsupported(_)) => return Ok(Scan::Fallback),
        Err(_) if more => return Ok(Scan::NeedMore),
        Err(_) => return Ok(Scan::Fallback),
    };
    work.charge((length as u64).saturating_mul(4))?;
    Ok(end_after(data, length, more))
}

fn end_after(data: &[u8], length: usize, more: bool) -> Scan {
    let incomplete = if more { Scan::NeedMore } else { Scan::Fallback };
    let Some(tail) = data.get(length..) else {
        return incomplete;
    };
    let blank = tail.iter().take_while(|&&b| is_whitespace(b)).count();
    let tail = &tail[blank..];
    if tail.len() < 2 || (more && tail.len() == 2) {
        return incomplete;
    }
    if tail.starts_with(b"EI") && !tail.get(2).is_some_and(|&b| is_regular(b)) {
        Scan::Found(length, length + blank + 2)
    } else {
        // A zlib trailer may be only partly in the current window.
        incomplete
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_samples_skip_embedded_operators_and_preserve_padding() {
        let mut data = b" EI".repeat(3_000_000);
        data.resize(9_003_000, 0);
        let len = data.len();
        assert!(matches!(end_after(&data[..400], len, true), Scan::NeedMore));
        data.extend_from_slice(b"\r\nEI Q");
        assert!(
            matches!(end_after(&data, len, false), Scan::Found(n, end) if n == len && end == len+4)
        );
    }

    #[test]
    fn glued_and_split_operators() {
        for suffix in [b"".as_slice(), b"\r", b"\r\nE", b"EI"] {
            assert!(matches!(end_after(suffix, 0, true), Scan::NeedMore));
        }
        assert!(matches!(end_after(b"xEI", 1, false), Scan::Found(1, 3)));
        assert!(matches!(end_after(b"xEI/Q", 1, true), Scan::Found(1, 3)));
        assert!(matches!(end_after(b"x EIx", 1, false), Scan::Fallback));
    }
}
