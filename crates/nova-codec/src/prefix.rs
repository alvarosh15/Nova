//! Self-delimiting filters embedded in a longer byte stream.
use crate::{
    Budget, FilterSpec, NovaError, NovaResult, ccitt, dct, decode_filter, decode_remaining, flate,
    invalid, lzw, predictor, rle,
};

#[derive(Debug, PartialEq, Eq)]
pub struct DecodedPrefix {
    pub data: Vec<u8>,
    /// Bytes of the original input, including EOD and final byte padding.
    pub consumed: usize,
}

/// Locate the end of one encoded stream. Only the outermost filter
/// determines its length. This skips JPEG rasterization and discards
/// Flate output as it is produced. It does not validate the image.
pub fn encoded_prefix_len(input: &[u8], filter: &FilterSpec, budget: &Budget) -> NovaResult<usize> {
    let max = budget.max_stream_output_bytes.min(budget.max_memory_bytes);
    match filter {
        FilterSpec::Flate(_) => Ok(flate::decode_bytes::<false>(input, max, true)?.consumed),
        FilterSpec::Ccitt(_) | FilterSpec::Lzw(_) | FilterSpec::RunLength => {
            Ok(decode_filter_prefix(input, filter, budget)?.consumed)
        }
        _ => marker_length(input, filter),
    }
}

fn marker_length(input: &[u8], filter: &FilterSpec) -> NovaResult<usize> {
    match filter {
        FilterSpec::Dct(_) => dct::prefix_len(input),
        FilterSpec::AsciiHex => input
            .iter()
            .position(|&b| b == b'>')
            .map(|n| n + 1)
            .ok_or_else(|| invalid("missing ASCIIHex EOD")),
        FilterSpec::Ascii85 => input
            .iter()
            .position(|&b| b == b'~')
            .filter(|&n| input.get(n + 1) == Some(&b'>'))
            .map(|n| n + 2)
            .ok_or_else(|| invalid("missing ASCII85 EOD")),
        _ => Err(NovaError::Unsupported(
            "filter has no known prefix length".into(),
        )),
    }
}

/// Decode the first complete stream, leaving any following bytes untouched.
/// For a zlib wrapper an optional Adler-32 is counted only if it matches.
pub fn decode_filter_prefix(
    input: &[u8],
    filter: &FilterSpec,
    budget: &Budget,
) -> NovaResult<DecodedPrefix> {
    let max = budget.max_stream_output_bytes.min(budget.max_memory_bytes);
    let (mut prefix, params) = match filter {
        FilterSpec::Flate(p) => (flate::decode_bytes::<true>(input, max, true)?, p.predictor),
        FilterSpec::Lzw(p) => (lzw::prefix(input, p.early_change, max)?, p.predictor),
        FilterSpec::Ccitt(p) => {
            return ccitt::decode_rows(input, p, max, budget.max_image_pixels, true);
        }
        FilterSpec::RunLength => return rle::prefix(input, max),
        _ => {
            let consumed = marker_length(input, filter)?;
            let data = decode_filter(&input[..consumed], filter, budget)?;
            return Ok(DecodedPrefix { data, consumed });
        }
    };
    if let Some(params) = params {
        predictor::apply_in_place(&mut prefix.data, &params, max)?;
    }
    Ok(prefix)
}

/// Decode a nonempty filter array in PDF order. Only the first filter
/// needs to be self-delimiting. Raw samples require an external length.
pub fn decode_filter_chain_prefix(
    input: &[u8],
    filters: &[FilterSpec],
    budget: &Budget,
) -> NovaResult<DecodedPrefix> {
    let (first, rest) = filters
        .split_first()
        .ok_or_else(|| invalid("raw prefix requires an image layout"))?;
    let DecodedPrefix { data, consumed } = decode_filter_prefix(input, first, budget)?;
    Ok(DecodedPrefix {
        data: decode_remaining(data, rest, budget)?,
        consumed,
    })
}
