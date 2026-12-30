//! Bounded PDF stream decoding (ISO 32000-1 §7.4).
#![forbid(unsafe_code)]

pub mod ascii;
pub mod ccitt;
pub mod crypt;
pub mod dct;
pub mod flate;
pub mod flate_par;
pub mod jbig2;
pub mod jpx;
pub mod lzw;
mod mq_states;
pub mod predictor;
mod prefix;
pub mod rle;
pub mod streaming_image;

pub use ascii::{Ascii85Reader, AsciiHexReader, decode_ascii_hex, decode_ascii85};
pub use ccitt::{CcittParams, decode_ccitt};
pub use crypt::{CryptMethod, EncryptParams, SecurityHandler};
pub use dct::{DctParams, DecodedJpeg, decode_dct, decode_dct_image, decode_dct_image_scaled};
pub use flate::{FlateDecoder, decode_flate};
pub use flate_par::{ParallelFlateReader, decode_flate_parallel};
pub use jbig2::{Jbig2Params, decode_jbig2};
pub use jpx::{
    DecodedJpx, JpxColorSpace, decode_jpx, decode_jpx_image, decode_jpx_image_scaled,
    decode_jpx_indexed,
};
pub use lzw::decode_lzw;
pub use nova_core::{Budget, NovaError, NovaResult};
pub use predictor::{apply_predictor, unfilter_png_row};
pub use prefix::{
    DecodedPrefix, decode_filter_chain_prefix, decode_filter_prefix, encoded_prefix_len,
};
pub use rle::{RleReader, decode_run_length};
pub use streaming_image::{StreamingImageSpec, stream_flate_downsample};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredictorParams {
    pub predictor: u32,
    pub colors: u32,
    pub bits_per_component: u32,
    pub columns: u32,
}

impl Default for PredictorParams {
    fn default() -> Self {
        Self {
            predictor: 1,
            colors: 1,
            bits_per_component: 8,
            columns: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlateParams {
    pub predictor: Option<PredictorParams>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LzwParams {
    pub early_change: bool,
    pub predictor: Option<PredictorParams>,
}

impl Default for LzwParams {
    fn default() -> Self {
        Self {
            early_change: true,
            predictor: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FilterSpec {
    Ccitt(CcittParams),
    Dct(DctParams),
    Flate(FlateParams),
    Jbig2(Jbig2Params),
    Jpx,
    Lzw(LzwParams),
    AsciiHex,
    Ascii85,
    RunLength,
    Unsupported(String),
}

fn invalid(message: &str) -> NovaError {
    NovaError::Codec(message.into())
}

fn limit() -> NovaError {
    NovaError::LimitExceeded("decoded stream size".into())
}

/// Check the cap before writing, including when geometric Vec growth would
/// otherwise request a capacity larger than the caller's budget.
fn reserve(out: &mut Vec<u8>, count: usize, max: usize) -> NovaResult<()> {
    let len = out
        .len()
        .checked_add(count)
        .filter(|&n| n <= max)
        .ok_or_else(limit)?;
    if len > out.capacity() {
        let target = out.capacity().saturating_mul(2).max(len).min(max);
        out.try_reserve_exact(target - out.len())
            .map_err(|_| limit())?;
    }
    Ok(())
}

fn append(out: &mut Vec<u8>, bytes: &[u8], max: usize) -> NovaResult<()> {
    reserve(out, bytes.len(), max)?;
    out.extend_from_slice(bytes);
    Ok(())
}

/// Decode one stage. The stream cap also applies before predictor removal.
pub fn decode_filter(input: &[u8], filter: &FilterSpec, budget: &Budget) -> NovaResult<Vec<u8>> {
    let max = budget.max_stream_output_bytes.min(budget.max_memory_bytes);
    let (mut out, params) = match filter {
        FilterSpec::Ccitt(p) => return ccitt::decode(input, p, max, budget.max_image_pixels),
        FilterSpec::Dct(p) => return Ok(dct::decode(input, p, max, budget.max_image_pixels)?.data),
        FilterSpec::Flate(p) => (decode_flate(input, max)?, p.predictor),
        FilterSpec::Jbig2(p) => {
            return jbig2::decode(
                input,
                p.globals.as_deref(),
                max,
                budget.max_image_pixels,
                budget.max_memory_bytes,
            );
        }
        FilterSpec::Jpx => {
            return Ok(
                jpx::decode(input, max, budget.max_image_pixels, budget.max_memory_bytes)?.data,
            );
        }
        FilterSpec::Lzw(p) => (decode_lzw(input, p.early_change, max)?, p.predictor),
        FilterSpec::AsciiHex => return decode_ascii_hex(input, max),
        FilterSpec::Ascii85 => return decode_ascii85(input, max),
        FilterSpec::RunLength => return decode_run_length(input, max),
        FilterSpec::Unsupported(name) => return Err(NovaError::Unsupported(name.clone())),
    };
    if let Some(params) = params {
        predictor::apply_in_place(&mut out, &params, max)?;
    }
    Ok(out)
}

/// Decode in PDF filter array order, accounting for both live stage buffers.
pub fn decode_filter_chain(
    input: &[u8],
    filters: &[FilterSpec],
    budget: &Budget,
) -> NovaResult<Vec<u8>> {
    let Some((first, rest)) = filters.split_first() else {
        let mut out = Vec::new();
        append(
            &mut out,
            input,
            budget.max_stream_output_bytes.min(budget.max_memory_bytes),
        )?;
        return Ok(out);
    };
    decode_remaining(decode_filter(input, first, budget)?, rest, budget)
}

fn decode_remaining(mut out: Vec<u8>, rest: &[FilterSpec], budget: &Budget) -> NovaResult<Vec<u8>> {
    for filter in rest {
        let mut remaining = *budget;
        remaining.max_memory_bytes = budget.max_memory_bytes.saturating_sub(out.capacity());
        out = decode_filter(&out, filter, &remaining)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
