//! Seam between the parser and the stream filters (ISO 32000-1 §7.4).

use crate::object::PdfDict;
use nova_core::{Budget, NovaError, NovaResult};

/// Applies a chain of stream filters to raw stream bytes.
///
/// * `filter_names` holds the `/Filter` names in application order, without the slash.
/// * `decode_parms` always has the same length as `filter_names`; `None` means "no parameters".
///   Indirect values inside each dictionary have already been resolved, and a stream value (the
///   only standard case is `/JBIG2Globals`) is replaced by a [`crate::PdfObj::String`] holding
///   that stream's decoded bytes.
///
/// Implementations must bound their output by `budget.max_stream_output_bytes`.
pub trait StreamDecoder: Send + Sync {
    fn decode_stream(
        &self,
        raw: &[u8],
        filter_names: &[&[u8]],
        decode_parms: &[Option<&PdfDict>],
        budget: &Budget,
    ) -> NovaResult<Vec<u8>>;
}

/// Decoder that only understands unfiltered streams.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopDecoder;

impl StreamDecoder for NoopDecoder {
    fn decode_stream(
        &self,
        raw: &[u8],
        filter_names: &[&[u8]],
        _decode_parms: &[Option<&PdfDict>],
        budget: &Budget,
    ) -> NovaResult<Vec<u8>> {
        if let Some(name) = filter_names.first() {
            return Err(NovaError::Unsupported(format!(
                "stream filter /{} (no codec configured)",
                String::from_utf8_lossy(name)
            )));
        }
        if raw.len() > budget.max_stream_output_bytes {
            return Err(NovaError::LimitExceeded(format!(
                "stream of {} bytes exceeds output budget",
                raw.len()
            )));
        }
        Ok(raw.to_vec())
    }
}
