//! Adapter between the stream filters named in a PDF and the codecs of `nova-codec`
//! (ISO 32000-1 §7.4, Table 6).

use nova_codec::{
    CcittParams, DctParams, FilterSpec, FlateParams, Jbig2Params, LzwParams, PredictorParams,
    decode_filter_chain,
};
use nova_core::{Budget, NovaResult};
use nova_parse::{PdfDict, PdfObj, StreamDecoder};

/// [`StreamDecoder`] backed by `nova-codec`. Also accepts the abbreviated filter names that inline
/// images use (Table 94).
#[derive(Debug, Clone, Copy, Default)]
pub struct CodecStreamDecoder;

impl StreamDecoder for CodecStreamDecoder {
    fn decode_stream(
        &self,
        raw: &[u8],
        filter_names: &[&[u8]],
        decode_parms: &[Option<&PdfDict>],
        budget: &Budget,
    ) -> NovaResult<Vec<u8>> {
        let filters: Vec<FilterSpec> = filter_names
            .iter()
            .enumerate()
            .map(|(i, name)| filter_spec(name, decode_parms.get(i).copied().flatten()))
            .collect();
        decode_filter_chain(raw, &filters, budget)
    }
}

/// Filters whose output is an image instead of an arbitrary byte sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageFilter {
    Dct,
    Ccitt,
    Jbig2,
    Jpx,
}

impl ImageFilter {
    pub(crate) fn from_name(name: &[u8]) -> Option<Self> {
        match name {
            b"DCTDecode" | b"DCT" => Some(Self::Dct),
            b"CCITTFaxDecode" | b"CCF" => Some(Self::Ccitt),
            b"JBIG2Decode" => Some(Self::Jbig2),
            b"JPXDecode" => Some(Self::Jpx),
            _ => None,
        }
    }
}

/// Maps a filter and its `/DecodeParms` entry to a codec with its parameters.
///
/// Decoding with an unknown filter gives [`nova_core::NovaError::Unsupported`] with its name.
pub fn filter_spec(name: &[u8], parms: Option<&PdfDict>) -> FilterSpec {
    match name {
        b"FlateDecode" | b"Fl" => FilterSpec::Flate(FlateParams {
            predictor: predictor(parms),
        }),
        b"LZWDecode" | b"LZW" => FilterSpec::Lzw(LzwParams {
            early_change: int(parms, "EarlyChange", 1) != 0,
            predictor: predictor(parms),
        }),
        b"ASCIIHexDecode" | b"AHx" => FilterSpec::AsciiHex,
        b"ASCII85Decode" | b"A85" => FilterSpec::Ascii85,
        b"RunLengthDecode" | b"RL" => FilterSpec::RunLength,
        b"CCITTFaxDecode" | b"CCF" => {
            let defaults = CcittParams::default();
            FilterSpec::Ccitt(CcittParams {
                k: int(parms, "K", 0).signum() as i32, // only its sign is significant
                end_of_line: flag(parms, "EndOfLine", defaults.end_of_line),
                encoded_byte_align: flag(parms, "EncodedByteAlign", defaults.encoded_byte_align),
                columns: count(parms, "Columns", defaults.columns),
                rows: count(parms, "Rows", defaults.rows),
                end_of_block: flag(parms, "EndOfBlock", defaults.end_of_block),
                black_is_1: flag(parms, "BlackIs1", defaults.black_is_1),
            })
        }
        b"DCTDecode" | b"DCT" => FilterSpec::Dct(dct_params(parms)),
        b"JBIG2Decode" => FilterSpec::Jbig2(Jbig2Params {
            // `nova-parse` replaces the stream of globals by its decoded data.
            globals: parms
                .and_then(|p| p.get("JBIG2Globals"))
                .and_then(PdfObj::as_str_bytes)
                .map(<[u8]>::to_vec),
        }),
        b"JPXDecode" => FilterSpec::Jpx,
        other => FilterSpec::Unsupported(format!(
            "stream filter /{}",
            String::from_utf8_lossy(&other[..other.len().min(64)])
        )),
    }
}

pub(crate) fn dct_params(parms: Option<&PdfDict>) -> DctParams {
    DctParams {
        color_transform: parms
            .and_then(|p| p.get("ColorTransform"))
            .and_then(PdfObj::as_i64)
            .and_then(|v| i32::try_from(v).ok()),
    }
}

/// Tables 8 and 9. A predictor of 1 or none at all leaves the data as it is.
fn predictor(parms: Option<&PdfDict>) -> Option<PredictorParams> {
    let defaults = PredictorParams::default();
    let predictor = count(parms, "Predictor", defaults.predictor);
    (predictor != 1).then(|| PredictorParams {
        predictor,
        colors: count(parms, "Colors", defaults.colors),
        bits_per_component: count(parms, "BitsPerComponent", defaults.bits_per_component),
        columns: count(parms, "Columns", defaults.columns),
    })
}

fn int(parms: Option<&PdfDict>, key: &str, default: i64) -> i64 {
    parms
        .and_then(|p| p.get(key))
        .and_then(PdfObj::as_i64)
        .unwrap_or(default)
}

/// Values that do not fit become 0, which the codecs reject or treat as unknown.
fn count(parms: Option<&PdfDict>, key: &str, default: u32) -> u32 {
    u32::try_from(int(parms, key, i64::from(default))).unwrap_or(0)
}

fn flag(parms: Option<&PdfDict>, key: &str, default: bool) -> bool {
    parms
        .and_then(|p| p.get(key))
        .and_then(PdfObj::as_bool)
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::NovaError;

    fn dict(entries: &[(&str, PdfObj)]) -> PdfDict {
        PdfDict::from_pairs(
            entries
                .iter()
                .map(|(k, v)| (k.as_bytes().to_vec(), v.clone()))
                .collect(),
        )
    }

    #[test]
    fn full_and_abbreviated_names_are_equivalent() {
        for (full, short) in [
            ("FlateDecode", "Fl"),
            ("LZWDecode", "LZW"),
            ("ASCIIHexDecode", "AHx"),
            ("ASCII85Decode", "A85"),
            ("RunLengthDecode", "RL"),
            ("CCITTFaxDecode", "CCF"),
            ("DCTDecode", "DCT"),
        ] {
            let spec = filter_spec(full.as_bytes(), None);
            assert_eq!(spec, filter_spec(short.as_bytes(), None));
            assert!(!matches!(spec, FilterSpec::Unsupported(_)), "{full}");
        }
    }

    #[test]
    fn parameters_reach_the_codecs() {
        let parms = dict(&[
            ("Predictor", PdfObj::Int(15)),
            ("Colors", PdfObj::Int(3)),
            ("Columns", PdfObj::Int(7)),
            ("EarlyChange", PdfObj::Int(0)),
        ]);
        let expected = PredictorParams {
            predictor: 15,
            colors: 3,
            bits_per_component: 8,
            columns: 7,
        };
        assert_eq!(
            filter_spec(b"LZWDecode", Some(&parms)),
            FilterSpec::Lzw(LzwParams {
                early_change: false,
                predictor: Some(expected),
            })
        );
        let parms = dict(&[
            ("K", PdfObj::Int(-7)),
            ("Columns", PdfObj::Int(-5)),
            ("BlackIs1", PdfObj::Bool(true)),
            ("EndOfBlock", PdfObj::Bool(false)),
        ]);
        let FilterSpec::Ccitt(p) = filter_spec(b"CCF", Some(&parms)) else {
            panic!("not CCITT");
        };
        assert_eq!((p.k, p.columns, p.rows), (-1, 0, 0));
        assert!(p.black_is_1 && !p.end_of_block && !p.end_of_line);
    }

    #[test]
    fn chains_run_in_order_and_unknown_filters_fail_cleanly() {
        let run = |raw: &[u8], names: &[&[u8]]| {
            CodecStreamDecoder.decode_stream(
                raw,
                names,
                &vec![None; names.len()],
                &Budget::default(),
            )
        };
        // Hexadecimal text of a run-length stream: two literals, then "c" three times.
        assert_eq!(
            run(b"01 6162 FE 63 80>", &[b"AHx", b"RL"]).unwrap(),
            b"abccc"
        );
        assert!(matches!(
            run(b"x", &[b"Nope"]),
            Err(NovaError::Unsupported(_))
        ));
        for name in [&b"JBIG2Decode"[..], b"JPXDecode"] {
            assert!(matches!(run(b"x", &[name]), Err(NovaError::Codec(_))));
        }
    }
}
