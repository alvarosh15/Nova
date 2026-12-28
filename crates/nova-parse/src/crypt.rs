//! PDF Standard Security Handler wiring (ISO 32000-1 §7.6 & ISO 32000-2 §7.6.4).
//!
//! Resolves the trailer `/Encrypt` dictionary with strict node/depth caps (immune to
//! shared encryption object graphs), authenticates with the empty user password,
//! and decrypts strings and streams by their indirect object reference.

use crate::doc::PdfDoc;
use crate::object::{ObjRef, PdfDict, PdfObj, PdfStream};
use nova_codec::{CryptMethod, EncryptParams, SecurityHandler};
use nova_core::{NovaError, NovaResult};
use std::sync::Arc;

const MAX_ENCRYPT_RESOLVE_STEPS: usize = 128;
const MAX_DECRYPT_NODES: usize = 250_000;

/// Document-level encryption state resolved from the trailer `/Encrypt` entry (§7.6).
#[derive(Debug, Clone, Default)]
pub(crate) enum SecurityState {
    /// Document is not encrypted (or only embedded files are encrypted via `/EFF`).
    #[default]
    None,
    /// Authenticated security handler ready to decrypt strings and streams.
    Active(Arc<DocSecurity>),
    /// Recover from a syntactically invalid or non-dictionary `/Encrypt` object
    /// by opening without decryption. Undecodable streams can be empty in this
    /// state. Authentication failures for valid dictionaries still propagate.
    Damaged,
}

#[derive(Debug)]
pub(crate) struct DocSecurity {
    pub(crate) handler: SecurityHandler,
    pub(crate) encrypt_ref: Option<ObjRef>,
    pub(crate) encrypt_metadata: bool,
}

impl DocSecurity {
    pub(crate) fn from_doc(doc: &PdfDoc) -> NovaResult<SecurityState> {
        let Some(enc_entry) = doc.trailer().get(b"Encrypt") else {
            return Ok(SecurityState::None);
        };
        let encrypt_ref = enc_entry.as_ref();

        let mut steps = 0usize;
        let resolve_bounded = |obj: &PdfObj, steps: &mut usize| -> NovaResult<PdfObj> {
            *steps += 1;
            if *steps > MAX_ENCRYPT_RESOLVE_STEPS {
                return Err(NovaError::LimitExceeded(
                    "excessive indirect references in /Encrypt dictionary".into(),
                ));
            }
            doc.resolve(obj)
        };

        // Per ISO 32000-1 §7.3.7 & §7.3.10, a null `/Encrypt` or reference to a missing object is
        // equivalent to an absent entry. If `/Encrypt` is syntactically damaged or not a
        // dictionary, record `SecurityState::Damaged` so the document opens without decryption;
        // resource limit and I/O errors still propagate.
        let enc_obj = match resolve_bounded(enc_entry, &mut steps) {
            Ok(obj) => obj,
            Err(NovaError::Parse(_)) => return Ok(SecurityState::Damaged),
            Err(e) => return Err(e),
        };
        if enc_obj.is_null() {
            return Ok(SecurityState::None);
        }
        let Some(enc) = enc_obj.as_dict() else {
            return Ok(SecurityState::Damaged);
        };

        // Only Standard security handler is supported.
        let filter = match enc.get(b"Filter") {
            Some(v) => resolve_bounded(v, &mut steps)?,
            None => PdfObj::Name(b"Standard".to_vec()),
        };
        if filter.as_name() != Some(b"Standard") {
            return Err(NovaError::Unsupported(format!(
                "unsupported /Encrypt /Filter: {:?}",
                filter.as_name().map(String::from_utf8_lossy)
            )));
        }

        let get_i32 = |key: &[u8], default: Option<i32>, steps: &mut usize| -> NovaResult<i32> {
            match enc.get(key) {
                Some(v) => {
                    let r = resolve_bounded(v, steps)?;
                    r.as_i64()
                        .and_then(|n| i32::try_from(n).ok())
                        .ok_or_else(|| {
                            NovaError::Parse(format!(
                                "invalid /Encrypt /{}",
                                String::from_utf8_lossy(key)
                            ))
                        })
                }
                None => default.ok_or_else(|| {
                    NovaError::Parse(format!(
                        "missing /Encrypt /{}",
                        String::from_utf8_lossy(key)
                    ))
                }),
            }
        };

        let get_bytes =
            |key: &[u8], required: bool, steps: &mut usize| -> NovaResult<Option<Vec<u8>>> {
                match enc.get(key) {
                    Some(v) => {
                        let r = resolve_bounded(v, steps)?;
                        match r.as_str_bytes() {
                            Some(b) => Ok(Some(b.to_vec())),
                            None if !required => Ok(None),
                            None => Err(NovaError::Parse(format!(
                                "invalid /Encrypt /{} string",
                                String::from_utf8_lossy(key)
                            ))),
                        }
                    }
                    None if !required => Ok(None),
                    None => Err(NovaError::Parse(format!(
                        "missing /Encrypt /{}",
                        String::from_utf8_lossy(key)
                    ))),
                }
            };

        let v = get_i32(b"V", Some(0), &mut steps)?;
        let r = get_i32(b"R", None, &mut steps)?;
        // ISO 32000-1 Table 20 specifies 40 bits for V=2 without /Length.
        let default_len = match v {
            4 => 128,
            5 => 256,
            _ => 40,
        };
        let length_bits = get_i32(b"Length", Some(default_len), &mut steps)?;
        let length_bits = u32::try_from(length_bits)
            .map_err(|_| NovaError::Parse("negative /Encrypt /Length".into()))?;
        let p = match enc.get(b"P") {
            Some(v) => {
                let r_val = resolve_bounded(v, &mut steps)?;
                let n = r_val
                    .as_i64()
                    .ok_or_else(|| NovaError::Parse("invalid /Encrypt /P".into()))?;
                if n >= i64::from(i32::MIN) && n <= i64::from(u32::MAX) {
                    n as i32
                } else {
                    return Err(NovaError::Parse("invalid /Encrypt /P".into()));
                }
            }
            None => return Err(NovaError::Parse("missing /Encrypt /P".into())),
        };
        let o = get_bytes(b"O", true, &mut steps)?.unwrap_or_default();
        let u = get_bytes(b"U", true, &mut steps)?.unwrap_or_default();
        let oe = get_bytes(b"OE", false, &mut steps)?;
        let ue = get_bytes(b"UE", false, &mut steps)?;
        let perms = get_bytes(b"Perms", false, &mut steps)?;

        let encrypt_metadata = match enc.get(b"EncryptMetadata") {
            Some(val) => resolve_bounded(val, &mut steps)?.as_bool().unwrap_or(true),
            None => true,
        };

        // Extract first element of trailer /ID array (if present).
        let id0 = match doc.trailer().get(b"ID") {
            Some(id_obj) => {
                let resolved_id = resolve_bounded(id_obj, &mut steps)?;
                if let Some(arr) = resolved_id.as_array()
                    && let Some(first) = arr.first()
                {
                    resolve_bounded(first, &mut steps)?
                        .as_str_bytes()
                        .map(|b| b.to_vec())
                        .unwrap_or_default()
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        };

        let (stream_method, string_method, resolved_bits) = if v <= 2 {
            (CryptMethod::V2Rc4, CryptMethod::V2Rc4, length_bits)
        } else {
            // V == 4 or V == 5: inspect /CF, /StmF, /StrF
            let cf_dict = match enc.get(b"CF") {
                Some(cf) => resolve_bounded(cf, &mut steps)?.as_dict().cloned(),
                None => None,
            };
            let stmf_name = match enc.get(b"StmF") {
                Some(x) => resolve_bounded(x, &mut steps)?
                    .as_name()
                    .map(|n| n.to_vec())
                    .unwrap_or_else(|| b"Identity".to_vec()),
                None => b"Identity".to_vec(),
            };
            let strf_name = match enc.get(b"StrF") {
                Some(x) => resolve_bounded(x, &mut steps)?
                    .as_name()
                    .map(|n| n.to_vec())
                    .unwrap_or_else(|| b"Identity".to_vec()),
                None => b"Identity".to_vec(),
            };

            let mut lookup_cf = |name: &[u8]| -> NovaResult<(CryptMethod, Option<u32>)> {
                if name == b"Identity" {
                    return Ok((CryptMethod::None, None));
                }
                let Some(ref cf) = cf_dict else {
                    return Ok((CryptMethod::None, None));
                };
                let Some(entry_raw) = cf.get(name) else {
                    return Ok((CryptMethod::None, None));
                };
                let entry_obj = resolve_bounded(entry_raw, &mut steps)?;
                let Some(entry) = entry_obj.as_dict() else {
                    return Ok((CryptMethod::None, None));
                };
                let cfm = match entry.get(b"CFM") {
                    Some(x) => resolve_bounded(x, &mut steps)?,
                    None => PdfObj::Name(b"None".to_vec()),
                };
                let method = match cfm.as_name() {
                    Some(b"V2") => CryptMethod::V2Rc4,
                    Some(b"AESV2") => CryptMethod::AesV2,
                    Some(b"AESV3") => CryptMethod::AesV3,
                    _ => CryptMethod::None,
                };
                let cf_len = match entry.get(b"Length") {
                    Some(x) => resolve_bounded(x, &mut steps)?
                        .as_i64()
                        .and_then(|n| u32::try_from(n).ok())
                        .map(|n| if n <= 32 { n * 8 } else { n }),
                    None => None,
                };
                Ok((method, cf_len))
            };

            let (sm, sm_len) = lookup_cf(&stmf_name)?;
            let (tm, tm_len) = lookup_cf(&strf_name)?;
            let bits = sm_len.or(tm_len).unwrap_or(length_bits);
            (sm, tm, bits)
        };

        let params = EncryptParams {
            v,
            r,
            length_bits: resolved_bits,
            p,
            o,
            u,
            oe,
            ue,
            perms,
            id0,
            encrypt_metadata,
            stream_method,
            string_method,
        };

        // Per ISO 32000-1 §7.6.5, when both /StmF and /StrF are /Identity (CryptMethod::None),
        // no document strings or streams are encrypted (e.g. only embedded files via /EFF are
        // encrypted), so opening the document does not require user password authentication.
        let handler = if stream_method == CryptMethod::None && string_method == CryptMethod::None {
            match SecurityHandler::authenticate(&params, b"") {
                Ok(h) => h,
                Err(_) => return Ok(SecurityState::None),
            }
        } else {
            SecurityHandler::authenticate(&params, b"")?
        };
        Ok(SecurityState::Active(Arc::new(Self {
            handler,
            encrypt_ref,
            encrypt_metadata,
        })))
    }

    /// Recursively decrypts all `PdfObj::String` values within `obj` belonging to indirect object `r`.
    pub(crate) fn decrypt_object(
        &self,
        obj: &mut PdfObj,
        r: ObjRef,
        max_depth: usize,
    ) -> NovaResult<()> {
        if self.encrypt_ref == Some(r) {
            return Ok(());
        }
        // Cross-reference streams and their dictionaries are never encrypted (§7.6.1).
        if let Some(d) = obj.as_dict()
            && d.get(b"Type").and_then(PdfObj::as_name) == Some(b"XRef")
        {
            return Ok(());
        }
        let mut nodes = 0usize;
        self.decrypt_rec(obj, r, 0, max_depth, &mut nodes)
    }

    fn decrypt_rec(
        &self,
        obj: &mut PdfObj,
        r: ObjRef,
        depth: usize,
        max_depth: usize,
        nodes: &mut usize,
    ) -> NovaResult<()> {
        *nodes += 1;
        if depth > max_depth || *nodes > MAX_DECRYPT_NODES {
            return Err(NovaError::LimitExceeded(
                "object too large or deep for decryption".into(),
            ));
        }
        match obj {
            PdfObj::String(bytes) => {
                *bytes = self.handler.decrypt_string(r.obj_num, r.gen_num, bytes)?;
            }
            PdfObj::Array(items) => {
                for item in items.iter_mut() {
                    self.decrypt_rec(item, r, depth + 1, max_depth, nodes)?;
                }
            }
            PdfObj::Dict(dict) => {
                let mut pairs: Vec<(Vec<u8>, PdfObj)> = Vec::with_capacity(dict.len());
                for (k, v) in dict.iter() {
                    let mut val = v.clone();
                    self.decrypt_rec(&mut val, r, depth + 1, max_depth, nodes)?;
                    pairs.push((k.to_vec(), val));
                }
                *dict = PdfDict::from_pairs(pairs);
            }
            PdfObj::Stream(stm) => {
                let mut pairs: Vec<(Vec<u8>, PdfObj)> = Vec::with_capacity(stm.dict.len());
                for (k, v) in stm.dict.iter() {
                    let mut val = v.clone();
                    self.decrypt_rec(&mut val, r, depth + 1, max_depth, nodes)?;
                    pairs.push((k.to_vec(), val));
                }
                stm.dict = PdfDict::from_pairs(pairs);
            }
            _ => {}
        }
        Ok(())
    }

    /// Decrypts raw stream bytes if applicable per ISO 32000-1 §7.6.1.
    pub(crate) fn decrypt_stream_bytes(
        &self,
        stream: &PdfStream,
        raw: Vec<u8>,
        filter_names: &[&[u8]],
        decode_parms: &[Option<&PdfDict>],
    ) -> NovaResult<Vec<u8>> {
        let Some(r) = stream.obj_ref else {
            return Ok(raw);
        };
        if self.encrypt_ref == Some(r) {
            return Ok(raw);
        }
        if stream.dict.get(b"Type").and_then(PdfObj::as_name) == Some(b"XRef") {
            return Ok(raw);
        }
        if !self.encrypt_metadata
            && stream.dict.get(b"Type").and_then(PdfObj::as_name) == Some(b"Metadata")
        {
            return Ok(raw);
        }
        // If the first filter is /Crypt with /Name /Identity (or omitted), stream is unencrypted.
        if filter_names.first().copied() == Some(b"Crypt") {
            let name = decode_parms
                .first()
                .and_then(|p| *p)
                .and_then(|d| d.get(b"Name"))
                .and_then(PdfObj::as_name)
                .unwrap_or(b"Identity");
            if name == b"Identity" {
                return Ok(raw);
            }
        }
        self.handler.decrypt_stream(r.obj_num, r.gen_num, &raw)
    }
}
