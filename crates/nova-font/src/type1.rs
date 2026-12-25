//! Adobe Type 1 (PFB / PFA / PDF FontFile) parser and Type 1 Charstring interpreter
//! per the Adobe Type 1 Font Format specification.
//!
//! Hostile safety guarantees:
//! - Strict bounds checks on PFB segments, eexec sections, `/Subrs`, and `/CharStrings`
//!   so truncated Type 1 streams never read past buffer bounds or panic.
//! - Cycle detection and depth cap on `seac` composite characters (`NovaError::Font`).
//! - Subroutine recursion depth cap (16) and total op execution budget (`max_ops`, default 100_000).

use crate::GlyphOutline;
use crate::encoding::{Encoding, StandardEncodingKind};
use nova_core::path::Path;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point};
use std::collections::HashMap;

const MAX_T1_SUBRS: usize = 65_536;
const MAX_T1_CHARSTRINGS: usize = 65_536;
const MAX_T1_SUBR_DEPTH: usize = 16;
const MAX_T1_SEAC_DEPTH: usize = 8;
const MAX_T1_STACK: usize = 64;
const MAX_T1_DEFAULT_OPS: usize = 100_000;
const MAX_T1_VERBS: usize = 100_000;

const EEXEC_KEY: u16 = 55665;
const CHARSTRING_KEY: u16 = 4330;
const C1: u16 = 52845;
const C2: u16 = 22719;

/// Parsed Adobe Type 1 font (PFB, PFA, or raw PDF `FontFile` stream).
#[derive(Debug, Clone)]
pub struct Type1Font {
    pub font_name: Option<String>,
    pub font_matrix: Matrix,
    pub font_bbox: [f64; 4],
    pub encoding: Encoding,
    pub len_iv: usize,
    subrs: Vec<Option<Vec<u8>>>,
    charstrings: HashMap<String, Vec<u8>>,
    /// Deterministic glyph list for GID-style indexing (0 = `.notdef` if present).
    glyph_order: Vec<String>,
    name_to_gid: HashMap<String, u16>,
}

impl Type1Font {
    /// Parses a Type 1 font from PFB, PFA, or raw PDF FontFile bytes.
    pub fn parse(data: &[u8]) -> NovaResult<Self> {
        if data.is_empty() {
            return Err(NovaError::Font("empty Type 1 font stream".into()));
        }

        if data[0] == 0x80 {
            if let Ok((ascii_header, eexec_bytes, is_raw_binary_eexec)) = unpack_pfb(data)
                && let Ok(font) =
                    Self::parse_parts(&ascii_header, &eexec_bytes, is_raw_binary_eexec)
            {
                return Ok(font);
            }
            // Fallback for real-world PDFs with corrupt/missing PFB segment markers:
            // if the stream still contains `%!PS`, `%!FontType`, `/CharStrings`, or `eexec`,
            // attempt PFA / raw Type 1 parsing.
            if let Some(font) = Self::parse_pfa_or_raw_fallback(data) {
                return Ok(font);
            }
            return Err(NovaError::Font(
                "invalid or truncated PFB Type 1 font".into(),
            ));
        }

        match split_pfa_or_pdf(data) {
            Ok((ascii_header, eexec_bytes, is_raw_binary_eexec)) => {
                Self::parse_parts(&ascii_header, &eexec_bytes, is_raw_binary_eexec)
            }
            Err(err) => {
                if let Some(font) = Self::parse_unencrypted_fallback(data) {
                    Ok(font)
                } else {
                    Err(err)
                }
            }
        }
    }

    fn parse_pfa_or_raw_fallback(data: &[u8]) -> Option<Self> {
        let start = find_subslice(data, b"%!PS")
            .or_else(|| find_subslice(data, b"%!FontType"))
            .unwrap_or(0);
        let slice = &data[start..];
        if let Ok((ascii_header, eexec_bytes, is_raw_binary_eexec)) = split_pfa_or_pdf(slice)
            && let Ok(font) = Self::parse_parts(&ascii_header, &eexec_bytes, is_raw_binary_eexec)
        {
            return Some(font);
        }
        Self::parse_unencrypted_fallback(slice)
    }

    fn parse_unencrypted_fallback(data: &[u8]) -> Option<Self> {
        let cs_pos = find_subslice(data, b"/CharStrings")?;
        let header_info = parse_ascii_header(&data[..cs_pos]);
        let (len_iv, subrs, charstrings) = parse_private_section(data).ok()?;
        if charstrings.is_empty() {
            return None;
        }
        Some(Self::from_parsed(header_info, len_iv, subrs, charstrings))
    }

    /// Parses a PDF `/FontFile` stream with explicit `/Length1`, `/Length2`, `/Length3` values.
    pub fn parse_with_lengths(
        data: &[u8],
        len1: usize,
        len2: usize,
        _len3: usize,
    ) -> NovaResult<Self> {
        if data.is_empty() {
            return Err(NovaError::Font("empty Type 1 font stream".into()));
        }
        if data[0] == 0x80 {
            return Self::parse(data);
        }
        if len1 == 0 || len1 > data.len() {
            return Self::parse(data);
        }
        let header = &data[..len1];
        let eexec_end = len1.saturating_add(len2).min(data.len());
        let eexec_raw = &data[len1..eexec_end];
        let is_hex = looks_like_hex_eexec(eexec_raw);
        let eexec_bytes = if is_hex {
            decode_hex_bytes(eexec_raw)
        } else {
            eexec_raw.to_vec()
        };
        Self::parse_parts(header, &eexec_bytes, !is_hex)
    }

    fn parse_parts(
        ascii_header: &[u8],
        eexec_raw: &[u8],
        already_binary: bool,
    ) -> NovaResult<Self> {
        let header_info = parse_ascii_header(ascii_header);

        let decoded_hex;
        let cipher: &[u8] = if already_binary || !looks_like_hex_eexec(eexec_raw) {
            eexec_raw
        } else {
            decoded_hex = decode_hex_bytes(eexec_raw);
            &decoded_hex
        };

        if cipher.len() < 4 {
            return Err(NovaError::Font(
                "truncated Type 1 eexec stream (< 4 bytes)".into(),
            ));
        }

        let decrypted = decrypt_type1(cipher, EEXEC_KEY);
        if decrypted.len() <= 4 {
            return Err(NovaError::Font(
                "empty decrypted Type 1 private section".into(),
            ));
        }
        let private_plain = &decrypted[4..];

        let (len_iv, subrs, charstrings) = parse_private_section(private_plain)?;
        if charstrings.is_empty() {
            return Err(NovaError::Font(
                "Type 1 font contains no CharStrings (possibly truncated)".into(),
            ));
        }

        Ok(Self::from_parsed(header_info, len_iv, subrs, charstrings))
    }

    fn from_parsed(
        header_info: HeaderInfo,
        len_iv: usize,
        subrs: Vec<Option<Vec<u8>>>,
        charstrings: HashMap<String, Vec<u8>>,
    ) -> Self {
        // Build deterministic glyph ordering (`.notdef` at GID 0 if present).
        let mut names: Vec<String> = charstrings.keys().cloned().collect();
        names.sort();
        if let Some(pos) = names.iter().position(|n| n == ".notdef") {
            let nd = names.remove(pos);
            names.insert(0, nd);
        }
        let mut name_to_gid = HashMap::with_capacity(names.len());
        for (i, n) in names.iter().enumerate() {
            if let Ok(g16) = u16::try_from(i) {
                name_to_gid.insert(n.clone(), g16);
            }
        }

        Self {
            font_name: header_info.font_name,
            font_matrix: header_info
                .font_matrix
                .unwrap_or_else(|| Matrix::new(0.001, 0.0, 0.0, 0.001, 0.0, 0.0)),
            font_bbox: header_info.font_bbox,
            encoding: header_info.encoding,
            len_iv,
            subrs,
            charstrings,
            glyph_order: names,
            name_to_gid,
        }
    }

    /// Number of glyphs in `/CharStrings`.
    pub fn num_glyphs(&self) -> usize {
        self.glyph_order.len()
    }

    /// Effective `units_per_em` derived from `/FontMatrix`.
    pub fn units_per_em(&self) -> f64 {
        let sx = self.font_matrix.a.abs();
        if sx > 1e-12 && sx.is_finite() {
            1.0 / sx
        } else {
            1000.0
        }
    }

    /// Looks up a glyph ID by glyph name.
    pub fn glyph_id_for_name(&self, name: &str) -> Option<u16> {
        self.name_to_gid.get(name).copied()
    }

    /// Looks up a glyph name by 8-bit character code using the font's internal `/Encoding`.
    pub fn glyph_name_for_code(&self, code: u8) -> Option<&str> {
        self.encoding.glyph_name(code)
    }

    /// Looks up a glyph ID by 8-bit character code using the font's internal `/Encoding`.
    pub fn glyph_id_for_code(&self, code: u8) -> Option<u16> {
        let name = self.encoding.glyph_name(code)?;
        self.glyph_id_for_name(name)
    }

    /// Returns glyph name for a GID.
    pub fn glyph_name(&self, gid: u16) -> Option<&str> {
        self.glyph_order.get(usize::from(gid)).map(String::as_str)
    }

    /// Extracts the outline and advance width for glyph `name`.
    pub fn glyph_outline_by_name(&self, name: &str, budget: &Budget) -> NovaResult<GlyphOutline> {
        let cs = self
            .charstrings
            .get(name)
            .ok_or_else(|| NovaError::Font(format!("Type 1 glyph `{name}` not found")))?;

        let mut path = Path::new();
        let mut state = Type1State {
            font: self,
            path: &mut path,
            stack: [0.0; MAX_T1_STACK],
            stack_len: 0,
            ps_stack: [0.0; MAX_T1_STACK],
            ps_stack_len: 0,
            cur_x: 0.0,
            cur_y: 0.0,
            sbx: 0.0,
            advance_width: 0.0,
            offset_x: 0.0,
            offset_y: 0.0,
            in_flex: false,
            flex_points: [Point::new(0.0, 0.0); 16],
            flex_len: 0,
            ops_used: 0,
            max_ops: budget.max_ps_ops.min(MAX_T1_DEFAULT_OPS),
            subr_depth: 0,
            seac_depth: 0,
            root_glyph: name,
            visited_seac: Vec::new(),
        };

        state.exec_charstring(cs)?;
        let advance_width = state.advance_width;

        Ok(GlyphOutline {
            path,
            advance_width,
            units_per_em: self.units_per_em(),
            font_matrix: Some(self.font_matrix),
        })
    }

    /// Extracts the outline and advance width for `gid`.
    pub fn glyph_outline(&self, gid: u16, budget: &Budget) -> NovaResult<GlyphOutline> {
        let name = self
            .glyph_name(gid)
            .ok_or_else(|| NovaError::Font(format!("Type 1 glyph id {gid} out of range")))?;
        self.glyph_outline_by_name(name, budget)
    }
}

// ============================================================================
// PFB / PFA / eexec Unpacking & Decryption
// ============================================================================

fn unpack_pfb(data: &[u8]) -> NovaResult<(Vec<u8>, Vec<u8>, bool)> {
    let mut ascii = Vec::new();
    let mut binary = Vec::new();
    let mut pos = 0usize;

    while pos < data.len() {
        if data[pos] != 0x80 {
            if !ascii.is_empty() && !binary.is_empty() {
                break;
            }
            if !ascii.is_empty() && binary.is_empty() && find_keyword(&ascii, b"eexec").is_some() {
                binary.extend_from_slice(&data[pos..]);
                break;
            }
            return Err(NovaError::Font("invalid PFB segment marker".into()));
        }
        if pos + 2 > data.len() {
            if !ascii.is_empty() && !binary.is_empty() {
                break;
            }
            return Err(NovaError::Font("truncated PFB segment header".into()));
        }
        let seg_type = data[pos + 1];
        if seg_type == 3 {
            break; // EOF segment
        }
        if pos + 6 > data.len() {
            if !ascii.is_empty() && !binary.is_empty() {
                break;
            }
            return Err(NovaError::Font("truncated PFB segment length".into()));
        }
        let len = u32::from_le_bytes([data[pos + 2], data[pos + 3], data[pos + 4], data[pos + 5]])
            as usize;
        pos += 6;
        // Clamp declared segment length to remaining bytes so truncated PFB segments
        // recover safely without infinite loops or OOM.
        let clamped_len = len.min(data.len() - pos);
        let end = pos + clamped_len;
        match seg_type {
            1 => {
                if binary.is_empty() {
                    ascii.extend_from_slice(&data[pos..end]);
                }
            }
            2 => binary.extend_from_slice(&data[pos..end]),
            _ => {
                if !ascii.is_empty() && !binary.is_empty() {
                    break;
                }
                return Err(NovaError::Font(format!(
                    "unknown PFB segment type {seg_type}"
                )));
            }
        }
        pos = end;
    }

    if binary.is_empty() {
        // Fallback: maybe eexec is hex inside ASCII segment.
        return split_pfa_or_pdf(&ascii);
    }
    Ok((ascii, binary, true))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn split_pfa_or_pdf(data: &[u8]) -> NovaResult<(Vec<u8>, Vec<u8>, bool)> {
    let eexec_pos = find_keyword(data, b"eexec")
        .ok_or_else(|| NovaError::Font("Type 1 font missing `eexec` operator".into()))?;
    let header = data[..eexec_pos].to_vec();
    let mut after = eexec_pos + b"eexec".len();
    if after >= data.len() {
        return Err(NovaError::Font(
            "truncated Type 1 stream after `eexec`".into(),
        ));
    }

    // Check whether the encrypted payload is ASCII hex or raw binary.
    let rest = &data[after..];
    if looks_like_hex_eexec(rest) {
        return Ok((header, decode_hex_bytes(rest), true));
    }

    // Binary eexec: skip exactly one whitespace separator (or CR+LF pair).
    if data[after] == b'\r' && after + 1 < data.len() && data[after + 1] == b'\n' {
        after += 2;
    } else if data[after].is_ascii_whitespace() {
        after += 1;
    }

    Ok((header, data[after..].to_vec(), true))
}

fn find_keyword(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    for i in 0..=haystack.len() - needle.len() {
        if &haystack[i..i + needle.len()] == needle {
            let before_ok = i == 0 || is_t1_delim(haystack[i - 1]);
            let after_ok =
                i + needle.len() == haystack.len() || is_t1_delim(haystack[i + needle.len()]);
            if before_ok && after_ok {
                return Some(i);
            }
        }
    }
    None
}

fn looks_like_hex_eexec(data: &[u8]) -> bool {
    let mut checked = 0usize;
    for &b in data {
        if b.is_ascii_whitespace() {
            continue;
        }
        if !b.is_ascii_hexdigit() {
            return false;
        }
        checked += 1;
        if checked >= 8 {
            return true;
        }
    }
    checked >= 4
}

fn decode_hex_bytes(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2);
    let mut hi: Option<u8> = None;
    for &b in data {
        if b.is_ascii_whitespace() {
            continue;
        }
        let Some(nib) = hex_nibble(b) else {
            break;
        };
        if let Some(h) = hi.take() {
            out.push((h << 4) | nib);
        } else {
            hi = Some(nib);
        }
    }
    out
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Adobe Type 1 decryption cipher (Type 1 spec §7.2).
pub(crate) fn decrypt_type1(cipher: &[u8], initial_r: u16) -> Vec<u8> {
    let mut r = initial_r;
    let mut plain = Vec::with_capacity(cipher.len());
    for &c in cipher {
        let p = c ^ ((r >> 8) as u8);
        r = u16::from(c)
            .wrapping_add(r)
            .wrapping_mul(C1)
            .wrapping_add(C2);
        plain.push(p);
    }
    plain
}

// ============================================================================
// ASCII Header & Decrypted Private Section Parsers
// ============================================================================

struct HeaderInfo {
    font_name: Option<String>,
    font_matrix: Option<Matrix>,
    font_bbox: [f64; 4],
    encoding: Encoding,
}

fn parse_ascii_header(header: &[u8]) -> HeaderInfo {
    let mut info = HeaderInfo {
        font_name: None,
        font_matrix: None,
        font_bbox: [0.0; 4],
        encoding: Encoding::from_base(StandardEncodingKind::Standard),
    };

    let tokens = tokenize_ascii_tokens(header);
    let mut i = 0usize;
    while i < tokens.len() {
        match tokens[i].as_str() {
            "/FontName" if i + 1 < tokens.len() => {
                if let Some(name) = tokens[i + 1].strip_prefix('/') {
                    info.font_name = Some(name.to_string());
                }
                i += 2;
            }
            "/FontMatrix" => {
                if let Some((nums, next_i)) = read_number_array(&tokens, i + 1, 6) {
                    info.font_matrix = Some(Matrix::new(
                        nums[0], nums[1], nums[2], nums[3], nums[4], nums[5],
                    ));
                    i = next_i;
                } else {
                    i += 1;
                }
            }
            "/FontBBox" => {
                if let Some((nums, next_i)) = read_number_array(&tokens, i + 1, 4) {
                    info.font_bbox = [nums[0], nums[1], nums[2], nums[3]];
                    i = next_i;
                } else {
                    i += 1;
                }
            }
            "/Encoding" if i + 1 < tokens.len() => {
                if tokens[i + 1] == "StandardEncoding" {
                    info.encoding = Encoding::from_base(StandardEncodingKind::Standard);
                    i += 2;
                } else {
                    let mut custom = Encoding::default();
                    let mut j = i + 1;
                    while j < tokens.len() {
                        if tokens[j] == "def" || tokens[j] == "readonly" {
                            break;
                        }
                        if tokens[j] == "dup"
                            && j + 3 < tokens.len()
                            && tokens[j + 3] == "put"
                            && let Ok(code) = tokens[j + 1].parse::<u8>()
                            && let Some(gname) = tokens[j + 2].strip_prefix('/')
                        {
                            custom.set_difference(code, gname);
                            j += 4;
                            continue;
                        }
                        j += 1;
                    }
                    info.encoding = custom;
                    i = j + 1;
                }
            }
            _ => i += 1,
        }
    }

    info
}

fn read_number_array(
    tokens: &[String],
    start: usize,
    expected: usize,
) -> Option<(Vec<f64>, usize)> {
    if start >= tokens.len() {
        return None;
    }
    let open = tokens[start].as_str();
    if open != "[" && open != "{" {
        return None;
    }
    let close = if open == "[" { "]" } else { "}" };
    let mut vals = Vec::with_capacity(expected);
    let mut idx = start + 1;
    while idx < tokens.len() {
        if tokens[idx] == close {
            if vals.len() >= expected {
                return Some((vals, idx + 1));
            }
            return None;
        }
        if let Ok(v) = tokens[idx].parse::<f64>() {
            vals.push(v);
        }
        idx += 1;
    }
    None
}

fn tokenize_ascii_tokens(data: &[u8]) -> Vec<String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() && out.len() < 100_000 {
        let b = data[pos];
        if b == b'%' {
            while pos < data.len() && data[pos] != b'\n' && data[pos] != b'\r' {
                pos += 1;
            }
            continue;
        }
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        if matches!(b, b'[' | b']' | b'{' | b'}' | b')' | b'<' | b'>') {
            out.push((b as char).to_string());
            pos += 1;
            continue;
        }
        if b == b'(' {
            pos += 1;
            let mut depth = 1usize;
            while pos < data.len() && depth > 0 {
                match data[pos] {
                    b'\\' => pos = (pos + 2).min(data.len()),
                    b'(' => {
                        depth += 1;
                        pos += 1;
                    }
                    b')' => {
                        depth -= 1;
                        pos += 1;
                    }
                    _ => pos += 1,
                }
            }
            continue;
        }
        let start = pos;
        if b == b'/' {
            pos += 1;
        }
        while pos < data.len() && !is_t1_delim(data[pos]) {
            pos += 1;
        }
        if pos == start {
            pos += 1;
        }
        out.push(String::from_utf8_lossy(&data[start..pos]).into_owned());
    }
    out
}

#[allow(clippy::type_complexity)]
fn parse_private_section(
    data: &[u8],
) -> NovaResult<(usize, Vec<Option<Vec<u8>>>, HashMap<String, Vec<u8>>)> {
    // Per Adobe Type 1 Font Format §7.1: default lenIV is 4; lenIV = 0 still encrypts
    // charstrings with 0 random prefix bytes; lenIV = -1 disables charstring encryption.
    let mut len_iv: i32 = 4;
    let mut subrs: Vec<Option<Vec<u8>>> = Vec::new();
    let mut has_subrs = false;
    let mut charstrings: HashMap<String, Vec<u8>> = HashMap::new();

    let mut pos = 0usize;
    while let Some(tok) = next_private_token(data, &mut pos) {
        match tok.as_str() {
            "/lenIV" => {
                if let Some(num_tok) = next_private_token(data, &mut pos)
                    && let Ok(v) = num_tok.parse::<i32>()
                    && (-1..=64).contains(&v)
                {
                    len_iv = v;
                }
            }
            "/Subrs" => {
                let Some(cnt_tok) = next_private_token(data, &mut pos) else {
                    break;
                };
                let declared = cnt_tok.parse::<usize>().unwrap_or(0).min(MAX_T1_SUBRS);
                let mut block_subrs: Vec<Option<Vec<u8>>> = vec![None; declared];
                // Advance until `array`
                while let Some(t) = next_private_token(data, &mut pos) {
                    if t == "array" {
                        break;
                    }
                }
                // Parse `dup <idx> <len> <RD|-|> <binary bytes> <NP | | | noaccess put | put>`
                // Note: Bitstream and other Type 1 fonts terminate each entry with `noaccess put`
                // and terminate the `/Subrs` array with `noaccess def` (or `ND` / `|-` / `def`),
                // so `noaccess` MUST NOT break out of the `/Subrs` loop prematurely.
                loop {
                    let tok_start = pos;
                    let Some(t) = next_private_token(data, &mut pos) else {
                        break;
                    };
                    if t == "ND"
                        || t == "|-"
                        || t == "def"
                        || t == "end"
                        || t == "{"
                        || t.starts_with('/')
                    {
                        if t.starts_with('/') {
                            // Rewind so outer loop catches `/CharStrings`, `/lenIV`, `/Subrs`, etc.
                            pos = tok_start;
                        }
                        break;
                    }
                    if t == "dup" {
                        let Some(idx_s) = next_private_token(data, &mut pos) else {
                            return Err(NovaError::Font("truncated Type 1 Subr index".into()));
                        };
                        let Some(len_s) = next_private_token(data, &mut pos) else {
                            return Err(NovaError::Font("truncated Type 1 Subr length".into()));
                        };
                        let Some(_rd_op) = next_private_token(data, &mut pos) else {
                            return Err(NovaError::Font("truncated Type 1 Subr RD".into()));
                        };
                        let idx = idx_s.parse::<usize>().map_err(|_| {
                            NovaError::Font(format!("invalid Type 1 Subr index `{idx_s}`"))
                        })?;
                        let blen = len_s.parse::<usize>().map_err(|_| {
                            NovaError::Font(format!("invalid Type 1 Subr length `{len_s}`"))
                        })?;
                        let raw = read_rd_binary(data, &mut pos, blen)?;
                        let dec = decrypt_charstring(&raw, len_iv)?;
                        if idx < MAX_T1_SUBRS {
                            if idx >= block_subrs.len() {
                                block_subrs.resize(idx + 1, None);
                            }
                            block_subrs[idx] = Some(dec);
                        }
                    }
                }
                // Some Type 1 fonts emit two `/Subrs` blocks guarded by a PostScript resolution
                // check (`hires`/`fsmkr`), where the second block is a stub. Preserve the first
                // non-empty `/Subrs` block and only populate previously empty slots from later ones.
                let block_has_entries = block_subrs.iter().any(Option::is_some);
                if !has_subrs {
                    subrs = block_subrs;
                    has_subrs = block_has_entries;
                } else if block_has_entries {
                    if block_subrs.len() > subrs.len() {
                        subrs.resize(block_subrs.len(), None);
                    }
                    for (slot, entry) in subrs.iter_mut().zip(block_subrs) {
                        if slot.is_none() {
                            *slot = entry;
                        }
                    }
                }
            }
            "/CharStrings" => {
                // Skip `<count> dict dup begin`
                while let Some(t) = next_private_token(data, &mut pos) {
                    if t == "begin" {
                        break;
                    }
                }
                while let Some(t) = next_private_token(data, &mut pos) {
                    if t == "end" {
                        break;
                    }
                    if let Some(gname) = t.strip_prefix('/') {
                        let Some(len_s) = next_private_token(data, &mut pos) else {
                            return Err(NovaError::Font(
                                "truncated Type 1 CharString length".into(),
                            ));
                        };
                        let Some(_rd_op) = next_private_token(data, &mut pos) else {
                            return Err(NovaError::Font("truncated Type 1 CharString RD".into()));
                        };
                        let blen = len_s.parse::<usize>().map_err(|_| {
                            NovaError::Font(format!("invalid Type 1 CharString length `{len_s}`"))
                        })?;
                        let raw = read_rd_binary(data, &mut pos, blen)?;
                        let dec = decrypt_charstring(&raw, len_iv)?;
                        if charstrings.len() < MAX_T1_CHARSTRINGS {
                            charstrings.insert(gname.to_string(), dec);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    Ok((len_iv.max(0) as usize, subrs, charstrings))
}

fn read_rd_binary(data: &[u8], pos: &mut usize, len: usize) -> NovaResult<Vec<u8>> {
    // Exactly one whitespace separator follows `RD` or `-|`.
    if *pos < data.len() && data[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    let end = pos
        .checked_add(len)
        .ok_or_else(|| NovaError::Font("Type 1 RD length overflow".into()))?;
    if end > data.len() {
        return Err(NovaError::Font(format!(
            "truncated Type 1 binary block: declared {len} bytes, only {} available",
            data.len() - *pos
        )));
    }
    let slice = data[*pos..end].to_vec();
    *pos = end;
    Ok(slice)
}

fn decrypt_charstring(cipher: &[u8], len_iv: i32) -> NovaResult<Vec<u8>> {
    if len_iv < 0 {
        return Ok(cipher.to_vec());
    }
    let skip = len_iv as usize;
    if cipher.len() < skip {
        return Err(NovaError::Font(
            "truncated Type 1 charstring shorter than lenIV".into(),
        ));
    }
    let dec = decrypt_type1(cipher, CHARSTRING_KEY);
    Ok(dec[skip..].to_vec())
}

fn next_private_token(data: &[u8], pos: &mut usize) -> Option<String> {
    while *pos < data.len() {
        let b = data[*pos];
        if b == b'%' {
            while *pos < data.len() && data[*pos] != b'\n' && data[*pos] != b'\r' {
                *pos += 1;
            }
            continue;
        }
        if b.is_ascii_whitespace() {
            *pos += 1;
            continue;
        }
        break;
    }
    if *pos >= data.len() {
        return None;
    }
    let b = data[*pos];
    if matches!(b, b'[' | b']' | b'{' | b'}' | b')' | b'<' | b'>') {
        *pos += 1;
        return Some((b as char).to_string());
    }
    if b == b'(' {
        let start = *pos;
        *pos += 1;
        let mut depth = 1usize;
        while *pos < data.len() && depth > 0 {
            match data[*pos] {
                b'\\' => *pos = (*pos + 2).min(data.len()),
                b'(' => {
                    depth += 1;
                    *pos += 1;
                }
                b')' => {
                    depth -= 1;
                    *pos += 1;
                }
                _ => *pos += 1,
            }
        }
        return Some(String::from_utf8_lossy(&data[start..(*pos).min(start + 256)]).into_owned());
    }
    let start = *pos;
    if b == b'/' {
        *pos += 1;
    }
    while *pos < data.len() && !is_t1_delim(data[*pos]) && *pos - start < 256 {
        *pos += 1;
    }
    if *pos == start {
        *pos += 1;
    }
    Some(String::from_utf8_lossy(&data[start..*pos]).into_owned())
}

#[inline]
fn is_t1_delim(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
}

// ============================================================================
// Type 1 Charstring Interpreter (Adobe Type 1 Spec §6)
// ============================================================================

struct Type1State<'a> {
    font: &'a Type1Font,
    path: &'a mut Path,
    stack: [f64; MAX_T1_STACK],
    stack_len: usize,
    ps_stack: [f64; MAX_T1_STACK],
    ps_stack_len: usize,
    cur_x: f64,
    cur_y: f64,
    sbx: f64,
    advance_width: f64,
    offset_x: f64,
    offset_y: f64,
    in_flex: bool,
    flex_points: [Point; 16],
    flex_len: usize,
    ops_used: usize,
    max_ops: usize,
    subr_depth: usize,
    seac_depth: usize,
    root_glyph: &'a str,
    visited_seac: Vec<String>,
}

impl<'a> Type1State<'a> {
    #[inline]
    fn tick_op(&mut self) -> NovaResult<()> {
        self.ops_used += 1;
        if self.ops_used > self.max_ops {
            return Err(NovaError::LimitExceeded(
                "Type 1 charstring execution op budget exceeded".into(),
            ));
        }
        if self.path.verbs.len() > MAX_T1_VERBS {
            return Err(NovaError::LimitExceeded(
                "Type 1 glyph path verb count exceeded budget".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    fn push(&mut self, v: f64) -> NovaResult<()> {
        if self.stack_len >= MAX_T1_STACK {
            return Err(NovaError::LimitExceeded(
                "Type 1 charstring operand stack overflow".into(),
            ));
        }
        self.stack[self.stack_len] = v;
        self.stack_len += 1;
        Ok(())
    }

    #[inline]
    fn pop(&mut self) -> NovaResult<f64> {
        if self.stack_len == 0 {
            return Err(NovaError::Font(
                "Type 1 charstring operand stack underflow".into(),
            ));
        }
        self.stack_len -= 1;
        Ok(self.stack[self.stack_len])
    }

    #[inline]
    fn clear_stack(&mut self) {
        self.stack_len = 0;
    }

    fn move_rel(&mut self, dx: f64, dy: f64) {
        self.cur_x += dx;
        self.cur_y += dy;
        if self.in_flex {
            if self.flex_len < 16 {
                self.flex_points[self.flex_len] = Point::new(self.cur_x, self.cur_y);
                self.flex_len += 1;
            }
        } else {
            self.path
                .move_to(self.cur_x + self.offset_x, self.cur_y + self.offset_y);
        }
    }

    fn line_rel(&mut self, dx: f64, dy: f64) {
        self.cur_x += dx;
        self.cur_y += dy;
        self.path
            .line_to(self.cur_x + self.offset_x, self.cur_y + self.offset_y);
    }

    fn curve_rel(&mut self, dx1: f64, dy1: f64, dx2: f64, dy2: f64, dx3: f64, dy3: f64) {
        let x1 = self.cur_x + dx1;
        let y1 = self.cur_y + dy1;
        let x2 = x1 + dx2;
        let y2 = y1 + dy2;
        let x3 = x2 + dx3;
        let y3 = y2 + dy3;
        self.cur_x = x3;
        self.cur_y = y3;
        self.path.cubic_to(
            x1 + self.offset_x,
            y1 + self.offset_y,
            x2 + self.offset_x,
            y2 + self.offset_y,
            x3 + self.offset_x,
            y3 + self.offset_y,
        );
    }

    fn exec_charstring(&mut self, code: &[u8]) -> NovaResult<bool> {
        let mut pos = 0usize;
        while pos < code.len() {
            self.tick_op()?;
            let b0 = code[pos];
            pos += 1;

            match b0 {
                // Numbers (Type 1 spec §6.1: 255 is 4-byte signed i32, NOT 16.16 fixed!)
                32..=246 => {
                    self.push(f64::from(i32::from(b0) - 139))?;
                }
                247..=250 => {
                    if pos >= code.len() {
                        break;
                    }
                    let b1 = code[pos];
                    pos += 1;
                    self.push(f64::from((i32::from(b0) - 247) * 256 + i32::from(b1) + 108))?;
                }
                251..=254 => {
                    if pos >= code.len() {
                        break;
                    }
                    let b1 = code[pos];
                    pos += 1;
                    self.push(f64::from(
                        -(i32::from(b0) - 251) * 256 - i32::from(b1) - 108,
                    ))?;
                }
                255 => {
                    // Tolerate truncated 32-bit operand at EOF by finishing charstring cleanly.
                    if pos + 4 > code.len() {
                        break;
                    }
                    let raw = i32::from_be_bytes([
                        code[pos],
                        code[pos + 1],
                        code[pos + 2],
                        code[pos + 3],
                    ]);
                    pos += 4;
                    self.push(f64::from(raw))?;
                }

                // hstem (1), vstem (3)
                1 | 3 => {
                    self.clear_stack();
                }

                // vmoveto (4)
                4 => {
                    if self.stack_len >= 1 {
                        let dy = self.stack[0];
                        self.move_rel(0.0, dy);
                    }
                    self.clear_stack();
                }

                // rlineto (5)
                5 => {
                    if self.stack_len >= 2 {
                        let dx = self.stack[0];
                        let dy = self.stack[1];
                        self.line_rel(dx, dy);
                    }
                    self.clear_stack();
                }

                // hlineto (6)
                6 => {
                    if self.stack_len >= 1 {
                        let dx = self.stack[0];
                        self.line_rel(dx, 0.0);
                    }
                    self.clear_stack();
                }

                // vlineto (7)
                7 => {
                    if self.stack_len >= 1 {
                        let dy = self.stack[0];
                        self.line_rel(0.0, dy);
                    }
                    self.clear_stack();
                }

                // rrcurveto (8)
                8 => {
                    if self.stack_len >= 6 {
                        let (a, b, c, d, e, f) = (
                            self.stack[0],
                            self.stack[1],
                            self.stack[2],
                            self.stack[3],
                            self.stack[4],
                            self.stack[5],
                        );
                        self.curve_rel(a, b, c, d, e, f);
                    }
                    self.clear_stack();
                }

                // closepath (9): closes subpath WITHOUT changing current point (Type 1 spec §6.2!)
                9 => {
                    self.path.close();
                    self.clear_stack();
                }

                // callsubr (10)
                10 => {
                    let subr_idx = self.pop()? as isize;
                    if self.subr_depth >= MAX_T1_SUBR_DEPTH {
                        return Err(NovaError::LimitExceeded(
                            "Type 1 subr recursion depth exceeded".into(),
                        ));
                    }
                    // Real-world subsetted Type 1 fonts occasionally call an absent subr index;
                    // treat a missing subr as a no-op (`return`) instead of aborting the text run.
                    let Some(subr) = usize::try_from(subr_idx)
                        .ok()
                        .and_then(|i| self.font.subrs.get(i))
                        .and_then(Option::as_deref)
                    else {
                        continue;
                    };
                    self.subr_depth += 1;
                    let ended = self.exec_charstring(subr)?;
                    self.subr_depth -= 1;
                    if ended {
                        return Ok(true);
                    }
                }

                // return (11)
                11 => {
                    return Ok(false);
                }

                // escape (12 xx)
                12 => {
                    if pos >= code.len() {
                        break;
                    }
                    let b1 = code[pos];
                    pos += 1;
                    if self.exec_escape_op(b1)? {
                        return Ok(true);
                    }
                }

                // hsbw (13): sbx wx
                13 => {
                    if self.stack_len >= 2 {
                        let sbx = self.stack[0];
                        let wx = self.stack[1];
                        self.cur_x = sbx;
                        self.cur_y = 0.0;
                        if self.seac_depth == 0 {
                            self.sbx = sbx;
                            self.advance_width = wx;
                        }
                    }
                    self.clear_stack();
                }

                // endchar (14)
                14 => {
                    self.clear_stack();
                    return Ok(true);
                }

                // rmoveto (21)
                21 => {
                    if self.stack_len >= 2 {
                        let dx = self.stack[0];
                        let dy = self.stack[1];
                        self.move_rel(dx, dy);
                    }
                    self.clear_stack();
                }

                // hmoveto (22)
                22 => {
                    if self.stack_len >= 1 {
                        let dx = self.stack[0];
                        self.move_rel(dx, 0.0);
                    }
                    self.clear_stack();
                }

                // vhcurveto (30): dy1 dx2 dy2 dx3
                30 => {
                    if self.stack_len >= 4 {
                        let (dy1, dx2, dy2, dx3) =
                            (self.stack[0], self.stack[1], self.stack[2], self.stack[3]);
                        self.curve_rel(0.0, dy1, dx2, dy2, dx3, 0.0);
                    }
                    self.clear_stack();
                }

                // hvcurveto (31): dx1 dx2 dy2 dy3
                31 => {
                    if self.stack_len >= 4 {
                        let (dx1, dx2, dy2, dy3) =
                            (self.stack[0], self.stack[1], self.stack[2], self.stack[3]);
                        self.curve_rel(dx1, 0.0, dx2, dy2, 0.0, dy3);
                    }
                    self.clear_stack();
                }

                _ => {
                    self.clear_stack();
                }
            }
        }
        Ok(false)
    }

    fn exec_escape_op(&mut self, b1: u8) -> NovaResult<bool> {
        match b1 {
            // dotsection (0), vstem3 (1), hstem3 (2)
            0..=2 => {
                self.clear_stack();
            }
            // seac (6): asb adx ady bchar achar
            6 => {
                if self.stack_len < 5 {
                    return Err(NovaError::Font("Type 1 seac expects 5 operands".into()));
                }
                let asb = self.stack[0];
                let adx = self.stack[1];
                let ady = self.stack[2];
                let bchar = self.stack[3] as u8;
                let achar = self.stack[4] as u8;
                self.clear_stack();
                self.exec_seac(asb, adx, ady, bchar, achar)?;
                return Ok(true);
            }
            // sbw (7): sbx sby wx wy
            7 => {
                if self.stack_len >= 4 {
                    let sbx = self.stack[0];
                    let sby = self.stack[1];
                    let wx = self.stack[2];
                    self.cur_x = sbx;
                    self.cur_y = sby;
                    if self.seac_depth == 0 {
                        self.sbx = sbx;
                        self.advance_width = wx;
                    }
                }
                self.clear_stack();
            }
            // div (12): num1 num2
            12 => {
                let num2 = self.pop()?;
                let num1 = self.pop()?;
                self.push(if num2.abs() > 1e-30 { num1 / num2 } else { 0.0 })?;
            }
            // callothersubr (16): arg1..argN n othersubr#
            16 => {
                let othersubr_num = self.pop()? as i32;
                let n = (self.pop()? as isize).max(0) as usize;
                let mut args = [0.0f64; MAX_T1_STACK];
                let mut args_len = 0usize;
                for _ in 0..n {
                    let v = self.pop()?;
                    if args_len < MAX_T1_STACK {
                        args[args_len] = v;
                        args_len += 1;
                    }
                }
                match othersubr_num {
                    // Flex start
                    1 => {
                        self.in_flex = true;
                        self.flex_len = 0;
                    }
                    // Flex point collection (point recorded on next rmoveto)
                    2 => {}
                    // Flex end: args = [y_final, x_final, flex_height] (popped from stack)
                    0 => {
                        self.in_flex = false;
                        // flex_points[0] = reference point, [1..=6] = two cubic curves!
                        if self.flex_len >= 7 {
                            let p = &self.flex_points;
                            self.path.cubic_to(
                                p[1].x + self.offset_x,
                                p[1].y + self.offset_y,
                                p[2].x + self.offset_x,
                                p[2].y + self.offset_y,
                                p[3].x + self.offset_x,
                                p[3].y + self.offset_y,
                            );
                            self.path.cubic_to(
                                p[4].x + self.offset_x,
                                p[4].y + self.offset_y,
                                p[5].x + self.offset_x,
                                p[5].y + self.offset_y,
                                p[6].x + self.offset_x,
                                p[6].y + self.offset_y,
                            );
                            self.cur_x = p[6].x;
                            self.cur_y = p[6].y;
                        }
                        self.flex_len = 0;
                        if args_len >= 2 {
                            self.push_ps(args[0])?; // y (popped second)
                            self.push_ps(args[1])?; // x (popped first)
                        }
                    }
                    // Hint replacement (3): leaves arg on PS stack for pop -> callsubr
                    3 => {
                        for &a in &args[..args_len] {
                            self.push_ps(a)?;
                        }
                    }
                    _ => {
                        for &a in &args[..args_len] {
                            self.push_ps(a)?;
                        }
                    }
                }
            }
            // pop (17)
            17 => {
                let v = if self.ps_stack_len > 0 {
                    self.ps_stack_len -= 1;
                    self.ps_stack[self.ps_stack_len]
                } else {
                    0.0
                };
                self.push(v)?;
            }
            // setcurrentpoint (33): x y
            33 => {
                if self.stack_len >= 2 {
                    self.cur_x = self.stack[0];
                    self.cur_y = self.stack[1];
                }
                self.clear_stack();
            }
            _ => {
                self.clear_stack();
            }
        }
        Ok(false)
    }

    fn push_ps(&mut self, v: f64) -> NovaResult<()> {
        if self.ps_stack_len >= MAX_T1_STACK {
            return Err(NovaError::LimitExceeded(
                "Type 1 PostScript stack overflow".into(),
            ));
        }
        self.ps_stack[self.ps_stack_len] = v;
        self.ps_stack_len += 1;
        Ok(())
    }

    fn exec_seac(&mut self, asb: f64, adx: f64, ady: f64, bchar: u8, achar: u8) -> NovaResult<()> {
        if self.seac_depth >= MAX_T1_SEAC_DEPTH {
            return Err(NovaError::LimitExceeded(
                "Type 1 seac recursion depth exceeded".into(),
            ));
        }
        let base_name = StandardEncodingKind::Standard
            .glyph_name(bchar)
            .ok_or_else(|| NovaError::Font(format!("Type 1 seac invalid bchar {bchar}")))?;
        let accent_name = StandardEncodingKind::Standard
            .glyph_name(achar)
            .ok_or_else(|| NovaError::Font(format!("Type 1 seac invalid achar {achar}")))?;

        // Cycle detection (hostile seac loop guard!)
        if self.root_glyph == base_name
            || self.root_glyph == accent_name
            || self.visited_seac.iter().any(|n| n == base_name)
            || self.visited_seac.iter().any(|n| n == accent_name)
        {
            return Err(NovaError::Font(format!(
                "cyclic Type 1 seac reference ({base_name} / {accent_name})"
            )));
        }

        let base_cs =
            self.font.charstrings.get(base_name).ok_or_else(|| {
                NovaError::Font(format!("Type 1 seac missing base `{base_name}`"))
            })?;
        let accent_cs = self.font.charstrings.get(accent_name).ok_or_else(|| {
            NovaError::Font(format!("Type 1 seac missing accent `{accent_name}`"))
        })?;

        let saved_ox = self.offset_x;
        let saved_oy = self.offset_y;
        let base_sbx = self.sbx;
        self.seac_depth += 1;

        // Render base glyph at current origin
        self.visited_seac.push(base_name.to_string());
        self.cur_x = 0.0;
        self.cur_y = 0.0;
        self.exec_charstring(base_cs)?;
        self.visited_seac.pop();

        // Render accent glyph shifted by (base_sbx + adx - asb, ady) per Type 1 spec §6.2
        self.visited_seac.push(accent_name.to_string());
        self.offset_x = saved_ox + base_sbx + adx - asb;
        self.offset_y = saved_oy + ady;
        self.cur_x = 0.0;
        self.cur_y = 0.0;
        self.exec_charstring(accent_cs)?;
        self.visited_seac.pop();

        self.offset_x = saved_ox;
        self.offset_y = saved_oy;
        self.seac_depth -= 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encrypt_type1(plain: &[u8], initial_r: u16) -> Vec<u8> {
        let mut r = initial_r;
        let mut cipher = Vec::with_capacity(plain.len());
        for &p in plain {
            let c = p ^ ((r >> 8) as u8);
            r = u16::from(c)
                .wrapping_add(r)
                .wrapping_mul(C1)
                .wrapping_add(C2);
            cipher.push(c);
        }
        cipher
    }

    fn enc_cs(ops: &[u8]) -> Vec<u8> {
        let mut plain = vec![0xAA, 0xBB, 0xCC, 0xDD]; // 4 random lenIV bytes
        plain.extend_from_slice(ops);
        encrypt_type1(&plain, CHARSTRING_KEY)
    }

    fn t1_int(n: i32) -> Vec<u8> {
        if (-107..=107).contains(&n) {
            vec![(n + 139) as u8]
        } else if (108..=1131).contains(&n) {
            let v = n - 108;
            vec![(v / 256 + 247) as u8, (v % 256) as u8]
        } else if (-1131..=-108).contains(&n) {
            let v = -n - 108;
            vec![(v / 256 + 251) as u8, (v % 256) as u8]
        } else {
            let mut out = vec![255];
            out.extend_from_slice(&n.to_be_bytes());
            out
        }
    }

    fn build_synthetic_type1(charstrings: &[(&str, &[u8])]) -> Vec<u8> {
        let header = b"%!PS-AdobeFont-1.0: TestT1 001.000\n\
11 dict begin\n\
/FontName /TestT1 def\n\
/FontMatrix [0.001 0 0 0.001 0 0] readonly def\n\
/FontBBox {0 0 1000 1000} readonly def\n\
/Encoding StandardEncoding def\n\
currentdict end\n\
currentfile eexec\n";

        let mut priv_plain = vec![0x11, 0x22, 0x33, 0x44]; // 4 random eexec bytes
        priv_plain.extend_from_slice(b"dup /Private 8 dict dup begin\n/lenIV 4 def\n");
        priv_plain.extend_from_slice(
            format!(
                "2 index /CharStrings {} dict dup begin\n",
                charstrings.len()
            )
            .as_bytes(),
        );
        for (name, ops) in charstrings {
            let enc = enc_cs(ops);
            priv_plain.extend_from_slice(format!("/{name} {} RD ", enc.len()).as_bytes());
            priv_plain.extend_from_slice(&enc);
            priv_plain.extend_from_slice(b" ND\n");
        }
        priv_plain.extend_from_slice(
            b"end\nend\nreadonly put\nnoaccess put\nmark currentfile closefile\n",
        );

        let eexec_bin = encrypt_type1(&priv_plain, EEXEC_KEY);
        // Emit as hex PFA so header + eexec is cleanly separated.
        let mut out = header.to_vec();
        for b in eexec_bin {
            out.extend_from_slice(format!("{b:02X}").as_bytes());
        }
        out.extend_from_slice(b"\ncleartomark\n");
        out
    }

    #[test]
    fn parses_encrypted_type1_and_extracts_glyph_outline() {
        // Glyph "A": hsbw(50, 600), rmoveto(0, 0), hlineto(400), vlineto(700), hlineto(-400), closepath, endchar
        let mut cs_a = Vec::new();
        cs_a.extend_from_slice(&t1_int(50));
        cs_a.extend_from_slice(&t1_int(600));
        cs_a.push(13); // hsbw
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.push(21); // rmoveto
        cs_a.extend_from_slice(&t1_int(400));
        cs_a.push(6); // hlineto
        cs_a.extend_from_slice(&t1_int(700));
        cs_a.push(7); // vlineto
        cs_a.extend_from_slice(&t1_int(-400));
        cs_a.push(6); // hlineto
        cs_a.push(9); // closepath
        cs_a.push(14); // endchar

        let notdef = [139u8, 139, 13, 14]; // hsbw(0, 0) endchar
        let font_bytes = build_synthetic_type1(&[(".notdef", &notdef), ("A", &cs_a)]);
        let font = Type1Font::parse(&font_bytes).unwrap();

        assert_eq!(font.font_name.as_deref(), Some("TestT1"));
        let outline = font.glyph_outline_by_name("A", &Budget::default()).unwrap();
        assert!((outline.advance_width - 600.0).abs() < 1e-6);
        let b = outline.path.bounds().unwrap();
        assert!((b.x0 - 50.0).abs() < 1e-6);
        assert!((b.x1 - 450.0).abs() < 1e-6);
        assert!((b.y0 - 0.0).abs() < 1e-6);
        assert!((b.y1 - 700.0).abs() < 1e-6);
    }

    #[test]
    fn hostile_seac_cycle_returns_font_error() {
        // Glyph "A" (0x41 in StandardEncoding) calls seac referencing "A" (0x41) + "acute" (0xC2)
        // -> direct self-cycle!
        let mut cs_a = Vec::new();
        cs_a.extend_from_slice(&t1_int(0)); // sbx
        cs_a.extend_from_slice(&t1_int(500)); // wx
        cs_a.push(13); // hsbw
        cs_a.extend_from_slice(&t1_int(0)); // asb
        cs_a.extend_from_slice(&t1_int(100)); // adx
        cs_a.extend_from_slice(&t1_int(200)); // ady
        cs_a.extend_from_slice(&t1_int(0x41)); // bchar = 'A' (self!)
        cs_a.extend_from_slice(&t1_int(0xC2)); // achar = acute
        cs_a.push(12);
        cs_a.push(6); // seac

        let cs_acute = [139u8, 139, 13, 14];
        let font_bytes = build_synthetic_type1(&[("A", &cs_a), ("acute", &cs_acute)]);
        let font = Type1Font::parse(&font_bytes).unwrap();
        let err = font.glyph_outline_by_name("A", &Budget::default());
        assert!(matches!(err, Err(NovaError::Font(_))));
    }

    #[test]
    fn hostile_truncated_type1_stream_returns_clean_error() {
        let cs_a = [139u8, 139, 13, 14];
        let full = build_synthetic_type1(&[("A", &cs_a)]);
        // Truncate right in the middle of the encrypted CharStrings section.
        for cut in [0, 5, full.len() / 2, full.len() - 20, full.len() - 45] {
            if cut < full.len() {
                let res = Type1Font::parse(&full[..cut]);
                // Must NEVER panic; truncated stream must either fail cleanly or parse safely.
                if let Ok(f) = res {
                    let _ = f.glyph_outline(0, &Budget::default());
                }
            }
        }
        // Specifically truncate inside RD payload so declared length exceeds available bytes:
        let header =
            b"%!PS-AdobeFont-1.0: TruncT1\n/Encoding StandardEncoding def\ncurrentfile eexec\n";
        let mut priv_plain = vec![1, 2, 3, 4];
        priv_plain.extend_from_slice(b"/CharStrings 1 dict dup begin\n/A 500 RD short");
        let enc = encrypt_type1(&priv_plain, EEXEC_KEY);
        let mut trunc = header.to_vec();
        for b in enc {
            trunc.extend_from_slice(format!("{b:02X}").as_bytes());
        }
        let err = Type1Font::parse(&trunc);
        assert!(matches!(err, Err(NovaError::Font(_))));
    }

    #[test]
    fn parses_pfb_binary_container_and_indirect_seac_cycle() {
        // Mutual seac cycle: A (0x41) -> B (0x42), B (0x42) -> A (0x41)
        let make_seac = |bchar: i32, achar: i32| {
            let mut cs = Vec::new();
            cs.extend_from_slice(&t1_int(0));
            cs.extend_from_slice(&t1_int(500));
            cs.push(13); // hsbw
            cs.extend_from_slice(&t1_int(0));
            cs.extend_from_slice(&t1_int(0));
            cs.extend_from_slice(&t1_int(0));
            cs.extend_from_slice(&t1_int(bchar));
            cs.extend_from_slice(&t1_int(achar));
            cs.push(12);
            cs.push(6); // seac
            cs
        };
        let cs_a = make_seac(0x42, 0xC2);
        let cs_b = make_seac(0x41, 0xC2);
        let cs_acute = [139u8, 139, 13, 14];

        let header =
            b"%!PS-AdobeFont-1.0: PfbT1\n/Encoding StandardEncoding def\ncurrentfile eexec\n";
        let mut priv_plain = vec![0x01, 0x02, 0x03, 0x04];
        priv_plain.extend_from_slice(b"/CharStrings 3 dict dup begin\n");
        for (name, ops) in [
            ("A", cs_a.as_slice()),
            ("B", cs_b.as_slice()),
            ("acute", cs_acute.as_slice()),
        ] {
            let enc = enc_cs(ops);
            priv_plain.extend_from_slice(format!("/{name} {} RD ", enc.len()).as_bytes());
            priv_plain.extend_from_slice(&enc);
            priv_plain.extend_from_slice(b" ND\n");
        }
        priv_plain.extend_from_slice(b"end\n");
        let eexec_bin = encrypt_type1(&priv_plain, EEXEC_KEY);

        // Wrap in genuine PFB segments (0x80 0x01 ASCII, 0x80 0x02 binary, 0x80 0x03 EOF)
        let mut pfb = Vec::new();
        pfb.extend_from_slice(&[0x80, 0x01]);
        pfb.extend_from_slice(&(header.len() as u32).to_le_bytes());
        pfb.extend_from_slice(header);
        pfb.extend_from_slice(&[0x80, 0x02]);
        pfb.extend_from_slice(&(eexec_bin.len() as u32).to_le_bytes());
        pfb.extend_from_slice(&eexec_bin);
        pfb.extend_from_slice(&[0x80, 0x03]);

        let font = Type1Font::parse(&pfb).unwrap();
        assert!(matches!(
            font.glyph_outline_by_name("A", &Budget::default()),
            Err(NovaError::Font(_))
        ));
    }

    #[test]
    fn tolerates_truncated_pfb_corrupt_markers_missing_subr_and_truncated_32bit_operand() {
        // Glyph "A": hsbw(0, 500), call missing subr 99 (no-op), rmoveto(0,0), hlineto(200),
        // vlineto(300), truncated 32-bit operand `255 0x00 0x01` at EOF!
        let mut cs_a = Vec::new();
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.extend_from_slice(&t1_int(500));
        cs_a.push(13); // hsbw
        cs_a.extend_from_slice(&t1_int(99));
        cs_a.push(10); // callsubr 99 (missing!)
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.push(21); // rmoveto
        cs_a.extend_from_slice(&t1_int(200));
        cs_a.push(6); // hlineto
        cs_a.extend_from_slice(&t1_int(300));
        cs_a.push(7); // vlineto
        cs_a.extend_from_slice(&[255, 0x00, 0x01]); // truncated 32-bit operand at EOF!

        let header =
            b"%!PS-AdobeFont-1.0: TolerantT1\n/Encoding StandardEncoding def\ncurrentfile eexec\n";
        let mut priv_plain = vec![0x01, 0x02, 0x03, 0x04];
        priv_plain.extend_from_slice(b"/CharStrings 1 dict dup begin\n");
        let enc = enc_cs(&cs_a);
        priv_plain.extend_from_slice(format!("/A {} RD ", enc.len()).as_bytes());
        priv_plain.extend_from_slice(&enc);
        priv_plain.extend_from_slice(b" ND\nend\n");
        let eexec_bin = encrypt_type1(&priv_plain, EEXEC_KEY);

        // 1. PFB with declared binary segment length larger than remaining bytes (clamped cleanly)
        let mut trunc_pfb = Vec::new();
        trunc_pfb.extend_from_slice(&[0x80, 0x01]);
        trunc_pfb.extend_from_slice(&(header.len() as u32).to_le_bytes());
        trunc_pfb.extend_from_slice(header);
        trunc_pfb.extend_from_slice(&[0x80, 0x02]);
        trunc_pfb.extend_from_slice(&((eexec_bin.len() + 500) as u32).to_le_bytes());
        trunc_pfb.extend_from_slice(&eexec_bin);

        let font1 = Type1Font::parse(&trunc_pfb).unwrap();
        let o1 = font1
            .glyph_outline_by_name("A", &Budget::default())
            .unwrap();
        assert!((o1.advance_width - 500.0).abs() < 1e-6);
        assert!(!o1.path.is_empty());

        // 2. PFB with corrupt/missing second 0x80 marker (falls back cleanly to PFA/raw)
        let mut bad_marker_pfb = Vec::new();
        bad_marker_pfb.extend_from_slice(&[0x80, 0x01]);
        bad_marker_pfb.extend_from_slice(&(header.len() as u32).to_le_bytes());
        bad_marker_pfb.extend_from_slice(header);
        bad_marker_pfb.extend_from_slice(&eexec_bin); // missing 0x80 0x02 header!

        let font2 = Type1Font::parse(&bad_marker_pfb).unwrap();
        let o2 = font2
            .glyph_outline_by_name("A", &Budget::default())
            .unwrap();
        assert!(!o2.path.is_empty());
    }

    #[test]
    fn type1_len_iv_zero_decrypts_and_negative_one_skips_decryption() {
        // Simple square glyph: hsbw(0, 500) rmoveto(0, 0) hlineto(200) vlineto(300) closepath endchar
        let mut cs_a = Vec::new();
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.extend_from_slice(&t1_int(500));
        cs_a.push(13);
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.push(21);
        cs_a.extend_from_slice(&t1_int(200));
        cs_a.push(6);
        cs_a.extend_from_slice(&t1_int(300));
        cs_a.push(7);
        cs_a.push(9);
        cs_a.push(14);

        let header =
            b"%!PS-AdobeFont-1.0: LenIvTest\n/Encoding StandardEncoding def\ncurrentfile eexec\n";

        // 1. `/lenIV 0 def`: encrypted with CHARSTRING_KEY and 0 prefix bytes!
        let enc_zero = encrypt_type1(&cs_a, CHARSTRING_KEY);
        let mut priv0 = vec![0x11, 0x22, 0x33, 0x44];
        priv0.extend_from_slice(b"dup /Private 8 dict dup begin\n/lenIV 0 def\n");
        priv0.extend_from_slice(b"/CharStrings 1 dict dup begin\n");
        priv0.extend_from_slice(format!("/A {} -| ", enc_zero.len()).as_bytes());
        priv0.extend_from_slice(&enc_zero);
        priv0.extend_from_slice(b"|-\nend def\n");
        let mut pfa0 = header.to_vec();
        pfa0.extend_from_slice(&encrypt_type1(&priv0, EEXEC_KEY));

        let font0 = Type1Font::parse(&pfa0).unwrap();
        let o0 = font0
            .glyph_outline_by_name("A", &Budget::default())
            .unwrap();
        assert!((o0.advance_width - 500.0).abs() < 1e-6);
        assert!(!o0.path.is_empty());

        // 2. `/lenIV -1 def`: unencrypted raw charstring bytes!
        let mut priv_neg = vec![0x11, 0x22, 0x33, 0x44];
        priv_neg.extend_from_slice(b"dup /Private 8 dict dup begin\n/lenIV -1 def\n");
        priv_neg.extend_from_slice(b"/CharStrings 1 dict dup begin\n");
        priv_neg.extend_from_slice(format!("/A {} RD ", cs_a.len()).as_bytes());
        priv_neg.extend_from_slice(&cs_a);
        priv_neg.extend_from_slice(b" ND\nend def\n");
        let mut pfa_neg = header.to_vec();
        pfa_neg.extend_from_slice(&encrypt_type1(&priv_neg, EEXEC_KEY));

        let font_neg = Type1Font::parse(&pfa_neg).unwrap();
        let o_neg = font_neg
            .glyph_outline_by_name("A", &Budget::default())
            .unwrap();
        assert!((o_neg.advance_width - 500.0).abs() < 1e-6);
        assert!(!o_neg.path.is_empty());
    }

    #[test]
    fn type1_duplicate_subrs_hires_switch_preserves_primary_subrs() {
        // Real subr 0 draws a box; second stub `/Subrs` replaces subr 0 with just `return`.
        let mut real_subr = Vec::new();
        real_subr.extend_from_slice(&t1_int(400));
        real_subr.push(6); // hlineto
        real_subr.extend_from_slice(&t1_int(400));
        real_subr.push(7); // vlineto
        real_subr.extend_from_slice(&t1_int(-400));
        real_subr.push(6); // hlineto
        real_subr.push(9); // closepath
        real_subr.push(11); // return

        let stub_subr = vec![11u8]; // return only

        let mut cs_a = Vec::new();
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.extend_from_slice(&t1_int(500));
        cs_a.push(13); // hsbw
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.push(21); // rmoveto
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.push(10); // callsubr 0
        cs_a.push(14); // endchar

        let enc_real = enc_cs(&real_subr);
        let enc_stub = enc_cs(&stub_subr);
        let enc_a = enc_cs(&cs_a);

        let header =
            b"%!PS-AdobeFont-1.0: HiResTest\n/Encoding StandardEncoding def\ncurrentfile eexec\n";
        let mut priv_plain = vec![0xAA, 0xBB, 0xCC, 0xDD];
        priv_plain
            .extend_from_slice(b"dup /Private 8 dict dup begin\n/lenIV 4 def\n/Subrs 1 array\n");
        priv_plain.extend_from_slice(format!("dup 0 {} -| ", enc_real.len()).as_bytes());
        priv_plain.extend_from_slice(&enc_real);
        priv_plain.extend_from_slice(b" |\nnoaccess put\nhires {pop pop fsmkr restore}{userdict /fsmkr save put} ifelse\n/Subrs 1 array\n");
        priv_plain.extend_from_slice(format!("dup 0 {} -| ", enc_stub.len()).as_bytes());
        priv_plain.extend_from_slice(&enc_stub);
        priv_plain.extend_from_slice(b" |\nnoaccess put\nhires not {pop pop fsmkr restore} if\nend readonly put\n/CharStrings 1 dict dup begin\n");
        priv_plain.extend_from_slice(format!("/A {} -| ", enc_a.len()).as_bytes());
        priv_plain.extend_from_slice(&enc_a);
        priv_plain.extend_from_slice(b" |-\nend def\n");

        let mut pfa = header.to_vec();
        pfa.extend_from_slice(&encrypt_type1(&priv_plain, EEXEC_KEY));

        let font = Type1Font::parse(&pfa).unwrap();
        let outline = font.glyph_outline_by_name("A", &Budget::default()).unwrap();
        assert!(!outline.path.is_empty());
        assert!(outline.path.verbs.len() >= 4);
    }

    #[test]
    fn type1_subrs_with_noaccess_put_and_paren_bytes_parses_all_subrs_and_charstrings() {
        // Reproduces Bitstream Type 1 fonts (e.g. 0760413.pdf) where each Subr ends with
        // `noaccess put` and the `/Subrs` array ends with `noaccess def`. Subr 1's encrypted
        // binary bytes deliberately include an unmatched `(` byte: if `/Subrs` broke early on
        // `noaccess`, the outer tokenizer would swallow `/CharStrings` inside the `(` literal.
        let subr0 = vec![11u8]; // return
        let mut subr1 = Vec::new();
        subr1.extend_from_slice(&t1_int(300));
        subr1.push(6); // hlineto
        subr1.extend_from_slice(&t1_int(500));
        subr1.push(7); // vlineto
        subr1.extend_from_slice(&t1_int(-300));
        subr1.push(6); // hlineto
        subr1.push(9); // closepath
        subr1.push(11); // return

        // Choose a lenIV prefix for subr1 whose encrypted byte 0 is `b'('` (0x28), guaranteeing
        // an unmatched `(` in the raw binary payload.
        let first_plain = b'(' ^ ((CHARSTRING_KEY >> 8) as u8);
        let mut subr1_plain = vec![first_plain, 0x01, 0x02, 0x03];
        subr1_plain.extend_from_slice(&subr1);
        let enc_subr1 = encrypt_type1(&subr1_plain, CHARSTRING_KEY);
        assert_eq!(enc_subr1[0], b'(');

        let enc_subr0 = enc_cs(&subr0);

        let mut cs_a = Vec::new();
        cs_a.extend_from_slice(&t1_int(20));
        cs_a.extend_from_slice(&t1_int(550));
        cs_a.push(13); // hsbw
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.extend_from_slice(&t1_int(0));
        cs_a.push(21); // rmoveto
        cs_a.extend_from_slice(&t1_int(1));
        cs_a.push(10); // callsubr 1
        cs_a.push(14); // endchar
        let enc_a = enc_cs(&cs_a);

        let header =
            b"%!PS-AdobeFont-1.0: BitstreamNoaccess\n/Encoding StandardEncoding def\ncurrentfile eexec\n";
        let mut priv_plain = vec![0x11, 0x22, 0x33, 0x44];
        priv_plain
            .extend_from_slice(b"dup /Private 10 dict dup begin\n/lenIV 4 def\n/Subrs 2 array\n");
        priv_plain.extend_from_slice(format!("dup 0 {} RD ", enc_subr0.len()).as_bytes());
        priv_plain.extend_from_slice(&enc_subr0);
        priv_plain.extend_from_slice(b" noaccess put\n");
        priv_plain.extend_from_slice(format!("dup 1 {} RD ", enc_subr1.len()).as_bytes());
        priv_plain.extend_from_slice(&enc_subr1);
        priv_plain.extend_from_slice(b" noaccess put\nnoaccess def\nend noaccess put\n");
        priv_plain.extend_from_slice(b"dup /CharStrings 1 dict dup begin\n");
        priv_plain.extend_from_slice(format!("/A {} RD ", enc_a.len()).as_bytes());
        priv_plain.extend_from_slice(&enc_a);
        priv_plain.extend_from_slice(b" ND\nend\n");

        let mut pfa = header.to_vec();
        pfa.extend_from_slice(&encrypt_type1(&priv_plain, EEXEC_KEY));

        let font = Type1Font::parse(&pfa).unwrap();
        assert_eq!(font.num_glyphs(), 1);
        let outline = font.glyph_outline_by_name("A", &Budget::default()).unwrap();
        assert!((outline.advance_width - 550.0).abs() < 1e-6);
        let b = outline.path.bounds().unwrap();
        assert!((b.x0 - 20.0).abs() < 1e-6);
        assert!((b.x1 - 320.0).abs() < 1e-6);
        assert!((b.y1 - 500.0).abs() < 1e-6);
    }
}
