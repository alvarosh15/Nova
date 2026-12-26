//! Adobe Compact Font Format (CFF / Type 1C & OpenType `CFF ` table) parser and
//! Type 2 Charstring interpreter per Adobe Tech Notes #5176 and #5177.
//!
//! Hostile safety guarantees:
//! - Every INDEX offset array is strictly validated to be `>= 1`, monotonically non-decreasing,
//!   and within buffer bounds (disordered or out-of-bounds INDEXes immediately return `Err`).
//! - Subroutine call depth is capped at 10 (per TN #5177 §2.3) AND total charstring operator
//!   execution count is strictly budgeted (`max_ops`, default 100_000 per glyph) so exponential
//!   subroutine trees (`30^9`) terminate cleanly with `NovaError::LimitExceeded`.

use crate::GlyphOutline;
use crate::encoding::StandardEncodingKind;
use nova_core::path::Path;
use nova_core::{Budget, Matrix, NovaError, NovaResult};
use std::borrow::Cow;
use std::collections::HashMap;

const MAX_CFF_SUBR_DEPTH: usize = 10;
const MAX_CFF_STACK: usize = 64;
const MAX_CFF_DEFAULT_OPS: usize = 100_000;
const MAX_CFF_VERBS: usize = 100_000;
const MAX_CFF_SEAC_DEPTH: usize = 4;
const MAX_REAL_NIBBLES: usize = 64;

/// Parsed CFF INDEX storing validated `(start, end)` byte ranges into the CFF buffer.
#[derive(Debug, Clone, Default)]
struct CffIndex {
    ranges: Vec<(usize, usize)>,
}

impl CffIndex {
    fn len(&self) -> usize {
        self.ranges.len()
    }

    fn get<'a>(&self, data: &'a [u8], idx: usize) -> Option<&'a [u8]> {
        let &(start, end) = self.ranges.get(idx)?;
        data.get(start..end)
    }

    fn subr_bias(&self) -> i32 {
        let count = self.ranges.len();
        if count < 1240 {
            107
        } else if count < 33900 {
            1131
        } else {
            32768
        }
    }
}

#[derive(Debug, Clone)]
struct PrivateDictData {
    default_width_x: f64,
    nominal_width_x: f64,
    local_subrs: CffIndex,
}

impl Default for PrivateDictData {
    fn default() -> Self {
        Self {
            default_width_x: 0.0,
            nominal_width_x: 0.0,
            local_subrs: CffIndex::default(),
        }
    }
}

#[derive(Debug, Clone)]
struct FontDictEntry {
    font_matrix: Option<Matrix>,
    private: PrivateDictData,
}

#[derive(Debug, Clone)]
enum FdSelect {
    Format0(Vec<u8>),
    Format3 {
        ranges: Vec<(u16, u8)>,
        sentinel: u16,
    },
}

impl FdSelect {
    fn fd_index(&self, gid: u16) -> Option<usize> {
        match self {
            Self::Format0(fds) => fds.get(gid as usize).map(|&b| usize::from(b)),
            Self::Format3 { ranges, sentinel } => {
                if gid >= *sentinel || ranges.is_empty() {
                    return None;
                }
                let pos = ranges.partition_point(|&(first, _)| first <= gid);
                if pos == 0 {
                    return None;
                }
                Some(usize::from(ranges[pos - 1].1))
            }
        }
    }
}

/// Parsed Adobe CFF / Type 1C font (both name-keyed and CID-keyed).
#[derive(Debug, Clone)]
pub struct CffFont {
    data: Vec<u8>,
    pub font_name: String,
    pub font_matrix: Matrix,
    has_explicit_top_matrix: bool,
    pub font_bbox: [f64; 4],
    pub is_cid: bool,
    ros: Option<(String, String, i32)>,
    global_subrs: CffIndex,
    charstrings: CffIndex,
    strings: CffIndex,
    private: PrivateDictData,
    fd_array: Vec<FontDictEntry>,
    fd_select: Option<FdSelect>,
    /// For non-CID fonts: GID -> SID. For CID fonts: GID -> CID.
    charset: Vec<u16>,
    /// Reverse lookup for non-CID fonts: glyph name -> GID.
    name_to_gid: HashMap<Cow<'static, str>, u16>,
    /// Reverse lookup for CID fonts: CID -> GID.
    cid_to_gid: HashMap<u16, u16>,
    /// Built-in CFF Encoding (for non-CID fonts): 8-bit char code -> GID.
    encoding: Box<[u16; 256]>,
}

impl CffFont {
    /// Parses a standalone CFF / Type 1C stream or an OpenType `CFF ` table payload.
    pub fn parse(data: &[u8]) -> NovaResult<Self> {
        Self::parse_owned(data.to_vec())
    }

    /// Parses an owned CFF byte buffer without an extra copy.
    pub(crate) fn parse_owned(data: Vec<u8>) -> NovaResult<Self> {
        let slice = data.as_slice();
        if slice.len() < 4 {
            return Err(NovaError::Font("CFF data too short for header".into()));
        }
        let major = slice[0];
        let hdr_size = usize::from(slice[2]);
        let off_size = slice[3];
        if major != 1 {
            return Err(NovaError::Font(format!(
                "unsupported CFF major version {major}"
            )));
        }
        if hdr_size < 4 || hdr_size > slice.len() {
            return Err(NovaError::Font("invalid CFF header size".into()));
        }
        if !(1..=4).contains(&off_size) {
            return Err(NovaError::Font("invalid CFF header offSize".into()));
        }

        // 1. Name INDEX
        let (name_index, pos) = parse_index(slice, hdr_size)?;
        if name_index.len() == 0 {
            return Err(NovaError::Font("empty CFF Name INDEX".into()));
        }
        let font_name = name_index
            .get(slice, 0)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();

        // 2. Top DICT INDEX
        let (top_dict_index, pos) = parse_index(slice, pos)?;
        let top_dict_bytes = top_dict_index
            .get(slice, 0)
            .ok_or_else(|| NovaError::Font("empty CFF Top DICT INDEX".into()))?;

        // 3. String INDEX
        let (strings, pos) = parse_index(slice, pos)?;

        // 4. Global Subr INDEX
        let (global_subrs, _) = parse_index(slice, pos)?;

        // Parse Top DICT
        let top = parse_top_dict(top_dict_bytes)?;
        let charstrings_offset = top
            .charstrings_offset
            .ok_or_else(|| NovaError::Font("CFF Top DICT missing CharStrings offset".into()))?;
        let (charstrings, _) = parse_index(slice, charstrings_offset)?;
        let num_glyphs = charstrings.len();
        if num_glyphs == 0 {
            return Err(NovaError::Font("CFF CharStrings INDEX is empty".into()));
        }

        // Parse Private DICT (non-CID or top-level fallback)
        let private = if let Some((size, offset)) = top.private {
            parse_private_dict(slice, offset, size)?
        } else {
            PrivateDictData::default()
        };

        // Parse CID FDArray & FDSelect if CID-keyed
        let mut fd_array = Vec::new();
        let mut fd_select = None;
        if top.is_cid {
            if let Some(fd_arr_off) = top.fd_array_offset {
                let (fd_idx, _) = parse_index(slice, fd_arr_off)?;
                fd_array.reserve(fd_idx.len());
                for i in 0..fd_idx.len() {
                    let fd_bytes = fd_idx.get(slice, i).unwrap_or(&[]);
                    let fd_top = parse_top_dict(fd_bytes)?;
                    let fd_priv = if let Some((size, offset)) = fd_top.private {
                        parse_private_dict(slice, offset, size)?
                    } else {
                        PrivateDictData::default()
                    };
                    fd_array.push(FontDictEntry {
                        font_matrix: fd_top.font_matrix,
                        private: fd_priv,
                    });
                }
            }
            if let Some(fd_sel_off) = top.fd_select_offset {
                fd_select = Some(parse_fd_select(slice, fd_sel_off, num_glyphs)?);
            }
        }

        // Parse Charset
        let charset = parse_charset(slice, top.charset_offset, num_glyphs, top.is_cid)?;

        // Build reverse lookups
        let mut name_to_gid: HashMap<Cow<'static, str>, u16> = HashMap::new();
        let mut cid_to_gid = HashMap::new();
        if top.is_cid {
            let is_identity = charset
                .iter()
                .enumerate()
                .all(|(gid, &cid)| usize::from(cid) == gid);
            if !is_identity {
                cid_to_gid.reserve(charset.len());
                for (gid, &cid) in charset.iter().enumerate() {
                    if let Ok(g16) = u16::try_from(gid) {
                        cid_to_gid.entry(cid).or_insert(g16);
                    }
                }
            }
        } else {
            name_to_gid.reserve(charset.len());
            for (gid, &sid) in charset.iter().enumerate() {
                if let (Ok(g16), Some(name)) =
                    (u16::try_from(gid), sid_to_cow_static(slice, &strings, sid))
                {
                    name_to_gid.entry(name).or_insert(g16);
                }
            }
        }

        // Parse Encoding (for non-CID fonts)
        let encoding = if !top.is_cid {
            parse_encoding(
                slice,
                top.encoding_offset,
                num_glyphs,
                &name_to_gid,
                &strings,
            )?
        } else {
            Box::new([0u16; 256])
        };

        let ros = top.ros_sids.map(|(reg_sid, ord_sid, sup)| {
            let reg = sid_to_cow_static(slice, &strings, reg_sid)
                .map(|c| c.into_owned())
                .unwrap_or_default();
            let ord = sid_to_cow_static(slice, &strings, ord_sid)
                .map(|c| c.into_owned())
                .unwrap_or_default();
            (reg, ord, sup)
        });

        Ok(Self {
            data,
            font_name,
            font_matrix: top
                .font_matrix
                .unwrap_or_else(|| Matrix::new(0.001, 0.0, 0.0, 0.001, 0.0, 0.0)),
            has_explicit_top_matrix: top.font_matrix.is_some(),
            font_bbox: top.font_bbox,
            is_cid: top.is_cid,
            ros,
            global_subrs,
            charstrings,
            strings,
            private,
            fd_array,
            fd_select,
            charset,
            name_to_gid,
            cid_to_gid,
            encoding,
        })
    }

    /// Returns the CID font's `(Registry, Ordering, Supplement)` if CID-keyed.
    pub fn ros(&self) -> Option<(&str, &str, i32)> {
        self.ros
            .as_ref()
            .map(|(r, o, s)| (r.as_str(), o.as_str(), *s))
    }

    /// Returns the CID character collection Ordering (e.g. `"Japan1"`, `"GB1"`) if CID-keyed.
    pub fn cid_ordering(&self) -> Option<&str> {
        self.ros.as_ref().map(|(_, o, _)| o.as_str())
    }

    /// Number of glyphs in the CharStrings INDEX.
    pub fn num_glyphs(&self) -> usize {
        self.charstrings.len()
    }

    /// Effective `units_per_em` derived from `FontMatrix`.
    pub fn units_per_em(&self) -> f64 {
        let sx = self.font_matrix.a.abs();
        if sx > 1e-12 && sx.is_finite() {
            1.0 / sx
        } else {
            1000.0
        }
    }

    /// Resolves a glyph name to GID (name-keyed CFF).
    pub fn glyph_id_for_name(&self, name: &str) -> Option<u16> {
        self.name_to_gid.get(name).copied()
    }

    /// Resolves an 8-bit character code using the CFF's internal Encoding.
    pub fn glyph_id_for_code(&self, code: u8) -> u16 {
        self.encoding[code as usize]
    }

    /// Resolves a CID to GID (CID-keyed CFF), falling back to identity GID == CID when
    /// the font is non-CID or its charset is identity/absent.
    pub fn glyph_id_for_cid(&self, cid: u16) -> Option<u16> {
        if self.is_cid && !self.cid_to_gid.is_empty() {
            self.cid_to_gid.get(&cid).copied()
        } else {
            (usize::from(cid) < self.num_glyphs()).then_some(cid)
        }
    }

    /// Returns the glyph name for a GID (non-CID CFF).
    pub fn glyph_name(&self, gid: u16) -> Option<String> {
        if self.is_cid {
            return None;
        }
        let sid = *self.charset.get(gid as usize)?;
        sid_to_string(&self.data, &self.strings, sid).map(|c| c.into_owned())
    }

    /// Extracts the cubic Bézier outline and advance width for `gid`.
    pub fn glyph_outline(&self, gid: u16, budget: &Budget) -> NovaResult<GlyphOutline> {
        let mut path = Path::new();
        let mut visited_seac = [0u16; MAX_CFF_SEAC_DEPTH + 1];
        visited_seac[0] = gid;
        let mut state = Type2State {
            font: self,
            path: &mut path,
            stack: [0.0; MAX_CFF_STACK],
            stack_len: 0,
            transient: [0.0; 32],
            cur_x: 0.0,
            cur_y: 0.0,
            has_open_subpath: false,
            have_width: false,
            width: None,
            num_stems: 0,
            ops_used: 0,
            max_ops: budget.max_ps_ops.min(MAX_CFF_DEFAULT_OPS),
            subr_depth: 0,
            seac_depth: 0,
            offset_x: 0.0,
            offset_y: 0.0,
            visited_seac,
            visited_seac_len: 1,
            rng_state: 0x1234_5678,
        };

        let (priv_dict, fd_matrix) = self.private_for_gid(gid);
        let cs = self
            .charstrings
            .get(&self.data, gid as usize)
            .ok_or_else(|| NovaError::Font(format!("CFF glyph id {gid} out of range")))?;

        state.exec_charstring(cs, priv_dict)?;
        if state.has_open_subpath {
            state.path.close();
            state.has_open_subpath = false;
        }

        let advance_width = state.width.unwrap_or(priv_dict.default_width_x);
        // Per CFF spec §18: concatenate FD FontMatrix with Top DICT FontMatrix only when
        // Top DICT explicitly provided a FontMatrix; otherwise an FD FontMatrix (e.g. 0.001)
        // is already the full matrix and must not be scaled a second time by the default 0.001.
        let effective_matrix = match fd_matrix {
            Some(fm) if self.has_explicit_top_matrix => fm.concat(self.font_matrix),
            Some(fm) => fm,
            None => self.font_matrix,
        };
        let units_per_em = {
            let sx = effective_matrix.a.abs();
            if sx > 1e-12 && sx.is_finite() {
                1.0 / sx
            } else {
                1000.0
            }
        };

        Ok(GlyphOutline {
            path,
            advance_width,
            units_per_em,
            font_matrix: Some(effective_matrix),
        })
    }

    fn private_for_gid(&self, gid: u16) -> (&PrivateDictData, Option<Matrix>) {
        if self.is_cid {
            if let Some(ref sel) = self.fd_select
                && let Some(fd_idx) = sel.fd_index(gid)
                && let Some(fd) = self.fd_array.get(fd_idx)
            {
                return (&fd.private, fd.font_matrix);
            }
            if self.fd_select.is_none()
                && let Some(fd) = self.fd_array.first()
            {
                return (&fd.private, fd.font_matrix);
            }
        }
        (&self.private, None)
    }
}

// ============================================================================
// CFF INDEX & DICT Parsers
// ============================================================================

fn parse_index(data: &[u8], offset: usize) -> NovaResult<(CffIndex, usize)> {
    if offset + 2 > data.len() {
        return Err(NovaError::Font("truncated CFF INDEX count".into()));
    }
    let count = usize::from(u16::from_be_bytes([data[offset], data[offset + 1]]));
    if count == 0 {
        return Ok((CffIndex::default(), offset + 2));
    }
    if offset + 3 > data.len() {
        return Err(NovaError::Font("truncated CFF INDEX offSize".into()));
    }
    let off_size = usize::from(data[offset + 2]);
    if !(1..=4).contains(&off_size) {
        return Err(NovaError::Font(format!(
            "invalid CFF INDEX offSize {off_size}"
        )));
    }

    let offsets_start = offset + 3;
    let offsets_bytes = (count + 1)
        .checked_mul(off_size)
        .ok_or_else(|| NovaError::Font("CFF INDEX offset table size overflow".into()))?;
    let data_base = offsets_start
        .checked_add(offsets_bytes)
        .ok_or_else(|| NovaError::Font("CFF INDEX data start overflow".into()))?;
    if data_base > data.len() {
        return Err(NovaError::Font("truncated CFF INDEX offset array".into()));
    }

    // Data offsets in CFF INDEX are 1-based relative to byte (data_base - 1).
    let mut prev_off = read_offset(data, offsets_start, off_size)?;
    if prev_off < 1 {
        return Err(NovaError::Font(
            "invalid CFF INDEX initial offset (< 1)".into(),
        ));
    }

    let mut ranges = Vec::with_capacity(count);
    for i in 1..=count {
        let cur_off = read_offset(data, offsets_start + i * off_size, off_size)?;
        // Strict monotonicity & bounds validation (hostile INDEX guard!).
        if cur_off < prev_off {
            return Err(NovaError::Font(format!(
                "disordered CFF INDEX offsets at entry {i}: {cur_off} < {prev_off}"
            )));
        }
        let start = data_base
            .checked_add(prev_off - 1)
            .ok_or_else(|| NovaError::Font("CFF INDEX slice start overflow".into()))?;
        let end = data_base
            .checked_add(cur_off - 1)
            .ok_or_else(|| NovaError::Font("CFF INDEX slice end overflow".into()))?;
        if end > data.len() || start > end {
            return Err(NovaError::Font(format!(
                "CFF INDEX slice [{start}..{end}] out of buffer bounds ({})",
                data.len()
            )));
        }
        ranges.push((start, end));
        prev_off = cur_off;
    }

    let end_offset = data_base
        .checked_add(prev_off - 1)
        .ok_or_else(|| NovaError::Font("CFF INDEX end offset overflow".into()))?;
    Ok((CffIndex { ranges }, end_offset))
}

#[inline]
fn read_offset(data: &[u8], pos: usize, off_size: usize) -> NovaResult<usize> {
    if pos + off_size > data.len() {
        return Err(NovaError::Font("CFF offset read out of bounds".into()));
    }
    let mut val = 0usize;
    for i in 0..off_size {
        val = (val << 8) | usize::from(data[pos + i]);
    }
    Ok(val)
}

#[derive(Default)]
struct TopDictParsed {
    charset_offset: usize,
    encoding_offset: usize,
    charstrings_offset: Option<usize>,
    private: Option<(usize, usize)>,
    font_matrix: Option<Matrix>,
    font_bbox: [f64; 4],
    is_cid: bool,
    ros_sids: Option<(u16, u16, i32)>,
    fd_array_offset: Option<usize>,
    fd_select_offset: Option<usize>,
}

fn parse_top_dict(dict: &[u8]) -> NovaResult<TopDictParsed> {
    let mut out = TopDictParsed::default();
    let mut stack: Vec<f64> = Vec::with_capacity(48);
    let mut pos = 0usize;

    while pos < dict.len() {
        let b0 = dict[pos];
        if b0 <= 21 {
            pos += 1;
            let op = if b0 == 12 {
                if pos >= dict.len() {
                    return Err(NovaError::Font(
                        "truncated two-byte CFF DICT operator".into(),
                    ));
                }
                let b1 = dict[pos];
                pos += 1;
                (12u16 << 8) | u16::from(b1)
            } else {
                u16::from(b0)
            };

            match op {
                5 if stack.len() >= 4 => {
                    out.font_bbox = [stack[0], stack[1], stack[2], stack[3]];
                }
                15 if !stack.is_empty() => {
                    out.charset_offset = stack[0].max(0.0) as usize;
                }
                16 if !stack.is_empty() => {
                    out.encoding_offset = stack[0].max(0.0) as usize;
                }
                17 if !stack.is_empty() => {
                    out.charstrings_offset = Some(stack[0].max(0.0) as usize);
                }
                18 if stack.len() >= 2 => {
                    let size = stack[0].max(0.0) as usize;
                    let off = stack[1].max(0.0) as usize;
                    out.private = Some((size, off));
                }
                0x0C07 if stack.len() >= 6 => {
                    out.font_matrix = Some(Matrix::new(
                        stack[0], stack[1], stack[2], stack[3], stack[4], stack[5],
                    ));
                }
                0x0C1E => {
                    // ROS (Registry-Ordering-Supplement) marks CID-keyed CFF.
                    out.is_cid = true;
                    if stack.len() >= 3 {
                        let reg = stack[0].clamp(0.0, f64::from(u16::MAX)) as u16;
                        let ord = stack[1].clamp(0.0, f64::from(u16::MAX)) as u16;
                        let sup = stack[2].clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
                        out.ros_sids = Some((reg, ord, sup));
                    }
                }
                0x0C24 if !stack.is_empty() => {
                    out.fd_array_offset = Some(stack[0].max(0.0) as usize);
                }
                0x0C25 if !stack.is_empty() => {
                    out.fd_select_offset = Some(stack[0].max(0.0) as usize);
                }
                _ => {}
            }
            stack.clear();
        } else {
            let val = read_dict_number(dict, &mut pos)?;
            if stack.len() < 64 {
                stack.push(val);
            }
        }
    }
    Ok(out)
}

fn parse_private_dict(data: &[u8], offset: usize, size: usize) -> NovaResult<PrivateDictData> {
    if size == 0 {
        return Ok(PrivateDictData::default());
    }
    let end = offset
        .checked_add(size)
        .ok_or_else(|| NovaError::Font("CFF Private DICT offset+size overflow".into()))?;
    if end > data.len() {
        return Err(NovaError::Font("CFF Private DICT out of bounds".into()));
    }
    let dict = &data[offset..end];
    let mut out = PrivateDictData::default();
    let mut subrs_rel: Option<usize> = None;
    let mut stack: Vec<f64> = Vec::with_capacity(48);
    let mut pos = 0usize;

    while pos < dict.len() {
        let b0 = dict[pos];
        if b0 <= 21 {
            pos += 1;
            let op = if b0 == 12 {
                if pos >= dict.len() {
                    return Err(NovaError::Font(
                        "truncated two-byte CFF Private DICT operator".into(),
                    ));
                }
                let b1 = dict[pos];
                pos += 1;
                (12u16 << 8) | u16::from(b1)
            } else {
                u16::from(b0)
            };

            match op {
                19 if !stack.is_empty() => {
                    let rel = stack[0];
                    if rel >= 0.0 {
                        subrs_rel = Some(rel as usize);
                    }
                }
                20 if !stack.is_empty() => {
                    out.default_width_x = stack[0];
                }
                21 if !stack.is_empty() => {
                    out.nominal_width_x = stack[0];
                }
                _ => {}
            }
            stack.clear();
        } else {
            let val = read_dict_number(dict, &mut pos)?;
            if stack.len() < 64 {
                stack.push(val);
            }
        }
    }

    if let Some(rel) = subrs_rel {
        let subrs_abs = offset
            .checked_add(rel)
            .ok_or_else(|| NovaError::Font("CFF Local Subrs offset overflow".into()))?;
        let (subrs, _) = parse_index(data, subrs_abs)?;
        out.local_subrs = subrs;
    }

    Ok(out)
}

fn read_dict_number(data: &[u8], pos: &mut usize) -> NovaResult<f64> {
    if *pos >= data.len() {
        return Err(NovaError::Font("unexpected EOF in CFF DICT number".into()));
    }
    let b0 = data[*pos];
    *pos += 1;
    match b0 {
        28 => {
            if *pos + 2 > data.len() {
                return Err(NovaError::Font("truncated CFF 16-bit DICT integer".into()));
            }
            let v = i16::from_be_bytes([data[*pos], data[*pos + 1]]);
            *pos += 2;
            Ok(f64::from(v))
        }
        29 => {
            if *pos + 4 > data.len() {
                return Err(NovaError::Font("truncated CFF 32-bit DICT integer".into()));
            }
            let v =
                i32::from_be_bytes([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);
            *pos += 4;
            Ok(f64::from(v))
        }
        30 => read_cff_real(data, pos),
        32..=246 => Ok(f64::from(i32::from(b0) - 139)),
        247..=250 => {
            if *pos >= data.len() {
                return Err(NovaError::Font(
                    "truncated CFF positive DICT integer".into(),
                ));
            }
            let b1 = data[*pos];
            *pos += 1;
            Ok(f64::from((i32::from(b0) - 247) * 256 + i32::from(b1) + 108))
        }
        251..=254 => {
            if *pos >= data.len() {
                return Err(NovaError::Font(
                    "truncated CFF negative DICT integer".into(),
                ));
            }
            let b1 = data[*pos];
            *pos += 1;
            Ok(f64::from(
                -(i32::from(b0) - 251) * 256 - i32::from(b1) - 108,
            ))
        }
        _ => Err(NovaError::Font(format!("invalid CFF DICT byte {b0}"))),
    }
}

fn read_cff_real(data: &[u8], pos: &mut usize) -> NovaResult<f64> {
    let mut s = String::with_capacity(24);
    let mut nibble_count = 0usize;
    loop {
        if *pos >= data.len() {
            return Err(NovaError::Font("unterminated CFF real operand".into()));
        }
        let byte = data[*pos];
        *pos += 1;
        // Per Adobe TN #5176 §4 Table 5, an even-nibble real always terminates with `0xFF`
        // (high nibble `0xF` padded with low nibble `0xF`), and an odd-nibble real terminates
        // with low nibble `0xF`. Real-world PDFs produced in comma-decimal locales can emit
        // `0xFC` (`(hi << 4) | (',' - '0')`) inside a real operand; treat `0xFC` as `.` and
        // ignore unexpected high-nibble `0xF` when `lo != 0xF` so the DICT stream stays synced.
        if byte == 0xFF {
            return Ok(s.parse::<f64>().unwrap_or(0.0));
        }
        let hi = byte >> 4;
        let lo = byte & 0x0F;
        if hi == 0xF {
            nibble_count += 2;
            if nibble_count > MAX_REAL_NIBBLES {
                return Err(NovaError::Font("CFF real operand too long".into()));
            }
            if byte == 0xFC {
                s.push('.');
            } else {
                push_cff_real_nibble(&mut s, lo);
            }
            continue;
        }
        nibble_count += 1;
        if nibble_count > MAX_REAL_NIBBLES {
            return Err(NovaError::Font("CFF real operand too long".into()));
        }
        push_cff_real_nibble(&mut s, hi);
        if lo == 0xF {
            return Ok(s.parse::<f64>().unwrap_or(0.0));
        }
        nibble_count += 1;
        if nibble_count > MAX_REAL_NIBBLES {
            return Err(NovaError::Font("CFF real operand too long".into()));
        }
        push_cff_real_nibble(&mut s, lo);
    }
}

#[inline]
fn push_cff_real_nibble(s: &mut String, nib: u8) {
    match nib {
        0..=9 => s.push((b'0' + nib) as char),
        0xA => s.push('.'),
        0xB => s.push('E'),
        0xC => s.push_str("E-"),
        0xD => {}
        0xE => s.push('-'),
        _ => {}
    }
}

fn parse_charset(
    data: &[u8],
    offset: usize,
    num_glyphs: usize,
    is_cid: bool,
) -> NovaResult<Vec<u16>> {
    let mut out = Vec::with_capacity(num_glyphs);
    out.push(0); // GID 0 is always .notdef (SID 0 / CID 0)
    if num_glyphs <= 1 {
        return Ok(out);
    }

    if !is_cid {
        match offset {
            0 => {
                // ISOAdobe: SID 1..=228
                for gid in 1..num_glyphs {
                    out.push(if gid <= 228 { gid as u16 } else { 0 });
                }
                return Ok(out);
            }
            1 => {
                for gid in 1..num_glyphs {
                    out.push(*EXPERT_CHARSET.get(gid - 1).unwrap_or(&0));
                }
                return Ok(out);
            }
            2 => {
                for gid in 1..num_glyphs {
                    out.push(*EXPERT_SUBSET_CHARSET.get(gid - 1).unwrap_or(&0));
                }
                return Ok(out);
            }
            _ => {}
        }
    } else if offset == 0 {
        // Default identity CID charset if offset omitted.
        for gid in 1..num_glyphs {
            out.push(u16::try_from(gid).unwrap_or(0));
        }
        return Ok(out);
    }

    if offset >= data.len() {
        return Err(NovaError::Font("CFF charset offset out of bounds".into()));
    }
    let format = data[offset];
    let mut pos = offset + 1;
    match format {
        0 => {
            for _ in 1..num_glyphs {
                if pos + 2 > data.len() {
                    return Err(NovaError::Font("truncated CFF Format 0 charset".into()));
                }
                out.push(u16::from_be_bytes([data[pos], data[pos + 1]]));
                pos += 2;
            }
        }
        1 => {
            while out.len() < num_glyphs {
                if pos + 3 > data.len() {
                    return Err(NovaError::Font("truncated CFF Format 1 charset".into()));
                }
                let first = u16::from_be_bytes([data[pos], data[pos + 1]]);
                let n_left = usize::from(data[pos + 2]);
                pos += 3;
                for i in 0..=n_left {
                    if out.len() >= num_glyphs {
                        break;
                    }
                    out.push(first.wrapping_add(i as u16));
                }
            }
        }
        2 => {
            while out.len() < num_glyphs {
                if pos + 4 > data.len() {
                    return Err(NovaError::Font("truncated CFF Format 2 charset".into()));
                }
                let first = u16::from_be_bytes([data[pos], data[pos + 1]]);
                let n_left = usize::from(u16::from_be_bytes([data[pos + 2], data[pos + 3]]));
                pos += 4;
                for i in 0..=n_left {
                    if out.len() >= num_glyphs {
                        break;
                    }
                    out.push(first.wrapping_add(i as u16));
                }
            }
        }
        _ => {
            return Err(NovaError::Font(format!(
                "unsupported CFF charset format {format}"
            )));
        }
    }
    Ok(out)
}

fn parse_encoding(
    data: &[u8],
    offset: usize,
    num_glyphs: usize,
    name_to_gid: &HashMap<Cow<'static, str>, u16>,
    strings: &CffIndex,
) -> NovaResult<Box<[u16; 256]>> {
    let mut enc = Box::new([0u16; 256]);
    match offset {
        0 => {
            // StandardEncoding
            for (code, slot) in StandardEncodingKind::Standard.table().iter().enumerate() {
                if let Some(name) = slot
                    && let Some(&gid) = name_to_gid.get(*name)
                {
                    enc[code] = gid;
                }
            }
            return Ok(enc);
        }
        1 => {
            // ExpertEncoding
            for (code, slot) in StandardEncodingKind::MacExpert.table().iter().enumerate() {
                if let Some(name) = slot
                    && let Some(&gid) = name_to_gid.get(*name)
                {
                    enc[code] = gid;
                }
            }
            return Ok(enc);
        }
        _ => {}
    }

    if offset >= data.len() {
        return Err(NovaError::Font("CFF encoding offset out of bounds".into()));
    }
    let raw_fmt = data[offset];
    let fmt = raw_fmt & 0x7F;
    let has_supplement = (raw_fmt & 0x80) != 0;
    let mut pos = offset + 1;

    match fmt {
        0 => {
            if pos >= data.len() {
                return Err(NovaError::Font("truncated CFF Format 0 encoding".into()));
            }
            // Some subsetters mistakenly write `nCodes = numGlyphs` instead of `numGlyphs - 1`,
            // placing CharStrings immediately after the `numGlyphs - 1` actual code bytes.
            let raw_n_codes = usize::from(data[pos]);
            pos += 1;
            let n_codes = raw_n_codes.min(num_glyphs.saturating_sub(1));
            if pos + n_codes > data.len() {
                return Err(NovaError::Font(
                    "truncated CFF Format 0 encoding codes".into(),
                ));
            }
            for i in 0..n_codes {
                let code = usize::from(data[pos + i]);
                enc[code] = (i + 1) as u16;
            }
            pos += n_codes;
        }
        1 => {
            if pos >= data.len() {
                return Err(NovaError::Font("truncated CFF Format 1 encoding".into()));
            }
            let n_ranges = usize::from(data[pos]);
            pos += 1;
            let mut gid = 1u16;
            for _ in 0..n_ranges {
                if pos + 2 > data.len() {
                    return Err(NovaError::Font(
                        "truncated CFF Format 1 encoding range".into(),
                    ));
                }
                let first = usize::from(data[pos]);
                let n_left = usize::from(data[pos + 1]);
                pos += 2;
                for j in 0..=n_left {
                    let code = first + j;
                    if code < 256 && usize::from(gid) < num_glyphs {
                        enc[code] = gid;
                    }
                    gid = gid.saturating_add(1);
                }
            }
        }
        _ => {
            return Err(NovaError::Font(format!(
                "unsupported CFF encoding format {fmt}"
            )));
        }
    }

    if has_supplement && pos < data.len() {
        let n_sups = usize::from(data[pos]);
        pos += 1;
        for _ in 0..n_sups {
            if pos + 3 > data.len() {
                break;
            }
            let code = usize::from(data[pos]);
            let sid = u16::from_be_bytes([data[pos + 1], data[pos + 2]]);
            pos += 3;
            if let Some(name) = sid_to_string(data, strings, sid)
                && let Some(&gid) = name_to_gid.get(name.as_ref())
            {
                enc[code] = gid;
            }
        }
    }

    Ok(enc)
}

fn parse_fd_select(data: &[u8], offset: usize, num_glyphs: usize) -> NovaResult<FdSelect> {
    if offset >= data.len() {
        return Err(NovaError::Font("CFF FDSelect offset out of bounds".into()));
    }
    let format = data[offset];
    let pos = offset + 1;
    match format {
        0 => {
            if pos + num_glyphs > data.len() {
                return Err(NovaError::Font("truncated CFF FDSelect Format 0".into()));
            }
            Ok(FdSelect::Format0(data[pos..pos + num_glyphs].to_vec()))
        }
        3 => {
            if pos + 2 > data.len() {
                return Err(NovaError::Font("truncated CFF FDSelect Format 3".into()));
            }
            let n_ranges = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
            let table_end = pos + 2 + n_ranges * 3 + 2;
            if table_end > data.len() {
                return Err(NovaError::Font(
                    "truncated CFF FDSelect Format 3 ranges".into(),
                ));
            }
            let mut ranges = Vec::with_capacity(n_ranges);
            let mut cur = pos + 2;
            let mut prev_first: Option<u16> = None;
            for _ in 0..n_ranges {
                let first = u16::from_be_bytes([data[cur], data[cur + 1]]);
                let fd = data[cur + 2];
                cur += 3;
                if let Some(pf) = prev_first
                    && first <= pf
                {
                    return Err(NovaError::Font(
                        "non-increasing CFF FDSelect Format 3 ranges".into(),
                    ));
                }
                prev_first = Some(first);
                ranges.push((first, fd));
            }
            let sentinel = u16::from_be_bytes([data[cur], data[cur + 1]]);
            Ok(FdSelect::Format3 { ranges, sentinel })
        }
        _ => Err(NovaError::Font(format!(
            "unsupported CFF FDSelect format {format}"
        ))),
    }
}

fn sid_to_string<'a>(data: &'a [u8], strings: &CffIndex, sid: u16) -> Option<Cow<'a, str>> {
    let idx = usize::from(sid);
    if idx < CFF_STANDARD_STRINGS.len() {
        Some(Cow::Borrowed(CFF_STANDARD_STRINGS[idx]))
    } else {
        strings
            .get(data, idx - CFF_STANDARD_STRINGS.len())
            .map(String::from_utf8_lossy)
    }
}

fn sid_to_cow_static(data: &[u8], strings: &CffIndex, sid: u16) -> Option<Cow<'static, str>> {
    let idx = usize::from(sid);
    if idx < CFF_STANDARD_STRINGS.len() {
        Some(Cow::Borrowed(CFF_STANDARD_STRINGS[idx]))
    } else {
        strings
            .get(data, idx - CFF_STANDARD_STRINGS.len())
            .map(|b| Cow::Owned(String::from_utf8_lossy(b).into_owned()))
    }
}

// ============================================================================
// Type 2 Charstring Interpreter (Adobe TN #5177)
// ============================================================================

struct Type2State<'a> {
    font: &'a CffFont,
    path: &'a mut Path,
    stack: [f64; MAX_CFF_STACK],
    stack_len: usize,
    transient: [f64; 32],
    cur_x: f64,
    cur_y: f64,
    has_open_subpath: bool,
    have_width: bool,
    width: Option<f64>,
    num_stems: usize,
    ops_used: usize,
    max_ops: usize,
    subr_depth: usize,
    seac_depth: usize,
    offset_x: f64,
    offset_y: f64,
    visited_seac: [u16; MAX_CFF_SEAC_DEPTH + 1],
    visited_seac_len: usize,
    rng_state: u32,
}

impl<'a> Type2State<'a> {
    #[inline]
    fn tick_op(&mut self) -> NovaResult<()> {
        self.ops_used += 1;
        if self.ops_used > self.max_ops {
            return Err(NovaError::LimitExceeded(
                "CFF Type 2 charstring execution op budget exceeded".into(),
            ));
        }
        if self.path.verbs.len() > MAX_CFF_VERBS {
            return Err(NovaError::LimitExceeded(
                "CFF glyph path verb count exceeded budget".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    fn push(&mut self, v: f64) -> NovaResult<()> {
        if self.stack_len >= MAX_CFF_STACK {
            return Err(NovaError::LimitExceeded(
                "CFF Type 2 operand stack overflow".into(),
            ));
        }
        self.stack[self.stack_len] = v;
        self.stack_len += 1;
        Ok(())
    }

    #[inline]
    fn pop(&mut self) -> NovaResult<f64> {
        if self.stack_len == 0 {
            return Err(NovaError::Font("CFF Type 2 operand stack underflow".into()));
        }
        self.stack_len -= 1;
        Ok(self.stack[self.stack_len])
    }

    #[inline]
    fn clear_stack(&mut self) {
        self.stack_len = 0;
    }

    fn consume_optional_width(&mut self, priv_dict: &PrivateDictData, has_extra: bool) {
        if !self.have_width {
            self.have_width = true;
            if has_extra && self.stack_len > 0 {
                let delta = self.stack[0];
                self.stack.copy_within(1..self.stack_len, 0);
                self.stack_len -= 1;
                if self.seac_depth == 0 {
                    self.width = Some(priv_dict.nominal_width_x + delta);
                }
            }
        }
    }

    fn move_rel(&mut self, dx: f64, dy: f64) {
        if self.has_open_subpath {
            self.path.close();
        }
        self.cur_x += dx;
        self.cur_y += dy;
        self.path
            .move_to(self.cur_x + self.offset_x, self.cur_y + self.offset_y);
        self.has_open_subpath = true;
    }

    fn line_rel(&mut self, dx: f64, dy: f64) {
        self.cur_x += dx;
        self.cur_y += dy;
        self.path
            .line_to(self.cur_x + self.offset_x, self.cur_y + self.offset_y);
        self.has_open_subpath = true;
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
        self.has_open_subpath = true;
    }

    fn exec_charstring(&mut self, code: &[u8], priv_dict: &PrivateDictData) -> NovaResult<bool> {
        let mut pos = 0usize;
        while pos < code.len() {
            self.tick_op()?;
            let b0 = code[pos];
            pos += 1;

            match b0 {
                // Numbers
                28 => {
                    if pos + 2 > code.len() {
                        return Err(NovaError::Font("truncated Type 2 i16 operand".into()));
                    }
                    let v = i16::from_be_bytes([code[pos], code[pos + 1]]);
                    pos += 2;
                    self.push(f64::from(v))?;
                }
                32..=246 => {
                    self.push(f64::from(i32::from(b0) - 139))?;
                }
                247..=250 => {
                    if pos >= code.len() {
                        return Err(NovaError::Font("truncated Type 2 positive operand".into()));
                    }
                    let b1 = code[pos];
                    pos += 1;
                    self.push(f64::from((i32::from(b0) - 247) * 256 + i32::from(b1) + 108))?;
                }
                251..=254 => {
                    if pos >= code.len() {
                        return Err(NovaError::Font("truncated Type 2 negative operand".into()));
                    }
                    let b1 = code[pos];
                    pos += 1;
                    self.push(f64::from(
                        -(i32::from(b0) - 251) * 256 - i32::from(b1) - 108,
                    ))?;
                }
                255 => {
                    if pos + 4 > code.len() {
                        return Err(NovaError::Font("truncated Type 2 fixed operand".into()));
                    }
                    let raw = i32::from_be_bytes([
                        code[pos],
                        code[pos + 1],
                        code[pos + 2],
                        code[pos + 3],
                    ]);
                    pos += 4;
                    self.push(f64::from(raw) / 65536.0)?;
                }

                // Stems: hstem (1), vstem (3), hstemhm (18), vstemhm (23)
                1 | 3 | 18 | 23 => {
                    let has_width = self.stack_len % 2 == 1;
                    self.consume_optional_width(priv_dict, has_width);
                    self.num_stems = self.num_stems.saturating_add(self.stack_len / 2);
                    self.clear_stack();
                }

                // hintmask (19), cntrmask (20)
                19 | 20 => {
                    let has_width = self.stack_len % 2 == 1;
                    self.consume_optional_width(priv_dict, has_width);
                    self.num_stems = self.num_stems.saturating_add(self.stack_len / 2);
                    self.clear_stack();
                    let mask_bytes = self.num_stems.div_ceil(8);
                    if pos + mask_bytes > code.len() {
                        return Err(NovaError::Font("truncated Type 2 hintmask bytes".into()));
                    }
                    pos += mask_bytes;
                }

                // vmoveto (4)
                4 => {
                    let has_width = self.stack_len > 1;
                    self.consume_optional_width(priv_dict, has_width);
                    if self.stack_len > 0 {
                        let dy = self.stack[self.stack_len - 1];
                        self.move_rel(0.0, dy);
                    }
                    self.clear_stack();
                }

                // rlineto (5)
                5 => {
                    let n = self.stack_len;
                    let mut i = 0;
                    while i + 1 < n {
                        self.line_rel(self.stack[i], self.stack[i + 1]);
                        i += 2;
                    }
                    self.clear_stack();
                }

                // hlineto (6)
                6 => {
                    let n = self.stack_len;
                    let mut horiz = true;
                    for i in 0..n {
                        let v = self.stack[i];
                        if horiz {
                            self.line_rel(v, 0.0);
                        } else {
                            self.line_rel(0.0, v);
                        }
                        horiz = !horiz;
                    }
                    self.clear_stack();
                }

                // vlineto (7)
                7 => {
                    let n = self.stack_len;
                    let mut horiz = false;
                    for i in 0..n {
                        let v = self.stack[i];
                        if horiz {
                            self.line_rel(v, 0.0);
                        } else {
                            self.line_rel(0.0, v);
                        }
                        horiz = !horiz;
                    }
                    self.clear_stack();
                }

                // rrcurveto (8)
                8 => {
                    let n = self.stack_len;
                    let mut i = 0;
                    while i + 5 < n {
                        self.curve_rel(
                            self.stack[i],
                            self.stack[i + 1],
                            self.stack[i + 2],
                            self.stack[i + 3],
                            self.stack[i + 4],
                            self.stack[i + 5],
                        );
                        i += 6;
                    }
                    self.clear_stack();
                }

                // callsubr (10)
                10 => {
                    let subr_num = self.pop()? as i32;
                    if self.subr_depth >= MAX_CFF_SUBR_DEPTH {
                        return Err(NovaError::LimitExceeded(
                            "CFF local subr call depth exceeded (max 10)".into(),
                        ));
                    }
                    let idx = subr_num + priv_dict.local_subrs.subr_bias();
                    if idx < 0 {
                        return Err(NovaError::Font("negative CFF local subr index".into()));
                    }
                    let subr = priv_dict
                        .local_subrs
                        .get(&self.font.data, idx as usize)
                        .ok_or_else(|| {
                            NovaError::Font(format!("CFF local subr index {idx} out of range"))
                        })?;
                    self.subr_depth += 1;
                    let ended = self.exec_charstring(subr, priv_dict)?;
                    self.subr_depth -= 1;
                    if ended {
                        return Ok(true);
                    }
                }

                // return (11)
                11 => {
                    return Ok(false);
                }

                // escape two-byte operators (12 xx)
                12 => {
                    if pos >= code.len() {
                        return Err(NovaError::Font("truncated Type 2 escape operator".into()));
                    }
                    let b1 = code[pos];
                    pos += 1;
                    self.exec_escape_op(b1)?;
                }

                // endchar (14)
                14 => {
                    let has_width = self.stack_len == 1 || self.stack_len == 5;
                    self.consume_optional_width(priv_dict, has_width);
                    if self.has_open_subpath {
                        self.path.close();
                        self.has_open_subpath = false;
                    }
                    if self.stack_len >= 4 {
                        // Deprecated seac-style endchar: [width] adx ady bchar achar
                        let n = self.stack_len;
                        let adx = self.stack[n - 4];
                        let ady = self.stack[n - 3];
                        let bchar = self.stack[n - 2] as u8;
                        let achar = self.stack[n - 1] as u8;
                        self.clear_stack();
                        self.exec_seac(adx, ady, bchar, achar)?;
                    } else {
                        self.clear_stack();
                    }
                    return Ok(true);
                }

                // rmoveto (21)
                21 => {
                    let has_width = self.stack_len > 2;
                    self.consume_optional_width(priv_dict, has_width);
                    let n = self.stack_len;
                    if n >= 2 {
                        let dx = self.stack[n - 2];
                        let dy = self.stack[n - 1];
                        self.move_rel(dx, dy);
                    }
                    self.clear_stack();
                }

                // hmoveto (22)
                22 => {
                    let has_width = self.stack_len > 1;
                    self.consume_optional_width(priv_dict, has_width);
                    if self.stack_len > 0 {
                        let dx = self.stack[self.stack_len - 1];
                        self.move_rel(dx, 0.0);
                    }
                    self.clear_stack();
                }

                // rcurveline (24)
                24 => {
                    let n = self.stack_len;
                    if n >= 2 {
                        let curve_end = n - 2;
                        let mut i = 0;
                        while i + 5 < curve_end {
                            self.curve_rel(
                                self.stack[i],
                                self.stack[i + 1],
                                self.stack[i + 2],
                                self.stack[i + 3],
                                self.stack[i + 4],
                                self.stack[i + 5],
                            );
                            i += 6;
                        }
                        self.line_rel(self.stack[curve_end], self.stack[curve_end + 1]);
                    }
                    self.clear_stack();
                }

                // rlinecurve (25)
                25 => {
                    let n = self.stack_len;
                    if n >= 6 {
                        let line_end = n - 6;
                        let mut i = 0;
                        while i + 1 < line_end {
                            self.line_rel(self.stack[i], self.stack[i + 1]);
                            i += 2;
                        }
                        self.curve_rel(
                            self.stack[line_end],
                            self.stack[line_end + 1],
                            self.stack[line_end + 2],
                            self.stack[line_end + 3],
                            self.stack[line_end + 4],
                            self.stack[line_end + 5],
                        );
                    }
                    self.clear_stack();
                }

                // vvcurveto (26)
                26 => {
                    let n = self.stack_len;
                    let mut i = 0;
                    let mut dx1 = if n % 4 == 1 {
                        i = 1;
                        self.stack[0]
                    } else {
                        0.0
                    };
                    while i + 3 < n {
                        self.curve_rel(
                            dx1,
                            self.stack[i],
                            self.stack[i + 1],
                            self.stack[i + 2],
                            0.0,
                            self.stack[i + 3],
                        );
                        dx1 = 0.0;
                        i += 4;
                    }
                    self.clear_stack();
                }

                // hhcurveto (27)
                27 => {
                    let n = self.stack_len;
                    let mut i = 0;
                    let mut dy1 = if n % 4 == 1 {
                        i = 1;
                        self.stack[0]
                    } else {
                        0.0
                    };
                    while i + 3 < n {
                        self.curve_rel(
                            self.stack[i],
                            dy1,
                            self.stack[i + 1],
                            self.stack[i + 2],
                            self.stack[i + 3],
                            0.0,
                        );
                        dy1 = 0.0;
                        i += 4;
                    }
                    self.clear_stack();
                }

                // callgsubr (29)
                29 => {
                    let subr_num = self.pop()? as i32;
                    if self.subr_depth >= MAX_CFF_SUBR_DEPTH {
                        return Err(NovaError::LimitExceeded(
                            "CFF global subr call depth exceeded (max 10)".into(),
                        ));
                    }
                    let idx = subr_num + self.font.global_subrs.subr_bias();
                    if idx < 0 {
                        return Err(NovaError::Font("negative CFF global subr index".into()));
                    }
                    let subr = self
                        .font
                        .global_subrs
                        .get(&self.font.data, idx as usize)
                        .ok_or_else(|| {
                            NovaError::Font(format!("CFF global subr index {idx} out of range"))
                        })?;
                    self.subr_depth += 1;
                    let ended = self.exec_charstring(subr, priv_dict)?;
                    self.subr_depth -= 1;
                    if ended {
                        return Ok(true);
                    }
                }

                // vhcurveto (30) & hvcurveto (31)
                30 | 31 => {
                    let n = self.stack_len;
                    let mut vert_start = b0 == 30;
                    let mut i = 0;
                    while i + 3 < n {
                        let rem = n - i;
                        let extra = if rem == 5 { self.stack[i + 4] } else { 0.0 };
                        if vert_start {
                            self.curve_rel(
                                0.0,
                                self.stack[i],
                                self.stack[i + 1],
                                self.stack[i + 2],
                                self.stack[i + 3],
                                extra,
                            );
                        } else {
                            self.curve_rel(
                                self.stack[i],
                                0.0,
                                self.stack[i + 1],
                                self.stack[i + 2],
                                extra,
                                self.stack[i + 3],
                            );
                        }
                        i += if rem == 5 { 5 } else { 4 };
                        vert_start = !vert_start;
                    }
                    self.clear_stack();
                }

                _ => {
                    // Reserved / obsolete operator: clear stack safely.
                    self.clear_stack();
                }
            }
        }
        Ok(false)
    }

    fn exec_escape_op(&mut self, b1: u8) -> NovaResult<()> {
        match b1 {
            // and
            3 => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 })?;
            }
            // or
            4 => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 })?;
            }
            // not
            5 => {
                let a = self.pop()?;
                self.push(if a == 0.0 { 1.0 } else { 0.0 })?;
            }
            // abs
            9 => {
                let a = self.pop()?;
                self.push(a.abs())?;
            }
            // add
            10 => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(a + b)?;
            }
            // sub
            11 => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(a - b)?;
            }
            // div
            12 => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(if b.abs() > 1e-30 { a / b } else { 0.0 })?;
            }
            // neg
            14 => {
                let a = self.pop()?;
                self.push(-a)?;
            }
            // eq
            15 => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(if (a - b).abs() < 1e-12 { 1.0 } else { 0.0 })?;
            }
            // drop
            18 => {
                let _ = self.pop()?;
            }
            // put
            20 => {
                let idx = self.pop()? as usize;
                let val = self.pop()?;
                if idx < self.transient.len() {
                    self.transient[idx] = val;
                }
            }
            // get
            21 => {
                let idx = self.pop()? as usize;
                let val = self.transient.get(idx).copied().unwrap_or(0.0);
                self.push(val)?;
            }
            // ifelse
            22 => {
                let v2 = self.pop()?;
                let v1 = self.pop()?;
                let s2 = self.pop()?;
                let s1 = self.pop()?;
                self.push(if v1 <= v2 { s1 } else { s2 })?;
            }
            // random (deterministic LCG in (0, 1])
            23 => {
                self.rng_state = self
                    .rng_state
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223);
                let v = (f64::from(self.rng_state >> 8) + 1.0) / f64::from(1u32 << 24);
                self.push(v)?;
            }
            // mul
            24 => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(a * b)?;
            }
            // sqrt
            26 => {
                let a = self.pop()?;
                self.push(if a >= 0.0 { a.sqrt() } else { 0.0 })?;
            }
            // dup
            27 => {
                let a = self.pop()?;
                self.push(a)?;
                self.push(a)?;
            }
            // exch
            28 => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(b)?;
                self.push(a)?;
            }
            // index
            29 => {
                let raw = self.pop()? as isize;
                let i = raw.max(0) as usize;
                let len = self.stack_len;
                let val = if i < len {
                    self.stack[len - 1 - i]
                } else if len > 0 {
                    self.stack[0]
                } else {
                    0.0
                };
                self.push(val)?;
            }
            // roll
            30 => {
                let j = self.pop()? as isize;
                let n = self.pop()? as usize;
                let len = self.stack_len;
                if n > 0 && n <= len {
                    let start = len - n;
                    let shift = j.rem_euclid(n as isize) as usize;
                    self.stack[start..len].rotate_right(shift);
                }
            }
            // hflex (12 34): dx1 dx2 dy2 dx3 dx4 dx5 dx6
            34 => {
                if self.stack_len >= 7 {
                    let s = self.stack;
                    self.curve_rel(s[0], 0.0, s[1], s[2], s[3], 0.0);
                    self.curve_rel(s[4], 0.0, s[5], -s[2], s[6], 0.0);
                }
                self.clear_stack();
            }
            // flex (12 35): dx1 dy1 dx2 dy2 dx3 dy3 dx4 dy4 dx5 dy5 dx6 dy6 fd
            35 => {
                if self.stack_len >= 12 {
                    let s = self.stack;
                    self.curve_rel(s[0], s[1], s[2], s[3], s[4], s[5]);
                    self.curve_rel(s[6], s[7], s[8], s[9], s[10], s[11]);
                }
                self.clear_stack();
            }
            // hflex1 (12 36): dx1 dy1 dx2 dy2 dx3 dx4 dx5 dy5 dx6
            36 => {
                if self.stack_len >= 9 {
                    let s = self.stack;
                    let dy6 = -(s[1] + s[3] + s[7]);
                    self.curve_rel(s[0], s[1], s[2], s[3], s[4], 0.0);
                    self.curve_rel(s[5], 0.0, s[6], s[7], s[8], dy6);
                }
                self.clear_stack();
            }
            // flex1 (12 37): dx1 dy1 dx2 dy2 dx3 dy3 dx4 dy4 dx5 dy5 d6
            37 => {
                if self.stack_len >= 11 {
                    let s = self.stack;
                    let dx = s[0] + s[2] + s[4] + s[6] + s[8];
                    let dy = s[1] + s[3] + s[5] + s[7] + s[9];
                    let (dx6, dy6) = if dx.abs() > dy.abs() {
                        (s[10], -dy)
                    } else {
                        (-dx, s[10])
                    };
                    self.curve_rel(s[0], s[1], s[2], s[3], s[4], s[5]);
                    self.curve_rel(s[6], s[7], s[8], s[9], dx6, dy6);
                }
                self.clear_stack();
            }
            _ => {
                self.clear_stack();
            }
        }
        Ok(())
    }

    fn exec_seac(&mut self, adx: f64, ady: f64, bchar: u8, achar: u8) -> NovaResult<()> {
        if self.seac_depth >= MAX_CFF_SEAC_DEPTH {
            return Err(NovaError::LimitExceeded(
                "CFF seac recursion depth exceeded".into(),
            ));
        }
        let base_name = StandardEncodingKind::Standard
            .glyph_name(bchar)
            .ok_or_else(|| NovaError::Font(format!("CFF seac invalid base char {bchar}")))?;
        let accent_name = StandardEncodingKind::Standard
            .glyph_name(achar)
            .ok_or_else(|| NovaError::Font(format!("CFF seac invalid accent char {achar}")))?;
        let base_gid = self
            .font
            .glyph_id_for_name(base_name)
            .or_else(|| {
                let g = self.font.encoding[bchar as usize];
                (g != 0).then_some(g)
            })
            .ok_or_else(|| NovaError::Font(format!("CFF seac missing base glyph {base_name}")))?;
        let accent_gid = self
            .font
            .glyph_id_for_name(accent_name)
            .or_else(|| {
                let g = self.font.encoding[achar as usize];
                (g != 0).then_some(g)
            })
            .ok_or_else(|| {
                NovaError::Font(format!("CFF seac missing accent glyph {accent_name}"))
            })?;

        let visited = &self.visited_seac[..self.visited_seac_len];
        if visited.contains(&base_gid) || visited.contains(&accent_gid) {
            return Err(NovaError::Font("cyclic CFF seac glyph reference".into()));
        }

        let saved_ox = self.offset_x;
        let saved_oy = self.offset_y;
        self.seac_depth += 1;

        // Render base glyph
        self.visited_seac[self.visited_seac_len] = base_gid;
        self.visited_seac_len += 1;
        self.cur_x = 0.0;
        self.cur_y = 0.0;
        self.have_width = false;
        self.num_stems = 0;
        let (base_priv, _) = self.font.private_for_gid(base_gid);
        let base_cs = self
            .font
            .charstrings
            .get(&self.font.data, base_gid as usize)
            .ok_or_else(|| NovaError::Font("CFF seac base GID out of bounds".into()))?;
        self.exec_charstring(base_cs, base_priv)?;
        if self.has_open_subpath {
            self.path.close();
            self.has_open_subpath = false;
        }
        self.visited_seac_len -= 1;

        // Render accent glyph translated by (adx, ady)
        self.visited_seac[self.visited_seac_len] = accent_gid;
        self.visited_seac_len += 1;
        self.offset_x = saved_ox + adx;
        self.offset_y = saved_oy + ady;
        self.cur_x = 0.0;
        self.cur_y = 0.0;
        self.have_width = false;
        self.num_stems = 0;
        let (acc_priv, _) = self.font.private_for_gid(accent_gid);
        let acc_cs = self
            .font
            .charstrings
            .get(&self.font.data, accent_gid as usize)
            .ok_or_else(|| NovaError::Font("CFF seac accent GID out of bounds".into()))?;
        self.exec_charstring(acc_cs, acc_priv)?;
        if self.has_open_subpath {
            self.path.close();
            self.has_open_subpath = false;
        }
        self.visited_seac_len -= 1;

        self.offset_x = saved_ox;
        self.offset_y = saved_oy;
        self.seac_depth -= 1;
        Ok(())
    }
}

// ============================================================================
// CFF Predefined Charsets & 391 Standard Strings (Adobe TN #5176 Appendix A & C)
// ============================================================================

const EXPERT_CHARSET: &[u16] = &[
    1, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 13, 14, 15, 99, 239, 240, 241, 242, 243,
    244, 245, 246, 247, 248, 27, 28, 249, 250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260,
    261, 262, 263, 264, 265, 266, 109, 110, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277,
    278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296,
    297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315,
    316, 317, 318, 158, 155, 163, 319, 320, 321, 322, 323, 324, 325, 326, 150, 164, 169, 327, 328,
    329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347,
    348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366,
    367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378,
];

const EXPERT_SUBSET_CHARSET: &[u16] = &[
    1, 231, 232, 235, 236, 237, 238, 13, 14, 15, 99, 239, 240, 241, 242, 243, 244, 245, 246, 247,
    248, 27, 28, 249, 250, 251, 253, 254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265,
    266, 109, 110, 267, 268, 269, 270, 272, 300, 301, 302, 305, 314, 315, 158, 155, 163, 320, 321,
    322, 323, 324, 325, 326, 150, 164, 169, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337,
    338, 339, 340, 341, 342, 343, 344, 345, 346,
];

const CFF_STANDARD_STRINGS: [&str; 391] = [
    ".notdef",
    "space",
    "exclam",
    "quotedbl",
    "numbersign",
    "dollar",
    "percent",
    "ampersand",
    "quoteright",
    "parenleft",
    "parenright",
    "asterisk",
    "plus",
    "comma",
    "hyphen",
    "period",
    "slash",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "colon",
    "semicolon",
    "less",
    "equal",
    "greater",
    "question",
    "at",
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "bracketleft",
    "backslash",
    "bracketright",
    "asciicircum",
    "underscore",
    "quoteleft",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "braceleft",
    "bar",
    "braceright",
    "asciitilde",
    "exclamdown",
    "cent",
    "sterling",
    "fraction",
    "yen",
    "florin",
    "section",
    "currency",
    "quotesingle",
    "quotedblleft",
    "guillemotleft",
    "guilsinglleft",
    "guilsinglright",
    "fi",
    "fl",
    "endash",
    "dagger",
    "daggerdbl",
    "periodcentered",
    "paragraph",
    "bullet",
    "quotesinglbase",
    "quotedblbase",
    "quotedblright",
    "guillemotright",
    "ellipsis",
    "perthousand",
    "questiondown",
    "grave",
    "acute",
    "circumflex",
    "tilde",
    "macron",
    "breve",
    "dotaccent",
    "dieresis",
    "ring",
    "cedilla",
    "hungarumlaut",
    "ogonek",
    "caron",
    "emdash",
    "AE",
    "ordfeminine",
    "Lslash",
    "Oslash",
    "OE",
    "ordmasculine",
    "ae",
    "dotlessi",
    "lslash",
    "oslash",
    "oe",
    "germandbls",
    "onesuperior",
    "logicalnot",
    "mu",
    "trademark",
    "Eth",
    "onehalf",
    "plusminus",
    "Thorn",
    "onequarter",
    "divide",
    "brokenbar",
    "degree",
    "thorn",
    "threequarters",
    "twosuperior",
    "registered",
    "minus",
    "eth",
    "multiply",
    "threesuperior",
    "copyright",
    "Aacute",
    "Acircumflex",
    "Adieresis",
    "Agrave",
    "Aring",
    "Atilde",
    "Ccedilla",
    "Eacute",
    "Ecircumflex",
    "Edieresis",
    "Egrave",
    "Iacute",
    "Icircumflex",
    "Idieresis",
    "Igrave",
    "Ntilde",
    "Oacute",
    "Ocircumflex",
    "Odieresis",
    "Ograve",
    "Otilde",
    "Scaron",
    "Uacute",
    "Ucircumflex",
    "Udieresis",
    "Ugrave",
    "Yacute",
    "Ydieresis",
    "Zcaron",
    "aacute",
    "acircumflex",
    "adieresis",
    "agrave",
    "aring",
    "atilde",
    "ccedilla",
    "eacute",
    "ecircumflex",
    "edieresis",
    "egrave",
    "iacute",
    "icircumflex",
    "idieresis",
    "igrave",
    "ntilde",
    "oacute",
    "ocircumflex",
    "odieresis",
    "ograve",
    "otilde",
    "scaron",
    "uacute",
    "ucircumflex",
    "udieresis",
    "ugrave",
    "yacute",
    "ydieresis",
    "zcaron",
    "exclamsmall",
    "Hungarumlautsmall",
    "dollaroldstyle",
    "dollarsuperior",
    "ampersandsmall",
    "Acutesmall",
    "parenleftsuperior",
    "parenrightsuperior",
    "twodotenleader",
    "onedotenleader",
    "zerooldstyle",
    "oneoldstyle",
    "twooldstyle",
    "threeoldstyle",
    "fouroldstyle",
    "fiveoldstyle",
    "sixoldstyle",
    "sevenoldstyle",
    "eightoldstyle",
    "nineoldstyle",
    "commasuperior",
    "threequartersemdash",
    "periodsuperior",
    "questionsmall",
    "asuperior",
    "bsuperior",
    "centsuperior",
    "dsuperior",
    "esuperior",
    "isuperior",
    "lsuperior",
    "msuperior",
    "nsuperior",
    "osuperior",
    "rsuperior",
    "ssuperior",
    "tsuperior",
    "ff",
    "ffi",
    "ffl",
    "parenleftinferior",
    "parenrightinferior",
    "Circumflexsmall",
    "hyphensuperior",
    "Gravesmall",
    "Asmall",
    "Bsmall",
    "Csmall",
    "Dsmall",
    "Esmall",
    "Fsmall",
    "Gsmall",
    "Hsmall",
    "Ismall",
    "Jsmall",
    "Ksmall",
    "Lsmall",
    "Msmall",
    "Nsmall",
    "Osmall",
    "Psmall",
    "Qsmall",
    "Rsmall",
    "Ssmall",
    "Tsmall",
    "Usmall",
    "Vsmall",
    "Wsmall",
    "Xsmall",
    "Ysmall",
    "Zsmall",
    "colonmonetary",
    "onefitted",
    "rupiah",
    "Tildesmall",
    "exclamdownsmall",
    "centoldstyle",
    "Lslashsmall",
    "Scaronsmall",
    "Zcaronsmall",
    "Dieresissmall",
    "Brevesmall",
    "Caronsmall",
    "Dotaccentsmall",
    "Macronsmall",
    "figuredash",
    "hypheninferior",
    "Ogoneksmall",
    "Ringsmall",
    "Cedillasmall",
    "questiondownsmall",
    "oneeighth",
    "threeeighths",
    "fiveeighths",
    "seveneighths",
    "onethird",
    "twothirds",
    "zerosuperior",
    "foursuperior",
    "fivesuperior",
    "sixsuperior",
    "sevensuperior",
    "eightsuperior",
    "ninesuperior",
    "zeroinferior",
    "oneinferior",
    "twoinferior",
    "threeinferior",
    "fourinferior",
    "fiveinferior",
    "sixinferior",
    "seveninferior",
    "eightinferior",
    "nineinferior",
    "centinferior",
    "dollarinferior",
    "periodinferior",
    "commainferior",
    "Agravesmall",
    "Aacutesmall",
    "Acircumflexsmall",
    "Atildesmall",
    "Adieresissmall",
    "Aringsmall",
    "AEsmall",
    "Ccedillasmall",
    "Egravesmall",
    "Eacutesmall",
    "Ecircumflexsmall",
    "Edieresissmall",
    "Igravesmall",
    "Iacutesmall",
    "Icircumflexsmall",
    "Idieresissmall",
    "Ethsmall",
    "Ntildesmall",
    "Ogravesmall",
    "Oacutesmall",
    "Ocircumflexsmall",
    "Otildesmall",
    "Odieresissmall",
    "OEsmall",
    "Oslashsmall",
    "Ugravesmall",
    "Uacutesmall",
    "Ucircumflexsmall",
    "Udieresissmall",
    "Yacutesmall",
    "Thornsmall",
    "Ydieresissmall",
    "001.000",
    "001.001",
    "001.002",
    "001.003",
    "Black",
    "Bold",
    "Book",
    "Light",
    "Medium",
    "Regular",
    "Roman",
    "Semibold",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_index(items: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(items.len() as u16).to_be_bytes());
        if items.is_empty() {
            return out;
        }
        let total_data: usize = items.iter().map(|s| s.len()).sum();
        let off_size: u8 = if total_data < 255 { 1 } else { 2 };
        out.push(off_size);
        let mut cur = 1usize;
        for item in items {
            if off_size == 1 {
                out.push(cur as u8);
            } else {
                out.extend_from_slice(&(cur as u16).to_be_bytes());
            }
            cur += item.len();
        }
        if off_size == 1 {
            out.push(cur as u8);
        } else {
            out.extend_from_slice(&(cur as u16).to_be_bytes());
        }
        for item in items {
            out.extend_from_slice(item);
        }
        out
    }

    fn encode_t2_int(n: i32) -> Vec<u8> {
        if (-107..=107).contains(&n) {
            vec![(n + 139) as u8]
        } else if (108..=1131).contains(&n) {
            let v = n - 108;
            vec![(v / 256 + 247) as u8, (v % 256) as u8]
        } else if (-1131..=-108).contains(&n) {
            let v = -n - 108;
            vec![(v / 256 + 251) as u8, (v % 256) as u8]
        } else {
            let mut v = vec![28];
            v.extend_from_slice(&(n as i16).to_be_bytes());
            v
        }
    }

    fn build_synthetic_cff(
        charstrings: &[&[u8]],
        gsubrs: &[&[u8]],
        charset_sids: &[u16],
    ) -> Vec<u8> {
        let header = [1u8, 0, 4, 1];
        let name_idx = encode_index(&[b"TestCFF"]);
        let str_idx = encode_index(&[]);
        let gsubr_idx = encode_index(gsubrs);
        let cs_idx = encode_index(charstrings);

        // Format 0 charset:
        let mut charset_bytes = vec![0u8];
        for &sid in charset_sids {
            charset_bytes.extend_from_slice(&sid.to_be_bytes());
        }

        // Private DICT: defaultWidthX=500, nominalWidthX=600
        let mut priv_dict = Vec::new();
        priv_dict.extend_from_slice(&encode_t2_int(500));
        priv_dict.push(20); // defaultWidthX
        priv_dict.extend_from_slice(&encode_t2_int(600));
        priv_dict.push(21); // nominalWidthX

        // Compute offsets using fixed 2-byte/3-byte ints in Top DICT (op 29 = 5 bytes each)
        let make_top_dict = |cs_off: i32, charset_off: i32, priv_size: i32, priv_off: i32| {
            let mut td = Vec::new();
            let push_i32 = |buf: &mut Vec<u8>, v: i32| {
                buf.push(29);
                buf.extend_from_slice(&v.to_be_bytes());
            };
            push_i32(&mut td, cs_off);
            td.push(17); // CharStrings
            push_i32(&mut td, charset_off);
            td.push(15); // charset
            push_i32(&mut td, priv_size);
            push_i32(&mut td, priv_off);
            td.push(18); // Private
            td
        };

        let dummy_td = make_top_dict(0, 0, 0, 0);
        let dummy_td_idx = encode_index(&[&dummy_td]);
        let cs_off =
            header.len() + name_idx.len() + dummy_td_idx.len() + str_idx.len() + gsubr_idx.len();
        let charset_off = cs_off + cs_idx.len();
        let priv_off = charset_off + charset_bytes.len();
        let real_td = make_top_dict(
            cs_off as i32,
            charset_off as i32,
            priv_dict.len() as i32,
            priv_off as i32,
        );
        let td_idx = encode_index(&[&real_td]);
        assert_eq!(td_idx.len(), dummy_td_idx.len());

        let mut out = Vec::new();
        out.extend_from_slice(&header);
        out.extend_from_slice(&name_idx);
        out.extend_from_slice(&td_idx);
        out.extend_from_slice(&str_idx);
        out.extend_from_slice(&gsubr_idx);
        out.extend_from_slice(&cs_idx);
        out.extend_from_slice(&charset_bytes);
        out.extend_from_slice(&priv_dict);
        out
    }

    #[test]
    fn parses_synthetic_cff_glyph_and_width() {
        // GID 0: empty endchar
        let g0 = vec![14u8];
        // GID 1 ("A", SID 34): width delta +50 (=650), rmoveto(100, 0), hlineto(400, 700, -400), endchar
        let mut g1 = Vec::new();
        g1.extend_from_slice(&encode_t2_int(50)); // width delta -> 600 + 50 = 650
        g1.extend_from_slice(&encode_t2_int(100));
        g1.extend_from_slice(&encode_t2_int(0));
        g1.push(21); // rmoveto
        g1.extend_from_slice(&encode_t2_int(400));
        g1.extend_from_slice(&encode_t2_int(700));
        g1.extend_from_slice(&encode_t2_int(-400));
        g1.push(6); // hlineto
        g1.push(14); // endchar

        let cff_bytes = build_synthetic_cff(&[&g0, &g1], &[], &[34]);
        let font = CffFont::parse(&cff_bytes).unwrap();
        assert_eq!(font.font_name, "TestCFF");
        assert_eq!(font.glyph_id_for_name("A"), Some(1));
        assert_eq!(font.glyph_id_for_code(b'A'), 1);

        let outline = font.glyph_outline(1, &Budget::default()).unwrap();
        assert!((outline.advance_width - 650.0).abs() < 1e-6);
        let b = outline.path.bounds().unwrap();
        assert!((b.x0 - 100.0).abs() < 1e-6);
        assert!((b.x1 - 500.0).abs() < 1e-6);
        assert!((b.y0 - 0.0).abs() < 1e-6);
        assert!((b.y1 - 700.0).abs() < 1e-6);
    }

    #[test]
    fn hostile_exponential_subr_tree_hits_budget_cleanly() {
        // Build 9 levels of global subrs where level i calls level i+1 30 times -> 30^9 ops!
        let mut gsubrs: Vec<Vec<u8>> = Vec::new();
        for level in 0..9 {
            let mut s = Vec::new();
            let target_biased = (level + 1) - 107; // bias is 107 for < 1240 subrs
            for _ in 0..30 {
                s.extend_from_slice(&encode_t2_int(target_biased));
                s.push(29); // callgsubr
            }
            s.push(11); // return
            gsubrs.push(s);
        }
        // Leaf subr 9: small move + return
        gsubrs.push(vec![11]);

        let mut g1 = Vec::new();
        g1.extend_from_slice(&encode_t2_int(-107)); // calls gsubr 0
        g1.push(29);
        g1.push(14);

        let gsubr_refs: Vec<&[u8]> = gsubrs.iter().map(|v| v.as_slice()).collect();
        let g0 = [14u8];
        let cff_bytes = build_synthetic_cff(&[&g0, &g1], &gsubr_refs, &[34]);
        let font = CffFont::parse(&cff_bytes).unwrap();
        let err = font.glyph_outline(1, &Budget::default());
        assert!(matches!(err, Err(NovaError::LimitExceeded(_))));
    }

    #[test]
    fn hostile_disordered_index_offsets_rejected() {
        // CFF Header + Name INDEX with disordered offsets [1, 5, 2]
        let bad = [
            1, 0, 4, 1, // header
            0, 2, // count = 2
            1, // offSize = 1
            1, 5, 2, // DISORDERED! 2 < 5
            b'A', b'B', b'C', b'D',
        ];
        let err = CffFont::parse(&bad);
        assert!(matches!(err, Err(NovaError::Font(_))));
    }

    #[test]
    fn parses_cid_keyed_cff_with_fdarray_fdselect_and_curves() {
        let header = [1u8, 0, 4, 1];
        let name_idx = encode_index(&[b"TestCIDCFF"]);
        let str_idx = encode_index(&[b"Adobe", b"Identity"]);
        let gsubr_idx = encode_index(&[]);

        // GID 0: empty, GID 1 (CID 10): rmoveto + hvcurveto + hflex + endchar
        let g0 = vec![14u8];
        let mut g1 = Vec::new();
        g1.extend_from_slice(&encode_t2_int(100));
        g1.extend_from_slice(&encode_t2_int(0));
        g1.push(21); // rmoveto
        // hvcurveto: dx1=100, dx2=50, dy2=50, dy3=100
        for &n in &[100, 50, 50, 100] {
            g1.extend_from_slice(&encode_t2_int(n));
        }
        g1.push(31); // hvcurveto
        // hflex: 7 args
        for &n in &[10, 20, 5, 10, 10, 20, 10] {
            g1.extend_from_slice(&encode_t2_int(n));
        }
        g1.push(12);
        g1.push(34); // hflex
        g1.push(14); // endchar

        let cs_idx = encode_index(&[&g0, &g1]);

        // Charset Format 0 mapping GID 1 -> CID 10
        let charset_bytes = vec![0u8, 0, 10];
        // FDSelect Format 3: 1 range (first=0, fd=0), sentinel=2
        let fd_select_bytes = vec![3u8, 0, 1, 0, 0, 0, 0, 2];

        // FD 0 Private DICT: defaultWidthX=750
        let mut priv0 = Vec::new();
        priv0.extend_from_slice(&encode_t2_int(750));
        priv0.push(20);

        let push_i32 = |buf: &mut Vec<u8>, v: i32| {
            buf.push(29);
            buf.extend_from_slice(&v.to_be_bytes());
        };

        let make_fd = |priv_size: i32, priv_off: i32| {
            let mut d = Vec::new();
            push_i32(&mut d, priv_size);
            push_i32(&mut d, priv_off);
            d.push(18); // Private
            d
        };

        let make_top = |cs_off: i32, charset_off: i32, fd_arr_off: i32, fd_sel_off: i32| {
            let mut td = Vec::new();
            // ROS: SID 391 ("Adobe"), SID 392 ("Identity"), Supplement 0
            push_i32(&mut td, 391);
            push_i32(&mut td, 392);
            push_i32(&mut td, 0);
            td.push(12);
            td.push(30); // ROS
            push_i32(&mut td, cs_off);
            td.push(17); // CharStrings
            push_i32(&mut td, charset_off);
            td.push(15); // charset
            push_i32(&mut td, fd_arr_off);
            td.push(12);
            td.push(36); // FDArray
            push_i32(&mut td, fd_sel_off);
            td.push(12);
            td.push(37); // FDSelect
            td
        };

        let dummy_td_idx = encode_index(&[&make_top(0, 0, 0, 0)]);
        let dummy_fd_idx = encode_index(&[&make_fd(0, 0)]);
        let cs_off =
            header.len() + name_idx.len() + dummy_td_idx.len() + str_idx.len() + gsubr_idx.len();
        let charset_off = cs_off + cs_idx.len();
        let fd_arr_off = charset_off + charset_bytes.len();
        let fd_sel_off = fd_arr_off + dummy_fd_idx.len();
        let priv0_off = fd_sel_off + fd_select_bytes.len();

        let td_idx = encode_index(&[&make_top(
            cs_off as i32,
            charset_off as i32,
            fd_arr_off as i32,
            fd_sel_off as i32,
        )]);
        let fd_idx = encode_index(&[&make_fd(priv0.len() as i32, priv0_off as i32)]);

        let mut out = Vec::new();
        out.extend_from_slice(&header);
        out.extend_from_slice(&name_idx);
        out.extend_from_slice(&td_idx);
        out.extend_from_slice(&str_idx);
        out.extend_from_slice(&gsubr_idx);
        out.extend_from_slice(&cs_idx);
        out.extend_from_slice(&charset_bytes);
        out.extend_from_slice(&fd_idx);
        out.extend_from_slice(&fd_select_bytes);
        out.extend_from_slice(&priv0);

        let font = CffFont::parse(&out).unwrap();
        assert!(font.is_cid);
        assert_eq!(font.glyph_id_for_cid(10), Some(1));
        let outline = font.glyph_outline(1, &Budget::default()).unwrap();
        assert!((outline.advance_width - 750.0).abs() < 1e-6);
        assert!(!outline.path.is_empty());
    }

    #[test]
    fn cff_endchar_seac_4_and_5_operands_and_cycle_guard() {
        // GID 0: .notdef
        let g0 = vec![14u8];
        // GID 1 ("A", SID 34, StandardEncoding 0x41): box 0..100 x 0..100
        let mut g_base = Vec::new();
        g_base.extend_from_slice(&encode_t2_int(0));
        g_base.extend_from_slice(&encode_t2_int(0));
        g_base.push(21); // rmoveto
        g_base.extend_from_slice(&encode_t2_int(100));
        g_base.extend_from_slice(&encode_t2_int(100));
        g_base.extend_from_slice(&encode_t2_int(-100));
        g_base.push(6); // hlineto
        g_base.push(14); // endchar

        // GID 2 ("acute", SID 122, StandardEncoding 0xC2): box 0..20 x 0..30
        let mut g_accent = Vec::new();
        g_accent.extend_from_slice(&encode_t2_int(0));
        g_accent.extend_from_slice(&encode_t2_int(0));
        g_accent.push(21);
        g_accent.extend_from_slice(&encode_t2_int(20));
        g_accent.extend_from_slice(&encode_t2_int(30));
        g_accent.extend_from_slice(&encode_t2_int(-20));
        g_accent.push(6);
        g_accent.push(14);

        // GID 3 ("Aacute", SID 170): 5-operand endchar: width_delta=+40 (640), adx=40, ady=120, bchar=0x41, achar=0xC2
        let mut g_comp5 = Vec::new();
        for &n in &[40, 40, 120, 0x41, 0xC2] {
            g_comp5.extend_from_slice(&encode_t2_int(n));
        }
        g_comp5.push(14);

        // GID 4 ("Agrave", SID 173): 4-operand endchar (no width -> defaultWidthX=500): adx=30, ady=110, bchar=0x41, achar=0xC2
        let mut g_comp4 = Vec::new();
        for &n in &[30, 110, 0x41, 0xC2] {
            g_comp4.extend_from_slice(&encode_t2_int(n));
        }
        g_comp4.push(14);

        // GID 5 ("B", SID 35, StandardEncoding 0x42): cyclic self-seac!
        let mut g_cycle = Vec::new();
        for &n in &[0, 0, 0x42, 0xC2] {
            g_cycle.extend_from_slice(&encode_t2_int(n));
        }
        g_cycle.push(14);

        let sid_of = |name: &str| {
            CFF_STANDARD_STRINGS
                .iter()
                .position(|&s| s == name)
                .unwrap() as u16
        };
        let cff_bytes = build_synthetic_cff(
            &[&g0, &g_base, &g_accent, &g_comp5, &g_comp4, &g_cycle],
            &[],
            &[
                sid_of("A"),
                sid_of("acute"),
                sid_of("Aacute"),
                sid_of("Agrave"),
                sid_of("B"),
            ],
        );
        let font = CffFont::parse(&cff_bytes).unwrap();
        let budget = Budget::default();

        let o5 = font.glyph_outline(3, &budget).unwrap();
        assert!((o5.advance_width - 640.0).abs() < 1e-6);
        let b5 = o5.path.bounds().unwrap();
        assert!((b5.x0 - 0.0).abs() < 1e-6);
        assert!((b5.y1 - 150.0).abs() < 1e-6); // accent 0..30 shifted by ady=120 -> 150

        let o4 = font.glyph_outline(4, &budget).unwrap();
        assert!((o4.advance_width - 500.0).abs() < 1e-6);
        let b4 = o4.path.bounds().unwrap();
        assert!((b4.y1 - 140.0).abs() < 1e-6); // accent 0..30 shifted by ady=110 -> 140

        // Cycle must return clean error, never stack overflow.
        assert!(matches!(
            font.glyph_outline(5, &budget),
            Err(NovaError::Font(_))
        ));
    }

    #[test]
    fn cid_keyed_cff_identity_charset_and_fd_font_matrix() {
        let header = [1u8, 0, 4, 1];
        let name_idx = encode_index(&[b"TestCIDIdentity"]);
        let str_idx = encode_index(&[b"Adobe", b"Identity"]);
        let gsubr_idx = encode_index(&[]);
        let g0 = vec![14u8];
        let mut g1 = Vec::new();
        g1.extend_from_slice(&encode_t2_int(0));
        g1.extend_from_slice(&encode_t2_int(0));
        g1.push(21);
        g1.extend_from_slice(&encode_t2_int(500));
        g1.extend_from_slice(&encode_t2_int(500));
        g1.push(6);
        g1.push(14);
        let cs_idx = encode_index(&[&g0, &g1]);

        let mut priv0 = Vec::new();
        priv0.extend_from_slice(&encode_t2_int(1000));
        priv0.push(20);

        let push_i32 = |buf: &mut Vec<u8>, v: i32| {
            buf.push(29);
            buf.extend_from_slice(&v.to_be_bytes());
        };
        // FD 0 specifies FontMatrix [0.001 0 0 0.001 0 0] while Top DICT omits FontMatrix!
        let make_fd = |priv_size: i32, priv_off: i32| {
            let mut d = Vec::new();
            // Real 0.001: nibbles 0, '.', 0, 0, 1, F -> 0x0A, 0x00, 0x1F
            d.extend_from_slice(&[30, 0x0A, 0x00, 0x1F]);
            d.extend_from_slice(&encode_t2_int(0));
            d.extend_from_slice(&encode_t2_int(0));
            d.extend_from_slice(&[30, 0x0A, 0x00, 0x1F]);
            d.extend_from_slice(&encode_t2_int(0));
            d.extend_from_slice(&encode_t2_int(0));
            d.push(12);
            d.push(7); // FontMatrix
            push_i32(&mut d, priv_size);
            push_i32(&mut d, priv_off);
            d.push(18); // Private
            d
        };
        // Top DICT omits charset (identity CID == GID) AND omits FDSelect (single FD 0)!
        let make_top = |cs_off: i32, fd_arr_off: i32| {
            let mut td = Vec::new();
            push_i32(&mut td, 391);
            push_i32(&mut td, 392);
            push_i32(&mut td, 0);
            td.push(12);
            td.push(30); // ROS
            push_i32(&mut td, cs_off);
            td.push(17); // CharStrings
            push_i32(&mut td, fd_arr_off);
            td.push(12);
            td.push(36); // FDArray
            td
        };

        let dummy_td_idx = encode_index(&[&make_top(0, 0)]);
        let dummy_fd_idx = encode_index(&[&make_fd(0, 0)]);
        let cs_off =
            header.len() + name_idx.len() + dummy_td_idx.len() + str_idx.len() + gsubr_idx.len();
        let fd_arr_off = cs_off + cs_idx.len();
        let priv0_off = fd_arr_off + dummy_fd_idx.len();

        let td_idx = encode_index(&[&make_top(cs_off as i32, fd_arr_off as i32)]);
        let fd_idx = encode_index(&[&make_fd(priv0.len() as i32, priv0_off as i32)]);

        let mut out = Vec::new();
        out.extend_from_slice(&header);
        out.extend_from_slice(&name_idx);
        out.extend_from_slice(&td_idx);
        out.extend_from_slice(&str_idx);
        out.extend_from_slice(&gsubr_idx);
        out.extend_from_slice(&cs_idx);
        out.extend_from_slice(&fd_idx);
        out.extend_from_slice(&priv0);

        let font = CffFont::parse(&out).unwrap();
        assert!(font.is_cid);
        // Identity CID == GID when charset is omitted:
        assert_eq!(font.glyph_id_for_cid(1), Some(1));
        let outline = font.glyph_outline(1, &Budget::default()).unwrap();
        // FontMatrix must be 0.001 (NOT 0.001 * 0.001 = 1e-6!)
        assert!((outline.units_per_em - 1000.0).abs() < 1e-6);
        assert!((outline.effective_matrix().a - 0.001).abs() < 1e-9);
        assert!((outline.advance_width - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn cid_keyed_cff_charset_format1_and_format2() {
        // Test parse_charset directly for CID Format 1 and Format 2 (non-zero offset into CFF buffer).
        // Format 1: range (first=100, nLeft=2) -> CIDs 100, 101, 102 for GIDs 1, 2, 3
        let fmt1 = [0u8, 1, 0, 100, 2];
        let cs1 = parse_charset(&fmt1, 1, 4, true).unwrap();
        assert_eq!(cs1, vec![0, 100, 101, 102]);

        // Format 2: range (first=500, nLeft=2) -> CIDs 500, 501, 502 for GIDs 1, 2, 3
        let fmt2 = [0u8, 2, 1, 244, 0, 2];
        let cs2 = parse_charset(&fmt2, 1, 4, true).unwrap();
        assert_eq!(cs2, vec![0, 500, 501, 502]);
    }

    #[test]
    fn cff_private_dict_recovers_comma_locale_real_bytes() {
        // Real-world Private DICT with European comma-decimal bug (`0xFC` inside real operands),
        // followed by `defaultWidthX = 251` and `nominalWidthX = 223`.
        let priv_bytes: &[u8] = &[
            0x1e, 0xe4, 0xc0, 0x34, 0x99, 0x98, 0xff, // -4,0349998
            0x1e, 0xfc, 0x03, 0x49, 0x99, 0x8f, // 4,0349998 with 0xFC
            0x1e, 0x42, 0xfc, 0x39, 0x49, 0x9f, // 42x,39499 with 0xFC
            0x1e, 0xfc, 0x88, 0x20, 0x19, 0xff, // x,882019 with 0xFC
            0x06, // BlueValues
            0x1e, 0xc0, 0x45, 0x45, 0x45, 0x47, 0xff, 0x0c, 0x09, // BlueScale
            0xf7, 0x8f, 0x14, // defaultWidthX = 251
            0xf7, 0x73, 0x15, // nominalWidthX = 223
        ];
        let priv_dict = parse_private_dict(priv_bytes, 0, priv_bytes.len()).unwrap();
        assert!((priv_dict.default_width_x - 251.0).abs() < 1e-6);
        assert!((priv_dict.nominal_width_x - 223.0).abs() < 1e-6);

        // Also check `0xFC` recovery in a FontMatrix-style `0,001` real -> `.001` = 0.001
        let mut p = 0usize;
        let v = read_cff_real(&[0xfc, 0x00, 0x1f], &mut p).unwrap();
        assert_eq!(p, 3);
        assert!((v - 0.001).abs() < 1e-9);
    }

    #[test]
    fn cff_encoding_format0_clamps_ncodes_to_num_glyphs() {
        // Format 0 encoding at offset 2 (0/1 are predefined Standard/Expert) claiming nCodes = 2
        // for a 2-glyph font (only 1 non-.notdef glyph), followed by 0x99 belonging to next table.
        let buf = [0x00u8, 0x00, 0x00, 0x02, 0x41, 0x99];
        let enc = parse_encoding(&buf, 2, 2, &HashMap::new(), &CffIndex::default()).unwrap();
        assert_eq!(enc[0x41], 1);
        assert_eq!(enc[0x99], 0);
    }
}
