//! PostScript CMap parser (ISO 32000-1 §9.7.5 & §9.10.3, Adobe TN #5014).
//!
//! Designed for hostile-PDF resilience:
//! - `bfrange`, `cidrange` and `notdefrange` intervals are stored compactly and searched via binary search,
//!   never expanded into per-code HashMaps (so a 4-billion-code range uses O(1) memory & time).
//! - Hex tokens, token counts, and nesting are strictly bounded.

use crate::cmap_tables::PredefinedCMap;
use nova_core::{Budget, NovaError, NovaResult};
use std::borrow::Cow;
use std::collections::{BinaryHeap, HashMap};

const MAX_HEX_DIGITS: usize = 256;
const MAX_CMAP_TOKENS: usize = 500_000;
const MAX_CMAP_ENTRIES: usize = 200_000;

/// Single codespace range with per-byte bounds (Adobe TN #5014 §4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeSpaceRange {
    pub low_bytes: [u8; 4],
    pub high_bytes: [u8; 4],
    pub byte_len: u8,
}

impl CodeSpaceRange {
    /// Checks whether `slice` (whose length must equal `self.byte_len`) falls within
    /// every per-byte bound `[low_bytes[i], high_bytes[i]]`.
    pub fn matches_bytes(&self, slice: &[u8]) -> bool {
        let len = self.byte_len as usize;
        if slice.len() < len || len == 0 || len > 4 {
            return false;
        }
        self.matches_prefix(&slice[..len])
    }

    fn matches_prefix(&self, prefix: &[u8]) -> bool {
        prefix
            .iter()
            .enumerate()
            .all(|(i, b)| (self.low_bytes[i]..=self.high_bytes[i]).contains(b))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BfRangeTarget {
    /// Incrementing UTF-16BE byte sequence: code `c` maps to `base_utf16be + (c - start)`.
    Incrementing(Vec<u8>),
    /// Explicit per-offset array from `[ <...> <...> ... ]`.
    Array(Vec<String>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BfRange {
    start: u32,
    end: u32,
    /// Original range start code so offsets into `bf_targets[target_id]` remain valid after splitting.
    origin_start: u32,
    target_id: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CidRange {
    start: u32,
    end: u32,
    start_cid: u32,
}

#[derive(Clone, Copy)]
enum CidMapping {
    Normal,
    Notdef,
}

impl CidMapping {
    // When splitting a notdefrange, its right half still starts at the same CID.
    fn cid_at(self, range: CidRange, code: u32) -> Option<u32> {
        match self {
            Self::Normal => range.start_cid.checked_add(code - range.start),
            Self::Notdef => Some(range.start_cid),
        }
    }
}

#[derive(Debug, Clone, Default)]
struct CodespaceBucket {
    /// 256-bit presence mask of valid first bytes across all codespace ranges of this length.
    first_byte_mask: [u64; 4],
    /// Disjoint, sorted contiguous integer intervals `[lo, hi]` for O(log n) matching.
    exact_1d: Vec<(u32, u32)>,
    /// Deduplicated non-contiguous hyper-rectangle ranges, sorted by `(low_bytes[0], high_bytes[0])`.
    hyper: Vec<CodeSpaceRange>,
    /// Prefix maximum of `high_bytes[0]` over `hyper` for early exit during search.
    hyper_prefix_max_b0: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
struct CodespaceIndex {
    /// Length of `CMap::codespace_ranges` when this index was built (guards against direct mutation).
    source_len: usize,
    /// Shortest codespace byte length (`1..=4`), or `0` if empty.
    min_len: u8,
    /// 256-bit bitmap for 1-byte codespace ranges (`byte_len == 1`).
    len1_mask: [u64; 4],
    /// True if at least one 1-byte codespace range exists.
    has_len1: bool,
    /// Buckets for 2-, 3-, and 4-byte codespace ranges (`index = byte_len - 2`).
    multi: [CodespaceBucket; 3],
}

impl CodespaceIndex {
    fn from_ranges(ranges: &[CodeSpaceRange]) -> Self {
        let mut idx = Self {
            source_len: ranges.len(),
            ..Self::default()
        };
        if ranges.is_empty() {
            return idx;
        }
        let mut min_len = u8::MAX;
        for r in ranges {
            if r.byte_len == 0 || r.byte_len > 4 {
                continue;
            }
            min_len = min_len.min(r.byte_len);
            if r.byte_len == 1 {
                idx.has_len1 = true;
                set_byte_range(&mut idx.len1_mask, r.low_bytes[0], r.high_bytes[0]);
            } else {
                let len = usize::from(r.byte_len);
                let bucket = &mut idx.multi[len - 2];
                set_byte_range(&mut bucket.first_byte_mask, r.low_bytes[0], r.high_bytes[0]);
                if is_contiguous_1d_codespace(r) {
                    let lo = bytes_to_u32(&r.low_bytes[..len]);
                    let hi = bytes_to_u32(&r.high_bytes[..len]);
                    if lo <= hi {
                        bucket.exact_1d.push((lo, hi));
                    }
                } else {
                    bucket.hyper.push(*r);
                }
            }
        }
        idx.min_len = if min_len == u8::MAX { 1 } else { min_len };

        for bucket in &mut idx.multi {
            if bucket.exact_1d.len() > 1 {
                bucket.exact_1d.sort_unstable();
                let mut merged: Vec<(u32, u32)> = Vec::with_capacity(bucket.exact_1d.len());
                for &(lo, hi) in &bucket.exact_1d {
                    if let Some(last) = merged.last_mut()
                        && u64::from(lo) <= u64::from(last.1) + 1
                    {
                        last.1 = last.1.max(hi);
                    } else {
                        merged.push((lo, hi));
                    }
                }
                bucket.exact_1d = merged;
            }

            if !bucket.hyper.is_empty() {
                bucket.hyper.sort_unstable_by(|a, b| {
                    (a.low_bytes[0], a.high_bytes[0], a.low_bytes, a.high_bytes).cmp(&(
                        b.low_bytes[0],
                        b.high_bytes[0],
                        b.low_bytes,
                        b.high_bytes,
                    ))
                });
                bucket.hyper.dedup();
                bucket.hyper_prefix_max_b0.clear();
                bucket.hyper_prefix_max_b0.reserve(bucket.hyper.len());
                let mut max_hi = 0u8;
                for r in &bucket.hyper {
                    max_hi = max_hi.max(r.high_bytes[0]);
                    bucket.hyper_prefix_max_b0.push(max_hi);
                }
            }
        }

        idx
    }

    /// Match a complete code or a nonempty prefix of a code of the specified length.
    fn matches_prefix(&self, len: usize, prefix: &[u8]) -> bool {
        let b0 = prefix[0];
        if len == 1 {
            return self.has_len1 && byte_bit_is_set(&self.len1_mask, b0);
        }
        let bucket = &self.multi[len - 2];
        if !byte_bit_is_set(&bucket.first_byte_mask, b0) {
            return false;
        }
        if prefix.len() == 1 {
            return true;
        }
        // Project both ends of each sorted interval onto the prefix. This keeps
        // partial matches logarithmic even with thousands of disjoint ranges.
        if !bucket.exact_1d.is_empty() {
            let shift = 8 * (len - prefix.len());
            let val = bytes_to_u32(prefix);
            let pos = bucket
                .exact_1d
                .partition_point(|&(lo, _)| lo >> shift <= val);
            if pos > 0 && val <= bucket.exact_1d[pos - 1].1 >> shift {
                return true;
            }
        }
        let mut pos = bucket.hyper.partition_point(|r| r.low_bytes[0] <= b0);
        while pos > 0 {
            pos -= 1;
            if bucket.hyper_prefix_max_b0[pos] < b0 {
                break;
            }
            if bucket.hyper[pos].matches_prefix(prefix) {
                return true;
            }
        }
        false
    }
}

#[derive(Debug, Clone, Copy, Default)]
enum BuiltinMapping {
    #[default]
    None,
    /// 2-byte big-endian identity (`Identity-H` / `Identity-V`).
    Identity,
    /// One of the CMaps of Adobe for Chinese, Japanese or Korean (`90ms-RKSJ-H`,
    /// `UniGB-UTF16-V`, etc.).
    Predefined(&'static PredefinedCMap),
}

/// Parsed or predefined PDF CMap (both character-code-to-CID and `/ToUnicode`).
#[derive(Debug, Clone, Default)]
pub struct CMap {
    pub name: Option<String>,
    /// Writing mode: `0` = horizontal, `1` = vertical.
    pub wmode: u8,
    pub base_cmap_name: Option<String>,
    pub codespace_ranges: Vec<CodeSpaceRange>,
    codespace_index: CodespaceIndex,
    /// Built-in mapping mode for predefined CMaps (`Identity-H/V`, `90ms-RKSJ-H`, `Uni*-UTF16-H/V`, etc.).
    builtin: BuiltinMapping,
    bf_chars: HashMap<(u8, u32), String>,
    /// Disjoint, sorted `bfrange` intervals bucketed by `byte_len - 1` (`0..4`).
    bf_ranges: [Vec<BfRange>; 4],
    bf_targets: Vec<BfRangeTarget>,
    cid_chars: HashMap<(u8, u32), u32>,
    /// Disjoint, sorted `cidrange` intervals bucketed by `byte_len - 1` (`0..4`).
    cid_ranges: [Vec<CidRange>; 4],
    /// Constant-CID intervals. Singletons share the same last-definition-wins ordering.
    notdef_ranges: [Vec<CidRange>; 4],
    base_cmap: Option<Box<CMap>>,
}

impl CMap {
    /// Built-in `Identity-H` CMap (2-byte big-endian CIDs, horizontal `wmode = 0`).
    pub fn identity_h() -> Self {
        let mut cmap = Self {
            name: Some("Identity-H".to_string()),
            wmode: 0,
            builtin: BuiltinMapping::Identity,
            codespace_ranges: vec![CodeSpaceRange {
                low_bytes: [0x00, 0x00, 0, 0],
                high_bytes: [0xFF, 0xFF, 0, 0],
                byte_len: 2,
            }],
            ..Self::default()
        };
        cmap.finalize();
        cmap
    }

    /// Built-in `Identity-V` CMap (2-byte big-endian CIDs, vertical `wmode = 1`).
    pub fn identity_v() -> Self {
        let mut cmap = Self {
            name: Some("Identity-V".to_string()),
            wmode: 1,
            builtin: BuiltinMapping::Identity,
            codespace_ranges: vec![CodeSpaceRange {
                low_bytes: [0x00, 0x00, 0, 0],
                high_bytes: [0xFF, 0xFF, 0, 0],
                byte_len: 2,
            }],
            ..Self::default()
        };
        cmap.finalize();
        cmap
    }

    /// Resolves the name of a predefined CMap: `Identity-H`, `Identity-V`, or any of those of the
    /// Adobe-Japan1, Adobe-GB1, Adobe-CNS1 and Adobe-Korea1 collections (ISO 32000-1 Table 118).
    ///
    /// All of them give CIDs of their collection, also those whose codes are Unicode.
    pub fn from_predefined(name: &str) -> Option<Self> {
        let clean = name.strip_prefix('/').unwrap_or(name);
        match clean {
            "Identity-H" => return Some(Self::identity_h()),
            "Identity-V" => return Some(Self::identity_v()),
            _ => {}
        }
        let predefined = PredefinedCMap::find(clean)?;
        let mut cmap = Self {
            name: Some(clean.to_string()),
            wmode: predefined.wmode,
            builtin: BuiltinMapping::Predefined(predefined),
            codespace_ranges: predefined.codespace_ranges.clone(),
            ..Self::default()
        };
        cmap.finalize();
        Some(cmap)
    }

    /// Convenience byte-slice wrapper for [`Self::from_predefined`].
    pub fn from_predefined_bytes(name: &[u8]) -> Option<Self> {
        std::str::from_utf8(name)
            .ok()
            .and_then(Self::from_predefined)
    }

    /// Attaches a fallback base CMap (for `usecmap` resolution).
    pub fn set_base(&mut self, base: CMap) {
        self.base_cmap = Some(Box::new(base));
    }

    /// Returns `true` if vertical writing mode (`wmode == 1`).
    pub fn is_vertical(&self) -> bool {
        self.wmode == 1
    }

    /// Parses a PostScript CMap stream (ISO 32000-1 §9.7.5 / §9.10.3) with strict hostile bounds.
    pub fn parse(data: &[u8], budget: &Budget) -> NovaResult<Self> {
        let mut cmap = Self::default();
        let mut lex = CMapLexer::new(data, budget);
        let mut prev_tokens: Vec<Token> = Vec::with_capacity(8);
        let mut total_entries: usize = 0;

        while let Some(tok) = lex.next_token()? {
            match tok {
                Token::Word(w) => match w {
                    "begincodespacerange" => {
                        parse_codespace_range(&mut lex, &mut cmap, &mut total_entries)?;
                        prev_tokens.clear();
                    }
                    "beginbfchar" => {
                        parse_bfchar(&mut lex, &mut cmap, &mut total_entries)?;
                        prev_tokens.clear();
                    }
                    "beginbfrange" => {
                        parse_bfrange(&mut lex, &mut cmap, &mut total_entries)?;
                        prev_tokens.clear();
                    }
                    "begincidchar" | "beginnotdefchar" => {
                        let kind = if w == "begincidchar" {
                            CidMapping::Normal
                        } else {
                            CidMapping::Notdef
                        };
                        parse_cidchar(&mut lex, &mut cmap, &mut total_entries, kind)?;
                        prev_tokens.clear();
                    }
                    "begincidrange" | "beginnotdefrange" => {
                        let kind = if w == "begincidrange" {
                            CidMapping::Normal
                        } else {
                            CidMapping::Notdef
                        };
                        parse_cidrange(&mut lex, &mut cmap, &mut total_entries, kind)?;
                        prev_tokens.clear();
                    }
                    "usecmap" => {
                        if let Some(Token::Name(base_name)) = prev_tokens.last() {
                            cmap.base_cmap_name = Some(base_name.as_ref().to_string());
                            if let Some(predef) = Self::from_predefined(base_name.as_ref()) {
                                cmap.base_cmap = Some(Box::new(predef));
                            }
                        }
                        prev_tokens.clear();
                    }
                    "def" => {
                        if prev_tokens.len() >= 2 {
                            let n = prev_tokens.len();
                            match (&prev_tokens[n - 2], &prev_tokens[n - 1]) {
                                (Token::Name(k), Token::Number(v)) if k == "WMode" => {
                                    cmap.wmode = if *v == 1 { 1 } else { 0 };
                                }
                                (Token::Name(k), Token::Name(v)) if k == "CMapName" => {
                                    cmap.name = Some(v.as_ref().to_string());
                                }
                                _ => {}
                            }
                        }
                        prev_tokens.clear();
                    }
                    _ => {
                        if prev_tokens.len() >= 16 {
                            prev_tokens.remove(0);
                        }
                        prev_tokens.push(tok);
                    }
                },
                _ => {
                    if prev_tokens.len() >= 16 {
                        prev_tokens.remove(0);
                    }
                    prev_tokens.push(tok);
                }
            }
        }

        cmap.finalize();
        Ok(cmap)
    }

    fn finalize(&mut self) {
        for b_idx in 0..4 {
            let raw_bf = std::mem::take(&mut self.bf_ranges[b_idx]);
            self.bf_ranges[b_idx] = flatten_bf_bucket(raw_bf);
            let raw_cid = std::mem::take(&mut self.cid_ranges[b_idx]);
            self.cid_ranges[b_idx] = flatten_cid_bucket(raw_cid, CidMapping::Normal);
            let raw_notdef = std::mem::take(&mut self.notdef_ranges[b_idx]);
            self.notdef_ranges[b_idx] = flatten_cid_bucket(raw_notdef, CidMapping::Notdef);
        }
        self.codespace_index = CodespaceIndex::from_ranges(&self.codespace_ranges);
    }

    fn chain(&self) -> impl Iterator<Item = &Self> {
        std::iter::successors(Some(self), |map| map.base_cmap.as_deref())
    }

    /// Looks up a character code, consulting the entire chain of normal mappings
    /// before trying any notdef mapping (ISO 32000-1 §9.7.6.2).
    pub fn lookup_cid(&self, code: u32, byte_len: u8) -> Option<u32> {
        let len = usize::from(byte_len);
        if !(1..=4).contains(&len) {
            return None;
        }
        let bytes = code.to_be_bytes();
        let valid = self
            .chain()
            .any(|map| map.matches_prefix(len, &bytes[4 - len..]))
            || self.chain().all(|map| map.codespace_ranges.is_empty());
        if valid && let Some(cid) = self.chain().find_map(|map| map.normal_cid(code, byte_len)) {
            return Some(cid);
        }
        self.lookup_notdef(code, byte_len)
    }

    /// Substitute CID for an undefined character in this CMap or its base.
    pub fn lookup_notdef(&self, code: u32, byte_len: u8) -> Option<u32> {
        let index = usize::from(byte_len.checked_sub(1)?);
        self.chain().find_map(|map| match map.builtin {
            BuiltinMapping::Predefined(cmap) => cmap.notdef(code, byte_len),
            BuiltinMapping::Identity => None,
            BuiltinMapping::None => {
                lookup_cid_range(map.notdef_ranges.get(index)?, code, CidMapping::Notdef)
            }
        })
    }

    fn normal_cid(&self, code: u32, byte_len: u8) -> Option<u32> {
        match self.builtin {
            BuiltinMapping::Identity => return Some(code),
            BuiltinMapping::Predefined(cmap) => return cmap.cid(code, byte_len),
            BuiltinMapping::None => {}
        }
        if !self.cid_chars.is_empty()
            && let Some(&cid) = self.cid_chars.get(&(byte_len, code))
        {
            return Some(cid);
        }
        lookup_cid_range(
            &self.cid_ranges[usize::from(byte_len - 1)],
            code,
            CidMapping::Normal,
        )
    }

    /// Looks up a Unicode string for a `(code, byte_len)` character code. The codes of predefined
    /// CMaps for Unicode are characters themselves.
    pub fn lookup_unicode(&self, code: u32, byte_len: u8) -> Option<String> {
        if !self.bf_chars.is_empty()
            && let Some(s) = self.bf_chars.get(&(byte_len, code))
        {
            return Some(s.clone());
        }
        if let Some(s) = self.lookup_bf_range(code, byte_len) {
            return Some(s);
        }
        if let BuiltinMapping::Predefined(cmap) = self.builtin {
            return cmap.character(code, byte_len).map(String::from);
        }
        if let Some(ref base) = self.base_cmap {
            return base.lookup_unicode(code, byte_len);
        }
        None
    }

    fn lookup_bf_range(&self, code: u32, byte_len: u8) -> Option<String> {
        if !(1..=4).contains(&byte_len) {
            return None;
        }
        // Each bucket is strictly sorted and disjoint by `start..=end`, so a single binary
        // search over `u32` is O(log n) with zero linear scan.
        let ranges = &self.bf_ranges[usize::from(byte_len - 1)];
        let mut lo = 0usize;
        let mut hi = ranges.len();
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if ranges[mid].start <= code {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return None;
        }
        let r = &ranges[lo - 1];
        if code > r.end {
            return None;
        }
        let offset = code - r.origin_start;
        match &self.bf_targets[r.target_id] {
            BfRangeTarget::Incrementing(base_bytes) => increment_utf16be(base_bytes, offset),
            BfRangeTarget::Array(arr) => arr.get(offset as usize).cloned(),
        }
    }

    fn matches_prefix(&self, len: usize, prefix: &[u8]) -> bool {
        if self.codespace_index.source_len == self.codespace_ranges.len() {
            self.codespace_index.matches_prefix(len, prefix)
        } else {
            // Callers can append ranges directly to the public vector.
            self.codespace_ranges
                .iter()
                .any(|r| usize::from(r.byte_len) == len && r.matches_prefix(prefix))
        }
    }

    /// Reads the next character code using local and inherited codespaces.
    pub fn next_code(&self, bytes: &[u8]) -> Option<(u32, u8)> {
        if bytes.is_empty() {
            return None;
        }
        let available = bytes.len().min(4);
        for len in 1..=available {
            if self
                .chain()
                .any(|map| map.matches_prefix(len, &bytes[..len]))
            {
                return Some((bytes_to_u32(&bytes[..len]), len as u8));
            }
        }
        // ISO 32000-1 §9.7.6.2: prefer the longest partial match, breaking
        // ties by shortest total code length. Never read beyond a truncated string.
        for matched in (1..=available.min(3)).rev() {
            for len in matched + 1..=4 {
                if self
                    .chain()
                    .any(|map| map.matches_prefix(len, &bytes[..matched]))
                {
                    let take = len.min(available);
                    return Some((bytes_to_u32(&bytes[..take]), take as u8));
                }
            }
        }
        let shortest = self
            .chain()
            .filter_map(|map| {
                if map.codespace_index.source_len == map.codespace_ranges.len() {
                    let min = map.codespace_index.min_len;
                    (min != 0).then_some(min)
                } else {
                    map.codespace_ranges
                        .iter()
                        .map(|r| r.byte_len)
                        .filter(|n| (1..=4).contains(n))
                        .min()
                }
            })
            .min()
            .unwrap_or(1);
        let take = usize::from(shortest).min(available);
        Some((bytes_to_u32(&bytes[..take]), take as u8))
    }

    /// Decodes a PDF string byte slice into a sequence of CIDs.
    pub fn decode_cids(&self, mut bytes: &[u8]) -> Vec<u32> {
        let mut out = Vec::new();
        while let Some((code, len)) = self.next_code(bytes) {
            let cid = self.lookup_cid(code, len).unwrap_or(0);
            out.push(cid);
            bytes = &bytes[len as usize..];
        }
        out
    }

    /// Decodes a PDF string byte slice into Unicode text using `bfchar`/`bfrange` mappings.
    pub fn decode_unicode(&self, mut bytes: &[u8]) -> String {
        let mut out = String::new();
        while let Some((code, len)) = self.next_code(bytes) {
            if let Some(s) = self.lookup_unicode(code, len) {
                out.push_str(&s);
            }
            bytes = &bytes[len as usize..];
        }
        out
    }

    /// Number of stored `bfrange` intervals (for diagnostics/testing).
    pub fn bf_range_count(&self) -> usize {
        self.bf_ranges.iter().map(Vec::len).sum()
    }

    /// Number of stored `cidrange` intervals (for diagnostics/testing).
    pub fn cid_range_count(&self) -> usize {
        self.cid_ranges.iter().map(Vec::len).sum()
    }
}

fn parse_codespace_range(
    lex: &mut CMapLexer<'_>,
    cmap: &mut CMap,
    total_entries: &mut usize,
) -> NovaResult<()> {
    while let Some(tok) = lex.next_token()? {
        match tok {
            Token::Word("endcodespacerange") => return Ok(()),
            Token::Hex(lo) => {
                let Some(Token::Hex(hi)) = lex.next_token()? else {
                    break;
                };
                *total_entries += 1;
                if *total_entries > MAX_CMAP_ENTRIES {
                    return Err(NovaError::LimitExceeded(
                        "CMap codespacerange entries exceeded budget".into(),
                    ));
                }
                let lo = lo.as_slice();
                let hi = hi.as_slice();
                if lo.is_empty() || lo.len() > 4 || lo.len() != hi.len() {
                    continue;
                }
                let mut low_bytes = [0u8; 4];
                let mut high_bytes = [0u8; 4];
                low_bytes[..lo.len()].copy_from_slice(lo);
                high_bytes[..hi.len()].copy_from_slice(hi);
                cmap.codespace_ranges.push(CodeSpaceRange {
                    low_bytes,
                    high_bytes,
                    byte_len: lo.len() as u8,
                });
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_bfchar(
    lex: &mut CMapLexer<'_>,
    cmap: &mut CMap,
    total_entries: &mut usize,
) -> NovaResult<()> {
    while let Some(tok) = lex.next_token()? {
        match tok {
            Token::Word("endbfchar") => return Ok(()),
            Token::Hex(src) => {
                let Some(dst_tok) = lex.next_token()? else {
                    break;
                };
                *total_entries += 1;
                if *total_entries > MAX_CMAP_ENTRIES {
                    return Err(NovaError::LimitExceeded(
                        "CMap bfchar entries exceeded budget".into(),
                    ));
                }
                let src = src.as_slice();
                if src.is_empty() || src.len() > 4 {
                    continue;
                }
                let code = bytes_to_u32(src);
                let byte_len = src.len() as u8;
                match dst_tok {
                    Token::Hex(dst) => {
                        if let Some(s) = decode_utf16be_bytes(dst.as_slice()) {
                            cmap.bf_chars.insert((byte_len, code), s);
                        }
                    }
                    Token::Name(name) => {
                        if let Some(s) = crate::encoding::glyph_name_to_unicode(name.as_ref()) {
                            cmap.bf_chars.insert((byte_len, code), s);
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_bfrange(
    lex: &mut CMapLexer<'_>,
    cmap: &mut CMap,
    total_entries: &mut usize,
) -> NovaResult<()> {
    while let Some(tok) = lex.next_token()? {
        match tok {
            Token::Word("endbfrange") => return Ok(()),
            Token::Hex(lo) => {
                let Some(Token::Hex(hi)) = lex.next_token()? else {
                    break;
                };
                let Some(dst_tok) = lex.next_token()? else {
                    break;
                };
                *total_entries += 1;
                if *total_entries > MAX_CMAP_ENTRIES {
                    return Err(NovaError::LimitExceeded(
                        "CMap bfrange entries exceeded budget".into(),
                    ));
                }

                // Consume array tokens even if source code is invalid so parser stays in sync.
                let parsed_target = match dst_tok {
                    Token::Hex(dst) => Some(BfRangeTarget::Incrementing(dst.into_vec())),
                    Token::ArrayStart => {
                        let mut arr = Vec::new();
                        while let Some(elem) = lex.next_token()? {
                            match elem {
                                Token::ArrayEnd => break,
                                Token::Hex(b) => {
                                    *total_entries += 1;
                                    if *total_entries > MAX_CMAP_ENTRIES {
                                        return Err(NovaError::LimitExceeded(
                                            "CMap bfrange array exceeded budget".into(),
                                        ));
                                    }
                                    arr.push(
                                        decode_utf16be_bytes(b.as_slice()).unwrap_or_default(),
                                    );
                                }
                                Token::Name(n) => {
                                    *total_entries += 1;
                                    if *total_entries > MAX_CMAP_ENTRIES {
                                        return Err(NovaError::LimitExceeded(
                                            "CMap bfrange array exceeded budget".into(),
                                        ));
                                    }
                                    arr.push(
                                        crate::encoding::glyph_name_to_unicode(n.as_ref())
                                            .unwrap_or_default(),
                                    );
                                }
                                _ => {}
                            }
                        }
                        Some(BfRangeTarget::Array(arr))
                    }
                    _ => None,
                };

                let lo = lo.as_slice();
                let hi = hi.as_slice();
                if lo.is_empty() || lo.len() > 4 || lo.len() != hi.len() {
                    continue;
                }
                let start = bytes_to_u32(lo);
                let end = bytes_to_u32(hi);
                if start > end {
                    continue;
                }
                if let Some(target) = parsed_target {
                    let target_id = cmap.bf_targets.len();
                    cmap.bf_targets.push(target);
                    cmap.bf_ranges[lo.len() - 1].push(BfRange {
                        start,
                        end,
                        origin_start: start,
                        target_id,
                    });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_cidchar(
    lex: &mut CMapLexer<'_>,
    cmap: &mut CMap,
    total_entries: &mut usize,
    kind: CidMapping,
) -> NovaResult<()> {
    let end = match kind {
        CidMapping::Normal => "endcidchar",
        CidMapping::Notdef => "endnotdefchar",
    };
    while let Some(tok) = lex.next_token()? {
        match tok {
            Token::Word(w) if w == end => return Ok(()),
            Token::Hex(src) => {
                let Some(Token::Number(cid)) = lex.next_token()? else {
                    break;
                };
                *total_entries += 1;
                if *total_entries > MAX_CMAP_ENTRIES {
                    return Err(NovaError::LimitExceeded(
                        "CMap cidchar entries exceeded budget".into(),
                    ));
                }
                let src = src.as_slice();
                if src.is_empty() || src.len() > 4 || cid < 0 {
                    continue;
                }
                let code = bytes_to_u32(src);
                if let Ok(cid_u32) = u32::try_from(cid) {
                    match kind {
                        CidMapping::Normal => {
                            cmap.cid_chars.insert((src.len() as u8, code), cid_u32);
                        }
                        CidMapping::Notdef => cmap.notdef_ranges[src.len() - 1].push(CidRange {
                            start: code,
                            end: code,
                            start_cid: cid_u32,
                        }),
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_cidrange(
    lex: &mut CMapLexer<'_>,
    cmap: &mut CMap,
    total_entries: &mut usize,
    kind: CidMapping,
) -> NovaResult<()> {
    let end = match kind {
        CidMapping::Normal => "endcidrange",
        CidMapping::Notdef => "endnotdefrange",
    };
    while let Some(tok) = lex.next_token()? {
        match tok {
            Token::Word(w) if w == end => return Ok(()),
            Token::Hex(lo) => {
                let Some(Token::Hex(hi)) = lex.next_token()? else {
                    break;
                };
                let Some(Token::Number(start_cid)) = lex.next_token()? else {
                    break;
                };
                *total_entries += 1;
                if *total_entries > MAX_CMAP_ENTRIES {
                    return Err(NovaError::LimitExceeded(
                        "CMap cidrange entries exceeded budget".into(),
                    ));
                }
                let lo = lo.as_slice();
                let hi = hi.as_slice();
                if lo.is_empty() || lo.len() > 4 || lo.len() != hi.len() || start_cid < 0 {
                    continue;
                }
                let start = bytes_to_u32(lo);
                let end = bytes_to_u32(hi);
                if start > end {
                    continue;
                }
                if let Ok(cid_u32) = u32::try_from(start_cid) {
                    let ranges = match kind {
                        CidMapping::Normal => &mut cmap.cid_ranges,
                        CidMapping::Notdef => &mut cmap.notdef_ranges,
                    };
                    ranges[lo.len() - 1].push(CidRange {
                        start,
                        end,
                        start_cid: cid_u32,
                    });
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn lookup_cid_range(ranges: &[CidRange], code: u32, kind: CidMapping) -> Option<u32> {
    let pos = ranges.partition_point(|r| r.start <= code);
    let range = *ranges.get(pos.checked_sub(1)?)?;
    if code > range.end {
        return None;
    }
    kind.cid_at(range, code)
}

/// Flattens overlapping `CidRange` intervals for a single `byte_len` into strictly sorted,
/// disjoint intervals preserving PDF CMap last-wins precedence in O(n log n) time.
fn flatten_cid_bucket(bucket: Vec<CidRange>, kind: CidMapping) -> Vec<CidRange> {
    if bucket.len() <= 1 || bucket.windows(2).all(|w| w[0].end < w[1].start) {
        return bucket;
    }

    let mut out: Vec<CidRange> = Vec::with_capacity(bucket.len());
    let mut last_prio: Option<usize> = None;
    sweep_last_wins(
        &bucket,
        |r| (r.start, r.end),
        |prio, seg_start, seg_end| {
            let r = bucket[prio];
            let Some(start_cid) = kind.cid_at(r, seg_start) else {
                last_prio = None;
                return;
            };
            if last_prio == Some(prio)
                && let Some(prev) = out.last_mut()
                && prev.end.checked_add(1) == Some(seg_start)
            {
                prev.end = seg_end;
                return;
            }
            out.push(CidRange {
                start: seg_start,
                end: seg_end,
                start_cid,
            });
            last_prio = Some(prio);
        },
    );
    out
}

/// Flattens overlapping `BfRange` intervals for a single `byte_len` into strictly sorted,
/// disjoint intervals preserving PDF CMap last-wins precedence in O(n log n) time without cloning
/// targets.
fn flatten_bf_bucket(bucket: Vec<BfRange>) -> Vec<BfRange> {
    if bucket.len() <= 1 || bucket.windows(2).all(|w| w[0].end < w[1].start) {
        return bucket;
    }

    let mut out: Vec<BfRange> = Vec::with_capacity(bucket.len());
    let mut last_prio: Option<usize> = None;
    sweep_last_wins(
        &bucket,
        |r| (r.start, r.end),
        |prio, seg_start, seg_end| {
            let r = bucket[prio];
            if last_prio == Some(prio)
                && let Some(prev) = out.last_mut()
                && prev.end.checked_add(1) == Some(seg_start)
            {
                prev.end = seg_end;
                return;
            }
            out.push(BfRange {
                start: seg_start,
                end: seg_end,
                origin_start: r.origin_start,
                target_id: r.target_id,
            });
            last_prio = Some(prio);
        },
    );
    out
}

/// O(k log k) sweep-line that projects `items` (where higher slice index = higher priority)
/// onto strictly disjoint, sorted inclusive intervals `[seg_start, seg_end]`.
fn sweep_last_wins<T>(
    items: &[T],
    bounds: impl Fn(&T) -> (u32, u32),
    mut emit: impl FnMut(usize, u32, u32),
) {
    let k = items.len();
    if k == 0 {
        return;
    }
    let mut by_start: Vec<(u64, u64, usize)> = Vec::with_capacity(k);
    for (prio, item) in items.iter().enumerate() {
        let (s, e) = bounds(item);
        if s <= e {
            by_start.push((u64::from(s), u64::from(e) + 1, prio));
        }
    }
    by_start.sort_unstable_by_key(|&(s, _, prio)| (s, prio));

    // Max-heap by `(prio, end_excl)`: top entry is always the highest-priority active range.
    let mut active: BinaryHeap<(usize, u64)> = BinaryHeap::new();
    let mut idx = 0usize;
    let mut cur = 0u64;

    while idx < by_start.len() || !active.is_empty() {
        while let Some(&(_, end_excl)) = active.peek() {
            if end_excl <= cur {
                active.pop();
            } else {
                break;
            }
        }
        if active.is_empty() {
            if idx >= by_start.len() {
                break;
            }
            cur = by_start[idx].0;
        }
        while idx < by_start.len() && by_start[idx].0 <= cur {
            let (_, end_excl, prio) = by_start[idx];
            if end_excl > cur {
                active.push((prio, end_excl));
            }
            idx += 1;
        }
        while let Some(&(_, end_excl)) = active.peek() {
            if end_excl <= cur {
                active.pop();
            } else {
                break;
            }
        }
        let Some(&(top_prio, top_end_excl)) = active.peek() else {
            continue;
        };
        let next_start = if idx < by_start.len() {
            by_start[idx].0
        } else {
            u64::MAX
        };
        let seg_end_excl = top_end_excl.min(next_start);
        if seg_end_excl > cur {
            emit(top_prio, cur as u32, (seg_end_excl - 1) as u32);
            cur = seg_end_excl;
        }
    }
}

#[inline]
fn set_byte_range(mask: &mut [u64; 4], lo: u8, hi: u8) {
    if lo > hi {
        return;
    }
    for b in lo..=hi {
        mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
    }
}

#[inline]
fn byte_bit_is_set(mask: &[u64; 4], b: u8) -> bool {
    (mask[usize::from(b >> 6)] & (1u64 << (b & 63))) != 0
}

/// Returns `true` if `r`'s per-byte rectangle equals the exact contiguous integer interval
/// `[bytes_to_u32(low), bytes_to_u32(high)]`.
fn is_contiguous_1d_codespace(r: &CodeSpaceRange) -> bool {
    let len = usize::from(r.byte_len);
    let mut found_diff = false;
    for i in 0..len {
        if found_diff {
            if r.low_bytes[i] != 0x00 || r.high_bytes[i] != 0xFF {
                return false;
            }
        } else if r.low_bytes[i] != r.high_bytes[i] {
            found_diff = true;
        }
    }
    true
}

#[inline]
fn bytes_to_u32(bytes: &[u8]) -> u32 {
    let mut v = 0u32;
    for &b in bytes {
        v = (v << 8) | u32::from(b);
    }
    v
}

/// Decodes a big-endian UTF-16 byte slice into a Rust `String`.
fn decode_utf16be_bytes(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    if bytes.len() == 1 {
        return char::from_u32(u32::from(bytes[0])).map(String::from);
    }
    if bytes.len() == 2 {
        let u = u16::from_be_bytes([bytes[0], bytes[1]]);
        return char::from_u32(u32::from(u)).map(String::from);
    }
    let mut units = Vec::with_capacity(bytes.len().div_ceil(2));
    let mut i = 0;
    while i + 1 < bytes.len() {
        units.push(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
        i += 2;
    }
    if i < bytes.len() {
        units.push(u16::from(bytes[i]));
    }
    let s: String = std::char::decode_utf16(units)
        .filter_map(|r| r.ok())
        .collect();
    if s.is_empty() { None } else { Some(s) }
}

/// Increments the last UTF-16BE code unit (or single byte) of `base` by `offset` safely.
fn increment_utf16be(base: &[u8], offset: u32) -> Option<String> {
    if base.is_empty() {
        return None;
    }
    if base.len() == 1 {
        let code = u32::from(base[0]).checked_add(offset)?;
        return char::from_u32(code).map(String::from);
    }
    if base.len() == 2 {
        let start = u32::from(u16::from_be_bytes([base[0], base[1]]));
        let target = start.checked_add(offset)?;
        if (0xD800..=0xDFFF).contains(&target) {
            return None;
        }
        return char::from_u32(target).map(String::from);
    }
    // Multi-unit UTF-16BE string: increment the final 16-bit code unit without overflow.
    let mut units = Vec::with_capacity(base.len() / 2);
    let mut i = 0;
    while i + 1 < base.len() {
        units.push(u16::from_be_bytes([base[i], base[i + 1]]));
        i += 2;
    }
    if let Some(last) = units.last_mut() {
        let incremented = u32::from(*last).checked_add(offset)?;
        if incremented > 0xFFFF {
            return None;
        }
        *last = incremented as u16;
    }
    let s: String = std::char::decode_utf16(units)
        .filter_map(|r| r.ok())
        .collect();
    if s.is_empty() { None } else { Some(s) }
}

/// Stack-allocated short hex byte buffer (zero heap allocation for <= 8 bytes, which covers
/// 99.9%+ of CMap hex tokens).
#[derive(Debug, Clone)]
enum SmallHex {
    Inline { buf: [u8; 8], len: u8 },
    Heap(Vec<u8>),
}

impl SmallHex {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn into_vec(self) -> Vec<u8> {
        match self {
            Self::Inline { buf, len } => buf[..usize::from(len)].to_vec(),
            Self::Heap(v) => v,
        }
    }
}

#[derive(Debug, Clone)]
enum Token<'a> {
    Hex(SmallHex),
    Name(Cow<'a, str>),
    Number(i64),
    Word(&'a str),
    ArrayStart,
    ArrayEnd,
}

struct CMapLexer<'a> {
    data: &'a [u8],
    pos: usize,
    tokens_emitted: usize,
    max_tokens: usize,
}

impl<'a> CMapLexer<'a> {
    fn new(data: &'a [u8], budget: &Budget) -> Self {
        Self {
            data,
            pos: 0,
            tokens_emitted: 0,
            max_tokens: budget.max_ps_ops.min(MAX_CMAP_TOKENS),
        }
    }

    fn skip_ws_and_comments(&mut self) {
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            if b == b'%' {
                while self.pos < self.data.len()
                    && self.data[self.pos] != b'\n'
                    && self.data[self.pos] != b'\r'
                {
                    self.pos += 1;
                }
            } else if is_ps_ws(b) {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn next_token(&mut self) -> NovaResult<Option<Token<'a>>> {
        loop {
            self.skip_ws_and_comments();
            if self.pos >= self.data.len() {
                return Ok(None);
            }
            self.tokens_emitted += 1;
            if self.tokens_emitted > self.max_tokens {
                return Err(NovaError::LimitExceeded(
                    "CMap token count exceeded budget".into(),
                ));
            }

            let b = self.data[self.pos];
            match b {
                b'<' => {
                    if self.pos + 1 < self.data.len() && self.data[self.pos + 1] == b'<' {
                        self.pos += 2;
                        return Ok(Some(Token::Word("<<")));
                    }
                    return self.read_hex_string().map(Some);
                }
                b'>' => {
                    if self.pos + 1 < self.data.len() && self.data[self.pos + 1] == b'>' {
                        self.pos += 2;
                        return Ok(Some(Token::Word(">>")));
                    }
                    self.pos += 1;
                }
                b'[' => {
                    self.pos += 1;
                    return Ok(Some(Token::ArrayStart));
                }
                b']' => {
                    self.pos += 1;
                    return Ok(Some(Token::ArrayEnd));
                }
                b'(' => {
                    self.skip_literal_string();
                }
                b'/' => {
                    self.pos += 1;
                    let start = self.pos;
                    while self.pos < self.data.len()
                        && !is_ps_delim(self.data[self.pos])
                        && self.pos - start < 256
                    {
                        self.pos += 1;
                    }
                    let name = String::from_utf8_lossy(&self.data[start..self.pos]);
                    return Ok(Some(Token::Name(name)));
                }
                _ => {
                    let start = self.pos;
                    while self.pos < self.data.len()
                        && !is_ps_delim(self.data[self.pos])
                        && self.pos - start < 256
                    {
                        self.pos += 1;
                    }
                    // If token was overly long, advance past the rest of it safely.
                    while self.pos < self.data.len() && !is_ps_delim(self.data[self.pos]) {
                        self.pos += 1;
                    }
                    let raw = &self.data[start..self.pos.min(start + 256)];
                    let s = std::str::from_utf8(raw).unwrap_or("");
                    if !raw.is_empty()
                        && (raw[0].is_ascii_digit() || raw[0] == b'-' || raw[0] == b'+')
                        && let Ok(n) = s.parse::<i64>()
                    {
                        return Ok(Some(Token::Number(n)));
                    }
                    return Ok(Some(Token::Word(s)));
                }
            }
        }
    }

    fn read_hex_string(&mut self) -> NovaResult<Token<'a>> {
        self.pos += 1; // consume '<'
        let mut bytes = [0u8; MAX_HEX_DIGITS / 2];
        let mut byte_len = 0usize;
        let mut nibble_count = 0usize;
        let mut hi: Option<u8> = None;
        let mut overflow = false;
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            if b == b'>' {
                break;
            }
            if is_ps_ws(b) {
                continue;
            }
            if let Some(nib) = hex_val(b) {
                if nibble_count < MAX_HEX_DIGITS {
                    nibble_count += 1;
                    if let Some(h) = hi.take() {
                        bytes[byte_len] = (h << 4) | nib;
                        byte_len += 1;
                    } else {
                        hi = Some(nib);
                    }
                } else {
                    overflow = true;
                }
            }
        }
        if overflow {
            return Err(NovaError::LimitExceeded(
                "CMap hex token exceeded maximum length".into(),
            ));
        }
        if let Some(h) = hi {
            bytes[byte_len] = h << 4;
            byte_len += 1;
        }
        let hex = if byte_len <= 8 {
            let mut inline = [0u8; 8];
            inline[..byte_len].copy_from_slice(&bytes[..byte_len]);
            SmallHex::Inline {
                buf: inline,
                len: byte_len as u8,
            }
        } else {
            SmallHex::Heap(bytes[..byte_len].to_vec())
        };
        Ok(Token::Hex(hex))
    }

    fn skip_literal_string(&mut self) {
        self.pos += 1; // consume '('
        let mut depth = 1usize;
        while self.pos < self.data.len() && depth > 0 {
            let b = self.data[self.pos];
            self.pos += 1;
            match b {
                b'\\' => {
                    if self.pos < self.data.len() {
                        self.pos += 1;
                    }
                }
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
        }
    }
}

#[inline]
fn is_ps_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0C)
}

#[inline]
fn is_ps_delim(b: u8) -> bool {
    is_ps_ws(b)
        || matches!(
            b,
            b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
        )
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bfchar_bfrange_cidrange_and_usecmap() {
        let cmap_src = br#"
/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/Identity-H usecmap
/CMapName /TestCMap def
/WMode 0 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
2 beginbfchar
<0001> <0041>
<0002> <00660069>
endbfchar
2 beginbfrange
<0010> <0012> <0061>
<0020> <0021> [<0058> <0059>]
endbfrange
1 begincidrange
<0001> <0010> 100
endcidrange
endcmap
"#;
        let cmap = CMap::parse(cmap_src, &Budget::default()).unwrap();
        assert_eq!(cmap.name.as_deref(), Some("TestCMap"));
        assert_eq!(cmap.wmode, 0);
        assert_eq!(cmap.base_cmap_name.as_deref(), Some("Identity-H"));

        assert_eq!(cmap.lookup_unicode(0x0001, 2).as_deref(), Some("A"));
        assert_eq!(cmap.lookup_unicode(0x0002, 2).as_deref(), Some("fi"));
        assert_eq!(cmap.lookup_unicode(0x0010, 2).as_deref(), Some("a"));
        assert_eq!(cmap.lookup_unicode(0x0012, 2).as_deref(), Some("c"));
        assert_eq!(cmap.lookup_unicode(0x0020, 2).as_deref(), Some("X"));
        assert_eq!(cmap.lookup_unicode(0x0021, 2).as_deref(), Some("Y"));

        assert_eq!(cmap.lookup_cid(0x0001, 2), Some(100));
        assert_eq!(cmap.lookup_cid(0x0005, 2), Some(104));
        // Falls back to Identity-H via usecmap:
        assert_eq!(cmap.lookup_cid(0x1234, 2), Some(0x1234));

        assert_eq!(
            cmap.decode_unicode(&[0x00, 0x01, 0x00, 0x02, 0x00, 0x11]),
            "Afib"
        );
    }

    #[test]
    fn notdef_ranges_are_constant_across_splits_and_block_boundaries() {
        let cmap = CMap::parse(
            b"1 begincodespacerange <00000000> <FFFFFFFF> endcodespacerange
              1 beginnotdefrange <00000000> <FFFFFFFF> 37 endnotdefrange
              2 beginnotdefchar <00000020> 8 <00000040> 9 endnotdefchar
              1 beginnotdefrange <00000030> <00000050> 42 endnotdefrange
              1 beginnotdefchar <00000031> 0 endnotdefchar",
            &Budget::default(),
        )
        .unwrap();
        assert_eq!(cmap.notdef_ranges[3].len(), 7);
        for (code, cid) in [
            (0, 37),
            (0x20, 8),
            (0x21, 37),
            (0x30, 42),
            (0x31, 0),
            (0x32, 42),
            (0x40, 42),
            (0x50, 42),
            (0x51, 37),
            (u32::MAX, 37),
        ] {
            assert_eq!(cmap.lookup_cid(code, 4), Some(cid), "{code:X}");
        }
    }

    #[test]
    fn notdef_keys_include_byte_length_and_pad_odd_hex_digits_on_the_right() {
        let cmap = CMap::parse(
            b"4 begincodespacerange
                <10> <7F> <0080> <00FF> <810000> <81FFFF> <82000000> <82FFFFFF>
              endcodespacerange
              4 beginnotdefchar <4> 1 <00 8> 2 <81 00 0> 3 <8200000> 4 endnotdefchar
              4 beginnotdefrange
                <41> <4F> 5 <009> <00AF> 6 <81001> <810020> 7 <8200001> <82000020> 8
              endnotdefrange",
            &Budget::default(),
        )
        .unwrap();
        assert_eq!(
            cmap.decode_cids(&[
                0x40, 0, 0x80, 0x81, 0, 0, 0x82, 0, 0, 0, 0x4f, 0, 0xa2, 0x81, 0, 0x1a, 0x82, 0, 0,
                0x20, 0x50,
            ]),
            [1, 2, 3, 4, 5, 6, 7, 8, 0]
        );
        assert_eq!(cmap.lookup_cid(0x40, 2), None);
        assert_eq!(cmap.lookup_cid(0x80, 1), None);
        assert_eq!(cmap.lookup_unicode(0x40, 1), None);
    }

    #[test]
    fn normal_mappings_in_any_base_precede_local_notdef() {
        let parse = |src: &[u8]| CMap::parse(src, &Budget::default()).unwrap();
        let base = parse(
            b"1 begincodespacerange <00> <7F> endcodespacerange
            2 begincidchar <41> 0 <42> 2 endcidchar
            1 begincidrange <43> <44> 3 endcidrange
            1 beginnotdefchar <45> 5 endnotdefchar
            1 beginnotdefrange <46> <49> 6 endnotdefrange",
        );
        let mut middle = parse(b"1 beginnotdefchar <47> 7 endnotdefchar");
        middle.set_base(base);
        let mut child = parse(
            b"1 begincodespacerange <8000> <80FF> endcodespacerange
            2 beginnotdefrange <41> <44> 20 <8000> <80FF> 11 endnotdefrange
            1 beginnotdefchar <48> 8 endnotdefchar
            1 begincidchar <49> 9 endcidchar",
        );
        child.set_base(middle);
        assert_eq!(
            child.decode_cids(b"ABCDEFGHIJ\x80\x12"),
            [0, 2, 3, 4, 5, 6, 7, 8, 9, 0, 11]
        );
        let derived = parse(
            b"/Identity-H usecmap
            1 beginnotdefrange <0000> <FFFF> 55 endnotdefrange",
        );
        assert_eq!(derived.decode_cids(&[0x12, 0x34]), [0x1234]);

        // A predefined base cannot supply a normal mapping for a code length
        // introduced only by its child.
        let extended = parse(
            b"/UniJIS-UTF16-H usecmap
              1 begincodespacerange <FF> <FF> endcodespacerange
              1 beginnotdefchar <FF> 23 endnotdefchar",
        );
        assert_eq!(extended.decode_cids(&[0xFF, 0, 0x41]), [23, 34]);
    }

    #[test]
    fn predefined_notdef_ranges_keep_their_code_width_and_constant_cid() {
        // The vertical CMap inherits the horizontal one's notdef range in Adobe's files.
        for name in ["90ms-RKSJ-H", "90ms-RKSJ-V"] {
            let cmap = CMap::from_predefined(name).unwrap();
            for code in 0..=0x1f {
                assert_eq!(cmap.lookup_notdef(code, 1), Some(231), "{name}");
                assert_eq!(cmap.lookup_cid(code, 1), Some(231), "{name}");
            }
            assert_eq!(cmap.lookup_notdef(0, 2), None);
            assert_eq!(cmap.lookup_notdef(0x20, 1), None);
            assert_eq!(cmap.lookup_cid(0x20, 1), Some(231));
        }
    }

    #[test]
    fn usecmap_inherits_predefined_notdef_after_all_normal_mappings() {
        let child = CMap::parse(
            b"/90ms-RKSJ-H usecmap
              1 begincidchar <01> 17 endcidchar
              1 beginnotdefchar <02> 0 endnotdefchar
              1 beginnotdefrange <1F> <21> 42 endnotdefrange",
            &Budget::default(),
        )
        .unwrap();
        assert_eq!(child.lookup_notdef(1, 1), Some(231));
        assert_eq!(child.lookup_notdef(2, 1), Some(0));
        assert_eq!(child.lookup_notdef(0x21, 1), Some(42));
        assert_eq!(
            child.decode_cids(&[0, 1, 2, 3, 0x1f, 0x20, 0x21]),
            [231, 17, 0, 231, 42, 231, 232]
        );
    }

    #[test]
    fn invalid_codes_take_longest_prefix_then_shortest_length_and_only_use_notdef() {
        let cmap = CMap::parse(
            b"4 begincodespacerange
                <20> <7F> <8140> <827E> <819001> <81900F> <81908000> <819080FF>
              endcodespacerange
              3 begincidchar <41> 1 <8100> 90 <FF> 91 endcidchar
              5 beginnotdefchar
                <8100> 2 <819000> 3 <FF> 4 <8190> 5 <81> 6
              endnotdefchar",
            &Budget::default(),
        )
        .unwrap();
        // One matching byte in all three multibyte ranges, then two in the longer two.
        assert_eq!(
            cmap.decode_cids(&[0x81, 0, 0x41, 0x81, 0x90, 0, 0x41]),
            [2, 1, 3, 1]
        );
        // No common prefix, or only part of the code left at end of string.
        assert_eq!(cmap.decode_cids(&[0xff, 0x41, 0x81, 0x90]), [4, 1, 5]);
        assert_eq!(cmap.decode_cids(&[0x81]), [6]);
        assert_eq!(cmap.decode_cids(&[0x82, 0x10, 0x41]), [0, 1]);
        assert_eq!(
            cmap.next_code(&[0x81, 0x90, 0x80, 0x41]),
            Some((0x81908041, 4))
        );
        assert_eq!(cmap.next_code(&[]), None);
    }

    #[test]
    fn invalid_notdef_entries_are_ignored_without_losing_following_blocks() {
        let cmap = CMap::parse(
            b"4 beginnotdefchar <> 1 <0000000000> 2 <41> -3 <42> 4294967296 endnotdefchar
              3 beginnotdefrange <40> <0042> 4 <42> <40> 5 <40> <42> -6 endnotdefrange
              1 beginnotdefchar <43> 7 endnotdefchar",
            &Budget::default(),
        )
        .unwrap();
        assert_eq!(cmap.decode_cids(b"ABC"), [0, 0, 7]);
    }

    #[test]
    fn identity_h_and_v() {
        let h = CMap::identity_h();
        let v = CMap::identity_v();
        assert_eq!(h.wmode, 0);
        assert!(!h.is_vertical());
        assert_eq!(v.wmode, 1);
        assert!(v.is_vertical());
        assert_eq!(
            h.decode_cids(&[0x00, 0x41, 0x12, 0x34]),
            vec![0x0041, 0x1234]
        );
        assert_eq!(v.decode_cids(&[0x00, 0x42]), vec![0x0042]);
    }

    #[test]
    fn hostile_four_billion_range_and_24_digit_hex_token_do_not_oom() {
        // 4,294,967,296 codes in a single bfrange + cidrange, plus 24-digit hex tokens!
        let hostile = br#"
begincmap
1 begincodespacerange
<00000000> <FFFFFFFF>
endcodespacerange
2 beginbfrange
<00000000> <FFFFFFFF> <0020>
<000000000000000000000000> <FFFFFFFFFFFFFFFFFFFFFFFF> <0041>
endbfrange
1 begincidrange
<00000000> <FFFFFFFF> 0
endcidrange
1 beginbfchar
<000000000000000000000001> <004100420043004400450046>
endbfchar
endcmap
"#;
        let cmap = CMap::parse(hostile, &Budget::default()).unwrap();
        // Stored as a single compact interval (never expanded into 4B entries).
        assert_eq!(cmap.bf_range_count(), 1);
        assert_eq!(cmap.cid_range_count(), 1);
        assert_eq!(cmap.lookup_unicode(0x0000_0000, 4).as_deref(), Some(" "));
        assert_eq!(cmap.lookup_unicode(0x0000_0021, 4).as_deref(), Some("A"));
        assert_eq!(cmap.lookup_cid(0xABCD_1234, 4), Some(0xABCD_1234));
    }

    #[test]
    fn predefined_unicode_cmaps_give_cids_of_their_collection() {
        // '中', 'A' and '가', which only Korean fonts have.
        let text = "中A가";
        for (family, expected) in [
            ("UniJIS", [2980, 34, 0]),
            ("UniGB", [4559, 34, 0]),
            ("UniCNS", [661, 34, 0]),
            ("UniKS", [6922, 34, 1086]),
        ] {
            let utf16: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
            let utf32: Vec<u8> = text
                .chars()
                .flat_map(|c| u32::from(c).to_be_bytes())
                .collect();
            for (form, codes) in [
                ("UCS2", &utf16[..]),
                ("UTF16", &utf16),
                ("UTF32", &utf32),
                ("UTF8", text.as_bytes()),
            ] {
                for (mode, wmode) in [("H", 0), ("V", 1)] {
                    let name = format!("{family}-{form}-{mode}");
                    let cmap = CMap::from_predefined(&name).unwrap();
                    assert_eq!(cmap.wmode, wmode, "{name}");
                    assert_eq!(cmap.decode_cids(codes), expected, "{name}");
                    assert_eq!(cmap.decode_unicode(codes), text, "{name}");
                }
            }
        }
        assert!(CMap::from_predefined("UniXX-UTF16-H").is_none());
        assert!(CMap::from_predefined("UniJIS-UTF16").is_none());
    }

    #[test]
    fn surrogate_pairs_are_one_character() {
        // U+20BB7, U+20B9F, U+29E3D, U+3042 and U+1F600, which is in no collection.
        let codes = [
            0xD8, 0x42, 0xDF, 0xB7, 0xD8, 0x42, 0xDF, 0x9F, 0xD8, 0x67, 0xDE, 0x3D, 0x30, 0x42,
            0xD8, 0x3D, 0xDE, 0x00,
        ];
        let text = "\u{20BB7}\u{20B9F}\u{29E3D}あ\u{1F600}";
        let japanese = CMap::from_predefined("UniJIS-UTF16-H").unwrap();
        assert_eq!(japanese.decode_cids(&codes), [13706, 13803, 20315, 843, 0]);
        assert_eq!(japanese.decode_unicode(&codes), text);
        assert_eq!(japanese.next_code(&codes), Some((0xD842_DFB7, 4)));
        // U+242EE, U+27FF9 and U+2F800.
        let codes = [
            0xD8, 0x50, 0xDE, 0xEE, 0xD8, 0x5F, 0xDF, 0xF9, 0xD8, 0x7E, 0xDC, 0x00,
        ];
        let chinese = CMap::from_predefined("UniCNS-UTF16-V").unwrap();
        assert_eq!(chinese.decode_cids(&codes), [18501, 16061, 0]);
        // Half of a pair is a code of two bytes without a character.
        assert_eq!(japanese.lookup_unicode(0xD842, 2), None);
        assert_eq!(japanese.lookup_cid(0xD842, 2), None);
        assert_eq!(japanese.lookup_cid(0xD842_0041, 4), None);
    }

    #[test]
    fn half_width_and_vertical_variants_change_only_their_characters() {
        let cid = |name: &str, code| CMap::from_predefined(name).unwrap().lookup_cid(code, 2);
        assert_eq!(cid("UniJIS-UCS2-H", 0x41), Some(34));
        assert_eq!(cid("UniJIS-UCS2-HW-H", 0x41), Some(264));
        assert_eq!(cid("UniJIS-UCS2-HW-H", 0x5C), Some(8719));
        assert_eq!(cid("UniJIS-UCS2-HW-V", 0x41), Some(264));
        for name in ["UniJIS-UCS2-H", "UniJIS-UCS2-HW-H", "UniJIS-UCS2-HW-V"] {
            assert_eq!(cid(name, 0x3042), Some(843), "{name}");
        }
        // The ideographic comma and, as Adobe-CNS1 has no vertical one, the left parenthesis.
        for (family, code, horizontal, vertical) in [
            ("UniJIS", 0x3001, 634, 7887),
            ("UniGB", 0x3001, 97, 575),
            ("UniCNS", 0xFF08, 128, 130),
            ("UniKS", 0x3001, 102, 8056),
        ] {
            for (mode, expected) in [("H", horizontal), ("V", vertical)] {
                let name = format!("{family}-UTF16-{mode}");
                assert_eq!(cid(&name, code), Some(expected), "{name}");
            }
        }
    }

    #[test]
    fn four_byte_legacy_codes() {
        let gb18030 = CMap::from_predefined("GBK2K-H").unwrap();
        // U+3400 and U+4E2D.
        let codes = [0x81, 0x39, 0xEE, 0x39, 0xD6, 0xD0];
        assert_eq!(gb18030.next_code(&codes), Some((0x8139_EE39, 4)));
        let by_character = CMap::from_predefined("UniGB-UTF16-H").unwrap();
        let expected = by_character.decode_cids(&[0x34, 0x00, 0x4E, 0x2D]);
        assert_eq!(gb18030.decode_cids(&codes), expected);
        assert!(!expected.contains(&0));
    }

    #[test]
    fn overlapping_ranges_preserve_last_wins_precedence() {
        let cmap_src = br#"
begincmap
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
3 begincidrange
<0000> <0064> 1000
<0010> <0020> 2000
<0018> <0030> 3000
endcidrange
3 beginbfrange
<0000> <0064> <0041>
<0010> <0012> [<0058> <0059> <005A>]
<0011> <0013> <0061>
endbfrange
endcmap
"#;
        let cmap = CMap::parse(cmap_src, &Budget::default()).unwrap();
        // CID ranges: [0..15]->1000+, [16..23]->2000+, [24..48]->3000+, [49..100]->1049+
        assert_eq!(cmap.lookup_cid(0x0000, 2), Some(1000));
        assert_eq!(cmap.lookup_cid(0x000F, 2), Some(1015));
        assert_eq!(cmap.lookup_cid(0x0010, 2), Some(2000));
        assert_eq!(cmap.lookup_cid(0x0017, 2), Some(2007));
        assert_eq!(cmap.lookup_cid(0x0018, 2), Some(3000));
        assert_eq!(cmap.lookup_cid(0x0030, 2), Some(3024));
        assert_eq!(cmap.lookup_cid(0x0031, 2), Some(1049));
        assert_eq!(cmap.lookup_cid(0x0064, 2), Some(1100));

        // BF ranges: 0x0010 -> 'X', 0x0011 -> 'a', 0x0012 -> 'b', 0x0013 -> 'c', 0x0014 -> 'A'+0x14 = 'U'
        assert_eq!(cmap.lookup_unicode(0x0000, 2).as_deref(), Some("A"));
        assert_eq!(cmap.lookup_unicode(0x0010, 2).as_deref(), Some("X"));
        assert_eq!(cmap.lookup_unicode(0x0011, 2).as_deref(), Some("a"));
        assert_eq!(cmap.lookup_unicode(0x0012, 2).as_deref(), Some("b"));
        assert_eq!(cmap.lookup_unicode(0x0013, 2).as_deref(), Some("c"));
        assert_eq!(cmap.lookup_unicode(0x0014, 2).as_deref(), Some("U"));
    }

    #[test]
    fn hostile_overlapping_wide_and_narrow_ranges_lookup_is_logarithmic() {
        use std::fmt::Write as _;
        use std::time::Instant;

        let mut src = String::with_capacity(512 * 1024);
        src.push_str("begincmap\n1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n");
        // 1 wide range covering 0x0000..=0xFFFF followed by 10,000 narrow ranges
        src.push_str("10001 begincidrange\n<0000> <FFFF> 100\n");
        for i in 0u32..10_000 {
            let c = i * 4 + 2;
            let _ = writeln!(src, "<{c:04X}> <{c:04X}> {}", 50_000 + i);
        }
        src.push_str("endcidrange\n10001 beginbfrange\n<0000> <FFFF> <0020>\n");
        for i in 0u32..10_000 {
            let c = i * 4 + 2;
            let u = 0x4E00 + (i % 0x1000);
            let _ = writeln!(src, "<{c:04X}> <{c:04X}> <{u:04X}>");
        }
        src.push_str("endbfrange\nendcmap\n");

        let cmap = CMap::parse(src.as_bytes(), &Budget::default()).unwrap();

        // Verify correctness on both narrow overrides and wide-range fallthroughs (including high codes).
        assert_eq!(cmap.lookup_cid(0x0002, 2), Some(50_000));
        assert_eq!(cmap.lookup_cid(0x0003, 2), Some(103));
        assert_eq!(cmap.lookup_cid(0xFFFE, 2), Some(100 + 0xFFFE));
        assert_eq!(cmap.lookup_unicode(0x0002, 2).as_deref(), Some("\u{4E00}"));
        assert_eq!(cmap.lookup_unicode(0x0003, 2).as_deref(), Some("#"));

        // 100,000 lookups at the high end (worst case for linear scan) must be strictly O(log n):
        // < 20 ms in release (and < 100 ms even in unoptimized debug mode; previously 47.2 s!).
        let budget_ms: u128 = if cfg!(debug_assertions) { 100 } else { 20 };
        let t0 = Instant::now();
        let mut acc = 0u64;
        for i in 0u32..50_000 {
            let code = 0xA000 + (i & 0x3FFF);
            if let Some(cid) = cmap.lookup_cid(code, 2) {
                acc += u64::from(cid);
            }
            if let Some(s) = cmap.lookup_unicode(code, 2) {
                acc += s.len() as u64;
            }
        }
        let elapsed = t0.elapsed();
        assert!(acc > 0);
        assert!(
            elapsed.as_millis() < budget_ms,
            "100,000 CMap lookups took {:?} (expected < {budget_ms} ms)",
            elapsed
        );
    }

    #[test]
    fn hostile_many_codespace_ranges_next_code_is_fast() {
        use std::fmt::Write as _;
        use std::time::Instant;

        let mut src = String::with_capacity(256 * 1024);
        src.push_str("begincmap\n10000 begincodespacerange\n");
        for i in 0u32..10_000 {
            let c = i * 2;
            let _ = writeln!(src, "<{c:04X}> <{c:04X}>");
        }
        src.push_str("endcodespacerange\nendcmap\n");

        let cmap = CMap::parse(src.as_bytes(), &Budget::default()).unwrap();
        let probe = [0x4E, 0x1E]; // 0x4E1E = 19998 (last range)
        let miss = [0xFF, 0xFF];
        let t0 = Instant::now();
        let mut hits = 0usize;
        for _ in 0..50_000 {
            if cmap.next_code(&probe) == Some((0x4E1E, 2)) {
                hits += 1;
            }
            let _ = cmap.next_code(&miss);
        }
        let elapsed = t0.elapsed();
        assert_eq!(hits, 50_000);
        assert!(
            elapsed.as_millis() < 250,
            "100,000 next_code calls took {:?} (expected < 250 ms)",
            elapsed
        );
    }

    #[test]
    fn predefined_legacy_japanese_cmaps_decode_euc_sjis_and_jis() {
        // `EUC-H`: noembed-eucjp.pdf `<A4A2 A4A4 A4A6 A4A8 A4AA>` -> Hiragana あいうえお
        let euc_h = CMap::from_predefined("EUC-H").expect("EUC-H");
        assert!(!euc_h.is_vertical());
        let cids = euc_h.decode_cids(&[0xA4, 0xA2, 0xA4, 0xA4, 0xA4, 0xA6, 0xA4, 0xA8, 0xA4, 0xAA]);
        assert_eq!(cids, vec![843, 845, 847, 849, 851]);
        let decoded: String = cids
            .iter()
            .filter_map(|&c| crate::adobe_cid_to_unicode("Japan1", c))
            .collect();
        assert_eq!(decoded, "あいうえお");
        // Half-width ASCII & half-width katakana (`0x8E 0xA1` -> CID 327)
        assert_eq!(euc_h.decode_cids(b" A"), vec![231, 264]);
        assert_eq!(euc_h.decode_cids(&[0x8E, 0xA1]), vec![327]);

        // `EUC-V` vertical override differs from `EUC-H` on brackets / prolonged sound mark `ー` (0xA1BC)
        let euc_v = CMap::from_predefined("EUC-V").expect("EUC-V");
        assert!(euc_v.is_vertical());
        assert_ne!(euc_v.lookup_cid(0xA1BC, 2), euc_h.lookup_cid(0xA1BC, 2));
        assert_eq!(euc_v.lookup_cid(0xA4A2, 2), Some(843));

        // `90ms-RKSJ-H`: noembed-sjis.pdf `<82A0 82A2 82A4 82A6 82A8>` -> Hiragana あいうえお
        let sjis_h = CMap::from_predefined("90ms-RKSJ-H").expect("90ms-RKSJ-H");
        assert!(!sjis_h.is_vertical());
        let sjis_cids =
            sjis_h.decode_cids(&[0x82, 0xA0, 0x82, 0xA2, 0x82, 0xA4, 0x82, 0xA6, 0x82, 0xA8]);
        assert_eq!(sjis_cids, vec![843, 845, 847, 849, 851]);
        assert_eq!(sjis_h.decode_cids(b" ~"), vec![231, 631]);

        // `90msp-RKSJ-H` uses proportional ASCII (`1..=95`) while sharing 2-byte Shift-JIS mappings
        let sjis_p = CMap::from_predefined("90msp-RKSJ-H").expect("90msp-RKSJ-H");
        assert_eq!(sjis_p.decode_cids(b" A~"), vec![1, 34, 95]);
        assert_eq!(sjis_p.lookup_cid(0x82A0, 2), Some(843));

        // `H` / `V` raw 7-bit JIS X 0208 (`0x2422` -> CID 843 = あ)
        let jis_h = CMap::from_predefined("H").expect("H");
        assert_eq!(jis_h.decode_cids(&[0x24, 0x22]), vec![843]);
        assert!(CMap::from_predefined("V").unwrap().is_vertical());

        // Additional RKSJ variants resolve cleanly
        for name in [
            "90ms-RKSJ-V",
            "90msp-RKSJ-V",
            "83pv-RKSJ-H",
            "90pv-RKSJ-H",
            "Add-RKSJ-H",
            "Ext-RKSJ-H",
            "RKSJ-H",
        ] {
            let cm = CMap::from_predefined(name).unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(cm.lookup_cid(0x82A0, 2), Some(843), "wrong CID in {name}");
        }
    }

    #[test]
    fn predefined_legacy_gb1_cmaps_decode_gbk_gbkp_gbeuc_and_gbk2k() {
        // `GBK-EUC-H`: issue2128r.pdf `<C7B3CCB8D0A3B3A4B5C4F7C8C1A6>` -> "浅谈校长的魅力"
        let gbk = CMap::from_predefined("GBK-EUC-H").expect("GBK-EUC-H");
        assert!(!gbk.is_vertical());
        let bytes_2128 = [
            0xC7, 0xB3, 0xCC, 0xB8, 0xD0, 0xA3, 0xB3, 0xA4, 0xB5, 0xC4, 0xF7, 0xC8, 0xC1, 0xA6,
        ];
        let text_2128: String = gbk
            .decode_cids(&bytes_2128)
            .into_iter()
            .filter_map(|c| crate::adobe_cid_to_unicode("GB1", c))
            .collect();
        assert_eq!(text_2128, "浅谈校长的魅力");
        // Half-width space (`0x20` -> 7716) and half-width ASCII (`0x21..=0x7E` -> `814..=907`)
        assert_eq!(gbk.decode_cids(b" !~"), vec![7716, 814, 907]);

        // `GBKp-EUC-H`: issue3521.pdf `\xce\xd2\xc3\xc7\xb6\xbc\xca\xc7\xba\xda\xcc\xe5\xd7\xd6` -> "我们都是黑体字"
        let gbkp = CMap::from_predefined("GBKp-EUC-H").expect("GBKp-EUC-H");
        let bytes_3521 = [
            0xCE, 0xD2, 0xC3, 0xC7, 0xB6, 0xBC, 0xCA, 0xC7, 0xBA, 0xDA, 0xCC, 0xE5, 0xD7, 0xD6,
        ];
        let text_3521: String = gbkp
            .decode_cids(&bytes_3521)
            .into_iter()
            .filter_map(|c| crate::adobe_cid_to_unicode("GB1", c))
            .collect();
        assert_eq!(text_3521, "我们都是黑体字");
        // Proportional ASCII (`0x20..=0x7E` -> `1..=95`)
        assert_eq!(gbkp.decode_cids(b" A~"), vec![1, 34, 95]);

        // `GB-EUC-H` / `GBpc-EUC-H` / `GBK-EUC-V` / `GBKp-EUC-V` / `GBK2K-H` / `GBK2K-V`
        let gb_euc = CMap::from_predefined("GB-EUC-H").expect("GB-EUC-H");
        assert_eq!(
            gb_euc
                .decode_cids(&bytes_3521)
                .into_iter()
                .filter_map(|c| crate::adobe_cid_to_unicode("GB1", c))
                .collect::<String>(),
            "我们都是黑体字"
        );
        let gbpc = CMap::from_predefined("GBpc-EUC-H").expect("GBpc-EUC-H");
        assert_eq!(gbpc.decode_cids(b" A"), vec![1, 34]);

        let gbk_v = CMap::from_predefined("GBK-EUC-V").expect("GBK-EUC-V");
        assert!(gbk_v.is_vertical());
        assert_ne!(gbk_v.lookup_cid(0xA1B6, 2), gbk.lookup_cid(0xA1B6, 2));
        assert!(CMap::from_predefined("GBKp-EUC-V").unwrap().is_vertical());
        assert!(CMap::from_predefined("GB-EUC-V").unwrap().is_vertical());

        let gbk2k = CMap::from_predefined("GBK2K-H").expect("GBK2K-H");
        assert_eq!(gbk2k.lookup_cid(0xA2E3, 2), Some(22353)); // Euro sign in GBK2K
        assert_eq!(crate::adobe_cid_to_unicode("GB1", 22353), Some('\u{20AC}'));
        assert!(CMap::from_predefined("GBK2K-V").unwrap().is_vertical());
    }

    #[test]
    fn predefined_legacy_cns1_cmaps_decode_big5_eten_hkscs_and_cns_euc() {
        // `ETen-B5-H`: `<A672>` -> CID 959, half-width ASCII `0x20..=0x7E` -> `13648..=13742`
        let eten_h = CMap::from_predefined("ETen-B5-H").expect("ETen-B5-H");
        assert!(!eten_h.is_vertical());
        assert_eq!(eten_h.decode_cids(&[0xA6, 0x72]), vec![959]);
        assert_eq!(eten_h.decode_cids(b" A~"), vec![13648, 13681, 13742]);
        assert_eq!(eten_h.lookup_cid(0xC6E4, 2), Some(13758));

        // `ETen-B5-V`: vertical overrides (`0xA15D` -> 130, `0xC6E4` -> 14097) + fallback to H
        let eten_v = CMap::from_predefined("ETen-B5-V").expect("ETen-B5-V");
        assert!(eten_v.is_vertical());
        assert_eq!(eten_v.lookup_cid(0xA15D, 2), Some(130));
        assert_eq!(eten_v.lookup_cid(0xC6E4, 2), Some(14097));
        assert_eq!(eten_v.decode_cids(&[0xA6, 0x72]), vec![959]);

        // `ETenms-B5-H` / `ETenms-B5-V`: proportional ASCII (`1..=95`) & Windows vertical overrides
        let etenms_h = CMap::from_predefined("ETenms-B5-H").expect("ETenms-B5-H");
        assert!(!etenms_h.is_vertical());
        assert_eq!(etenms_h.decode_cids(b" A~"), vec![1, 34, 95]);
        assert_eq!(etenms_h.lookup_cid(0xA672, 2), Some(959));
        assert_eq!(etenms_h.lookup_cid(0xA14C, 2), Some(111));
        let etenms_v = CMap::from_predefined("ETenms-B5-V").expect("ETenms-B5-V");
        assert!(etenms_v.is_vertical());
        assert_eq!(etenms_v.decode_cids(b" A"), vec![1, 34]);
        assert_eq!(etenms_v.lookup_cid(0xA14C, 2), Some(109));
        assert_eq!(etenms_v.lookup_cid(0xA672, 2), Some(959));

        // `B5-H` / `B5-V` and `B5pc-H` / `B5pc-V`
        let b5_h = CMap::from_predefined("B5-H").expect("B5-H");
        assert_eq!(b5_h.decode_cids(&[0xA6, 0x72]), vec![959]);
        assert_eq!(b5_h.lookup_cid(0xA15D, 2), Some(128));
        assert_eq!(b5_h.lookup_cid(0xA3C0, 2), None);
        let b5_v = CMap::from_predefined("B5-V").expect("B5-V");
        assert!(b5_v.is_vertical());
        assert_eq!(b5_v.lookup_cid(0xA15D, 2), Some(130));

        let b5pc_h = CMap::from_predefined("B5pc-H").expect("B5pc-H");
        assert_eq!(b5pc_h.decode_cids(b" A~"), vec![1, 34, 95]);
        assert_eq!(
            b5pc_h.decode_cids(&[0x80, 0xFD, 0xFE, 0xFF]),
            vec![61, 96, 97, 98]
        );
        assert_eq!(b5pc_h.lookup_cid(0xA3C0, 2), Some(562));
        assert_eq!(b5pc_h.decode_cids(&[0xA6, 0x72]), vec![959]);
        let b5pc_v = CMap::from_predefined("B5pc-V").expect("B5pc-V");
        assert!(b5pc_v.is_vertical());
        assert_eq!(b5pc_v.lookup_cid(0xA15D, 2), Some(130));
        assert_eq!(b5pc_v.lookup_cid(0xA3C0, 2), Some(562));

        // `HKscs-B5-H` / `HKscs-B5-V`: Hong Kong Supplementary Character Set (`0x8740..`)
        let hk_h = CMap::from_predefined("HKscs-B5-H").expect("HKscs-B5-H");
        assert!(!hk_h.is_vertical());
        assert_eq!(hk_h.decode_cids(b" A"), vec![1, 34]);
        assert_eq!(
            hk_h.decode_cids(&[0x87, 0x40, 0xA6, 0x72]),
            vec![18965, 959]
        );
        let hk_v = CMap::from_predefined("HKscs-B5-V").expect("HKscs-B5-V");
        assert!(hk_v.is_vertical());
        assert_eq!(hk_v.lookup_cid(0xC6E4, 2), Some(14097));
        assert_eq!(hk_v.lookup_cid(0x8740, 2), Some(18965));

        // `CNS-EUC-H` / `CNS-EUC-V`: 1-byte ASCII, 2-byte plane 1, and 4-byte EUC-TW planes 1 & 2
        let cns_h = CMap::from_predefined("CNS-EUC-H").expect("CNS-EUC-H");
        assert!(!cns_h.is_vertical());
        assert_eq!(
            cns_h.decode_cids(&[
                0x20, // ASCII space
                0xC4, 0xA1, // 2-byte plane 1
                0x8E, 0xA1, 0xC4, 0xA1, // 4-byte plane 1
                0x8E, 0xA2, 0xA1, 0xA1, // 4-byte plane 2
            ]),
            vec![13648, 595, 595, 5996]
        );
        assert_eq!(cns_h.lookup_cid(0xA1BE, 2), Some(128));
        let cns_v = CMap::from_predefined("CNS-EUC-V").expect("CNS-EUC-V");
        assert!(cns_v.is_vertical());
        assert_eq!(cns_v.decode_cids(&[0xA1, 0xBE]), vec![130]);
        assert_eq!(cns_v.decode_cids(&[0x8E, 0xA1, 0xA1, 0xBE]), vec![130]);
        assert_eq!(cns_v.decode_cids(&[0x8E, 0xA2, 0xA1, 0xA1]), vec![5996]);
    }

    #[test]
    fn predefined_legacy_korea1_cmaps_decode_ksc_euc_uhc_and_kscpc() {
        // `KSC-EUC-H`: `<B0A1>` -> CID 1086, half-width ASCII `0x20..=0x7E` -> `8094..=8188`
        let ksc_h = CMap::from_predefined("KSC-EUC-H").expect("KSC-EUC-H");
        assert!(!ksc_h.is_vertical());
        assert_eq!(ksc_h.decode_cids(&[0xB0, 0xA1]), vec![1086]);
        assert_eq!(ksc_h.decode_cids(b" A~"), vec![8094, 8127, 8188]);

        // `KSC-EUC-V`: vertical override (`0xA1A2` -> 8056) + fallback to H
        let ksc_v = CMap::from_predefined("KSC-EUC-V").expect("KSC-EUC-V");
        assert!(ksc_v.is_vertical());
        assert_eq!(ksc_v.lookup_cid(0xA1A2, 2), Some(8056));
        assert_ne!(ksc_v.lookup_cid(0xA1A2, 2), ksc_h.lookup_cid(0xA1A2, 2));
        assert_eq!(ksc_v.decode_cids(&[0xB0, 0xA1]), vec![1086]);

        // `KSC-H` / `KSC-V`: 7-bit KS X 1001 (`0x3021` == `0xB0A1` -> CID 1086)
        let ksc7_h = CMap::from_predefined("KSC-H").expect("KSC-H");
        assert!(!ksc7_h.is_vertical());
        assert_eq!(ksc7_h.decode_cids(&[0x30, 0x21]), vec![1086]);
        let ksc7_v = CMap::from_predefined("KSC-V").expect("KSC-V");
        assert!(ksc7_v.is_vertical());
        assert_eq!(ksc7_v.lookup_cid(0x2122, 2), Some(8056));
        assert_eq!(ksc7_v.decode_cids(&[0x30, 0x21]), vec![1086]);

        // `KSCms-UHC-H` / `KSCms-UHC-V` (proportional ASCII + UHC Hangul `0x8141..`)
        let uhc_h = CMap::from_predefined("KSCms-UHC-H").expect("KSCms-UHC-H");
        assert!(!uhc_h.is_vertical());
        assert_eq!(uhc_h.decode_cids(b" A~"), vec![1, 34, 95]);
        assert_eq!(
            uhc_h.decode_cids(&[0x81, 0x41, 0xB0, 0xA1]),
            vec![9333, 1086]
        );
        let uhc_v = CMap::from_predefined("KSCms-UHC-V").expect("KSCms-UHC-V");
        assert!(uhc_v.is_vertical());
        assert_eq!(uhc_v.lookup_cid(0xA1A2, 2), Some(8056));
        assert_eq!(uhc_v.lookup_cid(0x8141, 2), Some(9333));

        // `KSCms-UHC-HW-H` / `KSCms-UHC-HW-V` (half-width ASCII `8094..=8188` + UHC Hangul)
        let uhc_hw_h = CMap::from_predefined("KSCms-UHC-HW-H").expect("KSCms-UHC-HW-H");
        assert!(!uhc_hw_h.is_vertical());
        assert_eq!(uhc_hw_h.decode_cids(b" A~"), vec![8094, 8127, 8188]);
        assert_eq!(uhc_hw_h.lookup_cid(0x8141, 2), Some(9333));
        let uhc_hw_v = CMap::from_predefined("KSCms-UHC-HW-V").expect("KSCms-UHC-HW-V");
        assert!(uhc_hw_v.is_vertical());
        assert_eq!(uhc_hw_v.lookup_cid(0xA1A2, 2), Some(8056));
        assert_eq!(uhc_hw_v.lookup_cid(0x8141, 2), Some(9333));

        // `KSCpc-EUC-H` / `KSCpc-EUC-V` (Mac Korean extensions + proportional ASCII)
        let kscpc_h = CMap::from_predefined("KSCpc-EUC-H").expect("KSCpc-EUC-H");
        assert!(!kscpc_h.is_vertical());
        assert_eq!(kscpc_h.decode_cids(b" A~"), vec![1, 34, 95]);
        assert_eq!(
            kscpc_h.decode_cids(&[0x81, 0x82, 0x83, 0xFE, 0xFF]),
            vec![96, 97, 98, 99, 100]
        );
        assert_eq!(
            kscpc_h.decode_cids(&[0xA1, 0x41, 0xB0, 0xA1]),
            vec![8191, 1086]
        );
        let kscpc_v = CMap::from_predefined("KSCpc-EUC-V").expect("KSCpc-EUC-V");
        assert!(kscpc_v.is_vertical());
        assert_eq!(kscpc_v.lookup_cid(0xA1A2, 2), Some(8056));
        assert_eq!(kscpc_v.lookup_cid(0xA141, 2), Some(8191));
    }

    #[test]
    fn predefined_cjk_four_collections_conformance_codes() {
        // Exact predefined CMap test vectors across all 4 Adobe CJK collections:
        // GB1 (`/GBK-EUC-H`), CNS1 (`/ETen-B5-H`), Korea1 (`/KSC-EUC-H`), Japan1 (`/90ms-RKSJ-H`).
        let cases: &[(&str, [u8; 2], u32)] = &[
            ("/GBK-EUC-H", [0xCD, 0xBC], 3693),
            ("/ETen-B5-H", [0xA6, 0x72], 959),
            ("/KSC-EUC-H", [0xB0, 0xA1], 1086),
            ("/90ms-RKSJ-H", [0x8C, 0xEA], 1952),
        ];
        for &(name, bytes, expected_cid) in cases {
            let cmap = CMap::from_predefined(name).unwrap_or_else(|| panic!("missing {name}"));
            assert!(!cmap.is_vertical());
            assert_eq!(
                cmap.decode_cids(&bytes),
                vec![expected_cid],
                "unexpected CID for {name} <{:02x}{:02x}>",
                bytes[0],
                bytes[1]
            );
        }

        // Verify `usecmap` inherits predefined CNS1 and Korea1 CMaps cleanly.
        let derived = CMap::parse(
            b"begincmap\n/ETen-B5-H usecmap\nendcmap\n",
            &Budget::default(),
        )
        .expect("derived ETen-B5-H");
        assert_eq!(derived.decode_cids(&[0xA6, 0x72]), vec![959]);
        let derived_kr = CMap::parse(
            b"begincmap\n/KSC-EUC-H usecmap\nendcmap\n",
            &Budget::default(),
        )
        .expect("derived KSC-EUC-H");
        assert_eq!(derived_kr.decode_cids(&[0xB0, 0xA1]), vec![1086]);
    }
}
