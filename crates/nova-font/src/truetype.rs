//! Pure-Rust OpenType / TrueType (SFNT) font parser and outline extractor.
//!
//! Supports `head`, `maxp`, `hhea`, `hmtx`, `loca`, `glyf` (simple quadratic contours elevated
//! exactly to cubic Béziers + composite glyphs with affine transforms), `cmap` (Format 0, 4, 6,
//! 12), `post` (Format 1.0, 2.0 custom names, 2.5, 3.0), `OS/2`, TrueType Collections (`ttcf`),
//! and OpenType CFF (`OTTO` with embedded `CFF ` table).
//!
//! Hostile safety guarantees:
//! - Strict bounds checks on every table record, `loca` offset, and glyph stream read.
//! - Composite glyph extraction enforces BOTH strict recursion depth AND total-contour /
//!   total-component / total-point budgets plus cycle detection, so chained composite bombs
//!   (e.g. 7-level 9x-multiplier chains -> 5M contours) hit `NovaError::LimitExceeded` cleanly.

use crate::GlyphOutline;
use crate::cff::CffFont;
use crate::tt_vm::{MAX_OPS_GLYPH, MaxpVmLimits, PreparedVm, requires_bytecode_hinting};
use nova_core::path::Path;
use nova_core::{Budget, NovaError, NovaResult, Point};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::OnceLock;

const MAX_COMPOSITE_DEPTH: usize = 32;
const MAX_GLYPH_CONTOURS: usize = 10_000;
const MAX_GLYPH_COMPONENTS: usize = 10_000;
const MAX_GLYPH_POINTS: usize = 100_000;

/// Parsed SFNT table slice bounds inside `data`.
#[derive(Debug, Clone, Copy)]
struct TableRange {
    offset: usize,
    length: usize,
}

/// Compact representation of a parsed `cmap` subtable.
#[derive(Debug, Clone)]
enum CmapSubtable {
    Format0(Box<[u8; 256]>),
    Format4 {
        segments: Vec<Format4Segment>,
        glyph_id_array: Vec<u16>,
    },
    Format6 {
        first_code: u16,
        glyph_ids: Vec<u16>,
    },
    Format12 {
        groups: Vec<Format12Group>,
    },
}

#[derive(Debug, Clone, Copy)]
struct Format4Segment {
    start_code: u16,
    end_code: u16,
    id_delta: i16,
    /// Offset into `glyph_id_array` (in u16 units) if non-zero, else `None`.
    range_index: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct Format12Group {
    start_char: u32,
    end_char: u32,
    start_gid: u32,
}

impl CmapSubtable {
    fn lookup(&self, code: u32) -> Option<u16> {
        match self {
            Self::Format0(arr) => {
                if code < 256 {
                    Some(u16::from(arr[code as usize]))
                } else {
                    None
                }
            }
            Self::Format4 {
                segments,
                glyph_id_array,
            } => {
                if code > 0xFFFF {
                    return None;
                }
                let c = code as u16;
                let idx = segments.partition_point(|seg| seg.end_code < c);
                let seg = segments.get(idx)?;
                if c < seg.start_code || c > seg.end_code {
                    return None;
                }
                if let Some(base_idx) = seg.range_index {
                    let g_idx = base_idx.checked_add(usize::from(c - seg.start_code))?;
                    let raw = *glyph_id_array.get(g_idx)?;
                    if raw == 0 {
                        Some(0)
                    } else {
                        Some(raw.wrapping_add(seg.id_delta as u16))
                    }
                } else {
                    Some(c.wrapping_add(seg.id_delta as u16))
                }
            }
            Self::Format6 {
                first_code,
                glyph_ids,
            } => {
                if code > 0xFFFF {
                    return None;
                }
                let c = code as u16;
                let idx = usize::from(c.checked_sub(*first_code)?);
                glyph_ids.get(idx).copied()
            }
            Self::Format12 { groups } => {
                let idx = groups.partition_point(|g| g.end_char < code);
                let g = groups.get(idx)?;
                if code < g.start_char || code > g.end_char {
                    return None;
                }
                let gid = g.start_gid.checked_add(code - g.start_char)?;
                u16::try_from(gid).ok()
            }
        }
    }

    /// Returns `true` when `code` is explicitly mapped to GID 0 (not via a Format 0 zero entry,
    /// a Format 4 `glyphIdArray` missing-glyph hole, or the `0xFFFF` Format 4 sentinel).
    fn lookup_explicit_zero(&self, code: u32) -> bool {
        match self {
            Self::Format0(_) => false,
            Self::Format4 { segments, .. } => {
                if code >= 0xFFFF {
                    return false;
                }
                let c = code as u16;
                let idx = segments.partition_point(|seg| seg.end_code < c);
                let Some(seg) = segments.get(idx) else {
                    return false;
                };
                c >= seg.start_code
                    && c <= seg.end_code
                    && seg.range_index.is_none()
                    && c.wrapping_add(seg.id_delta as u16) == 0
            }
            Self::Format6 {
                first_code,
                glyph_ids,
            } => {
                if code > 0xFFFF {
                    return false;
                }
                let c = code as u16;
                c.checked_sub(*first_code)
                    .and_then(|i| glyph_ids.get(usize::from(i)))
                    .is_some_and(|&g| g == 0)
            }
            Self::Format12 { groups } => {
                let idx = groups.partition_point(|g| g.end_char < code);
                let Some(g) = groups.get(idx) else {
                    return false;
                };
                code >= g.start_char
                    && code <= g.end_char
                    && g.start_gid.checked_add(code - g.start_char) == Some(0)
            }
        }
    }
}

/// Optional vertical/typographic metrics from `OS/2`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Os2Metrics {
    pub typo_ascender: i16,
    pub typo_descender: i16,
    pub win_ascent: u16,
    pub win_descent: u16,
}

/// Naming metadata extracted from the OpenType `name` table.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FontNames {
    /// Font Family name (`nameID = 1` or preferred `nameID = 16`).
    pub family: Option<String>,
    /// Font Subfamily name (`nameID = 2` or preferred `nameID = 17`), e.g. `Regular`, `Bold`, `Oblique`.
    pub subfamily: Option<String>,
    /// Full human-readable font name (`nameID = 4`).
    pub full_name: Option<String>,
    /// PostScript name (`nameID = 6`), e.g. `Helvetica-Bold`.
    pub postscript_name: Option<String>,
}

/// Lazily parsed `cmap` subtables.
#[derive(Debug, Clone, Default)]
struct ParsedCmaps {
    unicode: Option<CmapSubtable>,
    symbol: Option<CmapSubtable>,
    mac_roman: Option<CmapSubtable>,
}

/// Lazily parsed `post` glyph names and reverse lookup map.
#[derive(Debug, Clone, Default)]
struct ParsedPost {
    post_names: Vec<Cow<'static, str>>,
    name_to_gid: HashMap<Cow<'static, str>, u16>,
}

/// Parsed TrueType / OpenType SFNT font.
#[derive(Debug, Clone)]
pub struct TrueTypeFont {
    pub units_per_em: u16,
    pub num_glyphs: u16,
    pub index_to_loc_format: i16,
    pub bbox: [i16; 4],
    pub ascender: i16,
    pub descender: i16,
    pub line_gap: i16,
    pub os2: Option<Os2Metrics>,
    names: FontNames,
    hmtx_data: Vec<u8>,
    valid_hmetrics: usize,
    has_hmtx: bool,
    loca_data: Vec<u8>,
    glyf_data: Vec<u8>,
    has_glyf: bool,
    /// Populated only when `loca` offsets are non-monotonic (e.g. FOP subsetted TrueType):
    /// sorted unique valid offsets in `0..=glyf.len()` used to resolve each glyph's end offset.
    sorted_loca_offsets: Vec<usize>,
    /// Embedded CFF table for OpenType CFF (`OTTO`) fonts.
    cff: Option<Box<CffFont>>,
    raw_cmap: Option<Vec<u8>>,
    parsed_cmap: OnceLock<ParsedCmaps>,
    raw_post: Option<Vec<u8>>,
    parsed_post: OnceLock<ParsedPost>,
    raw_fpgm: Vec<u8>,
    raw_prep: Vec<u8>,
    raw_cvt: Vec<i16>,
    maxp_vm: MaxpVmLimits,
    requires_bytecode_hinting: bool,
    prepared_vm: OnceLock<Box<PreparedVm>>,
}

impl TrueTypeFont {
    /// Parses a TrueType (`.ttf`), OpenType (`.otf`), or TrueType Collection (`.ttc`, font 0).
    pub fn parse(data: &[u8]) -> NovaResult<Self> {
        Self::parse_collection_index(data, 0)
    }

    /// Parses a specific face (`face_index`) from a TrueType Collection (`.ttc`) or standalone SFNT.
    pub fn parse_ttc_face(data: &[u8], face_index: usize) -> NovaResult<Self> {
        Self::parse_collection_index(data, face_index)
    }

    /// Returns the number of font faces in a `.ttc` collection (or `1` for a standalone SFNT, `0` if invalid).
    pub fn ttc_face_count(data: &[u8]) -> usize {
        if data.len() < 12 {
            return 0;
        }
        if &data[0..4] == b"ttcf" {
            let count = u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;
            let max_possible = (data.len().saturating_sub(12)) / 4;
            count.min(max_possible).min(1024)
        } else {
            let magic = &data[0..4];
            let valid = magic == [0x00, 0x01, 0x00, 0x00]
                || magic == b"true"
                || magic == b"typ1"
                || magic == b"OTTO";
            usize::from(valid)
        }
    }

    /// Lightweightly extracts the `name` table metadata of every face in a `.ttc` or standalone SFNT
    /// without parsing `glyf`, `cmap`, `hmtx`, or `CFF `.
    pub fn read_ttc_face_names(data: &[u8]) -> Vec<FontNames> {
        let count = Self::ttc_face_count(data);
        if count == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count);
        for face_idx in 0..count {
            let sfnt_offset = if &data[0..4] == b"ttcf" {
                let Some(off) = read_u32(data, 12 + face_idx * 4).ok() else {
                    out.push(FontNames::default());
                    continue;
                };
                off as usize
            } else {
                0
            };
            out.push(read_sfnt_name_table_at(data, sfnt_offset).unwrap_or_default());
        }
        out
    }

    /// Parses a face from a `.ttc` collection (or standalone SFNT) matching `target_name`
    /// against PostScript name, full name, or family+subfamily name (falling back to face 0).
    pub fn parse_ttc_by_name(data: &[u8], target_name: &str) -> NovaResult<Self> {
        let faces = Self::read_ttc_face_names(data);
        if faces.len() <= 1 {
            return Self::parse_collection_index(data, 0);
        }
        let norm_target = normalize_font_key(target_name);
        let mut best_idx = 0usize;
        let mut best_score = 0u32;
        for (idx, names) in faces.iter().enumerate() {
            let score = score_face_name_match(names, &norm_target);
            if score > best_score {
                best_score = score;
                best_idx = idx;
            }
        }
        Self::parse_collection_index(data, best_idx)
    }

    /// Parses a font at `ttc_index` from a TrueType Collection or standalone SFNT buffer.
    pub fn parse_collection_index(data: &[u8], ttc_index: usize) -> NovaResult<Self> {
        if data.len() < 12 {
            return Err(NovaError::Font("SFNT data too short".into()));
        }

        let sfnt_offset = if &data[0..4] == b"ttcf" {
            let num_fonts = read_u32(data, 8)? as usize;
            if ttc_index >= num_fonts {
                return Err(NovaError::Font(format!(
                    "TTC font index {ttc_index} out of bounds (count {num_fonts})"
                )));
            }
            let off_pos = 12usize
                .checked_add(ttc_index * 4)
                .ok_or_else(|| NovaError::Font("TTC offset overflow".into()))?;
            read_u32(data, off_pos)? as usize
        } else {
            0
        };

        if sfnt_offset + 12 > data.len() {
            return Err(NovaError::Font("SFNT offset header out of bounds".into()));
        }
        let sfnt_version = &data[sfnt_offset..sfnt_offset + 4];
        let valid_magic = sfnt_version == [0x00, 0x01, 0x00, 0x00]
            || sfnt_version == b"true"
            || sfnt_version == b"typ1"
            || sfnt_version == b"OTTO";
        if !valid_magic {
            return Err(NovaError::Font(format!(
                "unrecognized SFNT sfntVersion: {:02X?}",
                sfnt_version
            )));
        }

        let num_tables = usize::from(read_u16(data, sfnt_offset + 4)?);
        let dir_start = sfnt_offset + 12;
        let dir_bytes = num_tables
            .checked_mul(16)
            .ok_or_else(|| NovaError::Font("SFNT table directory overflow".into()))?;
        if dir_start
            .checked_add(dir_bytes)
            .is_none_or(|e| e > data.len())
        {
            return Err(NovaError::Font("truncated SFNT table directory".into()));
        }

        let mut tables: HashMap<[u8; 4], TableRange> = HashMap::with_capacity(num_tables);
        for i in 0..num_tables {
            let rec = dir_start + i * 16;
            let tag = [data[rec], data[rec + 1], data[rec + 2], data[rec + 3]];
            let offset = read_u32(data, rec + 8)? as usize;
            let length = read_u32(data, rec + 12)? as usize;
            // Real-world PDFs occasionally include a single bogus/out-of-bounds optional table.
            // Ignore invalid table entries here and validate required tables explicitly below.
            let Some(end) = offset.checked_add(length) else {
                continue;
            };
            if end > data.len() {
                continue;
            }
            tables.insert(tag, TableRange { offset, length });
        }

        let slice_of = |tag: &[u8; 4]| -> Option<&[u8]> {
            let r = tables.get(tag)?;
            data.get(r.offset..r.offset + r.length)
        };

        // 1. `head` (required, >= 54 bytes)
        let head = slice_of(b"head")
            .ok_or_else(|| NovaError::Font("TrueType font missing `head` table".into()))?;
        let maxp = slice_of(b"maxp")
            .ok_or_else(|| NovaError::Font("TrueType font missing `maxp` table".into()))?;
        let hhea = slice_of(b"hhea");
        let hmtx = slice_of(b"hmtx").map(|s| s.to_vec());
        let os2 = slice_of(b"OS/2");
        let name = slice_of(b"name");
        let cmap = slice_of(b"cmap").map(|s| s.to_vec());
        let post = slice_of(b"post").map(|s| s.to_vec());
        let cff_bytes = slice_of(b"CFF ");
        let glyf_slice = slice_of(b"glyf");
        let loca_slice = slice_of(b"loca");

        // Copy `loca`+`glyf` ONLY when outlines come from `glyf` (not pure OpenType CFF).
        // `fpgm`/`prep`/`cvt ` are borrowed and only copied if bytecode hinting is required.
        let (loca, glyf, fpgm, prep, cvt) = if let Some(g) = glyf_slice {
            (
                loca_slice.map(|l| l.to_vec()),
                Some(g.to_vec()),
                slice_of(b"fpgm"),
                slice_of(b"prep"),
                slice_of(b"cvt "),
            )
        } else {
            (None, None, None, None, None)
        };
        let cff = match cff_bytes {
            Some(cb) => Some(Box::new(CffFont::parse(cb)?)),
            None => None,
        };

        Self::from_parsed_tables(
            head, maxp, hhea, hmtx, os2, name, cmap, post, loca, glyf, fpgm, prep, cvt, cff,
        )
    }

    /// Reads ONLY the TTC header, SFNT table directories, and `name` tables directly from `file`
    /// without reading `glyf`/`CFF ` or other large tables into memory.
    pub(crate) fn read_ttc_face_names_from_file(file: &mut File, file_len: u64) -> Vec<FontNames> {
        if file_len < 12 {
            return Vec::new();
        }
        if file.seek(SeekFrom::Start(0)).is_err() {
            return Vec::new();
        }
        let mut hdr = [0u8; 12];
        if file.read_exact(&mut hdr).is_err() {
            return Vec::new();
        }
        let offsets: Vec<u64> = if &hdr[0..4] == b"ttcf" {
            let count = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
            let max_possible = ((file_len.saturating_sub(12)) / 4) as usize;
            let n = count.min(max_possible).min(1024);
            if n == 0 {
                return Vec::new();
            }
            let mut buf = vec![0u8; n * 4];
            if file.read_exact(&mut buf).is_err() {
                return Vec::new();
            }
            buf.chunks_exact(4)
                .map(|c| u64::from(u32::from_be_bytes([c[0], c[1], c[2], c[3]])))
                .collect()
        } else {
            let magic = &hdr[0..4];
            let valid = magic == [0x00, 0x01, 0x00, 0x00]
                || magic == b"true"
                || magic == b"typ1"
                || magic == b"OTTO";
            if !valid {
                return Vec::new();
            }
            vec![0]
        };

        let mut out = Vec::with_capacity(offsets.len());
        let mut dir_buf = Vec::new();
        let mut name_buf = Vec::new();
        for sfnt_off in offsets {
            let names =
                read_file_sfnt_name_table_at(file, file_len, sfnt_off, &mut dir_buf, &mut name_buf)
                    .unwrap_or_default();
            out.push(names);
        }
        out
    }

    /// Parses a single face from a `.ttc`, `.ttf`, or `.otf` `File` by reading ONLY the needed
    /// SFNT tables for `face_index`, avoiding reading unused faces and unused OpenType tables.
    pub(crate) fn parse_ttc_face_from_file(
        file: &mut File,
        file_len: u64,
        face_index: usize,
    ) -> NovaResult<Self> {
        if file_len < 12 {
            return Err(NovaError::Font("SFNT file too short".into()));
        }
        file.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; 12];
        file.read_exact(&mut hdr)?;

        let sfnt_offset: u64 = if &hdr[0..4] == b"ttcf" {
            let num_fonts = u32::from_be_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
            if face_index >= num_fonts {
                return Err(NovaError::Font(format!(
                    "TTC font index {face_index} out of bounds (count {num_fonts})"
                )));
            }
            let off_pos = 12u64
                .checked_add((face_index as u64) * 4)
                .ok_or_else(|| NovaError::Font("TTC offset overflow".into()))?;
            if off_pos + 4 > file_len {
                return Err(NovaError::Font("truncated TTC offset table".into()));
            }
            file.seek(SeekFrom::Start(off_pos))?;
            let mut b = [0u8; 4];
            file.read_exact(&mut b)?;
            u64::from(u32::from_be_bytes(b))
        } else {
            0
        };

        if sfnt_offset.saturating_add(12) > file_len {
            return Err(NovaError::Font("SFNT offset header out of bounds".into()));
        }
        file.seek(SeekFrom::Start(sfnt_offset))?;
        let mut sfnt_hdr = [0u8; 12];
        file.read_exact(&mut sfnt_hdr)?;
        let sfnt_version = &sfnt_hdr[0..4];
        let valid_magic = sfnt_version == [0x00, 0x01, 0x00, 0x00]
            || sfnt_version == b"true"
            || sfnt_version == b"typ1"
            || sfnt_version == b"OTTO";
        if !valid_magic {
            return Err(NovaError::Font(format!(
                "unrecognized SFNT sfntVersion: {:02X?}",
                sfnt_version
            )));
        }

        let num_tables = usize::from(u16::from_be_bytes([sfnt_hdr[4], sfnt_hdr[5]]));
        let dir_bytes = num_tables
            .checked_mul(16)
            .ok_or_else(|| NovaError::Font("SFNT table directory overflow".into()))?;
        if sfnt_offset
            .saturating_add(12)
            .saturating_add(dir_bytes as u64)
            > file_len
        {
            return Err(NovaError::Font("truncated SFNT table directory".into()));
        }
        let mut dir_buf = vec![0u8; dir_bytes];
        file.read_exact(&mut dir_buf)?;

        let mut tables: HashMap<[u8; 4], TableRange> = HashMap::with_capacity(num_tables);
        for i in 0..num_tables {
            let rec = i * 16;
            let tag = [
                dir_buf[rec],
                dir_buf[rec + 1],
                dir_buf[rec + 2],
                dir_buf[rec + 3],
            ];
            let offset = u32::from_be_bytes([
                dir_buf[rec + 8],
                dir_buf[rec + 9],
                dir_buf[rec + 10],
                dir_buf[rec + 11],
            ]) as usize;
            let length = u32::from_be_bytes([
                dir_buf[rec + 12],
                dir_buf[rec + 13],
                dir_buf[rec + 14],
                dir_buf[rec + 15],
            ]) as usize;
            let Some(end) = (offset as u64).checked_add(length as u64) else {
                continue;
            };
            if end > file_len {
                continue;
            }
            tables.insert(tag, TableRange { offset, length });
        }

        let mut read_table = |tag: &[u8; 4]| -> NovaResult<Option<Vec<u8>>> {
            let Some(r) = tables.get(tag) else {
                return Ok(None);
            };
            file.seek(SeekFrom::Start(r.offset as u64))?;
            let mut buf = vec![0u8; r.length];
            file.read_exact(&mut buf)?;
            Ok(Some(buf))
        };

        let head = read_table(b"head")?
            .ok_or_else(|| NovaError::Font("TrueType font missing `head` table".into()))?;
        let maxp = read_table(b"maxp")?
            .ok_or_else(|| NovaError::Font("TrueType font missing `maxp` table".into()))?;
        let hhea = read_table(b"hhea")?;
        let hmtx = read_table(b"hmtx")?;
        let os2 = read_table(b"OS/2")?;
        let name = read_table(b"name")?;
        let cmap = read_table(b"cmap")?;
        let post = read_table(b"post")?;

        let has_glyf_entry = tables.contains_key(b"glyf");
        let (loca, glyf, fpgm, prep, cvt) = if has_glyf_entry {
            (
                read_table(b"loca")?,
                read_table(b"glyf")?,
                read_table(b"fpgm")?,
                read_table(b"prep")?,
                read_table(b"cvt ")?,
            )
        } else {
            (None, None, None, None, None)
        };
        let cff = match read_table(b"CFF ")? {
            Some(cb) => Some(Box::new(CffFont::parse_owned(cb)?)),
            None => None,
        };

        Self::from_parsed_tables(
            &head,
            &maxp,
            hhea.as_deref(),
            hmtx,
            os2.as_deref(),
            name.as_deref(),
            cmap,
            post,
            loca,
            glyf,
            fpgm.as_deref(),
            prep.as_deref(),
            cvt.as_deref(),
            cff,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parsed_tables(
        head: &[u8],
        maxp: &[u8],
        hhea: Option<&[u8]>,
        hmtx: Option<Vec<u8>>,
        os2_bytes: Option<&[u8]>,
        name_bytes: Option<&[u8]>,
        cmap: Option<Vec<u8>>,
        post: Option<Vec<u8>>,
        loca: Option<Vec<u8>>,
        glyf: Option<Vec<u8>>,
        fpgm: Option<&[u8]>,
        prep: Option<&[u8]>,
        cvt_bytes: Option<&[u8]>,
        cff: Option<Box<CffFont>>,
    ) -> NovaResult<Self> {
        // 1. `head` (required, >= 54 bytes)
        if head.len() < 54 {
            return Err(NovaError::Font("truncated `head` table".into()));
        }
        let raw_units_per_em = read_u16(head, 18)?;
        let units_per_em = if raw_units_per_em == 0 {
            1000
        } else {
            raw_units_per_em
        };
        let bbox = [
            read_i16(head, 36)?,
            read_i16(head, 38)?,
            read_i16(head, 40)?,
            read_i16(head, 42)?,
        ];
        let mut index_to_loc_format = read_i16(head, 50)?;

        // 2. `maxp` (required, >= 6 bytes)
        if maxp.len() < 6 {
            return Err(NovaError::Font("truncated `maxp` table".into()));
        }
        let num_glyphs = read_u16(maxp, 4)?;
        if num_glyphs == 0 {
            return Err(NovaError::Font("`maxp` numGlyphs is zero".into()));
        }

        // 3. `hhea` + `hmtx` (optional fallback if absent in malformed subset)
        let (ascender, descender, line_gap, num_hmetrics) = if let Some(hhea) = hhea {
            if hhea.len() >= 36 {
                (
                    read_i16(hhea, 4)?,
                    read_i16(hhea, 6)?,
                    read_i16(hhea, 8)?,
                    usize::from(read_u16(hhea, 34)?),
                )
            } else {
                (0, 0, 0, 0)
            }
        } else {
            (0, 0, 0, 0)
        };

        let (hmtx_data, valid_hmetrics, has_hmtx) = if let Some(hmtx_vec) = hmtx
            && num_hmetrics > 0
        {
            let avail = if hmtx_vec.len() >= 2 {
                (hmtx_vec.len() + 2) / 4
            } else {
                0
            };
            let valid = avail.min(num_hmetrics).min(usize::from(num_glyphs));
            (hmtx_vec, valid, true)
        } else {
            (Vec::new(), 0, false)
        };

        // 4. Optional `OS/2` and `name`
        let os2 = if let Some(os2_b) = os2_bytes
            && os2_b.len() >= 78
        {
            Some(Os2Metrics {
                typo_ascender: read_i16(os2_b, 68)?,
                typo_descender: read_i16(os2_b, 70)?,
                win_ascent: read_u16(os2_b, 74)?,
                win_descent: read_u16(os2_b, 76)?,
            })
        } else {
            None
        };
        let names = name_bytes.map(parse_name_table).unwrap_or_default();

        // 5. Validate `glyf`+`loca` OR embedded `CFF ` table (OpenType CFF)
        if glyf.is_none() && cff.is_none() {
            return Err(NovaError::Font(
                "SFNT font contains neither `glyf` nor `CFF ` table".into(),
            ));
        }
        if glyf.is_some() && loca.is_none() {
            return Err(NovaError::Font(
                "TrueType font has `glyf` table without `loca` table".into(),
            ));
        }

        let has_glyf = glyf.is_some();
        let loca_data = loca.unwrap_or_default();
        let glyf_data = glyf.unwrap_or_default();

        // Real-world PDFs occasionally have endian-corrupted `head.indexToLocFormat` (e.g. 256).
        // Infer short (0) vs long (1) directly from `loca` byte length vs `(num_glyphs + 1) * 2/4`.
        if index_to_loc_format != 0 && index_to_loc_format != 1 && has_glyf {
            let long_need = (usize::from(num_glyphs) + 1) * 4;
            index_to_loc_format = if loca_data.len() >= long_need { 1 } else { 0 };
        }

        // Some PDF subsetters (e.g. Apache FOP) emit valid `loca` offsets out of order in `glyf`.
        // Detect non-monotonic in-bounds `loca` tables with a zero-allocation pass first, and only
        // build the sorted offset index if actually non-monotonic.
        let sorted_loca_offsets = if has_glyf {
            let entries = usize::from(num_glyphs) + 1;
            let glyf_len = glyf_data.len();
            let mut prev = 0usize;
            let mut has_prev = false;
            let mut non_monotonic = false;
            let mut all_in_bounds = true;
            if index_to_loc_format == 0 {
                let count = entries.min(loca_data.len() / 2);
                for i in 0..count {
                    let off =
                        usize::from(u16::from_be_bytes([loca_data[i * 2], loca_data[i * 2 + 1]]))
                            * 2;
                    if off > glyf_len {
                        all_in_bounds = false;
                        break;
                    }
                    if has_prev && off < prev {
                        non_monotonic = true;
                    }
                    prev = off;
                    has_prev = true;
                }
            } else {
                let count = entries.min(loca_data.len() / 4);
                for i in 0..count {
                    let off = u32::from_be_bytes([
                        loca_data[i * 4],
                        loca_data[i * 4 + 1],
                        loca_data[i * 4 + 2],
                        loca_data[i * 4 + 3],
                    ]) as usize;
                    if off > glyf_len {
                        all_in_bounds = false;
                        break;
                    }
                    if has_prev && off < prev {
                        non_monotonic = true;
                    }
                    prev = off;
                    has_prev = true;
                }
            }
            if non_monotonic && all_in_bounds {
                let mut offsets = Vec::with_capacity(entries + 1);
                if index_to_loc_format == 0 {
                    let count = entries.min(loca_data.len() / 2);
                    for i in 0..count {
                        offsets.push(
                            usize::from(u16::from_be_bytes([
                                loca_data[i * 2],
                                loca_data[i * 2 + 1],
                            ])) * 2,
                        );
                    }
                } else {
                    let count = entries.min(loca_data.len() / 4);
                    for i in 0..count {
                        offsets.push(u32::from_be_bytes([
                            loca_data[i * 4],
                            loca_data[i * 4 + 1],
                            loca_data[i * 4 + 2],
                            loca_data[i * 4 + 3],
                        ]) as usize);
                    }
                }
                offsets.push(glyf_len);
                offsets.sort_unstable();
                offsets.dedup();
                offsets
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let requires_bytecode_hinting = requires_bytecode_hinting(
            fpgm,
            &glyf_data,
            &loca_data,
            &sorted_loca_offsets,
            index_to_loc_format,
            num_glyphs,
        );
        let (maxp_vm, raw_fpgm, raw_prep, raw_cvt) = if requires_bytecode_hinting {
            let maxp_vm = MaxpVmLimits::from_maxp(maxp);
            let raw_cvt: Vec<i16> = cvt_bytes
                .map(|b| {
                    b.chunks_exact(2)
                        .map(|c| i16::from_be_bytes([c[0], c[1]]))
                        .collect()
                })
                .unwrap_or_default();
            (
                maxp_vm,
                fpgm.map(<[u8]>::to_vec).unwrap_or_default(),
                prep.map(<[u8]>::to_vec).unwrap_or_default(),
                raw_cvt,
            )
        } else {
            (MaxpVmLimits::default(), Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            units_per_em,
            num_glyphs,
            index_to_loc_format,
            bbox,
            ascender,
            descender,
            line_gap,
            os2,
            names,
            hmtx_data,
            valid_hmetrics,
            has_hmtx,
            loca_data,
            glyf_data,
            has_glyf,
            sorted_loca_offsets,
            cff,
            raw_cmap: cmap,
            parsed_cmap: OnceLock::new(),
            raw_post: post,
            parsed_post: OnceLock::new(),
            raw_fpgm,
            raw_prep,
            raw_cvt,
            maxp_vm,
            requires_bytecode_hinting,
            prepared_vm: OnceLock::new(),
        })
    }

    fn cmaps(&self) -> &ParsedCmaps {
        self.parsed_cmap.get_or_init(|| {
            if let Some(ref cmap_bytes) = self.raw_cmap {
                parse_cmap_table(cmap_bytes).unwrap_or_default()
            } else {
                ParsedCmaps::default()
            }
        })
    }

    fn vm(&self) -> &PreparedVm {
        self.prepared_vm.get_or_init(|| {
            Box::new(PreparedVm::init(
                self.units_per_em,
                &self.raw_fpgm,
                &self.raw_prep,
                &self.raw_cvt,
                self.maxp_vm,
            ))
        })
    }

    #[inline]
    fn left_side_bearing(&self, gid: u16) -> i16 {
        if !self.has_hmtx || self.valid_hmetrics == 0 {
            return 0;
        }
        let g = usize::from(gid);
        let p = if g < self.valid_hmetrics {
            g * 4 + 2
        } else {
            self.valid_hmetrics * 4 + (g - self.valid_hmetrics) * 2
        };
        if p + 2 <= self.hmtx_data.len() {
            i16::from_be_bytes([self.hmtx_data[p], self.hmtx_data[p + 1]])
        } else {
            0
        }
    }

    fn post(&self) -> &ParsedPost {
        self.parsed_post.get_or_init(|| {
            if let Some(ref post_bytes) = self.raw_post {
                parse_post_table(post_bytes, self.num_glyphs)
            } else {
                ParsedPost::default()
            }
        })
    }

    /// Returns parsed OpenType `name` table metadata.
    pub fn names(&self) -> &FontNames {
        &self.names
    }

    /// Returns the PostScript font name from `name` table (`nameID = 6`), if present.
    pub fn postscript_name(&self) -> Option<&str> {
        self.names.postscript_name.as_deref()
    }

    /// Returns the font family name from `name` table (`nameID = 1` / `16`), if present.
    pub fn family_name(&self) -> Option<&str> {
        self.names.family.as_deref()
    }

    /// Returns the font subfamily name from `name` table (`nameID = 2` / `17`), if present.
    pub fn subfamily_name(&self) -> Option<&str> {
        self.names.subfamily.as_deref()
    }

    /// Returns the full font name from `name` table (`nameID = 4`), if present.
    pub fn full_name(&self) -> Option<&str> {
        self.names.full_name.as_deref()
    }

    /// Returns `true` if outlines are stored in an embedded OpenType `CFF ` table.
    pub fn has_cff_outlines(&self) -> bool {
        self.cff.is_some() && !self.has_glyf
    }

    /// Returns the CID character collection Ordering (e.g. `"Japan1"`, `"GB1"`) when this
    /// OpenType font contains a CID-keyed `CFF ` table.
    pub fn cid_ordering(&self) -> Option<&str> {
        self.cff.as_deref().and_then(CffFont::cid_ordering)
    }

    /// Resolves a glyph ID from a CID (using the embedded CID-keyed `CFF ` charset when present,
    /// or identity CID == GID otherwise).
    pub fn glyph_id_for_cid(&self, cid: u16) -> Option<u16> {
        if let Some(ref cff) = self.cff
            && cff.is_cid
        {
            return cff.glyph_id_for_cid(cid);
        }
        (cid < self.num_glyphs).then_some(cid)
    }

    /// Returns advance width for `gid` in font units (`units_per_em`).
    #[inline]
    pub fn advance_width(&self, gid: u16) -> f64 {
        if !self.has_hmtx {
            return f64::from(self.units_per_em / 2);
        }
        if self.valid_hmetrics == 0 {
            return 0.0;
        }
        let idx = usize::from(gid).min(self.valid_hmetrics - 1);
        let p = idx * 4;
        f64::from(u16::from_be_bytes([
            self.hmtx_data[p],
            self.hmtx_data[p + 1],
        ]))
    }

    /// Looks up GID for a Unicode scalar value using the best Unicode `cmap` subtable.
    pub fn glyph_id_for_unicode(&self, ch: char) -> Option<u16> {
        let code = ch as u32;
        let cmaps = self.cmaps();
        if let Some(ref sub) = cmaps.unicode
            && let Some(gid) = sub.lookup(code)
            && gid != 0
        {
            return Some(gid);
        }
        if let Some(ref sym) = cmaps.symbol {
            if let Some(gid) = sym.lookup(code)
                && gid != 0
            {
                return Some(gid);
            }
            if code <= 0xFF
                && let Some(gid) = sym.lookup(0xF000 | code)
                && gid != 0
            {
                return Some(gid);
            }
        }
        None
    }

    /// Looks up GID for a single-byte Macintosh Roman code (platform 1, encoding 0).
    pub fn glyph_id_for_mac_roman(&self, code: u8) -> Option<u16> {
        self.cmaps()
            .mac_roman
            .as_ref()
            .and_then(|sub| sub.lookup(u32::from(code)))
            .filter(|&g| g != 0)
    }

    /// Looks up GID for a Windows Symbol 8-bit code (platform 3, encoding 0, checking `0xF000|code` & `code`).
    pub fn glyph_id_for_symbol_code(&self, code: u8) -> Option<u16> {
        let sym = self.cmaps().symbol.as_ref()?;
        let sym_code = 0xF000 | u32::from(code);
        let raw_code = u32::from(code);
        if let Some(gid) = sym.lookup(sym_code).filter(|&g| g != 0) {
            return Some(gid);
        }
        if let Some(gid) = sym.lookup(raw_code).filter(|&g| g != 0) {
            return Some(gid);
        }
        // Some subsetted TrueType fonts place a real glyph at GID 0 and map a character code
        // explicitly to GID 0 via a direct cmap segment.
        if sym.lookup_explicit_zero(sym_code) || sym.lookup_explicit_zero(raw_code) {
            return Some(0);
        }
        None
    }

    /// Looks up GID by glyph name from the `post` table (or embedded `CFF ` charset).
    pub fn glyph_id_for_name(&self, name: &str) -> Option<u16> {
        if let Some(&gid) = self.post().name_to_gid.get(name) {
            return Some(gid);
        }
        if let Some(ref cff) = self.cff {
            return cff.glyph_id_for_name(name);
        }
        None
    }

    /// Returns the `post` glyph name for `gid`, if available.
    pub fn glyph_name(&self, gid: u16) -> Option<&str> {
        self.post()
            .post_names
            .get(usize::from(gid))
            .map(Cow::as_ref)
            .filter(|s| !s.is_empty())
    }

    /// Extracts the cubic Bézier outline and advance width for `gid`.
    pub fn glyph_outline(&self, gid: u16, budget: &Budget) -> NovaResult<GlyphOutline> {
        if gid >= self.num_glyphs {
            return Err(NovaError::Font(format!(
                "TrueType glyph id {gid} >= numGlyphs {}",
                self.num_glyphs
            )));
        }

        if let Some(ref cff) = self.cff
            && !self.has_glyf
        {
            let mut outline = cff.glyph_outline(gid, budget)?;
            outline.advance_width = self.advance_width(gid);
            outline.units_per_em = f64::from(self.units_per_em);
            return Ok(outline);
        }

        let mut path = Path::new();
        GLYF_SCRATCH.with(|cell| -> NovaResult<()> {
            let mut scratch = cell.borrow_mut();
            scratch.points.clear();
            scratch.visiting.clear();
            scratch.flags.clear();
            let mut tracker = CompositeTracker {
                max_depth: budget.max_recursion_depth.min(MAX_COMPOSITE_DEPTH),
                contours: 0,
                components: 0,
                points: 0,
                vm_ops_left: MAX_OPS_GLYPH,
                visiting: std::mem::take(&mut scratch.visiting),
                flags_scratch: std::mem::take(&mut scratch.flags),
            };
            let mut points = std::mem::take(&mut scratch.points);
            let res = self.extract_glyf_points_into(gid, 0, &mut points, &mut tracker);
            scratch.visiting = tracker.visiting;
            scratch.flags = tracker.flags_scratch;
            let emit_res = res.and_then(|()| emit_glyph_points(&points, &mut path));
            scratch.points = points;
            emit_res
        })?;

        Ok(GlyphOutline {
            path,
            advance_width: self.advance_width(gid),
            units_per_em: f64::from(self.units_per_em),
            font_matrix: None,
        })
    }

    fn glyf_slice(&self, gid: u16) -> NovaResult<&[u8]> {
        if !self.has_glyf {
            return Err(NovaError::Font("missing `glyf` table".into()));
        }
        let loca = self.loca_data.as_slice();
        let glyf = self.glyf_data.as_slice();

        let g = usize::from(gid);
        let (start, end) = match self.index_to_loc_format {
            0 => {
                let p0 = g * 2;
                let p1 = p0 + 2;
                if p1 + 2 > loca.len() {
                    return Ok(&[]);
                }
                let s = usize::from(read_u16(loca, p0)?) * 2;
                let e = usize::from(read_u16(loca, p1)?) * 2;
                (s, e)
            }
            1 => {
                let p0 = g * 4;
                let p1 = p0 + 4;
                if p1 + 4 > loca.len() {
                    return Ok(&[]);
                }
                let s = read_u32(loca, p0)? as usize;
                let e = read_u32(loca, p1)? as usize;
                (s, e)
            }
            _ => {
                let long_need = (usize::from(self.num_glyphs) + 1) * 4;
                if loca.len() >= long_need {
                    let p0 = g * 4;
                    let p1 = p0 + 4;
                    if p1 + 4 > loca.len() {
                        return Ok(&[]);
                    }
                    let s = read_u32(loca, p0)? as usize;
                    let e = read_u32(loca, p1)? as usize;
                    (s, e)
                } else {
                    let p0 = g * 2;
                    let p1 = p0 + 2;
                    if p1 + 2 > loca.len() {
                        return Ok(&[]);
                    }
                    let s = usize::from(read_u16(loca, p0)?) * 2;
                    let e = usize::from(read_u16(loca, p1)?) * 2;
                    (s, e)
                }
            }
        };

        if !self.sorted_loca_offsets.is_empty() {
            if start == end || start >= glyf.len() {
                return Ok(&[]);
            }
            let next_idx = self.sorted_loca_offsets.partition_point(|&o| o <= start);
            let resolved_end = self
                .sorted_loca_offsets
                .get(next_idx)
                .copied()
                .unwrap_or(glyf.len())
                .min(glyf.len());
            if start >= resolved_end {
                return Ok(&[]);
            }
            return Ok(&glyf[start..resolved_end]);
        }

        // Tolerate reversed (`start > end`) or out-of-bounds `loca` ranges on a single glyph
        // by treating that glyph as empty instead of aborting the whole text run.
        if start >= end || end > glyf.len() {
            return Ok(&[]);
        }
        Ok(&glyf[start..end])
    }

    fn extract_glyf_points(
        &self,
        gid: u16,
        depth: usize,
        tracker: &mut CompositeTracker,
    ) -> NovaResult<GlyphPoints> {
        let mut out = GlyphPoints::default();
        self.extract_glyf_points_into(gid, depth, &mut out, tracker)?;
        Ok(out)
    }

    fn extract_glyf_points_into(
        &self,
        gid: u16,
        depth: usize,
        out: &mut GlyphPoints,
        tracker: &mut CompositeTracker,
    ) -> NovaResult<()> {
        if depth > tracker.max_depth {
            return Err(NovaError::LimitExceeded(
                "TrueType composite glyph recursion depth exceeded".into(),
            ));
        }
        if tracker.visiting.contains(&gid) {
            return Err(NovaError::Font(format!(
                "cyclic TrueType composite glyph reference at GID {gid}"
            )));
        }

        let glyph_data = self.glyf_slice(gid)?;
        if glyph_data.is_empty() {
            return Ok(());
        }
        if glyph_data.len() < 10 {
            return Err(NovaError::Font(format!(
                "truncated TrueType glyph header for GID {gid}"
            )));
        }

        let num_contours = read_i16(glyph_data, 0)?;
        let x_min = read_i16(glyph_data, 2)?;
        if num_contours >= 0 {
            self.extract_simple_points_into(
                gid,
                glyph_data,
                num_contours as usize,
                x_min,
                out,
                tracker,
            )
        } else {
            tracker.visiting.push(gid);
            let res =
                self.extract_composite_points_into(gid, glyph_data, x_min, depth, out, tracker);
            tracker.visiting.pop();
            res
        }
    }

    fn extract_simple_points_into(
        &self,
        gid: u16,
        glyph: &[u8],
        num_contours: usize,
        x_min: i16,
        out: &mut GlyphPoints,
        tracker: &mut CompositeTracker,
    ) -> NovaResult<()> {
        if num_contours == 0 {
            return Ok(());
        }
        tracker.contours = tracker.contours.saturating_add(num_contours);
        if tracker.contours > MAX_GLYPH_CONTOURS {
            return Err(NovaError::LimitExceeded(
                "TrueType glyph total contour budget exceeded".into(),
            ));
        }

        let mut pos = 10usize;
        if pos + num_contours * 2 + 2 > glyph.len() {
            return Err(NovaError::Font(
                "truncated TrueType endPtsOfContours".into(),
            ));
        }

        out.end_pts.clear();
        out.end_pts.reserve(num_contours);
        let mut prev_end: Option<usize> = None;
        for _ in 0..num_contours {
            let ep = usize::from(read_u16(glyph, pos)?);
            pos += 2;
            if let Some(prev) = prev_end
                && ep < prev
            {
                return Err(NovaError::Font(
                    "non-monotonic TrueType endPtsOfContours".into(),
                ));
            }
            prev_end = Some(ep);
            out.end_pts.push(ep);
        }

        let num_points = out.end_pts.last().copied().unwrap_or(0) + 1;
        tracker.points = tracker.points.saturating_add(num_points);
        if tracker.points > MAX_GLYPH_POINTS {
            return Err(NovaError::LimitExceeded(
                "TrueType glyph total point budget exceeded".into(),
            ));
        }

        let instruction_len = usize::from(read_u16(glyph, pos)?);
        pos += 2;
        let inst_start = pos;
        pos = pos
            .checked_add(instruction_len)
            .ok_or_else(|| NovaError::Font("TrueType instructionLength overflow".into()))?;
        if pos > glyph.len() {
            return Err(NovaError::Font(
                "truncated TrueType glyph instructions".into(),
            ));
        }
        let instructions = &glyph[inst_start..pos];

        // Parse point flags with repeat expansion (0x08), reusing scratch buffer.
        tracker.flags_scratch.clear();
        tracker.flags_scratch.reserve(num_points);
        while tracker.flags_scratch.len() < num_points {
            if pos >= glyph.len() {
                return Err(NovaError::Font("truncated TrueType glyph flags".into()));
            }
            let f = glyph[pos];
            pos += 1;
            tracker.flags_scratch.push(f);
            if (f & 0x08) != 0 {
                if pos >= glyph.len() {
                    return Err(NovaError::Font(
                        "truncated TrueType glyph flag repeat count".into(),
                    ));
                }
                let repeat = usize::from(glyph[pos]);
                pos += 1;
                if tracker.flags_scratch.len() + repeat > num_points {
                    return Err(NovaError::Font(
                        "TrueType glyph flag repeat exceeds point count".into(),
                    ));
                }
                tracker
                    .flags_scratch
                    .resize(tracker.flags_scratch.len() + repeat, f);
            }
        }

        // Parse X deltas.
        out.xs.clear();
        out.xs.reserve(num_points);
        let mut cur_x = 0i32;
        for &f in &tracker.flags_scratch {
            let short = (f & 0x02) != 0;
            let same_or_pos = (f & 0x10) != 0;
            let dx = if short {
                if pos >= glyph.len() {
                    return Err(NovaError::Font("truncated TrueType short X coord".into()));
                }
                let b = i32::from(glyph[pos]);
                pos += 1;
                if same_or_pos { b } else { -b }
            } else if same_or_pos {
                0
            } else {
                if pos + 2 > glyph.len() {
                    return Err(NovaError::Font("truncated TrueType i16 X coord".into()));
                }
                let d = i32::from(read_i16(glyph, pos)?);
                pos += 2;
                d
            };
            cur_x = cur_x.wrapping_add(dx);
            out.xs.push(f64::from(cur_x));
        }

        // Parse Y deltas.
        out.ys.clear();
        out.ys.reserve(num_points);
        let mut cur_y = 0i32;
        for &f in &tracker.flags_scratch {
            let short = (f & 0x04) != 0;
            let same_or_pos = (f & 0x20) != 0;
            let dy = if short {
                if pos >= glyph.len() {
                    return Err(NovaError::Font("truncated TrueType short Y coord".into()));
                }
                let b = i32::from(glyph[pos]);
                pos += 1;
                if same_or_pos { b } else { -b }
            } else if same_or_pos {
                0
            } else {
                if pos + 2 > glyph.len() {
                    return Err(NovaError::Font("truncated TrueType i16 Y coord".into()));
                }
                let d = i32::from(read_i16(glyph, pos)?);
                pos += 2;
                d
            };
            cur_y = cur_y.wrapping_add(dy);
            out.ys.push(f64::from(cur_y));
        }

        out.on_curve.clear();
        out.on_curve
            .extend(tracker.flags_scratch.iter().map(|&f| (f & 0x01) != 0));
        if self.requires_bytecode_hinting && !instructions.is_empty() {
            self.vm().execute_glyph_with_budget(
                instructions,
                &mut out.xs,
                &mut out.ys,
                &mut out.on_curve,
                &out.end_pts,
                x_min,
                self.left_side_bearing(gid),
                self.advance_width(gid),
                &mut tracker.vm_ops_left,
            );
        }

        Ok(())
    }

    fn extract_composite_points_into(
        &self,
        gid: u16,
        glyph: &[u8],
        x_min: i16,
        depth: usize,
        combined: &mut GlyphPoints,
        tracker: &mut CompositeTracker,
    ) -> NovaResult<()> {
        const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
        const ARGS_ARE_XY_VALUES: u16 = 0x0002;
        const WE_HAVE_A_SCALE: u16 = 0x0008;
        const MORE_COMPONENTS: u16 = 0x0020;
        const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
        const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;
        const WE_HAVE_INSTRUCTIONS: u16 = 0x0100;
        const SCALED_COMPONENT_OFFSET: u16 = 0x0800;
        const UNSCALED_COMPONENT_OFFSET: u16 = 0x1000;

        combined.clear();
        let mut has_instructions = false;
        let mut pos = 10usize;
        loop {
            tracker.components += 1;
            if tracker.components > MAX_GLYPH_COMPONENTS {
                return Err(NovaError::LimitExceeded(
                    "TrueType composite glyph component budget exceeded".into(),
                ));
            }
            if pos + 4 > glyph.len() {
                return Err(NovaError::Font(
                    "truncated TrueType composite component header".into(),
                ));
            }
            let flags = read_u16(glyph, pos)?;
            let comp_gid = read_u16(glyph, pos + 2)?;
            pos += 4;

            if (flags & WE_HAVE_INSTRUCTIONS) != 0 {
                has_instructions = true;
            }

            let (arg1_raw, arg2_raw) = if (flags & ARG_1_AND_2_ARE_WORDS) != 0 {
                if pos + 4 > glyph.len() {
                    return Err(NovaError::Font(
                        "truncated TrueType composite 16-bit args".into(),
                    ));
                }
                let a1 = read_i16(glyph, pos)?;
                let a2 = read_i16(glyph, pos + 2)?;
                pos += 4;
                (i32::from(a1), i32::from(a2))
            } else {
                if pos + 2 > glyph.len() {
                    return Err(NovaError::Font(
                        "truncated TrueType composite 8-bit args".into(),
                    ));
                }
                let a1 = if (flags & ARGS_ARE_XY_VALUES) != 0 {
                    i32::from(glyph[pos] as i8)
                } else {
                    i32::from(glyph[pos])
                };
                let a2 = if (flags & ARGS_ARE_XY_VALUES) != 0 {
                    i32::from(glyph[pos + 1] as i8)
                } else {
                    i32::from(glyph[pos + 1])
                };
                pos += 2;
                (a1, a2)
            };

            let (a, b, c, d) = if (flags & WE_HAVE_A_SCALE) != 0 {
                if pos + 2 > glyph.len() {
                    return Err(NovaError::Font("truncated TrueType composite scale".into()));
                }
                let s = f2dot14(read_i16(glyph, pos)?);
                pos += 2;
                (s, 0.0, 0.0, s)
            } else if (flags & WE_HAVE_AN_X_AND_Y_SCALE) != 0 {
                if pos + 4 > glyph.len() {
                    return Err(NovaError::Font(
                        "truncated TrueType composite xy scale".into(),
                    ));
                }
                let sx = f2dot14(read_i16(glyph, pos)?);
                let sy = f2dot14(read_i16(glyph, pos + 2)?);
                pos += 4;
                (sx, 0.0, 0.0, sy)
            } else if (flags & WE_HAVE_A_TWO_BY_TWO) != 0 {
                if pos + 8 > glyph.len() {
                    return Err(NovaError::Font(
                        "truncated TrueType composite 2x2 matrix".into(),
                    ));
                }
                let xscale = f2dot14(read_i16(glyph, pos)?);
                let scale01 = f2dot14(read_i16(glyph, pos + 2)?);
                let scale10 = f2dot14(read_i16(glyph, pos + 4)?);
                let yscale = f2dot14(read_i16(glyph, pos + 6)?);
                pos += 8;
                (xscale, scale01, scale10, yscale)
            } else {
                (1.0, 0.0, 0.0, 1.0)
            };

            if comp_gid < self.num_glyphs {
                let is_xy = (flags & ARGS_ARE_XY_VALUES) != 0;
                let (tx_xy, ty_xy) = if is_xy {
                    let (dx, dy) = (f64::from(arg1_raw), f64::from(arg2_raw));
                    if (flags & SCALED_COMPONENT_OFFSET) != 0
                        && (flags & UNSCALED_COMPONENT_OFFSET) == 0
                    {
                        (a * dx + c * dy, b * dx + d * dy)
                    } else {
                        (dx, dy)
                    }
                } else {
                    (0.0, 0.0)
                };

                // Fast path: directly decode an un-instructed simple component into `combined`
                // without intermediate Vec allocations (common for CJK stroke-constructed fonts).
                let appended_fast = if is_xy {
                    self.try_append_simple_component(
                        comp_gid,
                        depth + 1,
                        (a, b, c, d, tx_xy, ty_xy),
                        combined,
                        tracker,
                    )?
                } else {
                    false
                };

                if !appended_fast {
                    let comp = self.extract_glyf_points(comp_gid, depth + 1, tracker)?;
                    let (tx, ty) = if is_xy {
                        (tx_xy, ty_xy)
                    } else {
                        let parent_idx = usize::try_from(arg1_raw).ok();
                        let comp_idx = usize::try_from(arg2_raw).ok();
                        match (parent_idx, comp_idx) {
                            (Some(pi), Some(ci))
                                if pi < combined.xs.len() && ci < comp.xs.len() =>
                            {
                                let cx = a * comp.xs[ci] + c * comp.ys[ci];
                                let cy = b * comp.xs[ci] + d * comp.ys[ci];
                                (combined.xs[pi] - cx, combined.ys[pi] - cy)
                            }
                            _ => (0.0, 0.0),
                        }
                    };

                    let base_pt = combined.xs.len();
                    let is_id = a == 1.0 && b == 0.0 && c == 0.0 && d == 1.0;
                    combined.xs.reserve(comp.xs.len());
                    combined.ys.reserve(comp.ys.len());
                    combined.on_curve.reserve(comp.on_curve.len());
                    if is_id {
                        for i in 0..comp.xs.len() {
                            combined.xs.push(comp.xs[i] + tx);
                            combined.ys.push(comp.ys[i] + ty);
                        }
                    } else {
                        for i in 0..comp.xs.len() {
                            let x = comp.xs[i];
                            let y = comp.ys[i];
                            combined.xs.push(a * x + c * y + tx);
                            combined.ys.push(b * x + d * y + ty);
                        }
                    }
                    combined.on_curve.extend_from_slice(&comp.on_curve);
                    for ep in comp.end_pts {
                        combined.end_pts.push(base_pt + ep);
                    }
                }
            }

            if (flags & MORE_COMPONENTS) == 0 {
                break;
            }
        }

        if self.requires_bytecode_hinting && has_instructions && pos + 2 <= glyph.len() {
            let instruction_len = usize::from(read_u16(glyph, pos)?);
            pos += 2;
            if instruction_len > 0 && pos + instruction_len <= glyph.len() {
                let instructions = &glyph[pos..pos + instruction_len];
                self.vm().execute_glyph_with_budget(
                    instructions,
                    &mut combined.xs,
                    &mut combined.ys,
                    &mut combined.on_curve,
                    &combined.end_pts,
                    x_min,
                    self.left_side_bearing(gid),
                    self.advance_width(gid),
                    &mut tracker.vm_ops_left,
                );
            }
        }

        Ok(())
    }

    /// Fast zero-allocation component append when `comp_gid` is a simple glyph without bytecode
    /// instructions (or bytecode hinting is disabled). Returns `Ok(true)` if handled directly,
    /// `Ok(false)` if the caller should fall back to `extract_glyf_points`.
    fn try_append_simple_component(
        &self,
        comp_gid: u16,
        depth: usize,
        xform: (f64, f64, f64, f64, f64, f64),
        combined: &mut GlyphPoints,
        tracker: &mut CompositeTracker,
    ) -> NovaResult<bool> {
        if depth > tracker.max_depth {
            return Err(NovaError::LimitExceeded(
                "TrueType composite glyph recursion depth exceeded".into(),
            ));
        }
        if tracker.visiting.contains(&comp_gid) {
            return Err(NovaError::Font(format!(
                "cyclic TrueType composite glyph reference at GID {comp_gid}"
            )));
        }

        let glyph = self.glyf_slice(comp_gid)?;
        if glyph.is_empty() {
            return Ok(true);
        }
        if glyph.len() < 10 {
            return Err(NovaError::Font(format!(
                "truncated TrueType glyph header for GID {comp_gid}"
            )));
        }
        let num_contours = read_i16(glyph, 0)?;
        if num_contours < 0 {
            return Ok(false);
        }
        let num_contours = num_contours as usize;
        if num_contours == 0 {
            return Ok(true);
        }

        let inst_len_pos = 10 + num_contours * 2;
        if inst_len_pos + 2 > glyph.len() {
            return Err(NovaError::Font(
                "truncated TrueType endPtsOfContours".into(),
            ));
        }
        let instruction_len = usize::from(read_u16(glyph, inst_len_pos)?);
        if self.requires_bytecode_hinting && instruction_len > 0 {
            return Ok(false);
        }

        tracker.contours = tracker.contours.saturating_add(num_contours);
        if tracker.contours > MAX_GLYPH_CONTOURS {
            return Err(NovaError::LimitExceeded(
                "TrueType glyph total contour budget exceeded".into(),
            ));
        }

        let base_pt = combined.xs.len();
        let mut pos = 10usize;
        let mut prev_end: Option<usize> = None;
        combined.end_pts.reserve(num_contours);
        for _ in 0..num_contours {
            let ep = usize::from(read_u16(glyph, pos)?);
            pos += 2;
            if let Some(prev) = prev_end
                && ep < prev
            {
                return Err(NovaError::Font(
                    "non-monotonic TrueType endPtsOfContours".into(),
                ));
            }
            prev_end = Some(ep);
            combined.end_pts.push(base_pt + ep);
        }

        let num_points = prev_end.unwrap_or(0) + 1;
        tracker.points = tracker.points.saturating_add(num_points);
        if tracker.points > MAX_GLYPH_POINTS {
            return Err(NovaError::LimitExceeded(
                "TrueType glyph total point budget exceeded".into(),
            ));
        }

        pos = (inst_len_pos + 2)
            .checked_add(instruction_len)
            .ok_or_else(|| NovaError::Font("TrueType instructionLength overflow".into()))?;
        if pos > glyph.len() {
            return Err(NovaError::Font(
                "truncated TrueType glyph instructions".into(),
            ));
        }

        tracker.flags_scratch.clear();
        tracker.flags_scratch.reserve(num_points);
        while tracker.flags_scratch.len() < num_points {
            if pos >= glyph.len() {
                return Err(NovaError::Font("truncated TrueType glyph flags".into()));
            }
            let f = glyph[pos];
            pos += 1;
            tracker.flags_scratch.push(f);
            if (f & 0x08) != 0 {
                if pos >= glyph.len() {
                    return Err(NovaError::Font(
                        "truncated TrueType glyph flag repeat count".into(),
                    ));
                }
                let repeat = usize::from(glyph[pos]);
                pos += 1;
                if tracker.flags_scratch.len() + repeat > num_points {
                    return Err(NovaError::Font(
                        "TrueType glyph flag repeat exceeds point count".into(),
                    ));
                }
                tracker
                    .flags_scratch
                    .resize(tracker.flags_scratch.len() + repeat, f);
            }
        }

        let (a, b, c, d, tx, ty) = xform;
        let is_id = a == 1.0 && b == 0.0 && c == 0.0 && d == 1.0;

        combined.xs.reserve(num_points);
        combined.ys.reserve(num_points);
        combined.on_curve.reserve(num_points);

        let mut cur_x = 0i32;
        if is_id {
            for &f in &tracker.flags_scratch {
                let short = (f & 0x02) != 0;
                let same_or_pos = (f & 0x10) != 0;
                let dx = if short {
                    if pos >= glyph.len() {
                        return Err(NovaError::Font("truncated TrueType short X coord".into()));
                    }
                    let byte = i32::from(glyph[pos]);
                    pos += 1;
                    if same_or_pos { byte } else { -byte }
                } else if same_or_pos {
                    0
                } else {
                    if pos + 2 > glyph.len() {
                        return Err(NovaError::Font("truncated TrueType i16 X coord".into()));
                    }
                    let delta = i32::from(read_i16(glyph, pos)?);
                    pos += 2;
                    delta
                };
                cur_x = cur_x.wrapping_add(dx);
                combined.xs.push(f64::from(cur_x) + tx);
            }
            let mut cur_y = 0i32;
            for &f in &tracker.flags_scratch {
                let short = (f & 0x04) != 0;
                let same_or_pos = (f & 0x20) != 0;
                let dy = if short {
                    if pos >= glyph.len() {
                        return Err(NovaError::Font("truncated TrueType short Y coord".into()));
                    }
                    let byte = i32::from(glyph[pos]);
                    pos += 1;
                    if same_or_pos { byte } else { -byte }
                } else if same_or_pos {
                    0
                } else {
                    if pos + 2 > glyph.len() {
                        return Err(NovaError::Font("truncated TrueType i16 Y coord".into()));
                    }
                    let delta = i32::from(read_i16(glyph, pos)?);
                    pos += 2;
                    delta
                };
                cur_y = cur_y.wrapping_add(dy);
                combined.ys.push(f64::from(cur_y) + ty);
            }
        } else {
            for &f in &tracker.flags_scratch {
                let short = (f & 0x02) != 0;
                let same_or_pos = (f & 0x10) != 0;
                let dx = if short {
                    if pos >= glyph.len() {
                        return Err(NovaError::Font("truncated TrueType short X coord".into()));
                    }
                    let byte = i32::from(glyph[pos]);
                    pos += 1;
                    if same_or_pos { byte } else { -byte }
                } else if same_or_pos {
                    0
                } else {
                    if pos + 2 > glyph.len() {
                        return Err(NovaError::Font("truncated TrueType i16 X coord".into()));
                    }
                    let delta = i32::from(read_i16(glyph, pos)?);
                    pos += 2;
                    delta
                };
                cur_x = cur_x.wrapping_add(dx);
                combined.xs.push(f64::from(cur_x));
            }
            let mut cur_y = 0i32;
            for (k, &f) in tracker.flags_scratch.iter().enumerate() {
                let short = (f & 0x04) != 0;
                let same_or_pos = (f & 0x20) != 0;
                let dy = if short {
                    if pos >= glyph.len() {
                        return Err(NovaError::Font("truncated TrueType short Y coord".into()));
                    }
                    let byte = i32::from(glyph[pos]);
                    pos += 1;
                    if same_or_pos { byte } else { -byte }
                } else if same_or_pos {
                    0
                } else {
                    if pos + 2 > glyph.len() {
                        return Err(NovaError::Font("truncated TrueType i16 Y coord".into()));
                    }
                    let delta = i32::from(read_i16(glyph, pos)?);
                    pos += 2;
                    delta
                };
                cur_y = cur_y.wrapping_add(dy);
                let x = combined.xs[base_pt + k];
                let y = f64::from(cur_y);
                combined.xs[base_pt + k] = a * x + c * y + tx;
                combined.ys.push(b * x + d * y + ty);
            }
        }
        combined
            .on_curve
            .extend(tracker.flags_scratch.iter().map(|&f| (f & 0x01) != 0));
        Ok(true)
    }
}

#[derive(Default)]
struct GlyphPoints {
    xs: Vec<f64>,
    ys: Vec<f64>,
    on_curve: Vec<bool>,
    end_pts: Vec<usize>,
}

impl GlyphPoints {
    fn clear(&mut self) {
        self.xs.clear();
        self.ys.clear();
        self.on_curve.clear();
        self.end_pts.clear();
    }
}

#[derive(Default)]
struct GlyfScratch {
    points: GlyphPoints,
    visiting: Vec<u16>,
    flags: Vec<u8>,
}

thread_local! {
    static GLYF_SCRATCH: RefCell<GlyfScratch> = RefCell::new(GlyfScratch::default());
}

fn emit_glyph_points(gp: &GlyphPoints, out: &mut Path) -> NovaResult<()> {
    let num_points = gp.xs.len();
    if num_points == 0 || gp.end_pts.is_empty() {
        return Ok(());
    }
    out.verbs.reserve(num_points + gp.end_pts.len() * 2);
    let mut contour_start = 0usize;
    for &ep in &gp.end_pts {
        if ep >= num_points || ep < contour_start {
            return Err(NovaError::Font("invalid TrueType contour bounds".into()));
        }
        emit_tt_contour_slices(
            &gp.xs[contour_start..=ep],
            &gp.ys[contour_start..=ep],
            &gp.on_curve[contour_start..=ep],
            out,
        );
        contour_start = ep + 1;
    }
    Ok(())
}

struct CompositeTracker {
    max_depth: usize,
    contours: usize,
    components: usize,
    points: usize,
    vm_ops_left: usize,
    visiting: Vec<u16>,
    flags_scratch: Vec<u8>,
}

/// Converts a closed TrueType quadratic contour into cubic Bézier verbs on `out`.
///
/// Exact quadratic-to-cubic degree elevation:
/// Given quadratic `(p0, q, p2)`:
/// `cp1 = p0 + 2/3 * (q - p0)`
/// `cp2 = p2 + 2/3 * (q - p2)`
fn emit_tt_contour_slices(xs: &[f64], ys: &[f64], on_curve: &[bool], out: &mut Path) {
    let n = xs.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out.move_to(xs[0], ys[0]);
        out.close();
        return;
    }

    // Determine starting on-curve point and starting iteration index.
    let (start_pt, start_idx, end_idx) = if on_curve[0] {
        (Point::new(xs[0], ys[0]), 1usize, n)
    } else if on_curve[n - 1] {
        (Point::new(xs[n - 1], ys[n - 1]), 0usize, n - 1)
    } else {
        // Both first and last points are off-curve -> implied midpoint is on-curve start!
        let mid = midpoint(Point::new(xs[n - 1], ys[n - 1]), Point::new(xs[0], ys[0]));
        (mid, 0usize, n)
    };

    out.move_to(start_pt.x, start_pt.y);
    let mut cur = start_pt;
    let mut pending_ctrl: Option<Point> = None;

    for i in start_idx..end_idx {
        let p = Point::new(xs[i], ys[i]);
        if on_curve[i] {
            if let Some(q) = pending_ctrl.take() {
                emit_quad_as_cubic(out, cur, q, p);
            } else {
                out.line_to(p.x, p.y);
            }
            cur = p;
        } else if let Some(prev_q) = pending_ctrl {
            // Two consecutive off-curve points -> implied on-curve midpoint.
            let mid = midpoint(prev_q, p);
            emit_quad_as_cubic(out, cur, prev_q, mid);
            cur = mid;
            pending_ctrl = Some(p);
        } else {
            pending_ctrl = Some(p);
        }
    }

    // Close contour back to `start_pt`.
    if let Some(q) = pending_ctrl {
        emit_quad_as_cubic(out, cur, q, start_pt);
    } else if (cur.x - start_pt.x).abs() > 1e-12 || (cur.y - start_pt.y).abs() > 1e-12 {
        out.line_to(start_pt.x, start_pt.y);
    }
    out.close();
}

#[inline]
fn emit_quad_as_cubic(out: &mut Path, p0: Point, q: Point, p2: Point) {
    let cp1_x = p0.x + (2.0 / 3.0) * (q.x - p0.x);
    let cp1_y = p0.y + (2.0 / 3.0) * (q.y - p0.y);
    let cp2_x = p2.x + (2.0 / 3.0) * (q.x - p2.x);
    let cp2_y = p2.y + (2.0 / 3.0) * (q.y - p2.y);
    out.cubic_to(cp1_x, cp1_y, cp2_x, cp2_y, p2.x, p2.y);
}

#[inline]
fn midpoint(a: Point, b: Point) -> Point {
    Point::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y))
}

#[inline]
fn f2dot14(raw: i16) -> f64 {
    f64::from(raw) / 16384.0
}

// ============================================================================
// `cmap` Table Parser (Formats 0, 4, 6, 12)
// ============================================================================

fn parse_cmap_table(cmap: &[u8]) -> NovaResult<ParsedCmaps> {
    if cmap.len() < 4 {
        return Ok(ParsedCmaps::default());
    }
    let num_tables = usize::from(read_u16(cmap, 2)?);
    if 4 + num_tables * 8 > cmap.len() {
        return Ok(ParsedCmaps::default());
    }

    // Select winning subtable offsets first so we never parse discarded subtables.
    let mut best_unicode: Option<(u8, usize)> = None;
    let mut symbol_off: Option<usize> = None;
    let mut mac_roman_off: Option<usize> = None;

    for i in 0..num_tables {
        let rec = 4 + i * 8;
        let platform_id = read_u16(cmap, rec)?;
        let encoding_id = read_u16(cmap, rec + 2)?;
        let offset = read_u32(cmap, rec + 4)? as usize;
        if offset + 2 > cmap.len() {
            continue;
        }
        let format = read_u16(cmap, offset)?;
        if !matches!(format, 0 | 4 | 6 | 12) {
            continue;
        }

        // Priority ranking for Unicode subtable:
        // 3/10 (Win UCS-4) > 0/4 (Unicode full) > 3/1 (Win BMP) > 0/3 (Unicode BMP) > other 0/*
        let unicode_rank = match (platform_id, encoding_id) {
            (3, 10) => Some(5u8),
            (0, 4) | (0, 6) => Some(4u8),
            (3, 1) => Some(3u8),
            (0, 3) => Some(2u8),
            (0, _) => Some(1u8),
            _ => None,
        };
        if let Some(rank) = unicode_rank
            && best_unicode.is_none_or(|(r, _)| rank > r)
        {
            best_unicode = Some((rank, offset));
        }
        if platform_id == 3 && encoding_id == 0 && symbol_off.is_none() {
            symbol_off = Some(offset);
        }
        if platform_id == 1 && encoding_id == 0 && mac_roman_off.is_none() {
            mac_roman_off = Some(offset);
        }
    }

    let unicode = match best_unicode {
        Some((_, off)) => parse_cmap_subtable(cmap, off)?,
        None => None,
    };
    let symbol = match symbol_off {
        Some(off) if best_unicode.is_some_and(|(_, uoff)| uoff == off) => unicode.clone(),
        Some(off) => parse_cmap_subtable(cmap, off)?,
        None => None,
    };
    let mac_roman = match mac_roman_off {
        Some(off) if best_unicode.is_some_and(|(_, uoff)| uoff == off) => unicode.clone(),
        Some(off) if symbol_off == Some(off) => symbol.clone(),
        Some(off) => parse_cmap_subtable(cmap, off)?,
        None => None,
    };

    Ok(ParsedCmaps {
        unicode,
        symbol,
        mac_roman,
    })
}

fn parse_cmap_subtable(cmap: &[u8], offset: usize) -> NovaResult<Option<CmapSubtable>> {
    let format = read_u16(cmap, offset)?;
    match format {
        0 => {
            if offset + 6 + 256 > cmap.len() {
                return Ok(None);
            }
            let mut arr = Box::new([0u8; 256]);
            arr.copy_from_slice(&cmap[offset + 6..offset + 6 + 256]);
            Ok(Some(CmapSubtable::Format0(arr)))
        }
        4 => {
            if offset + 14 > cmap.len() {
                return Ok(None);
            }
            let length = usize::from(read_u16(cmap, offset + 2)?);
            let sub_end = offset
                .checked_add(length)
                .map(|e| e.min(cmap.len()))
                .unwrap_or(cmap.len());
            let seg_count_x2 = usize::from(read_u16(cmap, offset + 6)?);
            if seg_count_x2 == 0 || seg_count_x2 % 2 != 0 {
                return Ok(None);
            }
            let seg_count = seg_count_x2 / 2;
            let end_codes_off = offset + 14;
            let start_codes_off = end_codes_off + seg_count_x2 + 2; // +2 for reservedPad
            let id_deltas_off = start_codes_off + seg_count_x2;
            let id_range_off = id_deltas_off + seg_count_x2;
            let glyph_ids_off = id_range_off + seg_count_x2;
            if glyph_ids_off > sub_end {
                return Ok(None);
            }

            let num_glyph_ids = (sub_end - glyph_ids_off) / 2;
            let mut glyph_id_array = Vec::with_capacity(num_glyph_ids);
            for i in 0..num_glyph_ids {
                glyph_id_array.push(read_u16(cmap, glyph_ids_off + i * 2)?);
            }

            let mut segments = Vec::with_capacity(seg_count);
            for i in 0..seg_count {
                let end_code = read_u16(cmap, end_codes_off + i * 2)?;
                let start_code = read_u16(cmap, start_codes_off + i * 2)?;
                let id_delta = read_i16(cmap, id_deltas_off + i * 2)?;
                let range_offset = usize::from(read_u16(cmap, id_range_off + i * 2)?);
                let range_index = if range_offset == 0 {
                    None
                } else {
                    // Per OpenType spec: address = &idRangeOffset[i] + range_offset
                    let entry_byte = id_range_off + i * 2;
                    let target_byte = entry_byte.checked_add(range_offset);
                    target_byte
                        .and_then(|tb| tb.checked_sub(glyph_ids_off))
                        .map(|rel| rel / 2)
                };
                segments.push(Format4Segment {
                    start_code,
                    end_code,
                    id_delta,
                    range_index,
                });
            }
            Ok(Some(CmapSubtable::Format4 {
                segments,
                glyph_id_array,
            }))
        }
        6 => {
            if offset + 10 > cmap.len() {
                return Ok(None);
            }
            let first_code = read_u16(cmap, offset + 6)?;
            let entry_count = usize::from(read_u16(cmap, offset + 8)?);
            if offset + 10 + entry_count * 2 > cmap.len() {
                return Ok(None);
            }
            let mut glyph_ids = Vec::with_capacity(entry_count);
            for i in 0..entry_count {
                glyph_ids.push(read_u16(cmap, offset + 10 + i * 2)?);
            }
            Ok(Some(CmapSubtable::Format6 {
                first_code,
                glyph_ids,
            }))
        }
        12 => {
            if offset + 16 > cmap.len() {
                return Ok(None);
            }
            let num_groups = read_u32(cmap, offset + 12)? as usize;
            let groups_bytes = num_groups
                .checked_mul(12)
                .ok_or_else(|| NovaError::Font("cmap Format 12 numGroups overflow".into()))?;
            if offset + 16 + groups_bytes > cmap.len() {
                return Ok(None);
            }
            let mut groups = Vec::with_capacity(num_groups);
            for i in 0..num_groups {
                let p = offset + 16 + i * 12;
                let start_char = read_u32(cmap, p)?;
                let end_char = read_u32(cmap, p + 4)?;
                let start_gid = read_u32(cmap, p + 8)?;
                groups.push(Format12Group {
                    start_char,
                    end_char,
                    start_gid,
                });
            }
            Ok(Some(CmapSubtable::Format12 { groups }))
        }
        _ => Ok(None),
    }
}

// ============================================================================
// `post` Table Parser (Format 1.0, 2.0, 2.5, 3.0)
// ============================================================================

fn parse_post_table(post: &[u8], maxp_num_glyphs: u16) -> ParsedPost {
    if post.len() < 32 {
        return ParsedPost::default();
    }
    let version = u32::from_be_bytes([post[0], post[1], post[2], post[3]]);
    let mut post_names: Vec<Cow<'static, str>> = Vec::new();
    let mut name_to_gid: HashMap<Cow<'static, str>, u16> = HashMap::new();

    match version {
        0x0001_0000 => {
            let count = usize::from(maxp_num_glyphs).min(MAC_STANDARD_NAMES.len());
            post_names.reserve(count);
            name_to_gid.reserve(count);
            for (gid, &name) in MAC_STANDARD_NAMES.iter().take(count).enumerate() {
                post_names.push(Cow::Borrowed(name));
                name_to_gid.entry(Cow::Borrowed(name)).or_insert(gid as u16);
            }
        }
        0x0002_0000 => {
            if post.len() < 34 {
                return ParsedPost::default();
            }
            let num_glyphs = usize::from(u16::from_be_bytes([post[32], post[33]]));
            let indices_end = 34 + num_glyphs * 2;
            if indices_end > post.len() {
                return ParsedPost::default();
            }
            // Collect borrowed Pascal string slices after glyphNameIndex array (zero-copy).
            let mut extra_slices: Vec<&[u8]> = Vec::new();
            let mut pos = indices_end;
            while pos < post.len() {
                let len = usize::from(post[pos]);
                pos += 1;
                if pos + len > post.len() {
                    break;
                }
                extra_slices.push(&post[pos..pos + len]);
                pos += len;
            }

            post_names.reserve(num_glyphs);
            name_to_gid.reserve(num_glyphs);
            for gid in 0..num_glyphs {
                let idx = usize::from(u16::from_be_bytes([
                    post[34 + gid * 2],
                    post[34 + gid * 2 + 1],
                ]));
                let name: Cow<'static, str> = if idx < MAC_STANDARD_NAMES.len() {
                    Cow::Borrowed(MAC_STANDARD_NAMES[idx])
                } else if let Some(&raw) = extra_slices.get(idx - MAC_STANDARD_NAMES.len()) {
                    Cow::Owned(String::from_utf8_lossy(raw).into_owned())
                } else {
                    Cow::Borrowed("")
                };
                if !name.is_empty()
                    && let Ok(g16) = u16::try_from(gid)
                {
                    name_to_gid.entry(name.clone()).or_insert(g16);
                }
                post_names.push(name);
            }
        }
        0x0002_5000 => {
            if post.len() < 34 {
                return ParsedPost::default();
            }
            let num_glyphs = usize::from(u16::from_be_bytes([post[32], post[33]]));
            if 34 + num_glyphs > post.len() {
                return ParsedPost::default();
            }
            post_names.reserve(num_glyphs);
            name_to_gid.reserve(num_glyphs);
            for gid in 0..num_glyphs {
                let delta = post[34 + gid] as i8;
                let idx = (gid as isize) + isize::from(delta);
                let name: Cow<'static, str> =
                    if idx >= 0 && (idx as usize) < MAC_STANDARD_NAMES.len() {
                        Cow::Borrowed(MAC_STANDARD_NAMES[idx as usize])
                    } else {
                        Cow::Borrowed("")
                    };
                if !name.is_empty()
                    && let Ok(g16) = u16::try_from(gid)
                {
                    name_to_gid.entry(name.clone()).or_insert(g16);
                }
                post_names.push(name);
            }
        }
        _ => {}
    }

    ParsedPost {
        post_names,
        name_to_gid,
    }
}

fn read_file_sfnt_name_table_at(
    file: &mut File,
    file_len: u64,
    sfnt_offset: u64,
    dir_buf: &mut Vec<u8>,
    name_buf: &mut Vec<u8>,
) -> Option<FontNames> {
    if sfnt_offset.checked_add(12)? > file_len {
        return None;
    }
    file.seek(SeekFrom::Start(sfnt_offset)).ok()?;
    let mut hdr = [0u8; 12];
    file.read_exact(&mut hdr).ok()?;
    let sfnt_version = &hdr[0..4];
    let valid_magic = sfnt_version == [0x00, 0x01, 0x00, 0x00]
        || sfnt_version == b"true"
        || sfnt_version == b"typ1"
        || sfnt_version == b"OTTO";
    if !valid_magic {
        return None;
    }
    let num_tables = usize::from(u16::from_be_bytes([hdr[4], hdr[5]]));
    let dir_bytes = num_tables.checked_mul(16)?;
    if sfnt_offset.checked_add(12)?.checked_add(dir_bytes as u64)? > file_len {
        return None;
    }
    dir_buf.resize(dir_bytes, 0);
    file.read_exact(dir_buf).ok()?;
    for i in 0..num_tables {
        let rec = i * 16;
        if &dir_buf[rec..rec + 4] == b"name" {
            let offset = u64::from(u32::from_be_bytes([
                dir_buf[rec + 8],
                dir_buf[rec + 9],
                dir_buf[rec + 10],
                dir_buf[rec + 11],
            ]));
            let length = u32::from_be_bytes([
                dir_buf[rec + 12],
                dir_buf[rec + 13],
                dir_buf[rec + 14],
                dir_buf[rec + 15],
            ]) as usize;
            if offset.checked_add(length as u64)? > file_len || length > 16 * 1024 * 1024 {
                return None;
            }
            file.seek(SeekFrom::Start(offset)).ok()?;
            name_buf.resize(length, 0);
            file.read_exact(name_buf).ok()?;
            return Some(parse_name_table(name_buf));
        }
    }
    None
}

// ============================================================================
// `name` Table Parser (OpenType Spec — Naming Table)
// ============================================================================

fn read_sfnt_name_table_at(data: &[u8], sfnt_offset: usize) -> Option<FontNames> {
    if sfnt_offset + 12 > data.len() {
        return None;
    }
    let sfnt_version = &data[sfnt_offset..sfnt_offset + 4];
    let valid_magic = sfnt_version == [0x00, 0x01, 0x00, 0x00]
        || sfnt_version == b"true"
        || sfnt_version == b"typ1"
        || sfnt_version == b"OTTO";
    if !valid_magic {
        return None;
    }
    let num_tables = usize::from(read_u16(data, sfnt_offset + 4).ok()?);
    let dir_start = sfnt_offset + 12;
    let dir_bytes = num_tables.checked_mul(16)?;
    if dir_start.checked_add(dir_bytes)? > data.len() {
        return None;
    }
    for i in 0..num_tables {
        let rec = dir_start + i * 16;
        if &data[rec..rec + 4] == b"name" {
            let offset = read_u32(data, rec + 8).ok()? as usize;
            let length = read_u32(data, rec + 12).ok()? as usize;
            let end = offset.checked_add(length)?;
            let slice = data.get(offset..end)?;
            return Some(parse_name_table(slice));
        }
    }
    None
}

fn parse_name_table(name: &[u8]) -> FontNames {
    if name.len() < 6 {
        return FontNames::default();
    }
    let count = usize::from(u16::from_be_bytes([name[2], name[3]]));
    let storage_offset = usize::from(u16::from_be_bytes([name[4], name[5]]));
    if storage_offset > name.len() {
        return FontNames::default();
    }

    let mut best_family: Option<(u8, String)> = None;
    let mut best_subfamily: Option<(u8, String)> = None;
    let mut best_full: Option<(u8, String)> = None;
    let mut best_ps: Option<(u8, String)> = None;

    for i in 0..count {
        let rec = 6 + i * 12;
        if rec + 12 > name.len() {
            break;
        }
        let platform_id = u16::from_be_bytes([name[rec], name[rec + 1]]);
        let encoding_id = u16::from_be_bytes([name[rec + 2], name[rec + 3]]);
        let language_id = u16::from_be_bytes([name[rec + 4], name[rec + 5]]);
        let name_id = u16::from_be_bytes([name[rec + 6], name[rec + 7]]);
        let length = usize::from(u16::from_be_bytes([name[rec + 8], name[rec + 9]]));
        let str_off = usize::from(u16::from_be_bytes([name[rec + 10], name[rec + 11]]));

        if !matches!(name_id, 1 | 2 | 4 | 6 | 16 | 17) || length == 0 {
            continue;
        }
        let Some(start) = storage_offset.checked_add(str_off) else {
            continue;
        };
        let Some(end) = start.checked_add(length) else {
            continue;
        };
        let Some(raw) = name.get(start..end) else {
            continue;
        };

        let (decoded, base_rank) = match (platform_id, encoding_id) {
            (3, 1 | 10) => {
                let rank = if language_id == 0x0409 { 4u8 } else { 2u8 };
                (decode_name_utf16be(raw), rank)
            }
            (0, _) => (decode_name_utf16be(raw), 3u8),
            (1, 0) => {
                let rank = if language_id == 0 { 2u8 } else { 1u8 };
                (decode_name_mac_roman(raw), rank)
            }
            _ => continue,
        };

        let Some(text) = decoded else {
            continue;
        };
        let trimmed = text.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Typographic family/subfamily (16/17) get a small bonus over legacy (1/2).
        let rank = if name_id == 16 || name_id == 17 {
            base_rank.saturating_add(1)
        } else {
            base_rank
        };
        let slot = match name_id {
            1 | 16 => &mut best_family,
            2 | 17 => &mut best_subfamily,
            4 => &mut best_full,
            6 => &mut best_ps,
            _ => continue,
        };
        if slot.as_ref().is_none_or(|(r, _)| rank > *r) {
            *slot = Some((rank, trimmed.to_string()));
        }
    }

    FontNames {
        family: best_family.map(|(_, s)| s),
        subfamily: best_subfamily.map(|(_, s)| s),
        full_name: best_full.map(|(_, s)| s),
        postscript_name: best_ps.map(|(_, s)| s),
    }
}

fn decode_name_utf16be(raw: &[u8]) -> Option<String> {
    if raw.len() < 2 {
        return None;
    }
    let mut units = Vec::with_capacity(raw.len() / 2);
    for pair in raw.chunks_exact(2) {
        units.push(u16::from_be_bytes([pair[0], pair[1]]));
    }
    let s: String = std::char::decode_utf16(units)
        .filter_map(|r| r.ok())
        .collect();
    if s.is_empty() { None } else { Some(s) }
}

fn decode_name_mac_roman(raw: &[u8]) -> Option<String> {
    let mut s = String::with_capacity(raw.len());
    for &b in raw {
        if (0x20..=0x7E).contains(&b) {
            s.push(b as char);
        } else if b >= 0x80 {
            s.push(char::from(b));
        }
    }
    if s.is_empty() { None } else { Some(s) }
}

fn normalize_font_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn score_face_name_match(names: &FontNames, norm_target: &str) -> u32 {
    if norm_target.is_empty() {
        return 0;
    }
    if let Some(ref ps) = names.postscript_name
        && normalize_font_key(ps) == norm_target
    {
        return 100;
    }
    if let Some(ref full) = names.full_name
        && normalize_font_key(full) == norm_target
    {
        return 90;
    }
    if let (Some(fam), Some(sub)) = (&names.family, &names.subfamily) {
        let combined = format!("{fam}{sub}");
        if normalize_font_key(&combined) == norm_target {
            return 85;
        }
        if normalize_font_key(fam) == norm_target
            && matches!(
                normalize_font_key(sub).as_str(),
                "regular" | "roman" | "book" | "plain" | "normal" | "medium"
            )
        {
            return 80;
        }
    }
    if let Some(ref fam) = names.family
        && normalize_font_key(fam) == norm_target
    {
        return 70;
    }
    0
}

#[inline]
fn read_u16(data: &[u8], pos: usize) -> NovaResult<u16> {
    if pos + 2 > data.len() {
        return Err(NovaError::Font("SFNT u16 read out of bounds".into()));
    }
    Ok(u16::from_be_bytes([data[pos], data[pos + 1]]))
}

#[inline]
fn read_i16(data: &[u8], pos: usize) -> NovaResult<i16> {
    if pos + 2 > data.len() {
        return Err(NovaError::Font("SFNT i16 read out of bounds".into()));
    }
    Ok(i16::from_be_bytes([data[pos], data[pos + 1]]))
}

#[inline]
fn read_u32(data: &[u8], pos: usize) -> NovaResult<u32> {
    if pos + 4 > data.len() {
        return Err(NovaError::Font("SFNT u32 read out of bounds".into()));
    }
    Ok(u32::from_be_bytes([
        data[pos],
        data[pos + 1],
        data[pos + 2],
        data[pos + 3],
    ]))
}

/// 258 Standard Macintosh TrueType `post` glyph names (Apple TrueType Reference Manual).
const MAC_STANDARD_NAMES: [&str; 258] = [
    ".notdef",
    ".null",
    "nonmarkingreturn",
    "space",
    "exclam",
    "quotedbl",
    "numbersign",
    "dollar",
    "percent",
    "ampersand",
    "quotesingle",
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
    "grave",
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
    "Adieresis",
    "Aring",
    "Ccedilla",
    "Eacute",
    "Ntilde",
    "Odieresis",
    "Udieresis",
    "aacute",
    "agrave",
    "acircumflex",
    "adieresis",
    "atilde",
    "aring",
    "ccedilla",
    "eacute",
    "egrave",
    "ecircumflex",
    "edieresis",
    "iacute",
    "igrave",
    "icircumflex",
    "idieresis",
    "ntilde",
    "oacute",
    "ograve",
    "ocircumflex",
    "odieresis",
    "otilde",
    "uacute",
    "ugrave",
    "ucircumflex",
    "udieresis",
    "dagger",
    "degree",
    "cent",
    "sterling",
    "section",
    "bullet",
    "paragraph",
    "germandbls",
    "registered",
    "copyright",
    "trademark",
    "acute",
    "dieresis",
    "notequal",
    "AE",
    "Oslash",
    "infinity",
    "plusminus",
    "lessequal",
    "greaterequal",
    "yen",
    "mu",
    "partialdiff",
    "summation",
    "product",
    "pi",
    "integral",
    "ordfeminine",
    "ordmasculine",
    "Omega",
    "ae",
    "oslash",
    "questiondown",
    "exclamdown",
    "logicalnot",
    "radical",
    "florin",
    "approxequal",
    "Delta",
    "guillemotleft",
    "guillemotright",
    "ellipsis",
    "nonbreakingspace",
    "Agrave",
    "Atilde",
    "Otilde",
    "OE",
    "oe",
    "endash",
    "emdash",
    "quotedblleft",
    "quotedblright",
    "quoteleft",
    "quoteright",
    "divide",
    "lozenge",
    "ydieresis",
    "Ydieresis",
    "fraction",
    "currency",
    "guilsinglleft",
    "guilsinglright",
    "fi",
    "fl",
    "daggerdbl",
    "periodcentered",
    "quotesinglbase",
    "quotedblbase",
    "perthousand",
    "Acircumflex",
    "Ecircumflex",
    "Aacute",
    "Edieresis",
    "Egrave",
    "Iacute",
    "Icircumflex",
    "Idieresis",
    "Igrave",
    "Oacute",
    "Ocircumflex",
    "apple",
    "Ograve",
    "Uacute",
    "Ucircumflex",
    "Ugrave",
    "dotlessi",
    "circumflex",
    "tilde",
    "macron",
    "breve",
    "dotaccent",
    "ring",
    "cedilla",
    "hungarumlaut",
    "ogonek",
    "caron",
    "Lslash",
    "lslash",
    "Scaron",
    "scaron",
    "Zcaron",
    "zcaron",
    "brokenbar",
    "Eth",
    "eth",
    "Yacute",
    "yacute",
    "Thorn",
    "thorn",
    "minus",
    "multiply",
    "onesuperior",
    "twosuperior",
    "threesuperior",
    "onehalf",
    "onequarter",
    "threequarters",
    "franc",
    "Gbreve",
    "gbreve",
    "Idotaccent",
    "Scedilla",
    "scedilla",
    "Cacute",
    "cacute",
    "Ccaron",
    "ccaron",
    "dcroat",
];

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::path::PathVerb;

    fn build_sfnt(tables: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
        let num_tables = tables.len() as u16;
        let mut out = Vec::new();
        out.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]); // TrueType sfntVersion
        out.extend_from_slice(&num_tables.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes()); // searchRange
        out.extend_from_slice(&0u16.to_be_bytes()); // entrySelector
        out.extend_from_slice(&0u16.to_be_bytes()); // rangeShift

        let mut offset = 12 + tables.len() * 16;
        for (tag, data) in tables {
            out.extend_from_slice(tag);
            out.extend_from_slice(&0u32.to_be_bytes()); // checksum
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            offset += (data.len() + 3) & !3;
        }
        for (_, data) in tables {
            out.extend_from_slice(data);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }
        out
    }

    fn make_simple_glyph(pts: &[(i16, i16, bool)]) -> Vec<u8> {
        let mut g = Vec::new();
        g.extend_from_slice(&1i16.to_be_bytes()); // 1 contour
        g.extend_from_slice(&0i16.to_be_bytes()); // xMin
        g.extend_from_slice(&0i16.to_be_bytes()); // yMin
        g.extend_from_slice(&1000i16.to_be_bytes()); // xMax
        g.extend_from_slice(&1000i16.to_be_bytes()); // yMax
        g.extend_from_slice(&((pts.len() - 1) as u16).to_be_bytes()); // endPtsOfContours[0]
        g.extend_from_slice(&0u16.to_be_bytes()); // instructionLength
        for &(_, _, on) in pts {
            g.push(if on { 0x01 } else { 0x00 });
        }
        let mut px = 0i16;
        for &(x, _, _) in pts {
            g.extend_from_slice(&(x - px).to_be_bytes());
            px = x;
        }
        let mut py = 0i16;
        for &(_, y, _) in pts {
            g.extend_from_slice(&(y - py).to_be_bytes());
            py = y;
        }
        while g.len() % 4 != 0 {
            g.push(0);
        }
        g
    }

    fn make_composite_glyph(components: &[(u16, i16, i16)]) -> Vec<u8> {
        let mut g = Vec::new();
        g.extend_from_slice(&(-1i16).to_be_bytes()); // composite
        g.extend_from_slice(&[0u8; 8]); // bbox
        for (i, &(gid, dx, dy)) in components.iter().enumerate() {
            let mut flags = 0x0001u16 | 0x0002u16; // ARG_1_AND_2_ARE_WORDS | ARGS_ARE_XY_VALUES
            if i + 1 < components.len() {
                flags |= 0x0020; // MORE_COMPONENTS
            }
            g.extend_from_slice(&flags.to_be_bytes());
            g.extend_from_slice(&gid.to_be_bytes());
            g.extend_from_slice(&dx.to_be_bytes());
            g.extend_from_slice(&dy.to_be_bytes());
        }
        while g.len() % 4 != 0 {
            g.push(0);
        }
        g
    }

    fn build_synthetic_ttf(glyphs: &[Vec<u8>], custom_post_name: Option<&str>) -> Vec<u8> {
        let num_glyphs = glyphs.len() as u16;
        // head (54 bytes, indexToLocFormat = 1 long)
        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm = 1000
        head[50..52].copy_from_slice(&1i16.to_be_bytes()); // long loca

        // maxp (6 bytes)
        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());

        // hhea (36 bytes)
        let mut hhea = vec![0u8; 36];
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
        hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());

        // hmtx
        let mut hmtx = Vec::new();
        for g in 0..num_glyphs {
            hmtx.extend_from_slice(&(500u16 + g * 10).to_be_bytes());
            hmtx.extend_from_slice(&0i16.to_be_bytes());
        }

        // glyf + loca (long)
        let mut glyf = Vec::new();
        let mut loca = Vec::new();
        for g in glyphs {
            loca.extend_from_slice(&(glyf.len() as u32).to_be_bytes());
            glyf.extend_from_slice(g);
        }
        loca.extend_from_slice(&(glyf.len() as u32).to_be_bytes());

        // cmap: platform 3 / encoding 1 Format 4 mapping 'A' (0x41) -> GID 1, 'B' (0x42) -> GID 2
        let mut sub4 = Vec::new();
        sub4.extend_from_slice(&4u16.to_be_bytes()); // format 4
        let sub4_len = 14 + 2 * 4 * 2 + 2; // 2 segments (0x41..0x42 and 0xFFFF)
        sub4.extend_from_slice(&(sub4_len as u16).to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes()); // language
        sub4.extend_from_slice(&4u16.to_be_bytes()); // segCountX2 = 4 (2 segments)
        sub4.extend_from_slice(&4u16.to_be_bytes()); // searchRange
        sub4.extend_from_slice(&1u16.to_be_bytes()); // entrySelector
        sub4.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
        // endCodes
        sub4.extend_from_slice(&0x0042u16.to_be_bytes());
        sub4.extend_from_slice(&0xFFFFu16.to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
        // startCodes
        sub4.extend_from_slice(&0x0041u16.to_be_bytes());
        sub4.extend_from_slice(&0xFFFFu16.to_be_bytes());
        // idDelta: 0x41 + (-0x40) = 1
        sub4.extend_from_slice(&(-0x40i16).to_be_bytes());
        sub4.extend_from_slice(&1i16.to_be_bytes());
        // idRangeOffset
        sub4.extend_from_slice(&0u16.to_be_bytes());
        sub4.extend_from_slice(&0u16.to_be_bytes());

        let mut cmap = Vec::new();
        cmap.extend_from_slice(&0u16.to_be_bytes()); // version
        cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables
        cmap.extend_from_slice(&3u16.to_be_bytes()); // platform 3
        cmap.extend_from_slice(&1u16.to_be_bytes()); // encoding 1
        cmap.extend_from_slice(&12u32.to_be_bytes()); // offset
        cmap.extend_from_slice(&sub4);

        // post Format 2.0 with optional custom name for GID 1
        let mut post = vec![0u8; 32];
        post[0..4].copy_from_slice(&0x0002_0000u32.to_be_bytes());
        post.extend_from_slice(&num_glyphs.to_be_bytes());
        for g in 0..num_glyphs {
            let name_idx: u16 = if g == 0 {
                0 // .notdef
            } else if g == 1 && custom_post_name.is_some() {
                258 // first custom Pascal string
            } else if g == 1 {
                36 // 'A'
            } else {
                37 // 'B'
            };
            post.extend_from_slice(&name_idx.to_be_bytes());
        }
        if let Some(cname) = custom_post_name {
            post.push(cname.len() as u8);
            post.extend_from_slice(cname.as_bytes());
        }

        build_sfnt(&[
            (*b"head", head),
            (*b"maxp", maxp),
            (*b"hhea", hhea),
            (*b"hmtx", hmtx),
            (*b"loca", loca),
            (*b"glyf", glyf),
            (*b"cmap", cmap),
            (*b"post", post),
        ])
    }

    #[test]
    fn parses_quadratic_simple_composite_cmap4_and_custom_post2() {
        // GID 0: empty
        let g0 = Vec::new();
        // GID 1: quadratic curve contour starting off-curve with consecutive off-curve points
        let g1 = make_simple_glyph(&[(0, 0, true), (500, 1000, false), (1000, 0, true)]);
        // GID 2: composite referencing GID 1 twice (shifted by 100, 50)
        let g2 = make_composite_glyph(&[(1, 0, 0), (1, 100, 50)]);

        let ttf_bytes = build_synthetic_ttf(&[g0, g1, g2], Some("CustomGlyphA"));
        let font = TrueTypeFont::parse(&ttf_bytes).unwrap();

        assert_eq!(font.units_per_em, 1000);
        assert_eq!(font.glyph_id_for_unicode('A'), Some(1));
        assert_eq!(font.glyph_id_for_unicode('B'), Some(2));
        assert_eq!(font.glyph_id_for_name("CustomGlyphA"), Some(1));

        let o1 = font.glyph_outline(1, &Budget::default()).unwrap();
        assert!((o1.advance_width - 510.0).abs() < 1e-6);
        // Verify quadratic (0,0)-(500,1000)-(1000,0) elevated exactly to cubic:
        // cp1 = (0,0) + 2/3*(500,1000) = (333.333..., 666.666...)
        // cp2 = (1000,0) + 2/3*(-500,1000) = (666.666..., 666.666...)
        let cubic = o1.path.verbs.iter().find_map(|v| match *v {
            PathVerb::CubicTo(c1, c2, p2) => Some((c1, c2, p2)),
            _ => None,
        });
        let (c1, c2, p2) = cubic.expect("expected elevated cubic curve");
        assert!((c1.x - 1000.0 / 3.0).abs() < 1e-6);
        assert!((c1.y - 2000.0 / 3.0).abs() < 1e-6);
        assert!((c2.x - 2000.0 / 3.0).abs() < 1e-6);
        assert!((c2.y - 2000.0 / 3.0).abs() < 1e-6);
        assert!((p2.x - 1000.0).abs() < 1e-6);

        let o2 = font.glyph_outline(2, &Budget::default()).unwrap();
        let b2 = o2.path.bounds().unwrap();
        assert!((b2.x0 - 0.0).abs() < 1e-6);
        assert!((b2.x1 - 1100.0).abs() < 1e-6);
    }

    #[test]
    fn hostile_7_level_9x_chained_composite_hits_budget_cleanly() {
        // GID 0: empty, GID 1: simple triangle (1 contour)
        // GID 2..=8: each references previous GID 9 times -> 9^7 = 4,782,969 contours!
        let mut glyphs = vec![
            Vec::new(),
            make_simple_glyph(&[(0, 0, true), (100, 0, true), (50, 100, true)]),
        ];
        for level in 2u16..=8u16 {
            let comps: Vec<(u16, i16, i16)> = (0..9).map(|k| (level - 1, k * 10, 0)).collect();
            glyphs.push(make_composite_glyph(&comps));
        }
        let ttf_bytes = build_synthetic_ttf(&glyphs, None);
        let font = TrueTypeFont::parse(&ttf_bytes).unwrap();
        let err = font.glyph_outline(8, &Budget::default());
        assert!(matches!(err, Err(NovaError::LimitExceeded(_))));
    }

    #[test]
    fn off_curve_starting_contour_and_cyclic_composite_guard() {
        // GID 0: empty
        // GID 1: all-off-curve quadratic contour (4 off-curve control points -> 4 cubic curves)
        let g1 = make_simple_glyph(&[
            (0, 0, false),
            (500, 0, false),
            (500, 500, false),
            (0, 500, false),
        ]);
        // GID 2 <-> GID 3 mutual composite cycle
        let g2 = make_composite_glyph(&[(3, 10, 10)]);
        let g3 = make_composite_glyph(&[(2, 10, 10)]);

        let ttf_bytes = build_synthetic_ttf(&[Vec::new(), g1, g2, g3], None);
        let font = TrueTypeFont::parse(&ttf_bytes).unwrap();

        let o1 = font.glyph_outline(1, &Budget::default()).unwrap();
        let cubic_count = o1
            .path
            .verbs
            .iter()
            .filter(|v| matches!(v, PathVerb::CubicTo(_, _, _)))
            .count();
        assert_eq!(cubic_count, 4);

        let cycle_err = font.glyph_outline(2, &Budget::default());
        assert!(matches!(cycle_err, Err(NovaError::Font(_))));
    }

    fn build_name_table(family: &str, subfamily: &str, ps_name: &str) -> Vec<u8> {
        let entries: [(u16, &str); 4] = [
            (1, family),
            (2, subfamily),
            (4, &format!("{family} {subfamily}")),
            (6, ps_name),
        ];
        let mut storage = Vec::new();
        let mut records = Vec::new();
        for (name_id, text) in entries {
            let off = storage.len() as u16;
            for cu in text.encode_utf16() {
                storage.extend_from_slice(&cu.to_be_bytes());
            }
            let len = (storage.len() - usize::from(off)) as u16;
            records.extend_from_slice(&3u16.to_be_bytes()); // platform Windows
            records.extend_from_slice(&1u16.to_be_bytes()); // encoding Unicode BMP
            records.extend_from_slice(&0x0409u16.to_be_bytes()); // en-US
            records.extend_from_slice(&name_id.to_be_bytes());
            records.extend_from_slice(&len.to_be_bytes());
            records.extend_from_slice(&off.to_be_bytes());
        }
        let mut table = Vec::new();
        table.extend_from_slice(&0u16.to_be_bytes()); // format 0
        table.extend_from_slice(&(entries.len() as u16).to_be_bytes());
        let storage_offset = (6 + records.len()) as u16;
        table.extend_from_slice(&storage_offset.to_be_bytes());
        table.extend_from_slice(&records);
        table.extend_from_slice(&storage);
        table
    }

    #[test]
    fn tolerates_zero_upem_bad_loca_format_bogus_optional_table_and_bad_glyph_loca() {
        let g0 = Vec::new();
        let g1 = make_simple_glyph(&[(0, 0, true), (500, 0, true), (250, 500, true)]);

        // Build head with unitsPerEm=0 and endian-corrupted indexToLocFormat=256 (0x0100)
        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&0u16.to_be_bytes()); // unitsPerEm = 0 -> default 1000
        head[50..52].copy_from_slice(&256i16.to_be_bytes()); // corrupt indexToLocFormat

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&4u16.to_be_bytes()); // 4 glyphs

        let mut glyf = Vec::new();
        glyf.extend_from_slice(&g0);
        let g1_start = glyf.len() as u32;
        glyf.extend_from_slice(&g1);
        let g1_end = glyf.len() as u32;

        // Long loca (5 * 4 = 20 bytes):
        // GID 0: empty (0..0)
        // GID 1: valid (g1_start..g1_end)
        // GID 2: reversed (g1_end..g1_start) -> empty outline
        // GID 3: past glyf.len() (g1_start..99999) -> empty outline
        let mut loca = Vec::new();
        loca.extend_from_slice(&0u32.to_be_bytes());
        loca.extend_from_slice(&g1_start.to_be_bytes());
        loca.extend_from_slice(&g1_end.to_be_bytes());
        loca.extend_from_slice(&g1_start.to_be_bytes());
        loca.extend_from_slice(&99_999u32.to_be_bytes());

        // Manually build SFNT with an extra bogus out-of-bounds optional table `DSIG`
        let tables = [
            (*b"head", head),
            (*b"maxp", maxp),
            (*b"loca", loca),
            (*b"glyf", glyf),
        ];
        let num_tables = (tables.len() + 1) as u16;
        let mut out = Vec::new();
        out.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]);
        out.extend_from_slice(&num_tables.to_be_bytes());
        out.extend_from_slice(&[0u8; 6]);

        let mut offset = 12 + usize::from(num_tables) * 16;
        for (tag, data) in &tables {
            out.extend_from_slice(tag);
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            offset += (data.len() + 3) & !3;
        }
        // Bogus optional table pointing way past EOF
        out.extend_from_slice(b"DSIG");
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&0x00FF_0000u32.to_be_bytes());
        out.extend_from_slice(&128u32.to_be_bytes());

        for (_, data) in &tables {
            out.extend_from_slice(data);
            while out.len() % 4 != 0 {
                out.push(0);
            }
        }

        let font = TrueTypeFont::parse(&out).unwrap();
        assert_eq!(font.units_per_em, 1000);
        assert_eq!(font.index_to_loc_format, 1);

        let budget = Budget::default();
        let o1 = font.glyph_outline(1, &budget).unwrap();
        assert!(!o1.path.is_empty());

        // Reversed and past-EOF loca entries produce clean empty outlines instead of Err.
        let o2 = font.glyph_outline(2, &budget).unwrap();
        assert!(o2.path.is_empty());
        let o3 = font.glyph_outline(3, &budget).unwrap();
        assert!(o3.path.is_empty());

        // Also verify short-loca inference when indexToLocFormat is corrupt (e.g. -5).
        let mut head_short = vec![0u8; 54];
        head_short[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head_short[50..52].copy_from_slice(&(-5i16).to_be_bytes());
        let mut maxp_short = vec![0u8; 6];
        maxp_short[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp_short[4..6].copy_from_slice(&2u16.to_be_bytes());
        let mut loca_short = Vec::new();
        loca_short.extend_from_slice(&0u16.to_be_bytes());
        loca_short.extend_from_slice(&0u16.to_be_bytes());
        loca_short.extend_from_slice(&((g1.len() / 2) as u16).to_be_bytes());
        let short_sfnt = build_sfnt(&[
            (*b"head", head_short),
            (*b"maxp", maxp_short),
            (*b"loca", loca_short),
            (*b"glyf", g1),
        ]);
        let font_short = TrueTypeFont::parse(&short_sfnt).unwrap();
        assert_eq!(font_short.index_to_loc_format, 0);
        assert!(
            !font_short
                .glyph_outline(1, &budget)
                .unwrap()
                .path
                .is_empty()
        );
    }

    #[test]
    fn parses_ttc_name_tables_and_selects_face_by_name() {
        let g1 = make_simple_glyph(&[(0, 0, true), (500, 0, true), (250, 500, true)]);
        let make_face_tables = |family: &str, sub: &str, ps: &str| {
            let mut head = vec![0u8; 54];
            head[18..20].copy_from_slice(&1000u16.to_be_bytes());
            head[50..52].copy_from_slice(&1i16.to_be_bytes());
            let mut maxp = vec![0u8; 6];
            maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
            maxp[4..6].copy_from_slice(&2u16.to_be_bytes());
            let mut loca = Vec::new();
            loca.extend_from_slice(&0u32.to_be_bytes());
            loca.extend_from_slice(&0u32.to_be_bytes());
            loca.extend_from_slice(&(g1.len() as u32).to_be_bytes());
            let name = build_name_table(family, sub, ps);
            vec![
                (*b"head", head),
                (*b"maxp", maxp),
                (*b"loca", loca),
                (*b"glyf", g1.clone()),
                (*b"name", name),
            ]
        };

        let f0_tables = make_face_tables("TestSans", "Regular", "TestSans-Regular");
        let f1_tables = make_face_tables("TestSans", "Bold", "TestSans-Bold");

        // Assemble a 2-face TTC:
        // Header: 12 + 2*4 = 20 bytes
        let f0_off = 20usize;
        let f0_dir_len = 12 + f0_tables.len() * 16;
        let f1_off = f0_off + f0_dir_len;
        let f1_dir_len = 12 + f1_tables.len() * 16;
        let mut data_cursor = f1_off + f1_dir_len;

        let mut ttc = Vec::new();
        ttc.extend_from_slice(b"ttcf");
        ttc.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        ttc.extend_from_slice(&2u32.to_be_bytes());
        ttc.extend_from_slice(&(f0_off as u32).to_be_bytes());
        ttc.extend_from_slice(&(f1_off as u32).to_be_bytes());

        let mut payloads = Vec::new();
        for face_tables in [&f0_tables, &f1_tables] {
            ttc.extend_from_slice(&[0x00, 0x01, 0x00, 0x00]);
            ttc.extend_from_slice(&(face_tables.len() as u16).to_be_bytes());
            ttc.extend_from_slice(&[0u8; 6]);
            for (tag, bytes) in face_tables {
                ttc.extend_from_slice(tag);
                ttc.extend_from_slice(&0u32.to_be_bytes());
                ttc.extend_from_slice(&(data_cursor as u32).to_be_bytes());
                ttc.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
                let padded = (bytes.len() + 3) & !3;
                data_cursor += padded;
                payloads.push(bytes.as_slice());
            }
        }
        for bytes in payloads {
            ttc.extend_from_slice(bytes);
            while ttc.len() % 4 != 0 {
                ttc.push(0);
            }
        }

        assert_eq!(TrueTypeFont::ttc_face_count(&ttc), 2);
        let names = TrueTypeFont::read_ttc_face_names(&ttc);
        assert_eq!(names.len(), 2);
        assert_eq!(
            names[0].postscript_name.as_deref(),
            Some("TestSans-Regular")
        );
        assert_eq!(names[1].postscript_name.as_deref(), Some("TestSans-Bold"));

        let bold_face = TrueTypeFont::parse_ttc_by_name(&ttc, "TestSans-Bold").unwrap();
        assert_eq!(bold_face.postscript_name(), Some("TestSans-Bold"));
        assert_eq!(bold_face.subfamily_name(), Some("Bold"));
    }

    #[test]
    fn truetype_non_monotonic_loca_extracts_all_glyphs() {
        let tri = [(0, 0, true), (500, 0, true), (250, 700, true)];
        let g1 = make_simple_glyph(&tri);
        let g2 = make_simple_glyph(&tri);
        // Put g2 first at offset 0 and g1 second at offset g2.len(), then store loca out of order:
        // gid 0 -> empty (end, end), gid 1 -> g2.len(), gid 2 -> 0, sentinel -> total_len.
        let mut glyf = Vec::new();
        glyf.extend_from_slice(&g2);
        let off_g1 = glyf.len() as u32;
        glyf.extend_from_slice(&g1);
        let total = glyf.len() as u32;

        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[50..52].copy_from_slice(&1i16.to_be_bytes()); // long loca

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&3u16.to_be_bytes());

        let mut loca = Vec::new();
        loca.extend_from_slice(&total.to_be_bytes()); // gid 0 (empty: total..total)
        loca.extend_from_slice(&off_g1.to_be_bytes()); // gid 1 (starts after gid 2!)
        loca.extend_from_slice(&0u32.to_be_bytes()); // gid 2 (starts at 0!)
        loca.extend_from_slice(&total.to_be_bytes()); // sentinel

        let sfnt = build_sfnt(&[
            (*b"head", head),
            (*b"maxp", maxp),
            (*b"loca", loca),
            (*b"glyf", glyf),
        ]);
        let font = TrueTypeFont::parse(&sfnt).unwrap();
        let budget = Budget::default();
        // Both gid 1 (where loca[2] < loca[1]) and gid 2 must extract full outlines!
        assert!(!font.glyph_outline(1, &budget).unwrap().path.is_empty());
        assert!(!font.glyph_outline(2, &budget).unwrap().path.is_empty());
    }

    #[test]
    fn truetype_symbol_cmap_explicit_gid_zero() {
        // Real glyph placed at GID 0, mapped by Windows Symbol (3, 0) Format 4 cmap:
        // 0xF020 + 0x0FE0 = 0x10000 -> 0 mod 65536 (GID 0).
        let g0 = make_simple_glyph(&[(0, 0, true), (500, 0, true), (250, 700, true)]);
        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[50..52].copy_from_slice(&1i16.to_be_bytes());

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&1u16.to_be_bytes());

        let mut loca = Vec::new();
        loca.extend_from_slice(&0u32.to_be_bytes());
        loca.extend_from_slice(&(g0.len() as u32).to_be_bytes());

        // Build Format 4 subtable with 2 segments: [0xF020..0xF020, delta=0x0FE0], [0xFFFF..0xFFFF, delta=1]
        let mut sub = Vec::new();
        sub.extend_from_slice(&4u16.to_be_bytes()); // format
        sub.extend_from_slice(&32u16.to_be_bytes()); // length
        sub.extend_from_slice(&0u16.to_be_bytes()); // language
        sub.extend_from_slice(&4u16.to_be_bytes()); // segCountX2 = 2 * 2
        sub.extend_from_slice(&4u16.to_be_bytes()); // searchRange
        sub.extend_from_slice(&1u16.to_be_bytes()); // entrySelector
        sub.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
        sub.extend_from_slice(&0xF020u16.to_be_bytes()); // endCode[0]
        sub.extend_from_slice(&0xFFFFu16.to_be_bytes()); // endCode[1]
        sub.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
        sub.extend_from_slice(&0xF020u16.to_be_bytes()); // startCode[0]
        sub.extend_from_slice(&0xFFFFu16.to_be_bytes()); // startCode[1]
        sub.extend_from_slice(&0x0FE0i16.to_be_bytes()); // idDelta[0]
        sub.extend_from_slice(&1i16.to_be_bytes()); // idDelta[1]
        sub.extend_from_slice(&0u16.to_be_bytes()); // idRangeOffset[0]
        sub.extend_from_slice(&0u16.to_be_bytes()); // idRangeOffset[1]

        let mut cmap = Vec::new();
        cmap.extend_from_slice(&0u16.to_be_bytes()); // version
        cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables
        cmap.extend_from_slice(&3u16.to_be_bytes()); // platformID = Windows
        cmap.extend_from_slice(&0u16.to_be_bytes()); // encodingID = Symbol
        cmap.extend_from_slice(&12u32.to_be_bytes()); // offset
        cmap.extend_from_slice(&sub);

        let sfnt = build_sfnt(&[
            (*b"head", head),
            (*b"maxp", maxp),
            (*b"loca", loca),
            (*b"glyf", g0),
            (*b"cmap", cmap),
        ]);
        let font = TrueTypeFont::parse(&sfnt).unwrap();
        assert_eq!(font.glyph_id_for_symbol_code(0x20), Some(0));
        assert_eq!(font.glyph_id_for_symbol_code(0x21), None);
        assert!(
            !font
                .glyph_outline(0, &Budget::default())
                .unwrap()
                .path
                .is_empty()
        );
    }

    #[test]
    fn truetype_skips_grid_fitting_on_normal_fonts_and_executes_on_stroke_constructed_fonts() {
        use nova_core::path::PathVerb;

        // Build a 4-point square (131,0)-(311,0)-(311,100)-(131,100):
        // SVTCA[x], PUSHB[1] 0, PUSHW[1] 256 (4 px in 26.6 -> +16 FUnits at upem=1024/ppem=256),
        // SHPIX, IUP[x].
        let inst: &[u8] = &[0x01, 0xB0, 0x00, 0xB8, 0x01, 0x00, 0x38, 0x31];
        let build_simple = |glyph_inst: &[u8]| -> Vec<u8> {
            let mut g = Vec::new();
            g.extend_from_slice(&1i16.to_be_bytes()); // num_contours = 1
            g.extend_from_slice(&131i16.to_be_bytes()); // xMin
            g.extend_from_slice(&0i16.to_be_bytes()); // yMin
            g.extend_from_slice(&311i16.to_be_bytes()); // xMax
            g.extend_from_slice(&100i16.to_be_bytes()); // yMax
            g.extend_from_slice(&3u16.to_be_bytes()); // endPtsOfContours[0] = 3
            g.extend_from_slice(&(glyph_inst.len() as u16).to_be_bytes());
            g.extend_from_slice(glyph_inst);
            g.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
            for dx in [131i16, 180, 0, -180] {
                g.extend_from_slice(&dx.to_be_bytes());
            }
            for dy in [0i16, 0, 100, 0] {
                g.extend_from_slice(&dy.to_be_bytes());
            }
            g
        };

        // 1. Normal hinted simple font (no stroke-constructed composite architecture):
        //    preserves exact unhinted X = 131.0 regardless of family name.
        let g_hinted = build_simple(inst);
        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&1024u16.to_be_bytes());
        head[50..52].copy_from_slice(&1i16.to_be_bytes());

        let mut maxp = vec![0u8; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&1u16.to_be_bytes());

        let mut loca = Vec::new();
        loca.extend_from_slice(&0u32.to_be_bytes());
        loca.extend_from_slice(&(g_hinted.len() as u32).to_be_bytes());

        let sfnt_normal = build_sfnt(&[
            (*b"head", head.clone()),
            (*b"maxp", maxp),
            (*b"loca", loca),
            (*b"glyf", g_hinted),
            (*b"fpgm", vec![0xB0, 0x00, 0x2C, 0x2D]),
        ]);
        let normal = TrueTypeFont::parse(&sfnt_normal).unwrap();

        // 2. Structurally stroke-constructed font (non-empty `fpgm` + unhinted simple stroke
        //    primitive GID 0 + instructed composite GID 1 with WE_HAVE_INSTRUCTIONS, no `name`
        //    table at all): executes composite bytecode (+16 FUnits -> 147.0).
        let g_stroke = build_simple(&[]);
        let mut g_comp = Vec::new();
        g_comp.extend_from_slice(&(-1i16).to_be_bytes());
        g_comp.extend_from_slice(&131i16.to_be_bytes());
        g_comp.extend_from_slice(&0i16.to_be_bytes());
        g_comp.extend_from_slice(&311i16.to_be_bytes());
        g_comp.extend_from_slice(&100i16.to_be_bytes());
        // ARGS_ARE_XY_VALUES (0x0002) | WE_HAVE_INSTRUCTIONS (0x0100)
        g_comp.extend_from_slice(&0x0102u16.to_be_bytes());
        g_comp.extend_from_slice(&0u16.to_be_bytes()); // comp_gid = 0
        g_comp.extend_from_slice(&[0u8, 0u8]); // dx=0, dy=0
        g_comp.extend_from_slice(&(inst.len() as u16).to_be_bytes());
        g_comp.extend_from_slice(inst);

        let mut glyf2 = g_stroke.clone();
        let g1_off = glyf2.len() as u32;
        glyf2.extend_from_slice(&g_comp);
        let g_end = glyf2.len() as u32;

        let mut maxp2 = vec![0u8; 32];
        maxp2[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp2[4..6].copy_from_slice(&2u16.to_be_bytes());

        let mut loca2 = Vec::new();
        loca2.extend_from_slice(&0u32.to_be_bytes());
        loca2.extend_from_slice(&g1_off.to_be_bytes());
        loca2.extend_from_slice(&g_end.to_be_bytes());

        let sfnt_stroke = build_sfnt(&[
            (*b"head", head),
            (*b"maxp", maxp2),
            (*b"loca", loca2),
            (*b"glyf", glyf2),
            (*b"fpgm", vec![0xB0, 0x00, 0x2C, 0x2D]),
        ]);
        let stroke_constructed = TrueTypeFont::parse(&sfnt_stroke).unwrap();

        let min_x_of = |font: &TrueTypeFont, gid: u16| -> f64 {
            let outline = font.glyph_outline(gid, &Budget::default()).unwrap();
            let mut min_x = f64::INFINITY;
            for v in &outline.path.verbs {
                if let PathVerb::MoveTo(p) | PathVerb::LineTo(p) = *v {
                    min_x = min_x.min(p.x);
                }
            }
            min_x
        };

        assert!((min_x_of(&normal, 0) - 131.0).abs() < 1e-6);
        assert!((min_x_of(&stroke_constructed, 1) - 147.0).abs() < 1e-6);
    }

    #[test]
    fn truetype_composite_glyph_shares_single_vm_budget_across_components() {
        use nova_core::path::PathVerb;
        use std::time::Instant;

        // FDEF 0: PUSHB 0, POP, ENDF (~4 ops per call)
        let fpgm = vec![0xB0, 0x00, 0x2C, 0xB0, 0x00, 0x21, 0x2D];
        // Simple glyph GID 0: LOOPCALL(count=400, fn=0) (~1,600 ops), then SHPIX pt 0 by +256 (+16 FUnits), IUP[x]
        let inst: &[u8] = &[
            0xB8, 0x01, 0x90, // PUSHW 400
            0xB0, 0x00, // PUSHB 0
            0x2A, // LOOPCALL
            0x01, 0xB0, 0x00, 0xB8, 0x01, 0x00, 0x38, 0x31,
        ];
        let mut g0 = Vec::new();
        g0.extend_from_slice(&1i16.to_be_bytes());
        g0.extend_from_slice(&131i16.to_be_bytes());
        g0.extend_from_slice(&0i16.to_be_bytes());
        g0.extend_from_slice(&311i16.to_be_bytes());
        g0.extend_from_slice(&100i16.to_be_bytes());
        g0.extend_from_slice(&3u16.to_be_bytes());
        g0.extend_from_slice(&(inst.len() as u16).to_be_bytes());
        g0.extend_from_slice(inst);
        g0.extend_from_slice(&[0x01, 0x01, 0x01, 0x01]);
        for dx in [131i16, 180, 0, -180] {
            g0.extend_from_slice(&dx.to_be_bytes());
        }
        for dy in [0i16, 0, 100, 0] {
            g0.extend_from_slice(&dy.to_be_bytes());
        }

        // Composite glyph GID 1: 200 copies of GID 0 (total ~320,000 ops > MAX_OPS_GLYPH = 100,000).
        let mut g1 = Vec::new();
        g1.extend_from_slice(&(-1i16).to_be_bytes());
        g1.extend_from_slice(&0i16.to_be_bytes());
        g1.extend_from_slice(&0i16.to_be_bytes());
        g1.extend_from_slice(&500i16.to_be_bytes());
        g1.extend_from_slice(&500i16.to_be_bytes());
        for i in 0..200usize {
            // ARGS_ARE_XY_VALUES | MORE_COMPONENTS (and WE_HAVE_INSTRUCTIONS on final part)
            let flags: u16 = if i + 1 < 200 { 0x0022 } else { 0x0102 };
            g1.extend_from_slice(&flags.to_be_bytes());
            g1.extend_from_slice(&0u16.to_be_bytes()); // comp_gid = 0
            g1.extend_from_slice(&[0u8, 0u8]); // dx=0, dy=0
        }
        g1.extend_from_slice(&0u16.to_be_bytes()); // 0 composite trailing instructions

        let mut glyf = g0.clone();
        let g1_off = glyf.len() as u32;
        glyf.extend_from_slice(&g1);
        let g_end = glyf.len() as u32;

        let mut head = vec![0u8; 54];
        head[18..20].copy_from_slice(&1024u16.to_be_bytes());
        head[50..52].copy_from_slice(&1i16.to_be_bytes());

        let mut maxp = vec![0u8; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&2u16.to_be_bytes());
        maxp[20..22].copy_from_slice(&16u16.to_be_bytes());

        let mut loca = Vec::new();
        loca.extend_from_slice(&0u32.to_be_bytes());
        loca.extend_from_slice(&g1_off.to_be_bytes());
        loca.extend_from_slice(&g_end.to_be_bytes());

        let sfnt = build_sfnt(&[
            (*b"head", head),
            (*b"maxp", maxp),
            (*b"loca", loca),
            (*b"glyf", glyf),
            (*b"fpgm", fpgm),
        ]);
        let font = TrueTypeFont::parse(&sfnt).unwrap();

        let t0 = Instant::now();
        let outline = font.glyph_outline(1, &Budget::default()).unwrap();
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_millis() < 50,
            "composite glyph VM budget took {:?} (expected < 50 ms)",
            elapsed
        );

        let mut shifted_contours = 0usize;
        let mut unshifted_contours = 0usize;
        for v in &outline.path.verbs {
            if let PathVerb::MoveTo(p) = *v {
                if (p.x - 147.0).abs() < 1e-6 {
                    shifted_contours += 1;
                } else if (p.x - 131.0).abs() < 1e-6 {
                    unshifted_contours += 1;
                }
            }
        }
        assert!(shifted_contours > 0, "early components should execute VM");
        assert!(
            unshifted_contours > 0,
            "later components should stop once shared VM budget is exhausted"
        );
    }
}
