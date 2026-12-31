//! Pure-Rust PDF Font engines: TrueType/OpenType (`glyf`/`CFF `), CFF/Type 1C, Type 1
//! (PFB/PFA/FontFile), CMap parsing (`Identity-H`/`Identity-V`/`/ToUnicode`), ISO 32000-1
//! Annex D encodings, and procedural ASCII vector fallback.

#![forbid(unsafe_code)]

pub mod cff;
pub mod cid;
pub mod cmap;
mod cmap_tables;
pub mod encoding;
pub mod fallback;
pub mod system;
pub mod truetype;
mod tt_vm;
pub mod type1;

pub use cff::CffFont;
pub use cid::{adobe_cid_to_unicode, adobe_gb1_cid_to_unicode, adobe_japan1_cid_to_unicode};
pub use cmap::{CMap, CodeSpaceRange};
pub use encoding::{
    Encoding, StandardEncodingKind, glyph_name_to_char, glyph_name_to_unicode, parse_gid_glyph_name,
};
pub use fallback::{fallback_advance_width, fallback_glyph_outline};
pub use nova_core::{Budget, Matrix, NovaError, NovaResult};
pub use system::{
    SystemFontQuery, decode_pdf_font_name, resolve_system_font, resolve_system_font_with_query,
};
pub use truetype::{FontNames, TrueTypeFont};
pub use type1::Type1Font;

/// Extracted glyph outline in font coordinate space together with scaling metadata.
#[derive(Debug, Clone)]
pub struct GlyphOutline {
    /// Cubic Bézier contour path in font units (ready for non-zero winding fill).
    pub path: nova_core::path::Path,
    /// Horizontal advance width in font units.
    pub advance_width: f64,
    /// Font em-square units (e.g. `1000.0` for Type 1/CFF, `2048.0` for many TrueType fonts).
    pub units_per_em: f64,
    /// Optional explicit affine `FontMatrix` (for CFF / Type 1 fonts; `None` implies `1/units_per_em`).
    pub font_matrix: Option<Matrix>,
}

impl GlyphOutline {
    /// Returns the glyph-space-to-text-space (1-unit em) transform matrix.
    pub fn effective_matrix(&self) -> Matrix {
        if let Some(m) = self.font_matrix {
            m
        } else {
            let inv = if self.units_per_em > 0.0 && self.units_per_em.is_finite() {
                1.0 / self.units_per_em
            } else {
                0.001
            };
            Matrix::new(inv, 0.0, 0.0, inv, 0.0, 0.0)
        }
    }

    /// Returns the advance width normalized to 1000-unit PDF glyph space.
    pub fn advance_width_1000(&self) -> f64 {
        if let Some(m) = self.font_matrix {
            self.advance_width * m.a * 1000.0
        } else if self.units_per_em > 0.0 && self.units_per_em.is_finite() {
            self.advance_width * (1000.0 / self.units_per_em)
        } else {
            self.advance_width
        }
    }
}

/// Unified embedded PDF font program (TrueType/OpenType, CFF/Type 1C, or Adobe Type 1).
#[derive(Debug, Clone)]
pub enum EmbeddedFont {
    TrueType(TrueTypeFont),
    Cff(CffFont),
    Type1(Type1Font),
}

impl EmbeddedFont {
    /// Check a known decoded font program length before allocating its buffer.
    pub fn check_program_size(size: usize, budget: &Budget) -> NovaResult<()> {
        if size > budget.max_stream_output_bytes.min(budget.max_memory_bytes) {
            return Err(NovaError::LimitExceeded("decoded stream size".into()));
        }
        Ok(())
    }

    /// Auto-detects and parses an embedded font stream (TrueType/OpenType SFNT, CFF, or Type 1).
    pub fn parse(data: &[u8]) -> NovaResult<Self> {
        if data.len() < 4 {
            return Err(NovaError::Font("embedded font data too short".into()));
        }

        // 1. SFNT / TrueType / OpenType / TrueType Collection
        let magic = &data[0..4];
        if magic == [0x00, 0x01, 0x00, 0x00]
            || magic == b"true"
            || magic == b"typ1"
            || magic == b"OTTO"
            || magic == b"ttcf"
        {
            return Ok(Self::TrueType(TrueTypeFont::parse(data)?));
        }

        // 2. Type 1 PFB (`0x80 0x01`) or PFA (`%!PS` / `%!FontType1`)
        if data[0] == 0x80 || data.starts_with(b"%!") {
            return Ok(Self::Type1(Type1Font::parse(data)?));
        }

        // 3. CFF / Type 1C (major=1, hdrSize>=4, offSize 1..=4)
        let mut cff_err: Option<NovaError> = None;
        if data[0] == 1 && data[2] >= 4 && (1..=4).contains(&data[3]) {
            match CffFont::parse(data) {
                Ok(cff) => return Ok(Self::Cff(cff)),
                Err(err) => cff_err = Some(err),
            }
        }

        // 4. Fallback: raw Type 1 stream without `%!` header (contains `eexec`)
        if let Ok(t1) = Type1Font::parse(data) {
            return Ok(Self::Type1(t1));
        }

        if let Some(err) = cff_err {
            return Err(err);
        }

        Err(NovaError::Font(
            "unrecognized embedded font stream format".into(),
        ))
    }

    /// Number of glyphs available in this embedded font.
    pub fn num_glyphs(&self) -> usize {
        match self {
            Self::TrueType(f) => usize::from(f.num_glyphs),
            Self::Cff(f) => f.num_glyphs(),
            Self::Type1(f) => f.num_glyphs(),
        }
    }

    /// Font em-square units.
    pub fn units_per_em(&self) -> f64 {
        match self {
            Self::TrueType(f) => f64::from(f.units_per_em),
            Self::Cff(f) => f.units_per_em(),
            Self::Type1(f) => f.units_per_em(),
        }
    }

    /// Resolves a glyph ID from a PostScript glyph name (honoring TrueType `post`, CFF charset,
    /// Type 1 `/CharStrings`, AGL Unicode mapping, and `gXXX`/`gidXXX` glyph index names).
    pub fn glyph_id_for_name(&self, name: &str) -> Option<u16> {
        match self {
            Self::TrueType(f) => {
                if let Some(gid) = f.glyph_id_for_name(name) {
                    return Some(gid);
                }
                if let Some(ch) = glyph_name_to_char(name)
                    && let Some(gid) = f.glyph_id_for_unicode(ch)
                {
                    return Some(gid);
                }
                if let Some(gid) = parse_gid_glyph_name(name)
                    && gid < f.num_glyphs
                {
                    return Some(gid);
                }
                None
            }
            Self::Cff(f) => {
                if let Some(gid) = f.glyph_id_for_name(name) {
                    return Some(gid);
                }
                if let Some(gid) = parse_gid_glyph_name(name)
                    && usize::from(gid) < f.num_glyphs()
                {
                    return Some(gid);
                }
                None
            }
            Self::Type1(f) => f.glyph_id_for_name(name),
        }
    }

    /// Resolves a glyph ID from a Unicode scalar value.
    pub fn glyph_id_for_unicode(&self, ch: char) -> Option<u16> {
        match self {
            Self::TrueType(f) => f.glyph_id_for_unicode(ch),
            Self::Cff(f) => {
                // Try direct single-byte WinAnsi/Standard encoding name lookup
                if (ch as u32) < 128 {
                    let b = ch as u8;
                    if let Some(name) = StandardEncodingKind::WinAnsi.glyph_name(b)
                        && let Some(gid) = f.glyph_id_for_name(name)
                    {
                        return Some(gid);
                    }
                }
                None
            }
            Self::Type1(f) => {
                if (ch as u32) < 128 {
                    let b = ch as u8;
                    if let Some(name) = StandardEncodingKind::WinAnsi.glyph_name(b)
                        && let Some(gid) = f.glyph_id_for_name(name)
                    {
                        return Some(gid);
                    }
                }
                None
            }
        }
    }

    /// Resolves a glyph ID from a CID (for CID-keyed CFF, OpenType CID-keyed CFF, or Identity TrueType).
    pub fn glyph_id_for_cid(&self, cid: u16) -> Option<u16> {
        match self {
            Self::TrueType(f) => f.glyph_id_for_cid(cid),
            Self::Cff(f) => {
                if f.is_cid {
                    f.glyph_id_for_cid(cid)
                } else {
                    (usize::from(cid) < f.num_glyphs()).then_some(cid)
                }
            }
            Self::Type1(f) => (usize::from(cid) < f.num_glyphs()).then_some(cid),
        }
    }

    /// Returns the CID character collection Ordering (e.g. `"Japan1"`, `"GB1"`) if this font is
    /// natively CID-keyed (standalone CFF or OpenType CFF).
    pub fn cid_ordering(&self) -> Option<&str> {
        match self {
            Self::TrueType(f) => f.cid_ordering(),
            Self::Cff(f) => f.cid_ordering(),
            Self::Type1(_) => None,
        }
    }

    /// Resolves a glyph ID from an 8-bit character code using an optional PDF `Encoding`.
    pub fn glyph_id_for_code(&self, code: u8, pdf_encoding: Option<&Encoding>) -> Option<u16> {
        // 1. If a PDF `/Encoding` is provided, map code -> glyph name first.
        if let Some(enc) = pdf_encoding
            && let Some(name) = enc.glyph_name(code)
        {
            // Explicit `/.notdef` should not draw a TrueType/system tofu box; for ASCII space
            // (`0x20`) fall back to `"space"` so word spacing is preserved without visible ink.
            if name == ".notdef" {
                return if code == b' ' {
                    self.glyph_id_for_name("space")
                } else {
                    None
                };
            }
            if let Some(gid) = self.glyph_id_for_name(name) {
                return Some(gid);
            }
        }

        // 2. Font-native encoding / cmap fallbacks per ISO 32000-1 §9.6.6.
        match self {
            Self::TrueType(f) => {
                if let Some(gid) = f.glyph_id_for_symbol_code(code) {
                    return Some(gid);
                }
                if let Some(gid) = f.glyph_id_for_mac_roman(code) {
                    return Some(gid);
                }
                if let Some(name) = StandardEncodingKind::WinAnsi.glyph_name(code)
                    && let Some(gid) = self.glyph_id_for_name(name)
                {
                    return Some(gid);
                }
                f.glyph_id_for_unicode(char::from(code))
            }
            Self::Cff(f) => {
                let gid = f.glyph_id_for_code(code);
                if gid != 0 { Some(gid) } else { None }
            }
            Self::Type1(f) => f.glyph_id_for_code(code),
        }
    }

    /// Extracts the glyph outline and advance width for `gid`.
    pub fn glyph_outline(&self, gid: u16, budget: &Budget) -> NovaResult<GlyphOutline> {
        match self {
            Self::TrueType(f) => f.glyph_outline(gid, budget),
            Self::Cff(f) => f.glyph_outline(gid, budget),
            Self::Type1(f) => f.glyph_outline(gid, budget),
        }
    }

    /// Extracts the glyph outline for a glyph name (resolving via `glyph_id_for_name`).
    pub fn glyph_outline_by_name(&self, name: &str, budget: &Budget) -> NovaResult<GlyphOutline> {
        match self {
            Self::Type1(f) => f.glyph_outline_by_name(name, budget),
            _ => {
                let gid = self
                    .glyph_id_for_name(name)
                    .ok_or_else(|| NovaError::Font(format!("glyph `{name}` not found")))?;
                self.glyph_outline(gid, budget)
            }
        }
    }

    /// Returns the advance width in font units for `gid`.
    pub fn advance_width(&self, gid: u16, budget: &Budget) -> NovaResult<f64> {
        match self {
            Self::TrueType(f) => Ok(f.advance_width(gid)),
            Self::Cff(f) => Ok(f.glyph_outline(gid, budget)?.advance_width),
            Self::Type1(f) => Ok(f.glyph_outline(gid, budget)?.advance_width),
        }
    }

    /// Returns the advance width normalized to 1000-unit PDF glyph space without extracting a
    /// TrueType glyph outline.
    pub fn advance_width_1000(&self, gid: u16, budget: &Budget) -> NovaResult<f64> {
        match self {
            Self::TrueType(f) => {
                if gid >= f.num_glyphs {
                    return Err(NovaError::Font(format!(
                        "TrueType glyph id {gid} >= numGlyphs {}",
                        f.num_glyphs
                    )));
                }
                let aw = f.advance_width(gid);
                let upem = f64::from(f.units_per_em);
                Ok(if upem > 0.0 && upem.is_finite() {
                    aw * (1000.0 / upem)
                } else {
                    aw
                })
            }
            Self::Cff(f) => Ok(f.glyph_outline(gid, budget)?.advance_width_1000()),
            Self::Type1(f) => Ok(f.glyph_outline(gid, budget)?.advance_width_1000()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_outline_effective_matrix_and_normalized_width() {
        let tt_outline = GlyphOutline {
            path: nova_core::path::Path::new(),
            advance_width: 1024.0,
            units_per_em: 2048.0,
            font_matrix: None,
        };
        assert!((tt_outline.advance_width_1000() - 500.0).abs() < 1e-6);
        let m = tt_outline.effective_matrix();
        assert!((m.a - 1.0 / 2048.0).abs() < 1e-12);

        let cff_outline = GlyphOutline {
            path: nova_core::path::Path::new(),
            advance_width: 600.0,
            units_per_em: 1000.0,
            font_matrix: Some(Matrix::new(0.001, 0.0, 0.0, 0.001, 0.0, 0.0)),
        };
        assert!((cff_outline.advance_width_1000() - 600.0).abs() < 1e-6);
    }

    #[test]
    fn program_size_obeys_both_limits() {
        for (memory, stream) in [(7, 8), (8, 7)] {
            let budget = Budget {
                max_memory_bytes: memory,
                max_stream_output_bytes: stream,
                ..Budget::default()
            };
            assert!(EmbeddedFont::check_program_size(7, &budget).is_ok());
            assert!(matches!(
                EmbeddedFont::check_program_size(8, &budget),
                Err(NovaError::LimitExceeded(_))
            ));
        }
    }

    #[test]
    fn embedded_font_rejects_garbage_cleanly() {
        assert!(matches!(
            EmbeddedFont::parse(b"not a font"),
            Err(NovaError::Font(_))
        ));
        assert!(matches!(EmbeddedFont::parse(b""), Err(NovaError::Font(_))));
    }

    #[test]
    fn glyph_id_for_code_notdef_space_uses_space_not_tofu_box() {
        // If a system font (e.g. Times-Roman) is available, `/Differences [32 /.notdef]` must
        // map code 32 to the blank `"space"` glyph rather than GID 0's `.notdef` box.
        let Some(font) = resolve_system_font("Times-Roman", false, 0) else {
            return;
        };
        let mut enc = Encoding::from_base(StandardEncodingKind::Standard);
        enc.set_difference(b' ', ".notdef");
        enc.set_difference(b'A', ".notdef");

        let space_gid = font.glyph_id_for_name("space");
        assert_eq!(font.glyph_id_for_code(b' ', Some(&enc)), space_gid);
        assert_ne!(font.glyph_id_for_code(b' ', Some(&enc)), Some(0));
        assert_eq!(font.glyph_id_for_code(b'A', Some(&enc)), None);
    }

    #[test]
    fn advance_width_1000_matches_glyph_outline() {
        let Some(font) = resolve_system_font("Times-Roman", false, 0) else {
            return;
        };
        let budget = Budget::default();
        for ch in [' ', 'A', 'W', 'i', '0'] {
            if let Some(gid) = font.glyph_id_for_unicode(ch) {
                let fast = font.advance_width_1000(gid, &budget).unwrap();
                let full = font
                    .glyph_outline(gid, &budget)
                    .unwrap()
                    .advance_width_1000();
                assert!((fast - full).abs() < 1e-9, "gid {gid}: {fast} vs {full}");
            }
        }
        assert!(font.advance_width_1000(u16::MAX, &budget).is_err());
    }
}
