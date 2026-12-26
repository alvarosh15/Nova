//! Read-only system font resolution and process-wide caching for non-embedded PDF fonts.
//!
//! Searches standard OS font directories (`/System/Library/Fonts`,
//! `/System/Library/Fonts/Supplemental`, `/Library/Fonts`, `/usr/share/fonts`,
//! `/usr/local/share/fonts`) and caches every resolved font face in a process-global
//! `OnceLock<Mutex<HashMap<...>>>` so font files are parsed at most once per process.

use crate::EmbeddedFont;
use crate::truetype::{FontNames, TrueTypeFont};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Maximum single system font file size we will read (128 MiB; covers CJK TTCs such as
/// Songti/STHeiti while avoiding giant bitmap emoji collections).
const MAX_SYSTEM_FONT_FILE_BYTES: u64 = 128 * 1024 * 1024;

// PDF FontDescriptor /Flags bit masks (ISO 32000-1 Table 123).
const FLAG_FIXED_PITCH: u32 = 1 << 0;
const FLAG_SERIF: u32 = 1 << 1;
const FLAG_SYMBOLIC: u32 = 1 << 2;
const FLAG_ITALIC: u32 = 1 << 6;
const FLAG_FORCE_BOLD: u32 = 1 << 18;

#[derive(Debug, Clone)]
struct IndexedFontFile {
    path: PathBuf,
    stem_norm: String,
    is_ttc: bool,
}

#[derive(Debug, Default)]
struct FontIndex {
    /// Exact lowercase filename (e.g. `"helvetica.ttc"`, `"arial bold.ttf"`) -> first matching path.
    by_filename: HashMap<String, PathBuf>,
    /// All indexed font files in deterministic priority order.
    entries: Vec<IndexedFontFile>,
}

impl FontIndex {
    fn build() -> Self {
        let mut index = Self::default();
        let roots: &[(&str, usize)] = &[
            ("/System/Library/Fonts", 1),
            ("/System/Library/Fonts/Supplemental", 1),
            ("/Library/Fonts", 2),
            ("/usr/share/fonts", 4),
            ("/usr/local/share/fonts", 3),
        ];
        for &(dir, max_depth) in roots {
            index.scan_dir(Path::new(dir), max_depth);
        }
        index
    }

    fn scan_dir(&mut self, dir: &Path, remaining_depth: usize) {
        if remaining_depth == 0 {
            return;
        }
        let Ok(read_dir) = fs::read_dir(dir) else {
            return;
        };
        let mut children: Vec<PathBuf> = read_dir
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .collect();
        // Sort deterministically so font selection never depends on filesystem inode order.
        children.sort();

        for path in children {
            let Ok(meta) = fs::metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                if remaining_depth > 1 {
                    self.scan_dir(&path, remaining_depth - 1);
                }
                continue;
            }
            if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_SYSTEM_FONT_FILE_BYTES {
                continue;
            }
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
                continue;
            };
            let ext_lower = ext.to_ascii_lowercase();
            let is_ttc = ext_lower == "ttc";
            if !matches!(ext_lower.as_str(), "ttf" | "otf" | "ttc" | "pfb" | "pfa") {
                continue;
            }
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let filename_lower = file_name.to_ascii_lowercase();
            let stem_norm = path
                .file_stem()
                .and_then(|s| s.to_str())
                .map(normalize_key)
                .unwrap_or_default();
            if stem_norm.is_empty() {
                continue;
            }
            self.by_filename
                .entry(filename_lower)
                .or_insert_with(|| path.clone());
            self.entries.push(IndexedFontFile {
                path,
                stem_norm,
                is_ttc,
            });
        }
    }

    /// Finds the best matching installed font file for a normalized family key and desired style.
    fn find_by_family_stem(
        &self,
        family_norm: &str,
        want_bold: bool,
        want_italic: bool,
    ) -> Option<&PathBuf> {
        if family_norm.len() < 3 {
            return None;
        }
        let mut best: Option<(i32, &PathBuf)> = None;
        for entry in &self.entries {
            let Some(rest) = entry.stem_norm.strip_prefix(family_norm) else {
                continue;
            };
            // Avoid matching unrelated families like "arial" against "arialhb" or "arialnarrow"
            // unless the remainder is empty or purely style tokens.
            let (is_style_only, has_bold, has_italic, has_narrow_or_black) =
                classify_style_suffix(rest);
            if !rest.is_empty() && !is_style_only {
                continue;
            }

            let mut score = 100i32;
            if rest.is_empty() {
                score += if entry.is_ttc {
                    25
                } else if !want_bold && !want_italic {
                    40
                } else {
                    5
                };
            }
            if !entry.is_ttc {
                if has_bold == want_bold {
                    score += 30;
                } else {
                    score -= 20;
                }
                if has_italic == want_italic {
                    score += 30;
                } else {
                    score -= 20;
                }
            }
            if has_narrow_or_black {
                score -= 15;
            }
            if best.is_none_or(|(best_score, _)| score > best_score) {
                best = Some((score, &entry.path));
            }
        }
        best.map(|(_, p)| p)
    }
}

fn font_index() -> &'static FontIndex {
    static INDEX: OnceLock<FontIndex> = OnceLock::new();
    INDEX.get_or_init(FontIndex::build)
}

type RequestCacheMap = HashMap<String, Option<Arc<EmbeddedFont>>>;
type FaceCacheMap = HashMap<(PathBuf, usize), Option<Arc<EmbeddedFont>>>;

fn request_cache() -> &'static Mutex<RequestCacheMap> {
    static CACHE: OnceLock<Mutex<RequestCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn face_cache() -> &'static Mutex<FaceCacheMap> {
    static CACHE: OnceLock<Mutex<FaceCacheMap>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn ttc_names_cache() -> &'static Mutex<HashMap<PathBuf, Vec<FontNames>>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Vec<FontNames>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Resolves a non-embedded PDF font (`/BaseFont`, symbolic flag, and `/FontDescriptor /Flags`)
/// to a real OS system font, cached globally so each font file/face is parsed at most once per
/// process.
///
/// Returns `None` when no suitable system font exists (callers should then fall back to
/// [`crate::fallback_glyph_outline`]).
pub fn resolve_system_font(
    base_font: &str,
    is_symbolic: bool,
    flags: u32,
) -> Option<Arc<EmbeddedFont>> {
    let trimmed = base_font.trim().trim_start_matches('/');
    if trimmed.is_empty() {
        return None;
    }

    let cache_key = format!("{trimmed}\0{}\0{flags}", u8::from(is_symbolic));
    if let Ok(guard) = request_cache().lock()
        && let Some(cached) = guard.get(&cache_key)
    {
        return cached.clone();
    }

    let resolved = resolve_system_font_uncached(trimmed, is_symbolic, flags);

    if let Ok(mut guard) = request_cache().lock() {
        guard.insert(cache_key, resolved.clone());
    }
    resolved
}

#[derive(Debug, Clone, Copy)]
struct RequestedStyle {
    bold: bool,
    italic: bool,
    narrow: bool,
    black: bool,
}

const DIRECT_FONT_DIRS: &[&str] = &[
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "/Library/Fonts",
    "/usr/share/fonts",
    "/usr/local/share/fonts",
];

fn load_first_available_in_dirs(
    dirs: &[&Path],
    filenames: &[&str],
    preferred_ps_names: &[&str],
    style: RequestedStyle,
    tried_paths: &mut Vec<PathBuf>,
) -> Option<Arc<EmbeddedFont>> {
    for &cand in filenames {
        for &dir in dirs {
            let path = dir.join(cand);
            if let Ok(meta) = fs::metadata(&path)
                && meta.is_file()
                && meta.len() > 0
                && meta.len() <= MAX_SYSTEM_FONT_FILE_BYTES
            {
                if let Some(font) = load_font_face(&path, preferred_ps_names, style) {
                    return Some(font);
                }
                tried_paths.push(path);
            }
        }
    }
    None
}

fn resolve_system_font_uncached(
    base_font: &str,
    is_symbolic: bool,
    flags: u32,
) -> Option<Arc<EmbeddedFont>> {
    let stripped = strip_subset_prefix(base_font);
    let style = detect_style(stripped, flags);
    let norm_full = normalize_key(stripped);
    let family_norm = strip_style_tokens(&norm_full);

    // 1. Standard 14 & exact well-known PDF font families/aliases (fast direct path probe)
    if let Some(font) = resolve_known_family(&norm_full, &family_norm, style) {
        return Some(font);
    }

    let symbolic = is_symbolic || (flags & FLAG_SYMBOLIC) != 0;

    // 2. Non-embedded CJK font families (Japanese, Simplified/Traditional Chinese, Korean)
    if let Some(font) = resolve_cjk_family(stripped, &norm_full, style, flags, symbolic) {
        return Some(font);
    }

    // 3. Direct arbitrary named system font lookup (lazily scans OS font directories)
    let idx = font_index();
    if let Some(path) = idx
        .find_by_family_stem(&norm_full, style.bold, style.italic)
        .or_else(|| idx.find_by_family_stem(&family_norm, style.bold, style.italic))
        && let Some(font) = load_font_face(path, &[stripped], style)
    {
        return Some(font);
    }

    // 4. Generic fallback for non-symbolic text fonts driven by PDF FontDescriptor flags
    if !symbolic {
        if (flags & FLAG_FIXED_PITCH) != 0 {
            return resolve_courier(style, false);
        }
        if (flags & FLAG_SERIF) != 0 {
            return resolve_times(style, false);
        }
        return resolve_helvetica(style, false);
    }

    None
}

fn resolve_known_family(
    norm_full: &str,
    family_norm: &str,
    style: RequestedStyle,
) -> Option<Arc<EmbeddedFont>> {
    // Symbol
    if matches!(
        family_norm,
        "symbol" | "symbolmt" | "standardsyml" | "standardsymbolsl" | "standardsymbolsps"
    ) || norm_full == "symbol"
        || norm_full == "symbolmt"
    {
        return load_first_available(
            &[
                "Symbol.ttf",
                "Apple Symbols.ttf",
                "StandardSymbolsPS.t1",
                "DejaVuSans.ttf",
            ],
            &["Symbol"],
            style,
        );
    }

    // ZapfDingbats
    if matches!(
        family_norm,
        "zapfdingbats" | "dingbats" | "itczapfdingbats" | "d050000l"
    ) || norm_full.contains("zapfdingbats")
    {
        return load_first_available(
            &[
                "ZapfDingbats.ttf",
                "Wingdings.ttf",
                "D050000L.otf",
                "DejaVuSans.ttf",
            ],
            &["ZapfDingbats"],
            style,
        );
    }

    // Wingdings / Webdings
    if norm_full.starts_with("wingdings3") {
        return load_first_available(&["Wingdings 3.ttf", "Wingdings.ttf"], &[], style);
    }
    if norm_full.starts_with("wingdings2") {
        return load_first_available(&["Wingdings 2.ttf", "Wingdings.ttf"], &[], style);
    }
    if norm_full.starts_with("wingdings") {
        return load_first_available(&["Wingdings.ttf"], &[], style);
    }
    if norm_full.starts_with("webdings") {
        return load_first_available(&["Webdings.ttf"], &[], style);
    }

    // Arial Unicode MS
    if norm_full.starts_with("arialunicode") {
        return load_first_available(
            &["Arial Unicode.ttf", "Arial.ttf", "Helvetica.ttc"],
            &["ArialUnicodeMS"],
            style,
        );
    }

    // Arial Narrow
    if norm_full.starts_with("arialnarrow") || (family_norm == "arial" && style.narrow) {
        let files: &[&str] = match (style.bold, style.italic) {
            (true, true) => &[
                "Arial Narrow Bold Italic.ttf",
                "Arial Narrow Bold.ttf",
                "Arial Narrow.ttf",
                "Arial Bold Italic.ttf",
            ],
            (true, false) => &[
                "Arial Narrow Bold.ttf",
                "Arial Narrow.ttf",
                "Arial Bold.ttf",
            ],
            (false, true) => &[
                "Arial Narrow Italic.ttf",
                "Arial Narrow.ttf",
                "Arial Italic.ttf",
            ],
            (false, false) => &["Arial Narrow.ttf", "Arial.ttf"],
        };
        if let Some(f) = load_first_available(files, &[], style) {
            return Some(f);
        }
    }

    // Arial Black
    if (norm_full.starts_with("arialblack") || (family_norm == "arial" && style.black))
        && let Some(f) = load_first_available(&["Arial Black.ttf", "Arial Bold.ttf"], &[], style)
    {
        return Some(f);
    }

    // Arial / ArialMT (prefer Arial*.ttf, fallback to Helvetica.ttc)
    if matches!(family_norm, "arial" | "arialmt" | "arialps" | "arialpsmt") {
        return resolve_helvetica(style, true);
    }

    // Helvetica / HelveticaNeue / common sans-serif Standard-14 aliases
    if matches!(
        family_norm,
        "helvetica"
            | "helveticaneue"
            | "helveticalt"
            | "helveticaltstd"
            | "nimbussanl"
            | "nimbussans"
            | "liberationsans"
            | "freesans"
            | "sansserif"
            | "swiss"
            | "calibri"
            | "segoeui"
            | "myriadpro"
            | "myriad"
            | "frutiger"
            | "univers"
            | "avantgarde"
            | "dejavusans"
            | "opensans"
            | "roboto"
    ) {
        if family_norm == "helveticaneue"
            && let Some(f) =
                load_first_available(&["HelveticaNeue.ttc", "Helvetica.ttc"], &[], style)
        {
            return Some(f);
        }
        return resolve_helvetica(style, false);
    }

    // Times New Roman (prefer Times New Roman*.ttf, fallback to Times.ttc)
    if matches!(
        family_norm,
        "timesnewroman" | "timesnewromanps" | "timesnewromanpsmt" | "timesnewromanmt" | "timesnr"
    ) {
        return resolve_times(style, true);
    }

    // Times-Roman / common serif Standard-14 aliases
    if matches!(
        family_norm,
        "times"
            | "timesroman"
            | "timesltstd"
            | "nimbusromno9l"
            | "liberationserif"
            | "freeserif"
            | "serif"
            | "roman"
            | "cambria"
            | "minionpro"
            | "minion"
            | "garamond"
            | "century"
            | "newcenturyschlbk"
            | "bookman"
            | "bookmanoldstyle"
            | "dejavuserif"
    ) {
        return resolve_times(style, false);
    }

    // Courier New (prefer Courier New*.ttf, fallback to Courier.ttc)
    if matches!(
        family_norm,
        "couriernew" | "couriernewps" | "couriernewpsmt" | "couriernewmt"
    ) {
        return resolve_courier(style, true);
    }

    // Courier / common monospace Standard-14 aliases
    if matches!(
        family_norm,
        "courier"
            | "courierstd"
            | "nimbusmonl"
            | "nimbusmono"
            | "liberationmono"
            | "freemono"
            | "monospace"
            | "consolas"
            | "dejavusansmono"
            | "lucidaconsole"
    ) {
        return resolve_courier(style, false);
    }

    // Common named desktop fonts with multi-word filenames
    match family_norm {
        "georgia" => {
            let files: &[&str] = match (style.bold, style.italic) {
                (true, true) => &["Georgia Bold Italic.ttf", "Georgia Bold.ttf", "Georgia.ttf"],
                (true, false) => &["Georgia Bold.ttf", "Georgia.ttf"],
                (false, true) => &["Georgia Italic.ttf", "Georgia.ttf"],
                (false, false) => &["Georgia.ttf"],
            };
            return load_first_available(files, &[], style);
        }
        "verdana" => {
            let files: &[&str] = match (style.bold, style.italic) {
                (true, true) => &["Verdana Bold Italic.ttf", "Verdana Bold.ttf", "Verdana.ttf"],
                (true, false) => &["Verdana Bold.ttf", "Verdana.ttf"],
                (false, true) => &["Verdana Italic.ttf", "Verdana.ttf"],
                (false, false) => &["Verdana.ttf"],
            };
            return load_first_available(files, &[], style);
        }
        "tahoma" => {
            let files: &[&str] = if style.bold {
                &["Tahoma Bold.ttf", "Tahoma.ttf"]
            } else {
                &["Tahoma.ttf"]
            };
            return load_first_available(files, &[], style);
        }
        "trebuchetms" | "trebuchet" => {
            let files: &[&str] = match (style.bold, style.italic) {
                (true, true) => &[
                    "Trebuchet MS Bold Italic.ttf",
                    "Trebuchet MS Bold.ttf",
                    "Trebuchet MS.ttf",
                ],
                (true, false) => &["Trebuchet MS Bold.ttf", "Trebuchet MS.ttf"],
                (false, true) => &["Trebuchet MS Italic.ttf", "Trebuchet MS.ttf"],
                (false, false) => &["Trebuchet MS.ttf"],
            };
            return load_first_available(files, &[], style);
        }
        "comicsansms" | "comicsans" => {
            let files: &[&str] = if style.bold {
                &["Comic Sans MS Bold.ttf", "Comic Sans MS.ttf"]
            } else {
                &["Comic Sans MS.ttf"]
            };
            return load_first_available(files, &[], style);
        }
        "impact" => {
            return load_first_available(&["Impact.ttf"], &[], style);
        }
        "palatino" | "palatinolinotype" | "bookantiqua" => {
            return load_first_available(&["Palatino.ttc"], &[], style);
        }
        "optima" => {
            return load_first_available(&["Optima.ttc"], &[], style);
        }
        "baskerville" => {
            return load_first_available(&["Baskerville.ttc"], &[], style);
        }
        "futura" => {
            return load_first_available(&["Futura.ttc"], &[], style);
        }
        "lucidagrande" | "lucidasans" | "lucidasansunicode" => {
            return load_first_available(&["LucidaGrande.ttc"], &[], style);
        }
        "menlo" => {
            return load_first_available(&["Menlo.ttc"], &[], style);
        }
        "monaco" => {
            return load_first_available(&["Monaco.ttf"], &[], style);
        }
        "geneva" => {
            return load_first_available(&["Geneva.ttf"], &[], style);
        }
        _ => {}
    }

    None
}

fn resolve_helvetica(style: RequestedStyle, prefer_arial: bool) -> Option<Arc<EmbeddedFont>> {
    let ps_targets: &[&str] = match (style.bold, style.italic) {
        (true, true) => &["Helvetica-BoldOblique", "Helvetica-BoldItalic"],
        (true, false) => &["Helvetica-Bold"],
        (false, true) => &["Helvetica-Oblique", "Helvetica-Italic"],
        (false, false) => &["Helvetica", "Helvetica-Regular"],
    };
    let arial_files: &[&str] = match (style.bold, style.italic) {
        (true, true) => &["Arial Bold Italic.ttf", "Arial Bold.ttf", "Arial.ttf"],
        (true, false) => &["Arial Bold.ttf", "Arial.ttf"],
        (false, true) => &["Arial Italic.ttf", "Arial.ttf"],
        (false, false) => &["Arial.ttf"],
    };
    let linux_files: &[&str] = match (style.bold, style.italic) {
        (true, true) => &[
            "LiberationSans-BoldItalic.ttf",
            "DejaVuSans-BoldOblique.ttf",
            "NimbusSans-BoldItalic.otf",
        ],
        (true, false) => &[
            "LiberationSans-Bold.ttf",
            "DejaVuSans-Bold.ttf",
            "NimbusSans-Bold.otf",
        ],
        (false, true) => &[
            "LiberationSans-Italic.ttf",
            "DejaVuSans-Oblique.ttf",
            "NimbusSans-Italic.otf",
        ],
        (false, false) => &[
            "LiberationSans-Regular.ttf",
            "DejaVuSans.ttf",
            "NimbusSans-Regular.otf",
        ],
    };

    if prefer_arial {
        load_first_available(arial_files, &[], style)
            .or_else(|| load_first_available(&["Helvetica.ttc"], ps_targets, style))
            .or_else(|| load_first_available(linux_files, &[], style))
    } else {
        load_first_available(&["Helvetica.ttc"], ps_targets, style)
            .or_else(|| load_first_available(arial_files, &[], style))
            .or_else(|| load_first_available(linux_files, &[], style))
    }
}

fn resolve_times(style: RequestedStyle, prefer_tnr: bool) -> Option<Arc<EmbeddedFont>> {
    let ps_targets: &[&str] = match (style.bold, style.italic) {
        (true, true) => &["Times-BoldItalic"],
        (true, false) => &["Times-Bold"],
        (false, true) => &["Times-Italic"],
        (false, false) => &["Times-Roman", "Times"],
    };
    let tnr_files: &[&str] = match (style.bold, style.italic) {
        (true, true) => &[
            "Times New Roman Bold Italic.ttf",
            "Times New Roman Bold.ttf",
            "Times New Roman.ttf",
        ],
        (true, false) => &["Times New Roman Bold.ttf", "Times New Roman.ttf"],
        (false, true) => &["Times New Roman Italic.ttf", "Times New Roman.ttf"],
        (false, false) => &["Times New Roman.ttf"],
    };
    let linux_files: &[&str] = match (style.bold, style.italic) {
        (true, true) => &[
            "LiberationSerif-BoldItalic.ttf",
            "DejaVuSerif-BoldItalic.ttf",
            "NimbusRoman-BoldItalic.otf",
        ],
        (true, false) => &[
            "LiberationSerif-Bold.ttf",
            "DejaVuSerif-Bold.ttf",
            "NimbusRoman-Bold.otf",
        ],
        (false, true) => &[
            "LiberationSerif-Italic.ttf",
            "DejaVuSerif-Italic.ttf",
            "NimbusRoman-Italic.otf",
        ],
        (false, false) => &[
            "LiberationSerif-Regular.ttf",
            "DejaVuSerif.ttf",
            "NimbusRoman-Regular.otf",
        ],
    };

    if prefer_tnr {
        load_first_available(tnr_files, &[], style)
            .or_else(|| load_first_available(&["Times.ttc"], ps_targets, style))
            .or_else(|| load_first_available(linux_files, &[], style))
    } else {
        load_first_available(&["Times.ttc"], ps_targets, style)
            .or_else(|| load_first_available(tnr_files, &[], style))
            .or_else(|| load_first_available(linux_files, &[], style))
    }
}

fn resolve_courier(style: RequestedStyle, prefer_courier_new: bool) -> Option<Arc<EmbeddedFont>> {
    let ps_targets: &[&str] = match (style.bold, style.italic) {
        (true, true) => &["Courier-BoldOblique", "Courier-BoldItalic"],
        (true, false) => &["Courier-Bold"],
        (false, true) => &["Courier-Oblique", "Courier-Italic"],
        (false, false) => &["Courier", "Courier-Regular"],
    };
    let cnew_files: &[&str] = match (style.bold, style.italic) {
        (true, true) => &[
            "Courier New Bold Italic.ttf",
            "Courier New Bold.ttf",
            "Courier New.ttf",
        ],
        (true, false) => &["Courier New Bold.ttf", "Courier New.ttf"],
        (false, true) => &["Courier New Italic.ttf", "Courier New.ttf"],
        (false, false) => &["Courier New.ttf"],
    };
    let linux_files: &[&str] = match (style.bold, style.italic) {
        (true, true) => &[
            "LiberationMono-BoldItalic.ttf",
            "DejaVuSansMono-BoldOblique.ttf",
        ],
        (true, false) => &["LiberationMono-Bold.ttf", "DejaVuSansMono-Bold.ttf"],
        (false, true) => &["LiberationMono-Italic.ttf", "DejaVuSansMono-Oblique.ttf"],
        (false, false) => &["LiberationMono-Regular.ttf", "DejaVuSansMono.ttf"],
    };

    if prefer_courier_new {
        load_first_available(cnew_files, &[], style)
            .or_else(|| load_first_available(&["Courier.ttc"], ps_targets, style))
            .or_else(|| load_first_available(linux_files, &[], style))
    } else {
        load_first_available(&["Courier.ttc"], ps_targets, style)
            .or_else(|| load_first_available(cnew_files, &[], style))
            .or_else(|| load_first_available(linux_files, &[], style))
    }
}

fn resolve_cjk_family(
    raw_name: &str,
    norm_full: &str,
    style: RequestedStyle,
    flags: u32,
    is_symbolic: bool,
) -> Option<Arc<EmbeddedFont>> {
    // Korean
    let is_korean = contains_any(
        norm_full,
        &[
            "batang",
            "dotum",
            "gulim",
            "gungsuh",
            "malgun",
            "hygothic",
            "hysmyeongjo",
            "applegothic",
            "applemyungjo",
            "applesdgothic",
            "nanumgothic",
            "nanummyeongjo",
            "unidotum",
            "baekmuk",
            "smgothic",
            "smmyungjo",
        ],
    ) || contains_any(raw_name, &["바탕", "명조", "굴림", "돋움", "고딕"]);
    if is_korean {
        let is_serif = contains_any(norm_full, &["batang", "myungjo", "myeongjo", "gungsuh"]);
        let files: &[&str] = if is_serif {
            &[
                "AppleMyungjo.ttf",
                "AppleSDGothicNeo.ttc",
                "AppleGothic.ttf",
                "Hiragino Sans GB.ttc",
                "NotoSerifCJK-Regular.ttc",
            ]
        } else {
            &[
                "AppleSDGothicNeo.ttc",
                "AppleGothic.ttf",
                "Hiragino Sans GB.ttc",
                "NotoSansCJK-Regular.ttc",
            ]
        };
        return load_first_available(files, &[], style);
    }

    // Japanese Serif / Mincho (Ryumin, MS-Mincho, KozMin, HeiseiMin, HiraMin, YuMincho)
    // Prefer native Adobe-Japan1 OpenType CFF Hiragino Mincho ProN on macOS.
    let is_jp_serif = contains_any(
        norm_full,
        &[
            "mincho",
            "msmincho",
            "mspmincho",
            "ryumin",
            "kozmin",
            "heiseimin",
            "hiramin",
            "yumincho",
            "notoserifjp",
            "sourcehanserifjp",
        ],
    ) || raw_name.contains("明朝");
    if is_jp_serif {
        let ps_targets: &[&str] = if style.bold {
            &["HiraMinProN-W6", "HiraMinPro-W6"]
        } else {
            &["HiraMinProN-W3", "HiraMinPro-W3"]
        };
        return load_first_available(
            &[
                "ヒラキ\u{3099}ノ明朝 ProN.ttc",
                "ヒラギノ明朝 ProN.ttc",
                "Songti.ttc",
                "Hiragino Sans GB.ttc",
                "NotoSerifCJK-Regular.ttc",
                "NotoSansCJK-Regular.ttc",
                "Arial Unicode.ttf",
            ],
            ps_targets,
            style,
        );
    }

    // Japanese Sans / Gothic (GothicBBB, MS-Gothic, KozGo, HeiseiKakuGo, Hiragino Sans/Kaku, YuGothic, Meiryo)
    // Prefer native Adobe-Japan1 OpenType CFF Hiragino Sans on macOS (keep `Hiragino Sans GB` in Chinese path).
    let is_jp_sans = !norm_full.contains("gb")
        && (contains_any(
            norm_full,
            &[
                "msgothic",
                "mspgothic",
                "gothicbbb",
                "kozgo",
                "heiseikakugo",
                "yugothic",
                "meiryo",
                "hirakaku",
                "hiramaru",
                "hiragino",
                "notosansjp",
                "sourcehansansjp",
            ],
        ) || contains_any(raw_name, &["ゴシック", "メイリオ", "角ゴ", "丸ゴ"]));
    if is_jp_sans {
        let files: &[&str] = if style.bold {
            &[
                "ヒラキ\u{3099}ノ角コ\u{3099}シック W6.ttc",
                "ヒラギノ角ゴシック W6.ttc",
                "ヒラキ\u{3099}ノ角コ\u{3099}シック W3.ttc",
                "ヒラギノ角ゴシック W3.ttc",
                "Hiragino Sans GB.ttc",
                "NotoSansCJK-Regular.ttc",
                "Arial Unicode.ttf",
            ]
        } else {
            &[
                "ヒラキ\u{3099}ノ角コ\u{3099}シック W3.ttc",
                "ヒラギノ角ゴシック W3.ttc",
                "Hiragino Sans GB.ttc",
                "NotoSansCJK-Regular.ttc",
                "Arial Unicode.ttf",
            ]
        };
        let ps_targets: &[&str] = if style.bold {
            &["HiraginoSans-W6", "HiraKakuProN-W6"]
        } else {
            &["HiraginoSans-W3", "HiraKakuProN-W3"]
        };
        return load_first_available(files, ps_targets, style);
    }

    // Chinese Serif / Song / Ming / Kai
    let is_cjk_serif = contains_any(
        norm_full,
        &[
            "songti",
            "stsong",
            "simsun",
            "nsimsun",
            "fangsong",
            "stfangsong",
            "kaiti",
            "stkaiti",
            "mingliu",
            "pmingliu",
            "dfkai",
            "msung",
            "lisong",
        ],
    ) || contains_any(
        raw_name,
        &[
            "宋体", "宋體", "仿宋", "楷体", "楷體", "細明", "明體", "標楷",
        ],
    );
    if is_cjk_serif {
        return load_first_available(
            &[
                "Songti.ttc",
                "Hiragino Sans GB.ttc",
                "STHeiti Light.ttc",
                "STHeiti Medium.ttc",
                "Arial Unicode.ttf",
                "NotoSerifCJK-Regular.ttc",
                "NotoSansCJK-Regular.ttc",
            ],
            &[],
            style,
        );
    }

    // Chinese Sans / Heiti / PingFang / Hiragino Sans GB / generic CJK sans
    let is_cjk_sans = contains_any(
        norm_full,
        &[
            "hiraginosansgb",
            "pingfang",
            "stheiti",
            "heiti",
            "simhei",
            "microsoftyahei",
            "msyahei",
            "yahei",
            "mhei",
            "lihei",
            "notosanscjk",
            "notosanssc",
            "notosanstc",
            "sourcehansans",
        ],
    ) || contains_any(raw_name, &["黑体", "黑體", "雅黑", "苹方", "蘋方"]);
    if is_cjk_sans {
        let files: &[&str] = if norm_full.contains("stheiti") || norm_full.contains("heiti") {
            if style.bold {
                &[
                    "STHeiti Medium.ttc",
                    "STHeiti Light.ttc",
                    "Hiragino Sans GB.ttc",
                    "PingFang.ttc",
                    "Arial Unicode.ttf",
                ]
            } else {
                &[
                    "STHeiti Light.ttc",
                    "STHeiti Medium.ttc",
                    "Hiragino Sans GB.ttc",
                    "PingFang.ttc",
                    "Arial Unicode.ttf",
                ]
            }
        } else if norm_full.contains("pingfang") {
            &[
                "PingFang.ttc",
                "Hiragino Sans GB.ttc",
                "STHeiti Light.ttc",
                "STHeiti Medium.ttc",
                "Arial Unicode.ttf",
            ]
        } else {
            &[
                "Hiragino Sans GB.ttc",
                "PingFang.ttc",
                "STHeiti Light.ttc",
                "STHeiti Medium.ttc",
                "Arial Unicode.ttf",
                "NotoSansCJK-Regular.ttc",
                "DroidSansFallbackFull.ttf",
            ]
        };
        return load_first_available(files, &[], style);
    }

    // Legacy non-UTF-8 CJK PDF font names (e.g. raw GBK/Big5/Shift-JIS multi-byte bytes on
    // symbolic/CID fonts decoded lossily to multiple `\u{FFFD}`) or unrecognized UTF-8 CJK
    // ideographic font names: resolve to a broad-coverage system CJK face.
    // Requiring `is_symbolic` and at least two replacement characters prevents single-byte
    // Latin-1 accented Western font names (e.g. `/Frutiger-Rom#E1n`) from triggering CJK fallback.
    let fffd_count = raw_name.chars().filter(|&c| c == '\u{FFFD}').count();
    let has_cjk_or_legacy_bytes = (is_symbolic && fffd_count >= 2)
        || raw_name.chars().any(|c| {
            ('\u{3040}'..='\u{30FF}').contains(&c)
                || ('\u{3400}'..='\u{9FFF}').contains(&c)
                || ('\u{AC00}'..='\u{D7AF}').contains(&c)
        });
    if has_cjk_or_legacy_bytes {
        let prefer_sans = (flags & FLAG_SERIF) == 0 || style.bold;
        let files: &[&str] = if prefer_sans {
            if style.bold {
                &[
                    "STHeiti Medium.ttc",
                    "Hiragino Sans GB.ttc",
                    "STHeiti Light.ttc",
                    "Songti.ttc",
                    "Arial Unicode.ttf",
                    "NotoSansCJK-Regular.ttc",
                ]
            } else {
                &[
                    "STHeiti Light.ttc",
                    "Hiragino Sans GB.ttc",
                    "STHeiti Medium.ttc",
                    "Songti.ttc",
                    "Arial Unicode.ttf",
                    "NotoSansCJK-Regular.ttc",
                ]
            }
        } else {
            &[
                "Songti.ttc",
                "STHeiti Light.ttc",
                "Hiragino Sans GB.ttc",
                "Arial Unicode.ttf",
                "NotoSerifCJK-Regular.ttc",
                "NotoSansCJK-Regular.ttc",
            ]
        };
        return load_first_available(files, &[], style);
    }

    None
}

fn load_first_available(
    filenames: &[&str],
    preferred_ps_names: &[&str],
    style: RequestedStyle,
) -> Option<Arc<EmbeddedFont>> {
    // Pass 1: fast direct probe in standard top-level font directories; if a candidate exists
    // on disk but fails to parse, continue trying subsequent candidates.
    let direct_dirs: Vec<&Path> = DIRECT_FONT_DIRS.iter().map(Path::new).collect();
    let mut tried_paths = Vec::new();
    if let Some(font) = load_first_available_in_dirs(
        &direct_dirs,
        filenames,
        preferred_ps_names,
        style,
        &mut tried_paths,
    ) {
        return Some(font);
    }

    // Pass 2: fallback to full indexed font tree (nested Linux dirs / case differences).
    let idx = font_index();
    for &cand in filenames {
        let key = cand.to_ascii_lowercase();
        if let Some(path) = idx.by_filename.get(&key)
            && !tried_paths.iter().any(|p| p == path)
            && let Some(font) = load_font_face(path, preferred_ps_names, style)
        {
            return Some(font);
        }
    }
    None
}

fn load_font_face(
    path: &Path,
    preferred_ps_names: &[&str],
    style: RequestedStyle,
) -> Option<Arc<EmbeddedFont>> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let is_ttc = ext.eq_ignore_ascii_case("ttc");
    let is_sfnt = is_ttc || ext.eq_ignore_ascii_case("ttf") || ext.eq_ignore_ascii_case("otf");

    let mut opened_file: Option<(fs::File, u64)> = None;
    let face_index = if is_ttc {
        select_ttc_face_index(path, preferred_ps_names, style, &mut opened_file)
    } else {
        0usize
    };

    let key = (path.to_path_buf(), face_index);
    if let Ok(guard) = face_cache().lock()
        && let Some(cached) = guard.get(&key)
    {
        return cached.clone();
    }

    let parsed = if is_sfnt {
        let file_and_len = if let Some(pair) = opened_file {
            Some(pair)
        } else {
            fs::File::open(path).ok().and_then(|f| {
                let len = f.metadata().ok()?.len();
                (len > 0 && len <= MAX_SYSTEM_FONT_FILE_BYTES).then_some((f, len))
            })
        };
        file_and_len.and_then(|(mut file, file_len)| {
            TrueTypeFont::parse_ttc_face_from_file(&mut file, file_len, face_index)
                .ok()
                .map(|tt| Arc::new(EmbeddedFont::TrueType(tt)))
        })
    } else {
        fs::read(path)
            .ok()
            .and_then(|bytes| EmbeddedFont::parse(&bytes).ok().map(Arc::new))
    };

    if let Ok(mut guard) = face_cache().lock() {
        guard.insert(key, parsed.clone());
    }
    parsed
}

fn select_ttc_face_index(
    path: &Path,
    preferred_ps_names: &[&str],
    style: RequestedStyle,
    opened_file: &mut Option<(fs::File, u64)>,
) -> usize {
    let faces: Vec<FontNames> = {
        if let Ok(guard) = ttc_names_cache().lock()
            && let Some(cached) = guard.get(path)
        {
            cached.clone()
        } else {
            let names = fs::File::open(path)
                .ok()
                .and_then(|mut f| {
                    let len = f.metadata().ok()?.len();
                    if len == 0 || len > MAX_SYSTEM_FONT_FILE_BYTES {
                        return None;
                    }
                    let n = TrueTypeFont::read_ttc_face_names_from_file(&mut f, len);
                    *opened_file = Some((f, len));
                    Some(n)
                })
                .unwrap_or_default();
            if let Ok(mut guard) = ttc_names_cache().lock() {
                guard.insert(path.to_path_buf(), names.clone());
            }
            names
        }
    };

    if faces.len() <= 1 {
        return 0;
    }

    // 1. Exact PostScript name or full name match against `preferred_ps_names`
    let norm_prefs: Vec<String> = preferred_ps_names
        .iter()
        .map(|s| normalize_key(s))
        .filter(|s| !s.is_empty())
        .collect();
    if !norm_prefs.is_empty() {
        for (i, f) in faces.iter().enumerate() {
            if let Some(ref ps) = f.postscript_name {
                let n = normalize_key(ps);
                if norm_prefs.iter().any(|p| p == &n) {
                    return i;
                }
            }
            if let Some(ref full) = f.full_name {
                let n = normalize_key(full);
                if norm_prefs.iter().any(|p| p == &n) {
                    return i;
                }
            }
        }
    }

    // 2. Style-based scoring across TTC faces (Bold / Italic / Regular, avoiding Light/Condensed)
    let mut best_idx = 0usize;
    let mut best_score = i32::MIN;
    for (i, f) in faces.iter().enumerate() {
        let sub = f.subfamily.as_deref().unwrap_or("");
        let ps = f.postscript_name.as_deref().unwrap_or("");
        let combined = format!("{sub} {ps}").to_ascii_lowercase();

        let face_bold = contains_any(
            &combined,
            &[
                "bold", "heavy", "black", "demi", "semibold", "w6", "w7", "w8",
            ],
        );
        let face_italic = contains_any(&combined, &["italic", "oblique", "slanted", "inclined"]);
        let face_light = contains_any(
            &combined,
            &["light", "thin", "ultralight", "extralight", "hairline"],
        );
        let face_narrow = contains_any(&combined, &["condensed", "narrow", "compressed"]);
        let face_regular =
            contains_any(&combined, &["regular", "roman", "book", "plain", "normal"]);

        let mut score = 0i32;
        score += if face_bold == style.bold { 40 } else { -30 };
        score += if face_italic == style.italic { 40 } else { -30 };
        if !style.bold && !style.italic && face_regular {
            score += 15;
        }
        if face_light {
            score -= 20;
        }
        if face_narrow != style.narrow {
            score -= 15;
        }
        if score > best_score {
            best_score = score;
            best_idx = i;
        }
    }
    best_idx
}

/// Strips a 6-uppercase-letter PDF subset prefix (`ABCDEF+FontName` -> `FontName`).
fn strip_subset_prefix(name: &str) -> &str {
    if let Some((prefix, rest)) = name.split_once('+')
        && prefix.len() == 6
        && prefix.bytes().all(|b| b.is_ascii_uppercase())
        && !rest.is_empty()
    {
        return rest;
    }
    name
}

/// Splits a font name into lowercase tokens along punctuation delimiters (`-`, `_`, `,`, space,
/// `.`, `/`, `+`, `(`, `)`) and CamelCase/acronym boundaries (`CapitalSans` -> `["capital", "sans"]`,
/// `Arial-BoldMT` -> `["arial", "bold", "mt"]`).
fn tokenize_font_name(name: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = name.chars().collect();
    let mut cur = String::new();

    for i in 0..chars.len() {
        let ch = chars[i];
        if matches!(
            ch,
            '-' | '_' | ',' | ' ' | '\t' | '.' | '/' | '+' | '(' | ')'
        ) {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if !cur.is_empty() && ch.is_ascii_uppercase() {
            let prev = chars[i - 1];
            let next_is_lower = chars.get(i + 1).is_some_and(|c| c.is_ascii_lowercase());
            // Split on `lower -> Upper`, `digit -> Upper`, or acronym end `UPPER -> Upper + lower`.
            if prev.is_ascii_lowercase()
                || prev.is_ascii_digit()
                || (prev.is_ascii_uppercase() && next_is_lower)
            {
                tokens.push(std::mem::take(&mut cur));
            }
        }
        cur.push(ch.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn detect_style(name: &str, flags: u32) -> RequestedStyle {
    let tokens = tokenize_font_name(name);

    let mut bold = (flags & FLAG_FORCE_BOLD) != 0;
    let mut italic = (flags & FLAG_ITALIC) != 0;
    let mut narrow = false;
    let mut black = false;

    for (idx, tok) in tokens.iter().enumerate() {
        match tok.as_str() {
            "bold" | "heavy" | "demi" | "demibold" | "semibold" | "extrabold" | "ultrabold"
            | "boldmt" | "boldps" | "boldpsmt" => {
                bold = true;
            }
            "black" => {
                bold = true;
                black = true;
            }
            "blackitalic" | "blackoblique" => {
                bold = true;
                black = true;
                italic = true;
            }
            "italic" | "oblique" | "slanted" | "inclined" | "ital" | "italicmt" | "obliquemt"
            | "italicps" | "italicpsmt" => {
                italic = true;
            }
            "bolditalic" | "boldoblique" | "bolditalicmt" | "boldobliquemt" | "semibolditalic"
            | "demibolditalic" | "extrabolditalic" | "heavyitalic" => {
                bold = true;
                italic = true;
            }
            "narrow" | "condensed" | "compressed" | "cond" => {
                narrow = true;
            }
            "narrowbold" | "condensedbold" => {
                narrow = true;
                bold = true;
            }
            "narrowitalic" | "condenseditalic" => {
                narrow = true;
                italic = true;
            }
            "narrowbolditalic" | "condensedbolditalic" => {
                narrow = true;
                bold = true;
                italic = true;
            }
            // Short PostScript/style abbreviations are only matched after a family token (`idx > 0`).
            "b" | "bd" if idx > 0 => {
                bold = true;
            }
            "it" if idx > 0 => {
                italic = true;
            }
            "bi" | "bo" | "bdit" | "bdob" if idx > 0 => {
                bold = true;
                italic = true;
            }
            _ => {}
        }
    }

    RequestedStyle {
        bold,
        italic,
        narrow,
        black,
    }
}

fn normalize_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn strip_style_tokens(norm: &str) -> String {
    let mut s = norm.to_string();
    // Repeatedly strip trailing style/encoding qualifiers like `mt`, `ps`, `bold`, `italic`, etc.
    const SUFFIXES: &[&str] = &[
        "boldoblique",
        "bolditalic",
        "semibold",
        "demibold",
        "extrabold",
        "ultrabold",
        "regular",
        "oblique",
        "italic",
        "slanted",
        "roman",
        "medium",
        "light",
        "heavy",
        "black",
        "narrow",
        "condensed",
        "bold",
        "book",
        "plain",
        "normal",
        "psmt",
        "mt",
    ];
    loop {
        let mut changed = false;
        for &suf in SUFFIXES {
            if s.len() > suf.len() + 2 && s.ends_with(suf) {
                s.truncate(s.len() - suf.len());
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
    s
}

fn classify_style_suffix(rest: &str) -> (bool, bool, bool, bool) {
    let mut rem = rest;
    let mut has_bold = false;
    let mut has_italic = false;
    let mut has_narrow_or_black = false;
    const TOKENS: &[(&str, bool, bool, bool)] = &[
        ("bolditalic", true, true, false),
        ("boldoblique", true, true, false),
        ("semibold", true, false, false),
        ("demibold", true, false, false),
        ("regular", false, false, false),
        ("oblique", false, true, false),
        ("italic", false, true, false),
        ("roman", false, false, false),
        ("medium", false, false, false),
        ("light", false, false, false),
        ("bold", true, false, false),
        ("black", true, false, true),
        ("narrow", false, false, true),
        ("condensed", false, false, true),
        ("rounded", false, false, true),
        ("mt", false, false, false),
        ("ps", false, false, false),
        ("std", false, false, false),
    ];
    while !rem.is_empty() {
        let mut matched = false;
        for &(tok, b, it, nb) in TOKENS {
            if let Some(after) = rem.strip_prefix(tok) {
                rem = after;
                has_bold |= b;
                has_italic |= it;
                has_narrow_or_black |= nb;
                matched = true;
                break;
            }
        }
        if !matched {
            return (false, has_bold, has_italic, has_narrow_or_black);
        }
    }
    (true, has_bold, has_italic, has_narrow_or_black)
}

#[inline]
fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Budget;

    #[test]
    fn strip_subset_prefix_handles_pdf_tags() {
        assert_eq!(
            strip_subset_prefix("ABCDEF+Helvetica-Bold"),
            "Helvetica-Bold"
        );
        assert_eq!(strip_subset_prefix("abc123+Helvetica"), "abc123+Helvetica");
        assert_eq!(strip_subset_prefix("Times-Roman"), "Times-Roman");
    }

    #[test]
    fn resolves_standard_14_and_aliases_with_distinct_ttc_faces_and_caching() {
        // Only assert OS font presence if at least one standard font directory exists.
        if !Path::new("/System/Library/Fonts").exists() && !Path::new("/usr/share/fonts").exists() {
            return;
        }

        let budget = Budget::default();
        let std14 = [
            "Helvetica",
            "Helvetica-Bold",
            "Helvetica-Oblique",
            "Helvetica-BoldOblique",
            "Times-Roman",
            "Times-Bold",
            "Times-Italic",
            "Times-BoldItalic",
            "Courier",
            "Courier-Bold",
            "Courier-Oblique",
            "Courier-BoldOblique",
            "Symbol",
            "ZapfDingbats",
        ];

        for name in std14 {
            let font = resolve_system_font(name, name == "Symbol" || name == "ZapfDingbats", 0)
                .unwrap_or_else(|| panic!("expected system font for Standard 14 `{name}`"));
            assert!(font.num_glyphs() > 0, "empty glyph count for `{name}`");

            // Cache hit must return the exact same Arc allocation (parsed at most once).
            let cached =
                resolve_system_font(name, name == "Symbol" || name == "ZapfDingbats", 0).unwrap();
            assert!(Arc::ptr_eq(&font, &cached), "cache miss for `{name}`");
        }

        // Verify distinct TTC faces for Helvetica Regular vs Bold vs Oblique on macOS:
        if Path::new("/System/Library/Fonts/Helvetica.ttc").exists() {
            let h_reg = resolve_system_font("Helvetica", false, 0).unwrap();
            let h_bold = resolve_system_font("Helvetica-Bold", false, 0).unwrap();
            let h_obl = resolve_system_font("Helvetica-Oblique", false, 0).unwrap();
            let h_bo = resolve_system_font("Helvetica-BoldOblique", false, 0).unwrap();

            assert!(!Arc::ptr_eq(&h_reg, &h_bold));
            assert!(!Arc::ptr_eq(&h_reg, &h_obl));
            assert!(!Arc::ptr_eq(&h_reg, &h_bo));

            if let EmbeddedFont::TrueType(tt) = h_bold.as_ref() {
                assert_eq!(tt.postscript_name(), Some("Helvetica-Bold"));
            }
            if let EmbeddedFont::TrueType(tt) = h_obl.as_ref() {
                assert_eq!(tt.postscript_name(), Some("Helvetica-Oblique"));
            }

            // Subset prefix alias resolves to the exact same cached Arc!
            let h_bold_sub = resolve_system_font("BCDEEE+Helvetica-Bold", false, 0).unwrap();
            assert!(Arc::ptr_eq(&h_bold, &h_bold_sub));

            // Outline extraction works cleanly on resolved real OS font.
            let gid_a = h_reg.glyph_id_for_unicode('A').expect("missing 'A' glyph");
            let outline = h_reg.glyph_outline(gid_a, &budget).unwrap();
            assert!(!outline.path.is_empty());
            assert!(outline.advance_width > 0.0);
        }
    }

    #[test]
    fn resolves_aliases_named_desktop_fonts_and_cjk_on_macos() {
        if !Path::new("/System/Library/Fonts").exists() {
            return;
        }

        let budget = Budget::default();
        let named_cases = [
            "Arial",
            "ArialMT",
            "Arial-BoldMT",
            "Arial-ItalicMT",
            "Arial,BoldItalic",
            "ArialNarrow",
            "TimesNewRomanPSMT",
            "CourierNewPSMT",
            "Georgia",
            "Verdana",
            "Tahoma",
            "TrebuchetMS",
            "ComicSansMS",
            "Impact",
        ];
        for name in named_cases {
            let font = resolve_system_font(name, false, 0)
                .unwrap_or_else(|| panic!("expected macOS system font for `{name}`"));
            let gid = font.glyph_id_for_unicode('A').expect("missing 'A'");
            let outline = font.glyph_outline(gid, &budget).unwrap();
            assert!(!outline.path.is_empty(), "empty outline for `{name}`");
        }

        // Non-embedded CJK fonts (often marked symbolic in PDFs!)
        for cjk in [
            "Hiragino Sans",
            "STHeiti",
            "Songti",
            "SimSun",
            "MS-Gothic",
            "Batang",
            "PingFang SC",
        ] {
            let font = resolve_system_font(cjk, true, FLAG_SYMBOLIC)
                .unwrap_or_else(|| panic!("expected macOS CJK system font for `{cjk}`"));
            assert!(
                font.num_glyphs() > 1000,
                "unexpectedly small CJK font `{cjk}`"
            );
            let gid_han = font.glyph_id_for_unicode('中');
            assert!(gid_han.is_some(), "expected '中' glyph in CJK font `{cjk}`");
            if let Some(g) = gid_han {
                let outline = font.glyph_outline(g, &budget).unwrap();
                assert!(!outline.path.is_empty(), "empty '中' outline in `{cjk}`");
            }
        }

        // Verify Times & Courier TTC face selection and Symbol/ZapfDingbats outline extraction
        let t_reg = resolve_system_font("Times-Roman", false, 0).unwrap();
        let t_bold = resolve_system_font("Times-Bold", false, 0).unwrap();
        let t_ital = resolve_system_font("Times-Italic", false, 0).unwrap();
        let t_bi = resolve_system_font("Times-BoldItalic", false, 0).unwrap();
        assert!(!Arc::ptr_eq(&t_reg, &t_bold));
        assert!(!Arc::ptr_eq(&t_reg, &t_ital));
        assert!(!Arc::ptr_eq(&t_reg, &t_bi));

        let c_reg = resolve_system_font("Courier", false, 0).unwrap();
        let c_bold = resolve_system_font("Courier-Bold", false, 0).unwrap();
        let c_obl = resolve_system_font("Courier-Oblique", false, 0).unwrap();
        let c_bo = resolve_system_font("Courier-BoldOblique", false, 0).unwrap();
        assert!(!Arc::ptr_eq(&c_reg, &c_bold));
        assert!(!Arc::ptr_eq(&c_reg, &c_obl));
        assert!(!Arc::ptr_eq(&c_reg, &c_bo));

        let sym = resolve_system_font("Symbol", true, FLAG_SYMBOLIC).unwrap();
        let sym_enc = crate::Encoding::from_base(crate::StandardEncodingKind::Symbol);
        let alpha_gid = sym
            .glyph_id_for_code(b'a', Some(&sym_enc))
            .expect("missing alpha in Symbol");
        assert!(
            !sym.glyph_outline(alpha_gid, &budget)
                .unwrap()
                .path
                .is_empty()
        );

        let zd = resolve_system_font("ZapfDingbats", true, FLAG_SYMBOLIC).unwrap();
        let zd_enc = crate::Encoding::from_base(crate::StandardEncodingKind::ZapfDingbats);
        let scissors_gid = zd
            .glyph_id_for_code(0x22, Some(&zd_enc))
            .expect("missing scissors (0x22) in ZapfDingbats");
        assert!(
            !zd.glyph_outline(scissors_gid, &budget)
                .unwrap()
                .path
                .is_empty()
        );

        // Non-embedded Japanese CID fonts resolve to native Adobe-Japan1 Hiragino on macOS.
        let ryumin = resolve_system_font("Ryumin-Light", true, FLAG_SYMBOLIC)
            .expect("expected system font for Ryumin-Light");
        let gothic = resolve_system_font("GothicBBB-Medium", true, FLAG_SYMBOLIC)
            .expect("expected system font for GothicBBB-Medium");
        if Path::new("/System/Library/Fonts/ヒラキ\u{3099}ノ明朝 ProN.ttc").exists() {
            assert_eq!(ryumin.cid_ordering(), Some("Japan1"));
            let gid_a = ryumin
                .glyph_id_for_cid(843)
                .expect("expected CID 843 ('あ') in Hiragino Mincho ProN");
            assert!(
                !ryumin
                    .glyph_outline(gid_a, &budget)
                    .unwrap()
                    .path
                    .is_empty()
            );
        }
        if Path::new("/System/Library/Fonts/ヒラキ\u{3099}ノ角コ\u{3099}シック W3.ttc").exists()
        {
            assert_eq!(gothic.cid_ordering(), Some("Japan1"));
            let gid_a = gothic
                .glyph_id_for_cid(843)
                .expect("expected CID 843 ('あ') in Hiragino Sans W3");
            assert!(
                !gothic
                    .glyph_outline(gid_a, &budget)
                    .unwrap()
                    .path
                    .is_empty()
            );
        }

        // Unknown symbolic font returns None cleanly.
        assert!(resolve_system_font("CompletelyUnknownSymbolXYZ", true, FLAG_SYMBOLIC).is_none());
        assert!(resolve_system_font("", false, 0).is_none());

        // Legacy raw-byte CJK font names decoded lossily to `\u{FFFD}` (e.g. GBK 黑体)
        // and UTF-8 CJK font names resolve to a real CJK system font.
        for legacy in [
            "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD},Bold",
            "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}",
            "黑体",
            "宋体",
        ] {
            let font = resolve_system_font(legacy, true, FLAG_SYMBOLIC)
                .unwrap_or_else(|| panic!("expected CJK system font for `{legacy}`"));
            assert!(
                font.glyph_id_for_unicode('我').is_some(),
                "expected '我' glyph for `{legacy}`"
            );
        }
    }

    #[test]
    fn detect_style_uses_token_boundaries_not_substrings() {
        // Must NOT trigger false italic ("ital" inside Digital/Capital) or false bold ("-b" inside -Book).
        for regular in [
            "Digital-Regular",
            "CapitalSans",
            "Frutiger-Book",
            "Gotham-Book",
            "BlackadderITC",
        ] {
            let st = detect_style(regular, 0);
            assert!(!st.bold, "`{regular}` falsely detected as bold");
            assert!(!st.italic, "`{regular}` falsely detected as italic");
            assert!(!st.black, "`{regular}` falsely detected as black");
        }

        // Genuine style tokens (hyphen, comma, CamelCase, and short post-family suffixes) still match.
        let s = detect_style("Arial-BoldMT", 0);
        assert!(s.bold && !s.italic);

        let s = detect_style("Arial-ItalicMT", 0);
        assert!(!s.bold && s.italic);

        let s = detect_style("Arial,BoldItalic", 0);
        assert!(s.bold && s.italic);

        let s = detect_style("Helvetica-B", 0);
        assert!(s.bold && !s.italic);

        let s = detect_style("Helvetica-Bd", 0);
        assert!(s.bold && !s.italic);

        let s = detect_style("Helvetica-It", 0);
        assert!(!s.bold && s.italic);

        let s = detect_style("Helvetica-BI", 0);
        assert!(s.bold && s.italic);

        let s = detect_style("NimbusRomNo9L-MediItal", 0);
        assert!(!s.bold && s.italic);

        let s = detect_style("ArialNarrow", 0);
        assert!(s.narrow && !s.bold && !s.italic);

        let s = detect_style("ArialBlack", 0);
        assert!(s.bold && s.black && !s.italic);
    }

    #[test]
    fn load_first_available_skips_unparseable_candidate_and_uses_next() {
        let valid_src = Path::new("/System/Library/Fonts/Supplemental/Arial.ttf");
        let valid_src = if valid_src.exists() {
            valid_src
        } else if Path::new("/System/Library/Fonts/Helvetica.ttc").exists() {
            Path::new("/System/Library/Fonts/Helvetica.ttc")
        } else {
            return;
        };

        let tmp =
            std::env::temp_dir().join(format!("nova_font_fallback_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let corrupt_path = tmp.join("CorruptFirst.ttf");
        fs::write(&corrupt_path, b"not a valid sfnt font file at all").unwrap();

        let ext = valid_src.extension().unwrap().to_str().unwrap();
        let good_name = format!("GoodSecond.{ext}");
        let good_path = tmp.join(&good_name);
        fs::copy(valid_src, &good_path).unwrap();

        let mut tried = Vec::new();
        let style = RequestedStyle {
            bold: false,
            italic: false,
            narrow: false,
            black: false,
        };
        let loaded = load_first_available_in_dirs(
            &[tmp.as_path()],
            &["CorruptFirst.ttf", &good_name],
            &[],
            style,
            &mut tried,
        );
        let _ = fs::remove_dir_all(&tmp);

        assert!(
            loaded.is_some(),
            "expected fallback to GoodSecond when CorruptFirst fails to parse"
        );
        assert_eq!(tried.len(), 1);
    }
}
