//! Fonts (ISO 32000-1 §9.5 to §9.9): from the bytes of a string to glyph outlines and widths.
//!
//! Every font other than Type 3 ends up as an [`OutlineFont`], which draws with the embedded font
//! program or, without a usable one, with the substitution glyphs of `nova-font`.

use crate::dots::{GlyphSource, Placed, PlacedGlyphs};
use crate::interpreter::is_fatal;
use crate::raster::{IRect, Winding, orient_polygons, rasterize_mask};
use crate::resources::{ResourceLoader, Resources, WeightedCache};
use crate::stamp;
use nova_core::path::{FillRule, Path};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_font::{
    CMap, CffFont, EmbeddedFont, Encoding, StandardEncodingKind, SystemFontQuery, TrueTypeFont,
    Type1Font, decode_pdf_font_name, fallback_advance_width, fallback_glyph_outline,
    glyph_name_to_char, resolve_system_font_with_query,
};
use nova_parse::{Lexer, ObjRef, PdfDict, PdfObj, Token};
use std::cell::{Ref, RefCell, RefMut};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

/// Bytes of decoded glyph procedures that each Type 3 font keeps.
const PROCEDURE_CACHE_BYTES: usize = 64 << 20;
/// Nesting limit of `/UseCMap`.
const MAX_CMAP_DEPTH: usize = 64;

fn bad(message: &str) -> NovaError {
    NovaError::Font(message.into())
}

fn text_of(name: &[u8]) -> String {
    String::from_utf8_lossy(name).into_owned()
}

/// Added to a character to get the [`Glyph::id`] of one that is not in the collection of its font.
const NOT_IN_COLLECTION: u32 = 1 << 31;

/// A glyph selected by a string.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Glyph {
    /// Character code in simple fonts and CID in composite ones, or see [`NOT_IN_COLLECTION`].
    pub(crate) id: u32,
    code: (u32, u8),
    /// Displacement in text space for a font size of 1: horizontal, or vertical in vertical mode.
    pub(crate) advance: f64,
    /// Position of the vertical origin relative to the horizontal one.
    pub(crate) origin: Point,
    /// Single-byte code 32, the only one that word spacing applies to (§9.3.3).
    pub(crate) is_space: bool,
}

impl Glyph {
    /// The one for a code of a simple font.
    #[inline]
    fn simple(code: u8, advance: f64) -> Self {
        Self {
            id: u32::from(code),
            code: (u32::from(code), 1),
            advance,
            origin: Point::new(0.0, 0.0),
            is_space: code == b' ',
        }
    }
}

pub(crate) enum Font {
    Type3(Box<Type3Font>),
    Outline(Box<OutlineFont>),
}

impl Font {
    pub(crate) fn load(loader: &ResourceLoader<'_>, obj: &PdfObj) -> NovaResult<Self> {
        let object = loader.doc.resolve(obj)?;
        let dict = object
            .as_dict()
            .ok_or_else(|| bad("font is not a dictionary"))?;
        Ok(match OutlineFont::load(loader, dict)? {
            Some(font) => Self::Outline(Box::new(font)),
            None => Self::Type3(Box::new(Type3Font::load(loader, dict)?)),
        })
    }

    pub(crate) fn is_vertical(&self) -> bool {
        matches!(self, Self::Outline(f) if f.is_vertical())
    }

    /// Glyph outlines kept in memory.
    pub(crate) fn known_glyphs(&self) -> usize {
        match self {
            Self::Type3(_) => 0,
            Self::Outline(f) => f.outlines.borrow().count,
        }
    }

    /// The same font for other threads, if it is possible.
    pub(crate) fn share(&self, budget: &Budget) -> Option<Arc<SharedFont>> {
        match self {
            Self::Outline(font) => font.share(budget).map(Arc::new),
            Self::Type3(_) => None,
        }
    }

    /// Cut only at a character boundary. A composite code may need up to
    /// four bytes, including bytes beyond the nominal end of this chunk.
    pub(crate) fn chunk_len(&self, bytes: &[u8]) -> usize {
        const CHUNK: usize = 16 * 1024;
        if bytes.len() <= CHUNK {
            return bytes.len();
        }
        if let Self::Outline(font) = self
            && let Codes::Composite(c) = &font.codes
        {
            let mut end = 0;
            while end < CHUNK {
                let Some((_, n)) = c.cmap.next_code(&bytes[end..]) else {
                    return bytes.len();
                };
                end += usize::from(n.max(1));
            }
            return end.min(bytes.len());
        }
        CHUNK
    }

    /// Glyphs shown by a string.
    pub(crate) fn decode(&self, bytes: &[u8], out: &mut Vec<Glyph>) {
        let glyph = Glyph::simple;
        match self {
            Self::Type3(f) => {
                out.extend(bytes.iter().map(|b| glyph(*b, f.widths[usize::from(*b)])));
            }
            Self::Outline(f) => match &f.codes {
                Codes::Simple(chars) => {
                    out.extend(
                        bytes
                            .iter()
                            .map(|b| glyph(*b, chars[usize::from(*b)].width)),
                    );
                }
                Codes::Composite(c) => {
                    let embedded = f.program.as_deref().filter(|_| !f.substituted);
                    c.decode(bytes, out, embedded);
                }
            },
        }
    }
}

/// Differences of an `/Encoding` dictionary, applied over `encoding`.
fn read_differences(
    loader: &ResourceLoader<'_>,
    dict: &PdfDict,
    encoding: &mut Encoding,
) -> NovaResult<()> {
    let differences = loader.doc.dict_get(dict, "Differences")?;
    let mut code = 0i64;
    for item in differences.as_array().unwrap_or_default() {
        match loader.doc.resolve(item)? {
            PdfObj::Name(name) => {
                if let Ok(code) = u8::try_from(code) {
                    encoding.set_difference(code, text_of(&name));
                }
                code = code.saturating_add(1);
            }
            other => code = other.as_i64().unwrap_or(code),
        }
    }
    Ok(())
}

fn standard_encoding(name: &PdfObj) -> Option<StandardEncodingKind> {
    StandardEncodingKind::from_pdf_name(&text_of(name.as_name()?))
}

/// `/Widths` by code. The ones outside `/FirstChar` to `/LastChar` and those that are not numbers
/// are `None`, and so is everything without `/Widths`.
fn read_widths(
    loader: &ResourceLoader<'_>,
    dict: &PdfDict,
) -> NovaResult<Option<Vec<Option<f64>>>> {
    let widths = loader.doc.dict_get(dict, "Widths")?;
    let Some(items) = widths.as_array() else {
        return Ok(None);
    };
    let first = loader.integer(dict, "FirstChar").unwrap_or(0);
    let mut table = vec![None; 256];
    for (code, item) in (first..256).zip(items) {
        if let Ok(code) = usize::try_from(code) {
            table[code] = loader.doc.resolve(item)?.as_f64();
        }
    }
    Ok(Some(table))
}

// ---- Type 3 ---------------------------------------------------------------------------------------

/// Bounds and paint-count analysis of a Type 3 glyph procedure in glyph space.
#[derive(Clone, Copy)]
pub(crate) struct Type3GlyphBounds {
    /// Bounding box in glyph space, if known (and non-empty).
    pub(crate) rect: Option<Rect>,
    /// True when `rect` was derived directly from the procedure's painted paths
    /// (tight, rather than a potentially oversized `/FontBBox`).
    pub(crate) exact: bool,
    /// True when the procedure executes at most one painting operator, so its
    /// marks cannot self-overlap inside a knockout group.
    pub(crate) single_paint: bool,
}

/// Font whose glyphs are content streams (§9.6.5).
pub(crate) struct Type3Font {
    /// Glyph space to text space.
    pub(crate) matrix: Matrix,
    /// Without its own resources, the glyphs use those of the content that shows them.
    pub(crate) resources: Option<Rc<Resources>>,
    /// `/FontBBox`, if it has some area.
    bbox: Option<Rect>,
    procedures: HashMap<u8, PdfObj>,
    widths: Vec<f64>,
    decoded: RefCell<WeightedCache<u8, Rc<Vec<u8>>>>,
    bounds_cache: RefCell<HashMap<u8, Type3GlyphBounds>>,
}

/// Rectangle given by two corners, if it has some area.
fn some_box(corners: &[f64]) -> Option<Rect> {
    let &[x0, y0, x1, y1] = corners else {
        return None;
    };
    let r = Rect {
        x0: x0.min(x1),
        y0: y0.min(y1),
        x1: x0.max(x1),
        y1: y0.max(y1),
    };
    (r.x1 > r.x0 && r.y1 > r.y0).then_some(r)
}

/// Scans a Type 3 glyph procedure to derive a tight painted bounding box and paint count for
/// simple fill-only procedures. Falls back to `d1` or `font_bbox` for complex procedures.
fn analyze_type3_procedure(content: &[u8], font_bbox: Option<Rect>) -> Type3GlyphBounds {
    const MAX_ANALYZED_TOKENS: usize = 4_096;
    #[derive(Clone, Copy)]
    enum Arg {
        Num(f64),
        Other,
    }
    let include = |acc: &mut Option<Rect>, p: Point| -> bool {
        if !p.x.is_finite() || !p.y.is_finite() {
            return false;
        }
        *acc = Some(match *acc {
            None => Rect {
                x0: p.x,
                y0: p.y,
                x1: p.x,
                y1: p.y,
            },
            Some(r) => Rect {
                x0: r.x0.min(p.x),
                y0: r.y0.min(p.y),
                x1: r.x1.max(p.x),
                y1: r.y1.max(p.y),
            },
        });
        true
    };
    let union = |acc: &mut Option<Rect>, other: Option<Rect>| -> bool {
        if let Some(o) = other {
            include(acc, Point::new(o.x0, o.y0)) && include(acc, Point::new(o.x1, o.y1))
        } else {
            true
        }
    };

    let mut d1_box: Option<Rect> = None;
    let mut exact = true;
    let mut paint_count = 0usize;
    let mut painted: Option<Rect> = None;
    let mut cur_path: Option<Rect> = None;
    let mut ctm = Matrix::IDENTITY;
    let mut stack: Vec<Matrix> = Vec::new();
    let mut args: Vec<Arg> = Vec::with_capacity(8);
    let mut bracket_depth = 0usize;
    let mut tokens = 0usize;
    let mut lexer = Lexer::new(content);

    let push_arg = |args: &mut Vec<Arg>, arg: Arg| {
        if args.len() >= 16 {
            args.drain(..8);
        }
        args.push(arg);
    };

    loop {
        tokens += 1;
        if tokens > MAX_ANALYZED_TOKENS {
            exact = false;
            break;
        }
        let token = match lexer.next_token() {
            Ok(Token::Eof) => break,
            Ok(tok) => tok,
            Err(_) => {
                exact = false;
                break;
            }
        };
        match token {
            Token::Int(v) if bracket_depth == 0 => push_arg(&mut args, Arg::Num(v as f64)),
            Token::Real(v) if bracket_depth == 0 => push_arg(&mut args, Arg::Num(v)),
            Token::Int(_) | Token::Real(_) => {}
            Token::ArrayStart => {
                if bracket_depth == 0 {
                    push_arg(&mut args, Arg::Other);
                }
                bracket_depth += 1;
            }
            Token::ArrayEnd => match bracket_depth.checked_sub(1) {
                Some(d) => bracket_depth = d,
                None => {
                    exact = false;
                    break;
                }
            },
            Token::Name(_) | Token::String(_) => {
                if bracket_depth == 0 {
                    push_arg(&mut args, Arg::Other);
                }
            }
            Token::DictStart | Token::DictEnd => {
                exact = false;
                break;
            }
            Token::Keyword(op) => {
                if bracket_depth > 0 {
                    exact = false;
                    break;
                }
                let tail_nums = |args: &[Arg], k: usize| -> Option<[f64; 6]> {
                    let start = args.len().checked_sub(k)?;
                    let mut out = [0.0; 6];
                    for (i, arg) in args[start..].iter().enumerate() {
                        match *arg {
                            Arg::Num(v) if v.is_finite() => out[i] = v,
                            _ => return None,
                        }
                    }
                    Some(out)
                };
                match op {
                    b"d0" => {}
                    b"d1" => {
                        if d1_box.is_none()
                            && let Some(vals) = tail_nums(&args, 6)
                        {
                            d1_box = some_box(&vals[2..6]);
                        }
                    }
                    b"q" => {
                        if stack.len() >= 64 {
                            exact = false;
                            break;
                        }
                        stack.push(ctm);
                    }
                    b"Q" => match stack.pop() {
                        Some(prev) => ctm = prev,
                        None => {
                            exact = false;
                            break;
                        }
                    },
                    b"cm" => {
                        if let Some([a, b, c, d, e, f]) = tail_nums(&args, 6) {
                            let next = Matrix::new(a, b, c, d, e, f).concat(ctm);
                            if [next.a, next.b, next.c, next.d, next.e, next.f]
                                .iter()
                                .all(|v| v.is_finite())
                            {
                                ctm = next;
                            } else {
                                exact = false;
                                break;
                            }
                        } else {
                            exact = false;
                            break;
                        }
                    }
                    b"m" | b"l" => {
                        if let Some([x, y, ..]) = tail_nums(&args, 2)
                            && include(&mut cur_path, ctm.transform_point(Point::new(x, y)))
                        {
                        } else {
                            exact = false;
                            break;
                        }
                    }
                    b"c" => {
                        if let Some([x1, y1, x2, y2, x3, y3]) = tail_nums(&args, 6)
                            && [(x1, y1), (x2, y2), (x3, y3)].into_iter().all(|(x, y)| {
                                include(&mut cur_path, ctm.transform_point(Point::new(x, y)))
                            })
                        {
                        } else {
                            exact = false;
                            break;
                        }
                    }
                    b"v" | b"y" => {
                        if let Some([x1, y1, x2, y2, ..]) = tail_nums(&args, 4)
                            && [(x1, y1), (x2, y2)].into_iter().all(|(x, y)| {
                                include(&mut cur_path, ctm.transform_point(Point::new(x, y)))
                            })
                        {
                        } else {
                            exact = false;
                            break;
                        }
                    }
                    b"re" => {
                        if let Some([x, y, w, h, ..]) = tail_nums(&args, 4)
                            && [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
                                .into_iter()
                                .all(|(px, py)| {
                                    include(&mut cur_path, ctm.transform_point(Point::new(px, py)))
                                })
                        {
                        } else {
                            exact = false;
                            break;
                        }
                    }
                    b"h" | b"W" | b"W*" => {}
                    b"n" => cur_path = None,
                    b"f" | b"F" | b"f*" => {
                        if !union(&mut painted, cur_path.take()) {
                            exact = false;
                            break;
                        }
                        paint_count += 1;
                    }
                    // Pure graphics state / color operators that do not paint or stroke.
                    b"g" | b"G" | b"rg" | b"RG" | b"k" | b"K" | b"cs" | b"CS" | b"sc" | b"SC"
                    | b"scn" | b"SCN" | b"ri" | b"i" | b"j" | b"J" | b"M" | b"d" | b"w"
                    | b"BMC" | b"BDC" | b"EMC" | b"MP" | b"DP" => {}
                    // Any stroke, XObject, shading, inline image, text, ExtGState, or unknown op:
                    // fall back conservatively to declared bounds.
                    _ => {
                        exact = false;
                        break;
                    }
                }
                args.clear();
            }
            Token::Eof => break,
        }
    }
    if exact && stack.is_empty() && bracket_depth == 0 {
        let rect = painted.filter(|r| r.x1 > r.x0 && r.y1 > r.y0);
        return Type3GlyphBounds {
            rect,
            exact: true,
            single_paint: paint_count <= 1,
        };
    }
    Type3GlyphBounds {
        rect: d1_box.or(font_bbox),
        exact: false,
        single_paint: false,
    }
}

/// Content stream that draws a glyph of a Type 3 font.
pub(crate) struct Procedure {
    pub(crate) key: Option<ObjRef>,
    pub(crate) content: Rc<Vec<u8>>,
}

impl Type3Font {
    fn load(loader: &ResourceLoader<'_>, dict: &PdfDict) -> NovaResult<Self> {
        let matrix = loader.numbers(dict, "FontMatrix");
        let matrix = match matrix.as_deref() {
            Some(&[a, b, c, d, e, f]) => Matrix::new(a, b, c, d, e, f),
            _ => Matrix::new(0.001, 0.0, 0.0, 0.001, 0.0, 0.0),
        };
        let mut encoding = Encoding::default();
        let value = loader.doc.dict_get(dict, "Encoding")?;
        if let Some(d) = value.as_dict() {
            encoding.base = standard_encoding(&loader.doc.dict_get(d, "BaseEncoding")?);
            read_differences(loader, d, &mut encoding)?;
        } else {
            encoding.base = standard_encoding(&value);
        }
        let procs = loader.doc.dict_get(dict, "CharProcs")?;
        let procs = procs
            .as_dict()
            .ok_or_else(|| bad("Type 3 font without /CharProcs"))?;
        let procedures = (0..=255u8)
            .filter_map(|code| Some((code, procs.get(encoding.glyph_name(code)?)?.clone())))
            .collect();
        let widths = read_widths(loader, dict)?.unwrap_or_else(|| vec![None; 256]);
        let resources = loader.doc.dict_get(dict, "Resources")?;
        let bbox = loader.numbers(dict, "FontBBox");
        Ok(Self {
            matrix,
            bbox: bbox.as_deref().and_then(some_box),
            resources: resources
                .as_dict()
                .map(|r| Rc::new(Resources::new(r.clone()))),
            procedures,
            // Widths are in glyph space, unlike those of any other font.
            widths: widths.iter().map(|w| w.unwrap_or(0.0) * matrix.a).collect(),
            decoded: RefCell::new(WeightedCache::new(PROCEDURE_CACHE_BYTES)),
            bounds_cache: RefCell::new(HashMap::new()),
        })
    }

    /// Returns cached bounds for `glyph` without decoding its procedure again.
    pub(crate) fn cached_bounds(&self, glyph: Glyph) -> Option<Type3GlyphBounds> {
        let code = glyph.id as u8;
        self.bounds_cache.borrow().get(&code).copied()
    }

    /// Cached bounds and single-paint analysis of `glyph` in glyph space.
    ///
    /// For simple fill-only procedures, computes a tight bounding box directly from the
    /// painted paths so oversized `/FontBBox` values do not force full-page knockout groups.
    /// Falls back to `d1` or `/FontBBox` for complex procedures.
    pub(crate) fn glyph_bounds(&self, glyph: Glyph, procedure: &Procedure) -> Type3GlyphBounds {
        let code = glyph.id as u8;
        if let Some(&cached) = self.bounds_cache.borrow().get(&code) {
            return cached;
        }
        let analyzed = analyze_type3_procedure(&procedure.content, self.bbox);
        self.bounds_cache.borrow_mut().insert(code, analyzed);
        analyzed
    }

    /// `None` for codes without a glyph.
    pub(crate) fn procedure(
        &self,
        loader: &ResourceLoader<'_>,
        glyph: Glyph,
    ) -> NovaResult<Option<Procedure>> {
        let code = glyph.id as u8;
        let Some(object) = self.procedures.get(&code) else {
            return Ok(None);
        };
        let key = object.as_ref();
        if let Some(done) = self.decoded.borrow().get(&code) {
            return Ok(Some(Procedure { key, content: done }));
        }
        let PdfObj::Stream(stream) = loader.doc.resolve(object)? else {
            return Err(bad("glyph procedure is not a stream"));
        };
        let content = Rc::new(loader.decode(&stream)?);
        let weight = content.len();
        let mut cache = self.decoded.borrow_mut();
        cache.insert(code, Rc::clone(&content), weight);
        Ok(Some(Procedure { key, content }))
    }
}

// ---- Fonts with outlines --------------------------------------------------------------------------

/// Shape of a glyph in text space for a font size of 1, to be filled with the nonzero winding
/// number rule.
pub(crate) struct Outline {
    pub(crate) path: Path,
    pub(crate) bounds: Rect,
    area: OnceLock<f64>,
    is_simple: OnceLock<bool>,
}

impl Outline {
    /// `None` for paths without area.
    pub(crate) fn new(path: Path) -> Option<Self> {
        let bounds = path.bounds()?;
        Some(Self {
            path,
            bounds,
            area: OnceLock::new(),
            is_simple: OnceLock::new(),
        })
    }

    /// Whether it does not overlap itself.
    pub(crate) fn is_simple(&self, budget: &Budget) -> bool {
        let find_out = || stamp::is_simple(&self.path, self.bounds, budget);
        *self.is_simple.get_or_init(find_out)
    }

    /// Area of the filled shape.
    pub(crate) fn area(&self, budget: &Budget) -> NovaResult<f64> {
        if let Some(area) = self.area.get() {
            return Ok(*area);
        }
        const SIDE: i32 = 64;
        let (w, h) = (
            self.bounds.x1 - self.bounds.x0,
            self.bounds.y1 - self.bounds.y0,
        );
        let mut area = 0.0;
        if w > 0.0 && h > 0.0 {
            let (sx, sy) = (f64::from(SIDE) / w, f64::from(SIDE) / h);
            let to_grid = Matrix::new(sx, 0.0, 0.0, sy, -self.bounds.x0 * sx, -self.bounds.y0 * sy);
            let mask = rasterize_mask(
                &self.path.transform(to_grid),
                &[Point::new(0.0, 0.0)],
                Winding::Fill(FillRule::NonZero),
                IRect::new(0, 0, SIDE, SIDE),
                budget,
            )?;
            let covered: f64 = mask.alpha.iter().map(|a| f64::from(*a)).sum();
            area = covered / (sx * sy);
        }
        Ok(*self.area.get_or_init(|| area))
    }
}

/// Simple or composite font drawn with outlines.
pub(crate) struct OutlineFont {
    program: Option<Arc<EmbeddedFont>>,
    /// True when `program` comes from system font substitution rather than an embedded stream.
    substituted: bool,
    codes: Codes,
    outlines: RefCell<KnownOutlines>,
    /// For the last sizes and orientations. The most recent one is the last.
    placed: RefCell<Vec<PlacedGlyphs>>,
    /// Why the embedded font program is not used.
    pub(crate) note: Option<String>,
}

/// Outlines built so far. The ones without area are `None`.
#[derive(Default)]
pub(crate) struct KnownOutlines {
    /// The first ones, by their number: many fonts have no more.
    first: Vec<Option<Option<Arc<Outline>>>>,
    others: HashMap<u32, Option<Arc<Outline>>>,
    count: usize,
}

impl KnownOutlines {
    const FIRST: usize = 256;

    pub(crate) fn get(&self, glyph: Glyph) -> Option<&Option<Arc<Outline>>> {
        match self.first.get(glyph.id as usize) {
            Some(known) => known.as_ref(),
            None => self.others.get(&glyph.id),
        }
    }

    fn insert(&mut self, glyph: Glyph, outline: Option<Arc<Outline>>) {
        self.count += 1;
        let id = glyph.id as usize;
        if id >= Self::FIRST {
            self.others.insert(glyph.id, outline);
            return;
        }
        if self.first.is_empty() {
            self.first.resize(Self::FIRST, None);
        }
        self.first[id] = Some(outline);
    }
}

/// Outlines of a font with some size and orientation.
pub(crate) struct PlacedOutlines<'a> {
    outlines: Ref<'a, KnownOutlines>,
    placed: RefMut<'a, PlacedGlyphs>,
    matrix: Matrix,
}

/// Glyphs of a font shown with some size and orientation, whose outlines are built when they are
/// needed.
pub(crate) struct FontGlyphs<'a> {
    font: &'a OutlineFont,
    matrix: Matrix,
    budget: &'a Budget,
    outlines: Option<PlacedOutlines<'a>>,
    /// The first error in a glyph. The others are shown.
    pub(crate) failure: Option<NovaError>,
}

impl<'a> FontGlyphs<'a> {
    pub(crate) fn new(font: &'a OutlineFont, matrix: Matrix, budget: &'a Budget) -> Self {
        Self {
            font,
            matrix,
            budget,
            outlines: Some(font.placed_outlines(matrix)),
            failure: None,
        }
    }
}

impl GlyphSource for FontGlyphs<'_> {
    #[inline]
    fn place(&mut self, glyph: Glyph) -> NovaResult<Option<&Placed>> {
        let is_ready = match &mut self.outlines {
            Some(outlines) => outlines.prepare(glyph, self.budget)?,
            None => false,
        };
        if !is_ready {
            self.outlines = None;
            match self.font.outline(glyph, self.budget) {
                Err(e) if is_fatal(&e) => return Err(e),
                Err(e) if self.failure.is_none() => self.failure = Some(e),
                _ => {}
            }
            let mut outlines = self.font.placed_outlines(self.matrix);
            outlines.prepare(glyph, self.budget)?;
            self.outlines = Some(outlines);
        }
        Ok(self.outlines.as_ref().and_then(|o| o.get(glyph)))
    }
}

/// Sizes and orientations of the glyphs of a font that are remembered.
const PLACED_SETS: usize = 4;

impl PlacedOutlines<'_> {
    /// Gets ready to return a glyph. `false` if its outline is not known yet.
    #[inline]
    pub(crate) fn prepare(&mut self, glyph: Glyph, budget: &Budget) -> NovaResult<bool> {
        if self.placed.get(glyph.id).is_none() {
            let Some(outline) = self.outlines.get(glyph) else {
                return Ok(false);
            };
            let place = |outline| Placed::new(outline, self.matrix, budget);
            let placed = outline.as_ref().map(place).transpose()?;
            self.placed.insert(glyph.id, placed);
        }
        Ok(true)
    }

    /// A glyph that is ready, if it has some area.
    #[inline]
    pub(crate) fn get(&self, glyph: Glyph) -> Option<&Placed> {
        self.placed.get(glyph.id).flatten()
    }
}

/// Font of single-byte codes whose glyphs can be shown by several threads.
pub(crate) struct SharedFont {
    /// Advance and outline by code. The ones that are not known, because something is wrong with
    /// them, are `None`.
    glyphs: Vec<(f64, Option<Option<Arc<Outline>>>)>,
}

impl SharedFont {
    #[inline]
    pub(crate) fn glyph(&self, code: u8) -> Glyph {
        Glyph::simple(code, self.glyphs[usize::from(code)].0)
    }

    pub(crate) fn outline(&self, id: u32) -> Option<Option<&Arc<Outline>>> {
        Some(self.glyphs.get(id as usize)?.1.as_ref()?.as_ref())
    }
}

enum Codes {
    /// By character code.
    Simple(Vec<SimpleChar>),
    Composite(Box<CompositeCodes>),
}

#[derive(Clone, Copy)]
struct SimpleChar {
    gid: Option<u16>,
    unicode: Option<char>,
    width: f64,
    /// Whether `width` is that of the glyph of the original font. `/MissingWidth` is not.
    is_known: bool,
}

struct CompositeCodes {
    cmap: CMap,
    /// Whether the font has its own program, and not one of the system or none.
    is_embedded: bool,
    /// The CIDs are those of one of the Adobe collections of Chinese, Japanese or Korean.
    is_cjk: bool,
    /// `/CIDSystemInfo /Ordering` name (e.g. `"Japan1"`, `"GB1"`).
    ordering: Option<String>,
    to_unicode: Option<CMap>,
    widths: CidTable<1>,
    default_width: f64,
    /// Advance and origin: `[w1y, vx, vy]`.
    vertical: CidTable<3>,
    /// `[vy, w1y]`
    default_vertical: [f64; 2],
    /// Stream of two-byte glyph indices by CID. `None` is the identity.
    cid_to_gid: Option<Vec<u8>>,
}

impl OutlineFont {
    /// `None` for fonts of type 3.
    pub(crate) fn load(loader: &ResourceLoader<'_>, dict: &PdfDict) -> NovaResult<Option<Self>> {
        let subtype = loader.doc.dict_get(dict, "Subtype")?;
        match subtype.as_name() {
            Some(b"Type3") => Ok(None),
            Some(b"Type0") => Self::composite(loader, dict).map(Some),
            _ => Self::simple(loader, dict).map(Some),
        }
    }

    fn simple(loader: &ResourceLoader<'_>, dict: &PdfDict) -> NovaResult<Self> {
        let descriptor = loader.doc.dict_get(dict, "FontDescriptor")?;
        let empty = PdfDict::new();
        let descriptor = descriptor.as_dict().unwrap_or(&empty);
        let (embedded, note) = embedded_program(loader, descriptor, false);
        let Some(embedded) = embedded else {
            return Self::simple_with(loader, dict, descriptor, None, note);
        };
        let is_truetype = matches!(embedded, EmbeddedFont::TrueType(_));
        let mut font = Self::simple_with(loader, dict, descriptor, Some(embedded), note)?;
        let Codes::Simple(chars) = &mut font.codes else {
            return Ok(font);
        };
        if chars.iter().any(|c| c.gid.is_some()) {
            if is_truetype {
                show_undefined(chars);
            }
            return Ok(font);
        }
        // Its tables may be damaged in a way that only shows when no character has a glyph.
        let note = Some("embedded font not used: no character has a glyph in it".into());
        Self::simple_with(loader, dict, descriptor, None, note)
    }

    /// Simple font drawn with `embedded` or, without it, with a font of the system.
    fn simple_with(
        loader: &ResourceLoader<'_>,
        dict: &PdfDict,
        descriptor: &PdfDict,
        embedded: Option<EmbeddedFont>,
        note: Option<String>,
    ) -> NovaResult<Self> {
        let has_embedded = embedded.is_some();
        let flags = loader.integer(descriptor, "Flags").unwrap_or(0);
        let (symbolic, nonsymbolic) = (flags & 4 != 0, flags & 32 != 0);
        let base_font_obj = loader.doc.dict_get(dict, "BaseFont")?;
        let raw_base_font = base_font_obj.as_name().unwrap_or_default();
        let base_font = decode_pdf_font_name(raw_base_font, None);
        let stem_v = loader.number(descriptor, "StemV");
        let font_weight = loader.number(descriptor, "FontWeight");

        let (program, substituted) = match embedded {
            Some(font) => (Some(Arc::new(font)), false),
            None => match resolve_system_font_with_query(&SystemFontQuery {
                base_font_bytes: raw_base_font,
                is_symbolic: symbolic && !nonsymbolic,
                flags: flags as u32,
                cid_ordering: None,
                stem_v,
                font_weight,
            }) {
                Some(sys) => (Some(sys), true),
                None => (None, false),
            },
        };
        let is_truetype = matches!(program.as_deref(), Some(EmbeddedFont::TrueType(_)));

        let mut encoding = Encoding::default();
        let value = loader.doc.dict_get(dict, "Encoding")?;
        if let Some(d) = value.as_dict() {
            encoding.base = standard_encoding(&loader.doc.dict_get(d, "BaseEncoding")?);
            read_differences(loader, d, &mut encoding)?;
            if encoding.base.is_none() && is_truetype && !symbolic {
                encoding.base = Some(StandardEncodingKind::Standard);
            }
        } else {
            encoding.base = standard_encoding(&value);
        }
        // Embedded programs bring their own encoding (Table 114); non-embedded non-symbolic
        // fonts default to StandardEncoding (ISO 32000-1 §9.6.6.1 / Table 114), while
        // Symbol/ZapfDingbats and symbolic TrueType fonts keep their respective encodings.
        if encoding.base.is_none() && !has_embedded {
            let subtype = loader.doc.dict_get(dict, "Subtype")?;
            encoding.base = Some(if base_font.contains("Symbol") {
                StandardEncodingKind::Symbol
            } else if base_font.contains("Dingbats") {
                StandardEncodingKind::ZapfDingbats
            } else if subtype.as_name() == Some(b"TrueType") && symbolic && !nonsymbolic {
                StandardEncodingKind::WinAnsi
            } else {
                StandardEncodingKind::Standard
            });
        }

        let glyph_id = |code: u8| -> Option<u16> {
            let program = program.as_deref()?;
            if !substituted && let EmbeddedFont::TrueType(f) = program {
                let direct = truetype_glyph(f, code, &encoding, symbolic && !nonsymbolic);
                if direct.is_some() {
                    return direct;
                }
            }
            if let Some(gid) = program.glyph_id_for_code(code, Some(&encoding)) {
                return Some(gid);
            }
            if substituted && let Some(ch) = encoding.to_char(code) {
                return program.glyph_id_for_unicode(ch);
            }
            None
        };
        let missing = loader.number(descriptor, "MissingWidth").unwrap_or(0.0);
        let widths = read_widths(loader, dict)?;
        let own_width = |gid: Option<u16>, unicode: Option<char>| match (&program, gid) {
            (Some(program), Some(gid)) => program
                .advance_width_1000(gid, &loader.budget)
                .unwrap_or(0.0),
            _ if base_font.contains("Courier") => 600.0,
            _ => unicode.map_or(0.0, fallback_advance_width),
        };
        let chars = (0..=255u8)
            .map(|code| {
                let (gid, unicode) = (glyph_id(code), encoding.to_char(code));
                let given = widths.as_ref().map(|widths| widths[usize::from(code)]);
                let width = match given {
                    Some(width) => width.unwrap_or(missing),
                    None => own_width(gid, unicode),
                };
                SimpleChar {
                    gid,
                    unicode,
                    width: width / 1000.0,
                    is_known: given.is_none_or(|width| width.is_some()),
                }
            })
            .collect();
        Ok(Self {
            program,
            substituted,
            codes: Codes::Simple(chars),
            outlines: RefCell::default(),
            placed: RefCell::default(),
            note,
        })
    }

    fn composite(loader: &ResourceLoader<'_>, dict: &PdfDict) -> NovaResult<Self> {
        let descendants = loader.doc.dict_get(dict, "DescendantFonts")?;
        let descendant = match descendants.as_array().and_then(<[PdfObj]>::first) {
            Some(first) => loader.doc.resolve(first)?,
            None => descendants, // seen in real files: the font without its array
        };
        let descendant = descendant
            .as_dict()
            .ok_or_else(|| bad("composite font without a descendant"))?;
        let descriptor = loader.doc.dict_get(descendant, "FontDescriptor")?;
        let empty = PdfDict::new();
        let descriptor = descriptor.as_dict().unwrap_or(&empty);
        let (embedded, mut note) = embedded_program(loader, descriptor, true);
        let flags = loader.integer(descriptor, "Flags").unwrap_or(0);
        let system = loader.doc.dict_get(descendant, "CIDSystemInfo")?;
        let ordering = system.as_dict().and_then(|d| d.get("Ordering"));
        let ordering = ordering.map(|o| loader.doc.resolve(o)).transpose()?;
        let ordering_str = match &ordering {
            Some(PdfObj::String(name)) => Some(String::from_utf8_lossy(name).into_owned()),
            _ => None,
        };
        let is_cjk = matches!(
            ordering_str.as_deref(),
            Some("GB1" | "CNS1" | "Japan1" | "Korea1")
        );
        let raw_base_font = loader
            .doc
            .dict_get(descendant, "BaseFont")
            .ok()
            .and_then(|v| v.as_name().map(<[u8]>::to_vec))
            .filter(|b| !b.is_empty())
            .unwrap_or_else(|| {
                loader
                    .doc
                    .dict_get(dict, "BaseFont")
                    .ok()
                    .and_then(|v| v.as_name().map(<[u8]>::to_vec))
                    .unwrap_or_default()
            });
        let stem_v = loader.number(descriptor, "StemV");
        let font_weight = loader.number(descriptor, "FontWeight");
        let (program, substituted) = match embedded {
            Some(font) => (Some(Arc::new(font)), false),
            None => match resolve_system_font_with_query(&SystemFontQuery {
                base_font_bytes: &raw_base_font,
                is_symbolic: true,
                flags: flags as u32,
                cid_ordering: ordering_str.as_deref(),
                stem_v,
                font_weight,
            }) {
                Some(sys) => (Some(sys), true),
                None => (None, false),
            },
        };

        let is_embedded = program.is_some() && !substituted;
        let encoding = dict.get("Encoding").cloned().unwrap_or_default();
        let cmap = match read_cmap(loader, &encoding, 0) {
            Ok(cmap) => cmap,
            Err(e) => {
                note.get_or_insert(e.to_string());
                let name = loader.doc.resolve(&encoding)?;
                match name.as_name() {
                    Some(name) if name.ends_with(b"V") => CMap::identity_v(),
                    _ => CMap::identity_h(),
                }
            }
        };
        let to_unicode = dict.get("ToUnicode");
        let to_unicode = to_unicode.and_then(|t| read_cmap(loader, t, 0).ok());
        let cid_to_gid = match loader.doc.dict_get(descendant, "CIDToGIDMap")? {
            PdfObj::Stream(map) => Some(loader.decode(&map)?),
            _ => None,
        };
        let default_vertical = loader.numbers(descendant, "DW2");
        let default_vertical = default_vertical.and_then(|v| v.try_into().ok());
        Ok(Self {
            program,
            substituted,
            codes: Codes::Composite(Box::new(CompositeCodes {
                cmap,
                is_embedded,
                is_cjk,
                ordering: ordering_str,
                to_unicode,
                widths: CidTable::read(loader, descendant, "W")?,
                default_width: loader.number(descendant, "DW").unwrap_or(1000.0),
                vertical: CidTable::read(loader, descendant, "W2")?,
                default_vertical: default_vertical.unwrap_or([880.0, -1000.0]),
                cid_to_gid,
            })),
            outlines: RefCell::default(),
            placed: RefCell::default(),
            note,
        })
    }

    pub(crate) fn is_vertical(&self) -> bool {
        matches!(&self.codes, Codes::Composite(c) if c.cmap.is_vertical())
    }

    /// Outlines that have been asked for before, transformed by `m`.
    pub(crate) fn placed_outlines(&self, m: Matrix) -> PlacedOutlines<'_> {
        let placed = RefMut::map(self.placed.borrow_mut(), |sets| {
            match sets.iter().position(|set| set.is_for(m)) {
                Some(at) => sets[at..].rotate_left(1),
                None if sets.len() < PLACED_SETS => sets.push(PlacedGlyphs::default()),
                None => sets.rotate_left(1),
            }
            let last = sets.len() - 1;
            sets[last].start(m);
            &mut sets[last]
        });
        PlacedOutlines {
            outlines: self.outlines.borrow(),
            placed,
            matrix: Matrix {
                e: 0.0,
                f: 0.0,
                ..m
            },
        }
    }

    fn share(&self, budget: &Budget) -> Option<SharedFont> {
        let Codes::Simple(chars) = &self.codes else {
            return None;
        };
        // What is wrong with the font or with a glyph is reported by who shows it.
        if self.note.is_some() {
            return None;
        }
        let glyphs = (0..=255u8).zip(chars).map(|(code, char)| {
            let glyph = Glyph::simple(code, char.width);
            let known = self.outlines.borrow().get(glyph).cloned();
            let outline = known.or_else(|| {
                let built = self.build_outline(glyph, budget).ok()?;
                self.outlines.borrow_mut().insert(glyph, built.clone());
                Some(built)
            });
            (char.width, outline)
        });
        Some(SharedFont {
            glyphs: glyphs.collect(),
        })
    }

    /// `None` for glyphs without marks.
    pub(crate) fn outline(
        &self,
        glyph: Glyph,
        budget: &Budget,
    ) -> NovaResult<Option<Arc<Outline>>> {
        if let Some(known) = self.outlines.borrow().get(glyph) {
            return Ok(known.clone());
        }
        let built = self.build_outline(glyph, budget);
        if !built.as_ref().is_err_and(is_fatal) {
            // A damaged glyph is reported once and left empty from then on.
            let known = built.as_ref().ok().cloned().flatten();
            self.outlines.borrow_mut().insert(glyph, known);
        }
        built
    }

    fn build_outline(&self, glyph: Glyph, budget: &Budget) -> NovaResult<Option<Arc<Outline>>> {
        // Substitution glyphs are condensed or expanded to the width of the original, if known.
        let (gid, unicode, width) = match &self.codes {
            Codes::Simple(chars) => {
                let c = chars[glyph.id as usize & 0xFF];
                (c.gid, c.unicode, c.is_known.then_some(c.width))
            }
            Codes::Composite(c) => {
                let u = c.unicode(glyph);
                let g = self.program.as_deref().and_then(|p| {
                    if self.substituted {
                        // Whitespace and control characters must never fall back to raw GIDs
                        // in a substituted OS font (e.g. Adobe-GB1 CID 7716 = U+2002 EN SPACE
                        // when a system font omits U+2002 from its cmap).
                        if u.is_some_and(|ch| ch.is_whitespace() || ch.is_control()) {
                            return None;
                        }
                        // If the substituted font has a matching CID ROS (e.g. Adobe-Japan1 or
                        // Adobe-GB1), use direct CID->GID lookup, ignoring any PDF /CIDToGIDMap
                        // stream meant for a missing embedded font.
                        if c.ordering.is_some()
                            && p.cid_ordering() == c.ordering.as_deref()
                            && let Ok(cid) = u16::try_from(glyph.id)
                            && let Some(gid) = p.glyph_id_for_cid(cid)
                        {
                            return Some(gid);
                        }
                        // Substituted composite CJK/Unicode fonts map via Unicode. Never fall
                        // back to raw `c.glyph_id(p, glyph.id)` on an unrelated TrueType system
                        // font whose glyph indices do not correspond to PDF CIDs.
                        u.and_then(|ch| p.glyph_id_for_unicode(ch)).or_else(|| {
                            (!c.is_cjk)
                                .then(|| char::from_u32(glyph.id))
                                .flatten()
                                .filter(|ch| !ch.is_whitespace() && !ch.is_control())
                                .and_then(|ch| p.glyph_id_for_unicode(ch))
                        })
                    } else {
                        c.glyph_id(p, glyph.id)
                    }
                });
                (g, u, Some(c.width(glyph.id)))
            }
        };
        let path = match (&self.program, gid) {
            (Some(program), Some(gid)) => {
                let outline = program.glyph_outline(gid, budget)?;
                let mut m = outline.effective_matrix();
                if self.substituted && matches!(self.codes, Codes::Simple(_)) {
                    let own = outline.advance_width / outline.units_per_em;
                    let fit = fit_width(width, own).clamp(0.5, 2.0);
                    m = m.concat(Matrix::new(fit, 0.0, 0.0, 1.0, 0.0, 0.0));
                }
                if m == Matrix::IDENTITY {
                    outline.path
                } else {
                    outline.path.transform(m)
                }
            }
            // The font lacks this glyph. Often it is a space left out of a subset.
            (Some(_), None) if !self.substituted => return Ok(None),
            _ => {
                let Some(ch) = unicode.filter(|c| !c.is_whitespace() && !c.is_control()) else {
                    return Ok(None);
                };
                let outline = fallback_glyph_outline(ch, budget);
                let own = outline.advance_width / outline.units_per_em;
                let scale = Matrix::new(fit_width(width, own), 0.0, 0.0, 1.0, 0.0, 0.0);
                orient_polygons(&outline.path, budget)?
                    .transform(outline.effective_matrix().concat(scale))
            }
        };
        Ok(Outline::new(path).map(Arc::new))
    }
}

/// Gives the glyph 0 of a TrueType program, which stands for the undefined ones, to the characters
/// without a glyph that the font says that take some room.
///
/// Spaces are often left out of subsets, and they have to stay empty.
fn show_undefined(chars: &mut [SimpleChar]) {
    for (code, c) in chars.iter_mut().enumerate() {
        let is_blank = matches!(code, 0x09 | 0x0A | 0x0D | 0x20 | 0xA0)
            || c.unicode.is_some_and(|u| u.is_whitespace());
        if c.gid.is_none() && c.is_known && c.width > 0.0 && !is_blank {
            c.gid = Some(0);
        }
    }
}

/// Horizontal scale of a substitution glyph `own` wide to be as wide as the original, if known.
fn fit_width(original: Option<f64>, own: f64) -> f64 {
    match original {
        Some(width) if width > 0.0 && own > 0.0 => width / own,
        _ => 1.0,
    }
}

/// Glyph of a TrueType font through its `cmap` table (§9.6.6.4). Glyph names, which come from a
/// `post` table that may be wrong, are left as a last resort.
fn truetype_glyph(
    font: &TrueTypeFont,
    code: u8,
    encoding: &Encoding,
    symbolic: bool,
) -> Option<u16> {
    if symbolic {
        // Symbolic fonts select glyphs by code, without `/Encoding`.
        let direct = font.glyph_id_for_symbol_code(code);
        return direct.or_else(|| font.glyph_id_for_mac_roman(code));
    }
    let name = encoding.glyph_name(code)?;
    let by_unicode = glyph_name_to_char(name).and_then(|c| font.glyph_id_for_unicode(c));
    by_unicode.or_else(|| {
        let code = StandardEncodingKind::MacRoman.code_for_glyph_name(name)?;
        font.glyph_id_for_mac_roman(code)
    })
}

/// Font program of a descriptor (Table 126). The second value tells why there is none, if there
/// should be one.
fn embedded_program(
    loader: &ResourceLoader<'_>,
    descriptor: &PdfDict,
    composite: bool,
) -> (Option<EmbeddedFont>, Option<String>) {
    for key in ["FontFile", "FontFile2", "FontFile3"] {
        if !descriptor.contains_key(key) {
            continue;
        }
        let program = || -> NovaResult<EmbeddedFont> {
            let PdfObj::Stream(stream) = loader.doc.dict_get(descriptor, key)? else {
                return Err(bad("font program is not a stream"));
            };
            // ISO 32000-1 Table 126 gives the decoded TrueType program length.
            if key == "FontFile2"
                && let Some(n) = loader.integer(&stream.dict, "Length1")
                && let Ok(size) = usize::try_from(n)
            {
                EmbeddedFont::check_program_size(size, &loader.budget)?;
            }
            let data = loader.decode(&stream)?;
            // CIDs select glyphs through the charset of the `CFF ` table, not by glyph index.
            if composite
                && let Some(cff) = sfnt_table(&data, b"CFF ")
                && let Ok(cff) = CffFont::parse(cff)
            {
                return Ok(EmbeddedFont::Cff(cff));
            }
            if key == "FontFile" {
                // The lengths separate the encrypted portion from the zeros that follow it.
                let length = |key: &str| {
                    let length = loader.integer(&stream.dict, key);
                    length.and_then(|l| usize::try_from(l).ok()).unwrap_or(0)
                };
                let (clear, encrypted) = (length("Length1"), length("Length2"));
                if clear > 0
                    && encrypted > 0
                    && let Ok(font) = Type1Font::parse_with_lengths(&data, clear, encrypted, 0)
                {
                    return Ok(EmbeddedFont::Type1(font));
                }
            }
            EmbeddedFont::parse(&data)
        };
        return match program() {
            Ok(program) => (Some(program), None),
            Err(e) => (None, Some(format!("embedded font not used: {e}"))),
        };
    }
    (None, None)
}

/// Table of an OpenType font with CFF outlines.
fn sfnt_table<'d>(data: &'d [u8], tag: &[u8; 4]) -> Option<&'d [u8]> {
    if !data.starts_with(b"OTTO") {
        return None;
    }
    let count = u16::from_be_bytes([*data.get(4)?, *data.get(5)?]);
    let mut records = data.get(12..)?.chunks_exact(16).take(usize::from(count));
    let record = records.find(|r| r.starts_with(tag))?;
    let word =
        |i: usize| u32::from_be_bytes([record[i], record[i + 1], record[i + 2], record[i + 3]]);
    let start = word(8) as usize;
    data.get(start..start.checked_add(word(12) as usize)?)
}

/// CMap given by name or as a stream, with the one it is based on.
fn read_cmap(loader: &ResourceLoader<'_>, obj: &PdfObj, depth: usize) -> NovaResult<CMap> {
    let mut visited = Vec::new();
    let mut total_decoded = 0usize;
    read_cmap_inner(loader, obj, depth, &mut visited, &mut total_decoded)
}

fn read_cmap_inner(
    loader: &ResourceLoader<'_>,
    obj: &PdfObj,
    depth: usize,
    visited: &mut Vec<ObjRef>,
    total_decoded: &mut usize,
) -> NovaResult<CMap> {
    if depth > MAX_CMAP_DEPTH {
        return Err(bad("CMaps nested too deep"));
    }
    let obj_ref = obj.as_ref();
    if let Some(r) = obj_ref {
        if visited.contains(&r) {
            return Err(bad("circular /UseCMap reference"));
        }
        visited.push(r);
    }
    let result = match loader.doc.resolve(obj)? {
        PdfObj::Name(name) => CMap::from_predefined(&text_of(&name)).ok_or_else(|| {
            let name = text_of(&name);
            NovaError::Unsupported(format!("predefined CMap /{name}"))
        }),
        PdfObj::Stream(stream) => {
            let mut cmap = {
                let data = loader.decode(&stream)?;
                *total_decoded = total_decoded.saturating_add(data.len());
                if *total_decoded > loader.budget.max_stream_output_bytes {
                    return Err(NovaError::LimitExceeded(
                        "chained CMap streams exceed memory limit".into(),
                    ));
                }
                CMap::parse(&data, &loader.budget)?
            };
            if let Some(mode) = loader.integer(&stream.dict, "WMode") {
                cmap.wmode = u8::from(mode == 1);
            }
            if let Some(base) = stream.dict.get("UseCMap") {
                cmap.set_base(read_cmap_inner(
                    loader,
                    base,
                    depth + 1,
                    visited,
                    total_decoded,
                )?);
            }
            Ok(cmap)
        }
        _ => Err(bad("missing CMap")),
    };
    if obj_ref.is_some() {
        visited.pop();
    }
    result
}

impl CompositeCodes {
    fn decode(&self, mut bytes: &[u8], glyphs: &mut Vec<Glyph>, embedded: Option<&EmbeddedFont>) {
        while let Some((code, length)) = self.cmap.next_code(bytes) {
            bytes = bytes.get(usize::from(length.max(1))..).unwrap_or_default();
            let mut cid = self
                .cmap
                .lookup_cid(code, length)
                .unwrap_or_else(|| self.without_cid(code, length));
            // A normal mapping may point outside an embedded subset (§9.7.6.2).
            // A substitute system font cannot tell us which original CIDs exist.
            if cid != 0
                && let Some(program) = embedded
                && let Some(substitute) = self.cmap.lookup_notdef(code, length)
            {
                let present = |id| {
                    self.glyph_id(program, id)
                        .is_some_and(|gid| gid != 0 && usize::from(gid) < program.num_glyphs())
                };
                if !present(cid) {
                    cid = if present(substitute) { substitute } else { 0 };
                }
            }
            let metric_cid = if cid & NOT_IN_COLLECTION != 0 { 0 } else { cid };
            let width = self.width(metric_cid);
            let (advance, origin) = if self.cmap.is_vertical() {
                let [advance, x, y] = self.vertical.get(metric_cid).unwrap_or([
                    self.default_vertical[1],
                    width * 500.0,
                    self.default_vertical[0],
                ]);
                (advance / 1000.0, Point::new(x / 1000.0, y / 1000.0))
            } else {
                (width, Point::new(0.0, 0.0))
            };
            glyphs.push(Glyph {
                id: cid,
                code: (code, length),
                advance,
                origin,
                is_space: (code, length) == (32, 1),
            });
        }
    }

    /// What to show for a code without a CID. It is the CID 0 (§9.7.6.3), but a font of the system
    /// may have a character that is not in the collection of the original.
    fn without_cid(&self, code: u32, length: u8) -> u32 {
        if self.is_embedded {
            return 0;
        }
        let text = self.cmap.lookup_unicode(code, length);
        let character = text.and_then(|text| text.chars().next());
        character.map_or(0, |c| NOT_IN_COLLECTION | u32::from(c))
    }

    fn width(&self, cid: u32) -> f64 {
        let cid = if cid & NOT_IN_COLLECTION != 0 { 0 } else { cid };
        let given = self.widths.get(cid);
        given.map_or(self.default_width, |[w]| w) / 1000.0
    }

    fn glyph_id(&self, program: &EmbeddedFont, cid: u32) -> Option<u16> {
        if let Some(map) = &self.cid_to_gid {
            let at = (cid as usize).checked_mul(2)?;
            return Some(u16::from_be_bytes([*map.get(at)?, *map.get(at + 1)?]));
        }
        program.glyph_id_for_cid(u16::try_from(cid).ok()?)
    }

    fn unicode(&self, glyph: Glyph) -> Option<char> {
        let (code, length) = glyph.code;
        let text = self.to_unicode.as_ref();
        let text = text.and_then(|t| t.lookup_unicode(code, length));
        let given = text.and_then(|t| t.chars().next());
        // The codes of some predefined CMaps are Unicode.
        let own = || self.cmap.lookup_unicode(code, length)?.chars().next();
        given.or_else(own).or_else(|| match &self.ordering {
            // ASCII, in the same order in the four collections, then Adobe CID tables.
            Some(_) if self.is_cjk && (1..=95).contains(&glyph.id) => {
                char::from_u32(glyph.id + 0x1F)
            }
            Some(ordering) => nova_font::adobe_cid_to_unicode(ordering, glyph.id),
            None => None,
        })
    }
}

/// Metrics by ranges of CIDs: arrays `/W` and `/W2` (§9.7.4.3).
struct CidTable<const N: usize>(BTreeMap<u32, (u32, [f64; N])>);

impl<const N: usize> CidTable<N> {
    fn read(loader: &ResourceLoader<'_>, dict: &PdfDict, key: &str) -> NovaResult<Self> {
        let mut table = BTreeMap::new();
        let array = loader.doc.dict_get(dict, key)?;
        let mut items = array.as_array().unwrap_or_default().iter();
        // `first [metrics of each]` or `first last metrics`. Stops at the first malformed entry.
        while let Some(first) = items.next() {
            let Some(first) = cid(&loader.doc.resolve(first)?) else {
                break;
            };
            match items.next().map(|i| loader.doc.resolve(i)).transpose()? {
                Some(PdfObj::Array(list)) => {
                    let mut values = Vec::with_capacity(list.len());
                    for v in &list {
                        values.push(loader.doc.resolve(v)?.as_f64().unwrap_or(0.0));
                    }
                    for (c, metrics) in (first..=u32::MAX).zip(values.chunks_exact(N)) {
                        let mut row = [0.0; N];
                        row.copy_from_slice(metrics);
                        table.insert(c, (c, row));
                    }
                }
                Some(last) => {
                    let Some(last) = cid(&last) else {
                        break;
                    };
                    let mut row = [0.0; N];
                    for value in &mut row {
                        let item = items.next().map(|i| loader.doc.resolve(i)).transpose()?;
                        *value = item.and_then(|i| i.as_f64()).unwrap_or(0.0);
                    }
                    table.insert(first, (last, row));
                }
                None => break,
            }
        }
        Ok(Self(table))
    }

    fn get(&self, cid: u32) -> Option<[f64; N]> {
        let (_, (last, metrics)) = self.0.range(..=cid).next_back()?;
        (cid <= *last).then_some(*metrics)
    }
}

fn cid(obj: &PdfObj) -> Option<u32> {
    u32::try_from(obj.as_i64()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_font::resolve_system_font;

    fn make_substituted_gbk_font(program: Arc<EmbeddedFont>) -> OutlineFont {
        let mut widths = BTreeMap::new();
        widths.insert(7716, (7716, [500.0]));
        OutlineFont {
            program: Some(program),
            substituted: true,
            codes: Codes::Composite(Box::new(CompositeCodes {
                cmap: CMap::from_predefined("GBK-EUC-H").expect("GBK-EUC-H"),
                is_embedded: false,
                is_cjk: true,
                ordering: Some("GB1".into()),
                to_unicode: None,
                widths: CidTable(widths),
                default_width: 1000.0,
                vertical: CidTable(BTreeMap::new()),
                default_vertical: [880.0, -1000.0],
                cid_to_gid: None,
            })),
            outlines: RefCell::default(),
            placed: RefCell::default(),
            note: None,
        }
    }

    #[test]
    fn substituted_composite_cjk_space_cid_never_draws_raw_gid() {
        let budget = Budget::default();
        // Test both a TrueType system font (`STHeiti`, where U+2002 may be absent and raw GID
        // 7716 is a Hanzi glyph) and a Serif TrueType font (`Songti`), plus CFF (`Hiragino Sans GB`).
        for family in ["STHeiti-Bold", "Songti", "Hiragino Sans GB"] {
            let Some(sys) = resolve_system_font(family, true, 4) else {
                continue;
            };
            let font = make_substituted_gbk_font(sys);
            let mut glyphs = Vec::new();
            // `<C7B3>` = '浅', `0x20` = ASCII space -> GB1 CID 7716 (U+2002 EN SPACE).
            match &font.codes {
                Codes::Composite(c) => c.decode(&[0xC7, 0xB3, 0x20], &mut glyphs, None),
                Codes::Simple(_) => unreachable!(),
            }
            assert_eq!(glyphs.len(), 2);
            assert_eq!(glyphs[1].id, 7716);
            assert!((glyphs[1].advance - 0.5).abs() < 1e-9);

            // Printable Hanzi draws a real outline.
            let hanzi = font.outline(glyphs[0], &budget).unwrap();
            assert!(
                hanzi.is_some(),
                "expected visible outline for '浅' in {family}"
            );

            // Space CID 7716 must produce NO ink (never raw GID 7716 or tofu box).
            let space = font.outline(glyphs[1], &budget).unwrap();
            assert!(
                space.is_none(),
                "space CID 7716 drew unexpected ink in {family}"
            );
        }
    }

    #[test]
    fn characters_out_of_the_collection_are_told_apart_without_an_embedded_font() {
        let codes = |is_embedded| CompositeCodes {
            cmap: CMap::from_predefined("UniJIS-UTF16-H").expect("UniJIS-UTF16-H"),
            is_embedded,
            is_cjk: true,
            ordering: Some("Japan1".into()),
            to_unicode: None,
            widths: CidTable(BTreeMap::new()),
            default_width: 1000.0,
            vertical: CidTable(BTreeMap::new()),
            default_vertical: [880.0, -1000.0],
            cid_to_gid: None,
        };
        // U+20BB7, and U+1F600 and U+AC00, which are not in Adobe-Japan1.
        let text = [0xD8, 0x42, 0xDF, 0xB7, 0xD8, 0x3D, 0xDE, 0x00, 0xAC, 0x00];
        for (is_embedded, expected) in [
            (true, [13706, 0, 0]),
            (
                false,
                [
                    13706,
                    NOT_IN_COLLECTION | 0x1F600,
                    NOT_IN_COLLECTION | 0xAC00,
                ],
            ),
        ] {
            let (codes, mut glyphs) = (codes(is_embedded), Vec::new());
            codes.decode(&text, &mut glyphs, None);
            let ids: Vec<u32> = glyphs.iter().map(|g| g.id).collect();
            assert_eq!(ids, expected);
            let characters: Vec<_> = glyphs.iter().map(|g| codes.unicode(*g)).collect();
            assert_eq!(
                characters,
                [Some('\u{20BB7}'), Some('\u{1F600}'), Some('가')]
            );
        }
    }

    #[test]
    fn non_embedded_nonsymbolic_truetype_defaults_to_standard_encoding() {
        use crate::codec_bridge::CodecStreamDecoder;
        use nova_parse::PdfDoc;

        let make_doc = |flags: i32| {
            let body = format!(
                "%PDF-1.7\n\
                 1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n\
                 2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n\
                 3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /Font << /F1 4 0 R >> >> >> endobj\n\
                 4 0 obj << /Type /Font /Subtype /TrueType /BaseFont /ArialMT /FontDescriptor 5 0 R >> endobj\n\
                 5 0 obj << /Type /FontDescriptor /FontName /ArialMT /Flags {flags} >> endobj\n\
                 trailer << /Root 1 0 R >>\n%%EOF\n"
            );
            PdfDoc::from_bytes(
                body.into_bytes(),
                Arc::new(CodecStreamDecoder),
                Budget::default(),
            )
            .unwrap()
        };

        // Non-symbolic (/Flags 32) non-embedded TrueType without /Encoding uses StandardEncoding:
        // 0xF1 (\361) -> 'æ' (U+00E6), 0xF9 (\371) -> 'ø' (U+00F8) per ISO 32000-1 Table 114 / Annex D.
        let doc = make_doc(32);
        let loader = ResourceLoader::new(&doc, Budget::default());
        let font_obj = doc.get_object(nova_parse::ObjRef::new(4, 0)).unwrap();
        let font = OutlineFont::load(&loader, font_obj.as_dict().unwrap())
            .unwrap()
            .unwrap();
        let Codes::Simple(chars) = &font.codes else {
            panic!("expected simple font");
        };
        assert_eq!(chars[0xF1].unicode, Some('æ'));
        assert_eq!(chars[0xF9].unicode, Some('ø'));

        // Symbolic (/Flags 4) non-embedded TrueType without /Encoding keeps WinAnsi fallback.
        let sym_doc = make_doc(4);
        let sym_loader = ResourceLoader::new(&sym_doc, Budget::default());
        let sym_obj = sym_doc.get_object(nova_parse::ObjRef::new(4, 0)).unwrap();
        let sym_font = OutlineFont::load(&sym_loader, sym_obj.as_dict().unwrap())
            .unwrap()
            .unwrap();
        let Codes::Simple(sym_chars) = &sym_font.codes else {
            panic!("expected simple font");
        };
        assert_eq!(sym_chars[0xF1].unicode, Some('ñ'));
        assert_eq!(sym_chars[0xF9].unicode, Some('ù'));
    }
}
