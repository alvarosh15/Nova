//! What a reader needs to know about a document besides its pixels: the outline, the links of a
//! page, where its words are, and which pages contain some text.
//!
//! Nothing is painted here. Text comes from running the operators that place glyphs, with the same
//! fonts and the same page matrix as the renderer, so boxes match the image of the page. Every
//! rectangle is `[x, y, width, height]` as fractions of the visible page after `/Rotate`, from its
//! top left corner.
//!
//! Damaged or endless documents give partial answers instead of errors: work is counted, not timed,
//! so that an answer never depends on the speed of the machine.

use crate::content::{Operand, Scanned, ShownText, name, numbers, parse_operand, scan, string};
use crate::image::Image;
use crate::inline_scan;
use crate::ocg::OptionalContent;
use crate::resources::{ResourceLoader, Resources};
use crate::stream::{ContentOutcome, ContentPart, ContentReader};
use crate::text::{Font, Glyph};
use crate::work::WorkMeter;
use crate::{page_matrix, rotated_size};
use nova_core::{Matrix, NovaResult, Point};
use nova_font::{
    CMap, EmbeddedFont, Encoding, StandardEncodingKind, adobe_cid_to_unicode, decode_pdf_font_name,
    glyph_name_to_unicode,
};
use nova_parse::lexer::{is_regular, is_whitespace};
use nova_parse::{
    Lexer, ObjRef, PageInfo, PdfDict, PdfDoc, PdfObj, PdfStream, RefMode, Token, parse_object_from,
};
use std::cell::{Cell, OnceCell, RefCell};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::rc::Rc;
use std::sync::Mutex;

const MAX_OUTLINE_ITEMS: usize = 5_000;
const MAX_OUTLINE_DEPTH: usize = 64;
const MAX_LINKS: usize = 5_000;
const MAX_SPANS: usize = 50_000;
/// Pages whose number can be found from a reference to them.
const MAX_INDEXED_PAGES: usize = 20_000;
/// Nodes and leaves of the page tree visited to number them.
const MAX_PAGE_NODES: usize = 4 * MAX_INDEXED_PAGES;
/// Nodes of the name tree of destinations, and names in it.
const MAX_NAME_NODES: usize = 100_000;
const MAX_NAMES: usize = 500_000;
/// Names that lead to other names.
const MAX_DESTINATION_DEPTH: usize = 8;

const MAX_SEARCHED_PAGES: usize = 2_000;
const MAX_MATCHING_PAGES: usize = 500;
/// Characters of a snippet before and after what was found.
const SNIPPET_BEFORE: usize = 40;
const SNIPPET_AFTER: usize = 60;

/// Work to extract the text of a page, where one unit is about one byte of content.
const PAGE_WORK: u64 = 1 << 26;
const SEARCH_WORK: u64 = 1 << 28;
const GLYPH_WORK: u64 = 8;
const FORM_WORK: u64 = 256;
/// Bytes of a font decoded with a unit of work, and work of those with a program that cannot be
/// used, which may have been very long.
const FONT_BYTES_PER_WORK: usize = 8;
const DAMAGED_FONT_WORK: u64 = 1 << 22;
const PAGE_BASE_WORK: u64 = 4_096;

const MAX_NESTED_FORMS: usize = 64;
const MAX_SAVED_STATES: usize = 1 << 16;
const MAX_OPERANDS: usize = 1024;
const MAX_CMAP_DEPTH: usize = 64;
const MAX_WORD_CHARS: usize = 1_024;
/// Bytes that the fonts, and the text of the pages already searched, are kept from.
const MAX_FONT_BYTES: usize = 64 << 20;
const MAX_TEXT_BYTES: usize = 64 << 20;

/// Horizontal gap, relative to the font size, from which two glyphs belong to different words.
const WORD_GAP: f64 = 0.22;
/// The same in fonts whose words are not separated by a character for the space.
const NARROW_WORD_GAP: f64 = 0.12;
/// Letters for each space, at most, in fonts whose words are separated by it.
const LETTERS_PER_SPACE: usize = 10;
/// Largest `Tc` that is taken as spaced-out letters instead of as a gap between words.
const MAX_TRACKING: f64 = 0.6;
/// How far apart the baselines of a line may be, relative to the height of its words.
const LINE_SLACK: f64 = 0.45;

/// Stands for a glyph that nothing tells the character of.
const UNKNOWN: &str = "\u{FFFD}";

/// Entry of the outline (§12.3.3), in the order in which they are read.
#[derive(Debug, Clone, PartialEq)]
pub struct OutlineItem {
    pub title: String,
    /// From 1. `None` if it leads nowhere in this document.
    pub page: Option<usize>,
    /// From 0.
    pub level: usize,
}

/// Link annotation (§12.5.6.5). It has a page or a URI.
#[derive(Debug, Clone, PartialEq)]
pub struct PageLink {
    pub rect: [f64; 4],
    /// From 1.
    pub page: Option<usize>,
    pub uri: Option<String>,
}

/// Word, or a run of characters of a script that does not separate them.
#[derive(Debug, Clone, PartialEq)]
pub struct TextSpan {
    pub text: String,
    pub rect: [f64; 4],
    /// Position in reading order of the line it is in, from 0.
    pub line: usize,
}

/// Page that contains what was searched for.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchMatch {
    /// From 1.
    pub page: usize,
    pub count: usize,
    /// Text around the first occurrence.
    pub snippet: String,
}

/// Answers questions about a document, and remembers what takes long to find out.
pub(crate) struct Inspector<'a> {
    loader: ResourceLoader<'a>,
    optional_content: OptionalContent,
    pages: OnceCell<HashMap<ObjRef, usize>>,
    destinations: OnceCell<HashMap<Vec<u8>, PdfObj>>,
    fonts: RefCell<HashMap<ObjRef, Option<Rc<TextFont>>>>,
    font_bytes: Cell<usize>,
    texts: RefCell<HashMap<usize, Rc<Searchable>>>,
    text_bytes: Cell<usize>,
}

impl<'a> Inspector<'a> {
    pub(crate) fn new(doc: &'a PdfDoc) -> Self {
        Self {
            loader: ResourceLoader::new(doc, *doc.budget()),
            optional_content: OptionalContent::from_catalog(doc),
            pages: OnceCell::new(),
            destinations: OnceCell::new(),
            fonts: RefCell::default(),
            font_bytes: Cell::new(0),
            texts: RefCell::default(),
            text_bytes: Cell::new(0),
        }
    }

    fn doc(&self) -> &'a PdfDoc {
        self.loader.doc
    }

    /// Resolved entry of a dictionary, null if anything is wrong with it.
    fn get(&self, dict: &PdfDict, key: &str) -> PdfObj {
        self.doc().dict_get(dict, key).unwrap_or_default()
    }

    // ---- Destinations --------------------------------------------------------------------------

    /// Number, from 1, of the page object `r`.
    fn page_number(&self, r: ObjRef) -> Option<usize> {
        self.pages
            .get_or_init(|| self.number_pages())
            .get(&r)
            .copied()
    }

    /// Numbers the first pages of the document.
    fn number_pages(&self) -> HashMap<ObjRef, usize> {
        let total = self.doc().page_count();
        let wanted = total.min(MAX_INDEXED_PAGES);
        let mut numbers = HashMap::new();
        if self.walk_pages(wanted, &mut numbers) == Some(total.min(wanted)) {
            return numbers;
        }
        // Something is wrong with the tree, and only `PdfDoc` knows how it numbers its pages.
        numbers.clear();
        for index in 0..wanted {
            if let Some(r) = self.doc().page(index).ok().and_then(|page| page.obj_ref) {
                numbers.entry(r).or_insert(index + 1);
            }
        }
        numbers
    }

    /// Goes through the leaves of the page tree until `wanted`, and counts them. `None` if the tree
    /// is damaged.
    fn walk_pages(&self, wanted: usize, numbers: &mut HashMap<ObjRef, usize>) -> Option<usize> {
        let doc = self.doc();
        let mut stack = vec![(vec![doc.catalog().get("Pages")?.clone()], 0usize)];
        let mut seen = HashSet::new();
        let mut count = 0;
        for _ in 0..MAX_PAGE_NODES {
            let Some((kids, next)) = stack.last_mut() else {
                return Some(count);
            };
            let Some(kid) = kids.get(*next).cloned() else {
                stack.pop();
                continue;
            };
            *next += 1;
            let key = kid.as_ref();
            let node = doc.resolve(&kid).ok()?;
            let dict = node.as_dict()?;
            let is_node = match self.get(dict, "Type").as_name() {
                Some(b"Page") => false,
                Some(b"Pages") => true,
                _ => dict.contains_key("Kids"),
            };
            if is_node {
                if key.is_some_and(|key| !seen.insert(key)) {
                    return None;
                }
                let PdfObj::Array(kids) = self.get(dict, "Kids") else {
                    return None;
                };
                stack.push((kids, 0));
                continue;
            }
            count += 1;
            if let Some(key) = key {
                numbers.entry(key).or_insert(count);
            }
            if count == wanted {
                // Whether there are more only matters if they were all wanted.
                return Some(count);
            }
        }
        None
    }

    /// Destinations by name: the ones of the catalog and those of its name tree (§12.3.2.3).
    fn named_destinations(&self) -> &HashMap<Vec<u8>, PdfObj> {
        self.destinations.get_or_init(|| {
            let mut found = HashMap::new();
            let catalog = self.doc().catalog();
            let names = self.get(catalog, "Names");
            let root = names.as_dict().and_then(|names| names.get("Dests"));
            let mut waiting: Vec<PdfObj> = root.cloned().into_iter().collect();
            let mut seen = HashSet::new();
            for _ in 0..MAX_NAME_NODES {
                let Some(node) = waiting.pop() else {
                    break;
                };
                if node.as_ref().is_some_and(|r| !seen.insert(r)) {
                    continue;
                }
                let node = self.doc().resolve(&node).unwrap_or_default();
                let Some(node) = node.as_dict() else {
                    continue;
                };
                let pairs = self.get(node, "Names");
                for pair in pairs.as_array().unwrap_or_default().chunks_exact(2) {
                    if found.len() >= MAX_NAMES {
                        return found;
                    }
                    if let Ok(PdfObj::String(name)) = self.doc().resolve(&pair[0]) {
                        found.entry(name).or_insert_with(|| pair[1].clone());
                    }
                }
                let kids = self.get(node, "Kids");
                waiting.extend(kids.as_array().unwrap_or_default().iter().rev().cloned());
            }
            if let Some(old) = self.get(catalog, "Dests").as_dict() {
                for (name, destination) in old.iter().take(MAX_NAMES) {
                    let entry = found.entry(name.to_vec());
                    entry.or_insert_with(|| destination.clone());
                }
            }
            found
        })
    }

    /// Page that a destination leads to, from 1.
    fn destination(&self, destination: &PdfObj) -> Option<usize> {
        let mut current = self.doc().resolve(destination).ok()?;
        for _ in 0..MAX_DESTINATION_DEPTH {
            let next = match &current {
                PdfObj::Array(items) => {
                    return match items.first()? {
                        PdfObj::Ref(r) => self.page_number(*r),
                        // Only valid for other documents, but some producers write the index.
                        index => {
                            let index = usize::try_from(index.as_i64()?).ok()?;
                            (index < self.doc().page_count()).then_some(index + 1)
                        }
                    };
                }
                PdfObj::Name(name) | PdfObj::String(name) => self.named_destinations().get(name)?,
                PdfObj::Dict(dict) => dict.get("D")?,
                _ => return None,
            };
            current = self.doc().resolve(next).ok()?;
        }
        None
    }

    /// Page and URI that the `/Dest` or the `/A` of an outline item or of an annotation lead to.
    fn target(&self, dict: &PdfDict, current: Option<usize>) -> (Option<usize>, Option<String>) {
        if let Some(page) = dict.get("Dest").and_then(|d| self.destination(d)) {
            return (Some(page), None);
        }
        let action = self.get(dict, "A");
        let Some(action) = action.as_dict() else {
            return (None, None);
        };
        match self.get(action, "S").as_name() {
            Some(b"GoTo") => (action.get("D").and_then(|d| self.destination(d)), None),
            Some(b"URI") => {
                let uri = self.get(action, "URI");
                let uri = uri.as_str_bytes().map(text_string);
                let uri = uri.filter(|uri| !uri.is_empty());
                // Often written by hand without the scheme, and useless like that.
                let uri = uri.map(|uri| match uri.starts_with("www.") {
                    true => format!("http://{uri}"),
                    false => uri,
                });
                (None, uri)
            }
            Some(b"Named") => {
                let count = self.doc().page_count();
                let page = match self.get(action, "N").as_name() {
                    Some(b"FirstPage") => Some(1),
                    Some(b"LastPage") => Some(count),
                    Some(b"NextPage") => current.map(|n| n + 1),
                    Some(b"PrevPage") => current.map(|n| n - 1),
                    _ => None,
                };
                (page.filter(|n| (1..=count).contains(n)), None)
            }
            _ => (None, None),
        }
    }

    // ---- Outline and links ---------------------------------------------------------------------

    pub(crate) fn outline(&self) -> Vec<OutlineItem> {
        let mut items = Vec::new();
        let root = self.get(self.doc().catalog(), "Outlines");
        let first = root.as_dict().and_then(|root| root.get("First")).cloned();
        let mut seen = HashSet::new();
        // The next item of each level.
        let mut levels = vec![first];
        while let Some(level) = levels.len().checked_sub(1) {
            let Some(item) = levels[level].take() else {
                levels.pop();
                continue;
            };
            if items.len() >= MAX_OUTLINE_ITEMS {
                break;
            }
            if item.as_ref().is_some_and(|r| !seen.insert(r)) {
                continue;
            }
            let item = self.doc().resolve(&item).unwrap_or_default();
            let Some(item) = item.as_dict() else {
                continue;
            };
            let title = self.get(item, "Title");
            items.push(OutlineItem {
                title: title.as_str_bytes().map(text_string).unwrap_or_default(),
                page: self.target(item, None).0,
                level,
            });
            levels[level] = item.get("Next").cloned();
            if let Some(first) = item.get("First")
                && levels.len() < MAX_OUTLINE_DEPTH
            {
                levels.push(Some(first.clone()));
            }
        }
        items
    }

    pub(crate) fn links(&self, index: usize) -> NovaResult<Vec<PageLink>> {
        const HIDDEN: i64 = 1 << 1;
        const NO_VIEW: i64 = 1 << 5;
        let page = self.doc().page(index)?;
        let place = Place::new(&page);
        let mut links = Vec::new();
        let annotations = self.get(&page.page_dict, "Annots");
        for annotation in annotations.as_array().unwrap_or_default() {
            if links.len() >= MAX_LINKS {
                break;
            }
            let annotation = self.doc().resolve(annotation).unwrap_or_default();
            let Some(dict) = annotation.as_dict() else {
                continue;
            };
            let flags = self.loader.integer(dict, "F").unwrap_or(0);
            if self.get(dict, "Subtype").as_name() != Some(b"Link")
                || flags & (HIDDEN | NO_VIEW) != 0
                || !self.is_visible(dict.get("OC"))
            {
                continue;
            }
            let Some(rect) = self.loader.rect(dict, "Rect") else {
                continue;
            };
            let corners = [(rect.x0, rect.y0), (rect.x1, rect.y1)];
            let corners = corners.map(|(x, y)| place.matrix.transform_point(Point::new(x, y)));
            let Some(rect) = place.fractions(Bounds::of(&corners)) else {
                continue;
            };
            let (page, uri) = self.target(dict, Some(index + 1));
            if page.is_some() || uri.is_some() {
                links.push(PageLink { rect, page, uri });
            }
        }
        Ok(links)
    }

    fn is_visible(&self, oc: Option<&PdfObj>) -> bool {
        oc.is_none_or(|oc| self.optional_content.is_visible(self.doc(), oc))
    }

    // ---- Text ----------------------------------------------------------------------------------

    pub(crate) fn text(&self, index: usize) -> NovaResult<Vec<TextSpan>> {
        Ok(self.page_text(index)?.spans)
    }

    fn page_text(&self, index: usize) -> NovaResult<PageText> {
        let page = self.doc().page(index)?;
        let place = Place::new(&page);
        let mut walker = Walker {
            inspector: self,
            place,
            words: Vec::new(),
            word: None,
            usage: HashMap::new(),
            glyphs: Vec::new(),
            meter: WorkMeter::new(PAGE_WORK),
            forms: HashMap::new(),
            active: Vec::new(),
            shown: 0,
            refused: 0,
            is_over: false,
        };
        let content = walker.read(&page.content_streams);
        let scope = Rc::new(Scope::new(page.resources));
        let state = State {
            ctm: place.matrix,
            text: TextState::default(),
        };
        walker.run(&content, &scope, state);
        walker.finish_word();
        let work = walker.meter.used().min(PAGE_WORK);
        Ok(PageText::new(walker.whole_words(), &place, work))
    }

    /// Font for some content, shared by all the resources that refer to it.
    fn font(&self, font: &PdfObj) -> Option<Rc<TextFont>> {
        let key = font.as_ref();
        if let Some(known) = key.and_then(|key| self.fonts.borrow().get(&key).cloned()) {
            return known;
        }
        let before = self.loader.decoded();
        let mut loaded = TextFont::load(&self.loader, font);
        let decoded = self.loader.decoded() - before;
        if let Some(font) = &mut loaded {
            font.work += (decoded / FONT_BYTES_PER_WORK) as u64;
        }
        let loaded = loaded.map(Rc::new);
        if let Some(key) = key {
            let mut bytes = self.font_bytes.get() + decoded;
            let mut fonts = self.fonts.borrow_mut();
            if bytes > MAX_FONT_BYTES {
                bytes -= self.font_bytes.get();
                fonts.clear();
            }
            self.font_bytes.set(bytes);
            fonts.insert(key, loaded.clone());
        }
        loaded
    }

    // ---- Search --------------------------------------------------------------------------------

    pub(crate) fn search(&self, query: &str) -> Vec<SearchMatch> {
        let query = Text::of([query].into_iter()).lower;
        let mut matches = Vec::new();
        if query.is_empty() {
            return matches;
        }
        let mut work = 0;
        for index in 0..self.doc().page_count().min(MAX_SEARCHED_PAGES) {
            if work >= SEARCH_WORK || matches.len() >= MAX_MATCHING_PAGES {
                break;
            }
            let Some(page) = self.searchable(index) else {
                work += PAGE_BASE_WORK;
                continue;
            };
            work += page.work + PAGE_BASE_WORK;
            // The first of those with most occurrences.
            let texts = page.texts.iter().rev();
            let count = |text: &Text| text.lower.matches(&query).count();
            let best = texts.map(|text| (count(text), text));
            if let Some((count, text)) = best.max_by_key(|(count, _)| *count)
                && count > 0
            {
                matches.push(SearchMatch {
                    page: index + 1,
                    count,
                    snippet: text.snippet(&query),
                });
            }
        }
        matches
    }

    fn searchable(&self, index: usize) -> Option<Rc<Searchable>> {
        if let Some(known) = self.texts.borrow().get(&index) {
            return Some(Rc::clone(known));
        }
        let page = Rc::new(Searchable::new(&self.page_text(index).ok()?));
        let bytes = self.text_bytes.get() + page.byte_size();
        if bytes <= MAX_TEXT_BYTES {
            self.text_bytes.set(bytes);
            self.texts.borrow_mut().insert(index, Rc::clone(&page));
        }
        Some(page)
    }
}

// ---- Geometry -------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Bounds {
    min: Point,
    max: Point,
}

impl Bounds {
    fn of(points: &[Point]) -> Self {
        let mut bounds = Self {
            min: Point::new(f64::INFINITY, f64::INFINITY),
            max: Point::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
        };
        for p in points {
            bounds.min = Point::new(bounds.min.x.min(p.x), bounds.min.y.min(p.y));
            bounds.max = Point::new(bounds.max.x.max(p.x), bounds.max.y.max(p.y));
        }
        bounds
    }

    fn add(&mut self, other: Self) {
        *self = Self::of(&[self.min, self.max, other.min, other.max]);
    }
}

/// Where the visible part of a page is.
#[derive(Clone, Copy)]
struct Place {
    /// Default user space to the page as it is seen, with row 0 at the top and the same units.
    matrix: Matrix,
    width: f64,
    height: f64,
}

impl Place {
    fn new(page: &PageInfo) -> Self {
        let (width, height) = rotated_size(page);
        Self {
            matrix: page_matrix(page.crop_box, page.rotate.into(), 1.0),
            width,
            height,
        }
    }

    /// `[x, y, width, height]` as fractions of the page. `None` for what is out of sight.
    fn fractions(&self, b: Bounds) -> Option<[f64; 4]> {
        let (x0, x1) = (b.min.x / self.width, b.max.x / self.width);
        let (y0, y1) = (b.min.y / self.height, b.max.y / self.height);
        // Comparisons fail for what is not a number.
        let is_seen = x0 < 1.0 && x1 > 0.0 && y0 < 1.0 && y1 > 0.0;
        is_seen.then(|| {
            let (x0, y0) = (x0.max(0.0), y0.max(0.0));
            [x0, y0, x1.min(1.0) - x0, y1.min(1.0) - y0]
        })
    }
}

fn dot(a: Point, b: Point) -> f64 {
    a.x * b.x + a.y * b.y
}

fn minus(a: Point, b: Point) -> Point {
    Point::new(a.x - b.x, a.y - b.y)
}

/// `p` moved by `times` a vector.
fn moved(p: Point, by: Point, times: f64) -> Point {
    Point::new(p.x + by.x * times, p.y + by.y * times)
}

/// What a matrix makes of a vector.
fn turned(m: Matrix, x: f64, y: f64) -> Point {
    Point::new(m.a * x + m.c * y, m.b * x + m.d * y)
}

// ---- Fonts ----------------------------------------------------------------------------------------

/// What tells the characters of the codes of a font.
enum Characters {
    /// By code. The ones that are not known are [`UNKNOWN`].
    Simple(Vec<Box<str>>),
    Composite(Box<CidCharacters>),
}

struct CidCharacters {
    encoding: CMap,
    to_unicode: Option<CMap>,
    /// Character collection of the CIDs.
    ordering: String,
    /// Where the font program is. Empty if it cannot be used.
    descriptor: PdfDict,
    /// Glyph indices by CID, two bytes each.
    cid_to_gid: Option<Vec<u8>>,
    /// The embedded program, for when nothing else helps.
    program: OnceCell<Option<Program>>,
}

struct TextFont {
    font: Font,
    characters: Characters,
    /// For a font size of 1. The descent is negative.
    ascent: f64,
    descent: f64,
    /// Size of the letters for a font size of 1. Only that of Type 3 fonts may be another.
    em: f64,
    /// Work of loading it.
    work: u64,
}

impl TextFont {
    fn load(loader: &ResourceLoader<'_>, object: &PdfObj) -> Option<Self> {
        let font = Font::load(loader, object).ok()?;
        let object = loader.doc.resolve(object).ok()?;
        let dict = object.as_dict()?;
        let get = |dict: &PdfDict, key: &str| loader.doc.dict_get(dict, key).unwrap_or_default();
        if matches!(font, Font::Type3(_)) {
            let (ascent, descent) = type3_extent(loader, dict, &font);
            return Some(Self {
                characters: Characters::Simple(simple_characters(loader, dict, None)),
                font,
                ascent,
                descent,
                em: ascent - descent,
                work: 0,
            });
        }
        let is_damaged = matches!(&font, Font::Outline(font) if font.note.is_some());
        let to_unicode = get(dict, "ToUnicode");
        let is_composite = get(dict, "Subtype").as_name() == Some(b"Type0");
        let (characters, descriptor) = if is_composite {
            let descendants = get(dict, "DescendantFonts");
            let descendant = match descendants.as_array().and_then(<[PdfObj]>::first) {
                Some(first) => loader.doc.resolve(first).ok()?,
                None => descendants,
            };
            let descendant = descendant.as_dict()?;
            let descriptor = get(descendant, "FontDescriptor");
            let descriptor = descriptor.as_dict().cloned().unwrap_or_default();
            let encoding = get(dict, "Encoding");
            // The same that the font does with one that it does not know.
            let encoding_cmap = read_cmap(loader, &encoding, 0).unwrap_or_else(|| {
                let is_vertical = encoding.as_name().is_some_and(|n| n.ends_with(b"V"));
                match is_vertical {
                    true => CMap::identity_v(),
                    false => CMap::identity_h(),
                }
            });
            let system = get(descendant, "CIDSystemInfo");
            let ordering = system.as_dict().map(|system| get(system, "Ordering"));
            let ordering = ordering.as_ref().and_then(PdfObj::as_str_bytes);
            let ordering = String::from_utf8_lossy(ordering.unwrap_or_default()).into_owned();
            let cid_to_gid = match get(descendant, "CIDToGIDMap") {
                PdfObj::Stream(map) => loader.decode(&map).ok(),
                _ => None,
            };
            let characters = Characters::Composite(Box::new(CidCharacters {
                encoding: encoding_cmap,
                to_unicode: read_cmap(loader, &to_unicode, 0),
                ordering,
                descriptor: match is_damaged {
                    true => PdfDict::new(),
                    false => descriptor.clone(),
                },
                cid_to_gid,
                program: OnceCell::new(),
            }));
            (characters, descriptor)
        } else {
            let descriptor = get(dict, "FontDescriptor");
            let descriptor = descriptor.as_dict().cloned().unwrap_or_default();
            let program = (!is_damaged).then_some(&descriptor);
            let characters = simple_characters(loader, dict, program);
            (Characters::Simple(characters), descriptor)
        };
        // Many descriptors have zeros, or values in other units.
        let metric = |key: &str| loader.number(&descriptor, key).unwrap_or(0.0).abs() / 1000.0;
        let (ascent, descent) = (metric("Ascent"), metric("Descent"));
        Some(Self {
            font,
            characters,
            ascent: match (0.4..=2.0).contains(&ascent) {
                true => ascent.clamp(0.6, 1.1),
                false => 0.8,
            },
            descent: match (0.01..=1.0).contains(&descent) {
                true => -descent.min(0.4),
                false => -0.2,
            },
            em: 1.0,
            work: if is_damaged { DAMAGED_FONT_WORK } else { 0 },
        })
    }

    /// Calls `f` with each glyph of a string and its characters.
    fn for_each(
        &self,
        loader: &ResourceLoader<'_>,
        bytes: &[u8],
        glyphs: &[Glyph],
        mut f: impl FnMut(&Glyph, &str),
    ) {
        match &self.characters {
            Characters::Simple(characters) => {
                for glyph in glyphs {
                    f(glyph, &characters[glyph.id as usize & 0xFF]);
                }
            }
            Characters::Composite(c) => {
                let mut rest = bytes;
                for glyph in glyphs {
                    // `glyphs` come from the same codes.
                    let Some((code, length)) = c.encoding.next_code(rest) else {
                        return;
                    };
                    rest = rest.get(usize::from(length.max(1))..).unwrap_or_default();
                    let characters = c.characters(loader, code, length, glyph.id);
                    f(glyph, characters.as_deref().unwrap_or(UNKNOWN));
                }
            }
        }
    }
}

impl CidCharacters {
    fn characters(
        &self,
        loader: &ResourceLoader<'_>,
        code: u32,
        length: u8,
        cid: u32,
    ) -> Option<String> {
        let given = self.to_unicode.as_ref();
        let given = given.and_then(|cmap| cmap.lookup_unicode(code, length));
        given
            .and_then(|text| clean(&text))
            // The codes of some predefined CMaps are Unicode.
            .or_else(|| clean(&self.encoding.lookup_unicode(code, length)?))
            .or_else(|| {
                let c = adobe_cid_to_unicode(&self.ordering, cid)?;
                clean(c.encode_utf8(&mut [0; 4]))
            })
            .or_else(|| {
                let program = self.program.get_or_init(|| {
                    let program = Program::load(loader, &self.descriptor)?;
                    Some(program)
                });
                let program = program.as_ref()?;
                let gid = match &self.cid_to_gid {
                    Some(map) => {
                        let at = usize::try_from(cid).ok()?.checked_mul(2)?;
                        let pair = map.get(at..)?.first_chunk()?;
                        u16::from_be_bytes(*pair)
                    }
                    None => program.font.glyph_id_for_cid(u16::try_from(cid).ok()?)?,
                };
                program.characters(gid)
            })
    }
}

/// Embedded font program, to find out the characters of its glyphs.
struct Program {
    font: EmbeddedFont,
    /// First character of each glyph according to the tables of the font.
    by_glyph: OnceCell<HashMap<u16, char>>,
}

impl Program {
    fn load(loader: &ResourceLoader<'_>, descriptor: &PdfDict) -> Option<Self> {
        let keys = ["FontFile", "FontFile2", "FontFile3"];
        let key = keys.iter().find(|key| descriptor.contains_key(key))?;
        let PdfObj::Stream(stream) = loader.doc.dict_get(descriptor, key).ok()? else {
            return None;
        };
        let font = EmbeddedFont::parse(&loader.decode(&stream).ok()?).ok()?;
        Some(Self {
            font,
            by_glyph: OnceCell::new(),
        })
    }

    fn characters(&self, gid: u16) -> Option<String> {
        if gid == 0 {
            return None;
        }
        let by_glyph = self.by_glyph.get_or_init(|| {
            let mut found = HashMap::new();
            // The private ones that symbolic fonts have say nothing.
            let is_usable = |c: &char| !c.is_control() && !('\u{E000}'..='\u{F8FF}').contains(c);
            for c in (' '..='\u{FFFF}').filter(is_usable) {
                if let Some(gid) = self.font.glyph_id_for_unicode(c) {
                    found.entry(gid).or_insert(c);
                }
            }
            found
        });
        if let Some(c) = by_glyph.get(&gid) {
            return clean(c.encode_utf8(&mut [0; 4]));
        }
        let name = match &self.font {
            EmbeddedFont::TrueType(font) => font.glyph_name(gid).map(str::to_owned),
            EmbeddedFont::Cff(font) => font.glyph_name(gid),
            EmbeddedFont::Type1(font) => font.glyph_name(gid).map(str::to_owned),
        };
        clean(&glyph_name_to_unicode(&name?)?)
    }

    /// Characters of a code in the encoding that the program brings.
    fn of_code(&self, code: u8) -> Option<String> {
        match &self.font {
            EmbeddedFont::Type1(font) => {
                clean(&glyph_name_to_unicode(font.glyph_name_for_code(code)?)?)
            }
            EmbeddedFont::Cff(font) => self.characters(font.glyph_id_for_code(code)),
            EmbeddedFont::TrueType(font) => {
                let gid = font.glyph_id_for_symbol_code(code);
                self.characters(gid.or_else(|| font.glyph_id_for_mac_roman(code))?)
            }
        }
    }
}

/// Characters of each code of a font of single-byte ones: from `/ToUnicode`, the names of its
/// glyphs, the encoding of the program embedded in `descriptor` or, as a last resort, the usual
/// encoding.
fn simple_characters(
    loader: &ResourceLoader<'_>,
    dict: &PdfDict,
    descriptor: Option<&PdfDict>,
) -> Vec<Box<str>> {
    let get = |dict: &PdfDict, key: &str| loader.doc.dict_get(dict, key).unwrap_or_default();
    let to_unicode = read_cmap(loader, &get(dict, "ToUnicode"), 0);
    let standard = |name: &PdfObj| {
        let name = String::from_utf8_lossy(name.as_name()?);
        StandardEncodingKind::from_pdf_name(&name)
    };
    let mut encoding = Encoding::default();
    let value = get(dict, "Encoding");
    encoding.base = standard(&value);
    if let Some(value) = value.as_dict() {
        encoding.base = standard(&get(value, "BaseEncoding"));
        let mut code = 0i64;
        for item in get(value, "Differences").as_array().unwrap_or_default() {
            match loader.doc.resolve(item).unwrap_or_default() {
                PdfObj::Name(name) => {
                    if let Ok(code) = u8::try_from(code) {
                        encoding.set_difference(code, String::from_utf8_lossy(&name));
                    }
                    code = code.saturating_add(1);
                }
                other => code = other.as_i64().unwrap_or(code),
            }
        }
    }
    if encoding.base.is_none() {
        let font = get(dict, "BaseFont");
        let font = decode_pdf_font_name(font.as_name().unwrap_or_default(), None);
        if font.contains("Symbol") {
            encoding.base = Some(StandardEncodingKind::Symbol);
        } else if font.contains("Dingbats") {
            encoding.base = Some(StandardEncodingKind::ZapfDingbats);
        }
    }
    let program = OnceCell::new();
    let usual = encoding.base.unwrap_or(StandardEncodingKind::WinAnsi);
    let of_code = |code: u8| -> Option<String> {
        let to_unicode = to_unicode.as_ref();
        let given = to_unicode.and_then(|cmap| {
            // Some producers write the codes of these fonts with two bytes.
            let text = cmap.lookup_unicode(code.into(), 1);
            clean(&text.or_else(|| cmap.lookup_unicode(code.into(), 2))?)
        });
        if given.is_some() {
            return given;
        }
        if let Some(name) = encoding.glyph_name(code)
            && let Some(text) = glyph_name_to_unicode(name).and_then(|text| clean(&text))
        {
            return Some(text);
        }
        if encoding
            .differences
            .get(&code)
            .is_some_and(|n| n == ".notdef")
            && code != b' '
        {
            return None;
        }
        let program = program.get_or_init(|| Program::load(loader, descriptor?));
        if let Some(text) = program.as_ref().and_then(|program| program.of_code(code)) {
            return Some(text);
        }
        let name = usual.glyph_name(code)?;
        clean(&glyph_name_to_unicode(name)?)
    };
    let characters = (0..=255u8).map(|code| of_code(code).unwrap_or_else(|| UNKNOWN.into()));
    characters.map(String::into_boxed_str).collect()
}

/// Ascent and descent of a Type 3 font for a font size of 1.
fn type3_extent(loader: &ResourceLoader<'_>, dict: &PdfDict, font: &Font) -> (f64, f64) {
    let Font::Type3(type3) = font else {
        return (0.8, -0.2);
    };
    // Letters are about half as wide as their size.
    let codes: Vec<u8> = (0..=255).collect();
    let mut glyphs = Vec::new();
    font.decode(&codes, &mut glyphs);
    let widths = glyphs.iter().map(|g| g.advance.abs());
    let widths: Vec<f64> = widths.filter(|w| *w > 0.0 && w.is_finite()).collect();
    let size = match widths.len() {
        0 => 1.0,
        count => 2.0 * widths.iter().sum::<f64>() / count as f64,
    };
    if let Some(bbox) = loader.rect(dict, "FontBBox") {
        let (a, b) = (bbox.y0 * type3.matrix.d, bbox.y1 * type3.matrix.d);
        let (descent, ascent) = (a.min(b), a.max(b));
        // Boxes may be empty, or have nothing to do with the glyphs.
        if ascent > 0.0 && (0.3 * size..=3.0 * size).contains(&(ascent - descent)) {
            return (ascent, descent.clamp(-ascent, 0.0));
        }
    }
    (0.8 * size, -0.2 * size)
}

/// CMap given by name or as a stream, with the one it is based on. `None` if it cannot be used.
fn read_cmap(loader: &ResourceLoader<'_>, object: &PdfObj, depth: usize) -> Option<CMap> {
    let mut visited = Vec::new();
    let mut total_decoded = 0usize;
    read_cmap_inner(loader, object, depth, &mut visited, &mut total_decoded)
}

fn read_cmap_inner(
    loader: &ResourceLoader<'_>,
    object: &PdfObj,
    depth: usize,
    visited: &mut Vec<ObjRef>,
    total_decoded: &mut usize,
) -> Option<CMap> {
    if depth > MAX_CMAP_DEPTH {
        return None;
    }
    let obj_ref = object.as_ref();
    if let Some(r) = obj_ref {
        if visited.contains(&r) {
            return None;
        }
        visited.push(r);
    }
    let result = match loader.doc.resolve(object).ok()? {
        PdfObj::Name(name) => CMap::from_predefined(&String::from_utf8_lossy(&name)),
        PdfObj::Stream(stream) => {
            let mut cmap = {
                let data = loader.decode(&stream).ok()?;
                *total_decoded = total_decoded.saturating_add(data.len());
                if *total_decoded > loader.budget.max_stream_output_bytes {
                    return None;
                }
                CMap::parse(&data, &loader.budget).ok()?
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
            Some(cmap)
        }
        _ => None,
    };
    if obj_ref.is_some() {
        visited.pop();
    }
    result
}

/// Ideographs of the radicals from U+2F00 on, which look the same. The tables of the Japanese and
/// Chinese collections prefer the radicals, and nobody writes them to search.
const RADICALS: &str = "\
    一丨丶丿乙亅二亠人儿入八冂冖冫几凵刀力勹匕匚匸十卜卩厂厶又口囗土士夂夊夕大女子宀寸小尢\
    尸屮山巛工己巾干幺广廴廾弋弓彐彡彳心戈戶手支攴文斗斤方无日曰月木欠止歹殳毋比毛氏气水火\
    爪父爻爿片牙牛犬玄玉瓜瓦甘生用田疋疒癶白皮皿目矛矢石示禸禾穴立竹米糸缶网羊羽老而耒耳聿\
    肉臣自至臼舌舛舟艮色艸虍虫血行衣襾見角言谷豆豕豸貝赤走足身車辛辰辵邑酉釆里金長門阜隶隹\
    雨靑非面革韋韭音頁風飛食首香馬骨高髟鬥鬯鬲鬼魚鳥鹵鹿麥麻黃黍黑黹黽鼎鼓鼠鼻齊齒龍龜龠";

/// Characters as they are searched for: without invisible ones, and with ligatures as their
/// letters. White space becomes a single space. `None` if nothing is left.
fn clean(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\u{FB00}' => out.push_str("ff"),
            '\u{FB01}' => out.push_str("fi"),
            '\u{FB02}' => out.push_str("fl"),
            '\u{FB03}' => out.push_str("ffi"),
            '\u{FB04}' => out.push_str("ffl"),
            '\u{FB05}' | '\u{FB06}' => out.push_str("st"),
            // It is only shown where a line is broken.
            '\u{AD}' => out.push('-'),
            '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}' | '\u{FEFF}' => {}
            '\u{FFFD}' | '\u{FFFE}' | '\u{FFFF}' => {}
            '\u{2F00}'..='\u{2FD5}' => out.extend(RADICALS.chars().nth(c as usize - 0x2F00)),
            c if c.is_whitespace() => out.push(' '),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        return (!out.is_empty()).then(|| " ".into());
    }
    Some(trimmed.to_owned())
}

// ---- Content --------------------------------------------------------------------------------------

/// Resources with what has already been found in them, by name.
struct Scope {
    resources: Resources,
    fonts: RefCell<HashMap<Vec<u8>, Option<Rc<TextFont>>>>,
    /// Whether optional content is visible.
    visible: RefCell<HashMap<Vec<u8>, bool>>,
}

impl Scope {
    fn new(resources: PdfDict) -> Self {
        Self {
            resources: Resources::new(resources),
            fonts: RefCell::default(),
            visible: RefCell::default(),
        }
    }
}

#[derive(Clone)]
struct TextState {
    font: Option<Rc<TextFont>>,
    size: f64,
    char_space: f64,
    word_space: f64,
    h_scale: f64,
    leading: f64,
    rise: f64,
    tm: Matrix,
    tlm: Matrix,
}

impl Default for TextState {
    fn default() -> Self {
        Self {
            font: None,
            size: 0.0,
            char_space: 0.0,
            word_space: 0.0,
            h_scale: 1.0,
            leading: 0.0,
            rise: 0.0,
            tm: Matrix::IDENTITY,
            tlm: Matrix::IDENTITY,
        }
    }
}

impl TextState {
    fn advance(&mut self, x: f64, y: f64) {
        self.tm = Matrix::new(1.0, 0.0, 0.0, 1.0, x, y).concat(self.tm);
    }

    fn next_line(&mut self, x: f64, y: f64) {
        self.tlm = Matrix::new(1.0, 0.0, 0.0, 1.0, x, y).concat(self.tlm);
        self.tm = self.tlm;
    }
}

/// The part of the graphics state that says where text goes.
#[derive(Clone)]
struct State {
    ctm: Matrix,
    text: TextState,
}

/// One content stream while it runs.
struct Run {
    scope: Rc<Scope>,
    state: State,
    saved: Vec<State>,
    /// Whether each marked content that is open hides what is in it, and how many do.
    marked: Vec<bool>,
    hidden: usize,
}

struct Form {
    matrix: Matrix,
    /// Without its own resources, it uses those of the content that shows it.
    scope: Option<Rc<Scope>>,
    content: Vec<u8>,
    /// Known to show no text, so there is no need to run it again.
    is_silent: Cell<bool>,
}

/// Word in the page as it is seen.
struct Word {
    text: String,
    bounds: Bounds,
    /// Ends of the baseline, and its direction.
    start: Point,
    end: Point,
    along: Point,
    /// Where the last glyph added starts.
    last: Point,
    em: f64,
    /// Space that `Tc` adds after the last glyph.
    tracking: f64,
    /// Identifies the font.
    font: usize,
    /// Whether there is only a narrow gap between the previous word and this one, so they may be the
    /// same.
    is_close: bool,
}

/// A glyph about to be added to a word.
struct Letter<'t> {
    text: &'t str,
    bounds: Bounds,
    start: Point,
    end: Point,
    along: Point,
    em: f64,
    tracking: f64,
    font: usize,
}

/// Spaces and other characters shown with a font.
#[derive(Default)]
struct Usage {
    spaces: usize,
    letters: usize,
}

/// Runs the content of a page to find its words.
struct Walker<'i, 'a> {
    inspector: &'i Inspector<'a>,
    place: Place,
    words: Vec<Word>,
    word: Option<Word>,
    /// By font, identified as in the words.
    usage: HashMap<usize, Usage>,
    glyphs: Vec<Glyph>,
    meter: WorkMeter,
    /// `None` for what is not a form that can be used.
    forms: HashMap<ObjRef, Option<Rc<Form>>>,
    /// Forms that are running.
    active: Vec<ObjRef>,
    /// Text-showing operators run so far, and forms that were not run because they were already
    /// running or nested too deep.
    shown: u64,
    refused: u64,
    /// Set when the page needs more work than allowed or has too many words. What was found until
    /// then stays.
    is_over: bool,
}

impl Walker<'_, '_> {
    /// Counts some work, and says whether there is any left.
    fn spend(&mut self, units: u64) -> bool {
        self.is_over |= self.meter.charge(units).is_err();
        !self.is_over
    }

    /// Contents of some streams, one after another, up to the work that is left.
    fn read(&self, streams: &[PdfStream]) -> Vec<u8> {
        let loader = &self.inspector.loader;
        let parts = streams.iter().map(|s| ContentPart::new(loader, s));
        let outcome = Mutex::new(ContentOutcome::default());
        let reader = ContentReader::new(loader.doc, parts.collect(), false, &outcome);
        let mut content = Vec::new();
        let limit = PAGE_WORK.saturating_sub(self.meter.used());
        // The reader goes on after what is damaged.
        let _ = reader.take(limit).read_to_end(&mut content);
        content
    }

    /// Runs a content stream.
    fn run(&mut self, content: &[u8], scope: &Rc<Scope>, state: State) {
        if !self.spend(content.len() as u64) {
            return;
        }
        let mut run = Run {
            scope: Rc::clone(scope),
            state,
            saved: Vec::new(),
            marked: Vec::new(),
            hidden: 0,
        };
        let budget = self.inspector.loader.budget;
        let mut operands: Vec<Operand<'_>> = Vec::new();
        let push = |operands: &mut Vec<_>, operand| {
            if operands.len() >= MAX_OPERANDS {
                operands.drain(..MAX_OPERANDS / 2);
            }
            operands.push(operand);
        };
        let mut lexer = Lexer::new(content);
        loop {
            // Most tokens are read here.
            let mut at = lexer.pos();
            while let Some((scanned, next)) = scan(content, at) {
                match scanned {
                    Scanned::Operand(operand) => push(&mut operands, operand),
                    Scanned::Operator(b"BI") => break,
                    Scanned::Operator(operator) => {
                        // What is wrong with an operator is reported by who paints the page.
                        let _ = self.operator(&mut run, operator, &operands);
                        operands.clear();
                        if self.is_over {
                            return;
                        }
                    }
                }
                at = next;
            }
            lexer.set_pos(at);
            let token = match lexer.next_token() {
                Ok(token) => token,
                Err(_) => {
                    if lexer.pos() <= at {
                        lexer.set_pos(at + 1);
                    }
                    if lexer.pos() >= content.len() {
                        return;
                    }
                    continue;
                }
            };
            let operand = match token {
                Token::Eof => return,
                Token::Keyword(b"true") => PdfObj::Bool(true),
                Token::Keyword(b"false") => PdfObj::Bool(false),
                Token::Keyword(b"null") => PdfObj::Null,
                Token::Keyword(operator) => {
                    match operator {
                        b"BI" => self.skip_image(&run, &mut lexer),
                        _ => _ = self.operator(&mut run, operator, &operands),
                    }
                    operands.clear();
                    if self.is_over {
                        return;
                    }
                    continue;
                }
                Token::ArrayEnd | Token::DictEnd => continue,
                first => match parse_operand(&mut lexer, first, &budget, false) {
                    Ok(object) => object,
                    Err(_) => continue,
                },
            };
            push(&mut operands, Operand::Object(operand));
        }
    }

    fn operator(&mut self, run: &mut Run, operator: &[u8], args: &[Operand<'_>]) -> NovaResult<()> {
        let text = &mut run.state.text;
        match operator {
            b"q" => {
                if run.saved.len() < MAX_SAVED_STATES {
                    run.saved.push(run.state.clone());
                }
            }
            b"Q" => {
                if let Some(state) = run.saved.pop() {
                    run.state = state;
                }
            }
            b"cm" => {
                let [a, b, c, d, e, f] = numbers(args)?;
                run.state.ctm = Matrix::new(a, b, c, d, e, f).concat(run.state.ctm);
            }
            b"gs" => {
                let doc = self.inspector.doc();
                let entry = run.scope.resources.entry(doc, "ExtGState", name(args)?)?;
                let params = doc.resolve(&entry)?;
                let font = params.as_dict().map(|p| self.inspector.get(p, "Font"));
                if let Some(PdfObj::Array(font)) = font
                    && let [font, size] = font.as_slice()
                {
                    text.font = self.inspector.font(font);
                    text.size = doc.resolve(size)?.as_f64().unwrap_or(0.0);
                }
            }
            b"Do" => self.external_object(run, name(args)?)?,
            b"BT" => {
                text.tm = Matrix::IDENTITY;
                text.tlm = Matrix::IDENTITY;
            }
            b"Tc" => [text.char_space] = numbers(args)?,
            b"Tw" => [text.word_space] = numbers(args)?,
            b"Tz" => text.h_scale = numbers::<1>(args)?[0] / 100.0,
            b"TL" => [text.leading] = numbers(args)?,
            b"Ts" => [text.rise] = numbers(args)?,
            b"Tf" => {
                [text.size] = numbers(args)?;
                let font = args.len().checked_sub(2).and_then(|i| args[i].name());
                text.font = font.and_then(|font| self.named_font(&run.scope, font));
            }
            b"Td" => {
                let [x, y] = numbers(args)?;
                text.next_line(x, y);
            }
            b"TD" => {
                let [x, y] = numbers(args)?;
                text.leading = -y;
                text.next_line(x, y);
            }
            b"Tm" => {
                let [a, b, c, d, e, f] = numbers(args)?;
                text.tm = Matrix::new(a, b, c, d, e, f);
                text.tlm = text.tm;
            }
            b"T*" => text.next_line(0.0, -text.leading),
            b"Tj" => self.show(run, string(args)?),
            b"'" => {
                text.next_line(0.0, -text.leading);
                self.show(run, string(args)?);
            }
            b"\"" => {
                let shown = string(args)?;
                [text.word_space, text.char_space] = numbers(&args[..args.len() - 1])?;
                text.next_line(0.0, -text.leading);
                self.show(run, shown);
            }
            b"TJ" => {
                for item in args.last().and_then(Operand::shown).into_iter().flatten() {
                    match item {
                        ShownText::Text(bytes) => self.show(run, bytes),
                        ShownText::Gap(gap) => {
                            let text = &mut run.state.text;
                            let distance = -gap / 1000.0 * text.size;
                            match text.font.as_ref().is_some_and(|f| f.font.is_vertical()) {
                                true => text.advance(0.0, distance),
                                false => text.advance(distance * text.h_scale, 0.0),
                            }
                        }
                    }
                }
            }
            b"BMC" => run.marked.push(false),
            b"BDC" => {
                let hides = self.hides_content(run, args);
                run.marked.push(hides);
                run.hidden += usize::from(hides);
            }
            b"EMC" => {
                if run.marked.pop() == Some(true) {
                    run.hidden -= 1;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Whether marked content belongs to optional content that is not visible.
    fn hides_content(&self, run: &Run, args: &[Operand<'_>]) -> bool {
        let [.., tag, properties] = args else {
            return false;
        };
        if tag.name() != Some(b"OC") {
            return false;
        }
        let Some(name) = properties.name() else {
            return false;
        };
        if let Some(visible) = run.scope.visible.borrow().get(name) {
            return !visible;
        }
        let entry = run
            .scope
            .resources
            .entry(self.inspector.doc(), "Properties", name);
        let visible = self.inspector.is_visible(entry.ok().as_ref());
        let mut known = run.scope.visible.borrow_mut();
        known.insert(name.to_vec(), visible);
        !visible
    }

    fn named_font(&mut self, scope: &Scope, name: &[u8]) -> Option<Rc<TextFont>> {
        if let Some(known) = scope.fonts.borrow().get(name) {
            return known.clone();
        }
        let entry = scope.resources.entry(self.inspector.doc(), "Font", name);
        let font = entry.ok().and_then(|entry| self.inspector.font(&entry));
        // It counts even if it was loaded for another page, so that the answer is always the same.
        self.spend(font.as_ref().map_or(0, |font| font.work));
        scope.fonts.borrow_mut().insert(name.to_vec(), font.clone());
        font
    }

    fn external_object(&mut self, run: &Run, name: &[u8]) -> NovaResult<()> {
        if !self.spend(FORM_WORK) || run.hidden > 0 {
            return Ok(());
        }
        let doc = self.inspector.doc();
        let object = run.scope.resources.entry(doc, "XObject", name)?;
        // Streams are always indirect objects.
        let Some(key) = object.as_ref() else {
            return Ok(());
        };
        if self.active.len() >= MAX_NESTED_FORMS || self.active.contains(&key) {
            self.refused += 1;
            return Ok(());
        }
        let form = match self.forms.get(&key) {
            Some(known) => known.clone(),
            None => {
                let form = self.form(key).map(Rc::new);
                self.forms.insert(key, form.clone());
                form
            }
        };
        let Some(form) = form.filter(|form| !form.is_silent.get()) else {
            return Ok(());
        };
        let mut state = run.state.clone();
        state.ctm = form.matrix.concat(state.ctm);
        let scope = form.scope.as_ref().unwrap_or(&run.scope);
        let before = (self.shown, self.refused);
        self.active.push(key);
        self.run(&form.content, scope, state);
        self.active.pop();
        // What was refused may show text when it is reached in another way.
        if before == (self.shown, self.refused) && !self.is_over {
            form.is_silent.set(true);
        }
        Ok(())
    }

    fn form(&self, key: ObjRef) -> Option<Form> {
        let inspector = self.inspector;
        let object = inspector.doc().resolve_ref(key).ok()?;
        let stream = object.as_stream()?;
        let subtype = inspector.get(&stream.dict, "Subtype");
        if subtype.as_name() != Some(b"Form") || !inspector.is_visible(stream.dict.get("OC")) {
            return None;
        }
        let resources = inspector.get(&stream.dict, "Resources");
        let resources = resources.as_dict().cloned();
        Some(Form {
            matrix: inspector.loader.matrix(&stream.dict, "Matrix"),
            scope: resources.map(|dict| Rc::new(Scope::new(dict))),
            content: self.read(std::slice::from_ref(stream)),
            is_silent: Cell::new(false),
        })
    }

    /// Goes to the end of an inline image, whose `BI` has been read.
    fn skip_image(&mut self, run: &Run, lexer: &mut Lexer<'_>) {
        let loader = &self.inspector.loader;
        let mut dict = PdfDict::new();
        loop {
            match lexer.next_token() {
                Ok(Token::Keyword(b"ID")) => break,
                Ok(Token::Name(key)) => {
                    let value = match lexer.next_token() {
                        Ok(Token::Keyword(b"ID")) => break,
                        Ok(Token::Keyword(b"true")) => PdfObj::Bool(true),
                        Ok(Token::Keyword(b"false")) => PdfObj::Bool(false),
                        Ok(Token::Eof) => return,
                        Ok(Token::Keyword(_)) | Err(_) => continue,
                        Ok(first) => {
                            let budget = &loader.budget;
                            let value = parse_object_from(lexer, first, budget, RefMode::Forbid);
                            match value {
                                Ok(value) => value,
                                Err(_) => continue,
                            }
                        }
                    };
                    dict.insert(full_key(&key), value);
                }
                Ok(Token::Eof) => return,
                Ok(_) => {}
                Err(_) if lexer.rest().is_empty() => return,
                Err(_) => {}
            }
        }
        let rest = lexer.rest();
        let skip = match rest {
            [b'\r', b'\n', ..] => 2,
            [first, ..] if is_whitespace(*first) => 1,
            _ => 0,
        };
        let (start, data) = (lexer.pos() + skip, &rest[skip..]);
        let expected = Image::expected_bytes(loader, &dict, Some(&run.scope.resources));
        let found = inline_scan::scan(loader, &dict, data, expected, false, &self.meter);
        let end = match found {
            Ok(inline_scan::Scan::Found(_, end)) => end,
            _ => image_end(data).unwrap_or(data.len()),
        };
        lexer.set_pos(start + end);
    }

    // ---- Words ---------------------------------------------------------------------------------

    fn show(&mut self, run: &mut Run, bytes: &[u8]) {
        self.shown += 1;
        let Some(font) = run.state.text.font.clone() else {
            return;
        };
        let mut glyphs = std::mem::take(&mut self.glyphs);
        glyphs.clear();
        font.font.decode(bytes, &mut glyphs);
        if self.spend(glyphs.len() as u64 * GLYPH_WORK) {
            let (hidden, ctm) = (run.hidden > 0, run.state.ctm);
            self.show_glyphs(&mut run.state.text, ctm, hidden, &font, bytes, &glyphs);
        }
        self.glyphs = glyphs;
    }

    fn show_glyphs(
        &mut self,
        text: &mut TextState,
        ctm: Matrix,
        hidden: bool,
        font: &Rc<TextFont>,
        bytes: &[u8],
        glyphs: &[Glyph],
    ) {
        let to_page = text.tm.concat(ctm);
        let is_vertical = font.font.is_vertical();
        let right = turned(to_page, text.size * text.h_scale, 0.0);
        let up = turned(to_page, 0.0, text.size);
        let axis = if is_vertical {
            Point::new(-up.x, -up.y)
        } else {
            right
        };
        let length = axis.x.hypot(axis.y);
        let along = Point::new(axis.x / length, axis.y / length);
        // Slanted letters stand on the same box as upright ones.
        let up = moved(up, along, -dot(up, along));
        let em = match is_vertical {
            true => length,
            false => up.x.hypot(up.y) * font.em,
        };
        let is_shown = !hidden && em > 0.0 && (em / length).is_finite() && em.is_finite();
        let tracking = match is_vertical {
            true => turned(to_page, 0.0, text.char_space),
            false => turned(to_page, text.char_space * text.h_scale, 0.0),
        };
        let tracking = Some(dot(tracking, along)).filter(|t| (0.0..=MAX_TRACKING * em).contains(t));
        let tracking = tracking.unwrap_or(0.0);
        let mut pen = Point::new(0.0, 0.0);
        font.for_each(
            &self.inspector.loader,
            bytes,
            glyphs,
            |glyph, characters| {
                let shift = glyph.advance * text.size;
                let extra = text.char_space + if glyph.is_space { text.word_space } else { 0.0 };
                let (to, next) = if is_vertical {
                    let to = Point::new(0.0, pen.y + shift);
                    (to, Point::new(0.0, to.y + extra))
                } else {
                    let to = Point::new(pen.x + shift * text.h_scale, 0.0);
                    (to, Point::new(to.x + extra * text.h_scale, 0.0))
                };
                if is_shown {
                    let on_page =
                        |p: Point| to_page.transform_point(Point::new(p.x, p.y + text.rise));
                    let (start, end) = (on_page(pen), on_page(to));
                    // From the baseline to both sides. In vertical writing it goes through the middle.
                    let (side, one, other) = match is_vertical {
                        true => (right, 0.5, -0.5),
                        false => (up, font.ascent, font.descent),
                    };
                    let corners = [(start, one), (start, other), (end, one), (end, other)];
                    self.add(Letter {
                        text: characters,
                        bounds: Bounds::of(&corners.map(|(p, by)| moved(p, side, by))),
                        start,
                        end,
                        along,
                        em,
                        tracking,
                        font: Rc::as_ptr(font) as usize,
                    });
                }
                pen = next;
            },
        );
        text.advance(pen.x, pen.y);
    }

    /// Adds a glyph to the current word, or to a new one.
    fn add(&mut self, letter: Letter<'_>) {
        let usage = self.usage.entry(letter.font).or_default();
        if letter.text == " " {
            usage.spaces += 1;
            self.finish_word();
            return;
        }
        usage.letters += 1;
        let is_rtl = letter.text.chars().any(is_right_to_left);
        let mut is_close = false;
        if let Some(word) = &mut self.word {
            let em = word.em.min(letter.em);
            // Distance between two glyphs, if they may be in the same word.
            let near = |gap: Point, slack: f64| {
                let across = (gap.x * word.along.y - gap.y * word.along.x).abs() / em;
                let gap = (dot(gap, word.along) - slack) / em;
                (across < 0.25 && (-0.5..=WORD_GAP).contains(&gap)).then_some(gap)
            };
            let fits = dot(word.along, letter.along) > 0.99 && word.text.len() < MAX_WORD_CHARS;
            // Some producers show each letter twice, slightly apart, to make it look bold. The signs
            // that make Arabic words longer do overlap.
            let shift = minus(letter.start, word.last);
            let is_repeated = fits
                && letter.text != "\u{640}"
                && dot(shift, shift) < (0.1 * em).powi(2)
                && dot(minus(word.end, letter.start), word.along) > 0.1 * em
                && word.text.ends_with(letter.text);
            if is_repeated {
                return;
            }
            let after = near(minus(letter.start, word.end), word.tracking).filter(|_| fits);
            is_close = after.is_some();
            if after.is_some_and(|gap| gap <= NARROW_WORD_GAP) {
                push_letter(&mut word.text, letter.text, is_rtl);
                word.bounds.add(letter.bounds);
                (word.end, word.em, word.tracking) = (letter.end, letter.em, letter.tracking);
                word.last = letter.start;
                return;
            }
            // Glyphs placed one by one from right to left.
            if fits && is_rtl && near(minus(word.start, letter.end), 0.0).is_some() {
                let mut text = String::new();
                push_letter(&mut text, letter.text, is_rtl);
                word.text.insert_str(0, &text);
                word.bounds.add(letter.bounds);
                word.start = letter.start;
                word.last = letter.start;
                return;
            }
        }
        self.finish_word();
        if self.words.len() >= MAX_SPANS {
            self.is_over = true;
            return;
        }
        let mut text = String::new();
        push_letter(&mut text, letter.text, is_rtl);
        self.word = Some(Word {
            text,
            bounds: letter.bounds,
            start: letter.start,
            last: letter.start,
            end: letter.end,
            along: letter.along,
            em: letter.em,
            tracking: letter.tracking,
            font: letter.font,
            is_close,
        });
    }

    fn finish_word(&mut self) {
        self.words.extend(self.word.take());
    }

    /// The words found, once it is known what separates those of each font.
    fn whole_words(self) -> Vec<Word> {
        let mut words: Vec<Word> = Vec::with_capacity(self.words.len());
        for word in self.words {
            let usage = self.usage.get(&word.font);
            let has_spaces = usage.is_some_and(|u| u.spaces * LETTERS_PER_SPACE >= u.letters);
            match words.last_mut() {
                Some(last) if word.is_close && has_spaces => {
                    last.text.push_str(&word.text);
                    last.bounds.add(word.bounds);
                    last.end = word.end;
                }
                _ => words.push(word),
            }
        }
        words.retain(|word| {
            let is_known = word.text.chars().any(|c| c != '\u{FFFD}');
            is_known && self.place.fractions(word.bounds).is_some()
        });
        // Words read from right to left are stored in the order in which they are read.
        for word in &mut words {
            let rtl = word.text.chars().filter(|c| is_right_to_left(*c)).count();
            let letters = word.text.chars().filter(|c| c.is_alphanumeric()).count();
            if 2 * rtl > letters {
                word.text = word.text.chars().rev().collect();
            }
        }
        words
    }
}

/// Hebrew and Arabic letters, with their presentation forms.
fn is_right_to_left(c: char) -> bool {
    matches!(c, '\u{590}'..='\u{8FF}' | '\u{FB1D}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFC}')
        && c.is_alphabetic()
}

/// Adds the characters of a glyph. The order of those read from right to left is that of the page
/// until the word is finished.
fn push_letter(word: &mut String, letter: &str, is_rtl: bool) {
    match is_rtl {
        true => word.extend(letter.chars().rev()),
        false => word.push_str(letter),
    }
}

/// Position after the `EI` of an inline image whose data tell nothing about their length.
fn image_end(data: &[u8]) -> Option<usize> {
    let is_text = |b: &u8| matches!(b, b'\t' | b'\n' | 12 | b'\r' | b' '..=b'~');
    let is_end = |at: usize| {
        let after = &data[at + 2..];
        data[at..].starts_with(b"EI")
            && (at == 0 || is_whitespace(data[at - 1]))
            && !after.first().is_some_and(|b| is_regular(*b))
            && after.iter().take(16).all(is_text)
    };
    let mut starts = 0..data.len().saturating_sub(1);
    starts.find(|&at| is_end(at)).map(|at| at + 2)
}

/// Full name of an abbreviated key of an inline image (Table 93).
fn full_key(key: &[u8]) -> &[u8] {
    match key {
        b"BPC" => b"BitsPerComponent",
        b"CS" => b"ColorSpace",
        b"D" => b"Decode",
        b"DP" => b"DecodeParms",
        b"F" => b"Filter",
        b"H" => b"Height",
        b"IM" => b"ImageMask",
        b"I" => b"Interpolate",
        b"L" => b"Length",
        b"W" => b"Width",
        other => other,
    }
}

// ---- Lines ----------------------------------------------------------------------------------------

/// Words of a page in reading order.
struct PageText {
    spans: Vec<TextSpan>,
    /// Indices of `spans` in the order in which the content shows them.
    as_shown: Vec<usize>,
    work: u64,
}

impl PageText {
    fn new(words: Vec<Word>, place: &Place, work: u64) -> Self {
        /// What tells the place of a word among the others.
        struct Entry {
            word: usize,
            /// 0 for text from left to right, then clockwise.
            turn: u8,
            /// Position of the baseline, which grows from a line to the next one.
            down: f64,
            /// Position in the line.
            along: f64,
            height: f64,
        }
        let entry = |(word, w): (usize, &Word)| {
            let (d, p) = (w.along, w.start);
            let (turn, down, along) = match d.x.abs() >= d.y.abs() {
                true if d.x > 0.0 => (0, p.y, p.x),
                true => (2, -p.y, -p.x),
                false if d.y > 0.0 => (1, -p.x, p.y),
                false => (3, p.x, -p.y),
            };
            Entry {
                word,
                turn,
                down,
                along,
                height: w.em,
            }
        };
        let mut entries: Vec<Entry> = words.iter().enumerate().map(entry).collect();
        let compare = |a: f64, b: f64| a.partial_cmp(&b).unwrap_or(Ordering::Equal);
        entries.sort_by(|a, b| a.turn.cmp(&b.turn).then(compare(a.down, b.down)));

        let mut spans = Vec::with_capacity(words.len());
        // Where each word ends up, if it does.
        let mut order = Vec::with_capacity(words.len());
        let mut line = 0;
        let mut rest = entries.as_mut_slice();
        while let Some(first) = rest.first() {
            // The tallest word says where the baseline is, because of the raised or lowered ones.
            let (turn, mut down, mut height) = (first.turn, first.down, first.height);
            let is_out = |e: &Entry| {
                let size = height.max(e.height).min(1.6 * height.min(e.height));
                if e.turn != turn || e.down - down > LINE_SLACK * size {
                    return true;
                }
                if e.height > height {
                    (down, height) = (e.down, e.height);
                }
                false
            };
            let length = rest.iter().position(is_out).unwrap_or(rest.len());
            let (this, others) = rest.split_at_mut(length);
            rest = others;
            this.sort_by(|a, b| compare(a.along, b.along));
            let mut last: Option<&Entry> = None;
            for entry in &*this {
                let word = &words[entry.word];
                // Some producers show a word twice, slightly apart, to make it look bold.
                let is_repeated = last.is_some_and(|last| {
                    let near = 0.15 * entry.height;
                    words[last.word].text == word.text
                        && entry.along - last.along < near
                        && (entry.down - last.down).abs() < near
                });
                if is_repeated {
                    continue;
                }
                last = Some(entry);
                if let Some(rect) = place.fractions(word.bounds) {
                    order.push((entry.word, spans.len()));
                    spans.push(TextSpan {
                        text: word.text.clone(),
                        rect,
                        line,
                    });
                }
            }
            line += 1;
        }
        order.sort_unstable();
        Self {
            spans,
            as_shown: order.into_iter().map(|(_, span)| span).collect(),
            work,
        }
    }
}

// ---- Search ---------------------------------------------------------------------------------------

/// Text of a page, ready to look for something in it.
struct Searchable {
    /// By lines and, if it is another, in the order of the content, which follows the columns.
    texts: Vec<Text>,
    work: u64,
}

impl Searchable {
    fn new(page: &PageText) -> Self {
        let by_line = Text::of(page.spans.iter().map(|span| span.text.as_str()));
        let as_shown = page.as_shown.iter().map(|&i| page.spans[i].text.as_str());
        let as_shown = Text::of(as_shown);
        let mut texts = vec![by_line];
        if as_shown.text != texts[0].text {
            // Preferred when both have the same occurrences.
            texts.insert(0, as_shown);
        }
        Self {
            texts,
            work: page.work,
        }
    }

    fn byte_size(&self) -> usize {
        let size = |t: &Text| t.text.len() + t.lower.len() + size_of::<Text>();
        self.texts.iter().map(size).sum::<usize>() + size_of::<Self>()
    }
}

/// Words separated by single spaces, and the same in lower case.
struct Text {
    text: String,
    lower: String,
}

impl Text {
    fn of<'t>(words: impl Iterator<Item = &'t str>) -> Self {
        let mut text = String::new();
        for word in words {
            let word = clean(word).unwrap_or_default();
            for word in word.split_whitespace() {
                // Chinese and Japanese have no spaces, not even where lines are broken.
                let is_joined = text.chars().next_back().is_none_or(is_unspaced)
                    && (text.is_empty() || word.chars().next().is_some_and(is_unspaced));
                if !is_joined {
                    text.push(' ');
                }
                text.push_str(word);
            }
        }
        let lower = text.chars().flat_map(lower).collect();
        Self { text, lower }
    }

    /// Text around the first occurrence of `query`, which is in lower case.
    fn snippet(&self, query: &str) -> String {
        let at = self.lower.find(query).unwrap_or(0);
        // Characters may have another length in lower case.
        let mut length = 0;
        let mut starts = self.text.char_indices().skip_while(|(_, c)| {
            length += lower(*c).map(char::len_utf8).sum::<usize>();
            length <= at
        });
        let from = starts.next().map_or(0, |(from, _)| from);
        let before = self.text[..from].char_indices().rev();
        let start = before.take(SNIPPET_BEFORE).last().map_or(from, |(i, _)| i);
        let after = query.chars().count() + SNIPPET_AFTER;
        let mut after = self.text[from..].char_indices().skip(after);
        let end = after.next().map_or(self.text.len(), |(i, _)| from + i);
        let dots = |is_cut: bool| if is_cut { "..." } else { "" };
        let shown = self.text[start..end].trim();
        format!("{}{shown}{}", dots(start > 0), dots(end < self.text.len()))
    }
}

fn lower(c: char) -> std::char::ToLowercase {
    // The final sigma is the same letter.
    if c == 'ς' { 'σ' } else { c }.to_lowercase()
}

/// Characters of scripts written without spaces between words.
fn is_unspaced(c: char) -> bool {
    matches!(c, '\u{2E80}'..='\u{312F}' | '\u{31A0}'..='\u{A4CF}' | '\u{F900}'..='\u{FAFF}'
        | '\u{FE30}'..='\u{FE4F}' | '\u{FF00}'..='\u{FFEF}' | '\u{20000}'..='\u{3FFFF}')
}

// ---- Text strings ---------------------------------------------------------------------------------

/// Decodes a text string (§7.9.2.2) for a single line: UTF-16 or UTF-8 with a byte order mark,
/// or else PDFDocEncoding. UTF-8 without the mark, which some producers write, is also recognized.
fn text_string(bytes: &[u8]) -> String {
    let utf16 = |bytes: &[u8], unit: fn([u8; 2]) -> u16| -> String {
        let units = bytes.chunks_exact(2).map(|pair| unit([pair[0], pair[1]]));
        let decoded = char::decode_utf16(units);
        let text = decoded.map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER));
        // The language of what follows goes between two escape characters.
        let mut in_language = false;
        text.filter(|c| {
            let is_escape = *c == '\u{1B}';
            in_language ^= is_escape;
            !in_language && !is_escape
        })
        .collect()
    };
    let text = match bytes {
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        _ => match std::str::from_utf8(bytes) {
            Ok(text) if !text.is_ascii() => text.to_owned(),
            _ => bytes.iter().filter_map(|b| pdf_doc_char(*b)).collect(),
        },
    };
    let text = text.chars().filter(|c| *c != '\0');
    let text = text.map(|c| if c.is_control() { ' ' } else { c });
    text.collect::<String>().trim().to_owned()
}

/// Character of PDFDocEncoding (Annex D.3).
fn pdf_doc_char(b: u8) -> Option<char> {
    const ACCENTS: [char; 8] = ['˘', 'ˇ', 'ˆ', '˙', '˝', '˛', '˚', '˜'];
    const OTHERS: [char; 31] = [
        '•', '†', '‡', '…', '—', '–', 'ƒ', '⁄', '‹', '›', '−', '‰', '„', '“', '”', '‘', '’', '‚',
        '™', 'ﬁ', 'ﬂ', 'Ł', 'Œ', 'Š', 'Ÿ', 'Ž', 'ı', 'ł', 'œ', 'š', 'ž',
    ];
    match b {
        0x18..=0x1F => Some(ACCENTS[usize::from(b - 0x18)]),
        0x80..=0x9E => Some(OTHERS[usize::from(b - 0x80)]),
        0x7F | 0x9F | 0xAD => None,
        0xA0 => Some('€'),
        other => Some(char::from(other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CodecStreamDecoder, RenderSession};
    use nova_core::Budget;
    use std::sync::Arc;

    /// Document with these objects, numbered from 1. The first one is the catalog.
    fn document(objects: &[String]) -> PdfDoc {
        let mut file = b"%PDF-1.7\n".to_vec();
        let mut table = String::from("0000000000 65535 f \n");
        let count = objects.len() + 1;
        for (i, body) in objects.iter().enumerate() {
            table.push_str(&format!("{:010} 00000 n \n", file.len()));
            file.extend(format!("{} 0 obj\n{body}\nendobj\n", i + 1).bytes());
        }
        let start = file.len();
        let end = format!(
            "xref\n0 {count}\n{table}trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{start}\n\
             %%EOF"
        );
        file.extend(end.bytes());
        PdfDoc::from_bytes(file, Arc::new(CodecStreamDecoder), Budget::default()).unwrap()
    }

    fn stream(dict: &str, content: &str) -> String {
        let length = content.len();
        format!("<< {dict} /Length {length} >> stream\n{content}\nendstream")
    }

    /// Font whose characters are all half as wide as its size, with the encoding of Windows.
    fn font() -> String {
        let widths = "500 ".repeat(224);
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /Arial /Encoding /WinAnsiEncoding \
             /FirstChar 32 /LastChar 255 /Widths [{widths}] >>"
        )
    }

    /// Document of one page of 200 by 100 with some more entries. Its font `/F` is object 5, and
    /// `others` are numbered from 6. Its resources can refer to them.
    fn page(entries: &str, resources: &str, content: &str, others: &[String]) -> PdfDoc {
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << /OFF [6 0 R] >> \
             >> >>"
                .to_owned(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_owned(),
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] {entries} /Contents 4 0 R \
                 /Resources << /Font << /F 5 0 R /G 6 0 R >> {resources} >> >>"
            ),
            stream("", content),
            font(),
        ];
        objects.extend_from_slice(others);
        document(&objects)
    }

    fn spans(doc: &PdfDoc) -> Vec<TextSpan> {
        RenderSession::run(doc, |session| session.text(0))
            .unwrap()
            .unwrap()
    }

    fn words(doc: &PdfDoc) -> Vec<String> {
        spans(doc).into_iter().map(|span| span.text).collect()
    }

    /// Words of a page without anything else.
    fn shown(content: &str) -> Vec<String> {
        words(&page("", "", content, &[]))
    }

    #[track_caller]
    fn assert_rect(rect: [f64; 4], expected: [f64; 4]) {
        let is_near = rect.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(is_near, "{rect:?} is not {expected:?}");
    }

    // ---- Outline -------------------------------------------------------------------------------

    /// Pages are objects 3, 4 and 5, and `others` are numbered from 6.
    fn book(catalog: &str, others: &[String]) -> PdfDoc {
        let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>".to_owned();
        let mut objects = vec![
            format!("<< /Type /Catalog /Pages 2 0 R {catalog} >>"),
            "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".to_owned(),
        ];
        objects.extend([page.clone(), page.clone(), page]);
        objects.extend_from_slice(others);
        document(&objects)
    }

    fn outline(doc: &PdfDoc) -> Vec<(String, Option<usize>, usize)> {
        let items = RenderSession::run(doc, |session| session.outline());
        let items = items.unwrap().unwrap().into_iter();
        items.map(|i| (i.title, i.page, i.level)).collect()
    }

    #[test]
    fn outlines_have_titles_levels_and_pages() {
        let others = [
            "<< /First 7 0 R /Last 12 0 R >>",
            "<< /Title (Chapter 1) /Dest [3 0 R /XYZ 0 100 0] /First 8 0 R /Next 10 0 R >>",
            // "1.1 Ωμ" in UTF-16, and a name of the tree.
            "<< /Title <FEFF0031002E0031002003A903BC> /Dest (b) /Next 9 0 R >>",
            "<< /Title <EFBBBFC3B1> /A << /S /GoTo /D /old >> >>",
            // "• é" in PDFDocEncoding.
            "<< /Title <8020E9> /A << /S /GoTo /D (a) >> /Next 11 0 R >>",
            "<< /Title (Web) /A << /S /URI /URI (http://a.b) >> /Next 12 0 R >>",
            "<< /Title (Nowhere\\r) /Dest (missing) /Next 13 0 R >>",
            "<< /Title (Index) /Dest [2 /Fit] >>",
            // Name tree.
            "<< /Kids [15 0 R 16 0 R 14 0 R] >>",
            "<< /Limits [(a) (a)] /Names [(a) << /D [5 0 R /Fit] >>] >>",
            "<< /Limits [(b) (b)] /Names [(b) 17 0 R] >>",
            "[4 0 R /Fit]",
        ];
        let catalog = "/Outlines 6 0 R /Names << /Dests 14 0 R >> /Dests << /old [4 0 R /Fit] >>";
        let doc = book(catalog, &others.map(str::to_owned));
        let expected = [
            ("Chapter 1", Some(1), 0),
            ("1.1 Ωμ", Some(2), 1),
            ("ñ", Some(2), 1),
            ("• é", Some(3), 0),
            ("Web", None, 0),
            ("Nowhere", None, 0),
            ("Index", Some(3), 0),
        ];
        assert_eq!(
            outline(&doc),
            expected.map(|(t, p, l)| (t.to_owned(), p, l))
        );
        assert_eq!(outline(&book("", &[])), []);
        assert_eq!(outline(&book("/Outlines 99 0 R", &[])), []);
    }

    #[test]
    fn outlines_end() {
        // Items that lead back to themselves and to their parent.
        let others = [
            "<< /First 7 0 R >>",
            "<< /Title (a) /First 8 0 R /Next 7 0 R >>",
            "<< /Title (b) /First 7 0 R /Next 7 0 R >>",
        ];
        let doc = book("/Outlines 6 0 R", &others.map(str::to_owned));
        let titles: Vec<String> = outline(&doc).into_iter().map(|item| item.0).collect();
        assert_eq!(titles, ["a", "b"]);

        let chain = |key: &str, count: usize| {
            let item = |i: usize| match i {
                0 => "<< /First 7 0 R >>".to_owned(),
                i => format!("<< /Title ({i}) /{key} {} 0 R >>", i + 7),
            };
            outline(&book(
                "/Outlines 6 0 R",
                &(0..count).map(item).collect::<Vec<_>>(),
            ))
        };
        assert_eq!(
            chain("Next", MAX_OUTLINE_ITEMS + 9).len(),
            MAX_OUTLINE_ITEMS
        );
        let deep = chain("First", 200);
        assert_eq!(deep.len(), MAX_OUTLINE_DEPTH);
        assert_eq!(deep.last().unwrap().2, MAX_OUTLINE_DEPTH - 1);
    }

    #[test]
    fn destinations_that_go_in_circles_lead_nowhere() {
        let catalog = "/Outlines << /First 6 0 R >> /Dests << /a /b /b /a >>";
        let doc = book(catalog, &["<< /Title (x) /Dest /a >>".to_owned()]);
        assert_eq!(outline(&doc), [("x".to_owned(), None, 0)]);
    }

    #[test]
    fn pages_are_numbered_like_the_document_does() {
        // The first child of the root leads back to it.
        let leaf = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] >>";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>",
            "<< /Type /Pages /Kids [2 0 R 4 0 R] /Count 1 >>",
            leaf,
            leaf,
        ];
        let doc = document(&objects.map(str::to_owned));
        let inspector = Inspector::new(&doc);
        for index in 0..doc.page_count() {
            let r = doc.page(index).unwrap().obj_ref.unwrap();
            assert!(inspector.page_number(r).is_some_and(|n| n <= index + 1));
        }
        assert_eq!(inspector.page_number(ObjRef::new(2, 0)), None);
    }

    // ---- Links ---------------------------------------------------------------------------------

    fn links(entries: &str) -> Vec<PageLink> {
        let doc = page(entries, "", "", &[]);
        RenderSession::run(&doc, |session| session.links(0))
            .unwrap()
            .unwrap()
    }

    #[test]
    fn links_lead_to_pages_and_to_uris() {
        let rect = "/Subtype /Link /Rect [20 60 70 50]";
        let found = links(&format!(
            "/Annots [<< {rect} /A << /S /URI /URI (https://a.b/?q=\\(1\\)) >> >> \
             << {rect} /Dest [3 0 R /Fit] >> << {rect} /A << /S /GoTo /D [3 0 R /Fit] >> >> \
             << {rect} /A << /S /URI /URI (www.a.b) >> >> << {rect} /A << /S /Named /N /LastPage \
             >> >> << {rect} /A << /S /Launch >> >> << {rect} /F 2 /Dest [3 0 R] >> \
             << /Subtype /Text /Rect [0 0 9 9] /Dest [3 0 R] >> 99 0 R \
             << /Subtype /Link /Rect [300 0 400 9] /Dest [3 0 R] >>]"
        ));
        let targets: Vec<_> = found.iter().map(|l| (l.page, l.uri.as_deref())).collect();
        let expected = [
            (None, Some("https://a.b/?q=(1)")),
            (Some(1), None),
            (Some(1), None),
            (None, Some("http://www.a.b")),
            (Some(1), None),
        ];
        assert_eq!(targets, expected);
        for link in found {
            assert_rect(link.rect, [0.1, 0.4, 0.25, 0.1]);
        }
        assert_eq!(links(""), []);
    }

    #[test]
    fn links_follow_the_box_and_the_rotation() {
        let crop = "/CropBox [100 0 300 100]"; // only the part in the page counts
        for (entries, expected) in [
            (crop.to_owned(), [0.2, 0.7, 0.1, 0.2]),
            (format!("{crop} /Rotate 90"), [0.1, 0.2, 0.2, 0.1]),
            (format!("{crop} /Rotate 180"), [0.7, 0.1, 0.1, 0.2]),
            (format!("{crop} /Rotate 270"), [0.7, 0.7, 0.2, 0.1]),
        ] {
            let link = "/Annots [<< /Subtype /Link /Rect [120 10 130 30] /Dest [3 0 R] >>]";
            assert_rect(links(&format!("{entries} {link}"))[0].rect, expected);
        }
        // What is out of the page is cut.
        let link = "/Annots [<< /Subtype /Link /Rect [-10 90 20 130] /Dest [3 0 R] >>]";
        assert_rect(links(link)[0].rect, [0.0, 0.0, 0.1, 0.1]);
    }

    // ---- Text ----------------------------------------------------------------------------------

    #[test]
    fn words_have_boxes_and_lines() {
        let doc = page(
            "",
            "",
            "BT /F 10 Tf 20 50 Td (Hello  world) Tj 0 -20 Td (Bye) Tj ET",
            &[],
        );
        let spans = spans(&doc);
        let found: Vec<_> = spans.iter().map(|s| (s.text.as_str(), s.line)).collect();
        assert_eq!(found, [("Hello", 0), ("world", 0), ("Bye", 1)]);
        // From 8 points above the baseline to 2 below it.
        assert_rect(spans[0].rect, [0.1, 0.42, 0.125, 0.1]);
        assert_rect(spans[1].rect, [0.275, 0.42, 0.125, 0.1]);
        assert_rect(spans[2].rect, [0.1, 0.62, 0.075, 0.1]);
    }

    #[test]
    fn every_text_operator_moves_the_words() {
        let place = |content: &str| {
            let spans = spans(&page("", "", &format!("BT /F 10 Tf {content} ET"), &[]));
            let last = spans.last().unwrap();
            // Left end and baseline, in points.
            let [x, y, _, height] = last.rect;
            let (left, bottom) = (x * 200.0, 100.0 - (y + height) * 100.0);
            (
                last.text.clone(),
                left.round(),
                (bottom + height * 20.0).round(),
            )
        };
        let at = |x: f64, y: f64| ("x".to_owned(), x, y);
        assert_eq!(place("1 0 0 1 30 40 Tm (x) Tj"), at(30.0, 40.0));
        assert_eq!(place("30 60 Td 5 -20 TD (y) Tj T* (x) Tj"), at(35.0, 20.0));
        assert_eq!(place("12 TL 30 60 Td (y) Tj (x) '"), at(30.0, 48.0));
        assert_eq!(place("12 TL 30 60 Td 7 3 (y x) \""), at(53.0, 48.0));
        assert_eq!(place("30 60 Td 7 Tw 3 Tc (y x) Tj"), at(53.0, 60.0));
        assert_eq!(place("30 60 Td 200 Tz (y x) Tj"), at(50.0, 60.0));
        assert_eq!(place("30 60 Td 5 Ts (x) Tj"), at(30.0, 65.0));
        assert_eq!(place("30 60 Td [(y) -2000 (x)] TJ"), at(55.0, 60.0));
        assert_eq!(
            place("ET q 2 0 0 2 10 10 cm BT 30 5 Td (x) Tj ET Q BT"),
            at(70.0, 20.0)
        );
        assert_eq!(
            place("ET q 2 0 0 2 9 9 cm Q BT 30 5 Td 3 Tr (x) Tj"),
            at(30.0, 5.0)
        );
    }

    #[test]
    fn kerning_does_not_break_words_and_gaps_do() {
        assert_eq!(
            shown("BT /F 10 Tf 9 50 Td [(A) 80 (V) -60 (A)] TJ ET"),
            ["AVA"]
        );
        assert_eq!(
            shown("BT /F 10 Tf 9 50 Td [(A) -230 (B)] TJ ET"),
            ["A", "B"]
        );
        // A narrow gap only separates words when no character does.
        assert_eq!(
            shown("BT /F 10 Tf 9 50 Td [(to) -180 (be)] TJ ET"),
            ["to", "be"]
        );
        assert_eq!(
            shown("BT /F 10 Tf 9 50 Td [(or not ) (to) -180 (be)] TJ ET")[2..],
            ["tobe"]
        );
        // Letters shown one by one, and spaced-out ones.
        let letters = "BT /F 10 Tf 9 50 Td (o) Tj 5 0 Td (n) Tj 5 0 Td (e) Tj ET";
        assert_eq!(shown(letters), ["one"]);
        assert_eq!(
            shown("BT /F 10 Tf 4 Tc 9 50 Td (one two) Tj ET"),
            ["one", "two"]
        );
    }

    #[test]
    fn lines_are_read_from_top_to_bottom() {
        let doc = page(
            "",
            "",
            "BT /F 10 Tf 1 0 0 1 90 20 Tm (d) Tj 1 0 0 1 10 20 Tm (c) Tj 1 0 0 1 10 80 Tm (a) Tj \
             /F 6 Tf 1 0 0 1 16 83 Tm (2) Tj /F 10 Tf 1 0 0 1 60 81 Tm (b) Tj \
             0 1 -1 0 150 30 Tm (up) Tj ET",
            &[],
        );
        let spans = spans(&doc);
        let found: Vec<_> = spans.iter().map(|s| (s.text.as_str(), s.line)).collect();
        let expected = [("a", 0), ("2", 0), ("b", 0), ("c", 1), ("d", 1), ("up", 2)];
        assert_eq!(found, expected);
        assert_rect(spans[5].rect, [0.71, 0.6, 0.05, 0.1]);
    }

    #[test]
    fn words_shown_twice_count_once() {
        let content = "BT /F 10 Tf 10 50 Td (bold) Tj 0.3 0 Td (bold) Tj 30 0 Td (bold) Tj ET";
        assert_eq!(shown(content), ["bold", "bold"]);
        // Letter by letter.
        let content = "BT /F 10 Tf 9 50 Td [(a) 480 (a) (l) 480 (l) (l) 480 (l)] TJ ET";
        assert_eq!(shown(content), ["all"]);
    }

    #[test]
    fn words_out_of_sight_are_left_out() {
        let content = "BT /F 10 Tf 500 50 Td (out) Tj -500 0 Td (in) Tj 0 70 Td (above) Tj ET";
        assert_eq!(shown(content), ["in"]);
        assert_eq!(
            shown("BT /F 0 Tf 9 9 Td (a) Tj /H 9 Tf (b) Tj 1 0 0 0 0 0 Tm (c) Tj ET").len(),
            0
        );
    }

    /// Boxes have to match what is painted, whatever the box and the rotation of the page.
    #[test]
    fn boxes_match_the_image_of_the_page() {
        let content = "BT /F 12 Tf 110 60 Td (HEM MEN) Tj 0 -25 Td (WHEN) Tj \
                       0.7 0.7 -0.7 0.7 165 25 Tm (MH) Tj ET";
        for crop in ["", "/CropBox [95 10 190 80]"] {
            for rotate in [0, 90, 180, 270] {
                let doc = page(&format!("{crop} /Rotate {rotate}"), "", content, &[]);
                let (spans, image) = RenderSession::run(&doc, |session| {
                    let spans = session.text(0).unwrap();
                    (spans, session.render_page(0, 700).unwrap().0.pixmap)
                })
                .unwrap();
                assert_eq!(spans.len(), 4);
                let (w, h) = (f64::from(image.width), f64::from(image.height));
                let mut inked = vec![false; spans.len()];
                for (i, pixel) in image.rgb.chunks_exact(3).enumerate() {
                    if pixel[0] > 100 {
                        continue;
                    }
                    let (x, y) = (i % image.width as usize, i / image.width as usize);
                    let (x, y) = ((x as f64 + 0.5) / w, (y as f64 + 0.5) / h);
                    let margin = 3.0 / w.min(h);
                    let holder = spans.iter().position(|span| {
                        let [x0, y0, width, height] = span.rect;
                        (x0 - margin..=x0 + width + margin).contains(&x)
                            && (y0 - margin..=y0 + height + margin).contains(&y)
                    });
                    let holder = holder.unwrap_or_else(|| panic!("{crop} {rotate}: {x} {y}"));
                    inked[holder] = true;
                }
                assert_eq!(inked, [true; 4], "{crop} {rotate}");
            }
        }
    }

    #[test]
    fn forms_show_their_text() {
        let inner = "/Subtype /Form /BBox [0 0 99 99]";
        let resources = "/Resources << /XObject << /X 7 0 R /Y 8 0 R >> /Font << /F 5 0 R >> >>";
        let others = [
            "<< >>".to_owned(),
            // It shows itself and another one.
            stream(
                &format!("{inner} /Matrix [2 0 0 2 0 0] {resources}"),
                "/X Do BT /F 5 Tf 10 20 Td (outer) Tj ET /Y Do",
            ),
            // Without resources, those of the form that shows it are used.
            stream(
                &format!("{inner} /Matrix [1 0 0 1 10 10]"),
                "BT /F 5 Tf (inner) Tj ET",
            ),
        ];
        let doc = page(
            "",
            "/XObject << /X 7 0 R /Z 99 0 R >>",
            "/Z Do /X Do",
            &others,
        );
        let spans = spans(&doc);
        assert_eq!(spans.len(), 2);
        assert_eq!(
            (spans[0].text.as_str(), spans[1].text.as_str()),
            ("outer", "inner")
        );
        assert_rect(spans[0].rect, [0.1, 0.52, 0.125, 0.1]);
        assert_rect(spans[1].rect, [0.1, 0.72, 0.125, 0.1]);
    }

    #[test]
    fn forms_that_multiply_end() {
        // Each one shows the next one twice, and the last one shows nothing or a word.
        for last in ["0 0 9 9 re f", "BT /F 9 Tf 9 9 Td (x) Tj ET"] {
            let mut others = vec!["<< >>".to_owned()];
            for i in 0..50 {
                let next = i + 8;
                others.push(stream(
                    &format!(
                        "/Subtype /Form /BBox [0 0 9 9] /Resources << /Font << /F 5 0 R >> \
                         /XObject << /X {next} 0 R >> >>"
                    ),
                    if i == 49 { last } else { "/X Do /X Do" },
                ));
            }
            let doc = page("", "/XObject << /X 7 0 R >>", "/X Do", &others);
            let found = words(&doc);
            assert_eq!(found.is_empty(), last.ends_with('f'));
            assert!(found.len() <= 1, "they are all at the same place");
        }
    }

    #[test]
    fn spans_are_limited() {
        let content = format!("BT /F 1 Tf 9 9 Td {} ET", "(a b) Tj ".repeat(MAX_SPANS));
        assert!(shown(&content).len() <= MAX_SPANS);
        let content = format!(
            "BT /F 1 Tf {} ET",
            "0.001 0 Td (a ) Tj ".repeat(MAX_SPANS + 99)
        );
        let doc = page("", "", &content, &[]);
        let page = Inspector::new(&doc).page_text(0).unwrap();
        assert!(page.work <= PAGE_WORK && page.spans.len() <= MAX_SPANS);
    }

    #[test]
    fn hidden_content_is_left_out() {
        let group = "<< /Type /OCG /Name (Hidden) >>".to_owned();
        let form = stream(
            "/Subtype /Form /BBox [0 0 99 99] /OC 6 0 R",
            "BT /F 9 Tf (b) Tj ET",
        );
        let doc = page(
            "",
            "/Properties << /P 6 0 R /Q 5 0 R >> /XObject << /X 7 0 R >>",
            "BT /F 9 Tf 9 9 Td /OC /P BDC /Span BMC (a) Tj EMC EMC /OC /Q BDC (c) Tj EMC ET /X Do",
            &[group, form],
        );
        assert_eq!(words(&doc), ["c"]);
    }

    #[test]
    fn inline_images_are_skipped() {
        let text = "BT /F 9 Tf 9 9 Td (yes) Tj ET";
        let image = "BI /W 30 /H 1 /BPC 8 /CS /G ID BT /F 9 Tf (no) Tj EI  ET Q EI";
        assert_eq!(shown(&format!("{image} {text}")), ["yes"]);
        // Nothing says how long this one is.
        let image = "BI /W 3 /H 1 /F /Unknown ID \x01(no) Tj\x02 EI";
        assert_eq!(shown(&format!("{image} {text}")), ["yes"]);
        assert_eq!(shown(&format!("{text} BI /W 3")), ["yes"]);
    }

    #[test]
    fn damaged_content_does_not_stop_the_rest() {
        let content = "Q Q ) >> ] 5 Tf (a) Tj BT /F 9 Tf Td 9 9 Td 1 2 cm /X Do (yes) Tj EMC ET (";
        assert_eq!(shown(content), ["yes"]);
    }

    // ---- Characters ----------------------------------------------------------------------------

    /// Words of a page that shows `codes` with a font.
    fn with_font(font: &str, codes: &str, others: &[String]) -> Vec<TextSpan> {
        let mut objects = vec![font.to_owned()];
        objects.extend_from_slice(others);
        let content = format!("BT /G 10 Tf 50 50 Td {codes} Tj ET");
        spans(&page("", "", &content, &objects))
    }

    fn composite(encoding: &str, ordering: &str, more: &str) -> String {
        format!(
            "<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding /{encoding} {more} \
             /DescendantFonts [<< /Type /Font /Subtype /CIDFontType0 /BaseFont /X /DW 1000 \
             /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 0 >> >>] >>"
        )
    }

    #[test]
    fn simple_fonts_use_their_names_and_to_unicode() {
        let widths = "500 ".repeat(9);
        let font = format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /X /FirstChar 65 /Widths [{widths}] \
             /Encoding << /BaseEncoding /WinAnsiEncoding /Differences [65 /fi /eacute /uni4E2D \
             /f_f_l /nonsense /.notdef] >> /ToUnicode 7 0 R >>"
        );
        let cmap = "1 begincodespacerange <00> <FF> endcodespacerange\n\
                    2 beginbfchar <47> <FB03> <48> <0000> endbfchar";
        let found = with_font(&font, "(ABCDEFGHI)", &[stream("", cmap)]);
        // The code of a glyph without a known name is its character, and `/.notdef` is not one.
        assert_eq!(found[0].text, "fié中fflE\u{FFFD}ffiHI");
    }

    #[test]
    fn composite_fonts_use_to_unicode() {
        let cmap = "1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                    1 beginbfrange <0001> <0003> <4E00> endbfrange\n\
                    1 beginbfchar <0004> <D840DC00> endbfchar";
        let font = composite("Identity-H", "Identity", "/ToUnicode 7 0 R");
        let found = with_font(&font, "<00010002000300040005>", &[stream("", cmap)]);
        assert_eq!(found[0].text, "一丁丂\u{20000}\u{FFFD}");
        assert_rect(found[0].rect, [0.25, 0.42, 0.25, 0.1]);
    }

    #[test]
    fn predefined_cmaps_say_the_characters() {
        // "日本語 A" by the CIDs, by the codes of Shift JIS and by Unicode ones.
        for (encoding, ordering, codes, expected) in [
            ("90ms-RKSJ-H", "Japan1", "<93FA967B8CEA>", "日本語"),
            ("UniJIS-UTF16-H", "Japan1", "<65E5672C8A9E>", "日本語"),
            ("GBK-EUC-H", "GB1", "<D6D0CEC4>", "中文"),
            ("UniCNS-UCS2-H", "CNS1", "<4E2D6587>", "中文"),
            ("UniKS-UTF16-H", "Korea1", "<D55CAE00>", "한글"),
            ("Identity-H", "Japan1", "<0022002300240025>", "ABCD"),
            ("Identity-H", "Korea1", "<0022002300240025>", "ABCD"),
        ] {
            let found = with_font(&composite(encoding, ordering, ""), codes, &[]);
            let found: Vec<&str> = found.iter().map(|s| s.text.as_str()).collect();
            assert_eq!(found, [expected], "{encoding} {ordering}");
        }
    }

    #[test]
    fn vertical_text_goes_down() {
        let found = with_font(
            &composite("UniJIS-UTF16-V", "Japan1", ""),
            "<65E5672C>",
            &[],
        );
        assert_eq!(found[0].text, "日本");
        // The origin is in the middle of the top of the first character.
        assert_rect(found[0].rect, [0.225, 0.5, 0.05, 0.2]);
    }

    #[test]
    fn right_to_left_words_are_stored_as_they_are_read() {
        let cmap = "1 begincodespacerange <00> <FF> endcodespacerange\n\
                    1 beginbfrange <41> <44> <05D0> endbfrange";
        let widths = "500 ".repeat(9);
        let font = format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /X /FirstChar 65 /Widths [{widths}] \
             /ToUnicode 7 0 R >>"
        );
        let cmap = [stream("", cmap)];
        // From left to right all at once, and from right to left one by one.
        for codes in ["(DCBA)", "(A) Tj -5 0 Td (B) Tj -5 0 Td (C) Tj -5 0 Td (D)"] {
            assert_eq!(with_font(&font, codes, &cmap)[0].text, "אבגד", "{codes}");
        }
    }

    #[test]
    fn type_3_fonts_have_the_size_of_their_box() {
        let font = "<< /Type /Font /Subtype /Type3 /FontMatrix [0.01 0 0 0.01 0 0] \
                    /FontBBox [0 -20 60 80] /CharProcs << >> /Encoding << /Differences [65 /A /B] \
                    >> /FirstChar 65 /LastChar 66 /Widths [50 50] >>";
        let found = with_font(font, "(AB)", &[]);
        assert_eq!(found[0].text, "AB");
        assert_rect(found[0].rect, [0.25, 0.42, 0.05, 0.1]);
    }

    #[test]
    fn text_strings_are_decoded() {
        for (bytes, expected) in [
            (&b"plain"[..], "plain"),
            (b"\xFE\xFF\0H\0i\xD8\x3D\xDE\x00", "Hi😀"),
            (b"\xFF\xFEH\0i\0", "Hi"),
            (b"\xFE\xFF\0\x1B\0e\0n\0\x1B\0H", "H"),
            (b"\xEF\xBB\xBF\xC3\xA9", "é"),
            (b"caf\xC3\xA9", "café"),
            (b"caf\xE9 \x80 \xA0\x18", "café • €˘"),
            (b" a\r\nb\0 ", "a  b"),
            (b"", ""),
        ] {
            assert_eq!(text_string(bytes), expected, "{bytes:?}");
        }
    }

    // ---- Search --------------------------------------------------------------------------------

    /// Document with a page for each content.
    fn pages(contents: &[&str]) -> PdfDoc {
        let kids: String = (0..contents.len())
            .map(|i| format!("{} 0 R ", i * 2 + 4))
            .collect();
        let mut objects = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_owned(),
            format!(
                "<< /Type /Pages /Kids [{kids}] /Count {} /MediaBox [0 0 900 100] /Resources << \
                 /Font << /F 3 0 R >> >> >>",
                contents.len()
            ),
            font(),
        ];
        for (i, content) in contents.iter().enumerate() {
            let content = format!("BT /F 10 Tf 9 90 Td {content} ET");
            objects.push(format!(
                "<< /Type /Page /Parent 2 0 R /Contents {} 0 R >>",
                i * 2 + 5
            ));
            objects.push(stream("", &content));
        }
        document(&objects)
    }

    #[test]
    fn search_ignores_case_and_counts() {
        let filler = "lorem ipsum ".repeat(9);
        let long = format!("({filler}) Tj 0 -20 Td (The FOO) Tj 0 -20 Td (bar {filler}foo) Tj");
        let doc = pages(&[
            "(Foo, foo; FOOD \\311t\\351) Tj",
            "(nothing) Tj",
            &long,
            "/F Tj (",
        ]);
        let search = |query: &str| {
            RenderSession::run(&doc, |session| {
                let found = session.search(query).unwrap();
                // The second time the text is known.
                assert_eq!(found, session.search(query).unwrap());
                found
            })
            .unwrap()
        };
        let found = search("foo");
        let counts: Vec<_> = found.iter().map(|m| (m.page, m.count)).collect();
        assert_eq!(counts, [(1, 3), (3, 2)]);
        assert_eq!(found[0].snippet, "Foo, foo; FOOD Été");
        let snippet = &found[1].snippet;
        assert!(
            snippet.starts_with("...") && snippet.ends_with("..."),
            "{snippet}"
        );
        assert!(snippet.contains("ipsum The FOO bar lorem"), "{snippet}");
        assert!(
            snippet.chars().count() <= SNIPPET_BEFORE + SNIPPET_AFTER + 9,
            "{snippet}"
        );

        assert_eq!(search("ÉTÉ")[0].count, 1);
        // Through the end of a line, whatever the white space.
        assert_eq!(search(" the  foo\tbar ")[0].page, 3);
        for nothing in ["", " ", "missing"] {
            assert_eq!(search(nothing), []);
        }
    }

    #[test]
    fn search_follows_columns() {
        // Lines of two columns, one column after the other.
        let doc = pages(&["(one) Tj 0 -20 Td (two) Tj 99 20 Td (three) Tj 0 -20 Td (four) Tj"]);
        let inspector = Inspector::new(&doc);
        for query in ["one two three four", "one three", "two four"] {
            assert_eq!(inspector.search(query).len(), 1, "{query}");
        }
        assert_eq!(inspector.search("one two")[0].snippet, "one two three four");
    }

    #[test]
    fn search_is_limited() {
        let contents = vec!["(x) Tj"; MAX_MATCHING_PAGES + 9];
        let doc = pages(&contents);
        let found = Inspector::new(&doc).search("X");
        assert_eq!(found.len(), MAX_MATCHING_PAGES);
    }

    #[test]
    fn texts_are_joined_and_cut_by_characters() {
        let text = Text::of(["日本", "語", "A", "b", "ΟΔΟΣ", "İx"].into_iter());
        assert_eq!(text.text, "日本語 A b ΟΔΟΣ İx");
        // The lower case of `İ` has two characters.
        assert_eq!(text.snippet("x"), text.text);
        let query = Text::of(["οδος"].into_iter()).lower;
        assert_eq!(text.lower.matches(&query).count(), 1);
        let long = Text::of(["é".repeat(99).as_str(), "x", "ñ".repeat(99).as_str()].into_iter());
        let expected = format!("...{} x {}...", "é".repeat(39), "ñ".repeat(59));
        assert_eq!(long.snippet("x"), expected);
    }
}
