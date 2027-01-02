//! Interpretation of resource dictionaries: functions (ISO 32000-1 §7.10), colour spaces (§8.6),
//! shadings (§8.7.4.5) and graphics state parameter dictionaries (§8.4.5).

use crate::gallery::Gallery;
use crate::icc::{Additive, Profile};
use crate::pattern::Pattern;
use crate::shading::{Shading, ShadingKind};
use crate::text::Font;
use crate::transparency::SoftMaskKind;
use nova_color::{BlendMode, ColorSpace};
use nova_core::path::{LineCap, LineJoin};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Rect};
use nova_parse::{ObjRef, PdfDict, PdfDoc, PdfObj, PdfStream};
use nova_ps::{
    ExponentialFunction, PdfFunction, PostScriptFunction, SampledFunction, StitchingFunction,
};
use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::rc::Rc;
use std::sync::Arc;

/// Nesting limit of colour spaces. Legitimate ones stop at three or four levels.
const MAX_COLOR_SPACE_DEPTH: usize = 12;
/// Resources examined to find out what some content may do.
const MAX_REACHED: usize = 1 << 14;

fn bad(message: impl Into<String>) -> NovaError {
    NovaError::Render(message.into())
}

/// Values already built from the entries of one resource category, by name.
struct ByName<T>(RefCell<HashMap<Vec<u8>, T>>);

impl<T> Default for ByName<T> {
    fn default() -> Self {
        Self(RefCell::new(HashMap::new()))
    }
}

impl<T: Clone> ByName<T> {
    fn get_or(&self, name: &[u8], build: impl FnOnce() -> NovaResult<T>) -> NovaResult<T> {
        if let Some(found) = self.0.borrow().get(name) {
            return Ok(found.clone());
        }
        let built = build()?;
        self.0.borrow_mut().insert(name.to_vec(), built.clone());
        Ok(built)
    }
}

/// A resource dictionary (§7.8.3) with the values built from it so far.
#[derive(Default)]
pub struct Resources {
    dict: PdfDict,
    color_spaces: ByName<Arc<ColorSpace>>,
    /// What stands for `DeviceGray`, `DeviceRGB` and `DeviceCMYK`, if it is something else.
    default_spaces: OnceCell<[Option<Arc<ColorSpace>>; 3]>,
    ext_gstates: ByName<Rc<ExtGState>>,
    shadings: ByName<Rc<Shading>>,
    patterns: ByName<Rc<Pattern>>,
    fonts: ByName<Rc<Font>>,
    may_blend: OnceCell<bool>,
    may_show_through: OnceCell<bool>,
    has_tiles: OnceCell<bool>,
}

impl Resources {
    pub fn new(dict: PdfDict) -> Self {
        Self {
            dict,
            ..Self::default()
        }
    }

    pub(crate) fn dict(&self) -> &PdfDict {
        &self.dict
    }

    /// Whether these are the resources that `dict` describes.
    pub(crate) fn is_for(&self, dict: &PdfDict) -> bool {
        self.dict == *dict
    }

    /// Entry `name` of a category such as `XObject`, without following references.
    pub fn entry(&self, doc: &PdfDoc, category: &str, name: &[u8]) -> NovaResult<PdfObj> {
        let dict = doc.dict_get(&self.dict, category)?;
        dict.as_dict()
            .and_then(|d| d.get(name))
            .cloned()
            .ok_or_else(|| {
                bad(format!(
                    "/{} is not in the /{category} resources",
                    String::from_utf8_lossy(name)
                ))
            })
    }
}

/// Soft mask dictionary (§11.6.5.2).
#[derive(Debug, Clone)]
pub struct SoftMaskDict {
    pub kind: SoftMaskKind,
    /// Identity of `group`, used to recognize recursion and repeated use.
    pub group_ref: Option<ObjRef>,
    pub group: PdfStream,
    pub transfer: Option<Arc<PdfFunction>>,
}

/// Graphics state parameter dictionary (Table 58). Absent parameters are `None`.
#[derive(Debug, Clone, Default)]
pub struct ExtGState {
    pub stroke_adjust: Option<bool>,
    pub line_width: Option<f64>,
    pub line_cap: Option<LineCap>,
    pub line_join: Option<LineJoin>,
    pub miter_limit: Option<f64>,
    pub dash: Option<(Vec<f64>, f64)>,
    pub font: Option<(PdfObj, f64)>,
    pub overprint_stroke: Option<bool>,
    pub overprint_fill: Option<bool>,
    pub overprint_mode: Option<i64>,
    pub stroke_alpha: Option<f64>,
    pub fill_alpha: Option<f64>,
    pub alpha_is_shape: Option<bool>,
    pub text_knockout: Option<bool>,
    pub blend_mode: Option<BlendMode>,
    /// `Some(None)` is `/SMask /None`, which removes the current mask.
    pub soft_mask: Option<Option<Rc<SoftMaskDict>>>,
}

/// Soft cap on cross-page resource cache entries to keep hostile PDFs bounded.
const MAX_CACHED_ENTRIES: usize = 4_096;

/// Builds typed resources from PDF objects, sharing functions reached through references.
pub struct ResourceLoader<'a> {
    pub doc: &'a PdfDoc,
    pub budget: Budget,
    functions: RefCell<HashMap<ObjRef, Arc<PdfFunction>>>,
    color_spaces: RefCell<HashMap<ObjRef, (ColorSpace, usize)>>,
    ext_gstates: RefCell<HashMap<ObjRef, Rc<ExtGState>>>,
    shadings: RefCell<HashMap<ObjRef, Rc<Shading>>>,
    fonts: RefCell<HashMap<ObjRef, Rc<Font>>>,
    tilings: RefCell<HashMap<ObjRef, Rc<Pattern>>>,
    /// ICC profiles; `None` for those that are not interpreted.
    profiles: RefCell<HashMap<ObjRef, Option<Profile>>>,
    /// Entries of each resource category from which no blend mode can be reached.
    unblended: RefCell<HashSet<(&'static str, ObjRef)>>,
    /// Entries of each resource category that cannot show through (opaque).
    opaque_entries: RefCell<HashSet<(&'static str, ObjRef)>>,
    /// Entries of each resource category from which no tiling pattern can be reached.
    tileless_entries: RefCell<HashSet<(&'static str, ObjRef)>>,
    /// Bytes of the streams decoded so far.
    decoded: Cell<usize>,
    /// Set when a colour space is looked up by its name in some resources.
    pub(crate) names_used: Cell<bool>,
    /// Deepest `space()` recursion level reached while loading the current colour space.
    max_space_depth: Cell<usize>,
    /// Loads fonts in other threads.
    gallery: RefCell<Option<Arc<Gallery>>>,
}

impl<'a> ResourceLoader<'a> {
    pub fn new(doc: &'a PdfDoc, budget: Budget) -> Self {
        Self {
            doc,
            budget,
            functions: RefCell::default(),
            color_spaces: RefCell::default(),
            ext_gstates: RefCell::default(),
            shadings: RefCell::default(),
            fonts: RefCell::default(),
            tilings: RefCell::default(),
            profiles: RefCell::default(),
            unblended: RefCell::default(),
            opaque_entries: RefCell::default(),
            tileless_entries: RefCell::default(),
            decoded: Cell::new(0),
            names_used: Cell::new(false),
            max_space_depth: Cell::new(0),
            gallery: RefCell::default(),
        }
    }

    /// Sets where the fonts that nobody has asked for yet may be.
    pub(crate) fn set_gallery(&self, gallery: Option<Arc<Gallery>>) {
        self.gallery.replace(gallery);
    }

    /// Fonts that have been loaded.
    pub(crate) fn known_fonts(&self) -> HashSet<ObjRef> {
        self.fonts.borrow().keys().copied().collect()
    }

    /// Whether the font with reference `key` has already been loaded.
    pub(crate) fn has_font(&self, key: ObjRef) -> bool {
        self.fonts.borrow().contains_key(&key)
    }

    /// Contents of a stream that something is going to be built from.
    pub(crate) fn decode(&self, stream: &PdfStream) -> NovaResult<Vec<u8>> {
        let data = self.doc.stream_decoded_bytes(stream)?;
        self.add_decoded(data.len());
        Ok(data)
    }

    /// Bytes of the streams decoded so far.
    pub(crate) fn decoded(&self) -> usize {
        self.decoded.get()
    }

    /// Counts bytes that something was built from with another loader.
    pub(crate) fn add_decoded(&self, bytes: usize) {
        self.decoded.set(self.decoded.get().saturating_add(bytes));
    }

    /// Rough estimation, from above, of the bytes that the resources built so far come from.
    pub(crate) fn retained(&self) -> usize {
        /// Of the outline of a glyph.
        const GLYPH: usize = 2048;
        let fonts = self.fonts.borrow();
        let glyphs: usize = fonts.values().map(|f| f.known_glyphs()).sum();
        self.decoded.get().saturating_add(glyphs * GLYPH)
    }

    // ---- Basic values -------------------------------------------------------------------------

    /// Numbers of an array; `None` if the entry is absent, not an array or has other values.
    pub fn numbers(&self, dict: &PdfDict, key: &str) -> Option<Vec<f64>> {
        let value = self.doc.dict_get(dict, key).ok()?;
        self.number_array(&value)
    }

    fn number_array(&self, value: &PdfObj) -> Option<Vec<f64>> {
        value
            .as_array()?
            .iter()
            .map(|v| match v {
                PdfObj::Ref(_) => self.doc.resolve(v).ok()?.as_f64(),
                direct => direct.as_f64(),
            })
            .collect()
    }

    fn fixed<const N: usize>(&self, dict: &PdfDict, key: &str) -> Option<[f64; N]> {
        self.numbers(dict, key)?.get(..N)?.try_into().ok()
    }

    pub fn rect(&self, dict: &PdfDict, key: &str) -> Option<Rect> {
        self.fixed(dict, key)
            .map(|[x0, y0, x1, y1]| Rect::new(x0, y0, x1, y1))
    }

    /// Matrix entry, identity when absent or malformed.
    pub fn matrix(&self, dict: &PdfDict, key: &str) -> Matrix {
        self.fixed(dict, key)
            .map_or(Matrix::IDENTITY, |[a, b, c, d, e, f]| {
                Matrix::new(a, b, c, d, e, f)
            })
    }

    pub fn number(&self, dict: &PdfDict, key: &str) -> Option<f64> {
        self.doc.dict_get(dict, key).ok()?.as_f64()
    }

    pub fn integer(&self, dict: &PdfDict, key: &str) -> Option<i64> {
        self.doc.dict_get(dict, key).ok()?.as_i64()
    }

    pub fn boolean(&self, dict: &PdfDict, key: &str) -> Option<bool> {
        self.doc.dict_get(dict, key).ok()?.as_bool()
    }

    fn pairs(&self, dict: &PdfDict, key: &str) -> Option<Vec<(f64, f64)>> {
        let values = self.numbers(dict, key)?;
        Some(values.chunks_exact(2).map(|p| (p[0], p[1])).collect())
    }

    // ---- Functions ----------------------------------------------------------------------------

    pub fn function(&self, obj: &PdfObj) -> NovaResult<Arc<PdfFunction>> {
        self.function_at(obj, &mut Vec::new(), 0)
    }

    /// `/Function` of a shading: one function, or an array with one function per component.
    fn function_list(&self, obj: &PdfObj) -> NovaResult<Vec<Arc<PdfFunction>>> {
        match self.doc.resolve(obj)? {
            PdfObj::Array(items) => items.iter().map(|f| self.function(f)).collect(),
            _ => Ok(vec![self.function(obj)?]),
        }
    }

    /// `open` holds the functions being built, to detect cycles. Finished ones are shared, so a
    /// tree that references the same children many times is built once per distinct child.
    fn function_at(
        &self,
        obj: &PdfObj,
        open: &mut Vec<ObjRef>,
        depth: usize,
    ) -> NovaResult<Arc<PdfFunction>> {
        if depth >= self.budget.max_recursion_depth {
            return Err(NovaError::LimitExceeded("functions nested too deep".into()));
        }
        let key = obj.as_ref();
        if let Some(r) = key {
            if let Some(done) = self.functions.borrow().get(&r) {
                return Ok(Arc::clone(done));
            }
            if open.contains(&r) {
                return Err(NovaError::Function(format!("function {r} contains itself")));
            }
            open.push(r);
        }
        let object = self.doc.resolve(obj)?;
        let function = Arc::new(self.build_function(&object, open, depth)?);
        if let Some(r) = key {
            open.pop();
            self.functions.borrow_mut().insert(r, Arc::clone(&function));
        }
        Ok(function)
    }

    fn build_function(
        &self,
        object: &PdfObj,
        open: &mut Vec<ObjRef>,
        depth: usize,
    ) -> NovaResult<PdfFunction> {
        let invalid = |what: &str| NovaError::Function(format!("function: {what}"));
        let dict = object
            .as_dict()
            .ok_or_else(|| invalid("not a dictionary"))?;
        let domain = self
            .pairs(dict, "Domain")
            .filter(|d| !d.is_empty())
            .ok_or_else(|| invalid("missing /Domain"))?;
        let range = self.pairs(dict, "Range");
        let data = || {
            let stream = object.as_stream().ok_or_else(|| invalid("not a stream"))?;
            self.decode(stream)
        };
        match self.integer(dict, "FunctionType") {
            Some(0) => {
                let size = self
                    .numbers(dict, "Size")
                    .ok_or_else(|| invalid("missing /Size"))?
                    .iter()
                    .map(|s| *s as u32)
                    .collect();
                Ok(PdfFunction::Sampled(SampledFunction::new(
                    domain,
                    range.ok_or_else(|| invalid("missing /Range"))?,
                    size,
                    self.integer(dict, "BitsPerSample")
                        .and_then(|b| u8::try_from(b).ok())
                        .unwrap_or(0),
                    // Cubic interpolation is optional and any other order is an error of the file.
                    if self.integer(dict, "Order") == Some(3) {
                        3
                    } else {
                        1
                    },
                    self.pairs(dict, "Encode"),
                    self.pairs(dict, "Decode"),
                    data()?,
                )?))
            }
            Some(2) => Ok(PdfFunction::Exponential(ExponentialFunction::new(
                domain[0],
                range,
                self.numbers(dict, "C0").unwrap_or_else(|| vec![0.0]),
                self.numbers(dict, "C1").unwrap_or_else(|| vec![1.0]),
                self.number(dict, "N")
                    .ok_or_else(|| invalid("missing /N"))?,
            )?)),
            Some(3) => {
                let children = self.doc.dict_get(dict, "Functions")?;
                let children = children
                    .as_array()
                    .ok_or_else(|| invalid("missing /Functions"))?
                    .iter()
                    .map(|f| self.function_at(f, open, depth + 1))
                    .collect::<NovaResult<Vec<_>>>()?;
                Ok(PdfFunction::Stitching(StitchingFunction::new(
                    domain[0],
                    range,
                    children,
                    self.numbers(dict, "Bounds").unwrap_or_default(),
                    self.pairs(dict, "Encode").unwrap_or_default(),
                )?))
            }
            Some(4) => Ok(PdfFunction::PostScript(PostScriptFunction::parse(
                domain,
                range.ok_or_else(|| invalid("missing /Range"))?,
                &data()?,
            )?)),
            _ => Err(invalid("unknown /FunctionType")),
        }
    }

    // ---- Colour spaces ------------------------------------------------------------------------

    /// Operand of `cs`/`CS` or value of an image's `/ColorSpace`.
    pub fn color_space(
        &self,
        obj: &PdfObj,
        resources: Option<&Resources>,
    ) -> NovaResult<Arc<ColorSpace>> {
        let Some(resources) = resources else {
            return Ok(Arc::new(self.space(obj, None, 0)?));
        };
        let build = || {
            let space = self.space(obj, Some(resources), 0)?;
            Ok(self.with_defaults(space, resources))
        };
        match obj {
            PdfObj::Name(name) if device_space(name).is_none() => {
                self.names_used.set(true);
                resources.color_spaces.get_or(name, build)
            }
            _ => build(),
        }
    }

    /// The space that `resources` give instead of a device one that is selected (§8.6.5.6),
    /// including the base of `/Indexed` and the alternate of `/Separation`/`/DeviceN`.
    /// Spaces used to define the defaults themselves are resolved via `space()` without this step.
    fn with_defaults(&self, space: ColorSpace, resources: &Resources) -> Arc<ColorSpace> {
        Arc::new(self.apply_defaults(space, resources))
    }

    fn apply_defaults(&self, space: ColorSpace, resources: &Resources) -> ColorSpace {
        if let Some(default) = self.default_space(&space, resources) {
            self.names_used.set(true);
            return (*default).clone();
        }
        match space {
            ColorSpace::Pattern {
                underlying: Some(base),
            } => ColorSpace::Pattern {
                underlying: Some(Box::new(self.apply_defaults(*base, resources))),
            },
            ColorSpace::Indexed {
                base,
                hival,
                lookup,
            } => ColorSpace::Indexed {
                base: Box::new(self.apply_defaults(*base, resources)),
                hival,
                lookup,
            },
            ColorSpace::Separation {
                name,
                alternate,
                tint_transform,
            } => ColorSpace::Separation {
                name,
                alternate: Box::new(self.apply_defaults(*alternate, resources)),
                tint_transform,
            },
            ColorSpace::DeviceN {
                names,
                alternate,
                tint_transform,
            } => ColorSpace::DeviceN {
                names,
                alternate: Box::new(self.apply_defaults(*alternate, resources)),
                tint_transform,
            },
            other => other,
        }
    }

    fn uses_default(&self, space: &ColorSpace, resources: &Resources) -> bool {
        if self.default_space(space, resources).is_some() {
            return true;
        }
        match space {
            ColorSpace::Pattern {
                underlying: Some(base),
            }
            | ColorSpace::Indexed { base, .. } => self.uses_default(base, resources),
            ColorSpace::Separation { alternate, .. } | ColorSpace::DeviceN { alternate, .. } => {
                self.uses_default(alternate, resources)
            }
            _ => false,
        }
    }

    /// `/DefaultGray`, `/DefaultRGB` or `/DefaultCMYK`, if `space` is the device space that one of
    /// them replaces.
    pub(crate) fn default_space(
        &self,
        space: &ColorSpace,
        resources: &Resources,
    ) -> Option<Arc<ColorSpace>> {
        let place = match space {
            ColorSpace::DeviceGray => 0,
            ColorSpace::DeviceRGB => 1,
            ColorSpace::DeviceCMYK => 2,
            _ => return None,
        };
        self.default_spaces(resources)[place].clone()
    }

    /// Whether some device space is not used as such.
    pub(crate) fn has_default_spaces(&self, resources: &Resources) -> bool {
        self.default_spaces(resources).iter().any(Option::is_some)
    }

    /// Whether the resources change what `space`, the entry of an image, says by itself.
    pub(crate) fn is_replaced(&self, space: Option<&PdfObj>, resources: &Resources) -> bool {
        self.has_default_spaces(resources)
            && space
                .and_then(|space| self.space(space, None, 0).ok())
                .is_some_and(|space| self.uses_default(&space, resources))
    }

    fn default_spaces<'r>(&self, resources: &'r Resources) -> &'r [Option<Arc<ColorSpace>>; 3] {
        use ColorSpace::{DeviceCMYK, DeviceGray, DeviceRGB};
        resources.default_spaces.get_or_init(|| {
            let entry = resources.dict.get("ColorSpace");
            let shared;
            let known = match entry {
                Some(PdfObj::Ref(r)) => match self.doc.resolve_ref(*r).ok() {
                    Some(obj) => {
                        shared = obj;
                        shared.as_dict()
                    }
                    None => None,
                },
                Some(direct) => direct.as_dict(),
                None => None,
            };
            let find = |name: &str, device: ColorSpace| {
                let space = self.space(known?.get(name)?, Some(resources), 0).ok()?;
                let is_allowed = !matches!(
                    space,
                    ColorSpace::Lab { .. }
                        | ColorSpace::Indexed { .. }
                        | ColorSpace::Pattern { .. }
                );
                // Usually it is a profile that the device space already stands for.
                let adds_nothing = match &space {
                    ColorSpace::IccBased { alternate, .. } => **alternate == device,
                    space => *space == device,
                };
                let fits = space.num_components() == device.num_components();
                (is_allowed && fits && !adds_nothing).then(|| Arc::new(space))
            };
            [
                find("DefaultGray", DeviceGray),
                find("DefaultRGB", DeviceRGB),
                find("DefaultCMYK", DeviceCMYK),
            ]
        })
    }

    fn space(
        &self,
        obj: &PdfObj,
        resources: Option<&Resources>,
        depth: usize,
    ) -> NovaResult<ColorSpace> {
        let invalid = |what: &str| NovaError::Color(format!("colour space: {what}"));
        // Every level has a single parent space, so a depth limit also ends cycles.
        if depth >= MAX_COLOR_SPACE_DEPTH {
            return Err(invalid("nested too deep or defined by itself"));
        }
        if let Some(r) = obj.as_ref()
            && let Some((known, sub_depth)) = self.color_spaces.borrow().get(&r)
        {
            let peak = depth.saturating_add(*sub_depth);
            if peak >= MAX_COLOR_SPACE_DEPTH {
                return Err(invalid("nested too deep or defined by itself"));
            }
            self.max_space_depth
                .set(self.max_space_depth.get().max(peak));
            return Ok(known.clone());
        }
        let prev_used = self.names_used.replace(false);
        let prev_max = self.max_space_depth.replace(depth);
        let result = self.space_uncached(obj, resources, depth);
        let used = self.names_used.get();
        let reached = self.max_space_depth.get();
        self.names_used.set(prev_used || used);
        self.max_space_depth.set(prev_max.max(reached));
        let space = result?;
        if !used && let Some(r) = obj.as_ref() {
            let mut cache = self.color_spaces.borrow_mut();
            if cache.len() < MAX_CACHED_ENTRIES {
                cache.insert(r, (space.clone(), reached.saturating_sub(depth)));
            }
        }
        Ok(space)
    }

    fn space_uncached(
        &self,
        obj: &PdfObj,
        resources: Option<&Resources>,
        depth: usize,
    ) -> NovaResult<ColorSpace> {
        let invalid = |what: &str| NovaError::Color(format!("colour space: {what}"));
        let object = self.doc.resolve(obj)?;
        let items = match &object {
            PdfObj::Name(name) => {
                if let Some(device) = device_space(name) {
                    return Ok(device);
                }
                self.names_used.set(true);
                let named = resources.map(|r| r.entry(self.doc, "ColorSpace", name));
                if let Some(Ok(value)) = named {
                    return self.space(&value, resources, depth + 1);
                }
                return abbreviated_space(name).ok_or_else(|| {
                    invalid(&format!("unknown name /{}", String::from_utf8_lossy(name)))
                });
            }
            PdfObj::Array(items) => items,
            // Seen in real files: the profile stream itself instead of its array.
            PdfObj::Stream(stream) => {
                return self.icc_space(obj.as_ref(), stream, resources, depth);
            }
            _ => return Err(invalid("neither a name nor an array")),
        };
        let family = items.first().map(|f| self.doc.resolve(f)).transpose()?;
        let family = family
            .as_ref()
            .and_then(PdfObj::as_name)
            .ok_or_else(|| invalid("array without a family name"))?;
        let item = |i: usize| items.get(i).ok_or_else(|| invalid("array too short"));
        let nested = |i: usize| self.space(item(i)?, resources, depth + 1);
        let params = || -> NovaResult<PdfDict> {
            let value = self.doc.resolve(item(1)?)?;
            let dict = value.as_dict().cloned();
            dict.ok_or_else(|| invalid("missing dictionary"))
        };
        let white = |dict: &PdfDict| {
            self.fixed(dict, "WhitePoint")
                .unwrap_or([0.9505, 1.0, 1.089])
        };
        let black = |dict: &PdfDict| self.fixed(dict, "BlackPoint").unwrap_or([0.0; 3]);
        match family {
            b"Indexed" | b"I" => {
                let base = nested(1)?;
                if matches!(
                    base,
                    ColorSpace::Indexed { .. } | ColorSpace::Pattern { .. }
                ) {
                    return Err(invalid("invalid base of /Indexed"));
                }
                let hival = self.doc.resolve(item(2)?)?.as_f64().unwrap_or(0.0);
                let hival = hival.clamp(0.0, 255.0) as u8;
                let mut lookup = match self.doc.resolve(item(3)?)? {
                    PdfObj::String(bytes) => bytes,
                    PdfObj::Stream(stream) => self.decode(&stream)?,
                    _ => return Err(invalid("invalid lookup table")),
                };
                // A short table leaves the last entries at the minimum of each component.
                lookup.resize((usize::from(hival) + 1) * base.num_components(), 0);
                Ok(ColorSpace::Indexed {
                    base: Box::new(base),
                    hival,
                    lookup,
                })
            }
            b"Separation" => {
                let name = self.doc.resolve(item(1)?)?;
                let name = name.as_name().ok_or_else(|| invalid("missing colorant"))?;
                let alternate = nested(2)?;
                let tint_transform = self.function(item(3)?)?;
                check_tint(&tint_transform, 1, &alternate)?;
                Ok(ColorSpace::Separation {
                    name: name.to_vec(),
                    alternate: Box::new(alternate),
                    tint_transform,
                })
            }
            b"DeviceN" => {
                let names = self.doc.resolve(item(1)?)?;
                let names = names
                    .as_array()
                    .ok_or_else(|| invalid("missing colorants"))?
                    .iter()
                    .map(|n| {
                        let name = self.doc.resolve(n)?;
                        let name = name.as_name().map(<[u8]>::to_vec);
                        name.ok_or_else(|| invalid("invalid colorant"))
                    })
                    .collect::<NovaResult<Vec<_>>>()?;
                let alternate = nested(2)?;
                let tint_transform = self.function(item(3)?)?;
                check_tint(&tint_transform, names.len(), &alternate)?;
                Ok(ColorSpace::DeviceN {
                    names,
                    alternate: Box::new(alternate),
                    tint_transform,
                })
            }
            b"Lab" => {
                let dict = params()?;
                Ok(ColorSpace::Lab {
                    white_point: white(&dict),
                    black_point: black(&dict),
                    range: self
                        .fixed(&dict, "Range")
                        .unwrap_or([-100.0, 100.0, -100.0, 100.0]),
                })
            }
            b"CalGray" => {
                let dict = params()?;
                Ok(ColorSpace::CalGray {
                    white_point: white(&dict),
                    black_point: black(&dict),
                    gamma: self.number(&dict, "Gamma").unwrap_or(1.0),
                })
            }
            b"CalRGB" => {
                let dict = params()?;
                Ok(ColorSpace::CalRGB {
                    white_point: white(&dict),
                    black_point: black(&dict),
                    gamma: self.fixed(&dict, "Gamma").unwrap_or([1.0; 3]),
                    matrix: self
                        .fixed(&dict, "Matrix")
                        .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
                })
            }
            b"ICCBased" => match self.doc.resolve(item(1)?)? {
                PdfObj::Stream(stream) => {
                    self.icc_space(item(1)?.as_ref(), &stream, resources, depth)
                }
                _ => Err(invalid("missing ICC profile")),
            },
            b"Pattern" => Ok(ColorSpace::Pattern {
                underlying: match items.get(1) {
                    Some(base) => match self.space(base, resources, depth + 1)? {
                        ColorSpace::Pattern { .. } => {
                            return Err(invalid("invalid underlying space of /Pattern"));
                        }
                        base => Some(Box::new(base)),
                    },
                    None => None,
                },
            }),
            // `[/DeviceRGB]`, and the obsolete `[/CalCMYK dict]` that §8.6.5.1 equates to CMYK.
            b"CalCMYK" => Ok(ColorSpace::DeviceCMYK),
            other => device_space(other)
                .or_else(|| abbreviated_space(other))
                .ok_or_else(|| {
                    let name = String::from_utf8_lossy(other);
                    NovaError::Unsupported(format!("colour space /{name}"))
                }),
        }
    }

    /// Space of an ICC profile (§8.6.5.5). If it cannot be interpreted, `/Alternate` stands for it,
    /// or else the device space with the same number of components (Table 66).
    fn icc_space(
        &self,
        key: Option<ObjRef>,
        stream: &PdfStream,
        resources: Option<&Resources>,
        depth: usize,
    ) -> NovaResult<ColorSpace> {
        let n = self.integer(&stream.dict, "N").unwrap_or(0);
        if let (Ok(components @ (1 | 3 | 4)), Some(space)) = (
            u8::try_from(n),
            self.profile(key, stream, n as usize).map(|p| p.space),
        ) {
            return ColorSpace::icc_based(components, Some(space));
        }
        let alternate = stream
            .dict
            .get("Alternate")
            .and_then(|a| self.space(a, resources, depth + 1).ok())
            .filter(|a| !matches!(a, ColorSpace::Pattern { .. }))
            .filter(|a| n <= 0 || a.num_components() as i64 == n);
        let n = match &alternate {
            Some(a) => a.num_components() as i64,
            None => n,
        };
        ColorSpace::icc_based(u8::try_from(n).unwrap_or(0), alternate)
    }

    fn profile(
        &self,
        key: Option<ObjRef>,
        stream: &PdfStream,
        components: usize,
    ) -> Option<Profile> {
        if !matches!(components, 1 | 3 | 4) {
            return None;
        }
        if let Some(known) = key.and_then(|k| self.profiles.borrow().get(&k).cloned()) {
            return known;
        }
        let data = self.doc.stream_decoded_bytes(stream).ok();
        let profile = data.and_then(|data| Profile::parse(&data, components));
        if let Some(key) = key {
            self.profiles.borrow_mut().insert(key, profile.clone());
        }
        profile
    }

    /// Definition of `space` as light that adds up, if it is one of those spaces.
    pub(crate) fn additive(&self, space: &ColorSpace) -> Option<Arc<Additive>> {
        let ColorSpace::DeviceN { tint_transform, .. } = space else {
            return Additive::calibrated(space).map(Arc::new);
        };
        let profiles = self.profiles.borrow();
        let mut known = profiles.values().flatten();
        let found = known.find(|p| {
            matches!(&p.space, ColorSpace::DeviceN { tint_transform: t, .. } if Arc::ptr_eq(t, tint_transform))
        });
        found.and_then(|p| p.additive.clone())
    }

    /// Whether the colour of the mean of some samples is close to the mean of their colours, as in
    /// spaces defined by the light of their components. Between two indices, or two inks, there
    /// may be anything.
    pub(crate) fn has_mean_colors(&self, space: &ColorSpace) -> bool {
        match space {
            ColorSpace::DeviceGray
            | ColorSpace::DeviceRGB
            | ColorSpace::DeviceCMYK
            | ColorSpace::CalGray { .. }
            | ColorSpace::CalRGB { .. } => true,
            ColorSpace::IccBased { alternate, .. } => {
                self.has_mean_colors(alternate) || self.is_from_profile(alternate)
            }
            _ => false,
        }
    }

    /// Whether `space` stands for the curves of a profile, instead of being defined by the file.
    fn is_from_profile(&self, space: &ColorSpace) -> bool {
        let tint = |space: &ColorSpace| match space {
            ColorSpace::Separation { tint_transform, .. }
            | ColorSpace::DeviceN { tint_transform, .. } => Some(Arc::clone(tint_transform)),
            _ => None,
        };
        let profiles = self.profiles.borrow();
        let mut known = profiles.values().flatten().filter_map(|p| tint(&p.space));
        tint(space).is_some_and(|tint| known.any(|t| Arc::ptr_eq(&t, &tint)))
    }

    // ---- Shadings -----------------------------------------------------------------------------

    pub fn named_shading(&self, resources: &Resources, name: &[u8]) -> NovaResult<Rc<Shading>> {
        resources.shadings.get_or(name, || {
            let obj = resources.entry(self.doc, "Shading", name)?;
            let cacheable = !self.has_default_spaces(resources);
            if cacheable
                && let Some(r) = obj.as_ref()
                && let Some(known) = self.shadings.borrow().get(&r)
            {
                return Ok(Rc::clone(known));
            }
            let prev_used = self.names_used.replace(false);
            let built = self.shading(&obj, Some(resources));
            let used = self.names_used.get();
            self.names_used.set(prev_used || used);
            let shading = Rc::new(built?);
            if cacheable
                && !used
                && let Some(r) = obj.as_ref()
            {
                let mut cache = self.shadings.borrow_mut();
                if cache.len() < MAX_CACHED_ENTRIES {
                    cache.insert(r, Rc::clone(&shading));
                }
            }
            Ok(shading)
        })
    }

    pub fn shading(&self, obj: &PdfObj, resources: Option<&Resources>) -> NovaResult<Shading> {
        let object = self.doc.resolve(obj)?;
        let dict = object
            .as_dict()
            .ok_or_else(|| bad("shading is not a dictionary"))?;
        let missing = |key: &str| bad(format!("shading without a valid /{key}"));
        let color_space = dict
            .get("ColorSpace")
            .ok_or_else(|| missing("ColorSpace"))?;
        let color_space = self.color_space(color_space, resources)?;
        if matches!(*color_space, ColorSpace::Pattern { .. }) {
            return Err(missing("ColorSpace"));
        }
        let components = color_space.num_components();
        let functions = match dict.get("Function") {
            Some(f) => self.function_list(f)?,
            None => Vec::new(),
        };
        let kind = self.integer(dict, "ShadingType").unwrap_or(0);
        let inputs = if kind == 1 { 2 } else { 1 };
        let outputs_fit = match functions.as_slice() {
            [] => kind >= 4,
            [single] => single.num_outputs() == components,
            several => several.len() == components && several.iter().all(|f| f.num_outputs() == 1),
        };
        if !outputs_fit || functions.iter().any(|f| f.num_inputs() != inputs) {
            return Err(missing("Function"));
        }

        let domain = self.fixed(dict, "Domain").unwrap_or([0.0, 1.0]);
        let extend = self.doc.dict_get(dict, "Extend")?;
        let extend = [0, 1].map(|i| {
            let value = extend.as_array().and_then(|a| a.get(i));
            value.and_then(|v| self.doc.resolve(v).ok()?.as_bool()) == Some(true)
        });
        let bits = |key: &str| {
            let value = self.integer(dict, key).and_then(|v| u8::try_from(v).ok());
            value.ok_or_else(|| missing(key))
        };
        let decode = || {
            self.numbers(dict, "Decode")
                .ok_or_else(|| missing("Decode"))
        };
        let data = || {
            let stream = object.as_stream();
            let stream = stream.ok_or_else(|| bad("mesh shading is not a stream"))?;
            self.decode(stream)
        };
        let kind = match kind {
            1 => ShadingKind::FunctionBased {
                domain: self.fixed(dict, "Domain").unwrap_or([0.0, 1.0, 0.0, 1.0]),
                matrix: self.matrix(dict, "Matrix"),
                functions,
            },
            2 => ShadingKind::Axial {
                coords: self
                    .fixed(dict, "Coords")
                    .ok_or_else(|| missing("Coords"))?,
                domain,
                extend,
                functions,
            },
            3 => {
                let coords: [f64; 6] = self
                    .fixed(dict, "Coords")
                    .ok_or_else(|| missing("Coords"))?;
                if coords[2] < 0.0 || coords[5] < 0.0 {
                    return Err(missing("Coords"));
                }
                ShadingKind::Radial {
                    coords,
                    domain,
                    extend,
                    functions,
                }
            }
            4 => ShadingKind::FreeFormGouraud {
                bits_per_coordinate: bits("BitsPerCoordinate")?,
                bits_per_component: bits("BitsPerComponent")?,
                bits_per_flag: bits("BitsPerFlag")?,
                decode: decode()?,
                functions,
                data: data()?,
            },
            5 => ShadingKind::LatticeGouraud {
                bits_per_coordinate: bits("BitsPerCoordinate")?,
                bits_per_component: bits("BitsPerComponent")?,
                vertices_per_row: self
                    .integer(dict, "VerticesPerRow")
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| missing("VerticesPerRow"))?,
                decode: decode()?,
                functions,
                data: data()?,
            },
            6 => ShadingKind::CoonsPatch {
                bits_per_coordinate: bits("BitsPerCoordinate")?,
                bits_per_component: bits("BitsPerComponent")?,
                bits_per_flag: bits("BitsPerFlag")?,
                decode: decode()?,
                functions,
                data: data()?,
            },
            7 => ShadingKind::TensorPatch {
                bits_per_coordinate: bits("BitsPerCoordinate")?,
                bits_per_component: bits("BitsPerComponent")?,
                bits_per_flag: bits("BitsPerFlag")?,
                decode: decode()?,
                functions,
                data: data()?,
            },
            _ => return Err(missing("ShadingType")),
        };
        Ok(Shading {
            background: self
                .numbers(dict, "Background")
                .filter(|b| b.len() == components),
            bbox: self.rect(dict, "BBox"),
            color_space: (*color_space).clone(),
            kind,
            ramps: Default::default(),
        })
    }

    // ---- Patterns and fonts -------------------------------------------------------------------

    pub(crate) fn named_pattern(
        &self,
        resources: &Resources,
        name: &[u8],
    ) -> NovaResult<Rc<Pattern>> {
        resources.patterns.get_or(name, || {
            let obj = resources.entry(self.doc, "Pattern", name)?;
            // The meaning of a tiling pattern does not depend on the resources that name it.
            let key = obj.as_ref();
            if let Some(known) = key.and_then(|k| self.tilings.borrow().get(&k).cloned()) {
                return Ok(known);
            }
            let pattern = Rc::new(Pattern::load(self, &obj, resources)?);
            if let (Some(key), Pattern::Tiling(_)) = (key, &*pattern) {
                self.tilings.borrow_mut().insert(key, Rc::clone(&pattern));
            }
            Ok(pattern)
        })
    }

    pub(crate) fn named_font(&self, resources: &Resources, name: &[u8]) -> NovaResult<Rc<Font>> {
        resources.fonts.get_or(name, || {
            self.font(&resources.entry(self.doc, "Font", name)?)
        })
    }

    /// Font dictionary, usually given by reference. Several resource dictionaries often share one.
    pub(crate) fn font(&self, obj: &PdfObj) -> NovaResult<Rc<Font>> {
        let key = obj.as_ref();
        if let Some(known) = key.and_then(|k| self.fonts.borrow().get(&k).cloned()) {
            return Ok(known);
        }
        let gallery = self.gallery.borrow().clone();
        let ahead = gallery
            .zip(key)
            .and_then(|(gallery, key)| gallery.font(key));
        let font = Rc::new(match ahead {
            Some((font, decoded)) => {
                self.add_decoded(decoded);
                Font::Outline(font)
            }
            None => Font::load(self, obj)?,
        });
        if let Some(key) = key {
            self.fonts.borrow_mut().insert(key, Rc::clone(&font));
        }
        Ok(font)
    }

    // ---- What some content may do ----------------------------------------------------------------

    /// Whether content using `resources` can select a blend mode, directly or through what it
    /// invokes. Otherwise it gives the same result over any backdrop. Conservative.
    pub(crate) fn may_blend(&self, resources: &Resources) -> bool {
        *resources.may_blend.get_or_init(|| {
            let mut seen = HashSet::new();
            let known = self.unblended.borrow();
            let found = self.reaches(&resources.dict, &known, &mut seen, |category, entry| {
                self.parameters(category, entry).is_some_and(|params| {
                    // Its font may be of type 3, with resources of its own.
                    params.contains_key("Font") || self.sets_blend_mode(&params)
                })
            });
            drop(known);
            if !found {
                let mut cache = self.unblended.borrow_mut();
                let room = MAX_CACHED_ENTRIES.saturating_sub(cache.len());
                cache.extend(seen.into_iter().take(room));
            }
            found
        })
    }

    /// Whether content using `resources` can paint something that lets see what is below, apart
    /// from the edges of the objects. Conservative.
    pub(crate) fn may_show_through(&self, resources: &Resources) -> bool {
        *resources.may_show_through.get_or_init(|| {
            let mut seen = HashSet::new();
            let known = self.opaque_entries.borrow();
            let found = self.reaches(&resources.dict, &known, &mut seen, |category, entry| {
                let is_translucent = self.parameters(category, entry).is_some_and(|params| {
                    let is_opaque = |key| match params.get(key) {
                        None => true,
                        Some(_) => self.number(&params, key).is_some_and(|a| a >= 1.0),
                    };
                    let mask = self.doc.dict_get(&params, "SMask");
                    let is_masked = !matches!(mask, Ok(PdfObj::Null | PdfObj::Name(_)));
                    params.contains_key("Font")
                        || is_masked
                        || !is_opaque("ca")
                        || !is_opaque("CA")
                        || self.sets_blend_mode(&params)
                });
                let has_mask = category == "XObject"
                    && entry.as_dict().is_some_and(|image| {
                        image.contains_key("SMask") || image.contains_key("SMaskInData")
                    });
                is_translucent || has_mask
            });
            drop(known);
            if !found {
                let mut cache = self.opaque_entries.borrow_mut();
                let room = MAX_CACHED_ENTRIES.saturating_sub(cache.len());
                cache.extend(seen.into_iter().take(room));
            }
            found
        })
    }

    /// Graphics state parameters that an entry of a resource category can set.
    fn parameters(&self, category: &str, entry: &PdfObj) -> Option<PdfDict> {
        let dict = entry.as_dict()?;
        match category {
            "ExtGState" => Some(dict.clone()),
            "Pattern" => {
                let params = self.doc.dict_get(dict, "ExtGState").ok()?;
                params.as_dict().cloned()
            }
            _ => None,
        }
    }

    /// Whether some parameters may set a blend mode other than the normal one.
    fn sets_blend_mode(&self, params: &PdfDict) -> bool {
        let Some(bm) = params.get("BM") else {
            return false;
        };
        let mode = self
            .doc
            .resolve(bm)
            .map_or(Some(BlendMode::Multiply), |m| self.blend_mode(&m));
        mode.is_some_and(|m| m != BlendMode::Normal)
    }

    /// Whether content using `resources` can paint with tiling patterns, directly or through the
    /// forms and glyphs that it invokes. Conservative.
    pub(crate) fn has_tiles(&self, resources: &Resources) -> bool {
        *resources.has_tiles.get_or_init(|| {
            let mut seen = HashSet::new();
            let known = self.tileless_entries.borrow();
            let found = self.reaches(&resources.dict, &known, &mut seen, |category, entry| {
                category == "Pattern"
                    && entry
                        .as_dict()
                        .is_some_and(|d| self.integer(d, "PatternType") != Some(2))
            });
            drop(known);
            if !found {
                let mut cache = self.tileless_entries.borrow_mut();
                let room = MAX_CACHED_ENTRIES.saturating_sub(cache.len());
                cache.extend(seen.into_iter().take(room));
            }
            found
        })
    }

    /// Whether `wanted` accepts an entry of a resource category, in `dict` or in the resources of
    /// what can be invoked from there. `true` if there are too many or some cannot be read.
    ///
    /// Leaves out those in `known`, and adds to `seen` the entries examined. Soft masks are not: they
    /// are drawn on their own.
    fn reaches(
        &self,
        dict: &PdfDict,
        known: &HashSet<(&'static str, ObjRef)>,
        seen: &mut HashSet<(&'static str, ObjRef)>,
        wanted: impl Fn(&str, &PdfObj) -> bool,
    ) -> bool {
        enum Pending<'r> {
            Borrowed(&'r PdfDict),
            Shared(Arc<PdfObj>),
            Owned(PdfDict),
        }
        impl Pending<'_> {
            fn as_dict(&self) -> Option<&PdfDict> {
                match self {
                    Self::Borrowed(d) => Some(d),
                    Self::Shared(o) => o.as_dict(),
                    Self::Owned(d) => Some(d),
                }
            }
        }
        let mut pending = vec![Pending::Borrowed(dict)];
        let mut seen_res = HashSet::new();
        let mut seen_cats = HashSet::new();
        let mut left = MAX_REACHED;
        while let Some(cur) = pending.pop() {
            let Some(dict) = cur.as_dict() else {
                continue;
            };
            for category in ["Pattern", "ExtGState", "XObject", "Font"] {
                let Some(raw_entries) = dict.get(category) else {
                    continue;
                };
                let shared_entries;
                let entries = match raw_entries {
                    PdfObj::Ref(r) => {
                        if !seen_cats.insert((category, *r)) {
                            continue;
                        }
                        match self.doc.resolve_ref(*r) {
                            Ok(obj) => {
                                shared_entries = obj;
                                shared_entries.as_dict()
                            }
                            Err(_) => return true,
                        }
                    }
                    direct => direct.as_dict(),
                };
                let Some(entries) = entries else {
                    continue;
                };
                for (_, entry) in entries.iter() {
                    if let Some(key) = entry.as_ref().map(|r| (category, r))
                        && (known.contains(&key) || !seen.insert(key))
                    {
                        continue;
                    }
                    if left == 0 {
                        return true;
                    }
                    left -= 1;
                    // What does not exist cannot be used either.
                    let shared_obj;
                    let object = match entry {
                        PdfObj::Ref(r) => match self.doc.resolve_ref(*r) {
                            Ok(obj) => {
                                shared_obj = obj;
                                &*shared_obj
                            }
                            Err(_) => continue,
                        },
                        direct => direct,
                    };
                    if wanted(category, object) {
                        return true;
                    }
                    if category == "ExtGState" {
                        continue;
                    }
                    // Without resources of its own, it uses those of its invoker.
                    let own = object.as_dict().and_then(|d| d.get("Resources"));
                    let Some(own) = own else {
                        continue;
                    };
                    match own {
                        PdfObj::Ref(r) => {
                            if !seen_res.insert(*r) {
                                continue;
                            }
                            match self.doc.resolve_ref(*r) {
                                Ok(obj) if obj.as_dict().is_some() => {
                                    pending.push(Pending::Shared(obj))
                                }
                                Ok(_) => {}
                                Err(_) => return true,
                            }
                        }
                        PdfObj::Dict(d) => pending.push(Pending::Owned(d.clone())),
                        _ => {}
                    }
                }
            }
        }
        false
    }

    // ---- Graphics state parameter dictionaries --------------------------------------------------

    pub fn named_ext_gstate(
        &self,
        resources: &Resources,
        name: &[u8],
    ) -> NovaResult<Rc<ExtGState>> {
        resources.ext_gstates.get_or(name, || {
            let entry = resources.entry(self.doc, "ExtGState", name)?;
            let cacheable = !self.has_default_spaces(resources);
            if cacheable
                && let Some(r) = entry.as_ref()
                && let Some(known) = self.ext_gstates.borrow().get(&r)
            {
                return Ok(Rc::clone(known));
            }
            let prev_used = self.names_used.replace(false);
            let shared;
            let obj = match &entry {
                PdfObj::Ref(r) => {
                    shared = self.doc.resolve_ref(*r)?;
                    &*shared
                }
                direct => direct,
            };
            let dict = obj
                .as_dict()
                .ok_or_else(|| bad("/ExtGState entry is not a dictionary"))?;
            let built = self.ext_gstate(dict, Some(resources));
            let used = self.names_used.get();
            self.names_used.set(prev_used || used);
            let gs = Rc::new(built?);
            let small_dash = gs.dash.as_ref().is_none_or(|(arr, _)| arr.len() <= 256);
            if cacheable
                && !used
                && small_dash
                && let Some(r) = entry.as_ref()
            {
                let mut cache = self.ext_gstates.borrow_mut();
                if cache.len() < MAX_CACHED_ENTRIES {
                    cache.insert(r, Rc::clone(&gs));
                }
            }
            Ok(gs)
        })
    }

    pub fn ext_gstate(
        &self,
        dict: &PdfDict,
        resources: Option<&Resources>,
    ) -> NovaResult<ExtGState> {
        let array = |key: &str| self.doc.dict_get(dict, key).unwrap_or_default();
        let alpha = |key: &str| self.number(dict, key).map(|a| a.clamp(0.0, 1.0));
        let dash = array("D");
        let dash = dash.as_array().and_then(|d| {
            let pattern = self.number_array(&self.doc.resolve(d.first()?).ok()?)?;
            let phase = d.get(1).and_then(|p| self.doc.resolve(p).ok()?.as_f64());
            Some((pattern, phase.unwrap_or(0.0)))
        });
        let font = array("Font");
        let font = font.as_array().and_then(|f| {
            let size = self.doc.resolve(f.get(1)?).ok()?.as_f64()?;
            Some((f[0].clone(), size))
        });
        let overprint_stroke = self.boolean(dict, "OP");
        Ok(ExtGState {
            stroke_adjust: self.boolean(dict, "SA"),
            line_width: self.number(dict, "LW"),
            line_cap: self.integer(dict, "LC").map(LineCap::from_pdf),
            line_join: self.integer(dict, "LJ").map(LineJoin::from_pdf),
            miter_limit: self.number(dict, "ML"),
            dash,
            font,
            overprint_stroke,
            // `/OP` sets both parameters unless `/op` is also present.
            overprint_fill: self.boolean(dict, "op").or(overprint_stroke),
            overprint_mode: self.integer(dict, "OPM"),
            stroke_alpha: alpha("CA"),
            fill_alpha: alpha("ca"),
            alpha_is_shape: self.boolean(dict, "AIS"),
            text_knockout: self.boolean(dict, "TK"),
            blend_mode: self.blend_mode(&array("BM")),
            soft_mask: self.soft_mask(dict, resources)?,
        })
    }

    /// `/BM`: a name, or an array whose first recognized name is used. Unrecognized modes fall
    /// back to `Normal`.
    fn blend_mode(&self, value: &PdfObj) -> Option<BlendMode> {
        match value {
            PdfObj::Name(name) => Some(BlendMode::from_name(name).unwrap_or_default()),
            PdfObj::Array(names) => Some(
                names
                    .iter()
                    .find_map(|n| BlendMode::from_name(self.doc.resolve(n).ok()?.as_name()?))
                    .unwrap_or_default(),
            ),
            _ => None,
        }
    }

    fn soft_mask(
        &self,
        dict: &PdfDict,
        resources: Option<&Resources>,
    ) -> NovaResult<Option<Option<Rc<SoftMaskDict>>>> {
        let value = self.doc.dict_get(dict, "SMask")?;
        let mask = match &value {
            PdfObj::Null => return Ok(None),
            PdfObj::Dict(mask) => mask,
            _ => return Ok(Some(None)), // `/None`
        };
        let group_ref = mask.get("G").and_then(PdfObj::as_ref);
        let PdfObj::Stream(group) = self.doc.dict_get(mask, "G")? else {
            return Err(bad("soft mask without a group"));
        };
        let transfer = match mask.get("TR") {
            None => None,
            Some(tr) => match self.doc.resolve(tr)? {
                PdfObj::Name(_) | PdfObj::Null => None, // `/Identity`
                _ => Some(self.function(tr)?),
            },
        };
        if let Some(f) = &transfer
            && (f.num_inputs(), f.num_outputs()) != (1, 1)
        {
            return Err(bad("transfer function of a soft mask is not 1-in 1-out"));
        }
        let backdrop = match self.numbers(mask, "BC") {
            Some(components) => {
                // `/BC` is expressed in the colour space of the group.
                let attrs = self.doc.dict_get(&group.dict, "Group")?;
                let space = attrs
                    .as_dict()
                    .and_then(|a| a.get("CS"))
                    .and_then(|cs| self.color_space(cs, resources).ok());
                Some(match space {
                    Some(cs) if cs.num_components() == components.len() => {
                        cs.to_rgb(&components, &self.budget)?
                    }
                    _ => {
                        let device = match components.len() {
                            1 => ColorSpace::DeviceGray,
                            3 => ColorSpace::DeviceRGB,
                            4 => ColorSpace::DeviceCMYK,
                            _ => return Err(bad("invalid /BC in a soft mask")),
                        };
                        device.to_rgb(&components, &self.budget)?
                    }
                })
            }
            None => None,
        };
        let kind = match self.doc.dict_get(mask, "S")?.as_name() {
            Some(b"Alpha") => SoftMaskKind::Alpha,
            _ => SoftMaskKind::Luminosity {
                backdrop: backdrop.unwrap_or([0.0; 3]),
            },
        };
        Ok(Some(Some(Rc::new(SoftMaskDict {
            kind,
            group_ref,
            group,
            transfer,
        }))))
    }
}

fn check_tint(f: &PdfFunction, inputs: usize, alternate: &ColorSpace) -> NovaResult<()> {
    if matches!(alternate, ColorSpace::Pattern { .. })
        || (f.num_inputs(), f.num_outputs()) != (inputs, alternate.num_components())
    {
        return Err(NovaError::Color(
            "tint transform does not match its colour spaces".into(),
        ));
    }
    Ok(())
}

pub(crate) fn device_space(name: &[u8]) -> Option<ColorSpace> {
    match name {
        b"DeviceGray" => Some(ColorSpace::DeviceGray),
        b"DeviceRGB" => Some(ColorSpace::DeviceRGB),
        b"DeviceCMYK" => Some(ColorSpace::DeviceCMYK),
        b"Pattern" => Some(ColorSpace::Pattern { underlying: None }),
        _ => None,
    }
}

/// Names that inline images may use (Table 93). Resources with the same name go first.
fn abbreviated_space(name: &[u8]) -> Option<ColorSpace> {
    match name {
        b"G" | b"CalGray" => Some(ColorSpace::DeviceGray),
        b"RGB" | b"CalRGB" => Some(ColorSpace::DeviceRGB),
        b"CMYK" | b"CalCMYK" => Some(ColorSpace::DeviceCMYK),
        _ => None,
    }
}

/// Cache with a limit on the total weight of its values. The ones used longest ago make room for the
/// new ones.
pub(crate) struct WeightedCache<K, V> {
    entries: HashMap<K, Kept<V>>,
    weight: usize,
    limit: usize,
    clock: Cell<u64>,
}

struct Kept<V> {
    value: V,
    weight: usize,
    last_use: Cell<u64>,
}

impl<K: Eq + Hash + Clone, V: Clone> WeightedCache<K, V> {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            entries: HashMap::new(),
            weight: 0,
            limit,
            clock: Cell::new(0),
        }
    }

    fn tick(&self) -> u64 {
        let now = self.clock.get() + 1;
        self.clock.set(now);
        now
    }

    pub(crate) fn contains_key(&self, key: &K) -> bool {
        self.entries.contains_key(key)
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &K> {
        self.entries.keys()
    }

    pub(crate) fn get(&self, key: &K) -> Option<V> {
        let kept = self.entries.get(key)?;
        kept.last_use.set(self.tick());
        Some(kept.value.clone())
    }

    /// Values heavier than the limit are not kept.
    pub(crate) fn insert(&mut self, key: K, value: V, weight: usize) {
        if weight > self.limit {
            return;
        }
        let kept = Kept {
            value,
            weight,
            last_use: Cell::new(self.tick()),
        };
        self.weight += weight;
        if let Some(old) = self.entries.insert(key, kept) {
            self.weight -= old.weight;
        }
        self.trim();
    }

    /// Weighs the values again.
    pub(crate) fn weigh(&mut self, weight: impl Fn(&V) -> usize) {
        for kept in self.entries.values_mut() {
            kept.weight = weight(&kept.value);
        }
        self.weight = self.entries.values().map(|k| k.weight).sum();
        self.trim();
    }

    /// Evicts oldest entries until total cached weight is at most `target`.
    pub(crate) fn trim_to(&mut self, target: usize) {
        if self.weight <= target {
            return;
        }
        let mut by_age: Vec<(u64, K)> = Vec::with_capacity(self.entries.len());
        by_age.extend(
            self.entries
                .iter()
                .map(|(k, v)| (v.last_use.get(), k.clone())),
        );
        by_age.sort_unstable_by_key(|(last_use, _)| *last_use);
        for (_, key) in by_age {
            if self.weight <= target {
                break;
            }
            if let Some(old) = self.entries.remove(&key) {
                self.weight -= old.weight;
            }
        }
    }

    fn trim(&mut self) {
        if self.weight <= self.limit {
            return;
        }
        let mut by_age: Vec<(u64, K)> = Vec::with_capacity(self.entries.len());
        by_age.extend(
            self.entries
                .iter()
                .map(|(k, v)| (v.last_use.get(), k.clone())),
        );
        by_age.sort_unstable_by_key(|(last_use, _)| *last_use);
        // Going down to half the limit makes this rare. The newest one always stays.
        by_age.pop();
        for (_, key) in by_age {
            if self.weight <= self.limit / 2 {
                break;
            }
            if let Some(old) = self.entries.remove(&key) {
                self.weight -= old.weight;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CodecStreamDecoder;
    use nova_core::Budget;
    use nova_parse::PdfDoc;
    use std::sync::Arc;

    #[test]
    fn shared_indirect_xobject_dict_reaches_linearly() {
        // Build a valid PDF with 300 forms sharing one indirect /XObject dict referencing all 300.
        let n = 300usize;
        let mut pdf = Vec::from(&b"%PDF-1.4\n"[..]);
        let mut offsets = vec![0usize];
        let push_obj = |pdf: &mut Vec<u8>, offsets: &mut Vec<usize>, id: usize, body: &[u8]| {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{id} 0 obj\n").as_bytes());
            pdf.extend_from_slice(body);
            pdf.extend_from_slice(b"\nendobj\n");
        };
        push_obj(
            &mut pdf,
            &mut offsets,
            1,
            b"<< /Type /Catalog /Pages 2 0 R >>",
        );
        push_obj(
            &mut pdf,
            &mut offsets,
            2,
            b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        );
        push_obj(
            &mut pdf,
            &mut offsets,
            3,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Resources << /XObject 4 0 R >> >>",
        );
        let mut xobjs = String::from("<< ");
        for i in 0..n {
            xobjs.push_str(&format!("/X{i} {} 0 R ", 5 + i));
        }
        xobjs.push_str(">>");
        push_obj(&mut pdf, &mut offsets, 4, xobjs.as_bytes());
        for i in 0..n {
            let body = b"<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << /XObject 4 0 R >> /Length 0 >>\nstream\n\nendstream";
            push_obj(&mut pdf, &mut offsets, 5 + i, body);
        }
        let xref = pdf.len();
        pdf.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f \n", offsets.len()).as_bytes(),
        );
        for off in &offsets[1..] {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                offsets.len()
            )
            .as_bytes(),
        );
        let doc = PdfDoc::from_bytes(pdf, Arc::new(CodecStreamDecoder), Budget::default()).unwrap();
        let page = doc.page(0).unwrap();
        let loader = ResourceLoader::new(&doc, Budget::default());
        let res = Resources::new(page.resources);
        assert!(!loader.may_blend(&res));
        assert!(!loader.may_show_through(&res));
        assert!(!loader.has_tiles(&res));
    }
}
