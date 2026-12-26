//! Long content that runs before its turn, in the threads that read it.
//!
//! Drawings are often made of long sequences of paths and strings with their colours, whose only
//! relation with what comes before is the graphics state at the start. [`segments`] finds them in a
//! [`Tape`], and a [`Runner`] turns each one into the items of a [`Batch`], ready to be painted, as
//! if the state then were the last one that the interpreter published: a [`Scene`]. When the
//! interpreter gets there it only has to check that it was right about it.
//!
//! If it was not, or there is something that a [`Runner`] leaves alone, the interpreter runs the
//! segment as usual. Both ways give the same result, so it does not depend on which one it was.

use crate::batch::{Batch, Paint};
use crate::content::{Operand, name, numbers, string};
use crate::dots::{GlyphSource, Line, Placed, PlacedGlyphs, Spacing};
use crate::raster::IRect;
use crate::resources::device_space;
use crate::state::{Clip, Color};
use crate::tape::{Step, Tape};
use crate::text::{Glyph, SharedFont};
use crate::work::OPERATOR_COST;
use nova_color::{BlendMode, ColorSpace};
use nova_core::path::{FillRule, LineCap, LineJoin, PathVerb, StrokeStyle};
use nova_core::{Budget, Matrix, NovaResult};
use nova_parse::PdfObj;
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

/// Things painted by the shortest segment that is worth running apart.
const MIN_PAINTED: usize = 32;
/// Segments of the longest path painted in one of them.
const MAX_VERBS: usize = 1 << 12;
/// Sizes and orientations of the fonts that a thread remembers.
const GLYPH_SETS: usize = 8;

/// Colour of a device space, or any other one that is only going to be used as it is.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Tint {
    device: Option<Device>,
    components: [f64; 4],
    rgb: [f32; 3],
    marks: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Device {
    Gray,
    Rgb,
    Cmyk,
}

impl Device {
    fn of(space: &ColorSpace) -> Option<Self> {
        match space {
            ColorSpace::DeviceGray => Some(Self::Gray),
            ColorSpace::DeviceRGB => Some(Self::Rgb),
            ColorSpace::DeviceCMYK => Some(Self::Cmyk),
            _ => None,
        }
    }

    fn space(self) -> ColorSpace {
        match self {
            Self::Gray => ColorSpace::DeviceGray,
            Self::Rgb => ColorSpace::DeviceRGB,
            Self::Cmyk => ColorSpace::DeviceCMYK,
        }
    }

    fn count(self) -> usize {
        match self {
            Self::Gray => 1,
            Self::Rgb => 3,
            Self::Cmyk => 4,
        }
    }
}

impl Tint {
    /// Its colour, if it leaves any marks.
    pub(crate) fn visible(&self) -> Option<[f32; 3]> {
        self.marks.then_some(self.rgb)
    }

    /// Whether both are of the same device space.
    pub(crate) fn is_like(&self, other: &Self) -> bool {
        self.device.is_some() && self.device == other.device
    }

    /// `None` for patterns.
    pub(crate) fn of(color: &Color) -> Option<Self> {
        if color.pattern.is_some() {
            return None;
        }
        let device = Device::of(&color.space);
        let mut components = [0.0; 4];
        if device.is_some() {
            for (to, from) in components.iter_mut().zip(&color.components) {
                *to = *from;
            }
        }
        Some(Self {
            device,
            components,
            rgb: color.rgb,
            marks: color.marks,
        })
    }

    fn new(device: Device, given: &[f64], budget: &Budget) -> Option<Self> {
        let rgb = device.space().to_rgb(given, budget).ok()?.map(|c| c as f32);
        let mut components = [0.0; 4];
        components[..device.count()].copy_from_slice(given.get(..device.count())?);
        Some(Self {
            device: Some(device),
            components,
            rgb,
            marks: true,
        })
    }

    /// Makes `color` the same as this one, which must be of a device space.
    pub(crate) fn copy_to(&self, color: &mut Color, budget: &Budget) -> NovaResult<()> {
        match self.device {
            None => Ok(()),
            Some(device) => {
                let components = &self.components[..device.count()];
                color.set_device(device.space(), components, budget)
            }
        }
    }
}

/// Part of the graphics state that segments use or change.
#[derive(Clone)]
pub(crate) struct Look {
    pub(crate) ctm: Matrix,
    pub(crate) fill: Option<Tint>,
    pub(crate) stroke: Option<Tint>,
    pub(crate) style: StrokeStyle,
    pub(crate) spacing: Spacing,
    pub(crate) leading: f64,
    /// Position of the font in the scene, and size. `None` until a segment sets it.
    pub(crate) font: Option<(usize, f64)>,
    /// Text and text line matrices. `None` until a segment sets them.
    pub(crate) text: Option<(Matrix, Matrix)>,
}

/// Some fields of a [`Look`].
#[derive(Clone, Copy, Default)]
pub(crate) struct Fields {
    /// Space of the colour that fills. The colour itself is added later.
    pub(crate) fill: bool,
    pub(crate) stroke: bool,
    pub(crate) style: bool,
    pub(crate) spacing: bool,
}

/// What the interpreter paints with.
pub(crate) struct Scene {
    pub(crate) look: Look,
    pub(crate) clip: Clip,
    /// Rectangle of the surface.
    pub(crate) surface: IRect,
    /// By their name in the resources. `None` are those that segments cannot use.
    pub(crate) fonts: Vec<(Vec<u8>, Option<Arc<SharedFont>>)>,
}

/// Steps of a tape that can run apart, and what they do if they have run.
pub(crate) struct Segment {
    pub(crate) steps: Range<usize>,
    pub(crate) done: Option<Done>,
}

/// What a segment has done, provided that the state at its start is that of `scene`.
pub(crate) struct Done {
    pub(crate) scene: Arc<Scene>,
    /// Fields that the result depends on, besides the matrix and the clip.
    pub(crate) used: Fields,
    /// Items that are filled with the colour at the start do not have it yet.
    pub(crate) batch: Batch,
    pub(crate) inherits_fill: bool,
    /// State at the end, and which fields have to be changed.
    pub(crate) look: Look,
    pub(crate) set: Fields,
    pub(crate) work: u64,
}

/// What an operator means for the segment it is in.
enum Kind {
    /// Changes the state, or paints text.
    Simple,
    Text,
    BeginText,
    EndText,
    Save,
    Restore,
    /// Leaves a path or a clip to be used by the operators that follow.
    Open,
    Other,
}

fn kind(operator: &[u8], last: Option<Operand<'_>>) -> Kind {
    match operator {
        b"q" => Kind::Save,
        b"Q" => Kind::Restore,
        b"cm" | b"w" | b"J" | b"j" | b"M" | b"d" | b"i" | b"ri" | b"g" | b"rg" | b"k" | b"G"
        | b"RG" | b"K" | b"Tf" | b"Tc" | b"Tw" | b"Tz" | b"TL" | b"Ts" => Kind::Simple,
        b"sc" | b"scn" | b"SC" | b"SCN" => match last {
            Some(Operand::Number(_)) => Kind::Simple,
            _ => Kind::Other,
        },
        b"cs" | b"CS" => match last.as_ref().and_then(Operand::name) {
            Some(name) if device_space(name).is_some() => Kind::Simple,
            _ => Kind::Other,
        },
        b"BT" => Kind::BeginText,
        b"ET" => Kind::EndText,
        b"Td" | b"TD" | b"Tm" | b"T*" | b"Tj" | b"TJ" | b"'" | b"\"" => Kind::Text,
        b"m" | b"l" | b"c" | b"v" | b"y" | b"h" | b"re" | b"W" | b"W*" => Kind::Open,
        _ => Kind::Other,
    }
}

/// Rule to fill and whether to stroke, for the painting operators that do not change the path.
pub(crate) fn simple_painting(operator: &[u8]) -> Option<(Option<FillRule>, bool)> {
    match operator {
        b"f" | b"F" => Some((Some(FillRule::NonZero), false)),
        b"f*" => Some((Some(FillRule::EvenOdd), false)),
        b"S" => Some((None, true)),
        b"B" => Some((Some(FillRule::NonZero), true)),
        b"B*" => Some((Some(FillRule::EvenOdd), true)),
        _ => None,
    }
}

/// Finds the segments of a tape. They depend on nothing else.
pub(crate) fn segments(tape: &Tape, out: &mut Vec<Segment>) {
    /// The segment being followed.
    struct Open {
        from: usize,
        painted: usize,
        depth: usize,
        is_in_text: bool,
        /// Last position where every state saved had been restored, and what was painted before.
        good: (usize, usize),
    }
    fn close(open: Option<Open>, out: &mut Vec<Segment>) {
        if let Some(Open { from, good, .. }) = open
            && good.1 >= MIN_PAINTED
        {
            out.push(Segment {
                steps: from..good.0,
                done: None,
            });
        }
    }
    out.clear();
    let mut open: Option<Open> = None;
    // Whether there may be a path or a clip waiting. The operands of the first operator may be in
    // the previous tape.
    let mut is_clear = false;
    let mut i = 0;
    while let Some(step) = tape.steps.get(i) {
        let mut next = i + 1;
        let mut painted = 0;
        let kind = match step {
            Step::Path { verbs, .. } => {
                let paints = match tape.steps.get(next) {
                    Some(Step::Operator { at, length, .. }) => {
                        simple_painting(tape.name(*at, *length)).is_some()
                    }
                    _ => false,
                };
                next += usize::from(paints);
                let is_simple = paints && is_clear && verbs.len() < MAX_VERBS;
                is_clear = paints;
                painted = 1;
                if is_simple { Kind::Simple } else { Kind::Other }
            }
            Step::Strand { .. } => {
                is_clear = false;
                Kind::Other
            }
            Step::Operator {
                at,
                length,
                operands,
            } => {
                let last = tape.operands(operands).next_back();
                let kind = kind(tape.name(*at, *length), last);
                is_clear = !matches!(kind, Kind::Open);
                match kind {
                    _ if i == 0 => Kind::Other,
                    Kind::Text => {
                        painted = 1;
                        match &open {
                            Some(open) if open.is_in_text => Kind::Text,
                            _ => Kind::Other,
                        }
                    }
                    kind => kind,
                }
            }
        };
        if matches!(kind, Kind::Other | Kind::Open)
            || matches!(kind, Kind::Restore) && open.as_ref().is_none_or(|o| o.depth == 0)
        {
            close(open.take(), out);
            i = next;
            continue;
        }
        let now = open.get_or_insert(Open {
            from: i,
            painted: 0,
            depth: 0,
            is_in_text: false,
            good: (i, 0),
        });
        now.painted += painted;
        match kind {
            Kind::Save => now.depth += 1,
            Kind::Restore => now.depth -= 1,
            Kind::BeginText => now.is_in_text = true,
            Kind::EndText => now.is_in_text = false,
            _ => {}
        }
        if now.depth == 0 {
            now.good = (next, now.painted);
        }
        i = next;
    }
    close(open, out);
}

/// Runs segments one after another, and remembers what may be useful for the next ones.
#[derive(Default)]
pub(crate) struct Runner {
    /// The last glyphs shown, with their fonts. The most recent ones are the last.
    sets: Vec<(Arc<SharedFont>, PlacedGlyphs)>,
}

/// A segment that is running.
struct Run<'a> {
    runner: &'a mut Runner,
    scene: &'a Arc<Scene>,
    budget: &'a Budget,
    window: IRect,
    look: Look,
    set: Fields,
    saved: Vec<(Look, Fields)>,
    used: Fields,
    inherits_fill: bool,
    batch: Batch,
    work: u64,
}

impl Runner {
    /// Runs a segment that starts with the state of `scene`. `None` if there is something that only
    /// the interpreter can do. The names of the fonts that `scene` lacks are added to `wanted`.
    pub(crate) fn run(
        &mut self,
        scene: &Arc<Scene>,
        tape: &Tape,
        steps: Range<usize>,
        budget: &Budget,
        wanted: &mut Vec<Vec<u8>>,
    ) -> Option<Done> {
        let mut run = Run {
            runner: self,
            scene,
            budget,
            window: scene.clip.bounds.intersect(scene.surface),
            look: scene.look.clone(),
            set: Fields::default(),
            saved: Vec::new(),
            used: Fields::default(),
            inherits_fill: false,
            batch: Batch::default(),
            work: 0,
        };
        let mut args = Vec::new();
        let mut steps = tape.steps[steps].iter();
        while let Some(step) = steps.next() {
            match step {
                Step::Path {
                    verbs, operators, ..
                } => {
                    let Some(Step::Operator { at, length, .. }) = steps.next() else {
                        return None;
                    };
                    let (fill, stroke) = simple_painting(tape.name(*at, *length))?;
                    run.work += (u64::from(*operators) + 1) * OPERATOR_COST;
                    let verbs = &tape.verbs[verbs.start as usize..verbs.end as usize];
                    run.shape(verbs, fill, stroke)?;
                }
                Step::Strand { .. } => return None,
                Step::Operator {
                    at,
                    length,
                    operands,
                } => {
                    args.clear();
                    args.extend(tape.operands(operands));
                    run.work += OPERATOR_COST;
                    run.operator(tape.name(*at, *length), &args, wanted)?;
                }
            }
            run.batch.prepare(budget);
        }
        run.batch.close();
        run.batch.prepare(budget);
        Some(Done {
            scene: Arc::clone(scene),
            used: run.used,
            batch: run.batch,
            inherits_fill: run.inherits_fill,
            look: run.look,
            set: run.set,
            work: run.work,
        })
    }

    /// Glyphs of a font shown with a matrix, whatever their position.
    fn glyphs(&mut self, font: &Arc<SharedFont>, m: Matrix) -> &mut PlacedGlyphs {
        let sets = &mut self.sets;
        let known = sets
            .iter()
            .rposition(|(f, glyphs)| Arc::ptr_eq(f, font) && glyphs.is_for(m));
        match known {
            Some(at) => sets[at..].rotate_left(1),
            None if sets.len() < GLYPH_SETS => {
                sets.push((Arc::clone(font), PlacedGlyphs::default()));
            }
            None => {
                sets.rotate_left(1);
                let last = sets.len() - 1;
                if !Arc::ptr_eq(&sets[last].0, font) {
                    sets[last] = (Arc::clone(font), PlacedGlyphs::default());
                }
            }
        }
        let last = sets.len() - 1;
        sets[last].1.start(m);
        &mut sets[last].1
    }
}

/// Glyphs of a shared font with some size and orientation.
struct SharedGlyphs<'a> {
    font: &'a SharedFont,
    placed: &'a mut PlacedGlyphs,
    matrix: Matrix,
    budget: &'a Budget,
    is_missing: bool,
}

impl GlyphSource for SharedGlyphs<'_> {
    #[inline]
    fn place(&mut self, glyph: Glyph) -> NovaResult<Option<&Placed>> {
        let id = glyph.id;
        if self.placed.get(id).is_none() {
            let Some(outline) = self.font.outline(id) else {
                self.is_missing = true;
                return Ok(None);
            };
            let placed = outline.map(|o| Placed::new(o, self.matrix, self.budget));
            self.placed.insert(id, placed.transpose()?);
        }
        Ok(self.placed.get(id).flatten())
    }
}

/// The operands, if they are numbers.
fn given<const N: usize>(args: &[Operand<'_>]) -> Option<[f64; N]> {
    numbers(args).ok()
}

impl Run<'_> {
    /// Paint for the next items of the batch.
    fn paint(&mut self, stroke: bool) -> Option<Paint> {
        let inherits = !stroke && !self.set.fill;
        self.batch.inherit(inherits);
        self.inherits_fill |= inherits;
        self.used.stroke |= stroke && !self.set.stroke;
        let rgb = match stroke {
            _ if inherits => [0.0; 3],
            true => self.look.stroke.filter(|t| t.marks)?.rgb,
            false => self.look.fill.filter(|t| t.marks)?.rgb,
        };
        Some(Paint {
            rgb,
            alpha: 1.0,
            mode: BlendMode::Normal,
        })
    }

    fn shape(&mut self, verbs: &[PathVerb], fill: Option<FillRule>, stroke: bool) -> Option<()> {
        for (rule, is_wanted) in [(fill, fill.is_some()), (None, stroke)] {
            if !is_wanted {
                continue;
            }
            let paint = self.paint(rule.is_none())?;
            if self.window.is_empty() {
                continue;
            }
            self.work += verbs.len() as u64 * 16;
            let (verbs, ctm, clip) = (Cow::Borrowed(verbs), self.look.ctm, &self.scene.clip);
            match rule {
                Some(rule) => self.batch.fill(verbs, ctm, rule, clip, self.window, paint),
                None => {
                    self.used.style = true;
                    let style = &self.look.style;
                    self.batch
                        .stroke(verbs, ctm, style, clip, self.window, paint);
                }
            }
        }
        Some(())
    }

    fn tint(&mut self, stroke: bool, tint: Tint) {
        if stroke {
            (self.look.stroke, self.set.stroke) = (Some(tint), true);
        } else {
            (self.look.fill, self.set.fill) = (Some(tint), true);
        }
    }

    fn operator(
        &mut self,
        operator: &[u8],
        args: &[Operand<'_>],
        wanted: &mut Vec<Vec<u8>>,
    ) -> Option<()> {
        let device = |device: Device| {
            let first = args.len().checked_sub(device.count())?;
            let mut components = [0.0; 4];
            for (to, from) in components.iter_mut().zip(&args[first..]) {
                *to = from.number().filter(|v| v.is_finite())?;
            }
            Tint::new(device, &components[..device.count()], self.budget)
        };
        let is_stroke = operator.first().is_some_and(u8::is_ascii_uppercase);
        match operator {
            b"q" => self.saved.push((self.look.clone(), self.set)),
            b"Q" => (self.look, self.set) = self.saved.pop()?,
            b"cm" => {
                let [a, b, c, d, e, f] = given(args)?;
                self.look.ctm = Matrix::new(a, b, c, d, e, f).concat(self.look.ctm);
            }

            // Colour.
            b"g" | b"G" => {
                let tint = device(Device::Gray)?;
                self.tint(is_stroke, tint);
            }
            b"rg" | b"RG" => {
                let tint = device(Device::Rgb)?;
                self.tint(is_stroke, tint);
            }
            b"k" | b"K" => {
                let tint = device(Device::Cmyk)?;
                self.tint(is_stroke, tint);
            }
            b"cs" | b"CS" => {
                let space = Device::of(&device_space(name(args).ok()?)?)?;
                let initial = space.space().default_color();
                let tint = Tint::new(space, &initial, self.budget)?;
                self.tint(is_stroke, tint);
            }
            b"sc" | b"scn" | b"SC" | b"SCN" => {
                let (current, is_set, used) = match is_stroke {
                    true => (self.look.stroke, self.set.stroke, &mut self.used.stroke),
                    false => (self.look.fill, self.set.fill, &mut self.used.fill),
                };
                *used |= !is_set;
                let tint = device(current?.device?)?;
                self.tint(is_stroke, tint);
            }

            // Strokes.
            b"w" | b"J" | b"j" | b"M" | b"d" => {
                (self.used.style, self.set.style) = (true, true);
                self.stroke_style(operator, args)?;
            }
            b"i" | b"ri" => {}

            // Text.
            b"BT" => self.look.text = Some((Matrix::IDENTITY, Matrix::IDENTITY)),
            b"ET" => {}
            b"Tc" | b"Tw" | b"Tz" | b"TL" | b"Ts" => {
                (self.used.spacing, self.set.spacing) = (true, true);
                let [value] = given(args)?;
                let look = &mut self.look;
                match operator {
                    b"Tc" => look.spacing.char_space = value,
                    b"Tw" => look.spacing.word_space = value,
                    b"Tz" => look.spacing.h_scale = value / 100.0,
                    b"TL" => look.leading = value,
                    _ => look.spacing.rise = value,
                }
            }
            b"Tf" => {
                let [size] = given(args)?;
                let name = args.len().checked_sub(2).and_then(|i| args[i].name())?;
                let fonts = &self.scene.fonts;
                let known = self.look.font.map(|(at, _)| at);
                let at = known
                    .filter(|at| fonts[*at].0 == name)
                    .or_else(|| fonts.iter().position(|f| f.0 == name));
                let Some(at) = at else {
                    if !wanted.iter().any(|w| w == name) {
                        wanted.push(name.to_vec());
                    }
                    return None;
                };
                fonts[at].1.as_ref()?;
                self.look.font = Some((at, size));
            }
            b"Td" => {
                let [x, y] = given(args)?;
                self.next_line(x, y)?;
            }
            b"TD" => {
                let [x, y] = given(args)?;
                (self.used.spacing, self.set.spacing) = (true, true);
                self.look.leading = -y;
                self.next_line(x, y)?;
            }
            b"Tm" => {
                let [a, b, c, d, e, f] = given(args)?;
                let tm = Matrix::new(a, b, c, d, e, f);
                self.look.text = Some((tm, tm));
            }
            b"T*" => self.next_leading()?,
            b"Tj" => self.show(string(args).ok()?)?,
            b"'" => {
                self.next_leading()?;
                self.show(string(args).ok()?)?;
            }
            b"\"" => {
                let text = string(args).ok()?;
                let [word_space, char_space] = given(&args[..args.len() - 1])?;
                (self.used.spacing, self.set.spacing) = (true, true);
                self.look.spacing.word_space = word_space;
                self.look.spacing.char_space = char_space;
                self.next_leading()?;
                self.show(text)?;
            }
            b"TJ" => {
                for item in args.last().and_then(Operand::array)? {
                    if let Some(bytes) = item.as_str_bytes() {
                        self.show(bytes)?;
                    } else if let Some(gap) = item.as_f64().filter(|v| v.is_finite()) {
                        self.used.spacing = true;
                        let (_, size) = self.look.font?;
                        let distance = -gap / 1000.0 * size;
                        self.advance(distance * self.look.spacing.h_scale)?;
                    }
                }
            }
            _ => return None,
        }
        Some(())
    }

    fn stroke_style(&mut self, operator: &[u8], args: &[Operand<'_>]) -> Option<()> {
        let [value] = given(args)?;
        let style = &mut self.look.style;
        match operator {
            b"w" => style.line_width = value.abs(),
            b"J" => style.line_cap = LineCap::from_pdf(value as i64),
            b"j" => style.line_join = LineJoin::from_pdf(value as i64),
            b"M" => style.miter_limit = value,
            _ => {
                let array = args.len().checked_sub(2).and_then(|i| args[i].array())?;
                style.dash_array = array.iter().filter_map(PdfObj::as_f64).collect();
                style.dash_phase = value;
            }
        }
        Some(())
    }

    fn next_line(&mut self, x: f64, y: f64) -> Option<()> {
        let (_, tlm) = self.look.text?;
        let tlm = Matrix::new(1.0, 0.0, 0.0, 1.0, x, y).concat(tlm);
        self.look.text = Some((tlm, tlm));
        Some(())
    }

    fn next_leading(&mut self) -> Option<()> {
        self.used.spacing = true;
        self.next_line(0.0, -self.look.leading)
    }

    fn advance(&mut self, x: f64) -> Option<()> {
        let (tm, _) = self.look.text.as_mut()?;
        *tm = Matrix::new(1.0, 0.0, 0.0, 1.0, x, 0.0).concat(*tm);
        Some(())
    }

    fn show(&mut self, bytes: &[u8]) -> Option<()> {
        self.used.spacing = true;
        let paint = self.paint(false)?;
        let (at, size) = self.look.font?;
        let (tm, _) = self.look.text?;
        let font = self.scene.fonts[at].1.as_ref()?;
        self.work += bytes.len() as u64 * OPERATOR_COST;
        let line = Line::new(tm.concat(self.look.ctm), size, self.look.spacing);
        let mut source = SharedGlyphs {
            font,
            placed: self.runner.glyphs(font, line.glyph),
            matrix: line.glyph,
            budget: self.budget,
            is_missing: false,
        };
        let glyphs = bytes.iter().map(|b| font.glyph(*b));
        let (clip, batch) = (&self.scene.clip, &mut self.batch);
        let surface = self.scene.surface;
        let work = &mut self.work;
        let shown = line.paint(
            glyphs,
            &mut source,
            false,
            clip,
            surface,
            paint,
            batch,
            work,
        );
        let (x, _) = shown.ok()?;
        if source.is_missing {
            return None;
        }
        self.advance(x)
    }
}
