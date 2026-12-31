//! Graphics state (ISO 32000-1 §8.4) and clipping (§8.5.4).

use crate::clip::ClipNode;
use crate::pattern::{Pattern, Tiles};
use crate::raster::{CoverageMask, IRect};
use crate::resources::SoftMaskDict;
use crate::shape::{Shape, covers};
use crate::text::Font;
use crate::transparency::SoftMaskValues;
use crate::work::WorkMeter;
use nova_color::{BlendMode, ColorSpace};
use nova_core::path::StrokeStyle;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Rect};
use std::cell::{OnceCell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

/// Saved states share their contents with the current one until it changes, so this bounds the
/// stack to a few tens of megabytes. Far beyond the 28 levels that Annex C recommends.
const MAX_SAVED_STATES: usize = 4_000_000;

/// Clipping region: `bounds`, further reduced by some paths.
#[derive(Debug, Clone)]
pub struct Clip {
    /// Only shrinks as paths are added.
    pub bounds: IRect,
    /// Exact rectangular path within bounds, when the clip has only rectangular edges.
    pub(crate) frame: Option<Rect>,
    /// `None` means that every pixel of `bounds` is inside.
    pub(crate) node: Option<Arc<ClipNode>>,
}

impl Clip {
    pub const fn rect(bounds: IRect) -> Self {
        Self {
            bounds,
            node: None,
            frame: None,
        }
    }

    /// Clip reduced to the area of `shape`.
    pub(crate) fn intersect(&self, shape: Shape) -> Self {
        let bounds = self.bounds.intersect(shape.rect);
        if bounds.is_empty() {
            return Self::rect(IRect::EMPTY);
        }
        let frame = shape.as_rect().and_then(|r| match &self.node {
            None => Some(r),
            Some(_) => self.frame?.intersect(r),
        });
        let node = if covers(&shape.edges, shape.rule, bounds) {
            self.node.clone()
        } else {
            let node = ClipNode::new(self.node.clone(), shape, bounds);
            Some(Arc::new(node))
        };
        Self {
            bounds,
            node,
            frame,
        }
    }

    /// Clip that also multiplies coverage by a soft mask.
    pub(crate) fn soften(&self, mask: &Arc<SoftMaskValues>) -> Self {
        let bounds = match mask.outside > 0.0 {
            true => self.bounds,
            false => self.bounds.intersect(mask.mask.rect),
        };
        if bounds.is_empty() {
            return Self::rect(IRect::EMPTY);
        }
        let node = ClipNode::soft(self.node.clone(), Arc::clone(mask), bounds);
        Self {
            bounds,
            node: Some(Arc::new(node)),
            frame: None,
        }
    }

    /// Whether they are the same one.
    pub(crate) fn is(&self, other: &Self) -> bool {
        self.bounds == other.bounds
            && match (&self.node, &other.node) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            }
    }

    /// Whether two clips are known to be equal.
    fn is_same(&self, other: &Self) -> bool {
        self.bounds == other.bounds
            && match (&self.node, &other.node) {
                (None, None) => true,
                (Some(a), Some(b)) => a.is_same(b),
                _ => false,
            }
    }

    /// Coverage of the pixels of the clip, or of more. `None` when all of `bounds` is inside.
    pub(crate) fn mask(
        &self,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<Option<Arc<CoverageMask>>> {
        self.node
            .as_ref()
            .map_or(Ok(None), |n| n.mask(budget, work))
    }
}

/// Pattern selected by `scn`, with the matrix that takes pattern space to device space.
///
/// Pattern matrices are relative to the initial space of the content stream that uses them, not to
/// the current transformation matrix (§8.7.3.1).
#[derive(Clone)]
pub struct PatternPaint {
    pub(crate) pattern: Rc<Pattern>,
    pub matrix: Matrix,
}

/// Current colour for stroking or for the other painting operations.
#[derive(Clone)]
pub struct Color {
    pub space: Arc<ColorSpace>,
    pub components: Vec<f64>,
    /// sRGB equivalent; for uncoloured patterns, the colour the cell is painted with.
    pub rgb: [f32; 3],
    /// False for colours that leave no marks, such as the `/None` colorant.
    pub marks: bool,
    pub pattern: Option<PatternPaint>,
}

impl Color {
    /// Initial colour of `space` (§8.6.8, Table 74, operator `CS`).
    pub fn initial(space: Arc<ColorSpace>, budget: &Budget) -> NovaResult<Self> {
        let mut components = space.default_color();
        if matches!(*space, ColorSpace::IccBased { n: 1 | 3, .. }) {
            // Whatever stands for the profile.
            let ranges = space.component_ranges();
            let nearest = |(lo, hi): (f64, f64)| 0.0f64.max(lo.min(hi)).min(hi.max(lo));
            components = ranges.into_iter().map(nearest).collect();
        }
        if matches!(*space, ColorSpace::Pattern { .. }) {
            // The initial value is a pattern that paints nothing.
            return Ok(Self {
                space,
                components,
                rgb: [0.0; 3],
                marks: false,
                pattern: None,
            });
        }
        Self::new(space, components, budget)
    }

    pub fn new(space: Arc<ColorSpace>, components: Vec<f64>, budget: &Budget) -> NovaResult<Self> {
        let rgb = space.to_rgb(&components, budget)?.map(|c| c as f32);
        Ok(Self {
            marks: !space.is_none_separation(),
            space,
            components,
            rgb,
            pattern: None,
        })
    }

    /// Changes to a colour of a device space, reusing memory if the space is the same.
    pub(crate) fn set_device(
        &mut self,
        space: ColorSpace,
        components: &[f64],
        budget: &Budget,
    ) -> NovaResult<()> {
        if self.pattern.is_some() || *self.space != space {
            *self = Self::new(Arc::new(space), components.to_vec(), budget)?;
            return Ok(());
        }
        self.rgb = space.to_rgb(components, budget)?.map(|c| c as f32);
        self.marks = true;
        self.components.clear();
        self.components.extend_from_slice(components);
        Ok(())
    }

    fn is_same(&self, other: &Self) -> bool {
        let Self {
            space,
            components,
            rgb,
            marks,
            pattern,
        } = self;
        let device = |s: &ColorSpace| {
            use ColorSpace::{DeviceCMYK, DeviceGray, DeviceRGB};
            matches!(s, DeviceGray | DeviceRGB | DeviceCMYK)
        };
        pattern.is_none()
            && other.pattern.is_none()
            && *components == other.components
            && *rgb == other.rgb
            && *marks == other.marks
            && (Arc::ptr_eq(space, &other.space) || device(space) && *space == other.space)
    }

    /// Whether both paint the same, known patterns included.
    fn paints_like(&self, other: &Self) -> bool {
        match (&self.pattern, &other.pattern) {
            (Some(a), Some(b)) => {
                Rc::ptr_eq(&a.pattern, &b.pattern)
                    && a.matrix == b.matrix
                    && self.rgb == other.rgb
                    && self.marks == other.marks
            }
            _ => self.is_same(other),
        }
    }

    pub fn black() -> Self {
        Self {
            space: Arc::new(ColorSpace::DeviceGray),
            components: vec![0.0],
            rgb: [0.0; 3],
            marks: true,
            pattern: None,
        }
    }
}

/// Soft mask of the graphics state. It is rendered the first time something is painted with it.
pub struct SoftMask {
    pub dict: Rc<SoftMaskDict>,
    /// Matrix in effect when the mask was set: it defines the mask's coordinates (§11.6.5.2).
    pub ctm: Matrix,
    pub(crate) tiles: Tiles,
    /// `None` when it could not be rendered.
    pub(crate) values: OnceCell<Option<Arc<SoftMaskValues>>>,
    /// The last clip that something was painted through, and the same one with the mask added.
    pub(crate) clip: RefCell<Option<(Clip, Clip)>>,
}

/// Text state (§9.3), with the text and text line matrices.
#[derive(Clone)]
pub struct TextState {
    pub(crate) font: Option<Rc<Font>>,
    pub font_size: f64,
    pub char_space: f64,
    pub word_space: f64,
    /// Horizontal scaling as a factor, 1 for `100 Tz`.
    pub h_scale: f64,
    pub leading: f64,
    pub render_mode: u8,
    pub rise: f64,
    pub tm: Matrix,
    pub tlm: Matrix,
}

impl TextState {
    fn is_same(&self, other: &Self) -> bool {
        let Self {
            font,
            font_size,
            char_space,
            word_space,
            h_scale,
            leading,
            render_mode,
            rise,
            tm,
            tlm,
        } = self;
        let same_font = match (font, &other.font) {
            (None, None) => true,
            (Some(a), Some(b)) => Rc::ptr_eq(a, b),
            _ => false,
        };
        same_font
            && *font_size == other.font_size
            && *char_space == other.char_space
            && *word_space == other.word_space
            && *h_scale == other.h_scale
            && *leading == other.leading
            && *render_mode == other.render_mode
            && *rise == other.rise
            && *tm == other.tm
            && *tlm == other.tlm
    }
}

impl Default for TextState {
    fn default() -> Self {
        Self {
            font: None,
            font_size: 0.0,
            char_space: 0.0,
            word_space: 0.0,
            h_scale: 1.0,
            leading: 0.0,
            render_mode: 0,
            rise: 0.0,
            tm: Matrix::IDENTITY,
            tlm: Matrix::IDENTITY,
        }
    }
}

/// Graphics state (Tables 52 and 53).
#[derive(Clone)]
pub struct GraphicsState {
    pub ctm: Matrix,
    pub clip: Clip,
    pub fill: Color,
    pub stroke: Color,
    pub fill_alpha: f64,
    pub stroke_alpha: f64,
    pub alpha_is_shape: bool,
    pub blend_mode: BlendMode,
    pub soft_mask: Option<Rc<SoftMask>>,
    /// Whether the glyphs of a text object knock each other out (`/TK`, §9.3.8).
    pub text_knockout: bool,
    pub stroke_adjust: bool,
    pub stroke_style: StrokeStyle,
    pub text: TextState,
}

impl GraphicsState {
    pub fn new(ctm: Matrix, clip: Clip) -> Self {
        Self {
            ctm,
            clip,
            fill: Color::black(),
            stroke: Color::black(),
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            alpha_is_shape: false,
            blend_mode: BlendMode::Normal,
            soft_mask: None,
            text_knockout: true,
            stroke_adjust: false,
            stroke_style: StrokeStyle::default(),
            text: TextState::default(),
        }
    }

    /// Sets the transparency parameters to the values every group starts with (§11.6.6).
    pub fn reset_transparency(&mut self) {
        self.fill_alpha = 1.0;
        self.stroke_alpha = 1.0;
        self.blend_mode = BlendMode::Normal;
        self.soft_mask = None;
    }

    /// Whether painting anything with both states gives the same result. When it is hard to tell the
    /// answer is no, and so it always is with patterns and soft masks.
    pub(crate) fn is_same(&self, other: &Self) -> bool {
        // Without `..` so that no field is ever forgotten.
        let Self {
            ctm,
            clip,
            fill,
            stroke,
            fill_alpha,
            stroke_alpha,
            alpha_is_shape,
            blend_mode,
            soft_mask,
            text_knockout,
            stroke_adjust,
            stroke_style,
            text,
        } = self;
        *ctm == other.ctm
            && soft_mask.is_none()
            && other.soft_mask.is_none()
            && fill.is_same(&other.fill)
            && stroke.is_same(&other.stroke)
            && *fill_alpha == other.fill_alpha
            && *stroke_alpha == other.stroke_alpha
            && *alpha_is_shape == other.alpha_is_shape
            && *blend_mode == other.blend_mode
            && *text_knockout == other.text_knockout
            && *stroke_adjust == other.stroke_adjust
            && *stroke_style == other.stroke_style
            && text.is_same(&other.text)
            && clip.is_same(&other.clip)
    }

    /// Whether filling, or else stroking, the same path with both states gives the same result. Like
    /// [`Self::is_same`], but the text state does not matter and it knows some more cases.
    pub(crate) fn paints_like(&self, other: &Self, stroke: bool) -> bool {
        let same_mask = match (&self.soft_mask, &other.soft_mask) {
            (None, None) => true,
            (Some(a), Some(b)) => Rc::ptr_eq(a, b),
            _ => false,
        };
        let same_paint = match stroke {
            true => {
                self.stroke_alpha == other.stroke_alpha
                    && self.stroke_adjust == other.stroke_adjust
                    && self.stroke_style == other.stroke_style
                    && self.stroke.paints_like(&other.stroke)
            }
            false => self.fill_alpha == other.fill_alpha && self.fill.paints_like(&other.fill),
        };
        same_paint
            && same_mask
            && self.ctm == other.ctm
            && self.alpha_is_shape == other.alpha_is_shape
            && self.blend_mode == other.blend_mode
            && self.clip.is_same(&other.clip)
    }

    /// Whether an isolated group whose content starts with either state is the same, apart from where
    /// it is and what is outside its clip.
    pub(crate) fn leads_to_same_group(&self, other: &Self) -> bool {
        let mut other = other.clone();
        other.ctm = self.ctm;
        other.clip = self.clip.clone();
        let mut this = self.clone();
        this.reset_transparency();
        other.reset_transparency();
        this.is_same(&other)
    }

    /// Whether painting only replaces the backdrop in proportion to coverage.
    pub fn is_opaque(&self, stroke_too: bool) -> bool {
        self.fill_alpha >= 1.0
            && (!stroke_too || self.stroke_alpha >= 1.0)
            && self.blend_mode == BlendMode::Normal
            && self.soft_mask.is_none()
    }
}

/// Current graphics state plus the ones saved with `q`.
pub struct StateStack {
    current: Rc<GraphicsState>,
    saved: Vec<Rc<GraphicsState>>,
}

impl StateStack {
    pub fn new(state: GraphicsState) -> Self {
        Self {
            current: Rc::new(state),
            saved: Vec::new(),
        }
    }

    /// The current state, as it is now.
    pub(crate) fn share(&self) -> Rc<GraphicsState> {
        Rc::clone(&self.current)
    }

    pub fn save(&mut self) -> NovaResult<()> {
        if self.saved.len() >= MAX_SAVED_STATES {
            return Err(NovaError::LimitExceeded(
                "too many nested graphics states".into(),
            ));
        }
        self.saved.push(Rc::clone(&self.current));
        Ok(())
    }

    /// Restores the last saved state. An unbalanced `Q` is ignored.
    pub fn restore(&mut self) -> bool {
        match self.saved.pop() {
            Some(state) => {
                self.current = state;
                true
            }
            None => false,
        }
    }

    pub fn depth(&self) -> usize {
        self.saved.len()
    }

    /// Changes the current state for another one.
    pub(crate) fn replace(&mut self, state: Rc<GraphicsState>) {
        self.current = state;
    }

    /// Current state for modification.
    pub fn edit(&mut self) -> &mut GraphicsState {
        Rc::make_mut(&mut self.current)
    }
}

impl std::ops::Deref for StateStack {
    type Target = GraphicsState;

    fn deref(&self) -> &GraphicsState {
        &self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::Winding;
    use nova_core::Point;
    use nova_core::path::{FillRule, Path};

    #[test]
    fn a_million_saves_are_cheap_and_unbalanced_restores_are_ignored() {
        let clip = Clip::rect(IRect::new(0, 0, 10, 10));
        let mut s = StateStack::new(GraphicsState::new(Matrix::IDENTITY, clip));
        s.edit().stroke_style.line_width = 7.0;
        for _ in 0..1_000_000 {
            s.save().unwrap();
        }
        s.edit().stroke_style.line_width = 2.0;
        for _ in 0..1_000_000 {
            assert!(s.restore());
        }
        assert!(!s.restore());
        assert_eq!(s.stroke_style.line_width, 7.0);
    }

    #[test]
    fn initial_colours_follow_the_colour_space() {
        let budget = Budget::default();
        let initial = |space| Color::initial(Arc::new(space), &budget).unwrap();
        let cmyk = initial(ColorSpace::DeviceCMYK);
        assert_eq!(cmyk.components, [0.0, 0.0, 0.0, 1.0]);
        // Black ink, which is not the black of the screen.
        assert!(
            cmyk.rgb.iter().all(|v| *v > 0.1 && *v < 0.15),
            "{:?}",
            cmyk.rgb
        );
        assert_eq!(initial(ColorSpace::DeviceRGB).components, [0.0; 3]);
        assert!(!initial(ColorSpace::Pattern { underlying: None }).marks);
    }

    #[test]
    fn clips_shrink_and_forget_full_coverage() {
        let budget = Budget::default();
        let work = WorkMeter::default();
        let clip = Clip::rect(IRect::new(0, 0, 10, 10));
        let cut = |clip: &Clip, x: f64, y: f64, w: f64, h: f64| {
            let mut path = Path::new();
            path.push_rect(x, y, w, h);
            let origin = [Point::new(0.0, 0.0)];
            let rule = Winding::Fill(FillRule::NonZero);
            clip.intersect(Shape::new(&path, &origin, rule, clip.bounds, &budget).unwrap())
        };
        let clip = cut(&clip, 2.0, 2.0, 18.0, 18.0);
        assert_eq!(clip.bounds, IRect::new(2, 2, 10, 10));
        assert!(clip.node.is_none());
        let clip = cut(&clip, 0.0, 0.0, 4.5, 5.0);
        let clip = cut(&clip, 0.0, 0.0, 4.5, 5.0);
        assert_eq!(clip.bounds, IRect::new(2, 2, 5, 5));
        // A path that surrounds everything adds nothing.
        let clip = cut(&clip, -5.0, -5.0, 50.0, 50.0);
        let mask = clip.mask(&budget, &work).unwrap().unwrap();
        assert_eq!((mask.get(3, 3), mask.get(4, 3)), (1.0, 0.25));
        assert!(cut(&clip, 7.0, 7.0, 1.0, 1.0).bounds.is_empty());
    }
}
