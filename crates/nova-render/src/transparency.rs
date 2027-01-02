//! Transparency groups, knockout and soft masks (ISO 32000-1 §11.3, §11.4 and §11.5).
//!
//! A [`Layer`] holds the results accumulated by one group. Everything painted goes through
//! [`Layer::paint`], which composites shape and opacity separately because knockout groups need
//! them apart (§11.4.6), or through [`Layer::batch`], where plain colours wait to be painted
//! together.

use crate::background::{Background, Surface};
use crate::batch::{Batch, Kept, PaintPool, Target};
use crate::mosaic::Mosaic;
use crate::paper::Paper;
use crate::raster::{Canvas, CoverageMask, IRect, threads_for};
use crate::texture::Points;
use crate::work::WorkMeter;
use nova_color::{
    BlendMode, CmykKnockoutState, KnockoutState, blend_rgb, cmyk_to_srgb, composite_knockout_step,
    composite_knockout_step_cmyk, composite_src_over, composite_src_over_cmyk, lum,
    remove_group_backdrop, remove_group_backdrop_cmyk, srgb_to_cmyk,
};
use nova_core::pool::par_chunks_mut;
use nova_core::{Budget, NovaError, NovaResult, Pixmap};
use nova_ps::PdfFunction;
use std::sync::Arc;

const BAND_ROWS: usize = 16;

/// How mask values derive from the group (Table 144, `/S`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SoftMaskKind {
    Alpha,
    /// Luminosity of the group over an opaque backdrop of this sRGB colour.
    Luminosity {
        backdrop: [f64; 3],
    },
}

/// Rendered soft mask: a value per pixel, constant outside the area of the mask group.
#[derive(Debug, Clone)]
pub struct SoftMaskValues {
    pub mask: CoverageMask,
    pub outside: f32,
}

impl SoftMaskKind {
    /// Value of the mask, before the transfer function, where the group has some pixel.
    #[inline(always)]
    pub(crate) fn value(self, px: &[f32]) -> f32 {
        match self {
            Self::Alpha => px[3],
            Self::Luminosity { backdrop } => {
                let below = 1.0 - px[3];
                let over = |i: usize| px[i] * px[3] + backdrop[i] as f32 * below;
                0.3 * over(0) + 0.59 * over(1) + 0.11 * over(2)
            }
        }
    }

    /// The same where the group paints nothing.
    pub(crate) fn outside(self) -> f32 {
        self.value(&[0.0; 4])
    }
}

impl SoftMaskValues {
    /// Derives the mask from the objects of its group, which is isolated and covers `rect`.
    pub(crate) fn from_waiting(
        mut group: Batch,
        rect: IRect,
        kind: SoftMaskKind,
        transfer: Option<&PdfFunction>,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<Self> {
        let mut mask = CoverageMask::filled(rect, 0.0, budget.max_memory_bytes)?;
        let values = &mut mask.alpha;
        group.paint(rect, Target::Values { values, kind }, budget, work)?;
        let mut outside = kind.outside();
        if let Some(f) = transfer {
            // Neighbouring pixels often have equal values and the function may be expensive.
            let mut last = None;
            for value in mask.alpha.iter_mut().chain([&mut outside]) {
                let (input, output) = match last {
                    Some((input, output)) if input == *value => (input, output),
                    _ => (*value, apply_transfer(f, f64::from(*value), budget)? as f32),
                };
                last = Some((input, output));
                *value = output;
            }
        }
        Ok(Self { mask, outside })
    }

    /// Derives the mask from the result of its group, rendered as an isolated group (§11.5.2,
    /// §11.5.3).
    pub fn from_group(
        group: &Canvas,
        kind: SoftMaskKind,
        transfer: Option<&PdfFunction>,
        budget: &Budget,
    ) -> NovaResult<Self> {
        // Neighbouring pixels often have equal values and the function may be expensive.
        let mut last: Option<(f64, f64)> = None;
        let mut transfer = |v: f64| match (transfer, last) {
            (None, _) => Ok(v),
            (_, Some((input, output))) if input == v => Ok(output),
            (Some(f), _) => {
                let output = apply_transfer(f, v, budget)?;
                last = Some((v, output));
                Ok::<f64, NovaError>(output)
            }
        };
        let mut mask = CoverageMask::filled(group.rect, 0.0, budget.max_memory_bytes)?;
        for (out, px) in mask.alpha.iter_mut().zip(group.data.chunks_exact(4)) {
            let a = f64::from(px[3]);
            let value = match kind {
                SoftMaskKind::Alpha => a,
                SoftMaskKind::Luminosity { backdrop } => {
                    let over = |i: usize| f64::from(px[i]) * a + backdrop[i] * (1.0 - a);
                    lum([over(0), over(1), over(2)])
                }
            };
            *out = transfer(value)? as f32;
        }
        let outside = match kind {
            SoftMaskKind::Alpha => 0.0,
            SoftMaskKind::Luminosity { backdrop } => lum(backdrop),
        };
        Ok(Self {
            mask,
            outside: transfer(outside)? as f32,
        })
    }
}

impl SoftMaskValues {
    /// The values of all the pixels of `area`, by rows.
    pub(crate) fn dense(&self, area: IRect) -> Vec<f32> {
        let mut values = vec![1.0; area.area()];
        for (y, row) in (area.y0..area.y1).zip(values.chunks_exact_mut(area.width().max(1))) {
            multiply_soft(row, self, y, area.x0);
        }
        values
    }
}

fn apply_transfer(f: &PdfFunction, value: f64, budget: &Budget) -> NovaResult<f64> {
    let mut out = [0.0];
    f.eval(&[value], &mut out, budget)?;
    Ok(out[0].clamp(0.0, 1.0))
}

/// What is painted.
#[derive(Clone, Copy)]
pub enum Source<'a> {
    Solid([f32; 3]),
    /// Solid CMYK color `[c, m, y, k]` for subtractive transparency groups (§11.3.5.1).
    SolidCmyk([f32; 4]),
    Raster(&'a Canvas, AlphaMeaning<'a>),
    /// Subtractive CMYK raster (`[c, m, y, k, a]` per pixel) passed directly between CMYK groups.
    /// The first `IRect` is the buffer layout rectangle; the second is the active painted bounds.
    RasterCmyk(&'a [f32], IRect, IRect, AlphaMeaning<'a>),
    /// Like a raster whose alpha is its shape.
    Points(Points<'a>),
}

/// What the alpha of a raster source stands for (§11.3.7).
#[derive(Clone, Copy)]
pub enum AlphaMeaning<'a> {
    Shape,
    Opacity,
    /// Product of this shape and an opacity.
    Both(&'a CoverageMask),
}

/// How a source is composited.
#[derive(Clone, Copy)]
pub struct Compositing<'a> {
    /// Shape of the painted object. `None` stands for the area of the source or the clip.
    pub coverage: Option<&'a CoverageMask>,
    /// Bounds of the clip, and its coverage there unless it is complete.
    pub bounds: IRect,
    pub clip: Option<&'a CoverageMask>,
    /// Constant alpha.
    pub alpha: f64,
    pub soft_mask: Option<&'a SoftMaskValues>,
    /// Whether the constant alpha and the soft mask are shape instead of opacity (`/AIS`).
    pub alpha_is_shape: bool,
    pub mode: BlendMode,
}

/// Kind of transparency group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupKind {
    pub isolated: bool,
    pub knockout: bool,
}

/// Subtractive CMYK pixel storage for transparency groups with a CMYK `/CS` (§11.3.5.1, §11.4.3).
struct CmykState {
    /// Non-premultiplied `[c, m, y, k, a]` per pixel, allocated lazily on first paint.
    data: Vec<f32>,
    /// Initial CMYK backdrop `[c, m, y, k, a]` for non-isolated CMYK groups.
    backdrop: Option<Vec<f32>>,
    /// Tight bounds of pixels painted in this layer. Outside this rect, group alpha is 0.
    painted: IRect,
}

/// Accumulated results of a transparency group over a rectangle of device space.
pub struct Layer {
    /// Accumulated colour and alpha. In non-isolated groups they include the backdrop. Its pixels
    /// do not exist until something is painted on them.
    canvas: Canvas,
    /// When present, compositing happens in subtractive CMYK rather than sRGB.
    cmyk: Option<CmykState>,
    /// Who is painting the last batches. Meanwhile it has the pixels of `canvas` and the values of
    /// `group_alpha`.
    background: Option<Background>,
    /// Objects painted after all of that.
    batch: Batch,
    /// Times that `canvas` has changed.
    changes: u64,
    /// Initial backdrop of a non-isolated group.
    backdrop: Option<Canvas>,
    /// Whether it has a backdrop that has not been copied yet. Until then it has no pixels.
    lacks_backdrop: bool,
    /// Alpha accumulated by the elements of a non-isolated group, without its backdrop.
    group_alpha: Vec<f32>,
    /// Where the next batch may go on, for each row.
    mosaics: Vec<Mosaic>,
    /// Clips that the next batch may go on with. Whoever paints the batches has it too.
    clips: Arc<Kept>,
    /// Accumulated shape, kept only when an enclosing knockout group needs it.
    shape: Option<CoverageMask>,
    knockout: bool,
}

struct Band<'a> {
    y: i32,
    colors: &'a mut [f32],
    group_alpha: &'a mut [f32],
    shape: &'a mut [f32],
}

impl Layer {
    /// Isolated group that no knockout group encloses, such as the page itself (§11.4.7).
    pub fn isolated(rect: IRect, budget: &Budget) -> NovaResult<Self> {
        Ok(Self {
            canvas: Canvas::unpainted(rect, budget.max_memory_bytes)?,
            cmyk: None,
            background: None,
            batch: Batch::default(),
            changes: 0,
            backdrop: None,
            lacks_backdrop: false,
            group_alpha: Vec::new(),
            mosaics: Vec::new(),
            clips: Arc::default(),
            shape: None,
            knockout: false,
        })
    }

    /// Whether this layer composites in subtractive CMYK (§11.3.5.1).
    pub fn is_cmyk(&self) -> bool {
        self.cmyk.is_some()
    }

    /// Switches an empty isolated layer to subtractive CMYK compositing (§11.3.5.1), so a
    /// CMYK page group can print directly to paper without intermediate sRGB canvases.
    pub(crate) fn enable_cmyk(&mut self, budget: &Budget) -> NovaResult<()> {
        debug_assert!(
            self.canvas.data.is_empty()
                && self.batch.is_empty()
                && self.background.is_none()
                && self.backdrop.is_none()
                && !self.knockout
        );
        // Same preflight budget check as an isolated CMYK group: 5 CMYK floats + 4 RGB floats.
        let bytes = self
            .canvas
            .rect
            .area()
            .checked_mul(9 * size_of::<f32>())
            .ok_or_else(|| NovaError::LimitExceeded("CMYK group exceeds memory limit".into()))?;
        if bytes > budget.max_memory_bytes {
            return Err(NovaError::LimitExceeded(
                "CMYK group exceeds memory limit".into(),
            ));
        }
        self.cmyk = Some(CmykState {
            data: Vec::new(),
            backdrop: None,
            painted: IRect::EMPTY,
        });
        Ok(())
    }

    /// Objects that can be painted later, in order. `None` if every object has to be painted at
    /// once because its shape must be known or it composites in CMYK.
    pub(crate) fn batch(&mut self) -> Option<&mut Batch> {
        (!self.needs_shape() && self.cmyk.is_none()).then_some(&mut self.batch)
    }

    /// Paints the objects that are waiting.
    pub(crate) fn flush(&mut self, budget: &Budget, work: &WorkMeter) -> NovaResult<()> {
        self.settle()?;
        if self.batch.is_empty() {
            return Ok(());
        }
        debug_assert!(!self.lacks_backdrop);
        self.changes += 1;
        self.canvas.create();
        self.batch.follow(&self.clips);
        let mut surface = self.lend();
        let result = surface.paint(&mut self.batch, budget, work);
        self.take_back(surface);
        result
    }

    /// Starts to paint the objects that are waiting. They may still be being painted when it
    /// returns, and an error in them may be reported later.
    pub(crate) fn paint_ahead(&mut self, budget: &Budget, work: &Arc<WorkMeter>) -> NovaResult<()> {
        if self.background.is_none() {
            self.canvas.create();
            let surface = self.lend();
            match Background::start(surface, *budget, Arc::clone(work)) {
                Ok(started) => self.background = Some(started),
                Err(surface) => {
                    self.take_back(surface);
                    return self.flush(budget, work);
                }
            }
        }
        self.changes += 1;
        let mut batch = std::mem::take(&mut self.batch);
        batch.follow(&self.clips);
        match &self.background {
            Some(background) if background.send(batch) => Ok(()),
            _ => self.settle(),
        }
    }

    /// Waits for what is being painted. The objects that are waiting stay so.
    pub(crate) fn settle(&mut self) -> NovaResult<()> {
        let done = self.background.take().and_then(Background::finish);
        let Some((surface, result)) = done else {
            return Ok(());
        };
        self.take_back(surface);
        result
    }

    fn lend(&mut self) -> Surface {
        Surface {
            rect: self.canvas.rect,
            colors: std::mem::take(&mut self.canvas.data),
            group_alpha: std::mem::take(&mut self.group_alpha),
            mosaics: std::mem::take(&mut self.mosaics),
        }
    }

    fn take_back(&mut self, surface: Surface) {
        self.canvas.data = surface.colors;
        self.group_alpha = surface.group_alpha;
        self.mosaics = surface.mosaics;
    }

    /// Number that changes when something is painted that did not wait in the batch, or when the
    /// batch is painted.
    pub(crate) fn changes(&self) -> u64 {
        self.changes
    }

    /// The objects of the group, if all of them are still waiting and they are enough to paint it.
    pub(crate) fn into_waiting(mut self) -> Result<Batch, Box<Self>> {
        let is_waiting = self.canvas.data.is_empty()
            && self.cmyk.is_none()
            && self.background.is_none()
            && self.backdrop.is_none()
            && !self.needs_shape()
            && self.batch.can_be_group();
        match is_waiting {
            true => Ok(std::mem::take(&mut self.batch)),
            false => Err(Box::new(self)),
        }
    }

    /// Result of the page over white paper, which has its size.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn print(
        mut self,
        paper: Paper,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<Pixmap> {
        self.settle()?;
        if self.cmyk.is_some() {
            let (mut pixmap, white) = paper.take(budget.max_memory_bytes)?;
            self.print_cmyk(&mut pixmap.rgb, white);
            return Ok(pixmap);
        }
        if !self.canvas.data.is_empty() {
            self.flush(budget, work)?;
            let (mut pixmap, _) = paper.take(budget.max_memory_bytes)?;
            self.finish().0.print(&mut pixmap.rgb);
            return Ok(pixmap);
        }
        let rect = self.canvas.rect;
        let (mut pixmap, white) = paper.take(budget.max_memory_bytes)?;
        let rgb = &mut pixmap.rgb[..];
        let target = Target::Paper { rgb, white };
        self.batch.paint(rect, target, budget, work)?;
        Ok(pixmap)
    }

    /// Like [`Layer::print`], using a persistent session [`PaintPool`].
    pub(crate) fn print_with_pool(
        mut self,
        paper: Paper,
        budget: &Budget,
        work: &Arc<WorkMeter>,
        pool: &PaintPool,
    ) -> NovaResult<Pixmap> {
        self.settle()?;
        if self.cmyk.is_some() {
            let (mut pixmap, white) = paper.take(budget.max_memory_bytes)?;
            self.print_cmyk(&mut pixmap.rgb, white);
            return Ok(pixmap);
        }
        if !self.canvas.data.is_empty() {
            self.flush(budget, work)?;
            let (mut pixmap, _) = paper.take(budget.max_memory_bytes)?;
            self.finish().0.print(&mut pixmap.rgb);
            return Ok(pixmap);
        }
        let rect = self.canvas.rect;
        let (mut pixmap, white) = paper.take(budget.max_memory_bytes)?;
        let rgb = &mut pixmap.rgb[..];
        let target = Target::Paper { rgb, white };
        self.batch
            .paint_with_pool(rect, target, budget, work, pool)?;
        Ok(pixmap)
    }

    /// Composites an isolated CMYK layer directly onto white paper (`rgb`) in one parallel pass.
    fn print_cmyk(mut self, rgb: &mut [u8], white: usize) {
        let Some(cmyk) = self.cmyk.take() else {
            return;
        };
        if cmyk.data.is_empty() || cmyk.painted.is_empty() {
            if white < rgb.len() {
                rgb[white..].fill(255);
            }
            return;
        }
        let rect = self.canvas.rect;
        let (w, h) = (rect.width(), rect.height());
        let painted = cmyk.painted;
        let src = &cmyk.data;
        let chunk_px = w.max(1) * BAND_ROWS;
        par_chunks_mut(rgb, chunk_px * 3, threads_for(w * h), |band, out| {
            let y0 = rect.y0 + (band * BAND_ROWS) as i32;
            let band_rows = out.len() / (w.max(1) * 3);
            let y1 = y0 + band_rows as i32;
            if y1 <= painted.y0 || y0 >= painted.y1 {
                out.fill(255);
                return;
            }
            let start = band * chunk_px * 5;
            let mut last_cmyk = [f32::NAN; 4];
            let mut last_rgb = [0.0f32; 3];
            for (dst, px) in out.chunks_exact_mut(3).zip(src[start..].chunks_exact(5)) {
                let a = px[4].clamp(0.0, 1.0);
                if a <= 0.0 {
                    dst.copy_from_slice(&[255, 255, 255]);
                    continue;
                }
                let c = [px[0], px[1], px[2], px[3]];
                if c != last_cmyk {
                    last_cmyk = c;
                    let converted = cmyk_to_srgb(
                        f64::from(c[0]),
                        f64::from(c[1]),
                        f64::from(c[2]),
                        f64::from(c[3]),
                    );
                    last_rgb = [
                        (converted[0] as f32).clamp(0.0, 1.0),
                        (converted[1] as f32).clamp(0.0, 1.0),
                        (converted[2] as f32).clamp(0.0, 1.0),
                    ];
                }
                let inv_a = 1.0 - a;
                for (d, &v) in dst.iter_mut().zip(&last_rgb) {
                    *d = ((v * a + inv_a) * 255.0 + 0.5) as u8;
                }
            }
        });
    }

    /// Non-isolated group nested in `self`, whose objects can wait without knowing what is below.
    /// If it turns out to need its pixels, `copy_backdrop` goes first.
    pub(crate) fn nested_above(&self, rect: IRect, budget: &Budget) -> NovaResult<Self> {
        debug_assert!(!self.needs_shape());
        let is_blank = self.batch.is_empty()
            && self.background.is_none()
            && self.canvas.data.is_empty()
            && !self.lacks_backdrop;
        let mut layer = Self::isolated(rect.intersect(self.canvas.rect), budget)?;
        // Over nothing, a non-isolated group is the same as an isolated one.
        layer.lacks_backdrop = !is_blank && !layer.canvas.rect.is_empty();
        Ok(layer)
    }

    pub(crate) fn lacks_backdrop(&self) -> bool {
        self.lacks_backdrop
    }

    /// Takes the initial backdrop from the group that encloses this one, where nothing may be
    /// waiting.
    pub(crate) fn copy_backdrop(&mut self, below: &Self, budget: &Budget) -> NovaResult<()> {
        debug_assert!(below.batch.is_empty() && below.background.is_none());
        self.lacks_backdrop = false;
        match below.canvas.data.is_empty() {
            true => Ok(()),
            false => self.start_from(&below.canvas, budget),
        }
    }

    fn start_from(&mut self, below: &Canvas, budget: &Budget) -> NovaResult<()> {
        let rect = self.canvas.rect;
        self.canvas.create();
        let rows = self.canvas.data.chunks_exact_mut(rect.width() * 4);
        for (y, row) in (rect.y0..rect.y1).zip(rows) {
            row.copy_from_slice(below.row(y, rect.x0, rect.x1));
        }
        self.backdrop = Some(self.canvas.clone());
        self.group_alpha = CoverageMask::filled(rect, 0.0, budget.max_memory_bytes)?.alpha;
        Ok(())
    }

    /// Group nested in `self`, limited to `rect`. Nothing may be waiting in `self` unless the group
    /// is isolated. Inherits `self`'s compositing color space (§11.4.3).
    pub fn nested(&self, rect: IRect, kind: GroupKind, budget: &Budget) -> NovaResult<Self> {
        self.nested_with_cs(rect, kind, self.is_cmyk(), budget)
    }

    /// Like [`Layer::nested`], with an explicit subtractive CMYK compositing flag.
    pub fn nested_with_cs(
        &self,
        rect: IRect,
        kind: GroupKind,
        cmyk: bool,
        budget: &Budget,
    ) -> NovaResult<Self> {
        let max = budget.max_memory_bytes;
        let rect = rect.intersect(self.canvas.rect);
        let mut layer = Self::isolated(rect, budget)?;
        layer.knockout = kind.knockout;
        if cmyk {
            // Preflight worst-case peak allocation: CMYK data (5), optional backdrop (5) +
            // group_alpha (1), optional shape (1), and RGB finish canvas (4) = up to 16 f32/px.
            let floats_per_px: usize = if !kind.isolated { 11 } else { 5 }
                + usize::from(self.knockout || self.shape.is_some())
                + 4;
            let bytes = rect
                .area()
                .checked_mul(floats_per_px * size_of::<f32>())
                .ok_or_else(|| {
                    NovaError::LimitExceeded("CMYK group exceeds memory limit".into())
                })?;
            if bytes > max {
                return Err(NovaError::LimitExceeded(
                    "CMYK group exceeds memory limit".into(),
                ));
            }
            let mut state = CmykState {
                data: Vec::new(),
                backdrop: None,
                painted: IRect::EMPTY,
            };
            if !kind.isolated && !rect.is_empty() {
                debug_assert!(self.batch.is_empty() && self.background.is_none());
                let src_rect = self.canvas.rect;
                let src_w = src_rect.width();
                let dst_w = rect.width();
                let copied = if let Some(parent_cmyk) = &self.cmyk {
                    let parent_buf = match (self.knockout, &parent_cmyk.backdrop) {
                        (false, _) => Some(&parent_cmyk.data),
                        (true, b) => b.as_ref(),
                    };
                    parent_buf.filter(|b| !b.is_empty()).map(|buf| {
                        let mut out = vec![0.0f32; rect.area() * 5];
                        for (row_idx, y) in (rect.y0..rect.y1).enumerate() {
                            let sy = (y - src_rect.y0) as usize;
                            let sx = (rect.x0 - src_rect.x0) as usize;
                            let src_start = (sy * src_w + sx) * 5;
                            let dst_start = row_idx * dst_w * 5;
                            out[dst_start..dst_start + dst_w * 5]
                                .copy_from_slice(&buf[src_start..src_start + dst_w * 5]);
                        }
                        out
                    })
                } else {
                    let below = match (self.knockout, &self.backdrop) {
                        (false, _) => Some(&self.canvas),
                        (true, backdrop) => backdrop.as_ref(),
                    };
                    below.filter(|below| !below.data.is_empty()).map(|below| {
                        let mut out = vec![0.0f32; rect.area() * 5];
                        let chunk = dst_w.max(1) * BAND_ROWS;
                        par_chunks_mut(
                            &mut out,
                            chunk * 5,
                            threads_for(rect.area()),
                            |b, dst_b| {
                                let y_start = rect.y0 + (b * BAND_ROWS) as i32;
                                let mut last_rgb = [f32::NAN; 3];
                                let mut last_cmyk = [0.0f32; 4];
                                for (r, dst_row) in dst_b.chunks_exact_mut(dst_w * 5).enumerate() {
                                    let row = below.row(y_start + r as i32, rect.x0, rect.x1);
                                    for (dst, src) in
                                        dst_row.chunks_exact_mut(5).zip(row.chunks_exact(4))
                                    {
                                        if src[3] > 0.0 {
                                            let rgb = [src[0], src[1], src[2]];
                                            if rgb != last_rgb {
                                                last_rgb = rgb;
                                                let c = srgb_to_cmyk(
                                                    f64::from(rgb[0]),
                                                    f64::from(rgb[1]),
                                                    f64::from(rgb[2]),
                                                );
                                                last_cmyk = [
                                                    c[0] as f32,
                                                    c[1] as f32,
                                                    c[2] as f32,
                                                    c[3] as f32,
                                                ];
                                            }
                                            dst[..4].copy_from_slice(&last_cmyk);
                                            dst[4] = src[3];
                                        }
                                    }
                                }
                            },
                        );
                        out
                    })
                };
                if let Some(buf) = copied {
                    state.backdrop = Some(buf.clone());
                    state.data = buf;
                    layer.group_alpha = CoverageMask::filled(rect, 0.0, max)?.alpha;
                }
            }
            layer.cmyk = Some(state);
        } else if !kind.isolated && !rect.is_empty() {
            debug_assert!(self.batch.is_empty() && self.background.is_none());
            if let Some(parent_cmyk) = &self.cmyk {
                // Non-isolated additive group nested inside a subtractive CMYK group:
                // convert the parent's CMYK backdrop to sRGB (§11.4.3).
                let parent_buf = match (self.knockout, &parent_cmyk.backdrop) {
                    (false, _) => Some(&parent_cmyk.data),
                    (true, b) => b.as_ref(),
                };
                if let Some(buf) = parent_buf.filter(|b| !b.is_empty()) {
                    let mut converted = Canvas::unpainted(rect, max)?;
                    converted.create();
                    let src_rect = self.canvas.rect;
                    let src_w = src_rect.width();
                    let dst_w = rect.width();
                    let sx = (rect.x0 - src_rect.x0) as usize;
                    let chunk = dst_w.max(1) * BAND_ROWS;
                    par_chunks_mut(
                        &mut converted.data,
                        chunk * 4,
                        threads_for(rect.area()),
                        |b, dst_b| {
                            let y_start = rect.y0 + (b * BAND_ROWS) as i32;
                            let mut last_cmyk = [f32::NAN; 4];
                            let mut last_rgb = [0.0f32; 3];
                            for (r, dst_row) in dst_b.chunks_exact_mut(dst_w * 4).enumerate() {
                                let sy = (y_start + r as i32 - src_rect.y0) as usize;
                                let src_row =
                                    &buf[(sy * src_w + sx) * 5..(sy * src_w + sx + dst_w) * 5];
                                for (dst, src) in
                                    dst_row.chunks_exact_mut(4).zip(src_row.chunks_exact(5))
                                {
                                    if src[4] > 0.0 {
                                        let c = [src[0], src[1], src[2], src[3]];
                                        if c != last_cmyk {
                                            last_cmyk = c;
                                            let rgb = cmyk_to_srgb(
                                                f64::from(c[0]),
                                                f64::from(c[1]),
                                                f64::from(c[2]),
                                                f64::from(c[3]),
                                            );
                                            last_rgb =
                                                [rgb[0] as f32, rgb[1] as f32, rgb[2] as f32];
                                        }
                                        dst[..3].copy_from_slice(&last_rgb);
                                        dst[3] = src[4];
                                    }
                                }
                            }
                        },
                    );
                    layer.start_from(&converted, budget)?;
                }
            } else {
                // Inside a knockout group every element, groups included, sees the initial backdrop.
                let below = match (self.knockout, &self.backdrop) {
                    (false, _) => Some(&self.canvas),
                    (true, backdrop) => backdrop.as_ref(),
                };
                let below = below.filter(|below| !below.data.is_empty());
                // Over nothing, a non-isolated group is the same as an isolated one.
                if let Some(below) = below {
                    layer.start_from(below, budget)?;
                }
            }
        }
        if self.knockout || self.shape.is_some() {
            layer.shape = Some(CoverageMask::filled(rect, 0.0, max)?);
        }
        Ok(layer)
    }

    pub fn rect(&self) -> IRect {
        self.canvas.rect
    }

    pub fn byte_size(&self) -> usize {
        let shape = self.shape.as_ref().map_or(0, |s| s.alpha.len());
        // The colour, alpha and shape of its pixels, and its backdrop with the alpha apart.
        let has_backdrop = self.backdrop.is_some()
            || self.lacks_backdrop
            || self.cmyk.as_ref().is_some_and(|c| c.backdrop.is_some());
        let floats = if self.cmyk.is_some() {
            if has_backdrop { 5 + 5 + 1 } else { 5 }
        } else if has_backdrop {
            4 + 4 + 1
        } else {
            4
        };
        (self.canvas.rect.area() * floats + shape) * size_of::<f32>()
    }

    pub fn is_knockout(&self) -> bool {
        self.knockout
    }

    /// Whether sources should tell shape and opacity apart.
    pub fn needs_shape(&self) -> bool {
        self.knockout || self.shape.is_some()
    }

    /// Finishes a subtractive CMYK group without converting through sRGB, returning
    /// `[c, m, y, k, a]` pixels over `rect`, the active painted bounds, and optional shape.
    pub fn finish_cmyk(mut self) -> (Vec<f32>, IRect, IRect, Option<CoverageMask>) {
        debug_assert!(self.batch.is_empty() && self.background.is_none());
        let rect = self.canvas.rect;
        let Some(mut cmyk) = self.cmyk.take() else {
            return (Vec::new(), rect, IRect::EMPTY, self.shape);
        };
        let painted = cmyk.painted;
        if painted.is_empty() || cmyk.data.is_empty() {
            return (Vec::new(), rect, IRect::EMPTY, self.shape);
        }
        if let Some(backdrop) = cmyk.backdrop.take() {
            let group_alpha = &self.group_alpha;
            let width = rect.width();
            let skip = (painted.y0 - rect.y0) as usize * width;
            let rows = painted.height();
            let chunk = width.max(1) * BAND_ROWS;
            let threads = threads_for(rows * width);
            par_chunks_mut(
                &mut cmyk.data[skip * 5..(skip + rows * width) * 5],
                chunk * 5,
                threads,
                |i, band| {
                    let start = skip + i * chunk;
                    for (j, px) in band.chunks_exact_mut(5).enumerate() {
                        let idx = start + j;
                        let a = group_alpha[idx];
                        if a <= 0.0 {
                            px.fill(0.0);
                            continue;
                        }
                        let bp = &backdrop[idx * 5..idx * 5 + 5];
                        let removed = remove_group_backdrop_cmyk(
                            [
                                f64::from(px[0]),
                                f64::from(px[1]),
                                f64::from(px[2]),
                                f64::from(px[3]),
                            ],
                            f64::from(a),
                            [
                                f64::from(bp[0]),
                                f64::from(bp[1]),
                                f64::from(bp[2]),
                                f64::from(bp[3]),
                            ],
                            f64::from(bp[4]),
                        );
                        for (dst, &src) in px[..4].iter_mut().zip(&removed) {
                            *dst = src as f32;
                        }
                        px[4] = a;
                    }
                },
            );
        }
        (cmyk.data, rect, painted, self.shape)
    }

    /// Result of the group: its colour with the backdrop removed (§11.4.3), its alpha and, if an
    /// enclosing group needs it, its shape. Nothing may be waiting.
    pub fn finish(mut self) -> (Canvas, Option<CoverageMask>) {
        debug_assert!(self.batch.is_empty() && self.background.is_none());
        let mut canvas = self.canvas;
        canvas.create();
        if let Some(cmyk) = self.cmyk.take() {
            if !cmyk.data.is_empty() {
                let group_alpha = &self.group_alpha;
                let backdrop = cmyk.backdrop.as_deref();
                let chunk = canvas.rect.width().max(1) * BAND_ROWS;
                let threads = threads_for(canvas.rect.area());
                par_chunks_mut(&mut canvas.data, chunk * 4, threads, |i, out| {
                    let start = i * chunk;
                    let src = cmyk.data[start * 5..].chunks_exact(5);
                    let mut last_cmyk = [f64::NAN; 4];
                    let mut last_rgb = [0.0f64; 3];
                    for (j, (dst, px)) in out.chunks_exact_mut(4).zip(src).enumerate() {
                        let (cmyk_val, alpha) = if let Some(b) = backdrop {
                            let idx = start + j;
                            let a = group_alpha[idx];
                            if a <= 0.0 {
                                continue;
                            }
                            let bp = &b[idx * 5..idx * 5 + 5];
                            let removed = remove_group_backdrop_cmyk(
                                [
                                    f64::from(px[0]),
                                    f64::from(px[1]),
                                    f64::from(px[2]),
                                    f64::from(px[3]),
                                ],
                                f64::from(a),
                                [
                                    f64::from(bp[0]),
                                    f64::from(bp[1]),
                                    f64::from(bp[2]),
                                    f64::from(bp[3]),
                                ],
                                f64::from(bp[4]),
                            );
                            (removed, a)
                        } else {
                            if px[4] <= 0.0 {
                                continue;
                            }
                            (
                                [
                                    f64::from(px[0]),
                                    f64::from(px[1]),
                                    f64::from(px[2]),
                                    f64::from(px[3]),
                                ],
                                px[4],
                            )
                        };
                        if cmyk_val != last_cmyk {
                            last_cmyk = cmyk_val;
                            last_rgb =
                                cmyk_to_srgb(cmyk_val[0], cmyk_val[1], cmyk_val[2], cmyk_val[3]);
                        }
                        set_rgb(dst, last_rgb);
                        dst[3] = alpha;
                    }
                });
            }
            return (canvas, self.shape);
        }
        if let Some(backdrop) = &self.backdrop {
            let group_alpha = &self.group_alpha;
            let chunk = canvas.rect.width().max(1) * BAND_ROWS;
            let threads = threads_for(canvas.rect.area());
            par_chunks_mut(&mut canvas.data, chunk * 4, threads, |i, out| {
                let start = i * chunk;
                let below = backdrop.data[start * 4..].chunks_exact(4);
                let alphas = &group_alpha[start..];
                for ((px, b), &a) in out.chunks_exact_mut(4).zip(below).zip(alphas) {
                    let color =
                        remove_group_backdrop(rgb64(px), f64::from(a), rgb64(b), f64::from(b[3]));
                    set_rgb(px, color);
                    px[3] = a;
                }
            });
        }
        (canvas, self.shape)
    }

    /// Composites `source` as the next element of the group. Nothing may be waiting.
    pub fn paint(&mut self, source: Source<'_>, with: &Compositing<'_>) {
        debug_assert!(self.batch.is_empty() && self.background.is_none());
        if self.cmyk.is_some() {
            self.paint_cmyk(source, with);
            return;
        }
        self.changes += 1;
        let mut area = self.canvas.rect.intersect(with.bounds);
        if let Some(c) = with.coverage {
            area = area.intersect(c.rect);
        }
        if let Source::Raster(canvas, _) = source {
            area = area.intersect(canvas.rect);
        }
        if let Source::RasterCmyk(buf, src_rect, painted, _) = source {
            if buf.is_empty() || buf.len() < src_rect.area().saturating_mul(5) {
                return;
            }
            area = area.intersect(src_rect).intersect(painted);
        }
        if area.is_empty() || (with.alpha <= 0.0 && !self.needs_shape()) {
            return;
        }
        self.canvas.create();
        let rect = self.canvas.rect;
        let width = rect.width();
        let skip = (area.y0 - rect.y0) as usize * width;
        let rows = area.height();
        let changed = self.mosaics.iter_mut().skip((area.y0 - rect.y0) as usize);
        changed.take(rows).for_each(Mosaic::close);
        let first = (area.y0 - rect.y0) as usize;
        self.clips.forget(first..first + rows);
        let mut colors = &mut self.canvas.data[skip * 4..(skip + rows * width) * 4];
        let mut alphas: &mut [f32] = match self.group_alpha.is_empty() {
            true => &mut [],
            false => &mut self.group_alpha[skip..skip + rows * width],
        };
        let mut shapes: &mut [f32] = match &mut self.shape {
            Some(s) => &mut s.alpha[skip..skip + rows * width],
            None => &mut [],
        };
        let mut bands = Vec::with_capacity(rows.div_ceil(BAND_ROWS));
        let mut y = area.y0;
        while y < area.y1 {
            let n = ((area.y1 - y) as usize).min(BAND_ROWS) * width;
            let (head, tail) = std::mem::take(&mut colors).split_at_mut(n * 4);
            let (a_head, a_tail) = split_optional(std::mem::take(&mut alphas), n);
            let (s_head, s_tail) = split_optional(std::mem::take(&mut shapes), n);
            bands.push(Band {
                y,
                colors: head,
                group_alpha: a_head,
                shape: s_head,
            });
            (colors, alphas, shapes) = (tail, a_tail, s_tail);
            y += BAND_ROWS as i32;
        }
        let (backdrop, knockout) = (self.backdrop.as_ref(), self.knockout);
        let threads = threads_for(area.area());
        par_chunks_mut(&mut bands, 1, threads, |_, band| {
            for band in band {
                paint_band(band, rect, area, source, with, backdrop, knockout);
            }
        });
    }

    /// Subtractive CMYK compositing for groups with a CMYK `/CS` (§11.3.5.1, §11.4.3).
    fn paint_cmyk(&mut self, source: Source<'_>, with: &Compositing<'_>) {
        self.changes += 1;
        let mut area = self.canvas.rect.intersect(with.bounds);
        if let Some(c) = with.coverage {
            area = area.intersect(c.rect);
        }
        if let Source::Raster(canvas, _) = source {
            area = area.intersect(canvas.rect);
        }
        if let Source::RasterCmyk(buf, src_rect, painted, _) = source {
            if buf.is_empty() || buf.len() < src_rect.area().saturating_mul(5) {
                return;
            }
            area = area.intersect(src_rect).intersect(painted);
        }
        if area.is_empty() || (with.alpha <= 0.0 && !self.needs_shape()) {
            return;
        }
        let rect = self.canvas.rect;
        let width = rect.width();
        let cmyk = self.cmyk.as_mut().unwrap();
        if cmyk.data.is_empty() {
            cmyk.data.resize(rect.area() * 5, 0.0);
        }
        cmyk.painted = cmyk.painted.union(area);
        let skip = (area.y0 - rect.y0) as usize * width;
        let rows = area.height();
        let mut colors = &mut cmyk.data[skip * 5..(skip + rows * width) * 5];
        let mut alphas: &mut [f32] = match self.group_alpha.is_empty() {
            true => &mut [],
            false => &mut self.group_alpha[skip..skip + rows * width],
        };
        let mut shapes: &mut [f32] = match &mut self.shape {
            Some(s) => &mut s.alpha[skip..skip + rows * width],
            None => &mut [],
        };
        let mut bands = Vec::with_capacity(rows.div_ceil(BAND_ROWS));
        let mut y = area.y0;
        while y < area.y1 {
            let n = ((area.y1 - y) as usize).min(BAND_ROWS) * width;
            let (head, tail) = std::mem::take(&mut colors).split_at_mut(n * 5);
            let (a_head, a_tail) = split_optional(std::mem::take(&mut alphas), n);
            let (s_head, s_tail) = split_optional(std::mem::take(&mut shapes), n);
            bands.push(Band {
                y,
                colors: head,
                group_alpha: a_head,
                shape: s_head,
            });
            (colors, alphas, shapes) = (tail, a_tail, s_tail);
            y += BAND_ROWS as i32;
        }
        let solid_cmyk = match source {
            Source::SolidCmyk(c) => Some(c.map(f64::from)),
            Source::Solid(rgb) => Some(srgb_to_cmyk(
                f64::from(rgb[0]),
                f64::from(rgb[1]),
                f64::from(rgb[2]),
            )),
            _ => None,
        };
        let backdrop = cmyk.backdrop.as_deref();
        let knockout = self.knockout;
        let threads = threads_for(area.area());
        // Fast path: opaque unmasked Normal solid fill in a non-knockout CMYK layer.
        if !knockout
            && with.mode == BlendMode::Normal
            && with.alpha >= 1.0
            && with.coverage.is_none()
            && with.clip.is_none()
            && with.soft_mask.is_none()
            && let Some(c) = solid_cmyk
        {
            let fill = [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32, 1.0f32];
            let n = area.width();
            let from = (area.x0 - rect.x0) as usize;
            par_chunks_mut(&mut bands, 1, threads, |_, band_slice| {
                for band in band_slice {
                    for (r, row_colors) in band.colors.chunks_exact_mut(width * 5).enumerate() {
                        let dst_slice = &mut row_colors[from * 5..(from + n) * 5];
                        for px in dst_slice.chunks_exact_mut(5) {
                            px.copy_from_slice(&fill);
                        }
                        let row_in_band = r * width + from;
                        if !band.shape.is_empty() {
                            band.shape[row_in_band..row_in_band + n].fill(1.0);
                        }
                        if !band.group_alpha.is_empty() {
                            band.group_alpha[row_in_band..row_in_band + n].fill(1.0);
                        }
                    }
                }
            });
            return;
        }
        let solid_cmyk_f32 =
            solid_cmyk.map(|c| [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32]);
        par_chunks_mut(&mut bands, 1, threads, |_, band_slice| {
            let n = area.width();
            let from = (area.x0 - rect.x0) as usize;
            let mut shape = vec![0.0f32; n];
            let mut opacity = vec![0.0f32; n];
            let taken = if matches!(source, Source::Points(_)) {
                n
            } else {
                0
            };
            let mut points = vec![[0.0f32; 4]; taken];
            let mut pixels = vec![0.0f32; taken * 4];
            let mut last_rgb = [f32::NAN; 3];
            let mut last_cmyk = [0.0f64; 4];
            for band in band_slice {
                for (r, row_colors) in band.colors.chunks_exact_mut(width * 5).enumerate() {
                    let y = band.y + r as i32;
                    match with.coverage {
                        Some(c) => shape.copy_from_slice(c.row(y, area.x0, area.x1)),
                        None => shape.fill(1.0),
                    }
                    if let Some(mask) = with.clip {
                        multiply(&mut shape, mask.row(y, area.x0, area.x1));
                    }
                    opacity.fill(1.0);
                    let constant = if with.alpha_is_shape {
                        &mut shape
                    } else {
                        &mut opacity
                    };
                    if with.alpha < 1.0 {
                        let a = with.alpha as f32;
                        constant.iter_mut().for_each(|v| *v *= a);
                    }
                    if let Some(soft) = with.soft_mask {
                        multiply_soft(constant, soft, y, area.x0);
                    }
                    let mut raster: &[f32] = &[];
                    let mut raster_cmyk: &[f32] = &[];
                    if let Source::Points(pt_src) = source {
                        let found = pt_src.row(y, area.x0, &mut points);
                        points[..found.start].fill([0.0; 4]);
                        points[found.end..].fill([0.0; 4]);
                        for (px, [r, g, b, a]) in pixels.chunks_exact_mut(4).zip(&points) {
                            let over = if *a > 0.0 { 1.0 / a } else { 0.0 };
                            px.copy_from_slice(&[r * over, g * over, b * over, *a]);
                        }
                        for (s, p) in shape.iter_mut().zip(&points) {
                            *s *= p[3];
                        }
                        raster = &pixels;
                    }
                    if let Source::Raster(canvas, meaning) = source {
                        raster = canvas.row(y, area.x0, area.x1);
                        let alphas = raster.chunks_exact(4).map(|px| px[3]);
                        match meaning {
                            AlphaMeaning::Shape => {
                                shape.iter_mut().zip(alphas).for_each(|(s, a)| *s *= a)
                            }
                            AlphaMeaning::Opacity => {
                                opacity.iter_mut().zip(alphas).for_each(|(q, a)| *q *= a)
                            }
                            AlphaMeaning::Both(own) => {
                                let own = own.row(y, area.x0, area.x1);
                                for (((s, q), a), o) in
                                    shape.iter_mut().zip(&mut opacity).zip(alphas).zip(own)
                                {
                                    *s *= o;
                                    *q *= if *o > 0.0 { (a / o).min(1.0) } else { 0.0 };
                                }
                            }
                        }
                    }
                    if let Source::RasterCmyk(buf, src_rect, _, meaning) = source {
                        let sw = src_rect.width();
                        let sy = (y - src_rect.y0) as usize;
                        let sx = (area.x0 - src_rect.x0) as usize;
                        raster_cmyk = &buf[(sy * sw + sx) * 5..(sy * sw + sx + n) * 5];
                        let alphas = raster_cmyk.chunks_exact(5).map(|px| px[4]);
                        match meaning {
                            AlphaMeaning::Shape => {
                                shape.iter_mut().zip(alphas).for_each(|(s, a)| *s *= a)
                            }
                            AlphaMeaning::Opacity => {
                                opacity.iter_mut().zip(alphas).for_each(|(q, a)| *q *= a)
                            }
                            AlphaMeaning::Both(own) => {
                                let own = own.row(y, area.x0, area.x1);
                                for (((s, q), a), o) in
                                    shape.iter_mut().zip(&mut opacity).zip(alphas).zip(own)
                                {
                                    *s *= o;
                                    *q *= if *o > 0.0 { (a / o).min(1.0) } else { 0.0 };
                                }
                            }
                        }
                    }
                    let row_in_band = r * width + from;
                    if !band.shape.is_empty() {
                        for (acc, f) in band.shape[row_in_band..row_in_band + n]
                            .iter_mut()
                            .zip(&shape)
                        {
                            *acc += f - *acc * f;
                        }
                    }
                    let mut color_at = |i: usize| -> [f64; 4] {
                        if let Some(c) = solid_cmyk {
                            return c;
                        }
                        if matches!(source, Source::RasterCmyk(..)) {
                            return [
                                f64::from(raster_cmyk[i * 5]),
                                f64::from(raster_cmyk[i * 5 + 1]),
                                f64::from(raster_cmyk[i * 5 + 2]),
                                f64::from(raster_cmyk[i * 5 + 3]),
                            ];
                        }
                        let rgb = [raster[i * 4], raster[i * 4 + 1], raster[i * 4 + 2]];
                        if rgb != last_rgb {
                            last_rgb = rgb;
                            last_cmyk = srgb_to_cmyk(
                                f64::from(rgb[0]),
                                f64::from(rgb[1]),
                                f64::from(rgb[2]),
                            );
                        }
                        last_cmyk
                    };
                    let dst_slice = &mut row_colors[from * 5..(from + n) * 5];
                    let g_alphas: &mut [f32] = if band.group_alpha.is_empty() {
                        &mut []
                    } else {
                        &mut band.group_alpha[row_in_band..row_in_band + n]
                    };
                    if knockout {
                        let row_offset = (y - rect.y0) as usize * width + from;
                        let below = backdrop.map(|b| &b[row_offset * 5..(row_offset + n) * 5]);
                        for (i, px) in dst_slice.chunks_exact_mut(5).enumerate() {
                            if shape[i] <= 0.0 {
                                continue;
                            }
                            let initial = below.map_or(([0.0; 4], 0.0), |b| {
                                let bp = &b[i * 5..i * 5 + 5];
                                (
                                    [
                                        f64::from(bp[0]),
                                        f64::from(bp[1]),
                                        f64::from(bp[2]),
                                        f64::from(bp[3]),
                                    ],
                                    f64::from(bp[4]),
                                )
                            });
                            let previous = CmykKnockoutState {
                                cmyk: [
                                    f64::from(px[0]),
                                    f64::from(px[1]),
                                    f64::from(px[2]),
                                    f64::from(px[3]),
                                ],
                                total_alpha: f64::from(px[4]),
                                group_alpha: f64::from(g_alphas.get(i).copied().unwrap_or(px[4])),
                            };
                            let next = composite_knockout_step_cmyk(
                                initial,
                                previous,
                                color_at(i),
                                f64::from(shape[i]),
                                f64::from(opacity[i]),
                                with.mode,
                            );
                            for (dst, &src) in px[..4].iter_mut().zip(&next.cmyk) {
                                *dst = src as f32;
                            }
                            px[4] = next.total_alpha as f32;
                            if let Some(g) = g_alphas.get_mut(i) {
                                *g = next.group_alpha as f32;
                            }
                        }
                    } else if with.mode == BlendMode::Normal {
                        if let Some(src) = solid_cmyk_f32 {
                            for (i, px) in dst_slice.chunks_exact_mut(5).enumerate() {
                                let a = shape[i] * opacity[i];
                                if a <= 0.0 {
                                    continue;
                                }
                                if a >= 1.0 {
                                    px[..4].copy_from_slice(&src);
                                    px[4] = 1.0;
                                } else {
                                    let kept = px[4] * (1.0 - a);
                                    let out_a = a + kept;
                                    let inv = 1.0 / out_a;
                                    for k in 0..4 {
                                        px[k] = (px[k] * kept + src[k] * a) * inv;
                                    }
                                    px[4] = out_a;
                                }
                                if let Some(g) = g_alphas.get_mut(i) {
                                    *g += a - *g * a;
                                }
                            }
                        } else {
                            for (i, px) in dst_slice.chunks_exact_mut(5).enumerate() {
                                let a = shape[i] * opacity[i];
                                if a <= 0.0 {
                                    continue;
                                }
                                let s = color_at(i);
                                let src = [s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32];
                                if a >= 1.0 {
                                    px[..4].copy_from_slice(&src);
                                    px[4] = 1.0;
                                } else {
                                    let kept = px[4] * (1.0 - a);
                                    let out_a = a + kept;
                                    let inv = 1.0 / out_a;
                                    for k in 0..4 {
                                        px[k] = (px[k] * kept + src[k] * a) * inv;
                                    }
                                    px[4] = out_a;
                                }
                                if let Some(g) = g_alphas.get_mut(i) {
                                    *g += a - *g * a;
                                }
                            }
                        }
                    } else if matches!(with.mode, BlendMode::Multiply | BlendMode::Screen) {
                        let is_multiply = with.mode == BlendMode::Multiply;
                        for (i, px) in dst_slice.chunks_exact_mut(5).enumerate() {
                            let a = shape[i] * opacity[i];
                            if a <= 0.0 {
                                continue;
                            }
                            let s = color_at(i);
                            let cs = [s[0] as f32, s[1] as f32, s[2] as f32, s[3] as f32];
                            let ab = px[4];
                            if ab <= 0.0 {
                                px[..4].copy_from_slice(&cs);
                                px[4] = a.min(1.0);
                            } else {
                                let ar = (ab + a - ab * a).min(1.0);
                                let inv_ar = 1.0 / ar;
                                let wb = (1.0 - a) * ab * inv_ar;
                                let ws = (1.0 - ab) * a * inv_ar;
                                let wbl = ab * a * inv_ar;
                                for k in 0..4 {
                                    let cb = px[k];
                                    let bl = if is_multiply {
                                        cb + cs[k] - cb * cs[k]
                                    } else {
                                        cb * cs[k]
                                    };
                                    px[k] = (wb * cb + ws * cs[k] + wbl * bl).clamp(0.0, 1.0);
                                }
                                px[4] = ar;
                            }
                            if let Some(g) = g_alphas.get_mut(i) {
                                *g += a - *g * a;
                            }
                        }
                    } else {
                        for (i, px) in dst_slice.chunks_exact_mut(5).enumerate() {
                            let a = shape[i] * opacity[i];
                            if a <= 0.0 {
                                continue;
                            }
                            let src = color_at(i);
                            let (out_cmyk, out_a) = composite_src_over_cmyk(
                                [
                                    f64::from(px[0]),
                                    f64::from(px[1]),
                                    f64::from(px[2]),
                                    f64::from(px[3]),
                                ],
                                f64::from(px[4]),
                                src,
                                f64::from(a),
                                with.mode,
                            );
                            for (dst, &src) in px[..4].iter_mut().zip(&out_cmyk) {
                                *dst = src as f32;
                            }
                            px[4] = out_a as f32;
                            if let Some(g) = g_alphas.get_mut(i) {
                                *g += a - *g * a;
                            }
                        }
                    }
                }
            }
        });
    }
}

fn split_optional(slice: &mut [f32], at: usize) -> (&mut [f32], &mut [f32]) {
    let at = at.min(slice.len());
    slice.split_at_mut(at)
}

fn rgb64(px: &[f32]) -> [f64; 3] {
    [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])]
}

fn set_rgb(px: &mut [f32], rgb: [f64; 3]) {
    for (out, c) in px.iter_mut().zip(rgb) {
        *out = c as f32;
    }
}

fn paint_band(
    band: &mut Band<'_>,
    rect: IRect,
    area: IRect,
    source: Source<'_>,
    with: &Compositing<'_>,
    backdrop: Option<&Canvas>,
    knockout: bool,
) {
    let width = rect.width();
    let (from, n) = ((area.x0 - rect.x0) as usize, area.width());
    let columns = from..from + n;
    // Shape and opacity of the source at each pixel of the row.
    let mut shape = vec![0.0f32; n];
    let mut opacity = vec![0.0f32; n];
    // Colours of the points, times their alpha, and as in any other raster.
    let taken = if matches!(source, Source::Points(_)) {
        n
    } else {
        0
    };
    let mut points = vec![[0.0f32; 4]; taken];
    let mut pixels = vec![0.0f32; taken * 4];
    for (r, colors) in band.colors.chunks_exact_mut(width * 4).enumerate() {
        let y = band.y + r as i32;
        match with.coverage {
            Some(c) => shape.copy_from_slice(c.row(y, area.x0, area.x1)),
            None => shape.fill(1.0),
        }
        if let Some(mask) = with.clip {
            multiply(&mut shape, mask.row(y, area.x0, area.x1));
        }
        opacity.fill(1.0);
        let constant = if with.alpha_is_shape {
            &mut shape
        } else {
            &mut opacity
        };
        if with.alpha < 1.0 {
            let a = with.alpha as f32;
            constant.iter_mut().for_each(|v| *v *= a);
        }
        if let Some(soft) = with.soft_mask {
            multiply_soft(constant, soft, y, area.x0);
        }
        let mut raster: &[f32] = &[];
        if let Source::Points(from) = source {
            let found = from.row(y, area.x0, &mut points);
            if !knockout && band.shape.is_empty() && band.group_alpha.is_empty() {
                let is_masked =
                    with.coverage.is_some() || with.clip.is_some() || with.soft_mask.is_some();
                let factor = is_masked.then(|| {
                    multiply(&mut shape, &opacity);
                    &shape[found.clone()]
                });
                let alpha = if is_masked { 1.0 } else { with.alpha as f32 };
                let colors = &mut colors[(columns.start + found.start) * 4..][..found.len() * 4];
                blend_points(colors, &points[found], factor, alpha, with.mode);
                continue;
            }
            points[..found.start].fill([0.0; 4]);
            points[found.end..].fill([0.0; 4]);
            for (px, [r, g, b, a]) in pixels.chunks_exact_mut(4).zip(&points) {
                let over = if *a > 0.0 { 1.0 / a } else { 0.0 };
                px.copy_from_slice(&[r * over, g * over, b * over, *a]);
            }
            let alphas = points.iter().map(|p| p[3]);
            shape.iter_mut().zip(alphas).for_each(|(s, a)| *s *= a);
            raster = &pixels;
        }
        if let Source::Raster(canvas, meaning) = source {
            raster = canvas.row(y, area.x0, area.x1);
            let alphas = raster.chunks_exact(4).map(|px| px[3]);
            match meaning {
                AlphaMeaning::Shape => shape.iter_mut().zip(alphas).for_each(|(s, a)| *s *= a),
                AlphaMeaning::Opacity => opacity.iter_mut().zip(alphas).for_each(|(q, a)| *q *= a),
                AlphaMeaning::Both(own) => {
                    let own = own.row(y, area.x0, area.x1);
                    for (((s, q), a), o) in shape.iter_mut().zip(&mut opacity).zip(alphas).zip(own)
                    {
                        *s *= o;
                        *q *= if *o > 0.0 { (a / o).min(1.0) } else { 0.0 };
                    }
                }
            }
        }
        if let Source::RasterCmyk(buf, src_rect, _, meaning) = source {
            let sw = src_rect.width();
            let sy = (y - src_rect.y0) as usize;
            let sx = (area.x0 - src_rect.x0) as usize;
            let row_slice = &buf[(sy * sw + sx) * 5..(sy * sw + sx + n) * 5];
            let alphas = row_slice.chunks_exact(5).map(|px| px[4]);
            match meaning {
                AlphaMeaning::Shape => shape.iter_mut().zip(alphas).for_each(|(s, a)| *s *= a),
                AlphaMeaning::Opacity => opacity.iter_mut().zip(alphas).for_each(|(q, a)| *q *= a),
                AlphaMeaning::Both(own) => {
                    let own = own.row(y, area.x0, area.x1);
                    for (((s, q), a), o) in shape.iter_mut().zip(&mut opacity).zip(alphas).zip(own)
                    {
                        *s *= o;
                        *q *= if *o > 0.0 { (a / o).min(1.0) } else { 0.0 };
                    }
                }
            }
        }

        let row = r * width;
        let colors = &mut colors[columns.start * 4..columns.end * 4];
        let alphas = match band.group_alpha.is_empty() {
            true => &mut [][..],
            false => &mut band.group_alpha[row + columns.start..row + columns.end],
        };
        if !band.shape.is_empty() {
            let shapes = &mut band.shape[row + columns.start..row + columns.end];
            for (acc, f) in shapes.iter_mut().zip(&shape) {
                *acc += f - *acc * f;
            }
        }
        let solid_rgb = match source {
            Source::Solid(rgb) => Some(rgb),
            Source::SolidCmyk(c) => Some(
                cmyk_to_srgb(
                    f64::from(c[0]),
                    f64::from(c[1]),
                    f64::from(c[2]),
                    f64::from(c[3]),
                )
                .map(|v| v as f32),
            ),
            _ => None,
        };
        let mut last_cmyk = [f32::NAN; 4];
        let mut last_rgb = [0.0f32; 3];
        let color_at = |i: usize| {
            if let Some(rgb) = solid_rgb {
                return rgb;
            }
            if let Source::RasterCmyk(buf, src_rect, _, _) = source {
                let sw = src_rect.width();
                let sy = (y - src_rect.y0) as usize;
                let sx = (area.x0 - src_rect.x0) as usize + i;
                let px = &buf[(sy * sw + sx) * 5..(sy * sw + sx) * 5 + 5];
                let c = [px[0], px[1], px[2], px[3]];
                if c != last_cmyk {
                    last_cmyk = c;
                    last_rgb = cmyk_to_srgb(
                        f64::from(c[0]),
                        f64::from(c[1]),
                        f64::from(c[2]),
                        f64::from(c[3]),
                    )
                    .map(|v| v as f32);
                }
                return last_rgb;
            }
            [raster[i * 4], raster[i * 4 + 1], raster[i * 4 + 2]]
        };
        if knockout {
            let below = backdrop.map(|b| b.row(y, area.x0, area.x1));
            knockout_row(colors, alphas, &shape, &opacity, color_at, below, with.mode);
        } else {
            blend_row(colors, alphas, &shape, &opacity, color_at, with.mode);
        }
    }
}

fn multiply(values: &mut [f32], by: &[f32]) {
    for (v, b) in values.iter_mut().zip(by) {
        *v *= b;
    }
}

/// Multiplies a row that starts at `(x0, y)` by a soft mask.
fn multiply_soft(values: &mut [f32], soft: &SoftMaskValues, y: i32, x0: i32) {
    let rect = soft.mask.rect;
    let row = IRect::new(x0, y, x0 + values.len() as i32, y + 1);
    let inner = row.intersect(rect);
    if inner.is_empty() {
        values.iter_mut().for_each(|v| *v *= soft.outside);
        return;
    }
    let (a, b) = ((inner.x0 - x0) as usize, (inner.x1 - x0) as usize);
    multiply(&mut values[a..b], soft.mask.row(y, inner.x0, inner.x1));
    values[..a].iter_mut().for_each(|v| *v *= soft.outside);
    values[b..].iter_mut().for_each(|v| *v *= soft.outside);
}

/// Basic compositing formula (§11.3.6) for a row of an ordinary group.
fn blend_row(
    colors: &mut [f32],
    group_alpha: &mut [f32],
    shape: &[f32],
    opacity: &[f32],
    mut color_at: impl FnMut(usize) -> [f32; 3],
    mode: BlendMode,
) {
    for (i, px) in colors.chunks_exact_mut(4).enumerate() {
        let a = shape[i] * opacity[i];
        if a <= 0.0 {
            continue;
        }
        let color = color_at(i);
        if mode != BlendMode::Normal {
            let (rgb, alpha) = composite_src_over(
                rgb64(px),
                f64::from(px[3]),
                color.map(f64::from),
                f64::from(a),
                mode,
            );
            set_rgb(px, rgb);
            px[3] = alpha as f32;
        } else if a >= 1.0 {
            px[..3].copy_from_slice(&color);
            px[3] = 1.0;
        } else {
            let kept = px[3] * (1.0 - a);
            let alpha = a + kept;
            for (out, c) in px[..3].iter_mut().zip(color) {
                *out = (*out * kept + c * a) / alpha;
            }
            px[3] = alpha;
        }
        if let Some(g) = group_alpha.get_mut(i) {
            *g += a - *g * a;
        }
    }
}

/// Basic compositing formula (§11.3.6) for points, whose colours are multiplied by their alpha, over
/// the pixels of a row. The opacity is `alpha`, times that of `factor` if there is any.
fn blend_points(
    colors: &mut [f32],
    points: &[[f32; 4]],
    factor: Option<&[f32]>,
    alpha: f32,
    mode: BlendMode,
) {
    let run = PointRun {
        colors,
        points,
        factor,
        alpha,
    };
    blend_in_mode(run, mode);
}

/// The same when the colours below are multiplied by their alpha too. There can be some more colour
/// than alpha in the result because of rounding errors.
pub(crate) fn blend_multiplied(
    below: &mut [[f32; 4]],
    points: &[[f32; 4]],
    factor: Option<&[f32]>,
    alpha: f32,
    mode: BlendMode,
) {
    // Fast algebraically simplified 4-channel vector paths when source points are already scaled.
    if factor.is_none() && alpha == 1.0 {
        match mode {
            BlendMode::Normal => {
                for (b, s) in below.iter_mut().zip(points) {
                    let inv_sa = 1.0 - s[3];
                    for c in 0..4 {
                        b[c] = s[c] + b[c] * inv_sa;
                    }
                }
                return;
            }
            BlendMode::Screen => {
                // b*(1-sa) + s*(1-ba) + (b*sa + s*ba - b*s) = s + b*(1-s), which is what alpha needs too:
                // all the components of several points are done at once.
                let points = points.as_flattened().iter();
                for (b, s) in below.as_flattened_mut().iter_mut().zip(points) {
                    *b = s + *b * (1.0 - s);
                }
                return;
            }
            BlendMode::Multiply => {
                // b*(1-sa) + s*(1-ba) + b*s = b*(1-sa+s) + s*(1-ba), which also equals ba+sa-ba*sa for c=3.
                for (b, s) in below.iter_mut().zip(points) {
                    let inv_sa = 1.0 - s[3];
                    let inv_ba = 1.0 - b[3];
                    for c in 0..4 {
                        b[c] = b[c] * (inv_sa + s[c]) + s[c] * inv_ba;
                    }
                }
                return;
            }
            BlendMode::Difference => {
                // b*(1-sa) + s*(1-ba) + |b*sa - s*ba| = b + s - 2*min(b*sa, s*ba) for RGB.
                for (b, s) in below.iter_mut().zip(points) {
                    let ba = b[3];
                    let sa = s[3];
                    for c in 0..3 {
                        let m = (b[c] * sa).min(s[c] * ba);
                        b[c] = b[c] + s[c] - 2.0 * m;
                    }
                    b[3] = sa + ba * (1.0 - sa);
                }
                return;
            }
            _ => {}
        }
    }
    let (mut below, mut points, mut factor) = (below, points, factor);
    if matches!(mode, BlendMode::Color | BlendMode::Luminosity) {
        // The most expensive ones are done by several points at once.
        let count = below.len().min(points.len()) / LANES * LANES;
        let (head, tail) = below.split_at_mut(count);
        let (own, rest) = points.split_at(count);
        let factors = factor.map(|f| f.split_at(count));
        for (i, (below, own)) in head
            .as_chunks_mut::<LANES>()
            .0
            .iter_mut()
            .zip(own.as_chunks::<LANES>().0)
            .enumerate()
        {
            let mut alphas = [alpha; LANES];
            if let Some((factors, _)) = factors {
                let own = &factors[i * LANES..][..LANES];
                alphas.iter_mut().zip(own).for_each(|(a, f)| *a *= f);
            }
            blend_lanes(below, own, alphas, mode == BlendMode::Color);
        }
        (below, points, factor) = (tail, rest, factors.map(|f| f.1));
    }
    let run = MultipliedRun {
        below,
        points,
        factor,
        alpha,
    };
    blend_in_mode(run, mode);
}

/// Points that [`blend_lanes`] does at once.
const LANES: usize = 8;

/// The mode Color, or else Luminosity, for some points whose colours are multiplied by their alpha.
/// It is the same that [`blend_in_mode`] does, one component after another.
#[inline]
fn blend_lanes(
    below: &mut [[f32; 4]; LANES],
    points: &[[f32; 4]; LANES],
    alpha: [f32; LANES],
    is_color: bool,
) {
    type Lanes = [f32; LANES];
    let mut b = [[0.0f32; LANES]; 4];
    let mut s = [[0.0f32; LANES]; 4];
    for i in 0..LANES {
        for c in 0..4 {
            b[c][i] = below[i][c];
            s[c][i] = points[i][c] * alpha[i];
        }
    }
    // Who the colour comes from, and who gives the luminosity.
    let (from, light) = if is_color { (&s, &b) } else { (&b, &s) };
    let lum = |c: &[Lanes; 4], i: usize| 0.3 * c[0][i] + 0.59 * c[1][i] + 0.11 * c[2][i];
    let (mut l, mut low, mut high) = ([0.0f32; LANES], [0.0f32; LANES], [0.0f32; LANES]);
    let mut mixed = [[0.0f32; LANES]; 3];
    for i in 0..LANES {
        l[i] = lum(light, i) * from[3][i];
        let d = l[i] - lum(from, i) * light[3][i];
        for c in 0..3 {
            mixed[c][i] = from[c][i] * light[3][i] + d;
        }
    }
    for i in 0..LANES {
        low[i] = mixed[0][i].min(mixed[1][i]).min(mixed[2][i]);
    }
    let mut by = [1.0f32; LANES];
    for i in 0..LANES {
        let applies = (low[i] < 0.0) & (l[i] > low[i]);
        by[i] = if applies { l[i] } else { 1.0 } / if applies { l[i] - low[i] } else { 1.0 };
    }
    for mixed in &mut mixed {
        for i in 0..LANES {
            mixed[i] = l[i] + (mixed[i] - l[i]) * by[i];
        }
    }
    for i in 0..LANES {
        high[i] = mixed[0][i].max(mixed[1][i]).max(mixed[2][i]);
    }
    for i in 0..LANES {
        let both = b[3][i] * s[3][i];
        let applies = (high[i] > both) & (high[i] > l[i]);
        by[i] =
            if applies { both - l[i] } else { 1.0 } / if applies { high[i] - l[i] } else { 1.0 };
    }
    let mut out = [[0.0f32; LANES]; 4];
    for c in 0..3 {
        for i in 0..LANES {
            let both = b[3][i] * s[3][i];
            let blended = (l[i] + (mixed[c][i] - l[i]) * by[i]).max(0.0).min(both);
            out[c][i] = b[c][i] * (1.0 - s[3][i]) + s[c][i] * (1.0 - b[3][i]) + blended;
        }
    }
    for i in 0..LANES {
        out[3][i] = b[3][i] + s[3][i] * (1.0 - b[3][i]);
    }
    for (i, px) in below.iter_mut().enumerate() {
        *px = [out[0][i], out[1][i], out[2][i], out[3][i]];
    }
}

/// Points to be composited over others.
trait Run {
    /// Composites them with a function that takes the backdrop, the source and the product of their
    /// alphas.
    fn blend(self, function: impl Fn([f32; 4], [f32; 4], f32) -> [f32; 3]);
}

#[inline(always)]
fn blend_in_mode(run: impl Run, mode: BlendMode) {
    // The functions of Tables 136 and 137 take here colours times their alpha, and give the result
    // times both alphas, `both`. That way there is nothing to divide.
    let lum = |c: [f32; 4]| 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
    let set_lum = |c: [f32; 4], l: f32, both: f32| {
        let d = l - lum(c);
        let c = [c[0] + d, c[1] + d, c[2] + d];
        // Without branches, so that several points can be done at once.
        let ratio = |applies: bool, a: f32, b: f32| {
            let (a, b) = if applies { (a, b) } else { (1.0, 1.0) };
            a / b
        };
        let low = c[0].min(c[1]).min(c[2]);
        let by = ratio(low < 0.0 && l > low, l, l - low);
        let c = c.map(|c| l + (c - l) * by);
        let high = c[0].max(c[1]).max(c[2]);
        let by = ratio(high > both && high > l, both - l, high - l);
        c.map(|c| (l + (c - l) * by).max(0.0).min(both))
    };
    let times = |c: [f32; 4], by: f32| c.map(|c| c * by);
    match mode {
        BlendMode::Normal => run.blend(|b, s, _| [s[0] * b[3], s[1] * b[3], s[2] * b[3]]),
        BlendMode::Multiply => run.blend(|b, s, _| [b[0] * s[0], b[1] * s[1], b[2] * s[2]]),
        BlendMode::Screen => {
            run.blend(|b, s, _| [0, 1, 2].map(|i| b[i] * s[3] + s[i] * b[3] - b[i] * s[i]))
        }
        BlendMode::Difference => {
            run.blend(|b, s, _| [0, 1, 2].map(|i| (b[i] * s[3] - s[i] * b[3]).abs()))
        }
        BlendMode::Color => run.blend(|b, s, both| set_lum(times(s, b[3]), lum(b) * s[3], both)),
        BlendMode::Luminosity => {
            run.blend(|b, s, both| set_lum(times(b, s[3]), lum(s) * b[3], both))
        }
        _ => run.blend(|b, s, both| {
            if both <= 0.0 {
                return [0.0; 3];
            }
            let color = |c: [f32; 4]| [0, 1, 2].map(|i| f64::from((c[i] / c[3]).min(1.0)));
            blend_rgb(color(b), color(s), mode).map(|c| c as f32 * both)
        }),
    }
}

/// What [`blend_points`] works on.
struct PointRun<'a> {
    colors: &'a mut [f32],
    points: &'a [[f32; 4]],
    factor: Option<&'a [f32]>,
    alpha: f32,
}

/// Result of a blend function added to what is left of the backdrop and the source.
#[inline(always)]
fn add_blended(b: [f32; 4], s: [f32; 4], [x, y, z]: [f32; 3]) -> [f32; 4] {
    let blended = [x, y, z, b[3] * s[3]];
    [0, 1, 2, 3].map(|i| b[i] * (1.0 - s[3]) + s[i] * (1.0 - b[3]) + blended[i])
}

impl Run for PointRun<'_> {
    #[inline(always)]
    fn blend(self, function: impl Fn([f32; 4], [f32; 4], f32) -> [f32; 3]) {
        let pixels = self.colors.chunks_exact_mut(4).zip(self.points);
        for (i, (px, point)) in pixels.enumerate() {
            let s = point.map(|c| c * self.factor.map_or(self.alpha, |f| f[i] * self.alpha));
            if s[3] <= 0.0 {
                continue;
            }
            let b = [px[0] * px[3], px[1] * px[3], px[2] * px[3], px[3]];
            let sum = if b[3] <= 0.0 {
                s
            } else {
                add_blended(b, s, function(b, s, b[3] * s[3]))
            };
            let over = 1.0 / sum[3];
            let color = |c: f32| (c * over).min(1.0);
            let alpha = sum[3].min(1.0);
            px.copy_from_slice(&[color(sum[0]), color(sum[1]), color(sum[2]), alpha]);
        }
    }
}

/// What [`blend_multiplied`] works on.
struct MultipliedRun<'a> {
    below: &'a mut [[f32; 4]],
    points: &'a [[f32; 4]],
    factor: Option<&'a [f32]>,
    alpha: f32,
}

impl Run for MultipliedRun<'_> {
    #[inline(always)]
    fn blend(self, function: impl Fn([f32; 4], [f32; 4], f32) -> [f32; 3]) {
        // Where either of them is transparent the general case gives the other one.
        let paint = |b: &mut [f32; 4], point: &[f32; 4], alpha: f32| {
            let s = point.map(|c| c * alpha);
            *b = add_blended(*b, s, function(*b, s, b[3] * s[3]));
        };
        let pixels = self.below.iter_mut().zip(self.points);
        match self.factor {
            Some(factor) => pixels
                .zip(factor)
                .for_each(|((b, point), f)| paint(b, point, f * self.alpha)),
            None => pixels.for_each(|(b, point)| paint(b, point, self.alpha)),
        }
    }
}

/// Row of a knockout group: each element replaces the previous ones and is composited with the
/// initial backdrop only (§11.4.6).
fn knockout_row(
    colors: &mut [f32],
    group_alpha: &mut [f32],
    shape: &[f32],
    opacity: &[f32],
    mut color_at: impl FnMut(usize) -> [f32; 3],
    backdrop: Option<&[f32]>,
    mode: BlendMode,
) {
    for (i, px) in colors.chunks_exact_mut(4).enumerate() {
        if shape[i] <= 0.0 {
            continue;
        }
        let initial = backdrop.map_or(([0.0; 3], 0.0), |b| {
            (rgb64(&b[i * 4..]), f64::from(b[i * 4 + 3]))
        });
        let previous = KnockoutState {
            rgb: rgb64(px),
            total_alpha: f64::from(px[3]),
            group_alpha: f64::from(group_alpha.get(i).copied().unwrap_or(px[3])),
        };
        let next = composite_knockout_step(
            initial,
            previous,
            color_at(i).map(f64::from),
            f64::from(shape[i]),
            f64::from(opacity[i]),
            mode,
        );
        set_rgb(px, next.rgb);
        px[3] = next.total_alpha as f32;
        if let Some(g) = group_alpha.get_mut(i) {
            *g = next.group_alpha as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PX: IRect = IRect::new(0, 0, 1, 1);

    fn with(alpha: f64, mode: BlendMode) -> Compositing<'static> {
        Compositing {
            coverage: None,
            bounds: PX,
            clip: None,
            alpha,
            soft_mask: None,
            alpha_is_shape: false,
            mode,
        }
    }

    fn paint_group(parent: &mut Layer, group: Layer, alpha: f64, mode: BlendMode) {
        let (canvas, shape) = group.finish();
        let meaning = shape
            .as_ref()
            .map_or(AlphaMeaning::Shape, AlphaMeaning::Both);
        parent.paint(Source::Raster(&canvas, meaning), &with(alpha, mode));
    }

    fn page(rgb: [f32; 3]) -> Layer {
        let mut page = Layer::isolated(PX, &Budget::default()).unwrap();
        page.paint(Source::Solid(rgb), &with(1.0, BlendMode::Normal));
        page
    }

    fn assert_px(layer: &Layer, expected: [f32; 4]) {
        let px = layer.canvas.pixel(0, 0);
        for (a, b) in px.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{px:?} != {expected:?}");
        }
    }

    const RED: [f32; 3] = [1.0, 0.0, 0.0];
    const GREEN: [f32; 3] = [0.0, 1.0, 0.0];

    fn kind(isolated: bool, knockout: bool) -> GroupKind {
        GroupKind { isolated, knockout }
    }

    #[test]
    fn isolation_decides_whether_blending_sees_the_page() {
        let budget = Budget::default();
        let gray = [0.5, 0.5, 0.5];
        for (isolated, expected) in [(true, 0.5), (false, 0.25)] {
            let mut p = page(gray);
            let mut g = p.nested(PX, kind(isolated, false), &budget).unwrap();
            g.paint(Source::Solid(gray), &with(1.0, BlendMode::Multiply));
            paint_group(&mut p, g, 1.0, BlendMode::Normal);
            assert_px(&p, [expected, expected, expected, 1.0]);
        }
    }

    #[test]
    fn non_isolated_group_of_normal_objects_equals_direct_painting() {
        let budget = Budget::default();
        let mut direct = page([0.2, 0.4, 0.6]);
        direct.paint(Source::Solid(RED), &with(0.3, BlendMode::Normal));
        direct.paint(Source::Solid(GREEN), &with(0.6, BlendMode::Screen));
        let mut p = page([0.2, 0.4, 0.6]);
        let mut g = p.nested(PX, kind(false, false), &budget).unwrap();
        g.paint(Source::Solid(RED), &with(0.3, BlendMode::Normal));
        g.paint(Source::Solid(GREEN), &with(0.6, BlendMode::Screen));
        paint_group(&mut p, g, 1.0, BlendMode::Normal);
        assert_px(&p, direct.canvas.pixel(0, 0));
    }

    #[test]
    fn knockout_keeps_only_the_last_element() {
        let budget = Budget::default();
        for isolated in [true, false] {
            let mut p = page([1.0; 3]);
            let mut g = p.nested(PX, kind(isolated, true), &budget).unwrap();
            g.paint(Source::Solid(RED), &with(0.5, BlendMode::Normal));
            g.paint(Source::Solid(GREEN), &with(0.5, BlendMode::Normal));
            paint_group(&mut p, g, 1.0, BlendMode::Normal);
            assert_px(&p, [0.5, 1.0, 0.5, 1.0]);
        }
    }

    #[test]
    fn nested_group_in_knockout_replaces_by_shape_not_by_alpha() {
        let budget = Budget::default();
        let mut p = page([1.0; 3]);
        let mut ko = p.nested(PX, kind(true, true), &budget).unwrap();
        ko.paint(Source::Solid(RED), &with(1.0, BlendMode::Normal));
        let mut inner = ko.nested(PX, kind(true, false), &budget).unwrap();
        assert!(inner.needs_shape());
        inner.paint(Source::Solid(GREEN), &with(0.25, BlendMode::Normal));
        paint_group(&mut ko, inner, 1.0, BlendMode::Normal);
        paint_group(&mut p, ko, 1.0, BlendMode::Normal);
        // The red is gone: a quarter of green over white paper.
        assert_px(&p, [0.75, 1.0, 0.75, 1.0]);
    }

    #[test]
    fn soft_mask_uses_backdrop_transfer_and_outside_value() {
        let budget = Budget::default();
        let group = Canvas {
            rect: PX,
            data: vec![0.0, 0.0, 0.0, 0.25],
        };
        let invert = nova_ps::ExponentialFunction::new((0.0, 1.0), None, vec![1.0], vec![0.0], 1.0);
        let invert = PdfFunction::Exponential(invert.unwrap());
        let white = SoftMaskKind::Luminosity { backdrop: [1.0; 3] };
        let mask = |kind, tr| SoftMaskValues::from_group(&group, kind, tr, &budget).unwrap();
        let v = mask(white, None);
        assert!((v.mask.get(0, 0) - 0.75).abs() < 1e-6 && v.outside == 1.0);
        let v = mask(white, Some(&invert));
        assert!((v.mask.get(0, 0) - 0.25).abs() < 1e-6 && v.outside.abs() < 1e-6);
        let v = mask(SoftMaskKind::Alpha, Some(&invert));
        assert!((v.mask.get(0, 0) - 0.75).abs() < 1e-6 && v.outside == 1.0);

        let mut row = [1.0f32; 4];
        multiply_soft(&mut row, &v, 0, -2);
        assert_eq!(row, [1.0, 1.0, 0.75, 1.0]);
        multiply_soft(&mut row, &v, 9, -2);
        assert_eq!(row, [1.0, 1.0, 0.75, 1.0]);
    }

    #[test]
    fn points_blend_as_rasters_do() {
        use nova_color::BlendMode::*;
        let modes = [
            Normal, Multiply, Screen, Overlay, Darken, Lighten, ColorDodge, ColorBurn, HardLight,
            SoftLight, Difference, Exclusion, Hue, Saturation, Color, Luminosity,
        ];
        let rect = IRect::new(3, 2, 19, 11);
        let mut seed = 7u64;
        let mut noise = |opaque: bool| {
            let mut canvas = Canvas::transparent(rect, 1 << 20).unwrap();
            for (i, v) in canvas.data.iter_mut().enumerate() {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *v = (seed >> 40) as f32 / (1u64 << 24) as f32;
                if i % 4 == 3 {
                    // Some of them are transparent, and some opaque.
                    *v = if opaque {
                        1.0
                    } else {
                        (*v * 1.4 - 0.2).clamp(0.0, 1.0)
                    };
                }
            }
            canvas
        };
        let budget = Budget::default();
        let mut mask = CoverageMask::filled(rect, 0.0, 1 << 20).unwrap();
        mask.alpha
            .iter_mut()
            .enumerate()
            .for_each(|(i, a)| *a = (i % 5) as f32 / 4.0);
        let from_device =
            nova_core::Matrix::new(1.0 / 16.0, 0.0, 0.0, 1.0 / 9.0, -3.0 / 16.0, -2.0 / 9.0);
        for (i, mode) in modes.into_iter().enumerate() {
            let (below, above) = (noise(i % 3 == 0), noise(false));
            let from = crate::texture::PointSource::Canvas(&above);
            let points = Source::Points(Points { from_device, from });
            let raster = Source::Raster(&above, AlphaMeaning::Shape);
            for (clip, isolated) in [(None, true), (Some(&mask), true), (Some(&mask), false)] {
                let with = Compositing {
                    bounds: rect,
                    clip,
                    ..with(0.8, mode)
                };
                let [a, b] = [points, raster].map(|source| {
                    let mut page = Layer::isolated(rect, &budget).unwrap();
                    let whole = Compositing {
                        bounds: rect,
                        ..self::with(1.0, Normal)
                    };
                    page.paint(Source::Raster(&below, AlphaMeaning::Shape), &whole);
                    let mut group = page.nested(rect, kind(isolated, false), &budget).unwrap();
                    if isolated {
                        group = page;
                    }
                    group.paint(source, &with);
                    group.finish().0.data
                });
                for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
                    // Colours matter as much as their alpha.
                    let differ = |i: usize| (a[i] * a[3] - b[i] * b[3]).abs();
                    let worst = differ(0)
                        .max(differ(1))
                        .max(differ(2))
                        .max((a[3] - b[3]).abs());
                    assert!(worst < 2e-4, "{mode:?} {isolated}: {a:?} != {b:?}");
                }
            }
        }
    }

    #[test]
    fn multiplied_colours_blend_in_the_same_way() {
        use nova_color::BlendMode::*;
        let modes = [
            Normal, Multiply, Screen, Overlay, Darken, Lighten, ColorDodge, ColorBurn, HardLight,
            SoftLight, Difference, Exclusion, Hue, Saturation, Color, Luminosity,
        ];
        let mut seed = 11u64;
        let mut noise = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let mut multiplied = || {
            // Some of them are transparent, and some opaque.
            let a = (noise() * 1.6 - 0.3).clamp(0.0, 1.0);
            [noise() * a, noise() * a, noise() * a, a]
        };
        // Not all of them fit in the lanes.
        let below: Vec<_> = (0..LANES * 40 + 3).map(|_| multiplied()).collect();
        let points: Vec<_> = below.iter().map(|_| multiplied()).collect();
        let factor: Vec<f32> = (0..below.len()).map(|i| (i % 5) as f32 / 4.0).collect();
        for mode in modes {
            for (factor, alpha) in [(None, 0.8), (None, 1.0), (Some(&factor[..]), 0.8)] {
                let mut found = below.clone();
                // Without a factor nor opacity there are other ways for some modes.
                blend_multiplied(&mut found, &points, factor, alpha, mode);
                for (found, (below, point)) in found.iter().zip(below.iter().zip(&points)) {
                    let is_opaque =
                        below[3] == 1.0 || (point[3] == 1.0 && factor.is_none() && alpha == 1.0);
                    assert!(!is_opaque || (found[3] - 1.0).abs() < 1e-6, "{mode:?}");
                }
                let mut colors = Vec::new();
                for px in &below {
                    let over = if px[3] > 0.0 { 1.0 / px[3] } else { 0.0 };
                    colors.extend([px[0] * over, px[1] * over, px[2] * over, px[3]]);
                }
                blend_points(&mut colors, &points, factor, alpha, mode);
                for (a, b) in found.iter().zip(colors.chunks_exact(4)) {
                    let b = [b[0] * b[3], b[1] * b[3], b[2] * b[3], b[3]];
                    let worst = (0..4).fold(0.0f32, |w, i| w.max((a[i] - b[i]).abs()));
                    assert!(worst < 2e-4, "{mode:?}: {a:?} != {b:?}");
                }
            }
        }
    }
}
