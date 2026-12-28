//! Axial and radial shadings (ISO 32000-1 §8.7.4.5.3 and §8.7.4.5.4) computed while they are
//! painted.
//!
//! Their colour depends on a single variable, so it is evaluated beforehand twice for each pixel
//! that the axis crosses. The colour of a pixel is interpolated linearly at its centre between the
//! two nearest values, which is much faster than evaluating the functions there.
//!
//! That assumes that the functions are smooth at the scale of half a pixel. The jump of one that is
//! not continuous becomes a ramp half a pixel long, and one that oscillates faster than the table
//! is aliased, although not in the same way as when it is evaluated at the centres.

use crate::raster::IRect;
use crate::shading::{Shading, ShadingKind, eval_shading_color, evaluation_cost, solve_radial_s};
use crate::work::WorkMeter;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point};
use nova_ps::PdfFunction;
use std::sync::{Arc, Mutex, PoisonError};

/// Intervals of the longest table, and of the shortest one.
const MAX_STEPS: f64 = 32768.0;
const MIN_STEPS: usize = 16;
/// Tables kept with a shading, one for each size.
const MAX_RAMPS: usize = 4;

/// Colours along the axis at regular intervals, from start to end. Their alpha is 1.
type Ramp = Vec<[f32; 4]>;

/// Tables of colours that a shading has needed.
#[derive(Debug, Default)]
pub(crate) struct Ramps(Mutex<Vec<Arc<Ramp>>>);

impl Clone for Ramps {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Where the parameter of a point comes from. It goes from 0 to 1 along the axis.
#[derive(Clone, Copy)]
enum Axis {
    /// Linear function of the position in device space.
    Linear { x: f64, y: f64, start: f64 },
    /// Circles in shading space, with the coefficients that the quadratic equation needs.
    Circles {
        from_device: Matrix,
        x0: f64,
        y0: f64,
        r0: f64,
        dx: f64,
        dy: f64,
        dr: f64,
    },
}

/// Axial or radial shading placed on the device.
pub(crate) struct Gradient {
    pub(crate) rect: IRect,
    axis: Axis,
    extend: [bool; 2],
    ramp: Arc<Ramp>,
    background: Option<[f32; 3]>,
    /// Whether it paints every pixel.
    pub(crate) is_opaque: bool,
}

impl Gradient {
    /// `None` when there are not enough pixels for the table to be worth it, when it would be too
    /// long, and for the rest of the shadings. `/BBox` is not taken into account.
    pub(crate) fn new(
        shading: &Shading,
        ctm: Matrix,
        rect: IRect,
        with_background: bool,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<Option<Self>> {
        let Some(m) = ctm.invert() else {
            return Ok(None);
        };
        let (axis, domain, extend, functions, length) = match &shading.kind {
            ShadingKind::Axial {
                coords: [x0, y0, x1, y1],
                domain,
                extend,
                functions,
            } => {
                let (dx, dy) = (x1 - x0, y1 - y0);
                let length = dx * dx + dy * dy;
                if !length.is_finite() || length <= 1e-30 {
                    return Ok(None);
                }
                let axis = Axis::Linear {
                    x: (m.a * dx + m.b * dy) / length,
                    y: (m.c * dx + m.d * dy) / length,
                    start: ((m.e - x0) * dx + (m.f - y0) * dy) / length,
                };
                (axis, domain, *extend, functions, length.sqrt())
            }
            ShadingKind::Radial {
                coords: [x0, y0, r0, x1, y1, r1],
                domain,
                extend,
                functions,
            } => {
                let (dx, dy, dr) = (x1 - x0, y1 - y0, r1 - r0);
                let axis = Axis::Circles {
                    from_device: m,
                    x0: *x0,
                    y0: *y0,
                    r0: *r0,
                    dx,
                    dy,
                    dr,
                };
                // Where the circles are furthest apart.
                (axis, domain, *extend, functions, dx.hypot(dy) + dr.abs())
            }
            _ => return Ok(None),
        };
        let scale = ctm.a.hypot(ctm.b).max(ctm.c.hypot(ctm.d));
        let steps = 2.0 * length * scale;
        if functions.is_empty() || !(0.0..=MAX_STEPS).contains(&steps) {
            return Ok(None);
        }
        let steps = (steps.ceil() as usize).next_power_of_two().max(MIN_STEPS);
        if steps > rect.area() {
            return Ok(None);
        }
        // The work does not depend on what is known.
        work.charge((steps as u64 + 1).saturating_mul(evaluation_cost(functions)))?;
        let ramp = match shading.ramp(*domain, functions, steps, budget) {
            Ok(ramp) => ramp,
            Err(e @ NovaError::LimitExceeded(_)) => return Err(e),
            // It may only fail where nothing is seen.
            Err(_) => return Ok(None),
        };
        let background = match &shading.background {
            Some(color) if with_background => {
                let rgb = shading.color_space.to_rgb(color, budget)?;
                Some(rgb.map(|c| c as f32))
            }
            _ => None,
        };
        let is_opaque =
            background.is_some() || extend == [true; 2] && matches!(axis, Axis::Linear { .. });
        Ok(Some(Self {
            rect,
            axis,
            extend,
            ramp,
            background,
            is_opaque,
        }))
    }

    /// Whether all the rows are the same.
    fn is_level(&self) -> bool {
        matches!(self.axis, Axis::Linear { y, .. } if y == 0.0)
    }

    /// Colours of the pixels of `area`: RGBA with straight alpha.
    pub(crate) fn render(&self, area: IRect, out: &mut [f32]) {
        let outside = match self.background {
            Some([r, g, b]) => [r, g, b, 1.0],
            None => [0.0; 4],
        };
        let steps = self.ramp.len() - 1;
        // `at` counts steps from the start of the axis.
        let color = |at: f64| {
            let at = at as f32;
            let i = (at as usize).min(steps - 1);
            let (a, b, t) = (&self.ramp[i], &self.ramp[i + 1], at - i as f32);
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
                a[3] + (b[3] - a[3]) * t,
            ]
        };
        let steps = steps as f64;
        let rows = out.chunks_exact_mut(area.width().max(1) * 4);
        for (y, row) in (area.y0..area.y1).zip(rows) {
            let y = f64::from(y) + 0.5;
            let pixels = (area.x0..area.x1).zip(row.chunks_exact_mut(4));
            match self.axis {
                Axis::Linear { x, y: down, start } => {
                    let start = (start + y * down + 0.5 * x) * steps;
                    let step = x * steps;
                    let [before, after] = self.extend;
                    let at = |column: i32| start + f64::from(column) * step;
                    let color = |at: f64| match (at >= 0.0 || before) && (at <= steps || after) {
                        true => color(at.clamp(0.0, steps)),
                        false => outside,
                    };
                    if step == 0.0 {
                        let color = color(start);
                        pixels.for_each(|(_, px)| px.copy_from_slice(&color));
                        continue;
                    }
                    for (column, px) in pixels {
                        px.copy_from_slice(&color(at(column)));
                    }
                }
                Axis::Circles {
                    from_device,
                    x0,
                    y0,
                    r0,
                    dx,
                    dy,
                    dr,
                } => {
                    let a = dx * dx + dy * dy - dr * dr;
                    let scale = dx * dx + dy * dy + dr * dr;
                    for (column, px) in pixels {
                        let p = Point::new(f64::from(column) + 0.5, y);
                        let p = from_device.transform_point(p);
                        let (x, y) = (p.x - x0, p.y - y0);
                        let b = -2.0 * (x * dx + y * dy + r0 * dr);
                        let c = x * x + y * y - r0 * r0;
                        let s = solve_radial_s([a, b, c], scale, r0, dr, self.extend);
                        let found = s.map_or(outside, |s| color(s.clamp(0.0, 1.0) * steps));
                        px.copy_from_slice(&found);
                    }
                }
            }
        }
    }
}

/// Pixels of a gradient in part of a row, computed as they are needed.
#[derive(Default)]
pub(crate) struct Shade {
    pixels: Vec<f32>,
    y: i32,
    x0: i32,
    x1: i32,
}

impl Shade {
    /// Pixels computed at once, at least.
    const PIECE: i32 = 64;

    /// Gets ready for another gradient.
    pub(crate) fn clear(&mut self) {
        (self.x0, self.x1) = (0, 0);
    }

    /// Pixels `x0..x1` of row `y` of `gradient`, all of them inside.
    pub(crate) fn row(&mut self, gradient: &Gradient, y: i32, x0: i32, x1: i32) -> &[f32] {
        let is_row = self.x0 < self.x1 && (y == self.y || gradient.is_level());
        if !is_row || x0 < self.x0 || x1 > self.x1 {
            let (mut from, mut to) = (x0, x1.max(x0 + Self::PIECE).min(gradient.rect.x1));
            if is_row && gradient.is_level() {
                (from, to) = (from.min(self.x0), to.max(self.x1));
            }
            self.pixels.resize((to - from) as usize * 4, 0.0);
            gradient.render(IRect::new(from, y, to, y + 1), &mut self.pixels);
            (self.y, self.x0, self.x1) = (y, from, to);
        }
        &self.pixels[(x0 - self.x0) as usize * 4..(x1 - self.x0) as usize * 4]
    }
}

impl Shading {
    /// Colours at `steps` intervals of the domain.
    fn ramp(
        &self,
        [t0, t1]: [f64; 2],
        functions: &[Arc<PdfFunction>],
        steps: usize,
        budget: &Budget,
    ) -> NovaResult<Arc<Ramp>> {
        let mut known = self.ramps.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(ramp) = known.iter().find(|ramp| ramp.len() == steps + 1) {
            return Ok(Arc::clone(ramp));
        }
        let mut comps = Vec::new();
        let colors = (0..=steps).map(|i| {
            let t = [t0 + (t1 - t0) * (i as f64 / steps as f64)];
            let rgb = eval_shading_color(&self.color_space, functions, &t, budget, &mut comps)?;
            let [r, g, b] = rgb.map(|c| c as f32);
            Ok([r, g, b, 1.0])
        });
        let ramp = Arc::new(colors.collect::<NovaResult<Ramp>>()?);
        if known.len() >= MAX_RAMPS {
            known.remove(0);
        }
        known.push(Arc::clone(&ramp));
        Ok(ramp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shading::render_shading;
    use nova_color::ColorSpace;
    use nova_core::Rect;
    use nova_ps::PostScriptFunction;

    const REGION: IRect = IRect::new(-20, 5, 140, 95);

    fn shading(kind: ShadingKind) -> Shading {
        Shading {
            color_space: ColorSpace::DeviceRGB,
            background: Some(vec![0.25, 0.5, 0.75]),
            bbox: None::<Rect>,
            kind,
            ramps: Ramps::default(),
        }
    }

    fn functions() -> Vec<Arc<PdfFunction>> {
        let code = b"{ dup dup mul exch 1 exch sub dup 0.5 gt { 0.9 } { 0.1 } ifelse }";
        let f = PostScriptFunction::parse(vec![(0.0, 2.0)], vec![(0.0, 1.0); 3], code).unwrap();
        vec![Arc::new(PdfFunction::PostScript(f))]
    }

    #[test]
    fn tables_give_the_same_colours_as_the_functions() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let ctm = Matrix::new(1.1, 0.3, -0.2, 0.9, 3.0, -4.0);
        for extend in [[true; 2], [true, false], [false; 2]] {
            let domain = [0.1, 1.0];
            let kinds = [
                ShadingKind::Axial {
                    coords: [20.0, 30.0, 90.0, 55.0],
                    domain,
                    extend,
                    functions: functions(),
                },
                ShadingKind::Radial {
                    coords: [50.0, 50.0, 5.0, 60.0, 52.0, 40.0],
                    domain,
                    extend,
                    functions: functions(),
                },
                ShadingKind::Radial {
                    coords: [30.0, 50.0, 5.0, 90.0, 52.0, 12.0],
                    domain,
                    extend,
                    functions: functions(),
                },
            ];
            for (kind, background) in kinds
                .into_iter()
                .flat_map(|k| [(k.clone(), false), (k, true)])
            {
                let shading = shading(kind);
                let exact =
                    render_shading(&shading, ctm, REGION, &[], background, &budget, &work).unwrap();
                let gradient = Gradient::new(&shading, ctm, REGION, background, &budget, &work);
                let gradient = gradient.unwrap().unwrap();
                let mut found = vec![0.0; REGION.area() * 4];
                gradient.render(REGION, &mut found);
                let mut shade = Shade::default();
                for y in REGION.y0..REGION.y1 {
                    // In pieces that are not always in order.
                    for (x0, x1) in [(-20, -3), (30, 140), (0, 7), (5, 90)] {
                        let row = (y - REGION.y0) as usize * REGION.width();
                        let at = |x: i32| (row + (x - REGION.x0) as usize) * 4;
                        assert_eq!(shade.row(&gradient, y, x0, x1), &found[at(x0)..at(x1)]);
                    }
                }
                let mut far = 0;
                for (a, b) in found.chunks_exact(4).zip(exact.data.chunks_exact(4)) {
                    assert_eq!(a[3], b[3]);
                    assert!(!gradient.is_opaque || a[3] == 1.0);
                    let same = a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.02);
                    far += usize::from(!same && b[3] > 0.0);
                }
                // Only the pixels where the colour jumps may differ.
                assert!(far <= 150, "{far} pixels differ");
            }
        }
    }

    #[test]
    fn tables_are_only_for_large_areas_and_axes_of_some_size() {
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let shading = shading(ShadingKind::Axial {
            coords: [0.0, 0.0, 1.0, 0.0],
            domain: [0.0, 1.0],
            extend: [true; 2],
            functions: functions(),
        });
        let is_some = |scale: f64, rect| {
            let ctm = Matrix::new(scale, 0.0, 0.0, scale, 0.0, 0.0);
            let gradient = Gradient::new(&shading, ctm, rect, false, &budget, &work);
            gradient.unwrap().is_some()
        };
        assert!(is_some(100.0, REGION));
        assert!(!is_some(100.0, IRect::new(0, 0, 10, 10)));
        assert!(!is_some(1e6, REGION));
        assert!(!is_some(f64::NAN, REGION));
        // The same tables are used again.
        assert!(is_some(100.0, REGION));
        assert_eq!(shading.ramps.0.lock().unwrap().len(), 1);
    }
}
