//! PDF Shadings (ISO 32000-1 §8.7.4.5):
//! - Type 1: Function-based shading
//! - Type 2: Axial (linear) shading
//! - Type 3: Radial shading
//! - Type 4: Free-form Gouraud-shaded triangle mesh
//! - Type 5: Lattice-form Gouraud-shaded triangle mesh, which only keeps two rows of vertices
//! - Type 6: Coons patch mesh
//! - Type 7: Tensor-product patch mesh

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use nova_color::space::ColorSpace;
use nova_core::path::{FillRule, Path};
use nova_core::pool::default_threads;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_ps::{PdfFunction, PostScriptFunction, PsInstr, PsOp};

use crate::gradient::Ramps;
use crate::pool::{par_jobs, take, try_par_jobs};
use crate::raster::{Canvas, CoverageMask, IRect, Winding, rasterize_mask, threads_for};
use crate::texture::size_on_device;
use crate::work::WorkMeter;

/// Complete shading definition ready for evaluation.
#[derive(Debug, Clone)]
pub struct Shading {
    pub color_space: ColorSpace,
    pub background: Option<Vec<f64>>,
    pub bbox: Option<Rect>,
    pub kind: ShadingKind,
    pub(crate) ramps: Ramps,
}

#[derive(Debug, Clone)]
pub enum ShadingKind {
    FunctionBased {
        domain: [f64; 4], // [xmin, xmax, ymin, ymax]
        matrix: Matrix,   // domain -> target shading space
        functions: Vec<Arc<PdfFunction>>,
    },
    Axial {
        coords: [f64; 4], // [x0, y0, x1, y1]
        domain: [f64; 2], // [t0, t1]
        extend: [bool; 2],
        functions: Vec<Arc<PdfFunction>>,
    },
    Radial {
        coords: [f64; 6], // [x0, y0, r0, x1, y1, r1]
        domain: [f64; 2], // [t0, t1]
        extend: [bool; 2],
        functions: Vec<Arc<PdfFunction>>,
    },
    FreeFormGouraud {
        bits_per_coordinate: u8,
        bits_per_component: u8,
        bits_per_flag: u8,
        decode: Vec<f64>,
        functions: Vec<Arc<PdfFunction>>,
        data: Vec<u8>,
    },
    LatticeGouraud {
        bits_per_coordinate: u8,
        bits_per_component: u8,
        vertices_per_row: u32,
        decode: Vec<f64>,
        functions: Vec<Arc<PdfFunction>>,
        data: Vec<u8>,
    },
    CoonsPatch {
        bits_per_coordinate: u8,
        bits_per_component: u8,
        bits_per_flag: u8,
        decode: Vec<f64>,
        functions: Vec<Arc<PdfFunction>>,
        data: Vec<u8>,
    },
    TensorPatch {
        bits_per_coordinate: u8,
        bits_per_component: u8,
        bits_per_flag: u8,
        decode: Vec<f64>,
        functions: Vec<Arc<PdfFunction>>,
        data: Vec<u8>,
    },
}

/// Work units of evaluating some functions once, an upper bound.
pub(crate) fn evaluation_cost(functions: &[Arc<PdfFunction>]) -> u64 {
    /// Operations of a compiled program that take the time of one unit. They work on eight pixels
    /// at once and, unlike most other work, always on every core.
    const COMPILED_SPEED: u64 = 32;
    /// Instructions of the longest path. Compiling a program leaves neither constants nor moves of
    /// the stack to run.
    fn longest_run(program: &[PsInstr], compiled: bool) -> u64 {
        program
            .iter()
            .map(|instruction| match instruction {
                PsInstr::If(then) => 1 + longest_run(then, compiled),
                PsInstr::IfElse {
                    then_branch,
                    else_branch,
                } => 1 + longest_run(then_branch, compiled).max(longest_run(else_branch, compiled)),
                PsInstr::PushInt(_)
                | PsInstr::PushReal(_)
                | PsInstr::PushBool(_)
                | PsInstr::Op(
                    PsOp::Copy | PsOp::Dup | PsOp::Exch | PsOp::Index | PsOp::Pop | PsOp::Roll,
                ) => u64::from(!compiled),
                PsInstr::Op(_) => 1,
            })
            .sum()
    }
    /// `known` holds the functions already visited: a file can share them at every level.
    fn cost(f: &Arc<PdfFunction>, known: &mut HashMap<*const PdfFunction, u64>) -> u64 {
        if let Some(cost) = known.get(&Arc::as_ptr(f)) {
            return *cost;
        }
        let units = match &**f {
            PdfFunction::PostScript(f) => {
                let compiled = f.compile_stats().is_compiled;
                let speed = if compiled { COMPILED_SPEED } else { 1 };
                8 + longest_run(&f.program.body, compiled) / speed
            }
            PdfFunction::Stitching(f) => {
                // Only one of the functions is evaluated.
                8 + f
                    .functions
                    .iter()
                    .map(|f| cost(f, known))
                    .max()
                    .unwrap_or(0)
            }
            PdfFunction::Sampled(f) => 8 << f.num_inputs().min(16),
            PdfFunction::Exponential(_) => 8,
        };
        known.insert(Arc::as_ptr(f), units);
        units
    }
    let mut known = HashMap::new();
    let costs = functions.iter().map(|f| cost(f, &mut known));
    costs.fold(4, u64::saturating_add)
}

/// Evaluates PDF shading function(s) (single multi-output or array of 1-output functions)
/// and converts the resulting color components to sRGB `[0, 1]^3`.
pub(crate) fn eval_shading_color(
    color_space: &ColorSpace,
    functions: &[Arc<PdfFunction>],
    inputs: &[f64],
    budget: &Budget,
    comps: &mut Vec<f64>,
) -> NovaResult<[f64; 3]> {
    comps.clear();
    if functions.len() == 1 {
        let n_out = functions[0].num_outputs();
        comps.resize(n_out, 0.0);
        functions[0].eval(inputs, comps, budget)?;
    } else {
        for f in functions {
            let mut single = [0.0f64; 1];
            f.eval(inputs, &mut single, budget)?;
            comps.push(single[0]);
        }
    }
    color_space.to_rgb(comps, budget)
}

/// Colours of a shading over the pixels of `region`, transparent where it paints nothing.
///
/// `ctm` maps shading space to device space. `/BBox` limits the shading itself. `/Background` is
/// painted below it over the whole region, only when `with_background` is set: shading patterns
/// use it and the `sh` operator does not (ISO 32000-1 §8.7.4.3, Table 78).
///
/// `through` holds masks the result will be painted through, each covering `region`. Functions are
/// not evaluated at the pixels they hide.
pub(crate) fn render_shading(
    shading: &Shading,
    ctm: Matrix,
    region: IRect,
    through: &[&CoverageMask],
    with_background: bool,
    budget: &Budget,
    work: &WorkMeter,
) -> NovaResult<Canvas> {
    work.charge(region.area() as u64 * 4)?;
    let mut canvas = Canvas::transparent(region, budget.max_memory_bytes)?;
    if region.is_empty() {
        return Ok(canvas);
    }
    paint_shading(shading, ctm, &mut canvas, through, budget, work)?;

    if let Some(bbox) = shading.bbox {
        let mut path = Path::new();
        path.push_rect(bbox.x0, bbox.y0, bbox.width(), bbox.height());
        let mask = rasterize_mask(
            &path.transform(ctm),
            &[Point::new(0.0, 0.0)],
            Winding::Fill(FillRule::NonZero),
            region,
            budget,
        )?;
        let width = region.width();
        for (i, px) in canvas.data.chunks_exact_mut(4).enumerate() {
            let (x, y) = ((i % width) as i32, (i / width) as i32);
            px[3] *= mask.get(region.x0 + x, region.y0 + y);
        }
    }
    if let (true, Some(background)) = (with_background, &shading.background) {
        let rgb = shading.color_space.to_rgb(background, budget)?;
        for px in canvas.data.chunks_exact_mut(4) {
            let a = px[3];
            for (c, b) in px[..3].iter_mut().zip(rgb) {
                *c = *c * a + b as f32 * (1.0 - a);
            }
            px[3] = 1.0;
        }
    }
    Ok(canvas)
}

fn paint_shading(
    shading: &Shading,
    ctm: Matrix,
    canvas: &mut Canvas,
    through: &[&CoverageMask],
    budget: &Budget,
    work: &WorkMeter,
) -> NovaResult<()> {
    let Some(inv_ctm) = ctm.invert() else {
        return Ok(());
    };

    match &shading.kind {
        ShadingKind::FunctionBased {
            domain,
            matrix,
            functions,
        } => {
            if functions.is_empty() {
                return Ok(());
            }
            let Some(from_device) = FromDevice::new(*matrix, ctm) else {
                return Ok(());
            };
            let to_domain = |p: Point| {
                let p = from_device.apply(p);
                let inside = (domain[0]..=domain[1]).contains(&p.x)
                    && (domain[2]..=domain[3]).contains(&p.y);
                inside.then_some([p.x, p.y])
            };
            let space = &shading.color_space;
            let mut pixels = Pixels::new(canvas, through, functions, work)?;
            let to_device = matrix.concat(ctm);
            let size = size_on_device(to_device, (domain[1] - domain[0], domain[3] - domain[2]));
            let grid = pixels.sample_grid(size, work)?;
            if let Some(programs) = Programs::new(functions) {
                pixels.paint(
                    || (BatchBuffers::default(), Samples::default()),
                    |(buffers, samples), points, colors| {
                        samples.average(grid, to_domain, points, colors, |points, colors| {
                            programs.colors(points, to_domain, space, budget, buffers, colors)
                        })
                    },
                )?;
            } else {
                pixels.paint(
                    || (Vec::new(), Samples::default()),
                    |(comps, samples), points, colors| {
                        samples.average(grid, to_domain, points, colors, |points, colors| {
                            for (p, color) in points.iter().zip(colors) {
                                if let Some(at) = to_domain(*p) {
                                    let rgb =
                                        eval_shading_color(space, functions, &at, budget, comps)?;
                                    *color = Some(rgb);
                                }
                            }
                            Ok(())
                        })
                    },
                )?;
            }
        }
        ShadingKind::Axial {
            coords,
            domain,
            extend,
            functions,
        } => {
            if functions.is_empty() {
                return Ok(());
            }
            let [x0, y0, x1, y1] = *coords;
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len2 = dx * dx + dy * dy;
            if !len2.is_finite() || len2 <= 1e-30 {
                return Ok(());
            }
            let [t0, t1] = *domain;
            let parameter = |p: Point| {
                let sp = inv_ctm.transform_point(p);
                let s = ((sp.x - x0) * dx + (sp.y - y0) * dy) / len2;
                let s_clamped = if s < 0.0 {
                    extend[0].then_some(0.0)?
                } else if s > 1.0 {
                    extend[1].then_some(1.0)?
                } else {
                    s
                };
                Some(t0 + s_clamped * (t1 - t0))
            };
            let pixels = Pixels::new(canvas, through, functions, work)?;
            pixels.paint_along(&shading.color_space, functions, budget, parameter)?;
        }
        ShadingKind::Radial {
            coords,
            domain,
            extend,
            functions,
        } => {
            if functions.is_empty() {
                return Ok(());
            }
            let [x0, y0, r0, x1, y1, r1] = *coords;
            let dx = x1 - x0;
            let dy = y1 - y0;
            let dr = r1 - r0;
            let a = dx * dx + dy * dy - dr * dr;
            let scale = dx * dx + dy * dy + dr * dr;
            let [t0, t1] = *domain;
            let parameter = |p: Point| {
                let sp = inv_ctm.transform_point(p);
                let px0 = sp.x - x0;
                let py0 = sp.y - y0;
                let b = -2.0 * (px0 * dx + py0 * dy + r0 * dr);
                let c = px0 * px0 + py0 * py0 - r0 * r0;
                let s = solve_radial_s([a, b, c], scale, r0, dr, *extend)?;
                Some(t0 + s.clamp(0.0, 1.0) * (t1 - t0))
            };
            let pixels = Pixels::new(canvas, through, functions, work)?;
            pixels.paint_along(&shading.color_space, functions, budget, parameter)?;
        }
        ShadingKind::FreeFormGouraud {
            bits_per_coordinate,
            bits_per_component,
            bits_per_flag,
            decode,
            functions,
            data,
        } => {
            render_freeform_gouraud(
                shading,
                ctm,
                *bits_per_coordinate,
                *bits_per_component,
                *bits_per_flag,
                decode,
                functions,
                data,
                canvas,
                budget,
                work,
            )?;
        }
        ShadingKind::LatticeGouraud {
            bits_per_coordinate,
            bits_per_component,
            vertices_per_row,
            decode,
            functions,
            data,
        } => {
            render_lattice_gouraud(
                shading,
                ctm,
                *bits_per_coordinate,
                *bits_per_component,
                *vertices_per_row,
                decode,
                functions,
                data,
                canvas,
                budget,
                work,
            )?;
        }
        ShadingKind::CoonsPatch {
            bits_per_coordinate,
            bits_per_component,
            bits_per_flag,
            decode,
            functions,
            data,
        } => {
            render_patch_mesh(
                shading,
                ctm,
                false,
                *bits_per_coordinate,
                *bits_per_component,
                *bits_per_flag,
                decode,
                functions,
                data,
                canvas,
                budget,
                work,
            )?;
        }
        ShadingKind::TensorPatch {
            bits_per_coordinate,
            bits_per_component,
            bits_per_flag,
            decode,
            functions,
            data,
        } => {
            render_patch_mesh(
                shading,
                ctm,
                true,
                *bits_per_coordinate,
                *bits_per_component,
                *bits_per_flag,
                decode,
                functions,
                data,
                canvas,
                budget,
                work,
            )?;
        }
    }

    Ok(())
}

/// Recovers an exact integer ratio `(num, den)` for `|scale| = den / num` when `offset` is the
/// forward-scaled image `±num * scale` of an exact integer span `num` (for example, an integer
/// page dimension mapped to an integer pixel count).
///
/// Both `num` and `den` are capped at `2^24` so `coord * num` is exact in IEEE-754 `f64` for
/// every pixel coordinate, yielding a single rounding `(coord * num) / den` instead of
/// compounding the rounding of `scale` and `1.0 / scale`.
fn exact_scale_ratio(scale: f64, offset: f64) -> Option<(f64, f64)> {
    const MAX_EXACT: f64 = 16_777_216.0;
    if offset == 0.0 || !offset.is_finite() || !scale.is_finite() || scale == 0.0 {
        return None;
    }
    let abs_scale = scale.abs();
    let abs_offset = offset.abs();
    let den = abs_offset.round();
    let num = (abs_offset / abs_scale).round();
    if den >= 1.0
        && num >= 1.0
        && den <= MAX_EXACT
        && num <= MAX_EXACT
        && (den / num) == abs_scale
        && (num * abs_scale) == abs_offset
    {
        Some((num, den))
    } else {
        None
    }
}

/// Inverse of a 2D affine matrix, avoiding double rounding when an axis-aligned or axis-swapped
/// transform has an exact rational scale ratio `den / num`.
#[derive(Debug, Clone, Copy)]
enum ToShading {
    /// Axis-aligned with exact rational scale `|a| = dx / |nx|`, `|d| = dy / |ny|`.
    AlignedExact {
        nx: f64,
        dx: f64,
        ny: f64,
        dy: f64,
        tx: f64,
        ty: f64,
    },
    /// Axis-swapped with exact rational scale `|b| = db / |nb|`, `|c| = dc / |nc|`.
    SwappedExact {
        nb: f64,
        db: f64,
        nc: f64,
        dc: f64,
        tx: f64,
        ty: f64,
    },
    /// General invertible matrix.
    General(Matrix),
}

impl ToShading {
    fn new(m: Matrix) -> Option<Self> {
        let inverse = precise_inverse(m)?;
        let exact_axis = |scale: f64, offset: f64, other_scale: f64, other_offset: f64| {
            if let Some((num, den)) = exact_scale_ratio(scale, offset) {
                Some((num, den, num.copysign(-offset / scale)))
            } else if scale.abs() == other_scale.abs() {
                exact_scale_ratio(other_scale, other_offset)
                    .map(|(num, den)| (num, den, -offset / scale))
            } else {
                None
            }
        };
        if m.b == 0.0 && m.c == 0.0 {
            if let (Some((nx, dx, tx)), Some((ny, dy, ty))) = (
                exact_axis(m.a, m.e, m.d, m.f),
                exact_axis(m.d, m.f, m.a, m.e),
            ) {
                return Some(Self::AlignedExact {
                    nx: nx.copysign(m.a),
                    dx,
                    ny: ny.copysign(m.d),
                    dy,
                    tx,
                    ty,
                });
            }
        } else if m.a == 0.0
            && m.d == 0.0
            && let (Some((nb, db, tx)), Some((nc, dc, ty))) = (
                exact_axis(m.b, m.f, m.c, m.e),
                exact_axis(m.c, m.e, m.b, m.f),
            )
        {
            return Some(Self::SwappedExact {
                nb: nb.copysign(m.b),
                db,
                nc: nc.copysign(m.c),
                dc,
                tx,
                ty,
            });
        }
        Some(Self::General(inverse))
    }

    #[inline(always)]
    fn apply(&self, p: Point) -> Point {
        match *self {
            Self::AlignedExact {
                nx,
                dx,
                ny,
                dy,
                tx,
                ty,
            } => Point::new((p.x * nx) / dx + tx, (p.y * ny) / dy + ty),
            Self::SwappedExact {
                nb,
                db,
                nc,
                dc,
                tx,
                ty,
            } => Point::new((p.y * nb) / db + tx, (p.x * nc) / dc + ty),
            Self::General(m) => m.transform_point(p),
        }
    }
}

/// Takes points of the device to the domain of a function-based shading.
///
/// A function may be so sensitive that the last bits of its variables decide the colour of a pixel.
/// The product of both inverses would add up the errors of all their coefficients, so the matrices
/// are undone one after the other, and the origin of the last one is subtracted before scaling.
#[derive(Debug, Clone, Copy)]
struct FromDevice {
    /// Device space to shading space.
    to_shading: ToShading,
    /// Origin of the domain in shading space.
    origin: Point,
    /// Inverse of the matrix of the shading, without its translation.
    to_domain: Matrix,
}

impl FromDevice {
    /// `matrix` maps the domain to shading space, and `ctm` this one to the device. `None` if any
    /// of them has no inverse.
    fn new(matrix: Matrix, ctm: Matrix) -> Option<Self> {
        let linear = Matrix {
            e: 0.0,
            f: 0.0,
            ..matrix
        };
        Some(Self {
            to_shading: ToShading::new(ctm)?,
            origin: Point::new(matrix.e, matrix.f),
            to_domain: precise_inverse(linear)?,
        })
    }

    #[inline(always)]
    fn apply(&self, p: Point) -> Point {
        let p = self.to_shading.apply(p);
        let from_origin = Point::new(p.x - self.origin.x, p.y - self.origin.y);
        self.to_domain.transform_point(from_origin)
    }
}

/// Inverse of a matrix. Each coefficient is rounded only once if the matrix keeps the directions of
/// the axes, or swaps them.
fn precise_inverse(m: Matrix) -> Option<Matrix> {
    let inverse = m.invert()?;
    let precise = if m.b == 0.0 && m.c == 0.0 {
        Matrix::new(1.0 / m.a, 0.0, 0.0, 1.0 / m.d, -m.e / m.a, -m.f / m.d)
    } else if m.a == 0.0 && m.d == 0.0 {
        Matrix::new(0.0, 1.0 / m.c, 1.0 / m.b, 0.0, -m.f / m.b, -m.e / m.c)
    } else {
        inverse
    };
    Some(precise)
}

/// ISO 32000-1 §8.7.4.5.4 radial quadratic solver: picks the largest valid `s` with `r(s) >= 0`.
///
/// `scale` is the magnitude of the terms that make up `a`.
pub(crate) fn solve_radial_s(
    [a, b, c]: [f64; 3],
    scale: f64,
    r0: f64,
    dr: f64,
    extend: [bool; 2],
) -> Option<f64> {
    let valid = |s: f64| -> bool {
        if !s.is_finite() || r0 + s * dr < 0.0 {
            return false;
        }
        if s < 0.0 {
            extend[0]
        } else if s > 1.0 {
            extend[1]
        } else {
            true
        }
    };

    // The equation is linear when the distance between centres equals the difference of radii.
    if a.abs() <= 1e-12 * scale {
        if b == 0.0 {
            return None;
        }
        let s = -c / b;
        return valid(s).then_some(s);
    }

    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_d = disc.sqrt();
    let s1 = (-b + sqrt_d) / (2.0 * a);
    let s2 = (-b - sqrt_d) / (2.0 * a);
    let (hi, lo) = if s1 >= s2 { (s1, s2) } else { (s2, s1) };
    if valid(hi) {
        Some(hi)
    } else if valid(lo) {
        Some(lo)
    } else {
        None
    }
}

/// Pixels of a canvas whose colour is worth computing.
struct Pixels<'a> {
    canvas: &'a mut Canvas,
    through: &'a [&'a CoverageMask],
    /// Work units for a single evaluation.
    cost: u64,
    /// Work units of computing them all, already charged.
    effort: u64,
}

impl<'a> Pixels<'a> {
    /// Charges the evaluation of `functions` at every pixel that `through` lets see.
    fn new(
        canvas: &'a mut Canvas,
        through: &'a [&'a CoverageMask],
        functions: &[Arc<PdfFunction>],
        work: &WorkMeter,
    ) -> NovaResult<Self> {
        let mut pixels = Self {
            canvas,
            through,
            cost: evaluation_cost(functions),
            effort: 0,
        };
        let rect = pixels.canvas.rect;
        let mut seen = rect.area() as u64;
        if !through.is_empty() {
            let mut points = Vec::new();
            seen = 0;
            for y in rect.y0..rect.y1 {
                seen_points(rect, through, y, &mut points);
                seen += points.len() as u64;
            }
        }
        pixels.effort = seen.saturating_mul(pixels.cost);
        work.charge(pixels.effort)?;
        Ok(pixels)
    }

    /// Chooses and charges the samples taken besides the pixel centres.
    fn sample_grid(&mut self, size: (f64, f64), work: &WorkMeter) -> NovaResult<SampleGrid> {
        let mut grid = SampleGrid::new(size);
        let most = ((size.0 + 2.0) * (size.1 + 2.0)).ceil() as u64;
        // Function-based shadings can oscillate even in a domain hundreds
        // of pixels across. Integrate around the centre when a 3x3 grid for
        // the domain fits in a small fraction of the page's work and leaves
        // ample page work headroom so optional quality never exhausts the meter.
        // Choose by domain size so different bands agree.
        if grid.0 < 3 && most.saturating_mul(self.cost) <= WorkMeter::DEFAULT_LIMIT / 1024 / 9 {
            let opt_effort = most
                .min(self.canvas.rect.area() as u64)
                .saturating_mul(self.cost)
                .saturating_mul(9);
            if work.used().saturating_add(opt_effort) <= WorkMeter::DEFAULT_LIMIT / 2 {
                grid.0 = 3;
            }
        }
        if grid.0 > 1 {
            let effort = most
                .min(self.canvas.rect.area() as u64)
                .saturating_mul(self.cost)
                .saturating_mul((grid.0 * grid.0) as u64);
            work.charge(effort)?;
            self.effort = self.effort.saturating_add(effort);
        }
        Ok(grid)
    }

    /// Paints every row. `eval` receives the centres of some pixels and writes their colours, or
    /// leaves `None` where nothing is painted. Each thread keeps a state of its own.
    ///
    /// The error returned is the one of the first row that fails, whatever thread finds it.
    fn paint<S>(
        self,
        state: impl Fn() -> S + Sync,
        eval: impl Fn(&mut S, &[Point], &mut [Option<[f64; 3]>]) -> NovaResult<()> + Sync,
    ) -> NovaResult<()> {
        let rect = self.canvas.rect;
        let threads = threads_for(usize::try_from(self.effort).unwrap_or(usize::MAX));
        let has_failure = AtomicBool::new(false);
        let failure: Mutex<Option<(i32, NovaError)>> = Mutex::new(None);
        let failed_before = |y: i32| {
            if !has_failure.load(Ordering::Relaxed) {
                return false;
            }
            let failure = failure.lock().unwrap_or_else(PoisonError::into_inner);
            failure.as_ref().is_some_and(|(row, _)| *row < y)
        };
        let rows = self.canvas.data.chunks_exact_mut(rect.width() * 4);
        par_jobs(
            (rect.y0..rect.y1).zip(rows).collect(),
            threads,
            || (state(), Vec::new(), Vec::new()),
            |(state, points, colors), (y, out)| {
                if failed_before(y) {
                    return;
                }
                seen_points(rect, self.through, y, points);
                colors.clear();
                colors.resize(points.len(), None);
                if let Err(e) = eval(state, points, colors) {
                    let mut failure = failure.lock().unwrap_or_else(PoisonError::into_inner);
                    if failure.as_ref().is_none_or(|(row, _)| y < *row) {
                        *failure = Some((y, e));
                    }
                    has_failure.store(true, Ordering::Release);
                    return;
                }
                for (p, color) in points.iter().zip(colors) {
                    if let Some(rgb) = color {
                        let column = (p.x.floor() as i32 - rect.x0) as usize;
                        let [r, g, b] = rgb.map(|c| c as f32);
                        out[column * 4..column * 4 + 4].copy_from_slice(&[r, g, b, 1.0]);
                    }
                }
            },
        );
        let failure = failure.into_inner().unwrap_or_else(PoisonError::into_inner);
        failure.map_or(Ok(()), |(_, e)| Err(e))
    }

    /// Paints with functions of a single variable, which `parameter` gives for each point.
    fn paint_along(
        self,
        space: &ColorSpace,
        functions: &[Arc<PdfFunction>],
        budget: &Budget,
        parameter: impl Fn(Point) -> Option<f64> + Sync,
    ) -> NovaResult<()> {
        self.paint(Vec::new, |comps, points, colors| {
            for (p, color) in points.iter().zip(colors) {
                if let Some(t) = parameter(*p) {
                    *color = Some(eval_shading_color(space, functions, &[t], budget, comps)?);
                }
            }
            Ok(())
        })
    }
}

/// Centres of the pixels of row `y` of `rect` that every mask of `through` lets see.
fn seen_points(rect: IRect, through: &[&CoverageMask], y: i32, points: &mut Vec<Point>) {
    points.clear();
    let center = f64::from(y) + 0.5;
    points.extend((rect.x0..rect.x1).map(|x| Point::new(f64::from(x) + 0.5, center)));
    for mask in through {
        let row = mask.row(y, rect.x0, rect.x1);
        points.retain(|p| row[(p.x.floor() as i32 - rect.x0) as usize] > 0.0);
    }
}

/// Points where a function is evaluated in each pixel, per side.
///
/// A function can change a lot from a pixel to the next one, and then the value at the centre says
/// nothing about the rest of the pixel. In a shading of a few pixels, a handful of such values may
/// have a colour that is not in the shading at all, seen from any other distance. The smaller it is,
/// the more points its pixels get, so that every shading is known by a similar number of them.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SampleGrid(usize);

impl SampleGrid {
    /// Points across the domain of a shading that are enough to know it.
    const ENOUGH: f64 = 128.0;
    const MOST: f64 = 8.0;

    /// For a domain with sides of the given lengths, in pixels.
    fn new(size: (f64, f64)) -> Self {
        let points = Self::ENOUGH / size.0.max(size.1);
        // The centre is enough for what has no size.
        let points = if points.is_finite() { points } else { 1.0 };
        Self(points.ceil().clamp(1.0, Self::MOST) as usize)
    }
}

/// Buffers of a thread that evaluates a function several times in each pixel.
#[derive(Default)]
struct Samples {
    points: Vec<Point>,
    colors: Vec<Option<[f64; 3]>>,
    /// Pixels with points, by their position, and where the points of each one end.
    pixels: Vec<(usize, usize)>,
}

impl Samples {
    /// Writes the average colour that `eval` gives in the part inside the domain of the pixels with
    /// the given centres. Pixels whose centre is outside are not painted.
    fn average(
        &mut self,
        grid: SampleGrid,
        to_domain: impl Fn(Point) -> Option<[f64; 2]>,
        centers: &[Point],
        colors: &mut [Option<[f64; 3]>],
        mut eval: impl FnMut(&[Point], &mut [Option<[f64; 3]>]) -> NovaResult<()>,
    ) -> NovaResult<()> {
        let SampleGrid(side) = grid;
        if side <= 1 {
            return eval(centers, colors);
        }
        self.points.clear();
        self.pixels.clear();
        let at = |k: usize| (k as f64 + 0.5) / side as f64 - 0.5;
        for (i, center) in centers.iter().enumerate() {
            if to_domain(*center).is_none() {
                continue;
            }
            let from = self.points.len();
            let points = (0..side * side)
                .map(|k| Point::new(center.x + at(k % side), center.y + at(k / side)));
            self.points
                .extend(points.filter(|p| to_domain(*p).is_some()));
            if self.points.len() == from {
                self.points.push(*center);
            }
            self.pixels.push((i, self.points.len()));
        }
        self.colors.clear();
        self.colors.resize(self.points.len(), None);
        if eval(&self.points, &mut self.colors).is_err() {
            // The function may fail only at points that nobody has to look at.
            return eval(centers, colors);
        }
        let mut from = 0;
        for (i, end) in &self.pixels {
            let mut sum = [0.0; 3];
            let mut count = 0.0;
            for rgb in self.colors[from..*end].iter().flatten() {
                sum.iter_mut().zip(rgb).for_each(|(s, c)| *s += c);
                count += 1.0;
            }
            colors[*i] = (count > 0.0).then(|| sum.map(|s| s / count));
            from = *end;
        }
        Ok(())
    }
}

/// Functions of a shading that are all PostScript programs, evaluated by batches of points.
struct Programs<'a>(Vec<&'a PostScriptFunction>);

/// Buffers of a thread that evaluates [`Programs`].
#[derive(Default)]
struct BatchBuffers {
    /// Points inside the domain, and their positions among those given.
    inputs: Vec<[f64; 2]>,
    positions: Vec<usize>,
    outputs: Vec<[f64; 4]>,
    /// Colour components of all the points.
    comps: Vec<f64>,
}

impl<'a> Programs<'a> {
    /// `None` when some function cannot be evaluated by batches.
    fn new(functions: &'a [Arc<PdfFunction>]) -> Option<Self> {
        let most = if functions.len() == 1 { 4 } else { 1 };
        let programs = functions.iter().map(|f| match &**f {
            PdfFunction::PostScript(f) => {
                (f.num_inputs() == 2 && (1..=most).contains(&f.num_outputs())).then_some(f)
            }
            _ => None,
        });
        programs.collect::<Option<Vec<_>>>().map(Self)
    }

    fn colors(
        &self,
        points: &[Point],
        to_domain: impl Fn(Point) -> Option<[f64; 2]>,
        space: &ColorSpace,
        budget: &Budget,
        buffers: &mut BatchBuffers,
        colors: &mut [Option<[f64; 3]>],
    ) -> NovaResult<()> {
        let BatchBuffers {
            inputs,
            positions,
            outputs,
            comps,
        } = buffers;
        inputs.clear();
        positions.clear();
        for (i, p) in points.iter().enumerate() {
            if let Some(input) = to_domain(*p) {
                inputs.push(input);
                positions.push(i);
            }
        }
        if inputs.is_empty() {
            return Ok(());
        }
        let count: usize = self.0.iter().map(|f| f.num_outputs()).sum();
        outputs.resize(inputs.len(), [0.0; 4]);
        if self.0.len() == 1 && budget.max_recursion_depth > 0 {
            let f = self.0[0];
            let n = f.num_outputs();
            if matches!(space, ColorSpace::DeviceRGB) && n == 3 {
                f.eval_batch(inputs, outputs, 3, budget)?;
                for (i, v) in positions.iter().zip(&*outputs) {
                    if v[0].is_nan() || v[1].is_nan() || v[2].is_nan() {
                        return Err(NovaError::Color("NaN color component".into()));
                    }
                    colors[*i] = Some([
                        v[0].clamp(0.0, 1.0),
                        v[1].clamp(0.0, 1.0),
                        v[2].clamp(0.0, 1.0),
                    ]);
                }
                return Ok(());
            }
            if matches!(space, ColorSpace::DeviceGray) && n == 1 {
                f.eval_batch(inputs, outputs, 1, budget)?;
                for (i, v) in positions.iter().zip(&*outputs) {
                    if v[0].is_nan() {
                        return Err(NovaError::Color("NaN color component".into()));
                    }
                    let g = v[0].clamp(0.0, 1.0);
                    colors[*i] = Some([g, g, g]);
                }
                return Ok(());
            }
        }
        comps.resize(inputs.len() * count, 0.0);
        let mut first = 0;
        for f in &self.0 {
            let n = f.num_outputs();
            f.eval_batch(inputs, outputs, n, budget)?;
            for (comps, values) in comps.chunks_exact_mut(count).zip(&*outputs) {
                comps[first..first + n].copy_from_slice(&values[..n]);
            }
            first += n;
        }
        if budget.max_recursion_depth > 0 && matches!(space, ColorSpace::DeviceRGB) && count == 3 {
            for (i, c) in positions.iter().zip(comps.chunks_exact(3)) {
                if c[0].is_nan() || c[1].is_nan() || c[2].is_nan() {
                    return Err(NovaError::Color("NaN color component".into()));
                }
                colors[*i] = Some([
                    c[0].clamp(0.0, 1.0),
                    c[1].clamp(0.0, 1.0),
                    c[2].clamp(0.0, 1.0),
                ]);
            }
            return Ok(());
        }
        if budget.max_recursion_depth > 0 && matches!(space, ColorSpace::DeviceGray) && count == 1 {
            for (i, c) in positions.iter().zip(comps.chunks_exact(1)) {
                if c[0].is_nan() {
                    return Err(NovaError::Color("NaN color component".into()));
                }
                let g = c[0].clamp(0.0, 1.0);
                colors[*i] = Some([g, g, g]);
            }
            return Ok(());
        }
        for (i, comps) in positions.iter().zip(comps.chunks_exact(count)) {
            colors[*i] = Some(space.to_rgb(comps, budget)?);
        }
        Ok(())
    }
}

// ============================================================================
// Bitstream reader & Gouraud / Patch Mesh rasterization (Types 4, 5, 6, 7)
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn at_bit(data: &'a [u8], bit_pos: usize) -> Self {
        Self { data, bit_pos }
    }

    #[inline]
    fn remaining_bits(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    #[inline]
    fn read_bits(&mut self, count: u8) -> Option<u32> {
        let count_usize = count as usize;
        if (self.bit_pos & 7) == 0 {
            let byte_idx = self.bit_pos >> 3;
            match count {
                8 => {
                    let b = *self.data.get(byte_idx)?;
                    self.bit_pos += 8;
                    return Some(u32::from(b));
                }
                16 => {
                    let slice = self.data.get(byte_idx..byte_idx + 2)?;
                    self.bit_pos += 16;
                    return Some(u32::from(u16::from_be_bytes([slice[0], slice[1]])));
                }
                24 => {
                    let slice = self.data.get(byte_idx..byte_idx + 3)?;
                    self.bit_pos += 24;
                    return Some(
                        (u32::from(slice[0]) << 16)
                            | (u32::from(slice[1]) << 8)
                            | u32::from(slice[2]),
                    );
                }
                32 => {
                    let slice = self.data.get(byte_idx..byte_idx + 4)?;
                    self.bit_pos += 32;
                    return Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]));
                }
                _ => {}
            }
        }
        if count_usize == 0 || count_usize > 32 || count_usize > self.remaining_bits() {
            return None;
        }
        let mut val = 0u32;
        let mut rem = count_usize;
        while rem > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let avail = 8 - bit_off;
            let take = rem.min(avail);
            let shift = avail - take;
            let mask = ((1u16 << take) - 1) as u8;
            let bits = (self.data[byte_idx] >> shift) & mask;
            val = (val << take) | u32::from(bits);
            self.bit_pos += take;
            rem -= take;
        }
        Some(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }
}

#[inline]
fn bit_denom(bits: u8) -> f64 {
    if bits == 32 {
        u32::MAX as f64
    } else {
        ((1u64 << bits) - 1) as f64
    }
}

/// Precomputed coordinate and component decode parameters for mesh streams.
struct MeshDecoder {
    bpc_coord: u8,
    bpc_comp: u8,
    x_min: f64,
    x_scale: f64,
    y_min: f64,
    y_scale: f64,
    /// Fused device transform when `ctm` is axis-aligned (`b == 0 && c == 0`).
    aligned_xy: Option<(f64, f64, f64, f64)>,
    ctm: Matrix,
    comps: Vec<(f64, f64)>,
}

impl MeshDecoder {
    fn new(bpc_coord: u8, bpc_comp: u8, n_comps: usize, decode: &[f64], ctm: Matrix) -> Self {
        let c_denom = bit_denom(bpc_coord);
        let x_min = decode[0];
        let x_scale = if c_denom > 0.0 {
            (decode[1] - decode[0]) / c_denom
        } else {
            0.0
        };
        let y_min = decode[2];
        let y_scale = if c_denom > 0.0 {
            (decode[3] - decode[2]) / c_denom
        } else {
            0.0
        };
        let aligned_xy = if ctm.b == 0.0 && ctm.c == 0.0 {
            let ox = ctm.a * x_min + ctm.e;
            let sx = ctm.a * x_scale;
            let oy = ctm.d * y_min + ctm.f;
            let sy = ctm.d * y_scale;
            (ox.is_finite() && sx.is_finite() && oy.is_finite() && sy.is_finite())
                .then_some((ox, sx, oy, sy))
        } else {
            None
        };
        let k_denom = bit_denom(bpc_comp);
        let comps = (0..n_comps)
            .map(|i| {
                let dmin = decode[4 + i * 2];
                let dmax = decode[4 + i * 2 + 1];
                let scale = if k_denom > 0.0 {
                    (dmax - dmin) / k_denom
                } else {
                    0.0
                };
                (dmin, scale)
            })
            .collect();
        Self {
            bpc_coord,
            bpc_comp,
            x_min,
            x_scale,
            y_min,
            y_scale,
            aligned_xy,
            ctm,
            comps,
        }
    }

    #[inline(always)]
    fn decode_point(&self, rx: u32, ry: u32) -> Point {
        if let Some((ox, sx, oy, sy)) = self.aligned_xy {
            Point::new(f64::from(rx).mul_add(sx, ox), f64::from(ry).mul_add(sy, oy))
        } else {
            let x = f64::from(rx).mul_add(self.x_scale, self.x_min);
            let y = f64::from(ry).mul_add(self.y_scale, self.y_min);
            self.ctm.transform_point(Point::new(x, y))
        }
    }

    #[inline]
    fn read_point(&self, br: &mut BitReader<'_>) -> Option<Point> {
        let rx = br.read_bits(self.bpc_coord)?;
        let ry = br.read_bits(self.bpc_coord)?;
        Some(self.decode_point(rx, ry))
    }

    #[inline]
    fn read_comps_into(&self, br: &mut BitReader<'_>, out: &mut [f64]) -> Option<()> {
        for (dst, &(dmin, scale)) in out.iter_mut().zip(&self.comps) {
            let raw = br.read_bits(self.bpc_comp)?;
            *dst = f64::from(raw).mul_add(scale, dmin);
        }
        Some(())
    }

    #[inline]
    fn read_comps_push(&self, br: &mut BitReader<'_>, out: &mut Vec<f64>) -> Option<()> {
        for &(dmin, scale) in &self.comps {
            let raw = br.read_bits(self.bpc_comp)?;
            out.push(f64::from(raw).mul_add(scale, dmin));
        }
        Some(())
    }
}

fn validate_mesh_bits(bpc_coord: u8, bpc_comp: u8, bpf: Option<u8>) -> NovaResult<()> {
    if !matches!(bpc_coord, 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32) {
        return Err(NovaError::Render(format!(
            "invalid BitsPerCoordinate: {bpc_coord}"
        )));
    }
    if !matches!(bpc_comp, 1 | 2 | 4 | 8 | 12 | 16) {
        return Err(NovaError::Render(format!(
            "invalid BitsPerComponent: {bpc_comp}"
        )));
    }
    if let Some(f) = bpf
        && !matches!(f, 2 | 4 | 8)
    {
        return Err(NovaError::Render(format!("invalid BitsPerFlag: {f}")));
    }
    Ok(())
}

/// Work units of decoding a vertex, apart from those of its components.
const VERTEX_COST: u64 = 8;

/// A mesh vertex stored anywhere.
#[derive(Clone, Copy)]
struct Vertex<'a> {
    pt: Point,
    comps: &'a [f64],
}

/// Columns per spatial block for fast Y-band culling on lattice rows (handles both horizontal
/// and vertical/rotated lattice orientations without scanning out-of-band quads).
const LATTICE_BLOCK: usize = 64;

/// Row of vertices of a lattice, with the components of all of them together.
struct LatticeRow {
    points: Vec<Point>,
    comps: Vec<f64>,
    n_comps: usize,
    min_y: f64,
    max_y: f64,
    /// `(min_y, max_y)` over each block of `LATTICE_BLOCK + 1` vertices (covering `LATTICE_BLOCK` quads).
    block_y: Vec<(f64, f64)>,
}

impl LatticeRow {
    /// Memory of a row. `None` if it does not fit in any.
    fn bytes(vertices: usize, n_comps: usize) -> Option<usize> {
        let comps = n_comps.checked_mul(size_of::<f64>())?;
        vertices.checked_mul(comps.checked_add(size_of::<Point>())?)
    }

    fn with_capacity(vertices: usize, n_comps: usize) -> Self {
        Self {
            points: Vec::with_capacity(vertices),
            comps: Vec::with_capacity(vertices * n_comps),
            n_comps,
            min_y: f64::INFINITY,
            max_y: f64::NEG_INFINITY,
            block_y: Vec::new(),
        }
    }

    fn compute_block_bounds(&mut self) {
        self.block_y.clear();
        let n_quads = self.points.len().saturating_sub(1);
        if n_quads == 0 {
            return;
        }
        let n_blocks = n_quads.div_ceil(LATTICE_BLOCK);
        self.block_y.reserve(n_blocks);
        for blk in 0..n_blocks {
            let start = blk * LATTICE_BLOCK;
            let end = (start + LATTICE_BLOCK + 1).min(self.points.len());
            let mut bmin = f64::INFINITY;
            let mut bmax = f64::NEG_INFINITY;
            for pt in &self.points[start..end] {
                bmin = bmin.min(pt.y);
                bmax = bmax.max(pt.y);
            }
            self.block_y.push((bmin, bmax));
        }
    }

    /// Replaces the row by the next one. `None` if the data end before.
    fn read(&mut self, br: &mut BitReader<'_>, vertices: usize, dec: &MeshDecoder) -> Option<()> {
        self.points.clear();
        self.comps.clear();
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        // Fast byte-aligned path for 16-bit coords + 8-bit components (most large lattices).
        if dec.bpc_coord == 16 && dec.bpc_comp == 8 && (br.bit_pos & 7) == 0 {
            let stride = 4 + self.n_comps;
            let byte_start = br.bit_pos >> 3;
            let byte_len = vertices.checked_mul(stride)?;
            let slice = br.data.get(byte_start..byte_start.checked_add(byte_len)?)?;
            for rec in slice.chunks_exact(stride) {
                let rx = u32::from(u16::from_be_bytes([rec[0], rec[1]]));
                let ry = u32::from(u16::from_be_bytes([rec[2], rec[3]]));
                let pt = dec.decode_point(rx, ry);
                min_y = min_y.min(pt.y);
                max_y = max_y.max(pt.y);
                self.points.push(pt);
                for (&raw, &(dmin, scale)) in rec[4..].iter().zip(&dec.comps) {
                    self.comps.push(f64::from(raw).mul_add(scale, dmin));
                }
            }
            br.bit_pos += byte_len * 8;
            self.min_y = min_y;
            self.max_y = max_y;
            self.compute_block_bounds();
            return Some(());
        }

        for _ in 0..vertices {
            let pt = dec.read_point(br)?;
            min_y = min_y.min(pt.y);
            max_y = max_y.max(pt.y);
            self.points.push(pt);
            dec.read_comps_push(br, &mut self.comps)?;
        }
        self.min_y = min_y;
        self.max_y = max_y;
        self.compute_block_bounds();
        Some(())
    }

    #[inline(always)]
    fn vertex(&self, i: usize) -> Vertex<'_> {
        let base = i * self.n_comps;
        Vertex {
            pt: self.points[i],
            comps: &self.comps[base..base + self.n_comps],
        }
    }
}

/// Splits `canvas` into `num_bands` disjoint horizontal row strips.
fn canvas_bands(canvas: &mut Canvas, num_bands: usize) -> Vec<(IRect, &mut [f32])> {
    let rect = canvas.rect;
    let height = rect.height();
    let width = rect.width();
    let n = num_bands.clamp(1, height.max(1));
    let mut rest = &mut canvas.data[..];
    let mut out = Vec::with_capacity(n);
    let mut y = rect.y0;
    for i in 0..n {
        let rem_rows = (rect.y1 - y) as usize;
        let rem_bands = n - i;
        let rows = rem_rows.div_ceil(rem_bands);
        let y1 = y + rows as i32;
        let slice = take(&mut rest, rows * width * 4);
        out.push((IRect::new(rect.x0, y, rect.x1, y1), slice));
        y = y1;
    }
    out
}

/// Direct linear-space RGB conversion without `ColorSpace::to_rgb_with_depth` overhead.
#[inline(always)]
fn direct_vertex_rgb(space: &ColorSpace, comps: &[f64]) -> Option<[f64; 3]> {
    match space {
        ColorSpace::DeviceRGB if comps.len() == 3 => {
            let (r, g, b) = (comps[0], comps[1], comps[2]);
            if r.is_nan() || g.is_nan() || b.is_nan() {
                return None;
            }
            Some([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)])
        }
        ColorSpace::DeviceGray if comps.len() == 1 => {
            let g = comps[0];
            if g.is_nan() {
                return None;
            }
            let g = g.clamp(0.0, 1.0);
            Some([g, g, g])
        }
        _ => None,
    }
}

/// Tightens a scanline offset interval `[lo, hi]` using the linear inequality `w + k * dw >= -1e-6`.
#[inline(always)]
fn clip_edge_span(w: f64, dw: f64, lo: &mut i32, hi: &mut i32) {
    const EPS: f64 = -1e-6;
    if dw > 1e-18 {
        let k = ((EPS - w) / dw).ceil();
        if k > f64::from(*lo) {
            *lo = if k > f64::from(*hi) + 1.0 {
                *hi + 1
            } else {
                (k as i32 - 1).max(*lo)
            };
        }
    } else if dw < -1e-18 {
        let k = ((EPS - w) / dw).floor();
        if k < f64::from(*hi) {
            *hi = if k < f64::from(*lo) - 1.0 {
                *lo - 1
            } else {
                (k as i32 + 1).min(*hi)
            };
        }
    } else if w < EPS {
        *lo = *hi + 1;
    }
}

/// Rasterizes a single Gouraud-shaded triangle over `band_data` (painter's order).
/// Returns the work units consumed for pixels in this band (callers batch-charge `WorkMeter`).
#[allow(clippy::too_many_arguments)]
fn rasterize_gouraud_tri_band(
    v0: Vertex<'_>,
    v1: Vertex<'_>,
    v2: Vertex<'_>,
    shading: &Shading,
    functions: &[Arc<PdfFunction>],
    is_direct_rgb: bool,
    fn_cost: u64,
    band_rect: IRect,
    band_data: &mut [f32],
    budget: &Budget,
    interp_buf: &mut Vec<f64>,
    fn_buf: &mut Vec<f64>,
) -> NovaResult<u64> {
    let min_yf = v0.pt.y.min(v1.pt.y).min(v2.pt.y);
    let max_yf = v0.pt.y.max(v1.pt.y).max(v2.pt.y);
    let min_xf = v0.pt.x.min(v1.pt.x).min(v2.pt.x);
    let max_xf = v0.pt.x.max(v1.pt.x).max(v2.pt.x);
    if !min_xf.is_finite() || !max_xf.is_finite() || !min_yf.is_finite() || !max_yf.is_finite() {
        return Ok(0);
    }

    // Exact pixel-center bounding box (centers sit at x + 0.5, y + 0.5).
    // Padding covers the `-1e-6` barycentric tolerance even on very large triangles.
    let pad_y = ((max_yf - min_yf) * 2e-6).max(1e-5);
    let y0 = ((min_yf - 0.5 - pad_y).ceil() as i32).max(band_rect.y0);
    let y1 = ((max_yf - 0.5 + pad_y).floor() as i32).min(band_rect.y1 - 1);
    if y0 > y1 {
        return Ok(0);
    }
    let pad_x = ((max_xf - min_xf) * 2e-6).max(1e-5);
    let x0 = ((min_xf - 0.5 - pad_x).ceil() as i32).max(band_rect.x0);
    let x1 = ((max_xf - 0.5 + pad_x).floor() as i32).min(band_rect.x1 - 1);
    if x0 > x1 {
        return Ok(0);
    }

    let area_px = ((x1 - x0 + 1) as u64).saturating_mul((y1 - y0 + 1) as u64);
    let mut work_units = area_px;

    let area =
        (v1.pt.x - v0.pt.x) * (v2.pt.y - v0.pt.y) - (v2.pt.x - v0.pt.x) * (v1.pt.y - v0.pt.y);
    if !area.is_finite() || area.abs() < 1e-12 {
        return Ok(work_units);
    }
    let inv_area = 1.0 / area;
    let has_fn = !functions.is_empty();
    if has_fn {
        work_units = work_units.saturating_add(area_px.saturating_mul(fn_cost));
    }

    let width = band_rect.width();

    // Fast path for single-pixel bounding boxes (majority of triangles in dense meshes):
    // check barycentric inclusion before touching vertex color components.
    if x0 == x1 && y0 == y1 {
        let px = f64::from(x0) + 0.5;
        let py = f64::from(y0) + 0.5;
        let w0 = ((v1.pt.x - px) * (v2.pt.y - py) - (v2.pt.x - px) * (v1.pt.y - py)) * inv_area;
        if w0 < -1e-6 {
            return Ok(work_units);
        }
        let w1 = ((v2.pt.x - px) * (v0.pt.y - py) - (v0.pt.x - px) * (v2.pt.y - py)) * inv_area;
        let w2 = 1.0 - w0 - w1;
        if w1 < -1e-6 || w2 < -1e-6 {
            return Ok(work_units);
        }
        let rgb = if is_direct_rgb {
            let c0 = direct_vertex_rgb(&shading.color_space, v0.comps)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?;
            let c1 = direct_vertex_rgb(&shading.color_space, v1.comps)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?;
            let c2 = direct_vertex_rgb(&shading.color_space, v2.comps)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?;
            [
                (w0 * c0[0] + w1 * c1[0] + w2 * c2[0]).clamp(0.0, 1.0),
                (w0 * c0[1] + w1 * c1[1] + w2 * c2[1]).clamp(0.0, 1.0),
                (w0 * c0[2] + w1 * c1[2] + w2 * c2[2]).clamp(0.0, 1.0),
            ]
        } else {
            let n_comps = v0.comps.len();
            interp_buf.clear();
            for c in 0..n_comps {
                interp_buf.push(w0 * v0.comps[c] + w1 * v1.comps[c] + w2 * v2.comps[c]);
            }
            if has_fn {
                eval_shading_color(&shading.color_space, functions, interp_buf, budget, fn_buf)?
            } else {
                shading.color_space.to_rgb(interp_buf, budget)?
            }
        };
        let base = ((y0 - band_rect.y0) as usize * width + (x0 - band_rect.x0) as usize) * 4;
        band_data[base..base + 4].copy_from_slice(&[
            rgb[0] as f32,
            rgb[1] as f32,
            rgb[2] as f32,
            1.0,
        ]);
        return Ok(work_units);
    }

    let direct_rgb = if is_direct_rgb {
        Some([
            direct_vertex_rgb(&shading.color_space, v0.comps)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?,
            direct_vertex_rgb(&shading.color_space, v1.comps)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?,
            direct_vertex_rgb(&shading.color_space, v2.comps)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?,
        ])
    } else {
        None
    };

    let dw0_dx = (v1.pt.y - v2.pt.y) * inv_area;
    let dw0_dy = (v2.pt.x - v1.pt.x) * inv_area;
    let dw1_dx = (v2.pt.y - v0.pt.y) * inv_area;
    let dw1_dy = (v0.pt.x - v2.pt.x) * inv_area;
    let dw2_dx = -(dw0_dx + dw1_dx);

    let px0 = f64::from(x0) + 0.5;
    let py0 = f64::from(y0) + 0.5;
    let mut w0_row =
        ((v1.pt.x - px0) * (v2.pt.y - py0) - (v2.pt.x - px0) * (v1.pt.y - py0)) * inv_area;
    let mut w1_row =
        ((v2.pt.x - px0) * (v0.pt.y - py0) - (v0.pt.x - px0) * (v2.pt.y - py0)) * inv_area;

    let span_max = x1 - x0;
    let use_clip = span_max >= 8;
    let n_comps = v0.comps.len();

    for y in y0..=y1 {
        let mut k_lo = 0i32;
        let mut k_hi = span_max;
        if use_clip {
            clip_edge_span(w0_row, dw0_dx, &mut k_lo, &mut k_hi);
            if k_lo <= k_hi {
                clip_edge_span(w1_row, dw1_dx, &mut k_lo, &mut k_hi);
            }
            if k_lo <= k_hi {
                clip_edge_span(1.0 - w0_row - w1_row, dw2_dx, &mut k_lo, &mut k_hi);
            }
        }
        if k_lo <= k_hi {
            let row_base = (y - band_rect.y0) as usize * width;
            let x_off = (x0 - band_rect.x0) as usize;
            let kf = f64::from(k_lo);
            let mut w0 = w0_row + kf * dw0_dx;
            let mut w1 = w1_row + kf * dw1_dx;

            if let Some(ref vrgb) = direct_rgb {
                let (c0, c1, c2) = (vrgb[0], vrgb[1], vrgb[2]);
                for k in k_lo..=k_hi {
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                        let r = (w0 * c0[0] + w1 * c1[0] + w2 * c2[0]).clamp(0.0, 1.0);
                        let g = (w0 * c0[1] + w1 * c1[1] + w2 * c2[1]).clamp(0.0, 1.0);
                        let b = (w0 * c0[2] + w1 * c1[2] + w2 * c2[2]).clamp(0.0, 1.0);
                        let base = (row_base + x_off + k as usize) * 4;
                        band_data[base..base + 4]
                            .copy_from_slice(&[r as f32, g as f32, b as f32, 1.0]);
                    }
                    w0 += dw0_dx;
                    w1 += dw1_dx;
                }
            } else {
                for k in k_lo..=k_hi {
                    let w2 = 1.0 - w0 - w1;
                    if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                        interp_buf.clear();
                        for c in 0..n_comps {
                            interp_buf.push(w0 * v0.comps[c] + w1 * v1.comps[c] + w2 * v2.comps[c]);
                        }
                        let rgb = if has_fn {
                            eval_shading_color(
                                &shading.color_space,
                                functions,
                                interp_buf,
                                budget,
                                fn_buf,
                            )?
                        } else {
                            shading.color_space.to_rgb(interp_buf, budget)?
                        };
                        let base = (row_base + x_off + k as usize) * 4;
                        band_data[base..base + 4].copy_from_slice(&[
                            rgb[0] as f32,
                            rgb[1] as f32,
                            rgb[2] as f32,
                            1.0,
                        ]);
                    }
                    w0 += dw0_dx;
                    w1 += dw1_dx;
                }
            }
        }
        w0_row += dw0_dy;
        w1_row += dw1_dy;
    }
    Ok(work_units)
}

#[allow(clippy::too_many_arguments)]
fn render_freeform_gouraud(
    shading: &Shading,
    ctm: Matrix,
    bpc_coord: u8,
    bpc_comp: u8,
    bpf: u8,
    decode: &[f64],
    functions: &[Arc<PdfFunction>],
    data: &[u8],
    canvas: &mut Canvas,
    budget: &Budget,
    work: &WorkMeter,
) -> NovaResult<()> {
    validate_mesh_bits(bpc_coord, bpc_comp, Some(bpf))?;
    let n_comps = if functions.is_empty() {
        shading.color_space.num_components()
    } else {
        1
    };
    if decode.len() < 4 + 2 * n_comps {
        return Err(NovaError::Render("Type 4 Decode array too short".into()));
    }

    let dec = MeshDecoder::new(bpc_coord, bpc_comp, n_comps, decode, ctm);
    let is_direct_rgb = functions.is_empty()
        && budget.max_recursion_depth > 0
        && matches!(
            shading.color_space,
            ColorSpace::DeviceGray | ColorSpace::DeviceRGB
        );
    let fn_cost = if functions.is_empty() {
        0
    } else {
        evaluation_cost(functions)
    };
    let rect = canvas.rect;
    let rect_y0 = f64::from(rect.y0);
    let rect_y1 = f64::from(rect.y1);
    let rect_x0 = f64::from(rect.x0);
    let rect_x1 = f64::from(rect.x1);
    let threads = default_threads();

    // Bounded triangle chunk for parallel band rasterization without unbounded RSS.
    const MAX_CHUNK_TRIS: usize = 16_384;
    let bytes_per_tri = size_of::<([Point; 3], f64, f64)>() + 3 * n_comps * size_of::<f64>();
    let chunk_cap =
        (budget.max_memory_bytes.min(8 << 20) / bytes_per_tri.max(1)).clamp(64, MAX_CHUNK_TRIS);
    let mut tri_pts: Vec<([Point; 3], f64, f64)> = Vec::new();
    let mut tri_comps: Vec<f64> = Vec::new();

    let flush_chunk = |tri_pts: &mut Vec<([Point; 3], f64, f64)>,
                       tri_comps: &mut Vec<f64>,
                       canvas: &mut Canvas|
     -> NovaResult<()> {
        if tri_pts.is_empty() {
            return Ok(());
        }
        let n_tris = tri_pts.len();
        work.charge(n_tris as u64 * 64)?;
        let use_par = threads > 1 && n_tris >= 2048 && canvas.rect.height() >= 32;
        if !use_par {
            let mut interp_buf = Vec::with_capacity(n_comps);
            let mut fn_buf = Vec::with_capacity(8);
            let mut local_work = 0u64;
            let band_rect = canvas.rect;
            for (i, &(pts, _, _)) in tri_pts.iter().enumerate() {
                let cbase = i * 3 * n_comps;
                let v0 = Vertex {
                    pt: pts[0],
                    comps: &tri_comps[cbase..cbase + n_comps],
                };
                let v1 = Vertex {
                    pt: pts[1],
                    comps: &tri_comps[cbase + n_comps..cbase + 2 * n_comps],
                };
                let v2 = Vertex {
                    pt: pts[2],
                    comps: &tri_comps[cbase + 2 * n_comps..cbase + 3 * n_comps],
                };
                local_work = local_work.saturating_add(rasterize_gouraud_tri_band(
                    v0,
                    v1,
                    v2,
                    shading,
                    functions,
                    is_direct_rgb,
                    fn_cost,
                    band_rect,
                    &mut canvas.data,
                    budget,
                    &mut interp_buf,
                    &mut fn_buf,
                )?);
                if local_work >= 65_536 {
                    work.charge(local_work)?;
                    local_work = 0;
                }
            }
            if local_work > 0 {
                work.charge(local_work)?;
            }
        } else {
            let num_bands = (threads * 2).min(canvas.rect.height() / 8).max(1);
            let bands = canvas_bands(canvas, num_bands);
            let pts_ref: &[([Point; 3], f64, f64)] = tri_pts;
            let comps_ref: &[f64] = tri_comps;
            try_par_jobs(
                bands,
                threads,
                || (Vec::with_capacity(n_comps), Vec::with_capacity(8)),
                |(interp_buf, fn_buf), (band_rect, band_data)| {
                    let by0 = f64::from(band_rect.y0) - 1.0;
                    let by1 = f64::from(band_rect.y1) + 1.0;
                    let mut local_work = 0u64;
                    for (i, &(pts, min_y, max_y)) in pts_ref.iter().enumerate() {
                        if max_y < by0 || min_y > by1 {
                            continue;
                        }
                        let cbase = i * 3 * n_comps;
                        let v0 = Vertex {
                            pt: pts[0],
                            comps: &comps_ref[cbase..cbase + n_comps],
                        };
                        let v1 = Vertex {
                            pt: pts[1],
                            comps: &comps_ref[cbase + n_comps..cbase + 2 * n_comps],
                        };
                        let v2 = Vertex {
                            pt: pts[2],
                            comps: &comps_ref[cbase + 2 * n_comps..cbase + 3 * n_comps],
                        };
                        local_work = local_work.saturating_add(rasterize_gouraud_tri_band(
                            v0,
                            v1,
                            v2,
                            shading,
                            functions,
                            is_direct_rgb,
                            fn_cost,
                            band_rect,
                            band_data,
                            budget,
                            interp_buf,
                            fn_buf,
                        )?);
                        if local_work >= 65_536 {
                            work.charge(local_work)?;
                            local_work = 0;
                        }
                    }
                    if local_work > 0 {
                        work.charge(local_work)?;
                    }
                    Ok(())
                },
            )?;
        }
        tri_pts.clear();
        tri_comps.clear();
        Ok(())
    };

    let mut br = BitReader::new(data);
    let mut pt_a = Point::new(0.0, 0.0);
    let mut pt_b = Point::new(0.0, 0.0);
    let mut pt_c = Point::new(0.0, 0.0);
    let mut comp_a = vec![0.0; n_comps];
    let mut comp_b = vec![0.0; n_comps];
    let mut comp_c = vec![0.0; n_comps];
    let mut has_prev = false;
    let mut cur_comp = vec![0.0; n_comps];
    let mut vert_work = 0u64;
    let v_cost = VERTEX_COST + n_comps as u64;

    let mut push_tri = |p0: Point,
                        c0: &[f64],
                        p1: Point,
                        c1: &[f64],
                        p2: Point,
                        c2: &[f64],
                        vert_work: &mut u64,
                        canvas: &mut Canvas|
     -> NovaResult<()> {
        let min_y = p0.y.min(p1.y).min(p2.y);
        let max_y = p0.y.max(p1.y).max(p2.y);
        let min_x = p0.x.min(p1.x).min(p2.x);
        let max_x = p0.x.max(p1.x).max(p2.x);
        if max_y < rect_y0 - 1.0
            || min_y > rect_y1 + 1.0
            || max_x < rect_x0 - 1.0
            || min_x > rect_x1 + 1.0
        {
            *vert_work = vert_work.saturating_add(64);
            return Ok(());
        }
        tri_pts.push(([p0, p1, p2], min_y, max_y));
        tri_comps.extend_from_slice(c0);
        tri_comps.extend_from_slice(c1);
        tri_comps.extend_from_slice(c2);
        if tri_pts.len() >= chunk_cap {
            flush_chunk(&mut tri_pts, &mut tri_comps, canvas)?;
        }
        Ok(())
    };

    while let Some(raw_flag) = br.read_bits(bpf) {
        // ISO 32000-1 Table 82: only the least significant 2 bits of the edge flag are meaningful.
        let flag = raw_flag & 0x03;
        let Some(pt) = dec.read_point(&mut br) else {
            break;
        };
        if dec.read_comps_into(&mut br, &mut cur_comp).is_none() {
            break;
        }
        br.align_byte();
        vert_work = vert_work.saturating_add(v_cost);
        if vert_work >= 65_536 {
            work.charge(vert_work)?;
            vert_work = 0;
        }
        match flag {
            0 => {
                if br.read_bits(bpf).is_none() {
                    break;
                }
                let Some(pt1) = dec.read_point(&mut br) else {
                    break;
                };
                if dec.read_comps_into(&mut br, &mut comp_b).is_none() {
                    break;
                }
                br.align_byte();
                if br.read_bits(bpf).is_none() {
                    break;
                }
                let Some(pt2) = dec.read_point(&mut br) else {
                    break;
                };
                if dec.read_comps_into(&mut br, &mut comp_c).is_none() {
                    break;
                }
                br.align_byte();
                comp_a.copy_from_slice(&cur_comp);
                pt_a = pt;
                pt_b = pt1;
                pt_c = pt2;
                has_prev = true;
                push_tri(
                    pt_a,
                    &comp_a,
                    pt_b,
                    &comp_b,
                    pt_c,
                    &comp_c,
                    &mut vert_work,
                    canvas,
                )?;
            }
            1 => {
                if has_prev {
                    push_tri(
                        pt_b,
                        &comp_b,
                        pt_c,
                        &comp_c,
                        pt,
                        &cur_comp,
                        &mut vert_work,
                        canvas,
                    )?;
                    pt_a = pt_b;
                    pt_b = pt_c;
                    pt_c = pt;
                    comp_a.copy_from_slice(&comp_b);
                    comp_b.copy_from_slice(&comp_c);
                    comp_c.copy_from_slice(&cur_comp);
                }
            }
            2 => {
                if has_prev {
                    push_tri(
                        pt_a,
                        &comp_a,
                        pt_c,
                        &comp_c,
                        pt,
                        &cur_comp,
                        &mut vert_work,
                        canvas,
                    )?;
                    pt_b = pt_c;
                    pt_c = pt;
                    comp_b.copy_from_slice(&comp_c);
                    comp_c.copy_from_slice(&cur_comp);
                }
            }
            _ => break,
        }
    }
    if vert_work > 0 {
        work.charge(vert_work)?;
    }
    flush_chunk(&mut tri_pts, &mut tri_comps, canvas)?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_lattice_gouraud(
    shading: &Shading,
    ctm: Matrix,
    bpc_coord: u8,
    bpc_comp: u8,
    vertices_per_row: u32,
    decode: &[f64],
    functions: &[Arc<PdfFunction>],
    data: &[u8],
    canvas: &mut Canvas,
    budget: &Budget,
    work: &WorkMeter,
) -> NovaResult<()> {
    validate_mesh_bits(bpc_coord, bpc_comp, None)?;
    if vertices_per_row < 2 {
        return Err(NovaError::Render("Type 5 VerticesPerRow < 2".into()));
    }
    let n_comps = if functions.is_empty() {
        shading.color_space.num_components()
    } else {
        1
    };
    if decode.len() < 4 + 2 * n_comps {
        return Err(NovaError::Render("Type 5 Decode array too short".into()));
    }

    // Without two rows there is nothing to paint, whatever `/VerticesPerRow` says.
    let bits_per_vert = (bpc_coord as usize) * 2 + (bpc_comp as usize) * n_comps;
    let total_bits = data.len().saturating_mul(8);
    let max_verts = total_bits / bits_per_vert.max(1);
    let vpr = vertices_per_row as usize;
    if vpr > max_verts / 2 {
        return Ok(());
    }
    // Decoded vertices take much more than in the stream.
    let row_bytes = LatticeRow::bytes(vpr, n_comps);
    let two_rows_bytes = row_bytes.and_then(|row| row.checked_mul(2));
    if two_rows_bytes.is_none_or(|bytes| bytes > budget.max_memory_bytes) {
        return Err(NovaError::LimitExceeded(
            "mesh rows need too much memory".into(),
        ));
    }
    let row_bytes = row_bytes.unwrap();

    let dec = MeshDecoder::new(bpc_coord, bpc_comp, n_comps, decode, ctm);
    let is_direct_rgb = functions.is_empty()
        && budget.max_recursion_depth > 0
        && matches!(
            shading.color_space,
            ColorSpace::DeviceGray | ColorSpace::DeviceRGB
        );
    let fn_cost = if functions.is_empty() {
        0
    } else {
        evaluation_cost(functions)
    };
    let bits_per_row = vpr.saturating_mul(bits_per_vert);
    let total_rows = total_bits / bits_per_row.max(1);
    let row_cost = (vpr as u64).saturating_mul(VERTEX_COST + n_comps as u64);
    let threads = default_threads();

    // Parallel chunked decode + band-parallel rasterization for substantial lattices.
    let max_chunk_rows = (budget.max_memory_bytes.min(8 << 20) / row_bytes.max(1)).clamp(2, 96);
    let use_par = threads > 1
        && total_rows >= 4
        && (total_rows - 1).saturating_mul(vpr - 1) >= 4096
        && canvas.rect.height() >= 32
        && max_chunk_rows >= 4;

    if !use_par {
        let mut br = BitReader::new(data);
        // Only two rows are in memory at a time, however many there are.
        let mut above = LatticeRow::with_capacity(vpr, n_comps);
        let mut below = LatticeRow::with_capacity(vpr, n_comps);
        let mut interp_buf = Vec::with_capacity(n_comps);
        let mut fn_buf = Vec::with_capacity(8);
        let band_rect = canvas.rect;
        let by0 = f64::from(band_rect.y0) - 1.0;
        let by1 = f64::from(band_rect.y1) + 1.0;

        work.charge(row_cost)?;
        if above.read(&mut br, vpr, &dec).is_none() {
            return Ok(());
        }
        while {
            work.charge(row_cost)?;
            below.read(&mut br, vpr, &dec).is_some()
        } {
            let tri_base_work = ((vpr - 1) as u64).saturating_mul(128);
            let mut local_work = tri_base_work;
            if above.max_y.max(below.max_y) >= by0 && above.min_y.min(below.min_y) <= by1 {
                for col in 0..(vpr - 1) {
                    let (a, b) = (above.vertex(col), above.vertex(col + 1));
                    let (c, d) = (below.vertex(col), below.vertex(col + 1));
                    for [v0, v1, v2] in [[a, b, c], [b, d, c]] {
                        local_work = local_work.saturating_add(rasterize_gouraud_tri_band(
                            v0,
                            v1,
                            v2,
                            shading,
                            functions,
                            is_direct_rgb,
                            fn_cost,
                            band_rect,
                            &mut canvas.data,
                            budget,
                            &mut interp_buf,
                            &mut fn_buf,
                        )?);
                    }
                }
            }
            work.charge(local_work)?;
            std::mem::swap(&mut above, &mut below);
        }
        return Ok(());
    }

    // Parallel path: decode a chunk of rows in parallel (exact bit offset per row),
    // then rasterize across disjoint horizontal canvas bands in exact painter's order.
    let mut rows: Vec<LatticeRow> = (0..max_chunk_rows)
        .map(|_| LatticeRow::with_capacity(vpr, n_comps))
        .collect();
    let num_bands = (threads * 2).min(canvas.rect.height() / 8).max(1);

    let mut next_row = 0usize;
    let mut carry = false;
    while next_row < total_rows {
        let start_slot = usize::from(carry);
        let to_decode = (total_rows - next_row).min(max_chunk_rows - start_slot);
        if to_decode == 0 {
            break;
        }
        work.charge(row_cost.saturating_mul(to_decode as u64))?;

        let first_row_idx = next_row;
        let decode_jobs: Vec<(usize, &mut LatticeRow)> = rows[start_slot..start_slot + to_decode]
            .iter_mut()
            .enumerate()
            .collect();
        par_jobs(
            decode_jobs,
            threads,
            || (),
            |(), (offset, row)| {
                let row_idx = first_row_idx + offset;
                let mut br = BitReader::at_bit(data, row_idx * bits_per_row);
                let _ = row.read(&mut br, vpr, &dec);
            },
        );

        let chunk_len = start_slot + to_decode;
        next_row += to_decode;

        if chunk_len >= 2 {
            let pairs = chunk_len - 1;
            work.charge(
                (pairs as u64)
                    .saturating_mul((vpr - 1) as u64)
                    .saturating_mul(128),
            )?;
            let active_rows = &rows[..chunk_len];
            let bands = canvas_bands(canvas, num_bands);
            try_par_jobs(
                bands,
                threads,
                || (Vec::with_capacity(n_comps), Vec::with_capacity(8)),
                |(interp_buf, fn_buf), (band_rect, band_data)| {
                    let by0 = f64::from(band_rect.y0) - 0.5;
                    let by1 = f64::from(band_rect.y1) + 0.5;
                    let bx0 = f64::from(band_rect.x0) - 0.5;
                    let bx1 = f64::from(band_rect.x1) + 0.5;
                    let n_quads = vpr - 1;
                    let mut local_work = 0u64;
                    for r in 0..pairs {
                        let above = &active_rows[r];
                        let below = &active_rows[r + 1];
                        if above.max_y.max(below.max_y) < by0 || above.min_y.min(below.min_y) > by1
                        {
                            continue;
                        }
                        let a_pts = &above.points;
                        let b_pts = &below.points;
                        for (blk, (&(ay0, ay1), &(by_lo, by_hi))) in
                            above.block_y.iter().zip(&below.block_y).enumerate()
                        {
                            if ay1.max(by_hi) < by0 || ay0.min(by_lo) > by1 {
                                continue;
                            }
                            let c_start = blk * LATTICE_BLOCK;
                            let c_end = (c_start + LATTICE_BLOCK).min(n_quads);
                            for col in c_start..c_end {
                                let pa = a_pts[col];
                                let pb = a_pts[col + 1];
                                let pc = b_pts[col];
                                let pd = b_pts[col + 1];
                                // Inline quad pixel-center cull: skips empty sub-pixel quads
                                // without function-call overhead.
                                let q_min_y = pa.y.min(pb.y).min(pc.y).min(pd.y);
                                let q_max_y = pa.y.max(pb.y).max(pc.y).max(pd.y);
                                if q_max_y < by0 || q_min_y > by1 {
                                    continue;
                                }
                                let pad_y = ((q_max_y - q_min_y) * 2e-6).max(1e-5);
                                if (q_min_y - 0.5 - pad_y).ceil() > (q_max_y - 0.5 + pad_y).floor()
                                {
                                    continue;
                                }
                                let q_min_x = pa.x.min(pb.x).min(pc.x).min(pd.x);
                                let q_max_x = pa.x.max(pb.x).max(pc.x).max(pd.x);
                                if q_max_x < bx0 || q_min_x > bx1 {
                                    continue;
                                }
                                let pad_x = ((q_max_x - q_min_x) * 2e-6).max(1e-5);
                                if (q_min_x - 0.5 - pad_x).ceil() > (q_max_x - 0.5 + pad_x).floor()
                                {
                                    continue;
                                }
                                let (a, b) = (above.vertex(col), above.vertex(col + 1));
                                let (c, d) = (below.vertex(col), below.vertex(col + 1));
                                for [v0, v1, v2] in [[a, b, c], [b, d, c]] {
                                    local_work =
                                        local_work.saturating_add(rasterize_gouraud_tri_band(
                                            v0,
                                            v1,
                                            v2,
                                            shading,
                                            functions,
                                            is_direct_rgb,
                                            fn_cost,
                                            band_rect,
                                            band_data,
                                            budget,
                                            interp_buf,
                                            fn_buf,
                                        )?);
                                }
                            }
                        }
                        if local_work >= 65_536 {
                            work.charge(local_work)?;
                            local_work = 0;
                        }
                    }
                    if local_work > 0 {
                        work.charge(local_work)?;
                    }
                    Ok(())
                },
            )?;
            rows.swap(0, chunk_len - 1);
            carry = true;
        }
    }

    Ok(())
}

/// Evaluates a 1D cubic Bernstein polynomial at `t in [0, 1]`.
#[inline]
fn bernstein3(t: f64) -> [f64; 4] {
    let s = 1.0 - t;
    let s2 = s * s;
    let t2 = t * t;
    [s2 * s, 3.0 * s2 * t, 3.0 * s * t2, t2 * t]
}

/// Converts a Coons patch (12 boundary points in ISO 32000-1 §8.7.4.5.7 order)
/// into the equivalent 4×4 bicubic Tensor-Product control net `p[u][v]` (§8.7.4.5.8).
fn coons_to_tensor(c: &[Point; 12]) -> [[Point; 4]; 4] {
    let mut p = [[Point::new(0.0, 0.0); 4]; 4];
    // Boundary mapping per ISO 32000-1 Figure 23 / 24:
    // p[0][0..=3] = c[0..=3] (C1: v=0..1 at u=0)
    // p[0..=3][3] = c[3..=6] (D2: u=0..1 at v=1)
    // p[3][3..=0] = c[6..=9] (C2 reversed: v=1..0 at u=1)
    // p[3..=0][0] = c[9..=11], c[0] (D1 reversed: u=1..0 at v=0)
    p[0][0] = c[0];
    p[0][1] = c[1];
    p[0][2] = c[2];
    p[0][3] = c[3];
    p[1][3] = c[4];
    p[2][3] = c[5];
    p[3][3] = c[6];
    p[3][2] = c[7];
    p[3][1] = c[8];
    p[3][0] = c[9];
    p[2][0] = c[10];
    p[1][0] = c[11];

    // Interior control points from exact Coons formula (ISO 32000-1 §8.7.4.5.8):
    const INV9: f64 = 1.0 / 9.0;
    let interior =
        |a: Point, b: Point, d: Point, e: Point, f: Point, g: Point, h: Point, k: Point| {
            Point::new(
                (-4.0 * a.x + 6.0 * (b.x + d.x) - 2.0 * (e.x + f.x) + 3.0 * (g.x + h.x) - k.x)
                    * INV9,
                (-4.0 * a.y + 6.0 * (b.y + d.y) - 2.0 * (e.y + f.y) + 3.0 * (g.y + h.y) - k.y)
                    * INV9,
            )
        };
    p[1][1] = interior(
        p[0][0], p[0][1], p[1][0], p[0][3], p[3][0], p[3][1], p[1][3], p[3][3],
    );
    p[1][2] = interior(
        p[0][3], p[0][2], p[1][3], p[0][0], p[3][3], p[3][2], p[1][0], p[3][0],
    );
    p[2][2] = interior(
        p[3][3], p[3][2], p[2][3], p[3][0], p[0][3], p[0][2], p[2][0], p[0][0],
    );
    p[2][1] = interior(
        p[3][0], p[3][1], p[2][0], p[3][3], p[0][0], p[0][1], p[2][3], p[0][3],
    );
    p
}

/// Fast Euclidean distance between two points (avoids libm `hypot` overhead on finite device coords).
#[inline(always)]
fn dist(a: Point, b: Point) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    dx.mul_add(dx, dy * dy).sqrt()
}

/// Maximum deviation of a cubic Bezier's interior control points from uniform linear interpolation.
#[inline(always)]
fn cubic_flatness_err(p0: Point, p1: Point, p2: Point, p3: Point) -> f64 {
    let l1x = (2.0 * p0.x + p3.x) * (1.0 / 3.0);
    let l1y = (2.0 * p0.y + p3.y) * (1.0 / 3.0);
    let l2x = (p0.x + 2.0 * p3.x) * (1.0 / 3.0);
    let l2y = (p0.y + 2.0 * p3.y) * (1.0 / 3.0);
    (p1.x - l1x)
        .abs()
        .max((p1.y - l1y).abs())
        .max((p2.x - l2x).abs())
        .max((p2.y - l2y).abs())
}

/// Symmetric second-difference norm of a cubic Bezier's control polygon (Wang's bound).
/// Bit-for-bit identical under control-point reversal `(p0, p1, p2, p3) <-> (p3, p2, p1, p0)`.
#[inline(always)]
fn cubic_d2(p0: Point, p1: Point, p2: Point, p3: Point) -> f64 {
    let ax = (p0.x + p2.x) - 2.0 * p1.x;
    let ay = (p0.y + p2.y) - 2.0 * p1.y;
    let bx = (p1.x + p3.x) - 2.0 * p2.x;
    let by = (p1.y + p3.y) - 2.0 * p2.y;
    ax.mul_add(ax, ay * ay).max(bx.mul_add(bx, by * by)).sqrt()
}

/// Canonical power-of-two subdivision count for a single cubic Bezier curve.
/// Depends only on `(p0, p1, p2, p3)` and is bit-for-bit symmetric under reversal, so two
/// adjacent patches sharing a curved boundary always agree on the exact canonical polyline.
#[inline(always)]
fn edge_subdivision(p0: Point, p1: Point, p2: Point, p3: Point) -> usize {
    let d01 = dist(p0, p1);
    let d12 = dist(p1, p2);
    let d23 = dist(p2, p3);
    let len = (d01 + d23) + d12;
    let d2 = cubic_d2(p0, p1, p2, p3);
    // Wang's theorem: chord error <= 0.75 * d2 / n^2 <= 0.15 px => n >= sqrt(5.0 * d2).
    let n_len = (len / 8.0).ceil();
    let n_curve = (5.0 * d2).sqrt().ceil();
    let raw = n_len.max(n_curve).clamp(4.0, 64.0) as usize;
    raw.next_power_of_two().min(64)
}

/// Tessellation grid and per-edge canonical subdivision counts for a bicubic patch.
/// When `grid_u == 0 && grid_v == 0`, the patch is a geometrically flat parallelogram.
#[derive(Clone, Copy)]
struct PatchGrid {
    grid_u: usize,
    grid_v: usize,
    /// Canonical subdivision counts for `[v=0, v=1]` edges (always power-of-two divisors of `grid_u`).
    edge_u: [usize; 2],
    /// Canonical subdivision counts for `[u=0, u=1]` edges (always power-of-two divisors of `grid_v`).
    edge_v: [usize; 2],
}

/// Computes watertight tessellation subdivisions for a tensor-product patch.
/// Returns `grid_u = 0, grid_v = 0` when the patch is a geometrically flat parallelogram that
/// can be rasterized directly with exact bilinear color interpolation.
fn patch_subdivision(net: &[[Point; 4]; 4]) -> PatchGrid {
    let mut dev = 0.0f64;
    for (i, row) in net.iter().enumerate() {
        dev = dev
            .max(cubic_flatness_err(
                net[0][i], net[1][i], net[2][i], net[3][i],
            ))
            .max(cubic_flatness_err(row[0], row[1], row[2], row[3]));
    }
    let twist_x = (net[0][0].x - net[0][3].x - net[3][0].x + net[3][3].x).abs();
    let twist_y = (net[0][0].y - net[0][3].y - net[3][0].y + net[3][3].y).abs();
    if dev < 1e-3 && twist_x < 1e-3 && twist_y < 1e-3 {
        return PatchGrid {
            grid_u: 0,
            grid_v: 0,
            edge_u: [0, 0],
            edge_v: [0, 0],
        };
    }
    let u0 = edge_subdivision(net[0][0], net[1][0], net[2][0], net[3][0]);
    let u1 = edge_subdivision(net[0][1], net[1][1], net[2][1], net[3][1]);
    let u2 = edge_subdivision(net[0][2], net[1][2], net[2][2], net[3][2]);
    let u3 = edge_subdivision(net[0][3], net[1][3], net[2][3], net[3][3]);
    let v0 = edge_subdivision(net[0][0], net[0][1], net[0][2], net[0][3]);
    let v1 = edge_subdivision(net[1][0], net[1][1], net[1][2], net[1][3]);
    let v2 = edge_subdivision(net[2][0], net[2][1], net[2][2], net[2][3]);
    let v3 = edge_subdivision(net[3][0], net[3][1], net[3][2], net[3][3]);
    PatchGrid {
        grid_u: u0.max(u1).max(u2).max(u3),
        grid_v: v0.max(v1).max(v2).max(v3),
        edge_u: [u0, u3],
        edge_v: [v0, v3],
    }
}

/// Rasterizes a geometrically flat parallelogram patch directly with exact bilinear `(u, v)`
/// interpolation over `band_data`.
#[allow(clippy::too_many_arguments)]
fn rasterize_flat_patch_band(
    net: &[[Point; 4]; 4],
    cols: &[f64],
    n_comps: usize,
    shading: &Shading,
    functions: &[Arc<PdfFunction>],
    is_direct_rgb: bool,
    fn_cost: u64,
    band_rect: IRect,
    band_data: &mut [f32],
    budget: &Budget,
    interp_buf: &mut Vec<f64>,
    fn_buf: &mut Vec<f64>,
) -> NovaResult<u64> {
    let p00 = net[0][0];
    let p01 = net[0][3];
    let p11 = net[3][3];
    let p10 = net[3][0];

    let min_xf = p00.x.min(p01.x).min(p11.x).min(p10.x);
    let max_xf = p00.x.max(p01.x).max(p11.x).max(p10.x);
    let min_yf = p00.y.min(p01.y).min(p11.y).min(p10.y);
    let max_yf = p00.y.max(p01.y).max(p11.y).max(p10.y);

    let pad_y = ((max_yf - min_yf) * 2e-6).max(1e-5);
    let y0 = ((min_yf - 0.5 - pad_y).ceil() as i32).max(band_rect.y0);
    let y1 = ((max_yf - 0.5 + pad_y).floor() as i32).min(band_rect.y1 - 1);
    if y0 > y1 {
        return Ok(0);
    }
    let pad_x = ((max_xf - min_xf) * 2e-6).max(1e-5);
    let x0 = ((min_xf - 0.5 - pad_x).ceil() as i32).max(band_rect.x0);
    let x1 = ((max_xf - 0.5 + pad_x).floor() as i32).min(band_rect.x1 - 1);
    if x0 > x1 {
        return Ok(0);
    }

    let eu_x = p10.x - p00.x;
    let eu_y = p10.y - p00.y;
    let ev_x = p01.x - p00.x;
    let ev_y = p01.y - p00.y;
    let det = eu_x * ev_y - eu_y * ev_x;
    let area_px = ((x1 - x0 + 1) as u64).saturating_mul((y1 - y0 + 1) as u64);
    let mut work_units = area_px;
    if !det.is_finite() || det.abs() < 1e-12 {
        return Ok(work_units);
    }
    let inv_det = 1.0 / det;
    let has_fn = !functions.is_empty();
    if has_fn {
        work_units = work_units.saturating_add(area_px.saturating_mul(fn_cost));
    }

    let du_dx = ev_y * inv_det;
    let du_dy = -ev_x * inv_det;
    let dv_dx = -eu_y * inv_det;
    let dv_dy = eu_x * inv_det;

    let c00 = &cols[0..n_comps];
    let c01 = &cols[n_comps..2 * n_comps];
    let c11 = &cols[2 * n_comps..3 * n_comps];
    let c10 = &cols[3 * n_comps..4 * n_comps];

    let direct_rgb = if is_direct_rgb {
        Some([
            direct_vertex_rgb(&shading.color_space, c00)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?,
            direct_vertex_rgb(&shading.color_space, c01)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?,
            direct_vertex_rgb(&shading.color_space, c11)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?,
            direct_vertex_rgb(&shading.color_space, c10)
                .ok_or_else(|| NovaError::Color("NaN color component".into()))?,
        ])
    } else {
        None
    };

    let width = band_rect.width();
    let dx0 = (f64::from(x0) + 0.5) - p00.x;
    let dy0 = (f64::from(y0) + 0.5) - p00.y;
    let mut u_row = (dx0 * ev_y - dy0 * ev_x) * inv_det;
    let mut v_row = (eu_x * dy0 - eu_y * dx0) * inv_det;
    let x_off = (x0 - band_rect.x0) as usize;
    let span_max = x1 - x0;

    for y in y0..=y1 {
        let row_base = (y - band_rect.y0) as usize * width;
        let mut u = u_row;
        let mut v = v_row;
        if let Some(ref crgb) = direct_rgb {
            let (r00, r01, r11, r10) = (crgb[0], crgb[1], crgb[2], crgb[3]);
            for k in 0..=span_max {
                if (-1e-6..=1.0 + 1e-6).contains(&u) && (-1e-6..=1.0 + 1e-6).contains(&v) {
                    let uc = u.clamp(0.0, 1.0);
                    let vc = v.clamp(0.0, 1.0);
                    let ou = 1.0 - uc;
                    let ov = 1.0 - vc;
                    let r = (ou * (ov * r00[0] + vc * r01[0]) + uc * (ov * r10[0] + vc * r11[0]))
                        .clamp(0.0, 1.0);
                    let g = (ou * (ov * r00[1] + vc * r01[1]) + uc * (ov * r10[1] + vc * r11[1]))
                        .clamp(0.0, 1.0);
                    let b = (ou * (ov * r00[2] + vc * r01[2]) + uc * (ov * r10[2] + vc * r11[2]))
                        .clamp(0.0, 1.0);
                    let base = (row_base + x_off + k as usize) * 4;
                    band_data[base..base + 4].copy_from_slice(&[r as f32, g as f32, b as f32, 1.0]);
                }
                u += du_dx;
                v += dv_dx;
            }
        } else {
            for k in 0..=span_max {
                if (-1e-6..=1.0 + 1e-6).contains(&u) && (-1e-6..=1.0 + 1e-6).contains(&v) {
                    let uc = u.clamp(0.0, 1.0);
                    let vc = v.clamp(0.0, 1.0);
                    let ou = 1.0 - uc;
                    let ov = 1.0 - vc;
                    interp_buf.clear();
                    for c in 0..n_comps {
                        let cu0 = ov * c00[c] + vc * c01[c];
                        let cu1 = ov * c10[c] + vc * c11[c];
                        interp_buf.push(ou * cu0 + uc * cu1);
                    }
                    let rgb = if has_fn {
                        eval_shading_color(
                            &shading.color_space,
                            functions,
                            interp_buf,
                            budget,
                            fn_buf,
                        )?
                    } else {
                        shading.color_space.to_rgb(interp_buf, budget)?
                    };
                    let base = (row_base + x_off + k as usize) * 4;
                    band_data[base..base + 4].copy_from_slice(&[
                        rgb[0] as f32,
                        rgb[1] as f32,
                        rgb[2] as f32,
                        1.0,
                    ]);
                }
                u += du_dx;
                v += dv_dx;
            }
        }
        u_row += du_dy;
        v_row += dv_dy;
    }

    Ok(work_units)
}

struct VisiblePatch {
    net: [[Point; 4]; 4],
    min_y: f64,
    max_y: f64,
    grid: PatchGrid,
    col_offset: usize,
}

/// Per-thread reusable scratch buffers for zero-allocation bicubic patch tessellation.
struct PatchScratch {
    pts: Vec<Point>,
    comps: Vec<f64>,
    bv_table: Vec<[f64; 4]>,
    interp_buf: Vec<f64>,
    fn_buf: Vec<f64>,
}

impl PatchScratch {
    fn new(n_comps: usize) -> Self {
        Self {
            pts: Vec::new(),
            comps: Vec::new(),
            bv_table: Vec::new(),
            interp_buf: Vec::with_capacity(n_comps),
            fn_buf: Vec::with_capacity(8),
        }
    }
}

/// Tessellates and rasterizes a single bicubic patch into `band_data` with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn rasterize_patch_band(
    patch: &VisiblePatch,
    cols: &[f64],
    n_comps: usize,
    shading: &Shading,
    functions: &[Arc<PdfFunction>],
    is_direct_rgb: bool,
    fn_cost: u64,
    band_rect: IRect,
    band_data: &mut [f32],
    budget: &Budget,
    scratch: &mut PatchScratch,
) -> NovaResult<u64> {
    let gu = patch.grid.grid_u;
    let gv = patch.grid.grid_v;
    let net = &patch.net;

    // Fast path for geometrically flat parallelogram patch: exact bilinear (u, v) evaluation.
    if gu == 0 && gv == 0 {
        return rasterize_flat_patch_band(
            net,
            cols,
            n_comps,
            shading,
            functions,
            is_direct_rgb,
            fn_cost,
            band_rect,
            band_data,
            budget,
            &mut scratch.interp_buf,
            &mut scratch.fn_buf,
        );
    }

    let stride = gv + 1;
    let total_verts = (gu + 1) * stride;
    scratch.pts.clear();
    scratch.pts.reserve(total_verts);
    scratch.comps.clear();
    scratch.comps.reserve(total_verts * n_comps);

    scratch.bv_table.clear();
    let inv_gv = 1.0 / gv as f64;
    for iv in 0..=gv {
        scratch.bv_table.push(bernstein3(iv as f64 * inv_gv));
    }

    let c0 = &cols[0..n_comps];
    let c1 = &cols[n_comps..2 * n_comps];
    let c2 = &cols[2 * n_comps..3 * n_comps];
    let c3 = &cols[3 * n_comps..4 * n_comps];

    // Separable bicubic evaluation: collapse u-basis into 4 control points per iu row.
    let inv_gu = 1.0 / gu as f64;
    for iu in 0..=gu {
        let u = iu as f64 * inv_gu;
        let bu = bernstein3(u);
        let mut q = [Point::new(0.0, 0.0); 4];
        for j in 0..4 {
            q[j] = Point::new(
                bu[0] * net[0][j].x
                    + bu[1] * net[1][j].x
                    + bu[2] * net[2][j].x
                    + bu[3] * net[3][j].x,
                bu[0] * net[0][j].y
                    + bu[1] * net[1][j].y
                    + bu[2] * net[2][j].y
                    + bu[3] * net[3][j].y,
            );
        }
        for iv in 0..=gv {
            let v = iv as f64 * inv_gv;
            let bv = scratch.bv_table[iv];
            let sx = bv[0] * q[0].x + bv[1] * q[1].x + bv[2] * q[2].x + bv[3] * q[3].x;
            let sy = bv[0] * q[0].y + bv[1] * q[1].y + bv[2] * q[2].y + bv[3] * q[3].y;
            scratch.pts.push(Point::new(sx, sy));
            let one_u = 1.0 - u;
            let one_v = 1.0 - v;
            for k in 0..n_comps {
                let c_u0 = one_v * c0[k] + v * c1[k];
                let c_u1 = one_v * c3[k] + v * c2[k];
                scratch.comps.push(one_u * c_u0 + u * c_u1);
            }
        }
    }

    // Snap intermediate boundary vertices onto each edge's canonical polyline when the interior
    // grid is finer than that boundary edge's own canonical subdivision, eliminating T-junction
    // cracks between adjacent curved patches with different interior subdivision densities.
    let snap_edge = |pts: &mut [Point], start: usize, delta: usize, total: usize, canon: usize| {
        if canon >= total || canon == 0 {
            return;
        }
        let step = total / canon;
        let inv_step = 1.0 / step as f64;
        for m in 0..canon {
            let i0 = start + m * step * delta;
            let i1 = start + (m + 1) * step * delta;
            let a = pts[i0];
            let b = pts[i1];
            for r in 1..step {
                let t = r as f64 * inv_step;
                pts[i0 + r * delta] = Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
            }
        }
    };
    snap_edge(&mut scratch.pts, 0, stride, gu, patch.grid.edge_u[0]);
    snap_edge(&mut scratch.pts, gv, stride, gu, patch.grid.edge_u[1]);
    snap_edge(&mut scratch.pts, 0, 1, gv, patch.grid.edge_v[0]);
    snap_edge(&mut scratch.pts, gu * stride, 1, gv, patch.grid.edge_v[1]);

    let mut local_work = 0u64;
    for iu in 0..gu {
        let r0 = iu * stride;
        let r1 = (iu + 1) * stride;
        for iv in 0..gv {
            let i00 = r0 + iv;
            let i10 = r1 + iv;
            let i01 = r0 + iv + 1;
            let i11 = r1 + iv + 1;
            let v00 = Vertex {
                pt: scratch.pts[i00],
                comps: &scratch.comps[i00 * n_comps..(i00 + 1) * n_comps],
            };
            let v10 = Vertex {
                pt: scratch.pts[i10],
                comps: &scratch.comps[i10 * n_comps..(i10 + 1) * n_comps],
            };
            let v01 = Vertex {
                pt: scratch.pts[i01],
                comps: &scratch.comps[i01 * n_comps..(i01 + 1) * n_comps],
            };
            let v11 = Vertex {
                pt: scratch.pts[i11],
                comps: &scratch.comps[i11 * n_comps..(i11 + 1) * n_comps],
            };
            local_work = local_work.saturating_add(rasterize_gouraud_tri_band(
                v00,
                v10,
                v01,
                shading,
                functions,
                is_direct_rgb,
                fn_cost,
                band_rect,
                band_data,
                budget,
                &mut scratch.interp_buf,
                &mut scratch.fn_buf,
            )?);
            local_work = local_work.saturating_add(rasterize_gouraud_tri_band(
                v10,
                v11,
                v01,
                shading,
                functions,
                is_direct_rgb,
                fn_cost,
                band_rect,
                band_data,
                budget,
                &mut scratch.interp_buf,
                &mut scratch.fn_buf,
            )?);
        }
    }
    Ok(local_work)
}

#[allow(clippy::too_many_arguments)]
fn render_patch_mesh(
    shading: &Shading,
    ctm: Matrix,
    is_tensor: bool,
    bpc_coord: u8,
    bpc_comp: u8,
    bpf: u8,
    decode: &[f64],
    functions: &[Arc<PdfFunction>],
    data: &[u8],
    canvas: &mut Canvas,
    budget: &Budget,
    work: &WorkMeter,
) -> NovaResult<()> {
    validate_mesh_bits(bpc_coord, bpc_comp, Some(bpf))?;
    let n_comps = if functions.is_empty() {
        shading.color_space.num_components()
    } else {
        1
    };
    if decode.len() < 4 + 2 * n_comps {
        return Err(NovaError::Render(
            "Patch mesh Decode array too short".into(),
        ));
    }

    let dec = MeshDecoder::new(bpc_coord, bpc_comp, n_comps, decode, ctm);
    let has_fn = !functions.is_empty();
    let is_direct_rgb = !has_fn
        && budget.max_recursion_depth > 0
        && matches!(
            shading.color_space,
            ColorSpace::DeviceGray | ColorSpace::DeviceRGB
        );
    let fn_cost = if has_fn {
        evaluation_cost(functions)
    } else {
        0
    };
    let rect = canvas.rect;
    let rect_x0 = f64::from(rect.x0);
    let rect_x1 = f64::from(rect.x1);
    let rect_y0 = f64::from(rect.y0);
    let rect_y1 = f64::from(rect.y1);
    let threads = default_threads();

    const MAX_CHUNK_PATCHES: usize = 4096;
    let bytes_per_patch = size_of::<VisiblePatch>() + 4 * n_comps * size_of::<f64>();
    let chunk_cap = (budget.max_memory_bytes.min(8 << 20) / bytes_per_patch.max(1))
        .clamp(32, MAX_CHUNK_PATCHES);

    let mut chunk_patches: Vec<VisiblePatch> = Vec::new();
    let mut chunk_cols: Vec<f64> = Vec::new();
    let mut single_scratch = PatchScratch::new(n_comps);

    let flush_chunk = |patches: &mut Vec<VisiblePatch>,
                       cols: &mut Vec<f64>,
                       scratch: &mut PatchScratch,
                       canvas: &mut Canvas|
     -> NovaResult<()> {
        if patches.is_empty() {
            return Ok(());
        }
        let use_par = threads > 1 && patches.len() >= 128 && canvas.rect.height() >= 32;
        if !use_par {
            let band_rect = canvas.rect;
            let mut local_work = 0u64;
            for patch in patches.iter() {
                let pcols = &cols[patch.col_offset..patch.col_offset + 4 * n_comps];
                local_work = local_work.saturating_add(rasterize_patch_band(
                    patch,
                    pcols,
                    n_comps,
                    shading,
                    functions,
                    is_direct_rgb,
                    fn_cost,
                    band_rect,
                    &mut canvas.data,
                    budget,
                    scratch,
                )?);
                if local_work >= 65_536 {
                    work.charge(local_work)?;
                    local_work = 0;
                }
            }
            if local_work > 0 {
                work.charge(local_work)?;
            }
        } else {
            let num_bands = (threads * 2).min(canvas.rect.height() / 8).max(1);
            let bands = canvas_bands(canvas, num_bands);
            let patches_ref: &[VisiblePatch] = patches;
            let cols_ref: &[f64] = cols;
            try_par_jobs(
                bands,
                threads,
                || PatchScratch::new(n_comps),
                |scratch, (band_rect, band_data)| {
                    let by0 = f64::from(band_rect.y0) - 1.0;
                    let by1 = f64::from(band_rect.y1) + 1.0;
                    let mut local_work = 0u64;
                    for patch in patches_ref {
                        if patch.max_y < by0 || patch.min_y > by1 {
                            continue;
                        }
                        let pcols = &cols_ref[patch.col_offset..patch.col_offset + 4 * n_comps];
                        local_work = local_work.saturating_add(rasterize_patch_band(
                            patch,
                            pcols,
                            n_comps,
                            shading,
                            functions,
                            is_direct_rgb,
                            fn_cost,
                            band_rect,
                            band_data,
                            budget,
                            scratch,
                        )?);
                        if local_work >= 65_536 {
                            work.charge(local_work)?;
                            local_work = 0;
                        }
                    }
                    if local_work > 0 {
                        work.charge(local_work)?;
                    }
                    Ok(())
                },
            )?;
        }
        patches.clear();
        cols.clear();
        Ok(())
    };

    let mut br = BitReader::new(data);
    let mut prev_net: Option<[[Point; 4]; 4]> = None;
    let mut prev_cols = vec![0.0; 4 * n_comps];
    let mut cur_cols = vec![0.0; 4 * n_comps];
    let mut decode_work = 0u64;
    let total_pts = if is_tensor { 16 } else { 12 };

    while let Some(raw_flag) = br.read_bits(bpf) {
        // ISO 32000-1 Table 82: only the least significant 2 bits of the edge flag are meaningful.
        let flag = raw_flag & 0x03;
        let mut pts = [Point::new(0.0, 0.0); 16];

        if flag == 0 {
            let mut ok = true;
            for pt in pts.iter_mut().take(total_pts) {
                if let Some(p) = dec.read_point(&mut br) {
                    *pt = p;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            for c in 0..4 {
                if dec
                    .read_comps_into(&mut br, &mut cur_cols[c * n_comps..(c + 1) * n_comps])
                    .is_none()
                {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        } else if matches!(flag, 1..=3) {
            let Some(pnet) = prev_net else {
                break;
            };
            // Shared edge from previous patch (ISO 32000-1 Table 81 / 82)
            let (shared_pts, c0_idx, c1_idx) = match flag {
                1 => ([pnet[0][3], pnet[1][3], pnet[2][3], pnet[3][3]], 1, 2),
                2 => ([pnet[3][3], pnet[3][2], pnet[3][1], pnet[3][0]], 2, 3),
                _ => ([pnet[3][0], pnet[2][0], pnet[1][0], pnet[0][0]], 3, 0),
            };
            pts[0..4].copy_from_slice(&shared_pts);
            let mut ok = true;
            for pt in pts.iter_mut().take(total_pts).skip(4) {
                if let Some(p) = dec.read_point(&mut br) {
                    *pt = p;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            cur_cols[0..n_comps]
                .copy_from_slice(&prev_cols[c0_idx * n_comps..(c0_idx + 1) * n_comps]);
            cur_cols[n_comps..2 * n_comps]
                .copy_from_slice(&prev_cols[c1_idx * n_comps..(c1_idx + 1) * n_comps]);
            if dec
                .read_comps_into(&mut br, &mut cur_cols[2 * n_comps..3 * n_comps])
                .is_none()
            {
                break;
            }
            if dec
                .read_comps_into(&mut br, &mut cur_cols[3 * n_comps..4 * n_comps])
                .is_none()
            {
                break;
            }
        } else {
            break;
        }
        br.align_byte();

        let net = if is_tensor {
            let mut n = coons_to_tensor(pts[..12].try_into().unwrap());
            n[1][1] = pts[12];
            n[1][2] = pts[13];
            n[2][2] = pts[14];
            n[2][1] = pts[15];
            n
        } else {
            coons_to_tensor(pts[..12].try_into().unwrap())
        };

        prev_net = Some(net);
        prev_cols.copy_from_slice(&cur_cols);

        // Convex-hull AABB check: skip degenerate points and off-screen patches before tessellation.
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for row in &net {
            for pt in row {
                min_x = min_x.min(pt.x);
                max_x = max_x.max(pt.x);
                min_y = min_y.min(pt.y);
                max_y = max_y.max(pt.y);
            }
        }
        if !min_x.is_finite()
            || !max_x.is_finite()
            || !min_y.is_finite()
            || !max_y.is_finite()
            || (max_x - min_x < 1e-9 && max_y - min_y < 1e-9)
            || max_x < rect_x0 - 1.0
            || min_x > rect_x1 + 1.0
            || max_y < rect_y0 - 1.0
            || min_y > rect_y1 + 1.0
        {
            decode_work = decode_work.saturating_add(16 * (VERTEX_COST + n_comps as u64));
            if decode_work >= 65_536 {
                work.charge(decode_work)?;
                decode_work = 0;
            }
            continue;
        }

        let grid = patch_subdivision(&net);
        let vertices = (grid.grid_u.max(1) as u64 + 1) * (grid.grid_v.max(1) as u64 + 1);
        let tris = (grid.grid_u.max(1) as u64) * (grid.grid_v.max(1) as u64) * 2;
        decode_work = decode_work
            .saturating_add(vertices * (VERTEX_COST + n_comps as u64))
            .saturating_add(tris * 64);
        if decode_work >= 65_536 {
            work.charge(decode_work)?;
            decode_work = 0;
        }

        let col_offset = chunk_cols.len();
        chunk_cols.extend_from_slice(&cur_cols);
        chunk_patches.push(VisiblePatch {
            net,
            min_y,
            max_y,
            grid,
            col_offset,
        });
        if chunk_patches.len() >= chunk_cap {
            flush_chunk(
                &mut chunk_patches,
                &mut chunk_cols,
                &mut single_scratch,
                canvas,
            )?;
        }
    }

    if decode_work > 0 {
        work.charge(decode_work)?;
    }
    flush_chunk(
        &mut chunk_patches,
        &mut chunk_cols,
        &mut single_scratch,
        canvas,
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const REGION: IRect = IRect {
        x0: -3,
        y0: 5,
        x1: 58,
        y1: 46,
    };

    #[test]
    fn points_of_the_domain_are_as_exact_as_their_size_allows() {
        // With whole numbers, the position in the domain is a quotient that is rounded once.
        let (scale, height) = (7.0, 1009.0);
        let (sx, sy, x0, y0) = (361.0, 353.0, 643.0, 484.0);
        let page = Matrix::new(scale, 0.0, 0.0, -scale, 0.0, height);
        let turned = Matrix::new(0.0, scale, scale, 0.0, 0.0, 0.0);
        let matrix = Matrix::new(sx, 0.0, 0.0, -sy, x0, y0);
        let swapped = Matrix::new(0.0, sx, sy, 0.0, x0, y0);
        for i in 0..1000 {
            let p = Point::new(f64::from(i) + 0.5, f64::from(i * 7 % 1000) + 0.5);
            let across = |v: f64, origin: f64, size: f64| (v - origin * scale) / (size * scale);
            let up = height - p.y;
            for (matrix, ctm, x, y) in [
                (matrix, page, across(p.x, x0, sx), -across(up, y0, sy)),
                (matrix, turned, across(p.y, x0, sx), -across(p.x, y0, sy)),
                (swapped, page, across(up, y0, sx), across(p.x, x0, sy)),
                (swapped, turned, across(p.x, y0, sx), across(p.y, x0, sy)),
            ] {
                let found = FromDevice::new(matrix, ctm).unwrap().apply(p);
                // What the origin of the shading, of up to `x0` units, takes with it.
                let error = 2.0 * x0 * f64::EPSILON / sy;
                assert!((found.x - x).abs() <= error, "{p:?}: {found:?} {x}");
                assert!((found.y - y).abs() <= error, "{p:?}: {found:?} {y}");
            }
        }
    }

    #[test]
    fn rational_page_scales_avoid_double_rounding() {
        // For rational page scales `den / num`, `FromDevice` must compute `(coord * num) / den`
        // in a single IEEE-754 rounding rather than multiplying by the pre-rounded `1.0 / scale`.
        for (page_h, px_h) in [(1000.0, 992.0), (842.0, 992.0), (792.0, 1000.0)] {
            let scale = px_h / page_h;
            let h = page_h * scale;
            // Upright (0 deg), upside-down (180 deg), and 270 deg rotated page CTMs.
            let upright = Matrix::new(scale, 0.0, 0.0, -scale, 0.0, h);
            let rot180 = Matrix::new(-scale, 0.0, 0.0, scale, h, 0.0);
            let rot270 = Matrix::new(0.0, -scale, -scale, 0.0, h, h);

            let fd0 = FromDevice::new(Matrix::IDENTITY, upright).unwrap();
            let fd180 = FromDevice::new(Matrix::IDENTITY, rot180).unwrap();
            let fd270 = FromDevice::new(Matrix::IDENTITY, rot270).unwrap();
            assert!(matches!(fd0.to_shading, ToShading::AlignedExact { .. }));
            assert!(matches!(fd180.to_shading, ToShading::AlignedExact { .. }));
            assert!(matches!(fd270.to_shading, ToShading::SwappedExact { .. }));

            for i in 0..(px_h as i32) {
                let c = f64::from(i) + 0.5;
                let exact_pos = (c * page_h) / px_h;
                let exact_inv = page_h - exact_pos;
                let p = Point::new(c, c);

                let q0 = fd0.apply(p);
                assert_eq!(q0.x.to_bits(), exact_pos.to_bits(), "0deg x at {i}");
                assert_eq!(q0.y.to_bits(), exact_inv.to_bits(), "0deg y at {i}");

                let q180 = fd180.apply(p);
                assert_eq!(q180.x.to_bits(), exact_inv.to_bits(), "180deg x at {i}");
                assert_eq!(q180.y.to_bits(), exact_pos.to_bits(), "180deg y at {i}");

                let q270 = fd270.apply(p);
                assert_eq!(q270.x.to_bits(), exact_inv.to_bits(), "270deg x at {i}");
                assert_eq!(q270.y.to_bits(), exact_inv.to_bits(), "270deg y at {i}");
            }
        }

        // Non-rational or landscape-offset transforms fall back cleanly without false positives.
        let non_rational = Matrix::new(0.992, 0.0, 0.0, -0.992, 0.0, 595.2);
        let fd = FromDevice::new(Matrix::IDENTITY, non_rational).unwrap();
        assert!(matches!(fd.to_shading, ToShading::General(_)));
    }

    #[test]
    fn inverses_agree_with_the_general_formula() {
        for m in [
            Matrix::new(0.25, 0.0, 0.0, -3.0, 5.0, -7.0),
            Matrix::new(0.0, -0.5, 9.0, 0.0, 5.0, -7.0),
            Matrix::new(0.6, 0.8, -1.6, 1.2, 5.0, -7.0),
            Matrix::new(2.0, 0.0, 1.0, 4.0, 5.0, -7.0),
        ] {
            let inverse = precise_inverse(m).unwrap();
            let whole = FromDevice::new(m, m).unwrap();
            for p in [Point::new(0.0, 0.0), Point::new(-31.5, 12.25)] {
                let q = inverse.transform_point(m.transform_point(p));
                assert!((q.x - p.x).hypot(q.y - p.y) < 1e-12, "{m:?}: {q:?}");
                let q = whole.apply(m.transform_point(m.transform_point(p)));
                assert!((q.x - p.x).hypot(q.y - p.y) < 1e-12, "{m:?}: {q:?}");
            }
        }
        for (a, b, c, d) in [
            (0.0, 0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0, 5.0, 0.0),
            (1.0, 2.0, 2.0, 4.0),
            (f64::NAN, 0.0, 0.0, 1.0),
            (f64::INFINITY, 0.0, 0.0, 1.0),
            (1e-20, 0.0, 0.0, 1e-20),
        ] {
            let m = Matrix::new(a, b, c, d, 1.0, 1.0);
            assert!(precise_inverse(m).is_none(), "{m:?}");
            assert!(FromDevice::new(m, Matrix::IDENTITY).is_none(), "{m:?}");
            assert!(FromDevice::new(Matrix::IDENTITY, m).is_none(), "{m:?}");
        }
    }

    fn program(code: &str, outputs: usize) -> Arc<PdfFunction> {
        let domain = vec![(0.0, 50.0), (0.0, 50.0)];
        let range = vec![(0.0, 1.0); outputs];
        let f = PostScriptFunction::parse(domain, range, code.as_bytes()).unwrap();
        Arc::new(PdfFunction::PostScript(f))
    }

    fn shading(color_space: ColorSpace, functions: Vec<Arc<PdfFunction>>) -> Shading {
        Shading {
            color_space,
            background: None,
            bbox: None,
            kind: ShadingKind::FunctionBased {
                domain: [0.0, 50.0, 0.0, 50.0],
                matrix: Matrix::new(0.9, 0.2, -0.1, 1.1, 1.5, -2.0),
                functions,
            },
            ramps: Ramps::default(),
        }
    }

    fn render(shading: &Shading, through: &[&CoverageMask]) -> NovaResult<Vec<f32>> {
        let work = WorkMeter::default();
        let budget = Budget::default();
        let ctm = Matrix::new(1.0, 0.1, 0.0, 1.0, 0.25, 0.0);
        render_shading(shading, ctm, REGION, through, false, &budget, &work).map(|c| c.data)
    }

    /// What each pixel should be, evaluated point by point.
    fn expected(shading: &Shading) -> Vec<f32> {
        let ShadingKind::FunctionBased {
            domain,
            matrix,
            functions,
        } = &shading.kind
        else {
            unreachable!()
        };
        let budget = Budget::default();
        let ctm = Matrix::new(1.0, 0.1, 0.0, 1.0, 0.25, 0.0);
        let inverse = ctm.invert().unwrap().concat(matrix.invert().unwrap());
        // Enough to have 128 of them across the domain, which takes some 50 pixels.
        const SIDE: usize = 3;
        let is_inside = |p: Point| {
            (domain[0]..=domain[1]).contains(&p.x) && (domain[2]..=domain[3]).contains(&p.y)
        };
        let mut out = Vec::new();
        for y in REGION.y0..REGION.y1 {
            for x in REGION.x0..REGION.x1 {
                let place = |dx: f64, dy: f64| {
                    let p = Point::new(f64::from(x) + dx, f64::from(y) + dy);
                    inverse.transform_point(p)
                };
                if !is_inside(place(0.5, 0.5)) {
                    out.extend([0.0; 4]);
                    continue;
                }
                let at = |k: usize| (k as f64 + 0.5) / SIDE as f64;
                let (mut sum, mut count) = ([0.0; 3], 0.0);
                for k in 0..SIDE * SIDE {
                    let p = place(at(k % SIDE), at(k / SIDE));
                    if !is_inside(p) {
                        continue;
                    }
                    let mut comps = Vec::new();
                    for f in functions {
                        let mut values = vec![0.0; f.num_outputs()];
                        f.eval(&[p.x, p.y], &mut values, &budget).unwrap();
                        comps.extend(values);
                    }
                    let rgb = shading.color_space.to_rgb(&comps, &budget).unwrap();
                    sum.iter_mut().zip(rgb).for_each(|(s, c)| *s += c);
                    count += 1.0;
                }
                out.extend(sum.map(|c| (c / count) as f32));
                out.push(1.0);
            }
        }
        out
    }

    #[test]
    fn batches_match_pixels_evaluated_one_by_one() {
        let waves = "{ 2 copy mul sin 2 div 0.5 add 3 1 roll 50 div exch 50 div }";
        let branches =
            "{ 2 copy gt { exch } if 50 div exch dup 20 lt { 40 div } { pop 0.25 } ifelse 0.5 }";
        let four = "{ 50 div exch 50 div 2 copy mul 3 copy add add 3 div }";
        let cases = [
            shading(ColorSpace::DeviceRGB, vec![program(waves, 3)]),
            shading(ColorSpace::DeviceRGB, vec![program(branches, 3)]),
            shading(ColorSpace::DeviceCMYK, vec![program(four, 4)]),
            shading(ColorSpace::DeviceGray, vec![program("{ mul 2500 div }", 1)]),
            // One function per component.
            shading(
                ColorSpace::DeviceRGB,
                vec![
                    program("{ add 100 div }", 1),
                    program("{ pop 50 div }", 1),
                    program("{ 2 copy gt { pop } { exch pop } ifelse 50 div }", 1),
                ],
            ),
        ];
        for (i, case) in cases.iter().enumerate() {
            let ShadingKind::FunctionBased { functions, .. } = &case.kind else {
                unreachable!()
            };
            assert!(Programs::new(functions).is_some(), "case {i}");
            let expected = expected(case);
            assert!(expected.iter().any(|v| *v > 0.0 && *v < 1.0), "case {i}");
            let found = render(case, &[]).unwrap();
            assert_eq!(found.len(), expected.len());
            let is_close = found
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 1e-6);
            assert!(is_close, "case {i}");
        }
    }

    #[test]
    fn moderate_function_shadings_sample_across_the_pixel() {
        let mut waves = shading(
            ColorSpace::DeviceGray,
            vec![program("{ pop 360 mul cos 1 add 2 div }", 1)],
        );
        if let ShadingKind::FunctionBased { matrix, domain, .. } = &mut waves.kind {
            *matrix = Matrix::IDENTITY;
            *domain = [0.0, 256.0, 0.0, 256.0];
        }
        let canvas = render_shading(
            &waves,
            Matrix::IDENTITY,
            REGION,
            &[],
            false,
            &Budget::default(),
            &WorkMeter::default(),
        )
        .unwrap();
        // All pixel centres are black, but a full period averages to gray.
        assert!((canvas.pixel(3, 8)[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn small_shadings_have_their_average_colour() {
        for (size, side) in [
            ((3.0, 2.0), 8),
            ((40.0, 1.0), 4),
            ((127.0, 5.0), 2),
            ((128.0, 5.0), 1),
            ((1e30, 1.0), 1),
            ((0.0, 0.0), 1),
            ((f64::NAN, f64::NAN), 1),
        ] {
            assert_eq!(SampleGrid::new(size), SampleGrid(side), "{size:?}");
        }
        // Many black and white stripes in a square of four pixels, which are gray from here. The
        // centres of all of them are in white ones.
        let code = "{ pop 0.32 mul 0.25 add dup floor sub 0.5 lt { 1 } { 0 } ifelse }";
        let mut stripes = shading(ColorSpace::DeviceGray, vec![program(code, 1)]);
        if let ShadingKind::FunctionBased { matrix, .. } = &mut stripes.kind {
            *matrix = Matrix::new(0.08, 0.0, 0.0, 0.08, 2.0, 7.0);
        }
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let ctm = Matrix::IDENTITY;
        let canvas = render_shading(&stripes, ctm, REGION, &[], false, &budget, &work).unwrap();
        assert_eq!(canvas.pixel(1, 8), [0.0; 4]);
        for (x, y) in [(2, 7), (5, 10), (3, 8)] {
            let [r, g, b, a] = canvas.pixel(x, y);
            assert!(r == g && g == b && a == 1.0);
            assert!((0.45..0.55).contains(&r), "{r} at {x} {y}");
        }
        // Only the pixels of the square are evaluated more than once.
        let evaluations = 36 * 64 + REGION.area() as u64;
        let ShadingKind::FunctionBased { functions, .. } = &stripes.kind else {
            unreachable!()
        };
        let most = evaluations * evaluation_cost(functions) + REGION.area() as u64 * 4;
        assert!(work.used() <= most, "{} > {most}", work.used());
    }

    #[test]
    fn points_that_fail_beside_the_centres_do_not_matter() {
        // Divides by zero in the first eighth of each pixel.
        let code = "{ pop dup floor sub 0.125 lt { 1 0 idiv } { 0.5 } ifelse }";
        let mut case = shading(ColorSpace::DeviceGray, vec![program(code, 1)]);
        if let ShadingKind::FunctionBased { matrix, domain, .. } = &mut case.kind {
            *matrix = Matrix::new(1.0, 0.0, 0.0, 1.0, 2.0, 7.0);
            *domain = [0.0, 5.0, 0.0, 5.0];
        }
        let (budget, work) = (Budget::default(), WorkMeter::default());
        let ctm = Matrix::IDENTITY;
        let canvas = render_shading(&case, ctm, REGION, &[], false, &budget, &work).unwrap();
        assert_eq!(canvas.pixel(4, 9), [0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn other_functions_are_evaluated_one_by_one() {
        let two = program("{ 50 div exch 50 div }", 2);
        // More than one output each: not something the batches accept.
        assert!(Programs::new(&[Arc::clone(&two), two]).is_none());
        let five = program("{ 50 div exch 50 div 0 0 0 }", 5);
        assert!(Programs::new(&[five]).is_none());
    }

    #[test]
    fn hidden_pixels_are_neither_evaluated_nor_charged() {
        // Divides by zero on the left part.
        let code = "{ pop dup 20 lt { pop 1 0 idiv } { 50 div } ifelse }";
        let case = shading(ColorSpace::DeviceGray, vec![program(code, 1)]);
        assert!(render(&case, &[]).is_err());

        let max = usize::MAX;
        let mut right = CoverageMask::filled(REGION, 0.0, max).unwrap();
        let mut top = CoverageMask::filled(REGION, 1.0, max).unwrap();
        let width = REGION.width();
        for (i, (a, b)) in right.alpha.iter_mut().zip(&mut top.alpha).enumerate() {
            *a = if i % width > 40 { 0.5 } else { 0.0 };
            *b = if i / width < 10 { 1.0 } else { 0.0 };
        }
        let data = render(&case, &[&right, &top]).unwrap();
        for (i, px) in data.chunks_exact(4).enumerate() {
            let seen = i % width > 40 && i / width < 10;
            assert!(seen || px == [0.0; 4], "pixel {i}");
        }
        assert!(data.iter().any(|v| *v > 0.0));

        let charged = |through: &[&CoverageMask]| {
            let ShadingKind::FunctionBased { functions, .. } = &case.kind else {
                unreachable!()
            };
            let work = WorkMeter::default();
            let mut canvas = Canvas::transparent(REGION, max).unwrap();
            Pixels::new(&mut canvas, through, functions, &work).unwrap();
            work.used()
        };
        let seen = (width as u64 - 41) * 10;
        assert_eq!(
            charged(&[&right, &top]) * REGION.area() as u64,
            charged(&[]) * seen
        );
    }

    #[test]
    fn the_first_row_that_fails_gives_the_error() {
        let functions = [program("{ add 100 div }", 1)];
        for _ in 0..50 {
            let work = WorkMeter::default();
            let mut canvas = Canvas::transparent(REGION, usize::MAX).unwrap();
            let mut pixels = Pixels::new(&mut canvas, &[], &functions, &work).unwrap();
            // As if it were expensive, to use every thread.
            pixels.effort = u64::MAX;
            let result = pixels.paint(
                || (),
                |(), points, _| match points[0].y {
                    y if y > 20.0 => Err(NovaError::Function(format!("row {y}"))),
                    _ => Ok(()),
                },
            );
            assert!(format!("{:?}", result.unwrap_err()).contains("row 20.5"));
        }
    }

    /// Lattice of black vertices with coordinates and components of one bit.
    fn lattice(vertices_per_row: u32, data: Vec<u8>) -> Shading {
        Shading {
            kind: ShadingKind::LatticeGouraud {
                bits_per_coordinate: 1,
                bits_per_component: 1,
                vertices_per_row,
                decode: [0.0, 50.0]
                    .repeat(2)
                    .into_iter()
                    .chain([0.0, 1.0].repeat(3))
                    .collect(),
                functions: Vec::new(),
                data,
            },
            ..shading(ColorSpace::DeviceRGB, Vec::new())
        }
    }

    #[test]
    fn rows_of_a_lattice_have_to_fit_in_memory() {
        const VERTICES: u32 = 100_000;
        let budget = |max_memory_bytes| Budget {
            max_memory_bytes,
            ..Budget::default()
        };
        let render = |shading: &Shading, max_memory_bytes, limit| {
            let work = WorkMeter::new(limit);
            let budget = budget(max_memory_bytes);
            let m = Matrix::IDENTITY;
            render_shading(shading, m, REGION, &[], false, &budget, &work).map(|c| c.data)
        };
        // Five bits for each vertex in the stream, and 40 bytes in memory.
        let two_rows = vec![0; VERTICES as usize * 2 * 5 / 8];
        let case = lattice(VERTICES, two_rows.clone());
        for (bytes, limit, fits) in [
            (8_000_000, u64::MAX, true),
            (7_999_999, u64::MAX, false),
            // Decoding takes work, even if nothing is seen.
            (8_000_000, 500_000, false),
        ] {
            let result = render(&case, bytes, limit);
            let is_limit = matches!(result, Err(NovaError::LimitExceeded(_)));
            assert_eq!(
                (result.is_ok(), is_limit),
                (fits, !fits),
                "{bytes}, {limit}"
            );
        }
        // There is nothing to paint without two rows, and no need of memory to know it.
        for (count, data) in [
            (VERTICES, two_rows[1..].to_vec()),
            (u32::MAX, two_rows),
            (2, Vec::new()),
        ] {
            let data = render(&lattice(count, data), 1 << 20, 20_000).unwrap();
            assert!(data.iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn lattices_cover_the_area_between_their_rows() {
        // Corners (0, 0), (50, 0), (0, 50), (50, 50): red, green, red, green.
        let bits = "00100 10010 01100 11010 0000";
        let bits: Vec<u8> = bits
            .bytes()
            .filter(|b| *b != b' ')
            .map(|b| b - b'0')
            .collect();
        let data = bits
            .chunks(8)
            .map(|b| b.iter().fold(0, |n, b| n << 1 | b))
            .collect();
        let work = WorkMeter::default();
        let (m, budget) = (Matrix::IDENTITY, Budget::default());
        let canvas = render_shading(&lattice(2, data), m, REGION, &[], false, &budget, &work);
        let data = canvas.unwrap().data;
        for (i, px) in data.chunks_exact(4).enumerate() {
            let x = REGION.x0 + (i % REGION.width()) as i32;
            let t = (x as f32 + 0.5) / 50.0;
            let expected = match (0.0..1.0).contains(&t) {
                true => [1.0 - t, t, 0.0, 1.0],
                false => [0.0; 4],
            };
            let is_near = px.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-5);
            assert!(is_near, "{px:?} instead of {expected:?}");
        }
    }

    #[test]
    fn parallel_lattice_matches_expected_gradient_in_both_orientations() {
        // 80x80 lattice (6,241 quads > 4,096 threshold) exercising the parallel band path
        // for both horizontal and 90-degree rotated (vertical row) orientations.
        const N: usize = 80;
        let mut data = Vec::with_capacity(N * N * 7);
        for row in 0..N {
            let y_u16 = ((row * 65535) / (N - 1)) as u16;
            for col in 0..N {
                let x_u16 = ((col * 65535) / (N - 1)) as u16;
                let r = ((col * 255) / (N - 1)) as u8;
                let g = ((row * 255) / (N - 1)) as u8;
                data.extend_from_slice(&x_u16.to_be_bytes());
                data.extend_from_slice(&y_u16.to_be_bytes());
                data.extend_from_slice(&[r, g, 0]);
            }
        }
        let s = Shading {
            kind: ShadingKind::LatticeGouraud {
                bits_per_coordinate: 16,
                bits_per_component: 8,
                vertices_per_row: N as u32,
                decode: vec![0.0, 64.0, 0.0, 64.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                functions: Vec::new(),
                data,
            },
            ..shading(ColorSpace::DeviceRGB, Vec::new())
        };
        let region = IRect::new(0, 0, 64, 64);
        let budget = Budget::default();
        // Horizontal rows: r increases with x, g increases with y.
        let horiz = render_shading(
            &s,
            Matrix::IDENTITY,
            region,
            &[],
            false,
            &budget,
            &WorkMeter::default(),
        )
        .unwrap();
        // 90-degree swapped rows: rows run vertically across every horizontal band.
        let swapped = Matrix::new(0.0, 1.0, 1.0, 0.0, 0.0, 0.0);
        let vert = render_shading(
            &s,
            swapped,
            region,
            &[],
            false,
            &budget,
            &WorkMeter::default(),
        )
        .unwrap();
        for y in 0..64i32 {
            for x in 0..64i32 {
                let ph = horiz.pixel(x, y);
                let pv = vert.pixel(y, x);
                assert_eq!(ph[3], 1.0, "hole at ({x}, {y})");
                assert_eq!(pv[3], 1.0, "hole in swapped at ({y}, {x})");
                let er = (x as f32 + 0.5) / 64.0;
                let eg = (y as f32 + 0.5) / 64.0;
                assert!((ph[0] - er).abs() < 0.02 && (ph[1] - eg).abs() < 0.02);
                assert!((pv[0] - er).abs() < 0.02 && (pv[1] - eg).abs() < 0.02);
            }
        }
    }

    #[test]
    fn flat_coons_patch_bilinear_matches_exact_formula() {
        // Flat square [0, 40] x [0, 40] with twisted corner colors (r, g, r, g)
        // plus degenerate zero-size patches that must be skipped without affecting output.
        let encode_pt = |x: f64, y: f64, out: &mut Vec<u8>| {
            let ux = (x / 40.0 * 65535.0).round() as u16;
            let uy = (y / 40.0 * 65535.0).round() as u16;
            out.extend_from_slice(&ux.to_be_bytes());
            out.extend_from_slice(&uy.to_be_bytes());
        };
        let mut data = Vec::new();
        // Degenerate zero-area patch first.
        data.push(0);
        for _ in 0..12 {
            encode_pt(10.0, 10.0, &mut data);
        }
        data.extend_from_slice(&[255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255]);
        // Flat square patch covering [0, 40]^2.
        data.push(0);
        let pts = [
            (0.0, 0.0),
            (0.0, 40.0 / 3.0),
            (0.0, 80.0 / 3.0),
            (0.0, 40.0),
            (40.0 / 3.0, 40.0),
            (80.0 / 3.0, 40.0),
            (40.0, 40.0),
            (40.0, 80.0 / 3.0),
            (40.0, 40.0 / 3.0),
            (40.0, 0.0),
            (80.0 / 3.0, 0.0),
            (40.0 / 3.0, 0.0),
        ];
        for (x, y) in pts {
            encode_pt(x, y, &mut data);
        }
        // c00 = red, c01 = green, c11 = red, c10 = green
        data.extend_from_slice(&[255, 0, 0, 0, 255, 0, 255, 0, 0, 0, 255, 0]);
        let s = Shading {
            kind: ShadingKind::CoonsPatch {
                bits_per_coordinate: 16,
                bits_per_component: 8,
                bits_per_flag: 8,
                decode: vec![0.0, 40.0, 0.0, 40.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                functions: Vec::new(),
                data,
            },
            ..shading(ColorSpace::DeviceRGB, Vec::new())
        };
        let region = IRect::new(0, 0, 40, 40);
        let canvas = render_shading(
            &s,
            Matrix::IDENTITY,
            region,
            &[],
            false,
            &Budget::default(),
            &WorkMeter::default(),
        )
        .unwrap();
        for y in 0..40i32 {
            for x in 0..40i32 {
                let u = (x as f32 + 0.5) / 40.0;
                let v = (y as f32 + 0.5) / 40.0;
                let expected_r = (1.0 - u) * (1.0 - v) + u * v;
                let expected_g = (1.0 - u) * v + u * (1.0 - v);
                let px = canvas.pixel(x, y);
                assert!((px[0] - expected_r).abs() < 1e-4, "({x},{y}): {px:?}");
                assert!((px[1] - expected_g).abs() < 1e-4, "({x},{y}): {px:?}");
                assert_eq!(px[3], 1.0);
            }
        }
    }

    #[test]
    fn curved_coons_patch_seam_is_watertight() {
        // Verify edge_subdivision is bit-for-bit symmetric under control-point reversal.
        let c = [
            Point::new(0.0, 40.0),
            Point::new(26.0, 45.0),
            Point::new(54.0, 35.0),
            Point::new(80.0, 40.0),
        ];
        assert_eq!(
            edge_subdivision(c[0], c[1], c[2], c[3]),
            edge_subdivision(c[3], c[2], c[1], c[0])
        );

        // Two adjacent curved Coons patches sharing an S-shaped boundary curve `c`.
        // Patch 1 has a straight bottom edge; Patch 2 has a strongly folded top edge so the two
        // patches choose DIFFERENT interior subdivision counts (forcing canonical edge snapping).
        let encode_pt = |p: Point, out: &mut Vec<u8>| {
            let ux = (p.x / 80.0 * 65535.0).round().clamp(0.0, 65535.0) as u16;
            let uy = (p.y / 80.0 * 65535.0).round().clamp(0.0, 65535.0) as u16;
            out.extend_from_slice(&ux.to_be_bytes());
            out.extend_from_slice(&uy.to_be_bytes());
        };
        let p1_pts = [
            // C1 (left): (0,0) -> (0,40)
            Point::new(0.0, 0.0),
            Point::new(0.0, 13.0),
            Point::new(0.0, 27.0),
            c[0],
            // D2 (shared top): c[0] -> c[3]
            c[1],
            c[2],
            c[3],
            // C2 reversed (right): (80,40) -> (80,0)
            Point::new(80.0, 27.0),
            Point::new(80.0, 13.0),
            Point::new(80.0, 0.0),
            // D1 reversed (straight bottom): (80,0) -> (0,0)
            Point::new(53.0, 0.0),
            Point::new(27.0, 0.0),
        ];
        let p2_pts = [
            // C1 (left): (0,40) -> (0,80)
            c[0],
            Point::new(0.0, 53.0),
            Point::new(0.0, 67.0),
            Point::new(0.0, 80.0),
            // D2 (strongly curved top to force a finer interior grid than Patch 1)
            Point::new(75.0, 78.0),
            Point::new(5.0, 78.0),
            Point::new(80.0, 80.0),
            // C2 reversed (right): (80,80) -> (80,40)
            Point::new(80.0, 67.0),
            Point::new(80.0, 53.0),
            c[3],
            // D1 reversed (shared bottom): c[3] -> c[0]
            c[2],
            c[1],
        ];
        let g1 = patch_subdivision(&coons_to_tensor(&p1_pts));
        let g2 = patch_subdivision(&coons_to_tensor(&p2_pts));
        assert_ne!(
            g1.grid_u, g2.grid_u,
            "test should exercise mismatched grid_u"
        );
        assert_eq!(
            g1.edge_u[1], g2.edge_u[0],
            "shared edge must have equal canonical count"
        );

        let mut data = Vec::new();
        for pts in [&p1_pts, &p2_pts] {
            data.push(0);
            for &p in pts {
                encode_pt(p, &mut data);
            }
            data.extend_from_slice(&[64, 96, 192, 64, 96, 192, 64, 96, 192, 64, 96, 192]);
        }
        let s = Shading {
            kind: ShadingKind::CoonsPatch {
                bits_per_coordinate: 16,
                bits_per_component: 8,
                bits_per_flag: 8,
                decode: vec![0.0, 80.0, 0.0, 80.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                functions: Vec::new(),
                data,
            },
            ..shading(ColorSpace::DeviceRGB, Vec::new())
        };
        let region = IRect::new(0, 0, 80, 80);
        let canvas = render_shading(
            &s,
            Matrix::IDENTITY,
            region,
            &[],
            false,
            &Budget::default(),
            &WorkMeter::default(),
        )
        .unwrap();
        // Every interior pixel across the curved seam [y in 15..65, x in 2..78] must be opaque.
        let mut holes = 0usize;
        for y in 15..65i32 {
            for x in 2..78i32 {
                if canvas.pixel(x, y)[3] < 1.0 {
                    holes += 1;
                }
            }
        }
        assert_eq!(
            holes, 0,
            "found {holes} pinhole cracks along curved Coons patch seam"
        );
    }
}
