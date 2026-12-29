//! PDF Shadings (ISO 32000-1 §8.7.4.5):
//! - Type 1: Function-based shading
//! - Type 2: Axial (linear) shading
//! - Type 3: Radial shading
//! - Type 4: Free-form Gouraud-shaded triangle mesh
//! - Type 5: Lattice-form Gouraud-shaded triangle mesh, which only keeps two rows of vertices
//! - Type 6: Coons patch mesh
//! - Type 7: Tensor-product patch mesh

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use nova_color::space::ColorSpace;
use nova_core::path::{FillRule, Path};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_ps::{PdfFunction, PostScriptFunction, PsInstr, PsOp};

use crate::gradient::Ramps;
use crate::pool::par_jobs;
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
            let grid = SampleGrid::new(size);
            pixels.charge_samples(grid, size, functions, work)?;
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
        pixels.effort = seen.saturating_mul(evaluation_cost(functions));
        work.charge(pixels.effort)?;
        Ok(pixels)
    }

    /// Charges the evaluation of `functions` at the points of `grid` in the pixels of a domain of
    /// `size`, besides their centres.
    fn charge_samples(
        &mut self,
        grid: SampleGrid,
        size: (f64, f64),
        functions: &[Arc<PdfFunction>],
        work: &WorkMeter,
    ) -> NovaResult<()> {
        if grid.0 > 1 {
            let most = ((size.0 + 2.0) * (size.1 + 2.0)).ceil() as u64;
            let points = most.min(self.canvas.rect.area() as u64) * (grid.0 * grid.0) as u64;
            let effort = points.saturating_mul(evaluation_cost(functions));
            work.charge(effort)?;
            self.effort = self.effort.saturating_add(effort);
        }
        Ok(())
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
        let failure: Mutex<Option<(i32, NovaError)>> = Mutex::new(None);
        let failed_before = |y: i32| {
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

    fn remaining_bits(&self) -> usize {
        self.data
            .len()
            .saturating_mul(8)
            .saturating_sub(self.bit_pos)
    }

    fn read_bits(&mut self, count: u8) -> Option<u32> {
        let count = count as usize;
        if count == 0 || count > 32 || count > self.remaining_bits() {
            return None;
        }
        let mut val = 0u32;
        let mut rem = count;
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

    fn align_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }
}

fn decode_val(raw: u32, bits: u8, dmin: f64, dmax: f64) -> f64 {
    let denom = if bits == 32 {
        u32::MAX as f64
    } else {
        ((1u64 << bits) - 1) as f64
    };
    if denom <= 0.0 {
        dmin
    } else {
        dmin + (f64::from(raw) / denom) * (dmax - dmin)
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

#[derive(Debug, Clone)]
struct MeshVertex {
    pt: Point,       // device space
    comps: Vec<f64>, // shading space color components (or 1D function parameter t)
}

impl MeshVertex {
    fn view(&self) -> Vertex<'_> {
        Vertex {
            pt: self.pt,
            comps: &self.comps,
        }
    }
}

/// A [`MeshVertex`] stored anywhere.
#[derive(Clone, Copy)]
struct Vertex<'a> {
    pt: Point,
    comps: &'a [f64],
}

/// Row of vertices of a lattice, with the components of all of them together.
struct LatticeRow {
    points: Vec<Point>,
    comps: Vec<f64>,
    n_comps: usize,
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
        }
    }

    /// Replaces the row by the next one. `None` if the data end before.
    fn read(
        &mut self,
        br: &mut BitReader<'_>,
        vertices: usize,
        (bpc_coord, bpc_comp): (u8, u8),
        decode: &[f64],
        ctm: Matrix,
    ) -> Option<()> {
        self.points.clear();
        self.comps.clear();
        for _ in 0..vertices {
            self.points.push(read_point(br, bpc_coord, decode, ctm)?);
            read_comps_to(br, bpc_comp, self.n_comps, decode, &mut self.comps)?;
        }
        Some(())
    }

    fn vertex(&self, i: usize) -> Vertex<'_> {
        Vertex {
            pt: self.points[i],
            comps: &self.comps[i * self.n_comps..(i + 1) * self.n_comps],
        }
    }
}

fn read_point(br: &mut BitReader<'_>, bpc_coord: u8, decode: &[f64], ctm: Matrix) -> Option<Point> {
    let rx = br.read_bits(bpc_coord)?;
    let ry = br.read_bits(bpc_coord)?;
    let x = decode_val(rx, bpc_coord, decode[0], decode[1]);
    let y = decode_val(ry, bpc_coord, decode[2], decode[3]);
    Some(ctm.transform_point(Point::new(x, y)))
}

fn read_comps(
    br: &mut BitReader<'_>,
    bpc_comp: u8,
    n_comps: usize,
    decode: &[f64],
) -> Option<Vec<f64>> {
    let mut comps = Vec::with_capacity(n_comps);
    read_comps_to(br, bpc_comp, n_comps, decode, &mut comps)?;
    Some(comps)
}

/// Adds the components of a vertex to `out`.
fn read_comps_to(
    br: &mut BitReader<'_>,
    bpc_comp: u8,
    n_comps: usize,
    decode: &[f64],
    out: &mut Vec<f64>,
) -> Option<()> {
    for i in 0..n_comps {
        let raw = br.read_bits(bpc_comp)?;
        let dmin = decode[4 + i * 2];
        let dmax = decode[4 + i * 2 + 1];
        out.push(decode_val(raw, bpc_comp, dmin, dmax));
    }
    Some(())
}

/// Rasterizes a single Gouraud-shaded triangle over what is already in `canvas` (painter's order).
#[allow(clippy::too_many_arguments)]
fn rasterize_gouraud_tri(
    v0: Vertex<'_>,
    v1: Vertex<'_>,
    v2: Vertex<'_>,
    shading: &Shading,
    functions: &[Arc<PdfFunction>],
    canvas: &mut Canvas,
    budget: &Budget,
    work: &WorkMeter,
    interp_buf: &mut Vec<f64>,
    fn_buf: &mut Vec<f64>,
) -> NovaResult<()> {
    let rect = canvas.rect;
    let min_x = v0.pt.x.min(v1.pt.x).min(v2.pt.x).floor() as i32;
    let max_x = v0.pt.x.max(v1.pt.x).max(v2.pt.x).ceil() as i32;
    let min_y = v0.pt.y.min(v1.pt.y).min(v2.pt.y).floor() as i32;
    let max_y = v0.pt.y.max(v1.pt.y).max(v2.pt.y).ceil() as i32;

    let x0 = min_x.max(rect.x0);
    let x1 = max_x.min(rect.x1 - 1);
    let y0 = min_y.max(rect.y0);
    let y1 = max_y.min(rect.y1 - 1);
    let area_px = IRect::new(x0, y0, x1.saturating_add(1), y1.saturating_add(1)).area();
    work.charge(64 + area_px as u64)?;
    if x0 > x1 || y0 > y1 {
        return Ok(());
    }

    let area =
        (v1.pt.x - v0.pt.x) * (v2.pt.y - v0.pt.y) - (v2.pt.x - v0.pt.x) * (v1.pt.y - v0.pt.y);
    if !area.is_finite() || area.abs() < 1e-12 {
        return Ok(());
    }
    let inv_area = 1.0 / area;
    let n_comps = v0.comps.len();
    let has_fn = !functions.is_empty();
    if has_fn {
        work.charge((area_px as u64).saturating_mul(evaluation_cost(functions)))?;
    }

    // Fast path when no shading function: preconvert vertex RGBs once (exact for linear color spaces).
    let direct_rgb = if !has_fn
        && matches!(
            shading.color_space,
            ColorSpace::DeviceGray | ColorSpace::DeviceRGB
        ) {
        Some([
            shading.color_space.to_rgb(v0.comps, budget)?,
            shading.color_space.to_rgb(v1.comps, budget)?,
            shading.color_space.to_rgb(v2.comps, budget)?,
        ])
    } else {
        None
    };

    for y in y0..=y1 {
        let py = f64::from(y) + 0.5;
        for x in x0..=x1 {
            let px = f64::from(x) + 0.5;
            let w0 = ((v1.pt.x - px) * (v2.pt.y - py) - (v2.pt.x - px) * (v1.pt.y - py)) * inv_area;
            let w1 = ((v2.pt.x - px) * (v0.pt.y - py) - (v0.pt.x - px) * (v2.pt.y - py)) * inv_area;
            let w2 = 1.0 - w0 - w1;

            if w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6 {
                continue;
            }
            let rgb = if let Some(ref vrgb) = direct_rgb {
                [
                    (w0 * vrgb[0][0] + w1 * vrgb[1][0] + w2 * vrgb[2][0]).clamp(0.0, 1.0),
                    (w0 * vrgb[0][1] + w1 * vrgb[1][1] + w2 * vrgb[2][1]).clamp(0.0, 1.0),
                    (w0 * vrgb[0][2] + w1 * vrgb[1][2] + w2 * vrgb[2][2]).clamp(0.0, 1.0),
                ]
            } else {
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

            let base = ((y - rect.y0) as usize * rect.width() + (x - rect.x0) as usize) * 4;
            canvas.data[base..base + 4].copy_from_slice(&[
                rgb[0] as f32,
                rgb[1] as f32,
                rgb[2] as f32,
                1.0,
            ]);
        }
    }
    Ok(())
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

    let mut br = BitReader::new(data);
    let mut v_a: Option<MeshVertex> = None;
    let mut v_b: Option<MeshVertex> = None;
    let mut v_c: Option<MeshVertex> = None;
    let mut interp_buf = Vec::with_capacity(n_comps);
    let mut fn_buf = Vec::with_capacity(8);

    while let Some(flag) = br.read_bits(bpf) {
        let Some(pt) = read_point(&mut br, bpc_coord, decode, ctm) else {
            break;
        };
        let Some(comps) = read_comps(&mut br, bpc_comp, n_comps, decode) else {
            break;
        };
        br.align_byte();
        work.charge(VERTEX_COST + n_comps as u64)?;
        let v = MeshVertex { pt, comps };
        match flag {
            0 => {
                // Start new free triangle (read two more vertices)
                let Some(f1) = br.read_bits(bpf) else { break };
                let _ = f1;
                let Some(pt1) = read_point(&mut br, bpc_coord, decode, ctm) else {
                    break;
                };
                let Some(c1) = read_comps(&mut br, bpc_comp, n_comps, decode) else {
                    break;
                };
                br.align_byte();
                let Some(f2) = br.read_bits(bpf) else { break };
                let _ = f2;
                let Some(pt2) = read_point(&mut br, bpc_coord, decode, ctm) else {
                    break;
                };
                let Some(c2) = read_comps(&mut br, bpc_comp, n_comps, decode) else {
                    break;
                };
                br.align_byte();
                let v1 = MeshVertex { pt: pt1, comps: c1 };
                let v2 = MeshVertex { pt: pt2, comps: c2 };
                rasterize_gouraud_tri(
                    v.view(),
                    v1.view(),
                    v2.view(),
                    shading,
                    functions,
                    canvas,
                    budget,
                    work,
                    &mut interp_buf,
                    &mut fn_buf,
                )?;
                v_a = Some(v);
                v_b = Some(v1);
                v_c = Some(v2);
            }
            1 => {
                if let (Some(vb), Some(vc)) = (v_b.clone(), v_c.clone()) {
                    rasterize_gouraud_tri(
                        vb.view(),
                        vc.view(),
                        v.view(),
                        shading,
                        functions,
                        canvas,
                        budget,
                        work,
                        &mut interp_buf,
                        &mut fn_buf,
                    )?;
                    v_a = Some(vb);
                    v_b = Some(vc);
                    v_c = Some(v);
                }
            }
            2 => {
                if let (Some(va), Some(vc)) = (v_a.clone(), v_c.clone()) {
                    rasterize_gouraud_tri(
                        va.view(),
                        vc.view(),
                        v.view(),
                        shading,
                        functions,
                        canvas,
                        budget,
                        work,
                        &mut interp_buf,
                        &mut fn_buf,
                    )?;
                    v_b = Some(vc);
                    v_c = Some(v);
                }
            }
            _ => break,
        }
    }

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
    let bytes = LatticeRow::bytes(vpr, n_comps).and_then(|row| row.checked_mul(2));
    if bytes.is_none_or(|bytes| bytes > budget.max_memory_bytes) {
        return Err(NovaError::LimitExceeded(
            "mesh rows need too much memory".into(),
        ));
    }

    let mut br = BitReader::new(data);
    let bits = (bpc_coord, bpc_comp);
    // Only two rows are in memory at a time, however many there are.
    let mut above = LatticeRow::with_capacity(vpr, n_comps);
    let mut below = LatticeRow::with_capacity(vpr, n_comps);
    let mut interp_buf = Vec::with_capacity(n_comps);
    let mut fn_buf = Vec::with_capacity(8);
    let row_cost = (vpr as u64).saturating_mul(VERTEX_COST + n_comps as u64);
    let mut read = |row: &mut LatticeRow| -> NovaResult<bool> {
        work.charge(row_cost)?;
        Ok(row.read(&mut br, vpr, bits, decode, ctm).is_some())
    };

    if !read(&mut above)? {
        return Ok(());
    }
    while read(&mut below)? {
        for col in 0..(vpr - 1) {
            let (a, b) = (above.vertex(col), above.vertex(col + 1));
            let (c, d) = (below.vertex(col), below.vertex(col + 1));
            for [v0, v1, v2] in [[a, b, c], [b, d, c]] {
                rasterize_gouraud_tri(
                    v0,
                    v1,
                    v2,
                    shading,
                    functions,
                    canvas,
                    budget,
                    work,
                    &mut interp_buf,
                    &mut fn_buf,
                )?;
            }
        }
        std::mem::swap(&mut above, &mut below);
    }

    Ok(())
}

/// Evaluates a 1D cubic Bernstein polynomial at `t in [0, 1]`.
#[inline]
fn bernstein3(t: f64) -> [f64; 4] {
    let s = 1.0 - t;
    [s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t]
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
    let interior =
        |a: Point, b: Point, d: Point, e: Point, f: Point, g: Point, h: Point, k: Point| {
            Point::new(
                (-4.0 * a.x + 6.0 * (b.x + d.x) - 2.0 * (e.x + f.x) + 3.0 * (g.x + h.x) - k.x)
                    / 9.0,
                (-4.0 * a.y + 6.0 * (b.y + d.y) - 2.0 * (e.y + f.y) + 3.0 * (g.y + h.y) - k.y)
                    / 9.0,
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

    let mut br = BitReader::new(data);
    let mut prev_net: Option<[[Point; 4]; 4]> = None;
    let mut prev_cols: Option<[Vec<f64>; 4]> = None; // [c00, c01, c11, c10]
    let mut interp_buf = Vec::with_capacity(n_comps);
    let mut fn_buf = Vec::with_capacity(8);

    while let Some(flag) = br.read_bits(bpf) {
        let mut pts = [Point::new(0.0, 0.0); 16];
        let mut cols: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];

        let total_pts = if is_tensor { 16 } else { 12 };
        if flag == 0 {
            let mut ok = true;
            for pt in pts.iter_mut().take(total_pts) {
                if let Some(p) = read_point(&mut br, bpc_coord, decode, ctm) {
                    *pt = p;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            for col in &mut cols {
                if let Some(c) = read_comps(&mut br, bpc_comp, n_comps, decode) {
                    *col = c;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        } else if matches!(flag, 1..=3) {
            let (Some(pnet), Some(pcols)) = (&prev_net, &prev_cols) else {
                break;
            };
            // Shared edge from previous patch (ISO 32000-1 Table 81 / 82)
            let (shared_pts, c0, c1) = match flag {
                1 => (
                    [pnet[0][3], pnet[1][3], pnet[2][3], pnet[3][3]],
                    pcols[1].clone(),
                    pcols[2].clone(),
                ),
                2 => (
                    [pnet[3][3], pnet[3][2], pnet[3][1], pnet[3][0]],
                    pcols[2].clone(),
                    pcols[3].clone(),
                ),
                _ => (
                    [pnet[3][0], pnet[2][0], pnet[1][0], pnet[0][0]],
                    pcols[3].clone(),
                    pcols[0].clone(),
                ),
            };
            pts[0..4].copy_from_slice(&shared_pts);
            let mut ok = true;
            for pt in pts.iter_mut().take(total_pts).skip(4) {
                if let Some(p) = read_point(&mut br, bpc_coord, decode, ctm) {
                    *pt = p;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
            cols[0] = c0;
            cols[1] = c1;
            let Some(c2) = read_comps(&mut br, bpc_comp, n_comps, decode) else {
                break;
            };
            let Some(c3) = read_comps(&mut br, bpc_comp, n_comps, decode) else {
                break;
            };
            cols[2] = c2;
            cols[3] = c3;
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

        // Tessellate the bicubic patch finely enough for its size: the control polygons are never
        // shorter than the curves they define.
        let span = |line: &dyn Fn(usize) -> Point| -> f64 {
            (0..3)
                .map(|i| {
                    let (p, q) = (line(i), line(i + 1));
                    (q.x - p.x).hypot(q.y - p.y)
                })
                .sum()
        };
        let longest = (0..4)
            .flat_map(|i| [span(&|j| net[i][j]), span(&|j| net[j][i])])
            .fold(0.0, f64::max);
        let grid_n = (longest / 8.0).ceil().clamp(4.0, 64.0) as usize;
        let vertices = (grid_n as u64 + 1).pow(2);
        work.charge(vertices * (VERTEX_COST + n_comps as u64))?;
        let mut grid: Vec<Vec<MeshVertex>> = Vec::with_capacity(grid_n + 1);
        for iu in 0..=grid_n {
            let u = iu as f64 / grid_n as f64;
            let bu = bernstein3(u);
            let mut row = Vec::with_capacity(grid_n + 1);
            for iv in 0..=grid_n {
                let v = iv as f64 / grid_n as f64;
                let bv = bernstein3(v);
                let mut sx = 0.0;
                let mut sy = 0.0;
                for i in 0..4 {
                    for j in 0..4 {
                        let w = bu[i] * bv[j];
                        sx += w * net[i][j].x;
                        sy += w * net[i][j].y;
                    }
                }
                let color = |k: usize| {
                    let c_u0 = (1.0 - v) * cols[0][k] + v * cols[1][k];
                    let c_u1 = (1.0 - v) * cols[3][k] + v * cols[2][k];
                    (1.0 - u) * c_u0 + u * c_u1
                };
                row.push(MeshVertex {
                    pt: Point::new(sx, sy),
                    comps: (0..n_comps).map(color).collect(),
                });
            }
            grid.push(row);
        }

        for iu in 0..grid_n {
            for iv in 0..grid_n {
                rasterize_gouraud_tri(
                    grid[iu][iv].view(),
                    grid[iu + 1][iv].view(),
                    grid[iu][iv + 1].view(),
                    shading,
                    functions,
                    canvas,
                    budget,
                    work,
                    &mut interp_buf,
                    &mut fn_buf,
                )?;
                rasterize_gouraud_tri(
                    grid[iu + 1][iv].view(),
                    grid[iu + 1][iv + 1].view(),
                    grid[iu][iv + 1].view(),
                    shading,
                    functions,
                    canvas,
                    budget,
                    work,
                    &mut interp_buf,
                    &mut fn_buf,
                )?;
            }
        }

        prev_net = Some(net);
        prev_cols = Some(cols);
    }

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
}
