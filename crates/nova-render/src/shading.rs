//! PDF Shadings (ISO 32000-1 §8.7.4.5):
//! - Type 1: Function-based shading
//! - Type 2: Axial (linear) shading
//! - Type 3: Radial shading
//! - Type 4: Free-form Gouraud-shaded triangle mesh
//! - Type 5: Lattice-form Gouraud-shaded triangle mesh (streaming row-ring!)
//! - Type 6: Coons patch mesh
//! - Type 7: Tensor-product patch mesh

use std::collections::HashMap;
use std::sync::Arc;

use nova_color::space::ColorSpace;
use nova_core::path::{FillRule, Path};
use nova_core::pool::par_chunks_mut;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_ps::{PdfFunction, PostScriptFunction, PsInstr};

use crate::raster::{Canvas, IRect, Winding, rasterize_mask, threads_for};
use crate::work::WorkMeter;

/// Complete shading definition ready for evaluation.
#[derive(Debug, Clone)]
pub struct Shading {
    pub color_space: ColorSpace,
    pub background: Option<Vec<f64>>,
    pub bbox: Option<Rect>,
    pub kind: ShadingKind,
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
fn evaluation_cost(functions: &[Arc<PdfFunction>]) -> u64 {
    fn longest_run(program: &[PsInstr]) -> u64 {
        program
            .iter()
            .map(|instruction| match instruction {
                PsInstr::If(then) => 1 + longest_run(then),
                PsInstr::IfElse {
                    then_branch,
                    else_branch,
                } => 1 + longest_run(then_branch).max(longest_run(else_branch)),
                _ => 1,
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
                let operations = longest_run(&f.program.body);
                // Compiled programs run many operations in the time of one interpreted.
                let speed = if f.compile_stats().is_compiled { 16 } else { 1 };
                8 + operations / speed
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
fn eval_shading_color(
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
pub fn render_shading(
    shading: &Shading,
    ctm: Matrix,
    region: IRect,
    with_background: bool,
    budget: &Budget,
    work: &WorkMeter,
) -> NovaResult<Canvas> {
    work.charge(region.area() as u64 * 4)?;
    let mut canvas = Canvas::transparent(region, budget.max_memory_bytes)?;
    if region.is_empty() {
        return Ok(canvas);
    }
    paint_shading(shading, ctm, &mut canvas, budget, work)?;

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
    budget: &Budget,
    work: &WorkMeter,
) -> NovaResult<()> {
    let Some(inv_ctm) = ctm.invert() else {
        return Ok(());
    };
    let area = canvas.rect.area() as u64;
    let charge_pixels = |functions: &[Arc<PdfFunction>]| {
        work.charge(area.saturating_mul(evaluation_cost(functions)))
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
            let Some(inv_mat) = matrix.invert() else {
                return Ok(());
            };
            let dev_to_dom = inv_ctm.concat(inv_mat);
            charge_pixels(functions)?;
            if let [function] = functions.as_slice()
                && let PdfFunction::PostScript(program) = &**function
                && program.num_outputs() <= 4
            {
                let space = &shading.color_space;
                return render_program(canvas, program, *domain, dev_to_dom, space, budget);
            }
            render_per_pixel(canvas, |px, py, buf| {
                let dp = dev_to_dom.transform_point(Point::new(px, py));
                if dp.x < domain[0] || dp.x > domain[1] || dp.y < domain[2] || dp.y > domain[3] {
                    return Ok(None);
                }
                let rgb = eval_shading_color(
                    &shading.color_space,
                    functions,
                    &[dp.x, dp.y],
                    budget,
                    buf,
                )?;
                Ok(Some(rgb))
            })?;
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
            charge_pixels(functions)?;
            render_per_pixel(canvas, |px, py, buf| {
                let sp = inv_ctm.transform_point(Point::new(px, py));
                let s = ((sp.x - x0) * dx + (sp.y - y0) * dy) / len2;
                let s_clamped = if s < 0.0 {
                    if extend[0] { 0.0 } else { return Ok(None) }
                } else if s > 1.0 {
                    if extend[1] { 1.0 } else { return Ok(None) }
                } else {
                    s
                };
                let t = t0 + s_clamped * (t1 - t0);
                let rgb = eval_shading_color(&shading.color_space, functions, &[t], budget, buf)?;
                Ok(Some(rgb))
            })?;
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
            charge_pixels(functions)?;
            render_per_pixel(canvas, |px, py, buf| {
                let sp = inv_ctm.transform_point(Point::new(px, py));
                let px0 = sp.x - x0;
                let py0 = sp.y - y0;
                let b = -2.0 * (px0 * dx + py0 * dy + r0 * dr);
                let c = px0 * px0 + py0 * py0 - r0 * r0;
                let Some(s) = solve_radial_s([a, b, c], scale, r0, dr, *extend) else {
                    return Ok(None);
                };
                let s_clamped = s.clamp(0.0, 1.0);
                let t = t0 + s_clamped * (t1 - t0);
                let rgb = eval_shading_color(&shading.color_space, functions, &[t], budget, buf)?;
                Ok(Some(rgb))
            })?;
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

/// ISO 32000-1 §8.7.4.5.4 radial quadratic solver: picks the largest valid `s` with `r(s) >= 0`.
///
/// `scale` is the magnitude of the terms that make up `a`.
fn solve_radial_s(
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

/// Evaluates `eval_pixel` at the centre of every pixel; `None` leaves it transparent.
fn render_per_pixel<F>(canvas: &mut Canvas, eval_pixel: F) -> NovaResult<()>
where
    F: Fn(f64, f64, &mut Vec<f64>) -> NovaResult<Option<[f64; 3]>> + Sync,
{
    const BAND_ROWS: usize = 8;
    let rect = canvas.rect;
    let width = rect.width();
    let first_err: std::sync::Mutex<Option<NovaError>> = std::sync::Mutex::new(None);
    // Evaluating a function costs far more than touching a pixel.
    let threads = threads_for(rect.area().saturating_mul(16));

    par_chunks_mut(
        &mut canvas.data,
        BAND_ROWS * width * 4,
        threads,
        |band, out| {
            let mut comps = Vec::with_capacity(8);
            for (i, px) in out.chunks_exact_mut(4).enumerate() {
                let x = f64::from(rect.x0) + (i % width) as f64 + 0.5;
                let y = f64::from(rect.y0) + (band * BAND_ROWS + i / width) as f64 + 0.5;
                match eval_pixel(x, y, &mut comps) {
                    Ok(Some(rgb)) => {
                        px.copy_from_slice(&[rgb[0] as f32, rgb[1] as f32, rgb[2] as f32, 1.0]);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        let mut slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
                        slot.get_or_insert(e);
                        return;
                    }
                }
            }
        },
    );
    match first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Function-based shading whose function is a single PostScript program, evaluated by batches.
fn render_program(
    canvas: &mut Canvas,
    program: &PostScriptFunction,
    domain: [f64; 4],
    to_domain: Matrix,
    space: &ColorSpace,
    budget: &Budget,
) -> NovaResult<()> {
    let rect = canvas.rect;
    let width = rect.width();
    let outputs = program.num_outputs();
    let first_err: std::sync::Mutex<Option<NovaError>> = std::sync::Mutex::new(None);
    let threads = threads_for(rect.area().saturating_mul(16));
    par_chunks_mut(&mut canvas.data, width * 4, threads, |row, out| {
        let y = f64::from(rect.y0) + row as f64 + 0.5;
        // Pixels of the row inside the domain, and their coordinates in it.
        let mut columns = Vec::with_capacity(width);
        let mut points = Vec::with_capacity(width);
        for column in 0..width {
            let x = f64::from(rect.x0) + column as f64 + 0.5;
            let p = to_domain.transform_point(Point::new(x, y));
            if (domain[0]..=domain[1]).contains(&p.x) && (domain[2]..=domain[3]).contains(&p.y) {
                columns.push(column);
                points.push([p.x, p.y]);
            }
        }
        let mut row = || -> NovaResult<()> {
            let mut values = vec![[0.0; 4]; points.len()];
            program.eval_batch(&points, &mut values, outputs, budget)?;
            for (column, value) in columns.iter().zip(&values) {
                let rgb = space.to_rgb(&value[..outputs], budget)?.map(|c| c as f32);
                let px = &mut out[column * 4..column * 4 + 4];
                px.copy_from_slice(&[rgb[0], rgb[1], rgb[2], 1.0]);
            }
            Ok(())
        };
        if let Err(e) = row() {
            let mut slot = first_err.lock().unwrap_or_else(|p| p.into_inner());
            slot.get_or_insert(e);
        }
    });
    match first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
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

#[derive(Debug, Clone)]
struct MeshVertex {
    pt: Point,       // device space
    comps: Vec<f64>, // shading space color components (or 1D function parameter t)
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
    for i in 0..n_comps {
        let raw = br.read_bits(bpc_comp)?;
        let dmin = decode[4 + i * 2];
        let dmax = decode[4 + i * 2 + 1];
        comps.push(decode_val(raw, bpc_comp, dmin, dmax));
    }
    Some(comps)
}

/// Rasterizes a single Gouraud-shaded triangle over what is already in `canvas` (painter's order).
#[allow(clippy::too_many_arguments)]
fn rasterize_gouraud_tri(
    v0: &MeshVertex,
    v1: &MeshVertex,
    v2: &MeshVertex,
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
            ColorSpace::DeviceGray | ColorSpace::DeviceRGB | ColorSpace::DeviceCMYK
        ) {
        Some([
            shading.color_space.to_rgb(&v0.comps, budget)?,
            shading.color_space.to_rgb(&v1.comps, budget)?,
            shading.color_space.to_rgb(&v2.comps, budget)?,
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
                    &v,
                    &v1,
                    &v2,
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
                        &vb,
                        &vc,
                        &v,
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
                        &va,
                        &vc,
                        &v,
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

    // Hostile guard: verify at least 2 rows can fit in the bitstream before allocating row ring!
    let bits_per_vert = (bpc_coord as usize) * 2 + (bpc_comp as usize) * n_comps;
    let total_bits = data.len().saturating_mul(8);
    let max_verts = total_bits / bits_per_vert.max(1);
    let vpr = vertices_per_row as usize;
    if vpr > max_verts {
        return Ok(()); // Not even 1 full row in stream; never OOM on huge VerticesPerRow!
    }

    let mut br = BitReader::new(data);
    let mut prev_row: Vec<MeshVertex> = Vec::with_capacity(vpr);
    let mut curr_row: Vec<MeshVertex> = Vec::with_capacity(vpr);
    let mut interp_buf = Vec::with_capacity(n_comps);
    let mut fn_buf = Vec::with_capacity(8);

    // Streaming 2-row ring: handles millions of lattice vertices with O(vpr) memory!
    loop {
        curr_row.clear();
        for _ in 0..vpr {
            let Some(pt) = read_point(&mut br, bpc_coord, decode, ctm) else {
                break;
            };
            let Some(comps) = read_comps(&mut br, bpc_comp, n_comps, decode) else {
                break;
            };
            curr_row.push(MeshVertex { pt, comps });
        }
        if curr_row.len() < vpr {
            break;
        }
        if !prev_row.is_empty() {
            for col in 0..(vpr - 1) {
                rasterize_gouraud_tri(
                    &prev_row[col],
                    &prev_row[col + 1],
                    &curr_row[col],
                    shading,
                    functions,
                    canvas,
                    budget,
                    work,
                    &mut interp_buf,
                    &mut fn_buf,
                )?;
                rasterize_gouraud_tri(
                    &prev_row[col + 1],
                    &curr_row[col + 1],
                    &curr_row[col],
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
        std::mem::swap(&mut prev_row, &mut curr_row);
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
                    &grid[iu][iv],
                    &grid[iu + 1][iv],
                    &grid[iu][iv + 1],
                    shading,
                    functions,
                    canvas,
                    budget,
                    work,
                    &mut interp_buf,
                    &mut fn_buf,
                )?;
                rasterize_gouraud_tri(
                    &grid[iu + 1][iv],
                    &grid[iu + 1][iv + 1],
                    &grid[iu][iv + 1],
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
