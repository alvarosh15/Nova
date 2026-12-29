//! Pure-Rust TrueType bytecode virtual machine (`fpgm`, `prep`, `cvt `, `glyf` instructions).
//!
//! Implements the TrueType Instruction Set (Apple TrueType Reference Manual / OpenType TT
//! Instruction Set) so TrueType fonts that position or assemble composite strokes via bytecode
//! produce accurate vector outlines.
//!
//! Hostile-font safety guarantees:
//! - Strict instruction execution budgets (`MAX_OPS_INIT`, `MAX_OPS_GLYPH`) prevent infinite
//!   loops (`JMPR`/`JROT`/`JROF` backward jumps or recursive `CALL`/`LOOPCALL`).
//! - Hard ceilings on call depth, stack depth, storage, CVT, FDEFs, IDEFs, and twilight points.
//! - Checked/wrapping arithmetic with `i64` intermediates; zero panics and zero `unsafe` code.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

const MAX_STORAGE: usize = 8_192;
const MAX_STACK: usize = 8_192;
const MAX_FDEFS: usize = 4_096;
const MAX_IDEFS: usize = 256;
const MAX_TWILIGHT: usize = 4_096;
const MAX_CVT: usize = 16_384;
const MAX_CALL_DEPTH: usize = 64;
const MAX_OPS_INIT: usize = 200_000;
pub(crate) const MAX_OPS_GLYPH: usize = 100_000;

/// 1.0 in TrueType 2.14 signed fixed-point (`1 << 14 = 16384`).
const UNIT_ONE: i32 = 0x4000;

const TOUCH_X: u8 = 1;
const TOUCH_Y: u8 = 2;

/// Minimum component count in an instructed composite glyph that unambiguously indicates
/// multi-stroke ideograph assembly rather than Latin diacritic composition.
const STROKE_COMPOSITE_MIN_PARTS: usize = 6;

/// Returns `true` if a TrueType font structurally requires bytecode VM execution to construct
/// valid device-independent vector outlines.
///
/// Standard PDF outline extraction skips monochrome pixel-grid hinting on normal fonts (e.g.
/// Arial, Times New Roman, Calibri) so unhinted vector outlines are preserved faithfully, while
/// enabling the TrueType VM for stroke-constructed fonts detected purely from their `fpgm` +
/// `glyf` composite bytecode architecture (invariant to font renaming, subsetting, and glyph
/// ordering).
pub(crate) fn requires_bytecode_hinting(
    fpgm: Option<&[u8]>,
    glyf: &[u8],
    loca: &[u8],
    sorted_loca_offsets: &[usize],
    index_to_loc_format: i16,
    num_glyphs: u16,
) -> bool {
    let Some(fpgm_bytes) = fpgm else {
        return false;
    };
    if fpgm_bytes.is_empty() || glyf.is_empty() || loca.is_empty() {
        return false;
    }

    has_stroke_constructed_glyf(
        glyf,
        loca,
        sorted_loca_offsets,
        index_to_loc_format,
        num_glyphs,
    )
}

/// Structurally detects stroke-constructed TrueType fonts from `glyf` + `loca`:
/// scans all non-empty glyphs (supporting both monotonic and non-monotonic `loca` tables) and
/// checks whether composite glyphs carry `WE_HAVE_INSTRUCTIONS` (`0x0100`) with either
/// multi-stroke assembly (`>= 6` components) or a pure composite-bytecode architecture
/// (`composite_with_inst > 0 && simple_with_inst == 0`).
fn has_stroke_constructed_glyf(
    glyf: &[u8],
    loca: &[u8],
    sorted_loca_offsets: &[usize],
    index_to_loc_format: i16,
    num_glyphs: u16,
) -> bool {
    const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
    const WE_HAVE_A_SCALE: u16 = 0x0008;
    const MORE_COMPONENTS: u16 = 0x0020;
    const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
    const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;
    const WE_HAVE_INSTRUCTIONS: u16 = 0x0100;

    let mut simple_with_inst = 0usize;
    let mut composite_with_inst = 0usize;
    let mut max_composite_parts_with_inst = 0usize;

    let count = usize::from(num_glyphs);
    if index_to_loc_format == 0 && loca.len() < 4 {
        return false;
    }
    if index_to_loc_format != 0 && loca.len() < 8 {
        return false;
    }
    let mut next_start = if index_to_loc_format == 0 {
        usize::from(u16::from_be_bytes([loca[0], loca[1]])) * 2
    } else {
        u32::from_be_bytes([loca[0], loca[1], loca[2], loca[3]]) as usize
    };

    for gid in 0..count {
        let start = next_start;
        let raw_end = if index_to_loc_format == 0 {
            let off = gid * 2 + 2;
            if off + 2 > loca.len() {
                break;
            }
            usize::from(u16::from_be_bytes([loca[off], loca[off + 1]])) * 2
        } else {
            let off = gid * 4 + 4;
            if off + 4 > loca.len() {
                break;
            }
            u32::from_be_bytes([loca[off], loca[off + 1], loca[off + 2], loca[off + 3]]) as usize
        };
        next_start = raw_end;
        let end = if raw_end < start && !sorted_loca_offsets.is_empty() {
            match sorted_loca_offsets.binary_search(&start) {
                Ok(idx) if idx + 1 < sorted_loca_offsets.len() => sorted_loca_offsets[idx + 1],
                _ => continue,
            }
        } else {
            raw_end
        };
        if end <= start || end > glyf.len() || end - start < 10 {
            continue;
        }
        let glyph = &glyf[start..end];
        let num_contours = i16::from_be_bytes([glyph[0], glyph[1]]);
        if num_contours >= 0 {
            if simple_with_inst > 0 {
                continue;
            }
            let inst_len_off = 10usize.saturating_add(usize::from(num_contours as u16) * 2);
            if inst_len_off + 2 <= glyph.len() {
                let inst_len = u16::from_be_bytes([glyph[inst_len_off], glyph[inst_len_off + 1]]);
                if inst_len > 0 {
                    simple_with_inst += 1;
                }
            }
        } else {
            let mut pos = 10usize;
            let mut parts = 0usize;
            let mut has_inst = false;
            while pos + 4 <= glyph.len() {
                let flags = u16::from_be_bytes([glyph[pos], glyph[pos + 1]]);
                pos += 4;
                parts += 1;
                if (flags & WE_HAVE_INSTRUCTIONS) != 0 {
                    has_inst = true;
                }
                pos += if (flags & ARG_1_AND_2_ARE_WORDS) != 0 {
                    4
                } else {
                    2
                };
                if (flags & WE_HAVE_A_SCALE) != 0 {
                    pos += 2;
                } else if (flags & WE_HAVE_AN_X_AND_Y_SCALE) != 0 {
                    pos += 4;
                } else if (flags & WE_HAVE_A_TWO_BY_TWO) != 0 {
                    pos += 8;
                }
                if (flags & MORE_COMPONENTS) == 0 || parts >= 1024 {
                    break;
                }
            }
            if has_inst {
                composite_with_inst += 1;
                max_composite_parts_with_inst = max_composite_parts_with_inst.max(parts);
                if max_composite_parts_with_inst >= STROKE_COMPOSITE_MIN_PARTS {
                    return true;
                }
            }
        }
    }

    composite_with_inst > 0 && simple_with_inst == 0
}

/// Subset of `maxp` v1.0 limits needed to size VM buffers safely.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MaxpVmLimits {
    pub max_twilight_points: usize,
    pub max_storage: usize,
    pub max_function_defs: usize,
    pub max_instruction_defs: usize,
    pub max_stack_elements: usize,
}

impl MaxpVmLimits {
    pub(crate) fn from_maxp(maxp: &[u8]) -> Self {
        if maxp.len() < 32 {
            return Self::default();
        }
        let ver = u32::from_be_bytes([maxp[0], maxp[1], maxp[2], maxp[3]]);
        if ver < 0x0001_0000 {
            return Self::default();
        }
        let r = |off: usize| usize::from(u16::from_be_bytes([maxp[off], maxp[off + 1]]));
        Self {
            max_twilight_points: r(16).min(MAX_TWILIGHT),
            max_storage: r(18).min(MAX_STORAGE),
            max_function_defs: r(20).min(MAX_FDEFS),
            max_instruction_defs: r(22).min(MAX_IDEFS),
            max_stack_elements: r(24).min(MAX_STACK),
        }
    }
}

/// Rounding mode in the TrueType Graphics State.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoundState {
    Off,
    Grid,
    HalfGrid,
    DoubleGrid,
    DownToGrid,
    UpToGrid,
    Super {
        period: i32,
        phase: i32,
        threshold: i32,
    },
}

/// TrueType VM Graphics State.
#[derive(Debug, Clone, Copy)]
struct GraphicsState {
    auto_flip: bool,
    control_value_cut_in: i32,
    delta_base: i32,
    delta_shift: i32,
    fv: (i32, i32),
    pv: (i32, i32),
    dpv: (i32, i32),
    instruct_control: u8,
    loop_count: i32,
    min_distance: i32,
    round_state: RoundState,
    rp0: usize,
    rp1: usize,
    rp2: usize,
    scan_control: i32,
    scan_type: i32,
    single_width_cut_in: i32,
    single_width_value: i32,
    zp0: u8,
    zp1: u8,
    zp2: u8,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            auto_flip: true,
            control_value_cut_in: 68, // 17/16 px in 26.6
            delta_base: 9,
            delta_shift: 3,
            fv: (UNIT_ONE, 0),
            pv: (UNIT_ONE, 0),
            dpv: (UNIT_ONE, 0),
            instruct_control: 0,
            loop_count: 1,
            min_distance: 64, // 1.0 px in 26.6
            round_state: RoundState::Grid,
            rp0: 0,
            rp1: 0,
            rp2: 0,
            scan_control: 0,
            scan_type: 0,
            single_width_cut_in: 0,
            single_width_value: 0,
            zp0: 1,
            zp1: 1,
            zp2: 1,
        }
    }
}

/// Point zone (Zone 0 = twilight, Zone 1 = glyph outline + 4 phantom points).
#[derive(Debug, Clone, Default)]
struct Zone {
    org: Vec<(i32, i32)>,
    cur: Vec<(i32, i32)>,
    on_curve: Vec<bool>,
    touch: Vec<u8>,
}

impl Zone {
    fn new_twilight(n: usize) -> Self {
        Self {
            org: vec![(0, 0); n],
            cur: vec![(0, 0); n],
            on_curve: vec![false; n],
            touch: vec![0; n],
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.cur.len()
    }
}

/// Cached post-`fpgm` + post-`prep` state for a `TrueTypeFont` at a chosen reference `ppem`.
#[derive(Debug, Clone)]
pub(crate) struct PreparedVm {
    id: u64,
    fpgm: Vec<u8>,
    /// Direct-indexed FDEF byte ranges inside `fpgm` for `fn_id in 0..fdefs.len()`.
    fdefs: Vec<Option<(usize, usize)>>,
    /// Direct-indexed IDEF byte ranges inside `fpgm` for `opcode in 0..256`.
    idefs: Box<[Option<(usize, usize)>; 256]>,
    cvt: Vec<i32>,
    storage: Vec<i32>,
    twilight: Zone,
    default_gs: GraphicsState,
    units_per_em: u16,
    ppem: i32,
    stack_cap: usize,
}

static NEXT_VM_ID: AtomicU64 = AtomicU64::new(1);

/// Reusable per-thread execution scratch buffers so instructed glyph runs avoid repeated
/// heap allocations and skip copying unmodified `cvt`/`storage`/`twilight` tables.
#[derive(Default)]
struct VmScratch {
    last_vm_id: u64,
    cvt: Vec<i32>,
    cvt_dirty: bool,
    storage: Vec<i32>,
    storage_dirty: bool,
    twilight: Zone,
    twilight_dirty: bool,
    glyph: Zone,
    stack: Vec<i32>,
}

impl VmScratch {
    fn prepare_for(&mut self, vm: &PreparedVm) {
        if self.last_vm_id != vm.id {
            self.cvt.clear();
            self.cvt.extend_from_slice(&vm.cvt);
            self.cvt_dirty = false;

            self.storage.clear();
            self.storage.extend_from_slice(&vm.storage);
            self.storage_dirty = false;

            self.twilight.copy_from(&vm.twilight);
            self.twilight_dirty = false;
            self.last_vm_id = vm.id;
        } else {
            if self.cvt_dirty {
                self.cvt.clear();
                self.cvt.extend_from_slice(&vm.cvt);
                self.cvt_dirty = false;
            }
            if self.storage_dirty {
                self.storage.clear();
                self.storage.extend_from_slice(&vm.storage);
                self.storage_dirty = false;
            }
            if self.twilight_dirty {
                self.twilight.copy_from(&vm.twilight);
                self.twilight_dirty = false;
            }
        }
        self.stack.clear();
    }
}

impl Zone {
    fn copy_from(&mut self, src: &Zone) {
        self.org.clear();
        self.org.extend_from_slice(&src.org);
        self.cur.clear();
        self.cur.extend_from_slice(&src.cur);
        self.on_curve.clear();
        self.on_curve.extend_from_slice(&src.on_curve);
        self.touch.clear();
        self.touch.extend_from_slice(&src.touch);
    }
}

thread_local! {
    static VM_SCRATCH: RefCell<VmScratch> = RefCell::new(VmScratch::default());
}

/// Choose a device-independent reference ppem for bytecode outline evaluation.
///
/// Using `ppem = 256` provides exact integer 26.6 fixed-point scaling factors for standard
/// power-of-two em squares (`1024` -> 16, `2048` -> 8 units per FUnit), keeps outline
/// coordinates comfortably within typical control-value cut-in ranges, and bounds grid-fitting
/// quantization error to at most ~0.2% of the em square.
fn reference_ppem(units_per_em: u16) -> i32 {
    if units_per_em == 0 {
        256
    } else if units_per_em <= 256 {
        i32::from(units_per_em)
    } else {
        256
    }
}

impl PreparedVm {
    /// Executes `fpgm` and `prep` once and caches the resulting font-level VM state.
    pub(crate) fn init(
        units_per_em: u16,
        fpgm: &[u8],
        prep: &[u8],
        raw_cvt: &[i16],
        limits: MaxpVmLimits,
    ) -> Self {
        let upem = if units_per_em == 0 {
            1000
        } else {
            units_per_em
        };
        let ppem = reference_ppem(upem);

        let cvt_len = raw_cvt.len().min(MAX_CVT);
        let mut cvt = Vec::with_capacity(cvt_len);
        let scale_num = i64::from(ppem) * 64;
        let scale_den = i64::from(upem);
        for &v in &raw_cvt[..cvt_len] {
            cvt.push(mul_div_round(i64::from(v), scale_num, scale_den) as i32);
        }

        let storage_len = limits.max_storage.clamp(64, MAX_STORAGE);
        let stack_cap = limits.max_stack_elements.clamp(256, MAX_STACK);
        let twilight_len = limits.max_twilight_points.min(MAX_TWILIGHT);
        let fdef_cap = limits.max_function_defs.clamp(64, MAX_FDEFS);
        let max_idefs = limits.max_instruction_defs.clamp(16, MAX_IDEFS);

        let mut fdefs: Vec<Option<(usize, usize)>> = Vec::with_capacity(fdef_cap.min(512));
        let mut idefs: Box<[Option<(usize, usize)>; 256]> = Box::new([None; 256]);
        let mut storage = vec![0i32; storage_len];
        let mut twilight = Zone::new_twilight(twilight_len);
        let mut gs = GraphicsState::default();

        // 1. Execute `fpgm` (defines FDEFs / IDEFs).
        let mut init_glyph = Zone::default();
        let mut init_stack = Vec::with_capacity(stack_cap.min(512));
        let mut cvt_dirty = false;
        let mut storage_dirty = false;
        let mut twilight_dirty = false;
        if !fpgm.is_empty() {
            let mut idef_count = 0usize;
            let mut ctx = ExecCtx {
                fpgm,
                fdefs_ro: &[],
                idefs_ro: &[None; 256],
                fdefs_mut: Some(&mut fdefs),
                idefs_mut: Some(IdefWriter {
                    table: &mut idefs,
                    count: &mut idef_count,
                    limit: max_idefs,
                }),
                cvt: &mut cvt,
                cvt_dirty: &mut cvt_dirty,
                storage: &mut storage,
                storage_dirty: &mut storage_dirty,
                twilight: &mut twilight,
                twilight_dirty: &mut twilight_dirty,
                glyph: &mut init_glyph,
                end_pts: &[],
                gs: GraphicsState::default(),
                stack: &mut init_stack,
                stack_cap,
                units_per_em: upem,
                ppem,
                ops_left: MAX_OPS_INIT,
                in_prep: false,
            };
            let _ = ctx.run_program(fpgm, 0);
        }

        // 2. Execute `prep` (CVT program: sets initial CVT, storage, and default Graphics State).
        if !prep.is_empty() {
            init_stack.clear();
            let mut ctx = ExecCtx {
                fpgm,
                fdefs_ro: &fdefs,
                idefs_ro: &idefs,
                fdefs_mut: None,
                idefs_mut: None,
                cvt: &mut cvt,
                cvt_dirty: &mut cvt_dirty,
                storage: &mut storage,
                storage_dirty: &mut storage_dirty,
                twilight: &mut twilight,
                twilight_dirty: &mut twilight_dirty,
                glyph: &mut init_glyph,
                end_pts: &[],
                gs: GraphicsState::default(),
                stack: &mut init_stack,
                stack_cap,
                units_per_em: upem,
                ppem,
                ops_left: MAX_OPS_INIT,
                in_prep: true,
            };
            if ctx.run_program(prep, 0).is_ok() {
                gs = ctx.gs;
            }
        }

        // Per TrueType spec, `instruct_control` bit 1 means ignore `prep` GS changes for glyphs.
        if (gs.instruct_control & 2) != 0 {
            let ic = gs.instruct_control;
            gs = GraphicsState {
                instruct_control: ic,
                ..GraphicsState::default()
            };
        }

        Self {
            id: NEXT_VM_ID.fetch_add(1, Ordering::Relaxed),
            fpgm: fpgm.to_vec(),
            fdefs,
            idefs,
            cvt,
            storage,
            twilight,
            default_gs: gs,
            units_per_em: upem,
            ppem,
            stack_cap,
        }
    }

    /// Runs `instructions` on a glyph's points `(xs, ys, on_curve, end_pts)` in-place with a
    /// fresh per-glyph execution budget (`MAX_OPS_GLYPH`).
    ///
    /// Returns `true` if instructions executed cleanly and updated `xs`/`ys`/`on_curve`;
    /// on any bytecode error or budget exhaustion returns `false` leaving inputs untouched.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_glyph(
        &self,
        instructions: &[u8],
        xs: &mut [f64],
        ys: &mut [f64],
        on_curve: &mut [bool],
        end_pts: &[usize],
        x_min: i16,
        lsb: i16,
        advance_width: f64,
    ) -> bool {
        let mut ops_left = MAX_OPS_GLYPH;
        self.execute_glyph_with_budget(
            instructions,
            xs,
            ys,
            on_curve,
            end_pts,
            x_min,
            lsb,
            advance_width,
            &mut ops_left,
        )
    }

    /// Runs `instructions` on a glyph's points `(xs, ys, on_curve, end_pts)` in-place, charging
    /// work against a caller-owned `ops_left` budget (shared across all components of a composite
    /// glyph).
    ///
    /// Returns `true` if instructions executed cleanly and updated `xs`/`ys`/`on_curve`;
    /// on any bytecode error or budget exhaustion returns `false` leaving inputs untouched.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_glyph_with_budget(
        &self,
        instructions: &[u8],
        xs: &mut [f64],
        ys: &mut [f64],
        on_curve: &mut [bool],
        end_pts: &[usize],
        x_min: i16,
        lsb: i16,
        advance_width: f64,
        ops_left: &mut usize,
    ) -> bool {
        if instructions.is_empty() || xs.is_empty() || xs.len() != ys.len() || *ops_left == 0 {
            return false;
        }
        // INSTCTRL bit 0 disables glyph instructions.
        if (self.default_gs.instruct_control & 1) != 0 {
            return false;
        }

        let n = xs.len();
        let scale_f = f64::from(self.ppem) * 64.0 / f64::from(self.units_per_em);
        if !scale_f.is_finite() || scale_f <= 0.0 {
            return false;
        }
        let inv_scale = 1.0 / scale_f;

        let mut run_with_scratch = |scratch: &mut VmScratch| -> bool {
            scratch.prepare_for(self);

            let glyph = &mut scratch.glyph;
            glyph.org.clear();
            glyph.org.reserve(n + 4);
            for i in 0..n {
                let sx = (xs[i] * scale_f).round() as i32;
                let sy = (ys[i] * scale_f).round() as i32;
                glyph.org.push((sx, sy));
            }

            // 4 TrueType phantom points: pp0 (left origin), pp1 (advance), pp2 (top), pp3 (bottom).
            let pp0_x = (f64::from(i32::from(x_min) - i32::from(lsb)) * scale_f).round() as i32;
            let pp1_x = pp0_x.wrapping_add((advance_width * scale_f).round() as i32);
            let pp3_y = ((f64::from(self.units_per_em) * scale_f).round() as i32).wrapping_neg();
            glyph.org.push((pp0_x, 0));
            glyph.org.push((pp1_x, 0));
            glyph.org.push((0, 0));
            glyph.org.push((0, pp3_y));

            glyph.cur.clear();
            glyph.cur.extend_from_slice(&glyph.org);

            glyph.on_curve.clear();
            glyph.on_curve.extend_from_slice(on_curve);
            glyph.on_curve.extend_from_slice(&[false; 4]);

            glyph.touch.clear();
            glyph.touch.resize(n + 4, 0);

            let mut gs = self.default_gs;
            // Per TrueType spec, per-glyph execution resets vectors, zone/reference pointers, and loop.
            gs.fv = (UNIT_ONE, 0);
            gs.pv = (UNIT_ONE, 0);
            gs.dpv = (UNIT_ONE, 0);
            gs.zp0 = 1;
            gs.zp1 = 1;
            gs.zp2 = 1;
            gs.rp0 = 0;
            gs.rp1 = 0;
            gs.rp2 = 0;
            gs.loop_count = 1;

            let mut ctx = ExecCtx {
                fpgm: &self.fpgm,
                fdefs_ro: &self.fdefs,
                idefs_ro: &self.idefs,
                fdefs_mut: None,
                idefs_mut: None,
                cvt: &mut scratch.cvt,
                cvt_dirty: &mut scratch.cvt_dirty,
                storage: &mut scratch.storage,
                storage_dirty: &mut scratch.storage_dirty,
                twilight: &mut scratch.twilight,
                twilight_dirty: &mut scratch.twilight_dirty,
                glyph: &mut scratch.glyph,
                end_pts,
                gs,
                stack: &mut scratch.stack,
                stack_cap: self.stack_cap,
                units_per_em: self.units_per_em,
                ppem: self.ppem,
                ops_left: *ops_left,
                in_prep: false,
            };

            let ok = ctx.run_program(instructions, 0).is_ok();
            *ops_left = ctx.ops_left;
            if !ok {
                return false;
            }

            for i in 0..n {
                let (cx, cy) = scratch.glyph.cur[i];
                xs[i] = f64::from(cx) * inv_scale;
                ys[i] = f64::from(cy) * inv_scale;
                on_curve[i] = scratch.glyph.on_curve[i];
            }
            true
        };

        VM_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                run_with_scratch(&mut scratch)
            } else {
                let mut fallback = VmScratch::default();
                run_with_scratch(&mut fallback)
            }
        })
    }
}

type ByteRange = (usize, usize);

struct IdefWriter<'a> {
    table: &'a mut [Option<ByteRange>; 256],
    count: &'a mut usize,
    limit: usize,
}

struct ExecCtx<'a> {
    fpgm: &'a [u8],
    fdefs_ro: &'a [Option<ByteRange>],
    idefs_ro: &'a [Option<ByteRange>; 256],
    fdefs_mut: Option<&'a mut Vec<Option<ByteRange>>>,
    idefs_mut: Option<IdefWriter<'a>>,
    cvt: &'a mut Vec<i32>,
    cvt_dirty: &'a mut bool,
    storage: &'a mut Vec<i32>,
    storage_dirty: &'a mut bool,
    twilight: &'a mut Zone,
    twilight_dirty: &'a mut bool,
    glyph: &'a mut Zone,
    end_pts: &'a [usize],
    gs: GraphicsState,
    stack: &'a mut Vec<i32>,
    stack_cap: usize,
    units_per_em: u16,
    ppem: i32,
    ops_left: usize,
    in_prep: bool,
}

impl<'a> ExecCtx<'a> {
    #[inline]
    fn get_fdef(&self, fn_id: i32) -> Option<(usize, usize)> {
        let idx = usize::try_from(fn_id).ok()?;
        if let Some(ref fm) = self.fdefs_mut {
            fm.get(idx).copied().flatten()
        } else {
            self.fdefs_ro.get(idx).copied().flatten()
        }
    }

    #[inline]
    fn get_idef(&self, op: u8) -> Option<ByteRange> {
        let idx = usize::from(op);
        if let Some(ref writer) = self.idefs_mut {
            writer.table[idx]
        } else {
            self.idefs_ro[idx]
        }
    }

    #[inline]
    fn consume_ops(&mut self, cost: usize) -> Result<(), ()> {
        if cost > self.ops_left {
            self.ops_left = 0;
            return Err(());
        }
        self.ops_left -= cost;
        Ok(())
    }

    #[inline]
    fn push(&mut self, v: i32) -> Result<(), ()> {
        if self.stack.len() >= self.stack_cap {
            return Err(());
        }
        self.stack.push(v);
        Ok(())
    }

    #[inline]
    fn pop(&mut self) -> Result<i32, ()> {
        self.stack.pop().ok_or(())
    }

    #[inline]
    fn pop_usize(&mut self) -> Result<usize, ()> {
        let v = self.pop()?;
        usize::try_from(v).map_err(|_| ())
    }

    #[inline]
    fn zone(&self, z: u8) -> &Zone {
        if z == 0 { self.twilight } else { self.glyph }
    }

    #[inline]
    fn zone_mut(&mut self, z: u8) -> &mut Zone {
        if z == 0 {
            *self.twilight_dirty = true;
            self.twilight
        } else {
            self.glyph
        }
    }

    #[inline]
    fn project(&self, p: (i32, i32), v: (i32, i32)) -> i32 {
        if v.1 == 0 {
            if v.0 == UNIT_ONE {
                return p.0;
            }
            if v.0 == -UNIT_ONE {
                return p.0.wrapping_neg();
            }
        } else if v.0 == 0 {
            if v.1 == UNIT_ONE {
                return p.1;
            }
            if v.1 == -UNIT_ONE {
                return p.1.wrapping_neg();
            }
        }
        dot14(p.0, p.1, v.0, v.1)
    }

    #[inline]
    fn move_point(&mut self, zone_id: u8, pt: usize, dist: i32) -> Result<(), ()> {
        let fv = self.gs.fv;
        let pv = self.gs.pv;
        let (dx, dy) = if fv == pv {
            if fv == (UNIT_ONE, 0) {
                (dist, 0)
            } else if fv == (0, UNIT_ONE) {
                (0, dist)
            } else {
                (
                    mul_div_pow2_round(dist, fv.0, 14),
                    mul_div_pow2_round(dist, fv.1, 14),
                )
            }
        } else {
            projected_displacement(dist, fv, pv)
        };

        let z = self.zone_mut(zone_id);
        let cur = z.cur.get_mut(pt).ok_or(())?;
        if fv.0 != 0 {
            cur.0 = cur.0.wrapping_add(dx);
            z.touch[pt] |= TOUCH_X;
        }
        if fv.1 != 0 {
            cur.1 = cur.1.wrapping_add(dy);
            z.touch[pt] |= TOUCH_Y;
        }
        Ok(())
    }

    #[inline]
    fn move_point_orig(&mut self, zone_id: u8, pt: usize, dist: i32) -> Result<(), ()> {
        let fv = self.gs.fv;
        let pv = self.gs.pv;
        let (dx, dy) = if fv == pv {
            (
                mul_div_pow2_round(dist, fv.0, 14),
                mul_div_pow2_round(dist, fv.1, 14),
            )
        } else {
            projected_displacement(dist, fv, pv)
        };
        let z = self.zone_mut(zone_id);
        let org = z.org.get_mut(pt).ok_or(())?;
        if fv.0 != 0 {
            org.0 = org.0.wrapping_add(dx);
        }
        if fv.1 != 0 {
            org.1 = org.1.wrapping_add(dy);
        }
        Ok(())
    }

    #[inline]
    fn round(&self, val: i32) -> i32 {
        // Compute in `i64` so negation/addition on `i32::MIN` or `i32::MAX` never overflows.
        let v = i64::from(val);
        let res = match self.gs.round_state {
            RoundState::Off => v,
            RoundState::Grid => {
                if v >= 0 {
                    (v + 32) & !63
                } else {
                    -((-v + 32) & !63)
                }
            }
            RoundState::HalfGrid => {
                if v >= 0 {
                    (v & !63) + 32
                } else {
                    -((-v & !63) + 32)
                }
            }
            RoundState::DoubleGrid => {
                if v >= 0 {
                    (v + 16) & !31
                } else {
                    -((-v + 16) & !31)
                }
            }
            RoundState::DownToGrid => {
                if v >= 0 {
                    v & !63
                } else {
                    -((-v) & !63)
                }
            }
            RoundState::UpToGrid => {
                if v >= 0 {
                    (v + 63) & !63
                } else {
                    -((-v + 63) & !63)
                }
            }
            RoundState::Super {
                period,
                phase,
                threshold,
            } => {
                if period <= 0 {
                    return val;
                }
                let p = i64::from(period);
                let ph = i64::from(phase);
                let thr = i64::from(threshold);
                let mask = p - 1;
                let round_pos = |u: i64| -> i64 {
                    let mut r = u - ph + thr;
                    if (p & mask) == 0 {
                        r &= !mask;
                    } else {
                        r = r.div_euclid(p) * p;
                    }
                    r += ph;
                    if r < 0 { ph } else { r }
                };
                if v >= 0 { round_pos(v) } else { -round_pos(-v) }
            }
        };
        res as i32
    }

    fn set_super_round(&mut self, selector: i32, is_45: bool) {
        let base_period = if is_45 { 45 } else { 64 }; // 64/sqrt(2) ≈ 45.25 -> 45 in 26.6
        let period = match (selector >> 6) & 3 {
            0 => base_period / 2,
            1 => base_period,
            2 => base_period * 2,
            _ => base_period,
        };
        let phase = match (selector >> 4) & 3 {
            0 => 0,
            1 => period / 4,
            2 => period / 2,
            3 => (period * 3) / 4,
            _ => 0,
        };
        let thr_bits = selector & 0x0F;
        let threshold = if thr_bits == 0 {
            period - 1
        } else {
            ((thr_bits - 4) * period) / 8
        };
        self.gs.round_state = RoundState::Super {
            period,
            phase,
            threshold,
        };
    }

    fn run_program(&mut self, code: &[u8], depth: usize) -> Result<(), ()> {
        if depth > MAX_CALL_DEPTH {
            return Err(());
        }
        if self.ops_left == 0 {
            return Err(());
        }
        self.ops_left -= 1;
        let mut ip = 0usize;
        let len = code.len();

        while ip < len {
            if self.ops_left == 0 {
                return Err(());
            }
            self.ops_left -= 1;

            let op_ip = ip;
            let op = code[ip];
            ip += 1;

            match op {
                // ---- Vector instructions ----
                0x00 => {
                    // SVTCA[y]
                    self.gs.fv = (0, UNIT_ONE);
                    self.gs.pv = (0, UNIT_ONE);
                    self.gs.dpv = (0, UNIT_ONE);
                }
                0x01 => {
                    // SVTCA[x]
                    self.gs.fv = (UNIT_ONE, 0);
                    self.gs.pv = (UNIT_ONE, 0);
                    self.gs.dpv = (UNIT_ONE, 0);
                }
                0x02 => {
                    // SPVTCA[y]
                    self.gs.pv = (0, UNIT_ONE);
                    self.gs.dpv = (0, UNIT_ONE);
                }
                0x03 => {
                    // SPVTCA[x]
                    self.gs.pv = (UNIT_ONE, 0);
                    self.gs.dpv = (UNIT_ONE, 0);
                }
                0x04 => self.gs.fv = (0, UNIT_ONE), // SFVTCA[y]
                0x05 => self.gs.fv = (UNIT_ONE, 0), // SFVTCA[x]
                0x06 | 0x07 => {
                    // SPVTL[a]
                    let p1 = self.pop_usize()?;
                    let p2 = self.pop_usize()?;
                    let a = *self.zone(self.gs.zp2).cur.get(p1).ok_or(())?;
                    let b = *self.zone(self.gs.zp1).cur.get(p2).ok_or(())?;
                    let v =
                        unit_vector(a.0.wrapping_sub(b.0), a.1.wrapping_sub(b.1), (op & 1) != 0);
                    self.gs.pv = v;
                    self.gs.dpv = v;
                }
                0x08 | 0x09 => {
                    // SFVTL[a]
                    let p1 = self.pop_usize()?;
                    let p2 = self.pop_usize()?;
                    let a = *self.zone(self.gs.zp2).cur.get(p1).ok_or(())?;
                    let b = *self.zone(self.gs.zp1).cur.get(p2).ok_or(())?;
                    self.gs.fv =
                        unit_vector(a.0.wrapping_sub(b.0), a.1.wrapping_sub(b.1), (op & 1) != 0);
                }
                0x86 | 0x87 => {
                    // SDPVTL[a]
                    let p1 = self.pop_usize()?;
                    let p2 = self.pop_usize()?;
                    let perp = (op & 1) != 0;
                    let a_cur = *self.zone(self.gs.zp2).cur.get(p1).ok_or(())?;
                    let b_cur = *self.zone(self.gs.zp1).cur.get(p2).ok_or(())?;
                    let a_org = *self.zone(self.gs.zp2).org.get(p1).ok_or(())?;
                    let b_org = *self.zone(self.gs.zp1).org.get(p2).ok_or(())?;
                    self.gs.pv = unit_vector(
                        a_cur.0.wrapping_sub(b_cur.0),
                        a_cur.1.wrapping_sub(b_cur.1),
                        perp,
                    );
                    self.gs.dpv = unit_vector(
                        a_org.0.wrapping_sub(b_org.0),
                        a_org.1.wrapping_sub(b_org.1),
                        perp,
                    );
                }
                0x0A => {
                    // SPVFS: pop 2.14 y, x and normalize safely to unit length
                    let y = self.pop()?;
                    let x = self.pop()?;
                    let v = normalize_vector_from_stack(x, y);
                    self.gs.pv = v;
                    self.gs.dpv = v;
                }
                0x0B => {
                    // SFVFS: pop 2.14 y, x and normalize safely to unit length
                    let y = self.pop()?;
                    let x = self.pop()?;
                    self.gs.fv = normalize_vector_from_stack(x, y);
                }
                0x0C => {
                    // GPV
                    let (x, y) = self.gs.pv;
                    self.push(x)?;
                    self.push(y)?;
                }
                0x0D => {
                    // GFV
                    let (x, y) = self.gs.fv;
                    self.push(x)?;
                    self.push(y)?;
                }
                0x0E => {
                    // SFVTPV
                    self.gs.fv = self.gs.pv;
                }
                0x0F => {
                    // ISECT: pop b1, b0, a1, a0, p
                    let b1 = self.pop_usize()?;
                    let b0 = self.pop_usize()?;
                    let a1 = self.pop_usize()?;
                    let a0 = self.pop_usize()?;
                    let p = self.pop_usize()?;
                    let pb1 = *self.zone(self.gs.zp0).cur.get(b1).ok_or(())?;
                    let pb0 = *self.zone(self.gs.zp0).cur.get(b0).ok_or(())?;
                    let pa1 = *self.zone(self.gs.zp1).cur.get(a1).ok_or(())?;
                    let pa0 = *self.zone(self.gs.zp1).cur.get(a0).ok_or(())?;
                    let dax = i128::from(pa1.0) - i128::from(pa0.0);
                    let day = i128::from(pa1.1) - i128::from(pa0.1);
                    let dbx = i128::from(pb1.0) - i128::from(pb0.0);
                    let dby = i128::from(pb1.1) - i128::from(pb0.1);
                    let disc = dax * dby - day * dbx;
                    let (nx, ny) = if disc != 0 {
                        // Solve via t parameter along segment A in i128 to prevent overflow.
                        let num = (i128::from(pb0.0) - i128::from(pa0.0)) * dby
                            - (i128::from(pb0.1) - i128::from(pa0.1)) * dbx;
                        let ix = i128::from(pa0.0) + mul_div_round_i128(num, dax, disc);
                        let iy = i128::from(pa0.1) + mul_div_round_i128(num, day, disc);
                        (ix as i32, iy as i32)
                    } else {
                        (
                            ((i64::from(pa0.0)
                                + i64::from(pa1.0)
                                + i64::from(pb0.0)
                                + i64::from(pb1.0))
                                / 4) as i32,
                            ((i64::from(pa0.1)
                                + i64::from(pa1.1)
                                + i64::from(pb0.1)
                                + i64::from(pb1.1))
                                / 4) as i32,
                        )
                    };
                    let z = self.zone_mut(self.gs.zp2);
                    let cur = z.cur.get_mut(p).ok_or(())?;
                    *cur = (nx, ny);
                    z.touch[p] |= TOUCH_X | TOUCH_Y;
                }

                // ---- Reference points, zones, loop, rounding, cut-ins ----
                0x10 => self.gs.rp0 = self.pop_usize()?,
                0x11 => self.gs.rp1 = self.pop_usize()?,
                0x12 => self.gs.rp2 = self.pop_usize()?,
                0x13 => self.gs.zp0 = u8::from(self.pop()? != 0),
                0x14 => self.gs.zp1 = u8::from(self.pop()? != 0),
                0x15 => self.gs.zp2 = u8::from(self.pop()? != 0),
                0x16 => {
                    let z = u8::from(self.pop()? != 0);
                    self.gs.zp0 = z;
                    self.gs.zp1 = z;
                    self.gs.zp2 = z;
                }
                0x17 => {
                    // SLOOP
                    let c = self.pop()?;
                    if c < 0 {
                        return Err(());
                    }
                    self.gs.loop_count = c;
                }
                0x18 => self.gs.round_state = RoundState::Grid,
                0x19 => self.gs.round_state = RoundState::HalfGrid,
                0x1A => self.gs.min_distance = self.pop()?,
                0x1B => {
                    // ELSE (reached from taken IF branch: skip to matching EIF)
                    ip = skip_to_else_or_eif(code, ip, false, &mut self.ops_left)?;
                }
                0x1C => {
                    // JMPR
                    let off = self.pop()?;
                    let next = (op_ip as isize).checked_add(off as isize).ok_or(())?;
                    if next < 0 || (next as usize) > len {
                        return Err(());
                    }
                    ip = next as usize;
                }
                0x1D => self.gs.control_value_cut_in = self.pop()?,
                0x1E => self.gs.single_width_cut_in = self.pop()?,
                0x1F => {
                    // SSW: FUnits -> 26.6
                    let v = self.pop()?;
                    self.gs.single_width_value = mul_div_round(
                        i64::from(v),
                        i64::from(self.ppem) * 64,
                        i64::from(self.units_per_em),
                    ) as i32;
                }

                // ---- Stack ops ----
                0x20 => {
                    // DUP
                    let v = *self.stack.last().ok_or(())?;
                    self.push(v)?;
                }
                0x21 => {
                    // POP
                    self.pop()?;
                }
                0x22 => self.stack.clear(), // CLEAR
                0x23 => {
                    // SWAP
                    let n = self.stack.len();
                    if n < 2 {
                        return Err(());
                    }
                    self.stack.swap(n - 1, n - 2);
                }
                0x24 => {
                    // DEPTH
                    let d = self.stack.len() as i32;
                    self.push(d)?;
                }
                0x25 => {
                    // CINDEX
                    let k = self.pop_usize()?;
                    if k == 0 || k > self.stack.len() {
                        return Err(());
                    }
                    let v = self.stack[self.stack.len() - k];
                    self.push(v)?;
                }
                0x26 => {
                    // MINDEX: removing at `len - k` shifts `k - 1` stack elements
                    let k = self.pop_usize()?;
                    if k == 0 || k > self.stack.len() {
                        return Err(());
                    }
                    self.consume_ops(k)?;
                    let idx = self.stack.len() - k;
                    let v = self.stack.remove(idx);
                    self.push(v)?;
                }
                0x8A => {
                    // ROLL: [..., a, b, c] -> [..., b, c, a]
                    let n = self.stack.len();
                    if n < 3 {
                        return Err(());
                    }
                    let a = self.stack[n - 3];
                    self.stack[n - 3] = self.stack[n - 2];
                    self.stack[n - 2] = self.stack[n - 1];
                    self.stack[n - 1] = a;
                }

                // ---- Point alignment / untouch / functions ----
                0x27 => {
                    // ALIGNPTS
                    let p1 = self.pop_usize()?;
                    let p2 = self.pop_usize()?;
                    let c1 =
                        self.project(*self.zone(self.gs.zp1).cur.get(p1).ok_or(())?, self.gs.pv);
                    let c2 =
                        self.project(*self.zone(self.gs.zp0).cur.get(p2).ok_or(())?, self.gs.pv);
                    let d = (c2.wrapping_sub(c1)) / 2;
                    self.move_point(self.gs.zp1, p1, d)?;
                    self.move_point(self.gs.zp0, p2, d.wrapping_neg())?;
                }
                0x29 => {
                    // UTP
                    let p = self.pop_usize()?;
                    let fv = self.gs.fv;
                    let z = self.zone_mut(self.gs.zp0);
                    let t = z.touch.get_mut(p).ok_or(())?;
                    if fv.0 != 0 {
                        *t &= !TOUCH_X;
                    }
                    if fv.1 != 0 {
                        *t &= !TOUCH_Y;
                    }
                }
                0x2A => {
                    // LOOPCALL
                    let fn_id = self.pop()?;
                    let count = self.pop()?;
                    let (start, end) = self.get_fdef(fn_id).ok_or(())?;
                    let body = self.fpgm.get(start..end).ok_or(())?;
                    if count > 0 {
                        if (count as usize) > self.ops_left {
                            return Err(());
                        }
                        for _ in 0..count {
                            self.run_program(body, depth + 1)?;
                        }
                    }
                }
                0x2B => {
                    // CALL
                    let fn_id = self.pop()?;
                    let (start, end) = self.get_fdef(fn_id).ok_or(())?;
                    let body = self.fpgm.get(start..end).ok_or(())?;
                    self.run_program(body, depth + 1)?;
                }
                0x2C => {
                    // FDEF
                    let fn_id = self.pop()?;
                    let body_start = ip;
                    let body_end = skip_to_endf(code, ip, &mut self.ops_left)?;
                    let fm = self.fdefs_mut.as_mut().ok_or(())?;
                    if let Ok(idx) = usize::try_from(fn_id)
                        && idx < MAX_FDEFS
                    {
                        if idx >= fm.len() {
                            fm.resize(idx + 1, None);
                        }
                        fm[idx] = Some((body_start, body_end));
                    }
                    ip = body_end + 1;
                }
                0x89 => {
                    // IDEF
                    let opcode = self.pop()?;
                    let body_start = ip;
                    let body_end = skip_to_endf(code, ip, &mut self.ops_left)?;
                    let writer = self.idefs_mut.as_mut().ok_or(())?;
                    if (0..=255).contains(&opcode) && *writer.count < writer.limit {
                        if writer.table[opcode as usize].is_none() {
                            *writer.count += 1;
                        }
                        writer.table[opcode as usize] = Some((body_start, body_end));
                    }
                    ip = body_end + 1;
                }
                0x2D => {
                    // ENDF
                    return Ok(());
                }

                // ---- Point movement & interpolation ----
                0x2E | 0x2F => {
                    // MDAP[a]
                    let p = self.pop_usize()?;
                    let c = self.project(*self.zone(self.gs.zp0).cur.get(p).ok_or(())?, self.gs.pv);
                    let d = if (op & 1) != 0 {
                        self.round(c).wrapping_sub(c)
                    } else {
                        0
                    };
                    self.move_point(self.gs.zp0, p, d)?;
                    self.gs.rp0 = p;
                    self.gs.rp1 = p;
                }
                0x30 => self.exec_iup(false)?, // IUP[y]
                0x31 => self.exec_iup(true)?,  // IUP[x]
                0x32 | 0x33 => {
                    // SHP[a]
                    let (rz, rp) = if (op & 1) == 0 {
                        (self.gs.zp1, self.gs.rp2)
                    } else {
                        (self.gs.zp0, self.gs.rp1)
                    };
                    let z = self.zone(rz);
                    let cur = *z.cur.get(rp).ok_or(())?;
                    let org = *z.org.get(rp).ok_or(())?;
                    let shift = self.project(
                        (cur.0.wrapping_sub(org.0), cur.1.wrapping_sub(org.1)),
                        self.gs.pv,
                    );
                    let count = self.gs.loop_count;
                    self.gs.loop_count = 1;
                    if count > 0 {
                        self.consume_ops(count as usize)?;
                        for _ in 0..count {
                            let p = self.pop_usize()?;
                            self.move_point(self.gs.zp2, p, shift)?;
                        }
                    }
                }
                0x34 | 0x35 => {
                    // SHC[a]
                    let c_idx = self.pop_usize()?;
                    let (rz, rp) = if (op & 1) == 0 {
                        (self.gs.zp1, self.gs.rp2)
                    } else {
                        (self.gs.zp0, self.gs.rp1)
                    };
                    let z = self.zone(rz);
                    let cur = *z.cur.get(rp).ok_or(())?;
                    let org = *z.org.get(rp).ok_or(())?;
                    let shift = self.project(
                        (cur.0.wrapping_sub(org.0), cur.1.wrapping_sub(org.1)),
                        self.gs.pv,
                    );
                    let (start, end) = if self.gs.zp2 == 0 {
                        (0, self.twilight.len())
                    } else {
                        let s = if c_idx == 0 {
                            0
                        } else {
                            self.end_pts.get(c_idx - 1).copied().ok_or(())? + 1
                        };
                        let e = self.end_pts.get(c_idx).copied().ok_or(())? + 1;
                        (s, e.min(self.glyph.len()))
                    };
                    self.consume_ops(end.saturating_sub(start))?;
                    for p in start..end {
                        if rz == self.gs.zp2 && p == rp {
                            continue;
                        }
                        self.move_point(self.gs.zp2, p, shift)?;
                    }
                }
                0x36 | 0x37 => {
                    // SHZ[a]
                    let z_arg = u8::from(self.pop()? != 0);
                    let (rz, rp) = if (op & 1) == 0 {
                        (self.gs.zp1, self.gs.rp2)
                    } else {
                        (self.gs.zp0, self.gs.rp1)
                    };
                    let z = self.zone(rz);
                    let cur = *z.cur.get(rp).ok_or(())?;
                    let org = *z.org.get(rp).ok_or(())?;
                    let shift = self.project(
                        (cur.0.wrapping_sub(org.0), cur.1.wrapping_sub(org.1)),
                        self.gs.pv,
                    );
                    let count = if z_arg == 0 {
                        self.twilight.len()
                    } else {
                        self.glyph.len().saturating_sub(4)
                    };
                    self.consume_ops(count)?;
                    for p in 0..count {
                        if rz == z_arg && p == rp {
                            continue;
                        }
                        self.move_point(z_arg, p, shift)?;
                    }
                }
                0x38 => {
                    // SHPIX
                    let dist = self.pop()?;
                    let fv = self.gs.fv;
                    let (dx, dy) = if fv == (UNIT_ONE, 0) {
                        (dist, 0)
                    } else if fv == (0, UNIT_ONE) {
                        (0, dist)
                    } else {
                        (
                            mul_div_pow2_round(dist, fv.0, 14),
                            mul_div_pow2_round(dist, fv.1, 14),
                        )
                    };
                    let count = self.gs.loop_count;
                    self.gs.loop_count = 1;
                    if count > 0 {
                        self.consume_ops(count as usize)?;
                        for _ in 0..count {
                            let p = self.pop_usize()?;
                            let z = self.zone_mut(self.gs.zp2);
                            let cur = z.cur.get_mut(p).ok_or(())?;
                            if fv.0 != 0 {
                                cur.0 = cur.0.wrapping_add(dx);
                                z.touch[p] |= TOUCH_X;
                            }
                            if fv.1 != 0 {
                                cur.1 = cur.1.wrapping_add(dy);
                                z.touch[p] |= TOUCH_Y;
                            }
                        }
                    }
                }
                0x39 => {
                    // IP
                    let org1 = self.project(
                        *self.zone(self.gs.zp0).org.get(self.gs.rp1).ok_or(())?,
                        self.gs.dpv,
                    );
                    let org2 = self.project(
                        *self.zone(self.gs.zp1).org.get(self.gs.rp2).ok_or(())?,
                        self.gs.dpv,
                    );
                    let cur1 = self.project(
                        *self.zone(self.gs.zp0).cur.get(self.gs.rp1).ok_or(())?,
                        self.gs.pv,
                    );
                    let cur2 = self.project(
                        *self.zone(self.gs.zp1).cur.get(self.gs.rp2).ok_or(())?,
                        self.gs.pv,
                    );
                    let org_range = i64::from(org2) - i64::from(org1);
                    let cur_range = i64::from(cur2) - i64::from(cur1);

                    let count = self.gs.loop_count;
                    self.gs.loop_count = 1;
                    if count > 0 {
                        self.consume_ops(count as usize)?;
                        for _ in 0..count {
                            let p = self.pop_usize()?;
                            let org_p = self.project(
                                *self.zone(self.gs.zp2).org.get(p).ok_or(())?,
                                self.gs.dpv,
                            );
                            let cur_p = self
                                .project(*self.zone(self.gs.zp2).cur.get(p).ok_or(())?, self.gs.pv);
                            let new_pos = if org_range != 0 {
                                cur1.wrapping_add(mul_div_round(
                                    i64::from(org_p) - i64::from(org1),
                                    cur_range,
                                    org_range,
                                ) as i32)
                            } else {
                                cur1.wrapping_add(org_p.wrapping_sub(org1))
                            };
                            self.move_point(self.gs.zp2, p, new_pos.wrapping_sub(cur_p))?;
                        }
                    }
                }
                0x3A | 0x3B => {
                    // MSIRP[a]
                    let dist = self.pop()?;
                    let p = self.pop_usize()?;
                    if self.gs.zp1 == 0 {
                        let ref_org = *self.zone(self.gs.zp0).org.get(self.gs.rp0).ok_or(())?;
                        let tz = self.zone_mut(0);
                        *tz.org.get_mut(p).ok_or(())? = ref_org;
                        *tz.cur.get_mut(p).ok_or(())? = ref_org;
                    }
                    let cur_rp0 = self.project(
                        *self.zone(self.gs.zp0).cur.get(self.gs.rp0).ok_or(())?,
                        self.gs.pv,
                    );
                    let cur_p =
                        self.project(*self.zone(self.gs.zp1).cur.get(p).ok_or(())?, self.gs.pv);
                    let delta = cur_rp0.wrapping_add(dist).wrapping_sub(cur_p);
                    self.move_point(self.gs.zp1, p, delta)?;
                    self.gs.rp1 = self.gs.rp0;
                    self.gs.rp2 = p;
                    if (op & 1) != 0 {
                        self.gs.rp0 = p;
                    }
                }
                0x3C => {
                    // ALIGNRP
                    let cur_rp0 = self.project(
                        *self.zone(self.gs.zp0).cur.get(self.gs.rp0).ok_or(())?,
                        self.gs.pv,
                    );
                    let count = self.gs.loop_count;
                    self.gs.loop_count = 1;
                    if count > 0 {
                        self.consume_ops(count as usize)?;
                        for _ in 0..count {
                            let p = self.pop_usize()?;
                            let cur_p = self
                                .project(*self.zone(self.gs.zp1).cur.get(p).ok_or(())?, self.gs.pv);
                            self.move_point(self.gs.zp1, p, cur_rp0.wrapping_sub(cur_p))?;
                        }
                    }
                }
                0x3D => self.gs.round_state = RoundState::DoubleGrid,
                0x3E | 0x3F => {
                    // MIAP[a]
                    let cvt_idx = self.pop_usize()?;
                    let p = self.pop_usize()?;
                    let mut dist = self.cvt.get(cvt_idx).copied().unwrap_or(0);
                    let round_flag = (op & 1) != 0;
                    if self.gs.zp0 == 0 {
                        let z = self.zone_mut(0);
                        *z.org.get_mut(p).ok_or(())? = (0, 0);
                        *z.cur.get_mut(p).ok_or(())? = (0, 0);
                        self.move_point_orig(0, p, dist)?;
                        if round_flag {
                            dist = self.round(dist);
                        }
                        self.move_point(0, p, dist)?;
                    } else {
                        let cur_p = self.project(*self.zone(1).cur.get(p).ok_or(())?, self.gs.pv);
                        if round_flag {
                            if (i64::from(dist) - i64::from(cur_p)).abs()
                                > i64::from(self.gs.control_value_cut_in)
                            {
                                dist = cur_p;
                            }
                            dist = self.round(dist);
                        }
                        self.move_point(1, p, dist.wrapping_sub(cur_p))?;
                    }
                    self.gs.rp0 = p;
                    self.gs.rp1 = p;
                }

                // ---- Push / Storage / CVT / Measurements ----
                0x40 => {
                    // NPUSHB
                    if ip >= len {
                        return Err(());
                    }
                    let n = usize::from(code[ip]);
                    ip += 1;
                    if ip + n > len || self.stack.len() + n > self.stack_cap {
                        return Err(());
                    }
                    self.consume_ops(n)?;
                    self.stack
                        .extend(code[ip..ip + n].iter().map(|&b| i32::from(b)));
                    ip += n;
                }
                0x41 => {
                    // NPUSHW
                    if ip >= len {
                        return Err(());
                    }
                    let n = usize::from(code[ip]);
                    ip += 1;
                    if ip + n * 2 > len || self.stack.len() + n > self.stack_cap {
                        return Err(());
                    }
                    self.consume_ops(n)?;
                    for chunk in code[ip..ip + n * 2].chunks_exact(2) {
                        self.stack
                            .push(i32::from(i16::from_be_bytes([chunk[0], chunk[1]])));
                    }
                    ip += n * 2;
                }
                0xB0..=0xB7 => {
                    // PUSHB[n]
                    let n = usize::from(op - 0xB0) + 1;
                    if ip + n > len || self.stack.len() + n > self.stack_cap {
                        return Err(());
                    }
                    self.stack
                        .extend(code[ip..ip + n].iter().map(|&b| i32::from(b)));
                    ip += n;
                }
                0xB8..=0xBF => {
                    // PUSHW[n]
                    let n = usize::from(op - 0xB8) + 1;
                    if ip + n * 2 > len || self.stack.len() + n > self.stack_cap {
                        return Err(());
                    }
                    for chunk in code[ip..ip + n * 2].chunks_exact(2) {
                        self.stack
                            .push(i32::from(i16::from_be_bytes([chunk[0], chunk[1]])));
                    }
                    ip += n * 2;
                }
                0x42 => {
                    // WS
                    let val = self.pop()?;
                    let idx = self.pop_usize()?;
                    if idx < self.storage.len() {
                        *self.storage_dirty = true;
                        self.storage[idx] = val;
                    } else if idx < MAX_STORAGE {
                        *self.storage_dirty = true;
                        self.storage.resize(idx + 1, 0);
                        self.storage[idx] = val;
                    }
                }
                0x43 => {
                    // RS
                    let idx = self.pop_usize()?;
                    let val = self.storage.get(idx).copied().unwrap_or(0);
                    self.push(val)?;
                }
                0x44 => {
                    // WCVTP
                    let val = self.pop()?;
                    let idx = self.pop_usize()?;
                    if idx < self.cvt.len() {
                        *self.cvt_dirty = true;
                        self.cvt[idx] = val;
                    } else if idx < MAX_CVT {
                        *self.cvt_dirty = true;
                        self.cvt.resize(idx + 1, 0);
                        self.cvt[idx] = val;
                    }
                }
                0x70 => {
                    // WCVTF (FUnits -> 26.6)
                    let val = self.pop()?;
                    let idx = self.pop_usize()?;
                    let scaled = mul_div_round(
                        i64::from(val),
                        i64::from(self.ppem) * 64,
                        i64::from(self.units_per_em),
                    ) as i32;
                    if idx < self.cvt.len() {
                        *self.cvt_dirty = true;
                        self.cvt[idx] = scaled;
                    } else if idx < MAX_CVT {
                        *self.cvt_dirty = true;
                        self.cvt.resize(idx + 1, 0);
                        self.cvt[idx] = scaled;
                    }
                }
                0x45 => {
                    // RCVT
                    let idx = self.pop_usize()?;
                    let val = self.cvt.get(idx).copied().unwrap_or(0);
                    self.push(val)?;
                }
                0x46 => {
                    // GC[0] (current)
                    let p = self.pop_usize()?;
                    let c = self.project(*self.zone(self.gs.zp2).cur.get(p).ok_or(())?, self.gs.pv);
                    self.push(c)?;
                }
                0x47 => {
                    // GC[1] (original)
                    let p = self.pop_usize()?;
                    let c =
                        self.project(*self.zone(self.gs.zp2).org.get(p).ok_or(())?, self.gs.dpv);
                    self.push(c)?;
                }
                0x48 => {
                    // SCFS
                    let val = self.pop()?;
                    let p = self.pop_usize()?;
                    let cur_p =
                        self.project(*self.zone(self.gs.zp2).cur.get(p).ok_or(())?, self.gs.pv);
                    self.move_point(self.gs.zp2, p, val.wrapping_sub(cur_p))?;
                    if self.gs.zp2 == 0 {
                        let c = self.twilight.cur[p];
                        self.twilight.org[p] = c;
                    }
                }
                0x49 => {
                    // MD[0] (current / grid-fitted distance: p2 - p1)
                    let p1 = self.pop_usize()?;
                    let p2 = self.pop_usize()?;
                    let c1 = *self.zone(self.gs.zp0).cur.get(p1).ok_or(())?;
                    let c2 = *self.zone(self.gs.zp1).cur.get(p2).ok_or(())?;
                    let d = self.project(
                        (c2.0.wrapping_sub(c1.0), c2.1.wrapping_sub(c1.1)),
                        self.gs.pv,
                    );
                    self.push(d)?;
                }
                0x4A => {
                    // MD[1] (original distance: p2 - p1)
                    let p1 = self.pop_usize()?;
                    let p2 = self.pop_usize()?;
                    let o1 = *self.zone(self.gs.zp0).org.get(p1).ok_or(())?;
                    let o2 = *self.zone(self.gs.zp1).org.get(p2).ok_or(())?;
                    let d = self.project(
                        (o2.0.wrapping_sub(o1.0), o2.1.wrapping_sub(o1.1)),
                        self.gs.dpv,
                    );
                    self.push(d)?;
                }
                0x4B => self.push(self.ppem)?, // MPPEM
                0x4C => self.push(self.ppem)?, // MPS
                0x4D => self.gs.auto_flip = true,
                0x4E => self.gs.auto_flip = false,
                0x4F => {
                    // DEBUG (no-op)
                    self.pop()?;
                }

                // ---- Comparisons, branching, logic ----
                0x50 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(i32::from(a < b))?;
                }
                0x51 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(i32::from(a <= b))?;
                }
                0x52 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(i32::from(a > b))?;
                }
                0x53 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(i32::from(a >= b))?;
                }
                0x54 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(i32::from(a == b))?;
                }
                0x55 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(i32::from(a != b))?;
                }
                0x56 => {
                    // ODD: round(v) then check bit 6 (odd integer pixel)
                    let raw = self.pop()?;
                    let v = self.round(raw);
                    self.push(i32::from(((v >> 6) & 1) != 0))?;
                }
                0x57 => {
                    // EVEN
                    let raw = self.pop()?;
                    let v = self.round(raw);
                    self.push(i32::from(((v >> 6) & 1) == 0))?;
                }
                0x58 => {
                    // IF
                    let cond = self.pop()?;
                    if cond == 0 {
                        ip = skip_to_else_or_eif(code, ip, true, &mut self.ops_left)?;
                    }
                }
                0x59 => {} // EIF
                0x5A => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(i32::from(a != 0 && b != 0))?;
                }
                0x5B => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(i32::from(a != 0 || b != 0))?;
                }
                0x5C => {
                    let a = self.pop()?;
                    self.push(i32::from(a == 0))?;
                }
                0x78 => {
                    // JROT
                    let cond = self.pop()?;
                    let off = self.pop()?;
                    if cond != 0 {
                        let next = (op_ip as isize).checked_add(off as isize).ok_or(())?;
                        if next < 0 || (next as usize) > len {
                            return Err(());
                        }
                        ip = next as usize;
                    }
                }
                0x79 => {
                    // JROF
                    let cond = self.pop()?;
                    let off = self.pop()?;
                    if cond == 0 {
                        let next = (op_ip as isize).checked_add(off as isize).ok_or(())?;
                        if next < 0 || (next as usize) > len {
                            return Err(());
                        }
                        ip = next as usize;
                    }
                }

                // ---- Delta instructions ----
                0x5D | 0x71 | 0x72 => {
                    // DELTAP1, DELTAP2, DELTAP3
                    let band = match op {
                        0x5D => 0,
                        0x71 => 16,
                        _ => 32,
                    };
                    let n = self.pop_usize()?;
                    self.consume_ops(n)?;
                    for _ in 0..n {
                        let pt = self.pop_usize()?;
                        let arg = self.pop()?;
                        let target_ppem = self
                            .gs
                            .delta_base
                            .wrapping_add(band)
                            .wrapping_add((arg >> 4) & 0x0F);
                        if target_ppem == self.ppem {
                            let step = (arg & 0x0F) - 8;
                            let mag = if step >= 0 { step + 1 } else { step };
                            let shift = 6 - self.gs.delta_shift.clamp(0, 6);
                            let dist = mag << shift;
                            let fv = self.gs.fv;
                            let dx = mul_div_round(
                                i64::from(dist),
                                i64::from(fv.0),
                                i64::from(UNIT_ONE),
                            ) as i32;
                            let dy = mul_div_round(
                                i64::from(dist),
                                i64::from(fv.1),
                                i64::from(UNIT_ONE),
                            ) as i32;
                            let z = self.zone_mut(self.gs.zp0);
                            if let Some(cur) = z.cur.get_mut(pt) {
                                if fv.0 != 0 {
                                    cur.0 = cur.0.wrapping_add(dx);
                                    z.touch[pt] |= TOUCH_X;
                                }
                                if fv.1 != 0 {
                                    cur.1 = cur.1.wrapping_add(dy);
                                    z.touch[pt] |= TOUCH_Y;
                                }
                            }
                        }
                    }
                }
                0x73..=0x75 => {
                    // DELTAC1, DELTAC2, DELTAC3
                    let band = match op {
                        0x73 => 0,
                        0x74 => 16,
                        _ => 32,
                    };
                    let n = self.pop_usize()?;
                    self.consume_ops(n)?;
                    for _ in 0..n {
                        let idx = self.pop_usize()?;
                        let arg = self.pop()?;
                        let target_ppem = self
                            .gs
                            .delta_base
                            .wrapping_add(band)
                            .wrapping_add((arg >> 4) & 0x0F);
                        if target_ppem == self.ppem
                            && let Some(slot) = self.cvt.get_mut(idx)
                        {
                            *self.cvt_dirty = true;
                            let step = (arg & 0x0F) - 8;
                            let mag = if step >= 0 { step + 1 } else { step };
                            let shift = 6 - self.gs.delta_shift.clamp(0, 6);
                            *slot = slot.wrapping_add(mag << shift);
                        }
                    }
                }
                0x5E => self.gs.delta_base = self.pop()?,
                0x5F => self.gs.delta_shift = self.pop()?,

                // ---- Arithmetic & rounding ----
                0x60 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(a.wrapping_add(b))?;
                }
                0x61 => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(a.wrapping_sub(b))?;
                }
                0x62 => {
                    // DIV (26.6 / 26.6 -> 26.6)
                    let b = self.pop()?;
                    let a = self.pop()?;
                    if b == 0 {
                        return Err(());
                    }
                    let q = mul_div_round(i64::from(a), 64, i64::from(b)) as i32;
                    self.push(q)?;
                }
                0x63 => {
                    // MUL (26.6 * 26.6 -> 26.6)
                    let b = self.pop()?;
                    let a = self.pop()?;
                    let prod = mul_div_pow2_round(a, b, 6);
                    self.push(prod)?;
                }
                0x64 => {
                    let a = self.pop()?;
                    self.push(a.wrapping_abs())?;
                }
                0x65 => {
                    let a = self.pop()?;
                    self.push(a.wrapping_neg())?;
                }
                0x66 => {
                    let a = self.pop()?;
                    self.push(a & !63)?;
                }
                0x67 => {
                    let a = self.pop()?;
                    self.push(a.wrapping_add(63) & !63)?;
                }
                0x68..=0x6B => {
                    // ROUND[ab]
                    let v = self.pop()?;
                    let r = self.round(v);
                    self.push(r)?;
                }
                0x6C..=0x6F => {
                    // NROUND[ab] (no-op with zero engine compensation)
                    let v = self.pop()?;
                    self.push(v)?;
                }
                0x76 => {
                    let sel = self.pop()?;
                    self.set_super_round(sel, false);
                }
                0x77 => {
                    let sel = self.pop()?;
                    self.set_super_round(sel, true);
                }
                0x7A => self.gs.round_state = RoundState::Off,
                0x7C => self.gs.round_state = RoundState::UpToGrid,
                0x7D => self.gs.round_state = RoundState::DownToGrid,
                0x7E | 0x7F => {
                    // SANGW / AA (deprecated, pop 1)
                    self.pop()?;
                }

                // ---- Contour flags & misc ----
                0x80 => {
                    // FLIPPT
                    let count = self.gs.loop_count;
                    self.gs.loop_count = 1;
                    if count > 0 {
                        self.consume_ops(count as usize)?;
                        for _ in 0..count {
                            let p = self.pop_usize()?;
                            if let Some(flag) = self.glyph.on_curve.get_mut(p) {
                                *flag = !*flag;
                            }
                        }
                    }
                }
                0x81 | 0x82 => {
                    // FLIPRGON / FLIPRGOFF
                    let high = self.pop_usize()?;
                    let low = self.pop_usize()?;
                    let val = op == 0x81;
                    if low <= high && high < self.glyph.on_curve.len() {
                        self.consume_ops(high - low + 1)?;
                        for flag in &mut self.glyph.on_curve[low..=high] {
                            *flag = val;
                        }
                    }
                }
                0x85 => self.gs.scan_control = self.pop()?,
                0x88 => {
                    // GETINFO: selector bit 0 returns TrueType engine version per OpenType TT spec
                    // (version 35 = baseline grayscale-capable TrueType 1.66 interpreter).
                    let sel = self.pop()?;
                    let mut res = 0i32;
                    if (sel & 1) != 0 {
                        res |= 35;
                    }
                    self.push(res)?;
                }
                0x8B => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(a.max(b))?;
                }
                0x8C => {
                    let b = self.pop()?;
                    let a = self.pop()?;
                    self.push(a.min(b))?;
                }
                0x8D => self.gs.scan_type = self.pop()?,
                0x8E => {
                    // INSTCTRL (valid only in `prep`)
                    let selector = self.pop()?;
                    let value = self.pop()?;
                    if self.in_prep && (selector == 1 || selector == 2) {
                        let mask = selector as u8;
                        if value != 0 {
                            self.gs.instruct_control |= mask;
                        } else {
                            self.gs.instruct_control &= !mask;
                        }
                    }
                }

                // ---- MDRP[abcde] ----
                0xC0..=0xDF => {
                    let set_rp0 = (op & 0x10) != 0;
                    let keep_min = (op & 0x08) != 0;
                    let do_round = (op & 0x04) != 0;
                    let p = self.pop_usize()?;

                    let org_rp0 = *self.zone(self.gs.zp0).org.get(self.gs.rp0).ok_or(())?;
                    let org_p = *self.zone(self.gs.zp1).org.get(p).ok_or(())?;
                    let mut org_dist = self.project(
                        (
                            org_p.0.wrapping_sub(org_rp0.0),
                            org_p.1.wrapping_sub(org_rp0.1),
                        ),
                        self.gs.dpv,
                    );

                    if (i64::from(org_dist).abs() - i64::from(self.gs.single_width_value)).abs()
                        < i64::from(self.gs.single_width_cut_in)
                    {
                        org_dist = if org_dist >= 0 {
                            self.gs.single_width_value
                        } else {
                            self.gs.single_width_value.wrapping_neg()
                        };
                    }

                    let mut dist = if do_round {
                        self.round(org_dist)
                    } else {
                        org_dist
                    };
                    if keep_min {
                        if org_dist >= 0 {
                            if dist < self.gs.min_distance {
                                dist = self.gs.min_distance;
                            }
                        } else if dist > self.gs.min_distance.wrapping_neg() {
                            dist = self.gs.min_distance.wrapping_neg();
                        }
                    }

                    let cur_rp0 = self.project(
                        *self.zone(self.gs.zp0).cur.get(self.gs.rp0).ok_or(())?,
                        self.gs.pv,
                    );
                    let cur_p =
                        self.project(*self.zone(self.gs.zp1).cur.get(p).ok_or(())?, self.gs.pv);
                    let delta = cur_rp0.wrapping_add(dist).wrapping_sub(cur_p);
                    self.move_point(self.gs.zp1, p, delta)?;

                    self.gs.rp1 = self.gs.rp0;
                    self.gs.rp2 = p;
                    if set_rp0 {
                        self.gs.rp0 = p;
                    }
                }

                // ---- MIRP[abcde] ----
                0xE0..=0xFF => {
                    let set_rp0 = (op & 0x10) != 0;
                    let keep_min = (op & 0x08) != 0;
                    let do_round = (op & 0x04) != 0;
                    let cvt_idx = self.pop_usize()?;
                    let p = self.pop_usize()?;
                    let mut cvt_dist = self.cvt.get(cvt_idx).copied().unwrap_or(0);

                    if (i64::from(cvt_dist).abs() - i64::from(self.gs.single_width_value)).abs()
                        < i64::from(self.gs.single_width_cut_in)
                    {
                        cvt_dist = if cvt_dist >= 0 {
                            self.gs.single_width_value
                        } else {
                            self.gs.single_width_value.wrapping_neg()
                        };
                    }

                    if self.gs.zp1 == 0 {
                        let ref_org = *self.zone(self.gs.zp0).org.get(self.gs.rp0).ok_or(())?;
                        let tz = self.zone_mut(0);
                        *tz.org.get_mut(p).ok_or(())? = ref_org;
                        *tz.cur.get_mut(p).ok_or(())? = ref_org;
                        self.move_point_orig(0, p, cvt_dist)?;
                    }

                    let org_rp0 = *self.zone(self.gs.zp0).org.get(self.gs.rp0).ok_or(())?;
                    let org_p = *self.zone(self.gs.zp1).org.get(p).ok_or(())?;
                    let org_dist = self.project(
                        (
                            org_p.0.wrapping_sub(org_rp0.0),
                            org_p.1.wrapping_sub(org_rp0.1),
                        ),
                        self.gs.dpv,
                    );

                    if self.gs.auto_flip && (org_dist ^ cvt_dist) < 0 {
                        cvt_dist = cvt_dist.wrapping_neg();
                    }

                    let mut dist = if do_round {
                        let mut d = cvt_dist;
                        if self.gs.zp0 == self.gs.zp1
                            && (i64::from(d) - i64::from(org_dist)).abs()
                                > i64::from(self.gs.control_value_cut_in)
                        {
                            d = org_dist;
                        }
                        self.round(d)
                    } else {
                        cvt_dist
                    };

                    if keep_min {
                        if org_dist >= 0 {
                            if dist < self.gs.min_distance {
                                dist = self.gs.min_distance;
                            }
                        } else if dist > self.gs.min_distance.wrapping_neg() {
                            dist = self.gs.min_distance.wrapping_neg();
                        }
                    }

                    let cur_rp0 = self.project(
                        *self.zone(self.gs.zp0).cur.get(self.gs.rp0).ok_or(())?,
                        self.gs.pv,
                    );
                    let cur_p =
                        self.project(*self.zone(self.gs.zp1).cur.get(p).ok_or(())?, self.gs.pv);
                    let delta = cur_rp0.wrapping_add(dist).wrapping_sub(cur_p);
                    self.move_point(self.gs.zp1, p, delta)?;

                    self.gs.rp1 = self.gs.rp0;
                    self.gs.rp2 = p;
                    if set_rp0 {
                        self.gs.rp0 = p;
                    }
                }

                // ---- User-defined instruction (IDEF) or unknown opcode ----
                other => {
                    if let Some((start, end)) = self.get_idef(other) {
                        let body = self.fpgm.get(start..end).ok_or(())?;
                        self.run_program(body, depth + 1)?;
                    } else {
                        return Err(());
                    }
                }
            }
        }

        Ok(())
    }

    fn exec_iup(&mut self, is_x: bool) -> Result<(), ()> {
        let mask = if is_x { TOUCH_X } else { TOUCH_Y };
        let mut contour_start = 0usize;
        let glyph_pts = self.glyph.len().saturating_sub(4);

        for &ep in self.end_pts {
            if ep >= glyph_pts || ep < contour_start {
                break;
            }
            let start = contour_start;
            let end = ep;
            contour_start = ep + 1;
            self.consume_ops(end - start + 1)?;

            // Find first touched point in contour.
            let mut first_touched = None;
            for i in start..=end {
                if (self.glyph.touch[i] & mask) != 0 {
                    first_touched = Some(i);
                    break;
                }
            }
            let Some(first) = first_touched else {
                continue;
            };

            let mut prev = first;
            let mut cur_idx = first + 1;
            let mut touched_count = 1usize;

            while cur_idx <= end {
                if (self.glyph.touch[cur_idx] & mask) != 0 {
                    touched_count += 1;
                    iup_interpolate(self.glyph, prev, cur_idx, prev + 1, cur_idx, is_x);
                    prev = cur_idx;
                }
                cur_idx += 1;
            }

            if touched_count == 1 {
                // Single touched point: shift every other point in contour by its delta.
                let delta = if is_x {
                    self.glyph.cur[first]
                        .0
                        .wrapping_sub(self.glyph.org[first].0)
                } else {
                    self.glyph.cur[first]
                        .1
                        .wrapping_sub(self.glyph.org[first].1)
                };
                for i in start..=end {
                    if i == first {
                        continue;
                    }
                    if is_x {
                        self.glyph.cur[i].0 = self.glyph.cur[i].0.wrapping_add(delta);
                    } else {
                        self.glyph.cur[i].1 = self.glyph.cur[i].1.wrapping_add(delta);
                    }
                }
            } else {
                // Wrap around from last touched point `prev` to `first`.
                if prev < end {
                    iup_interpolate(self.glyph, prev, first, prev + 1, end + 1, is_x);
                }
                if first > start {
                    iup_interpolate(self.glyph, prev, first, start, first, is_x);
                }
            }
        }
        Ok(())
    }
}

fn iup_interpolate(
    zone: &mut Zone,
    p1: usize,
    p2: usize,
    range_start: usize,
    range_end: usize,
    is_x: bool,
) {
    if range_start >= range_end {
        return;
    }
    let (mut o1, mut c1, mut o2, mut c2) = if is_x {
        (
            zone.org[p1].0,
            zone.cur[p1].0,
            zone.org[p2].0,
            zone.cur[p2].0,
        )
    } else {
        (
            zone.org[p1].1,
            zone.cur[p1].1,
            zone.org[p2].1,
            zone.cur[p2].1,
        )
    };
    if o1 > o2 {
        std::mem::swap(&mut o1, &mut o2);
        std::mem::swap(&mut c1, &mut c2);
    }
    let d1 = c1.wrapping_sub(o1);
    let d2 = c2.wrapping_sub(o2);
    let o_span = i64::from(o2) - i64::from(o1);
    let c_span = i64::from(c2) - i64::from(c1);

    for i in range_start..range_end {
        let ou = if is_x { zone.org[i].0 } else { zone.org[i].1 };
        let val = if ou <= o1 {
            ou.wrapping_add(d1)
        } else if ou >= o2 {
            ou.wrapping_add(d2)
        } else {
            c1.wrapping_add(mul_div_round(i64::from(ou) - i64::from(o1), c_span, o_span) as i32)
        };
        if is_x {
            zone.cur[i].0 = val;
        } else {
            zone.cur[i].1 = val;
        }
    }
}

/// Skip past PUSH immediate payloads when scanning for `ELSE`/`EIF`/`ENDF`.
#[inline]
fn advance_past_push(code: &[u8], op: u8, ip: usize) -> Result<usize, ()> {
    let next = match op {
        0x40 => {
            let n = usize::from(*code.get(ip).ok_or(())?);
            ip.checked_add(1 + n).ok_or(())?
        }
        0x41 => {
            let n = usize::from(*code.get(ip).ok_or(())?);
            ip.checked_add(1 + n * 2).ok_or(())?
        }
        0xB0..=0xB7 => ip.checked_add(usize::from(op - 0xB0) + 1).ok_or(())?,
        0xB8..=0xBF => ip.checked_add((usize::from(op - 0xB8) + 1) * 2).ok_or(())?,
        _ => ip,
    };
    if next > code.len() { Err(()) } else { Ok(next) }
}

fn skip_to_else_or_eif(
    code: &[u8],
    mut ip: usize,
    stop_at_else: bool,
    ops_left: &mut usize,
) -> Result<usize, ()> {
    let mut depth = 0usize;
    while ip < code.len() {
        let cur = ip;
        let op = code[ip];
        ip += 1;
        match op {
            0x58 => depth += 1, // nested IF
            0x1B if depth == 0 && stop_at_else => {
                if *ops_left == 0 {
                    return Err(());
                }
                *ops_left -= 1;
                return Ok(ip);
            }
            0x59 => {
                if *ops_left == 0 {
                    return Err(());
                }
                *ops_left -= 1;
                if depth == 0 {
                    return Ok(ip);
                }
                depth -= 1;
                continue;
            }
            _ => ip = advance_past_push(code, op, ip)?,
        }
        let step = ip - cur;
        if step > *ops_left {
            *ops_left = 0;
            return Err(());
        }
        *ops_left -= step;
    }
    Err(())
}

fn skip_to_endf(code: &[u8], mut ip: usize, ops_left: &mut usize) -> Result<usize, ()> {
    while ip < code.len() {
        let cur = ip;
        let op = code[ip];
        if op == 0x2D {
            if *ops_left == 0 {
                return Err(());
            }
            *ops_left -= 1;
            return Ok(ip);
        }
        ip = advance_past_push(code, op, ip + 1)?;
        let step = ip - cur;
        if step > *ops_left {
            *ops_left = 0;
            return Err(());
        }
        *ops_left -= step;
    }
    Err(())
}

/// Computes the 2D displacement `(dx, dy)` along unit freedom vector `fv` required to change
/// a point's projection along unit projection vector `pv` by `dist` (in 26.6 fixed-point).
///
/// Solving `(t * fv) · pv = dist` yields `t = dist / (fv · pv)`, so
/// `(dx, dy) = (dist * fv.x / dot, dist * fv.y / dot)` where `dot = dot14(fv, pv)`.
/// When `dot == 0` (`fv ⊥ pv`), movement along `fv` has zero component along `pv` and the
/// equation has no finite solution, so the displacement is `(0, 0)`.
#[inline]
fn projected_displacement(dist: i32, fv: (i32, i32), pv: (i32, i32)) -> (i32, i32) {
    let dot = dot14(fv.0, fv.1, pv.0, pv.1);
    if dot == 0 {
        return (0, 0);
    }
    let dx = mul_div_round(i64::from(dist), i64::from(fv.0), i64::from(dot))
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    let dy = mul_div_round(i64::from(dist), i64::from(fv.1), i64::from(dot))
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
    (dx, dy)
}

#[inline]
fn mul_div_pow2_round(a: i32, b: i32, shift: u32) -> i32 {
    let neg = (a < 0) ^ (b < 0);
    let prod = u64::from(a.unsigned_abs()) * u64::from(b.unsigned_abs());
    let q = ((prod + (1u64 << (shift - 1))) >> shift) as i32;
    if neg { q.wrapping_neg() } else { q }
}

#[inline]
fn mul_div_round(a: i64, b: i64, c: i64) -> i64 {
    if c == 0 {
        return 0;
    }
    let neg = (a < 0) ^ (b < 0) ^ (c < 0);
    let ua = a.unsigned_abs();
    let ub = b.unsigned_abs();
    let uc = c.unsigned_abs();
    let q = if let Some(prod) = ua.checked_mul(ub)
        && let Some(num) = prod.checked_add(uc >> 1)
    {
        (num / uc) as i64
    } else {
        let prod = u128::from(ua) * u128::from(ub);
        let den = u128::from(uc);
        ((prod + (den >> 1)) / den) as i64
    };
    if neg { q.wrapping_neg() } else { q }
}

#[inline]
fn mul_div_round_i128(a: i128, b: i128, c: i128) -> i128 {
    if c == 0 {
        return 0;
    }
    let neg = (a < 0) ^ (b < 0) ^ (c < 0);
    let ua = a.unsigned_abs();
    let ub = b.unsigned_abs();
    let uc = c.unsigned_abs();
    // Use f64 fallback only if `ua * ub` would exceed u128.
    let q = if let Some(prod) = ua.checked_mul(ub) {
        prod.saturating_add(uc / 2) / uc
    } else {
        ((ua as f64) * (ub as f64) / (uc as f64)).round() as u128
    };
    let q_i = q as i128;
    if neg { q_i.wrapping_neg() } else { q_i }
}

#[inline]
fn dot14(dx: i32, dy: i32, vx: i32, vy: i32) -> i32 {
    let sum = i64::from(dx) * i64::from(vx) + i64::from(dy) * i64::from(vy);
    if sum >= 0 {
        ((sum + 0x2000) >> 14) as i32
    } else {
        (-((-sum + 0x2000) >> 14)) as i32
    }
}

fn unit_vector(dx: i32, dy: i32, perpendicular: bool) -> (i32, i32) {
    let (vx, vy) = if perpendicular {
        (-i64::from(dy), i64::from(dx))
    } else {
        (i64::from(dx), i64::from(dy))
    };
    if vx == 0 && vy == 0 {
        return if perpendicular {
            (0, UNIT_ONE)
        } else {
            (UNIT_ONE, 0)
        };
    }
    let fx = vx as f64;
    let fy = vy as f64;
    let len = fx.hypot(fy);
    if len == 0.0 || !len.is_finite() {
        return (UNIT_ONE, 0);
    }
    let ux = (fx * f64::from(UNIT_ONE) / len).round() as i32;
    let uy = (fy * f64::from(UNIT_ONE) / len).round() as i32;
    (ux, uy)
}

/// Clamps raw stack inputs `(x, y)` to signed 2.14 (`i16`) bounds and normalizes any non-zero
/// vector to unit length `UNIT_ONE` (defaulting `(0, 0)` safely to `(UNIT_ONE, 0)`).
fn normalize_vector_from_stack(x: i32, y: i32) -> (i32, i32) {
    let cx = x.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    let cy = y.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    if cx == 0 && cy == 0 {
        return (UNIT_ONE, 0);
    }
    if cy == 0 {
        return if cx > 0 {
            (UNIT_ONE, 0)
        } else {
            (-UNIT_ONE, 0)
        };
    }
    if cx == 0 {
        return if cy > 0 {
            (0, UNIT_ONE)
        } else {
            (0, -UNIT_ONE)
        };
    }
    unit_vector(cx, cy, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vm_shifts_and_interpolates_points_with_fdef_call_and_iup() {
        // FDEF 0: PUSHB[1] 0 (pt 0), PUSHW[1] 256 (4 px in 26.6), SHPIX, ENDF
        let fpgm = [0xB0, 0x00, 0x2C, 0xB0, 0x00, 0xB8, 0x01, 0x00, 0x38, 0x2D];
        let prep: &[u8] = &[];
        let vm = PreparedVm::init(1024, &fpgm, prep, &[], MaxpVmLimits::default());

        // 4-point square contour (0,0)-(100,0)-(100,100)-(0,100)
        let mut xs = [0.0, 100.0, 100.0, 0.0];
        let mut ys = [0.0, 0.0, 100.0, 100.0];
        let mut on = [true; 4];
        let end_pts = [3];

        // SVTCA[x], PUSHB[1] 0, CALL, IUP[x]
        let inst = [0x01, 0xB0, 0x00, 0x2B, 0x31];
        assert!(vm.execute_glyph(&inst, &mut xs, &mut ys, &mut on, &end_pts, 0, 0, 500.0));
        // At ppem=256, upem=1024: 1 FUnit = 16 in 26.6, so 256 in 26.6 = +16 FUnits!
        // Single touched point shifts entire contour by +16 FUnits along X.
        for (&got, expected) in xs.iter().zip([16.0, 116.0, 116.0, 16.0]) {
            assert!(
                (got - expected).abs() < 1e-6,
                "got {got}, expected {expected}"
            );
        }
        assert_eq!(ys, [0.0, 0.0, 100.0, 100.0]);
    }

    #[test]
    fn vm_hostile_infinite_loop_and_recursive_call_hit_budget_cleanly() {
        let vm = PreparedVm::init(1024, &[], &[], &[], MaxpVmLimits::default());
        let mut xs = [10.0, 20.0];
        let mut ys = [30.0, 40.0];
        let mut on = [true, true];

        // PUSHB[1] 0xFE (-2 signed via PUSHW -3), JMPR -> infinite backward jump
        let loop_inst = [0xB8, 0xFF, 0xFD, 0x1C];
        assert!(!vm.execute_glyph(&loop_inst, &mut xs, &mut ys, &mut on, &[1], 0, 0, 500.0));
        // Unmodified on failure:
        assert_eq!(xs, [10.0, 20.0]);
        assert_eq!(ys, [30.0, 40.0]);

        // Recursive FDEF 0 calling itself:
        let rec_fpgm = [0xB0, 0x00, 0x2C, 0xB0, 0x00, 0x2B, 0x2D];
        let vm2 = PreparedVm::init(1024, &rec_fpgm, &[], &[], MaxpVmLimits::default());
        let call_inst = [0xB0, 0x00, 0x2B];
        assert!(!vm2.execute_glyph(&call_inst, &mut xs, &mut ys, &mut on, &[1], 0, 0, 500.0));
        assert_eq!(xs, [10.0, 20.0]);
    }

    #[test]
    fn vm_instctrl_disables_glyph_instructions() {
        // prep: PUSHB[2] 1 1, INSTCTRL -> sets bit 0 (disable glyph instructions)
        let prep = [0xB1, 0x01, 0x01, 0x8E];
        let vm = PreparedVm::init(1024, &[], &prep, &[], MaxpVmLimits::default());
        let mut xs = [0.0, 100.0];
        let mut ys = [0.0, 100.0];
        let mut on = [true, true];
        // SHPIX pt 0 by 256
        let inst = [0x01, 0xB0, 0x00, 0xB8, 0x01, 0x00, 0x38];
        assert!(!vm.execute_glyph(&inst, &mut xs, &mut ys, &mut on, &[1], 0, 0, 500.0));
        assert_eq!(xs, [0.0, 100.0]);
    }

    #[test]
    fn vm_cvt_miap_msirp_if_else_and_div_by_zero_guard() {
        // CVT[0] = 200 FUnits, CVT[1] = 100 FUnits.
        let cvt = [200i16, 100i16];
        let vm = PreparedVm::init(1024, &[], &[], &cvt, MaxpVmLimits::default());

        // Contour with 4 points: move pt 0 to CVT[0] (200) via MIAP[0], then move pt 1 to rp0 + 100
        // via MSIRP[0] (at ppem=256, upem=1024, 100 FUnits = 1600 in 26.6), then IUP[x].
        let mut xs = [0.0, 50.0, 100.0, 50.0];
        let mut ys = [0.0, 0.0, 100.0, 100.0];
        let mut on = [true; 4];
        let inst = [
            0x01, // SVTCA[x]
            0xB1, 0x00, 0x00, // PUSHB[2] pt=0, cvt=0
            0x3E, // MIAP[0] -> pt 0 moves to 200 FUnits, rp0 = 0
            0xB0, 0x01, // PUSHB[1] pt=1
            0xB8, 0x06, 0x40, // PUSHW[1] 1600 (= 100 FUnits in 26.6)
            0x3A, // MSIRP[0] -> pt 1 moves to 200 + 100 = 300 FUnits
            // Conditional branch: PUSHB[1] 0, IF, PUSHB[1] 0, PUSHB[1] 0, DIV, ELSE, PUSHB[1] 1, POP, EIF
            0xB0, 0x00, 0x58, 0xB1, 0x00, 0x00, 0x62, 0x1B, 0xB0, 0x01, 0x21, 0x59,
            0x31, // IUP[x]
        ];
        assert!(vm.execute_glyph(&inst, &mut xs, &mut ys, &mut on, &[3], 0, 0, 500.0));
        assert!((xs[0] - 200.0).abs() < 1e-6);
        assert!((xs[1] - 300.0).abs() < 1e-6);
        // pt 2 (orig 100 >= max(0, 50)) shifts by pt 1's delta (+250) -> 350.0
        assert!((xs[2] - 350.0).abs() < 1e-6);

        // Division by zero fails cleanly without modifying coordinates.
        let mut xs_err = [10.0, 20.0];
        let mut ys_err = [30.0, 40.0];
        let mut on_err = [true, true];
        let div0 = [0xB1, 0x40, 0x00, 0x62];
        assert!(!vm.execute_glyph(
            &div0,
            &mut xs_err,
            &mut ys_err,
            &mut on_err,
            &[1],
            0,
            0,
            500.0
        ));
        assert_eq!(xs_err, [10.0, 20.0]);
    }

    #[test]
    fn vm_empty_fdef_loopcall_huge_count_hits_budget_cleanly() {
        use std::time::Instant;

        // FDEF 0: ENDF (empty body)
        let fpgm = [0xB0, 0x00, 0x2C, 0x2D];
        let vm = PreparedVm::init(1024, &fpgm, &[], &[], MaxpVmLimits::default());
        let mut xs = [10.0, 20.0];
        let mut ys = [30.0, 40.0];
        let mut on = [true, true];

        // PUSHW[1] 0x7FFF (32767), PUSHW[1] 0x7FFF (32767), MUL (large count), PUSHB[1] 0, LOOPCALL
        let inst = [
            0xB8, 0x7F, 0xFF, // count_a = 32767
            0xB8, 0x7F, 0xFF, // count_b = 32767
            0x63, // MUL -> ~16M
            0xB0, 0x00, // fn_id = 0
            0x2A, // LOOPCALL
        ];
        let t0 = Instant::now();
        assert!(!vm.execute_glyph(&inst, &mut xs, &mut ys, &mut on, &[1], 0, 0, 500.0));
        assert!(t0.elapsed().as_millis() < 50);
        assert_eq!(xs, [10.0, 20.0]);
    }

    #[test]
    fn vm_hostile_65535_point_iup_loop_hits_work_budget_quickly() {
        use std::time::Instant;

        let vm = PreparedVm::init(1024, &[], &[], &[], MaxpVmLimits::default());
        let n = 65_535usize;
        let mut xs = vec![0.0; n];
        let mut ys = vec![0.0; n];
        let mut on = vec![true; n];
        let end_pts = [n - 1];

        // Touch pt 0, then repeat IUP[x] 10 times: 1st IUP charges 65,535 ops, 2nd exceeds 100,000.
        let mut inst = vec![0x01, 0xB0, 0x00, 0xB0, 0x40, 0x38];
        inst.extend(std::iter::repeat_n(0x31u8, 10));

        let t0 = Instant::now();
        assert!(!vm.execute_glyph(&inst, &mut xs, &mut ys, &mut on, &end_pts, 0, 0, 500.0));
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_millis() < 50,
            "65,535-point IUP loop took {:?} (expected < 50 ms)",
            elapsed
        );
    }

    #[test]
    fn vm_round_i32_min_never_panics_in_any_rounding_mode() {
        let vm = PreparedVm::init(1024, &[], &[], &[], MaxpVmLimits::default());
        let mut xs = [0.0, 100.0];
        let mut ys = [0.0, 100.0];
        let mut on = [true, true];

        // Construct i32::MIN on stack: (-32768) * (4194304 in 26.6 = 65536*64) via repeated ADD/MUL:
        // PUSHW -32768 -> -32768; MUL by 64*65536/64: easiest is PUSHW -32768, PUSHW 2048, MUL -> -1048576,
        // PUSHW 2048*64? Even simpler: -32768, DUP, ADD = -65536; repeat DUP+ADD 16 times -> -2^31 = i32::MIN!
        let mut inst = vec![0xB8, 0x80, 0x00]; // PUSHW -32768 (-2^15)
        for _ in 0..16 {
            inst.push(0x20); // DUP
            inst.push(0x60); // ADD -> wraps cleanly at 2^31 = i32::MIN
        }
        // Exercise ROUND in Grid, HalfGrid, DoubleGrid, DownToGrid, UpToGrid, Super, Super45:
        let modes: &[&[u8]] = &[
            &[0x18],             // RTG
            &[0x19],             // RTHG
            &[0x3D],             // RTDG
            &[0x7D],             // RDTG
            &[0x7C],             // RUTG
            &[0xB0, 0x45, 0x76], // SROUND
            &[0xB0, 0x45, 0x77], // S45ROUND
        ];
        for mode in modes {
            inst.extend_from_slice(mode);
            inst.push(0x20); // DUP i32::MIN
            inst.push(0x68); // ROUND[0]
            inst.push(0x21); // POP result
        }
        inst.push(0x21); // POP remaining i32::MIN

        assert!(vm.execute_glyph(&inst, &mut xs, &mut ys, &mut on, &[1], 0, 0, 500.0));
    }

    #[test]
    fn vm_unnormalized_spvfs_and_sfvfs_normalize_safely() {
        let vm = PreparedVm::init(1024, &[], &[], &[], MaxpVmLimits::default());
        let mut xs = [0.0, 100.0];
        let mut ys = [0.0, 100.0];
        let mut on = [true, true];

        // 1. SPVFS with (0, 0) -> safely falls back to (UNIT_ONE, 0) without division by zero.
        // 2. SFVFS with unnormalized (30000, 0) -> normalized to (16384, 0).
        // 3. SPVFS with (20000, 20000) -> normalized to (~11585, ~11585), then SHPIX pt 0 by 256.
        let inst = [
            0xB1, 0x00, 0x00, 0x0A, // PUSHB 0, 0; SPVFS
            0xB8, 0x75, 0x30, 0xB0, 0x00, 0x0B, // PUSHW 30000, PUSHB 0; SFVFS
            0xB9, 0x4E, 0x20, 0x4E, 0x20, 0x0A, // PUSHW 20000, 20000; SPVFS
            0xB0, 0x00, 0xB8, 0x01, 0x00, 0x38, // SHPIX pt 0 by 256 along normalized fv=(1,0)
        ];
        assert!(vm.execute_glyph(&inst, &mut xs, &mut ys, &mut on, &[1], 0, 0, 500.0));
        assert!((xs[0] - 16.0).abs() < 1e-6);
        assert!((ys[0] - 0.0).abs() < 1e-6);

        // Direct unit check on extreme stack values.
        assert_eq!(normalize_vector_from_stack(0, 0), (UNIT_ONE, 0));
        assert_eq!(normalize_vector_from_stack(i32::MAX, 0), (UNIT_ONE, 0));
        assert_eq!(normalize_vector_from_stack(i32::MIN, 0), (-UNIT_ONE, 0));
        let (ux, uy) = normalize_vector_from_stack(i32::MAX, i32::MAX);
        let len = (f64::from(ux)).hypot(f64::from(uy));
        assert!((len - f64::from(UNIT_ONE)).abs() < 2.0);
    }

    #[test]
    fn vm_deltap_marks_point_touched_for_subsequent_iup() {
        let vm = PreparedVm::init(1024, &[], &[], &[], MaxpVmLimits::default());
        let mut xs = [0.0, 100.0, 100.0, 0.0];
        let mut ys = [0.0, 0.0, 100.0, 100.0];
        let mut on = [true; 4];

        // At ppem = 256: set SDB = 256, SDS = 0 (step = 1 px = 64 in 26.6 = 4 FUnits at upem=1024).
        // DELTAP1: arg = 0x0F (band offset 0 -> ppem 256, mag = +8 -> +512 in 26.6 = +32 FUnits),
        // pt = 0, count = 1, then IUP[x]. Because DELTAP marks pt 0 touched along X, IUP shifts
        // the entire contour by +32 FUnits!
        let inst = [
            0x01, // SVTCA[x]
            0xB8, 0x01, 0x00, 0x5E, // PUSHW 256, SDB
            0xB0, 0x00, 0x5F, // PUSHB 0, SDS
            0xB2, 0x0F, 0x00, 0x01, // PUSHB arg=0x0F, pt=0, n=1
            0x5D, // DELTAP1
            0x31, // IUP[x]
        ];
        assert!(vm.execute_glyph(&inst, &mut xs, &mut ys, &mut on, &[3], 0, 0, 500.0));
        for (&got, expected) in xs.iter().zip([32.0, 132.0, 132.0, 32.0]) {
            assert!(
                (got - expected).abs() < 1e-6,
                "got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn stroke_constructed_font_detection_is_purely_structural() {
        // Empty `glyf`/`loca` or absent `fpgm` must NOT run bytecode hinting.
        assert!(!requires_bytecode_hinting(
            Some(&[0x2C, 0x2D]),
            &[],
            &[],
            &[],
            0,
            0,
        ));
        assert!(!requires_bytecode_hinting(
            None,
            &[0u8; 32],
            &[0u8; 4],
            &[],
            0,
            1
        ));

        // Pure composite-bytecode architecture: non-empty `fpgm` (even compact) + instructed
        // composite glyph + zero instructed simple glyphs.
        let compact_fpgm = [0xB0u8, 0x00, 0x2C, 0x2D];
        let mut comp_glyph = Vec::new();
        comp_glyph.extend_from_slice(&(-1i16).to_be_bytes()); // composite
        comp_glyph.extend_from_slice(&[0u8; 8]); // bbox
        // 1 component with WE_HAVE_INSTRUCTIONS (0x0100), gid=0, 8-bit xy args
        comp_glyph.extend_from_slice(&0x0102u16.to_be_bytes());
        comp_glyph.extend_from_slice(&0u16.to_be_bytes());
        comp_glyph.extend_from_slice(&[0u8, 0u8]);
        let loca = [
            0u16.to_be_bytes(),
            ((comp_glyph.len() / 2) as u16).to_be_bytes(),
        ]
        .concat();

        assert!(requires_bytecode_hinting(
            Some(&compact_fpgm),
            &comp_glyph,
            &loca,
            &[],
            0,
            1,
        ));

        // Normal hinted font (instructed simple glyph + 2-component instructed diacritic) must NOT
        // trigger stroke-constructed VM execution.
        let mut simple_hinted = Vec::new();
        simple_hinted.extend_from_slice(&1i16.to_be_bytes()); // 1 contour
        simple_hinted.extend_from_slice(&[0u8; 8]); // bbox
        simple_hinted.extend_from_slice(&0u16.to_be_bytes()); // endPts[0]
        simple_hinted.extend_from_slice(&2u16.to_be_bytes()); // 2 bytes of instructions
        simple_hinted.extend_from_slice(&[0x01, 0x31]); // instructions
        let mut glyf_normal = simple_hinted.clone();
        let g1_off = glyf_normal.len();
        glyf_normal.extend_from_slice(&comp_glyph);
        let loca_normal = [
            0u32.to_be_bytes(),
            (g1_off as u32).to_be_bytes(),
            (glyf_normal.len() as u32).to_be_bytes(),
        ]
        .concat();
        assert!(!requires_bytecode_hinting(
            Some(&compact_fpgm),
            &glyf_normal,
            &loca_normal,
            &[],
            1,
            2,
        ));

        // Multi-stroke (>= 6 components with WE_HAVE_INSTRUCTIONS) IS detected even when simple
        // glyphs also carry instructions and even with non-monotonic `loca` offsets.
        let mut multi_stroke = Vec::new();
        multi_stroke.extend_from_slice(&(-1i16).to_be_bytes());
        multi_stroke.extend_from_slice(&[0u8; 8]);
        for i in 0..6u16 {
            let flags: u16 = if i < 5 { 0x0022 } else { 0x0102 };
            multi_stroke.extend_from_slice(&flags.to_be_bytes());
            multi_stroke.extend_from_slice(&0u16.to_be_bytes());
            multi_stroke.extend_from_slice(&[0u8, 0u8]);
        }
        let mut glyf_nonmono = multi_stroke.clone();
        let simple_off = glyf_nonmono.len();
        glyf_nonmono.extend_from_slice(&simple_hinted);
        // Non-monotonic loca: GID 0 at `simple_off`, GID 1 at `0`, terminator at `glyf_nonmono.len()`.
        let loca_nonmono = [
            (simple_off as u32).to_be_bytes(),
            0u32.to_be_bytes(),
            (glyf_nonmono.len() as u32).to_be_bytes(),
        ]
        .concat();
        let sorted = [0usize, simple_off, glyf_nonmono.len()];
        assert!(requires_bytecode_hinting(
            Some(&compact_fpgm),
            &glyf_nonmono,
            &loca_nonmono,
            &sorted,
            1,
            2,
        ));
    }

    #[test]
    fn vm_scratch_isolates_cvt_and_storage_mutations_between_glyphs() {
        let limits = MaxpVmLimits {
            max_twilight_points: 4,
            max_storage: 16,
            max_function_defs: 8,
            max_instruction_defs: 4,
            max_stack_elements: 64,
        };
        let vm = PreparedVm::init(256, &[], &[], &[100, 200], limits);

        // Glyph 1 mutates CVT[0] -> 9999 and Storage[0] -> 7777.
        let mut xs1 = [0.0, 10.0];
        let mut ys1 = [0.0, 10.0];
        let mut on1 = [true, true];
        let inst_mutate = [
            0xB8, 0x00, 0x00, // PUSHW 0
            0xB8, 0x27, 0x0F, // PUSHW 9999
            0x44, // WCVTP (cvt[0] = 9999)
            0xB0, 0x00, // PUSHB 0
            0xB8, 0x1E, 0x61, // PUSHW 7777
            0x42, // WS (storage[0] = 7777)
        ];
        assert!(vm.execute_glyph(
            &inst_mutate,
            &mut xs1,
            &mut ys1,
            &mut on1,
            &[1],
            0,
            0,
            256.0
        ));

        // Glyph 2 reads CVT[0] (must be original 100*64=6400) and Storage[0] (must be original 0)
        // and shifts point 0 by (cvt[0] + storage[0]) along X.
        let mut xs2 = [0.0, 10.0];
        let mut ys2 = [0.0, 10.0];
        let mut on2 = [true, true];
        let inst_read = [
            0x01, // SVTCA[x]
            0xB0, 0x00, // PUSHB 0 (point 0)
            0xB0, 0x00, // PUSHB 0 (cvt idx 0)
            0x45, // RCVT -> 6400
            0xB0, 0x00, // PUSHB 0 (storage idx 0)
            0x43, // RS -> 0
            0x60, // ADD -> 6400
            0x38, // SHPIX (moves pt 0 by +100.0 FUnits)
        ];
        assert!(vm.execute_glyph(&inst_read, &mut xs2, &mut ys2, &mut on2, &[1], 0, 0, 256.0));
        assert!(
            (xs2[0] - 100.0).abs() < 1e-6,
            "CVT/Storage mutation leaked between glyphs: got xs2[0]={}",
            xs2[0]
        );
    }

    #[test]
    fn mul_div_pow2_round_matches_mul_div_round_exactly() {
        let samples = [
            0i32,
            1,
            -1,
            31,
            32,
            33,
            -31,
            -32,
            -33,
            64,
            -64,
            UNIT_ONE,
            -UNIT_ONE,
            123_456,
            -987_654,
            i32::MAX,
            i32::MIN,
        ];
        for &a in &samples {
            for &b in &samples {
                for shift in [6u32, 14] {
                    let den = 1i64 << shift;
                    let fast = mul_div_pow2_round(a, b, shift);
                    let ref_val = mul_div_round(i64::from(a), i64::from(b), den) as i32;
                    assert_eq!(fast, ref_val, "mismatch for a={a}, b={b}, shift={shift}");
                }
            }
        }
    }

    #[test]
    fn projected_displacement_handles_orthogonal_oblique_and_overflow() {
        // Strictly orthogonal vectors (`fv ⊥ pv`, `dot == 0`): no finite solution -> (0, 0).
        assert_eq!(
            projected_displacement(1024, (UNIT_ONE, 0), (0, UNIT_ONE)),
            (0, 0)
        );
        assert_eq!(
            projected_displacement(-512, (0, -UNIT_ONE), (UNIT_ONE, 0)),
            (0, 0)
        );

        // Antiparallel vectors (`fv == -pv`, `dot == -UNIT_ONE`): moves along `pv` with exact sign.
        assert_eq!(
            projected_displacement(640, (-UNIT_ONE, 0), (UNIT_ONE, 0)),
            (640, 0)
        );

        // Oblique 45-degree vectors: `fv = (1, 0)`, `pv = (1/sqrt(2), 1/sqrt(2))`.
        // To move projection along `pv` by `d = 640`, displacement along `fv` is `d * sqrt(2) ≈ 905`.
        let diag = (f64::from(UNIT_ONE) / std::f64::consts::SQRT_2).round() as i32;
        let (dx, dy) = projected_displacement(640, (UNIT_ONE, 0), (diag, diag));
        assert_eq!(dy, 0);
        assert!((dx - 905).abs() <= 1, "expected ~905, got {dx}");

        // Extreme hostile input with tiny non-zero dot product saturates cleanly to `i32` bounds.
        let (dx_max, dy_max) = projected_displacement(i32::MAX, (UNIT_ONE, 0), (1, UNIT_ONE));
        assert_eq!((dx_max, dy_max), (i32::MAX, 0));
        let (dx_min, dy_min) = projected_displacement(i32::MIN, (UNIT_ONE, 0), (1, UNIT_ONE));
        assert_eq!((dx_min, dy_min), (i32::MIN, 0));
    }
}
