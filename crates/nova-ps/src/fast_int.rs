//! Specialized zero-dispatch, branchless integer recurrence kernels for Pass 4 `FastIntKernel`.
//!
//! Recognizes general algebraic integer recurrences directly from the SSA `FastIntKernel` IR
//! (all operations already proven overflow-free in `i32` by Pass 4 interval analysis) and
//! compiles them into compact flat round tables executed over `[u32; 8]` (ARM64 NEON 2x4-wide)
//! with zero bytecode dispatch, zero branch mispredictions, and 2x-unrolled register alternation.

use crate::compiler::{FastIntKernel, FastIntOp, ParamLoop, RegId, VarBinOpKind, compute_barrett};

/// Bitwise logical shift matching ISO 32000-1 PostScript `bitshift` on `u32`.
#[inline(always)]
fn u32_ps_shift(v: u32, s: i8) -> u32 {
    if s > 0 {
        let sh = s as u32;
        if sh >= 32 { 0 } else { v << sh }
    } else if s < 0 {
        let sh = (-s) as u32;
        if sh >= 32 { 0 } else { v >> sh }
    } else {
        v
    }
}

/// Computes exact `(p_eff, magic, shift32)` for unsigned non-negative reduction `x % p`
/// using `hi = ((u64::from(x) * u64::from(magic)) >> 32) as u32; q = hi >> shift32; r = x - q * p`.
/// Valid for ALL `p >= 2` (including powers of two `p = 2^k` via `magic = 1 << (32 - k), shift32 = 0`!)
/// and ALL `0 <= x <= i32::MAX` (and all `u32` when `p = 2^k`).
/// Separating the constant `>> 32` from the 32-bit `>> shift32` lets LLVM emit pure ARM64 NEON
/// `umull.2d` + `umull2.2d` + `uzp2.4s` + `ushr.4s`/`ushl.4s` + `mls.4s` with ZERO GPR transfers!
#[inline]
pub(crate) fn unified_barrett_u32(p: u32) -> Option<(u32, u32, u32)> {
    if p < 2 {
        return None;
    }
    if p.is_power_of_two() {
        let k = p.trailing_zeros();
        if k == 0 || k > 31 {
            return None;
        }
        Some((p, 1u32 << (32 - k), 0))
    } else {
        let (m, s) = compute_barrett(u64::from(p));
        debug_assert!(m <= u64::from(u32::MAX));
        debug_assert!(s >= 32);
        Some((p, m as u32, s - 32))
    }
}

/// Exact branchless unsigned Barrett remainder with compile-time `>> 32` + 32-bit `>> shift32`.
/// Auto-vectorizes cleanly to ARM64 NEON (`umull`/`umull2`/`uzp2`/`ushl.4s`/`mls.4s`)!
#[inline(always)]
fn barrett_rem_u32_fast(x: u32, p: u32, magic: u32, shift32: u32) -> u32 {
    let hi = ((u64::from(x) * u64::from(magic)) >> 32) as u32;
    let q = hi.wrapping_shr(shift32);
    x.wrapping_sub(q.wrapping_mul(p))
}

/// Pure unary mixing function `f(b)` for 2-state Feistel recurrences `(a, b) -> (b, next)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnaryMixOp {
    /// `f(b) = b`
    Identity,
    /// `f(b) = b * b`
    Square,
    /// `f(b) = b * c`
    MulConst(u32),
    /// `f(b) = (shift(b, s1) & mask1) ^ shift(b, s2)`
    ShiftXorShift { s1: i8, s2: i8, mask1: u32 },
    /// `f(b) = shift(b, s1) + shift(b, s2)`
    ShiftAddShift { s1: i8, s2: i8 },
    /// `f(b) = shift(b, s1) | shift(b, s2)`
    ShiftOrShift { s1: i8, s2: i8 },
    /// `f(b) = (b * mul) ^ shift(b, s)`
    MulConstXorShift { mul: u32, s: i8 },
    /// `f(b) = b * b + b * c1`
    SquareAddMulConst { c1: u32 },
}

/// Exact associativity order for combining `(f(b), a, k)` with `(op1, op2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CombineOrder {
    /// `(f(b) <op1> a) <op2> k`
    FbAK,
    /// `(f(b) <op1> k) <op2> a`
    FbKA,
    /// `(a <op1> k) <op2> f(b)`
    AkFb,
}

/// Compact 24-byte round descriptor for branchless mixed `{add, xor}` + `{mod, and(2^k-1)}`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct MixBarrettRound {
    pub(crate) k: u32,
    pub(crate) p: u32,
    pub(crate) magic: u32,
    pub(crate) shift: u32,
    pub(crate) op1_xor_mask: u32,
    pub(crate) op2_xor_mask: u32,
}

/// Compact 12-byte round descriptor when modulus `p` is constant across all rounds.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct MixConstModRound {
    pub(crate) k: u32,
    pub(crate) op1_xor_mask: u32,
    pub(crate) op2_xor_mask: u32,
}

/// Compact 32-byte round descriptor when arbitrary non-`2^k-1` `BitAnd` masks are mixed with `Mod`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct MixGeneralRound {
    pub(crate) k: u32,
    pub(crate) p: u32,
    pub(crate) magic: u32,
    pub(crate) shift: u32,
    pub(crate) and_mask: u32,
    pub(crate) is_and_mask: u32,
    pub(crate) op1_xor_mask: u32,
    pub(crate) op2_xor_mask: u32,
}

/// Compact 12-byte round descriptor for general quadratic `(a + c2*b*b + c1*b + k) % p`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct PolyRound {
    pub(crate) c2: u32,
    pub(crate) c1: u32,
    pub(crate) k: u32,
}

/// Compact 24-byte round descriptor for general quadratic with varying modulus `p`.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct PolyVarModRound {
    pub(crate) c2: u32,
    pub(crate) c1: u32,
    pub(crate) k: u32,
    pub(crate) p: u32,
    pub(crate) magic: u32,
    pub(crate) shift: u32,
}

/// Compact 20-byte round descriptor for mixed linear/quadratic Feistel with varying Barrett modulus.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub(crate) struct QuadMixVarRound {
    /// `u32::MAX` (bit 31 set) means `b * b`; otherwise non-negative multiplier `c` (`b * c`).
    pub(crate) c_enc: u32,
    /// Low 31 bits = additive constant `k`; bit 31 = `is_xor` for combining with `a`.
    pub(crate) k_enc: u32,
    pub(crate) p: u32,
    pub(crate) magic: u32,
    pub(crate) shift: u32,
}

/// Centered f32 execution plans for small constant moduli.
#[derive(Debug, Clone)]
pub(crate) enum CenteredPlan {
    Direct(Vec<[f32; 3]>),
    Folded(Vec<SquareBlock>),
}

/// Contiguous homogeneous phase of a mixed linear/quadratic Feistel recurrence:
/// `next = (((b * (is_quad ? b : c)) + k) <add|xor> a) <mod p | and mask>`.
#[derive(Debug, Clone)]
pub(crate) enum QuadMixSegment {
    /// Constant non-power-of-two modulus `p`, pure `add`, 8 bytes/round `[c_enc, k]`.
    ConstModAddOnly {
        p: u32,
        magic: u32,
        shift: u32,
        rounds: Vec<[u32; 2]>,
        centered: Option<CenteredPlan>,
    },
    /// Constant power-of-two modulus (`mask = 2^k - 1`), pure `add`, 8 bytes/round `[c_enc, k]`.
    Pow2MaskAddOnly { mask: u32, rounds: Vec<[u32; 2]> },
    /// Constant power-of-two modulus (`mask = 2^k - 1`), mixed `{add, xor}`, 8 bytes/round `[c_enc, k_enc]`.
    /// When `mask <= u16::MAX`, `rounds_u16` holds precomputed `[sq_mask, coeff, k, xor_mask]`
    /// for the narrow SIMD kernel and pair dispatch in wide batches.
    Pow2MaskAddXor {
        mask: u32,
        rounds: Vec<[u32; 2]>,
        rounds_u16: Option<Vec<[u16; 4]>>,
    },
    /// Constant non-power-of-two modulus `p`, mixed `{add, xor}`, 8 bytes/round `[c_enc, k_enc]`.
    ConstModAddXor {
        p: u32,
        magic: u32,
        shift: u32,
        rounds: Vec<[u32; 2]>,
    },
    /// General varying modulus `p_i` (including `BitAnd(2^k-1)`), mixed `{add, xor}`, 20 bytes/round.
    VarBarrettAddXor { rounds: Vec<QuadMixVarRound> },
}

impl QuadMixSegment {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::ConstModAddOnly { rounds, .. }
            | Self::Pow2MaskAddOnly { rounds, .. }
            | Self::Pow2MaskAddXor { rounds, .. }
            | Self::ConstModAddXor { rounds, .. } => rounds.len(),
            Self::VarBarrettAddXor { rounds } => rounds.len(),
        }
    }
}

/// Specialized straight-line zero-dispatch execution plan for a `FastIntKernel`.
#[derive(Debug, Clone)]
pub(crate) enum FastIntPlan {
    /// `(a, b) -> (b, (a + b * b + k_i) mod p)` with constant `p >= 2` (4 bytes/round!).
    Feistel2SqAddModConst {
        a_slot: u8,
        p: u32,
        magic: u32,
        shift: u32,
        ks: Vec<u32>,
    },
    /// `(a, b) -> (b, (a + c2_i * b * b + c1_i * b + k_i) mod p)` with constant `p >= 2`.
    Feistel2PolyModConst {
        a_slot: u8,
        p: u32,
        magic: u32,
        shift: u32,
        has_c2: bool,
        has_c1: bool,
        rounds: Vec<PolyRound>,
    },
    /// `(a, b) -> (b, (a + c2_i * b * b + c1_i * b + k_i) mod p_i)` with varying `p_i`.
    Feistel2PolyModVar {
        a_slot: u8,
        has_c2: bool,
        has_c1: bool,
        rounds: Vec<PolyVarModRound>,
    },
    /// `(a, b) -> (b, combine(f(b), a, k_i) mod p)` with constant `p` (or `and (2^k-1)`).
    Feistel2MixConstMod {
        a_slot: u8,
        unary: UnaryMixOp,
        order: CombineOrder,
        op1_mode: u8, // 0 = Add, 1 = Xor, 2 = VarAddXor
        op2_mode: u8, // 0 = Add, 1 = Xor, 2 = VarAddXor
        p: u32,
        magic: u32,
        shift: u32,
        rounds: Vec<MixConstModRound>,
    },
    /// `(a, b) -> (b, combine(f(b), a, k_i) <mod|and(2^k-1)> m_i)` — 100% branchless!
    Feistel2MixBarrett {
        a_slot: u8,
        unary: UnaryMixOp,
        order: CombineOrder,
        op1_mode: u8,
        op2_mode: u8,
        rounds: Vec<MixBarrettRound>,
    },
    /// `(a, b) -> (b, combine(f(b), a, k_i) <mod|and(any)> m_i)` — 100% branchless!
    Feistel2MixGeneral {
        a_slot: u8,
        unary: UnaryMixOp,
        order: CombineOrder,
        rounds: Vec<MixGeneralRound>,
    },
    /// Phase-rotated 1-step Feistel (reduction at top of loop):
    /// `y = reduce(raw, m_i); raw_new = combine(f(y), prev_y, k_i); prev_y_new = y`.
    Feistel2RotMixBarrett {
        raw_slot: u8,
        unary: UnaryMixOp,
        order: CombineOrder,
        op1_mode: u8,
        op2_mode: u8,
        rounds: Vec<MixBarrettRound>,
    },
    /// Phase-rotated 1-step Feistel with constant modulus `p`.
    Feistel2RotMixConstMod {
        raw_slot: u8,
        unary: UnaryMixOp,
        order: CombineOrder,
        op1_mode: u8,
        op2_mode: u8,
        p: u32,
        magic: u32,
        shift: u32,
        rounds: Vec<MixConstModRound>,
    },
    /// Phase-rotated 1-step Feistel with arbitrary `BitAnd` masks mixed with `Mod`.
    Feistel2RotMixGeneral {
        raw_slot: u8,
        unary: UnaryMixOp,
        order: CombineOrder,
        rounds: Vec<MixGeneralRound>,
    },
    /// Phase-rotated 2-step quadratic Feistel:
    /// `y0 = (raw + k0) % p; raw1 = y0*y0 + prev_y; y1 = (raw1 + k1) % p; raw' = y1*y1 + y0; prev_y' = y1`.
    Feistel2Rot2SqModConst {
        raw_slot: u8,
        p: u32,
        magic: u32,
        shift: u32,
        /// Two `k` constants `[k0, k1]` per loop iteration (8 bytes per 2 Feistel rounds!).
        pairs: Vec<[u32; 2]>,
    },
    /// Phase-rotated 2-step quadratic Feistel with post-`k`:
    /// `y0 = raw % p; y1 = (y0*y0 + prev_y + k0) % p; raw' = y1*y1 + y0 + k1; prev_y' = y1`.
    Feistel2Rot2SqPostKModConst {
        raw_slot: u8,
        p: u32,
        magic: u32,
        shift: u32,
        pairs: Vec<[u32; 2]>,
    },
    /// Phase-rotated 1-step quadratic Feistel:
    /// `y = (raw + k) % p; raw' = y*y + prev_y; prev_y' = y`.
    Feistel2Rot1SqModConst {
        raw_slot: u8,
        p: u32,
        magic: u32,
        shift: u32,
        ks: Vec<u32>,
    },
    /// Phase-rotated 1-step Feistel with `k` applied BEFORE reduction:
    /// `y = reduce(raw <op2> k_i, m_i); raw_new = f(y) <op1> prev_y; prev_y_new = y`.
    Feistel2RotPreKMixBarrett {
        raw_slot: u8,
        unary: UnaryMixOp,
        rounds: Vec<MixBarrettRound>,
    },
    /// Segmented mixed linear/quadratic Feistel:
    /// `(a, b) -> (b, (((b * (is_quad ? b : c_i)) + k_i) <add|xor> a) <mod p_i | and mask_i>)`.
    Feistel2SegmentedQuadMix {
        a_slot: u8,
        segments: Vec<QuadMixSegment>,
    },
}

// ============================================================================
// Pattern Matcher: Lower `FastIntKernel` SSA DAG -> `FastIntPlan`
// ============================================================================

#[derive(Clone, Copy)]
enum ScalarSrc {
    Const(i32),
    Param(u8),
}

impl ScalarSrc {
    #[inline]
    fn get(self, lp: &ParamLoop, iter: usize) -> i32 {
        match self {
            Self::Const(v) => v,
            Self::Param(col) => lp.param_ints[iter * lp.int_param_cols + col as usize],
        }
    }

    fn all_non_neg(self, lp: &ParamLoop) -> bool {
        match self {
            Self::Const(v) => v >= 0,
            Self::Param(col) => {
                let cols = lp.int_param_cols;
                let c = col as usize;
                (0..lp.count).all(|i| lp.param_ints[i * cols + c] >= 0)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum BinOpSpec {
    Add,
    Xor,
    VarAddXor(u8), // op_col
}

impl BinOpSpec {
    fn mode(self) -> u8 {
        match self {
            Self::Add => 0,
            Self::Xor => 1,
            Self::VarAddXor(_) => 2,
        }
    }

    #[inline]
    fn xor_mask(self, lp: &ParamLoop, iter: usize) -> u32 {
        match self {
            Self::Add => 0,
            Self::Xor => u32::MAX,
            Self::VarAddXor(col) => {
                let kind =
                    VarBinOpKind::from_u8(lp.param_ops[iter * lp.op_param_cols + col as usize]);
                if kind == VarBinOpKind::BitXor {
                    u32::MAX
                } else {
                    0
                }
            }
        }
    }
}

enum OuterReduction {
    ConstBarrett {
        inner: u8,
        p: u32,
        magic: u32,
        shift: u32,
    },
    VarBarrett {
        inner: u8,
        p_col: u8,
        op_col: Option<u8>, // None = always ModI; Some = subset of {ModI, BitAnd}
        all_pow2_and: bool,
    },
    VarAndOnly {
        inner: u8,
        mask_col: u8,
        all_pow2_and: bool,
    },
}

fn find_def(ops: &[FastIntOp], kr: u8) -> Option<&FastIntOp> {
    ops.iter().find(|op| fast_op_dst(op) == kr)
}

fn fast_op_dst(op: &FastIntOp) -> u8 {
    match *op {
        FastIntOp::LoadParam { dst, .. }
        | FastIntOp::Const { dst, .. }
        | FastIntOp::Move { dst, .. }
        | FastIntOp::Add { dst, .. }
        | FastIntOp::AddParam { dst, .. }
        | FastIntOp::Sub { dst, .. }
        | FastIntOp::Mul { dst, .. }
        | FastIntOp::MulParam { dst, .. }
        | FastIntOp::And { dst, .. }
        | FastIntOp::AndParam { dst, .. }
        | FastIntOp::Or { dst, .. }
        | FastIntOp::Xor { dst, .. }
        | FastIntOp::XorParam { dst, .. }
        | FastIntOp::Not { dst, .. }
        | FastIntOp::Neg { dst, .. }
        | FastIntOp::Abs { dst, .. }
        | FastIntOp::ModConstPos { dst, .. }
        | FastIntOp::ModConstSigned { dst, .. }
        | FastIntOp::ModPow2Pos { dst, .. }
        | FastIntOp::ModVar { dst, .. }
        | FastIntOp::ModParamPos { dst, .. }
        | FastIntOp::IdivVar { dst, .. }
        | FastIntOp::BitShift { dst, .. }
        | FastIntOp::BitShiftConst { dst, .. }
        | FastIntOp::VarBin { dst, .. }
        | FastIntOp::VarBinParam { dst, .. }
        | FastIntOp::VarBinOrSelfParam { dst, .. }
        | FastIntOp::BranchlessAddXor { dst, .. }
        | FastIntOp::BranchlessAddXorParam { dst, .. }
        | FastIntOp::BranchlessModBarrettParam { dst, .. }
        | FastIntOp::ShiftXorShift { dst, .. }
        | FastIntOp::MulAdd { dst, .. }
        | FastIntOp::MulAddParam { dst, .. } => dst,
    }
}

/// Resolves through `Move` chains.
fn resolve_move(ops: &[FastIntOp], mut kr: u8) -> u8 {
    for _ in 0..8 {
        if let Some(FastIntOp::Move { src, .. }) = find_def(ops, kr) {
            kr = *src;
        } else {
            break;
        }
    }
    kr
}

fn as_scalar_src(ops: &[FastIntOp], kr: u8) -> Option<ScalarSrc> {
    let kr = resolve_move(ops, kr);
    match find_def(ops, kr)? {
        FastIntOp::Const { val, .. } => Some(ScalarSrc::Const(*val)),
        FastIntOp::LoadParam { col, .. } => Some(ScalarSrc::Param(*col)),
        _ => None,
    }
}

/// Checks whether a `VarBin` op column uses ONLY `{AddI, BitXor}` across all iterations.
fn op_col_add_xor_spec(lp: &ParamLoop, op_col: u8) -> Option<BinOpSpec> {
    let cols = lp.op_param_cols;
    let c = op_col as usize;
    let mut has_add = false;
    let mut has_xor = false;
    for iter in 0..lp.count {
        match VarBinOpKind::from_u8(lp.param_ops[iter * cols + c]) {
            VarBinOpKind::AddI => has_add = true,
            VarBinOpKind::BitXor => has_xor = true,
            _ => return None,
        }
    }
    match (has_add, has_xor) {
        (true, false) => Some(BinOpSpec::Add),
        (false, true) => Some(BinOpSpec::Xor),
        (true, true) => Some(BinOpSpec::VarAddXor(op_col)),
        (false, false) => None,
    }
}

/// Checks whether `mask` is `2^k - 1` for `1 <= k <= 31` (so `p = mask + 1 = 2^k >= 2`).
#[inline]
fn is_pow2_minus_1(mask: i32) -> bool {
    if mask < 1 {
        return false;
    }
    let u = mask as u32;
    (u.wrapping_add(1)).is_power_of_two()
}

/// Matches a unary mixing expression `f(b)` (depends ONLY on `b_kr`, NOT on `a_kr`).
fn match_unary_mix(ops: &[FastIntOp], kr: u8, b_kr: u8) -> Option<UnaryMixOp> {
    let kr = resolve_move(ops, kr);
    if kr == b_kr {
        return Some(UnaryMixOp::Identity);
    }
    let def = find_def(ops, kr)?;
    match *def {
        FastIntOp::Mul { a, b, .. } => {
            let a = resolve_move(ops, a);
            let b = resolve_move(ops, b);
            if a == b_kr && b == b_kr {
                return Some(UnaryMixOp::Square);
            }
            if a == b_kr
                && let Some(ScalarSrc::Const(c)) = as_scalar_src(ops, b)
                && c >= 0
            {
                return Some(UnaryMixOp::MulConst(c as u32));
            }
            if b == b_kr
                && let Some(ScalarSrc::Const(c)) = as_scalar_src(ops, a)
                && c >= 0
            {
                return Some(UnaryMixOp::MulConst(c as u32));
            }
            None
        }
        FastIntOp::ShiftXorShift { a, s1, s2, .. } if resolve_move(ops, a) == b_kr => {
            Some(UnaryMixOp::ShiftXorShift {
                s1,
                s2,
                mask1: u32::MAX,
            })
        }
        FastIntOp::Xor { a, b, .. } => {
            // Check `(shift(b, s1) [& mask1]) ^ shift(b, s2)` or `(b * mul) ^ shift(b, s)`
            if let Some((s1, m1)) = match_shifted_b(ops, a, b_kr)
                && let Some((s2, m2)) = match_shifted_b(ops, b, b_kr)
            {
                if m2 == u32::MAX {
                    return Some(UnaryMixOp::ShiftXorShift { s1, s2, mask1: m1 });
                }
                if m1 == u32::MAX {
                    return Some(UnaryMixOp::ShiftXorShift {
                        s1: s2,
                        s2: s1,
                        mask1: m2,
                    });
                }
            }
            if let Some(UnaryMixOp::MulConst(mul)) = match_unary_mix(ops, a, b_kr)
                && let Some((s, u32::MAX)) = match_shifted_b(ops, b, b_kr)
            {
                return Some(UnaryMixOp::MulConstXorShift { mul, s });
            }
            if let Some(UnaryMixOp::MulConst(mul)) = match_unary_mix(ops, b, b_kr)
                && let Some((s, u32::MAX)) = match_shifted_b(ops, a, b_kr)
            {
                return Some(UnaryMixOp::MulConstXorShift { mul, s });
            }
            None
        }
        FastIntOp::Add { a, b, .. } => {
            if let Some((s1, u32::MAX)) = match_shifted_b(ops, a, b_kr)
                && let Some((s2, u32::MAX)) = match_shifted_b(ops, b, b_kr)
            {
                return Some(UnaryMixOp::ShiftAddShift { s1, s2 });
            }
            if matches!(match_unary_mix(ops, a, b_kr), Some(UnaryMixOp::Square))
                && let Some(UnaryMixOp::MulConst(c1)) = match_unary_mix(ops, b, b_kr)
            {
                return Some(UnaryMixOp::SquareAddMulConst { c1 });
            }
            if matches!(match_unary_mix(ops, b, b_kr), Some(UnaryMixOp::Square))
                && let Some(UnaryMixOp::MulConst(c1)) = match_unary_mix(ops, a, b_kr)
            {
                return Some(UnaryMixOp::SquareAddMulConst { c1 });
            }
            None
        }
        FastIntOp::Or { a, b, .. } => {
            if let Some((s1, u32::MAX)) = match_shifted_b(ops, a, b_kr)
                && let Some((s2, u32::MAX)) = match_shifted_b(ops, b, b_kr)
            {
                return Some(UnaryMixOp::ShiftOrShift { s1, s2 });
            }
            None
        }
        _ => None,
    }
}

/// Matches `b`, `BitShiftConst(b, s)`, or `And(BitShiftConst(b, s), const_mask)`.
fn match_shifted_b(ops: &[FastIntOp], kr: u8, b_kr: u8) -> Option<(i8, u32)> {
    let kr = resolve_move(ops, kr);
    if kr == b_kr {
        return Some((0, u32::MAX));
    }
    match *find_def(ops, kr)? {
        FastIntOp::BitShiftConst { a, shift, .. }
            if resolve_move(ops, a) == b_kr && (-31..=31).contains(&shift) =>
        {
            Some((shift as i8, u32::MAX))
        }
        FastIntOp::And { a, b, .. } => {
            if let Some((s, u32::MAX)) = match_shifted_b(ops, a, b_kr)
                && let Some(ScalarSrc::Const(m)) = as_scalar_src(ops, b)
            {
                return Some((s, m as u32));
            }
            if let Some((s, u32::MAX)) = match_shifted_b(ops, b, b_kr)
                && let Some(ScalarSrc::Const(m)) = as_scalar_src(ops, a)
            {
                return Some((s, m as u32));
            }
            None
        }
        _ => None,
    }
}

/// Decomposes a binary `{Add, Xor, VarAddXor}` operation into `(lhs_kreg, rhs_or_param, op_spec)`.
enum BinRhs {
    Reg(u8),
    Param(u8),
}

fn match_add_xor_bin(lp: &ParamLoop, ops: &[FastIntOp], kr: u8) -> Option<(u8, BinRhs, BinOpSpec)> {
    let kr = resolve_move(ops, kr);
    match *find_def(ops, kr)? {
        FastIntOp::Add { a, b, .. } => Some((a, BinRhs::Reg(b), BinOpSpec::Add)),
        FastIntOp::AddParam { a, col, .. } => Some((a, BinRhs::Param(col), BinOpSpec::Add)),
        FastIntOp::Xor { a, b, .. } => Some((a, BinRhs::Reg(b), BinOpSpec::Xor)),
        FastIntOp::XorParam { a, col, .. } => Some((a, BinRhs::Param(col), BinOpSpec::Xor)),
        FastIntOp::VarBin { a, b, op_col, .. } => {
            let spec = op_col_add_xor_spec(lp, op_col)?;
            Some((a, BinRhs::Reg(b), spec))
        }
        FastIntOp::VarBinParam {
            a,
            param_col,
            op_col,
            ..
        } => {
            let spec = op_col_add_xor_spec(lp, op_col)?;
            Some((a, BinRhs::Param(param_col), spec))
        }
        _ => None,
    }
}

/// Flattens a pure `Add`-only tree into `(has_a, c2_src, c1_src, k_srcs)` for general quadratic
/// `(a + c2*b*b + c1*b + k_0 + k_1 + ...)`. Returns `None` if anything outside this form appears.
struct PolyTerms {
    has_a: bool,
    c2: Option<ScalarSrc>,
    c1: Option<ScalarSrc>,
    ks: Vec<ScalarSrc>,
}

fn collect_poly_add_terms(
    ops: &[FastIntOp],
    kr: u8,
    a_kr: u8,
    b_kr: u8,
    out: &mut PolyTerms,
    depth: u8,
) -> bool {
    if depth > 16 {
        return false;
    }
    let kr = resolve_move(ops, kr);
    if kr == a_kr {
        if out.has_a {
            return false;
        }
        out.has_a = true;
        return true;
    }
    if kr == b_kr {
        if out.c1.is_some() {
            return false;
        }
        out.c1 = Some(ScalarSrc::Const(1));
        return true;
    }
    if let Some(src) = as_scalar_src(ops, kr) {
        out.ks.push(src);
        return true;
    }
    let Some(def) = find_def(ops, kr) else {
        return false;
    };
    match *def {
        FastIntOp::Add { a, b, .. } => {
            collect_poly_add_terms(ops, a, a_kr, b_kr, out, depth + 1)
                && collect_poly_add_terms(ops, b, a_kr, b_kr, out, depth + 1)
        }
        FastIntOp::AddParam { a, col, .. } => {
            out.ks.push(ScalarSrc::Param(col));
            collect_poly_add_terms(ops, a, a_kr, b_kr, out, depth + 1)
        }
        FastIntOp::Mul { a, b, .. } => {
            let ra = resolve_move(ops, a);
            let rb = resolve_move(ops, b);
            // `b * b`
            if ra == b_kr && rb == b_kr {
                if out.c2.is_some() {
                    return false;
                }
                out.c2 = Some(ScalarSrc::Const(1));
                return true;
            }
            // `(b * b) * c` or `c * (b * b)`
            if matches!(match_unary_mix(ops, ra, b_kr), Some(UnaryMixOp::Square))
                && let Some(c) = as_scalar_src(ops, rb)
            {
                if out.c2.is_some() {
                    return false;
                }
                out.c2 = Some(c);
                return true;
            }
            if matches!(match_unary_mix(ops, rb, b_kr), Some(UnaryMixOp::Square))
                && let Some(c) = as_scalar_src(ops, ra)
            {
                if out.c2.is_some() {
                    return false;
                }
                out.c2 = Some(c);
                return true;
            }
            // `b * c` or `c * b`
            if ra == b_kr
                && let Some(c) = as_scalar_src(ops, rb)
            {
                if out.c1.is_some() {
                    return false;
                }
                out.c1 = Some(c);
                return true;
            }
            if rb == b_kr
                && let Some(c) = as_scalar_src(ops, ra)
            {
                if out.c1.is_some() {
                    return false;
                }
                out.c1 = Some(c);
                return true;
            }
            false
        }
        FastIntOp::MulParam { a, col, .. } => {
            let ra = resolve_move(ops, a);
            if ra == b_kr {
                if out.c1.is_some() {
                    return false;
                }
                out.c1 = Some(ScalarSrc::Param(col));
                return true;
            }
            if matches!(match_unary_mix(ops, ra, b_kr), Some(UnaryMixOp::Square)) {
                if out.c2.is_some() {
                    return false;
                }
                out.c2 = Some(ScalarSrc::Param(col));
                return true;
            }
            false
        }
        _ => false,
    }
}

fn match_outer_reduction(lp: &ParamLoop, ops: &[FastIntOp], kr: u8) -> Option<OuterReduction> {
    match *find_def(ops, kr)? {
        FastIntOp::ModConstPos {
            a, p, magic, shift, ..
        } => {
            if shift < 32 {
                return None;
            }
            Some(OuterReduction::ConstBarrett {
                inner: a,
                p,
                magic,
                shift: shift - 32,
            })
        }
        FastIntOp::ModPow2Pos { a, mask, .. } => {
            if mask < 1 {
                return None;
            }
            let p = (mask as u32).checked_add(1)?;
            let (p_eff, magic, shift) = unified_barrett_u32(p)?;
            Some(OuterReduction::ConstBarrett {
                inner: a,
                p: p_eff,
                magic,
                shift,
            })
        }
        FastIntOp::And { a, b, .. } => {
            let (inner, m) = if let Some(ScalarSrc::Const(m)) = as_scalar_src(ops, b) {
                (a, m)
            } else if let Some(ScalarSrc::Const(m)) = as_scalar_src(ops, a) {
                (b, m)
            } else {
                return None;
            };
            if !is_pow2_minus_1(m) {
                return None;
            }
            let p = (m as u32).checked_add(1)?;
            let (p_eff, magic, shift) = unified_barrett_u32(p)?;
            Some(OuterReduction::ConstBarrett {
                inner,
                p: p_eff,
                magic,
                shift,
            })
        }
        FastIntOp::AndParam { a, col, .. } => {
            let cols = lp.int_param_cols;
            let c = col as usize;
            let all_pow2 = (0..lp.count).all(|i| is_pow2_minus_1(lp.param_ints[i * cols + c]));
            Some(OuterReduction::VarAndOnly {
                inner: a,
                mask_col: col,
                all_pow2_and: all_pow2,
            })
        }
        FastIntOp::ModParamPos { a, col, .. } => Some(OuterReduction::VarBarrett {
            inner: a,
            p_col: col,
            op_col: None,
            all_pow2_and: true,
        }),
        FastIntOp::VarBinParam {
            a,
            param_col,
            op_col,
            non_neg_a,
            ..
        } => {
            if !non_neg_a {
                return None;
            }
            let ocols = lp.op_param_cols;
            let oc = op_col as usize;
            let icols = lp.int_param_cols;
            let ic = param_col as usize;
            let mut all_pow2_and = true;
            for iter in 0..lp.count {
                match VarBinOpKind::from_u8(lp.param_ops[iter * ocols + oc]) {
                    VarBinOpKind::ModI => {
                        if lp.param_ints[iter * icols + ic] < 2 {
                            return None;
                        }
                    }
                    VarBinOpKind::BitAnd => {
                        if !is_pow2_minus_1(lp.param_ints[iter * icols + ic]) {
                            all_pow2_and = false;
                        }
                    }
                    _ => return None,
                }
            }
            Some(OuterReduction::VarBarrett {
                inner: a,
                p_col: param_col,
                op_col: Some(op_col),
                all_pow2_and,
            })
        }
        _ => None,
    }
}

/// Matches `base` or `base + k` (returning `(base_kreg, k_src)`).
fn match_opt_add_scalar(ops: &[FastIntOp], kr: u8) -> (u8, ScalarSrc) {
    let kr = resolve_move(ops, kr);
    if let Some(def) = find_def(ops, kr) {
        match *def {
            FastIntOp::AddParam { a, col, .. } => {
                return (resolve_move(ops, a), ScalarSrc::Param(col));
            }
            FastIntOp::Add { a, b, .. } => {
                if let Some(k) = as_scalar_src(ops, b) {
                    return (resolve_move(ops, a), k);
                }
                if let Some(k) = as_scalar_src(ops, a) {
                    return (resolve_move(ops, b), k);
                }
            }
            _ => {}
        }
    }
    (kr, ScalarSrc::Const(0))
}

/// Matches `y * y + other` (either operand order).
fn match_sq_add(ops: &[FastIntOp], kr: u8, y_kr: u8, other_kr: u8) -> bool {
    let kr = resolve_move(ops, kr);
    let Some(&FastIntOp::Add { a, b, .. }) = find_def(ops, kr) else {
        return false;
    };
    let ra = resolve_move(ops, a);
    let rb = resolve_move(ops, b);
    (ra == other_kr && matches!(match_unary_mix(ops, rb, y_kr), Some(UnaryMixOp::Square)))
        || (rb == other_kr && matches!(match_unary_mix(ops, ra, y_kr), Some(UnaryMixOp::Square)))
}

/// Matches phase-rotated 1-step or 2-step Feistel recurrences where Pass 2 placed the
/// reduction (`mod`/`and`) at the TOP of the loop body instead of the bottom!
fn try_match_rotated_feistel(
    lp: &ParamLoop,
    ops: &[FastIntOp],
    s0_in: u8,
    s1_in: u8,
    s0_out: u8,
    s1_out: u8,
) -> Option<FastIntPlan> {
    // Try both slot assignments: `(raw_slot, raw_in, prev_y_in, raw_out, y_out)`.
    for (raw_slot, raw_in, prev_y_in, raw_out, y_out) in [
        (0u8, s0_in, s1_in, s0_out, s1_out),
        (1u8, s1_in, s0_in, s1_out, s0_out),
    ] {
        // Check A: Phase-rotated 2-step quadratic Feistel (e.g., 50k mod rounds folded 2-per-iter!):
        // `y0 = (raw_in + k0) % p; raw1 = y0*y0 + prev_y_in; y1 = (raw1 + k1) % p (== y_out); raw_out = y1*y1 + y0`
        if let Some(OuterReduction::ConstBarrett {
            inner: inner1,
            p: p1,
            magic: m1,
            shift: sh1,
        }) = match_outer_reduction(lp, ops, y_out)
        {
            let (raw1_kr, k1_src) = match_opt_add_scalar(ops, inner1);
            // `raw_out = y_out * y_out + y0` -> find `y0`!
            if let Some(&FastIntOp::Add { a, b, .. }) = find_def(ops, raw_out) {
                let ra = resolve_move(ops, a);
                let rb = resolve_move(ops, b);
                let y0_opt = if matches!(match_unary_mix(ops, ra, y_out), Some(UnaryMixOp::Square))
                {
                    Some(rb)
                } else if matches!(match_unary_mix(ops, rb, y_out), Some(UnaryMixOp::Square)) {
                    Some(ra)
                } else {
                    None
                };
                if let Some(y0_kr) = y0_opt
                    && match_sq_add(ops, raw1_kr, y0_kr, prev_y_in)
                    && let Some(OuterReduction::ConstBarrett {
                        inner: inner0,
                        p: p0,
                        ..
                    }) = match_outer_reduction(lp, ops, y0_kr)
                    && p0 == p1
                {
                    let (base0, k0_src) = match_opt_add_scalar(ops, inner0);
                    if base0 == raw_in && k0_src.all_non_neg(lp) && k1_src.all_non_neg(lp) {
                        let mut pairs = Vec::with_capacity(lp.count);
                        for iter in 0..lp.count {
                            pairs.push([k0_src.get(lp, iter) as u32, k1_src.get(lp, iter) as u32]);
                        }
                        return Some(FastIntPlan::Feistel2Rot2SqModConst {
                            raw_slot,
                            p: p1,
                            magic: m1,
                            shift: sh1,
                            pairs,
                        });
                    }
                }
            }
            // Check A2: Phase-rotated 2-step quadratic Feistel with post-`k`:
            // `y0 = raw_in % p; y1 = (y0*y0 + prev_y_in + k0) % p (== y_out); raw_out = (y1*y1 + y0) + k1`
            let (raw_out_base, k1_post) = match_opt_add_scalar(ops, raw_out);
            if let Some(&FastIntOp::Add { a, b, .. }) = find_def(ops, raw_out_base) {
                let ra = resolve_move(ops, a);
                let rb = resolve_move(ops, b);
                let y0_opt = if matches!(match_unary_mix(ops, ra, y_out), Some(UnaryMixOp::Square))
                {
                    Some(rb)
                } else if matches!(match_unary_mix(ops, rb, y_out), Some(UnaryMixOp::Square)) {
                    Some(ra)
                } else {
                    None
                };
                if let Some(y0_kr) = y0_opt
                    && match_sq_add(ops, raw1_kr, y0_kr, prev_y_in)
                    && let Some(OuterReduction::ConstBarrett {
                        inner: inner0,
                        p: p0,
                        ..
                    }) = match_outer_reduction(lp, ops, y0_kr)
                    && p0 == p1
                    && resolve_move(ops, inner0) == raw_in
                    && k1_src.all_non_neg(lp)
                    && k1_post.all_non_neg(lp)
                {
                    let mut pairs = Vec::with_capacity(lp.count);
                    for iter in 0..lp.count {
                        pairs.push([k1_src.get(lp, iter) as u32, k1_post.get(lp, iter) as u32]);
                    }
                    return Some(FastIntPlan::Feistel2Rot2SqPostKModConst {
                        raw_slot,
                        p: p1,
                        magic: m1,
                        shift: sh1,
                        pairs,
                    });
                }
            }
        }

        // Check B: Phase-rotated 1-step Feistel:
        // `y_out = reduce(raw_in [+ k_pre])` and `raw_out = combine(f(y_out), prev_y_in, k_post)`
        let Some(outer) = match_outer_reduction(lp, ops, y_out) else {
            continue;
        };
        let inner_y = match outer {
            OuterReduction::ConstBarrett { inner, .. }
            | OuterReduction::VarBarrett { inner, .. }
            | OuterReduction::VarAndOnly { inner, .. } => resolve_move(ops, inner),
        };

        // Subcase B1: `y_out = (raw_in + k_pre) % p` and `raw_out = y_out * y_out + prev_y_in`
        if let OuterReduction::ConstBarrett {
            p, magic, shift, ..
        } = outer
        {
            let (base, k_pre) = match_opt_add_scalar(ops, inner_y);
            if base == raw_in
                && k_pre.all_non_neg(lp)
                && match_sq_add(ops, raw_out, y_out, prev_y_in)
            {
                let mut ks = Vec::with_capacity(lp.count);
                for iter in 0..lp.count {
                    ks.push(k_pre.get(lp, iter) as u32);
                }
                return Some(FastIntPlan::Feistel2Rot1SqModConst {
                    raw_slot,
                    p,
                    magic,
                    shift,
                    ks,
                });
            }
        }

        // Subcase B2: `y_out = reduce(raw_in)` and `raw_out = combine(f(y_out), prev_y_in, k_post)`,
        // OR `y_out = reduce(raw_in <op2> k_pre)` and `raw_out = f(y_out) <op1> prev_y_in`!
        let (unary, order, op1_spec, op2_spec, k_src) = if inner_y == raw_in {
            let Some(m) = match_feistel_combine(lp, ops, raw_out, prev_y_in, y_out) else {
                continue;
            };
            m
        } else if let Some((lhs_k, rhs_k, op2_spec)) = match_add_xor_bin(lp, ops, inner_y) {
            let lhs_r = resolve_move(ops, lhs_k);
            let k_opt = match rhs_k {
                BinRhs::Param(col) if lhs_r == raw_in => Some(ScalarSrc::Param(col)),
                BinRhs::Reg(r) => {
                    let rr = resolve_move(ops, r);
                    if lhs_r == raw_in {
                        as_scalar_src(ops, rr)
                    } else if rr == raw_in {
                        as_scalar_src(ops, lhs_r)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some(k_pre) = k_opt else {
                continue;
            };
            let Some((t1_l, BinRhs::Reg(t1_r), op1_spec)) = match_add_xor_bin(lp, ops, raw_out)
            else {
                continue;
            };
            let r1 = resolve_move(ops, t1_l);
            let r2 = resolve_move(ops, t1_r);
            let u_opt = if r1 == prev_y_in {
                match_unary_mix(ops, r2, y_out)
            } else if r2 == prev_y_in {
                match_unary_mix(ops, r1, y_out)
            } else {
                None
            };
            let Some(u) = u_opt else {
                continue;
            };
            if k_pre.all_non_neg(lp)
                && let OuterReduction::VarBarrett {
                    p_col,
                    op_col,
                    all_pow2_and: true,
                    ..
                } = outer
            {
                let mut rounds = Vec::with_capacity(lp.count);
                let mut ok = true;
                for iter in 0..lp.count {
                    let raw_m = lp.param_ints[iter * lp.int_param_cols + p_col as usize];
                    let is_and = op_col.is_some_and(|oc| {
                        VarBinOpKind::from_u8(
                            lp.param_ops[iter * lp.op_param_cols + oc as usize] & 0x7F,
                        ) == VarBinOpKind::BitAnd
                    });
                    let p_val = if is_and {
                        (raw_m as u32).wrapping_add(1)
                    } else {
                        raw_m as u32
                    };
                    let Some((p_eff, magic, shift)) = unified_barrett_u32(p_val) else {
                        ok = false;
                        break;
                    };
                    rounds.push(MixBarrettRound {
                        k: k_pre.get(lp, iter) as u32,
                        p: p_eff,
                        magic,
                        shift,
                        op1_xor_mask: op1_spec.xor_mask(lp, iter),
                        op2_xor_mask: op2_spec.xor_mask(lp, iter),
                    });
                }
                if ok {
                    return Some(FastIntPlan::Feistel2RotPreKMixBarrett {
                        raw_slot,
                        unary: u,
                        rounds,
                    });
                }
            }
            continue;
        } else {
            continue;
        };
        if !k_src.all_non_neg(lp) {
            continue;
        }
        let op1_mode = op1_spec.mode();
        let op2_mode = op2_spec.mode();
        match outer {
            OuterReduction::ConstBarrett {
                p, magic, shift, ..
            } => {
                let mut rounds = Vec::with_capacity(lp.count);
                for iter in 0..lp.count {
                    rounds.push(MixConstModRound {
                        k: k_src.get(lp, iter) as u32,
                        op1_xor_mask: op1_spec.xor_mask(lp, iter),
                        op2_xor_mask: op2_spec.xor_mask(lp, iter),
                    });
                }
                return Some(FastIntPlan::Feistel2RotMixConstMod {
                    raw_slot,
                    unary,
                    order,
                    op1_mode,
                    op2_mode,
                    p,
                    magic,
                    shift,
                    rounds,
                });
            }
            OuterReduction::VarBarrett {
                p_col,
                op_col,
                all_pow2_and: true,
                ..
            } => {
                let mut rounds = Vec::with_capacity(lp.count);
                for iter in 0..lp.count {
                    let raw_m = lp.param_ints[iter * lp.int_param_cols + p_col as usize];
                    let is_and = op_col.is_some_and(|oc| {
                        VarBinOpKind::from_u8(lp.param_ops[iter * lp.op_param_cols + oc as usize])
                            == VarBinOpKind::BitAnd
                    });
                    let p_val = if is_and {
                        (raw_m as u32).wrapping_add(1)
                    } else {
                        raw_m as u32
                    };
                    let (p_eff, magic, shift) = unified_barrett_u32(p_val)?;
                    rounds.push(MixBarrettRound {
                        k: k_src.get(lp, iter) as u32,
                        p: p_eff,
                        magic,
                        shift,
                        op1_xor_mask: op1_spec.xor_mask(lp, iter),
                        op2_xor_mask: op2_spec.xor_mask(lp, iter),
                    });
                }
                return Some(FastIntPlan::Feistel2RotMixBarrett {
                    raw_slot,
                    unary,
                    order,
                    op1_mode,
                    op2_mode,
                    rounds,
                });
            }
            OuterReduction::VarAndOnly {
                mask_col,
                all_pow2_and: true,
                ..
            } => {
                let mut rounds = Vec::with_capacity(lp.count);
                for iter in 0..lp.count {
                    let raw_m = lp.param_ints[iter * lp.int_param_cols + mask_col as usize] as u32;
                    let (p_eff, magic, shift) = unified_barrett_u32(raw_m.wrapping_add(1))?;
                    rounds.push(MixBarrettRound {
                        k: k_src.get(lp, iter) as u32,
                        p: p_eff,
                        magic,
                        shift,
                        op1_xor_mask: op1_spec.xor_mask(lp, iter),
                        op2_xor_mask: op2_spec.xor_mask(lp, iter),
                    });
                }
                return Some(FastIntPlan::Feistel2RotMixBarrett {
                    raw_slot,
                    unary,
                    order,
                    op1_mode,
                    op2_mode,
                    rounds,
                });
            }
            OuterReduction::VarBarrett {
                p_col,
                op_col,
                all_pow2_and: false,
                ..
            } => {
                let mut rounds = Vec::with_capacity(lp.count);
                for iter in 0..lp.count {
                    let raw_m = lp.param_ints[iter * lp.int_param_cols + p_col as usize];
                    let is_and = op_col.is_some_and(|oc| {
                        VarBinOpKind::from_u8(lp.param_ops[iter * lp.op_param_cols + oc as usize])
                            == VarBinOpKind::BitAnd
                    });
                    let (p_eff, magic, shift, and_mask, is_and_mask) = if is_and {
                        (2, 1u32 << 31, 0, raw_m as u32, u32::MAX)
                    } else {
                        let (pe, m, s) = unified_barrett_u32(raw_m as u32)?;
                        (pe, m, s, 0, 0)
                    };
                    rounds.push(MixGeneralRound {
                        k: k_src.get(lp, iter) as u32,
                        p: p_eff,
                        magic,
                        shift,
                        and_mask,
                        is_and_mask,
                        op1_xor_mask: op1_spec.xor_mask(lp, iter),
                        op2_xor_mask: op2_spec.xor_mask(lp, iter),
                    });
                }
                return Some(FastIntPlan::Feistel2RotMixGeneral {
                    raw_slot,
                    unary,
                    order,
                    rounds,
                });
            }
            OuterReduction::VarAndOnly {
                mask_col,
                all_pow2_and: false,
                ..
            } => {
                let mut rounds = Vec::with_capacity(lp.count);
                for iter in 0..lp.count {
                    let raw_m = lp.param_ints[iter * lp.int_param_cols + mask_col as usize] as u32;
                    rounds.push(MixGeneralRound {
                        k: k_src.get(lp, iter) as u32,
                        p: 2,
                        magic: 1,
                        shift: 1,
                        and_mask: raw_m,
                        is_and_mask: u32::MAX,
                        op1_xor_mask: op1_spec.xor_mask(lp, iter),
                        op2_xor_mask: op2_spec.xor_mask(lp, iter),
                    });
                }
                return Some(FastIntPlan::Feistel2RotMixGeneral {
                    raw_slot,
                    unary,
                    order,
                    rounds,
                });
            }
        }
    }
    None
}

/// Attempts to build a specialized zero-dispatch `FastIntPlan` from `kernel`.
/// Requires all state values to be proven non-negative (`state_non_neg == true`) so unsigned
/// 32-bit Barrett arithmetic is 100% bit-for-bit identical to exact `i32` PostScript semantics.
pub(crate) fn try_build_fast_int_plan(
    lp: &ParamLoop,
    kernel: &FastIntKernel,
    state_non_neg: bool,
) -> Option<FastIntPlan> {
    if !state_non_neg || lp.count < 4 || kernel.state_in_kregs.len() != 2 {
        return None;
    }

    // Detect 2-state Feistel orientation `(a, b) -> (b, next)`, OR phase-rotated / 2-step Feistel!
    let s0_in = kernel.state_in_kregs[0];
    let s1_in = kernel.state_in_kregs[1];
    let s0_out = resolve_move(&kernel.ops, kernel.state_out_kregs[0]);
    let s1_out = resolve_move(&kernel.ops, kernel.state_out_kregs[1]);

    let (a_slot, a_kr, b_kr, next_kr) = if s0_out == s1_in {
        (0u8, s0_in, s1_in, s1_out)
    } else if s1_out == s0_in {
        (1u8, s1_in, s0_in, s0_out)
    } else {
        return try_match_rotated_feistel(lp, &kernel.ops, s0_in, s1_in, s0_out, s1_out);
    };

    // Match outer reduction on `next_kr`.
    let outer = match_outer_reduction(lp, &kernel.ops, next_kr)?;

    let inner_kr = match outer {
        OuterReduction::ConstBarrett { inner, .. }
        | OuterReduction::VarBarrett { inner, .. }
        | OuterReduction::VarAndOnly { inner, .. } => resolve_move(&kernel.ops, inner),
    };

    // ------------------------------------------------------------------------
    // Path 1: Try pure polynomial `(a + c2*b*b + c1*b + k) mod p` first!
    // ------------------------------------------------------------------------
    let mut poly = PolyTerms {
        has_a: false,
        c2: None,
        c1: None,
        ks: Vec::new(),
    };
    if collect_poly_add_terms(&kernel.ops, inner_kr, a_kr, b_kr, &mut poly, 0)
        && poly.has_a
        && poly.c2.is_none_or(|s| s.all_non_neg(lp))
        && poly.c1.is_none_or(|s| s.all_non_neg(lp))
        && poly.ks.iter().all(|s| s.all_non_neg(lp))
    {
        match outer {
            OuterReduction::ConstBarrett {
                p, magic, shift, ..
            } => {
                // Ultra-hot special case: `(a + b*b + k_i) mod p` (4 bytes/round!)
                if matches!(poly.c2, Some(ScalarSrc::Const(1))) && poly.c1.is_none() {
                    let mut ks = Vec::with_capacity(lp.count);
                    for iter in 0..lp.count {
                        let mut k_sum = 0u32;
                        for &ks_src in &poly.ks {
                            k_sum = k_sum.wrapping_add(ks_src.get(lp, iter) as u32);
                        }
                        ks.push(k_sum);
                    }
                    return Some(FastIntPlan::Feistel2SqAddModConst {
                        a_slot,
                        p,
                        magic,
                        shift,
                        ks,
                    });
                }
                let mut rounds = Vec::with_capacity(lp.count);
                for iter in 0..lp.count {
                    let c2 = poly.c2.map_or(0u32, |s| s.get(lp, iter) as u32);
                    let c1 = poly.c1.map_or(0u32, |s| s.get(lp, iter) as u32);
                    let mut k_sum = 0u32;
                    for &ks_src in &poly.ks {
                        k_sum = k_sum.wrapping_add(ks_src.get(lp, iter) as u32);
                    }
                    rounds.push(PolyRound { c2, c1, k: k_sum });
                }
                return Some(FastIntPlan::Feistel2PolyModConst {
                    a_slot,
                    p,
                    magic,
                    shift,
                    has_c2: poly.c2.is_some(),
                    has_c1: poly.c1.is_some(),
                    rounds,
                });
            }
            OuterReduction::VarBarrett {
                p_col,
                op_col,
                all_pow2_and: true,
                ..
            } => {
                let mut rounds = Vec::with_capacity(lp.count);
                for iter in 0..lp.count {
                    let c2 = poly.c2.map_or(0u32, |s| s.get(lp, iter) as u32);
                    let c1 = poly.c1.map_or(0u32, |s| s.get(lp, iter) as u32);
                    let mut k_sum = 0u32;
                    for &ks_src in &poly.ks {
                        k_sum = k_sum.wrapping_add(ks_src.get(lp, iter) as u32);
                    }
                    let raw_m = lp.param_ints[iter * lp.int_param_cols + p_col as usize];
                    let is_and = op_col.is_some_and(|oc| {
                        VarBinOpKind::from_u8(lp.param_ops[iter * lp.op_param_cols + oc as usize])
                            == VarBinOpKind::BitAnd
                    });
                    let p_val = if is_and {
                        (raw_m as u32).wrapping_add(1)
                    } else {
                        raw_m as u32
                    };
                    let (p_eff, magic, shift) = unified_barrett_u32(p_val)?;
                    rounds.push(PolyVarModRound {
                        c2,
                        c1,
                        k: k_sum,
                        p: p_eff,
                        magic,
                        shift,
                    });
                }
                return Some(FastIntPlan::Feistel2PolyModVar {
                    a_slot,
                    has_c2: poly.c2.is_some(),
                    has_c1: poly.c1.is_some(),
                    rounds,
                });
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------------------
    // Path 1b: Mixed linear/quadratic Feistel:
    // `(((b * (is_quad ? b : c_i)) + k_i) <add|xor> a) <mod p_i | and (2^m - 1)>`
    // Split into maximal contiguous homogeneous segments (ConstMod / Pow2Mask / VarBarrett)!
    // ------------------------------------------------------------------------
    if let Some(plan) =
        try_build_segmented_quad_mix(lp, &kernel.ops, a_slot, a_kr, b_kr, inner_kr, &outer)
    {
        return Some(plan);
    }

    // ------------------------------------------------------------------------
    // Path 2: General mixed `{Add, Xor}` Feistel `combine(f(b), a, k_i) <mod|and> m_i`!
    // ------------------------------------------------------------------------
    let (unary, order, op1_spec, op2_spec, k_src) =
        match_feistel_combine(lp, &kernel.ops, inner_kr, a_kr, b_kr)?;
    if !k_src.all_non_neg(lp) {
        return None;
    }

    let op1_mode = op1_spec.mode();
    let op2_mode = op2_spec.mode();

    match outer {
        OuterReduction::ConstBarrett {
            p, magic, shift, ..
        } => {
            let mut rounds = Vec::with_capacity(lp.count);
            for iter in 0..lp.count {
                rounds.push(MixConstModRound {
                    k: k_src.get(lp, iter) as u32,
                    op1_xor_mask: op1_spec.xor_mask(lp, iter),
                    op2_xor_mask: op2_spec.xor_mask(lp, iter),
                });
            }
            Some(FastIntPlan::Feistel2MixConstMod {
                a_slot,
                unary,
                order,
                op1_mode,
                op2_mode,
                p,
                magic,
                shift,
                rounds,
            })
        }
        OuterReduction::VarBarrett {
            p_col,
            op_col,
            all_pow2_and: true,
            ..
        } => {
            let mut rounds = Vec::with_capacity(lp.count);
            for iter in 0..lp.count {
                let raw_m = lp.param_ints[iter * lp.int_param_cols + p_col as usize];
                let is_and = op_col.is_some_and(|oc| {
                    VarBinOpKind::from_u8(lp.param_ops[iter * lp.op_param_cols + oc as usize])
                        == VarBinOpKind::BitAnd
                });
                let p_val = if is_and {
                    (raw_m as u32).wrapping_add(1)
                } else {
                    raw_m as u32
                };
                let (p_eff, magic, shift) = unified_barrett_u32(p_val)?;
                rounds.push(MixBarrettRound {
                    k: k_src.get(lp, iter) as u32,
                    p: p_eff,
                    magic,
                    shift,
                    op1_xor_mask: op1_spec.xor_mask(lp, iter),
                    op2_xor_mask: op2_spec.xor_mask(lp, iter),
                });
            }
            Some(FastIntPlan::Feistel2MixBarrett {
                a_slot,
                unary,
                order,
                op1_mode,
                op2_mode,
                rounds,
            })
        }
        OuterReduction::VarAndOnly {
            mask_col,
            all_pow2_and: true,
            ..
        } => {
            let mut rounds = Vec::with_capacity(lp.count);
            for iter in 0..lp.count {
                let raw_m = lp.param_ints[iter * lp.int_param_cols + mask_col as usize] as u32;
                let (p_eff, magic, shift) = unified_barrett_u32(raw_m.wrapping_add(1))?;
                rounds.push(MixBarrettRound {
                    k: k_src.get(lp, iter) as u32,
                    p: p_eff,
                    magic,
                    shift,
                    op1_xor_mask: op1_spec.xor_mask(lp, iter),
                    op2_xor_mask: op2_spec.xor_mask(lp, iter),
                });
            }
            Some(FastIntPlan::Feistel2MixBarrett {
                a_slot,
                unary,
                order,
                op1_mode,
                op2_mode,
                rounds,
            })
        }
        OuterReduction::VarBarrett {
            p_col,
            op_col,
            all_pow2_and: false,
            ..
        } => {
            let mut rounds = Vec::with_capacity(lp.count);
            for iter in 0..lp.count {
                let raw_m = lp.param_ints[iter * lp.int_param_cols + p_col as usize];
                let is_and = op_col.is_some_and(|oc| {
                    VarBinOpKind::from_u8(lp.param_ops[iter * lp.op_param_cols + oc as usize])
                        == VarBinOpKind::BitAnd
                });
                let (p_eff, magic, shift, and_mask, is_and_mask) = if is_and {
                    (2, 1, 1, raw_m as u32, u32::MAX)
                } else {
                    let (pe, m, s) = unified_barrett_u32(raw_m as u32)?;
                    (pe, m, s, 0, 0)
                };
                rounds.push(MixGeneralRound {
                    k: k_src.get(lp, iter) as u32,
                    p: p_eff,
                    magic,
                    shift,
                    and_mask,
                    is_and_mask,
                    op1_xor_mask: op1_spec.xor_mask(lp, iter),
                    op2_xor_mask: op2_spec.xor_mask(lp, iter),
                });
            }
            Some(FastIntPlan::Feistel2MixGeneral {
                a_slot,
                unary,
                order,
                rounds,
            })
        }
        OuterReduction::VarAndOnly {
            mask_col,
            all_pow2_and: false,
            ..
        } => {
            let mut rounds = Vec::with_capacity(lp.count);
            for iter in 0..lp.count {
                let raw_m = lp.param_ints[iter * lp.int_param_cols + mask_col as usize] as u32;
                rounds.push(MixGeneralRound {
                    k: k_src.get(lp, iter) as u32,
                    p: 2,
                    magic: 1u32 << 31,
                    shift: 0,
                    and_mask: raw_m,
                    is_and_mask: u32::MAX,
                    op1_xor_mask: op1_spec.xor_mask(lp, iter),
                    op2_xor_mask: op2_spec.xor_mask(lp, iter),
                });
            }
            Some(FastIntPlan::Feistel2MixGeneral {
                a_slot,
                unary,
                order,
                rounds,
            })
        }
    }
}

/// Matches `(f(b) op1 a) op2 k`, `(f(b) op1 k) op2 a`, `(a op1 k) op2 f(b)`, or `f(b) op1 a` (with k=0).
fn match_feistel_combine(
    lp: &ParamLoop,
    ops: &[FastIntOp],
    kr: u8,
    a_kr: u8,
    b_kr: u8,
) -> Option<(UnaryMixOp, CombineOrder, BinOpSpec, BinOpSpec, ScalarSrc)> {
    let (lhs, rhs, op2) = match_add_xor_bin(lp, ops, kr)?;
    let lhs_r = resolve_move(ops, lhs);

    // Case 1: `inner = t1 <op2> k` (or `k <op2> t1`)
    let k_and_t1 = match rhs {
        BinRhs::Param(col) => Some((ScalarSrc::Param(col), lhs_r)),
        BinRhs::Reg(r) => {
            let rr = resolve_move(ops, r);
            if let Some(k) = as_scalar_src(ops, rr) {
                Some((k, lhs_r))
            } else {
                as_scalar_src(ops, lhs_r).map(|k| (k, rr))
            }
        }
    };
    if let Some((k_src, t1)) = k_and_t1
        && let Some((t1_l, BinRhs::Reg(t1_r), op1)) = match_add_xor_bin(lp, ops, t1)
    {
        let r1 = resolve_move(ops, t1_l);
        let r2 = resolve_move(ops, t1_r);
        if r1 == a_kr
            && let Some(u) = match_unary_mix(ops, r2, b_kr)
        {
            return Some((u, CombineOrder::FbAK, op1, op2, k_src));
        }
        if r2 == a_kr
            && let Some(u) = match_unary_mix(ops, r1, b_kr)
        {
            return Some((u, CombineOrder::FbAK, op1, op2, k_src));
        }
    }

    // Case 2: `inner = t1 <op2> a` (or `a <op2> t1`), where `t1 = f(b) <op1> k`
    if let BinRhs::Reg(r) = rhs {
        let rr = resolve_move(ops, r);
        let t1_opt = if rr == a_kr {
            Some(lhs_r)
        } else if lhs_r == a_kr {
            Some(rr)
        } else {
            None
        };
        if let Some(t1) = t1_opt {
            // Subcase 2a: no `k` (`t1 = f(b)` directly!)
            if let Some(u) = match_unary_mix(ops, t1, b_kr) {
                return Some((
                    u,
                    CombineOrder::FbAK,
                    op2,
                    BinOpSpec::Add,
                    ScalarSrc::Const(0),
                ));
            }
            // Subcase 2b: `t1 = f(b) <op1> k`
            if let Some((t1_l, t1_rhs, op1)) = match_add_xor_bin(lp, ops, t1) {
                let r1 = resolve_move(ops, t1_l);
                let fb_k = match t1_rhs {
                    BinRhs::Param(col) => Some((r1, ScalarSrc::Param(col))),
                    BinRhs::Reg(r) => {
                        let r2 = resolve_move(ops, r);
                        if let Some(k) = as_scalar_src(ops, r2) {
                            Some((r1, k))
                        } else {
                            as_scalar_src(ops, r1).map(|k| (r2, k))
                        }
                    }
                };
                if let Some((fb_kr, k_src)) = fb_k
                    && let Some(u) = match_unary_mix(ops, fb_kr, b_kr)
                {
                    return Some((u, CombineOrder::FbKA, op1, op2, k_src));
                }
            }
        }

        // Case 3: `inner = (a <op1> k) <op2> f(b)` (or `f(b) <op2> (a <op1> k)`)
        let ak_and_fb = if let Some(u) = match_unary_mix(ops, rr, b_kr) {
            Some((lhs_r, u))
        } else {
            match_unary_mix(ops, lhs_r, b_kr).map(|u| (rr, u))
        };
        if let Some((t1, u)) = ak_and_fb
            && let Some((t1_l, t1_rhs, op1)) = match_add_xor_bin(lp, ops, t1)
        {
            let r1 = resolve_move(ops, t1_l);
            let k_opt = match t1_rhs {
                BinRhs::Param(col) if r1 == a_kr => Some(ScalarSrc::Param(col)),
                BinRhs::Reg(r) => {
                    let r2 = resolve_move(ops, r);
                    if r1 == a_kr {
                        as_scalar_src(ops, r2)
                    } else if r2 == a_kr {
                        as_scalar_src(ops, r1)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(k_src) = k_opt {
                return Some((u, CombineOrder::AkFb, op1, op2, k_src));
            }
        }
    }

    None
}

// ============================================================================
// Level 2: General `FastIntOp` Superinstruction Fusion & Branchless Lowering
// ============================================================================

/// Optimizes `kernel.ops` in-place with branchless `Add`/`Xor` & `Mod`/`And` tables and
/// multi-op superinstructions so even non-Feistel / arbitrary `k`-state kernels run fast!
pub(crate) fn optimize_general_fast_int_ops(
    lp: &ParamLoop,
    ops: &mut Vec<FastIntOp>,
    state_out_kregs: &[u8],
    final_extra_kregs: &[(u8, RegId)],
    mask_tables: &mut Vec<Vec<u32>>,
    unified_barrett_tables: &mut Vec<Vec<(u32, u32, u32)>>,
) {
    // Pass A: Convert `VarBin` / `VarBinParam` with `{Add, Xor}` or `{Mod, And(2^k-1)}` to branchless!
    for op in ops.iter_mut() {
        match *op {
            FastIntOp::VarBin { dst, a, b, op_col } => {
                if let Some(spec) = op_col_add_xor_spec(lp, op_col) {
                    match spec {
                        BinOpSpec::Add => *op = FastIntOp::Add { dst, a, b },
                        BinOpSpec::Xor => *op = FastIntOp::Xor { dst, a, b },
                        BinOpSpec::VarAddXor(oc) if mask_tables.len() < u8::MAX as usize => {
                            let mut masks = Vec::with_capacity(lp.count);
                            for iter in 0..lp.count {
                                masks.push(BinOpSpec::VarAddXor(oc).xor_mask(lp, iter));
                            }
                            let idx = mask_tables.len() as u8;
                            mask_tables.push(masks);
                            *op = FastIntOp::BranchlessAddXor {
                                dst,
                                a,
                                b,
                                mask_table_idx: idx,
                            };
                        }
                        _ => {}
                    }
                }
            }
            FastIntOp::VarBinParam {
                dst,
                a,
                param_col,
                op_col,
                non_neg_a,
                ..
            } => {
                if let Some(spec) = op_col_add_xor_spec(lp, op_col) {
                    match spec {
                        BinOpSpec::Add => {
                            *op = FastIntOp::AddParam {
                                dst,
                                a,
                                col: param_col,
                            }
                        }
                        BinOpSpec::Xor => {
                            *op = FastIntOp::XorParam {
                                dst,
                                a,
                                col: param_col,
                            }
                        }
                        BinOpSpec::VarAddXor(oc) if mask_tables.len() < u8::MAX as usize => {
                            let mut masks = Vec::with_capacity(lp.count);
                            for iter in 0..lp.count {
                                masks.push(BinOpSpec::VarAddXor(oc).xor_mask(lp, iter));
                            }
                            let idx = mask_tables.len() as u8;
                            mask_tables.push(masks);
                            *op = FastIntOp::BranchlessAddXorParam {
                                dst,
                                a,
                                param_col,
                                mask_table_idx: idx,
                            };
                        }
                        _ => {}
                    }
                } else if non_neg_a && unified_barrett_tables.len() < u8::MAX as usize {
                    // Check if op_col is subset of `{ModI, BitAnd}` with all BitAnd masks `2^k - 1`!
                    let ocols = lp.op_param_cols;
                    let oc = op_col as usize;
                    let icols = lp.int_param_cols;
                    let ic = param_col as usize;
                    let mut ok = true;
                    for iter in 0..lp.count {
                        let m = lp.param_ints[iter * icols + ic];
                        match VarBinOpKind::from_u8(lp.param_ops[iter * ocols + oc]) {
                            VarBinOpKind::ModI if m >= 2 => {}
                            VarBinOpKind::BitAnd if is_pow2_minus_1(m) => {}
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        let mut tbl = Vec::with_capacity(lp.count);
                        for iter in 0..lp.count {
                            let m = lp.param_ints[iter * icols + ic];
                            let is_and = VarBinOpKind::from_u8(lp.param_ops[iter * ocols + oc])
                                == VarBinOpKind::BitAnd;
                            let p = if is_and {
                                (m as u32).wrapping_add(1)
                            } else {
                                m as u32
                            };
                            let Some(entry) = unified_barrett_u32(p) else {
                                ok = false;
                                break;
                            };
                            tbl.push(entry);
                        }
                        if ok {
                            let idx = unified_barrett_tables.len() as u8;
                            unified_barrett_tables.push(tbl);
                            *op = FastIntOp::BranchlessModBarrettParam {
                                dst,
                                a,
                                barrett_idx: idx,
                            };
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Pass B: Peephole superinstruction fusion (`ShiftXorShift`, `MulAdd`, `MulAddParam`)!
    // Count uses of each kreg so we only eliminate single-use intermediates.
    let mut uses = [0u16; 32];
    // Both the next iteration and the enclosing function read kernel registers.
    for &r in state_out_kregs
        .iter()
        .chain(final_extra_kregs.iter().map(|(r, _)| r))
    {
        if (r as usize) < uses.len() {
            uses[r as usize] = uses[r as usize].saturating_add(1);
        }
    }
    for op in ops.iter() {
        for r in fast_op_reads(op) {
            if (r as usize) < uses.len() {
                uses[r as usize] = uses[r as usize].saturating_add(1);
            }
        }
    }
    let mut fused = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        // Pattern 1: `t1 = BitShiftConst(x, s1); t2 = BitShiftConst(x, s2); dst = Xor(t1, t2)`
        if i + 2 < ops.len()
            && let FastIntOp::BitShiftConst {
                dst: d1,
                a: x1,
                shift: s1,
            } = ops[i]
            && let FastIntOp::BitShiftConst {
                dst: d2,
                a: x2,
                shift: s2,
            } = ops[i + 1]
            && let FastIntOp::Xor { dst, a, b } = ops[i + 2]
            && x1 == x2
            && ((a == d1 && b == d2) || (a == d2 && b == d1))
            && uses[d1 as usize] == 1
            && uses[d2 as usize] == 1
            && (-31..=31).contains(&s1)
            && (-31..=31).contains(&s2)
        {
            fused.push(FastIntOp::ShiftXorShift {
                dst,
                a: x1,
                s1: s1 as i8,
                s2: s2 as i8,
            });
            i += 3;
            continue;
        }
        // Pattern 2: `t = Mul(a, b); dst = Add(t, c)` or `Add(c, t)`
        if i + 1 < ops.len()
            && let FastIntOp::Mul { dst: d1, a, b } = ops[i]
            && uses[d1 as usize] == 1
        {
            match ops[i + 1] {
                FastIntOp::Add { dst, a: aa, b: bb } if aa == d1 => {
                    fused.push(FastIntOp::MulAdd { dst, a, b, c: bb });
                    i += 2;
                    continue;
                }
                FastIntOp::Add { dst, a: aa, b: bb } if bb == d1 => {
                    fused.push(FastIntOp::MulAdd { dst, a, b, c: aa });
                    i += 2;
                    continue;
                }
                FastIntOp::AddParam { dst, a: aa, col } if aa == d1 => {
                    fused.push(FastIntOp::MulAddParam { dst, a, b, col });
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        fused.push(ops[i].clone());
        i += 1;
    }
    *ops = fused;
}

fn fast_op_reads(op: &FastIntOp) -> [u8; 3] {
    const NONE: u8 = 255;
    match *op {
        FastIntOp::LoadParam { .. } | FastIntOp::Const { .. } => [NONE, NONE, NONE],
        FastIntOp::Move { src, .. } => [src, NONE, NONE],
        FastIntOp::AddParam { a, .. }
        | FastIntOp::MulParam { a, .. }
        | FastIntOp::AndParam { a, .. }
        | FastIntOp::XorParam { a, .. }
        | FastIntOp::Not { a, .. }
        | FastIntOp::Neg { a, .. }
        | FastIntOp::Abs { a, .. }
        | FastIntOp::ModConstPos { a, .. }
        | FastIntOp::ModConstSigned { a, .. }
        | FastIntOp::ModPow2Pos { a, .. }
        | FastIntOp::ModParamPos { a, .. }
        | FastIntOp::BitShiftConst { a, .. }
        | FastIntOp::VarBinParam { a, .. }
        | FastIntOp::BranchlessAddXorParam { a, .. }
        | FastIntOp::BranchlessModBarrettParam { a, .. }
        | FastIntOp::ShiftXorShift { a, .. } => [a, NONE, NONE],
        FastIntOp::Add { a, b, .. }
        | FastIntOp::Sub { a, b, .. }
        | FastIntOp::Mul { a, b, .. }
        | FastIntOp::And { a, b, .. }
        | FastIntOp::Or { a, b, .. }
        | FastIntOp::Xor { a, b, .. }
        | FastIntOp::ModVar { a, b, .. }
        | FastIntOp::IdivVar { a, b, .. }
        | FastIntOp::BitShift { a, b, .. }
        | FastIntOp::VarBin { a, b, .. }
        | FastIntOp::VarBinOrSelfParam { a, alt_b: b, .. }
        | FastIntOp::BranchlessAddXor { a, b, .. }
        | FastIntOp::MulAddParam { a, b, .. } => [a, b, NONE],
        FastIntOp::MulAdd { a, b, c, .. } => [a, b, c],
    }
}

// ============================================================================
// High-Speed Zero-Dispatch Execution (8-Wide NEON + Scalar)
// ============================================================================

#[inline(always)]
fn eval_unary_u32(unary: UnaryMixOp, b: u32) -> u32 {
    match unary {
        UnaryMixOp::Identity => b,
        UnaryMixOp::Square => b.wrapping_mul(b),
        UnaryMixOp::MulConst(c) => b.wrapping_mul(c),
        UnaryMixOp::ShiftXorShift { s1, s2, mask1 } => {
            (u32_ps_shift(b, s1) & mask1) ^ u32_ps_shift(b, s2)
        }
        UnaryMixOp::ShiftAddShift { s1, s2 } => {
            u32_ps_shift(b, s1).wrapping_add(u32_ps_shift(b, s2))
        }
        UnaryMixOp::ShiftOrShift { s1, s2 } => u32_ps_shift(b, s1) | u32_ps_shift(b, s2),
        UnaryMixOp::MulConstXorShift { mul, s } => b.wrapping_mul(mul) ^ u32_ps_shift(b, s),
        UnaryMixOp::SquareAddMulConst { c1 } => b.wrapping_mul(b).wrapping_add(b.wrapping_mul(c1)),
    }
}

#[inline(always)]
fn apply_op_u32<const MODE: u8>(x: u32, y: u32, xor_mask: u32) -> u32 {
    match MODE {
        0 => x.wrapping_add(y),
        1 => x ^ y,
        _ => {
            let add_v = x.wrapping_add(y);
            let xor_v = x ^ y;
            add_v ^ ((add_v ^ xor_v) & xor_mask)
        }
    }
}

#[inline(always)]
fn combine_u32<const OP1: u8, const OP2: u8>(
    order: CombineOrder,
    fb: u32,
    a: u32,
    k: u32,
    m1: u32,
    m2: u32,
) -> u32 {
    match order {
        CombineOrder::FbAK => {
            let t1 = apply_op_u32::<OP1>(fb, a, m1);
            apply_op_u32::<OP2>(t1, k, m2)
        }
        CombineOrder::FbKA => {
            let t1 = apply_op_u32::<OP1>(fb, k, m1);
            apply_op_u32::<OP2>(t1, a, m2)
        }
        CombineOrder::AkFb => {
            let t1 = apply_op_u32::<OP1>(a, k, m1);
            apply_op_u32::<OP2>(t1, fb, m2)
        }
    }
}

/// Runs `plan` for `rounds_to_run` iterations on `[u32; N]` state registers `(s0, s1)`.
/// Independent lanes allow LLVM to vectorize integer arithmetic and modular reduction.
pub(crate) fn exec_fast_int_plan_batch<const N: usize>(
    plan: &FastIntPlan,
    s0: &mut [u32; N],
    s1: &mut [u32; N],
    rounds_to_run: usize,
) {
    match plan {
        FastIntPlan::Feistel2SqAddModConst {
            a_slot,
            p,
            magic,
            shift,
            ks,
        } => {
            let (a, b) = if *a_slot == 0 { (s0, s1) } else { (s1, s0) };
            exec_sq_add_mod_const_n(a, b, *p, *magic, *shift, &ks[..rounds_to_run]);
        }
        FastIntPlan::Feistel2PolyModConst {
            a_slot,
            p,
            magic,
            shift,
            has_c2,
            has_c1,
            rounds,
        } => {
            let (a, b) = if *a_slot == 0 { (s0, s1) } else { (s1, s0) };
            let slice = &rounds[..rounds_to_run];
            match (*has_c2, *has_c1) {
                (true, true) => exec_poly_const_n::<N, true, true>(a, b, *p, *magic, *shift, slice),
                (true, false) => {
                    exec_poly_const_n::<N, true, false>(a, b, *p, *magic, *shift, slice)
                }
                (false, true) => {
                    exec_poly_const_n::<N, false, true>(a, b, *p, *magic, *shift, slice)
                }
                (false, false) => {
                    exec_poly_const_n::<N, false, false>(a, b, *p, *magic, *shift, slice)
                }
            }
        }
        FastIntPlan::Feistel2PolyModVar {
            a_slot,
            has_c2,
            has_c1,
            rounds,
        } => {
            let (a, b) = if *a_slot == 0 { (s0, s1) } else { (s1, s0) };
            let slice = &rounds[..rounds_to_run];
            let has_c2 = *has_c2;
            let has_c1 = *has_c1;
            let mut chunks = slice.chunks_exact(2);
            for pair in &mut chunks {
                let r0 = pair[0];
                let r1 = pair[1];
                for l in 0..N {
                    let mut t = a[l].wrapping_add(r0.k);
                    if has_c2 {
                        t = t.wrapping_add(b[l].wrapping_mul(b[l]).wrapping_mul(r0.c2));
                    }
                    if has_c1 {
                        t = t.wrapping_add(b[l].wrapping_mul(r0.c1));
                    }
                    a[l] = barrett_rem_u32_fast(t, r0.p, r0.magic, r0.shift);
                }
                for l in 0..N {
                    let mut t = b[l].wrapping_add(r1.k);
                    if has_c2 {
                        t = t.wrapping_add(a[l].wrapping_mul(a[l]).wrapping_mul(r1.c2));
                    }
                    if has_c1 {
                        t = t.wrapping_add(a[l].wrapping_mul(r1.c1));
                    }
                    b[l] = barrett_rem_u32_fast(t, r1.p, r1.magic, r1.shift);
                }
            }
            if let Some(&rl) = chunks.remainder().first() {
                for l in 0..N {
                    let mut t = a[l].wrapping_add(rl.k);
                    if has_c2 {
                        t = t.wrapping_add(b[l].wrapping_mul(b[l]).wrapping_mul(rl.c2));
                    }
                    if has_c1 {
                        t = t.wrapping_add(b[l].wrapping_mul(rl.c1));
                    }
                    let next = barrett_rem_u32_fast(t, rl.p, rl.magic, rl.shift);
                    a[l] = b[l];
                    b[l] = next;
                }
            }
        }
        FastIntPlan::Feistel2MixConstMod {
            a_slot,
            unary,
            order,
            op1_mode,
            op2_mode,
            p,
            magic,
            shift,
            rounds,
        } => {
            let (a, b) = if *a_slot == 0 { (s0, s1) } else { (s1, s0) };
            dispatch_mix_const_mod_n(
                a,
                b,
                *unary,
                *order,
                *op1_mode,
                *op2_mode,
                *p,
                *magic,
                *shift,
                &rounds[..rounds_to_run],
            );
        }
        FastIntPlan::Feistel2MixBarrett {
            a_slot,
            unary,
            order,
            op1_mode,
            op2_mode,
            rounds,
        } => {
            let (a, b) = if *a_slot == 0 { (s0, s1) } else { (s1, s0) };
            dispatch_mix_barrett_n(
                a,
                b,
                *unary,
                *order,
                *op1_mode,
                *op2_mode,
                &rounds[..rounds_to_run],
            );
        }
        FastIntPlan::Feistel2MixGeneral {
            a_slot,
            unary,
            order,
            rounds,
        } => {
            let (a, b) = if *a_slot == 0 { (s0, s1) } else { (s1, s0) };
            let unary = *unary;
            let order = *order;
            let slice = &rounds[..rounds_to_run];
            let mut chunks = slice.chunks_exact(2);
            for pair in &mut chunks {
                let r0 = pair[0];
                let r1 = pair[1];
                for l in 0..N {
                    let fb = eval_unary_u32(unary, b[l]);
                    let t = combine_u32::<2, 2>(
                        order,
                        fb,
                        a[l],
                        r0.k,
                        r0.op1_xor_mask,
                        r0.op2_xor_mask,
                    );
                    let rem = barrett_rem_u32_fast(t, r0.p, r0.magic, r0.shift);
                    let and_v = t & r0.and_mask;
                    a[l] = rem ^ ((rem ^ and_v) & r0.is_and_mask);
                }
                for l in 0..N {
                    let fb = eval_unary_u32(unary, a[l]);
                    let t = combine_u32::<2, 2>(
                        order,
                        fb,
                        b[l],
                        r1.k,
                        r1.op1_xor_mask,
                        r1.op2_xor_mask,
                    );
                    let rem = barrett_rem_u32_fast(t, r1.p, r1.magic, r1.shift);
                    let and_v = t & r1.and_mask;
                    b[l] = rem ^ ((rem ^ and_v) & r1.is_and_mask);
                }
            }
            if let Some(&rl) = chunks.remainder().first() {
                for l in 0..N {
                    let fb = eval_unary_u32(unary, b[l]);
                    let t = combine_u32::<2, 2>(
                        order,
                        fb,
                        a[l],
                        rl.k,
                        rl.op1_xor_mask,
                        rl.op2_xor_mask,
                    );
                    let rem = barrett_rem_u32_fast(t, rl.p, rl.magic, rl.shift);
                    let and_v = t & rl.and_mask;
                    let next = rem ^ ((rem ^ and_v) & rl.is_and_mask);
                    a[l] = b[l];
                    b[l] = next;
                }
            }
        }
        FastIntPlan::Feistel2Rot2SqModConst {
            raw_slot,
            p,
            magic,
            shift,
            pairs,
        } => {
            let (raw, prev_y) = if *raw_slot == 0 { (s0, s1) } else { (s1, s0) };
            exec_rot2_sq_mod_const_n(raw, prev_y, *p, *magic, *shift, &pairs[..rounds_to_run]);
        }
        FastIntPlan::Feistel2Rot2SqPostKModConst {
            raw_slot,
            p,
            magic,
            shift,
            pairs,
        } => {
            let (raw, prev_y) = if *raw_slot == 0 { (s0, s1) } else { (s1, s0) };
            let (p, magic, shift) = (*p, *magic, *shift);
            for &[k0, k1] in &pairs[..rounds_to_run] {
                for l in 0..N {
                    let y0 = barrett_rem_u32_fast(raw[l], p, magic, shift);
                    let raw1 = y0.wrapping_mul(y0).wrapping_add(prev_y[l]).wrapping_add(k0);
                    let y1 = barrett_rem_u32_fast(raw1, p, magic, shift);
                    raw[l] = y1.wrapping_mul(y1).wrapping_add(y0).wrapping_add(k1);
                    prev_y[l] = y1;
                }
            }
        }
        FastIntPlan::Feistel2Rot1SqModConst {
            raw_slot,
            p,
            magic,
            shift,
            ks,
        } => {
            let (raw, prev_y) = if *raw_slot == 0 { (s0, s1) } else { (s1, s0) };
            let p = *p;
            let magic = *magic;
            let shift = *shift;
            for &k in &ks[..rounds_to_run] {
                for l in 0..N {
                    let y = barrett_rem_u32_fast(raw[l].wrapping_add(k), p, magic, shift);
                    raw[l] = y.wrapping_mul(y).wrapping_add(prev_y[l]);
                    prev_y[l] = y;
                }
            }
        }
        FastIntPlan::Feistel2RotMixConstMod {
            raw_slot,
            unary,
            order,
            op1_mode,
            op2_mode,
            p,
            magic,
            shift,
            rounds,
        } => {
            let (raw, prev_y) = if *raw_slot == 0 { (s0, s1) } else { (s1, s0) };
            exec_rot_mix_const_n(
                raw,
                prev_y,
                *unary,
                *order,
                *op1_mode,
                *op2_mode,
                *p,
                *magic,
                *shift,
                &rounds[..rounds_to_run],
            );
        }
        FastIntPlan::Feistel2RotMixBarrett {
            raw_slot,
            unary,
            order,
            op1_mode,
            op2_mode,
            rounds,
        } => {
            let (raw, prev_y) = if *raw_slot == 0 { (s0, s1) } else { (s1, s0) };
            dispatch_rot_mix_barrett_n(
                raw,
                prev_y,
                *unary,
                *order,
                *op1_mode,
                *op2_mode,
                &rounds[..rounds_to_run],
            );
        }
        FastIntPlan::Feistel2RotMixGeneral {
            raw_slot,
            unary,
            order,
            rounds,
        } => {
            let (raw, prev_y) = if *raw_slot == 0 { (s0, s1) } else { (s1, s0) };
            let unary = *unary;
            let order = *order;
            for r in &rounds[..rounds_to_run] {
                let (k, p, magic, shift, and_mask, is_and_mask, m1, m2) = (
                    r.k,
                    r.p,
                    r.magic,
                    r.shift,
                    r.and_mask,
                    r.is_and_mask,
                    r.op1_xor_mask,
                    r.op2_xor_mask,
                );
                for l in 0..N {
                    let rem = barrett_rem_u32_fast(raw[l], p, magic, shift);
                    let and_v = raw[l] & and_mask;
                    let y = rem ^ ((rem ^ and_v) & is_and_mask);
                    let fb = eval_unary_u32(unary, y);
                    raw[l] = combine_u32::<2, 2>(order, fb, prev_y[l], k, m1, m2);
                    prev_y[l] = y;
                }
            }
        }
        FastIntPlan::Feistel2RotPreKMixBarrett {
            raw_slot,
            unary,
            rounds,
        } => {
            let (raw, prev_y) = if *raw_slot == 0 { (s0, s1) } else { (s1, s0) };
            let unary = *unary;
            for r in &rounds[..rounds_to_run] {
                let (k, p, magic, shift, m1, m2) =
                    (r.k, r.p, r.magic, r.shift, r.op1_xor_mask, r.op2_xor_mask);
                for l in 0..N {
                    let t0 = apply_op_u32::<2>(raw[l], k, m2);
                    let y = barrett_rem_u32_fast(t0, p, magic, shift);
                    let fb = eval_unary_u32(unary, y);
                    raw[l] = apply_op_u32::<2>(fb, prev_y[l], m1);
                    prev_y[l] = y;
                }
            }
        }
        FastIntPlan::Feistel2SegmentedQuadMix { a_slot, segments } => {
            let (a, b) = if *a_slot == 0 { (s0, s1) } else { (s1, s0) };
            let mut rem = rounds_to_run;
            for seg in segments {
                if rem == 0 {
                    break;
                }
                let take = seg.len().min(rem);
                match seg {
                    QuadMixSegment::ConstModAddOnly {
                        p,
                        magic,
                        shift,
                        rounds,
                        centered,
                    } => match centered {
                        Some(CenteredPlan::Folded(blocks)) if take == rounds.len() => {
                            exec_squares(a, b, *p, blocks);
                        }
                        Some(CenteredPlan::Direct(rf)) if take >= 2 => {
                            exec_quad_mix_const_mod_add_f32_n(a, b, *p, &rf[..take]);
                        }
                        _ => {
                            exec_quad_mix_const_mod_add_n(a, b, *p, *magic, *shift, &rounds[..take])
                        }
                    },
                    QuadMixSegment::Pow2MaskAddOnly { mask, rounds } => {
                        exec_quad_mix_pow2_add_n(a, b, *mask, &rounds[..take]);
                    }
                    QuadMixSegment::Pow2MaskAddXor {
                        mask,
                        rounds,
                        rounds_u16,
                    } => {
                        if let Some(r16) = rounds_u16.as_deref()
                            && take >= 2
                        {
                            exec_quad_mix_pow2_add_xor_u16_n(a, b, *mask, &r16[..take]);
                        } else {
                            exec_quad_mix_pow2_add_xor_n(a, b, *mask, &rounds[..take]);
                        }
                    }
                    QuadMixSegment::ConstModAddXor {
                        p,
                        magic,
                        shift,
                        rounds,
                    } => {
                        exec_quad_mix_const_mod_add_xor_n(a, b, *p, *magic, *shift, &rounds[..take])
                    }
                    QuadMixSegment::VarBarrettAddXor { rounds } => {
                        exec_quad_mix_var_barrett_n(a, b, &rounds[..take]);
                    }
                }
                rem -= take;
            }
        }
    }
}

/// Recognizes `(((b * (is_quad ? b : c_i)) + k_i) <add|xor> a) <mod p_i | and (2^m - 1)>`
/// and compiles it into optimal contiguous homogeneous segments (`ConstMod` / `Pow2Mask` / `VarBarrett`).
fn try_build_segmented_quad_mix(
    lp: &ParamLoop,
    ops: &[FastIntOp],
    a_slot: u8,
    a_kr: u8,
    b_kr: u8,
    inner_kr: u8,
    outer: &OuterReduction,
) -> Option<FastIntPlan> {
    // Only handles reductions representable as unsigned modulus `p >= 2` (including `and (2^m - 1)`).
    match outer {
        OuterReduction::ConstBarrett { .. } => {}
        OuterReduction::VarBarrett {
            all_pow2_and: true, ..
        }
        | OuterReduction::VarAndOnly {
            all_pow2_and: true, ..
        } => {}
        _ => return None,
    }

    // Step 1: Match outer combine `t1 <add|xor> a` (either operand order).
    let (lhs, rhs, outer_op) = match_add_xor_bin(lp, ops, inner_kr)?;
    let BinRhs::Reg(rhs_r) = rhs else {
        return None;
    };
    let r1 = resolve_move(ops, lhs);
    let r2 = resolve_move(ops, rhs_r);
    let t1_kr = if r1 == a_kr {
        r2
    } else if r2 == a_kr {
        r1
    } else {
        return None;
    };

    // Step 2: Match `t1 = mul_kr + k_i` (optional `+ k_i`, must be `Add` with non-negative `k_i`).
    let (mul_kr, k_src) = match_opt_add_scalar(ops, t1_kr);
    if !k_src.all_non_neg(lp) {
        return None;
    }

    // Step 3: Match `mul_kr = b * (is_quad ? b : c_i)` (from `VarBinOrSelfParam`, `MulParam`, or `Mul(b, b)`).
    enum MulKind {
        VarQuadOrParam { param_col: u8, op_col: u8 },
        ParamOnly { param_col: u8 },
        SquareOnly,
    }
    let mul_kind = match *find_def(ops, resolve_move(ops, mul_kr))? {
        FastIntOp::VarBinOrSelfParam {
            a,
            alt_b,
            param_col,
            op_col,
            ..
        } if resolve_move(ops, a) == b_kr && resolve_move(ops, alt_b) == b_kr => {
            let ocols = lp.op_param_cols;
            let oc = op_col as usize;
            let icols = lp.int_param_cols;
            let ic = param_col as usize;
            for iter in 0..lp.count {
                let raw = lp.param_ops[iter * ocols + oc];
                if VarBinOpKind::from_u8(raw & 0x7F) != VarBinOpKind::MulI {
                    return None;
                }
                if (raw & 0x80) == 0 && lp.param_ints[iter * icols + ic] < 0 {
                    return None;
                }
            }
            MulKind::VarQuadOrParam { param_col, op_col }
        }
        FastIntOp::MulParam { a, col, .. } if resolve_move(ops, a) == b_kr => {
            if !ScalarSrc::Param(col).all_non_neg(lp) {
                return None;
            }
            MulKind::ParamOnly { param_col: col }
        }
        FastIntOp::Mul { a, b, .. }
            if resolve_move(ops, a) == b_kr && resolve_move(ops, b) == b_kr =>
        {
            MulKind::SquareOnly
        }
        _ => return None,
    };

    // Build per-round `(c_enc, k, is_xor, p_eff)` arrays and split into homogeneous segments!
    let n = lp.count;
    let mut c_encs = Vec::with_capacity(n);
    let mut ks = Vec::with_capacity(n);
    let mut is_xors = Vec::with_capacity(n);
    let mut ps = Vec::with_capacity(n);

    for iter in 0..n {
        let c_enc = match mul_kind {
            MulKind::VarQuadOrParam { param_col, op_col } => {
                let raw = lp.param_ops[iter * lp.op_param_cols + op_col as usize];
                if (raw & 0x80) != 0 {
                    u32::MAX
                } else {
                    lp.param_ints[iter * lp.int_param_cols + param_col as usize] as u32
                }
            }
            MulKind::ParamOnly { param_col } => {
                lp.param_ints[iter * lp.int_param_cols + param_col as usize] as u32
            }
            MulKind::SquareOnly => u32::MAX,
        };
        let k = k_src.get(lp, iter) as u32;
        let is_xor = outer_op.xor_mask(lp, iter) != 0;
        let p_eff = match *outer {
            OuterReduction::ConstBarrett { p, .. } => p,
            OuterReduction::VarBarrett { p_col, op_col, .. } => {
                let raw_m = lp.param_ints[iter * lp.int_param_cols + p_col as usize];
                let is_and = op_col.is_some_and(|oc| {
                    VarBinOpKind::from_u8(
                        lp.param_ops[iter * lp.op_param_cols + oc as usize] & 0x7F,
                    ) == VarBinOpKind::BitAnd
                });
                if is_and {
                    (raw_m as u32).wrapping_add(1)
                } else {
                    raw_m as u32
                }
            }
            OuterReduction::VarAndOnly { mask_col, .. } => {
                (lp.param_ints[iter * lp.int_param_cols + mask_col as usize] as u32).wrapping_add(1)
            }
        };
        if p_eff < 2 {
            return None;
        }
        c_encs.push(c_enc);
        ks.push(k);
        is_xors.push(is_xor);
        ps.push(p_eff);
    }

    const MIN_HOMOG_SEG: usize = 64;
    let mut segments: Vec<QuadMixSegment> = Vec::new();
    let mut var_buf: Vec<QuadMixVarRound> = Vec::new();
    let mut i = 0usize;

    while i < n {
        let p0 = ps[i];
        let mut j = i + 1;
        while j < n && ps[j] == p0 {
            j += 1;
        }
        let run_len = j - i;
        if run_len >= MIN_HOMOG_SEG || (i == 0 && j == n) {
            if !var_buf.is_empty() {
                segments.push(QuadMixSegment::VarBarrettAddXor {
                    rounds: std::mem::take(&mut var_buf),
                });
            }
            let any_xor = is_xors[i..j].iter().any(|&x| x);
            let mut rounds = Vec::with_capacity(run_len);
            for t in i..j {
                let k_enc = ks[t] | if is_xors[t] { 0x8000_0000 } else { 0 };
                rounds.push([c_encs[t], k_enc]);
            }
            if p0.is_power_of_two() {
                let mask = p0 - 1;
                if any_xor {
                    let rounds_u16 = (mask <= u32::from(u16::MAX))
                        .then(|| build_pow2_add_xor_u16_table(&rounds));
                    segments.push(QuadMixSegment::Pow2MaskAddXor {
                        mask,
                        rounds,
                        rounds_u16,
                    });
                } else {
                    segments.push(QuadMixSegment::Pow2MaskAddOnly { mask, rounds });
                }
            } else {
                let (p_eff, magic, shift) = unified_barrett_u32(p0)?;
                if any_xor {
                    segments.push(QuadMixSegment::ConstModAddXor {
                        p: p_eff,
                        magic,
                        shift,
                        rounds,
                    });
                } else {
                    // A final iteration with extra outputs executes separately.
                    // Keep the prefix-addressable table for that segment.
                    let full = j < n || lp.final_extras.is_empty();
                    let centered = (p_eff <= MAX_CENTERED_F32_MOD).then(|| {
                        // Amortize the coordinate conversions and bound table
                        // growth for composite moduli with many non-units.
                        if full
                            && let Some(blocks) = fold_squares(&rounds, p_eff, rounds.len() / 32)
                        {
                            CenteredPlan::Folded(blocks)
                        } else {
                            CenteredPlan::Direct(build_const_mod_add_f32_table(p_eff, &rounds))
                        }
                    });
                    segments.push(QuadMixSegment::ConstModAddOnly {
                        p: p_eff,
                        magic,
                        shift,
                        rounds,
                        centered,
                    });
                }
            }
        } else {
            for t in i..j {
                let (p_eff, magic, shift) = unified_barrett_u32(ps[t])?;
                let k_enc = ks[t] | if is_xors[t] { 0x8000_0000 } else { 0 };
                var_buf.push(QuadMixVarRound {
                    c_enc: c_encs[t],
                    k_enc,
                    p: p_eff,
                    magic,
                    shift,
                });
            }
        }
        i = j;
    }
    if !var_buf.is_empty() {
        segments.push(QuadMixSegment::VarBarrettAddXor { rounds: var_buf });
    }

    Some(FastIntPlan::Feistel2SegmentedQuadMix { a_slot, segments })
}

/// Maximum modulus `p` for exact centered `f32` modular reduction:
/// for `|x|, |y| <= p/2 + 1 <= 2049`, `|y * rhs + x + k| <= 4_202_498 < 2^23 < 2^24`,
/// so `rhs`, `a + k`, `s`, `q = round(s * inv_p)`, `q * p`, and the remainder are exact IEEE-754
/// `f32` integers (only `s * inv_p` rounds, by < 1.3e-4, keeping `|r| <= p/2 + 1`).
const MAX_CENTERED_F32_MOD: u32 = 4096;

#[inline]
fn center_mod_f32(v: u32, p: u32) -> f32 {
    let r = v % p;
    if r > p / 2 {
        (r as i32 - p as i32) as f32
    } else {
        r as f32
    }
}

/// For odd moduli, absorb linear rounds into adjacent squares by changing
/// coordinates. Each step becomes (x, y) -> (y, y² + c*x + k) mod p.
/// A block ends when the next change of coordinates would require division
/// by a non-unit. The two affine rows recover the actual VM state there.
#[derive(Debug, Clone, Default)]
pub(crate) struct SquareBlock {
    input_shift: i64,
    steps: Vec<[f32; 2]>,
    output: [[i64; 3]; 2],
}

fn inverse_mod(mut a: i64, mut p: i64) -> Option<i64> {
    let (mut x, mut y) = (1, 0);
    while p != 0 {
        let q = a / p;
        (a, p) = (p, a % p);
        (x, y) = (y, x - q * y);
    }
    (a == 1).then_some(x)
}

/// Compose the affine prefix of the remaining rounds over Z/pZ.
fn linear_prefix(rounds: &mut &[[u32; 2]], p: i64) -> [[i64; 3]; 2] {
    let mut a = [1, 0, 0];
    let mut b = [0, 1, 0];
    while let Some((&[c, k], rest)) = rounds.split_first() {
        if c == u32::MAX {
            break;
        }
        a[2] += i64::from(k);
        (a, b) = (b, std::array::from_fn(|i| (a[i] + i64::from(c) * b[i]) % p));
        *rounds = rest;
    }
    [a, b]
}

fn fold_squares(
    mut rounds: &[[u32; 2]],
    modulus: u32,
    max_blocks: usize,
) -> Option<Vec<SquareBlock>> {
    if !(3..=MAX_CENTERED_F32_MOD).contains(&modulus)
        || modulus.is_multiple_of(2)
        || rounds.len() < 2
        || max_blocks == 0
    {
        return None;
    }
    let p = i64::from(modulus);
    let mut blocks = Vec::new();
    if rounds[0][0] != u32::MAX {
        blocks.push(SquareBlock {
            output: linear_prefix(&mut rounds, p),
            ..Default::default()
        });
    }
    let mut block = SquareBlock::default();
    // At entry to a square: a = u*x + v*y + w, b = r*y + t, with r a unit.
    let (mut u, mut v, mut w, mut r, mut t) = (1, 0, 0, 1, 0);
    while let Some((&[_, k], rest)) = rounds.split_first() {
        if blocks.len() >= max_blocks {
            return None;
        }
        rounds = rest;
        // The square gives (b, z) where z = a + b² + k. The following
        // linear rounds give M*(b, z, 1). Choose h so the second row
        // depends only on z + h*b and a constant, if possible.
        let matrix @ [_, [m, n, _]] = linear_prefix(&mut rounds, p);
        let n_inv = inverse_mod(n, p);
        let h = n_inv.map_or(0, |inv| (m * inv).rem_euclid(p));
        let rr = r * r % p;
        let inv = inverse_mod(rr, p)?;
        // Complete the square:
        // (z + h*b)/r² = (y+d)² + u/r²*x + (w+k+t²+h*t)/r² - d².
        // Shift the preceding step's constant so its result is already y+d.
        let d = ((v + (2 * t + h) * r) * inv * ((p + 1) / 2)).rem_euclid(p);
        if let Some([_, prev_k]) = block.steps.last_mut() {
            *prev_k = center_mod_f32((*prev_k as i64 + d).rem_euclid(p) as u32, modulus);
        } else {
            block.input_shift = d;
        }
        let c = (u * inv).rem_euclid(p);
        let bias = ((w + i64::from(k) + t * (t + h)) * inv - d * d).rem_euclid(p);
        block.steps.push([
            center_mod_f32(c as u32, modulus),
            center_mod_f32(bias as u32, modulus),
        ]);
        // Express both rows in the new coordinates (y+d, (z+h*b)/r²).
        block.output = matrix.map(|[a, b, k]| {
            let f = (a - b * h).rem_euclid(p);
            [
                (f * r) % p,
                (b * rr) % p,
                (k + f * (t - r * d)).rem_euclid(p),
            ]
        });
        let [[a, b, c], [g, e, f]] = block.output;
        if n_inv.is_none() || rounds.is_empty() {
            blocks.push(std::mem::take(&mut block));
            (u, v, w, r, t) = (1, 0, 0, 1, 0);
        } else {
            debug_assert_eq!(g, 0);
            (u, v, w, r, t) = (a, b, c, e, f);
        }
    }
    Some(blocks)
}

// Only use mul_add with hardware FMA. Library calls can prevent vectorization.
#[inline(always)]
fn multiply_add(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(
        target_feature = "fma",
        all(target_arch = "aarch64", target_feature = "neon")
    )) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

// For p <= 4096, assume |x|, |y| <= p/2 + 2. Then |s| <=
// (p/2+2)² + (p/2+2)*p/2 + p/2 < 2^24, and |s/p| <= 2052.
// Reciprocal and product each have relative error <= 2^-24, so their
// combined absolute quotient error is < 0.00025. Rounding to an integer
// gives |s - q*p| <= (0.5 + 0.00025)*p <= p/2 + 2, closing the induction.
// All integer intermediates (including q*p) fit exactly in f32.
#[inline(always)]
fn advance_square<const N: usize>(
    x: &mut [f32; N],
    y: &[f32; N],
    neg_p: f32,
    inv: f32,
    [c, k]: [f32; 2],
) {
    for l in 0..N {
        let s = multiply_add(y[l], y[l], multiply_add(x[l], c, k));
        let q = (s * inv).round_ties_even();
        x[l] = multiply_add(q, neg_p, s);
    }
}

#[inline(never)]
fn exec_squares<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    p: u32,
    blocks: &[SquareBlock],
) {
    let neg_p = -(p as f32);
    let inv = 1.0 / p as f32;
    for block in blocks {
        let mut x = a.map(|v| center_mod_f32(v, p));
        let mut y = b.map(|v| center_mod_f32(v % p + block.input_shift as u32, p));
        let (pairs, tail) = block.steps.as_chunks::<2>();
        for &[first, second] in pairs {
            advance_square(&mut x, &y, neg_p, inv, first);
            advance_square(&mut y, &x, neg_p, inv, second);
        }
        if let [last] = tail {
            advance_square(&mut x, &y, neg_p, inv, *last);
            std::mem::swap(&mut x, &mut y);
        }
        for l in 0..N {
            [a[l], b[l]] = block.output.map(|[u, v, w]| {
                (u * x[l] as i64 + v * y[l] as i64 + w).rem_euclid(i64::from(p)) as u32
            });
        }
    }
}

fn build_const_mod_add_f32_table(p: u32, rounds: &[[u32; 2]]) -> Vec<[f32; 3]> {
    rounds
        .iter()
        .map(|&[c_enc, k]| {
            if (c_enc as i32) < 0 {
                [1.0f32, 0.0f32, center_mod_f32(k, p)]
            } else {
                [0.0f32, center_mod_f32(c_enc, p), center_mod_f32(k, p)]
            }
        })
        .collect()
}

fn build_pow2_add_xor_u16_table(rounds: &[[u32; 2]]) -> Vec<[u16; 4]> {
    rounds
        .iter()
        .map(|&[c_enc, k_enc]| {
            let sq_mask = if (c_enc as i32) < 0 { u16::MAX } else { 0 };
            let coeff = if sq_mask != 0 { 0 } else { c_enc as u16 };
            let xor_mask = if (k_enc as i32) < 0 { u16::MAX } else { 0 };
            [sq_mask, coeff, k_enc as u16, xor_mask]
        })
        .collect()
}

#[inline(always)]
fn advance_const_mod_add_f32<const N: usize>(
    a: &mut [f32; N],
    b: &[f32; N],
    neg_p: f32,
    inv_p: f32,
    [sq_f, c_f, k_f]: [f32; 3],
) {
    for l in 0..N {
        let bl = b[l];
        let rhs = bl * sq_f + c_f;
        let s = bl * rhs + (a[l] + k_f);
        let q = (s * inv_p).round_ties_even();
        a[l] = s + q * neg_p;
    }
}

/// Branchless, zero-store centered `f32` modular reduction for `2 <= p <= 4096` and `rounds.len() >= 2`.
#[inline(never)]
fn exec_quad_mix_const_mod_add_f32_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    p: u32,
    rounds: &[[f32; 3]],
) {
    // Tile to 32 lanes (8 NEON f32x4 vectors per state array) to hide FMA/FRINTN
    // pipeline latency without exhausting vector registers.
    if N > 32 && N.is_multiple_of(32) {
        for (x, y) in a
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(b.as_chunks_mut::<32>().0)
        {
            exec_quad_mix_const_mod_add_f32_n(x, y, p, rounds);
        }
        return;
    }
    let mut x = a.map(|v| center_mod_f32(v, p));
    let mut y = b.map(|v| center_mod_f32(v, p));
    let neg_p = -(p as f32);
    let inv_p = (1.0f64 / f64::from(p)) as f32;
    let (pairs, tail) = rounds.as_chunks::<2>();
    for &[first, second] in pairs {
        advance_const_mod_add_f32(&mut x, &y, neg_p, inv_p, first);
        advance_const_mod_add_f32(&mut y, &x, neg_p, inv_p, second);
    }
    let pi = p as i32;
    if let [last] = tail {
        advance_const_mod_add_f32(&mut x, &y, neg_p, inv_p, *last);
        for l in 0..N {
            a[l] = (y[l] as i32).rem_euclid(pi) as u32;
            b[l] = (x[l] as i32).rem_euclid(pi) as u32;
        }
    } else {
        for l in 0..N {
            a[l] = (x[l] as i32).rem_euclid(pi) as u32;
            b[l] = (y[l] as i32).rem_euclid(pi) as u32;
        }
    }
}

#[inline(always)]
fn advance_const_mod_add_u32<const N: usize>(
    a: &mut [u32; N],
    b: &[u32; N],
    p: u32,
    magic: u32,
    shift: u32,
    [c, k]: [u32; 2],
) {
    let square = ((c as i32) >> 31) as u32;
    let coefficient = c & !square;
    for l in 0..N {
        let rhs = (b[l] & square) | coefficient;
        let s = b[l].wrapping_mul(rhs).wrapping_add(k).wrapping_add(a[l]);
        a[l] = barrett_rem_u32_fast(s, p, magic, shift);
    }
}

#[inline(never)]
fn exec_quad_mix_const_mod_add_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    p: u32,
    magic: u32,
    shift: u32,
    rounds: &[[u32; 2]],
) {
    // A wide batch needs two sets of state registers plus temporaries
    // for the widening products. Tile it to avoid spilling every round.
    if N > 32 && N.is_multiple_of(32) {
        for (x, y) in a
            .as_chunks_mut::<32>()
            .0
            .iter_mut()
            .zip(b.as_chunks_mut::<32>().0)
        {
            exec_quad_mix_const_mod_add_n(x, y, p, magic, shift, rounds);
        }
        return;
    }
    let mut x = *a;
    let mut y = *b;
    let (pairs, tail) = rounds.as_chunks::<2>();
    for &[first, second] in pairs {
        advance_const_mod_add_u32(&mut x, &y, p, magic, shift, first);
        advance_const_mod_add_u32(&mut y, &x, p, magic, shift, second);
    }
    if let [last] = tail {
        advance_const_mod_add_u32(&mut x, &y, p, magic, shift, *last);
        std::mem::swap(&mut x, &mut y);
    }
    *a = x;
    *b = y;
}

#[inline(never)]
fn exec_quad_mix_pow2_add_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    mask: u32,
    rounds: &[[u32; 2]],
) {
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let [c0, k0] = pair[0];
        let [c1, k1] = pair[1];
        let qm0 = ((c0 as i32) >> 31) as u32;
        let cv0 = c0 & !qm0;
        let qm1 = ((c1 as i32) >> 31) as u32;
        let cv1 = c1 & !qm1;
        for l in 0..N {
            let rhs0 = (b[l] & qm0) | cv0;
            let a_new = b[l].wrapping_mul(rhs0).wrapping_add(k0).wrapping_add(a[l]) & mask;
            let rhs1 = (a_new & qm1) | cv1;
            b[l] = a_new.wrapping_mul(rhs1).wrapping_add(k1).wrapping_add(b[l]) & mask;
            a[l] = a_new;
        }
    }
    if let Some(&[c, k]) = chunks.remainder().first() {
        let qm = ((c as i32) >> 31) as u32;
        let cv = c & !qm;
        for l in 0..N {
            let rhs = (b[l] & qm) | cv;
            let next = b[l].wrapping_mul(rhs).wrapping_add(k).wrapping_add(a[l]) & mask;
            a[l] = b[l];
            b[l] = next;
        }
    }
}

#[inline(always)]
fn advance_pow2_add_xor_u16<const N: usize>(
    a: &mut [u16; N],
    b: &[u16; N],
    [sq_mask, coeff, k, xor_mask]: [u16; 4],
) {
    let not_xor = !xor_mask;
    for l in 0..N {
        // Express a bit select directly so LLVM can emit NEON BSL.
        let rhs = coeff ^ ((b[l] ^ coeff) & sq_mask);
        let t = b[l].wrapping_mul(rhs).wrapping_add(k);
        a[l] = t.wrapping_add(a[l] & not_xor) ^ (a[l] & xor_mask);
    }
}

/// Precomputed `u16` execution for `mask <= u16::MAX` and `rounds.len() >= 2`.
#[inline(never)]
fn exec_quad_mix_pow2_add_xor_u16_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    mask: u32,
    rounds: &[[u16; 4]],
) {
    let mut x = a.map(|v| v as u16);
    let mut y = b.map(|v| v as u16);
    let (pairs, tail) = rounds.as_chunks::<2>();
    for &[first, second] in pairs {
        // A single dispatch per pair removes both add/xor masks from
        // each lane. Keep the branchless kernel for narrow batches.
        if N >= 64 {
            let pair = |x: &mut [u16; N], y: &mut [u16; N], m1, m2| {
                advance_pow2_add_xor_u16(x, y, [first[0], first[1], first[2], m1]);
                advance_pow2_add_xor_u16(y, x, [second[0], second[1], second[2], m2]);
            };
            match ((first[3] & 1) << 1) | (second[3] & 1) {
                0 => pair(&mut x, &mut y, 0, 0),
                1 => pair(&mut x, &mut y, 0, u16::MAX),
                2 => pair(&mut x, &mut y, u16::MAX, 0),
                _ => pair(&mut x, &mut y, u16::MAX, u16::MAX),
            }
        } else {
            advance_pow2_add_xor_u16(&mut x, &y, first);
            advance_pow2_add_xor_u16(&mut y, &x, second);
        }
    }
    if let [last] = tail {
        advance_pow2_add_xor_u16(&mut x, &y, *last);
        for l in 0..N {
            a[l] = u32::from(y[l]) & mask;
            b[l] = u32::from(x[l]) & mask;
        }
    } else {
        for l in 0..N {
            a[l] = u32::from(x[l]) & mask;
            b[l] = u32::from(y[l]) & mask;
        }
    }
}

#[inline(never)]
fn exec_quad_mix_pow2_add_xor_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    mask: u32,
    rounds: &[[u32; 2]],
) {
    // Addition, multiplication and XOR commute with truncation to the low
    // bits. Two rounds replace both input words, so no high input bit can
    // survive. Keep the full-width path for a single round (a' = b).
    if mask <= u32::from(u16::MAX) && rounds.len() >= 2 {
        let mut x = a.map(|v| v as u16);
        let mut y = b.map(|v| v as u16);
        let (pairs, tail) = rounds.as_chunks::<2>();
        for &[first, second] in pairs {
            let sq0 = ((first[0] as i32) >> 31) as u16;
            let r0 = [
                sq0,
                first[0] as u16 & !sq0,
                first[1] as u16,
                ((first[1] as i32) >> 31) as u16,
            ];
            let sq1 = ((second[0] as i32) >> 31) as u16;
            let r1 = [
                sq1,
                second[0] as u16 & !sq1,
                second[1] as u16,
                ((second[1] as i32) >> 31) as u16,
            ];
            advance_pow2_add_xor_u16(&mut x, &y, r0);
            advance_pow2_add_xor_u16(&mut y, &x, r1);
        }
        if let [last] = tail {
            let sq = ((last[0] as i32) >> 31) as u16;
            let r = [
                sq,
                last[0] as u16 & !sq,
                last[1] as u16,
                ((last[1] as i32) >> 31) as u16,
            ];
            advance_pow2_add_xor_u16(&mut x, &y, r);
            std::mem::swap(&mut x, &mut y);
        }
        // Intermediate masks may be deferred for the same reason.
        for l in 0..N {
            a[l] = u32::from(x[l]) & mask;
            b[l] = u32::from(y[l]) & mask;
        }
        return;
    }
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let [c0, ke0] = pair[0];
        let [c1, ke1] = pair[1];
        let qm0 = ((c0 as i32) >> 31) as u32;
        let cv0 = c0 & !qm0;
        let xm0 = ((ke0 as i32) >> 31) as u32;
        let nxm0 = !xm0;
        let k0 = ke0 & 0x7FFF_FFFF;

        let qm1 = ((c1 as i32) >> 31) as u32;
        let cv1 = c1 & !qm1;
        let xm1 = ((ke1 as i32) >> 31) as u32;
        let nxm1 = !xm1;
        let k1 = ke1 & 0x7FFF_FFFF;

        for l in 0..N {
            let rhs0 = (b[l] & qm0) | cv0;
            let t0 = b[l].wrapping_mul(rhs0).wrapping_add(k0);
            let add0 = t0.wrapping_add(a[l]);
            let xor0 = t0 ^ a[l];
            let a_new = ((add0 & nxm0) | (xor0 & xm0)) & mask;

            let rhs1 = (a_new & qm1) | cv1;
            let t1 = a_new.wrapping_mul(rhs1).wrapping_add(k1);
            let add1 = t1.wrapping_add(b[l]);
            let xor1 = t1 ^ b[l];
            b[l] = ((add1 & nxm1) | (xor1 & xm1)) & mask;
            a[l] = a_new;
        }
    }
    if let Some(&[c, ke]) = chunks.remainder().first() {
        let qm = ((c as i32) >> 31) as u32;
        let cv = c & !qm;
        let xm = ((ke as i32) >> 31) as u32;
        let nxm = !xm;
        let k = ke & 0x7FFF_FFFF;
        for l in 0..N {
            let rhs = (b[l] & qm) | cv;
            let t = b[l].wrapping_mul(rhs).wrapping_add(k);
            let next = ((t.wrapping_add(a[l]) & nxm) | ((t ^ a[l]) & xm)) & mask;
            a[l] = b[l];
            b[l] = next;
        }
    }
}

#[inline(never)]
fn exec_quad_mix_const_mod_add_xor_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    p: u32,
    magic: u32,
    shift: u32,
    rounds: &[[u32; 2]],
) {
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let [c0, ke0] = pair[0];
        let [c1, ke1] = pair[1];
        let qm0 = ((c0 as i32) >> 31) as u32;
        let cv0 = c0 & !qm0;
        let xm0 = ((ke0 as i32) >> 31) as u32;
        let nxm0 = !xm0;
        let k0 = ke0 & 0x7FFF_FFFF;

        let qm1 = ((c1 as i32) >> 31) as u32;
        let cv1 = c1 & !qm1;
        let xm1 = ((ke1 as i32) >> 31) as u32;
        let nxm1 = !xm1;
        let k1 = ke1 & 0x7FFF_FFFF;

        for l in 0..N {
            let rhs0 = (b[l] & qm0) | cv0;
            let t0 = b[l].wrapping_mul(rhs0).wrapping_add(k0);
            let s0 = (t0.wrapping_add(a[l]) & nxm0) | ((t0 ^ a[l]) & xm0);
            let a_new = barrett_rem_u32_fast(s0, p, magic, shift);

            let rhs1 = (a_new & qm1) | cv1;
            let t1 = a_new.wrapping_mul(rhs1).wrapping_add(k1);
            let s1 = (t1.wrapping_add(b[l]) & nxm1) | ((t1 ^ b[l]) & xm1);
            b[l] = barrett_rem_u32_fast(s1, p, magic, shift);
            a[l] = a_new;
        }
    }
    if let Some(&[c, ke]) = chunks.remainder().first() {
        let qm = ((c as i32) >> 31) as u32;
        let cv = c & !qm;
        let xm = ((ke as i32) >> 31) as u32;
        let nxm = !xm;
        let k = ke & 0x7FFF_FFFF;
        for l in 0..N {
            let rhs = (b[l] & qm) | cv;
            let t = b[l].wrapping_mul(rhs).wrapping_add(k);
            let s = (t.wrapping_add(a[l]) & nxm) | ((t ^ a[l]) & xm);
            let next = barrett_rem_u32_fast(s, p, magic, shift);
            a[l] = b[l];
            b[l] = next;
        }
    }
}

#[inline(never)]
fn exec_quad_mix_var_barrett_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    rounds: &[QuadMixVarRound],
) {
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let r0 = pair[0];
        let r1 = pair[1];
        let qm0 = ((r0.c_enc as i32) >> 31) as u32;
        let cv0 = r0.c_enc & !qm0;
        let xm0 = ((r0.k_enc as i32) >> 31) as u32;
        let nxm0 = !xm0;
        let k0 = r0.k_enc & 0x7FFF_FFFF;

        let qm1 = ((r1.c_enc as i32) >> 31) as u32;
        let cv1 = r1.c_enc & !qm1;
        let xm1 = ((r1.k_enc as i32) >> 31) as u32;
        let nxm1 = !xm1;
        let k1 = r1.k_enc & 0x7FFF_FFFF;

        for l in 0..N {
            let rhs0 = (b[l] & qm0) | cv0;
            let t0 = b[l].wrapping_mul(rhs0).wrapping_add(k0);
            let s0 = (t0.wrapping_add(a[l]) & nxm0) | ((t0 ^ a[l]) & xm0);
            let a_new = barrett_rem_u32_fast(s0, r0.p, r0.magic, r0.shift);

            let rhs1 = (a_new & qm1) | cv1;
            let t1 = a_new.wrapping_mul(rhs1).wrapping_add(k1);
            let s1 = (t1.wrapping_add(b[l]) & nxm1) | ((t1 ^ b[l]) & xm1);
            b[l] = barrett_rem_u32_fast(s1, r1.p, r1.magic, r1.shift);
            a[l] = a_new;
        }
    }
    if let Some(r) = chunks.remainder().first() {
        let qm = ((r.c_enc as i32) >> 31) as u32;
        let cv = r.c_enc & !qm;
        let xm = ((r.k_enc as i32) >> 31) as u32;
        let nxm = !xm;
        let k = r.k_enc & 0x7FFF_FFFF;
        for l in 0..N {
            let rhs = (b[l] & qm) | cv;
            let t = b[l].wrapping_mul(rhs).wrapping_add(k);
            let s = (t.wrapping_add(a[l]) & nxm) | ((t ^ a[l]) & xm);
            let next = barrett_rem_u32_fast(s, r.p, r.magic, r.shift);
            a[l] = b[l];
            b[l] = next;
        }
    }
}

#[inline(never)]
fn exec_sq_add_mod_const_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    p: u32,
    magic: u32,
    shift: u32,
    ks: &[u32],
) {
    let mut chunks = ks.chunks_exact(2);
    for pair in &mut chunks {
        let k0 = pair[0];
        let k1 = pair[1];
        for l in 0..N {
            let t0 = b[l].wrapping_mul(b[l]).wrapping_add(a[l]).wrapping_add(k0);
            let a_new = barrett_rem_u32_fast(t0, p, magic, shift);
            let t1 = a_new
                .wrapping_mul(a_new)
                .wrapping_add(b[l])
                .wrapping_add(k1);
            b[l] = barrett_rem_u32_fast(t1, p, magic, shift);
            a[l] = a_new;
        }
    }
    if let Some(&k_last) = chunks.remainder().first() {
        for l in 0..N {
            let t = b[l]
                .wrapping_mul(b[l])
                .wrapping_add(a[l])
                .wrapping_add(k_last);
            let next = barrett_rem_u32_fast(t, p, magic, shift);
            a[l] = b[l];
            b[l] = next;
        }
    }
}

#[inline(never)]
fn exec_rot2_sq_mod_const_n<const N: usize>(
    raw: &mut [u32; N],
    prev_y: &mut [u32; N],
    p: u32,
    magic: u32,
    shift: u32,
    pairs: &[[u32; 2]],
) {
    for &[k0, k1] in pairs {
        for l in 0..N {
            let x0 = raw[l].wrapping_add(k0);
            let y0 = barrett_rem_u32_fast(x0, p, magic, shift);
            let x1 = y0.wrapping_mul(y0).wrapping_add(prev_y[l]).wrapping_add(k1);
            let y1 = barrett_rem_u32_fast(x1, p, magic, shift);
            raw[l] = y1.wrapping_mul(y1).wrapping_add(y0);
            prev_y[l] = y1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_rot_mix_const_n<const N: usize>(
    raw: &mut [u32; N],
    prev_y: &mut [u32; N],
    unary: UnaryMixOp,
    order: CombineOrder,
    op1_mode: u8,
    op2_mode: u8,
    p: u32,
    magic: u32,
    shift: u32,
    rounds: &[MixConstModRound],
) {
    match (op1_mode, op2_mode) {
        (0, 0) => {
            exec_rot_mix_const_gen_n::<N, 0, 0>(raw, prev_y, unary, order, p, magic, shift, rounds)
        }
        (1, 1) => {
            exec_rot_mix_const_gen_n::<N, 1, 1>(raw, prev_y, unary, order, p, magic, shift, rounds)
        }
        _ => {
            exec_rot_mix_const_gen_n::<N, 2, 2>(raw, prev_y, unary, order, p, magic, shift, rounds)
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_rot_mix_const_gen_n<const N: usize, const OP1: u8, const OP2: u8>(
    raw: &mut [u32; N],
    prev_y: &mut [u32; N],
    unary: UnaryMixOp,
    order: CombineOrder,
    p: u32,
    magic: u32,
    shift: u32,
    rounds: &[MixConstModRound],
) {
    for r in rounds {
        let (k, m1, m2) = (r.k, r.op1_xor_mask, r.op2_xor_mask);
        for l in 0..N {
            let y = barrett_rem_u32_fast(raw[l], p, magic, shift);
            let fb = eval_unary_u32(unary, y);
            raw[l] = combine_u32::<OP1, OP2>(order, fb, prev_y[l], k, m1, m2);
            prev_y[l] = y;
        }
    }
}

fn dispatch_rot_mix_barrett_n<const N: usize>(
    raw: &mut [u32; N],
    prev_y: &mut [u32; N],
    unary: UnaryMixOp,
    order: CombineOrder,
    op1_mode: u8,
    op2_mode: u8,
    rounds: &[MixBarrettRound],
) {
    if let UnaryMixOp::ShiftXorShift {
        s1,
        s2,
        mask1: u32::MAX,
    } = unary
        && order == CombineOrder::FbAK
        && s1 > 0
        && s2 < 0
    {
        exec_rot_mix_barrett_sxs_n(raw, prev_y, s1 as u32, (-s2) as u32, rounds);
        return;
    }
    match (op1_mode, op2_mode) {
        (0, 0) => exec_rot_mix_barrett_gen_n::<N, 0, 0>(raw, prev_y, unary, order, rounds),
        (1, 1) => exec_rot_mix_barrett_gen_n::<N, 1, 1>(raw, prev_y, unary, order, rounds),
        _ => exec_rot_mix_barrett_gen_n::<N, 2, 2>(raw, prev_y, unary, order, rounds),
    }
}

#[inline(never)]
fn exec_rot_mix_barrett_sxs_n<const N: usize>(
    raw: &mut [u32; N],
    prev_y: &mut [u32; N],
    s1: u32,
    s2: u32,
    rounds: &[MixBarrettRound],
) {
    for r in rounds {
        let p = r.p;
        let magic = r.magic;
        let shift = r.shift;
        let k = r.k;
        let m1 = r.op1_xor_mask;
        let m2 = r.op2_xor_mask;
        for l in 0..N {
            let y = barrett_rem_u32_fast(raw[l], p, magic, shift);
            let fb = (y << s1) ^ (y >> s2);
            let t1_a = fb.wrapping_add(prev_y[l]);
            let t1_x = fb ^ prev_y[l];
            let t1 = t1_a ^ ((t1_a ^ t1_x) & m1);
            let t2_a = t1.wrapping_add(k);
            let t2_x = t1 ^ k;
            raw[l] = t2_a ^ ((t2_a ^ t2_x) & m2);
            prev_y[l] = y;
        }
    }
}

#[inline(never)]
fn exec_rot_mix_barrett_gen_n<const N: usize, const OP1: u8, const OP2: u8>(
    raw: &mut [u32; N],
    prev_y: &mut [u32; N],
    unary: UnaryMixOp,
    order: CombineOrder,
    rounds: &[MixBarrettRound],
) {
    for r in rounds {
        let (p, magic, shift, k, m1, m2) =
            (r.p, r.magic, r.shift, r.k, r.op1_xor_mask, r.op2_xor_mask);
        for l in 0..N {
            let y = barrett_rem_u32_fast(raw[l], p, magic, shift);
            let fb = eval_unary_u32(unary, y);
            raw[l] = combine_u32::<OP1, OP2>(order, fb, prev_y[l], k, m1, m2);
            prev_y[l] = y;
        }
    }
}

#[inline(never)]
fn exec_poly_const_n<const N: usize, const HAS_C2: bool, const HAS_C1: bool>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    p: u32,
    magic: u32,
    shift: u32,
    rounds: &[PolyRound],
) {
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let r0 = pair[0];
        let r1 = pair[1];
        for l in 0..N {
            let mut t0 = a[l].wrapping_add(r0.k);
            if HAS_C2 {
                t0 = t0.wrapping_add(b[l].wrapping_mul(b[l]).wrapping_mul(r0.c2));
            }
            if HAS_C1 {
                t0 = t0.wrapping_add(b[l].wrapping_mul(r0.c1));
            }
            let a_new = barrett_rem_u32_fast(t0, p, magic, shift);
            let mut t1 = b[l].wrapping_add(r1.k);
            if HAS_C2 {
                t1 = t1.wrapping_add(a_new.wrapping_mul(a_new).wrapping_mul(r1.c2));
            }
            if HAS_C1 {
                t1 = t1.wrapping_add(a_new.wrapping_mul(r1.c1));
            }
            b[l] = barrett_rem_u32_fast(t1, p, magic, shift);
            a[l] = a_new;
        }
    }
    if let Some(&rl) = chunks.remainder().first() {
        for l in 0..N {
            let mut t = a[l].wrapping_add(rl.k);
            if HAS_C2 {
                t = t.wrapping_add(b[l].wrapping_mul(b[l]).wrapping_mul(rl.c2));
            }
            if HAS_C1 {
                t = t.wrapping_add(b[l].wrapping_mul(rl.c1));
            }
            let next = barrett_rem_u32_fast(t, p, magic, shift);
            a[l] = b[l];
            b[l] = next;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_mix_const_mod_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    unary: UnaryMixOp,
    order: CombineOrder,
    op1_mode: u8,
    op2_mode: u8,
    p: u32,
    magic: u32,
    shift: u32,
    rounds: &[MixConstModRound],
) {
    if let UnaryMixOp::ShiftXorShift {
        s1,
        s2,
        mask1: u32::MAX,
    } = unary
        && order == CombineOrder::FbAK
        && s1 > 0
        && s2 < 0
    {
        exec_mix_const_sxs_n(a, b, s1 as u32, (-s2) as u32, p, magic, shift, rounds);
        return;
    }
    match (op1_mode, op2_mode) {
        (0, 0) => exec_mix_const_gen_n::<N, 0, 0>(a, b, unary, order, p, magic, shift, rounds),
        (1, 1) => exec_mix_const_gen_n::<N, 1, 1>(a, b, unary, order, p, magic, shift, rounds),
        _ => exec_mix_const_gen_n::<N, 2, 2>(a, b, unary, order, p, magic, shift, rounds),
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_mix_const_sxs_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    s1: u32,
    s2: u32,
    p: u32,
    magic: u32,
    shift: u32,
    rounds: &[MixConstModRound],
) {
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let r0 = pair[0];
        let r1 = pair[1];
        for l in 0..N {
            let fb0 = (b[l] << s1) ^ (b[l] >> s2);
            let t1_a = fb0.wrapping_add(a[l]);
            let t1_x = fb0 ^ a[l];
            let t1 = t1_a ^ ((t1_a ^ t1_x) & r0.op1_xor_mask);
            let t2_a = t1.wrapping_add(r0.k);
            let t2_x = t1 ^ r0.k;
            let t2 = t2_a ^ ((t2_a ^ t2_x) & r0.op2_xor_mask);
            let a_new = barrett_rem_u32_fast(t2, p, magic, shift);

            let fb1 = (a_new << s1) ^ (a_new >> s2);
            let u1_a = fb1.wrapping_add(b[l]);
            let u1_x = fb1 ^ b[l];
            let u1 = u1_a ^ ((u1_a ^ u1_x) & r1.op1_xor_mask);
            let u2_a = u1.wrapping_add(r1.k);
            let u2_x = u1 ^ r1.k;
            let u2 = u2_a ^ ((u2_a ^ u2_x) & r1.op2_xor_mask);
            b[l] = barrett_rem_u32_fast(u2, p, magic, shift);
            a[l] = a_new;
        }
    }
    if let Some(&rl) = chunks.remainder().first() {
        for l in 0..N {
            let fb = (b[l] << s1) ^ (b[l] >> s2);
            let t1_a = fb.wrapping_add(a[l]);
            let t1_x = fb ^ a[l];
            let t1 = t1_a ^ ((t1_a ^ t1_x) & rl.op1_xor_mask);
            let t2_a = t1.wrapping_add(rl.k);
            let t2_x = t1 ^ rl.k;
            let t2 = t2_a ^ ((t2_a ^ t2_x) & rl.op2_xor_mask);
            let next = barrett_rem_u32_fast(t2, p, magic, shift);
            a[l] = b[l];
            b[l] = next;
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn exec_mix_const_gen_n<const N: usize, const OP1: u8, const OP2: u8>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    unary: UnaryMixOp,
    order: CombineOrder,
    p: u32,
    magic: u32,
    shift: u32,
    rounds: &[MixConstModRound],
) {
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let r0 = pair[0];
        let r1 = pair[1];
        for l in 0..N {
            let fb0 = eval_unary_u32(unary, b[l]);
            let t0 =
                combine_u32::<OP1, OP2>(order, fb0, a[l], r0.k, r0.op1_xor_mask, r0.op2_xor_mask);
            let a_new = barrett_rem_u32_fast(t0, p, magic, shift);
            let fb1 = eval_unary_u32(unary, a_new);
            let t1 =
                combine_u32::<OP1, OP2>(order, fb1, b[l], r1.k, r1.op1_xor_mask, r1.op2_xor_mask);
            b[l] = barrett_rem_u32_fast(t1, p, magic, shift);
            a[l] = a_new;
        }
    }
    if let Some(&rl) = chunks.remainder().first() {
        for l in 0..N {
            let fb = eval_unary_u32(unary, b[l]);
            let t =
                combine_u32::<OP1, OP2>(order, fb, a[l], rl.k, rl.op1_xor_mask, rl.op2_xor_mask);
            let next = barrett_rem_u32_fast(t, p, magic, shift);
            a[l] = b[l];
            b[l] = next;
        }
    }
}

fn dispatch_mix_barrett_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    unary: UnaryMixOp,
    order: CombineOrder,
    op1_mode: u8,
    op2_mode: u8,
    rounds: &[MixBarrettRound],
) {
    if let UnaryMixOp::ShiftXorShift {
        s1,
        s2,
        mask1: u32::MAX,
    } = unary
        && order == CombineOrder::FbAK
        && s1 > 0
        && s2 < 0
    {
        exec_mix_barrett_sxs_n(a, b, s1 as u32, (-s2) as u32, rounds);
        return;
    }
    if unary == UnaryMixOp::Square && order == CombineOrder::FbAK {
        exec_mix_barrett_sq_n(a, b, rounds);
        return;
    }
    match (op1_mode, op2_mode) {
        (0, 0) => exec_mix_barrett_gen_n::<N, 0, 0>(a, b, unary, order, rounds),
        (1, 1) => exec_mix_barrett_gen_n::<N, 1, 1>(a, b, unary, order, rounds),
        _ => exec_mix_barrett_gen_n::<N, 2, 2>(a, b, unary, order, rounds),
    }
}

#[inline(never)]
fn exec_mix_barrett_sxs_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    s1: u32,
    s2: u32,
    rounds: &[MixBarrettRound],
) {
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let r0 = pair[0];
        let r1 = pair[1];
        for l in 0..N {
            let fb0 = (b[l] << s1) ^ (b[l] >> s2);
            let t1_a = fb0.wrapping_add(a[l]);
            let t1_x = fb0 ^ a[l];
            let t1 = t1_a ^ ((t1_a ^ t1_x) & r0.op1_xor_mask);
            let t2_a = t1.wrapping_add(r0.k);
            let t2_x = t1 ^ r0.k;
            let t2 = t2_a ^ ((t2_a ^ t2_x) & r0.op2_xor_mask);
            let a_new = barrett_rem_u32_fast(t2, r0.p, r0.magic, r0.shift);

            let fb1 = (a_new << s1) ^ (a_new >> s2);
            let u1_a = fb1.wrapping_add(b[l]);
            let u1_x = fb1 ^ b[l];
            let u1 = u1_a ^ ((u1_a ^ u1_x) & r1.op1_xor_mask);
            let u2_a = u1.wrapping_add(r1.k);
            let u2_x = u1 ^ r1.k;
            let u2 = u2_a ^ ((u2_a ^ u2_x) & r1.op2_xor_mask);
            b[l] = barrett_rem_u32_fast(u2, r1.p, r1.magic, r1.shift);
            a[l] = a_new;
        }
    }
    if let Some(&rl) = chunks.remainder().first() {
        for l in 0..N {
            let fb = (b[l] << s1) ^ (b[l] >> s2);
            let t1_a = fb.wrapping_add(a[l]);
            let t1_x = fb ^ a[l];
            let t1 = t1_a ^ ((t1_a ^ t1_x) & rl.op1_xor_mask);
            let t2_a = t1.wrapping_add(rl.k);
            let t2_x = t1 ^ rl.k;
            let t2 = t2_a ^ ((t2_a ^ t2_x) & rl.op2_xor_mask);
            let next = barrett_rem_u32_fast(t2, rl.p, rl.magic, rl.shift);
            a[l] = b[l];
            b[l] = next;
        }
    }
}

#[inline(never)]
fn exec_mix_barrett_sq_n<const N: usize>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    rounds: &[MixBarrettRound],
) {
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let r0 = pair[0];
        let r1 = pair[1];
        for l in 0..N {
            let fb0 = b[l].wrapping_mul(b[l]);
            let t1_a = fb0.wrapping_add(a[l]);
            let t1_x = fb0 ^ a[l];
            let t1 = t1_a ^ ((t1_a ^ t1_x) & r0.op1_xor_mask);
            let t2_a = t1.wrapping_add(r0.k);
            let t2_x = t1 ^ r0.k;
            let t2 = t2_a ^ ((t2_a ^ t2_x) & r0.op2_xor_mask);
            let a_new = barrett_rem_u32_fast(t2, r0.p, r0.magic, r0.shift);

            let fb1 = a_new.wrapping_mul(a_new);
            let u1_a = fb1.wrapping_add(b[l]);
            let u1_x = fb1 ^ b[l];
            let u1 = u1_a ^ ((u1_a ^ u1_x) & r1.op1_xor_mask);
            let u2_a = u1.wrapping_add(r1.k);
            let u2_x = u1 ^ r1.k;
            let u2 = u2_a ^ ((u2_a ^ u2_x) & r1.op2_xor_mask);
            b[l] = barrett_rem_u32_fast(u2, r1.p, r1.magic, r1.shift);
            a[l] = a_new;
        }
    }
    if let Some(&rl) = chunks.remainder().first() {
        for l in 0..N {
            let fb = b[l].wrapping_mul(b[l]);
            let t1_a = fb.wrapping_add(a[l]);
            let t1_x = fb ^ a[l];
            let t1 = t1_a ^ ((t1_a ^ t1_x) & rl.op1_xor_mask);
            let t2_a = t1.wrapping_add(rl.k);
            let t2_x = t1 ^ rl.k;
            let t2 = t2_a ^ ((t2_a ^ t2_x) & rl.op2_xor_mask);
            let next = barrett_rem_u32_fast(t2, rl.p, rl.magic, rl.shift);
            a[l] = b[l];
            b[l] = next;
        }
    }
}

#[inline(never)]
fn exec_mix_barrett_gen_n<const N: usize, const OP1: u8, const OP2: u8>(
    a: &mut [u32; N],
    b: &mut [u32; N],
    unary: UnaryMixOp,
    order: CombineOrder,
    rounds: &[MixBarrettRound],
) {
    let mut chunks = rounds.chunks_exact(2);
    for pair in &mut chunks {
        let r0 = pair[0];
        let r1 = pair[1];
        for l in 0..N {
            let fb0 = eval_unary_u32(unary, b[l]);
            let t0 =
                combine_u32::<OP1, OP2>(order, fb0, a[l], r0.k, r0.op1_xor_mask, r0.op2_xor_mask);
            let a_new = barrett_rem_u32_fast(t0, r0.p, r0.magic, r0.shift);
            let fb1 = eval_unary_u32(unary, a_new);
            let t1 =
                combine_u32::<OP1, OP2>(order, fb1, b[l], r1.k, r1.op1_xor_mask, r1.op2_xor_mask);
            b[l] = barrett_rem_u32_fast(t1, r1.p, r1.magic, r1.shift);
            a[l] = a_new;
        }
    }
    if let Some(&rl) = chunks.remainder().first() {
        for l in 0..N {
            let fb = eval_unary_u32(unary, b[l]);
            let t =
                combine_u32::<OP1, OP2>(order, fb, a[l], rl.k, rl.op1_xor_mask, rl.op2_xor_mask);
            let next = barrett_rem_u32_fast(t, rl.p, rl.magic, rl.shift);
            a[l] = b[l];
            b[l] = next;
        }
    }
}

/// Scalar execution of `FastIntPlan` (zero-dispatch, zero-branch, bit-identical to batch8).
pub(crate) fn exec_fast_int_plan_scalar(
    plan: &FastIntPlan,
    s0: &mut u32,
    s1: &mut u32,
    rounds_to_run: usize,
) {
    match plan {
        FastIntPlan::Feistel2SqAddModConst {
            a_slot,
            p,
            magic,
            shift,
            ks,
            ..
        } => {
            let (mut a, mut b) = if *a_slot == 0 { (*s0, *s1) } else { (*s1, *s0) };
            let p = *p;
            let magic = *magic;
            let shift = *shift;
            for &k in &ks[..rounds_to_run] {
                let t = b.wrapping_mul(b).wrapping_add(a).wrapping_add(k);
                let next = barrett_rem_u32_fast(t, p, magic, shift);
                a = b;
                b = next;
            }
            if *a_slot == 0 {
                *s0 = a;
                *s1 = b;
            } else {
                *s1 = a;
                *s0 = b;
            }
        }
        FastIntPlan::Feistel2PolyModConst {
            a_slot,
            p,
            magic,
            shift,
            has_c2,
            has_c1,
            rounds,
            ..
        } => {
            let (mut a, mut b) = if *a_slot == 0 { (*s0, *s1) } else { (*s1, *s0) };
            for r in &rounds[..rounds_to_run] {
                let mut t = a.wrapping_add(r.k);
                if *has_c2 {
                    t = t.wrapping_add(b.wrapping_mul(b).wrapping_mul(r.c2));
                }
                if *has_c1 {
                    t = t.wrapping_add(b.wrapping_mul(r.c1));
                }
                let next = barrett_rem_u32_fast(t, *p, *magic, *shift);
                a = b;
                b = next;
            }
            if *a_slot == 0 {
                *s0 = a;
                *s1 = b;
            } else {
                *s1 = a;
                *s0 = b;
            }
        }
        FastIntPlan::Feistel2PolyModVar {
            a_slot,
            has_c2,
            has_c1,
            rounds,
            ..
        } => {
            let (mut a, mut b) = if *a_slot == 0 { (*s0, *s1) } else { (*s1, *s0) };
            for r in &rounds[..rounds_to_run] {
                let mut t = a.wrapping_add(r.k);
                if *has_c2 {
                    t = t.wrapping_add(b.wrapping_mul(b).wrapping_mul(r.c2));
                }
                if *has_c1 {
                    t = t.wrapping_add(b.wrapping_mul(r.c1));
                }
                let next = barrett_rem_u32_fast(t, r.p, r.magic, r.shift);
                a = b;
                b = next;
            }
            if *a_slot == 0 {
                *s0 = a;
                *s1 = b;
            } else {
                *s1 = a;
                *s0 = b;
            }
        }
        FastIntPlan::Feistel2MixConstMod {
            a_slot,
            unary,
            order,
            p,
            magic,
            shift,
            rounds,
            ..
        } => {
            let (mut a, mut b) = if *a_slot == 0 { (*s0, *s1) } else { (*s1, *s0) };
            for r in &rounds[..rounds_to_run] {
                let fb = eval_unary_u32(*unary, b);
                let t = combine_u32::<2, 2>(*order, fb, a, r.k, r.op1_xor_mask, r.op2_xor_mask);
                let next = barrett_rem_u32_fast(t, *p, *magic, *shift);
                a = b;
                b = next;
            }
            if *a_slot == 0 {
                *s0 = a;
                *s1 = b;
            } else {
                *s1 = a;
                *s0 = b;
            }
        }
        FastIntPlan::Feistel2MixBarrett {
            a_slot,
            unary,
            order,
            rounds,
            ..
        } => {
            let (mut a, mut b) = if *a_slot == 0 { (*s0, *s1) } else { (*s1, *s0) };
            for r in &rounds[..rounds_to_run] {
                let fb = eval_unary_u32(*unary, b);
                let t = combine_u32::<2, 2>(*order, fb, a, r.k, r.op1_xor_mask, r.op2_xor_mask);
                let next = barrett_rem_u32_fast(t, r.p, r.magic, r.shift);
                a = b;
                b = next;
            }
            if *a_slot == 0 {
                *s0 = a;
                *s1 = b;
            } else {
                *s1 = a;
                *s0 = b;
            }
        }
        FastIntPlan::Feistel2MixGeneral {
            a_slot,
            unary,
            order,
            rounds,
            ..
        } => {
            let (mut a, mut b) = if *a_slot == 0 { (*s0, *s1) } else { (*s1, *s0) };
            for r in &rounds[..rounds_to_run] {
                let fb = eval_unary_u32(*unary, b);
                let t = combine_u32::<2, 2>(*order, fb, a, r.k, r.op1_xor_mask, r.op2_xor_mask);
                let rem = barrett_rem_u32_fast(t, r.p, r.magic, r.shift);
                let and_v = t & r.and_mask;
                let next = rem ^ ((rem ^ and_v) & r.is_and_mask);
                a = b;
                b = next;
            }
            if *a_slot == 0 {
                *s0 = a;
                *s1 = b;
            } else {
                *s1 = a;
                *s0 = b;
            }
        }
        FastIntPlan::Feistel2Rot2SqModConst {
            raw_slot,
            p,
            magic,
            shift,
            pairs,
        } => {
            let (mut raw, mut prev_y) = if *raw_slot == 0 {
                (*s0, *s1)
            } else {
                (*s1, *s0)
            };
            let p = *p;
            let magic = *magic;
            let shift = *shift;
            for &[k0, k1] in &pairs[..rounds_to_run] {
                let y0 = barrett_rem_u32_fast(raw.wrapping_add(k0), p, magic, shift);
                let raw1 = y0.wrapping_mul(y0).wrapping_add(prev_y);
                let y1 = barrett_rem_u32_fast(raw1.wrapping_add(k1), p, magic, shift);
                raw = y1.wrapping_mul(y1).wrapping_add(y0);
                prev_y = y1;
            }
            if *raw_slot == 0 {
                *s0 = raw;
                *s1 = prev_y;
            } else {
                *s1 = raw;
                *s0 = prev_y;
            }
        }
        FastIntPlan::Feistel2Rot2SqPostKModConst {
            raw_slot,
            p,
            magic,
            shift,
            pairs,
        } => {
            let (mut raw, mut prev_y) = if *raw_slot == 0 {
                (*s0, *s1)
            } else {
                (*s1, *s0)
            };
            let (p, magic, shift) = (*p, *magic, *shift);
            for &[k0, k1] in &pairs[..rounds_to_run] {
                let y0 = barrett_rem_u32_fast(raw, p, magic, shift);
                let raw1 = y0.wrapping_mul(y0).wrapping_add(prev_y).wrapping_add(k0);
                let y1 = barrett_rem_u32_fast(raw1, p, magic, shift);
                raw = y1.wrapping_mul(y1).wrapping_add(y0).wrapping_add(k1);
                prev_y = y1;
            }
            if *raw_slot == 0 {
                *s0 = raw;
                *s1 = prev_y;
            } else {
                *s1 = raw;
                *s0 = prev_y;
            }
        }
        FastIntPlan::Feistel2Rot1SqModConst {
            raw_slot,
            p,
            magic,
            shift,
            ks,
        } => {
            let (mut raw, mut prev_y) = if *raw_slot == 0 {
                (*s0, *s1)
            } else {
                (*s1, *s0)
            };
            let p = *p;
            let magic = *magic;
            let shift = *shift;
            for &k in &ks[..rounds_to_run] {
                let y = barrett_rem_u32_fast(raw.wrapping_add(k), p, magic, shift);
                raw = y.wrapping_mul(y).wrapping_add(prev_y);
                prev_y = y;
            }
            if *raw_slot == 0 {
                *s0 = raw;
                *s1 = prev_y;
            } else {
                *s1 = raw;
                *s0 = prev_y;
            }
        }
        FastIntPlan::Feistel2RotMixConstMod {
            raw_slot,
            unary,
            order,
            p,
            magic,
            shift,
            rounds,
            ..
        } => {
            let (mut raw, mut prev_y) = if *raw_slot == 0 {
                (*s0, *s1)
            } else {
                (*s1, *s0)
            };
            for r in &rounds[..rounds_to_run] {
                let y = barrett_rem_u32_fast(raw, *p, *magic, *shift);
                let fb = eval_unary_u32(*unary, y);
                raw = combine_u32::<2, 2>(*order, fb, prev_y, r.k, r.op1_xor_mask, r.op2_xor_mask);
                prev_y = y;
            }
            if *raw_slot == 0 {
                *s0 = raw;
                *s1 = prev_y;
            } else {
                *s1 = raw;
                *s0 = prev_y;
            }
        }
        FastIntPlan::Feistel2RotMixBarrett {
            raw_slot,
            unary,
            order,
            rounds,
            ..
        } => {
            let (mut raw, mut prev_y) = if *raw_slot == 0 {
                (*s0, *s1)
            } else {
                (*s1, *s0)
            };
            for r in &rounds[..rounds_to_run] {
                let y = barrett_rem_u32_fast(raw, r.p, r.magic, r.shift);
                let fb = eval_unary_u32(*unary, y);
                raw = combine_u32::<2, 2>(*order, fb, prev_y, r.k, r.op1_xor_mask, r.op2_xor_mask);
                prev_y = y;
            }
            if *raw_slot == 0 {
                *s0 = raw;
                *s1 = prev_y;
            } else {
                *s1 = raw;
                *s0 = prev_y;
            }
        }
        FastIntPlan::Feistel2RotMixGeneral {
            raw_slot,
            unary,
            order,
            rounds,
        } => {
            let (mut raw, mut prev_y) = if *raw_slot == 0 {
                (*s0, *s1)
            } else {
                (*s1, *s0)
            };
            for r in &rounds[..rounds_to_run] {
                let rem = barrett_rem_u32_fast(raw, r.p, r.magic, r.shift);
                let and_v = raw & r.and_mask;
                let y = rem ^ ((rem ^ and_v) & r.is_and_mask);
                let fb = eval_unary_u32(*unary, y);
                raw = combine_u32::<2, 2>(*order, fb, prev_y, r.k, r.op1_xor_mask, r.op2_xor_mask);
                prev_y = y;
            }
            if *raw_slot == 0 {
                *s0 = raw;
                *s1 = prev_y;
            } else {
                *s1 = raw;
                *s0 = prev_y;
            }
        }
        FastIntPlan::Feistel2RotPreKMixBarrett {
            raw_slot,
            unary,
            rounds,
        } => {
            let (mut raw, mut prev_y) = if *raw_slot == 0 {
                (*s0, *s1)
            } else {
                (*s1, *s0)
            };
            for r in &rounds[..rounds_to_run] {
                let t0 = apply_op_u32::<2>(raw, r.k, r.op2_xor_mask);
                let y = barrett_rem_u32_fast(t0, r.p, r.magic, r.shift);
                let fb = eval_unary_u32(*unary, y);
                raw = apply_op_u32::<2>(fb, prev_y, r.op1_xor_mask);
                prev_y = y;
            }
            if *raw_slot == 0 {
                *s0 = raw;
                *s1 = prev_y;
            } else {
                *s1 = raw;
                *s0 = prev_y;
            }
        }
        FastIntPlan::Feistel2SegmentedQuadMix { a_slot, segments } => {
            let (mut a, mut b) = if *a_slot == 0 { (*s0, *s1) } else { (*s1, *s0) };
            let mut rem = rounds_to_run;
            for seg in segments {
                if rem == 0 {
                    break;
                }
                let take = seg.len().min(rem);
                match seg {
                    QuadMixSegment::ConstModAddOnly {
                        p,
                        magic,
                        shift,
                        rounds,
                        ..
                    } => {
                        for &[c_enc, k] in &rounds[..take] {
                            let rhs = if (c_enc as i32) < 0 { b } else { c_enc };
                            let s = b.wrapping_mul(rhs).wrapping_add(k).wrapping_add(a);
                            let next = barrett_rem_u32_fast(s, *p, *magic, *shift);
                            a = b;
                            b = next;
                        }
                    }
                    QuadMixSegment::Pow2MaskAddOnly { mask, rounds } => {
                        for &[c_enc, k] in &rounds[..take] {
                            let rhs = if (c_enc as i32) < 0 { b } else { c_enc };
                            let next = b.wrapping_mul(rhs).wrapping_add(k).wrapping_add(a) & *mask;
                            a = b;
                            b = next;
                        }
                    }
                    QuadMixSegment::Pow2MaskAddXor { mask, rounds, .. } => {
                        for &[c_enc, k_enc] in &rounds[..take] {
                            let rhs = if (c_enc as i32) < 0 { b } else { c_enc };
                            let k = k_enc & 0x7FFF_FFFF;
                            let t = b.wrapping_mul(rhs).wrapping_add(k);
                            let s = if (k_enc as i32) < 0 {
                                t ^ a
                            } else {
                                t.wrapping_add(a)
                            };
                            let next = s & *mask;
                            a = b;
                            b = next;
                        }
                    }
                    QuadMixSegment::ConstModAddXor {
                        p,
                        magic,
                        shift,
                        rounds,
                    } => {
                        for &[c_enc, k_enc] in &rounds[..take] {
                            let rhs = if (c_enc as i32) < 0 { b } else { c_enc };
                            let k = k_enc & 0x7FFF_FFFF;
                            let t = b.wrapping_mul(rhs).wrapping_add(k);
                            let s = if (k_enc as i32) < 0 {
                                t ^ a
                            } else {
                                t.wrapping_add(a)
                            };
                            let next = barrett_rem_u32_fast(s, *p, *magic, *shift);
                            a = b;
                            b = next;
                        }
                    }
                    QuadMixSegment::VarBarrettAddXor { rounds } => {
                        for r in &rounds[..take] {
                            let rhs = if (r.c_enc as i32) < 0 { b } else { r.c_enc };
                            let k = r.k_enc & 0x7FFF_FFFF;
                            let t = b.wrapping_mul(rhs).wrapping_add(k);
                            let s = if (r.k_enc as i32) < 0 {
                                t ^ a
                            } else {
                                t.wrapping_add(a)
                            };
                            let next = barrett_rem_u32_fast(s, r.p, r.magic, r.shift);
                            a = b;
                            b = next;
                        }
                    }
                }
                rem -= take;
            }
            if *a_slot == 0 {
                *s0 = a;
                *s1 = b;
            } else {
                *s1 = a;
                *s0 = b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_masks_preserve_wide_inputs_and_odd_tails() {
        let rounds = [
            [u32::MAX, 0x8001_0007],
            [0x1_0009, 4],
            [33, 0x8000_0005],
            [u32::MAX, 123],
        ];
        for mask in [1, 255, 65535, 131071] {
            for n in 0..=rounds.len() {
                let mut a = [123456, 9876543, 4567, 89];
                let mut b = [654321, 234567, 91234, 45678];
                let (mut x, mut y) = (a, b);
                exec_quad_mix_pow2_add_xor_n(&mut a, &mut b, mask, &rounds[..n]);
                for &[c, k] in &rounds[..n] {
                    for l in 0..x.len() {
                        let rhs = if c == u32::MAX { y[l] } else { c };
                        let t = y[l].wrapping_mul(rhs).wrapping_add(k & 0x7fff_ffff);
                        let v = if k >> 31 == 0 {
                            t.wrapping_add(x[l])
                        } else {
                            t ^ x[l]
                        };
                        (x[l], y[l]) = (y[l], v & mask);
                    }
                }
                assert_eq!((a, b), (x, y));
            }
        }
    }

    #[test]
    fn folded_squares_match_integer_recurrence() {
        let mut seed = 0x1234_abcd_u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        // Include non-invertible linear coefficients, a pure affine prefix,
        // consecutive squares, and coefficients much wider than the modulus.
        for p in (3..=MAX_CENTERED_F32_MOD).step_by(2) {
            let mut rounds = vec![[0, 0], [u32::MAX, 1], [0, 1], [u32::MAX, 0], [3, 0]];
            for _ in 0..31 {
                let v = next();
                rounds.push([if v >> 31 == 0 { v } else { u32::MAX }, next() >> 1]);
            }
            for n in [2, 5, rounds.len() - 1, rounds.len()] {
                let folded = fold_squares(&rounds[..n], p, n).unwrap();
                let mut a = [0, 1, p - 1, p, p + 1, i32::MAX as u32, u32::MAX, next()];
                let mut b = a;
                b.reverse();
                let (mut x, mut y) = (a, b);
                exec_squares(&mut a, &mut b, p, &folded);
                for &[c, k] in &rounds[..n] {
                    for l in 0..x.len() {
                        let rhs = if c == u32::MAX { y[l] } else { c };
                        let s =
                            u128::from(y[l]) * u128::from(rhs) + u128::from(x[l]) + u128::from(k);
                        (x[l], y[l]) = (y[l], (s % u128::from(p)) as u32);
                    }
                }
                assert_eq!((a, b), (x, y), "p={p}, n={n}");
            }
        }
    }

    #[test]
    fn centered_f32_const_mod_matches_exact_u64() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u32 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };
        for p in [2u32, 3, 5, 17, 255, 257, 1009, 3617, 4093, 4095, 4096] {
            let mut rounds = Vec::with_capacity(1001);
            for _ in 0..1001 {
                let c_enc = if next_u32() & 1 == 0 {
                    u32::MAX
                } else {
                    next_u32() % p
                };
                let k = next_u32() % p;
                rounds.push([c_enc, k]);
            }
            let rf = build_const_mod_add_f32_table(p, &rounds);
            for n in [2usize, 3, 7, 100, 1000, 1001] {
                let mut a = [0u32; 64];
                let mut b = [0u32; 64];
                for l in 0..64 {
                    a[l] = next_u32() % (p.saturating_mul(3).max(10));
                    b[l] = next_u32() % (p.saturating_mul(3).max(10));
                }
                let (mut rx, mut ry) = (a, b);
                exec_quad_mix_const_mod_add_f32_n(&mut a, &mut b, p, &rf[..n]);
                let p64 = u64::from(p);
                for &[c_enc, k] in &rounds[..n] {
                    for l in 0..64 {
                        let bv = u64::from(ry[l]);
                        let rhs = if (c_enc as i32) < 0 {
                            bv
                        } else {
                            u64::from(c_enc)
                        };
                        let next = ((bv * rhs + u64::from(k) + u64::from(rx[l])) % p64) as u32;
                        rx[l] = ry[l];
                        ry[l] = next;
                    }
                }
                assert_eq!((a, b), (rx, ry), "mismatch for p={p}, n={n}");
            }
        }
    }

    #[test]
    fn precomputed_u16_pow2_add_xor_matches_reference() {
        let mut seed = 0xfedc_ba98_7654_3210u64;
        let mut next_u32 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u32
        };
        for mask in [1u32, 15, 255, 4095, 65535] {
            let mut rounds = Vec::with_capacity(201);
            for _ in 0..201 {
                let c_enc = if next_u32() & 1 == 0 {
                    u32::MAX
                } else {
                    next_u32() & mask
                };
                let k_enc = (next_u32() & mask) | if next_u32() & 1 == 0 { 0x8000_0000 } else { 0 };
                rounds.push([c_enc, k_enc]);
            }
            let r16 = build_pow2_add_xor_u16_table(&rounds);
            for n in [2usize, 3, 50, 200, 201] {
                let mut a = [0u32; 64];
                let mut b = [0u32; 64];
                for l in 0..64 {
                    a[l] = next_u32();
                    b[l] = next_u32();
                }
                let (mut rx, mut ry) = (a, b);
                exec_quad_mix_pow2_add_xor_u16_n(&mut a, &mut b, mask, &r16[..n]);
                exec_quad_mix_pow2_add_xor_n(&mut rx, &mut ry, mask, &rounds[..n]);
                assert_eq!((a, b), (rx, ry), "mismatch for mask={mask}, n={n}");
            }
        }
    }
}
