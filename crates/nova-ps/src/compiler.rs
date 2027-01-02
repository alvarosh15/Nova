//! Optimizing compiler for ISO 32000-1 §7.10.5 Type 4 PostScript functions.
//!
//! Five passes preserve interpreter semantics, including its degree-trig approximations:
//! - **Pass 1**: Symbolic stack-to-register lowering into a typed SSA register IR (`RegOp`/`Stmt`),
//!   with exact constant folding, exact boolean comparison inversion, exact IEEE-754 unary/additive
//!   canonicalization, and dead code elimination. Dynamic stack depth (`copy`/`index`/`roll` with
//!   non-constant arguments, or unbalanced `if`/`ifelse` branches) falls back cleanly to the
//!   reference stack interpreter.
//! - **Pass 2**: O(N) repeated-block loop folding using structural fingerprints and alpha-equivalence
//!   matching. Folds consecutive identical blocks (`>= 4` repetitions) into `RepeatLoop` and
//!   varying-constant / varying-opcode blocks into `ParamLoop`, followed by register compaction.
//! - **Pass 3**: Exact bit-identical cycle detection (Brent's algorithm) in `RepeatLoop`. Identifies
//!   read-isolated pure linear counters (e.g., `iter = iter + 1`) and detects bit-exact (`to_bits()`)
//!   fixed points / periodic orbits on non-counter state registers, advancing linear counters by
//!   exact `skips * period_delta` only when guaranteed exact with zero rounding error.
//! - **Pass 4**: Static interval/range analysis and exact integer-lane specialization (`FastIntKernel`)
//!   with precomputed Granlund-Montgomery / Barrett constant-modulus reduction (zero hardware
//!   division) and 8-wide batched evaluation (`[i64; 8]` / `[f64; 8]`) for LLVM NEON auto-vectorization.
//! - **Pass 5**: Allocate physical registers, reusing slots after their last use.

use std::collections::HashMap;

use nova_core::{Budget, NovaError};

use crate::fast_int::{
    FastIntPlan, exec_fast_int_plan_batch, exec_fast_int_plan_scalar,
    optimize_general_fast_int_ops, try_build_fast_int_plan,
};
use crate::flat_repeat::{
    FlatRepeatKernel, exec_flat_repeat_batch8, exec_flat_repeat_scalar,
    try_build_flat_repeat_kernel,
};
use crate::ps::{
    MAX_INSTRUCTIONS, PsInstr, PsOp, PsProgram, ps_atan, ps_bitshift, ps_cos, ps_cos_x8, ps_round,
    ps_sin, ps_sin_x8, safe_pow,
};

/// Maximum symbolic stack depth allowed during compilation before falling back.
const MAX_COMPILE_STACK: usize = 4096;
/// Minimum consecutive repetitions required to fold a loop in Pass 2.
const MIN_LOOP_REPS: usize = 4;
/// Maximum straight-line loop body length (in IR statements) searched by Pass 2.
const MAX_STRAIGHT_LOOP_PERIOD: usize = 192;
/// Maximum `f64` magnitude for exact integer counter skipping (`2^52`).
const MAX_EXACT_F64_INT: f64 = 4_503_599_627_370_496.0;
/// Stack-allocated register file threshold (avoids heap allocation on every `eval`).
const INLINE_REGS: usize = 64;
/// Maximum local kernel registers for `FastIntKernel`.
const MAX_KERNEL_REGS: usize = 32;

pub(crate) type RegId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum RegType {
    Real,
    Int,
    Bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ConstVal {
    Int(i32),
    Real(f64),
    Bool(bool),
}

impl ConstVal {
    #[inline]
    fn same_bits(self, other: Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Real(a), Self::Real(b)) => a.to_bits() == b.to_bits(),
            (Self::Bool(a), Self::Bool(b)) => a == b,
            _ => false,
        }
    }

    #[inline]
    fn reg_type(self) -> RegType {
        match self {
            Self::Int(_) => RegType::Int,
            Self::Real(_) => RegType::Real,
            Self::Bool(_) => RegType::Bool,
        }
    }
}

/// Varying binary integer operator tag stored in `ParamLoop::param_ops`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum VarBinOpKind {
    AddI = 0,
    SubI = 1,
    MulI = 2,
    BitAnd = 3,
    BitOr = 4,
    BitXor = 5,
    ModI = 6,
    IdivI = 7,
    BitShift = 8,
}

impl VarBinOpKind {
    #[inline]
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::AddI,
            1 => Self::SubI,
            2 => Self::MulI,
            3 => Self::BitAnd,
            4 => Self::BitOr,
            5 => Self::BitXor,
            6 => Self::ModI,
            7 => Self::IdivI,
            _ => Self::BitShift,
        }
    }

    #[inline]
    fn from_reg_op(op: RegOp) -> Option<(Self, RegId, RegId)> {
        match op {
            RegOp::AddIGuard(a, b) | RegOp::AddIExact(a, b) => Some((Self::AddI, a, b)),
            RegOp::SubIGuard(a, b) | RegOp::SubIExact(a, b) => Some((Self::SubI, a, b)),
            RegOp::MulIGuard(a, b) | RegOp::MulIExact(a, b) => Some((Self::MulI, a, b)),
            RegOp::BitAnd(a, b) => Some((Self::BitAnd, a, b)),
            RegOp::BitOr(a, b) => Some((Self::BitOr, a, b)),
            RegOp::BitXor(a, b) => Some((Self::BitXor, a, b)),
            RegOp::ModI(a, b) => Some((Self::ModI, a, b)),
            RegOp::IdivI(a, b) => Some((Self::IdivI, a, b)),
            RegOp::BitShift(a, b) => Some((Self::BitShift, a, b)),
            _ => None,
        }
    }
}

/// Flat typed register IR instruction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RegOp {
    ConstInt(i32),
    ConstReal(f64),
    ConstBool(bool),
    Move(RegId),
    IntToReal(RegId),

    // Real arithmetic
    AddR(RegId, RegId),
    SubR(RegId, RegId),
    MulR(RegId, RegId),
    DivR(RegId, RegId),
    NegR(RegId),
    /// Exact `-(a - b)` preserving IEEE-754 signed zero.
    NegSubR(RegId, RegId),
    AbsR(RegId),
    SqrtR(RegId),
    SinDeg(RegId),
    CosDeg(RegId),
    AtanDeg(RegId, RegId),
    ExpR(RegId, RegId),
    LnR(RegId),
    LogR(RegId),
    FloorR(RegId),
    CeilR(RegId),
    RoundR(RegId),
    TruncR(RegId),
    CviR(RegId),

    // Integer arithmetic (Guard = bailout to reference VM on i32 overflow; Exact = statically proven)
    AddIGuard(RegId, RegId),
    AddIExact(RegId, RegId),
    SubIGuard(RegId, RegId),
    SubIExact(RegId, RegId),
    MulIGuard(RegId, RegId),
    MulIExact(RegId, RegId),
    NegIGuard(RegId),
    NegIExact(RegId),
    AbsIGuard(RegId),
    AbsIExact(RegId),
    IdivI(RegId, RegId),
    ModI(RegId, RegId),
    BitAnd(RegId, RegId),
    BitOr(RegId, RegId),
    BitXor(RegId, RegId),
    BitNot(RegId),
    BitShift(RegId, RegId),
    /// Binary integer op with an immediate `i32` RHS (reduces IR size and aligns constant vs self ops).
    BinConstIGuard {
        kind: VarBinOpKind,
        a: RegId,
        imm: i32,
    },
    /// Statically proven overflow-free binary integer op with an immediate `i32` RHS.
    BinConstIExact {
        kind: VarBinOpKind,
        a: RegId,
        imm: i32,
    },

    // Boolean logic
    BoolAnd(RegId, RegId),
    BoolOr(RegId, RegId),
    BoolXor(RegId, RegId),
    BoolNot(RegId),

    // Comparisons
    EqR(RegId, RegId),
    NeR(RegId, RegId),
    LtR(RegId, RegId),
    LeR(RegId, RegId),
    GtR(RegId, RegId),
    GeR(RegId, RegId),
    EqI(RegId, RegId),
    NeI(RegId, RegId),
    LtI(RegId, RegId),
    LeI(RegId, RegId),
    GtI(RegId, RegId),
    GeI(RegId, RegId),
    EqB(RegId, RegId),
    NeB(RegId, RegId),

    // Parameterized loop instructions (only inside ParamLoop bodies)
    ParamInt(u16),
    ParamReal(u16),
    VarBinI {
        a: RegId,
        b: RegId,
        op_col: u16,
    },
    /// Fixed binary integer op with per-iteration parameter RHS (`param_ints[param_col]`).
    BinParamI {
        kind: VarBinOpKind,
        a: RegId,
        param_col: u16,
    },
    /// Varying binary integer op whose RHS is either `param_ints[param_col]` (bit 7 of `param_ops[op_col]` == 0)
    /// or `alt_b` (bit 7 == 1, when `alt_b != RegId::MAX`); low 7 bits select `VarBinOpKind`.
    VarBinOrConstI {
        a: RegId,
        alt_b: RegId,
        param_col: u16,
        op_col: u16,
    },
}

impl RegOp {
    #[inline]
    pub(crate) fn operands(&self) -> (Option<RegId>, Option<RegId>) {
        match *self {
            Self::ConstInt(_)
            | Self::ConstReal(_)
            | Self::ConstBool(_)
            | Self::ParamInt(_)
            | Self::ParamReal(_) => (None, None),
            Self::Move(a)
            | Self::IntToReal(a)
            | Self::NegR(a)
            | Self::AbsR(a)
            | Self::SqrtR(a)
            | Self::SinDeg(a)
            | Self::CosDeg(a)
            | Self::LnR(a)
            | Self::LogR(a)
            | Self::FloorR(a)
            | Self::CeilR(a)
            | Self::RoundR(a)
            | Self::TruncR(a)
            | Self::CviR(a)
            | Self::NegIGuard(a)
            | Self::NegIExact(a)
            | Self::AbsIGuard(a)
            | Self::AbsIExact(a)
            | Self::BitNot(a)
            | Self::BoolNot(a)
            | Self::BinConstIGuard { a, .. }
            | Self::BinConstIExact { a, .. }
            | Self::BinParamI { a, .. } => (Some(a), None),
            Self::VarBinOrConstI { a, alt_b, .. } => (
                Some(a),
                if alt_b == RegId::MAX {
                    None
                } else {
                    Some(alt_b)
                },
            ),
            Self::AddR(a, b)
            | Self::SubR(a, b)
            | Self::MulR(a, b)
            | Self::DivR(a, b)
            | Self::NegSubR(a, b)
            | Self::AtanDeg(a, b)
            | Self::ExpR(a, b)
            | Self::AddIGuard(a, b)
            | Self::AddIExact(a, b)
            | Self::SubIGuard(a, b)
            | Self::SubIExact(a, b)
            | Self::MulIGuard(a, b)
            | Self::MulIExact(a, b)
            | Self::IdivI(a, b)
            | Self::ModI(a, b)
            | Self::BitAnd(a, b)
            | Self::BitOr(a, b)
            | Self::BitXor(a, b)
            | Self::BitShift(a, b)
            | Self::BoolAnd(a, b)
            | Self::BoolOr(a, b)
            | Self::BoolXor(a, b)
            | Self::EqR(a, b)
            | Self::NeR(a, b)
            | Self::LtR(a, b)
            | Self::LeR(a, b)
            | Self::GtR(a, b)
            | Self::GeR(a, b)
            | Self::EqI(a, b)
            | Self::NeI(a, b)
            | Self::LtI(a, b)
            | Self::LeI(a, b)
            | Self::GtI(a, b)
            | Self::GeI(a, b)
            | Self::EqB(a, b)
            | Self::NeB(a, b)
            | Self::VarBinI { a, b, .. } => (Some(a), Some(b)),
        }
    }

    #[inline]
    fn map_operands(&self, mut f: impl FnMut(RegId) -> RegId) -> Self {
        match *self {
            Self::ConstInt(v) => Self::ConstInt(v),
            Self::ConstReal(v) => Self::ConstReal(v),
            Self::ConstBool(v) => Self::ConstBool(v),
            Self::ParamInt(c) => Self::ParamInt(c),
            Self::ParamReal(c) => Self::ParamReal(c),
            Self::Move(a) => Self::Move(f(a)),
            Self::IntToReal(a) => Self::IntToReal(f(a)),
            Self::AddR(a, b) => Self::AddR(f(a), f(b)),
            Self::SubR(a, b) => Self::SubR(f(a), f(b)),
            Self::MulR(a, b) => Self::MulR(f(a), f(b)),
            Self::DivR(a, b) => Self::DivR(f(a), f(b)),
            Self::NegR(a) => Self::NegR(f(a)),
            Self::NegSubR(a, b) => Self::NegSubR(f(a), f(b)),
            Self::AbsR(a) => Self::AbsR(f(a)),
            Self::SqrtR(a) => Self::SqrtR(f(a)),
            Self::SinDeg(a) => Self::SinDeg(f(a)),
            Self::CosDeg(a) => Self::CosDeg(f(a)),
            Self::AtanDeg(a, b) => Self::AtanDeg(f(a), f(b)),
            Self::ExpR(a, b) => Self::ExpR(f(a), f(b)),
            Self::LnR(a) => Self::LnR(f(a)),
            Self::LogR(a) => Self::LogR(f(a)),
            Self::FloorR(a) => Self::FloorR(f(a)),
            Self::CeilR(a) => Self::CeilR(f(a)),
            Self::RoundR(a) => Self::RoundR(f(a)),
            Self::TruncR(a) => Self::TruncR(f(a)),
            Self::CviR(a) => Self::CviR(f(a)),
            Self::AddIGuard(a, b) => Self::AddIGuard(f(a), f(b)),
            Self::AddIExact(a, b) => Self::AddIExact(f(a), f(b)),
            Self::SubIGuard(a, b) => Self::SubIGuard(f(a), f(b)),
            Self::SubIExact(a, b) => Self::SubIExact(f(a), f(b)),
            Self::MulIGuard(a, b) => Self::MulIGuard(f(a), f(b)),
            Self::MulIExact(a, b) => Self::MulIExact(f(a), f(b)),
            Self::NegIGuard(a) => Self::NegIGuard(f(a)),
            Self::NegIExact(a) => Self::NegIExact(f(a)),
            Self::AbsIGuard(a) => Self::AbsIGuard(f(a)),
            Self::AbsIExact(a) => Self::AbsIExact(f(a)),
            Self::IdivI(a, b) => Self::IdivI(f(a), f(b)),
            Self::ModI(a, b) => Self::ModI(f(a), f(b)),
            Self::BitAnd(a, b) => Self::BitAnd(f(a), f(b)),
            Self::BitOr(a, b) => Self::BitOr(f(a), f(b)),
            Self::BitXor(a, b) => Self::BitXor(f(a), f(b)),
            Self::BitNot(a) => Self::BitNot(f(a)),
            Self::BitShift(a, b) => Self::BitShift(f(a), f(b)),
            Self::BinConstIGuard { kind, a, imm } => Self::BinConstIGuard { kind, a: f(a), imm },
            Self::BinConstIExact { kind, a, imm } => Self::BinConstIExact { kind, a: f(a), imm },
            Self::BoolAnd(a, b) => Self::BoolAnd(f(a), f(b)),
            Self::BoolOr(a, b) => Self::BoolOr(f(a), f(b)),
            Self::BoolXor(a, b) => Self::BoolXor(f(a), f(b)),
            Self::BoolNot(a) => Self::BoolNot(f(a)),
            Self::EqR(a, b) => Self::EqR(f(a), f(b)),
            Self::NeR(a, b) => Self::NeR(f(a), f(b)),
            Self::LtR(a, b) => Self::LtR(f(a), f(b)),
            Self::LeR(a, b) => Self::LeR(f(a), f(b)),
            Self::GtR(a, b) => Self::GtR(f(a), f(b)),
            Self::GeR(a, b) => Self::GeR(f(a), f(b)),
            Self::EqI(a, b) => Self::EqI(f(a), f(b)),
            Self::NeI(a, b) => Self::NeI(f(a), f(b)),
            Self::LtI(a, b) => Self::LtI(f(a), f(b)),
            Self::LeI(a, b) => Self::LeI(f(a), f(b)),
            Self::GtI(a, b) => Self::GtI(f(a), f(b)),
            Self::GeI(a, b) => Self::GeI(f(a), f(b)),
            Self::EqB(a, b) => Self::EqB(f(a), f(b)),
            Self::NeB(a, b) => Self::NeB(f(a), f(b)),
            Self::VarBinI { a, b, op_col } => Self::VarBinI {
                a: f(a),
                b: f(b),
                op_col,
            },
            Self::BinParamI { kind, a, param_col } => Self::BinParamI {
                kind,
                a: f(a),
                param_col,
            },
            Self::VarBinOrConstI {
                a,
                alt_b,
                param_col,
                op_col,
            } => Self::VarBinOrConstI {
                a: f(a),
                alt_b: if alt_b == RegId::MAX {
                    RegId::MAX
                } else {
                    f(alt_b)
                },
                param_col,
                op_col,
            },
        }
    }

    /// True if this op can never return `Err` or `Bailout` given valid finite inputs.
    #[inline]
    fn is_infallible(&self) -> bool {
        matches!(
            self,
            Self::ConstInt(_)
                | Self::ConstReal(_)
                | Self::ConstBool(_)
                | Self::Move(_)
                | Self::IntToReal(_)
                | Self::NegR(_)
                | Self::AbsR(_)
                | Self::FloorR(_)
                | Self::CeilR(_)
                | Self::RoundR(_)
                | Self::TruncR(_)
                | Self::AddIExact(_, _)
                | Self::SubIExact(_, _)
                | Self::MulIExact(_, _)
                | Self::NegIExact(_)
                | Self::AbsIExact(_)
                | Self::BitAnd(_, _)
                | Self::BitOr(_, _)
                | Self::BitXor(_, _)
                | Self::BitNot(_)
                | Self::BitShift(_, _)
                | Self::BinConstIGuard {
                    kind: VarBinOpKind::BitAnd
                        | VarBinOpKind::BitOr
                        | VarBinOpKind::BitXor
                        | VarBinOpKind::BitShift,
                    ..
                }
                | Self::BinConstIExact {
                    kind: VarBinOpKind::AddI
                        | VarBinOpKind::SubI
                        | VarBinOpKind::MulI
                        | VarBinOpKind::BitAnd
                        | VarBinOpKind::BitOr
                        | VarBinOpKind::BitXor
                        | VarBinOpKind::BitShift,
                    ..
                }
                | Self::BoolAnd(_, _)
                | Self::BoolOr(_, _)
                | Self::BoolXor(_, _)
                | Self::BoolNot(_)
                | Self::EqR(_, _)
                | Self::NeR(_, _)
                | Self::LtR(_, _)
                | Self::LeR(_, _)
                | Self::GtR(_, _)
                | Self::GeR(_, _)
                | Self::EqI(_, _)
                | Self::NeI(_, _)
                | Self::LtI(_, _)
                | Self::LeI(_, _)
                | Self::GtI(_, _)
                | Self::GeI(_, _)
                | Self::EqB(_, _)
                | Self::NeB(_, _)
                | Self::ParamInt(_)
                | Self::ParamReal(_)
        )
    }

    #[inline]
    fn same_exact_op(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::ConstInt(a), Self::ConstInt(b)) => a == b,
            (Self::ConstReal(a), Self::ConstReal(b)) => a.to_bits() == b.to_bits(),
            (Self::ConstBool(a), Self::ConstBool(b)) => a == b,
            (
                Self::BinConstIGuard {
                    kind: k1, imm: i1, ..
                },
                Self::BinConstIGuard {
                    kind: k2, imm: i2, ..
                },
            )
            | (
                Self::BinConstIExact {
                    kind: k1, imm: i1, ..
                },
                Self::BinConstIExact {
                    kind: k2, imm: i2, ..
                },
            ) => k1 == k2 && i1 == i2,
            _ => std::mem::discriminant(self) == std::mem::discriminant(other),
        }
    }

    /// Structural skeleton tag for O(N) Pass 2 candidate loop period detection.
    #[inline]
    fn skeleton_tag(&self) -> u64 {
        match self {
            Self::ConstInt(_) | Self::ParamInt(_) => 1,
            Self::ConstReal(_) | Self::ParamReal(_) => 2,
            Self::ConstBool(b) => 3 + u64::from(*b),
            Self::Move(_) => 5,
            Self::IntToReal(_) => 6,
            Self::AddR(_, _) => 10,
            Self::SubR(_, _) => 11,
            Self::MulR(_, _) => 12,
            Self::DivR(_, _) => 13,
            Self::NegR(_) => 14,
            Self::NegSubR(_, _) => 15,
            Self::AbsR(_) => 16,
            Self::SqrtR(_) => 17,
            Self::SinDeg(_) => 18,
            Self::CosDeg(_) => 19,
            Self::AtanDeg(_, _) => 20,
            Self::ExpR(_, _) => 21,
            Self::LnR(_) => 22,
            Self::LogR(_) => 23,
            Self::FloorR(_) => 24,
            Self::CeilR(_) => 25,
            Self::RoundR(_) => 26,
            Self::TruncR(_) => 27,
            Self::CviR(_) => 28,
            // Group all binary integer ops into one skeleton class so mixed add/xor & and/mod fold!
            Self::AddIGuard(_, _)
            | Self::AddIExact(_, _)
            | Self::SubIGuard(_, _)
            | Self::SubIExact(_, _)
            | Self::MulIGuard(_, _)
            | Self::MulIExact(_, _)
            | Self::IdivI(_, _)
            | Self::ModI(_, _)
            | Self::BitAnd(_, _)
            | Self::BitOr(_, _)
            | Self::BitXor(_, _)
            | Self::BitShift(_, _)
            | Self::BinConstIGuard { .. }
            | Self::BinConstIExact { .. }
            | Self::VarBinI { .. }
            | Self::BinParamI { .. }
            | Self::VarBinOrConstI { .. } => 40,
            Self::NegIGuard(_) | Self::NegIExact(_) => 41,
            Self::AbsIGuard(_) | Self::AbsIExact(_) => 42,
            Self::BitNot(_) => 43,
            Self::BoolAnd(_, _) => 50,
            Self::BoolOr(_, _) => 51,
            Self::BoolXor(_, _) => 52,
            Self::BoolNot(_) => 53,
            Self::EqR(_, _) => 60,
            Self::NeR(_, _) => 61,
            Self::LtR(_, _) => 62,
            Self::LeR(_, _) => 63,
            Self::GtR(_, _) => 64,
            Self::GeR(_, _) => 65,
            Self::EqI(_, _) => 66,
            Self::NeI(_, _) => 67,
            Self::LtI(_, _) => 68,
            Self::LeI(_, _) => 69,
            Self::GtI(_, _) => 70,
            Self::GeI(_, _) => 71,
            Self::EqB(_, _) => 72,
            Self::NeB(_, _) => 73,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LinearCounter {
    /// Index into `RepeatLoop::state_in_regs`.
    pub(crate) slot_idx: usize,
    pub(crate) ty: RegType,
    /// Upper bound on `|delta|` per single iteration.
    pub(crate) max_step_abs: i64,
    /// True if any update path used `NegSubR(ConstReal(-d), r)` (requires non-zero crossing check).
    pub(crate) uses_neg_sub: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct RepeatLoop {
    pub(crate) count: usize,
    pub(crate) init_regs: Vec<RegId>,
    pub(crate) state_in_regs: Vec<RegId>,
    pub(crate) state_out_regs: Vec<RegId>,
    pub(crate) exit_regs: Vec<RegId>,
    pub(crate) final_extras: Vec<(RegId, RegId)>,
    pub(crate) body: Vec<Stmt>,
    pub(crate) body_base_ps_ops: usize,
    pub(crate) body_peak_stack: usize,
    pub(crate) brent_state_slots: Vec<usize>,
    pub(crate) linear_counters: Vec<LinearCounter>,
    pub(crate) flat_kernel: Option<FlatRepeatKernel>,
}

/// Exact integer micro-op for Pass 4 `FastIntKernel`.
#[derive(Debug, Clone)]
pub(crate) enum FastIntOp {
    LoadParam {
        dst: u8,
        col: u8,
    },
    Const {
        dst: u8,
        val: i32,
    },
    Move {
        dst: u8,
        src: u8,
    },
    Add {
        dst: u8,
        a: u8,
        b: u8,
    },
    AddParam {
        dst: u8,
        a: u8,
        col: u8,
    },
    Sub {
        dst: u8,
        a: u8,
        b: u8,
    },
    Mul {
        dst: u8,
        a: u8,
        b: u8,
    },
    MulParam {
        dst: u8,
        a: u8,
        col: u8,
    },
    And {
        dst: u8,
        a: u8,
        b: u8,
    },
    AndParam {
        dst: u8,
        a: u8,
        col: u8,
    },
    Or {
        dst: u8,
        a: u8,
        b: u8,
    },
    Xor {
        dst: u8,
        a: u8,
        b: u8,
    },
    XorParam {
        dst: u8,
        a: u8,
        col: u8,
    },
    Not {
        dst: u8,
        a: u8,
    },
    Neg {
        dst: u8,
        a: u8,
    },
    Abs {
        dst: u8,
        a: u8,
    },
    /// `x % p` with `p >= 3` non-power-of-two constant, `x` proven `>= 0` (exact 32-bit Barrett `umull`).
    ModConstPos {
        dst: u8,
        a: u8,
        p: u32,
        magic: u32,
        shift: u32,
    },
    /// `x % p` with `p >= 2` constant, `x` arbitrary `i32` (exact signed Barrett).
    ModConstSigned {
        dst: u8,
        a: u8,
        p: u32,
        magic: u32,
        shift: u32,
    },
    /// `x % p` with `p = 2^k` and `x` proven `>= 0` (`x & (p - 1)`).
    ModPow2Pos {
        dst: u8,
        a: u8,
        mask: i32,
    },
    /// `x % b` where `b` is proven `>= 1` at runtime.
    ModVar {
        dst: u8,
        a: u8,
        b: u8,
    },
    /// `x % param[col]` with precomputed Barrett table per iteration (for varying positive moduli).
    ModParamPos {
        dst: u8,
        a: u8,
        col: u8,
        barrett_idx: u8,
    },
    /// `x / b` where `b` is proven `>= 1` at runtime.
    IdivVar {
        dst: u8,
        a: u8,
        b: u8,
    },
    BitShift {
        dst: u8,
        a: u8,
        b: u8,
    },
    BitShiftConst {
        dst: u8,
        a: u8,
        shift: i32,
    },
    /// Varying binary integer op selected by `param_ops[iter * op_cols + op_col]`.
    VarBin {
        dst: u8,
        a: u8,
        b: u8,
        op_col: u8,
    },
    /// Fused varying binary integer op with second operand from `param_ints[iter * int_cols + param_col]`,
    /// with optional precomputed Barrett table for `ModI` iterations.
    VarBinParam {
        dst: u8,
        a: u8,
        param_col: u8,
        op_col: u8,
        non_neg_a: bool,
        barrett_idx: Option<u8>,
    },
    /// Varying binary integer op whose RHS is `kregs[alt_b]` when bit 7 of `param_ops[op_col]` is 1,
    /// or `param_ints[param_col]` when bit 7 is 0; low 7 bits select `VarBinOpKind`.
    VarBinOrSelfParam {
        dst: u8,
        a: u8,
        alt_b: u8,
        param_col: u8,
        op_col: u8,
    },
    /// Branchless varying `{Add, Xor}` between two kernel registers.
    BranchlessAddXor {
        dst: u8,
        a: u8,
        b: u8,
        mask_table_idx: u8,
    },
    /// Branchless varying `{Add, Xor}` with per-round parameter column.
    BranchlessAddXorParam {
        dst: u8,
        a: u8,
        param_col: u8,
        mask_table_idx: u8,
    },
    /// Branchless unified unsigned `{Mod, BitAnd(2^k-1)}` via precomputed `(p, magic, shift)` table.
    BranchlessModBarrettParam {
        dst: u8,
        a: u8,
        barrett_idx: u8,
    },
    /// Fused `(bitshift(a, s1)) ^ (bitshift(a, s2))`.
    ShiftXorShift {
        dst: u8,
        a: u8,
        s1: i8,
        s2: i8,
    },
    /// Fused `a * b + c`.
    MulAdd {
        dst: u8,
        a: u8,
        b: u8,
        c: u8,
    },
    /// Fused `a * b + param[col]`.
    MulAddParam {
        dst: u8,
        a: u8,
        b: u8,
        col: u8,
    },
}

/// Precomputed 32-bit Barrett constants per iteration for varying positive moduli (`magic == 0` -> power of 2).
#[derive(Debug, Clone)]
pub(crate) struct VarBarrettTable {
    pub(crate) magic: Vec<u32>,
    pub(crate) shift: Vec<u8>,
}

/// Specialized exact `i64` kernel for an integer-only `ParamLoop` (no overflow, no division).
#[derive(Debug, Clone)]
pub(crate) struct FastIntKernel {
    /// Maps `(outer_reg, kreg)` for loop-invariant registers loaded once before the loop.
    pub(crate) invariant_loads: Vec<(RegId, u8)>,
    /// `kreg` indices for `state_in` (len = K).
    pub(crate) state_in_kregs: Vec<u8>,
    /// `kreg` indices for `state_out` (len = K).
    pub(crate) state_out_kregs: Vec<u8>,
    /// Extra final-iteration outputs `(kreg, outer_exit_reg)`.
    pub(crate) final_extra_kregs: Vec<(u8, RegId)>,
    pub(crate) ops: Vec<FastIntOp>,
    pub(crate) barrett_tables: Vec<VarBarrettTable>,
    pub(crate) mask_tables: Vec<Vec<u32>>,
    pub(crate) unified_barrett_tables: Vec<Vec<(u32, u32, u32)>>,
    pub(crate) plan: Option<FastIntPlan>,
}

#[derive(Debug, Clone)]
pub(crate) struct ParamLoop {
    pub(crate) count: usize,
    pub(crate) init_regs: Vec<RegId>,
    pub(crate) state_in_regs: Vec<RegId>,
    pub(crate) state_out_regs: Vec<RegId>,
    pub(crate) exit_regs: Vec<RegId>,
    pub(crate) final_extras: Vec<(RegId, RegId)>,
    pub(crate) body: Vec<Stmt>,
    pub(crate) param_ints: Vec<i32>,
    pub(crate) int_param_cols: usize,
    pub(crate) param_reals: Vec<f64>,
    pub(crate) real_param_cols: usize,
    pub(crate) param_ops: Vec<u8>,
    pub(crate) op_param_cols: usize,
    pub(crate) body_base_ps_ops: usize,
    pub(crate) body_max_ps_ops: usize,
    pub(crate) body_peak_stack: usize,
    pub(crate) fast_int_kernel: Option<FastIntKernel>,
}

#[derive(Debug, Clone)]
pub(crate) enum Stmt {
    Op {
        dst: RegId,
        op: RegOp,
    },
    IfElse {
        cond: RegId,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
        merges: Vec<(RegId, RegId, RegId)>,
        then_ps_ops: usize,
        else_ps_ops: usize,
        then_peak_stack: usize,
        else_peak_stack: usize,
    },
    RepeatLoop(Box<RepeatLoop>),
    ParamLoop(Box<ParamLoop>),
}

/// Summary statistics of a compiled Type 4 PostScript function (useful for diagnostics & tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileStats {
    pub is_compiled: bool,
    pub num_regs: usize,
    pub num_repeat_loops: usize,
    pub num_param_loops: usize,
    pub num_fast_int_kernels: usize,
    pub num_linear_counters: usize,
    pub max_ps_ops: usize,
    pub max_ps_stack: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct CompiledFn {
    pub(crate) num_inputs: usize,
    pub(crate) output_regs: Vec<(RegId, RegType)>,
    pub(crate) reg_types: Vec<RegType>,
    pub(crate) body: Vec<Stmt>,
    /// Base PS ops outside `IfElse` / loops in top-level body.
    pub(crate) base_ps_ops: usize,
    /// Worst-case PS ops across all paths in the entire function.
    pub(crate) max_ps_ops: usize,
    /// Worst-case PS operand stack depth across all paths in the entire function.
    pub(crate) max_ps_stack: usize,
    /// Top-level peak stack outside loops/branches.
    pub(crate) base_peak_stack: usize,
    /// True if this function contains at least one `ParamLoop` with a `FastIntKernel`
    /// (enables 64-wide NEON loop-vectorized batching in `eval_batch`).
    pub(crate) has_fast_int_kernel: bool,
    /// Bitmask of function inputs (`0..64`) for which Pass 1 canonicalized `AddR(NegSubR(b, a), in_i)`
    /// into `AddR(SubR(a, b), in_i)`. Bit-exact for ALL finite inputs except `-0.0`; if a masked
    /// clamped input is literally `-0.0`, runtime cleanly falls back to the reference interpreter.
    pub(crate) non_neg_zero_input_mask: u64,
    /// True if a folded loop merged iterations with differing exact PS op counts (e.g. `1 copy` vs `dup`).
    /// When `budget.max_ps_ops < max_ps_ops`, scalar evaluation falls back to reference VM for exact budgeting.
    pub(crate) has_varying_ps_ops: bool,
}

#[derive(Debug, Clone)]
pub(crate) enum CompiledProgram {
    Compiled(Box<CompiledFn>),
    Fallback,
}

impl CompiledProgram {
    /// Compiles a parsed `PsProgram` through all five optimization passes.
    pub(crate) fn compile(
        program: &PsProgram,
        domain: &[(f64, f64)],
        range: &[(f64, f64)],
    ) -> Self {
        let Some(p1) = pass1_lower(program, domain, range) else {
            return Self::Fallback;
        };
        let mut compiled = pass2_fold_and_compact_fn(p1);
        pass3_analyze_repeat_loops(&mut compiled);
        pass4_specialize(&mut compiled, domain);
        pass5_allocate_registers(&mut compiled);
        compiled.has_fast_int_kernel = body_has_fast_int_kernel(&compiled.body);
        Self::Compiled(Box::new(compiled))
    }

    /// Returns diagnostic statistics for the compiled program.
    pub(crate) fn stats(&self) -> CompileStats {
        match self {
            Self::Fallback => CompileStats {
                is_compiled: false,
                num_regs: 0,
                num_repeat_loops: 0,
                num_param_loops: 0,
                num_fast_int_kernels: 0,
                num_linear_counters: 0,
                max_ps_ops: 0,
                max_ps_stack: 0,
            },
            Self::Compiled(f) => {
                let mut st = CompileStats {
                    is_compiled: true,
                    num_regs: f.reg_types.len(),
                    num_repeat_loops: 0,
                    num_param_loops: 0,
                    num_fast_int_kernels: 0,
                    num_linear_counters: 0,
                    max_ps_ops: f.max_ps_ops,
                    max_ps_stack: f.max_ps_stack,
                };
                collect_stats(&f.body, &mut st);
                st
            }
        }
    }
}

fn body_has_fast_int_kernel(stmts: &[Stmt]) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::ParamLoop(lp) if lp.fast_int_kernel.is_some() => return true,
            Stmt::IfElse {
                then_body,
                else_body,
                ..
            } => {
                if body_has_fast_int_kernel(then_body) || body_has_fast_int_kernel(else_body) {
                    return true;
                }
            }
            Stmt::RepeatLoop(lp) => {
                if body_has_fast_int_kernel(&lp.body) {
                    return true;
                }
            }
            Stmt::ParamLoop(lp) => {
                if body_has_fast_int_kernel(&lp.body) {
                    return true;
                }
            }
            Stmt::Op { .. } => {}
        }
    }
    false
}

fn collect_stats(stmts: &[Stmt], st: &mut CompileStats) {
    for stmt in stmts {
        match stmt {
            Stmt::Op { .. } => {}
            Stmt::IfElse {
                then_body,
                else_body,
                ..
            } => {
                collect_stats(then_body, st);
                collect_stats(else_body, st);
            }
            Stmt::RepeatLoop(lp) => {
                st.num_repeat_loops += 1;
                st.num_linear_counters += lp.linear_counters.len();
                collect_stats(&lp.body, st);
            }
            Stmt::ParamLoop(lp) => {
                st.num_param_loops += 1;
                if lp.fast_int_kernel.is_some() {
                    st.num_fast_int_kernels += 1;
                }
                collect_stats(&lp.body, st);
            }
        }
    }
}

// ============================================================================
// Exact Barrett / Granlund-Montgomery Constant-Modulus Precomputation
// ============================================================================

/// Computes exact `(magic, shift)` for unsigned division by `p` (`2 <= p <= i32::MAX`)
/// valid for ALL `0 <= x <= 2^31` (covering every `i32` including `i32::MIN.unsigned_abs()`):
/// `floor(x / p) == ((x as u64).wrapping_mul(magic)) >> shift`.
#[inline]
pub(crate) fn compute_barrett(p: u64) -> (u64, u32) {
    debug_assert!((2..=(i32::MAX as u64)).contains(&p));
    let shift = 32 + p.ilog2();
    let pow2 = 1u64 << shift;
    let magic = pow2.div_ceil(p);
    (magic, shift)
}

/// Exact 32-bit Barrett remainder for `0 <= x <= i32::MAX` and non-power-of-two `p` (`magic: u32`).
/// Compiles to ARM64 NEON `umull.2d` + `ushr.2d` + `mls.4s` across `[i32; 8]`!
#[inline]
fn barrett_rem_pos_u32(x: u32, p: u32, magic: u32, shift: u32) -> u32 {
    let q = ((u64::from(x) * u64::from(magic)) >> shift) as u32;
    x.wrapping_sub(q.wrapping_mul(p))
}

#[inline]
fn barrett_rem_signed_i32(x: i32, p: u32, magic: u32, shift: u32) -> i32 {
    let ax = x.unsigned_abs();
    let r = if magic == 0 {
        (ax & (p - 1)) as i32
    } else {
        barrett_rem_pos_u32(ax, p, magic, shift) as i32
    };
    if x < 0 { -r } else { r }
}

#[inline]
#[cfg(test)]
fn barrett_rem_pos(x: u64, p: u64, magic: u64, shift: u32) -> u64 {
    let q = x.wrapping_mul(magic) >> shift;
    x.wrapping_sub(q.wrapping_mul(p))
}

#[inline]
#[cfg(test)]
fn barrett_rem_signed(x: i64, p: u64, magic: u64, shift: u32) -> i64 {
    let ax = x.unsigned_abs();
    let r = barrett_rem_pos(ax, p, magic, shift) as i64;
    if x < 0 { -r } else { r }
}

// ============================================================================
// Pass 1: Symbolic Stack-to-Register Lowering & Exact Algebraic Canonicalization
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct SymSlot {
    reg: Option<RegId>,
    ty: RegType,
    konst: Option<ConstVal>,
}

/// Statement accompanied by exact PS op-count and peak-stack metadata during Pass 1/2.
#[derive(Debug, Clone)]
struct MetaStmt {
    stmt: Stmt,
    ps_ops: usize,
    max_ps_ops: usize,
    peak_stack: usize,
}

struct LoweredBlock {
    stmts: Vec<MetaStmt>,
    trailing_ops: usize,
    trailing_peak: usize,
    total_base_ops: usize,
    total_max_ops: usize,
    max_peak_stack: usize,
}

struct LowerCtx {
    num_inputs: usize,
    remaining_instructions: usize,
    reg_types: Vec<RegType>,
    /// Defining `RegOp` for each `RegId` (for local peephole canonicalization).
    def_ops: Vec<Option<RegOp>>,
    /// Bitmask of function inputs (`0..64`) assumed non-`-0.0` for `AddR(NegSubR(b, a), in_i)` -> `AddR(SubR(a, b), in_i)`.
    non_neg_zero_input_mask: u64,
}

impl LowerCtx {
    fn new(num_inputs: usize) -> Self {
        Self {
            num_inputs,
            remaining_instructions: MAX_INSTRUCTIONS,
            reg_types: vec![RegType::Real; num_inputs],
            def_ops: vec![None; num_inputs],
            non_neg_zero_input_mask: 0,
        }
    }

    #[inline]
    fn is_reg_on_stack(stack: &[SymSlot], r: RegId) -> bool {
        stack.iter().any(|s| s.reg == Some(r))
    }

    #[inline]
    fn replace_last_op(
        &mut self,
        out: &mut [MetaStmt],
        target: RegId,
        new_op: RegOp,
        pending_ops: &mut usize,
        pending_peak: &mut usize,
    ) -> bool {
        if let Some(last) = out.last_mut()
            && let Stmt::Op { dst, op } = &mut last.stmt
            && *dst == target
        {
            *op = new_op;
            self.def_ops[target as usize] = Some(new_op);
            last.ps_ops = last.ps_ops.saturating_add(*pending_ops);
            last.max_ps_ops = last.max_ps_ops.saturating_add(*pending_ops);
            last.peak_stack = last.peak_stack.max(*pending_peak);
            *pending_ops = 0;
            *pending_peak = 0;
            return true;
        }
        false
    }

    #[inline]
    fn alloc_reg(&mut self, ty: RegType, def_op: Option<RegOp>) -> RegId {
        let id = self.reg_types.len() as RegId;
        self.reg_types.push(ty);
        self.def_ops.push(def_op);
        id
    }

    #[inline]
    fn materialize(
        &mut self,
        slot: SymSlot,
        out: &mut Vec<MetaStmt>,
        pending_ops: &mut usize,
        pending_peak: &mut usize,
    ) -> RegId {
        if let Some(r) = slot.reg {
            return r;
        }
        let k = slot.konst.expect("unmaterialized slot must have ConstVal");
        let op = match k {
            ConstVal::Int(i) => RegOp::ConstInt(i),
            ConstVal::Real(r) => RegOp::ConstReal(r),
            ConstVal::Bool(b) => RegOp::ConstBool(b),
        };
        let dst = self.alloc_reg(slot.ty, Some(op));
        out.push(MetaStmt {
            stmt: Stmt::Op { dst, op },
            ps_ops: *pending_ops,
            max_ps_ops: *pending_ops,
            peak_stack: *pending_peak,
        });
        *pending_ops = 0;
        *pending_peak = 0;
        dst
    }

    #[inline]
    fn emit_op(
        &mut self,
        ty: RegType,
        op: RegOp,
        out: &mut Vec<MetaStmt>,
        pending_ops: &mut usize,
        pending_peak: &mut usize,
    ) -> SymSlot {
        let dst = self.alloc_reg(ty, Some(op));
        out.push(MetaStmt {
            stmt: Stmt::Op { dst, op },
            ps_ops: *pending_ops,
            max_ps_ops: *pending_ops,
            peak_stack: *pending_peak,
        });
        *pending_ops = 0;
        *pending_peak = 0;
        SymSlot {
            reg: Some(dst),
            ty,
            konst: None,
        }
    }

    #[inline]
    fn as_real(
        &mut self,
        slot: SymSlot,
        out: &mut Vec<MetaStmt>,
        pending_ops: &mut usize,
        pending_peak: &mut usize,
    ) -> Option<RegId> {
        match slot.ty {
            RegType::Real => Some(self.materialize(slot, out, pending_ops, pending_peak)),
            RegType::Int => {
                if let Some(ConstVal::Int(i)) = slot.konst {
                    let real_slot = SymSlot {
                        reg: None,
                        ty: RegType::Real,
                        konst: Some(ConstVal::Real(f64::from(i))),
                    };
                    Some(self.materialize(real_slot, out, pending_ops, pending_peak))
                } else {
                    let r = self.materialize(slot, out, pending_ops, pending_peak);
                    let promoted = self.emit_op(
                        RegType::Real,
                        RegOp::IntToReal(r),
                        out,
                        pending_ops,
                        pending_peak,
                    );
                    promoted.reg
                }
            }
            RegType::Bool => None,
        }
    }

    fn lower_block(
        &mut self,
        instrs: &[PsInstr],
        stack: &mut Vec<SymSlot>,
    ) -> Option<LoweredBlock> {
        // PsProgram can be constructed or edited independently of the parser.
        // Charge each block before reserving its IR, including nested branches.
        self.remaining_instructions = self.remaining_instructions.checked_sub(instrs.len())?;
        let mut out: Vec<MetaStmt> = Vec::with_capacity(instrs.len());
        let mut pending_ops: usize = 0;
        let mut pending_peak: usize = stack.len();
        let mut max_peak_stack: usize = stack.len();
        let mut total_base_ops: usize = 0;
        let mut total_max_ops: usize = 0;

        for instr in instrs {
            pending_ops = pending_ops.saturating_add(1);
            total_base_ops = total_base_ops.saturating_add(1);
            total_max_ops = total_max_ops.saturating_add(1);

            match instr {
                PsInstr::PushInt(i) => {
                    if stack.len() >= MAX_COMPILE_STACK {
                        return None;
                    }
                    stack.push(SymSlot {
                        reg: None,
                        ty: RegType::Int,
                        konst: Some(ConstVal::Int(*i)),
                    });
                    let d = stack.len();
                    pending_peak = pending_peak.max(d);
                    max_peak_stack = max_peak_stack.max(d);
                }
                PsInstr::PushReal(r) => {
                    if stack.len() >= MAX_COMPILE_STACK {
                        return None;
                    }
                    stack.push(SymSlot {
                        reg: None,
                        ty: RegType::Real,
                        konst: Some(ConstVal::Real(*r)),
                    });
                    let d = stack.len();
                    pending_peak = pending_peak.max(d);
                    max_peak_stack = max_peak_stack.max(d);
                }
                PsInstr::PushBool(b) => {
                    if stack.len() >= MAX_COMPILE_STACK {
                        return None;
                    }
                    stack.push(SymSlot {
                        reg: None,
                        ty: RegType::Bool,
                        konst: Some(ConstVal::Bool(*b)),
                    });
                    let d = stack.len();
                    pending_peak = pending_peak.max(d);
                    max_peak_stack = max_peak_stack.max(d);
                }
                PsInstr::If(then_branch) => {
                    self.lower_if_else(
                        then_branch,
                        &[],
                        stack,
                        &mut out,
                        &mut pending_ops,
                        &mut pending_peak,
                        &mut total_base_ops,
                        &mut total_max_ops,
                        &mut max_peak_stack,
                    )?;
                }
                PsInstr::IfElse {
                    then_branch,
                    else_branch,
                } => {
                    self.lower_if_else(
                        then_branch,
                        else_branch,
                        stack,
                        &mut out,
                        &mut pending_ops,
                        &mut pending_peak,
                        &mut total_base_ops,
                        &mut total_max_ops,
                        &mut max_peak_stack,
                    )?;
                }
                PsInstr::Op(op) => {
                    self.lower_op(
                        *op,
                        stack,
                        &mut out,
                        &mut pending_ops,
                        &mut pending_peak,
                        &mut total_base_ops,
                        &mut total_max_ops,
                        &mut max_peak_stack,
                    )?;
                }
            }
        }

        Some(LoweredBlock {
            stmts: out,
            trailing_ops: pending_ops,
            trailing_peak: pending_peak,
            total_base_ops,
            total_max_ops,
            max_peak_stack,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_if_else(
        &mut self,
        then_branch: &[PsInstr],
        else_branch: &[PsInstr],
        stack: &mut Vec<SymSlot>,
        out: &mut Vec<MetaStmt>,
        pending_ops: &mut usize,
        pending_peak: &mut usize,
        total_base_ops: &mut usize,
        total_max_ops: &mut usize,
        max_peak_stack: &mut usize,
    ) -> Option<()> {
        let cond_slot = stack.pop()?;
        if cond_slot.ty != RegType::Bool {
            return None;
        }

        // Constant-fold statically known branch condition!
        if let Some(ConstVal::Bool(b)) = cond_slot.konst {
            let taken = if b { then_branch } else { else_branch };
            let sub = self.lower_block(taken, stack)?;
            *total_base_ops = total_base_ops.saturating_add(sub.total_base_ops);
            *total_max_ops = total_max_ops.saturating_add(sub.total_max_ops);
            *max_peak_stack = (*max_peak_stack).max(sub.max_peak_stack);
            if let Some(first) = sub.stmts.first() {
                let mut first_owned = first.clone();
                first_owned.ps_ops = first_owned.ps_ops.saturating_add(*pending_ops);
                first_owned.max_ps_ops = first_owned.max_ps_ops.saturating_add(*pending_ops);
                first_owned.peak_stack = first_owned.peak_stack.max(*pending_peak);
                *pending_ops = sub.trailing_ops;
                *pending_peak = sub.trailing_peak;
                out.push(first_owned);
                out.extend_from_slice(&sub.stmts[1..]);
            } else {
                *pending_ops = pending_ops.saturating_add(sub.trailing_ops);
                *pending_peak = (*pending_peak).max(sub.trailing_peak);
            }
            return Some(());
        }

        let cond_reg = self.materialize(cond_slot, out, pending_ops, pending_peak);

        let pre_stack = stack.clone();
        let mut then_stack = pre_stack.clone();
        let mut else_stack = pre_stack.clone();

        let mut then_lb = self.lower_block(then_branch, &mut then_stack)?;
        let mut else_lb = self.lower_block(else_branch, &mut else_stack)?;

        if then_stack.len() != else_stack.len() {
            // Unbalanced branch stack effect -> fall back to reference stack interpreter.
            return None;
        }

        let mut merges: Vec<(RegId, RegId, RegId)> = Vec::new();
        let mut merged_stack: Vec<SymSlot> = Vec::with_capacity(then_stack.len());
        let mut dummy_ops = 0usize;
        let mut dummy_peak = 0usize;

        for (idx, (&t_slot, &e_slot)) in then_stack.iter().zip(else_stack.iter()).enumerate() {
            // Identical register or identical constant -> no merge needed!
            if t_slot.reg.is_some() && t_slot.reg == e_slot.reg && t_slot.ty == e_slot.ty {
                merged_stack.push(t_slot);
                continue;
            }
            if let (Some(tk), Some(ek)) = (t_slot.konst, e_slot.konst)
                && tk.same_bits(ek)
                && t_slot.ty == e_slot.ty
            {
                merged_stack.push(t_slot);
                continue;
            }

            // One short branch can create a merge for every stack slot.
            self.remaining_instructions = self.remaining_instructions.checked_sub(1)?;
            let merged_ty = match (t_slot.ty, e_slot.ty) {
                (a, b) if a == b => a,
                (RegType::Int, RegType::Real) | (RegType::Real, RegType::Int) => RegType::Real,
                _ => return None,
            };

            // If either side matches an unmaterialized constant from `pre_stack`, materialize it
            // in the parent block so an empty `else` branch stays empty!
            let t_reg = if t_slot.reg.is_none()
                && idx < pre_stack.len()
                && pre_stack[idx].reg.is_none()
                && pre_stack[idx].konst == t_slot.konst
                && merged_ty == t_slot.ty
            {
                self.materialize(t_slot, out, pending_ops, pending_peak)
            } else if merged_ty == RegType::Real && t_slot.ty == RegType::Int {
                self.as_real(t_slot, &mut then_lb.stmts, &mut dummy_ops, &mut dummy_peak)?
            } else {
                self.materialize(t_slot, &mut then_lb.stmts, &mut dummy_ops, &mut dummy_peak)
            };

            let e_reg = if e_slot.reg.is_none()
                && idx < pre_stack.len()
                && pre_stack[idx].reg.is_none()
                && pre_stack[idx].konst == e_slot.konst
                && merged_ty == e_slot.ty
            {
                self.materialize(e_slot, out, pending_ops, pending_peak)
            } else if merged_ty == RegType::Real && e_slot.ty == RegType::Int {
                self.as_real(e_slot, &mut else_lb.stmts, &mut dummy_ops, &mut dummy_peak)?
            } else {
                self.materialize(e_slot, &mut else_lb.stmts, &mut dummy_ops, &mut dummy_peak)
            };

            let dst = self.alloc_reg(merged_ty, None);
            merges.push((t_reg, e_reg, dst));
            merged_stack.push(SymSlot {
                reg: Some(dst),
                ty: merged_ty,
                konst: None,
            });
        }

        let then_stmts: Vec<Stmt> = then_lb.stmts.into_iter().map(|m| m.stmt).collect();
        let else_stmts: Vec<Stmt> = else_lb.stmts.into_iter().map(|m| m.stmt).collect();
        let branch_max_ops = then_lb.total_max_ops.max(else_lb.total_max_ops);
        let branch_peak = then_lb.max_peak_stack.max(else_lb.max_peak_stack);

        *total_max_ops = total_max_ops.saturating_add(branch_max_ops);
        *max_peak_stack = (*max_peak_stack).max(branch_peak);

        let stmt_ps_ops = *pending_ops;
        let stmt_max_ops = stmt_ps_ops.saturating_add(branch_max_ops);
        let stmt_peak = (*pending_peak).max(branch_peak);
        *pending_ops = 0;
        *pending_peak = 0;

        out.push(MetaStmt {
            stmt: Stmt::IfElse {
                cond: cond_reg,
                then_body: then_stmts,
                else_body: else_stmts,
                merges,
                then_ps_ops: then_lb.total_base_ops,
                else_ps_ops: else_lb.total_base_ops,
                then_peak_stack: then_lb.max_peak_stack,
                else_peak_stack: else_lb.max_peak_stack,
            },
            ps_ops: stmt_ps_ops,
            max_ps_ops: stmt_max_ops,
            peak_stack: stmt_peak,
        });

        *stack = merged_stack;
        Some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_op(
        &mut self,
        op: PsOp,
        stack: &mut Vec<SymSlot>,
        out: &mut Vec<MetaStmt>,
        pending_ops: &mut usize,
        pending_peak: &mut usize,
        total_base_ops: &mut usize,
        total_max_ops: &mut usize,
        max_peak_stack: &mut usize,
    ) -> Option<()> {
        match op {
            // ---------------- Stack ops (ZERO runtime instructions!) ----------------
            PsOp::Pop => {
                stack.pop()?;
            }
            PsOp::Dup => {
                if stack.len() >= MAX_COMPILE_STACK {
                    return None;
                }
                let top = *stack.last()?;
                stack.push(top);
                let d = stack.len();
                *pending_peak = (*pending_peak).max(d);
                *max_peak_stack = (*max_peak_stack).max(d);
            }
            PsOp::Exch => {
                let len = stack.len();
                if len < 2 {
                    return None;
                }
                stack.swap(len - 1, len - 2);
            }
            PsOp::Copy => {
                let n_slot = stack.pop()?;
                let ConstVal::Int(n) = n_slot.konst? else {
                    return None;
                };
                if n < 0 {
                    return None;
                }
                let nu = n as usize;
                if nu > stack.len() || stack.len().saturating_add(nu) > MAX_COMPILE_STACK {
                    return None;
                }
                *pending_ops = pending_ops.saturating_add(nu);
                *total_base_ops = total_base_ops.saturating_add(nu);
                *total_max_ops = total_max_ops.saturating_add(nu);
                let start = stack.len() - nu;
                stack.extend_from_within(start..);
                let d = stack.len();
                *pending_peak = (*pending_peak).max(d);
                *max_peak_stack = (*max_peak_stack).max(d);
            }
            PsOp::Index => {
                let idx_slot = stack.pop()?;
                let ConstVal::Int(idx) = idx_slot.konst? else {
                    return None;
                };
                if idx < 0 {
                    return None;
                }
                let iu = idx as usize;
                if iu >= stack.len() || stack.len() >= MAX_COMPILE_STACK {
                    return None;
                }
                let val = stack[stack.len() - 1 - iu];
                stack.push(val);
                let d = stack.len();
                *pending_peak = (*pending_peak).max(d);
                *max_peak_stack = (*max_peak_stack).max(d);
            }
            PsOp::Roll => {
                let j_slot = stack.pop()?;
                let n_slot = stack.pop()?;
                let (Some(ConstVal::Int(j)), Some(ConstVal::Int(n))) = (j_slot.konst, n_slot.konst)
                else {
                    return None;
                };
                if n < 0 {
                    return None;
                }
                let nu = n as usize;
                if nu > stack.len() {
                    return None;
                }
                if nu > 1 {
                    *pending_ops = pending_ops.saturating_add(nu);
                    *total_base_ops = total_base_ops.saturating_add(nu);
                    *total_max_ops = total_max_ops.saturating_add(nu);
                    let shift = i64::from(j).rem_euclid(nu as i64) as usize;
                    if shift != 0 {
                        let start = stack.len() - nu;
                        stack[start..].rotate_right(shift);
                    }
                }
            }

            // ---------------- Arithmetic ----------------
            PsOp::Abs => {
                let a = stack.pop()?;
                match a.ty {
                    RegType::Int => {
                        if let Some(ConstVal::Int(i)) = a.konst {
                            let c = match i.checked_abs() {
                                Some(r) => ConstVal::Int(r),
                                None => ConstVal::Real(f64::from(i).abs()),
                            };
                            stack.push(SymSlot {
                                reg: None,
                                ty: c.reg_type(),
                                konst: Some(c),
                            });
                        } else {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            let s = self.emit_op(
                                RegType::Int,
                                RegOp::AbsIGuard(ar),
                                out,
                                pending_ops,
                                pending_peak,
                            );
                            stack.push(s);
                        }
                    }
                    RegType::Real => {
                        if let Some(ConstVal::Real(r)) = a.konst {
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Real,
                                konst: Some(ConstVal::Real(r.abs())),
                            });
                        } else {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            // Exact IEEE-754 algebraic canonicalizations (all Real values in
                            // Type 4 PS are strictly finite, so no NaNs):
                            // 1) AbsR(AbsR(x)) == AbsR(x)
                            // 2) AbsR(NegR(x)) == AbsR(x)
                            // 3) AbsR(NegSubR(x, y)) == AbsR(SubR(min(x, y), max(x, y)))
                            // 4) AbsR(SubR(x, y))    == AbsR(SubR(min(x, y), max(x, y)))
                            // Proof for (3) & (4): for all finite x, y under IEEE-754
                            // round-to-nearest-even, (x - y) == -(y - x) when x != y (same
                            // magnitude, opposite sign bit), and when x == y both |x - y| and
                            // |y - x| are +0.0 (bit pattern 0x0). Overflow to ±inf is also
                            // symmetric in magnitude, so SubR finiteness checks match identically.
                            match self.def_ops[ar as usize] {
                                Some(RegOp::AbsR(_)) => {
                                    stack.push(SymSlot {
                                        reg: Some(ar),
                                        ty: RegType::Real,
                                        konst: None,
                                    });
                                }
                                Some(RegOp::NegR(inner)) => {
                                    if !Self::is_reg_on_stack(stack, ar)
                                        && self.replace_last_op(
                                            out,
                                            ar,
                                            RegOp::AbsR(inner),
                                            pending_ops,
                                            pending_peak,
                                        )
                                    {
                                        stack.push(SymSlot {
                                            reg: Some(ar),
                                            ty: RegType::Real,
                                            konst: None,
                                        });
                                    } else {
                                        let s = self.emit_op(
                                            RegType::Real,
                                            RegOp::AbsR(inner),
                                            out,
                                            pending_ops,
                                            pending_peak,
                                        );
                                        stack.push(s);
                                    }
                                }
                                Some(RegOp::NegSubR(x, y)) => {
                                    let canon = RegOp::SubR(x.min(y), x.max(y));
                                    if !Self::is_reg_on_stack(stack, ar)
                                        && let Some(last) = out.last_mut()
                                        && let Stmt::Op { dst, op } = &mut last.stmt
                                        && *dst == ar
                                    {
                                        *op = canon;
                                        self.def_ops[ar as usize] = Some(canon);
                                    }
                                    let s = self.emit_op(
                                        RegType::Real,
                                        RegOp::AbsR(ar),
                                        out,
                                        pending_ops,
                                        pending_peak,
                                    );
                                    stack.push(s);
                                }
                                Some(RegOp::SubR(x, y)) => {
                                    if x > y
                                        && !Self::is_reg_on_stack(stack, ar)
                                        && let Some(last) = out.last_mut()
                                        && let Stmt::Op { dst, op } = &mut last.stmt
                                        && *dst == ar
                                    {
                                        let canon = RegOp::SubR(y, x);
                                        *op = canon;
                                        self.def_ops[ar as usize] = Some(canon);
                                    }
                                    let s = self.emit_op(
                                        RegType::Real,
                                        RegOp::AbsR(ar),
                                        out,
                                        pending_ops,
                                        pending_peak,
                                    );
                                    stack.push(s);
                                }
                                _ => {
                                    let s = self.emit_op(
                                        RegType::Real,
                                        RegOp::AbsR(ar),
                                        out,
                                        pending_ops,
                                        pending_peak,
                                    );
                                    stack.push(s);
                                }
                            }
                        }
                    }
                    RegType::Bool => return None,
                }
            }
            PsOp::Neg => {
                let a = stack.pop()?;
                match a.ty {
                    RegType::Int => {
                        if let Some(ConstVal::Int(i)) = a.konst {
                            let c = match i.checked_neg() {
                                Some(r) => ConstVal::Int(r),
                                None => ConstVal::Real(-f64::from(i)),
                            };
                            stack.push(SymSlot {
                                reg: None,
                                ty: c.reg_type(),
                                konst: Some(c),
                            });
                        } else {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            let s = self.emit_op(
                                RegType::Int,
                                RegOp::NegIGuard(ar),
                                out,
                                pending_ops,
                                pending_peak,
                            );
                            stack.push(s);
                        }
                    }
                    RegType::Real => {
                        if let Some(ConstVal::Real(r)) = a.konst {
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Real,
                                konst: Some(ConstVal::Real(-r)),
                            });
                        } else {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            // Exact IEEE-754 algebraic canonicalizations:
                            // 1) NegR(NegR(x)) == x (bit-identical including ±0.0)
                            // 2) NegR(SubR(x, y)) -> fused NegSubR(x, y) (bit-identical including -0.0)
                            if let Some(RegOp::NegR(inner)) = self.def_ops[ar as usize] {
                                stack.push(SymSlot {
                                    reg: Some(inner),
                                    ty: RegType::Real,
                                    konst: None,
                                });
                            } else if let Some(RegOp::SubR(x, y)) = self.def_ops[ar as usize] {
                                if !Self::is_reg_on_stack(stack, ar)
                                    && self.replace_last_op(
                                        out,
                                        ar,
                                        RegOp::NegSubR(x, y),
                                        pending_ops,
                                        pending_peak,
                                    )
                                {
                                    stack.push(SymSlot {
                                        reg: Some(ar),
                                        ty: RegType::Real,
                                        konst: None,
                                    });
                                } else {
                                    let s = self.emit_op(
                                        RegType::Real,
                                        RegOp::NegSubR(x, y),
                                        out,
                                        pending_ops,
                                        pending_peak,
                                    );
                                    stack.push(s);
                                }
                            } else {
                                let s = self.emit_op(
                                    RegType::Real,
                                    RegOp::NegR(ar),
                                    out,
                                    pending_ops,
                                    pending_peak,
                                );
                                stack.push(s);
                            }
                        }
                    }
                    RegType::Bool => return None,
                }
            }
            PsOp::Add => {
                let mut b = stack.pop()?;
                let mut a = stack.pop()?;
                if a.ty == RegType::Bool || b.ty == RegType::Bool {
                    return None;
                }
                if a.ty == RegType::Int && b.ty == RegType::Int {
                    if let (Some(ConstVal::Int(x)), Some(ConstVal::Int(y))) = (a.konst, b.konst) {
                        let c = match x.checked_add(y) {
                            Some(r) => ConstVal::Int(r),
                            None => ConstVal::Real(f64::from(x) + f64::from(y)),
                        };
                        stack.push(SymSlot {
                            reg: None,
                            ty: c.reg_type(),
                            konst: Some(c),
                        });
                    } else {
                        // Commutative canonicalization: place unmaterialized constant on RHS.
                        if a.konst.is_some() && b.konst.is_none() {
                            std::mem::swap(&mut a, &mut b);
                        }
                        if let Some(ConstVal::Int(imm)) = b.konst {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            let s = self.emit_op(
                                RegType::Int,
                                RegOp::BinConstIGuard {
                                    kind: VarBinOpKind::AddI,
                                    a: ar,
                                    imm,
                                },
                                out,
                                pending_ops,
                                pending_peak,
                            );
                            stack.push(s);
                        } else {
                            let mut ar = self.materialize(a, out, pending_ops, pending_peak);
                            let mut br = self.materialize(b, out, pending_ops, pending_peak);
                            if ar > br {
                                std::mem::swap(&mut ar, &mut br);
                            }
                            let s = self.emit_op(
                                RegType::Int,
                                RegOp::AddIGuard(ar, br),
                                out,
                                pending_ops,
                                pending_peak,
                            );
                            stack.push(s);
                        }
                    }
                } else {
                    if let (Some(ka), Some(kb)) = (const_as_f64(a.konst), const_as_f64(b.konst)) {
                        let v = ka + kb;
                        if v.is_finite() {
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Real,
                                konst: Some(ConstVal::Real(v)),
                            });
                            return Some(());
                        }
                    }
                    // Commutative canonicalization: place unmaterialized constant on RHS.
                    if a.konst.is_some() && b.konst.is_none() {
                        std::mem::swap(&mut a, &mut b);
                    }
                    // Exact IEEE-754: `AddR(NegSubR(x, y), c)` == `AddR(SubR(y, x), c)` for ALL finite
                    // `x, y, c` whenever `c` is not `-0.0` (verified at entry for masked input regs).
                    for (ns_cand, c_cand) in [(a, b), (b, a)] {
                        if ns_cand.ty == RegType::Real
                            && let Some(ns_r) = ns_cand.reg
                            && let Some(RegOp::NegSubR(x, y)) = self.def_ops[ns_r as usize]
                            && !Self::is_reg_on_stack(stack, ns_r)
                            && let Some(last) = out.last_mut()
                            && let Stmt::Op { dst, op } = &mut last.stmt
                            && *dst == ns_r
                        {
                            let ok = if let Some(v) = const_as_f64(c_cand.konst) {
                                v.to_bits() != (-0.0_f64).to_bits()
                            } else if let Some(cr) = c_cand.reg
                                && (cr as usize) < self.num_inputs
                                && (cr as usize) < 64
                            {
                                self.non_neg_zero_input_mask |= 1u64 << cr;
                                true
                            } else {
                                false
                            };
                            if ok {
                                *op = RegOp::SubR(y, x);
                                self.def_ops[ns_r as usize] = Some(RegOp::SubR(y, x));
                                break;
                            }
                        }
                    }
                    let mut ar = self.as_real(a, out, pending_ops, pending_peak)?;
                    // Exact IEEE-754: AddR(x, NegR(y)) == SubR(x, y)
                    if b.ty == RegType::Real
                        && let Some(br_existing) = b.reg
                        && let Some(RegOp::NegR(y)) = self.def_ops[br_existing as usize]
                    {
                        let s = self.emit_op(
                            RegType::Real,
                            RegOp::SubR(ar, y),
                            out,
                            pending_ops,
                            pending_peak,
                        );
                        stack.push(s);
                        return Some(());
                    }
                    let mut br = self.as_real(b, out, pending_ops, pending_peak)?;
                    if ar > br {
                        std::mem::swap(&mut ar, &mut br);
                    }
                    let s = self.emit_op(
                        RegType::Real,
                        RegOp::AddR(ar, br),
                        out,
                        pending_ops,
                        pending_peak,
                    );
                    stack.push(s);
                }
            }
            PsOp::Sub => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                if a.ty == RegType::Bool || b.ty == RegType::Bool {
                    return None;
                }
                if a.ty == RegType::Int && b.ty == RegType::Int {
                    if let (Some(ConstVal::Int(x)), Some(ConstVal::Int(y))) = (a.konst, b.konst) {
                        let c = match x.checked_sub(y) {
                            Some(r) => ConstVal::Int(r),
                            None => ConstVal::Real(f64::from(x) - f64::from(y)),
                        };
                        stack.push(SymSlot {
                            reg: None,
                            ty: c.reg_type(),
                            konst: Some(c),
                        });
                    } else if let Some(ConstVal::Int(c)) = b.konst {
                        let ar = self.materialize(a, out, pending_ops, pending_peak);
                        let rop = if c != i32::MIN && c < 0 {
                            // Exact canonicalization: `x - (-c)` -> `x + c`
                            RegOp::BinConstIGuard {
                                kind: VarBinOpKind::AddI,
                                a: ar,
                                imm: -c,
                            }
                        } else {
                            RegOp::BinConstIGuard {
                                kind: VarBinOpKind::SubI,
                                a: ar,
                                imm: c,
                            }
                        };
                        let s = self.emit_op(RegType::Int, rop, out, pending_ops, pending_peak);
                        stack.push(s);
                    } else {
                        let ar = self.materialize(a, out, pending_ops, pending_peak);
                        let br = self.materialize(b, out, pending_ops, pending_peak);
                        let s = self.emit_op(
                            RegType::Int,
                            RegOp::SubIGuard(ar, br),
                            out,
                            pending_ops,
                            pending_peak,
                        );
                        stack.push(s);
                    }
                } else {
                    if let (Some(ka), Some(kb)) = (const_as_f64(a.konst), const_as_f64(b.konst)) {
                        let v = ka - kb;
                        if v.is_finite() {
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Real,
                                konst: Some(ConstVal::Real(v)),
                            });
                            return Some(());
                        }
                    }
                    // Exact IEEE-754: `(-0.0) - x` == `-x` (bit-identical for all finite x).
                    if let Some(ka) = const_as_f64(a.konst)
                        && ka.to_bits() == (-0.0_f64).to_bits()
                    {
                        let br = self.as_real(b, out, pending_ops, pending_peak)?;
                        let s = self.emit_op(
                            RegType::Real,
                            RegOp::NegR(br),
                            out,
                            pending_ops,
                            pending_peak,
                        );
                        stack.push(s);
                        return Some(());
                    }
                    // Exact IEEE-754: `x - (-c)` == `x + c` (including `-1.0 sub` -> `+ 1.0`).
                    if let Some(kb) = const_as_f64(b.konst)
                        && kb.is_sign_negative()
                    {
                        let mut ar = self.as_real(a, out, pending_ops, pending_peak)?;
                        let pos_slot = SymSlot {
                            reg: None,
                            ty: RegType::Real,
                            konst: Some(ConstVal::Real(-kb)),
                        };
                        let mut cr = self.materialize(pos_slot, out, pending_ops, pending_peak);
                        if ar > cr {
                            std::mem::swap(&mut ar, &mut cr);
                        }
                        let s = self.emit_op(
                            RegType::Real,
                            RegOp::AddR(ar, cr),
                            out,
                            pending_ops,
                            pending_peak,
                        );
                        stack.push(s);
                        return Some(());
                    }
                    // Exact IEEE-754: `x - (-y)` == `x + y`.
                    if b.ty == RegType::Real
                        && let Some(br_existing) = b.reg
                        && let Some(RegOp::NegR(y)) = self.def_ops[br_existing as usize]
                    {
                        let mut ar = self.as_real(a, out, pending_ops, pending_peak)?;
                        let mut yr = y;
                        if ar > yr {
                            std::mem::swap(&mut ar, &mut yr);
                        }
                        let s = self.emit_op(
                            RegType::Real,
                            RegOp::AddR(ar, yr),
                            out,
                            pending_ops,
                            pending_peak,
                        );
                        stack.push(s);
                        return Some(());
                    }
                    let ar = self.as_real(a, out, pending_ops, pending_peak)?;
                    let br = self.as_real(b, out, pending_ops, pending_peak)?;
                    let s = self.emit_op(
                        RegType::Real,
                        RegOp::SubR(ar, br),
                        out,
                        pending_ops,
                        pending_peak,
                    );
                    stack.push(s);
                }
            }
            PsOp::Mul => {
                let mut b = stack.pop()?;
                let mut a = stack.pop()?;
                if a.ty == RegType::Bool || b.ty == RegType::Bool {
                    return None;
                }
                if a.ty == RegType::Int && b.ty == RegType::Int {
                    if let (Some(ConstVal::Int(x)), Some(ConstVal::Int(y))) = (a.konst, b.konst) {
                        let c = match x.checked_mul(y) {
                            Some(r) => ConstVal::Int(r),
                            None => ConstVal::Real(f64::from(x) * f64::from(y)),
                        };
                        stack.push(SymSlot {
                            reg: None,
                            ty: c.reg_type(),
                            konst: Some(c),
                        });
                    } else {
                        if a.konst.is_some() && b.konst.is_none() {
                            std::mem::swap(&mut a, &mut b);
                        }
                        if let Some(ConstVal::Int(imm)) = b.konst {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            let s = self.emit_op(
                                RegType::Int,
                                RegOp::BinConstIGuard {
                                    kind: VarBinOpKind::MulI,
                                    a: ar,
                                    imm,
                                },
                                out,
                                pending_ops,
                                pending_peak,
                            );
                            stack.push(s);
                        } else {
                            let mut ar = self.materialize(a, out, pending_ops, pending_peak);
                            let mut br = self.materialize(b, out, pending_ops, pending_peak);
                            if ar > br {
                                std::mem::swap(&mut ar, &mut br);
                            }
                            let s = self.emit_op(
                                RegType::Int,
                                RegOp::MulIGuard(ar, br),
                                out,
                                pending_ops,
                                pending_peak,
                            );
                            stack.push(s);
                        }
                    }
                } else {
                    if let (Some(ka), Some(kb)) = (const_as_f64(a.konst), const_as_f64(b.konst)) {
                        let v = ka * kb;
                        if v.is_finite() {
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Real,
                                konst: Some(ConstVal::Real(v)),
                            });
                            return Some(());
                        }
                    }
                    if a.konst.is_some() && b.konst.is_none() {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let mut ar = self.as_real(a, out, pending_ops, pending_peak)?;
                    let mut br = self.as_real(b, out, pending_ops, pending_peak)?;
                    if ar > br {
                        std::mem::swap(&mut ar, &mut br);
                    }
                    let s = self.emit_op(
                        RegType::Real,
                        RegOp::MulR(ar, br),
                        out,
                        pending_ops,
                        pending_peak,
                    );
                    stack.push(s);
                }
            }
            PsOp::Div => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                if let (Some(ka), Some(kb)) = (const_as_f64(a.konst), const_as_f64(b.konst))
                    && kb != 0.0
                {
                    let v = ka / kb;
                    if v.is_finite() {
                        stack.push(SymSlot {
                            reg: None,
                            ty: RegType::Real,
                            konst: Some(ConstVal::Real(v)),
                        });
                        return Some(());
                    }
                }
                let ar = self.as_real(a, out, pending_ops, pending_peak)?;
                let br = self.as_real(b, out, pending_ops, pending_peak)?;
                let s = self.emit_op(
                    RegType::Real,
                    RegOp::DivR(ar, br),
                    out,
                    pending_ops,
                    pending_peak,
                );
                stack.push(s);
            }
            PsOp::Idiv => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                if a.ty != RegType::Int || b.ty != RegType::Int {
                    return None;
                }
                if let (Some(ConstVal::Int(x)), Some(ConstVal::Int(y))) = (a.konst, b.konst)
                    && y != 0
                    && let Some(q) = x.checked_div(y)
                {
                    stack.push(SymSlot {
                        reg: None,
                        ty: RegType::Int,
                        konst: Some(ConstVal::Int(q)),
                    });
                    return Some(());
                }
                let ar = self.materialize(a, out, pending_ops, pending_peak);
                if let Some(ConstVal::Int(imm)) = b.konst {
                    let s = self.emit_op(
                        RegType::Int,
                        RegOp::BinConstIGuard {
                            kind: VarBinOpKind::IdivI,
                            a: ar,
                            imm,
                        },
                        out,
                        pending_ops,
                        pending_peak,
                    );
                    stack.push(s);
                } else {
                    let br = self.materialize(b, out, pending_ops, pending_peak);
                    let s = self.emit_op(
                        RegType::Int,
                        RegOp::IdivI(ar, br),
                        out,
                        pending_ops,
                        pending_peak,
                    );
                    stack.push(s);
                }
            }
            PsOp::Mod => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                if a.ty != RegType::Int || b.ty != RegType::Int {
                    return None;
                }
                if let (Some(ConstVal::Int(x)), Some(ConstVal::Int(y))) = (a.konst, b.konst)
                    && y != 0
                {
                    let r = if x == i32::MIN && y == -1 { 0 } else { x % y };
                    stack.push(SymSlot {
                        reg: None,
                        ty: RegType::Int,
                        konst: Some(ConstVal::Int(r)),
                    });
                    return Some(());
                }
                let ar = self.materialize(a, out, pending_ops, pending_peak);
                if let Some(ConstVal::Int(imm)) = b.konst {
                    let s = self.emit_op(
                        RegType::Int,
                        RegOp::BinConstIGuard {
                            kind: VarBinOpKind::ModI,
                            a: ar,
                            imm,
                        },
                        out,
                        pending_ops,
                        pending_peak,
                    );
                    stack.push(s);
                } else {
                    let br = self.materialize(b, out, pending_ops, pending_peak);
                    let s = self.emit_op(
                        RegType::Int,
                        RegOp::ModI(ar, br),
                        out,
                        pending_ops,
                        pending_peak,
                    );
                    stack.push(s);
                }
            }
            PsOp::Atan => {
                let den = stack.pop()?;
                let num = stack.pop()?;
                if let (Some(kn), Some(kd)) = (const_as_f64(num.konst), const_as_f64(den.konst))
                    && let Ok(v) = ps_atan(kn, kd)
                {
                    stack.push(SymSlot {
                        reg: None,
                        ty: RegType::Real,
                        konst: Some(ConstVal::Real(v)),
                    });
                    return Some(());
                }
                let nr = self.as_real(num, out, pending_ops, pending_peak)?;
                let dr = self.as_real(den, out, pending_ops, pending_peak)?;
                let s = self.emit_op(
                    RegType::Real,
                    RegOp::AtanDeg(nr, dr),
                    out,
                    pending_ops,
                    pending_peak,
                );
                stack.push(s);
            }
            PsOp::Sin => {
                let a = stack.pop()?;
                if let Some(ka) = const_as_f64(a.konst) {
                    let v = ps_sin(ka);
                    if v.is_finite() {
                        stack.push(SymSlot {
                            reg: None,
                            ty: RegType::Real,
                            konst: Some(ConstVal::Real(v)),
                        });
                        return Some(());
                    }
                }
                let ar = self.as_real(a, out, pending_ops, pending_peak)?;
                let s = self.emit_op(
                    RegType::Real,
                    RegOp::SinDeg(ar),
                    out,
                    pending_ops,
                    pending_peak,
                );
                stack.push(s);
            }
            PsOp::Cos => {
                let a = stack.pop()?;
                if let Some(ka) = const_as_f64(a.konst) {
                    let v = ps_cos(ka);
                    if v.is_finite() {
                        stack.push(SymSlot {
                            reg: None,
                            ty: RegType::Real,
                            konst: Some(ConstVal::Real(v)),
                        });
                        return Some(());
                    }
                }
                let ar = self.as_real(a, out, pending_ops, pending_peak)?;
                let s = self.emit_op(
                    RegType::Real,
                    RegOp::CosDeg(ar),
                    out,
                    pending_ops,
                    pending_peak,
                );
                stack.push(s);
            }
            PsOp::Ceiling | PsOp::Floor | PsOp::Round | PsOp::Truncate => {
                let a = stack.pop()?;
                match a.ty {
                    RegType::Int => stack.push(a),
                    RegType::Real => {
                        if let Some(ConstVal::Real(r)) = a.konst {
                            let v = match op {
                                PsOp::Ceiling => r.ceil(),
                                PsOp::Floor => r.floor(),
                                PsOp::Round => ps_round(r),
                                PsOp::Truncate => r.trunc(),
                                _ => unreachable!(),
                            };
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Real,
                                konst: Some(ConstVal::Real(v)),
                            });
                        } else {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            let rop = match op {
                                PsOp::Ceiling => RegOp::CeilR(ar),
                                PsOp::Floor => RegOp::FloorR(ar),
                                PsOp::Round => RegOp::RoundR(ar),
                                PsOp::Truncate => RegOp::TruncR(ar),
                                _ => unreachable!(),
                            };
                            let s =
                                self.emit_op(RegType::Real, rop, out, pending_ops, pending_peak);
                            stack.push(s);
                        }
                    }
                    RegType::Bool => return None,
                }
            }
            PsOp::Cvi => {
                let a = stack.pop()?;
                match a.ty {
                    RegType::Int => stack.push(a),
                    RegType::Real => {
                        if let Some(ConstVal::Real(r)) = a.konst {
                            let t = r.trunc();
                            if t.is_finite() && t >= f64::from(i32::MIN) && t <= f64::from(i32::MAX)
                            {
                                stack.push(SymSlot {
                                    reg: None,
                                    ty: RegType::Int,
                                    konst: Some(ConstVal::Int(t as i32)),
                                });
                                return Some(());
                            }
                        }
                        let ar = self.materialize(a, out, pending_ops, pending_peak);
                        let s = self.emit_op(
                            RegType::Int,
                            RegOp::CviR(ar),
                            out,
                            pending_ops,
                            pending_peak,
                        );
                        stack.push(s);
                    }
                    RegType::Bool => return None,
                }
            }
            PsOp::Cvr => {
                let a = stack.pop()?;
                match a.ty {
                    RegType::Real => stack.push(a),
                    RegType::Int => {
                        if let Some(ConstVal::Int(i)) = a.konst {
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Real,
                                konst: Some(ConstVal::Real(f64::from(i))),
                            });
                        } else {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            let s = self.emit_op(
                                RegType::Real,
                                RegOp::IntToReal(ar),
                                out,
                                pending_ops,
                                pending_peak,
                            );
                            stack.push(s);
                        }
                    }
                    RegType::Bool => return None,
                }
            }
            PsOp::Exp => {
                let exp_slot = stack.pop()?;
                let base_slot = stack.pop()?;
                if let (Some(kb), Some(ke)) =
                    (const_as_f64(base_slot.konst), const_as_f64(exp_slot.konst))
                    && let Ok(v) = safe_pow(kb, ke)
                {
                    stack.push(SymSlot {
                        reg: None,
                        ty: RegType::Real,
                        konst: Some(ConstVal::Real(v)),
                    });
                    return Some(());
                }
                let br = self.as_real(base_slot, out, pending_ops, pending_peak)?;
                let er = self.as_real(exp_slot, out, pending_ops, pending_peak)?;
                let s = self.emit_op(
                    RegType::Real,
                    RegOp::ExpR(br, er),
                    out,
                    pending_ops,
                    pending_peak,
                );
                stack.push(s);
            }
            PsOp::Ln => {
                let a = stack.pop()?;
                if let Some(ka) = const_as_f64(a.konst)
                    && ka > 0.0
                {
                    let v = ka.ln();
                    if v.is_finite() {
                        stack.push(SymSlot {
                            reg: None,
                            ty: RegType::Real,
                            konst: Some(ConstVal::Real(v)),
                        });
                        return Some(());
                    }
                }
                let ar = self.as_real(a, out, pending_ops, pending_peak)?;
                let s = self.emit_op(
                    RegType::Real,
                    RegOp::LnR(ar),
                    out,
                    pending_ops,
                    pending_peak,
                );
                stack.push(s);
            }
            PsOp::Log => {
                let a = stack.pop()?;
                if let Some(ka) = const_as_f64(a.konst)
                    && ka > 0.0
                {
                    let v = ka.log10();
                    if v.is_finite() {
                        stack.push(SymSlot {
                            reg: None,
                            ty: RegType::Real,
                            konst: Some(ConstVal::Real(v)),
                        });
                        return Some(());
                    }
                }
                let ar = self.as_real(a, out, pending_ops, pending_peak)?;
                let s = self.emit_op(
                    RegType::Real,
                    RegOp::LogR(ar),
                    out,
                    pending_ops,
                    pending_peak,
                );
                stack.push(s);
            }
            PsOp::Sqrt => {
                let a = stack.pop()?;
                if let Some(ka) = const_as_f64(a.konst)
                    && ka >= 0.0
                {
                    let v = ka.sqrt();
                    if v.is_finite() {
                        stack.push(SymSlot {
                            reg: None,
                            ty: RegType::Real,
                            konst: Some(ConstVal::Real(v)),
                        });
                        return Some(());
                    }
                }
                let ar = self.as_real(a, out, pending_ops, pending_peak)?;
                let s = self.emit_op(
                    RegType::Real,
                    RegOp::SqrtR(ar),
                    out,
                    pending_ops,
                    pending_peak,
                );
                stack.push(s);
            }

            // ---------------- Relational / Boolean / Bitwise ----------------
            PsOp::And | PsOp::Or | PsOp::Xor => {
                let mut b = stack.pop()?;
                let mut a = stack.pop()?;
                match (a.ty, b.ty) {
                    (RegType::Bool, RegType::Bool) => {
                        if let (Some(ConstVal::Bool(x)), Some(ConstVal::Bool(y))) =
                            (a.konst, b.konst)
                        {
                            let v = match op {
                                PsOp::And => x && y,
                                PsOp::Or => x || y,
                                PsOp::Xor => x ^ y,
                                _ => unreachable!(),
                            };
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Bool,
                                konst: Some(ConstVal::Bool(v)),
                            });
                        } else {
                            if a.konst.is_some() && b.konst.is_none() {
                                std::mem::swap(&mut a, &mut b);
                            }
                            let mut ar = self.materialize(a, out, pending_ops, pending_peak);
                            let mut br = self.materialize(b, out, pending_ops, pending_peak);
                            if ar > br {
                                std::mem::swap(&mut ar, &mut br);
                            }
                            let rop = match op {
                                PsOp::And => RegOp::BoolAnd(ar, br),
                                PsOp::Or => RegOp::BoolOr(ar, br),
                                PsOp::Xor => RegOp::BoolXor(ar, br),
                                _ => unreachable!(),
                            };
                            let s =
                                self.emit_op(RegType::Bool, rop, out, pending_ops, pending_peak);
                            stack.push(s);
                        }
                    }
                    (RegType::Int, RegType::Int) => {
                        if let (Some(ConstVal::Int(x)), Some(ConstVal::Int(y))) = (a.konst, b.konst)
                        {
                            let v = match op {
                                PsOp::And => x & y,
                                PsOp::Or => x | y,
                                PsOp::Xor => x ^ y,
                                _ => unreachable!(),
                            };
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Int,
                                konst: Some(ConstVal::Int(v)),
                            });
                        } else {
                            if a.konst.is_some() && b.konst.is_none() {
                                std::mem::swap(&mut a, &mut b);
                            }
                            if let Some(ConstVal::Int(imm)) = b.konst {
                                let ar = self.materialize(a, out, pending_ops, pending_peak);
                                let kind = match op {
                                    PsOp::And => VarBinOpKind::BitAnd,
                                    PsOp::Or => VarBinOpKind::BitOr,
                                    PsOp::Xor => VarBinOpKind::BitXor,
                                    _ => unreachable!(),
                                };
                                let s = self.emit_op(
                                    RegType::Int,
                                    RegOp::BinConstIGuard { kind, a: ar, imm },
                                    out,
                                    pending_ops,
                                    pending_peak,
                                );
                                stack.push(s);
                            } else {
                                let mut ar = self.materialize(a, out, pending_ops, pending_peak);
                                let mut br = self.materialize(b, out, pending_ops, pending_peak);
                                if ar > br {
                                    std::mem::swap(&mut ar, &mut br);
                                }
                                let rop = match op {
                                    PsOp::And => RegOp::BitAnd(ar, br),
                                    PsOp::Or => RegOp::BitOr(ar, br),
                                    PsOp::Xor => RegOp::BitXor(ar, br),
                                    _ => unreachable!(),
                                };
                                let s =
                                    self.emit_op(RegType::Int, rop, out, pending_ops, pending_peak);
                                stack.push(s);
                            }
                        }
                    }
                    _ => return None,
                }
            }
            PsOp::Not => {
                let a = stack.pop()?;
                match a.ty {
                    RegType::Bool => {
                        if let Some(ConstVal::Bool(x)) = a.konst {
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Bool,
                                konst: Some(ConstVal::Bool(!x)),
                            });
                        } else {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            // Exact boolean simplification: invert comparisons or cancel double `not`!
                            // All Real values in Type 4 PS are strictly finite (no NaNs), so
                            // !(a > b) == (a <= b), !(a >= b) == (a < b), etc. are 100% exact.
                            if let Some(def) = self.def_ops[ar as usize] {
                                if let RegOp::BoolNot(inner) = def {
                                    stack.push(SymSlot {
                                        reg: Some(inner),
                                        ty: RegType::Bool,
                                        konst: None,
                                    });
                                    return Some(());
                                }
                                if let Some(flipped) = invert_comparison(def).map(canonical_cmp) {
                                    if !Self::is_reg_on_stack(stack, ar)
                                        && self.replace_last_op(
                                            out,
                                            ar,
                                            flipped,
                                            pending_ops,
                                            pending_peak,
                                        )
                                    {
                                        stack.push(SymSlot {
                                            reg: Some(ar),
                                            ty: RegType::Bool,
                                            konst: None,
                                        });
                                        return Some(());
                                    }
                                    let s = self.emit_op(
                                        RegType::Bool,
                                        flipped,
                                        out,
                                        pending_ops,
                                        pending_peak,
                                    );
                                    stack.push(s);
                                    return Some(());
                                }
                            }
                            let s = self.emit_op(
                                RegType::Bool,
                                RegOp::BoolNot(ar),
                                out,
                                pending_ops,
                                pending_peak,
                            );
                            stack.push(s);
                        }
                    }
                    RegType::Int => {
                        if let Some(ConstVal::Int(x)) = a.konst {
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Int,
                                konst: Some(ConstVal::Int(!x)),
                            });
                        } else {
                            let ar = self.materialize(a, out, pending_ops, pending_peak);
                            if let Some(RegOp::BitNot(inner)) = self.def_ops[ar as usize] {
                                stack.push(SymSlot {
                                    reg: Some(inner),
                                    ty: RegType::Int,
                                    konst: None,
                                });
                            } else {
                                let s = self.emit_op(
                                    RegType::Int,
                                    RegOp::BitNot(ar),
                                    out,
                                    pending_ops,
                                    pending_peak,
                                );
                                stack.push(s);
                            }
                        }
                    }
                    RegType::Real => return None,
                }
            }
            PsOp::Bitshift => {
                let shift = stack.pop()?;
                let val = stack.pop()?;
                if val.ty != RegType::Int || shift.ty != RegType::Int {
                    return None;
                }
                if let (Some(ConstVal::Int(v)), Some(ConstVal::Int(s))) = (val.konst, shift.konst) {
                    stack.push(SymSlot {
                        reg: None,
                        ty: RegType::Int,
                        konst: Some(ConstVal::Int(ps_bitshift(v, s))),
                    });
                } else {
                    let vr = self.materialize(val, out, pending_ops, pending_peak);
                    if let Some(ConstVal::Int(imm)) = shift.konst {
                        let s = self.emit_op(
                            RegType::Int,
                            RegOp::BinConstIGuard {
                                kind: VarBinOpKind::BitShift,
                                a: vr,
                                imm,
                            },
                            out,
                            pending_ops,
                            pending_peak,
                        );
                        stack.push(s);
                    } else {
                        let sr = self.materialize(shift, out, pending_ops, pending_peak);
                        let s = self.emit_op(
                            RegType::Int,
                            RegOp::BitShift(vr, sr),
                            out,
                            pending_ops,
                            pending_peak,
                        );
                        stack.push(s);
                    }
                }
            }
            PsOp::Eq | PsOp::Ne => {
                let mut b = stack.pop()?;
                let mut a = stack.pop()?;
                let is_ne = matches!(op, PsOp::Ne);
                match (a.ty, b.ty) {
                    (RegType::Bool, RegType::Bool) => {
                        if let (Some(ConstVal::Bool(x)), Some(ConstVal::Bool(y))) =
                            (a.konst, b.konst)
                        {
                            let eq = x == y;
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Bool,
                                konst: Some(ConstVal::Bool(if is_ne { !eq } else { eq })),
                            });
                        } else {
                            if a.konst.is_some() && b.konst.is_none() {
                                std::mem::swap(&mut a, &mut b);
                            }
                            let mut ar = self.materialize(a, out, pending_ops, pending_peak);
                            let mut br = self.materialize(b, out, pending_ops, pending_peak);
                            if ar > br {
                                std::mem::swap(&mut ar, &mut br);
                            }
                            let rop = if is_ne {
                                RegOp::NeB(ar, br)
                            } else {
                                RegOp::EqB(ar, br)
                            };
                            let s =
                                self.emit_op(RegType::Bool, rop, out, pending_ops, pending_peak);
                            stack.push(s);
                        }
                    }
                    (RegType::Bool, _) | (_, RegType::Bool) => {
                        // In PS, Bool never equals Int/Real.
                        stack.push(SymSlot {
                            reg: None,
                            ty: RegType::Bool,
                            konst: Some(ConstVal::Bool(is_ne)),
                        });
                    }
                    (RegType::Int, RegType::Int) => {
                        if let (Some(ConstVal::Int(x)), Some(ConstVal::Int(y))) = (a.konst, b.konst)
                        {
                            let eq = x == y;
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Bool,
                                konst: Some(ConstVal::Bool(if is_ne { !eq } else { eq })),
                            });
                        } else {
                            if a.konst.is_some() && b.konst.is_none() {
                                std::mem::swap(&mut a, &mut b);
                            }
                            let mut ar = self.materialize(a, out, pending_ops, pending_peak);
                            let mut br = self.materialize(b, out, pending_ops, pending_peak);
                            if ar > br {
                                std::mem::swap(&mut ar, &mut br);
                            }
                            let rop = if is_ne {
                                RegOp::NeI(ar, br)
                            } else {
                                RegOp::EqI(ar, br)
                            };
                            let s =
                                self.emit_op(RegType::Bool, rop, out, pending_ops, pending_peak);
                            stack.push(s);
                        }
                    }
                    _ => {
                        if let (Some(ka), Some(kb)) = (const_as_f64(a.konst), const_as_f64(b.konst))
                        {
                            let eq = ka == kb;
                            stack.push(SymSlot {
                                reg: None,
                                ty: RegType::Bool,
                                konst: Some(ConstVal::Bool(if is_ne { !eq } else { eq })),
                            });
                        } else {
                            if a.konst.is_some() && b.konst.is_none() {
                                std::mem::swap(&mut a, &mut b);
                            }
                            let mut ar = self.as_real(a, out, pending_ops, pending_peak)?;
                            let mut br = self.as_real(b, out, pending_ops, pending_peak)?;
                            if ar > br {
                                std::mem::swap(&mut ar, &mut br);
                            }
                            let rop = if is_ne {
                                RegOp::NeR(ar, br)
                            } else {
                                RegOp::EqR(ar, br)
                            };
                            let s =
                                self.emit_op(RegType::Bool, rop, out, pending_ops, pending_peak);
                            stack.push(s);
                        }
                    }
                }
            }
            PsOp::Ge | PsOp::Gt | PsOp::Le | PsOp::Lt => {
                let b = stack.pop()?;
                let a = stack.pop()?;
                if a.ty == RegType::Bool || b.ty == RegType::Bool {
                    return None;
                }
                if a.ty == RegType::Int && b.ty == RegType::Int {
                    if let (Some(ConstVal::Int(x)), Some(ConstVal::Int(y))) = (a.konst, b.konst) {
                        let v = match op {
                            PsOp::Ge => x >= y,
                            PsOp::Gt => x > y,
                            PsOp::Le => x <= y,
                            PsOp::Lt => x < y,
                            _ => unreachable!(),
                        };
                        stack.push(SymSlot {
                            reg: None,
                            ty: RegType::Bool,
                            konst: Some(ConstVal::Bool(v)),
                        });
                    } else {
                        let ar = self.materialize(a, out, pending_ops, pending_peak);
                        let br = self.materialize(b, out, pending_ops, pending_peak);
                        let rop = canonical_cmp(match op {
                            PsOp::Ge => RegOp::GeI(ar, br),
                            PsOp::Gt => RegOp::GtI(ar, br),
                            PsOp::Le => RegOp::LeI(ar, br),
                            PsOp::Lt => RegOp::LtI(ar, br),
                            _ => unreachable!(),
                        });
                        let s = self.emit_op(RegType::Bool, rop, out, pending_ops, pending_peak);
                        stack.push(s);
                    }
                } else if let (Some(ka), Some(kb)) = (const_as_f64(a.konst), const_as_f64(b.konst))
                {
                    let v = match op {
                        PsOp::Ge => ka >= kb,
                        PsOp::Gt => ka > kb,
                        PsOp::Le => ka <= kb,
                        PsOp::Lt => ka < kb,
                        _ => unreachable!(),
                    };
                    stack.push(SymSlot {
                        reg: None,
                        ty: RegType::Bool,
                        konst: Some(ConstVal::Bool(v)),
                    });
                } else {
                    let ar = self.as_real(a, out, pending_ops, pending_peak)?;
                    let br = self.as_real(b, out, pending_ops, pending_peak)?;
                    let rop = canonical_cmp(match op {
                        PsOp::Ge => RegOp::GeR(ar, br),
                        PsOp::Gt => RegOp::GtR(ar, br),
                        PsOp::Le => RegOp::LeR(ar, br),
                        PsOp::Lt => RegOp::LtR(ar, br),
                        _ => unreachable!(),
                    });
                    let s = self.emit_op(RegType::Bool, rop, out, pending_ops, pending_peak);
                    stack.push(s);
                }
            }
        }
        Some(())
    }
}

#[inline]
fn const_as_f64(c: Option<ConstVal>) -> Option<f64> {
    match c {
        Some(ConstVal::Real(r)) => Some(r),
        Some(ConstVal::Int(i)) => Some(f64::from(i)),
        _ => None,
    }
}

#[inline]
fn canonical_cmp(op: RegOp) -> RegOp {
    match op {
        RegOp::GtR(a, b) => RegOp::LtR(b, a),
        RegOp::GeR(a, b) => RegOp::LeR(b, a),
        RegOp::GtI(a, b) => RegOp::LtI(b, a),
        RegOp::GeI(a, b) => RegOp::LeI(b, a),
        other => other,
    }
}

#[inline]
fn invert_comparison(op: RegOp) -> Option<RegOp> {
    match op {
        RegOp::EqR(a, b) => Some(RegOp::NeR(a, b)),
        RegOp::NeR(a, b) => Some(RegOp::EqR(a, b)),
        RegOp::LtR(a, b) => Some(RegOp::GeR(a, b)),
        RegOp::LeR(a, b) => Some(RegOp::GtR(a, b)),
        RegOp::GtR(a, b) => Some(RegOp::LeR(a, b)),
        RegOp::GeR(a, b) => Some(RegOp::LtR(a, b)),
        RegOp::EqI(a, b) => Some(RegOp::NeI(a, b)),
        RegOp::NeI(a, b) => Some(RegOp::EqI(a, b)),
        RegOp::LtI(a, b) => Some(RegOp::GeI(a, b)),
        RegOp::LeI(a, b) => Some(RegOp::GtI(a, b)),
        RegOp::GtI(a, b) => Some(RegOp::LeI(a, b)),
        RegOp::GeI(a, b) => Some(RegOp::LtI(a, b)),
        RegOp::EqB(a, b) => Some(RegOp::NeB(a, b)),
        RegOp::NeB(a, b) => Some(RegOp::EqB(a, b)),
        _ => None,
    }
}

struct Pass1Output {
    num_inputs: usize,
    output_regs: Vec<(RegId, RegType)>,
    reg_types: Vec<RegType>,
    stmts: Vec<MetaStmt>,
    trailing_ops: usize,
    trailing_peak: usize,
    max_ps_ops: usize,
    max_ps_stack: usize,
    non_neg_zero_input_mask: u64,
    has_varying_ps_ops: bool,
}

fn pass1_lower(
    program: &PsProgram,
    domain: &[(f64, f64)],
    range: &[(f64, f64)],
) -> Option<Pass1Output> {
    let m = domain.len();
    let n = range.len();
    if m > MAX_COMPILE_STACK {
        return None;
    }

    let mut ctx = LowerCtx::new(m);
    let mut stack: Vec<SymSlot> = (0..m)
        .map(|i| SymSlot {
            reg: Some(i as RegId),
            ty: RegType::Real,
            konst: None,
        })
        .collect();

    let mut lb = ctx.lower_block(&program.body, &mut stack)?;
    if stack.len() < n {
        return None;
    }

    let mut dummy_ops = 0usize;
    let mut dummy_peak = 0usize;
    let mut output_regs = Vec::with_capacity(n);
    let start = stack.len() - n;
    for &slot in &stack[start..] {
        if slot.ty == RegType::Bool {
            return None;
        }
        let r = ctx.materialize(slot, &mut lb.stmts, &mut dummy_ops, &mut dummy_peak);
        output_regs.push((r, slot.ty));
    }

    // Dead-code elimination of unused infallible instructions (preserving ps_ops & peak_stack!).
    let removed_any = dce_meta_stmts(
        &mut lb.stmts,
        &output_regs,
        &mut lb.trailing_ops,
        &mut lb.trailing_peak,
    );

    let mut out = Pass1Output {
        num_inputs: m,
        output_regs,
        reg_types: ctx.reg_types,
        stmts: lb.stmts,
        trailing_ops: lb.trailing_ops,
        trailing_peak: lb.trailing_peak,
        max_ps_ops: lb.total_max_ops,
        max_ps_stack: lb.max_peak_stack,
        non_neg_zero_input_mask: ctx.non_neg_zero_input_mask,
        has_varying_ps_ops: false,
    };

    if removed_any {
        renumber_pass1_regs(&mut out);
    }

    Some(out)
}

/// Densely renumbers all `RegId`s in `Pass1Output` after DCE so Pass 2 never sees `RegId` gaps
/// caused by dead instructions eliminated in some iterations but not others.
fn renumber_pass1_regs(p1: &mut Pass1Output) {
    let old_n = p1.reg_types.len();
    let mut remap = vec![RegId::MAX; old_n];
    let mut new_types = Vec::with_capacity(old_n);
    for (i, slot) in remap.iter_mut().enumerate().take(p1.num_inputs) {
        *slot = i as RegId;
        new_types.push(RegType::Real);
    }
    fn assign_stmts(
        stmts: &mut [Stmt],
        old_types: &[RegType],
        remap: &mut [RegId],
        new_types: &mut Vec<RegType>,
    ) {
        for s in stmts {
            match s {
                Stmt::Op { dst, op } => {
                    *op = op.map_operands(|r| remap[r as usize]);
                    let nd = new_types.len() as RegId;
                    remap[*dst as usize] = nd;
                    new_types.push(old_types[*dst as usize]);
                    *dst = nd;
                }
                Stmt::IfElse {
                    cond,
                    then_body,
                    else_body,
                    merges,
                    ..
                } => {
                    *cond = remap[*cond as usize];
                    assign_stmts(then_body, old_types, remap, new_types);
                    assign_stmts(else_body, old_types, remap, new_types);
                    for (t, e, d) in merges {
                        *t = remap[*t as usize];
                        *e = remap[*e as usize];
                        let nd = new_types.len() as RegId;
                        remap[*d as usize] = nd;
                        new_types.push(old_types[*d as usize]);
                        *d = nd;
                    }
                }
                Stmt::RepeatLoop(_) | Stmt::ParamLoop(_) => {}
            }
        }
    }
    for m in &mut p1.stmts {
        assign_stmts(
            std::slice::from_mut(&mut m.stmt),
            &p1.reg_types,
            &mut remap,
            &mut new_types,
        );
    }
    for (r, _) in &mut p1.output_regs {
        *r = remap[*r as usize];
    }
    p1.reg_types = new_types;
}

fn dce_meta_stmts(
    stmts: &mut Vec<MetaStmt>,
    output_regs: &[(RegId, RegType)],
    trailing_ops: &mut usize,
    trailing_peak: &mut usize,
) -> bool {
    let mut max_reg = 0usize;
    for &(r, _) in output_regs {
        max_reg = max_reg.max(r as usize + 1);
    }
    for m in stmts.iter() {
        max_reg = max_reg.max(stmt_max_reg(&m.stmt) as usize + 1);
    }
    let mut live = vec![false; max_reg];
    for &(r, _) in output_regs {
        live[r as usize] = true;
    }

    let mut keep = vec![true; stmts.len()];
    for i in (0..stmts.len()).rev() {
        match &stmts[i].stmt {
            Stmt::Op { dst, op } => {
                if !live[*dst as usize] && op.is_infallible() {
                    keep[i] = false;
                } else {
                    let (a, b) = op.operands();
                    if let Some(ra) = a {
                        live[ra as usize] = true;
                    }
                    if let Some(rb) = b {
                        live[rb as usize] = true;
                    }
                }
            }
            stmt => {
                mark_stmt_reads_live(stmt, &mut live);
            }
        }
    }

    if keep.iter().all(|&k| k) {
        return false;
    }

    let mut carried_ops = 0usize;
    let mut carried_peak = 0usize;
    let mut new_stmts = Vec::with_capacity(stmts.len());
    for (mut m, k) in stmts.drain(..).zip(keep) {
        if k {
            m.ps_ops = m.ps_ops.saturating_add(carried_ops);
            m.max_ps_ops = m.max_ps_ops.saturating_add(carried_ops);
            m.peak_stack = m.peak_stack.max(carried_peak);
            carried_ops = 0;
            carried_peak = 0;
            new_stmts.push(m);
        } else {
            carried_ops = carried_ops.saturating_add(m.ps_ops);
            carried_peak = carried_peak.max(m.peak_stack);
        }
    }
    *trailing_ops = trailing_ops.saturating_add(carried_ops);
    *trailing_peak = (*trailing_peak).max(carried_peak);
    *stmts = new_stmts;
    true
}

fn stmt_max_reg(stmt: &Stmt) -> RegId {
    match stmt {
        Stmt::Op { dst, op } => {
            let mut m = *dst;
            let (a, b) = op.operands();
            if let Some(r) = a {
                m = m.max(r);
            }
            if let Some(r) = b {
                m = m.max(r);
            }
            m
        }
        Stmt::IfElse {
            cond,
            then_body,
            else_body,
            merges,
            ..
        } => {
            let mut m = *cond;
            for s in then_body {
                m = m.max(stmt_max_reg(s));
            }
            for s in else_body {
                m = m.max(stmt_max_reg(s));
            }
            for &(t, e, d) in merges {
                m = m.max(t).max(e).max(d);
            }
            m
        }
        Stmt::RepeatLoop(lp) => {
            let mut m = 0;
            for &r in lp
                .init_regs
                .iter()
                .chain(&lp.state_in_regs)
                .chain(&lp.state_out_regs)
                .chain(&lp.exit_regs)
            {
                m = m.max(r);
            }
            for &(b, e) in &lp.final_extras {
                m = m.max(b).max(e);
            }
            for s in &lp.body {
                m = m.max(stmt_max_reg(s));
            }
            m
        }
        Stmt::ParamLoop(lp) => {
            let mut m = 0;
            for &r in lp
                .init_regs
                .iter()
                .chain(&lp.state_in_regs)
                .chain(&lp.state_out_regs)
                .chain(&lp.exit_regs)
            {
                m = m.max(r);
            }
            for &(b, e) in &lp.final_extras {
                m = m.max(b).max(e);
            }
            for s in &lp.body {
                m = m.max(stmt_max_reg(s));
            }
            m
        }
    }
}

fn mark_stmt_reads_live(stmt: &Stmt, live: &mut [bool]) {
    match stmt {
        Stmt::Op { op, .. } => {
            let (a, b) = op.operands();
            if let Some(r) = a {
                live[r as usize] = true;
            }
            if let Some(r) = b {
                live[r as usize] = true;
            }
        }
        Stmt::IfElse {
            cond,
            then_body,
            else_body,
            merges,
            ..
        } => {
            live[*cond as usize] = true;
            for s in then_body {
                mark_stmt_reads_live(s, live);
            }
            for s in else_body {
                mark_stmt_reads_live(s, live);
            }
            for &(t, e, _) in merges {
                live[t as usize] = true;
                live[e as usize] = true;
            }
        }
        Stmt::RepeatLoop(lp) => {
            for &r in &lp.init_regs {
                live[r as usize] = true;
            }
            for s in &lp.body {
                mark_stmt_reads_live(s, live);
            }
            for &r in &lp.state_out_regs {
                live[r as usize] = true;
            }
            for &(b, _) in &lp.final_extras {
                live[b as usize] = true;
            }
        }
        Stmt::ParamLoop(lp) => {
            for &r in &lp.init_regs {
                live[r as usize] = true;
            }
            for s in &lp.body {
                mark_stmt_reads_live(s, live);
            }
            for &r in &lp.state_out_regs {
                live[r as usize] = true;
            }
            for &(b, _) in &lp.final_extras {
                live[b as usize] = true;
            }
        }
    }
}

// ============================================================================
// Pass 2: O(N) Repeated-Block Loop Folding & Register Compaction
// ============================================================================

/// Returns the inclusive `(min_def, max_def)` of `RegId`s defined by `stmt`.
fn stmt_def_range(stmt: &Stmt) -> Option<(RegId, RegId)> {
    match stmt {
        Stmt::Op { dst, .. } => Some((*dst, *dst)),
        Stmt::IfElse {
            then_body,
            else_body,
            merges,
            ..
        } => {
            let mut lo = RegId::MAX;
            let mut hi = 0u32;
            let mut any = false;
            for s in then_body.iter().chain(else_body.iter()) {
                if let Some((a, b)) = stmt_def_range(s) {
                    lo = lo.min(a);
                    hi = hi.max(b);
                    any = true;
                }
            }
            for &(_, _, d) in merges {
                lo = lo.min(d);
                hi = hi.max(d);
                any = true;
            }
            if any { Some((lo, hi)) } else { None }
        }
        Stmt::RepeatLoop(_) | Stmt::ParamLoop(_) => None,
    }
}

/// Computes the half-open `[r_lo, r_hi)` range of registers defined inside a chunk.
fn chunk_def_span(chunk: &[MetaStmt]) -> Option<(RegId, RegId)> {
    let mut lo = RegId::MAX;
    let mut hi = 0u32;
    let mut any = false;
    for m in chunk {
        let (a, b) = stmt_def_range(&m.stmt)?;
        lo = lo.min(a);
        hi = hi.max(b);
        any = true;
    }
    if any { Some((lo, hi + 1)) } else { None }
}

/// Structural fingerprint of a single `MetaStmt` for O(N) candidate period finding.
fn stmt_fingerprint(m: &MetaStmt) -> u64 {
    match &m.stmt {
        Stmt::Op { dst, op } => {
            let tag = op.skeleton_tag();
            let (a, b) = op.operands();
            let da = a.map_or(0u64, |r| {
                let d = dst.saturating_sub(r) as u64;
                if d <= 512 { d } else { 0xFFFF }
            });
            let db = b.map_or(0u64, |r| {
                // Group binary int self-ops `op(x, x)` with `op(x, imm)` so linear & quadratic
                // Feistel rounds share the exact same structural fingerprint!
                if tag == 40 && Some(r) == a {
                    0
                } else {
                    let d = dst.saturating_sub(r) as u64;
                    if d <= 512 { d } else { 0xFFFF }
                }
            });
            (tag << 32) ^ (da << 16) ^ db
        }
        Stmt::IfElse {
            then_body,
            else_body,
            merges,
            ..
        } => {
            0x8000_0000_0000_0000
                | ((then_body.len() as u64) << 32)
                | ((else_body.len() as u64) << 16)
                | (merges.len() as u64)
        }
        Stmt::RepeatLoop(_) | Stmt::ParamLoop(_) => 0xFFFF_FFFF_FFFF_FFFF,
    }
}

/// Collects ordered unique external input registers (`< r_lo`) read by `stmts`.
fn collect_ext_inputs(stmts: &[Stmt], r_lo: RegId, out: &mut Vec<RegId>) {
    fn visit_reg(r: RegId, r_lo: RegId, out: &mut Vec<RegId>) {
        if r < r_lo && !out.contains(&r) {
            out.push(r);
        }
    }
    for s in stmts {
        match s {
            Stmt::Op { op, .. } => {
                let (a, b) = op.operands();
                if let Some(ra) = a {
                    visit_reg(ra, r_lo, out);
                }
                if let Some(rb) = b {
                    visit_reg(rb, r_lo, out);
                }
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
                merges,
                ..
            } => {
                visit_reg(*cond, r_lo, out);
                collect_ext_inputs(then_body, r_lo, out);
                collect_ext_inputs(else_body, r_lo, out);
                for &(t, e, _) in merges {
                    visit_reg(t, r_lo, out);
                    visit_reg(e, r_lo, out);
                }
            }
            Stmt::RepeatLoop(_) | Stmt::ParamLoop(_) => {}
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiffSlotKind {
    IntConst,
    RealConst,
    VarBinI,
    /// `BinConstI` with same `VarBinOpKind` and varying `imm` -> `BinParamI`.
    BinConstImmOnly,
    /// `BinConstI` with varying `VarBinOpKind` and `imm` -> `VarBinOrConstI { alt_b: RegId::MAX }`.
    VarBinOrConstI,
    /// Mix of `BinConstI(a, imm)` and self-op `BinI(a, a)` -> `VarBinOrConstI { alt_b: a }`.
    VarBinOrConstSelfI,
}

#[inline]
fn merge_diff_kind(existing: DiffSlotKind, incoming: DiffSlotKind) -> DiffSlotKind {
    match (existing, incoming) {
        (a, b) if a == b => a,
        (DiffSlotKind::VarBinOrConstSelfI, _) | (_, DiffSlotKind::VarBinOrConstSelfI) => {
            DiffSlotKind::VarBinOrConstSelfI
        }
        (DiffSlotKind::VarBinOrConstI, DiffSlotKind::BinConstImmOnly)
        | (DiffSlotKind::BinConstImmOnly, DiffSlotKind::VarBinOrConstI) => {
            DiffSlotKind::VarBinOrConstI
        }
        (_, b) => b,
    }
}

#[inline]
fn bin_const_parts(op: RegOp) -> Option<(VarBinOpKind, RegId, i32)> {
    match op {
        RegOp::BinConstIGuard { kind, a, imm } | RegOp::BinConstIExact { kind, a, imm } => {
            Some((kind, a, imm))
        }
        _ => None,
    }
}

/// Checks whether `chunk_t` is structurally alpha-equivalent to `chunk_0` (optionally recording
/// varying constant/op sites) and extracts `ext_in_t` corresponding 1-to-1 with `ext_in_0`.
struct MatchTemplate {
    r_lo_0: RegId,
    r_hi_0: RegId,
    ext_in_0: Vec<RegId>,
}

#[inline]
fn check_operand(
    r0: RegId,
    rt: RegId,
    r_lo_0: RegId,
    r_lo_t: RegId,
    ext_in_0: &[RegId],
    ext_in_t: &mut [Option<RegId>],
) -> bool {
    if r0 >= r_lo_0 {
        rt >= r_lo_t && (r0 - r_lo_0) == (rt - r_lo_t)
    } else {
        if rt >= r_lo_t {
            return false;
        }
        let Some(slot) = ext_in_0.iter().position(|&x| x == r0) else {
            return false;
        };
        match ext_in_t[slot] {
            None => {
                ext_in_t[slot] = Some(rt);
                true
            }
            Some(prev) => prev == rt,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn match_meta_pair(
    s0: &Stmt,
    st: &Stmt,
    r_lo_0: RegId,
    r_lo_t: RegId,
    ext_in_0: &[RegId],
    ext_in_t: &mut [Option<RegId>],
    allow_param: bool,
    site_counter: &mut usize,
    diffs: &mut Vec<(usize, DiffSlotKind)>,
    varying_ps_ops: &mut bool,
) -> bool {
    let site = *site_counter;
    *site_counter += 1;
    match (s0, st) {
        (Stmt::Op { dst: d0, op: op0 }, Stmt::Op { dst: dt, op: opt }) => {
            if (*d0 - r_lo_0) != (*dt - r_lo_t) {
                return false;
            }
            // Special case A: both are `BinConstI`
            if let (Some((k0, a0, i0)), Some((kt, at, it))) =
                (bin_const_parts(*op0), bin_const_parts(*opt))
            {
                if !check_operand(a0, at, r_lo_0, r_lo_t, ext_in_0, ext_in_t) {
                    return false;
                }
                if k0 == kt && i0 == it {
                    return true;
                }
                if !allow_param {
                    return false;
                }
                if k0 == kt {
                    diffs.push((site, DiffSlotKind::BinConstImmOnly));
                } else {
                    diffs.push((site, DiffSlotKind::VarBinOrConstI));
                }
                return true;
            }
            // Special case B: one is `BinConstI(a, imm)` and the other is self-op `BinI(a, a)`!
            if allow_param {
                if let (Some((_, a0, _)), Some((_, at, bt))) =
                    (bin_const_parts(*op0), VarBinOpKind::from_reg_op(*opt))
                    && at == bt
                {
                    if !check_operand(a0, at, r_lo_0, r_lo_t, ext_in_0, ext_in_t) {
                        return false;
                    }
                    diffs.push((site, DiffSlotKind::VarBinOrConstSelfI));
                    return true;
                }
                if let (Some((_, a0, b0)), Some((_, at, _))) =
                    (VarBinOpKind::from_reg_op(*op0), bin_const_parts(*opt))
                    && a0 == b0
                {
                    if !check_operand(a0, at, r_lo_0, r_lo_t, ext_in_0, ext_in_t) {
                        return false;
                    }
                    diffs.push((site, DiffSlotKind::VarBinOrConstSelfI));
                    return true;
                }
            }

            let (a0, b0) = op0.operands();
            let (at, bt) = opt.operands();
            match (a0, at) {
                (Some(x0), Some(xt)) => {
                    if !check_operand(x0, xt, r_lo_0, r_lo_t, ext_in_0, ext_in_t) {
                        return false;
                    }
                }
                (None, None) => {}
                _ => return false,
            }
            match (b0, bt) {
                (Some(x0), Some(xt)) => {
                    if !check_operand(x0, xt, r_lo_0, r_lo_t, ext_in_0, ext_in_t) {
                        return false;
                    }
                }
                (None, None) => {}
                _ => return false,
            }
            if !op0.same_exact_op(opt) {
                if !allow_param {
                    return false;
                }
                match (*op0, *opt) {
                    (RegOp::ConstInt(_), RegOp::ConstInt(_)) => {
                        diffs.push((site, DiffSlotKind::IntConst));
                    }
                    (RegOp::ConstReal(_), RegOp::ConstReal(_)) => {
                        diffs.push((site, DiffSlotKind::RealConst));
                    }
                    (a, b)
                        if VarBinOpKind::from_reg_op(a).is_some()
                            && VarBinOpKind::from_reg_op(b).is_some() =>
                    {
                        diffs.push((site, DiffSlotKind::VarBinI));
                    }
                    _ => return false,
                }
            }
            true
        }
        (
            Stmt::IfElse {
                cond: c0,
                then_body: tb0,
                else_body: eb0,
                merges: m0,
                then_ps_ops: tpo0,
                else_ps_ops: epo0,
                ..
            },
            Stmt::IfElse {
                cond: ct,
                then_body: tbt,
                else_body: ebt,
                merges: mt,
                then_ps_ops: tpot,
                else_ps_ops: epot,
                ..
            },
        ) => {
            if m0.len() != mt.len() {
                return false;
            }
            if tpo0 != tpot || epo0 != epot {
                *varying_ps_ops = true;
            }
            if !check_operand(*c0, *ct, r_lo_0, r_lo_t, ext_in_0, ext_in_t) {
                return false;
            }
            if !match_stmt_slices(
                tb0,
                tbt,
                r_lo_0,
                r_lo_t,
                ext_in_0,
                ext_in_t,
                allow_param,
                site_counter,
                diffs,
                varying_ps_ops,
            ) {
                return false;
            }
            if !match_stmt_slices(
                eb0,
                ebt,
                r_lo_0,
                r_lo_t,
                ext_in_0,
                ext_in_t,
                allow_param,
                site_counter,
                diffs,
                varying_ps_ops,
            ) {
                return false;
            }
            for (&(t0, e0, d0), &(tt, et, dt)) in m0.iter().zip(mt.iter()) {
                if (d0 - r_lo_0) != (dt - r_lo_t) {
                    return false;
                }
                if !check_operand(t0, tt, r_lo_0, r_lo_t, ext_in_0, ext_in_t) {
                    return false;
                }
                if !check_operand(e0, et, r_lo_0, r_lo_t, ext_in_0, ext_in_t) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn match_stmt_slices(
    s0_slice: &[Stmt],
    st_slice: &[Stmt],
    r_lo_0: RegId,
    r_lo_t: RegId,
    ext_in_0: &[RegId],
    ext_in_t: &mut [Option<RegId>],
    allow_param: bool,
    site_counter: &mut usize,
    diffs: &mut Vec<(usize, DiffSlotKind)>,
    varying_ps_ops: &mut bool,
) -> bool {
    if s0_slice.len() != st_slice.len() {
        return false;
    }
    for (s0, st) in s0_slice.iter().zip(st_slice.iter()) {
        if !match_meta_pair(
            s0,
            st,
            r_lo_0,
            r_lo_t,
            ext_in_0,
            ext_in_t,
            allow_param,
            site_counter,
            diffs,
            varying_ps_ops,
        ) {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn match_meta_slices(
    s0_slice: &[Stmt],
    st_meta: &[MetaStmt],
    r_lo_0: RegId,
    r_lo_t: RegId,
    ext_in_0: &[RegId],
    ext_in_t: &mut [Option<RegId>],
    allow_param: bool,
    site_counter: &mut usize,
    diffs: &mut Vec<(usize, DiffSlotKind)>,
    varying_ps_ops: &mut bool,
) -> bool {
    if s0_slice.len() != st_meta.len() {
        return false;
    }
    for (s0, mt) in s0_slice.iter().zip(st_meta.iter()) {
        if !match_meta_pair(
            s0,
            &mt.stmt,
            r_lo_0,
            r_lo_t,
            ext_in_0,
            ext_in_t,
            allow_param,
            site_counter,
            diffs,
            varying_ps_ops,
        ) {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotTransition {
    /// Loop-invariant: always reads the exact same external `RegId`.
    Invariant(RegId),
    /// Reads another input slot `m` from the previous iteration (e.g. Feistel swap `x' = y`).
    FromSlot(usize),
    /// Reads a local register defined at offset `off = reg - r_lo(t-1)` in the previous iteration.
    FromLocal(u32),
}

fn derive_transitions(
    ext_in_0: &[RegId],
    ext_in_1: &[RegId],
    r_lo_0: RegId,
    r_hi_0: RegId,
) -> Option<Vec<SlotTransition>> {
    let mut trans = Vec::with_capacity(ext_in_0.len());
    for (j, &r1) in ext_in_1.iter().enumerate() {
        if r1 == ext_in_0[j] {
            trans.push(SlotTransition::Invariant(r1));
        } else if r1 >= r_lo_0 && r1 < r_hi_0 {
            trans.push(SlotTransition::FromLocal(r1 - r_lo_0));
        } else if let Some(m) = ext_in_0.iter().position(|&x| x == r1) {
            trans.push(SlotTransition::FromSlot(m));
        } else {
            return None;
        }
    }
    Some(trans)
}

fn verify_transitions(
    trans: &[SlotTransition],
    ext_in_prev: &[RegId],
    ext_in_curr: &[RegId],
    r_lo_prev: RegId,
) -> bool {
    for (j, &tr) in trans.iter().enumerate() {
        let expected = match tr {
            SlotTransition::Invariant(r) => r,
            SlotTransition::FromSlot(m) => ext_in_prev[m],
            SlotTransition::FromLocal(off) => r_lo_prev + off,
        };
        if ext_in_curr[j] != expected {
            return false;
        }
    }
    true
}

type PrevAbsorbResult = (Vec<RegId>, RegId, RegId, Vec<(usize, DiffSlotKind)>, bool);

/// Checks if a chunk `prev_chunk` immediately before `chunk_0` can be absorbed as iteration -1.
fn can_absorb_prev(
    prev_chunk: &[MetaStmt],
    chunk_0: &[MetaStmt],
    tmpl: &MatchTemplate,
    trans: &[SlotTransition],
    allow_param: bool,
) -> Option<PrevAbsorbResult> {
    let (r_lo_p, r_hi_p) = chunk_def_span(prev_chunk)?;
    if (r_hi_p - r_lo_p) != (tmpl.r_hi_0 - tmpl.r_lo_0) {
        return None;
    }
    let s0_vec: Vec<Stmt> = chunk_0.iter().map(|m| m.stmt.clone()).collect();
    let sp_vec: Vec<Stmt> = prev_chunk.iter().map(|m| m.stmt.clone()).collect();
    let mut ext_in_p_opt = vec![None; tmpl.ext_in_0.len()];
    let mut site_counter = 0usize;
    let mut diffs = Vec::new();
    let mut varying_ps_ops = false;
    if !match_stmt_slices(
        &s0_vec,
        &sp_vec,
        tmpl.r_lo_0,
        r_lo_p,
        &tmpl.ext_in_0,
        &mut ext_in_p_opt,
        allow_param,
        &mut site_counter,
        &mut diffs,
        &mut varying_ps_ops,
    ) {
        return None;
    }
    let ext_in_p: Vec<RegId> = ext_in_p_opt.into_iter().collect::<Option<Vec<_>>>()?;
    if !verify_transitions(trans, &ext_in_p, &tmpl.ext_in_0, r_lo_p) {
        return None;
    }
    Some((ext_in_p, r_lo_p, r_hi_p, diffs, varying_ps_ops))
}

fn find_candidate_period(stmts: &[MetaStmt], fps: &[u64], pos: usize) -> Option<usize> {
    let n = stmts.len();
    if pos + MIN_LOOP_REPS > n {
        return None;
    }

    // Fast path 1: If there is an `IfElse` nearby, distance to the next matching `IfElse` gives
    // the exact loop period immediately (even for large bodies > MAX_STRAIGHT_LOOP_PERIOD!).
    let search_if_end = (pos + 512).min(n);
    if let Some(rel_if0) = stmts[pos..search_if_end]
        .iter()
        .position(|m| matches!(m.stmt, Stmt::IfElse { .. }))
    {
        let if0 = pos + rel_if0;
        let search_if1_end = (if0 + 1 + 512).min(n);
        for if1 in (if0 + 1)..search_if1_end {
            if matches!(stmts[if1].stmt, Stmt::IfElse { .. }) && fps[if1] == fps[if0] {
                let period = if1 - if0;
                if pos + 3 * period <= n
                    && fps.get(if0 + 2 * period) == Some(&fps[if0])
                    && ((if0 + 1 >= period && if0 + 1 - period == pos)
                        || (fps[pos + period] == fps[pos] && fps[pos + 2 * period] == fps[pos]))
                {
                    return Some(period);
                }
            }
        }
    }

    // Fast path 2: Straight-line O(1)-amortized period search using fingerprints.
    let fp0 = fps[pos];
    let max_l = MAX_STRAIGHT_LOOP_PERIOD.min((n - pos) / 3);
    for l in 1..=max_l {
        if fps[pos + l] == fp0
            && fps[pos + 2 * l] == fp0
            && fps[pos..pos + l] == fps[pos + l..pos + 2 * l]
            && fps[pos..pos + l] == fps[pos + 2 * l..pos + 3 * l]
        {
            return Some(l);
        }
    }
    None
}

fn pass2_fold_and_compact(p1: &mut Pass1Output) {
    // Compute last statement index that reads each register (usize::MAX if live at exit).
    let n_stmts = p1.stmts.len();
    let mut last_use = vec![0usize; p1.reg_types.len()];
    for (idx, m) in p1.stmts.iter().enumerate() {
        record_last_use(&m.stmt, idx, &mut last_use);
    }
    for &(r, _) in &p1.output_regs {
        if (r as usize) < last_use.len() {
            last_use[r as usize] = usize::MAX;
        }
    }

    let fps: Vec<u64> = p1.stmts.iter().map(stmt_fingerprint).collect();
    let mut out_stmts: Vec<MetaStmt> = Vec::with_capacity(n_stmts);
    let mut remap: HashMap<RegId, RegId> = HashMap::new();
    let mut pos = 0usize;

    while pos < n_stmts {
        if let Some(period) = find_candidate_period(&p1.stmts, &fps, pos)
            && let Some(folded) = try_fold_at(
                &p1.stmts,
                pos,
                period,
                &last_use,
                &out_stmts,
                &mut p1.reg_types,
            )
        {
            // If we absorbed previous iterations from `out_stmts`, pop those stmts!
            for _ in 0..folded.absorbed_prev_stmts {
                out_stmts.pop();
            }
            for (old_r, new_r) in folded.exit_remaps {
                remap.insert(old_r, new_r);
            }
            p1.trailing_ops = p1.trailing_ops.saturating_add(folded.extra_base_ops);
            p1.has_varying_ps_ops |= folded.has_varying_ps_ops;
            out_stmts.push(folded.meta_stmt);
            pos = folded.next_pos;
            continue;
        }
        out_stmts.push(p1.stmts[pos].clone());
        pos += 1;
    }

    // Apply exit remaps to all remaining statements and output_regs.
    if !remap.is_empty() {
        for m in &mut out_stmts {
            apply_remap_stmt(&mut m.stmt, &remap);
        }
        for (r, _) in &mut p1.output_regs {
            if let Some(&nr) = remap.get(r) {
                *r = nr;
            }
        }
    }

    p1.stmts = out_stmts;
}

struct FoldResult {
    meta_stmt: MetaStmt,
    next_pos: usize,
    absorbed_prev_stmts: usize,
    exit_remaps: Vec<(RegId, RegId)>,
    extra_base_ops: usize,
    has_varying_ps_ops: bool,
}

fn try_fold_at(
    stmts: &[MetaStmt],
    pos: usize,
    period: usize,
    last_use: &[usize],
    out_stmts: &[MetaStmt],
    reg_types: &mut Vec<RegType>,
) -> Option<FoldResult> {
    let n = stmts.len();
    if pos + 3 * period > n {
        return None;
    }

    let chunk_0 = &stmts[pos..pos + period];
    let (r_lo_0, r_hi_0) = chunk_def_span(chunk_0)?;
    let span_len = r_hi_0 - r_lo_0;
    let s0_vec: Vec<Stmt> = chunk_0.iter().map(|m| m.stmt.clone()).collect();
    let has_if_else = s0_vec.iter().any(|s| matches!(s, Stmt::IfElse { .. }));

    let mut ext_in_0 = Vec::new();
    collect_ext_inputs(&s0_vec, r_lo_0, &mut ext_in_0);

    // Match chunk_1 to derive state transitions.
    let chunk_1 = &stmts[pos + period..pos + 2 * period];
    let (r_lo_1, r_hi_1) = chunk_def_span(chunk_1)?;
    if (r_hi_1 - r_lo_1) != span_len {
        return None;
    }
    let s1_vec: Vec<Stmt> = chunk_1.iter().map(|m| m.stmt.clone()).collect();
    let mut ext_in_1_opt = vec![None; ext_in_0.len()];
    let mut site_counter = 0usize;
    let mut all_varying_map: HashMap<usize, DiffSlotKind> = HashMap::new();
    let mut diffs_1 = Vec::new();
    let mut varying_ps_ops = false;
    let allow_param = !has_if_else;

    if !match_stmt_slices(
        &s0_vec,
        &s1_vec,
        r_lo_0,
        r_lo_1,
        &ext_in_0,
        &mut ext_in_1_opt,
        allow_param,
        &mut site_counter,
        &mut diffs_1,
        &mut varying_ps_ops,
    ) {
        return None;
    }
    let ext_in_1: Vec<RegId> = ext_in_1_opt.into_iter().collect::<Option<Vec<_>>>()?;
    let trans = derive_transitions(&ext_in_0, &ext_in_1, r_lo_0, r_hi_0)?;
    for (site, kind) in diffs_1 {
        all_varying_map
            .entry(site)
            .and_modify(|e| *e = merge_diff_kind(*e, kind))
            .or_insert(kind);
    }

    // Extend forward as far as possible with ZERO per-iteration cloning/allocation!
    let mut first_r_lo = r_lo_0;
    let mut first_ext_in = ext_in_0.clone();
    let mut last_r_lo = r_lo_1;
    let mut last_r_hi = r_hi_1;
    let mut last_ext_in = ext_in_1;
    let mut count = 2usize;

    let mut reuse_ext_opt: Vec<Option<RegId>> = vec![None; ext_in_0.len()];
    let mut reuse_ext_vals: Vec<RegId> = vec![0; ext_in_0.len()];
    let mut reuse_diffs: Vec<(usize, DiffSlotKind)> = Vec::new();

    while pos + (count + 1) * period <= n {
        let chunk_t = &stmts[pos + count * period..pos + (count + 1) * period];
        let Some((r_lo_t, r_hi_t)) = chunk_def_span(chunk_t) else {
            break;
        };
        if (r_hi_t - r_lo_t) != span_len {
            break;
        }
        reuse_ext_opt.fill(None);
        reuse_diffs.clear();
        let mut sc = 0usize;
        let mut iter_var_ops = false;
        if !match_meta_slices(
            &s0_vec,
            chunk_t,
            r_lo_0,
            r_lo_t,
            &ext_in_0,
            &mut reuse_ext_opt,
            allow_param,
            &mut sc,
            &mut reuse_diffs,
            &mut iter_var_ops,
        ) {
            break;
        }
        let mut all_some = true;
        for (slot, opt) in reuse_ext_opt.iter().enumerate() {
            if let Some(r) = *opt {
                reuse_ext_vals[slot] = r;
            } else {
                all_some = false;
                break;
            }
        }
        if !all_some {
            break;
        }
        if !verify_transitions(&trans, &last_ext_in, &reuse_ext_vals, last_r_lo) {
            break;
        }
        varying_ps_ops |= iter_var_ops;
        for &(site, kind) in &reuse_diffs {
            all_varying_map
                .entry(site)
                .and_modify(|e| *e = merge_diff_kind(*e, kind))
                .or_insert(kind);
        }
        last_r_lo = r_lo_t;
        last_r_hi = r_hi_t;
        last_ext_in.copy_from_slice(&reuse_ext_vals);
        count += 1;
    }

    // Try absorbing up to 2 previous iterations (e.g., Rounds 0 & 1 whose prologue offsets didn't match fp).
    let mut absorbed_prev_stmts = 0usize;
    let mut start_pos = pos;
    let mut cur_r_lo = r_lo_0;
    let mut cur_r_hi = r_hi_0;
    let mut cur_ext_in = ext_in_0.clone();
    for _ in 0..2 {
        if start_pos < period || out_stmts.len() < absorbed_prev_stmts + period {
            break;
        }
        let prev_chunk = &stmts[start_pos - period..start_pos];
        let out_end = out_stmts.len() - absorbed_prev_stmts;
        let prev_matches_out = out_stmts[out_end - period..out_end]
            .iter()
            .zip(prev_chunk.iter())
            .all(|(a, b)| std::mem::discriminant(&a.stmt) == std::mem::discriminant(&b.stmt));
        if !prev_matches_out {
            break;
        }
        let tmpl = MatchTemplate {
            r_lo_0: cur_r_lo,
            r_hi_0: cur_r_hi,
            ext_in_0: cur_ext_in.clone(),
        };
        let cur_chunk = &stmts[start_pos..start_pos + period];
        let Some((ext_in_p, r_lo_p, r_hi_p, prev_diffs, prev_var_ops)) =
            can_absorb_prev(prev_chunk, cur_chunk, &tmpl, &trans, allow_param)
        else {
            break;
        };
        varying_ps_ops |= prev_var_ops;
        for (site, kind) in prev_diffs {
            all_varying_map
                .entry(site)
                .and_modify(|e| *e = merge_diff_kind(*e, kind))
                .or_insert(kind);
        }
        first_r_lo = r_lo_p;
        first_ext_in = ext_in_p.clone();
        cur_r_lo = r_lo_p;
        cur_r_hi = r_hi_p;
        cur_ext_in = ext_in_p;
        count += 1;
        start_pos -= period;
        absorbed_prev_stmts += period;
    }

    if count < MIN_LOOP_REPS {
        return None;
    }

    let end_pos = start_pos + count * period;

    // Separate loop-invariant slots from loop-carried state slots.
    let mut state_slots: Vec<usize> = Vec::new();
    for (j, &tr) in trans.iter().enumerate() {
        if !matches!(tr, SlotTransition::Invariant(_)) {
            state_slots.push(j);
        }
    }

    // Determine which old `RegId` corresponds to each state slot AFTER the final iteration!
    let final_state_old_regs: Vec<RegId> = state_slots
        .iter()
        .map(|&j| match trans[j] {
            SlotTransition::Invariant(r) => r,
            SlotTransition::FromSlot(m) => last_ext_in[m],
            SlotTransition::FromLocal(off) => last_r_lo + off,
        })
        .collect();

    // Soundness check: verify NO register defined inside `[first_r_lo, last_r_hi)` is used after
    // `end_pos` UNLESS it is one of `final_state_old_regs` or a local of the final iteration!
    let mut extra_final_offsets: Vec<(u32, RegId)> = Vec::new();
    for r in first_r_lo..last_r_hi {
        if last_use[r as usize] >= end_pos {
            if final_state_old_regs.contains(&r) {
                continue;
            }
            if r >= last_r_lo && r < last_r_hi {
                extra_final_offsets.push((r - last_r_lo, r));
            } else {
                // External code references a value from an intermediate iteration that was
                // overwritten -> refuse to fold this range to guarantee 100% soundness.
                return None;
            }
        }
    }

    // Allocate fresh `state_in_regs` and `exit_regs` for loop-carried state slots.
    let first_chunk = &stmts[start_pos..start_pos + period];
    let first_ext = &first_ext_in;
    let mut init_regs = Vec::with_capacity(state_slots.len());
    let mut state_in_regs = Vec::with_capacity(state_slots.len());
    let mut exit_regs = Vec::with_capacity(state_slots.len());

    for &j in &state_slots {
        let init_r = first_ext[j];
        let ty = reg_types[init_r as usize];
        let in_r = reg_types.len() as RegId;
        reg_types.push(ty);
        let ex_r = reg_types.len() as RegId;
        reg_types.push(ty);
        init_regs.push(init_r);
        state_in_regs.push(in_r);
        exit_regs.push(ex_r);
    }

    // Always build `body` from `s0_vec` (`chunk_0`) using exact slot-based remapping!
    // Because `ext_in_0` has strictly distinct `RegId`s per slot, this cleanly separates
    // loop-carried state slots from loop-invariant slots even when `iter 0` initializes
    // a state slot from an invariant register (e.g. `zr = x` while `c_r = x`).
    let mut slot_to_reg: Vec<RegId> = Vec::with_capacity(trans.len());
    let mut state_pos = 0usize;
    for &tr in &trans {
        match tr {
            SlotTransition::Invariant(r) => slot_to_reg.push(r),
            _ => {
                slot_to_reg.push(state_in_regs[state_pos]);
                state_pos += 1;
            }
        }
    }
    let mut body: Vec<Stmt> = s0_vec;
    rewrite_body_by_slots(&mut body, r_lo_0, &ext_in_0, &slot_to_reg);
    let body_r_lo = r_lo_0;

    // Compute `state_out_regs` inside `body`!
    let mut state_out_regs = Vec::with_capacity(state_slots.len());
    for &j in &state_slots {
        let out_r = match trans[j] {
            SlotTransition::Invariant(r) => r,
            SlotTransition::FromSlot(m) => {
                if let Some(pos_m) = state_slots.iter().position(|&s| s == m) {
                    state_in_regs[pos_m]
                } else {
                    match trans[m] {
                        SlotTransition::Invariant(r) => r,
                        _ => unreachable!(),
                    }
                }
            }
            SlotTransition::FromLocal(off) => body_r_lo + off,
        };
        state_out_regs.push(out_r);
    }

    // Build exit remaps and `final_extras`.
    let mut exit_remaps: Vec<(RegId, RegId)> = Vec::new();
    for (idx, &old_r) in final_state_old_regs.iter().enumerate() {
        exit_remaps.push((old_r, exit_regs[idx]));
    }
    let mut final_extras: Vec<(RegId, RegId)> = Vec::new();
    for (off, old_r) in extra_final_offsets {
        let body_r = body_r_lo + off;
        let ty = reg_types[old_r as usize];
        let ex_r = reg_types.len() as RegId;
        reg_types.push(ty);
        final_extras.push((body_r, ex_r));
        exit_remaps.push((old_r, ex_r));
    }

    // Exact PS op-count accounting across all `count` iterations.
    let iter1_chunk = &stmts[start_pos + period..start_pos + 2 * period];
    let body_base_ps_ops: usize = iter1_chunk.iter().map(|m| m.ps_ops).sum();
    let body_max_ps_ops: usize = iter1_chunk.iter().map(|m| m.max_ps_ops).sum();
    let iter0_base_ps_ops: usize = first_chunk.iter().map(|m| m.ps_ops).sum();
    let extra_base_ops = iter0_base_ps_ops.saturating_sub(body_base_ps_ops);
    if !varying_ps_ops {
        for iter in 0..count {
            let base = start_pos + iter * period;
            let iter_ops: usize = stmts[base..base + period].iter().map(|m| m.ps_ops).sum();
            if iter > 0 && iter_ops != body_base_ps_ops {
                varying_ps_ops = true;
                break;
            }
        }
    }
    let body_peak_stack: usize = stmts[start_pos..end_pos]
        .iter()
        .map(|m| m.peak_stack)
        .max()
        .unwrap_or(0);

    let total_base_ops = body_base_ps_ops.saturating_mul(count);
    let total_max_ops = body_max_ps_ops.saturating_mul(count);

    // Emit either `RepeatLoop` (no varying params) or `ParamLoop` (varying constants/ops)!
    if all_varying_map.is_empty() {
        let lp = RepeatLoop {
            count,
            init_regs,
            state_in_regs,
            state_out_regs,
            exit_regs,
            final_extras,
            body,
            body_base_ps_ops,
            body_peak_stack,
            brent_state_slots: Vec::new(),
            linear_counters: Vec::new(),
            flat_kernel: None,
        };
        return Some(FoldResult {
            meta_stmt: MetaStmt {
                stmt: Stmt::RepeatLoop(Box::new(lp)),
                ps_ops: total_base_ops,
                max_ps_ops: total_max_ops,
                peak_stack: body_peak_stack,
            },
            next_pos: end_pos,
            absorbed_prev_stmts,
            exit_remaps,
            extra_base_ops,
            has_varying_ps_ops: varying_ps_ops,
        });
    }

    // Build `ParamLoop` tables!
    let mut varying_sites: Vec<(usize, DiffSlotKind)> = all_varying_map.into_iter().collect();
    varying_sites.sort_unstable_by_key(|&(site, _)| site);

    let mut int_cols: Vec<(usize, DiffSlotKind)> = Vec::new();
    let mut real_cols: Vec<usize> = Vec::new();
    let mut op_cols: Vec<(usize, DiffSlotKind)> = Vec::new();
    let mut site_int_col: HashMap<usize, u16> = HashMap::new();
    let mut site_op_col: HashMap<usize, u16> = HashMap::new();
    for &(site, kind) in &varying_sites {
        match kind {
            DiffSlotKind::IntConst | DiffSlotKind::BinConstImmOnly => {
                let col = int_cols.len();
                if col > u16::MAX as usize {
                    return None;
                }
                site_int_col.insert(site, col as u16);
                int_cols.push((site, kind));
            }
            DiffSlotKind::RealConst => real_cols.push(site),
            DiffSlotKind::VarBinI => {
                let col = op_cols.len();
                if col > u16::MAX as usize {
                    return None;
                }
                site_op_col.insert(site, col as u16);
                op_cols.push((site, kind));
            }
            DiffSlotKind::VarBinOrConstI | DiffSlotKind::VarBinOrConstSelfI => {
                let ic = int_cols.len();
                let oc = op_cols.len();
                if ic > u16::MAX as usize || oc > u16::MAX as usize {
                    return None;
                }
                site_int_col.insert(site, ic as u16);
                site_op_col.insert(site, oc as u16);
                int_cols.push((site, kind));
                op_cols.push((site, kind));
            }
        }
    }

    if int_cols.len() > u16::MAX as usize
        || real_cols.len() > u16::MAX as usize
        || op_cols.len() > u16::MAX as usize
    {
        return None;
    }

    // Rewrite varying sites in `body`.
    for &(site, kind) in &varying_sites {
        let Stmt::Op { op, .. } = &mut body[site] else {
            return None;
        };
        match kind {
            DiffSlotKind::IntConst => {
                *op = RegOp::ParamInt(site_int_col[&site]);
            }
            DiffSlotKind::RealConst => {
                let col = real_cols.iter().position(|&s| s == site)?;
                *op = RegOp::ParamReal(col as u16);
            }
            DiffSlotKind::VarBinI => {
                let (_, a, b) = VarBinOpKind::from_reg_op(*op)?;
                *op = RegOp::VarBinI {
                    a,
                    b,
                    op_col: site_op_col[&site],
                };
            }
            DiffSlotKind::BinConstImmOnly => {
                let (k, a, _) = bin_const_parts(*op)?;
                *op = RegOp::BinParamI {
                    kind: k,
                    a,
                    param_col: site_int_col[&site],
                };
            }
            DiffSlotKind::VarBinOrConstI => {
                let (_, a, _) = bin_const_parts(*op)?;
                *op = RegOp::VarBinOrConstI {
                    a,
                    alt_b: RegId::MAX,
                    param_col: site_int_col[&site],
                    op_col: site_op_col[&site],
                };
            }
            DiffSlotKind::VarBinOrConstSelfI => {
                let a = if let Some((_, a, _)) = bin_const_parts(*op) {
                    a
                } else if let Some((_, a, b)) = VarBinOpKind::from_reg_op(*op)
                    && a == b
                {
                    a
                } else {
                    return None;
                };
                *op = RegOp::VarBinOrConstI {
                    a,
                    alt_b: a,
                    param_col: site_int_col[&site],
                    op_col: site_op_col[&site],
                };
            }
        }
    }

    // Populate compact row-major parameter arrays across all `count` iterations.
    let mut param_ints = Vec::with_capacity(count * int_cols.len());
    let mut param_reals = Vec::with_capacity(count * real_cols.len());
    let mut param_ops = Vec::with_capacity(count * op_cols.len());

    for iter in 0..count {
        let iter_base = start_pos + iter * period;
        for &(site, kind) in &int_cols {
            let Stmt::Op { op, .. } = stmts[iter_base + site].stmt else {
                return None;
            };
            match kind {
                DiffSlotKind::IntConst => {
                    if let RegOp::ConstInt(v) = op {
                        param_ints.push(v);
                    } else {
                        return None;
                    }
                }
                DiffSlotKind::BinConstImmOnly | DiffSlotKind::VarBinOrConstI => {
                    let (_, _, imm) = bin_const_parts(op)?;
                    param_ints.push(imm);
                }
                DiffSlotKind::VarBinOrConstSelfI => {
                    if let Some((_, _, imm)) = bin_const_parts(op) {
                        param_ints.push(imm);
                    } else if VarBinOpKind::from_reg_op(op).is_some() {
                        param_ints.push(0);
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        for &site in &real_cols {
            if let Stmt::Op {
                op: RegOp::ConstReal(v),
                ..
            } = stmts[iter_base + site].stmt
            {
                param_reals.push(v);
            } else {
                return None;
            }
        }
        for &(site, kind) in &op_cols {
            let Stmt::Op { op, .. } = stmts[iter_base + site].stmt else {
                return None;
            };
            match kind {
                DiffSlotKind::VarBinI => {
                    let (k, _, _) = VarBinOpKind::from_reg_op(op)?;
                    param_ops.push(k as u8);
                }
                DiffSlotKind::VarBinOrConstI => {
                    let (k, _, _) = bin_const_parts(op)?;
                    param_ops.push(k as u8);
                }
                DiffSlotKind::VarBinOrConstSelfI => {
                    if let Some((k, _, _)) = bin_const_parts(op) {
                        param_ops.push(k as u8);
                    } else if let Some((k, a, b)) = VarBinOpKind::from_reg_op(op)
                        && a == b
                    {
                        param_ops.push((k as u8) | 0x80);
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }

    let lp = ParamLoop {
        count,
        init_regs,
        state_in_regs,
        state_out_regs,
        exit_regs,
        final_extras,
        body,
        param_ints,
        int_param_cols: int_cols.len(),
        param_reals,
        real_param_cols: real_cols.len(),
        param_ops,
        op_param_cols: op_cols.len(),
        body_base_ps_ops,
        body_max_ps_ops,
        body_peak_stack,
        fast_int_kernel: None,
    };

    Some(FoldResult {
        meta_stmt: MetaStmt {
            stmt: Stmt::ParamLoop(Box::new(lp)),
            ps_ops: total_base_ops,
            max_ps_ops: total_max_ops,
            peak_stack: body_peak_stack,
        },
        next_pos: end_pos,
        absorbed_prev_stmts,
        exit_remaps,
        extra_base_ops,
        has_varying_ps_ops: varying_ps_ops,
    })
}

fn rewrite_body_by_slots(
    stmts: &mut [Stmt],
    r_lo: RegId,
    ext_in_0: &[RegId],
    slot_to_reg: &[RegId],
) {
    let map_r = |r: RegId| -> RegId {
        if r >= r_lo {
            r
        } else if let Some(slot) = ext_in_0.iter().position(|&x| x == r) {
            slot_to_reg[slot]
        } else {
            r
        }
    };
    for s in stmts {
        match s {
            Stmt::Op { op, .. } => {
                *op = op.map_operands(map_r);
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
                merges,
                ..
            } => {
                *cond = map_r(*cond);
                rewrite_body_by_slots(then_body, r_lo, ext_in_0, slot_to_reg);
                rewrite_body_by_slots(else_body, r_lo, ext_in_0, slot_to_reg);
                for (t, e, _) in merges {
                    *t = map_r(*t);
                    *e = map_r(*e);
                }
            }
            Stmt::RepeatLoop(_) | Stmt::ParamLoop(_) => {}
        }
    }
}

fn record_last_use(stmt: &Stmt, idx: usize, last_use: &mut [usize]) {
    #[inline]
    fn mark(last_use: &mut [usize], r: RegId, idx: usize) {
        if (r as usize) < last_use.len() && last_use[r as usize] < idx {
            last_use[r as usize] = idx;
        }
    }
    match stmt {
        Stmt::Op { op, .. } => {
            let (a, b) = op.operands();
            if let Some(ra) = a {
                mark(last_use, ra, idx);
            }
            if let Some(rb) = b {
                mark(last_use, rb, idx);
            }
        }
        Stmt::IfElse {
            cond,
            then_body,
            else_body,
            merges,
            ..
        } => {
            mark(last_use, *cond, idx);
            for s in then_body {
                record_last_use(s, idx, last_use);
            }
            for s in else_body {
                record_last_use(s, idx, last_use);
            }
            for &(t, e, _) in merges {
                mark(last_use, t, idx);
                mark(last_use, e, idx);
            }
        }
        Stmt::RepeatLoop(_) | Stmt::ParamLoop(_) => {}
    }
}

fn apply_remap_stmts(stmts: &mut [Stmt], remap: &HashMap<RegId, RegId>) {
    for s in stmts {
        apply_remap_stmt(s, remap);
    }
}

fn apply_remap_stmt(stmt: &mut Stmt, remap: &HashMap<RegId, RegId>) {
    let m = |r: RegId| -> RegId { remap.get(&r).copied().unwrap_or(r) };
    match stmt {
        Stmt::Op { op, .. } => {
            *op = op.map_operands(m);
        }
        Stmt::IfElse {
            cond,
            then_body,
            else_body,
            merges,
            ..
        } => {
            *cond = m(*cond);
            apply_remap_stmts(then_body, remap);
            apply_remap_stmts(else_body, remap);
            for (t, e, _) in merges {
                *t = m(*t);
                *e = m(*e);
            }
        }
        Stmt::RepeatLoop(lp) => {
            for r in &mut lp.init_regs {
                *r = m(*r);
            }
            apply_remap_stmts(&mut lp.body, remap);
            for r in &mut lp.state_out_regs {
                *r = m(*r);
            }
            for (b, _) in &mut lp.final_extras {
                *b = m(*b);
            }
        }
        Stmt::ParamLoop(lp) => {
            for r in &mut lp.init_regs {
                *r = m(*r);
            }
            apply_remap_stmts(&mut lp.body, remap);
            for r in &mut lp.state_out_regs {
                *r = m(*r);
            }
            for (b, _) in &mut lp.final_extras {
                *b = m(*b);
            }
        }
    }
}

/// Compacts all live `RegId`s into dense `0..num_regs` and converts `Pass1Output` -> `CompiledFn`.
fn compact_to_compiled_fn(p1: Pass1Output) -> CompiledFn {
    let mut base_ps_ops = p1.trailing_ops;
    let mut base_peak_stack = p1.trailing_peak;
    let mut body = Vec::with_capacity(p1.stmts.len());
    for m in p1.stmts {
        if matches!(m.stmt, Stmt::Op { .. } | Stmt::IfElse { .. }) {
            base_ps_ops = base_ps_ops.saturating_add(m.ps_ops);
            // IfElse carries the pending stack peak of its parent block too.
            base_peak_stack = base_peak_stack.max(m.peak_stack);
        }
        body.push(m.stmt);
    }

    let mut reg_map: HashMap<RegId, RegId> = HashMap::new();
    let mut new_reg_types: Vec<RegType> = Vec::new();

    // Reserve `0..num_inputs` for function inputs so input loading is always `regs[0..m]`.
    for i in 0..p1.num_inputs {
        let old = i as RegId;
        reg_map.insert(old, old);
        new_reg_types.push(RegType::Real);
    }

    let mut intern = |old: RegId| -> RegId {
        if let Some(&new_id) = reg_map.get(&old) {
            new_id
        } else {
            let new_id = new_reg_types.len() as RegId;
            reg_map.insert(old, new_id);
            new_reg_types.push(p1.reg_types[old as usize]);
            new_id
        }
    };

    compact_stmts(&mut body, &mut intern);
    let output_regs: Vec<(RegId, RegType)> = p1
        .output_regs
        .into_iter()
        .map(|(r, ty)| (intern(r), ty))
        .collect();

    CompiledFn {
        num_inputs: p1.num_inputs,
        output_regs,
        reg_types: new_reg_types,
        body,
        base_ps_ops,
        max_ps_ops: p1.max_ps_ops,
        max_ps_stack: p1.max_ps_stack,
        base_peak_stack,
        has_fast_int_kernel: false,
        non_neg_zero_input_mask: p1.non_neg_zero_input_mask,
        has_varying_ps_ops: p1.has_varying_ps_ops,
    }
}

fn compact_stmts(stmts: &mut [Stmt], intern: &mut impl FnMut(RegId) -> RegId) {
    for stmt in stmts {
        match stmt {
            Stmt::Op { dst, op } => {
                *op = op.map_operands(&mut *intern);
                *dst = intern(*dst);
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
                merges,
                ..
            } => {
                *cond = intern(*cond);
                compact_stmts(then_body, intern);
                compact_stmts(else_body, intern);
                for (t, e, d) in merges {
                    *t = intern(*t);
                    *e = intern(*e);
                    *d = intern(*d);
                }
            }
            Stmt::RepeatLoop(lp) => {
                for r in &mut lp.init_regs {
                    *r = intern(*r);
                }
                for r in &mut lp.state_in_regs {
                    *r = intern(*r);
                }
                compact_stmts(&mut lp.body, intern);
                for r in &mut lp.state_out_regs {
                    *r = intern(*r);
                }
                for r in &mut lp.exit_regs {
                    *r = intern(*r);
                }
                for (b, e) in &mut lp.final_extras {
                    *b = intern(*b);
                    *e = intern(*e);
                }
            }
            Stmt::ParamLoop(lp) => {
                for r in &mut lp.init_regs {
                    *r = intern(*r);
                }
                for r in &mut lp.state_in_regs {
                    *r = intern(*r);
                }
                compact_stmts(&mut lp.body, intern);
                for r in &mut lp.state_out_regs {
                    *r = intern(*r);
                }
                for r in &mut lp.exit_regs {
                    *r = intern(*r);
                }
                for (b, e) in &mut lp.final_extras {
                    *b = intern(*b);
                    *e = intern(*e);
                }
            }
        }
    }
}

fn pass2_fold_and_compact_fn(p1: Pass1Output) -> CompiledFn {
    let mut p1 = p1;
    pass2_fold_and_compact(&mut p1);
    compact_to_compiled_fn(p1)
}

// ============================================================================
// Pass 3: Exact Bit-Identical Cycle Detection Analysis (Linear Counters)
// ============================================================================

fn pass3_analyze_repeat_loops(func: &mut CompiledFn) {
    let reg_types = &func.reg_types;
    analyze_repeat_loops_in_stmts(&mut func.body, reg_types);
}

fn analyze_repeat_loops_in_stmts(stmts: &mut [Stmt], reg_types: &[RegType]) {
    for stmt in stmts {
        match stmt {
            Stmt::Op { .. } => {}
            Stmt::IfElse {
                then_body,
                else_body,
                ..
            } => {
                analyze_repeat_loops_in_stmts(then_body, reg_types);
                analyze_repeat_loops_in_stmts(else_body, reg_types);
            }
            Stmt::RepeatLoop(lp) => {
                analyze_repeat_loops_in_stmts(&mut lp.body, reg_types);
                analyze_single_repeat_loop(lp, reg_types);
            }
            Stmt::ParamLoop(lp) => {
                analyze_repeat_loops_in_stmts(&mut lp.body, reg_types);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct LinearTrack {
    max_step_abs: i64,
    uses_neg_sub: bool,
}

fn analyze_single_repeat_loop(lp: &mut RepeatLoop, reg_types: &[RegType]) {
    let k = lp.state_in_regs.len();
    lp.brent_state_slots.clear();
    lp.linear_counters.clear();

    // Collect constant definitions inside `lp.body` so we know exact integer deltas.
    let mut const_ints: HashMap<RegId, i32> = HashMap::new();
    let mut const_reals: HashMap<RegId, f64> = HashMap::new();
    collect_body_consts(&lp.body, &mut const_ints, &mut const_reals);

    for slot_idx in 0..k {
        let in_r = lp.state_in_regs[slot_idx];
        let out_r = lp.state_out_regs[slot_idx];
        let ty = reg_types[in_r as usize];

        if ty == RegType::Bool {
            lp.brent_state_slots.push(slot_idx);
            continue;
        }

        if let Some(track) =
            check_pure_linear_counter(lp, slot_idx, in_r, out_r, ty, &const_ints, &const_reals)
        {
            lp.linear_counters.push(LinearCounter {
                slot_idx,
                ty,
                max_step_abs: track.max_step_abs,
                uses_neg_sub: track.uses_neg_sub,
            });
        } else {
            lp.brent_state_slots.push(slot_idx);
        }
    }
}

fn collect_body_consts(
    stmts: &[Stmt],
    const_ints: &mut HashMap<RegId, i32>,
    const_reals: &mut HashMap<RegId, f64>,
) {
    for stmt in stmts {
        match stmt {
            Stmt::Op {
                dst,
                op: RegOp::ConstInt(v),
            } => {
                const_ints.insert(*dst, *v);
            }
            Stmt::Op {
                dst,
                op: RegOp::ConstReal(v),
            } => {
                const_reals.insert(*dst, *v);
            }
            Stmt::IfElse {
                then_body,
                else_body,
                ..
            } => {
                collect_body_consts(then_body, const_ints, const_reals);
                collect_body_consts(else_body, const_ints, const_reals);
            }
            _ => {}
        }
    }
}

fn is_exact_int_delta_f64(v: f64) -> Option<i64> {
    if v.is_finite() && v.fract() == 0.0 && v.abs() <= 1e12 {
        Some(v.abs() as i64)
    } else {
        None
    }
}

fn check_pure_linear_counter(
    lp: &RepeatLoop,
    slot_idx: usize,
    in_r: RegId,
    out_r: RegId,
    ty: RegType,
    const_ints: &HashMap<RegId, i32>,
    const_reals: &HashMap<RegId, f64>,
) -> Option<LinearTrack> {
    let mut linear_map: HashMap<RegId, LinearTrack> = HashMap::new();
    linear_map.insert(
        in_r,
        LinearTrack {
            max_step_abs: 0,
            uses_neg_sub: false,
        },
    );

    if !trace_linear_stmts(&lp.body, ty, const_ints, const_reals, &mut linear_map) {
        return None;
    }

    // `out_r` must be a pure linear function of `in_r`.
    let out_track = *linear_map.get(&out_r)?;

    // Read-isolation: NO other state output or final_extra may depend on any reg in `linear_map`.
    for (j, &other_out) in lp.state_out_regs.iter().enumerate() {
        if j != slot_idx && linear_map.contains_key(&other_out) {
            return None;
        }
    }
    for &(extra_b, _) in &lp.final_extras {
        if linear_map.contains_key(&extra_b) {
            return None;
        }
    }

    Some(out_track)
}

fn trace_linear_stmts(
    stmts: &[Stmt],
    ty: RegType,
    const_ints: &HashMap<RegId, i32>,
    const_reals: &HashMap<RegId, f64>,
    linear_map: &mut HashMap<RegId, LinearTrack>,
) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Op { dst, op } => {
                let (a, b) = op.operands();
                let a_lin = a.and_then(|r| linear_map.get(&r).copied());
                let b_lin = b.and_then(|r| linear_map.get(&r).copied());
                if a_lin.is_none() && b_lin.is_none() {
                    continue;
                }
                // If both operands are linear, it's not a constant-delta update (e.g. `c + c`).
                if a_lin.is_some() && b_lin.is_some() {
                    return false;
                }
                match (*op, ty) {
                    (RegOp::Move(_), _) => {
                        linear_map.insert(*dst, a_lin.unwrap());
                    }
                    (RegOp::AddR(ra, rb), RegType::Real) => {
                        let (base, other) = if let Some(t) = a_lin {
                            (t, rb)
                        } else {
                            (b_lin.unwrap(), ra)
                        };
                        let Some(&c) = const_reals.get(&other) else {
                            return false;
                        };
                        let Some(dc) = is_exact_int_delta_f64(c) else {
                            return false;
                        };
                        linear_map.insert(
                            *dst,
                            LinearTrack {
                                max_step_abs: base.max_step_abs.saturating_add(dc),
                                uses_neg_sub: base.uses_neg_sub,
                            },
                        );
                    }
                    (RegOp::SubR(_, rb), RegType::Real) => {
                        let Some(base) = a_lin else {
                            return false;
                        };
                        let Some(&c) = const_reals.get(&rb) else {
                            return false;
                        };
                        let Some(dc) = is_exact_int_delta_f64(c) else {
                            return false;
                        };
                        linear_map.insert(
                            *dst,
                            LinearTrack {
                                max_step_abs: base.max_step_abs.saturating_add(dc),
                                uses_neg_sub: base.uses_neg_sub,
                            },
                        );
                    }
                    // `-(c - x) == x + (-c)` when not crossing 0.0
                    (RegOp::NegSubR(ra, _), RegType::Real) => {
                        let Some(base) = b_lin else {
                            return false;
                        };
                        let Some(&c) = const_reals.get(&ra) else {
                            return false;
                        };
                        let Some(dc) = is_exact_int_delta_f64(c) else {
                            return false;
                        };
                        linear_map.insert(
                            *dst,
                            LinearTrack {
                                max_step_abs: base.max_step_abs.saturating_add(dc),
                                uses_neg_sub: true,
                            },
                        );
                    }
                    (RegOp::AddIGuard(ra, rb) | RegOp::AddIExact(ra, rb), RegType::Int) => {
                        let (base, other) = if let Some(t) = a_lin {
                            (t, rb)
                        } else {
                            (b_lin.unwrap(), ra)
                        };
                        let Some(&c) = const_ints.get(&other) else {
                            return false;
                        };
                        linear_map.insert(
                            *dst,
                            LinearTrack {
                                max_step_abs: base.max_step_abs.saturating_add(i64::from(c).abs()),
                                uses_neg_sub: base.uses_neg_sub,
                            },
                        );
                    }
                    (RegOp::SubIGuard(_, rb) | RegOp::SubIExact(_, rb), RegType::Int) => {
                        let Some(base) = a_lin else {
                            return false;
                        };
                        let Some(&c) = const_ints.get(&rb) else {
                            return false;
                        };
                        linear_map.insert(
                            *dst,
                            LinearTrack {
                                max_step_abs: base.max_step_abs.saturating_add(i64::from(c).abs()),
                                uses_neg_sub: base.uses_neg_sub,
                            },
                        );
                    }
                    (
                        RegOp::BinConstIGuard {
                            kind: VarBinOpKind::AddI | VarBinOpKind::SubI,
                            imm,
                            ..
                        }
                        | RegOp::BinConstIExact {
                            kind: VarBinOpKind::AddI | VarBinOpKind::SubI,
                            imm,
                            ..
                        },
                        RegType::Int,
                    ) => {
                        let Some(base) = a_lin else {
                            return false;
                        };
                        linear_map.insert(
                            *dst,
                            LinearTrack {
                                max_step_abs: base
                                    .max_step_abs
                                    .saturating_add(i64::from(imm).abs()),
                                uses_neg_sub: base.uses_neg_sub,
                            },
                        );
                    }
                    // Any other op reading the counter (comparison, mul, div, etc.) disqualifies it!
                    _ => return false,
                }
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
                merges,
                ..
            } => {
                // Counter must NEVER be read by a branch condition!
                if linear_map.contains_key(cond) {
                    return false;
                }
                if !trace_linear_stmts(then_body, ty, const_ints, const_reals, linear_map) {
                    return false;
                }
                if !trace_linear_stmts(else_body, ty, const_ints, const_reals, linear_map) {
                    return false;
                }
                for &(t, e, dst) in merges {
                    let tl = linear_map.get(&t).copied();
                    let el = linear_map.get(&e).copied();
                    match (tl, el) {
                        (None, None) => {}
                        (Some(lt), Some(le)) => {
                            linear_map.insert(
                                dst,
                                LinearTrack {
                                    max_step_abs: lt.max_step_abs.max(le.max_step_abs),
                                    uses_neg_sub: lt.uses_neg_sub || le.uses_neg_sub,
                                },
                            );
                        }
                        // Mixed linear and non-linear on branches -> not a pure linear counter!
                        _ => return false,
                    }
                }
            }
            Stmt::RepeatLoop(_) | Stmt::ParamLoop(_) => {
                // Conservative: nested loops disqualify outer counter tracking.
                return false;
            }
        }
    }
    true
}

// ============================================================================
// Pass 4: Static Interval Analysis & Exact Integer-Lane Fast Path (`FastIntKernel`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IntRange {
    min: i64,
    max: i64,
}

impl IntRange {
    const FULL_I32: Self = Self {
        min: i32::MIN as i64,
        max: i32::MAX as i64,
    };

    #[inline]
    fn exact(v: i64) -> Self {
        Self { min: v, max: v }
    }

    #[inline]
    fn fits_i32(self) -> bool {
        self.min >= i32::MIN as i64 && self.max <= i32::MAX as i64
    }

    #[inline]
    fn join(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline]
    fn is_subset_of(self, other: Self) -> bool {
        self.min >= other.min && self.max <= other.max
    }

    #[inline]
    fn add(self, other: Self) -> Self {
        Self {
            min: self.min.saturating_add(other.min),
            max: self.max.saturating_add(other.max),
        }
    }

    #[inline]
    fn sub(self, other: Self) -> Self {
        Self {
            min: self.min.saturating_sub(other.max),
            max: self.max.saturating_sub(other.min),
        }
    }

    #[inline]
    fn mul(self, other: Self) -> Self {
        let corners = [
            i128::from(self.min) * i128::from(other.min),
            i128::from(self.min) * i128::from(other.max),
            i128::from(self.max) * i128::from(other.min),
            i128::from(self.max) * i128::from(other.max),
        ];
        let lo = *corners.iter().min().unwrap();
        let hi = *corners.iter().max().unwrap();
        Self {
            min: lo.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
            max: hi.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
        }
    }

    #[inline]
    fn bit_and(self, other: Self) -> Self {
        if other.min >= 0 && other.max >= 0 {
            let hi = if self.min >= 0 {
                self.max.min(other.max)
            } else {
                other.max
            };
            return Self { min: 0, max: hi };
        }
        if self.min >= 0 && self.max >= 0 {
            return Self {
                min: 0,
                max: self.max,
            };
        }
        Self::FULL_I32
    }

    #[inline]
    fn bit_or_or_xor(self, other: Self) -> Self {
        if self.min >= 0 && other.min >= 0 {
            let u = (self.max as u64) | (other.max as u64);
            let mask = if u == 0 {
                0
            } else {
                let bits = 64 - u.leading_zeros();
                if bits >= 31 {
                    i32::MAX as i64
                } else {
                    (1i64 << bits) - 1
                }
            };
            return Self { min: 0, max: mask };
        }
        Self::FULL_I32
    }

    #[inline]
    fn rem_pos_divisor(self, div: Self) -> Self {
        if div.min >= 1 {
            let max_rem = div.max - 1;
            if self.min >= 0 {
                Self {
                    min: 0,
                    max: self.max.min(max_rem),
                }
            } else {
                Self {
                    min: -max_rem,
                    max: max_rem,
                }
            }
        } else {
            Self::FULL_I32
        }
    }

    #[inline]
    fn idiv_pos_divisor(self, div: Self) -> Self {
        if div.min >= 1 {
            Self {
                min: if self.min < 0 {
                    self.min / div.min
                } else {
                    self.min / div.max
                },
                max: if self.max > 0 {
                    self.max / div.min
                } else {
                    self.max / div.max
                },
            }
        } else {
            Self::FULL_I32
        }
    }

    #[inline]
    fn bitshift(self, shift: Self) -> Self {
        if shift.min == shift.max {
            let s = shift.min;
            if s <= -32 || s >= 32 {
                return Self::exact(0);
            }
            if s < 0 {
                let sh = (-s) as u32;
                if self.min >= 0 {
                    return Self {
                        min: self.min >> sh,
                        max: self.max >> sh,
                    };
                }
                return Self {
                    min: 0,
                    max: (u32::MAX >> sh) as i64,
                };
            }
            if s > 0 {
                let sh = s as u32;
                if self.min >= 0 && self.max <= ((i32::MAX as i64) >> sh) {
                    return Self {
                        min: self.min << sh,
                        max: self.max << sh,
                    };
                }
            }
            if s == 0 {
                return self;
            }
        }
        Self::FULL_I32
    }
}

#[derive(Debug, Clone, Copy)]
struct RealRange {
    min: f64,
    max: f64,
}

impl RealRange {
    fn from_pair(lo: f64, hi: f64) -> Self {
        Self { min: lo, max: hi }
    }

    fn join(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }
}

fn pass4_specialize(func: &mut CompiledFn, domain: &[(f64, f64)]) {
    let n_regs = func.reg_types.len();
    let mut int_ranges: Vec<Option<IntRange>> = vec![None; n_regs];
    let mut real_ranges: Vec<Option<RealRange>> = vec![None; n_regs];

    for (i, &(d0, d1)) in domain.iter().enumerate() {
        if i < n_regs {
            real_ranges[i] = Some(RealRange::from_pair(d0, d1));
        }
    }

    specialize_stmts(
        &mut func.body,
        &func.reg_types,
        &mut int_ranges,
        &mut real_ranges,
    );
}

/// Lifetimes of the registers of a program, in the order its statements are written.
struct Lifetimes {
    pos: usize,
    /// Position of each definition; `None` until it is seen.
    def: Vec<Option<usize>>,
    last: Vec<usize>,
    /// Definitions in order.
    order: Vec<RegId>,
    /// Open branches and loops: where each starts and the outer registers it reads.
    open: Vec<(usize, Vec<RegId>)>,
    /// Every register is defined once, and before it is read.
    sound: bool,
}

impl Lifetimes {
    fn define(&mut self, r: RegId) {
        self.sound &= self.def[r as usize].is_none();
        self.def[r as usize] = Some(self.pos);
        self.last[r as usize] = self.last[r as usize].max(self.pos);
        self.order.push(r);
    }

    fn read(&mut self, r: RegId) {
        let Some(def) = self.def[r as usize] else {
            self.sound = false;
            return;
        };
        self.last[r as usize] = self.last[r as usize].max(self.pos);
        if let Some((start, outer)) = self.open.last_mut()
            && def < *start
        {
            outer.push(r);
        }
    }

    fn enter(&mut self) {
        self.pos += 1;
        self.open.push((self.pos, Vec::new()));
    }

    /// Outer registers read inside live until the end: a loop reads them again on every
    /// iteration, and a branch may be run again lane by lane.
    fn leave(&mut self) {
        let (_, outer) = self.open.pop().unwrap_or_default();
        for r in outer {
            self.read(r);
        }
    }

    fn visit(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            match stmt {
                Stmt::Op { dst, op } => {
                    self.pos += 1;
                    let (a, b) = op.operands();
                    a.into_iter().chain(b).for_each(|r| self.read(r));
                    self.define(*dst);
                }
                Stmt::IfElse {
                    cond,
                    then_body,
                    else_body,
                    merges,
                    ..
                } => {
                    self.enter();
                    self.read(*cond);
                    self.visit(then_body);
                    self.visit(else_body);
                    self.pos += 1;
                    for &(t, e, _) in merges {
                        self.read(t);
                        self.read(e);
                    }
                    self.leave();
                    merges.iter().for_each(|&(_, _, d)| self.define(d));
                }
                Stmt::RepeatLoop(lp) => self.visit_loop(
                    [
                        &lp.init_regs,
                        &lp.state_in_regs,
                        &lp.state_out_regs,
                        &lp.exit_regs,
                    ],
                    &lp.final_extras,
                    &lp.body,
                ),
                Stmt::ParamLoop(lp) => self.visit_loop(
                    [
                        &lp.init_regs,
                        &lp.state_in_regs,
                        &lp.state_out_regs,
                        &lp.exit_regs,
                    ],
                    &lp.final_extras,
                    &lp.body,
                ),
            }
        }
    }

    fn visit_loop(
        &mut self,
        [init, state_in, state_out, exit]: [&Vec<RegId>; 4],
        extras: &[(RegId, RegId)],
        body: &[Stmt],
    ) {
        self.enter();
        init.iter().for_each(|&r| self.read(r));
        state_in.iter().for_each(|&r| self.define(r));
        self.visit(body);
        self.pos += 1;
        state_in.iter().chain(state_out).for_each(|&r| self.read(r));
        extras.iter().for_each(|&(b, _)| self.read(b));
        self.leave();
        exit.iter().for_each(|&r| self.define(r));
        extras.iter().for_each(|&(_, e)| self.define(e));
    }
}

/// Lets registers that are never alive at once share a place, so that a program of any length
/// works on a small register file: evaluating it clears, copies and caches that file.
fn pass5_allocate_registers(func: &mut CompiledFn) {
    fn remap_kernels(stmts: &mut [Stmt], place: &[RegId]) {
        for stmt in stmts {
            match stmt {
                Stmt::Op { .. } => {}
                Stmt::IfElse {
                    then_body,
                    else_body,
                    ..
                } => {
                    remap_kernels(then_body, place);
                    remap_kernels(else_body, place);
                }
                Stmt::RepeatLoop(lp) => {
                    remap_kernels(&mut lp.body, place);
                    if let Some(fk) = &mut lp.flat_kernel {
                        for (r, _, _) in &mut fk.invariant_loads {
                            *r = place[*r as usize];
                        }
                        for (_, _, r) in &mut fk.final_extra_locals {
                            *r = place[*r as usize];
                        }
                    }
                }
                Stmt::ParamLoop(lp) => {
                    remap_kernels(&mut lp.body, place);
                    if let Some(kernel) = &mut lp.fast_int_kernel {
                        for (r, _) in &mut kernel.invariant_loads {
                            *r = place[*r as usize];
                        }
                        for (_, r) in &mut kernel.final_extra_kregs {
                            *r = place[*r as usize];
                        }
                    }
                }
            }
        }
    }

    let n = func.reg_types.len();
    let mut lives = Lifetimes {
        pos: 0,
        def: vec![None; n],
        last: vec![0; n],
        order: Vec::with_capacity(n),
        open: Vec::new(),
        sound: true,
    };
    (0..func.num_inputs).for_each(|r| lives.define(r as RegId));
    lives.visit(&func.body);
    lives.pos += 1;
    func.output_regs.iter().for_each(|&(r, _)| lives.read(r));
    if !lives.sound {
        return;
    }

    // Inputs keep the first places, in order: nothing is free when they are given out.
    let mut place = vec![0 as RegId; n];
    let mut free: Vec<RegId> = Vec::new();
    let mut busy = std::collections::BinaryHeap::new();
    let mut places = 0 as RegId;
    for &r in &lives.order {
        let now = lives.def[r as usize].unwrap_or(0);
        while let Some(&std::cmp::Reverse((last, p))) = busy.peek()
            && last < now
        {
            busy.pop();
            free.push(p);
        }
        let p = free.pop().unwrap_or_else(|| {
            places += 1;
            places - 1
        });
        place[r as usize] = p;
        busy.push(std::cmp::Reverse((lives.last[r as usize], p)));
    }
    compact_stmts(&mut func.body, &mut |r| place[r as usize]);
    remap_kernels(&mut func.body, &place);
    for (r, _) in &mut func.output_regs {
        *r = place[*r as usize];
    }
    // The types were those of the registers; only the number of places matters from here on.
    func.reg_types.truncate(places as usize);
}

fn eval_op_ranges(
    op: &mut RegOp,
    int_ranges: &[Option<IntRange>],
    real_ranges: &[Option<RealRange>],
    param_int_ranges: &[IntRange],
    param_op_masks: &[u16],
) -> (Option<IntRange>, Option<RealRange>) {
    fn eval_bin_kind_range(kind: VarBinOpKind, ra: IntRange, rb: IntRange) -> (IntRange, bool) {
        match kind {
            VarBinOpKind::AddI => {
                let r = ra.add(rb);
                (r, r.fits_i32())
            }
            VarBinOpKind::SubI => {
                let r = ra.sub(rb);
                (r, r.fits_i32())
            }
            VarBinOpKind::MulI => {
                let r = ra.mul(rb);
                (r, r.fits_i32())
            }
            VarBinOpKind::BitAnd => (ra.bit_and(rb), true),
            VarBinOpKind::BitOr | VarBinOpKind::BitXor => (ra.bit_or_or_xor(rb), true),
            VarBinOpKind::ModI => (ra.rem_pos_divisor(rb), true),
            VarBinOpKind::IdivI => (ra.idiv_pos_divisor(rb), true),
            VarBinOpKind::BitShift => (ra.bitshift(rb), true),
        }
    }
    match *op {
        RegOp::ConstInt(v) => (Some(IntRange::exact(i64::from(v))), None),
        RegOp::ConstReal(v) => (None, Some(RealRange::from_pair(v, v))),
        RegOp::ParamInt(col) => (param_int_ranges.get(col as usize).copied(), None),
        RegOp::Move(a) => (int_ranges[a as usize], real_ranges[a as usize]),
        RegOp::IntToReal(a) => {
            let rr =
                int_ranges[a as usize].map(|r| RealRange::from_pair(r.min as f64, r.max as f64));
            (None, rr)
        }
        RegOp::CviR(a) => {
            let ir = real_ranges[a as usize].map_or(IntRange::FULL_I32, |r| {
                let lo = r.min.trunc();
                let hi = r.max.trunc();
                if lo >= f64::from(i32::MIN) && hi <= f64::from(i32::MAX) {
                    IntRange {
                        min: lo as i64,
                        max: hi as i64,
                    }
                } else {
                    IntRange::FULL_I32
                }
            });
            (Some(ir), None)
        }
        RegOp::AddR(a, b) => {
            let rr = match (real_ranges[a as usize], real_ranges[b as usize]) {
                (Some(ra), Some(rb)) => {
                    let lo = ra.min + rb.min;
                    let hi = ra.max + rb.max;
                    if lo.is_finite() && hi.is_finite() {
                        Some(RealRange::from_pair(lo, hi))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            (None, rr)
        }
        RegOp::SubR(a, b) => {
            let rr = match (real_ranges[a as usize], real_ranges[b as usize]) {
                (Some(ra), Some(rb)) => {
                    let lo = ra.min - rb.max;
                    let hi = ra.max - rb.min;
                    if lo.is_finite() && hi.is_finite() {
                        Some(RealRange::from_pair(lo, hi))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            (None, rr)
        }
        RegOp::MulR(a, b) => {
            let rr = match (real_ranges[a as usize], real_ranges[b as usize]) {
                (Some(ra), Some(rb)) => {
                    let ps = [
                        ra.min * rb.min,
                        ra.min * rb.max,
                        ra.max * rb.min,
                        ra.max * rb.max,
                    ];
                    if ps.iter().all(|v| v.is_finite()) {
                        let lo = ps.iter().copied().fold(f64::INFINITY, f64::min);
                        let hi = ps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        Some(RealRange::from_pair(lo, hi))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            (None, rr)
        }
        RegOp::FloorR(a) => (
            None,
            real_ranges[a as usize].map(|r| RealRange::from_pair(r.min.floor(), r.max.floor())),
        ),
        RegOp::CeilR(a) => (
            None,
            real_ranges[a as usize].map(|r| RealRange::from_pair(r.min.ceil(), r.max.ceil())),
        ),
        RegOp::RoundR(a) => (
            None,
            real_ranges[a as usize].map(|r| RealRange::from_pair(ps_round(r.min), ps_round(r.max))),
        ),
        RegOp::TruncR(a) => (
            None,
            real_ranges[a as usize].map(|r| RealRange::from_pair(r.min.trunc(), r.max.trunc())),
        ),
        RegOp::AddIGuard(a, b) | RegOp::AddIExact(a, b) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = int_ranges[b as usize].unwrap_or(IntRange::FULL_I32);
            let res = ra.add(rb);
            if res.fits_i32() {
                *op = RegOp::AddIExact(a, b);
                (Some(res), None)
            } else {
                (Some(IntRange::FULL_I32), None)
            }
        }
        RegOp::SubIGuard(a, b) | RegOp::SubIExact(a, b) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = int_ranges[b as usize].unwrap_or(IntRange::FULL_I32);
            let res = ra.sub(rb);
            if res.fits_i32() {
                *op = RegOp::SubIExact(a, b);
                (Some(res), None)
            } else {
                (Some(IntRange::FULL_I32), None)
            }
        }
        RegOp::MulIGuard(a, b) | RegOp::MulIExact(a, b) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = int_ranges[b as usize].unwrap_or(IntRange::FULL_I32);
            let res = ra.mul(rb);
            if res.fits_i32() {
                *op = RegOp::MulIExact(a, b);
                (Some(res), None)
            } else {
                (Some(IntRange::FULL_I32), None)
            }
        }
        RegOp::NegIGuard(a) | RegOp::NegIExact(a) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let res = IntRange {
                min: -ra.max,
                max: -ra.min,
            };
            if res.fits_i32() {
                *op = RegOp::NegIExact(a);
                (Some(res), None)
            } else {
                (Some(IntRange::FULL_I32), None)
            }
        }
        RegOp::AbsIGuard(a) | RegOp::AbsIExact(a) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            if ra.min > i32::MIN as i64 {
                let hi = ra.min.abs().max(ra.max.abs());
                let lo = if ra.min <= 0 && ra.max >= 0 {
                    0
                } else {
                    ra.min.abs().min(ra.max.abs())
                };
                *op = RegOp::AbsIExact(a);
                (Some(IntRange { min: lo, max: hi }), None)
            } else {
                (Some(IntRange::FULL_I32), None)
            }
        }
        RegOp::BitAnd(a, b) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = int_ranges[b as usize].unwrap_or(IntRange::FULL_I32);
            (Some(ra.bit_and(rb)), None)
        }
        RegOp::BitOr(a, b) | RegOp::BitXor(a, b) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = int_ranges[b as usize].unwrap_or(IntRange::FULL_I32);
            (Some(ra.bit_or_or_xor(rb)), None)
        }
        RegOp::BitNot(_) => (Some(IntRange::FULL_I32), None),
        RegOp::BitShift(a, b) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = int_ranges[b as usize].unwrap_or(IntRange::FULL_I32);
            (Some(ra.bitshift(rb)), None)
        }
        RegOp::ModI(a, b) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = int_ranges[b as usize].unwrap_or(IntRange::FULL_I32);
            (Some(ra.rem_pos_divisor(rb)), None)
        }
        RegOp::IdivI(a, b) => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = int_ranges[b as usize].unwrap_or(IntRange::FULL_I32);
            (Some(ra.idiv_pos_divisor(rb)), None)
        }
        RegOp::BinConstIGuard { kind, a, imm } | RegOp::BinConstIExact { kind, a, imm } => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = IntRange::exact(i64::from(imm));
            let (res, fits) = eval_bin_kind_range(kind, ra, rb);
            if fits {
                *op = RegOp::BinConstIExact { kind, a, imm };
                (Some(res), None)
            } else {
                (Some(IntRange::FULL_I32), None)
            }
        }
        RegOp::BinParamI { kind, a, param_col } => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = param_int_ranges
                .get(param_col as usize)
                .copied()
                .unwrap_or(IntRange::FULL_I32);
            let (res, fits) = eval_bin_kind_range(kind, ra, rb);
            (Some(if fits { res } else { IntRange::FULL_I32 }), None)
        }
        RegOp::VarBinOrConstI {
            a,
            alt_b,
            param_col,
            op_col,
        } => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rp = param_int_ranges
                .get(param_col as usize)
                .copied()
                .unwrap_or(IntRange::FULL_I32);
            let mask = param_op_masks.get(op_col as usize).copied().unwrap_or(0);
            let rb = if alt_b != RegId::MAX && (mask & 0x8000) != 0 {
                let r_alt = int_ranges[alt_b as usize].unwrap_or(IntRange::FULL_I32);
                if (mask & 0x4000) != 0 {
                    rp.join(r_alt)
                } else {
                    r_alt
                }
            } else {
                rp
            };
            let mut acc: Option<IntRange> = None;
            let mut push = |r: IntRange| {
                acc = Some(match acc {
                    Some(prev) => prev.join(r),
                    None => r,
                });
            };
            if (mask & (1 << VarBinOpKind::AddI as u8)) != 0 {
                push(ra.add(rb));
            }
            if (mask & (1 << VarBinOpKind::SubI as u8)) != 0 {
                push(ra.sub(rb));
            }
            if (mask & (1 << VarBinOpKind::MulI as u8)) != 0 {
                push(ra.mul(rb));
            }
            if (mask & (1 << VarBinOpKind::BitAnd as u8)) != 0 {
                push(ra.bit_and(rb));
            }
            if (mask & (1 << VarBinOpKind::BitOr as u8)) != 0
                || (mask & (1 << VarBinOpKind::BitXor as u8)) != 0
            {
                push(ra.bit_or_or_xor(rb));
            }
            if (mask & (1 << VarBinOpKind::ModI as u8)) != 0 {
                push(ra.rem_pos_divisor(rb));
            }
            if (mask & (1 << VarBinOpKind::IdivI as u8)) != 0 {
                push(ra.idiv_pos_divisor(rb));
            }
            if (mask & (1 << VarBinOpKind::BitShift as u8)) != 0 {
                push(ra.bitshift(rb));
            }
            (Some(acc.unwrap_or(IntRange::FULL_I32)), None)
        }
        RegOp::VarBinI { a, b, op_col } => {
            let ra = int_ranges[a as usize].unwrap_or(IntRange::FULL_I32);
            let rb = int_ranges[b as usize].unwrap_or(IntRange::FULL_I32);
            let mask = param_op_masks.get(op_col as usize).copied().unwrap_or(0);
            let mut acc: Option<IntRange> = None;
            let mut push = |r: IntRange| {
                acc = Some(match acc {
                    Some(prev) => prev.join(r),
                    None => r,
                });
            };
            if (mask & (1 << VarBinOpKind::AddI as u8)) != 0 {
                push(ra.add(rb));
            }
            if (mask & (1 << VarBinOpKind::SubI as u8)) != 0 {
                push(ra.sub(rb));
            }
            if (mask & (1 << VarBinOpKind::MulI as u8)) != 0 {
                push(ra.mul(rb));
            }
            if (mask & (1 << VarBinOpKind::BitAnd as u8)) != 0 {
                push(ra.bit_and(rb));
            }
            if (mask & (1 << VarBinOpKind::BitOr as u8)) != 0
                || (mask & (1 << VarBinOpKind::BitXor as u8)) != 0
            {
                push(ra.bit_or_or_xor(rb));
            }
            if (mask & (1 << VarBinOpKind::ModI as u8)) != 0 {
                push(ra.rem_pos_divisor(rb));
            }
            if (mask & (1 << VarBinOpKind::IdivI as u8)) != 0 {
                push(ra.idiv_pos_divisor(rb));
            }
            if (mask & (1 << VarBinOpKind::BitShift as u8)) != 0 {
                push(ra.bitshift(rb));
            }
            (Some(acc.unwrap_or(IntRange::FULL_I32)), None)
        }
        _ => (None, None),
    }
}

fn specialize_stmts(
    stmts: &mut [Stmt],
    reg_types: &[RegType],
    int_ranges: &mut [Option<IntRange>],
    real_ranges: &mut [Option<RealRange>],
) {
    for stmt in stmts {
        match stmt {
            Stmt::Op { dst, op } => {
                let (ir, rr) = eval_op_ranges(op, int_ranges, real_ranges, &[], &[]);
                int_ranges[*dst as usize] = ir;
                real_ranges[*dst as usize] = rr;
            }
            Stmt::IfElse {
                then_body,
                else_body,
                merges,
                ..
            } => {
                // Every register is defined once, so neither branch can disturb the ranges that the
                // other one reads. Copying the tables here would cost ifs x registers.
                specialize_stmts(then_body, reg_types, int_ranges, real_ranges);
                specialize_stmts(else_body, reg_types, int_ranges, real_ranges);
                for &(t, e, dst) in merges.iter() {
                    int_ranges[dst as usize] =
                        match (int_ranges[t as usize], int_ranges[e as usize]) {
                            (Some(a), Some(b)) => Some(a.join(b)),
                            _ => None,
                        };
                    real_ranges[dst as usize] =
                        match (real_ranges[t as usize], real_ranges[e as usize]) {
                            (Some(a), Some(b)) => Some(a.join(b)),
                            _ => None,
                        };
                }
            }
            Stmt::RepeatLoop(lp) => {
                // Compile into a flattened, 8-wide active-lane SIMD kernel when possible.
                lp.flat_kernel = try_build_flat_repeat_kernel(lp, reg_types);
                // Propagate ranges conservatively for exit registers (could iterate).
                for &r in &lp.exit_regs {
                    if reg_types[r as usize] == RegType::Int {
                        int_ranges[r as usize] = Some(IntRange::FULL_I32);
                    }
                }
            }
            Stmt::ParamLoop(lp) => {
                specialize_param_loop(lp, reg_types, int_ranges, real_ranges);
            }
        }
    }
}

fn specialize_param_loop(
    lp: &mut ParamLoop,
    reg_types: &[RegType],
    int_ranges: &mut [Option<IntRange>],
    real_ranges: &mut [Option<RealRange>],
) {
    // Compute exact per-column min/max for `param_ints` and exact op bitmasks for `param_ops`.
    let mut param_int_ranges = vec![
        IntRange {
            min: i64::MAX,
            max: i64::MIN,
        };
        lp.int_param_cols
    ];
    for iter in 0..lp.count {
        let base = iter * lp.int_param_cols;
        for (col, range) in param_int_ranges.iter_mut().enumerate() {
            let v = i64::from(lp.param_ints[base + col]);
            range.min = range.min.min(v);
            range.max = range.max.max(v);
        }
    }

    let mut param_op_masks = vec![0u16; lp.op_param_cols];
    for iter in 0..lp.count {
        let base = iter * lp.op_param_cols;
        for (col, mask) in param_op_masks.iter_mut().enumerate() {
            let raw = lp.param_ops[base + col];
            let kind = raw & 0x7F;
            if kind < 14 {
                *mask |= 1u16 << kind;
            }
            if (raw & 0x80) != 0 {
                *mask |= 0x8000;
            } else {
                *mask |= 0x4000;
            }
        }
    }

    // Check if body is straight-line integer-only!
    let all_int_straight = lp.body.iter().all(|s| match s {
        Stmt::Op { dst, .. } => reg_types[*dst as usize] == RegType::Int,
        _ => false,
    }) && lp
        .state_in_regs
        .iter()
        .all(|&r| reg_types[r as usize] == RegType::Int);

    if !all_int_straight {
        for &r in &lp.exit_regs {
            if reg_types[r as usize] == RegType::Int {
                int_ranges[r as usize] = Some(IntRange::FULL_I32);
            }
        }
        return;
    }

    // Fixed-point interval analysis on `lp.body`!
    let k = lp.state_in_regs.len();
    let mut cur_in: Vec<IntRange> = lp
        .init_regs
        .iter()
        .map(|&r| int_ranges[r as usize].unwrap_or(IntRange::FULL_I32))
        .collect();

    let mut body_int_ranges = int_ranges.to_vec();
    let mut body_real_ranges = real_ranges.to_vec();

    // Round six verifies the last widening without changing the assumed inputs.
    for round in 0..=6 {
        for i in 0..k {
            body_int_ranges[lp.state_in_regs[i] as usize] = Some(cur_in[i]);
        }
        for stmt in &lp.body {
            if let Stmt::Op { dst, op } = stmt {
                let mut op_copy = *op;
                let (ir, _) = eval_op_ranges(
                    &mut op_copy,
                    &body_int_ranges,
                    &body_real_ranges,
                    &param_int_ranges,
                    &param_op_masks,
                );
                body_int_ranges[*dst as usize] = ir;
            }
        }
        let mut stable = true;
        for i in 0..k {
            let out_r =
                body_int_ranges[lp.state_out_regs[i] as usize].unwrap_or(IntRange::FULL_I32);
            if !out_r.is_subset_of(cur_in[i]) {
                if round == 6 {
                    // A long dependency chain may still be propagating a widening.
                    // Keep guards and expose no speculative facts to later loops.
                    for &r in lp
                        .exit_regs
                        .iter()
                        .chain(lp.final_extras.iter().map(|(_, r)| r))
                    {
                        int_ranges[r as usize] = Some(IntRange::FULL_I32);
                    }
                    return;
                }
                stable = false;
                if round >= 3 {
                    // Widen to FULL_I32 if not converging quickly
                    cur_in[i] = IntRange::FULL_I32;
                } else {
                    cur_in[i] = cur_in[i].join(out_r);
                }
            }
        }
        if stable {
            break;
        }
    }

    // Final pass with stabilized `cur_in` to upgrade `Guard` -> `Exact` and record final ranges!
    for i in 0..k {
        body_int_ranges[lp.state_in_regs[i] as usize] = Some(cur_in[i]);
    }
    for stmt in &mut lp.body {
        if let Stmt::Op { dst, op } = stmt {
            let (ir, rr) = eval_op_ranges(
                op,
                &body_int_ranges,
                &body_real_ranges,
                &param_int_ranges,
                &param_op_masks,
            );
            body_int_ranges[*dst as usize] = ir;
            body_real_ranges[*dst as usize] = rr;
        }
    }

    // Export post-loop ranges to outer scope!
    for i in 0..k {
        int_ranges[lp.exit_regs[i] as usize] = body_int_ranges[lp.state_out_regs[i] as usize];
    }
    for &(b, e) in &lp.final_extras {
        int_ranges[e as usize] = body_int_ranges[b as usize];
    }

    // Try compiling into a specialized `FastIntKernel`!
    lp.fast_int_kernel =
        try_build_fast_int_kernel(lp, &body_int_ranges, &param_int_ranges, &param_op_masks);
}

fn try_build_fast_int_kernel(
    lp: &ParamLoop,
    int_ranges: &[Option<IntRange>],
    param_int_ranges: &[IntRange],
    param_op_masks: &[u16],
) -> Option<FastIntKernel> {
    // Count uses of each register in `lp.body` + `state_out_regs` + `final_extras` so we can
    // fuse single-use `ParamInt` and `ConstInt` loads directly into binary ops!
    let mut use_count: HashMap<RegId, usize> = HashMap::new();
    let mut param_def: HashMap<RegId, u16> = HashMap::new();
    let mut const_def: HashMap<RegId, i32> = HashMap::new();

    for stmt in &lp.body {
        let Stmt::Op { dst, op } = stmt else {
            return None;
        };
        let (a, b) = op.operands();
        if let Some(ra) = a {
            *use_count.entry(ra).or_insert(0) += 1;
        }
        if let Some(rb) = b {
            *use_count.entry(rb).or_insert(0) += 1;
        }
        match *op {
            RegOp::ParamInt(col) => {
                param_def.insert(*dst, col);
            }
            RegOp::ConstInt(v) => {
                const_def.insert(*dst, v);
            }
            _ => {}
        }
    }
    for &r in &lp.state_out_regs {
        *use_count.entry(r).or_insert(0) += 1;
    }
    for &(b, _) in &lp.final_extras {
        *use_count.entry(b).or_insert(0) += 1;
    }

    // Verify EVERY op in `lp.body` is proven overflow-free and infallible!
    let mut fused_regs: HashMap<RegId, bool> = HashMap::new();
    for stmt in &lp.body {
        let Stmt::Op { op, .. } = stmt else {
            return None;
        };
        match *op {
            RegOp::AddIGuard(_, _)
            | RegOp::SubIGuard(_, _)
            | RegOp::MulIGuard(_, _)
            | RegOp::NegIGuard(_)
            | RegOp::AbsIGuard(_)
            | RegOp::BinConstIGuard { .. } => {
                // Overflow not statically ruled out -> keep general checked ParamLoop.
                return None;
            }
            RegOp::BinConstIExact { kind, imm, .. } => {
                if matches!(kind, VarBinOpKind::ModI | VarBinOpKind::IdivI) && imm < 1 {
                    return None;
                }
            }
            RegOp::BinParamI { kind, a, param_col } => {
                let ra = int_ranges[a as usize]?;
                let rb = param_int_ranges[param_col as usize];
                match kind {
                    VarBinOpKind::AddI if !ra.add(rb).fits_i32() => return None,
                    VarBinOpKind::SubI if !ra.sub(rb).fits_i32() => return None,
                    VarBinOpKind::MulI if !ra.mul(rb).fits_i32() => return None,
                    VarBinOpKind::ModI | VarBinOpKind::IdivI if rb.min < 1 => return None,
                    _ => {}
                }
            }
            RegOp::VarBinOrConstI {
                a,
                alt_b,
                param_col,
                op_col,
            } => {
                let ra = int_ranges[a as usize]?;
                let rp = param_int_ranges[param_col as usize];
                let mask = param_op_masks[op_col as usize];
                let rb = if alt_b != RegId::MAX && (mask & 0x8000) != 0 {
                    let r_alt = int_ranges[alt_b as usize]?;
                    if (mask & 0x4000) != 0 {
                        rp.join(r_alt)
                    } else {
                        r_alt
                    }
                } else {
                    rp
                };
                if (mask & (1 << VarBinOpKind::AddI as u8)) != 0 && !ra.add(rb).fits_i32() {
                    return None;
                }
                if (mask & (1 << VarBinOpKind::SubI as u8)) != 0 && !ra.sub(rb).fits_i32() {
                    return None;
                }
                if (mask & (1 << VarBinOpKind::MulI as u8)) != 0 && !ra.mul(rb).fits_i32() {
                    return None;
                }
                if (mask & ((1 << VarBinOpKind::ModI as u8) | (1 << VarBinOpKind::IdivI as u8)))
                    != 0
                {
                    for iter in 0..lp.count {
                        let raw = lp.param_ops[iter * lp.op_param_cols + op_col as usize];
                        let kind = VarBinOpKind::from_u8(raw & 0x7F);
                        if matches!(kind, VarBinOpKind::ModI | VarBinOpKind::IdivI) {
                            if (raw & 0x80) != 0 {
                                if alt_b == RegId::MAX || int_ranges[alt_b as usize]?.min < 1 {
                                    return None;
                                }
                            } else if lp.param_ints[iter * lp.int_param_cols + param_col as usize]
                                < 1
                            {
                                return None;
                            }
                        }
                    }
                }
            }
            RegOp::ModI(_, b) | RegOp::IdivI(_, b) => {
                let rb = int_ranges[b as usize]?;
                if rb.min < 1 {
                    return None;
                }
            }
            RegOp::VarBinI { a, b, op_col } => {
                let ra = int_ranges[a as usize]?;
                let rb = int_ranges[b as usize]?;
                let mask = param_op_masks[op_col as usize];
                if (mask & (1 << VarBinOpKind::AddI as u8)) != 0 && !ra.add(rb).fits_i32() {
                    return None;
                }
                if (mask & (1 << VarBinOpKind::SubI as u8)) != 0 && !ra.sub(rb).fits_i32() {
                    return None;
                }
                if (mask & (1 << VarBinOpKind::MulI as u8)) != 0 && !ra.mul(rb).fits_i32() {
                    return None;
                }
                if (mask & ((1 << VarBinOpKind::ModI as u8) | (1 << VarBinOpKind::IdivI as u8)))
                    != 0
                {
                    // Check divisor >= 1 specifically on every ModI / IdivI iteration!
                    if let Some(&b_col) = param_def.get(&b) {
                        for iter in 0..lp.count {
                            let kind = VarBinOpKind::from_u8(
                                lp.param_ops[iter * lp.op_param_cols + op_col as usize],
                            );
                            if matches!(kind, VarBinOpKind::ModI | VarBinOpKind::IdivI)
                                && lp.param_ints[iter * lp.int_param_cols + b_col as usize] < 1
                            {
                                return None;
                            }
                        }
                    } else if rb.min < 1 {
                        return None;
                    }
                }
            }
            RegOp::ConstInt(_)
            | RegOp::ParamInt(_)
            | RegOp::Move(_)
            | RegOp::AddIExact(_, _)
            | RegOp::SubIExact(_, _)
            | RegOp::MulIExact(_, _)
            | RegOp::NegIExact(_)
            | RegOp::AbsIExact(_)
            | RegOp::BitAnd(_, _)
            | RegOp::BitOr(_, _)
            | RegOp::BitXor(_, _)
            | RegOp::BitNot(_)
            | RegOp::BitShift(_, _) => {}
            _ => return None,
        }
    }

    // Mark single-use `ParamInt` / `ConstInt` registers that will be fused into consumers!
    for stmt in &lp.body {
        let Stmt::Op { op, .. } = stmt else {
            return None;
        };
        match *op {
            RegOp::AddIExact(_, b)
            | RegOp::MulIExact(_, b)
            | RegOp::BitAnd(_, b)
            | RegOp::BitXor(_, b) => {
                if param_def.contains_key(&b) && use_count.get(&b) == Some(&1) {
                    fused_regs.insert(b, true);
                }
            }
            RegOp::ModI(_, b) => {
                if (const_def.contains_key(&b) || param_def.contains_key(&b))
                    && use_count.get(&b) == Some(&1)
                {
                    fused_regs.insert(b, true);
                }
            }
            RegOp::BitShift(_, b) => {
                if const_def.contains_key(&b) && use_count.get(&b) == Some(&1) {
                    fused_regs.insert(b, true);
                }
            }
            RegOp::VarBinI { b, .. } => {
                if param_def.contains_key(&b) && use_count.get(&b) == Some(&1) {
                    fused_regs.insert(b, true);
                }
            }
            _ => {}
        }
    }

    // Allocate dense local `kreg` indices (0..num_kregs <= MAX_KERNEL_REGS).
    let mut reg_to_kreg: HashMap<RegId, u8> = HashMap::new();
    let mut next_kreg: usize = 0;

    fn alloc_kreg_fn(
        reg_to_kreg: &mut HashMap<RegId, u8>,
        next_kreg: &mut usize,
        r: RegId,
    ) -> Option<u8> {
        if let Some(&k) = reg_to_kreg.get(&r) {
            return Some(k);
        }
        if *next_kreg >= MAX_KERNEL_REGS {
            return None;
        }
        let k = *next_kreg as u8;
        *next_kreg += 1;
        reg_to_kreg.insert(r, k);
        Some(k)
    }

    let mut state_in_kregs = Vec::with_capacity(lp.state_in_regs.len());
    for &r in &lp.state_in_regs {
        state_in_kregs.push(alloc_kreg_fn(&mut reg_to_kreg, &mut next_kreg, r)?);
    }

    // Collect loop-invariant external registers read by `lp.body`.
    let mut body_defined: HashMap<RegId, bool> = HashMap::new();
    for &r in &lp.state_in_regs {
        body_defined.insert(r, true);
    }
    for stmt in &lp.body {
        if let Stmt::Op { dst, .. } = stmt {
            body_defined.insert(*dst, true);
        }
    }
    let mut invariant_loads: Vec<(RegId, u8)> = Vec::new();
    for stmt in &lp.body {
        if let Stmt::Op { op, .. } = stmt {
            let (a, b) = op.operands();
            for r in [a, b].into_iter().flatten() {
                if !body_defined.contains_key(&r) && !reg_to_kreg.contains_key(&r) {
                    let k = alloc_kreg_fn(&mut reg_to_kreg, &mut next_kreg, r)?;
                    invariant_loads.push((r, k));
                }
            }
        }
    }

    let mut alloc_kreg = |r: RegId| -> Option<u8> {
        if r == RegId::MAX {
            if next_kreg >= MAX_KERNEL_REGS {
                return None;
            }
            let k = next_kreg as u8;
            next_kreg += 1;
            return Some(k);
        }
        alloc_kreg_fn(&mut reg_to_kreg, &mut next_kreg, r)
    };

    // Lower `lp.body` into compact `FastIntOp`s!
    let mut ops: Vec<FastIntOp> = Vec::with_capacity(lp.body.len());
    let mut barrett_tables: Vec<VarBarrettTable> = Vec::new();

    for stmt in &lp.body {
        let Stmt::Op { dst, op } = stmt else {
            return None;
        };
        if fused_regs.contains_key(dst) {
            continue;
        }
        let dk = alloc_kreg(*dst)?;
        match *op {
            RegOp::ConstInt(v) => ops.push(FastIntOp::Const { dst: dk, val: v }),
            RegOp::ParamInt(col) => {
                if col > u8::MAX as u16 {
                    return None;
                }
                ops.push(FastIntOp::LoadParam {
                    dst: dk,
                    col: col as u8,
                });
            }
            RegOp::Move(a) => ops.push(FastIntOp::Move {
                dst: dk,
                src: alloc_kreg(a)?,
            }),
            RegOp::AddIExact(a, b) => {
                let ak = alloc_kreg(a)?;
                if fused_regs.contains_key(&b) {
                    let col = *param_def.get(&b)?;
                    if col > u8::MAX as u16 {
                        return None;
                    }
                    ops.push(FastIntOp::AddParam {
                        dst: dk,
                        a: ak,
                        col: col as u8,
                    });
                } else {
                    ops.push(FastIntOp::Add {
                        dst: dk,
                        a: ak,
                        b: alloc_kreg(b)?,
                    });
                }
            }
            RegOp::SubIExact(a, b) => ops.push(FastIntOp::Sub {
                dst: dk,
                a: alloc_kreg(a)?,
                b: alloc_kreg(b)?,
            }),
            RegOp::MulIExact(a, b) => {
                let ak = alloc_kreg(a)?;
                if fused_regs.contains_key(&b) {
                    let col = *param_def.get(&b)?;
                    if col > u8::MAX as u16 {
                        return None;
                    }
                    ops.push(FastIntOp::MulParam {
                        dst: dk,
                        a: ak,
                        col: col as u8,
                    });
                } else {
                    ops.push(FastIntOp::Mul {
                        dst: dk,
                        a: ak,
                        b: alloc_kreg(b)?,
                    });
                }
            }
            RegOp::BitAnd(a, b) => {
                let ak = alloc_kreg(a)?;
                if fused_regs.contains_key(&b) {
                    let col = *param_def.get(&b)?;
                    if col > u8::MAX as u16 {
                        return None;
                    }
                    ops.push(FastIntOp::AndParam {
                        dst: dk,
                        a: ak,
                        col: col as u8,
                    });
                } else {
                    ops.push(FastIntOp::And {
                        dst: dk,
                        a: ak,
                        b: alloc_kreg(b)?,
                    });
                }
            }
            RegOp::BitOr(a, b) => ops.push(FastIntOp::Or {
                dst: dk,
                a: alloc_kreg(a)?,
                b: alloc_kreg(b)?,
            }),
            RegOp::BitXor(a, b) => {
                let ak = alloc_kreg(a)?;
                if fused_regs.contains_key(&b) {
                    let col = *param_def.get(&b)?;
                    if col > u8::MAX as u16 {
                        return None;
                    }
                    ops.push(FastIntOp::XorParam {
                        dst: dk,
                        a: ak,
                        col: col as u8,
                    });
                } else {
                    ops.push(FastIntOp::Xor {
                        dst: dk,
                        a: ak,
                        b: alloc_kreg(b)?,
                    });
                }
            }
            RegOp::BitNot(a) => ops.push(FastIntOp::Not {
                dst: dk,
                a: alloc_kreg(a)?,
            }),
            RegOp::NegIExact(a) => ops.push(FastIntOp::Neg {
                dst: dk,
                a: alloc_kreg(a)?,
            }),
            RegOp::AbsIExact(a) => ops.push(FastIntOp::Abs {
                dst: dk,
                a: alloc_kreg(a)?,
            }),
            RegOp::ModI(a, b) => {
                let ak = alloc_kreg(a)?;
                let non_neg_a = int_ranges[a as usize].is_some_and(|r| r.min >= 0);
                if let Some(&p_i32) = const_def.get(&b) {
                    let p = p_i32 as u32;
                    if p == 1 {
                        ops.push(FastIntOp::Const { dst: dk, val: 0 });
                    } else if non_neg_a && p.is_power_of_two() {
                        ops.push(FastIntOp::ModPow2Pos {
                            dst: dk,
                            a: ak,
                            mask: (p - 1) as i32,
                        });
                    } else if p.is_power_of_two() {
                        ops.push(FastIntOp::ModConstSigned {
                            dst: dk,
                            a: ak,
                            p,
                            magic: 0,
                            shift: 0,
                        });
                    } else {
                        let (magic, shift) = compute_barrett(u64::from(p));
                        debug_assert!(magic <= u64::from(u32::MAX));
                        if non_neg_a {
                            ops.push(FastIntOp::ModConstPos {
                                dst: dk,
                                a: ak,
                                p,
                                magic: magic as u32,
                                shift,
                            });
                        } else {
                            ops.push(FastIntOp::ModConstSigned {
                                dst: dk,
                                a: ak,
                                p,
                                magic: magic as u32,
                                shift,
                            });
                        }
                    }
                } else if fused_regs.contains_key(&b)
                    && non_neg_a
                    && let Some(&col) = param_def.get(&b)
                    && param_int_ranges[col as usize].min >= 2
                    && col <= u8::MAX as u16
                    && barrett_tables.len() < u8::MAX as usize
                {
                    let mut magic = Vec::with_capacity(lp.count);
                    let mut shift = Vec::with_capacity(lp.count);
                    for iter in 0..lp.count {
                        let p = lp.param_ints[iter * lp.int_param_cols + col as usize] as u32;
                        if p.is_power_of_two() {
                            magic.push(0);
                            shift.push(0);
                        } else {
                            let (m, s) = compute_barrett(u64::from(p));
                            magic.push(m as u32);
                            shift.push(s as u8);
                        }
                    }
                    let b_idx = barrett_tables.len() as u8;
                    barrett_tables.push(VarBarrettTable { magic, shift });
                    ops.push(FastIntOp::ModParamPos {
                        dst: dk,
                        a: ak,
                        col: col as u8,
                        barrett_idx: b_idx,
                    });
                } else {
                    ops.push(FastIntOp::ModVar {
                        dst: dk,
                        a: ak,
                        b: alloc_kreg(b)?,
                    });
                }
            }
            RegOp::IdivI(a, b) => ops.push(FastIntOp::IdivVar {
                dst: dk,
                a: alloc_kreg(a)?,
                b: alloc_kreg(b)?,
            }),
            RegOp::BitShift(a, b) => {
                let ak = alloc_kreg(a)?;
                if let Some(&sh) = const_def.get(&b)
                    && fused_regs.contains_key(&b)
                {
                    ops.push(FastIntOp::BitShiftConst {
                        dst: dk,
                        a: ak,
                        shift: sh,
                    });
                } else {
                    ops.push(FastIntOp::BitShift {
                        dst: dk,
                        a: ak,
                        b: alloc_kreg(b)?,
                    });
                }
            }
            RegOp::VarBinI { a, b, op_col } => {
                if op_col > u8::MAX as u16 {
                    return None;
                }
                let ak = alloc_kreg(a)?;
                let non_neg_a = int_ranges[a as usize].is_some_and(|r| r.min >= 0);
                if fused_regs.contains_key(&b) {
                    let p_col = *param_def.get(&b)?;
                    if p_col > u8::MAX as u16 {
                        return None;
                    }
                    let mask = param_op_masks[op_col as usize];
                    let has_mod = (mask & (1 << VarBinOpKind::ModI as u8)) != 0;
                    let barrett_idx = if has_mod && barrett_tables.len() < u8::MAX as usize {
                        let mut magic = Vec::with_capacity(lp.count);
                        let mut shift = Vec::with_capacity(lp.count);
                        for iter in 0..lp.count {
                            let kind = VarBinOpKind::from_u8(
                                lp.param_ops[iter * lp.op_param_cols + op_col as usize],
                            );
                            let p = lp.param_ints[iter * lp.int_param_cols + p_col as usize];
                            if kind == VarBinOpKind::ModI && p >= 2 && !(p as u32).is_power_of_two()
                            {
                                let (m, s) = compute_barrett(p as u64);
                                magic.push(m as u32);
                                shift.push(s as u8);
                            } else {
                                magic.push(0);
                                shift.push(0);
                            }
                        }
                        let idx = barrett_tables.len() as u8;
                        barrett_tables.push(VarBarrettTable { magic, shift });
                        Some(idx)
                    } else {
                        None
                    };
                    ops.push(FastIntOp::VarBinParam {
                        dst: dk,
                        a: ak,
                        param_col: p_col as u8,
                        op_col: op_col as u8,
                        non_neg_a,
                        barrett_idx,
                    });
                } else {
                    ops.push(FastIntOp::VarBin {
                        dst: dk,
                        a: ak,
                        b: alloc_kreg(b)?,
                        op_col: op_col as u8,
                    });
                }
            }
            RegOp::BinConstIExact { kind, a, imm } => {
                let ak = alloc_kreg(a)?;
                let non_neg_a = int_ranges[a as usize].is_some_and(|r| r.min >= 0);
                match kind {
                    VarBinOpKind::ModI => {
                        let p = imm as u32;
                        if p == 1 {
                            ops.push(FastIntOp::Const { dst: dk, val: 0 });
                        } else if non_neg_a && p.is_power_of_two() {
                            ops.push(FastIntOp::ModPow2Pos {
                                dst: dk,
                                a: ak,
                                mask: (p - 1) as i32,
                            });
                        } else if p.is_power_of_two() {
                            ops.push(FastIntOp::ModConstSigned {
                                dst: dk,
                                a: ak,
                                p,
                                magic: 0,
                                shift: 0,
                            });
                        } else {
                            let (magic, shift) = compute_barrett(u64::from(p));
                            if non_neg_a {
                                ops.push(FastIntOp::ModConstPos {
                                    dst: dk,
                                    a: ak,
                                    p,
                                    magic: magic as u32,
                                    shift,
                                });
                            } else {
                                ops.push(FastIntOp::ModConstSigned {
                                    dst: dk,
                                    a: ak,
                                    p,
                                    magic: magic as u32,
                                    shift,
                                });
                            }
                        }
                    }
                    VarBinOpKind::BitShift => {
                        ops.push(FastIntOp::BitShiftConst {
                            dst: dk,
                            a: ak,
                            shift: imm,
                        });
                    }
                    _ => {
                        let ck = alloc_kreg(RegId::MAX)?;
                        ops.push(FastIntOp::Const { dst: ck, val: imm });
                        let fop = match kind {
                            VarBinOpKind::AddI => FastIntOp::Add {
                                dst: dk,
                                a: ak,
                                b: ck,
                            },
                            VarBinOpKind::SubI => FastIntOp::Sub {
                                dst: dk,
                                a: ak,
                                b: ck,
                            },
                            VarBinOpKind::MulI => FastIntOp::Mul {
                                dst: dk,
                                a: ak,
                                b: ck,
                            },
                            VarBinOpKind::BitAnd => FastIntOp::And {
                                dst: dk,
                                a: ak,
                                b: ck,
                            },
                            VarBinOpKind::BitOr => FastIntOp::Or {
                                dst: dk,
                                a: ak,
                                b: ck,
                            },
                            VarBinOpKind::BitXor => FastIntOp::Xor {
                                dst: dk,
                                a: ak,
                                b: ck,
                            },
                            VarBinOpKind::IdivI => FastIntOp::IdivVar {
                                dst: dk,
                                a: ak,
                                b: ck,
                            },
                            VarBinOpKind::ModI | VarBinOpKind::BitShift => unreachable!(),
                        };
                        ops.push(fop);
                    }
                }
            }
            RegOp::BinParamI { kind, a, param_col } => {
                if param_col > u8::MAX as u16 {
                    return None;
                }
                let ak = alloc_kreg(a)?;
                let col = param_col as u8;
                let non_neg_a = int_ranges[a as usize].is_some_and(|r| r.min >= 0);
                match kind {
                    VarBinOpKind::AddI => ops.push(FastIntOp::AddParam {
                        dst: dk,
                        a: ak,
                        col,
                    }),
                    VarBinOpKind::MulI => ops.push(FastIntOp::MulParam {
                        dst: dk,
                        a: ak,
                        col,
                    }),
                    VarBinOpKind::BitAnd => ops.push(FastIntOp::AndParam {
                        dst: dk,
                        a: ak,
                        col,
                    }),
                    VarBinOpKind::BitXor => ops.push(FastIntOp::XorParam {
                        dst: dk,
                        a: ak,
                        col,
                    }),
                    VarBinOpKind::ModI
                        if non_neg_a
                            && param_int_ranges[param_col as usize].min >= 2
                            && barrett_tables.len() < u8::MAX as usize =>
                    {
                        let mut magic = Vec::with_capacity(lp.count);
                        let mut shift = Vec::with_capacity(lp.count);
                        for iter in 0..lp.count {
                            let p =
                                lp.param_ints[iter * lp.int_param_cols + param_col as usize] as u32;
                            if p.is_power_of_two() {
                                magic.push(0);
                                shift.push(0);
                            } else {
                                let (m, s) = compute_barrett(u64::from(p));
                                magic.push(m as u32);
                                shift.push(s as u8);
                            }
                        }
                        let b_idx = barrett_tables.len() as u8;
                        barrett_tables.push(VarBarrettTable { magic, shift });
                        ops.push(FastIntOp::ModParamPos {
                            dst: dk,
                            a: ak,
                            col,
                            barrett_idx: b_idx,
                        });
                    }
                    _ => {
                        let pk = alloc_kreg(RegId::MAX)?;
                        ops.push(FastIntOp::LoadParam { dst: pk, col });
                        let fop = match kind {
                            VarBinOpKind::SubI => FastIntOp::Sub {
                                dst: dk,
                                a: ak,
                                b: pk,
                            },
                            VarBinOpKind::BitOr => FastIntOp::Or {
                                dst: dk,
                                a: ak,
                                b: pk,
                            },
                            VarBinOpKind::ModI => FastIntOp::ModVar {
                                dst: dk,
                                a: ak,
                                b: pk,
                            },
                            VarBinOpKind::IdivI => FastIntOp::IdivVar {
                                dst: dk,
                                a: ak,
                                b: pk,
                            },
                            VarBinOpKind::BitShift => FastIntOp::BitShift {
                                dst: dk,
                                a: ak,
                                b: pk,
                            },
                            _ => unreachable!(),
                        };
                        ops.push(fop);
                    }
                }
            }
            RegOp::VarBinOrConstI {
                a,
                alt_b,
                param_col,
                op_col,
            } => {
                if param_col > u8::MAX as u16 || op_col > u8::MAX as u16 {
                    return None;
                }
                let ak = alloc_kreg(a)?;
                let non_neg_a = int_ranges[a as usize].is_some_and(|r| r.min >= 0);
                let mask = param_op_masks[op_col as usize];
                let has_mod = (mask & (1 << VarBinOpKind::ModI as u8)) != 0;
                let barrett_idx = if has_mod
                    && (alt_b == RegId::MAX || (mask & 0x8000) == 0)
                    && barrett_tables.len() < u8::MAX as usize
                {
                    let mut magic = Vec::with_capacity(lp.count);
                    let mut shift = Vec::with_capacity(lp.count);
                    for iter in 0..lp.count {
                        let raw = lp.param_ops[iter * lp.op_param_cols + op_col as usize];
                        let kind = VarBinOpKind::from_u8(raw & 0x7F);
                        let p = lp.param_ints[iter * lp.int_param_cols + param_col as usize];
                        if kind == VarBinOpKind::ModI && p >= 2 && !(p as u32).is_power_of_two() {
                            let (m, s) = compute_barrett(p as u64);
                            magic.push(m as u32);
                            shift.push(s as u8);
                        } else {
                            magic.push(0);
                            shift.push(0);
                        }
                    }
                    let idx = barrett_tables.len() as u8;
                    barrett_tables.push(VarBarrettTable { magic, shift });
                    Some(idx)
                } else {
                    None
                };
                if alt_b == RegId::MAX || (mask & 0x8000) == 0 {
                    ops.push(FastIntOp::VarBinParam {
                        dst: dk,
                        a: ak,
                        param_col: param_col as u8,
                        op_col: op_col as u8,
                        non_neg_a,
                        barrett_idx,
                    });
                } else {
                    let alt_k = alloc_kreg(alt_b)?;
                    ops.push(FastIntOp::VarBinOrSelfParam {
                        dst: dk,
                        a: ak,
                        alt_b: alt_k,
                        param_col: param_col as u8,
                        op_col: op_col as u8,
                    });
                }
            }
            _ => return None,
        }
    }

    let mut state_out_kregs = Vec::with_capacity(lp.state_out_regs.len());
    for &r in &lp.state_out_regs {
        state_out_kregs.push(*reg_to_kreg.get(&r)?);
    }
    let mut final_extra_kregs = Vec::with_capacity(lp.final_extras.len());
    for &(b, ex) in &lp.final_extras {
        final_extra_kregs.push((*reg_to_kreg.get(&b)?, ex));
    }

    let state_non_neg = lp
        .state_in_regs
        .iter()
        .all(|&r| int_ranges[r as usize].is_some_and(|ir| ir.min >= 0));

    let mut kernel = FastIntKernel {
        invariant_loads,
        state_in_kregs,
        state_out_kregs,
        final_extra_kregs,
        ops,
        barrett_tables,
        mask_tables: Vec::new(),
        unified_barrett_tables: Vec::new(),
        plan: None,
    };
    kernel.plan = try_build_fast_int_plan(lp, &kernel, state_non_neg);
    optimize_general_fast_int_ops(
        lp,
        &mut kernel.ops,
        &kernel.state_out_kregs,
        &kernel.final_extra_kregs,
        &mut kernel.mask_tables,
        &mut kernel.unified_barrett_tables,
    );
    Some(kernel)
}

// ============================================================================
// Runtime Execution: Scalar Evaluator (with Brent Cycle Detection & Exact Budgets)
// ============================================================================

/// Outcome of compiled evaluation. `Bailout` triggers transparent fallback to reference `PsVm`.
pub(crate) enum EvalStatus {
    Ok,
    Bailout,
    Err(NovaError),
}

#[inline]
fn get_r(regs: &[u64], r: RegId) -> f64 {
    f64::from_bits(regs[r as usize])
}

#[inline]
fn set_r(regs: &mut [u64], r: RegId, v: f64) {
    regs[r as usize] = v.to_bits();
}

#[inline]
fn get_i(regs: &[u64], r: RegId) -> i32 {
    regs[r as usize] as u32 as i32
}

#[inline]
fn set_i(regs: &mut [u64], r: RegId, v: i32) {
    regs[r as usize] = v as u32 as u64;
}

#[inline]
fn get_b(regs: &[u64], r: RegId) -> bool {
    regs[r as usize] != 0
}

#[inline]
fn set_b(regs: &mut [u64], r: RegId, v: bool) {
    regs[r as usize] = u64::from(v);
}

#[inline]
fn exec_reg_op_scalar(
    dst: RegId,
    op: RegOp,
    regs: &mut [u64],
    param_ints: &[i32],
    param_reals: &[f64],
    param_ops: &[u8],
) -> EvalStatus {
    match op {
        RegOp::ConstInt(v) => set_i(regs, dst, v),
        RegOp::ConstReal(v) => set_r(regs, dst, v),
        RegOp::ConstBool(v) => set_b(regs, dst, v),
        RegOp::Move(a) => regs[dst as usize] = regs[a as usize],
        RegOp::IntToReal(a) => set_r(regs, dst, f64::from(get_i(regs, a))),

        RegOp::AddR(a, b) => {
            let v = get_r(regs, a) + get_r(regs, b);
            if !v.is_finite() {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: arithmetic produced NaN or infinity".into(),
                ));
            }
            set_r(regs, dst, v);
        }
        RegOp::SubR(a, b) => {
            let v = get_r(regs, a) - get_r(regs, b);
            if !v.is_finite() {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: arithmetic produced NaN or infinity".into(),
                ));
            }
            set_r(regs, dst, v);
        }
        RegOp::MulR(a, b) => {
            let v = get_r(regs, a) * get_r(regs, b);
            if !v.is_finite() {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: arithmetic produced NaN or infinity".into(),
                ));
            }
            set_r(regs, dst, v);
        }
        RegOp::DivR(a, b) => {
            let vb = get_r(regs, b);
            if vb == 0.0 {
                return EvalStatus::Err(NovaError::Function("Type 4 PS: division by zero".into()));
            }
            let v = get_r(regs, a) / vb;
            if !v.is_finite() {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: arithmetic produced NaN or infinity".into(),
                ));
            }
            set_r(regs, dst, v);
        }
        RegOp::NegR(a) => set_r(regs, dst, -get_r(regs, a)),
        RegOp::NegSubR(a, b) => {
            let v = -(get_r(regs, a) - get_r(regs, b));
            if !v.is_finite() {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: arithmetic produced NaN or infinity".into(),
                ));
            }
            set_r(regs, dst, v);
        }
        RegOp::AbsR(a) => set_r(regs, dst, get_r(regs, a).abs()),
        RegOp::SqrtR(a) => {
            let va = get_r(regs, a);
            if va < 0.0 {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: sqrt requires non-negative operand".into(),
                ));
            }
            set_r(regs, dst, va.sqrt());
        }
        RegOp::SinDeg(a) => set_r(regs, dst, ps_sin(get_r(regs, a))),
        RegOp::CosDeg(a) => set_r(regs, dst, ps_cos(get_r(regs, a))),
        RegOp::AtanDeg(a, b) => match ps_atan(get_r(regs, a), get_r(regs, b)) {
            Ok(v) => set_r(regs, dst, v),
            Err(e) => return EvalStatus::Err(e),
        },
        RegOp::ExpR(a, b) => match safe_pow(get_r(regs, a), get_r(regs, b)) {
            Ok(v) => set_r(regs, dst, v),
            Err(e) => return EvalStatus::Err(e),
        },
        RegOp::LnR(a) => {
            let va = get_r(regs, a);
            if va <= 0.0 {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: ln requires positive operand".into(),
                ));
            }
            set_r(regs, dst, va.ln());
        }
        RegOp::LogR(a) => {
            let va = get_r(regs, a);
            if va <= 0.0 {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: log requires positive operand".into(),
                ));
            }
            set_r(regs, dst, va.log10());
        }
        RegOp::FloorR(a) => set_r(regs, dst, get_r(regs, a).floor()),
        RegOp::CeilR(a) => set_r(regs, dst, get_r(regs, a).ceil()),
        RegOp::RoundR(a) => set_r(regs, dst, ps_round(get_r(regs, a))),
        RegOp::TruncR(a) => set_r(regs, dst, get_r(regs, a).trunc()),
        RegOp::CviR(a) => {
            let t = get_r(regs, a).trunc();
            if !t.is_finite() || t < f64::from(i32::MIN) || t > f64::from(i32::MAX) {
                return EvalStatus::Err(NovaError::Function("Type 4 PS: cvi out of range".into()));
            }
            set_i(regs, dst, t as i32);
        }

        RegOp::AddIGuard(a, b) => match get_i(regs, a).checked_add(get_i(regs, b)) {
            Some(v) => set_i(regs, dst, v),
            None => return EvalStatus::Bailout,
        },
        RegOp::AddIExact(a, b) => set_i(regs, dst, get_i(regs, a).wrapping_add(get_i(regs, b))),
        RegOp::SubIGuard(a, b) => match get_i(regs, a).checked_sub(get_i(regs, b)) {
            Some(v) => set_i(regs, dst, v),
            None => return EvalStatus::Bailout,
        },
        RegOp::SubIExact(a, b) => set_i(regs, dst, get_i(regs, a).wrapping_sub(get_i(regs, b))),
        RegOp::MulIGuard(a, b) => match get_i(regs, a).checked_mul(get_i(regs, b)) {
            Some(v) => set_i(regs, dst, v),
            None => return EvalStatus::Bailout,
        },
        RegOp::MulIExact(a, b) => set_i(regs, dst, get_i(regs, a).wrapping_mul(get_i(regs, b))),
        RegOp::NegIGuard(a) => match get_i(regs, a).checked_neg() {
            Some(v) => set_i(regs, dst, v),
            None => return EvalStatus::Bailout,
        },
        RegOp::NegIExact(a) => set_i(regs, dst, get_i(regs, a).wrapping_neg()),
        RegOp::AbsIGuard(a) => match get_i(regs, a).checked_abs() {
            Some(v) => set_i(regs, dst, v),
            None => return EvalStatus::Bailout,
        },
        RegOp::AbsIExact(a) => set_i(regs, dst, get_i(regs, a).wrapping_abs()),
        RegOp::IdivI(a, b) => {
            let va = get_i(regs, a);
            let vb = get_i(regs, b);
            if vb == 0 {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: integer division by zero".into(),
                ));
            }
            match va.checked_div(vb) {
                Some(q) => set_i(regs, dst, q),
                None => {
                    return EvalStatus::Err(NovaError::Function("Type 4 PS: idiv overflow".into()));
                }
            }
        }
        RegOp::ModI(a, b) => {
            let va = get_i(regs, a);
            let vb = get_i(regs, b);
            if vb == 0 {
                return EvalStatus::Err(NovaError::Function("Type 4 PS: modulo by zero".into()));
            }
            let r = if va == i32::MIN && vb == -1 {
                0
            } else {
                va % vb
            };
            set_i(regs, dst, r);
        }
        RegOp::BitAnd(a, b) => set_i(regs, dst, get_i(regs, a) & get_i(regs, b)),
        RegOp::BitOr(a, b) => set_i(regs, dst, get_i(regs, a) | get_i(regs, b)),
        RegOp::BitXor(a, b) => set_i(regs, dst, get_i(regs, a) ^ get_i(regs, b)),
        RegOp::BitNot(a) => set_i(regs, dst, !get_i(regs, a)),
        RegOp::BitShift(a, b) => set_i(regs, dst, ps_bitshift(get_i(regs, a), get_i(regs, b))),

        RegOp::BoolAnd(a, b) => set_b(regs, dst, get_b(regs, a) && get_b(regs, b)),
        RegOp::BoolOr(a, b) => set_b(regs, dst, get_b(regs, a) || get_b(regs, b)),
        RegOp::BoolXor(a, b) => set_b(regs, dst, get_b(regs, a) ^ get_b(regs, b)),
        RegOp::BoolNot(a) => set_b(regs, dst, !get_b(regs, a)),

        RegOp::EqR(a, b) => set_b(regs, dst, get_r(regs, a) == get_r(regs, b)),
        RegOp::NeR(a, b) => set_b(regs, dst, get_r(regs, a) != get_r(regs, b)),
        RegOp::LtR(a, b) => set_b(regs, dst, get_r(regs, a) < get_r(regs, b)),
        RegOp::LeR(a, b) => set_b(regs, dst, get_r(regs, a) <= get_r(regs, b)),
        RegOp::GtR(a, b) => set_b(regs, dst, get_r(regs, a) > get_r(regs, b)),
        RegOp::GeR(a, b) => set_b(regs, dst, get_r(regs, a) >= get_r(regs, b)),

        RegOp::EqI(a, b) => set_b(regs, dst, get_i(regs, a) == get_i(regs, b)),
        RegOp::NeI(a, b) => set_b(regs, dst, get_i(regs, a) != get_i(regs, b)),
        RegOp::LtI(a, b) => set_b(regs, dst, get_i(regs, a) < get_i(regs, b)),
        RegOp::LeI(a, b) => set_b(regs, dst, get_i(regs, a) <= get_i(regs, b)),
        RegOp::GtI(a, b) => set_b(regs, dst, get_i(regs, a) > get_i(regs, b)),
        RegOp::GeI(a, b) => set_b(regs, dst, get_i(regs, a) >= get_i(regs, b)),

        RegOp::EqB(a, b) => set_b(regs, dst, get_b(regs, a) == get_b(regs, b)),
        RegOp::NeB(a, b) => set_b(regs, dst, get_b(regs, a) != get_b(regs, b)),

        RegOp::ParamInt(col) => set_i(regs, dst, param_ints[col as usize]),
        RegOp::ParamReal(col) => set_r(regs, dst, param_reals[col as usize]),
        RegOp::BinConstIGuard { kind, a, imm } => {
            let va = get_i(regs, a);
            let vb = imm;
            return exec_var_bin_scalar(dst, kind, va, vb, regs);
        }
        RegOp::BinConstIExact { kind, a, imm } => {
            let va = get_i(regs, a);
            let vb = imm;
            match kind {
                VarBinOpKind::AddI => set_i(regs, dst, va.wrapping_add(vb)),
                VarBinOpKind::SubI => set_i(regs, dst, va.wrapping_sub(vb)),
                VarBinOpKind::MulI => set_i(regs, dst, va.wrapping_mul(vb)),
                VarBinOpKind::BitAnd => set_i(regs, dst, va & vb),
                VarBinOpKind::BitOr => set_i(regs, dst, va | vb),
                VarBinOpKind::BitXor => set_i(regs, dst, va ^ vb),
                VarBinOpKind::BitShift => set_i(regs, dst, ps_bitshift(va, vb)),
                VarBinOpKind::ModI | VarBinOpKind::IdivI => {
                    return exec_var_bin_scalar(dst, kind, va, vb, regs);
                }
            }
        }
        RegOp::BinParamI { kind, a, param_col } => {
            let va = get_i(regs, a);
            let vb = param_ints[param_col as usize];
            return exec_var_bin_scalar(dst, kind, va, vb, regs);
        }
        RegOp::VarBinOrConstI {
            a,
            alt_b,
            param_col,
            op_col,
        } => {
            let va = get_i(regs, a);
            let raw = param_ops[op_col as usize];
            let vb = if (raw & 0x80) != 0 && alt_b != RegId::MAX {
                get_i(regs, alt_b)
            } else {
                param_ints[param_col as usize]
            };
            return exec_var_bin_scalar(dst, VarBinOpKind::from_u8(raw & 0x7F), va, vb, regs);
        }
        RegOp::VarBinI { a, b, op_col } => {
            let va = get_i(regs, a);
            let vb = get_i(regs, b);
            return exec_var_bin_scalar(
                dst,
                VarBinOpKind::from_u8(param_ops[op_col as usize] & 0x7F),
                va,
                vb,
                regs,
            );
        }
    }
    EvalStatus::Ok
}

#[inline]
fn exec_var_bin_scalar(
    dst: RegId,
    kind: VarBinOpKind,
    va: i32,
    vb: i32,
    regs: &mut [u64],
) -> EvalStatus {
    match kind {
        VarBinOpKind::AddI => match va.checked_add(vb) {
            Some(v) => set_i(regs, dst, v),
            None => return EvalStatus::Bailout,
        },
        VarBinOpKind::SubI => match va.checked_sub(vb) {
            Some(v) => set_i(regs, dst, v),
            None => return EvalStatus::Bailout,
        },
        VarBinOpKind::MulI => match va.checked_mul(vb) {
            Some(v) => set_i(regs, dst, v),
            None => return EvalStatus::Bailout,
        },
        VarBinOpKind::BitAnd => set_i(regs, dst, va & vb),
        VarBinOpKind::BitOr => set_i(regs, dst, va | vb),
        VarBinOpKind::BitXor => set_i(regs, dst, va ^ vb),
        VarBinOpKind::ModI => {
            if vb == 0 {
                return EvalStatus::Err(NovaError::Function("Type 4 PS: modulo by zero".into()));
            }
            let r = if va == i32::MIN && vb == -1 {
                0
            } else {
                va % vb
            };
            set_i(regs, dst, r);
        }
        VarBinOpKind::IdivI => {
            if vb == 0 {
                return EvalStatus::Err(NovaError::Function(
                    "Type 4 PS: integer division by zero".into(),
                ));
            }
            match va.checked_div(vb) {
                Some(q) => set_i(regs, dst, q),
                None => {
                    return EvalStatus::Err(NovaError::Function("Type 4 PS: idiv overflow".into()));
                }
            }
        }
        VarBinOpKind::BitShift => set_i(regs, dst, ps_bitshift(va, vb)),
    }
    EvalStatus::Ok
}

struct BudgetTracker {
    ops_remaining: usize,
    max_stack: usize,
    ops_spent: usize,
}

impl BudgetTracker {
    #[inline]
    fn charge(&mut self, ops: usize) -> EvalStatus {
        if ops > self.ops_remaining {
            self.ops_remaining = 0;
            return EvalStatus::Err(NovaError::LimitExceeded(
                "Type 4 PS: operation budget exceeded".into(),
            ));
        }
        self.ops_remaining -= ops;
        self.ops_spent = self.ops_spent.saturating_add(ops);
        EvalStatus::Ok
    }

    #[inline]
    fn check_stack(&self, peak: usize) -> EvalStatus {
        if peak > self.max_stack {
            return EvalStatus::Bailout;
        }
        EvalStatus::Ok
    }
}

/// Evaluates `CompiledFn` on a single input vector.
pub(crate) fn eval_compiled_scalar(
    func: &CompiledFn,
    domain: &[(f64, f64)],
    range: &[(f64, f64)],
    inputs: &[f64],
    outputs: &mut [f64],
    budget: &Budget,
) -> EvalStatus {
    let m = func.num_inputs;
    if m > budget.max_ps_stack {
        return EvalStatus::Err(NovaError::LimitExceeded(
            "Type 4 PS: input count exceeds max_ps_stack".into(),
        ));
    }

    let n_regs = func.reg_types.len();
    let mut regs_inline = [0u64; INLINE_REGS];
    let mut regs_heap: Vec<u64>;
    let regs: &mut [u64] = if n_regs <= INLINE_REGS {
        &mut regs_inline[..n_regs]
    } else {
        regs_heap = vec![0u64; n_regs];
        &mut regs_heap
    };

    for i in 0..m {
        let raw_x = inputs[i];
        if raw_x.is_nan() {
            return EvalStatus::Err(NovaError::Function("Type 4 function: NaN input".into()));
        }
        let (d0, d1) = domain[i];
        let clamped = raw_x.clamp(d0, d1);
        if i < 64
            && (func.non_neg_zero_input_mask & (1u64 << i)) != 0
            && clamped.to_bits() == (-0.0_f64).to_bits()
        {
            return EvalStatus::Bailout;
        }
        set_r(regs, i as RegId, clamped);
    }

    // Zero-overhead fast path when worst-case ops & stack are statically guaranteed within budget!
    let within_budget =
        func.max_ps_ops <= budget.max_ps_ops && func.max_ps_stack <= budget.max_ps_stack;
    let status = if within_budget {
        exec_stmts_unchecked(&func.body, regs, &[], &[], &[])
    } else if func.has_varying_ps_ops {
        return EvalStatus::Bailout;
    } else {
        let mut tracker = BudgetTracker {
            ops_remaining: budget.max_ps_ops,
            max_stack: budget.max_ps_stack,
            ops_spent: 0,
        };
        if let EvalStatus::Bailout = tracker.check_stack(func.base_peak_stack) {
            return EvalStatus::Bailout;
        }
        if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) = tracker.charge(func.base_ps_ops) {
            return s;
        }
        exec_stmts_budgeted(&func.body, regs, &[], &[], &[], &mut tracker)
    };

    match status {
        EvalStatus::Ok => {}
        other => return other,
    }

    for (j, &(reg, ty)) in func.output_regs.iter().enumerate() {
        let val = match ty {
            RegType::Real => get_r(regs, reg),
            RegType::Int => f64::from(get_i(regs, reg)),
            RegType::Bool => return EvalStatus::Bailout,
        };
        if !val.is_finite() {
            return EvalStatus::Err(NovaError::Function(
                "Type 4 PS: non-finite output value".into(),
            ));
        }
        let (r0, r1) = range[j];
        outputs[j] = val.clamp(r0, r1);
    }

    EvalStatus::Ok
}

fn exec_stmts_unchecked(
    stmts: &[Stmt],
    regs: &mut [u64],
    param_ints: &[i32],
    param_reals: &[f64],
    param_ops: &[u8],
) -> EvalStatus {
    for stmt in stmts {
        match stmt {
            Stmt::Op { dst, op } => {
                match exec_reg_op_scalar(*dst, *op, regs, param_ints, param_reals, param_ops) {
                    EvalStatus::Ok => {}
                    other => return other,
                }
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
                merges,
                ..
            } => {
                if get_b(regs, *cond) {
                    match exec_stmts_unchecked(then_body, regs, param_ints, param_reals, param_ops)
                    {
                        EvalStatus::Ok => {}
                        other => return other,
                    }
                    for &(t, _, dst) in merges {
                        regs[dst as usize] = regs[t as usize];
                    }
                } else {
                    match exec_stmts_unchecked(else_body, regs, param_ints, param_reals, param_ops)
                    {
                        EvalStatus::Ok => {}
                        other => return other,
                    }
                    for &(_, e, dst) in merges {
                        regs[dst as usize] = regs[e as usize];
                    }
                }
            }
            Stmt::RepeatLoop(lp) => match exec_repeat_loop(lp, regs, None) {
                EvalStatus::Ok => {}
                other => return other,
            },
            Stmt::ParamLoop(lp) => match exec_param_loop_scalar(lp, regs, None) {
                EvalStatus::Ok => {}
                other => return other,
            },
        }
    }
    EvalStatus::Ok
}

fn exec_stmts_budgeted(
    stmts: &[Stmt],
    regs: &mut [u64],
    param_ints: &[i32],
    param_reals: &[f64],
    param_ops: &[u8],
    tracker: &mut BudgetTracker,
) -> EvalStatus {
    for stmt in stmts {
        match stmt {
            Stmt::Op { dst, op } => {
                match exec_reg_op_scalar(*dst, *op, regs, param_ints, param_reals, param_ops) {
                    EvalStatus::Ok => {}
                    other => return other,
                }
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
                merges,
                then_ps_ops,
                else_ps_ops,
                then_peak_stack,
                else_peak_stack,
            } => {
                if get_b(regs, *cond) {
                    if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) =
                        tracker.check_stack(*then_peak_stack)
                    {
                        return s;
                    }
                    if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) =
                        tracker.charge(*then_ps_ops)
                    {
                        return s;
                    }
                    match exec_stmts_budgeted(
                        then_body,
                        regs,
                        param_ints,
                        param_reals,
                        param_ops,
                        tracker,
                    ) {
                        EvalStatus::Ok => {}
                        other => return other,
                    }
                    for &(t, _, dst) in merges {
                        regs[dst as usize] = regs[t as usize];
                    }
                } else {
                    if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) =
                        tracker.check_stack(*else_peak_stack)
                    {
                        return s;
                    }
                    if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) =
                        tracker.charge(*else_ps_ops)
                    {
                        return s;
                    }
                    match exec_stmts_budgeted(
                        else_body,
                        regs,
                        param_ints,
                        param_reals,
                        param_ops,
                        tracker,
                    ) {
                        EvalStatus::Ok => {}
                        other => return other,
                    }
                    for &(_, e, dst) in merges {
                        regs[dst as usize] = regs[e as usize];
                    }
                }
            }
            Stmt::RepeatLoop(lp) => match exec_repeat_loop(lp, regs, Some(tracker)) {
                EvalStatus::Ok => {}
                other => return other,
            },
            Stmt::ParamLoop(lp) => match exec_param_loop_scalar(lp, regs, Some(tracker)) {
                EvalStatus::Ok => {}
                other => return other,
            },
        }
    }
    EvalStatus::Ok
}

/// Executes a `RepeatLoop` with Pass 3 **exact bit-identical Brent's cycle detection**.
fn exec_repeat_loop(
    lp: &RepeatLoop,
    regs: &mut [u64],
    mut tracker: Option<&mut BudgetTracker>,
) -> EvalStatus {
    if tracker.is_none()
        && let Some(ref fk) = lp.flat_kernel
        && exec_flat_repeat_scalar(lp, fk, regs).is_ok()
    {
        return EvalStatus::Ok;
    }

    let k = lp.state_in_regs.len();
    for i in 0..k {
        regs[lp.state_in_regs[i] as usize] = regs[lp.init_regs[i] as usize];
    }

    let n_state = lp.brent_state_slots.len();
    let n_cnt = lp.linear_counters.len();

    // Small stack buffers for zero-allocation Brent state & permutation swaps.
    let mut tortoise_state_buf = [0u64; 16];
    let mut tortoise_state_vec: Vec<u64>;
    let tortoise_state: &mut [u64] = if n_state <= 16 {
        &mut tortoise_state_buf[..n_state]
    } else {
        tortoise_state_vec = vec![0u64; n_state];
        &mut tortoise_state_vec
    };

    let mut tortoise_cnt_buf = [0u64; 8];
    let mut tortoise_cnt_vec: Vec<u64>;
    let tortoise_cnt: &mut [u64] = if n_cnt <= 8 {
        &mut tortoise_cnt_buf[..n_cnt]
    } else {
        tortoise_cnt_vec = vec![0u64; n_cnt];
        &mut tortoise_cnt_vec
    };

    let mut tmp_swap_buf = [0u64; 16];
    let mut tmp_swap_vec: Vec<u64>;
    let tmp_swap: &mut [u64] = if k <= 16 {
        &mut tmp_swap_buf[..k]
    } else {
        tmp_swap_vec = vec![0u64; k];
        &mut tmp_swap_vec
    };

    let mut power: usize = 1;
    let mut lam: usize = 0;
    let mut tortoise_ops: usize = 0;
    let mut iter: usize = 0;

    // Seed tortoise with initial state before iteration 0!
    for (idx, &slot) in lp.brent_state_slots.iter().enumerate() {
        tortoise_state[idx] = regs[lp.state_in_regs[slot] as usize];
    }
    for (idx, lc) in lp.linear_counters.iter().enumerate() {
        tortoise_cnt[idx] = regs[lp.state_in_regs[lc.slot_idx] as usize];
    }
    if let Some(ref tr) = tracker {
        tortoise_ops = tr.ops_spent;
    }

    while iter < lp.count {
        if lam == power {
            for (idx, &slot) in lp.brent_state_slots.iter().enumerate() {
                tortoise_state[idx] = regs[lp.state_in_regs[slot] as usize];
            }
            for (idx, lc) in lp.linear_counters.iter().enumerate() {
                tortoise_cnt[idx] = regs[lp.state_in_regs[lc.slot_idx] as usize];
            }
            if let Some(ref tr) = tracker {
                tortoise_ops = tr.ops_spent;
            }
            power <<= 1;
            lam = 0;
        }

        // Execute 1 iteration of `lp.body`.
        let step_status = if let Some(ref mut tr) = tracker {
            if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) =
                tr.check_stack(lp.body_peak_stack)
            {
                return s;
            }
            if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) = tr.charge(lp.body_base_ps_ops) {
                return s;
            }
            exec_stmts_budgeted(&lp.body, regs, &[], &[], &[], tr)
        } else {
            exec_stmts_unchecked(&lp.body, regs, &[], &[], &[])
        };
        match step_status {
            EvalStatus::Ok => {}
            other => return other,
        }

        // Alias-safe state permutation: `state_in <- state_out`.
        for i in 0..k {
            tmp_swap[i] = regs[lp.state_out_regs[i] as usize];
        }
        for i in 0..k {
            regs[lp.state_in_regs[i] as usize] = tmp_swap[i];
        }

        iter += 1;
        lam += 1;

        // Exact bit-for-bit equality check on all non-counter loop-carried state registers!
        let mut matched = true;
        for (idx, &slot) in lp.brent_state_slots.iter().enumerate() {
            if regs[lp.state_in_regs[slot] as usize] != tortoise_state[idx] {
                matched = false;
                break;
            }
        }

        if matched {
            let remaining = lp.count - iter;
            let skips = remaining / lam;
            if skips > 0 && can_advance_counters_exact(lp, regs, tortoise_cnt, skips, lam) {
                if let Some(ref mut tr) = tracker {
                    let period_ops = tr.ops_spent.saturating_sub(tortoise_ops);
                    let skip_ops = skips.saturating_mul(period_ops);
                    if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) = tr.charge(skip_ops) {
                        return s;
                    }
                }
                advance_counters_exact(lp, regs, tortoise_cnt, skips);
                iter += skips * lam;

                // Execute the remaining `< lam` tail iterations directly (no Brent overhead).
                while iter < lp.count {
                    let tail_status = if let Some(ref mut tr) = tracker {
                        if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) =
                            tr.charge(lp.body_base_ps_ops)
                        {
                            return s;
                        }
                        exec_stmts_budgeted(&lp.body, regs, &[], &[], &[], tr)
                    } else {
                        exec_stmts_unchecked(&lp.body, regs, &[], &[], &[])
                    };
                    match tail_status {
                        EvalStatus::Ok => {}
                        other => return other,
                    }
                    for i in 0..k {
                        tmp_swap[i] = regs[lp.state_out_regs[i] as usize];
                    }
                    for i in 0..k {
                        regs[lp.state_in_regs[i] as usize] = tmp_swap[i];
                    }
                    iter += 1;
                }
                break;
            }
        }
    }

    // Export final loop state to `exit_regs` and `final_extras`.
    for i in 0..k {
        regs[lp.exit_regs[i] as usize] = regs[lp.state_in_regs[i] as usize];
    }
    for &(b, e) in &lp.final_extras {
        regs[e as usize] = regs[b as usize];
    }
    EvalStatus::Ok
}

/// Verifies every pure linear counter can be advanced by `skips` cycles with 100% bit-exactness.
fn can_advance_counters_exact(
    lp: &RepeatLoop,
    regs: &[u64],
    tortoise_cnt: &[u64],
    skips: usize,
    lam: usize,
) -> bool {
    for (idx, lc) in lp.linear_counters.iter().enumerate() {
        let cur_bits = regs[lp.state_in_regs[lc.slot_idx] as usize];
        let tor_bits = tortoise_cnt[idx];
        // If bits are already identical after `lam` iterations, repeating `skips` full cycles
        // is guaranteed bit-identical with zero change!
        if cur_bits == tor_bits {
            continue;
        }
        match lc.ty {
            RegType::Real => {
                let cur = f64::from_bits(cur_bits);
                let tor = f64::from_bits(tor_bits);
                if cur.fract() != 0.0 || tor.fract() != 0.0 {
                    return false;
                }
                if cur.abs() > MAX_EXACT_F64_INT || tor.abs() > MAX_EXACT_F64_INT {
                    return false;
                }
                let period_delta = cur - tor;
                if period_delta.fract() != 0.0 || period_delta.abs() > MAX_EXACT_F64_INT {
                    return false;
                }
                // Check maximum excursion during any cycle stays strictly within exact f64 integer range.
                let cycle_excursion = (lc.max_step_abs as f64) * (lam as f64);
                let final_val = cur + (skips as f64) * period_delta;
                if !final_val.is_finite() || final_val.abs() + cycle_excursion > MAX_EXACT_F64_INT {
                    return false;
                }
                // If update used `NegSubR(c, r)`, ensure we never cross 0.0 (which could produce -0.0).
                if lc.uses_neg_sub
                    && !((cur > 0.0 && period_delta > 0.0 && final_val > 0.0)
                        || (cur < 0.0 && period_delta < 0.0 && final_val < 0.0))
                {
                    return false;
                }
            }
            RegType::Int => {
                let cur = i64::from(cur_bits as u32 as i32);
                let tor = i64::from(tor_bits as u32 as i32);
                let period_delta = cur - tor;
                let Some(delta_total) = i64::try_from(skips)
                    .ok()
                    .and_then(|s| s.checked_mul(period_delta))
                else {
                    return false;
                };
                let Some(final_val) = cur.checked_add(delta_total) else {
                    return false;
                };
                let excursion = lc.max_step_abs.saturating_mul(lam as i64);
                let lo = cur.min(final_val).saturating_sub(excursion);
                let hi = cur.max(final_val).saturating_add(excursion);
                if lo < i64::from(i32::MIN) || hi > i64::from(i32::MAX) {
                    return false;
                }
            }
            RegType::Bool => return false,
        }
    }
    true
}

fn advance_counters_exact(lp: &RepeatLoop, regs: &mut [u64], tortoise_cnt: &[u64], skips: usize) {
    for (idx, lc) in lp.linear_counters.iter().enumerate() {
        let reg_id = lp.state_in_regs[lc.slot_idx];
        let cur_bits = regs[reg_id as usize];
        let tor_bits = tortoise_cnt[idx];
        if cur_bits == tor_bits {
            continue;
        }
        match lc.ty {
            RegType::Real => {
                let cur = f64::from_bits(cur_bits);
                let tor = f64::from_bits(tor_bits);
                let period_delta = cur - tor;
                let final_val = cur + (skips as f64) * period_delta;
                set_r(regs, reg_id, final_val);
            }
            RegType::Int => {
                let cur = i64::from(cur_bits as u32 as i32);
                let tor = i64::from(tor_bits as u32 as i32);
                let final_val = (cur + (skips as i64) * (cur - tor)) as i32;
                set_i(regs, reg_id, final_val);
            }
            RegType::Bool => {}
        }
    }
}

/// Executes a `ParamLoop` on a single lane (using Pass 4 `FastIntKernel` when available!).
fn exec_param_loop_scalar(
    lp: &ParamLoop,
    regs: &mut [u64],
    mut tracker: Option<&mut BudgetTracker>,
) -> EvalStatus {
    // Check loop budget once if unconditional straight-line body!
    if let Some(ref mut tr) = tracker {
        if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) = tr.check_stack(lp.body_peak_stack) {
            return s;
        }
        if lp.body_base_ps_ops == lp.body_max_ps_ops {
            let total = lp.body_base_ps_ops.saturating_mul(lp.count);
            if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) = tr.charge(total) {
                return s;
            }
            // Already charged the entire loop up front!
            tracker = None;
        }
    }

    if let Some(ref kernel) = lp.fast_int_kernel {
        exec_fast_int_kernel_scalar(lp, kernel, regs);
        return EvalStatus::Ok;
    }

    let k = lp.state_in_regs.len();
    for i in 0..k {
        regs[lp.state_in_regs[i] as usize] = regs[lp.init_regs[i] as usize];
    }

    let mut tmp_swap_buf = [0u64; 16];
    let mut tmp_swap_vec: Vec<u64>;
    let tmp_swap: &mut [u64] = if k <= 16 {
        &mut tmp_swap_buf[..k]
    } else {
        tmp_swap_vec = vec![0u64; k];
        &mut tmp_swap_vec
    };

    for iter in 0..lp.count {
        let p_ints = &lp.param_ints[iter * lp.int_param_cols..(iter + 1) * lp.int_param_cols];
        let p_reals = &lp.param_reals[iter * lp.real_param_cols..(iter + 1) * lp.real_param_cols];
        let p_ops = &lp.param_ops[iter * lp.op_param_cols..(iter + 1) * lp.op_param_cols];

        let st = if let Some(ref mut tr) = tracker {
            if let s @ (EvalStatus::Err(_) | EvalStatus::Bailout) = tr.charge(lp.body_base_ps_ops) {
                return s;
            }
            exec_stmts_budgeted(&lp.body, regs, p_ints, p_reals, p_ops, tr)
        } else {
            exec_stmts_unchecked(&lp.body, regs, p_ints, p_reals, p_ops)
        };
        match st {
            EvalStatus::Ok => {}
            other => return other,
        }

        for i in 0..k {
            tmp_swap[i] = regs[lp.state_out_regs[i] as usize];
        }
        for i in 0..k {
            regs[lp.state_in_regs[i] as usize] = tmp_swap[i];
        }
    }

    for i in 0..k {
        regs[lp.exit_regs[i] as usize] = regs[lp.state_in_regs[i] as usize];
    }
    for &(b, e) in &lp.final_extras {
        regs[e as usize] = regs[b as usize];
    }
    EvalStatus::Ok
}

/// Pass 4 scalar exact `i32` integer kernel executor (zero division, zero overflow checks).
fn exec_fast_int_kernel_scalar(lp: &ParamLoop, kernel: &FastIntKernel, regs: &mut [u64]) {
    let k = kernel.state_in_kregs.len();
    let mut start_iter = 0usize;
    let mut kregs = [0i32; MAX_KERNEL_REGS];

    if let Some(ref plan) = kernel.plan {
        let fast_rounds = if kernel.final_extra_kregs.is_empty() {
            lp.count
        } else {
            lp.count - 1
        };
        let mut s0 = get_i(regs, lp.init_regs[0]) as u32;
        let mut s1 = get_i(regs, lp.init_regs[1]) as u32;
        exec_fast_int_plan_scalar(plan, &mut s0, &mut s1, fast_rounds);
        if fast_rounds == lp.count {
            set_i(regs, lp.exit_regs[0], s0 as i32);
            set_i(regs, lp.exit_regs[1], s1 as i32);
            return;
        }
        for &(outer, kr) in &kernel.invariant_loads {
            kregs[kr as usize] = get_i(regs, outer);
        }
        kregs[kernel.state_in_kregs[0] as usize] = s0 as i32;
        kregs[kernel.state_in_kregs[1] as usize] = s1 as i32;
        start_iter = fast_rounds;
    } else {
        for &(outer, kr) in &kernel.invariant_loads {
            kregs[kr as usize] = get_i(regs, outer);
        }
        for i in 0..k {
            kregs[kernel.state_in_kregs[i] as usize] = get_i(regs, lp.init_regs[i]);
        }
    }

    let mut tmp = [0i32; MAX_KERNEL_REGS];
    let int_cols = lp.int_param_cols;
    let op_cols = lp.op_param_cols;
    let p_ints = &lp.param_ints;
    let p_ops = &lp.param_ops;
    let b_tables = &kernel.barrett_tables;
    let m_tables = &kernel.mask_tables;
    let ub_tables = &kernel.unified_barrett_tables;

    for iter in start_iter..lp.count {
        let pi_base = iter * int_cols;
        let po_base = iter * op_cols;

        for op in &kernel.ops {
            match *op {
                FastIntOp::LoadParam { dst, col } => {
                    kregs[dst as usize] = p_ints[pi_base + col as usize];
                }
                FastIntOp::Const { dst, val } => {
                    kregs[dst as usize] = val;
                }
                FastIntOp::Move { dst, src } => {
                    kregs[dst as usize] = kregs[src as usize];
                }
                FastIntOp::Add { dst, a, b } => {
                    kregs[dst as usize] = kregs[a as usize].wrapping_add(kregs[b as usize]);
                }
                FastIntOp::AddParam { dst, a, col } => {
                    kregs[dst as usize] =
                        kregs[a as usize].wrapping_add(p_ints[pi_base + col as usize]);
                }
                FastIntOp::Sub { dst, a, b } => {
                    kregs[dst as usize] = kregs[a as usize].wrapping_sub(kregs[b as usize]);
                }
                FastIntOp::Mul { dst, a, b } => {
                    kregs[dst as usize] = kregs[a as usize].wrapping_mul(kregs[b as usize]);
                }
                FastIntOp::MulParam { dst, a, col } => {
                    kregs[dst as usize] =
                        kregs[a as usize].wrapping_mul(p_ints[pi_base + col as usize]);
                }
                FastIntOp::And { dst, a, b } => {
                    kregs[dst as usize] = kregs[a as usize] & kregs[b as usize];
                }
                FastIntOp::AndParam { dst, a, col } => {
                    kregs[dst as usize] = kregs[a as usize] & p_ints[pi_base + col as usize];
                }
                FastIntOp::Or { dst, a, b } => {
                    kregs[dst as usize] = kregs[a as usize] | kregs[b as usize];
                }
                FastIntOp::Xor { dst, a, b } => {
                    kregs[dst as usize] = kregs[a as usize] ^ kregs[b as usize];
                }
                FastIntOp::XorParam { dst, a, col } => {
                    kregs[dst as usize] = kregs[a as usize] ^ p_ints[pi_base + col as usize];
                }
                FastIntOp::Not { dst, a } => {
                    kregs[dst as usize] = !kregs[a as usize];
                }
                FastIntOp::Neg { dst, a } => {
                    kregs[dst as usize] = kregs[a as usize].wrapping_neg();
                }
                FastIntOp::Abs { dst, a } => {
                    kregs[dst as usize] = kregs[a as usize].wrapping_abs();
                }
                FastIntOp::ModConstPos {
                    dst,
                    a,
                    p,
                    magic,
                    shift,
                } => {
                    let x = kregs[a as usize] as u32;
                    kregs[dst as usize] = barrett_rem_pos_u32(x, p, magic, shift) as i32;
                }
                FastIntOp::ModConstSigned {
                    dst,
                    a,
                    p,
                    magic,
                    shift,
                } => {
                    kregs[dst as usize] =
                        barrett_rem_signed_i32(kregs[a as usize], p, magic, shift);
                }
                FastIntOp::ModPow2Pos { dst, a, mask } => {
                    kregs[dst as usize] = kregs[a as usize] & mask;
                }
                FastIntOp::ModVar { dst, a, b } => {
                    kregs[dst as usize] = kregs[a as usize] % kregs[b as usize];
                }
                FastIntOp::ModParamPos {
                    dst,
                    a,
                    col,
                    barrett_idx,
                } => {
                    let p = p_ints[pi_base + col as usize] as u32;
                    let tbl = &b_tables[barrett_idx as usize];
                    let m = tbl.magic[iter];
                    let x = kregs[a as usize] as u32;
                    kregs[dst as usize] = if m == 0 {
                        (x & (p - 1)) as i32
                    } else {
                        barrett_rem_pos_u32(x, p, m, u32::from(tbl.shift[iter])) as i32
                    };
                }
                FastIntOp::IdivVar { dst, a, b } => {
                    kregs[dst as usize] = kregs[a as usize] / kregs[b as usize];
                }
                FastIntOp::BitShift { dst, a, b } => {
                    kregs[dst as usize] = ps_bitshift(kregs[a as usize], kregs[b as usize]);
                }
                FastIntOp::BitShiftConst { dst, a, shift } => {
                    kregs[dst as usize] = ps_bitshift(kregs[a as usize], shift);
                }
                FastIntOp::VarBin { dst, a, b, op_col } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    kregs[dst as usize] =
                        match VarBinOpKind::from_u8(p_ops[po_base + op_col as usize]) {
                            VarBinOpKind::AddI => va.wrapping_add(vb),
                            VarBinOpKind::SubI => va.wrapping_sub(vb),
                            VarBinOpKind::MulI => va.wrapping_mul(vb),
                            VarBinOpKind::BitAnd => va & vb,
                            VarBinOpKind::BitOr => va | vb,
                            VarBinOpKind::BitXor => va ^ vb,
                            VarBinOpKind::ModI => va % vb,
                            VarBinOpKind::IdivI => va / vb,
                            VarBinOpKind::BitShift => ps_bitshift(va, vb),
                        };
                }
                FastIntOp::VarBinParam {
                    dst,
                    a,
                    param_col,
                    op_col,
                    non_neg_a,
                    barrett_idx,
                } => {
                    let va = kregs[a as usize];
                    let vb = p_ints[pi_base + param_col as usize];
                    kregs[dst as usize] =
                        match VarBinOpKind::from_u8(p_ops[po_base + op_col as usize]) {
                            VarBinOpKind::AddI => va.wrapping_add(vb),
                            VarBinOpKind::SubI => va.wrapping_sub(vb),
                            VarBinOpKind::MulI => va.wrapping_mul(vb),
                            VarBinOpKind::BitAnd => va & vb,
                            VarBinOpKind::BitOr => va | vb,
                            VarBinOpKind::BitXor => va ^ vb,
                            VarBinOpKind::ModI => {
                                if vb == 1 {
                                    0
                                } else if let Some(bi) = barrett_idx {
                                    let tbl = &b_tables[bi as usize];
                                    let m = tbl.magic[iter];
                                    let p = vb as u32;
                                    if m == 0 {
                                        if non_neg_a {
                                            va & ((p - 1) as i32)
                                        } else {
                                            barrett_rem_signed_i32(va, p, 0, 0)
                                        }
                                    } else {
                                        let s = u32::from(tbl.shift[iter]);
                                        if non_neg_a {
                                            barrett_rem_pos_u32(va as u32, p, m, s) as i32
                                        } else {
                                            barrett_rem_signed_i32(va, p, m, s)
                                        }
                                    }
                                } else {
                                    va % vb
                                }
                            }
                            VarBinOpKind::IdivI => va / vb,
                            VarBinOpKind::BitShift => ps_bitshift(va, vb),
                        };
                }
                FastIntOp::VarBinOrSelfParam {
                    dst,
                    a,
                    alt_b,
                    param_col,
                    op_col,
                    ..
                } => {
                    let va = kregs[a as usize];
                    let raw = p_ops[po_base + op_col as usize];
                    let vb = if (raw & 0x80) != 0 {
                        kregs[alt_b as usize]
                    } else {
                        p_ints[pi_base + param_col as usize]
                    };
                    kregs[dst as usize] = match VarBinOpKind::from_u8(raw & 0x7F) {
                        VarBinOpKind::AddI => va.wrapping_add(vb),
                        VarBinOpKind::SubI => va.wrapping_sub(vb),
                        VarBinOpKind::MulI => va.wrapping_mul(vb),
                        VarBinOpKind::BitAnd => va & vb,
                        VarBinOpKind::BitOr => va | vb,
                        VarBinOpKind::BitXor => va ^ vb,
                        VarBinOpKind::ModI => va % vb,
                        VarBinOpKind::IdivI => va / vb,
                        VarBinOpKind::BitShift => ps_bitshift(va, vb),
                    };
                }
                FastIntOp::BranchlessAddXor {
                    dst,
                    a,
                    b,
                    mask_table_idx,
                } => {
                    let va = kregs[a as usize] as u32;
                    let vb = kregs[b as usize] as u32;
                    let mask = m_tables[mask_table_idx as usize][iter];
                    let add_v = va.wrapping_add(vb);
                    let xor_v = va ^ vb;
                    kregs[dst as usize] = (add_v ^ ((add_v ^ xor_v) & mask)) as i32;
                }
                FastIntOp::BranchlessAddXorParam {
                    dst,
                    a,
                    param_col,
                    mask_table_idx,
                } => {
                    let va = kregs[a as usize] as u32;
                    let vb = p_ints[pi_base + param_col as usize] as u32;
                    let mask = m_tables[mask_table_idx as usize][iter];
                    let add_v = va.wrapping_add(vb);
                    let xor_v = va ^ vb;
                    kregs[dst as usize] = (add_v ^ ((add_v ^ xor_v) & mask)) as i32;
                }
                FastIntOp::BranchlessModBarrettParam {
                    dst,
                    a,
                    barrett_idx,
                } => {
                    let (p, m, s) = ub_tables[barrett_idx as usize][iter];
                    let x = kregs[a as usize] as u32;
                    let hi = ((u64::from(x) * u64::from(m)) >> 32) as u32;
                    let q = hi.wrapping_shr(s);
                    kregs[dst as usize] = x.wrapping_sub(q.wrapping_mul(p)) as i32;
                }
                FastIntOp::ShiftXorShift { dst, a, s1, s2 } => {
                    let va = kregs[a as usize];
                    kregs[dst as usize] =
                        ps_bitshift(va, i32::from(s1)) ^ ps_bitshift(va, i32::from(s2));
                }
                FastIntOp::MulAdd { dst, a, b, c } => {
                    kregs[dst as usize] = kregs[a as usize]
                        .wrapping_mul(kregs[b as usize])
                        .wrapping_add(kregs[c as usize]);
                }
                FastIntOp::MulAddParam { dst, a, b, col } => {
                    kregs[dst as usize] = kregs[a as usize]
                        .wrapping_mul(kregs[b as usize])
                        .wrapping_add(p_ints[pi_base + col as usize]);
                }
            }
        }

        for i in 0..k {
            tmp[i] = kregs[kernel.state_out_kregs[i] as usize];
        }
        for i in 0..k {
            kregs[kernel.state_in_kregs[i] as usize] = tmp[i];
        }
    }

    for i in 0..k {
        set_i(
            regs,
            lp.exit_regs[i],
            kregs[kernel.state_in_kregs[i] as usize],
        );
    }
    for &(kr, ex) in &kernel.final_extra_kregs {
        set_i(regs, ex, kregs[kr as usize]);
    }
}

// ============================================================================
// Runtime Execution: Pass 4 Batched 8-Wide Evaluator (ARM64 NEON Auto-Vectorized)
// ============================================================================

/// Evaluates a chunk of 64 2D inputs using 64-wide NEON loop vectorization for `FastIntKernel`
/// `ParamLoop`s (saturates all ARM64 NEON pipes and cuts round-table L2 traffic by 8x!).
pub(crate) fn eval_compiled_batch64(
    func: &CompiledFn,
    domain: &[(f64, f64)],
    range: &[(f64, f64)],
    inputs_xy: &[[f64; 2]; 64],
    outputs: &mut [[f64; 4]; 64],
    n_out: usize,
) -> Result<(), ()> {
    let n_regs = func.reg_types.len();
    let mut regs_inline = [[0u64; 64]; 32];
    let mut regs_heap: Vec<[u64; 64]>;
    let regs: &mut [[u64; 64]] = if n_regs <= 32 {
        &mut regs_inline[..n_regs]
    } else {
        regs_heap = vec![[0u64; 64]; n_regs];
        &mut regs_heap
    };

    let (dx0, dx1) = domain[0];
    let (dy0, dy1) = domain[1];
    let mask_nz = func.non_neg_zero_input_mask;
    let neg_zero = (-0.0_f64).to_bits();
    for l in 0..64 {
        let rx = inputs_xy[l][0];
        let ry = inputs_xy[l][1];
        if rx.is_nan() || ry.is_nan() {
            return Err(());
        }
        let cx = rx.clamp(dx0, dx1).to_bits();
        let cy = ry.clamp(dy0, dy1).to_bits();
        if mask_nz != 0
            && (((mask_nz & 1) != 0 && cx == neg_zero) || ((mask_nz & 2) != 0 && cy == neg_zero))
        {
            return Err(());
        }
        regs[0][l] = cx;
        regs[1][l] = cy;
    }

    exec_stmts_batch64(&func.body, regs, &[], &[], &[])?;

    for (j, &(reg, ty)) in func.output_regs.iter().enumerate().take(n_out) {
        let (r0, r1) = range[j];
        let lane_vals = regs[reg as usize];
        for l in 0..64 {
            let val = match ty {
                RegType::Real => f64::from_bits(lane_vals[l]),
                RegType::Int => f64::from(lane_vals[l] as u32 as i32),
                RegType::Bool => return Err(()),
            };
            if !val.is_finite() {
                return Err(());
            }
            outputs[l][j] = val.clamp(r0, r1);
        }
    }

    Ok(())
}

fn exec_stmts_batch64(
    stmts: &[Stmt],
    regs: &mut [[u64; 64]],
    param_ints: &[i32],
    param_reals: &[f64],
    param_ops: &[u8],
) -> Result<(), ()> {
    let n_regs = regs.len();
    let mut sub_inline = [[0u64; 8]; INLINE_REGS];
    let mut sub_heap: Vec<[u64; 8]>;
    let sub: &mut [[u64; 8]] = if n_regs <= INLINE_REGS {
        &mut sub_inline[..n_regs]
    } else {
        sub_heap = vec![[0u64; 8]; n_regs];
        &mut sub_heap
    };

    for stmt in stmts {
        if let Stmt::ParamLoop(lp) = stmt
            && let Some(ref kernel) = lp.fast_int_kernel
        {
            exec_fast_int_kernel_batch::<64>(lp, kernel, regs);
            continue;
        }
        let one_stmt = std::slice::from_ref(stmt);
        for chunk in 0..8 {
            let off = chunk * 8;
            for r in 0..n_regs {
                sub[r].copy_from_slice(&regs[r][off..off + 8]);
            }
            exec_stmts_batch8(one_stmt, sub, param_ints, param_reals, param_ops)?;
            for r in 0..n_regs {
                regs[r][off..off + 8].copy_from_slice(&sub[r]);
            }
        }
    }
    Ok(())
}

/// Evaluates a chunk of 8 2D inputs in lockstep across `[u64; 8]` / `[i64; 8]` / `[f64; 8]` lanes.
/// Returns `Ok(())` on success, or `Err(())` if any lane encounters an error/bailout (caller falls
/// back to per-point evaluation for those 8 points to preserve exact per-point errors).
pub(crate) fn eval_compiled_batch8(
    func: &CompiledFn,
    domain: &[(f64, f64)],
    range: &[(f64, f64)],
    inputs_xy: &[[f64; 2]; 8],
    outputs: &mut [[f64; 4]; 8],
    n_out: usize,
) -> Result<(), ()> {
    let n_regs = func.reg_types.len();
    let mut regs_inline = [[0u64; 8]; INLINE_REGS];
    let mut regs_heap: Vec<[u64; 8]>;
    let regs: &mut [[u64; 8]] = if n_regs <= INLINE_REGS {
        &mut regs_inline[..n_regs]
    } else {
        regs_heap = vec![[0u64; 8]; n_regs];
        &mut regs_heap
    };

    let (dx0, dx1) = domain[0];
    let (dy0, dy1) = domain[1];
    let mask_nz = func.non_neg_zero_input_mask;
    let neg_zero = (-0.0_f64).to_bits();
    for l in 0..8 {
        let rx = inputs_xy[l][0];
        let ry = inputs_xy[l][1];
        if rx.is_nan() || ry.is_nan() {
            return Err(());
        }
        let cx = rx.clamp(dx0, dx1).to_bits();
        let cy = ry.clamp(dy0, dy1).to_bits();
        if mask_nz != 0
            && (((mask_nz & 1) != 0 && cx == neg_zero) || ((mask_nz & 2) != 0 && cy == neg_zero))
        {
            return Err(());
        }
        regs[0][l] = cx;
        regs[1][l] = cy;
    }

    exec_stmts_batch8(&func.body, regs, &[], &[], &[])?;

    for (j, &(reg, ty)) in func.output_regs.iter().enumerate().take(n_out) {
        let (r0, r1) = range[j];
        let lane_vals = regs[reg as usize];
        for l in 0..8 {
            let val = match ty {
                RegType::Real => f64::from_bits(lane_vals[l]),
                RegType::Int => f64::from(lane_vals[l] as u32 as i32),
                RegType::Bool => return Err(()),
            };
            if !val.is_finite() {
                return Err(());
            }
            outputs[l][j] = val.clamp(r0, r1);
        }
    }

    Ok(())
}

fn exec_stmts_batch8(
    stmts: &[Stmt],
    regs: &mut [[u64; 8]],
    param_ints: &[i32],
    param_reals: &[f64],
    param_ops: &[u8],
) -> Result<(), ()> {
    for stmt in stmts {
        match stmt {
            Stmt::Op { dst, op } => {
                exec_reg_op_batch8(*dst, *op, regs, param_ints, param_reals, param_ops)?;
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
                merges,
                ..
            } => {
                let c = regs[*cond as usize];
                let all_true = c.iter().all(|&v| v != 0);
                let all_false = c.iter().all(|&v| v == 0);
                if all_true {
                    exec_stmts_batch8(then_body, regs, param_ints, param_reals, param_ops)?;
                    for &(t, _, dst) in merges {
                        regs[dst as usize] = regs[t as usize];
                    }
                } else if all_false {
                    exec_stmts_batch8(else_body, regs, param_ints, param_reals, param_ops)?;
                    for &(_, e, dst) in merges {
                        regs[dst as usize] = regs[e as usize];
                    }
                } else if exec_stmts_batch8(then_body, regs, param_ints, param_reals, param_ops)
                    .is_ok()
                    && exec_stmts_batch8(else_body, regs, param_ints, param_reals, param_ops)
                        .is_ok()
                {
                    // Divergent lanes, and no lane fails in either branch. Every register is
                    // defined once, so both branches can run in place: each lane keeps its own.
                    for &(t, e, dst) in merges {
                        let (then, other) = (regs[t as usize], regs[e as usize]);
                        regs[dst as usize] =
                            std::array::from_fn(|l| if c[l] != 0 { then[l] } else { other[l] });
                    }
                } else {
                    // Divergent lanes: execute per-lane scalar so inactive lanes never trigger
                    // spurious division-by-zero / domain errors!
                    let mut lane_regs = vec![0u64; regs.len()];
                    for l in 0..8 {
                        for r in 0..regs.len() {
                            lane_regs[r] = regs[r][l];
                        }
                        if c[l] != 0 {
                            if !matches!(
                                exec_stmts_unchecked(
                                    then_body,
                                    &mut lane_regs,
                                    param_ints,
                                    param_reals,
                                    param_ops,
                                ),
                                EvalStatus::Ok
                            ) {
                                return Err(());
                            }
                            for &(t, _, dst) in merges {
                                regs[dst as usize][l] = lane_regs[t as usize];
                            }
                        } else {
                            if !matches!(
                                exec_stmts_unchecked(
                                    else_body,
                                    &mut lane_regs,
                                    param_ints,
                                    param_reals,
                                    param_ops,
                                ),
                                EvalStatus::Ok
                            ) {
                                return Err(());
                            }
                            for &(_, e, dst) in merges {
                                regs[dst as usize][l] = lane_regs[e as usize];
                            }
                        }
                    }
                }
            }
            Stmt::RepeatLoop(lp) => {
                if let Some(ref fk) = lp.flat_kernel {
                    exec_flat_repeat_batch8(lp, fk, regs)?;
                    continue;
                }
                // Fallback: Execute Brent cycle-accelerated loop independently per lane.
                let n_regs = regs.len();
                let mut lane_inline = [0u64; INLINE_REGS];
                let mut lane_heap: Vec<u64>;
                let lane_regs: &mut [u64] = if n_regs <= INLINE_REGS {
                    &mut lane_inline[..n_regs]
                } else {
                    lane_heap = vec![0u64; n_regs];
                    &mut lane_heap
                };
                #[allow(clippy::needless_range_loop)]
                for l in 0..8 {
                    for (r, reg_lanes) in regs.iter().enumerate() {
                        lane_regs[r] = reg_lanes[l];
                    }
                    if !matches!(exec_repeat_loop(lp, lane_regs, None), EvalStatus::Ok) {
                        return Err(());
                    }
                    for &ex in &lp.exit_regs {
                        regs[ex as usize][l] = lane_regs[ex as usize];
                    }
                    for &(_, ex) in &lp.final_extras {
                        regs[ex as usize][l] = lane_regs[ex as usize];
                    }
                }
            }
            Stmt::ParamLoop(lp) => {
                if let Some(ref kernel) = lp.fast_int_kernel {
                    exec_fast_int_kernel_batch::<8>(lp, kernel, regs);
                } else {
                    let k = lp.state_in_regs.len();
                    for i in 0..k {
                        regs[lp.state_in_regs[i] as usize] = regs[lp.init_regs[i] as usize];
                    }
                    let mut tmp = vec![[0u64; 8]; k];
                    for iter in 0..lp.count {
                        let p_ints = &lp.param_ints
                            [iter * lp.int_param_cols..(iter + 1) * lp.int_param_cols];
                        let p_reals = &lp.param_reals
                            [iter * lp.real_param_cols..(iter + 1) * lp.real_param_cols];
                        let p_ops =
                            &lp.param_ops[iter * lp.op_param_cols..(iter + 1) * lp.op_param_cols];
                        exec_stmts_batch8(&lp.body, regs, p_ints, p_reals, p_ops)?;
                        for i in 0..k {
                            tmp[i] = regs[lp.state_out_regs[i] as usize];
                        }
                        for i in 0..k {
                            regs[lp.state_in_regs[i] as usize] = tmp[i];
                        }
                    }
                    for i in 0..k {
                        regs[lp.exit_regs[i] as usize] = regs[lp.state_in_regs[i] as usize];
                    }
                    for &(b, e) in &lp.final_extras {
                        regs[e as usize] = regs[b as usize];
                    }
                }
            }
        }
    }
    Ok(())
}

/// Pass 4 N-wide auto-vectorized `[i32; N]` integer kernel executor (`N = 8` or `N = 64`).
fn exec_fast_int_kernel_batch<const N: usize>(
    lp: &ParamLoop,
    kernel: &FastIntKernel,
    regs: &mut [[u64; N]],
) {
    let k = kernel.state_in_kregs.len();
    let mut start_iter = 0usize;

    if let Some(ref plan) = kernel.plan {
        let fast_rounds = if kernel.final_extra_kregs.is_empty() {
            lp.count
        } else {
            lp.count - 1
        };
        let src0 = regs[lp.init_regs[0] as usize];
        let src1 = regs[lp.init_regs[1] as usize];
        let mut s0 = [0u32; N];
        let mut s1 = [0u32; N];
        for l in 0..N {
            s0[l] = src0[l] as u32;
            s1[l] = src1[l] as u32;
        }
        exec_fast_int_plan_batch::<N>(plan, &mut s0, &mut s1, fast_rounds);
        if fast_rounds == lp.count {
            let dst0 = &mut regs[lp.exit_regs[0] as usize];
            for l in 0..N {
                dst0[l] = u64::from(s0[l]);
            }
            let dst1 = &mut regs[lp.exit_regs[1] as usize];
            for l in 0..N {
                dst1[l] = u64::from(s1[l]);
            }
            return;
        }
        let mut kregs = [[0i32; N]; MAX_KERNEL_REGS];
        for &(outer, kr) in &kernel.invariant_loads {
            let src = regs[outer as usize];
            let dst = &mut kregs[kr as usize];
            for l in 0..N {
                dst[l] = src[l] as u32 as i32;
            }
        }
        for l in 0..N {
            kregs[kernel.state_in_kregs[0] as usize][l] = s0[l] as i32;
            kregs[kernel.state_in_kregs[1] as usize][l] = s1[l] as i32;
        }
        start_iter = fast_rounds;
        exec_fast_int_kernel_general_loop::<N>(lp, kernel, regs, &mut kregs, start_iter);
        return;
    }

    let mut kregs = [[0i32; N]; MAX_KERNEL_REGS];
    for &(outer, kr) in &kernel.invariant_loads {
        let src = regs[outer as usize];
        let dst = &mut kregs[kr as usize];
        for l in 0..N {
            dst[l] = src[l] as u32 as i32;
        }
    }
    for i in 0..k {
        let src = regs[lp.init_regs[i] as usize];
        let dst = &mut kregs[kernel.state_in_kregs[i] as usize];
        for l in 0..N {
            dst[l] = src[l] as u32 as i32;
        }
    }
    exec_fast_int_kernel_general_loop::<N>(lp, kernel, regs, &mut kregs, start_iter);
}

fn exec_fast_int_kernel_general_loop<const N: usize>(
    lp: &ParamLoop,
    kernel: &FastIntKernel,
    regs: &mut [[u64; N]],
    kregs: &mut [[i32; N]; MAX_KERNEL_REGS],
    start_iter: usize,
) {
    let k = kernel.state_in_kregs.len();
    let mut tmp = [[0i32; N]; MAX_KERNEL_REGS];
    let int_cols = lp.int_param_cols;
    let op_cols = lp.op_param_cols;
    let p_ints = &lp.param_ints;
    let p_ops = &lp.param_ops;
    let b_tables = &kernel.barrett_tables;
    let m_tables = &kernel.mask_tables;
    let ub_tables = &kernel.unified_barrett_tables;
    let fast_feistel2_swap = k == 2 && kernel.state_out_kregs[0] == kernel.state_in_kregs[1];

    for iter in start_iter..lp.count {
        let pi_base = iter * int_cols;
        let po_base = iter * op_cols;

        for op in &kernel.ops {
            match *op {
                FastIntOp::LoadParam { dst, col } => {
                    kregs[dst as usize] = [p_ints[pi_base + col as usize]; N];
                }
                FastIntOp::Const { dst, val } => {
                    kregs[dst as usize] = [val; N];
                }
                FastIntOp::Move { dst, src } => {
                    kregs[dst as usize] = kregs[src as usize];
                }
                FastIntOp::Add { dst, a, b } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l].wrapping_add(vb[l]);
                    }
                }
                FastIntOp::AddParam { dst, a, col } => {
                    let va = kregs[a as usize];
                    let vb = p_ints[pi_base + col as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l].wrapping_add(vb);
                    }
                }
                FastIntOp::Sub { dst, a, b } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l].wrapping_sub(vb[l]);
                    }
                }
                FastIntOp::Mul { dst, a, b } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l].wrapping_mul(vb[l]);
                    }
                }
                FastIntOp::MulParam { dst, a, col } => {
                    let va = kregs[a as usize];
                    let vb = p_ints[pi_base + col as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l].wrapping_mul(vb);
                    }
                }
                FastIntOp::And { dst, a, b } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l] & vb[l];
                    }
                }
                FastIntOp::AndParam { dst, a, col } => {
                    let va = kregs[a as usize];
                    let vb = p_ints[pi_base + col as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l] & vb;
                    }
                }
                FastIntOp::Or { dst, a, b } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l] | vb[l];
                    }
                }
                FastIntOp::Xor { dst, a, b } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l] ^ vb[l];
                    }
                }
                FastIntOp::XorParam { dst, a, col } => {
                    let va = kregs[a as usize];
                    let vb = p_ints[pi_base + col as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l] ^ vb;
                    }
                }
                FastIntOp::Not { dst, a } => {
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = !va[l];
                    }
                }
                FastIntOp::Neg { dst, a } => {
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l].wrapping_neg();
                    }
                }
                FastIntOp::Abs { dst, a } => {
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l].wrapping_abs();
                    }
                }
                FastIntOp::ModConstPos {
                    dst,
                    a,
                    p,
                    magic,
                    shift,
                } => {
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    let s32 = shift - 32;
                    for l in 0..N {
                        let x = va[l] as u32;
                        let hi = ((u64::from(x) * u64::from(magic)) >> 32) as u32;
                        let q = hi.wrapping_shr(s32);
                        out[l] = x.wrapping_sub(q.wrapping_mul(p)) as i32;
                    }
                }
                FastIntOp::ModConstSigned {
                    dst,
                    a,
                    p,
                    magic,
                    shift,
                } => {
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = barrett_rem_signed_i32(va[l], p, magic, shift);
                    }
                }
                FastIntOp::ModPow2Pos { dst, a, mask } => {
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l] & mask;
                    }
                }
                FastIntOp::ModVar { dst, a, b } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l] % vb[l];
                    }
                }
                FastIntOp::ModParamPos {
                    dst,
                    a,
                    col,
                    barrett_idx,
                } => {
                    let p = p_ints[pi_base + col as usize] as u32;
                    let tbl = &b_tables[barrett_idx as usize];
                    let m = tbl.magic[iter];
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    if m == 0 {
                        let mask = (p - 1) as i32;
                        for l in 0..N {
                            out[l] = va[l] & mask;
                        }
                    } else {
                        let s32 = u32::from(tbl.shift[iter]) - 32;
                        for l in 0..N {
                            let x = va[l] as u32;
                            let hi = ((u64::from(x) * u64::from(m)) >> 32) as u32;
                            let q = hi.wrapping_shr(s32);
                            out[l] = x.wrapping_sub(q.wrapping_mul(p)) as i32;
                        }
                    }
                }
                FastIntOp::IdivVar { dst, a, b } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l] / vb[l];
                    }
                }
                FastIntOp::BitShift { dst, a, b } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = ps_bitshift(va[l], vb[l]);
                    }
                }
                FastIntOp::BitShiftConst { dst, a, shift } => {
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    if shift >= 0 {
                        let s = shift as u32;
                        if s >= 32 {
                            *out = [0; N];
                        } else {
                            for l in 0..N {
                                out[l] = ((va[l] as u32) << s) as i32;
                            }
                        }
                    } else {
                        let s = shift.unsigned_abs();
                        if s >= 32 {
                            *out = [0; N];
                        } else {
                            for l in 0..N {
                                out[l] = ((va[l] as u32) >> s) as i32;
                            }
                        }
                    }
                }
                FastIntOp::VarBin { dst, a, b, op_col } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let out = &mut kregs[dst as usize];
                    match VarBinOpKind::from_u8(p_ops[po_base + op_col as usize]) {
                        VarBinOpKind::AddI => {
                            for l in 0..N {
                                out[l] = va[l].wrapping_add(vb[l]);
                            }
                        }
                        VarBinOpKind::SubI => {
                            for l in 0..N {
                                out[l] = va[l].wrapping_sub(vb[l]);
                            }
                        }
                        VarBinOpKind::MulI => {
                            for l in 0..N {
                                out[l] = va[l].wrapping_mul(vb[l]);
                            }
                        }
                        VarBinOpKind::BitAnd => {
                            for l in 0..N {
                                out[l] = va[l] & vb[l];
                            }
                        }
                        VarBinOpKind::BitOr => {
                            for l in 0..N {
                                out[l] = va[l] | vb[l];
                            }
                        }
                        VarBinOpKind::BitXor => {
                            for l in 0..N {
                                out[l] = va[l] ^ vb[l];
                            }
                        }
                        VarBinOpKind::ModI => {
                            for l in 0..N {
                                out[l] = va[l] % vb[l];
                            }
                        }
                        VarBinOpKind::IdivI => {
                            for l in 0..N {
                                out[l] = va[l] / vb[l];
                            }
                        }
                        VarBinOpKind::BitShift => {
                            for l in 0..N {
                                out[l] = ps_bitshift(va[l], vb[l]);
                            }
                        }
                    }
                }
                FastIntOp::VarBinParam {
                    dst,
                    a,
                    param_col,
                    op_col,
                    non_neg_a,
                    barrett_idx,
                } => {
                    let va = kregs[a as usize];
                    let vb = p_ints[pi_base + param_col as usize];
                    let out = &mut kregs[dst as usize];
                    match VarBinOpKind::from_u8(p_ops[po_base + op_col as usize]) {
                        VarBinOpKind::AddI => {
                            for l in 0..N {
                                out[l] = va[l].wrapping_add(vb);
                            }
                        }
                        VarBinOpKind::SubI => {
                            for l in 0..N {
                                out[l] = va[l].wrapping_sub(vb);
                            }
                        }
                        VarBinOpKind::MulI => {
                            for l in 0..N {
                                out[l] = va[l].wrapping_mul(vb);
                            }
                        }
                        VarBinOpKind::BitAnd => {
                            for l in 0..N {
                                out[l] = va[l] & vb;
                            }
                        }
                        VarBinOpKind::BitOr => {
                            for l in 0..N {
                                out[l] = va[l] | vb;
                            }
                        }
                        VarBinOpKind::BitXor => {
                            for l in 0..N {
                                out[l] = va[l] ^ vb;
                            }
                        }
                        VarBinOpKind::ModI => {
                            if vb == 1 {
                                *out = [0; N];
                            } else if let Some(bi) = barrett_idx {
                                let tbl = &b_tables[bi as usize];
                                let m = tbl.magic[iter];
                                let p = vb as u32;
                                if m == 0 {
                                    if non_neg_a {
                                        let mask = (p - 1) as i32;
                                        for l in 0..N {
                                            out[l] = va[l] & mask;
                                        }
                                    } else {
                                        for l in 0..N {
                                            out[l] = barrett_rem_signed_i32(va[l], p, 0, 0);
                                        }
                                    }
                                } else {
                                    let s = u32::from(tbl.shift[iter]);
                                    if non_neg_a {
                                        let s32 = s - 32;
                                        for l in 0..N {
                                            let x = va[l] as u32;
                                            let hi = ((u64::from(x) * u64::from(m)) >> 32) as u32;
                                            let q = hi.wrapping_shr(s32);
                                            out[l] = x.wrapping_sub(q.wrapping_mul(p)) as i32;
                                        }
                                    } else {
                                        for l in 0..N {
                                            out[l] = barrett_rem_signed_i32(va[l], p, m, s);
                                        }
                                    }
                                }
                            } else {
                                for l in 0..N {
                                    out[l] = va[l] % vb;
                                }
                            }
                        }
                        VarBinOpKind::IdivI => {
                            for l in 0..N {
                                out[l] = va[l] / vb;
                            }
                        }
                        VarBinOpKind::BitShift => {
                            for l in 0..N {
                                out[l] = ps_bitshift(va[l], vb);
                            }
                        }
                    }
                }
                FastIntOp::VarBinOrSelfParam {
                    dst,
                    a,
                    alt_b,
                    param_col,
                    op_col,
                    ..
                } => {
                    let va = kregs[a as usize];
                    let raw = p_ops[po_base + op_col as usize];
                    let use_alt = (raw & 0x80) != 0;
                    let kind = VarBinOpKind::from_u8(raw & 0x7F);
                    if use_alt {
                        let vb = kregs[alt_b as usize];
                        let out = &mut kregs[dst as usize];
                        match kind {
                            VarBinOpKind::AddI => {
                                for l in 0..N {
                                    out[l] = va[l].wrapping_add(vb[l]);
                                }
                            }
                            VarBinOpKind::SubI => {
                                for l in 0..N {
                                    out[l] = va[l].wrapping_sub(vb[l]);
                                }
                            }
                            VarBinOpKind::MulI => {
                                for l in 0..N {
                                    out[l] = va[l].wrapping_mul(vb[l]);
                                }
                            }
                            VarBinOpKind::BitAnd => {
                                for l in 0..N {
                                    out[l] = va[l] & vb[l];
                                }
                            }
                            VarBinOpKind::BitOr => {
                                for l in 0..N {
                                    out[l] = va[l] | vb[l];
                                }
                            }
                            VarBinOpKind::BitXor => {
                                for l in 0..N {
                                    out[l] = va[l] ^ vb[l];
                                }
                            }
                            VarBinOpKind::ModI => {
                                for l in 0..N {
                                    out[l] = va[l] % vb[l];
                                }
                            }
                            VarBinOpKind::IdivI => {
                                for l in 0..N {
                                    out[l] = va[l] / vb[l];
                                }
                            }
                            VarBinOpKind::BitShift => {
                                for l in 0..N {
                                    out[l] = ps_bitshift(va[l], vb[l]);
                                }
                            }
                        }
                    } else {
                        let vb = p_ints[pi_base + param_col as usize];
                        let out = &mut kregs[dst as usize];
                        match kind {
                            VarBinOpKind::AddI => {
                                for l in 0..N {
                                    out[l] = va[l].wrapping_add(vb);
                                }
                            }
                            VarBinOpKind::SubI => {
                                for l in 0..N {
                                    out[l] = va[l].wrapping_sub(vb);
                                }
                            }
                            VarBinOpKind::MulI => {
                                for l in 0..N {
                                    out[l] = va[l].wrapping_mul(vb);
                                }
                            }
                            VarBinOpKind::BitAnd => {
                                for l in 0..N {
                                    out[l] = va[l] & vb;
                                }
                            }
                            VarBinOpKind::BitOr => {
                                for l in 0..N {
                                    out[l] = va[l] | vb;
                                }
                            }
                            VarBinOpKind::BitXor => {
                                for l in 0..N {
                                    out[l] = va[l] ^ vb;
                                }
                            }
                            VarBinOpKind::ModI => {
                                for l in 0..N {
                                    out[l] = va[l] % vb;
                                }
                            }
                            VarBinOpKind::IdivI => {
                                for l in 0..N {
                                    out[l] = va[l] / vb;
                                }
                            }
                            VarBinOpKind::BitShift => {
                                for l in 0..N {
                                    out[l] = ps_bitshift(va[l], vb);
                                }
                            }
                        }
                    }
                }
                FastIntOp::BranchlessAddXor {
                    dst,
                    a,
                    b,
                    mask_table_idx,
                } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let mask = m_tables[mask_table_idx as usize][iter];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        let a32 = va[l] as u32;
                        let b32 = vb[l] as u32;
                        let add_v = a32.wrapping_add(b32);
                        let xor_v = a32 ^ b32;
                        out[l] = (add_v ^ ((add_v ^ xor_v) & mask)) as i32;
                    }
                }
                FastIntOp::BranchlessAddXorParam {
                    dst,
                    a,
                    param_col,
                    mask_table_idx,
                } => {
                    let va = kregs[a as usize];
                    let vb = p_ints[pi_base + param_col as usize] as u32;
                    let mask = m_tables[mask_table_idx as usize][iter];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        let a32 = va[l] as u32;
                        let add_v = a32.wrapping_add(vb);
                        let xor_v = a32 ^ vb;
                        out[l] = (add_v ^ ((add_v ^ xor_v) & mask)) as i32;
                    }
                }
                FastIntOp::BranchlessModBarrettParam {
                    dst,
                    a,
                    barrett_idx,
                } => {
                    let (p, m, s) = ub_tables[barrett_idx as usize][iter];
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        let x = va[l] as u32;
                        let hi = ((u64::from(x) * u64::from(m)) >> 32) as u32;
                        let q = hi.wrapping_shr(s);
                        out[l] = x.wrapping_sub(q.wrapping_mul(p)) as i32;
                    }
                }
                FastIntOp::ShiftXorShift { dst, a, s1, s2 } => {
                    let va = kregs[a as usize];
                    let out = &mut kregs[dst as usize];
                    if s1 >= 0 && s2 < 0 {
                        let sh1 = s1 as u32;
                        let sh2 = (-s2) as u32;
                        for l in 0..N {
                            let u = va[l] as u32;
                            out[l] = ((u << sh1) ^ (u >> sh2)) as i32;
                        }
                    } else {
                        for l in 0..N {
                            out[l] = ps_bitshift(va[l], i32::from(s1))
                                ^ ps_bitshift(va[l], i32::from(s2));
                        }
                    }
                }
                FastIntOp::MulAdd { dst, a, b, c } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let vc = kregs[c as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l].wrapping_mul(vb[l]).wrapping_add(vc[l]);
                    }
                }
                FastIntOp::MulAddParam { dst, a, b, col } => {
                    let va = kregs[a as usize];
                    let vb = kregs[b as usize];
                    let vc = p_ints[pi_base + col as usize];
                    let out = &mut kregs[dst as usize];
                    for l in 0..N {
                        out[l] = va[l].wrapping_mul(vb[l]).wrapping_add(vc);
                    }
                }
            }
        }

        if fast_feistel2_swap {
            let s0 = kernel.state_in_kregs[0] as usize;
            let s1 = kernel.state_in_kregs[1] as usize;
            let o1 = kernel.state_out_kregs[1] as usize;
            kregs[s0] = kregs[s1];
            kregs[s1] = kregs[o1];
        } else {
            for i in 0..k {
                tmp[i] = kregs[kernel.state_out_kregs[i] as usize];
            }
            for i in 0..k {
                kregs[kernel.state_in_kregs[i] as usize] = tmp[i];
            }
        }
    }

    for i in 0..k {
        let src = kregs[kernel.state_in_kregs[i] as usize];
        let dst = &mut regs[lp.exit_regs[i] as usize];
        for l in 0..N {
            dst[l] = src[l] as u32 as u64;
        }
    }
    for &(kr, ex) in &kernel.final_extra_kregs {
        let src = kregs[kr as usize];
        let dst = &mut regs[ex as usize];
        for l in 0..N {
            dst[l] = src[l] as u32 as u64;
        }
    }
}

#[inline]
fn exec_reg_op_batch8(
    dst: RegId,
    op: RegOp,
    regs: &mut [[u64; 8]],
    param_ints: &[i32],
    param_reals: &[f64],
    param_ops: &[u8],
) -> Result<(), ()> {
    match op {
        RegOp::ConstInt(v) => regs[dst as usize] = [v as u32 as u64; 8],
        RegOp::ConstReal(v) => regs[dst as usize] = [v.to_bits(); 8],
        RegOp::ConstBool(v) => regs[dst as usize] = [u64::from(v); 8],
        RegOp::Move(a) => regs[dst as usize] = regs[a as usize],
        RegOp::IntToReal(a) => {
            let va = regs[a as usize];
            let out = &mut regs[dst as usize];
            for l in 0..8 {
                out[l] = f64::from(va[l] as u32 as i32).to_bits();
            }
        }
        RegOp::AddR(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let mut out = [0.0f64; 8];
            for l in 0..8 {
                out[l] = f64::from_bits(va[l]) + f64::from_bits(vb[l]);
            }
            if !out.iter().all(|v| v.is_finite()) {
                return Err(());
            }
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = out[l].to_bits();
            }
        }
        RegOp::SubR(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let mut out = [0.0f64; 8];
            for l in 0..8 {
                out[l] = f64::from_bits(va[l]) - f64::from_bits(vb[l]);
            }
            if !out.iter().all(|v| v.is_finite()) {
                return Err(());
            }
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = out[l].to_bits();
            }
        }
        RegOp::MulR(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let mut out = [0.0f64; 8];
            for l in 0..8 {
                out[l] = f64::from_bits(va[l]) * f64::from_bits(vb[l]);
            }
            if !out.iter().all(|v| v.is_finite()) {
                return Err(());
            }
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = out[l].to_bits();
            }
        }
        RegOp::DivR(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let mut out = [0.0f64; 8];
            for l in 0..8 {
                let den = f64::from_bits(vb[l]);
                if den == 0.0 {
                    return Err(());
                }
                let v = f64::from_bits(va[l]) / den;
                if !v.is_finite() {
                    return Err(());
                }
                out[l] = v;
            }
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = out[l].to_bits();
            }
        }
        RegOp::NegR(a) => {
            let va = regs[a as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = (-f64::from_bits(va[l])).to_bits();
            }
        }
        RegOp::NegSubR(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let mut out = [0.0f64; 8];
            for l in 0..8 {
                out[l] = -(f64::from_bits(va[l]) - f64::from_bits(vb[l]));
            }
            if !out.iter().all(|v| v.is_finite()) {
                return Err(());
            }
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = out[l].to_bits();
            }
        }
        RegOp::AbsR(a) => {
            let va = regs[a as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = f64::from_bits(va[l]).abs().to_bits();
            }
        }
        RegOp::CviR(a) => {
            let va = regs[a as usize];
            let mut out = [0u64; 8];
            for l in 0..8 {
                let t = f64::from_bits(va[l]).trunc();
                if !t.is_finite() || t < f64::from(i32::MIN) || t > f64::from(i32::MAX) {
                    return Err(());
                }
                out[l] = (t as i32) as u32 as u64;
            }
            regs[dst as usize] = out;
        }
        RegOp::AddIExact(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = (va[l] as u32 as i32).wrapping_add(vb[l] as u32 as i32) as u32 as u64;
            }
        }
        RegOp::SubIExact(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = (va[l] as u32 as i32).wrapping_sub(vb[l] as u32 as i32) as u32 as u64;
            }
        }
        RegOp::MulIExact(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = (va[l] as u32 as i32).wrapping_mul(vb[l] as u32 as i32) as u32 as u64;
            }
        }
        RegOp::BitAnd(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = ((va[l] as u32) & (vb[l] as u32)) as u64;
            }
        }
        RegOp::BitOr(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = ((va[l] as u32) | (vb[l] as u32)) as u64;
            }
        }
        RegOp::BitXor(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = ((va[l] as u32) ^ (vb[l] as u32)) as u64;
            }
        }
        RegOp::SinDeg(a) => {
            let va = regs[a as usize];
            let deg = std::array::from_fn(|l| f64::from_bits(va[l]));
            let res = ps_sin_x8(deg);
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = res[l].to_bits();
            }
        }
        RegOp::CosDeg(a) => {
            let va = regs[a as usize];
            let deg = std::array::from_fn(|l| f64::from_bits(va[l]));
            let res = ps_cos_x8(deg);
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = res[l].to_bits();
            }
        }
        RegOp::LtR(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = u64::from(f64::from_bits(va[l]) < f64::from_bits(vb[l]));
            }
        }
        RegOp::LeR(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = u64::from(f64::from_bits(va[l]) <= f64::from_bits(vb[l]));
            }
        }
        RegOp::GtR(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = u64::from(f64::from_bits(va[l]) > f64::from_bits(vb[l]));
            }
        }
        RegOp::GeR(a, b) => {
            let va = regs[a as usize];
            let vb = regs[b as usize];
            let d = &mut regs[dst as usize];
            for l in 0..8 {
                d[l] = u64::from(f64::from_bits(va[l]) >= f64::from_bits(vb[l]));
            }
        }
        _ => {
            // Remaining ops execute per-lane using the exact scalar op semantics.
            let mut tmp = [0u64; 8];
            let mut single = [0u64; 3];
            let (oa, ob) = op.operands();
            let remapped_op = op.map_operands(|r| {
                if Some(r) == oa {
                    0
                } else if Some(r) == ob {
                    1
                } else {
                    0
                }
            });
            for l in 0..8 {
                if let Some(ra) = oa {
                    single[0] = regs[ra as usize][l];
                }
                if let Some(rb) = ob {
                    single[1] = regs[rb as usize][l];
                }
                if !matches!(
                    exec_reg_op_scalar(
                        2,
                        remapped_op,
                        &mut single,
                        param_ints,
                        param_reals,
                        param_ops
                    ),
                    EvalStatus::Ok
                ) {
                    return Err(());
                }
                tmp[l] = single[2];
            }
            regs[dst as usize] = tmp;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use nova_core::{Budget, NovaError};

    use crate::compiler::{
        barrett_rem_pos, barrett_rem_pos_u32, barrett_rem_signed, barrett_rem_signed_i32,
        compute_barrett,
    };
    use crate::ps::PostScriptFunction;

    fn assert_bit_identical(f: &PostScriptFunction, inputs: &[f64], budget: &Budget) -> Vec<f64> {
        let n = f.num_outputs();
        let mut out_comp = vec![0.0; n];
        let mut out_ref = vec![0.0; n];
        f.eval(inputs, &mut out_comp, budget).unwrap();
        f.eval_reference(inputs, &mut out_ref, budget).unwrap();
        for j in 0..n {
            assert_eq!(
                out_comp[j].to_bits(),
                out_ref[j].to_bits(),
                "bit mismatch at output {j} for inputs {inputs:?}: compiled={} ({:#x}) vs ref={} ({:#x})",
                out_comp[j],
                out_comp[j].to_bits(),
                out_ref[j],
                out_ref[j].to_bits()
            );
        }
        out_comp
    }

    fn assert_batch_bit_identical(f: &PostScriptFunction, points: &[[f64; 2]], budget: &Budget) {
        let n_out = f.num_outputs();
        let mut batch_out = vec![[0.0; 4]; points.len()];
        f.eval_batch(points, &mut batch_out, n_out, budget).unwrap();
        let mut ref_out = vec![0.0; n_out];
        for (idx, pt) in points.iter().enumerate() {
            f.eval_reference(pt, &mut ref_out, budget).unwrap();
            for j in 0..n_out {
                assert_eq!(
                    batch_out[idx][j].to_bits(),
                    ref_out[j].to_bits(),
                    "batch bit mismatch at pt[{idx}]={pt:?} out[{j}]: batch={} ({:#x}) vs ref={} ({:#x})",
                    batch_out[idx][j],
                    batch_out[idx][j].to_bits(),
                    ref_out[j],
                    ref_out[j].to_bits()
                );
            }
        }
    }

    #[test]
    fn barrett_reduction_exact_for_all_i32_boundaries() {
        let moduli: &[u64] = &[
            2,
            3,
            4,
            5,
            7,
            16,
            251,
            4093,
            32749,
            46337,
            65521,
            65536,
            1_000_000_007,
            (i32::MAX as u64) - 1,
            i32::MAX as u64,
        ];
        let mut xs: Vec<i64> = vec![
            i64::from(i32::MIN),
            i64::from(i32::MIN) + 1,
            -1_000_000_007,
            -65536,
            -65521,
            -32749,
            -2,
            -1,
            0,
            1,
            2,
            32748,
            32749,
            32750,
            65520,
            65521,
            65522,
            1_000_000_006,
            1_000_000_007,
            i64::from(i32::MAX) - 1,
            i64::from(i32::MAX),
        ];
        // Deterministic pseudo-random samples across full i32 range
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        for _ in 0..2000 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            xs.push(i64::from((s >> 32) as i32));
        }

        for &p in moduli {
            let (magic, shift) = compute_barrett(p);
            let magic32 = if p.is_power_of_two() {
                0u32
            } else {
                magic as u32
            };
            for &x in &xs {
                let expected = x % (p as i64);
                let got_signed = barrett_rem_signed(x, p, magic, shift);
                assert_eq!(
                    got_signed, expected,
                    "signed Barrett mismatch for x={x}, p={p}"
                );
                let got_signed32 = barrett_rem_signed_i32(x as i32, p as u32, magic32, shift);
                assert_eq!(
                    i64::from(got_signed32),
                    expected,
                    "signed32 Barrett mismatch for x={x}, p={p}"
                );
                if x >= 0 {
                    let got_pos = barrett_rem_pos(x as u64, p, magic, shift) as i64;
                    assert_eq!(got_pos, expected, "pos Barrett mismatch for x={x}, p={p}");
                    if !p.is_power_of_two() {
                        let got_pos32 =
                            barrett_rem_pos_u32(x as u32, p as u32, magic32, shift) as i64;
                        assert_eq!(
                            got_pos32, expected,
                            "pos32 Barrett mismatch for x={x}, p={p}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bit_identical_standard_ops_and_signed_zero() {
        let budget = Budget::default();

        // Rich mix of arithmetic, trig, bitwise, ifelse, constant roll/index/copy, and signed zero.
        let code = b"{
            2 copy dup mul exch dup mul add sqrt
            2 index 2 index atan
            3 index sin 3 index cos add
            4 index cvi 7 and 3 bitshift -2 bitshift 15 xor 3 not and
            5 index 5 index sub neg
            6 index 0.0 eq { 0.0 7 index sub } { 6 index -1.0 sub } ifelse
            7 index 7 index gt not { 1.0 } { 0.0 } ifelse
            9 2 roll pop pop
        }";
        let f = PostScriptFunction::parse(
            vec![(-100.0, 100.0), (-100.0, 100.0)],
            vec![(-1000.0, 1000.0); 7],
            code,
        )
        .unwrap();
        assert!(f.compile_stats().is_compiled);

        // [0.0, 0.0] hits atan(0, 0) -> both compiled and reference return Err cleanly!
        let mut out_err = [0.0; 7];
        assert!(f.eval(&[0.0, 0.0], &mut out_err, &budget).is_err());
        assert!(
            f.eval_reference(&[0.0, 0.0], &mut out_err, &budget)
                .is_err()
        );

        let samples: &[[f64; 2]] = &[
            [0.0, 1.0],
            [1.0, 1.0],
            [-0.0, 0.5],
            [3.0, 4.0],
            [-6.5, 2.25],
            [90.0, -45.0],
            [-17.3, -17.3],
            [42.9, 13.1],
            [0.001, -99.9],
        ];
        for pt in samples {
            assert_bit_identical(&f, pt, &budget);
        }

        // Exact signed-zero test on `a b sub neg` when `a == b`!
        let f_neg_sub = PostScriptFunction::parse(
            vec![(-10.0, 10.0), (-10.0, 10.0)],
            vec![(-20.0, 20.0)],
            b"{ sub neg }",
        )
        .unwrap();
        assert!(f_neg_sub.compile_stats().is_compiled);
        let out_eq = assert_bit_identical(&f_neg_sub, &[5.0, 5.0], &budget);
        assert_eq!(out_eq[0].to_bits(), (-0.0_f64).to_bits());
        assert_bit_identical(&f_neg_sub, &[3.0, 7.0], &budget);
        assert_bit_identical(&f_neg_sub, &[0.0, 0.0], &budget);
    }

    #[test]
    fn dynamic_stack_and_unbalanced_if_fallback_exact() {
        let budget = Budget::default();

        // Dynamic `index` argument (computed from input -> cannot be lowered to fixed registers).
        let f_dyn = PostScriptFunction::parse(
            vec![(0.0, 2.0)],
            vec![(0.0, 100.0)],
            b"{ 10 20 30 3 index cvi index 4 1 roll pop pop pop }",
        )
        .unwrap();
        assert!(!f_dyn.compile_stats().is_compiled);
        assert_bit_identical(&f_dyn, &[0.0], &budget);
        assert_bit_identical(&f_dyn, &[1.0], &budget);
        assert_bit_identical(&f_dyn, &[2.0], &budget);

        // Unbalanced `if` (pushes extra value only on true branch).
        let f_unbal = PostScriptFunction::parse(
            vec![(0.0, 1.0)],
            vec![(0.0, 10.0)],
            b"{ dup 0.5 gt { 9.0 } if }",
        )
        .unwrap();
        assert!(!f_unbal.compile_stats().is_compiled);
        assert_bit_identical(&f_unbal, &[0.2], &budget);
        assert_bit_identical(&f_unbal, &[0.8], &budget);

        // Dynamic `i32` overflow promotion at runtime triggers clean Bailout -> exact reference result!
        let f_ovf = PostScriptFunction::parse(
            vec![(0.0, 10.0)],
            vec![(0.0, 3e9)],
            b"{ cvi 2147483645 add }",
        )
        .unwrap();
        assert!(f_ovf.compile_stats().is_compiled);
        assert_bit_identical(&f_ovf, &[1.0], &budget); // no overflow -> compiled Int path
        assert_bit_identical(&f_ovf, &[5.0], &budget); // overflows i32 -> Bailout -> exact 2147483650.0
    }

    /// Generates an unrolled `iters`-step Mandelbrot escape-time Type 4 PostScript function using
    /// equivalent expressions (`gt not`, `sub neg`, `-1.0 sub`) and an optional interior trap.
    fn build_escape_time_ps(iters: usize, with_interior_trap: bool) -> String {
        // Stack layout throughout loop: [cx, cy, zr, zi, iter] (or [cx, cy, zr, zi, trap, iter])
        let mut s = String::with_capacity(iters * 140 + 256);
        if !with_interior_trap {
            s.push_str("{ 0.0 0.0 0.0 ");
            // Stack: [cx, cy, zr, zi, iter]  (indices: 4=cx, 3=cy, 2=zr, 1=zi, 0=iter)
            let step = concat!(
                "2 index dup mul 2 index dup mul add 4.0 gt not { ",
                // zr_new = -(zi^2 - zr^2) + cx
                // zi_new = 2 * zr * zi + cy
                // iter_new = iter - (-1.0)
                "2 index dup mul 2 index dup mul exch sub neg 5 index add ",
                "3 index 3 index mul 2.0 mul 5 index add ",
                "2 index -1.0 sub ",
                "6 3 roll pop pop pop ",
                "} if "
            );
            for _ in 0..iters {
                s.push_str(step);
            }
            // Output: [iter / iters, zr, zi] clamped to range
            s.push_str(&format!("{iters}.0 div 5 1 roll pop pop pop pop }}"));
        } else {
            // Stack: [cx, cy, zr, zi, min_dist, iter]
            // Indices: 5=cx, 4=cy, 3=zr, 2=zi, 1=min_dist, 0=iter
            // Includes an inner trap check updating `min_dist` whenever `|z - (-0.31, 0.04)|^2 < min_dist`,
            // ensuring traps reached AFTER iteration 400 are NEVER missed!
            s.push_str("{ 0.0 0.0 100.0 0.0 ");
            let step = concat!(
                "3 index dup mul 3 index dup mul add 4.0 gt not { ",
                // Compute zr_new, zi_new
                "3 index dup mul 3 index dup mul exch sub neg 6 index add ", // zr_n (top)
                "4 index 4 index mul 2.0 mul 6 index add ",                  // zi_n (top)
                // Compute dist2 = (zr_n + 0.31)^2 + (zi_n - 0.04)^2
                "1 index 0.31 add dup mul 1 index 0.04 sub dup mul add ", // dist2 (top)
                // min_dist_new = if dist2 < min_dist { dist2 } else { min_dist }
                "dup 5 index lt { } { pop 3 index } ifelse ", // min_d_n (top)
                // iter_new = iter - (-1.0)
                "3 index -1.0 sub ", // iter_n (top)
                // Stack now has: [cx, cy, zr, zi, min_d, iter, zr_n, zi_n, min_d_n, iter_n]
                "8 4 roll pop pop pop pop ",
                "} if "
            );
            for _ in 0..iters {
                s.push_str(step);
            }
            // Output: [iter / iters, min_dist]
            s.push_str(&format!("{iters}.0 div exch 6 2 roll pop pop pop pop }}"));
        }
        s
    }

    #[test]
    fn escape_time_10k_unrolled_brent_and_traps_bit_identical() {
        let budget = Budget {
            max_ps_ops: 20_000_000,
            ..Budget::default()
        };

        // Part A: 10,000-iteration algebraically rewritten escape-time loop
        let code = build_escape_time_ps(10_000, false);
        let t_parse = Instant::now();
        let f = PostScriptFunction::parse(
            vec![(-2.5, 2.5), (-2.5, 2.5)],
            vec![(0.0, 1.0)],
            code.as_bytes(),
        )
        .unwrap();
        let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

        let t_comp = Instant::now();
        let stats = f.compile_stats();
        let comp_ms = t_comp.elapsed().as_secs_f64() * 1000.0;

        assert!(stats.is_compiled);
        assert_eq!(
            stats.num_repeat_loops, 1,
            "10k loop must fold into 1 RepeatLoop"
        );
        assert!(
            stats.num_linear_counters >= 1,
            "Pass 3 must identify the `-1.0 sub` iter counter"
        );
        assert!(
            stats.num_regs <= 64,
            "compacted regs should fit inline on stack"
        );

        let points: Vec<[f64; 2]> = vec![
            [0.5, 0.5],      // fast escape
            [-2.0, 1.5],     // immediate escape
            [0.3, -0.6],     // medium escape
            [-0.75, 0.01],   // slow boundary escape (~314 iters)
            [-0.745, 0.113], // deep boundary escape
            [0.0, 0.0],      // fixed point (0, 0)
            [-1.0, 0.0],     // exact period-2 cycle
            [-0.5, 0.0],     // attracting fixed point
            [-0.1, 0.1],     // attracting fixed point inside cardioid
            [0.2, 0.1],      // attracting fixed point inside cardioid
            [-0.123, 0.745], // period-3 bulb interior
            [-1.25, 0.0],    // period-2 interior
            [-0.75, 0.0],    // slow parabolic convergence (boundary!)
            [0.25, 0.0],     // parabolic cusp (very slow convergence)
            [-1.755, 0.0],   // period-3 island
            [0.35, 0.35],    // medium escape
        ];

        for pt in &points {
            assert_bit_identical(&f, pt, &budget);
        }
        assert_batch_bit_identical(&f, &points, &budget);

        // Quick timing sanity check (runs in debug or release without failing).
        let t_eval = Instant::now();
        let mut batch_out = vec![[0.0; 4]; points.len()];
        f.eval_batch(&points, &mut batch_out, 1, &budget).unwrap();
        let comp_eval_us = t_eval.elapsed().as_secs_f64() * 1e6;

        let t_ref = Instant::now();
        let mut ref_out = [0.0; 1];
        for pt in &points {
            f.eval_reference(pt, &mut ref_out, &budget).unwrap();
        }
        let ref_eval_us = t_ref.elapsed().as_secs_f64() * 1e6;

        eprintln!(
            "[10k escape-time] parse={parse_ms:.1}ms compile={comp_ms:.1}ms | 16 pts: compiled={comp_eval_us:.1}us vs ref={ref_eval_us:.1}us ({:.1}x) | stats={stats:?}",
            ref_eval_us / comp_eval_us.max(1e-3)
        );

        // Part B: 2,000-iteration escape-time loop with an interior trap that updates AFTER iter 400!
        // Specifically, c = (-0.75, 0.002) slowly spirals past iter 400 and changes min_dist late!
        let trap_code = build_escape_time_ps(2_000, true);
        let f_trap = PostScriptFunction::parse(
            vec![(-2.5, 2.5), (-2.5, 2.5)],
            vec![(0.0, 1.0), (0.0, 100.0)],
            trap_code.as_bytes(),
        )
        .unwrap();
        let trap_stats = f_trap.compile_stats();
        assert!(trap_stats.is_compiled);
        assert_eq!(trap_stats.num_repeat_loops, 1);
        assert_eq!(
            trap_stats.num_linear_counters, 1,
            "only iter is linear; min_dist must remain in Brent state"
        );

        let trap_pts: Vec<[f64; 2]> = vec![
            [-0.75, 0.002], // stays alive > 1,500 iters, continuously updating min_dist past iter 400!
            [-0.75, 0.004], // escapes around iter 780, updating min_dist past iter 400!
            [0.25, 0.0],    // slow parabolic approach toward 0.5
            [-0.31, 0.04],  // hits right near trap center
            [-1.0, 0.0],    // exact period-2 cycle
            [0.0, 0.0],     // fixed point
            [0.5, 0.5],     // quick escape
            [-0.123, 0.745], // period-3 bulb
        ];
        for pt in &trap_pts {
            assert_bit_identical(&f_trap, pt, &budget);
        }
        assert_batch_bit_identical(&f_trap, &trap_pts, &budget);
    }

    /// Generates a 100,000-round mixed Feistel chain:
    /// - 50,000 modular rounds: `(x, y) -> (y, (x + y*y + k_i) mod 32749)`
    /// - 50,000 binary rounds: `(x, y) -> (y, (((y << 3) ^ (y >> 2)) <add|xor> x <add|xor> k_i) <and|mod> m_i)`
    fn build_100k_feistel_ps(mod_rounds: usize, bin_rounds: usize) -> String {
        let mut s = String::with_capacity((mod_rounds + bin_rounds) * 60 + 256);
        // Inputs x, y in [0, 32748] -> cvi 32749 mod each
        s.push_str("{ cvi 32749 mod exch cvi 32749 mod exch ");

        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u32 = || -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        // 50k modular Feistel rounds
        for _ in 0..mod_rounds {
            let k = next_u32() % 32749;
            s.push_str("dup dup mul 3 -1 roll add ");
            s.push_str(&k.to_string());
            s.push_str(" add 32749 mod ");
        }

        // 50k mixed binary (`add`/`xor` + `and`/`mod`) Feistel rounds
        for i in 0..bin_rounds {
            let k = next_u32() & 0xFFFF;
            let op1 = if (i ^ (k as usize)) & 1 == 0 {
                "add"
            } else {
                "xor"
            };
            let op2 = if ((i >> 1) ^ (k as usize)) & 1 == 0 {
                "xor"
            } else {
                "add"
            };
            let (m, op3) = if i % 3 == 0 {
                (65521u32, "mod")
            } else if i % 3 == 1 {
                (65535u32, "and")
            } else {
                (32749u32, "mod")
            };
            s.push_str("dup dup 3 bitshift exch -2 bitshift xor 3 -1 roll ");
            s.push_str(op1);
            s.push(' ');
            s.push_str(&k.to_string());
            s.push(' ');
            s.push_str(op2);
            s.push(' ');
            s.push_str(&m.to_string());
            s.push(' ');
            s.push_str(op3);
            s.push(' ');
        }

        // Normalize outputs to [0, 1]
        s.push_str("65535.0 div exch 65535.0 div exch }");
        s
    }

    #[test]
    fn feistel_100k_rounds_fast_int_kernel_and_batch8_bit_identical() {
        let budget = Budget {
            max_ps_ops: 20_000_000,
            ..Budget::default()
        };

        let code = build_100k_feistel_ps(50_000, 50_000);
        let t_parse = Instant::now();
        let f = PostScriptFunction::parse(
            vec![(0.0, 32748.0), (0.0, 32748.0)],
            vec![(0.0, 1.0), (0.0, 1.0)],
            code.as_bytes(),
        )
        .unwrap();
        let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

        let t_comp = Instant::now();
        let stats = f.compile_stats();
        let comp_ms = t_comp.elapsed().as_secs_f64() * 1000.0;

        assert!(stats.is_compiled);
        assert_eq!(
            stats.num_param_loops, 2,
            "100k mixed Feistel must fold into 2 ParamLoops, got {stats:?}"
        );
        assert_eq!(
            stats.num_fast_int_kernels, 2,
            "Pass 4 must specialize BOTH ParamLoops into exact FastIntKernels, got {stats:?}"
        );
        assert!(stats.num_regs <= 64);

        let points: Vec<[f64; 2]> = (0..16)
            .map(|i| [(i * 1973 + 17) as f64, (i * 1511 + 29) as f64])
            .collect();

        // Verify bit-for-bit equality against reference stack interpreter on sample inputs!
        for pt in &points[..4] {
            assert_bit_identical(&f, pt, &budget);
        }

        // Verify 8-wide batch matches scalar compiled on all 16 points AND matches ref on first 4!
        let mut batch_out = vec![[0.0; 4]; points.len()];
        let t_batch = Instant::now();
        f.eval_batch(&points, &mut batch_out, 2, &budget).unwrap();
        let batch_ms = t_batch.elapsed().as_secs_f64() * 1000.0;

        let mut scalar_out = [0.0; 2];
        let t_scalar = Instant::now();
        for (idx, pt) in points.iter().enumerate() {
            f.eval(pt, &mut scalar_out, &budget).unwrap();
            assert_eq!(batch_out[idx][0].to_bits(), scalar_out[0].to_bits());
            assert_eq!(batch_out[idx][1].to_bits(), scalar_out[1].to_bits());
        }
        let scalar_ms = t_scalar.elapsed().as_secs_f64() * 1000.0;

        let mut ref_out = [0.0; 2];
        let t_ref = Instant::now();
        f.eval_reference(&points[0], &mut ref_out, &budget).unwrap();
        let ref_1pt_ms = t_ref.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(batch_out[0][0].to_bits(), ref_out[0].to_bits());
        assert_eq!(batch_out[0][1].to_bits(), ref_out[1].to_bits());

        eprintln!(
            "[100k Feistel] parse={parse_ms:.1}ms compile={comp_ms:.1}ms | 16 pts: batch8={batch_ms:.2}ms scalar={scalar_ms:.2}ms | 1 pt ref={ref_1pt_ms:.2}ms ({:.1}x vs batch8/pt) | stats={stats:?}",
            ref_1pt_ms / (batch_ms / 16.0).max(1e-6)
        );
    }

    #[test]
    fn parent_stack_peak_before_ifelse_is_charged() {
        let f = PostScriptFunction::parse(
            vec![(-1., 1.)],
            vec![(0., 1.)],
            b"{ 0 gt 1 2 pop pop { 1 } { 0 } ifelse }",
        )
        .unwrap();
        let budget = Budget {
            max_ps_stack: 2,
            ..Budget::default()
        };
        assert!(f.compile_stats().is_compiled);
        for x in [-1., 1.] {
            assert!(matches!(
                f.eval(&[x], &mut [0.], &budget),
                Err(NovaError::LimitExceeded(_))
            ));
        }
    }

    #[test]
    fn hostile_inputs_and_budget_enforcement() {
        let mut out = [0.0];
        let default_budget = Budget::default();

        // Division by zero, cvi overflow, sqrt(-1), ln(0), atan(0, 0)
        for bad in [
            "{ 0.0 div }",
            "{ cvi 0 idiv }",
            "{ cvi 0 mod }",
            "{ 1e20 mul cvi }",
            "{ -1.0 mul sqrt }",
            "{ 0.0 mul ln }",
            "{ 0.0 mul log }",
            "{ 0.0 mul dup atan }",
        ] {
            let f = PostScriptFunction::parse(vec![(0.0, 10.0)], vec![(-1e9, 1e9)], bad.as_bytes())
                .unwrap();
            assert!(f.compile_stats().is_compiled);
            assert!(
                f.eval(&[1.0], &mut out, &default_budget).is_err(),
                "expected error for {bad}"
            );
        }

        // Stack overflow in compiled function returns LimitExceeded cleanly
        let f_so = PostScriptFunction::parse(
            vec![(0.0, 1.0)],
            vec![(0.0, 10.0)],
            b"{ dup dup dup dup dup dup dup dup dup }",
        )
        .unwrap();
        let tiny_stack = Budget {
            max_ps_stack: 4,
            ..Budget::default()
        };
        assert!(matches!(
            f_so.eval(&[0.5], &mut out, &tiny_stack),
            Err(NovaError::LimitExceeded(_))
        ));

        // Huge unrolled program hitting `budget.max_ps_ops` cleanly (both ParamLoop & RepeatLoop)
        let f_param = PostScriptFunction::parse(
            vec![(0.0, 100.0), (0.0, 100.0)],
            vec![(0.0, 1.0), (0.0, 1.0)],
            build_100k_feistel_ps(500, 0).as_bytes(),
        )
        .unwrap();
        let tight_ops = Budget {
            max_ps_ops: 2_000,
            ..Budget::default()
        };
        let mut out2 = [0.0; 2];
        assert!(matches!(
            f_param.eval(&[1.0, 2.0], &mut out2, &tight_ops),
            Err(NovaError::LimitExceeded(_))
        ));

        let f_rep = PostScriptFunction::parse(
            vec![(-2.0, 2.0), (-2.0, 2.0)],
            vec![(0.0, 1.0)],
            build_escape_time_ps(500, false).as_bytes(),
        )
        .unwrap();
        assert!(matches!(
            f_rep.eval(&[0.0, 0.0], &mut out, &tight_ops),
            Err(NovaError::LimitExceeded(_))
        ));

        // Poisoned lane inside `eval_batch` returns Err cleanly
        let f_div = PostScriptFunction::parse(
            vec![(-10.0, 10.0), (-10.0, 10.0)],
            vec![(-100.0, 100.0)],
            b"{ div }",
        )
        .unwrap();
        let mut pts = [[1.0, 2.0]; 8];
        pts[5] = [1.0, 0.0]; // div by zero on lane 5!
        let mut batch_out = [[0.0; 4]; 8];
        assert!(
            f_div
                .eval_batch(&pts, &mut batch_out, 1, &default_budget)
                .is_err()
        );

        // NaN lane inside `eval_batch` returns Err cleanly
        pts[5] = [f64::NAN, 2.0];
        assert!(
            f_div
                .eval_batch(&pts, &mut batch_out, 1, &default_budget)
                .is_err()
        );
    }

    #[test]
    fn fast_degree_trig_within_2_ulp_and_cardinal_exact() {
        use crate::ps::{ps_cos, ps_cos_x8, ps_sin, ps_sin_x8};

        // Cardinal angles must be bit-exact (including +0.0 sign!)
        for &(deg, es, ec) in &[
            (0.0f64, 0.0f64, 1.0f64),
            (-0.0, 0.0, 1.0),
            (90.0, 1.0, 0.0),
            (180.0, 0.0, -1.0),
            (270.0, -1.0, 0.0),
            (360.0, 0.0, 1.0),
            (-90.0, -1.0, 0.0),
            (-180.0, 0.0, -1.0),
            (-270.0, 1.0, 0.0),
            (-360.0, 0.0, 1.0),
            (720.0, 0.0, 1.0),
            (-810.0, -1.0, 0.0),
        ] {
            assert_eq!(ps_sin(deg).to_bits(), es.to_bits(), "sin({deg})");
            assert_eq!(ps_cos(deg).to_bits(), ec.to_bits(), "cos({deg})");
        }

        // Verify scalar vs x8 bit equality and reduced-angle accuracy across 20,000 angles.
        let mut s: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_f64 = || -> f64 {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (s >> 11) as f64 / ((1u64 << 53) as f64);
            (u - 0.5) * 200_000.0
        };
        let check_ulps = |actual: f64, expected: f64| {
            if actual != expected {
                assert_eq!(actual.is_sign_negative(), expected.is_sign_negative());
                assert!(
                    actual.to_bits().abs_diff(expected.to_bits()) <= 2,
                    "{actual} differs from {expected} by more than two ULP"
                );
            }
        };
        for _ in 0..2500 {
            let degs: [f64; 8] = std::array::from_fn(|_| next_f64());
            let sx = ps_sin_x8(degs);
            let cx = ps_cos_x8(degs);
            for l in 0..8 {
                assert_eq!(sx[l].to_bits(), ps_sin(degs[l]).to_bits());
                assert_eq!(cx[l].to_bits(), ps_cos(degs[l]).to_bits());
                assert!(sx[l] >= -1.0 && sx[l] <= 1.0);
                assert!(cx[l] >= -1.0 && cx[l] <= 1.0);
                // Compare against libm on reduced [-45, 45] degree angle
                let k = (degs[l] / 90.0).round();
                let d = degs[l] - k * 90.0;
                let r = d * (std::f64::consts::PI / 180.0);
                let q = (k as i64) & 3;
                let ref_s = match q {
                    0 => r.sin(),
                    1 => r.cos(),
                    2 => -r.sin(),
                    _ => -r.cos(),
                };
                let ref_c = match q {
                    0 => r.cos(),
                    1 => -r.sin(),
                    2 => -r.cos(),
                    _ => r.sin(),
                };
                check_ulps(sx[l], ref_s);
                check_ulps(cx[l], ref_c);
            }
        }
    }

    /// Builds a two-phase trigonometric trap Type 4 PostScript function:
    /// - `phase1` iterations of escape-time iteration WITHOUT trig trap
    /// - `phase2` iterations of escape-time iteration WITH `sin(a*zr + b) * sin(c*zi + d) > 0.85` trap!
    fn build_two_phase_trig_trap_ps(phase1: usize, phase2: usize) -> String {
        // Stack: [cx, cy, zr, zi, trap_hit, iter]
        // Indices: 5=cx, 4=cy, 3=zr, 2=zi, 1=trap_hit (0.0 or 1.0), 0=iter
        let mut s = String::with_capacity((phase1 + phase2) * 200 + 256);
        s.push_str("{ 0.0 0.0 0.0 0.0 ");
        let step1 = concat!(
            "3 index dup mul 3 index dup mul add 4.0 gt not { ",
            "3 index dup mul 3 index dup mul exch sub neg 6 index add ",
            "4 index 4 index mul 2.0 mul 6 index add ",
            "3 index ",
            "3 index -1.0 sub ",
            "8 4 roll pop pop pop pop ",
            "} if "
        );
        for _ in 0..phase1 {
            s.push_str(step1);
        }
        let step2 = concat!(
            "3 index dup mul 3 index dup mul add 4.0 gt not 2 index 0.5 lt and { ",
            "3 index dup mul 3 index dup mul exch sub neg 6 index add ", // zr_n (top)
            "4 index 4 index mul 2.0 mul 6 index add ",                  // zi_n (top)
            // trap_hit_n = if sin(zr_n * 37.0 + 11.0) * sin(zi_n * 41.0 + 19.0) > 0.85 { 1.0 } else { trap_hit }
            "1 index 37.0 mul 11.0 add sin 1 index 41.0 mul 19.0 add sin mul 0.85 gt ",
            "{ 1.0 } { 3 index } ifelse ", // trap_hit_n (top)
            "3 index -1.0 sub ",           // iter_n (top)
            "8 4 roll pop pop pop pop ",
            "} if "
        );
        for _ in 0..phase2 {
            s.push_str(step2);
        }
        let total = phase1 + phase2;
        s.push_str(&format!("{total}.0 div exch 6 2 roll pop pop pop pop }}"));
        s
    }

    #[test]
    fn two_phase_trig_trap_bit_identical() {
        let budget = Budget {
            max_ps_ops: 50_000_000,
            ..Budget::default()
        };
        let code = build_two_phase_trig_trap_ps(387, 9_613);
        let f = PostScriptFunction::parse(
            vec![(-2.5, 2.5), (-2.5, 2.5)],
            vec![(0.0, 1.0), (0.0, 1.0)],
            code.as_bytes(),
        )
        .unwrap();
        let stats = f.compile_stats();
        assert!(stats.is_compiled);
        assert_eq!(
            stats.num_repeat_loops, 2,
            "two-phase escape + trig-trap must fold into 2 RepeatLoops, got {stats:?}"
        );

        // Verify both RepeatLoops built FlatRepeatKernel with GuardExit, and Phase 2 fused TrigMulCmp!
        if let super::CompiledProgram::Compiled(ref cf) = *f.get_compiled_for_test() {
            let mut flat_count = 0;
            let mut trig_cmp_count = 0;
            for stmt in &cf.body {
                if let super::Stmt::RepeatLoop(lp) = stmt
                    && let Some(ref fk) = lp.flat_kernel
                {
                    flat_count += 1;
                    assert!(fk.guard_exit.is_some(), "expected GuardExit on RepeatLoop");
                    trig_cmp_count += fk
                        .ops
                        .iter()
                        .filter(|op| matches!(op, crate::flat_repeat::FlatOp::TrigMulCmp { .. }))
                        .count();
                }
            }
            assert_eq!(
                flat_count, 2,
                "both RepeatLoops must compile to FlatRepeatKernel"
            );
            assert_eq!(
                trig_cmp_count, 1,
                "Phase 2 must fuse sin*sin > 0.85 into TrigMulCmp"
            );
        }

        let points: Vec<[f64; 2]> = vec![
            [0.5, 0.5],      // fast escape in phase 1
            [-0.75, 0.002],  // survives phase 1 -> enters phase 2 trig trap!
            [-0.75, 0.004],  // enters phase 2
            [-0.1, 0.1],     // cardioid interior (hits phase 2 trap or cycle!)
            [0.0, 0.0],      // fixed point (0, 0)
            [-1.0, 0.0],     // period-2 cycle
            [-0.123, 0.745], // period-3 bulb
            [-0.745, 0.113], // boundary
            [0.25, 0.0],     // slow parabolic cusp
            [-0.5, 0.5],     // cardioid edge
            [-0.2, -0.65],   // interior near bulb
            [0.28, 0.01],    // elephant valley
            [-1.25, 0.02],   // period-2 edge
            [-0.748, 0.1],   // deep spiral
            [-1.755, 0.0],   // period-3 island
            [0.35, 0.35],    // medium escape
        ];
        for pt in &points {
            assert_bit_identical(&f, pt, &budget);
        }
        assert_batch_bit_identical(&f, &points, &budget);
    }

    #[test]
    fn feistel_plans_and_general_fast_int_bit_identical() {
        let budget = Budget {
            max_ps_ops: 20_000_000,
            ..Budget::default()
        };

        // Verify both 50k ParamLoops in `build_100k_feistel_ps` hit specialized `FastIntPlan`!
        let code = build_100k_feistel_ps(50_000, 50_000);
        let f = PostScriptFunction::parse(
            vec![(0.0, 32748.0), (0.0, 32748.0)],
            vec![(0.0, 1.0), (0.0, 1.0)],
            code.as_bytes(),
        )
        .unwrap();
        if let super::CompiledProgram::Compiled(ref cf) = *f.get_compiled_for_test() {
            let mut plan_count = 0;
            for stmt in &cf.body {
                if let super::Stmt::ParamLoop(lp) = stmt
                    && let Some(ref k) = lp.fast_int_kernel
                    && k.plan.is_some()
                {
                    plan_count += 1;
                }
            }
            assert_eq!(
                plan_count, 2,
                "both 50k Feistel ParamLoops must compile to FastIntPlan"
            );
        }

        // General polynomial `(a + c2*b*b + c1*b + k) mod 4093`
        let mut poly_code = String::from("{ cvi 4093 mod exch cvi 4093 mod exch ");
        for i in 0..200 {
            let c2 = (i % 7) + 1;
            let c1 = (i * 13 + 5) % 97;
            let k = (i * 31 + 17) % 4093;
            poly_code.push_str(&format!(
                "dup dup mul {c2} mul 1 index {c1} mul add 3 -1 roll add {k} add 4093 mod "
            ));
        }
        poly_code.push_str("4093.0 div exch 4093.0 div exch }");
        let f_poly = PostScriptFunction::parse(
            vec![(0.0, 4092.0), (0.0, 4092.0)],
            vec![(0.0, 1.0), (0.0, 1.0)],
            poly_code.as_bytes(),
        )
        .unwrap();
        let pts: Vec<[f64; 2]> = (0..136)
            .map(|i| [(i * 211 + 7) as f64, (i * 197 + 13) as f64])
            .collect();
        for pt in &pts[..4] {
            assert_bit_identical(&f_poly, pt, &budget);
        }
        assert_batch_bit_identical(&f_poly, &pts, &budget);

        // Verify 64-wide batch matches scalar bit-for-bit on the 100k Feistel function too!
        let pts_100k: Vec<[f64; 2]> = (0..72)
            .map(|i| [(i * 431 + 17) as f64, (i * 389 + 29) as f64])
            .collect();
        let mut batch64_out = vec![[0.0; 4]; pts_100k.len()];
        f.eval_batch(&pts_100k, &mut batch64_out, 2, &budget)
            .unwrap();
        let mut scalar_out = [0.0; 2];
        for (i, pt) in pts_100k.iter().enumerate() {
            f.eval(pt, &mut scalar_out, &budget).unwrap();
            assert_eq!(batch64_out[i][0].to_bits(), scalar_out[0].to_bits());
            assert_eq!(batch64_out[i][1].to_bits(), scalar_out[1].to_bits());
        }
    }

    #[test]
    #[ignore]
    fn bench_1m_pixels_three_workloads() {
        use std::sync::Arc;
        use std::thread;

        let budget = Budget {
            max_ps_ops: 50_000_000,
            ..Budget::default()
        };
        let n_threads = 8usize;
        let total_pixels = 1_000_000usize;
        let per_thread = (total_pixels / n_threads) & !7;

        // 1. 100k mixed Feistel (50k mod + 50k binary)
        let f_mixed_feistel_100k = Arc::new(
            PostScriptFunction::parse(
                vec![(0.0, 32748.0), (0.0, 32748.0)],
                vec![(0.0, 1.0), (0.0, 1.0)],
                build_100k_feistel_ps(50_000, 50_000).as_bytes(),
            )
            .unwrap(),
        );
        let _ = f_mixed_feistel_100k.compile_stats();
        let t0 = Instant::now();
        let handles: Vec<_> = (0..n_threads)
            .map(|tid| {
                let f = Arc::clone(&f_mixed_feistel_100k);
                thread::spawn(move || {
                    let mut pts = [[0.0f64; 2]; 1024];
                    let mut out = [[0.0f64; 4]; 1024];
                    let mut acc = 0.0f64;
                    let mut done = 0;
                    while done < per_thread {
                        let chunk = (per_thread - done).min(1024);
                        for (i, pt) in pts.iter_mut().enumerate().take(chunk) {
                            let idx = tid * per_thread + done + i;
                            *pt = [(idx % 1000) as f64 * 32.0, (idx / 1000) as f64 * 32.0];
                        }
                        f.eval_batch(&pts[..chunk], &mut out[..chunk], 2, &budget)
                            .unwrap();
                        acc += out[0][0] + out[chunk - 1][1];
                        done += chunk;
                    }
                    acc
                })
            })
            .collect();
        let checksum_e: f64 = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let dt_mixed_feistel_100k = t0.elapsed().as_secs_f64();
        eprintln!(
            "[BENCH 1M px / 8T] mixed_feistel_100k (100k Feistel): {dt_mixed_feistel_100k:.3} s (checksum={checksum_e:.3})"
        );

        // 2. 10k Mandelbrot escape-time on [-2.0, 1.0] x [-1.5, 1.5]
        let f_mandelbrot_escape_10k = Arc::new(
            PostScriptFunction::parse(
                vec![(-2.5, 2.5), (-2.5, 2.5)],
                vec![(0.0, 1.0)],
                build_escape_time_ps(10_000, false).as_bytes(),
            )
            .unwrap(),
        );
        let _ = f_mandelbrot_escape_10k.compile_stats();
        let t1 = Instant::now();
        let handles: Vec<_> = (0..n_threads)
            .map(|tid| {
                let f = Arc::clone(&f_mandelbrot_escape_10k);
                thread::spawn(move || {
                    let mut pts = [[0.0f64; 2]; 1024];
                    let mut out = [[0.0f64; 4]; 1024];
                    let mut acc = 0.0f64;
                    let mut done = 0;
                    while done < per_thread {
                        let chunk = (per_thread - done).min(1024);
                        for (i, pt) in pts.iter_mut().enumerate().take(chunk) {
                            let idx = tid * per_thread + done + i;
                            let px = (idx % 1000) as f64 / 999.0;
                            let py = (idx / 1000) as f64 / 999.0;
                            *pt = [-2.0 + px * 3.0, -1.5 + py * 3.0];
                        }
                        f.eval_batch(&pts[..chunk], &mut out[..chunk], 1, &budget)
                            .unwrap();
                        acc += out[0][0] + out[chunk - 1][0];
                        done += chunk;
                    }
                    acc
                })
            })
            .collect();
        let checksum_o: f64 = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let dt_mandelbrot_escape_10k = t1.elapsed().as_secs_f64();
        eprintln!(
            "[BENCH 1M px / 8T] mandelbrot_escape_10k (10k escape):  {dt_mandelbrot_escape_10k:.3} s (checksum={checksum_o:.3})"
        );

        // Partitioned loop regression with a trigonometric trap in the second phase.
        let f_two_phase_trig_trap = Arc::new(
            PostScriptFunction::parse(
                vec![(-2.5, 2.5), (-2.5, 2.5)],
                vec![(0.0, 1.0), (0.0, 1.0)],
                build_two_phase_trig_trap_ps(387, 9_613).as_bytes(),
            )
            .unwrap(),
        );
        let _ = f_two_phase_trig_trap.compile_stats();
        let t2 = Instant::now();
        let handles: Vec<_> = (0..n_threads)
            .map(|tid| {
                let f = Arc::clone(&f_two_phase_trig_trap);
                thread::spawn(move || {
                    let mut pts = [[0.0f64; 2]; 1024];
                    let mut out = [[0.0f64; 4]; 1024];
                    let mut acc = 0.0f64;
                    let mut done = 0;
                    while done < per_thread {
                        let chunk = (per_thread - done).min(1024);
                        for (i, pt) in pts.iter_mut().enumerate().take(chunk) {
                            let idx = tid * per_thread + done + i;
                            let px = (idx % 1000) as f64 / 999.0;
                            let py = (idx / 1000) as f64 / 999.0;
                            *pt = [-2.0 + px * 3.0, -1.5 + py * 3.0];
                        }
                        f.eval_batch(&pts[..chunk], &mut out[..chunk], 2, &budget)
                            .unwrap();
                        acc += out[0][0] + out[chunk - 1][1];
                        done += chunk;
                    }
                    acc
                })
            })
            .collect();
        let checksum_f: f64 = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let dt_two_phase_trig_trap = t2.elapsed().as_secs_f64();
        eprintln!(
            "[BENCH 1M px / 8T] two_phase_trig_trap (partitioned loop regression): {dt_two_phase_trig_trap:.3} s (checksum={checksum_f:.3})"
        );
    }

    #[test]
    fn algebraic_canonicalization_folds_heterogeneous_escape_loop() {
        let budget = Budget {
            max_ps_ops: 5_000_000,
            ..Budget::default()
        };
        let variants = [
            "2 copy dup mul exch dup mul add 4 lt { 2 copy abs mul 1.99 mul 3 -2 roll dup mul exch dup mul sub neg 4 index add exch 3 index add 3 2 roll -1 sub 3 1 roll } if ",
            "2 copy dup mul exch dup mul add 4 exch gt { 2 copy abs mul 1.99 exch mul 3 1 roll dup mul exch dup mul sub neg 4 index add exch 3 index add 3 2 roll 1 add 3 -2 roll } if ",
            "2 copy 1 copy mul exch dup mul add 4 lt { 2 copy abs mul +1.99 mul 3 -2 roll dup mul exch dup mul exch sub 4 index add exch 3 index add 3 -1 roll 1 exch add 3 1 roll } if ",
            "2 copy dup mul exch dup mul exch add 4 ge not { 2 copy abs mul 1.99 exch mul 3 -2 roll dup mul exch dup mul sub neg 4 index add exch 3 index exch add 3 2 roll 1 add 3 -2 roll } if ",
            "2 copy dup exch mul exch dup exch mul add 4 lt { 2 copy abs mul +1.99 mul 3 -2 roll dup mul exch dup exch mul sub neg 4 index exch add exch 3 index add 3 -1 roll 1 add 3 1 roll } if ",
        ];
        let mut code = String::from("{ 0 0 0 ");
        for i in 0..1_000 {
            code.push_str(variants[i % variants.len()]);
        }
        code.push_str("pop pop 3 1 roll pop pop 1000.0 div }");

        let f = PostScriptFunction::parse(
            vec![(-2.0, 1.0), (-1.5, 1.5)],
            vec![(0.0, 1.0)],
            code.as_bytes(),
        )
        .unwrap();
        let stats = f.compile_stats();
        assert!(stats.is_compiled);
        assert_eq!(
            stats.num_repeat_loops, 1,
            "all algebraically equivalent iterations must fold into 1 RepeatLoop: {stats:?}"
        );
        assert_eq!(stats.num_linear_counters, 1);

        if let super::CompiledProgram::Compiled(ref cf) = *f.get_compiled_for_test() {
            let mut has_esc2d = false;
            for stmt in &cf.body {
                if let super::Stmt::RepeatLoop(lp) = stmt
                    && let Some(ref fk) = lp.flat_kernel
                    && fk.escape2d_plan.is_some()
                {
                    has_esc2d = true;
                }
            }
            assert!(
                has_esc2d,
                "canonicalized escape loop must build Escape2DPlan"
            );
        }

        let pts: Vec<[f64; 2]> = vec![
            [-0.0, -0.0],
            [0.0, 0.0],
            [-0.0, 0.25],
            [0.5, 0.5],
            [-1.0, 0.0],
            [-0.75, 0.01],
            [-0.5, 0.2],
            [-1.5, 0.3],
            [0.25, 0.0],
            [-0.123, 0.745],
            [-1.9, -1.2],
            [0.4, -0.4],
            [-0.3, 0.6],
            [-0.8, 0.15],
            [0.1, -0.1],
            [-1.2, 0.05],
        ];
        for pt in &pts {
            assert_bit_identical(&f, pt, &budget);
        }
        assert_batch_bit_identical(&f, &pts, &budget);

        // Tight budget must fall back cleanly and match reference VM error!
        let tight = Budget {
            max_ps_ops: 200,
            ..Budget::default()
        };
        let mut o_comp = [0.0];
        let mut o_ref = [0.0];
        let r_comp = f.eval(&[0.0, 0.0], &mut o_comp, &tight);
        let r_ref = f.eval_reference(&[0.0, 0.0], &mut o_ref, &tight);
        assert!(matches!(r_comp, Err(NovaError::LimitExceeded(_))));
        assert!(matches!(r_ref, Err(NovaError::LimitExceeded(_))));
    }

    #[test]
    fn mixed_rounds_match_vm_at_modulus_and_batch_boundaries() {
        use std::fmt::Write;
        let budget = Budget::default();
        let points: Vec<_> = (0..137)
            .map(|i| {
                let a = [i32::MIN, -32768, -1, 0, 1, 32767, i32::MAX, i * 307][i as usize % 8];
                [f64::from(a), f64::from(!a)]
            })
            .collect();
        for p in [2, 3, 9, 127, 256, 4093, 4094, 4095, 4096, 4097, 8192] {
            // Mask signed inputs before the loop to keep all intermediates in i32.
            let mut code = String::from("{ cvi 32767 and exch cvi 32767 and exch ");
            for i in 0..97 {
                let factor = match i % 7 {
                    0 | 3 | 4 => "dup".to_owned(),
                    1 => "3".to_owned(),
                    _ => (1 + (i * 137) % (p - 1)).to_string(),
                };
                let k = (i * 239) % p;
                let op = if (p & (p - 1)) == 0 && i % 5 < 2 {
                    "xor"
                } else {
                    "add"
                };
                write!(code, "dup {factor} mul {k} add 3 2 roll {op} {p} mod ").unwrap();
            }
            code.push('}');
            let f = PostScriptFunction::parse(
                vec![(f64::from(i32::MIN), f64::from(i32::MAX)); 2],
                vec![(0., f64::from(p)); 2],
                code.as_bytes(),
            )
            .unwrap();
            assert_eq!(f.compile_stats().num_fast_int_kernels, 1, "p={p}");
            for len in [7, 8, 63, 65, 72, 137] {
                assert_batch_bit_identical(&f, &points[..len], &budget);
            }
        }
    }

    #[test]
    fn mixed_linear_and_quadratic_feistel_folds_to_segmented_plan() {
        let budget = Budget {
            max_ps_ops: 20_000_000,
            ..Budget::default()
        };
        let mut code = String::from("{ cvi 2 1 roll cvi exch ");
        let mut rng: u64 = 0xCAFE_BABE_1234_5678;
        let mut next = || -> u32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        // Phase 1: 1,000 mixed linear + quadratic rounds mod 3617 with varied shuffles
        for i in 0..1_000 {
            let c = (next() % 3616) + 1;
            let k = next() % 3617;
            match i % 6 {
                0 => code.push_str(&format!("dup {c} mul {k} exch add 3 2 roll add 3617 mod ")),
                1 => code.push_str(&format!("dup dup mul {k} add 3 -1 roll exch add 3617 mod ")),
                2 => code.push_str(&format!("dup 1 copy mul {k} add 3 -1 roll add 3617 mod ")),
                3 => code.push_str(&format!("dup {c} exch mul {k} add 3 2 roll add 3617 mod ")),
                4 => code.push_str(&format!(
                    "0 index dup mul {k} exch add 3 2 roll add 3617 mod "
                )),
                _ => code.push_str(&format!("dup {c} mul {k} add 3 -1 roll exch add 3617 mod ")),
            }
        }
        // Phase 2: 1,000 mixed linear + quadratic + {add, xor} + {4095 and, 4096 mod}
        for i in 0..1_000 {
            let c = (next() % 4095) + 1;
            let k = next() % 4096;
            let comb = if i % 2 == 0 { "add" } else { "xor" };
            let red = if i % 3 == 0 { "4095 and" } else { "4096 mod" };
            if i % 2 == 0 {
                code.push_str(&format!("dup {c} mul {k} exch add 3 2 roll {comb} {red} "));
            } else {
                code.push_str(&format!("dup dup mul {k} add 3 -1 roll {comb} {red} "));
            }
        }
        code.push_str("exch 4095 div exch 4095 div }");

        let f = PostScriptFunction::parse(
            vec![(0.0, 1000.0), (0.0, 1000.0)],
            vec![(0.0, 1.0), (0.0, 1.0)],
            code.as_bytes(),
        )
        .unwrap();
        let stats = f.compile_stats();
        assert!(stats.is_compiled);
        assert_eq!(
            stats.num_param_loops, 1,
            "expected 1 unified ParamLoop: {stats:?}"
        );
        assert_eq!(stats.num_fast_int_kernels, 1);

        if let super::CompiledProgram::Compiled(ref cf) = *f.get_compiled_for_test() {
            let mut seg_count = 0usize;
            for stmt in &cf.body {
                if let super::Stmt::ParamLoop(lp) = stmt {
                    assert_eq!(
                        lp.count, 2_000,
                        "all 2,000 rounds must fold into 1 ParamLoop"
                    );
                    if let Some(ref k) = lp.fast_int_kernel
                        && let Some(crate::fast_int::FastIntPlan::Feistel2SegmentedQuadMix {
                            segments,
                            ..
                        }) = &k.plan
                    {
                        seg_count = segments.len();
                        assert!(matches!(
                            segments.first(),
                            Some(crate::fast_int::QuadMixSegment::ConstModAddOnly {
                                centered: Some(crate::fast_int::CenteredPlan::Folded(_)),
                                ..
                            })
                        ));
                    }
                }
            }
            assert_eq!(
                seg_count, 2,
                "expected 2 optimal segments (mod 3617 + pow2 mask 4095)"
            );
        }

        // Verify 72 points (exercises 64-wide batch + 8-wide batch + scalar) bit-for-bit!
        let pts: Vec<[f64; 2]> = (0..72)
            .map(|i| [(i * 13 + 7) as f64, (i * 11 + 19) as f64])
            .collect();
        for pt in &pts[..8] {
            assert_bit_identical(&f, pt, &budget);
        }
        assert_batch_bit_identical(&f, &pts, &budget);
    }

    // Stack [u, v, x, y, n]. Start off the origin, alternate equivalent
    // guards and increments, then add a cosine/sine trap on the updated pair.
    fn synthetic_orbit(color: bool) -> String {
        let mut code = String::from("{ 0.125 -0.25 0 ");
        for i in 0..53 {
            let (guard, increment) = if i % 2 == 0 {
                ("9.0 le", "2 index 2 add")
            } else {
                ("9.0 gt not", "2 index -2 sub")
            };
            let diff = if color { "sub abs" } else { "sub" };
            code.push_str(&format!(
                "2 index dup mul 2 index dup mul add {guard} {{ \
                 2 index dup mul 2 index dup mul {diff} 5 index add \
                 3 index 3 index mul 1.375 mul 5 index add \
                 {increment} 6 3 roll pop pop pop }} if "
            ));
            if i >= 19 {
                code.push_str("2 index 72 mul cos 2 index 135 mul sin mul abs 0.625 gt { exch pop -5.0 exch } if ");
            }
        }
        // Keep only n, then exercise range clipping in the color case.
        code.push_str("5 1 roll pop pop pop pop ");
        code.push_str(if color {
            "dup 106 eq { pop 0.25 0.5 0.75 } { sqrt dup 33 mul cos exch dup 0.2 mul exch 47 mul sin } ifelse }"
        } else { "106 div }" });
        code
    }

    #[test]
    fn escape_update_must_leave_the_next_radius_finite() {
        // The first guard passes. The product is finite, but its square
        // overflows when the next iteration computes the radius.
        let step = "2 index dup mul 2 index dup mul add 1e90 lt { \
                  2 index dup mul 2 index dup mul sub 5 index add \
                  3 index 3 index mul 1e90 mul 5 index add \
                  2 index 1 add 6 3 roll pop pop pop } if ";
        let code = format!(
            "{{ 1e40 1e40 0 {} 5 1 roll pop pop pop pop }}",
            step.repeat(24)
        );
        let f = PostScriptFunction::parse(vec![(-1., 1.); 2], vec![(0., 24.)], code.as_bytes())
            .unwrap();
        let budget = Budget::default();
        assert!(f.compile_stats().is_compiled);
        let reference = f.eval_reference(&[0., 0.], &mut [0.], &budget).unwrap_err();
        let scalar = f.eval(&[0., 0.], &mut [0.], &budget).unwrap_err();
        let batch = f
            .eval_batch(&[[0., 0.]; 8], &mut [[0.; 4]; 8], 1, &budget)
            .unwrap_err();
        assert_eq!(scalar.to_string(), reference.to_string());
        assert_eq!(batch.to_string(), reference.to_string());
    }

    #[test]
    fn discarded_arithmetic_preserves_errors_across_escape_execution_modes() {
        let budget = Budget::default();
        for (extra, bad) in [
            ("", 0.0),
            ("2 index sqrt pop", -0.5),
            ("2 index 1.0 exch div pop", -0.015625),
            ("2 index ln pop", -0.5),
            ("2 index log pop", -0.5),
            ("2 index 0.5 exp pop", -0.5),
            ("2 index 1e10 mul cvi cvr pop", -0.5),
            ("1 3 index 10 mul cvi idiv pop", 0.0),
            ("1 3 index 10 mul cvi mod pop", 0.0),
        ] {
            // All lanes start at x=1/8. The first update makes x=1/64+u,
            // so the failing lane reaches the error inside the recurrence.
            let step = format!(
                "2 index dup mul 2 index dup mul add 9 lt {{ {extra} \
                 2 index dup mul 2 index dup mul sub 5 index add \
                 3 index 3 index mul 1.5 mul 5 index add \
                 2 index 1 add 6 3 roll pop pop pop }} if "
            );
            let code = format!(
                "{{ 0.125 0.0 0 {} 5 1 roll pop pop pop pop }}",
                step.repeat(24)
            );
            let f = PostScriptFunction::parse(vec![(-1., 1.); 2], vec![(0., 24.)], code.as_bytes())
                .unwrap();
            let super::CompiledProgram::Compiled(cf) = f.get_compiled_for_test() else {
                panic!("{extra}")
            };
            assert!(
                cf.body
                    .iter()
                    .any(|stmt| matches!(stmt, super::Stmt::RepeatLoop(_))),
                "{extra}"
            );
            if extra.is_empty() {
                assert!(
                    cf.body
                        .iter()
                        .any(|stmt| matches!(stmt,super::Stmt::RepeatLoop(lp)
                    if lp.flat_kernel.as_ref().is_some_and(|k|k.escape2d_plan.is_some())))
                );
                continue;
            }
            for stmt in &cf.body {
                if let super::Stmt::RepeatLoop(lp) = stmt {
                    if extra.contains("sqrt") {
                        assert!(lp.flat_kernel.is_some());
                    }
                    assert!(
                        lp.flat_kernel
                            .as_ref()
                            .is_none_or(|k| k.escape2d_plan.is_none()),
                        "{extra}"
                    );
                }
            }
            let good = if extra.contains("1e10") { 0.125 } else { 0.25 };
            let mut points = [[good, 0.]; 8];
            assert_bit_identical(&f, &points[0], &budget);
            assert_batch_bit_identical(&f, &points, &budget);
            points[6][0] = bad;
            let reference = f
                .eval_reference(&points[6], &mut [0.], &budget)
                .unwrap_err();
            let scalar = f.eval(&points[6], &mut [0.], &budget).unwrap_err();
            let batch = f
                .eval_batch(&points, &mut [[0.; 4]; 8], 1, &budget)
                .unwrap_err();
            assert_eq!(scalar.to_string(), reference.to_string(), "{extra}");
            assert_eq!(batch.to_string(), reference.to_string(), "{extra}");
        }
    }

    #[test]
    fn two_phase_heterogeneous_trig_trap_folds_with_int_counter() {
        let budget = Budget {
            max_ps_ops: 10_000_000,
            ..Budget::default()
        };
        let code = synthetic_orbit(false);
        let f =
            PostScriptFunction::parse(vec![(-1.25, 1.25); 2], vec![(0.0, 1.0)], code.as_bytes())
                .unwrap();
        let stats = f.compile_stats();
        assert!(stats.is_compiled);
        assert_eq!(
            stats.num_repeat_loops, 2,
            "expected 2 RepeatLoops: {stats:?}"
        );
        assert_eq!(stats.num_linear_counters, 2);

        if let super::CompiledProgram::Compiled(ref cf) = *f.get_compiled_for_test() {
            let mut flat_loops = 0;
            let mut trig_cmps = 0;
            for stmt in &cf.body {
                if let super::Stmt::RepeatLoop(lp) = stmt
                    && let Some(ref fk) = lp.flat_kernel
                {
                    flat_loops += 1;
                    trig_cmps += fk
                        .ops
                        .iter()
                        .filter(|o| matches!(o, crate::flat_repeat::FlatOp::TrigMulCmp { .. }))
                        .count();
                }
            }
            assert_eq!(
                flat_loops, 2,
                "both RepeatLoops must build FlatRepeatKernel"
            );
            assert_eq!(trig_cmps, 1, "Phase 2 must fuse TrigMulCmp");
        }

        let pts: Vec<[f64; 2]> = (0..16)
            .map(|i| {
                let fx = (i % 4) as f64 / 3.0;
                let fy = (i / 4) as f64 / 3.0;
                [-1.125 + fx * 2.25, -0.75 + fy * 1.5]
            })
            .collect();
        for pt in &pts {
            assert_bit_identical(&f, pt, &budget);
        }
        assert_batch_bit_identical(&f, &pts, &budget);
    }

    #[test]
    fn find_candidate_period_two_if_blocks_near_end() {
        // Regression test (Blocker A-1): two identical `IfElse` blocks near the end of a
        // statement sequence where `if0 + 2 * period >= n` must not panic out of bounds.
        let code = b"{ abs sqrt sin dup 0 gt exch 1 index { neg } if exch { neg } if }";
        let f = PostScriptFunction::parse(vec![(-100.0, 100.0)], vec![(-1.0, 1.0)], code).unwrap();
        let budget = Budget::default();
        let inputs = [
            -100.0, -25.0, -9.0, -4.0, -1.0, -0.25, -0.0, 0.0, 0.25, 1.0, 2.0, 4.0, 9.0, 16.0,
            25.0, 81.0,
        ];
        for &x in &inputs {
            assert_bit_identical(&f, &[x], &budget);
        }
    }

    #[test]
    fn fast_int_mul_add_fusion_preserves_exported_intermediates() {
        // Regression test (Blocker A-2): `optimize_general_fast_int_ops` must treat
        // `state_out_kregs` and `final_extra_kregs` as live uses so `MulAdd`/`MulAddParam`
        // fusion never drops a `Mul` whose result is exported.
        let budget = Budget {
            max_ps_ops: 2_000_000,
            ..Budget::default()
        };

        // Case 1: `p = (a & 255) * b` is consumed by `s0 = p + k_i` (`s = s0 & 255`) AND
        // exported directly in `state_out_kregs` as the next iteration's `a`.
        let mut code_state_out = String::from("{ cvi 255 and exch cvi 255 and exch ");
        for i in 0..40 {
            let k = (i * 37 + 11) % 251;
            // Stack: [a, b] -> [p, (p + k) & 255]
            code_state_out.push_str(&format!("exch 255 and mul dup {k} add 255 and "));
        }
        code_state_out.push_str("255.0 div exch 66000.0 div exch }");

        let f1 = PostScriptFunction::parse(
            vec![(0.0, 255.0), (0.0, 255.0)],
            vec![(0.0, 1.0), (0.0, 1.0)],
            code_state_out.as_bytes(),
        )
        .unwrap();
        let stats1 = f1.compile_stats();
        assert!(stats1.is_compiled);
        assert_eq!(stats1.num_param_loops, 1);
        assert_eq!(stats1.num_fast_int_kernels, 1);
        if let super::CompiledProgram::Compiled(ref cf) = *f1.get_compiled_for_test() {
            let mut saw_general_kernel = false;
            for stmt in &cf.body {
                if let super::Stmt::ParamLoop(lp) = stmt
                    && let Some(ref k) = lp.fast_int_kernel
                {
                    assert!(
                        k.plan.is_none(),
                        "expected general FastIntKernel (not specialized plan)"
                    );
                    assert!(
                        k.ops.iter().any(|op| matches!(
                            op,
                            super::FastIntOp::Mul { dst, .. } if k.state_out_kregs.contains(dst)
                        )),
                        "expected Mul feeding state_out_kregs to remain unfused"
                    );
                    saw_general_kernel = true;
                }
            }
            assert!(saw_general_kernel);
        }

        // Case 2: `p = a * b` is consumed by `s = p + k_i`, state updates to
        // `(s & 255, (a + c_i) & 255)`, and `p` is dropped at the start of every subsequent
        // iteration — so `p` is NOT in `state_out_kregs`, only exported from the final
        // iteration via `final_extra_kregs`.
        let mut code_final_extra = String::from("{ cvi 255 and exch cvi 255 and exch 0 ");
        for i in 0..40 {
            let k = (i * 29 + 7) % 251;
            let c = (i * 13 + 3) % 127;
            // Stack: [a, b, old_p] -> [s1, a1, p]
            code_final_extra.push_str(&format!(
                "pop 1 index mul dup {k} add 255 and 3 -1 roll {c} add 255 and 3 -1 roll "
            ));
        }
        // Stack: [s1, a1, final_p] -> drop a1, output (s1 / 255, final_p / 66000)
        code_final_extra.push_str("exch pop 66000.0 div exch 255.0 div exch }");

        let f2 = PostScriptFunction::parse(
            vec![(0.0, 255.0), (0.0, 255.0)],
            vec![(0.0, 1.0), (0.0, 1.0)],
            code_final_extra.as_bytes(),
        )
        .unwrap();
        let stats2 = f2.compile_stats();
        assert!(stats2.is_compiled);
        assert_eq!(stats2.num_param_loops, 1);
        assert_eq!(stats2.num_fast_int_kernels, 1);
        if let super::CompiledProgram::Compiled(ref cf) = *f2.get_compiled_for_test() {
            let mut saw_final_extra = false;
            for stmt in &cf.body {
                if let super::Stmt::ParamLoop(lp) = stmt
                    && let Some(ref k) = lp.fast_int_kernel
                {
                    assert!(
                        k.plan.is_none(),
                        "expected general FastIntKernel for final_extra case"
                    );
                    assert!(
                        !k.final_extra_kregs.is_empty(),
                        "expected non-empty final_extra_kregs (count={}, state_out={:?}, ops={:?})",
                        lp.count,
                        k.state_out_kregs,
                        k.ops
                    );
                    assert!(
                        k.ops.iter().any(|op| matches!(
                            op,
                            super::FastIntOp::Mul { dst, .. }
                                if k.final_extra_kregs.iter().any(|&(kr, _)| kr == *dst)
                        )),
                        "expected Mul feeding final_extra_kregs to remain unfused"
                    );
                    saw_final_extra = true;
                }
            }
            assert!(saw_final_extra);
        }

        let pts_batch64: Vec<[f64; 2]> = (0..72)
            .map(|i| [((i * 17 + 3) % 256) as f64, ((i * 31 + 5) % 256) as f64])
            .collect();
        for f in [&f1, &f2] {
            // Scalar vs eval_reference
            for pt in &pts_batch64[..16] {
                assert_bit_identical(f, pt, &budget);
            }
            // Batch-8 vs eval_reference
            assert_batch_bit_identical(f, &pts_batch64[..8], &budget);
            // Batch-64 + Batch-8 tail vs eval_reference
            assert_batch_bit_identical(f, &pts_batch64, &budget);
        }
    }

    #[test]
    fn parse_rejects_dup_pop_instruction_bomb() {
        // Regression test (Blocker A-5): millions of `dup pop` pairs must be rejected
        // cleanly with `LimitExceeded` rather than exhausting memory.
        let pairs = crate::ps::MAX_INSTRUCTIONS / 2 + 5;
        let mut code = String::with_capacity(pairs * 8 + 4);
        code.push_str("{ ");
        for _ in 0..pairs {
            code.push_str("dup pop ");
        }
        code.push('}');
        let res = PostScriptFunction::parse(vec![(0.0, 1.0)], vec![(0.0, 1.0)], code.as_bytes());
        assert!(
            matches!(res, Err(NovaError::LimitExceeded(_))),
            "expected LimitExceeded for instruction bomb, got {res:?}"
        );
    }

    #[test]
    fn param_loop_long_chain_widening_keeps_overflow_guards() {
        // Regression test (specialize_param_loop fixed-point verification):
        // An 8-stage integer shift pipeline takes >6 rounds to propagate an upper bound
        // from input into the final multiplying stage; non-converged widening must retain
        // overflow guards so compiled execution matches reference f64 promotion on overflow.
        let budget = Budget {
            max_ps_ops: 2_000_000,
            ..Budget::default()
        };
        // Stack: [s0, s1, s2, s3, s4, s5, s6, s7] where initial s0..s6 = 0 and s7 = cvi(x).
        // Each round shifts (s0..s7) -> (s1, s2, s3, s4, s5, s6, s7, (s0 + k_i) * 100000).
        // On rounds 0..6, s0 is still 0; on round 7+, s0 receives cvi(x) and `(s0 + k_i) * 100000`
        // overflows i32 when x is large, promoting to f64 in PostScript!
        let mut code = String::from("{ cvi 0 0 0 0 0 0 0 8 -1 roll ");
        for i in 0..20 {
            let k = (i % 7) + 1;
            code.push_str(&format!("8 -1 roll {k} add 100000 mul "));
        }
        code.push_str("8 1 roll pop pop pop pop pop pop pop 1e12 div }");

        let f =
            PostScriptFunction::parse(vec![(0.0, 100_000.0)], vec![(-1.0, 1.0)], code.as_bytes())
                .unwrap();
        for &x in &[0.0, 1.0, 5.0, 100.0, 50_000.0, 100_000.0] {
            assert_bit_identical(&f, &[x], &budget);
        }
    }

    #[test]
    fn abs_diff_escape_loop_canonicalization_and_escape2d_plan() {
        let budget = Budget {
            max_ps_ops: 5_000_000,
            ..Budget::default()
        };
        // Mix all algebraic variants of `zr' = |zr^2 - zi^2| + cx, zi' = 1.99*zr*zi + cy`:
        // `exch sub abs`, `sub neg abs`, `sub abs`, unary `+` literals, `1 copy`, `0 index`,
        // `dup exch`, `+4 ge not`, `+4 exch gt`, `-1 sub`, `+1 exch add`, `3 1 roll` / `3 -2 roll`.
        let variants = [
            "2 copy dup mul exch 1 copy mul add +4 lt { 2 copy mul +1.99 exch mul 3 1 roll dup mul exch dup mul exch sub abs 4 index add exch 3 index add 3 -1 roll -1 sub 3 -2 roll } if ",
            "2 copy dup mul exch dup mul add +4 lt { 2 copy mul +1.99 mul 3 -2 roll dup mul exch dup mul sub neg abs 4 index add exch 3 index add 3 -1 roll +1 add 3 1 roll } if ",
            "2 copy dup mul exch 0 index mul add +4 lt { 2 copy mul +1.99 exch mul 3 1 roll dup mul exch dup mul sub abs 4 index add exch 3 index add 3 2 roll +1 exch add 3 1 roll } if ",
            "2 copy dup mul exch dup exch mul add +4 ge not { 2 copy mul +1.990 mul 3 1 roll dup mul exch dup mul exch sub abs 4 index exch add exch 3 index add 3 2 roll +1 add 3 -2 roll } if ",
            "2 copy dup mul 2 -1 roll dup mul add +4 exch gt { 2 copy exch mul +1.99 mul 3 -2 roll dup mul 2 1 roll dup mul sub neg abs 4 index add 2 1 roll 3 index exch add 3 2 roll -1 sub 3 1 roll } if ",
        ];
        let mut code = String::from("{ 0 0 0 ");
        for i in 0..1_000 {
            code.push_str(variants[i % variants.len()]);
        }
        code.push_str("pop pop 3 -2 roll pop pop dup +1000 exch le { pop 0 0 0 } { sqrt +35.2 exch mul dup +197 add sin -1 sub +2 div exch dup +254 add sin +1 add +2 div exch +315 exch add sin +1 add +2 div } ifelse }");

        let f = PostScriptFunction::parse(
            vec![(-1.7794, 0.9854), (-1.4266, 1.3382)],
            vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
            code.as_bytes(),
        )
        .unwrap();
        let stats = f.compile_stats();
        assert!(stats.is_compiled);
        assert_eq!(
            stats.num_repeat_loops, 1,
            "all |zr^2 - zi^2| variants must fold into 1 RepeatLoop: {stats:?}"
        );
        assert_eq!(stats.num_linear_counters, 1);

        if let super::CompiledProgram::Compiled(ref cf) = *f.get_compiled_for_test() {
            let mut saw_abs_diff_plan = false;
            for stmt in &cf.body {
                if let super::Stmt::RepeatLoop(lp) = stmt
                    && let Some(ref fk) = lp.flat_kernel
                    && let Some(ref plan) = fk.escape2d_plan
                {
                    assert!(plan.abs_diff, "expected Escape2DPlan.abs_diff == true");
                    assert!(!plan.abs_zr && !plan.abs_zi && !plan.abs_out);
                    saw_abs_diff_plan = true;
                }
            }
            assert!(saw_abs_diff_plan, "must build Escape2DPlan with abs_diff");
        }

        let pts: Vec<[f64; 2]> = vec![
            [-0.0, -0.0],
            [-0.0, 0.0],
            [0.0, -0.0],
            [0.0, 0.0],
            [-1.7794, -1.4266],
            [0.9854, 1.3382],
            [-0.5, 0.25],
            [-0.75, 0.01],
            [-0.2, -0.3],
            [0.15, -0.45],
            [-1.1, 0.05],
            [-0.35, 0.65],
            [-0.9, -0.2],
            [0.3, 0.3],
            [-0.6, -0.6],
            [-0.1, 0.1],
        ];
        for pt in &pts {
            assert_bit_identical(&f, pt, &budget);
        }
        assert_batch_bit_identical(&f, &pts, &budget);
    }

    #[test]
    fn abs_diff_two_phase_trig_trap_folds_with_escape2d_and_abs_sub_add() {
        let budget = Budget {
            max_ps_ops: 10_000_000,
            ..Budget::default()
        };
        let code = synthetic_orbit(true);
        let f = PostScriptFunction::parse(
            vec![(-1.25, 1.25); 2],
            vec![(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
            code.as_bytes(),
        )
        .unwrap();
        let stats = f.compile_stats();
        assert!(stats.is_compiled);
        assert_eq!(
            stats.num_repeat_loops, 2,
            "expected 2 RepeatLoops: {stats:?}"
        );
        assert_eq!(stats.num_linear_counters, 2);

        if let super::CompiledProgram::Compiled(ref cf) = *f.get_compiled_for_test() {
            let mut loop_idx = 0usize;
            for stmt in &cf.body {
                if let super::Stmt::RepeatLoop(lp) = stmt {
                    let fk = lp.flat_kernel.as_ref().expect("expected FlatRepeatKernel");
                    if loop_idx == 0 {
                        let plan = fk
                            .escape2d_plan
                            .as_ref()
                            .expect("Phase 1 must build Escape2DPlan");
                        assert!(plan.abs_diff);
                    } else {
                        assert!(
                            fk.ops.iter().any(|o| matches!(
                                o,
                                crate::flat_repeat::FlatOp::AbsSubAddR { .. }
                            )),
                            "Phase 2 must fuse AbsSubAddR"
                        );
                        assert!(
                            fk.ops.iter().any(|o| matches!(
                                o,
                                crate::flat_repeat::FlatOp::TrigMulCmp { .. }
                            )),
                            "Phase 2 must fuse TrigMulCmp"
                        );
                    }
                    loop_idx += 1;
                }
            }
            assert_eq!(loop_idx, 2);
        }

        let pts: Vec<[f64; 2]> = (0..16)
            .map(|i| {
                let fx = (i % 4) as f64 / 3.0;
                let fy = (i / 4) as f64 / 3.0;
                [-1.125 + fx * 2.25, -0.75 + fy * 1.5]
            })
            .collect();
        for pt in &pts {
            assert_bit_identical(&f, pt, &budget);
        }
        assert_batch_bit_identical(&f, &pts, &budget);
    }

    #[test]
    fn abs_canonicalizations_and_escape2d_abs_combinations_bit_exact() {
        let budget = Budget {
            max_ps_ops: 5_000_000,
            ..Budget::default()
        };

        // Direct IEEE-754 edge test for `abs(neg(x))`, `abs(abs(x))`, `abs(neg(a - b)) == abs(b - a)`
        let edge_code =
            b"{ 2 copy 2 copy sub neg abs 3 1 roll exch sub abs add 3 1 roll neg abs exch abs abs add add }";
        let f_edge = PostScriptFunction::parse(
            vec![(-1e100, 1e100), (-1e100, 1e100)],
            vec![(0.0, 1e105)],
            edge_code,
        )
        .unwrap();
        let edge_pts: Vec<[f64; 2]> = vec![
            [-0.0, -0.0],
            [-0.0, 0.0],
            [0.0, -0.0],
            [0.0, 0.0],
            [1.5, 1.5],
            [-1.5, -1.5],
            [1.5, -1.5],
            [-1e-300, 1e-300],
        ];
        for pt in &edge_pts {
            assert_bit_identical(&f_edge, pt, &budget);
        }
        assert_batch_bit_identical(&f_edge, &edge_pts, &budget);

        // Escape2DPlan with `abs_diff = true` combined with `abs_zr`, `abs_zi`, `abs_out`, and `<=`!
        let combos = [
            // (abs_zr, abs_zi, abs_out, inclusive, body_ps)
            (
                true,
                true,
                false,
                false,
                "2 copy dup mul exch dup mul add +4 lt { 2 copy abs exch abs mul +2.0 mul 3 1 roll dup mul exch dup mul sub neg abs 4 index add exch 3 index add 3 -1 roll +1 add 3 1 roll } if ",
            ),
            (
                false,
                false,
                true,
                true,
                "2 copy dup mul exch dup mul add +4 le { 2 copy mul +1.95 mul abs 3 1 roll dup mul exch dup mul exch sub abs 4 index add exch 3 index add 3 -1 roll +1 add 3 1 roll } if ",
            ),
        ];

        let pts: Vec<[f64; 2]> = vec![
            [-0.0, -0.0],
            [0.0, 0.0],
            [-0.5, 0.25],
            [-0.8, -0.15],
            [0.3, -0.4],
            [-1.2, 0.1],
            [0.5, 0.5],
            [-0.25, -0.75],
        ];

        for (exp_azr, exp_azi, exp_aout, exp_inc, step) in combos {
            let mut code = String::from("{ 0 0 0 ");
            for _ in 0..200 {
                code.push_str(step);
            }
            code.push_str("pop pop 3 1 roll pop pop 200.0 div }");
            let f = PostScriptFunction::parse(
                vec![(-2.0, 2.0), (-2.0, 2.0)],
                vec![(0.0, 1.0)],
                code.as_bytes(),
            )
            .unwrap();
            let stats = f.compile_stats();
            assert_eq!(stats.num_repeat_loops, 1);
            if let super::CompiledProgram::Compiled(ref cf) = *f.get_compiled_for_test() {
                let mut found = false;
                for stmt in &cf.body {
                    if let super::Stmt::RepeatLoop(lp) = stmt
                        && let Some(ref fk) = lp.flat_kernel
                        && let Some(ref plan) = fk.escape2d_plan
                    {
                        assert!(plan.abs_diff);
                        assert_eq!(plan.abs_zr, exp_azr);
                        assert_eq!(plan.abs_zi, exp_azi);
                        assert_eq!(plan.abs_out, exp_aout);
                        assert_eq!(plan.inclusive, exp_inc);
                        found = true;
                    }
                }
                assert!(found, "expected Escape2DPlan for combo");
            }
            for pt in &pts {
                assert_bit_identical(&f, pt, &budget);
            }
            assert_batch_bit_identical(&f, &pts, &budget);
        }
    }
}
