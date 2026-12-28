//! Flattened, 8-wide active-lane SIMD & scalar execution engine for Pass 4 `RepeatLoop`s.
//!
//! Eliminates AST tree-walking, dynamic `Stmt`/`IfElse` dispatch, redundant subexpressions
//! (via dominator-scoped CSE), wasted post-escape iterations (via exact `GuardExit` fixed-point
//! termination), and redundant trigonometric evaluations in bounded `sin`/`cos` product
//! comparisons (via mathematically exact `TrigMulCmp` short-circuiting), while preserving 100% IEEE-754 bit-exactness and
//! exact bit-identical Brent cycle detection.

use std::collections::HashMap;

use crate::compiler::{LinearCounter, RegId, RegOp, RegType, RepeatLoop, Stmt, VarBinOpKind};
use crate::ps::{ps_atan, ps_cos, ps_cos_x8, ps_round, ps_sin, ps_sin_x8, safe_pow};

const MAX_FLAT_REAL_REGS: usize = 64;
const MAX_FLAT_INT_REGS: usize = 32;
const MAX_FLAT_BOOL_REGS: usize = 16;
const MAX_STATE_SLOTS: usize = 16;
const MAX_EXACT_F64_INT: f64 = 4_503_599_627_370_496.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrigKind {
    None,
    Sin,
    Cos,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RealCmpOp {
    Lt,
    Le,
    Gt,
    Ge,
}

impl RealCmpOp {
    #[inline(always)]
    fn flip(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
        }
    }

    #[inline(always)]
    fn eval(self, lhs: f64, rhs: f64) -> bool {
        match self {
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
            Self::Gt => lhs > rhs,
            Self::Ge => lhs >= rhs,
        }
    }

    /// Mathematically exact IEEE-754 short-circuit test for `t1 * t2 <cmp> u` (or `|t1 * t2| <cmp> u`)
    /// where `|t2| <= 1.0` (e.g., `t2 = sin(y)` or `cos(y)`).
    /// Returns `Some(result)` if the outcome is proven without evaluating `t2`, or `None` if `t2` is needed.
    #[inline(always)]
    fn short_circuit_bounded_mul(self, abs_t1: f64, u: f64, abs_prod: bool) -> Option<bool> {
        if abs_prod {
            match self {
                Self::Gt => {
                    if u < 0.0 {
                        Some(true)
                    } else if abs_t1 <= u {
                        Some(false)
                    } else {
                        None
                    }
                }
                Self::Ge => {
                    if u <= 0.0 {
                        Some(true)
                    } else if abs_t1 < u {
                        Some(false)
                    } else {
                        None
                    }
                }
                Self::Lt => {
                    if u <= 0.0 {
                        Some(false)
                    } else if abs_t1 < u {
                        Some(true)
                    } else {
                        None
                    }
                }
                Self::Le => {
                    if u < 0.0 {
                        Some(false)
                    } else if abs_t1 <= u {
                        Some(true)
                    } else {
                        None
                    }
                }
            }
        } else {
            match self {
                Self::Gt => {
                    if u >= 0.0 && abs_t1 <= u {
                        Some(false)
                    } else if u < 0.0 && abs_t1 < -u {
                        Some(true)
                    } else {
                        None
                    }
                }
                Self::Ge => {
                    if u > 0.0 && abs_t1 < u {
                        Some(false)
                    } else if u <= 0.0 && abs_t1 <= -u {
                        Some(true)
                    } else {
                        None
                    }
                }
                Self::Lt => {
                    if u <= 0.0 && abs_t1 <= -u {
                        Some(false)
                    } else if u > 0.0 && abs_t1 < u {
                        Some(true)
                    } else {
                        None
                    }
                }
                Self::Le => {
                    if u < 0.0 && abs_t1 < -u {
                        Some(false)
                    } else if u >= 0.0 && abs_t1 <= u {
                        Some(true)
                    } else {
                        None
                    }
                }
            }
        }
    }
}

/// Immediate lane-exit guard when the outer `IfElse` has an empty identity branch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GuardExit {
    /// `ops[0..guard_prefix_end]` computes `cond_breg`.
    pub(crate) guard_prefix_end: usize,
    pub(crate) cond_breg: u16,
    /// If true, `cond == false` triggers immediate fixed-point exit; if false, `cond == true` exits.
    pub(crate) exit_on_false: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FlatMerge {
    pub(crate) then_src: u16,
    pub(crate) else_src: u16,
    pub(crate) dst: u16,
    pub(crate) ty: RegType,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum FlatOp {
    ConstR {
        dst: u16,
        val: f64,
    },
    ConstI {
        dst: u16,
        val: i32,
    },
    ConstB {
        dst: u16,
        val: bool,
    },
    IntToReal {
        dst: u16,
        a: u16,
    },

    // Core integer arithmetic (Guard returns Err(()) on overflow to bail out to reference VM)
    AddIGuard {
        dst: u16,
        a: u16,
        b: u16,
    },
    AddIExact {
        dst: u16,
        a: u16,
        b: u16,
    },
    AddConstIGuard {
        dst: u16,
        a: u16,
        c: i32,
    },
    AddConstIExact {
        dst: u16,
        a: u16,
        c: i32,
    },
    SubIGuard {
        dst: u16,
        a: u16,
        b: u16,
    },
    SubIExact {
        dst: u16,
        a: u16,
        b: u16,
    },
    SubConstIGuard {
        dst: u16,
        a: u16,
        c: i32,
    },
    SubConstIExact {
        dst: u16,
        a: u16,
        c: i32,
    },
    MulIGuard {
        dst: u16,
        a: u16,
        b: u16,
    },
    MulIExact {
        dst: u16,
        a: u16,
        b: u16,
    },
    BitAndI {
        dst: u16,
        a: u16,
        b: u16,
    },
    BitOrI {
        dst: u16,
        a: u16,
        b: u16,
    },
    BitXorI {
        dst: u16,
        a: u16,
        b: u16,
    },
    EqI {
        dst: u16,
        a: u16,
        b: u16,
    },
    NeI {
        dst: u16,
        a: u16,
        b: u16,
    },
    LtI {
        dst: u16,
        a: u16,
        b: u16,
    },
    LeI {
        dst: u16,
        a: u16,
        b: u16,
    },
    GtI {
        dst: u16,
        a: u16,
        b: u16,
    },
    GeI {
        dst: u16,
        a: u16,
        b: u16,
    },

    // Core IEEE-754 real arithmetic
    AddR {
        dst: u16,
        a: u16,
        b: u16,
    },
    AddConstR {
        dst: u16,
        a: u16,
        c: f64,
    },
    SubR {
        dst: u16,
        a: u16,
        b: u16,
    },
    SubConstR {
        dst: u16,
        a: u16,
        c: f64,
    },
    ConstSubR {
        dst: u16,
        c: f64,
        b: u16,
    },
    MulR {
        dst: u16,
        a: u16,
        b: u16,
    },
    MulConstR {
        dst: u16,
        a: u16,
        c: f64,
    },
    DivR {
        dst: u16,
        a: u16,
        b: u16,
    },
    NegR {
        dst: u16,
        a: u16,
    },
    NegSubR {
        dst: u16,
        a: u16,
        b: u16,
    },
    AbsR {
        dst: u16,
        a: u16,
    },
    SqrtR {
        dst: u16,
        a: u16,
    },
    SinDeg {
        dst: u16,
        a: u16,
    },
    CosDeg {
        dst: u16,
        a: u16,
    },
    AtanDeg {
        dst: u16,
        a: u16,
        b: u16,
    },
    ExpR {
        dst: u16,
        a: u16,
        b: u16,
    },
    LnR {
        dst: u16,
        a: u16,
    },
    LogR {
        dst: u16,
        a: u16,
    },
    FloorR {
        dst: u16,
        a: u16,
    },
    CeilR {
        dst: u16,
        a: u16,
    },
    RoundR {
        dst: u16,
        a: u16,
    },
    TruncR {
        dst: u16,
        a: u16,
    },

    // Exact non-FMA fused superinstructions (bit-for-bit identical to separate IEEE-754 ops!)
    /// `dst = (a * b) + c`
    MulAddR {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    /// `dst = (a * k) + b`
    MulConstAddR {
        dst: u16,
        a: u16,
        k: f64,
        b: u16,
    },
    /// `dst = ((a * b) * k) + c`
    MulMulConstAddR {
        dst: u16,
        a: u16,
        b: u16,
        k: f64,
        c: u16,
    },
    /// `dst = (-(a - b)) + c`
    NegSubAddR {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    /// `dst = (a - b) + c`
    SubAddR {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },
    /// `dst = |a - b| + c`
    AbsSubAddR {
        dst: u16,
        a: u16,
        b: u16,
        c: u16,
    },

    /// Exact short-circuiting trig-product comparison: `cmp(trig1(x) * trig2(y), u)`.
    /// `u_reg == u16::MAX` means threshold is `u_const`; otherwise threshold is `rregs[u_reg]`.
    TrigMulCmp {
        dst: u16,
        x_reg: u16,
        x_trig: TrigKind,
        y_reg: u16,
        y_trig: TrigKind,
        u_reg: u16,
        u_const: f64,
        cmp: RealCmpOp,
        abs_prod: bool,
    },

    // Real comparisons -> bool
    EqR {
        dst: u16,
        a: u16,
        b: u16,
    },
    NeR {
        dst: u16,
        a: u16,
        b: u16,
    },
    LtR {
        dst: u16,
        a: u16,
        b: u16,
    },
    LeR {
        dst: u16,
        a: u16,
        b: u16,
    },
    GtR {
        dst: u16,
        a: u16,
        b: u16,
    },
    GeR {
        dst: u16,
        a: u16,
        b: u16,
    },
    LtConstR {
        dst: u16,
        a: u16,
        c: f64,
    },
    LeConstR {
        dst: u16,
        a: u16,
        c: f64,
    },
    GtConstR {
        dst: u16,
        a: u16,
        c: f64,
    },
    GeConstR {
        dst: u16,
        a: u16,
        c: f64,
    },

    // Boolean logic
    BoolAnd {
        dst: u16,
        a: u16,
        b: u16,
    },
    BoolOr {
        dst: u16,
        a: u16,
        b: u16,
    },
    BoolXor {
        dst: u16,
        a: u16,
        b: u16,
    },
    BoolNot {
        dst: u16,
        a: u16,
    },
    EqB {
        dst: u16,
        a: u16,
        b: u16,
    },
    NeB {
        dst: u16,
        a: u16,
        b: u16,
    },

    // Structured flat branch (zero tree recursion!)
    Branch {
        cond: u16,
        then_len: u16,
        else_len: u16,
        merges_start: u16,
        merges_len: u16,
    },
}

/// Zero-dispatch specialized kernel for guarded 2D quadratic escape-time recurrences:
///   while (zr*zr + zi*zi < limit) [or <=]:
///       zi' = [abs_out]([abs_zr](zr) * [abs_zi](zi) * k) + cy
///       zr' = [abs_diff](zr*zr - zi*zi) + cx   [or -(zi*zi - zr*zr) + cx]
///       iter' = iter + step
#[derive(Debug, Clone)]
pub(crate) struct Escape2DPlan {
    pub(crate) zr_slot: u8,
    pub(crate) zi_slot: u8,
    pub(crate) iter_slot: Option<(u8, RegType)>,
    pub(crate) cx_local: u16,
    pub(crate) cy_local: u16,
    pub(crate) limit: f64,
    pub(crate) inclusive: bool,
    pub(crate) k: f64,
    pub(crate) abs_zr: bool,
    pub(crate) abs_zi: bool,
    pub(crate) abs_out: bool,
    pub(crate) abs_diff: bool,
    pub(crate) use_neg_sub: bool,
    pub(crate) step_i: i32,
    pub(crate) step_r: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct FlatRepeatKernel {
    pub(crate) invariant_loads: Vec<(RegId, u16, RegType)>,
    pub(crate) state_in_locals: Vec<(u16, RegType)>,
    pub(crate) state_out_locals: Vec<(u16, RegType)>,
    pub(crate) final_extra_locals: Vec<(u16, RegType, RegId)>,
    pub(crate) ops: Vec<FlatOp>,
    pub(crate) merges: Vec<FlatMerge>,
    pub(crate) guard_exit: Option<GuardExit>,
    pub(crate) brent_real_locals: Vec<u16>,
    pub(crate) brent_int_locals: Vec<u16>,
    pub(crate) brent_bool_locals: Vec<u16>,
    /// Parallel to `lp.linear_counters`: local `(reg_idx, ty)` of each linear counter.
    pub(crate) linear_counter_locals: Vec<(u16, RegType)>,
    /// Optional zero-dispatch 2D quadratic escape-time fast plan.
    pub(crate) escape2d_plan: Option<Escape2DPlan>,
}

// ============================================================================
// Compiler: Lower SSA `RepeatLoop` -> `FlatRepeatKernel`
// ============================================================================

#[derive(Hash, PartialEq, Eq, Clone, Copy)]
enum CseKey {
    ConstR(u64),
    ConstI(i32),
    ConstB(bool),
    AddR(u16, u16),
    SubR(u16, u16),
    MulR(u16, u16),
    NegR(u16),
    NegSubR(u16, u16),
    AbsR(u16),
    SinDeg(u16),
    CosDeg(u16),
    EqR(u16, u16),
    NeR(u16, u16),
    LtR(u16, u16),
    LeR(u16, u16),
    GtR(u16, u16),
    GeR(u16, u16),
    BoolAnd(u16, u16),
    BoolOr(u16, u16),
    BoolXor(u16, u16),
    BoolNot(u16),
}

struct FlatBuilder<'a> {
    reg_types: &'a [RegType],
    reg_to_local: HashMap<RegId, (u16, RegType)>,
    num_rregs: usize,
    num_iregs: usize,
    num_bregs: usize,
    ops: Vec<FlatOp>,
    merges: Vec<FlatMerge>,
    /// Pure SSA definitions in `lp.body` (for pattern recognition before emitting).
    ssa_defs: HashMap<RegId, RegOp>,
    /// Global use counts across `lp.body`, `state_out_regs`, and `final_extras`.
    use_counts: HashMap<RegId, usize>,
    /// Single-use registers absorbed into fused ops (`TrigMulCmp`, `*ConstR`, `MulAddR`, etc.).
    absorbed: HashMap<RegId, bool>,
}

impl<'a> FlatBuilder<'a> {
    fn alloc_local(&mut self, r: RegId) -> Option<(u16, RegType)> {
        if let Some(&loc) = self.reg_to_local.get(&r) {
            return Some(loc);
        }
        let ty = *self.reg_types.get(r as usize)?;
        match ty {
            RegType::Real => {
                if self.num_rregs >= MAX_FLAT_REAL_REGS {
                    return None;
                }
                let id = self.num_rregs as u16;
                self.num_rregs += 1;
                self.reg_to_local.insert(r, (id, RegType::Real));
                Some((id, RegType::Real))
            }
            RegType::Int => {
                if self.num_iregs >= MAX_FLAT_INT_REGS {
                    return None;
                }
                let id = self.num_iregs as u16;
                self.num_iregs += 1;
                self.reg_to_local.insert(r, (id, RegType::Int));
                Some((id, RegType::Int))
            }
            RegType::Bool => {
                if self.num_bregs >= MAX_FLAT_BOOL_REGS {
                    return None;
                }
                let id = self.num_bregs as u16;
                self.num_bregs += 1;
                self.reg_to_local.insert(r, (id, RegType::Bool));
                Some((id, RegType::Bool))
            }
        }
    }

    fn get_r(&self, r: RegId) -> Option<u16> {
        let &(id, ty) = self.reg_to_local.get(&r)?;
        (ty == RegType::Real).then_some(id)
    }

    fn get_i(&self, r: RegId) -> Option<u16> {
        let &(id, ty) = self.reg_to_local.get(&r)?;
        (ty == RegType::Int).then_some(id)
    }

    fn get_b(&self, r: RegId) -> Option<u16> {
        let &(id, ty) = self.reg_to_local.get(&r)?;
        (ty == RegType::Bool).then_some(id)
    }

    fn is_single_use(&self, r: RegId) -> bool {
        self.use_counts.get(&r).copied() == Some(1)
    }

    fn const_real_of(&self, r: RegId) -> Option<f64> {
        match self.ssa_defs.get(&r) {
            Some(RegOp::ConstReal(v)) => Some(*v),
            _ => None,
        }
    }

    /// Scans a flat statement slice (and nested branches) to mark single-use intermediates that
    /// will be absorbed into `TrigMulCmp` or fused arithmetic/constant ops.
    fn plan_fusions(&mut self, stmts: &[Stmt]) {
        // Track which registers are defined in THIS straight-line block so we only fuse across
        // ops within the same block (never hoisting an op out of or into a branch!).
        let mut block_defs: HashMap<RegId, RegOp> = HashMap::new();
        for stmt in stmts {
            match stmt {
                Stmt::Op { dst, op } => {
                    block_defs.insert(*dst, *op);
                }
                Stmt::IfElse {
                    then_body,
                    else_body,
                    ..
                } => {
                    self.plan_fusions(then_body);
                    self.plan_fusions(else_body);
                }
                _ => {}
            }
        }

        // Identify fusions in reverse order (consumers before producers) so outer fusions win!
        for stmt in stmts.iter().rev() {
            let Stmt::Op { dst, op } = stmt else {
                continue;
            };
            if self.absorbed.contains_key(dst) {
                continue;
            }
            // 1. Try `TrigMulCmp` absorption!
            if let Some(absorbed_list) = self.match_trig_mul_cmp(*op, &block_defs) {
                for r in absorbed_list {
                    self.absorbed.insert(r, true);
                }
                continue;
            }
            // 2. Try `MulMulConstAddR`: `AddR(MulR(MulR(a, b), Const(k)), c)`
            if let RegOp::AddR(x, y) = *op {
                if self.try_mark_mul_mul_const_add(x, &block_defs) {
                    continue;
                }
                if self.try_mark_mul_mul_const_add(y, &block_defs) {
                    continue;
                }
                // 3. Try `NegSubAddR`: `AddR(NegSubR(a, b), c)`
                if self.is_single_use(x)
                    && matches!(block_defs.get(&x), Some(RegOp::NegSubR(_, _)))
                    && !self.absorbed.contains_key(&x)
                {
                    self.absorbed.insert(x, true);
                    continue;
                }
                if self.is_single_use(y)
                    && matches!(block_defs.get(&y), Some(RegOp::NegSubR(_, _)))
                    && !self.absorbed.contains_key(&y)
                {
                    self.absorbed.insert(y, true);
                    continue;
                }
                // 4. Try `SubAddR`: `AddR(SubR(a, b), c)`
                if self.is_single_use(x)
                    && matches!(block_defs.get(&x), Some(RegOp::SubR(_, _)))
                    && !self.absorbed.contains_key(&x)
                {
                    self.absorbed.insert(x, true);
                    continue;
                }
                if self.is_single_use(y)
                    && matches!(block_defs.get(&y), Some(RegOp::SubR(_, _)))
                    && !self.absorbed.contains_key(&y)
                {
                    self.absorbed.insert(y, true);
                    continue;
                }
                // 4b. Try `AbsSubAddR`: `AddR(AbsR(SubR(a, b) | NegSubR(a, b)), c)`
                if self.try_mark_abs_sub_add(x, &block_defs) {
                    continue;
                }
                if self.try_mark_abs_sub_add(y, &block_defs) {
                    continue;
                }
                // 5. Try `MulConstAddR` or `MulAddR`: `AddR(MulR(a, b), c)`
                if self.try_mark_mul_add(x, &block_defs) {
                    continue;
                }
                if self.try_mark_mul_add(y, &block_defs) {
                    continue;
                }
                // 6. Single-use ConstReal in `AddConstR`
                if self.is_single_use(y) && matches!(block_defs.get(&y), Some(RegOp::ConstReal(_)))
                {
                    self.absorbed.insert(y, true);
                    continue;
                }
                if self.is_single_use(x) && matches!(block_defs.get(&x), Some(RegOp::ConstReal(_)))
                {
                    self.absorbed.insert(x, true);
                    continue;
                }
            }
            // 7. Single-use ConstReal in `SubR`, `MulR`, `LtR`, `LeR`, `GtR`, `GeR`
            match *op {
                RegOp::SubR(a, b) => {
                    if self.is_single_use(b)
                        && matches!(block_defs.get(&b), Some(RegOp::ConstReal(_)))
                    {
                        self.absorbed.insert(b, true);
                    } else if self.is_single_use(a)
                        && matches!(block_defs.get(&a), Some(RegOp::ConstReal(_)))
                    {
                        self.absorbed.insert(a, true);
                    }
                }
                RegOp::MulR(a, b) => {
                    if self.is_single_use(b)
                        && matches!(block_defs.get(&b), Some(RegOp::ConstReal(_)))
                    {
                        self.absorbed.insert(b, true);
                    } else if self.is_single_use(a)
                        && matches!(block_defs.get(&a), Some(RegOp::ConstReal(_)))
                    {
                        self.absorbed.insert(a, true);
                    }
                }
                RegOp::LtR(a, b) | RegOp::LeR(a, b) | RegOp::GtR(a, b) | RegOp::GeR(a, b) => {
                    if self.is_single_use(b)
                        && matches!(block_defs.get(&b), Some(RegOp::ConstReal(_)))
                    {
                        self.absorbed.insert(b, true);
                    } else if self.is_single_use(a)
                        && matches!(block_defs.get(&a), Some(RegOp::ConstReal(_)))
                    {
                        self.absorbed.insert(a, true);
                    }
                }
                _ => {}
            }
        }
    }

    fn try_mark_mul_mul_const_add(
        &mut self,
        mul_outer: RegId,
        block_defs: &HashMap<RegId, RegOp>,
    ) -> bool {
        if !self.is_single_use(mul_outer) || self.absorbed.contains_key(&mul_outer) {
            return false;
        }
        let Some(&RegOp::MulR(m1, m2)) = block_defs.get(&mul_outer) else {
            return false;
        };
        let (inner_mul, const_r) = if matches!(block_defs.get(&m2), Some(RegOp::ConstReal(_)))
            && self.is_single_use(m1)
        {
            (m1, m2)
        } else if matches!(block_defs.get(&m1), Some(RegOp::ConstReal(_))) && self.is_single_use(m2)
        {
            (m2, m1)
        } else {
            return false;
        };
        if self.absorbed.contains_key(&inner_mul) {
            return false;
        }
        if matches!(block_defs.get(&inner_mul), Some(RegOp::MulR(_, _))) {
            self.absorbed.insert(mul_outer, true);
            self.absorbed.insert(inner_mul, true);
            if self.is_single_use(const_r) {
                self.absorbed.insert(const_r, true);
            }
            return true;
        }
        false
    }

    fn try_mark_abs_sub_add(&mut self, abs_r: RegId, block_defs: &HashMap<RegId, RegOp>) -> bool {
        if !self.is_single_use(abs_r) || self.absorbed.contains_key(&abs_r) {
            return false;
        }
        let Some(&RegOp::AbsR(sub_r)) = block_defs.get(&abs_r) else {
            return false;
        };
        if !self.is_single_use(sub_r) || self.absorbed.contains_key(&sub_r) {
            return false;
        }
        if matches!(
            block_defs.get(&sub_r),
            Some(RegOp::SubR(_, _) | RegOp::NegSubR(_, _))
        ) {
            self.absorbed.insert(abs_r, true);
            self.absorbed.insert(sub_r, true);
            return true;
        }
        false
    }

    fn try_mark_mul_add(&mut self, mul_r: RegId, block_defs: &HashMap<RegId, RegOp>) -> bool {
        if !self.is_single_use(mul_r) || self.absorbed.contains_key(&mul_r) {
            return false;
        }
        let Some(&RegOp::MulR(a, b)) = block_defs.get(&mul_r) else {
            return false;
        };
        self.absorbed.insert(mul_r, true);
        if self.is_single_use(b) && matches!(block_defs.get(&b), Some(RegOp::ConstReal(_))) {
            self.absorbed.insert(b, true);
        } else if self.is_single_use(a) && matches!(block_defs.get(&a), Some(RegOp::ConstReal(_))) {
            self.absorbed.insert(a, true);
        }
        true
    }

    /// Checks if `op` is a comparison against `MulR(..., SinDeg|CosDeg)` (optionally wrapped in `AbsR`)
    /// and returns the list of absorbed single-use registers!
    fn match_trig_mul_cmp(
        &self,
        op: RegOp,
        block_defs: &HashMap<RegId, RegOp>,
    ) -> Option<Vec<RegId>> {
        let (lhs, rhs, _) = match op {
            RegOp::LtR(a, b) => (a, b, RealCmpOp::Lt),
            RegOp::LeR(a, b) => (a, b, RealCmpOp::Le),
            RegOp::GtR(a, b) => (a, b, RealCmpOp::Gt),
            RegOp::GeR(a, b) => (a, b, RealCmpOp::Ge),
            _ => return None,
        };
        for (prod_cand, thresh_cand) in [(lhs, rhs), (rhs, lhs)] {
            if let Some(mut list) = self.match_trig_prod_expr(prod_cand, block_defs) {
                if self.is_single_use(thresh_cand)
                    && matches!(block_defs.get(&thresh_cand), Some(RegOp::ConstReal(_)))
                {
                    list.push(thresh_cand);
                }
                return Some(list);
            }
        }
        None
    }

    fn match_trig_prod_expr(
        &self,
        r: RegId,
        block_defs: &HashMap<RegId, RegOp>,
    ) -> Option<Vec<RegId>> {
        if !self.is_single_use(r) || self.absorbed.contains_key(&r) {
            return None;
        }
        let mut list = Vec::new();
        let mul_r = match block_defs.get(&r)? {
            RegOp::AbsR(inner) => {
                if !self.is_single_use(*inner) || self.absorbed.contains_key(inner) {
                    return None;
                }
                list.push(r);
                *inner
            }
            RegOp::MulR(_, _) => r,
            _ => return None,
        };
        let &RegOp::MulR(a, b) = block_defs.get(&mul_r)? else {
            return None;
        };
        let a_trig = self.single_use_trig(a, block_defs);
        let b_trig = self.single_use_trig(b, block_defs);
        if a_trig.is_none() && b_trig.is_none() {
            return None;
        }
        list.push(mul_r);
        if a_trig.is_some() {
            list.push(a);
        }
        if b_trig.is_some() {
            list.push(b);
        }
        Some(list)
    }

    fn single_use_trig(
        &self,
        r: RegId,
        block_defs: &HashMap<RegId, RegOp>,
    ) -> Option<(RegId, TrigKind)> {
        if !self.is_single_use(r) || self.absorbed.contains_key(&r) {
            return None;
        }
        match block_defs.get(&r)? {
            RegOp::SinDeg(arg) => Some((*arg, TrigKind::Sin)),
            RegOp::CosDeg(arg) => Some((*arg, TrigKind::Cos)),
            _ => None,
        }
    }

    fn lower_stmts(&mut self, stmts: &[Stmt], cse: &mut HashMap<CseKey, u16>) -> Option<()> {
        let mut block_defs: HashMap<RegId, RegOp> = HashMap::new();
        for stmt in stmts {
            if let Stmt::Op { dst, op } = stmt {
                block_defs.insert(*dst, *op);
            }
        }

        for stmt in stmts {
            match stmt {
                Stmt::Op { dst, op } => {
                    if self.absorbed.contains_key(dst) {
                        continue;
                    }
                    self.lower_op(*dst, *op, &block_defs, cse)?;
                }
                Stmt::IfElse {
                    cond,
                    then_body,
                    else_body,
                    merges,
                    ..
                } => {
                    let cond_b = self.get_b(*cond)?;
                    let branch_idx = self.ops.len();
                    // Placeholder Branch op, patched after lowering children.
                    self.ops.push(FlatOp::Branch {
                        cond: cond_b,
                        then_len: 0,
                        else_len: 0,
                        merges_start: 0,
                        merges_len: 0,
                    });

                    let mut then_cse = cse.clone();
                    let then_start = self.ops.len();
                    self.lower_stmts(then_body, &mut then_cse)?;
                    let then_len = self.ops.len() - then_start;

                    let mut else_cse = cse.clone();
                    let else_start = self.ops.len();
                    self.lower_stmts(else_body, &mut else_cse)?;
                    let else_len = self.ops.len() - else_start;

                    let merges_start = self.merges.len();
                    for &(t, e, d) in merges {
                        let (tl, tty) = *self.reg_to_local.get(&t)?;
                        let (el, ety) = *self.reg_to_local.get(&e)?;
                        if tty != ety {
                            return None;
                        }
                        let (dl, dty) = self.alloc_local(d)?;
                        if dty != tty {
                            return None;
                        }
                        self.merges.push(FlatMerge {
                            then_src: tl,
                            else_src: el,
                            dst: dl,
                            ty: dty,
                        });
                    }
                    let merges_len = self.merges.len() - merges_start;
                    if then_len > u16::MAX as usize
                        || else_len > u16::MAX as usize
                        || merges_start > u16::MAX as usize
                        || merges_len > u16::MAX as usize
                    {
                        return None;
                    }
                    self.ops[branch_idx] = FlatOp::Branch {
                        cond: cond_b,
                        then_len: then_len as u16,
                        else_len: else_len as u16,
                        merges_start: merges_start as u16,
                        merges_len: merges_len as u16,
                    };
                }
                Stmt::RepeatLoop(_) | Stmt::ParamLoop(_) => return None,
            }
        }
        Some(())
    }

    fn lower_op(
        &mut self,
        dst: RegId,
        op: RegOp,
        block_defs: &HashMap<RegId, RegOp>,
        cse: &mut HashMap<CseKey, u16>,
    ) -> Option<()> {
        // 1. Check `TrigMulCmp` fusion!
        if let Some(flat) = self.try_emit_trig_mul_cmp(dst, op, block_defs)? {
            self.ops.push(flat);
            return Some(());
        }

        // 2. Check fused `AddR` superinstructions!
        if let RegOp::AddR(x, y) = op {
            if let Some(flat) = self.try_emit_fused_add(dst, x, y, block_defs)? {
                self.ops.push(flat);
                return Some(());
            }
            if let Some(flat) = self.try_emit_fused_add(dst, y, x, block_defs)? {
                self.ops.push(flat);
                return Some(());
            }
            if self.absorbed.contains_key(&y)
                && let Some(c) = self.const_real_of(y)
            {
                let a = self.get_r(x)?;
                let (d, _) = self.alloc_local(dst)?;
                self.ops.push(FlatOp::AddConstR { dst: d, a, c });
                return Some(());
            }
            if self.absorbed.contains_key(&x)
                && let Some(c) = self.const_real_of(x)
            {
                let a = self.get_r(y)?;
                let (d, _) = self.alloc_local(dst)?;
                self.ops.push(FlatOp::AddConstR { dst: d, a, c });
                return Some(());
            }
        }

        // 3. Check absorbed constant operands on `SubR`, `MulR`, comparisons!
        match op {
            RegOp::SubR(a, b) => {
                if self.absorbed.contains_key(&b)
                    && let Some(c) = self.const_real_of(b)
                {
                    let la = self.get_r(a)?;
                    let (d, _) = self.alloc_local(dst)?;
                    self.ops.push(FlatOp::SubConstR { dst: d, a: la, c });
                    return Some(());
                }
                if self.absorbed.contains_key(&a)
                    && let Some(c) = self.const_real_of(a)
                {
                    let lb = self.get_r(b)?;
                    let (d, _) = self.alloc_local(dst)?;
                    self.ops.push(FlatOp::ConstSubR { dst: d, c, b: lb });
                    return Some(());
                }
            }
            RegOp::MulR(a, b) => {
                if self.absorbed.contains_key(&b)
                    && let Some(c) = self.const_real_of(b)
                {
                    let la = self.get_r(a)?;
                    let (d, _) = self.alloc_local(dst)?;
                    self.ops.push(FlatOp::MulConstR { dst: d, a: la, c });
                    return Some(());
                }
                if self.absorbed.contains_key(&a)
                    && let Some(c) = self.const_real_of(a)
                {
                    let lb = self.get_r(b)?;
                    let (d, _) = self.alloc_local(dst)?;
                    self.ops.push(FlatOp::MulConstR { dst: d, a: lb, c });
                    return Some(());
                }
            }
            RegOp::LtR(a, b) | RegOp::LeR(a, b) | RegOp::GtR(a, b) | RegOp::GeR(a, b) => {
                let cmp = match op {
                    RegOp::LtR(_, _) => RealCmpOp::Lt,
                    RegOp::LeR(_, _) => RealCmpOp::Le,
                    RegOp::GtR(_, _) => RealCmpOp::Gt,
                    _ => RealCmpOp::Ge,
                };
                if self.absorbed.contains_key(&b)
                    && let Some(c) = self.const_real_of(b)
                {
                    let la = self.get_r(a)?;
                    let (d, _) = self.alloc_local(dst)?;
                    self.ops.push(match cmp {
                        RealCmpOp::Lt => FlatOp::LtConstR { dst: d, a: la, c },
                        RealCmpOp::Le => FlatOp::LeConstR { dst: d, a: la, c },
                        RealCmpOp::Gt => FlatOp::GtConstR { dst: d, a: la, c },
                        RealCmpOp::Ge => FlatOp::GeConstR { dst: d, a: la, c },
                    });
                    return Some(());
                }
                if self.absorbed.contains_key(&a)
                    && let Some(c) = self.const_real_of(a)
                {
                    let lb = self.get_r(b)?;
                    let (d, _) = self.alloc_local(dst)?;
                    self.ops.push(match cmp.flip() {
                        RealCmpOp::Lt => FlatOp::LtConstR { dst: d, a: lb, c },
                        RealCmpOp::Le => FlatOp::LeConstR { dst: d, a: lb, c },
                        RealCmpOp::Gt => FlatOp::GtConstR { dst: d, a: lb, c },
                        RealCmpOp::Ge => FlatOp::GeConstR { dst: d, a: lb, c },
                    });
                    return Some(());
                }
            }
            _ => {}
        }

        // 4. Dominator-scoped CSE for standard pure ops!
        if let Some(key) = self.make_cse_key(op)
            && let Some(&existing) = cse.get(&key)
        {
            let ty = self.reg_types[dst as usize];
            self.reg_to_local.insert(dst, (existing, ty));
            return Some(());
        }

        // 5. Standard op lowering!
        let flat = match op {
            RegOp::ConstReal(val) => {
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::ConstR(val.to_bits()), d);
                FlatOp::ConstR { dst: d, val }
            }
            RegOp::ConstInt(val) => {
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::ConstI(val), d);
                FlatOp::ConstI { dst: d, val }
            }
            RegOp::ConstBool(val) => {
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::ConstB(val), d);
                FlatOp::ConstB { dst: d, val }
            }
            RegOp::Move(a) => {
                let &(src, ty) = self.reg_to_local.get(&a)?;
                // Pure SSA alias — zero move instruction needed!
                self.reg_to_local.insert(dst, (src, ty));
                return Some(());
            }
            RegOp::IntToReal(a) => {
                let la = self.get_i(a)?;
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::IntToReal { dst: d, a: la }
            }
            RegOp::AddIGuard(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::AddIGuard {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::AddIExact(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::AddIExact {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::SubIGuard(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::SubIGuard {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::SubIExact(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::SubIExact {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::MulIGuard(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::MulIGuard {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::MulIExact(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::MulIExact {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::BinConstIGuard { kind, a, imm } => {
                let la = self.get_i(a)?;
                let (d, _) = self.alloc_local(dst)?;
                match kind {
                    VarBinOpKind::AddI => FlatOp::AddConstIGuard {
                        dst: d,
                        a: la,
                        c: imm,
                    },
                    VarBinOpKind::SubI => FlatOp::SubConstIGuard {
                        dst: d,
                        a: la,
                        c: imm,
                    },
                    _ => return None,
                }
            }
            RegOp::BinConstIExact { kind, a, imm } => {
                let la = self.get_i(a)?;
                let (d, _) = self.alloc_local(dst)?;
                match kind {
                    VarBinOpKind::AddI => FlatOp::AddConstIExact {
                        dst: d,
                        a: la,
                        c: imm,
                    },
                    VarBinOpKind::SubI => FlatOp::SubConstIExact {
                        dst: d,
                        a: la,
                        c: imm,
                    },
                    _ => return None,
                }
            }
            RegOp::BitAnd(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::BitAndI {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::BitOr(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::BitOrI {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::BitXor(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::BitXorI {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::EqI(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::EqI {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::NeI(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::NeI {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::LtI(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::LtI {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::LeI(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::LeI {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::GtI(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::GtI {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::GeI(a, b) => {
                let (la, lb) = (self.get_i(a)?, self.get_i(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::GeI {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::AddR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::AddR(la.min(lb), la.max(lb)), d);
                FlatOp::AddR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::SubR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::SubR(la, lb), d);
                FlatOp::SubR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::MulR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::MulR(la.min(lb), la.max(lb)), d);
                FlatOp::MulR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::DivR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::DivR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::NegR(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::NegR(la), d);
                FlatOp::NegR { dst: d, a: la }
            }
            RegOp::NegSubR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::NegSubR(la, lb), d);
                FlatOp::NegSubR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::AbsR(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::AbsR(la), d);
                FlatOp::AbsR { dst: d, a: la }
            }
            RegOp::SqrtR(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::SqrtR { dst: d, a: la }
            }
            RegOp::SinDeg(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::SinDeg(la), d);
                FlatOp::SinDeg { dst: d, a: la }
            }
            RegOp::CosDeg(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::CosDeg(la), d);
                FlatOp::CosDeg { dst: d, a: la }
            }
            RegOp::AtanDeg(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::AtanDeg {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::ExpR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::ExpR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::LnR(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::LnR { dst: d, a: la }
            }
            RegOp::LogR(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::LogR { dst: d, a: la }
            }
            RegOp::FloorR(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::FloorR { dst: d, a: la }
            }
            RegOp::CeilR(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::CeilR { dst: d, a: la }
            }
            RegOp::RoundR(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::RoundR { dst: d, a: la }
            }
            RegOp::TruncR(a) => {
                let la = self.get_r(a)?;
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::TruncR { dst: d, a: la }
            }
            RegOp::EqR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::EqR(la.min(lb), la.max(lb)), d);
                FlatOp::EqR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::NeR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::NeR(la.min(lb), la.max(lb)), d);
                FlatOp::NeR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::LtR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::LtR(la, lb), d);
                FlatOp::LtR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::LeR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::LeR(la, lb), d);
                FlatOp::LeR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::GtR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::GtR(la, lb), d);
                FlatOp::GtR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::GeR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::GeR(la, lb), d);
                FlatOp::GeR {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::BoolAnd(a, b) => {
                let (la, lb) = (self.get_b(a)?, self.get_b(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::BoolAnd(la.min(lb), la.max(lb)), d);
                FlatOp::BoolAnd {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::BoolOr(a, b) => {
                let (la, lb) = (self.get_b(a)?, self.get_b(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::BoolOr(la.min(lb), la.max(lb)), d);
                FlatOp::BoolOr {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::BoolXor(a, b) => {
                let (la, lb) = (self.get_b(a)?, self.get_b(b)?);
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::BoolXor(la.min(lb), la.max(lb)), d);
                FlatOp::BoolXor {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::BoolNot(a) => {
                let la = self.get_b(a)?;
                let (d, _) = self.alloc_local(dst)?;
                cse.insert(CseKey::BoolNot(la), d);
                FlatOp::BoolNot { dst: d, a: la }
            }
            RegOp::EqB(a, b) => {
                let (la, lb) = (self.get_b(a)?, self.get_b(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::EqB {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            RegOp::NeB(a, b) => {
                let (la, lb) = (self.get_b(a)?, self.get_b(b)?);
                let (d, _) = self.alloc_local(dst)?;
                FlatOp::NeB {
                    dst: d,
                    a: la,
                    b: lb,
                }
            }
            _ => return None,
        };
        self.ops.push(flat);
        Some(())
    }

    fn try_emit_trig_mul_cmp(
        &mut self,
        dst: RegId,
        op: RegOp,
        block_defs: &HashMap<RegId, RegOp>,
    ) -> Option<Option<FlatOp>> {
        let (lhs, rhs, base_cmp) = match op {
            RegOp::LtR(a, b) => (a, b, RealCmpOp::Lt),
            RegOp::LeR(a, b) => (a, b, RealCmpOp::Le),
            RegOp::GtR(a, b) => (a, b, RealCmpOp::Gt),
            RegOp::GeR(a, b) => (a, b, RealCmpOp::Ge),
            _ => return Some(None),
        };
        for (prod_r, thresh_r, cmp) in [(lhs, rhs, base_cmp), (rhs, lhs, base_cmp.flip())] {
            if !self.absorbed.contains_key(&prod_r) {
                continue;
            }
            let (abs_prod, mul_r) = match block_defs.get(&prod_r) {
                Some(&RegOp::AbsR(inner)) if self.absorbed.contains_key(&inner) => (true, inner),
                Some(&RegOp::MulR(_, _)) => (false, prod_r),
                _ => continue,
            };
            let Some(&RegOp::MulR(a, b)) = block_defs.get(&mul_r) else {
                continue;
            };
            let a_trig = if self.absorbed.contains_key(&a) {
                match block_defs.get(&a) {
                    Some(&RegOp::SinDeg(arg)) => Some((arg, TrigKind::Sin)),
                    Some(&RegOp::CosDeg(arg)) => Some((arg, TrigKind::Cos)),
                    _ => None,
                }
            } else {
                None
            };
            let b_trig = if self.absorbed.contains_key(&b) {
                match block_defs.get(&b) {
                    Some(&RegOp::SinDeg(arg)) => Some((arg, TrigKind::Sin)),
                    Some(&RegOp::CosDeg(arg)) => Some((arg, TrigKind::Cos)),
                    _ => None,
                }
            } else {
                None
            };

            let (x_src, x_trig, y_src, y_trig) = match (a_trig, b_trig) {
                (Some((xa, xt)), Some((yb, yt))) => (xa, xt, yb, yt),
                (None, Some((yb, yt))) => (a, TrigKind::None, yb, yt),
                (Some((xa, xt)), None) => (b, TrigKind::None, xa, xt),
                (None, None) => continue,
            };

            let x_reg = self.get_r(x_src)?;
            let y_reg = self.get_r(y_src)?;
            let (u_reg, u_const) = if self.absorbed.contains_key(&thresh_r)
                && let Some(c) = self.const_real_of(thresh_r)
            {
                (u16::MAX, c)
            } else {
                (self.get_r(thresh_r)?, 0.0)
            };
            let (d, _) = self.alloc_local(dst)?;
            return Some(Some(FlatOp::TrigMulCmp {
                dst: d,
                x_reg,
                x_trig,
                y_reg,
                y_trig,
                u_reg,
                u_const,
                cmp,
                abs_prod,
            }));
        }
        Some(None)
    }

    fn try_emit_fused_add(
        &mut self,
        dst: RegId,
        fused_side: RegId,
        other_side: RegId,
        block_defs: &HashMap<RegId, RegOp>,
    ) -> Option<Option<FlatOp>> {
        if !self.absorbed.contains_key(&fused_side) {
            return Some(None);
        }
        let Some(&def) = block_defs.get(&fused_side) else {
            return Some(None);
        };
        match def {
            RegOp::NegSubR(a, b) => {
                let (la, lb, lc) = (self.get_r(a)?, self.get_r(b)?, self.get_r(other_side)?);
                let (d, _) = self.alloc_local(dst)?;
                Some(Some(FlatOp::NegSubAddR {
                    dst: d,
                    a: la,
                    b: lb,
                    c: lc,
                }))
            }
            RegOp::SubR(a, b) => {
                let (la, lb, lc) = (self.get_r(a)?, self.get_r(b)?, self.get_r(other_side)?);
                let (d, _) = self.alloc_local(dst)?;
                Some(Some(FlatOp::SubAddR {
                    dst: d,
                    a: la,
                    b: lb,
                    c: lc,
                }))
            }
            RegOp::AbsR(sub_r) => {
                if self.absorbed.contains_key(&sub_r)
                    && let Some(&(RegOp::SubR(a, b) | RegOp::NegSubR(a, b))) =
                        block_defs.get(&sub_r)
                {
                    let (la, lb, lc) = (self.get_r(a)?, self.get_r(b)?, self.get_r(other_side)?);
                    let (d, _) = self.alloc_local(dst)?;
                    Some(Some(FlatOp::AbsSubAddR {
                        dst: d,
                        a: la,
                        b: lb,
                        c: lc,
                    }))
                } else {
                    Some(None)
                }
            }
            RegOp::MulR(m1, m2) => {
                // Check `MulMulConstAddR`: `((a * b) * k) + c`
                if self.absorbed.contains_key(&m1)
                    && let Some(&RegOp::MulR(a, b)) = block_defs.get(&m1)
                    && let Some(k) = self.const_real_of(m2)
                {
                    let (la, lb, lc) = (self.get_r(a)?, self.get_r(b)?, self.get_r(other_side)?);
                    let (d, _) = self.alloc_local(dst)?;
                    return Some(Some(FlatOp::MulMulConstAddR {
                        dst: d,
                        a: la,
                        b: lb,
                        k,
                        c: lc,
                    }));
                }
                if self.absorbed.contains_key(&m2)
                    && let Some(&RegOp::MulR(a, b)) = block_defs.get(&m2)
                    && let Some(k) = self.const_real_of(m1)
                {
                    let (la, lb, lc) = (self.get_r(a)?, self.get_r(b)?, self.get_r(other_side)?);
                    let (d, _) = self.alloc_local(dst)?;
                    return Some(Some(FlatOp::MulMulConstAddR {
                        dst: d,
                        a: la,
                        b: lb,
                        k,
                        c: lc,
                    }));
                }
                // Check `MulConstAddR`
                if self.absorbed.contains_key(&m2)
                    && let Some(k) = self.const_real_of(m2)
                {
                    let (la, lb) = (self.get_r(m1)?, self.get_r(other_side)?);
                    let (d, _) = self.alloc_local(dst)?;
                    return Some(Some(FlatOp::MulConstAddR {
                        dst: d,
                        a: la,
                        k,
                        b: lb,
                    }));
                }
                if self.absorbed.contains_key(&m1)
                    && let Some(k) = self.const_real_of(m1)
                {
                    let (la, lb) = (self.get_r(m2)?, self.get_r(other_side)?);
                    let (d, _) = self.alloc_local(dst)?;
                    return Some(Some(FlatOp::MulConstAddR {
                        dst: d,
                        a: la,
                        k,
                        b: lb,
                    }));
                }
                // General `MulAddR`: `(m1 * m2) + other_side`
                let (la, lb, lc) = (self.get_r(m1)?, self.get_r(m2)?, self.get_r(other_side)?);
                let (d, _) = self.alloc_local(dst)?;
                Some(Some(FlatOp::MulAddR {
                    dst: d,
                    a: la,
                    b: lb,
                    c: lc,
                }))
            }
            _ => Some(None),
        }
    }

    fn make_cse_key(&self, op: RegOp) -> Option<CseKey> {
        Some(match op {
            RegOp::ConstReal(v) => CseKey::ConstR(v.to_bits()),
            RegOp::ConstInt(v) => CseKey::ConstI(v),
            RegOp::ConstBool(v) => CseKey::ConstB(v),
            RegOp::AddR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                CseKey::AddR(la.min(lb), la.max(lb))
            }
            RegOp::SubR(a, b) => CseKey::SubR(self.get_r(a)?, self.get_r(b)?),
            RegOp::MulR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                CseKey::MulR(la.min(lb), la.max(lb))
            }
            RegOp::NegR(a) => CseKey::NegR(self.get_r(a)?),
            RegOp::NegSubR(a, b) => CseKey::NegSubR(self.get_r(a)?, self.get_r(b)?),
            RegOp::AbsR(a) => CseKey::AbsR(self.get_r(a)?),
            RegOp::SinDeg(a) => CseKey::SinDeg(self.get_r(a)?),
            RegOp::CosDeg(a) => CseKey::CosDeg(self.get_r(a)?),
            RegOp::EqR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                CseKey::EqR(la.min(lb), la.max(lb))
            }
            RegOp::NeR(a, b) => {
                let (la, lb) = (self.get_r(a)?, self.get_r(b)?);
                CseKey::NeR(la.min(lb), la.max(lb))
            }
            RegOp::LtR(a, b) => CseKey::LtR(self.get_r(a)?, self.get_r(b)?),
            RegOp::LeR(a, b) => CseKey::LeR(self.get_r(a)?, self.get_r(b)?),
            RegOp::GtR(a, b) => CseKey::GtR(self.get_r(a)?, self.get_r(b)?),
            RegOp::GeR(a, b) => CseKey::GeR(self.get_r(a)?, self.get_r(b)?),
            RegOp::BoolAnd(a, b) => {
                let (la, lb) = (self.get_b(a)?, self.get_b(b)?);
                CseKey::BoolAnd(la.min(lb), la.max(lb))
            }
            RegOp::BoolOr(a, b) => {
                let (la, lb) = (self.get_b(a)?, self.get_b(b)?);
                CseKey::BoolOr(la.min(lb), la.max(lb))
            }
            RegOp::BoolXor(a, b) => {
                let (la, lb) = (self.get_b(a)?, self.get_b(b)?);
                CseKey::BoolXor(la.min(lb), la.max(lb))
            }
            RegOp::BoolNot(a) => CseKey::BoolNot(self.get_b(a)?),
            _ => return None,
        })
    }
}

fn collect_ssa_and_uses(
    stmts: &[Stmt],
    defs: &mut HashMap<RegId, RegOp>,
    body_defined: &mut HashMap<RegId, bool>,
    uses: &mut HashMap<RegId, usize>,
    ext_reads: &mut Vec<RegId>,
) -> bool {
    for stmt in stmts {
        match stmt {
            Stmt::Op { dst, op } => {
                let (a, b) = op.operands();
                for r in [a, b].into_iter().flatten() {
                    *uses.entry(r).or_insert(0) += 1;
                    if !body_defined.contains_key(&r) {
                        ext_reads.push(r);
                    }
                }
                defs.insert(*dst, *op);
                body_defined.insert(*dst, true);
            }
            Stmt::IfElse {
                cond,
                then_body,
                else_body,
                merges,
                ..
            } => {
                *uses.entry(*cond).or_insert(0) += 1;
                if !body_defined.contains_key(cond) {
                    ext_reads.push(*cond);
                }
                if !collect_ssa_and_uses(then_body, defs, body_defined, uses, ext_reads) {
                    return false;
                }
                if !collect_ssa_and_uses(else_body, defs, body_defined, uses, ext_reads) {
                    return false;
                }
                for &(t, e, d) in merges {
                    *uses.entry(t).or_insert(0) += 1;
                    *uses.entry(e).or_insert(0) += 1;
                    if !body_defined.contains_key(&t) {
                        ext_reads.push(t);
                    }
                    if !body_defined.contains_key(&e) {
                        ext_reads.push(e);
                    }
                    body_defined.insert(d, true);
                }
            }
            Stmt::RepeatLoop(_) | Stmt::ParamLoop(_) => return false,
        }
    }
    true
}

/// Checks if `lp.body` ends with an outer `IfElse` whose empty branch is identity on ALL state slots!
fn detect_guard_exit(
    lp: &RepeatLoop,
    ssa_defs: &HashMap<RegId, RegOp>,
) -> Option<(usize, RegId, bool)> {
    if !lp.final_extras.is_empty() || lp.body.is_empty() {
        return None;
    }
    let last_idx = lp.body.len() - 1;
    // All statements before `last_idx` must be straight-line `Stmt::Op`.
    if !lp.body[..last_idx]
        .iter()
        .all(|s| matches!(s, Stmt::Op { .. }))
    {
        return None;
    }
    let Stmt::IfElse {
        cond,
        then_body,
        else_body,
        merges,
        ..
    } = &lp.body[last_idx]
    else {
        return None;
    };

    let exit_on_false = if else_body.is_empty() && !then_body.is_empty() {
        true
    } else if then_body.is_empty() && !else_body.is_empty() {
        false
    } else {
        return None;
    };

    let resolve_ssa_move = |mut r: RegId| -> RegId {
        for _ in 0..8 {
            if let Some(&RegOp::Move(src)) = ssa_defs.get(&r) {
                r = src;
            } else {
                break;
            }
        }
        r
    };

    // Every state slot must be unchanged on the empty branch!
    for i in 0..lp.state_in_regs.len() {
        let s_in = lp.state_in_regs[i];
        let s_out = resolve_ssa_move(lp.state_out_regs[i]);
        if s_out == s_in {
            continue;
        }
        let merge = merges.iter().find(|&&(_, _, d)| d == s_out)?;
        let empty_src = resolve_ssa_move(if exit_on_false { merge.1 } else { merge.0 });
        if empty_src != s_in {
            return None;
        }
    }

    Some((last_idx, *cond, exit_on_false))
}

/// Compiles a `RepeatLoop` into a `FlatRepeatKernel` if all ops are supported and within limits.
pub(crate) fn try_build_flat_repeat_kernel(
    lp: &RepeatLoop,
    reg_types: &[RegType],
) -> Option<FlatRepeatKernel> {
    if lp.state_in_regs.len() > MAX_STATE_SLOTS {
        return None;
    }

    let mut ssa_defs = HashMap::new();
    let mut body_defined = HashMap::new();
    let mut use_counts = HashMap::new();
    let mut ext_reads = Vec::new();
    for &r in &lp.state_in_regs {
        body_defined.insert(r, true);
    }
    if !collect_ssa_and_uses(
        &lp.body,
        &mut ssa_defs,
        &mut body_defined,
        &mut use_counts,
        &mut ext_reads,
    ) {
        return None;
    }
    for &r in &lp.state_out_regs {
        *use_counts.entry(r).or_insert(0) += 1;
    }
    for &(b, _) in &lp.final_extras {
        *use_counts.entry(b).or_insert(0) += 1;
    }

    let guard_info = detect_guard_exit(lp, &ssa_defs);

    let mut builder = FlatBuilder {
        reg_types,
        reg_to_local: HashMap::new(),
        num_rregs: 0,
        num_iregs: 0,
        num_bregs: 0,
        ops: Vec::with_capacity(lp.body.len() * 2),
        merges: Vec::new(),
        ssa_defs,
        use_counts,
        absorbed: HashMap::new(),
    };

    // Allocate local slots for `state_in_regs` and loop-invariant external registers.
    let mut state_in_locals = Vec::with_capacity(lp.state_in_regs.len());
    for &r in &lp.state_in_regs {
        state_in_locals.push(builder.alloc_local(r)?);
    }
    let mut invariant_loads = Vec::new();
    for r in ext_reads {
        if !builder.reg_to_local.contains_key(&r) {
            let (loc, ty) = builder.alloc_local(r)?;
            invariant_loads.push((r, loc, ty));
        }
    }

    let mut cse = HashMap::new();
    let guard_exit = if let Some((if_idx, cond_r, exit_on_false)) = guard_info {
        // Plan fusions on guard prefix AND on the active branch separately!
        let Stmt::IfElse {
            then_body,
            else_body,
            merges,
            ..
        } = &lp.body[if_idx]
        else {
            return None;
        };
        let active_branch = if exit_on_false { then_body } else { else_body };

        builder.plan_fusions(&lp.body[..if_idx]);
        builder.plan_fusions(active_branch);

        builder.lower_stmts(&lp.body[..if_idx], &mut cse)?;
        let guard_prefix_end = builder.ops.len();
        let cond_breg = builder.get_b(cond_r)?;

        // Lower active branch directly (no outer `Branch` op needed!).
        builder.lower_stmts(active_branch, &mut cse)?;

        // Map each outer merge destination directly to its active-branch source!
        for &(t, e, d) in merges {
            let active_src = if exit_on_false { t } else { e };
            let loc = *builder.reg_to_local.get(&active_src)?;
            builder.reg_to_local.insert(d, loc);
        }

        Some(GuardExit {
            guard_prefix_end,
            cond_breg,
            exit_on_false,
        })
    } else {
        builder.plan_fusions(&lp.body);
        builder.lower_stmts(&lp.body, &mut cse)?;
        None
    };

    let mut state_out_locals = Vec::with_capacity(lp.state_out_regs.len());
    for &r in &lp.state_out_regs {
        state_out_locals.push(*builder.reg_to_local.get(&r)?);
    }

    let mut final_extra_locals = Vec::with_capacity(lp.final_extras.len());
    for &(b, ex) in &lp.final_extras {
        let (loc, ty) = *builder.reg_to_local.get(&b)?;
        final_extra_locals.push((loc, ty, ex));
    }

    let mut brent_real_locals = Vec::new();
    let mut brent_int_locals = Vec::new();
    let mut brent_bool_locals = Vec::new();
    for &slot in &lp.brent_state_slots {
        let (loc, ty) = state_in_locals[slot];
        match ty {
            RegType::Real => brent_real_locals.push(loc),
            RegType::Int => brent_int_locals.push(loc),
            RegType::Bool => brent_bool_locals.push(loc),
        }
    }

    let mut linear_counter_locals = Vec::with_capacity(lp.linear_counters.len());
    for lc in &lp.linear_counters {
        let (loc, ty) = state_in_locals[lc.slot_idx];
        if ty != lc.ty || ty == RegType::Bool {
            return None;
        }
        linear_counter_locals.push((loc, ty));
    }

    let mut kernel = FlatRepeatKernel {
        invariant_loads,
        state_in_locals,
        state_out_locals,
        final_extra_locals,
        ops: builder.ops,
        merges: builder.merges,
        guard_exit,
        brent_real_locals,
        brent_int_locals,
        brent_bool_locals,
        linear_counter_locals,
        escape2d_plan: None,
    };
    kernel.escape2d_plan = try_build_escape2d_plan(lp, &kernel);
    Some(kernel)
}

// Flat locals have one definition. Starting from the guard and state
// outputs, mark each definition reached while matching the recurrence.
// Prefix and body share the same operation indices.
#[derive(Clone, Copy)]
struct EscapeOps<'a> {
    ops: &'a [FlatOp],
    consumed: &'a [std::cell::Cell<bool>],
}

fn find_flat_rdef(ops: EscapeOps<'_>, r: u16) -> Option<FlatOp> {
    for (index, &op) in ops.ops.iter().enumerate().rev() {
        let dst = match op {
            FlatOp::ConstR { dst, .. }
            | FlatOp::IntToReal { dst, .. }
            | FlatOp::AddR { dst, .. }
            | FlatOp::AddConstR { dst, .. }
            | FlatOp::SubR { dst, .. }
            | FlatOp::SubConstR { dst, .. }
            | FlatOp::ConstSubR { dst, .. }
            | FlatOp::MulR { dst, .. }
            | FlatOp::MulConstR { dst, .. }
            | FlatOp::DivR { dst, .. }
            | FlatOp::NegR { dst, .. }
            | FlatOp::NegSubR { dst, .. }
            | FlatOp::AbsR { dst, .. }
            | FlatOp::SqrtR { dst, .. }
            | FlatOp::SinDeg { dst, .. }
            | FlatOp::CosDeg { dst, .. }
            | FlatOp::AtanDeg { dst, .. }
            | FlatOp::ExpR { dst, .. }
            | FlatOp::LnR { dst, .. }
            | FlatOp::LogR { dst, .. }
            | FlatOp::FloorR { dst, .. }
            | FlatOp::CeilR { dst, .. }
            | FlatOp::RoundR { dst, .. }
            | FlatOp::TruncR { dst, .. }
            | FlatOp::MulAddR { dst, .. }
            | FlatOp::MulConstAddR { dst, .. }
            | FlatOp::MulMulConstAddR { dst, .. }
            | FlatOp::NegSubAddR { dst, .. }
            | FlatOp::SubAddR { dst, .. }
            | FlatOp::AbsSubAddR { dst, .. } => Some(dst),
            _ => None,
        };
        if dst == Some(r) {
            ops.consumed[index].set(true);
            return Some(op);
        }
    }
    None
}

fn find_flat_idef(ops: EscapeOps<'_>, r: u16) -> Option<FlatOp> {
    for (index, &op) in ops.ops.iter().enumerate().rev() {
        let dst = match op {
            FlatOp::ConstI { dst, .. }
            | FlatOp::AddIGuard { dst, .. }
            | FlatOp::AddIExact { dst, .. }
            | FlatOp::AddConstIGuard { dst, .. }
            | FlatOp::AddConstIExact { dst, .. }
            | FlatOp::SubIGuard { dst, .. }
            | FlatOp::SubIExact { dst, .. }
            | FlatOp::SubConstIGuard { dst, .. }
            | FlatOp::SubConstIExact { dst, .. }
            | FlatOp::MulIGuard { dst, .. }
            | FlatOp::MulIExact { dst, .. }
            | FlatOp::BitAndI { dst, .. }
            | FlatOp::BitOrI { dst, .. }
            | FlatOp::BitXorI { dst, .. } => Some(dst),
            _ => None,
        };
        if dst == Some(r) {
            ops.consumed[index].set(true);
            return Some(op);
        }
    }
    None
}

fn find_flat_bdef(ops: EscapeOps<'_>, r: u16) -> Option<FlatOp> {
    for (index, &op) in ops.ops.iter().enumerate().rev() {
        let dst = match op {
            FlatOp::ConstB { dst, .. }
            | FlatOp::EqR { dst, .. }
            | FlatOp::NeR { dst, .. }
            | FlatOp::LtR { dst, .. }
            | FlatOp::LeR { dst, .. }
            | FlatOp::GtR { dst, .. }
            | FlatOp::GeR { dst, .. }
            | FlatOp::LtConstR { dst, .. }
            | FlatOp::LeConstR { dst, .. }
            | FlatOp::GtConstR { dst, .. }
            | FlatOp::GeConstR { dst, .. }
            | FlatOp::EqI { dst, .. }
            | FlatOp::NeI { dst, .. }
            | FlatOp::LtI { dst, .. }
            | FlatOp::LeI { dst, .. }
            | FlatOp::GtI { dst, .. }
            | FlatOp::GeI { dst, .. }
            | FlatOp::BoolAnd { dst, .. }
            | FlatOp::BoolOr { dst, .. }
            | FlatOp::BoolXor { dst, .. }
            | FlatOp::BoolNot { dst, .. }
            | FlatOp::EqB { dst, .. }
            | FlatOp::NeB { dst, .. }
            | FlatOp::TrigMulCmp { dst, .. } => Some(dst),
            _ => None,
        };
        if dst == Some(r) {
            ops.consumed[index].set(true);
            return Some(op);
        }
    }
    None
}

fn is_square_of(ops: EscapeOps<'_>, r: u16, x: u16) -> bool {
    matches!(find_flat_rdef(ops, r), Some(FlatOp::MulR { a, b, .. }) if a == x && b == x)
}

fn match_opt_abs(ops: EscapeOps<'_>, r: u16, target: u16) -> Option<bool> {
    if r == target {
        return Some(false);
    }
    if matches!(find_flat_rdef(ops, r), Some(FlatOp::AbsR { a, .. }) if a == target) {
        return Some(true);
    }
    None
}

fn try_build_escape2d_plan(lp: &RepeatLoop, kernel: &FlatRepeatKernel) -> Option<Escape2DPlan> {
    let g = kernel.guard_exit?;
    if !kernel.final_extra_locals.is_empty()
        || kernel
            .ops
            .iter()
            .any(|op| matches!(op, FlatOp::Branch { .. }))
        || lp.brent_state_slots.len() != 2
        || lp.linear_counters.len() > 1
        || lp.state_in_regs.len() != lp.brent_state_slots.len() + lp.linear_counters.len()
    {
        return None;
    }

    let s0_slot = lp.brent_state_slots[0];
    let s1_slot = lp.brent_state_slots[1];
    let (s0_in, s0_ty) = kernel.state_in_locals[s0_slot];
    let (s1_in, s1_ty) = kernel.state_in_locals[s1_slot];
    if s0_ty != RegType::Real || s1_ty != RegType::Real {
        return None;
    }

    let consumed = vec![std::cell::Cell::new(false); kernel.ops.len()];
    let prefix = EscapeOps {
        ops: &kernel.ops[..g.guard_prefix_end],
        consumed: &consumed,
    };
    let (sum_r, limit, inclusive) = match find_flat_bdef(prefix, g.cond_breg)? {
        FlatOp::LtConstR { a, c, .. } if g.exit_on_false => (a, c, false),
        FlatOp::LeConstR { a, c, .. } if g.exit_on_false => (a, c, true),
        FlatOp::GeConstR { a, c, .. } if !g.exit_on_false => (a, c, false),
        FlatOp::GtConstR { a, c, .. } if !g.exit_on_false => (a, c, true),
        _ => return None,
    };
    if !limit.is_finite() || limit <= 0.0 || limit >= 1e100 {
        return None;
    }

    // Verify guard computes `s0^2 + s1^2`!
    let guard_ok = match find_flat_rdef(prefix, sum_r)? {
        FlatOp::AddR { a, b, .. } => {
            (is_square_of(prefix, a, s0_in) && is_square_of(prefix, b, s1_in))
                || (is_square_of(prefix, a, s1_in) && is_square_of(prefix, b, s0_in))
        }
        FlatOp::MulAddR { a, b, c, .. } if a == b => {
            (a == s0_in && is_square_of(prefix, c, s1_in))
                || (a == s1_in && is_square_of(prefix, c, s0_in))
        }
        _ => false,
    };
    if !guard_ok {
        return None;
    }

    let is_inv_real = |loc: u16| -> bool {
        kernel
            .invariant_loads
            .iter()
            .any(|&(_, l, ty)| l == loc && ty == RegType::Real)
    };

    // Try both assignments of `(zr, zi)` to `(s0, s1)`.
    let all_ops = EscapeOps {
        ops: &kernel.ops,
        consumed: &consumed,
    };
    let mut matched_pair = None;
    for (zr_slot, zr_in, zr_out, zi_slot, zi_in, zi_out) in [
        (
            s0_slot,
            s0_in,
            kernel.state_out_locals[s0_slot].0,
            s1_slot,
            s1_in,
            kernel.state_out_locals[s1_slot].0,
        ),
        (
            s1_slot,
            s1_in,
            kernel.state_out_locals[s1_slot].0,
            s0_slot,
            s0_in,
            kernel.state_out_locals[s0_slot].0,
        ),
    ] {
        // Match `zr_out = (zr^2 - zi^2) + cx`, `(-(zi^2 - zr^2)) + cx`, or `|zr^2 - zi^2| + cx`
        let zr_match = match find_flat_rdef(all_ops, zr_out) {
            Some(FlatOp::AbsSubAddR { a, b, c, .. })
                if ((is_square_of(all_ops, a, zr_in) && is_square_of(all_ops, b, zi_in))
                    || (is_square_of(all_ops, a, zi_in) && is_square_of(all_ops, b, zr_in)))
                    && is_inv_real(c) =>
            {
                Some((c, false, true))
            }
            Some(FlatOp::SubAddR { a, b, c, .. })
                if is_square_of(all_ops, a, zr_in)
                    && is_square_of(all_ops, b, zi_in)
                    && is_inv_real(c) =>
            {
                Some((c, false, false))
            }
            Some(FlatOp::NegSubAddR { a, b, c, .. })
                if is_square_of(all_ops, a, zi_in)
                    && is_square_of(all_ops, b, zr_in)
                    && is_inv_real(c) =>
            {
                Some((c, true, false))
            }
            Some(FlatOp::AddR { a, b, .. }) => {
                let mut found = None;
                for (term_r, cx_r) in [(a, b), (b, a)] {
                    if !is_inv_real(cx_r) {
                        continue;
                    }
                    let (diff_r, abs_diff) = match find_flat_rdef(all_ops, term_r) {
                        Some(FlatOp::AbsR { a: inner, .. }) => (inner, true),
                        _ => (term_r, false),
                    };
                    match find_flat_rdef(all_ops, diff_r) {
                        Some(
                            FlatOp::SubR { a: sa, b: sb, .. }
                            | FlatOp::NegSubR { a: sa, b: sb, .. },
                        ) if abs_diff
                            && ((is_square_of(all_ops, sa, zr_in)
                                && is_square_of(all_ops, sb, zi_in))
                                || (is_square_of(all_ops, sa, zi_in)
                                    && is_square_of(all_ops, sb, zr_in))) =>
                        {
                            found = Some((cx_r, false, true));
                            break;
                        }
                        Some(FlatOp::SubR { a: sa, b: sb, .. })
                            if !abs_diff
                                && is_square_of(all_ops, sa, zr_in)
                                && is_square_of(all_ops, sb, zi_in) =>
                        {
                            found = Some((cx_r, false, false));
                            break;
                        }
                        Some(FlatOp::NegSubR { a: sa, b: sb, .. })
                            if !abs_diff
                                && is_square_of(all_ops, sa, zi_in)
                                && is_square_of(all_ops, sb, zr_in) =>
                        {
                            found = Some((cx_r, true, false));
                            break;
                        }
                        _ => {}
                    }
                }
                found
            }
            _ => None,
        };
        let Some((cx_local, use_neg_sub, abs_diff)) = zr_match else {
            continue;
        };

        // Match `zi_out = [abs_out]([abs_zr](zr) * [abs_zi](zi) * k) + cy`
        let match_cross_mul = |p1: u16, p2: u16| -> Option<(bool, bool)> {
            if let (Some(azr), Some(azi)) = (
                match_opt_abs(all_ops, p1, zr_in),
                match_opt_abs(all_ops, p2, zi_in),
            ) {
                return Some((azr, azi));
            }
            if let (Some(azr), Some(azi)) = (
                match_opt_abs(all_ops, p2, zr_in),
                match_opt_abs(all_ops, p1, zi_in),
            ) {
                return Some((azr, azi));
            }
            None
        };

        let zi_match = match find_flat_rdef(all_ops, zi_out) {
            Some(FlatOp::MulMulConstAddR { a, b, k, c, .. }) if is_inv_real(c) => {
                match_cross_mul(a, b).map(|(azr, azi)| (c, k, azr, azi, false))
            }
            Some(FlatOp::MulConstAddR { a, k, b, .. }) if is_inv_real(b) => {
                if let Some(FlatOp::MulR { a: p1, b: p2, .. }) = find_flat_rdef(all_ops, a) {
                    match_cross_mul(p1, p2).map(|(azr, azi)| (b, k, azr, azi, false))
                } else {
                    None
                }
            }
            Some(FlatOp::AddR { a, b, .. }) => {
                let mut found = None;
                for (term_r, cy_r) in [(a, b), (b, a)] {
                    if !is_inv_real(cy_r) {
                        continue;
                    }
                    let (inner_r, abs_out) = match find_flat_rdef(all_ops, term_r) {
                        Some(FlatOp::AbsR { a: inner, .. }) => (inner, true),
                        _ => (term_r, false),
                    };
                    let mul_k = match find_flat_rdef(all_ops, inner_r) {
                        Some(FlatOp::MulConstR { a: prod, c: k, .. }) => Some((prod, k)),
                        Some(FlatOp::MulR { a: x, b: y, .. }) => {
                            if let Some(FlatOp::ConstR { val: k, .. }) = find_flat_rdef(all_ops, y)
                            {
                                Some((x, k))
                            } else if let Some(FlatOp::ConstR { val: k, .. }) =
                                find_flat_rdef(all_ops, x)
                            {
                                Some((y, k))
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some((prod_r, k)) = mul_k
                        && let Some(FlatOp::MulR { a: p1, b: p2, .. }) =
                            find_flat_rdef(all_ops, prod_r)
                        && let Some((azr, azi)) = match_cross_mul(p1, p2)
                    {
                        found = Some((cy_r, k, azr, azi, abs_out));
                        break;
                    }
                }
                found
            }
            _ => None,
        };
        let Some((cy_local, k, abs_zr, abs_zi, abs_out)) = zi_match else {
            continue;
        };
        // Only the first radius check tests for infinity at runtime.
        // On every passing iteration |zr * zi| <= limit/2. Leave headroom
        // for the translation (<1e100) and squaring in the next guard.
        if !k.is_finite() || k.abs() >= 1e100 || limit * k.abs() > 1e150 {
            continue;
        }
        matched_pair = Some((
            zr_slot as u8,
            zi_slot as u8,
            cx_local,
            cy_local,
            k,
            abs_zr,
            abs_zi,
            abs_out,
            abs_diff,
            use_neg_sub,
        ));
        break;
    }

    let (zr_slot, zi_slot, cx_local, cy_local, k, abs_zr, abs_zi, abs_out, abs_diff, use_neg_sub) =
        matched_pair?;

    // Match optional linear counter `iter`!
    let mut iter_slot = None;
    let mut step_i = 0i32;
    let mut step_r = 0.0f64;
    if let Some(lc) = lp.linear_counters.first() {
        let slot = lc.slot_idx;
        let (in_loc, ty) = kernel.state_in_locals[slot];
        let (out_loc, _) = kernel.state_out_locals[slot];
        match ty {
            RegType::Int => {
                let s = match find_flat_idef(all_ops, out_loc)? {
                    FlatOp::AddConstIGuard { a, c, .. } | FlatOp::AddConstIExact { a, c, .. }
                        if a == in_loc =>
                    {
                        c
                    }
                    FlatOp::SubConstIGuard { a, c, .. } | FlatOp::SubConstIExact { a, c, .. }
                        if a == in_loc && c != i32::MIN =>
                    {
                        -c
                    }
                    _ => return None,
                };
                step_i = s;
                iter_slot = Some((slot as u8, RegType::Int));
            }
            RegType::Real => {
                let s = match find_flat_rdef(all_ops, out_loc)? {
                    FlatOp::AddConstR { a, c, .. } if a == in_loc => c,
                    FlatOp::SubConstR { a, c, .. } if a == in_loc => -c,
                    _ => return None,
                };
                if !s.is_finite() || s.fract() != 0.0 || s.abs() > 1e9 {
                    return None;
                }
                step_r = s;
                iter_slot = Some((slot as u8, RegType::Real));
            }
            RegType::Bool => return None,
        }
    }

    // A discarded result can still signal a domain error or overflow.
    // Fail closed on every unmatched operation except literal loads.
    if kernel.ops.iter().zip(&consumed).any(|(op, used)| {
        !used.get()
            && !matches!(
                op,
                FlatOp::ConstR { .. } | FlatOp::ConstI { .. } | FlatOp::ConstB { .. }
            )
    }) {
        return None;
    }

    Some(Escape2DPlan {
        zr_slot,
        zi_slot,
        iter_slot,
        cx_local,
        cy_local,
        limit,
        inclusive,
        k,
        abs_zr,
        abs_zi,
        abs_out,
        abs_diff,
        use_neg_sub,
        step_i,
        step_r,
    })
}

// ============================================================================
// Runtime Execution: Scalar Flat Kernel
// ============================================================================

#[inline(always)]
fn eval_trig_scalar(kind: TrigKind, v: f64) -> f64 {
    match kind {
        TrigKind::None => v,
        TrigKind::Sin => ps_sin(v),
        TrigKind::Cos => ps_cos(v),
    }
}

#[inline(always)]
fn eval_trig_x8_masked(kind: TrigKind, v: [f64; 8], mask: u8) -> [f64; 8] {
    match kind {
        TrigKind::None => v,
        TrigKind::Sin => {
            if mask == 0xFF || v.iter().all(|&x| x.abs() <= 1e12) {
                ps_sin_x8(v)
            } else {
                let safe = std::array::from_fn(|l| if (mask >> l) & 1 != 0 { v[l] } else { 0.0 });
                ps_sin_x8(safe)
            }
        }
        TrigKind::Cos => {
            if mask == 0xFF || v.iter().all(|&x| x.abs() <= 1e12) {
                ps_cos_x8(v)
            } else {
                let safe = std::array::from_fn(|l| if (mask >> l) & 1 != 0 { v[l] } else { 0.0 });
                ps_cos_x8(safe)
            }
        }
    }
}

/// Executes a slice of `FlatOp`s on a single scalar lane. Returns `Err(())` on domain/non-finite error.
#[inline]
fn exec_flat_ops_scalar(
    ops: &[FlatOp],
    merges: &[FlatMerge],
    rregs: &mut [f64; MAX_FLAT_REAL_REGS],
    iregs: &mut [i32; MAX_FLAT_INT_REGS],
    bregs: &mut [bool; MAX_FLAT_BOOL_REGS],
) -> Result<(), ()> {
    let mut pc = 0usize;
    let len = ops.len();
    while pc < len {
        match ops[pc] {
            FlatOp::ConstR { dst, val } => rregs[dst as usize] = val,
            FlatOp::ConstI { dst, val } => iregs[dst as usize] = val,
            FlatOp::ConstB { dst, val } => bregs[dst as usize] = val,
            FlatOp::IntToReal { dst, a } => rregs[dst as usize] = f64::from(iregs[a as usize]),
            FlatOp::AddIGuard { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize].checked_add(iregs[b as usize]).ok_or(())?;
            }
            FlatOp::AddIExact { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize].wrapping_add(iregs[b as usize]);
            }
            FlatOp::AddConstIGuard { dst, a, c } => {
                iregs[dst as usize] = iregs[a as usize].checked_add(c).ok_or(())?;
            }
            FlatOp::AddConstIExact { dst, a, c } => {
                iregs[dst as usize] = iregs[a as usize].wrapping_add(c);
            }
            FlatOp::SubIGuard { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize].checked_sub(iregs[b as usize]).ok_or(())?;
            }
            FlatOp::SubIExact { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize].wrapping_sub(iregs[b as usize]);
            }
            FlatOp::SubConstIGuard { dst, a, c } => {
                iregs[dst as usize] = iregs[a as usize].checked_sub(c).ok_or(())?;
            }
            FlatOp::SubConstIExact { dst, a, c } => {
                iregs[dst as usize] = iregs[a as usize].wrapping_sub(c);
            }
            FlatOp::MulIGuard { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize].checked_mul(iregs[b as usize]).ok_or(())?;
            }
            FlatOp::MulIExact { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize].wrapping_mul(iregs[b as usize]);
            }
            FlatOp::BitAndI { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize] & iregs[b as usize];
            }
            FlatOp::BitOrI { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize] | iregs[b as usize];
            }
            FlatOp::BitXorI { dst, a, b } => {
                iregs[dst as usize] = iregs[a as usize] ^ iregs[b as usize];
            }
            FlatOp::EqI { dst, a, b } => {
                bregs[dst as usize] = iregs[a as usize] == iregs[b as usize];
            }
            FlatOp::NeI { dst, a, b } => {
                bregs[dst as usize] = iregs[a as usize] != iregs[b as usize];
            }
            FlatOp::LtI { dst, a, b } => {
                bregs[dst as usize] = iregs[a as usize] < iregs[b as usize];
            }
            FlatOp::LeI { dst, a, b } => {
                bregs[dst as usize] = iregs[a as usize] <= iregs[b as usize];
            }
            FlatOp::GtI { dst, a, b } => {
                bregs[dst as usize] = iregs[a as usize] > iregs[b as usize];
            }
            FlatOp::GeI { dst, a, b } => {
                bregs[dst as usize] = iregs[a as usize] >= iregs[b as usize];
            }
            FlatOp::AddR { dst, a, b } => {
                let v = rregs[a as usize] + rregs[b as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::AddConstR { dst, a, c } => {
                let v = rregs[a as usize] + c;
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::SubR { dst, a, b } => {
                let v = rregs[a as usize] - rregs[b as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::SubConstR { dst, a, c } => {
                let v = rregs[a as usize] - c;
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::ConstSubR { dst, c, b } => {
                let v = c - rregs[b as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::MulR { dst, a, b } => {
                let v = rregs[a as usize] * rregs[b as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::MulConstR { dst, a, c } => {
                let v = rregs[a as usize] * c;
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::DivR { dst, a, b } => {
                let den = rregs[b as usize];
                if den == 0.0 {
                    return Err(());
                }
                let v = rregs[a as usize] / den;
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::NegR { dst, a } => rregs[dst as usize] = -rregs[a as usize],
            FlatOp::NegSubR { dst, a, b } => {
                let v = -(rregs[a as usize] - rregs[b as usize]);
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::AbsR { dst, a } => rregs[dst as usize] = rregs[a as usize].abs(),
            FlatOp::SqrtR { dst, a } => {
                let va = rregs[a as usize];
                if va < 0.0 {
                    return Err(());
                }
                rregs[dst as usize] = va.sqrt();
            }
            FlatOp::SinDeg { dst, a } => rregs[dst as usize] = ps_sin(rregs[a as usize]),
            FlatOp::CosDeg { dst, a } => rregs[dst as usize] = ps_cos(rregs[a as usize]),
            FlatOp::AtanDeg { dst, a, b } => {
                rregs[dst as usize] =
                    ps_atan(rregs[a as usize], rregs[b as usize]).map_err(|_| ())?;
            }
            FlatOp::ExpR { dst, a, b } => {
                rregs[dst as usize] =
                    safe_pow(rregs[a as usize], rregs[b as usize]).map_err(|_| ())?;
            }
            FlatOp::LnR { dst, a } => {
                let va = rregs[a as usize];
                if va <= 0.0 {
                    return Err(());
                }
                rregs[dst as usize] = va.ln();
            }
            FlatOp::LogR { dst, a } => {
                let va = rregs[a as usize];
                if va <= 0.0 {
                    return Err(());
                }
                rregs[dst as usize] = va.log10();
            }
            FlatOp::FloorR { dst, a } => rregs[dst as usize] = rregs[a as usize].floor(),
            FlatOp::CeilR { dst, a } => rregs[dst as usize] = rregs[a as usize].ceil(),
            FlatOp::RoundR { dst, a } => rregs[dst as usize] = ps_round(rregs[a as usize]),
            FlatOp::TruncR { dst, a } => rregs[dst as usize] = rregs[a as usize].trunc(),

            // Exact non-FMA fused ops!
            FlatOp::MulAddR { dst, a, b, c } => {
                let v = (rregs[a as usize] * rregs[b as usize]) + rregs[c as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::MulConstAddR { dst, a, k, b } => {
                let v = (rregs[a as usize] * k) + rregs[b as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::MulMulConstAddR { dst, a, b, k, c } => {
                let v = ((rregs[a as usize] * rregs[b as usize]) * k) + rregs[c as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::NegSubAddR { dst, a, b, c } => {
                let v = (-(rregs[a as usize] - rregs[b as usize])) + rregs[c as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::SubAddR { dst, a, b, c } => {
                let v = (rregs[a as usize] - rregs[b as usize]) + rregs[c as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }
            FlatOp::AbsSubAddR { dst, a, b, c } => {
                let v = (rregs[a as usize] - rregs[b as usize]).abs() + rregs[c as usize];
                if !v.is_finite() {
                    return Err(());
                }
                rregs[dst as usize] = v;
            }

            // Exact short-circuiting trig-product comparison!
            FlatOp::TrigMulCmp {
                dst,
                x_reg,
                x_trig,
                y_reg,
                y_trig,
                u_reg,
                u_const,
                cmp,
                abs_prod,
            } => {
                let t1 = eval_trig_scalar(x_trig, rregs[x_reg as usize]);
                let u = if u_reg == u16::MAX {
                    u_const
                } else {
                    rregs[u_reg as usize]
                };
                let res = match cmp.short_circuit_bounded_mul(t1.abs(), u, abs_prod) {
                    Some(known) => known,
                    None => {
                        let t2 = eval_trig_scalar(y_trig, rregs[y_reg as usize]);
                        let prod = t1 * t2;
                        let lhs = if abs_prod { prod.abs() } else { prod };
                        cmp.eval(lhs, u)
                    }
                };
                bregs[dst as usize] = res;
            }

            FlatOp::EqR { dst, a, b } => {
                bregs[dst as usize] = rregs[a as usize] == rregs[b as usize]
            }
            FlatOp::NeR { dst, a, b } => {
                bregs[dst as usize] = rregs[a as usize] != rregs[b as usize]
            }
            FlatOp::LtR { dst, a, b } => {
                bregs[dst as usize] = rregs[a as usize] < rregs[b as usize]
            }
            FlatOp::LeR { dst, a, b } => {
                bregs[dst as usize] = rregs[a as usize] <= rregs[b as usize]
            }
            FlatOp::GtR { dst, a, b } => {
                bregs[dst as usize] = rregs[a as usize] > rregs[b as usize]
            }
            FlatOp::GeR { dst, a, b } => {
                bregs[dst as usize] = rregs[a as usize] >= rregs[b as usize]
            }
            FlatOp::LtConstR { dst, a, c } => bregs[dst as usize] = rregs[a as usize] < c,
            FlatOp::LeConstR { dst, a, c } => bregs[dst as usize] = rregs[a as usize] <= c,
            FlatOp::GtConstR { dst, a, c } => bregs[dst as usize] = rregs[a as usize] > c,
            FlatOp::GeConstR { dst, a, c } => bregs[dst as usize] = rregs[a as usize] >= c,

            FlatOp::BoolAnd { dst, a, b } => {
                bregs[dst as usize] = bregs[a as usize] && bregs[b as usize]
            }
            FlatOp::BoolOr { dst, a, b } => {
                bregs[dst as usize] = bregs[a as usize] || bregs[b as usize]
            }
            FlatOp::BoolXor { dst, a, b } => {
                bregs[dst as usize] = bregs[a as usize] ^ bregs[b as usize]
            }
            FlatOp::BoolNot { dst, a } => bregs[dst as usize] = !bregs[a as usize],
            FlatOp::EqB { dst, a, b } => {
                bregs[dst as usize] = bregs[a as usize] == bregs[b as usize]
            }
            FlatOp::NeB { dst, a, b } => {
                bregs[dst as usize] = bregs[a as usize] != bregs[b as usize]
            }

            FlatOp::Branch {
                cond,
                then_len,
                else_len,
                merges_start,
                merges_len,
            } => {
                let t_start = pc + 1;
                let e_start = t_start + then_len as usize;
                let end = e_start + else_len as usize;
                let m_slice =
                    &merges[merges_start as usize..(merges_start as usize + merges_len as usize)];
                if bregs[cond as usize] {
                    if then_len > 0 {
                        exec_flat_ops_scalar(&ops[t_start..e_start], merges, rregs, iregs, bregs)?;
                    }
                    for m in m_slice {
                        match m.ty {
                            RegType::Real => rregs[m.dst as usize] = rregs[m.then_src as usize],
                            RegType::Int => iregs[m.dst as usize] = iregs[m.then_src as usize],
                            RegType::Bool => bregs[m.dst as usize] = bregs[m.then_src as usize],
                        }
                    }
                } else {
                    if else_len > 0 {
                        exec_flat_ops_scalar(&ops[e_start..end], merges, rregs, iregs, bregs)?;
                    }
                    for m in m_slice {
                        match m.ty {
                            RegType::Real => rregs[m.dst as usize] = rregs[m.else_src as usize],
                            RegType::Int => iregs[m.dst as usize] = iregs[m.else_src as usize],
                            RegType::Bool => bregs[m.dst as usize] = bregs[m.else_src as usize],
                        }
                    }
                }
                pc = end;
                continue;
            }
        }
        pc += 1;
    }
    Ok(())
}

#[inline]
fn can_advance_counters_scalar(
    counters: &[LinearCounter],
    counter_locals: &[(u16, RegType)],
    rregs: &[f64; MAX_FLAT_REAL_REGS],
    iregs: &[i32; MAX_FLAT_INT_REGS],
    tor_cnt: &[u64; MAX_STATE_SLOTS],
    skips: usize,
    lam: usize,
) -> bool {
    for (idx, lc) in counters.iter().enumerate() {
        let (loc, ty) = counter_locals[idx];
        match ty {
            RegType::Real => {
                let cur = rregs[loc as usize];
                let tor = f64::from_bits(tor_cnt[idx]);
                if cur.to_bits() == tor.to_bits() {
                    continue;
                }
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
                let cycle_excursion = (lc.max_step_abs as f64) * (lam as f64);
                let final_val = cur + (skips as f64) * period_delta;
                if !final_val.is_finite() || final_val.abs() + cycle_excursion > MAX_EXACT_F64_INT {
                    return false;
                }
                if lc.uses_neg_sub
                    && !((cur > 0.0 && period_delta > 0.0 && final_val > 0.0)
                        || (cur < 0.0 && period_delta < 0.0 && final_val < 0.0))
                {
                    return false;
                }
            }
            RegType::Int => {
                let cur = i64::from(iregs[loc as usize]);
                let tor = i64::from(tor_cnt[idx] as u32 as i32);
                if cur == tor {
                    continue;
                }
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

#[inline]
fn advance_counters_scalar(
    counter_locals: &[(u16, RegType)],
    rregs: &mut [f64; MAX_FLAT_REAL_REGS],
    iregs: &mut [i32; MAX_FLAT_INT_REGS],
    tor_cnt: &[u64; MAX_STATE_SLOTS],
    skips: usize,
) {
    for (idx, &(loc, ty)) in counter_locals.iter().enumerate() {
        match ty {
            RegType::Real => {
                let cur = rregs[loc as usize];
                let tor = f64::from_bits(tor_cnt[idx]);
                if cur.to_bits() != tor.to_bits() {
                    rregs[loc as usize] = cur + (skips as f64) * (cur - tor);
                }
            }
            RegType::Int => {
                let cur = i64::from(iregs[loc as usize]);
                let tor = i64::from(tor_cnt[idx] as u32 as i32);
                if cur != tor {
                    iregs[loc as usize] = (cur + (skips as i64) * (cur - tor)) as i32;
                }
            }
            RegType::Bool => {}
        }
    }
}

/// Core scalar loop starting from iteration `start_iter` on pre-loaded `rregs`/`iregs`/`bregs`.
fn run_flat_scalar_from(
    lp: &RepeatLoop,
    kernel: &FlatRepeatKernel,
    rregs: &mut [f64; MAX_FLAT_REAL_REGS],
    iregs: &mut [i32; MAX_FLAT_INT_REGS],
    bregs: &mut [bool; MAX_FLAT_BOOL_REGS],
    start_iter: usize,
) -> Result<(), ()> {
    let k = kernel.state_in_locals.len();
    let mut tmp_r = [0.0f64; MAX_STATE_SLOTS];
    let mut tmp_i = [0i32; MAX_STATE_SLOTS];
    let mut tmp_b = [false; MAX_STATE_SLOTS];

    let mut tor_r = [0.0f64; MAX_STATE_SLOTS];
    let mut tor_i = [0i32; MAX_STATE_SLOTS];
    let mut tor_b = [false; MAX_STATE_SLOTS];
    let mut tor_cnt = [0u64; MAX_STATE_SLOTS];
    let mut prev_cnt = [0u64; MAX_STATE_SLOTS];

    let mut power: usize = 1;
    let mut lam: usize = 0;
    let mut iter = start_iter;

    for (idx, &loc) in kernel.brent_real_locals.iter().enumerate() {
        tor_r[idx] = rregs[loc as usize];
    }
    for (idx, &loc) in kernel.brent_int_locals.iter().enumerate() {
        tor_i[idx] = iregs[loc as usize];
    }
    for (idx, &loc) in kernel.brent_bool_locals.iter().enumerate() {
        tor_b[idx] = bregs[loc as usize];
    }
    for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
        tor_cnt[idx] = match ty {
            RegType::Real => rregs[loc as usize].to_bits(),
            RegType::Int => iregs[loc as usize] as u32 as u64,
            RegType::Bool => 0,
        };
    }

    let ops = &kernel.ops;
    let merges = &kernel.merges;
    let guard = kernel.guard_exit;
    let check_fixed_point_1 = guard.is_none() && kernel.final_extra_locals.is_empty();

    while iter < lp.count {
        if lam == power {
            for (idx, &loc) in kernel.brent_real_locals.iter().enumerate() {
                tor_r[idx] = rregs[loc as usize];
            }
            for (idx, &loc) in kernel.brent_int_locals.iter().enumerate() {
                tor_i[idx] = iregs[loc as usize];
            }
            for (idx, &loc) in kernel.brent_bool_locals.iter().enumerate() {
                tor_b[idx] = bregs[loc as usize];
            }
            for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
                tor_cnt[idx] = match ty {
                    RegType::Real => rregs[loc as usize].to_bits(),
                    RegType::Int => iregs[loc as usize] as u32 as u64,
                    RegType::Bool => 0,
                };
            }
            power <<= 1;
            lam = 0;
        }

        if let Some(g) = guard {
            exec_flat_ops_scalar(&ops[..g.guard_prefix_end], merges, rregs, iregs, bregs)?;
            let cond_val = bregs[g.cond_breg as usize];
            if cond_val != g.exit_on_false {
                // Guard-skipped fixed point: state is bit-identical for all remaining iterations!
                break;
            }
            exec_flat_ops_scalar(&ops[g.guard_prefix_end..], merges, rregs, iregs, bregs)?;
        } else {
            exec_flat_ops_scalar(ops, merges, rregs, iregs, bregs)?;
        }

        // Alias-safe state permutation: state_in <- state_out
        for i in 0..k {
            let (out_loc, ty) = kernel.state_out_locals[i];
            match ty {
                RegType::Real => tmp_r[i] = rregs[out_loc as usize],
                RegType::Int => tmp_i[i] = iregs[out_loc as usize],
                RegType::Bool => tmp_b[i] = bregs[out_loc as usize],
            }
        }

        // Immediate 1-step exact fixed-point detection when `guard_exit` is absent (e.g. multi-`if`
        // loops with secondary traps): exits escaped lanes on the very first unchanged iteration!
        if check_fixed_point_1 {
            let mut fp = true;
            for &slot in &lp.brent_state_slots {
                let (in_loc, ty) = kernel.state_in_locals[slot];
                let same = match ty {
                    RegType::Real => rregs[in_loc as usize].to_bits() == tmp_r[slot].to_bits(),
                    RegType::Int => iregs[in_loc as usize] == tmp_i[slot],
                    RegType::Bool => bregs[in_loc as usize] == tmp_b[slot],
                };
                if !same {
                    fp = false;
                    break;
                }
            }
            if fp {
                for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
                    prev_cnt[idx] = match ty {
                        RegType::Real => rregs[loc as usize].to_bits(),
                        RegType::Int => iregs[loc as usize] as u32 as u64,
                        RegType::Bool => 0,
                    };
                }
                for i in 0..k {
                    let (in_loc, ty) = kernel.state_in_locals[i];
                    match ty {
                        RegType::Real => rregs[in_loc as usize] = tmp_r[i],
                        RegType::Int => iregs[in_loc as usize] = tmp_i[i],
                        RegType::Bool => bregs[in_loc as usize] = tmp_b[i],
                    }
                }
                iter += 1;
                let remaining = lp.count - iter;
                if remaining == 0 {
                    break;
                }
                if can_advance_counters_scalar(
                    &lp.linear_counters,
                    &kernel.linear_counter_locals,
                    rregs,
                    iregs,
                    &prev_cnt,
                    remaining,
                    1,
                ) {
                    advance_counters_scalar(
                        &kernel.linear_counter_locals,
                        rregs,
                        iregs,
                        &prev_cnt,
                        remaining,
                    );
                    break;
                }
                lam += 1;
                continue;
            }
        }

        for i in 0..k {
            let (in_loc, ty) = kernel.state_in_locals[i];
            match ty {
                RegType::Real => rregs[in_loc as usize] = tmp_r[i],
                RegType::Int => iregs[in_loc as usize] = tmp_i[i],
                RegType::Bool => bregs[in_loc as usize] = tmp_b[i],
            }
        }

        iter += 1;
        lam += 1;

        // Strided exact Brent check (every iter for lam <= 8, every 8 iters for lam > 8)
        if lam <= 8 || (lam & 7) == 0 {
            let mut matched = true;
            for (idx, &loc) in kernel.brent_real_locals.iter().enumerate() {
                if rregs[loc as usize].to_bits() != tor_r[idx].to_bits() {
                    matched = false;
                    break;
                }
            }
            if matched {
                for (idx, &loc) in kernel.brent_int_locals.iter().enumerate() {
                    if iregs[loc as usize] != tor_i[idx] {
                        matched = false;
                        break;
                    }
                }
            }
            if matched {
                for (idx, &loc) in kernel.brent_bool_locals.iter().enumerate() {
                    if bregs[loc as usize] != tor_b[idx] {
                        matched = false;
                        break;
                    }
                }
            }

            if matched {
                let remaining = lp.count - iter;
                let skips = remaining / lam;
                if skips > 0
                    && can_advance_counters_scalar(
                        &lp.linear_counters,
                        &kernel.linear_counter_locals,
                        rregs,
                        iregs,
                        &tor_cnt,
                        skips,
                        lam,
                    )
                {
                    advance_counters_scalar(
                        &kernel.linear_counter_locals,
                        rregs,
                        iregs,
                        &tor_cnt,
                        skips,
                    );
                    iter += skips * lam;

                    // Tail iterations (< lam) directly without Brent overhead
                    while iter < lp.count {
                        if let Some(g) = guard {
                            exec_flat_ops_scalar(
                                &ops[..g.guard_prefix_end],
                                merges,
                                rregs,
                                iregs,
                                bregs,
                            )?;
                            if bregs[g.cond_breg as usize] != g.exit_on_false {
                                break;
                            }
                            exec_flat_ops_scalar(
                                &ops[g.guard_prefix_end..],
                                merges,
                                rregs,
                                iregs,
                                bregs,
                            )?;
                        } else {
                            exec_flat_ops_scalar(ops, merges, rregs, iregs, bregs)?;
                        }
                        for i in 0..k {
                            let (out_loc, ty) = kernel.state_out_locals[i];
                            match ty {
                                RegType::Real => tmp_r[i] = rregs[out_loc as usize],
                                RegType::Int => tmp_i[i] = iregs[out_loc as usize],
                                RegType::Bool => tmp_b[i] = bregs[out_loc as usize],
                            }
                        }
                        for i in 0..k {
                            let (in_loc, ty) = kernel.state_in_locals[i];
                            match ty {
                                RegType::Real => rregs[in_loc as usize] = tmp_r[i],
                                RegType::Int => iregs[in_loc as usize] = tmp_i[i],
                                RegType::Bool => bregs[in_loc as usize] = tmp_b[i],
                            }
                        }
                        iter += 1;
                    }
                    break;
                }
            }
        }
    }

    Ok(())
}

/// Zero-dispatch scalar execution core for `Escape2DPlan` (100% IEEE-754 bit-exact).
/// Marked `#[inline(always)]` so literal mode flags constant-fold out of the hot loop.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_escape2d_scalar_impl(
    count: usize,
    limit: f64,
    k: f64,
    step_i: i32,
    step_r: f64,
    iter_ty: Option<RegType>,
    abs_zr: bool,
    abs_zi: bool,
    abs_out: bool,
    abs_diff: bool,
    use_neg_sub: bool,
    inclusive: bool,
    cx: f64,
    cy: f64,
    zr: &mut f64,
    zi: &mut f64,
    iter_i: &mut i32,
    iter_r: &mut f64,
    start_iter: usize,
) -> Result<(), ()> {
    let mut cur_zr = *zr;
    let mut cur_zi = *zi;
    let mut cur_ii = *iter_i;
    let mut cur_ir = *iter_r;

    let mut tor_zr = cur_zr;
    let mut tor_zi = cur_zi;
    let mut tor_ii = cur_ii;
    let mut tor_ir = cur_ir;
    let mut power = 1usize;
    let mut lam = 0usize;
    let mut it = start_iter;

    while it < count {
        if lam == power {
            tor_zr = cur_zr;
            tor_zi = cur_zi;
            tor_ii = cur_ii;
            tor_ir = cur_ir;
            power <<= 1;
            lam = 0;
        }

        let zr_sq = cur_zr * cur_zr;
        let zi_sq = cur_zi * cur_zi;
        let r2 = zi_sq + zr_sq;
        if it == start_iter && !r2.is_finite() {
            return Err(());
        }
        let pass = if inclusive { r2 <= limit } else { r2 < limit };
        if !pass {
            break;
        }

        let a = if abs_zr { cur_zr.abs() } else { cur_zr };
        let b = if abs_zi { cur_zi.abs() } else { cur_zi };
        let mut prod = (a * b) * k;
        if abs_out {
            prod = prod.abs();
        }
        let next_zi = prod + cy;
        let next_zr = if abs_diff {
            (zr_sq - zi_sq).abs() + cx
        } else if use_neg_sub {
            (-(zi_sq - zr_sq)) + cx
        } else {
            (zr_sq - zi_sq) + cx
        };

        cur_zr = next_zr;
        cur_zi = next_zi;
        match iter_ty {
            Some(RegType::Int) => cur_ii = cur_ii.wrapping_add(step_i),
            Some(RegType::Real) => cur_ir += step_r,
            _ => {}
        }

        it += 1;
        lam += 1;

        if (lam <= 8 || (lam & 7) == 0)
            && cur_zr.to_bits() == tor_zr.to_bits()
            && cur_zi.to_bits() == tor_zi.to_bits()
        {
            let remaining = count - it;
            let skips = remaining / lam;
            if skips > 0 {
                match iter_ty {
                    Some(RegType::Int) => {
                        cur_ii = (i64::from(cur_ii)
                            + (skips as i64) * (i64::from(cur_ii) - i64::from(tor_ii)))
                            as i32;
                    }
                    Some(RegType::Real) => {
                        cur_ir += (skips as f64) * (cur_ir - tor_ir);
                    }
                    _ => {}
                }
                it += skips * lam;
                while it < count {
                    let zr_sq = cur_zr * cur_zr;
                    let zi_sq = cur_zi * cur_zi;
                    let r2 = zi_sq + zr_sq;
                    let pass = if inclusive { r2 <= limit } else { r2 < limit };
                    if !pass {
                        break;
                    }
                    let a = if abs_zr { cur_zr.abs() } else { cur_zr };
                    let b = if abs_zi { cur_zi.abs() } else { cur_zi };
                    let mut prod = (a * b) * k;
                    if abs_out {
                        prod = prod.abs();
                    }
                    cur_zi = prod + cy;
                    cur_zr = if abs_diff {
                        (zr_sq - zi_sq).abs() + cx
                    } else if use_neg_sub {
                        (-(zi_sq - zr_sq)) + cx
                    } else {
                        (zr_sq - zi_sq) + cx
                    };
                    match iter_ty {
                        Some(RegType::Int) => cur_ii = cur_ii.wrapping_add(step_i),
                        Some(RegType::Real) => cur_ir += step_r,
                        _ => {}
                    }
                    it += 1;
                }
                break;
            }
        }
    }

    *zr = cur_zr;
    *zi = cur_zi;
    *iter_i = cur_ii;
    *iter_r = cur_ir;
    Ok(())
}

/// Zero-dispatch scalar execution for `Escape2DPlan` (100% IEEE-754 bit-exact).
#[allow(clippy::too_many_arguments)]
fn run_escape2d_scalar(
    count: usize,
    plan: &Escape2DPlan,
    cx: f64,
    cy: f64,
    zr: &mut f64,
    zi: &mut f64,
    iter_i: &mut i32,
    iter_r: &mut f64,
    start_iter: usize,
) -> Result<(), ()> {
    let iter_ty = plan.iter_slot.map(|(_, ty)| ty);
    macro_rules! dispatch {
        ($azr:expr, $azi:expr, $aout:expr, $adiff:expr, $neg:expr, $inc:expr) => {
            run_escape2d_scalar_impl(
                count,
                plan.limit,
                plan.k,
                plan.step_i,
                plan.step_r,
                iter_ty,
                $azr,
                $azi,
                $aout,
                $adiff,
                $neg,
                $inc,
                cx,
                cy,
                zr,
                zi,
                iter_i,
                iter_r,
                start_iter,
            )
        };
    }
    match (
        plan.abs_zr,
        plan.abs_zi,
        plan.abs_out,
        plan.abs_diff,
        plan.use_neg_sub,
        plan.inclusive,
    ) {
        (false, false, false, false, false, false) => {
            dispatch!(false, false, false, false, false, false)
        }
        (false, false, false, true, false, false) => {
            dispatch!(false, false, false, true, false, false)
        }
        (false, true, false, false, false, false) => {
            dispatch!(false, true, false, false, false, false)
        }
        (true, false, false, false, false, false) => {
            dispatch!(true, false, false, false, false, false)
        }
        (false, false, true, false, false, false) => {
            dispatch!(false, false, true, false, false, false)
        }
        (true, true, false, false, false, false) => {
            dispatch!(true, true, false, false, false, false)
        }
        (azr, azi, aout, adiff, neg, inc) => dispatch!(azr, azi, aout, adiff, neg, inc),
    }
}

/// Core 8-wide NEON loop for `Escape2DPlan` (100% IEEE-754 bit-exact).
/// Marked `#[inline(always)]` so literal mode flags compile to branchless NEON SIMD.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_escape2d_batch8_impl(
    count: usize,
    limit: f64,
    k: f64,
    step_i: i32,
    step_r: f64,
    iter_ty: Option<RegType>,
    abs_zr: bool,
    abs_zi: bool,
    abs_out: bool,
    abs_diff: bool,
    use_neg_sub: bool,
    inclusive: bool,
    cx: &[f64; 8],
    cy: &[f64; 8],
    zr: &mut [f64; 8],
    zi: &mut [f64; 8],
    iter_i: &mut [i32; 8],
    iter_r: &mut [f64; 8],
) -> Result<(), ()> {
    let mut tor_zr = *zr;
    let mut tor_zi = *zi;
    let mut tor_ii = *iter_i;
    let mut tor_ir = *iter_r;
    let mut active_mask: u8 = 0xFF;
    let mut power = 1usize;
    let mut lam = 0usize;
    let mut it = 0usize;

    while it < count && active_mask != 0 {
        if active_mask.count_ones() <= 2 && count - it >= 16 {
            let mut m = active_mask;
            while m != 0 {
                let l = m.trailing_zeros() as usize;
                m &= m - 1;
                run_escape2d_scalar_impl(
                    count,
                    limit,
                    k,
                    step_i,
                    step_r,
                    iter_ty,
                    abs_zr,
                    abs_zi,
                    abs_out,
                    abs_diff,
                    use_neg_sub,
                    inclusive,
                    cx[l],
                    cy[l],
                    &mut zr[l],
                    &mut zi[l],
                    &mut iter_i[l],
                    &mut iter_r[l],
                    it,
                )?;
            }
            break;
        }

        if lam == power {
            tor_zr = *zr;
            tor_zi = *zi;
            tor_ii = *iter_i;
            tor_ir = *iter_r;
            power <<= 1;
            lam = 0;
        }

        let mut zr_sq = [0.0f64; 8];
        let mut zi_sq = [0.0f64; 8];
        let mut r2 = [0.0f64; 8];
        for l in 0..8 {
            zr_sq[l] = zr[l] * zr[l];
            zi_sq[l] = zi[l] * zi[l];
            r2[l] = zi_sq[l] + zr_sq[l];
        }
        if it == 0 {
            check_finite_masked(&r2, active_mask)?;
        }

        let mut pass_mask = 0u8;
        if inclusive {
            for (l, &v) in r2.iter().enumerate() {
                pass_mask |= u8::from(v <= limit) << l;
            }
        } else {
            for (l, &v) in r2.iter().enumerate() {
                pass_mask |= u8::from(v < limit) << l;
            }
        }
        active_mask &= pass_mask;
        if active_mask == 0 {
            break;
        }

        if active_mask == 0xFF {
            for l in 0..8 {
                let a = if abs_zr { zr[l].abs() } else { zr[l] };
                let b = if abs_zi { zi[l].abs() } else { zi[l] };
                let mut prod = (a * b) * k;
                if abs_out {
                    prod = prod.abs();
                }
                zi[l] = prod + cy[l];
                zr[l] = if abs_diff {
                    (zr_sq[l] - zi_sq[l]).abs() + cx[l]
                } else if use_neg_sub {
                    (-(zi_sq[l] - zr_sq[l])) + cx[l]
                } else {
                    (zr_sq[l] - zi_sq[l]) + cx[l]
                };
            }
            match iter_ty {
                Some(RegType::Int) => {
                    for v in iter_i.iter_mut() {
                        *v = v.wrapping_add(step_i);
                    }
                }
                Some(RegType::Real) => {
                    for v in iter_r.iter_mut() {
                        *v += step_r;
                    }
                }
                _ => {}
            }
        } else {
            // Keep 3..7 active lanes in branchless NEON SIMD; commit only active lanes!
            let mut next_zi = [0.0f64; 8];
            let mut next_zr = [0.0f64; 8];
            for l in 0..8 {
                let a = if abs_zr { zr[l].abs() } else { zr[l] };
                let b = if abs_zi { zi[l].abs() } else { zi[l] };
                let mut prod = (a * b) * k;
                if abs_out {
                    prod = prod.abs();
                }
                next_zi[l] = prod + cy[l];
                next_zr[l] = if abs_diff {
                    (zr_sq[l] - zi_sq[l]).abs() + cx[l]
                } else if use_neg_sub {
                    (-(zi_sq[l] - zr_sq[l])) + cx[l]
                } else {
                    (zr_sq[l] - zi_sq[l]) + cx[l]
                };
            }
            for l in 0..8 {
                if ((active_mask >> l) & 1) != 0 {
                    zi[l] = next_zi[l];
                    zr[l] = next_zr[l];
                }
            }
            match iter_ty {
                Some(RegType::Int) => {
                    for (l, v) in iter_i.iter_mut().enumerate() {
                        if ((active_mask >> l) & 1) != 0 {
                            *v = v.wrapping_add(step_i);
                        }
                    }
                }
                Some(RegType::Real) => {
                    for (l, v) in iter_r.iter_mut().enumerate() {
                        if ((active_mask >> l) & 1) != 0 {
                            *v += step_r;
                        }
                    }
                }
                _ => {}
            }
        }

        it += 1;
        lam += 1;

        if lam <= 8 || (lam & 7) == 0 {
            let mut matched = 0u8;
            for l in 0..8 {
                let eq = zr[l].to_bits() == tor_zr[l].to_bits()
                    && zi[l].to_bits() == tor_zi[l].to_bits();
                matched |= u8::from(eq) << l;
            }
            matched &= active_mask;
            if matched != 0 {
                let remaining = count - it;
                let skips = remaining / lam;
                if skips > 0 {
                    let tail_start = it + skips * lam;
                    let mut mm = matched;
                    while mm != 0 {
                        let l = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        match iter_ty {
                            Some(RegType::Int) => {
                                iter_i[l] = (i64::from(iter_i[l])
                                    + (skips as i64)
                                        * (i64::from(iter_i[l]) - i64::from(tor_ii[l])))
                                    as i32;
                            }
                            Some(RegType::Real) => {
                                iter_r[l] += (skips as f64) * (iter_r[l] - tor_ir[l]);
                            }
                            _ => {}
                        }
                        if tail_start < count {
                            run_escape2d_scalar_impl(
                                count,
                                limit,
                                k,
                                step_i,
                                step_r,
                                iter_ty,
                                abs_zr,
                                abs_zi,
                                abs_out,
                                abs_diff,
                                use_neg_sub,
                                inclusive,
                                cx[l],
                                cy[l],
                                &mut zr[l],
                                &mut zi[l],
                                &mut iter_i[l],
                                &mut iter_r[l],
                                tail_start,
                            )?;
                        }
                        active_mask &= !(1u8 << l);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Zero-dispatch 8-wide NEON execution for `Escape2DPlan` (100% IEEE-754 bit-exact).
fn exec_escape2d_batch8(
    lp: &RepeatLoop,
    kernel: &FlatRepeatKernel,
    plan: &Escape2DPlan,
    regs: &mut [[u64; 8]],
) -> Result<(), ()> {
    // Load `cx` and `cy` and verify safe bounds so body ops are mathematically guaranteed finite!
    let cx_outer = kernel
        .invariant_loads
        .iter()
        .find(|&&(_, l, _)| l == plan.cx_local)
        .ok_or(())?
        .0;
    let cy_outer = kernel
        .invariant_loads
        .iter()
        .find(|&&(_, l, _)| l == plan.cy_local)
        .ok_or(())?
        .0;
    let mut cx = [0.0f64; 8];
    let mut cy = [0.0f64; 8];
    for l in 0..8 {
        cx[l] = f64::from_bits(regs[cx_outer as usize][l]);
        cy[l] = f64::from_bits(regs[cy_outer as usize][l]);
        if !cx[l].is_finite() || !cy[l].is_finite() || cx[l].abs() >= 1e100 || cy[l].abs() >= 1e100
        {
            return Err(());
        }
    }

    let mut zr = [0.0f64; 8];
    let mut zi = [0.0f64; 8];
    let zr_src = regs[lp.init_regs[plan.zr_slot as usize] as usize];
    let zi_src = regs[lp.init_regs[plan.zi_slot as usize] as usize];
    for l in 0..8 {
        zr[l] = f64::from_bits(zr_src[l]);
        zi[l] = f64::from_bits(zi_src[l]);
    }

    let mut iter_i = [0i32; 8];
    let mut iter_r = [0.0f64; 8];
    let iter_ty = plan.iter_slot.map(|(_, ty)| ty);
    if let Some((islot, ty)) = plan.iter_slot {
        let isrc = regs[lp.init_regs[islot as usize] as usize];
        match ty {
            RegType::Int => {
                let max_delta = (lp.count as i64).saturating_mul(i64::from(plan.step_i));
                for l in 0..8 {
                    let v = isrc[l] as u32 as i32;
                    let end = i64::from(v).saturating_add(max_delta);
                    if end < i64::from(i32::MIN) || end > i64::from(i32::MAX) {
                        return Err(());
                    }
                    iter_i[l] = v;
                }
            }
            RegType::Real => {
                let max_delta = (lp.count as f64) * plan.step_r.abs();
                for l in 0..8 {
                    let v = f64::from_bits(isrc[l]);
                    if v.fract() != 0.0 || v.abs() + max_delta > MAX_EXACT_F64_INT {
                        return Err(());
                    }
                    iter_r[l] = v;
                }
            }
            RegType::Bool => return Err(()),
        }
    }

    macro_rules! dispatch8 {
        ($azr:expr, $azi:expr, $aout:expr, $adiff:expr, $neg:expr, $inc:expr) => {
            run_escape2d_batch8_impl(
                lp.count,
                plan.limit,
                plan.k,
                plan.step_i,
                plan.step_r,
                iter_ty,
                $azr,
                $azi,
                $aout,
                $adiff,
                $neg,
                $inc,
                &cx,
                &cy,
                &mut zr,
                &mut zi,
                &mut iter_i,
                &mut iter_r,
            )?
        };
    }

    match (
        plan.abs_zr,
        plan.abs_zi,
        plan.abs_out,
        plan.abs_diff,
        plan.use_neg_sub,
        plan.inclusive,
    ) {
        (false, false, false, false, false, false) => {
            dispatch8!(false, false, false, false, false, false);
        }
        (false, false, false, true, false, false) => {
            dispatch8!(false, false, false, true, false, false);
        }
        (false, true, false, false, false, false) => {
            dispatch8!(false, true, false, false, false, false);
        }
        (true, false, false, false, false, false) => {
            dispatch8!(true, false, false, false, false, false);
        }
        (false, false, true, false, false, false) => {
            dispatch8!(false, false, true, false, false, false);
        }
        (true, true, false, false, false, false) => {
            dispatch8!(true, true, false, false, false, false);
        }
        (azr, azi, aout, adiff, neg, inc) => {
            dispatch8!(azr, azi, aout, adiff, neg, inc);
        }
    }

    let zr_dst = &mut regs[lp.exit_regs[plan.zr_slot as usize] as usize];
    for l in 0..8 {
        zr_dst[l] = zr[l].to_bits();
    }
    let zi_dst = &mut regs[lp.exit_regs[plan.zi_slot as usize] as usize];
    for l in 0..8 {
        zi_dst[l] = zi[l].to_bits();
    }
    if let Some((islot, ty)) = plan.iter_slot {
        let idst = &mut regs[lp.exit_regs[islot as usize] as usize];
        match ty {
            RegType::Int => {
                for l in 0..8 {
                    idst[l] = iter_i[l] as u32 as u64;
                }
            }
            RegType::Real => {
                for l in 0..8 {
                    idst[l] = iter_r[l].to_bits();
                }
            }
            RegType::Bool => {}
        }
    }
    Ok(())
}

/// Scalar entry point for `FlatRepeatKernel` (called from `exec_repeat_loop` on unchecked path).
pub(crate) fn exec_flat_repeat_scalar(
    lp: &RepeatLoop,
    kernel: &FlatRepeatKernel,
    regs: &mut [u64],
) -> Result<(), ()> {
    if let Some(ref plan) = kernel.escape2d_plan
        && let Some(&(cx_outer, _, _)) = kernel
            .invariant_loads
            .iter()
            .find(|&&(_, l, _)| l == plan.cx_local)
        && let Some(&(cy_outer, _, _)) = kernel
            .invariant_loads
            .iter()
            .find(|&&(_, l, _)| l == plan.cy_local)
    {
        let cx = f64::from_bits(regs[cx_outer as usize]);
        let cy = f64::from_bits(regs[cy_outer as usize]);
        if cx.is_finite() && cy.is_finite() && cx.abs() < 1e100 && cy.abs() < 1e100 {
            let mut zr = f64::from_bits(regs[lp.init_regs[plan.zr_slot as usize] as usize]);
            let mut zi = f64::from_bits(regs[lp.init_regs[plan.zi_slot as usize] as usize]);
            let mut iter_i = 0i32;
            let mut iter_r = 0.0f64;
            let mut iter_ok = true;
            if let Some((islot, ty)) = plan.iter_slot {
                let raw = regs[lp.init_regs[islot as usize] as usize];
                match ty {
                    RegType::Int => {
                        iter_i = raw as u32 as i32;
                        let end = i64::from(iter_i).saturating_add(
                            (lp.count as i64).saturating_mul(i64::from(plan.step_i)),
                        );
                        if end < i64::from(i32::MIN) || end > i64::from(i32::MAX) {
                            iter_ok = false;
                        }
                    }
                    RegType::Real => {
                        iter_r = f64::from_bits(raw);
                        if iter_r.fract() != 0.0
                            || iter_r.abs() + (lp.count as f64) * plan.step_r.abs()
                                > MAX_EXACT_F64_INT
                        {
                            iter_ok = false;
                        }
                    }
                    RegType::Bool => iter_ok = false,
                }
            }
            if iter_ok {
                run_escape2d_scalar(
                    lp.count,
                    plan,
                    cx,
                    cy,
                    &mut zr,
                    &mut zi,
                    &mut iter_i,
                    &mut iter_r,
                    0,
                )?;
                regs[lp.exit_regs[plan.zr_slot as usize] as usize] = zr.to_bits();
                regs[lp.exit_regs[plan.zi_slot as usize] as usize] = zi.to_bits();
                if let Some((islot, ty)) = plan.iter_slot {
                    regs[lp.exit_regs[islot as usize] as usize] = match ty {
                        RegType::Int => iter_i as u32 as u64,
                        RegType::Real => iter_r.to_bits(),
                        RegType::Bool => 0,
                    };
                }
                return Ok(());
            }
        }
    }
    let mut rregs = [0.0f64; MAX_FLAT_REAL_REGS];
    let mut iregs = [0i32; MAX_FLAT_INT_REGS];
    let mut bregs = [false; MAX_FLAT_BOOL_REGS];

    for &(outer, loc, ty) in &kernel.invariant_loads {
        let raw = regs[outer as usize];
        match ty {
            RegType::Real => rregs[loc as usize] = f64::from_bits(raw),
            RegType::Int => iregs[loc as usize] = raw as u32 as i32,
            RegType::Bool => bregs[loc as usize] = raw != 0,
        }
    }
    let k = kernel.state_in_locals.len();
    for i in 0..k {
        let (loc, ty) = kernel.state_in_locals[i];
        let raw = regs[lp.init_regs[i] as usize];
        match ty {
            RegType::Real => rregs[loc as usize] = f64::from_bits(raw),
            RegType::Int => iregs[loc as usize] = raw as u32 as i32,
            RegType::Bool => bregs[loc as usize] = raw != 0,
        }
    }

    run_flat_scalar_from(lp, kernel, &mut rregs, &mut iregs, &mut bregs, 0)?;

    for i in 0..k {
        let (loc, ty) = kernel.state_in_locals[i];
        regs[lp.exit_regs[i] as usize] = match ty {
            RegType::Real => rregs[loc as usize].to_bits(),
            RegType::Int => iregs[loc as usize] as u32 as u64,
            RegType::Bool => u64::from(bregs[loc as usize]),
        };
    }
    for &(loc, ty, ex) in &kernel.final_extra_locals {
        regs[ex as usize] = match ty {
            RegType::Real => rregs[loc as usize].to_bits(),
            RegType::Int => iregs[loc as usize] as u32 as u64,
            RegType::Bool => u64::from(bregs[loc as usize]),
        };
    }
    Ok(())
}

// ============================================================================
// Runtime Execution: 8-Wide Active-Lane SIMD Flat Kernel
// ============================================================================

#[inline(always)]
fn check_finite_masked(vals: &[f64; 8], mask: u8) -> Result<(), ()> {
    if mask == 0xFF {
        // Branchless all-finite check across all 8 lanes
        let mut ok = true;
        for &v in vals {
            ok &= v.is_finite();
        }
        if ok { Ok(()) } else { Err(()) }
    } else {
        let mut m = mask;
        while m != 0 {
            let l = m.trailing_zeros() as usize;
            m &= m - 1;
            if !vals[l].is_finite() {
                return Err(());
            }
        }
        Ok(())
    }
}

/// Executes a slice of `FlatOp`s across 8 lanes in SIMD, respecting `active_mask: u8`.
/// Boolean registers are packed 8-bit lane bitmasks (`bregs[r]`).
fn exec_flat_ops_batch8(
    ops: &[FlatOp],
    merges: &[FlatMerge],
    rregs: &mut [[f64; 8]; MAX_FLAT_REAL_REGS],
    iregs: &mut [[i32; 8]; MAX_FLAT_INT_REGS],
    bregs: &mut [u8; MAX_FLAT_BOOL_REGS],
    active_mask: u8,
) -> Result<(), ()> {
    let mut pc = 0usize;
    let len = ops.len();
    while pc < len {
        match ops[pc] {
            FlatOp::ConstR { dst, val } => rregs[dst as usize] = [val; 8],
            FlatOp::ConstI { dst, val } => iregs[dst as usize] = [val; 8],
            FlatOp::ConstB { dst, val } => bregs[dst as usize] = if val { 0xFF } else { 0x00 },
            FlatOp::IntToReal { dst, a } => {
                let va = iregs[a as usize];
                let out = &mut rregs[dst as usize];
                for l in 0..8 {
                    out[l] = f64::from(va[l]);
                }
            }
            FlatOp::AddIGuard { dst, a, b } => {
                let va = iregs[a as usize];
                let vb = iregs[b as usize];
                let mut out = [0i32; 8];
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out[l] = va[l].checked_add(vb[l]).ok_or(())?;
                }
                iregs[dst as usize] = out;
            }
            FlatOp::AddIExact { dst, a, b } => {
                let va = iregs[a as usize];
                let vb = iregs[b as usize];
                let out = &mut iregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l].wrapping_add(vb[l]);
                }
            }
            FlatOp::AddConstIGuard { dst, a, c } => {
                let va = iregs[a as usize];
                let mut out = [0i32; 8];
                let mut ov = false;
                for l in 0..8 {
                    let (v, o) = va[l].overflowing_add(c);
                    out[l] = v;
                    ov |= o & (((active_mask >> l) & 1) != 0);
                }
                if ov {
                    return Err(());
                }
                iregs[dst as usize] = out;
            }
            FlatOp::AddConstIExact { dst, a, c } => {
                let va = iregs[a as usize];
                let out = &mut iregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l].wrapping_add(c);
                }
            }
            FlatOp::SubIGuard { dst, a, b } => {
                let va = iregs[a as usize];
                let vb = iregs[b as usize];
                let mut out = [0i32; 8];
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out[l] = va[l].checked_sub(vb[l]).ok_or(())?;
                }
                iregs[dst as usize] = out;
            }
            FlatOp::SubIExact { dst, a, b } => {
                let va = iregs[a as usize];
                let vb = iregs[b as usize];
                let out = &mut iregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l].wrapping_sub(vb[l]);
                }
            }
            FlatOp::SubConstIGuard { dst, a, c } => {
                let va = iregs[a as usize];
                let mut out = [0i32; 8];
                let mut ov = false;
                for l in 0..8 {
                    let (v, o) = va[l].overflowing_sub(c);
                    out[l] = v;
                    ov |= o & (((active_mask >> l) & 1) != 0);
                }
                if ov {
                    return Err(());
                }
                iregs[dst as usize] = out;
            }
            FlatOp::SubConstIExact { dst, a, c } => {
                let va = iregs[a as usize];
                let out = &mut iregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l].wrapping_sub(c);
                }
            }
            FlatOp::MulIGuard { dst, a, b } => {
                let va = iregs[a as usize];
                let vb = iregs[b as usize];
                let mut out = [0i32; 8];
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out[l] = va[l].checked_mul(vb[l]).ok_or(())?;
                }
                iregs[dst as usize] = out;
            }
            FlatOp::MulIExact { dst, a, b } => {
                let va = iregs[a as usize];
                let vb = iregs[b as usize];
                let out = &mut iregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l].wrapping_mul(vb[l]);
                }
            }
            FlatOp::BitAndI { dst, a, b } => {
                let va = iregs[a as usize];
                let vb = iregs[b as usize];
                let out = &mut iregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l] & vb[l];
                }
            }
            FlatOp::BitOrI { dst, a, b } => {
                let va = iregs[a as usize];
                let vb = iregs[b as usize];
                let out = &mut iregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l] | vb[l];
                }
            }
            FlatOp::BitXorI { dst, a, b } => {
                let va = iregs[a as usize];
                let vb = iregs[b as usize];
                let out = &mut iregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l] ^ vb[l];
                }
            }
            FlatOp::EqI { dst, a, b } => {
                let (va, vb) = (iregs[a as usize], iregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] == vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::NeI { dst, a, b } => {
                let (va, vb) = (iregs[a as usize], iregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] != vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::LtI { dst, a, b } => {
                let (va, vb) = (iregs[a as usize], iregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] < vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::LeI { dst, a, b } => {
                let (va, vb) = (iregs[a as usize], iregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] <= vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::GtI { dst, a, b } => {
                let (va, vb) = (iregs[a as usize], iregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] > vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::GeI { dst, a, b } => {
                let (va, vb) = (iregs[a as usize], iregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] >= vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }

            FlatOp::AddR { dst, a, b } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = va[l] + vb[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::AddConstR { dst, a, c } => {
                let va = rregs[a as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = va[l] + c;
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::SubR { dst, a, b } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = va[l] - vb[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::SubConstR { dst, a, c } => {
                let va = rregs[a as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = va[l] - c;
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::ConstSubR { dst, c, b } => {
                let vb = rregs[b as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = c - vb[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::MulR { dst, a, b } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = va[l] * vb[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::MulConstR { dst, a, c } => {
                let va = rregs[a as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = va[l] * c;
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::DivR { dst, a, b } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let mut out = [0.0f64; 8];
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if vb[l] == 0.0 {
                        return Err(());
                    }
                    let v = va[l] / vb[l];
                    if !v.is_finite() {
                        return Err(());
                    }
                    out[l] = v;
                }
                rregs[dst as usize] = out;
            }
            FlatOp::NegR { dst, a } => {
                let va = rregs[a as usize];
                let out = &mut rregs[dst as usize];
                for l in 0..8 {
                    out[l] = -va[l];
                }
            }
            FlatOp::NegSubR { dst, a, b } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = -(va[l] - vb[l]);
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::AbsR { dst, a } => {
                let va = rregs[a as usize];
                let out = &mut rregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l].abs();
                }
            }
            FlatOp::SqrtR { dst, a } => {
                let va = rregs[a as usize];
                let mut out = [0.0f64; 8];
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if va[l] < 0.0 {
                        return Err(());
                    }
                    out[l] = va[l].sqrt();
                }
                rregs[dst as usize] = out;
            }
            FlatOp::SinDeg { dst, a } => {
                rregs[dst as usize] =
                    eval_trig_x8_masked(TrigKind::Sin, rregs[a as usize], active_mask);
            }
            FlatOp::CosDeg { dst, a } => {
                rregs[dst as usize] =
                    eval_trig_x8_masked(TrigKind::Cos, rregs[a as usize], active_mask);
            }
            FlatOp::AtanDeg { dst, a, b } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let mut out = [0.0f64; 8];
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out[l] = ps_atan(va[l], vb[l]).map_err(|_| ())?;
                }
                rregs[dst as usize] = out;
            }
            FlatOp::ExpR { dst, a, b } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let mut out = [0.0f64; 8];
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out[l] = safe_pow(va[l], vb[l]).map_err(|_| ())?;
                }
                rregs[dst as usize] = out;
            }
            FlatOp::LnR { dst, a } => {
                let va = rregs[a as usize];
                let mut out = [0.0f64; 8];
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if va[l] <= 0.0 {
                        return Err(());
                    }
                    out[l] = va[l].ln();
                }
                rregs[dst as usize] = out;
            }
            FlatOp::LogR { dst, a } => {
                let va = rregs[a as usize];
                let mut out = [0.0f64; 8];
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if va[l] <= 0.0 {
                        return Err(());
                    }
                    out[l] = va[l].log10();
                }
                rregs[dst as usize] = out;
            }
            FlatOp::FloorR { dst, a } => {
                let va = rregs[a as usize];
                let out = &mut rregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l].floor();
                }
            }
            FlatOp::CeilR { dst, a } => {
                let va = rregs[a as usize];
                let out = &mut rregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l].ceil();
                }
            }
            FlatOp::RoundR { dst, a } => {
                let va = rregs[a as usize];
                let out = &mut rregs[dst as usize];
                for l in 0..8 {
                    out[l] = ps_round(va[l]);
                }
            }
            FlatOp::TruncR { dst, a } => {
                let va = rregs[a as usize];
                let out = &mut rregs[dst as usize];
                for l in 0..8 {
                    out[l] = va[l].trunc();
                }
            }

            // Exact non-FMA fused ops (SIMD `[f64; 8]`!)
            FlatOp::MulAddR { dst, a, b, c } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let vc = rregs[c as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = (va[l] * vb[l]) + vc[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::MulConstAddR { dst, a, k, b } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = (va[l] * k) + vb[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::MulMulConstAddR { dst, a, b, k, c } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let vc = rregs[c as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = ((va[l] * vb[l]) * k) + vc[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::NegSubAddR { dst, a, b, c } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let vc = rregs[c as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = (-(va[l] - vb[l])) + vc[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::SubAddR { dst, a, b, c } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let vc = rregs[c as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = (va[l] - vb[l]) + vc[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }
            FlatOp::AbsSubAddR { dst, a, b, c } => {
                let va = rregs[a as usize];
                let vb = rregs[b as usize];
                let vc = rregs[c as usize];
                let mut out = [0.0f64; 8];
                for l in 0..8 {
                    out[l] = (va[l] - vb[l]).abs() + vc[l];
                }
                check_finite_masked(&out, active_mask)?;
                rregs[dst as usize] = out;
            }

            // Exact 8-wide short-circuiting trig-product comparison!
            FlatOp::TrigMulCmp {
                dst,
                x_reg,
                x_trig,
                y_reg,
                y_trig,
                u_reg,
                u_const,
                cmp,
                abs_prod,
            } => {
                let t1 = eval_trig_x8_masked(x_trig, rregs[x_reg as usize], active_mask);
                let u_vals = if u_reg == u16::MAX {
                    [u_const; 8]
                } else {
                    rregs[u_reg as usize]
                };

                let mut res_mask = 0u8;
                let mut need_y_mask = 0u8;
                let mut m = active_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    match cmp.short_circuit_bounded_mul(t1[l].abs(), u_vals[l], abs_prod) {
                        Some(true) => res_mask |= 1u8 << l,
                        Some(false) => {}
                        None => need_y_mask |= 1u8 << l,
                    }
                }

                if need_y_mask != 0 {
                    let vy = rregs[y_reg as usize];
                    if need_y_mask.count_ones() >= 4 {
                        let t2 = eval_trig_x8_masked(y_trig, vy, need_y_mask);
                        let mut nm = need_y_mask;
                        while nm != 0 {
                            let l = nm.trailing_zeros() as usize;
                            nm &= nm - 1;
                            let prod = t1[l] * t2[l];
                            let lhs = if abs_prod { prod.abs() } else { prod };
                            if cmp.eval(lhs, u_vals[l]) {
                                res_mask |= 1u8 << l;
                            }
                        }
                    } else {
                        let mut nm = need_y_mask;
                        while nm != 0 {
                            let l = nm.trailing_zeros() as usize;
                            nm &= nm - 1;
                            let t2 = eval_trig_scalar(y_trig, vy[l]);
                            let prod = t1[l] * t2;
                            let lhs = if abs_prod { prod.abs() } else { prod };
                            if cmp.eval(lhs, u_vals[l]) {
                                res_mask |= 1u8 << l;
                            }
                        }
                    }
                }
                bregs[dst as usize] = res_mask;
            }

            FlatOp::EqR { dst, a, b } => {
                let (va, vb) = (rregs[a as usize], rregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] == vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::NeR { dst, a, b } => {
                let (va, vb) = (rregs[a as usize], rregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] != vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::LtR { dst, a, b } => {
                let (va, vb) = (rregs[a as usize], rregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] < vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::LeR { dst, a, b } => {
                let (va, vb) = (rregs[a as usize], rregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] <= vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::GtR { dst, a, b } => {
                let (va, vb) = (rregs[a as usize], rregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] > vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::GeR { dst, a, b } => {
                let (va, vb) = (rregs[a as usize], rregs[b as usize]);
                let mut mask = 0u8;
                for l in 0..8 {
                    mask |= u8::from(va[l] >= vb[l]) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::LtConstR { dst, a, c } => {
                let va = rregs[a as usize];
                let mut mask = 0u8;
                for (l, &v) in va.iter().enumerate() {
                    mask |= u8::from(v < c) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::LeConstR { dst, a, c } => {
                let va = rregs[a as usize];
                let mut mask = 0u8;
                for (l, &v) in va.iter().enumerate() {
                    mask |= u8::from(v <= c) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::GtConstR { dst, a, c } => {
                let va = rregs[a as usize];
                let mut mask = 0u8;
                for (l, &v) in va.iter().enumerate() {
                    mask |= u8::from(v > c) << l;
                }
                bregs[dst as usize] = mask;
            }
            FlatOp::GeConstR { dst, a, c } => {
                let va = rregs[a as usize];
                let mut mask = 0u8;
                for (l, &v) in va.iter().enumerate() {
                    mask |= u8::from(v >= c) << l;
                }
                bregs[dst as usize] = mask;
            }

            FlatOp::BoolAnd { dst, a, b } => {
                bregs[dst as usize] = bregs[a as usize] & bregs[b as usize]
            }
            FlatOp::BoolOr { dst, a, b } => {
                bregs[dst as usize] = bregs[a as usize] | bregs[b as usize]
            }
            FlatOp::BoolXor { dst, a, b } => {
                bregs[dst as usize] = bregs[a as usize] ^ bregs[b as usize]
            }
            FlatOp::BoolNot { dst, a } => bregs[dst as usize] = !bregs[a as usize],
            FlatOp::EqB { dst, a, b } => {
                bregs[dst as usize] = !(bregs[a as usize] ^ bregs[b as usize])
            }
            FlatOp::NeB { dst, a, b } => {
                bregs[dst as usize] = bregs[a as usize] ^ bregs[b as usize]
            }

            FlatOp::Branch {
                cond,
                then_len,
                else_len,
                merges_start,
                merges_len,
            } => {
                let t_start = pc + 1;
                let e_start = t_start + then_len as usize;
                let end = e_start + else_len as usize;
                let m_slice =
                    &merges[merges_start as usize..(merges_start as usize + merges_len as usize)];
                let c_mask = bregs[cond as usize];
                let then_mask = c_mask & active_mask;
                let else_mask = (!c_mask) & active_mask;

                if then_mask == 0 {
                    // ALL active lanes take `else` (99.9% of iterations for rare traps!)
                    if else_len > 0 {
                        exec_flat_ops_batch8(
                            &ops[e_start..end],
                            merges,
                            rregs,
                            iregs,
                            bregs,
                            else_mask,
                        )?;
                    }
                    for m in m_slice {
                        match m.ty {
                            RegType::Real => rregs[m.dst as usize] = rregs[m.else_src as usize],
                            RegType::Int => iregs[m.dst as usize] = iregs[m.else_src as usize],
                            RegType::Bool => bregs[m.dst as usize] = bregs[m.else_src as usize],
                        }
                    }
                } else if else_mask == 0 {
                    // ALL active lanes take `then`
                    if then_len > 0 {
                        exec_flat_ops_batch8(
                            &ops[t_start..e_start],
                            merges,
                            rregs,
                            iregs,
                            bregs,
                            then_mask,
                        )?;
                    }
                    for m in m_slice {
                        match m.ty {
                            RegType::Real => rregs[m.dst as usize] = rregs[m.then_src as usize],
                            RegType::Int => iregs[m.dst as usize] = iregs[m.then_src as usize],
                            RegType::Bool => bregs[m.dst as usize] = bregs[m.then_src as usize],
                        }
                    }
                } else {
                    // Divergent inner branch: execute only the needed branches with exact lane masks!
                    if then_len > 0 {
                        exec_flat_ops_batch8(
                            &ops[t_start..e_start],
                            merges,
                            rregs,
                            iregs,
                            bregs,
                            then_mask,
                        )?;
                    }
                    if else_len > 0 {
                        exec_flat_ops_batch8(
                            &ops[e_start..end],
                            merges,
                            rregs,
                            iregs,
                            bregs,
                            else_mask,
                        )?;
                    }
                    for m in m_slice {
                        match m.ty {
                            RegType::Bool => {
                                let tv = bregs[m.then_src as usize];
                                let ev = bregs[m.else_src as usize];
                                bregs[m.dst as usize] = (tv & then_mask) | (ev & !then_mask);
                            }
                            RegType::Int => {
                                let tv = iregs[m.then_src as usize];
                                let ev = iregs[m.else_src as usize];
                                let mut out = [0i32; 8];
                                for l in 0..8 {
                                    out[l] = if (then_mask >> l) & 1 != 0 {
                                        tv[l]
                                    } else {
                                        ev[l]
                                    };
                                }
                                iregs[m.dst as usize] = out;
                            }
                            RegType::Real => {
                                let tv = rregs[m.then_src as usize];
                                let ev = rregs[m.else_src as usize];
                                let mut out = [0.0f64; 8];
                                for l in 0..8 {
                                    out[l] = if (then_mask >> l) & 1 != 0 {
                                        tv[l]
                                    } else {
                                        ev[l]
                                    };
                                }
                                rregs[m.dst as usize] = out;
                            }
                        }
                    }
                }
                pc = end;
                continue;
            }
        }
        pc += 1;
    }
    Ok(())
}

/// 8-wide active-lane SIMD entry point for `FlatRepeatKernel`!
pub(crate) fn exec_flat_repeat_batch8(
    lp: &RepeatLoop,
    kernel: &FlatRepeatKernel,
    regs: &mut [[u64; 8]],
) -> Result<(), ()> {
    if let Some(ref plan) = kernel.escape2d_plan
        && exec_escape2d_batch8(lp, kernel, plan, regs).is_ok()
    {
        return Ok(());
    }
    let mut rregs = [[0.0f64; 8]; MAX_FLAT_REAL_REGS];
    let mut iregs = [[0i32; 8]; MAX_FLAT_INT_REGS];
    let mut bregs = [0u8; MAX_FLAT_BOOL_REGS];

    for &(outer, loc, ty) in &kernel.invariant_loads {
        let src = regs[outer as usize];
        match ty {
            RegType::Bool => {
                let mut m = 0u8;
                for (l, &s) in src.iter().enumerate() {
                    m |= u8::from(s != 0) << l;
                }
                bregs[loc as usize] = m;
            }
            RegType::Int => {
                let dst = &mut iregs[loc as usize];
                for l in 0..8 {
                    dst[l] = src[l] as u32 as i32;
                }
            }
            RegType::Real => {
                let dst = &mut rregs[loc as usize];
                for l in 0..8 {
                    dst[l] = f64::from_bits(src[l]);
                }
            }
        }
    }

    let k = kernel.state_in_locals.len();
    for i in 0..k {
        let (loc, ty) = kernel.state_in_locals[i];
        let src = regs[lp.init_regs[i] as usize];
        match ty {
            RegType::Bool => {
                let mut m = 0u8;
                for (l, &s) in src.iter().enumerate() {
                    m |= u8::from(s != 0) << l;
                }
                bregs[loc as usize] = m;
            }
            RegType::Int => {
                let dst = &mut iregs[loc as usize];
                for l in 0..8 {
                    dst[l] = src[l] as u32 as i32;
                }
            }
            RegType::Real => {
                let dst = &mut rregs[loc as usize];
                for l in 0..8 {
                    dst[l] = f64::from_bits(src[l]);
                }
            }
        }
    }

    let mut tmp_r = [[0.0f64; 8]; MAX_STATE_SLOTS];
    let mut tmp_i = [[0i32; 8]; MAX_STATE_SLOTS];
    let mut tmp_b = [0u8; MAX_STATE_SLOTS];

    let mut tor_r = [[0.0f64; 8]; MAX_STATE_SLOTS];
    let mut tor_i = [[0i32; 8]; MAX_STATE_SLOTS];
    let mut tor_b = [0u8; MAX_STATE_SLOTS];
    let mut tor_cnt = [[0u64; 8]; MAX_STATE_SLOTS];

    let has_extras = !kernel.final_extra_locals.is_empty();
    let mut saved_extras: Vec<[u64; 8]> = if has_extras {
        vec![[0u64; 8]; kernel.final_extra_locals.len()]
    } else {
        Vec::new()
    };
    let mut extras_saved_mask = 0u8;

    let mut active_mask: u8 = 0xFF;
    let mut power: usize = 1;
    let mut lam: usize = 0;
    let mut iter: usize = 0;

    for (idx, &loc) in kernel.brent_real_locals.iter().enumerate() {
        tor_r[idx] = rregs[loc as usize];
    }
    for (idx, &loc) in kernel.brent_int_locals.iter().enumerate() {
        tor_i[idx] = iregs[loc as usize];
    }
    for (idx, &loc) in kernel.brent_bool_locals.iter().enumerate() {
        tor_b[idx] = bregs[loc as usize];
    }
    for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
        for l in 0..8 {
            tor_cnt[idx][l] = match ty {
                RegType::Real => rregs[loc as usize][l].to_bits(),
                RegType::Int => iregs[loc as usize][l] as u32 as u64,
                RegType::Bool => 0,
            };
        }
    }

    let ops = &kernel.ops;
    let merges = &kernel.merges;
    let guard = kernel.guard_exit;
    let check_fixed_point_1 = guard.is_none() && !has_extras;

    while iter < lp.count && active_mask != 0 {
        // Drop down to tight scalar `FlatRepeatKernel` when only 1–2 lanes remain with >= 16 iters left!
        if active_mask.count_ones() <= 2 && lp.count - iter >= 16 {
            let mut rem_mask = active_mask;
            while rem_mask != 0 {
                let l = rem_mask.trailing_zeros() as usize;
                rem_mask &= rem_mask - 1;

                let mut sr = [0.0f64; MAX_FLAT_REAL_REGS];
                let mut si = [0i32; MAX_FLAT_INT_REGS];
                let mut sb = [false; MAX_FLAT_BOOL_REGS];
                for &(outer, loc, ty) in &kernel.invariant_loads {
                    let raw = regs[outer as usize][l];
                    match ty {
                        RegType::Real => sr[loc as usize] = f64::from_bits(raw),
                        RegType::Int => si[loc as usize] = raw as u32 as i32,
                        RegType::Bool => sb[loc as usize] = raw != 0,
                    }
                }
                for i in 0..k {
                    let (loc, ty) = kernel.state_in_locals[i];
                    match ty {
                        RegType::Real => sr[loc as usize] = rregs[loc as usize][l],
                        RegType::Int => si[loc as usize] = iregs[loc as usize][l],
                        RegType::Bool => sb[loc as usize] = (bregs[loc as usize] >> l) & 1 != 0,
                    }
                }

                run_flat_scalar_from(lp, kernel, &mut sr, &mut si, &mut sb, iter)?;

                for i in 0..k {
                    let (loc, ty) = kernel.state_in_locals[i];
                    match ty {
                        RegType::Real => rregs[loc as usize][l] = sr[loc as usize],
                        RegType::Int => iregs[loc as usize][l] = si[loc as usize],
                        RegType::Bool => {
                            if sb[loc as usize] {
                                bregs[loc as usize] |= 1u8 << l;
                            } else {
                                bregs[loc as usize] &= !(1u8 << l);
                            }
                        }
                    }
                }
                if has_extras {
                    for (ei, &(loc, ty, _)) in kernel.final_extra_locals.iter().enumerate() {
                        saved_extras[ei][l] = match ty {
                            RegType::Real => sr[loc as usize].to_bits(),
                            RegType::Int => si[loc as usize] as u32 as u64,
                            RegType::Bool => u64::from(sb[loc as usize]),
                        };
                    }
                    extras_saved_mask |= 1u8 << l;
                }
            }
            break;
        }

        if lam == power {
            for (idx, &loc) in kernel.brent_real_locals.iter().enumerate() {
                tor_r[idx] = rregs[loc as usize];
            }
            for (idx, &loc) in kernel.brent_int_locals.iter().enumerate() {
                tor_i[idx] = iregs[loc as usize];
            }
            for (idx, &loc) in kernel.brent_bool_locals.iter().enumerate() {
                tor_b[idx] = bregs[loc as usize];
            }
            for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
                for l in 0..8 {
                    tor_cnt[idx][l] = match ty {
                        RegType::Real => rregs[loc as usize][l].to_bits(),
                        RegType::Int => iregs[loc as usize][l] as u32 as u64,
                        RegType::Bool => 0,
                    };
                }
            }
            power <<= 1;
            lam = 0;
        }

        if let Some(g) = guard {
            exec_flat_ops_batch8(
                &ops[..g.guard_prefix_end],
                merges,
                &mut rregs,
                &mut iregs,
                &mut bregs,
                active_mask,
            )?;
            let pass_mask = if g.exit_on_false {
                bregs[g.cond_breg as usize]
            } else {
                !bregs[g.cond_breg as usize]
            };
            active_mask &= pass_mask;
            if active_mask == 0 {
                break;
            }
            exec_flat_ops_batch8(
                &ops[g.guard_prefix_end..],
                merges,
                &mut rregs,
                &mut iregs,
                &mut bregs,
                active_mask,
            )?;
        } else {
            exec_flat_ops_batch8(ops, merges, &mut rregs, &mut iregs, &mut bregs, active_mask)?;
        }

        // Alias-safe state update for active lanes ONLY!
        for i in 0..k {
            let (out_loc, ty) = kernel.state_out_locals[i];
            match ty {
                RegType::Real => tmp_r[i] = rregs[out_loc as usize],
                RegType::Int => tmp_i[i] = iregs[out_loc as usize],
                RegType::Bool => tmp_b[i] = bregs[out_loc as usize],
            }
        }

        // Immediate 1-step exact fixed-point detection when `guard_exit` is absent:
        // deactivates any lane whose non-counter state is bit-identical to pre-step state!
        let mut fp_mask = 0u8;
        let mut fp_prev_cnt = [[0u64; 8]; MAX_STATE_SLOTS];
        if check_fixed_point_1 {
            fp_mask = active_mask;
            for &slot in &lp.brent_state_slots {
                let (in_loc, ty) = kernel.state_in_locals[slot];
                match ty {
                    RegType::Real => {
                        let prev = rregs[in_loc as usize];
                        let next = tmp_r[slot];
                        let mut m = fp_mask;
                        while m != 0 {
                            let l = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if prev[l].to_bits() != next[l].to_bits() {
                                fp_mask &= !(1u8 << l);
                            }
                        }
                    }
                    RegType::Int => {
                        let prev = iregs[in_loc as usize];
                        let next = tmp_i[slot];
                        let mut m = fp_mask;
                        while m != 0 {
                            let l = m.trailing_zeros() as usize;
                            m &= m - 1;
                            if prev[l] != next[l] {
                                fp_mask &= !(1u8 << l);
                            }
                        }
                    }
                    RegType::Bool => {
                        fp_mask &= !(bregs[in_loc as usize] ^ tmp_b[slot]);
                    }
                }
                if fp_mask == 0 {
                    break;
                }
            }
            if fp_mask != 0 {
                for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
                    let mut m = fp_mask;
                    while m != 0 {
                        let l = m.trailing_zeros() as usize;
                        m &= m - 1;
                        fp_prev_cnt[idx][l] = match ty {
                            RegType::Real => rregs[loc as usize][l].to_bits(),
                            RegType::Int => iregs[loc as usize][l] as u32 as u64,
                            RegType::Bool => 0,
                        };
                    }
                }
            }
        }

        if active_mask == 0xFF {
            for i in 0..k {
                let (in_loc, ty) = kernel.state_in_locals[i];
                match ty {
                    RegType::Real => rregs[in_loc as usize] = tmp_r[i],
                    RegType::Int => iregs[in_loc as usize] = tmp_i[i],
                    RegType::Bool => bregs[in_loc as usize] = tmp_b[i],
                }
            }
        } else {
            for i in 0..k {
                let (in_loc, ty) = kernel.state_in_locals[i];
                match ty {
                    RegType::Bool => {
                        let prev = bregs[in_loc as usize];
                        bregs[in_loc as usize] = (tmp_b[i] & active_mask) | (prev & !active_mask);
                    }
                    RegType::Int => {
                        let dst = &mut iregs[in_loc as usize];
                        let src = &tmp_i[i];
                        let mut m = active_mask;
                        while m != 0 {
                            let l = m.trailing_zeros() as usize;
                            m &= m - 1;
                            dst[l] = src[l];
                        }
                    }
                    RegType::Real => {
                        let dst = &mut rregs[in_loc as usize];
                        let src = &tmp_r[i];
                        let mut m = active_mask;
                        while m != 0 {
                            let l = m.trailing_zeros() as usize;
                            m &= m - 1;
                            dst[l] = src[l];
                        }
                    }
                }
            }
        }

        iter += 1;
        lam += 1;

        if fp_mask != 0 {
            let remaining = lp.count - iter;
            if remaining == 0 {
                break;
            }
            let mut mm = fp_mask;
            while mm != 0 {
                let l = mm.trailing_zeros() as usize;
                mm &= mm - 1;
                let mut lane_prev_cnt = [0u64; MAX_STATE_SLOTS];
                let mut lane_cur_r = [0.0f64; MAX_FLAT_REAL_REGS];
                let mut lane_cur_i = [0i32; MAX_FLAT_INT_REGS];
                for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
                    lane_prev_cnt[idx] = fp_prev_cnt[idx][l];
                    match ty {
                        RegType::Real => lane_cur_r[loc as usize] = rregs[loc as usize][l],
                        RegType::Int => lane_cur_i[loc as usize] = iregs[loc as usize][l],
                        RegType::Bool => {}
                    }
                }
                if can_advance_counters_scalar(
                    &lp.linear_counters,
                    &kernel.linear_counter_locals,
                    &lane_cur_r,
                    &lane_cur_i,
                    &lane_prev_cnt,
                    remaining,
                    1,
                ) {
                    for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
                        match ty {
                            RegType::Real => {
                                let cur = rregs[loc as usize][l];
                                let prev = f64::from_bits(lane_prev_cnt[idx]);
                                if cur.to_bits() != prev.to_bits() {
                                    rregs[loc as usize][l] =
                                        cur + (remaining as f64) * (cur - prev);
                                }
                            }
                            RegType::Int => {
                                let cur = i64::from(iregs[loc as usize][l]);
                                let prev = i64::from(lane_prev_cnt[idx] as u32 as i32);
                                if cur != prev {
                                    iregs[loc as usize][l] =
                                        (cur + (remaining as i64) * (cur - prev)) as i32;
                                }
                            }
                            RegType::Bool => {}
                        }
                    }
                    active_mask &= !(1u8 << l);
                }
            }
            if active_mask == 0 {
                break;
            }
        }

        // Strided exact Brent check across all active lanes!
        if lam <= 8 || (lam & 7) == 0 {
            let mut matched_mask = active_mask;
            for (idx, &loc) in kernel.brent_real_locals.iter().enumerate() {
                let cur = rregs[loc as usize];
                let tor = tor_r[idx];
                let mut m = matched_mask;
                while m != 0 {
                    let l = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if cur[l].to_bits() != tor[l].to_bits() {
                        matched_mask &= !(1u8 << l);
                    }
                }
                if matched_mask == 0 {
                    break;
                }
            }
            if matched_mask != 0 {
                for (idx, &loc) in kernel.brent_int_locals.iter().enumerate() {
                    let cur = iregs[loc as usize];
                    let tor = tor_i[idx];
                    let mut m = matched_mask;
                    while m != 0 {
                        let l = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if cur[l] != tor[l] {
                            matched_mask &= !(1u8 << l);
                        }
                    }
                    if matched_mask == 0 {
                        break;
                    }
                }
            }
            if matched_mask != 0 {
                for (idx, &loc) in kernel.brent_bool_locals.iter().enumerate() {
                    matched_mask &= !(bregs[loc as usize] ^ tor_b[idx]);
                }
            }

            if matched_mask != 0 {
                let remaining = lp.count - iter;
                let skips = remaining / lam;
                if skips > 0 {
                    let mut mm = matched_mask;
                    while mm != 0 {
                        let l = mm.trailing_zeros() as usize;
                        mm &= mm - 1;

                        // Check if this lane's linear counters can be advanced exactly!
                        let mut lane_tor_cnt = [0u64; MAX_STATE_SLOTS];
                        let mut lane_cur_r = [0.0f64; MAX_FLAT_REAL_REGS];
                        let mut lane_cur_i = [0i32; MAX_FLAT_INT_REGS];
                        for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
                            lane_tor_cnt[idx] = tor_cnt[idx][l];
                            match ty {
                                RegType::Real => lane_cur_r[loc as usize] = rregs[loc as usize][l],
                                RegType::Int => lane_cur_i[loc as usize] = iregs[loc as usize][l],
                                RegType::Bool => {}
                            }
                        }
                        if !can_advance_counters_scalar(
                            &lp.linear_counters,
                            &kernel.linear_counter_locals,
                            &lane_cur_r,
                            &lane_cur_i,
                            &lane_tor_cnt,
                            skips,
                            lam,
                        ) {
                            continue;
                        }

                        // Advance linear counters for lane `l`!
                        for (idx, &(loc, ty)) in kernel.linear_counter_locals.iter().enumerate() {
                            match ty {
                                RegType::Real => {
                                    let cur = rregs[loc as usize][l];
                                    let tor = f64::from_bits(tor_cnt[idx][l]);
                                    if cur.to_bits() != tor.to_bits() {
                                        rregs[loc as usize][l] = cur + (skips as f64) * (cur - tor);
                                    }
                                }
                                RegType::Int => {
                                    let cur = i64::from(iregs[loc as usize][l]);
                                    let tor = i64::from(tor_cnt[idx][l] as u32 as i32);
                                    if cur != tor {
                                        iregs[loc as usize][l] =
                                            (cur + (skips as i64) * (cur - tor)) as i32;
                                    }
                                }
                                RegType::Bool => {}
                            }
                        }

                        let tail_start = iter + skips * lam;
                        if tail_start < lp.count {
                            // Run remaining `< lam` tail iterations scalar on lane `l`!
                            let mut sr = [0.0f64; MAX_FLAT_REAL_REGS];
                            let mut si = [0i32; MAX_FLAT_INT_REGS];
                            let mut sb = [false; MAX_FLAT_BOOL_REGS];
                            for &(outer, loc, ty) in &kernel.invariant_loads {
                                let raw = regs[outer as usize][l];
                                match ty {
                                    RegType::Real => sr[loc as usize] = f64::from_bits(raw),
                                    RegType::Int => si[loc as usize] = raw as u32 as i32,
                                    RegType::Bool => sb[loc as usize] = raw != 0,
                                }
                            }
                            for i in 0..k {
                                let (loc, ty) = kernel.state_in_locals[i];
                                match ty {
                                    RegType::Real => sr[loc as usize] = rregs[loc as usize][l],
                                    RegType::Int => si[loc as usize] = iregs[loc as usize][l],
                                    RegType::Bool => {
                                        sb[loc as usize] = (bregs[loc as usize] >> l) & 1 != 0
                                    }
                                }
                            }
                            run_flat_scalar_from(
                                lp, kernel, &mut sr, &mut si, &mut sb, tail_start,
                            )?;
                            for i in 0..k {
                                let (loc, ty) = kernel.state_in_locals[i];
                                match ty {
                                    RegType::Real => rregs[loc as usize][l] = sr[loc as usize],
                                    RegType::Int => iregs[loc as usize][l] = si[loc as usize],
                                    RegType::Bool => {
                                        if sb[loc as usize] {
                                            bregs[loc as usize] |= 1u8 << l;
                                        } else {
                                            bregs[loc as usize] &= !(1u8 << l);
                                        }
                                    }
                                }
                            }
                            if has_extras {
                                for (ei, &(loc, ty, _)) in
                                    kernel.final_extra_locals.iter().enumerate()
                                {
                                    saved_extras[ei][l] = match ty {
                                        RegType::Real => sr[loc as usize].to_bits(),
                                        RegType::Int => si[loc as usize] as u32 as u64,
                                        RegType::Bool => u64::from(sb[loc as usize]),
                                    };
                                }
                                extras_saved_mask |= 1u8 << l;
                            }
                        } else if has_extras {
                            for (ei, &(loc, ty, _)) in kernel.final_extra_locals.iter().enumerate()
                            {
                                saved_extras[ei][l] = match ty {
                                    RegType::Real => rregs[loc as usize][l].to_bits(),
                                    RegType::Int => iregs[loc as usize][l] as u32 as u64,
                                    RegType::Bool => u64::from((bregs[loc as usize] >> l) & 1 != 0),
                                };
                            }
                            extras_saved_mask |= 1u8 << l;
                        }

                        active_mask &= !(1u8 << l);
                    }
                }
            }
        }
    }

    // Export final loop state to `lp.exit_regs` and `lp.final_extras`.
    for i in 0..k {
        let (loc, ty) = kernel.state_in_locals[i];
        let dst = &mut regs[lp.exit_regs[i] as usize];
        match ty {
            RegType::Bool => {
                let m = bregs[loc as usize];
                for (l, d) in dst.iter_mut().enumerate() {
                    *d = u64::from((m >> l) & 1 != 0);
                }
            }
            RegType::Int => {
                let src = iregs[loc as usize];
                for l in 0..8 {
                    dst[l] = src[l] as u32 as u64;
                }
            }
            RegType::Real => {
                let src = rregs[loc as usize];
                for l in 0..8 {
                    dst[l] = src[l].to_bits();
                }
            }
        }
    }
    for (ei, &(loc, ty, ex)) in kernel.final_extra_locals.iter().enumerate() {
        let dst = &mut regs[ex as usize];
        for l in 0..8 {
            if (extras_saved_mask >> l) & 1 != 0 {
                dst[l] = saved_extras[ei][l];
            } else {
                dst[l] = match ty {
                    RegType::Real => rregs[loc as usize][l].to_bits(),
                    RegType::Int => iregs[loc as usize][l] as u32 as u64,
                    RegType::Bool => u64::from((bregs[loc as usize] >> l) & 1 != 0),
                };
            }
        }
    }
    Ok(())
}
