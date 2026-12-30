//! ISO 32000-1 §7.10.5 Type 4 (PostScript Calculator) Functions.
//!
//! Parses PostScript calculator streams into a structured, extensible IR (`PsProgram` / `PsInstr`)
//! designed so later phases can lower it directly into a register IR / SIMD evaluator.

use std::fmt;
use std::sync::{Arc, OnceLock};

use nova_core::{Budget, NovaError, NovaResult};

use crate::compiler::{
    CompileStats, CompiledProgram, EvalStatus, eval_compiled_batch8, eval_compiled_batch64,
    eval_compiled_scalar,
};
use crate::validate_pairs;

/// Maximum nested `{ ... }` block depth accepted by the Type 4 parser by default.
pub const DEFAULT_MAX_PARSE_DEPTH: usize = 64;

/// Total AST nodes across all procedures, independent of which branches execute.
pub(crate) const MAX_INSTRUCTIONS: usize = 2_000_000;

/// A single runtime value on the PostScript operand stack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PsValue {
    Int(i32),
    Real(f64),
    Bool(bool),
}

impl PsValue {
    #[inline]
    pub fn as_f64(self) -> NovaResult<f64> {
        match self {
            Self::Int(i) => Ok(f64::from(i)),
            Self::Real(r) => Ok(r),
            Self::Bool(_) => Err(NovaError::Function(
                "Type 4 PS: expected number, got boolean".into(),
            )),
        }
    }

    #[inline]
    pub fn as_i32(self) -> NovaResult<i32> {
        match self {
            Self::Int(i) => Ok(i),
            Self::Real(_) => Err(NovaError::Function(
                "Type 4 PS: expected integer, got real".into(),
            )),
            Self::Bool(_) => Err(NovaError::Function(
                "Type 4 PS: expected integer, got boolean".into(),
            )),
        }
    }

    #[inline]
    pub fn as_bool(self) -> NovaResult<bool> {
        match self {
            Self::Bool(b) => Ok(b),
            _ => Err(NovaError::Function(
                "Type 4 PS: expected boolean operand".into(),
            )),
        }
    }
}

/// Complete ISO 32000-1 Table 42 operator set (excluding `true`/`false`/`if`/`ifelse`,
/// which are represented directly as structured IR nodes in `PsInstr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PsOp {
    // Arithmetic operators
    Abs,
    Add,
    Atan,
    Ceiling,
    Cos,
    Cvi,
    Cvr,
    Div,
    Exp,
    Floor,
    Idiv,
    Ln,
    Log,
    Mod,
    Mul,
    Neg,
    Round,
    Sin,
    Sqrt,
    Sub,
    Truncate,
    // Relational, boolean, and bitwise operators
    And,
    Bitshift,
    Eq,
    Ge,
    Gt,
    Le,
    Lt,
    Ne,
    Not,
    Or,
    Xor,
    // Stack operators
    Copy,
    Dup,
    Exch,
    Index,
    Pop,
    Roll,
}

/// Structured PostScript calculator instruction / AST node.
#[derive(Debug, Clone, PartialEq)]
pub enum PsInstr {
    PushInt(i32),
    PushReal(f64),
    PushBool(bool),
    Op(PsOp),
    If(Vec<PsInstr>),
    IfElse {
        then_branch: Vec<PsInstr>,
        else_branch: Vec<PsInstr>,
    },
}

/// Parsed Type 4 PostScript calculator program.
#[derive(Debug, Clone, PartialEq)]
pub struct PsProgram {
    pub body: Vec<PsInstr>,
}

/// A PDF Type 4 function. Clones share an immutable definition and its plan.
/// Field reads go through Deref. Replacing the definition requires parsing a
/// new function, so no change can leave a cached plan stale.
///
/// ```compile_fail
/// fn change(f: &mut nova_ps::PostScriptFunction) {
///     f.program.body.clear();
/// }
/// ```
#[derive(Clone)]
pub struct PostScriptFunction(Arc<PostScriptDefinition>);

/// Read-only view of the inputs to Type 4 compilation.
pub struct PostScriptDefinition {
    pub domain: Vec<(f64, f64)>,
    pub range: Vec<(f64, f64)>,
    pub program: PsProgram,
    compiled: OnceLock<CompiledProgram>,
}

impl std::ops::Deref for PostScriptFunction {
    type Target = PostScriptDefinition;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Debug for PostScriptFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PostScriptFunction")
            .field("domain", &self.domain)
            .field("range", &self.range)
            .field("program", &self.program)
            .finish()
    }
}

impl PartialEq for PostScriptFunction {
    fn eq(&self, other: &Self) -> bool {
        self.domain == other.domain && self.range == other.range && self.program == other.program
    }
}

impl PostScriptFunction {
    /// Parses a Type 4 PostScript calculator stream (`{ ... }`) and validates its domain/range.
    pub fn parse(
        domain: Vec<(f64, f64)>,
        range: Vec<(f64, f64)>,
        source: &[u8],
    ) -> NovaResult<Self> {
        Self::parse_with_max_depth(domain, range, source, DEFAULT_MAX_PARSE_DEPTH)
    }

    /// Parses a Type 4 PostScript calculator stream with an explicit procedure nesting depth cap.
    pub fn parse_with_max_depth(
        domain: Vec<(f64, f64)>,
        range: Vec<(f64, f64)>,
        source: &[u8],
        max_depth: usize,
    ) -> NovaResult<Self> {
        if domain.is_empty() {
            return Err(NovaError::Function(
                "Type 4 function: Domain must not be empty".into(),
            ));
        }
        if range.is_empty() {
            return Err(NovaError::Function(
                "Type 4 function: Range must not be empty".into(),
            ));
        }
        validate_pairs(&domain, "Domain")?;
        validate_pairs(&range, "Range")?;

        let program = parse_program(source, max_depth)?;
        Ok(Self(Arc::new(PostScriptDefinition {
            domain,
            range,
            program,
            compiled: OnceLock::new(),
        })))
    }

    pub fn num_inputs(&self) -> usize {
        self.domain.len()
    }

    pub fn num_outputs(&self) -> usize {
        self.range.len()
    }

    #[inline]
    fn get_compiled(&self) -> &CompiledProgram {
        self.compiled
            .get_or_init(|| CompiledProgram::compile(&self.program, &self.domain, &self.range))
    }

    #[cfg(test)]
    pub(crate) fn get_compiled_for_test(&self) -> &CompiledProgram {
        self.get_compiled()
    }

    /// Returns compilation diagnostics (compiles once lazily if not yet compiled).
    pub fn compile_stats(&self) -> CompileStats {
        self.get_compiled().stats()
    }

    /// Evaluates the PostScript calculator function within `budget`, using the optimizing
    /// register compiler with automatic transparent fallback to the reference stack interpreter.
    pub fn eval(&self, inputs: &[f64], outputs: &mut [f64], budget: &Budget) -> NovaResult<()> {
        let m = self.domain.len();
        let n = self.range.len();
        if inputs.len() != m {
            return Err(NovaError::Function(format!(
                "Type 4 function: expected {m} inputs, got {}",
                inputs.len()
            )));
        }
        if outputs.len() != n {
            return Err(NovaError::Function(format!(
                "Type 4 function: expected {n} outputs, got {}",
                outputs.len()
            )));
        }

        if let CompiledProgram::Compiled(ref compiled_fn) = *self.get_compiled() {
            match eval_compiled_scalar(
                compiled_fn,
                &self.domain,
                &self.range,
                inputs,
                outputs,
                budget,
            ) {
                EvalStatus::Ok => return Ok(()),
                EvalStatus::Err(e) => return Err(e),
                EvalStatus::Bailout => {}
            }
        }

        self.eval_reference(inputs, outputs, budget)
    }

    /// Evaluates a batch of 2D `(x, y)` points into `n_out` output channels (up to 4) using
    /// 8-wide auto-vectorized execution where possible, falling back cleanly per point otherwise.
    pub fn eval_batch(
        &self,
        inputs_xy: &[[f64; 2]],
        outputs: &mut [[f64; 4]],
        n_out: usize,
        budget: &Budget,
    ) -> NovaResult<()> {
        if self.domain.len() != 2 {
            return Err(NovaError::Function(format!(
                "Type 4 eval_batch: expected 2-input function, got {}",
                self.domain.len()
            )));
        }
        if self.range.len() != n_out || n_out > 4 {
            return Err(NovaError::Function(format!(
                "Type 4 eval_batch: invalid n_out {n_out} for range length {}",
                self.range.len()
            )));
        }
        if inputs_xy.len() != outputs.len() {
            return Err(NovaError::Function(format!(
                "Type 4 eval_batch: input length {} != output length {}",
                inputs_xy.len(),
                outputs.len()
            )));
        }

        if let CompiledProgram::Compiled(ref compiled_fn) = *self.get_compiled()
            && compiled_fn.max_ps_ops <= budget.max_ps_ops
            && compiled_fn.max_ps_stack <= budget.max_ps_stack
        {
            let total = inputs_xy.len();
            let mut idx = 0usize;
            if compiled_fn.has_fast_int_kernel {
                while idx + 64 <= total {
                    let in_chunk: &[[f64; 2]; 64] = inputs_xy[idx..idx + 64].try_into().unwrap();
                    let out_chunk: &mut [[f64; 4]; 64] =
                        (&mut outputs[idx..idx + 64]).try_into().unwrap();
                    if eval_compiled_batch64(
                        compiled_fn,
                        &self.domain,
                        &self.range,
                        in_chunk,
                        out_chunk,
                        n_out,
                    )
                    .is_err()
                    {
                        for k in 0..64 {
                            self.eval(&inputs_xy[idx + k], &mut outputs[idx + k][..n_out], budget)?;
                        }
                    }
                    idx += 64;
                }
                // Pad a trailing slice of >8 lanes into a single 64-wide batch rather than
                // running multiple latency-bound 8-wide batches.
                let rem = total - idx;
                if rem > 8 {
                    let mut in_pad = [inputs_xy[idx]; 64];
                    in_pad[..rem].copy_from_slice(&inputs_xy[idx..total]);
                    let mut out_pad = [[0.0f64; 4]; 64];
                    if eval_compiled_batch64(
                        compiled_fn,
                        &self.domain,
                        &self.range,
                        &in_pad,
                        &mut out_pad,
                        n_out,
                    )
                    .is_ok()
                    {
                        outputs[idx..total].copy_from_slice(&out_pad[..rem]);
                        idx = total;
                    }
                }
            }
            while idx + 8 <= total {
                let in_chunk: &[[f64; 2]; 8] = inputs_xy[idx..idx + 8].try_into().unwrap();
                let out_chunk: &mut [[f64; 4]; 8] =
                    (&mut outputs[idx..idx + 8]).try_into().unwrap();
                if eval_compiled_batch8(
                    compiled_fn,
                    &self.domain,
                    &self.range,
                    in_chunk,
                    out_chunk,
                    n_out,
                )
                .is_err()
                {
                    for k in 0..8 {
                        self.eval(&inputs_xy[idx + k], &mut outputs[idx + k][..n_out], budget)?;
                    }
                }
                idx += 8;
            }
            while idx < total {
                self.eval(&inputs_xy[idx], &mut outputs[idx][..n_out], budget)?;
                idx += 1;
            }
            return Ok(());
        }

        for (inp, out) in inputs_xy.iter().zip(outputs.iter_mut()) {
            self.eval(inp, &mut out[..n_out], budget)?;
        }
        Ok(())
    }

    /// Reference stack-machine interpreter (ISO 32000-1 §7.10.5).
    /// Always bit-for-bit identical to the compiled path on valid evaluations.
    pub fn eval_reference(
        &self,
        inputs: &[f64],
        outputs: &mut [f64],
        budget: &Budget,
    ) -> NovaResult<()> {
        let m = self.domain.len();
        let n = self.range.len();
        if inputs.len() != m {
            return Err(NovaError::Function(format!(
                "Type 4 function: expected {m} inputs, got {}",
                inputs.len()
            )));
        }
        if outputs.len() != n {
            return Err(NovaError::Function(format!(
                "Type 4 function: expected {n} outputs, got {}",
                outputs.len()
            )));
        }
        if m > budget.max_ps_stack {
            return Err(NovaError::LimitExceeded(
                "Type 4 PS: input count exceeds max_ps_stack".into(),
            ));
        }

        let mut vm = PsVm {
            stack: Vec::with_capacity(m.max(16).min(budget.max_ps_stack)),
            ops_remaining: budget.max_ps_ops,
            max_stack: budget.max_ps_stack,
        };

        // Push clamped inputs in order (x_0 deepest, x_{m-1} on top).
        for (i, &raw_x) in inputs.iter().enumerate() {
            if raw_x.is_nan() {
                return Err(NovaError::Function("Type 4 function: NaN input".into()));
            }
            let (d0, d1) = self.domain[i];
            vm.push(PsValue::Real(raw_x.clamp(d0, d1)))?;
        }

        vm.exec_block(&self.program.body)?;

        if vm.stack.len() < n {
            return Err(NovaError::Function(format!(
                "Type 4 PS: stack underflow on return (expected {n} outputs, found {})",
                vm.stack.len()
            )));
        }

        // Pop outputs from top of stack: y_{n-1} is on top, y_0 is n-th from top.
        for j in (0..n).rev() {
            let val = vm.pop()?.as_f64()?;
            if !val.is_finite() {
                return Err(NovaError::Function(
                    "Type 4 PS: non-finite output value".into(),
                ));
            }
            let (r0, r1) = self.range[j];
            outputs[j] = val.clamp(r0, r1);
        }

        Ok(())
    }
}

// ============================================================================
// Lexer & Parser
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum Token<'a> {
    LBrace,
    RBrace,
    Word(&'a [u8]),
}

struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    fn skip_ws_and_comments(&mut self) {
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if is_ps_whitespace(b) {
                self.pos += 1;
            } else if b == b'%' {
                self.pos += 1;
                while self.pos < self.src.len() {
                    let c = self.src[self.pos];
                    self.pos += 1;
                    if c == b'\n' || c == b'\r' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn next_token(&mut self) -> Option<Token<'a>> {
        self.skip_ws_and_comments();
        if self.pos >= self.src.len() {
            return None;
        }
        let b = self.src[self.pos];
        if b == b'{' {
            self.pos += 1;
            return Some(Token::LBrace);
        }
        if b == b'}' {
            self.pos += 1;
            return Some(Token::RBrace);
        }
        let start = self.pos;
        while self.pos < self.src.len() {
            let c = self.src[self.pos];
            if is_ps_whitespace(c) || c == b'{' || c == b'}' || c == b'%' {
                break;
            }
            self.pos += 1;
        }
        Some(Token::Word(&self.src[start..self.pos]))
    }
}

#[inline]
fn is_ps_whitespace(b: u8) -> bool {
    matches!(b, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20)
}

/// Parses a Type 4 PostScript calculator byte slice into a `PsProgram`.
pub fn parse_program(source: &[u8], max_depth: usize) -> NovaResult<PsProgram> {
    let mut lexer = Lexer::new(source);
    match lexer.next_token() {
        Some(Token::LBrace) => {}
        Some(_) => {
            return Err(NovaError::Function(
                "Type 4 PS: program must start with '{'".into(),
            ));
        }
        None => {
            return Err(NovaError::Function("Type 4 PS: empty program".into()));
        }
    }

    let mut remaining = MAX_INSTRUCTIONS;
    let body = parse_block(&mut lexer, 0, max_depth, &mut remaining)?;

    if lexer.next_token().is_some() {
        return Err(NovaError::Function(
            "Type 4 PS: unexpected trailing tokens after closing '}'".into(),
        ));
    }

    Ok(PsProgram { body })
}

fn parse_block(
    lexer: &mut Lexer<'_>,
    depth: usize,
    max_depth: usize,
    remaining: &mut usize,
) -> NovaResult<Vec<PsInstr>> {
    let mut instrs = Vec::new();
    let mut pending_blocks: Vec<Vec<PsInstr>> = Vec::new();

    loop {
        let Some(tok) = lexer.next_token() else {
            return Err(NovaError::Function(
                "Type 4 PS: unexpected EOF inside '{ ... }'".into(),
            ));
        };

        // Each word (including if/ifelse) contributes exactly one node.
        if matches!(tok, Token::Word(_)) {
            *remaining = remaining.checked_sub(1).ok_or_else(|| {
                NovaError::LimitExceeded("Type 4 PS: instruction limit exceeded".into())
            })?;
        }
        match tok {
            Token::RBrace => {
                if !pending_blocks.is_empty() {
                    return Err(NovaError::Function(
                        "Type 4 PS: dangling procedure block without 'if' or 'ifelse'".into(),
                    ));
                }
                return Ok(instrs);
            }
            Token::LBrace => {
                if pending_blocks.len() >= 2 {
                    return Err(NovaError::Function(
                        "Type 4 PS: more than two consecutive procedure blocks".into(),
                    ));
                }
                if depth >= max_depth {
                    return Err(NovaError::LimitExceeded(format!(
                        "Type 4 PS: procedure nesting depth exceeded {max_depth}"
                    )));
                }
                let sub = parse_block(lexer, depth + 1, max_depth, remaining)?;
                pending_blocks.push(sub);
            }
            Token::Word(b"if") => {
                if pending_blocks.len() != 1 {
                    return Err(NovaError::Function(
                        "Type 4 PS: 'if' requires exactly one preceding procedure block".into(),
                    ));
                }
                let then_branch = pending_blocks.pop().unwrap();
                instrs.push(PsInstr::If(then_branch));
            }
            Token::Word(b"ifelse") => {
                if pending_blocks.len() != 2 {
                    return Err(NovaError::Function(
                        "Type 4 PS: 'ifelse' requires exactly two preceding procedure blocks"
                            .into(),
                    ));
                }
                let else_branch = pending_blocks.pop().unwrap();
                let then_branch = pending_blocks.pop().unwrap();
                instrs.push(PsInstr::IfElse {
                    then_branch,
                    else_branch,
                });
            }
            Token::Word(word) => {
                if !pending_blocks.is_empty() {
                    return Err(NovaError::Function(
                        "Type 4 PS: procedure block must be followed by 'if' or 'ifelse'".into(),
                    ));
                }
                instrs.push(parse_word(word)?);
            }
        }
    }
}

fn parse_word(word: &[u8]) -> NovaResult<PsInstr> {
    if let Some(num) = try_parse_number(word)? {
        return Ok(num);
    }

    match word {
        b"true" => Ok(PsInstr::PushBool(true)),
        b"false" => Ok(PsInstr::PushBool(false)),
        // Arithmetic
        b"abs" => Ok(PsInstr::Op(PsOp::Abs)),
        b"add" => Ok(PsInstr::Op(PsOp::Add)),
        b"atan" => Ok(PsInstr::Op(PsOp::Atan)),
        b"ceiling" => Ok(PsInstr::Op(PsOp::Ceiling)),
        b"cos" => Ok(PsInstr::Op(PsOp::Cos)),
        b"cvi" => Ok(PsInstr::Op(PsOp::Cvi)),
        b"cvr" => Ok(PsInstr::Op(PsOp::Cvr)),
        b"div" => Ok(PsInstr::Op(PsOp::Div)),
        b"exp" => Ok(PsInstr::Op(PsOp::Exp)),
        b"floor" => Ok(PsInstr::Op(PsOp::Floor)),
        b"idiv" => Ok(PsInstr::Op(PsOp::Idiv)),
        b"ln" => Ok(PsInstr::Op(PsOp::Ln)),
        b"log" => Ok(PsInstr::Op(PsOp::Log)),
        b"mod" => Ok(PsInstr::Op(PsOp::Mod)),
        b"mul" => Ok(PsInstr::Op(PsOp::Mul)),
        b"neg" => Ok(PsInstr::Op(PsOp::Neg)),
        b"round" => Ok(PsInstr::Op(PsOp::Round)),
        b"sin" => Ok(PsInstr::Op(PsOp::Sin)),
        b"sqrt" => Ok(PsInstr::Op(PsOp::Sqrt)),
        b"sub" => Ok(PsInstr::Op(PsOp::Sub)),
        b"truncate" => Ok(PsInstr::Op(PsOp::Truncate)),
        // Relational / boolean / bitwise
        b"and" => Ok(PsInstr::Op(PsOp::And)),
        b"bitshift" => Ok(PsInstr::Op(PsOp::Bitshift)),
        b"eq" => Ok(PsInstr::Op(PsOp::Eq)),
        b"ge" => Ok(PsInstr::Op(PsOp::Ge)),
        b"gt" => Ok(PsInstr::Op(PsOp::Gt)),
        b"le" => Ok(PsInstr::Op(PsOp::Le)),
        b"lt" => Ok(PsInstr::Op(PsOp::Lt)),
        b"ne" => Ok(PsInstr::Op(PsOp::Ne)),
        b"not" => Ok(PsInstr::Op(PsOp::Not)),
        b"or" => Ok(PsInstr::Op(PsOp::Or)),
        b"xor" => Ok(PsInstr::Op(PsOp::Xor)),
        // Stack
        b"copy" => Ok(PsInstr::Op(PsOp::Copy)),
        b"dup" => Ok(PsInstr::Op(PsOp::Dup)),
        b"exch" => Ok(PsInstr::Op(PsOp::Exch)),
        b"index" => Ok(PsInstr::Op(PsOp::Index)),
        b"pop" => Ok(PsInstr::Op(PsOp::Pop)),
        b"roll" => Ok(PsInstr::Op(PsOp::Roll)),
        _ => Err(NovaError::Function(format!(
            "Type 4 PS: unknown operator or invalid token '{}'",
            String::from_utf8_lossy(word)
        ))),
    }
}

/// Attempts to parse a PostScript integer or real literal.
/// Returns `Ok(None)` if `word` is not syntactically numeric.
fn try_parse_number(word: &[u8]) -> NovaResult<Option<PsInstr>> {
    if word.is_empty() {
        return Ok(None);
    }
    let first = word[0];
    if !(first.is_ascii_digit() || first == b'+' || first == b'-' || first == b'.') {
        return Ok(None);
    }

    let s = std::str::from_utf8(word)
        .map_err(|_| NovaError::Function("Type 4 PS: non-UTF8 numeric token".into()))?;

    let mut i = 0;
    let bytes = word;
    if bytes[i] == b'+' || bytes[i] == b'-' {
        i += 1;
    }

    let mut int_digits = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        int_digits += 1;
        i += 1;
    }

    let mut has_dot = false;
    let mut frac_digits = 0usize;
    if i < bytes.len() && bytes[i] == b'.' {
        has_dot = true;
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            frac_digits += 1;
            i += 1;
        }
    }

    if int_digits == 0 && frac_digits == 0 {
        return Err(NovaError::Function(format!(
            "Type 4 PS: invalid numeric literal '{s}'"
        )));
    }

    let mut has_exp = false;
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        has_exp = true;
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let mut exp_digits = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            exp_digits += 1;
            i += 1;
        }
        if exp_digits == 0 {
            return Err(NovaError::Function(format!(
                "Type 4 PS: invalid exponent in '{s}'"
            )));
        }
    }

    if i != bytes.len() {
        return Err(NovaError::Function(format!(
            "Type 4 PS: malformed numeric literal '{s}'"
        )));
    }

    // Per PostScript PLRM, out-of-range integer literals promote to real.
    if !has_dot
        && !has_exp
        && let Ok(v) = s.parse::<i32>()
    {
        return Ok(Some(PsInstr::PushInt(v)));
    }

    let v = s
        .parse::<f64>()
        .map_err(|_| NovaError::Function(format!("Type 4 PS: invalid real literal '{s}'")))?;
    if !v.is_finite() {
        return Err(NovaError::Function(format!(
            "Type 4 PS: non-finite real literal '{s}'"
        )));
    }
    Ok(Some(PsInstr::PushReal(v)))
}

// ============================================================================
// Stack Machine Evaluator
// ============================================================================

struct PsVm {
    stack: Vec<PsValue>,
    ops_remaining: usize,
    max_stack: usize,
}

impl PsVm {
    #[inline]
    fn charge_ops(&mut self, count: usize) -> NovaResult<()> {
        if count > self.ops_remaining {
            self.ops_remaining = 0;
            return Err(NovaError::LimitExceeded(
                "Type 4 PS: operation budget exceeded".into(),
            ));
        }
        self.ops_remaining -= count;
        Ok(())
    }

    #[inline]
    fn push(&mut self, val: PsValue) -> NovaResult<()> {
        if self.stack.len() >= self.max_stack {
            return Err(NovaError::LimitExceeded(format!(
                "Type 4 PS: operand stack overflow (limit {})",
                self.max_stack
            )));
        }
        self.stack.push(val);
        Ok(())
    }

    #[inline]
    fn pop(&mut self) -> NovaResult<PsValue> {
        self.stack
            .pop()
            .ok_or_else(|| NovaError::Function("Type 4 PS: stack underflow".into()))
    }

    #[inline]
    fn push_checked_real(&mut self, v: f64) -> NovaResult<()> {
        if !v.is_finite() {
            return Err(NovaError::Function(
                "Type 4 PS: arithmetic produced NaN or infinity".into(),
            ));
        }
        self.push(PsValue::Real(v))
    }

    fn exec_block(&mut self, block: &[PsInstr]) -> NovaResult<()> {
        for instr in block {
            self.charge_ops(1)?;
            match instr {
                PsInstr::PushInt(i) => self.push(PsValue::Int(*i))?,
                PsInstr::PushReal(r) => self.push(PsValue::Real(*r))?,
                PsInstr::PushBool(b) => self.push(PsValue::Bool(*b))?,
                PsInstr::If(then_branch) => {
                    let cond = self.pop()?.as_bool()?;
                    if cond {
                        self.exec_block(then_branch)?;
                    }
                }
                PsInstr::IfElse {
                    then_branch,
                    else_branch,
                } => {
                    let cond = self.pop()?.as_bool()?;
                    if cond {
                        self.exec_block(then_branch)?;
                    } else {
                        self.exec_block(else_branch)?;
                    }
                }
                PsInstr::Op(op) => self.exec_op(*op)?,
            }
        }
        Ok(())
    }

    fn exec_op(&mut self, op: PsOp) -> NovaResult<()> {
        match op {
            // ---------------- Arithmetic ----------------
            PsOp::Abs => {
                let v = self.pop()?;
                match v {
                    PsValue::Int(i) => match i.checked_abs() {
                        Some(r) => self.push(PsValue::Int(r))?,
                        None => self.push_checked_real(f64::from(i).abs())?,
                    },
                    PsValue::Real(r) => self.push_checked_real(r.abs())?,
                    PsValue::Bool(_) => {
                        return Err(NovaError::Function("Type 4 PS: abs on boolean".into()));
                    }
                }
            }
            PsOp::Add => {
                let b = self.pop()?;
                let a = self.pop()?;
                match (a, b) {
                    (PsValue::Int(x), PsValue::Int(y)) => match x.checked_add(y) {
                        Some(r) => self.push(PsValue::Int(r))?,
                        None => self.push_checked_real(f64::from(x) + f64::from(y))?,
                    },
                    _ => {
                        let r = a.as_f64()? + b.as_f64()?;
                        self.push_checked_real(r)?;
                    }
                }
            }
            PsOp::Sub => {
                let b = self.pop()?;
                let a = self.pop()?;
                match (a, b) {
                    (PsValue::Int(x), PsValue::Int(y)) => match x.checked_sub(y) {
                        Some(r) => self.push(PsValue::Int(r))?,
                        None => self.push_checked_real(f64::from(x) - f64::from(y))?,
                    },
                    _ => {
                        let r = a.as_f64()? - b.as_f64()?;
                        self.push_checked_real(r)?;
                    }
                }
            }
            PsOp::Mul => {
                let b = self.pop()?;
                let a = self.pop()?;
                match (a, b) {
                    (PsValue::Int(x), PsValue::Int(y)) => match x.checked_mul(y) {
                        Some(r) => self.push(PsValue::Int(r))?,
                        None => self.push_checked_real(f64::from(x) * f64::from(y))?,
                    },
                    _ => {
                        let r = a.as_f64()? * b.as_f64()?;
                        self.push_checked_real(r)?;
                    }
                }
            }
            PsOp::Div => {
                let b = self.pop()?.as_f64()?;
                let a = self.pop()?.as_f64()?;
                if b == 0.0 {
                    return Err(NovaError::Function("Type 4 PS: division by zero".into()));
                }
                self.push_checked_real(a / b)?;
            }
            PsOp::Idiv => {
                let b = self.pop()?.as_i32()?;
                let a = self.pop()?.as_i32()?;
                if b == 0 {
                    return Err(NovaError::Function(
                        "Type 4 PS: integer division by zero".into(),
                    ));
                }
                let q = a
                    .checked_div(b)
                    .ok_or_else(|| NovaError::Function("Type 4 PS: idiv overflow".into()))?;
                self.push(PsValue::Int(q))?;
            }
            PsOp::Mod => {
                let b = self.pop()?.as_i32()?;
                let a = self.pop()?.as_i32()?;
                if b == 0 {
                    return Err(NovaError::Function("Type 4 PS: modulo by zero".into()));
                }
                let r = if a == i32::MIN && b == -1 { 0 } else { a % b };
                self.push(PsValue::Int(r))?;
            }
            PsOp::Neg => {
                let v = self.pop()?;
                match v {
                    PsValue::Int(i) => match i.checked_neg() {
                        Some(r) => self.push(PsValue::Int(r))?,
                        None => self.push_checked_real(-f64::from(i))?,
                    },
                    PsValue::Real(r) => self.push_checked_real(-r)?,
                    PsValue::Bool(_) => {
                        return Err(NovaError::Function("Type 4 PS: neg on boolean".into()));
                    }
                }
            }
            PsOp::Atan => {
                let den = self.pop()?.as_f64()?;
                let num = self.pop()?.as_f64()?;
                let deg = ps_atan(num, den)?;
                self.push_checked_real(deg)?;
            }
            PsOp::Sin => {
                let deg = self.pop()?.as_f64()?;
                self.push_checked_real(ps_sin(deg))?;
            }
            PsOp::Cos => {
                let deg = self.pop()?.as_f64()?;
                self.push_checked_real(ps_cos(deg))?;
            }
            PsOp::Ceiling => match self.pop()? {
                PsValue::Int(i) => self.push(PsValue::Int(i))?,
                PsValue::Real(r) => self.push_checked_real(r.ceil())?,
                PsValue::Bool(_) => {
                    return Err(NovaError::Function("Type 4 PS: ceiling on boolean".into()));
                }
            },
            PsOp::Floor => match self.pop()? {
                PsValue::Int(i) => self.push(PsValue::Int(i))?,
                PsValue::Real(r) => self.push_checked_real(r.floor())?,
                PsValue::Bool(_) => {
                    return Err(NovaError::Function("Type 4 PS: floor on boolean".into()));
                }
            },
            PsOp::Round => match self.pop()? {
                PsValue::Int(i) => self.push(PsValue::Int(i))?,
                PsValue::Real(r) => self.push_checked_real(ps_round(r))?,
                PsValue::Bool(_) => {
                    return Err(NovaError::Function("Type 4 PS: round on boolean".into()));
                }
            },
            PsOp::Truncate => match self.pop()? {
                PsValue::Int(i) => self.push(PsValue::Int(i))?,
                PsValue::Real(r) => self.push_checked_real(r.trunc())?,
                PsValue::Bool(_) => {
                    return Err(NovaError::Function("Type 4 PS: truncate on boolean".into()));
                }
            },
            PsOp::Cvi => match self.pop()? {
                PsValue::Int(i) => self.push(PsValue::Int(i))?,
                PsValue::Real(r) => {
                    let t = r.trunc();
                    if !t.is_finite() || t < f64::from(i32::MIN) || t > f64::from(i32::MAX) {
                        return Err(NovaError::Function("Type 4 PS: cvi out of range".into()));
                    }
                    self.push(PsValue::Int(t as i32))?;
                }
                PsValue::Bool(_) => {
                    return Err(NovaError::Function("Type 4 PS: cvi on boolean".into()));
                }
            },
            PsOp::Cvr => {
                let r = self.pop()?.as_f64()?;
                self.push_checked_real(r)?;
            }
            PsOp::Exp => {
                let exponent = self.pop()?.as_f64()?;
                let base = self.pop()?.as_f64()?;
                let res = safe_pow(base, exponent)?;
                self.push_checked_real(res)?;
            }
            PsOp::Ln => {
                let x = self.pop()?.as_f64()?;
                if x <= 0.0 {
                    return Err(NovaError::Function(
                        "Type 4 PS: ln requires positive operand".into(),
                    ));
                }
                self.push_checked_real(x.ln())?;
            }
            PsOp::Log => {
                let x = self.pop()?.as_f64()?;
                if x <= 0.0 {
                    return Err(NovaError::Function(
                        "Type 4 PS: log requires positive operand".into(),
                    ));
                }
                self.push_checked_real(x.log10())?;
            }
            PsOp::Sqrt => {
                let x = self.pop()?.as_f64()?;
                if x < 0.0 {
                    return Err(NovaError::Function(
                        "Type 4 PS: sqrt requires non-negative operand".into(),
                    ));
                }
                self.push_checked_real(x.sqrt())?;
            }

            // ---------------- Relational / Boolean / Bitwise ----------------
            PsOp::And => {
                let b = self.pop()?;
                let a = self.pop()?;
                match (a, b) {
                    (PsValue::Bool(x), PsValue::Bool(y)) => self.push(PsValue::Bool(x && y))?,
                    (PsValue::Int(x), PsValue::Int(y)) => self.push(PsValue::Int(x & y))?,
                    _ => {
                        return Err(NovaError::Function(
                            "Type 4 PS: 'and' requires two booleans or two integers".into(),
                        ));
                    }
                }
            }
            PsOp::Or => {
                let b = self.pop()?;
                let a = self.pop()?;
                match (a, b) {
                    (PsValue::Bool(x), PsValue::Bool(y)) => self.push(PsValue::Bool(x || y))?,
                    (PsValue::Int(x), PsValue::Int(y)) => self.push(PsValue::Int(x | y))?,
                    _ => {
                        return Err(NovaError::Function(
                            "Type 4 PS: 'or' requires two booleans or two integers".into(),
                        ));
                    }
                }
            }
            PsOp::Xor => {
                let b = self.pop()?;
                let a = self.pop()?;
                match (a, b) {
                    (PsValue::Bool(x), PsValue::Bool(y)) => self.push(PsValue::Bool(x ^ y))?,
                    (PsValue::Int(x), PsValue::Int(y)) => self.push(PsValue::Int(x ^ y))?,
                    _ => {
                        return Err(NovaError::Function(
                            "Type 4 PS: 'xor' requires two booleans or two integers".into(),
                        ));
                    }
                }
            }
            PsOp::Not => match self.pop()? {
                PsValue::Bool(x) => self.push(PsValue::Bool(!x))?,
                PsValue::Int(x) => self.push(PsValue::Int(!x))?,
                PsValue::Real(_) => {
                    return Err(NovaError::Function(
                        "Type 4 PS: 'not' requires boolean or integer".into(),
                    ));
                }
            },
            PsOp::Bitshift => {
                let shift = self.pop()?.as_i32()?;
                let val = self.pop()?.as_i32()?;
                self.push(PsValue::Int(ps_bitshift(val, shift)))?;
            }
            PsOp::Eq => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(PsValue::Bool(ps_eq(a, b)))?;
            }
            PsOp::Ne => {
                let b = self.pop()?;
                let a = self.pop()?;
                self.push(PsValue::Bool(!ps_eq(a, b)))?;
            }
            PsOp::Ge => {
                let b = self.pop()?.as_f64()?;
                let a = self.pop()?.as_f64()?;
                self.push(PsValue::Bool(a >= b))?;
            }
            PsOp::Gt => {
                let b = self.pop()?.as_f64()?;
                let a = self.pop()?.as_f64()?;
                self.push(PsValue::Bool(a > b))?;
            }
            PsOp::Le => {
                let b = self.pop()?.as_f64()?;
                let a = self.pop()?.as_f64()?;
                self.push(PsValue::Bool(a <= b))?;
            }
            PsOp::Lt => {
                let b = self.pop()?.as_f64()?;
                let a = self.pop()?.as_f64()?;
                self.push(PsValue::Bool(a < b))?;
            }

            // ---------------- Stack ----------------
            PsOp::Pop => {
                self.pop()?;
            }
            PsOp::Dup => {
                let top = *self
                    .stack
                    .last()
                    .ok_or_else(|| NovaError::Function("Type 4 PS: dup stack underflow".into()))?;
                self.push(top)?;
            }
            PsOp::Exch => {
                let len = self.stack.len();
                if len < 2 {
                    return Err(NovaError::Function(
                        "Type 4 PS: exch stack underflow".into(),
                    ));
                }
                self.stack.swap(len - 1, len - 2);
            }
            PsOp::Copy => {
                let n = self.pop()?.as_i32()?;
                if n < 0 {
                    return Err(NovaError::Function(
                        "Type 4 PS: negative count for copy".into(),
                    ));
                }
                let nu = n as usize;
                if nu > self.stack.len() {
                    return Err(NovaError::Function(
                        "Type 4 PS: copy count exceeds stack depth".into(),
                    ));
                }
                if self.stack.len().saturating_add(nu) > self.max_stack {
                    return Err(NovaError::LimitExceeded(
                        "Type 4 PS: copy would exceed max_ps_stack".into(),
                    ));
                }
                self.charge_ops(nu)?;
                let start = self.stack.len() - nu;
                self.stack.extend_from_within(start..);
            }
            PsOp::Index => {
                let idx = self.pop()?.as_i32()?;
                if idx < 0 {
                    return Err(NovaError::Function(
                        "Type 4 PS: negative index operand".into(),
                    ));
                }
                let iu = idx as usize;
                if iu >= self.stack.len() {
                    return Err(NovaError::Function("Type 4 PS: index out of range".into()));
                }
                let val = self.stack[self.stack.len() - 1 - iu];
                self.push(val)?;
            }
            PsOp::Roll => {
                let j = self.pop()?.as_i32()?;
                let n = self.pop()?.as_i32()?;
                if n < 0 {
                    return Err(NovaError::Function(
                        "Type 4 PS: negative count for roll".into(),
                    ));
                }
                let nu = n as usize;
                if nu > self.stack.len() {
                    return Err(NovaError::Function(
                        "Type 4 PS: roll count exceeds stack depth".into(),
                    ));
                }
                if nu > 1 {
                    self.charge_ops(nu)?;
                    let shift = i64::from(j).rem_euclid(nu as i64) as usize;
                    if shift != 0 {
                        let start = self.stack.len() - nu;
                        self.stack[start..].rotate_right(shift);
                    }
                }
            }
        }
        Ok(())
    }
}

/// PostScript `round`: rounds to nearest integer, ties toward +infinity
/// (e.g., `6.5 -> 7.0`, `-6.5 -> -6.0`).
#[inline]
pub(crate) fn ps_round(x: f64) -> f64 {
    let f = x.floor();
    if x - f >= 0.5 { f + 1.0 } else { f }
}

const INV_90: f64 = 1.0 / 90.0;
/// High part of `pi / 180` (`0x1.1df46a2529d39p-6`).
const PI_OVER_180_HI: f64 = 0.017_453_292_519_943_295;
/// Low correction part of `pi / 180` (`pi/180 - PI_OVER_180_HI`).
const PI_OVER_180_LO: f64 = 2.948_652_270_870_168_7e-19;
/// Fast degree range reduction bound (`|deg| <= 1e12` guarantees `k * 90.0` is exact in `f64`).
const FAST_TRIG_MAX_DEG: f64 = 1e12;

/// Degree trig core (tested within 2 ULP of reduced-angle libm) (`q_off = 0` for sin, `q_off = 1` for cos).
/// Precondition: `deg.abs() <= FAST_TRIG_MAX_DEG` (so `k * 90.0` and `deg - k * 90.0` are exact).
#[inline(always)]
fn ps_trig_deg_fast_core(deg: f64, q_off: i64) -> f64 {
    const S1: f64 = -1.0 / 6.0;
    const S2: f64 = 1.0 / 120.0;
    const S3: f64 = -1.0 / 5_040.0;
    const S4: f64 = 1.0 / 362_880.0;
    const S5: f64 = -1.0 / 39_916_800.0;
    const S6: f64 = 1.0 / 6_227_020_800.0;
    const S7: f64 = -1.0 / 1_307_674_368_000.0;

    const C2: f64 = 1.0 / 24.0;
    const C3: f64 = -1.0 / 720.0;
    const C4: f64 = 1.0 / 40_320.0;
    const C5: f64 = -1.0 / 3_628_800.0;
    const C6: f64 = 1.0 / 479_001_600.0;
    const C7: f64 = -1.0 / 87_178_291_200.0;
    const C8: f64 = 1.0 / 20_922_789_888_000.0;

    let k = (deg * INV_90).round();
    let d = k.mul_add(-90.0, deg);
    let r = d * PI_OVER_180_HI;
    let r_lo = d.mul_add(PI_OVER_180_HI, -r) + d * PI_OVER_180_LO;

    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;

    // Estrin evaluation of sin(r) and cos(r) on [-pi/4, pi/4]
    let ps0 = r2.mul_add(S2, S1);
    let ps1 = r2.mul_add(S4, S3);
    let ps2 = r2.mul_add(S6, S5);
    let p_sin = r8.mul_add(r4.mul_add(S7, ps2), r4.mul_add(ps1, ps0));
    let s_base = r.mul_add(r2 * p_sin, r);

    let pc0 = r2.mul_add(C3, C2);
    let pc1 = r2.mul_add(C5, C4);
    let pc2 = r2.mul_add(C7, C6);
    let p_cos = r8.mul_add(r4.mul_add(C8, pc2), r4.mul_add(pc1, pc0));

    // Compensated `1.0 - 0.5 * r2` + high-order terms + `r_lo` correction
    let h = 0.5 * r2;
    let w = 1.0 - h;
    let w_lo = (1.0 - w) - h;
    let c_val = w + (w_lo + r4.mul_add(p_cos, -s_base * r_lo));
    let s_val = c_val.mul_add(r_lo, s_base);

    let q = ((k as i64) + q_off) & 3;
    let mag = if (q & 1) == 0 { s_val } else { c_val };
    let sign_flip = ((q as u64) & 2) << 62;
    f64::from_bits(mag.to_bits() ^ sign_flip) + 0.0
}

#[cold]
fn ps_sin_fallback(deg: f64) -> f64 {
    let a = deg.rem_euclid(360.0);
    if a == 0.0 || a == 180.0 {
        0.0
    } else if a == 90.0 {
        1.0
    } else if a == 270.0 {
        -1.0
    } else {
        a.to_radians().sin()
    }
}

#[cold]
fn ps_cos_fallback(deg: f64) -> f64 {
    let a = deg.rem_euclid(360.0);
    if a == 0.0 {
        1.0
    } else if a == 90.0 || a == 270.0 {
        0.0
    } else if a == 180.0 {
        -1.0
    } else {
        a.to_radians().cos()
    }
}

#[inline]
pub(crate) fn ps_sin(deg: f64) -> f64 {
    if deg.abs() <= FAST_TRIG_MAX_DEG {
        ps_trig_deg_fast_core(deg, 0)
    } else {
        ps_sin_fallback(deg)
    }
}

#[inline]
pub(crate) fn ps_cos(deg: f64) -> f64 {
    if deg.abs() <= FAST_TRIG_MAX_DEG {
        ps_trig_deg_fast_core(deg, 1)
    } else {
        ps_cos_fallback(deg)
    }
}

/// 8-wide auto-vectorized degree `sin`, bit-for-bit identical to calling `ps_sin` per lane.
#[inline]
pub(crate) fn ps_sin_x8(deg: [f64; 8]) -> [f64; 8] {
    if deg.iter().all(|&x| x.abs() <= FAST_TRIG_MAX_DEG) {
        let mut out = [0.0f64; 8];
        for l in 0..8 {
            out[l] = ps_trig_deg_fast_core(deg[l], 0);
        }
        out
    } else {
        std::array::from_fn(|l| ps_sin(deg[l]))
    }
}

/// 8-wide auto-vectorized degree `cos`, bit-for-bit identical to calling `ps_cos` per lane.
#[inline]
pub(crate) fn ps_cos_x8(deg: [f64; 8]) -> [f64; 8] {
    if deg.iter().all(|&x| x.abs() <= FAST_TRIG_MAX_DEG) {
        let mut out = [0.0f64; 8];
        for l in 0..8 {
            out[l] = ps_trig_deg_fast_core(deg[l], 1);
        }
        out
    } else {
        std::array::from_fn(|l| ps_cos(deg[l]))
    }
}

#[inline]
pub(crate) fn ps_atan(num: f64, den: f64) -> NovaResult<f64> {
    if num == 0.0 && den == 0.0 {
        return Err(NovaError::Function(
            "Type 4 PS: atan(0, 0) undefined".into(),
        ));
    }
    let mut deg = num.atan2(den).to_degrees();
    if deg < 0.0 {
        deg += 360.0;
    }
    if deg >= 360.0 || deg == 0.0 {
        deg = 0.0;
    }
    Ok(deg)
}

#[inline]
pub(crate) fn ps_bitshift(val: i32, shift: i32) -> i32 {
    let u = val as u32;
    if shift >= 0 {
        let s = shift as u32;
        if s >= 32 { 0 } else { (u << s) as i32 }
    } else {
        let s = shift.unsigned_abs();
        if s >= 32 { 0 } else { (u >> s) as i32 }
    }
}

/// PostScript `eq` equality: Int and Real compare numerically; Bool only equals Bool.
#[inline]
fn ps_eq(a: PsValue, b: PsValue) -> bool {
    match (a, b) {
        (PsValue::Bool(x), PsValue::Bool(y)) => x == y,
        (PsValue::Int(x), PsValue::Int(y)) => x == y,
        (PsValue::Int(x), PsValue::Real(y)) => f64::from(x) == y,
        (PsValue::Real(x), PsValue::Int(y)) => x == f64::from(y),
        (PsValue::Real(x), PsValue::Real(y)) => x == y,
        _ => false,
    }
}

/// Safe exponentiation matching PostScript/PDF semantics without ever returning NaN.
pub(crate) fn safe_pow(base: f64, exponent: f64) -> NovaResult<f64> {
    if !base.is_finite() || !exponent.is_finite() {
        return Err(NovaError::Function(
            "exponentiation with non-finite operand".into(),
        ));
    }
    if exponent == 0.0 {
        return Ok(1.0);
    }
    if exponent == 1.0 {
        return Ok(base);
    }
    if base == 0.0 {
        if exponent < 0.0 {
            return Err(NovaError::Function(
                "zero raised to negative exponent".into(),
            ));
        }
        return Ok(0.0);
    }
    let result = if base < 0.0 {
        if exponent.fract() != 0.0 {
            return Err(NovaError::Function(
                "negative base raised to non-integer exponent".into(),
            ));
        }
        if exponent >= f64::from(i32::MIN) && exponent <= f64::from(i32::MAX) {
            base.powi(exponent as i32)
        } else {
            let mag = base.abs().powf(exponent);
            // Very large IEEE-754 integers (|e| >= 2^53) are always even.
            let is_odd = (exponent % 2.0).abs() == 1.0;
            if is_odd { -mag } else { mag }
        }
    } else {
        base.powf(exponent)
    };
    if !result.is_finite() {
        return Err(NovaError::Function(
            "exponentiation overflowed to infinity".into(),
        ));
    }
    Ok(result)
}
