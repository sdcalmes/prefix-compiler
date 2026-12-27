//! Tier 2 Flat Linear Bytecode Compiler.
//!
//! Lowers a verified `CompiledModule` (flat Prefix AST `Vec<Token>`) into compact,
//! linear stack-machine `Chunk`s with precomputed jump offsets, direct static calls
//! (`CallIntrinsic` / `CallUserFn`), and zero `skip_node` scanning at runtime.

use std::collections::{HashMap, HashSet};

use crate::ir::{
    CompiledModule, NumValue, SourceMap, Span, Token, decode_num_payload, peek_resolved_token,
    read_resolved_token,
};
use crate::opcode::Opcode;

#[derive(Debug, Clone, PartialEq)]
pub enum Pat {
    Wildcard,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(u16),
    Type(u16),
}

#[derive(Debug, Clone)]
pub enum Inst {
    // Literals & Constants
    PushNone,
    PushBool(bool),
    PushInt(i64),
    PushFloat(f64),
    PushStr(u16),
    PushFn(u16),
    PushType(u16),

    // Params & De Bruijn Locals
    LoadParam(u8),
    LoadLocal(u8),
    PushLocal,
    PushBox,
    PopLocals(u8),
    StoreBox(u8),
    Pop,

    // Closures & Calls
    MakeClosure(u32, u8),
    Call(u8),
    CallIntrinsic(u16, u8),
    CallUserFn(u32, u8),
    CallExtFn(u16, u8),
    LoadConst(u16),
    Ret,

    // Control Flow Jumps
    Jump(u32),
    JumpIfFalse(u32),
    JumpIfFalseKeep(u32),
    JumpIfTrueKeep(u32),
    JumpIfNotNoneKeep(u32),

    // Pattern Match (peeks top of stack; jumps to `u32` if no match)
    MatchPat(u32, u32), // (pat_idx, jump_on_mismatch)

    // Loops
    IterInit,
    IterNext(u32), // pushes next item onto locals stack or jumps to exit_ip
    IterPop,

    // Errors & Defer
    PushTry(u32), // handler_ip
    PopTry,
    Throw,
    PushDefer(u32), // defer chunk_id
    EnterDeferScope,
    ExitDeferScope,

    // Arithmetic
    Add,
    Sub,
    Mul,
    Div,
    Idiv,
    Mod,
    Pow,
    Neg,

    // Comparison
    Eq,
    Neq,
    Lt,
    Lte,
    Gt,
    Gte,

    // Logic & Bitwise
    Not,
    Band,
    Bor,
    Bxor,
    Bnot,
    Shl,
    Shr,

    // Collections, Records & Output
    MakeList(u8),
    MakeRec(u32), // index into chunk.rec_keys
    MakeDict(u8),
    Range,
    GetK(u16),
    OptGet(u16),
    SetK(u16),
    GetI,
    SetI,
    Len,
    Has,
    Push,
    Slice,
    StrCat(u8),
    Say,
    Out,
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub name: String,
    pub arity: u8,
    pub code: Vec<Inst>,
    /// Source span aligned 1:1 with `code` instructions (default span when source map absent).
    pub spans: Vec<Span>,
    pub rec_keys: Vec<Vec<u16>>,
    pub patterns: Vec<Pat>,
}

impl Chunk {
    fn new(name: impl Into<String>, arity: u8) -> Self {
        Self {
            name: name.into(),
            arity,
            code: Vec::new(),
            spans: Vec::new(),
            rec_keys: Vec::new(),
            patterns: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct BytecodeProgram {
    pub chunks: Vec<Chunk>,
    pub fn_chunks: HashMap<u16, u32>,
    /// Ordered list of chunk IDs for module-level `const` initializers (indexed by const slot).
    pub const_chunks: Vec<u32>,
    /// Map from synthetic `__const$` fn_id to const cache slot index.
    pub const_slots: HashMap<u16, u16>,
    pub bare_chunk: Option<u32>,
    pub exports: HashSet<u16>,
    pub imports: Vec<String>,
}

/// Lower a verified `CompiledModule` into a Tier 2 `BytecodeProgram`.
pub fn lower_module(module: &CompiledModule) -> Result<BytecodeProgram, String> {
    let mut lowerer = Lowerer {
        tokens: &module.tokens,
        source_map: module.source_map.as_ref(),
        chunks: Vec::new(),
        fn_chunks: HashMap::new(),
        const_chunks: Vec::new(),
        const_slots: HashMap::new(),
        exports: HashSet::new(),
        imports: Vec::new(),
    };

    // Pass 1: Pre-scan top-level `<DEF>`s to assign static `chunk_id`s so forward/recursive
    // calls lower directly to `Inst::CallUserFn(chunk_id, arity)`!
    let mut pos = 0;
    let mut def_positions: Vec<(u16, String, u8, usize, u32)> = Vec::new();
    let mut is_bare = false;

    while pos < module.tokens.len() {
        match module.tokens[pos] {
            Token::Op(Opcode::Use) => {
                pos += 1;
                if let Ok(Token::Fn(id)) = read_resolved_token(&module.tokens, &mut pos)
                    && let Some(name) = module.tables.fn_name(id)
                {
                    lowerer.imports.push(name.to_string());
                }
            }
            Token::Op(Opcode::Export) => {
                pos += 1;
                match read_resolved_token(&module.tokens, &mut pos) {
                    Ok(Token::Fn(id)) | Ok(Token::Type(id)) => {
                        lowerer.exports.insert(id);
                    }
                    _ => {}
                }
            }
            Token::Op(Opcode::Type) => {
                pos += 1;
                let _ = read_resolved_token(&module.tokens, &mut pos)?; // T:id
                if let Some(&Token::Arity(n)) = module.tokens.get(pos) {
                    pos += 1;
                    for _ in 0..(n as usize * 2) {
                        let _ = read_resolved_token(&module.tokens, &mut pos)?;
                    }
                }
            }
            Token::Op(Opcode::Def) => {
                pos += 1;
                let fn_id = match read_resolved_token(&module.tokens, &mut pos)? {
                    Token::Fn(id) => id,
                    other => return Err(format!("expected #fn after <DEF>, got {other:?}")),
                };
                let arity = match module.tokens.get(pos) {
                    Some(&Token::Arity(n)) => {
                        pos += 1;
                        n
                    }
                    other => return Err(format!("expected <ARITY:n> in <DEF>, got {other:?}")),
                };
                let body_offset = pos;
                let fn_name = module
                    .tables
                    .fn_name(fn_id)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("#{fn_id}"));
                let chunk_id = lowerer.chunks.len() as u32;
                lowerer.chunks.push(Chunk::new(fn_name.clone(), arity));
                lowerer.fn_chunks.insert(fn_id, chunk_id);
                if arity == 0 && fn_name.starts_with(crate::compiler::CONST_FN_PREFIX) {
                    let slot = lowerer.const_chunks.len() as u16;
                    lowerer.const_chunks.push(chunk_id);
                    lowerer.const_slots.insert(fn_id, slot);
                }
                def_positions.push((fn_id, fn_name, arity, body_offset, chunk_id));
                crate::vm::skip_node(&module.tokens, &mut pos)?;
            }
            _ => {
                is_bare = true;
                break;
            }
        }
    }

    // Pass 2: Lower each `<DEF>` body into its pre-allocated `Chunk`
    for (_, fn_name, arity, body_offset, chunk_id) in def_positions {
        let mut cur = body_offset;
        let mut fctx = FnLower::new(fn_name, arity);
        lowerer.lower_expr(&mut cur, &mut fctx)?;
        fctx.emit(Inst::Ret);
        lowerer.chunks[chunk_id as usize] = fctx.chunk;
    }

    // Optional bare expression module (e.g., `<SAY> S:1`)
    let bare_chunk = if is_bare && !module.tokens.is_empty() {
        let mut cur = 0;
        let mut fctx = FnLower::new("<main>", 0);
        lowerer.lower_expr(&mut cur, &mut fctx)?;
        fctx.emit(Inst::Ret);
        let id = lowerer.chunks.len() as u32;
        lowerer.chunks.push(fctx.chunk);
        Some(id)
    } else {
        None
    };

    Ok(BytecodeProgram {
        chunks: lowerer.chunks,
        fn_chunks: lowerer.fn_chunks,
        const_chunks: lowerer.const_chunks,
        const_slots: lowerer.const_slots,
        bare_chunk,
        exports: lowerer.exports,
        imports: lowerer.imports,
    })
}

struct LoopCtx {
    continue_target: usize,
    /// Local depth immediately *inside* the loop body (for `for`, includes the loop var).
    body_local_depth: usize,
    /// Local depth *outside* the loop (for `break` cleanup).
    exit_local_depth: usize,
    /// Defer scope nesting at loop entry.
    defer_depth: usize,
    /// Try handler nesting at loop entry.
    try_depth: usize,
    /// Whether this is a `for` loop (has an active iterator & loop var to pop on continue/break).
    is_for: bool,
    break_patches: Vec<usize>,
}

struct FnLower {
    chunk: Chunk,
    local_depth: usize,
    defer_depth: usize,
    try_depth: usize,
    loops: Vec<LoopCtx>,
    current_span: Span,
}

impl FnLower {
    fn new(name: impl Into<String>, arity: u8) -> Self {
        Self {
            chunk: Chunk::new(name, arity),
            local_depth: 0,
            defer_depth: 0,
            try_depth: 0,
            loops: Vec::new(),
            current_span: Span::default(),
        }
    }

    fn emit(&mut self, inst: Inst) -> usize {
        let ip = self.chunk.code.len();
        self.chunk.code.push(inst);
        self.chunk.spans.push(self.current_span);
        ip
    }

    fn here(&self) -> u32 {
        self.chunk.code.len() as u32
    }

    fn patch_jump(&mut self, ip: usize, target: u32) {
        match &mut self.chunk.code[ip] {
            Inst::Jump(t)
            | Inst::JumpIfFalse(t)
            | Inst::JumpIfFalseKeep(t)
            | Inst::JumpIfTrueKeep(t)
            | Inst::JumpIfNotNoneKeep(t)
            | Inst::IterNext(t)
            | Inst::PushTry(t)
            | Inst::MatchPat(_, t) => *t = target,
            other => panic!("cannot patch non-jump instruction {other:?}"),
        }
    }
}

struct Lowerer<'a> {
    tokens: &'a [Token],
    source_map: Option<&'a SourceMap>,
    chunks: Vec<Chunk>,
    fn_chunks: HashMap<u16, u32>,
    const_chunks: Vec<u32>,
    const_slots: HashMap<u16, u16>,
    exports: HashSet<u16>,
    imports: Vec<String>,
}

impl<'a> Lowerer<'a> {
    fn span_at(&self, tok_idx: usize) -> Span {
        self.source_map
            .and_then(|sm| sm.token_spans.get(tok_idx).copied())
            .unwrap_or_default()
    }

    fn next_tok(&self, pos: &mut usize) -> Result<Token, String> {
        read_resolved_token(self.tokens, pos)
    }

    fn expect_arity(&self, pos: &mut usize) -> Result<u8, String> {
        match self.next_tok(pos)? {
            Token::Arity(n) => Ok(n),
            other => Err(format!("expected <ARITY:n>, got {other:?}")),
        }
    }

    fn expect_key(&self, pos: &mut usize) -> Result<u16, String> {
        match self.next_tok(pos)? {
            Token::Key(k) => Ok(k),
            other => Err(format!("expected K:id, got {other:?}")),
        }
    }

    fn lower_expr(&mut self, pos: &mut usize, f: &mut FnLower) -> Result<(), String> {
        let tok_idx = *pos;
        let prev_span = f.current_span;
        let sp = self.span_at(tok_idx);
        if sp.line > 0 {
            f.current_span = sp;
        }
        let tok = self.next_tok(pos)?;
        let res = match tok {
            Token::SmallInt(v) => {
                f.emit(Inst::PushInt(v as i64));
                Ok(())
            }
            Token::Param(i) => {
                f.emit(Inst::LoadParam(i));
                Ok(())
            }
            Token::Local(d) => {
                f.emit(Inst::LoadLocal(d));
                Ok(())
            }
            Token::Fn(id) => {
                f.emit(Inst::PushFn(id));
                Ok(())
            }
            Token::Str(id) => {
                f.emit(Inst::PushStr(id));
                Ok(())
            }
            Token::Type(id) => {
                f.emit(Inst::PushType(id));
                Ok(())
            }
            Token::Op(op) => self.lower_op(op, pos, f),
            other => Err(format!("unexpected token {other} in expression")),
        };
        f.current_span = prev_span;
        res
    }

    fn lower_op(&mut self, op: Opcode, pos: &mut usize, f: &mut FnLower) -> Result<(), String> {
        match op {
            Opcode::None => {
                f.emit(Inst::PushNone);
            }
            Opcode::True => {
                f.emit(Inst::PushBool(true));
            }
            Opcode::False => {
                f.emit(Inst::PushBool(false));
            }
            Opcode::Num => {
                let (nv, consumed) = decode_num_payload(&self.tokens[*pos..])?;
                *pos += consumed;
                match nv {
                    NumValue::Int(i) => {
                        f.emit(Inst::PushInt(i));
                    }
                    NumValue::Float(v) => {
                        f.emit(Inst::PushFloat(v));
                    }
                }
            }
            Opcode::Fn => {
                let arity = self.expect_arity(pos)?;
                let mut child = FnLower::new(format!("<closure in {}>", f.chunk.name), arity);
                child.current_span = f.current_span;
                self.lower_expr(pos, &mut child)?;
                child.emit(Inst::Ret);
                let chunk_id = self.chunks.len() as u32;
                self.chunks.push(child.chunk);
                f.emit(Inst::MakeClosure(chunk_id, arity));
            }
            Opcode::Let => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::PushLocal);
                f.local_depth += 1;
                self.lower_expr(pos, f)?;
                f.local_depth -= 1;
                f.emit(Inst::PopLocals(1));
            }
            Opcode::Box => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::PushBox);
                f.local_depth += 1;
                self.lower_expr(pos, f)?;
                f.local_depth -= 1;
                f.emit(Inst::PopLocals(1));
            }
            Opcode::Set => {
                let d = match self.next_tok(pos)? {
                    Token::Local(d) => d,
                    other => return Err(format!("expected @d in <SET>, got {other:?}")),
                };
                self.lower_expr(pos, f)?;
                f.emit(Inst::StoreBox(d));
            }
            Opcode::SetK => {
                self.lower_expr(pos, f)?;
                let kid = self.expect_key(pos)?;
                self.lower_expr(pos, f)?;
                f.emit(Inst::SetK(kid));
            }
            Opcode::SetI => {
                self.lower_expr(pos, f)?;
                self.lower_expr(pos, f)?;
                self.lower_expr(pos, f)?;
                f.emit(Inst::SetI);
            }
            Opcode::Seq => {
                let n = self.expect_arity(pos)? as usize;
                let has_defer = seq_has_direct_defer(self.tokens, *pos, n);
                if has_defer {
                    f.emit(Inst::EnterDeferScope);
                    f.defer_depth += 1;
                }
                if n == 0 {
                    f.emit(Inst::PushNone);
                } else {
                    for i in 0..n {
                        self.lower_expr(pos, f)?;
                        if i + 1 < n {
                            f.emit(Inst::Pop);
                        }
                    }
                }
                if has_defer {
                    f.defer_depth -= 1;
                    f.emit(Inst::ExitDeferScope);
                }
            }
            Opcode::Call => {
                // Fast path: static direct intrinsic, extended stdlib, extern, or user `<DEF>` call!
                if let Some((Token::Fn(fid), consumed)) = peek_resolved_token(self.tokens, *pos) {
                    *pos += consumed;
                    let n = self.expect_arity(pos)?;
                    for _ in 0..n {
                        self.lower_expr(pos, f)?;
                    }
                    if fid < 128 {
                        f.emit(Inst::CallIntrinsic(fid, n));
                    } else if n == 0
                        && let Some(&slot) = self.const_slots.get(&fid)
                    {
                        f.emit(Inst::LoadConst(slot));
                    } else if let Some(&chunk_id) = self.fn_chunks.get(&fid) {
                        f.emit(Inst::CallUserFn(chunk_id, n));
                    } else {
                        f.emit(Inst::CallExtFn(fid, n));
                    }
                } else {
                    self.lower_expr(pos, f)?;
                    let n = self.expect_arity(pos)?;
                    for _ in 0..n {
                        self.lower_expr(pos, f)?;
                    }
                    f.emit(Inst::Call(n));
                }
            }
            Opcode::If => {
                self.lower_expr(pos, f)?;
                let j_else = f.emit(Inst::JumpIfFalse(0));
                self.lower_expr(pos, f)?;
                let j_end = f.emit(Inst::Jump(0));
                let else_ip = f.here();
                f.patch_jump(j_else, else_ip);
                self.lower_expr(pos, f)?;
                let end_ip = f.here();
                f.patch_jump(j_end, end_ip);
            }
            Opcode::Match => {
                self.lower_expr(pos, f)?;
                let n = self.expect_arity(pos)? as usize;
                let mut end_patches = Vec::with_capacity(n);
                for _ in 0..n {
                    let pat = self.parse_pattern(pos)?;
                    let pat_idx = f.chunk.patterns.len() as u32;
                    f.chunk.patterns.push(pat);
                    let j_next = f.emit(Inst::MatchPat(pat_idx, 0));
                    f.emit(Inst::Pop); // pop matched scrutinee
                    self.lower_expr(pos, f)?;
                    end_patches.push(f.emit(Inst::Jump(0)));
                    let next_ip = f.here();
                    f.patch_jump(j_next, next_ip);
                }
                // No arm matched: pop scrutinee and yield none
                f.emit(Inst::Pop);
                f.emit(Inst::PushNone);
                let end_ip = f.here();
                for p in end_patches {
                    f.patch_jump(p, end_ip);
                }
            }
            Opcode::For => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::IterInit);
                let exit_local_depth = f.local_depth;
                let loop_start = f.chunk.code.len();
                let j_exit = f.emit(Inst::IterNext(0));
                f.local_depth += 1;
                f.loops.push(LoopCtx {
                    continue_target: loop_start,
                    body_local_depth: f.local_depth,
                    exit_local_depth,
                    defer_depth: f.defer_depth,
                    try_depth: f.try_depth,
                    is_for: true,
                    break_patches: Vec::new(),
                });
                self.lower_expr(pos, f)?;
                f.emit(Inst::Pop);
                f.emit(Inst::PopLocals(1));
                f.emit(Inst::Jump(loop_start as u32));
                f.local_depth -= 1;
                let lctx = f.loops.pop().unwrap();
                let exit_ip = f.here();
                f.patch_jump(j_exit, exit_ip);
                for bp in lctx.break_patches {
                    f.patch_jump(bp, exit_ip);
                }
                f.emit(Inst::IterPop);
                f.emit(Inst::PushNone);
            }
            Opcode::While => {
                let exit_local_depth = f.local_depth;
                let loop_start = f.chunk.code.len();
                self.lower_expr(pos, f)?;
                let j_exit = f.emit(Inst::JumpIfFalse(0));
                f.loops.push(LoopCtx {
                    continue_target: loop_start,
                    body_local_depth: f.local_depth,
                    exit_local_depth,
                    defer_depth: f.defer_depth,
                    try_depth: f.try_depth,
                    is_for: false,
                    break_patches: Vec::new(),
                });
                self.lower_expr(pos, f)?;
                f.emit(Inst::Pop);
                f.emit(Inst::Jump(loop_start as u32));
                let lctx = f.loops.pop().unwrap();
                let exit_ip = f.here();
                f.patch_jump(j_exit, exit_ip);
                for bp in lctx.break_patches {
                    f.patch_jump(bp, exit_ip);
                }
                f.emit(Inst::PushNone);
            }
            Opcode::Break => {
                let (pop_locals, pop_defers, pop_trys) = {
                    let lctx = f
                        .loops
                        .last()
                        .ok_or_else(|| "break outside loop".to_string())?;
                    (
                        f.local_depth.saturating_sub(lctx.exit_local_depth),
                        f.defer_depth.saturating_sub(lctx.defer_depth),
                        f.try_depth.saturating_sub(lctx.try_depth),
                    )
                };
                for _ in 0..pop_trys {
                    f.emit(Inst::PopTry);
                }
                for _ in 0..pop_defers {
                    f.emit(Inst::ExitDeferScope);
                }
                if pop_locals > 0 {
                    f.emit(Inst::PopLocals(pop_locals as u8));
                }
                let bp = f.emit(Inst::Jump(0));
                f.loops.last_mut().unwrap().break_patches.push(bp);
            }
            Opcode::Cont => {
                let (pop_locals, pop_defers, pop_trys, target) = {
                    let lctx = f
                        .loops
                        .last()
                        .ok_or_else(|| "continue outside loop".to_string())?;
                    let target_depth = if lctx.is_for {
                        lctx.exit_local_depth
                    } else {
                        lctx.body_local_depth
                    };
                    (
                        f.local_depth.saturating_sub(target_depth),
                        f.defer_depth.saturating_sub(lctx.defer_depth),
                        f.try_depth.saturating_sub(lctx.try_depth),
                        lctx.continue_target as u32,
                    )
                };
                for _ in 0..pop_trys {
                    f.emit(Inst::PopTry);
                }
                for _ in 0..pop_defers {
                    f.emit(Inst::ExitDeferScope);
                }
                if pop_locals > 0 {
                    f.emit(Inst::PopLocals(pop_locals as u8));
                }
                f.emit(Inst::Jump(target));
            }
            Opcode::Ret => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::Ret);
            }
            Opcode::Try => {
                let j_handler = f.emit(Inst::PushTry(0));
                f.try_depth += 1;
                self.lower_expr(pos, f)?;
                f.try_depth -= 1;
                f.emit(Inst::PopTry);
                let j_end = f.emit(Inst::Jump(0));
                let handler_ip = f.here();
                f.patch_jump(j_handler, handler_ip);
                // Runtime pushes caught fault value onto operand stack before jumping to handler_ip
                f.emit(Inst::PushLocal);
                f.local_depth += 1;
                self.lower_expr(pos, f)?;
                f.local_depth -= 1;
                f.emit(Inst::PopLocals(1));
                let end_ip = f.here();
                f.patch_jump(j_end, end_ip);
            }
            Opcode::Throw => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::Throw);
            }
            Opcode::Defer => {
                let mut dchunk = FnLower::new(format!("<defer in {}>", f.chunk.name), 0);
                dchunk.current_span = f.current_span;
                self.lower_expr(pos, &mut dchunk)?;
                dchunk.emit(Inst::Ret);
                let chunk_id = self.chunks.len() as u32;
                self.chunks.push(dchunk.chunk);
                f.emit(Inst::PushDefer(chunk_id));
                f.emit(Inst::PushNone);
            }
            Opcode::StrCat => {
                let n = self.expect_arity(pos)?;
                for _ in 0..n {
                    self.lower_expr(pos, f)?;
                }
                f.emit(Inst::StrCat(n));
            }
            Opcode::Say => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::Say);
            }
            Opcode::Out => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::Out);
            }
            // Unary ops
            Opcode::Neg => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::Neg);
            }
            Opcode::Not => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::Not);
            }
            Opcode::Bnot => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::Bnot);
            }
            Opcode::Len => {
                self.lower_expr(pos, f)?;
                f.emit(Inst::Len);
            }
            // Short-circuit logic & coalesce
            Opcode::And => {
                self.lower_expr(pos, f)?;
                let j = f.emit(Inst::JumpIfFalseKeep(0));
                f.emit(Inst::Pop);
                self.lower_expr(pos, f)?;
                let end = f.here();
                f.patch_jump(j, end);
            }
            Opcode::Or => {
                self.lower_expr(pos, f)?;
                let j = f.emit(Inst::JumpIfTrueKeep(0));
                f.emit(Inst::Pop);
                self.lower_expr(pos, f)?;
                let end = f.here();
                f.patch_jump(j, end);
            }
            Opcode::Coalesce => {
                self.lower_expr(pos, f)?;
                let j = f.emit(Inst::JumpIfNotNoneKeep(0));
                f.emit(Inst::Pop);
                self.lower_expr(pos, f)?;
                let end = f.here();
                f.patch_jump(j, end);
            }
            // Standard binary ops
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Div
            | Opcode::Idiv
            | Opcode::Mod
            | Opcode::Pow
            | Opcode::Eq
            | Opcode::Neq
            | Opcode::Lt
            | Opcode::Lte
            | Opcode::Gt
            | Opcode::Gte
            | Opcode::Band
            | Opcode::Bor
            | Opcode::Bxor
            | Opcode::Shl
            | Opcode::Shr
            | Opcode::Range
            | Opcode::GetI
            | Opcode::Has
            | Opcode::Push => {
                self.lower_expr(pos, f)?;
                self.lower_expr(pos, f)?;
                let inst = match op {
                    Opcode::Add => Inst::Add,
                    Opcode::Sub => Inst::Sub,
                    Opcode::Mul => Inst::Mul,
                    Opcode::Div => Inst::Div,
                    Opcode::Idiv => Inst::Idiv,
                    Opcode::Mod => Inst::Mod,
                    Opcode::Pow => Inst::Pow,
                    Opcode::Eq => Inst::Eq,
                    Opcode::Neq => Inst::Neq,
                    Opcode::Lt => Inst::Lt,
                    Opcode::Lte => Inst::Lte,
                    Opcode::Gt => Inst::Gt,
                    Opcode::Gte => Inst::Gte,
                    Opcode::Band => Inst::Band,
                    Opcode::Bor => Inst::Bor,
                    Opcode::Bxor => Inst::Bxor,
                    Opcode::Shl => Inst::Shl,
                    Opcode::Shr => Inst::Shr,
                    Opcode::Range => Inst::Range,
                    Opcode::GetI => Inst::GetI,
                    Opcode::Has => Inst::Has,
                    Opcode::Push => Inst::Push,
                    _ => unreachable!(),
                };
                f.emit(inst);
            }
            // Collections & Accessors
            Opcode::List => {
                let n = self.expect_arity(pos)?;
                for _ in 0..n {
                    self.lower_expr(pos, f)?;
                }
                f.emit(Inst::MakeList(n));
            }
            Opcode::Rec => {
                let n = self.expect_arity(pos)? as usize;
                let mut keys = Vec::with_capacity(n);
                for _ in 0..n {
                    keys.push(self.expect_key(pos)?);
                    self.lower_expr(pos, f)?;
                }
                let rec_id = f.chunk.rec_keys.len() as u32;
                f.chunk.rec_keys.push(keys);
                f.emit(Inst::MakeRec(rec_id));
            }
            Opcode::Dict => {
                let n = self.expect_arity(pos)?;
                for _ in 0..n {
                    self.lower_expr(pos, f)?;
                    self.lower_expr(pos, f)?;
                }
                f.emit(Inst::MakeDict(n));
            }
            Opcode::GetK => {
                self.lower_expr(pos, f)?;
                let kid = self.expect_key(pos)?;
                f.emit(Inst::GetK(kid));
            }
            Opcode::OptGet => {
                self.lower_expr(pos, f)?;
                let kid = self.expect_key(pos)?;
                f.emit(Inst::OptGet(kid));
            }
            Opcode::Slice => {
                self.lower_expr(pos, f)?;
                self.lower_expr(pos, f)?;
                self.lower_expr(pos, f)?;
                f.emit(Inst::Slice);
            }
            Opcode::Use | Opcode::Export | Opcode::Type | Opcode::Def => {
                return Err(format!("top-level opcode {op} inside expression"));
            }
        }
        Ok(())
    }

    fn parse_pattern(&self, pos: &mut usize) -> Result<Pat, String> {
        let tok = self.next_tok(pos)?;
        match tok {
            Token::Wildcard => Ok(Pat::Wildcard),
            Token::Op(Opcode::None) => Ok(Pat::None),
            Token::Op(Opcode::True) => Ok(Pat::Bool(true)),
            Token::Op(Opcode::False) => Ok(Pat::Bool(false)),
            Token::SmallInt(v) => Ok(Pat::Int(v as i64)),
            Token::Op(Opcode::Num) => {
                let (nv, consumed) = decode_num_payload(&self.tokens[*pos..])?;
                *pos += consumed;
                match nv {
                    NumValue::Int(i) => Ok(Pat::Int(i)),
                    NumValue::Float(v) => Ok(Pat::Float(v)),
                }
            }
            Token::Str(id) => Ok(Pat::Str(id)),
            Token::Type(tid) => Ok(Pat::Type(tid)),
            other => Err(format!("invalid pattern token {other}")),
        }
    }
}

/// Check if a `<SEQ>` contains any direct `<DEFER>` child (so non-defer blocks skip defer scoping).
fn seq_has_direct_defer(tokens: &[Token], mut pos: usize, n: usize) -> bool {
    for _ in 0..n {
        if tokens.get(pos) == Some(&Token::Op(Opcode::Defer)) {
            return true;
        }
        if crate::vm::skip_node(tokens, &mut pos).is_err() {
            return false;
        }
    }
    false
}
