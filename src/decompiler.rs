//! Bidirectional Decompiler: Prefix AST Bytecode (`CompiledModule`) → Idiomatic English DSL.
//!
//! Lifts flat prefix token streams + sidecar tables back into readable, re-sugared English DSL:
//! - Flattens `<LET>` / `<BOX>` / `<SEQ>` chains into indented statement blocks
//! - Re-sugars `if` / `elif` / `else` (omitting trailing `else none`)
//! - Recovers compound assignments (`+=`, `-=`, `*=`, `/=`, `//=`, `%=`) on locals, fields, and indices
//! - Recovers shorthand record literals (`{id: p0.next_id v0}`)
//! - Recovers collection/string pipes (`xs | find it.id == p1`) with implicit `it` lambdas
//! - Recovers string interpolation (`"$v0 has $v1"`) and raw `say` lines
//! - Recovers declarative HTTP routes (`get`, `post`, `put`, `del`) with hoisted `T:id` schemas
//! - Handles all 64 opcodes (`0x00`..=`0x3F`) so `compile(decompile(m))` preserves semantics and
//!   round-trips canonical compiled modules token-for-token.

use std::collections::HashSet;
use std::fmt;

use crate::intrinsics::{FIRST_USER_FN_ID, FIRST_USER_TYPE_ID, intrinsic_name};
use crate::ir::{
    CompiledModule, ExternTable, NumValue, SidecarTables, Token, decode_num_payload,
    read_resolved_token,
};
use crate::opcode::Opcode;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecompileError {
    pub token_index: usize,
    pub message: String,
}

impl fmt::Display for DecompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "decompile error at token #{}: {}",
            self.token_index, self.message
        )
    }
}

impl std::error::Error for DecompileError {}

/// Structured intermediate tree decoded from the flat prefix token stream before pretty-printing.
#[derive(Debug, Clone, PartialEq)]
enum Node {
    // Top-level
    Use(u16),
    ExportFn(u16),
    ExportType(u16),
    TypeDecl {
        tid: u16,
        fields: Vec<(u16, u16)>,
    },
    Def {
        fn_id: u16,
        arity: u8,
        body: Box<Node>,
    },

    // Atoms
    Param(u8),
    Local(u8),
    Int(i64),
    Float(f64),
    FnRef(u16),
    Str(u16),
    TypeRef(u16),
    Wildcard,
    None,
    Bool(bool),

    // Bindings & Mutation
    Fn {
        arity: u8,
        body: Box<Node>,
    },
    Let {
        val: Box<Node>,
        body: Box<Node>,
    },
    Box {
        val: Box<Node>,
        body: Box<Node>,
    },
    Set {
        local: u8,
        val: Box<Node>,
    },
    SetK {
        obj: Box<Node>,
        key: u16,
        val: Box<Node>,
    },
    SetI {
        col: Box<Node>,
        idx: Box<Node>,
        val: Box<Node>,
    },
    Seq(Vec<Node>),
    Call {
        target: Box<Node>,
        args: Vec<Node>,
    },

    // Control Flow & Errors
    If {
        cond: Box<Node>,
        then_br: Box<Node>,
        else_br: Box<Node>,
    },
    Match {
        val: Box<Node>,
        arms: Vec<(Node, Node)>,
    },
    For {
        iter: Box<Node>,
        body: Box<Node>,
    },
    While {
        cond: Box<Node>,
        body: Box<Node>,
    },
    Break,
    Cont,
    Ret(Box<Node>),
    Try {
        body: Box<Node>,
        handler: Box<Node>,
    },
    Throw(Box<Node>),
    Defer(Box<Node>),

    // Output & Strings
    StrCat(Vec<Node>),
    Say(Box<Node>),
    Out(Box<Node>),

    // Unary & Binary Ops
    Unary(Opcode, Box<Node>),
    Binary(Opcode, Box<Node>, Box<Node>),

    // Collections & Accessors
    List(Vec<Node>),
    Rec(Vec<(u16, Node)>),
    Dict(Vec<(Node, Node)>),
    GetK(Box<Node>, u16),
    OptGet(Box<Node>, u16),
    GetI(Box<Node>, Box<Node>),
    Push(Box<Node>, Box<Node>),
    Slice(Box<Node>, Box<Node>, Box<Node>),
}

/// Decompile a `CompiledModule` (Prefix IR + sidecar tables) back into idiomatic English DSL.
pub fn decompile(module: &CompiledModule) -> Result<String, DecompileError> {
    let nodes = parse_stream(&module.tokens)?;
    let mut emitter = Emitter::new(&module.tables, Some(&module.externs));
    emitter.emit_module(&nodes);
    Ok(emitter.finish())
}

/// Decompile a bare expression token stream (e.g., `<SAY> S:1`) into English DSL.
pub fn decompile_expr(tokens: &[Token], tables: &SidecarTables) -> Result<String, DecompileError> {
    let mut pos = 0;
    let node = parse_node(tokens, &mut pos)?;
    let mut emitter = Emitter::new(tables, None);
    emitter.emit_stmt_node(&node, 0);
    Ok(emitter.finish())
}

// =============================================================================
// Phase 1: Decode flat Token stream into Prefix Node tree
// =============================================================================

fn parse_stream(tokens: &[Token]) -> Result<Vec<Node>, DecompileError> {
    let mut pos = 0;
    let mut out = Vec::new();
    while pos < tokens.len() {
        out.push(parse_node(tokens, &mut pos)?);
    }
    Ok(out)
}

fn next_tok(tokens: &[Token], pos: &mut usize) -> Result<Token, DecompileError> {
    let idx = *pos;
    read_resolved_token(tokens, pos).map_err(|message| DecompileError {
        token_index: idx,
        message,
    })
}

fn expect_arity(tokens: &[Token], pos: &mut usize) -> Result<u8, DecompileError> {
    let idx = *pos;
    match next_tok(tokens, pos)? {
        Token::Arity(n) => Ok(n),
        other => Err(DecompileError {
            token_index: idx,
            message: format!("expected <ARITY:n>, found {other}"),
        }),
    }
}

fn expect_key(tokens: &[Token], pos: &mut usize) -> Result<u16, DecompileError> {
    let idx = *pos;
    match next_tok(tokens, pos)? {
        Token::Key(k) => Ok(k),
        other => Err(DecompileError {
            token_index: idx,
            message: format!("expected K:id, found {other}"),
        }),
    }
}

fn expect_type(tokens: &[Token], pos: &mut usize) -> Result<u16, DecompileError> {
    let idx = *pos;
    match next_tok(tokens, pos)? {
        Token::Type(t) => Ok(t),
        other => Err(DecompileError {
            token_index: idx,
            message: format!("expected T:id, found {other}"),
        }),
    }
}

fn expect_fn(tokens: &[Token], pos: &mut usize) -> Result<u16, DecompileError> {
    let idx = *pos;
    match next_tok(tokens, pos)? {
        Token::Fn(f) => Ok(f),
        other => Err(DecompileError {
            token_index: idx,
            message: format!("expected #fn, found {other}"),
        }),
    }
}

fn parse_node(tokens: &[Token], pos: &mut usize) -> Result<Node, DecompileError> {
    let idx = *pos;
    let tok = next_tok(tokens, pos)?;
    match tok {
        Token::Param(i) => Ok(Node::Param(i)),
        Token::Local(d) => Ok(Node::Local(d)),
        Token::SmallInt(v) => Ok(Node::Int(v as i64)),
        Token::Fn(id) => Ok(Node::FnRef(id)),
        Token::Str(id) => Ok(Node::Str(id)),
        Token::Type(id) => Ok(Node::TypeRef(id)),
        Token::Wildcard => Ok(Node::Wildcard),
        Token::Op(op) => parse_op(op, tokens, pos, idx),
        other => Err(DecompileError {
            token_index: idx,
            message: format!("unexpected token {other} at node start"),
        }),
    }
}

fn parse_op(
    op: Opcode,
    tokens: &[Token],
    pos: &mut usize,
    idx: usize,
) -> Result<Node, DecompileError> {
    match op {
        Opcode::Use => Ok(Node::Use(expect_fn(tokens, pos)?)),
        Opcode::Export => {
            let eidx = *pos;
            match next_tok(tokens, pos)? {
                Token::Fn(id) => Ok(Node::ExportFn(id)),
                Token::Type(id) => Ok(Node::ExportType(id)),
                other => Err(DecompileError {
                    token_index: eidx,
                    message: format!("expected #fn or T:id after <EXPORT>, found {other}"),
                }),
            }
        }
        Opcode::Type => {
            let tid = expect_type(tokens, pos)?;
            let n = expect_arity(tokens, pos)? as usize;
            let mut fields = Vec::with_capacity(n);
            for _ in 0..n {
                let k = expect_key(tokens, pos)?;
                let t = expect_type(tokens, pos)?;
                fields.push((k, t));
            }
            Ok(Node::TypeDecl { tid, fields })
        }
        Opcode::Def => {
            let fn_id = expect_fn(tokens, pos)?;
            let arity = expect_arity(tokens, pos)?;
            let body = Box::new(parse_node(tokens, pos)?);
            Ok(Node::Def { fn_id, arity, body })
        }
        Opcode::Fn => {
            let arity = expect_arity(tokens, pos)?;
            let body = Box::new(parse_node(tokens, pos)?);
            Ok(Node::Fn { arity, body })
        }
        Opcode::Let => {
            let val = Box::new(parse_node(tokens, pos)?);
            let body = Box::new(parse_node(tokens, pos)?);
            Ok(Node::Let { val, body })
        }
        Opcode::Box => {
            let val = Box::new(parse_node(tokens, pos)?);
            let body = Box::new(parse_node(tokens, pos)?);
            Ok(Node::Box { val, body })
        }
        Opcode::Set => {
            let lidx = *pos;
            let local = match next_tok(tokens, pos)? {
                Token::Local(d) => d,
                other => {
                    return Err(DecompileError {
                        token_index: lidx,
                        message: format!("expected @d after <SET>, found {other}"),
                    });
                }
            };
            let val = Box::new(parse_node(tokens, pos)?);
            Ok(Node::Set { local, val })
        }
        Opcode::SetK => {
            let obj = Box::new(parse_node(tokens, pos)?);
            let key = expect_key(tokens, pos)?;
            let val = Box::new(parse_node(tokens, pos)?);
            Ok(Node::SetK { obj, key, val })
        }
        Opcode::SetI => {
            let col = Box::new(parse_node(tokens, pos)?);
            let i = Box::new(parse_node(tokens, pos)?);
            let val = Box::new(parse_node(tokens, pos)?);
            Ok(Node::SetI { col, idx: i, val })
        }
        Opcode::Seq => {
            let n = expect_arity(tokens, pos)? as usize;
            let mut items = Vec::with_capacity(n);
            for _ in 0..n {
                items.push(parse_node(tokens, pos)?);
            }
            Ok(Node::Seq(items))
        }
        Opcode::Call => {
            let target = Box::new(parse_node(tokens, pos)?);
            let n = expect_arity(tokens, pos)? as usize;
            let mut args = Vec::with_capacity(n);
            for _ in 0..n {
                args.push(parse_node(tokens, pos)?);
            }
            Ok(Node::Call { target, args })
        }
        Opcode::If => {
            let cond = Box::new(parse_node(tokens, pos)?);
            let then_br = Box::new(parse_node(tokens, pos)?);
            let else_br = Box::new(parse_node(tokens, pos)?);
            Ok(Node::If {
                cond,
                then_br,
                else_br,
            })
        }
        Opcode::Match => {
            let val = Box::new(parse_node(tokens, pos)?);
            let n = expect_arity(tokens, pos)? as usize;
            let mut arms = Vec::with_capacity(n);
            for _ in 0..n {
                let pat = parse_node(tokens, pos)?;
                let body = parse_node(tokens, pos)?;
                arms.push((pat, body));
            }
            Ok(Node::Match { val, arms })
        }
        Opcode::For => {
            let iter = Box::new(parse_node(tokens, pos)?);
            let body = Box::new(parse_node(tokens, pos)?);
            Ok(Node::For { iter, body })
        }
        Opcode::While => {
            let cond = Box::new(parse_node(tokens, pos)?);
            let body = Box::new(parse_node(tokens, pos)?);
            Ok(Node::While { cond, body })
        }
        Opcode::Break => Ok(Node::Break),
        Opcode::Cont => Ok(Node::Cont),
        Opcode::Ret => Ok(Node::Ret(Box::new(parse_node(tokens, pos)?))),
        Opcode::Try => {
            let body = Box::new(parse_node(tokens, pos)?);
            let handler = Box::new(parse_node(tokens, pos)?);
            Ok(Node::Try { body, handler })
        }
        Opcode::Throw => Ok(Node::Throw(Box::new(parse_node(tokens, pos)?))),
        Opcode::Defer => Ok(Node::Defer(Box::new(parse_node(tokens, pos)?))),
        Opcode::None => Ok(Node::None),
        Opcode::True => Ok(Node::Bool(true)),
        Opcode::False => Ok(Node::Bool(false)),
        Opcode::Num => {
            let (nv, consumed) = decode_num_payload(&tokens[*pos..]).map_err(|msg| {
                DecompileError {
                    token_index: idx,
                    message: msg,
                }
            })?;
            *pos += consumed;
            match nv {
                NumValue::Int(i) => Ok(Node::Int(i)),
                NumValue::Float(f) => Ok(Node::Float(f)),
            }
        }
        Opcode::StrCat => {
            let n = expect_arity(tokens, pos)? as usize;
            let mut parts = Vec::with_capacity(n);
            for _ in 0..n {
                parts.push(parse_node(tokens, pos)?);
            }
            Ok(Node::StrCat(parts))
        }
        Opcode::Say => Ok(Node::Say(Box::new(parse_node(tokens, pos)?))),
        Opcode::Out => Ok(Node::Out(Box::new(parse_node(tokens, pos)?))),
        Opcode::Neg | Opcode::Not | Opcode::Bnot | Opcode::Len => {
            Ok(Node::Unary(op, Box::new(parse_node(tokens, pos)?)))
        }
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
        | Opcode::And
        | Opcode::Or
        | Opcode::Band
        | Opcode::Bor
        | Opcode::Bxor
        | Opcode::Shl
        | Opcode::Shr
        | Opcode::Range
        | Opcode::Coalesce
        | Opcode::Has => {
            let a = Box::new(parse_node(tokens, pos)?);
            let b = Box::new(parse_node(tokens, pos)?);
            Ok(Node::Binary(op, a, b))
        }
        Opcode::List => {
            let n = expect_arity(tokens, pos)? as usize;
            let mut items = Vec::with_capacity(n);
            for _ in 0..n {
                items.push(parse_node(tokens, pos)?);
            }
            Ok(Node::List(items))
        }
        Opcode::Rec => {
            let n = expect_arity(tokens, pos)? as usize;
            let mut pairs = Vec::with_capacity(n);
            for _ in 0..n {
                let k = expect_key(tokens, pos)?;
                let v = parse_node(tokens, pos)?;
                pairs.push((k, v));
            }
            Ok(Node::Rec(pairs))
        }
        Opcode::Dict => {
            let n = expect_arity(tokens, pos)? as usize;
            let mut pairs = Vec::with_capacity(n);
            for _ in 0..n {
                let k = parse_node(tokens, pos)?;
                let v = parse_node(tokens, pos)?;
                pairs.push((k, v));
            }
            Ok(Node::Dict(pairs))
        }
        Opcode::GetK => {
            let obj = Box::new(parse_node(tokens, pos)?);
            let key = expect_key(tokens, pos)?;
            Ok(Node::GetK(obj, key))
        }
        Opcode::OptGet => {
            let obj = Box::new(parse_node(tokens, pos)?);
            let key = expect_key(tokens, pos)?;
            Ok(Node::OptGet(obj, key))
        }
        Opcode::GetI => {
            let col = Box::new(parse_node(tokens, pos)?);
            let idx = Box::new(parse_node(tokens, pos)?);
            Ok(Node::GetI(col, idx))
        }
        Opcode::Push => {
            let list = Box::new(parse_node(tokens, pos)?);
            let val = Box::new(parse_node(tokens, pos)?);
            Ok(Node::Push(list, val))
        }
        Opcode::Slice => {
            let col = Box::new(parse_node(tokens, pos)?);
            let start = Box::new(parse_node(tokens, pos)?);
            let end = Box::new(parse_node(tokens, pos)?);
            Ok(Node::Slice(col, start, end))
        }
    }
}

// =============================================================================
// Phase 2: Re-sugar & Pretty-Print Node Tree to Idiomatic English DSL
// =============================================================================

struct Emitter<'a> {
    tables: &'a SidecarTables,
    externs: Option<&'a ExternTable>,
    out: String,
    params: Vec<String>,
    locals: Vec<String>,
    local_counter: usize,
    reserved_names: HashSet<String>,
    synthetic_route_types: HashSet<u16>,
}

impl<'a> Emitter<'a> {
    fn new(tables: &'a SidecarTables, externs: Option<&'a ExternTable>) -> Self {
        let mut reserved = HashSet::new();
        for name in &tables.fns {
            reserved.insert(name.clone());
        }
        for t in &tables.types {
            reserved.insert(t.name.clone());
        }
        for kw in [
            "use", "pub", "type", "fn", "if", "elif", "else", "match", "for", "in", "while",
            "break", "continue", "ret", "try", "catch", "fail", "defer", "say", "out", "none",
            "true", "false", "and", "or", "not", "band", "bor", "bxor", "bnot", "shl", "shr",
            "len", "dict", "extern", "it",
        ] {
            reserved.insert(kw.to_string());
        }
        let mut synthetic_route_types = HashSet::new();
        for (i, t) in tables.types.iter().enumerate() {
            if t.name.starts_with("__route_schema_") {
                synthetic_route_types.insert(FIRST_USER_TYPE_ID + i as u16);
            }
        }
        Self {
            tables,
            externs,
            out: String::new(),
            params: Vec::new(),
            locals: Vec::new(),
            local_counter: 0,
            reserved_names: reserved,
            synthetic_route_types,
        }
    }

    fn finish(self) -> String {
        self.out
    }

    fn push_indent(&mut self, depth: usize) {
        for _ in 0..depth {
            self.out.push_str("  ");
        }
    }

    fn fresh_local(&mut self, prefix: &str) -> String {
        loop {
            let candidate = format!("{prefix}{}", self.local_counter);
            self.local_counter += 1;
            if !self.reserved_names.contains(&candidate)
                && !self.params.contains(&candidate)
                && !self.locals.contains(&candidate)
            {
                return candidate;
            }
        }
    }

    fn fresh_param(&self, idx: u8) -> String {
        let mut candidate = format!("p{idx}");
        while self.reserved_names.contains(&candidate) {
            candidate.push('_');
        }
        candidate
    }

    fn key_name(&self, kid: u16) -> String {
        self.tables
            .keys
            .get(kid as usize)
            .cloned()
            .unwrap_or_else(|| format!("k{kid}"))
    }

    fn str_val(&self, sid: u16) -> String {
        self.tables
            .strs
            .get(sid as usize)
            .cloned()
            .unwrap_or_default()
    }

    fn fn_name(&self, fid: u16) -> String {
        if fid < FIRST_USER_FN_ID {
            intrinsic_name(fid)
                .map(str::to_string)
                .unwrap_or_else(|| format!("intrinsic_{fid}"))
        } else {
            self.tables
                .fns
                .get((fid - FIRST_USER_FN_ID) as usize)
                .cloned()
                .unwrap_or_else(|| format!("fn_{fid}"))
        }
    }

    fn type_name(&self, tid: u16) -> String {
        self.tables
            .type_name(tid)
            .map(str::to_string)
            .unwrap_or_else(|| format!("Type{tid}"))
    }

    fn local_name(&self, d: u8) -> String {
        self.locals
            .len()
            .checked_sub(1 + d as usize)
            .and_then(|i| self.locals.get(i))
            .cloned()
            .unwrap_or_else(|| format!("__local_{d}"))
    }

    fn param_name(&self, i: u8) -> String {
        self.params
            .get(i as usize)
            .cloned()
            .unwrap_or_else(|| format!("p{i}"))
    }

    fn emit_module(&mut self, nodes: &[Node]) {
        // Pre-scan exported functions & types so we can emit `pub fn` / `pub type` inline.
        let mut exported_fns = HashSet::new();
        let mut exported_types = HashSet::new();
        for n in nodes {
            match n {
                Node::ExportFn(id) => {
                    exported_fns.insert(*id);
                }
                Node::ExportType(id) => {
                    exported_types.insert(*id);
                }
                _ => {}
            }
        }

        // Check whether there are any other top-level declarations alongside `#main`.
        let mut first = true;

        // Emit `extern crate` and `extern fn` declarations from the sidecar ExternTable.
        if let Some(ext) = self.externs {
            for c in &ext.crates {
                if !first {
                    self.out.push('\n');
                }
                first = false;
                self.out.push_str("extern crate ");
                self.out.push_str(&c.name);
                if c.path.is_none() && c.features.is_empty() {
                    if let Some(v) = &c.version {
                        self.out.push(' ');
                        self.out.push_str(&quote_string(v));
                    } else {
                        self.out.push_str(" \"*\"");
                    }
                } else {
                    self.out.push_str(" {");
                    let mut need_sep = false;
                    if let Some(v) = &c.version {
                        self.out.push_str("version: ");
                        self.out.push_str(&quote_string(v));
                        need_sep = true;
                    }
                    if let Some(p) = &c.path {
                        if need_sep {
                            self.out.push_str(", ");
                        }
                        self.out.push_str("path: ");
                        self.out.push_str(&quote_string(p));
                        need_sep = true;
                    }
                    if !c.features.is_empty() {
                        if need_sep {
                            self.out.push_str(", ");
                        }
                        self.out.push_str("features: [");
                        for (i, feat) in c.features.iter().enumerate() {
                            if i > 0 {
                                self.out.push_str(", ");
                            }
                            self.out.push_str(&quote_string(feat));
                        }
                        self.out.push(']');
                    }
                    self.out.push('}');
                }
                self.out.push('\n');
            }
            for f in &ext.fns {
                if !first {
                    self.out.push('\n');
                }
                first = false;
                self.out.push_str("extern fn ");
                self.out.push_str(&f.name);
                self.out.push('(');
                for (i, (pname, pty)) in f.params.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.out.push_str(pname);
                    self.out.push_str(": ");
                    self.out.push_str(pty.as_dsl());
                }
                self.out.push_str(") -> ");
                self.out.push_str(f.ret.as_dsl());
                if f.fallible {
                    self.out.push('?');
                }
                if f.rust_path != f.name.replace('.', "::") {
                    self.out.push_str(" as ");
                    self.out.push_str(&quote_string(&f.rust_path));
                }
                self.out.push('\n');
            }
        }

        for node in nodes {
            match node {
                Node::ExportFn(_) | Node::ExportType(_) => continue,
                Node::TypeDecl { tid, .. } if self.synthetic_route_types.contains(tid) => continue,
                Node::Use(mod_id) => {
                    if !first {
                        self.out.push('\n');
                    }
                    first = false;
                    self.out.push_str("use ");
                    self.out.push_str(&self.fn_name(*mod_id));
                    self.out.push('\n');
                }
                Node::TypeDecl { tid, fields } => {
                    if !first {
                        self.out.push('\n');
                    }
                    first = false;
                    if exported_types.contains(tid) {
                        self.out.push_str("pub ");
                    }
                    self.out.push_str("type ");
                    self.out.push_str(&self.type_name(*tid));
                    self.out.push_str(" {");
                    for (i, &(k, t)) in fields.iter().enumerate() {
                        if i > 0 {
                            self.out.push(' ');
                        }
                        self.out.push_str(&self.key_name(k));
                        self.out.push_str(": ");
                        self.out.push_str(&self.type_name(t));
                    }
                    self.out.push_str("}\n");
                }
                Node::Def { fn_id, arity, body } => {
                    if !first {
                        self.out.push('\n');
                    }
                    first = false;
                    let name = self.fn_name(*fn_id);
                    let is_pub = exported_fns.contains(fn_id);
                    let is_implicit_main = name == "main" && *arity == 0 && !is_pub;
                    if is_implicit_main {
                        let saved_params = std::mem::take(&mut self.params);
                        let saved_locals = std::mem::take(&mut self.locals);
                        let saved_counter = self.local_counter;
                        self.local_counter = 0;
                        self.emit_block(body, 0);
                        self.params = saved_params;
                        self.locals = saved_locals;
                        self.local_counter = saved_counter;
                    } else {
                        self.emit_def(&name, is_pub, *arity, body);
                    }
                }
                other => {
                    if !first {
                        self.out.push('\n');
                    }
                    first = false;
                    self.emit_stmt_node(other, 0);
                }
            }
        }
    }

    fn emit_def(&mut self, name: &str, is_pub: bool, arity: u8, body: &Node) {
        let saved_params = std::mem::take(&mut self.params);
        let saved_locals = std::mem::take(&mut self.locals);
        let saved_counter = self.local_counter;
        self.local_counter = 0;

        for i in 0..arity {
            self.params.push(self.fresh_param(i));
        }

        if arity == 0
            && let Some(const_name) = name.strip_prefix(crate::compiler::CONST_FN_PREFIX)
        {
            if is_pub {
                self.out.push_str("pub ");
            }
            self.out.push_str("const ");
            self.out.push_str(const_name);
            self.out.push_str(" = ");
            let rhs = self.format_expr(body, 0);
            self.out.push_str(&rhs);
            self.out.push('\n');
            self.params = saved_params;
            self.locals = saved_locals;
            self.local_counter = saved_counter;
            return;
        }

        if !is_pub && arity == 0 && let Some(desc) = name.strip_prefix("test:") {
            self.out.push_str("test ");
            self.out.push_str(&format!("{desc:?}"));
            self.out.push('\n');
        } else {
            if is_pub {
                self.out.push_str("pub ");
            }
            self.out.push_str("fn ");
            self.out.push_str(name);
            for p in &self.params {
                self.out.push(' ');
                self.out.push_str(p);
            }
            self.out.push('\n');
        }

        // Unwrap leading parameter-boxing `<BOX> %i ...` emitted when a parameter is mutated
        let mut cur_body = body;
        let mut boxed_param_count = 0usize;
        while let Node::Box { val, body: inner } = cur_body {
            if let Node::Param(pi) = val.as_ref()
                && (*pi as usize) < self.params.len()
            {
                let pname = self.params[*pi as usize].clone();
                self.locals.push(pname);
                boxed_param_count += 1;
                cur_body = inner;
                continue;
            }
            break;
        }

        self.emit_block(cur_body, 1);

        for _ in 0..boxed_param_count {
            self.locals.pop();
        }
        self.params = saved_params;
        self.locals = saved_locals;
        self.local_counter = saved_counter;
    }

    /// Emit a node as an indented block of one or more statements.
    fn emit_block(&mut self, node: &Node, depth: usize) {
        match node {
            Node::Seq(items) => {
                for item in items {
                    self.emit_block(item, depth);
                }
            }
            Node::Let { val, body } | Node::Box { val, body } => {
                let vname = self.fresh_local("v");
                let rhs = indent_multiline(&self.format_expr(val, 0), depth);
                self.push_indent(depth);
                self.out.push_str(&vname);
                self.out.push_str(" = ");
                self.out.push_str(&rhs);
                self.out.push('\n');

                self.locals.push(vname);
                if !matches!(body.as_ref(), Node::None) {
                    self.emit_block(body, depth);
                }
                self.locals.pop();
            }
            other => self.emit_stmt_node(other, depth),
        }
    }

    fn emit_stmt_node(&mut self, node: &Node, depth: usize) {
        match node {
            Node::Seq(_) | Node::Let { .. } | Node::Box { .. } => {
                self.emit_block(node, depth);
            }
            Node::Set { local, val } => {
                let target_name = self.local_name(*local);
                self.push_indent(depth);
                if let Some((op_sym, rhs)) = match_compound_local(*local, val) {
                    let rhs_s = indent_multiline(&self.format_expr(rhs, 0), depth);
                    self.out.push_str(&format!("{target_name} {op_sym}= {rhs_s}\n"));
                } else {
                    let rhs_s = indent_multiline(&self.format_expr(val, 0), depth);
                    self.out.push_str(&format!("{target_name} = {rhs_s}\n"));
                }
            }
            Node::SetK { obj, key, val } => {
                let obj_s = self.format_expr(obj, PREC_POSTFIX);
                let kname = self.key_name(*key);
                self.push_indent(depth);
                if let Some((op_sym, rhs)) = match_compound_field(obj, *key, val) {
                    let rhs_s = indent_multiline(&self.format_expr(rhs, 0), depth);
                    self.out.push_str(&format!("{obj_s}.{kname} {op_sym}= {rhs_s}\n"));
                } else {
                    let rhs_s = indent_multiline(&self.format_expr(val, 0), depth);
                    self.out.push_str(&format!("{obj_s}.{kname} = {rhs_s}\n"));
                }
            }
            Node::SetI { col, idx, val } => {
                let col_s = self.format_expr(col, PREC_POSTFIX);
                let idx_s = self.format_expr(idx, 0);
                self.push_indent(depth);
                if let Some((op_sym, rhs)) = match_compound_index(col, idx, val) {
                    let rhs_s = indent_multiline(&self.format_expr(rhs, 0), depth);
                    self.out.push_str(&format!("{col_s}[{idx_s}] {op_sym}= {rhs_s}\n"));
                } else {
                    let rhs_s = indent_multiline(&self.format_expr(val, 0), depth);
                    self.out.push_str(&format!("{col_s}[{idx_s}] = {rhs_s}\n"));
                }
            }
            Node::If {
                cond,
                then_br,
                else_br,
            } => {
                self.emit_if_stmt(cond, then_br, else_br, depth, false);
            }
            Node::Match { val, arms } => {
                let vs = self.format_expr(val, 0);
                self.push_indent(depth);
                self.out.push_str(&format!("match {vs}\n"));
                for (pat, body) in arms {
                    let ps = self.format_pattern(pat);
                    self.push_indent(depth + 1);
                    if is_simple_inline_expr(body) {
                        let bs = self.format_expr(body, 0);
                        self.out.push_str(&format!("{ps} -> {bs}\n"));
                    } else {
                        self.out.push_str(&format!("{ps} ->\n"));
                        self.emit_block(body, depth + 2);
                    }
                }
            }
            Node::For { iter, body } => {
                let is = self.format_expr(iter, 0);
                let vname = self.fresh_local("v");
                self.push_indent(depth);
                self.out.push_str(&format!("for {vname} in {is}\n"));
                self.locals.push(vname);
                self.emit_block(body, depth + 1);
                self.locals.pop();
            }
            Node::While { cond, body } => {
                let cs = self.format_expr(cond, 0);
                self.push_indent(depth);
                self.out.push_str(&format!("while {cs}\n"));
                self.emit_block(body, depth + 1);
            }
            Node::Break => {
                self.push_indent(depth);
                self.out.push_str("break\n");
            }
            Node::Cont => {
                self.push_indent(depth);
                self.out.push_str("continue\n");
            }
            Node::Ret(expr) => {
                self.push_indent(depth);
                if matches!(expr.as_ref(), Node::None) {
                    self.out.push_str("ret\n");
                } else {
                    let es = indent_multiline(&self.format_expr(expr, 0), depth);
                    self.out.push_str(&format!("ret {es}\n"));
                }
            }
            Node::Try { body, handler } => {
                self.push_indent(depth);
                self.out.push_str("try\n");
                self.emit_block(body, depth + 1);
                let err_name = self.fresh_local("e");
                self.push_indent(depth);
                self.out.push_str(&format!("catch {err_name}\n"));
                self.locals.push(err_name);
                self.emit_block(handler, depth + 1);
                self.locals.pop();
            }
            Node::Throw(expr) => {
                let es = indent_multiline(&self.format_expr(expr, 0), depth);
                self.push_indent(depth);
                self.out.push_str(&format!("fail {es}\n"));
            }
            Node::Defer(body) => {
                self.push_indent(depth);
                if is_simple_inline_stmt(body) {
                    self.out.push_str("defer ");
                    let mut sub = self.spawn_inline();
                    sub.emit_stmt_node(body, 0);
                    self.local_counter = sub.local_counter;
                    self.out.push_str(sub.out.trim_start());
                } else {
                    self.out.push_str("defer\n");
                    self.emit_block(body, depth + 1);
                }
            }
            Node::Say(expr) => {
                self.push_indent(depth);
                self.emit_say(expr);
                self.out.push('\n');
            }
            Node::Out(expr) => {
                let es = indent_multiline(&self.format_expr(expr, 0), depth);
                self.push_indent(depth);
                self.out.push_str(&format!("out {es}\n"));
            }
            // Declarative HTTP route re-sugaring: `<CALL> #49..#52 <ARITY:3> S:path schema <FN> <ARITY:1> body`
            Node::Call { target, args } if self.try_emit_declarative_route(target, args, depth) => {}
            other => {
                let es = indent_multiline(&self.format_expr(other, 0), depth);
                self.push_indent(depth);
                self.out.push_str(&es);
                self.out.push('\n');
            }
        }
    }

    fn spawn_inline(&self) -> Self {
        Self {
            tables: self.tables,
            externs: self.externs,
            out: String::new(),
            params: self.params.clone(),
            locals: self.locals.clone(),
            local_counter: self.local_counter,
            reserved_names: self.reserved_names.clone(),
            synthetic_route_types: self.synthetic_route_types.clone(),
        }
    }

    fn emit_if_stmt(
        &mut self,
        cond: &Node,
        then_br: &Node,
        else_br: &Node,
        depth: usize,
        is_elif: bool,
    ) {
        let cs = self.format_expr(cond, 0);
        self.push_indent(depth);
        if is_elif {
            self.out.push_str(&format!("elif {cs}\n"));
        } else {
            self.out.push_str(&format!("if {cs}\n"));
        }
        self.emit_block(then_br, depth + 1);

        match else_br {
            Node::None => {}
            Node::If {
                cond: ec,
                then_br: et,
                else_br: ee,
            } => {
                self.emit_if_stmt(ec, et, ee, depth, true);
            }
            other => {
                self.push_indent(depth);
                self.out.push_str("else\n");
                self.emit_block(other, depth + 1);
            }
        }
    }

    fn emit_say(&mut self, expr: &Node) {
        match expr {
            Node::Str(sid) => {
                let s = self.str_val(*sid);
                if can_use_raw_say(&s) {
                    self.out.push_str("say ");
                    self.out.push_str(&escape_say_literal(&s));
                } else {
                    self.out.push_str("say(");
                    self.out.push_str(&quote_string(&s));
                    self.out.push(')');
                }
            }
            Node::StrCat(parts) if parts.iter().all(|p| !matches!(p, Node::Str(sid) if !can_use_raw_say(&self.str_val(*sid)))) => {
                // Check that parts don't start with leading whitespace that `say ` would eat
                let starts_ws = matches!(
                    parts.first(),
                    Some(Node::Str(sid)) if self.str_val(*sid).starts_with([' ', '\t'])
                );
                if starts_ws {
                    let es = self.format_expr(expr, 0);
                    self.out.push_str(&format!("say({es})"));
                } else {
                    self.out.push_str("say ");
                    for part in parts {
                        match part {
                            Node::Str(sid) => {
                                self.out.push_str(&escape_say_literal(&self.str_val(*sid)));
                            }
                            other => {
                                let es = self.format_expr(other, 0);
                                self.out.push_str(&format!("${{{es}}}"));
                            }
                        }
                    }
                }
            }
            other => {
                let es = self.format_expr(other, 0);
                self.out.push_str(&format!("say({es})"));
            }
        }
    }

    fn try_emit_declarative_route(&mut self, target: &Node, args: &[Node], depth: usize) -> bool {
        let Node::FnRef(fid @ (49..=52 | 57)) = target else {
            return false;
        };
        if args.len() != 3 {
            return false;
        }
        let Node::Str(path_sid) = args[0] else {
            return false;
        };
        let Node::Fn { arity: 1, body } = &args[2] else {
            return false;
        };
        let path = self.str_val(path_sid);

        // Extract optional body schema fields (excluding `:param:type` path parameters)
        let path_param_names: HashSet<String> = path
            .split('/')
            .filter_map(|seg| seg.strip_prefix(':'))
            .map(|rest| rest.split_once(':').map(|(n, _)| n).unwrap_or(rest).to_string())
            .collect();

        let body_fields: Option<Vec<(String, String)>> = match &args[1] {
            Node::None => None,
            Node::TypeRef(tid) if self.synthetic_route_types.contains(tid) => {
                let Some(schema) = self.tables.type_schema(*tid) else {
                    return false;
                };
                let body_only: Vec<(String, String)> = schema
                    .fields
                    .iter()
                    .filter_map(|&(k, t)| {
                        let kn = self.key_name(k);
                        if path_param_names.contains(&kn) {
                            None
                        } else {
                            Some((kn, self.type_name(t)))
                        }
                    })
                    .collect();
                if body_only.is_empty() {
                    None
                } else {
                    Some(body_only)
                }
            }
            _ => return false,
        };

        let method_kw = match fid {
            49 => "get",
            50 => "post",
            51 => "put",
            52 => "del",
            57 => "patch",
            _ => unreachable!(),
        };
        let req_name = self.fresh_local("req");
        self.push_indent(depth);
        self.out
            .push_str(&format!("{method_kw} {}", quote_string(&path)));
        if let Some(fields) = body_fields {
            self.out.push_str(" {");
            for (i, (k, t)) in fields.iter().enumerate() {
                if i > 0 {
                    self.out.push(' ');
                }
                self.out.push_str(&format!("{k}: {t}"));
            }
            self.out.push('}');
        }
        self.out.push_str(&format!(" {req_name}\n"));
        self.locals.push(req_name);
        self.emit_block(body, depth + 1);
        self.locals.pop();
        true
    }

    fn format_pattern(&self, pat: &Node) -> String {
        match pat {
            Node::Wildcard => "_".to_string(),
            Node::None => "none".to_string(),
            Node::Bool(true) => "true".to_string(),
            Node::Bool(false) => "false".to_string(),
            Node::Int(i) => i.to_string(),
            Node::Float(f) => format_float_lit(*f),
            Node::Str(sid) => quote_string(&self.str_val(*sid)),
            Node::TypeRef(tid) => self.type_name(*tid),
            _ => "_".to_string(),
        }
    }

    // =========================================================================
    // Expression Formatting with Exact Precedence
    // =========================================================================

    fn format_expr(&mut self, node: &Node, parent_prec: u8) -> String {
        let (prec, text) = self.format_expr_inner(node);
        if prec < parent_prec {
            format!("({text})")
        } else {
            text
        }
    }

    fn format_expr_inner(&mut self, node: &Node) -> (u8, String) {
        match node {
            Node::None => (PREC_ATOM, "none".to_string()),
            Node::Bool(true) => (PREC_ATOM, "true".to_string()),
            Node::Bool(false) => (PREC_ATOM, "false".to_string()),
            Node::Int(i) => {
                if *i < 0 {
                    (PREC_UNARY, i.to_string())
                } else {
                    (PREC_ATOM, i.to_string())
                }
            }
            Node::Float(f) => {
                let s = format_float_lit(*f);
                if *f < 0.0 || f.is_sign_negative() {
                    (PREC_UNARY, s)
                } else {
                    (PREC_ATOM, s)
                }
            }
            Node::Param(i) => (PREC_ATOM, self.param_name(*i)),
            Node::Local(d) => (PREC_ATOM, self.local_name(*d)),
            Node::FnRef(id) => (PREC_ATOM, self.fn_name(*id)),
            Node::Str(sid) => (PREC_ATOM, quote_string(&self.str_val(*sid))),
            Node::TypeRef(tid) => (PREC_ATOM, self.type_name(*tid)),
            Node::Wildcard => (PREC_ATOM, "_".to_string()),

            Node::StrCat(parts) => {
                let mut out = String::from("\"");
                for p in parts {
                    match p {
                        Node::Str(sid) => out.push_str(&escape_interp_string(&self.str_val(*sid))),
                        Node::Local(d) => {
                            let name = self.local_name(*d);
                            out.push_str(&format!("${{{name}}}"));
                        }
                        Node::Param(i) => {
                            let name = self.param_name(*i);
                            out.push_str(&format!("${{{name}}}"));
                        }
                        other => {
                            let es = self.format_expr(other, 0);
                            out.push_str(&format!("${{{es}}}"));
                        }
                    }
                }
                out.push('"');
                (PREC_ATOM, out)
            }

            Node::List(items) => {
                let parts: Vec<String> = items.iter().map(|it| self.format_expr(it, 0)).collect();
                (PREC_ATOM, format!("[{}]", parts.join(", ")))
            }

            Node::Rec(fields) => {
                let mut parts = Vec::with_capacity(fields.len());
                for (k, v) in fields {
                    let kname = self.key_name(*k);
                    let vs = self.format_expr(v, 0);
                    // Re-sugar shorthand `{name}` when value is an identifier with identical name
                    if matches!(v, Node::Local(_) | Node::Param(_)) && vs == kname {
                        parts.push(kname);
                    } else {
                        parts.push(format!("{kname}: {vs}"));
                    }
                }
                (PREC_ATOM, format!("{{{}}}", parts.join(", ")))
            }

            Node::Dict(entries) => {
                let parts: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "{}: {}",
                            self.format_expr(k, 0),
                            self.format_expr(v, 0)
                        )
                    })
                    .collect();
                (PREC_ATOM, format!("dict{{{}}}", parts.join(", ")))
            }

            Node::GetK(obj, key) => {
                let os = self.format_expr(obj, PREC_POSTFIX);
                let kname = self.key_name(*key);
                (PREC_POSTFIX, format!("{os}.{kname}"))
            }

            Node::OptGet(obj, key) => {
                let os = self.format_expr(obj, PREC_POSTFIX);
                let kname = self.key_name(*key);
                (PREC_POSTFIX, format!("{os}?.{kname}"))
            }

            Node::GetI(col, idx) => {
                let cs = self.format_expr(col, PREC_POSTFIX);
                let is = self.format_expr(idx, 0);
                (PREC_POSTFIX, format!("{cs}[{is}]"))
            }

            Node::Slice(col, start, end) => {
                let cs = self.format_expr(col, PREC_POSTFIX);
                let ss = self.format_expr(start, PREC_RANGE + 1);
                let es = self.format_expr(end, PREC_RANGE + 1);
                (PREC_POSTFIX, format!("{cs}[{ss}..{es}]"))
            }

            Node::Push(list, val) => {
                let ls = self.format_expr(list, PREC_POSTFIX);
                let vs = self.format_expr(val, 0);
                (PREC_POSTFIX, format!("{ls}.push({vs})"))
            }

            Node::Unary(op, operand) => match op {
                Opcode::Not => {
                    let s = self.format_expr(operand, PREC_NOT);
                    (PREC_NOT, format!("not {s}"))
                }
                Opcode::Bnot => {
                    let s = self.format_expr(operand, PREC_UNARY);
                    (PREC_UNARY, format!("bnot {s}"))
                }
                Opcode::Len => {
                    let s = self.format_expr(operand, PREC_POSTFIX);
                    (PREC_UNARY, format!("len {s}"))
                }
                Opcode::Neg => {
                    // Prevent `-5` folding when bytecode explicitly has `<NEG> 5`
                    let s = self.format_expr(operand, PREC_POSTFIX);
                    match operand.as_ref() {
                        Node::Int(_) | Node::Float(_) => (PREC_UNARY, format!("-({s})")),
                        _ => (PREC_UNARY, format!("-{s}")),
                    }
                }
                _ => unreachable!(),
            },

            Node::Binary(op, lhs, rhs) => {
                let (prec, sym, right_assoc) = binary_meta(*op);
                let ls = self.format_expr(lhs, if right_assoc { prec + 1 } else { prec });
                let rs = self.format_expr(rhs, if right_assoc { prec } else { prec + 1 });
                if *op == Opcode::Range {
                    (prec, format!("{ls}..{rs}"))
                } else {
                    (prec, format!("{ls} {sym} {rs}"))
                }
            }

            Node::Call { target, args } => {
                // Re-sugar 0-arg calls to `__const$NAME` back into bare `NAME`
                if args.is_empty()
                    && let Node::FnRef(fid) = target.as_ref()
                    && let Some(fname) = self.tables.fn_name(*fid)
                    && let Some(const_name) = fname.strip_prefix(crate::compiler::CONST_FN_PREFIX)
                {
                    return (PREC_ATOM, const_name.to_string());
                }
                // Re-sugar `pop(xs)` -> `xs.pop()` (lossless with compiler.rs #100 sugar)
                if matches!(target.as_ref(), Node::FnRef(100))
                    && args.len() == 1
                    && is_simple_inline_expr(&args[0])
                {
                    let os = self.format_expr(&args[0], PREC_POSTFIX);
                    return (PREC_POSTFIX, format!("{os}.pop()"));
                }
                // Re-sugar idiomatic pipes `xs | find it.id == id` for collection/string intrinsics
                if let Some(piped) = self.try_format_pipe(target, args) {
                    return (PREC_PIPE, piped);
                }
                let ts = self.format_expr(target, PREC_POSTFIX);
                let arg_strs: Vec<String> = args.iter().map(|a| self.format_expr(a, 0)).collect();
                // If the last argument is a multi-line closure (e.g. `http.use fn req next ->\n  ...`
                // or `task.timeout 500 fn ->\n  ...`), parenthesizing the call would suppress
                // significant newlines inside `(...)`. Emit space-call syntax instead.
                if let Some(last_node) = args.last()
                    && matches!(last_node, Node::Fn { .. })
                    && arg_strs.last().is_some_and(|s| s.contains('\n'))
                    && arg_strs[..arg_strs.len() - 1].iter().all(|s| !s.contains('\n'))
                {
                    let mut parts = Vec::with_capacity(args.len() + 1);
                    parts.push(ts);
                    for a in &args[..args.len() - 1] {
                        parts.push(self.format_expr(a, PREC_POSTFIX));
                    }
                    parts.push(arg_strs.into_iter().last().unwrap());
                    return (PREC_CLOSURE, parts.join(" "));
                }
                (PREC_POSTFIX, format!("{ts}({})", arg_strs.join(", ")))
            }

            Node::Fn { arity, body } => {
                let mut param_names = Vec::with_capacity(*arity as usize);
                for _ in 0..*arity {
                    let pname = self.fresh_local("a");
                    self.locals.push(pname.clone());
                    param_names.push(pname);
                }
                let header = if param_names.is_empty() {
                    "fn ->".to_string()
                } else {
                    format!("fn {} ->", param_names.join(" "))
                };
                let text = if is_simple_inline_expr(body) {
                    let bs = self.format_expr(body, 0);
                    format!("{header} {bs}")
                } else {
                    // Multi-statement closure inside expression: wrap safely
                    let mut sub = self.spawn_inline();
                    sub.emit_block(body, 1);
                    self.local_counter = sub.local_counter;
                    let indented = sub.out.trim_end();
                    format!("{header}\n{indented}")
                };
                for _ in 0..*arity {
                    self.locals.pop();
                }
                (PREC_CLOSURE, text)
            }

            Node::If {
                cond,
                then_br,
                else_br,
            } => {
                // Inline if-expression: wrap `cond` in `(...)` so `if (c) t else e` is always unambiguous
                let cs = self.format_expr(cond, 0);
                let ts = self.format_expr(then_br, 0);
                let es = self.format_expr(else_br, 0);
                (PREC_ATOM, format!("(if ({cs}) ({ts}) else ({es}))"))
            }

            Node::Try { body, handler } => {
                let mut sub = self.spawn_inline();
                sub.emit_stmt_node(
                    &Node::Try {
                        body: body.clone(),
                        handler: handler.clone(),
                    },
                    0,
                );
                self.local_counter = sub.local_counter;
                (PREC_CLOSURE, sub.out.trim_end().to_string())
            }

            Node::Match { val, arms } => {
                let mut sub = self.spawn_inline();
                sub.emit_stmt_node(
                    &Node::Match {
                        val: val.clone(),
                        arms: arms.clone(),
                    },
                    0,
                );
                self.local_counter = sub.local_counter;
                (PREC_CLOSURE, sub.out.trim_end().to_string())
            }

            // Statement-only nodes appearing inside an expression position (e.g., from random-walk ASTs):
            // wrap in an immediately-invoked zero-arg closure `(fn -> ...)()` so output stays valid DSL.
            Node::Let { .. }
            | Node::Box { .. }
            | Node::Seq(_)
            | Node::Set { .. }
            | Node::SetK { .. }
            | Node::SetI { .. }
            | Node::For { .. }
            | Node::While { .. }
            | Node::Break
            | Node::Cont
            | Node::Ret(_)
            | Node::Throw(_)
            | Node::Defer(_)
            | Node::Say(_)
            | Node::Out(_) => {
                let mut sub = self.spawn_inline();
                sub.emit_block(node, 1);
                self.local_counter = sub.local_counter;
                let body = sub.out.trim_end();
                (PREC_POSTFIX, format!("(fn ->\n{body}\n)()"))
            }

            Node::Use(_) | Node::ExportFn(_) | Node::ExportType(_) | Node::TypeDecl { .. } | Node::Def { .. } => {
                (PREC_ATOM, "none".to_string())
            }
        }
    }

    fn try_format_pipe(&mut self, target: &Node, args: &[Node]) -> Option<String> {
        let Node::FnRef(fid) = target else {
            return None;
        };
        // Pipe-friendly stdlib intrinsics (#16..=#31 collections, #32..=#41 strings, #96..=#99 utils)
        if !matches!(fid, 16..=31 | 32..=41 | 96..=99) || args.is_empty() {
            return None;
        }
        // Only re-sugar as pipe if args[0] is simple/pipeable and extra args are single-line
        if !is_simple_inline_expr(&args[0]) {
            return None;
        }
        let fname = self.fn_name(*fid);
        let lhs = self.format_expr(&args[0], PREC_PIPE);
        if args.len() == 1 {
            return Some(format!("{lhs} | {fname}"));
        }

        let mut arg_parts = Vec::with_capacity(args.len() - 1);
        for arg in &args[1..] {
            if let Node::Fn { arity: 1, body } = arg
                && is_simple_inline_expr(body)
                && node_uses_local_zero(body, 0)
                && !self.locals.iter().any(|n| n == "it")
            {
                // Re-sugar `<FN> <ARITY:1> body(@0)` back into implicit `it` expression!
                self.locals.push("it".to_string());
                let body_s = self.format_expr(body, PREC_COALESCE);
                self.locals.pop();
                // Parenthesize if there are multiple pipe args or if body contains a nested pipe
                if args.len() > 2 || body_s.contains(" | ") {
                    arg_parts.push(format!("({body_s})"));
                } else {
                    arg_parts.push(body_s);
                }
            } else if is_simple_inline_expr(arg) {
                let s = self.format_expr(arg, PREC_COALESCE);
                if args.len() > 2 && s.contains(' ') {
                    arg_parts.push(format!("({s})"));
                } else {
                    arg_parts.push(s);
                }
            } else {
                return None;
            }
        }
        Some(format!("{lhs} | {fname} {}", arg_parts.join(" ")))
    }
}

// =============================================================================
// Precedence & Pattern-Matching Helpers
// =============================================================================

const PREC_CLOSURE: u8 = 1;
const PREC_PIPE: u8 = 2;
const PREC_COALESCE: u8 = 3;
const PREC_OR: u8 = 4;
const PREC_AND: u8 = 5;
const PREC_NOT: u8 = 6;
const PREC_CMP: u8 = 7;
const PREC_BOR: u8 = 8;
const PREC_BXOR: u8 = 9;
const PREC_BAND: u8 = 10;
const PREC_SHIFT: u8 = 11;
const PREC_RANGE: u8 = 12;
const PREC_ADD: u8 = 13;
const PREC_MUL: u8 = 14;
const PREC_UNARY: u8 = 15;
const PREC_POW: u8 = 16;
const PREC_POSTFIX: u8 = 17;
const PREC_ATOM: u8 = 18;

fn binary_meta(op: Opcode) -> (u8, &'static str, bool) {
    match op {
        Opcode::Coalesce => (PREC_COALESCE, "??", false),
        Opcode::Or => (PREC_OR, "or", false),
        Opcode::And => (PREC_AND, "and", false),
        Opcode::Eq => (PREC_CMP, "==", false),
        Opcode::Neq => (PREC_CMP, "!=", false),
        Opcode::Lt => (PREC_CMP, "<", false),
        Opcode::Lte => (PREC_CMP, "<=", false),
        Opcode::Gt => (PREC_CMP, ">", false),
        Opcode::Gte => (PREC_CMP, ">=", false),
        Opcode::Has => (PREC_CMP, "in", false),
        Opcode::Bor => (PREC_BOR, "bor", false),
        Opcode::Bxor => (PREC_BXOR, "bxor", false),
        Opcode::Band => (PREC_BAND, "band", false),
        Opcode::Shl => (PREC_SHIFT, "shl", false),
        Opcode::Shr => (PREC_SHIFT, "shr", false),
        Opcode::Range => (PREC_RANGE, "..", false),
        Opcode::Add => (PREC_ADD, "+", false),
        Opcode::Sub => (PREC_ADD, "-", false),
        Opcode::Mul => (PREC_MUL, "*", false),
        Opcode::Div => (PREC_MUL, "/", false),
        Opcode::Idiv => (PREC_MUL, "//", false),
        Opcode::Mod => (PREC_MUL, "%", false),
        Opcode::Pow => (PREC_POW, "**", true),
        _ => unreachable!(),
    }
}

fn compound_symbol(op: Opcode) -> Option<&'static str> {
    match op {
        Opcode::Add => Some("+"),
        Opcode::Sub => Some("-"),
        Opcode::Mul => Some("*"),
        Opcode::Div => Some("/"),
        Opcode::Idiv => Some("//"),
        Opcode::Mod => Some("%"),
        _ => None,
    }
}

fn match_compound_local(local: u8, val: &Node) -> Option<(&'static str, &Node)> {
    if let Node::Binary(op, lhs, rhs) = val
        && let Some(sym) = compound_symbol(*op)
        && matches!(lhs.as_ref(), Node::Local(d) if *d == local)
    {
        return Some((sym, rhs));
    }
    None
}

fn match_compound_field<'a>(obj: &Node, key: u16, val: &'a Node) -> Option<(&'static str, &'a Node)> {
    if let Node::Binary(op, lhs, rhs) = val
        && let Some(sym) = compound_symbol(*op)
        && let Node::GetK(lobj, lkey) = lhs.as_ref()
        && *lkey == key
        && lobj.as_ref() == obj
    {
        return Some((sym, rhs));
    }
    None
}

fn match_compound_index<'a>(
    col: &Node,
    idx: &Node,
    val: &'a Node,
) -> Option<(&'static str, &'a Node)> {
    if let Node::Binary(op, lhs, rhs) = val
        && let Some(sym) = compound_symbol(*op)
        && let Node::GetI(lcol, lidx) = lhs.as_ref()
        && lcol.as_ref() == col
        && lidx.as_ref() == idx
    {
        return Some((sym, rhs));
    }
    None
}

fn is_simple_inline_expr(node: &Node) -> bool {
    match node {
        Node::Param(_)
        | Node::Local(_)
        | Node::Int(_)
        | Node::Float(_)
        | Node::FnRef(_)
        | Node::Str(_)
        | Node::TypeRef(_)
        | Node::Wildcard
        | Node::None
        | Node::Bool(_) => true,
        Node::Unary(_, a) | Node::GetK(a, _) | Node::OptGet(a, _) => is_simple_inline_expr(a),
        Node::Binary(_, a, b) | Node::GetI(a, b) | Node::Push(a, b) => {
            is_simple_inline_expr(a) && is_simple_inline_expr(b)
        }
        Node::Slice(a, b, c) => {
            is_simple_inline_expr(a) && is_simple_inline_expr(b) && is_simple_inline_expr(c)
        }
        Node::StrCat(xs) | Node::List(xs) => xs.iter().all(is_simple_inline_expr),
        Node::Rec(pairs) => pairs.iter().all(|(_, v)| is_simple_inline_expr(v)),
        Node::Dict(pairs) => pairs
            .iter()
            .all(|(k, v)| is_simple_inline_expr(k) && is_simple_inline_expr(v)),
        Node::Call { target, args } => {
            is_simple_inline_expr(target) && args.iter().all(is_simple_inline_expr)
        }
        Node::Fn { body, .. } => is_simple_inline_expr(body),
        Node::If {
            cond,
            then_br,
            else_br,
        } => {
            is_simple_inline_expr(cond)
                && is_simple_inline_expr(then_br)
                && is_simple_inline_expr(else_br)
        }
        _ => false,
    }
}

fn is_simple_inline_stmt(node: &Node) -> bool {
    match node {
        Node::Set { val, .. } => is_simple_inline_expr(val),
        Node::SetK { obj, val, .. } => is_simple_inline_expr(obj) && is_simple_inline_expr(val),
        Node::SetI { col, idx, val } => {
            is_simple_inline_expr(col) && is_simple_inline_expr(idx) && is_simple_inline_expr(val)
        }
        Node::Say(e) | Node::Out(e) | Node::Ret(e) | Node::Throw(e) => is_simple_inline_expr(e),
        other => is_simple_inline_expr(other),
    }
}

fn node_uses_local_zero(node: &Node, depth: u8) -> bool {
    match node {
        Node::Local(d) => *d == depth,
        Node::Unary(_, a)
        | Node::GetK(a, _)
        | Node::OptGet(a, _)
        | Node::Ret(a)
        | Node::Throw(a)
        | Node::Defer(a)
        | Node::Say(a)
        | Node::Out(a) => node_uses_local_zero(a, depth),
        Node::Binary(_, a, b)
        | Node::GetI(a, b)
        | Node::Push(a, b)
        | Node::While { cond: a, body: b } => {
            node_uses_local_zero(a, depth) || node_uses_local_zero(b, depth)
        }
        Node::Slice(a, b, c)
        | Node::If {
            cond: a,
            then_br: b,
            else_br: c,
        }
        | Node::SetI {
            col: a,
            idx: b,
            val: c,
        } => {
            node_uses_local_zero(a, depth)
                || node_uses_local_zero(b, depth)
                || node_uses_local_zero(c, depth)
        }
        Node::Set { local, val } => *local == depth || node_uses_local_zero(val, depth),
        Node::SetK { obj, val, .. } => {
            node_uses_local_zero(obj, depth) || node_uses_local_zero(val, depth)
        }
        Node::Let { val, body } | Node::Box { val, body } | Node::For { iter: val, body } => {
            node_uses_local_zero(val, depth) || node_uses_local_zero(body, depth.saturating_add(1))
        }
        Node::Try { body, handler } => {
            node_uses_local_zero(body, depth)
                || node_uses_local_zero(handler, depth.saturating_add(1))
        }
        Node::Fn { arity, body } => node_uses_local_zero(body, depth.saturating_add(*arity)),
        Node::Seq(xs) | Node::List(xs) | Node::StrCat(xs) => {
            xs.iter().any(|x| node_uses_local_zero(x, depth))
        }
        Node::Call { target, args } => {
            node_uses_local_zero(target, depth)
                || args.iter().any(|a| node_uses_local_zero(a, depth))
        }
        Node::Rec(pairs) => pairs.iter().any(|(_, v)| node_uses_local_zero(v, depth)),
        Node::Dict(pairs) => pairs
            .iter()
            .any(|(k, v)| node_uses_local_zero(k, depth) || node_uses_local_zero(v, depth)),
        Node::Match { val, arms } => {
            node_uses_local_zero(val, depth)
                || arms.iter().any(|(_, b)| node_uses_local_zero(b, depth))
        }
        _ => false,
    }
}

fn can_use_raw_say(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with([' ', '\t'])
        && !s.contains('\n')
        && !s.contains('\r')
        && !s.contains('\\')
}

fn escape_say_literal(s: &str) -> String {
    s.replace('$', "\\$")
}

fn quote_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    out.push_str(&escape_interp_string(s));
    out.push('"');
    out
}

fn escape_interp_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '$' => out.push_str("\\$"),
            c => out.push(c),
        }
    }
    out
}

fn format_float_lit(f: f64) -> String {
    let s = format!("{f}");
    if !s.contains('.') && !s.contains('e') && !s.contains('E') {
        format!("{s}.0")
    } else {
        s
    }
}

fn indent_multiline(s: &str, depth: usize) -> String {
    if !s.contains('\n') || depth == 0 {
        return s.to_string();
    }
    let pad = "  ".repeat(depth);
    let mut lines = s.split('\n');
    let mut out = String::from(lines.next().unwrap_or(""));
    for line in lines {
        out.push('\n');
        if !line.is_empty() {
            out.push_str(&pad);
            out.push_str(line);
        }
    }
    out
}
