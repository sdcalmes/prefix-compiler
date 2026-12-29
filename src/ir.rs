use std::collections::HashMap;
use std::fmt;

use crate::intrinsics::{FIRST_USER_FN_ID, FIRST_USER_TYPE_ID, builtin_type_name, intrinsic_name};
use crate::opcode::Opcode;

/// Source span attached to AST nodes and optional debug source map entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    pub offset: usize,
    pub len: usize,
    pub line: usize,
    pub col: usize,
}

/// Numeric chunking meta flags used immediately after `<NUM>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NumFlag {
    /// Positive i64 >= 1000: `<NUM> <I+> <ARITY:k> c0..c_{k-1}` (base-1000, MSB first).
    IntPos = 0,
    /// Negative i64 < 0: `<NUM> <I-> <ARITY:k> c0..c_{k-1}` (magnitude in base-1000).
    IntNeg = 1,
    /// Non-negative f64: `<NUM> <F+> <ARITY:k> c0..c_{k-1} (<E+>|<E->) I:exp`.
    FloatPos = 2,
    /// Negative f64: `<NUM> <F-> <ARITY:k> c0..c_{k-1} (<E+>|<E->) I:exp`.
    FloatNeg = 3,
    /// Positive base-10 exponent marker for floats.
    ExpPos = 4,
    /// Negative base-10 exponent marker for floats.
    ExpNeg = 5,
}

impl NumFlag {
    pub fn as_str(self) -> &'static str {
        match self {
            NumFlag::IntPos => "<I+>",
            NumFlag::IntNeg => "<I->",
            NumFlag::FloatPos => "<F+>",
            NumFlag::FloatNeg => "<F->",
            NumFlag::ExpPos => "<E+>",
            NumFlag::ExpNeg => "<E->",
        }
    }

    pub fn from_mnemonic(s: &str) -> Option<Self> {
        match s {
            "<I+>" => Some(NumFlag::IntPos),
            "<I->" => Some(NumFlag::IntNeg),
            "<F+>" => Some(NumFlag::FloatPos),
            "<F->" => Some(NumFlag::FloatNeg),
            "<E+>" => Some(NumFlag::ExpPos),
            "<E->" => Some(NumFlag::ExpNeg),
            _ => None,
        }
    }
}

/// Flat prefix AST bytecode token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Token {
    /// Core opcode (0x00..=0x3F).
    Op(Opcode),
    /// Parameter slot of enclosing `<DEF>` (`%0..=%31`).
    Param(u8),
    /// De Bruijn local index (`@0..=@31`).
    Local(u8),
    /// Explicit arity for variadic instructions (`<ARITY:0>..=<ARITY:31>`).
    Arity(u8),
    /// Small integer literal or base-1000 digit chunk (`0..=999`).
    SmallInt(u16),
    /// Function or stdlib intrinsic ID (`#0..=#127` std, `#128+` user).
    Fn(u16),
    /// Interned UTF-8 string literal ID (`S:0..=S:1023`).
    Str(u16),
    /// Interned record field key ID (`K:0..=K:511`).
    Key(u16),
    /// Type or schema ID (`T:0..=T:255`).
    Type(u16),
    /// Wildcard pattern `_` in `<MATCH>`.
    Wildcard,
    /// Numeric encoding meta flag (`<I+>`, `<I->`, `<F+>`, `<F->`, `<E+>`, `<E->`).
    NumFlag(NumFlag),
    /// Table-overflow escape marker `<EXT>`.
    Ext(u16),
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Token::Op(op) => write!(f, "{}", op.mnemonic()),
            Token::Param(i) => write!(f, "%{i}"),
            Token::Local(d) => write!(f, "@{d}"),
            Token::Arity(n) => write!(f, "<ARITY:{n}>"),
            Token::SmallInt(v) => write!(f, "{v}"),
            Token::Fn(id) => write!(f, "#{id}"),
            Token::Str(id) => write!(f, "S:{id}"),
            Token::Key(id) => write!(f, "K:{id}"),
            Token::Type(id) => write!(f, "T:{id}"),
            Token::Wildcard => write!(f, "_"),
            Token::NumFlag(flag) => write!(f, "{}", flag.as_str()),
            Token::Ext(0) => write!(f, "<EXT>"),
            Token::Ext(v) => write!(f, "<EXT:{v}>"),
        }
    }
}

/// Encode a function ID (`#0..=#1151` direct single token; `#1152+` 4-token `<EXT>` escape).
pub fn encode_fn_id(id: u16) -> Vec<Token> {
    use crate::vocab::{EXT_CLASS_FN, MAX_USER_FNS};
    if id < FIRST_USER_FN_ID + MAX_USER_FNS {
        vec![Token::Fn(id)]
    } else {
        vec![
            Token::Ext(0),
            Token::SmallInt(EXT_CLASS_FN),
            Token::SmallInt(id / 1000),
            Token::SmallInt(id % 1000),
        ]
    }
}

/// Encode a string ID (`S:0..=S:1023` direct single token; `S:1024+` 4-token `<EXT>` escape).
pub fn encode_str_id(id: u16) -> Vec<Token> {
    use crate::vocab::{EXT_CLASS_STR, MAX_STRS};
    if id < MAX_STRS {
        vec![Token::Str(id)]
    } else {
        vec![
            Token::Ext(0),
            Token::SmallInt(EXT_CLASS_STR),
            Token::SmallInt(id / 1000),
            Token::SmallInt(id % 1000),
        ]
    }
}

/// Encode a field key ID (`K:0..=K:511` direct single token; `K:512+` 4-token `<EXT>` escape).
pub fn encode_key_id(id: u16) -> Vec<Token> {
    use crate::vocab::{EXT_CLASS_KEY, MAX_KEYS};
    if id < MAX_KEYS {
        vec![Token::Key(id)]
    } else {
        vec![
            Token::Ext(0),
            Token::SmallInt(EXT_CLASS_KEY),
            Token::SmallInt(id / 1000),
            Token::SmallInt(id % 1000),
        ]
    }
}

/// Encode a type/schema ID (`T:0..=T:255` direct single token; `T:256+` 4-token `<EXT>` escape).
pub fn encode_type_id(id: u16) -> Vec<Token> {
    use crate::vocab::{EXT_CLASS_TYPE, MAX_TYPES};
    if id < MAX_TYPES {
        vec![Token::Type(id)]
    } else {
        vec![
            Token::Ext(0),
            Token::SmallInt(EXT_CLASS_TYPE),
            Token::SmallInt(id / 1000),
            Token::SmallInt(id % 1000),
        ]
    }
}

/// Encode a De Bruijn local index (`@0..=@31` direct single token; `@32..=@254` 4-token `<EXT>` escape).
pub fn encode_local_id(d: u8) -> Vec<Token> {
    use crate::vocab::{EXT_CLASS_LOCAL, MAX_LOCALS};
    if d < MAX_LOCALS {
        vec![Token::Local(d)]
    } else {
        vec![
            Token::Ext(0),
            Token::SmallInt(EXT_CLASS_LOCAL),
            Token::SmallInt(0),
            Token::SmallInt(d as u16),
        ]
    }
}

/// Decode a 3-token `<EXT>` payload starting *immediately after* `Token::Ext(_)`.
/// Format: `<EXT> <class:0..=4> <hi:0..=65> <lo:0..=999>`.
/// Returns `(resolved_token, 3)`.
pub fn decode_ext_payload(tokens: &[Token]) -> Result<(Token, usize), String> {
    use crate::vocab::{
        EXT_CLASS_FN, EXT_CLASS_KEY, EXT_CLASS_LOCAL, EXT_CLASS_STR, EXT_CLASS_TYPE,
        MAX_EXT_LOCALS, MAX_KEYS, MAX_LOCALS, MAX_STRS, MAX_TYPES, MAX_USER_FNS,
    };
    if tokens.len() < 3 {
        return Err("truncated <EXT> payload (expected class, hi, lo)".to_string());
    }
    let class = match tokens[0] {
        Token::SmallInt(c) => c,
        other => return Err(format!("expected SmallInt class after <EXT>, got {other:?}")),
    };
    let hi = match tokens[1] {
        Token::SmallInt(h) if h <= 65 => h as u32,
        other => return Err(format!("expected SmallInt hi (0..=65) in <EXT>, got {other:?}")),
    };
    let lo = match tokens[2] {
        Token::SmallInt(l) if l <= 999 => l as u32,
        other => return Err(format!("expected SmallInt lo (0..=999) in <EXT>, got {other:?}")),
    };
    let raw = hi * 1000 + lo;
    let id = u16::try_from(raw).map_err(|_| format!("<EXT> table ID overflow: {raw}"))?;
    let resolved = match class {
        EXT_CLASS_FN => {
            if id < FIRST_USER_FN_ID + MAX_USER_FNS {
                return Err(format!("<EXT> Fn ID #{id} is within direct range"));
            }
            Token::Fn(id)
        }
        EXT_CLASS_STR => {
            if id < MAX_STRS {
                return Err(format!("<EXT> Str ID S:{id} is within direct range"));
            }
            Token::Str(id)
        }
        EXT_CLASS_KEY => {
            if id < MAX_KEYS {
                return Err(format!("<EXT> Key ID K:{id} is within direct range"));
            }
            Token::Key(id)
        }
        EXT_CLASS_TYPE => {
            if id < MAX_TYPES {
                return Err(format!("<EXT> Type ID T:{id} is within direct range"));
            }
            Token::Type(id)
        }
        EXT_CLASS_LOCAL => {
            if id < MAX_LOCALS as u16 || id > MAX_EXT_LOCALS as u16 {
                return Err(format!("<EXT> Local index @{id} is out of overflow range"));
            }
            Token::Local(id as u8)
        }
        _ => return Err(format!("invalid <EXT> table class {class}")),
    };
    Ok((resolved, 3))
}

/// Read the next token at `*pos`, transparently resolving any 4-token `<EXT>` sequence
/// into its logical `Token::Fn` / `Token::Str` / `Token::Key` / `Token::Type`.
pub fn read_resolved_token(tokens: &[Token], pos: &mut usize) -> Result<Token, String> {
    let tok = *tokens
        .get(*pos)
        .ok_or_else(|| "unexpected EOF in prefix token stream".to_string())?;
    *pos += 1;
    if matches!(tok, Token::Ext(_)) {
        let (resolved, consumed) = decode_ext_payload(&tokens[*pos..])?;
        *pos += consumed;
        Ok(resolved)
    } else {
        Ok(tok)
    }
}

/// Peek the next token at `pos`, resolving `<EXT>` if present.
/// Returns `(resolved_token, token_count_consumed)` (`1` for direct, `4` for `<EXT>`).
pub fn peek_resolved_token(tokens: &[Token], pos: usize) -> Option<(Token, usize)> {
    let tok = *tokens.get(pos)?;
    if matches!(tok, Token::Ext(_)) {
        let (resolved, consumed) = decode_ext_payload(&tokens[pos + 1..]).ok()?;
        Some((resolved, 1 + consumed))
    } else {
        Some((tok, 1))
    }
}

/// Decoded numeric literal from `<NUM>` or `SmallInt`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NumValue {
    Int(i64),
    Float(f64),
}

/// Encode an `i64` into either a single `SmallInt` (0..=999) or `<NUM>` base-1000 chunks.
pub fn encode_int(val: i64) -> Vec<Token> {
    if (0..=999).contains(&val) {
        return vec![Token::SmallInt(val as u16)];
    }
    let (flag, mag) = if val < 0 {
        (NumFlag::IntNeg, val.unsigned_abs())
    } else {
        (NumFlag::IntPos, val as u64)
    };
    let chunks = u64_to_base1000(mag);
    let mut out = Vec::with_capacity(3 + chunks.len());
    out.push(Token::Op(Opcode::Num));
    out.push(Token::NumFlag(flag));
    out.push(Token::Arity(chunks.len() as u8));
    for c in chunks {
        out.push(Token::SmallInt(c));
    }
    out
}

/// Encode an `f64` into `<NUM>` + base-1000 mantissa chunks + base-10 exponent.
pub fn encode_float(val: f64) -> Vec<Token> {
    let flag = if val.is_sign_negative() {
        NumFlag::FloatNeg
    } else {
        NumFlag::FloatPos
    };
    let abs = val.abs();
    if abs == 0.0 || !abs.is_finite() {
        return vec![
            Token::Op(Opcode::Num),
            Token::NumFlag(flag),
            Token::Arity(1),
            Token::SmallInt(0),
            Token::NumFlag(NumFlag::ExpPos),
            Token::SmallInt(0),
        ];
    }

    // Use Rust's shortest round-trip scientific representation (e.g. "8.5e-1" -> mantissa=85, exp=-2).
    let sci = format!("{abs:e}");
    let (mant_str, exp_str) = sci.split_once('e').expect("scientific format contains 'e'");
    let mut exp: i32 = exp_str.parse().unwrap_or(0);
    let digits = if let Some((whole, frac)) = mant_str.split_once('.') {
        exp -= frac.len() as i32;
        format!("{whole}{frac}")
    } else {
        mant_str.to_string()
    };
    let mantissa: u64 = digits.parse().unwrap_or(0);
    let chunks = u64_to_base1000(mantissa);
    let (exp_flag, exp_abs) = if exp < 0 {
        (NumFlag::ExpNeg, (-exp) as u16)
    } else {
        (NumFlag::ExpPos, exp as u16)
    };

    let mut out = Vec::with_capacity(5 + chunks.len());
    out.push(Token::Op(Opcode::Num));
    out.push(Token::NumFlag(flag));
    out.push(Token::Arity(chunks.len() as u8));
    for c in chunks {
        out.push(Token::SmallInt(c));
    }
    out.push(Token::NumFlag(exp_flag));
    out.push(Token::SmallInt(exp_abs.min(999)));
    out
}

fn u64_to_base1000(mut n: u64) -> Vec<u16> {
    if n == 0 {
        return vec![0];
    }
    let mut chunks = Vec::new();
    while n > 0 {
        chunks.push((n % 1000) as u16);
        n /= 1000;
    }
    chunks.reverse();
    chunks
}

fn base1000_to_u64(chunks: &[u16]) -> Result<u64, String> {
    let mut acc: u64 = 0;
    for &c in chunks {
        if c >= 1000 {
            return Err(format!("invalid base-1000 digit: {c}"));
        }
        acc = acc
            .checked_mul(1000)
            .and_then(|v| v.checked_add(c as u64))
            .ok_or_else(|| "integer literal overflow".to_string())?;
    }
    Ok(acc)
}

/// Decode a `<NUM>` payload starting at the token *immediately after* `Token::Op(Opcode::Num)`.
/// Returns `(NumValue, consumed_token_count_after_num_opcode)`.
pub fn decode_num_payload(tokens: &[Token]) -> Result<(NumValue, usize), String> {
    let flag = match tokens.first() {
        Some(Token::NumFlag(f)) => *f,
        other => return Err(format!("expected NumFlag after <NUM>, got {other:?}")),
    };
    let count = match tokens.get(1) {
        Some(Token::Arity(n)) if *n >= 1 => *n as usize,
        other => return Err(format!("expected <ARITY:1+> after NumFlag, got {other:?}")),
    };
    if tokens.len() < 2 + count {
        return Err("truncated <NUM> payload".to_string());
    }
    let mut chunks = Vec::with_capacity(count);
    for i in 0..count {
        match tokens[2 + i] {
            Token::SmallInt(c) => chunks.push(c),
            other => return Err(format!("expected SmallInt chunk in <NUM>, got {other:?}")),
        }
    }
    let mag = base1000_to_u64(&chunks)?;

    match flag {
        NumFlag::IntPos => {
            let v = i64::try_from(mag).map_err(|_| "i64 positive overflow".to_string())?;
            Ok((NumValue::Int(v), 2 + count))
        }
        NumFlag::IntNeg => {
            let v = if mag == (i64::MAX as u64) + 1 {
                i64::MIN
            } else {
                -(i64::try_from(mag).map_err(|_| "i64 negative overflow".to_string())?)
            };
            Ok((NumValue::Int(v), 2 + count))
        }
        NumFlag::FloatPos | NumFlag::FloatNeg => {
            let exp_flag = match tokens.get(2 + count) {
                Some(Token::NumFlag(f @ (NumFlag::ExpPos | NumFlag::ExpNeg))) => *f,
                other => return Err(format!("expected ExpPos/ExpNeg in float, got {other:?}")),
            };
            let exp_abs = match tokens.get(3 + count) {
                Some(Token::SmallInt(e)) => *e as i32,
                other => return Err(format!("expected SmallInt exponent in float, got {other:?}")),
            };
            let exp = if exp_flag == NumFlag::ExpNeg {
                -exp_abs
            } else {
                exp_abs
            };
            let sign = if flag == NumFlag::FloatNeg { "-" } else { "" };
            let s = format!("{sign}{mag}e{exp}");
            let v: f64 = s
                .parse()
                .map_err(|e| format!("failed to parse decoded float `{s}`: {e}"))?;
            Ok((NumValue::Float(v), 4 + count))
        }
        NumFlag::ExpPos | NumFlag::ExpNeg => {
            Err("unexpected exponent flag at start of <NUM>".to_string())
        }
    }
}

/// Record / route schema definition stored in the `type` sidecar table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeSchema {
    pub name: String,
    /// `(key_id, type_id)` pairs.
    pub fields: Vec<(u16, u16)>,
}

/// The four sidecar tables accompanying a flat prefix AST token stream.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SidecarTables {
    /// User function / module symbol names; index `i` has ID `#(128 + i)`.
    pub fns: Vec<String>,
    /// Interned UTF-8 string literals; index `i` has ID `S:i`.
    pub strs: Vec<String>,
    /// Interned record field names; index `i` has ID `K:i`.
    pub keys: Vec<String>,
    /// User-defined record/route schemas; index `i` has ID `T:(16 + i)`.
    pub types: Vec<TypeSchema>,

    // Lookup caches (rebuilt on deserialize)
    fn_index: HashMap<String, u16>,
    str_index: HashMap<String, u16>,
    key_index: HashMap<String, u16>,
    type_index: HashMap<String, u16>,
}

impl SidecarTables {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern_fn(&mut self, name: &str) -> u16 {
        if let Some(&id) = self.fn_index.get(name) {
            return id;
        }
        let id = FIRST_USER_FN_ID + self.fns.len() as u16;
        self.fns.push(name.to_string());
        self.fn_index.insert(name.to_string(), id);
        id
    }

    pub fn lookup_user_fn(&self, name: &str) -> Option<u16> {
        self.fn_index.get(name).copied()
    }

    pub fn fn_name(&self, id: u16) -> Option<&str> {
        if id < FIRST_USER_FN_ID {
            intrinsic_name(id)
        } else {
            self.fns
                .get((id - FIRST_USER_FN_ID) as usize)
                .map(String::as_str)
        }
    }

    pub fn intern_str(&mut self, s: &str) -> u16 {
        if let Some(&id) = self.str_index.get(s) {
            return id;
        }
        let id = self.strs.len() as u16;
        self.strs.push(s.to_string());
        self.str_index.insert(s.to_string(), id);
        id
    }

    pub fn intern_key(&mut self, k: &str) -> u16 {
        if let Some(&id) = self.key_index.get(k) {
            return id;
        }
        let id = self.keys.len() as u16;
        self.keys.push(k.to_string());
        self.key_index.insert(k.to_string(), id);
        id
    }

    pub fn lookup_key(&self, k: &str) -> Option<u16> {
        self.key_index.get(k).copied()
    }

    pub fn intern_type_placeholder(&mut self, name: &str) -> u16 {
        if let Some(&id) = self.type_index.get(name) {
            return id;
        }
        let id = FIRST_USER_TYPE_ID + self.types.len() as u16;
        self.types.push(TypeSchema {
            name: name.to_string(),
            fields: Vec::new(),
        });
        self.type_index.insert(name.to_string(), id);
        id
    }

    pub fn set_type_fields(&mut self, type_id: u16, fields: Vec<(u16, u16)>) {
        if type_id >= FIRST_USER_TYPE_ID
            && let Some(schema) = self.types.get_mut((type_id - FIRST_USER_TYPE_ID) as usize)
        {
            schema.fields = fields;
        }
    }

    pub fn lookup_user_type(&self, name: &str) -> Option<u16> {
        self.type_index.get(name).copied()
    }

    pub fn type_name(&self, id: u16) -> Option<&str> {
        if id < FIRST_USER_TYPE_ID {
            builtin_type_name(id)
        } else {
            self.types
                .get((id - FIRST_USER_TYPE_ID) as usize)
                .map(|t| t.name.as_str())
        }
    }

    pub fn type_schema(&self, id: u16) -> Option<&TypeSchema> {
        if id < FIRST_USER_TYPE_ID {
            None
        } else {
            self.types.get((id - FIRST_USER_TYPE_ID) as usize)
        }
    }

    pub fn rebuild_indices(&mut self) {
        self.fn_index.clear();
        for (i, n) in self.fns.iter().enumerate() {
            self.fn_index.insert(n.clone(), FIRST_USER_FN_ID + i as u16);
        }
        self.str_index.clear();
        for (i, s) in self.strs.iter().enumerate() {
            self.str_index.insert(s.clone(), i as u16);
        }
        self.key_index.clear();
        for (i, k) in self.keys.iter().enumerate() {
            self.key_index.insert(k.clone(), i as u16);
        }
        self.type_index.clear();
        for (i, t) in self.types.iter().enumerate() {
            self.type_index
                .insert(t.name.clone(), FIRST_USER_TYPE_ID + i as u16);
        }
    }
}

/// External Rust crate dependency declared via `extern crate ...`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternCrate {
    /// Crate name (as used in `Cargo.toml` and Rust paths).
    pub name: String,
    /// Optional crates.io version requirement (e.g. `"1.0"`).
    pub version: Option<String>,
    /// Optional local filesystem path (resolved relative to source `.plang` file when building).
    pub path: Option<String>,
    /// Optional Cargo feature list.
    pub features: Vec<String>,
}

/// Typed marshaling descriptor for `extern fn` parameters and return values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExternType {
    Int,
    Flt,
    Bool,
    Str,
    Bytes,
    None,
    Any,
    ListInt,
    ListFlt,
    ListStr,
    ListAny,
    Rec,
    DictStr,
    DictInt,
    DictFlt,
}

impl ExternType {
    pub fn parse(spec: &str) -> Result<Self, String> {
        match spec.trim() {
            "int" => Ok(ExternType::Int),
            "flt" | "float" => Ok(ExternType::Flt),
            "bool" => Ok(ExternType::Bool),
            "str" => Ok(ExternType::Str),
            "bytes" => Ok(ExternType::Bytes),
            "none" => Ok(ExternType::None),
            "any" => Ok(ExternType::Any),
            "list<int>" => Ok(ExternType::ListInt),
            "list<flt>" | "list<float>" => Ok(ExternType::ListFlt),
            "list<str>" => Ok(ExternType::ListStr),
            "list" | "list<any>" => Ok(ExternType::ListAny),
            "rec" => Ok(ExternType::Rec),
            "dict" | "dict<str>" => Ok(ExternType::DictStr),
            "dict<int>" => Ok(ExternType::DictInt),
            "dict<flt>" | "dict<float>" => Ok(ExternType::DictFlt),
            other => Err(format!("unsupported extern type `{other}`")),
        }
    }

    pub fn as_dsl(&self) -> &'static str {
        match self {
            ExternType::Int => "int",
            ExternType::Flt => "flt",
            ExternType::Bool => "bool",
            ExternType::Str => "str",
            ExternType::Bytes => "bytes",
            ExternType::None => "none",
            ExternType::Any => "any",
            ExternType::ListInt => "list<int>",
            ExternType::ListFlt => "list<flt>",
            ExternType::ListStr => "list<str>",
            ExternType::ListAny => "list",
            ExternType::Rec => "rec",
            ExternType::DictStr => "dict",
            ExternType::DictInt => "dict<int>",
            ExternType::DictFlt => "dict<flt>",
        }
    }

    fn tag(&self) -> u8 {
        match self {
            ExternType::Int => 0,
            ExternType::Flt => 1,
            ExternType::Bool => 2,
            ExternType::Str => 3,
            ExternType::Bytes => 4,
            ExternType::None => 5,
            ExternType::Any => 6,
            ExternType::ListInt => 7,
            ExternType::ListFlt => 8,
            ExternType::ListStr => 9,
            ExternType::ListAny => 10,
            ExternType::Rec => 11,
            ExternType::DictStr => 12,
            ExternType::DictInt => 13,
            ExternType::DictFlt => 14,
        }
    }

    fn from_tag(tag: u8) -> Result<Self, String> {
        match tag {
            0 => Ok(ExternType::Int),
            1 => Ok(ExternType::Flt),
            2 => Ok(ExternType::Bool),
            3 => Ok(ExternType::Str),
            4 => Ok(ExternType::Bytes),
            5 => Ok(ExternType::None),
            6 => Ok(ExternType::Any),
            7 => Ok(ExternType::ListInt),
            8 => Ok(ExternType::ListFlt),
            9 => Ok(ExternType::ListStr),
            10 => Ok(ExternType::ListAny),
            11 => Ok(ExternType::Rec),
            12 => Ok(ExternType::DictStr),
            13 => Ok(ExternType::DictInt),
            14 => Ok(ExternType::DictFlt),
            _ => Err(format!("invalid extern type tag: {tag}")),
        }
    }
}

/// External native Rust function declaration (`extern fn ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternFn {
    /// Qualified `.plang` name interned in `tables.fns` (e.g. `"my_math.hypotenuse"`).
    pub name: String,
    /// Assigned user function ID (`#128+`) in `tables.fns`.
    pub fn_id: u16,
    /// Target Rust path to call (e.g. `"my_math::hypotenuse"`).
    pub rust_path: String,
    /// Typed parameter list `(param_name, extern_type)`.
    pub params: Vec<(String, ExternType)>,
    /// Return type.
    pub ret: ExternType,
    /// True if the Rust function returns `Result<T, E>` (mapped to catchable `.plang` fault).
    pub fallible: bool,
}

/// Sidecar metadata for Tier 3 AOT `--cargo` / `extern` Rust crate bindings.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExternTable {
    pub crates: Vec<ExternCrate>,
    pub fns: Vec<ExternFn>,
}

impl ExternTable {
    pub fn is_empty(&self) -> bool {
        self.crates.is_empty() && self.fns.is_empty()
    }

    pub fn lookup_fn_by_id(&self, id: u16) -> Option<&ExternFn> {
        self.fns.iter().find(|f| f.fn_id == id)
    }

    pub fn lookup_fn_by_name(&self, name: &str) -> Option<&ExternFn> {
        self.fns.iter().find(|f| f.name == name)
    }
}

/// Optional debug source map mapping token indices to source spans.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SourceMap {
    pub token_spans: Vec<Span>,
}

/// A compiled module: flat prefix token stream + four sidecar tables + optional extern table & source map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledModule {
    pub tokens: Vec<Token>,
    pub tables: SidecarTables,
    pub externs: ExternTable,
    pub source_map: Option<SourceMap>,
}

impl CompiledModule {
    /// Format the flat token stream on a single line (canonical machine IR representation).
    pub fn format_flat(&self) -> String {
        self.tokens
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Format the sidecar tables + readable indented disassembly of the prefix AST stream.
    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        if !self.tables.fns.is_empty()
            || !self.tables.strs.is_empty()
            || !self.tables.keys.is_empty()
            || !self.tables.types.is_empty()
            || !self.externs.is_empty()
        {
            out.push_str("; === Sidecar Tables ===\n");
            for (i, name) in self.tables.fns.iter().enumerate() {
                out.push_str(&format!("; #{} = {}\n", FIRST_USER_FN_ID as usize + i, name));
            }
            for (i, k) in self.tables.keys.iter().enumerate() {
                out.push_str(&format!("; K:{} = {:?}\n", i, k));
            }
            for (i, s) in self.tables.strs.iter().enumerate() {
                out.push_str(&format!("; S:{} = {:?}\n", i, s));
            }
            for (i, t) in self.tables.types.iter().enumerate() {
                let fields: Vec<String> = t
                    .fields
                    .iter()
                    .map(|(k, ty)| {
                        let kn = self
                            .tables
                            .keys
                            .get(*k as usize)
                            .map(String::as_str)
                            .unwrap_or("?");
                        let tn = self.tables.type_name(*ty).unwrap_or("?");
                        format!("{kn}: {tn}")
                    })
                    .collect();
                out.push_str(&format!(
                    "; T:{} = {} {{{}}}\n",
                    FIRST_USER_TYPE_ID as usize + i,
                    t.name,
                    fields.join(", ")
                ));
            }
            for c in &self.externs.crates {
                out.push_str(&format!(
                    "; extern crate {} (version={:?}, path={:?}, features={:?})\n",
                    c.name, c.version, c.path, c.features
                ));
            }
            for ef in &self.externs.fns {
                out.push_str(&format!(
                    "; extern fn #{} {} -> {} (rust: {})\n",
                    ef.fn_id,
                    ef.name,
                    ef.ret.as_dsl(),
                    ef.rust_path
                ));
            }
            out.push('\n');
        }

        let mut pos = 0;
        while pos < self.tokens.len() {
            format_node(&self.tokens, &mut pos, 0, &mut out);
            out.push('\n');
        }
        out
    }

    /// Serialize the compiled module (magic header + tables + token stream + optional EXTN) to compact binary bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"PLBC");
        buf.push(0); // major version 0
        buf.push(1); // minor version 1

        // fn table
        write_varint(&mut buf, self.tables.fns.len() as u64);
        for name in &self.tables.fns {
            write_str(&mut buf, name);
        }
        // str table
        write_varint(&mut buf, self.tables.strs.len() as u64);
        for s in &self.tables.strs {
            write_str(&mut buf, s);
        }
        // key table
        write_varint(&mut buf, self.tables.keys.len() as u64);
        for k in &self.tables.keys {
            write_str(&mut buf, k);
        }
        // type table
        write_varint(&mut buf, self.tables.types.len() as u64);
        for t in &self.tables.types {
            write_str(&mut buf, &t.name);
            write_varint(&mut buf, t.fields.len() as u64);
            for &(k, ty) in &t.fields {
                write_varint(&mut buf, k as u64);
                write_varint(&mut buf, ty as u64);
            }
        }
        // token stream (encoded via VocabId u16, with <EXT> escape for overflow)
        write_varint(&mut buf, self.tokens.len() as u64);
        for &tok in &self.tokens {
            let (tag, payload) = encode_wire_token(tok);
            buf.push(tag);
            write_varint(&mut buf, payload as u64);
        }
        // Optional trailing EXTN section (omitted when no externs are declared)
        if !self.externs.is_empty() {
            buf.extend_from_slice(b"EXTN");
            write_varint(&mut buf, self.externs.crates.len() as u64);
            for c in &self.externs.crates {
                write_str(&mut buf, &c.name);
                match &c.version {
                    Some(v) => {
                        buf.push(1);
                        write_str(&mut buf, v);
                    }
                    None => buf.push(0),
                }
                match &c.path {
                    Some(p) => {
                        buf.push(1);
                        write_str(&mut buf, p);
                    }
                    None => buf.push(0),
                }
                write_varint(&mut buf, c.features.len() as u64);
                for feat in &c.features {
                    write_str(&mut buf, feat);
                }
            }
            write_varint(&mut buf, self.externs.fns.len() as u64);
            for ef in &self.externs.fns {
                write_str(&mut buf, &ef.name);
                write_varint(&mut buf, ef.fn_id as u64);
                write_str(&mut buf, &ef.rust_path);
                write_varint(&mut buf, ef.params.len() as u64);
                for (pname, pty) in &ef.params {
                    write_str(&mut buf, pname);
                    buf.push(pty.tag());
                }
                buf.push(ef.ret.tag());
                buf.push(u8::from(ef.fallible));
            }
        }
        buf
    }

    /// Deserialize a compiled module from compact binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 6 || &bytes[0..4] != b"PLBC" {
            return Err("invalid PLBC magic header".to_string());
        }
        if bytes[4] != 0 || bytes[5] != 1 {
            return Err(format!("unsupported bytecode version {}.{}", bytes[4], bytes[5]));
        }
        let mut cur = 6;
        let mut tables = SidecarTables::new();

        let fn_len = read_varint(bytes, &mut cur)? as usize;
        for _ in 0..fn_len {
            tables.fns.push(read_str(bytes, &mut cur)?);
        }
        let str_len = read_varint(bytes, &mut cur)? as usize;
        for _ in 0..str_len {
            tables.strs.push(read_str(bytes, &mut cur)?);
        }
        let key_len = read_varint(bytes, &mut cur)? as usize;
        for _ in 0..key_len {
            tables.keys.push(read_str(bytes, &mut cur)?);
        }
        let type_len = read_varint(bytes, &mut cur)? as usize;
        for _ in 0..type_len {
            let name = read_str(bytes, &mut cur)?;
            let field_len = read_varint(bytes, &mut cur)? as usize;
            let mut fields = Vec::with_capacity(field_len);
            for _ in 0..field_len {
                let k = read_varint(bytes, &mut cur)? as u16;
                let ty = read_varint(bytes, &mut cur)? as u16;
                fields.push((k, ty));
            }
            tables.types.push(TypeSchema { name, fields });
        }
        tables.rebuild_indices();

        let tok_len = read_varint(bytes, &mut cur)? as usize;
        let mut tokens = Vec::with_capacity(tok_len);
        for _ in 0..tok_len {
            if cur >= bytes.len() {
                return Err("unexpected EOF in token stream".to_string());
            }
            let tag = bytes[cur];
            cur += 1;
            let payload = read_varint(bytes, &mut cur)? as u16;
            tokens.push(decode_wire_token(tag, payload)?);
        }

        let mut externs = ExternTable::default();
        if bytes.get(cur..cur + 4) == Some(b"EXTN") {
            cur += 4;
            let crate_len = read_varint(bytes, &mut cur)? as usize;
            for _ in 0..crate_len {
                let name = read_str(bytes, &mut cur)?;
                let has_ver = *bytes.get(cur).ok_or("EOF reading extern crate version")?;
                cur += 1;
                let version = if has_ver != 0 {
                    Some(read_str(bytes, &mut cur)?)
                } else {
                    None
                };
                let has_path = *bytes.get(cur).ok_or("EOF reading extern crate path")?;
                cur += 1;
                let path = if has_path != 0 {
                    Some(read_str(bytes, &mut cur)?)
                } else {
                    None
                };
                let feat_len = read_varint(bytes, &mut cur)? as usize;
                let mut features = Vec::with_capacity(feat_len);
                for _ in 0..feat_len {
                    features.push(read_str(bytes, &mut cur)?);
                }
                externs.crates.push(ExternCrate {
                    name,
                    version,
                    path,
                    features,
                });
            }
            let efn_len = read_varint(bytes, &mut cur)? as usize;
            for _ in 0..efn_len {
                let name = read_str(bytes, &mut cur)?;
                let fn_id = read_varint(bytes, &mut cur)? as u16;
                let rust_path = read_str(bytes, &mut cur)?;
                let plen = read_varint(bytes, &mut cur)? as usize;
                let mut params = Vec::with_capacity(plen);
                for _ in 0..plen {
                    let pname = read_str(bytes, &mut cur)?;
                    let ptag = *bytes.get(cur).ok_or("EOF reading extern param type")?;
                    cur += 1;
                    params.push((pname, ExternType::from_tag(ptag)?));
                }
                let rtag = *bytes.get(cur).ok_or("EOF reading extern ret type")?;
                cur += 1;
                let fallible = *bytes.get(cur).ok_or("EOF reading extern fallible")? != 0;
                cur += 1;
                externs.fns.push(ExternFn {
                    name,
                    fn_id,
                    rust_path,
                    params,
                    ret: ExternType::from_tag(rtag)?,
                    fallible,
                });
            }
        }

        Ok(CompiledModule {
            tokens,
            tables,
            externs,
            source_map: None,
        })
    }
}

fn encode_wire_token(tok: Token) -> (u8, u16) {
    match tok {
        Token::Op(op) => (0, op.as_u8() as u16),
        Token::Param(i) => (1, i as u16),
        Token::Local(d) => (2, d as u16),
        Token::Arity(n) => (3, n as u16),
        Token::SmallInt(v) => (4, v),
        Token::Fn(id) => (5, id),
        Token::Str(id) => (6, id),
        Token::Key(id) => (7, id),
        Token::Type(id) => (8, id),
        Token::Wildcard => (9, 0),
        Token::NumFlag(f) => (10, f as u16),
        Token::Ext(v) => (11, v),
    }
}

fn decode_wire_token(tag: u8, payload: u16) -> Result<Token, String> {
    match tag {
        0 => Opcode::from_u8(payload as u8)
            .map(Token::Op)
            .ok_or_else(|| format!("invalid opcode byte: {payload}")),
        1 => Ok(Token::Param(payload as u8)),
        2 => Ok(Token::Local(payload as u8)),
        3 => Ok(Token::Arity(payload as u8)),
        4 => Ok(Token::SmallInt(payload)),
        5 => Ok(Token::Fn(payload)),
        6 => Ok(Token::Str(payload)),
        7 => Ok(Token::Key(payload)),
        8 => Ok(Token::Type(payload)),
        9 => Ok(Token::Wildcard),
        10 => match payload {
            0 => Ok(Token::NumFlag(NumFlag::IntPos)),
            1 => Ok(Token::NumFlag(NumFlag::IntNeg)),
            2 => Ok(Token::NumFlag(NumFlag::FloatPos)),
            3 => Ok(Token::NumFlag(NumFlag::FloatNeg)),
            4 => Ok(Token::NumFlag(NumFlag::ExpPos)),
            5 => Ok(Token::NumFlag(NumFlag::ExpNeg)),
            _ => Err(format!("invalid NumFlag: {payload}")),
        },
        11 => Ok(Token::Ext(payload)),
        _ => Err(format!("invalid wire token tag: {tag}")),
    }
}

fn write_varint(buf: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn read_varint(bytes: &[u8], cur: &mut usize) -> Result<u64, String> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        if *cur >= bytes.len() {
            return Err("unexpected EOF reading varint".to_string());
        }
        let byte = bytes[*cur];
        *cur += 1;
        result |= ((byte & 0x7F) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err("varint overflow".to_string());
        }
    }
}

fn write_str(buf: &mut Vec<u8>, s: &str) {
    write_varint(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

fn read_str(bytes: &[u8], cur: &mut usize) -> Result<String, String> {
    let len = read_varint(bytes, cur)? as usize;
    if *cur + len > bytes.len() {
        return Err("unexpected EOF reading string".to_string());
    }
    let s = std::str::from_utf8(&bytes[*cur..*cur + len])
        .map_err(|e| format!("invalid utf-8 in table: {e}"))?
        .to_string();
    *cur += len;
    Ok(s)
}

fn indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

fn format_id_tok(tokens: &[Token], pos: &mut usize, out: &mut String) {
    if let Some((resolved, consumed)) = peek_resolved_token(tokens, *pos) {
        out.push(' ');
        out.push_str(&resolved.to_string());
        *pos += consumed;
    } else if let Some(&t) = tokens.get(*pos) {
        out.push(' ');
        out.push_str(&t.to_string());
        *pos += 1;
    }
}

/// Pretty-print one prefix AST node starting at `*pos` with indentation.
fn format_node(tokens: &[Token], pos: &mut usize, depth: usize, out: &mut String) {
    if *pos >= tokens.len() {
        return;
    }
    let tok = tokens[*pos];
    *pos += 1;

    match tok {
        Token::Op(Opcode::Def) => {
            indent(out, depth);
            out.push_str("<DEF>");
            format_id_tok(tokens, pos, out);
            if let Some(&a) = tokens.get(*pos) {
                out.push(' ');
                out.push_str(&a.to_string());
                *pos += 1;
            }
            out.push('\n');
            format_node(tokens, pos, depth + 1, out);
        }
        Token::Op(Opcode::Type) => {
            indent(out, depth);
            out.push_str("<TYPE>");
            format_id_tok(tokens, pos, out);
            let n = if let Some(&Token::Arity(n)) = tokens.get(*pos) {
                out.push_str(&format!(" <ARITY:{n}>"));
                *pos += 1;
                n as usize
            } else {
                0
            };
            for _ in 0..n {
                format_id_tok(tokens, pos, out);
                format_id_tok(tokens, pos, out);
            }
        }
        Token::Op(Opcode::Use | Opcode::Export) => {
            indent(out, depth);
            out.push_str(&tok.to_string());
            format_id_tok(tokens, pos, out);
        }
        Token::Op(Opcode::Let | Opcode::Box) => {
            indent(out, depth);
            out.push_str(&tok.to_string());
            out.push(' ');
            format_inline(tokens, pos, out);
            out.push('\n');
            format_node(tokens, pos, depth + 1, out);
        }
        Token::Op(Opcode::Seq) => {
            indent(out, depth);
            out.push_str("<SEQ>");
            let n = if let Some(&Token::Arity(n)) = tokens.get(*pos) {
                out.push_str(&format!(" <ARITY:{n}>"));
                *pos += 1;
                n as usize
            } else {
                0
            };
            for _ in 0..n {
                out.push('\n');
                format_node(tokens, pos, depth + 1, out);
            }
        }
        Token::Op(Opcode::If) => {
            indent(out, depth);
            out.push_str("<IF> ");
            format_inline(tokens, pos, out);
            out.push('\n');
            format_node(tokens, pos, depth + 1, out);
            out.push('\n');
            format_node(tokens, pos, depth + 1, out);
        }
        Token::Op(Opcode::Fn) => {
            indent(out, depth);
            out.push_str("<FN>");
            if let Some(&a) = tokens.get(*pos) {
                out.push(' ');
                out.push_str(&a.to_string());
                *pos += 1;
            }
            out.push('\n');
            format_node(tokens, pos, depth + 1, out);
        }
        Token::Op(Opcode::For | Opcode::While) => {
            indent(out, depth);
            out.push_str(&tok.to_string());
            out.push(' ');
            format_inline(tokens, pos, out);
            out.push('\n');
            format_node(tokens, pos, depth + 1, out);
        }
        Token::Op(Opcode::Try) => {
            indent(out, depth);
            out.push_str("<TRY>\n");
            format_node(tokens, pos, depth + 1, out);
            out.push('\n');
            format_node(tokens, pos, depth + 1, out);
        }
        Token::Op(Opcode::Match) => {
            indent(out, depth);
            out.push_str("<MATCH> ");
            format_inline(tokens, pos, out);
            let n = if let Some(&Token::Arity(n)) = tokens.get(*pos) {
                out.push_str(&format!(" <ARITY:{n}>"));
                *pos += 1;
                n as usize
            } else {
                0
            };
            for _ in 0..n {
                out.push('\n');
                indent(out, depth + 1);
                format_inline(tokens, pos, out);
                out.push_str(" => ");
                format_inline(tokens, pos, out);
            }
        }
        _ => {
            *pos -= 1;
            indent(out, depth);
            format_inline(tokens, pos, out);
        }
    }
}

/// Format a prefix AST expression inline (single line).
fn format_inline(tokens: &[Token], pos: &mut usize, out: &mut String) {
    if *pos >= tokens.len() {
        return;
    }
    let tok = tokens[*pos];
    *pos += 1;
    if matches!(tok, Token::Ext(_))
        && let Ok((resolved, consumed)) = decode_ext_payload(&tokens[*pos..])
    {
        *pos += consumed;
        out.push_str(&resolved.to_string());
        return;
    }
    out.push_str(&tok.to_string());

    let Token::Op(op) = tok else {
        return;
    };

    match op {
        Opcode::None | Opcode::True | Opcode::False | Opcode::Break | Opcode::Cont => {}
        Opcode::Use | Opcode::Export => {
            format_id_tok(tokens, pos, out);
        }
        Opcode::Num => {
            if let Ok((_, consumed)) = decode_num_payload(&tokens[*pos..]) {
                for i in 0..consumed {
                    out.push(' ');
                    out.push_str(&tokens[*pos + i].to_string());
                }
                *pos += consumed;
            }
        }
        // 1 expr operand
        Opcode::Ret
        | Opcode::Throw
        | Opcode::Defer
        | Opcode::Say
        | Opcode::Out
        | Opcode::Neg
        | Opcode::Not
        | Opcode::Bnot
        | Opcode::Len => {
            out.push(' ');
            format_inline(tokens, pos, out);
        }
        // 1 expr + 1 key
        Opcode::GetK | Opcode::OptGet => {
            out.push(' ');
            format_inline(tokens, pos, out);
            format_id_tok(tokens, pos, out);
        }
        // 2 expr operands
        Opcode::Let
        | Opcode::Box
        | Opcode::Set
        | Opcode::For
        | Opcode::While
        | Opcode::Try
        | Opcode::Add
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
        | Opcode::GetI
        | Opcode::Coalesce
        | Opcode::Has
        | Opcode::Push => {
            out.push(' ');
            format_inline(tokens, pos, out);
            out.push(' ');
            format_inline(tokens, pos, out);
        }
        // obj, K:id, val
        Opcode::SetK => {
            out.push(' ');
            format_inline(tokens, pos, out);
            format_id_tok(tokens, pos, out);
            out.push(' ');
            format_inline(tokens, pos, out);
        }
        // 3 expr operands
        Opcode::SetI | Opcode::If | Opcode::Slice => {
            for _ in 0..3 {
                out.push(' ');
                format_inline(tokens, pos, out);
            }
        }
        // <FN> <ARITY:n> body
        Opcode::Fn => {
            if let Some(&a) = tokens.get(*pos) {
                out.push(' ');
                out.push_str(&a.to_string());
                *pos += 1;
            }
            out.push(' ');
            format_inline(tokens, pos, out);
        }
        // <DEF> #fn <ARITY:n> body
        Opcode::Def => {
            format_id_tok(tokens, pos, out);
            if let Some(&t) = tokens.get(*pos) {
                out.push(' ');
                out.push_str(&t.to_string());
                *pos += 1;
            }
            out.push(' ');
            format_inline(tokens, pos, out);
        }
        // <CALL> target <ARITY:n> args...
        Opcode::Call => {
            out.push(' ');
            format_inline(tokens, pos, out);
            let n = if let Some(&Token::Arity(n)) = tokens.get(*pos) {
                out.push_str(&format!(" <ARITY:{n}>"));
                *pos += 1;
                n as usize
            } else {
                0
            };
            for _ in 0..n {
                out.push(' ');
                format_inline(tokens, pos, out);
            }
        }
        // <SEQ> / <STR_CAT> / <LIST> <ARITY:n> e0...
        Opcode::Seq | Opcode::StrCat | Opcode::List => {
            let n = if let Some(&Token::Arity(n)) = tokens.get(*pos) {
                out.push_str(&format!(" <ARITY:{n}>"));
                *pos += 1;
                n as usize
            } else {
                0
            };
            for _ in 0..n {
                out.push(' ');
                format_inline(tokens, pos, out);
            }
        }
        // <REC> <ARITY:n> K:0 e0 ...
        Opcode::Rec => {
            let n = if let Some(&Token::Arity(n)) = tokens.get(*pos) {
                out.push_str(&format!(" <ARITY:{n}>"));
                *pos += 1;
                n as usize
            } else {
                0
            };
            for _ in 0..n {
                format_id_tok(tokens, pos, out);
                out.push(' ');
                format_inline(tokens, pos, out);
            }
        }
        // <DICT> <ARITY:n> k0 v0 ...
        Opcode::Dict => {
            let n = if let Some(&Token::Arity(n)) = tokens.get(*pos) {
                out.push_str(&format!(" <ARITY:{n}>"));
                *pos += 1;
                n as usize
            } else {
                0
            };
            for _ in 0..n {
                out.push(' ');
                format_inline(tokens, pos, out);
                out.push(' ');
                format_inline(tokens, pos, out);
            }
        }
        // <MATCH> val <ARITY:n> p0 b0 ...
        Opcode::Match => {
            out.push(' ');
            format_inline(tokens, pos, out);
            let n = if let Some(&Token::Arity(n)) = tokens.get(*pos) {
                out.push_str(&format!(" <ARITY:{n}>"));
                *pos += 1;
                n as usize
            } else {
                0
            };
            for _ in 0..n {
                out.push(' ');
                format_inline(tokens, pos, out);
                out.push(' ');
                format_inline(tokens, pos, out);
            }
        }
        // <TYPE> T:id <ARITY:n> K:0 T:0 ...
        Opcode::Type => {
            format_id_tok(tokens, pos, out);
            let n = if let Some(&Token::Arity(n)) = tokens.get(*pos) {
                out.push_str(&format!(" <ARITY:{n}>"));
                *pos += 1;
                n as usize
            } else {
                0
            };
            for _ in 0..(n * 2) {
                format_id_tok(tokens, pos, out);
            }
        }
    }
}
