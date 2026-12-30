//! Grammar-constrained streaming prefix AST decoder and verifier.
//!
//! At every token position, `PrefixDecoder::allowed_mask()` computes the exact 520-byte
//! `VocabMask` of legal next tokens given the current operand expectation and live
//! `(param_arity, local_depth, loop_depth, in_fn)` bounds.

use std::collections::HashMap;
use std::fmt;

use crate::intrinsics::{
    BUILTIN_TYPES, FIRST_USER_FN_ID, FIRST_USER_TYPE_ID, STD_INTRINSICS, std_intrinsic_arity,
};
use crate::ir::{CompiledModule, NumFlag, SidecarTables, Token};
use crate::opcode::Opcode;
use crate::vocab::{
    BASE_ARITY, BASE_KEY, BASE_LOCAL, BASE_PARAM, BASE_SMALL_INT, BASE_STR, BASE_TYPE,
    BASE_USER_FN, EXT_CLASS_FN, EXT_CLASS_KEY, EXT_CLASS_LOCAL, EXT_CLASS_STR, EXT_CLASS_TYPE,
    MAX_ARITY, MAX_EXT_LOCALS, MAX_KEYS, MAX_LOCALS, MAX_STRS, MAX_TYPES, MAX_USER_FNS,
    MAX_USER_TYPES, META_EXP_NEG, META_EXP_POS, META_EXT, META_FLOAT_NEG, META_FLOAT_POS,
    META_INT_NEG, META_INT_POS, META_WILDCARD, VocabId, VocabMask,
};

const EXT_MASK_FN: u8 = 1 << 0;
const EXT_MASK_STR: u8 = 1 << 1;
const EXT_MASK_KEY: u8 = 1 << 2;
const EXT_MASK_TYPE: u8 = 1 << 3;
const EXT_MASK_LOCAL: u8 = 1 << 4;

/// Table cardinality limits used by the decoder to bound valid sidecar IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableBounds {
    pub num_user_fns: u16,
    pub num_strs: u16,
    pub num_keys: u16,
    pub num_user_types: u16,
}

impl TableBounds {
    pub fn from_tables(tables: &SidecarTables) -> Self {
        Self {
            num_user_fns: tables.fns.len() as u16,
            num_strs: tables.strs.len() as u16,
            num_keys: tables.keys.len() as u16,
            num_user_types: tables.types.len() as u16,
        }
    }

    pub fn max_v01() -> Self {
        Self {
            num_user_fns: crate::vocab::MAX_USER_FNS,
            num_strs: crate::vocab::MAX_STRS,
            num_keys: crate::vocab::MAX_KEYS,
            num_user_types: crate::vocab::MAX_TYPES - FIRST_USER_TYPE_ID,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeError {
    pub token_index: usize,
    pub token: Option<Token>,
    pub message: String,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.token {
            Some(tok) => write!(
                f,
                "decode error at token #{} ({}): {}",
                self.token_index, tok, self.message
            ),
            None => write!(
                f,
                "decode error at token #{}: {}",
                self.token_index, self.message
            ),
        }
    }
}

impl std::error::Error for DecodeError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArityKind {
    DefParams { fn_id: Option<u16> },
    FnParams,
    TypeFields,
    SeqItems,
    CallArgs { target_fn: Option<u16> },
    MatchArms,
    ListItems,
    RecPairs,
    DictPairs,
    StrCatParts,
    NumChunks { is_float: bool },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExtTarget {
    None,
    DefFn,
    CallTarget,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameState {
    Saved {
        param_arity: u8,
        local_depth: u8,
        loop_depth: u8,
        in_fn: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StackItem {
    // Token expectations
    TopLevelDecl,
    Expr,
    CallTarget,
    LocalRef,
    KeyId,
    TypeId,
    UserTypeId,
    UserFnId,
    DefFnId,
    ExportSym,
    Arity(ArityKind),
    Pattern,
    NumFlag,
    SmallIntDigit,
    ExpFlag,
    // <EXT> multi-token overflow escape states (`<EXT> <class> <hi> <lo>`)
    ExtClass {
        classes: u8,
        target: ExtTarget,
    },
    ExtHi {
        class: u16,
        min_id: u16,
        max_id: u16,
        target: ExtTarget,
    },
    ExtLo {
        class: u16,
        hi: u16,
        min_lo: u16,
        max_lo: u16,
        target: ExtTarget,
    },
    // State-transition actions executed automatically when exposed on top of stack
    PushDepth(u8),
    PopDepth(u8),
    EnterLoop,
    ExitLoop,
    RestoreFrame(FrameState),
}

/// Streaming grammar-constrained and arity-aware prefix AST decoder.
#[derive(Debug, Clone)]
pub struct PrefixDecoder {
    bounds: TableBounds,
    stack: Vec<StackItem>,
    pub param_arity: u8,
    pub local_depth: u8,
    pub loop_depth: u8,
    pub in_fn: bool,
    pub token_index: usize,
    module_mode: bool,
    /// Known legal `(min_arity, max_arity)` for declared or pre-registered user functions (`#128+`).
    fn_arities: HashMap<u16, (u8, u8)>,
}

impl PrefixDecoder {
    /// Create a decoder expecting a sequence of top-level declarations (`<USE>`, `<EXPORT>`, `<TYPE>`, `<DEF>`).
    pub fn new_module(bounds: TableBounds) -> Self {
        Self {
            bounds,
            stack: Vec::new(),
            param_arity: 0,
            local_depth: 0,
            loop_depth: 0,
            in_fn: false,
            token_index: 0,
            module_mode: true,
            fn_arities: HashMap::new(),
        }
    }

    /// Create a decoder expecting a single expression (e.g., `<SAY> S:1`).
    pub fn new_expr(bounds: TableBounds, param_arity: u8, local_depth: u8) -> Self {
        Self {
            bounds,
            stack: vec![StackItem::Expr],
            param_arity,
            local_depth,
            loop_depth: 0,
            in_fn: false,
            token_index: 0,
            module_mode: false,
            fn_arities: HashMap::new(),
        }
    }

    /// Register a known legal `(min_arity, max_arity)` range for user/sidecar function `#128+`
    /// (for example forward-declared helpers, `extern fn`, or extended stdlib functions).
    pub fn register_fn_arity(&mut self, fn_id: u16, min_arity: u8, max_arity: u8) {
        let lo = min_arity.min(MAX_ARITY);
        let hi = max_arity.min(MAX_ARITY).max(lo);
        self.fn_arities.insert(fn_id, (lo, hi));
    }

    /// Return the known legal `(min_arity, max_arity)` for stdlib intrinsic `#0..#127`
    /// or a declared/registered user function `#128+`.
    pub fn known_fn_arity(&self, fn_id: u16) -> Option<(u8, u8)> {
        if fn_id < FIRST_USER_FN_ID {
            std_intrinsic_arity(fn_id)
        } else {
            self.fn_arities.get(&fn_id).copied()
        }
    }

    /// True if all pending operands have been satisfied (valid EOS point).
    pub fn is_complete(&self) -> bool {
        self.stack.is_empty()
    }

    #[inline]
    fn ext_mask_for(&self, allowed_classes: u8) -> u8 {
        let mut m = 0u8;
        if (allowed_classes & EXT_MASK_FN) != 0 && self.bounds.num_user_fns > MAX_USER_FNS {
            m |= EXT_MASK_FN;
        }
        if (allowed_classes & EXT_MASK_STR) != 0 && self.bounds.num_strs > MAX_STRS {
            m |= EXT_MASK_STR;
        }
        if (allowed_classes & EXT_MASK_KEY) != 0 && self.bounds.num_keys > MAX_KEYS {
            m |= EXT_MASK_KEY;
        }
        if (allowed_classes & EXT_MASK_TYPE) != 0 && self.bounds.num_user_types > MAX_USER_TYPES {
            m |= EXT_MASK_TYPE;
        }
        if (allowed_classes & EXT_MASK_LOCAL) != 0 && self.local_depth > MAX_LOCALS {
            m |= EXT_MASK_LOCAL;
        }
        m
    }

    /// Drain any pending scope/frame state transitions on top of the stack.
    fn drain_actions(&mut self) {
        while let Some(&top) = self.stack.last() {
            match top {
                StackItem::PushDepth(n) => {
                    self.stack.pop();
                    self.local_depth = self.local_depth.saturating_add(n);
                }
                StackItem::PopDepth(n) => {
                    self.stack.pop();
                    self.local_depth = self.local_depth.saturating_sub(n);
                }
                StackItem::EnterLoop => {
                    self.stack.pop();
                    self.loop_depth = self.loop_depth.saturating_add(1);
                }
                StackItem::ExitLoop => {
                    self.stack.pop();
                    self.loop_depth = self.loop_depth.saturating_sub(1);
                }
                StackItem::RestoreFrame(FrameState::Saved {
                    param_arity,
                    local_depth,
                    loop_depth,
                    in_fn,
                }) => {
                    self.stack.pop();
                    self.param_arity = param_arity;
                    self.local_depth = local_depth;
                    self.loop_depth = loop_depth;
                    self.in_fn = in_fn;
                }
                _ => break,
            }
        }
    }

    /// Compute the exact 520-byte `VocabMask` of legal next tokens at the current position.
    pub fn allowed_mask(&self) -> VocabMask {
        let mut mask = VocabMask::empty();
        let next = match self.stack.last() {
            Some(&item) => item,
            None if self.module_mode => StackItem::TopLevelDecl,
            None => return mask,
        };

        match next {
            StackItem::TopLevelDecl => {
                mask.allow_token(Token::Op(Opcode::Use));
                mask.allow_token(Token::Op(Opcode::Export));
                mask.allow_token(Token::Op(Opcode::Type));
                mask.allow_token(Token::Op(Opcode::Def));
            }
            StackItem::Expr | StackItem::CallTarget => {
                self.allow_expr_tokens(&mut mask);
            }
            StackItem::LocalRef => {
                mask.allow_range(BASE_LOCAL, self.local_depth.min(MAX_LOCALS) as u16);
                if self.ext_mask_for(EXT_MASK_LOCAL) != 0 {
                    mask.allow(VocabId(META_EXT));
                }
            }
            StackItem::KeyId => {
                mask.allow_range(BASE_KEY, self.bounds.num_keys.min(MAX_KEYS));
                if self.ext_mask_for(EXT_MASK_KEY) != 0 {
                    mask.allow(VocabId(META_EXT));
                }
            }
            StackItem::TypeId => {
                for &(id, _) in BUILTIN_TYPES {
                    mask.allow(VocabId(BASE_TYPE + id));
                }
                mask.allow_range(
                    BASE_TYPE + FIRST_USER_TYPE_ID,
                    self.bounds.num_user_types.min(MAX_USER_TYPES),
                );
                if self.ext_mask_for(EXT_MASK_TYPE) != 0 {
                    mask.allow(VocabId(META_EXT));
                }
            }
            StackItem::UserTypeId => {
                mask.allow_range(
                    BASE_TYPE + FIRST_USER_TYPE_ID,
                    self.bounds.num_user_types.min(MAX_USER_TYPES),
                );
                if self.ext_mask_for(EXT_MASK_TYPE) != 0 {
                    mask.allow(VocabId(META_EXT));
                }
            }
            StackItem::UserFnId | StackItem::DefFnId => {
                mask.allow_range(BASE_USER_FN, self.bounds.num_user_fns.min(MAX_USER_FNS));
                if self.ext_mask_for(EXT_MASK_FN) != 0 {
                    mask.allow(VocabId(META_EXT));
                }
            }
            StackItem::ExportSym => {
                mask.allow_range(BASE_USER_FN, self.bounds.num_user_fns.min(MAX_USER_FNS));
                mask.allow_range(
                    BASE_TYPE + FIRST_USER_TYPE_ID,
                    self.bounds.num_user_types.min(MAX_USER_TYPES),
                );
                if self.ext_mask_for(EXT_MASK_FN | EXT_MASK_TYPE) != 0 {
                    mask.allow(VocabId(META_EXT));
                }
            }
            StackItem::Arity(kind) => {
                let (min_a, max_a) = match kind {
                    ArityKind::NumChunks { .. } => (1u8, 7u8),
                    ArityKind::SeqItems | ArityKind::MatchArms | ArityKind::StrCatParts => {
                        (1u8, MAX_ARITY)
                    }
                    ArityKind::FnParams => {
                        let room = MAX_EXT_LOCALS.saturating_sub(self.local_depth);
                        (0u8, room.min(MAX_ARITY))
                    }
                    ArityKind::CallArgs { target_fn } => {
                        if let Some(id) = target_fn
                            && let Some((lo, hi)) = self.known_fn_arity(id)
                        {
                            (lo, hi.min(MAX_ARITY))
                        } else {
                            (0u8, MAX_ARITY)
                        }
                    }
                    _ => (0u8, MAX_ARITY),
                };
                if min_a <= max_a {
                    mask.allow_range(BASE_ARITY + min_a as u16, (max_a - min_a + 1) as u16);
                }
            }
            StackItem::Pattern => {
                mask.allow(VocabId(META_WILDCARD));
                mask.allow_range(BASE_SMALL_INT, 1000);
                mask.allow_range(BASE_STR, self.bounds.num_strs.min(MAX_STRS));
                for &(id, _) in BUILTIN_TYPES {
                    mask.allow(VocabId(BASE_TYPE + id));
                }
                mask.allow_range(
                    BASE_TYPE + FIRST_USER_TYPE_ID,
                    self.bounds.num_user_types.min(MAX_USER_TYPES),
                );
                if self.ext_mask_for(EXT_MASK_STR | EXT_MASK_TYPE) != 0 {
                    mask.allow(VocabId(META_EXT));
                }
                mask.allow_token(Token::Op(Opcode::None));
                mask.allow_token(Token::Op(Opcode::True));
                mask.allow_token(Token::Op(Opcode::False));
                mask.allow_token(Token::Op(Opcode::Num));
            }
            StackItem::NumFlag => {
                mask.allow(VocabId(META_INT_POS));
                mask.allow(VocabId(META_INT_NEG));
                mask.allow(VocabId(META_FLOAT_POS));
                mask.allow(VocabId(META_FLOAT_NEG));
            }
            StackItem::SmallIntDigit => {
                mask.allow_range(BASE_SMALL_INT, 1000);
            }
            StackItem::ExpFlag => {
                mask.allow(VocabId(META_EXP_POS));
                mask.allow(VocabId(META_EXP_NEG));
            }
            StackItem::ExtClass { classes, .. } => {
                if (classes & EXT_MASK_FN) != 0 {
                    mask.allow(VocabId(BASE_SMALL_INT + EXT_CLASS_FN));
                }
                if (classes & EXT_MASK_STR) != 0 {
                    mask.allow(VocabId(BASE_SMALL_INT + EXT_CLASS_STR));
                }
                if (classes & EXT_MASK_KEY) != 0 {
                    mask.allow(VocabId(BASE_SMALL_INT + EXT_CLASS_KEY));
                }
                if (classes & EXT_MASK_TYPE) != 0 {
                    mask.allow(VocabId(BASE_SMALL_INT + EXT_CLASS_TYPE));
                }
                if (classes & EXT_MASK_LOCAL) != 0 {
                    mask.allow(VocabId(BASE_SMALL_INT + EXT_CLASS_LOCAL));
                }
            }
            StackItem::ExtHi { min_id, max_id, .. } => {
                let min_hi = min_id / 1000;
                let max_hi = max_id / 1000;
                if min_hi <= max_hi {
                    mask.allow_range(BASE_SMALL_INT + min_hi, max_hi - min_hi + 1);
                }
            }
            StackItem::ExtLo { min_lo, max_lo, .. } => {
                if min_lo <= max_lo {
                    mask.allow_range(BASE_SMALL_INT + min_lo, max_lo - min_lo + 1);
                }
            }
            StackItem::PushDepth(_)
            | StackItem::PopDepth(_)
            | StackItem::EnterLoop
            | StackItem::ExitLoop
            | StackItem::RestoreFrame(_) => {}
        }

        mask
    }

    fn allow_expr_tokens(&self, mask: &mut VocabMask) {
        // Bound params and locals
        mask.allow_range(BASE_PARAM, self.param_arity as u16);
        mask.allow_range(BASE_LOCAL, self.local_depth.min(MAX_LOCALS) as u16);

        // Atoms: small ints, std/user functions, strings, first-class types
        mask.allow_range(BASE_SMALL_INT, 1000);
        for &(id, _) in STD_INTRINSICS {
            mask.allow_token(Token::Fn(id));
        }
        mask.allow_range(BASE_USER_FN, self.bounds.num_user_fns.min(MAX_USER_FNS));
        mask.allow_range(BASE_STR, self.bounds.num_strs.min(MAX_STRS));
        for &(id, _) in BUILTIN_TYPES {
            mask.allow(VocabId(BASE_TYPE + id));
        }
        mask.allow_range(
            BASE_TYPE + FIRST_USER_TYPE_ID,
            self.bounds.num_user_types.min(MAX_USER_TYPES),
        );
        if self.ext_mask_for(EXT_MASK_FN | EXT_MASK_STR | EXT_MASK_TYPE | EXT_MASK_LOCAL) != 0 {
            mask.allow(VocabId(META_EXT));
        }

        // Expression opcodes
        for op in Opcode::ALL {
            if op.is_top_level() {
                continue;
            }
            match op {
                Opcode::Break | Opcode::Cont if self.loop_depth == 0 => continue,
                Opcode::Ret if !self.in_fn => continue,
                Opcode::Set if self.local_depth == 0 => continue,
                Opcode::Let | Opcode::Box | Opcode::For | Opcode::Try
                    if self.local_depth == MAX_EXT_LOCALS =>
                {
                    continue;
                }
                Opcode::GetK | Opcode::OptGet | Opcode::SetK if self.bounds.num_keys == 0 => {
                    continue;
                }
                _ => mask.allow_token(Token::Op(op)),
            }
        }
    }

    fn stamp_ext_fn_target(&mut self, target: ExtTarget, fn_id: u16) {
        match target {
            ExtTarget::DefFn => {
                if let Some(StackItem::Arity(ArityKind::DefParams { fn_id: slot })) =
                    self.stack.last_mut()
                {
                    *slot = Some(fn_id);
                }
            }
            ExtTarget::CallTarget => {
                if let Some(StackItem::Arity(ArityKind::CallArgs { target_fn })) =
                    self.stack.last_mut()
                {
                    *target_fn = Some(fn_id);
                }
            }
            ExtTarget::None => {}
        }
    }

    /// Feed a single token into the decoder, checking it against `allowed_mask()` and advancing state.
    pub fn feed(&mut self, tok: Token) -> Result<(), DecodeError> {
        let mask = self.allowed_mask();
        if !mask.is_token_allowed(tok) {
            return Err(DecodeError {
                token_index: self.token_index,
                token: Some(tok),
                message: format!(
                    "token {tok} violates grammar mask (expecting {:?}, arity={}, depth={}, loop_depth={}, in_fn={})",
                    self.stack.last(),
                    self.param_arity,
                    self.local_depth,
                    self.loop_depth,
                    self.in_fn
                ),
            });
        }

        let expected = match self.stack.pop() {
            Some(item) => item,
            None if self.module_mode => StackItem::TopLevelDecl,
            None => {
                return Err(DecodeError {
                    token_index: self.token_index,
                    token: Some(tok),
                    message: "unexpected trailing token after complete AST".to_string(),
                });
            }
        };

        self.token_index += 1;

        match expected {
            StackItem::TopLevelDecl => match tok {
                Token::Op(Opcode::Use) => {
                    self.stack.push(StackItem::UserFnId);
                }
                Token::Op(Opcode::Export) => {
                    self.stack.push(StackItem::ExportSym);
                }
                Token::Op(Opcode::Type) => {
                    self.stack.push(StackItem::Arity(ArityKind::TypeFields));
                    self.stack.push(StackItem::UserTypeId);
                }
                Token::Op(Opcode::Def) => {
                    self.stack
                        .push(StackItem::Arity(ArityKind::DefParams { fn_id: None }));
                    self.stack.push(StackItem::DefFnId);
                }
                _ => unreachable!("mask guarantees top-level opcode"),
            },
            StackItem::Expr => {
                if matches!(tok, Token::Ext(_)) {
                    let classes = self.ext_mask_for(
                        EXT_MASK_FN | EXT_MASK_STR | EXT_MASK_TYPE | EXT_MASK_LOCAL,
                    );
                    self.stack.push(StackItem::ExtClass {
                        classes,
                        target: ExtTarget::None,
                    });
                } else {
                    self.advance_expr(tok);
                }
            }
            StackItem::CallTarget => {
                if let Token::Fn(fn_id) = tok {
                    self.stamp_ext_fn_target(ExtTarget::CallTarget, fn_id);
                } else if matches!(tok, Token::Ext(_)) {
                    let classes = self.ext_mask_for(
                        EXT_MASK_FN | EXT_MASK_STR | EXT_MASK_TYPE | EXT_MASK_LOCAL,
                    );
                    self.stack.push(StackItem::ExtClass {
                        classes,
                        target: ExtTarget::CallTarget,
                    });
                } else {
                    self.advance_expr(tok);
                }
            }
            StackItem::KeyId => {
                if matches!(tok, Token::Ext(_)) {
                    self.stack.push(StackItem::ExtClass {
                        classes: self.ext_mask_for(EXT_MASK_KEY),
                        target: ExtTarget::None,
                    });
                }
            }
            StackItem::TypeId | StackItem::UserTypeId => {
                if matches!(tok, Token::Ext(_)) {
                    self.stack.push(StackItem::ExtClass {
                        classes: self.ext_mask_for(EXT_MASK_TYPE),
                        target: ExtTarget::None,
                    });
                }
            }
            StackItem::UserFnId => {
                if matches!(tok, Token::Ext(_)) {
                    self.stack.push(StackItem::ExtClass {
                        classes: self.ext_mask_for(EXT_MASK_FN),
                        target: ExtTarget::None,
                    });
                }
            }
            StackItem::DefFnId => {
                if let Token::Fn(fn_id) = tok {
                    self.stamp_ext_fn_target(ExtTarget::DefFn, fn_id);
                } else if matches!(tok, Token::Ext(_)) {
                    self.stack.push(StackItem::ExtClass {
                        classes: self.ext_mask_for(EXT_MASK_FN),
                        target: ExtTarget::DefFn,
                    });
                }
            }
            StackItem::ExportSym => {
                if matches!(tok, Token::Ext(_)) {
                    let classes = self.ext_mask_for(EXT_MASK_FN | EXT_MASK_TYPE);
                    self.stack.push(StackItem::ExtClass {
                        classes,
                        target: ExtTarget::None,
                    });
                }
            }
            StackItem::LocalRef => {
                if matches!(tok, Token::Ext(_)) {
                    self.stack.push(StackItem::ExtClass {
                        classes: self.ext_mask_for(EXT_MASK_LOCAL),
                        target: ExtTarget::None,
                    });
                }
            }
            StackItem::SmallIntDigit => {}
            StackItem::ExtLo {
                class, hi, target, ..
            } => {
                if class == EXT_CLASS_FN
                    && let Token::SmallInt(lo) = tok
                {
                    let full_id = hi.saturating_mul(1000).saturating_add(lo);
                    self.stamp_ext_fn_target(target, full_id);
                }
            }
            StackItem::ExtClass { target, .. } => {
                let Token::SmallInt(class) = tok else {
                    unreachable!("mask guarantees SmallInt class after <EXT>");
                };
                let (min_id, max_id) = match class {
                    EXT_CLASS_FN => (
                        FIRST_USER_FN_ID + MAX_USER_FNS,
                        FIRST_USER_FN_ID.saturating_add(self.bounds.num_user_fns.saturating_sub(1)),
                    ),
                    EXT_CLASS_STR => (MAX_STRS, self.bounds.num_strs.saturating_sub(1)),
                    EXT_CLASS_KEY => (MAX_KEYS, self.bounds.num_keys.saturating_sub(1)),
                    EXT_CLASS_TYPE => (
                        MAX_TYPES,
                        FIRST_USER_TYPE_ID
                            .saturating_add(self.bounds.num_user_types.saturating_sub(1)),
                    ),
                    EXT_CLASS_LOCAL => (
                        MAX_LOCALS as u16,
                        (self.local_depth as u16).saturating_sub(1),
                    ),
                    _ => unreachable!("mask guarantees valid EXT class"),
                };
                self.stack.push(StackItem::ExtHi {
                    class,
                    min_id,
                    max_id,
                    target,
                });
            }
            StackItem::ExtHi {
                class,
                min_id,
                max_id,
                target,
            } => {
                let Token::SmallInt(hi) = tok else {
                    unreachable!("mask guarantees SmallInt hi in <EXT>");
                };
                let min_lo = if hi == min_id / 1000 {
                    min_id % 1000
                } else {
                    0
                };
                let max_lo = if hi == max_id / 1000 {
                    max_id % 1000
                } else {
                    999
                };
                self.stack.push(StackItem::ExtLo {
                    class,
                    hi,
                    min_lo,
                    max_lo,
                    target,
                });
            }
            StackItem::ExpFlag => {
                self.stack.push(StackItem::SmallIntDigit);
            }
            StackItem::NumFlag => {
                let is_float = matches!(
                    tok,
                    Token::NumFlag(NumFlag::FloatPos | NumFlag::FloatNeg)
                );
                self.stack
                    .push(StackItem::Arity(ArityKind::NumChunks { is_float }));
            }
            StackItem::Pattern => {
                if tok == Token::Op(Opcode::Num) {
                    self.stack.push(StackItem::NumFlag);
                } else if matches!(tok, Token::Ext(_)) {
                    let classes = self.ext_mask_for(EXT_MASK_STR | EXT_MASK_TYPE);
                    self.stack.push(StackItem::ExtClass {
                        classes,
                        target: ExtTarget::None,
                    });
                }
            }
            StackItem::Arity(kind) => {
                let Token::Arity(n) = tok else {
                    unreachable!("mask guarantees Arity token");
                };
                match kind {
                    ArityKind::DefParams { fn_id } => {
                        if let Some(id) = fn_id {
                            self.fn_arities.insert(id, (n, n));
                        }
                        let saved = FrameState::Saved {
                            param_arity: self.param_arity,
                            local_depth: self.local_depth,
                            loop_depth: self.loop_depth,
                            in_fn: self.in_fn,
                        };
                        self.param_arity = n;
                        self.local_depth = 0;
                        self.loop_depth = 0;
                        self.in_fn = true;
                        self.stack.push(StackItem::RestoreFrame(saved));
                        self.stack.push(StackItem::Expr);
                    }
                    ArityKind::FnParams => {
                        let saved = FrameState::Saved {
                            param_arity: self.param_arity,
                            local_depth: self.local_depth,
                            loop_depth: self.loop_depth,
                            in_fn: self.in_fn,
                        };
                        // Closures preserve enclosing <DEF>'s param_arity and add n params to @d stack
                        self.local_depth = self.local_depth.saturating_add(n);
                        self.loop_depth = 0;
                        self.in_fn = true;
                        self.stack.push(StackItem::RestoreFrame(saved));
                        self.stack.push(StackItem::Expr);
                    }
                    ArityKind::TypeFields => {
                        for _ in 0..n {
                            self.stack.push(StackItem::TypeId);
                            self.stack.push(StackItem::KeyId);
                        }
                    }
                    ArityKind::SeqItems
                    | ArityKind::CallArgs { .. }
                    | ArityKind::ListItems
                    | ArityKind::StrCatParts => {
                        for _ in 0..n {
                            self.stack.push(StackItem::Expr);
                        }
                    }
                    ArityKind::RecPairs => {
                        for _ in 0..n {
                            self.stack.push(StackItem::Expr);
                            self.stack.push(StackItem::KeyId);
                        }
                    }
                    ArityKind::DictPairs => {
                        for _ in 0..n {
                            self.stack.push(StackItem::Expr);
                            self.stack.push(StackItem::Expr);
                        }
                    }
                    ArityKind::MatchArms => {
                        for _ in 0..n {
                            self.stack.push(StackItem::Expr);
                            self.stack.push(StackItem::Pattern);
                        }
                    }
                    ArityKind::NumChunks { is_float } => {
                        if is_float {
                            self.stack.push(StackItem::ExpFlag);
                        }
                        for _ in 0..n {
                            self.stack.push(StackItem::SmallIntDigit);
                        }
                    }
                }
            }
            _ => unreachable!("actions are drained before feed"),
        }

        self.drain_actions();
        Ok(())
    }

    fn advance_expr(&mut self, tok: Token) {
        let Token::Op(op) = tok else {
            return; // Atom: Param, Local, SmallInt, Fn, Str, Type
        };

        match op {
            // 0-operand ops
            Opcode::None | Opcode::True | Opcode::False | Opcode::Break | Opcode::Cont => {}
            // 1-expr ops
            Opcode::Ret
            | Opcode::Throw
            | Opcode::Defer
            | Opcode::Say
            | Opcode::Out
            | Opcode::Neg
            | Opcode::Not
            | Opcode::Bnot
            | Opcode::Len => {
                self.stack.push(StackItem::Expr);
            }
            // <NUM>
            Opcode::Num => {
                self.stack.push(StackItem::NumFlag);
            }
            // <FN> <ARITY:n> body
            Opcode::Fn => {
                self.stack.push(StackItem::Arity(ArityKind::FnParams));
            }
            // <LET> / <BOX> val body (val at depth, body at depth + 1)
            Opcode::Let | Opcode::Box => {
                self.stack.push(StackItem::PopDepth(1));
                self.stack.push(StackItem::Expr);
                self.stack.push(StackItem::PushDepth(1));
                self.stack.push(StackItem::Expr);
            }
            // <SET> @d val
            Opcode::Set => {
                self.stack.push(StackItem::Expr);
                self.stack.push(StackItem::LocalRef);
            }
            // <SET_K> obj K:id val
            Opcode::SetK => {
                self.stack.push(StackItem::Expr);
                self.stack.push(StackItem::KeyId);
                self.stack.push(StackItem::Expr);
            }
            // <SET_I> / <IF> / <SLICE>: 3 exprs
            Opcode::SetI | Opcode::If | Opcode::Slice => {
                self.stack.push(StackItem::Expr);
                self.stack.push(StackItem::Expr);
                self.stack.push(StackItem::Expr);
            }
            // <SEQ> <ARITY:n> e0..
            Opcode::Seq => {
                self.stack.push(StackItem::Arity(ArityKind::SeqItems));
            }
            // <CALL> target <ARITY:n> args..
            Opcode::Call => {
                self.stack
                    .push(StackItem::Arity(ArityKind::CallArgs { target_fn: None }));
                self.stack.push(StackItem::CallTarget);
            }
            // <MATCH> val <ARITY:n> (pat body)*n
            Opcode::Match => {
                self.stack.push(StackItem::Arity(ArityKind::MatchArms));
                self.stack.push(StackItem::Expr);
            }
            // <FOR> iter body (body at depth + 1, loop_depth + 1)
            Opcode::For => {
                self.stack.push(StackItem::ExitLoop);
                self.stack.push(StackItem::PopDepth(1));
                self.stack.push(StackItem::Expr);
                self.stack.push(StackItem::EnterLoop);
                self.stack.push(StackItem::PushDepth(1));
                self.stack.push(StackItem::Expr);
            }
            // <WHILE> cond body (body at loop_depth + 1)
            Opcode::While => {
                self.stack.push(StackItem::ExitLoop);
                self.stack.push(StackItem::Expr);
                self.stack.push(StackItem::EnterLoop);
                self.stack.push(StackItem::Expr);
            }
            // <TRY> body handler (handler at depth + 1)
            Opcode::Try => {
                self.stack.push(StackItem::PopDepth(1));
                self.stack.push(StackItem::Expr);
                self.stack.push(StackItem::PushDepth(1));
                self.stack.push(StackItem::Expr);
            }
            // <STR_CAT> / <LIST>
            Opcode::StrCat => {
                self.stack.push(StackItem::Arity(ArityKind::StrCatParts));
            }
            Opcode::List => {
                self.stack.push(StackItem::Arity(ArityKind::ListItems));
            }
            // <REC> <ARITY:n> K:0 e0 ...
            Opcode::Rec => {
                self.stack.push(StackItem::Arity(ArityKind::RecPairs));
            }
            // <DICT> <ARITY:n> k0 v0 ...
            Opcode::Dict => {
                self.stack.push(StackItem::Arity(ArityKind::DictPairs));
            }
            // <GET_K> / <OPT_GET> obj K:id
            Opcode::GetK | Opcode::OptGet => {
                self.stack.push(StackItem::KeyId);
                self.stack.push(StackItem::Expr);
            }
            // Binary expr ops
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
            | Opcode::GetI
            | Opcode::Coalesce
            | Opcode::Has
            | Opcode::Push => {
                self.stack.push(StackItem::Expr);
                self.stack.push(StackItem::Expr);
            }
            Opcode::Use | Opcode::Export | Opcode::Type | Opcode::Def => {
                unreachable!("top-level ops excluded from Expr mask");
            }
        }
    }

    /// Finish decoding and verify that no required operands are missing.
    pub fn finish(self) -> Result<(), DecodeError> {
        if self.stack.is_empty() {
            Ok(())
        } else {
            Err(DecodeError {
                token_index: self.token_index,
                token: None,
                message: format!("incomplete prefix AST: {} pending operands", self.stack.len()),
            })
        }
    }
}

/// Verify an entire compiled module token-by-token against the grammar mask.
pub fn verify_module(module: &CompiledModule) -> Result<(), DecodeError> {
    let bounds = TableBounds::from_tables(&module.tables);
    let mut decoder = PrefixDecoder::new_module(bounds);
    for &tok in &module.tokens {
        decoder.feed(tok)?;
    }
    decoder.finish()
}

/// Verify a bare expression token stream against the grammar mask.
pub fn verify_expr(tokens: &[Token], tables: &SidecarTables) -> Result<(), DecodeError> {
    let bounds = TableBounds::from_tables(tables);
    let mut decoder = PrefixDecoder::new_expr(bounds, 0, 0);
    for &tok in tokens {
        decoder.feed(tok)?;
    }
    decoder.finish()
}
