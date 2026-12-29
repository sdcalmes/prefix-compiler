//! Custom ~4,120-token vocabulary bijection and L1-cache-resident BitSet mask (< 1 KB).

use crate::ir::{NumFlag, Token};
use crate::opcode::Opcode;

pub const BASE_OP: u16 = 0; // 0..64 (64)
pub const BASE_PARAM: u16 = 64; // 64..96 (32)
pub const BASE_LOCAL: u16 = 96; // 96..128 (32)
pub const BASE_ARITY: u16 = 128; // 128..160 (32)
pub const BASE_SMALL_INT: u16 = 160; // 160..1160 (1,000)
pub const BASE_STD_FN: u16 = 1160; // 1160..1288 (128)
pub const BASE_USER_FN: u16 = 1288; // 1288..2312 (1,024)
pub const BASE_STR: u16 = 2312; // 2312..3336 (1,024)
pub const BASE_KEY: u16 = 3336; // 3336..3848 (512)
pub const BASE_TYPE: u16 = 3848; // 3848..4104 (256)
pub const BASE_META: u16 = 4104; // 4104..4120 (16)

pub const VOCAB_SIZE: usize = 4120;

pub const MAX_PARAMS: u8 = 32;
pub const MAX_LOCALS: u8 = 32;
pub const MAX_EXT_LOCALS: u8 = 255;
pub const MAX_ARITY: u8 = 31;
pub const MAX_SMALL_INT: u16 = 999;
pub const MAX_USER_FNS: u16 = 1024;
pub const MAX_STRS: u16 = 1024;
pub const MAX_KEYS: u16 = 512;
pub const MAX_TYPES: u16 = 256;
pub const MAX_USER_TYPES: u16 = MAX_TYPES - 16;

/// Table class selector following `META_EXT` (`<EXT> <class> <hi> <lo>`).
pub const EXT_CLASS_FN: u16 = 0;
pub const EXT_CLASS_STR: u16 = 1;
pub const EXT_CLASS_KEY: u16 = 2;
pub const EXT_CLASS_TYPE: u16 = 3;
pub const EXT_CLASS_LOCAL: u16 = 4;

pub const META_WILDCARD: u16 = BASE_META;
pub const META_INT_POS: u16 = BASE_META + 1;
pub const META_INT_NEG: u16 = BASE_META + 2;
pub const META_FLOAT_POS: u16 = BASE_META + 3;
pub const META_FLOAT_NEG: u16 = BASE_META + 4;
pub const META_EXP_POS: u16 = BASE_META + 5;
pub const META_EXP_NEG: u16 = BASE_META + 6;
pub const META_EXT: u16 = BASE_META + 7;

/// Compact vocabulary token ID in `0..VOCAB_SIZE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VocabId(pub u16);

impl VocabId {
    /// Convert a `Token` into its single `VocabId`, if within the v0.1 direct table range.
    pub fn from_token(tok: Token) -> Option<Self> {
        let id = match tok {
            Token::Op(op) => BASE_OP + op.as_u8() as u16,
            Token::Param(i) if i < MAX_PARAMS => BASE_PARAM + i as u16,
            Token::Local(d) if d < MAX_LOCALS => BASE_LOCAL + d as u16,
            Token::Arity(n) if n <= MAX_ARITY => BASE_ARITY + n as u16,
            Token::SmallInt(v) if v <= MAX_SMALL_INT => BASE_SMALL_INT + v,
            Token::Fn(id) if id < 128 => BASE_STD_FN + id,
            Token::Fn(id) if id - 128 < MAX_USER_FNS => BASE_USER_FN + (id - 128),
            Token::Str(id) if id < MAX_STRS => BASE_STR + id,
            Token::Key(id) if id < MAX_KEYS => BASE_KEY + id,
            Token::Type(id) if id < MAX_TYPES => BASE_TYPE + id,
            Token::Wildcard => META_WILDCARD,
            Token::NumFlag(NumFlag::IntPos) => META_INT_POS,
            Token::NumFlag(NumFlag::IntNeg) => META_INT_NEG,
            Token::NumFlag(NumFlag::FloatPos) => META_FLOAT_POS,
            Token::NumFlag(NumFlag::FloatNeg) => META_FLOAT_NEG,
            Token::NumFlag(NumFlag::ExpPos) => META_EXP_POS,
            Token::NumFlag(NumFlag::ExpNeg) => META_EXP_NEG,
            Token::Ext(_) => META_EXT,
            _ => return None,
        };
        Some(VocabId(id))
    }

    /// Encode any `Token` into one or more `VocabId`s (`1` for direct range, `4` for `<EXT>` overflow).
    pub fn encode_token(tok: Token) -> Option<Vec<Self>> {
        if let Some(id) = Self::from_token(tok) {
            return Some(vec![id]);
        }
        let (class, raw_id) = match tok {
            Token::Fn(id) if id >= 128 + MAX_USER_FNS => (EXT_CLASS_FN, id),
            Token::Str(id) if id >= MAX_STRS => (EXT_CLASS_STR, id),
            Token::Key(id) if id >= MAX_KEYS => (EXT_CLASS_KEY, id),
            Token::Type(id) if id >= MAX_TYPES => (EXT_CLASS_TYPE, id),
            Token::Local(d) if d >= MAX_LOCALS => (EXT_CLASS_LOCAL, d as u16),
            _ => return None,
        };
        let hi = raw_id / 1000;
        let lo = raw_id % 1000;
        Some(vec![
            VocabId(META_EXT),
            VocabId(BASE_SMALL_INT + class),
            VocabId(BASE_SMALL_INT + hi),
            VocabId(BASE_SMALL_INT + lo),
        ])
    }

    /// Convert a `VocabId` back into a `Token`.
    pub fn to_token(self) -> Option<Token> {
        let id = self.0;
        if id < BASE_PARAM {
            Opcode::from_u8(id as u8).map(Token::Op)
        } else if id < BASE_LOCAL {
            Some(Token::Param((id - BASE_PARAM) as u8))
        } else if id < BASE_ARITY {
            Some(Token::Local((id - BASE_LOCAL) as u8))
        } else if id < BASE_SMALL_INT {
            Some(Token::Arity((id - BASE_ARITY) as u8))
        } else if id < BASE_STD_FN {
            Some(Token::SmallInt(id - BASE_SMALL_INT))
        } else if id < BASE_USER_FN {
            Some(Token::Fn(id - BASE_STD_FN))
        } else if id < BASE_STR {
            Some(Token::Fn(128 + (id - BASE_USER_FN)))
        } else if id < BASE_KEY {
            Some(Token::Str(id - BASE_STR))
        } else if id < BASE_TYPE {
            Some(Token::Key(id - BASE_KEY))
        } else if id < BASE_META {
            Some(Token::Type(id - BASE_TYPE))
        } else {
            match id {
                META_WILDCARD => Some(Token::Wildcard),
                META_INT_POS => Some(Token::NumFlag(NumFlag::IntPos)),
                META_INT_NEG => Some(Token::NumFlag(NumFlag::IntNeg)),
                META_FLOAT_POS => Some(Token::NumFlag(NumFlag::FloatPos)),
                META_FLOAT_NEG => Some(Token::NumFlag(NumFlag::FloatNeg)),
                META_EXP_POS => Some(Token::NumFlag(NumFlag::ExpPos)),
                META_EXP_NEG => Some(Token::NumFlag(NumFlag::ExpNeg)),
                META_EXT => Some(Token::Ext(0)),
                _ => None,
            }
        }
    }
}

const MASK_WORDS: usize = VOCAB_SIZE.div_ceil(64); // 65 words = 520 bytes

/// Constrained-decoding BitSet mask over the entire 4,120-token vocabulary.
/// Occupies 520 bytes (< 1 KB), fitting comfortably in L1 cache.
#[derive(Clone, PartialEq, Eq)]
pub struct VocabMask {
    bits: [u64; MASK_WORDS],
}

impl Default for VocabMask {
    fn default() -> Self {
        Self::empty()
    }
}

impl VocabMask {
    pub const BYTE_SIZE: usize = std::mem::size_of::<Self>();

    #[inline]
    pub fn empty() -> Self {
        Self {
            bits: [0u64; MASK_WORDS],
        }
    }

    #[inline]
    pub fn allow(&mut self, id: VocabId) {
        let idx = id.0 as usize;
        if idx < VOCAB_SIZE {
            self.bits[idx / 64] |= 1u64 << (idx % 64);
        }
    }

    #[inline]
    pub fn allow_token(&mut self, tok: Token) {
        if let Some(id) = VocabId::from_token(tok) {
            self.allow(id);
        }
    }

    #[inline]
    pub fn allow_range(&mut self, start: u16, count: u16) {
        if count == 0 {
            return;
        }
        let s = (start as usize).min(VOCAB_SIZE);
        let e = (start as usize + count as usize).min(VOCAB_SIZE);
        if s >= e {
            return;
        }
        let first_word = s / 64;
        let last_word = (e - 1) / 64;
        let first_bit = s % 64;
        let last_bit = (e - 1) % 64;

        if first_word == last_word {
            let width = last_bit - first_bit + 1;
            let mask = if width == 64 {
                u64::MAX
            } else {
                ((1u64 << width) - 1) << first_bit
            };
            self.bits[first_word] |= mask;
        } else {
            self.bits[first_word] |= u64::MAX << first_bit;
            self.bits[(first_word + 1)..last_word].fill(u64::MAX);
            let end_mask = if last_bit == 63 {
                u64::MAX
            } else {
                (1u64 << (last_bit + 1)) - 1
            };
            self.bits[last_word] |= end_mask;
        }
    }

    #[inline]
    pub fn is_allowed(&self, id: VocabId) -> bool {
        let idx = id.0 as usize;
        if idx >= VOCAB_SIZE {
            return false;
        }
        (self.bits[idx / 64] & (1u64 << (idx % 64))) != 0
    }

    #[inline]
    pub fn is_token_allowed(&self, tok: Token) -> bool {
        VocabId::from_token(tok)
            .map(|id| self.is_allowed(id))
            .unwrap_or(false)
    }

    pub fn count_allowed(&self) -> usize {
        self.bits.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn words(&self) -> &[u64; MASK_WORDS] {
        &self.bits
    }
}

impl std::fmt::Debug for VocabMask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VocabMask")
            .field("bytes", &Self::BYTE_SIZE)
            .field("allowed_count", &self.count_allowed())
            .finish()
    }
}
