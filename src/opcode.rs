use std::fmt;

/// All 64 core opcodes of the v0.1 prefix AST bytecode ISA (6 bits: 0x00..=0x3F).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Opcode {
    // A. Structure, Bindings & Mutation (12)
    Use = 0x00,
    Export = 0x01,
    Type = 0x02,
    Def = 0x03,
    Fn = 0x04,
    Let = 0x05,
    Box = 0x06,
    Set = 0x07,
    SetK = 0x08,
    SetI = 0x09,
    Seq = 0x0A,
    Call = 0x0B,

    // B. Control Flow & Errors (10)
    If = 0x0C,
    Match = 0x0D,
    For = 0x0E,
    While = 0x0F,
    Break = 0x10,
    Cont = 0x11,
    Ret = 0x12,
    Try = 0x13,
    Throw = 0x14,
    Defer = 0x15,

    // C. Literals & Direct Output (7)
    None = 0x16,
    True = 0x17,
    False = 0x18,
    Num = 0x19,
    StrCat = 0x1A,
    Say = 0x1B,
    Out = 0x1C,

    // D. Arithmetic (8) — Strictly Numeric
    Add = 0x1D,
    Sub = 0x1E,
    Mul = 0x1F,
    Div = 0x20,
    Idiv = 0x21,
    Mod = 0x22,
    Pow = 0x23,
    Neg = 0x24,

    // E. Comparison (6)
    Eq = 0x25,
    Neq = 0x26,
    Lt = 0x27,
    Lte = 0x28,
    Gt = 0x29,
    Gte = 0x2A,

    // F. Logic & Bitwise (9)
    And = 0x2B,
    Or = 0x2C,
    Not = 0x2D,
    Band = 0x2E,
    Bor = 0x2F,
    Bxor = 0x30,
    Bnot = 0x31,
    Shl = 0x32,
    Shr = 0x33,

    // G. Collections, Records & Optionals (12)
    List = 0x34,
    Rec = 0x35,
    Dict = 0x36,
    Range = 0x37,
    GetK = 0x38,
    GetI = 0x39,
    OptGet = 0x3A,
    Coalesce = 0x3B,
    Len = 0x3C,
    Has = 0x3D,
    Push = 0x3E,
    Slice = 0x3F,
}

impl Opcode {
    pub const COUNT: usize = 64;

    pub const ALL: [Opcode; 64] = [
        Opcode::Use,
        Opcode::Export,
        Opcode::Type,
        Opcode::Def,
        Opcode::Fn,
        Opcode::Let,
        Opcode::Box,
        Opcode::Set,
        Opcode::SetK,
        Opcode::SetI,
        Opcode::Seq,
        Opcode::Call,
        Opcode::If,
        Opcode::Match,
        Opcode::For,
        Opcode::While,
        Opcode::Break,
        Opcode::Cont,
        Opcode::Ret,
        Opcode::Try,
        Opcode::Throw,
        Opcode::Defer,
        Opcode::None,
        Opcode::True,
        Opcode::False,
        Opcode::Num,
        Opcode::StrCat,
        Opcode::Say,
        Opcode::Out,
        Opcode::Add,
        Opcode::Sub,
        Opcode::Mul,
        Opcode::Div,
        Opcode::Idiv,
        Opcode::Mod,
        Opcode::Pow,
        Opcode::Neg,
        Opcode::Eq,
        Opcode::Neq,
        Opcode::Lt,
        Opcode::Lte,
        Opcode::Gt,
        Opcode::Gte,
        Opcode::And,
        Opcode::Or,
        Opcode::Not,
        Opcode::Band,
        Opcode::Bor,
        Opcode::Bxor,
        Opcode::Bnot,
        Opcode::Shl,
        Opcode::Shr,
        Opcode::List,
        Opcode::Rec,
        Opcode::Dict,
        Opcode::Range,
        Opcode::GetK,
        Opcode::GetI,
        Opcode::OptGet,
        Opcode::Coalesce,
        Opcode::Len,
        Opcode::Has,
        Opcode::Push,
        Opcode::Slice,
    ];

    #[inline]
    pub fn from_u8(byte: u8) -> Option<Self> {
        Self::ALL.get(byte as usize).copied()
    }

    #[inline]
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// True if this opcode is a top-level declaration rather than an expression opcode.
    #[inline]
    pub fn is_top_level(self) -> bool {
        matches!(
            self,
            Opcode::Use | Opcode::Export | Opcode::Type | Opcode::Def
        )
    }

    pub fn mnemonic(self) -> &'static str {
        match self {
            Opcode::Use => "<USE>",
            Opcode::Export => "<EXPORT>",
            Opcode::Type => "<TYPE>",
            Opcode::Def => "<DEF>",
            Opcode::Fn => "<FN>",
            Opcode::Let => "<LET>",
            Opcode::Box => "<BOX>",
            Opcode::Set => "<SET>",
            Opcode::SetK => "<SET_K>",
            Opcode::SetI => "<SET_I>",
            Opcode::Seq => "<SEQ>",
            Opcode::Call => "<CALL>",
            Opcode::If => "<IF>",
            Opcode::Match => "<MATCH>",
            Opcode::For => "<FOR>",
            Opcode::While => "<WHILE>",
            Opcode::Break => "<BREAK>",
            Opcode::Cont => "<CONT>",
            Opcode::Ret => "<RET>",
            Opcode::Try => "<TRY>",
            Opcode::Throw => "<THROW>",
            Opcode::Defer => "<DEFER>",
            Opcode::None => "<NONE>",
            Opcode::True => "<TRUE>",
            Opcode::False => "<FALSE>",
            Opcode::Num => "<NUM>",
            Opcode::StrCat => "<STR_CAT>",
            Opcode::Say => "<SAY>",
            Opcode::Out => "<OUT>",
            Opcode::Add => "<ADD>",
            Opcode::Sub => "<SUB>",
            Opcode::Mul => "<MUL>",
            Opcode::Div => "<DIV>",
            Opcode::Idiv => "<IDIV>",
            Opcode::Mod => "<MOD>",
            Opcode::Pow => "<POW>",
            Opcode::Neg => "<NEG>",
            Opcode::Eq => "<EQ>",
            Opcode::Neq => "<NEQ>",
            Opcode::Lt => "<LT>",
            Opcode::Lte => "<LTE>",
            Opcode::Gt => "<GT>",
            Opcode::Gte => "<GTE>",
            Opcode::And => "<AND>",
            Opcode::Or => "<OR>",
            Opcode::Not => "<NOT>",
            Opcode::Band => "<BAND>",
            Opcode::Bor => "<BOR>",
            Opcode::Bxor => "<BXOR>",
            Opcode::Bnot => "<BNOT>",
            Opcode::Shl => "<SHL>",
            Opcode::Shr => "<SHR>",
            Opcode::List => "<LIST>",
            Opcode::Rec => "<REC>",
            Opcode::Dict => "<DICT>",
            Opcode::Range => "<RANGE>",
            Opcode::GetK => "<GET_K>",
            Opcode::GetI => "<GET_I>",
            Opcode::OptGet => "<OPT_GET>",
            Opcode::Coalesce => "<COALESCE>",
            Opcode::Len => "<LEN>",
            Opcode::Has => "<HAS>",
            Opcode::Push => "<PUSH>",
            Opcode::Slice => "<SLICE>",
        }
    }

    pub fn from_mnemonic(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|op| op.mnemonic() == s)
    }
}

impl fmt::Display for Opcode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mnemonic())
    }
}
