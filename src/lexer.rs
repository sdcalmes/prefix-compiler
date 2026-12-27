//! Indentation-aware lexer for the English DSL, including `say` raw-text mode and string interpolation.

use std::fmt;

use crate::ir::Span;

#[derive(Debug, Clone, PartialEq)]
pub enum InterpPart {
    Literal(String),
    Ident(String),
    Expr(String, Span),
}

#[derive(Debug, Clone, PartialEq)]
pub enum LexKind {
    // Structural
    Newline,
    Indent,
    Dedent,
    Eof,

    // Literals & Identifiers
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    InterpStr(Vec<InterpPart>),

    // Keywords
    Use,
    Pub,
    Type,
    Fn,
    If,
    Elif,
    Else,
    Match,
    For,
    In,
    While,
    Break,
    Continue,
    Ret,
    Try,
    Catch,
    Fail,
    Defer,
    Say,
    Out,
    None,
    True,
    False,
    And,
    Or,
    Not,
    Band,
    Bor,
    Bxor,
    Bnot,
    Shl,
    Shr,
    Len,
    Dict,
    Extern,
    Const,

    // Operators & Punctuation
    Arrow,        // ->
    OptDot,       // ?.
    Coalesce,     // ??
    Question,     // ?
    DotDot,       // ..
    Pow,          // **
    Idiv,         // //
    EqEq,         // ==
    NotEq,        // !=
    LtEq,         // <=
    GtEq,         // >=
    PlusEq,       // +=
    MinusEq,      // -=
    StarEq,       // *=
    SlashEq,      // /=
    IdivEq,       // //=
    PercentEq,    // %=
    Plus,         // +
    Minus,        // -
    Star,         // *
    Slash,        // /
    Percent,      // %
    Lt,           // <
    Gt,           // >
    Eq,           // =
    Pipe,         // |
    Dot,          // .
    Colon,        // :
    Comma,        // ,
    LParen,       // (
    RParen,       // )
    LBracket,     // [
    RBracket,     // ]
    LBrace,       // {
    RBrace,       // }
    Underscore,   // _
}

impl LexKind {
    /// If this token is an identifier or keyword that can also be used as a field/key name, return its spelling.
    pub fn as_field_name(&self) -> Option<&str> {
        match self {
            LexKind::Ident(s) => Some(s.as_str()),
            LexKind::Use => Some("use"),
            LexKind::Pub => Some("pub"),
            LexKind::Type => Some("type"),
            LexKind::Fn => Some("fn"),
            LexKind::If => Some("if"),
            LexKind::Elif => Some("elif"),
            LexKind::Else => Some("else"),
            LexKind::Match => Some("match"),
            LexKind::For => Some("for"),
            LexKind::In => Some("in"),
            LexKind::While => Some("while"),
            LexKind::Break => Some("break"),
            LexKind::Continue => Some("continue"),
            LexKind::Ret => Some("ret"),
            LexKind::Try => Some("try"),
            LexKind::Catch => Some("catch"),
            LexKind::Fail => Some("fail"),
            LexKind::Defer => Some("defer"),
            LexKind::Say => Some("say"),
            LexKind::Out => Some("out"),
            LexKind::None => Some("none"),
            LexKind::True => Some("true"),
            LexKind::False => Some("false"),
            LexKind::And => Some("and"),
            LexKind::Or => Some("or"),
            LexKind::Not => Some("not"),
            LexKind::Band => Some("band"),
            LexKind::Bor => Some("bor"),
            LexKind::Bxor => Some("bxor"),
            LexKind::Bnot => Some("bnot"),
            LexKind::Shl => Some("shl"),
            LexKind::Shr => Some("shr"),
            LexKind::Len => Some("len"),
            LexKind::Dict => Some("dict"),
            LexKind::Extern => Some("extern"),
            LexKind::Const => Some("const"),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LexToken {
    pub kind: LexKind,
    pub span: Span,
    /// True if this token had zero whitespace/newlines separating it from the previous token.
    pub adjacent: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "lex error at {}:{}: {}",
            self.span.line, self.span.col, self.message
        )
    }
}

impl std::error::Error for LexError {}

pub fn lex(source: &str) -> Result<Vec<LexToken>, LexError> {
    Lexer::new(source).lex_all()
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
    indent_stack: Vec<usize>,
    bracket_depth: usize,
    at_line_start: bool,
    stmt_start: bool,
    had_ws_since_last: bool,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
            indent_stack: vec![0],
            bracket_depth: 0,
            at_line_start: true,
            stmt_start: true,
            had_ws_since_last: true,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn advance_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn advance_char(&mut self) -> Option<char> {
        let ch = self.src[self.pos..].chars().next()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn span_here(&self) -> Span {
        Span {
            offset: self.pos,
            len: 1,
            line: self.line,
            col: self.col,
        }
    }

    fn lex_all(&mut self) -> Result<Vec<LexToken>, LexError> {
        let mut out = Vec::new();

        while self.pos < self.bytes.len() {
            // Handle indentation at start of physical line when not inside brackets
            if self.at_line_start && self.bracket_depth == 0 {
                self.at_line_start = false;
                let line_start_pos = self.pos;
                let line_num = self.line;
                let mut indent = 0usize;
                while let Some(b) = self.peek() {
                    match b {
                        b' ' => {
                            indent += 1;
                            self.advance_byte();
                        }
                        b'\t' => {
                            indent += 4;
                            self.advance_byte();
                        }
                        b'\r' => {
                            self.advance_byte();
                        }
                        _ => break,
                    }
                }
                // Blank or comment-only line: skip without affecting indentation
                match self.peek() {
                    None => break,
                    Some(b'\n') => {
                        self.advance_byte();
                        self.at_line_start = true;
                        continue;
                    }
                    Some(b'#') => {
                        self.skip_comment();
                        if self.peek() == Some(b'\n') {
                            self.advance_byte();
                            self.at_line_start = true;
                        }
                        continue;
                    }
                    _ => {}
                }

                let cur_indent = *self.indent_stack.last().unwrap();
                let sp = Span {
                    offset: line_start_pos,
                    len: self.pos - line_start_pos,
                    line: line_num,
                    col: 1,
                };
                if indent > cur_indent {
                    self.indent_stack.push(indent);
                    out.push(LexToken {
                        kind: LexKind::Indent,
                        span: sp,
                        adjacent: false,
                    });
                } else if indent < cur_indent {
                    while let Some(&top) = self.indent_stack.last() {
                        if indent < top {
                            self.indent_stack.pop();
                            out.push(LexToken {
                                kind: LexKind::Dedent,
                                span: sp,
                                adjacent: false,
                            });
                        } else {
                            break;
                        }
                    }
                    if *self.indent_stack.last().unwrap() != indent {
                        return Err(LexError {
                            message: format!("inconsistent dedent to column {indent}"),
                            span: sp,
                        });
                    }
                }
                self.stmt_start = true;
                self.had_ws_since_last = true;
            }

            // Skip horizontal whitespace
            let mut saw_ws = false;
            while let Some(b) = self.peek() {
                if b == b' ' || b == b'\t' || b == b'\r' {
                    saw_ws = true;
                    self.advance_byte();
                } else {
                    break;
                }
            }
            if saw_ws {
                self.had_ws_since_last = true;
            }

            let Some(b) = self.peek() else {
                break;
            };

            // Comment
            if b == b'#' {
                self.skip_comment();
                continue;
            }

            // Newline
            if b == b'\n' {
                let sp = self.span_here();
                self.advance_byte();
                self.had_ws_since_last = true;
                if self.bracket_depth == 0 {
                    self.at_line_start = true;
                    self.stmt_start = true;
                    if !matches!(
                        out.last().map(|t| &t.kind),
                        None | Some(LexKind::Newline | LexKind::Indent | LexKind::Dedent)
                    ) {
                        out.push(LexToken {
                            kind: LexKind::Newline,
                            span: sp,
                            adjacent: false,
                        });
                    }
                }
                continue;
            }

            let adjacent = !self.had_ws_since_last;
            self.had_ws_since_last = false;
            let start_pos = self.pos;
            let start_line = self.line;
            let start_col = self.col;

            // String literal
            if b == b'"' {
                let kind = self.lex_quoted_string()?;
                let span = Span {
                    offset: start_pos,
                    len: self.pos - start_pos,
                    line: start_line,
                    col: start_col,
                };
                out.push(LexToken {
                    kind,
                    span,
                    adjacent,
                });
                self.stmt_start = false;
                continue;
            }

            // Number literal
            if b.is_ascii_digit() {
                let kind = self.lex_number()?;
                let span = Span {
                    offset: start_pos,
                    len: self.pos - start_pos,
                    line: start_line,
                    col: start_col,
                };
                out.push(LexToken {
                    kind,
                    span,
                    adjacent,
                });
                self.stmt_start = false;
                continue;
            }

            // Identifier or keyword
            if b.is_ascii_alphabetic() || b == b'_' {
                let ident = self.lex_ident();
                let span = Span {
                    offset: start_pos,
                    len: self.pos - start_pos,
                    line: start_line,
                    col: start_col,
                };

                // Special raw-text mode for `say <raw text until EOL>` at statement start
                if ident == "say"
                    && self.stmt_start
                    && matches!(self.peek(), Some(b' ' | b'\t'))
                {
                    out.push(LexToken {
                        kind: LexKind::Say,
                        span,
                        adjacent,
                    });
                    // Consume a single space/tab separator after `say`
                    self.advance_byte();
                    let raw_start = self.pos;
                    let raw_line = self.line;
                    let raw_col = self.col;
                    let raw_kind = self.lex_say_raw_text()?;
                    let raw_span = Span {
                        offset: raw_start,
                        len: self.pos - raw_start,
                        line: raw_line,
                        col: raw_col,
                    };
                    out.push(LexToken {
                        kind: raw_kind,
                        span: raw_span,
                        adjacent: false,
                    });
                    self.stmt_start = false;
                    continue;
                }

                let kind = keyword_or_ident(ident);
                let next_stmt_start = matches!(kind, LexKind::Defer);
                out.push(LexToken {
                    kind,
                    span,
                    adjacent,
                });
                self.stmt_start = next_stmt_start;
                continue;
            }

            // Operators & punctuation
            let kind = self.lex_punct()?;
            match kind {
                LexKind::LParen | LexKind::LBracket | LexKind::LBrace => {
                    self.bracket_depth += 1;
                }
                LexKind::RParen | LexKind::RBracket | LexKind::RBrace => {
                    self.bracket_depth = self.bracket_depth.saturating_sub(1);
                }
                _ => {}
            }
            let span = Span {
                offset: start_pos,
                len: self.pos - start_pos,
                line: start_line,
                col: start_col,
            };
            out.push(LexToken {
                kind,
                span,
                adjacent,
            });
            self.stmt_start = false;
        }

        // Flush trailing newline and pending dedents
        let eof_span = self.span_here();
        if !matches!(
            out.last().map(|t| &t.kind),
            None | Some(LexKind::Newline | LexKind::Indent | LexKind::Dedent)
        ) {
            out.push(LexToken {
                kind: LexKind::Newline,
                span: eof_span,
                adjacent: false,
            });
        }
        while self.indent_stack.len() > 1 {
            self.indent_stack.pop();
            out.push(LexToken {
                kind: LexKind::Dedent,
                span: eof_span,
                adjacent: false,
            });
        }
        out.push(LexToken {
            kind: LexKind::Eof,
            span: eof_span,
            adjacent: false,
        });
        Ok(out)
    }

    fn skip_comment(&mut self) {
        while let Some(b) = self.peek() {
            if b == b'\n' {
                break;
            }
            self.advance_byte();
        }
    }

    fn lex_ident(&mut self) -> String {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.advance_byte();
            } else {
                break;
            }
        }
        self.src[start..self.pos].to_string()
    }

    fn lex_number(&mut self) -> Result<LexKind, LexError> {
        let start = self.pos;
        let start_span = self.span_here();

        // Hex or binary prefix
        if self.peek() == Some(b'0') && matches!(self.peek_at(1), Some(b'x' | b'X' | b'b' | b'B')) {
            let radix_ch = self.peek_at(1).unwrap();
            let is_hex = radix_ch == b'x' || radix_ch == b'X';
            self.advance_byte();
            self.advance_byte();
            let digits_start = self.pos;
            while let Some(b) = self.peek() {
                let valid = if is_hex {
                    b.is_ascii_hexdigit() || b == b'_'
                } else {
                    b == b'0' || b == b'1' || b == b'_'
                };
                if valid {
                    self.advance_byte();
                } else {
                    break;
                }
            }
            if let Some(bad) = self.peek()
                && bad.is_ascii_alphanumeric()
            {
                let kind_name = if is_hex { "hex" } else { "binary" };
                return Err(LexError {
                    message: format!("invalid digit `{}` in {kind_name} literal", bad as char),
                    span: start_span,
                });
            }
            let raw = self.src[digits_start..self.pos].replace('_', "");
            if raw.is_empty() {
                let kind_name = if is_hex { "hex" } else { "binary" };
                return Err(LexError {
                    message: format!("empty {kind_name} integer literal"),
                    span: start_span,
                });
            }
            let radix = if is_hex { 16 } else { 2 };
            let v = u64::from_str_radix(&raw, radix).map_err(|e| LexError {
                message: format!("invalid integer literal: {e}"),
                span: start_span,
            })? as i64;
            return Ok(LexKind::Int(v));
        }

        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || b == b'_' {
                self.advance_byte();
            } else {
                break;
            }
        }

        let mut is_float = false;
        // Careful: do NOT consume `.` if it is `..` (range operator)!
        if self.peek() == Some(b'.')
            && self.peek_at(1) != Some(b'.')
            && self.peek_at(1).is_some_and(|c| c.is_ascii_digit())
        {
            is_float = true;
            self.advance_byte();
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() || b == b'_' {
                    self.advance_byte();
                } else {
                    break;
                }
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.advance_byte();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.advance_byte();
            }
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() || b == b'_' {
                    self.advance_byte();
                } else {
                    break;
                }
            }
        }

        let raw = self.src[start..self.pos].replace('_', "");
        if is_float {
            let v: f64 = raw.parse().map_err(|e| LexError {
                message: format!("invalid float literal `{raw}`: {e}"),
                span: start_span,
            })?;
            Ok(LexKind::Float(v))
        } else {
            let v: i64 = raw.parse().map_err(|e| LexError {
                message: format!("invalid int literal `{raw}`: {e}"),
                span: start_span,
            })?;
            Ok(LexKind::Int(v))
        }
    }

    fn lex_quoted_string(&mut self) -> Result<LexKind, LexError> {
        let start_span = self.span_here();
        self.advance_byte(); // opening `"`
        let mut parts: Vec<InterpPart> = Vec::new();
        let mut buf = String::new();
        let mut has_interp = false;

        while let Some(ch) = self.advance_char() {
            match ch {
                '"' => {
                    if !has_interp {
                        return Ok(LexKind::Str(buf));
                    }
                    if !buf.is_empty() {
                        parts.push(InterpPart::Literal(buf));
                    }
                    return Ok(LexKind::InterpStr(parts));
                }
                '\\' => {
                    let esc = self.advance_char().ok_or(LexError {
                        message: "unterminated escape in string".to_string(),
                        span: start_span,
                    })?;
                    match esc {
                        'n' => buf.push('\n'),
                        'r' => buf.push('\r'),
                        't' => buf.push('\t'),
                        '\\' => buf.push('\\'),
                        '"' => buf.push('"'),
                        '$' => buf.push('$'),
                        '{' => buf.push('{'),
                        other => {
                            buf.push('\\');
                            buf.push(other);
                        }
                    }
                }
                '$' => {
                    if self.peek() == Some(b'{') {
                        has_interp = true;
                        if !buf.is_empty() {
                            parts.push(InterpPart::Literal(std::mem::take(&mut buf)));
                        }
                        let (expr_src, sp) = self.scan_braced_interp()?;
                        parts.push(InterpPart::Expr(expr_src, sp));
                    } else if self
                        .peek()
                        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
                    {
                        has_interp = true;
                        if !buf.is_empty() {
                            parts.push(InterpPart::Literal(std::mem::take(&mut buf)));
                        }
                        let ident = self.lex_ident();
                        parts.push(InterpPart::Ident(ident));
                    } else {
                        buf.push('$');
                    }
                }
                other => buf.push(other),
            }
        }

        Err(LexError {
            message: "unterminated string literal".to_string(),
            span: start_span,
        })
    }

    fn lex_say_raw_text(&mut self) -> Result<LexKind, LexError> {
        let mut parts: Vec<InterpPart> = Vec::new();
        let mut buf = String::new();
        let mut has_interp = false;

        while let Some(b) = self.peek() {
            if b == b'\n' || b == b'\r' {
                break;
            }
            let ch = self.advance_char().unwrap();
            match ch {
                '\\' if self.peek() == Some(b'$') => {
                    self.advance_byte();
                    buf.push('$');
                }
                '$' => {
                    if self.peek() == Some(b'{') {
                        has_interp = true;
                        if !buf.is_empty() {
                            parts.push(InterpPart::Literal(std::mem::take(&mut buf)));
                        }
                        let (expr_src, sp) = self.scan_braced_interp()?;
                        parts.push(InterpPart::Expr(expr_src, sp));
                    } else if self
                        .peek()
                        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
                    {
                        has_interp = true;
                        if !buf.is_empty() {
                            parts.push(InterpPart::Literal(std::mem::take(&mut buf)));
                        }
                        let ident = self.lex_ident();
                        parts.push(InterpPart::Ident(ident));
                    } else {
                        buf.push('$');
                    }
                }
                other => buf.push(other),
            }
        }

        if !has_interp {
            Ok(LexKind::Str(buf))
        } else {
            if !buf.is_empty() {
                parts.push(InterpPart::Literal(buf));
            }
            Ok(LexKind::InterpStr(parts))
        }
    }

    fn scan_braced_interp(&mut self) -> Result<(String, Span), LexError> {
        let start_span = self.span_here();
        self.advance_byte(); // `{`
        let expr_start = self.pos;
        let mut depth = 1usize;
        let mut in_str = false;

        while let Some(ch) = self.advance_char() {
            if in_str {
                if ch == '\\' {
                    self.advance_char();
                } else if ch == '"' {
                    in_str = false;
                }
                continue;
            }
            match ch {
                '"' => in_str = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        let expr_end = self.pos - 1;
                        return Ok((
                            self.src[expr_start..expr_end].to_string(),
                            Span {
                                offset: expr_start,
                                len: expr_end - expr_start,
                                line: start_span.line,
                                col: start_span.col + 1,
                            },
                        ));
                    }
                }
                _ => {}
            }
        }
        Err(LexError {
            message: "unterminated `${...}` interpolation".to_string(),
            span: start_span,
        })
    }

    fn lex_punct(&mut self) -> Result<LexKind, LexError> {
        let sp = self.span_here();
        let b = self.advance_byte().unwrap();
        let next = self.peek();
        let next2 = self.peek_at(1);

        let kind = match (b, next, next2) {
            (b'/', Some(b'/'), Some(b'=')) => {
                self.advance_byte();
                self.advance_byte();
                LexKind::IdivEq
            }
            (b'-', Some(b'>'), _) => {
                self.advance_byte();
                LexKind::Arrow
            }
            (b'?', Some(b'.'), _) => {
                self.advance_byte();
                LexKind::OptDot
            }
            (b'?', Some(b'?'), _) => {
                self.advance_byte();
                LexKind::Coalesce
            }
            (b'.', Some(b'.'), _) => {
                self.advance_byte();
                LexKind::DotDot
            }
            (b'*', Some(b'*'), _) => {
                self.advance_byte();
                LexKind::Pow
            }
            (b'/', Some(b'/'), _) => {
                self.advance_byte();
                LexKind::Idiv
            }
            (b'=', Some(b'='), _) => {
                self.advance_byte();
                LexKind::EqEq
            }
            (b'!', Some(b'='), _) => {
                self.advance_byte();
                LexKind::NotEq
            }
            (b'<', Some(b'='), _) => {
                self.advance_byte();
                LexKind::LtEq
            }
            (b'>', Some(b'='), _) => {
                self.advance_byte();
                LexKind::GtEq
            }
            (b'+', Some(b'='), _) => {
                self.advance_byte();
                LexKind::PlusEq
            }
            (b'-', Some(b'='), _) => {
                self.advance_byte();
                LexKind::MinusEq
            }
            (b'*', Some(b'='), _) => {
                self.advance_byte();
                LexKind::StarEq
            }
            (b'/', Some(b'='), _) => {
                self.advance_byte();
                LexKind::SlashEq
            }
            (b'%', Some(b'='), _) => {
                self.advance_byte();
                LexKind::PercentEq
            }
            (b'+', _, _) => LexKind::Plus,
            (b'-', _, _) => LexKind::Minus,
            (b'*', _, _) => LexKind::Star,
            (b'/', _, _) => LexKind::Slash,
            (b'%', _, _) => LexKind::Percent,
            (b'<', _, _) => LexKind::Lt,
            (b'>', _, _) => LexKind::Gt,
            (b'=', _, _) => LexKind::Eq,
            (b'|', _, _) => LexKind::Pipe,
            (b'.', _, _) => LexKind::Dot,
            (b':', _, _) => LexKind::Colon,
            (b',', _, _) => LexKind::Comma,
            (b'(', _, _) => LexKind::LParen,
            (b')', _, _) => LexKind::RParen,
            (b'[', _, _) => LexKind::LBracket,
            (b']', _, _) => LexKind::RBracket,
            (b'{', _, _) => LexKind::LBrace,
            (b'}', _, _) => LexKind::RBrace,
            (b'?', _, _) => LexKind::Question,
            _ => {
                return Err(LexError {
                    message: format!("unexpected character `{}`", b as char),
                    span: sp,
                });
            }
        };
        Ok(kind)
    }
}

fn keyword_or_ident(s: String) -> LexKind {
    match s.as_str() {
        "_" => LexKind::Underscore,
        "use" => LexKind::Use,
        "pub" => LexKind::Pub,
        "type" => LexKind::Type,
        "fn" => LexKind::Fn,
        "if" => LexKind::If,
        "elif" => LexKind::Elif,
        "else" => LexKind::Else,
        "match" => LexKind::Match,
        "for" => LexKind::For,
        "in" => LexKind::In,
        "while" => LexKind::While,
        "break" => LexKind::Break,
        "continue" => LexKind::Continue,
        "ret" => LexKind::Ret,
        "try" => LexKind::Try,
        "catch" => LexKind::Catch,
        "fail" => LexKind::Fail,
        "defer" => LexKind::Defer,
        "say" => LexKind::Say,
        "out" => LexKind::Out,
        "none" => LexKind::None,
        "true" => LexKind::True,
        "false" => LexKind::False,
        "and" => LexKind::And,
        "or" => LexKind::Or,
        "not" => LexKind::Not,
        "band" => LexKind::Band,
        "bor" => LexKind::Bor,
        "bxor" => LexKind::Bxor,
        "bnot" => LexKind::Bnot,
        "shl" => LexKind::Shl,
        "shr" => LexKind::Shr,
        "len" => LexKind::Len,
        "dict" => LexKind::Dict,
        "extern" => LexKind::Extern,
        "const" => LexKind::Const,
        _ => LexKind::Ident(s),
    }
}
