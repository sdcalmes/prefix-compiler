//! Recursive-descent + precedence parser for the human-readable English DSL.

use std::fmt;

use crate::ast::{
    AssignTarget, BinOp, CompoundOp, Expr, ExprKind, HttpMethod, Pattern, Program, RouteDecl, Stmt,
    StmtKind, TopItem, UnaryOp,
};
use crate::ir::Span;
use crate::lexer::{InterpPart, LexKind, LexToken, lex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "parse error at {}:{}: {}",
            self.span.line, self.span.col, self.message
        )
    }
}

impl std::error::Error for ParseError {}

pub fn parse(source: &str) -> Result<Program, ParseError> {
    let tokens = lex(source).map_err(|e| ParseError {
        message: e.message,
        span: e.span,
    })?;
    Parser::new(tokens).parse_program()
}

pub fn parse_expr_str(source: &str) -> Result<Expr, ParseError> {
    let tokens = lex(source).map_err(|e| ParseError {
        message: e.message,
        span: e.span,
    })?;
    let mut p = Parser::new(tokens);
    p.skip_newlines();
    p.parse_expr_mode(SpaceCallMode::Full)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpaceCallMode {
    /// Full space-call syntax (`f a b`) in statements, parens, and pipe LHS.
    Full,
    /// Record-value syntax (`{plane: bytes.new 0}`): allows space-call args that cannot
    /// be shorthand field names or `key:` field starts.
    RecordValue,
    /// Space calls disabled (inside `[a b]` and parenthesized call args).
    None,
}

struct Parser {
    tokens: Vec<LexToken>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<LexToken>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn cur(&self) -> &LexToken {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().unwrap())
    }

    fn peek_kind(&self) -> &LexKind {
        &self.cur().kind
    }

    fn peek_at(&self, offset: usize) -> &LexKind {
        self.tokens
            .get(self.pos + offset)
            .map(|t| &t.kind)
            .unwrap_or(&LexKind::Eof)
    }

    fn span(&self) -> Span {
        self.cur().span
    }

    fn advance(&mut self) -> LexToken {
        let tok = self.cur().clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        tok
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek_kind(), LexKind::Newline) {
            self.advance();
        }
    }

    fn expect(&mut self, expected: &LexKind) -> Result<LexToken, ParseError> {
        if self.peek_kind() == expected {
            Ok(self.advance())
        } else {
            Err(ParseError {
                message: format!("expected {expected:?}, found {:?}", self.peek_kind()),
                span: self.span(),
            })
        }
    }

    fn expect_ident(&mut self) -> Result<String, ParseError> {
        match self.peek_kind().clone() {
            LexKind::Ident(name) => {
                self.advance();
                Ok(name)
            }
            other => Err(ParseError {
                message: format!("expected identifier, found {other:?}"),
                span: self.span(),
            }),
        }
    }

    fn expect_ident_or_discard(&mut self) -> Result<String, ParseError> {
        match self.peek_kind().clone() {
            LexKind::Ident(name) => {
                self.advance();
                Ok(name)
            }
            LexKind::Underscore => {
                self.advance();
                Ok("_".to_string())
            }
            other => Err(ParseError {
                message: format!("expected identifier or `_`, found {other:?}"),
                span: self.span(),
            }),
        }
    }

    fn expect_field_name(&mut self) -> Result<String, ParseError> {
        if let Some(name) = self.peek_kind().as_field_name() {
            let owned = name.to_string();
            self.advance();
            Ok(owned)
        } else {
            Err(ParseError {
                message: format!("expected field name, found {:?}", self.peek_kind()),
                span: self.span(),
            })
        }
    }

    fn parse_program(&mut self) -> Result<Program, ParseError> {
        let mut items = Vec::new();
        self.skip_newlines();
        while !matches!(self.peek_kind(), LexKind::Eof) {
            items.push(self.parse_top_item()?);
            self.skip_newlines();
        }
        Ok(Program { items })
    }

    fn parse_top_item(&mut self) -> Result<TopItem, ParseError> {
        match self.peek_kind() {
            LexKind::Use => self.parse_use(),
            LexKind::Extern => self.parse_extern(),
            LexKind::Pub => {
                let sp = self.span();
                self.advance();
                match self.peek_kind() {
                    LexKind::Fn => self.parse_fn_decl(true, sp),
                    LexKind::Type => self.parse_type_decl(true, sp),
                    LexKind::Const => self.parse_const_decl(true, sp),
                    other => Err(ParseError {
                        message: format!(
                            "expected `fn`, `type`, or `const` after `pub`, found {other:?}"
                        ),
                        span: self.span(),
                    }),
                }
            }
            LexKind::Const => {
                let sp = self.span();
                self.parse_const_decl(false, sp)
            }
            LexKind::Type => {
                let sp = self.span();
                self.parse_type_decl(false, sp)
            }
            LexKind::Fn if self.is_named_fn_decl() => {
                let sp = self.span();
                self.parse_fn_decl(false, sp)
            }
            LexKind::Ident(kw)
                if kw == "test"
                    && matches!(self.peek_at(1), LexKind::Str(_))
                    && matches!(self.peek_at(2), LexKind::Newline) =>
            {
                let sp = self.span();
                self.advance(); // consume `test`
                let desc = match self.advance().kind {
                    LexKind::Str(s) => s,
                    _ => unreachable!(),
                };
                let body = self.parse_block()?;
                Ok(TopItem::FnDecl {
                    public: false,
                    name: format!("test:{desc}"),
                    params: Vec::new(),
                    body,
                    span: sp,
                })
            }
            _ => Ok(TopItem::Stmt(self.parse_stmt()?)),
        }
    }

    fn parse_extern(&mut self) -> Result<TopItem, ParseError> {
        let sp = self.span();
        self.expect(&LexKind::Extern)?;
        match self.peek_kind() {
            LexKind::Fn => self.parse_extern_fn(sp),
            LexKind::Ident(kw) if kw == "crate" => self.parse_extern_crate(sp),
            other => Err(ParseError {
                message: format!("expected `crate` or `fn` after `extern`, found {other:?}"),
                span: self.span(),
            }),
        }
    }

    fn parse_extern_crate(&mut self, sp: Span) -> Result<TopItem, ParseError> {
        self.advance(); // consume `crate`
        let name = self.expect_field_name()?;
        let mut version: Option<String> = None;
        let mut path: Option<String> = None;
        let mut features: Vec<String> = Vec::new();

        match self.peek_kind().clone() {
            LexKind::Str(v) => {
                self.advance();
                version = Some(v);
            }
            LexKind::LBrace => {
                self.advance();
                while !matches!(self.peek_kind(), LexKind::RBrace | LexKind::Eof) {
                    let key = self.expect_field_name()?;
                    self.expect(&LexKind::Colon)?;
                    match key.as_str() {
                        "version" => match self.peek_kind().clone() {
                            LexKind::Str(s) => {
                                self.advance();
                                version = Some(s);
                            }
                            other => {
                                return Err(ParseError {
                                    message: format!("expected string for `version`, found {other:?}"),
                                    span: self.span(),
                                });
                            }
                        },
                        "path" => match self.peek_kind().clone() {
                            LexKind::Str(s) => {
                                self.advance();
                                path = Some(s);
                            }
                            other => {
                                return Err(ParseError {
                                    message: format!("expected string for `path`, found {other:?}"),
                                    span: self.span(),
                                });
                            }
                        },
                        "features" => {
                            self.expect(&LexKind::LBracket)?;
                            while !matches!(self.peek_kind(), LexKind::RBracket | LexKind::Eof) {
                                match self.peek_kind().clone() {
                                    LexKind::Str(s) => {
                                        self.advance();
                                        features.push(s);
                                    }
                                    other => {
                                        return Err(ParseError {
                                            message: format!(
                                                "expected string feature name, found {other:?}"
                                            ),
                                            span: self.span(),
                                        });
                                    }
                                }
                                if matches!(self.peek_kind(), LexKind::Comma) {
                                    self.advance();
                                }
                            }
                            self.expect(&LexKind::RBracket)?;
                        }
                        other => {
                            return Err(ParseError {
                                message: format!(
                                    "unknown `extern crate` option `{other}` (expected `version`, `path`, or `features`)"
                                ),
                                span: self.span(),
                            });
                        }
                    }
                    if matches!(self.peek_kind(), LexKind::Comma) {
                        self.advance();
                    }
                }
                self.expect(&LexKind::RBrace)?;
            }
            other => {
                return Err(ParseError {
                    message: format!(
                        "expected version string or `{{...}}` spec after `extern crate {name}`, found {other:?}"
                    ),
                    span: self.span(),
                });
            }
        }
        self.skip_newlines();
        Ok(TopItem::ExternCrate {
            name,
            version,
            path,
            features,
            span: sp,
        })
    }

    fn parse_extern_type_spec(&mut self) -> Result<String, ParseError> {
        let mut spec = self.expect_field_name()?;
        if matches!(self.peek_kind(), LexKind::Lt) {
            self.advance();
            let inner = self.expect_field_name()?;
            self.expect(&LexKind::Gt)?;
            spec.push('<');
            spec.push_str(&inner);
            spec.push('>');
        }
        Ok(spec)
    }

    fn parse_extern_fn(&mut self, sp: Span) -> Result<TopItem, ParseError> {
        self.expect(&LexKind::Fn)?;
        let mut name = self.expect_field_name()?;
        while matches!(self.peek_kind(), LexKind::Dot) {
            self.advance();
            name.push('.');
            name.push_str(&self.expect_field_name()?);
        }

        let mut params = Vec::new();
        self.expect(&LexKind::LParen)?;
        while !matches!(self.peek_kind(), LexKind::RParen | LexKind::Eof) {
            let pname = self.expect_field_name()?;
            self.expect(&LexKind::Colon)?;
            let pty = self.parse_extern_type_spec()?;
            params.push((pname, pty));
            if matches!(self.peek_kind(), LexKind::Comma) {
                self.advance();
            }
        }
        self.expect(&LexKind::RParen)?;

        let mut ret = "none".to_string();
        let mut fallible = false;
        if matches!(self.peek_kind(), LexKind::Arrow) {
            self.advance();
            ret = self.parse_extern_type_spec()?;
            if matches!(self.peek_kind(), LexKind::Question) {
                self.advance();
                fallible = true;
            }
        }

        let rust_path = if matches!(self.peek_kind(), LexKind::Ident(kw) if kw == "as") {
            self.advance();
            match self.peek_kind().clone() {
                LexKind::Str(s) => {
                    self.advance();
                    s
                }
                other => {
                    return Err(ParseError {
                        message: format!("expected Rust path string after `as`, found {other:?}"),
                        span: self.span(),
                    });
                }
            }
        } else {
            name.replace('.', "::")
        };

        self.skip_newlines();
        Ok(TopItem::ExternFn {
            name,
            rust_path,
            params,
            ret,
            fallible,
            span: sp,
        })
    }

    /// Distinguish `fn name p0 ...` (named declaration) from `fn p0 -> expr` (anonymous closure).
    fn is_named_fn_decl(&self) -> bool {
        // Scan ahead on current line: if we see `->` before Newline/Eof, it's an anonymous closure.
        if !matches!(self.peek_at(1), LexKind::Ident(_)) {
            return false;
        }
        let mut i = 1;
        loop {
            match self.peek_at(i) {
                LexKind::Arrow => return false,
                LexKind::Newline | LexKind::Eof | LexKind::Indent | LexKind::Dedent => return true,
                _ => i += 1,
            }
        }
    }

    fn parse_use(&mut self) -> Result<TopItem, ParseError> {
        let sp = self.span();
        self.expect(&LexKind::Use)?;
        let mut module = self.expect_ident()?;
        while matches!(self.peek_kind(), LexKind::Dot) {
            self.advance();
            module.push('.');
            module.push_str(&self.expect_field_name()?);
        }
        self.skip_newlines();
        Ok(TopItem::Use { module, span: sp })
    }

    fn parse_type_decl(&mut self, public: bool, sp: Span) -> Result<TopItem, ParseError> {
        self.expect(&LexKind::Type)?;
        let name = self.expect_ident()?;
        let fields = self.parse_schema_fields()?;
        self.skip_newlines();
        Ok(TopItem::TypeDecl {
            public,
            name,
            fields,
            span: sp,
        })
    }

    fn parse_const_decl(&mut self, public: bool, sp: Span) -> Result<TopItem, ParseError> {
        self.expect(&LexKind::Const)?;
        let name = self.expect_ident()?;
        self.expect(&LexKind::Eq)?;
        let value = self.parse_expr(true)?;
        self.consume_stmt_end();
        Ok(TopItem::ConstDecl {
            public,
            name,
            value,
            span: sp,
        })
    }

    fn parse_schema_fields(&mut self) -> Result<Vec<(String, String)>, ParseError> {
        self.expect(&LexKind::LBrace)?;
        let mut fields = Vec::new();
        while !matches!(self.peek_kind(), LexKind::RBrace | LexKind::Eof) {
            let key = self.expect_field_name()?;
            self.expect(&LexKind::Colon)?;
            let ty = self.expect_field_name()?;
            fields.push((key, ty));
            if matches!(self.peek_kind(), LexKind::Comma) {
                self.advance();
            }
        }
        self.expect(&LexKind::RBrace)?;
        Ok(fields)
    }

    fn parse_fn_decl(&mut self, public: bool, sp: Span) -> Result<TopItem, ParseError> {
        self.expect(&LexKind::Fn)?;
        let name = self.expect_ident()?;
        let mut params = Vec::new();
        // Support both `fn name p0 p1` and `fn name(p0, p1)`
        if matches!(self.peek_kind(), LexKind::LParen) {
            self.advance();
            while !matches!(self.peek_kind(), LexKind::RParen | LexKind::Eof) {
                params.push(self.expect_ident_or_discard()?);
                if matches!(self.peek_kind(), LexKind::Comma) {
                    self.advance();
                }
            }
            self.expect(&LexKind::RParen)?;
        } else {
            while matches!(self.peek_kind(), LexKind::Ident(_) | LexKind::Underscore) {
                params.push(self.expect_ident_or_discard()?);
            }
        }
        let body = self.parse_block()?;
        Ok(TopItem::FnDecl {
            public,
            name,
            params,
            body,
            span: sp,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, ParseError> {
        self.expect(&LexKind::Newline)?;
        self.skip_newlines();
        self.expect(&LexKind::Indent)?;
        let mut stmts = Vec::new();
        self.skip_newlines();
        while !matches!(self.peek_kind(), LexKind::Dedent | LexKind::Eof) {
            stmts.push(self.parse_stmt()?);
            self.skip_newlines();
        }
        if matches!(self.peek_kind(), LexKind::Dedent) {
            self.advance();
        }
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ParseError> {
        let sp = self.span();

        // Check declarative HTTP route: `get "/path" ...`, `post "/path" {..} req`, `put`, `del`
        if let Some(method) = self.peek_route_method() {
            return self.parse_route_stmt(method, sp);
        }

        let kind = match self.peek_kind() {
            LexKind::If => self.parse_if_stmt()?,
            LexKind::Match => self.parse_match_stmt()?,
            LexKind::For => self.parse_for_stmt()?,
            LexKind::While => self.parse_while_stmt()?,
            LexKind::Break => {
                self.advance();
                self.consume_stmt_end();
                StmtKind::Break
            }
            LexKind::Continue => {
                self.advance();
                self.consume_stmt_end();
                StmtKind::Continue
            }
            LexKind::Ret => {
                self.advance();
                let val = if matches!(
                    self.peek_kind(),
                    LexKind::Newline | LexKind::Dedent | LexKind::Eof
                ) {
                    None
                } else {
                    Some(self.parse_expr(true)?)
                };
                self.consume_stmt_end();
                StmtKind::Return(val)
            }
            LexKind::Try => self.parse_try_stmt()?,
            LexKind::Fail => {
                self.advance();
                let expr = self.parse_expr(true)?;
                self.consume_stmt_end();
                StmtKind::Fail(expr)
            }
            LexKind::Defer => {
                self.advance();
                let body = if matches!(self.peek_kind(), LexKind::Newline) {
                    self.parse_block()?
                } else {
                    vec![self.parse_stmt()?]
                };
                StmtKind::Defer(body)
            }
            LexKind::Say => {
                self.advance();
                let expr = self.parse_expr(true)?;
                self.consume_stmt_end();
                StmtKind::Say(expr)
            }
            LexKind::Out => {
                self.advance();
                let expr = self.parse_expr(true)?;
                self.consume_stmt_end();
                StmtKind::Out(expr)
            }
            LexKind::Underscore if matches!(self.peek_at(1), LexKind::Eq) => {
                self.advance();
                self.advance();
                let value = self.parse_expr(true)?;
                self.consume_stmt_end();
                StmtKind::Expr(value)
            }
            _ => {
                let expr = self.parse_expr(true)?;
                match self.peek_kind() {
                    LexKind::Eq => {
                        self.advance();
                        let target = expr_to_assign_target(expr)?;
                        let value = self.parse_expr(true)?;
                        self.consume_stmt_end();
                        StmtKind::Assign { target, value }
                    }
                    LexKind::PlusEq
                    | LexKind::MinusEq
                    | LexKind::StarEq
                    | LexKind::SlashEq
                    | LexKind::IdivEq
                    | LexKind::PercentEq => {
                        let op = match self.advance().kind {
                            LexKind::PlusEq => CompoundOp::Add,
                            LexKind::MinusEq => CompoundOp::Sub,
                            LexKind::StarEq => CompoundOp::Mul,
                            LexKind::SlashEq => CompoundOp::Div,
                            LexKind::IdivEq => CompoundOp::Idiv,
                            LexKind::PercentEq => CompoundOp::Mod,
                            _ => unreachable!(),
                        };
                        let target = expr_to_assign_target(expr)?;
                        let value = self.parse_expr(true)?;
                        self.consume_stmt_end();
                        StmtKind::CompoundAssign { target, op, value }
                    }
                    _ => {
                        self.consume_stmt_end();
                        StmtKind::Expr(expr)
                    }
                }
            }
        };

        Ok(Stmt { kind, span: sp })
    }

    fn consume_stmt_end(&mut self) {
        if matches!(self.peek_kind(), LexKind::Newline) {
            self.advance();
        }
    }

    fn peek_route_method(&self) -> Option<HttpMethod> {
        let method = match self.peek_kind() {
            LexKind::Ident(s) => match s.as_str() {
                "get" => HttpMethod::Get,
                "post" => HttpMethod::Post,
                "put" => HttpMethod::Put,
                "del" => HttpMethod::Del,
                "patch" => HttpMethod::Patch,
                _ => return None,
            },
            _ => return None,
        };
        if matches!(self.peek_at(1), LexKind::Str(_)) {
            Some(method)
        } else {
            None
        }
    }

    fn parse_route_stmt(&mut self, method: HttpMethod, sp: Span) -> Result<Stmt, ParseError> {
        self.advance(); // method keyword
        let path = match self.advance().kind {
            LexKind::Str(s) => s,
            other => {
                return Err(ParseError {
                    message: format!("expected route path string, found {other:?}"),
                    span: self.span(),
                });
            }
        };
        let body_schema = if matches!(self.peek_kind(), LexKind::LBrace) {
            Some(self.parse_schema_fields()?)
        } else {
            None
        };
        let req_param = self.expect_ident()?;
        let body = self.parse_block()?;
        Ok(Stmt {
            span: sp,
            kind: StmtKind::Route(RouteDecl {
                method,
                path,
                body_schema,
                req_param,
                body,
            }),
        })
    }

    fn parse_if_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect(&LexKind::If)?;
        let cond = self.parse_expr(true)?;
        let then_body = self.parse_block()?;
        let mut elifs = Vec::new();
        self.skip_newlines();
        while matches!(self.peek_kind(), LexKind::Elif) {
            self.advance();
            let c = self.parse_expr(true)?;
            let b = self.parse_block()?;
            elifs.push((c, b));
            self.skip_newlines();
        }
        let else_body = if matches!(self.peek_kind(), LexKind::Else) {
            self.advance();
            Some(self.parse_block()?)
        } else {
            None
        };
        Ok(StmtKind::If {
            cond,
            then_body,
            elifs,
            else_body,
        })
    }

    fn parse_match_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect(&LexKind::Match)?;
        let value = self.parse_expr(true)?;
        self.expect(&LexKind::Newline)?;
        self.skip_newlines();
        self.expect(&LexKind::Indent)?;
        let mut arms = Vec::new();
        self.skip_newlines();
        while !matches!(self.peek_kind(), LexKind::Dedent | LexKind::Eof) {
            let pat = self.parse_pattern()?;
            if matches!(self.peek_kind(), LexKind::Arrow | LexKind::Colon) {
                self.advance();
            }
            let body = if matches!(self.peek_kind(), LexKind::Newline) {
                self.parse_block()?
            } else {
                vec![self.parse_stmt()?]
            };
            arms.push((pat, body));
            self.skip_newlines();
        }
        if matches!(self.peek_kind(), LexKind::Dedent) {
            self.advance();
        }
        Ok(StmtKind::Match { value, arms })
    }

    fn parse_pattern(&mut self) -> Result<Pattern, ParseError> {
        match self.peek_kind().clone() {
            LexKind::Underscore => {
                self.advance();
                Ok(Pattern::Wildcard)
            }
            LexKind::None => {
                self.advance();
                Ok(Pattern::None)
            }
            LexKind::True => {
                self.advance();
                Ok(Pattern::Bool(true))
            }
            LexKind::False => {
                self.advance();
                Ok(Pattern::Bool(false))
            }
            LexKind::Int(v) => {
                self.advance();
                Ok(Pattern::Int(v))
            }
            LexKind::Float(v) => {
                self.advance();
                Ok(Pattern::Float(v))
            }
            LexKind::Minus => {
                self.advance();
                match self.advance().kind {
                    LexKind::Int(v) => Ok(Pattern::Int(-v)),
                    LexKind::Float(v) => Ok(Pattern::Float(-v)),
                    other => Err(ParseError {
                        message: format!("expected number after `-` in pattern, found {other:?}"),
                        span: self.span(),
                    }),
                }
            }
            LexKind::Str(s) => {
                self.advance();
                Ok(Pattern::Str(s))
            }
            LexKind::Ident(name) => {
                self.advance();
                Ok(Pattern::TypeName(name))
            }
            LexKind::Dict => {
                self.advance();
                Ok(Pattern::TypeName("dict".to_string()))
            }
            LexKind::Fn => {
                self.advance();
                Ok(Pattern::TypeName("fn".to_string()))
            }
            other => Err(ParseError {
                message: format!("invalid match pattern: {other:?}"),
                span: self.span(),
            }),
        }
    }

    fn parse_for_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect(&LexKind::For)?;
        let var = self.expect_ident_or_discard()?;
        self.expect(&LexKind::In)?;
        let iter = self.parse_expr(true)?;
        let body = self.parse_block()?;
        Ok(StmtKind::For { var, iter, body })
    }

    fn parse_while_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect(&LexKind::While)?;
        let cond = self.parse_expr(true)?;
        let body = self.parse_block()?;
        Ok(StmtKind::While { cond, body })
    }

    fn parse_try_stmt(&mut self) -> Result<StmtKind, ParseError> {
        self.expect(&LexKind::Try)?;
        let body = self.parse_block()?;
        self.skip_newlines();
        self.expect(&LexKind::Catch)?;
        let catch_var = if matches!(self.peek_kind(), LexKind::Ident(_)) {
            self.expect_ident()?
        } else if matches!(self.peek_kind(), LexKind::Underscore) {
            self.advance();
            "_err".to_string()
        } else {
            "_err".to_string()
        };
        let handler = self.parse_block()?;
        Ok(StmtKind::Try {
            body,
            catch_var,
            handler,
        })
    }

    // =========================================================================
    // Expression Parser
    // =========================================================================

    /// Parse an expression. `allow_space_call` enables juxtaposition calls like `f a b`;
    /// it is disabled inside whitespace-delimited lists `[a b]` and arg lists, while record
    /// values use `SpaceCallMode::RecordValue` so `{plane: bytes.new 0}` parses cleanly.
    fn parse_expr(&mut self, allow_space_call: bool) -> Result<Expr, ParseError> {
        let mode = if allow_space_call {
            SpaceCallMode::Full
        } else {
            SpaceCallMode::None
        };
        self.parse_expr_mode(mode)
    }

    fn parse_expr_mode(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        if matches!(self.peek_kind(), LexKind::Fn) {
            return self.parse_closure();
        }
        self.parse_pipe(mode)
    }

    fn parse_closure(&mut self) -> Result<Expr, ParseError> {
        let sp = self.span();
        self.expect(&LexKind::Fn)?;
        let mut params = Vec::new();
        while !matches!(self.peek_kind(), LexKind::Arrow | LexKind::Eof) {
            params.push(self.expect_ident_or_discard()?);
            if matches!(self.peek_kind(), LexKind::Comma) {
                self.advance();
            }
        }
        self.expect(&LexKind::Arrow)?;
        let body = if matches!(self.peek_kind(), LexKind::Newline) {
            self.parse_block()?
        } else {
            let expr = self.parse_expr(true)?;
            vec![Stmt {
                span: expr.span,
                kind: StmtKind::Expr(expr),
            }]
        };
        Ok(Expr {
            kind: ExprKind::Closure { params, body },
            span: sp,
        })
    }

    fn parse_pipe(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_coalesce(mode)?;
        while matches!(self.peek_kind(), LexKind::Pipe) {
            let sp = self.span();
            self.advance();
            // Inside pipe RHS:
            // - If RHS starts with `it`, treat the whole segment as an implicit lambda expression
            // - Otherwise parse callee (postfix) followed by zero or more full-precedence args
            //   (allowing `items | find it.id == id`, `xs | replace "a" "b"`, `xs | sum`, etc.)
            if matches!(self.peek_kind(), LexKind::Ident(s) if s == "it") {
                let expr = self.parse_coalesce(SpaceCallMode::None)?;
                lhs = Expr {
                    kind: ExprKind::Pipe {
                        lhs: Box::new(lhs),
                        rhs_callee: None,
                        rhs_args: vec![expr],
                    },
                    span: sp,
                };
            } else {
                let callee = self.parse_postfix()?;
                let mut args = Vec::new();
                // If callee was already a parenthesized call like `map(it * 2)`, unpack it
                let callee = match callee.kind {
                    ExprKind::Call {
                        callee: inner,
                        args: call_args,
                    } => {
                        args.extend(call_args);
                        *inner
                    }
                    _ => {
                        while self.can_start_pipe_arg() && !self.is_record_field_start() {
                            if matches!(self.peek_kind(), LexKind::Fn) {
                                args.push(self.parse_closure()?);
                                break;
                            } else {
                                args.push(self.parse_coalesce(SpaceCallMode::None)?);
                            }
                        }
                        callee
                    }
                };
                lhs = Expr {
                    kind: ExprKind::Pipe {
                        lhs: Box::new(lhs),
                        rhs_callee: Some(Box::new(callee)),
                        rhs_args: args,
                    },
                    span: sp,
                };
            }
        }
        Ok(lhs)
    }

    fn parse_coalesce(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_or(mode)?;
        while matches!(self.peek_kind(), LexKind::Coalesce) {
            let sp = self.span();
            self.advance();
            let rhs = self.parse_or(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(BinOp::Coalesce, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_or(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_and(mode)?;
        while matches!(self.peek_kind(), LexKind::Or) {
            let sp = self.span();
            self.advance();
            let rhs = self.parse_and(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(BinOp::Or, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_not(mode)?;
        while matches!(self.peek_kind(), LexKind::And) {
            let sp = self.span();
            self.advance();
            let rhs = self.parse_not(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(BinOp::And, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_not(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        if matches!(self.peek_kind(), LexKind::Not) {
            let sp = self.span();
            self.advance();
            let operand = self.parse_not(mode)?;
            return Ok(Expr {
                kind: ExprKind::Unary(UnaryOp::Not, Box::new(operand)),
                span: sp,
            });
        }
        self.parse_comparison(mode)
    }

    fn parse_comparison(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_bor(mode)?;
        loop {
            let sp = self.span();
            let op = match self.peek_kind() {
                LexKind::EqEq => BinOp::Eq,
                LexKind::NotEq => BinOp::Neq,
                LexKind::Lt => BinOp::Lt,
                LexKind::LtEq => BinOp::Lte,
                LexKind::Gt => BinOp::Gt,
                LexKind::GtEq => BinOp::Gte,
                LexKind::In => BinOp::Has,
                LexKind::Not if matches!(self.peek_at(1), LexKind::In) => {
                    self.advance();
                    self.advance();
                    let rhs = self.parse_bor(mode)?;
                    lhs = Expr {
                        kind: ExprKind::Unary(
                            UnaryOp::Not,
                            Box::new(Expr {
                                kind: ExprKind::Binary(BinOp::Has, Box::new(lhs), Box::new(rhs)),
                                span: sp,
                            }),
                        ),
                        span: sp,
                    };
                    continue;
                }
                _ => break,
            };
            self.advance();
            let rhs = self.parse_bor(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_bor(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_bxor(mode)?;
        while matches!(self.peek_kind(), LexKind::Bor) {
            let sp = self.span();
            self.advance();
            let rhs = self.parse_bxor(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(BinOp::Bor, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_bxor(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_band(mode)?;
        while matches!(self.peek_kind(), LexKind::Bxor) {
            let sp = self.span();
            self.advance();
            let rhs = self.parse_band(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(BinOp::Bxor, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_band(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_shift(mode)?;
        while matches!(self.peek_kind(), LexKind::Band) {
            let sp = self.span();
            self.advance();
            let rhs = self.parse_shift(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(BinOp::Band, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_range(mode)?;
        loop {
            let sp = self.span();
            let op = match self.peek_kind() {
                LexKind::Shl => BinOp::Shl,
                LexKind::Shr => BinOp::Shr,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_range(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_range(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let lhs = self.parse_additive(mode)?;
        if matches!(self.peek_kind(), LexKind::DotDot) {
            let sp = self.span();
            self.advance();
            let rhs = self.parse_additive(mode)?;
            return Ok(Expr {
                kind: ExprKind::Binary(BinOp::Range, Box::new(lhs), Box::new(rhs)),
                span: sp,
            });
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_multiplicative(mode)?;
        loop {
            let sp = self.span();
            let op = match self.peek_kind() {
                LexKind::Plus => BinOp::Add,
                LexKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_multiplicative(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary(mode)?;
        loop {
            let sp = self.span();
            let op = match self.peek_kind() {
                LexKind::Star => BinOp::Mul,
                LexKind::Slash => BinOp::Div,
                LexKind::Idiv => BinOp::Idiv,
                LexKind::Percent => BinOp::Mod,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_unary(mode)?;
            lhs = Expr {
                kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)),
                span: sp,
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let sp = self.span();
        match self.peek_kind() {
            LexKind::Minus => {
                self.advance();
                let operand = self.parse_unary(mode)?;
                // Fold negative numeric literals directly so `-5` emits `<NUM> <I-> <ARITY:1> 5`
                match operand.kind {
                    ExprKind::Int(v) => Ok(Expr {
                        kind: ExprKind::Int(-v),
                        span: sp,
                    }),
                    ExprKind::Float(v) => Ok(Expr {
                        kind: ExprKind::Float(-v),
                        span: sp,
                    }),
                    _ => Ok(Expr {
                        kind: ExprKind::Unary(UnaryOp::Neg, Box::new(operand)),
                        span: sp,
                    }),
                }
            }
            LexKind::Bnot => {
                self.advance();
                let operand = self.parse_unary(mode)?;
                Ok(Expr {
                    kind: ExprKind::Unary(UnaryOp::Bnot, Box::new(operand)),
                    span: sp,
                })
            }
            LexKind::Len => {
                self.advance();
                let operand = self.parse_postfix()?;
                Ok(Expr {
                    kind: ExprKind::Unary(UnaryOp::Len, Box::new(operand)),
                    span: sp,
                })
            }
            _ => self.parse_pow(mode),
        }
    }

    fn parse_pow(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let base = self.parse_call_or_postfix(mode)?;
        if matches!(self.peek_kind(), LexKind::Pow) {
            let sp = self.span();
            self.advance();
            let exp = self.parse_unary(mode)?;
            return Ok(Expr {
                kind: ExprKind::Binary(BinOp::Pow, Box::new(base), Box::new(exp)),
                span: sp,
            });
        }
        Ok(base)
    }

    fn parse_call_or_postfix(&mut self, mode: SpaceCallMode) -> Result<Expr, ParseError> {
        let expr = self.parse_postfix()?;
        if mode == SpaceCallMode::None || !is_space_callable(&expr.kind) {
            return Ok(expr);
        }

        // Check if followed on the same line by one or more space-separated argument atoms
        if !self.can_start_space_arg_in_mode(mode) {
            return Ok(expr);
        }

        let sp = expr.span;
        let mut args = Vec::new();
        while self.can_start_space_arg_in_mode(mode) {
            if matches!(self.peek_kind(), LexKind::Fn) {
                args.push(self.parse_closure()?);
                break;
            } else {
                args.push(self.parse_postfix()?);
            }
        }
        Ok(Expr {
            kind: ExprKind::Call {
                callee: Box::new(expr),
                args,
            },
            span: sp,
        })
    }

    fn can_start_space_arg_in_mode(&self, mode: SpaceCallMode) -> bool {
        match mode {
            SpaceCallMode::None => false,
            SpaceCallMode::Full => self.can_start_space_arg(),
            SpaceCallMode::RecordValue => {
                !self.is_record_field_start()
                    && matches!(
                        self.peek_kind(),
                        LexKind::Int(_)
                            | LexKind::Float(_)
                            | LexKind::Str(_)
                            | LexKind::InterpStr(_)
                            | LexKind::None
                            | LexKind::True
                            | LexKind::False
                            | LexKind::LBracket
                            | LexKind::LBrace
                            | LexKind::Dict
                            | LexKind::LParen
                            | LexKind::Fn
                    )
            }
        }
    }

    fn can_start_space_arg(&self) -> bool {
        matches!(
            self.peek_kind(),
            LexKind::Ident(_)
                | LexKind::Int(_)
                | LexKind::Float(_)
                | LexKind::Str(_)
                | LexKind::InterpStr(_)
                | LexKind::None
                | LexKind::True
                | LexKind::False
                | LexKind::LBracket
                | LexKind::LBrace
                | LexKind::Dict
                | LexKind::LParen
                | LexKind::Fn
        )
    }

    fn can_start_pipe_arg(&self) -> bool {
        self.can_start_space_arg()
            || matches!(
                self.peek_kind(),
                LexKind::Not | LexKind::Bnot | LexKind::Len | LexKind::Minus
            )
    }

    fn is_record_field_start(&self) -> bool {
        self.peek_kind().as_field_name().is_some() && matches!(self.peek_at(1), LexKind::Colon)
    }

    fn parse_postfix(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_atom()?;
        loop {
            match self.peek_kind() {
                LexKind::Dot => {
                    let sp = self.span();
                    self.advance();
                    let field = self.expect_field_name()?;
                    expr = Expr {
                        kind: ExprKind::GetField(Box::new(expr), field),
                        span: sp,
                    };
                }
                LexKind::OptDot => {
                    let sp = self.span();
                    self.advance();
                    let field = self.expect_field_name()?;
                    expr = Expr {
                        kind: ExprKind::OptGetField(Box::new(expr), field),
                        span: sp,
                    };
                }
                LexKind::LBracket if self.cur().adjacent => {
                    let sp = self.span();
                    self.advance();
                    let first = self.parse_expr(true)?;
                    // Check if `first` was parsed as a Range (`a..b`) -> `<SLICE>`
                    expr = match first.kind {
                        ExprKind::Binary(BinOp::Range, start, end) => Expr {
                            kind: ExprKind::Slice(Box::new(expr), start, end),
                            span: sp,
                        },
                        _ => Expr {
                            kind: ExprKind::Index(Box::new(expr), Box::new(first)),
                            span: sp,
                        },
                    };
                    self.expect(&LexKind::RBracket)?;
                }
                LexKind::LParen if self.cur().adjacent => {
                    let sp = self.span();
                    self.advance();
                    let mut args = Vec::new();
                    while !matches!(self.peek_kind(), LexKind::RParen | LexKind::Eof) {
                        args.push(self.parse_expr(false)?);
                        if matches!(self.peek_kind(), LexKind::Comma) {
                            self.advance();
                        }
                    }
                    self.expect(&LexKind::RParen)?;
                    expr = Expr {
                        kind: ExprKind::Call {
                            callee: Box::new(expr),
                            args,
                        },
                        span: sp,
                    };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_atom(&mut self) -> Result<Expr, ParseError> {
        let sp = self.span();
        match self.peek_kind().clone() {
            LexKind::None => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::None,
                    span: sp,
                })
            }
            LexKind::True => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(true),
                    span: sp,
                })
            }
            LexKind::False => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(false),
                    span: sp,
                })
            }
            LexKind::Int(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Int(v),
                    span: sp,
                })
            }
            LexKind::Float(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Float(v),
                    span: sp,
                })
            }
            LexKind::Str(s) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Str(s),
                    span: sp,
                })
            }
            LexKind::InterpStr(parts) => {
                self.advance();
                let mut exprs = Vec::with_capacity(parts.len());
                for part in parts {
                    match part {
                        InterpPart::Literal(s) => exprs.push(Expr {
                            kind: ExprKind::Str(s),
                            span: sp,
                        }),
                        InterpPart::Ident(name) => exprs.push(Expr {
                            kind: ExprKind::Ident(name),
                            span: sp,
                        }),
                        InterpPart::Expr(src, esp) => {
                            let parsed = parse_expr_str(&src).map_err(|mut e| {
                                e.span = esp;
                                e
                            })?;
                            exprs.push(parsed);
                        }
                    }
                }
                Ok(Expr {
                    kind: ExprKind::Interp(exprs),
                    span: sp,
                })
            }
            LexKind::Ident(name) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Ident(name),
                    span: sp,
                })
            }
            LexKind::LParen => {
                self.advance();
                let inner = self.parse_expr(true)?;
                self.expect(&LexKind::RParen)?;
                Ok(inner)
            }
            LexKind::LBracket => {
                self.advance();
                let mut items = Vec::new();
                while !matches!(self.peek_kind(), LexKind::RBracket | LexKind::Eof) {
                    items.push(self.parse_expr(false)?);
                    if matches!(self.peek_kind(), LexKind::Comma) {
                        self.advance();
                    }
                }
                self.expect(&LexKind::RBracket)?;
                Ok(Expr {
                    kind: ExprKind::List(items),
                    span: sp,
                })
            }
            LexKind::LBrace => {
                self.advance();
                let mut fields = Vec::new();
                while !matches!(self.peek_kind(), LexKind::RBrace | LexKind::Eof) {
                    let key_sp = self.span();
                    let key = self.expect_field_name()?;
                    let val = if matches!(self.peek_kind(), LexKind::Colon) {
                        self.advance();
                        self.parse_expr_mode(SpaceCallMode::RecordValue)?
                    } else {
                        // Shorthand `{name}` -> `{name: name}`
                        Expr {
                            kind: ExprKind::Ident(key.clone()),
                            span: key_sp,
                        }
                    };
                    fields.push((key, val));
                    if matches!(self.peek_kind(), LexKind::Comma) {
                        self.advance();
                    }
                }
                self.expect(&LexKind::RBrace)?;
                Ok(Expr {
                    kind: ExprKind::Rec(fields),
                    span: sp,
                })
            }
            LexKind::Type => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Ident("type".to_string()),
                    span: sp,
                })
            }
            LexKind::Dict => {
                self.advance();
                if !matches!(self.peek_kind(), LexKind::LBrace) {
                    return Ok(Expr {
                        kind: ExprKind::Ident("dict".to_string()),
                        span: sp,
                    });
                }
                self.expect(&LexKind::LBrace)?;
                let mut entries = Vec::new();
                while !matches!(self.peek_kind(), LexKind::RBrace | LexKind::Eof) {
                    let k = self.parse_expr(false)?;
                    self.expect(&LexKind::Colon)?;
                    let v = self.parse_expr(false)?;
                    entries.push((k, v));
                    if matches!(self.peek_kind(), LexKind::Comma) {
                        self.advance();
                    }
                }
                self.expect(&LexKind::RBrace)?;
                Ok(Expr {
                    kind: ExprKind::Dict(entries),
                    span: sp,
                })
            }
            LexKind::If => {
                self.advance();
                let cond = self.parse_expr(true)?;
                let then_expr = self.parse_expr(true)?;
                self.expect(&LexKind::Else)?;
                let else_expr = self.parse_expr(true)?;
                Ok(Expr {
                    kind: ExprKind::IfExpr {
                        cond: Box::new(cond),
                        then_expr: Box::new(then_expr),
                        else_expr: Box::new(else_expr),
                    },
                    span: sp,
                })
            }
            LexKind::Try => {
                let StmtKind::Try {
                    body,
                    catch_var,
                    handler,
                } = self.parse_try_stmt()?
                else {
                    unreachable!();
                };
                Ok(Expr {
                    kind: ExprKind::Try {
                        body,
                        catch_var,
                        handler,
                    },
                    span: sp,
                })
            }
            LexKind::Match => {
                let StmtKind::Match { value, arms } = self.parse_match_stmt()? else {
                    unreachable!();
                };
                Ok(Expr {
                    kind: ExprKind::Match {
                        value: Box::new(value),
                        arms,
                    },
                    span: sp,
                })
            }
            other => Err(ParseError {
                message: format!("expected expression, found {other:?}"),
                span: sp,
            }),
        }
    }
}

fn is_space_callable(kind: &ExprKind) -> bool {
    matches!(
        kind,
        ExprKind::Ident(_) | ExprKind::GetField(_, _) | ExprKind::Index(_, _)
    )
}

fn expr_to_assign_target(expr: Expr) -> Result<AssignTarget, ParseError> {
    match expr.kind {
        ExprKind::Ident(name) => Ok(AssignTarget::Var(name)),
        ExprKind::GetField(obj, field) => Ok(AssignTarget::Field(obj, field)),
        ExprKind::Index(col, idx) => Ok(AssignTarget::Index(col, idx)),
        _ => Err(ParseError {
            message: "invalid assignment target".to_string(),
            span: expr.span,
        }),
    }
}
