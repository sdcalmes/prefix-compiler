//! Parsed AST for the human-readable English DSL.

use crate::ir::Span;

#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub items: Vec<TopItem>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TopItem {
    Use {
        module: String,
        span: Span,
    },
    TypeDecl {
        public: bool,
        name: String,
        fields: Vec<(String, String)>,
        span: Span,
    },
    ConstDecl {
        public: bool,
        name: String,
        value: Expr,
        span: Span,
    },
    FnDecl {
        public: bool,
        name: String,
        params: Vec<String>,
        body: Vec<Stmt>,
        span: Span,
    },
    ExternCrate {
        name: String,
        version: Option<String>,
        path: Option<String>,
        features: Vec<String>,
        span: Span,
    },
    ExternFn {
        name: String,
        rust_path: String,
        params: Vec<(String, String)>,
        ret: String,
        fallible: bool,
        span: Span,
    },
    Stmt(Stmt),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompoundOp {
    Add,
    Sub,
    Mul,
    Div,
    Idiv,
    Mod,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AssignTarget {
    Var(String),
    Field(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpMethod {
    Get,
    Post,
    Put,
    Del,
    Patch,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RouteDecl {
    pub method: HttpMethod,
    pub path: String,
    pub body_schema: Option<Vec<(String, String)>>,
    pub req_param: String,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StmtKind {
    /// `x = expr`, `obj.k = expr`, `col[i] = expr`
    Assign {
        target: AssignTarget,
        value: Expr,
    },
    /// `x += expr`, `obj.k += expr`, `col[i] += expr`
    CompoundAssign {
        target: AssignTarget,
        op: CompoundOp,
        value: Expr,
    },
    If {
        cond: Expr,
        then_body: Vec<Stmt>,
        elifs: Vec<(Expr, Vec<Stmt>)>,
        else_body: Option<Vec<Stmt>>,
    },
    Match {
        value: Expr,
        arms: Vec<(Pattern, Vec<Stmt>)>,
    },
    For {
        var: String,
        iter: Expr,
        body: Vec<Stmt>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Break,
    Continue,
    Return(Option<Expr>),
    Try {
        body: Vec<Stmt>,
        catch_var: String,
        handler: Vec<Stmt>,
    },
    Fail(Expr),
    Defer(Vec<Stmt>),
    Say(Expr),
    Out(Expr),
    Route(RouteDecl),
    Expr(Expr),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Pattern {
    Wildcard,
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    TypeName(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Idiv,
    Mod,
    Pow,
    Eq,
    Neq,
    Lt,
    Lte,
    Gt,
    Gte,
    And,
    Or,
    Band,
    Bor,
    Bxor,
    Shl,
    Shr,
    Range,
    Coalesce,
    Has,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
    Bnot,
    Len,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Interp(Vec<Expr>),
    Ident(String),
    List(Vec<Expr>),
    Rec(Vec<(String, Expr)>),
    Dict(Vec<(Expr, Expr)>),
    GetField(Box<Expr>, String),
    OptGetField(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Slice(Box<Expr>, Box<Expr>, Box<Expr>),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    /// `lhs | callee args...` (desugared during compilation, with `it` wrapping)
    Pipe {
        lhs: Box<Expr>,
        rhs_callee: Option<Box<Expr>>,
        rhs_args: Vec<Expr>,
    },
    /// Anonymous closure `fn p0 p1 -> body`
    Closure {
        params: Vec<String>,
        body: Vec<Stmt>,
    },
    /// Inline if-expression
    IfExpr {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    /// Block-form `try ... catch e ...` in expression position
    Try {
        body: Vec<Stmt>,
        catch_var: String,
        handler: Vec<Stmt>,
    },
    /// Block-form `match val ...` in expression position
    Match {
        value: Box<Expr>,
        arms: Vec<(Pattern, Vec<Stmt>)>,
    },
}
