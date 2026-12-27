//! Structured diagnostics, `.plang`-specific fix-it hints, static linter (`check` / `lint`),
//! and performance lint rules (`check --perf`).

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

use crate::ast::{
    AssignTarget, BinOp, Expr, ExprKind, Pattern, Program, RouteDecl, Stmt, StmtKind, TopItem,
};
use crate::docgen::{INTRINSIC_DOCS, lookup_intrinsic_doc};
use crate::intrinsics::{INTRINSIC_NAMESPACES, is_ext_intrinsic, lookup_intrinsic};
use crate::ir::Span;
use crate::json_util::{json_opt_str, json_str};
use crate::parser::parse;
use crate::vm::StackFrame;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
    Info,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Info => "info",
        }
    }
}

/// Machine-readable and human-renderable diagnostic entry.
#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub file: Option<String>,
    pub line: usize,
    pub col: usize,
    pub severity: Severity,
    pub code: String,
    pub message: String,
    pub hint: Option<String>,
    pub stack: Vec<StackFrame>,
}

impl Diagnostic {
    pub fn new(
        file: Option<String>,
        span: Span,
        severity: Severity,
        code: impl Into<String>,
        message: impl Into<String>,
        hint: Option<String>,
    ) -> Self {
        Self {
            file,
            line: span.line,
            col: span.col,
            severity,
            code: code.into(),
            message: message.into(),
            hint,
            stack: Vec::new(),
        }
    }

    pub fn format_text(&self, source: Option<&str>) -> String {
        let mut out = String::new();
        let file = self.file.as_deref().unwrap_or("<input>");
        if self.line > 0 {
            let _ = writeln!(
                out,
                "{file}:{}:{}: {}[{}]: {}",
                self.line,
                self.col,
                self.severity.as_str(),
                self.code,
                self.message
            );
            if let Some(src) = source
                && let Some(line_str) = src.lines().nth(self.line - 1)
            {
                let _ = writeln!(out, "  {:>4} | {line_str}", self.line);
                let pad = self.col.saturating_sub(1);
                let _ = writeln!(out, "       | {}^", " ".repeat(pad));
            }
        } else {
            let _ = writeln!(
                out,
                "{}[{}]: {}",
                self.severity.as_str(),
                self.code,
                self.message
            );
        }
        if let Some(ref hint) = self.hint {
            let _ = writeln!(out, "  hint: {hint}");
        }
        if !self.stack.is_empty() {
            out.push_str("  stack trace:\n");
            for frame in &self.stack {
                if frame.span.line > 0 {
                    let _ = writeln!(
                        out,
                        "    at {} ({file}:{}:{})",
                        frame.fn_name, frame.span.line, frame.span.col
                    );
                } else {
                    let _ = writeln!(out, "    at {}", frame.fn_name);
                }
            }
        }
        out.trim_end().to_string()
    }

    pub fn to_json(&self) -> String {
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"file\":{},\"line\":{},\"col\":{},\"severity\":{},\"code\":{},\"message\":{},\"hint\":{}",
            json_opt_str(self.file.as_deref()),
            self.line,
            self.col,
            json_str(self.severity.as_str()),
            json_str(&self.code),
            json_str(&self.message),
            json_opt_str(self.hint.as_deref())
        );
        if !self.stack.is_empty() {
            out.push_str(",\"stack\":[");
            for (i, f) in self.stack.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"fn\":{},\"file\":{},\"line\":{},\"col\":{}}}",
                    json_str(&f.fn_name),
                    json_opt_str(self.file.as_deref()),
                    f.span.line,
                    f.span.col
                );
            }
            out.push(']');
        }
        out.push('}');
        out
    }
}

pub fn diagnostics_to_json_array(diags: &[Diagnostic]) -> String {
    let mut out = String::from("[");
    for (i, d) in diags.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&d.to_json());
    }
    out.push(']');
    out
}

/// Produce a `.plang`-specific hint for a compile or parse error message.
pub fn compile_error_hint(message: &str) -> Option<String> {
    if let Some(rest) = message.strip_prefix("unbound identifier `")
        && let Some(name) = rest.strip_suffix('`')
    {
        if name == "null" || name == "nil" {
            return Some("use `none` instead of `null`/`nil` in .plang".to_string());
        }
        if name == "print" || name == "println" {
            return Some("use `out expr` to print values or `say Hello $name!` for raw text".to_string());
        }
        if name == "return" {
            return Some("use `ret expr` for early return in .plang".to_string());
        }
        if name == "throw" || name == "raise" {
            return Some("use `fail expr` to raise a catchable fault in .plang".to_string());
        }
        if name == "push" || name == "append" {
            return Some("use method syntax `xs.push v` to append to a list or bytes buffer".to_string());
        }
        if let Some(best) = suggest_similar_intrinsic(name) {
            return Some(format!("did you mean stdlib intrinsic `{best}`? Run `prefix-compiler doc {best}` for usage"));
        }
    }
    if message.contains("expected `->`") || message.contains("Arrow") {
        return Some("closures use `fn x -> expr` (and must be comma-separated inside `[...]`)".to_string());
    }
    if message.contains("expected expression, found Eq") {
        return Some("you may be trying to assign to a reserved keyword (like `len`); rename the variable".to_string());
    }
    None
}

fn suggest_similar_intrinsic(name: &str) -> Option<&'static str> {
    let mut best: Option<(&'static str, usize)> = None;
    for doc in INTRINSIC_DOCS {
        let d = levenshtein(name, doc.name);
        if d <= 2 && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((doc.name, d));
        }
    }
    best.map(|(n, _)| n)
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

// =============================================================================
// Static & Performance Linter
// =============================================================================

#[derive(Debug, Clone, Copy, Default)]
pub struct LintOptions {
    /// Enable performance lint rules (`P001`–`P004`, `--perf`).
    pub perf: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StaticType {
    Unknown,
    Int,
    Flt,
    Str,
    Bool,
    None,
    List,
    ListOfInt,
    Rec(Option<String>), // Optional matched schema name
    Dict,
    Bytes,
    Set,
    Fn,
}

impl StaticType {
    fn from_schema_type(name: &str) -> Self {
        match name {
            "int" => StaticType::Int,
            "flt" | "float" => StaticType::Flt,
            "str" => StaticType::Str,
            "bool" => StaticType::Bool,
            "none" => StaticType::None,
            "list" => StaticType::List,
            "rec" => StaticType::Rec(None),
            "dict" => StaticType::Dict,
            "bytes" => StaticType::Bytes,
            "set" => StaticType::Set,
            "fn" => StaticType::Fn,
            "any" => StaticType::Unknown,
            other => StaticType::Rec(Some(other.to_string())),
        }
    }

    fn is_numeric(&self) -> bool {
        matches!(self, StaticType::Int | StaticType::Flt)
    }

    fn label(&self) -> &'static str {
        match self {
            StaticType::Unknown => "any",
            StaticType::Int => "int",
            StaticType::Flt => "flt",
            StaticType::Str => "str",
            StaticType::Bool => "bool",
            StaticType::None => "none",
            StaticType::List | StaticType::ListOfInt => "list",
            StaticType::Rec(_) => "rec",
            StaticType::Dict => "dict",
            StaticType::Bytes => "bytes",
            StaticType::Set => "set",
            StaticType::Fn => "fn",
        }
    }
}

/// Parse and statically lint a `.plang` source string.
pub fn lint_source(
    source: &str,
    file: Option<&str>,
    opts: LintOptions,
) -> Result<Vec<Diagnostic>, Box<Diagnostic>> {
    let prog = parse(source).map_err(|e| {
        let hint = compile_error_hint(&e.message);
        Box::new(Diagnostic::new(
            file.map(str::to_string),
            e.span,
            Severity::Error,
            "E_PARSE",
            e.message,
            hint,
        ))
    })?;
    Ok(lint_program(&prog, source, file, None, opts))
}

/// Parse and statically lint a `.plang` file from disk (including resolving sibling module signatures).
pub fn lint_file(path: &Path, opts: LintOptions) -> Result<Vec<Diagnostic>, Box<Diagnostic>> {
    let file_str = path.to_string_lossy().into_owned();
    let src = std::fs::read_to_string(path).map_err(|e| {
        Box::new(Diagnostic::new(
            Some(file_str.clone()),
            Span::default(),
            Severity::Error,
            "E_IO",
            format!("failed to read `{file_str}`: {e}"),
            None,
        ))
    })?;
    let prog = parse(&src).map_err(|e| {
        let hint = compile_error_hint(&e.message);
        Box::new(Diagnostic::new(
            Some(file_str.clone()),
            e.span,
            Severity::Error,
            "E_PARSE",
            e.message,
            hint,
        ))
    })?;
    Ok(lint_program(&prog, &src, Some(&file_str), path.parent(), opts))
}

/// Lint a parsed `Program` AST.
pub fn lint_program(
    program: &Program,
    source: &str,
    file: Option<&str>,
    base_dir: Option<&Path>,
    opts: LintOptions,
) -> Vec<Diagnostic> {
    let mut linter = Linter {
        source,
        file: file.map(str::to_string),
        opts,
        diags: Vec::new(),
        user_fns: HashMap::new(),
        extern_fns: HashMap::new(),
        imported_fns: HashMap::new(),
        user_consts: HashMap::new(),
        imported_consts: HashSet::new(),
        type_schemas: HashMap::new(),
        imports: Vec::new(),
        used_imports: HashSet::new(),
        loop_depth: 0,
        byte_buf_warned: HashSet::new(),
    };
    linter.collect_declarations(program, base_dir);
    linter.check_program(program);
    linter.check_unused_imports();
    linter.diags
}

struct Scope {
    /// Variable name -> (binding span, inferred type, was_read, is_param)
    vars: HashMap<String, VarInfo>,
    /// Variables bound to a known record schema (e.g., `req.json` inside route or matched var)
    field_schemas: HashMap<String, Vec<(String, String)>>,
}

#[derive(Debug, Clone)]
struct VarInfo {
    span: Span,
    ty: StaticType,
    read: bool,
    is_param: bool,
    /// True if initialized with `[0, ...]` or `[]` and used for numeric/byte operations.
    is_int_list_buf: bool,
}

struct Linter<'a> {
    source: &'a str,
    file: Option<String>,
    opts: LintOptions,
    diags: Vec<Diagnostic>,
    /// User-defined functions in this file: name -> param count
    user_fns: HashMap<String, usize>,
    /// Declared extern fns: name -> param count
    extern_fns: HashMap<String, usize>,
    /// Imported local module public fns: "alias.fn" -> param count
    imported_fns: HashMap<String, usize>,
    /// Module-level `const` declarations in this file: name -> inferred type
    user_consts: HashMap<String, StaticType>,
    /// Imported local module public constants: "alias.CONST"
    imported_consts: HashSet<String>,
    /// Declared type schemas: name -> fields
    type_schemas: HashMap<String, Vec<(String, String)>>,
    /// Top-level `use` imports: (alias, full_module, span)
    imports: Vec<(String, String, Span)>,
    used_imports: HashSet<String>,
    loop_depth: usize,
    byte_buf_warned: HashSet<String>,
}

impl<'a> Linter<'a> {
    fn emit(
        &mut self,
        span: Span,
        severity: Severity,
        code: &str,
        message: impl Into<String>,
        hint: Option<String>,
    ) {
        self.diags.push(Diagnostic::new(
            self.file.clone(),
            span,
            severity,
            code,
            message,
            hint,
        ));
    }

    fn collect_declarations(&mut self, program: &Program, base_dir: Option<&Path>) {
        for item in &program.items {
            match item {
                TopItem::Use { module, span } => {
                    let alias = module.rsplit('.').next().unwrap_or(module).to_string();
                    self.imports.push((alias.clone(), module.clone(), *span));
                    if let Some(dir) = base_dir {
                        self.load_imported_sigs(dir, module, &alias);
                    }
                }
                TopItem::TypeDecl { name, fields, .. } => {
                    self.type_schemas.insert(name.clone(), fields.clone());
                }
                TopItem::ConstDecl { name, .. } => {
                    self.user_consts.insert(name.clone(), StaticType::Unknown);
                }
                TopItem::FnDecl { name, params, .. } => {
                    self.user_fns.insert(name.clone(), params.len());
                }
                TopItem::ExternFn { name, params, .. } => {
                    self.extern_fns.insert(name.clone(), params.len());
                }
                _ => {}
            }
        }
    }

    fn load_imported_sigs(&mut self, base_dir: &Path, module: &str, alias: &str) {
        let rel: std::path::PathBuf = module.split('.').collect();
        let candidate = base_dir.join(&rel).with_extension("plang");
        let path = if candidate.is_file() {
            candidate
        } else {
            let nested = base_dir.join(&rel).join("mod.plang");
            if nested.is_file() {
                nested
            } else {
                return;
            }
        };
        if let Ok(src) = std::fs::read_to_string(&path)
            && let Ok(dep) = parse(&src)
        {
            for item in &dep.items {
                match item {
                    TopItem::FnDecl {
                        public: true,
                        name,
                        params,
                        ..
                    } => {
                        self.imported_fns
                            .insert(format!("{alias}.{name}"), params.len());
                    }
                    TopItem::ConstDecl {
                        public: true,
                        name,
                        ..
                    } => {
                        self.imported_consts.insert(format!("{alias}.{name}"));
                    }
                    TopItem::TypeDecl {
                        public: true,
                        name,
                        fields,
                        ..
                    } => {
                        self.type_schemas.insert(name.clone(), fields.clone());
                        self.type_schemas
                            .insert(format!("{alias}.{name}"), fields.clone());
                    }
                    _ => {}
                }
            }
        }
    }

    fn check_program(&mut self, program: &Program) {
        let mut top_scope = vec![Scope {
            vars: HashMap::new(),
            field_schemas: HashMap::new(),
        }];

        let mut top_stmts: Vec<&Stmt> = Vec::new();
        for item in &program.items {
            match item {
                TopItem::ConstDecl {
                    name, value, span, ..
                } => {
                    self.check_shadowing(name, *span);
                    let mut const_scopes = vec![Scope {
                        vars: HashMap::new(),
                        field_schemas: HashMap::new(),
                    }];
                    let ty = self.check_expr(value, &mut const_scopes);
                    self.user_consts.insert(name.clone(), ty);
                }
                TopItem::FnDecl {
                    params, body, span, ..
                } => {
                    let mut fn_scopes = vec![Scope {
                        vars: HashMap::new(),
                        field_schemas: HashMap::new(),
                    }];
                    for p in params {
                        self.check_shadowing(p, *span);
                        fn_scopes[0].vars.insert(
                            p.clone(),
                            VarInfo {
                                span: *span,
                                ty: StaticType::Unknown,
                                read: false,
                                is_param: true,
                                is_int_list_buf: false,
                            },
                        );
                    }
                    self.check_block(body, &mut fn_scopes);
                    self.report_unused_vars(&fn_scopes[0]);
                }
                TopItem::Stmt(stmt) => top_stmts.push(stmt),
                _ => {}
            }
        }
        if !top_stmts.is_empty() {
            let owned: Vec<Stmt> = top_stmts.into_iter().cloned().collect();
            self.check_block(&owned, &mut top_scope);
            self.report_unused_vars(&top_scope[0]);
        }
    }

    fn check_unused_imports(&mut self) {
        let imports = self.imports.clone();
        for (alias, full, span) in imports {
            if !self.used_imports.contains(&alias) {
                self.emit(
                    span,
                    Severity::Warning,
                    "L008",
                    format!("unused import `{full}`"),
                    Some(format!("remove `use {full}` if `{alias}` is not referenced")),
                );
            }
        }
    }

    fn check_shadowing(&mut self, name: &str, span: Span) {
        if name.starts_with('_') {
            return;
        }
        if lookup_intrinsic(name).is_some()
            || is_ext_intrinsic(name)
            || INTRINSIC_NAMESPACES.contains(&name)
            || name == "len"
        {
            self.emit(
                span,
                Severity::Warning,
                "L005",
                format!("local binding `{name}` shadows stdlib intrinsic/builtin `{name}`"),
                Some(format!(
                    "rename `{name}` (e.g. `{name}_val` or `my_{name}`) to avoid hiding the builtin"
                )),
            );
        }
    }

    fn report_unused_vars(&mut self, scope: &Scope) {
        let mut unused: Vec<(&String, &VarInfo)> = scope
            .vars
            .iter()
            .filter(|(name, info)| !info.read && !info.is_param && !name.starts_with('_'))
            .collect();
        unused.sort_by_key(|(_, info)| (info.span.line, info.span.col));
        for (name, info) in unused {
            self.emit(
                info.span,
                Severity::Warning,
                "L007",
                format!("unused variable `{name}`"),
                Some(format!("remove `{name}` or prefix with `_{name}` if intentionally unused")),
            );
        }
    }

    fn mark_read(scopes: &mut [Scope], name: &str) {
        for s in scopes.iter_mut().rev() {
            if let Some(v) = s.vars.get_mut(name) {
                v.read = true;
                return;
            }
        }
    }

    fn lookup_var<'b>(scopes: &'b [Scope], name: &str) -> Option<&'b VarInfo> {
        for s in scopes.iter().rev() {
            if let Some(v) = s.vars.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn lookup_var_mut<'b>(scopes: &'b mut [Scope], name: &str) -> Option<&'b mut VarInfo> {
        for s in scopes.iter_mut().rev() {
            if let Some(v) = s.vars.get_mut(name) {
                return Some(v);
            }
        }
        None
    }

    fn lookup_field_schema<'b>(
        scopes: &'b [Scope],
        key: &str,
    ) -> Option<&'b Vec<(String, String)>> {
        for s in scopes.iter().rev() {
            if let Some(fields) = s.field_schemas.get(key) {
                return Some(fields);
            }
        }
        None
    }

    fn check_block(&mut self, stmts: &[Stmt], scopes: &mut Vec<Scope>) {
        let mut terminated_at: Option<Span> = None;
        for stmt in stmts {
            if let Some(_term_sp) = terminated_at {
                self.emit(
                    stmt.span,
                    Severity::Warning,
                    "L006",
                    "unreachable code after terminating statement (`ret`/`fail`/`break`/`continue`/`proc.exit`)",
                    Some("remove unreachable statements or move them before the exit statement".to_string()),
                );
                // Only warn once per contiguous unreachable tail
                break;
            }
            self.check_stmt(stmt, scopes);
            if is_terminating_stmt(stmt) {
                terminated_at = Some(stmt.span);
            }
        }
    }

    fn check_stmt(&mut self, stmt: &Stmt, scopes: &mut Vec<Scope>) {
        match &stmt.kind {
            StmtKind::Assign { target, value } => {
                // Perf P001: check `s = "$s..."` inside loops before inferring new type
                if self.opts.perf
                    && self.loop_depth > 0
                    && let AssignTarget::Var(name) = target
                    && is_self_string_concat(
                        name,
                        value,
                        Self::lookup_var(scopes, name).map(|v| &v.ty),
                    )
                {
                    self.emit(
                        stmt.span,
                        Severity::Warning,
                        "P001",
                        format!("string interpolation/concatenation on `{name}` inside a loop is O(n^2)"),
                        Some(
                            "accumulate pieces in a list (`buf = []`, `buf.push part`) and join once after the loop (`buf | join \"\"`)"
                                .to_string(),
                        ),
                    );
                }

                let val_ty = self.check_expr(value, scopes);
                match target {
                    AssignTarget::Var(name) => {
                        let is_int_buf = matches!(val_ty, StaticType::ListOfInt)
                            || matches!(&value.kind, ExprKind::List(items) if items.is_empty());
                        if let Some(existing) = Self::lookup_var_mut(scopes, name) {
                            existing.ty = val_ty;
                            if is_int_buf {
                                existing.is_int_list_buf = true;
                            }
                        } else {
                            self.check_shadowing(name, stmt.span);
                            scopes.last_mut().unwrap().vars.insert(
                                name.clone(),
                                VarInfo {
                                    span: stmt.span,
                                    ty: val_ty,
                                    read: false,
                                    is_param: false,
                                    is_int_list_buf: is_int_buf,
                                },
                            );
                        }
                    }
                    AssignTarget::Field(obj, _) => {
                        self.check_expr(obj, scopes);
                    }
                    AssignTarget::Index(col, idx) => {
                        // Perf P003: byte-level write `buf[i] = x band 255` on list buffer
                        if self.opts.perf
                            && let ExprKind::Ident(col_name) = &col.kind
                            && Self::lookup_var(scopes, col_name)
                                .is_some_and(|v| v.is_int_list_buf)
                            && looks_like_byte_expr(value)
                        {
                            self.warn_byte_buffer(col_name, stmt.span);
                        }
                        self.check_expr(col, scopes);
                        self.check_expr(idx, scopes);
                    }
                }
            }
            StmtKind::CompoundAssign { target, value, .. } => {
                let val_ty = self.check_expr(value, scopes);
                match target {
                    AssignTarget::Var(name) => {
                        Self::mark_read(scopes, name);
                        if let Some(info) = Self::lookup_var(scopes, name)
                            && (info.ty == StaticType::Str || val_ty == StaticType::Str)
                        {
                            self.emit(
                                stmt.span,
                                Severity::Warning,
                                "L001",
                                "compound arithmetic operator cannot be used on strings",
                                Some(format!("use string interpolation (`{name} = \"${name}$other\"`) or collect parts in a list and `join`")),
                            );
                        }
                    }
                    AssignTarget::Field(obj, _) => {
                        self.check_expr(obj, scopes);
                    }
                    AssignTarget::Index(col, idx) => {
                        self.check_expr(col, scopes);
                        self.check_expr(idx, scopes);
                    }
                }
            }
            StmtKind::If {
                cond,
                then_body,
                elifs,
                else_body,
            } => {
                self.check_expr(cond, scopes);
                scopes.push(Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                });
                self.check_block(then_body, scopes);
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);
                for (c, b) in elifs {
                    self.check_expr(c, scopes);
                    scopes.push(Scope {
                        vars: HashMap::new(),
                        field_schemas: HashMap::new(),
                    });
                    self.check_block(b, scopes);
                    let s = scopes.pop().unwrap();
                    self.report_unused_vars(&s);
                }
                if let Some(eb) = else_body {
                    scopes.push(Scope {
                        vars: HashMap::new(),
                        field_schemas: HashMap::new(),
                    });
                    self.check_block(eb, scopes);
                    let s = scopes.pop().unwrap();
                    self.report_unused_vars(&s);
                }
            }
            StmtKind::Match { value, arms } => {
                self.check_expr(value, scopes);
                let scrutinee_var = match &value.kind {
                    ExprKind::Ident(n) => Some(n.clone()),
                    _ => None,
                };
                for (pat, body) in arms {
                    let mut arm_scope = Scope {
                        vars: HashMap::new(),
                        field_schemas: HashMap::new(),
                    };
                    if let (Some(var_name), Pattern::TypeName(tn)) = (&scrutinee_var, pat)
                        && let Some(fields) = self.type_schemas.get(tn)
                    {
                        arm_scope
                            .field_schemas
                            .insert(var_name.clone(), fields.clone());
                    }
                    scopes.push(arm_scope);
                    self.check_block(body, scopes);
                    let s = scopes.pop().unwrap();
                    self.report_unused_vars(&s);
                }
            }
            StmtKind::For { var, iter, body } => {
                self.check_expr(iter, scopes);
                self.check_shadowing(var, stmt.span);
                let mut loop_scope = Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                };
                if var != "_" {
                    loop_scope.vars.insert(
                        var.clone(),
                        VarInfo {
                            span: stmt.span,
                            ty: StaticType::Unknown,
                            read: false,
                            is_param: false,
                            is_int_list_buf: false,
                        },
                    );
                }
                scopes.push(loop_scope);
                self.loop_depth += 1;
                self.check_block(body, scopes);
                self.loop_depth -= 1;
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);
            }
            StmtKind::While { cond, body } => {
                self.check_expr(cond, scopes);
                scopes.push(Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                });
                self.loop_depth += 1;
                self.check_block(body, scopes);
                self.loop_depth -= 1;
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);
            }
            StmtKind::Try {
                body,
                catch_var,
                handler,
            } => {
                scopes.push(Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                });
                self.check_block(body, scopes);
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);

                let mut h_scope = Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                };
                h_scope.vars.insert(
                    catch_var.clone(),
                    VarInfo {
                        span: stmt.span,
                        ty: StaticType::Unknown,
                        read: false,
                        is_param: true,
                        is_int_list_buf: false,
                    },
                );
                scopes.push(h_scope);
                self.check_block(handler, scopes);
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);
            }
            StmtKind::Defer(body) => {
                scopes.push(Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                });
                self.check_block(body, scopes);
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);
            }
            StmtKind::Route(RouteDecl {
                body_schema,
                req_param,
                body,
                ..
            }) => {
                self.used_imports.insert("http".to_string());
                let mut r_scope = Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                };
                r_scope.vars.insert(
                    req_param.clone(),
                    VarInfo {
                        span: stmt.span,
                        ty: StaticType::Rec(None),
                        read: false,
                        is_param: true,
                        is_int_list_buf: false,
                    },
                );
                if let Some(fields) = body_schema {
                    r_scope
                        .field_schemas
                        .insert(format!("{req_param}.json"), fields.clone());
                }
                scopes.push(r_scope);
                self.check_block(body, scopes);
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);
            }
            StmtKind::Return(Some(e))
            | StmtKind::Fail(e)
            | StmtKind::Say(e)
            | StmtKind::Out(e)
            | StmtKind::Expr(e) => {
                self.check_expr(e, scopes);
            }
            StmtKind::Return(None) | StmtKind::Break | StmtKind::Continue => {}
        }
    }

    fn warn_byte_buffer(&mut self, name: &str, span: Span) {
        if self.byte_buf_warned.insert(name.to_string()) {
            self.emit(
                span,
                Severity::Warning,
                "P003",
                format!("numeric list `{name}` used for byte-level manipulation"),
                Some(
                    "use packed `bytes` (`T:10`, e.g. `bytes.new n`) for 24x lower memory and faster byte indexing"
                        .to_string(),
                ),
            );
        }
    }

    fn check_expr(&mut self, expr: &Expr, scopes: &mut Vec<Scope>) -> StaticType {
        match &expr.kind {
            ExprKind::None => StaticType::None,
            ExprKind::Bool(_) => StaticType::Bool,
            ExprKind::Int(_) => StaticType::Int,
            ExprKind::Float(_) => StaticType::Flt,
            ExprKind::Str(_) => StaticType::Str,
            ExprKind::Interp(parts) => {
                for p in parts {
                    self.check_expr(p, scopes);
                }
                StaticType::Str
            }
            ExprKind::Ident(name) => {
                if self.imports.iter().any(|(a, _, _)| a == name) {
                    self.used_imports.insert(name.clone());
                }
                if let Some(info) = Self::lookup_var(scopes, name) {
                    let ty = info.ty.clone();
                    Self::mark_read(scopes, name);
                    ty
                } else if let Some(ty) = self.user_consts.get(name) {
                    ty.clone()
                } else if self.user_fns.contains_key(name)
                    || lookup_intrinsic(name).is_some()
                    || is_ext_intrinsic(name)
                {
                    StaticType::Fn
                } else {
                    StaticType::Unknown
                }
            }
            ExprKind::List(items) => {
                let mut all_int = !items.is_empty();
                let mut all_byte_range = !items.is_empty();
                for it in items {
                    let t = self.check_expr(it, scopes);
                    if t != StaticType::Int {
                        all_int = false;
                        all_byte_range = false;
                    }
                    if let ExprKind::Int(v) = it.kind {
                        if !(0..=255).contains(&v) {
                            all_byte_range = false;
                        }
                    } else {
                        all_byte_range = false;
                    }
                }
                if all_int || all_byte_range {
                    StaticType::ListOfInt
                } else {
                    StaticType::List
                }
            }
            ExprKind::Rec(fields) => {
                let mut field_types: Vec<(&str, StaticType, Span)> = Vec::with_capacity(fields.len());
                for (k, v) in fields {
                    let vt = self.check_expr(v, scopes);
                    field_types.push((k.as_str(), vt, v.span));
                }
                self.check_record_against_schemas(&field_types, expr.span);
                StaticType::Rec(None)
            }
            ExprKind::Dict(entries) => {
                for (k, v) in entries {
                    self.check_expr(k, scopes);
                    self.check_expr(v, scopes);
                }
                StaticType::Dict
            }
            ExprKind::GetField(obj, field) => {
                // Track module usage (e.g. `math_ext.foo`, `fs.read`)
                if let ExprKind::Ident(root) = &obj.kind {
                    if self.imports.iter().any(|(a, _, _)| a == root) {
                        self.used_imports.insert(root.clone());
                    }
                    // Check matched schema fields for `var.field`
                    if let Some(schema_fields) = Self::lookup_field_schema(scopes, root).cloned()
                        && !schema_fields.iter().any(|(k, _)| k == field)
                    {
                        let valid: Vec<&str> =
                            schema_fields.iter().map(|(k, _)| k.as_str()).collect();
                        self.emit(
                            expr.span,
                            Severity::Warning,
                            "L009",
                            format!("field `{field}` does not exist on schema for `{root}`"),
                            Some(format!("declared fields: {}", valid.join(", "))),
                        );
                    }
                }
                // Check `req.json.field` against route body schema
                if let ExprKind::GetField(inner, mid) = &obj.kind
                    && let ExprKind::Ident(root) = &inner.kind
                {
                    let key = format!("{root}.{mid}");
                    if let Some(schema_fields) = Self::lookup_field_schema(scopes, &key).cloned()
                        && !schema_fields.iter().any(|(k, _)| k == field)
                    {
                        let valid: Vec<&str> =
                            schema_fields.iter().map(|(k, _)| k.as_str()).collect();
                        self.emit(
                            expr.span,
                            Severity::Warning,
                            "L009",
                            format!("field `{field}` is not in declared route schema for `{key}`"),
                            Some(format!("declared schema fields: {}", valid.join(", "))),
                        );
                    }
                }
                let qualified = flatten_dotted_expr(obj, field);
                if let Some((root, qname)) = qualified
                    && Self::lookup_var(scopes, root).is_none()
                {
                    if self.imported_consts.contains(&qname) {
                        return StaticType::Unknown;
                    }
                    if lookup_intrinsic(&qname).is_some()
                        || is_ext_intrinsic(&qname)
                        || self.imported_fns.contains_key(&qname)
                        || self.extern_fns.contains_key(&qname)
                    {
                        return StaticType::Fn;
                    }
                }
                self.check_expr(obj, scopes);
                StaticType::Unknown
            }
            ExprKind::OptGetField(obj, _) => {
                self.check_expr(obj, scopes);
                StaticType::Unknown
            }
            ExprKind::Index(col, idx) => {
                self.check_expr(col, scopes);
                self.check_expr(idx, scopes);
                StaticType::Unknown
            }
            ExprKind::Slice(col, start, end) => {
                let ct = self.check_expr(col, scopes);
                self.check_expr(start, scopes);
                self.check_expr(end, scopes);
                ct
            }
            ExprKind::Unary(op, inner) => {
                let it = self.check_expr(inner, scopes);
                match op {
                    crate::ast::UnaryOp::Neg => {
                        if matches!(it, StaticType::Str | StaticType::List | StaticType::Dict) {
                            self.emit(
                                expr.span,
                                Severity::Warning,
                                "L010",
                                format!("unary `-` expects numeric operand, got `{}`", it.label()),
                                None,
                            );
                        }
                        it
                    }
                    crate::ast::UnaryOp::Not => StaticType::Bool,
                    crate::ast::UnaryOp::Bnot | crate::ast::UnaryOp::Len => StaticType::Int,
                }
            }
            ExprKind::Binary(op, lhs, rhs) => self.check_binary(*op, lhs, rhs, expr.span, scopes),
            ExprKind::Call { callee, args } => self.check_call(callee, args, expr.span, scopes),
            ExprKind::Pipe {
                lhs,
                rhs_callee,
                rhs_args,
            } => self.check_pipe(lhs, rhs_callee.as_deref(), rhs_args, expr.span, scopes),
            ExprKind::Closure { params, body } => {
                let mut c_scope = Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                };
                for p in params {
                    c_scope.vars.insert(
                        p.clone(),
                        VarInfo {
                            span: expr.span,
                            ty: StaticType::Unknown,
                            read: false,
                            is_param: true,
                            is_int_list_buf: false,
                        },
                    );
                }
                scopes.push(c_scope);
                self.check_block(body, scopes);
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);
                StaticType::Fn
            }
            ExprKind::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                self.check_expr(cond, scopes);
                let t1 = self.check_expr(then_expr, scopes);
                let t2 = self.check_expr(else_expr, scopes);
                if t1 == t2 { t1 } else { StaticType::Unknown }
            }
            ExprKind::Try {
                body,
                catch_var,
                handler,
            } => {
                scopes.push(Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                });
                self.check_block(body, scopes);
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);

                let mut h_scope = Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                };
                h_scope.vars.insert(
                    catch_var.clone(),
                    VarInfo {
                        span: expr.span,
                        ty: StaticType::Unknown,
                        read: false,
                        is_param: true,
                        is_int_list_buf: false,
                    },
                );
                scopes.push(h_scope);
                self.check_block(handler, scopes);
                let s = scopes.pop().unwrap();
                self.report_unused_vars(&s);
                StaticType::Unknown
            }
            ExprKind::Match { value, arms } => {
                self.check_expr(value, scopes);
                for (_, body) in arms {
                    scopes.push(Scope {
                        vars: HashMap::new(),
                        field_schemas: HashMap::new(),
                    });
                    self.check_block(body, scopes);
                    let s = scopes.pop().unwrap();
                    self.report_unused_vars(&s);
                }
                StaticType::Unknown
            }
        }
    }

    fn check_binary(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        span: Span,
        scopes: &mut Vec<Scope>,
    ) -> StaticType {
        // `.plang` gotcha: `del ys -1` / `foo x -1` parses as `(del ys) - 1`!
        if op == BinOp::Sub
            && let ExprKind::Call { callee, args } = &lhs.kind
            && matches!(rhs.kind, ExprKind::Int(_) | ExprKind::Float(_))
            && self.is_tight_negative_after_call(span)
        {
            let cname = expr_display_name(callee);
            let num_txt = match rhs.kind {
                ExprKind::Int(v) => v.to_string(),
                ExprKind::Float(v) => v.to_string(),
                _ => "1".to_string(),
            };
            let first_arg = args
                .first()
                .map(expr_display_name)
                .unwrap_or_else(|| "x".to_string());
            self.emit(
                span,
                Severity::Warning,
                "L002",
                format!(
                    "suspicious binary subtraction `-{num_txt}` after call `{cname}`; parses as `({cname} ...) - {num_txt}`"
                ),
                Some(format!(
                    "parenthesize negative arguments (`{cname} {first_arg} (-{num_txt})`) or use call syntax `{cname}({first_arg}, -{num_txt})`"
                )),
            );
        }

        let lt = self.check_expr(lhs, scopes);
        let rt = self.check_expr(rhs, scopes);

        match op {
            BinOp::Add => {
                if lt == StaticType::Str || rt == StaticType::Str {
                    self.emit(
                        span,
                        Severity::Warning,
                        "L001",
                        "`+` cannot concatenate strings in .plang (strictly numeric operator)",
                        Some("use string interpolation `\"$a$b\"` instead of `+`".to_string()),
                    );
                    return StaticType::Str;
                }
                if matches!(lt, StaticType::List | StaticType::ListOfInt | StaticType::Bytes)
                    || matches!(rt, StaticType::List | StaticType::ListOfInt | StaticType::Bytes)
                {
                    self.emit(
                        span,
                        Severity::Warning,
                        "L001",
                        "`+` cannot concatenate lists or bytes in .plang (strictly numeric operator)",
                        Some("use `concat a b` instead of `+`".to_string()),
                    );
                    return lt;
                }
                if lt == StaticType::Flt || rt == StaticType::Flt {
                    StaticType::Flt
                } else if lt == StaticType::Int && rt == StaticType::Int {
                    StaticType::Int
                } else {
                    StaticType::Unknown
                }
            }
            BinOp::Sub | BinOp::Mul | BinOp::Mod | BinOp::Pow => {
                if matches!(lt, StaticType::Str | StaticType::Bool | StaticType::None | StaticType::List | StaticType::ListOfInt | StaticType::Rec(_) | StaticType::Dict)
                    || matches!(rt, StaticType::Str | StaticType::Bool | StaticType::None | StaticType::List | StaticType::ListOfInt | StaticType::Rec(_) | StaticType::Dict)
                {
                    self.emit(
                        span,
                        Severity::Warning,
                        "L010",
                        format!(
                            "numeric operator applied to non-numeric types (`{}` and `{}`)",
                            lt.label(),
                            rt.label()
                        ),
                        None,
                    );
                }
                if lt == StaticType::Flt || rt == StaticType::Flt {
                    StaticType::Flt
                } else if lt == StaticType::Int && rt == StaticType::Int {
                    StaticType::Int
                } else {
                    StaticType::Unknown
                }
            }
            BinOp::Div => StaticType::Flt,
            BinOp::Idiv | BinOp::Band | BinOp::Bor | BinOp::Bxor | BinOp::Shl | BinOp::Shr => {
                StaticType::Int
            }
            BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::Lte | BinOp::Gt | BinOp::Gte => {
                StaticType::Bool
            }
            BinOp::Has => {
                // Perf P002: linear `x in list` inside loop
                if self.opts.perf
                    && self.loop_depth > 0
                    && matches!(rt, StaticType::List | StaticType::ListOfInt)
                {
                    self.emit(
                        span,
                        Severity::Warning,
                        "P002",
                        "linear membership check (`x in list`) inside a loop is O(n) per iteration",
                        Some("convert the list to a `set` (`s = set xs`) or `dict` outside the loop for O(1) membership".to_string()),
                    );
                }
                StaticType::Bool
            }
            BinOp::And | BinOp::Or => StaticType::Unknown,
            BinOp::Coalesce => {
                if lt == StaticType::None {
                    rt
                } else {
                    lt
                }
            }
            BinOp::Range => StaticType::List,
        }
    }

    fn is_tight_negative_after_call(&self, minus_span: Span) -> bool {
        let bytes = self.source.as_bytes();
        let idx = minus_span.offset;
        if idx < bytes.len() && bytes[idx] == b'-' {
            // Check immediately following byte is an ASCII digit (e.g. `-1`, not `- 1`)
            if let Some(&next) = bytes.get(idx + 1) {
                return next.is_ascii_digit();
            }
        }
        false
    }

    fn check_call(
        &mut self,
        callee: &Expr,
        args: &[Expr],
        span: Span,
        scopes: &mut Vec<Scope>,
    ) -> StaticType {
        // `.plang` gotcha: `xs.push chr (ord c)` parses as `xs.push` with 2 args (`chr`, `(ord c)`)!
        if let ExprKind::GetField(obj, method) = &callee.kind
            && method == "push"
        {
            if args.len() > 1 {
                let first_arg = expr_display_name(&args[0]);
                self.emit(
                    span,
                    Severity::Warning,
                    "L003",
                    format!(
                        "unparenthesized nested call inside `.push`: passed {} arguments (first is `{first_arg}`)",
                        args.len()
                    ),
                    Some(format!(
                        "parenthesize the nested call: `{}.push ({first_arg} ...)`",
                        expr_display_name(obj)
                    )),
                );
            } else if self.opts.perf
                && args.len() == 1
                && let ExprKind::Ident(obj_name) = &obj.kind
                && Self::lookup_var(scopes, obj_name).is_some_and(|v| v.is_int_list_buf)
                && looks_like_byte_expr(&args[0])
            {
                self.warn_byte_buffer(obj_name, span);
            }
            self.check_expr(obj, scopes);
            for a in args {
                self.check_expr(a, scopes);
            }
            return StaticType::None;
        }

        // Method sugar `xs.pop()`
        if let ExprKind::GetField(obj, method) = &callee.kind
            && method == "pop"
        {
            if !args.is_empty() {
                self.emit(
                    span,
                    Severity::Warning,
                    "L004",
                    format!("`.pop()` takes 0 arguments, got {}", args.len()),
                    Some("call `xs.pop()` with no arguments".to_string()),
                );
            }
            self.check_expr(obj, scopes);
            for a in args {
                self.check_expr(a, scopes);
            }
            return StaticType::Unknown;
        }

        // Check arity and perf rules on known callee
        let callee_name = self.resolve_static_callee_name(callee, scopes);
        if let Some(ref name) = callee_name {
            // Perf P004: `copy` inside hot loop
            if self.opts.perf && self.loop_depth > 0 && name == "copy" {
                self.emit(
                    span,
                    Severity::Warning,
                    "P004",
                    "deep `copy` inside a loop may cause excessive heap allocations",
                    Some("hoist `copy` outside the loop or mutate in place if aliasing is not needed".to_string()),
                );
            }

            // Check if first arg is an unparenthesized function name causing excess arity
            self.check_arity(name, args.len(), args, span);
        }

        let callee_ty = self.check_expr(callee, scopes);
        if !matches!(callee_ty, StaticType::Fn | StaticType::Unknown) {
            self.emit(
                span,
                Severity::Warning,
                "L010",
                format!("calling non-callable value of type `{}`", callee_ty.label()),
                None,
            );
        }
        for a in args {
            self.check_expr(a, scopes);
        }

        callee_name
            .as_deref()
            .map(infer_intrinsic_return_type)
            .unwrap_or(StaticType::Unknown)
    }

    fn check_pipe(
        &mut self,
        lhs: &Expr,
        rhs_callee: Option<&Expr>,
        rhs_args: &[Expr],
        span: Span,
        scopes: &mut Vec<Scope>,
    ) -> StaticType {
        let _lhs_ty = self.check_expr(lhs, scopes);
        if let Some(callee) = rhs_callee {
            let callee_name = self.resolve_static_callee_name(callee, scopes);
            if let Some(ref name) = callee_name {
                // Pipe prepends `lhs` as arg 0
                let total_args = 1 + rhs_args.len();
                if self.opts.perf && self.loop_depth > 0 && name == "copy" {
                    self.emit(
                        span,
                        Severity::Warning,
                        "P004",
                        "deep `copy` inside a loop may cause excessive heap allocations",
                        Some("hoist `copy` outside the loop or mutate in place if aliasing is not needed".to_string()),
                    );
                }
                self.check_arity(name, total_args, rhs_args, span);
            }
            self.check_expr(callee, scopes);
            for a in rhs_args {
                // Implicit `it` binding inside pipe arguments
                let mut it_scope = Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                };
                it_scope.vars.insert(
                    "it".to_string(),
                    VarInfo {
                        span: a.span,
                        ty: StaticType::Unknown,
                        read: true,
                        is_param: true,
                        is_int_list_buf: false,
                    },
                );
                scopes.push(it_scope);
                self.check_expr(a, scopes);
                scopes.pop();
            }
            callee_name
                .as_deref()
                .map(infer_intrinsic_return_type)
                .unwrap_or(StaticType::Unknown)
        } else {
            for a in rhs_args {
                let mut it_scope = Scope {
                    vars: HashMap::new(),
                    field_schemas: HashMap::new(),
                };
                it_scope.vars.insert(
                    "it".to_string(),
                    VarInfo {
                        span: a.span,
                        ty: StaticType::Unknown,
                        read: true,
                        is_param: true,
                        is_int_list_buf: false,
                    },
                );
                scopes.push(it_scope);
                self.check_expr(a, scopes);
                scopes.pop();
            }
            StaticType::Unknown
        }
    }

    fn resolve_static_callee_name(&self, callee: &Expr, scopes: &[Scope]) -> Option<String> {
        match &callee.kind {
            ExprKind::Ident(name) => {
                if Self::lookup_var(scopes, name).is_some() {
                    None
                } else {
                    Some(name.clone())
                }
            }
            ExprKind::GetField(obj, field) => {
                let (root, qualified) = flatten_dotted_expr(obj, field)?;
                if Self::lookup_var(scopes, root).is_some() {
                    None
                } else {
                    Some(qualified)
                }
            }
            _ => None,
        }
    }

    fn check_arity(&mut self, name: &str, arg_count: usize, args: &[Expr], span: Span) {
        let range: Option<(usize, Option<usize>)> = if let Some(&n) = self.user_fns.get(name) {
            Some((n, Some(n)))
        } else if let Some(&n) = self.extern_fns.get(name) {
            Some((n, Some(n)))
        } else if let Some(&n) = self.imported_fns.get(name) {
            Some((n, Some(n)))
        } else {
            lookup_intrinsic_doc(name)
                .map(|doc| (doc.min_arity as usize, doc.max_arity.map(|m| m as usize)))
        };

        let Some((min, max)) = range else {
            return;
        };
        let too_few = arg_count < min;
        let too_many = max.is_some_and(|m| arg_count > m);
        if too_few || too_many {
            let expected = match max {
                Some(m) if m == min => format!("{min}"),
                Some(m) => format!("{min}..={m}"),
                None => format!("at least {min}"),
            };
            let hint = if too_many
                && args.len() >= 2
                && let ExprKind::Ident(first) = &args[0].kind
                && (lookup_intrinsic(first).is_some() || self.user_fns.contains_key(first))
            {
                Some(format!(
                    "parenthesize nested call arguments: `{name} ({first} ...)`"
                ))
            } else if too_few {
                Some(format!(
                    "run `prefix-compiler doc {name}` to inspect signature (and parenthesize negative args like `(-1)`)"
                ))
            } else {
                Some(format!("run `prefix-compiler doc {name}` to inspect signature"))
            };
            self.emit(
                span,
                Severity::Warning,
                "L004",
                format!("`{name}` expects {expected} argument(s), got {arg_count}"),
                hint,
            );
        }
    }

    fn check_record_against_schemas(
        &mut self,
        fields: &[(&str, StaticType, Span)],
        rec_span: Span,
    ) {
        if self.type_schemas.is_empty() || fields.is_empty() {
            return;
        }
        let rec_keys: HashSet<&str> = fields.iter().map(|(k, _, _)| *k).collect();
        let schemas: Vec<(String, Vec<(String, String)>)> = self
            .type_schemas
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        // Find best matching declared schema (only when schema has >= 2 fields and record overlaps strongly)
        type SchemaMatch<'s> = (&'s str, &'s [(String, String)], usize);
        let mut best: Option<SchemaMatch<'_>> = None;
        for (sname, sfields) in &schemas {
            if sfields.len() < 2 {
                continue;
            }
            let overlap = sfields
                .iter()
                .filter(|(k, _)| rec_keys.contains(k.as_str()))
                .count();
            // Require exact key set match OR high overlap (>= 2 shared fields and majority of schema)
            if overlap == sfields.len() && rec_keys.len() == sfields.len() {
                best = Some((sname.as_str(), sfields.as_slice(), overlap));
                break;
            }
            if overlap >= 2
                && overlap * 2 >= sfields.len()
                && overlap * 2 >= rec_keys.len()
                && best.is_none_or(|(_, _, bo)| overlap > bo)
            {
                best = Some((sname.as_str(), sfields.as_slice(), overlap));
            }
        }

        let Some((schema_name, schema_fields, _)) = best else {
            return;
        };

        // Check static field value types against schema
        for (fname, fty, fspan) in fields {
            if let Some((_, expected_ty_name)) = schema_fields.iter().find(|(k, _)| k == fname) {
                let expected = StaticType::from_schema_type(expected_ty_name);
                if expected != StaticType::Unknown && *fty != StaticType::Unknown {
                    let compat = expected == *fty
                        || (expected == StaticType::Flt && fty.is_numeric())
                        || (expected == StaticType::List && *fty == StaticType::ListOfInt);
                    if !compat {
                        self.emit(
                            *fspan,
                            Severity::Warning,
                            "L009",
                            format!(
                                "field `{fname}` in record matching `type {schema_name}` has type `{}`, expected `{expected_ty_name}`",
                                fty.label()
                            ),
                            Some(format!("change `{fname}` to a `{expected_ty_name}` value")),
                        );
                    }
                }
            } else {
                // Unknown field that is close to a missing schema field (likely typo)
                let missing: Vec<&str> = schema_fields
                    .iter()
                    .map(|(k, _)| k.as_str())
                    .filter(|k| !rec_keys.contains(k))
                    .collect();
                if let Some(&close) = missing.iter().find(|m| levenshtein(fname, m) <= 2) {
                    self.emit(
                        rec_span,
                        Severity::Warning,
                        "L009",
                        format!(
                            "unknown field `{fname}` for `type {schema_name}` (missing `{close}`)"
                        ),
                        Some(format!("did you mean `{close}`?")),
                    );
                }
            }
        }
    }
}

fn is_terminating_stmt(stmt: &Stmt) -> bool {
    match &stmt.kind {
        StmtKind::Return(_) | StmtKind::Fail(_) | StmtKind::Break | StmtKind::Continue => true,
        StmtKind::Expr(e) => {
            if let ExprKind::Call { callee, .. } = &e.kind
                && let ExprKind::GetField(obj, field) = &callee.kind
                && let ExprKind::Ident(ns) = &obj.kind
                && ns == "proc"
                && field == "exit"
            {
                return true;
            }
            false
        }
        _ => false,
    }
}

fn is_self_string_concat(var_name: &str, expr: &Expr, var_ty: Option<&StaticType>) -> bool {
    match &expr.kind {
        ExprKind::Interp(parts) => {
            parts.len() >= 2 && parts.iter().any(|p| expr_references_var(p, var_name))
        }
        ExprKind::Binary(BinOp::Add, lhs, rhs) => {
            let involves_str = matches!(var_ty, Some(StaticType::Str))
                || matches!(lhs.kind, ExprKind::Str(_) | ExprKind::Interp(_))
                || matches!(rhs.kind, ExprKind::Str(_) | ExprKind::Interp(_));
            involves_str
                && (expr_references_var(lhs, var_name) || expr_references_var(rhs, var_name))
        }
        _ => false,
    }
}

fn expr_references_var(expr: &Expr, var_name: &str) -> bool {
    match &expr.kind {
        ExprKind::Ident(n) => n == var_name,
        ExprKind::Interp(parts) => parts.iter().any(|p| expr_references_var(p, var_name)),
        ExprKind::Binary(_, a, b) => {
            expr_references_var(a, var_name) || expr_references_var(b, var_name)
        }
        ExprKind::Unary(_, a) => expr_references_var(a, var_name),
        ExprKind::Call { callee, args } => {
            expr_references_var(callee, var_name)
                || args.iter().any(|a| expr_references_var(a, var_name))
        }
        _ => false,
    }
}

fn looks_like_byte_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Binary(BinOp::Band, _, rhs) => {
            matches!(rhs.kind, ExprKind::Int(255))
        }
        ExprKind::Binary(BinOp::Mod, _, rhs) => {
            matches!(rhs.kind, ExprKind::Int(256))
        }
        ExprKind::Binary(BinOp::Bxor | BinOp::Shr | BinOp::Shl, _, _) => true,
        ExprKind::Call { callee, .. } => {
            matches!(&callee.kind, ExprKind::Ident(n) if n == "ord")
        }
        _ => false,
    }
}

fn flatten_dotted_expr<'a>(obj: &'a Expr, field: &str) -> Option<(&'a str, String)> {
    if let ExprKind::Ident(root) = &obj.kind {
        Some((root.as_str(), format!("{root}.{field}")))
    } else {
        None
    }
}

fn expr_display_name(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Ident(n) => n.clone(),
        ExprKind::GetField(o, f) => format!("{}.{f}", expr_display_name(o)),
        _ => "expr".to_string(),
    }
}

fn infer_intrinsic_return_type(name: &str) -> StaticType {
    match name {
        "int" | "round" | "floor" | "ceil" | "ord" | "time.now" | "net.write" => StaticType::Int,
        "float" | "sqrt" | "sin" | "cos" | "atan2" | "log" | "exp" | "rand" => StaticType::Flt,
        "str" | "join" | "trim" | "lower" | "upper" | "replace" | "repeat" | "chr"
        | "url.encode" | "url.decode" | "json.dump" | "fs.read" | "time.fmt" | "re.replace"
        | "io.stdin" | "bytes.to_str" | "bytes.b64_enc" | "bytes.hex_enc" | "crypto.sha256"
        | "crypto.hmac_sha256" => StaticType::Str,
        "bool" | "any" | "all" | "starts" | "ends" | "fs.exists" | "chan.send" | "re.match"
        | "crypto.eq" | "set.add" | "set.del" => StaticType::Bool,
        "keep" | "map" | "sort" | "uniq" | "keys" | "vals" | "split" | "str.lines" | "fs.list"
        | "env.args" | "task.all" | "re.find_all" | "zip" | "enum" => StaticType::List,
        "group" => StaticType::Dict,
        "bytes.new" | "bytes.from_str" | "bytes.b64_dec" | "bytes.hex_dec" | "fs.read_bytes"
        | "net.read" | "crypto.random_bytes" => StaticType::Bytes,
        "set" | "set.union" | "set.inter" | "set.diff" => StaticType::Set,
        "http.send" | "http.err" | "http.fetch" | "fs.stat" | "proc.run" => StaticType::Rec(None),
        _ => StaticType::Unknown,
    }
}
