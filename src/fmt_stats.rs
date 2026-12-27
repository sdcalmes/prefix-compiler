//! Canonical `.plang` formatter (`prefix-compiler fmt`) and token-density analyzer
//! (`prefix-compiler stats`).
//!
//! - **`format_source` / `format_path`**: Normalizes `.plang` source into its shortest,
//!   canonical idiomatic form (2-space indentation, pipes with implicit `it`, compound
//!   assignments `+=`/`-=`, optional chaining `?.`/`??`, shorthand records `{a b}`,
//!   compact lists `[1 2 3]`, `.push`/`.pop()`, `$var` interpolation) while preserving
//!   comments, variable names, and exact AST/Prefix IR semantics.
//! - **`analyze_stats`**: Reports exact Prefix IR token counts, `.plbc` binary bytecode
//!   sizes, sidecar table density, per-function token hotspots, formatting savings, and
//!   actionable token-reduction suggestions (e.g., collapsing imperative `for` + `if` +
//!   `push` loops into 1-line `| keep | map` pipes).

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::{
    AssignTarget, BinOp, CompoundOp, Expr, ExprKind, HttpMethod, Pattern, Program, RouteDecl, Stmt,
    StmtKind, TopItem, UnaryOp,
};
use crate::bytecode::lower_module;
use crate::compiler::{CompileOptions, compile_with_options};
use crate::decoder::verify_module;
use crate::decompiler::decompile;
use crate::docgen::collect_plang_files;
use crate::ir::{CompiledModule, SidecarTables, Token};
use crate::json_util::{json_f64, json_opt_str, json_str};
use crate::modules::compile_file_with_options;
use crate::opcode::Opcode;
use crate::parser::parse;
use crate::vocab::{MAX_KEYS, MAX_STRS, MAX_USER_FNS, MAX_USER_TYPES};

// =============================================================================
// Public Formatting API (`fmt`)
// =============================================================================

#[derive(Debug, Clone)]
pub struct FmtFileResult {
    pub path: String,
    pub changed: bool,
    pub original_bytes: usize,
    pub formatted_bytes: usize,
    pub formatted: String,
}

#[derive(Debug, Clone)]
pub struct FmtReport {
    pub files: Vec<FmtFileResult>,
    pub changed_count: usize,
}

impl FmtReport {
    pub fn to_json(&self, include_content: bool) -> String {
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"changed\":{},\"changed_count\":{},\"total_files\":{},\"files\":[",
            self.changed_count > 0,
            self.changed_count,
            self.files.len()
        );
        for (i, f) in self.files.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"path\":{},\"changed\":{},\"original_bytes\":{},\"formatted_bytes\":{}",
                json_str(&f.path),
                f.changed,
                f.original_bytes,
                f.formatted_bytes
            );
            if include_content {
                let _ = write!(out, ",\"formatted\":{}", json_str(&f.formatted));
            }
            out.push('}');
        }
        out.push_str("]}");
        out
    }
}

/// Format `.plang` source into its shortest canonical idiomatic form while preserving
/// comments, variable/parameter names, and exact semantics.
pub fn format_source(source: &str) -> Result<String, String> {
    let prog = parse(source).map_err(|e| e.to_string())?;
    let comments = CommentMap::extract(source);

    let mut fmt = AstFormatter::new(comments);
    fmt.emit_program(&prog);
    let formatted = fmt.finish();

    // Safety check: guarantee the formatted output parses cleanly before ever returning it.
    parse(&formatted)
        .map_err(|e| format!("internal formatter error: formatted output failed to parse: {e}"))?;

    Ok(formatted)
}

/// Format a `.plbc` binary module via lossless `decompile` → `format_source`.
pub fn format_plbc_bytes(bytes: &[u8]) -> Result<String, String> {
    let module = CompiledModule::from_bytes(bytes)?;
    let dsl = decompile(&module).map_err(|e| e.to_string())?;
    format_source(&dsl)
}

/// Format a single file or directory of `.plang` files.
/// When `write` is true, modified files are updated in place.
pub fn format_path(path: &Path, write: bool) -> Result<FmtReport, String> {
    let files: Vec<PathBuf> = if path.is_file() {
        vec![path.to_path_buf()]
    } else {
        collect_plang_files(path)?
    };

    let mut results = Vec::with_capacity(files.len());
    let mut changed_count = 0usize;

    for file in files {
        let display = file.to_string_lossy().into_owned();
        if file.extension().and_then(|e| e.to_str()) == Some("plbc") {
            let bytes = fs::read(&file)
                .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
            let out = format_plbc_bytes(&bytes)?;
            results.push(FmtFileResult {
                path: display,
                changed: true,
                original_bytes: bytes.len(),
                formatted_bytes: out.len(),
                formatted: out,
            });
            changed_count += 1;
        } else {
            let src = fs::read_to_string(&file)
                .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
            let out = format_source(&src)
                .map_err(|e| format!("{}: {e}", file.display()))?;
            let changed = out != src;
            if changed {
                changed_count += 1;
                if write {
                    fs::write(&file, &out)
                        .map_err(|e| format!("failed to write `{}`: {e}", file.display()))?;
                }
            }
            results.push(FmtFileResult {
                path: display,
                changed,
                original_bytes: src.len(),
                formatted_bytes: out.len(),
                formatted: out,
            });
        }
    }

    Ok(FmtReport {
        files: results,
        changed_count,
    })
}

// =============================================================================
// Comment Extraction & Preservation
// =============================================================================

#[derive(Debug, Clone)]
struct StandaloneComment {
    line: usize,
    text: String,
    preceded_by_blank: bool,
}

#[derive(Debug, Default)]
struct CommentMap {
    standalone: Vec<StandaloneComment>,
    next_standalone: usize,
    inline: BTreeMap<usize, String>,
}

impl CommentMap {
    fn extract(source: &str) -> Self {
        let mut map = Self::default();
        let mut prev_blank = false;
        for (idx, raw_line) in source.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                prev_blank = true;
                continue;
            }
            if trimmed.starts_with('#') {
                map.standalone.push(StandaloneComment {
                    line: line_no,
                    text: trimmed.to_string(),
                    preceded_by_blank: prev_blank,
                });
                prev_blank = false;
                continue;
            }
            // `say ` raw-text lines treat `#` as literal output, never a comment.
            if trimmed.starts_with("say ") || trimmed.starts_with("say\t") {
                prev_blank = false;
                continue;
            }
            if let Some(comment) = find_inline_comment(raw_line) {
                map.inline.insert(line_no, comment.to_string());
            }
            prev_blank = false;
        }
        map
    }

    fn take_standalone_before(&mut self, line: usize) -> Vec<StandaloneComment> {
        let mut out = Vec::new();
        while self.next_standalone < self.standalone.len()
            && self.standalone[self.next_standalone].line < line
        {
            out.push(self.standalone[self.next_standalone].clone());
            self.next_standalone += 1;
        }
        out
    }

    fn take_remaining_standalone(&mut self) -> Vec<StandaloneComment> {
        let mut out = Vec::new();
        while self.next_standalone < self.standalone.len() {
            out.push(self.standalone[self.next_standalone].clone());
            self.next_standalone += 1;
        }
        out
    }

    fn take_inline(&mut self, line: usize) -> Option<String> {
        self.inline.remove(&line)
    }
}

fn find_inline_comment(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut i = 0;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else {
            if b == b'"' {
                in_str = true;
            } else if b == b'#' {
                return Some(line[i..].trim_end());
            }
        }
        i += 1;
    }
    None
}

// =============================================================================
// AST Canonical Formatter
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

const PIPE_INTRINSICS: &[&str] = &[
    "keep", "map", "find", "any", "all", "sort", "group", "sum", "uniq", "take", "drop", "rev",
    "keys", "vals", "split", "join", "trim", "lower", "upper", "replace", "starts", "ends",
    "index", "repeat", "zip", "enum", "str.lines",
];

const HO_IT_INTRINSICS: &[&str] = &["keep", "map", "find", "any", "all", "sort", "group"];

const OPERATOR_FIELD_KEYWORDS: &[&str] = &[
    "and", "or", "in", "band", "bor", "bxor", "shl", "shr", "not", "bnot", "len",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TopGroup {
    Use,
    Extern,
    Type,
    Const,
    Fn,
    Stmt,
}

fn top_group(item: &TopItem) -> TopGroup {
    match item {
        TopItem::Use { .. } => TopGroup::Use,
        TopItem::ExternCrate { .. } | TopItem::ExternFn { .. } => TopGroup::Extern,
        TopItem::TypeDecl { .. } => TopGroup::Type,
        TopItem::ConstDecl { .. } => TopGroup::Const,
        TopItem::FnDecl { .. } => TopGroup::Fn,
        TopItem::Stmt(_) => TopGroup::Stmt,
    }
}

fn top_item_line(item: &TopItem) -> usize {
    match item {
        TopItem::Use { span, .. }
        | TopItem::TypeDecl { span, .. }
        | TopItem::ConstDecl { span, .. }
        | TopItem::FnDecl { span, .. }
        | TopItem::ExternCrate { span, .. }
        | TopItem::ExternFn { span, .. } => span.line,
        TopItem::Stmt(s) => s.span.line,
    }
}

struct AstFormatter {
    comments: CommentMap,
    out: String,
    in_it_scope: bool,
}

impl AstFormatter {
    fn new(comments: CommentMap) -> Self {
        Self {
            comments,
            out: String::new(),
            in_it_scope: false,
        }
    }

    fn finish(mut self) -> String {
        let trailing = self.comments.take_remaining_standalone();
        if !trailing.is_empty() {
            if !self.out.is_empty() && !self.out.ends_with("\n\n") && trailing[0].preceded_by_blank
            {
                self.out.push('\n');
            }
            for c in trailing {
                self.out.push_str(&c.text);
                self.out.push('\n');
            }
        }
        let trimmed = self.out.trim_end_matches('\n');
        if trimmed.is_empty() {
            String::new()
        } else {
            format!("{trimmed}\n")
        }
    }

    fn push_indent(&mut self, depth: usize) {
        for _ in 0..depth {
            self.out.push_str("  ");
        }
    }

    fn append_inline_comment(&mut self, line: usize) {
        if let Some(c) = self.comments.take_inline(line) {
            self.out.push_str("  ");
            self.out.push_str(&c);
        }
    }

    fn emit_standalone_comments(&mut self, line: usize, depth: usize, allow_leading_blank: bool) {
        let cs = self.comments.take_standalone_before(line);
        if cs.is_empty() {
            return;
        }
        let mut prev_line: Option<usize> = None;
        for (i, c) in cs.iter().enumerate() {
            if i == 0 {
                if allow_leading_blank
                    && !self.out.is_empty()
                    && !self.out.ends_with("\n\n")
                    && c.preceded_by_blank
                {
                    self.out.push('\n');
                }
            } else if let Some(pl) = prev_line
                && c.line > pl + 1
                && !self.out.ends_with("\n\n")
            {
                self.out.push('\n');
            }
            self.push_indent(depth);
            self.out.push_str(&c.text);
            self.out.push('\n');
            prev_line = Some(c.line);
        }
        // If there was a blank line between the comment block and the item (e.g. file header), keep it
        if let Some(last_c) = cs.last()
            && line > last_c.line + 1
            && depth == 0
            && !self.out.ends_with("\n\n")
        {
            self.out.push('\n');
        }
    }

    fn emit_program(&mut self, prog: &Program) {
        let mut prev_group: Option<TopGroup> = None;
        let mut prev_was_block = false;

        for item in &prog.items {
            let line = top_item_line(item);
            let group = top_group(item);
            let is_block = matches!(
                item,
                TopItem::FnDecl { .. }
                    | TopItem::Stmt(Stmt {
                        kind: StmtKind::Route(_)
                            | StmtKind::If { .. }
                            | StmtKind::Match { .. }
                            | StmtKind::For { .. }
                            | StmtKind::While { .. }
                            | StmtKind::Try { .. },
                        ..
                    })
            );

            // Insert blank line between distinct top-level groups or around multi-line decls
            if let Some(pg) = prev_group {
                let need_blank = match (pg, group) {
                    (TopGroup::Use, TopGroup::Use) => false,
                    (TopGroup::Extern, TopGroup::Extern) => false,
                    (TopGroup::Type, TopGroup::Type) => false,
                    (TopGroup::Stmt, TopGroup::Stmt) => prev_was_block || is_block,
                    _ => true,
                };
                if need_blank && !self.out.is_empty() && !self.out.ends_with("\n\n") {
                    self.out.push('\n');
                }
            }

            self.emit_standalone_comments(line, 0, true);
            self.emit_top_item(item);
            prev_group = Some(group);
            prev_was_block = is_block;
        }
    }

    fn emit_top_item(&mut self, item: &TopItem) {
        match item {
            TopItem::Use { module, span } => {
                self.out.push_str("use ");
                self.out.push_str(module);
                self.append_inline_comment(span.line);
                self.out.push('\n');
            }
            TopItem::ExternCrate {
                name,
                version,
                path,
                features,
                span,
            } => {
                self.out.push_str("extern crate ");
                self.out.push_str(name);
                if path.is_none() && features.is_empty() {
                    if let Some(v) = version {
                        self.out.push(' ');
                        self.out.push_str(&quote_string(v));
                    } else {
                        self.out.push_str(" \"*\"");
                    }
                } else {
                    self.out.push_str(" {");
                    let mut sep = false;
                    if let Some(v) = version {
                        self.out.push_str("version: ");
                        self.out.push_str(&quote_string(v));
                        sep = true;
                    }
                    if let Some(p) = path {
                        if sep {
                            self.out.push(' ');
                        }
                        self.out.push_str("path: ");
                        self.out.push_str(&quote_string(p));
                        sep = true;
                    }
                    if !features.is_empty() {
                        if sep {
                            self.out.push(' ');
                        }
                        self.out.push_str("features: [");
                        for (i, f) in features.iter().enumerate() {
                            if i > 0 {
                                self.out.push(' ');
                            }
                            self.out.push_str(&quote_string(f));
                        }
                        self.out.push(']');
                    }
                    self.out.push('}');
                }
                self.append_inline_comment(span.line);
                self.out.push('\n');
            }
            TopItem::ExternFn {
                name,
                rust_path,
                params,
                ret,
                fallible,
                span,
            } => {
                self.out.push_str("extern fn ");
                self.out.push_str(name);
                self.out.push('(');
                for (i, (pn, pt)) in params.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.out.push_str(pn);
                    self.out.push_str(": ");
                    self.out.push_str(pt);
                }
                self.out.push_str(") -> ");
                self.out.push_str(ret);
                if *fallible {
                    self.out.push('?');
                }
                if *rust_path != name.replace('.', "::") {
                    self.out.push_str(" as ");
                    self.out.push_str(&quote_string(rust_path));
                }
                self.append_inline_comment(span.line);
                self.out.push('\n');
            }
            TopItem::TypeDecl {
                public,
                name,
                fields,
                span,
            } => {
                if *public {
                    self.out.push_str("pub ");
                }
                self.out.push_str("type ");
                self.out.push_str(name);
                self.out.push_str(" {");
                for (i, (k, t)) in fields.iter().enumerate() {
                    if i > 0 {
                        self.out.push(' ');
                    }
                    self.out.push_str(k);
                    self.out.push_str(": ");
                    self.out.push_str(t);
                }
                self.out.push('}');
                self.append_inline_comment(span.line);
                self.out.push('\n');
            }
            TopItem::ConstDecl {
                public,
                name,
                value,
                span,
            } => {
                if *public {
                    self.out.push_str("pub ");
                }
                self.out.push_str("const ");
                self.out.push_str(name);
                self.out.push_str(" = ");
                let val_s = indent_multiline(&self.format_stmt_expr(value), 0);
                self.out.push_str(&val_s);
                self.append_inline_comment(span.line);
                self.out.push('\n');
            }
            TopItem::FnDecl {
                public,
                name,
                params,
                body,
                span,
            } => {
                if !*public
                    && params.is_empty()
                    && let Some(desc) = name.strip_prefix("test:")
                {
                    self.out.push_str("test ");
                    self.out.push_str(&quote_string(desc));
                } else {
                    if *public {
                        self.out.push_str("pub ");
                    }
                    self.out.push_str("fn ");
                    self.out.push_str(name);
                    for p in params {
                        self.out.push(' ');
                        self.out.push_str(p);
                    }
                }
                self.append_inline_comment(span.line);
                self.out.push('\n');
                self.emit_stmts(body, 1);
            }
            TopItem::Stmt(stmt) => {
                self.emit_stmt(stmt, 0);
            }
        }
    }

    fn emit_stmts(&mut self, stmts: &[Stmt], depth: usize) {
        for stmt in stmts {
            self.emit_standalone_comments(stmt.span.line, depth, false);
            self.emit_stmt(stmt, depth);
        }
    }

    fn emit_stmt(&mut self, stmt: &Stmt, depth: usize) {
        match &stmt.kind {
            StmtKind::Assign { target, value } => {
                self.push_indent(depth);
                let tgt = self.format_assign_target(target);
                if let Some((op_sym, rhs)) = match_compound_assign(target, value) {
                    let rhs_s = indent_multiline(&self.format_stmt_expr(rhs), depth);
                    self.out.push_str(&format!("{tgt} {op_sym}= {rhs_s}"));
                } else {
                    let val_s = indent_multiline(&self.format_stmt_expr(value), depth);
                    self.out.push_str(&format!("{tgt} = {val_s}"));
                }
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
            }
            StmtKind::CompoundAssign { target, op, value } => {
                self.push_indent(depth);
                let tgt = self.format_assign_target(target);
                let val_s = indent_multiline(&self.format_stmt_expr(value), depth);
                self.out
                    .push_str(&format!("{tgt} {}= {val_s}", compound_op_str(*op)));
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
            }
            StmtKind::If {
                cond,
                then_body,
                elifs,
                else_body,
            } => {
                // Canonicalize `if x != none { x.k } else { none }` -> `x?.k` or `x ?? def`
                if elifs.is_empty()
                    && let Some(short) = try_simplify_null_check_if(cond, then_body, else_body)
                {
                    self.push_indent(depth);
                    let es = indent_multiline(&self.format_stmt_expr(&short), depth);
                    self.out.push_str(&es);
                    self.append_inline_comment(stmt.span.line);
                    self.out.push('\n');
                    return;
                }

                self.push_indent(depth);
                let cs = self.format_expr(cond, 0, false);
                self.out.push_str(&format!("if {cs}"));
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
                self.emit_stmts(then_body, depth + 1);

                for (ec, eb) in elifs {
                    self.emit_standalone_comments(ec.span.line, depth, false);
                    self.push_indent(depth);
                    let ecs = self.format_expr(ec, 0, false);
                    self.out.push_str(&format!("elif {ecs}"));
                    self.append_inline_comment(ec.span.line);
                    self.out.push('\n');
                    self.emit_stmts(eb, depth + 1);
                }

                if let Some(eb) = else_body
                    && !is_trivial_none_block(eb)
                {
                    if let Some(first_s) = eb.first() {
                        self.emit_standalone_comments(first_s.span.line.saturating_sub(1), depth, false);
                    }
                    self.push_indent(depth);
                    self.out.push_str("else\n");
                    self.emit_stmts(eb, depth + 1);
                }
            }
            StmtKind::Match { value, arms } => {
                self.push_indent(depth);
                let vs = self.format_expr(value, 0, false);
                self.out.push_str(&format!("match {vs}"));
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
                for (pat, body) in arms {
                    if let Some(first_s) = body.first() {
                        self.emit_standalone_comments(first_s.span.line, depth + 1, false);
                    }
                    let ps = format_pattern(pat);
                    self.push_indent(depth + 1);
                    if body.len() == 1
                        && let StmtKind::Expr(e) = &body[0].kind
                        && is_inline_expr(e)
                    {
                        let bs = self.format_stmt_expr(e);
                        self.out.push_str(&format!("{ps} -> {bs}"));
                        self.append_inline_comment(body[0].span.line);
                        self.out.push('\n');
                    } else {
                        self.out.push_str(&format!("{ps} ->\n"));
                        self.emit_stmts(body, depth + 2);
                    }
                }
            }
            StmtKind::For { var, iter, body } => {
                self.push_indent(depth);
                let is = self.format_expr(iter, 0, false);
                self.out.push_str(&format!("for {var} in {is}"));
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
                self.emit_stmts(body, depth + 1);
            }
            StmtKind::While { cond, body } => {
                self.push_indent(depth);
                let cs = self.format_expr(cond, 0, false);
                self.out.push_str(&format!("while {cs}"));
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
                self.emit_stmts(body, depth + 1);
            }
            StmtKind::Break => {
                self.push_indent(depth);
                self.out.push_str("break");
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
            }
            StmtKind::Continue => {
                self.push_indent(depth);
                self.out.push_str("continue");
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
            }
            StmtKind::Return(opt) => {
                self.push_indent(depth);
                match opt {
                    None => self.out.push_str("ret"),
                    Some(e) if matches!(e.kind, ExprKind::None) => self.out.push_str("ret"),
                    Some(e) => {
                        let es = indent_multiline(&self.format_stmt_expr(e), depth);
                        self.out.push_str(&format!("ret {es}"));
                    }
                }
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
            }
            StmtKind::Try {
                body,
                catch_var,
                handler,
            } => {
                self.push_indent(depth);
                self.out.push_str("try");
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
                self.emit_stmts(body, depth + 1);
                self.push_indent(depth);
                self.out.push_str(&format!("catch {catch_var}\n"));
                self.emit_stmts(handler, depth + 1);
            }
            StmtKind::Fail(expr) => {
                self.push_indent(depth);
                let es = indent_multiline(&self.format_stmt_expr(expr), depth);
                self.out.push_str(&format!("fail {es}"));
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
            }
            StmtKind::Defer(body) => {
                self.push_indent(depth);
                if body.len() == 1 && is_simple_inline_stmt(&body[0]) {
                    self.out.push_str("defer ");
                    let mut sub = AstFormatter::new(CommentMap::default());
                    sub.in_it_scope = self.in_it_scope;
                    sub.emit_stmt(&body[0], 0);
                    self.out.push_str(sub.out.trim_end());
                    self.append_inline_comment(stmt.span.line);
                    self.out.push('\n');
                } else {
                    self.out.push_str("defer");
                    self.append_inline_comment(stmt.span.line);
                    self.out.push('\n');
                    self.emit_stmts(body, depth + 1);
                }
            }
            StmtKind::Say(expr) => {
                self.push_indent(depth);
                self.emit_say(expr);
                self.out.push('\n');
            }
            StmtKind::Out(expr) => {
                self.push_indent(depth);
                let es = indent_multiline(&self.format_stmt_expr(expr), depth);
                self.out.push_str(&format!("out {es}"));
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
            }
            StmtKind::Route(route) => {
                self.emit_route(route, stmt.span.line, depth);
            }
            StmtKind::Expr(expr) => {
                self.push_indent(depth);
                let es = indent_multiline(&self.format_stmt_expr(expr), depth);
                self.out.push_str(&es);
                self.append_inline_comment(stmt.span.line);
                self.out.push('\n');
            }
        }
    }

    fn emit_route(&mut self, route: &RouteDecl, line: usize, depth: usize) {
        let method_kw = match route.method {
            HttpMethod::Get => "get",
            HttpMethod::Post => "post",
            HttpMethod::Put => "put",
            HttpMethod::Del => "del",
            HttpMethod::Patch => "patch",
        };
        self.push_indent(depth);
        self.out
            .push_str(&format!("{method_kw} {}", quote_string(&route.path)));
        if let Some(fields) = &route.body_schema {
            self.out.push_str(" {");
            for (i, (k, t)) in fields.iter().enumerate() {
                if i > 0 {
                    self.out.push(' ');
                }
                self.out.push_str(&format!("{k}: {t}"));
            }
            self.out.push('}');
        }
        self.out.push_str(&format!(" {}", route.req_param));
        self.append_inline_comment(line);
        self.out.push('\n');
        self.emit_stmts(&route.body, depth + 1);
    }

    fn emit_say(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Str(s) => {
                if can_use_raw_say(s) {
                    self.out.push_str("say ");
                    self.out.push_str(&escape_say_literal(s));
                } else {
                    self.out.push_str("say(");
                    self.out.push_str(&quote_string(s));
                    self.out.push(')');
                }
            }
            ExprKind::Interp(parts)
                if parts
                    .iter()
                    .all(|p| !matches!(&p.kind, ExprKind::Str(s) if !can_use_raw_say(s))) =>
            {
                let starts_ws = matches!(
                    parts.first().map(|p| &p.kind),
                    Some(ExprKind::Str(s)) if s.starts_with([' ', '\t'])
                );
                if starts_ws {
                    let es = self.format_expr(expr, 0, false);
                    self.out.push_str(&format!("say({es})"));
                } else {
                    self.out.push_str("say ");
                    self.emit_interp_parts(parts, true);
                }
            }
            _ => {
                let es = self.format_expr(expr, 0, false);
                self.out.push_str(&format!("say({es})"));
            }
        }
    }

    fn emit_interp_parts(&mut self, parts: &[Expr], raw_say: bool) {
        for (idx, part) in parts.iter().enumerate() {
            match &part.kind {
                ExprKind::Str(s) => {
                    if raw_say {
                        self.out.push_str(&escape_say_literal(s));
                    } else {
                        self.out.push_str(&escape_interp_string(s));
                    }
                }
                ExprKind::Ident(name) => {
                    let next_starts_ident = parts.get(idx + 1).is_some_and(|n| match &n.kind {
                        ExprKind::Str(ns) => ns
                            .chars()
                            .next()
                            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_'),
                        _ => false,
                    });
                    if !next_starts_ident && is_plain_ident(name) {
                        self.out.push('$');
                        self.out.push_str(name);
                    } else {
                        self.out.push_str(&format!("${{{name}}}"));
                    }
                }
                _ => {
                    let es = self.format_expr(part, 0, false);
                    self.out.push_str(&format!("${{{es}}}"));
                }
            }
        }
    }

    fn format_assign_target(&mut self, target: &AssignTarget) -> String {
        match target {
            AssignTarget::Var(v) => v.clone(),
            AssignTarget::Field(obj, k) => {
                let os = self.format_expr(obj, PREC_POSTFIX, false);
                format!("{os}.{k}")
            }
            AssignTarget::Index(col, idx) => {
                let cs = self.format_expr(col, PREC_POSTFIX, false);
                let is = self.format_expr(idx, 0, false);
                format!("{cs}[{is}]")
            }
        }
    }

    /// Format an expression in statement/RHS position where space-calls are unambiguous.
    fn format_stmt_expr(&mut self, expr: &Expr) -> String {
        self.format_expr(expr, 0, true)
    }

    fn format_expr(&mut self, expr: &Expr, parent_prec: u8, allow_space_call: bool) -> String {
        let (prec, text) = self.format_expr_inner(expr, allow_space_call);
        if prec < parent_prec {
            format!("({text})")
        } else {
            text
        }
    }

    fn format_expr_inner(&mut self, expr: &Expr, allow_space_call: bool) -> (u8, String) {
        match &expr.kind {
            ExprKind::None => (PREC_ATOM, "none".to_string()),
            ExprKind::Bool(true) => (PREC_ATOM, "true".to_string()),
            ExprKind::Bool(false) => (PREC_ATOM, "false".to_string()),
            ExprKind::Int(i) => {
                if *i < 0 {
                    (PREC_UNARY, i.to_string())
                } else {
                    (PREC_ATOM, i.to_string())
                }
            }
            ExprKind::Float(f) => {
                let s = format_float_lit(*f);
                if *f < 0.0 || f.is_sign_negative() {
                    (PREC_UNARY, s)
                } else {
                    (PREC_ATOM, s)
                }
            }
            ExprKind::Str(s) => (PREC_ATOM, quote_string(s)),
            ExprKind::Ident(name) => (PREC_ATOM, name.clone()),
            ExprKind::Interp(parts) => {
                let mut sub = AstFormatter::new(CommentMap::default());
                sub.in_it_scope = self.in_it_scope;
                sub.out.push('"');
                sub.emit_interp_parts(parts, false);
                sub.out.push('"');
                (PREC_ATOM, sub.out)
            }
            ExprKind::List(items) => {
                let mut out = String::from("[");
                for (i, item) in items.iter().enumerate() {
                    let s = self.format_expr(item, 0, false);
                    if i > 0 {
                        let prev = &items[i - 1];
                        let need_comma = expr_needs_comma_after_in_list(prev)
                            || expr_starts_with_minus(item)
                            || s.contains('\n');
                        if need_comma {
                            out.push_str(", ");
                        } else {
                            out.push(' ');
                        }
                    }
                    out.push_str(&s);
                }
                out.push(']');
                (PREC_ATOM, out)
            }
            ExprKind::Rec(fields) => {
                let mut out = String::from("{");
                for (i, (k, v)) in fields.iter().enumerate() {
                    let is_shorthand = matches!(&v.kind, ExprKind::Ident(id) if id == k);
                    if i > 0 {
                        let (_, prev_v) = &fields[i - 1];
                        let prev_is_shorthand =
                            matches!(&prev_v.kind, ExprKind::Ident(id) if id == &fields[i - 1].0);
                        let need_comma = OPERATOR_FIELD_KEYWORDS.contains(&k.as_str())
                            || (!prev_is_shorthand
                                && matches!(
                                    prev_v.kind,
                                    ExprKind::Closure { .. }
                                        | ExprKind::Pipe { .. }
                                        | ExprKind::IfExpr { .. }
                                        | ExprKind::Try { .. }
                                        | ExprKind::Match { .. }
                                ));
                        if need_comma {
                            out.push_str(", ");
                        } else {
                            out.push(' ');
                        }
                    }
                    if is_shorthand {
                        out.push_str(k);
                    } else {
                        let vs = self.format_expr(v, 0, false);
                        out.push_str(k);
                        out.push_str(": ");
                        out.push_str(&vs);
                    }
                }
                out.push('}');
                (PREC_ATOM, out)
            }
            ExprKind::Dict(entries) => {
                let mut out = String::from("dict{");
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let ks = self.format_expr(k, 0, false);
                    let vs = self.format_expr(v, 0, false);
                    out.push_str(&ks);
                    out.push_str(": ");
                    out.push_str(&vs);
                }
                out.push('}');
                (PREC_ATOM, out)
            }
            ExprKind::GetField(obj, field) => {
                let os = self.format_expr(obj, PREC_POSTFIX, false);
                (PREC_POSTFIX, format!("{os}.{field}"))
            }
            ExprKind::OptGetField(obj, field) => {
                let os = self.format_expr(obj, PREC_POSTFIX, false);
                (PREC_POSTFIX, format!("{os}?.{field}"))
            }
            ExprKind::Index(col, idx) => {
                let cs = self.format_expr(col, PREC_POSTFIX, false);
                let is = self.format_expr(idx, 0, false);
                (PREC_POSTFIX, format!("{cs}[{is}]"))
            }
            ExprKind::Slice(col, start, end) => {
                let cs = self.format_expr(col, PREC_POSTFIX, false);
                let ss = self.format_expr(start, PREC_RANGE + 1, false);
                let es = self.format_expr(end, PREC_RANGE + 1, false);
                (PREC_POSTFIX, format!("{cs}[{ss}..{es}]"))
            }
            ExprKind::Unary(op, operand) => match op {
                UnaryOp::Not => {
                    let s = self.format_expr(operand, PREC_NOT, false);
                    (PREC_NOT, format!("not {s}"))
                }
                UnaryOp::Bnot => {
                    let s = self.format_expr(operand, PREC_UNARY, false);
                    (PREC_UNARY, format!("bnot {s}"))
                }
                UnaryOp::Len => {
                    let s = self.format_expr(operand, PREC_POSTFIX, false);
                    (PREC_UNARY, format!("len {s}"))
                }
                UnaryOp::Neg => {
                    let s = self.format_expr(operand, PREC_POSTFIX, false);
                    match operand.kind {
                        ExprKind::Int(v) if v >= 0 => (PREC_UNARY, format!("-{s}")),
                        ExprKind::Float(v) if v >= 0.0 => (PREC_UNARY, format!("-{s}")),
                        ExprKind::Int(_) | ExprKind::Float(_) => (PREC_UNARY, format!("-({s})")),
                        _ => (PREC_UNARY, format!("-{s}")),
                    }
                }
            },
            ExprKind::Binary(op, lhs, rhs) => {
                let (prec, sym, right_assoc) = binop_meta(*op);
                let ls = self.format_expr(lhs, if right_assoc { prec + 1 } else { prec }, false);
                let rs = self.format_expr(rhs, if right_assoc { prec } else { prec + 1 }, false);
                if *op == BinOp::Range {
                    (prec, format!("{ls}..{rs}"))
                } else {
                    (prec, format!("{ls} {sym} {rs}"))
                }
            }
            ExprKind::Pipe {
                lhs,
                rhs_callee,
                rhs_args,
            } => {
                let ls = self.format_expr(lhs, PREC_PIPE, false);
                match rhs_callee {
                    None => {
                        let prev_it = self.in_it_scope;
                        self.in_it_scope = true;
                        let body = rhs_args
                            .first()
                            .map(|e| self.format_expr(e, PREC_COALESCE, false))
                            .unwrap_or_else(|| "it".to_string());
                        self.in_it_scope = prev_it;
                        (PREC_PIPE, format!("{ls} | {body}"))
                    }
                    Some(callee) => {
                        let cs = self.format_expr(callee, PREC_POSTFIX, false);
                        if rhs_args.is_empty() {
                            (PREC_PIPE, format!("{ls} | {cs}"))
                        } else {
                            let is_ho = matches!(&callee.kind, ExprKind::Ident(n) if HO_IT_INTRINSICS.contains(&n.as_str()));
                            let arg_strs = self.format_pipe_args(rhs_args, is_ho);
                            (PREC_PIPE, format!("{ls} | {cs} {}", arg_strs.join(" ")))
                        }
                    }
                }
            }
            ExprKind::Call { callee, args } => {
                // 1. Canonicalize `pop(xs)` -> `xs.pop()`
                if matches!(&callee.kind, ExprKind::Ident(n) if n == "pop")
                    && args.len() == 1
                    && is_inline_expr(&args[0])
                {
                    let os = self.format_expr(&args[0], PREC_POSTFIX, false);
                    return (PREC_POSTFIX, format!("{os}.pop()"));
                }

                // 2. Canonicalize `xs.push(v)` -> `xs.push v` (when unambiguous in statement/RHS pos)
                if let ExprKind::GetField(obj, field) = &callee.kind
                    && field == "push"
                    && args.len() == 1
                {
                    let os = self.format_expr(obj, PREC_POSTFIX, false);
                    if allow_space_call && is_safe_space_arg(&args[0]) {
                        let vs = self.format_expr(&args[0], PREC_POSTFIX, false);
                        return (PREC_POSTFIX, format!("{os}.push {vs}"));
                    }
                    let vs = self.format_expr(&args[0], 0, false);
                    return (PREC_POSTFIX, format!("{os}.push({vs})"));
                }

                // 3. Canonicalize collection/string calls into pipes (`xs | keep it > 0 | map it * 2 | sum`)
                if let Some(piped) = self.try_format_call_as_pipe(callee, args) {
                    return (PREC_PIPE, piped);
                }

                // 4. Normal calls
                let ts = self.format_expr(callee, PREC_POSTFIX, false);
                if args.is_empty() {
                    return (PREC_POSTFIX, format!("{ts}()"));
                }

                let arg_strs: Vec<String> = args
                    .iter()
                    .map(|a| self.format_expr(a, 0, false))
                    .collect();

                // Multi-line trailing closure MUST use space-call syntax (parens suppress newlines)
                if let Some(last) = args.last()
                    && matches!(last.kind, ExprKind::Closure { .. })
                    && arg_strs.last().is_some_and(|s| s.contains('\n'))
                    && arg_strs[..arg_strs.len() - 1]
                        .iter()
                        .all(|s| !s.contains('\n'))
                {
                    let mut parts = Vec::with_capacity(args.len() + 1);
                    parts.push(ts);
                    for a in &args[..args.len() - 1] {
                        parts.push(self.format_expr(a, PREC_POSTFIX, false));
                    }
                    parts.push(arg_strs.into_iter().last().unwrap());
                    return (PREC_CLOSURE, parts.join(" "));
                }

                // In statement/RHS position, use space-call syntax when every arg is a clean
                // positive atom/postfix (matches idiomatic `.plang`: `http.send 200 item`, `add a b`).
                if allow_space_call
                    && is_space_callable_expr(&callee.kind)
                    && args
                        .iter()
                        .enumerate()
                        .all(|(i, a)| {
                            is_safe_space_arg(a)
                                || (i == args.len() - 1 && matches!(a.kind, ExprKind::Closure { .. }))
                        })
                {
                    let mut parts = Vec::with_capacity(args.len() + 1);
                    parts.push(ts);
                    for a in args {
                        if matches!(a.kind, ExprKind::Closure { .. }) {
                            parts.push(self.format_expr(a, 0, false));
                        } else {
                            parts.push(self.format_expr(a, PREC_POSTFIX, false));
                        }
                    }
                    let prec = if args
                        .last()
                        .is_some_and(|a| matches!(a.kind, ExprKind::Closure { .. }))
                    {
                        PREC_CLOSURE
                    } else {
                        PREC_POSTFIX
                    };
                    return (prec, parts.join(" "));
                }

                (PREC_POSTFIX, format!("{ts}({})", arg_strs.join(", ")))
            }
            ExprKind::Closure { params, body } => {
                let header = if params.is_empty() {
                    "fn ->".to_string()
                } else {
                    format!("fn {} ->", params.join(" "))
                };
                if body.len() == 1
                    && let StmtKind::Expr(e) = &body[0].kind
                    && is_inline_expr(e)
                {
                    let bs = self.format_expr(e, 0, true);
                    (PREC_CLOSURE, format!("{header} {bs}"))
                } else {
                    let mut sub = AstFormatter::new(CommentMap::default());
                    sub.in_it_scope = self.in_it_scope;
                    sub.emit_stmts(body, 1);
                    let indented = sub.out.trim_end();
                    (PREC_CLOSURE, format!("{header}\n{indented}"))
                }
            }
            ExprKind::IfExpr {
                cond,
                then_expr,
                else_expr,
            } => {
                // Canonicalize `if x != none x else def` -> `x ?? def`,
                // `if x != none x.k else none` -> `x?.k`
                if let Some(short) = try_simplify_null_check_if_expr(cond, then_expr, else_expr) {
                    return self.format_expr_inner(&short, allow_space_call);
                }
                let cs = self.format_expr(cond, 0, false);
                let ts = self.format_expr(then_expr, 0, false);
                let es = self.format_expr(else_expr, 0, false);
                (PREC_ATOM, format!("if ({cs}) {ts} else {es}"))
            }
            ExprKind::Try {
                body,
                catch_var,
                handler,
            } => {
                let mut sub = AstFormatter::new(CommentMap::default());
                sub.in_it_scope = self.in_it_scope;
                sub.out.push_str("try\n");
                sub.emit_stmts(body, 1);
                sub.out.push_str(&format!("catch {catch_var}\n"));
                sub.emit_stmts(handler, 1);
                (PREC_CLOSURE, sub.out.trim_end().to_string())
            }
            ExprKind::Match { value, arms } => {
                let mut sub = AstFormatter::new(CommentMap::default());
                sub.in_it_scope = self.in_it_scope;
                let vs = sub.format_expr(value, 0, false);
                sub.out.push_str(&format!("match {vs}\n"));
                for (pat, body) in arms {
                    let ps = format_pattern(pat);
                    sub.push_indent(1);
                    if body.len() == 1
                        && let StmtKind::Expr(e) = &body[0].kind
                        && is_inline_expr(e)
                    {
                        let bs = sub.format_stmt_expr(e);
                        sub.out.push_str(&format!("{ps} -> {bs}\n"));
                    } else {
                        sub.out.push_str(&format!("{ps} ->\n"));
                        sub.emit_stmts(body, 2);
                    }
                }
                (PREC_CLOSURE, sub.out.trim_end().to_string())
            }
        }
    }

    fn format_pipe_args(&mut self, args: &[Expr], is_ho: bool) -> Vec<String> {
        let mut parts = Vec::with_capacity(args.len());
        for arg in args {
            if is_ho
                && !self.in_it_scope
                && let Some(it_expr) = try_closure_to_it_expr(arg)
            {
                let prev = self.in_it_scope;
                self.in_it_scope = true;
                let s = self.format_expr(&it_expr, PREC_COALESCE, false);
                self.in_it_scope = prev;
                if args.len() > 1 || s.contains(" | ") {
                    parts.push(format!("({s})"));
                } else {
                    parts.push(s);
                }
            } else if matches!(arg.kind, ExprKind::Closure { .. }) {
                parts.push(self.format_expr(arg, 0, false));
            } else {
                let prev = self.in_it_scope;
                if is_ho {
                    self.in_it_scope = true;
                }
                let s = self.format_expr(arg, PREC_COALESCE, false);
                self.in_it_scope = prev;
                if args.len() > 1 && s.contains(' ') {
                    parts.push(format!("({s})"));
                } else {
                    parts.push(s);
                }
            }
        }
        parts
    }

    fn try_format_call_as_pipe(&mut self, callee: &Expr, args: &[Expr]) -> Option<String> {
        let cname = match &callee.kind {
            ExprKind::Ident(n) => n.as_str(),
            ExprKind::GetField(obj, f)
                if matches!(&obj.kind, ExprKind::Ident(ns) if ns == "str") && f == "lines" =>
            {
                "str.lines"
            }
            _ => return None,
        };
        if !PIPE_INTRINSICS.contains(&cname) || args.is_empty() {
            return None;
        }
        if !is_inline_expr(&args[0]) {
            return None;
        }
        let is_ho = HO_IT_INTRINSICS.contains(&cname);
        let has_it_closure = is_ho
            && !self.in_it_scope
            && args[1..].iter().any(|a| try_closure_to_it_expr(a).is_some());
        let lhs_is_pipe = matches!(args[0].kind, ExprKind::Pipe { .. })
            || is_pipe_convertible_call(&args[0], self.in_it_scope);

        // Rewrite into a pipe when:
        //  (a) a 1-arg closure collapses into an implicit `it` pipe (`keep(xs, fn x -> x > 0)` -> `xs | keep it > 0`), or
        //  (b) the first argument is already a pipe (chain flattening: `sum(xs | map it * 2)` -> `xs | map it * 2 | sum`).
        if !has_it_closure && !lhs_is_pipe {
            return None;
        }
        if !args[1..].iter().all(is_inline_expr) {
            return None;
        }

        let lhs = self.format_expr(&args[0], PREC_PIPE, false);
        if args.len() == 1 {
            return Some(format!("{lhs} | {cname}"));
        }
        let arg_strs = self.format_pipe_args(&args[1..], is_ho);
        Some(format!("{lhs} | {cname} {}", arg_strs.join(" ")))
    }
}

fn is_pipe_convertible_call(expr: &Expr, in_it_scope: bool) -> bool {
    let ExprKind::Call { callee, args } = &expr.kind else {
        return false;
    };
    let cname = match &callee.kind {
        ExprKind::Ident(n) => n.as_str(),
        _ => return false,
    };
    if !PIPE_INTRINSICS.contains(&cname) || args.is_empty() {
        return false;
    }
    if HO_IT_INTRINSICS.contains(&cname)
        && !in_it_scope
        && args[1..].iter().any(|a| try_closure_to_it_expr(a).is_some())
    {
        return true;
    }
    matches!(args[0].kind, ExprKind::Pipe { .. }) || is_pipe_convertible_call(&args[0], in_it_scope)
}

/// If `expr` is `fn p -> body` where `body` is a single inline expression that uses `p`
/// and does not already reference `it`, return `body` with `p` substituted by `it`.
fn try_closure_to_it_expr(expr: &Expr) -> Option<Expr> {
    let ExprKind::Closure { params, body } = &expr.kind else {
        return None;
    };
    if params.len() != 1 || body.len() != 1 {
        return None;
    }
    let StmtKind::Expr(body_expr) = &body[0].kind else {
        return None;
    };
    if !is_inline_expr(body_expr) {
        return None;
    }
    let param = &params[0];
    if param != "it" && expr_uses_ident(body_expr, "it") {
        return None;
    }
    if !expr_uses_ident(body_expr, param) {
        return None;
    }
    Some(substitute_ident(body_expr, param, "it"))
}

fn expr_uses_ident(expr: &Expr, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Ident(s) => s == name,
        ExprKind::Interp(xs) | ExprKind::List(xs) => xs.iter().any(|e| expr_uses_ident(e, name)),
        ExprKind::Rec(fs) => fs.iter().any(|(_, v)| expr_uses_ident(v, name)),
        ExprKind::Dict(es) => es
            .iter()
            .any(|(k, v)| expr_uses_ident(k, name) || expr_uses_ident(v, name)),
        ExprKind::GetField(o, _) | ExprKind::OptGetField(o, _) | ExprKind::Unary(_, o) => {
            expr_uses_ident(o, name)
        }
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => {
            expr_uses_ident(a, name) || expr_uses_ident(b, name)
        }
        ExprKind::Slice(a, b, c) => {
            expr_uses_ident(a, name) || expr_uses_ident(b, name) || expr_uses_ident(c, name)
        }
        ExprKind::Call { callee, args } => {
            expr_uses_ident(callee, name) || args.iter().any(|a| expr_uses_ident(a, name))
        }
        ExprKind::Pipe {
            lhs,
            rhs_callee,
            rhs_args,
        } => {
            expr_uses_ident(lhs, name)
                || rhs_callee
                    .as_ref()
                    .is_some_and(|c| expr_uses_ident(c, name))
                || rhs_args.iter().any(|a| expr_uses_ident(a, name))
        }
        ExprKind::Closure { params, body } => {
            if params.iter().any(|p| p == name) {
                false
            } else {
                body.iter().any(|s| stmt_uses_ident(s, name))
            }
        }
        ExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_uses_ident(cond, name)
                || expr_uses_ident(then_expr, name)
                || expr_uses_ident(else_expr, name)
        }
        ExprKind::Try {
            body,
            catch_var,
            handler,
        } => {
            body.iter().any(|s| stmt_uses_ident(s, name))
                || (catch_var != name && handler.iter().any(|s| stmt_uses_ident(s, name)))
        }
        ExprKind::Match { value, arms } => {
            expr_uses_ident(value, name)
                || arms
                    .iter()
                    .any(|(_, b)| b.iter().any(|s| stmt_uses_ident(s, name)))
        }
        ExprKind::None | ExprKind::Bool(_) | ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Str(_) => {
            false
        }
    }
}

fn stmt_uses_ident(stmt: &Stmt, name: &str) -> bool {
    match &stmt.kind {
        StmtKind::Assign { target, value } | StmtKind::CompoundAssign { target, value, .. } => {
            let t = match target {
                AssignTarget::Var(v) => v == name,
                AssignTarget::Field(o, _) => expr_uses_ident(o, name),
                AssignTarget::Index(c, i) => expr_uses_ident(c, name) || expr_uses_ident(i, name),
            };
            t || expr_uses_ident(value, name)
        }
        StmtKind::If {
            cond,
            then_body,
            elifs,
            else_body,
        } => {
            expr_uses_ident(cond, name)
                || then_body.iter().any(|s| stmt_uses_ident(s, name))
                || elifs.iter().any(|(c, b)| {
                    expr_uses_ident(c, name) || b.iter().any(|s| stmt_uses_ident(s, name))
                })
                || else_body
                    .as_ref()
                    .is_some_and(|b| b.iter().any(|s| stmt_uses_ident(s, name)))
        }
        StmtKind::Match { value, arms } => {
            expr_uses_ident(value, name)
                || arms
                    .iter()
                    .any(|(_, b)| b.iter().any(|s| stmt_uses_ident(s, name)))
        }
        StmtKind::For { var, iter, body } => {
            expr_uses_ident(iter, name)
                || (var != name && body.iter().any(|s| stmt_uses_ident(s, name)))
        }
        StmtKind::While { cond, body } => {
            expr_uses_ident(cond, name) || body.iter().any(|s| stmt_uses_ident(s, name))
        }
        StmtKind::Return(opt) => opt.as_ref().is_some_and(|e| expr_uses_ident(e, name)),
        StmtKind::Try {
            body,
            catch_var,
            handler,
        } => {
            body.iter().any(|s| stmt_uses_ident(s, name))
                || (catch_var != name && handler.iter().any(|s| stmt_uses_ident(s, name)))
        }
        StmtKind::Fail(e) | StmtKind::Say(e) | StmtKind::Out(e) | StmtKind::Expr(e) => {
            expr_uses_ident(e, name)
        }
        StmtKind::Defer(b) => b.iter().any(|s| stmt_uses_ident(s, name)),
        StmtKind::Route(r) => {
            r.req_param != name && r.body.iter().any(|s| stmt_uses_ident(s, name))
        }
        StmtKind::Break | StmtKind::Continue => false,
    }
}

fn substitute_ident(expr: &Expr, from: &str, to: &str) -> Expr {
    let kind = match &expr.kind {
        ExprKind::Ident(s) if s == from => ExprKind::Ident(to.to_string()),
        ExprKind::Interp(xs) => {
            ExprKind::Interp(xs.iter().map(|e| substitute_ident(e, from, to)).collect())
        }
        ExprKind::List(xs) => {
            ExprKind::List(xs.iter().map(|e| substitute_ident(e, from, to)).collect())
        }
        ExprKind::Rec(fs) => ExprKind::Rec(
            fs.iter()
                .map(|(k, v)| (k.clone(), substitute_ident(v, from, to)))
                .collect(),
        ),
        ExprKind::Dict(es) => ExprKind::Dict(
            es.iter()
                .map(|(k, v)| (substitute_ident(k, from, to), substitute_ident(v, from, to)))
                .collect(),
        ),
        ExprKind::GetField(o, f) => {
            ExprKind::GetField(Box::new(substitute_ident(o, from, to)), f.clone())
        }
        ExprKind::OptGetField(o, f) => {
            ExprKind::OptGetField(Box::new(substitute_ident(o, from, to)), f.clone())
        }
        ExprKind::Index(c, i) => ExprKind::Index(
            Box::new(substitute_ident(c, from, to)),
            Box::new(substitute_ident(i, from, to)),
        ),
        ExprKind::Slice(c, a, b) => ExprKind::Slice(
            Box::new(substitute_ident(c, from, to)),
            Box::new(substitute_ident(a, from, to)),
            Box::new(substitute_ident(b, from, to)),
        ),
        ExprKind::Unary(op, o) => ExprKind::Unary(*op, Box::new(substitute_ident(o, from, to))),
        ExprKind::Binary(op, a, b) => ExprKind::Binary(
            *op,
            Box::new(substitute_ident(a, from, to)),
            Box::new(substitute_ident(b, from, to)),
        ),
        ExprKind::Call { callee, args } => ExprKind::Call {
            callee: Box::new(substitute_ident(callee, from, to)),
            args: args.iter().map(|a| substitute_ident(a, from, to)).collect(),
        },
        ExprKind::Pipe {
            lhs,
            rhs_callee,
            rhs_args,
        } => ExprKind::Pipe {
            lhs: Box::new(substitute_ident(lhs, from, to)),
            rhs_callee: rhs_callee
                .as_ref()
                .map(|c| Box::new(substitute_ident(c, from, to))),
            rhs_args: rhs_args
                .iter()
                .map(|a| substitute_ident(a, from, to))
                .collect(),
        },
        ExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => ExprKind::IfExpr {
            cond: Box::new(substitute_ident(cond, from, to)),
            then_expr: Box::new(substitute_ident(then_expr, from, to)),
            else_expr: Box::new(substitute_ident(else_expr, from, to)),
        },
        other => other.clone(),
    };
    Expr {
        kind,
        span: expr.span,
    }
}

fn match_compound_assign<'a>(
    target: &AssignTarget,
    value: &'a Expr,
) -> Option<(&'static str, &'a Expr)> {
    let ExprKind::Binary(op, lhs, rhs) = &value.kind else {
        return None;
    };
    let sym = match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Idiv => "//",
        BinOp::Mod => "%",
        _ => return None,
    };
    let matches_target = match (target, &lhs.kind) {
        (AssignTarget::Var(v), ExprKind::Ident(id)) => v == id,
        (AssignTarget::Field(o1, k1), ExprKind::GetField(o2, k2)) => {
            k1 == k2 && expr_structurally_eq(o1, o2)
        }
        (AssignTarget::Index(c1, i1), ExprKind::Index(c2, i2)) => {
            expr_structurally_eq(c1, c2) && expr_structurally_eq(i1, i2)
        }
        _ => false,
    };
    if matches_target {
        Some((sym, rhs))
    } else {
        None
    }
}

fn expr_structurally_eq(a: &Expr, b: &Expr) -> bool {
    match (&a.kind, &b.kind) {
        (ExprKind::None, ExprKind::None) => true,
        (ExprKind::Bool(x), ExprKind::Bool(y)) => x == y,
        (ExprKind::Int(x), ExprKind::Int(y)) => x == y,
        (ExprKind::Float(x), ExprKind::Float(y)) => x.to_bits() == y.to_bits(),
        (ExprKind::Str(x), ExprKind::Str(y)) | (ExprKind::Ident(x), ExprKind::Ident(y)) => x == y,
        (ExprKind::GetField(o1, k1), ExprKind::GetField(o2, k2))
        | (ExprKind::OptGetField(o1, k1), ExprKind::OptGetField(o2, k2)) => {
            k1 == k2 && expr_structurally_eq(o1, o2)
        }
        (ExprKind::Index(c1, i1), ExprKind::Index(c2, i2)) => {
            expr_structurally_eq(c1, c2) && expr_structurally_eq(i1, i2)
        }
        _ => false,
    }
}

fn try_simplify_null_check_if(
    cond: &Expr,
    then_body: &[Stmt],
    else_body: &Option<Vec<Stmt>>,
) -> Option<Expr> {
    if then_body.len() != 1 {
        return None;
    }
    let StmtKind::Expr(then_e) = &then_body[0].kind else {
        return None;
    };
    let eb = else_body.as_ref()?;
    if eb.len() != 1 {
        return None;
    }
    let StmtKind::Expr(else_e) = &eb[0].kind else {
        return None;
    };
    try_simplify_null_check_if_expr(cond, then_e, else_e)
}

fn try_simplify_null_check_if_expr(cond: &Expr, then_e: &Expr, else_e: &Expr) -> Option<Expr> {
    // Only safe for pure identifier checks (no duplicate side effects).
    let (var_name, is_neq) = match &cond.kind {
        ExprKind::Binary(BinOp::Neq, l, r) => match (&l.kind, &r.kind) {
            (ExprKind::Ident(v), ExprKind::None) | (ExprKind::None, ExprKind::Ident(v)) => {
                (v.as_str(), true)
            }
            _ => return None,
        },
        ExprKind::Binary(BinOp::Eq, l, r) => match (&l.kind, &r.kind) {
            (ExprKind::Ident(v), ExprKind::None) | (ExprKind::None, ExprKind::Ident(v)) => {
                (v.as_str(), false)
            }
            _ => return None,
        },
        _ => return None,
    };
    let (non_null_branch, null_branch) = if is_neq {
        (then_e, else_e)
    } else {
        (else_e, then_e)
    };
    // `if x != none x else def` -> `x ?? def`
    if matches!(&non_null_branch.kind, ExprKind::Ident(v) if v == var_name) {
        return Some(Expr {
            kind: ExprKind::Binary(
                BinOp::Coalesce,
                Box::new(non_null_branch.clone()),
                Box::new(null_branch.clone()),
            ),
            span: cond.span,
        });
    }
    // `if x != none x.k else none` -> `x?.k`
    if let ExprKind::GetField(obj, field) = &non_null_branch.kind
        && matches!(&obj.kind, ExprKind::Ident(v) if v == var_name)
        && matches!(null_branch.kind, ExprKind::None)
    {
        return Some(Expr {
            kind: ExprKind::OptGetField(obj.clone(), field.clone()),
            span: cond.span,
        });
    }
    None
}

fn is_trivial_none_block(stmts: &[Stmt]) -> bool {
    stmts.len() == 1 && matches!(stmts[0].kind, StmtKind::Expr(Expr { kind: ExprKind::None, .. }))
}

fn is_inline_expr(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::None
        | ExprKind::Bool(_)
        | ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Str(_)
        | ExprKind::Ident(_) => true,
        ExprKind::Interp(xs) | ExprKind::List(xs) => xs.iter().all(is_inline_expr),
        ExprKind::Rec(fs) => fs.iter().all(|(_, v)| is_inline_expr(v)),
        ExprKind::Dict(es) => es.iter().all(|(k, v)| is_inline_expr(k) && is_inline_expr(v)),
        ExprKind::GetField(o, _) | ExprKind::OptGetField(o, _) | ExprKind::Unary(_, o) => {
            is_inline_expr(o)
        }
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => is_inline_expr(a) && is_inline_expr(b),
        ExprKind::Slice(a, b, c) => is_inline_expr(a) && is_inline_expr(b) && is_inline_expr(c),
        ExprKind::Call { callee, args } => {
            is_inline_expr(callee) && args.iter().all(is_inline_expr)
        }
        ExprKind::Pipe {
            lhs,
            rhs_callee,
            rhs_args,
        } => {
            is_inline_expr(lhs)
                && rhs_callee.as_ref().is_none_or(|c| is_inline_expr(c))
                && rhs_args.iter().all(is_inline_expr)
        }
        ExprKind::Closure { body, .. } => {
            body.len() == 1 && matches!(&body[0].kind, StmtKind::Expr(e) if is_inline_expr(e))
        }
        ExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => is_inline_expr(cond) && is_inline_expr(then_expr) && is_inline_expr(else_expr),
        ExprKind::Try { .. } | ExprKind::Match { .. } => false,
    }
}

fn is_simple_inline_stmt(stmt: &Stmt) -> bool {
    match &stmt.kind {
        StmtKind::Assign { value, .. } | StmtKind::CompoundAssign { value, .. } => {
            is_inline_expr(value)
        }
        StmtKind::Say(e) | StmtKind::Out(e) | StmtKind::Fail(e) | StmtKind::Expr(e) => {
            is_inline_expr(e)
        }
        StmtKind::Return(opt) => opt.as_ref().is_none_or(is_inline_expr),
        StmtKind::Break | StmtKind::Continue => true,
        _ => false,
    }
}

fn is_space_callable_expr(kind: &ExprKind) -> bool {
    matches!(
        kind,
        ExprKind::Ident(_) | ExprKind::GetField(_, _) | ExprKind::OptGetField(_, _)
    )
}

/// True if `expr` can appear as a space-separated call argument without any parsing ambiguity
/// (no unary `-`, no binary ops, no nested space calls).
fn is_safe_space_arg(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::None
        | ExprKind::Bool(_)
        | ExprKind::Str(_)
        | ExprKind::Ident(_)
        | ExprKind::Interp(_) => true,
        ExprKind::Int(v) => *v >= 0,
        ExprKind::Float(v) => *v >= 0.0 && !v.is_sign_negative(),
        ExprKind::List(xs) => xs.iter().all(is_inline_expr),
        ExprKind::Rec(fs) => fs.iter().all(|(_, v)| is_inline_expr(v)),
        ExprKind::Dict(es) => es.iter().all(|(k, v)| is_inline_expr(k) && is_inline_expr(v)),
        ExprKind::GetField(o, _) | ExprKind::OptGetField(o, _) => is_safe_space_arg(o),
        ExprKind::Index(c, i) => is_safe_space_arg(c) && is_inline_expr(i),
        ExprKind::Slice(c, a, b) => {
            is_safe_space_arg(c) && is_inline_expr(a) && is_inline_expr(b)
        }
        // Zero-arg calls `f()` or `xs.pop()` are safe single postfix atoms
        ExprKind::Call { callee, args } if args.is_empty() => is_safe_space_arg(callee),
        _ => false,
    }
}

fn expr_needs_comma_after_in_list(expr: &Expr) -> bool {
    matches!(
        expr.kind,
        ExprKind::Closure { .. }
            | ExprKind::Pipe { .. }
            | ExprKind::IfExpr { .. }
            | ExprKind::Try { .. }
            | ExprKind::Match { .. }
    )
}

fn expr_starts_with_minus(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(v) => *v < 0,
        ExprKind::Float(v) => *v < 0.0 || v.is_sign_negative(),
        ExprKind::Unary(UnaryOp::Neg, _) => true,
        ExprKind::Binary(_, lhs, _) => expr_starts_with_minus(lhs),
        _ => false,
    }
}

fn compound_op_str(op: CompoundOp) -> &'static str {
    match op {
        CompoundOp::Add => "+",
        CompoundOp::Sub => "-",
        CompoundOp::Mul => "*",
        CompoundOp::Div => "/",
        CompoundOp::Idiv => "//",
        CompoundOp::Mod => "%",
    }
}

fn binop_meta(op: BinOp) -> (u8, &'static str, bool) {
    match op {
        BinOp::Coalesce => (PREC_COALESCE, "??", false),
        BinOp::Or => (PREC_OR, "or", false),
        BinOp::And => (PREC_AND, "and", false),
        BinOp::Eq => (PREC_CMP, "==", false),
        BinOp::Neq => (PREC_CMP, "!=", false),
        BinOp::Lt => (PREC_CMP, "<", false),
        BinOp::Lte => (PREC_CMP, "<=", false),
        BinOp::Gt => (PREC_CMP, ">", false),
        BinOp::Gte => (PREC_CMP, ">=", false),
        BinOp::Has => (PREC_CMP, "in", false),
        BinOp::Bor => (PREC_BOR, "bor", false),
        BinOp::Bxor => (PREC_BXOR, "bxor", false),
        BinOp::Band => (PREC_BAND, "band", false),
        BinOp::Shl => (PREC_SHIFT, "shl", false),
        BinOp::Shr => (PREC_SHIFT, "shr", false),
        BinOp::Range => (PREC_RANGE, "..", false),
        BinOp::Add => (PREC_ADD, "+", false),
        BinOp::Sub => (PREC_ADD, "-", false),
        BinOp::Mul => (PREC_MUL, "*", false),
        BinOp::Div => (PREC_MUL, "/", false),
        BinOp::Idiv => (PREC_MUL, "//", false),
        BinOp::Mod => (PREC_MUL, "%", false),
        BinOp::Pow => (PREC_POW, "**", true),
    }
}

fn format_pattern(pat: &Pattern) -> String {
    match pat {
        Pattern::Wildcard => "_".to_string(),
        Pattern::None => "none".to_string(),
        Pattern::Bool(true) => "true".to_string(),
        Pattern::Bool(false) => "false".to_string(),
        Pattern::Int(i) => i.to_string(),
        Pattern::Float(f) => format_float_lit(*f),
        Pattern::Str(s) => quote_string(s),
        Pattern::TypeName(t) => t.clone(),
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

fn is_plain_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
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

// =============================================================================
// Token-Density Analyzer (`stats`)
// =============================================================================

#[derive(Debug, Clone)]
pub struct FnTokenStat {
    pub name: String,
    pub ir_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct TokenSuggestion {
    pub code: String,
    pub line: usize,
    pub col: usize,
    pub est_ir_tokens_saved: usize,
    pub message: String,
    pub suggestion: String,
}

#[derive(Debug, Clone)]
pub struct StatsReport {
    pub file: Option<String>,
    pub source_lines: usize,
    pub code_lines: usize,
    pub source_bytes: usize,
    pub ir_tokens: usize,
    pub plbc_bytes: usize,
    pub vm_bytecode_insts: usize,
    pub sidecar_fns: usize,
    pub sidecar_strs: usize,
    pub sidecar_keys: usize,
    pub sidecar_types: usize,
    pub uses_ext_overflow: bool,
    pub already_formatted: bool,
    pub formatted_source_bytes: usize,
    pub per_function: Vec<FnTokenStat>,
    pub suggestions: Vec<TokenSuggestion>,
}

impl StatsReport {
    pub fn total_est_ir_tokens_saved(&self) -> usize {
        self.suggestions.iter().map(|s| s.est_ir_tokens_saved).sum()
    }

    pub fn format_text(&self) -> String {
        let mut out = String::new();
        let label = self.file.as_deref().unwrap_or("<stdin>");
        let _ = writeln!(out, "Token-Density Stats: {label}");
        let _ = writeln!(
            out,
            "  Source:          {} lines ({} code lines, {} bytes)",
            self.source_lines, self.code_lines, self.source_bytes
        );
        let _ = writeln!(out, "  Prefix IR:       {} tokens", self.ir_tokens);
        let _ = writeln!(
            out,
            "  PLBC Bytecode:   {} bytes ({:.2} KB)",
            self.plbc_bytes,
            self.plbc_bytes as f64 / 1024.0
        );
        let _ = writeln!(out, "  VM Instructions: {}", self.vm_bytecode_insts);
        let _ = writeln!(
            out,
            "  Sidecar Tables:  {} fns, {} strs, {} keys, {} types{}",
            self.sidecar_fns,
            self.sidecar_strs,
            self.sidecar_keys,
            self.sidecar_types,
            if self.uses_ext_overflow {
                " (<EXT> overflow active)"
            } else {
                ""
            }
        );
        if self.already_formatted {
            let _ = writeln!(out, "  Canonical fmt:   already canonical");
        } else {
            let delta = self.source_bytes as isize - self.formatted_source_bytes as isize;
            let _ = writeln!(
                out,
                "  Canonical fmt:   {} bytes after `fmt` ({:+} bytes)",
                self.formatted_source_bytes, -delta
            );
        }

        if !self.per_function.is_empty() {
            let _ = writeln!(out, "\nTop Functions by IR Tokens:");
            for f in self.per_function.iter().take(10) {
                let pct = if self.ir_tokens > 0 {
                    (f.ir_tokens as f64 / self.ir_tokens as f64) * 100.0
                } else {
                    0.0
                };
                let _ = writeln!(
                    out,
                    "  {:>5} tok ({:>5.1}%)  {}",
                    f.ir_tokens, pct, f.name
                );
            }
        }

        if self.suggestions.is_empty() {
            let _ = writeln!(out, "\nSuggestions: none (already compact!)");
        } else {
            let _ = writeln!(
                out,
                "\nToken-Reduction Suggestions ({}, est. ~{} IR tokens saveable):",
                self.suggestions.len(),
                self.total_est_ir_tokens_saved()
            );
            for s in &self.suggestions {
                let _ = writeln!(
                    out,
                    "  [{code}] line {line}:{col} (~{saved} IR tok): {msg}",
                    code = s.code,
                    line = s.line,
                    col = s.col,
                    saved = s.est_ir_tokens_saved,
                    msg = s.message
                );
                let _ = writeln!(out, "         try: {}", s.suggestion);
            }
        }
        out
    }

    pub fn to_json(&self) -> String {
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"file\":{},\"source_lines\":{},\"code_lines\":{},\"source_bytes\":{},\"ir_tokens\":{},\"plbc_bytes\":{},\"plbc_kb\":{},\"vm_bytecode_insts\":{},\"sidecar\":{{\"fns\":{},\"strs\":{},\"keys\":{},\"types\":{},\"uses_ext_overflow\":{}}},\"already_formatted\":{},\"formatted_source_bytes\":{},\"est_ir_tokens_saveable\":{},\"per_function\":[",
            json_opt_str(self.file.as_deref()),
            self.source_lines,
            self.code_lines,
            self.source_bytes,
            self.ir_tokens,
            self.plbc_bytes,
            json_f64(self.plbc_bytes as f64 / 1024.0),
            self.vm_bytecode_insts,
            self.sidecar_fns,
            self.sidecar_strs,
            self.sidecar_keys,
            self.sidecar_types,
            self.uses_ext_overflow,
            self.already_formatted,
            self.formatted_source_bytes,
            self.total_est_ir_tokens_saved()
        );
        for (i, f) in self.per_function.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"ir_tokens\":{}}}",
                json_str(&f.name),
                f.ir_tokens
            );
        }
        out.push_str("],\"suggestions\":[");
        for (i, s) in self.suggestions.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"code\":{},\"line\":{},\"col\":{},\"est_ir_tokens_saved\":{},\"message\":{},\"suggestion\":{}}}",
                json_str(&s.code),
                s.line,
                s.col,
                s.est_ir_tokens_saved,
                json_str(&s.message),
                json_str(&s.suggestion)
            );
        }
        out.push_str("]}");
        out
    }
}

/// Analyze Prefix IR token density, bytecode size, and token-reduction opportunities for a `.plang` source string.
pub fn analyze_stats_source(source: &str, file: Option<&str>) -> Result<StatsReport, String> {
    let prog = parse(source).map_err(|e| e.to_string())?;
    let module = compile_with_options(source, SidecarTables::new(), CompileOptions::default())
        .map_err(|e| e.to_string())?;
    verify_module(&module).map_err(|e| e.to_string())?;
    build_stats_report(source, file, &prog, &module)
}

/// Analyze Prefix IR token density, bytecode size, and token-reduction opportunities for a `.plang` file.
pub fn analyze_stats_file(path: &Path) -> Result<StatsReport, String> {
    let source = fs::read_to_string(path)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    let prog = parse(&source).map_err(|e| e.to_string())?;
    let module = compile_file_with_options(path, SidecarTables::new(), CompileOptions::default())
        .map_err(|e| e.to_string())?;
    verify_module(&module).map_err(|e| e.to_string())?;
    let label = path.to_string_lossy().into_owned();
    build_stats_report(&source, Some(&label), &prog, &module)
}

fn build_stats_report(
    source: &str,
    file: Option<&str>,
    prog: &Program,
    module: &CompiledModule,
) -> Result<StatsReport, String> {
    let source_lines = source.lines().count();
    let code_lines = source
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('#')
        })
        .count();
    let plbc_bytes = module.to_bytes().len();
    let vm_bytecode_insts = lower_module(module)
        .map(|bp| bp.chunks.iter().map(|c| c.code.len()).sum())
        .unwrap_or(0);

    let formatted = format_source(source).unwrap_or_else(|_| source.to_string());
    let already_formatted = formatted == source;
    let formatted_source_bytes = formatted.len();

    let per_function = count_per_function_ir_tokens(module);
    let mut suggestions = Vec::new();
    collect_program_suggestions(prog, source, &mut suggestions);

    let uses_ext_overflow = module.tables.fns.len() > MAX_USER_FNS as usize
        || module.tables.strs.len() > MAX_STRS as usize
        || module.tables.keys.len() > MAX_KEYS as usize
        || module.tables.types.len() > MAX_USER_TYPES as usize;

    Ok(StatsReport {
        file: file.map(str::to_string),
        source_lines,
        code_lines,
        source_bytes: source.len(),
        ir_tokens: module.tokens.len(),
        plbc_bytes,
        vm_bytecode_insts,
        sidecar_fns: module.tables.fns.len(),
        sidecar_strs: module.tables.strs.len(),
        sidecar_keys: module.tables.keys.len(),
        sidecar_types: module.tables.types.len(),
        uses_ext_overflow,
        already_formatted,
        formatted_source_bytes,
        per_function,
        suggestions,
    })
}

fn count_per_function_ir_tokens(module: &CompiledModule) -> Vec<FnTokenStat> {
    let mut out = Vec::new();
    let tokens = &module.tokens;
    // Top-level `<DEF>` tokens partition the module stream cleanly.
    let mut def_starts: Vec<(usize, Option<u16>)> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == Token::Op(Opcode::Def) {
            let fn_id = match tokens.get(i + 1) {
                Some(Token::Fn(id)) => Some(*id),
                _ => None,
            };
            def_starts.push((i, fn_id));
        }
        i += 1;
    }
    for idx in 0..def_starts.len() {
        let (start, fn_id) = def_starts[idx];
        let end = def_starts
            .get(idx + 1)
            .map(|(s, _)| *s)
            .unwrap_or(tokens.len());
        let name = fn_id
            .and_then(|id| module.tables.fn_name(id))
            .unwrap_or("<fn>")
            .to_string();
        out.push(FnTokenStat {
            name,
            ir_tokens: end.saturating_sub(start),
        });
    }
    out.sort_by(|a, b| b.ir_tokens.cmp(&a.ir_tokens).then_with(|| a.name.cmp(&b.name)));
    out
}

fn collect_program_suggestions(prog: &Program, source: &str, out: &mut Vec<TokenSuggestion>) {
    let mut top_stmts = Vec::new();
    for item in &prog.items {
        match item {
            TopItem::FnDecl { body, .. } => {
                analyze_stmt_block(body, source, out);
            }
            TopItem::Stmt(s) => {
                top_stmts.push(s.clone());
            }
            _ => {}
        }
    }
    if !top_stmts.is_empty() {
        analyze_stmt_block(&top_stmts, source, out);
    }
}

fn analyze_stmt_block(stmts: &[Stmt], source: &str, out: &mut Vec<TokenSuggestion>) {
    // Track variables initialized to `[]` or `0` in this block so we can spot
    // imperative `for` + `if` + `.push` / `+=` loops that collapse into 1-line pipes.
    let mut empty_list_vars: HashSet<String> = HashSet::new();
    let mut zero_acc_vars: HashSet<String> = HashSet::new();

    for stmt in stmts {
        match &stmt.kind {
            StmtKind::Assign { target, value } => {
                if let AssignTarget::Var(v) = target {
                    match &value.kind {
                        ExprKind::List(xs) if xs.is_empty() => {
                            empty_list_vars.insert(v.clone());
                            zero_acc_vars.remove(v);
                        }
                        ExprKind::Int(0) => {
                            zero_acc_vars.insert(v.clone());
                            empty_list_vars.remove(v);
                        }
                        _ => {
                            empty_list_vars.remove(v);
                            zero_acc_vars.remove(v);
                        }
                    }
                }
                if let Some((op_sym, _)) = match_compound_assign(target, value) {
                    out.push(TokenSuggestion {
                        code: "T005".to_string(),
                        line: stmt.span.line,
                        col: stmt.span.col,
                        est_ir_tokens_saved: 0,
                        message: format!(
                            "verbose self-assignment can use compound operator `{op_sym}=`"
                        ),
                        suggestion: format!(
                            "run `prefix-compiler fmt` to normalize into `{op_sym}=`"
                        ),
                    });
                }
                analyze_expr_suggestions(value, source, out);
            }
            StmtKind::CompoundAssign { value, .. } => {
                analyze_expr_suggestions(value, source, out);
            }
            StmtKind::For { var, iter, body } => {
                analyze_expr_suggestions(iter, source, out);
                let mut matched_loop = false;

                // Pattern T001: `for x in xs` -> `if cond` -> `acc.push expr`
                if body.len() == 1
                    && let StmtKind::If {
                        cond,
                        then_body,
                        elifs,
                        else_body,
                    } = &body[0].kind
                    && elifs.is_empty()
                    && else_body.is_none()
                    && then_body.len() == 1
                    && let Some((acc, pushed)) = match_push_stmt(&then_body[0])
                    && empty_list_vars.contains(acc)
                {
                    let is_identity = matches!(&pushed.kind, ExprKind::Ident(id) if id == var);
                    let pipe = if is_identity {
                        format!("{acc} = <iter> | keep <cond_with_it>")
                    } else {
                        format!("{acc} = <iter> | keep <cond_with_it> | map <expr_with_it>")
                    };
                    let _ = cond;
                    out.push(TokenSuggestion {
                        code: "T001".to_string(),
                        line: stmt.span.line,
                        col: stmt.span.col,
                        est_ir_tokens_saved: if is_identity { 10 } else { 12 },
                        message: format!(
                            "imperative `for {var}` + `if` + `{acc}.push` loop can collapse into a pipe"
                        ),
                        suggestion: pipe,
                    });
                    matched_loop = true;
                }

                // Pattern T002: `for x in xs` -> `acc.push expr`
                if !matched_loop
                    && body.len() == 1
                    && let Some((acc, _pushed)) = match_push_stmt(&body[0])
                    && empty_list_vars.contains(acc)
                {
                    out.push(TokenSuggestion {
                        code: "T002".to_string(),
                        line: stmt.span.line,
                        col: stmt.span.col,
                        est_ir_tokens_saved: 8,
                        message: format!(
                            "imperative `for {var}` + `{acc}.push` loop can collapse into `| map`"
                        ),
                        suggestion: format!("{acc} = <iter> | map <expr_with_it>"),
                    });
                    matched_loop = true;
                }

                // Pattern T003: `for x in xs` -> `acc += x` / `acc += expr` / `if cond { acc += 1 }`
                if !matched_loop && body.len() == 1 {
                    if let Some((acc, rhs)) = match_add_acc_stmt(&body[0])
                        && zero_acc_vars.contains(acc)
                    {
                        let is_identity = matches!(&rhs.kind, ExprKind::Ident(id) if id == var);
                        out.push(TokenSuggestion {
                            code: "T003".to_string(),
                            line: stmt.span.line,
                            col: stmt.span.col,
                            est_ir_tokens_saved: if is_identity { 9 } else { 6 },
                            message: format!(
                                "imperative `for {var}` + `{acc} += ...` accumulation can collapse into `| sum`"
                            ),
                            suggestion: if is_identity {
                                format!("{acc} = <iter> | sum")
                            } else {
                                format!("{acc} = <iter> | map <expr_with_it> | sum")
                            },
                        });
                    } else if let StmtKind::If {
                        then_body,
                        elifs,
                        else_body,
                        ..
                    } = &body[0].kind
                        && elifs.is_empty()
                        && else_body.is_none()
                        && then_body.len() == 1
                        && let Some((acc, rhs)) = match_add_acc_stmt(&then_body[0])
                        && zero_acc_vars.contains(acc)
                        && matches!(rhs.kind, ExprKind::Int(1))
                    {
                        out.push(TokenSuggestion {
                            code: "T003".to_string(),
                            line: stmt.span.line,
                            col: stmt.span.col,
                            est_ir_tokens_saved: 8,
                            message: format!(
                                "imperative counting loop `for {var}` + `if` + `{acc} += 1` can collapse into `len (<iter> | keep ...)`"
                            ),
                            suggestion: format!("{acc} = len (<iter> | keep <cond_with_it>)"),
                        });
                    }
                }

                analyze_stmt_block(body, source, out);
            }
            StmtKind::If {
                cond,
                then_body,
                elifs,
                else_body,
            } => {
                if elifs.is_empty()
                    && try_simplify_null_check_if(cond, then_body, else_body).is_some()
                {
                    out.push(TokenSuggestion {
                        code: "T007".to_string(),
                        line: stmt.span.line,
                        col: stmt.span.col,
                        est_ir_tokens_saved: 5,
                        message: "manual `none` check `if` can collapse into `?.` or `??`"
                            .to_string(),
                        suggestion: "replace `if x != none` branch with `x?.field` or `x ?? default`"
                            .to_string(),
                    });
                }
                analyze_expr_suggestions(cond, source, out);
                analyze_stmt_block(then_body, source, out);
                for (ec, eb) in elifs {
                    analyze_expr_suggestions(ec, source, out);
                    analyze_stmt_block(eb, source, out);
                }
                if let Some(eb) = else_body {
                    analyze_stmt_block(eb, source, out);
                }
            }
            StmtKind::While { cond, body } => {
                analyze_expr_suggestions(cond, source, out);
                analyze_stmt_block(body, source, out);
            }
            StmtKind::Match { value, arms } => {
                analyze_expr_suggestions(value, source, out);
                for (_, b) in arms {
                    analyze_stmt_block(b, source, out);
                }
            }
            StmtKind::Try { body, handler, .. } => {
                analyze_stmt_block(body, source, out);
                analyze_stmt_block(handler, source, out);
            }
            StmtKind::Defer(body) => analyze_stmt_block(body, source, out),
            StmtKind::Route(r) => analyze_stmt_block(&r.body, source, out),
            StmtKind::Return(Some(e))
            | StmtKind::Fail(e)
            | StmtKind::Say(e)
            | StmtKind::Out(e)
            | StmtKind::Expr(e) => analyze_expr_suggestions(e, source, out),
            StmtKind::Return(None) | StmtKind::Break | StmtKind::Continue => {}
        }
    }
}

fn match_push_stmt(stmt: &Stmt) -> Option<(&str, &Expr)> {
    let StmtKind::Expr(expr) = &stmt.kind else {
        return None;
    };
    let ExprKind::Call { callee, args } = &expr.kind else {
        return None;
    };
    if args.len() != 1 {
        return None;
    }
    let ExprKind::GetField(obj, field) = &callee.kind else {
        return None;
    };
    if field != "push" {
        return None;
    }
    let ExprKind::Ident(var) = &obj.kind else {
        return None;
    };
    Some((var.as_str(), &args[0]))
}

fn match_add_acc_stmt(stmt: &Stmt) -> Option<(&str, &Expr)> {
    match &stmt.kind {
        StmtKind::CompoundAssign {
            target: AssignTarget::Var(v),
            op: CompoundOp::Add,
            value,
        } => Some((v.as_str(), value)),
        StmtKind::Assign {
            target: AssignTarget::Var(v),
            value,
        } => {
            if let ExprKind::Binary(BinOp::Add, lhs, rhs) = &value.kind
                && matches!(&lhs.kind, ExprKind::Ident(id) if id == v)
            {
                Some((v.as_str(), rhs))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_preceded_by_colon(source: &str, line: usize, col: usize) -> bool {
    if line == 0 || col <= 1 {
        return false;
    }
    let Some(line_str) = source.lines().nth(line - 1) else {
        return false;
    };
    let prefix: String = line_str.chars().take(col - 1).collect();
    prefix.trim_end().ends_with(':')
}

fn analyze_expr_suggestions(expr: &Expr, source: &str, out: &mut Vec<TokenSuggestion>) {
    match &expr.kind {
        ExprKind::Call { callee, args } => {
            if let ExprKind::Ident(name) = &callee.kind {
                if HO_IT_INTRINSICS.contains(&name.as_str())
                    && args.len() >= 2
                    && args[1..].iter().any(|a| try_closure_to_it_expr(a).is_some())
                {
                    out.push(TokenSuggestion {
                        code: "T004".to_string(),
                        line: expr.span.line,
                        col: expr.span.col,
                        est_ir_tokens_saved: 0,
                        message: format!(
                            "explicit lambda in `{name}(...)` can collapse into implicit `it` pipe"
                        ),
                        suggestion: format!(
                            "rewrite as `<xs> | {name} <expr_with_it>` (or run `prefix-compiler fmt`)"
                        ),
                    });
                } else if name == "pop" && args.len() == 1 {
                    out.push(TokenSuggestion {
                        code: "T008".to_string(),
                        line: expr.span.line,
                        col: expr.span.col,
                        est_ir_tokens_saved: 0,
                        message: "`pop(xs)` can be written idiomatically as `xs.pop()`".to_string(),
                        suggestion: "run `prefix-compiler fmt` to normalize to `.pop()`"
                            .to_string(),
                    });
                }
            }
            analyze_expr_suggestions(callee, source, out);
            for a in args {
                analyze_expr_suggestions(a, source, out);
            }
        }
        ExprKind::Pipe {
            lhs,
            rhs_callee,
            rhs_args,
        } => {
            if let Some(c) = rhs_callee
                && let ExprKind::Ident(name) = &c.kind
                && HO_IT_INTRINSICS.contains(&name.as_str())
                && rhs_args.iter().any(|a| try_closure_to_it_expr(a).is_some())
            {
                out.push(TokenSuggestion {
                    code: "T004".to_string(),
                    line: expr.span.line,
                    col: expr.span.col,
                    est_ir_tokens_saved: 0,
                    message: format!(
                        "explicit `fn x -> ...` in `| {name}` can use implicit `it`"
                    ),
                    suggestion: format!("rewrite as `| {name} <expr_with_it>`"),
                });
            }
            analyze_expr_suggestions(lhs, source, out);
            for a in rhs_args {
                analyze_expr_suggestions(a, source, out);
            }
        }
        ExprKind::Rec(fields) => {
            let verbose: Vec<&str> = fields
                .iter()
                .filter_map(|(k, v)| match &v.kind {
                    ExprKind::Ident(id)
                        if id == k && is_preceded_by_colon(source, v.span.line, v.span.col) =>
                    {
                        Some(k.as_str())
                    }
                    _ => None,
                })
                .collect();
            if !verbose.is_empty() {
                out.push(TokenSuggestion {
                    code: "T006".to_string(),
                    line: expr.span.line,
                    col: expr.span.col,
                    est_ir_tokens_saved: 0,
                    message: format!(
                        "record field(s) `{}` repeat key/variable name and can use shorthand",
                        verbose.join(", ")
                    ),
                    suggestion: format!(
                        "write `{{{}}}` (or run `prefix-compiler fmt`)",
                        verbose.join(" ")
                    ),
                });
            }
            for (_, v) in fields {
                analyze_expr_suggestions(v, source, out);
            }
        }
        ExprKind::IfExpr {
            cond,
            then_expr,
            else_expr,
        } => {
            if try_simplify_null_check_if_expr(cond, then_expr, else_expr).is_some() {
                out.push(TokenSuggestion {
                    code: "T007".to_string(),
                    line: expr.span.line,
                    col: expr.span.col,
                    est_ir_tokens_saved: 5,
                    message: "inline `none` check can collapse into `?.` or `??`".to_string(),
                    suggestion: "use `x?.field` or `x ?? default`".to_string(),
                });
            }
            analyze_expr_suggestions(cond, source, out);
            analyze_expr_suggestions(then_expr, source, out);
            analyze_expr_suggestions(else_expr, source, out);
        }
        ExprKind::List(xs) | ExprKind::Interp(xs) => {
            for x in xs {
                analyze_expr_suggestions(x, source, out);
            }
        }
        ExprKind::Dict(es) => {
            for (k, v) in es {
                analyze_expr_suggestions(k, source, out);
                analyze_expr_suggestions(v, source, out);
            }
        }
        ExprKind::GetField(o, _) | ExprKind::OptGetField(o, _) | ExprKind::Unary(_, o) => {
            analyze_expr_suggestions(o, source, out);
        }
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => {
            analyze_expr_suggestions(a, source, out);
            analyze_expr_suggestions(b, source, out);
        }
        ExprKind::Slice(a, b, c) => {
            analyze_expr_suggestions(a, source, out);
            analyze_expr_suggestions(b, source, out);
            analyze_expr_suggestions(c, source, out);
        }
        ExprKind::Closure { body, .. } => analyze_stmt_block(body, source, out),
        ExprKind::Try { body, handler, .. } => {
            analyze_stmt_block(body, source, out);
            analyze_stmt_block(handler, source, out);
        }
        ExprKind::Match { value, arms } => {
            analyze_expr_suggestions(value, source, out);
            for (_, b) in arms {
                analyze_stmt_block(b, source, out);
            }
        }
        ExprKind::None
        | ExprKind::Bool(_)
        | ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Str(_)
        | ExprKind::Ident(_) => {}
    }
}
