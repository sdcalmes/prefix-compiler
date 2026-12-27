//! Multi-file `use` module resolver and static linker.
//!
//! Resolves `use foo` / `use sub.bar` relative to the importing `.plang` file's directory,
//! enforces `pub` visibility across module boundaries, detects import cycles, deduplicates
//! diamond imports, and links everything into a single self-contained `Program` compiled
//! into one verified `.plbc` `CompiledModule`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::{
    AssignTarget, Expr, ExprKind, Pattern, Program, RouteDecl, Stmt, StmtKind, TopItem,
};
use crate::compiler::{CompileError, CompileOptions, compile_program_with_options};
use crate::ir::{CompiledModule, SidecarTables, Span};
use crate::parser::parse;

const VIRTUAL_STD_MODULES: &[&str] = &[
    "http", "json", "fs", "env", "time", "task", "math", "net", "re", "db",
];

/// Compile a `.plang` file from disk, resolving and linking any local `use` module imports.
pub fn compile_file(path: impl AsRef<Path>) -> Result<CompiledModule, CompileError> {
    compile_file_with_options(path, SidecarTables::new(), CompileOptions::default())
}

pub fn compile_file_with_options(
    path: impl AsRef<Path>,
    tables: SidecarTables,
    options: CompileOptions,
) -> Result<CompiledModule, CompileError> {
    let path = path.as_ref();
    let canonical = fs::canonicalize(path).map_err(|e| CompileError {
        message: format!("failed to read `{}`: {e}", path.display()),
        span: Span::default(),
    })?;
    let mut loader = ModuleLoader::default();
    let linked = loader.load_entry(&canonical)?;
    compile_program_with_options(&linked, tables, options)
}

#[derive(Default)]
struct ModuleLoader {
    loaded_paths: HashSet<PathBuf>,
    visiting: Vec<PathBuf>,
    linked_items: Vec<TopItem>,
    /// Exported public function map per module alias (`alias -> {sym -> qualified_name}`).
    module_pub_fns: HashMap<String, HashMap<String, String>>,
    /// Exported public type map per module alias (`alias -> {sym -> qualified_name}`).
    module_pub_types: HashMap<String, HashMap<String, String>>,
}

impl ModuleLoader {
    fn load_entry(&mut self, entry_path: &Path) -> Result<Program, CompileError> {
        let src = fs::read_to_string(entry_path).map_err(|e| CompileError {
            message: format!("failed to read `{}`: {e}", entry_path.display()),
            span: Span::default(),
        })?;
        let program = parse(&src).map_err(|e| CompileError {
            message: format!("{}: {}", entry_path.display(), e.message),
            span: e.span,
        })?;

        let base_dir = entry_path.parent().unwrap_or_else(|| Path::new("."));
        let mut entry_items = Vec::new();
        let mut imported_aliases: Vec<String> = Vec::new();

        for item in program.items {
            match item {
                TopItem::Use { module, span } => {
                    if let Some(mod_path) = resolve_module_path(base_dir, &module) {
                        let alias = module_alias(&module);
                        self.load_dependency(&mod_path, &module, &alias, span)?;
                        imported_aliases.push(alias);
                    } else if VIRTUAL_STD_MODULES.contains(&module.as_str()) {
                        entry_items.push(TopItem::Use { module, span });
                    } else {
                        return Err(CompileError {
                            message: format!(
                                "module `{module}` not found relative to `{}`",
                                base_dir.display()
                            ),
                            span,
                        });
                    }
                }
                TopItem::ExternCrate {
                    name,
                    version,
                    path,
                    features,
                    span,
                } => {
                    let resolved_path = path.map(|p| {
                        let pb = PathBuf::from(&p);
                        if pb.is_absolute() {
                            p
                        } else {
                            let joined = base_dir.join(pb);
                            fs::canonicalize(&joined)
                                .unwrap_or(joined)
                                .to_string_lossy()
                                .into_owned()
                        }
                    });
                    entry_items.push(TopItem::ExternCrate {
                        name,
                        version,
                        path: resolved_path,
                        features,
                        span,
                    });
                }
                other => entry_items.push(other),
            }
        }

        // Build visibility map for the entry file from its direct local imports
        let mut visible_fns: HashMap<(String, String), String> = HashMap::new();
        let mut visible_types: HashMap<String, String> = HashMap::new();
        for alias in &imported_aliases {
            if let Some(pub_fns) = self.module_pub_fns.get(alias) {
                for (sym, qualified) in pub_fns {
                    visible_fns.insert((alias.clone(), sym.clone()), qualified.clone());
                }
            }
            if let Some(pub_types) = self.module_pub_types.get(alias) {
                for (sym, qualified) in pub_types {
                    visible_types.insert(sym.clone(), qualified.clone());
                    visible_types.insert(format!("{alias}.{sym}"), qualified.clone());
                }
            }
        }

        // Check that entry does not access private functions of imported modules and rewrite imported type names
        let local_fn_map = HashMap::new();
        for item in &mut entry_items {
            rewrite_top_item(item, &local_fn_map, &visible_fns, &visible_types, &imported_aliases, &self.module_pub_fns)?;
        }

        let mut all_items = std::mem::take(&mut self.linked_items);
        all_items.extend(entry_items);
        Ok(Program { items: all_items })
    }

    fn load_dependency(
        &mut self,
        mod_path: &Path,
        module_name: &str,
        alias: &str,
        import_span: Span,
    ) -> Result<(), CompileError> {
        let canonical = fs::canonicalize(mod_path).map_err(|e| CompileError {
            message: format!("failed to read module `{module_name}`: {e}"),
            span: import_span,
        })?;

        if self.visiting.contains(&canonical) {
            return Err(CompileError {
                message: format!("circular module import detected involving `{module_name}`"),
                span: import_span,
            });
        }
        if self.loaded_paths.contains(&canonical) {
            return Ok(());
        }

        self.visiting.push(canonical.clone());

        let src = fs::read_to_string(&canonical).map_err(|e| CompileError {
            message: format!("failed to read `{}`: {e}", canonical.display()),
            span: import_span,
        })?;
        let program = parse(&src).map_err(|e| CompileError {
            message: format!("{}: {}", canonical.display(), e.message),
            span: e.span,
        })?;

        let base_dir = canonical.parent().unwrap_or_else(|| Path::new("."));
        let mut sub_aliases = Vec::new();
        let mut raw_items = Vec::new();

        for item in program.items {
            match item {
                TopItem::Use { module, span } => {
                    if let Some(sub_path) = resolve_module_path(base_dir, &module) {
                        let sub_alias = module_alias(&module);
                        self.load_dependency(&sub_path, &module, &sub_alias, span)?;
                        sub_aliases.push(sub_alias);
                    } else if VIRTUAL_STD_MODULES.contains(&module.as_str()) {
                        // Virtual std module inside dependency — nothing to link
                    } else {
                        return Err(CompileError {
                            message: format!(
                                "module `{module}` not found relative to `{}`",
                                base_dir.display()
                            ),
                            span,
                        });
                    }
                }
                TopItem::ExternCrate {
                    name,
                    version,
                    path,
                    features,
                    span,
                } => {
                    let resolved_path = path.map(|p| {
                        let pb = PathBuf::from(&p);
                        if pb.is_absolute() {
                            p
                        } else {
                            let joined = base_dir.join(pb);
                            fs::canonicalize(&joined)
                                .unwrap_or(joined)
                                .to_string_lossy()
                                .into_owned()
                        }
                    });
                    raw_items.push(TopItem::ExternCrate {
                        name,
                        version,
                        path: resolved_path,
                        features,
                        span,
                    });
                }
                TopItem::Stmt(s) => {
                    return Err(CompileError {
                        message: format!(
                            "imported module `{module_name}` may only contain `use`, `type`, `const`, `fn`, and `extern` declarations"
                        ),
                        span: s.span,
                    });
                }
                other => raw_items.push(other),
            }
        }

        // First pass over this module's items: assign mangled internal names & record `pub` exports
        let mut local_fns: HashMap<String, String> = HashMap::new();
        let mut local_consts: HashSet<String> = HashSet::new();
        let mut local_types: HashMap<String, String> = HashMap::new();
        let mut pub_fns: HashMap<String, String> = HashMap::new();
        let mut pub_types: HashMap<String, String> = HashMap::new();

        for item in &raw_items {
            match item {
                TopItem::FnDecl { public, name, .. } => {
                    let mangled = if *public {
                        format!("{alias}.{name}")
                    } else {
                        format!("{alias}::{name}")
                    };
                    local_fns.insert(name.clone(), mangled.clone());
                    if *public {
                        pub_fns.insert(name.clone(), mangled);
                    }
                }
                TopItem::ConstDecl { public, name, .. } => {
                    let mangled = if *public {
                        format!("{alias}.{name}")
                    } else {
                        format!("{alias}::{name}")
                    };
                    local_fns.insert(name.clone(), mangled.clone());
                    local_consts.insert(name.clone());
                    if *public {
                        pub_fns.insert(name.clone(), mangled);
                    }
                }
                TopItem::TypeDecl { public, name, .. } => {
                    let mangled = if *public {
                        format!("{alias}.{name}")
                    } else {
                        format!("{alias}::{name}")
                    };
                    local_types.insert(name.clone(), mangled.clone());
                    if *public {
                        pub_types.insert(name.clone(), mangled);
                    }
                }
                _ => {}
            }
        }

        // Build visibility map inside this dependency (its own items + its sub-imports)
        let mut visible_fns: HashMap<(String, String), String> = HashMap::new();
        let mut visible_types = local_types.clone();
        for sa in &sub_aliases {
            if let Some(pf) = self.module_pub_fns.get(sa) {
                for (sym, q) in pf {
                    visible_fns.insert((sa.clone(), sym.clone()), q.clone());
                }
            }
            if let Some(pt) = self.module_pub_types.get(sa) {
                for (sym, q) in pt {
                    visible_types.entry(sym.clone()).or_insert_with(|| q.clone());
                    visible_types.insert(format!("{sa}.{sym}"), q.clone());
                }
            }
        }

        for mut item in raw_items {
            if let TopItem::FnDecl { params, body, .. } = &item {
                let mut shadowed: HashSet<String> = params.iter().cloned().collect();
                check_no_const_assign_stmts(body, &mut shadowed, &local_consts)?;
            }
            rewrite_top_item(
                &mut item,
                &local_fns,
                &visible_fns,
                &visible_types,
                &sub_aliases,
                &self.module_pub_fns,
            )?;
            // Strip `pub` on linked dependency items so `<EXPORT>` isn't emitted for internal deps
            match &mut item {
                TopItem::FnDecl { public, name, .. } | TopItem::ConstDecl { public, name, .. } => {
                    if let Some(m) = local_fns.get(name) {
                        *name = m.clone();
                    }
                    *public = false;
                }
                TopItem::TypeDecl { public, name, .. } => {
                    if let Some(m) = local_types.get(name) {
                        *name = m.clone();
                    }
                    *public = false;
                }
                _ => {}
            }
            self.linked_items.push(item);
        }

        self.module_pub_fns.insert(alias.to_string(), pub_fns);
        self.module_pub_types.insert(alias.to_string(), pub_types);
        self.visiting.pop();
        self.loaded_paths.insert(canonical);
        Ok(())
    }
}

fn module_alias(module: &str) -> String {
    module.rsplit('.').next().unwrap_or(module).to_string()
}

fn resolve_module_path(base_dir: &Path, module: &str) -> Option<PathBuf> {
    let rel: PathBuf = module.split('.').collect();
    let direct = base_dir.join(&rel).with_extension("plang");
    if direct.is_file() {
        return Some(direct);
    }
    let nested = base_dir.join(&rel).join("mod.plang");
    if nested.is_file() {
        return Some(nested);
    }
    None
}

fn rewrite_top_item(
    item: &mut TopItem,
    local_fns: &HashMap<String, String>,
    visible_fns: &HashMap<(String, String), String>,
    visible_types: &HashMap<String, String>,
    imported_aliases: &[String],
    all_pub_fns: &HashMap<String, HashMap<String, String>>,
) -> Result<(), CompileError> {
    match item {
        TopItem::TypeDecl { fields, .. } => {
            for (_, ty) in fields.iter_mut() {
                if let Some(mapped) = visible_types.get(ty.as_str()) {
                    *ty = mapped.clone();
                }
            }
        }
        TopItem::ConstDecl { value, .. } => {
            let shadowed = HashSet::new();
            rewrite_expr(
                value,
                &shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        TopItem::FnDecl { params, body, .. } => {
            let mut shadowed: HashSet<String> = params.iter().cloned().collect();
            rewrite_stmts(
                body,
                &mut shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        TopItem::Stmt(stmt) => {
            let mut shadowed = HashSet::new();
            rewrite_stmt(
                stmt,
                &mut shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        TopItem::Use { .. } | TopItem::ExternCrate { .. } | TopItem::ExternFn { .. } => {}
    }
    Ok(())
}

fn rewrite_stmts(
    stmts: &mut [Stmt],
    shadowed: &mut HashSet<String>,
    local_fns: &HashMap<String, String>,
    visible_fns: &HashMap<(String, String), String>,
    visible_types: &HashMap<String, String>,
    imported_aliases: &[String],
    all_pub_fns: &HashMap<String, HashMap<String, String>>,
) -> Result<(), CompileError> {
    for s in stmts {
        rewrite_stmt(
            s,
            shadowed,
            local_fns,
            visible_fns,
            visible_types,
            imported_aliases,
            all_pub_fns,
        )?;
    }
    Ok(())
}

fn rewrite_stmt(
    stmt: &mut Stmt,
    shadowed: &mut HashSet<String>,
    local_fns: &HashMap<String, String>,
    visible_fns: &HashMap<(String, String), String>,
    visible_types: &HashMap<String, String>,
    imported_aliases: &[String],
    all_pub_fns: &HashMap<String, HashMap<String, String>>,
) -> Result<(), CompileError> {
    match &mut stmt.kind {
        StmtKind::Assign { target, value } => {
            rewrite_expr(
                value,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            match target {
                AssignTarget::Var(name) => {
                    shadowed.insert(name.clone());
                }
                AssignTarget::Field(o, field) => {
                    if let ExprKind::Ident(ns) = &o.kind
                        && !shadowed.contains(ns.as_str())
                        && imported_aliases.iter().any(|a| a == ns)
                    {
                        return Err(CompileError {
                            message: format!(
                                "cannot assign to immutable module symbol `{ns}.{field}`"
                            ),
                            span: stmt.span,
                        });
                    }
                    rewrite_expr(
                        o,
                        shadowed,
                        local_fns,
                        visible_fns,
                        visible_types,
                        imported_aliases,
                        all_pub_fns,
                    )?;
                }
                AssignTarget::Index(c, i) => {
                    rewrite_expr(
                        c,
                        shadowed,
                        local_fns,
                        visible_fns,
                        visible_types,
                        imported_aliases,
                        all_pub_fns,
                    )?;
                    rewrite_expr(
                        i,
                        shadowed,
                        local_fns,
                        visible_fns,
                        visible_types,
                        imported_aliases,
                        all_pub_fns,
                    )?;
                }
            }
        }
        StmtKind::CompoundAssign { target, value, .. } => {
            rewrite_expr(
                value,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            match target {
                AssignTarget::Var(_) => {}
                AssignTarget::Field(o, field) => {
                    if let ExprKind::Ident(ns) = &o.kind
                        && !shadowed.contains(ns.as_str())
                        && imported_aliases.iter().any(|a| a == ns)
                    {
                        return Err(CompileError {
                            message: format!(
                                "cannot assign to immutable module symbol `{ns}.{field}`"
                            ),
                            span: stmt.span,
                        });
                    }
                    rewrite_expr(
                        o,
                        shadowed,
                        local_fns,
                        visible_fns,
                        visible_types,
                        imported_aliases,
                        all_pub_fns,
                    )?;
                }
                AssignTarget::Index(c, i) => {
                    rewrite_expr(
                        c,
                        shadowed,
                        local_fns,
                        visible_fns,
                        visible_types,
                        imported_aliases,
                        all_pub_fns,
                    )?;
                    rewrite_expr(
                        i,
                        shadowed,
                        local_fns,
                        visible_fns,
                        visible_types,
                        imported_aliases,
                        all_pub_fns,
                    )?;
                }
            }
        }
        StmtKind::If {
            cond,
            then_body,
            elifs,
            else_body,
        } => {
            rewrite_expr(
                cond,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            let mut s1 = shadowed.clone();
            rewrite_stmts(
                then_body,
                &mut s1,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            for (c, b) in elifs {
                rewrite_expr(
                    c,
                    shadowed,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
                let mut s2 = shadowed.clone();
                rewrite_stmts(
                    b,
                    &mut s2,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
            if let Some(eb) = else_body {
                let mut s3 = shadowed.clone();
                rewrite_stmts(
                    eb,
                    &mut s3,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
        }
        StmtKind::Match { value, arms } => {
            rewrite_expr(
                value,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            for (pat, body) in arms {
                if let Pattern::TypeName(tn) = pat
                    && let Some(mapped) = visible_types.get(tn.as_str())
                {
                    *tn = mapped.clone();
                }
                let mut s1 = shadowed.clone();
                rewrite_stmts(
                    body,
                    &mut s1,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
        }
        StmtKind::For { var, iter, body } => {
            rewrite_expr(
                iter,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            let mut s1 = shadowed.clone();
            s1.insert(var.clone());
            rewrite_stmts(
                body,
                &mut s1,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        StmtKind::While { cond, body } => {
            rewrite_expr(
                cond,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            let mut s1 = shadowed.clone();
            rewrite_stmts(
                body,
                &mut s1,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        StmtKind::Try {
            body,
            catch_var,
            handler,
        } => {
            let mut s1 = shadowed.clone();
            rewrite_stmts(
                body,
                &mut s1,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            let mut s2 = shadowed.clone();
            s2.insert(catch_var.clone());
            rewrite_stmts(
                handler,
                &mut s2,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        StmtKind::Defer(body) => {
            let mut s1 = shadowed.clone();
            rewrite_stmts(
                body,
                &mut s1,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        StmtKind::Route(RouteDecl {
            body_schema,
            req_param,
            body,
            ..
        }) => {
            if let Some(fields) = body_schema {
                for (_, ty) in fields.iter_mut() {
                    if let Some(mapped) = visible_types.get(ty.as_str()) {
                        *ty = mapped.clone();
                    }
                }
            }
            let mut s1 = shadowed.clone();
            s1.insert(req_param.clone());
            rewrite_stmts(
                body,
                &mut s1,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        StmtKind::Return(Some(e))
        | StmtKind::Fail(e)
        | StmtKind::Say(e)
        | StmtKind::Out(e)
        | StmtKind::Expr(e) => {
            rewrite_expr(
                e,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        StmtKind::Return(None) | StmtKind::Break | StmtKind::Continue => {}
    }
    Ok(())
}

fn rewrite_expr(
    expr: &mut Expr,
    shadowed: &HashSet<String>,
    local_fns: &HashMap<String, String>,
    visible_fns: &HashMap<(String, String), String>,
    visible_types: &HashMap<String, String>,
    imported_aliases: &[String],
    all_pub_fns: &HashMap<String, HashMap<String, String>>,
) -> Result<(), CompileError> {
    let sp = expr.span;
    match &mut expr.kind {
        ExprKind::Ident(name) => {
            if !shadowed.contains(name.as_str()) {
                if let Some(mapped) = local_fns.get(name.as_str()) {
                    *name = mapped.clone();
                } else if let Some(mapped) = visible_types.get(name.as_str()) {
                    *name = mapped.clone();
                }
            }
        }
        ExprKind::GetField(obj, field) => {
            if let ExprKind::Ident(ns) = &obj.kind
                && !shadowed.contains(ns.as_str())
                && imported_aliases.iter().any(|a| a == ns)
            {
                if let Some(qualified) = visible_fns.get(&(ns.clone(), field.clone())) {
                    expr.kind = ExprKind::Ident(qualified.clone());
                    return Ok(());
                }
                let tkey = format!("{ns}.{field}");
                if let Some(qualified_ty) = visible_types.get(&tkey) {
                    expr.kind = ExprKind::Ident(qualified_ty.clone());
                    return Ok(());
                }
                if all_pub_fns.contains_key(ns) {
                    return Err(CompileError {
                        message: format!(
                            "symbol `{field}` is private or not exported by module `{ns}`"
                        ),
                        span: sp,
                    });
                }
            }
            rewrite_expr(
                obj,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        ExprKind::OptGetField(o, _) | ExprKind::Unary(_, o) => {
            rewrite_expr(
                o,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => {
            rewrite_expr(
                a,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            rewrite_expr(
                b,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        ExprKind::Slice(a, b, c)
        | ExprKind::IfExpr {
            cond: a,
            then_expr: b,
            else_expr: c,
        } => {
            rewrite_expr(
                a,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            rewrite_expr(
                b,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            rewrite_expr(
                c,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        ExprKind::Interp(xs) | ExprKind::List(xs) => {
            for x in xs {
                rewrite_expr(
                    x,
                    shadowed,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
        }
        ExprKind::Rec(pairs) => {
            for (_, v) in pairs {
                rewrite_expr(
                    v,
                    shadowed,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
        }
        ExprKind::Dict(pairs) => {
            for (k, v) in pairs {
                rewrite_expr(
                    k,
                    shadowed,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
                rewrite_expr(
                    v,
                    shadowed,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
        }
        ExprKind::Call { callee, args } => {
            rewrite_expr(
                callee,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            for a in args {
                rewrite_expr(
                    a,
                    shadowed,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
        }
        ExprKind::Pipe {
            lhs,
            rhs_callee,
            rhs_args,
        } => {
            rewrite_expr(
                lhs,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            if let Some(c) = rhs_callee {
                rewrite_expr(
                    c,
                    shadowed,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
            for a in rhs_args {
                rewrite_expr(
                    a,
                    shadowed,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
        }
        ExprKind::Closure { params, body } => {
            let mut s1 = shadowed.clone();
            for p in params {
                s1.insert(p.clone());
            }
            rewrite_stmts(
                body,
                &mut s1,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        ExprKind::Try {
            body,
            catch_var,
            handler,
        } => {
            let mut s1 = shadowed.clone();
            rewrite_stmts(
                body,
                &mut s1,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            let mut s2 = shadowed.clone();
            s2.insert(catch_var.clone());
            rewrite_stmts(
                handler,
                &mut s2,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
        }
        ExprKind::Match { value, arms } => {
            rewrite_expr(
                value,
                shadowed,
                local_fns,
                visible_fns,
                visible_types,
                imported_aliases,
                all_pub_fns,
            )?;
            for (pat, body) in arms {
                if let Pattern::TypeName(tn) = pat
                    && let Some(mapped) = visible_types.get(tn.as_str())
                {
                    *tn = mapped.clone();
                }
                let mut s1 = shadowed.clone();
                rewrite_stmts(
                    body,
                    &mut s1,
                    local_fns,
                    visible_fns,
                    visible_types,
                    imported_aliases,
                    all_pub_fns,
                )?;
            }
        }
        ExprKind::None
        | ExprKind::Bool(_)
        | ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Str(_) => {}
    }
    Ok(())
}

fn check_no_const_assign_stmts(
    stmts: &[Stmt],
    shadowed: &mut HashSet<String>,
    local_consts: &HashSet<String>,
) -> Result<(), CompileError> {
    if local_consts.is_empty() {
        return Ok(());
    }
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::Assign {
                target: AssignTarget::Var(name),
                ..
            } => {
                if !shadowed.contains(name.as_str()) && local_consts.contains(name.as_str()) {
                    return Err(CompileError {
                        message: format!("cannot reassign immutable constant `{name}`"),
                        span: stmt.span,
                    });
                }
                shadowed.insert(name.clone());
            }
            StmtKind::CompoundAssign { target, .. } => {
                if let AssignTarget::Var(name) = target
                    && !shadowed.contains(name.as_str())
                    && local_consts.contains(name.as_str())
                {
                    return Err(CompileError {
                        message: format!("cannot reassign immutable constant `{name}`"),
                        span: stmt.span,
                    });
                }
            }
            StmtKind::If {
                then_body,
                elifs,
                else_body,
                ..
            } => {
                let mut s1 = shadowed.clone();
                check_no_const_assign_stmts(then_body, &mut s1, local_consts)?;
                for (_, b) in elifs {
                    let mut s2 = shadowed.clone();
                    check_no_const_assign_stmts(b, &mut s2, local_consts)?;
                }
                if let Some(eb) = else_body {
                    let mut s3 = shadowed.clone();
                    check_no_const_assign_stmts(eb, &mut s3, local_consts)?;
                }
            }
            StmtKind::Match { arms, .. } => {
                for (_, b) in arms {
                    let mut s1 = shadowed.clone();
                    check_no_const_assign_stmts(b, &mut s1, local_consts)?;
                }
            }
            StmtKind::For { var, body, .. } => {
                let mut s1 = shadowed.clone();
                s1.insert(var.clone());
                check_no_const_assign_stmts(body, &mut s1, local_consts)?;
            }
            StmtKind::While { body, .. } | StmtKind::Defer(body) => {
                let mut s1 = shadowed.clone();
                check_no_const_assign_stmts(body, &mut s1, local_consts)?;
            }
            StmtKind::Try {
                body,
                catch_var,
                handler,
            } => {
                let mut s1 = shadowed.clone();
                check_no_const_assign_stmts(body, &mut s1, local_consts)?;
                let mut s2 = shadowed.clone();
                s2.insert(catch_var.clone());
                check_no_const_assign_stmts(handler, &mut s2, local_consts)?;
            }
            StmtKind::Route(r) => {
                let mut s1 = shadowed.clone();
                s1.insert(r.req_param.clone());
                check_no_const_assign_stmts(&r.body, &mut s1, local_consts)?;
            }
            _ => {}
        }
    }
    Ok(())
}
