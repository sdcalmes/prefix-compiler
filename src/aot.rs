//! Tier 3 AOT Native Compiler: lowers a verified v0.1 `CompiledModule` (Prefix AST IR)
//! directly into standalone, zero-dependency Rust source and compiles it via `rustc -O`
//! into a native executable.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::intrinsics::{FIRST_USER_FN_ID, is_ext_intrinsic};
use crate::ir::{
    CompiledModule, ExternFn, ExternType, NumValue, Token, decode_num_payload,
    peek_resolved_token, read_resolved_token,
};
use crate::opcode::Opcode;
use crate::vm::skip_node;

const AOT_RUNTIME_TEMPLATE: &str = include_str!("aot_runtime.rs");
const NET_NATIVE_SRC: &str = include_str!("net_native.rs");
const REGEX_ENGINE_SRC: &str = include_str!("regex_engine.rs");
const SQLITE_NATIVE_SRC: &str = include_str!("sqlite_native.rs");
const TLS_NATIVE_SRC: &str = include_str!("tls_native.rs");

/// Build configuration for Tier 3 AOT native compilation.
#[derive(Debug, Clone, Default)]
pub struct AotBuildOptions {
    /// Generate a Cargo project (`Cargo.toml` + `src/main.rs` + `src/aot_runtime.rs`) and build
    /// with `cargo build --release`. Automatically enabled when `extern crate` is declared.
    pub cargo_mode: bool,
    /// Optional directory where the generated Cargo project is written and preserved.
    pub cargo_dir: Option<PathBuf>,
    /// Enable native OpenSSL HTTPS/TLS support in `http.fetch` (`--tls`).
    pub enable_tls: bool,
    /// Enable embedded SQLite support for `db.*` (`--sqlite`).
    pub enable_sqlite: bool,
    /// Optional base directory of the source `.plang` file for resolving relative `extern crate` paths.
    pub source_dir: Option<PathBuf>,
}

/// Detailed timing and artifact-size breakdown for `prefix-compiler build --report`.
#[derive(Debug, Clone)]
pub struct AotBuildReport {
    pub mode: String,
    pub output_path: String,
    pub ir_tokens: usize,
    pub generated_rs_bytes: usize,
    pub binary_bytes: u64,
    pub codegen_rs_ms: f64,
    pub compile_native_ms: f64,
    pub total_ms: f64,
}

/// Entry-point generation mode for Tier 3 AOT binaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AotHarnessMode {
    /// Normal executable calling `fn main` (or bare expression).
    Normal,
    /// Test harness executable taking `<fn_name>` as CLI arg 1 and invoking it.
    TestRunner,
    /// Micro-benchmark harness taking `<fn_name> <warmup> <iters>` and printing per-iter ns.
    BenchRunner,
}

/// Emit a complete, self-contained Rust source file for `module` (default pure zero-dep mode).
pub fn emit_rust(module: &CompiledModule) -> Result<String, String> {
    emit_rust_with_options(module, &AotBuildOptions::default())
}

/// Emit a complete, self-contained Rust source file for `module` with custom AOT options.
pub fn emit_rust_with_options(
    module: &CompiledModule,
    opts: &AotBuildOptions,
) -> Result<String, String> {
    emit_rust_with_harness(module, opts, AotHarnessMode::Normal)
}

/// Emit a complete, self-contained Rust source file for `module` with a custom harness `main()`.
pub fn emit_rust_with_harness(
    module: &CompiledModule,
    opts: &AotBuildOptions,
    harness: AotHarnessMode,
) -> Result<String, String> {
    let generated_body = emit_generated_module_code_with_harness(module, harness)?;
    let mut out = String::with_capacity(
        AOT_RUNTIME_TEMPLATE.len()
            + NET_NATIVE_SRC.len()
            + REGEX_ENGINE_SRC.len()
            + generated_body.len()
            + 1024,
    );
    out.push_str(AOT_RUNTIME_TEMPLATE);
    out.push_str("\nmod net_native {\n");
    out.push_str(NET_NATIVE_SRC);
    out.push_str("\n}\n\nmod regex_engine {\n");
    out.push_str(REGEX_ENGINE_SRC);
    out.push_str("\n}\n");
    if opts.enable_sqlite {
        out.push_str("\n#[cfg(any(plang_sqlite, feature = \"plang_sqlite\"))]\nmod sqlite_native {\n");
        out.push_str(SQLITE_NATIVE_SRC);
        out.push_str("\n}\n");
    }
    if opts.enable_tls {
        out.push_str("\n#[cfg(any(plang_tls, feature = \"plang_tls\"))]\nmod tls_native {\n");
        out.push_str(TLS_NATIVE_SRC);
        out.push_str("\n}\n");
    }
    out.push_str(&generated_body);
    Ok(out)
}

fn emit_extern_wrapper(out: &mut String, ef: &ExternFn) {
    let arity = ef.params.len();
    let _ = writeln!(
        out,
        "fn ext_fn_{}(rt: &mut Rt, args: &[Val]) -> Res {{",
        ef.fn_id
    );
    let _ = writeln!(
        out,
        "    if args.len() != {arity} {{ return Err(Sig::Throw(Val::Str(Rc::from(format!(\"extern fn `{}` expects {arity} args, got {{}}\", args.len()))))); }}",
        ef.name
    );
    let mut call_args = Vec::with_capacity(arity);
    for (i, (_pname, pty)) in ef.params.iter().enumerate() {
        match pty {
            ExternType::Int => {
                let _ = writeln!(out, "    let __a{i} = ext_to_i64(&args[{i}])?;");
                call_args.push(format!("__a{i}"));
            }
            ExternType::Flt => {
                let _ = writeln!(out, "    let __a{i} = ext_to_f64(&args[{i}])?;");
                call_args.push(format!("__a{i}"));
            }
            ExternType::Bool => {
                let _ = writeln!(out, "    let __a{i} = ext_to_bool(&args[{i}])?;");
                call_args.push(format!("__a{i}"));
            }
            ExternType::Str => {
                let _ = writeln!(out, "    let __a{i} = ext_to_str(&args[{i}])?;");
                call_args.push(format!("__a{i}"));
            }
            ExternType::Bytes => {
                let _ = writeln!(out, "    let __a{i} = ext_to_bytes(&args[{i}])?;");
                call_args.push(format!("__a{i}.as_slice()"));
            }
            ExternType::None => {
                call_args.push("()".to_string());
            }
            ExternType::Any => {
                let _ = writeln!(out, "    let __a{i} = args[{i}].format_rt(rt);");
                call_args.push(format!("__a{i}"));
            }
            ExternType::ListInt => {
                let _ = writeln!(out, "    let __a{i} = ext_to_list_i64(&args[{i}])?;");
                call_args.push(format!("__a{i}.as_slice()"));
            }
            ExternType::ListFlt => {
                let _ = writeln!(out, "    let __a{i} = ext_to_list_f64(&args[{i}])?;");
                call_args.push(format!("__a{i}.as_slice()"));
            }
            ExternType::ListStr | ExternType::ListAny => {
                let _ = writeln!(out, "    let __a{i} = ext_to_list_str(rt, &args[{i}])?;");
                call_args.push(format!("__a{i}"));
            }
            ExternType::Rec => {
                let _ = writeln!(out, "    let __a{i} = ext_to_rec_map(rt, &args[{i}])?;");
                call_args.push(format!("__a{i}"));
            }
            ExternType::DictStr => {
                let _ = writeln!(out, "    let __a{i} = ext_to_dict_str(rt, &args[{i}])?;");
                call_args.push(format!("__a{i}"));
            }
            ExternType::DictInt => {
                let _ = writeln!(out, "    let __a{i} = ext_to_dict_i64(rt, &args[{i}])?;");
                call_args.push(format!("__a{i}"));
            }
            ExternType::DictFlt => {
                let _ = writeln!(out, "    let __a{i} = ext_to_dict_f64(rt, &args[{i}])?;");
                call_args.push(format!("__a{i}"));
            }
        }
    }
    if ef.fallible {
        let _ = writeln!(
            out,
            "    let __ret = {}({}).map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string()))))?;",
            ef.rust_path,
            call_args.join(", ")
        );
    } else {
        let _ = writeln!(
            out,
            "    let __ret = {}({});",
            ef.rust_path,
            call_args.join(", ")
        );
    }
    match ef.ret {
        ExternType::Int => out.push_str("    Ok(Val::Int(__ret as i64))\n"),
        ExternType::Flt => out.push_str("    Ok(Val::Float(__ret as f64))\n"),
        ExternType::Bool => out.push_str("    Ok(Val::Bool(__ret))\n"),
        ExternType::Str => out.push_str("    Ok(Val::Str(Rc::from(__ret)))\n"),
        ExternType::Bytes => {
            out.push_str("    Ok(Val::Bytes(Rc::new(RefCell::new(Vec::<u8>::from(__ret)))))\n")
        }
        ExternType::None => out.push_str("    let _ = __ret;\n    Ok(Val::None)\n"),
        ExternType::Any => out.push_str("    Ok(Val::Str(Rc::from(__ret.to_string())))\n"),
        ExternType::ListInt => out.push_str("    Ok(ext_from_list_i64(__ret))\n"),
        ExternType::ListFlt => out.push_str("    Ok(ext_from_list_f64(__ret))\n"),
        ExternType::ListStr | ExternType::ListAny => {
            out.push_str("    Ok(ext_from_list_str(__ret))\n")
        }
        ExternType::Rec => out.push_str("    Ok(ext_from_rec_map(rt, __ret))\n"),
        ExternType::DictStr => out.push_str("    Ok(ext_from_dict_str(__ret))\n"),
        ExternType::DictInt => out.push_str("    Ok(ext_from_dict_i64(__ret))\n"),
        ExternType::DictFlt => out.push_str("    Ok(ext_from_dict_f64(__ret))\n"),
    }
    out.push_str("}\n\n");
}

fn emit_generated_module_code(module: &CompiledModule) -> Result<String, String> {
    emit_generated_module_code_with_harness(module, AotHarnessMode::Normal)
}

fn emit_generated_module_code_with_harness(
    module: &CompiledModule,
    harness: AotHarnessMode,
) -> Result<String, String> {
    let mut out = String::with_capacity(module.tokens.len() * 24 + 512);
    out.push_str("\n// =============================================================================\n");
    out.push_str("// Generated AOT Module Code\n");
    out.push_str("// =============================================================================\n\n");

    // 1. Emit sidecar tables (STRS, KEYS, TYPES)
    out.push_str("static STRS: &[&str] = &[\n");
    for s in &module.tables.strs {
        let _ = writeln!(out, "    {s:?},");
    }
    out.push_str("];\n\n");

    out.push_str("static KEYS: &[&str] = &[\n");
    for k in &module.tables.keys {
        let _ = writeln!(out, "    {k:?},");
    }
    out.push_str("];\n\n");

    out.push_str("static TYPES: &[(&str, &[(u16, u16)])] = &[\n");
    for t in &module.tables.types {
        let _ = write!(out, "    ({:?}, &[", t.name);
        for &(k, ty) in &t.fields {
            let _ = write!(out, "({k}, {ty}), ");
        }
        out.push_str("]),\n");
    }
    out.push_str("];\n\n");

    // 2. Discover top-level <DEF> functions vs bare script expression
    let mut fn_defs: Vec<(u16, u8, usize, usize)> = Vec::new(); // (id, arity, body_start, body_end)
    let mut fn_arities: HashMap<u16, u8> = HashMap::new();
    let mut bare_expr: Option<(usize, usize)> = None;

    let mut pos = 0usize;
    let tokens = &module.tokens;
    while pos < tokens.len() {
        match tokens[pos] {
            Token::Op(Opcode::Use) | Token::Op(Opcode::Export) => {
                pos += 1;
                let _ = read_resolved_token(tokens, &mut pos)?;
            }
            Token::Op(Opcode::Type) => {
                pos += 1;
                let _ = read_resolved_token(tokens, &mut pos)?; // T:id
                let n = match tokens.get(pos) {
                    Some(&Token::Arity(n)) => {
                        pos += 1;
                        n as usize
                    }
                    other => return Err(format!("expected Arity in <TYPE>, got {other:?}")),
                };
                for _ in 0..(n * 2) {
                    let _ = read_resolved_token(tokens, &mut pos)?;
                }
            }
            Token::Op(Opcode::Def) => {
                pos += 1;
                let fn_id = match read_resolved_token(tokens, &mut pos)? {
                    Token::Fn(id) => id,
                    other => return Err(format!("expected FnId after <DEF>, got {other:?}")),
                };
                let arity = match tokens.get(pos) {
                    Some(&Token::Arity(a)) => {
                        pos += 1;
                        a
                    }
                    other => return Err(format!("expected Arity after <DEF> #{fn_id}, got {other:?}")),
                };
                let body_start = pos;
                skip_node(tokens, &mut pos)?;
                let body_end = pos;
                fn_defs.push((fn_id, arity, body_start, body_end));
                fn_arities.insert(fn_id, arity);
            }
            _ => {
                let start = pos;
                skip_node(tokens, &mut pos)?;
                bare_expr = Some((start, pos));
            }
        }
    }

    // 3. Emit each user function as a native Rust `fn fn_<id>(rt: &mut Rt, p0: &Val, ...) -> Res`
    let mut const_slots: HashMap<u16, (usize, String)> = HashMap::new();
    let mut const_order: Vec<u16> = Vec::new();
    for &(fn_id, arity, _, _) in &fn_defs {
        if arity == 0
            && let Some(fname) = module.tables.fn_name(fn_id)
            && let Some(disp) = fname.strip_prefix(crate::compiler::CONST_FN_PREFIX)
        {
            let slot = const_order.len();
            const_order.push(fn_id);
            const_slots.insert(fn_id, (slot, disp.to_string()));
        }
    }

    let mut cg = Codegen {
        tokens,
        strs: &module.tables.strs,
        fn_arities: &fn_arities,
        next_var: 0,
    };

    for &(fn_id, arity, body_start, body_end) in &fn_defs {
        let body_slice = &tokens[body_start..body_end];
        let has_defer = slice_contains_any(body_slice, &[Opcode::Defer]);
        let needs_ret_sig =
            has_defer || (slice_contains_any(body_slice, &[Opcode::Ret]) && slice_contains_any(body_slice, &[Opcode::Try]));
        let _ = write!(out, "#[inline]\nfn fn_{fn_id}(rt: &mut Rt");
        for i in 0..arity {
            let _ = write!(out, ", p{i}: &Val");
        }
        out.push_str(") -> Res {\n");

        let mut ctx = FnCtx {
            param_is_ref: true,
            fn_needs_ret_sig: needs_ret_sig,
            locals: Vec::new(),
            in_try_depth: 0,
        };
        let mut cur = body_start;
        let expr_code = cg.emit_expr(&mut cur, &mut ctx)?;
        if cur != body_end {
            return Err(format!(
                "AOT codegen consumed up to {cur}, expected {body_end} in fn #{fn_id}"
            ));
        }

        if let Some((slot, disp)) = const_slots.get(&fn_id) {
            let _ = writeln!(out, "    if let Some(v) = rt.const_cache.get({slot}).and_then(|o| o.as_ref()) {{");
            out.push_str("        return Ok(v.clone());\n");
            out.push_str("    }\n");
            let _ = writeln!(out, "    if rt.const_initializing.get({slot}).copied().unwrap_or(false) {{");
            let _ = writeln!(
                out,
                "        return Err(Sig::Err(format!(\"circular constant initialization involving `{disp}`\")));"
            );
            out.push_str("    }\n");
            let _ = writeln!(out, "    if rt.const_cache.len() <= {slot} {{ rt.init_const_slots({slot} + 1); }}");
            let _ = writeln!(out, "    rt.const_initializing[{slot}] = true;");
            out.push_str("    let __const_res = rt.with_call_depth(|rt| {\n");
            if needs_ret_sig {
                if has_defer {
                    out.push_str("        let __defer_base = rt.defers.len();\n");
                }
                let _ = writeln!(out, "        let __res: Res = (|| -> Res {{ Ok({expr_code}) }})();");
                if has_defer {
                    out.push_str("        if rt.defers.len() > __defer_base {\n");
                    out.push_str("            rt.run_defers(__defer_base);\n");
                    out.push_str("        }\n");
                }
                out.push_str("        match __res {\n");
                out.push_str("            Ok(v) | Err(Sig::Ret(v)) => Ok(v),\n");
                out.push_str("            Err(e) => Err(e),\n");
                out.push_str("        }\n");
            } else {
                let _ = writeln!(out, "        Ok({expr_code})");
            }
            out.push_str("    });\n");
            let _ = writeln!(out, "    rt.const_initializing[{slot}] = false;");
            out.push_str("    let __const_val = __const_res?;\n");
            let _ = writeln!(out, "    rt.const_cache[{slot}] = Some(__const_val.clone());");
            out.push_str("    Ok(__const_val)\n");
            out.push_str("}\n\n");
            continue;
        }

        out.push_str("    rt.with_call_depth(|rt| {\n");
        if needs_ret_sig {
            if has_defer {
                out.push_str("        let __defer_base = rt.defers.len();\n");
            }
            let _ = writeln!(out, "        let __res: Res = (|| -> Res {{ Ok({expr_code}) }})();");
            if has_defer {
                out.push_str("        if rt.defers.len() > __defer_base {\n");
                out.push_str("            rt.run_defers(__defer_base);\n");
                out.push_str("        }\n");
            }
            out.push_str("        match __res {\n");
            out.push_str("            Ok(v) | Err(Sig::Ret(v)) => Ok(v),\n");
            out.push_str("            Err(e) => Err(e),\n");
            out.push_str("        }\n");
        } else {
            let _ = writeln!(out, "        Ok({expr_code})");
        }
        out.push_str("    })\n");
        out.push_str("}\n\n");
    }

    // 3a. Emit startup module-level constant initializer
    out.push_str("fn __init_all_consts(rt: &mut Rt) -> Res {\n");
    if !const_order.is_empty() {
        let _ = writeln!(out, "    rt.init_const_slots({});", const_order.len());
        for &cid in &const_order {
            let _ = writeln!(out, "    let _ = fn_{cid}(rt)?;");
        }
    }
    out.push_str("    Ok(Val::None)\n}\n\n");

    // 3b. Emit typed marshaling wrappers for `extern fn` declarations
    for ef in &module.externs.fns {
        emit_extern_wrapper(&mut out, ef);
    }

    // 4. Emit bare expression runner if module had no `#main`
    if let Some((start, end)) = bare_expr {
        out.push_str("fn __run_bare(rt: &mut Rt) -> Res {\n");
        let mut ctx = FnCtx {
            param_is_ref: true,
            fn_needs_ret_sig: true,
            locals: Vec::new(),
            in_try_depth: 0,
        };
        let mut cur = start;
        let expr_code = cg.emit_expr(&mut cur, &mut ctx)?;
        if cur != end {
            return Err("AOT codegen mismatch on bare expression".to_string());
        }
        out.push_str("    let __defer_base = rt.defers.len();\n");
        let _ = writeln!(out, "    let __res: Res = (|| -> Res {{ Ok({expr_code}) }})();");
        out.push_str("    if rt.defers.len() > __defer_base {\n");
        out.push_str("        rt.run_defers(__defer_base);\n");
        out.push_str("    }\n");
        out.push_str("    match __res {\n");
        out.push_str("        Ok(v) | Err(Sig::Ret(v)) => Ok(v),\n");
        out.push_str("        Err(e) => Err(e),\n");
        out.push_str("    }\n");
        out.push_str("}\n\n");
    }

    // 5. Emit dynamic user-function, extern-function, and extended-stdlib dispatch table
    out.push_str("fn dispatch_user(rt: &mut Rt, id: u16, args: &[Val]) -> Res {\n");
    out.push_str("    match id {\n");
    for &(fn_id, arity, _, _) in &fn_defs {
        let _ = writeln!(out, "        {fn_id} => {{");
        let _ = writeln!(
            out,
            "            if args.len() != {arity} {{ return Err(Sig::Err(format!(\"function expects {arity} args, got {{}}\", args.len()))); }}"
        );
        let _ = write!(out, "            fn_{fn_id}(rt");
        for i in 0..arity {
            let _ = write!(out, ", &args[{i}]");
        }
        out.push_str(")\n        }\n");
    }
    for ef in &module.externs.fns {
        if !fn_arities.contains_key(&ef.fn_id) {
            let _ = writeln!(out, "        {} => ext_fn_{}(rt, args),", ef.fn_id, ef.fn_id);
        }
    }
    for (idx, name) in module.tables.fns.iter().enumerate() {
        let fid = FIRST_USER_FN_ID + idx as u16;
        if is_ext_intrinsic(name)
            && !fn_arities.contains_key(&fid)
            && module.externs.lookup_fn_by_id(fid).is_none()
        {
            let _ = writeln!(out, "        {fid} => rt_ext_intrinsic(rt, {name:?}, args),");
        }
    }
    out.push_str("        _ => Err(Sig::Err(format!(\"undefined function #{id}\"))),\n");
    out.push_str("    }\n}\n\n");

    // 6. Emit native `fn main()`
    let main_id = module
        .tables
        .lookup_user_fn("main")
        .filter(|id| fn_arities.contains_key(id));

    match harness {
        AotHarnessMode::Normal => {
            out.push_str("fn main() {\n");
            out.push_str("    let mut rt = Rt::new(STRS, KEYS, TYPES, dispatch_user);\n");
            out.push_str("    let res: Res = __init_all_consts(&mut rt).and_then(|_| {\n");
            if let Some(mid) = main_id {
                let _ = writeln!(out, "        fn_{mid}(&mut rt)");
            } else if bare_expr.is_some() {
                out.push_str("        __run_bare(&mut rt)\n");
            } else {
                out.push_str("        Ok(Val::None)\n");
            }
            out.push_str("    });\n");
            out.push_str("    match res {\n");
            out.push_str("        Ok(_) | Err(Sig::Ret(_)) => {}\n");
            out.push_str("        Err(Sig::Exit(code)) => std::process::exit(code),\n");
            out.push_str("        Err(Sig::Throw(v)) => {\n");
            out.push_str("            eprintln!(\"uncaught fault: {}\", v.format_rt(&rt));\n");
            out.push_str("            std::process::exit(1);\n");
            out.push_str("        }\n");
            out.push_str("        Err(Sig::Err(e)) => {\n");
            out.push_str("            eprintln!(\"runtime error: {e}\");\n");
            out.push_str("            std::process::exit(1);\n");
            out.push_str("        }\n");
            out.push_str("        Err(_) => {\n");
            out.push_str("            eprintln!(\"runtime error: unexpected loop signal\");\n");
            out.push_str("            std::process::exit(1);\n");
            out.push_str("        }\n");
            out.push_str("    }\n");
            out.push_str("}\n");
        }
        AotHarnessMode::TestRunner => {
            out.push_str("fn main() {\n");
            out.push_str("    let target = std::env::args().nth(1).unwrap_or_default();\n");
            out.push_str("    let mut rt = Rt::new(STRS, KEYS, TYPES, dispatch_user);\n");
            out.push_str("    let res: Res = __init_all_consts(&mut rt).and_then(|_| match target.as_str() {\n");
            for &(fn_id, arity, _, _) in &fn_defs {
                if arity == 0
                    && let Some(fname) = module.tables.fn_name(fn_id)
                {
                    let _ = writeln!(out, "        {fname:?} => fn_{fn_id}(&mut rt),");
                }
            }
            if bare_expr.is_some() {
                out.push_str("        \"<main>\" => __run_bare(&mut rt),\n");
            }
            out.push_str(
                "        other => Err(Sig::Err(format!(\"unknown test function `{other}`\"))),\n",
            );
            out.push_str("    });\n");
            out.push_str("    match res {\n");
            out.push_str("        Ok(_) | Err(Sig::Ret(_)) => {}\n");
            out.push_str("        Err(Sig::Exit(code)) => std::process::exit(code),\n");
            out.push_str("        Err(Sig::Throw(v)) => {\n");
            out.push_str("            eprintln!(\"uncaught fault: {}\", v.format_rt(&rt));\n");
            out.push_str("            std::process::exit(1);\n");
            out.push_str("        }\n");
            out.push_str("        Err(Sig::Err(e)) => {\n");
            out.push_str("            eprintln!(\"runtime error: {e}\");\n");
            out.push_str("            std::process::exit(1);\n");
            out.push_str("        }\n");
            out.push_str("        Err(_) => {\n");
            out.push_str("            eprintln!(\"runtime error: unexpected loop signal\");\n");
            out.push_str("            std::process::exit(1);\n");
            out.push_str("        }\n");
            out.push_str("    }\n");
            out.push_str("}\n");
        }
        AotHarnessMode::BenchRunner => {
            out.push_str("fn __invoke_bench(rt: &mut Rt, name: &str) -> Res {\n");
            out.push_str("    match name {\n");
            for &(fn_id, arity, _, _) in &fn_defs {
                if arity == 0
                    && let Some(fname) = module.tables.fn_name(fn_id)
                {
                    let _ = writeln!(out, "        {fname:?} => fn_{fn_id}(rt),");
                }
            }
            if bare_expr.is_some() {
                out.push_str("        \"<main>\" => __run_bare(rt),\n");
            }
            out.push_str(
                "        other => Err(Sig::Err(format!(\"unknown bench function `{other}`\"))),\n",
            );
            out.push_str("    }\n}\n\n");
            out.push_str("fn main() {\n");
            out.push_str("    let args: Vec<String> = std::env::args().collect();\n");
            out.push_str("    let target = args.get(1).map(String::as_str).unwrap_or(\"\");\n");
            out.push_str("    let warmup: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(3);\n");
            out.push_str("    let iters: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);\n");
            out.push_str("    let mut rt = Rt::new(STRS, KEYS, TYPES, dispatch_user);\n");
            out.push_str("    if let Err(e) = __init_all_consts(&mut rt) {\n");
            out.push_str("        match e {\n");
            out.push_str("            Sig::Throw(v) => { eprintln!(\"uncaught fault: {}\", v.format_rt(&rt)); std::process::exit(1); }\n");
            out.push_str("            Sig::Err(m) => { eprintln!(\"runtime error: {m}\"); std::process::exit(1); }\n");
            out.push_str("            Sig::Exit(c) => std::process::exit(c),\n");
            out.push_str("            _ => { eprintln!(\"runtime error: unexpected signal\"); std::process::exit(1); }\n");
            out.push_str("        }\n");
            out.push_str("    }\n");
            out.push_str("    for _ in 0..warmup {\n");
            out.push_str("        if let Err(e) = __invoke_bench(&mut rt, target) {\n");
            out.push_str("            match e {\n");
            out.push_str("                Sig::Ret(_) => {}\n");
            out.push_str("                Sig::Throw(v) => { eprintln!(\"uncaught fault: {}\", v.format_rt(&rt)); std::process::exit(1); }\n");
            out.push_str("                Sig::Err(m) => { eprintln!(\"runtime error: {m}\"); std::process::exit(1); }\n");
            out.push_str("                Sig::Exit(c) => std::process::exit(c),\n");
            out.push_str("                _ => { eprintln!(\"runtime error: unexpected signal\"); std::process::exit(1); }\n");
            out.push_str("            }\n");
            out.push_str("        }\n");
            out.push_str("    }\n");
            out.push_str("    for _ in 0..iters {\n");
            out.push_str("        let t0 = std::time::Instant::now();\n");
            out.push_str("        if let Err(e) = __invoke_bench(&mut rt, target) {\n");
            out.push_str("            match e {\n");
            out.push_str("                Sig::Ret(_) => {}\n");
            out.push_str("                Sig::Throw(v) => { eprintln!(\"uncaught fault: {}\", v.format_rt(&rt)); std::process::exit(1); }\n");
            out.push_str("                Sig::Err(m) => { eprintln!(\"runtime error: {m}\"); std::process::exit(1); }\n");
            out.push_str("                Sig::Exit(c) => std::process::exit(c),\n");
            out.push_str("                _ => { eprintln!(\"runtime error: unexpected signal\"); std::process::exit(1); }\n");
            out.push_str("            }\n");
            out.push_str("        }\n");
            out.push_str("        println!(\"__BENCH_NS__:{}\", t0.elapsed().as_nanos());\n");
            out.push_str("    }\n");
            out.push_str("}\n");
        }
    }

    Ok(out)
}

/// Compile `module` into a standalone optimized native binary at `out_bin` using `rustc -O`
/// (or automatically using Cargo when `extern crate` declarations are present).
/// If `emit_rs` is `Some(path)`, writes and preserves the generated Rust source there.
pub fn build_native_binary(
    module: &CompiledModule,
    out_bin: impl AsRef<Path>,
    emit_rs: Option<&Path>,
) -> Result<(), String> {
    build_native_binary_with_options(module, out_bin, emit_rs, &AotBuildOptions::default())
}

/// Compile `module` into a native binary with explicit Tier 3 AOT options (`--cargo`, `--tls`, `--sqlite`).
pub fn build_native_binary_with_options(
    module: &CompiledModule,
    out_bin: impl AsRef<Path>,
    emit_rs: Option<&Path>,
    opts: &AotBuildOptions,
) -> Result<(), String> {
    build_native_binary_with_report(module, out_bin, emit_rs, opts).map(|_| ())
}

/// Compile `module` into a native binary and return a detailed `AotBuildReport`.
pub fn build_native_binary_with_report(
    module: &CompiledModule,
    out_bin: impl AsRef<Path>,
    emit_rs: Option<&Path>,
    opts: &AotBuildOptions,
) -> Result<AotBuildReport, String> {
    build_aot_binary_internal(module, out_bin.as_ref(), emit_rs, opts, AotHarnessMode::Normal)
}

/// Compile `module` into a native AOT test or benchmark harness binary.
pub fn build_aot_harness_binary(
    module: &CompiledModule,
    out_bin: impl AsRef<Path>,
    opts: &AotBuildOptions,
    harness: AotHarnessMode,
) -> Result<AotBuildReport, String> {
    build_aot_binary_internal(module, out_bin.as_ref(), None, opts, harness)
}

fn build_aot_binary_internal(
    module: &CompiledModule,
    out_bin: &Path,
    emit_rs: Option<&Path>,
    opts: &AotBuildOptions,
    harness: AotHarnessMode,
) -> Result<AotBuildReport, String> {
    let t_total = std::time::Instant::now();
    if let Some(parent) = out_bin.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create output dir: {e}"))?;
    }

    let use_cargo = opts.cargo_mode || opts.cargo_dir.is_some() || !module.externs.crates.is_empty();
    if use_cargo && harness == AotHarnessMode::Normal {
        let t_build = std::time::Instant::now();
        build_cargo_binary(module, out_bin, emit_rs, opts)?;
        let compile_ms = t_build.elapsed().as_secs_f64() * 1000.0;
        let binary_bytes = fs::metadata(out_bin).map(|m| m.len()).unwrap_or(0);
        return Ok(AotBuildReport {
            mode: "cargo".to_string(),
            output_path: out_bin.to_string_lossy().into_owned(),
            ir_tokens: module.tokens.len(),
            generated_rs_bytes: 0,
            binary_bytes,
            codegen_rs_ms: 0.0,
            compile_native_ms: compile_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let t_codegen = std::time::Instant::now();
    let rs_src = emit_rust_with_harness(module, opts, harness)?;
    let codegen_rs_ms = t_codegen.elapsed().as_secs_f64() * 1000.0;
    let generated_rs_bytes = rs_src.len();

    let (rs_path, cleanup) = if let Some(p) = emit_rs {
        (p.to_path_buf(), false)
    } else {
        let uniq = format!(
            "prefix_aot_{}_{}.rs",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        (std::env::temp_dir().join(uniq), true)
    };

    if let Some(parent) = rs_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
    }

    fs::write(&rs_path, &rs_src)
        .map_err(|e| format!("failed to write generated Rust `{}`: {e}", rs_path.display()))?;

    let t_rustc = std::time::Instant::now();
    let mut cmd = Command::new("rustc");
    cmd.arg("-O")
        .arg("--edition=2024")
        .arg("-C")
        .arg("opt-level=3")
        .arg("-C")
        .arg("strip=symbols");
    if opts.enable_tls {
        cmd.arg("--cfg").arg("plang_tls");
    }
    if opts.enable_sqlite {
        cmd.arg("--cfg").arg("plang_sqlite");
    }
    let output = cmd
        .arg(&rs_path)
        .arg("-o")
        .arg(out_bin)
        .output()
        .map_err(|e| format!("failed to invoke `rustc`: {e}"))?;
    let compile_native_ms = t_rustc.elapsed().as_secs_f64() * 1000.0;

    if cleanup {
        let _ = fs::remove_file(&rs_path);
    }

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("rustc failed to compile AOT output:\n{stderr}"));
    }
    let binary_bytes = fs::metadata(out_bin).map(|m| m.len()).unwrap_or(0);
    Ok(AotBuildReport {
        mode: "rustc".to_string(),
        output_path: out_bin.to_string_lossy().into_owned(),
        ir_tokens: module.tokens.len(),
        generated_rs_bytes,
        binary_bytes,
        codegen_rs_ms,
        compile_native_ms,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
    })
}

fn build_cargo_binary(
    module: &CompiledModule,
    out_bin: &Path,
    emit_rs: Option<&Path>,
    opts: &AotBuildOptions,
) -> Result<(), String> {
    let (proj_dir, cleanup) = if let Some(ref dir) = opts.cargo_dir {
        (dir.clone(), false)
    } else {
        let uniq = format!(
            "prefix_aot_cargo_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        (std::env::temp_dir().join(uniq), true)
    };

    let src_dir = proj_dir.join("src");
    fs::create_dir_all(&src_dir)
        .map_err(|e| format!("failed to create Cargo project dir `{}`: {e}", src_dir.display()))?;

    // 1. Write Cargo.toml
    let bin_name = "plang_app";
    let mut cargo_toml = format!(
        "[package]\nname = \"{bin_name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n[features]\ndefault = []\nplang_tls = []\nplang_sqlite = []\n\n[profile.release]\nopt-level = 3\nstrip = true\n\n[dependencies]\n"
    );
    let base_dir = opts
        .source_dir
        .clone()
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    for c in &module.externs.crates {
        let mut parts = Vec::new();
        if let Some(ref v) = c.version {
            parts.push(format!("version = {v:?}"));
        }
        if let Some(ref p) = c.path {
            let pb = PathBuf::from(p);
            let abs = if pb.is_absolute() {
                pb
            } else {
                let joined = base_dir.join(pb);
                fs::canonicalize(&joined).unwrap_or(joined)
            };
            parts.push(format!("path = {:?}", abs.to_string_lossy()));
        }
        if !c.features.is_empty() {
            let feats: Vec<String> = c.features.iter().map(|f| format!("{f:?}")).collect();
            parts.push(format!("features = [{}]", feats.join(", ")));
        }
        if parts.is_empty() {
            parts.push("version = \"*\"".to_string());
        }
        let _ = writeln!(cargo_toml, "{} = {{ {} }}", c.name, parts.join(", "));
    }
    fs::write(proj_dir.join("Cargo.toml"), &cargo_toml)
        .map_err(|e| format!("failed to write Cargo.toml: {e}"))?;

    // 2. Write src/aot_runtime.rs (stripping the crate-level `#![allow(...)]` line so `include!` is valid)
    let runtime_body = AOT_RUNTIME_TEMPLATE
        .split_once('\n')
        .map(|(_, rest)| rest)
        .unwrap_or(AOT_RUNTIME_TEMPLATE);
    fs::write(src_dir.join("aot_runtime.rs"), runtime_body)
        .map_err(|e| format!("failed to write src/aot_runtime.rs: {e}"))?;
    fs::write(src_dir.join("net_native.rs"), NET_NATIVE_SRC)
        .map_err(|e| format!("failed to write src/net_native.rs: {e}"))?;
    fs::write(src_dir.join("regex_engine.rs"), REGEX_ENGINE_SRC)
        .map_err(|e| format!("failed to write src/regex_engine.rs: {e}"))?;
    if opts.enable_sqlite {
        fs::write(src_dir.join("sqlite_native.rs"), SQLITE_NATIVE_SRC)
            .map_err(|e| format!("failed to write src/sqlite_native.rs: {e}"))?;
    }
    if opts.enable_tls {
        fs::write(src_dir.join("tls_native.rs"), TLS_NATIVE_SRC)
            .map_err(|e| format!("failed to write src/tls_native.rs: {e}"))?;
    }

    // 3. Write src/main.rs
    let generated_body = emit_generated_module_code(module)?;
    let mut main_rs = String::with_capacity(generated_body.len() + 512);
    main_rs.push_str("#![allow(unused, dead_code, unused_variables, unused_mut, unused_parens, unreachable_code, unexpected_cfgs, clippy::all)]\n\n");
    main_rs.push_str("mod net_native;\n");
    main_rs.push_str("mod regex_engine;\n");
    if opts.enable_sqlite {
        main_rs.push_str("#[cfg(feature = \"plang_sqlite\")]\nmod sqlite_native;\n");
    }
    if opts.enable_tls {
        main_rs.push_str("#[cfg(feature = \"plang_tls\")]\nmod tls_native;\n");
    }
    main_rs.push_str("\ninclude!(\"aot_runtime.rs\");\n");
    main_rs.push_str(&generated_body);
    fs::write(src_dir.join("main.rs"), &main_rs)
        .map_err(|e| format!("failed to write src/main.rs: {e}"))?;

    if let Some(p) = emit_rs {
        if let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| format!("failed to create dir: {e}"))?;
        }
        fs::write(p, &main_rs)
            .map_err(|e| format!("failed to write generated Rust `{}`: {e}", p.display()))?;
    }

    // 4. Invoke `cargo build --release`
    let mut features = Vec::new();
    if opts.enable_tls {
        features.push("plang_tls");
    }
    if opts.enable_sqlite {
        features.push("plang_sqlite");
    }
    let mut cmd = Command::new("cargo");
    cmd.arg("build")
        .arg("--release")
        .arg("--manifest-path")
        .arg(proj_dir.join("Cargo.toml"));
    if !features.is_empty() {
        cmd.arg("--features").arg(features.join(","));
    }
    // Note: pass `--offline` only if all extern crates are local path dependencies so builds
    // never stall trying to hit crates.io in air-gapped environments.
    let all_local = module
        .externs
        .crates
        .iter()
        .all(|c| c.path.is_some() && c.version.is_none());
    if all_local {
        cmd.arg("--offline");
    }

    let output = cmd
        .output()
        .map_err(|e| format!("failed to invoke `cargo`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if cleanup {
            let _ = fs::remove_dir_all(&proj_dir);
        }
        return Err(format!("cargo build failed for AOT output:\n{stderr}"));
    }

    let built_bin = proj_dir.join("target").join("release").join(bin_name);
    fs::copy(&built_bin, out_bin).map_err(|e| {
        format!(
            "failed to copy Cargo binary `{}` to `{}`: {e}",
            built_bin.display(),
            out_bin.display()
        )
    })?;

    if cleanup {
        let _ = fs::remove_dir_all(&proj_dir);
    }
    Ok(())
}

// =============================================================================
// Recursive Prefix AST -> Native Rust Expression Emitter
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalKind {
    Val,      // immutable owned `Val`
    Ref,      // borrowed `&Val` (closure param)
    StackMut, // unboxed stack `mut Val` (never captured by any closure/defer)
    HeapBox,  // escaping `Rc<RefCell<Val>>`
}

struct FnCtx {
    param_is_ref: bool,
    fn_needs_ret_sig: bool,
    locals: Vec<(String, LocalKind)>,
    in_try_depth: usize,
}

struct Codegen<'a> {
    tokens: &'a [Token],
    strs: &'a [String],
    fn_arities: &'a HashMap<u16, u8>,
    next_var: usize,
}

fn wrap_binds(binds: &str, expr: String) -> String {
    if binds.is_empty() {
        expr
    } else {
        format!("{{ {binds}{expr} }}")
    }
}

impl<'a> Codegen<'a> {
    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.next_var;
        self.next_var += 1;
        format!("{prefix}_{id}")
    }

    fn next_tok(&self, pos: &mut usize) -> Result<Token, String> {
        read_resolved_token(self.tokens, pos)
    }

    fn expect_arity(&self, pos: &mut usize) -> Result<usize, String> {
        match self.next_tok(pos)? {
            Token::Arity(n) => Ok(n as usize),
            other => Err(format!("expected Arity in AOT codegen, got {other:?}")),
        }
    }

    fn emit_free_clones(
        &self,
        ctx: &FnCtx,
        free_params: &BTreeSet<u8>,
        free_locals: &BTreeSet<usize>,
    ) -> String {
        let mut s = String::new();
        for &pi in free_params {
            let _ = write!(s, "let p{pi}: Val = p{pi}.clone(); ");
        }
        for &idx in free_locals {
            let (name, kind) = &ctx.locals[idx];
            if *kind == LocalKind::HeapBox {
                let _ = write!(s, "let {name} = {name}.clone(); ");
            } else {
                let _ = write!(s, "let {name}: Val = {name}.clone(); ");
            }
        }
        s
    }

    /// Emit an expression as a `&Val` reference, appending any pre-binding to `binds`.
    /// Zero clones for `Param`, `Val`/`Ref`/`StackMut` locals, `SmallInt`, `None`, `True`, `False`.
    fn emit_arg_ref(
        &mut self,
        pos: &mut usize,
        ctx: &mut FnCtx,
        binds: &mut String,
    ) -> Result<String, String> {
        if let Some(&tok) = self.tokens.get(*pos) {
            match tok {
                Token::Param(i) => {
                    *pos += 1;
                    return Ok(if ctx.param_is_ref {
                        format!("p{i}")
                    } else {
                        format!("&p{i}")
                    });
                }
                Token::Local(d) => {
                    let idx = ctx
                        .locals
                        .len()
                        .checked_sub(1 + d as usize)
                        .ok_or_else(|| format!("local @{d} out of bounds in AOT codegen"))?;
                    let (name, kind) = &ctx.locals[idx];
                    match kind {
                        LocalKind::Ref => {
                            *pos += 1;
                            return Ok(name.clone());
                        }
                        LocalKind::Val | LocalKind::StackMut => {
                            *pos += 1;
                            return Ok(format!("&{name}"));
                        }
                        LocalKind::HeapBox => {}
                    }
                }
                Token::SmallInt(n) => {
                    *pos += 1;
                    return Ok(format!("&Val::Int({n})"));
                }
                Token::Op(Opcode::None) => {
                    *pos += 1;
                    return Ok("&Val::None".to_string());
                }
                Token::Op(Opcode::True) => {
                    *pos += 1;
                    return Ok("&Val::Bool(true)".to_string());
                }
                Token::Op(Opcode::False) => {
                    *pos += 1;
                    return Ok("&Val::Bool(false)".to_string());
                }
                _ => {}
            }
        }
        let expr = self.emit_expr(pos, ctx)?;
        let v = self.fresh("r");
        let _ = write!(binds, "let {v} = {expr}; ");
        Ok(format!("&{v}"))
    }

    /// Emit an expression directly as a native unboxed Rust `bool` (eliminates `Val::Bool` boxing
    /// + `.is_truthy()` switches in `if`, `while`, `and`, `or`, `not`, comparisons, and `in`).
    fn emit_bool(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        if let Some(&Token::Op(op)) = self.tokens.get(*pos) {
            match op {
                Opcode::True => {
                    *pos += 1;
                    return Ok("true".to_string());
                }
                Opcode::False | Opcode::None => {
                    *pos += 1;
                    return Ok("false".to_string());
                }
                Opcode::Not => {
                    *pos += 1;
                    let inner = self.emit_bool(pos, ctx)?;
                    return Ok(format!("!({inner})"));
                }
                Opcode::And => {
                    *pos += 1;
                    let a = self.emit_bool(pos, ctx)?;
                    let b = self.emit_bool(pos, ctx)?;
                    return Ok(format!("(({a}) && ({b}))"));
                }
                Opcode::Or => {
                    *pos += 1;
                    let a = self.emit_bool(pos, ctx)?;
                    let b = self.emit_bool(pos, ctx)?;
                    return Ok(format!("(({a}) || ({b}))"));
                }
                Opcode::Eq => {
                    *pos += 1;
                    return self.emit_eq_bool(false, pos, ctx);
                }
                Opcode::Neq => {
                    *pos += 1;
                    return self.emit_eq_bool(true, pos, ctx);
                }
                Opcode::Lt => {
                    *pos += 1;
                    return self.emit_cmp_bool("is_lt", pos, ctx);
                }
                Opcode::Lte => {
                    *pos += 1;
                    return self.emit_cmp_bool("is_le", pos, ctx);
                }
                Opcode::Gt => {
                    *pos += 1;
                    return self.emit_cmp_bool("is_gt", pos, ctx);
                }
                Opcode::Gte => {
                    *pos += 1;
                    return self.emit_cmp_bool("is_ge", pos, ctx);
                }
                Opcode::Has => {
                    *pos += 1;
                    let mut binds = String::new();
                    let item = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    return Ok(wrap_binds(&binds, format!("rt_has_bool(rt, {item}, {col})")));
                }
                _ => {}
            }
        }
        let mut binds = String::new();
        let v = self.emit_arg_ref(pos, ctx, &mut binds)?;
        Ok(wrap_binds(&binds, format!("({v}).is_truthy()")))
    }

    fn emit_cmp_bool(&mut self, method: &str, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        let mut binds = String::new();
        let a = self.emit_arg_ref(pos, ctx, &mut binds)?;
        let b = self.emit_arg_ref(pos, ctx, &mut binds)?;
        Ok(wrap_binds(&binds, format!("compare_vals({a}, {b})?.{method}()")))
    }

    fn emit_eq_bool(&mut self, negate: bool, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        let bang = if negate { "!" } else { "" };
        if let Some((Token::Str(sid), consumed)) = peek_resolved_token(self.tokens, *pos) {
            *pos += consumed;
            let lit = self.strs.get(sid as usize).map(String::as_str).unwrap_or("");
            let mut binds = String::new();
            let rhs = self.emit_arg_ref(pos, ctx, &mut binds)?;
            return Ok(wrap_binds(&binds, format!("{bang}rt_eq_str({rhs}, {lit:?})")));
        }
        let mut binds = String::new();
        let lhs = self.emit_arg_ref(pos, ctx, &mut binds)?;
        if let Some((Token::Str(sid), consumed)) = peek_resolved_token(self.tokens, *pos) {
            *pos += consumed;
            let lit = self.strs.get(sid as usize).map(String::as_str).unwrap_or("");
            return Ok(wrap_binds(&binds, format!("{bang}rt_eq_str({lhs}, {lit:?})")));
        }
        let rhs = self.emit_arg_ref(pos, ctx, &mut binds)?;
        Ok(wrap_binds(
            &binds,
            format!("{bang}({lhs}).structural_eq({rhs})"),
        ))
    }

    /// Emit a node whose return value is discarded (non-final `<SEQ>` statements, loop bodies).
    /// Eliminates dead clones on `x = v`, `x += n`, `obj.k = v`, `obj.k += n`, and `if cond { ... }`.
    fn emit_stmt(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        match self.tokens.get(*pos) {
            Some(&Token::Op(Opcode::None)) => {
                *pos += 1;
                Ok(String::new())
            }
            Some(&Token::Op(Opcode::Break)) => {
                *pos += 1;
                if ctx.in_try_depth > 0 {
                    Ok("return Err(Sig::Break);".to_string())
                } else {
                    Ok("break;".to_string())
                }
            }
            Some(&Token::Op(Opcode::Cont)) => {
                *pos += 1;
                if ctx.in_try_depth > 0 {
                    Ok("return Err(Sig::Cont);".to_string())
                } else {
                    Ok("continue;".to_string())
                }
            }
            Some(&Token::Op(Opcode::Ret)) => {
                *pos += 1;
                let val = self.emit_expr(pos, ctx)?;
                if !ctx.fn_needs_ret_sig && ctx.in_try_depth == 0 {
                    Ok(format!("return Ok({val});"))
                } else {
                    Ok(format!("return Err(Sig::Ret({val}));"))
                }
            }
            Some(&Token::Op(Opcode::Throw)) => {
                *pos += 1;
                let val = self.emit_expr(pos, ctx)?;
                Ok(format!("return Err(Sig::Throw({val}));"))
            }
            Some(&Token::Op(Opcode::Set)) => {
                *pos += 1;
                let d = match self.next_tok(pos)? {
                    Token::Local(d) => d,
                    other => return Err(format!("expected @d after <SET>, got {other:?}")),
                };
                let idx = ctx
                    .locals
                    .len()
                    .checked_sub(1 + d as usize)
                    .ok_or_else(|| format!("local @{d} out of bounds in <SET>"))?;
                let (name, kind) = (ctx.locals[idx].0.clone(), ctx.locals[idx].1);
                match kind {
                    LocalKind::StackMut => {
                        // Peephole: `x += rhs` (`<SET> @d <ADD> @d rhs`) -> in-place `rt_add_assign_slot(&mut x, &rhs)?`
                        if matches!(self.tokens.get(*pos), Some(Token::Op(Opcode::Add)))
                            && matches!(self.tokens.get(*pos + 1), Some(&Token::Local(d2)) if d2 == d)
                        {
                            *pos += 2;
                            let mut binds = String::new();
                            let rhs = self.emit_arg_ref(pos, ctx, &mut binds)?;
                            return Ok(format!(
                                "{{ {binds}rt_add_assign_slot(&mut {name}, {rhs})?; }}"
                            ));
                        }
                        let val = self.emit_expr(pos, ctx)?;
                        Ok(format!("{name} = {val};"))
                    }
                    LocalKind::HeapBox => {
                        let val = self.emit_expr(pos, ctx)?;
                        Ok(format!("*{name}.borrow_mut() = {val};"))
                    }
                    LocalKind::Val | LocalKind::Ref => {
                        Err(format!("cannot <SET> immutable <LET> local @{d}"))
                    }
                }
            }
            Some(&Token::Op(Opcode::SetK)) => {
                // Peephole: `obj.k += rhs` where `obj` is a simple Param/Local token
                let obj_tok = self.tokens.get(*pos + 1).copied();
                let key_tok = self.tokens.get(*pos + 2).copied();
                if let (Some(ot @ (Token::Param(_) | Token::Local(_))), Some(Token::Key(kid))) =
                    (obj_tok, key_tok)
                    && matches!(self.tokens.get(*pos + 3), Some(Token::Op(Opcode::Add)))
                    && matches!(self.tokens.get(*pos + 4), Some(Token::Op(Opcode::GetK)))
                    && self.tokens.get(*pos + 5) == Some(&ot)
                    && self.tokens.get(*pos + 6) == Some(&Token::Key(kid))
                {
                    *pos += 1; // skip SetK
                    let mut binds = String::new();
                    let obj_ref = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    *pos += 5; // skip Key(kid), Add, GetK, ot, Key(kid)
                    let rhs = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    return Ok(format!(
                        "{{ {binds}rt_add_assign_k({obj_ref}, {kid}, {rhs})?; }}"
                    ));
                }
                *pos += 1;
                let mut binds = String::new();
                let obj = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let kid = match self.next_tok(pos)? {
                    Token::Key(k) => k,
                    other => return Err(format!("expected KeyId in <SET_K>, got {other:?}")),
                };
                let val = self.emit_expr(pos, ctx)?;
                Ok(format!("{{ {binds}rt_set_k_stmt({obj}, {kid}, {val})?; }}"))
            }
            Some(&Token::Op(Opcode::If)) => {
                *pos += 1;
                let cond = self.emit_bool(pos, ctx)?;
                let then_s = self.emit_stmt(pos, ctx)?;
                if matches!(self.tokens.get(*pos), Some(Token::Op(Opcode::None))) {
                    *pos += 1;
                    Ok(format!("if {cond} {{ {then_s} }}"))
                } else {
                    let else_s = self.emit_stmt(pos, ctx)?;
                    Ok(format!("if {cond} {{ {then_s} }} else {{ {else_s} }}"))
                }
            }
            Some(&Token::Op(Opcode::Let)) => {
                *pos += 1;
                let val = self.emit_expr(pos, ctx)?;
                let name = self.fresh("l");
                ctx.locals.push((name.clone(), LocalKind::Val));
                let body = self.emit_stmt(pos, ctx)?;
                ctx.locals.pop();
                Ok(format!("{{ let {name}: Val = {val}; {body} }}"))
            }
            Some(&Token::Op(Opcode::Box)) => {
                *pos += 1;
                let val = self.emit_expr(pos, ctx)?;
                let captured = is_local_captured(self.tokens, *pos)?;
                let name = self.fresh("b");
                let kind = if captured {
                    LocalKind::HeapBox
                } else {
                    LocalKind::StackMut
                };
                ctx.locals.push((name.clone(), kind));
                let body = self.emit_stmt(pos, ctx)?;
                ctx.locals.pop();
                if captured {
                    Ok(format!(
                        "{{ let {name}: Rc<RefCell<Val>> = Rc::new(RefCell::new({val})); {body} }}"
                    ))
                } else {
                    Ok(format!("{{ let mut {name}: Val = {val}; {body} }}"))
                }
            }
            Some(&Token::Op(Opcode::Seq)) => {
                *pos += 1;
                let n = self.expect_arity(pos)?;
                if n == 0 {
                    return Ok(String::new());
                }
                let mut has_defer = false;
                let mut scan = *pos;
                for _ in 0..n {
                    if matches!(self.tokens.get(scan), Some(Token::Op(Opcode::Defer))) {
                        has_defer = true;
                    }
                    skip_node(self.tokens, &mut scan)?;
                }
                if has_defer {
                    ctx.in_try_depth += 1;
                }
                let mut body = String::new();
                for _ in 0..n {
                    let s = self.emit_stmt(pos, ctx)?;
                    if !s.is_empty() {
                        body.push_str(&s);
                        body.push(' ');
                    }
                }
                if has_defer {
                    ctx.in_try_depth -= 1;
                    Ok(format!(
                        "{{ let __db = rt.defers.len(); let __r: Res = (|| -> Res {{ {body} Ok(Val::None) }})(); rt.run_defers(__db); let _ = __r?; }}"
                    ))
                } else {
                    Ok(format!("{{ {body} }}"))
                }
            }
            _ => {
                let expr = self.emit_expr(pos, ctx)?;
                Ok(format!("let _ = {expr};"))
            }
        }
    }

    fn emit_expr(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        let tok = self.next_tok(pos)?;
        match tok {
            Token::SmallInt(n) => Ok(format!("Val::Int({n})")),
            Token::Str(sid) => Ok(format!("rt.str_lit({sid})")),
            Token::Fn(id) => Ok(format!("Val::FnRef({id})")),
            Token::Type(tid) => Ok(format!("Val::TypeRef({tid})")),
            Token::Param(i) => Ok(format!("p{i}.clone()")),
            Token::Local(d) => {
                let idx = ctx
                    .locals
                    .len()
                    .checked_sub(1 + d as usize)
                    .ok_or_else(|| format!("local @{d} out of bounds in AOT codegen"))?;
                let (name, kind) = &ctx.locals[idx];
                if *kind == LocalKind::HeapBox {
                    Ok(format!("{name}.borrow().clone()"))
                } else {
                    Ok(format!("{name}.clone()"))
                }
            }
            Token::Op(op) => self.emit_op(op, pos, ctx),
            other => Err(format!("unexpected token {other:?} in expression position")),
        }
    }

    fn emit_op(&mut self, op: Opcode, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        match op {
            Opcode::None => Ok("Val::None".to_string()),
            Opcode::True => Ok("Val::Bool(true)".to_string()),
            Opcode::False => Ok("Val::Bool(false)".to_string()),
            Opcode::Num => {
                let (nv, consumed) = decode_num_payload(&self.tokens[*pos..])?;
                *pos += consumed;
                match nv {
                    NumValue::Int(i) => Ok(format!("Val::Int({i}_i64)")),
                    NumValue::Float(f) => {
                        if f.is_nan() {
                            Ok("Val::Float(f64::NAN)".to_string())
                        } else if f.is_infinite() {
                            if f.is_sign_positive() {
                                Ok("Val::Float(f64::INFINITY)".to_string())
                            } else {
                                Ok("Val::Float(f64::NEG_INFINITY)".to_string())
                            }
                        } else {
                            Ok(format!("Val::Float({f:?}_f64)"))
                        }
                    }
                }
            }

            // Bindings & Mutation
            Opcode::Let => {
                let val = self.emit_expr(pos, ctx)?;
                let name = self.fresh("l");
                ctx.locals.push((name.clone(), LocalKind::Val));
                let body = self.emit_expr(pos, ctx)?;
                ctx.locals.pop();
                Ok(format!("{{ let {name}: Val = {val}; {body} }}"))
            }
            Opcode::Box => {
                let val = self.emit_expr(pos, ctx)?;
                let captured = is_local_captured(self.tokens, *pos)?;
                let name = self.fresh("b");
                let kind = if captured {
                    LocalKind::HeapBox
                } else {
                    LocalKind::StackMut
                };
                ctx.locals.push((name.clone(), kind));
                let body = self.emit_expr(pos, ctx)?;
                ctx.locals.pop();
                if captured {
                    Ok(format!(
                        "{{ let {name}: Rc<RefCell<Val>> = Rc::new(RefCell::new({val})); {body} }}"
                    ))
                } else {
                    Ok(format!("{{ let mut {name}: Val = {val}; {body} }}"))
                }
            }
            Opcode::Set => {
                let d = match self.next_tok(pos)? {
                    Token::Local(d) => d as usize,
                    other => return Err(format!("expected @d after <SET>, got {other:?}")),
                };
                let val = self.emit_expr(pos, ctx)?;
                let idx = ctx
                    .locals
                    .len()
                    .checked_sub(1 + d)
                    .ok_or_else(|| format!("local @{d} out of bounds in <SET>"))?;
                let (name, kind) = &ctx.locals[idx];
                match kind {
                    LocalKind::StackMut => {
                        Ok(format!("{{ let __v: Val = {val}; {name} = __v.clone(); __v }}"))
                    }
                    LocalKind::HeapBox => Ok(format!(
                        "{{ let __v: Val = {val}; *{name}.borrow_mut() = __v.clone(); __v }}"
                    )),
                    LocalKind::Val | LocalKind::Ref => {
                        Err(format!("cannot <SET> immutable <LET> local @{d}"))
                    }
                }
            }
            Opcode::SetK => {
                let mut binds = String::new();
                let obj = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let kid = match self.next_tok(pos)? {
                    Token::Key(k) => k,
                    other => return Err(format!("expected KeyId in <SET_K>, got {other:?}")),
                };
                let val = self.emit_expr(pos, ctx)?;
                Ok(wrap_binds(&binds, format!("rt_set_k({obj}, {kid}, {val})?")))
            }
            Opcode::SetI => {
                let mut binds = String::new();
                let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let idx = self.emit_expr(pos, ctx)?;
                let vi = self.fresh("i");
                let _ = write!(binds, "let {vi} = {idx}; ");
                let val = self.emit_expr(pos, ctx)?;
                let vv = self.fresh("v");
                let _ = write!(binds, "let {vv} = {val}; ");
                Ok(wrap_binds(&binds, format!("rt_set_i(rt, {col}, {vi}, {vv})?")))
            }
            Opcode::Seq => {
                let n = self.expect_arity(pos)?;
                if n == 0 {
                    return Ok("Val::None".to_string());
                }
                let mut has_defer = false;
                let mut scan = *pos;
                for _ in 0..n {
                    if matches!(self.tokens.get(scan), Some(Token::Op(Opcode::Defer))) {
                        has_defer = true;
                    }
                    skip_node(self.tokens, &mut scan)?;
                }

                if has_defer {
                    ctx.in_try_depth += 1;
                }
                let mut body = String::new();
                for i in 0..n {
                    if i + 1 < n {
                        let st = self.emit_stmt(pos, ctx)?;
                        if !st.is_empty() {
                            body.push_str(&st);
                            body.push(' ');
                        }
                    } else {
                        let tail = self.emit_expr(pos, ctx)?;
                        body.push_str(&tail);
                    }
                }
                if has_defer {
                    ctx.in_try_depth -= 1;
                    Ok(format!(
                        "{{ let __db = rt.defers.len(); let __r: Res = (|| -> Res {{ Ok({{ {body} }}) }})(); rt.run_defers(__db); __r? }}"
                    ))
                } else {
                    Ok(format!("{{ {body} }}"))
                }
            }
            Opcode::Fn => {
                let arity = self.expect_arity(pos)?;
                let outer_locals_len = ctx.locals.len();
                let body_start = *pos;
                let mut body_end = *pos;
                skip_node(self.tokens, &mut body_end)?;

                // Compute exact free variables (only clones what is actually referenced!)
                let (free_params, free_locals) =
                    collect_free_vars_at(self.tokens, body_start, arity, outer_locals_len)?;
                let clones_call = self.emit_free_clones(ctx, &free_params, &free_locals);

                let has_defer = slice_contains_any(&self.tokens[body_start..body_end], &[Opcode::Defer]);
                let needs_wrap = has_defer
                    || (slice_contains_any(&self.tokens[body_start..body_end], &[Opcode::Ret])
                        && slice_contains_any(&self.tokens[body_start..body_end], &[Opcode::Try]));

                // Inside the closure, captured non-HeapBox outer locals are owned `Val`,
                // while this closure's own parameters are zero-clone `&Val` (`LocalKind::Ref`).
                let saved_kinds: Vec<LocalKind> = ctx.locals.iter().map(|(_, k)| *k).collect();
                for (_, k) in &mut ctx.locals {
                    if *k != LocalKind::HeapBox {
                        *k = LocalKind::Val;
                    }
                }
                let mut pnames = Vec::with_capacity(arity);
                for _ in 0..arity {
                    let pn = self.fresh("c");
                    pnames.push(pn.clone());
                    ctx.locals.push((pn, LocalKind::Ref));
                }
                let saved_try = ctx.in_try_depth;
                let saved_pref = ctx.param_is_ref;
                let saved_ret_sig = ctx.fn_needs_ret_sig;
                ctx.in_try_depth = 0;
                ctx.param_is_ref = false;
                ctx.fn_needs_ret_sig = needs_wrap;

                let body = self.emit_expr(pos, ctx)?;

                ctx.in_try_depth = saved_try;
                ctx.param_is_ref = saved_pref;
                ctx.fn_needs_ret_sig = saved_ret_sig;
                for _ in 0..arity {
                    ctx.locals.pop();
                }
                for (i, k) in saved_kinds.into_iter().enumerate() {
                    ctx.locals[i].1 = k;
                }

                let mut arg_binds = String::new();
                for (i, pn) in pnames.iter().enumerate() {
                    let _ = write!(arg_binds, "let {pn}: &Val = &__args[{i}]; ");
                }

                let inner = if needs_wrap {
                    if has_defer {
                        format!(
                            "let __db = rt.defers.len(); let __r: Res = (|| -> Res {{ Ok({body}) }})(); if rt.defers.len() > __db {{ rt.run_defers(__db); }} match __r {{ Ok(v) | Err(Sig::Ret(v)) => Ok(v), Err(e) => Err(e) }}"
                        )
                    } else {
                        format!(
                            "match (|| -> Res {{ Ok({body}) }})() {{ Ok(v) | Err(Sig::Ret(v)) => Ok(v), Err(e) => Err(e) }}"
                        )
                    }
                } else {
                    format!("Ok({body})")
                };

                if arity == 0 {
                    let captures_box = free_locals
                        .iter()
                        .any(|&idx| ctx.locals[idx].1 == LocalKind::HeapBox);
                    if !captures_box {
                        let clones_par = self.emit_free_clones(ctx, &free_params, &free_locals);
                        let mut snap_stmts = String::new();
                        let mut restore_stmts = String::new();
                        for &pi in &free_params {
                            let _ = write!(snap_stmts, "let __sp{pi} = to_send_val(__rt, &p{pi})?; ");
                            let _ = write!(
                                restore_stmts,
                                "let p{pi}: Val = from_send_val(rt, __sp{pi}); "
                            );
                        }
                        for &idx in &free_locals {
                            let name = &ctx.locals[idx].0;
                            let _ = write!(
                                snap_stmts,
                                "let __sl{idx} = to_send_val(__rt, &{name})?; "
                            );
                            let _ = write!(
                                restore_stmts,
                                "let {name}: Val = from_send_val(rt, __sl{idx}); "
                            );
                        }
                        return Ok(format!(
                            "{{ let __call: Box<dyn Fn(&mut Rt, &[Val]) -> Res> = {{ {clones_call} Box::new(move |rt: &mut Rt, __args: &[Val]| -> Res {{ if !__args.is_empty() {{ return Err(Sig::Err(format!(\"closure expects 0 args, got {{}}\", __args.len()))); }} rt.with_call_depth(|rt| {{ {inner} }}) }}) }}; let __par: Option<ParallelFactory> = {{ {clones_par} Some(Box::new(move |__rt: &Rt| -> Option<ParallelTask> {{ {snap_stmts} Some(Box::new(move |rt: &mut Rt| -> Res {{ {restore_stmts} rt.with_call_depth(|rt| {{ {inner} }}) }})) }})) }}; Val::Closure(Rc::new(AotClosure {{ call: __call, parallel: __par }})) }}"
                        ));
                    }
                }

                Ok(format!(
                    "{{ {clones_call} Val::Closure(Rc::new(AotClosure {{ call: Box::new(move |rt: &mut Rt, __args: &[Val]| -> Res {{ if __args.len() != {arity} {{ return Err(Sig::Err(format!(\"closure expects {arity} args, got {{}}\", __args.len()))); }} {arg_binds} rt.with_call_depth(|rt| {{ {inner} }}) }}), parallel: None }})) }}"
                ))
            }
            Opcode::Call => {
                // Fast static call when target is a known FnId (direct or <EXT>)
                if let Some((Token::Fn(id), consumed)) = peek_resolved_token(self.tokens, *pos) {
                    *pos += consumed;
                    let n = self.expect_arity(pos)?;
                    // Fast inline intrinsic `#2` (`str(x)`): move owned exprs without cloning Rc<str>
                    if id == 2 && n == 1 {
                        if matches!(
                            self.tokens.get(*pos),
                            Some(Token::Param(_) | Token::Local(_))
                        ) {
                            let mut binds = String::new();
                            let a = self.emit_arg_ref(pos, ctx, &mut binds)?;
                            return Ok(wrap_binds(&binds, format!("rt_to_str(rt, {a})")));
                        }
                        let expr = self.emit_expr(pos, ctx)?;
                        let v = self.fresh("s");
                        return Ok(format!("{{ let {v} = {expr}; rt_to_str_owned(rt, {v}) }}"));
                    }
                    // Peephole: `col | drop offset | take limit` -> `rt_drop_take(&col, &offset, &limit)?`
                    if id == 26
                        && n == 2
                        && matches!(self.tokens.get(*pos), Some(Token::Op(Opcode::Call)))
                        && matches!(self.tokens.get(*pos + 1), Some(&Token::Fn(27)))
                        && matches!(self.tokens.get(*pos + 2), Some(&Token::Arity(2)))
                    {
                        *pos += 3;
                        let mut binds = String::new();
                        let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                        let drop_v = self.emit_arg_ref(pos, ctx, &mut binds)?;
                        let take_v = self.emit_arg_ref(pos, ctx, &mut binds)?;
                        return Ok(wrap_binds(
                            &binds,
                            format!("rt_drop_take({col}, {drop_v}, {take_v})?"),
                        ));
                    }
                    if id < FIRST_USER_FN_ID {
                        if n == 0 {
                            return Ok(format!("rt_intrinsic(rt, {id}, &[])?"));
                        }
                        let mut binds = String::new();
                        let mut names = Vec::with_capacity(n);
                        for _ in 0..n {
                            let expr = self.emit_expr(pos, ctx)?;
                            let v = self.fresh("a");
                            let _ = write!(binds, "let {v} = {expr}; ");
                            names.push(v);
                        }
                        return Ok(format!(
                            "{{ {binds}rt_intrinsic(rt, {id}, &[{}])? }}",
                            names.join(", ")
                        ));
                    }
                    if let Some(&expected) = self.fn_arities.get(&id)
                        && expected as usize == n
                    {
                        if n == 0 {
                            return Ok(format!("fn_{id}(rt)?"));
                        }
                        let mut binds = String::new();
                        let mut refs = Vec::with_capacity(n);
                        for _ in 0..n {
                            refs.push(self.emit_arg_ref(pos, ctx, &mut binds)?);
                        }
                        return Ok(wrap_binds(
                            &binds,
                            format!("fn_{id}(rt, {})?", refs.join(", ")),
                        ));
                    }
                    let mut binds = String::new();
                    let mut names = Vec::with_capacity(n);
                    for _ in 0..n {
                        let expr = self.emit_expr(pos, ctx)?;
                        let v = self.fresh("a");
                        let _ = write!(binds, "let {v} = {expr}; ");
                        names.push(v);
                    }
                    return Ok(format!(
                        "{{ {binds}dispatch_user(rt, {id}, &[{}])? }}",
                        names.join(", ")
                    ));
                }
                let target = self.emit_expr(pos, ctx)?;
                let tv = self.fresh("t");
                let n = self.expect_arity(pos)?;
                let mut binds = format!("let {tv} = {target}; ");
                let mut names = Vec::with_capacity(n);
                for _ in 0..n {
                    let expr = self.emit_expr(pos, ctx)?;
                    let v = self.fresh("a");
                    let _ = write!(binds, "let {v} = {expr}; ");
                    names.push(v);
                }
                Ok(format!(
                    "{{ {binds}rt.call_val(&{tv}, &[{}])? }}",
                    names.join(", ")
                ))
            }

            // Control Flow & Errors
            Opcode::If => {
                let cond = self.emit_bool(pos, ctx)?;
                let then_e = self.emit_expr(pos, ctx)?;
                let else_e = self.emit_expr(pos, ctx)?;
                Ok(format!("if {cond} {{ {then_e} }} else {{ {else_e} }}"))
            }
            Opcode::Match => {
                let mut binds = String::new();
                let mref = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let n = self.expect_arity(pos)?;
                let mut code = String::new();
                let mut has_wildcard = false;
                for i in 0..n {
                    let pat_tok = self.next_tok(pos)?;
                    let cond = match pat_tok {
                        Token::Wildcard => {
                            has_wildcard = true;
                            None
                        }
                        Token::Op(Opcode::None) => Some(format!("matches!({mref}, Val::None)")),
                        Token::Op(Opcode::True) => Some(format!("matches!({mref}, Val::Bool(true))")),
                        Token::Op(Opcode::False) => Some(format!("matches!({mref}, Val::Bool(false))")),
                        Token::SmallInt(v) => Some(format!("({mref}).structural_eq(&Val::Int({v}))")),
                        Token::Op(Opcode::Num) => {
                            let (nv, c) = decode_num_payload(&self.tokens[*pos..])?;
                            *pos += c;
                            match nv {
                                NumValue::Int(v) => {
                                    Some(format!("({mref}).structural_eq(&Val::Int({v}_i64))"))
                                }
                                NumValue::Float(f) => {
                                    Some(format!("({mref}).structural_eq(&Val::Float({f:?}_f64))"))
                                }
                            }
                        }
                        Token::Str(sid) => {
                            let lit = self.strs.get(sid as usize).map(String::as_str).unwrap_or("");
                            Some(format!("rt_eq_str({mref}, {lit:?})"))
                        }
                        Token::Type(tid) => Some(format!("rt_match_type(rt, {mref}, {tid})")),
                        other => return Err(format!("unsupported pattern token {other:?} in <MATCH>")),
                    };
                    let arm_body = self.emit_expr(pos, ctx)?;
                    match (i, cond) {
                        (0, Some(c)) => {
                            let _ = write!(code, "if {c} {{ {arm_body} }} ");
                        }
                        (0, None) => {
                            let _ = write!(code, "{{ {arm_body} }} ");
                        }
                        (_, Some(c)) => {
                            let _ = write!(code, "else if {c} {{ {arm_body} }} ");
                        }
                        (_, None) => {
                            let _ = write!(code, "else {{ {arm_body} }} ");
                        }
                    }
                    if has_wildcard {
                        for _ in (i + 1)..n {
                            skip_node(self.tokens, pos)?;
                            skip_node(self.tokens, pos)?;
                        }
                        break;
                    }
                }
                if !has_wildcard {
                    if n == 0 {
                        code.push_str("Val::None");
                    } else {
                        code.push_str("else { Val::None }");
                    }
                }
                Ok(wrap_binds(&binds, code))
            }
            Opcode::For => {
                let mut binds = String::new();
                let iter_ref = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let body_start = *pos;
                let mut body_end = *pos;
                skip_node(self.tokens, &mut body_end)?;
                let body_needs_sig = slice_contains_any(
                    &self.tokens[body_start..body_end],
                    &[Opcode::Try, Opcode::Defer],
                );

                let item_var = self.fresh("it");
                let iter_vec = self.fresh("iter");
                let saved_try = ctx.in_try_depth;
                ctx.in_try_depth = usize::from(body_needs_sig);
                ctx.locals.push((item_var.clone(), LocalKind::Val));
                let body = self.emit_stmt(pos, ctx)?;
                ctx.locals.pop();
                ctx.in_try_depth = saved_try;

                if body_needs_sig {
                    Ok(format!(
                        "{{ {binds}let {iter_vec} = rt_iter(rt, {iter_ref})?; for {item_var} in {iter_vec} {{ if rt.is_cancelled() {{ return Err(Sig::Cancelled); }} match (|| -> Res {{ {body} Ok(Val::None) }})() {{ Ok(_) | Err(Sig::Cont) => {{}}, Err(Sig::Break) => break, Err(e) => return Err(e) }} }} Val::None }}"
                    ))
                } else {
                    Ok(format!(
                        "{{ {binds}let {iter_vec} = rt_iter(rt, {iter_ref})?; for {item_var} in {iter_vec} {{ if rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {body} }} Val::None }}"
                    ))
                }
            }
            Opcode::While => {
                let cond = self.emit_bool(pos, ctx)?;
                let body_start = *pos;
                let mut body_end = *pos;
                skip_node(self.tokens, &mut body_end)?;
                let body_needs_sig = slice_contains_any(
                    &self.tokens[body_start..body_end],
                    &[Opcode::Try, Opcode::Defer],
                );

                let saved_try = ctx.in_try_depth;
                ctx.in_try_depth = usize::from(body_needs_sig);
                let body = self.emit_stmt(pos, ctx)?;
                ctx.in_try_depth = saved_try;

                if body_needs_sig {
                    Ok(format!(
                        "{{ while {cond} {{ if rt.is_cancelled() {{ return Err(Sig::Cancelled); }} match (|| -> Res {{ {body} Ok(Val::None) }})() {{ Ok(_) | Err(Sig::Cont) => {{}}, Err(Sig::Break) => break, Err(e) => return Err(e) }} }} Val::None }}"
                    ))
                } else {
                    Ok(format!(
                        "{{ while {cond} {{ if rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {body} }} Val::None }}"
                    ))
                }
            }
            Opcode::Break => {
                if ctx.in_try_depth > 0 {
                    Ok("return Err(Sig::Break)".to_string())
                } else {
                    Ok("break".to_string())
                }
            }
            Opcode::Cont => {
                if ctx.in_try_depth > 0 {
                    Ok("return Err(Sig::Cont)".to_string())
                } else {
                    Ok("continue".to_string())
                }
            }
            Opcode::Ret => {
                let val = self.emit_expr(pos, ctx)?;
                if !ctx.fn_needs_ret_sig && ctx.in_try_depth == 0 {
                    Ok(format!("return Ok({val})"))
                } else {
                    Ok(format!("return Err(Sig::Ret({val}))"))
                }
            }
            Opcode::Try => {
                ctx.in_try_depth += 1;
                let body = self.emit_expr(pos, ctx)?;
                ctx.in_try_depth -= 1;

                let err_var = self.fresh("err");
                ctx.locals.push((err_var.clone(), LocalKind::Val));
                let handler = self.emit_expr(pos, ctx)?;
                ctx.locals.pop();

                Ok(format!(
                    "{{ let __td = rt.defers.len(); match (|| -> Res {{ Ok({body}) }})() {{ Ok(v) => v, Err(Sig::Throw({err_var})) => {{ rt.run_defers(__td); {handler} }}, Err(Sig::Err(__msg)) => {{ rt.run_defers(__td); let {err_var} = Val::Str(Rc::from(__msg)); {handler} }}, Err(other) => return Err(other) }} }}"
                ))
            }
            Opcode::Throw => {
                let val = self.emit_expr(pos, ctx)?;
                Ok(format!("return Err(Sig::Throw({val}))"))
            }
            Opcode::Defer => {
                let body_start = *pos;
                let (free_params, free_locals) =
                    collect_free_vars_at(self.tokens, body_start, 0, ctx.locals.len())?;
                let clones = self.emit_free_clones(ctx, &free_params, &free_locals);

                let saved_kinds: Vec<LocalKind> = ctx.locals.iter().map(|(_, k)| *k).collect();
                for (_, k) in &mut ctx.locals {
                    if *k != LocalKind::HeapBox {
                        *k = LocalKind::Val;
                    }
                }
                let saved_try = ctx.in_try_depth;
                let saved_pref = ctx.param_is_ref;
                let saved_ret_sig = ctx.fn_needs_ret_sig;
                ctx.in_try_depth = 0;
                ctx.param_is_ref = false;
                ctx.fn_needs_ret_sig = true;

                let body = self.emit_expr(pos, ctx)?;

                ctx.in_try_depth = saved_try;
                ctx.param_is_ref = saved_pref;
                ctx.fn_needs_ret_sig = saved_ret_sig;
                for (i, k) in saved_kinds.into_iter().enumerate() {
                    ctx.locals[i].1 = k;
                }
                Ok(format!(
                    "{{ {clones} rt.defers.push(Box::new(move |rt: &mut Rt| {{ let _ = (|| -> Res {{ Ok({body}) }})(); }})); Val::None }}"
                ))
            }

            // Output & Strings
            Opcode::StrCat => {
                let n = self.expect_arity(pos)?;
                let mut binds = String::new();
                let mut names = Vec::with_capacity(n);
                for _ in 0..n {
                    let expr = self.emit_expr(pos, ctx)?;
                    let v = self.fresh("p");
                    let _ = write!(binds, "let {v} = {expr}; ");
                    names.push(v);
                }
                Ok(format!(
                    "{{ {binds}rt_str_cat(rt, &[{}]) }}",
                    names.join(", ")
                ))
            }
            Opcode::Say => {
                let e = self.emit_expr(pos, ctx)?;
                let v = self.fresh("s");
                Ok(format!("{{ let {v} = {e}; rt_say(rt, {v}) }}"))
            }
            Opcode::Out => {
                let e = self.emit_expr(pos, ctx)?;
                let v = self.fresh("o");
                Ok(format!("{{ let {v} = {e}; rt_out(rt, {v}) }}"))
            }

            // Arithmetic
            Opcode::Add => self.emit_bin_res("rt_add", pos, ctx),
            Opcode::Sub => self.emit_bin_res("rt_sub", pos, ctx),
            Opcode::Mul => self.emit_bin_res("rt_mul", pos, ctx),
            Opcode::Div => self.emit_bin_res("rt_div", pos, ctx),
            Opcode::Idiv => self.emit_bin_res("rt_idiv", pos, ctx),
            Opcode::Mod => self.emit_bin_res("rt_mod", pos, ctx),
            Opcode::Pow => self.emit_bin_res("rt_pow", pos, ctx),
            Opcode::Neg => {
                let mut binds = String::new();
                let a = self.emit_arg_ref(pos, ctx, &mut binds)?;
                Ok(wrap_binds(&binds, format!("rt_neg({a})?")))
            }

            // Comparisons
            Opcode::Eq => Ok(format!("Val::Bool({})", self.emit_eq_bool(false, pos, ctx)?)),
            Opcode::Neq => Ok(format!("Val::Bool({})", self.emit_eq_bool(true, pos, ctx)?)),
            Opcode::Lt => self.emit_bin_res("rt_lt", pos, ctx),
            Opcode::Lte => self.emit_bin_res("rt_lte", pos, ctx),
            Opcode::Gt => self.emit_bin_res("rt_gt", pos, ctx),
            Opcode::Gte => self.emit_bin_res("rt_gte", pos, ctx),

            // Logic & Bitwise
            Opcode::And => {
                let a = self.emit_expr(pos, ctx)?;
                let b = self.emit_expr(pos, ctx)?;
                Ok(format!(
                    "{{ let __a = {a}; if __a.is_truthy() {{ {b} }} else {{ __a }} }}"
                ))
            }
            Opcode::Or => {
                let a = self.emit_expr(pos, ctx)?;
                let b = self.emit_expr(pos, ctx)?;
                Ok(format!(
                    "{{ let __a = {a}; if __a.is_truthy() {{ __a }} else {{ {b} }} }}"
                ))
            }
            Opcode::Not => {
                let inner = self.emit_bool(pos, ctx)?;
                Ok(format!("Val::Bool(!({inner}))"))
            }
            Opcode::Band => self.emit_bin_res("rt_band", pos, ctx),
            Opcode::Bor => self.emit_bin_res("rt_bor", pos, ctx),
            Opcode::Bxor => self.emit_bin_res("rt_bxor", pos, ctx),
            Opcode::Bnot => {
                let mut binds = String::new();
                let a = self.emit_arg_ref(pos, ctx, &mut binds)?;
                Ok(wrap_binds(&binds, format!("rt_bnot({a})?")))
            }
            Opcode::Shl => self.emit_bin_res("rt_shl", pos, ctx),
            Opcode::Shr => self.emit_bin_res("rt_shr", pos, ctx),

            // Collections, Records & Optionals
            Opcode::List => {
                let n = self.expect_arity(pos)?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.emit_expr(pos, ctx)?);
                }
                Ok(format!("Val::List(Rc::new(RefCell::new(vec![{}])))", items.join(", ")))
            }
            Opcode::Rec => {
                let n = self.expect_arity(pos)?;
                let mut pairs = Vec::with_capacity(n);
                for _ in 0..n {
                    let kid = match self.next_tok(pos)? {
                        Token::Key(k) => k,
                        other => return Err(format!("expected KeyId in <REC>, got {other:?}")),
                    };
                    let v = self.emit_expr(pos, ctx)?;
                    pairs.push(format!("({kid}_u16, {v})"));
                }
                Ok(format!("Val::Rec(Rc::new(RefCell::new(vec![{}])))", pairs.join(", ")))
            }
            Opcode::Dict => {
                let n = self.expect_arity(pos)?;
                let mut pairs = Vec::with_capacity(n);
                for _ in 0..n {
                    let k = self.emit_expr(pos, ctx)?;
                    let v = self.emit_expr(pos, ctx)?;
                    pairs.push(format!("({k}, {v})"));
                }
                Ok(format!("rt_make_dict(&[{}])", pairs.join(", ")))
            }
            Opcode::Range => self.emit_bin_res("rt_range", pos, ctx),
            Opcode::GetK => {
                let mut binds = String::new();
                let obj = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let kid = match self.next_tok(pos)? {
                    Token::Key(k) => k,
                    other => return Err(format!("expected KeyId in <GET_K>, got {other:?}")),
                };
                Ok(wrap_binds(&binds, format!("rt_get_k({obj}, {kid})?")))
            }
            Opcode::OptGet => {
                let mut binds = String::new();
                let obj = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let kid = match self.next_tok(pos)? {
                    Token::Key(k) => k,
                    other => return Err(format!("expected KeyId in <OPT_GET>, got {other:?}")),
                };
                Ok(wrap_binds(&binds, format!("rt_opt_get({obj}, {kid})")))
            }
            Opcode::GetI => {
                if matches!(self.tokens.get(*pos), Some(Token::Op(Opcode::GetK))) {
                    *pos += 1;
                    let mut binds = String::new();
                    let obj = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    let kid = match self.next_tok(pos)? {
                        Token::Key(k) => k,
                        other => return Err(format!("expected KeyId in <GET_K>, got {other:?}")),
                    };
                    let idx = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    return Ok(wrap_binds(
                        &binds,
                        format!("rt_get_k_i(rt, {obj}, {kid}, {idx})?"),
                    ));
                }
                let mut binds = String::new();
                let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let idx = self.emit_arg_ref(pos, ctx, &mut binds)?;
                Ok(wrap_binds(&binds, format!("rt_get_i(rt, {col}, {idx})")))
            }
            Opcode::Coalesce => {
                let a = self.emit_expr(pos, ctx)?;
                let b = self.emit_expr(pos, ctx)?;
                Ok(format!(
                    "{{ let __a = {a}; if matches!(__a, Val::None) {{ {b} }} else {{ __a }} }}"
                ))
            }
            Opcode::Len => {
                let mut binds = String::new();
                let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                Ok(wrap_binds(&binds, format!("rt_len({col})?")))
            }
            Opcode::Has => {
                let mut binds = String::new();
                let item = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                Ok(wrap_binds(&binds, format!("rt_has(rt, {item}, {col})")))
            }
            Opcode::Push => {
                if matches!(self.tokens.get(*pos), Some(Token::Op(Opcode::GetK))) {
                    *pos += 1;
                    let mut binds = String::new();
                    let obj = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    let kid = match self.next_tok(pos)? {
                        Token::Key(k) => k,
                        other => return Err(format!("expected KeyId in <GET_K>, got {other:?}")),
                    };
                    let val = self.emit_expr(pos, ctx)?;
                    return Ok(wrap_binds(&binds, format!("rt_push_k({obj}, {kid}, {val})?")));
                }
                let mut binds = String::new();
                let list = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let val = self.emit_expr(pos, ctx)?;
                Ok(wrap_binds(&binds, format!("rt_push({list}, {val})?")))
            }
            Opcode::Slice => {
                let mut binds = String::new();
                let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let s = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let e = self.emit_arg_ref(pos, ctx, &mut binds)?;
                Ok(wrap_binds(&binds, format!("rt_slice({col}, {s}, {e})?")))
            }
            Opcode::Use | Opcode::Export | Opcode::Type | Opcode::Def => {
                Err(format!("declaration opcode {op} not allowed inside expression"))
            }
        }
    }

    fn emit_bin_res(&mut self, helper: &str, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        let mut binds = String::new();
        let a = self.emit_arg_ref(pos, ctx, &mut binds)?;
        let b = self.emit_arg_ref(pos, ctx, &mut binds)?;
        Ok(wrap_binds(&binds, format!("{helper}({a}, {b})?")))
    }
}

fn slice_contains_any(tokens: &[Token], ops: &[Opcode]) -> bool {
    tokens
        .iter()
        .any(|t| matches!(t, Token::Op(op) if ops.contains(op)))
}

/// Collect the outer `%i` params and `ctx.locals` indices referenced freely inside the AST node at `start`,
/// given `initial_depth` local bindings introduced at `start` (e.g. closure arity).
fn collect_free_vars_at(
    tokens: &[Token],
    start: usize,
    initial_depth: usize,
    outer_locals_len: usize,
) -> Result<(BTreeSet<u8>, BTreeSet<usize>), String> {
    scan_vars(tokens, start, initial_depth, outer_locals_len, false)
}

/// Returns true iff the local at `@0` upon entering `body_start` is captured by any `<FN>` or `<DEFER>` inside `body_start`.
fn is_local_captured(tokens: &[Token], body_start: usize) -> Result<bool, String> {
    let (_, locals) = scan_vars(tokens, body_start, 0, 1, true)?;
    Ok(locals.contains(&0))
}

fn scan_vars(
    tokens: &[Token],
    start: usize,
    initial_depth: usize,
    outer_locals_len: usize,
    capture_only: bool,
) -> Result<(BTreeSet<u8>, BTreeSet<usize>), String> {
    fn visit(
        tokens: &[Token],
        pos: &mut usize,
        depth: usize,
        outer_len: usize,
        in_capture: bool,
        params: &mut BTreeSet<u8>,
        locals: &mut BTreeSet<usize>,
    ) -> Result<(), String> {
        let tok = read_resolved_token(tokens, pos)?;
        match tok {
            Token::Param(i) => {
                if in_capture {
                    params.insert(i);
                }
                Ok(())
            }
            Token::Local(d) => {
                if in_capture {
                    let d = d as usize;
                    if d >= depth {
                        let outer_d = d - depth;
                        if let Some(idx) = outer_len.checked_sub(1 + outer_d) {
                            locals.insert(idx);
                        }
                    }
                }
                Ok(())
            }
            Token::Op(op) => match op {
                Opcode::None | Opcode::True | Opcode::False | Opcode::Break | Opcode::Cont => Ok(()),
                Opcode::Use | Opcode::Export => {
                    let _ = read_resolved_token(tokens, pos)?;
                    Ok(())
                }
                Opcode::Num => {
                    let (_, c) = decode_num_payload(&tokens[*pos..])?;
                    *pos += c;
                    Ok(())
                }
                Opcode::Defer => visit(tokens, pos, depth, outer_len, true, params, locals),
                Opcode::Ret
                | Opcode::Throw
                | Opcode::Say
                | Opcode::Out
                | Opcode::Neg
                | Opcode::Not
                | Opcode::Bnot
                | Opcode::Len => visit(tokens, pos, depth, outer_len, in_capture, params, locals),
                Opcode::GetK | Opcode::OptGet => {
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    let _ = read_resolved_token(tokens, pos)?;
                    Ok(())
                }
                Opcode::Set => {
                    if in_capture
                        && let Some(&Token::Local(d)) = tokens.get(*pos)
                    {
                        let d = d as usize;
                        if d >= depth
                            && let Some(idx) = outer_len.checked_sub(1 + (d - depth))
                        {
                            locals.insert(idx);
                        }
                    }
                    *pos += 1;
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)
                }
                Opcode::SetK => {
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    let _ = read_resolved_token(tokens, pos)?;
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)
                }
                Opcode::Let | Opcode::Box | Opcode::For | Opcode::Try => {
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    visit(tokens, pos, depth + 1, outer_len, in_capture, params, locals)
                }
                Opcode::While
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
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)
                }
                Opcode::If | Opcode::SetI | Opcode::Slice => {
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)
                }
                Opcode::Fn => {
                    let arity = match tokens.get(*pos) {
                        Some(&Token::Arity(a)) => {
                            *pos += 1;
                            a as usize
                        }
                        other => return Err(format!("expected Arity in <FN>, got {other:?}")),
                    };
                    visit(tokens, pos, depth + arity, outer_len, true, params, locals)
                }
                Opcode::Seq | Opcode::StrCat | Opcode::List => {
                    let n = match tokens.get(*pos) {
                        Some(&Token::Arity(a)) => {
                            *pos += 1;
                            a as usize
                        }
                        other => return Err(format!("expected Arity in {op}, got {other:?}")),
                    };
                    for _ in 0..n {
                        visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    }
                    Ok(())
                }
                Opcode::Call => {
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    let n = match tokens.get(*pos) {
                        Some(&Token::Arity(a)) => {
                            *pos += 1;
                            a as usize
                        }
                        other => return Err(format!("expected Arity in <CALL>, got {other:?}")),
                    };
                    for _ in 0..n {
                        visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    }
                    Ok(())
                }
                Opcode::Rec => {
                    let n = match tokens.get(*pos) {
                        Some(&Token::Arity(a)) => {
                            *pos += 1;
                            a as usize
                        }
                        other => return Err(format!("expected Arity in <REC>, got {other:?}")),
                    };
                    for _ in 0..n {
                        let _ = read_resolved_token(tokens, pos)?; // KeyId
                        visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    }
                    Ok(())
                }
                Opcode::Dict => {
                    let n = match tokens.get(*pos) {
                        Some(&Token::Arity(a)) => {
                            *pos += 1;
                            a as usize
                        }
                        other => return Err(format!("expected Arity in <DICT>, got {other:?}")),
                    };
                    for _ in 0..n {
                        visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                        visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    }
                    Ok(())
                }
                Opcode::Match => {
                    visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    let n = match tokens.get(*pos) {
                        Some(&Token::Arity(a)) => {
                            *pos += 1;
                            a as usize
                        }
                        other => return Err(format!("expected Arity in <MATCH>, got {other:?}")),
                    };
                    for _ in 0..n {
                        skip_node(tokens, pos)?; // pattern
                        visit(tokens, pos, depth, outer_len, in_capture, params, locals)?;
                    }
                    Ok(())
                }
                Opcode::Type => {
                    let _ = read_resolved_token(tokens, pos)?; // TypeId
                    let n = match tokens.get(*pos) {
                        Some(&Token::Arity(a)) => {
                            *pos += 1;
                            a as usize
                        }
                        other => return Err(format!("expected Arity in <TYPE>, got {other:?}")),
                    };
                    for _ in 0..(n * 2) {
                        let _ = read_resolved_token(tokens, pos)?;
                    }
                    Ok(())
                }
                Opcode::Def => {
                    let _ = read_resolved_token(tokens, pos)?; // FnId
                    *pos += 1; // Arity
                    skip_node(tokens, pos)
                }
            },
            _ => Ok(()),
        }
    }

    let mut params = BTreeSet::new();
    let mut locals = BTreeSet::new();
    let mut pos = start;
    visit(
        tokens,
        &mut pos,
        initial_depth,
        outer_locals_len,
        !capture_only,
        &mut params,
        &mut locals,
    )?;
    Ok((params, locals))
}
