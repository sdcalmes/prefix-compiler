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
const CODEC_NATIVE_SRC: &str = include_str!("codec_native.rs");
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
            + CODEC_NATIVE_SRC.len()
            + NET_NATIVE_SRC.len()
            + REGEX_ENGINE_SRC.len()
            + generated_body.len()
            + 1024,
    );
    out.push_str(AOT_RUNTIME_TEMPLATE);
    out.push_str("\nmod codec_native {\n");
    out.push_str(CODEC_NATIVE_SRC);
    out.push_str("\n}\n\nmod net_native {\n");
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

    let mut ext_fn_names: HashMap<u16, String> = HashMap::new();
    for (idx, name) in module.tables.fns.iter().enumerate() {
        let fid = FIRST_USER_FN_ID + idx as u16;
        if is_ext_intrinsic(name)
            && !fn_arities.contains_key(&fid)
            && module.externs.lookup_fn_by_id(fid).is_none()
        {
            ext_fn_names.insert(fid, name.clone());
        }
    }

    let mut cg = Codegen {
        tokens,
        strs: &module.tables.strs,
        fn_arities: &fn_arities,
        ext_fn_names: &ext_fn_names,
        next_var: 0,
    };

    for &(fn_id, arity, body_start, body_end) in &fn_defs {
        let body_slice = &tokens[body_start..body_end];
        let has_defer = slice_contains_any(body_slice, &[Opcode::Defer]);
        let has_calls = slice_contains_any(body_slice, &[Opcode::Call]);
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
            hoisted: HashMap::new(),
            hoisted_ints: HashMap::new(),
            in_slow_fallback: false,
        };
        let mut cur = body_start;
        let expr_code = cg.emit_expr_maybe_hoisted(&mut cur, &mut ctx, 4, 256)?;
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

        if !has_calls && !needs_ret_sig {
            let _ = writeln!(out, "    Ok({expr_code})");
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
            hoisted: HashMap::new(),
            hoisted_ints: HashMap::new(),
            in_slow_fallback: false,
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
    fs::write(src_dir.join("codec_native.rs"), CODEC_NATIVE_SRC)
        .map_err(|e| format!("failed to write src/codec_native.rs: {e}"))?;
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
    main_rs.push_str("mod codec_native;\n");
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
enum PrimTy {
    Int,
    Float,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalKind {
    Val,       // immutable owned `Val`
    Ref,       // borrowed `&Val` (closure param)
    StackMut,  // unboxed stack `mut Val` (never captured by any closure/defer)
    HeapBox,   // escaping `Rc<RefCell<Val>>`
    IntVal,    // unboxed immutable `i64`
    IntMut,    // unboxed mutable `mut i64`
    OptIntVal, // unboxed immutable `Option<i64>` (from hoisted slice read)
    OptIntMut, // unboxed mutable `mut Option<i64>`
    FloatVal,  // unboxed immutable `f64`
    FloatMut,  // unboxed mutable `mut f64`
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoxTarget {
    Int,
    Float,
    OptInt,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum VarKey {
    Param(u8),
    Local(usize),
}

#[derive(Clone)]
struct HoistInfo {
    guard_var: String,
    mutable: bool,
}

struct FnCtx {
    param_is_ref: bool,
    fn_needs_ret_sig: bool,
    locals: Vec<(String, LocalKind)>,
    in_try_depth: usize,
    hoisted: HashMap<VarKey, HoistInfo>,
    hoisted_ints: HashMap<VarKey, String>,
    in_slow_fallback: bool,
}

struct Codegen<'a> {
    tokens: &'a [Token],
    strs: &'a [String],
    fn_arities: &'a HashMap<u16, u8>,
    ext_fn_names: &'a HashMap<u16, String>,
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

    fn var_key_at(&self, pos: usize, ctx: &FnCtx) -> Option<(VarKey, usize)> {
        let (tok, consumed) = peek_resolved_token(self.tokens, pos)?;
        match tok {
            Token::Param(i) => Some((VarKey::Param(i), consumed)),
            Token::Local(d) => {
                let idx = ctx.locals.len().checked_sub(1 + d as usize)?;
                Some((VarKey::Local(idx), consumed))
            }
            _ => None,
        }
    }

    fn hoisted_at(&self, pos: usize, ctx: &FnCtx) -> Option<(HoistInfo, usize)> {
        let (vk, consumed) = self.var_key_at(pos, ctx)?;
        ctx.hoisted.get(&vk).cloned().map(|h| (h, consumed))
    }

    fn hoisted_int_at(&self, pos: usize, ctx: &FnCtx) -> Option<(String, usize)> {
        let (vk, consumed) = self.var_key_at(pos, ctx)?;
        ctx.hoisted_ints.get(&vk).cloned().map(|h| (h, consumed))
    }

    fn var_ref_expr(&self, vk: VarKey, ctx: &FnCtx) -> String {
        match vk {
            VarKey::Param(i) => {
                if ctx.param_is_ref {
                    format!("p{i}")
                } else {
                    format!("&p{i}")
                }
            }
            VarKey::Local(idx) => {
                let (name, kind) = &ctx.locals[idx];
                match kind {
                    LocalKind::Ref => name.clone(),
                    LocalKind::Val | LocalKind::StackMut => format!("&{name}"),
                    _ => unreachable!("only Val/Ref/StackMut locals are hoistable"),
                }
            }
        }
    }

    fn is_ext_fn_named(&self, id: u16, expected: &str) -> bool {
        self.ext_fn_names.get(&id).is_some_and(|n| n == expected)
    }

    /// Infer whether the AST node at `pos` is provably a native `i64` or `f64` (never `none` or other types).
    fn infer_prim_ty(&self, pos: usize, ctx: &FnCtx) -> Option<PrimTy> {
        let mut type_stack: Vec<Option<PrimTy>> = ctx
            .locals
            .iter()
            .enumerate()
            .map(|(idx, (_, k))| {
                if ctx.hoisted_ints.contains_key(&VarKey::Local(idx)) {
                    return Some(PrimTy::Int);
                }
                match k {
                    LocalKind::IntVal | LocalKind::IntMut => Some(PrimTy::Int),
                    LocalKind::FloatVal | LocalKind::FloatMut => Some(PrimTy::Float),
                    _ => None,
                }
            })
            .collect();
        let mut opt_int_stack: Vec<bool> = ctx
            .locals
            .iter()
            .map(|(_, k)| matches!(k, LocalKind::OptIntVal | LocalKind::OptIntMut))
            .collect();
        self.infer_prim_ty_with_env(pos, &mut type_stack, &mut opt_int_stack, ctx)
    }

    /// True if `pos` is either strictly `PrimTy::Int` OR `Option<i64>` (which errors on `None` in arithmetic/order ops).
    fn is_int_or_opt_int(&self, pos: usize, ctx: &FnCtx) -> bool {
        if self.infer_prim_ty(pos, ctx) == Some(PrimTy::Int) {
            return true;
        }
        let opt_int_stack: Vec<bool> = ctx
            .locals
            .iter()
            .map(|(_, k)| matches!(k, LocalKind::OptIntVal | LocalKind::OptIntMut))
            .collect();
        self.is_opt_int_expr(pos, &opt_int_stack, ctx)
    }

    fn is_int_or_opt_int_with_env(
        &self,
        pos: usize,
        type_stack: &mut Vec<Option<PrimTy>>,
        opt_int_stack: &mut Vec<bool>,
        ctx: &FnCtx,
    ) -> bool {
        self.infer_prim_ty_with_env(pos, type_stack, opt_int_stack, ctx) == Some(PrimTy::Int)
            || self.is_opt_int_expr(pos, opt_int_stack, ctx)
    }

    fn infer_prim_ty_with_env(
        &self,
        pos: usize,
        type_stack: &mut Vec<Option<PrimTy>>,
        opt_int_stack: &mut Vec<bool>,
        ctx: &FnCtx,
    ) -> Option<PrimTy> {
        let (tok, consumed) = peek_resolved_token(self.tokens, pos)?;
        let mut p = pos + consumed;
        match tok {
            Token::SmallInt(_) => Some(PrimTy::Int),
            Token::Param(i) => {
                if ctx.hoisted_ints.contains_key(&VarKey::Param(i)) {
                    Some(PrimTy::Int)
                } else {
                    None
                }
            }
            Token::Local(d) => {
                let idx = type_stack.len().checked_sub(1 + d as usize)?;
                type_stack[idx]
            }
            Token::Op(op) => match op {
                Opcode::Num => {
                    let (nv, _) = decode_num_payload(&self.tokens[p..]).ok()?;
                    match nv {
                        NumValue::Int(_) => Some(PrimTy::Int),
                        NumValue::Float(_) => Some(PrimTy::Float),
                    }
                }
                Opcode::Len
                | Opcode::Band
                | Opcode::Bor
                | Opcode::Bxor
                | Opcode::Bnot
                | Opcode::Shl
                | Opcode::Shr
                | Opcode::Idiv => Some(PrimTy::Int),
                Opcode::Div => Some(PrimTy::Float),
                Opcode::Neg => {
                    if self.is_int_or_opt_int_with_env(p, type_stack, opt_int_stack, ctx) {
                        Some(PrimTy::Int)
                    } else {
                        self.infer_prim_ty_with_env(p, type_stack, opt_int_stack, ctx)
                    }
                }
                Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Mod => {
                    let a_pos = p;
                    skip_node(self.tokens, &mut p).ok()?;
                    let b_pos = p;
                    let a_is_int_like =
                        self.is_int_or_opt_int_with_env(a_pos, type_stack, opt_int_stack, ctx);
                    let b_is_int_like =
                        self.is_int_or_opt_int_with_env(b_pos, type_stack, opt_int_stack, ctx);
                    if a_is_int_like && b_is_int_like {
                        return Some(PrimTy::Int);
                    }
                    let ta = self.infer_prim_ty_with_env(a_pos, type_stack, opt_int_stack, ctx);
                    let tb = self.infer_prim_ty_with_env(b_pos, type_stack, opt_int_stack, ctx);
                    match (ta, tb) {
                        (Some(PrimTy::Float), Some(_)) | (Some(_), Some(PrimTy::Float)) => {
                            Some(PrimTy::Float)
                        }
                        _ => None,
                    }
                }
                Opcode::If => {
                    skip_node(self.tokens, &mut p).ok()?; // cond
                    let t_pos = p;
                    skip_node(self.tokens, &mut p).ok()?; // then
                    let e_pos = p;
                    let tt = self.infer_prim_ty_with_env(t_pos, type_stack, opt_int_stack, ctx)?;
                    let te = self.infer_prim_ty_with_env(e_pos, type_stack, opt_int_stack, ctx)?;
                    if tt == te { Some(tt) } else { None }
                }
                Opcode::Call => {
                    let (Token::Fn(id), c2) = peek_resolved_token(self.tokens, p)? else {
                        return None;
                    };
                    p += c2;
                    let Token::Arity(n) = *self.tokens.get(p)? else {
                        return None;
                    };
                    p += 1;
                    match (id, n) {
                        (5, 1) => {
                            if self.is_int_or_opt_int_with_env(p, type_stack, opt_int_stack, ctx) {
                                Some(PrimTy::Int)
                            } else {
                                self.infer_prim_ty_with_env(p, type_stack, opt_int_stack, ctx)
                            }
                        }
                        (6 | 7, 2) => {
                            let a_pos = p;
                            skip_node(self.tokens, &mut p).ok()?;
                            let b_pos = p;
                            if self.is_int_or_opt_int_with_env(a_pos, type_stack, opt_int_stack, ctx)
                                && self.is_int_or_opt_int_with_env(
                                    b_pos,
                                    type_stack,
                                    opt_int_stack,
                                    ctx,
                                )
                            {
                                return Some(PrimTy::Int);
                            }
                            let ta = self.infer_prim_ty_with_env(a_pos, type_stack, opt_int_stack, ctx);
                            let tb = self.infer_prim_ty_with_env(b_pos, type_stack, opt_int_stack, ctx);
                            match (ta, tb) {
                                (Some(PrimTy::Float), Some(_)) | (Some(_), Some(PrimTy::Float)) => {
                                    Some(PrimTy::Float)
                                }
                                _ => None,
                            }
                        }
                        (12, 3) => {
                            let a_pos = p;
                            skip_node(self.tokens, &mut p).ok()?;
                            let b_pos = p;
                            skip_node(self.tokens, &mut p).ok()?;
                            let c_pos = p;
                            if self.is_int_or_opt_int_with_env(a_pos, type_stack, opt_int_stack, ctx)
                                && self.is_int_or_opt_int_with_env(
                                    b_pos,
                                    type_stack,
                                    opt_int_stack,
                                    ctx,
                                )
                                && self.is_int_or_opt_int_with_env(
                                    c_pos,
                                    type_stack,
                                    opt_int_stack,
                                    ctx,
                                )
                            {
                                Some(PrimTy::Int)
                            } else {
                                None
                            }
                        }
                        (8 | 9 | 10 | 43, 1) => Some(PrimTy::Int),
                        (11 | 13 | 14 | 114, 1) | (15, 2) | (115, 0) | (113, 1 | 2) => {
                            Some(PrimTy::Float)
                        }
                        (fid, 2)
                            if self.is_ext_fn_named(fid, "ushr")
                                || self.is_ext_fn_named(fid, "bytes.u16_be")
                                || self.is_ext_fn_named(fid, "bytes.u16_le")
                                || self.is_ext_fn_named(fid, "bytes.u32_be")
                                || self.is_ext_fn_named(fid, "bytes.u32_le") =>
                        {
                            Some(PrimTy::Int)
                        }
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// True if `pos` is an expression that produces an `Option<i64>` (an `OptIntVal` local or `GetI` on a hoisted slice).
    fn is_opt_int_expr(&self, pos: usize, opt_int_stack: &[bool], ctx: &FnCtx) -> bool {
        let Some((tok, consumed)) = peek_resolved_token(self.tokens, pos) else {
            return false;
        };
        match tok {
            Token::Local(d) => {
                if let Some(idx) = opt_int_stack.len().checked_sub(1 + d as usize) {
                    opt_int_stack[idx]
                } else {
                    false
                }
            }
            Token::Op(Opcode::GetI) => {
                let col_pos = pos + consumed;
                // Check if col refers to a hoisted outer variable
                let Some((ctok, _)) = peek_resolved_token(self.tokens, col_pos) else {
                    return false;
                };
                match ctok {
                    Token::Param(i) => ctx.hoisted.contains_key(&VarKey::Param(i)),
                    Token::Local(d) => {
                        let depth_delta = opt_int_stack.len().saturating_sub(ctx.locals.len());
                        if (d as usize) >= depth_delta {
                            let outer_d = d as usize - depth_delta;
                            if let Some(idx) = ctx.locals.len().checked_sub(1 + outer_d) {
                                return ctx.hoisted.contains_key(&VarKey::Local(idx));
                            }
                        }
                        false
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn is_hoisted_get_i(&self, pos: usize, ctx: &FnCtx) -> bool {
        if let Some(&Token::Op(Opcode::GetI)) = self.tokens.get(pos) {
            self.hoisted_at(pos + 1, ctx).is_some()
        } else {
            false
        }
    }

    /// Check if every `<SET>` to the newly boxed local at `@0` in `body_start` assigns a value matching `target`.
    fn box_is_always(&self, body_start: usize, target: BoxTarget, ctx: &FnCtx) -> bool {
        let mut type_stack: Vec<Option<PrimTy>> = ctx
            .locals
            .iter()
            .enumerate()
            .map(|(idx, (_, k))| {
                if ctx.hoisted_ints.contains_key(&VarKey::Local(idx)) {
                    return Some(PrimTy::Int);
                }
                match k {
                    LocalKind::IntVal | LocalKind::IntMut => Some(PrimTy::Int),
                    LocalKind::FloatVal | LocalKind::FloatMut => Some(PrimTy::Float),
                    _ => None,
                }
            })
            .collect();
        let mut opt_int_stack: Vec<bool> = ctx
            .locals
            .iter()
            .map(|(_, k)| matches!(k, LocalKind::OptIntVal | LocalKind::OptIntMut))
            .collect();
        let target_idx = type_stack.len();
        match target {
            BoxTarget::Int => {
                type_stack.push(Some(PrimTy::Int));
                opt_int_stack.push(false);
            }
            BoxTarget::Float => {
                type_stack.push(Some(PrimTy::Float));
                opt_int_stack.push(false);
            }
            BoxTarget::OptInt => {
                type_stack.push(None);
                opt_int_stack.push(true);
            }
        }
        let mut pos = body_start;
        self.check_box_prim_node(&mut pos, target_idx, target, &mut type_stack, &mut opt_int_stack, ctx)
    }

    fn box_is_always_prim(&self, body_start: usize, ty: PrimTy, ctx: &FnCtx) -> bool {
        let target = match ty {
            PrimTy::Int => BoxTarget::Int,
            PrimTy::Float => BoxTarget::Float,
        };
        self.box_is_always(body_start, target, ctx)
    }

    fn check_box_prim_node(
        &self,
        pos: &mut usize,
        target_idx: usize,
        target: BoxTarget,
        type_stack: &mut Vec<Option<PrimTy>>,
        opt_int_stack: &mut Vec<bool>,
        ctx: &FnCtx,
    ) -> bool {
        let Ok(tok) = read_resolved_token(self.tokens, pos) else {
            return false;
        };
        let Token::Op(op) = tok else {
            return true;
        };
        match op {
            Opcode::None | Opcode::True | Opcode::False | Opcode::Break | Opcode::Cont => true,
            Opcode::Num => {
                if let Ok((_, c)) = decode_num_payload(&self.tokens[*pos..]) {
                    *pos += c;
                    true
                } else {
                    false
                }
            }
            Opcode::Ret
            | Opcode::Throw
            | Opcode::Say
            | Opcode::Out
            | Opcode::Neg
            | Opcode::Not
            | Opcode::Bnot
            | Opcode::Len => {
                self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
            }
            Opcode::GetK | Opcode::OptGet => {
                let ok = self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx);
                ok && read_resolved_token(self.tokens, pos).is_ok()
            }
            Opcode::Set => {
                let Ok(Token::Local(d)) = read_resolved_token(self.tokens, pos) else {
                    return false;
                };
                let rhs_pos = *pos;
                let Some(idx) = type_stack.len().checked_sub(1 + d as usize) else {
                    return false;
                };
                if idx == target_idx {
                    let rhs_ok = match target {
                        BoxTarget::Int => {
                            self.infer_prim_ty_with_env(rhs_pos, type_stack, opt_int_stack, ctx)
                                == Some(PrimTy::Int)
                        }
                        BoxTarget::Float => {
                            self.infer_prim_ty_with_env(rhs_pos, type_stack, opt_int_stack, ctx)
                                == Some(PrimTy::Float)
                        }
                        BoxTarget::OptInt => self.is_int_or_opt_int_with_env(
                            rhs_pos,
                            type_stack,
                            opt_int_stack,
                            ctx,
                        ),
                    };
                    if !rhs_ok {
                        return false;
                    }
                } else {
                    // Preserve another box's inferred type if this mutation preserves it; otherwise clear.
                    let keeps_prim = type_stack[idx].is_some_and(|et| {
                        self.infer_prim_ty_with_env(rhs_pos, type_stack, opt_int_stack, ctx)
                            == Some(et)
                    });
                    if !keeps_prim {
                        let keeps_opt = opt_int_stack[idx]
                            && self.is_int_or_opt_int_with_env(
                                rhs_pos,
                                type_stack,
                                opt_int_stack,
                                ctx,
                            );
                        type_stack[idx] = None;
                        opt_int_stack[idx] = keeps_opt;
                    }
                }
                self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
            }
            Opcode::SetK => {
                if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                    return false;
                }
                if read_resolved_token(self.tokens, pos).is_err() {
                    return false;
                }
                self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
            }
            Opcode::Let => {
                let init_pos = *pos;
                let init_ty = self.infer_prim_ty_with_env(init_pos, type_stack, opt_int_stack, ctx);
                let init_opt = init_ty.is_none() && self.is_opt_int_expr(init_pos, opt_int_stack, ctx);
                if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                    return false;
                }
                type_stack.push(init_ty);
                opt_int_stack.push(init_opt);
                let ok = self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx);
                type_stack.pop();
                opt_int_stack.pop();
                ok
            }
            Opcode::Box => {
                let init_pos = *pos;
                let init_ty = self.infer_prim_ty_with_env(init_pos, type_stack, opt_int_stack, ctx);
                let init_opt = init_ty.is_none() && self.is_opt_int_expr(init_pos, opt_int_stack, ctx);
                if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                    return false;
                }
                let body_p = *pos;
                let (inner_ty, inner_opt) = if let Some(it) = init_ty {
                    let bt = match it {
                        PrimTy::Int => BoxTarget::Int,
                        PrimTy::Float => BoxTarget::Float,
                    };
                    type_stack.push(Some(it));
                    opt_int_stack.push(false);
                    let mut probe = body_p;
                    let inner_idx = type_stack.len() - 1;
                    let stays =
                        self.check_box_prim_node(&mut probe, inner_idx, bt, type_stack, opt_int_stack, ctx);
                    type_stack.pop();
                    opt_int_stack.pop();
                    if stays {
                        (Some(it), false)
                    } else if it == PrimTy::Int {
                        type_stack.push(None);
                        opt_int_stack.push(true);
                        let mut probe2 = body_p;
                        let inner_idx2 = type_stack.len() - 1;
                        let stays_opt = self.check_box_prim_node(
                            &mut probe2,
                            inner_idx2,
                            BoxTarget::OptInt,
                            type_stack,
                            opt_int_stack,
                            ctx,
                        );
                        type_stack.pop();
                        opt_int_stack.pop();
                        (None, stays_opt)
                    } else {
                        (None, false)
                    }
                } else if init_opt {
                    type_stack.push(None);
                    opt_int_stack.push(true);
                    let mut probe = body_p;
                    let inner_idx = type_stack.len() - 1;
                    let stays_opt = self.check_box_prim_node(
                        &mut probe,
                        inner_idx,
                        BoxTarget::OptInt,
                        type_stack,
                        opt_int_stack,
                        ctx,
                    );
                    type_stack.pop();
                    opt_int_stack.pop();
                    (None, stays_opt)
                } else {
                    (None, false)
                };
                type_stack.push(inner_ty);
                opt_int_stack.push(inner_opt);
                let ok = self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx);
                type_stack.pop();
                opt_int_stack.pop();
                ok
            }
            Opcode::For => {
                let is_range = matches!(self.tokens.get(*pos), Some(Token::Op(Opcode::Range)));
                if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                    return false;
                }
                type_stack.push(if is_range { Some(PrimTy::Int) } else { None });
                opt_int_stack.push(false);
                let ok = self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx);
                type_stack.pop();
                opt_int_stack.pop();
                ok
            }
            Opcode::Try => {
                if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                    return false;
                }
                type_stack.push(None);
                opt_int_stack.push(false);
                let ok = self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx);
                type_stack.pop();
                opt_int_stack.pop();
                ok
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
                self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
                    && self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
            }
            Opcode::If | Opcode::SetI | Opcode::Slice => {
                self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
                    && self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
                    && self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
            }
            Opcode::Seq | Opcode::StrCat | Opcode::List => {
                let Some(&Token::Arity(n)) = self.tokens.get(*pos) else {
                    return false;
                };
                *pos += 1;
                for _ in 0..n {
                    if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                        return false;
                    }
                }
                true
            }
            Opcode::Call => {
                if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                    return false;
                }
                let Some(&Token::Arity(n)) = self.tokens.get(*pos) else {
                    return false;
                };
                *pos += 1;
                for _ in 0..n {
                    if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                        return false;
                    }
                }
                true
            }
            Opcode::Rec => {
                let Some(&Token::Arity(n)) = self.tokens.get(*pos) else {
                    return false;
                };
                *pos += 1;
                for _ in 0..n {
                    if read_resolved_token(self.tokens, pos).is_err() {
                        return false;
                    }
                    if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                        return false;
                    }
                }
                true
            }
            Opcode::Dict => {
                let Some(&Token::Arity(n)) = self.tokens.get(*pos) else {
                    return false;
                };
                *pos += 1;
                for _ in 0..n {
                    if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
                        || !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx)
                    {
                        return false;
                    }
                }
                true
            }
            Opcode::Match => {
                if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                    return false;
                }
                let Some(&Token::Arity(n)) = self.tokens.get(*pos) else {
                    return false;
                };
                *pos += 1;
                for _ in 0..n {
                    if skip_node(self.tokens, pos).is_err() {
                        return false;
                    }
                    if !self.check_box_prim_node(pos, target_idx, target, type_stack, opt_int_stack, ctx) {
                        return false;
                    }
                }
                true
            }
            Opcode::Fn | Opcode::Defer => {
                // Non-captured boxes can never be mutated inside a closure/defer (already verified !captured)
                let _ = skip_node(self.tokens, pos);
                true
            }
            _ => false,
        }
    }

    /// Analyze AST node(s) at `starts` to find outer `VarKey`s that are strictly accessed via
    /// `GetI` / `SetI` (with strictly integer-valued writes) / `Len` with no escapes and no opaque calls.
    fn find_hoistable_vars_multi(
        &self,
        starts: &[usize],
        loop_var_is_int: Option<bool>,
        ctx: &FnCtx,
        min_uses: usize,
    ) -> Vec<(VarKey, bool)> {
        #[derive(Clone)]
        enum ScanTy {
            Unknown,
            StrictInt(Vec<VarKey>),
            OptInt(Vec<VarKey>),
        }
        struct HoistScan<'b> {
            tokens: &'b [Token],
            ext_fn_names: &'b HashMap<u16, String>,
            outer_len: usize,
            already_hoisted: &'b HashMap<VarKey, HoistInfo>,
            stats: HashMap<VarKey, (usize, usize, bool)>,
            write_deps: HashMap<VarKey, Vec<VarKey>>,
            has_opaque: bool,
        }
        impl<'b> HoistScan<'b> {
            fn is_pure_scalar_call(&self, pos: usize) -> bool {
                let Some((Token::Fn(id), _)) = peek_resolved_token(self.tokens, pos) else {
                    return false;
                };
                matches!(id, 5..=15 | 43 | 113..=115)
                    || self.ext_fn_names.get(&id).is_some_and(|n| n == "ushr")
            }

            fn outer_key(&self, pos: usize, depth: usize) -> Option<(VarKey, usize)> {
                let (tok, consumed) = peek_resolved_token(self.tokens, pos)?;
                match tok {
                    Token::Param(i) => Some((VarKey::Param(i), consumed)),
                    Token::Local(d) => {
                        let d = d as usize;
                        if d >= depth {
                            let idx = self.outer_len.checked_sub(1 + (d - depth))?;
                            Some((VarKey::Local(idx), consumed))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }

            fn mark_escape(&mut self, vk: VarKey) {
                self.stats.entry(vk).or_insert((0, 0, false)).2 = true;
            }

            fn merge_deps(a: &[VarKey], b: &[VarKey]) -> Vec<VarKey> {
                let mut out = a.to_vec();
                for &k in b {
                    if !out.contains(&k) {
                        out.push(k);
                    }
                }
                out
            }

            fn visit(&mut self, pos: &mut usize, depth: usize, local_tys: &mut Vec<ScanTy>) {
                if self.has_opaque {
                    let _ = skip_node(self.tokens, pos);
                    return;
                }
                let start = *pos;
                let Ok(tok) = read_resolved_token(self.tokens, pos) else {
                    self.has_opaque = true;
                    return;
                };
                match tok {
                    Token::Param(i) => self.mark_escape(VarKey::Param(i)),
                    Token::Local(d) => {
                        let d = d as usize;
                        if d >= depth
                            && let Some(idx) = self.outer_len.checked_sub(1 + (d - depth))
                        {
                            self.mark_escape(VarKey::Local(idx));
                        }
                    }
                    Token::Op(op) => match op {
                        Opcode::None | Opcode::True | Opcode::False | Opcode::Break | Opcode::Cont => {}
                        Opcode::Num => {
                            if let Ok((_, c)) = decode_num_payload(&self.tokens[*pos..]) {
                                *pos += c;
                            }
                        }
                        Opcode::Fn | Opcode::Defer => {
                            self.has_opaque = true;
                            *pos = start;
                            let _ = skip_node(self.tokens, pos);
                        }
                        Opcode::GetI => {
                            if let Some((vk, c)) = self.outer_key(*pos, depth) {
                                *pos += c;
                                self.stats.entry(vk).or_insert((0, 0, false)).0 += 1;
                            } else {
                                self.visit(pos, depth, local_tys);
                            }
                            self.visit(pos, depth, local_tys);
                        }
                        Opcode::SetI => {
                            let col_vk = self.outer_key(*pos, depth);
                            if let Some((vk, c)) = col_vk {
                                *pos += c;
                                self.visit(pos, depth, local_tys); // idx
                                let val_pos = *pos;
                                match self.classify_expr(val_pos, depth, local_tys) {
                                    ScanTy::StrictInt(deps) => {
                                        self.stats.entry(vk).or_insert((0, 0, false)).1 += 1;
                                        let entry = self.write_deps.entry(vk).or_default();
                                        for dvk in deps {
                                            if !self.already_hoisted.contains_key(&dvk)
                                                && !entry.contains(&dvk)
                                            {
                                                entry.push(dvk);
                                            }
                                        }
                                    }
                                    _ => {
                                        self.mark_escape(vk);
                                    }
                                }
                                self.visit(pos, depth, local_tys); // val
                            } else {
                                self.visit(pos, depth, local_tys);
                                self.visit(pos, depth, local_tys);
                                self.visit(pos, depth, local_tys);
                            }
                        }
                        Opcode::Len => {
                            if let Some((vk, c)) = self.outer_key(*pos, depth) {
                                *pos += c;
                                self.stats.entry(vk).or_insert((0, 0, false)).0 += 1;
                            } else {
                                self.visit(pos, depth, local_tys);
                            }
                        }
                        Opcode::Call => {
                            if !self.is_pure_scalar_call(*pos) {
                                self.has_opaque = true;
                                *pos = start;
                                let _ = skip_node(self.tokens, pos);
                                return;
                            }
                            let _ = read_resolved_token(self.tokens, pos);
                            let Some(&Token::Arity(n)) = self.tokens.get(*pos) else {
                                self.has_opaque = true;
                                return;
                            };
                            *pos += 1;
                            for _ in 0..n {
                                self.visit(pos, depth, local_tys);
                            }
                        }
                        Opcode::Set => {
                            if let Ok(Token::Local(d)) = read_resolved_token(self.tokens, pos) {
                                let d = d as usize;
                                if d >= depth
                                    && let Some(idx) = self.outer_len.checked_sub(1 + (d - depth))
                                {
                                    self.mark_escape(VarKey::Local(idx));
                                } else if let Some(lidx) = local_tys.len().checked_sub(1 + d) {
                                    let rhs_ty = self.classify_expr(*pos, depth, local_tys);
                                    local_tys[lidx] = match (&local_tys[lidx], rhs_ty) {
                                        (ScanTy::StrictInt(d1), ScanTy::StrictInt(d2)) => {
                                            ScanTy::StrictInt(Self::merge_deps(d1, &d2))
                                        }
                                        (
                                            ScanTy::StrictInt(d1) | ScanTy::OptInt(d1),
                                            ScanTy::StrictInt(d2) | ScanTy::OptInt(d2),
                                        ) => ScanTy::OptInt(Self::merge_deps(d1, &d2)),
                                        _ => ScanTy::Unknown,
                                    };
                                }
                            }
                            self.visit(pos, depth, local_tys);
                        }
                        Opcode::Let | Opcode::Box => {
                            let ty = self.classify_expr(*pos, depth, local_tys);
                            self.visit(pos, depth, local_tys);
                            local_tys.push(ty);
                            self.visit(pos, depth + 1, local_tys);
                            local_tys.pop();
                        }
                        Opcode::For => {
                            let is_range = matches!(self.tokens.get(*pos), Some(Token::Op(Opcode::Range)));
                            self.visit(pos, depth, local_tys);
                            local_tys.push(if is_range {
                                ScanTy::StrictInt(Vec::new())
                            } else {
                                ScanTy::Unknown
                            });
                            self.visit(pos, depth + 1, local_tys);
                            local_tys.pop();
                        }
                        Opcode::Try => {
                            self.visit(pos, depth, local_tys);
                            local_tys.push(ScanTy::Unknown);
                            self.visit(pos, depth + 1, local_tys);
                            local_tys.pop();
                        }
                        Opcode::Ret
                        | Opcode::Throw
                        | Opcode::Say
                        | Opcode::Out
                        | Opcode::Neg
                        | Opcode::Not
                        | Opcode::Bnot => self.visit(pos, depth, local_tys),
                        Opcode::GetK | Opcode::OptGet => {
                            self.visit(pos, depth, local_tys);
                            let _ = read_resolved_token(self.tokens, pos);
                        }
                        Opcode::SetK => {
                            self.visit(pos, depth, local_tys);
                            let _ = read_resolved_token(self.tokens, pos);
                            self.visit(pos, depth, local_tys);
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
                        | Opcode::Coalesce
                        | Opcode::Has
                        | Opcode::Push => {
                            self.visit(pos, depth, local_tys);
                            self.visit(pos, depth, local_tys);
                        }
                        Opcode::If | Opcode::Slice => {
                            self.visit(pos, depth, local_tys);
                            self.visit(pos, depth, local_tys);
                            self.visit(pos, depth, local_tys);
                        }
                        Opcode::Seq | Opcode::StrCat | Opcode::List => {
                            if let Some(&Token::Arity(n)) = self.tokens.get(*pos) {
                                *pos += 1;
                                for _ in 0..n {
                                    self.visit(pos, depth, local_tys);
                                }
                            }
                        }
                        Opcode::Rec => {
                            if let Some(&Token::Arity(n)) = self.tokens.get(*pos) {
                                *pos += 1;
                                for _ in 0..n {
                                    let _ = read_resolved_token(self.tokens, pos);
                                    self.visit(pos, depth, local_tys);
                                }
                            }
                        }
                        Opcode::Dict => {
                            if let Some(&Token::Arity(n)) = self.tokens.get(*pos) {
                                *pos += 1;
                                for _ in 0..n {
                                    self.visit(pos, depth, local_tys);
                                    self.visit(pos, depth, local_tys);
                                }
                            }
                        }
                        Opcode::Match => {
                            self.visit(pos, depth, local_tys);
                            if let Some(&Token::Arity(n)) = self.tokens.get(*pos) {
                                *pos += 1;
                                for _ in 0..n {
                                    let _ = skip_node(self.tokens, pos);
                                    self.visit(pos, depth, local_tys);
                                }
                            }
                        }
                        _ => self.has_opaque = true,
                    },
                    _ => {}
                }
            }

            fn classify_expr(&self, pos: usize, depth: usize, local_tys: &[ScanTy]) -> ScanTy {
                let Some((tok, consumed)) = peek_resolved_token(self.tokens, pos) else {
                    return ScanTy::Unknown;
                };
                let mut p = pos + consumed;
                match tok {
                    Token::SmallInt(_) => ScanTy::StrictInt(Vec::new()),
                    Token::Local(d) => {
                        let d = d as usize;
                        if let Some(idx) = local_tys.len().checked_sub(1 + d) {
                            local_tys[idx].clone()
                        } else {
                            ScanTy::Unknown
                        }
                    }
                    Token::Op(Opcode::Num) => match decode_num_payload(&self.tokens[p..]) {
                        Ok((NumValue::Int(_), _)) => ScanTy::StrictInt(Vec::new()),
                        _ => ScanTy::Unknown,
                    },
                    Token::Op(
                        Opcode::Band
                        | Opcode::Bor
                        | Opcode::Bxor
                        | Opcode::Bnot
                        | Opcode::Shl
                        | Opcode::Shr
                        | Opcode::Idiv
                        | Opcode::Len,
                    ) => ScanTy::StrictInt(Vec::new()),
                    Token::Op(Opcode::GetI) => {
                        if let Some((vk, _)) = self.outer_key(p, depth) {
                            ScanTy::OptInt(vec![vk])
                        } else {
                            ScanTy::Unknown
                        }
                    }
                    Token::Op(Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::Mod) => {
                        let a = p;
                        if skip_node(self.tokens, &mut p).is_err() {
                            return ScanTy::Unknown;
                        }
                        let ta = self.classify_expr(a, depth, local_tys);
                        let tb = self.classify_expr(p, depth, local_tys);
                        match (ta, tb) {
                            (
                                ScanTy::StrictInt(da) | ScanTy::OptInt(da),
                                ScanTy::StrictInt(db) | ScanTy::OptInt(db),
                            ) => ScanTy::StrictInt(Self::merge_deps(&da, &db)),
                            _ => ScanTy::Unknown,
                        }
                    }
                    Token::Op(Opcode::Neg) => match self.classify_expr(p, depth, local_tys) {
                        ScanTy::StrictInt(d) | ScanTy::OptInt(d) => ScanTy::StrictInt(d),
                        ScanTy::Unknown => ScanTy::Unknown,
                    },
                    Token::Op(Opcode::Call) => {
                        let Some((Token::Fn(id), c2)) = peek_resolved_token(self.tokens, p) else {
                            return ScanTy::Unknown;
                        };
                        p += c2;
                        let Some(&Token::Arity(n)) = self.tokens.get(p) else {
                            return ScanTy::Unknown;
                        };
                        p += 1;
                        match (id, n) {
                            (12, 3) => {
                                let a = p;
                                if skip_node(self.tokens, &mut p).is_err() {
                                    return ScanTy::Unknown;
                                }
                                let b = p;
                                if skip_node(self.tokens, &mut p).is_err() {
                                    return ScanTy::Unknown;
                                }
                                let ta = self.classify_expr(a, depth, local_tys);
                                let tb = self.classify_expr(b, depth, local_tys);
                                let tc = self.classify_expr(p, depth, local_tys);
                                match (ta, tb, tc) {
                                    (
                                        ScanTy::StrictInt(da) | ScanTy::OptInt(da),
                                        ScanTy::StrictInt(db) | ScanTy::OptInt(db),
                                        ScanTy::StrictInt(dc) | ScanTy::OptInt(dc),
                                    ) => {
                                        let ab = Self::merge_deps(&da, &db);
                                        ScanTy::StrictInt(Self::merge_deps(&ab, &dc))
                                    }
                                    _ => ScanTy::Unknown,
                                }
                            }
                            (5, 1) => match self.classify_expr(p, depth, local_tys) {
                                ScanTy::StrictInt(d) | ScanTy::OptInt(d) => ScanTy::StrictInt(d),
                                ScanTy::Unknown => ScanTy::Unknown,
                            },
                            (6 | 7, 2) => {
                                let a = p;
                                if skip_node(self.tokens, &mut p).is_err() {
                                    return ScanTy::Unknown;
                                }
                                match (
                                    self.classify_expr(a, depth, local_tys),
                                    self.classify_expr(p, depth, local_tys),
                                ) {
                                    (
                                        ScanTy::StrictInt(da) | ScanTy::OptInt(da),
                                        ScanTy::StrictInt(db) | ScanTy::OptInt(db),
                                    ) => ScanTy::StrictInt(Self::merge_deps(&da, &db)),
                                    _ => ScanTy::Unknown,
                                }
                            }
                            (8 | 9 | 10 | 43, 1) => ScanTy::StrictInt(Vec::new()),
                            (fid, 2) if self.ext_fn_names.get(&fid).is_some_and(|s| s == "ushr") => {
                                ScanTy::StrictInt(Vec::new())
                            }
                            _ => ScanTy::Unknown,
                        }
                    }
                    _ => ScanTy::Unknown,
                }
            }
        }

        let mut scan = HoistScan {
            tokens: self.tokens,
            ext_fn_names: self.ext_fn_names,
            outer_len: ctx.locals.len(),
            already_hoisted: &ctx.hoisted,
            stats: HashMap::new(),
            write_deps: HashMap::new(),
            has_opaque: false,
        };
        let mut local_tys: Vec<ScanTy> = ctx
            .locals
            .iter()
            .map(|(_, k)| match k {
                LocalKind::IntVal | LocalKind::IntMut => ScanTy::StrictInt(Vec::new()),
                LocalKind::OptIntVal | LocalKind::OptIntMut => ScanTy::OptInt(Vec::new()),
                _ => ScanTy::Unknown,
            })
            .collect();
        let initial_depth = if let Some(is_int) = loop_var_is_int {
            local_tys.push(if is_int {
                ScanTy::StrictInt(Vec::new())
            } else {
                ScanTy::Unknown
            });
            1
        } else {
            0
        };
        for &start in starts {
            let mut p = start;
            scan.visit(&mut p, initial_depth, &mut local_tys);
        }
        if scan.has_opaque {
            return Vec::new();
        }
        let mut out: Vec<(VarKey, bool)> = scan
            .stats
            .into_iter()
            .filter_map(|(vk, (reads, writes, escaped))| {
                if escaped || reads + writes < min_uses || ctx.hoisted.contains_key(&vk) {
                    return None;
                }
                if let VarKey::Local(idx) = vk {
                    let kind = ctx.locals[idx].1;
                    if !matches!(kind, LocalKind::Val | LocalKind::Ref | LocalKind::StackMut) {
                        return None;
                    }
                }
                Some((vk, writes > 0))
            })
            .collect();
        out.sort_by_key(|&(vk, _)| vk);
        out.truncate(6);
        loop {
            let before = out.len();
            let chosen: BTreeSet<VarKey> = out.iter().map(|&(vk, _)| vk).collect();
            out.retain(|&(vk, is_mut)| {
                if !is_mut {
                    return true;
                }
                scan.write_deps
                    .get(&vk)
                    .is_none_or(|deps| deps.iter().all(|d| chosen.contains(d)))
            });
            if out.len() == before {
                break;
            }
        }
        out
    }

    /// Find read-only outer `Param` / `Val` / unmutated `StackMut` variables used in integer/index/range
    /// expressions inside `starts` so they can be unboxed once via `&Val::Int(hi)` in the hoist `if let`.
    fn find_hoistable_int_vars(
        &self,
        starts: &[usize],
        initial_depth: usize,
        ctx: &FnCtx,
        slice_keys: &[VarKey],
    ) -> Vec<VarKey> {
        struct IntScan<'b> {
            tokens: &'b [Token],
            ext_fn_names: &'b HashMap<u16, String>,
            outer_len: usize,
            int_uses: BTreeSet<VarKey>,
            mutated: BTreeSet<VarKey>,
        }
        impl<'b> IntScan<'b> {
            fn outer_key(&self, pos: usize, depth: usize) -> Option<VarKey> {
                let (tok, _) = peek_resolved_token(self.tokens, pos)?;
                match tok {
                    Token::Param(i) => Some(VarKey::Param(i)),
                    Token::Local(d) => {
                        let d = d as usize;
                        if d >= depth {
                            self.outer_len.checked_sub(1 + (d - depth)).map(VarKey::Local)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }

            fn note_int_operand(&mut self, pos: usize, depth: usize) {
                if let Some(vk) = self.outer_key(pos, depth) {
                    self.int_uses.insert(vk);
                }
            }

            fn visit(&mut self, pos: &mut usize, depth: usize) {
                let Ok(tok) = read_resolved_token(self.tokens, pos) else {
                    return;
                };
                let Token::Op(op) = tok else {
                    return;
                };
                match op {
                    Opcode::None | Opcode::True | Opcode::False | Opcode::Break | Opcode::Cont => {}
                    Opcode::Num => {
                        if let Ok((_, c)) = decode_num_payload(&self.tokens[*pos..]) {
                            *pos += c;
                        }
                    }
                    Opcode::Fn | Opcode::Defer => {
                        let _ = skip_node(self.tokens, pos);
                    }
                    Opcode::Set => {
                        if let Ok(Token::Local(d)) = read_resolved_token(self.tokens, pos) {
                            let d = d as usize;
                            if d >= depth
                                && let Some(idx) = self.outer_len.checked_sub(1 + (d - depth))
                            {
                                self.mutated.insert(VarKey::Local(idx));
                            }
                        }
                        self.visit(pos, depth);
                    }
                    Opcode::Let | Opcode::Box | Opcode::For | Opcode::Try => {
                        self.visit(pos, depth);
                        self.visit(pos, depth + 1);
                    }
                    Opcode::Add
                    | Opcode::Sub
                    | Opcode::Mul
                    | Opcode::Idiv
                    | Opcode::Mod
                    | Opcode::Band
                    | Opcode::Bor
                    | Opcode::Bxor
                    | Opcode::Shl
                    | Opcode::Shr
                    | Opcode::Lt
                    | Opcode::Lte
                    | Opcode::Gt
                    | Opcode::Gte
                    | Opcode::Range => {
                        self.note_int_operand(*pos, depth);
                        self.visit(pos, depth);
                        self.note_int_operand(*pos, depth);
                        self.visit(pos, depth);
                    }
                    Opcode::Neg | Opcode::Bnot => {
                        self.note_int_operand(*pos, depth);
                        self.visit(pos, depth);
                    }
                    Opcode::GetI => {
                        self.visit(pos, depth); // col
                        self.note_int_operand(*pos, depth); // idx
                        self.visit(pos, depth);
                    }
                    Opcode::SetI => {
                        self.visit(pos, depth); // col
                        self.note_int_operand(*pos, depth); // idx
                        self.visit(pos, depth);
                        self.visit(pos, depth); // val
                    }
                    Opcode::GetK | Opcode::OptGet => {
                        self.visit(pos, depth);
                        let _ = read_resolved_token(self.tokens, pos);
                    }
                    Opcode::SetK => {
                        self.visit(pos, depth);
                        let _ = read_resolved_token(self.tokens, pos);
                        self.visit(pos, depth);
                    }
                    Opcode::Ret | Opcode::Throw | Opcode::Say | Opcode::Out | Opcode::Not | Opcode::Len => {
                        self.visit(pos, depth);
                    }
                    Opcode::While
                    | Opcode::Div
                    | Opcode::Pow
                    | Opcode::Eq
                    | Opcode::Neq
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Coalesce
                    | Opcode::Has
                    | Opcode::Push => {
                        self.visit(pos, depth);
                        self.visit(pos, depth);
                    }
                    Opcode::If | Opcode::Slice => {
                        self.visit(pos, depth);
                        self.visit(pos, depth);
                        self.visit(pos, depth);
                    }
                    Opcode::Seq | Opcode::StrCat | Opcode::List => {
                        if let Some(&Token::Arity(n)) = self.tokens.get(*pos) {
                            *pos += 1;
                            for _ in 0..n {
                                self.visit(pos, depth);
                            }
                        }
                    }
                    Opcode::Call => {
                        let is_int_fn = if let Some((Token::Fn(id), _)) =
                            peek_resolved_token(self.tokens, *pos)
                        {
                            matches!(id, 5 | 6 | 7 | 12)
                                || self.ext_fn_names.get(&id).is_some_and(|s| s == "ushr")
                        } else {
                            false
                        };
                        self.visit(pos, depth);
                        if let Some(&Token::Arity(n)) = self.tokens.get(*pos) {
                            *pos += 1;
                            for _ in 0..n {
                                if is_int_fn {
                                    self.note_int_operand(*pos, depth);
                                }
                                self.visit(pos, depth);
                            }
                        }
                    }
                    Opcode::Rec => {
                        if let Some(&Token::Arity(n)) = self.tokens.get(*pos) {
                            *pos += 1;
                            for _ in 0..n {
                                let _ = read_resolved_token(self.tokens, pos);
                                self.visit(pos, depth);
                            }
                        }
                    }
                    Opcode::Dict => {
                        if let Some(&Token::Arity(n)) = self.tokens.get(*pos) {
                            *pos += 1;
                            for _ in 0..n {
                                self.visit(pos, depth);
                                self.visit(pos, depth);
                            }
                        }
                    }
                    Opcode::Match => {
                        self.visit(pos, depth);
                        if let Some(&Token::Arity(n)) = self.tokens.get(*pos) {
                            *pos += 1;
                            for _ in 0..n {
                                let _ = skip_node(self.tokens, pos);
                                self.visit(pos, depth);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut scan = IntScan {
            tokens: self.tokens,
            ext_fn_names: self.ext_fn_names,
            outer_len: ctx.locals.len(),
            int_uses: BTreeSet::new(),
            mutated: BTreeSet::new(),
        };
        for &s in starts {
            let mut p = s;
            scan.visit(&mut p, initial_depth);
        }
        let mut out: Vec<VarKey> = scan
            .int_uses
            .into_iter()
            .filter(|vk| {
                if scan.mutated.contains(vk)
                    || slice_keys.contains(vk)
                    || ctx.hoisted.contains_key(vk)
                    || ctx.hoisted_ints.contains_key(vk)
                {
                    return false;
                }
                if let VarKey::Local(idx) = *vk {
                    let kind = ctx.locals[idx].1;
                    if !matches!(kind, LocalKind::Val | LocalKind::Ref | LocalKind::StackMut) {
                        return false;
                    }
                }
                true
            })
            .collect();
        out.truncate(6);
        out
    }

    fn emit_expr_maybe_hoisted(
        &mut self,
        pos: &mut usize,
        ctx: &mut FnCtx,
        min_uses: usize,
        max_list_scan: usize,
    ) -> Result<String, String> {
        if ctx.in_slow_fallback {
            return self.emit_expr(pos, ctx);
        }
        let candidates = self.find_hoistable_vars_multi(&[*pos], None, ctx, min_uses);
        if candidates.is_empty() {
            return self.emit_expr(pos, ctx);
        }
        let slice_keys: Vec<VarKey> = candidates.iter().map(|&(vk, _)| vk).collect();
        let int_candidates = self.find_hoistable_int_vars(&[*pos], 0, ctx, &slice_keys);
        let start = *pos;
        let mut guards = Vec::with_capacity(candidates.len());
        for &(vk, mutable) in &candidates {
            let gvar = self.fresh("h");
            ctx.hoisted.insert(
                vk,
                HoistInfo {
                    guard_var: gvar.clone(),
                    mutable,
                },
            );
            guards.push((vk, gvar, mutable));
        }
        let mut int_guards = Vec::with_capacity(int_candidates.len());
        for &vk in &int_candidates {
            let ivar = self.fresh("hi");
            ctx.hoisted_ints.insert(vk, ivar.clone());
            int_guards.push((vk, ivar));
        }
        let fast = self.emit_expr(pos, ctx)?;
        let end_pos = *pos;
        for (vk, _, _) in &guards {
            ctx.hoisted.remove(vk);
        }
        for (vk, _) in &int_guards {
            ctx.hoisted_ints.remove(vk);
        }
        *pos = start;
        let prev_slow = ctx.in_slow_fallback;
        ctx.in_slow_fallback = true;
        let slow = self.emit_expr(pos, ctx)?;
        ctx.in_slow_fallback = prev_slow;
        debug_assert_eq!(*pos, end_pos);

        let mut pats: Vec<String> = guards
            .iter()
            .map(|(_, gv, m)| {
                if *m {
                    format!("Some(mut {gv})")
                } else {
                    format!("Some({gv})")
                }
            })
            .collect();
        let mut exprs: Vec<String> = guards
            .iter()
            .map(|(vk, _, m)| {
                let vref = self.var_ref_expr(*vk, ctx);
                if *m {
                    format!("rt_hoist_rw({vref}, {max_list_scan})")
                } else {
                    format!("rt_hoist_ro({vref}, {max_list_scan})")
                }
            })
            .collect();
        for (vk, iv) in &int_guards {
            pats.push(format!("&Val::Int({iv})"));
            exprs.push(self.var_ref_expr(*vk, ctx));
        }
        Ok(format!(
            "if let ({}) = ({}) {{ {fast} }} else {{ {slow} }}",
            pats.join(", "),
            exprs.join(", ")
        ))
    }

    /// Emit an expression directly as a native Rust `i64`.
    fn emit_i64(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        if let Some((hi, consumed)) = self.hoisted_int_at(*pos, ctx) {
            *pos += consumed;
            return Ok(hi);
        }
        if let Some((tok, consumed)) = peek_resolved_token(self.tokens, *pos) {
            match tok {
                Token::SmallInt(n) => {
                    *pos += consumed;
                    return Ok(format!("{n}_i64"));
                }
                Token::Param(i) => {
                    *pos += consumed;
                    let pref = if ctx.param_is_ref {
                        format!("p{i}")
                    } else {
                        format!("&p{i}")
                    };
                    return Ok(format!("as_i64({pref})?"));
                }
                Token::Local(d) => {
                    let idx = ctx
                        .locals
                        .len()
                        .checked_sub(1 + d as usize)
                        .ok_or_else(|| format!("local @{d} out of bounds in emit_i64"))?;
                    let (name, kind) = (ctx.locals[idx].0.clone(), ctx.locals[idx].1);
                    *pos += consumed;
                    return Ok(match kind {
                        LocalKind::IntVal | LocalKind::IntMut => name,
                        LocalKind::OptIntVal | LocalKind::OptIntMut => {
                            format!("rt_opt_i64_unwrap({name})?")
                        }
                        LocalKind::Ref => format!("as_i64({name})?"),
                        LocalKind::Val | LocalKind::StackMut => format!("as_i64(&{name})?"),
                        LocalKind::HeapBox => format!("as_i64(&*{name}.borrow())?"),
                        LocalKind::FloatVal | LocalKind::FloatMut => {
                            "return Err(Sig::Err(\"expected integer operand\".to_string()))"
                                .to_string()
                        }
                    });
                }
                Token::Op(op) => match op {
                    Opcode::Num => {
                        *pos += consumed;
                        let (nv, c) = decode_num_payload(&self.tokens[*pos..])?;
                        *pos += c;
                        return match nv {
                            NumValue::Int(i) => Ok(format!("{i}_i64")),
                            NumValue::Float(_) => Ok(
                                "return Err(Sig::Err(\"expected integer operand\".to_string()))"
                                    .to_string(),
                            ),
                        };
                    }
                    Opcode::Add => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("({a}).wrapping_add({b})"));
                    }
                    Opcode::Sub => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("({a}).wrapping_sub({b})"));
                    }
                    Opcode::Mul => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("({a}).wrapping_mul({b})"));
                    }
                    Opcode::Idiv => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("rt_idiv_i64({a}, {b})?"));
                    }
                    Opcode::Mod => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("rt_mod_i64({a}, {b})?"));
                    }
                    Opcode::Neg => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        return Ok(format!("({a}).wrapping_neg()"));
                    }
                    Opcode::Band => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("(({a}) & ({b}))"));
                    }
                    Opcode::Bor => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("(({a}) | ({b}))"));
                    }
                    Opcode::Bxor => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("(({a}) ^ ({b}))"));
                    }
                    Opcode::Bnot => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        return Ok(format!("(!({a}))"));
                    }
                    Opcode::Shl => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("({a}).wrapping_shl(({b}) as u32)"));
                    }
                    Opcode::Shr => {
                        *pos += consumed;
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("({a}).wrapping_shr(({b}) as u32)"));
                    }
                    Opcode::Len => {
                        *pos += consumed;
                        if let Some((h, hc)) = self.hoisted_at(*pos, ctx) {
                            *pos += hc;
                            return Ok(format!("{}.len_i64()", h.guard_var));
                        }
                        let mut binds = String::new();
                        let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                        return Ok(wrap_binds(&binds, format!("rt_len_i64({col})?")));
                    }
                    Opcode::GetK => {
                        *pos += consumed;
                        let mut binds = String::new();
                        let obj = self.emit_arg_ref(pos, ctx, &mut binds)?;
                        let kid = match self.next_tok(pos)? {
                            Token::Key(k) => k,
                            other => return Err(format!("expected KeyId in <GET_K>, got {other:?}")),
                        };
                        return Ok(wrap_binds(&binds, format!("rt_get_k_i64({obj}, {kid})?")));
                    }
                    Opcode::GetI => {
                        if let Some((h, hc)) = self.hoisted_at(*pos + consumed, ctx) {
                            *pos += consumed + hc;
                            let idx = self.emit_i64(pos, ctx)?;
                            return Ok(format!("{}.get_i64({idx})?", h.guard_var));
                        }
                        if matches!(self.tokens.get(*pos + consumed), Some(Token::Op(Opcode::GetK)))
                        {
                            let mut probe = *pos + consumed + 1;
                            if skip_node(self.tokens, &mut probe).is_ok()
                                && read_resolved_token(self.tokens, &mut probe).is_ok()
                                && self.infer_prim_ty(probe, ctx) == Some(PrimTy::Int)
                            {
                                *pos += consumed + 1;
                                let mut binds = String::new();
                                let obj = self.emit_arg_ref(pos, ctx, &mut binds)?;
                                let kid = match self.next_tok(pos)? {
                                    Token::Key(k) => k,
                                    other => {
                                        return Err(format!(
                                            "expected KeyId in <GET_K>, got {other:?}"
                                        ));
                                    }
                                };
                                let idx = self.emit_i64(pos, ctx)?;
                                return Ok(wrap_binds(
                                    &binds,
                                    format!("rt_get_k_i_i64({obj}, {kid}, {idx})?"),
                                ));
                            }
                        }
                        let mut probe = *pos + consumed;
                        if skip_node(self.tokens, &mut probe).is_ok()
                            && self.infer_prim_ty(probe, ctx) == Some(PrimTy::Int)
                        {
                            *pos += consumed;
                            let mut binds = String::new();
                            let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                            let idx = self.emit_i64(pos, ctx)?;
                            return Ok(wrap_binds(&binds, format!("rt_get_i_i64({col}, {idx})?")));
                        }
                    }
                    Opcode::Call => {
                        if let Some((Token::Fn(id), c2)) = peek_resolved_token(self.tokens, *pos + consumed)
                            && let Some(&Token::Arity(n)) = self.tokens.get(*pos + consumed + c2)
                        {
                            match (id, n) {
                                (5, 1) => {
                                    *pos += consumed + c2 + 1;
                                    let a = self.emit_i64(pos, ctx)?;
                                    return Ok(format!("({a}).wrapping_abs()"));
                                }
                                (6, 2) => {
                                    *pos += consumed + c2 + 1;
                                    let a = self.emit_i64(pos, ctx)?;
                                    let b = self.emit_i64(pos, ctx)?;
                                    return Ok(format!("({a}).min({b})"));
                                }
                                (7, 2) => {
                                    *pos += consumed + c2 + 1;
                                    let a = self.emit_i64(pos, ctx)?;
                                    let b = self.emit_i64(pos, ctx)?;
                                    return Ok(format!("({a}).max({b})"));
                                }
                                (12, 3) => {
                                    *pos += consumed + c2 + 1;
                                    let x = self.emit_i64(pos, ctx)?;
                                    let lo = self.emit_i64(pos, ctx)?;
                                    let hi = self.emit_i64(pos, ctx)?;
                                    return Ok(format!("rt_clamp_i64({x}, {lo}, {hi})"));
                                }
                                (fid, 2) if self.is_ext_fn_named(fid, "ushr") => {
                                    *pos += consumed + c2 + 1;
                                    let a = self.emit_i64(pos, ctx)?;
                                    let b = self.emit_i64(pos, ctx)?;
                                    return Ok(format!(
                                        "((({a}) as u64).wrapping_shr(({b}) as u32) as i64)"
                                    ));
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        let expr = self.emit_expr(pos, ctx)?;
        Ok(format!("as_i64(&({expr}))?"))
    }

    /// Emit an expression directly as a native Rust `f64`.
    fn emit_f64(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        if self.infer_prim_ty(*pos, ctx) == Some(PrimTy::Int) {
            let i = self.emit_i64(pos, ctx)?;
            return Ok(format!("(({i}) as f64)"));
        }
        if let Some((tok, consumed)) = peek_resolved_token(self.tokens, *pos) {
            match tok {
                Token::Local(d) => {
                    let idx = ctx
                        .locals
                        .len()
                        .checked_sub(1 + d as usize)
                        .ok_or_else(|| format!("local @{d} out of bounds in emit_f64"))?;
                    let (name, kind) = (ctx.locals[idx].0.clone(), ctx.locals[idx].1);
                    if matches!(kind, LocalKind::FloatVal | LocalKind::FloatMut) {
                        *pos += consumed;
                        return Ok(name);
                    }
                }
                Token::Op(Opcode::Num) => {
                    *pos += consumed;
                    let (nv, c) = decode_num_payload(&self.tokens[*pos..])?;
                    *pos += c;
                    return match nv {
                        NumValue::Int(i) => Ok(format!("({i}_i64 as f64)")),
                        NumValue::Float(f) => {
                            if f.is_nan() {
                                Ok("f64::NAN".to_string())
                            } else if f.is_infinite() {
                                Ok(if f.is_sign_positive() {
                                    "f64::INFINITY".to_string()
                                } else {
                                    "f64::NEG_INFINITY".to_string()
                                })
                            } else {
                                Ok(format!("{f:?}_f64"))
                            }
                        }
                    };
                }
                Token::Op(Opcode::Add) => {
                    *pos += consumed;
                    let a = self.emit_f64(pos, ctx)?;
                    let b = self.emit_f64(pos, ctx)?;
                    return Ok(format!("(({a}) + ({b}))"));
                }
                Token::Op(Opcode::Sub) => {
                    *pos += consumed;
                    let a = self.emit_f64(pos, ctx)?;
                    let b = self.emit_f64(pos, ctx)?;
                    return Ok(format!("(({a}) - ({b}))"));
                }
                Token::Op(Opcode::Mul) => {
                    *pos += consumed;
                    let a = self.emit_f64(pos, ctx)?;
                    let b = self.emit_f64(pos, ctx)?;
                    return Ok(format!("(({a}) * ({b}))"));
                }
                Token::Op(Opcode::Div) => {
                    *pos += consumed;
                    let a = self.emit_f64(pos, ctx)?;
                    let b = self.emit_f64(pos, ctx)?;
                    return Ok(format!("rt_div_f64({a}, {b})?"));
                }
                Token::Op(Opcode::Neg) => {
                    *pos += consumed;
                    let a = self.emit_f64(pos, ctx)?;
                    return Ok(format!("(-({a}))"));
                }
                _ => {}
            }
        }
        let expr = self.emit_expr(pos, ctx)?;
        Ok(format!("as_f64(&({expr}))?"))
    }

    /// Emit an expression directly as a native Rust `Option<i64>`.
    fn emit_opt_i64(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        if let Some((oname, oc)) = self.opt_int_local_at(*pos, ctx) {
            *pos += oc;
            return Ok(oname);
        }
        if self.is_hoisted_get_i(*pos, ctx) {
            let (h, hc) = self.hoisted_at(*pos + 1, ctx).unwrap();
            *pos += 1 + hc;
            let idx = self.emit_i64(pos, ctx)?;
            return Ok(format!("{}.get_opt_i64({idx})", h.guard_var));
        }
        let i = self.emit_i64(pos, ctx)?;
        Ok(format!("Some({i})"))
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
            match kind {
                LocalKind::HeapBox => {
                    let _ = write!(s, "let {name} = {name}.clone(); ");
                }
                LocalKind::IntVal | LocalKind::IntMut => {
                    let _ = write!(s, "let {name}: Val = Val::Int({name}); ");
                }
                LocalKind::OptIntVal | LocalKind::OptIntMut => {
                    let _ = write!(s, "let {name}: Val = rt_opt_i64_to_val({name}); ");
                }
                LocalKind::FloatVal | LocalKind::FloatMut => {
                    let _ = write!(s, "let {name}: Val = Val::Float({name}); ");
                }
                _ => {
                    let _ = write!(s, "let {name}: Val = {name}.clone(); ");
                }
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
        if let Some((tok, consumed)) = peek_resolved_token(self.tokens, *pos) {
            match tok {
                Token::Param(i) => {
                    *pos += consumed;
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
                    let (name, kind) = (ctx.locals[idx].0.clone(), ctx.locals[idx].1);
                    match kind {
                        LocalKind::Ref => {
                            *pos += consumed;
                            return Ok(name);
                        }
                        LocalKind::Val | LocalKind::StackMut => {
                            *pos += consumed;
                            return Ok(format!("&{name}"));
                        }
                        LocalKind::IntVal | LocalKind::IntMut => {
                            *pos += consumed;
                            let v = self.fresh("r");
                            let _ = write!(binds, "let {v} = Val::Int({name}); ");
                            return Ok(format!("&{v}"));
                        }
                        LocalKind::OptIntVal | LocalKind::OptIntMut => {
                            *pos += consumed;
                            let v = self.fresh("r");
                            let _ = write!(binds, "let {v} = rt_opt_i64_to_val({name}); ");
                            return Ok(format!("&{v}"));
                        }
                        LocalKind::FloatVal | LocalKind::FloatMut => {
                            *pos += consumed;
                            let v = self.fresh("r");
                            let _ = write!(binds, "let {v} = Val::Float({name}); ");
                            return Ok(format!("&{v}"));
                        }
                        LocalKind::HeapBox => {}
                    }
                }
                Token::SmallInt(n) => {
                    *pos += consumed;
                    return Ok(format!("&Val::Int({n})"));
                }
                Token::Op(Opcode::None) => {
                    *pos += consumed;
                    return Ok("&Val::None".to_string());
                }
                Token::Op(Opcode::True) => {
                    *pos += consumed;
                    return Ok("&Val::Bool(true)".to_string());
                }
                Token::Op(Opcode::False) => {
                    *pos += consumed;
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
        if let Some((hi, consumed)) = self.hoisted_int_at(*pos, ctx) {
            *pos += consumed;
            return Ok(format!("({hi} != 0)"));
        }
        if let Some((Token::Local(d), consumed)) = peek_resolved_token(self.tokens, *pos) {
            let idx = ctx
                .locals
                .len()
                .checked_sub(1 + d as usize)
                .ok_or_else(|| format!("local @{d} out of bounds in emit_bool"))?;
            let (name, kind) = (ctx.locals[idx].0.clone(), ctx.locals[idx].1);
            match kind {
                LocalKind::IntVal | LocalKind::IntMut => {
                    *pos += consumed;
                    return Ok(format!("({name} != 0)"));
                }
                LocalKind::OptIntVal | LocalKind::OptIntMut => {
                    *pos += consumed;
                    return Ok(format!("matches!({name}, Some(v) if v != 0)"));
                }
                LocalKind::FloatVal | LocalKind::FloatMut => {
                    *pos += consumed;
                    return Ok(format!("({name} != 0.0 && !{name}.is_nan())"));
                }
                _ => {}
            }
        }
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
                    return self.emit_cmp_bool("<", "is_lt", pos, ctx);
                }
                Opcode::Lte => {
                    *pos += 1;
                    return self.emit_cmp_bool("<=", "is_le", pos, ctx);
                }
                Opcode::Gt => {
                    *pos += 1;
                    return self.emit_cmp_bool(">", "is_gt", pos, ctx);
                }
                Opcode::Gte => {
                    *pos += 1;
                    return self.emit_cmp_bool(">=", "is_ge", pos, ctx);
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

    fn emit_cmp_bool(
        &mut self,
        int_op: &str,
        method: &str,
        pos: &mut usize,
        ctx: &mut FnCtx,
    ) -> Result<String, String> {
        let a_pos = *pos;
        let mut b_pos = a_pos;
        skip_node(self.tokens, &mut b_pos)?;
        if self.is_int_or_opt_int(a_pos, ctx) && self.is_int_or_opt_int(b_pos, ctx) {
            let a = self.emit_i64(pos, ctx)?;
            let b = self.emit_i64(pos, ctx)?;
            return Ok(format!("(({a}) {int_op} ({b}))"));
        }
        let mut binds = String::new();
        let a = self.emit_arg_ref(pos, ctx, &mut binds)?;
        let b = self.emit_arg_ref(pos, ctx, &mut binds)?;
        Ok(wrap_binds(&binds, format!("compare_vals({a}, {b})?.{method}()")))
    }

    fn opt_int_local_at(&self, pos: usize, ctx: &FnCtx) -> Option<(String, usize)> {
        let (Token::Local(d), consumed) = peek_resolved_token(self.tokens, pos)? else {
            return None;
        };
        let idx = ctx.locals.len().checked_sub(1 + d as usize)?;
        if matches!(ctx.locals[idx].1, LocalKind::OptIntVal | LocalKind::OptIntMut) {
            Some((ctx.locals[idx].0.clone(), consumed))
        } else {
            None
        }
    }

    fn emit_eq_bool(&mut self, negate: bool, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        let eq_op = if negate { "!=" } else { "==" };
        let a_pos = *pos;
        let mut b_pos = a_pos;
        skip_node(self.tokens, &mut b_pos)?;

        // Fast native `i64 == i64`
        if self.infer_prim_ty(a_pos, ctx) == Some(PrimTy::Int)
            && self.infer_prim_ty(b_pos, ctx) == Some(PrimTy::Int)
        {
            let a = self.emit_i64(pos, ctx)?;
            let b = self.emit_i64(pos, ctx)?;
            return Ok(format!("(({a}) {eq_op} ({b}))"));
        }
        // Fast `OptIntVal == i64` or `OptIntVal == none`
        if let Some((oname, oc)) = self.opt_int_local_at(a_pos, ctx) {
            if matches!(self.tokens.get(b_pos), Some(Token::Op(Opcode::None))) {
                *pos = b_pos + 1;
                return Ok(if negate {
                    format!("{oname}.is_some()")
                } else {
                    format!("{oname}.is_none()")
                });
            }
            if self.infer_prim_ty(b_pos, ctx) == Some(PrimTy::Int) {
                *pos = a_pos + oc;
                let b = self.emit_i64(pos, ctx)?;
                return Ok(format!("({oname} {eq_op} Some({b}))"));
            }
        }
        if let Some((oname, oc)) = self.opt_int_local_at(b_pos, ctx) {
            if matches!(self.tokens.get(a_pos), Some(Token::Op(Opcode::None))) {
                *pos = b_pos + oc;
                return Ok(if negate {
                    format!("{oname}.is_some()")
                } else {
                    format!("{oname}.is_none()")
                });
            }
            if self.infer_prim_ty(a_pos, ctx) == Some(PrimTy::Int) {
                let a = self.emit_i64(pos, ctx)?;
                *pos = b_pos + oc;
                return Ok(format!("(Some({a}) {eq_op} {oname})"));
            }
        }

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
    /// Eliminates dead clones on `x = v`, `x += n`, `obj.k = v`, `obj.k += n`, `col[i] = v`, and `if cond { ... }`.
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
                    LocalKind::IntMut => {
                        if let Some(&Token::Op(op @ (Opcode::Add | Opcode::Sub | Opcode::Mul))) =
                            self.tokens.get(*pos)
                            && let Some((Token::Local(d2), c2)) =
                                peek_resolved_token(self.tokens, *pos + 1)
                            && d2 == d
                        {
                            *pos += 1 + c2;
                            let rhs = self.emit_i64(pos, ctx)?;
                            let method = match op {
                                Opcode::Add => "wrapping_add",
                                Opcode::Sub => "wrapping_sub",
                                Opcode::Mul => "wrapping_mul",
                                _ => unreachable!(),
                            };
                            return Ok(format!("{name} = {name}.{method}({rhs});"));
                        }
                        let val = self.emit_i64(pos, ctx)?;
                        Ok(format!("{name} = {val};"))
                    }
                    LocalKind::OptIntMut => {
                        let val = self.emit_opt_i64(pos, ctx)?;
                        Ok(format!("{name} = {val};"))
                    }
                    LocalKind::FloatMut => {
                        let val = self.emit_f64(pos, ctx)?;
                        Ok(format!("{name} = {val};"))
                    }
                    LocalKind::StackMut => {
                        if matches!(self.tokens.get(*pos), Some(Token::Op(Opcode::Add)))
                            && let Some((Token::Local(d2), c2)) =
                                peek_resolved_token(self.tokens, *pos + 1)
                            && d2 == d
                        {
                            *pos += 1 + c2;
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
                    LocalKind::Val
                    | LocalKind::Ref
                    | LocalKind::IntVal
                    | LocalKind::OptIntVal
                    | LocalKind::FloatVal => {
                        Err(format!("cannot <SET> immutable <LET> local @{d}"))
                    }
                }
            }
            Some(&Token::Op(Opcode::SetK)) => {
                // Peephole: `obj.k += rhs` or `obj.k -= rhs` where `obj` is a simple Param/Local token
                let obj_tok = self.tokens.get(*pos + 1).copied();
                let key_tok = self.tokens.get(*pos + 2).copied();
                if let (Some(ot @ (Token::Param(_) | Token::Local(_))), Some(Token::Key(kid))) =
                    (obj_tok, key_tok)
                    && let Some(&Token::Op(op @ (Opcode::Add | Opcode::Sub))) =
                        self.tokens.get(*pos + 3)
                    && matches!(self.tokens.get(*pos + 4), Some(Token::Op(Opcode::GetK)))
                    && self.tokens.get(*pos + 5) == Some(&ot)
                    && self.tokens.get(*pos + 6) == Some(&Token::Key(kid))
                {
                    *pos += 1; // skip SetK
                    let mut binds = String::new();
                    let obj_ref = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    *pos += 5; // skip Key(kid), Add/Sub, GetK, ot, Key(kid)
                    let rhs = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    let helper = if op == Opcode::Add {
                        "rt_add_assign_k"
                    } else {
                        "rt_sub_assign_k"
                    };
                    return Ok(format!("{{ {binds}{helper}({obj_ref}, {kid}, {rhs})?; }}"));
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
            Some(&Token::Op(Opcode::SetI)) => {
                *pos += 1;
                if let Some((h, hc)) = self.hoisted_at(*pos, ctx)
                    && h.mutable
                {
                    *pos += hc;
                    let idx = self.emit_i64(pos, ctx)?;
                    let val = self.emit_i64(pos, ctx)?;
                    let vi = self.fresh("hi");
                    let vv = self.fresh("hv");
                    return Ok(format!(
                        "{{ let {vi}: i64 = {idx}; let {vv}: i64 = {val}; {}.set_i64({vi}, {vv})?; }}",
                        h.guard_var
                    ));
                }
                let mut probe = *pos;
                if skip_node(self.tokens, &mut probe).is_ok() {
                    let idx_pos = probe;
                    if skip_node(self.tokens, &mut probe).is_ok() {
                        let val_pos = probe;
                        if self.infer_prim_ty(idx_pos, ctx) == Some(PrimTy::Int)
                            && self.infer_prim_ty(val_pos, ctx) == Some(PrimTy::Int)
                        {
                            let mut binds = String::new();
                            let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                            let idx = self.emit_i64(pos, ctx)?;
                            let val = self.emit_i64(pos, ctx)?;
                            let vi = self.fresh("i");
                            let vv = self.fresh("v");
                            return Ok(format!(
                                "{{ {binds}let {vi}: i64 = {idx}; let {vv}: i64 = {val}; rt_set_i_i64({col}, {vi}, {vv})?; }}"
                            ));
                        }
                    }
                }
                let mut binds = String::new();
                let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                let idx = self.emit_expr(pos, ctx)?;
                let vi = self.fresh("i");
                let _ = write!(binds, "let {vi} = {idx}; ");
                let val = self.emit_expr(pos, ctx)?;
                let vv = self.fresh("v");
                let _ = write!(binds, "let {vv} = {val}; ");
                Ok(format!("{{ {binds}rt_set_i_stmt(rt, {col}, {vi}, {vv})?; }}"))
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
            Some(&Token::Op(Opcode::Let | Opcode::Box | Opcode::Seq)) => {
                self.emit_stmt_chain(pos, ctx)
            }
            _ => {
                let expr = self.emit_expr(pos, ctx)?;
                Ok(format!("let _ = {expr};"))
            }
        }
    }

    fn emit_expr(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        if let Some((hi, consumed)) = self.hoisted_int_at(*pos, ctx) {
            *pos += consumed;
            return Ok(format!("Val::Int({hi})"));
        }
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
                match kind {
                    LocalKind::HeapBox => Ok(format!("{name}.borrow().clone()")),
                    LocalKind::IntVal | LocalKind::IntMut => Ok(format!("Val::Int({name})")),
                    LocalKind::OptIntVal | LocalKind::OptIntMut => {
                        Ok(format!("rt_opt_i64_to_val({name})"))
                    }
                    LocalKind::FloatVal | LocalKind::FloatMut => Ok(format!("Val::Float({name})")),
                    _ => Ok(format!("{name}.clone()")),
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
            Opcode::Let | Opcode::Box => self.emit_op_chain(op, pos, ctx),
            Opcode::Set => {
                let d = match self.next_tok(pos)? {
                    Token::Local(d) => d as usize,
                    other => return Err(format!("expected @d after <SET>, got {other:?}")),
                };
                let idx = ctx
                    .locals
                    .len()
                    .checked_sub(1 + d)
                    .ok_or_else(|| format!("local @{d} out of bounds in <SET>"))?;
                let (name, kind) = (ctx.locals[idx].0.clone(), ctx.locals[idx].1);
                match kind {
                    LocalKind::IntMut => {
                        let val = self.emit_i64(pos, ctx)?;
                        Ok(format!("{{ let __v: i64 = {val}; {name} = __v; Val::Int(__v) }}"))
                    }
                    LocalKind::OptIntMut => {
                        let val = self.emit_opt_i64(pos, ctx)?;
                        Ok(format!(
                            "{{ let __v: Option<i64> = {val}; {name} = __v; rt_opt_i64_to_val(__v) }}"
                        ))
                    }
                    LocalKind::FloatMut => {
                        let val = self.emit_f64(pos, ctx)?;
                        Ok(format!("{{ let __v: f64 = {val}; {name} = __v; Val::Float(__v) }}"))
                    }
                    LocalKind::StackMut => {
                        let val = self.emit_expr(pos, ctx)?;
                        Ok(format!("{{ let __v: Val = {val}; {name} = __v.clone(); __v }}"))
                    }
                    LocalKind::HeapBox => {
                        let val = self.emit_expr(pos, ctx)?;
                        Ok(format!(
                            "{{ let __v: Val = {val}; *{name}.borrow_mut() = __v.clone(); __v }}"
                        ))
                    }
                    LocalKind::Val
                    | LocalKind::Ref
                    | LocalKind::IntVal
                    | LocalKind::OptIntVal
                    | LocalKind::FloatVal => {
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
                if let Some((h, hc)) = self.hoisted_at(*pos, ctx)
                    && h.mutable
                {
                    *pos += hc;
                    let idx = self.emit_i64(pos, ctx)?;
                    let val = self.emit_i64(pos, ctx)?;
                    let vi = self.fresh("hi");
                    let vv = self.fresh("hv");
                    return Ok(format!(
                        "{{ let {vi}: i64 = {idx}; let {vv}: i64 = {val}; {}.set_i64({vi}, {vv})?; Val::Int({vv}) }}",
                        h.guard_var
                    ));
                }
                let mut probe = *pos;
                if skip_node(self.tokens, &mut probe).is_ok() {
                    let idx_pos = probe;
                    if skip_node(self.tokens, &mut probe).is_ok() {
                        let val_pos = probe;
                        if self.infer_prim_ty(idx_pos, ctx) == Some(PrimTy::Int)
                            && self.infer_prim_ty(val_pos, ctx) == Some(PrimTy::Int)
                        {
                            let mut binds = String::new();
                            let col = self.emit_arg_ref(pos, ctx, &mut binds)?;
                            let idx = self.emit_i64(pos, ctx)?;
                            let val = self.emit_i64(pos, ctx)?;
                            let vi = self.fresh("i");
                            let vv = self.fresh("v");
                            return Ok(format!(
                                "{{ {binds}let {vi}: i64 = {idx}; let {vv}: i64 = {val}; rt_set_i_i64({col}, {vi}, {vv})?; Val::Int({vv}) }}"
                            ));
                        }
                    }
                }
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
            Opcode::Seq => self.emit_op_chain(op, pos, ctx),
            Opcode::Fn => self.emit_op_fn(pos, ctx),
            Opcode::Call => self.emit_op_call(pos, ctx),

            // Control Flow & Errors
            Opcode::If => {
                let cond = self.emit_bool(pos, ctx)?;
                let then_e = self.emit_expr(pos, ctx)?;
                let else_e = self.emit_expr(pos, ctx)?;
                Ok(format!("if {cond} {{ {then_e} }} else {{ {else_e} }}"))
            }
            Opcode::Match => self.emit_op_match(pos, ctx),
            Opcode::For => self.emit_op_for(pos, ctx),
            Opcode::While => self.emit_op_while(pos, ctx),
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
            Opcode::Defer => self.emit_op_defer(pos, ctx),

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

            // Arithmetic (unboxed fast paths when operand types are statically known)
            Opcode::Add => {
                let mut p = *pos;
                let a_pos = p;
                if skip_node(self.tokens, &mut p).is_ok() {
                    let b_pos = p;
                    if self.is_int_or_opt_int(a_pos, ctx) && self.is_int_or_opt_int(b_pos, ctx) {
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("Val::Int(({a}).wrapping_add({b}))"));
                    }
                    let ta = self.infer_prim_ty(a_pos, ctx);
                    let tb = self.infer_prim_ty(b_pos, ctx);
                    if matches!(
                        (ta, tb),
                        (Some(PrimTy::Float), Some(PrimTy::Float | PrimTy::Int))
                            | (Some(PrimTy::Int), Some(PrimTy::Float))
                    ) {
                        let a = self.emit_f64(pos, ctx)?;
                        let b = self.emit_f64(pos, ctx)?;
                        return Ok(format!("Val::Float(({a}) + ({b}))"));
                    }
                }
                self.emit_bin_res("rt_add", pos, ctx)
            }
            Opcode::Sub => {
                let mut p = *pos;
                let a_pos = p;
                if skip_node(self.tokens, &mut p).is_ok() {
                    let b_pos = p;
                    if self.is_int_or_opt_int(a_pos, ctx) && self.is_int_or_opt_int(b_pos, ctx) {
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("Val::Int(({a}).wrapping_sub({b}))"));
                    }
                    let ta = self.infer_prim_ty(a_pos, ctx);
                    let tb = self.infer_prim_ty(b_pos, ctx);
                    if matches!(
                        (ta, tb),
                        (Some(PrimTy::Float), Some(PrimTy::Float | PrimTy::Int))
                            | (Some(PrimTy::Int), Some(PrimTy::Float))
                    ) {
                        let a = self.emit_f64(pos, ctx)?;
                        let b = self.emit_f64(pos, ctx)?;
                        return Ok(format!("Val::Float(({a}) - ({b}))"));
                    }
                }
                self.emit_bin_res("rt_sub", pos, ctx)
            }
            Opcode::Mul => {
                let mut p = *pos;
                let a_pos = p;
                if skip_node(self.tokens, &mut p).is_ok() {
                    let b_pos = p;
                    if self.is_int_or_opt_int(a_pos, ctx) && self.is_int_or_opt_int(b_pos, ctx) {
                        let a = self.emit_i64(pos, ctx)?;
                        let b = self.emit_i64(pos, ctx)?;
                        return Ok(format!("Val::Int(({a}).wrapping_mul({b}))"));
                    }
                    let ta = self.infer_prim_ty(a_pos, ctx);
                    let tb = self.infer_prim_ty(b_pos, ctx);
                    if matches!(
                        (ta, tb),
                        (Some(PrimTy::Float), Some(PrimTy::Float | PrimTy::Int))
                            | (Some(PrimTy::Int), Some(PrimTy::Float))
                    ) {
                        let a = self.emit_f64(pos, ctx)?;
                        let b = self.emit_f64(pos, ctx)?;
                        return Ok(format!("Val::Float(({a}) * ({b}))"));
                    }
                }
                self.emit_bin_res("rt_mul", pos, ctx)
            }
            Opcode::Div => {
                let mut p = *pos;
                let ta = self.infer_prim_ty(p, ctx);
                let tb = if skip_node(self.tokens, &mut p).is_ok() {
                    self.infer_prim_ty(p, ctx)
                } else {
                    None
                };
                if ta.is_some() && tb.is_some() {
                    let a = self.emit_f64(pos, ctx)?;
                    let b = self.emit_f64(pos, ctx)?;
                    Ok(format!("Val::Float(rt_div_f64({a}, {b})?)"))
                } else {
                    self.emit_bin_res("rt_div", pos, ctx)
                }
            }
            Opcode::Idiv => {
                let a = self.emit_i64(pos, ctx)?;
                let b = self.emit_i64(pos, ctx)?;
                Ok(format!("Val::Int(rt_idiv_i64({a}, {b})?)"))
            }
            Opcode::Mod => {
                let mut p = *pos;
                let a_pos = p;
                if skip_node(self.tokens, &mut p).is_ok()
                    && self.is_int_or_opt_int(a_pos, ctx)
                    && self.is_int_or_opt_int(p, ctx)
                {
                    let a = self.emit_i64(pos, ctx)?;
                    let b = self.emit_i64(pos, ctx)?;
                    Ok(format!("Val::Int(rt_mod_i64({a}, {b})?)"))
                } else {
                    self.emit_bin_res("rt_mod", pos, ctx)
                }
            }
            Opcode::Pow => self.emit_bin_res("rt_pow", pos, ctx),
            Opcode::Neg => {
                if self.is_int_or_opt_int(*pos, ctx) {
                    let a = self.emit_i64(pos, ctx)?;
                    Ok(format!("Val::Int(({a}).wrapping_neg())"))
                } else if self.infer_prim_ty(*pos, ctx) == Some(PrimTy::Float) {
                    let a = self.emit_f64(pos, ctx)?;
                    Ok(format!("Val::Float(-({a}))"))
                } else {
                    let mut binds = String::new();
                    let a = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    Ok(wrap_binds(&binds, format!("rt_neg({a})?")))
                }
            }

            // Comparisons
            Opcode::Eq => Ok(format!("Val::Bool({})", self.emit_eq_bool(false, pos, ctx)?)),
            Opcode::Neq => Ok(format!("Val::Bool({})", self.emit_eq_bool(true, pos, ctx)?)),
            Opcode::Lt => Ok(format!(
                "Val::Bool({})",
                self.emit_cmp_bool("<", "is_lt", pos, ctx)?
            )),
            Opcode::Lte => Ok(format!(
                "Val::Bool({})",
                self.emit_cmp_bool("<=", "is_le", pos, ctx)?
            )),
            Opcode::Gt => Ok(format!(
                "Val::Bool({})",
                self.emit_cmp_bool(">", "is_gt", pos, ctx)?
            )),
            Opcode::Gte => Ok(format!(
                "Val::Bool({})",
                self.emit_cmp_bool(">=", "is_ge", pos, ctx)?
            )),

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
            Opcode::Band => {
                let a = self.emit_i64(pos, ctx)?;
                let b = self.emit_i64(pos, ctx)?;
                Ok(format!("Val::Int(({a}) & ({b}))"))
            }
            Opcode::Bor => {
                let a = self.emit_i64(pos, ctx)?;
                let b = self.emit_i64(pos, ctx)?;
                Ok(format!("Val::Int(({a}) | ({b}))"))
            }
            Opcode::Bxor => {
                let a = self.emit_i64(pos, ctx)?;
                let b = self.emit_i64(pos, ctx)?;
                Ok(format!("Val::Int(({a}) ^ ({b}))"))
            }
            Opcode::Bnot => {
                let a = self.emit_i64(pos, ctx)?;
                Ok(format!("Val::Int(!({a}))"))
            }
            Opcode::Shl => {
                let a = self.emit_i64(pos, ctx)?;
                let b = self.emit_i64(pos, ctx)?;
                Ok(format!("Val::Int(({a}).wrapping_shl(({b}) as u32))"))
            }
            Opcode::Shr => {
                let a = self.emit_i64(pos, ctx)?;
                let b = self.emit_i64(pos, ctx)?;
                Ok(format!("Val::Int(({a}).wrapping_shr(({b}) as u32))"))
            }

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
                if let Some((h, hc)) = self.hoisted_at(*pos, ctx) {
                    *pos += hc;
                    let idx = self.emit_i64(pos, ctx)?;
                    return Ok(format!("{}.get_val({idx})", h.guard_var));
                }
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
                if let Some((h, hc)) = self.hoisted_at(*pos, ctx) {
                    *pos += hc;
                    return Ok(format!("Val::Int({}.len_i64())", h.guard_var));
                }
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

    #[inline(never)]
    fn emit_binding(
        &mut self,
        is_box: bool,
        pos: &mut usize,
        ctx: &mut FnCtx,
    ) -> Result<String, String> {
        if !is_box {
            let pty = self.infer_prim_ty(*pos, ctx);
            if pty == Some(PrimTy::Int) {
                let val = self.emit_i64(pos, ctx)?;
                let name = self.fresh("li");
                ctx.locals.push((name.clone(), LocalKind::IntVal));
                return Ok(format!("let {name}: i64 = {val};"));
            }
            if pty == Some(PrimTy::Float) {
                let val = self.emit_f64(pos, ctx)?;
                let name = self.fresh("lf");
                ctx.locals.push((name.clone(), LocalKind::FloatVal));
                return Ok(format!("let {name}: f64 = {val};"));
            }
            if self.is_hoisted_get_i(*pos, ctx) {
                let (h, hc) = self.hoisted_at(*pos + 1, ctx).unwrap();
                *pos += 1 + hc;
                let idx = self.emit_i64(pos, ctx)?;
                let name = self.fresh("lo");
                ctx.locals.push((name.clone(), LocalKind::OptIntVal));
                return Ok(format!(
                    "let {name}: Option<i64> = {}.get_opt_i64({idx});",
                    h.guard_var
                ));
            }
            let val = self.emit_expr(pos, ctx)?;
            let name = self.fresh("l");
            ctx.locals.push((name.clone(), LocalKind::Val));
            return Ok(format!("let {name}: Val = {val};"));
        }

        let init_pos = *pos;
        let init_ty = self.infer_prim_ty(init_pos, ctx);
        let mut body_start = init_pos;
        skip_node(self.tokens, &mut body_start)?;
        let captured = is_local_captured(self.tokens, body_start)?;
        if !captured {
            if init_ty == Some(PrimTy::Int)
                && self.box_is_always_prim(body_start, PrimTy::Int, ctx)
            {
                let val = self.emit_i64(pos, ctx)?;
                let name = self.fresh("bi");
                ctx.locals.push((name.clone(), LocalKind::IntMut));
                return Ok(format!("let mut {name}: i64 = {val};"));
            }
            if init_ty == Some(PrimTy::Float)
                && self.box_is_always_prim(body_start, PrimTy::Float, ctx)
            {
                let val = self.emit_f64(pos, ctx)?;
                let name = self.fresh("bf");
                ctx.locals.push((name.clone(), LocalKind::FloatMut));
                return Ok(format!("let mut {name}: f64 = {val};"));
            }
            if self.is_int_or_opt_int(init_pos, ctx)
                && self.box_is_always(body_start, BoxTarget::OptInt, ctx)
            {
                let val = self.emit_opt_i64(pos, ctx)?;
                let name = self.fresh("bo");
                ctx.locals.push((name.clone(), LocalKind::OptIntMut));
                return Ok(format!("let mut {name}: Option<i64> = {val};"));
            }
        }
        let val = self.emit_expr(pos, ctx)?;
        let name = self.fresh("b");
        let kind = if captured {
            LocalKind::HeapBox
        } else {
            LocalKind::StackMut
        };
        ctx.locals.push((name.clone(), kind));
        if captured {
            Ok(format!(
                "let {name}: Rc<RefCell<Val>> = Rc::new(RefCell::new({val}));"
            ))
        } else {
            Ok(format!("let mut {name}: Val = {val};"))
        }
    }

    #[inline(never)]
    fn emit_stmt_chain(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        let mut body = String::new();
        let mut pushed = 0usize;
        loop {
            match self.tokens.get(*pos) {
                Some(&Token::Op(Opcode::Let)) => {
                    *pos += 1;
                    let bind = self.emit_binding(false, pos, ctx)?;
                    body.push_str(&bind);
                    body.push(' ');
                    pushed += 1;
                }
                Some(&Token::Op(Opcode::Box)) => {
                    *pos += 1;
                    let bind = self.emit_binding(true, pos, ctx)?;
                    body.push_str(&bind);
                    body.push(' ');
                    pushed += 1;
                }
                Some(&Token::Op(Opcode::Seq)) => {
                    *pos += 1;
                    let n = self.expect_arity(pos)?;
                    if n == 0 {
                        break;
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
                        let mut db = String::new();
                        for _ in 0..n {
                            let s = self.emit_stmt(pos, ctx)?;
                            if !s.is_empty() {
                                db.push_str(&s);
                                db.push(' ');
                            }
                        }
                        ctx.in_try_depth -= 1;
                        let _ = write!(
                            body,
                            "{{ let __db = rt.defers.len(); let __r: Res = (|| -> Res {{ {db} Ok(Val::None) }})(); rt.run_defers(__db); let _ = __r?; }} "
                        );
                        break;
                    }
                    for _ in 0..n - 1 {
                        let s = self.emit_stmt(pos, ctx)?;
                        if !s.is_empty() {
                            body.push_str(&s);
                            body.push(' ');
                        }
                    }
                }
                _ => {
                    let s = self.emit_stmt(pos, ctx)?;
                    if !s.is_empty() {
                        body.push_str(&s);
                        body.push(' ');
                    }
                    break;
                }
            }
        }
        ctx.locals.truncate(ctx.locals.len() - pushed);
        if body.is_empty() {
            Ok(String::new())
        } else {
            Ok(format!("{{ {body}}}"))
        }
    }

    #[inline(never)]
    fn emit_op_chain(
        &mut self,
        first_op: Opcode,
        pos: &mut usize,
        ctx: &mut FnCtx,
    ) -> Result<String, String> {
        let mut body = String::new();
        let mut pushed = 0usize;
        let mut cur_op = Some(first_op);
        loop {
            match cur_op {
                Some(Opcode::Let) => {
                    let bind = self.emit_binding(false, pos, ctx)?;
                    body.push_str(&bind);
                    body.push(' ');
                    pushed += 1;
                }
                Some(Opcode::Box) => {
                    let bind = self.emit_binding(true, pos, ctx)?;
                    body.push_str(&bind);
                    body.push(' ');
                    pushed += 1;
                }
                Some(Opcode::Seq) => {
                    let n = self.expect_arity(pos)?;
                    if n == 0 {
                        body.push_str("Val::None");
                        break;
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
                        let mut db = String::new();
                        for i in 0..n {
                            if i + 1 < n {
                                let st = self.emit_stmt(pos, ctx)?;
                                if !st.is_empty() {
                                    db.push_str(&st);
                                    db.push(' ');
                                }
                            } else {
                                let tail = self.emit_expr(pos, ctx)?;
                                db.push_str(&tail);
                            }
                        }
                        ctx.in_try_depth -= 1;
                        let _ = write!(
                            body,
                            "{{ let __db = rt.defers.len(); let __r: Res = (|| -> Res {{ Ok({{ {db} }}) }})(); rt.run_defers(__db); __r? }}"
                        );
                        break;
                    }
                    for _ in 0..n - 1 {
                        let st = self.emit_stmt(pos, ctx)?;
                        if !st.is_empty() {
                            body.push_str(&st);
                            body.push(' ');
                        }
                    }
                }
                _ => {
                    let tail = self.emit_expr(pos, ctx)?;
                    body.push_str(&tail);
                    break;
                }
            }
            if let Some(&Token::Op(next @ (Opcode::Let | Opcode::Box | Opcode::Seq))) =
                self.tokens.get(*pos)
            {
                *pos += 1;
                cur_op = Some(next);
            } else {
                cur_op = None;
            }
        }
        ctx.locals.truncate(ctx.locals.len() - pushed);
        Ok(format!("{{ {body} }}"))
    }

    #[inline(never)]
    fn emit_op_fn(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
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
        let saved_hoisted = std::mem::take(&mut ctx.hoisted);
        let saved_hoisted_ints = std::mem::take(&mut ctx.hoisted_ints);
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
        ctx.hoisted = saved_hoisted;
        ctx.hoisted_ints = saved_hoisted_ints;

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

        let captures_box = free_locals
            .iter()
            .any(|&idx| ctx.locals[idx].1 == LocalKind::HeapBox);

        let par_call_code = if arity <= 2 && !captures_box {
            let clones_pcall = self.emit_free_clones(ctx, &free_params, &free_locals);
            let mut snap_http = String::new();
            let mut restore_http = String::new();
            for &pi in &free_params {
                let _ = write!(
                    snap_http,
                    "let __sp{pi} = to_send_val_for_http(__rt, &p{pi}, __strict)?; "
                );
                let _ = write!(
                    restore_http,
                    "let p{pi}: Val = from_send_val(__w_rt, __sp{pi}.clone()); "
                );
            }
            for &idx in &free_locals {
                let name = &ctx.locals[idx].0;
                let _ = write!(
                    snap_http,
                    "let __sl{idx} = to_send_val_for_http(__rt, &{name}, __strict)?; "
                );
                let _ = write!(
                    restore_http,
                    "let {name}: Val = from_send_val(__w_rt, __sl{idx}.clone()); "
                );
            }
            format!(
                "{{ {clones_pcall} Some(Box::new(move |__rt: &Rt, __strict: bool| -> Option<ParallelWorkerInit> {{ {snap_http} Some(Box::new(move |__w_rt: &mut Rt| -> Val {{ {restore_http} Val::Closure(Rc::new(AotClosure {{ call: Box::new(move |rt: &mut Rt, __args: &[Val]| -> Res {{ if __args.len() != {arity} {{ return Err(Sig::Err(format!(\"closure expects {arity} args, got {{}}\", __args.len()))); }} {arg_binds} rt.with_call_depth(|rt| {{ {inner} }}) }}), parallel: None, parallel_call: None }})) }})) }})) }}"
            )
        } else {
            "None".to_string()
        };

        if arity == 0 && !captures_box {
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
                "{{ let __call: Box<dyn Fn(&mut Rt, &[Val]) -> Res> = {{ {clones_call} Box::new(move |rt: &mut Rt, __args: &[Val]| -> Res {{ if !__args.is_empty() {{ return Err(Sig::Err(format!(\"closure expects 0 args, got {{}}\", __args.len()))); }} rt.with_call_depth(|rt| {{ {inner} }}) }}) }}; let __par: Option<ParallelFactory> = {{ {clones_par} Some(Box::new(move |__rt: &Rt| -> Option<ParallelTask> {{ {snap_stmts} Some(Box::new(move |rt: &mut Rt| -> Res {{ {restore_stmts} rt.with_call_depth(|rt| {{ {inner} }}) }})) }})) }}; let __pcall: Option<ParallelCallFactory> = {par_call_code}; Val::Closure(Rc::new(AotClosure {{ call: __call, parallel: __par, parallel_call: __pcall }})) }}"
            ));
        }

        Ok(format!(
            "{{ let __call: Box<dyn Fn(&mut Rt, &[Val]) -> Res> = {{ {clones_call} Box::new(move |rt: &mut Rt, __args: &[Val]| -> Res {{ if __args.len() != {arity} {{ return Err(Sig::Err(format!(\"closure expects {arity} args, got {{}}\", __args.len()))); }} {arg_binds} rt.with_call_depth(|rt| {{ {inner} }}) }}) }}; let __pcall: Option<ParallelCallFactory> = {par_call_code}; Val::Closure(Rc::new(AotClosure {{ call: __call, parallel: None, parallel_call: __pcall }})) }}"
        ))
    }

    #[inline(never)]
    fn emit_op_call(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        // Fast static call when target is a known FnId (direct or <EXT>)
        if let Some((Token::Fn(id), consumed)) = peek_resolved_token(self.tokens, *pos) {
            *pos += consumed;
            let n = self.expect_arity(pos)?;
            // Fast inline intrinsic `#2` (`str(x)`): move owned exprs without cloning Rc<str>
            if id == 2 && n == 1 {
                if matches!(
                    peek_resolved_token(self.tokens, *pos),
                    Some((Token::Param(_) | Token::Local(_), _))
                ) {
                    let mut binds = String::new();
                    let a = self.emit_arg_ref(pos, ctx, &mut binds)?;
                    return Ok(wrap_binds(&binds, format!("rt_to_str(rt, {a})")));
                }
                let expr = self.emit_expr(pos, ctx)?;
                let v = self.fresh("s");
                return Ok(format!("{{ let {v} = {expr}; rt_to_str_owned(rt, {v}) }}"));
            }
            // Fast inline integer intrinsics: abs, min, max, clamp, ushr
            if id == 5 && n == 1 && self.is_int_or_opt_int(*pos, ctx) {
                let a = self.emit_i64(pos, ctx)?;
                return Ok(format!("Val::Int(({a}).wrapping_abs())"));
            }
            if (id == 6 || id == 7) && n == 2 {
                let mut p = *pos;
                if self.is_int_or_opt_int(p, ctx)
                    && skip_node(self.tokens, &mut p).is_ok()
                    && self.is_int_or_opt_int(p, ctx)
                {
                    let a = self.emit_i64(pos, ctx)?;
                    let b = self.emit_i64(pos, ctx)?;
                    let op_fn = if id == 6 { "min" } else { "max" };
                    return Ok(format!("Val::Int(({a}).{op_fn}({b}))"));
                }
            }
            if id == 12 && n == 3 {
                let mut p = *pos;
                if self.is_int_or_opt_int(p, ctx)
                    && skip_node(self.tokens, &mut p).is_ok()
                    && self.is_int_or_opt_int(p, ctx)
                    && skip_node(self.tokens, &mut p).is_ok()
                    && self.is_int_or_opt_int(p, ctx)
                {
                    let x = self.emit_i64(pos, ctx)?;
                    let lo = self.emit_i64(pos, ctx)?;
                    let hi = self.emit_i64(pos, ctx)?;
                    return Ok(format!("Val::Int(rt_clamp_i64({x}, {lo}, {hi}))"));
                }
            }
            if n == 2 && self.is_ext_fn_named(id, "ushr") {
                let a = self.emit_i64(pos, ctx)?;
                let b = self.emit_i64(pos, ctx)?;
                return Ok(format!(
                    "Val::Int((({a}) as u64).wrapping_shr(({b}) as u32) as i64)"
                ));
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

    #[inline(never)]
    fn emit_op_match(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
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

    #[inline(never)]
    fn emit_op_for(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        // Fast native integer range loop: `for i in a..b` (zero Vec<Val> allocation, unboxed i64 induction var)
        if matches!(self.tokens.get(*pos), Some(Token::Op(Opcode::Range))) {
            *pos += 1;
            let lo_e = self.emit_i64(pos, ctx)?;
            let hi_e = self.emit_i64(pos, ctx)?;
            let body_start = *pos;
            let mut body_end = *pos;
            skip_node(self.tokens, &mut body_end)?;
            let body_needs_sig = slice_contains_any(
                &self.tokens[body_start..body_end],
                &[Opcode::Try, Opcode::Defer],
            );
            let candidates = if !body_needs_sig && !ctx.in_slow_fallback {
                self.find_hoistable_vars_multi(&[body_start], Some(true), ctx, 1)
            } else {
                Vec::new()
            };
            let int_candidates = if !body_needs_sig && !ctx.in_slow_fallback {
                let slice_keys: Vec<VarKey> = candidates.iter().map(|&(vk, _)| vk).collect();
                self.find_hoistable_int_vars(&[body_start], 1, ctx, &slice_keys)
            } else {
                Vec::new()
            };
            let vlo = self.fresh("lo");
            let vhi = self.fresh("hi");
            let vcan = self.fresh("nc");
            let saved_try = ctx.in_try_depth;
            ctx.in_try_depth = usize::from(body_needs_sig);

            let loop_code = if !candidates.is_empty() || !int_candidates.is_empty() {
                let mut guards = Vec::with_capacity(candidates.len());
                for &(vk, mutable) in &candidates {
                    let gvar = self.fresh("h");
                    ctx.hoisted.insert(
                        vk,
                        HoistInfo {
                            guard_var: gvar.clone(),
                            mutable,
                        },
                    );
                    guards.push((vk, gvar, mutable));
                }
                let mut int_guards = Vec::with_capacity(int_candidates.len());
                for &vk in &int_candidates {
                    let ivar = self.fresh("hi");
                    ctx.hoisted_ints.insert(vk, ivar.clone());
                    int_guards.push((vk, ivar));
                }
                let item_fast = self.fresh("it");
                ctx.locals.push((item_fast.clone(), LocalKind::IntVal));
                let fast_body = self.emit_stmt(pos, ctx)?;
                ctx.locals.pop();
                let end_pos = *pos;
                for (vk, _, _) in &guards {
                    ctx.hoisted.remove(vk);
                }
                for (vk, _) in &int_guards {
                    ctx.hoisted_ints.remove(vk);
                }
                *pos = body_start;
                let prev_slow = ctx.in_slow_fallback;
                ctx.in_slow_fallback = true;
                let item_slow = self.fresh("it");
                ctx.locals.push((item_slow.clone(), LocalKind::IntVal));
                let slow_body = self.emit_stmt(pos, ctx)?;
                ctx.locals.pop();
                ctx.in_slow_fallback = prev_slow;
                debug_assert_eq!(*pos, end_pos);

                let mut pats: Vec<String> = guards
                    .iter()
                    .map(|(_, gv, m)| {
                        if *m {
                            format!("Some(mut {gv})")
                        } else {
                            format!("Some({gv})")
                        }
                    })
                    .collect();
                let mut exprs: Vec<String> = guards
                    .iter()
                    .map(|(vk, _, m)| {
                        let vref = self.var_ref_expr(*vk, ctx);
                        if *m {
                            format!("rt_hoist_rw({vref}, 65536)")
                        } else {
                            format!("rt_hoist_ro({vref}, 65536)")
                        }
                    })
                    .collect();
                for (vk, iv) in &int_guards {
                    pats.push(format!("&Val::Int({iv})"));
                    exprs.push(self.var_ref_expr(*vk, ctx));
                }
                format!(
                    "if let ({}) = ({}) {{ for {item_fast} in {vlo}..{vhi} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {fast_body} }} }} else {{ for {item_slow} in {vlo}..{vhi} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {slow_body} }} }}",
                    pats.join(", "),
                    exprs.join(", ")
                )
            } else {
                let item_var = self.fresh("it");
                ctx.locals.push((item_var.clone(), LocalKind::IntVal));
                let body = self.emit_stmt(pos, ctx)?;
                ctx.locals.pop();
                if body_needs_sig {
                    format!(
                        "for {item_var} in {vlo}..{vhi} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} match (|| -> Res {{ {body} Ok(Val::None) }})() {{ Ok(_) | Err(Sig::Cont) => {{}}, Err(Sig::Break) => break, Err(e) => return Err(e) }} }}"
                    )
                } else {
                    format!(
                        "for {item_var} in {vlo}..{vhi} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {body} }}"
                    )
                }
            };
            ctx.in_try_depth = saved_try;
            return Ok(format!(
                "{{ let {vlo}: i64 = {lo_e}; let {vhi}: i64 = {hi_e}; let {vcan}: bool = rt.cancel.is_some(); {loop_code} Val::None }}"
            ));
        }

        let mut binds = String::new();
        let iter_ref = self.emit_arg_ref(pos, ctx, &mut binds)?;
        let body_start = *pos;
        let mut body_end = *pos;
        skip_node(self.tokens, &mut body_end)?;
        let body_needs_sig = slice_contains_any(
            &self.tokens[body_start..body_end],
            &[Opcode::Try, Opcode::Defer],
        );
        let candidates = if !body_needs_sig && !ctx.in_slow_fallback {
            self.find_hoistable_vars_multi(&[body_start], Some(false), ctx, 1)
        } else {
            Vec::new()
        };
        let int_candidates = if !body_needs_sig && !ctx.in_slow_fallback {
            let slice_keys: Vec<VarKey> = candidates.iter().map(|&(vk, _)| vk).collect();
            self.find_hoistable_int_vars(&[body_start], 1, ctx, &slice_keys)
        } else {
            Vec::new()
        };

        let iter_vec = self.fresh("iter");
        let vcan = self.fresh("nc");
        let saved_try = ctx.in_try_depth;
        ctx.in_try_depth = usize::from(body_needs_sig);

        let loop_code = if !candidates.is_empty() || !int_candidates.is_empty() {
            let mut guards = Vec::with_capacity(candidates.len());
            for &(vk, mutable) in &candidates {
                let gvar = self.fresh("h");
                ctx.hoisted.insert(
                    vk,
                    HoistInfo {
                        guard_var: gvar.clone(),
                        mutable,
                    },
                );
                guards.push((vk, gvar, mutable));
            }
            let mut int_guards = Vec::with_capacity(int_candidates.len());
            for &vk in &int_candidates {
                let ivar = self.fresh("hi");
                ctx.hoisted_ints.insert(vk, ivar.clone());
                int_guards.push((vk, ivar));
            }
            let item_fast = self.fresh("it");
            ctx.locals.push((item_fast.clone(), LocalKind::Val));
            let fast_body = self.emit_stmt(pos, ctx)?;
            ctx.locals.pop();
            let end_pos = *pos;
            for (vk, _, _) in &guards {
                ctx.hoisted.remove(vk);
            }
            for (vk, _) in &int_guards {
                ctx.hoisted_ints.remove(vk);
            }
            *pos = body_start;
            let prev_slow = ctx.in_slow_fallback;
            ctx.in_slow_fallback = true;
            let item_slow = self.fresh("it");
            ctx.locals.push((item_slow.clone(), LocalKind::Val));
            let slow_body = self.emit_stmt(pos, ctx)?;
            ctx.locals.pop();
            ctx.in_slow_fallback = prev_slow;
            debug_assert_eq!(*pos, end_pos);

            let mut pats: Vec<String> = guards
                .iter()
                .map(|(_, gv, m)| {
                    if *m {
                        format!("Some(mut {gv})")
                    } else {
                        format!("Some({gv})")
                    }
                })
                .collect();
            let mut exprs: Vec<String> = guards
                .iter()
                .map(|(vk, _, m)| {
                    let vref = self.var_ref_expr(*vk, ctx);
                    if *m {
                        format!("rt_hoist_rw({vref}, 65536)")
                    } else {
                        format!("rt_hoist_ro({vref}, 65536)")
                    }
                })
                .collect();
            for (vk, iv) in &int_guards {
                pats.push(format!("&Val::Int({iv})"));
                exprs.push(self.var_ref_expr(*vk, ctx));
            }
            format!(
                "if let ({}) = ({}) {{ for {item_fast} in {iter_vec} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {fast_body} }} }} else {{ for {item_slow} in {iter_vec} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {slow_body} }} }}",
                pats.join(", "),
                exprs.join(", ")
            )
        } else {
            let item_var = self.fresh("it");
            ctx.locals.push((item_var.clone(), LocalKind::Val));
            let body = self.emit_stmt(pos, ctx)?;
            ctx.locals.pop();
            if body_needs_sig {
                format!(
                    "for {item_var} in {iter_vec} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} match (|| -> Res {{ {body} Ok(Val::None) }})() {{ Ok(_) | Err(Sig::Cont) => {{}}, Err(Sig::Break) => break, Err(e) => return Err(e) }} }}"
                )
            } else {
                format!(
                    "for {item_var} in {iter_vec} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {body} }}"
                )
            }
        };
        ctx.in_try_depth = saved_try;
        Ok(format!(
            "{{ {binds}let {iter_vec} = rt_iter(rt, {iter_ref})?; let {vcan}: bool = rt.cancel.is_some(); {loop_code} Val::None }}"
        ))
    }

    #[inline(never)]
    fn emit_op_while(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        let cond_start = *pos;
        let mut body_start = cond_start;
        skip_node(self.tokens, &mut body_start)?;
        let mut body_end = body_start;
        skip_node(self.tokens, &mut body_end)?;
        let body_needs_sig = slice_contains_any(
            &self.tokens[body_start..body_end],
            &[Opcode::Try, Opcode::Defer],
        );
        let candidates = if !body_needs_sig && !ctx.in_slow_fallback {
            self.find_hoistable_vars_multi(&[cond_start, body_start], None, ctx, 1)
        } else {
            Vec::new()
        };
        let int_candidates = if !body_needs_sig && !ctx.in_slow_fallback {
            let slice_keys: Vec<VarKey> = candidates.iter().map(|&(vk, _)| vk).collect();
            self.find_hoistable_int_vars(&[cond_start, body_start], 0, ctx, &slice_keys)
        } else {
            Vec::new()
        };

        let vcan = self.fresh("nc");
        let saved_try = ctx.in_try_depth;
        ctx.in_try_depth = usize::from(body_needs_sig);

        let loop_code = if !candidates.is_empty() || !int_candidates.is_empty() {
            let mut guards = Vec::with_capacity(candidates.len());
            for &(vk, mutable) in &candidates {
                let gvar = self.fresh("h");
                ctx.hoisted.insert(
                    vk,
                    HoistInfo {
                        guard_var: gvar.clone(),
                        mutable,
                    },
                );
                guards.push((vk, gvar, mutable));
            }
            let mut int_guards = Vec::with_capacity(int_candidates.len());
            for &vk in &int_candidates {
                let ivar = self.fresh("hi");
                ctx.hoisted_ints.insert(vk, ivar.clone());
                int_guards.push((vk, ivar));
            }
            let fast_cond = self.emit_bool(pos, ctx)?;
            let fast_body = self.emit_stmt(pos, ctx)?;
            let end_pos = *pos;
            for (vk, _, _) in &guards {
                ctx.hoisted.remove(vk);
            }
            for (vk, _) in &int_guards {
                ctx.hoisted_ints.remove(vk);
            }
            *pos = cond_start;
            let prev_slow = ctx.in_slow_fallback;
            ctx.in_slow_fallback = true;
            let slow_cond = self.emit_bool(pos, ctx)?;
            let slow_body = self.emit_stmt(pos, ctx)?;
            ctx.in_slow_fallback = prev_slow;
            debug_assert_eq!(*pos, end_pos);

            let mut pats: Vec<String> = guards
                .iter()
                .map(|(_, gv, m)| {
                    if *m {
                        format!("Some(mut {gv})")
                    } else {
                        format!("Some({gv})")
                    }
                })
                .collect();
            let mut exprs: Vec<String> = guards
                .iter()
                .map(|(vk, _, m)| {
                    let vref = self.var_ref_expr(*vk, ctx);
                    if *m {
                        format!("rt_hoist_rw({vref}, 65536)")
                    } else {
                        format!("rt_hoist_ro({vref}, 65536)")
                    }
                })
                .collect();
            for (vk, iv) in &int_guards {
                pats.push(format!("&Val::Int({iv})"));
                exprs.push(self.var_ref_expr(*vk, ctx));
            }
            format!(
                "if let ({}) = ({}) {{ while {fast_cond} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {fast_body} }} }} else {{ while {slow_cond} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {slow_body} }} }}",
                pats.join(", "),
                exprs.join(", ")
            )
        } else {
            let cond = self.emit_bool(pos, ctx)?;
            let body = self.emit_stmt(pos, ctx)?;
            if body_needs_sig {
                format!(
                    "while {cond} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} match (|| -> Res {{ {body} Ok(Val::None) }})() {{ Ok(_) | Err(Sig::Cont) => {{}}, Err(Sig::Break) => break, Err(e) => return Err(e) }} }}"
                )
            } else {
                format!(
                    "while {cond} {{ if {vcan} && rt.is_cancelled() {{ return Err(Sig::Cancelled); }} {body} }}"
                )
            }
        };
        ctx.in_try_depth = saved_try;
        Ok(format!(
            "{{ let {vcan}: bool = rt.cancel.is_some(); {loop_code} Val::None }}"
        ))
    }

    #[inline(never)]
    fn emit_op_defer(&mut self, pos: &mut usize, ctx: &mut FnCtx) -> Result<String, String> {
        let body_start = *pos;
        let (free_params, free_locals) =
            collect_free_vars_at(self.tokens, body_start, 0, ctx.locals.len())?;
        let clones = self.emit_free_clones(ctx, &free_params, &free_locals);

        let saved_kinds: Vec<LocalKind> = ctx.locals.iter().map(|(_, k)| *k).collect();
        let saved_hoisted = std::mem::take(&mut ctx.hoisted);
        let saved_hoisted_ints = std::mem::take(&mut ctx.hoisted_ints);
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
        ctx.hoisted = saved_hoisted;
        ctx.hoisted_ints = saved_hoisted_ints;
        Ok(format!(
            "{{ {clones} rt.defers.push(Box::new(move |rt: &mut Rt| {{ let _ = (|| -> Res {{ Ok({body}) }})(); }})); Val::None }}"
        ))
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
                    if let Token::Local(d) = read_resolved_token(tokens, pos)?
                        && in_capture
                    {
                        let d = d as usize;
                        if d >= depth
                            && let Some(idx) = outer_len.checked_sub(1 + (d - depth))
                        {
                            locals.insert(idx);
                        }
                    }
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
