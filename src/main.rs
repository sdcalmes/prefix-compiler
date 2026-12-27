use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use prefix_compiler::json_util::{json_f64, json_str, json_str_array};
use prefix_compiler::{
    AotBuildOptions, BenchOptions, CompileError, CompileOptions, CompiledModule, Diagnostic,
    LintOptions, PrefixDecoder, Severity, SidecarTables, Span, TableBounds, TestOptions,
    VOCAB_SIZE, VocabMask, Vm, VmError, analyze_stats_file, analyze_stats_source,
    build_native_binary_with_report, compile, compile_error_hint, compile_file,
    compile_file_with_options, compile_with_options, decompile, diagnostics_to_json_array,
    format_doc_query_json, format_doc_query_text, format_outline_json, format_outline_text,
    format_path, format_source, generate_cheatsheet, lint_file, lint_source, outline_path,
    query_docs, run_benchmarks, run_stdio_server, run_tests, verify_expr, verify_module,
};

fn print_usage() {
    eprintln!(
        "prefix-compiler v0.1 — English DSL <-> Prefix AST Bytecode compiler, VM & AOT\n\
         \n\
         USAGE:\n\
           prefix-compiler compile    <file|-> [-o <out.plbc>] [--flat] [--bare]\n\
           prefix-compiler build      <file.plang | file.plbc | -> [-o <out_bin>] [--emit-rs <out.rs>]\n\
                                      [--cargo] [--cargo-dir <dir>] [--tls] [--sqlite] [--full]\n\
                                      [--report] [--json]\n\
           prefix-compiler disasm     <file.plbc>\n\
           prefix-compiler decompile  <file.plbc | file.plang | ->\n\
           prefix-compiler fmt        <file|dir|-> [--check] [--write] [--json]\n\
           prefix-compiler stats      <file|-> [--json]\n\
           prefix-compiler check      <file|-> [--json] [--perf]\n\
           prefix-compiler lint       <file|-> [--json] [--perf]\n\
           prefix-compiler run        <file.plang | file.plbc | -> [--json]\n\
           prefix-compiler doc        [--cheatsheet | <query>] [--json]\n\
           prefix-compiler outline    <dir|file> [--json] [--all]\n\
           prefix-compiler test       <path> [--json] [--filter <pat>] [--timeout-ms <ms>] [--aot]\n\
           prefix-compiler profile    <file|-> [--json]\n\
           prefix-compiler bench      <path> [--aot] [--compare] [--json] [--warmup <n>] [--iters <n>] [--filter <pat>]\n\
           prefix-compiler mcp\n\
           prefix-compiler trace-mask <file|->\n\
           prefix-compiler info\n"
    );
}

fn read_stdin() -> Result<String, String> {
    let mut buf = String::new();
    io::stdin()
        .read_to_string(&mut buf)
        .map_err(|e| e.to_string())?;
    Ok(buf)
}

/// Extract the first positional argument after the subcommand, skipping flags and flag-values.
fn first_positional<'a>(args: &'a [String], value_flags: &[&str]) -> Option<&'a str> {
    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            i += 2;
            continue;
        }
        if a != "-" && a.starts_with("--") {
            i += 1;
            continue;
        }
        if a != "-" && a.starts_with('-') && a.len() == 2 {
            i += 1;
            continue;
        }
        return Some(a);
    }
    None
}

fn flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().skip(2).any(|a| a == flag)
}

fn compile_input(input: &str, opts: CompileOptions) -> Result<CompiledModule, CompileError> {
    if input == "-" {
        let src = read_stdin().map_err(|e| CompileError {
            message: e,
            span: Span::default(),
        })?;
        compile_with_options(&src, SidecarTables::new(), opts)
    } else {
        compile_file_with_options(Path::new(input), SidecarTables::new(), opts)
    }
}

fn compile_input_default(input: &str) -> Result<CompiledModule, String> {
    if input == "-" {
        let src = read_stdin()?;
        compile(&src).map_err(|e| e.to_string())
    } else {
        compile_file(Path::new(input)).map_err(|e| e.to_string())
    }
}

fn read_source_if_plang(input: &str) -> Result<(Option<String>, Option<String>), String> {
    if input == "-" {
        let src = read_stdin()?;
        Ok((Some("<stdin>".to_string()), Some(src)))
    } else if input.ends_with(".plbc") {
        Ok((Some(input.to_string()), None))
    } else {
        let src = fs::read_to_string(input).map_err(|e| format!("failed to read `{input}`: {e}"))?;
        Ok((Some(input.to_string()), Some(src)))
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "info" => {
            println!("ISA Version:      v0.1");
            println!("Core Opcodes:     64 (0x00..=0x3F)");
            println!("Vocabulary Size:  {VOCAB_SIZE} tokens");
            println!(
                "BitSet Mask Size: {} bytes (L1-cache resident)",
                VocabMask::BYTE_SIZE
            );
        }
        "compile" => {
            let Some(input) = first_positional(&args, &["-o"]) else {
                print_usage();
                process::exit(1);
            };
            let flat = has_flag(&args, "--flat");
            let bare = has_flag(&args, "--bare");
            let out_path = flag_value(&args, "-o");

            let opts = CompileOptions {
                emit_source_map: true,
                bare_script_expr: bare,
            };
            let module = compile_input(input, opts).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            let verify_res = if bare {
                verify_expr(&module.tokens, &module.tables)
            } else {
                verify_module(&module)
            };
            if let Err(e) = verify_res {
                eprintln!("internal verification error: {e}");
                process::exit(1);
            }

            if let Some(path) = out_path {
                let bytes = module.to_bytes();
                fs::write(path, &bytes).unwrap_or_else(|e| {
                    eprintln!("failed to write `{path}`: {e}");
                    process::exit(1);
                });
                println!(
                    "Wrote {} bytes ({} tokens) to {path}",
                    bytes.len(),
                    module.tokens.len()
                );
            } else if flat {
                println!("{}", module.format_flat());
            } else {
                print!("{}", module.disassemble());
            }
        }
        "build" => {
            let Some(input) = first_positional(&args, &["-o", "--emit-rs", "--cargo-dir"]) else {
                print_usage();
                process::exit(1);
            };
            let out_path: PathBuf = flag_value(&args, "-o")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    if input == "-" {
                        PathBuf::from("a.out")
                    } else {
                        Path::new(input)
                            .file_stem()
                            .map(PathBuf::from)
                            .unwrap_or_else(|| PathBuf::from("a.out"))
                    }
                });
            let emit_rs: Option<PathBuf> = flag_value(&args, "--emit-rs").map(PathBuf::from);
            let cargo_dir: Option<PathBuf> = flag_value(&args, "--cargo-dir").map(PathBuf::from);
            let cargo_mode = has_flag(&args, "--cargo");
            let full = has_flag(&args, "--full");
            let enable_tls = full || has_flag(&args, "--tls");
            let enable_sqlite = full || has_flag(&args, "--sqlite");
            let report_mode = has_flag(&args, "--report");
            let json_mode = has_flag(&args, "--json");
            let source_dir = if input != "-" {
                Path::new(input).parent().map(Path::to_path_buf)
            } else {
                None
            };

            let t0 = Instant::now();
            let module = if input.ends_with(".plbc") {
                let bytes = fs::read(input).unwrap_or_else(|e| {
                    eprintln!("failed to read `{input}`: {e}");
                    process::exit(1);
                });
                CompiledModule::from_bytes(&bytes).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                })
            } else {
                compile_input_default(input).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                })
            };
            if let Err(e) = verify_module(&module) {
                eprintln!("verification error: {e}");
                process::exit(1);
            }
            let compile_plang_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let aot_opts = AotBuildOptions {
                cargo_mode,
                cargo_dir,
                enable_tls,
                enable_sqlite,
                source_dir,
            };
            let rep = match build_native_binary_with_report(
                &module,
                &out_path,
                emit_rs.as_deref(),
                &aot_opts,
            ) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("{e}");
                    process::exit(1);
                }
            };
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if report_mode && json_mode {
                println!(
                    "{{\"output\":{},\"mode\":{},\"ir_tokens\":{},\"generated_rs_bytes\":{},\"binary_bytes\":{},\"binary_kb\":{},\"compile_plang_ms\":{},\"codegen_rs_ms\":{},\"compile_native_ms\":{},\"total_ms\":{}}}",
                    json_str(&rep.output_path),
                    json_str(&rep.mode),
                    rep.ir_tokens,
                    rep.generated_rs_bytes,
                    rep.binary_bytes,
                    json_f64(rep.binary_bytes as f64 / 1024.0),
                    json_f64(compile_plang_ms),
                    json_f64(rep.codegen_rs_ms),
                    json_f64(rep.compile_native_ms),
                    json_f64(total_ms)
                );
            } else if report_mode {
                println!("AOT Build Report");
                println!("  Output:            {}", rep.output_path);
                println!("  Mode:              {}", rep.mode);
                println!("  IR Tokens:         {}", rep.ir_tokens);
                if rep.generated_rs_bytes > 0 {
                    println!(
                        "  Generated Rust:    {:.1} KB ({} bytes)",
                        rep.generated_rs_bytes as f64 / 1024.0,
                        rep.generated_rs_bytes
                    );
                }
                println!(
                    "  Binary Size:       {:.1} KB ({} bytes)",
                    rep.binary_bytes as f64 / 1024.0,
                    rep.binary_bytes
                );
                println!("  PLang -> IR:       {:.2} ms", compile_plang_ms);
                println!("  IR -> Rust:        {:.2} ms", rep.codegen_rs_ms);
                println!("  Native Compile:    {:.2} ms", rep.compile_native_ms);
                println!("  Total Time:        {:.2} ms", total_ms);
            } else {
                println!(
                    "Built native binary `{}` ({:.1} KB, {} IR tokens, {:.0} ms)",
                    out_path.display(),
                    rep.binary_bytes as f64 / 1024.0,
                    module.tokens.len(),
                    total_ms
                );
            }
        }
        "disasm" => {
            let Some(path) = first_positional(&args, &[]) else {
                print_usage();
                process::exit(1);
            };
            let bytes = fs::read(path).unwrap_or_else(|e| {
                eprintln!("failed to read `{path}`: {e}");
                process::exit(1);
            });
            let module = CompiledModule::from_bytes(&bytes).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            if let Err(e) = verify_module(&module) {
                eprintln!("warning: verification failed: {e}");
            }
            print!("{}", module.disassemble());
        }
        "decompile" => {
            let Some(input) = first_positional(&args, &[]) else {
                print_usage();
                process::exit(1);
            };
            let module = if input.ends_with(".plbc") {
                let bytes = fs::read(input).unwrap_or_else(|e| {
                    eprintln!("failed to read `{input}`: {e}");
                    process::exit(1);
                });
                CompiledModule::from_bytes(&bytes).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                })
            } else {
                compile_input_default(input).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                })
            };
            let dsl = decompile(&module).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            print!("{dsl}");
        }
        "fmt" => {
            let Some(input) = first_positional(&args, &[]) else {
                print_usage();
                process::exit(1);
            };
            let check_mode = has_flag(&args, "--check");
            let write_mode = has_flag(&args, "--write");
            let json_mode = has_flag(&args, "--json");

            if input == "-" {
                let src = read_stdin().unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                });
                let formatted = format_source(&src).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                });
                let changed = formatted != src;
                if json_mode {
                    println!(
                        "{{\"changed\":{},\"original_bytes\":{},\"formatted_bytes\":{},\"formatted\":{}}}",
                        changed,
                        src.len(),
                        formatted.len(),
                        json_str(&formatted)
                    );
                } else if check_mode {
                    if changed {
                        eprintln!("<stdin> is not canonically formatted");
                        process::exit(1);
                    }
                } else {
                    print!("{formatted}");
                }
                if check_mode && changed {
                    process::exit(1);
                }
            } else {
                let path = Path::new(input);
                let report = format_path(path, write_mode && !check_mode).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                });
                if json_mode {
                    let include_content = !write_mode && !check_mode && report.files.len() == 1;
                    println!("{}", report.to_json(include_content));
                    if check_mode && report.changed_count > 0 {
                        process::exit(1);
                    }
                } else if check_mode {
                    for f in &report.files {
                        if f.changed {
                            eprintln!("would reformat: {}", f.path);
                        }
                    }
                    if report.changed_count > 0 {
                        eprintln!(
                            "{} of {} file(s) need formatting (run with --write)",
                            report.changed_count,
                            report.files.len()
                        );
                        process::exit(1);
                    } else {
                        println!(
                            "All {} file(s) are canonically formatted.",
                            report.files.len()
                        );
                    }
                } else if write_mode {
                    for f in &report.files {
                        if f.changed {
                            println!("formatted: {}", f.path);
                        }
                    }
                    println!(
                        "Formatted {} of {} file(s).",
                        report.changed_count,
                        report.files.len()
                    );
                } else if report.files.len() == 1 {
                    print!("{}", report.files[0].formatted);
                } else {
                    for f in &report.files {
                        let status = if f.changed { "needs fmt" } else { "ok" };
                        println!("[{status}] {}", f.path);
                    }
                }
            }
        }
        "stats" => {
            let Some(input) = first_positional(&args, &[]) else {
                print_usage();
                process::exit(1);
            };
            let json_mode = has_flag(&args, "--json");
            let report = if input == "-" {
                let src = read_stdin().unwrap_or_else(|e| {
                    eprintln!("{e}");
                    process::exit(1);
                });
                analyze_stats_source(&src, Some("<stdin>"))
            } else {
                analyze_stats_file(Path::new(input))
            }
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            if json_mode {
                println!("{}", report.to_json());
            } else {
                print!("{}", report.format_text());
            }
        }
        "mcp" => {
            if let Err(e) = run_stdio_server() {
                eprintln!("mcp server error: {e}");
                process::exit(1);
            }
        }
        "check" | "lint" => {
            let is_lint_only = args[1] == "lint";
            let Some(input) = first_positional(&args, &[]) else {
                print_usage();
                process::exit(1);
            };
            let json_mode = has_flag(&args, "--json");
            let perf = has_flag(&args, "--perf");
            let lint_opts = LintOptions { perf };

            let (file_label, src_opt) = if input == "-" {
                match read_stdin() {
                    Ok(s) => (Some("<stdin>".to_string()), Some(s)),
                    Err(e) => {
                        let d = Diagnostic::new(None, Span::default(), Severity::Error, "E_IO", e, None);
                        emit_check_result(false, 0, &[d], None, json_mode);
                        process::exit(1);
                    }
                }
            } else {
                match fs::read_to_string(input) {
                    Ok(s) => (Some(input.to_string()), Some(s)),
                    Err(e) => {
                        let d = Diagnostic::new(
                            Some(input.to_string()),
                            Span::default(),
                            Severity::Error,
                            "E_IO",
                            format!("failed to read `{input}`: {e}"),
                            None,
                        );
                        emit_check_result(false, 0, &[d], None, json_mode);
                        process::exit(1);
                    }
                }
            };

            let mut diags: Vec<Diagnostic> = Vec::new();
            let lint_res = if input == "-" {
                lint_source(src_opt.as_deref().unwrap_or(""), file_label.as_deref(), lint_opts)
            } else {
                lint_file(Path::new(input), lint_opts)
            };
            match lint_res {
                Ok(mut lint_diags) => diags.append(&mut lint_diags),
                Err(parse_diag) => {
                    diags.push(*parse_diag);
                    emit_check_result(false, 0, &diags, src_opt.as_deref(), json_mode);
                    process::exit(1);
                }
            }

            let mut tokens_count = 0usize;
            let mut ok = true;
            if !is_lint_only {
                let comp_res = if input == "-" {
                    compile_with_options(
                        src_opt.as_deref().unwrap_or(""),
                        SidecarTables::new(),
                        CompileOptions::default(),
                    )
                } else {
                    compile_file_with_options(
                        Path::new(input),
                        SidecarTables::new(),
                        CompileOptions::default(),
                    )
                };
                match comp_res {
                    Ok(module) => {
                        tokens_count = module.tokens.len();
                        if let Err(e) = verify_module(&module) {
                            ok = false;
                            diags.push(Diagnostic::new(
                                file_label.clone(),
                                Span::default(),
                                Severity::Error,
                                "E_VERIFY",
                                e.to_string(),
                                None,
                            ));
                        }
                    }
                    Err(ce) => {
                        ok = false;
                        let hint = compile_error_hint(&ce.message);
                        diags.push(Diagnostic::new(
                            file_label.clone(),
                            ce.span,
                            Severity::Error,
                            "E_COMPILE",
                            ce.message,
                            hint,
                        ));
                    }
                }
            }

            let has_errors = !ok || diags.iter().any(|d| d.severity == Severity::Error);
            emit_check_result(!has_errors, tokens_count, &diags, src_opt.as_deref(), json_mode);
            if has_errors {
                process::exit(1);
            }
        }
        "doc" => {
            let json_mode = has_flag(&args, "--json");
            let cheatsheet = has_flag(&args, "--cheatsheet");
            let query = first_positional(&args, &[]);
            if cheatsheet || query.is_none() {
                let sheet = generate_cheatsheet();
                if json_mode {
                    println!("{{\"cheatsheet\":{}}}", json_str(&sheet));
                } else {
                    print!("{sheet}");
                }
            } else if let Some(q) = query {
                let res = query_docs(q);
                if json_mode {
                    println!("{}", format_doc_query_json(&res));
                } else {
                    print!("{}", format_doc_query_text(&res));
                }
            }
        }
        "outline" => {
            let Some(target) = first_positional(&args, &[]) else {
                print_usage();
                process::exit(1);
            };
            let json_mode = has_flag(&args, "--json");
            let include_private = has_flag(&args, "--all");
            match outline_path(Path::new(target), include_private) {
                Ok(out) => {
                    if json_mode {
                        println!("{}", format_outline_json(&out));
                    } else {
                        print!("{}", format_outline_text(&out));
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    process::exit(1);
                }
            }
        }
        "test" => {
            let Some(target) = first_positional(&args, &["--filter", "--timeout-ms"]) else {
                print_usage();
                process::exit(1);
            };
            let json_mode = has_flag(&args, "--json");
            let aot = has_flag(&args, "--aot");
            let filter = flag_value(&args, "--filter").map(str::to_string);
            let timeout_ms = flag_value(&args, "--timeout-ms").and_then(|v| v.parse::<u64>().ok());
            let opts = TestOptions {
                filter,
                timeout_ms,
                aot,
            };
            match run_tests(Path::new(target), &opts) {
                Ok(report) => {
                    if json_mode {
                        println!("{}", report.to_json());
                    } else {
                        print!("{}", report.format_text());
                    }
                    if report.failed > 0 {
                        process::exit(1);
                    }
                }
                Err(e) => {
                    if json_mode {
                        println!(
                            "{{\"passed\":0,\"failed\":1,\"duration_ms\":0.0,\"error\":{},\"cases\":[]}}",
                            json_str(&e)
                        );
                    } else {
                        eprintln!("{e}");
                    }
                    process::exit(1);
                }
            }
        }
        "profile" => {
            let Some(input) = first_positional(&args, &[]) else {
                print_usage();
                process::exit(1);
            };
            let json_mode = has_flag(&args, "--json");
            let (file_label, src_opt) = match read_source_if_plang(input) {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!("{e}");
                    process::exit(1);
                }
            };
            let module = load_or_compile_module(input, src_opt.as_deref()).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            if let Err(e) = verify_module(&module) {
                eprintln!("{e}");
                process::exit(1);
            }
            let mut vm = Vm::new(module).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            vm.enable_profiler();
            if let Err(e) = vm.run_main() {
                eprintln!(
                    "{}",
                    vm.format_error_with_source(&e, file_label.as_deref(), src_opt.as_deref())
                );
                process::exit(1);
            }
            if let Some(report) = vm.profile_report() {
                if json_mode {
                    println!("{}", report.to_json());
                } else {
                    print!("{}", report.format_text());
                }
            }
        }
        "bench" => {
            let Some(target) = first_positional(&args, &["--warmup", "--iters", "--filter"]) else {
                print_usage();
                process::exit(1);
            };
            let json_mode = has_flag(&args, "--json");
            let aot = has_flag(&args, "--aot");
            let compare = has_flag(&args, "--compare");
            let warmup = flag_value(&args, "--warmup")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(3);
            let iterations = flag_value(&args, "--iters")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(10);
            let filter = flag_value(&args, "--filter").map(str::to_string);
            let opts = BenchOptions {
                warmup,
                iterations,
                aot,
                compare,
                filter,
            };
            match run_benchmarks(Path::new(target), &opts) {
                Ok(report) => {
                    if json_mode {
                        println!("{}", report.to_json());
                    } else {
                        print!("{}", report.format_text());
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    process::exit(1);
                }
            }
        }
        "trace-mask" => {
            let Some(input) = first_positional(&args, &[]) else {
                print_usage();
                process::exit(1);
            };
            let module = compile_input_default(input).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            let mut dec = PrefixDecoder::new_module(TableBounds::from_tables(&module.tables));
            for (i, &tok) in module.tokens.iter().enumerate() {
                let mask = dec.allowed_mask();
                println!(
                    "[{i:03}] arity={} depth={} loop={} allowed={:4}/{} -> {tok}",
                    dec.param_arity,
                    dec.local_depth,
                    dec.loop_depth,
                    mask.count_allowed(),
                    VOCAB_SIZE
                );
                if let Err(e) = dec.feed(tok) {
                    eprintln!("{e}");
                    process::exit(1);
                }
            }
            if let Err(e) = dec.finish() {
                eprintln!("{e}");
                process::exit(1);
            }
        }
        "run" => {
            let Some(input) = first_positional(&args, &[]) else {
                print_usage();
                process::exit(1);
            };
            let json_mode = has_flag(&args, "--json");

            let (file_label, src_opt) = match read_source_if_plang(input) {
                Ok(pair) => pair,
                Err(e) => {
                    let d = Diagnostic::new(
                        Some(input.to_string()),
                        Span::default(),
                        Severity::Error,
                        "E_IO",
                        e.clone(),
                        None,
                    );
                    if json_mode {
                        println!(
                            "{{\"ok\":false,\"exit_code\":1,\"stdout\":[],\"error\":{},\"diagnostics\":[{}]}}",
                            json_str(&e),
                            d.to_json()
                        );
                    } else {
                        eprintln!("{e}");
                    }
                    process::exit(1);
                }
            };

            let module = match load_or_compile_module_detailed(input, src_opt.as_deref()) {
                Ok(m) => m,
                Err(ce) => {
                    let hint = compile_error_hint(&ce.message);
                    let d = Diagnostic::new(
                        file_label.clone(),
                        ce.span,
                        Severity::Error,
                        "E_COMPILE",
                        ce.message.clone(),
                        hint,
                    );
                    if json_mode {
                        println!(
                            "{{\"ok\":false,\"exit_code\":1,\"stdout\":[],\"error\":{},\"diagnostics\":[{}]}}",
                            json_str(&ce.to_string()),
                            d.to_json()
                        );
                    } else {
                        eprintln!("{}", d.format_text(src_opt.as_deref()));
                    }
                    process::exit(1);
                }
            };

            if let Err(e) = verify_module(&module) {
                let d = Diagnostic::new(
                    file_label.clone(),
                    Span::default(),
                    Severity::Error,
                    "E_VERIFY",
                    e.to_string(),
                    None,
                );
                if json_mode {
                    println!(
                        "{{\"ok\":false,\"exit_code\":1,\"stdout\":[],\"error\":{},\"diagnostics\":[{}]}}",
                        json_str(&e.to_string()),
                        d.to_json()
                    );
                } else {
                    eprintln!("{e}");
                }
                process::exit(1);
            }

            let mut vm = match Vm::new(module) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{e}");
                    process::exit(1);
                }
            };
            vm.live_stdout = !json_mode;

            match vm.run_main() {
                Ok(val) => {
                    let exit_code = vm.exit_code.unwrap_or(0);
                    if json_mode {
                        let val_str = val.format_with_tables(&vm.module.tables);
                        println!(
                            "{{\"ok\":true,\"exit_code\":{},\"value\":{},\"stdout\":{},\"diagnostics\":[]}}",
                            exit_code,
                            json_str(&val_str),
                            json_str_array(&vm.stdout)
                        );
                    }
                    if let Some(code) = vm.exit_code {
                        process::exit(code);
                    }
                }
                Err(e) => {
                    let code = match &e {
                        VmError::UncaughtThrow(_) => "E_UNCAUGHT",
                        VmError::Runtime(_) => "E_RUNTIME",
                    };
                    let mut d = Diagnostic::new(
                        file_label.clone(),
                        vm.last_error_span.unwrap_or_default(),
                        Severity::Error,
                        code,
                        e.to_string(),
                        Vm::error_hint(&e),
                    );
                    d.stack = vm.last_error_stack.clone();
                    if json_mode {
                        println!(
                            "{{\"ok\":false,\"exit_code\":1,\"stdout\":{},\"error\":{},\"diagnostics\":[{}]}}",
                            json_str_array(&vm.stdout),
                            json_str(&e.to_string()),
                            d.to_json()
                        );
                    } else {
                        eprintln!(
                            "{}",
                            vm.format_error_with_source(
                                &e,
                                file_label.as_deref(),
                                src_opt.as_deref()
                            )
                        );
                    }
                    process::exit(1);
                }
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}

fn load_or_compile_module(input: &str, pre_read: Option<&str>) -> Result<CompiledModule, String> {
    load_or_compile_module_detailed(input, pre_read).map_err(|e| e.to_string())
}

fn load_or_compile_module_detailed(
    input: &str,
    pre_read: Option<&str>,
) -> Result<CompiledModule, CompileError> {
    if input.ends_with(".plbc") {
        let bytes = fs::read(input).map_err(|e| CompileError {
            message: format!("failed to read `{input}`: {e}"),
            span: Span::default(),
        })?;
        CompiledModule::from_bytes(&bytes).map_err(|e| CompileError {
            message: e,
            span: Span::default(),
        })
    } else if input == "-" {
        let src = pre_read.unwrap_or("");
        compile_with_options(src, SidecarTables::new(), CompileOptions::default())
    } else {
        compile_file_with_options(Path::new(input), SidecarTables::new(), CompileOptions::default())
    }
}

fn emit_check_result(
    ok: bool,
    tokens: usize,
    diags: &[Diagnostic],
    source: Option<&str>,
    json_mode: bool,
) {
    if json_mode {
        println!(
            "{{\"ok\":{},\"tokens\":{},\"diagnostics\":{}}}",
            ok,
            tokens,
            diagnostics_to_json_array(diags)
        );
    } else {
        for d in diags {
            eprintln!("{}", d.format_text(source));
        }
        if ok {
            if tokens > 0 {
                println!("OK ({tokens} tokens verified)");
            } else {
                println!("OK ({} warning(s))", diags.len());
            }
        }
    }
}
