use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use prefix_compiler::{
    AotBuildOptions, CompileOptions, CompiledModule, PrefixDecoder, SidecarTables, TableBounds,
    VOCAB_SIZE, VocabMask, Vm, build_native_binary_with_options, compile, compile_file,
    compile_file_with_options, compile_with_options, decompile, verify_expr, verify_module,
};

fn print_usage() {
    eprintln!(
        "prefix-compiler v0.1 — English DSL <-> Prefix AST Bytecode compiler, VM & AOT\n\
         \n\
         USAGE:\n\
           prefix-compiler compile    <file|-> [-o <out.plbc>] [--flat] [--bare]\n\
           prefix-compiler build      <file.plang | file.plbc | -> [-o <out_bin>] [--emit-rs <out.rs>]\n\
                                      [--cargo] [--cargo-dir <dir>] [--tls] [--sqlite] [--full]\n\
           prefix-compiler disasm     <file.plbc>\n\
           prefix-compiler decompile  <file.plbc | file.plang | ->\n\
           prefix-compiler check      <file|->\n\
           prefix-compiler run        <file.plang | file.plbc | ->\n\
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

fn compile_input(input: &str, opts: CompileOptions) -> Result<CompiledModule, String> {
    if input == "-" {
        let src = read_stdin()?;
        compile_with_options(&src, SidecarTables::new(), opts).map_err(|e| e.to_string())
    } else {
        compile_file_with_options(Path::new(input), SidecarTables::new(), opts)
            .map_err(|e| e.to_string())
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
            println!("BitSet Mask Size: {} bytes (L1-cache resident)", VocabMask::BYTE_SIZE);
        }
        "compile" => {
            let Some(input) = args.get(2) else {
                print_usage();
                process::exit(1);
            };
            let flat = args.iter().any(|a| a == "--flat");
            let bare = args.iter().any(|a| a == "--bare");
            let out_path = args
                .windows(2)
                .find(|w| w[0] == "-o")
                .map(|w| w[1].as_str());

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
            let Some(input) = args.get(2) else {
                print_usage();
                process::exit(1);
            };
            let out_path: PathBuf = args
                .windows(2)
                .find(|w| w[0] == "-o")
                .map(|w| PathBuf::from(&w[1]))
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
            let emit_rs: Option<PathBuf> = args
                .windows(2)
                .find(|w| w[0] == "--emit-rs")
                .map(|w| PathBuf::from(&w[1]));
            let cargo_dir: Option<PathBuf> = args
                .windows(2)
                .find(|w| w[0] == "--cargo-dir")
                .map(|w| PathBuf::from(&w[1]));
            let cargo_mode = args.iter().any(|a| a == "--cargo");
            let full = args.iter().any(|a| a == "--full");
            let enable_tls = full || args.iter().any(|a| a == "--tls");
            let enable_sqlite = full || args.iter().any(|a| a == "--sqlite");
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
            let aot_opts = AotBuildOptions {
                cargo_mode,
                cargo_dir,
                enable_tls,
                enable_sqlite,
                source_dir,
            };
            if let Err(e) =
                build_native_binary_with_options(&module, &out_path, emit_rs.as_deref(), &aot_opts)
            {
                eprintln!("{e}");
                process::exit(1);
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let bin_size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
            println!(
                "Built native binary `{}` ({:.1} KB, {} IR tokens, {:.0} ms)",
                out_path.display(),
                bin_size as f64 / 1024.0,
                module.tokens.len(),
                elapsed_ms
            );
        }
        "disasm" => {
            let Some(path) = args.get(2) else {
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
            let Some(input) = args.get(2) else {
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
        "check" => {
            let Some(input) = args.get(2) else {
                print_usage();
                process::exit(1);
            };
            let module = compile_input_default(input).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            if let Err(e) = verify_module(&module) {
                eprintln!("{e}");
                process::exit(1);
            }
            println!("OK ({} tokens verified)", module.tokens.len());
        }
        "trace-mask" => {
            let Some(input) = args.get(2) else {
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
            let Some(input) = args.get(2) else {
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
            if let Err(e) = verify_module(&module) {
                eprintln!("{e}");
                process::exit(1);
            }
            let mut vm = Vm::new(module).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            vm.live_stdout = true;
            if let Err(e) = vm.run_main() {
                eprintln!("{e}");
                process::exit(1);
            }
            if let Some(code) = vm.exit_code {
                process::exit(code);
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
