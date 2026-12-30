//! v0.1 Compiler, 520-Byte Grammar-Constrained Prefix Decoder, Tier 2 Bytecode VM,
//! and Tier 3 AOT Native Compiler for the 64-opcode English DSL / Prefix AST Bytecode ISA.
//!
//! # Quick Examples
//!
//! ## Compile, verify, and run English DSL source
//!
//! ```
//! use prefix_compiler::compile_and_run;
//!
//! let src = r#"
//! fn double_pos xs
//!   xs | keep it > 0 | map it * 2 | sum
//!
//! out double_pos [-3 1 4 0 5]
//! "#;
//!
//! let (_val, stdout) = compile_and_run(src).expect("compile and run");
//! assert_eq!(stdout, vec!["20"]);
//! ```
//!
//! ## Binary `.plbc` serialization and lossless decompilation
//!
//! ```
//! use prefix_compiler::{CompiledModule, compile, decompile, verify_module};
//!
//! let module = compile("fn add_one x\n  x + 1\n").expect("compile");
//! verify_module(&module).expect("520-byte VocabMask verification");
//!
//! let bytes = module.to_bytes();
//! let decoded = CompiledModule::from_bytes(&bytes).expect("decode PLBC");
//! assert_eq!(decoded.tokens, module.tokens);
//!
//! let dsl = decompile(&decoded).expect("decompile");
//! let roundtrip = compile(&dsl).expect("re-compile");
//! assert_eq!(roundtrip.tokens, module.tokens);
//! ```
//!
//! ## Streaming 520-byte `VocabMask` constrained decoding
//!
//! ```
//! use prefix_compiler::{PrefixDecoder, TableBounds, VOCAB_SIZE, VocabMask, compile};
//!
//! let module = compile("say Hello, world!\n").expect("compile");
//! let bounds = TableBounds::from_tables(&module.tables);
//! let mut dec = PrefixDecoder::new_module(bounds);
//!
//! for &tok in &module.tokens {
//!     let mask: VocabMask = dec.allowed_mask();
//!     assert_eq!(VOCAB_SIZE, 4120);
//!     assert_eq!(std::mem::size_of_val(&mask), 520);
//!     dec.feed(tok).expect("token permitted by grammar mask");
//! }
//! assert!(dec.is_complete());
//! ```

pub mod aot;
pub mod ast;
pub mod bench;
pub mod bytecode;
pub mod codec_native;
pub mod compiler;
pub mod decoder;
pub mod decompiler;
pub mod diagnostics;
pub mod docgen;
pub mod ffi;
pub mod fmt_stats;
pub mod intrinsics;
pub mod ir;
pub mod json_util;
pub mod lexer;
pub mod mcp;
pub mod modules;
pub mod net_native;
pub mod opcode;
pub mod parser;
pub mod regex_engine;
#[cfg(feature = "sqlite")]
pub mod sqlite_native;
pub mod test_runner;
#[cfg(feature = "tls")]
pub mod tls_native;
pub mod vocab;
pub mod vm;

pub use aot::{
    AotBuildOptions, AotBuildReport, AotHarnessMode, build_aot_harness_binary, build_native_binary,
    build_native_binary_with_options, build_native_binary_with_report, emit_rust,
    emit_rust_with_harness, emit_rust_with_options,
};
pub use bench::{BenchCaseResult, BenchOptions, BenchReport, run_benchmarks};
pub use compiler::{CompileError, CompileOptions, compile, compile_with_options};
pub use decoder::{DecodeError, PrefixDecoder, TableBounds, verify_expr, verify_module};
pub use decompiler::{DecompileError, decompile, decompile_expr};
pub use diagnostics::{
    Diagnostic, LintOptions, Severity, compile_error_hint, diagnostics_to_json_array, lint_file,
    lint_program, lint_source,
};
pub use docgen::{
    DocQueryResult, INTRINSIC_DOCS, IntrinsicDoc, ProjectOutline, format_doc_query_json,
    format_doc_query_text, format_outline_json, format_outline_text, generate_cheatsheet,
    lookup_intrinsic_doc, outline_path, query_docs, verify_doc_completeness,
};
pub use fmt_stats::{
    FmtFileResult, FmtReport, FnTokenStat, StatsReport, TokenSuggestion, analyze_stats_file,
    analyze_stats_source, format_path, format_plbc_bytes, format_source,
};
pub use intrinsics::std_intrinsic_arity;
pub use ir::{
    CompiledModule, ExternCrate, ExternFn, ExternTable, ExternType, NumFlag, NumValue,
    SidecarTables, SourceMap, Span, Token, TypeSchema,
};
pub use mcp::{handle_json_rpc_message, run_stdio_server, serve_stdio};
pub use modules::{compile_file, compile_file_with_options};
pub use opcode::Opcode;
pub use test_runner::{TestCaseResult, TestOptions, TestSuiteReport, run_tests};
pub use vocab::{VOCAB_SIZE, VocabId, VocabMask};
pub use vm::{
    AllocCounts, FunctionProfile, ProfileReport, StackFrame, Value, Vm, VmError, format_value_diff,
};

/// Compile, grammar-verify, and execute English DSL source code, returning `(return_value, stdout_lines)`.
pub fn compile_and_run(source: &str) -> Result<(Value, Vec<String>), String> {
    let module = compile(source).map_err(|e| e.to_string())?;
    verify_module(&module).map_err(|e| e.to_string())?;
    let mut vm = Vm::new(module).map_err(|e| e.to_string())?;
    let val = vm.run_main().map_err(|e| e.to_string())?;
    Ok((val, vm.stdout))
}
