//! v0.1 Compiler, Grammar-Constrained Prefix Decoder, and VM
//! for the 64-opcode English DSL / Prefix AST Bytecode ISA.

pub mod aot;
pub mod ast;
pub mod bytecode;
pub mod compiler;
pub mod decoder;
pub mod decompiler;
pub mod ffi;
pub mod intrinsics;
pub mod ir;
pub mod lexer;
pub mod modules;
pub mod opcode;
pub mod parser;
pub mod vocab;
pub mod vm;

pub use aot::{build_native_binary, emit_rust};
pub use compiler::{CompileError, CompileOptions, compile, compile_with_options};
pub use decoder::{DecodeError, PrefixDecoder, TableBounds, verify_expr, verify_module};
pub use decompiler::{DecompileError, decompile, decompile_expr};
pub use ir::{CompiledModule, NumFlag, NumValue, SidecarTables, SourceMap, Span, Token, TypeSchema};
pub use modules::{compile_file, compile_file_with_options};
pub use opcode::Opcode;
pub use vocab::{VOCAB_SIZE, VocabId, VocabMask};
pub use vm::{Value, Vm, VmError};

/// Compile, grammar-verify, and execute English DSL source code, returning `(return_value, stdout_lines)`.
pub fn compile_and_run(source: &str) -> Result<(Value, Vec<String>), String> {
    let module = compile(source).map_err(|e| e.to_string())?;
    verify_module(&module).map_err(|e| e.to_string())?;
    let mut vm = Vm::new(module).map_err(|e| e.to_string())?;
    let val = vm.run_main().map_err(|e| e.to_string())?;
    Ok((val, vm.stdout))
}
