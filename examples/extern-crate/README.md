# Tier 3 AOT Native Rust Crate / FFI Bridge Example (`--cargo` / `extern`)

This example shows how a `.plang` program calls functions from any native Rust crate with **0 new opcodes** and **typed marshaling** across `int`, `flt`, `bool`, `str`, `bytes`, `list<T>`, `rec`, `dict<T>`, and fallible `Result<T, E>` (`-> rec?`).

## Build & Run (Tier 3 AOT Cargo Mode)

```bash
cargo run -- build examples/extern-crate/main.plang --cargo -o /tmp/extern_demo
/tmp/extern_demo
```

Expected output:

```text
5.0
hello
32
30:75
localhost:8080
malformed key=value segment: `bad-segment`
```

You can also inspect the generated Cargo workspace (`Cargo.toml`, `src/main.rs`, `src/aot_runtime.rs`) with `--cargo-dir`:

```bash
cargo run -- build examples/extern-crate/main.plang --cargo --cargo-dir /tmp/extern_proj -o /tmp/extern_demo
```

## VM Behavior

In the Tier 2 bytecode VM (`prefix-compiler run`), calling an `extern fn` without a registered host callback raises a clean catchable fault (`extern fn '...' requires Tier 3 AOT build (--cargo) or Vm::register_extern(...)`). Rust embedders can supply host callbacks directly via `Vm::register_extern("my_native_crate.hypotenuse", |args| ...)`.
