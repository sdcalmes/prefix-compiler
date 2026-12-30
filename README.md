# Prefix Compiler (`v0.1`)

A **zero-dependency Rust** compiler, grammar-constrained prefix decoder, binary bytecode codec (`PLBC`), decompiler, Tier 2 bytecode VM, **Tier 3 AOT native compiler** (`rustc -O`), and Apple Silicon MLX QLoRA training toolkit for the **v0.1 dual-representation language ISA** (human-readable English DSL ↔ flat 64-opcode Prefix AST bytecode).

## Architecture

- **64 Core Opcodes (`0x00`–`0x3F`)** ([`src/opcode.rs`](src/opcode.rs)): Fits cleanly in 6 bits across structure/bindings, control flow/errors, literals/output, strictly numeric arithmetic, comparisons, logic/bitwise, and collections/records/optionals.
- **4,120-Token Vocabulary & 520-Byte L1-Cache Grammar + Arity Mask** ([`src/vocab.rs`](src/vocab.rs), [`src/decoder.rs`](src/decoder.rs)): Live `(arity, depth, loop_depth, in_fn)` + arity-aware `<CALL> #id <ARITY:n>` constrained-decoding `VocabMask` runs in **~247 ns/token** and is exported over C-ABI (`cdylib`) in [`src/ffi.rs`](src/ffi.rs) for Python/MLX logit masking ([`training/prefix_mask.py`](training/prefix_mask.py)).
- **Lossless Bidirectional Decompiler & Canonical Formatter** ([`src/decompiler.rs`](src/decompiler.rs), [`src/fmt_stats.rs`](src/fmt_stats.rs)): Converts Prefix IR / `.plbc` back into idiomatic re-sugared English DSL (`|`, `it`, `?.`, `+=`, `.push`, `.pop()`), normalizes repositories via `fmt`, and reports Prefix IR token density + reduction hints via `stats`.
- **Agent Tooling & Zero-Dep Stdio MCP Server** ([`src/mcp.rs`](src/mcp.rs), [`AGENTS.md`](AGENTS.md), [`docs/skills/plang/SKILL.md`](docs/skills/plang/SKILL.md)): Built-in `check --json`, `doc --cheatsheet`, `outline`, `test`, `profile`, `bench`, `fmt`, `stats`, and `prefix-compiler mcp` JSON-RPC 2.0 server for frontier coding agents.
- **Multi-File Static Module Linker** ([`src/modules.rs`](src/modules.rs)): Resolves `use mod` / `use sub.mod` relative to `.plang` files, enforces `pub fn` / `pub type` visibility, deduplicates diamond imports, and detects circular dependencies.
- **Tier 2 Flat Linear Bytecode VM** ([`src/bytecode.rs`](src/bytecode.rs), [`src/vm.rs`](src/vm.rs)):
  - Precomputed jump offsets, direct intrinsic/user-function dispatch, persistent reusable VM stacks (`Rc<str>`, `FxHashMap`-backed `OrderedDict`, 4-slot `Rc::ptr_eq` key cache), and hoisted pipe closures.
  - Multi-threaded HTTP/1.1 I/O worker pool with persistent `Connection: keep-alive` support feeding the lock-free VM thread.
- **Tier 3 AOT Native Compiler** ([`src/aot.rs`](src/aot.rs), [`src/aot_runtime.rs`](src/aot_runtime.rs)):
  - Lowers any verified `.plang` or `.plbc` module directly into standalone zero-dependency Rust (`#[inline]` `&Val` native functions, escape-analyzed stack unboxing for non-escaping `<BOX>` locals, unboxed native `bool` control flow, direct `return Ok(...)` on defer-free functions, in-place `x += n` / `obj.k += n`, fused `obj.field[idx]`, `obj.list.push`, and `drop | take`, free-variable-only closure captures, `&Val` closure params, and unboxed `i64` fast paths for `min`/`max`/`sort`) and compiles via `rustc -O` into a compact standalone executable (`~984 KB` ELF for MiniDocDB).
- **Standard Library Intrinsics (`#0`–`#127`)** ([`src/intrinsics.rs`](src/intrinsics.rs)): Conversions & math (`int`..`ceil`, `sqrt`, `clamp`), collections/pipes (`keep`..`concat`, `rev`, `keys`, `vals`), strings (`split`..`ends`, `index`, `repeat`), HTTP server (`http.get`..`http.listen`) + zero-dep HTTP/1.1 client (`#56 http.fetch` with methods, headers, auto-JSON, chunked transfer decoding, and timeouts), `json`/`fs`/`env`/`time`, real parallel OS-thread structured concurrency (`#80 task.all`, `#81 task.race` via `std::thread::scope` with cooperative cancellation across both VM & AOT), and value utilities (`copy`, `merge`, `zip`, `enum`). User functions always start at `#128`.

## Documentation

| Document | Contents |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Token-budgeted coding-agent onboarding guide, `.plang` workflow, gotchas, and MCP server setup (see also [`docs/skills/plang/SKILL.md`](docs/skills/plang/SKILL.md)) |
| [`docs/SPEC.md`](docs/SPEC.md) | Complete v0.1 Language & 64-Opcode Prefix AST ISA specification, 4,120-token vocabulary layout, English DSL desugaring rules, `.plbc` binary format, and canonical side-by-side examples |
| [`docs/STDLIB.md`](docs/STDLIB.md) | Full reference for all `#0`–`#99` standard library intrinsics (including `http.fetch`, `task.all`/`task.race`, `json`/`fs`/`env`/`time`) and `T:0`–`T:9` built-in types |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 3-tier execution pipeline, multi-module linker, 520-byte `VocabMask` C-ABI FFI, Tier 2 VM & Tier 3 AOT optimization passes, and full CLI reference |
| [`training/README.md`](training/README.md) | End-to-end Apple Silicon MLX QLoRA training & compiler-verified evaluation guide (29 task families, 5,800 globally unique verified samples including multi-file projects) |

## Quick Start

```bash
# Build release binary + C-ABI mask library + all examples
cargo build --release --bins --examples --lib

# Run all integration tests & Clippy
cargo test
cargo clippy --all-targets -- -D warnings

# Run a single-file or multi-module .plang program on the Tier 2 VM
cargo run --release -- run examples/multi-module/main.plang

# Compile to compact .plbc binary bytecode, verify grammar, format, and inspect token stats
cargo run --release -- compile examples/web-server/server.plang -o server.plbc
cargo run --release -- check examples/web-server/server.plang --json
cargo run --release -- fmt examples/web-server/server.plang --check
cargo run --release -- stats examples/web-server/server.plang --json
cargo run --release -- decompile server.plbc

# Start the zero-dependency stdio MCP server for coding agents
cargo run --release -- mcp

# Tier 3 AOT: compile .plang or .plbc into a standalone native executable (optional --emit-rs)
cargo run --release -- build examples/docdb/docdb.plang -o docdb
./docdb
```

## Examples & Benchmarks

| Example | Path | Highlights |
|---|---|---|
| REST Web Server | [`examples/web-server/server.plang`](examples/web-server/server.plang) | 6-endpoint CRUD API with `:id:int` & JSON schema validation (341 IR tokens) |
| MiniDocDB | [`examples/docdb/docdb.plang`](examples/docdb/docdb.plang) | Persistent document DB with secondary indexes, query/sort/paginate, `group_by` aggregations, transactional batch rollback, and TTL expiration (1,901 IR tokens, 5.3 KB `.plbc`, 984 KB AOT ELF) |
| Multi-Module App | [`examples/multi-module/main.plang`](examples/multi-module/main.plang) | Diamond imports (`main` → `stats` → `math_ext`), `pub fn`/`pub type` visibility |
| JPEG Thumbnailer *(Experiment)* | [`examples/jpeg-thumbnailer/README.md`](examples/jpeg-thumbnailer/README.md) | Experimental zero-dependency pure-`.plang` Baseline JPEG decoder, anti-aliased resizer, JFIF encoder, and HTTP thumbnail server stress-test (8,187 IR tokens, 21.3 KB `.plbc`; findings tracked in #26–#33) |
| ISA Experiment | [`examples/experiment.rs`](examples/experiment.rs) | Token density, masked information bits, 10k guided vs. unconstrained validity, and mask latency |

### MiniDocDB Benchmark: 10,000 Documents (1.4 MB JSON) + 8 Concurrent Keep-Alive Clients

Reproduce with:
```bash
python3 examples/docdb/benchmark_vs_python.py
python3 examples/docdb/benchmark_large_n.py
```

| Runtime | 10k Cold Load | RSS | 8-Client Throughput | Get p50 | 10k Query | 10k Agg | Artifact Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| **v0.1 AOT Native** | **25.0 ms** | **10.7 MB** | **4,367 req/s** | **1.52 ms** | **2.6 ms** | **2.0 ms** | **984 KB** (ELF) |
| **v0.1 PLBC Tier-2 VM** | 26.8 ms | 11.5 MB | 4,454 req/s | 1.45 ms | 11.0 ms | 11.0 ms | **5.3 KB** (`.plbc`) |
| Hand-Written Rust (`--release`) | 29.9 ms | 16.4 MB | 2,347 req/s | 3.19 ms | 1.3 ms | 1.4 ms | 681 KB (ELF) |
| Python 3.12 stdlib | 94.2 ms | 25.3 MB | 1,164 req/s | 2.75 ms | 12.3 ms | 7.2 ms | 24.8 KB (`.pyc`) |

> On the MiniDocDB codebase, v0.1 Prefix IR uses **3.2× fewer tokens than Python** (~6,090 BPE) and **4.8× fewer tokens than core Rust** (~9,111 BPE), with **9.4× fewer constrained information bits** than core Rust — and compiles via `prefix-compiler build` into a standalone 984 KB native binary that outperforms Python across every metric (**3.8× faster load, 2.4× less RAM, 3.8× higher concurrent throughput, 4.7× faster 10k queries, and 3.6× faster 10k aggregations**, landing within **1.4×** of hand-written statically-typed Rust on 10k aggregations).

## Fine-Tuning on Apple Silicon (`Qwen3.5-4B` / `9B` via MLX)

See [`training/README.md`](training/README.md) for the complete end-to-end guide. Quick start on Apple Silicon (16–36 GB):

```bash
# 1. Generate 8,600 globally unique, compiler- & VM-verified examples across 43 task families (including multi-file projects)
cargo run --release --example gen_dataset -- --out training/data --count 8600

# 2. Verify the evaluation harness & Rust FFI logit mask
python3 training/eval_model.py --backend gold
python3 training/prefix_mask.py

# 3. Run smoke test, then QLoRA fine-tuning on Apple Silicon (mlx-lm)
./training/train_mlx.sh --smoke
SKIP_GEN=1 ./training/train_mlx.sh
```
