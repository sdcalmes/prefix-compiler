# Prefix Compiler (`v0.1`)

A **zero-dependency Rust** compiler, grammar-constrained prefix decoder, binary bytecode codec (`PLBC`), decompiler, Tier 2 bytecode VM, and Apple Silicon MLX QLoRA training toolkit for the **v0.1 dual-representation language ISA** (human-readable English DSL ↔ flat 64-opcode Prefix AST bytecode).

## Architecture

- **64 Core Opcodes (`0x00`–`0x3F`)** ([`src/opcode.rs`](src/opcode.rs)): Fits cleanly in 6 bits across structure/bindings, control flow/errors, literals/output, strictly numeric arithmetic, comparisons, logic/bitwise, and collections/records/optionals.
- **4,120-Token Vocabulary & 520-Byte L1-Cache Grammar Mask** ([`src/vocab.rs`](src/vocab.rs), [`src/decoder.rs`](src/decoder.rs)): Live `(arity, depth, loop_depth, in_fn)` constrained-decoding `VocabMask` runs in **~247 ns/token** and is exported over C-ABI (`cdylib`) in [`src/ffi.rs`](src/ffi.rs) for Python/MLX logit masking ([`training/prefix_mask.py`](training/prefix_mask.py)).
- **Lossless Bidirectional Decompiler** ([`src/decompiler.rs`](src/decompiler.rs)): Converts Prefix IR / `.plbc` back into idiomatic re-sugared English DSL (`|`, `it`, `?.`, `+=`, `.push`) with exact token-for-token round-trip invariance.
- **Multi-File Static Module Linker** ([`src/modules.rs`](src/modules.rs)): Resolves `use mod` / `use sub.mod` relative to `.plang` files, enforces `pub fn` / `pub type` visibility, deduplicates diamond imports, and detects circular dependencies.
- **Tier 2 Flat Linear Bytecode VM** ([`src/bytecode.rs`](src/bytecode.rs), [`src/vm.rs`](src/vm.rs)):
  - Precomputed jump offsets, direct intrinsic/user-function dispatch, persistent reusable VM stacks (zero heap allocation per call/closure), and zero-allocation O(1) `HashMap`-backed `OrderedDict`.
  - Multi-threaded HTTP/1.1 I/O worker pool with persistent `Connection: keep-alive` support feeding the lock-free VM thread.
- **Standard Library Intrinsics (`#0`–`#127`)** ([`src/intrinsics.rs`](src/intrinsics.rs)): Conversions & math (`int`..`ceil`, `sqrt`, `clamp`), collections/pipes (`keep`..`concat`, `rev`, `keys`, `vals`), strings (`split`..`ends`, `index`, `repeat`), `http`, `json`/`fs`/`env`/`time`, `task.all`/`task.race`, and value utilities (`copy`, `merge`, `zip`, `enum`). User functions always start at `#128`.

## Quick Start

```bash
# Build release binary + C-ABI mask library + all examples
cargo build --release --bins --examples --lib

# Run all 23 integration tests & Clippy
cargo test
cargo clippy --all-targets -- -D warnings

# Run a single-file or multi-module .plang program
cargo run --release -- run examples/multi-module/main.plang

# Compile to compact .plbc binary bytecode, verify grammar, and decompile back to DSL
cargo run --release -- compile examples/web-server/server.plang -o server.plbc
cargo run --release -- check examples/web-server/server.plang
cargo run --release -- decompile server.plbc
```

## Examples & Benchmarks

| Example | Path | Highlights |
|---|---|---|
| REST Web Server | [`examples/web-server/server.plang`](examples/web-server/server.plang) | 6-endpoint CRUD API with `:id:int` & JSON schema validation (341 IR tokens) |
| MiniDocDB | [`examples/docdb/docdb.plang`](examples/docdb/docdb.plang) | Persistent document DB with secondary indexes, query/sort/paginate, `group_by` aggregations, transactional batch rollback, and TTL expiration (1,842 IR tokens, 5.2 KB `.plbc`) |
| Multi-Module App | [`examples/multi-module/main.plang`](examples/multi-module/main.plang) | Diamond imports (`main` → `stats` → `math_ext`), `pub fn`/`pub type` visibility |
| ISA Experiment | [`examples/experiment.rs`](examples/experiment.rs) | Token density, masked information bits, 10k guided vs. unconstrained validity, and mask latency |

### MiniDocDB Benchmark: 10,000 Documents (1.4 MB JSON) + 8 Concurrent Keep-Alive Clients

Reproduce with:
```bash
python3 examples/docdb/benchmark_vs_python.py
python3 examples/docdb/benchmark_large_n.py
```

| Runtime | 10k Cold Load | RSS | 8-Client Throughput | Get p50 | 10k Query | 10k Agg | Artifact Size |
|---|---:|---:|---:|---:|---:|---:|---:|
| **v0.1 PLBC Tier-2 VM** | **26.0 ms** | **11.7 MB** | **4,577 req/s** | **1.45 ms** | 14.7 ms | 14.9 ms | **5.2 KB** (`.plbc`) |
| Native Rust (`--release`) | 27.1 ms | 16.4 MB | 2,505 req/s | 3.01 ms | 1.3 ms | 1.4 ms | 695.7 KB (ELF) |
| Python 3.12 stdlib | 93.6 ms | 25.3 MB | 1,462 req/s | 2.34 ms | 11.9 ms | 6.3 ms | 24.8 KB (`.pyc`) |

> On the 1,842-token MiniDocDB codebase, v0.1 Prefix IR uses **3.31× fewer tokens than Python** (~6,090 BPE) and **4.95× fewer tokens than core Rust** (~9,111 BPE), with **9.73× fewer constrained information bits** than core Rust.

## Fine-Tuning on Apple Silicon (`Qwen3.5-9B-4bit` via MLX)

See [`training/README.md`](training/README.md) for the complete end-to-end guide. Quick start on a 36 GB M3 MacBook Pro:

```bash
# 1. Generate 2,550 compiler- & VM-verified training/eval examples across 17 task families
cargo run --release --example gen_dataset -- --out training/data --count 2550

# 2. Verify the evaluation harness & Rust FFI logit mask
python3 training/eval_model.py --backend gold
python3 training/prefix_mask.py

# 3. Run QLoRA fine-tuning on Apple Silicon (mlx-lm)
bash training/train_mlx.sh
```
