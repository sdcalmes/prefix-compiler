# Compiler, 3-Tier Runtime & Constrained Decoding Architecture

`prefix-compiler` is a **zero-dependency pure Rust (`std`-only)** toolchain implementing the v0.1 English DSL ↔ Prefix AST Bytecode ISA, a 520-byte L1-cache constrained-decoding grammar mask, a Tier 2 flat bytecode VM, and a Tier 3 AOT native binary compiler.

---

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    DSL["English DSL (.plang)"] --> Lex["Lexer (src/lexer.rs)"]
    Lex --> Parse["Parser & Desugarer (src/parser.rs)"]
    Parse --> Link["Multi-Module Linker (src/modules.rs)"]
    Link --> Comp["Prefix IR Compiler (src/compiler.rs)"]
    Comp --> IR["CompiledModule / .plbc (src/ir.rs)"]

    IR --> Mask["520-byte VocabMask Verifier (src/decoder.rs)"]
    IR --> Decomp["Bidirectional Decompiler (src/decompiler.rs)"]
    Decomp --> DSL

    IR --> T2["Tier 2: Flat Bytecode Lowerer & VM (src/bytecode.rs, src/vm.rs)"]
    IR --> T3["Tier 3: AOT Native Codegen (src/aot.rs, src/aot_runtime.rs)"]
    T3 --> Rustc["rustc -C opt-level=3"]
    Rustc --> Bin["Standalone Native Binary (ELF / Mach-O)"]

    Mask --> FFI["C-ABI FFI (src/ffi.rs)"]
    FFI --> MLX["Python / MLX Logit Masking (training/prefix_mask.py)"]
```

---

## 2. Frontend & Lossless IR

| Module | Responsibility |
|---|---|
| [`src/lexer.rs`](../src/lexer.rs) | Indentation-sensitive tokenizer (`INDENT`/`DEDENT`), raw text mode for `say`, `$var`/`${expr}` string interpolation chunks, bracket-depth newline suppression |
| [`src/parser.rs`](../src/parser.rs) | Recursive-descent + Pratt expression parser; desugars pipes (`\|`), implicit `it` closures, declarative HTTP routes with hoisted `T:id` schemas, shorthand records, and compound assignments |
| [`src/modules.rs`](../src/modules.rs) | Recursive `use <mod>` loader for sibling `.plang` files, topological linking, diamond-import deduplication, circular import rejection, and `pub fn` / `pub type` visibility enforcement |
| [`src/compiler.rs`](../src/compiler.rs) | Lowers AST into flat prefix [`Token`](../src/ir.rs) stream with De Bruijn local indices (`@d`), parameter slots (`%i`), automatic `<BOX>` insertion for reassigned locals, and interned sidecar tables (`fn`, `str`, `key`, `type`) |
| [`src/decompiler.rs`](../src/decompiler.rs) | Lossless, canonical Prefix IR → English DSL resugaring (restores pipes, `it` lambdas, shorthand records, `if`/`elif`, string interpolation, and declarative HTTP routes) — verified token-for-token on full round-trips |

---

## 3. Constrained Decoding & C-ABI FFI (`VocabMask`)

Every compiled or LLM-generated prefix token stream is validated by [`PrefixDecoder`](../src/decoder.rs) (a pushdown state machine tracking expected operand kind, live parameter arity, live De Bruijn depth, loop nesting for `break`/`continue`, and sidecar table bounds):

- **BitSet size:** `4,120` tokens → `65 × u64` = **520 bytes** (fits in a single L1 cache line group).
- **Speed:** ~250 ns/token end-to-end mask generation (including Python `ctypes` overhead).
- **Eliminated failure classes:** syntax errors, unbalanced delimiters, unbound `%i`/`@d` slots, invalid opcode arities, out-of-range table IDs, and stray `break`/`continue` outside loops are masked out *before* sampling.

### C-ABI Exports ([`src/ffi.rs`](../src/ffi.rs))
- `plang_vocab_size() -> u32` (`4120`)
- `plang_mask_words() -> u32` (`65`)
- `plang_decoder_new(num_user_fns, num_strs, num_keys, num_user_types) -> *mut PrefixDecoder`
- `plang_decoder_allowed_mask(ptr, out_words: *mut u64) -> u32`
- `plang_decoder_feed(ptr, vocab_id: u16) -> i32` (`0` = ok, `-1` = grammar violation)
- `plang_decoder_is_complete(ptr) -> i32` (`1` = valid EOS)
- `plang_decoder_free(ptr)`

Used directly by [`training/prefix_mask.py`](../training/prefix_mask.py) for MLX / PyTorch constrained sampling.

---

## 4. Tier 2 Execution: Flat Bytecode VM ([`src/bytecode.rs`](../src/bytecode.rs), [`src/vm.rs`](../src/vm.rs))

Instead of walking trees at runtime, `Vm::new` lowers the Prefix IR once into a linear flat bytecode array (`Inst` with jump targets, direct local/param offsets, and specialized fast ops):

- **Value representation:** `Rc<str>` strings (zero-copy clones), `Rc<RefCell<Vec<Value>>>` lists, `Rc<RefCell<Record>>` records, and `Rc<RefCell<OrderedDict>>` backed by an inline zero-dep `FxHashMap` for `O(1)` lookup/insert/delete while preserving insertion order.
- **Hot-path optimizations:**
  - Dedicated `param_stack` + `local_stack` with zero heap frame allocation per call.
  - 4-slot linear field-key cache for record `GET_K` / `SET_K`.
  - Hoisted unary closure dispatch (`for_each_unary_hoisted`) inside `keep`, `map`, `find`, `any`, `all`, `sort`, and `group` — avoids allocating a fresh call frame per element.
  - Zero-clone borrows in `sum`, `min`, `max`, `take`, `drop`.
- **Concurrency & Networking:**
  - Multi-threaded HTTP/1.1 keep-alive server (`#53 http.listen`) dispatching into cloned thread-local VM handles sharing atomic state where configured.
  - Zero-dependency HTTP/1.1 client (`#56 http.fetch`) with `Content-Length`, `Transfer-Encoding: chunked`, JSON auto-parse, and socket timeouts.
  - Parallel `#80 task.all` and `#81 task.race` using `std::thread::scope` with cooperative cancellation flags for `time.sleep`.

---

## 5. Tier 3 Execution: AOT Native Compiler ([`src/aot.rs`](../src/aot.rs), [`src/aot_runtime.rs`](../src/aot_runtime.rs))

`prefix-compiler build` lowers any `.plang` project or `.plbc` binary into self-contained Rust source paired with `aot_runtime.rs` and invokes `rustc -C opt-level=3` to emit a standalone native executable (~980 KB ELF/Mach-O, zero external crates, portable across x86_64 and ARM64).

### AOT Optimization Passes
1. **Escape-analyzed `<BOX>` stack unboxing:** Locals reassigned inside a function that are *not* captured by an escaping closure compile to plain Rust stack `let mut v = ...;` variables instead of heap `Rc<RefCell<Val>>`.
2. **Unboxed native `bool` emission:** Comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`), `and`, `or`, `not`, `in`, and `if`/`while` conditions emit native Rust `bool` expressions without boxing into `Val::Bool`.
3. **Defer-free direct `return Ok(...)`:** Functions without active `defer` blocks emit direct Rust `return Ok(...)` on `ret` instead of exception-style `Err(Sig::Ret(...))` unwinding.
4. **Statement-position in-place mutation:** Record/list/dict mutations (`<SET>`, `<SET_K>`, `<SET_I>`, `<PUSH>`) in statement position avoid cloning the mutated value when the result is discarded.
5. **Free-variable-only closure captures & `&Val` parameters:** Closures capture only the outer slots they actually reference, and user functions/closures borrow `&Val` parameters where safe to minimize `Rc` refcount churn.
6. **Unboxed `i64` fast paths:** `min`, `max`, and `sort` run direct integer loops/comparisons when inputs are homogeneous `i64` lists.
7. **Full VM Parity:** Identical `http.listen`, `http.fetch`, parallel `task.all`/`task.race`, `defer` LIFO unwinding, `try`/`catch`, and `#0`–`#99` stdlib semantics across Tier 2 and Tier 3.

---

## 6. CLI Reference ([`src/main.rs`](../src/main.rs))

| Command | Description |
|---|---|
| `prefix-compiler compile <file\|-> [-o <out.plbc>] [--flat] [--bare]` | Compile English DSL (including multi-file `use` imports) to Prefix IR disassembly or binary `.plbc` (`--flat` prints single-line IR; `--bare` omits implicit `#main`) |
| `prefix-compiler build <file.plang\|file.plbc\|-> [-o <out_bin>] [--emit-rs <out.rs>]` | Tier 3 AOT compile to a standalone native binary (optionally emit generated Rust source) |
| `prefix-compiler run <file.plang\|file.plbc\|->` | Compile (if `.plang`), grammar-verify, and execute in the Tier 2 VM |
| `prefix-compiler check <file\|->` | Compile and verify every token against the 520-byte `VocabMask` without executing |
| `prefix-compiler disasm <file.plbc>` | Disassemble a binary `.plbc` file into readable Prefix IR + sidecar tables |
| `prefix-compiler decompile <file.plbc\|file.plang\|->` | Decompile Prefix IR back into canonical resugared English DSL |
| `prefix-compiler trace-mask <file\|->` | Trace the exact allowed token count and 520-byte `VocabMask` state at every token position |
| `prefix-compiler info` | Print vocabulary budget (`4,120` tokens), mask size (`520` bytes), and opcode/intrinsic counts |
