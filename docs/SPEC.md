# v0.1 Language & Prefix AST Bytecode Specification

This document is the canonical reference for the **v0.1 Prefix AST ISA** and its paired human-readable **English DSL**. Both surfaces share one exact, lossless representation: **64 core opcodes** (`0x00`–`0x3F`, 6 bits) plus pre-assigned standard library intrinsics (`#0`–`#127`), with user functions starting at `#128`.

---

## 1. Machine Operand Model & 4,120-Token Vocabulary

The machine IR is a flat prefix token stream accompanied by four sidecar tables (`fn`, `str`, `key`, `type`) and an optional debug source map. Every opcode consumes a fixed number of prefix operands except variadic forms, which carry an explicit `<ARITY:n>` token immediately after the opcode.

| Token Class | Syntax | Vocab ID Range | Count | Purpose |
|---|---|---|---|---|
| Core opcodes | `<OP>` | `0..64` | 64 | Fixed-arity & variadic prefix instructions (`0x00`–`0x3F`) |
| Param slots | `%i` | `64..96` | 32 | Enclosing `<DEF>` parameters (`%0`–`%31`, bounds-checked against arity) |
| De Bruijn locals | `@d` | `96..128` | 32 | Lexical bindings (`@0` = innermost `<LET>`, `<BOX>`, `<FN>`, `<FOR>`, or `<TRY>`) |
| Explicit arities | `<ARITY:n>` | `128..160` | 32 | Operand/entry count (`0`–`31`) for variadic opcodes |
| Small ints | `0`–`999` | `160..1160` | 1,000 | Single-token integers (indices, counts, HTTP status codes `200`, `201`, `400`, `404`) |
| Std intrinsics | `#0`–`#127` | `1160..1288` | 128 | Fixed standard library slots (zero sidecar declaration overhead) |
| User function IDs | `#128`–`#1151` | `1288..2312` | 1,024 | User symbol table slots (`#128 + idx`) |
| String table IDs | `S:0`–`S:1023` | `2312..3336` | 1,024 | Interned UTF-8 string literals |
| Field key IDs | `K:0`–`K:511` | `3336..3848` | 512 | Interned record field names (kept separate from `S:id` for fast field dispatch) |
| Type / schema IDs | `T:0`–`T:255` | `3848..4104` | 256 | Built-in types (`T:0`–`T:15`) + user record/route schemas (`T:16`–`T:255`) |
| Meta / pattern tokens | `_`, flags, `<EXT>` | `4104..4120` | 16 | `<MATCH>` wildcard `_`, `<NUM>` sign/float/exp flags, table-overflow escape `<EXT>` |

- **Total vocabulary size:** `VOCAB_SIZE = 4,120` tokens (30–50× smaller than a 128k–200k BPE vocabulary).
- **Constrained-decoding BitSet mask (`VocabMask`):** `65 × u64 = 520 bytes` (< 1 KB), fitting cleanly in L1 cache and computing exact allowed next tokens in ~250 ns/token.

### Base-1000 Numeric Chunking (`<NUM>`)
Integers in `0..=999` encode as a single `SmallInt` token. Negative integers, integers `>= 1000`, and `f64` floats encode via `<NUM>`:
- `<NUM> <INT_POS|INT_NEG> <ARITY:n> c_0 ... c_{n-1}` — base-1000 chunks (most significant first)
- `<NUM> <FLOAT_POS|FLOAT_NEG> <ARITY:int_n> i_0... <ARITY:frac_n> f_0...` — integer and fractional base-1000 chunks
- `<NUM> <EXP_POS|EXP_NEG> ...` — scientific-notation floats

### Table-Overflow Escape (`<EXT>`, Vocab ID `4111`)
`VOCAB_SIZE = 4,120` and the 520-byte `VocabMask` remain fixed even for programs exceeding the v0.1 direct table ranges (`1,024` user functions, `1,024` strings, `512` keys, `240` user types, `32` simultaneous lexical locals). IDs inside the direct ranges always emit their single-token fast path; IDs beyond the direct range emit a fixed 4-token `<EXT>` sequence:

```text
<EXT>  <class: SmallInt(0..=4)>  <hi: SmallInt(0..=65)>  <lo: SmallInt(0..=999)>
```

| `class` | Table / Slot | Direct Single-Token Range | `<EXT>` Overflow Range | Resolved ID |
|---|---|---|---|---|
| `0` | User function (`#fn`) | `#128`–`#1151` (`1,024` entries) | `#1152`–`#65535` | `hi * 1000 + lo` |
| `1` | String literal (`S:id`) | `S:0`–`S:1023` (`1,024` entries) | `S:1024`–`S:65535` | `hi * 1000 + lo` |
| `2` | Field key (`K:id`) | `K:0`–`K:511` (`512` entries) | `K:512`–`K:65535` | `hi * 1000 + lo` |
| `3` | Type schema (`T:id`) | `T:16`–`T:255` (`240` user entries) | `T:256`–`T:65535` | `hi * 1000 + lo` |
| `4` | De Bruijn local (`@d`) | `@0`–`@31` (`32` live slots) | `@32`–`@255` (`MAX_EXT_LOCALS = 255`) | `hi * 1000 + lo` |

`PrefixDecoder` enforces exact sidecar table and lexical local-depth bounds during constrained decoding: `<EXT>` is only permitted in a slot when that slot overflows its direct range (e.g., `local_depth > 32` for `class = 4`), and `<class>`, `<hi>`, and `<lo>` are masked so only strictly in-bounds overflow IDs can be sampled. In addition, the compiler closes dead-local prefixes inside `<SEQ>` blocks once a local is never referenced again, reusing `@0`–`@31` slots with zero `<EXT>` tokens for sequential multi-phase functions.

---

## 2. Core Instruction Set (64 Opcodes)

### A. Structure, Bindings & Mutation (12)

| Hex | Machine Form & Arity | English DSL | Semantics |
|---|---|---|---|
| `0x00` | `<USE> #mod` | `use mod` | Register imported module namespace |
| `0x01` | `<EXPORT> #sym` | `pub fn` / `pub type` | Export function or type from current module |
| `0x02` | `<TYPE> T:id <ARITY:n> K:0 T:0 ...` | `type Name {a: int b: str}` | Declare record/route schema (`n` key–type pairs) |
| `0x03` | `<DEF> #fn <ARITY:n> body` | `fn name p0 ...` | Named function; `#main` auto-runs as entry point |
| `0x04` | `<FN> <ARITY:n> body` | `fn p0 -> expr` | Anonymous closure; params push onto `@d` stack (`@0` = last param) |
| `0x05` | `<LET> val body` | `x = val` | Immutable lexical binding (`val` at depth `d`, `body` at `d + 1`) |
| `0x06` | `<BOX> val body` | *(inserted by compiler)* | Heap-boxed mutable local when a variable is reassigned |
| `0x07` | `<SET> ref val` | `x = val` | Reassign a `<BOX>` slot (compound `+=`, `-=`, `*=` desugar here) |
| `0x08` | `<SET_K> obj K:id val` | `obj.k = val` | Mutate field on a heap-allocated record in place |
| `0x09` | `<SET_I> col idx val` | `col[idx] = val` | Mutate list index or dict entry in place |
| `0x0A` | `<SEQ> <ARITY:n> e0 ...` | *(newline block)* | Evaluate expressions sequentially; yield the last (`e_{n-1}`) |
| `0x0B` | `<CALL> target <ARITY:n> a0 ...` | `f a b` / `f(a, b)` | Call function ID `#fn` or closure expression with `n` args |

> **Implicit `#main`:** Top-level scripts without an explicit `fn main` compile into an implicit `<DEF> #main <ARITY:0> ...` (unless `--bare` is passed). Records, lists, and dicts are heap references, so mutating `store.next_id` or calling `store.items.push v` works without boxing `store`.

### B. Control Flow & Errors (10)

| Hex | Machine Form & Arity | English DSL | Semantics |
|---|---|---|---|
| `0x0C` | `<IF> cond then else` | `if` / `elif` / `else` | Branch on truthiness (`elif` nests; omitted `else` emits `<NONE>`) |
| `0x0D` | `<MATCH> val <ARITY:n> p0 b0 ...` | `match x` (`pat -> body`) | `n` `(pattern, body)` arms; `p` is literal, `T:id`, or `_` wildcard |
| `0x0E` | `<FOR> iter body` | `for x in iter` | Iterate list, range, string, or dict keys; element bound as `@0` |
| `0x0F` | `<WHILE> cond body` | `while cond` | Repeat `body` while `cond` is truthy |
| `0x10` | `<BREAK>` | `break` | Exit innermost loop |
| `0x11` | `<CONT>` | `continue` | Jump to next iteration of innermost loop |
| `0x12` | `<RET> expr` | `ret expr` | Early return from enclosing `<DEF>` / `<FN>` (tail drops `ret`) |
| `0x13` | `<TRY> body handler` | `try ... catch e ...` | Catch runtime faults; fault value bound as `@0` in `handler` |
| `0x14` | `<THROW> expr` | `fail expr` | Propagate runtime fault to nearest `<TRY>` or HTTP 500 boundary |
| `0x15` | `<DEFER> body` | `defer expr` | Execute cleanup in LIFO order on exit from enclosing scope (including `ret` and `fail`) |

### C. Literals & Direct Output (7)

| Hex | Machine Form & Arity | English DSL | Semantics |
|---|---|---|---|
| `0x16` | `<NONE>` | `none` | Absent value / empty optional |
| `0x17` | `<TRUE>` | `true` | Boolean true |
| `0x18` | `<FALSE>` | `false` | Boolean false |
| `0x19` | `<NUM> payload` | `1024`, `-5`, `0.85` | Large `i64`, negative `i64`, or `f64` payload |
| `0x1A` | `<STR_CAT> <ARITY:n> p0 ...` | `"$a has ${b + 1}"` | Coerce and concatenate `n` parts into one UTF-8 string |
| `0x1B` | `<SAY> expr` | `say Hello, world!` | Print string line to stdout (`say` enters raw text mode until EOL) |
| `0x1C` | `<OUT> expr` | `out 2 + 2` | Evaluate expression and print formatted value to stdout |

### D. Arithmetic (8) — Strictly Numeric

| Hex | Machine Form & Arity | English DSL | Semantics |
|---|---|---|---|
| `0x1D` | `<ADD> a b` | `a + b` | Numeric addition (**rejects strings** — use interpolation / `<STR_CAT>`) |
| `0x1E` | `<SUB> a b` | `a - b` | Numeric subtraction |
| `0x1F` | `<MUL> a b` | `a * b` | Numeric multiplication |
| `0x20` | `<DIV> a b` | `a / b` | Floating-point division (`f64`) |
| `0x21` | `<IDIV> a b` | `a // b` | Truncating integer division (`i64`) |
| `0x22` | `<MOD> a b` | `a % b` | Remainder / modulo |
| `0x23` | `<POW> a b` | `a ** b` | Exponentiation |
| `0x24` | `<NEG> a` | `-a` | Unary negation |

### E. Comparison (6)

| Hex | Machine Form & Arity | English DSL | Semantics |
|---|---|---|---|
| `0x25` | `<EQ> a b` | `a == b` | Structural equality |
| `0x26` | `<NEQ> a b` | `a != b` | Structural inequality |
| `0x27` | `<LT> a b` | `a < b` | Less than |
| `0x28` | `<LTE> a b` | `a <= b` | Less than or equal |
| `0x29` | `<GT> a b` | `a > b` | Greater than |
| `0x2A` | `<GTE> a b` | `a >= b` | Greater than or equal |

### F. Logic & Bitwise (9)

| Hex | Machine Form & Arity | English DSL | Semantics |
|---|---|---|---|
| `0x2B` | `<AND> a b` | `a and b` | Short-circuit logical AND |
| `0x2C` | `<OR> a b` | `a or b` | Short-circuit logical OR |
| `0x2D` | `<NOT> a` | `not a` | Logical negation |
| `0x2E` | `<BAND> a b` | `a band b` | Bitwise AND |
| `0x2F` | `<BOR> a b` | `a bor b` | Bitwise OR (leaves `\|` free for pipelines) |
| `0x30` | `<BXOR> a b` | `a bxor b` | Bitwise XOR |
| `0x31` | `<BNOT> a` | `bnot a` | Bitwise NOT |
| `0x32` | `<SHL> a b` | `a shl b` | Bitwise shift left |
| `0x33` | `<SHR> a b` | `a shr b` | Bitwise shift right |

### G. Collections, Records & Optionals (12)

| Hex | Machine Form & Arity | English DSL | Semantics |
|---|---|---|---|
| `0x34` | `<LIST> <ARITY:n> e0 ...` | `[a b c]` | Construct mutable dynamic list |
| `0x35` | `<REC> <ARITY:n> K:0 e0 ...` | `{a: 1 b: 2}` | Construct record (`n` key–value pairs; shorthand `{a}` desugars to `{a: a}`) |
| `0x36` | `<DICT> <ARITY:n> k0 v0 ...` | `dict{"k": v}` | Construct insertion-ordered hash map with arbitrary runtime keys |
| `0x37` | `<RANGE> start end` | `0..n` | Half-open integer range `[start, end)` |
| `0x38` | `<GET_K> obj K:id` | `obj.k` | Static record field lookup |
| `0x39` | `<GET_I> col idx` | `col[idx]` | Dynamic list index or dict lookup (`none` if out of bounds / missing) |
| `0x3A` | `<OPT_GET> obj K:id` | `obj?.k` | Null-safe field read (returns `none` if `obj == none` or key absent) |
| `0x3B` | `<COALESCE> lhs rhs` | `a ?? b` | Short-circuit default if `lhs == none` |
| `0x3C` | `<LEN> col` | `len col` | Element, character, or entry count |
| `0x3D` | `<HAS> item col` | `x in col` | Membership test (list element, dict key, record field, or substring) |
| `0x3E` | `<PUSH> list val` | `xs.push v` | Append element to mutable list |
| `0x3F` | `<SLICE> col start end` | `xs[a..b]` | Sub-list or UTF-8 character substring slice |

---

## 3. English DSL Syntax & Desugaring Sugar

The English DSL uses **2-space indentation** for blocks (no braces or semicolons) and compiles every construct down to the 64 core opcodes above with zero extra machine opcodes:

- **Pipe operator (`|`):**
  - `xs | f arg` lowers to `<CALL> f <ARITY:2> xs arg`.
  - When the RHS mentions `it`, it automatically wraps in `<FN> <ARITY:1>` with `it` bound to `@0`:
    `items | find it.id == id` → `<CALL> #18 <ARITY:2> items <FN> <ARITY:1> <EQ> <GET_K> @0 K:id id`.
- **Juxtaposed & parenthesized calls:**
  - Both `f a b` and `f(a, b)` are valid; zero-arg calls use `f()`.
  - Inside `[...]`, newlines are suppressed by bracket depth, so **comma-separate juxtaposed closure elements**:
    ```
    task.all [
      fn -> compute_a(),
      fn -> compute_b()
    ]
    ```
- **Declarative HTTP routes:**
  - `get "/items/:id:int" req`, `post "/items" {name: str} req`, `put`, `patch`, `del` lower into `#49`–`#52` / `#57` calls carrying a hoisted `T:id` validator schema that automatically returns `400` (invalid path param) or `422` (missing/mismatched JSON field) before entering the handler closure.
  - Request bodies are auto-parsed into `req.json` only when `Content-Type` is `application/json` (or `*+json`) or when the matched route declares a typed JSON body schema; `multipart/form-data` bodies are auto-parsed into `req.multipart` (`{parts, fields, files}`); query strings are pre-parsed into `req.query_params` (`dict<str, str>`); raw `req.body` and `req.bytes` are always preserved intact.
- **Literals, discard binders, shorthand records & compound assignments:**
  - Numeric literals support hex (`0xFF`), binary (`0b1010_0101`), and `_` digit separators (`1_000_000`, `1_000.25`) — lowering to the exact same `SmallInt` / `<NUM>` IR tokens.
  - Bare `_` is accepted as a discard binder in `for _ in 0..n`, `_ = expr`, `catch _`, and function/closure parameters without triggering unused-variable warnings.
  - `{id name done: false}` expands to `{id: id name: name done: false}`, and non-field-name space-call arguments work inside record values (`{plane: bytes.new 0}`).
  - `x += 1`, `obj.k += 1`, `col[i] -= 1` desugar to `<SET>`, `<SET_K>`, `<SET_I>`.
- **String interpolation & `say`:**
  - `"$name has ${n + 1}"` lowers to `<STR_CAT> <ARITY:3> name S:" has " <ADD> n 1`.
  - `say Hello, $name!` enters raw text mode until EOL and supports `$var` / `${expr}` interpolation.
- **Module-level immutable constants (`const` / `pub const`):**
  - `const NAME = expr` and `pub const NAME = expr` declare immutable module-level bindings evaluated once at program startup and read in O(1) across functions and imported modules (0 new IR opcodes; lowers to cached `__const$` zero-arg `<DEF>`s).
- **Multi-file modules (`use` / `pub`):**
  - `use math_ext` loads sibling `math_ext.plang` (relative to the importing file), detects circular imports, and enforces visibility: only `pub fn`, `pub type`, and `pub const` declarations are callable/accessible via `math_ext.<sym>`. Private `fn` and `const` declarations remain module-local.
- **Tier 3 AOT native Rust crates (`extern crate` / `extern fn`, 0 new opcodes):**
  - Declare external Cargo dependencies and typed Rust entry points directly in `.plang`:
    ```
    extern crate my_crate {path: "./my_crate"}
    extern crate serde_json {version: "1.0", features: ["std"]}
    extern fn my_crate.hypotenuse(a: flt, b: flt) -> flt
    extern fn my_crate.parse_kv(line: str) -> rec? as "my_crate::parse_kv_line"
    ```
  - Supported marshaled types: `int` (`i64`), `flt` (`f64`), `bool`, `str` (`&str` / `String`), `bytes` (`&[u8]` / `Vec<u8>`), `list<int>` (`&[i64]` / `Vec<i64>`), `list<flt>`, `list<str>` / `list`, `rec` (`BTreeMap<String, String>`), `dict` / `dict<str>` (`HashMap<String, String>`), `dict<int>`, `dict<flt>`, `none`, and trailing `?` for `Result<T, E>` (automatically mapped to a catchable `.plang` fault).
  - Default `prefix-compiler build` stays single-file zero-dependency `rustc -O`; passing `--cargo` (or declaring `extern crate`) generates `Cargo.toml` + `src/main.rs` + `src/aot_runtime.rs` and builds via `cargo build --release`. Pass `--tls`, `--sqlite`, or `--full` to opt into native OpenSSL TLS and embedded SQLite.
  - In the Tier 2 VM, calling an `extern fn` invokes a host callback registered via `Vm::register_extern(name, cb)` or raises a clean catchable fault if unregistered.

---

## 4. Binary Bytecode Format (`.plbc`)

Compiled modules serialize via [`CompiledModule::to_bytes`](../src/ir.rs) into a compact binary stream:

```text
[Magic: "PLBC" (4 bytes)] [Version: 0x00 0x01 (2 bytes)]
[fn table:   varint count, (varint len + UTF-8 bytes)*]
[str table:  varint count, (varint len + UTF-8 bytes)*]
[key table:  varint count, (varint len + UTF-8 bytes)*]
[type table: varint count, (varint len + UTF-8 bytes, varint fields, (varint key_id, varint type_id)*)*]
[tokens:     varint count, encoded Token stream...]
[optional EXTN section (omitted when no externs): "EXTN", crate specs..., extern fn signatures...]
```

All integers use unsigned LEB128 varints. For example, the entire 11-endpoint MiniDocDB database server ([`examples/docdb/docdb.plang`](../examples/docdb/docdb.plang)) compiles to **1,901 tokens / 5.3 KB `.plbc`**.

---

## 5. Canonical Side-by-Side Examples

### Hello World (2 machine tokens)
```text
# English DSL
say Hello, world!

# Machine IR (S:0="Hello, world!")
<SAY> S:0
```

### Collection Pipeline (`find_item` — 12 machine tokens)
```text
# English DSL
fn find_item items id
  items | find it.id == id

# Machine IR (K:0="id", #128=find_item)
<DEF> #128 <ARITY:2>
  <CALL> #18 <ARITY:2> %0
    <FN> <ARITY:1>
      <EQ> <GET_K> @0 K:0 %1
```

### Stateful Handler (`post_item` — 50 machine tokens)
```text
# English DSL
fn post_item store req
  name = req.json?.name
  if not name
    ret http.err 400 "missing name"
  item = {id: store.next_id name}
  store.next_id += 1
  store.items.push item
  http.send 201 item

# Machine IR
<DEF> #129 <ARITY:2>
  <LET> <OPT_GET> <GET_K> %1 K:2 K:1
    <SEQ> <ARITY:2>
      <IF> <NOT> @0
        <RET> <CALL> #55 <ARITY:2> 400 S:0
        <NONE>
      <LET> <REC> <ARITY:2> K:0 <GET_K> %0 K:3 K:1 @0
        <SEQ> <ARITY:3>
          <SET_K> %0 K:3 <ADD> <GET_K> %0 K:3 1
          <PUSH> <GET_K> %0 K:4 @0
          <CALL> #54 <ARITY:2> 201 @0
```
