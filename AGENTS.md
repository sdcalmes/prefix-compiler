# AGENTS.md — Coding Agent Guide for `.plang` & `prefix-compiler`

Concise, token-budgeted instructions for AI coding agents working with `.plang` projects or `prefix-compiler`.

## Recommended `.plang` Workflow

Always prefer structured `--json` CLI output or the built-in MCP server (`prefix-compiler mcp`) over reading raw source files blindly:

1. **Bootstrap syntax & stdlib once (~500 tokens)**:
   ```bash
   prefix-compiler doc --cheatsheet
   prefix-compiler doc <symbol-or-namespace> --json   # e.g. `bytes.`, `fs.stat`, `re.`
   ```
2. **Map the codebase without burning context**:
   ```bash
   prefix-compiler outline <dir-or-file> --json       # exported types, fns, HTTP routes, tests
   ```
3. **Edit & canonically format** (keeps files minimal-token and in-distribution):
   ```bash
   prefix-compiler fmt <file-or-dir> --write
   prefix-compiler fmt <dir> --check                  # CI check
   ```
4. **Verify syntax, gotchas, types, and grammar mask**:
   ```bash
   prefix-compiler check <file.plang> --json --perf
   ```
5. **Run built-in tests (`fn test_*` and `test "..."`)**:
   ```bash
   prefix-compiler test <path> --json                 # add `--aot` for native parity
   ```
6. **Check token density & runtime hotspots**:
   ```bash
   prefix-compiler stats <file.plang> --json          # IR token count, .plbc size, pipe suggestions
   prefix-compiler profile <file.plang> --json        # call counts, timing, allocations
   prefix-compiler bench <path> --compare --json      # VM vs AOT speedup
   ```

## Critical `.plang` Gotchas

- **Indentation**: 2-space blocks, no braces/semicolons, `#` comments.
- **Zero-arg calls**: MUST use `f()` (e.g. `rand()`, `time.now()`, `xs.pop()`).
- **`+` is strictly numeric**: use `"$a$b"` for strings, `concat a b` for lists/bytes.
- **Negative args**: `del ys -1` parses as `(del ys) - 1`; write `del(ys, -1)` or `del ys (-1)`.
- **Nested calls in space/method calls**: `xs.push chr (ord c)` passes 2 args; write `xs.push(chr(ord(c)))`.
- **Closures inside `[...]`**: comma-separate them (`task.all [fn -> a(), fn -> b()]`).
- **Keywords**: `none` (not `null`/`nil`), `ret` (not `return`), `fail` (not `throw`), `out expr` / `say Hello $name!`.
- **Idiomatic minimal-token forms**: pipes `xs | keep it > 0 | map it * 2 | sum`, compound `x += 1`, optional `obj?.k ?? def`, record shorthand `{a b}`, list literals `[1 2 3]`, `.push` / `.pop()`.

## Drop-In MCP Server (`prefix-compiler mcp`)

Zero-dependency stdio JSON-RPC 2.0 server with zero shell-quoting friction. Add to any MCP client config:

```json
{
  "mcpServers": {
    "prefix-compiler": {
      "command": "prefix-compiler",
      "args": ["mcp"]
    }
  }
}
```

Exposed MCP tools:
- `doc` — compact cheatsheet (`cheatsheet: true`) or structured intrinsic lookup (`query`)
- `outline` — compact file/directory interface outline (`path`, `include_private`)
- `check` — parse, static lint (`L001`–`L009`, `perf: true` for `P001`–`P004`), compile, and verify (`path` or inline `source`)
- `run` — execute `.plang` / `.plbc` / inline `source` on Tier 2 VM with `stdin` and `timeout_ms`
- `test` — run `fn test_*` / `test "..."` suites (`path`, `filter`, `timeout_ms`, `aot`)
- `fmt` — canonically format inline `source` or file/dir `path` (`check`, `write`)
- `stats` — exact Prefix IR token count, `.plbc` size, per-function hotspots, and token-reduction suggestions
- `profile` — VM execution profile (`path` or inline `source`, optional `stdin`, `timeout_ms`)

Reusable skill template for agent harnesses: [`docs/skills/plang/SKILL.md`](docs/skills/plang/SKILL.md).

## Contributor Checks (`prefix-compiler` Repo)

- Zero external Rust dependencies in `Cargo.toml` — keep stdlib-only.
- Keep `VOCAB_SIZE = 4120` and `VocabMask::BYTE_SIZE = 520` (65 `u64` words) invariant.
- Run before pushing:
  ```bash
  cargo test
  cargo clippy --all-targets -- -D warnings
  cargo build --release --lib && python3 training/prefix_mask.py
  ```
