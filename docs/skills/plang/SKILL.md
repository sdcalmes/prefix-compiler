---
name: plang
description: Write, lint, format, test, optimize, and run `.plang` code using `prefix-compiler` CLI or MCP tools with minimal context tokens and high Pass@1 accuracy.
---

# `.plang` Coding Skill

Use this workflow whenever creating, editing, debugging, or optimizing `.plang` files.

## 1. Fast Context Loading (Low Token Budget)

- Run `prefix-compiler doc --cheatsheet` (or MCP `doc` with `{"cheatsheet": true}`) once per session for full syntax + stdlib IDs in ~500 tokens.
- Look up exact signatures/return shapes with `prefix-compiler doc <symbol|namespace.> --json` (e.g. `fs.stat`, `bytes.`, `re.`).
- Map multi-file projects with `prefix-compiler outline <dir> --json` before reading full files.

## 2. Edit → Format → Check → Test → Optimize Loop

1. **Edit** `.plang` using minimal-token idiomatic constructs:
   - Prefer pipes (`xs | keep it > 0 | map it * 2 | sum`) over imperative `for` + `if` + `.push` loops.
   - Prefer `+=`/`-=`, `?.`/`??`, shorthand records `{a b}`, space-separated lists `[1 2 3]`, `.push`, and `.pop()`.
2. **Format canonically**:
   - `prefix-compiler fmt <path> --write` (or MCP `fmt`).
3. **Static check & grammar verification**:
   - `prefix-compiler check <file> --json --perf` (or MCP `check`).
   - Fix all `error` diagnostics and pay close attention to gotcha warnings (`L001`–`L009`) and perf warnings (`P001`–`P004`).
4. **Run tests & scripts**:
   - `prefix-compiler test <path> --json` (add `--aot` to verify Tier 3 native parity).
   - `prefix-compiler run <file> --json` (or MCP `run` with `source`, `stdin`, `timeout_ms`).
5. **Measure token density & performance**:
   - `prefix-compiler stats <file> --json` to inspect Prefix IR token count, `.plbc` size, and loop-to-pipe suggestions.
   - `prefix-compiler profile <file> --json` to locate hot functions and allocations.

## 3. High-Impact `.plang` Gotchas

| Pitfall | Wrong | Right |
|---|---|---|
| String concatenation (`+` is numeric only) | `"a" + "b"` | `"$a$b"` |
| List/bytes concatenation | `xs + ys` | `concat xs ys` |
| Negative argument in space-call | `del ys -1` | `del(ys, -1)` or `del ys (-1)` |
| Nested call in method/space-call | `xs.push chr (ord c)` | `xs.push(chr(ord(c)))` |
| Zero-argument calls | `time.now` | `time.now()` |
| Closures inside list literals | `[fn -> a() fn -> b()]` | `[fn -> a(), fn -> b()]` |
| Null / return / throw keywords | `null` / `return` / `throw` | `none` / `ret` / `fail` |

## 4. MCP Integration

If your harness supports MCP, register `prefix-compiler mcp` (stdio JSON-RPC 2.0) to invoke `check`, `run`, `test`, `doc`, `outline`, `fmt`, `stats`, and `profile` directly as typed JSON tool calls without shell quoting.
