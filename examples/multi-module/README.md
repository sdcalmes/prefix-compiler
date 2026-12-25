# Multi-Module Example (Diamond Imports & Visibility)

This directory demonstrates multi-file static module linking in the v0.1 Prefix DSL (`use`, `pub fn`, `pub type`, private module helpers, and diamond-import deduplication).

## Module Graph

```text
main.plang ──► stats.plang ──► math_ext.plang
    │                               ▲
    └───────────────────────────────┘
```

| File | Role |
|---|---|
| [`math_ext.plang`](./math_ext.plang) | Shared math utilities: declares `pub type RangeBounds {lo: int hi: int}`, private helper `fn square x`, and exported `pub fn clamp_box` + `pub fn rms` |
| [`stats.plang`](./stats.plang) | Imports `use math_ext` and exports `pub fn summarize label xs` |
| [`main.plang`](./main.plang) | Entry point importing both `use math_ext` and `use stats` (diamond dependency) |

> **Visibility rule:** Calling `math_ext.square(5)` from `stats.plang` or `main.plang` is rejected at compile time because `square` is not marked `pub`. Circular imports (`a` → `b` → `a`) are also rejected by the static linker ([`src/modules.rs`](../../src/modules.rs)).

## Run & Build

```bash
# Verify grammar + multi-module link without executing
cargo run --release -- check examples/multi-module/main.plang

# Run on the Tier 2 bytecode VM
cargo run --release -- run examples/multi-module/main.plang

# Compile to a single linked .plbc binary bytecode file
cargo run --release -- compile examples/multi-module/main.plang -o /tmp/multi.plbc
cargo run --release -- run /tmp/multi.plbc

# Tier 3 AOT: compile into a standalone native binary
cargo run --release -- build examples/multi-module/main.plang -o /tmp/multi_app
/tmp/multi_app
```

## Expected Output

```text
sensors
5
180
[30, 100, 40, 10, 0]
100
avg,count,label,reversed,rms,total
```
