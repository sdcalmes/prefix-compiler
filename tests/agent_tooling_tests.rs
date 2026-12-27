//! Comprehensive integration and CLI tests for Issues #15–#21 (Agent Tooling):
//! - #15: Source-mapped runtime errors & stack traces, `check --json`, `lint`, `run --json`,
//!        `.plang`-specific fix-it hints, and static linter.
//! - #16: Self-generating compact docs (`doc --cheatsheet`, `doc <query> [--json]`) and
//!        multi-file project outlines (`outline <dir|file> [--json]`).
//! - #17: Built-in test runner (`test <path> [--json] [--filter] [--timeout-ms] [--aot]`),
//!        `test "..."` blocks, and structural diffs (`assert`, `assert_eq`, `assert_neq`).
//! - #18: VM profiler (`profile [--json]`), performance linter (`check --perf`),
//!        micro-benchmarking (`bench [--aot] [--compare] [--json]`), and `build --report`.
//! - #19: Canonical formatter (`fmt [--check] [--write]`) and token-density analyzer (`stats [--json]`).
//! - #20: Arity-aware semantic masking in `PrefixDecoder` (`VocabMask`) + C-ABI FFI.
//! - #21: Zero-dep stdio MCP server (`prefix-compiler mcp`), `AGENTS.md`, and reusable skill template.

use std::fs;
use std::io::{BufRead, BufReader, Cursor, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use prefix_compiler::ffi::{
    plang_decoder_allowed_mask, plang_decoder_feed, plang_decoder_free, plang_decoder_is_complete,
    plang_decoder_new, plang_decoder_register_fn_arity, plang_mask_words, plang_vocab_size,
};
use prefix_compiler::json_util::{JsonValue, parse_json};
use prefix_compiler::vocab::{BASE_ARITY, BASE_SMALL_INT, BASE_STD_FN, BASE_USER_FN, MAX_ARITY, META_EXT};
use prefix_compiler::{
    BenchOptions, INTRINSIC_DOCS, LintOptions, Opcode, PrefixDecoder, TableBounds, TestOptions,
    Token, VOCAB_SIZE, Vm, VocabMask, analyze_stats_source, compile, compile_and_run,
    decompile, format_plbc_bytes, format_source, generate_cheatsheet, lint_source, outline_path,
    query_docs, run_benchmarks, run_tests, serve_stdio, std_intrinsic_arity,
    verify_doc_completeness, verify_module,
};

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_prefix-compiler")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "prefix_agent_tooling_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

// =============================================================================
// Issue #15: Source-mapped errors, stack traces, JSON diagnostics & static linter
// =============================================================================

#[test]
fn issue15_source_mapped_runtime_error_and_stack_trace() {
    let src = "\
fn inner x
  10 // x

fn middle y
  inner y

fn main
  middle 0
";
    let module = compile(src).expect("compile");
    verify_module(&module).expect("verify");
    let mut vm = Vm::new(module).expect("vm new");
    let err = vm.run_main().expect_err("expected division by zero");

    let span = vm.last_error_span.expect("error span captured");
    assert_eq!(span.line, 2, "failure should point to line 2 (`10 // x`)");

    let fn_names: Vec<&str> = vm
        .last_error_stack
        .iter()
        .map(|f| f.fn_name.as_str())
        .collect();
    assert_eq!(fn_names, vec!["inner", "middle", "main"]);

    let formatted = vm.format_error_with_source(&err, Some("demo.plang"), Some(src));
    assert!(formatted.contains("demo.plang:2:"), "formatted: {formatted}");
    assert!(formatted.contains("10 // x"), "formatted: {formatted}");
    assert!(formatted.contains("stack trace:"), "formatted: {formatted}");
    assert!(formatted.contains("at inner"), "formatted: {formatted}");
    assert!(formatted.contains("at middle"), "formatted: {formatted}");
    assert!(formatted.contains("at main"), "formatted: {formatted}");
}

#[test]
fn issue15_runtime_plus_on_string_hint_and_run_json() {
    let dir = temp_dir("run_json");
    let file = dir.join("bad_add.plang");
    fs::write(&file, "fn main\n  a = \"hi\"\n  b = \"there\"\n  out a + b\n").unwrap();

    let output = Command::new(bin_path())
        .args(["run", "--json", file.to_str().unwrap()])
        .output()
        .expect("run cli");
    assert!(!output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("\"ok\":false"), "stdout: {stdout}");
    assert!(stdout.contains("\"line\":4"), "stdout: {stdout}");
    assert!(stdout.contains("\"hint\":"), "stdout: {stdout}");
    assert!(stdout.contains("$a$b"), "stdout: {stdout}");
    assert!(stdout.contains("\"stack\":["), "stdout: {stdout}");

    // Also test successful `run --json`
    let ok_file = dir.join("ok.plang");
    fs::write(&ok_file, "fn main\n  say hello\n  42\n").unwrap();
    let ok_out = Command::new(bin_path())
        .args(["run", "--json", ok_file.to_str().unwrap()])
        .output()
        .expect("run ok cli");
    assert!(ok_out.status.success());
    let ok_stdout = String::from_utf8_lossy(&ok_out.stdout);
    assert!(ok_stdout.contains("\"ok\":true"), "ok_stdout: {ok_stdout}");
    assert!(ok_stdout.contains("\"value\":\"42\""), "ok_stdout: {ok_stdout}");
    assert!(ok_stdout.contains("\"stdout\":[\"hello\"]"), "ok_stdout: {ok_stdout}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn issue15_static_linter_gotchas_arity_shadowing_unreachable_unused_schema() {
    let src = "\
use json

type User {id: int name: str}

fn helper a b
  a + b

fn bad_stuff xs
  sum = 0
  unused_val = 99
  s = \"a\" + \"b\"
  out s
  ys = [1 2 3]
  _ = del ys -1
  xs.push chr (ord \"A\")
  _ = helper 1
  u = {id: \"not_an_int\" name: \"Alice\"}
  out u
  ret sum
  out \"unreachable\"
";
    let diags = lint_source(src, Some("lint_test.plang"), LintOptions::default()).expect("parse");
    let codes: Vec<&str> = diags.iter().map(|d| d.code.as_str()).collect();

    assert!(codes.contains(&"L001"), "expected L001 (+ on strings), got: {codes:?}");
    assert!(codes.contains(&"L002"), "expected L002 (del ys -1), got: {codes:?}");
    assert!(codes.contains(&"L003"), "expected L003 (xs.push chr (ord ...)), got: {codes:?}");
    assert!(codes.contains(&"L004"), "expected L004 (arity mismatch), got: {codes:?}");
    assert!(codes.contains(&"L005"), "expected L005 (shadowing `sum`), got: {codes:?}");
    assert!(codes.contains(&"L006"), "expected L006 (unreachable code), got: {codes:?}");
    assert!(codes.contains(&"L007"), "expected L007 (unused variable), got: {codes:?}");
    assert!(codes.contains(&"L008"), "expected L008 (unused import `json`), got: {codes:?}");
    assert!(codes.contains(&"L009"), "expected L009 (schema field mismatch), got: {codes:?}");

    // Verify CLI `check --json` and `lint --json` produce structured diagnostics with required fields
    let dir = temp_dir("check_json");
    let file = dir.join("sample.plang");
    fs::write(&file, src).unwrap();

    let out = Command::new(bin_path())
        .args(["check", "--json", file.to_str().unwrap()])
        .output()
        .expect("check --json");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"diagnostics\":["), "stdout: {stdout}");
    assert!(stdout.contains("\"severity\":\"warning\""), "stdout: {stdout}");
    assert!(stdout.contains("\"code\":\"L001\""), "stdout: {stdout}");
    assert!(stdout.contains("\"code\":\"L002\""), "stdout: {stdout}");
    assert!(stdout.contains("\"code\":\"L003\""), "stdout: {stdout}");
    assert!(stdout.contains("\"hint\":"), "stdout: {stdout}");

    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================
// Issue #16: Self-generating compact docs & project outline
// =============================================================================

#[test]
fn issue16_doc_completeness_cheatsheet_and_queries() {
    verify_doc_completeness().expect("every STD_INTRINSICS & EXT_STD_INTRINSICS entry must have docs");

    let sheet = generate_cheatsheet();
    assert!(sheet.contains("T:0 `int`"));
    assert!(sheet.contains("T:10 `bytes`"));
    assert!(sheet.contains("T:15 `db`"));
    assert!(sheet.contains("fs.stat#79"));
    assert!(sheet.contains("del ys (-1)"));
    // Concise cheatsheet stays well under ~1,000 words (~500-700 tokens)
    assert!(sheet.len() < 4500, "cheatsheet too verbose: {} bytes", sheet.len());

    // Exact symbol query
    let stat_doc = query_docs("fs.stat");
    assert_eq!(stat_doc.intrinsics.len(), 1);
    assert_eq!(stat_doc.intrinsics[0].name, "fs.stat");
    assert!(stat_doc.intrinsics[0].returns.contains("modified_ms"));

    // Namespace query
    let bytes_doc = query_docs("bytes.");
    assert!(bytes_doc.intrinsics.len() >= 7);
    assert!(bytes_doc.intrinsics.iter().all(|d| d.name.starts_with("bytes.")));

    // CLI `doc --cheatsheet` and `doc fs.stat --json`
    let cli_sheet = Command::new(bin_path())
        .args(["doc", "--cheatsheet"])
        .output()
        .expect("doc --cheatsheet");
    assert!(cli_sheet.status.success());
    assert!(String::from_utf8_lossy(&cli_sheet.stdout).contains("Compact Cheatsheet"));

    let cli_q = Command::new(bin_path())
        .args(["doc", "fs.stat", "--json"])
        .output()
        .expect("doc fs.stat --json");
    assert!(cli_q.status.success());
    let q_json = String::from_utf8_lossy(&cli_q.stdout);
    assert!(q_json.contains("\"name\":\"fs.stat\""), "q_json: {q_json}");
    assert!(q_json.contains("is_dir"), "q_json: {q_json}");
}

#[test]
fn issue16_project_outline_multi_module_and_routes() {
    let multi_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/multi-module");
    let outline = outline_path(&multi_dir, false).expect("outline multi-module");
    let math_file = outline
        .files
        .iter()
        .find(|f| f.path.ends_with("math_ext.plang"))
        .expect("math_ext.plang present");
    assert!(math_file.types.iter().any(|t| t.name == "RangeBounds" && t.public));
    assert!(math_file.fns.iter().any(|f| f.name == "clamp_box" && f.public));
    assert!(math_file.fns.iter().any(|f| f.name == "rms" && f.public));
    // Private helper `square` must be omitted from default exported outline
    assert!(!math_file.fns.iter().any(|f| f.name == "square"));

    // Web server outline extracts HTTP routes
    let web_file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/web-server/server.plang");
    let web_out = Command::new(bin_path())
        .args(["outline", "--json", web_file.to_str().unwrap()])
        .output()
        .expect("outline server.plang");
    assert!(web_out.status.success());
    let json = String::from_utf8_lossy(&web_out.stdout);
    assert!(json.contains("\"method\":\"GET\""), "json: {json}");
    assert!(json.contains("\"/items/:id:int\""), "json: {json}");
    assert!(json.contains("\"method\":\"POST\""), "json: {json}");
}

// =============================================================================
// Issue #17: Built-in test runner (`test --json`, diffs, filter, timeout, --aot)
// =============================================================================

#[test]
fn issue17_test_block_roundtrip_and_runner_vm_and_aot() {
    let test_src = "\
fn add a b
  a + b

fn test_math
  assert_eq (add 2 3) 5
  assert_neq (add 2 3) 6
  assert true

test \"list and record equality\"
  assert_eq [1 2 3] [1 2 3]
  assert_eq {a: 1 b: \"ok\"} {a: 1 b: \"ok\"}
  assert_eq (bytes.from_str \"hi\") (bytes.new [104 105])

fn test_diff_failure
  assert_eq {a: 1 b: 2} {a: 1 b: 99 c: 3}
";
    // Lossless compile -> verify -> decompile -> recompile roundtrip with `test "..."` block!
    let m1 = compile(test_src).expect("compile test file");
    verify_module(&m1).expect("verify test file");
    let dsl = decompile(&m1).expect("decompile test file");
    assert!(dsl.contains("test \"list and record equality\""), "dsl:\n{dsl}");
    let m2 = compile(&dsl).expect("recompile decompiled test file");
    assert_eq!(m1.tokens, m2.tokens);

    let dir = temp_dir("test_runner");
    let file = dir.join("sample_test.plang");
    fs::write(&file, test_src).unwrap();

    // 1. VM test run (all tests -> 2 pass, 1 fail with structured record diff)
    let report = run_tests(&file, &TestOptions::default()).expect("run tests vm");
    assert_eq!(report.passed, 2);
    assert_eq!(report.failed, 1);
    let fail_case = report.cases.iter().find(|c| !c.ok).expect("failing case");
    let err_txt = fail_case.error.as_deref().unwrap_or("");
    assert!(err_txt.contains(".b: actual 2 != expected 99"), "err: {err_txt}");
    assert!(err_txt.contains(".c: missing in actual"), "err: {err_txt}");

    // 2. CLI `test --json --filter` (only passing tests)
    let cli = Command::new(bin_path())
        .args(["test", "--json", "--filter", "math", file.to_str().unwrap()])
        .output()
        .expect("cli test --filter");
    assert!(cli.status.success());
    let json = String::from_utf8_lossy(&cli.stdout);
    assert!(json.contains("\"passed\":1"), "json: {json}");
    assert!(json.contains("\"failed\":0"), "json: {json}");
    assert!(json.contains("\"name\":\"test_math\""), "json: {json}");

    // 3. Per-test `--timeout-ms` catches infinite loop cleanly
    let hang_file = dir.join("hang_test.plang");
    fs::write(&hang_file, "fn test_hang\n  while true\n    _ = 1\n").unwrap();
    let timeout_rep = run_tests(
        &hang_file,
        &TestOptions {
            timeout_ms: Some(80),
            ..Default::default()
        },
    )
    .expect("timeout test run");
    assert_eq!(timeout_rep.failed, 1);
    assert!(
        timeout_rep.cases[0]
            .error
            .as_deref()
            .unwrap_or("")
            .contains("timed out")
    );

    // 4. Tier 3 `--aot` parity mode on passing tests
    let aot_rep = run_tests(
        &file,
        &TestOptions {
            filter: Some("list and record".to_string()),
            aot: true,
            ..Default::default()
        },
    )
    .expect("aot test run");
    assert_eq!(aot_rep.backend, "aot");
    assert_eq!(aot_rep.passed, 1);
    assert_eq!(aot_rep.failed, 0);

    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================
// Issue #18: VM profiler, `--perf` linter, micro-benchmarking & `build --report`
// =============================================================================

#[test]
fn issue18_vm_profiler_tracks_calls_opcodes_and_allocations() {
    let src = "\
fn build_items n
  xs = []
  i = 0
  while i < n
    xs.push {idx: i label: \"item_$i\"}
    i += 1
  xs

fn main
  a = build_items 5
  b = build_items 5
  d = dict{\"k\": len a + len b}
  buf = bytes.new 8
  out len d + len buf
";
    let module = compile(src).expect("compile");
    verify_module(&module).expect("verify");
    let mut vm = Vm::new(module).expect("vm");
    vm.enable_profiler();
    vm.run_main().expect("run");

    let report = vm.profile_report().expect("profile report");
    assert!(report.total_opcodes > 50);
    let build_fn = report
        .functions
        .iter()
        .find(|f| f.name == "build_items")
        .expect("build_items profiled");
    assert_eq!(build_fn.calls, 2);
    assert_eq!(build_fn.allocs.list, 2);
    assert_eq!(build_fn.allocs.rec, 10);
    assert_eq!(build_fn.allocs.str, 10);

    assert!(report.total_allocs.dict >= 1);
    assert!(report.total_allocs.bytes >= 1);

    let json = report.to_json();
    assert!(json.contains("\"total_opcodes\":"), "json: {json}");
    assert!(json.contains("\"name\":\"build_items\""), "json: {json}");
    assert!(json.contains("\"calls\":2"), "json: {json}");
}

#[test]
fn issue18_perf_linter_rules_p001_to_p004() {
    let src = "\
fn slow_patterns items
  s = \"\"
  needles = [1 2 3 4 5]
  buf = [0 0 0 0]
  for x in items
    s = \"$s$x\"
    if x in needles
      _ = copy items
    buf[0] = x band 255
  s
";
    // Without --perf, P001-P004 should not fire
    let normal = lint_source(src, None, LintOptions { perf: false }).expect("lint normal");
    assert!(!normal.iter().any(|d| d.code.starts_with('P')));

    // With --perf, all four rules P001..P004 should fire
    let perf = lint_source(src, None, LintOptions { perf: true }).expect("lint perf");
    let codes: Vec<&str> = perf.iter().map(|d| d.code.as_str()).collect();
    assert!(codes.contains(&"P001"), "expected P001, got: {codes:?}");
    assert!(codes.contains(&"P002"), "expected P002, got: {codes:?}");
    assert!(codes.contains(&"P003"), "expected P003, got: {codes:?}");
    assert!(codes.contains(&"P004"), "expected P004, got: {codes:?}");
}

#[test]
fn issue18_bench_vm_aot_and_build_report() {
    let dir = temp_dir("bench_report");
    let file = dir.join("fib_bench.plang");
    fs::write(
        &file,
        "\
fn sum_loop n
  acc = 0
  i = 0
  while i < n
    acc += i
    i += 1
  acc

fn bench_sum
  sum_loop 200

fn main
  out sum_loop 200
",
    )
    .unwrap();

    // 1. Micro-benchmark across both VM and AOT via --compare
    let report = run_benchmarks(
        &file,
        &BenchOptions {
            warmup: 1,
            iterations: 4,
            aot: false,
            compare: true,
            filter: None,
        },
    )
    .expect("run benchmarks");
    assert_eq!(report.cases.len(), 2);
    assert!(report.cases.iter().any(|c| c.backend == "vm" && c.name == "bench_sum"));
    assert!(report.cases.iter().any(|c| c.backend == "aot" && c.name == "bench_sum"));
    assert!(report.cases.iter().all(|c| c.iterations == 4 && c.ops_per_sec > 0.0));

    // 2. CLI `build --report --json`
    let out_bin = dir.join("fib_bin");
    let build_out = Command::new(bin_path())
        .args([
            "build",
            file.to_str().unwrap(),
            "-o",
            out_bin.to_str().unwrap(),
            "--report",
            "--json",
        ])
        .output()
        .expect("build --report --json");
    assert!(
        build_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&build_out.stderr)
    );
    let rep_json = String::from_utf8_lossy(&build_out.stdout);
    assert!(rep_json.contains("\"binary_bytes\":"), "rep_json: {rep_json}");
    assert!(rep_json.contains("\"compile_native_ms\":"), "rep_json: {rep_json}");
    assert!(rep_json.contains("\"ir_tokens\":"), "rep_json: {rep_json}");

    // 3. CLI `profile --json`
    let prof_out = Command::new(bin_path())
        .args(["profile", "--json", file.to_str().unwrap()])
        .output()
        .expect("profile --json");
    assert!(prof_out.status.success());
    let prof_json = String::from_utf8_lossy(&prof_out.stdout);
    assert!(prof_json.contains("\"name\":\"sum_loop\""), "prof_json: {prof_json}");

    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================
// Issue #19: Canonical formatter (`fmt`) and token-density analyzer (`stats`)
// =============================================================================

#[test]
fn issue19_fmt_canonical_normalization_comments_idempotence_and_cli() {
    let messy = "\
# File header comment
# explains the module

fn compute xs name
  # keep positives, double, sum
  total = sum(map(keep(xs, fn x -> x > 0), fn y -> y * 2))
  total = total + 1  # inline comment
  xs.push(99)
  last = pop(xs)
  rec = {name: name, total: total, last: last, nums: [1, 2, -3]}
  opt = if (rec != none) rec.name else none
  val = if (opt != none) opt else \"anon\"
  if total > 0
    ret {val total}
  else
    none
";
    let formatted = format_source(messy).expect("format messy source");

    // Comment preservation
    assert!(formatted.contains("# File header comment"));
    assert!(formatted.contains("# keep positives, double, sum"));
    assert!(formatted.contains("# inline comment"));

    // Canonical minimal-token normalizations
    assert!(
        formatted.contains("xs | keep it > 0 | map it * 2 | sum"),
        "expected pipe normalization, got:\n{formatted}"
    );
    assert!(
        formatted.contains("total += 1"),
        "expected += normalization, got:\n{formatted}"
    );
    assert!(
        formatted.contains("xs.push 99"),
        "expected .push normalization, got:\n{formatted}"
    );
    assert!(
        formatted.contains("last = xs.pop()"),
        "expected .pop() normalization, got:\n{formatted}"
    );
    assert!(
        formatted.contains("{name total last nums: [1 2, -3]}"),
        "expected record shorthand + negative-safe list, got:\n{formatted}"
    );
    assert!(
        formatted.contains("opt = rec?.name"),
        "expected ?. normalization, got:\n{formatted}"
    );
    assert!(
        formatted.contains("val = opt ?? \"anon\""),
        "expected ?? normalization, got:\n{formatted}"
    );
    assert!(
        !formatted.contains("else\n"),
        "expected redundant else none omitted, got:\n{formatted}"
    );

    // Strict idempotence
    let second = format_source(&formatted).expect("format idempotent pass");
    assert_eq!(formatted, second, "formatter must be strictly idempotent");

    // Semantic equivalence on VM
    let orig_run = format!("{messy}\nfn main\n  out compute [-5 2 3] \"alice\"\n");
    let fmt_run = format!("{formatted}\nfn main\n  out compute [-5 2 3] \"alice\"\n");
    let (_, out_orig) = compile_and_run(&orig_run).expect("run original");
    let (_, out_fmt) = compile_and_run(&fmt_run).expect("run formatted");
    assert_eq!(out_orig, out_fmt);

    // Exact IR token invariance & idempotence on 406-line MiniDocDB
    let docdb_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/docdb/docdb.plang");
    let docdb_src = fs::read_to_string(&docdb_path).expect("read docdb.plang");
    let docdb_fmt = format_source(&docdb_src).expect("format docdb");
    assert_eq!(docdb_fmt, format_source(&docdb_fmt).expect("docdb fmt idempotent"));
    assert_eq!(
        compile(&docdb_src).expect("compile orig docdb").tokens,
        compile(&docdb_fmt).expect("compile fmt docdb").tokens,
        "formatting docdb.plang must preserve exact Prefix IR token stream"
    );

    // `.plbc` formatting + `.pop()` decompile round-trip
    let pop_mod = compile("fn f xs\n  pop(xs)\n").expect("compile pop");
    let pop_decompiled = decompile(&pop_mod).expect("decompile pop");
    assert!(pop_decompiled.contains(".pop()"), "decompiled: {pop_decompiled}");
    assert_eq!(compile(&pop_decompiled).expect("re-compile").tokens, pop_mod.tokens);
    let plbc_formatted = format_plbc_bytes(&pop_mod.to_bytes()).expect("format plbc");
    assert!(plbc_formatted.contains(".pop()"), "plbc_formatted: {plbc_formatted}");

    // CLI `fmt <dir> --check` and `--write`
    let dir = temp_dir("fmt_cli");
    let file = dir.join("sample.plang");
    fs::write(&file, messy).unwrap();

    let check_before = Command::new(bin_path())
        .args(["fmt", dir.to_str().unwrap(), "--check"])
        .output()
        .expect("fmt --check before");
    assert!(!check_before.status.success(), "unformatted file should fail --check");

    let write_res = Command::new(bin_path())
        .args(["fmt", dir.to_str().unwrap(), "--write"])
        .output()
        .expect("fmt --write");
    assert!(write_res.status.success(), "stderr: {}", String::from_utf8_lossy(&write_res.stderr));

    let check_after = Command::new(bin_path())
        .args(["fmt", dir.to_str().unwrap(), "--check"])
        .output()
        .expect("fmt --check after");
    assert!(check_after.status.success(), "formatted dir must pass --check");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn issue19_stats_token_density_and_suggestions_cli() {
    let verbose_src = "\
fn filter_double xs
  out_list = []
  for x in xs
    if x > 0
      out_list.push(x * 2)
  out_list

fn map_loop xs
  ys = []
  for x in xs
    ys.push(x + 1)
  ys

fn sum_loop xs
  total = 0
  for x in xs
    total = total + x
  total

fn misc xs a
  b = keep(xs, fn x -> x > 0)
  c = pop(b)
  r = {a: a, c: c}
  r
";
    let report = analyze_stats_source(verbose_src, Some("verbose.plang")).expect("analyze stats");
    assert!(report.ir_tokens > 0);
    assert!(report.plbc_bytes > 0);
    assert!(report.vm_bytecode_insts > 0);
    assert!(!report.already_formatted);
    assert!(report.per_function.len() >= 4);

    let codes: Vec<&str> = report.suggestions.iter().map(|s| s.code.as_str()).collect();
    assert!(codes.contains(&"T001"), "expected T001 (for+if+push), got: {codes:?}");
    assert!(codes.contains(&"T002"), "expected T002 (for+push), got: {codes:?}");
    assert!(codes.contains(&"T003"), "expected T003 (for+add), got: {codes:?}");
    assert!(codes.contains(&"T004"), "expected T004 (explicit lambda), got: {codes:?}");
    assert!(codes.contains(&"T005"), "expected T005 (+=), got: {codes:?}");
    assert!(codes.contains(&"T006"), "expected T006 (record shorthand), got: {codes:?}");
    assert!(codes.contains(&"T008"), "expected T008 (.pop()), got: {codes:?}");
    assert!(report.total_est_ir_tokens_saved() >= 25);

    // CLI `stats <file> --json`
    let dir = temp_dir("stats_cli");
    let file = dir.join("verbose.plang");
    fs::write(&file, verbose_src).unwrap();

    let out = Command::new(bin_path())
        .args(["stats", "--json", file.to_str().unwrap()])
        .output()
        .expect("stats --json");
    assert!(out.status.success(), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let json_txt = String::from_utf8_lossy(&out.stdout);
    let parsed = parse_json(&json_txt).expect("valid stats json");
    assert!(parsed.get("ir_tokens").and_then(JsonValue::as_u64).unwrap_or(0) > 0);
    assert!(parsed.get("plbc_bytes").and_then(JsonValue::as_u64).unwrap_or(0) > 0);
    assert!(
        parsed
            .get("suggestions")
            .and_then(JsonValue::as_array)
            .is_some_and(|a| a.len() >= 5)
    );

    let _ = fs::remove_dir_all(&dir);
}

// =============================================================================
// Issue #20: Arity-aware semantic masking in `PrefixDecoder` (`VocabMask`)
// =============================================================================

fn allowed_arities(mask: &VocabMask) -> Vec<u8> {
    (0..=MAX_ARITY)
        .filter(|&a| mask.is_token_allowed(Token::Arity(a)))
        .collect()
}

#[test]
fn issue20_arity_table_matches_docs_and_preserves_520_byte_mask() {
    assert_eq!(VOCAB_SIZE, 4120);
    assert_eq!(VocabMask::BYTE_SIZE, 520);

    for doc in INTRINSIC_DOCS {
        if let Some(id) = doc.id {
            let expected = (doc.min_arity, doc.max_arity.unwrap_or(MAX_ARITY));
            assert_eq!(
                std_intrinsic_arity(id),
                Some(expected),
                "std_intrinsic_arity mismatch for #{} ({})",
                id,
                doc.name
            );
        }
    }
    assert_eq!(std_intrinsic_arity(128), None);
}

#[test]
fn issue20_arity_aware_masking_intrinsics_user_fns_dynamic_and_ext() {
    let bounds = TableBounds {
        num_user_fns: 4,
        num_strs: 2,
        num_keys: 2,
        num_user_types: 0,
    };
    let mut dec = PrefixDecoder::new_module(bounds);

    // 1. Declare user fn #128 with arity 2: `fn add a b -> a + b`
    dec.feed(Token::Op(Opcode::Def)).unwrap();
    dec.feed(Token::Fn(128)).unwrap();
    dec.feed(Token::Arity(2)).unwrap();
    dec.feed(Token::Op(Opcode::Add)).unwrap();
    dec.feed(Token::Param(0)).unwrap();
    dec.feed(Token::Param(1)).unwrap();
    assert!(dec.is_complete());
    assert_eq!(dec.known_fn_arity(128), Some((2, 2)));

    // 2. Declare user fn #129 (arity 1) testing stdlib intrinsics, declared user fn #128,
    //    self-recursion (#129), undeclared forward fn (#130), and dynamic param target (%0).
    dec.feed(Token::Op(Opcode::Def)).unwrap();
    dec.feed(Token::Fn(129)).unwrap();
    dec.feed(Token::Arity(1)).unwrap();
    dec.feed(Token::Op(Opcode::Seq)).unwrap();
    dec.feed(Token::Arity(7)).unwrap();

    // (a) Fixed 2-arg intrinsic `keep` (#16) -> ONLY <ARITY:2>
    dec.feed(Token::Op(Opcode::Call)).unwrap();
    dec.feed(Token::Fn(16)).unwrap();
    assert_eq!(allowed_arities(&dec.allowed_mask()), vec![2]);
    assert!(dec.feed(Token::Arity(1)).is_err(), "keep with arity 1 must fail");
    assert!(dec.feed(Token::Arity(3)).is_err(), "keep with arity 3 must fail");
    dec.feed(Token::Arity(2)).unwrap();
    dec.feed(Token::SmallInt(0)).unwrap();
    dec.feed(Token::SmallInt(1)).unwrap();

    // (b) Range intrinsic `http.send` (#54) -> ONLY <ARITY:2> and <ARITY:3>
    dec.feed(Token::Op(Opcode::Call)).unwrap();
    dec.feed(Token::Fn(54)).unwrap();
    assert_eq!(allowed_arities(&dec.allowed_mask()), vec![2, 3]);
    assert!(dec.feed(Token::Arity(1)).is_err());
    assert!(dec.feed(Token::Arity(4)).is_err());
    dec.feed(Token::Arity(2)).unwrap();
    dec.feed(Token::SmallInt(200)).unwrap();
    dec.feed(Token::SmallInt(0)).unwrap();

    // (c) Zero-arg intrinsic `rand` (#115) -> ONLY <ARITY:0>
    dec.feed(Token::Op(Opcode::Call)).unwrap();
    dec.feed(Token::Fn(115)).unwrap();
    assert_eq!(allowed_arities(&dec.allowed_mask()), vec![0]);
    assert!(dec.feed(Token::Arity(1)).is_err());
    dec.feed(Token::Arity(0)).unwrap();

    // (d) Variadic intrinsic `min` (#6) -> <ARITY:1..=31> (0 masked out!)
    dec.feed(Token::Op(Opcode::Call)).unwrap();
    dec.feed(Token::Fn(6)).unwrap();
    let min_arities = allowed_arities(&dec.allowed_mask());
    assert_eq!(min_arities.first(), Some(&1));
    assert_eq!(min_arities.last(), Some(&MAX_ARITY));
    assert!(dec.feed(Token::Arity(0)).is_err());
    dec.feed(Token::Arity(1)).unwrap();
    dec.feed(Token::SmallInt(5)).unwrap();

    // (e) Previously declared user fn #128 (arity 2) -> ONLY <ARITY:2>
    dec.feed(Token::Op(Opcode::Call)).unwrap();
    dec.feed(Token::Fn(128)).unwrap();
    assert_eq!(allowed_arities(&dec.allowed_mask()), vec![2]);
    assert!(dec.feed(Token::Arity(0)).is_err());
    assert!(dec.feed(Token::Arity(1)).is_err());
    assert!(dec.feed(Token::Arity(3)).is_err());
    dec.feed(Token::Arity(2)).unwrap();
    dec.feed(Token::SmallInt(1)).unwrap();
    dec.feed(Token::SmallInt(2)).unwrap();

    // (f) Self-recursive call to #129 (arity 1) -> ONLY <ARITY:1>
    dec.feed(Token::Op(Opcode::Call)).unwrap();
    dec.feed(Token::Fn(129)).unwrap();
    assert_eq!(allowed_arities(&dec.allowed_mask()), vec![1]);
    assert!(dec.feed(Token::Arity(0)).is_err());
    dec.feed(Token::Arity(1)).unwrap();
    dec.feed(Token::Param(0)).unwrap();

    // (g) Dynamic target `%0` (e.g. callback) -> unconstrained 0..=31,
    //     while nested inner call `<CALL> #128` inside its arg IS still constrained!
    dec.feed(Token::Op(Opcode::Call)).unwrap();
    dec.feed(Token::Param(0)).unwrap();
    assert_eq!(allowed_arities(&dec.allowed_mask()).len(), (MAX_ARITY + 1) as usize);
    dec.feed(Token::Arity(1)).unwrap();
    dec.feed(Token::Op(Opcode::Call)).unwrap();
    dec.feed(Token::Fn(128)).unwrap();
    assert_eq!(allowed_arities(&dec.allowed_mask()), vec![2]);
    dec.feed(Token::Arity(2)).unwrap();
    dec.feed(Token::SmallInt(3)).unwrap();
    dec.feed(Token::SmallInt(4)).unwrap();

    dec.finish().expect("decoder finishes cleanly");

    // 3. Overflow <EXT> user function `#1157` (arity 3) + C-ABI FFI test
    unsafe {
        assert_eq!(plang_vocab_size(), 4120);
        assert_eq!(plang_mask_words(), 65);
        let ptr = plang_decoder_new(1030, 1, 1, 0);
        assert!(!ptr.is_null());
        assert_eq!(plang_decoder_register_fn_arity(ptr, 130, 3, 3), 0);

        // <DEF> <EXT> 0 1 157 <ARITY:2> <ADD> %0 %1
        assert_eq!(plang_decoder_feed(ptr, 3), 0); // <DEF>
        assert_eq!(plang_decoder_feed(ptr, META_EXT), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT), 0); // class 0 (Fn)
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT + 1), 0); // hi=1
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT + 157), 0); // lo=157 -> #1157
        assert_eq!(plang_decoder_feed(ptr, BASE_ARITY + 2), 0); // <ARITY:2>
        assert_eq!(plang_decoder_feed(ptr, 0x1D), 0); // <ADD>
        assert_eq!(plang_decoder_feed(ptr, 64), 0); // %0
        assert_eq!(plang_decoder_feed(ptr, 65), 0); // %1
        assert_eq!(plang_decoder_is_complete(ptr), 1);

        // <DEF> #128 <ARITY:0> <CALL> <EXT> 0 1 157 -> ONLY <ARITY:2> allowed!
        assert_eq!(plang_decoder_feed(ptr, 3), 0); // <DEF>
        assert_eq!(plang_decoder_feed(ptr, BASE_USER_FN), 0); // #128
        assert_eq!(plang_decoder_feed(ptr, BASE_ARITY), 0); // <ARITY:0>
        assert_eq!(plang_decoder_feed(ptr, 0x0B), 0); // <CALL>
        assert_eq!(plang_decoder_feed(ptr, META_EXT), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT + 1), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT + 157), 0);
        let mut words = [0u64; 65];
        let count = plang_decoder_allowed_mask(ptr, words.as_mut_ptr());
        assert_eq!(count, 1, "only <ARITY:2> should be allowed for overflow fn #1157");
        assert_eq!(plang_decoder_feed(ptr, BASE_ARITY + 1), -1); // rejected
        assert_eq!(plang_decoder_feed(ptr, BASE_ARITY + 2), 0); // accepted
        // Arg 0: pre-registered #130 (arity 3) via <CALL> #130
        assert_eq!(plang_decoder_feed(ptr, 0x0B), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_USER_FN + 2), 0); // #130
        assert_eq!(plang_decoder_feed(ptr, BASE_ARITY + 2), -1); // rejected
        assert_eq!(plang_decoder_feed(ptr, BASE_ARITY + 3), 0); // accepted
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT + 1), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT + 2), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT + 3), 0);
        // Arg 1: stdlib #16 (`keep`, arity 2)
        assert_eq!(plang_decoder_feed(ptr, 0x0B), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_STD_FN + 16), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_ARITY + 1), -1);
        assert_eq!(plang_decoder_feed(ptr, BASE_ARITY + 2), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT), 0);
        assert_eq!(plang_decoder_feed(ptr, BASE_SMALL_INT), 0);
        assert_eq!(plang_decoder_is_complete(ptr), 1);

        plang_decoder_free(ptr);
    }

    // 4. Verify compiled real-world modules pass arity-aware verify_module
    let m = compile("fn dbl x\n  x * 2\nfn main\n  out ([1 2 3] | keep it > 1 | map (dbl it) | sum)\n")
        .expect("compile");
    verify_module(&m).expect("arity-aware verify_module");
}

// =============================================================================
// Issue #21: Zero-dep stdio MCP server (`prefix-compiler mcp`) & Agent Docs
// =============================================================================

#[test]
fn issue21_mcp_server_stdio_all_tools_and_docs() {
    // 1. Verify AGENTS.md and reusable skill template exist and document key workflow
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let agents_md = fs::read_to_string(root.join("AGENTS.md")).expect("AGENTS.md exists");
    assert!(agents_md.contains("doc --cheatsheet"));
    assert!(agents_md.contains("outline"));
    assert!(agents_md.contains("check"));
    assert!(agents_md.contains("test"));
    assert!(agents_md.contains("profile"));
    assert!(agents_md.contains("prefix-compiler mcp"));
    assert!(agents_md.len() < 6000, "AGENTS.md should stay concise and token-budgeted");

    let skill_md = fs::read_to_string(root.join("docs/skills/plang/SKILL.md"))
        .expect("docs/skills/plang/SKILL.md exists");
    assert!(skill_md.starts_with("---\nname: plang\n"));
    assert!(skill_md.contains("prefix-compiler mcp"));

    // 2. Prepare a temp .plang test file for MCP `test` tool
    let dir = temp_dir("mcp_test");
    let test_file = dir.join("math_test.plang");
    fs::write(
        &test_file,
        "fn sq x\n  x * x\n\ntest \"squares\"\n  assert_eq (sq 4) 16\n",
    )
    .unwrap();

    // 3. Spawn real `prefix-compiler mcp` subprocess over stdio
    let mut child = Command::new(bin_path())
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn prefix-compiler mcp");

    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    let mut send_and_recv = |req: &str| -> JsonValue {
        writeln!(stdin, "{req}").expect("write request");
        stdin.flush().expect("flush");
        let mut line = String::new();
        reader.read_line(&mut line).expect("read response");
        parse_json(line.trim()).unwrap_or_else(|e| panic!("invalid JSON response `{line}`: {e}"))
    };

    // initialize
    let init = send_and_recv(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"test-client","version":"1.0"}}}"#,
    );
    assert_eq!(
        init.get("result")
            .and_then(|r| r.get("protocolVersion"))
            .and_then(JsonValue::as_str),
        Some("2025-03-26")
    );
    assert_eq!(
        init.get("result")
            .and_then(|r| r.get("serverInfo"))
            .and_then(|s| s.get("name"))
            .and_then(JsonValue::as_str),
        Some("prefix-compiler")
    );

    // notification (MUST produce no response) followed by ping in the same write
    let ping = send_and_recv(
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"}",
    );
    assert_eq!(ping.get("id").and_then(JsonValue::as_i64), Some(2));

    // tools/list
    let list = send_and_recv(r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#);
    let tool_names: Vec<&str> = list
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(JsonValue::as_array)
        .expect("tools array")
        .iter()
        .filter_map(|t| t.get("name").and_then(JsonValue::as_str))
        .collect();
    for expected in ["check", "run", "test", "doc", "outline", "fmt", "stats", "profile"] {
        assert!(tool_names.contains(&expected), "missing MCP tool `{expected}`: {tool_names:?}");
    }

    let extract_tool_json = |resp: &JsonValue| -> JsonValue {
        let text = resp
            .get("result")
            .and_then(|r| r.get("content"))
            .and_then(JsonValue::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("text"))
            .and_then(JsonValue::as_str)
            .unwrap_or_else(|| panic!("missing tool text content in {resp:?}"));
        parse_json(text).unwrap_or_else(|e| panic!("invalid tool JSON `{text}`: {e}"))
    };

    // tools/call: doc (cheatsheet + query)
    let doc_sheet = extract_tool_json(&send_and_recv(
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"doc","arguments":{"cheatsheet":true}}}"#,
    ));
    assert!(
        doc_sheet
            .get("cheatsheet")
            .and_then(JsonValue::as_str)
            .is_some_and(|s| s.contains("Compact Cheatsheet"))
    );

    let doc_q = extract_tool_json(&send_and_recv(
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"doc","arguments":{"query":"fs.stat"}}}"#,
    ));
    assert_eq!(
        doc_q
            .get("intrinsics")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(|i| i.get("name"))
            .and_then(JsonValue::as_str),
        Some("fs.stat")
    );

    // tools/call: outline
    let multi_dir = root.join("examples/multi-module");
    let outline_req = format!(
        r#"{{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{{"name":"outline","arguments":{{"path":{}}}}}}}"#,
        prefix_compiler::json_util::json_str(multi_dir.to_str().unwrap())
    );
    let outline_res = extract_tool_json(&send_and_recv(&outline_req));
    assert!(
        outline_res
            .get("files")
            .and_then(JsonValue::as_array)
            .is_some_and(|f| f.len() == 3)
    );

    // tools/call: check (catches L001 string `+` warning on inline source)
    let check_res = extract_tool_json(&send_and_recv(
        r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"check","arguments":{"source":"fn main\n  out (\"a\" + \"b\")\n"}}}"#,
    ));
    assert_eq!(check_res.get("ok").and_then(JsonValue::as_bool), Some(true));
    assert!(
        check_res
            .get("diagnostics")
            .and_then(JsonValue::as_array)
            .is_some_and(|ds| ds.iter().any(|d| d.get("code").and_then(JsonValue::as_str) == Some("L001")))
    );

    // tools/call: run with inline source + stdin
    let run_stdin = extract_tool_json(&send_and_recv(
        r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"run","arguments":{"source":"fn main\n  name = io.read_line()\n  say Hello $name!\n  42\n","stdin":"MCP\n"}}}"#,
    ));
    assert_eq!(run_stdin.get("ok").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(run_stdin.get("value").and_then(JsonValue::as_str), Some("42"));
    assert_eq!(
        run_stdin
            .get("stdout")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(JsonValue::as_str),
        Some("Hello MCP!")
    );

    // tools/call: run with timeout_ms catches infinite loop cleanly
    let run_timeout = extract_tool_json(&send_and_recv(
        r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"run","arguments":{"source":"fn main\n  while true\n    x = 1\n","timeout_ms":60}}}"#,
    ));
    assert_eq!(run_timeout.get("ok").and_then(JsonValue::as_bool), Some(false));
    assert_eq!(run_timeout.get("timed_out").and_then(JsonValue::as_bool), Some(true));

    // tools/call: test
    let test_req = format!(
        r#"{{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{{"name":"test","arguments":{{"path":{}}}}}}}"#,
        prefix_compiler::json_util::json_str(test_file.to_str().unwrap())
    );
    let test_res = extract_tool_json(&send_and_recv(&test_req));
    assert_eq!(test_res.get("passed").and_then(JsonValue::as_u64), Some(1));
    assert_eq!(test_res.get("failed").and_then(JsonValue::as_u64), Some(0));

    // tools/call: fmt
    let fmt_res = extract_tool_json(&send_and_recv(
        r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"fmt","arguments":{"source":"fn f x\n  x = x + 1\n  {x: x}\n"}}}"#,
    ));
    assert_eq!(fmt_res.get("changed").and_then(JsonValue::as_bool), Some(true));
    assert!(
        fmt_res
            .get("formatted")
            .and_then(JsonValue::as_str)
            .is_some_and(|s| s.contains("x += 1") && s.contains("{x}"))
    );

    // tools/call: stats
    let stats_res = extract_tool_json(&send_and_recv(
        r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"stats","arguments":{"source":"fn f xs\n  r = []\n  for x in xs\n    if x > 0\n      r.push x\n  r\n"}}}"#,
    ));
    assert!(stats_res.get("ir_tokens").and_then(JsonValue::as_u64).unwrap_or(0) > 0);
    assert!(
        stats_res
            .get("suggestions")
            .and_then(JsonValue::as_array)
            .is_some_and(|s| s.iter().any(|x| x.get("code").and_then(JsonValue::as_str) == Some("T001")))
    );

    // tools/call: profile
    let prof_res = extract_tool_json(&send_and_recv(
        r#"{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"profile","arguments":{"source":"fn work n\n  s = 0\n  for i in 0..n\n    s += i\n  s\nfn main\n  work 50\n"}}}"#,
    ));
    assert!(
        prof_res
            .get("functions")
            .and_then(JsonValue::as_array)
            .is_some_and(|fns| fns.iter().any(|f| f.get("name").and_then(JsonValue::as_str) == Some("work")))
    );

    // Error handling: unknown method & unknown tool
    let err_method = send_and_recv(r#"{"jsonrpc":"2.0","id":14,"method":"unknown/method"}"#);
    assert_eq!(
        err_method
            .get("error")
            .and_then(|e| e.get("code"))
            .and_then(JsonValue::as_i64),
        Some(-32601)
    );
    let err_tool = send_and_recv(
        r#"{"jsonrpc":"2.0","id":15,"method":"tools/call","params":{"name":"nope","arguments":{}}}"#,
    );
    assert_eq!(
        err_tool
            .get("error")
            .and_then(|e| e.get("code"))
            .and_then(JsonValue::as_i64),
        Some(-32602)
    );

    drop(stdin);
    let status = child.wait().expect("wait mcp exit");
    assert!(status.success(), "mcp server should exit cleanly on EOF");

    // 4. Verify Content-Length framing support in `serve_stdio`
    let req_body = r#"{"jsonrpc":"2.0","id":99,"method":"ping"}"#;
    let framed_in = format!("Content-Length: {}\r\n\r\n{req_body}", req_body.len());
    let mut framed_out = Vec::new();
    serve_stdio(Cursor::new(framed_in.into_bytes()), &mut framed_out).expect("serve_stdio");
    let framed_str = String::from_utf8(framed_out).expect("utf8");
    assert!(framed_str.starts_with("Content-Length: "), "framed_str: {framed_str}");
    assert!(framed_str.contains("\"id\":99"), "framed_str: {framed_str}");

    let _ = fs::remove_dir_all(&dir);
}

