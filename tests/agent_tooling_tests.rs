//! Comprehensive integration and CLI tests for Issues #15–#18 (Agent Tooling):
//! - #15: Source-mapped runtime errors & stack traces, `check --json`, `lint`, `run --json`,
//!        `.plang`-specific fix-it hints, and static linter.
//! - #16: Self-generating compact docs (`doc --cheatsheet`, `doc <query> [--json]`) and
//!        multi-file project outlines (`outline <dir|file> [--json]`).
//! - #17: Built-in test runner (`test <path> [--json] [--filter] [--timeout-ms] [--aot]`),
//!        `test "..."` blocks, and structural diffs (`assert`, `assert_eq`, `assert_neq`).
//! - #18: VM profiler (`profile [--json]`), performance linter (`check --perf`),
//!        micro-benchmarking (`bench [--aot] [--compare] [--json]`), and `build --report`.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use prefix_compiler::{
    BenchOptions, LintOptions, TestOptions, Vm, compile, decompile, generate_cheatsheet,
    lint_source, outline_path, query_docs, run_benchmarks, run_tests, verify_doc_completeness,
    verify_module,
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
