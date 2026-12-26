//! Built-in test runner (`prefix-compiler test <path> [--json] [--filter <pat>] [--timeout-ms <ms>] [--aot]`).
//!
//! Discovers zero-arg `fn test_*` functions and `test "description"` blocks across a file
//! or directory, executes each case in isolation on the Tier 2 VM (or Tier 3 AOT native binary
//! with `--aot`), enforces per-test timeouts, and emits structured JSON or readable diff output.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::aot::{AotBuildOptions, AotHarnessMode, build_aot_harness_binary};
use crate::ast::TopItem;
use crate::compiler::CompileOptions;
use crate::decoder::verify_module;
use crate::docgen::collect_plang_files;
use crate::ir::SidecarTables;
use crate::json_util::{json_f64, json_opt_str, json_str, json_str_array};
use crate::modules::compile_file_with_options;
use crate::parser::parse;
use crate::vm::Vm;

#[derive(Debug, Clone, Default)]
pub struct TestOptions {
    pub filter: Option<String>,
    pub timeout_ms: Option<u64>,
    pub aot: bool,
}

#[derive(Debug, Clone)]
pub struct TestCaseResult {
    pub name: String,
    pub file: String,
    pub ok: bool,
    pub error: Option<String>,
    pub stdout: Vec<String>,
    pub duration_ms: f64,
}

#[derive(Debug, Clone)]
pub struct TestSuiteReport {
    pub passed: usize,
    pub failed: usize,
    pub duration_ms: f64,
    pub backend: String,
    pub cases: Vec<TestCaseResult>,
}

impl TestSuiteReport {
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        for c in &self.cases {
            let status = if c.ok { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "[{status}] {} :: {} ({:.2} ms)",
                c.file, c.name, c.duration_ms
            );
            if let Some(ref err) = c.error {
                for line in err.lines() {
                    let _ = writeln!(out, "       {line}");
                }
            }
        }
        let _ = writeln!(
            out,
            "\n{} passed, {} failed ({} total, {:.2} ms, backend: {})",
            self.passed,
            self.failed,
            self.cases.len(),
            self.duration_ms,
            self.backend
        );
        out
    }

    pub fn to_json(&self) -> String {
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"passed\":{},\"failed\":{},\"duration_ms\":{},\"backend\":{},\"cases\":[",
            self.passed,
            self.failed,
            json_f64(self.duration_ms),
            json_str(&self.backend)
        );
        for (i, c) in self.cases.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"file\":{},\"ok\":{},\"error\":{},\"stdout\":{},\"duration_ms\":{}}}",
                json_str(&c.name),
                json_str(&c.file),
                c.ok,
                json_opt_str(c.error.as_deref()),
                json_str_array(&c.stdout),
                json_f64(c.duration_ms)
            );
        }
        out.push_str("]}");
        out
    }
}

/// Discover test functions (`fn test_*` and `test "description"`) in a `.plang` source string.
/// Returns `(internal_fn_name, display_name)` pairs.
pub fn discover_tests_in_source(source: &str) -> Result<Vec<(String, String)>, String> {
    let prog = parse(source).map_err(|e| e.to_string())?;
    let mut tests = Vec::new();
    for item in prog.items {
        if let TopItem::FnDecl { name, params, .. } = item
            && params.is_empty()
        {
            if let Some(desc) = name.strip_prefix("test:") {
                tests.push((name.clone(), desc.to_string()));
            } else if name.starts_with("test_") {
                tests.push((name.clone(), name));
            }
        }
    }
    Ok(tests)
}

/// Run all discovered tests under `path` (a `.plang` file or directory).
pub fn run_tests(path: &Path, opts: &TestOptions) -> Result<TestSuiteReport, String> {
    let suite_start = Instant::now();
    let files = collect_plang_files(path)?;
    let base = if path.is_dir() {
        Some(path)
    } else {
        path.parent().filter(|p| !p.as_os_str().is_empty())
    };

    let mut cases = Vec::new();

    for file in files {
        let display_file = base
            .and_then(|b| file.strip_prefix(b).ok())
            .unwrap_or(&file)
            .to_string_lossy()
            .into_owned();

        let src = fs::read_to_string(&file)
            .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
        let discovered = match discover_tests_in_source(&src) {
            Ok(t) => t,
            Err(e) => {
                cases.push(TestCaseResult {
                    name: "<parse>".to_string(),
                    file: display_file,
                    ok: false,
                    error: Some(e),
                    stdout: Vec::new(),
                    duration_ms: 0.0,
                });
                continue;
            }
        };

        let matching: Vec<(String, String)> = discovered
            .into_iter()
            .filter(|(_, disp)| match &opts.filter {
                Some(pat) => disp.contains(pat) || format!("{display_file}::{disp}").contains(pat),
                None => true,
            })
            .collect();

        if matching.is_empty() {
            continue;
        }

        let compile_opts = CompileOptions {
            emit_source_map: true,
            bare_script_expr: false,
        };
        let module = match compile_file_with_options(&file, SidecarTables::new(), compile_opts) {
            Ok(m) => m,
            Err(e) => {
                cases.push(TestCaseResult {
                    name: "<compile>".to_string(),
                    file: display_file,
                    ok: false,
                    error: Some(e.to_string()),
                    stdout: Vec::new(),
                    duration_ms: 0.0,
                });
                continue;
            }
        };
        if let Err(e) = verify_module(&module) {
            cases.push(TestCaseResult {
                name: "<verify>".to_string(),
                file: display_file,
                ok: false,
                error: Some(e.to_string()),
                stdout: Vec::new(),
                duration_ms: 0.0,
            });
            continue;
        }

        if opts.aot {
            let aot_results = run_file_tests_aot(
                &module,
                &file,
                &display_file,
                &matching,
                opts.timeout_ms,
            );
            cases.extend(aot_results);
        } else {
            for (fn_name, disp_name) in matching {
                let res = run_single_test_vm(
                    &module,
                    &src,
                    &display_file,
                    &fn_name,
                    &disp_name,
                    opts.timeout_ms,
                );
                cases.push(res);
            }
        }
    }

    let passed = cases.iter().filter(|c| c.ok).count();
    let failed = cases.len() - passed;
    Ok(TestSuiteReport {
        passed,
        failed,
        duration_ms: suite_start.elapsed().as_secs_f64() * 1000.0,
        backend: if opts.aot { "aot" } else { "vm" }.to_string(),
        cases,
    })
}

fn run_single_test_vm(
    module: &crate::ir::CompiledModule,
    source: &str,
    display_file: &str,
    fn_name: &str,
    display_name: &str,
    timeout_ms: Option<u64>,
) -> TestCaseResult {
    let t0 = Instant::now();
    let mut vm = match Vm::new(module.clone()) {
        Ok(v) => v,
        Err(e) => {
            return TestCaseResult {
                name: display_name.to_string(),
                file: display_file.to_string(),
                ok: false,
                error: Some(e.to_string()),
                stdout: Vec::new(),
                duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
    };

    let cancel = Arc::new(AtomicBool::new(false));
    let watchdog = if let Some(ms) = timeout_ms {
        vm.set_cancel(Arc::clone(&cancel));
        let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let done_clone = Arc::clone(&done_pair);
        let cancel_clone = Arc::clone(&cancel);
        let handle = thread::spawn(move || {
            let (lock, cvar) = &*done_clone;
            let guard = lock.lock().unwrap();
            let (finished, _) = cvar
                .wait_timeout_while(guard, Duration::from_millis(ms), |done| !*done)
                .unwrap();
            if !*finished {
                cancel_clone.store(true, Ordering::Release);
            }
        });
        Some((done_pair, handle))
    } else {
        None
    };

    let res = vm.call_by_name(fn_name, vec![]);
    let timed_out = cancel.load(Ordering::Acquire);

    if let Some((done_pair, handle)) = watchdog {
        let (lock, cvar) = &*done_pair;
        *lock.lock().unwrap() = true;
        cvar.notify_one();
        let _ = handle.join();
    }

    let duration_ms = t0.elapsed().as_secs_f64() * 1000.0;
    match res {
        Ok(_) => TestCaseResult {
            name: display_name.to_string(),
            file: display_file.to_string(),
            ok: true,
            error: None,
            stdout: vm.stdout,
            duration_ms,
        },
        Err(e) => {
            let err_msg = if timed_out {
                format!("test timed out after {}ms", timeout_ms.unwrap_or(0))
            } else {
                vm.format_error_with_source(&e, Some(display_file), Some(source))
            };
            TestCaseResult {
                name: display_name.to_string(),
                file: display_file.to_string(),
                ok: false,
                error: Some(err_msg),
                stdout: vm.stdout,
                duration_ms,
            }
        }
    }
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn run_file_tests_aot(
    module: &crate::ir::CompiledModule,
    source_path: &Path,
    display_file: &str,
    tests: &[(String, String)],
    timeout_ms: Option<u64>,
) -> Vec<TestCaseResult> {
    let bin_name = format!(
        "prefix_test_aot_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let bin_path = std::env::temp_dir().join(bin_name);
    let _guard = TempFileGuard(bin_path.clone());

    let opts = AotBuildOptions {
        source_dir: source_path.parent().map(Path::to_path_buf),
        ..Default::default()
    };
    if let Err(e) = build_aot_harness_binary(module, &bin_path, &opts, AotHarnessMode::TestRunner) {
        return tests
            .iter()
            .map(|(_, disp)| TestCaseResult {
                name: disp.clone(),
                file: display_file.to_string(),
                ok: false,
                error: Some(format!("AOT build failed: {e}")),
                stdout: Vec::new(),
                duration_ms: 0.0,
            })
            .collect();
    }

    let mut out = Vec::with_capacity(tests.len());
    for (fn_name, disp_name) in tests {
        let t0 = Instant::now();
        let mut child = match Command::new(&bin_path)
            .arg(fn_name)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                out.push(TestCaseResult {
                    name: disp_name.clone(),
                    file: display_file.to_string(),
                    ok: false,
                    error: Some(format!("failed to spawn AOT test binary: {e}")),
                    stdout: Vec::new(),
                    duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
                });
                continue;
            }
        };

        let mut timed_out = false;
        if let Some(ms) = timeout_ms {
            let deadline = Instant::now() + Duration::from_millis(ms);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) => {
                        if Instant::now() >= deadline {
                            let _ = child.kill();
                            timed_out = true;
                            break;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        }

        let output = child.wait_with_output();
        let duration_ms = t0.elapsed().as_secs_f64() * 1000.0;

        match output {
            Ok(o) => {
                let stdout: Vec<String> = String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .map(str::to_string)
                    .collect();
                if timed_out {
                    out.push(TestCaseResult {
                        name: disp_name.clone(),
                        file: display_file.to_string(),
                        ok: false,
                        error: Some(format!("test timed out after {}ms", timeout_ms.unwrap_or(0))),
                        stdout,
                        duration_ms,
                    });
                } else if o.status.success() {
                    out.push(TestCaseResult {
                        name: disp_name.clone(),
                        file: display_file.to_string(),
                        ok: true,
                        error: None,
                        stdout,
                        duration_ms,
                    });
                } else {
                    let stderr = String::from_utf8_lossy(&o.stderr).trim().to_string();
                    out.push(TestCaseResult {
                        name: disp_name.clone(),
                        file: display_file.to_string(),
                        ok: false,
                        error: Some(if stderr.is_empty() {
                            format!("exited with status {}", o.status)
                        } else {
                            stderr
                        }),
                        stdout,
                        duration_ms,
                    });
                }
            }
            Err(e) => {
                out.push(TestCaseResult {
                    name: disp_name.clone(),
                    file: display_file.to_string(),
                    ok: false,
                    error: Some(format!("failed waiting on AOT test process: {e}")),
                    stdout: Vec::new(),
                    duration_ms,
                });
            }
        }
    }
    out
}
