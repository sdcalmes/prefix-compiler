//! Built-in micro-benchmarking runner (`prefix-compiler bench <file> [--aot] [--compare] [--json]`).
//!
//! Discovers zero-arg `fn bench_*` functions (or falls back to `main` / script body when none
//! are present), runs configurable warmup and measured iterations on Tier 2 VM and/or Tier 3 AOT
//! native binaries, and reports min / median / mean / p95 / max latency and ops/sec.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use crate::aot::{AotBuildOptions, AotHarnessMode, build_aot_harness_binary};
use crate::ast::TopItem;
use crate::compiler::CompileOptions;
use crate::decoder::verify_module;
use crate::docgen::collect_plang_files;
use crate::ir::SidecarTables;
use crate::json_util::{json_f64, json_str};
use crate::modules::compile_file_with_options;
use crate::parser::parse;
use crate::vm::Vm;

#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub warmup: usize,
    pub iterations: usize,
    pub aot: bool,
    pub compare: bool,
    pub filter: Option<String>,
}

impl Default for BenchOptions {
    fn default() -> Self {
        Self {
            warmup: 3,
            iterations: 10,
            aot: false,
            compare: false,
            filter: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchCaseResult {
    pub name: String,
    pub file: String,
    pub backend: String,
    pub warmup: usize,
    pub iterations: usize,
    pub min_ms: f64,
    pub median_ms: f64,
    pub mean_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub ops_per_sec: f64,
}

#[derive(Debug, Clone)]
pub struct BenchReport {
    pub cases: Vec<BenchCaseResult>,
}

impl BenchReport {
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "{:<28} {:<6} {:>7} {:>10} {:>10} {:>10} {:>12}",
            "Benchmark", "Tier", "Iters", "Median ms", "p95 ms", "Min ms", "Ops/sec"
        );
        let _ = writeln!(out, "{}", "-".repeat(88));
        for c in &self.cases {
            let _ = writeln!(
                out,
                "{:<28} {:<6} {:>7} {:>10.3} {:>10.3} {:>10.3} {:>12.1}",
                c.name, c.backend, c.iterations, c.median_ms, c.p95_ms, c.min_ms, c.ops_per_sec
            );
        }
        out
    }

    pub fn to_json(&self) -> String {
        let mut out = String::from("{\"benchmarks\":[");
        for (i, c) in self.cases.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"file\":{},\"backend\":{},\"warmup\":{},\"iterations\":{},\"min_ms\":{},\"median_ms\":{},\"mean_ms\":{},\"p95_ms\":{},\"max_ms\":{},\"ops_per_sec\":{}}}",
                json_str(&c.name),
                json_str(&c.file),
                json_str(&c.backend),
                c.warmup,
                c.iterations,
                json_f64(c.min_ms),
                json_f64(c.median_ms),
                json_f64(c.mean_ms),
                json_f64(c.p95_ms),
                json_f64(c.max_ms),
                json_f64(c.ops_per_sec)
            );
        }
        out.push_str("]}");
        out
    }
}

/// Discover zero-arg `fn bench_*` functions in source; if none exist and `fallback_main` is true,
/// falls back to `main` (if defined) or `<main>` (top-level script).
pub fn discover_benchmarks(source: &str, fallback_main: bool) -> Result<Vec<String>, String> {
    let prog = parse(source).map_err(|e| e.to_string())?;
    let mut benches = Vec::new();
    let mut has_main = false;
    let mut has_top_stmts = false;
    for item in prog.items {
        match item {
            TopItem::FnDecl { name, params, .. } if params.is_empty() => {
                if name.starts_with("bench_") {
                    benches.push(name);
                } else if name == "main" {
                    has_main = true;
                }
            }
            TopItem::Stmt(_) => has_top_stmts = true,
            _ => {}
        }
    }
    if benches.is_empty() && fallback_main && (has_main || has_top_stmts) {
        benches.push("main".to_string());
    }
    Ok(benches)
}

pub fn run_benchmarks(path: &Path, opts: &BenchOptions) -> Result<BenchReport, String> {
    let files = collect_plang_files(path)?;
    let single_file = path.is_file();
    let base = if path.is_dir() {
        Some(path)
    } else {
        path.parent().filter(|p| !p.as_os_str().is_empty())
    };

    let iters = opts.iterations.max(1);
    let mut cases = Vec::new();

    for file in files {
        let display_file = base
            .and_then(|b| file.strip_prefix(b).ok())
            .unwrap_or(&file)
            .to_string_lossy()
            .into_owned();
        let src = fs::read_to_string(&file)
            .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
        let discovered = discover_benchmarks(&src, single_file)?;
        let matching: Vec<String> = discovered
            .into_iter()
            .filter(|name| match &opts.filter {
                Some(pat) => name.contains(pat),
                None => true,
            })
            .collect();
        if matching.is_empty() {
            continue;
        }

        let module = compile_file_with_options(
            &file,
            SidecarTables::new(),
            CompileOptions {
                emit_source_map: false,
                bare_script_expr: false,
            },
        )
        .map_err(|e| e.to_string())?;
        verify_module(&module).map_err(|e| e.to_string())?;

        let run_vm = !opts.aot || opts.compare;
        let run_aot = opts.aot || opts.compare;

        if run_vm {
            for bname in &matching {
                let samples_ns = bench_fn_vm(&module, bname, opts.warmup, iters)?;
                cases.push(summarize_samples(
                    bname,
                    &display_file,
                    "vm",
                    opts.warmup,
                    &samples_ns,
                ));
            }
        }
        if run_aot {
            let aot_cases = bench_file_aot(&module, &file, &display_file, &matching, opts.warmup, iters)?;
            cases.extend(aot_cases);
        }
    }

    Ok(BenchReport { cases })
}

fn bench_fn_vm(
    module: &crate::ir::CompiledModule,
    fn_name: &str,
    warmup: usize,
    iterations: usize,
) -> Result<Vec<u128>, String> {
    let mut vm = Vm::new(module.clone()).map_err(|e| e.to_string())?;
    let call_once = |vm: &mut Vm| -> Result<(), String> {
        vm.stdout.clear();
        if fn_name == "main" {
            vm.run_main().map(|_| ()).map_err(|e| e.to_string())
        } else {
            vm.call_by_name(fn_name, vec![])
                .map(|_| ())
                .map_err(|e| e.to_string())
        }
    };

    for _ in 0..warmup {
        call_once(&mut vm)?;
    }
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let t0 = Instant::now();
        call_once(&mut vm)?;
        samples.push(t0.elapsed().as_nanos());
    }
    Ok(samples)
}

struct TempBinGuard(PathBuf);
impl Drop for TempBinGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn bench_file_aot(
    module: &crate::ir::CompiledModule,
    source_path: &Path,
    display_file: &str,
    benches: &[String],
    warmup: usize,
    iterations: usize,
) -> Result<Vec<BenchCaseResult>, String> {
    let bin_name = format!(
        "prefix_bench_aot_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    );
    let bin_path = std::env::temp_dir().join(bin_name);
    let _guard = TempBinGuard(bin_path.clone());

    let aot_opts = AotBuildOptions {
        source_dir: source_path.parent().map(Path::to_path_buf),
        ..Default::default()
    };
    build_aot_harness_binary(module, &bin_path, &aot_opts, AotHarnessMode::BenchRunner)?;

    let mut out = Vec::with_capacity(benches.len());
    for bname in benches {
        let output = Command::new(&bin_path)
            .arg(bname)
            .arg(warmup.to_string())
            .arg(iterations.to_string())
            .output()
            .map_err(|e| format!("failed to run AOT bench binary: {e}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("AOT benchmark `{bname}` failed: {stderr}"));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut samples = Vec::with_capacity(iterations);
        for line in stdout.lines() {
            if let Some(ns_str) = line.strip_prefix("__BENCH_NS__:")
                && let Ok(ns) = ns_str.trim().parse::<u128>()
            {
                samples.push(ns);
            }
        }
        if samples.is_empty() {
            return Err(format!(
                "AOT benchmark `{bname}` produced no timing samples"
            ));
        }
        out.push(summarize_samples(bname, display_file, "aot", warmup, &samples));
    }
    Ok(out)
}

fn summarize_samples(
    name: &str,
    file: &str,
    backend: &str,
    warmup: usize,
    samples_ns: &[u128],
) -> BenchCaseResult {
    let mut sorted = samples_ns.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    let min_ns = sorted[0] as f64;
    let max_ns = sorted[n - 1] as f64;
    let median_ns = if n % 2 == 1 {
        sorted[n / 2] as f64
    } else {
        (sorted[n / 2 - 1] as f64 + sorted[n / 2] as f64) / 2.0
    };
    let p95_idx = ((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1);
    let p95_ns = sorted[p95_idx] as f64;
    let mean_ns = sorted.iter().map(|&v| v as f64).sum::<f64>() / n as f64;

    let min_ms = min_ns / 1_000_000.0;
    let median_ms = median_ns / 1_000_000.0;
    let mean_ms = mean_ns / 1_000_000.0;
    let p95_ms = p95_ns / 1_000_000.0;
    let max_ms = max_ns / 1_000_000.0;
    let ops_per_sec = if median_ns > 0.0 {
        1_000_000_000.0 / median_ns
    } else {
        0.0
    };

    BenchCaseResult {
        name: name.to_string(),
        file: file.to_string(),
        backend: backend.to_string(),
        warmup,
        iterations: n,
        min_ms,
        median_ms,
        mean_ms,
        p95_ms,
        max_ms,
        ops_per_sec,
    }
}
