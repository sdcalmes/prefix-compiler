//! Zero-dependency stdio Model Context Protocol (MCP) JSON-RPC 2.0 server
//! (`prefix-compiler mcp`).
//!
//! Exposes typed MCP tools wrapping `check`, `run` (with timeout + stdin), `test`,
//! `doc`, `outline`, `fmt`, `stats`, and `profile` over newline-delimited JSON-RPC 2.0
//! on stdin/stdout (also accepting `Content-Length`-framed messages transparently).

use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufRead, Cursor, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use crate::compiler::{CompileOptions, compile_with_options};
use crate::decoder::verify_module;
use crate::diagnostics::{
    Diagnostic, LintOptions, Severity, compile_error_hint, diagnostics_to_json_array, lint_file,
    lint_source,
};
use crate::docgen::{
    format_doc_query_json, format_outline_json, generate_cheatsheet, outline_path, query_docs,
};
use crate::fmt_stats::{analyze_stats_file, analyze_stats_source, format_path, format_source};
use crate::ir::{CompiledModule, SidecarTables, Span};
use crate::json_util::{JsonValue, json_str, json_str_array, parse_json};
use crate::modules::compile_file_with_options;
use crate::test_runner::{TestOptions, run_tests};
use crate::vm::{Vm, VmError};

const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";
const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2024-11-05", "2025-03-26", "2025-06-18"];
const DEFAULT_RUN_TIMEOUT_MS: u64 = 30_000;

/// Run the MCP server on process stdin/stdout until EOF.
pub fn run_stdio_server() -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_stdio(stdin.lock(), stdout.lock())
}

/// Serve MCP JSON-RPC 2.0 requests from `reader` and write responses to `writer`.
pub fn serve_stdio<R: BufRead, W: Write>(mut reader: R, mut writer: W) -> io::Result<()> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Support optional Content-Length framing in addition to standard MCP NDJSON.
        let (payload, use_content_length) = if let Some(rest) =
            trimmed.strip_prefix("Content-Length:").or_else(|| trimmed.strip_prefix("content-length:"))
        {
            let content_len: usize = rest.trim().parse().unwrap_or(0);
            // Drain remaining header lines until blank line
            loop {
                line.clear();
                let h = reader.read_line(&mut line)?;
                if h == 0 || line.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0u8; content_len];
            reader.read_exact(&mut body)?;
            let s = String::from_utf8_lossy(&body).into_owned();
            (s, true)
        } else {
            (trimmed.to_string(), false)
        };

        if let Some(resp) = handle_json_rpc_message(&payload) {
            if use_content_length {
                write!(writer, "Content-Length: {}\r\n\r\n{}", resp.len(), resp)?;
            } else {
                writeln!(writer, "{resp}")?;
            }
            writer.flush()?;
        }
    }
    Ok(())
}

/// Process one JSON-RPC 2.0 message string and return an optional JSON response string.
/// Notifications (messages without an `"id"`) return `None`.
pub fn handle_json_rpc_message(raw: &str) -> Option<String> {
    let msg = match parse_json(raw) {
        Ok(v) => v,
        Err(e) => {
            return Some(json_rpc_error(
                &JsonValue::Null,
                -32700,
                &format!("Parse error: {e}"),
            ));
        }
    };

    let id = msg.get("id");
    let method = match msg.get("method").and_then(JsonValue::as_str) {
        Some(m) => m,
        None => {
            return id.map(|id_val| json_rpc_error(id_val, -32600, "Invalid Request: missing method"));
        }
    };

    // Notifications (no `id` field) must not receive a response per JSON-RPC 2.0.
    let id_val = id?;

    let params = msg.get("params");

    match method {
        "initialize" => {
            let requested = params
                .and_then(|p| p.get("protocolVersion"))
                .and_then(JsonValue::as_str)
                .unwrap_or(DEFAULT_PROTOCOL_VERSION);
            let negotiated = if SUPPORTED_PROTOCOL_VERSIONS.contains(&requested) {
                requested
            } else {
                DEFAULT_PROTOCOL_VERSION
            };
            let result = format!(
                "{{\"protocolVersion\":{},\"capabilities\":{{\"tools\":{{}}}},\"serverInfo\":{{\"name\":\"prefix-compiler\",\"version\":{}}}}}",
                json_str(negotiated),
                json_str(env!("CARGO_PKG_VERSION"))
            );
            Some(json_rpc_ok(id_val, &result))
        }
        "ping" => Some(json_rpc_ok(id_val, "{}")),
        "tools/list" => Some(json_rpc_ok(id_val, &tools_list_json())),
        "tools/call" => {
            let Some(params_obj) = params else {
                return Some(json_rpc_error(id_val, -32602, "Invalid params: missing params"));
            };
            let Some(name) = params_obj.get("name").and_then(JsonValue::as_str) else {
                return Some(json_rpc_error(id_val, -32602, "Invalid params: missing tool name"));
            };
            let empty_args = JsonValue::Object(Vec::new());
            let args = params_obj.get("arguments").unwrap_or(&empty_args);
            match dispatch_tool(name, args) {
                Ok((payload, is_error)) => {
                    let result = format!(
                        "{{\"content\":[{{\"type\":\"text\",\"text\":{}}}],\"isError\":{}}}",
                        json_str(&payload),
                        is_error
                    );
                    Some(json_rpc_ok(id_val, &result))
                }
                Err(unknown_msg) => Some(json_rpc_error(id_val, -32602, &unknown_msg)),
            }
        }
        other => Some(json_rpc_error(
            id_val,
            -32601,
            &format!("Method not found: {other}"),
        )),
    }
}

fn json_rpc_ok(id: &JsonValue, result_json: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"result\":{result_json}}}",
        id.to_json()
    )
}

fn json_rpc_error(id: &JsonValue, code: i32, message: &str) -> String {
    format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":{},\"error\":{{\"code\":{code},\"message\":{}}}}}",
        id.to_json(),
        json_str(message)
    )
}

fn tools_list_json() -> String {
    // Raw JSON schema definitions for all 8 prefix-compiler MCP tools.
    let tools = r#"{"tools":[
{"name":"check","description":"Parse, statically lint (gotchas L001-L009, optional perf P001-P004), compile, and grammar-verify a .plang file or inline source snippet. Returns structured JSON diagnostics with line/col/hints.","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Path to a .plang file"},"source":{"type":"string","description":"Inline .plang source code (alternative to path)"},"perf":{"type":"boolean","description":"Enable performance lint rules (P001-P004)"},"lint_only":{"type":"boolean","description":"Only run static linter without compilation"}}}},
{"name":"run","description":"Compile, verify, and execute a .plang file, .plbc binary, or inline .plang source on the Tier 2 VM with optional stdin and timeout_ms. Returns JSON with ok, exit_code, value, stdout, timed_out, error, and diagnostics.","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Path to a .plang or .plbc file"},"source":{"type":"string","description":"Inline .plang source code (alternative to path)"},"stdin":{"type":"string","description":"Optional stdin content provided to io.stdin() / io.read_line()"},"timeout_ms":{"type":"integer","description":"Execution timeout in milliseconds (default 30000; 0 disables timeout)"}}}},
{"name":"test","description":"Discover and run `fn test_*` and `test \"...\"` cases across a .plang file or directory on the VM (or AOT with aot=true). Returns structured JSON results and assertion diffs.","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Path to a .plang file or directory containing tests"},"filter":{"type":"string","description":"Optional substring filter for test names"},"timeout_ms":{"type":"integer","description":"Per-test timeout in milliseconds"},"aot":{"type":"boolean","description":"Run tests compiled to Tier 3 AOT native binary"}},"required":["path"]}},
{"name":"doc","description":"Return the compact .plang cheatsheet (when cheatsheet=true or query omitted) or structured stdlib documentation for a symbol, namespace (e.g. 'bytes.'), or keyword.","inputSchema":{"type":"object","properties":{"query":{"type":"string","description":"Intrinsic name, namespace (e.g. 'fs.'), or search keyword"},"cheatsheet":{"type":"boolean","description":"Return the compact ~500-token .plang language cheatsheet"}}}},
{"name":"outline","description":"Extract a compact interface outline (imports, types, exported functions, HTTP routes, tests) for a .plang file or directory without reading full implementations.","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Path to a .plang file or directory"},"include_private":{"type":"boolean","description":"Include non-pub functions and types"}},"required":["path"]}},
{"name":"fmt","description":"Canonically format .plang source code or files into minimal-token idiomatic style (pipes, +=, ?., ??, {a b}, .push/.pop()) while preserving comments and names.","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Path to a .plang file or directory"},"source":{"type":"string","description":"Inline .plang source code to format"},"check":{"type":"boolean","description":"Check formatting without modifying files"},"write":{"type":"boolean","description":"Overwrite modified files in place"}}}},
{"name":"stats","description":"Analyze Prefix IR token count, .plbc bytecode size, per-function token hotspots, and actionable token-reduction suggestions (e.g., loops collapsible into pipes).","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Path to a .plang file"},"source":{"type":"string","description":"Inline .plang source code (alternative to path)"}}}},
{"name":"profile","description":"Execute a .plang file or inline source under the Tier 2 VM profiler and return per-function call counts, inclusive/self timing, opcode counts, and heap allocation breakdown.","inputSchema":{"type":"object","properties":{"path":{"type":"string","description":"Path to a .plang or .plbc file"},"source":{"type":"string","description":"Inline .plang source code (alternative to path)"},"stdin":{"type":"string","description":"Optional stdin content"},"timeout_ms":{"type":"integer","description":"Execution timeout in milliseconds (default 30000; 0 disables timeout)"}}}}
]}"#;
    tools.replace('\n', "")
}

/// Dispatch an MCP `tools/call` invocation.
/// Returns `Ok((json_text, is_error))` or `Err(invalid_params_message)` for unknown tool names.
fn dispatch_tool(name: &str, args: &JsonValue) -> Result<(String, bool), String> {
    match name {
        "check" => Ok(tool_check(args)),
        "run" => Ok(tool_run(args)),
        "test" => Ok(tool_test(args)),
        "doc" => Ok(tool_doc(args)),
        "outline" => Ok(tool_outline(args)),
        "fmt" => Ok(tool_fmt(args)),
        "stats" => Ok(tool_stats(args)),
        "profile" => Ok(tool_profile(args)),
        other => Err(format!("Unknown tool: {other}")),
    }
}

fn tool_error_json(msg: &str) -> (String, bool) {
    (format!("{{\"ok\":false,\"error\":{}}}", json_str(msg)), true)
}

fn tool_check(args: &JsonValue) -> (String, bool) {
    let path = args.get("path").and_then(JsonValue::as_str);
    let source = args.get("source").and_then(JsonValue::as_str);
    let perf = args.get("perf").and_then(JsonValue::as_bool).unwrap_or(false);
    let lint_only = args
        .get("lint_only")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let lint_opts = LintOptions { perf };

    let (file_label, src) = match (path, source) {
        (Some(p), _) => match fs::read_to_string(p) {
            Ok(s) => (Some(p.to_string()), s),
            Err(e) => return tool_error_json(&format!("failed to read `{p}`: {e}")),
        },
        (None, Some(s)) => (Some("<inline>".to_string()), s.to_string()),
        (None, None) => return tool_error_json("`check` requires either `path` or `source`"),
    };

    let mut diags: Vec<Diagnostic> = Vec::new();
    let lint_res = if let Some(p) = path {
        lint_file(Path::new(p), lint_opts)
    } else {
        lint_source(&src, file_label.as_deref(), lint_opts)
    };
    match lint_res {
        Ok(mut ds) => diags.append(&mut ds),
        Err(parse_diag) => {
            diags.push(*parse_diag);
            let body = format!(
                "{{\"ok\":false,\"tokens\":0,\"diagnostics\":{}}}",
                diagnostics_to_json_array(&diags)
            );
            return (body, false);
        }
    }

    let mut tokens = 0usize;
    let mut ok = true;
    if !lint_only {
        let comp_res = if let Some(p) = path {
            compile_file_with_options(Path::new(p), SidecarTables::new(), CompileOptions::default())
        } else {
            compile_with_options(&src, SidecarTables::new(), CompileOptions::default())
        };
        match comp_res {
            Ok(module) => {
                tokens = module.tokens.len();
                if let Err(e) = verify_module(&module) {
                    ok = false;
                    diags.push(Diagnostic::new(
                        file_label.clone(),
                        Span::default(),
                        Severity::Error,
                        "E_VERIFY",
                        e.to_string(),
                        None,
                    ));
                }
            }
            Err(ce) => {
                ok = false;
                let hint = compile_error_hint(&ce.message);
                diags.push(Diagnostic::new(
                    file_label.clone(),
                    ce.span,
                    Severity::Error,
                    "E_COMPILE",
                    ce.message,
                    hint,
                ));
            }
        }
    }

    let has_errors = !ok || diags.iter().any(|d| d.severity == Severity::Error);
    let body = format!(
        "{{\"ok\":{},\"tokens\":{},\"diagnostics\":{}}}",
        !has_errors,
        tokens,
        diagnostics_to_json_array(&diags)
    );
    (body, false)
}

fn compile_from_args(args: &JsonValue) -> Result<(CompiledModule, Option<String>), (String, bool)> {
    let path = args.get("path").and_then(JsonValue::as_str);
    let source = args.get("source").and_then(JsonValue::as_str);
    match (path, source) {
        (Some(p), _) if p.ends_with(".plbc") => {
            let bytes = fs::read(p).map_err(|e| tool_error_json(&format!("failed to read `{p}`: {e}")))?;
            let module = CompiledModule::from_bytes(&bytes).map_err(|e| tool_error_json(&e))?;
            Ok((module, Some(p.to_string())))
        }
        (Some(p), _) => {
            let module = compile_file_with_options(
                Path::new(p),
                SidecarTables::new(),
                CompileOptions::default(),
            )
            .map_err(|ce| {
                let d = Diagnostic::new(
                    Some(p.to_string()),
                    ce.span,
                    Severity::Error,
                    "E_COMPILE",
                    ce.message.clone(),
                    compile_error_hint(&ce.message),
                );
                (
                    format!(
                        "{{\"ok\":false,\"exit_code\":1,\"stdout\":[],\"timed_out\":false,\"error\":{},\"diagnostics\":[{}]}}",
                        json_str(&ce.to_string()),
                        d.to_json()
                    ),
                    false,
                )
            })?;
            Ok((module, Some(p.to_string())))
        }
        (None, Some(s)) => {
            let module = compile_with_options(s, SidecarTables::new(), CompileOptions::default())
                .map_err(|ce| {
                    let d = Diagnostic::new(
                        Some("<inline>".to_string()),
                        ce.span,
                        Severity::Error,
                        "E_COMPILE",
                        ce.message.clone(),
                        compile_error_hint(&ce.message),
                    );
                    (
                        format!(
                            "{{\"ok\":false,\"exit_code\":1,\"stdout\":[],\"timed_out\":false,\"error\":{},\"diagnostics\":[{}]}}",
                            json_str(&ce.to_string()),
                            d.to_json()
                        ),
                        false,
                    )
                })?;
            Ok((module, Some("<inline>".to_string())))
        }
        (None, None) => Err(tool_error_json("requires either `path` or `source`")),
    }
}

fn run_vm_with_timeout(
    vm: &mut Vm,
    timeout_ms: Option<u64>,
) -> (Result<crate::vm::Value, VmError>, bool) {
    let cancel = Arc::new(AtomicBool::new(false));
    let watchdog = if let Some(ms) = timeout_ms.filter(|&m| m > 0) {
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

    let res = vm.run_main();
    let timed_out = cancel.load(Ordering::Acquire);

    if let Some((done_pair, handle)) = watchdog {
        let (lock, cvar) = &*done_pair;
        *lock.lock().unwrap() = true;
        cvar.notify_one();
        let _ = handle.join();
    }

    (res, timed_out)
}

fn tool_run(args: &JsonValue) -> (String, bool) {
    let (module, file_label) = match compile_from_args(args) {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };
    if let Err(e) = verify_module(&module) {
        let d = Diagnostic::new(
            file_label,
            Span::default(),
            Severity::Error,
            "E_VERIFY",
            e.to_string(),
            None,
        );
        return (
            format!(
                "{{\"ok\":false,\"exit_code\":1,\"stdout\":[],\"timed_out\":false,\"error\":{},\"diagnostics\":[{}]}}",
                json_str(&e.to_string()),
                d.to_json()
            ),
            false,
        );
    }

    let mut vm = match Vm::new(module) {
        Ok(v) => v,
        Err(e) => return tool_error_json(&e.to_string()),
    };
    vm.live_stdout = false;
    if let Some(stdin_str) = args.get("stdin").and_then(JsonValue::as_str) {
        vm.stdin_override = Some(Cursor::new(stdin_str.as_bytes().to_vec()));
    }
    let timeout_ms = args
        .get("timeout_ms")
        .and_then(JsonValue::as_u64)
        .or(Some(DEFAULT_RUN_TIMEOUT_MS));

    let (res, timed_out) = run_vm_with_timeout(&mut vm, timeout_ms);
    match res {
        Ok(val) => {
            let exit_code = vm.exit_code.unwrap_or(0);
            let val_str = val.format_with_tables(&vm.module.tables);
            let body = format!(
                "{{\"ok\":true,\"exit_code\":{},\"value\":{},\"stdout\":{},\"timed_out\":false,\"diagnostics\":[]}}",
                exit_code,
                json_str(&val_str),
                json_str_array(&vm.stdout)
            );
            (body, false)
        }
        Err(e) => {
            let err_msg = if timed_out {
                format!("execution timed out after {}ms", timeout_ms.unwrap_or(0))
            } else {
                e.to_string()
            };
            let code = if timed_out {
                "E_TIMEOUT"
            } else {
                match &e {
                    VmError::UncaughtThrow(_) => "E_UNCAUGHT",
                    VmError::Runtime(_) => "E_RUNTIME",
                }
            };
            let mut d = Diagnostic::new(
                file_label,
                vm.last_error_span.unwrap_or_default(),
                Severity::Error,
                code,
                err_msg.clone(),
                if timed_out { None } else { Vm::error_hint(&e) },
            );
            d.stack = vm.last_error_stack.clone();
            let body = format!(
                "{{\"ok\":false,\"exit_code\":1,\"stdout\":{},\"timed_out\":{},\"error\":{},\"diagnostics\":[{}]}}",
                json_str_array(&vm.stdout),
                timed_out,
                json_str(&err_msg),
                d.to_json()
            );
            (body, false)
        }
    }
}

fn tool_test(args: &JsonValue) -> (String, bool) {
    let Some(path) = args.get("path").and_then(JsonValue::as_str) else {
        return tool_error_json("`test` requires `path`");
    };
    let opts = TestOptions {
        filter: args
            .get("filter")
            .and_then(JsonValue::as_str)
            .map(str::to_string),
        timeout_ms: args.get("timeout_ms").and_then(JsonValue::as_u64),
        aot: args.get("aot").and_then(JsonValue::as_bool).unwrap_or(false),
    };
    match run_tests(Path::new(path), &opts) {
        Ok(report) => (report.to_json(), false),
        Err(e) => tool_error_json(&e),
    }
}

fn tool_doc(args: &JsonValue) -> (String, bool) {
    let cheatsheet = args
        .get("cheatsheet")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let query = args.get("query").and_then(JsonValue::as_str);
    if cheatsheet || query.is_none() {
        let sheet = generate_cheatsheet();
        (format!("{{\"cheatsheet\":{}}}", json_str(&sheet)), false)
    } else if let Some(q) = query {
        let res = query_docs(q);
        (format_doc_query_json(&res), false)
    } else {
        unreachable!()
    }
}

fn tool_outline(args: &JsonValue) -> (String, bool) {
    let Some(path) = args.get("path").and_then(JsonValue::as_str) else {
        return tool_error_json("`outline` requires `path`");
    };
    let include_private = args
        .get("include_private")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    match outline_path(Path::new(path), include_private) {
        Ok(out) => (format_outline_json(&out), false),
        Err(e) => tool_error_json(&e),
    }
}

fn tool_fmt(args: &JsonValue) -> (String, bool) {
    let path = args.get("path").and_then(JsonValue::as_str);
    let source = args.get("source").and_then(JsonValue::as_str);
    let check = args.get("check").and_then(JsonValue::as_bool).unwrap_or(false);
    let write = args.get("write").and_then(JsonValue::as_bool).unwrap_or(false) && !check;

    match (path, source) {
        (Some(p), _) => match format_path(Path::new(p), write) {
            Ok(report) => {
                let include_content = !write && report.files.len() == 1;
                (report.to_json(include_content), false)
            }
            Err(e) => tool_error_json(&e),
        },
        (None, Some(s)) => match format_source(s) {
            Ok(formatted) => {
                let changed = formatted != s;
                let mut out = String::new();
                let _ = write!(
                    out,
                    "{{\"changed\":{},\"original_bytes\":{},\"formatted_bytes\":{},\"formatted\":{}}}",
                    changed,
                    s.len(),
                    formatted.len(),
                    json_str(&formatted)
                );
                (out, false)
            }
            Err(e) => tool_error_json(&e),
        },
        (None, None) => tool_error_json("`fmt` requires either `path` or `source`"),
    }
}

fn tool_stats(args: &JsonValue) -> (String, bool) {
    let path = args.get("path").and_then(JsonValue::as_str);
    let source = args.get("source").and_then(JsonValue::as_str);
    let res = match (path, source) {
        (Some(p), _) => analyze_stats_file(Path::new(p)),
        (None, Some(s)) => analyze_stats_source(s, Some("<inline>")),
        (None, None) => return tool_error_json("`stats` requires either `path` or `source`"),
    };
    match res {
        Ok(report) => (report.to_json(), false),
        Err(e) => tool_error_json(&e),
    }
}

fn tool_profile(args: &JsonValue) -> (String, bool) {
    let (module, _file_label) = match compile_from_args(args) {
        Ok(pair) => pair,
        Err(resp) => return resp,
    };
    if let Err(e) = verify_module(&module) {
        return tool_error_json(&e.to_string());
    }
    let mut vm = match Vm::new(module) {
        Ok(v) => v,
        Err(e) => return tool_error_json(&e.to_string()),
    };
    vm.live_stdout = false;
    vm.enable_profiler();
    if let Some(stdin_str) = args.get("stdin").and_then(JsonValue::as_str) {
        vm.stdin_override = Some(Cursor::new(stdin_str.as_bytes().to_vec()));
    }
    let timeout_ms = args
        .get("timeout_ms")
        .and_then(JsonValue::as_u64)
        .or(Some(DEFAULT_RUN_TIMEOUT_MS));

    let (res, timed_out) = run_vm_with_timeout(&mut vm, timeout_ms);
    match res {
        Ok(_) => match vm.profile_report() {
            Some(rep) => (rep.to_json(), false),
            None => tool_error_json("profiler did not produce a report"),
        },
        Err(e) => {
            if timed_out {
                tool_error_json(&format!(
                    "profile execution timed out after {}ms",
                    timeout_ms.unwrap_or(0)
                ))
            } else {
                tool_error_json(&e.to_string())
            }
        }
    }
}
