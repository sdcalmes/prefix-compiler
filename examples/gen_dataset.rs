//! Verified synthetic dataset generator for fine-tuning Qwen3.5-4B / 9B (Path 1: English DSL via
//! mlx-lm, Path 2: Native 4,120-token Prefix IR with VocabMask).
//!
//! Covers 43 task families across 3 difficulty tiers (easy / medium / hard) and 5 task formats
//! (from-scratch function, multi-function micro-app, multi-file architecture/consumption/refactoring,
//! bug-fix/code-repair, and refactoring), spanning all 64 core opcodes, #0–#125 standard library
//! intrinsics, extended stdlib (`bytes.extend`, `bytes.index_from`, `bytes.fill`, `bytes.copy_into`,
//! endian u16/u32 helpers, `list.fill`, `ushr`, `zlib.*`, `crypto.crc32`/`adler32`,
//! `http.parse_multipart`, `url.parse_query`, `http.start`/`close`), built-in types T:0–T:15,
//! hex/binary/separator literals, `_` discard binders, module-level `const` / `pub const`, and
//! multi-module linking (`use` / `pub fn` / `pub type` / `pub const`).
//!
//! Every generated example is compiled (via `compile` or `compile_file`), verified with
//! `verify_module` (520-byte `VocabMask`), deduplicated globally across all splits (zero
//! intra-split duplicates and zero train/valid/test leakage), and executed live in the VM against
//! its test driver before being written to disk.
//!
//! Usage:
//!   cargo run --release --example gen_dataset -- --out training/data --count 8600 --seed 42

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use prefix_compiler::{Vm, VocabId, compile, compile_file, verify_module};

pub const SYSTEM_PROMPT: &str = concat!(
    "You are an expert programmer in the v0.1 Prefix DSL (indentation-based English DSL). ",
    "Output ONLY valid v0.1 DSL code with no markdown fences or explanation.\n",
    "Core rules: indentation blocks (2 spaces); `use mod` / `const K = expr` / `pub const K = expr` / `pub fn` / `pub type` for modules (module `const` bindings are immutable and evaluated once at startup); `fn name p0 p1` for functions; `fn x -> expr` or `fn -> expr` for closures; ",
    "`x = val` binds/reassigns; `+=` `-=` `*=` mutate; `ret expr` returns early; `if`/`elif`/`else`, `match x` (`pat -> expr`), ",
    "`for x in iter` / `for _ in 0..n`, `while cond`, `break`, `continue`, `try`/`catch e`/`fail`, `defer` (LIFO cleanup); `say raw text` and `out expr`; ",
    "numbers support hex `0xFF`, binary `0b1010_0101`, and `_` separators `1_000_000`; arithmetic `+ - * / // % ** -` is strictly numeric; bitwise `band`, `bor`, `bxor`, `bnot`, `shl`, `shr`, `ushr x n` (unsigned logical right shift); string interpolation `\"$a\"` / `\"${a + b}\"`; ",
    "lists `[a b]` (comma-separate closure elements `[fn -> e1, fn -> e2]`, `list.fill n val`), records `{a: 1 b}` (and `{buf: bytes.new 0}`), dicts `dict{\"k\": v}`, sets `set()` / `set xs` (`set` type: `set.add`, `set.del`, `set.union`, `set.inter`, `set.diff`), ranges `0..n`, slices `xs[a..b]`, `len xs`, `x in xs`, `xs.push v`, `pop xs` / `xs.pop()`, `del col k`, `obj?.k`, `a ?? b`; ",
    "pipes `xs | keep it > 0 | map it * 2 | find it.id == id | fold 0 fn a b -> a + b | any it > 0 | all it > 0 | sort | group it.k | uniq | take n | drop n | concat ys | rev | zip ys | enum | sum`; ",
    "records/dicts `keys`, `vals`, `copy`, `merge`; ",
    "strings `split`, `join`, `trim`, `lower`, `upper`, `replace`, `starts`, `ends`, `index`, `repeat`, `chr`, `ord`, `str.lines`, `url.encode`, `url.decode`, `url.parse_query`; ",
    "bytes (`bytes` type): `bytes.new`, `bytes.from_str`, `bytes.to_str`, `bytes.b64_enc`, `bytes.b64_dec`, `bytes.hex_enc`, `bytes.hex_dec`, `bytes.extend`, `bytes.index_from`, `bytes.fill`, `bytes.copy_into`, `bytes.u16_be`, `bytes.u32_be`, `bytes.u16_le`, `bytes.u32_le`, `bytes.push_u16_be`, `bytes.push_u32_be`, `bytes.push_u16_le`, `bytes.push_u32_le`; ",
    "compression: `zlib.compress`, `zlib.decompress`, `zlib.deflate`, `zlib.inflate`, `zlib.gzip`, `zlib.gunzip`; ",
    "crypto: `crypto.sha256`, `crypto.hmac_sha256`, `crypto.random_bytes`, `crypto.eq`, `crypto.crc32`, `crypto.adler32`; ",
    "fs/cli/proc: `fs.read`, `fs.write`, `fs.read_bytes`, `fs.write_bytes`, `fs.exists`, `fs.list`, `fs.remove`, `fs.mkdir`, `fs.stat`, `io.stdin`, `io.read_line`, `proc.run`, `proc.exit`; ",
    "http routes `get \"/path/:id:int\" req`, `post`/`put`/`patch`/`del`, `http.use fn req next -> ...`, `http.start [host] port` (`{host port url close}`), `http.close srv`, `http.send 200 body [headers]`, `http.err 400 \"msg\"`, `http.parse_multipart ct body` (`req.method`, `req.headers`, `req.query`, `req.query_params`, `req.bytes`, `req.multipart`); ",
    "http client `http.fetch url` / `http.fetch url {method: \"POST\" headers: dict{\"X-Token\": tok} json: body timeout_ms: 2000}` returning `{status ok headers body bytes json}`; ",
    "raw tcp: `net.tcp_listen host port`, `net.tcp_accept srv [timeout_ms]`, `net.tcp_connect host port [timeout_ms]`, `net.read sock max_bytes [timeout_ms]`, `net.write sock data`, `net.close handle`; ",
    "regex (`regex` type): `re.compile pat`, `re.match pat_or_re text`, `re.find pat_or_re text` (`{text start end groups}`), `re.find_all pat_or_re text`, `re.replace pat_or_re text repl`; ",
    "concurrency: `task.all`, `task.race`, `task.timeout ms fn -> ...`, `chan.new`/`chan.send`/`chan.recv`/`chan.close` (`chan` type), `atom.new`/`atom.get`/`atom.set`/`atom.swap` (`atom` type); ",
    "json `json.parse`, `json.dump`; env/time `env.get`, `env.args`, `time.now`, `time.sleep`, `time.fmt`; ",
    "math/conversions `int`, `float`, `str`, `bool`, `type`, `abs`, `min`, `max`, `round`, `floor`, `ceil`, `sqrt`, `clamp`, `sin`, `cos`, `atan2`, `log`, `exp`, `rand`.\n",
    "Multi-file projects: use `# === file: <name>.plang ===` headers to separate files, export cross-module APIs with `pub fn` / `pub type` / `pub const`, keep internal helpers/tables private (`fn` / `const`), and import via `use <mod>` + `<mod>.<sym>`."
);

struct Sample {
    category: &'static str,
    difficulty: &'static str,
    task_type: &'static str,
    prompt: String,
    dsl: String,
    test_driver: String,
    expected_stdout: Vec<String>,
}

struct FullSample {
    base: Sample,
    context_files: Vec<(String, String)>,
    entry_file: &'static str,
    min_files: usize,
}

impl From<Sample> for FullSample {
    fn from(base: Sample) -> Self {
        Self {
            base,
            context_files: Vec::new(),
            entry_file: "main.plang",
            min_files: 1,
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo)
    }
    fn irange(&mut self, lo: i64, hi: i64) -> i64 {
        lo + ((self.next_u64() as usize) % ((hi - lo) as usize)) as i64
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.range(0, items.len())]
    }
}

const NUM_FAMILIES: usize = 43;

fn gen_sample(rng: &mut Rng, family: usize) -> FullSample {
    match family % NUM_FAMILIES {
        0 => gen_math_fn(rng).into(),
        1 => gen_find_record(rng).into(),
        2 => gen_collection_pipe(rng).into(),
        3 => gen_concat_task(rng).into(),
        4 => gen_string_pipeline(rng).into(),
        5 => gen_stateful_handler(rng).into(),
        6 => gen_dict_counter(rng).into(),
        7 => gen_boxed_closure(rng).into(),
        8 => gen_loop_control(rng).into(),
        9 => gen_match_schema(rng).into(),
        10 => gen_try_catch(rng).into(),
        11 => gen_recursion(rng).into(),
        12 => gen_json_task(rng).into(),
        13 => gen_http_route_task(rng).into(),
        14 => gen_math_clamp_sqrt(rng).into(),
        15 => gen_records_merge_copy(rng).into(),
        16 => gen_seq_rev_zip_enum_str(rng).into(),
        17 => gen_defer_try(rng).into(),
        18 => gen_while_slice(rng).into(),
        19 => gen_bitwise(rng).into(),
        20 => gen_fold_group(rng).into(),
        21 => gen_concurrency(rng).into(),
        22 => gen_http_fetch(rng).into(),
        23 => gen_bugfix(rng).into(),
        24 => gen_refactor(rng).into(),
        25 => gen_multi_fn_app(rng).into(),
        26 => gen_multi_file_arch(rng),
        27 => gen_multi_file_consume(rng),
        28 => gen_multi_file_refactor(rng),
        29 => gen_collections_chars(rng).into(),
        30 => gen_fs_ops(rng).into(),
        31 => gen_cli_proc(rng).into(),
        32 => gen_bytes_binary(rng).into(),
        33 => gen_math_crypto(rng).into(),
        34 => gen_http_patch_url(rng).into(),
        35 => gen_hash_set(rng).into(),
        36 => gen_shared_concurrency(rng).into(),
        37 => gen_net_tcp(rng).into(),
        38 => gen_regex_nfa(rng).into(),
        39 => gen_bytes_buffers_endian(rng).into(),
        40 => gen_module_consts(rng),
        41 => gen_zlib_checksums_multipart(rng).into(),
        _ => gen_http_server_query_lifecycle(rng).into(),
    }
}

// ---------------------------------------------------------------------------
// Embedded zero-dependency loopback HTTP mock server for live `http.fetch` tests
// ---------------------------------------------------------------------------

struct MockHttpServer {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockHttpServer {
    fn bind() -> (TcpListener, String) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback mock server");
        let port = listener.local_addr().unwrap().port();
        listener
            .set_nonblocking(true)
            .expect("set nonblocking mock server");
        (listener, format!("http://127.0.0.1:{port}"))
    }

    fn spawn(listener: TcpListener) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        thread::spawn(move || handle_mock_conn(stream));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for MockHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_mock_conn(mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let mut header_end = None;
    let mut content_length = 0usize;

    loop {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                if header_end.is_none()
                    && let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    header_end = Some(pos + 4);
                    let hdr = String::from_utf8_lossy(&raw[..pos]);
                    for line in hdr.lines().skip(1) {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if let Some(he) = header_end
                    && raw.len() >= he + content_length
                {
                    break;
                }
            }
            Err(_) => break,
        }
    }

    let he = header_end.unwrap_or(raw.len());
    let head = String::from_utf8_lossy(&raw[..he]);
    let body_bytes = if raw.len() >= he { &raw[he..] } else { b"" };
    let body_str = String::from_utf8_lossy(body_bytes).to_string();
    let first_line = head.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let _method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");

    let mut token = String::new();
    for line in head.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case("x-token")
        {
            token = v.trim().to_string();
        }
    }

    let (status_line, resp_body) = if let Some(rest) = path.strip_prefix("/item/") {
        let id: i64 = rest.parse().unwrap_or(0);
        let score = id * 10 + 5;
        let name = format!("item_{id}");
        (
            "200 OK",
            format!("{{\"id\":{id},\"name\":\"{name}\",\"score\":{score}}}"),
        )
    } else if path == "/echo" {
        let received = if body_str.trim().is_empty() {
            "{}".to_string()
        } else {
            body_str
        };
        (
            "201 Created",
            format!(
                "{{\"token\":{},\"received\":{received}}}",
                json_escape(&token)
            ),
        )
    } else if let Some(rest) = path.strip_prefix("/status/") {
        let code: u16 = rest.parse().unwrap_or(404);
        let line = match code {
            200 => "200 OK",
            404 => "404 Not Found",
            500 => "500 Internal Server Error",
            _ => "400 Bad Request",
        };
        (line, format!("{{\"code\":{code}}}"))
    } else {
        ("404 Not Found", "{\"error\":\"not found\"}".to_string())
    };

    let resp = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
        resp_body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

// ---------------------------------------------------------------------------
// Families 0–16: Core & Expanded Stdlib (upgraded phrasing & parameter diversity)
// ---------------------------------------------------------------------------

fn gen_math_fn(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&[
        "compute",
        "scale_val",
        "score_of",
        "adjust",
        "calc_metric",
        "transform_num",
        "linear_div",
    ]);
    let a = rng.irange(2, 19);
    let b = rng.irange(1, 55);
    let d = rng.irange(2, 11);
    let x1 = rng.irange(3, 60);
    let x2 = rng.irange(-35, 25);
    let variant = rng.range(0, 3);
    let style = rng.range(0, 2);

    match variant {
        0 => {
            let prompt = if style == 0 {
                format!("Write a function `{fname} x` that returns `(x * {a} + {b}) // {d}`.")
            } else {
                format!(
                    "Implement `{fname}` taking an integer `x`, multiplying by {a}, adding {b}, and performing truncating integer division by {d}."
                )
            };
            let dsl = format!("fn {fname} x\n  (x * {a} + {b}) // {d}\n");
            let driver = format!("out {fname} {x1}\nout {fname} ({x2})\n");
            let exp = vec![
                ((x1 * a + b) / d).to_string(),
                ((x2 * a + b) / d).to_string(),
            ];
            Sample {
                category: "math",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: exp,
            }
        }
        1 => {
            let lo = rng.irange(-10, 20);
            let hi = rng.irange(25, 120);
            let prompt = if style == 0 {
                format!(
                    "Write a function `{fname} x` that clamps `x` into the closed range `[{lo}, {hi}]` using `min` and `max`."
                )
            } else {
                format!(
                    "Define `{fname} x` to bound `x` between {lo} and {hi} via nested `min`/`max` calls."
                )
            };
            let dsl = format!("fn {fname} x\n  min(max(x, {lo}), {hi})\n");
            let t1 = lo - 5;
            let t2 = (lo + hi) / 2;
            let t3 = hi + 10;
            let driver = format!("out {fname} ({t1})\nout {fname} {t2}\nout {fname} {t3}\n");
            let exp = vec![lo.to_string(), t2.to_string(), hi.to_string()];
            Sample {
                category: "math",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: exp,
            }
        }
        _ => {
            let prompt = format!(
                "Write a function `{fname} x y` that returns `abs(x - y) + (x % {d})`."
            );
            let dsl = format!("fn {fname} x y\n  abs(x - y) + (x % {d})\n");
            let y1 = rng.irange(1, 50);
            let driver = format!("out {fname} {x1} {y1}\n");
            let exp = vec![((x1 - y1).abs() + (x1 % d)).to_string()];
            Sample {
                category: "math",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: exp,
            }
        }
    }
}

fn gen_find_record(rng: &mut Rng) -> Sample {
    let col = *rng.pick(&[
        "items", "users", "tasks", "books", "nodes", "products", "orders", "records",
    ]);
    let key = *rng.pick(&["id", "code", "sku", "uid", "ref_id"]);
    let val_field = *rng.pick(&["name", "title", "label", "handle", "slug"]);
    let fallback = *rng.pick(&[
        "unknown",
        "missing",
        "none_found",
        "default",
        "not_set",
        "n/a",
    ]);
    let fname = format!("find_{}", &col[..col.len() - 1]);
    let target = rng.irange(1, 4);
    let style = rng.range(0, 2);

    let prompt = if style == 0 {
        format!(
            "Write a function `{fname} {col} target` that finds the first record in `{col}` where `{key} == target` using a pipe and returns its `{val_field}` field, or `\"{fallback}\"` if not found."
        )
    } else {
        format!(
            "Implement `{fname} {col} target`: look up the record whose `{key}` matches `target`, safely extract `{val_field}` with optional chaining, and default to `\"{fallback}\"`."
        )
    };
    let dsl = format!(
        "fn {fname} {col} target\n  hit = {col} | find it.{key} == target\n  hit?.{val_field} ?? \"{fallback}\"\n"
    );
    let driver = format!(
        "data = [{{{key}: 1 {val_field}: \"alpha\"}} {{{key}: 2 {val_field}: \"beta\"}} {{{key}: 3 {val_field}: \"gamma\"}}]\n\
         out {fname} data {target}\n\
         out {fname} data 99\n"
    );
    let found_str = match target {
        1 => "alpha",
        2 => "beta",
        _ => "gamma",
    };
    Sample {
        category: "find_opt",
        difficulty: "easy",
        task_type: "generate",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![found_str.to_string(), fallback.to_string()],
    }
}

fn gen_collection_pipe(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&[
        "process_nums",
        "filter_sum",
        "pipe_total",
        "top_score",
        "clean_sum",
        "rank_total",
    ]);
    let thresh = rng.irange(1, 9);
    let mult = rng.irange(2, 9);
    let k = rng.range(2, 6);
    let nums = [1, 3, 5, 2, 9, 4, 5, 7, 10, 3, 8, 6];

    let prompt = format!(
        "Write a function `{fname} xs` using pipes that keeps elements `> {thresh}`, multiplies each by `{mult}`, sorts, deduplicates, takes the first `{k}`, and returns their sum."
    );
    let dsl = format!(
        "fn {fname} xs\n  xs | keep it > {thresh} | map it * {mult} | sort | uniq | take {k} | sum\n"
    );
    let mut vals: Vec<i64> = nums
        .iter()
        .copied()
        .filter(|&v| v > thresh)
        .map(|v| v * mult)
        .collect();
    vals.sort();
    vals.dedup();
    let expected: i64 = vals.into_iter().take(k).sum();
    let list_lit = nums
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let driver = format!("out {fname} [{list_lit}]\n");
    Sample {
        category: "pipe",
        difficulty: "easy",
        task_type: "generate",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![expected.to_string()],
    }
}

fn gen_concat_task(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "merge_three",
                "join_lists",
                "combine_all",
                "sandwich",
                "splice_mid",
            ]);
            let mid = rng.irange(10, 250);
            let prompt = format!(
                "Write a function `{fname} a b` that uses `concat` to return `a`, `[{mid}]`, and `b` combined into one list."
            );
            let dsl = format!("fn {fname} a b\n  concat a [{mid}] b\n");
            let driver = format!("out {fname} [1 2] [3 4]\n");
            Sample {
                category: "concat",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("[1, 2, {mid}, 3, 4]")],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "flatten_sum",
                "merge_nested",
                "flat_total",
                "sum_chunks",
                "collapse_sum",
            ]);
            let bonus = rng.irange(0, 30);
            let prompt = format!(
                "Write a function `{fname} groups` that flattens a list of integer lists one level with `concat`, sums all elements, and adds `{bonus}`."
            );
            let dsl = format!("fn {fname} groups\n  (groups | concat | sum) + {bonus}\n");
            let a = rng.irange(1, 20);
            let b = rng.irange(1, 20);
            let c = rng.irange(1, 20);
            let driver = format!("out {fname} [[{a} {b}] [{c}]]\n");
            Sample {
                category: "concat",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(a + b + c + bonus).to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "partition_join",
                "split_reorder",
                "lows_first",
                "bucket_concat",
                "pivot_order",
            ]);
            let thresh = rng.irange(2, 12);
            let prompt = format!(
                "Write a function `{fname} xs` that puts all elements `< {thresh}` before all elements `>= {thresh}` using `keep` and `concat`."
            );
            let dsl = format!(
                "fn {fname} xs\n  lo = xs | keep it < {thresh}\n  hi = xs | keep it >= {thresh}\n  concat lo hi\n"
            );
            let input = [11, 2, 7, 1, 9, 4, 6];
            let mut expected: Vec<i64> = input.iter().copied().filter(|&v| v < thresh).collect();
            expected.extend(input.iter().copied().filter(|&v| v >= thresh));
            let exp_s = format!(
                "[{}]",
                expected
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let driver = format!("out {fname} [11 2 7 1 9 4 6]\n");
            Sample {
                category: "concat",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp_s],
            }
        }
    }
}

fn gen_string_pipeline(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    let style = rng.range(0, 2);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "slugify",
                "normalize_tag",
                "clean_key",
                "format_slug",
                "make_id",
                "to_slug",
                "tag_key",
            ]);
            let p_raw = *rng.pick(&["raw", "text", "input", "s"]);
            let sep = *rng.pick(&["-", "_", ".", ":"]);
            let prefix = *rng.pick(&["tag", "doc", "item", "env", "svc", "key", "ref"]);
            let prompt = if style == 0 {
                format!(
                    "Write a function `{fname} {p_raw}` that trims `{p_raw}`, lowercases it, splits on `\" \"`, joins with `\"{sep}\"`, and prepends `\"{prefix}{sep}\"` via string interpolation."
                )
            } else {
                format!(
                    "Define `{fname}({p_raw})` to normalize `{p_raw}` via `trim | lower | split \" \" | join \"{sep}\"` and return `\"{prefix}{sep}$body\"`."
                )
            };
            let dsl = format!(
                "fn {fname} {p_raw}\n  body = {p_raw} | trim | lower | split \" \" | join \"{sep}\"\n  \"{prefix}{sep}$body\"\n"
            );
            let driver = format!("out {fname} \"  Hello World  \"\n");
            Sample {
                category: "strings",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{prefix}{sep}hello{sep}world")],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "classify_path",
                "route_kind",
                "check_uri",
                "path_type",
                "inspect_path",
            ]);
            let p_path = *rng.pick(&["path", "uri", "route", "s"]);
            let pfx = *rng.pick(&["/api/", "/v1/", "/admin/", "/rpc/", "/app/"]);
            let sfx = *rng.pick(&[".json", ".csv", ".txt", ".log", ".yaml"]);
            let prompt = format!(
                "Write `fn {fname} {p_path}` that checks `starts` with `\"{pfx}\"` and `ends` with `\"{sfx}\"`: return `\"both\"` if both hold, `\"prefix\"` if only prefix, `\"suffix\"` if only suffix, else `\"plain\"`."
            );
            let dsl = format!(
                "fn {fname} {p_path}\n  a = {p_path} | starts \"{pfx}\"\n  b = {p_path} | ends \"{sfx}\"\n  if a and b\n    ret \"both\"\n  elif a\n    ret \"prefix\"\n  elif b\n    ret \"suffix\"\n  \"plain\"\n"
            );
            let driver = format!(
                "out {fname} \"{pfx}data{sfx}\"\nout {fname} \"{pfx}health\"\nout {fname} \"note{sfx}\"\nout {fname} \"home\"\n"
            );
            Sample {
                category: "strings",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![
                    "both".to_string(),
                    "prefix".to_string(),
                    "suffix".to_string(),
                    "plain".to_string(),
                ],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "sanitize_env",
                "shout_key",
                "env_var_name",
                "const_name",
                "clean_upper",
            ]);
            let p_s = *rng.pick(&["s", "raw", "name", "key"]);
            let from = *rng.pick(&["-", ".", " ", "/"]);
            let to = *rng.pick(&["_", "__", "-"]);
            let pfx = *rng.pick(&["", "APP_", "CFG_", "ENV_"]);
            let prompt = if pfx.is_empty() {
                format!(
                    "Write `fn {fname} {p_s}` that trims `{p_s}`, replaces all `\"{from}\"` with `\"{to}\"`, and converts it to uppercase."
                )
            } else {
                format!(
                    "Write `fn {fname} {p_s}` that trims `{p_s}`, replaces `\"{from}\"` with `\"{to}\"`, uppercases it, and prepends `\"{pfx}\"`."
                )
            };
            let dsl = if pfx.is_empty() {
                format!("fn {fname} {p_s}\n  {p_s} | trim | replace \"{from}\" \"{to}\" | upper\n")
            } else {
                format!(
                    "fn {fname} {p_s}\n  v = {p_s} | trim | replace \"{from}\" \"{to}\" | upper\n  \"{pfx}$v\"\n"
                )
            };
            let driver = format!("out {fname} \"  app{from}port  \"\n");
            Sample {
                category: "strings",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{pfx}APP{to}PORT")],
            }
        }
    }
}

fn gen_stateful_handler(rng: &mut Rng) -> Sample {
    let entity = *rng.pick(&[
        "item", "note", "task", "ticket", "event", "job", "entry", "comment", "doc", "order",
    ]);
    let field = *rng.pick(&["name", "title", "label", "summary", "body", "desc"]);
    let store_p = *rng.pick(&["store", "db", "repo", "state"]);
    let col_f = *rng.pick(&["items", "rows", "entries"]);
    let err_code = *rng.pick(&[400, 422]);
    let ok_code = *rng.pick(&[200, 201]);
    let step = rng.irange(1, 4);
    let err_msg = format!("missing {field}");
    let fname = format!("post_{entity}");

    let prompt = format!(
        "Write a handler `{fname} {store_p} req` that reads `req.json?.{field}`; if falsy returns `http.err {err_code} \"{err_msg}\"`; otherwise creates `{{id: {store_p}.next_id {field}}}`, increments `{store_p}.next_id` by {step}, pushes the record onto `{store_p}.{col_f}`, and returns `http.send {ok_code}` with the created record."
    );
    let dsl = format!(
        "fn {fname} {store_p} req\n  {field} = req.json?.{field}\n  if not {field}\n    ret http.err {err_code} \"{err_msg}\"\n  rec = {{id: {store_p}.next_id {field}}}\n  {store_p}.next_id += {step}\n  {store_p}.{col_f}.push rec\n  http.send {ok_code} rec\n"
    );
    let driver = format!(
        "st = {{next_id: 1 {col_f}: []}}\n\
         r1 = {fname} st {{json: none}}\n\
         r2 = {fname} st {{json: {{{field}: \"first\"}}}}\n\
         out r1.status\n\
         out r2.status\n\
         out r2.body.id\n\
         out st.next_id\n"
    );
    Sample {
        category: "handler",
        difficulty: "medium",
        task_type: "generate",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![
            err_code.to_string(),
            ok_code.to_string(),
            "1".to_string(),
            (1 + step).to_string(),
        ],
    }
}

fn gen_dict_counter(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 2);
    if variant == 0 {
        let fname = *rng.pick(&[
            "word_freq",
            "count_tokens",
            "tally_words",
            "term_counts",
            "histogram",
            "freq_map",
            "token_tally",
        ]);
        let p_text = *rng.pick(&["text", "line", "raw", "input"]);
        let v_map = *rng.pick(&["counts", "freq", "tally", "seen"]);
        let sep = *rng.pick(&[" ", ",", ";", "|"]);
        let step = rng.irange(1, 4);
        let target = *rng.pick(&["rust", "code", "data", "fast", "vm", "ir"]);
        let prompt = format!(
            "Write a function `{fname} {p_text}` that lowercases and trims `{p_text}`, splits by `\"{sep}\"`, skips empty tokens, adds `{step}` per occurrence in a `dict{{}}` named `{v_map}`, and returns `{v_map}`."
        );
        let dsl = format!(
            "fn {fname} {p_text}\n  {v_map} = dict{{}}\n  for w in {p_text} | lower | trim | split \"{sep}\"\n    if len w == 0\n      continue\n    {v_map}[w] = ({v_map}[w] ?? 0) + {step}\n  {v_map}\n"
        );
        let driver = format!(
            "c = {fname} \"  {target}{sep}other{sep}{target}{sep}{target}  \"\n\
             out c[\"{target}\"]\n\
             out c[\"other\"]\n"
        );
        Sample {
            category: "dict",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![(3 * step).to_string(), step.to_string()],
        }
    } else {
        let fname = *rng.pick(&[
            "sum_by_key",
            "tally_amounts",
            "totals_by_cat",
            "rollup_dict",
            "bucket_sums",
        ]);
        let p_rows = *rng.pick(&["rows", "items", "entries", "recs"]);
        let kfield = *rng.pick(&["cat", "kind", "team", "region", "dept", "tag"]);
        let vfield = *rng.pick(&["amount", "score", "cost", "points", "weight"]);
        let mult = rng.irange(1, 4);
        let prompt = format!(
            "Write `fn {fname} {p_rows}` that builds a `dict{{}}` summing `r.{vfield} * {mult}` for each row grouped by its `{kfield}` key."
        );
        let dsl = format!(
            "fn {fname} {p_rows}\n  acc = dict{{}}\n  for r in {p_rows}\n    k = r.{kfield}\n    acc[k] = (acc[k] ?? 0) + r.{vfield} * {mult}\n  acc\n"
        );
        let a = rng.irange(5, 30);
        let b = rng.irange(5, 30);
        let c = rng.irange(5, 30);
        let driver = format!(
            "d = {fname} [{{{kfield}: \"x\" {vfield}: {a}}} {{{kfield}: \"y\" {vfield}: {b}}} {{{kfield}: \"x\" {vfield}: {c}}}]\n\
             out d[\"x\"]\n\
             out d[\"y\"]\n"
        );
        Sample {
            category: "dict",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![((a + c) * mult).to_string(), (b * mult).to_string()],
        }
    }
}

fn gen_boxed_closure(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 2);
    let style = rng.range(0, 3);
    if variant == 0 {
        let fname = *rng.pick(&[
            "make_counter",
            "make_adder",
            "new_acc",
            "create_tally",
            "stateful_sum",
            "init_meter",
            "build_counter",
            "spawn_tally",
        ]);
        let p_init = *rng.pick(&["start", "init", "seed", "base"]);
        let v_state = *rng.pick(&["n", "acc", "total", "cur", "val"]);
        let p_step = *rng.pick(&["step", "delta", "inc", "amt"]);
        let scale = rng.irange(1, 6);
        let start = rng.irange(0, 40);
        let s1 = rng.irange(1, 20);
        let s2 = rng.irange(1, 20);

        let expr = if scale == 1 {
            p_step.to_string()
        } else {
            format!("{p_step} * {scale}")
        };
        let prompt = match style {
            0 => format!(
                "Write a function `{fname} {p_init}` that initializes a mutable local `{v_state} = {p_init}` and returns a closure `fn {p_step} ->` that adds `{expr}` to `{v_state}` and returns the updated `{v_state}`."
            ),
            1 => format!(
                "Implement a stateful closure factory `{fname} {p_init}` capturing `{v_state} = {p_init}`; each call `fn {p_step} ->` increments `{v_state}` by `{expr}` and yields `{v_state}`."
            ),
            _ => format!(
                "Create `{fname}({p_init})` returning a closure taking `{p_step}` that mutates captured `{v_state}` via `{v_state} += {expr}` and returns `{v_state}`."
            ),
        };
        let dsl = format!(
            "fn {fname} {p_init}\n  {v_state} = {p_init}\n  fn {p_step} ->\n    {v_state} += {expr}\n    {v_state}\n"
        );
        let driver = format!("c = {fname} {start}\nout c({s1})\nout c({s2})\n");
        Sample {
            category: "closure_box",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![
                (start + s1 * scale).to_string(),
                (start + (s1 + s2) * scale).to_string(),
            ],
        }
    } else {
        let fname = *rng.pick(&[
            "make_peak",
            "running_max",
            "track_high",
            "new_watermark",
            "max_tracker",
            "high_water",
        ]);
        let p_init = *rng.pick(&["init", "floor_v", "seed", "start"]);
        let v_best = *rng.pick(&["best", "peak", "hi", "top"]);
        let p_v = *rng.pick(&["v", "x", "val", "sample"]);
        let bias = rng.irange(0, 10);
        let init = rng.irange(0, 20);
        let a = rng.irange(25, 50);
        let b = rng.irange(5, 20);
        let c = rng.irange(55, 90);
        let prompt = match style {
            0 => format!(
                "Write `fn {fname} {p_init}` that captures mutable `{v_best} = {p_init} + {bias}` and returns a closure `fn {p_v} ->` that updates `{v_best}` whenever `{p_v} > {v_best}` and returns `{v_best}`."
            ),
            1 => format!(
                "Define `{fname} {p_init}` starting a mutable watermark `{v_best}` at `{p_init} + {bias}`, returning `fn {p_v} ->` which keeps the running maximum."
            ),
            _ => format!(
                "Implement `{fname}({p_init})` with boxed local `{v_best} = {p_init} + {bias}` and closure `fn {p_v} ->` updating `{v_best}` if `{p_v} > {v_best}`."
            ),
        };
        let dsl = format!(
            "fn {fname} {p_init}\n  {v_best} = {p_init} + {bias}\n  fn {p_v} ->\n    if {p_v} > {v_best}\n      {v_best} = {p_v}\n    {v_best}\n"
        );
        let driver = format!("f = {fname} {init}\nout f({a})\nout f({b})\nout f({c})\n");
        let w0 = init + bias;
        let w1 = w0.max(a);
        let w2 = w1.max(b);
        let w3 = w2.max(c);
        Sample {
            category: "closure_box",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![w1.to_string(), w2.to_string(), w3.to_string()],
        }
    }
}

fn gen_loop_control(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&[
        "sum_odds_until",
        "odd_total",
        "bounded_odd_sum",
        "scan_filtered",
        "step_sum",
        "range_accum",
    ]);
    let p_n = *rng.pick(&["n", "limit", "upper", "count"]);
    let v_tot = *rng.pick(&["total", "acc", "sum_v"]);
    let div = *rng.pick(&[2, 3, 4, 5]);
    let limit = rng.irange(10, 40);
    let stop = rng.irange(6, limit);

    let prompt = format!(
        "Write a function `{fname} {p_n}` that iterates `i` from `0..{p_n}`, skips multiples of `{div}` with `continue`, breaks once `i > {stop}`, and returns the accumulated sum."
    );
    let dsl = format!(
        "fn {fname} {p_n}\n  {v_tot} = 0\n  for i in 0..{p_n}\n    if i % {div} == 0\n      continue\n    if i > {stop}\n      break\n    {v_tot} += i\n  {v_tot}\n"
    );
    let mut expected = 0i64;
    for i in 0..limit {
        if i % div == 0 {
            continue;
        }
        if i > stop {
            break;
        }
        expected += i;
    }
    let driver = format!("out {fname} {limit}\n");
    Sample {
        category: "loops",
        difficulty: "medium",
        task_type: "generate",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![expected.to_string()],
    }
}

fn gen_match_schema(rng: &mut Rng) -> Sample {
    let tname = *rng.pick(&[
        "User", "Account", "Record", "Metric", "Device", "Session", "Packet",
    ]);
    let fname = *rng.pick(&["describe", "classify", "tag_of", "inspect_val"]);
    let code = rng.irange(100, 950);
    let f1 = *rng.pick(&["id", "uid", "seq"]);
    let f2 = *rng.pick(&["name", "label", "host"]);

    let prompt = format!(
        "Declare `type {tname} {{{f1}: int {f2}: str}}` and write `fn {fname} x` using `match x` returning `\"special\"` for `{code}`, `\"schema\"` for `{tname}`, `\"text\"` for `str`, and `\"other\"` for `_`."
    );
    let dsl = format!(
        "type {tname} {{{f1}: int {f2}: str}}\n\nfn {fname} x\n  match x\n    {code} -> \"special\"\n    {tname} -> \"schema\"\n    str -> \"text\"\n    _ -> \"other\"\n"
    );
    let driver = format!(
        "out {fname} {code}\n\
         out {fname} {{{f1}: 1 {f2}: \"a\"}}\n\
         out {fname} \"hi\"\n\
         out {fname} false\n"
    );
    Sample {
        category: "match_type",
        difficulty: "medium",
        task_type: "generate",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![
            "special".to_string(),
            "schema".to_string(),
            "text".to_string(),
            "other".to_string(),
        ],
    }
}

fn gen_try_catch(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 2);
    if variant == 0 {
        let fname = *rng.pick(&["safe_div", "checked_div", "try_div", "guarded_div", "div_or_err"]);
        let err_msg = *rng.pick(&["div_zero", "zero_divisor", "cannot_divide", "bad_div", "zero_den"]);
        let pfx = *rng.pick(&["err", "fault", "fail"]);
        let a = rng.irange(12, 95);
        let b = rng.irange(2, 9);

        let prompt = format!(
            "Write `fn {fname} a b` that uses `try` / `catch e`: if `b == 0`, call `fail \"{err_msg}\"`, otherwise return `a // b`; in `catch e`, return `\"{pfx}:$e\"`."
        );
        let dsl = format!(
            "fn {fname} a b\n  try\n    if b == 0\n      fail \"{err_msg}\"\n    a // b\n  catch e\n    \"{pfx}:$e\"\n"
        );
        let driver = format!("out {fname} {a} {b}\nout {fname} {a} 0\n");
        Sample {
            category: "try_catch",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![(a / b).to_string(), format!("{pfx}:{err_msg}")],
        }
    } else {
        let fname = *rng.pick(&["parse_pos", "strict_port", "read_positive", "check_bound"]);
        let max_v = rng.irange(100, 900);
        let min_v = rng.irange(1, 15);
        let err_msg = *rng.pick(&["invalid_num", "out_of_range", "bad_input", "bad_bound"]);
        let ok_v = rng.irange(min_v + 1, max_v);
        let prompt = format!(
            "Write `fn {fname} s` using `try`/`catch e` that parses `s` with `int`, fails with `\"{err_msg}\"` if `none` or `< {min_v}` or `> {max_v}`, and in `catch e` returns `\"fail:$e\"`."
        );
        let dsl = format!(
            "fn {fname} s\n  try\n    n = int s\n    if n == none or n < {min_v} or n > {max_v}\n      fail \"{err_msg}\"\n    n\n  catch e\n    \"fail:$e\"\n"
        );
        let driver = format!(
            "out {fname} \"{ok_v}\"\nout {fname} \"nope\"\nout {fname} \"9999\"\n"
        );
        Sample {
            category: "try_catch",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![
                ok_v.to_string(),
                format!("fail:{err_msg}"),
                format!("fail:{err_msg}"),
            ],
        }
    }
}

fn gen_recursion(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 4);
    let style = rng.range(0, 3);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "fact",
                "factorial",
                "rec_fact",
                "prod_down",
                "fact_k",
                "mul_rec",
            ]);
            let p_n = *rng.pick(&["n", "k", "x", "m"]);
            let base_v = rng.irange(1, 7);
            let n = rng.irange(3, 9);
            let prompt = match style {
                0 => format!(
                    "Write a recursive function `{fname} {p_n}` that returns `{base_v}` when `{p_n} <= 1` and `{p_n} * {fname}({p_n} - 1)` otherwise."
                ),
                1 => format!(
                    "Define `{fname}({p_n})` recursively with base case `{p_n} <= 1 -> {base_v}` and step `{p_n} * {fname}({p_n} - 1)`."
                ),
                _ => format!(
                    "Implement scaled factorial `fn {fname} {p_n}` returning `{base_v}` for `{p_n} <= 1`, else `{p_n} * {fname}({p_n} - 1)`."
                ),
            };
            let dsl = format!(
                "fn {fname} {p_n}\n  if {p_n} <= 1\n    ret {base_v}\n  {p_n} * {fname}({p_n} - 1)\n"
            );
            let mut fact = base_v;
            for i in 2..=n {
                fact *= i;
            }
            let driver = format!("out {fname} {n}\n");
            Sample {
                category: "recursion",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![fact.to_string()],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "fib",
                "fibonacci",
                "rec_fib",
                "seq_step",
                "lucas_like",
                "fib_add",
            ]);
            let p_n = *rng.pick(&["n", "k", "idx", "m"]);
            let offset = rng.irange(0, 5);
            let n = rng.irange(4, 10);
            let step_expr = if offset == 0 {
                format!("{fname}({p_n} - 1) + {fname}({p_n} - 2)")
            } else {
                format!("{fname}({p_n} - 1) + {fname}({p_n} - 2) + {offset}")
            };
            let prompt = match style {
                0 => format!(
                    "Write a recursive function `{fname} {p_n}` that returns `{p_n}` when `{p_n} <= 1` and `{step_expr}` otherwise."
                ),
                1 => format!(
                    "Implement `{fname}({p_n})` recursively: if `{p_n} <= 1` return `{p_n}`, else `{step_expr}`."
                ),
                _ => format!(
                    "Create recursive `fn {fname} {p_n}` with base `{p_n} <= 1` returning `{p_n}` and recurrence `{step_expr}`."
                ),
            };
            let dsl = format!(
                "fn {fname} {p_n}\n  if {p_n} <= 1\n    ret {p_n}\n  {step_expr}\n"
            );
            fn eval_rec(n: i64, offset: i64) -> i64 {
                if n <= 1 {
                    n
                } else {
                    eval_rec(n - 1, offset) + eval_rec(n - 2, offset) + offset
                }
            }
            let driver = format!("out {fname} {n}\n");
            Sample {
                category: "recursion",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![eval_rec(n, offset).to_string()],
            }
        }
        2 => {
            let fname = *rng.pick(&[
                "qsort",
                "quick_sort",
                "sort_rec",
                "qsort_nums",
                "divide_sort",
                "order_rec",
            ]);
            let p_xs = *rng.pick(&["xs", "nums", "arr", "items"]);
            let v_piv = *rng.pick(&["pivot", "piv", "p"]);
            let desc = rng.range(0, 2) == 1;
            let a = rng.irange(5, 12);
            let b = rng.irange(1, 5);
            let c = rng.irange(13, 25);
            let (op_lo, op_hi, dir_word) = if desc {
                (">", "<=", "descending")
            } else {
                ("<", ">=", "ascending")
            };
            let prompt = format!(
                "Write a recursive {dir_word} quicksort `{fname} {p_xs}` using `drop 1`, `keep`, and `concat` (pivot `{v_piv} = {p_xs}[0]`)."
            );
            let dsl = format!(
                "fn {fname} {p_xs}\n  if len {p_xs} <= 1\n    ret {p_xs}\n  {v_piv} = {p_xs}[0]\n  rest = {p_xs} | drop 1\n  lo = {fname}(rest | keep it {op_lo} {v_piv})\n  hi = {fname}(rest | keep it {op_hi} {v_piv})\n  concat lo [{v_piv}] hi\n"
            );
            let mut vals = [a, b, c, 0, a - 1];
            let list_s = vals
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            vals.sort();
            if desc {
                vals.reverse();
            }
            let exp = format!(
                "[{}]",
                vals.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let driver = format!("out {fname} [{list_s}]\n");
            Sample {
                category: "recursion",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "gcd",
                "euclid_gcd",
                "greatest_div",
                "calc_gcd",
                "hcf",
                "common_div",
            ]);
            let p_a = *rng.pick(&["a", "x", "u", "m"]);
            let p_b = *rng.pick(&["b", "y", "v", "n"]);
            let k = rng.irange(2, 12);
            let a = k * rng.irange(3, 11);
            let b = k * rng.irange(2, 9);
            let prompt = match style {
                0 => format!(
                    "Write a recursive Euclidean GCD function `{fname} {p_a} {p_b}` returning `{p_a}` when `{p_b} == 0` and `{fname}({p_b}, {p_a} % {p_b})` otherwise."
                ),
                1 => format!(
                    "Implement `{fname}({p_a}, {p_b})` using Euclid's recursive remainder algorithm."
                ),
                _ => format!(
                    "Define recursive `fn {fname} {p_a} {p_b}` that returns `{p_a}` if `{p_b} == 0`, else `{fname}({p_b}, {p_a} % {p_b})`."
                ),
            };
            let dsl = format!(
                "fn {fname} {p_a} {p_b}\n  if {p_b} == 0\n    ret {p_a}\n  {fname}({p_b}, {p_a} % {p_b})\n"
            );
            let (mut x, mut y) = (a, b);
            while y != 0 {
                let t = x % y;
                x = y;
                y = t;
            }
            let driver = format!("out {fname} {a} {b}\n");
            Sample {
                category: "recursion",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![x.to_string()],
            }
        }
    }
}

fn gen_json_task(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 2);
    if variant == 0 {
        let fname = *rng.pick(&[
            "extract_field",
            "read_json_key",
            "parse_val",
            "get_json_str",
            "decode_prop",
        ]);
        let key = *rng.pick(&["name", "status", "role", "city", "env", "tier", "region"]);
        let fallback = *rng.pick(&["none", "default", "guest", "unknown", "unset", "n/a"]);

        let prompt = format!(
            "Write `fn {fname} raw` that parses `raw` with `json.parse` and returns `obj?.{key} ?? \"{fallback}\"`."
        );
        let dsl = format!(
            "fn {fname} raw\n  obj = json.parse raw\n  obj?.{key} ?? \"{fallback}\"\n"
        );
        let driver = format!(
            "out {fname} \"{{\\\"{key}\\\": \\\"ok\\\"}}\"\n\
             out {fname} \"invalid\"\n"
        );
        Sample {
            category: "json",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec!["ok".to_string(), fallback.to_string()],
        }
    } else {
        let fname = *rng.pick(&[
            "roundtrip_rec",
            "serialize_item",
            "encode_and_read",
            "json_tag",
            "dump_parse",
        ]);
        let f1 = *rng.pick(&["id", "code", "seq", "num"]);
        let f2 = *rng.pick(&["tag", "kind", "label", "group"]);
        let sep = *rng.pick(&[":", "-", "=", "/"]);
        let n = rng.irange(10, 99);
        let prompt = format!(
            "Write `fn {fname} id tag` that builds `{{{f1}: id {f2}: tag}}`, serializes it with `json.dump`, parses it back with `json.parse`, and returns `\"${{parsed.{f2}}}{sep}${{parsed.{f1}}}\"`."
        );
        let dsl = format!(
            "fn {fname} id tag\n  raw = json.dump {{{f1}: id {f2}: tag}}\n  parsed = json.parse raw\n  \"${{parsed.{f2}}}{sep}${{parsed.{f1}}}\"\n"
        );
        let driver = format!("out {fname} {n} \"blue\"\n");
        Sample {
            category: "json",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![format!("blue{sep}{n}")],
        }
    }
}

fn gen_http_route_task(rng: &mut Rng) -> Sample {
    let res = *rng.pick(&[
        "items", "tasks", "notes", "books", "jobs", "events", "tickets", "orders", "users",
    ]);
    let field = *rng.pick(&["name", "title", "label", "summary", "body"]);
    let err_msg = *rng.pick(&["not found", "missing record", "unknown id", "no such item"]);
    let store_var = *rng.pick(&["store", "db", "state", "repo"]);
    let start_id = rng.irange(1, 10);
    let prompt = format!(
        "Write a small HTTP module using `use http` with an in-memory `{store_var} = {{next_id: {start_id} items: []}}`, a `get \"/{res}/:id:int\" req` route that finds by `id` (or returns 404 `\"{err_msg}\"`), and a `post \"/{res}\" {{{field}: str}} req` route that appends a new record and returns `http.send 201`."
    );
    let dsl = format!(
        "use http\n\n\
         {store_var} = {{next_id: {start_id} items: []}}\n\n\
         get \"/{res}/:id:int\" req\n  \
           id = req.params.id\n  \
           hit = {store_var}.items | find it.id == id\n  \
           if not hit\n    \
             ret http.err 404 \"{err_msg}\"\n  \
           http.send 200 hit\n\n\
         post \"/{res}\" {{{field}: str}} req\n  \
           rec = {{id: {store_var}.next_id {field}: req.json.{field}}}\n  \
           {store_var}.next_id += 1\n  \
           {store_var}.items.push rec\n  \
           http.send 201 rec\n"
    );
    let driver = format!("out len {store_var}.items\n");
    Sample {
        category: "http_routes",
        difficulty: "medium",
        task_type: "generate",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec!["0".to_string()],
    }
}

fn gen_math_clamp_sqrt(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&[
        "bound_val",
        "safe_norm",
        "clamped_hypot",
        "limit_score",
        "clip_total",
        "norm_calc",
    ]);
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let lo = rng.irange(0, 25);
            let hi = rng.irange(30, 150);
            let prompt = format!(
                "Write `fn {fname} xs` that clamps every integer in `xs` to `[{lo}, {hi}]` using `clamp` and returns their sum."
            );
            let dsl = format!("fn {fname} xs\n  xs | map clamp(it, {lo}, {hi}) | sum\n");
            let a = lo - 8;
            let b = (lo + hi) / 2;
            let c = hi + 20;
            let driver = format!("out {fname} [{a} {b} {c}]\n");
            let exp = (lo + b + hi).to_string();
            Sample {
                category: "clamp_sqrt",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp],
            }
        }
        1 => {
            let (a, b, h) = *rng.pick(&[
                (3, 4, 5),
                (5, 12, 13),
                (6, 8, 10),
                (8, 15, 17),
                (9, 12, 15),
                (7, 24, 25),
            ]);
            let bonus = rng.irange(0, 25);
            let p_a = *rng.pick(&["a", "dx", "x"]);
            let p_b = *rng.pick(&["b", "dy", "y"]);
            let prompt = format!(
                "Write `fn {fname} {p_a} {p_b}` that computes `round(sqrt({p_a} * {p_a} + {p_b} * {p_b})) + {bonus}`."
            );
            let dsl = format!(
                "fn {fname} {p_a} {p_b}\n  round(sqrt({p_a} * {p_a} + {p_b} * {p_b})) + {bonus}\n"
            );
            let driver = format!("out {fname} {a} {b}\n");
            Sample {
                category: "clamp_sqrt",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(h + bonus).to_string()],
            }
        }
        _ => {
            let step = rng.irange(2, 17);
            let add = rng.irange(0, 10);
            let n = rng.irange(10, 50);
            let prompt = format!(
                "Write `fn {fname} n` that computes `ceil(n / {step}) + floor(n / {step}) + {add}`."
            );
            let dsl = format!("fn {fname} n\n  ceil(n / {step}) + floor(n / {step}) + {add}\n");
            let f = n as f64 / step as f64;
            let exp = (f.ceil() as i64) + (f.floor() as i64) + add;
            let driver = format!("out {fname} {n}\n");
            Sample {
                category: "clamp_sqrt",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp.to_string()],
            }
        }
    }
}

fn gen_records_merge_copy(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&[
        "override_cfg",
        "sorted_keys",
        "clone_and_push",
        "merge_defaults",
        "sum_rec_vals",
        "patch_record",
    ]);
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let k1 = *rng.pick(&["host", "env", "mode", "region"]);
            let k2 = *rng.pick(&["port", "retries", "limit", "workers"]);
            let p1 = *rng.pick(&["base", "defaults", "left"]);
            let p2 = *rng.pick(&["over", "patch", "right"]);
            let sep = *rng.pick(&[",", "|", "-", ":", "/"]);
            let v_def = rng.irange(1, 20);
            let v_ov = rng.irange(30, 90);
            let prompt = format!(
                "Write `fn {fname} {p1} {p2}` that merges two records with `merge` and returns the sorted list of keys joined by `\"{sep}\"`."
            );
            let dsl = format!(
                "fn {fname} {p1} {p2}\n  merged = merge {p1} {p2}\n  merged | keys | sort | join \"{sep}\"\n"
            );
            let driver = format!(
                "out {fname} {{{k1}: \"a\" {k2}: {v_def}}} {{{k2}: {v_ov} ok: true}}\n"
            );
            let mut ks = [k1, k2, "ok"];
            ks.sort();
            Sample {
                category: "records_merge",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![ks.join(sep)],
            }
        }
        1 => {
            let extra = rng.irange(10, 99);
            let field = *rng.pick(&["items", "logs", "entries", "tags", "notes", "events"]);
            let p_rec = *rng.pick(&["rec", "obj", "doc", "state"]);
            let v_copy = *rng.pick(&["cloned", "dup", "out_rec"]);
            let mult = rng.irange(1, 5);
            let prompt = format!(
                "Write `fn {fname} {p_rec} val` that deep-copies `{p_rec}` with `copy` into `{v_copy}`, pushes `val` onto `{v_copy}.{field}`, and returns `(len {p_rec}.{field} + len {v_copy}.{field}) * {mult}`."
            );
            let dsl = format!(
                "fn {fname} {p_rec} val\n  {v_copy} = copy {p_rec}\n  {v_copy}.{field}.push val\n  (len {p_rec}.{field} + len {v_copy}.{field}) * {mult}\n"
            );
            let driver = format!("out {fname} {{{field}: [1 2 3]}} {extra}\n");
            Sample {
                category: "records_merge",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(7 * mult).to_string()],
            }
        }
        _ => {
            let mult = rng.irange(2, 11);
            let bias = rng.irange(0, 15);
            let p_rec = *rng.pick(&["rec", "scores", "metrics", "cfg"]);
            let a = rng.irange(1, 15);
            let b = rng.irange(1, 15);
            let c = rng.irange(1, 15);
            let prompt = format!(
                "Write `fn {fname} {p_rec}` that extracts all values with `vals`, multiplies each by `{mult}`, sums them, and adds `{bias}`."
            );
            let dsl = format!("fn {fname} {p_rec}\n  ({p_rec} | vals | map it * {mult} | sum) + {bias}\n");
            let driver = format!("out {fname} {{a: {a} b: {b} c: {c}}}\n");
            Sample {
                category: "records_merge",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![((a + b + c) * mult + bias).to_string()],
            }
        }
    }
}

fn gen_seq_rev_zip_enum_str(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&[
        "tag_items",
        "pair_sum",
        "rev_banner",
        "find_needle",
        "label_rev",
        "zip_combine",
        "index_pad",
    ]);
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let p_xs = *rng.pick(&["xs", "items", "vals", "list"]);
            let sep = *rng.pick(&[":", "=", "->", "#", "|"]);
            let pfx = *rng.pick(&["", "r", "i", "#"]);
            let prompt = format!(
                "Write `fn {fname} {p_xs}` that reverses `{p_xs}` with `rev`, enumerates it with `enum`, and formats each item as `\"{pfx}${{it.i}}{sep}${{it.val}}\"`."
            );
            let dsl = format!(
                "fn {fname} {p_xs}\n  {p_xs} | rev | enum | map \"{pfx}${{it.i}}{sep}${{it.val}}\"\n"
            );
            let driver = format!("out {fname} [\"a\" \"b\" \"c\"]\n");
            Sample {
                category: "seq_utils",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!(
                    "[\"{pfx}0{sep}c\", \"{pfx}1{sep}b\", \"{pfx}2{sep}a\"]"
                )],
            }
        }
        1 => {
            let p_a = *rng.pick(&["xs", "left", "a", "u"]);
            let p_b = *rng.pick(&["ys", "right", "b", "v"]);
            let mult = rng.irange(1, 6);
            let a1 = rng.irange(1, 15);
            let a2 = rng.irange(1, 15);
            let b1 = rng.irange(1, 15);
            let b2 = rng.irange(1, 15);
            let expr = if mult == 1 {
                "it[0] + it[1]".to_string()
            } else {
                format!("it[0] * {mult} + it[1]")
            };
            let prompt = format!(
                "Write `fn {fname} {p_a} {p_b}` that pairs elements with `zip` and returns a list of `({expr})`."
            );
            let dsl = format!("fn {fname} {p_a} {p_b}\n  {p_a} | zip {p_b} | map ({expr})\n");
            let driver = format!("out {fname} [{a1} {a2}] [{b1} {b2}]\n");
            let exp = format!("[{}, {}]", a1 * mult + b1, a2 * mult + b2);
            Sample {
                category: "seq_utils",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp],
            }
        }
        _ => {
            let ch = *rng.pick(&["*", "#", "-", "=", "+", "~"]);
            let miss = *rng.pick(&["missing", "none", "absent", "not_found"]);
            let n = rng.irange(2, 8);
            let prompt = format!(
                "Write `fn {fname} text needle` that finds the index of `needle` in `text` via `index`, returns `\"{miss}\"` if `none`, and otherwise returns `\"{ch}\"` repeated {n} times followed by the index."
            );
            let dsl = format!(
                "fn {fname} text needle\n  pos = text | index needle\n  if pos == none\n    ret \"{miss}\"\n  pad = \"{ch}\" | repeat {n}\n  \"$pad$pos\"\n"
            );
            let driver =
                format!("out {fname} \"hello rust\" \"rust\"\nout {fname} \"hello\" \"zzz\"\n");
            let pad = ch.repeat(n as usize);
            Sample {
                category: "seq_utils",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{pad}6"), miss.to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 17: `defer` LIFO cleanup + `try`/`catch`/`fail` rollback
// ---------------------------------------------------------------------------

fn gen_defer_try(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 2);
    let fname = *rng.pick(&[
        "run_with_cleanup",
        "guarded_work",
        "scoped_tx",
        "with_lock",
        "tracked_op",
        "safe_scope",
    ]);
    let tag1 = *rng.pick(&["unlock", "close", "flush", "release", "cleanup"]);
    let tag2 = *rng.pick(&["audit", "metric", "done", "commit_log", "trace"]);
    let body_tag = *rng.pick(&["work", "exec", "step", "run", "body"]);

    if variant == 0 {
        let thresh = rng.irange(5, 45);
        let mult = rng.irange(2, 5);
        let prompt = format!(
            "Write `fn {fname} log n` that schedules `defer log.push \"{tag1}\"` then `defer log.push \"{tag2}\"` (LIFO cleanup). If `n < {thresh}`, push `\"early\"` and return early with `ret 0`; otherwise push `\"{body_tag}\"` and return `n * {mult}`."
        );
        let dsl = format!(
            "fn {fname} log n\n  defer log.push \"{tag1}\"\n  defer log.push \"{tag2}\"\n  if n < {thresh}\n    log.push \"early\"\n    ret 0\n  log.push \"{body_tag}\"\n  n * {mult}\n"
        );
        let low = thresh - 2;
        let high = thresh + 4;
        let driver = format!(
            "l1 = []\n\
             out {fname} l1 {low}\n\
             out l1 | join \",\"\n\
             l2 = []\n\
             out {fname} l2 {high}\n\
             out l2 | join \",\"\n"
        );
        Sample {
            category: "defer_try",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![
                "0".to_string(),
                format!("early,{tag2},{tag1}"),
                (high * mult).to_string(),
                format!("{body_tag},{tag2},{tag1}"),
            ],
        }
    } else {
        let err_msg = *rng.pick(&["aborted", "boom", "bad_state", "denied", "fault"]);
        let open_tag = *rng.pick(&["open", "begin", "start"]);
        let prompt = format!(
            "Write `fn {fname} log ok_flag` that runs a `try`/`catch e` block. Inside `try`, push `\"{open_tag}\"`, register `defer log.push \"{tag1}\"`, fail with `\"{err_msg}\"` when `not ok_flag`, otherwise push `\"{body_tag}\"` and return `\"ok\"`. In `catch e`, push `\"err:$e\"` and return `\"failed\"`."
        );
        let dsl = format!(
            "fn {fname} log ok_flag\n  try\n    log.push \"{open_tag}\"\n    defer log.push \"{tag1}\"\n    if not ok_flag\n      fail \"{err_msg}\"\n    log.push \"{body_tag}\"\n    \"ok\"\n  catch e\n    log.push \"err:$e\"\n    \"failed\"\n"
        );
        let driver = format!(
            "l1 = []\n\
             out {fname} l1 true\n\
             out l1 | join \",\"\n\
             l2 = []\n\
             out {fname} l2 false\n\
             out l2 | join \",\"\n"
        );
        Sample {
            category: "defer_try",
            difficulty: "medium",
            task_type: "generate",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![
                "ok".to_string(),
                format!("{open_tag},{body_tag},{tag1}"),
                "failed".to_string(),
                format!("{open_tag},{tag1},err:{err_msg}"),
            ],
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 18: `while` loops, slicing `xs[a..b]`, and membership `x in col`
// ---------------------------------------------------------------------------

fn gen_while_slice(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    let style = rng.range(0, 2);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "max_window",
                "best_slice_sum",
                "rolling_peak",
                "window_max",
                "peak_span",
                "slice_peak",
            ]);
            let p_xs = *rng.pick(&["xs", "nums", "vals", "series"]);
            let v_best = *rng.pick(&["best", "peak", "hi"]);
            let w = rng.range(2, 6);
            let bonus = rng.irange(0, 5);
            let a = rng.irange(1, 9);
            let b = rng.irange(2, 12);
            let c = rng.irange(1, 9);
            let d = rng.irange(3, 15);
            let e = rng.irange(1, 9);
            let f = rng.irange(2, 11);
            let arr = [a, b, c, d, e, f];
            let mut best = i64::MIN;
            for i in 0..=(arr.len() - w) {
                let s: i64 = arr[i..i + w].iter().sum();
                if s > best {
                    best = s;
                }
            }
            let prompt = if style == 0 {
                format!(
                    "Write `fn {fname} {p_xs}` using a `while` loop and list slicing `{p_xs}[i..i + {w}]` to find the maximum sum of any contiguous window of length `{w}` plus `{bonus}` (assuming `len {p_xs} >= {w}`)."
                )
            } else {
                format!(
                    "Implement sliding-window max `{fname}({p_xs})` of width `{w}` with `while` and `{p_xs}[i..i + {w}]`, returning `{v_best} + {bonus}`."
                )
            };
            let dsl = format!(
                "fn {fname} {p_xs}\n  {v_best} = {p_xs}[0..{w}] | sum\n  i = 1\n  while i + {w} <= len {p_xs}\n    cur = {p_xs}[i..i + {w}] | sum\n    if cur > {v_best}\n      {v_best} = cur\n    i += 1\n  {v_best} + {bonus}\n"
            );
            let arr_s = arr
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            let driver = format!("out {fname} [{arr_s}]\n");
            Sample {
                category: "while_slice",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(best + bonus).to_string()],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "bsearch",
                "binary_find",
                "sorted_index",
                "find_sorted",
                "bin_lookup",
                "search_arr",
            ]);
            let p_xs = *rng.pick(&["xs", "arr", "nums", "sorted"]);
            let p_tgt = *rng.pick(&["target", "key", "needle", "val"]);
            let miss_ret = *rng.pick(&[-1, -2, -99]);
            let prompt = if style == 0 {
                format!(
                    "Write `fn {fname} {p_xs} {p_tgt}` implementing binary search on a sorted list `{p_xs}` using a `while lo <= hi` loop and integer division `// 2`. Return the index if found, or `{miss_ret}` if absent."
                )
            } else {
                format!(
                    "Define binary search `{fname}({p_xs}, {p_tgt})` with `lo = 0`, `hi = len {p_xs} - 1`, and `mid = (lo + hi) // 2`, returning `{miss_ret}` when missing."
                )
            };
            let dsl = format!(
                "fn {fname} {p_xs} {p_tgt}\n  lo = 0\n  hi = len {p_xs} - 1\n  while lo <= hi\n    mid = (lo + hi) // 2\n    v = {p_xs}[mid]\n    if v == {p_tgt}\n      ret mid\n    elif v < {p_tgt}\n      lo = mid + 1\n    else\n      hi = mid - 1\n  {miss_ret}\n"
            );
            let step = rng.irange(2, 6);
            let base = rng.irange(1, 8);
            let vals: Vec<i64> = (0..7).map(|i| base + i * step).collect();
            let hit_idx = rng.range(1, 6);
            let hit_val = vals[hit_idx];
            let miss_val = hit_val + 1;
            let list_s = vals
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            let driver = format!(
                "arr = [{list_s}]\nout {fname} arr {hit_val}\nout {fname} arr {miss_val}\n"
            );
            Sample {
                category: "while_slice",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![hit_idx.to_string(), miss_ret.to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "extract_present",
                "slice_and_check",
                "keep_in_allow",
                "filter_window",
                "prefix_match",
                "allow_slice",
            ]);
            let p_xs = *rng.pick(&["xs", "items", "tags", "vals"]);
            let p_allow = *rng.pick(&["allowed", "valid", "keep_set", "ok_list"]);
            let start = rng.range(0, 2);
            let stop = rng.range(3, 7);
            let prompt = format!(
                "Write `fn {fname} {p_xs} {p_allow}` that takes the slice `{p_xs}[{start}..min(len {p_xs}, {stop})]` and keeps only elements where `it in {p_allow}`."
            );
            let dsl = format!(
                "fn {fname} {p_xs} {p_allow}\n  head = {p_xs}[{start}..min(len {p_xs}, {stop})]\n  head | keep it in {p_allow}\n"
            );
            let driver =
                format!("out {fname} [\"a\" \"b\" \"c\" \"d\" \"e\" \"f\"] [\"b\" \"d\" \"f\"]\n");
            let src = ["a", "b", "c", "d", "e", "f"];
            let allow = ["b", "d", "f"];
            let kept: Vec<String> = src[start..stop.min(src.len())]
                .iter()
                .filter(|s| allow.contains(s))
                .map(|s| format!("\"{s}\""))
                .collect();
            Sample {
                category: "while_slice",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("[{}]", kept.join(", "))],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 19: Bitwise operations (`band`, `bor`, `bxor`, `bnot`, `shl`, `shr`)
// ---------------------------------------------------------------------------

fn gen_bitwise(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    let style = rng.range(0, 2);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "update_flags",
                "edit_perms",
                "apply_mask",
                "patch_bits",
                "toggle_perms",
            ]);
            let p_f = *rng.pick(&["flags", "mask", "bits", "perms"]);
            let grant = 1i64 << rng.range(0, 5);
            let revoke = 1i64 << rng.range(5, 10);
            let flip = rng.irange(0, 4);
            let prompt = if flip == 0 {
                format!(
                    "Write `fn {fname} {p_f}` that sets bit `{grant}` using `bor` and clears bit `{revoke}` using `band (bnot {revoke})`."
                )
            } else {
                format!(
                    "Write `fn {fname} {p_f}` that sets bit `{grant}` via `bor`, clears bit `{revoke}` via `band (bnot {revoke})`, and XORs with `{flip}` via `bxor`."
                )
            };
            let dsl = if flip == 0 {
                format!("fn {fname} {p_f}\n  ({p_f} bor {grant}) band (bnot {revoke})\n")
            } else {
                format!(
                    "fn {fname} {p_f}\n  (({p_f} bor {grant}) band (bnot {revoke})) bxor {flip}\n"
                )
            };
            let init = revoke | 2;
            let expected = ((init | grant) & (!revoke)) ^ flip;
            let driver = format!("out {fname} {init}\n");
            Sample {
                category: "bitwise",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![expected.to_string()],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "pack_pair",
                "encode_bits",
                "pack_hi_lo",
                "bit_pack",
                "merge_fields",
            ]);
            let unpack_fn = *rng.pick(&["unpack_hi", "read_hi", "extract_hi"]);
            let shift = rng.range(3, 12);
            let mask = (1i64 << shift) - 1;
            let hi = rng.irange(1, 20);
            let lo = rng.irange(1, mask.min(30));
            let prompt = format!(
                "Write `fn {fname} hi lo` that packs `(hi shl {shift}) bor (lo band {mask})`, then write `fn {unpack_fn} v` returning `v shr {shift}`."
            );
            let dsl = format!(
                "fn {fname} hi lo\n  (hi shl {shift}) bor (lo band {mask})\n\nfn {unpack_fn} v\n  v shr {shift}\n"
            );
            let packed = (hi << shift) | (lo & mask);
            let driver = format!("p = {fname} {hi} {lo}\nout p\nout {unpack_fn} p\n");
            Sample {
                category: "bitwise",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![packed.to_string(), hi.to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "popcount",
                "count_bits",
                "ones_in",
                "hamming_wt",
                "set_bits",
            ]);
            let p_n = *rng.pick(&["n", "val", "num", "word"]);
            let v_cnt = *rng.pick(&["bits", "cnt", "ones"]);
            let v_cur = *rng.pick(&["x", "cur", "rem"]);
            let weight = rng.irange(1, 5);
            let x1 = rng.irange(10, 255);
            let x2 = rng.irange(256, 1023);
            let prompt = if style == 0 {
                format!(
                    "Write `fn {fname} {p_n}` that counts the 1-bits in non-negative `{p_n}` using a `while {v_cur} > 0` loop with `band 1` and `shr 1`, and returns `{v_cnt} * {weight}`."
                )
            } else {
                format!(
                    "Implement weighted popcount `{fname}({p_n})` accumulating `{v_cnt} += {v_cur} band 1` while shifting `{v_cur} = {v_cur} shr 1`, returning `{v_cnt} * {weight}`."
                )
            };
            let dsl = format!(
                "fn {fname} {p_n}\n  {v_cnt} = 0\n  {v_cur} = {p_n}\n  while {v_cur} > 0\n    {v_cnt} += {v_cur} band 1\n    {v_cur} = {v_cur} shr 1\n  {v_cnt} * {weight}\n"
            );
            let driver = format!("out {fname} {x1}\nout {fname} {x2}\n");
            Sample {
                category: "bitwise",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![
                    ((x1.count_ones() as i64) * weight).to_string(),
                    ((x2.count_ones() as i64) * weight).to_string(),
                ],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 20: `fold`, `any`, `all`, `group`, `sort` by key, `type`
// ---------------------------------------------------------------------------

fn gen_fold_group(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let fname = *rng.pick(&["group_totals", "sum_per_group", "cat_report"]);
            let gkey = *rng.pick(&["cat", "dept", "team", "region"]);
            let vkey = *rng.pick(&["val", "amount", "score", "cost"]);
            let a = rng.irange(5, 40);
            let b = rng.irange(5, 40);
            let c = rng.irange(5, 40);
            let prompt = format!(
                "Write `fn {fname} items` that groups `items` by `it.{gkey}` using `group`, then returns a `dict{{}}` mapping each group key to the sum of `it.{vkey}` in that group."
            );
            let dsl = format!(
                "fn {fname} items\n  grouped = items | group it.{gkey}\n  out_d = dict{{}}\n  for k in grouped | keys\n    out_d[k] = grouped[k] | map it.{vkey} | sum\n  out_d\n"
            );
            let driver = format!(
                "d = {fname} [{{{gkey}: \"a\" {vkey}: {a}}} {{{gkey}: \"b\" {vkey}: {b}}} {{{gkey}: \"a\" {vkey}: {c}}}]\n\
                 out d[\"a\"]\n\
                 out d[\"b\"]\n"
            );
            Sample {
                category: "fold_group",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(a + c).to_string(), b.to_string()],
            }
        }
        1 => {
            let fname = *rng.pick(&["check_batch", "audit_scores", "validate_nums"]);
            let min_ok = rng.irange(1, 10);
            let high_bar = rng.irange(50, 95);
            let prompt = format!(
                "Write `fn {fname} xs` that checks `all_pos = xs | all it >= {min_ok}` and `has_star = xs | any it >= {high_bar}` and returns `\"pass\"` if both are true, `\"ok\"` if only `all_pos`, else `\"fail\"`."
            );
            let dsl = format!(
                "fn {fname} xs\n  all_pos = xs | all it >= {min_ok}\n  has_star = xs | any it >= {high_bar}\n  if all_pos and has_star\n    ret \"pass\"\n  if all_pos\n    ret \"ok\"\n  \"fail\"\n"
            );
            let driver = format!(
                "out {fname} [{min_ok} {high_bar}]\n\
                 out {fname} [{min_ok} {}]\n\
                 out {fname} [0 {high_bar}]\n",
                min_ok + 5
            );
            Sample {
                category: "fold_group",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["pass".to_string(), "ok".to_string(), "fail".to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&["weighted_fold", "product_plus", "fold_rank"]);
            let init = rng.irange(1, 10);
            let mult = rng.irange(2, 4);
            let a = rng.irange(1, 8);
            let b = rng.irange(1, 8);
            let c = rng.irange(1, 8);
            let prompt = format!(
                "Write `fn {fname} xs` using `fold` starting at `{init}` with closure `fn acc x -> acc * {mult} + x`."
            );
            let dsl = format!("fn {fname} xs\n  xs | fold {init} fn acc x -> acc * {mult} + x\n");
            let exp = ((init * mult + a) * mult + b) * mult + c;
            let driver = format!("out {fname} [{a} {b} {c}]\n");
            Sample {
                category: "fold_group",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp.to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 21: Parallel Structured Concurrency (`task.all`, `task.race`)
// ---------------------------------------------------------------------------

fn gen_concurrency(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let fname = *rng.pick(&["parallel_stats", "fanout_metrics", "run_branches"]);
            let m1 = rng.irange(2, 8);
            let m2 = rng.irange(2, 8);
            let prompt = format!(
                "Write `fn {fname} xs` that uses `task.all` with three zero-arg closures (comma-separated in the list) to compute in parallel: (1) `xs | sum`, (2) `xs | map it * {m1} | sum`, and (3) `xs | keep it % 2 == 0 | map it * {m2} | sum`, returning the resulting 3-element list."
            );
            let dsl = format!(
                "fn {fname} xs\n  task.all [\n    fn -> xs | sum,\n    fn -> xs | map it * {m1} | sum,\n    fn -> xs | keep it % 2 == 0 | map it * {m2} | sum\n  ]\n"
            );
            let nums = [1i64, 2, 3, 4, 5, 6];
            let s1: i64 = nums.iter().sum();
            let s2: i64 = nums.iter().map(|v| v * m1).sum();
            let s3: i64 = nums.iter().filter(|&&v| v % 2 == 0).map(|v| v * m2).sum();
            let driver = format!("out {fname} [1 2 3 4 5 6]\n");
            Sample {
                category: "concurrency",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("[{s1}, {s2}, {s3}]")],
            }
        }
        1 => {
            let fname = *rng.pick(&["parallel_totals", "split_compute", "concurrent_sum"]);
            let a = rng.irange(2, 15);
            let b = rng.irange(2, 15);
            let c = rng.irange(2, 15);
            let prompt = format!(
                "Write `fn {fname} a b c` that runs `task.all` over three zero-arg closures returning `a * a`, `b * b`, and `c * c`, and returns their `sum`."
            );
            let dsl = format!(
                "fn {fname} a b c\n  parts = task.all [\n    fn -> a * a,\n    fn -> b * b,\n    fn -> c * c\n  ]\n  parts | sum\n"
            );
            let driver = format!("out {fname} {a} {b} {c}\n");
            Sample {
                category: "concurrency",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(a * a + b * b + c * c).to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&["first_ready", "race_compute", "fastest_answer"]);
            let fast_val = *rng.pick(&["fast", "cache_hit", "primary", "quick"]);
            let slow_val = *rng.pick(&["slow", "fallback", "backup"]);
            let delay = rng.irange(35, 65);
            let prompt = format!(
                "Write `fn {fname}` that uses `task.race` to race a slow branch (which calls `time.sleep {delay}` and returns `\"{slow_val}\"`) against a fast branch returning `\"{fast_val}\"`."
            );
            let dsl = format!(
                "fn {fname}\n  slow = fn ->\n    time.sleep {delay}\n    \"{slow_val}\"\n  task.race [slow, fn -> \"{fast_val}\"]\n"
            );
            let driver = format!("out {fname}()\n");
            Sample {
                category: "concurrency",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![fast_val.to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 22: Real HTTP Client (`http.fetch` + parallel `task.all` fan-out)
// ---------------------------------------------------------------------------

fn gen_http_fetch(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    let style = rng.range(0, 2);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "fetch_item",
                "get_remote_score",
                "load_item",
                "read_item",
                "query_item",
                "fetch_entry",
            ]);
            let p_base = *rng.pick(&["base", "host", "api", "url_base"]);
            let p_id = *rng.pick(&["id", "item_id", "key"]);
            let sep = *rng.pick(&[":", "-", "=", "|", "/"]);
            let fallback = *rng.pick(&["none", "\"err\"", "\"missing\""]);
            let id = rng.irange(1, 20);
            let prompt = if style == 0 {
                format!(
                    "Write `fn {fname} {p_base} {p_id}` that fetches `\"${p_base}/item/${p_id}\"` using `http.fetch`, returns `{fallback}` if `not res.ok`, otherwise returns `\"${{res.json.name}}{sep}${{res.json.score}}\"`."
                )
            } else {
                format!(
                    "Implement `{fname}({p_base}, {p_id})` calling `http.fetch \"${p_base}/item/${p_id}\"`; return `{fallback}` when `not res.ok`, else `\"${{res.json.name}}{sep}${{res.json.score}}\"`."
                )
            };
            let dsl = format!(
                "fn {fname} {p_base} {p_id}\n  res = http.fetch \"${p_base}/item/${p_id}\"\n  if not res.ok\n    ret {fallback}\n  \"${{res.json.name}}{sep}${{res.json.score}}\"\n"
            );
            let driver = format!("base = env.get \"MOCK_URL\"\nout {fname} base {id}\n");
            Sample {
                category: "http_fetch",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("item_{id}{sep}{}", id * 10 + 5)],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "post_signed",
                "send_event",
                "push_payload",
                "submit_json",
                "post_record",
                "emit_event",
            ]);
            let p_base = *rng.pick(&["base", "api", "endpoint", "host"]);
            let p_tok = *rng.pick(&["token", "tok", "secret"]);
            let sep = *rng.pick(&[":", "|", "-", "/"]);
            let timeout = *rng.pick(&[1000, 1500, 2000, 3000, 5000]);
            let tok = *rng.pick(&["sec42", "tok_alpha", "key_99", "bearer_1"]);
            let score = rng.irange(10, 99);
            let user = *rng.pick(&["ada", "linus", "grace", "alan"]);
            let prompt = format!(
                "Write `fn {fname} {p_base} {p_tok} name score` that sends a `POST` request to `\"${p_base}/echo\"` via `http.fetch` with header `\"X-Token\": {p_tok}`, JSON body `{{name score}}`, and `timeout_ms: {timeout}`, returning `\"${{res.status}}{sep}${{res.json.token}}{sep}${{res.json.received.score}}\"`."
            );
            let dsl = format!(
                "fn {fname} {p_base} {p_tok} name score\n  res = http.fetch \"${p_base}/echo\" {{method: \"POST\" headers: dict{{\"X-Token\": {p_tok}}} json: {{name score}} timeout_ms: {timeout}}}\n  \"${{res.status}}{sep}${{res.json.token}}{sep}${{res.json.received.score}}\"\n"
            );
            let driver = format!(
                "base = env.get \"MOCK_URL\"\nout {fname} base \"{tok}\" \"{user}\" {score}\n"
            );
            Sample {
                category: "http_fetch",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("201{sep}{tok}{sep}{score}")],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "fetch_total_score",
                "parallel_fetch",
                "fanout_items",
                "batch_scores",
                "fetch_three",
                "sum_remote",
            ]);
            let p_base = *rng.pick(&["base", "api", "host", "url"]);
            let v_res = *rng.pick(&["res", "replies", "rows"]);
            let mult = rng.irange(1, 5);
            let id1 = rng.irange(1, 8);
            let id2 = rng.irange(9, 16);
            let id3 = rng.irange(17, 25);
            let score_expr = if mult == 1 {
                "it.json.score".to_string()
            } else {
                format!("it.json.score * {mult}")
            };
            let prompt = if style == 0 {
                format!(
                    "Write `fn {fname} {p_base} a b c` that uses `task.all` to fetch `\"${p_base}/item/$a\"`, `\"${p_base}/item/$b\"`, and `\"${p_base}/item/$c\"` in parallel via `http.fetch`, and returns the sum of `{score_expr}` across the replies."
                )
            } else {
                format!(
                    "Implement parallel HTTP fan-out `{fname}({p_base}, a, b, c)` using `task.all` and `http.fetch`, returning `{v_res} | map {score_expr} | sum`."
                )
            };
            let dsl = format!(
                "fn {fname} {p_base} a b c\n  {v_res} = task.all [\n    fn -> http.fetch \"${p_base}/item/$a\",\n    fn -> http.fetch \"${p_base}/item/$b\",\n    fn -> http.fetch \"${p_base}/item/$c\"\n  ]\n  {v_res} | map {score_expr} | sum\n"
            );
            let driver =
                format!("base = env.get \"MOCK_URL\"\nout {fname} base {id1} {id2} {id3}\n");
            let exp = ((id1 * 10 + 5) + (id2 * 10 + 5) + (id3 * 10 + 5)) * mult;
            Sample {
                category: "http_fetch",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp.to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 23: Bug-Fix / Code-Repair Tasks
// ---------------------------------------------------------------------------

fn gen_bugfix(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 5);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "greet",
                "make_label",
                "format_tag",
                "badge",
                "tag_str",
                "build_key",
            ]);
            let p1 = *rng.pick(&["kind", "prefix", "role", "tag"]);
            let p2 = *rng.pick(&["id", "num", "code"]);
            let sep = *rng.pick(&[": ", "-", " #", "/", "="]);
            let a = *rng.pick(&["user", "node", "svc", "job"]);
            let b = rng.irange(1, 99);
            let buggy = format!("fn {fname} {p1} {p2}\n  {p1} + \"{sep}\" + str({p2})\n");
            let fixed = format!("fn {fname} {p1} {p2}\n  \"${p1}{sep}${p2}\"\n");
            let prompt = format!(
                "Fix the runtime error in this v0.1 DSL function (remember `+` is strictly numeric in v0.1 DSL; use string interpolation instead):\n\n{buggy}"
            );
            let driver = format!("out {fname} \"{a}\" {b}\n");
            Sample {
                category: "bugfix",
                difficulty: "hard",
                task_type: "bugfix",
                prompt,
                dsl: fixed,
                test_driver: driver,
                expected_stdout: vec![format!("{a}{sep}{b}")],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "safe_rate",
                "div_or_zero",
                "calc_ratio",
                "guard_div",
                "checked_quot",
            ]);
            let p_a = *rng.pick(&["a", "num", "x"]);
            let p_b = *rng.pick(&["b", "den", "y"]);
            let fallback = rng.irange(0, 15);
            let num = rng.irange(20, 80);
            let den = rng.irange(2, 8);
            let buggy = format!("fn {fname} {p_a} {p_b}\n  if {p_b} == 0\n    {fallback}\n  {p_a} // {p_b}\n");
            let fixed = format!(
                "fn {fname} {p_a} {p_b}\n  if {p_b} == 0\n    ret {fallback}\n  {p_a} // {p_b}\n"
            );
            let prompt = format!(
                "Fix the bug in this v0.1 DSL function: when `{p_b} == 0` it still falls through and divides by zero instead of returning `{fallback}` early.\n\n{buggy}"
            );
            let driver = format!("out {fname} {num} {den}\nout {fname} {num} 0\n");
            Sample {
                category: "bugfix",
                difficulty: "hard",
                task_type: "bugfix",
                prompt,
                dsl: fixed,
                test_driver: driver,
                expected_stdout: vec![(num / den).to_string(), fallback.to_string()],
            }
        }
        2 => {
            let fname = *rng.pick(&[
                "with_tag",
                "append_copy",
                "add_item_pure",
                "clone_push",
                "pure_add",
            ]);
            let p_rec = *rng.pick(&["rec", "doc", "obj", "entry"]);
            let field = *rng.pick(&["tags", "items", "roles", "labels", "flags"]);
            let extra = *rng.pick(&["new", "vip", "beta", "v2"]);
            let buggy = format!("fn {fname} {p_rec} tag\n  {p_rec}.{field}.push tag\n  {p_rec}\n");
            let fixed = format!(
                "fn {fname} {p_rec} tag\n  cloned = copy {p_rec}\n  cloned.{field}.push tag\n  cloned\n"
            );
            let prompt = format!(
                "Fix this v0.1 DSL function so it does NOT mutate the caller's `{p_rec}` in place—clone `{p_rec}` with `copy` before pushing `tag` onto `{field}`.\n\n{buggy}"
            );
            let driver = format!(
                "orig = {{{field}: [\"a\"]}}\n\
                 upd = {fname} orig \"{extra}\"\n\
                 out len orig.{field}\n\
                 out len upd.{field}\n"
            );
            Sample {
                category: "bugfix",
                difficulty: "hard",
                task_type: "bugfix",
                prompt,
                dsl: fixed,
                test_driver: driver,
                expected_stdout: vec!["1".to_string(), "2".to_string()],
            }
        }
        3 => {
            let fname = *rng.pick(&[
                "get_email",
                "read_city",
                "user_handle",
                "safe_prop",
                "lookup_attr",
            ]);
            let p_u = *rng.pick(&["user", "acct", "ctx", "rec"]);
            let sub = *rng.pick(&["profile", "meta", "info"]);
            let field = *rng.pick(&["email", "city", "handle", "plan", "tier"]);
            let def = *rng.pick(&["unknown", "free", "none_set", "guest", "n/a"]);
            let buggy = format!("fn {fname} {p_u}\n  {p_u}.{sub}.{field}\n");
            let fixed = format!("fn {fname} {p_u}\n  {p_u}?.{sub}?.{field} ?? \"{def}\"\n");
            let prompt = format!(
                "Fix this v0.1 DSL function so it safely handles `{p_u} == none` or `{sub} == none` using `?.` and defaults to `\"{def}\"` via `??`.\n\n{buggy}"
            );
            let driver = format!(
                "out {fname} {{{sub}: {{{field}: \"pro\"}}}}\n\
                 out {fname} {{{sub}: none}}\n\
                 out {fname} none\n"
            );
            Sample {
                category: "bugfix",
                difficulty: "hard",
                task_type: "bugfix",
                prompt,
                dsl: fixed,
                test_driver: driver,
                expected_stdout: vec!["pro".to_string(), def.to_string(), def.to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "sum_to",
                "tri_num",
                "inclusive_sum",
                "sum_up_to",
                "total_upto",
            ]);
            let p_n = *rng.pick(&["n", "limit", "max_i", "k"]);
            let v_tot = *rng.pick(&["total", "acc", "sum_v"]);
            let start = rng.irange(0, 4);
            let n = rng.irange(5, 22);
            let buggy = format!(
                "fn {fname} {p_n}\n  {v_tot} = 0\n  for i in {start}..{p_n}\n    {v_tot} += i\n  {v_tot}\n"
            );
            let fixed = format!(
                "fn {fname} {p_n}\n  {v_tot} = 0\n  for i in {start}..({p_n} + 1)\n    {v_tot} += i\n  {v_tot}\n"
            );
            let prompt = format!(
                "Fix the off-by-one bug in this v0.1 DSL function: it should sum integers from `{start}` through `{p_n}` inclusive (remember `{start}..{p_n}` is half-open).\n\n{buggy}"
            );
            let exp: i64 = (start..=n).sum();
            let driver = format!("out {fname} {n}\n");
            Sample {
                category: "bugfix",
                difficulty: "hard",
                task_type: "bugfix",
                prompt,
                dsl: fixed,
                test_driver: driver,
                expected_stdout: vec![exp.to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 24: Refactoring Tasks (imperative -> idiomatic pipes)
// ---------------------------------------------------------------------------

fn gen_refactor(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "active_total",
                "sum_valid",
                "filtered_score",
                "pipe_accum",
                "scale_kept",
            ]);
            let p_xs = *rng.pick(&["xs", "nums", "vals"]);
            let thresh = rng.irange(10, 50);
            let mult = rng.irange(2, 7);
            let before = format!(
                "fn {fname} {p_xs}\n  total = 0\n  for x in {p_xs}\n    if x >= {thresh}\n      total += x * {mult}\n  total\n"
            );
            let after = format!(
                "fn {fname} {p_xs}\n  {p_xs} | keep it >= {thresh} | map it * {mult} | sum\n"
            );
            let prompt = format!(
                "Refactor this imperative v0.1 DSL function into a concise single-line collection pipeline using `|`, `keep`, `map`, and `sum`:\n\n{before}"
            );
            let nums = [5i64, thresh, thresh + 7, 2, thresh - 1, thresh + 12];
            let exp: i64 = nums
                .iter()
                .copied()
                .filter(|&x| x >= thresh)
                .map(|x| x * mult)
                .sum();
            let list_s = nums
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            let driver = format!("out {fname} [{list_s}]\n");
            Sample {
                category: "refactor",
                difficulty: "hard",
                task_type: "refactor",
                prompt,
                dsl: after,
                test_driver: driver,
                expected_stdout: vec![exp.to_string()],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "names_above",
                "top_labels",
                "high_titles",
                "select_names",
                "sorted_top",
            ]);
            let field = *rng.pick(&["name", "title", "label", "slug"]);
            let score_f = *rng.pick(&["score", "price", "rank", "rating"]);
            let cut = rng.irange(20, 80);
            let before = format!(
                "fn {fname} rows\n  res = []\n  for r in rows\n    if r.{score_f} > {cut}\n      res.push r.{field}\n  res | sort\n"
            );
            let after = format!(
                "fn {fname} rows\n  rows | keep it.{score_f} > {cut} | map it.{field} | sort\n"
            );
            let prompt = format!(
                "Refactor this loop into a single idiomatic pipe chain (`keep | map | sort`):\n\n{before}"
            );
            let driver = format!(
                "out {fname} [{{{field}: \"z\" {score_f}: {}}} {{{field}: \"a\" {score_f}: {}}} {{{field}: \"m\" {score_f}: {}}}]\n",
                cut + 10,
                cut + 5,
                cut - 3
            );
            Sample {
                category: "refactor",
                difficulty: "hard",
                task_type: "refactor",
                prompt,
                dsl: after,
                test_driver: driver,
                expected_stdout: vec!["[\"a\", \"z\"]".to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "normalize_names",
                "clean_list",
                "prep_tags",
                "dedup_words",
                "join_clean",
            ]);
            let p_xs = *rng.pick(&["xs", "tags", "words", "items"]);
            let sep = *rng.pick(&[",", "|", " ", ";", "-"]);
            let min_len = rng.irange(0, 3);
            let before = format!(
                "fn {fname} {p_xs}\n  out_xs = []\n  for s in {p_xs}\n    t = s | trim | lower\n    if len t > {min_len}\n      out_xs.push t\n  out_xs | uniq | join \"{sep}\"\n"
            );
            let after = format!(
                "fn {fname} {p_xs}\n  {p_xs} | map (it | trim | lower) | keep len it > {min_len} | uniq | join \"{sep}\"\n"
            );
            let prompt = format!(
                "Refactor this function into a single pipeline expression using `map`, `keep`, `uniq`, and `join`:\n\n{before}"
            );
            let driver = format!("out {fname} [\"  Alpha \" \"\" \"beta\" \"ALPHA\" \"  \"]\n");
            Sample {
                category: "refactor",
                difficulty: "hard",
                task_type: "refactor",
                prompt,
                dsl: after,
                test_driver: driver,
                expected_stdout: vec![format!("alpha{sep}beta")],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 25: Multi-Function Real-World Micro-Programs (25–55 lines, HARD)
// ---------------------------------------------------------------------------

fn gen_multi_fn_app(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 5);
    match variant {
        0 => {
            let col = *rng.pick(&["docs", "records", "items", "entries", "rows"]);
            let f_mk = *rng.pick(&["make_store", "new_store", "init_db"]);
            let f_ins = *rng.pick(&["insert_doc", "add_doc", "put_doc"]);
            let tag = *rng.pick(&["urgent", "vip", "core", "prod"]);
            let bonus = rng.irange(1, 20);
            let start_id = rng.irange(1, 5);
            let prompt = format!(
                "Build a mini in-memory document store in v0.1 DSL with 4 functions:\n\
                 1. `{f_mk}` returning `{{next_id: {start_id} {col}: []}}`\n\
                 2. `{f_ins} store cat score tags` assigning `id: store.next_id`, incrementing `store.next_id`, pushing the doc to `store.{col}`, and returning it\n\
                 3. `query_by_tag store tag` returning all docs where `tag in it.tags`\n\
                 4. `sum_cat_scores store cat` returning the sum of `score + {bonus}` for docs matching `cat`."
            );
            let dsl = format!(
                "fn {f_mk}\n  {{next_id: {start_id} {col}: []}}\n\n\
                 fn {f_ins} store cat score tags\n  \
                   doc = {{id: store.next_id cat score tags}}\n  \
                   store.next_id += 1\n  \
                   store.{col}.push doc\n  \
                   doc\n\n\
                 fn query_by_tag store tag\n  \
                   store.{col} | keep tag in it.tags\n\n\
                 fn sum_cat_scores store cat\n  \
                   store.{col} | keep it.cat == cat | map (it.score + {bonus}) | sum\n"
            );
            let s1 = rng.irange(10, 40);
            let s2 = rng.irange(10, 40);
            let s3 = rng.irange(10, 40);
            let driver = format!(
                "st = {f_mk}()\n\
                 {f_ins} st \"eng\" {s1} [\"{tag}\" \"v1\"]\n\
                 {f_ins} st \"ops\" {s2} [\"v1\"]\n\
                 {f_ins} st \"eng\" {s3} [\"{tag}\"]\n\
                 out len(query_by_tag st \"{tag}\")\n\
                 out sum_cat_scores st \"eng\"\n\
                 out st.next_id\n"
            );
            Sample {
                category: "multi_fn_app",
                difficulty: "hard",
                task_type: "multi_fn",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![
                    "2".to_string(),
                    (s1 + bonus + s3 + bonus).to_string(),
                    (start_id + 3).to_string(),
                ],
            }
        }
        1 => {
            let f_mk = *rng.pick(&["make_bucket", "new_limiter", "init_bucket", "create_quota"]);
            let f_ref = *rng.pick(&["refill", "top_up", "refresh_tokens"]);
            let f_allow = *rng.pick(&["allow", "try_take", "consume", "check_limit"]);
            let min_tok = rng.irange(0, 2);
            let cap = rng.irange(6, 14);
            let rate = rng.irange(1, 4);
            let cost1 = rng.irange(2, cap - 2);
            let cost2 = cap + 2;
            let dt = rng.irange(2, 4);
            let prompt = format!(
                "Write a token-bucket rate limiter in v0.1 DSL with 3 functions:\n\
                 1. `{f_mk} cap rate` returning `{{cap rate tokens: cap last_t: 0}}`\n\
                 2. `{f_ref} b now` adding `(now - b.last_t) * b.rate` tokens (when `now > b.last_t`), clamping `b.tokens` to `[{min_tok}, b.cap]`, and setting `b.last_t = now`\n\
                 3. `{f_allow} b now cost` calling `{f_ref} b now`, returning `false` if `b.tokens < cost`, else subtracting `cost` from `b.tokens` and returning `true`."
            );
            let dsl = format!(
                "fn {f_mk} cap rate\n  {{cap rate tokens: cap last_t: 0}}\n\n\
                 fn {f_ref} b now\n  \
                   if now > b.last_t\n    \
                     added = (now - b.last_t) * b.rate\n    \
                     b.tokens = clamp(b.tokens + added, {min_tok}, b.cap)\n    \
                     b.last_t = now\n  \
                   b.tokens\n\n\
                 fn {f_allow} b now cost\n  \
                   {f_ref} b now\n  \
                   if b.tokens < cost\n    \
                     ret false\n  \
                   b.tokens -= cost\n  \
                   true\n"
            );
            let rem_after_1 = cap - cost1;
            let after_refill = (rem_after_1 + dt * rate).clamp(min_tok, cap);
            let ok3 = after_refill >= cost1;
            let final_tok = if ok3 { after_refill - cost1 } else { after_refill };
            let driver = format!(
                "b = {f_mk} {cap} {rate}\n\
                 out {f_allow} b 0 {cost1}\n\
                 out {f_allow} b 0 {cost2}\n\
                 out {f_allow} b {dt} {cost1}\n\
                 out b.tokens\n"
            );
            Sample {
                category: "multi_fn_app",
                difficulty: "hard",
                task_type: "multi_fn",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![
                    "true".to_string(),
                    "false".to_string(),
                    ok3.to_string(),
                    final_tok.to_string(),
                ],
            }
        }
        2 => {
            let f_parse = *rng.pick(&["parse_log", "decode_line", "read_entry", "split_log"]);
            let f_agg = *rng.pick(&["error_latency", "sum_err_ms", "fault_totals", "err_stats"]);
            let sep = *rng.pick(&[",", "|", ";", "\t"]);
            let err_min = *rng.pick(&[400, 500]);
            let err_code = *rng.pick(&[500, 502, 503]);
            let sep_lit = if sep == "\t" { "\\t" } else { sep };
            let prompt = format!(
                "Write a log analyzer in v0.1 DSL with 2 functions:\n\
                 1. `{f_parse} line` splitting `line` by `\"{sep_lit}\"` into `svc`, `status` (parsed with `int`), and `ms` (parsed with `int`), returning `{{svc status ms}}`\n\
                 2. `{f_agg} lines` parsing every line, keeping entries with `status >= {err_min}`, and returning a `dict{{}}` mapping each `svc` to its total error latency `ms`."
            );
            let dsl = format!(
                "fn {f_parse} line\n  \
                   parts = line | trim | split \"{sep_lit}\"\n  \
                   {{svc: parts[0] status: int(parts[1]) ms: int(parts[2])}}\n\n\
                 fn {f_agg} lines\n  \
                   errs = lines | map {f_parse}(it) | keep it.status >= {err_min}\n  \
                   totals = dict{{}}\n  \
                   for e in errs\n    \
                     totals[e.svc] = (totals[e.svc] ?? 0) + e.ms\n  \
                   totals\n"
            );
            let m1 = rng.irange(20, 90);
            let m2 = rng.irange(15, 70);
            let m3 = rng.irange(30, 85);
            let driver = format!(
                "logs = [\"auth{sep_lit}{err_code}{sep_lit}{m1}\" \"auth{sep_lit}200{sep_lit}10\" \"pay{sep_lit}{err_code}{sep_lit}{m2}\" \"auth{sep_lit}504{sep_lit}{m3}\"]\n\
                 t = {f_agg} logs\n\
                 out t[\"auth\"]\n\
                 out t[\"pay\"]\n"
            );
            Sample {
                category: "multi_fn_app",
                difficulty: "hard",
                task_type: "multi_fn",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(m1 + m3).to_string(), m2.to_string()],
            }
        }
        3 => {
            let fname = *rng.pick(&[
                "shortest_hops",
                "bfs_dist",
                "min_steps",
                "graph_hops",
                "find_dist",
                "path_len",
            ]);
            let p_g = *rng.pick(&["graph", "adj", "edges"]);
            let p_s = *rng.pick(&["start", "src", "from"]);
            let p_t = *rng.pick(&["goal", "dst", "target"]);
            let miss = *rng.pick(&[-1, -2, -99]);
            let prompt = format!(
                "Write a directed-graph BFS shortest-path function `fn {fname} {p_g} {p_s} {p_t}` in v0.1 DSL (where `{p_g}` is a `dict` mapping node names to lists of neighbor names). Use a queue list with a `head` index pointer and a `dist = dict{{}}` map; return the minimum hop count or `{miss}` if unreachable."
            );
            let dsl = format!(
                "fn {fname} {p_g} {p_s} {p_t}\n  \
                   dist = dict{{}}\n  \
                   dist[{p_s}] = 0\n  \
                   queue = [{p_s}]\n  \
                   head = 0\n  \
                   while head < len queue\n    \
                     cur = queue[head]\n    \
                     head += 1\n    \
                     if cur == {p_t}\n      \
                       ret dist[cur]\n    \
                     nbrs = {p_g}[cur] ?? []\n    \
                     for nxt in nbrs\n      \
                       if dist[nxt] == none\n        \
                         dist[nxt] = dist[cur] + 1\n        \
                         queue.push nxt\n  \
                   {miss}\n"
            );
            let driver = format!(
                "g = dict{{\"a\": [\"b\" \"c\"] \"b\": [\"d\"] \"c\": [\"d\" \"e\"] \"e\": [\"f\"]}}\n\
                 out {fname} g \"a\" \"f\"\n\
                 out {fname} g \"d\" \"a\"\n"
            );
            Sample {
                category: "multi_fn_app",
                difficulty: "hard",
                task_type: "multi_fn",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["3".to_string(), miss.to_string()],
            }
        }
        _ => {
            let f_op = *rng.pick(&["apply_op", "run_op", "exec_op", "bin_op"]);
            let f_ev = *rng.pick(&["eval_rpn", "calc_rpn", "run_postfix", "solve_rpn"]);
            let err_s = *rng.pick(&["bad_op", "unknown_op", "invalid_op"]);
            let v_st = *rng.pick(&["stack", "st", "vals"]);
            let a = rng.irange(2, 12);
            let b = rng.irange(2, 9);
            let c = rng.irange(2, 7);
            let prompt = format!(
                "Write a stack-based Reverse Polish Notation evaluator in v0.1 DSL with 2 functions:\n\
                 1. `{f_op} op a b` using `match op` supporting `\"+\"`, `\"-\"`, `\"*\"`, `\"//\"`, and calling `fail \"{err_s}\"` otherwise\n\
                 2. `{f_ev} expr` splitting `expr` on `\" \"`, pushing integers onto `{v_st}`, popping the top two on operators via slices `{v_st}[0..n - 2]`, and returning `{v_st}[0]`."
            );
            let dsl = format!(
                "fn {f_op} op a b\n  \
                   match op\n    \
                     \"+\" -> a + b\n    \
                     \"-\" -> a - b\n    \
                     \"*\" -> a * b\n    \
                     \"//\" -> a // b\n    \
                     _ -> fail \"{err_s}\"\n\n\
                 fn {f_ev} expr\n  \
                   {v_st} = []\n  \
                   for tok in expr | trim | split \" \"\n    \
                     num = int tok\n    \
                     if num != none\n      \
                       {v_st}.push num\n    \
                     else\n      \
                       n = len {v_st}\n      \
                       a = {v_st}[n - 2]\n      \
                       b = {v_st}[n - 1]\n      \
                       {v_st} = {v_st}[0..n - 2]\n      \
                       {v_st}.push {f_op}(tok, a, b)\n  \
                   {v_st}[0]\n"
            );
            let exp = (a + b) * c;
            let driver = format!("out {f_ev} \"{a} {b} + {c} *\"\n");
            Sample {
                category: "multi_fn_app",
                difficulty: "hard",
                task_type: "multi_fn",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp.to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 26: Multi-File Architecture (Scaffold 2–3 Modules from Scratch)
// ---------------------------------------------------------------------------

fn format_multi_file(files: &[(&str, String)]) -> String {
    let mut out = String::new();
    for (i, (name, body)) in files.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&format!("# === file: {name} ===\n"));
        out.push_str(body.trim_end());
        out.push('\n');
    }
    out
}

fn parse_multi_file_blocks(dsl: &str, default_entry: &str) -> Vec<(String, String)> {
    let mut files: Vec<(String, String)> = Vec::new();
    let mut cur_name: Option<String> = None;
    let mut cur_buf = String::new();

    for line in dsl.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("# === file:")
            && let Some(fname) = rest.strip_suffix("===")
        {
            if let Some(prev) = cur_name.take() {
                files.push((prev, cur_buf.clone()));
                cur_buf.clear();
            }
            cur_name = Some(fname.trim().to_string());
            continue;
        }
        if cur_name.is_some() {
            cur_buf.push_str(line);
            cur_buf.push('\n');
        }
    }
    if let Some(last) = cur_name {
        files.push((last, cur_buf));
    }
    if files.is_empty() {
        files.push((default_entry.to_string(), dsl.to_string()));
    }
    files
}

fn gen_multi_file_arch(rng: &mut Rng) -> FullSample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            // 2-file domain library (private helper + pub type + pub fn) + main.plang
            let mod_name = *rng.pick(&[
                "pricing",
                "billing",
                "scoring",
                "rates",
                "taxes",
                "discounts",
            ]);
            let schema = *rng.pick(&["Item", "LineItem", "Quote", "OrderLine"]);
            let f_priv = *rng.pick(&["apply_base", "scale_raw", "calc_unit"]);
            let f_one = *rng.pick(&["calc_one", "unit_total", "net_val"]);
            let f_batch = *rng.pick(&["batch_total", "sum_all", "total_val"]);
            let f_entry = *rng.pick(&["run_quote", "process_order", "compute_summary"]);
            let rate = rng.irange(2, 9);
            let fee = rng.irange(1, 20);
            let cap = rng.irange(80, 250);

            let prompt = format!(
                "Build a 2-file v0.1 DSL project separated by `# === file: <name>.plang ===` headers:\n\
                 1. `{mod_name}.plang`: declare `pub type {schema} {{name: str val: int}}`, a private helper `fn {f_priv} x` returning `x * {rate} + {fee}`, `pub fn {f_one} item` returning `clamp({f_priv}(item.val), 0, {cap})`, and `pub fn {f_batch} items` returning `items | map {f_one}(it) | sum`.\n\
                 2. `main.plang`: import `use {mod_name}` and define `fn {f_entry} label items` returning `\"$label:${{{mod_name}.{f_batch}(items)}}\"`."
            );
            let lib_src = format!(
                "pub type {schema} {{name: str val: int}}\n\n\
                 fn {f_priv} x\n  x * {rate} + {fee}\n\n\
                 pub fn {f_one} item\n  clamp({f_priv}(item.val), 0, {cap})\n\n\
                 pub fn {f_batch} items\n  items | map {f_one}(it) | sum\n"
            );
            let main_src = format!(
                "use {mod_name}\n\n\
                 fn {f_entry} label items\n  total = {mod_name}.{f_batch}(items)\n  \"$label:$total\"\n"
            );
            let lib_file = format!("{mod_name}.plang");
            let dsl = format_multi_file(&[(&lib_file, lib_src), ("main.plang", main_src)]);

            let v1 = rng.irange(3, 25);
            let v2 = rng.irange(5, 40);
            let c1 = (v1 * rate + fee).clamp(0, cap);
            let c2 = (v2 * rate + fee).clamp(0, cap);
            let driver = format!(
                "out {f_entry} \"inv\" [{{name: \"a\" val: {v1}}} {{name: \"b\" val: {v2}}}]\n"
            );
            FullSample {
                base: Sample {
                    category: "multi_file_arch",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl,
                    test_driver: driver,
                    expected_stdout: vec![format!("inv:{}", c1 + c2)],
                },
                context_files: Vec::new(),
                entry_file: "main.plang",
                min_files: 2,
            }
        }
        1 => {
            // 3-file diamond import: core <- service <- main (and main -> core)
            let m_core = *rng.pick(&["math_core", "num_util", "vec_core", "bounds"]);
            let m_svc = *rng.pick(&["stats", "report", "metrics", "summary"]);
            let f_priv = *rng.pick(&["weight", "adjust", "bump"]);
            let f_clip = *rng.pick(&["clip_val", "bound_num", "limit_val"]);
            let f_sum = *rng.pick(&["weighted_sum", "scaled_total", "sum_adj"]);
            let f_rep = *rng.pick(&["summarize", "build_stats", "make_report"]);
            let f_entry = *rng.pick(&["run_report", "eval_series", "exec_summary"]);
            let lo = rng.irange(0, 15);
            let hi = rng.irange(50, 120);
            let mult = rng.irange(2, 5);

            let prompt = format!(
                "Design a 3-file v0.1 DSL project with a diamond import (`{m_core}` <- `{m_svc}` <- `main`, plus `main` importing `{m_core}`) using `# === file: <name>.plang ===` headers:\n\
                 1. `{m_core}.plang`: private `fn {f_priv} x` returning `x * {mult}`; `pub fn {f_clip} x` clamping `x` to `[{lo}, {hi}]`; `pub fn {f_sum} xs` returning `xs | map {f_priv}({f_clip}(it)) | sum`.\n\
                 2. `{m_svc}.plang`: `use {m_core}`; `pub fn {f_rep} label xs` returning `{{label count: len xs total: {m_core}.{f_sum}(xs)}}`.\n\
                 3. `main.plang`: `use {m_core}` and `use {m_svc}`; `fn {f_entry} label xs extra` returning `\"${{r.label}}:${{r.total}}:${{{m_core}.{f_clip}(extra)}}\"` where `r = {m_svc}.{f_rep}(label, xs)`."
            );
            let core_src = format!(
                "fn {f_priv} x\n  x * {mult}\n\n\
                 pub fn {f_clip} x\n  clamp(x, {lo}, {hi})\n\n\
                 pub fn {f_sum} xs\n  xs | map {f_priv}({f_clip}(it)) | sum\n"
            );
            let svc_src = format!(
                "use {m_core}\n\n\
                 pub fn {f_rep} label xs\n  {{label count: len xs total: {m_core}.{f_sum}(xs)}}\n"
            );
            let main_src = format!(
                "use {m_core}\nuse {m_svc}\n\n\
                 fn {f_entry} label xs extra\n  r = {m_svc}.{f_rep}(label, xs)\n  c = {m_core}.{f_clip}(extra)\n  \"${{r.label}}:${{r.total}}:$c\"\n"
            );
            let core_file = format!("{m_core}.plang");
            let svc_file = format!("{m_svc}.plang");
            let dsl = format_multi_file(&[
                (&core_file, core_src),
                (&svc_file, svc_src),
                ("main.plang", main_src),
            ]);

            let a = lo - 5;
            let b = (lo + hi) / 2;
            let c = hi + 30;
            let extra = hi + 50;
            let tot = (a.clamp(lo, hi) + b.clamp(lo, hi) + c.clamp(lo, hi)) * mult;
            let driver = format!("out {f_entry} \"s1\" [{a} {b} {c}] {extra}\n");
            FullSample {
                base: Sample {
                    category: "multi_file_arch",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl,
                    test_driver: driver,
                    expected_stdout: vec![format!("s1:{tot}:{hi}")],
                },
                context_files: Vec::new(),
                entry_file: "main.plang",
                min_files: 3,
            }
        }
        _ => {
            // 3-file layered app: store + analytics + main
            let m_store = *rng.pick(&["store", "repo", "ledger", "vault", "catalog"]);
            let m_ana = *rng.pick(&["analytics", "queries", "rollup", "insights"]);
            let f_mk = *rng.pick(&["create", "new_store", "init_repo"]);
            let f_add = *rng.pick(&["add", "insert", "record"]);
            let f_tot = *rng.pick(&["total_cat", "sum_cat", "cat_sum"]);
            let f_cnt = *rng.pick(&["count_above", "high_count", "over_limit"]);
            let f_entry = *rng.pick(&["run_pipeline", "eval_ledger", "run_app"]);
            let start_id = rng.irange(1, 5);
            let thresh = rng.irange(15, 35);

            let prompt = format!(
                "Build a 3-file layered v0.1 DSL application using `# === file: <name>.plang ===` headers:\n\
                 1. `{m_store}.plang`: private helper `fn make_row id cat val` returning `{{id cat val}}`; `pub fn {f_mk}` returning `{{next_id: {start_id} rows: []}}`; `pub fn {f_add} st cat val` creating a row via `make_row`, incrementing `st.next_id`, pushing onto `st.rows`, and returning the row.\n\
                 2. `{m_ana}.plang`: `pub fn {f_tot} st cat` summing `val` for rows with `it.cat == cat`; `pub fn {f_cnt} st cut` returning `len(st.rows | keep it.val >= cut)`.\n\
                 3. `main.plang`: `use {m_store}` and `use {m_ana}`; `fn {f_entry} entries cat` creating a store, inserting every `{{cat val}}` entry, and returning `\"${{{m_ana}.{f_tot}(st, cat)}}:${{{m_ana}.{f_cnt}(st, {thresh})}}:${{st.next_id}}\"`."
            );
            let store_src = format!(
                "fn make_row id cat val\n  {{id cat val}}\n\n\
                 pub fn {f_mk}\n  {{next_id: {start_id} rows: []}}\n\n\
                 pub fn {f_add} st cat val\n  row = make_row(st.next_id, cat, val)\n  st.next_id += 1\n  st.rows.push row\n  row\n"
            );
            let ana_src = format!(
                "pub fn {f_tot} st cat\n  st.rows | keep it.cat == cat | map it.val | sum\n\n\
                 pub fn {f_cnt} st cut\n  len(st.rows | keep it.val >= cut)\n"
            );
            let main_src = format!(
                "use {m_store}\nuse {m_ana}\n\n\
                 fn {f_entry} entries cat\n  st = {m_store}.{f_mk}()\n  for e in entries\n    {m_store}.{f_add}(st, e.cat, e.val)\n  tot = {m_ana}.{f_tot}(st, cat)\n  cnt = {m_ana}.{f_cnt}(st, {thresh})\n  \"$tot:$cnt:${{st.next_id}}\"\n"
            );
            let store_file = format!("{m_store}.plang");
            let ana_file = format!("{m_ana}.plang");
            let dsl = format_multi_file(&[
                (&store_file, store_src),
                (&ana_file, ana_src),
                ("main.plang", main_src),
            ]);

            let v1 = thresh + 10;
            let v2 = thresh - 5;
            let v3 = thresh + 2;
            let driver = format!(
                "out {f_entry} [{{cat: \"a\" val: {v1}}} {{cat: \"b\" val: {v2}}} {{cat: \"a\" val: {v3}}}] \"a\"\n"
            );
            FullSample {
                base: Sample {
                    category: "multi_file_arch",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl,
                    test_driver: driver,
                    expected_stdout: vec![format!("{}:2:{}", v1 + v3, start_id + 3)],
                },
                context_files: Vec::new(),
                entry_file: "main.plang",
                min_files: 3,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 27: Multi-File Consume (Given Existing Module(s), Write `main.plang`)
// ---------------------------------------------------------------------------

fn gen_multi_file_consume(rng: &mut Rng) -> FullSample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            // Given 1 existing module with private + pub symbols, write main.plang consuming only pub API
            let m_lib = *rng.pick(&[
                "calc_util",
                "score_lib",
                "rule_calc",
                "price_lib",
                "tax_util",
            ]);
            let f_priv = *rng.pick(&["raw_bias", "secret_step", "inner_scale"]);
            let f_pub1 = *rng.pick(&["normalize", "adjust_one", "eval_item"]);
            let f_pub2 = *rng.pick(&["total_scores", "sum_batch", "aggregate"]);
            let f_entry = *rng.pick(&["run_check", "score_report", "compute_out"]);
            let mult = rng.irange(2, 7);
            let offset = rng.irange(1, 15);
            let sep = *rng.pick(&[":", "|", "-"]);

            let lib_src = format!(
                "fn {f_priv} x\n  x * {mult} + {offset}\n\n\
                 pub fn {f_pub1} x\n  max({f_priv}(x), 0)\n\n\
                 pub fn {f_pub2} xs\n  xs | map {f_pub1}(it) | sum\n"
            );
            let prompt = format!(
                "You are working in a multi-file v0.1 DSL project. This module already exists in the workspace:\n\n\
                 # === file: {m_lib}.plang ===\n{lib_src}\n\
                 Write `main.plang` that imports `{m_lib}` (`use {m_lib}`) and defines `fn {f_entry} label xs extra` using ONLY the exported `pub` functions to return `\"$label{sep}$total{sep}$one\"` where `total = {m_lib}.{f_pub2}(xs)` and `one = {m_lib}.{f_pub1}(extra)`."
            );
            let main_src = format!(
                "use {m_lib}\n\n\
                 fn {f_entry} label xs extra\n  total = {m_lib}.{f_pub2}(xs)\n  one = {m_lib}.{f_pub1}(extra)\n  \"$label{sep}$total{sep}$one\"\n"
            );
            let a = rng.irange(1, 12);
            let b = rng.irange(1, 12);
            let extra = rng.irange(2, 15);
            let tot = (a * mult + offset).max(0) + (b * mult + offset).max(0);
            let one = (extra * mult + offset).max(0);
            let driver = format!("out {f_entry} \"ok\" [{a} {b}] {extra}\n");

            FullSample {
                base: Sample {
                    category: "multi_file_consume",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl: main_src,
                    test_driver: driver,
                    expected_stdout: vec![format!("ok{sep}{tot}{sep}{one}")],
                },
                context_files: vec![(format!("{m_lib}.plang"), lib_src)],
                entry_file: "main.plang",
                min_files: 1,
            }
        }
        1 => {
            // Given 2 existing helper modules (fmt + calc), write main.plang composing both
            let m_fmt = *rng.pick(&["fmt_util", "text_lib", "slug_util", "label_fmt"]);
            let m_calc = *rng.pick(&["calc_util", "score_lib", "rule_calc", "num_ops"]);
            let f_fmt = *rng.pick(&["clean_tag", "slug_key", "norm_label"]);
            let f_calc = *rng.pick(&["weighted_sum", "net_total", "calc_total"]);
            let f_entry = *rng.pick(&["build_line", "format_total", "emit_metric"]);
            let sep = *rng.pick(&["-", "_", ":"]);
            let join_sep = *rng.pick(&["=", ":", "->"]);
            let mult = rng.irange(2, 6);

            let fmt_src = format!(
                "pub fn {f_fmt} raw\n  raw | trim | lower | split \" \" | join \"{sep}\"\n"
            );
            let calc_src = format!(
                "pub fn {f_calc} xs\n  xs | keep it > 0 | map it * {mult} | sum\n"
            );
            let prompt = format!(
                "These two helper modules already exist in the project:\n\n\
                 # === file: {m_fmt}.plang ===\n{fmt_src}\n\
                 # === file: {m_calc}.plang ===\n{calc_src}\n\
                 Write `main.plang` that imports both modules and defines `fn {f_entry} raw_tag nums` returning `\"$tag{join_sep}$val\"` using `{m_fmt}.{f_fmt}` and `{m_calc}.{f_calc}`."
            );
            let main_src = format!(
                "use {m_fmt}\nuse {m_calc}\n\n\
                 fn {f_entry} raw_tag nums\n  tag = {m_fmt}.{f_fmt}(raw_tag)\n  val = {m_calc}.{f_calc}(nums)\n  \"$tag{join_sep}$val\"\n"
            );
            let n1 = rng.irange(2, 15);
            let n2 = rng.irange(2, 15);
            let exp_val = (n1 + n2) * mult;
            let driver = format!("out {f_entry} \"  Core API  \" [-4 {n1} 0 {n2}]\n");

            FullSample {
                base: Sample {
                    category: "multi_file_consume",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl: main_src,
                    test_driver: driver,
                    expected_stdout: vec![format!("core{sep}api{join_sep}{exp_val}")],
                },
                context_files: vec![
                    (format!("{m_fmt}.plang"), fmt_src),
                    (format!("{m_calc}.plang"), calc_src),
                ],
                entry_file: "main.plang",
                min_files: 1,
            }
        }
        _ => {
            // Given an existing stateful store module, write main.plang driver function
            let m_store = *rng.pick(&["store", "repo", "vault", "catalog", "registry"]);
            let f_new = *rng.pick(&["new_store", "create", "init_store"]);
            let f_put = *rng.pick(&["put_item", "add_item", "insert"]);
            let f_find = *rng.pick(&["find_by_id", "get_item", "lookup"]);
            let f_entry = *rng.pick(&["run_lookup", "demo_store", "fetch_pair"]);
            let miss = *rng.pick(&["missing", "none_found", "unknown", "absent"]);
            let field = *rng.pick(&["name", "title", "label"]);

            let store_src = format!(
                "pub fn {f_new}\n  {{next_id: 1 items: []}}\n\n\
                 pub fn {f_put} st {field}\n  rec = {{id: st.next_id {field}}}\n  st.next_id += 1\n  st.items.push rec\n  rec\n\n\
                 pub fn {f_find} st id\n  st.items | find it.id == id\n"
            );
            let prompt = format!(
                "Given the existing module `{m_store}.plang`:\n\n\
                 # === file: {m_store}.plang ===\n{store_src}\n\
                 Write `main.plang` that imports `{m_store}` and defines `fn {f_entry} names target_id` which creates a store via `{m_store}.{f_new}()`, inserts each string in `names` via `{m_store}.{f_put}`, looks up `target_id` via `{m_store}.{f_find}`, and returns `hit?.{field} ?? \"{miss}\"`."
            );
            let main_src = format!(
                "use {m_store}\n\n\
                 fn {f_entry} names target_id\n  st = {m_store}.{f_new}()\n  for n in names\n    {m_store}.{f_put}(st, n)\n  hit = {m_store}.{f_find}(st, target_id)\n  hit?.{field} ?? \"{miss}\"\n"
            );
            let pick_idx = rng.range(1, 4);
            let found = match pick_idx {
                1 => "alpha",
                2 => "beta",
                _ => "gamma",
            };
            let driver = format!(
                "out {f_entry} [\"alpha\" \"beta\" \"gamma\"] {pick_idx}\n\
                 out {f_entry} [\"alpha\" \"beta\" \"gamma\"] 99\n"
            );

            FullSample {
                base: Sample {
                    category: "multi_file_consume",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl: main_src,
                    test_driver: driver,
                    expected_stdout: vec![found.to_string(), miss.to_string()],
                },
                context_files: vec![(format!("{m_store}.plang"), store_src)],
                entry_file: "main.plang",
                min_files: 1,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 28: Multi-File Refactoring & Cross-File Visibility Bugfixes
// ---------------------------------------------------------------------------

fn gen_multi_file_refactor(rng: &mut Rng) -> FullSample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            // Split a single-file monolith into <lib>.plang (private helper + pub fn) + main.plang
            let m_lib = *rng.pick(&[
                "pricing",
                "billing",
                "metrics",
                "scoring",
                "rates",
                "filters",
            ]);
            let f_priv = *rng.pick(&["raw_score", "base_calc", "step_val"]);
            let f_pub = *rng.pick(&["compute_total", "summarize_nums", "eval_batch"]);
            let f_entry = *rng.pick(&["run_task", "format_report", "make_output"]);
            let thresh = rng.irange(2, 12);
            let mult = rng.irange(2, 7);
            let bonus = rng.irange(1, 15);
            let sep = *rng.pick(&[":", "=", "|"]);

            let monolith = format!(
                "fn {f_priv} x\n  x * {mult} + {bonus}\n\n\
                 fn {f_pub} xs\n  xs | keep it >= {thresh} | map {f_priv}(it) | sum\n\n\
                 fn {f_entry} tag xs\n  val = {f_pub}(xs)\n  \"$tag{sep}$val\"\n"
            );
            let lib_src = format!(
                "fn {f_priv} x\n  x * {mult} + {bonus}\n\n\
                 pub fn {f_pub} xs\n  xs | keep it >= {thresh} | map {f_priv}(it) | sum\n"
            );
            let main_src = format!(
                "use {m_lib}\n\n\
                 fn {f_entry} tag xs\n  val = {m_lib}.{f_pub}(xs)\n  \"$tag{sep}$val\"\n"
            );
            let lib_file = format!("{m_lib}.plang");
            let dsl = format_multi_file(&[(&lib_file, lib_src), ("main.plang", main_src)]);
            let prompt = format!(
                "Refactor this single-file v0.1 DSL script into 2 cleanly separated files using `# === file: <name>.plang ===` headers:\n\
                 - Move `{f_priv}` (keep it private!) and `{f_pub}` (export as `pub fn`) into `{m_lib}.plang`.\n\
                 - Keep `{f_entry}` in `main.plang`, importing `{m_lib}` and calling `{m_lib}.{f_pub}`.\n\n{monolith}"
            );

            let nums = [1i64, thresh, thresh + 4, thresh - 1, thresh + 9];
            let exp: i64 = nums
                .iter()
                .copied()
                .filter(|&v| v >= thresh)
                .map(|v| v * mult + bonus)
                .sum();
            let list_s = nums
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            let driver = format!("out {f_entry} \"res\" [{list_s}]\n");

            FullSample {
                base: Sample {
                    category: "multi_file_refactor",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl,
                    test_driver: driver,
                    expected_stdout: vec![format!("res{sep}{exp}")],
                },
                context_files: Vec::new(),
                entry_file: "main.plang",
                min_files: 2,
            }
        }
        1 => {
            // Fix cross-file visibility bug (missing `pub` on exported function, keep helper private)
            let m_lib = *rng.pick(&["math_ext", "num_lib", "util_mod", "ops_lib", "calc_mod"]);
            let f_priv = *rng.pick(&["inner_mul", "helper_step", "base_scale"]);
            let f_pub = *rng.pick(&["transform", "calc_val", "eval_num", "apply_rule"]);
            let f_entry = *rng.pick(&["run_calc", "exec_val", "compute"]);
            let mult = rng.irange(2, 9);
            let add = rng.irange(1, 25);

            let buggy_lib = format!(
                "fn {f_priv} x\n  x * {mult}\n\n\
                 fn {f_pub} x\n  {f_priv}(x) + {add}\n"
            );
            let fixed_lib = format!(
                "fn {f_priv} x\n  x * {mult}\n\n\
                 pub fn {f_pub} x\n  {f_priv}(x) + {add}\n"
            );
            let main_src = format!(
                "use {m_lib}\n\n\
                 fn {f_entry} n\n  {m_lib}.{f_pub}(n)\n"
            );
            let lib_file = format!("{m_lib}.plang");
            let buggy_all = format_multi_file(&[(&lib_file, buggy_lib), ("main.plang", main_src.clone())]);
            let fixed_all = format_multi_file(&[(&lib_file, fixed_lib), ("main.plang", main_src)]);
            let prompt = format!(
                "Fix the cross-file compile error (`symbol '{f_pub}' is not exported by module '{m_lib}'`) in this 2-file v0.1 DSL project. Keep `{f_priv}` private and output both files with `# === file: <name>.plang ===` headers:\n\n{buggy_all}"
            );
            let n = rng.irange(3, 30);
            let driver = format!("out {f_entry} {n}\n");

            FullSample {
                base: Sample {
                    category: "multi_file_refactor",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl: fixed_all,
                    test_driver: driver,
                    expected_stdout: vec![(n * mult + add).to_string()],
                },
                context_files: Vec::new(),
                entry_file: "main.plang",
                min_files: 2,
            }
        }
        _ => {
            // Fix missing `use <lib>` and unqualified cross-module call in `main.plang`
            let m_lib = *rng.pick(&["fmt_ext", "str_mod", "tag_lib", "clean_mod", "text_ext"]);
            let f_pub = *rng.pick(&["slug", "normalize", "make_tag", "clean_str"]);
            let f_entry = *rng.pick(&["build_key", "run_fmt", "label_of"]);
            let sep = *rng.pick(&["-", "_", ".", ":"]);
            let pfx = *rng.pick(&["id", "key", "tag", "doc", "svc"]);

            let lib_src = format!(
                "pub fn {f_pub} s\n  s | trim | lower | split \" \" | join \"{sep}\"\n"
            );
            let buggy_main = format!(
                "fn {f_entry} raw\n  v = {f_pub}(raw)\n  \"{pfx}{sep}$v\"\n"
            );
            let fixed_main = format!(
                "use {m_lib}\n\n\
                 fn {f_entry} raw\n  v = {m_lib}.{f_pub}(raw)\n  \"{pfx}{sep}$v\"\n"
            );
            let lib_file = format!("{m_lib}.plang");
            let buggy_all = format_multi_file(&[(&lib_file, lib_src.clone()), ("main.plang", buggy_main)]);
            let fixed_all = format_multi_file(&[(&lib_file, lib_src), ("main.plang", fixed_main)]);
            let prompt = format!(
                "Fix the cross-file import bug in `main.plang` (it calls `{f_pub}` without `use {m_lib}` or the `{m_lib}.` qualifier). Output both files with `# === file: <name>.plang ===` headers:\n\n{buggy_all}"
            );
            let driver = format!("out {f_entry} \"  Hello Rust  \"\n");

            FullSample {
                base: Sample {
                    category: "multi_file_refactor",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl: fixed_all,
                    test_driver: driver,
                    expected_stdout: vec![format!("{pfx}{sep}hello{sep}rust")],
                },
                context_files: Vec::new(),
                entry_file: "main.plang",
                min_files: 2,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 29: Collection Mutation & Char/Line Ops (`pop`, `del`, `chr`, `ord`, `str.lines`)
// ---------------------------------------------------------------------------

fn gen_collections_chars(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 4);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "drain_top",
                "pop_sum",
                "stack_pop_total",
                "take_last_k",
                "pop_weighted",
                "consume_tail",
            ]);
            let p_xs = *rng.pick(&["xs", "stack", "items", "vals", "buf"]);
            let k = rng.irange(2, 5);
            let mult = rng.irange(1, 10);
            let a = rng.irange(1, 20);
            let b = rng.irange(1, 20);
            let c = rng.irange(1, 20);
            let d = rng.irange(1, 20);
            let e = rng.irange(1, 20);
            let prompt = format!(
                "Write `fn {fname} {p_xs}` that pops up to `{k}` items from `{p_xs}` using `pop` (or `{p_xs}.pop()`), multiplies each popped item by `{mult}`, and returns their sum."
            );
            let use_method = rng.range(0, 2) == 0;
            let pop_expr = if use_method {
                format!("{p_xs}.pop()")
            } else {
                format!("pop {p_xs}")
            };
            let dsl = format!(
                "fn {fname} {p_xs}\n  total = 0\n  for i in 0..{k}\n    v = {pop_expr}\n    if v == none\n      break\n    total += v * {mult}\n  total\n"
            );
            let mut st = vec![a, b, c, d, e];
            let mut total = 0i64;
            for _ in 0..k {
                if let Some(v) = st.pop() {
                    total += v * mult;
                }
            }
            let driver = format!("out {fname} [{a} {b} {c} {d} {e}]\n");
            Sample {
                category: "collections_chars",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![total.to_string()],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "prune_dict",
                "evict_keys",
                "drop_entries",
                "clean_map",
                "remove_and_sum",
                "trim_table",
            ]);
            let p_m = *rng.pick(&["m", "tbl", "scores", "cfg", "entries"]);
            let p_key = *rng.pick(&["drop_key", "key", "target", "rm_key"]);
            let bonus = rng.irange(0, 15);
            let k1 = *rng.pick(&["a", "alpha", "x", "p", "n1"]);
            let k2 = *rng.pick(&["b", "beta", "y", "q", "n2"]);
            let k3 = *rng.pick(&["c", "gamma", "z", "r", "n3"]);
            let v1 = rng.irange(5, 40);
            let v2 = rng.irange(5, 40);
            let v3 = rng.irange(5, 40);
            let prompt = format!(
                "Write `fn {fname} {p_m} {p_key}` that removes `{p_key}` from dict `{p_m}` using `del {p_m} {p_key}` and returns `({p_m} | vals | sum) + {bonus}`."
            );
            let dsl = format!(
                "fn {fname} {p_m} {p_key}\n  del {p_m} {p_key}\n  ({p_m} | vals | sum) + {bonus}\n"
            );
            let driver = format!(
                "d = dict{{\"{k1}\": {v1} \"{k2}\": {v2} \"{k3}\": {v3}}}\nout {fname} d \"{k2}\"\n"
            );
            Sample {
                category: "collections_chars",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(v1 + v3 + bonus).to_string()],
            }
        }
        2 => {
            let fname = *rng.pick(&[
                "shift_ascii",
                "caesar_word",
                "bump_chars",
                "encode_chars",
                "rotate_codepoints",
                "offset_str",
            ]);
            let p_s = *rng.pick(&["s", "text", "word", "src"]);
            let out_var = *rng.pick(&["out_chars", "acc", "buf", "res_chars"]);
            let shift = rng.irange(1, 15);
            let word = *rng.pick(&["abc", "cat", "dog", "hello", "code", "rust", "fast", "loop"]);
            let prompt = format!(
                "Write `fn {fname} {p_s}` that shifts each character of string `{p_s}` forward by `{shift}` codepoints using `ord` and `chr`, returning the joined string."
            );
            let dsl = format!(
                "fn {fname} {p_s}\n  {out_var} = []\n  for ch in {p_s}\n    {out_var}.push (chr (ord ch + {shift}))\n  {out_var} | join \"\"\n"
            );
            let expected: String = word
                .chars()
                .map(|c| char::from_u32(c as u32 + shift as u32).unwrap())
                .collect();
            let driver = format!("out {fname} \"{word}\"\n");
            Sample {
                category: "collections_chars",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![expected],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "active_lines",
                "count_non_comments",
                "filter_config",
                "parse_lines",
                "count_entries",
                "effective_lines",
            ]);
            let p_text = *rng.pick(&["text", "raw", "src", "body", "cfg"]);
            let pfx = *rng.pick(&["#", ";", "//", "--", "!", "%"]);
            let min_len = rng.irange(1, 6);
            let l1 = *rng.pick(&["host=localhost", "port=8080", "mode=prod", "debug=false"]);
            let l2 = *rng.pick(&["workers=4", "timeout=50", "cache=on", "retry=3"]);
            let l3 = *rng.pick(&["log=info", "tls=off", "gzip=true", "pool=16"]);
            let prompt = format!(
                "Write `fn {fname} {p_text}` that splits `{p_text}` with `str.lines`, trims each line, keeps lines with `len it >= {min_len}` that do not start with `\"{pfx}\"`, and returns the count."
            );
            let dsl = format!(
                "fn {fname} {p_text}\n  lines = {p_text} | str.lines | map (trim it) | keep len it >= {min_len} and not (it | starts \"{pfx}\")\n  len lines\n"
            );
            let driver = format!(
                "raw = \"{pfx} header\\n{l1}\\n\\n  {l2}  \\n{pfx} note\\n{l3}\"\nout {fname} raw\n"
            );
            Sample {
                category: "collections_chars",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["3".to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 30: Filesystem Lifecycle (`fs.mkdir`, `fs.stat`, `fs.remove`, `fs.write_bytes`, `fs.read_bytes`)
// ---------------------------------------------------------------------------

fn gen_fs_ops(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    let uid = rng.range(10000, 999999);
    let dir = format!("/tmp/plang_ds_{uid}");
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "write_and_stat",
                "measure_saved",
                "save_check_size",
                "create_and_stat",
                "persist_and_stat",
                "file_byte_size",
            ]);
            let p_dir = *rng.pick(&["dir", "root", "base", "work_dir"]);
            let p_body = *rng.pick(&["payload", "content", "text", "data"]);
            let filename = *rng.pick(&[
                "data.txt",
                "note.log",
                "config.ini",
                "out.txt",
                "meta.cfg",
                "report.md",
                "cache.txt",
                "entry.log",
            ]);
            let extra = rng.irange(0, 12);
            let body = *rng.pick(&[
                "hello world",
                "prefix-compiler",
                "status=ok",
                "alpha-beta-gamma",
                "payload-12345",
            ]);
            let prompt = format!(
                "Write `fn {fname} {p_dir} {p_body}` that creates `{p_dir}` with `fs.mkdir`, registers `defer fs.remove {p_dir}`, writes `{p_body}` to `\"${p_dir}/{filename}\"`, and returns `st.size + {extra}` from `fs.stat`."
            );
            let dsl = format!(
                "fn {fname} {p_dir} {p_body}\n  fs.mkdir {p_dir}\n  defer fs.remove {p_dir}\n  p = \"${p_dir}/{filename}\"\n  fs.write p {p_body}\n  st = fs.stat p\n  st.size + {extra}\n"
            );
            let driver = format!("out {fname} \"{dir}\" \"{body}\"\n");
            Sample {
                category: "fs_ops",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(body.len() as i64 + extra).to_string()],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "stage_and_prune",
                "temp_dir_count",
                "write_remove_list",
                "dir_cleanup_check",
                "prune_sandbox",
                "count_after_rm",
            ]);
            let p_dir = *rng.pick(&["dir", "root", "folder", "sandbox"]);
            let f1 = *rng.pick(&["a.txt", "first.dat", "one.log", "alpha.txt", "f1.cfg"]);
            let f2 = *rng.pick(&["b.txt", "second.dat", "two.log", "beta.txt", "f2.cfg"]);
            let f3 = *rng.pick(&["c.txt", "third.dat", "three.log", "gamma.txt", "f3.cfg"]);
            let prompt = format!(
                "Write `fn {fname} {p_dir}` that creates `{p_dir}` via `fs.mkdir`, defers `fs.remove {p_dir}`, writes `\"{f1}\"`, `\"{f2}\"`, and `\"{f3}\"` inside `{p_dir}`, removes `\"{f2}\"` via `fs.remove`, and returns `len (fs.list {p_dir})`."
            );
            let dsl = format!(
                "fn {fname} {p_dir}\n  fs.mkdir {p_dir}\n  defer fs.remove {p_dir}\n  fs.write \"${p_dir}/{f1}\" \"1\"\n  fs.write \"${p_dir}/{f2}\" \"2\"\n  fs.write \"${p_dir}/{f3}\" \"3\"\n  fs.remove \"${p_dir}/{f2}\"\n  len (fs.list {p_dir})\n"
            );
            let driver = format!("out {fname} \"{dir}\"\n");
            Sample {
                category: "fs_ops",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["2".to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "roundtrip_bin",
                "save_read_bytes",
                "binary_file_sum",
                "persist_bytes",
                "disk_bytes_checksum",
                "store_load_blob",
            ]);
            let p_dir = *rng.pick(&["dir", "work", "base", "root"]);
            let p_hex = *rng.pick(&["raw_hex", "hex_data", "blob_hex", "encoded"]);
            let blob = *rng.pick(&[
                "blob.bin",
                "frame.raw",
                "chunk.dat",
                "pkt.bin",
                "img.raw",
                "buf.bin",
            ]);
            let bias = rng.irange(0, 25);
            let b0 = rng.irange(128, 255);
            let b1 = rng.irange(128, 255);
            let b2 = rng.irange(1, 127);
            let b3 = rng.irange(128, 255);
            let prompt = format!(
                "Write `fn {fname} {p_dir} {p_hex}` that creates `{p_dir}` with `fs.mkdir`, defers `fs.remove {p_dir}`, decodes `{p_hex}` with `bytes.hex_dec`, writes it to `\"${p_dir}/{blob}\"` via `fs.write_bytes`, reads it back via `fs.read_bytes`, and returns the sum of its byte values plus `{bias}`."
            );
            let dsl = format!(
                "fn {fname} {p_dir} {p_hex}\n  fs.mkdir {p_dir}\n  defer fs.remove {p_dir}\n  p = \"${p_dir}/{blob}\"\n  fs.write_bytes p (bytes.hex_dec {p_hex})\n  loaded = fs.read_bytes p\n  total = {bias}\n  for b in loaded\n    total += b\n  total\n"
            );
            let hex = format!("{b0:02x}{b1:02x}{b2:02x}{b3:02x}");
            let driver = format!("out {fname} \"{dir}\" \"{hex}\"\n");
            Sample {
                category: "fs_ops",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(b0 + b1 + b2 + b3 + bias).to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 31: CLI & Process Integration (`proc.run`, `proc.exit`, `str.lines`)
// ---------------------------------------------------------------------------

fn gen_cli_proc(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "run_with_env",
                "read_child_env",
                "spawn_env_echo",
                "proc_env_val",
                "child_env_lookup",
                "inspect_proc_env",
            ]);
            let p_val = *rng.pick(&["val", "v", "tag", "setting"]);
            let env_k = *rng.pick(&[
                "PLANG_TAG",
                "APP_ENV",
                "BUILD_ID",
                "WORKER_KEY",
                "RUN_MODE",
                "SERVICE_TIER",
                "DEPLOY_SLOT",
                "JOB_TOKEN",
            ]);
            let err_str = *rng.pick(&["err", "fail", "missing", "error", "bad"]);
            let env_v = format!(
                "{}_{}",
                *rng.pick(&["alpha", "beta", "prod", "stage", "canary", "v2"]),
                rng.range(10, 999)
            );
            let prompt = format!(
                "Write `fn {fname} {p_val}` that runs `proc.run \"printenv\" [\"{env_k}\"] {{env: dict{{\"{env_k}\": {p_val}}}}}` and returns `res.stdout | trim` if `res.ok` else `\"{err_str}\"`."
            );
            let dsl = format!(
                "fn {fname} {p_val}\n  res = proc.run \"printenv\" [\"{env_k}\"] {{env: dict{{\"{env_k}\": {p_val}}}}}\n  if res.ok\n    ret res.stdout | trim\n  \"{err_str}\"\n"
            );
            let driver = format!("out {fname} \"{env_v}\"\n");
            Sample {
                category: "cli_proc",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![env_v],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "pipe_to_cat",
                "count_stdin_lines",
                "proc_stdin_roundtrip",
                "run_cat_lines",
                "echo_piped_lines",
                "cat_join_lines",
            ]);
            let p_text = *rng.pick(&["text", "input", "body", "lines_in"]);
            let sep = *rng.pick(&[",", "|", ";", "-", ":", "/"]);
            let tag = *rng.pick(&["out", "res", "cat", "pipe", "data"]);
            let w1 = *rng.pick(&["one", "alpha", "red", "north", "cpu"]);
            let w2 = *rng.pick(&["two", "beta", "green", "south", "ram"]);
            let w3 = *rng.pick(&["three", "gamma", "blue", "east", "disk"]);
            let prompt = format!(
                "Write `fn {fname} {p_text}` that pipes `{p_text}` into `proc.run \"cat\" [] {{stdin: {p_text}}}`, splits `res.stdout` using `str.lines`, joins the lines with `\"{sep}\"`, and returns `\"{tag}:$joined\"`."
            );
            let dsl = format!(
                "fn {fname} {p_text}\n  res = proc.run \"cat\" [] {{stdin: {p_text}}}\n  joined = res.stdout | str.lines | join \"{sep}\"\n  \"{tag}:$joined\"\n"
            );
            let driver = format!("out {fname} \"{w1}\\n{w2}\\n{w3}\\n\"\n");
            Sample {
                category: "cli_proc",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{tag}:{w1}{sep}{w2}{sep}{w3}")],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "checked_cmd",
                "must_run",
                "exec_or_exit",
                "run_checked_echo",
                "guard_subproc",
                "echo_or_die",
            ]);
            let p_msg = *rng.pick(&["msg", "text", "arg", "label"]);
            let code = rng.irange(1, 20);
            let pfx = *rng.pick(&["ok", "ran", "cmd", "out", "echo"]);
            let word = format!(
                "{}-{}",
                *rng.pick(&["ok", "ready", "build", "deploy", "sync"]),
                rng.range(100, 9999)
            );
            let prompt = format!(
                "Write `fn {fname} {p_msg}` that calls `proc.run \"echo\" [{p_msg}]`, exits with `proc.exit {code}` if `not res.ok`, and otherwise returns `\"{pfx}:${{res.stdout | trim}}\"`."
            );
            let dsl = format!(
                "fn {fname} {p_msg}\n  res = proc.run \"echo\" [{p_msg}]\n  if not res.ok\n    proc.exit {code}\n  clean = res.stdout | trim\n  \"{pfx}:$clean\"\n"
            );
            let driver = format!("out {fname} \"{word}\"\n");
            Sample {
                category: "cli_proc",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{pfx}:{word}")],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 32: Packed `bytes` (`T:10`), Base64/Hex, XOR & Binary Parsing
// ---------------------------------------------------------------------------

fn gen_bytes_binary(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 4);
    match variant {
        0 => {
            let fname = *rng.pick(&[
                "b64_roundtrip",
                "encode_decode_b64",
                "wrap_b64",
                "codec_b64",
                "b64_verify",
                "roundtrip_b64_str",
            ]);
            let p_s = *rng.pick(&["s", "text", "msg", "payload"]);
            let tag = *rng.pick(&["b64", "ok", "dec", "raw", "utf8", "str"]);
            let sep = *rng.pick(&[":", "=", "-", "|", "/"]);
            let word = format!(
                "{}:{}",
                *rng.pick(&["user", "token", "key", "msg", "item", "node"]),
                rng.range(100, 99999)
            );
            let prompt = format!(
                "Write `fn {fname} {p_s}` that converts `{p_s}` to `bytes` via `bytes.from_str`, encodes it with `bytes.b64_enc`, decodes it back with `bytes.b64_dec`, converts back with `bytes.to_str`, and returns `\"{tag}{sep}$out_s\"`."
            );
            let dsl = format!(
                "fn {fname} {p_s}\n  raw = bytes.from_str {p_s}\n  enc = bytes.b64_enc raw\n  dec = bytes.b64_dec enc\n  out_s = bytes.to_str dec\n  \"{tag}{sep}$out_s\"\n"
            );
            let driver = format!("out {fname} \"{word}\"\n");
            Sample {
                category: "bytes_binary",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{tag}{sep}{word}")],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "is_jpeg_header",
                "check_magic",
                "has_soi_header",
                "inspect_header",
                "match_magic_bytes",
                "verify_magic",
            ]);
            let p_hex = *rng.pick(&["hex_str", "raw_hex", "hdr_hex", "src"]);
            let m0 = *rng.pick(&[0xFFi64, 0x89, 0x47, 0x25, 0x50, 0x4D]);
            let m1 = *rng.pick(&[0xD8i64, 0x50, 0x49, 0x4B, 0x42, 0x5A]);
            let min_len = rng.irange(2, 5);
            let b2 = rng.irange(0, 255);
            let b3 = rng.irange(0, 255);
            let prompt = format!(
                "Write `fn {fname} {p_hex}` that decodes `{p_hex}` with `bytes.hex_dec` and returns `true` iff `len b >= {min_len}`, `b[0] == {m0}`, and `b[1] == {m1}`."
            );
            let dsl = format!(
                "fn {fname} {p_hex}\n  b = bytes.hex_dec {p_hex}\n  len b >= {min_len} and b[0] == {m0} and b[1] == {m1}\n"
            );
            let hex = format!("{m0:02x}{m1:02x}{b2:02x}{b3:02x}");
            let driver = format!("out {fname} \"{hex}\"\n");
            Sample {
                category: "bytes_binary",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["true".to_string()],
            }
        }
        2 => {
            let fname = *rng.pick(&[
                "xor_hex",
                "mask_bytes",
                "cipher_bytes",
                "xor_buffer",
                "flip_hex",
                "xor_stream",
            ]);
            let key = rng.irange(1, 254);
            let b0 = rng.irange(0, 255);
            let b1 = rng.irange(0, 255);
            let b2 = rng.irange(0, 255);
            let b3 = rng.irange(0, 255);
            let prompt = format!(
                "Write `fn {fname} hex_str` that decodes `hex_str` via `bytes.hex_dec`, XORs every byte in place with `{key}` (`b[i] = b[i] bxor {key}`), and returns `bytes.hex_enc b`."
            );
            let dsl = format!(
                "fn {fname} hex_str\n  b = bytes.hex_dec hex_str\n  for i in 0..len b\n    b[i] = b[i] bxor {key}\n  bytes.hex_enc b\n"
            );
            let in_hex = format!("{b0:02x}{b1:02x}{b2:02x}{b3:02x}");
            let out_hex = format!(
                "{:02x}{:02x}{:02x}{:02x}",
                b0 ^ key,
                b1 ^ key,
                b2 ^ key,
                b3 ^ key
            );
            let driver = format!("out {fname} \"{in_hex}\"\n");
            Sample {
                category: "bytes_binary",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![out_hex],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "describe_payload",
                "payload_len_tag",
                "measure_blob",
                "classify_bytes",
                "inspect_payload",
                "tag_blob",
            ]);
            let b0 = rng.irange(1, 250);
            let b1 = rng.irange(1, 250);
            let b2 = rng.irange(1, 250);
            let extra = rng.irange(1, 250);
            let prompt = format!(
                "Write `fn {fname} v` that matches `v` by type: if `bytes`, pushes `{extra}` onto `v` and returns `\"bytes:${{len v}}\"`; if `str`, returns `\"str:${{len v}}\"`; otherwise returns `\"other\"`."
            );
            let dsl = format!(
                "fn {fname} v\n  match v\n    bytes ->\n      v.push {extra}\n      \"bytes:${{len v}}\"\n    str -> \"str:${{len v}}\"\n    _ -> \"other\"\n"
            );
            let driver = format!("b = bytes.new [{b0} {b1} {b2}]\nout {fname} b\n");
            Sample {
                category: "bytes_binary",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["bytes:4".to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 33: Math & Crypto (`sin`/`cos`/`atan2`/`log`/`exp`/`rand`, `crypto.*`)
// ---------------------------------------------------------------------------

fn gen_math_crypto(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 4);
    match variant {
        0 => {
            // Webhook HMAC-SHA256 verification with constant-time crypto.eq
            let fname = *rng.pick(&[
                "verify_webhook",
                "check_hmac_sig",
                "validate_sig",
                "auth_payload",
                "verify_mac",
                "check_signed_body",
            ]);
            let p_sec = *rng.pick(&["secret", "key", "signing_key", "mac_key"]);
            let p_body = *rng.pick(&["body", "payload", "msg", "data"]);
            let p_sig = *rng.pick(&["sig", "header_sig", "token", "digest"]);
            let prefix = *rng.pick(&["sha256=", "hmac:", "v1=", "sig-", ""]);
            let sec = format!(
                "{}_{}",
                *rng.pick(&["whsec", "sk", "hmac", "key", "tok"]),
                rng.range(100, 9999)
            );
            let msg = format!(
                "{{\"ev\":\"{}\",\"n\":{}}}",
                *rng.pick(&["paid", "created", "updated", "deleted", "synced"]),
                rng.range(1, 999)
            );
            let (prompt, dsl, driver) = if prefix.is_empty() {
                (
                    format!(
                        "Write `fn {fname} {p_sec} {p_body} {p_sig}` that computes `crypto.hmac_sha256 {p_sec} {p_body}` and compares it against `{p_sig}` using constant-time `crypto.eq`."
                    ),
                    format!(
                        "fn {fname} {p_sec} {p_body} {p_sig}\n  expected = crypto.hmac_sha256 {p_sec} {p_body}\n  crypto.eq expected {p_sig}\n"
                    ),
                    format!(
                        "good = crypto.hmac_sha256 \"{sec}\" \"{msg_esc}\"\n\
                         out ({fname} \"{sec}\" \"{msg_esc}\" good)\n\
                         out ({fname} \"{sec}\" \"{msg_esc}\" \"0000\")\n",
                        msg_esc = msg.replace('"', "\\\"")
                    ),
                )
            } else {
                (
                    format!(
                        "Write `fn {fname} {p_sec} {p_body} {p_sig}` that computes `mac = crypto.hmac_sha256 {p_sec} {p_body}` and returns `crypto.eq \"{prefix}$mac\" {p_sig}`."
                    ),
                    format!(
                        "fn {fname} {p_sec} {p_body} {p_sig}\n  mac = crypto.hmac_sha256 {p_sec} {p_body}\n  crypto.eq \"{prefix}$mac\" {p_sig}\n"
                    ),
                    format!(
                        "mac = crypto.hmac_sha256 \"{sec}\" \"{msg_esc}\"\n\
                         out ({fname} \"{sec}\" \"{msg_esc}\" \"{prefix}$mac\")\n\
                         out ({fname} \"{sec}\" \"{msg_esc}\" \"{prefix}deadbeef\")\n",
                        msg_esc = msg.replace('"', "\\\"")
                    ),
                )
            };
            Sample {
                category: "math_crypto",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["true".to_string(), "false".to_string()],
            }
        }
        1 => {
            // Content-addressed short SHA-256 fingerprint
            let fname = *rng.pick(&[
                "short_hash",
                "content_id",
                "digest_prefix",
                "fingerprint",
                "hash_tag",
                "blob_id",
            ]);
            let p_ns = *rng.pick(&["ns", "prefix", "bucket", "tag"]);
            let p_txt = *rng.pick(&["text", "body", "data", "content"]);
            let k = rng.irange(8, 24);
            let sep = *rng.pick(&[":", "-", "_", "/"]);
            let ns = *rng.pick(&["doc", "img", "cfg", "pkg", "obj", "key"]);
            let body = format!(
                "{}-{}",
                *rng.pick(&["alpha", "beta", "gamma", "delta", "omega"]),
                rng.range(10, 9999)
            );
            let prompt = format!(
                "Write `fn {fname} {p_ns} {p_txt}` that hashes `\"${{{p_ns}}}{sep}${p_txt}\"` with `crypto.sha256` and returns `\"${{{p_ns}}}{sep}${{h[0..{k}]}}\"`."
            );
            let dsl = format!(
                "fn {fname} {p_ns} {p_txt}\n  h = crypto.sha256 \"${{{p_ns}}}{sep}${p_txt}\"\n  \"${{{p_ns}}}{sep}${{h[0..{k}]}}\"\n"
            );
            let driver = format!(
                "got = {fname} \"{ns}\" \"{body}\"\n\
                 h = crypto.sha256 \"{ns}{sep}{body}\"\n\
                 out (got == \"{ns}{sep}${{h[0..{k}]}}\")\n\
                 out (len got == {})\n",
                ns.len() + sep.len() + k as usize
            );
            Sample {
                category: "math_crypto",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["true".to_string(), "true".to_string()],
            }
        }
        2 => {
            // Transcendental math: sin/cos/atan2/log/exp
            let fname = *rng.pick(&[
                "polar_mag",
                "trig_log_score",
                "math_identity",
                "wave_norm",
                "calc_polar",
                "log_exp_norm",
            ]);
            let r = rng.irange(3, 40);
            let pow2 = rng.irange(2, 10);
            let exp_v = rng.irange(1, 6);
            let angle_idx = rng.range(0, 4);
            let (angle_expr, desc) = match angle_idx {
                0 => ("atan2 1 1", "atan2 1 1"),
                1 => ("atan2 3 4", "atan2 3 4"),
                2 => ("atan2 5 12", "atan2 5 12"),
                _ => ("atan2 8 15", "atan2 8 15"),
            };
            let prompt = format!(
                "Write `fn {fname} r` that sets `theta = {desc}`, computes `x = r * cos theta` and `y = r * sin theta`, and returns `round (sqrt (x * x + y * y) + log (exp {exp_v}) + log {} 2)`.",
                1i64 << pow2
            );
            let dsl = format!(
                "fn {fname} r\n  theta = {angle_expr}\n  x = r * cos theta\n  y = r * sin theta\n  round (sqrt (x * x + y * y) + log (exp {exp_v}) + log {} 2)\n",
                1i64 << pow2
            );
            let driver = format!("out ({fname} {r})\n");
            let expected = r + exp_v + pow2;
            Sample {
                category: "math_crypto",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![expected.to_string()],
            }
        }
        _ => {
            // CSPRNG token generator using crypto.random_bytes + bytes.hex_enc + rand()
            let fname = *rng.pick(&[
                "make_token",
                "gen_nonce",
                "random_key",
                "new_session_id",
                "mint_token",
                "issue_nonce",
            ]);
            let p_pfx = *rng.pick(&["pfx", "prefix", "tag", "kind"]);
            let nbytes = rng.irange(8, 33);
            let sep = *rng.pick(&["_", "-", ":", "."]);
            let pfx = *rng.pick(&["tok", "sid", "key", "nonce", "req", "csrf"]);
            let prompt = format!(
                "Write `fn {fname} {p_pfx}` that generates `{nbytes}` random bytes via `crypto.random_bytes {nbytes}`, hex-encodes them with `bytes.hex_enc`, and returns `\"${{{p_pfx}}}{sep}$hex\"`."
            );
            let dsl = format!(
                "fn {fname} {p_pfx}\n  raw = crypto.random_bytes {nbytes}\n  hex = bytes.hex_enc raw\n  \"${{{p_pfx}}}{sep}$hex\"\n"
            );
            let expected_len = pfx.len() + sep.len() + (nbytes as usize) * 2;
            let driver = format!(
                "t1 = {fname} \"{pfx}\"\n\
                 t2 = {fname} \"{pfx}\"\n\
                 out (len t1 == {expected_len})\n\
                 out (t1 != t2)\n\
                 r = rand()\n\
                 out (r >= 0.0 and r < 1.0)\n"
            );
            Sample {
                category: "math_crypto",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["true".to_string(), "true".to_string(), "true".to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 34: Large Literals (>31 items), URL Encoding, HTTP PATCH & Middleware
// ---------------------------------------------------------------------------

fn gen_http_patch_url(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 4);
    match variant {
        0 => {
            // Build percent-encoded URL query string with url.encode
            let fname = *rng.pick(&[
                "build_query",
                "make_search_url",
                "encode_params",
                "format_url",
                "query_url",
                "build_link",
            ]);
            let k1 = *rng.pick(&["q", "query", "search", "term", "filter"]);
            let k2 = *rng.pick(&["tag", "cat", "sort", "lang", "scope"]);
            let p_base = *rng.pick(&["base", "endpoint", "path", "host"]);
            let v1 = *rng.pick(&["hello world", "a+b&c=d", "rust/plang", "foo?bar=1", "c++ 20"]);
            let v2 = *rng.pick(&["top rated", "v1/beta", "a&b", "us east", "fast+safe"]);
            let base = *rng.pick(&["/search", "/api/v1/find", "/items", "/docs"]);
            let enc = |s: &str| -> String {
                let mut out = String::new();
                for &b in s.as_bytes() {
                    if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                        out.push(b as char);
                    } else {
                        out.push_str(&format!("%{b:02X}"));
                    }
                }
                out
            };
            let prompt = format!(
                "Write `fn {fname} {p_base} a b` that returns `\"${p_base}?{k1}=${{url.encode a}}&{k2}=${{url.encode b}}\"` using `url.encode`."
            );
            let dsl = format!(
                "fn {fname} {p_base} a b\n  ea = url.encode a\n  eb = url.encode b\n  \"${p_base}?{k1}=$ea&{k2}=$eb\"\n"
            );
            let driver = format!("out ({fname} \"{base}\" \"{v1}\" \"{v2}\")\n");
            let expected = format!("{base}?{k1}={}&{k2}={}", enc(v1), enc(v2));
            Sample {
                category: "http_patch_url",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![expected],
            }
        }
        1 => {
            // Parse & url.decode query string into dict
            let fname = *rng.pick(&[
                "parse_query",
                "decode_qs",
                "split_query",
                "extract_params",
                "read_query",
                "query_to_dict",
            ]);
            let p_qs = *rng.pick(&["qs", "query", "raw", "params"]);
            let k1 = *rng.pick(&["name", "city", "title", "user", "role"]);
            let k2 = *rng.pick(&["note", "tag", "msg", "path", "mode"]);
            let (raw1, dec1) = *rng.pick(&[
                ("Ada+Lovelace", "Ada Lovelace"),
                ("New%20York", "New York"),
                ("a%2Fb%26c", "a/b&c"),
                ("hello%20world%21", "hello world!"),
            ]);
            let (raw2, dec2) = *rng.pick(&[
                ("fast+safe", "fast safe"),
                ("v1%2Fprod", "v1/prod"),
                ("ok%3D1", "ok=1"),
                ("alpha%20beta", "alpha beta"),
            ]);
            let prompt = format!(
                "Write `fn {fname} {p_qs}` that splits `{p_qs}` on `\"&\"`, splits each non-empty pair on `\"=\"`, decodes both key and value with `url.decode`, and stores them in a `dict{{}}`."
            );
            let dsl = format!(
                "fn {fname} {p_qs}\n  out_d = dict{{}}\n  for part in {p_qs} | split \"&\"\n    if len part > 0\n      kv = part | split \"=\"\n      if len kv >= 2\n        out_d[url.decode kv[0]] = url.decode kv[1]\n  out_d\n"
            );
            let driver = format!(
                "d = {fname} \"{k1}={raw1}&{k2}={raw2}\"\n\
                 out d[\"{k1}\"]\n\
                 out d[\"{k2}\"]\n"
            );
            Sample {
                category: "http_patch_url",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![dec1.to_string(), dec2.to_string()],
            }
        }
        2 => {
            // Large >31 element lookup table literal (exercises auto-chunking)
            let fname = *rng.pick(&[
                "lookup_table",
                "table_entry",
                "get_weight",
                "read_lut",
                "score_slot",
                "quant_lookup",
            ]);
            let n = rng.range(36, 48);
            let start = rng.irange(1, 10);
            let step = rng.irange(1, 5);
            let idx = rng.range(32, n);
            let vals: Vec<i64> = (0..n).map(|i| start + (i as i64) * step).collect();
            let list_s = vals
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            let prompt = format!(
                "Write `fn {fname} idx` containing a {n}-element literal lookup table `[{list_s}]` and returning `tbl[idx] + len tbl`."
            );
            let dsl = format!("fn {fname} idx\n  tbl = [{list_s}]\n  tbl[idx] + len tbl\n");
            let driver = format!("out ({fname} {idx})\n");
            let expected = vals[idx] + n as i64;
            Sample {
                category: "http_patch_url",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![expected.to_string()],
            }
        }
        _ => {
            // HTTP PATCH route + http.use auth/CORS middleware setup
            let res = *rng.pick(&["items", "tasks", "users", "notes", "books", "tickets", "jobs"]);
            let field = *rng.pick(&["name", "title", "status", "label", "summary"]);
            let hdr_key = *rng.pick(&["x-api-key", "x-token", "x-auth", "x-secret"]);
            let secret = format!(
                "{}_{}",
                *rng.pick(&["sec", "key", "tok", "api"]),
                rng.range(10, 999)
            );
            let store_var = *rng.pick(&["store", "db", "repo", "state"]);
            let err_msg = *rng.pick(&["unauthorized", "forbidden", "invalid key", "denied"]);
            let prompt = format!(
                "Write an HTTP router module using `use http` with `{store_var} = {{items: []}}`, a middleware via `http.use fn req next ->` that returns `http.err 401 \"{err_msg}\"` when `req.headers[\"{hdr_key}\"] != \"{secret}\"` and otherwise calls `next req`, plus a `patch \"/{res}/:id:int\" {{{field}: str}} req` route that finds the item by `req.params.id`, updates `{field}` to `req.json.{field}`, and responds with `http.send 200 hit` (or `http.err 404 \"not found\"`)."
            );
            let dsl = format!(
                "use http\n\n\
                 {store_var} = {{items: []}}\n\n\
                 http.use fn req next ->\n  \
                   if req.headers[\"{hdr_key}\"] != \"{secret}\"\n    \
                     ret http.err 401 \"{err_msg}\"\n  \
                   next req\n\n\
                 patch \"/{res}/:id:int\" {{{field}: str}} req\n  \
                   hit = {store_var}.items | find it.id == req.params.id\n  \
                   if not hit\n    \
                     ret http.err 404 \"not found\"\n  \
                   hit.{field} = req.json.{field}\n  \
                   http.send 200 hit\n"
            );
            let driver = format!("out len {store_var}.items\n");
            Sample {
                category: "http_patch_url",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["0".to_string()],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 35: Hash Set Built-in Type (`T:11`, `set.*`)
// ---------------------------------------------------------------------------

fn gen_hash_set(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            // Set algebra: union, inter, diff on two lists
            let fname = *rng.pick(&[
                "set_summary",
                "compare_sets",
                "tag_overlap",
                "set_metrics",
                "diff_and_inter",
                "analyze_tags",
            ]);
            let op_idx = rng.range(0, 3);
            let (op_name, op_fn) = match op_idx {
                0 => ("union", "set.union"),
                1 => ("intersection", "set.inter"),
                _ => ("difference", "set.diff"),
            };
            let sep = *rng.pick(&[",", "|", "-", " ", "/"]);
            let words = [
                "alpha", "beta", "gamma", "delta", "echo", "foxtrot", "golf", "hotel", "india",
                "juliet",
            ];
            let i0 = rng.range(0, 3);
            let i1 = rng.range(3, 6);
            let i2 = rng.range(6, 8);
            let i3 = rng.range(8, 10);
            let a = [words[i0], words[i1], words[i2]];
            let b = [words[i1], words[i2], words[i3]];
            let mut exp_v: Vec<&str> = match op_idx {
                0 => vec![words[i0], words[i1], words[i2], words[i3]],
                1 => vec![words[i1], words[i2]],
                _ => vec![words[i0]],
            };
            exp_v.sort_unstable();
            let prompt = format!(
                "Write `fn {fname} a b` that converts `a` and `b` to hash sets with `set`, computes their {op_name} with `{op_fn}`, sorts the result, and joins it with `\"{sep}\"`."
            );
            let dsl = format!(
                "fn {fname} a b\n  sa = set a\n  sb = set b\n  {op_fn} sa sb | sort | join \"{sep}\"\n"
            );
            let driver = format!(
                "out ({fname} [\"{}\" \"{}\" \"{}\"] [\"{}\" \"{}\" \"{}\"])\n",
                a[0], a[1], a[2], b[0], b[1], b[2]
            );
            Sample {
                category: "hash_set",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp_v.join(sep)],
            }
        }
        1 => {
            // Mutable set tracking unique additions + removal + membership
            let fname = *rng.pick(&[
                "track_unique",
                "count_new_items",
                "unique_after_drop",
                "dedup_and_drop",
                "filter_set",
                "set_ledger",
            ]);
            let p_xs = *rng.pick(&["xs", "items", "nums", "vals"]);
            let p_drop = *rng.pick(&["drop_v", "ban", "remove_v", "skip"]);
            let a = rng.irange(1, 20);
            let b = rng.irange(21, 40);
            let c = rng.irange(41, 60);
            let d = rng.irange(61, 80);
            let prompt = format!(
                "Write `fn {fname} {p_xs} {p_drop}` that starts with `seen = set()`, iterates over `{p_xs}` calling `set.add seen x` and counting how many additions returned `true`, removes `{p_drop}` via `set.del seen {p_drop}`, and returns `\"$added:${{len seen}}:${{{p_drop} in seen}}\"`."
            );
            let dsl = format!(
                "fn {fname} {p_xs} {p_drop}\n  seen = set()\n  added = 0\n  for x in {p_xs}\n    if set.add seen x\n      added += 1\n  set.del seen {p_drop}\n  \"$added:${{len seen}}:${{{p_drop} in seen}}\"\n"
            );
            let driver = format!("out ({fname} [{a} {b} {a} {c} {b} {d}] {b})\n");
            Sample {
                category: "hash_set",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["4:3:false".to_string()],
            }
        }
        _ => {
            // Pattern matching on `set` (T:11) + json.dump
            let fname = *rng.pick(&[
                "describe_collection",
                "classify_set",
                "inspect_set",
                "tag_set_val",
                "format_set_or_list",
                "match_set_kind",
            ]);
            let p_v = *rng.pick(&["v", "x", "val", "col"]);
            let pfx_set = *rng.pick(&["set", "unique", "hashset", "S"]);
            let pfx_list = *rng.pick(&["list", "seq", "arr", "L"]);
            let other_tag = *rng.pick(&["other", "unknown", "misc", "none"]);
            let n1 = rng.irange(1, 30);
            let n2 = rng.irange(31, 60);
            let n3 = rng.irange(61, 90);
            let prompt = format!(
                "Write `fn {fname} {p_v}` using `match {p_v}`: if `set`, return `\"{pfx_set}:${{len {p_v}}}\"`; if `list`, return `\"{pfx_list}:${{len {p_v}}}\"`; otherwise return `\"{other_tag}\"`."
            );
            let dsl = format!(
                "fn {fname} {p_v}\n  match {p_v}\n    set -> \"{pfx_set}:${{len {p_v}}}\"\n    list -> \"{pfx_list}:${{len {p_v}}}\"\n    _ -> \"{other_tag}\"\n"
            );
            let driver = format!(
                "out ({fname} (set [{n1} {n2} {n1} {n3}]))\n\
                 out ({fname} [{n1} {n2}])\n\
                 out ({fname} 42)\n"
            );
            Sample {
                category: "hash_set",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![
                    format!("{pfx_set}:3"),
                    format!("{pfx_list}:2"),
                    other_tag.to_string(),
                ],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NEW Family 36: Shared Concurrency (`chan` T:12, `atom` T:13, `task.timeout`)
// ---------------------------------------------------------------------------

fn gen_shared_concurrency(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            // Bounded channel producer-consumer via task.all
            let fname = *rng.pick(&[
                "pipe_sum",
                "chan_worker_sum",
                "stream_total",
                "produce_consume",
                "channel_pipeline",
                "queued_sum",
            ]);
            let cap = rng.irange(2, 9);
            let scale = rng.irange(1, 7);
            let n = rng.irange(5, 25);
            let ch_var = *rng.pick(&["ch", "q", "pipe", "bus"]);
            let prompt = format!(
                "Write `fn {fname} n` that creates a bounded channel `{ch_var} = chan.new {cap}`, runs a producer and consumer in parallel via `task.all`, where the producer sends `i * {scale}` for `i` in `1..(n + 1)` via `chan.send` and then calls `chan.close {ch_var}`, and the consumer loops calling `chan.recv {ch_var}` until `none`, returning the total sum."
            );
            let dsl = format!(
                "fn {fname} n\n  \
                   {ch_var} = chan.new {cap}\n  \
                   prod = fn ->\n    \
                     for i in 1..(n + 1)\n      \
                       chan.send {ch_var} (i * {scale})\n    \
                     chan.close {ch_var}\n    \
                     0\n  \
                   cons = fn ->\n    \
                     total = 0\n    \
                     while true\n      \
                       v = chan.recv {ch_var}\n      \
                       if v == none\n        \
                         break\n      \
                       total += v\n    \
                     total\n  \
                   res = task.all [prod cons]\n  \
                   res[1]\n"
            );
            let driver = format!("out ({fname} {n})\n");
            let expected: i64 = (1..=n).map(|i| i * scale).sum();
            Sample {
                category: "shared_concurrency",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![expected.to_string()],
            }
        }
        1 => {
            // Concurrent atom.swap counter across parallel workers
            let fname = *rng.pick(&[
                "parallel_count",
                "atomic_total",
                "shared_tally",
                "concurrent_sum",
                "atom_workers",
                "sync_counter",
            ]);
            let init = rng.irange(0, 20);
            let step = rng.irange(1, 6);
            let workers = rng.range(2, 5);
            let iters = rng.irange(10, 40);
            let a_var = *rng.pick(&["acc", "counter", "state", "tally"]);
            let worker_list = vec!["work"; workers].join(" ");
            let prompt = format!(
                "Write `fn {fname} n` that creates `{a_var} = atom.new {init}`, spawns {workers} parallel workers with `task.all` where each worker runs `n` iterations of `atom.swap {a_var} fn v -> v + {step}`, and returns `atom.get {a_var}`."
            );
            let dsl = format!(
                "fn {fname} n\n  \
                   {a_var} = atom.new {init}\n  \
                   work = fn ->\n    \
                     for i in 0..n\n      \
                       atom.swap {a_var} fn v -> v + {step}\n    \
                     0\n  \
                   task.all [{worker_list}]\n  \
                   atom.get {a_var}\n"
            );
            let driver = format!("out ({fname} {iters})\n");
            let expected = init + (workers as i64) * iters * step;
            Sample {
                category: "shared_concurrency",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![expected.to_string()],
            }
        }
        _ => {
            // task.timeout with try/catch fallback
            let fname = *rng.pick(&[
                "with_timeout",
                "run_bounded",
                "guarded_job",
                "timed_exec",
                "safe_deadline",
                "deadline_call",
            ]);
            let limit_ms = rng.irange(12, 26);
            let fallback = *rng.pick(&["timed_out", "expired", "deadline", "fallback", "aborted"]);
            let ok_val = format!(
                "{}_{}",
                *rng.pick(&["ok", "done", "ready", "result", "value"]),
                rng.range(1, 999)
            );
            let prompt = format!(
                "Write `fn {fname} work` that executes `task.timeout {limit_ms} work` inside `try`/`catch e`, returning the result if it finishes in time or `\"{fallback}\"` on timeout."
            );
            let dsl = format!(
                "fn {fname} work\n  try\n    task.timeout {limit_ms} work\n  catch e\n    \"{fallback}\"\n"
            );
            let driver = format!(
                "out ({fname} fn -> \"{ok_val}\")\n\
                 slow = fn ->\n  time.sleep 150\n  \"late\"\n\
                 out ({fname} slow)\n"
            );
            Sample {
                category: "shared_concurrency",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![ok_val, fallback.to_string()],
            }
        }
    }
}

fn gen_net_tcp(rng: &mut Rng) -> Sample {
    match rng.range(0, 2) {
        0 => {
            let fname = *rng.pick(&[
                "tcp_echo",
                "tcp_roundtrip",
                "loopback_echo",
                "ping_tcp",
                "echo_once",
                "tcp_exchange",
                "socket_echo",
            ]);
            let p_msg = *rng.pick(&["msg", "data", "payload", "text"]);
            let prefix = *rng.pick(&[
                "echo:", "reply:", "pong:", "ok:", "ack:", "rx:", "resp:", "srv:",
            ]);
            let max_bytes = *rng.pick(&[128, 256, 512, 1024]);
            let timeout_ms = *rng.pick(&[1000, 1500, 2000, 2500, 3000]);
            let word = *rng.pick(&["hello", "ping", "world", "alpha", "beta", "gamma", "delta"]);
            let num = rng.range(10, 999);
            let payload = format!("{word}_{num}");
            let prompt = format!(
                "Write `fn {fname} {p_msg}` that binds a loopback TCP listener on `127.0.0.1` port `0` (`defer net.close srv`), runs server & client concurrently via `task.all` (timeout `{timeout_ms}` ms) where the server accepts a connection, reads up to `{max_bytes}` bytes, writes `\"{prefix}\"` + received text back, and the client connects to `srv.port`, writes `{p_msg}`, reads up to `{max_bytes}` bytes, and returns the decoded string."
            );
            let dsl = format!(
                "fn {fname} {p_msg}\n\
                 \x20\x20srv = net.tcp_listen \"127.0.0.1\" 0\n\
                 \x20\x20defer net.close srv\n\
                 \x20\x20port = srv.port\n\
                 \x20\x20server = fn ->\n\
                 \x20\x20\x20\x20conn = net.tcp_accept srv {timeout_ms}\n\
                 \x20\x20\x20\x20defer net.close conn\n\
                 \x20\x20\x20\x20raw = net.read conn {max_bytes} {timeout_ms}\n\
                 \x20\x20\x20\x20txt = bytes.to_str raw\n\
                 \x20\x20\x20\x20net.write conn \"{prefix}$txt\"\n\
                 \x20\x20client = fn ->\n\
                 \x20\x20\x20\x20c = net.tcp_connect \"127.0.0.1\" port {timeout_ms}\n\
                 \x20\x20\x20\x20defer net.close c\n\
                 \x20\x20\x20\x20net.write c {p_msg}\n\
                 \x20\x20\x20\x20bytes.to_str (net.read c {max_bytes} {timeout_ms})\n\
                 \x20\x20res = task.all [server client]\n\
                 \x20\x20res[1]\n"
            );
            let driver = format!("out ({fname} \"{payload}\")\n");
            Sample {
                category: "net_tcp",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{prefix}{payload}")],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "accept_with_timeout",
                "tcp_timeout_guard",
                "try_accept",
                "probe_accept",
            ]);
            let timeout_ms = rng.irange(15, 45);
            let fallback = format!(
                "{}_{}",
                *rng.pick(&["timeout", "idle", "no_peer", "expired"]),
                rng.range(1, 999)
            );
            let prompt = format!(
                "Write `fn {fname} ()` that binds a loopback TCP listener on `127.0.0.1` port `0` with `defer net.close srv`, attempts `net.tcp_accept srv {timeout_ms}` inside `try`/`catch e`, and returns `\"{fallback}\"` when the accept times out."
            );
            let dsl = format!(
                "fn {fname}\n\
                 \x20\x20srv = net.tcp_listen \"127.0.0.1\" 0\n\
                 \x20\x20defer net.close srv\n\
                 \x20\x20try\n\
                 \x20\x20\x20\x20c = net.tcp_accept srv {timeout_ms}\n\
                 \x20\x20\x20\x20net.close c\n\
                 \x20\x20\x20\x20\"connected\"\n\
                 \x20\x20catch e\n\
                 \x20\x20\x20\x20\"{fallback}\"\n"
            );
            let driver = format!("out {fname}()\n");
            Sample {
                category: "net_tcp",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![fallback],
            }
        }
    }
}

fn gen_regex_nfa(rng: &mut Rng) -> Sample {
    match rng.range(0, 4) {
        0 => {
            let fname = *rng.pick(&[
                "extract_nums",
                "find_numbers",
                "scan_ints",
                "parse_digits",
                "collect_nums",
                "read_ints",
                "pull_numbers",
                "gather_digits",
            ]);
            let p_text = *rng.pick(&["text", "raw", "line", "input"]);
            let rx_var = *rng.pick(&["rx", "pat", "re_num"]);
            let pat = *rng.pick(&["\\\\d+", "[0-9]+"]);
            let min_v = rng.range(0, 35);
            let a = rng.range(10, 99);
            let b = rng.range(100, 999);
            let c = rng.range(1, 30);
            let tag = *rng.pick(&["id", "code", "item", "val", "num"]);
            let (prompt, dsl, expected_nums) = if min_v == 0 {
                (
                    format!(
                        "Write `fn {fname} {p_text}` that compiles `{rx_var} = re.compile \"{pat}\"`, finds all matches in `{p_text}` via `re.find_all`, and returns the list of matched integer values."
                    ),
                    format!(
                        "fn {fname} {p_text}\n\
                         \x20\x20{rx_var} = re.compile \"{pat}\"\n\
                         \x20\x20re.find_all {rx_var} {p_text} | map (int it.text)\n"
                    ),
                    vec![a, b, c],
                )
            } else {
                let kept: Vec<usize> = [a, b, c].into_iter().filter(|&v| v >= min_v).collect();
                (
                    format!(
                        "Write `fn {fname} {p_text}` that compiles `{rx_var} = re.compile \"{pat}\"`, extracts all integer matches in `{p_text}` via `re.find_all`, and keeps only values `>= {min_v}`."
                    ),
                    format!(
                        "fn {fname} {p_text}\n\
                         \x20\x20{rx_var} = re.compile \"{pat}\"\n\
                         \x20\x20re.find_all {rx_var} {p_text} | map (int it.text) | keep it >= {min_v}\n"
                    ),
                    kept,
                )
            };
            let exp_str = format!(
                "[{}]",
                expected_nums
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let driver = format!("out ({fname} \"{tag}={a}, next={b}, last={c}\")\n");
            Sample {
                category: "regex_nfa",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp_str],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "parse_pair",
                "split_kv_re",
                "extract_kv",
                "match_kv",
                "read_tag",
                "decode_kv",
                "find_binding",
                "capture_pair",
            ]);
            let p_s = *rng.pick(&["s", "text", "line", "raw"]);
            let in_sep = *rng.pick(&["=", ":", "->"]);
            let out_sep = *rng.pick(&[":", "=", "/", "|"]);
            let fallback = *rng.pick(&["none", "missing", "empty", "unset", "n/a"]);
            let k = *rng.pick(&["host", "user", "mode", "role", "env"]);
            let v = format!(
                "{}_{}",
                *rng.pick(&["prod", "dev", "stage", "local", "edge"]),
                rng.range(1, 99)
            );
            let prompt = format!(
                "Write `fn {fname} {p_s}` that uses `re.find \"(\\\\w+){in_sep}(\\\\w+)\" {p_s}` and returns `\"${{m.groups[0]}}{out_sep}${{m.groups[1]}}\"` if matched, or `\"{fallback}\"` otherwise."
            );
            let dsl = format!(
                "fn {fname} {p_s}\n\
                 \x20\x20m = re.find \"(\\\\w+){in_sep}(\\\\w+)\" {p_s}\n\
                 \x20\x20if m == none\n\
                 \x20\x20\x20\x20ret \"{fallback}\"\n\
                 \x20\x20\"${{m.groups[0]}}{out_sep}${{m.groups[1]}}\"\n"
            );
            let driver = format!(
                "out ({fname} \"[{k}{in_sep}{v}]\")\nout ({fname} \"no_separator_here\")\n"
            );
            Sample {
                category: "regex_nfa",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{k}{out_sep}{v}"), fallback.to_string()],
            }
        }
        2 => {
            let fname = *rng.pick(&[
                "redact_digits",
                "mask_numbers",
                "scrub_nums",
                "hide_digits",
                "censor_ints",
                "obfuscate_nums",
                "strip_digits",
            ]);
            let p_s = *rng.pick(&["s", "text", "raw", "line"]);
            let pat = *rng.pick(&["\\\\d+", "[0-9]+"]);
            let mask = *rng.pick(&["#", "*", "X", "?", "_", "0", "NUM", "[N]"]);
            let pfx = *rng.pick(&["", "clean:", "redacted:", "safe:"]);
            let n1 = rng.range(100, 999);
            let n2 = rng.range(10, 99);
            let w = *rng.pick(&["order", "ticket", "acct", "ref", "case"]);
            let (prompt, dsl) = if pfx.is_empty() {
                (
                    format!(
                        "Write `fn {fname} {p_s}` that uses `re.replace \"{pat}\" {p_s} \"{mask}\"` to replace all digit runs with `\"{mask}\"`."
                    ),
                    format!(
                        "fn {fname} {p_s}\n\
                         \x20\x20re.replace \"{pat}\" {p_s} \"{mask}\"\n"
                    ),
                )
            } else {
                (
                    format!(
                        "Write `fn {fname} {p_s}` that replaces all digit runs matching `\"{pat}\"` in `{p_s}` with `\"{mask}\"` via `re.replace` and prefixes the result with `\"{pfx}\"`."
                    ),
                    format!(
                        "fn {fname} {p_s}\n\
                         \x20\x20out_s = re.replace \"{pat}\" {p_s} \"{mask}\"\n\
                         \x20\x20\"{pfx}$out_s\"\n"
                    ),
                )
            };
            let driver = format!("out ({fname} \"{w}-{n1}-{n2}\")\n");
            Sample {
                category: "regex_nfa",
                difficulty: "easy",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{pfx}{w}-{mask}-{mask}")],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "is_valid_code",
                "check_token_fmt",
                "match_id_fmt",
                "validate_slug",
                "verify_code",
                "matches_tag",
            ]);
            let p_s = *rng.pick(&["s", "code", "raw", "val"]);
            let pfx = *rng.pick(&["ID", "USR", "ORD", "SKU", "JOB", "TXN", "KEY", "SRV"]);
            let sep = *rng.pick(&["-", "_", ":"]);
            let ok_tag = *rng.pick(&["valid", "ok", "pass", "matched"]);
            let bad_tag = *rng.pick(&["invalid", "bad", "reject", "miss"]);
            let num = rng.range(100, 9999);
            let pattern = format!("^{pfx}{sep}\\\\d+$");
            let prompt = format!(
                "Write `fn {fname} {p_s}` that checks whether `{p_s}` matches `\"{pattern}\"` using `re.match`, returning `\"{ok_tag}\"` if true or `\"{bad_tag}\"` otherwise."
            );
            let dsl = format!(
                "fn {fname} {p_s}\n\
                 \x20\x20if re.match \"{pattern}\" {p_s}\n\
                 \x20\x20\x20\x20ret \"{ok_tag}\"\n\
                 \x20\x20\"{bad_tag}\"\n"
            );
            let driver = format!(
                "out ({fname} \"{pfx}{sep}{num}\")\nout ({fname} \"{pfx}{sep}abc\")\n"
            );
            Sample {
                category: "regex_nfa",
                difficulty: "medium",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![ok_tag.to_string(), bad_tag.to_string()],
            }
        }
    }
}

fn gen_bytes_buffers_endian(rng: &mut Rng) -> Sample {
    match rng.range(0, 3) {
        0 => {
            let fname = *rng.pick(&[
                "roundtrip_frame",
                "pack_unpack_hdr",
                "encode_decode_pkt",
                "binary_frame",
                "codec_header",
            ]);
            let magic = rng.range(0xA000, 0xFFEF) as u16;
            let seq = rng.range(100_000, 9_999_999) as u32;
            let tag_le = rng.range(0x1000, 0xFFFE) as u16;
            let crc_le = rng.range(0x0101_0000, 0x7FFF_FFFF) as u32;
            let pad_n = rng.range(1, 5);
            let pad_b = *rng.pick(&[0x00u8, 0x55, 0xAA, 0xFF]);
            let payload = format!(
                "{}_{}",
                *rng.pick(&["img", "pkt", "msg", "blk", "chunk", "hdr"]),
                rng.range(10, 999)
            );
            let prompt = format!(
                "Write `fn {fname} payload` that builds a binary frame in a `bytes` buffer using hex literals and endian helpers: push big-endian u16 `0x{magic:04X}`, big-endian u32 `{seq}`, little-endian u16 `0x{tag_le:04X}`, little-endian u32 `0x{crc_le:08X}`, extend in-place with `payload` (`bytes.extend`), append `{pad_n}` padding bytes `0x{pad_b:02X}` using `for _ in 0..{pad_n}`, then read back the 4 header fields via `bytes.u16_be`, `bytes.u32_be`, `bytes.u16_le`, `bytes.u32_le` and return `\"${{m}}:${{s}}:${{t}}:${{c}}:${{len buf}}\"`."
            );
            let dsl = format!(
                "fn {fname} payload\n\
                 \x20\x20st = {{buf: bytes.new 0}}\n\
                 \x20\x20buf = st.buf\n\
                 \x20\x20bytes.push_u16_be buf 0x{magic:04X}\n\
                 \x20\x20bytes.push_u32_be buf {seq}\n\
                 \x20\x20bytes.push_u16_le buf 0x{tag_le:04X}\n\
                 \x20\x20bytes.push_u32_le buf 0x{crc_le:08X}\n\
                 \x20\x20bytes.extend buf payload\n\
                 \x20\x20for _ in 0..{pad_n}\n\
                 \x20\x20\x20\x20buf.push 0x{pad_b:02X}\n\
                 \x20\x20m = bytes.u16_be buf 0\n\
                 \x20\x20s = bytes.u32_be buf 2\n\
                 \x20\x20t = bytes.u16_le buf 6\n\
                 \x20\x20c = bytes.u32_le buf 8\n\
                 \x20\x20\"$m:$s:$t:$c:${{len buf}}\"\n"
            );
            let total_len = 12 + payload.len() + pad_n;
            let driver = format!("out ({fname} (bytes.from_str \"{payload}\"))\n");
            Sample {
                category: "bytes_buffers_endian",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{magic}:{seq}:{tag_le}:{crc_le}:{total_len}")],
            }
        }
        1 => {
            let fname = *rng.pick(&[
                "scan_delim_offsets",
                "find_all_bounds",
                "collect_markers",
                "index_segments",
                "locate_parts",
                "scan_markers",
                "extract_between",
            ]);
            let p_raw = *rng.pick(&["raw", "buf", "data"]);
            let p_delim = *rng.pick(&["delim", "sep", "marker"]);
            let v_off = *rng.pick(&["offsets", "hits", "marks"]);
            let out_sep = *rng.pick(&[":", "|", "->"]);
            let delim = *rng.pick(&["--", "::", "||", "##", "==", ";;", "@@", "~~"]);
            let w1 = format!(
                "{}{}",
                *rng.pick(&["alpha", "beta", "gamma", "delta", "omega"]),
                rng.range(1, 99)
            );
            let w2 = format!(
                "{}{}",
                *rng.pick(&["red", "blue", "gold", "jade", "ruby"]),
                rng.range(1, 99)
            );
            let w3 = format!(
                "{}{}",
                *rng.pick(&["north", "south", "east", "west"]),
                rng.range(1, 99)
            );
            let fill_ch = *rng.pick(&[0x2Au8, 0x2Du8, 0x3Du8, 0x5Fu8, 0x23u8, 0x7Eu8]);
            let joined = format!("{w1}{delim}{w2}{delim}{w3}");
            let p1 = w1.len();
            let p2 = w1.len() + delim.len() + w2.len();
            let prompt = format!(
                "Write `fn {fname} {p_raw} {p_delim}` that scans `{p_raw}` (`bytes`) without slicing using `bytes.index_from` in a `while` loop to collect all byte offsets of `{p_delim}` into `{v_off}`, also copies the bytes between the first two delimiters into a `bytes.fill` buffer initialized with `0x{fill_ch:02X}` using `bytes.copy_into`, and returns `\"${{{v_off}}}{out_sep}${{bytes.to_str mid}}\"`."
            );
            let dsl = format!(
                "fn {fname} {p_raw} {p_delim}\n\
                 \x20\x20{v_off} = []\n\
                 \x20\x20pos = 0\n\
                 \x20\x20dlen = len {p_delim}\n\
                 \x20\x20while true\n\
                 \x20\x20\x20\x20found = bytes.index_from {p_raw} {p_delim} pos\n\
                 \x20\x20\x20\x20if found == none\n\
                 \x20\x20\x20\x20\x20\x20break\n\
                 \x20\x20\x20\x20{v_off}.push found\n\
                 \x20\x20\x20\x20pos = found + dlen\n\
                 \x20\x20span = {v_off}[1] - ({v_off}[0] + dlen)\n\
                 \x20\x20mid = bytes.new span\n\
                 \x20\x20bytes.fill mid 0x{fill_ch:02X}\n\
                 \x20\x20bytes.copy_into mid 0 {p_raw} ({v_off}[0] + dlen) span\n\
                 \x20\x20\"${v_off}{out_sep}${{bytes.to_str mid}}\"\n"
            );
            let driver = format!(
                "out ({fname} (bytes.from_str \"{joined}\") (bytes.from_str \"{delim}\"))\n"
            );
            Sample {
                category: "bytes_buffers_endian",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("[{p1}, {p2}]{out_sep}{w2}")],
            }
        }
        _ => {
            let fname = *rng.pick(&[
                "unpack_u64_lanes",
                "extract_bytes_ushr",
                "split_nibbles_ushr",
                "decode_bit_lanes",
                "shift_lanes",
            ]);
            let count = rng.range(4, 9);
            let init_v = rng.range(1, 50) as i64;
            let hi_byte = rng.range(0x80, 0xFF) as u64;
            let lo_bits = (rng.next_u64() & 0x00FF_FFFF_FFFF_FFFF) | 0x0001_0203_0405_0607;
            let raw_u64 = (hi_byte << 56) | lo_bits;
            let mask_bits = *rng.pick(&[0b1111_1111u64, 0b0111_1111u64, 0b0011_1111u64]);
            let mask_str = format!("0b{:04b}_{:04b}", (mask_bits >> 4) & 0xF, mask_bits & 0xF);
            let mut expected_lanes = vec![init_v; count];
            for (i, slot) in expected_lanes.iter_mut().enumerate().take(count) {
                let shifted = raw_u64.wrapping_shr((i as u32) * 8);
                *slot = (shifted & mask_bits) as i64;
            }
            let expected_sum: i64 = expected_lanes.iter().sum();
            let hex_val = format!(
                "0x{:04X}_{:04X}_{:04X}_{:04X}",
                (raw_u64 >> 48) & 0xFFFF,
                (raw_u64 >> 32) & 0xFFFF,
                (raw_u64 >> 16) & 0xFFFF,
                raw_u64 & 0xFFFF
            );
            let prompt = format!(
                "Write `fn {fname} x` that initializes a `{count}`-element list via `list.fill {count} {init_v}`, fills each index `i` in `0..{count}` with `ushr x (i * 8) band {mask_str}`, and returns the sum of the list."
            );
            let dsl = format!(
                "fn {fname} x\n\
                 \x20\x20lanes = list.fill {count} {init_v}\n\
                 \x20\x20for i in 0..{count}\n\
                 \x20\x20\x20\x20lanes[i] = ushr x (i * 8) band {mask_str}\n\
                 \x20\x20lanes | sum\n"
            );
            let driver = format!("out ({fname} {hex_val})\n");
            Sample {
                category: "bytes_buffers_endian",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![expected_sum.to_string()],
            }
        }
    }
}

fn gen_module_consts(rng: &mut Rng) -> FullSample {
    match rng.range(0, 3) {
        0 => {
            let mod_name = *rng.pick(&["codec_tbl", "lut_mod", "wire_cfg", "proto_lut", "bin_tbl"]);
            let fname = *rng.pick(&["lookup_xor", "map_byte", "table_val", "decode_idx"]);
            let magic = rng.range(0x10, 0xFE) as u8;
            let b0 = rng.range(0x01, 0xEF) as u8;
            let b1 = rng.range(0x01, 0xEF) as u8;
            let b2 = rng.range(0x01, 0xEF) as u8;
            let b3 = rng.range(0x01, 0xEF) as u8;
            let hex_tbl = format!("{b0:02x}{b1:02x}{b2:02x}{b3:02x}");
            let idx = rng.range(0, 4);
            let tbl = [b0, b1, b2, b3];
            let expected = (tbl[idx] ^ magic) as i64;
            let bonus = rng.range(1, 50) as i64;
            let prompt = format!(
                "Create a 2-file `.plang` project using `# === file: <name>.plang ===` headers:\n\
                 1. `{mod_name}.plang`: declare `pub const MAGIC = 0x{magic:02X}`, a private once-initialized table `const LUT = bytes.hex_dec \"{hex_tbl}\"`, and `pub fn {fname} i` returning `LUT[i] bxor MAGIC`.\n\
                 2. `main.plang`: import `use {mod_name}`, declare `const OFFSET = {mod_name}.MAGIC + {bonus}`, and write `fn run i` returning `({mod_name}.{fname} i) + OFFSET`."
            );
            let dsl = format!(
                "# === file: {mod_name}.plang ===\n\
                 pub const MAGIC = 0x{magic:02X}\n\
                 const LUT = bytes.hex_dec \"{hex_tbl}\"\n\n\
                 pub fn {fname} i\n\
                 \x20\x20LUT[i] bxor MAGIC\n\n\
                 # === file: main.plang ===\n\
                 use {mod_name}\n\n\
                 const OFFSET = {mod_name}.MAGIC + {bonus}\n\n\
                 fn run i\n\
                 \x20\x20({mod_name}.{fname} i) + OFFSET\n"
            );
            let driver = format!("out (run {idx})\n");
            let total = expected + magic as i64 + bonus;
            FullSample {
                base: Sample {
                    category: "module_consts",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl,
                    test_driver: driver,
                    expected_stdout: vec![total.to_string()],
                },
                context_files: Vec::new(),
                entry_file: "main.plang",
                min_files: 2,
            }
        }
        1 => {
            let mod_name = *rng.pick(&["fmt_const", "hdr_spec", "tag_cfg", "sig_mod"]);
            let fname = *rng.pick(&["wrap_frame", "build_msg", "prefix_body", "encode_msg"]);
            let h0 = rng.range(0xA0, 0xFF) as u8;
            let h1 = rng.range(0x10, 0xEF) as u8;
            let hex_hdr = format!("{h0:02x}{h1:02x}");
            let tag = format!(
                "{}_{}",
                *rng.pick(&["ok", "evt", "log", "pkt", "sig"]),
                *rng.pick(&["alpha", "beta", "gamma", "delta", "omega"])
            );
            let num = rng.range(100, 999);
            let prompt = format!(
                "Create a 2-file `.plang` project:\n\
                 1. `{mod_name}.plang`: declare `pub const HEADER = bytes.hex_dec \"{hex_hdr}\"`, private `const NUM_RX = re.compile \"\\\\d+\"`, and `pub fn {fname} text` that finds the first number via `re.find NUM_RX text`, creates a `bytes.new 0` buffer, extends it with `HEADER` and the matched text, and returns the buffer.\n\
                 2. `main.plang`: import `use {mod_name}` and write `fn inspect text` that calls `{mod_name}.{fname} text` and returns `\"${{len {mod_name}.HEADER}}:${{bytes.hex_enc res}}\"`."
            );
            let dsl = format!(
                "# === file: {mod_name}.plang ===\n\
                 pub const HEADER = bytes.hex_dec \"{hex_hdr}\"\n\
                 const NUM_RX = re.compile \"\\\\d+\"\n\n\
                 pub fn {fname} text\n\
                 \x20\x20m = re.find NUM_RX text\n\
                 \x20\x20buf = bytes.new 0\n\
                 \x20\x20bytes.extend buf HEADER\n\
                 \x20\x20if m != none\n\
                 \x20\x20\x20\x20bytes.extend buf m.text\n\
                 \x20\x20buf\n\n\
                 # === file: main.plang ===\n\
                 use {mod_name}\n\n\
                 fn inspect text\n\
                 \x20\x20res = {mod_name}.{fname} text\n\
                 \x20\x20\"${{len {mod_name}.HEADER}}:${{bytes.hex_enc res}}\"\n"
            );
            let num_hex: String = num
                .to_string()
                .bytes()
                .map(|b| format!("{b:02x}"))
                .collect();
            let driver = format!("out (inspect \"{tag}={num}\")\n");
            FullSample {
                base: Sample {
                    category: "module_consts",
                    difficulty: "hard",
                    task_type: "multi_file",
                    prompt,
                    dsl,
                    test_driver: driver,
                    expected_stdout: vec![format!("2:{hex_hdr}{num_hex}")],
                },
                context_files: Vec::new(),
                entry_file: "main.plang",
                min_files: 2,
            }
        }
        _ => {
            let build_fn = *rng.pick(&["make_weights", "build_scales", "init_lut", "create_table"]);
            let query_fn = *rng.pick(&["weighted_sum", "score_items", "apply_lut", "eval_table"]);
            let n = rng.range(4, 9);
            let base = rng.range(2, 15) as i64;
            let step = rng.range(1, 7) as i64;
            let mult = rng.range(2, 6) as i64;
            let prompt = format!(
                "Write a `.plang` file with a helper `fn {build_fn}` returning a `{n}`-element list initialized with `list.fill {n} 0` where `t[i] = {base} + i * {step}`, a once-initialized module constant `const WEIGHTS = {build_fn}()`, `const SCALE = {mult}`, and `fn {query_fn} xs` returning the sum of `xs[i] * WEIGHTS[i] * SCALE` for `i` in `0..len xs`."
            );
            let dsl = format!(
                "fn {build_fn}\n\
                 \x20\x20t = list.fill {n} 0\n\
                 \x20\x20for i in 0..{n}\n\
                 \x20\x20\x20\x20t[i] = {base} + i * {step}\n\
                 \x20\x20t\n\n\
                 const WEIGHTS = {build_fn}()\n\
                 const SCALE = {mult}\n\n\
                 fn {query_fn} xs\n\
                 \x20\x20acc = 0\n\
                 \x20\x20for i in 0..len xs\n\
                 \x20\x20\x20\x20acc += xs[i] * WEIGHTS[i] * SCALE\n\
                 \x20\x20acc\n"
            );
            let xs: Vec<i64> = (0..n).map(|_| rng.irange(1, 10)).collect();
            let xs_lit: Vec<String> = xs.iter().map(|v| v.to_string()).collect();
            let expected: i64 = xs
                .iter()
                .enumerate()
                .map(|(i, &x)| x * (base + (i as i64) * step) * mult)
                .sum();
            let driver = format!("out ({query_fn} [{}])\n", xs_lit.join(" "));
            Sample {
                category: "module_consts",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![expected.to_string()],
            }
            .into()
        }
    }
}

fn gen_zlib_checksums_multipart(rng: &mut Rng) -> Sample {
    match rng.range(0, 3) {
        0 => {
            // Variant 0: zlib/deflate/gzip round-trip compression ratio & verification
            let fname = *rng.pick(&[
                "compress_check",
                "zlib_roundtrip",
                "pack_verify",
                "codec_probe",
                "deflate_audit",
                "verify_codecs",
                "gzip_zlib_test",
                "measure_compress",
            ]);
            let p_text = *rng.pick(&["text", "raw", "data", "src"]);
            let z_level = rng.range(1, 10);
            let g_level = rng.range(1, 10);
            let d_level = rng.range(1, 10);
            let reps = rng.range(16, 48);
            let word = *rng.pick(&[
                "alpha", "beacon", "cipher", "delta", "epoch", "frame", "glyph", "helix",
                "index", "kernel", "ledger", "matrix", "nexus", "orbit", "pixel", "quanta",
            ]);
            let sep = *rng.pick(&["-", ":", "_", "/"]);
            let suffix = rng.range(10, 99);
            let text = format!("{word}{sep}{suffix} ").repeat(reps);
            let z_len =
                prefix_compiler::codec_native::zlib_compress(text.as_bytes(), z_level as u8).len();
            let g_len =
                prefix_compiler::codec_native::gzip_compress(text.as_bytes(), g_level as u8).len();
            let prompt = format!(
                "Write a `.plang` function `fn {fname} {p_text}` that compresses `{p_text}` with `zlib.compress {p_text} {z_level}`, `zlib.gzip {p_text} {g_level}`, and `zlib.deflate {p_text} {d_level}`, verifies all three round-trip back to `{p_text}` via `zlib.decompress`, `zlib.gunzip`, and `zlib.inflate` + `bytes.to_str`, and returns `{{ok: bool, shrunk: len z < len {p_text} and len g < len {p_text}, zlen: len z, glen: len g}}`."
            );
            let dsl = format!(
                "fn {fname} {p_text}\n\
                 \x20\x20z = zlib.compress {p_text} {z_level}\n\
                 \x20\x20g = zlib.gzip {p_text} {g_level}\n\
                 \x20\x20d = zlib.deflate {p_text} {d_level}\n\
                 \x20\x20ok = bytes.to_str (zlib.decompress z) == {p_text} and bytes.to_str (zlib.gunzip g) == {p_text} and bytes.to_str (zlib.inflate d) == {p_text}\n\
                 \x20\x20shrunk = len z < len {p_text} and len g < len {p_text}\n\
                 \x20\x20{{ok shrunk zlen: len z glen: len g}}\n"
            );
            let shrunk = z_len < text.len() && g_len < text.len();
            let driver = format!(
                "r = {fname} \"{}\"\nout \"${{r.ok}}|${{r.shrunk}}|${{r.zlen}}|${{r.glen}}\"\n",
                text
            );
            Sample {
                category: "zlib_checksums_multipart",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("true|{shrunk}|{z_len}|{g_len}")],
            }
        }
        1 => {
            // Variant 1: Magic + CRC-32 + Adler-32 checksum packet with binary framing
            let fname = *rng.pick(&[
                "frame_checksums",
                "packet_digest",
                "verify_sums",
                "crc_adler_pack",
                "chunk_integrity",
                "checksum_frame",
                "digest_header",
                "pack_checksums",
            ]);
            let p_payload = *rng.pick(&["payload", "data", "raw", "chunk"]);
            let magic = rng.range(0x1000, 0xFFFE) as u16;
            let big_endian = rng.range(0, 2) == 0;
            let (push16, push32, read16, read32, endian_desc) = if big_endian {
                (
                    "bytes.push_u16_be",
                    "bytes.push_u32_be",
                    "bytes.u16_be",
                    "bytes.u32_be",
                    "big-endian",
                )
            } else {
                (
                    "bytes.push_u16_le",
                    "bytes.push_u32_le",
                    "bytes.u16_le",
                    "bytes.u32_le",
                    "little-endian",
                )
            };
            let tag = *rng.pick(&["IHDR", "IDAT", "DATA", "BLOB", "SYNC", "META", "AUTH", "BODY"]);
            let payload_word = *rng.pick(&[
                "telemetry", "snapshot", "payload", "manifest", "journal", "archive", "vector",
                "stream", "segment", "catalog", "fixture", "summary",
            ]);
            let num = rng.range(100, 9999);
            let reps = rng.range(3, 12);
            let payload = format!("{tag}:{payload_word}:{num};").repeat(reps);
            let crc = prefix_compiler::codec_native::crc32(payload.as_bytes()) as i64;
            let adler = prefix_compiler::codec_native::adler32(payload.as_bytes()) as i64;
            let prompt = format!(
                "Write a `.plang` function `fn {fname} {p_payload}` that computes `crc = crypto.crc32 {p_payload}` and `adler = crypto.adler32 {p_payload}`, packs a 10-byte {endian_desc} header (`0x{magic:04X}`, `crc`, `adler`) into `buf = bytes.new 0` using `{push16}` and `{push32}`, and returns `{{crc, adler, round_ok: {read16} buf 0 == 0x{magic:04X} and {read32} buf 2 == crc and {read32} buf 6 == adler}}`."
            );
            let dsl = format!(
                "fn {fname} {p_payload}\n\
                 \x20\x20crc = crypto.crc32 {p_payload}\n\
                 \x20\x20adler = crypto.adler32 {p_payload}\n\
                 \x20\x20buf = bytes.new 0\n\
                 \x20\x20{push16} buf 0x{magic:04X}\n\
                 \x20\x20{push32} buf crc\n\
                 \x20\x20{push32} buf adler\n\
                 \x20\x20round_ok = {read16} buf 0 == 0x{magic:04X} and {read32} buf 2 == crc and {read32} buf 6 == adler\n\
                 \x20\x20{{crc adler round_ok}}\n"
            );
            let driver = format!(
                "r = {fname} \"{payload}\"\nout \"${{r.crc}}|${{r.adler}}|${{r.round_ok}}\"\n"
            );
            Sample {
                category: "zlib_checksums_multipart",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{crc}|{adler}|true")],
            }
        }
        _ => {
            // Variant 2: http.parse_multipart form + binary upload parser with CRC-32 check
            let fname = *rng.pick(&[
                "extract_upload",
                "parse_form_upload",
                "inspect_multipart",
                "read_upload_part",
                "decode_form_data",
                "unpack_upload",
                "parse_upload_body",
                "audit_multipart",
            ]);
            let p_ct = *rng.pick(&["ct", "ctype", "content_type"]);
            let p_body = *rng.pick(&["body", "raw", "payload"]);
            let field_key = *rng.pick(&[
                "title", "label", "tag", "author", "category", "name", "slug", "owner",
            ]);
            let file_key = *rng.pick(&[
                "file", "image", "asset", "blob", "doc", "upload", "media", "data",
            ]);
            let field_val = format!(
                "{}_{}",
                rng.pick(&["thumb", "avatar", "banner", "clip", "draft", "report"]),
                rng.range(10, 999)
            );
            let file_name = format!(
                "{}_{}.bin",
                rng.pick(&["img", "raw", "data", "scan", "shot"]),
                rng.range(1, 99)
            );
            let file_body = format!(
                "BIN_{}_{}",
                rng.pick(&["CAFE", "BEEF", "DATA", "FEED", "ABCD", "9876"]),
                rng.range(100, 9999)
            );
            let bnd = format!("PlangBnd{}", rng.range(1000, 9999));
            let fcrc = prefix_compiler::codec_native::crc32(file_body.as_bytes()) as i64;
            let prompt = format!(
                "Write a `.plang` function `fn {fname} {p_ct} {p_body}` that parses a `multipart/form-data` payload with `http.parse_multipart {p_ct} {p_body}` and returns `{{field: mp.fields[\"{field_key}\"], fname: f.filename, fsize: len f.bytes, fcrc: crypto.crc32 f.bytes, count: len mp.parts}}` where `f = mp.files[\"{file_key}\"]`."
            );
            let dsl = format!(
                "fn {fname} {p_ct} {p_body}\n\
                 \x20\x20mp = http.parse_multipart {p_ct} {p_body}\n\
                 \x20\x20f = mp.files[\"{file_key}\"]\n\
                 \x20\x20field = mp.fields[\"{field_key}\"]\n\
                 \x20\x20fname = f.filename\n\
                 \x20\x20fsize = len f.bytes\n\
                 \x20\x20fcrc = crypto.crc32 f.bytes\n\
                 \x20\x20count = len mp.parts\n\
                 \x20\x20{{field fname fsize fcrc count}}\n"
            );
            let driver = format!(
                "ct = \"multipart/form-data; boundary={bnd}\"\n\
                 body = \"--{bnd}\\r\\nContent-Disposition: form-data; name=\\\"{field_key}\\\"\\r\\n\\r\\n{field_val}\\r\\n--{bnd}\\r\\nContent-Disposition: form-data; name=\\\"{file_key}\\\"; filename=\\\"{file_name}\\\"\\r\\nContent-Type: application/octet-stream\\r\\n\\r\\n{file_body}\\r\\n--{bnd}--\\r\\n\"\n\
                 r = {fname} ct body\n\
                 out \"${{r.field}}|${{r.fname}}|${{r.fsize}}|${{r.fcrc}}|${{r.count}}\"\n"
            );
            Sample {
                category: "zlib_checksums_multipart",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!(
                    "{field_val}|{file_name}|{}|{fcrc}|2",
                    file_body.len()
                )],
            }
        }
    }
}

fn gen_http_server_query_lifecycle(rng: &mut Rng) -> Sample {
    match rng.range(0, 3) {
        0 => {
            // Variant 0: url.parse_query with defaults, numeric parsing, and flag check
            let fname = *rng.pick(&[
                "read_query_opts",
                "parse_search_qs",
                "decode_filters",
                "extract_query",
                "normalize_qs",
            ]);
            let k_name = *rng.pick(&["q", "term", "name", "user", "topic"]);
            let k_lim = *rng.pick(&["limit", "size", "page", "count", "max"]);
            let k_flag = *rng.pick(&["exact", "raw", "strict", "verbose", "draft"]);
            let def_lim = rng.range(5, 50) as i64;
            let w1 = *rng.pick(&["rust", "plang", "http", "zlib", "jpeg", "async", "codec"]);
            let w2 = *rng.pick(&["guide", "bench", "spec", "tools", "api", "core"]);
            let lim_val = rng.range(10, 200) as i64;
            let has_flag = rng.range(0, 2) == 0;
            let qs = if has_flag {
                format!("?{k_name}={w1}+{w2}&{k_lim}={lim_val}&{k_flag}")
            } else {
                format!("?{k_name}={w1}+{w2}&{k_lim}={lim_val}")
            };
            let prompt = format!(
                "Write a `.plang` function `fn {fname} qs` using `url.parse_query qs` that returns `{{term: q[\"{k_name}\"] ?? \"\", limit: int(q[\"{k_lim}\"] ?? \"\") ?? {def_lim}, flag: \"{k_flag}\" in q}}`."
            );
            let dsl = format!(
                "fn {fname} qs\n\
                 \x20\x20q = url.parse_query qs\n\
                 \x20\x20term = q[\"{k_name}\"] ?? \"\"\n\
                 \x20\x20limit = int(q[\"{k_lim}\"] ?? \"\") ?? {def_lim}\n\
                 \x20\x20flag = \"{k_flag}\" in q\n\
                 \x20\x20{{term limit flag}}\n"
            );
            let driver = format!(
                "r = {fname} \"{qs}\"\nout \"${{r.term}}|${{r.limit}}|${{r.flag}}\"\n"
            );
            Sample {
                category: "http_server_query_lifecycle",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{w1} {w2}|{lim_val}|{has_flag}")],
            }
        }
        1 => {
            // Variant 1: Live http.start("127.0.0.1", 0) + req.query_params + atom counter + srv.close()
            let fname = *rng.pick(&[
                "run_echo_probe",
                "serve_query_once",
                "test_ephemeral_api",
                "live_query_check",
                "ping_local_server",
            ]);
            let route = *rng.pick(&["/greet", "/lookup", "/search", "/echo", "/info"]);
            let qkey = *rng.pick(&["who", "item", "tag", "key", "code"]);
            let prefix = *rng.pick(&["ok", "hi", "res", "got", "val"]);
            let v1 = format!(
                "{}+{}",
                rng.pick(&["Alice", "Bob", "Cara", "Dan", "Eva", "Finn"]),
                rng.range(1, 99)
            );
            let v1_dec = v1.replace('+', " ");
            let v2 = format!(
                "{}%2F{}",
                rng.pick(&["west", "east", "core", "edge", "prod"]),
                rng.range(10, 99)
            );
            let v2_dec = v2.replace("%2F", "/");
            let prompt = format!(
                "Write a `.plang` function `fn {fname} prefix` that creates `hits = atom.new 0`, registers a GET route `\"{route}\"` via `http.get` returning `http.send 200 \"${{prefix}}:${{req.query_params[\"{qkey}\"]}}:${{n}}\"` where `n = atom.swap hits fn c -> c + 1`, starts a non-blocking server on an ephemeral port via `srv = http.start \"127.0.0.1\" 0`, fetches `\"${{srv.url}}{route}?{qkey}={v1}\"` and `\"${{srv.url}}{route}?{qkey}={v2}\"`, shuts down the server via `srv.close()`, and returns `\"${{r1.json}}|${{r2.json}}|${{atom.get hits}}\"`."
            );
            let dsl = format!(
                "fn {fname} prefix\n\
                 \x20\x20hits = atom.new 0\n\
                 \x20\x20h = fn req ->\n\
                 \x20\x20\x20\x20n = atom.swap hits fn c -> c + 1\n\
                 \x20\x20\x20\x20http.send 200 \"${{prefix}}:${{req.query_params[\"{qkey}\"]}}:$n\"\n\
                 \x20\x20http.get \"{route}\" h\n\
                 \x20\x20srv = http.start \"127.0.0.1\" 0\n\
                 \x20\x20r1 = http.fetch \"${{srv.url}}{route}?{qkey}={v1}\"\n\
                 \x20\x20r2 = http.fetch \"${{srv.url}}{route}?{qkey}={v2}\"\n\
                 \x20\x20srv.close()\n\
                 \x20\x20\"${{r1.json}}|${{r2.json}}|${{atom.get hits}}\"\n"
            );
            let driver = format!("out ({fname} \"{prefix}\")\n");
            Sample {
                category: "http_server_query_lifecycle",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{prefix}:{v1_dec}:1|{prefix}:{v2_dec}:2|2")],
            }
        }
        _ => {
            // Variant 2: Live http.start("127.0.0.1", 0) + POST req.multipart + http.close srv
            let fname = *rng.pick(&[
                "upload_roundtrip",
                "serve_multipart_once",
                "test_upload_route",
                "multipart_server_probe",
                "live_form_upload",
            ]);
            let route = *rng.pick(&["/upload", "/ingest", "/submit", "/media"]);
            let fkey = *rng.pick(&["label", "name", "note", "kind"]);
            let filek = *rng.pick(&["file", "blob", "data", "img"]);
            let fval = format!(
                "{}_{}",
                rng.pick(&["cover", "thumb", "badge", "icon", "tile"]),
                rng.range(10, 999)
            );
            let file_name = format!(
                "{}_{}.dat",
                rng.pick(&["pic", "buf", "chunk", "part"]),
                rng.range(1, 99)
            );
            let file_payload = format!(
                "BYTES_{}_{}",
                rng.pick(&["ALPHA", "OMEGA", "ZLIB", "JPEG", "PNG"]),
                rng.range(100, 999)
            );
            let bnd = format!("SrvBnd{}", rng.range(1000, 9999));
            let prompt = format!(
                "Write a `.plang` function `fn {fname} bnd` that registers a POST route `\"{route}\"` reading `mp = req.multipart` and returning `http.send 200 \"${{mp.fields[\"{fkey}\"]}}|${{mp.files[\"{filek}\"].filename}}|${{len mp.files[\"{filek}\"].bytes}}\"`, starts a non-blocking server via `srv = http.start \"127.0.0.1\" 0`, posts a `multipart/form-data` body with field `{fkey}=\"{fval}\"` and file `{filek}` (`filename=\"{file_name}\"`, body `\"{file_payload}\"`), closes the server with `http.close srv`, and returns `r.json`."
            );
            let dsl = format!(
                "fn {fname} bnd\n\
                 \x20\x20h = fn req ->\n\
                 \x20\x20\x20\x20mp = req.multipart\n\
                 \x20\x20\x20\x20f = mp.files[\"{filek}\"]\n\
                 \x20\x20\x20\x20http.send 200 \"${{mp.fields[\"{fkey}\"]}}|${{f.filename}}|${{len f.bytes}}\"\n\
                 \x20\x20http.post \"{route}\" h\n\
                 \x20\x20srv = http.start \"127.0.0.1\" 0\n\
                 \x20\x20body = \"--$bnd\\r\\nContent-Disposition: form-data; name=\\\"{fkey}\\\"\\r\\n\\r\\n{fval}\\r\\n--$bnd\\r\\nContent-Disposition: form-data; name=\\\"{filek}\\\"; filename=\\\"{file_name}\\\"\\r\\nContent-Type: application/octet-stream\\r\\n\\r\\n{file_payload}\\r\\n--$bnd--\\r\\n\"\n\
                 \x20\x20r = http.fetch \"${{srv.url}}{route}\" {{method: \"POST\" headers: dict{{\"content-type\": \"multipart/form-data; boundary=$bnd\"}} body}}\n\
                 \x20\x20http.close srv\n\
                 \x20\x20r.json\n"
            );
            let driver = format!("out ({fname} \"{bnd}\")\n");
            Sample {
                category: "http_server_query_lifecycle",
                difficulty: "hard",
                task_type: "generate",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{fval}|{file_name}|{}", file_payload.len())],
            }
        }
    }
}

// ---------------------------------------------------------------------------
// JSONL Serialization & Main Driver
// ---------------------------------------------------------------------------

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_chat_jsonl(w: &mut BufWriter<File>, prompt: &str, dsl: &str) -> std::io::Result<()> {
    writeln!(
        w,
        "{{\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}},{{\"role\":\"assistant\",\"content\":{}}}]}}",
        json_escape(SYSTEM_PROMPT),
        json_escape(prompt),
        json_escape(dsl.trim_end()),
    )
}

fn write_ir_jsonl(
    w: &mut BufWriter<File>,
    sample: &FullSample,
    flat_ir: &str,
    vocab_ids: &[u16],
) -> std::io::Result<()> {
    let ids_str: Vec<String> = vocab_ids.iter().map(ToString::to_string).collect();
    let exp_str: Vec<String> = sample
        .base
        .expected_stdout
        .iter()
        .map(|s| json_escape(s))
        .collect();
    let ctx_pairs: Vec<String> = sample
        .context_files
        .iter()
        .map(|(k, v)| format!("{}:{}", json_escape(k), json_escape(v)))
        .collect();
    writeln!(
        w,
        "{{\"category\":{},\"difficulty\":{},\"task_type\":{},\"entry_file\":{},\"min_files\":{},\"context_files\":{{{}}},\"prompt\":{},\"dsl\":{},\"flat_ir\":{},\"vocab_ids\":[{}],\"ir_tokens\":{},\"test_driver\":{},\"expected_stdout\":[{}]}}",
        json_escape(sample.base.category),
        json_escape(sample.base.difficulty),
        json_escape(sample.base.task_type),
        json_escape(sample.entry_file),
        sample.min_files,
        ctx_pairs.join(","),
        json_escape(&sample.base.prompt),
        json_escape(sample.base.dsl.trim_end()),
        json_escape(flat_ir),
        ids_str.join(","),
        vocab_ids.len(),
        json_escape(&sample.base.test_driver),
        exp_str.join(","),
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = "training/data".to_string();
    let mut count: usize = 8600;
    let mut seed: u64 = 42;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = args[i + 1].clone();
                i += 2;
            }
            "--count" if i + 1 < args.len() => {
                count = args[i + 1].parse().expect("valid --count");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().expect("valid --seed");
                i += 2;
            }
            _ => i += 1,
        }
    }

    // Bind loopback HTTP mock server first, set MOCK_URL while strictly single-threaded, then spawn worker thread
    let (mock_listener, mock_url) = MockHttpServer::bind();
    // SAFETY: No background threads have been spawned yet in this process.
    unsafe {
        env::set_var("MOCK_URL", &mock_url);
    }
    let _mock = MockHttpServer::spawn(mock_listener);

    fs::create_dir_all(&out_dir).expect("create output directory");
    let out_path = Path::new(&out_dir);

    // Scratch workspace for compiling & linking multi-file samples via `compile_file`
    let mf_ws = env::temp_dir().join(format!("prefix_gen_mf_{}", std::process::id()));
    let _ = fs::remove_dir_all(&mf_ws);
    fs::create_dir_all(&mf_ws).expect("create multi-file scratch dir");

    let mut f_train = BufWriter::new(File::create(out_path.join("train.jsonl")).unwrap());
    let mut f_valid = BufWriter::new(File::create(out_path.join("valid.jsonl")).unwrap());
    let mut f_test = BufWriter::new(File::create(out_path.join("test.jsonl")).unwrap());
    let mut f_eval = BufWriter::new(File::create(out_path.join("eval_suite.jsonl")).unwrap());
    let mut f_eval_hard = BufWriter::new(File::create(out_path.join("eval_hard.jsonl")).unwrap());
    let mut f_ir_train = BufWriter::new(File::create(out_path.join("ir_train.jsonl")).unwrap());
    let mut f_ir_valid = BufWriter::new(File::create(out_path.join("ir_valid.jsonl")).unwrap());

    let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut train_n = 0usize;
    let mut valid_n = 0usize;
    let mut test_n = 0usize;
    let mut hard_eval_n = 0usize;
    let mut total_ir_tokens = 0usize;
    let mut diff_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut type_counts: BTreeMap<&'static str, usize> = BTreeMap::new();

    // Strict global deduplication across ALL splits (zero intra-split duplicates, zero leakage)
    let mut seen_all: HashSet<String> = HashSet::with_capacity(count);
    let mut dedup_retries = 0usize;

    for idx in 0..count {
        let bucket = (idx / NUM_FAMILIES) % 10;

        let mut sample = gen_sample(&mut rng, idx);
        let mut unique = false;
        for _ in 0..256 {
            let sig = format!("{}\x1f{}", sample.base.prompt, sample.base.dsl);
            if seen_all.insert(sig) {
                unique = true;
                break;
            }
            dedup_retries += 1;
            sample = gen_sample(&mut rng, idx);
        }
        assert!(
            unique,
            "family {} exhausted unique combinations at idx={idx}; expand its combinatorial space",
            sample.base.category
        );

        let is_multi_file = !sample.context_files.is_empty()
            || sample.min_files > 1
            || sample.base.dsl.contains("# === file:");

        // 1. Compile & grammar-verify the standalone solution (single-file or multi-file linked)
        let (sol_mod, run_mod) = if is_multi_file {
            // Clear scratch dir between samples
            for entry in fs::read_dir(&mf_ws).unwrap() {
                let p = entry.unwrap().path();
                let _ = fs::remove_file(p);
            }
            for (name, body) in &sample.context_files {
                fs::write(mf_ws.join(name), body).unwrap();
            }
            let unpacked = parse_multi_file_blocks(&sample.base.dsl, sample.entry_file);
            assert!(
                unpacked.len() >= sample.min_files,
                "multi-file sample {} expected >= {} files, got {}",
                sample.base.category,
                sample.min_files,
                unpacked.len()
            );
            for (name, body) in &unpacked {
                fs::write(mf_ws.join(name), body).unwrap();
            }
            let entry_path = mf_ws.join(sample.entry_file);
            let sol_mod = compile_file(&entry_path).unwrap_or_else(|e| {
                panic!(
                    "generator produced invalid multi-file project ({}): {e}\n{}",
                    sample.base.category, sample.base.dsl
                )
            });
            verify_module(&sol_mod).unwrap_or_else(|e| {
                panic!(
                    "multi-file sample failed grammar verify ({}): {e}",
                    sample.base.category
                )
            });

            // Append test_driver to entry file and compile+link again for VM execution
            let entry_orig = fs::read_to_string(&entry_path).unwrap();
            let combined_entry = format!("{entry_orig}\n{}", sample.base.test_driver);
            fs::write(&entry_path, &combined_entry).unwrap();
            let run_mod = compile_file(&entry_path).unwrap_or_else(|e| {
                panic!(
                    "multi-file combined test failed compile ({}): {e}\n{combined_entry}",
                    sample.base.category
                )
            });
            (sol_mod, run_mod)
        } else {
            let sol_mod = compile(&sample.base.dsl).unwrap_or_else(|e| {
                panic!(
                    "generator produced invalid DSL ({}): {e}\n{}",
                    sample.base.category, sample.base.dsl
                )
            });
            verify_module(&sol_mod).unwrap_or_else(|e| {
                panic!(
                    "generator failed grammar verify ({}): {e}",
                    sample.base.category
                )
            });
            let combined = format!("{}\n{}", sample.base.dsl, sample.base.test_driver);
            let run_mod = compile(&combined).unwrap_or_else(|e| {
                panic!(
                    "combined test failed compile ({}): {e}\n{combined}",
                    sample.base.category
                )
            });
            (sol_mod, run_mod)
        };

        let vocab_ids: Vec<u16> = sol_mod
            .tokens
            .iter()
            .map(|&t| VocabId::from_token(t).expect("within v0.1 vocab").0)
            .collect();
        let flat_ir = sol_mod.format_flat();
        total_ir_tokens += vocab_ids.len();
        *diff_counts.entry(sample.base.difficulty).or_insert(0) += 1;
        *type_counts.entry(sample.base.task_type).or_insert(0) += 1;

        // 2. Verify & execute combined module in VM
        verify_module(&run_mod).expect("verify combined");
        let mut vm = Vm::new(run_mod).expect("init vm");
        vm.run_main().unwrap_or_else(|e| {
            panic!(
                "VM execution failed ({}): {e}\n{}",
                sample.base.category, sample.base.dsl
            )
        });
        assert_eq!(
            vm.stdout, sample.base.expected_stdout,
            "VM output mismatch in {}:\n{}",
            sample.base.category, sample.base.dsl
        );

        // 3. Deterministic 80 / 10 / 10 split stratified evenly across all NUM_FAMILIES
        match bucket {
            8 => {
                write_chat_jsonl(&mut f_valid, &sample.base.prompt, &sample.base.dsl).unwrap();
                write_ir_jsonl(&mut f_ir_valid, &sample, &flat_ir, &vocab_ids).unwrap();
                valid_n += 1;
            }
            9 => {
                write_chat_jsonl(&mut f_test, &sample.base.prompt, &sample.base.dsl).unwrap();
                write_ir_jsonl(&mut f_eval, &sample, &flat_ir, &vocab_ids).unwrap();
                if sample.base.difficulty == "hard" {
                    write_ir_jsonl(&mut f_eval_hard, &sample, &flat_ir, &vocab_ids).unwrap();
                    hard_eval_n += 1;
                }
                test_n += 1;
            }
            _ => {
                write_chat_jsonl(&mut f_train, &sample.base.prompt, &sample.base.dsl).unwrap();
                write_ir_jsonl(&mut f_ir_train, &sample, &flat_ir, &vocab_ids).unwrap();
                train_n += 1;
            }
        }
    }

    let _ = fs::remove_dir_all(&mf_ws);
    assert_eq!(seen_all.len(), count);
    println!(
        "Generated {count} 100%-verified, 100%-unique examples into `{out_dir}` across {NUM_FAMILIES} families (avg {:.1} IR tokens/example):",
        total_ir_tokens as f64 / count as f64
    );
    println!("  • train.jsonl / ir_train.jsonl: {train_n}");
    println!("  • valid.jsonl / ir_valid.jsonl: {valid_n}");
    println!("  • test.jsonl  / eval_suite.jsonl: {test_n}");
    println!("  • eval_hard.jsonl (hard holdout): {hard_eval_n}");
    println!(
        "  • Difficulty mix: easy={}, medium={}, hard={}",
        diff_counts.get("easy").copied().unwrap_or(0),
        diff_counts.get("medium").copied().unwrap_or(0),
        diff_counts.get("hard").copied().unwrap_or(0),
    );
    println!(
        "  • Task formats:   generate={}, bugfix={}, refactor={}, multi_fn={}, multi_file={}",
        type_counts.get("generate").copied().unwrap_or(0),
        type_counts.get("bugfix").copied().unwrap_or(0),
        type_counts.get("refactor").copied().unwrap_or(0),
        type_counts.get("multi_fn").copied().unwrap_or(0),
        type_counts.get("multi_file").copied().unwrap_or(0),
    );
    println!(
        "  • Split hygiene:  {}/{count} globally unique, 0 cross-split collisions ({dedup_retries} dedup redraws)",
        seen_all.len()
    );
}
