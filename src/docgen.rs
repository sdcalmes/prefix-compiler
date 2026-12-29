//! Self-generating compact stdlib docs (`doc --cheatsheet`, `doc <query>`) and
//! multi-file project interface outlines (`outline <dir|file>`).
//!
//! All intrinsic metadata is verified against `STD_INTRINSICS`, `EXT_STD_INTRINSICS`,
//! and `BUILTIN_TYPES` so generated docs and static arity checks never drift from the compiler.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::{HttpMethod, Program, RouteDecl, Stmt, StmtKind, TopItem};
use crate::intrinsics::{BUILTIN_TYPES, EXT_STD_INTRINSICS, STD_INTRINSICS};
use crate::json_util::{json_opt_str, json_str, json_str_array};
use crate::parser::parse;

/// Complete metadata for a standard library intrinsic (used for both docs and arity linting).
#[derive(Debug, Clone, Copy)]
pub struct IntrinsicDoc {
    /// Fixed slot ID (`Some(0..=125)` for `STD_INTRINSICS`, `None` for `EXT_STD_INTRINSICS`).
    pub id: Option<u16>,
    /// Canonical `.plang` symbol name (e.g. `"fs.stat"`, `"map"`, `"bytes.new"`).
    pub name: &'static str,
    /// Logical namespace/category (e.g. `"fs"`, `"bytes"`, `"math"`, `"collections"`).
    pub category: &'static str,
    /// Minimum accepted argument count (including piped LHS).
    pub min_arity: u8,
    /// Maximum accepted argument count (`None` = variadic).
    pub max_arity: Option<u8>,
    /// Parameter signature (e.g. `"path: str"`).
    pub params: &'static str,
    /// Return type or record shape (e.g. `"{size: int, is_dir: bool, is_file: bool, modified_ms: int}"`).
    pub returns: &'static str,
    /// Concise 1-line description.
    pub summary: &'static str,
    /// Concise 1-line `.plang` usage example.
    pub example: &'static str,
}

impl IntrinsicDoc {
    pub fn arity_str(&self) -> String {
        match self.max_arity {
            Some(max) if max == self.min_arity => format!("{}", self.min_arity),
            Some(max) => format!("{}..{}", self.min_arity, max),
            None => format!("{}+", self.min_arity),
        }
    }
}

/// Authoritative documentation & arity table for all `#0..=#125` and extended intrinsics.
pub const INTRINSIC_DOCS: &[IntrinsicDoc] = &[
    // #0-#15: Conversions & Math
    IntrinsicDoc { id: Some(0), name: "int", category: "math", min_arity: 1, max_arity: Some(1), params: "x: any", returns: "int | none", summary: "Convert int, flt (truncates), bool, or numeric str to int; none if invalid str", example: "int \"42\"  # 42" },
    IntrinsicDoc { id: Some(1), name: "float", category: "math", min_arity: 1, max_arity: Some(1), params: "x: any", returns: "flt | none", summary: "Convert int, flt, bool, or numeric str to flt; none if invalid str", example: "float \"3.14\"  # 3.14" },
    IntrinsicDoc { id: Some(2), name: "str", category: "core", min_arity: 1, max_arity: Some(1), params: "x: any", returns: "str", summary: "Format any value as a UTF-8 string", example: "str 42  # \"42\"" },
    IntrinsicDoc { id: Some(3), name: "bool", category: "core", min_arity: 1, max_arity: Some(1), params: "x: any", returns: "bool", summary: "Convert value to bool truthiness", example: "bool []  # false" },
    IntrinsicDoc { id: Some(4), name: "type", category: "core", min_arity: 1, max_arity: Some(1), params: "x: any", returns: "type", summary: "Return runtime type ref (matchable against int/str/list/bytes/...)", example: "type \"hi\" == str  # true" },
    IntrinsicDoc { id: Some(5), name: "abs", category: "math", min_arity: 1, max_arity: Some(1), params: "x: int | flt", returns: "int | flt", summary: "Absolute value of int or flt", example: "abs (-7)  # 7" },
    IntrinsicDoc { id: Some(6), name: "min", category: "math", min_arity: 1, max_arity: None, params: "xs: list | (a, b, ...)", returns: "any | none", summary: "Minimum of a list or 2+ arguments (none on empty list)", example: "min [3 1 4]  # 1" },
    IntrinsicDoc { id: Some(7), name: "max", category: "math", min_arity: 1, max_arity: None, params: "xs: list | (a, b, ...)", returns: "any | none", summary: "Maximum of a list or 2+ arguments (none on empty list)", example: "max(2, 9)  # 9" },
    IntrinsicDoc { id: Some(8), name: "round", category: "math", min_arity: 1, max_arity: Some(1), params: "x: flt | int", returns: "int", summary: "Round float to nearest integer", example: "round 2.6  # 3" },
    IntrinsicDoc { id: Some(9), name: "floor", category: "math", min_arity: 1, max_arity: Some(1), params: "x: flt | int", returns: "int", summary: "Floor float toward negative infinity", example: "floor 2.9  # 2" },
    IntrinsicDoc { id: Some(10), name: "ceil", category: "math", min_arity: 1, max_arity: Some(1), params: "x: flt | int", returns: "int", summary: "Ceiling float toward positive infinity", example: "ceil 2.1  # 3" },
    IntrinsicDoc { id: Some(11), name: "sqrt", category: "math", min_arity: 1, max_arity: Some(1), params: "x: int | flt", returns: "flt", summary: "Square root as flt (fails on negative input)", example: "sqrt 9  # 3.0" },
    IntrinsicDoc { id: Some(12), name: "clamp", category: "math", min_arity: 3, max_arity: Some(3), params: "x: num, lo: num, hi: num", returns: "int | flt", summary: "Clamp numeric x into closed interval [lo, hi]", example: "clamp(15, 0, 10)  # 10" },
    IntrinsicDoc { id: Some(13), name: "sin", category: "math", min_arity: 1, max_arity: Some(1), params: "x: num", returns: "flt", summary: "Sine of radians x", example: "sin 0.0  # 0.0" },
    IntrinsicDoc { id: Some(14), name: "cos", category: "math", min_arity: 1, max_arity: Some(1), params: "x: num", returns: "flt", summary: "Cosine of radians x", example: "cos 0.0  # 1.0" },
    IntrinsicDoc { id: Some(15), name: "atan2", category: "math", min_arity: 2, max_arity: Some(2), params: "y: num, x: num", returns: "flt", summary: "Four-quadrant arctangent of (y, x) in radians", example: "atan2 1.0 1.0  # 0.7853..." },

    // #16-#31: Collections & Pipes
    IntrinsicDoc { id: Some(16), name: "keep", category: "collections", min_arity: 2, max_arity: Some(2), params: "xs: iter, pred: fn(x) -> bool", returns: "list", summary: "Filter elements where pred(x) is truthy", example: "[1 2 3 4] | keep it > 2  # [3, 4]" },
    IntrinsicDoc { id: Some(17), name: "map", category: "collections", min_arity: 2, max_arity: Some(2), params: "xs: iter, f: fn(x) -> any", returns: "list", summary: "Transform each element using f(x)", example: "[1 2 3] | map it * 2  # [2, 4, 6]" },
    IntrinsicDoc { id: Some(18), name: "find", category: "collections", min_arity: 2, max_arity: Some(2), params: "xs: iter, pred: fn(x) -> bool", returns: "any | none", summary: "Return first element matching pred, or none", example: "items | find it.id == 5" },
    IntrinsicDoc { id: Some(19), name: "fold", category: "collections", min_arity: 3, max_arity: Some(3), params: "xs: iter, init: any, f: fn(acc, x) -> any", returns: "any", summary: "Left fold over collection starting from init", example: "[1 2 3] | fold 0 fn a x -> a + x" },
    IntrinsicDoc { id: Some(20), name: "any", category: "collections", min_arity: 1, max_arity: Some(2), params: "xs: iter, [pred: fn(x) -> bool]", returns: "bool", summary: "True if any element matches pred (or is truthy); short-circuits", example: "xs | any it < 0" },
    IntrinsicDoc { id: Some(21), name: "all", category: "collections", min_arity: 1, max_arity: Some(2), params: "xs: iter, [pred: fn(x) -> bool]", returns: "bool", summary: "True if all elements match pred (or are truthy); short-circuits", example: "xs | all it > 0" },
    IntrinsicDoc { id: Some(22), name: "sort", category: "collections", min_arity: 1, max_arity: Some(2), params: "xs: iter, [key_fn: fn(x) -> ord]", returns: "list", summary: "Return new ascending sorted list (optional key selector)", example: "users | sort it.age" },
    IntrinsicDoc { id: Some(23), name: "group", category: "collections", min_arity: 2, max_arity: Some(2), params: "xs: iter, key_fn: fn(x) -> key", returns: "dict", summary: "Group elements into dict mapping key_fn(x) -> list", example: "rows | group it.kind" },
    IntrinsicDoc { id: Some(24), name: "sum", category: "collections", min_arity: 1, max_arity: Some(1), params: "xs: iter", returns: "int | flt", summary: "Sum numeric elements (0 on empty)", example: "[1 2 3] | sum  # 6" },
    IntrinsicDoc { id: Some(25), name: "uniq", category: "collections", min_arity: 1, max_arity: Some(1), params: "xs: iter", returns: "list", summary: "Deduplicate elements preserving first-seen order", example: "[1 2 1 3] | uniq  # [1, 2, 3]" },
    IntrinsicDoc { id: Some(26), name: "take", category: "collections", min_arity: 2, max_arity: Some(2), params: "xs: list | bytes | str, n: int", returns: "list | bytes | str", summary: "Take first n elements/bytes/chars", example: "xs | take 5" },
    IntrinsicDoc { id: Some(27), name: "drop", category: "collections", min_arity: 2, max_arity: Some(2), params: "xs: list | bytes | str, n: int", returns: "list | bytes | str", summary: "Drop first n elements/bytes/chars", example: "xs | drop 2" },
    IntrinsicDoc { id: Some(28), name: "concat", category: "collections", min_arity: 1, max_arity: None, params: "a: list | bytes, [b, ...]", returns: "list | bytes", summary: "Concatenate 2+ lists/bytes, or flatten one level for 1 arg", example: "concat [1 2] [3 4]  # [1, 2, 3, 4]" },
    IntrinsicDoc { id: Some(29), name: "rev", category: "collections", min_arity: 1, max_arity: Some(1), params: "xs: list | bytes | str", returns: "list | bytes | str", summary: "Return reversed list, bytes, or UTF-8 string", example: "\"abc\" | rev  # \"cba\"" },
    IntrinsicDoc { id: Some(30), name: "keys", category: "collections", min_arity: 1, max_arity: Some(1), params: "obj: dict | rec", returns: "list", summary: "Return list of keys of a dict or field names of a rec", example: "{a: 1 b: 2} | keys  # [\"a\", \"b\"]" },
    IntrinsicDoc { id: Some(31), name: "vals", category: "collections", min_arity: 1, max_arity: Some(1), params: "obj: dict | rec", returns: "list", summary: "Return list of values of a dict or rec", example: "{a: 1 b: 2} | vals  # [1, 2]" },

    // #32-#47: Strings & Raw TCP I/O
    IntrinsicDoc { id: Some(32), name: "split", category: "str", min_arity: 2, max_arity: Some(2), params: "s: str, sep: str", returns: "list<str>", summary: "Split string by sep (sep == \"\" splits on whitespace)", example: "\"a,b,c\" | split \",\"" },
    IntrinsicDoc { id: Some(33), name: "join", category: "str", min_arity: 2, max_arity: Some(2), params: "xs: list, sep: str", returns: "str", summary: "Join list elements (coerced to str) with sep", example: "[\"a\" \"b\"] | join \"-\"  # \"a-b\"" },
    IntrinsicDoc { id: Some(34), name: "trim", category: "str", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "str", summary: "Strip leading and trailing whitespace", example: "\" hi \" | trim  # \"hi\"" },
    IntrinsicDoc { id: Some(35), name: "lower", category: "str", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "str", summary: "Convert string to lowercase", example: "\"Hi\" | lower  # \"hi\"" },
    IntrinsicDoc { id: Some(36), name: "upper", category: "str", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "str", summary: "Convert string to uppercase", example: "\"hi\" | upper  # \"HI\"" },
    IntrinsicDoc { id: Some(37), name: "replace", category: "str", min_arity: 3, max_arity: Some(3), params: "s: str, from: str, to: str", returns: "str", summary: "Replace all occurrences of from with to", example: "\"a-b\" | replace \"-\" \"_\"" },
    IntrinsicDoc { id: Some(38), name: "starts", category: "str", min_arity: 2, max_arity: Some(2), params: "s: str, prefix: str", returns: "bool", summary: "True if string starts with prefix", example: "\"hello\" | starts \"he\"" },
    IntrinsicDoc { id: Some(39), name: "ends", category: "str", min_arity: 2, max_arity: Some(2), params: "s: str, suffix: str", returns: "bool", summary: "True if string ends with suffix", example: "\"a.plang\" | ends \".plang\"" },
    IntrinsicDoc { id: Some(40), name: "index", category: "str", min_arity: 2, max_arity: Some(2), params: "haystack: str | list | bytes, needle: any", returns: "int | none", summary: "0-based char/element/byte index of first match, or none", example: "\"hello\" | index \"ll\"  # 2" },
    IntrinsicDoc { id: Some(41), name: "repeat", category: "str", min_arity: 2, max_arity: Some(2), params: "s: str, n: int", returns: "str", summary: "Repeat string n times", example: "\"ab\" | repeat 3  # \"ababab\"" },
    IntrinsicDoc { id: Some(42), name: "chr", category: "str", min_arity: 1, max_arity: Some(1), params: "code: int", returns: "str", summary: "Convert Unicode scalar codepoint to 1-char UTF-8 string", example: "chr 65  # \"A\"" },
    IntrinsicDoc { id: Some(43), name: "ord", category: "str", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "int | none", summary: "Unicode codepoint of first char in s, or none if empty", example: "ord \"A\"  # 65" },
    IntrinsicDoc { id: Some(44), name: "str.lines", category: "str", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "list<str>", summary: "Split string into lines stripping \\r\\n and \\n", example: "text | str.lines" },
    IntrinsicDoc { id: Some(45), name: "net.read", category: "net", min_arity: 2, max_arity: Some(3), params: "sock: tcp_stream, max_bytes: int, [timeout_ms: int]", returns: "bytes", summary: "Read up to max_bytes from TCP stream (empty bytes on EOF; faults on timeout)", example: "chunk = net.read sock 4096 5000" },
    IntrinsicDoc { id: Some(46), name: "net.write", category: "net", min_arity: 2, max_arity: Some(2), params: "sock: tcp_stream, data: bytes | str", returns: "int", summary: "Write bytes or UTF-8 str to TCP stream; returns bytes written", example: "net.write sock \"PING\\r\\n\"" },
    IntrinsicDoc { id: Some(47), name: "net.close", category: "net", min_arity: 1, max_arity: Some(1), params: "handle: tcp_stream | tcp_listener", returns: "none", summary: "Close TCP stream or listener (idempotent; safe in defer)", example: "defer net.close sock" },

    // #48-#63: http, url, net
    IntrinsicDoc { id: Some(48), name: "http.app", category: "http", min_arity: 0, max_arity: Some(0), params: "", returns: "rec", summary: "Return active HTTP router handle", example: "app = http.app()" },
    IntrinsicDoc { id: Some(49), name: "http.get", category: "http", min_arity: 2, max_arity: Some(4), params: "path: str, [schema: type], handler: fn(req) -> res", returns: "none", summary: "Register GET route (usually written via `get \"/path\" req`)", example: "get \"/items/:id:int\" req" },
    IntrinsicDoc { id: Some(50), name: "http.post", category: "http", min_arity: 2, max_arity: Some(4), params: "path: str, [schema: type], handler: fn(req) -> res", returns: "none", summary: "Register POST route (usually written via `post \"/path\" {k: T} req`)", example: "post \"/items\" {name: str} req" },
    IntrinsicDoc { id: Some(51), name: "http.put", category: "http", min_arity: 2, max_arity: Some(4), params: "path: str, [schema: type], handler: fn(req) -> res", returns: "none", summary: "Register PUT route (usually written via `put \"/path\" {k: T} req`)", example: "put \"/items/:id:int\" {done: bool} req" },
    IntrinsicDoc { id: Some(52), name: "http.del", category: "http", min_arity: 2, max_arity: Some(4), params: "path: str, [schema: type], handler: fn(req) -> res", returns: "none", summary: "Register DELETE route (usually written via `del \"/path\" req`)", example: "del \"/items/:id:int\" req" },
    IntrinsicDoc { id: Some(53), name: "http.listen", category: "http", min_arity: 1, max_arity: Some(2), params: "[host: str], port: int", returns: "none", summary: "Start multi-threaded HTTP/1.1 keep-alive server (default host 127.0.0.1)", example: "http.listen 8080" },
    IntrinsicDoc { id: Some(54), name: "http.send", category: "http", min_arity: 2, max_arity: Some(3), params: "status: int, body: any, [headers: dict | rec]", returns: "{status: int, body: any, headers?: dict}", summary: "Construct HTTP response (auto-JSON for rec/list/dict; raw bytes as octet-stream)", example: "http.send 200 {ok: true}" },
    IntrinsicDoc { id: Some(55), name: "http.err", category: "http", min_arity: 2, max_arity: Some(2), params: "status: int, msg: str", returns: "{status: int, error: str}", summary: "Construct JSON error HTTP response", example: "http.err 404 \"not found\"" },
    IntrinsicDoc { id: Some(56), name: "http.fetch", category: "http", min_arity: 1, max_arity: Some(2), params: "url: str, [opts: {method?, headers?, json?, body?, timeout_ms?, ca_cert?, insecure?}]", returns: "{status: int, ok: bool, headers: dict, body: str, bytes: bytes, json: any}", summary: "Perform HTTP/HTTPS request with optional headers, JSON/bytes body, and timeout", example: "res = http.fetch \"http://127.0.0.1:8080/health\"" },
    IntrinsicDoc { id: Some(57), name: "http.patch", category: "http", min_arity: 2, max_arity: Some(4), params: "path: str, [schema: type], handler: fn(req) -> res", returns: "none", summary: "Register PATCH route (usually written via `patch \"/path\" {k: T} req`)", example: "patch \"/items/:id:int\" {name: str} req" },
    IntrinsicDoc { id: Some(58), name: "http.use", category: "http", min_arity: 1, max_arity: Some(1), params: "mw: fn(req, next) -> res", returns: "none", summary: "Register FIFO HTTP middleware wrapping route dispatch", example: "http.use fn req next -> next req" },
    IntrinsicDoc { id: Some(59), name: "url.encode", category: "url", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "str", summary: "RFC 3986 percent-encode UTF-8 string", example: "url.encode \"a b\"  # \"a%20b\"" },
    IntrinsicDoc { id: Some(60), name: "url.decode", category: "url", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "str", summary: "Percent-decode string (+ as space; faults on malformed %XX)", example: "url.decode \"a%20b\"  # \"a b\"" },
    IntrinsicDoc { id: Some(61), name: "net.tcp_connect", category: "net", min_arity: 2, max_arity: Some(3), params: "host: str, port: int, [timeout_ms: int]", returns: "tcp_stream", summary: "Open outbound TCP stream (exposes .local_addr, .peer_addr, .port)", example: "s = net.tcp_connect \"127.0.0.1\" 8080 3000" },
    IntrinsicDoc { id: Some(62), name: "net.tcp_listen", category: "net", min_arity: 2, max_arity: Some(2), params: "host: str, port: int", returns: "tcp_listener", summary: "Bind TCP listener (port 0 picks ephemeral port exposed via srv.port)", example: "srv = net.tcp_listen \"127.0.0.1\" 0" },
    IntrinsicDoc { id: Some(63), name: "net.tcp_accept", category: "net", min_arity: 1, max_arity: Some(2), params: "listener: tcp_listener, [timeout_ms: int]", returns: "tcp_stream", summary: "Accept incoming TCP connection (respects timeout and task cancellation)", example: "conn = net.tcp_accept srv 5000" },

    // #64-#79: json / fs / env / time
    IntrinsicDoc { id: Some(64), name: "json.parse", category: "json", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "any | none", summary: "Parse JSON string into rec/list/primitives; returns none on invalid JSON", example: "obj = json.parse \"{\\\"a\\\":1}\"" },
    IntrinsicDoc { id: Some(65), name: "json.dump", category: "json", min_arity: 1, max_arity: Some(1), params: "val: any", returns: "str", summary: "Serialize any value to compact JSON string (cycle-safe)", example: "json.dump {a: 1}" },
    IntrinsicDoc { id: Some(66), name: "fs.read", category: "fs", min_arity: 1, max_arity: Some(1), params: "path: str", returns: "str", summary: "Read UTF-8 text file (faults on I/O error)", example: "txt = fs.read \"notes.txt\"" },
    IntrinsicDoc { id: Some(67), name: "fs.write", category: "fs", min_arity: 2, max_arity: Some(2), params: "path: str, content: str", returns: "none", summary: "Write UTF-8 string to file (creates/truncates)", example: "fs.write \"out.txt\" \"hello\"" },
    IntrinsicDoc { id: Some(68), name: "fs.exists", category: "fs", min_arity: 1, max_arity: Some(1), params: "path: str", returns: "bool", summary: "Return true if path exists on disk", example: "fs.exists \"Cargo.toml\"" },
    IntrinsicDoc { id: Some(69), name: "fs.list", category: "fs", min_arity: 1, max_arity: Some(1), params: "dir: str", returns: "list<str>", summary: "Return sorted list of entry names in directory", example: "entries = fs.list \".\"" },
    IntrinsicDoc { id: Some(70), name: "env.get", category: "env", min_arity: 1, max_arity: Some(1), params: "name: str", returns: "str | none", summary: "Read environment variable or none if unset", example: "port = int(env.get(\"PORT\")) ?? 8080" },
    IntrinsicDoc { id: Some(71), name: "env.args", category: "env", min_arity: 0, max_arity: Some(0), params: "", returns: "list<str>", summary: "Return CLI argument strings", example: "args = env.args()" },
    IntrinsicDoc { id: Some(72), name: "time.now", category: "time", min_arity: 0, max_arity: Some(0), params: "", returns: "int", summary: "Current Unix timestamp in milliseconds", example: "t0 = time.now()" },
    IntrinsicDoc { id: Some(73), name: "time.sleep", category: "time", min_arity: 1, max_arity: Some(1), params: "ms: int", returns: "none", summary: "Sleep for ms milliseconds (interruptible by task cancellation)", example: "time.sleep 100" },
    IntrinsicDoc { id: Some(74), name: "time.fmt", category: "time", min_arity: 1, max_arity: Some(1), params: "ms: int", returns: "str", summary: "Format millisecond duration as human-readable string", example: "time.fmt 1500" },
    IntrinsicDoc { id: Some(75), name: "fs.read_bytes", category: "fs", min_arity: 1, max_arity: Some(1), params: "path: str", returns: "bytes", summary: "Read raw binary file into bytes buffer", example: "raw = fs.read_bytes \"img.png\"" },
    IntrinsicDoc { id: Some(76), name: "fs.write_bytes", category: "fs", min_arity: 2, max_arity: Some(2), params: "path: str, data: bytes | str", returns: "none", summary: "Write raw bytes (or str) to file", example: "fs.write_bytes \"out.bin\" raw" },
    IntrinsicDoc { id: Some(77), name: "fs.remove", category: "fs", min_arity: 1, max_arity: Some(1), params: "path: str", returns: "none", summary: "Delete file or directory recursively", example: "fs.remove \"tmp_dir\"" },
    IntrinsicDoc { id: Some(78), name: "fs.mkdir", category: "fs", min_arity: 1, max_arity: Some(1), params: "path: str", returns: "none", summary: "Recursively create directory path", example: "fs.mkdir \"build/out\"" },
    IntrinsicDoc { id: Some(79), name: "fs.stat", category: "fs", min_arity: 1, max_arity: Some(1), params: "path: str", returns: "{size: int, is_dir: bool, is_file: bool, modified_ms: int}", summary: "Return file/directory metadata record", example: "st = fs.stat \"README.md\"" },

    // #80-#95: Concurrency, Channels, Atoms & Regex
    IntrinsicDoc { id: Some(80), name: "task.all", category: "task", min_arity: 1, max_arity: Some(1), params: "fns: list<fn() -> any>", returns: "list", summary: "Run zero-arg closures in parallel threads; return results in input order", example: "res = task.all [fn -> a(), fn -> b()]" },
    IntrinsicDoc { id: Some(81), name: "task.race", category: "task", min_arity: 1, max_arity: Some(1), params: "fns: list<fn() -> any>", returns: "any", summary: "Run closures in parallel; return first result and cancel slower branches", example: "first = task.race [fn -> fast(), fn -> slow()]" },
    IntrinsicDoc { id: Some(82), name: "task.timeout", category: "task", min_arity: 2, max_arity: Some(2), params: "ms: int, f: fn() -> any", returns: "any", summary: "Run closure with ms deadline; throws \"task.timeout\" on expiry", example: "task.timeout 500 fn -> work()" },
    IntrinsicDoc { id: Some(83), name: "chan.new", category: "chan", min_arity: 0, max_arity: Some(1), params: "[cap: int]", returns: "chan", summary: "Create unbounded (cap=0/omitted) or bounded thread-safe MPMC channel", example: "ch = chan.new 16" },
    IntrinsicDoc { id: Some(84), name: "chan.send", category: "chan", min_arity: 2, max_arity: Some(2), params: "ch: chan, val: any", returns: "bool", summary: "Send value into channel (false if closed)", example: "chan.send ch 42" },
    IntrinsicDoc { id: Some(85), name: "chan.recv", category: "chan", min_arity: 1, max_arity: Some(2), params: "ch: chan, [timeout_ms: int]", returns: "any | none", summary: "Receive next value from channel, or none if closed/timed out", example: "msg = chan.recv ch 1000" },
    IntrinsicDoc { id: Some(86), name: "chan.close", category: "chan", min_arity: 1, max_arity: Some(1), params: "ch: chan", returns: "none", summary: "Close channel so sends return false and receivers drain", example: "chan.close ch" },
    IntrinsicDoc { id: Some(87), name: "atom.new", category: "atom", min_arity: 1, max_arity: Some(1), params: "val: any", returns: "atom", summary: "Wrap value in thread-safe shared atomic cell", example: "ctr = atom.new 0" },
    IntrinsicDoc { id: Some(88), name: "atom.get", category: "atom", min_arity: 1, max_arity: Some(1), params: "a: atom", returns: "any", summary: "Read current value stored in atom", example: "n = atom.get ctr" },
    IntrinsicDoc { id: Some(89), name: "atom.set", category: "atom", min_arity: 2, max_arity: Some(2), params: "a: atom, val: any", returns: "any", summary: "Replace atom value and return it", example: "atom.set ctr 10" },
    IntrinsicDoc { id: Some(90), name: "atom.swap", category: "atom", min_arity: 2, max_arity: Some(2), params: "a: atom, f: fn(old) -> new", returns: "any", summary: "Atomically transform atom value under lock and return new value", example: "atom.swap ctr fn n -> n + 1" },
    IntrinsicDoc { id: Some(91), name: "re.compile", category: "re", min_arity: 1, max_arity: Some(1), params: "pattern: str", returns: "regex", summary: "Compile Thompson NFA regex (linear O(N*M), ReDoS-proof)", example: "pat = re.compile \"(\\\\d+)-(\\\\w+)\"" },
    IntrinsicDoc { id: Some(92), name: "re.match", category: "re", min_arity: 2, max_arity: Some(2), params: "pat: str | regex, text: str", returns: "bool", summary: "True if pattern matches anywhere in text", example: "re.match \"^\\\\d+$\" \"123\"  # true" },
    IntrinsicDoc { id: Some(93), name: "re.find", category: "re", min_arity: 2, max_arity: Some(2), params: "pat: str | regex, text: str", returns: "{text: str, start: int, end: int, groups: list<str | none>} | none", summary: "Find first match with char offsets and capture groups, or none", example: "m = re.find \"(\\\\w+)=(\\\\d+)\" \"x=42\"" },
    IntrinsicDoc { id: Some(94), name: "re.find_all", category: "re", min_arity: 2, max_arity: Some(2), params: "pat: str | regex, text: str", returns: "list<{text: str, start: int, end: int, groups: list}>", summary: "Find all non-overlapping matches", example: "ms = re.find_all \"\\\\d+\" \"a1 b22\"" },
    IntrinsicDoc { id: Some(95), name: "re.replace", category: "re", min_arity: 3, max_arity: Some(3), params: "pat: str | regex, text: str, repl: str", returns: "str", summary: "Replace all non-overlapping matches (supports $0, $1..$9, ${n}, $$)", example: "re.replace \"(\\\\w+)\" \"hi\" \"[$1]\"" },

    // #96-#125: Extended Stdlib
    IntrinsicDoc { id: Some(96), name: "copy", category: "collections", min_arity: 1, max_arity: Some(1), params: "val: any", returns: "any", summary: "Deep-clone any value (cycle-safe)", example: "cloned = copy orig" },
    IntrinsicDoc { id: Some(97), name: "merge", category: "collections", min_arity: 2, max_arity: Some(2), params: "a: rec | dict, b: rec | dict", returns: "rec | dict", summary: "Return new rec/dict combining a and b (b overrides a)", example: "merge {a: 1} {b: 2}" },
    IntrinsicDoc { id: Some(98), name: "zip", category: "collections", min_arity: 2, max_arity: Some(2), params: "xs: list, ys: list", returns: "list<[any, any]>", summary: "Pair elements of xs and ys up to min length", example: "[1 2] | zip [\"a\" \"b\"]" },
    IntrinsicDoc { id: Some(99), name: "enum", category: "collections", min_arity: 1, max_arity: Some(1), params: "xs: iter", returns: "list<{i: int, val: any}>", summary: "Enumerate elements as [{i, val}, ...]", example: "[\"a\" \"b\"] | enum" },
    IntrinsicDoc { id: Some(100), name: "pop", category: "collections", min_arity: 1, max_arity: Some(1), params: "xs: list | bytes", returns: "any | none", summary: "Remove and return last element of list or bytes (none if empty)", example: "last = xs.pop()" },
    IntrinsicDoc { id: Some(101), name: "del", category: "collections", min_arity: 2, max_arity: Some(2), params: "col: dict | set | list | bytes, key_or_idx: any", returns: "any | bool | none", summary: "Remove key/member/index (supports negative idx: use `del(xs, -1)` or `del xs (-1)`)", example: "del(xs, -1)" },
    IntrinsicDoc { id: Some(102), name: "io.stdin", category: "io", min_arity: 0, max_arity: Some(0), params: "", returns: "str", summary: "Read all UTF-8 text from standard input until EOF", example: "all_in = io.stdin()" },
    IntrinsicDoc { id: Some(103), name: "io.read_line", category: "io", min_arity: 0, max_arity: Some(0), params: "", returns: "str | none", summary: "Read one line from stdin (stripped), or none on EOF", example: "line = io.read_line()" },
    IntrinsicDoc { id: Some(104), name: "proc.run", category: "proc", min_arity: 2, max_arity: Some(3), params: "cmd: str, args: list<str>, [opts: {cwd?, env?, stdin?}]", returns: "{status: int, ok: bool, stdout: str, stderr: str}", summary: "Execute external process and capture status/stdout/stderr", example: "r = proc.run \"echo\" [\"hi\"]" },
    IntrinsicDoc { id: Some(105), name: "proc.exit", category: "proc", min_arity: 1, max_arity: Some(1), params: "code: int", returns: "never", summary: "Unwind active defers and exit process with integer status code", example: "proc.exit 1" },
    IntrinsicDoc { id: Some(106), name: "bytes.new", category: "bytes", min_arity: 1, max_arity: Some(1), params: "src: int | list<int> | str | bytes", returns: "bytes", summary: "Create zero-filled bytes(n) or convert from list<int>/str/bytes", example: "buf = bytes.new 16" },
    IntrinsicDoc { id: Some(107), name: "bytes.from_str", category: "bytes", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "bytes", summary: "Encode UTF-8 string as mutable bytes buffer", example: "b = bytes.from_str \"hi\"" },
    IntrinsicDoc { id: Some(108), name: "bytes.to_str", category: "bytes", min_arity: 1, max_arity: Some(1), params: "b: bytes", returns: "str", summary: "Decode bytes as UTF-8 str (faults on invalid UTF-8)", example: "s = bytes.to_str b" },
    IntrinsicDoc { id: Some(109), name: "bytes.b64_enc", category: "bytes", min_arity: 1, max_arity: Some(1), params: "data: bytes | str", returns: "str", summary: "Encode bytes/str to RFC 4648 base64 string", example: "bytes.b64_enc \"hi\"  # \"aGk=\"" },
    IntrinsicDoc { id: Some(110), name: "bytes.b64_dec", category: "bytes", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "bytes", summary: "Decode base64 string to bytes (faults on invalid input)", example: "bytes.b64_dec \"aGk=\"" },
    IntrinsicDoc { id: Some(111), name: "bytes.hex_enc", category: "bytes", min_arity: 1, max_arity: Some(1), params: "data: bytes | str", returns: "str", summary: "Encode bytes/str to lowercase hex string", example: "bytes.hex_enc \"hi\"  # \"6869\"" },
    IntrinsicDoc { id: Some(112), name: "bytes.hex_dec", category: "bytes", min_arity: 1, max_arity: Some(1), params: "s: str", returns: "bytes", summary: "Decode hex string to bytes (faults on invalid input)", example: "bytes.hex_dec \"6869\"" },
    IntrinsicDoc { id: Some(113), name: "log", category: "math", min_arity: 1, max_arity: Some(2), params: "x: num, [base: num]", returns: "flt", summary: "Natural logarithm (or log in optional base); faults on x <= 0", example: "log 8 2  # 3.0" },
    IntrinsicDoc { id: Some(114), name: "exp", category: "math", min_arity: 1, max_arity: Some(1), params: "x: num", returns: "flt", summary: "Exponential e ** x as flt", example: "exp 1.0" },
    IntrinsicDoc { id: Some(115), name: "rand", category: "math", min_arity: 0, max_arity: Some(0), params: "", returns: "flt", summary: "Uniform CSPRNG float in [0.0, 1.0)", example: "r = rand()" },
    IntrinsicDoc { id: Some(116), name: "crypto.sha256", category: "crypto", min_arity: 1, max_arity: Some(1), params: "data: str | bytes", returns: "str", summary: "FIPS 180-4 SHA-256 returning 64-char lowercase hex str", example: "crypto.sha256 \"hello\"" },
    IntrinsicDoc { id: Some(117), name: "crypto.hmac_sha256", category: "crypto", min_arity: 2, max_arity: Some(2), params: "key: str | bytes, data: str | bytes", returns: "str", summary: "RFC 2104 HMAC-SHA256 returning 64-char lowercase hex str", example: "crypto.hmac_sha256 secret msg" },
    IntrinsicDoc { id: Some(118), name: "crypto.random_bytes", category: "crypto", min_arity: 1, max_arity: Some(1), params: "n: int", returns: "bytes", summary: "Generate n cryptographically secure random bytes", example: "tok = crypto.random_bytes 32" },
    IntrinsicDoc { id: Some(119), name: "crypto.eq", category: "crypto", min_arity: 2, max_arity: Some(2), params: "a: str | bytes, b: str | bytes", returns: "bool", summary: "Constant-time equality check across str/bytes", example: "crypto.eq sig expected" },
    IntrinsicDoc { id: Some(120), name: "set", category: "set", min_arity: 0, max_arity: Some(1), params: "[iterable: list | set | dict | str | bytes]", returns: "set", summary: "Construct empty or populated O(1) insertion-ordered hash set", example: "s = set [1 2 3]" },
    IntrinsicDoc { id: Some(121), name: "set.add", category: "set", min_arity: 2, max_arity: Some(2), params: "s: set, val: any", returns: "bool", summary: "Insert val into set; returns true if newly inserted", example: "set.add s \"x\"" },
    IntrinsicDoc { id: Some(122), name: "set.del", category: "set", min_arity: 2, max_arity: Some(2), params: "s: set, val: any", returns: "bool", summary: "Remove val from set; returns true if removed", example: "set.del s \"x\"" },
    IntrinsicDoc { id: Some(123), name: "set.union", category: "set", min_arity: 2, max_arity: Some(2), params: "a: set, b: set", returns: "set", summary: "Return new set containing elements from a or b", example: "set.union a b" },
    IntrinsicDoc { id: Some(124), name: "set.inter", category: "set", min_arity: 2, max_arity: Some(2), params: "a: set, b: set", returns: "set", summary: "Return new set containing elements in both a and b", example: "set.inter a b" },
    IntrinsicDoc { id: Some(125), name: "set.diff", category: "set", min_arity: 2, max_arity: Some(2), params: "a: set, b: set", returns: "set", summary: "Return new set containing elements in a not in b", example: "set.diff a b" },

    // Extended stdlib intrinsics (sidecar-named, 0 new opcodes)
    IntrinsicDoc { id: None, name: "db.open", category: "db", min_arity: 1, max_arity: Some(1), params: "path: str", returns: "db", summary: "Open embedded SQLite database file or \":memory:\" (requires sqlite feature)", example: "conn = db.open \":memory:\"" },
    IntrinsicDoc { id: None, name: "db.exec", category: "db", min_arity: 2, max_arity: Some(3), params: "conn: db, sql: str, [params: list | rec | dict]", returns: "int", summary: "Execute SQL DDL/DML statement; returns affected row count", example: "db.exec conn \"INSERT INTO t VALUES (?)\" [1]" },
    IntrinsicDoc { id: None, name: "db.query", category: "db", min_arity: 2, max_arity: Some(3), params: "conn: db, sql: str, [params: list | rec | dict]", returns: "list<rec>", summary: "Execute parameterized SELECT query returning list of row records", example: "rows = db.query conn \"SELECT * FROM t WHERE id=?\" [1]" },
    IntrinsicDoc { id: None, name: "db.close", category: "db", min_arity: 1, max_arity: Some(1), params: "conn: db", returns: "none", summary: "Close SQLite database connection (idempotent; safe in defer)", example: "defer db.close conn" },
    IntrinsicDoc { id: None, name: "assert", category: "test", min_arity: 1, max_arity: Some(2), params: "cond: any, [msg: str]", returns: "none", summary: "Assert cond is truthy; throws assertion fault otherwise", example: "assert (len xs > 0) \"non-empty\"" },
    IntrinsicDoc { id: None, name: "assert_eq", category: "test", min_arity: 2, max_arity: Some(3), params: "actual: any, expected: any, [msg: str]", returns: "none", summary: "Assert structural equality with structured diff on mismatch", example: "assert_eq (add 1 2) 3" },
    IntrinsicDoc { id: None, name: "assert_neq", category: "test", min_arity: 2, max_arity: Some(3), params: "actual: any, unexpected: any, [msg: str]", returns: "none", summary: "Assert structural inequality; throws assertion fault if equal", example: "assert_neq a b" },
    IntrinsicDoc { id: None, name: "bytes.extend", category: "bytes", min_arity: 2, max_arity: Some(2), params: "dst: bytes, src: bytes | str | list<int>", returns: "none", summary: "Append all bytes of src into dst in-place (zero intermediate allocation)", example: "bytes.extend dst chunk" },
    IntrinsicDoc { id: None, name: "bytes.index_from", category: "bytes", min_arity: 3, max_arity: Some(3), params: "hay: bytes, needle: bytes | str | int, offset: int", returns: "int | none", summary: "Zero-copy search for needle in hay starting at offset; returns absolute index or none", example: "pos = bytes.index_from body delim start" },
    IntrinsicDoc { id: None, name: "bytes.fill", category: "bytes", min_arity: 2, max_arity: Some(2), params: "buf: bytes, val: int", returns: "none", summary: "Fill every byte of buf in-place with byte val (0..=255)", example: "bytes.fill buf 0xFF" },
    IntrinsicDoc { id: None, name: "bytes.copy_into", category: "bytes", min_arity: 5, max_arity: Some(5), params: "dst: bytes, dst_off: int, src: bytes, src_off: int, len: int", returns: "none", summary: "Copy len bytes from src[src_off..] into dst[dst_off..] in-place (supports aliasing)", example: "bytes.copy_into dst 0 src 4 16" },
    IntrinsicDoc { id: None, name: "bytes.u16_be", category: "bytes", min_arity: 2, max_arity: Some(2), params: "buf: bytes, off: int", returns: "int", summary: "Read unsigned 16-bit big-endian integer at byte offset off", example: "marker = bytes.u16_be data pos" },
    IntrinsicDoc { id: None, name: "bytes.u32_be", category: "bytes", min_arity: 2, max_arity: Some(2), params: "buf: bytes, off: int", returns: "int", summary: "Read unsigned 32-bit big-endian integer at byte offset off", example: "hdr = bytes.u32_be data 0" },
    IntrinsicDoc { id: None, name: "bytes.u16_le", category: "bytes", min_arity: 2, max_arity: Some(2), params: "buf: bytes, off: int", returns: "int", summary: "Read unsigned 16-bit little-endian integer at byte offset off", example: "len16 = bytes.u16_le data pos" },
    IntrinsicDoc { id: None, name: "bytes.u32_le", category: "bytes", min_arity: 2, max_arity: Some(2), params: "buf: bytes, off: int", returns: "int", summary: "Read unsigned 32-bit little-endian integer at byte offset off", example: "crc = bytes.u32_le data pos" },
    IntrinsicDoc { id: None, name: "bytes.push_u16_be", category: "bytes", min_arity: 2, max_arity: Some(2), params: "dst: bytes, val: int", returns: "none", summary: "Append 16-bit big-endian integer (low 16 bits of val) to dst in-place", example: "bytes.push_u16_be out 0xFFD8" },
    IntrinsicDoc { id: None, name: "bytes.push_u32_be", category: "bytes", min_arity: 2, max_arity: Some(2), params: "dst: bytes, val: int", returns: "none", summary: "Append 32-bit big-endian integer (low 32 bits of val) to dst in-place", example: "bytes.push_u32_be out 0x01020304" },
    IntrinsicDoc { id: None, name: "bytes.push_u16_le", category: "bytes", min_arity: 2, max_arity: Some(2), params: "dst: bytes, val: int", returns: "none", summary: "Append 16-bit little-endian integer (low 16 bits of val) to dst in-place", example: "bytes.push_u16_le out 0x1234" },
    IntrinsicDoc { id: None, name: "bytes.push_u32_le", category: "bytes", min_arity: 2, max_arity: Some(2), params: "dst: bytes, val: int", returns: "none", summary: "Append 32-bit little-endian integer (low 32 bits of val) to dst in-place", example: "bytes.push_u32_le out 0x12345678" },
    IntrinsicDoc { id: None, name: "list.fill", category: "collections", min_arity: 2, max_arity: Some(2), params: "n: int, val: any", returns: "list", summary: "Construct an n-element mutable list initialized to val", example: "zeros = list.fill 64 0" },
    IntrinsicDoc { id: None, name: "ushr", category: "math", min_arity: 2, max_arity: Some(2), params: "x: int, shift: int", returns: "int", summary: "Logical unsigned 64-bit right shift (zero-filling high bits)", example: "hi = ushr x 32" },
    IntrinsicDoc { id: None, name: "zlib.compress", category: "zlib", min_arity: 1, max_arity: Some(2), params: "data: bytes | str, [level: int]", returns: "bytes", summary: "Compress bytes/str with RFC 1950 zlib framing (default level 6; 0 = stored)", example: "z = zlib.compress raw 6" },
    IntrinsicDoc { id: None, name: "zlib.decompress", category: "zlib", min_arity: 1, max_arity: Some(1), params: "data: bytes", returns: "bytes", summary: "Decompress RFC 1950 zlib stream and verify Adler-32 checksum", example: "raw = zlib.decompress z" },
    IntrinsicDoc { id: None, name: "zlib.deflate", category: "zlib", min_arity: 1, max_arity: Some(2), params: "data: bytes | str, [level: int]", returns: "bytes", summary: "Compress bytes/str to raw RFC 1951 DEFLATE bitstream (default level 6)", example: "d = zlib.deflate raw" },
    IntrinsicDoc { id: None, name: "zlib.inflate", category: "zlib", min_arity: 1, max_arity: Some(1), params: "data: bytes", returns: "bytes", summary: "Decompress raw RFC 1951 DEFLATE bitstream", example: "raw = zlib.inflate d" },
    IntrinsicDoc { id: None, name: "zlib.gzip", category: "zlib", min_arity: 1, max_arity: Some(2), params: "data: bytes | str, [level: int]", returns: "bytes", summary: "Compress bytes/str with RFC 1952 gzip header and CRC-32/ISIZE trailer", example: "gz = zlib.gzip raw" },
    IntrinsicDoc { id: None, name: "zlib.gunzip", category: "zlib", min_arity: 1, max_arity: Some(1), params: "data: bytes", returns: "bytes", summary: "Decompress RFC 1952 gzip stream (supports concatenated multi-member streams)", example: "raw = zlib.gunzip gz" },
    IntrinsicDoc { id: None, name: "crypto.crc32", category: "crypto", min_arity: 1, max_arity: Some(1), params: "data: bytes | str", returns: "int", summary: "IEEE 802.3 CRC-32 checksum as unsigned 32-bit int (0..=0xFFFFFFFF)", example: "crc = crypto.crc32 \"123456789\"" },
    IntrinsicDoc { id: None, name: "crypto.adler32", category: "crypto", min_arity: 1, max_arity: Some(1), params: "data: bytes | str", returns: "int", summary: "RFC 1950 Adler-32 checksum as unsigned 32-bit int (0..=0xFFFFFFFF)", example: "a = crypto.adler32 \"Wikipedia\"" },
    IntrinsicDoc { id: None, name: "http.parse_multipart", category: "http", min_arity: 2, max_arity: Some(2), params: "content_type: str, body: bytes | str", returns: "{parts: list<{name, filename, content_type, headers, bytes, text}>, fields: dict, files: dict}", summary: "Parse RFC 7578 multipart/form-data payload preserving binary part bytes", example: "mp = http.parse_multipart ct req.bytes" },
    IntrinsicDoc { id: None, name: "url.parse_query", category: "url", min_arity: 1, max_arity: Some(1), params: "query: str", returns: "dict<str, str>", summary: "Parse URL query string (optional leading ?) decoding + and %XX (last-value-wins)", example: "q = url.parse_query \"?a=1&b=hi+there\"" },
    IntrinsicDoc { id: None, name: "http.start", category: "http", min_arity: 1, max_arity: Some(2), params: "[host: str], port: int", returns: "{host: str, port: int, url: str, close: fn() -> none}", summary: "Start non-blocking HTTP/1.1 server (port 0 binds ephemeral port; multi-core for stateless/atom/chan handlers)", example: "srv = http.start \"127.0.0.1\" 0" },
    IntrinsicDoc { id: None, name: "http.close", category: "http", min_arity: 1, max_arity: Some(1), params: "srv: rec", returns: "none", summary: "Gracefully shut down a running http.start server handle (idempotent; same as srv.close())", example: "http.close srv" },
];

/// Look up intrinsic documentation/arity metadata by canonical `.plang` name.
pub fn lookup_intrinsic_doc(name: &str) -> Option<&'static IntrinsicDoc> {
    INTRINSIC_DOCS.iter().find(|d| d.name == name)
}

/// Generate a concise (~500-token) `.plang` reference cheatsheet directly from compiler tables.
pub fn generate_cheatsheet() -> String {
    let mut out = String::new();
    out.push_str("# .plang v0.1 Compact Cheatsheet\n\n");

    out.push_str("## Syntax & Gotchas\n");
    out.push_str("- Blocks use 2-space indentation (no braces/semicolons). Comments start with `#`.\n");
    out.push_str("- Calls: `f a b` or `f(a, b)`; zero-arg calls MUST use `f()`. Pipes: `xs | keep it > 0 | map it * 2 | sum`.\n");
    out.push_str("- GOTCHA `+`: strictly numeric! Use interpolation `\"$a$b\"` for strings, `concat a b` for lists/bytes.\n");
    out.push_str("- GOTCHA negative args: `del ys -1` parses as `(del ys) - 1`! Write `del ys (-1)` or `del(ys, -1)`.\n");
    out.push_str("- GOTCHA nested calls in method/space calls: `xs.push chr (ord c)` passes 2 args! Parenthesize: `xs.push (chr (ord c))`.\n");
    out.push_str("- GOTCHA closures in `[...]`: comma-separate them (`task.all [fn -> a(), fn -> b()]`).\n");
    out.push_str("- Data: list `[1 2 3]`, rec `{a: 1 b}` (shorthand `{b}`=`{b: b}`, `{buf: bytes.new 0}`), dict `dict{\"k\": v}`, hex/bin/sep numbers `0xFF` `0b1010_0101` `1_000_000`, range `0..n`, slice `xs[a..b]`, optional `x?.k ?? def`, membership `x in col`, length `len col`, push `xs.push v`, pop `xs.pop()`.\n");
    out.push_str("- Control: `if`/`elif`/`else`, `match x` (`pat -> body`, `_ -> ...`), `for x in iter` / `for _ in 0..n`, `while cond`, `break`/`continue`, `ret expr`, `try ... catch e ...`, `fail msg`, `defer expr`, `say Hello $name!`, `out expr`.\n");
    out.push_str("- Modules & API: `use mod`, `const K = expr` / `pub const K = expr` (once-initialized), `pub fn name p0 p1`, `pub type T {k: int}`, `get \"/p/:id:int\" req`, `post \"/p\" {k: str} req`, `fn test_*` / `test \"desc\"` with `assert`, `assert_eq`, `assert_neq`.\n\n");

    out.push_str("## Built-in Types (T:0..T:15)\n");
    for (i, (id, name)) in BUILTIN_TYPES.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "T:{id} `{name}`");
    }
    out.push_str("\n\n");

    out.push_str("## Stdlib Intrinsics (#0..#125 + ext)\n");
    let groups: &[(&str, &str)] = &[
        ("core", "Core"),
        ("math", "Math"),
        ("collections", "Collections"),
        ("str", "Strings"),
        ("bytes", "Bytes"),
        ("zlib", "Zlib"),
        ("set", "Sets"),
        ("json", "JSON"),
        ("fs", "FS"),
        ("env", "Env"),
        ("time", "Time"),
        ("io", "IO"),
        ("proc", "Proc"),
        ("http", "HTTP"),
        ("url", "URL"),
        ("net", "TCP"),
        ("task", "Task"),
        ("chan", "Chan"),
        ("atom", "Atom"),
        ("re", "Regex"),
        ("crypto", "Crypto"),
        ("db", "SQLite"),
        ("test", "Assert"),
    ];
    for &(cat, label) in groups {
        let names: Vec<String> = INTRINSIC_DOCS
            .iter()
            .filter(|d| d.category == cat)
            .map(|d| match d.id {
                Some(id) => format!("{}#{}", d.name, id),
                None => d.name.to_string(),
            })
            .collect();
        if !names.is_empty() {
            let _ = writeln!(out, "- **{label}**: {}", names.join(", "));
        }
    }
    out.push_str("\nUse `prefix-compiler doc <symbol|namespace.>` for exact signatures, return shapes & examples.\n");
    out
}

/// Built-in type description for `doc <type>`.
#[derive(Debug, Clone)]
pub struct TypeDocMatch {
    pub id: u16,
    pub name: &'static str,
    pub description: &'static str,
}

fn builtin_type_desc(id: u16) -> &'static str {
    match id {
        0 => "64-bit signed integer (i64)",
        1 => "64-bit IEEE-754 float (f64; alias: float)",
        2 => "UTF-8 string",
        3 => "Boolean (true / false)",
        4 => "Absent value (none)",
        5 => "Any runtime value",
        6 => "Mutable dynamic list ([a b c])",
        7 => "Heap record ({k: v})",
        8 => "Insertion-ordered O(1) hash map (dict{\"k\": v})",
        9 => "Function or closure",
        10 => "Packed mutable byte buffer Vec<u8> (bytes.new)",
        11 => "Insertion-ordered O(1) hash set (set())",
        12 => "Thread-safe MPMC channel (chan.new)",
        13 => "Thread-safe mutex-backed cell (atom.new)",
        14 => "Compiled Thompson NFA regex (re.compile)",
        15 => "Embedded SQLite database handle (db.open)",
        _ => "Built-in type",
    }
}

#[derive(Debug, Clone)]
pub struct DocQueryResult {
    pub query: String,
    pub types: Vec<TypeDocMatch>,
    pub intrinsics: Vec<&'static IntrinsicDoc>,
}

/// Query documentation by exact symbol, namespace prefix (`bytes.`, `fs`), built-in type (`T:10`), or substring.
pub fn query_docs(query: &str) -> DocQueryResult {
    let q = query.trim();
    let q_lower = q.to_ascii_lowercase();
    let ns_prefix = q_lower.trim_end_matches('.');

    // 1. Check built-in type matches
    let mut types = Vec::new();
    for &(id, name) in BUILTIN_TYPES {
        let tid_str = format!("t:{id}");
        if q_lower == name || q_lower == tid_str || (q_lower == "float" && id == 1) {
            types.push(TypeDocMatch {
                id,
                name,
                description: builtin_type_desc(id),
            });
        }
    }

    // 2. Exact symbol match
    let mut intrinsics: Vec<&'static IntrinsicDoc> = INTRINSIC_DOCS
        .iter()
        .filter(|d| d.name.eq_ignore_ascii_case(q))
        .collect();

    // 3. Namespace prefix or category match (e.g. `bytes.`, `bytes`, `fs.`, `math`)
    if intrinsics.is_empty() || q.ends_with('.') {
        let prefix_dot = format!("{ns_prefix}.");
        let ns_matches: Vec<&'static IntrinsicDoc> = INTRINSIC_DOCS
            .iter()
            .filter(|d| {
                d.name.starts_with(&prefix_dot)
                    || d.name.eq_ignore_ascii_case(ns_prefix)
                    || d.category.eq_ignore_ascii_case(ns_prefix)
            })
            .collect();
        if !ns_matches.is_empty() {
            intrinsics = ns_matches;
        }
    }

    // 4. Substring fallback across name, category, summary
    if intrinsics.is_empty() && types.is_empty() && !q_lower.is_empty() {
        intrinsics = INTRINSIC_DOCS
            .iter()
            .filter(|d| {
                d.name.to_ascii_lowercase().contains(&q_lower)
                    || d.summary.to_ascii_lowercase().contains(&q_lower)
                    || d.category.to_ascii_lowercase().contains(&q_lower)
            })
            .collect();
    }

    DocQueryResult {
        query: q.to_string(),
        types,
        intrinsics,
    }
}

pub fn format_doc_query_text(res: &DocQueryResult) -> String {
    let mut out = String::new();
    for t in &res.types {
        let _ = writeln!(out, "type T:{} `{}` — {}", t.id, t.name, t.description);
    }
    for d in &res.intrinsics {
        let id_tag = match d.id {
            Some(id) => format!("#{id}"),
            None => "ext".to_string(),
        };
        let _ = writeln!(
            out,
            "{} [{}] (arity: {}) ({}) -> {}",
            d.name,
            id_tag,
            d.arity_str(),
            d.params,
            d.returns
        );
        let _ = writeln!(out, "  {}", d.summary);
        let _ = writeln!(out, "  ex: {}", d.example);
    }
    if out.is_empty() {
        let _ = writeln!(out, "No documentation entries matching `{}`.", res.query);
    }
    out
}

pub fn format_doc_query_json(res: &DocQueryResult) -> String {
    let mut out = String::from("{\"query\":");
    out.push_str(&json_str(&res.query));
    out.push_str(",\"types\":[");
    for (i, t) in res.types.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"id\":{},\"name\":{},\"description\":{}}}",
            t.id,
            json_str(t.name),
            json_str(t.description)
        );
    }
    out.push_str("],\"intrinsics\":[");
    for (i, d) in res.intrinsics.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let id_json = match d.id {
            Some(id) => id.to_string(),
            None => "null".to_string(),
        };
        let max_json = match d.max_arity {
            Some(m) => m.to_string(),
            None => "null".to_string(),
        };
        let _ = write!(
            out,
            "{{\"id\":{},\"name\":{},\"category\":{},\"min_arity\":{},\"max_arity\":{},\"params\":{},\"returns\":{},\"summary\":{},\"example\":{}}}",
            id_json,
            json_str(d.name),
            json_str(d.category),
            d.min_arity,
            max_json,
            json_str(d.params),
            json_str(d.returns),
            json_str(d.summary),
            json_str(d.example)
        );
    }
    out.push_str("]}");
    out
}

/// Verify internal consistency: every `STD_INTRINSICS` and `EXT_STD_INTRINSICS` entry has a doc record.
pub fn verify_doc_completeness() -> Result<(), String> {
    for &(id, name) in STD_INTRINSICS {
        let Some(doc) = lookup_intrinsic_doc(name) else {
            return Err(format!("missing IntrinsicDoc for STD_INTRINSICS #{id} `{name}`"));
        };
        if doc.id != Some(id) {
            return Err(format!(
                "IntrinsicDoc ID mismatch for `{name}`: expected Some({id}), got {:?}",
                doc.id
            ));
        }
    }
    for &name in EXT_STD_INTRINSICS {
        if lookup_intrinsic_doc(name).is_none() {
            return Err(format!("missing IntrinsicDoc for EXT_STD_INTRINSICS `{name}`"));
        }
    }
    Ok(())
}

// =============================================================================
// Project Outline (`prefix-compiler outline <dir|file> [--json] [--all]`)
// =============================================================================

#[derive(Debug, Clone)]
pub struct OutlineType {
    pub name: String,
    pub public: bool,
    pub fields: Vec<(String, String)>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct OutlineConst {
    pub name: String,
    pub public: bool,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct OutlineFn {
    pub name: String,
    pub public: bool,
    pub params: Vec<String>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct OutlineRoute {
    pub method: String,
    pub path: String,
    pub body_schema: Option<Vec<(String, String)>>,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct OutlineExternFn {
    pub name: String,
    pub params: Vec<(String, String)>,
    pub ret: String,
    pub fallible: bool,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct FileOutline {
    pub path: String,
    pub imports: Vec<String>,
    pub types: Vec<OutlineType>,
    pub consts: Vec<OutlineConst>,
    pub fns: Vec<OutlineFn>,
    pub routes: Vec<OutlineRoute>,
    pub extern_fns: Vec<OutlineExternFn>,
}

#[derive(Debug, Clone)]
pub struct ProjectOutline {
    pub root: String,
    pub files: Vec<FileOutline>,
}

/// Collect `.plang` files under `path` (single file or recursive directory, deterministically sorted).
pub fn collect_plang_files(path: &Path) -> Result<Vec<PathBuf>, String> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    if !path.is_dir() {
        return Err(format!("path `{}` does not exist", path.display()));
    }
    let mut files = Vec::new();
    collect_plang_files_rec(path, &mut files)?;
    files.sort();
    Ok(files)
}

fn collect_plang_files_rec(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("failed to read directory `{}`: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|de| de.path())).collect();
    paths.sort();
    for p in paths {
        let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if fname.starts_with('.') || fname == "target" || fname == "node_modules" {
            continue;
        }
        if p.is_dir() {
            collect_plang_files_rec(&p, out)?;
        } else if p.extension().and_then(|e| e.to_str()) == Some("plang") {
            out.push(p);
        }
    }
    Ok(())
}

/// Extract exported interfaces (`pub type`, `pub fn`, `extern fn`, HTTP routes) across a file or directory.
/// When `include_private` is true, also includes non-`pub` `type` and `fn` declarations.
pub fn outline_path(path: &Path, include_private: bool) -> Result<ProjectOutline, String> {
    let files = collect_plang_files(path)?;
    let base = if path.is_dir() {
        Some(path)
    } else {
        path.parent().filter(|p| !p.as_os_str().is_empty())
    };
    let mut outlined = Vec::with_capacity(files.len());
    for file in files {
        let src = fs::read_to_string(&file)
            .map_err(|e| format!("failed to read `{}`: {e}", file.display()))?;
        let prog = parse(&src).map_err(|e| format!("{}: {e}", file.display()))?;
        let display_path = base
            .and_then(|b| file.strip_prefix(b).ok())
            .unwrap_or(&file)
            .to_string_lossy()
            .into_owned();
        outlined.push(outline_program(&display_path, &prog, include_private));
    }
    Ok(ProjectOutline {
        root: path.to_string_lossy().into_owned(),
        files: outlined,
    })
}

pub fn outline_program(path: &str, prog: &Program, include_private: bool) -> FileOutline {
    let mut imports = Vec::new();
    let mut types = Vec::new();
    let mut consts = Vec::new();
    let mut fns = Vec::new();
    let mut routes = Vec::new();
    let mut extern_fns = Vec::new();

    for item in &prog.items {
        match item {
            TopItem::Use { module, .. } => imports.push(module.clone()),
            TopItem::TypeDecl {
                public,
                name,
                fields,
                span,
            } => {
                if *public || include_private {
                    types.push(OutlineType {
                        name: name.clone(),
                        public: *public,
                        fields: fields.clone(),
                        line: span.line,
                    });
                }
            }
            TopItem::ConstDecl {
                public, name, span, ..
            } => {
                if *public || include_private {
                    consts.push(OutlineConst {
                        name: name.clone(),
                        public: *public,
                        line: span.line,
                    });
                }
            }
            TopItem::FnDecl {
                public,
                name,
                params,
                body,
                span,
            } => {
                if *public || include_private {
                    fns.push(OutlineFn {
                        name: name.clone(),
                        public: *public,
                        params: params.clone(),
                        line: span.line,
                    });
                }
                collect_routes_in_stmts(body, &mut routes);
            }
            TopItem::ExternFn {
                name,
                params,
                ret,
                fallible,
                span,
                ..
            } => {
                extern_fns.push(OutlineExternFn {
                    name: name.clone(),
                    params: params.clone(),
                    ret: ret.clone(),
                    fallible: *fallible,
                    line: span.line,
                });
            }
            TopItem::Stmt(stmt) => {
                collect_routes_in_stmt(stmt, &mut routes);
            }
            TopItem::ExternCrate { .. } => {}
        }
    }

    FileOutline {
        path: path.to_string(),
        imports,
        types,
        consts,
        fns,
        routes,
        extern_fns,
    }
}

fn collect_routes_in_stmts(stmts: &[Stmt], out: &mut Vec<OutlineRoute>) {
    for s in stmts {
        collect_routes_in_stmt(s, out);
    }
}

fn collect_routes_in_stmt(stmt: &Stmt, out: &mut Vec<OutlineRoute>) {
    match &stmt.kind {
        StmtKind::Route(RouteDecl {
            method,
            path,
            body_schema,
            ..
        }) => {
            let m = match method {
                HttpMethod::Get => "GET",
                HttpMethod::Post => "POST",
                HttpMethod::Put => "PUT",
                HttpMethod::Del => "DELETE",
                HttpMethod::Patch => "PATCH",
            };
            out.push(OutlineRoute {
                method: m.to_string(),
                path: path.clone(),
                body_schema: body_schema.clone(),
                line: stmt.span.line,
            });
        }
        StmtKind::If {
            then_body,
            elifs,
            else_body,
            ..
        } => {
            collect_routes_in_stmts(then_body, out);
            for (_, b) in elifs {
                collect_routes_in_stmts(b, out);
            }
            if let Some(eb) = else_body {
                collect_routes_in_stmts(eb, out);
            }
        }
        StmtKind::For { body, .. } | StmtKind::While { body, .. } | StmtKind::Defer(body) => {
            collect_routes_in_stmts(body, out);
        }
        StmtKind::Try { body, handler, .. } => {
            collect_routes_in_stmts(body, out);
            collect_routes_in_stmts(handler, out);
        }
        StmtKind::Match { arms, .. } => {
            for (_, body) in arms {
                collect_routes_in_stmts(body, out);
            }
        }
        _ => {}
    }
}

pub fn format_outline_text(outline: &ProjectOutline) -> String {
    let mut out = String::new();
    for f in &outline.files {
        let has_content = !f.types.is_empty()
            || !f.consts.is_empty()
            || !f.fns.is_empty()
            || !f.routes.is_empty()
            || !f.extern_fns.is_empty()
            || !f.imports.is_empty();
        if !has_content {
            continue;
        }
        let _ = writeln!(out, "# {}", f.path);
        if !f.imports.is_empty() {
            let _ = writeln!(out, "  use {}", f.imports.join(", "));
        }
        for t in &f.types {
            let vis = if t.public { "pub " } else { "" };
            let fields: Vec<String> = t.fields.iter().map(|(k, ty)| format!("{k}: {ty}")).collect();
            let _ = writeln!(out, "  {vis}type {} {{{}}}", t.name, fields.join(" "));
        }
        for c in &f.consts {
            let vis = if c.public { "pub " } else { "" };
            let _ = writeln!(out, "  {vis}const {}", c.name);
        }
        for func in &f.fns {
            let vis = if func.public { "pub " } else { "" };
            if func.params.is_empty() {
                let _ = writeln!(out, "  {vis}fn {}()", func.name);
            } else {
                let _ = writeln!(out, "  {vis}fn {} {}", func.name, func.params.join(" "));
            }
        }
        for ef in &f.extern_fns {
            let params: Vec<String> = ef.params.iter().map(|(k, ty)| format!("{k}: {ty}")).collect();
            let q = if ef.fallible { "?" } else { "" };
            let _ = writeln!(
                out,
                "  extern fn {}({}) -> {}{q}",
                ef.name,
                params.join(", "),
                ef.ret
            );
        }
        for r in &f.routes {
            let schema = match &r.body_schema {
                Some(fields) => {
                    let fs: Vec<String> =
                        fields.iter().map(|(k, ty)| format!("{k}: {ty}")).collect();
                    format!(" {{{}}}", fs.join(" "))
                }
                None => String::new(),
            };
            let _ = writeln!(out, "  {} \"{}\"{schema}", r.method.to_ascii_lowercase(), r.path);
        }
    }
    if out.is_empty() {
        out.push_str("(no exported interfaces or routes found)\n");
    }
    out
}

pub fn format_outline_json(outline: &ProjectOutline) -> String {
    let mut out = String::from("{\"root\":");
    out.push_str(&json_str(&outline.root));
    out.push_str(",\"files\":[");
    for (fi, f) in outline.files.iter().enumerate() {
        if fi > 0 {
            out.push(',');
        }
        out.push_str("{\"path\":");
        out.push_str(&json_str(&f.path));
        out.push_str(",\"imports\":");
        out.push_str(&json_str_array(&f.imports));

        out.push_str(",\"types\":[");
        for (ti, t) in f.types.iter().enumerate() {
            if ti > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            out.push_str(&json_str(&t.name));
            let _ = write!(out, ",\"public\":{},\"line\":{},\"fields\":{{", t.public, t.line);
            for (ki, (k, ty)) in t.fields.iter().enumerate() {
                if ki > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}:{}", json_str(k), json_str(ty));
            }
            out.push_str("}}");
        }

        out.push_str("],\"consts\":[");
        for (ci, c) in f.consts.iter().enumerate() {
            if ci > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"public\":{},\"line\":{}}}",
                json_str(&c.name),
                c.public,
                c.line
            );
        }

        out.push_str("],\"fns\":[");
        for (fni, func) in f.fns.iter().enumerate() {
            if fni > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"public\":{},\"params\":{},\"line\":{}}}",
                json_str(&func.name),
                func.public,
                json_str_array(&func.params),
                func.line
            );
        }

        out.push_str("],\"extern_fns\":[");
        for (ei, ef) in f.extern_fns.iter().enumerate() {
            if ei > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"ret\":{},\"fallible\":{},\"line\":{},\"params\":[",
                json_str(&ef.name),
                json_str(&ef.ret),
                ef.fallible,
                ef.line
            );
            for (pi, (pn, pt)) in ef.params.iter().enumerate() {
                if pi > 0 {
                    out.push(',');
                }
                let _ = write!(
                    out,
                    "{{\"name\":{},\"type\":{}}}",
                    json_str(pn),
                    json_str(pt)
                );
            }
            out.push_str("]}");
        }

        out.push_str("],\"routes\":[");
        for (ri, r) in f.routes.iter().enumerate() {
            if ri > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"method\":{},\"path\":{},\"line\":{},\"body_schema\":",
                json_str(&r.method),
                json_str(&r.path),
                r.line
            );
            match &r.body_schema {
                Some(fields) => {
                    out.push('{');
                    for (ki, (k, ty)) in fields.iter().enumerate() {
                        if ki > 0 {
                            out.push(',');
                        }
                        let _ = write!(out, "{}:{}", json_str(k), json_str(ty));
                    }
                    out.push('}');
                }
                None => out.push_str(&json_opt_str(None)),
            }
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}
