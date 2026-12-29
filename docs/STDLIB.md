# v0.1 Standard Library & Built-In Type Reference

Standard library intrinsics occupy fixed function IDs **`#0`–`#127`** (see [`src/intrinsics.rs`](../src/intrinsics.rs)), giving both the VM and Tier 3 AOT native binaries zero-overhead direct dispatch without declaring them in the sidecar `fn` table. User-defined functions start at `#128`.

---

## Built-In Type IDs (`T:0`–`T:15`)

User-defined `type` schemas start at `T:16`. Built-in types can be used in `type` field annotations, HTTP route body schemas, and `match` patterns:

| ID | Name | Alias | Matches |
|---|---|---|---|
| `T:0` | `int` | — | 64-bit signed integer (`i64`) |
| `T:1` | `flt` | `float` | 64-bit IEEE-754 float (`f64`) |
| `T:2` | `str` | — | UTF-8 string |
| `T:3` | `bool` | — | `true` / `false` |
| `T:4` | `none` | — | `none` |
| `T:5` | `any` | — | Any runtime value |
| `T:6` | `list` | — | Mutable dynamic list |
| `T:7` | `rec` | — | Record (`{k: v}`) |
| `T:8` | `dict` | — | Insertion-ordered hash map (`dict{k: v}`) |
| `T:9` | `fn` | — | Function or closure |
| `T:10` | `bytes` | — | Packed mutable byte buffer (`Vec<u8>`) |
| `T:11` | `set` | — | Insertion-ordered hash set (`set()` / `set xs`) |
| `T:12` | `chan` | — | Thread-safe bounded/unbounded MPMC channel (`chan.new`) |
| `T:13` | `atom` | — | Thread-safe mutex-backed shared reference (`atom.new`) |
| `T:14` | `regex` | — | Compiled Thompson NFA regular expression (`re.compile`) |
| `T:15` | `db` | — | Embedded SQLite database connection handle (`db.open`) |

---

## `#0`–`#15` — Conversions & Math

| ID | Name | Signature | Behavior |
|---|---|---|---|
| `#0` | `int` | `int x` | Convert `int`, `flt` (truncates), `bool` (`1`/`0`), or numeric `str` to `int`; returns `none` on invalid string |
| `#1` | `float` | `float x` | Convert `int`, `flt`, `bool`, or numeric `str` to `flt`; returns `none` on invalid string |
| `#2` | `str` | `str x` | Format any value as a UTF-8 string (zero-alloc fast path if already `str`) |
| `#3` | `bool` | `bool x` | Truthiness conversion (`none`, `false`, `0`, `0.0`, `""`, `[]`, empty `bytes`/`dict`/`set` are falsy) |
| `#4` | `type` | `type x` | Return runtime type ref (`int`, `flt`, `str`, `bool`, `none`, `list`, `rec`, `dict`, `fn`, `bytes`, `set`, `chan`, `atom`, `regex`, `db`) |
| `#5` | `abs` | `abs x` | Absolute value of `int` or `flt` |
| `#6` | `min` | `min(a, b)` / `min xs` | Minimum of 2+ args or of a list (`none` on empty list; unboxed `i64` fast path) |
| `#7` | `max` | `max(a, b)` / `max xs` | Maximum of 2+ args or of a list (`none` on empty list; unboxed `i64` fast path) |
| `#8` | `round` | `round x` | Round `flt` to nearest `int` (`int` passes through) |
| `#9` | `floor` | `floor x` | Floor `flt` to `int` |
| `#10` | `ceil` | `ceil x` | Ceiling `flt` to `int` |
| `#11` | `sqrt` | `sqrt x` | Square root as `flt` (`fail` on negative input) |
| `#12` | `clamp` | `clamp(x, lo, hi)` | Clamp numeric `x` into closed interval `[lo, hi]` |
| `#13` | `sin` | `sin x` | Sine of radians `x` as `flt` |
| `#14` | `cos` | `cos x` | Cosine of radians `x` as `flt` |
| `#15` | `atan2` | `atan2 y x` | Four-quadrant arctangent of `y, x` in radians as `flt` |

*(Additional math intrinsics `log`, `exp`, `rand` live at `#113`–`#115` below.)*

---

## `#16`–`#31` — Collections & Pipes

All collection intrinsics work seamlessly in pipe chains (`xs | keep it > 0 | map it * 2 | sum`), and operate over `list`, `set`, and `bytes` iterables where applicable.

| ID | Name | Signature | Behavior |
|---|---|---|---|
| `#16` | `keep` | `xs \| keep pred` | Filter elements where `pred(el)` is truthy |
| `#17` | `map` | `xs \| map f` | Transform each element with `f(el)` |
| `#18` | `find` | `xs \| find pred` | First element where `pred(el)` is truthy, or `none` |
| `#19` | `fold` | `xs \| fold init fn acc x -> ...` | Left fold starting from `init` |
| `#20` | `any` | `xs \| any pred` (or `xs \| any`) | `true` if any element satisfies `pred` (or is truthy); short-circuits |
| `#21` | `all` | `xs \| all pred` (or `xs \| all`) | `true` if all elements satisfy `pred` (or is truthy); short-circuits |
| `#22` | `sort` | `xs \| sort` / `xs \| sort key_fn` | Return new sorted list ascending (optional key closure; unboxed `i64` fast path) |
| `#23` | `group` | `xs \| group key_fn` | Return `dict` mapping each `key_fn(el)` to a list of matching elements (`O(N)`) |
| `#24` | `sum` | `xs \| sum` | Numeric sum of list or `set` (`0` if empty; returns `flt` if any element is `flt`) |
| `#25` | `uniq` | `xs \| uniq` | Deduplicate list preserving first-seen order (`O(N)` via hash set for primitives) |
| `#26` | `take` | `xs \| take n` | First `n` elements of list, `bytes`, or chars of string |
| `#27` | `drop` | `xs \| drop n` | All elements after dropping the first `n` (preserves `bytes`) |
| `#28` | `concat` | `concat a b ...` / `xs \| concat` | Concatenate 2+ lists or `bytes`, or flatten one level when called with 1 arg |
| `#29` | `rev` | `xs \| rev` | Return reversed list, `bytes`, or UTF-8 string |
| `#30` | `keys` | `obj \| keys` | List of keys of a `dict` or field names of a `rec` |
| `#31` | `vals` | `obj \| vals` | List of values of a `dict` or `rec` |

---

## `#32`–`#47` — Strings & Raw TCP I/O

| ID | Name | Signature | Behavior |
|---|---|---|---|
| `#32` | `split` | `s \| split sep` | Split string by `sep` into a list of strings (`sep == ""` splits on whitespace) |
| `#33` | `join` | `xs \| join sep` | Join list elements (coerced to strings) with separator `sep` |
| `#34` | `trim` | `s \| trim` | Strip leading and trailing whitespace |
| `#35` | `lower` | `s \| lower` | Convert to lowercase |
| `#36` | `upper` | `s \| upper` | Convert to uppercase |
| `#37` | `replace` | `s \| replace from to` | Replace all occurrences of `from` with `to` |
| `#38` | `starts` | `s \| starts prefix` | `true` if `s` starts with `prefix` |
| `#39` | `ends` | `s \| ends suffix` | `true` if `s` ends with `suffix` |
| `#40` | `index` | `s \| index needle` | 0-based char/element/byte index of first match (`str`, `list`, or `bytes`), or `none` if absent |
| `#41` | `repeat` | `s \| repeat n` | Repeat string `n` times (`n <= 0` returns `""`) |
| `#42` | `chr` | `chr code` | Convert Unicode scalar `int` to a 1-char UTF-8 string |
| `#43` | `ord` | `ord s` | Return Unicode codepoint `int` of first char in `s`, or `none` if empty |
| `#44` | `str.lines` | `s \| str.lines` | Split string into lines stripping `\r\n` and `\n` |
| `#45` | `net.read` | `net.read sock max_bytes [timeout_ms]` | Read up to `max_bytes` from TCP stream into `bytes` (empty `bytes` on EOF; catchable fault on timeout; cooperative `task.race` cancellation) |
| `#46` | `net.write` | `net.write sock data` | Write `bytes` or UTF-8 `str` to TCP stream, returning bytes written (`int`) |
| `#47` | `net.close` | `net.close handle` | Shut down and close a TCP stream or listener (safe to call from `defer` and idempotent) |

---

## `#48`–`#63` — HTTP Server, Middleware, Client, URL & Raw TCP (`http`, `url`, `net`)

### Server & Middleware (`#48`–`#55`, `#57`–`#58`)
| ID | Name | Signature | Behavior |
|---|---|---|---|
| `#48` | `http.app` | `http.app()` | Return active HTTP router handle |
| `#49` | `http.get` | `get "/path/:id:int" req` | Register GET route (desugared; typed `:name:int` / `:name:flt` params auto-validated with `400`) |
| `#50` | `http.post` | `post "/path" {k: T} req` | Register POST route (optional schema auto-validates JSON body with `422`) |
| `#51` | `http.put` | `put "/path/:id:int" {k: T} req` | Register PUT route |
| `#52` | `http.del` | `del "/path/:id:int" req` | Register DELETE route |
| `#53` | `http.listen` | `http.listen port` / `http.listen host port` | Start multi-threaded HTTP/1.1 keep-alive server (defaults to `127.0.0.1`) |
| `#54` | `http.send` | `http.send status body [headers]` | Construct response record `{status body [headers]}` (auto-encodes records/lists/dicts as JSON; sends `bytes` raw as `application/octet-stream`; optional `headers` `dict`/`rec` serialized onto wire) |
| `#55` | `http.err` | `http.err status msg` | Construct error response `{status error: msg}` |
| `#57` | `http.patch` | `patch "/path/:id:int" {k: T} req` | Register PATCH route (optional body schema auto-validates JSON body with `422`) |
| `#58` | `http.use` | `http.use fn req next -> ...` | Register FIFO router middleware wrapping route dispatch (can inspect/mutate `req`, short-circuit with `http.err`/`http.send`, or add/modify `res.headers` after `next req`) |

**Request record passed to route handlers & middleware (`req`):**
- `req.method` (`str`, e.g. `"GET"`, `"PATCH"`), `req.path` (`str`, path without query string), `req.query` (`str`, raw query string after `?`), `req.query_params` (`dict<str, str>`, pre-parsed URL query params), `req.headers` (`dict` with lowercase header names), `req.params` (`rec` of typed path params), `req.body` (`str`), `req.bytes` (`bytes` lossless raw body), `req.json` (parsed JSON value or `none`), `req.multipart` (parsed `{parts, fields, files}` when `Content-Type` is `multipart/form-data`, else `none`).
- **Multi-core handler worker pool:** Both `http.listen` and `http.start` automatically execute handlers in parallel across a multi-core worker pool when all routes and middlewares are stateless or capture only thread-safe handles (`atom`, `chan`, `db`, `regex`). If any handler captures a mutable local container (`rec`, `list`, `dict`, `set`, `bytes`), the server automatically falls back to a serialized single-threaded handler loop preserving shared mutable state across routes with zero lost updates.

### Client, URL Encoding & Raw TCP Sockets (`#56`, `#59`–`#63`)
| ID | Name | Signature | Behavior |
|---|---|---|---|
| `#56` | `http.fetch` | `http.fetch url` / `http.fetch url opts` | HTTP/1.1 TCP client with optional native HTTPS/TLS (`--features tls` / `--tls`); supports `Content-Length`, `Transfer-Encoding: chunked`, custom headers, JSON/binary `bytes` bodies, timeouts |
| `#59` | `url.encode` | `url.encode s` | RFC 3986 percent-encode UTF-8 string (`A-Z`, `a-z`, `0-9`, `-`, `_`, `.`, `~` unescaped) |
| `#60` | `url.decode` | `url.decode s` | Percent-decode string (`+` decoded as space; `fail` on malformed `%XX` or invalid UTF-8) |
| `#61` | `net.tcp_connect` | `net.tcp_connect host port [timeout_ms]` | Open outbound TCP stream (`host` + `port`, optional connect timeout; supports `.local_addr`, `.peer_addr`, `.port`) |
| `#62` | `net.tcp_listen` | `net.tcp_listen host port` | Bind TCP listener (`port == 0` picks ephemeral OS port exposed via `srv.port` and `srv.addr`) |
| `#63` | `net.tcp_accept` | `net.tcp_accept listener [timeout_ms]` | Accept incoming TCP connection (respects timeout and cooperative `task.race` cancellation; handles share safely across `task.all`/`task.race` threads) |

**`opts` record fields for `http.fetch` (all optional):**
- `method`: `"GET"` (default), `"POST"`, `"PUT"`, `"DELETE"`, `"PATCH"`, `"HEAD"`
- `headers`: `dict` or `rec` of request headers (e.g. `dict{"X-Token": tok}`)
- `json`: any value — auto-serialized via `json.dump` with `Content-Type: application/json`
- `body`: raw UTF-8 `str` or `bytes` body (`bytes` sets `Content-Type: application/octet-stream` if unset)
- `timeout_ms`: integer read/connect timeout in milliseconds (raises a catchable `fail` fault on timeout)
- `ca_cert`: path to PEM CA certificate bundle for verifying custom/loopback `https://` endpoints (when TLS is enabled)
- `insecure`: boolean (`true` disables TLS certificate verification for testing; defaults to `false`, full hostname/IP + CA verification)

**Response record returned by `http.fetch`:**
- `{status: int, ok: bool, headers: dict, body: str, bytes: bytes, json: any}`
  - `ok` is `true` for `200 <= status < 300`
  - `headers` has lowercase header keys
  - `bytes` holds exact lossless response bytes; `body` is UTF-8 decoded; `json` is automatically parsed if valid JSON, else `none`

---

## `#64`–`#79` — JSON, Filesystem, Env & Time

| ID | Name | Signature | Behavior |
|---|---|---|---|
| `#64` | `json.parse` | `json.parse s` | Parse JSON string into `rec` / `list` / `int` / `flt` / `str` / `bool` / `none`; returns `none` on malformed JSON or depth > 128 |
| `#65` | `json.dump` | `json.dump val` | Serialize any value to compact JSON string (cycle-safe; serializes `set` as JSON array) |
| `#66` | `fs.read` | `fs.read path` | Read UTF-8 file contents as `str` (`fail` on I/O error) |
| `#67` | `fs.write` | `fs.write path content` | Write UTF-8 `str` to file (creates/truncates; returns `none`) |
| `#68` | `fs.exists` | `fs.exists path` | Return `true` if path exists on disk |
| `#69` | `fs.list` | `fs.list dir` | Return sorted list of entry names in `dir` |
| `#70` | `env.get` | `env.get name` | Return environment variable `str` or `none` if unset |
| `#71` | `env.args` | `env.args()` | Return list of CLI argument strings |
| `#72` | `time.now` | `time.now()` | Current Unix timestamp in milliseconds (`int`) |
| `#73` | `time.sleep` | `time.sleep ms` | Sleep for `ms` milliseconds (interruptible by `task.race` / `task.timeout` cancellation) |
| `#74` | `time.fmt` | `time.fmt ms` | Format duration `ms` |
| `#75` | `fs.read_bytes` | `fs.read_bytes path` | Read raw binary file as `bytes` (`fail` on I/O error) |
| `#76` | `fs.write_bytes` | `fs.write_bytes path data` | Write raw `bytes` (or `str`) to file (creates/truncates; returns `none`) |
| `#77` | `fs.remove` | `fs.remove path` | Delete file or directory recursively (`fail` on I/O error) |
| `#78` | `fs.mkdir` | `fs.mkdir path` | Recursively create directory path (`create_dir_all`) |
| `#79` | `fs.stat` | `fs.stat path` | Return metadata record `{size: int, is_dir: bool, is_file: bool, modified_ms: int}` |

---

## `#80`–`#95` — Concurrency (`task`, `chan`, `atom`) & Thompson NFA Regex (`re`)

All concurrency primitives execute on **real OS threads** (`std::thread::scope`) across both the Tier 2 VM and Tier 3 AOT native binaries, with zero `unsafe` and scoped lifetimes (no detached thread leaks). `chan` (`T:12`) and `atom` (`T:13`) share their underlying `Arc` across spawned workers.

| ID | Name | Signature | Behavior |
|---|---|---|---|
| `#80` | `task.all` | `task.all [fn -> e0, fn -> e1, ...]` | Run all zero-arg closures in parallel; return list of results in input order; propagate first fault if any branch fails |
| `#81` | `task.race` | `task.race [fn -> e0, fn -> e1, ...]` | Run all zero-arg closures in parallel; return the first branch to complete and signal cooperative cancellation to slower branches (`time.sleep`, loops, `chan`, `net.*` ops wake promptly) |
| `#82` | `task.timeout` | `task.timeout ms fn -> ...` | Run closure with deadline `ms` milliseconds; throw catchable `"task.timeout"` fault and cancel worker if deadline expires |
| `#83` | `chan.new` | `chan.new()` / `chan.new cap` | Create unbounded (`cap` omitted or `0`) or bounded (`cap > 0`) thread-safe MPMC channel (`chan`) |
| `#84` | `chan.send` | `chan.send ch val` | Send value into channel (blocks if bounded & full; respects cancellation); returns `true` on success or `false` if closed |
| `#85` | `chan.recv` | `chan.recv ch` / `chan.recv ch timeout_ms` | Receive next value from channel; returns `none` if closed & drained or on timeout (respects cancellation) |
| `#86` | `chan.close` | `chan.close ch` | Close channel so future `chan.send` returns `false` and waiting receivers drain and get `none` |
| `#87` | `atom.new` | `atom.new val` | Wrap `val` in a thread-safe shared atomic cell (`atom`) |
| `#88` | `atom.get` | `atom.get a` | Read current value stored in `a` |
| `#89` | `atom.set` | `atom.set a val` | Replace value stored in `a` and return `val` |
| `#90` | `atom.swap` | `atom.swap a fn old -> new` | Atomically read `old`, compute `new = f(old)` under lock, store `new`, and return `new` (zero lost updates across threads) |
| `#91` | `re.compile` | `re.compile pattern` | Compile pattern into a linear-time `O(N * M)` Thompson NFA `regex` (`T:14`) handle (`fail` on syntax error) |
| `#92` | `re.match` | `re.match pat_or_re text` | Return `true` if pattern (or compiled `regex`) matches anywhere in `text` |
| `#93` | `re.find` | `re.find pat_or_re text` | Return first match `{text: str, start: int, end: int, groups: list}` (UTF-8 char offsets; `groups[0..]` = capture groups `(...)` or `none`), or `none` |
| `#94` | `re.find_all` | `re.find_all pat_or_re text` | Return list of all non-overlapping `{text, start, end, groups}` match records |
| `#95` | `re.replace` | `re.replace pat_or_re text repl` | Replace all non-overlapping matches in `text` with `repl` (supports `$0`, `$1`..`$9`, `${n}`, and `$$`) |

**Regex engine features (`re.*`):** zero external dependencies, guaranteed linear `O(N * M)` Pike VM (ReDoS-proof on patterns like `(a+)+b`); supports literals, `.`, `[...]` / `[^...]`, `\d`/`\D`/`\w`/`\W`/`\s`/`\S`, `*`/`+`/`?`/`{m,n}` (greedy & lazy), `|`, `(...)` capturing and `(?:...)` non-capturing groups, `^`, `$`, `\b`/`\B`.

> **Syntax note:** Inside `[...]`, separate juxtaposed closure elements with commas (`task.all [fn -> a, fn -> b]`), or bind multi-line closures to local variables before passing them in (`task.all [prod cons]`).

---

## `#96`–`#127` — Extended Stdlib (Records, Collections, CLI/OS, Bytes, Math/Crypto, Sets)

| ID | Name | Signature | Behavior |
|---|---|---|---|
| `#96` | `copy` | `copy val` | Deep-clone any value (cycle-safe; including nested lists, records, dicts, `bytes`, and `set`) |
| `#97` | `merge` | `merge a b` | Return a new `rec` or `dict` combining entries from `a` and `b` (`b` overrides matching keys in `a`) |
| `#98` | `zip` | `xs \| zip ys` | Pair elements of `xs` and `ys` up to `min(len xs, len ys)` as `[[x0, y0], ...]` |
| `#99` | `enum` | `xs \| enum` | Enumerate elements as `[{i: 0 val: x0}, {i: 1 val: x1}, ...]` |
| `#100` | `pop` | `pop xs` / `xs.pop()` | Remove and return the last element of a mutable `list` or `bytes` (`none` if empty) |
| `#101` | `del` | `del col key_or_idx` | Remove key from `dict`, member from `set`, or index from `list`/`bytes` (supports negative index), returning removed value / `bool` or `none` |
| `#102` | `io.stdin` | `io.stdin()` | Read all UTF-8 text from standard input until EOF |
| `#103` | `io.read_line` | `io.read_line()` | Read one line from standard input (stripping `\r\n` / `\n`), or `none` on EOF |
| `#104` | `proc.run` | `proc.run cmd args [opts]` | Run external process (`opts`: optional `{cwd env stdin}`); returns `{status: int, ok: bool, stdout: str, stderr: str}` |
| `#105` | `proc.exit` | `proc.exit code` | Unwind active `defer`s (not catchable by `try`/`catch`) and terminate with integer exit code |
| `#106` | `bytes.new` | `bytes.new n_or_list` | Create zero-filled `bytes` of length `n`, or convert a `list<int>` (`0..=255`), `str`, or `bytes` |
| `#107` | `bytes.from_str` | `bytes.from_str s` | Encode UTF-8 `str` as `bytes` |
| `#108` | `bytes.to_str` | `bytes.to_str b` | Decode `bytes` as UTF-8 `str` (`fail` on invalid UTF-8) |
| `#109` | `bytes.b64_enc` | `bytes.b64_enc data` | Encode `bytes` (or `str`) to RFC 4648 base64 `str` |
| `#110` | `bytes.b64_dec` | `bytes.b64_dec s` | Decode RFC 4648 base64 `str` to `bytes` (`fail` on invalid input) |
| `#111` | `bytes.hex_enc` | `bytes.hex_enc data` | Encode `bytes` (or `str`) to lowercase hex `str` |
| `#112` | `bytes.hex_dec` | `bytes.hex_dec s` | Decode hex `str` to `bytes` (`fail` on invalid input) |
| `#113` | `log` | `log x` / `log x base` | Natural logarithm (or logarithm in `base`) as `flt` (`fail` on `x <= 0` or invalid base) |
| `#114` | `exp` | `exp x` | Exponential `e ** x` as `flt` |
| `#115` | `rand` | `rand()` | Uniform random `flt` in `[0.0, 1.0)` backed by OS CSPRNG |
| `#116` | `crypto.sha256` | `crypto.sha256 data` | Pure-Rust FIPS 180-4 SHA-256 of `str` or `bytes`, returning 64-char lowercase hex `str` |
| `#117` | `crypto.hmac_sha256` | `crypto.hmac_sha256 key data` | Pure-Rust RFC 2104 / 4231 HMAC-SHA256 of `str`/`bytes` key & data, returning 64-char lowercase hex `str` |
| `#118` | `crypto.random_bytes` | `crypto.random_bytes n` | OS-CSPRNG `bytes` buffer of length `n` |
| `#119` | `crypto.eq` | `crypto.eq a b` | Constant-time equality comparison across `str` and/or `bytes` |
| `#120` | `set` | `set()` / `set iterable` | Construct empty or populated hash `set` (`T:11`) from `list`, `set`, `dict` keys, `str` chars, or `bytes` |
| `#121` | `set.add` | `set.add s val` | Insert `val` into `s` (`O(1)` for primitives); returns `true` if newly inserted, `false` if already present |
| `#122` | `set.del` | `set.del s val` | Remove `val` from `s`; returns `true` if removed, `false` if absent |
| `#123` | `set.union` | `set.union a b` | Return new `set` with all elements from `a` and `b` |
| `#124` | `set.inter` | `set.inter a b` | Return new `set` with elements present in both `a` and `b` |
| `#125` | `set.diff` | `set.diff a b` | Return new `set` with elements in `a` that are not in `b` |

---

## Optional Embedded SQLite (`db.*`, `T:15` = `db`)

Enabled via `--features sqlite` (or `--features full`) in the VM and `--sqlite` (or `--full`) in `prefix-compiler build`. In default zero-dependency builds, calling `db.*` raises a clean catchable fault without linking `libsqlite3`.

| Name | Signature | Behavior |
|---|---|---|
| `db.open` | `db.open path` | Open SQLite database file or `":memory:"` and return `db` (`T:15`) handle (supports `defer db.close conn` and thread-safe sharing) |
| `db.exec` | `db.exec conn sql [params]` | Execute DDL/DML/transaction statement(s) (`BEGIN`, `COMMIT`, `ROLLBACK`, `INSERT`, `UPDATE`, `DELETE`) with optional positional `[...]` or named `{...}` / `dict{...}` params; returns affected row count (`int`) |
| `db.query` | `db.query conn sql [params]` | Execute parameterized `SELECT` query; returns `list` of `rec` rows (`[{col: val, ...}]`) preserving SQLite types (`int`, `flt`, `str`, `bytes` BLOB, `none` NULL) |
| `db.close` | `db.close conn` | Explicitly close SQLite connection (idempotent; safe in `defer`) |

---

## Extended Buffer, Endian, List & Bit Helpers (`EXT_STD_INTRINSICS`, 0 new opcodes)

Resolved via the sidecar `fn` table (`#128+`) with full Tier 2 VM and Tier 3 AOT parity while preserving `VOCAB_SIZE = 4,120` and `VocabMask::BYTE_SIZE = 520`:

| Name | Signature | Behavior |
|---|---|---|
| `bytes.extend` | `bytes.extend dst src` | Append all bytes of `src` (`bytes`, `str`, or `list<int>`) into `dst` in-place (aliasing-safe) |
| `bytes.index_from` | `bytes.index_from hay needle offset` | Zero-copy search for `needle` (`bytes`, `str`, or byte `int`) in `hay` starting at `offset`; returns absolute index or `none` |
| `bytes.fill` | `bytes.fill buf val` | Fill every byte of `buf` in-place with `val` (`0..=255`) |
| `bytes.copy_into` | `bytes.copy_into dst dst_off src src_off len` | Copy `len` bytes from `src[src_off..]` into `dst[dst_off..]` in-place (supports overlapping same-buffer copy) |
| `bytes.u16_be` | `bytes.u16_be buf off` | Read unsigned 16-bit big-endian integer at byte offset `off` |
| `bytes.u32_be` | `bytes.u32_be buf off` | Read unsigned 32-bit big-endian integer at byte offset `off` |
| `bytes.u16_le` | `bytes.u16_le buf off` | Read unsigned 16-bit little-endian integer at byte offset `off` |
| `bytes.u32_le` | `bytes.u32_le buf off` | Read unsigned 32-bit little-endian integer at byte offset `off` |
| `bytes.push_u16_be` | `bytes.push_u16_be dst val` | Append low 16 bits of `val` as big-endian bytes to `dst` in-place |
| `bytes.push_u32_be` | `bytes.push_u32_be dst val` | Append low 32 bits of `val` as big-endian bytes to `dst` in-place |
| `bytes.push_u16_le` | `bytes.push_u16_le dst val` | Append low 16 bits of `val` as little-endian bytes to `dst` in-place |
| `bytes.push_u32_le` | `bytes.push_u32_le dst val` | Append low 32 bits of `val` as little-endian bytes to `dst` in-place |
| `list.fill` | `list.fill n val` | Construct an `n`-element mutable `list` initialized to `val` |
| `ushr` | `ushr x shift` | Logical unsigned 64-bit right shift (zero-filling high bits) |
| `assert` | `assert cond [msg]` | Assert `cond` is truthy; raises catchable assertion fault otherwise |
| `assert_eq` | `assert_eq actual expected [msg]` | Assert structural equality with structured diff on mismatch |
| `assert_neq` | `assert_neq actual unexpected [msg]` | Assert structural inequality |
| `zlib.compress` | `zlib.compress data [level]` | Compress `bytes`/`str` with RFC 1950 zlib framing (`level` 0..=9, default 6; 0 = stored) |
| `zlib.decompress` | `zlib.decompress data` | Decompress RFC 1950 zlib `bytes` and verify Adler-32 checksum |
| `zlib.deflate` | `zlib.deflate data [level]` | Compress `bytes`/`str` to raw RFC 1951 DEFLATE bitstream |
| `zlib.inflate` | `zlib.inflate data` | Decompress raw RFC 1951 DEFLATE bitstream |
| `zlib.gzip` | `zlib.gzip data [level]` | Compress `bytes`/`str` with RFC 1952 gzip header and CRC-32/ISIZE trailer |
| `zlib.gunzip` | `zlib.gunzip data` | Decompress RFC 1952 gzip stream (supports concatenated multi-member gzip streams) |
| `crypto.crc32` | `crypto.crc32 data` | IEEE 802.3 CRC-32 checksum of `bytes`/`str` as unsigned 32-bit `int` (`0..=0xFFFFFFFF`) |
| `crypto.adler32` | `crypto.adler32 data` | RFC 1950 Adler-32 checksum of `bytes`/`str` as unsigned 32-bit `int` (`0..=0xFFFFFFFF`) |
| `http.parse_multipart` | `http.parse_multipart content_type body` | Parse RFC 7578 `multipart/form-data` payload preserving binary part bytes (`{parts, fields, files}`) |
| `url.parse_query` | `url.parse_query query` | Parse URL query string (optional leading `?`) decoding `+` and `%XX` into `dict<str, str>` (last-value-wins) |
| `http.start` | `http.start [host] port` | Start non-blocking HTTP/1.1 server (`port == 0` binds ephemeral port) returning `{host, port, url, close}` |
| `http.close` | `http.close srv` | Gracefully shut down an `http.start` server handle (idempotent; equivalent to `srv.close()`) |
