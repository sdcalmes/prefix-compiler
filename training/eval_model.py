#!/usr/bin/env python3
"""Automated compiler + VM evaluation harness for Qwen3.5-4B/9B (base vs. LoRA) on the v0.1 DSL.

Scores every generated solution directly against the Rust `prefix-compiler` binary:
  - Compile + Grammar-Mask Verification Rate (`check`)
  - Functional Execution Pass@1 (`run` against each task's hidden test_driver, with automatic
    local loopback HTTP mock server for `http.fetch` tasks)
  - Mean compiled Prefix IR token count
  - Per-difficulty (`easy`/`medium`/`hard`), per-task-type, and per-category pass breakdown

Examples:
  # 1. Sanity-check the eval suite against ground-truth solutions (works anywhere, no GPU):
  python3 training/eval_model.py --backend gold
  python3 training/eval_model.py --backend gold --eval-file training/data/eval_hard.jsonl

  # 2. Evaluate base Qwen3.5-4B (use --no-thinking to avoid burning tokens on CoT):
  python3 training/eval_model.py --backend mlx --model mlx-community/Qwen3.5-4B-MLX-4bit \
      --no-thinking --limit 43

  # 3. Evaluate fine-tuned LoRA adapter (default template matches mlx-lm ChatDataset training):
  python3 training/eval_model.py --backend mlx --model mlx-community/Qwen3.5-4B-MLX-4bit \
      --adapter-path training/adapters/qwen35-4b-plang

  # 4. Evaluate via an OpenAI-compatible local server (mlx_lm.server, Ollama, LM Studio):
  python3 training/eval_model.py --backend openai --base-url http://127.0.0.1:8080/v1 \
      --model mlx-community/Qwen3.5-4B-MLX-4bit --no-thinking --limit 43
"""

from __future__ import annotations

import argparse
import collections
import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

SYSTEM_PROMPT = (
    "You are an expert programmer in the v0.1 Prefix DSL (indentation-based English DSL). "
    "Output ONLY valid v0.1 DSL code with no markdown fences or explanation.\n"
    "Core rules: indentation blocks (2 spaces); `use mod` / `const K = expr` / `pub const K = expr` / `pub fn` / `pub type` for modules (module `const` bindings are immutable and evaluated once at startup); `fn name p0 p1` for functions; `fn x -> expr` or `fn -> expr` for closures; "
    "`x = val` binds/reassigns; `+=` `-=` `*=` mutate; `ret expr` returns early; `if`/`elif`/`else`, `match x` (`pat -> expr`), "
    "`for x in iter` / `for _ in 0..n`, `while cond`, `break`, `continue`, `try`/`catch e`/`fail`, `defer` (LIFO cleanup); `say raw text` and `out expr`; "
    "numbers support hex `0xFF`, binary `0b1010_0101`, and `_` separators `1_000_000`; arithmetic `+ - * / // % ** -` is strictly numeric; bitwise `band`, `bor`, `bxor`, `bnot`, `shl`, `shr`, `ushr x n` (unsigned logical right shift); string interpolation `\"$a\"` / `\"${a + b}\"`; "
    "lists `[a b]` (comma-separate closure elements `[fn -> e1, fn -> e2]`, `list.fill n val`), records `{a: 1 b}` (and `{buf: bytes.new 0}`), dicts `dict{\"k\": v}`, sets `set()` / `set xs` (`set` type: `set.add`, `set.del`, `set.union`, `set.inter`, `set.diff`), ranges `0..n`, slices `xs[a..b]`, `len xs`, `x in xs`, `xs.push v`, `pop xs` / `xs.pop()`, `del col k`, `obj?.k`, `a ?? b`; "
    "pipes `xs | keep it > 0 | map it * 2 | find it.id == id | fold 0 fn a b -> a + b | any it > 0 | all it > 0 | sort | group it.k | uniq | take n | drop n | concat ys | rev | zip ys | enum | sum`; "
    "records/dicts `keys`, `vals`, `copy`, `merge`; "
    "strings `split`, `join`, `trim`, `lower`, `upper`, `replace`, `starts`, `ends`, `index`, `repeat`, `chr`, `ord`, `str.lines`, `url.encode`, `url.decode`, `url.parse_query`; "
    "bytes (`bytes` type): `bytes.new`, `bytes.from_str`, `bytes.to_str`, `bytes.b64_enc`, `bytes.b64_dec`, `bytes.hex_enc`, `bytes.hex_dec`, `bytes.extend`, `bytes.index_from`, `bytes.fill`, `bytes.copy_into`, `bytes.u16_be`, `bytes.u32_be`, `bytes.u16_le`, `bytes.u32_le`, `bytes.push_u16_be`, `bytes.push_u32_be`, `bytes.push_u16_le`, `bytes.push_u32_le`; "
    "compression: `zlib.compress`, `zlib.decompress`, `zlib.deflate`, `zlib.inflate`, `zlib.gzip`, `zlib.gunzip`; "
    "crypto: `crypto.sha256`, `crypto.hmac_sha256`, `crypto.random_bytes`, `crypto.eq`, `crypto.crc32`, `crypto.adler32`; "
    "fs/cli/proc: `fs.read`, `fs.write`, `fs.read_bytes`, `fs.write_bytes`, `fs.exists`, `fs.list`, `fs.remove`, `fs.mkdir`, `fs.stat`, `io.stdin`, `io.read_line`, `proc.run`, `proc.exit`; "
    "http routes `get \"/path/:id:int\" req`, `post`/`put`/`patch`/`del`, `http.use fn req next -> ...`, `http.start [host] port` (`{host port url close}`), `http.close srv`, `http.send 200 body [headers]`, `http.err 400 \"msg\"`, `http.parse_multipart ct body` (`req.method`, `req.headers`, `req.query`, `req.query_params`, `req.bytes`, `req.multipart`); "
    "http client `http.fetch url` / `http.fetch url {method: \"POST\" headers: dict{\"X-Token\": tok} json: body timeout_ms: 2000}` returning `{status ok headers body bytes json}`; "
    "raw tcp: `net.tcp_listen host port`, `net.tcp_accept srv [timeout_ms]`, `net.tcp_connect host port [timeout_ms]`, `net.read sock max_bytes [timeout_ms]`, `net.write sock data`, `net.close handle`; "
    "regex (`regex` type): `re.compile pat`, `re.match pat_or_re text`, `re.find pat_or_re text` (`{text start end groups}`), `re.find_all pat_or_re text`, `re.replace pat_or_re text repl`; "
    "concurrency: `task.all`, `task.race`, `task.timeout ms fn -> ...`, `chan.new`/`chan.send`/`chan.recv`/`chan.close` (`chan` type), `atom.new`/`atom.get`/`atom.set`/`atom.swap` (`atom` type); "
    "json `json.parse`, `json.dump`; env/time `env.get`, `env.args`, `time.now`, `time.sleep`, `time.fmt`; "
    "math/conversions `int`, `float`, `str`, `bool`, `type`, `abs`, `min`, `max`, `round`, `floor`, `ceil`, `sqrt`, `clamp`, `sin`, `cos`, `atan2`, `log`, `exp`, `rand`.\n"
    "Multi-file projects: use `# === file: <name>.plang ===` headers to separate files, export cross-module APIs with `pub fn` / `pub type` / `pub const`, keep internal helpers/tables private (`fn` / `const`), and import via `use <mod>` + `<mod>.<sym>`."
)


class _MockHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # silence stderr logs
        return

    def _send_json(self, code: int, payload: str) -> None:
        raw = payload.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path.startswith("/item/"):
            try:
                item_id = int(self.path[len("/item/") :])
            except ValueError:
                item_id = 0
            score = item_id * 10 + 5
            self._send_json(200, json.dumps({"id": item_id, "name": f"item_{item_id}", "score": score}))
        elif self.path.startswith("/status/"):
            try:
                code = int(self.path[len("/status/") :])
            except ValueError:
                code = 404
            self._send_json(code, json.dumps({"code": code}))
        else:
            self._send_json(404, json.dumps({"error": "not found"}))

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        if self.path == "/echo":
            token = self.headers.get("X-Token", "")
            try:
                received = json.loads(body)
            except json.JSONDecodeError:
                received = {}
            self._send_json(201, json.dumps({"token": token, "received": received}))
        else:
            self._send_json(404, json.dumps({"error": "not found"}))


class MockHttpServer:
    def __init__(self) -> None:
        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        port = self._srv.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def strip_code_fences(text: str) -> str:
    """Strip Qwen3.5 thinking blocks (full or prompt-prefilled) and markdown fences."""
    # Qwen3.5's default chat template appends `<think>\n` to the prompt, so the model's
    # completion begins inside the thinking block and only emits the closing `</think>`.
    # Taking everything after the last `</think>` handles both `<think>...</think>code`
    # and prompt-prefilled `...</think>code` (including empty `\n</think>\n\n` from LoRA).
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    # Also strip any unclosed `<think>...` block if generation hit max_tokens mid-thought.
    text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```[a-zA-Z0-9_-]*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip() + "\n"
    if text.startswith("```"):
        lines = text.splitlines()
        return "\n".join(lines[1:]).strip() + "\n"
    return text.strip() + "\n"


def parse_multi_file_blocks(code: str, default_entry: str = "main.plang") -> dict[str, str]:
    """Unpack `# === file: <name>.plang ===` blocks into a `{filename: content}` map."""
    files: dict[str, str] = {}
    cur_name: str | None = None
    cur_lines: list[str] = []
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("# === file:") and s.endswith("==="):
            if cur_name is not None:
                files[cur_name] = "\n".join(cur_lines).rstrip() + "\n"
                cur_lines = []
            raw_name = s[len("# === file:") : -len("===")].strip()
            # Keep safe basename only (prevent directory traversal or empty/dot paths)
            safe_name = Path(raw_name).name if raw_name else ""
            if safe_name and safe_name not in (".", "..") and "\x00" not in safe_name:
                cur_name = safe_name
            else:
                cur_name = None
            continue
        if cur_name is not None:
            cur_lines.append(line)
    if cur_name is not None:
        files[cur_name] = "\n".join(cur_lines).rstrip() + "\n"
    if not files:
        files[default_entry] = code
    return files


def find_compiler_bin(root: Path) -> Path:
    for rel in ("target/release/prefix-compiler", "target/debug/prefix-compiler"):
        p = root / rel
        if p.exists():
            return p
    raise FileNotFoundError(
        "prefix-compiler binary not found. Run `cargo build --release` first."
    )


def verify_and_run_solution(
    compiler_bin: Path,
    code: str,
    test_driver: str,
    expected_stdout: list[str],
    extra_env: dict[str, str] | None = None,
    context_files: dict[str, str] | None = None,
    entry_file: str = "main.plang",
    min_files: int = 1,
) -> tuple[bool, bool, int, str]:
    """Returns (compiled_ok, vm_passed, ir_tokens, error_msg)."""
    run_env = os.environ.copy()
    if extra_env:
        run_env.update(extra_env)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        if context_files:
            for fname, fbody in context_files.items():
                (tmp_path / Path(fname).name).write_text(fbody, encoding="utf-8")

        unpacked = parse_multi_file_blocks(code, default_entry=entry_file)
        if len(unpacked) < min_files:
            return (
                False,
                False,
                0,
                f"multi-file separation violation: expected >= {min_files} files, got {len(unpacked)}",
            )

        for fname, fbody in unpacked.items():
            try:
                (tmp_path / fname).write_text(fbody, encoding="utf-8")
            except OSError as exc:
                return False, False, 0, f"invalid filename `{fname}`: {exc}"

        entry_path = tmp_path / entry_file
        if not entry_path.exists():
            return False, False, 0, f"missing entry file `{entry_file}`"

        try:
            chk = subprocess.run(
                [str(compiler_bin), "check", str(entry_path)],
                capture_output=True,
                text=True,
                timeout=5,
                env=run_env,
            )
        except subprocess.TimeoutExpired:
            return False, False, 0, "compile timeout (>5s)"

        if chk.returncode != 0:
            err = (
                (chk.stderr or chk.stdout).strip().splitlines()[0]
                if (chk.stderr or chk.stdout)
                else "compile error"
            )
            return False, False, 0, err

        m = re.search(r"\((\d+) tokens verified\)", chk.stdout)
        ir_tokens = int(m.group(1)) if m else 0

        entry_orig = entry_path.read_text(encoding="utf-8")
        entry_path.write_text(f"{entry_orig}\n{test_driver}\n", encoding="utf-8")
        try:
            run = subprocess.run(
                [str(compiler_bin), "run", str(entry_path)],
                capture_output=True,
                text=True,
                timeout=10,
                env=run_env,
            )
        except subprocess.TimeoutExpired:
            return True, False, ir_tokens, "runtime: timeout (>10s)"

        if run.returncode != 0:
            err = (
                (run.stderr or run.stdout).strip().splitlines()[0]
                if (run.stderr or run.stdout)
                else "runtime error"
            )
            return True, False, ir_tokens, f"runtime: {err}"

        actual = run.stdout.splitlines()
        if actual == expected_stdout:
            return True, True, ir_tokens, ""
        return (
            True,
            False,
            ir_tokens,
            f"output mismatch: got {actual!r}, expected {expected_stdout!r}",
        )


def make_generator(args: argparse.Namespace):
    if args.backend == "gold":
        return lambda row: row["dsl"]

    if args.backend == "openai":
        url = args.base_url.rstrip("/") + "/chat/completions"
        api_key = args.api_key or os.environ.get("OPENAI_API_KEY")

        def gen_openai(row: dict) -> str:
            payload: dict = {
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": row["prompt"]},
                ],
            }
            if args.no_thinking:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"].get("content") or ""
            return strip_code_fences(content)

        return gen_openai

    if args.backend == "mlx":
        from mlx_lm import generate, load  # type: ignore

        try:
            from mlx_lm.sample_utils import make_sampler  # type: ignore

            sampler = make_sampler(temp=args.temperature)
        except ImportError:
            sampler = None

        model, tokenizer = load(args.model, adapter_path=args.adapter_path)

        def gen_mlx(row: dict) -> str:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["prompt"]},
            ]
            template_kwargs: dict = {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            if args.no_thinking:
                template_kwargs["enable_thinking"] = False
            try:
                prompt = tokenizer.apply_chat_template(messages, **template_kwargs)
            except TypeError:
                template_kwargs.pop("enable_thinking", None)
                prompt = tokenizer.apply_chat_template(messages, **template_kwargs)

            gen_kwargs: dict = {
                "prompt": prompt,
                "max_tokens": args.max_tokens,
                "verbose": False,
            }
            if sampler is not None:
                gen_kwargs["sampler"] = sampler
            out = generate(model, tokenizer, **gen_kwargs)
            return strip_code_fences(out)

        return gen_mlx

    raise ValueError(f"unsupported backend: {args.backend}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate LLM outputs against the Rust v0.1 compiler + VM."
    )
    parser.add_argument("--eval-file", default="training/data/eval_suite.jsonl")
    parser.add_argument("--backend", choices=["gold", "mlx", "openai"], default="gold")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-4B-MLX-4bit")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Pass enable_thinking=False to chat template (recommended for base Qwen3.5; omit for mlx-lm LoRA adapters trained with default ChatDataset)",
    )
    parser.add_argument(
        "--save-results",
        default=None,
        help="Optional path to write per-task evaluation results as JSONL",
    )
    parser.add_argument("--limit", type=int, default=0, help="0 = evaluate all tasks")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    compiler_bin = find_compiler_bin(root)
    eval_path = Path(args.eval_file)
    if not eval_path.is_absolute():
        eval_path = root / eval_path
    if not eval_path.exists():
        print(f"Eval file not found: {eval_path}. Run gen_dataset first.", file=sys.stderr)
        sys.exit(1)

    rows = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        rows = rows[: args.limit]

    needs_mock = any("MOCK_URL" in row.get("test_driver", "") for row in rows)
    mock_srv = MockHttpServer() if needs_mock else None
    extra_env = {"MOCK_URL": mock_srv.base_url} if mock_srv else None

    results_fp = None
    if args.save_results:
        out_p = Path(args.save_results)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        results_fp = out_p.open("w", encoding="utf-8")

    try:
        generate_fn = make_generator(args)

        total = len(rows)
        compiled = 0
        passed = 0
        total_ir_tokens = 0
        cat_total: dict[str, int] = collections.Counter()
        cat_pass: dict[str, int] = collections.Counter()
        diff_total: dict[str, int] = collections.Counter()
        diff_pass: dict[str, int] = collections.Counter()
        type_total: dict[str, int] = collections.Counter()
        type_pass: dict[str, int] = collections.Counter()
        sample_failures: list[tuple[str, str]] = []

        t0 = time.time()
        for idx, row in enumerate(rows, 1):
            cat = row["category"]
            diff = row.get("difficulty", "unknown")
            ttype = row.get("task_type", "generate")
            cat_total[cat] += 1
            diff_total[diff] += 1
            type_total[ttype] += 1

            code = generate_fn(row)
            ok_compile, ok_run, ir_toks, err = verify_and_run_solution(
                compiler_bin,
                code,
                row["test_driver"],
                row["expected_stdout"],
                extra_env=extra_env,
                context_files=row.get("context_files") or None,
                entry_file=row.get("entry_file", "main.plang"),
                min_files=int(row.get("min_files", 1)),
            )
            if ok_compile:
                compiled += 1
                total_ir_tokens += ir_toks
            if ok_run:
                passed += 1
                cat_pass[cat] += 1
                diff_pass[diff] += 1
                type_pass[ttype] += 1
            elif len(sample_failures) < 10:
                sample_failures.append((cat, err))

            if results_fp is not None:
                results_fp.write(
                    json.dumps(
                        {
                            "idx": idx,
                            "category": cat,
                            "difficulty": diff,
                            "task_type": ttype,
                            "compiled": ok_compile,
                            "passed": ok_run,
                            "ir_tokens": ir_toks,
                            "error": err,
                            "generated": code,
                        }
                    )
                    + "\n"
                )
                results_fp.flush()

            if idx % 25 == 0 or idx == total:
                print(
                    f"  [{idx:4d}/{total}] compile={100*compiled/idx:5.1f}%  pass@1={100*passed/idx:5.1f}%",
                    flush=True,
                )

        dt = time.time() - t0
        print("\n=== Evaluation Summary ===")
        print(
            f"Backend:            {args.backend} ({args.model if args.backend != 'gold' else 'ground-truth'})"
        )
        if args.adapter_path:
            print(f"Adapter:            {args.adapter_path}")
        if args.backend != "gold":
            print(f"Thinking mode:      {'off (--no-thinking)' if args.no_thinking else 'template default'}")
            print(f"Temperature:        {args.temperature}")
        print(f"Eval file:          {args.eval_file}")
        print(f"Tasks evaluated:    {total} in {dt:.2f}s")
        print(f"Compile+Verify:     {compiled}/{total} ({100.0 * compiled / total:.1f}%)")
        print(f"VM Test Pass@1:     {passed}/{total} ({100.0 * passed / total:.1f}%)")
        if compiled > 0:
            print(f"Mean IR tokens:     {total_ir_tokens / compiled:.1f}")

        print("\nBy difficulty:")
        for d in ("easy", "medium", "hard"):
            if d in diff_total:
                c_tot = diff_total[d]
                c_ok = diff_pass[d]
                print(f"  {d:<14} {c_ok:3d}/{c_tot:<3d} ({100.0 * c_ok / c_tot:5.1f}%)")

        print("\nBy task format:")
        for t in sorted(type_total):
            c_tot = type_total[t]
            c_ok = type_pass[t]
            print(f"  {t:<14} {c_ok:3d}/{c_tot:<3d} ({100.0 * c_ok / c_tot:5.1f}%)")

        print("\nPer-category Pass@1:")
        for cat in sorted(cat_total):
            c_tot = cat_total[cat]
            c_ok = cat_pass[cat]
            print(f"  {cat:<28} {c_ok:3d}/{c_tot:<3d} ({100.0 * c_ok / c_tot:5.1f}%)")

        if sample_failures:
            print("\nFirst failure samples:")
            for cat, err in sample_failures:
                print(f"  [{cat}] {err}")

        if args.backend == "gold" and passed != total:
            sys.exit(1)
    finally:
        if results_fp is not None:
            results_fp.close()
        if mock_srv:
            mock_srv.close()


if __name__ == "__main__":
    main()
