#!/usr/bin/env python3
"""Automated compiler + VM evaluation harness for Qwen3.5-9B (base vs. LoRA) on the v0.1 DSL.

Scores every generated solution directly against the Rust `prefix-compiler` binary:
  - Compile + Grammar-Mask Verification Rate (`check`)
  - Functional Execution Pass@1 (`run` against each task's hidden test_driver)
  - Mean compiled Prefix IR token count
  - Per-category pass breakdown

Examples:
  # 1. Sanity-check the eval suite against ground-truth solutions (works anywhere, no GPU):
  python3 training/eval_model.py --backend gold

  # 2. Evaluate a local MLX model (base or fine-tuned) on your MacBook Pro:
  python3 training/eval_model.py --backend mlx --model mlx-community/Qwen3.5-9B-4bit --limit 50
  python3 training/eval_model.py --backend mlx --model mlx-community/Qwen3.5-9B-4bit \
      --adapter-path training/adapters/qwen35-9b-plang --limit 50

  # 3. Evaluate via an OpenAI-compatible local server (mlx_lm.server, Ollama, LM Studio):
  python3 training/eval_model.py --backend openai --base-url http://127.0.0.1:8080/v1 \
      --model mlx-community/Qwen3.5-9B-4bit --limit 50
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

SYSTEM_PROMPT = (
    "You are an expert programmer in the v0.1 Prefix DSL (indentation-based English DSL). "
    "Output ONLY valid v0.1 DSL code with no markdown fences or explanation.\n"
    "Core rules: indentation blocks (2 spaces); `use mod` / `pub fn` / `pub type` for modules; `fn name p0 p1` for functions; `fn x -> expr` for closures; "
    "`x = val` binds/reassigns; `+=` etc. mutate; `ret expr` returns early; `if`/`elif`/`else`, `match x` (`pat -> expr`), "
    "`for x in iter`, `while cond`, `try`/`catch e`/`fail`, `defer`; `say raw text` and `out expr`; "
    "arithmetic `+ - * / // % ** -` is strictly numeric; string interpolation `\"$a\"` / `\"${a + b}\"`; "
    "lists `[a b]`, records `{a: 1 b}`, dicts `dict{\"k\": v}`, ranges `0..n`, slices `xs[a..b]`, `len xs`, `x in xs`, `xs.push v`, `obj?.k`, `a ?? b`; "
    "pipes `xs | keep it > 0 | map it * 2 | find it.id == id | fold 0 fn a b -> a + b | sort | uniq | take n | drop n | concat ys | rev | zip ys | enum | sum`; "
    "records/dicts `keys`, `vals`, `copy`, `merge`; "
    "strings `split`, `join`, `trim`, `lower`, `upper`, `replace`, `starts`, `ends`, `index`, `repeat`; "
    "http routes `get \"/path/:id:int\" req`, `post \"/path\" {name: str} req`, `http.send 200 body`, `http.err 400 \"msg\"`; "
    "json `json.parse`, `json.dump`; math/conversions `int`, `float`, `str`, `bool`, `abs`, `min`, `max`, `round`, `floor`, `ceil`, `sqrt`, `clamp`."
)


def strip_code_fences(text: str) -> str:
    """Strip optional thinking tags or markdown fences if a base model emits them."""
    # Strip <think>...</think> blocks if Qwen reasoning mode is active
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"```[a-zA-Z0-9_-]*\n(.*?)```", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


def find_compiler_bin(root: Path) -> Path:
    for rel in ("target/release/prefix-compiler", "target/debug/prefix-compiler"):
        p = root / rel
        if p.exists():
            return p
    raise FileNotFoundError(
        "prefix-compiler binary not found. Run `cargo build --release` first."
    )


def verify_and_run_solution(
    compiler_bin: Path, code: str, test_driver: str, expected_stdout: list[str]
) -> tuple[bool, bool, int, str]:
    """Returns (compiled_ok, vm_passed, ir_tokens, error_msg)."""
    with tempfile.TemporaryDirectory() as tmp:
        sol_path = Path(tmp) / "solution.plang"
        sol_path.write_text(code, encoding="utf-8")

        chk = subprocess.run(
            [str(compiler_bin), "check", str(sol_path)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if chk.returncode != 0:
            err = (chk.stderr or chk.stdout).strip().splitlines()[0] if (chk.stderr or chk.stdout) else "compile error"
            return False, False, 0, err

        m = re.search(r"\((\d+) tokens verified\)", chk.stdout)
        ir_tokens = int(m.group(1)) if m else 0

        full_path = Path(tmp) / "test_run.plang"
        full_path.write_text(f"{code}\n{test_driver}\n", encoding="utf-8")
        run = subprocess.run(
            [str(compiler_bin), "run", str(full_path)],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if run.returncode != 0:
            err = (run.stderr or run.stdout).strip().splitlines()[0] if (run.stderr or run.stdout) else "runtime error"
            return True, False, ir_tokens, f"runtime: {err}"

        actual = run.stdout.splitlines()
        if actual == expected_stdout:
            return True, True, ir_tokens, ""
        return True, False, ir_tokens, f"output mismatch: got {actual!r}, expected {expected_stdout!r}"


def make_generator(args: argparse.Namespace):
    if args.backend == "gold":
        return lambda row: row["dsl"]

    if args.backend == "openai":
        url = args.base_url.rstrip("/") + "/chat/completions"

        def gen_openai(row: dict) -> str:
            payload = {
                "model": args.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": row["prompt"]},
                ],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return strip_code_fences(data["choices"][0]["message"]["content"])

        return gen_openai

    if args.backend == "mlx":
        from mlx_lm import generate, load  # type: ignore

        model, tokenizer = load(args.model, adapter_path=args.adapter_path)

        def gen_mlx(row: dict) -> str:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": row["prompt"]},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            out = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=args.max_tokens,
                verbose=False,
            )
            return strip_code_fences(out)

        return gen_mlx

    raise ValueError(f"unsupported backend: {args.backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLM outputs against the Rust v0.1 compiler + VM.")
    parser.add_argument("--eval-file", default="training/data/eval_suite.jsonl")
    parser.add_argument("--backend", choices=["gold", "mlx", "openai"], default="gold")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-9B-4bit")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--limit", type=int, default=0, help="0 = evaluate all tasks")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    compiler_bin = find_compiler_bin(root)
    eval_path = root / args.eval_file
    if not eval_path.exists():
        print(f"Eval file not found: {eval_path}. Run gen_dataset first.", file=sys.stderr)
        sys.exit(1)

    rows = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    generate_fn = make_generator(args)

    total = len(rows)
    compiled = 0
    passed = 0
    total_ir_tokens = 0
    cat_total: dict[str, int] = collections.Counter()
    cat_pass: dict[str, int] = collections.Counter()
    sample_failures: list[tuple[str, str]] = []

    t0 = time.time()
    for idx, row in enumerate(rows, 1):
        cat = row["category"]
        cat_total[cat] += 1
        code = generate_fn(row)
        ok_compile, ok_run, ir_toks, err = verify_and_run_solution(
            compiler_bin, code, row["test_driver"], row["expected_stdout"]
        )
        if ok_compile:
            compiled += 1
            total_ir_tokens += ir_toks
        if ok_run:
            passed += 1
            cat_pass[cat] += 1
        elif len(sample_failures) < 5:
            sample_failures.append((cat, err))

        if idx % 25 == 0 or idx == total:
            print(
                f"  [{idx:4d}/{total}] compile={100*compiled/idx:5.1f}%  pass@1={100*passed/idx:5.1f}%",
                flush=True,
            )

    dt = time.time() - t0
    print("\n=== Evaluation Summary ===")
    print(f"Backend:            {args.backend} ({args.model if args.backend != 'gold' else 'ground-truth'})")
    if args.adapter_path:
        print(f"Adapter:            {args.adapter_path}")
    print(f"Tasks evaluated:    {total} in {dt:.2f}s")
    print(f"Compile+Verify:     {compiled}/{total} ({100.0 * compiled / total:.1f}%)")
    print(f"VM Test Pass@1:     {passed}/{total} ({100.0 * passed / total:.1f}%)")
    if compiled > 0:
        print(f"Mean IR tokens:     {total_ir_tokens / compiled:.1f}")

    print("\nPer-category Pass@1:")
    for cat in sorted(cat_total):
        c_tot = cat_total[cat]
        c_ok = cat_pass[cat]
        print(f"  {cat:<14} {c_ok:3d}/{c_tot:<3d} ({100.0 * c_ok / c_tot:5.1f}%)")

    if sample_failures:
        print("\nFirst failure samples:")
        for cat, err in sample_failures:
            print(f"  [{cat}] {err}")

    if args.backend == "gold" and passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
