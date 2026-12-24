#!/usr/bin/env python3
"""Head-to-head comparison: MiniDocDB in v0.1 Prefix DSL/VM vs. Python 3 stdlib."""

from __future__ import annotations

import json
import math
import os
import py_compile
import socket
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def estimate_bpe_tokens(src: str) -> int:
    """Same calibrated cl100k_base-style code BPE estimator used in examples/experiment.rs."""
    b = src.encode("utf-8")
    i = 0
    count = 0
    n = len(b)
    pairs = {
        b"==", b"!=", b"<=", b">=", b"->", b"=>", b"::", b"+=",
        b"-=", b"??", b"?.", b"..", b"&&", b"||", b"//", b"**",
    }
    while i < n:
        c = b[i]
        if c == 10:  # \n
            count += 1
            i += 1
            spaces = 0
            while i < n and b[i] == 32:
                spaces += 1
                i += 1
            if spaces > 0:
                count += (spaces + 3) // 4
        elif c in (32, 9, 13):
            i += 1
        elif (65 <= c <= 90) or (97 <= c <= 122) or c == 95:
            start = i
            i += 1
            while i < n and (
                (65 <= b[i] <= 90)
                or (97 <= b[i] <= 122)
                or (48 <= b[i] <= 57)
                or b[i] == 95
            ):
                i += 1
            word = src[start:i]
            pieces = sum((len(p) + 7) // 8 for p in word.split("_") if p)
            count += max(1, pieces) + word.count("_") // 2
        elif 48 <= c <= 57:
            start = i
            while i < n and 48 <= b[i] <= 57:
                i += 1
            count += (i - start + 2) // 3
        else:
            if i + 1 < n and b[i : i + 2] in pairs:
                count += 1
                i += 2
            else:
                count += 1
                i += 1
    return count


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_req(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict, float]:
    raw_body = b""
    headers = f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
    if body is not None:
        raw_body = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers += f"Content-Type: application/json\r\nContent-Length: {len(raw_body)}\r\n"
    payload = (headers + "\r\n").encode("utf-8") + raw_body

    t0 = time.perf_counter()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(payload)
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    resp = b"".join(chunks).decode("utf-8")
    head, _, body_txt = resp.partition("\r\n\r\n")
    status = int(head.splitlines()[0].split()[1])
    return status, json.loads(body_txt), dt_ms


def read_rss_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except Exception:
        pass
    return 0


def wait_ready(port: int, proc: subprocess.Popen, t_start: float) -> float:
    deadline = time.perf_counter() + 10.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early: {proc.stderr.read().decode()}")
        try:
            st, _, _ = http_req(port, "GET", "/health")
            if st == 200:
                return (time.perf_counter() - t_start) * 1000.0
        except OSError:
            time.sleep(0.002)
    raise TimeoutError("server failed to start")


def bench_server(label: str, cmd: list[str], db_path: str) -> dict:
    if os.path.exists(db_path):
        os.remove(db_path)
    port = free_port()
    env = os.environ.copy()
    env["DB_PATH"] = db_path
    env["PORT"] = str(port)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        startup_ms = wait_ready(port, proc, t0)

        # Seed 40 documents (persisted to disk)
        insert_lat = []
        for i in range(40):
            role = ["admin", "eng", "ops", "pm"][i % 4]
            st, doc, dt = http_req(
                port,
                "POST",
                "/col/users",
                {"data": {"name": f"user_{i}", "role": role, "score": 50 + (i * 7) % 50}},
            )
            assert st == 201 and doc["id"] == i + 1
            insert_lat.append(dt)

        # 100 indexed point lookups
        get_lat = []
        for i in range(100):
            uid = (i % 40) + 1
            st, doc, dt = http_req(port, "GET", f"/col/users/{uid}")
            assert st == 200 and doc["id"] == uid
            get_lat.append(dt)

        # 50 filtered + sorted + paginated queries
        query_lat = []
        for _ in range(50):
            st, res, dt = http_req(
                port,
                "POST",
                "/col/users/query",
                {
                    "where": [{"field": "score", "op": "gte", "value": 70}],
                    "sort_by": "score",
                    "order": "desc",
                    "offset": 0,
                    "limit": 10,
                },
            )
            assert st == 200 and res["count"] == 10
            query_lat.append(dt)

        # 50 grouped metric aggregations
        agg_lat = []
        for _ in range(50):
            st, res, dt = http_req(
                port,
                "POST",
                "/col/users/aggregate",
                {"group_by": "role", "metric": "score"},
            )
            assert st == 200 and len(res["groups"]) == 4
            agg_lat.append(dt)

        # 10 transactional batch rollbacks (verifies rollback works identically)
        for _ in range(10):
            st, res, _ = http_req(
                port,
                "POST",
                "/admin/batch",
                {
                    "ops": [
                        {"op": "insert", "col": "users", "data": {"name": "ghost", "role": "eng", "score": 1}},
                        {"op": "delete", "col": "users", "id": 99999},
                    ]
                },
            )
            assert st == 400 and "rolled back" in res["error"]

        rss_mb = read_rss_kb(proc.pid) / 1024.0
        all_lat = insert_lat + get_lat + query_lat + agg_lat
        total_s = sum(all_lat) / 1000.0
        all_sorted = sorted(all_lat)
        return {
            "label": label,
            "startup_ms": startup_ms,
            "rss_mb": rss_mb,
            "rps": len(all_lat) / total_s,
            "insert_p50": statistics.median(insert_lat),
            "get_p50": statistics.median(get_lat),
            "query_p50": statistics.median(query_lat),
            "agg_p50": statistics.median(agg_lat),
            "overall_p50": statistics.median(all_lat),
            "overall_p95": all_sorted[int(len(all_sorted) * 0.95)],
        }
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        if os.path.exists(db_path):
            os.remove(db_path)


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    plang_path = root / "examples/docdb/docdb.plang"
    py_path = root / "examples/docdb/docdb.py"
    rs_path = root / "examples/docdb_native.rs"
    compiler_bin = root / "target/release/prefix-compiler"
    rust_bin = root / "target/release/examples/docdb_native"

    plang_src = plang_path.read_text(encoding="utf-8")
    py_src = py_path.read_text(encoding="utf-8")
    rs_src = rs_path.read_text(encoding="utf-8")
    # Also isolate the non-JSON core logic in Rust (fair proxy for using `serde_json`)
    rs_core_src = rs_src.split("// MiniDocDB Core Storage", 1)[1]

    with tempfile.TemporaryDirectory() as tmp:
        plbc_path = Path(tmp) / "docdb.plbc"
        aot_bin = Path(tmp) / "docdb_aot"
        pyc_path = Path(tmp) / "docdb.pyc"
        t_plang_c = time.perf_counter()
        subprocess.run(
            [str(compiler_bin), "compile", str(plang_path), "-o", str(plbc_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        plang_compile_ms = (time.perf_counter() - t_plang_c) * 1000.0
        t_aot_c = time.perf_counter()
        subprocess.run(
            [str(compiler_bin), "build", str(plbc_path), "-o", str(aot_bin)],
            capture_output=True,
            text=True,
            check=True,
        )
        aot_compile_ms = (time.perf_counter() - t_aot_c) * 1000.0
        py_compile.compile(str(py_path), cfile=str(pyc_path), doraise=True)

        # Compute exact masked bit budget via trace-mask
        tm = subprocess.run(
            [str(compiler_bin), "trace-mask", str(plang_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        ir_tokens = 0
        ir_bits = 0.0
        for line in tm.stdout.splitlines():
            if "allowed=" in line:
                ir_tokens += 1
                allowed = int(line.split("allowed=")[1].split("/")[0].strip())
                ir_bits += math.log2(max(1, allowed))

        plbc_bytes = plbc_path.stat().st_size
        aot_bytes = aot_bin.stat().st_size
        pyc_bytes = pyc_path.stat().st_size
        rs_bin_bytes = rust_bin.stat().st_size if rust_bin.exists() else 0

        dsl_bpe = estimate_bpe_tokens(plang_src)
        py_bpe = estimate_bpe_tokens(py_src)
        rs_bpe = estimate_bpe_tokens(rs_src)
        rs_core_bpe = estimate_bpe_tokens(rs_core_src)

        bits_per_128k = math.log2(128_000)
        py_bits = py_bpe * bits_per_128k
        rs_bits = rs_bpe * bits_per_128k
        rs_core_bits = rs_core_bpe * bits_per_128k

        print("=== 1. CODE SIZE, TOKENS, ARTIFACT & INFORMATION BUDGET ===")
        print(f"  v0.1 Prefix IR:        {ir_tokens:>5} IR tok | {plbc_bytes:>7,} B (.plbc) | {ir_bits:>9,.0f} masked bits ({ir_bits/ir_tokens:.2f} b/tok) | compile {plang_compile_ms:.1f}ms")
        print(f"  v0.1 AOT Native ELF:   {ir_tokens:>5} IR tok | {aot_bytes:>7,} B (ELF)   | build {aot_compile_ms/1000.0:.2f}s (from .plbc via rustc -O)")
        print(f"  v0.1 English DSL:      {len(plang_src.splitlines()):>5} lines  | {len(plang_src):>7,} B src   | ~{dsl_bpe:>5} BPE tok")
        print(f"  Python 3.12 stdlib:    {len(py_src.splitlines()):>5} lines  | {len(py_src):>7,} B src   | ~{py_bpe:>5} BPE tok | {pyc_bytes:>7,} B (.pyc) | {py_bits:>9,.0f} bits")
        print(f"  Rust (core, no JSON):  {len(rs_core_src.splitlines()):>5} lines  | {len(rs_core_src):>7,} B src   | ~{rs_core_bpe:>5} BPE tok | {rs_bin_bytes:>7,} B (ELF)  | {rs_core_bits:>9,.0f} bits")
        print(f"  Rust (full stdlib):    {len(rs_src.splitlines()):>5} lines  | {len(rs_src):>7,} B src   | ~{rs_bpe:>5} BPE tok | {rs_bin_bytes:>7,} B (ELF)  | {rs_bits:>9,.0f} bits")
        print(
            f"\n  v0.1 IR vs Rust (core): {rs_core_bpe/ir_tokens:.2f}x fewer tokens | {rs_core_bits/ir_bits:.2f}x fewer bits | {rs_bin_bytes/plbc_bytes:.0f}x smaller artifact"
        )
        print(
            f"  v0.1 IR vs Rust (full): {rs_bpe/ir_tokens:.2f}x fewer tokens | {rs_bits/ir_bits:.2f}x fewer bits\n"
        )

        print("=== 2. LIVE HTTP/1.1 RUNTIME BENCHMARK (240 reqs + 10 tx rollbacks each) ===")
        r_plang = bench_server(
            "v0.1 DSL (compile+run)",
            [str(compiler_bin), "run", str(plang_path)],
            str(Path(tmp) / "db_plang.json"),
        )
        r_plbc = bench_server(
            "v0.1 PLBC (precompiled)",
            [str(compiler_bin), "run", str(plbc_path)],
            str(Path(tmp) / "db_plbc.json"),
        )
        r_aot = bench_server(
            "v0.1 AOT Native",
            [str(aot_bin)],
            str(Path(tmp) / "db_aot.json"),
        )
        r_py = bench_server(
            "Python 3.12 stdlib",
            ["python3", str(py_path)],
            str(Path(tmp) / "db_py.json"),
        )
        r_rs = bench_server(
            "Native Rust (--release)",
            [str(rust_bin)],
            str(Path(tmp) / "db_rs.json"),
        )

        print(
            f"  {'Runtime':<24} | {'Start':>7} | {'RSS':>6} | {'Req/s':>7} | {'Ins p50':>7} | {'Get p50':>7} | {'Qry p50':>7} | {'Agg p50':>7} | {'All p95':>7}"
        )
        print("  " + "-" * 102)
        for r in (r_rs, r_aot, r_plbc, r_plang, r_py):
            print(
                f"  {r['label']:<24} | {r['startup_ms']:>5.1f}ms | {r['rss_mb']:>4.1f}MB | {r['rps']:>7.0f} | "
                f"{r['insert_p50']:>5.2f}ms | {r['get_p50']:>5.2f}ms | {r['query_p50']:>5.2f}ms | {r['agg_p50']:>5.2f}ms | {r['overall_p95']:>5.2f}ms"
            )


if __name__ == "__main__":
    main()
