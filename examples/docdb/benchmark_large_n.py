#!/usr/bin/env python3
"""Large-N (10,000 documents) + 8-Concurrent-Client HTTP/1.1 benchmark:
Tier 2 PLBC VM + O(1) OrderedDict vs. Native Rust (--release) vs. Python 3.12 stdlib."""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import socket
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

N_DOCS = 10_000
CONCURRENT_CLIENTS = 8
GETS_PER_CLIENT = 250  # 2,000 total concurrent O(1) indexed point lookups
N_QUERIES = 10         # full 10,000-doc filter + sort + paginate queries
N_AGGS = 10            # full 10,000-doc group_by + metric aggregations


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def read_rss_kb(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except Exception:
        pass
    return 0


def seed_db_file(path: Path, n_docs: int) -> None:
    roles = ["admin", "eng", "ops", "pm", "data", "sec", "sre", "qa"]
    docs = [
        {
            "id": i,
            "col": "users",
            "data": {
                "name": f"user_{i}",
                "role": roles[i % len(roles)],
                "score": 50 + (i * 17) % 50,
            },
            "created_at": 1700000000000,
            "updated_at": 1700000000000,
            "expires_at": 0,
        }
        for i in range(1, n_docs + 1)
    ]
    payload = {"next_id": n_docs + 1, "ops": n_docs, "docs": docs}
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def http_json(conn: http.client.HTTPConnection, method: str, path: str, body: dict | None = None) -> tuple[int, dict, float]:
    raw = json.dumps(body, separators=(",", ":")).encode("utf-8") if body is not None else None
    headers = {"Connection": "keep-alive"}
    if raw is not None:
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(raw))
    t0 = time.perf_counter()
    try:
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        status = resp.status
    except (http.client.HTTPException, ConnectionResetError, BrokenPipeError):
        # Transparent reconnect if server closed the socket (e.g. HTTP/1.0 server)
        conn.close()
        conn.connect()
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        status = resp.status
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return status, json.loads(data.decode("utf-8")), dt_ms


def wait_ready(port: int, proc: subprocess.Popen, t_start: float) -> float:
    deadline = time.perf_counter() + 30.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early: {proc.stderr.read().decode()}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            st, body, _ = http_json(conn, "GET", "/health")
            conn.close()
            if st == 200 and body.get("live_docs") == N_DOCS:
                return (time.perf_counter() - t_start) * 1000.0
        except OSError:
            time.sleep(0.005)
    raise TimeoutError("server failed to load 10,000 docs within 30s")


def bench_large_n(label: str, cmd: list[str], seed_path: Path) -> dict:
    port = free_port()
    env = os.environ.copy()
    env["DB_PATH"] = str(seed_path)
    env["PORT"] = str(port)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        boot_load_ms = wait_ready(port, proc, t0)

        # 1. 8 Concurrent HTTP/1.1 Keep-Alive Clients x 250 indexed point lookups = 2,000 reqs
        def client_worker(cid: int) -> list[float]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
            lats: list[float] = []
            try:
                for k in range(GETS_PER_CLIENT):
                    uid = ((cid * 997 + k * 37) % N_DOCS) + 1
                    st, doc, dt = http_json(conn, "GET", f"/col/users/{uid}")
                    assert st == 200 and doc["id"] == uid, f"{label}: bad GET {st} {doc}"
                    lats.append(dt)
            finally:
                conn.close()
            return lats

        t_conc0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENT_CLIENTS) as pool:
            futs = [pool.submit(client_worker, c) for c in range(CONCURRENT_CLIENTS)]
            conc_lats = [lat for f in futs for lat in f.result()]
        conc_elapsed_s = time.perf_counter() - t_conc0
        conc_rps = len(conc_lats) / conc_elapsed_s

        # 2. Full 10,000-doc filter + sort + paginate queries
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        query_lats = []
        for _ in range(N_QUERIES):
            st, res, dt = http_json(
                conn,
                "POST",
                "/col/users/query",
                {
                    "where": [{"field": "score", "op": "gte", "value": 85}],
                    "sort_by": "score",
                    "order": "desc",
                    "offset": 0,
                    "limit": 20,
                },
            )
            assert st == 200 and res["count"] == 20
            query_lats.append(dt)

        # 3. Full 10,000-doc group_by + metric aggregations (8 groups)
        agg_lats = []
        for _ in range(N_AGGS):
            st, res, dt = http_json(
                conn,
                "POST",
                "/col/users/aggregate",
                {"group_by": "role", "metric": "score"},
            )
            assert st == 200 and len(res["groups"]) == 8
            agg_lats.append(dt)
        conn.close()

        rss_mb = read_rss_kb(proc.pid) / 1024.0
        conc_sorted = sorted(conc_lats)
        return {
            "label": label,
            "boot_load_ms": boot_load_ms,
            "rss_mb": rss_mb,
            "conc_rps": conc_rps,
            "get_p50": statistics.median(conc_lats),
            "get_p95": conc_sorted[int(len(conc_sorted) * 0.95)],
            "query_p50": statistics.median(query_lats),
            "agg_p50": statistics.median(agg_lats),
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    plang_path = root / "examples/docdb/docdb.plang"
    py_path = root / "examples/docdb/docdb.py"
    compiler_bin = root / "target/release/prefix-compiler"
    rust_bin = root / "target/release/examples/docdb_native"

    with tempfile.TemporaryDirectory() as tmp:
        seed_path = Path(tmp) / "seed_10k.json"
        plbc_path = Path(tmp) / "docdb.plbc"
        aot_bin = Path(tmp) / "docdb_aot"
        seed_db_file(seed_path, N_DOCS)
        seed_kb = seed_path.stat().st_size / 1024.0
        subprocess.run(
            [str(compiler_bin), "compile", str(plang_path), "-o", str(plbc_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        t_aot = time.perf_counter()
        subprocess.run(
            [str(compiler_bin), "build", str(plbc_path), "-o", str(aot_bin)],
            capture_output=True,
            text=True,
            check=True,
        )
        aot_build_s = time.perf_counter() - t_aot
        aot_kb = aot_bin.stat().st_size / 1024.0

        print(
            f"=== LARGE-N BENCHMARK: {N_DOCS:,} docs ({seed_kb:,.0f} KB JSON) | "
            f"{CONCURRENT_CLIENTS} concurrent clients x {GETS_PER_CLIENT} GETs + {N_QUERIES} full-scan queries + {N_AGGS} aggregations ==="
        )
        print(f"    (AOT build from .plbc: {aot_build_s:.2f}s -> {aot_kb:,.0f} KB standalone native binary)")
        r_rs = bench_large_n("Native Rust (--release)", [str(rust_bin)], seed_path)
        r_aot = bench_large_n("v0.1 AOT Native", [str(aot_bin)], seed_path)
        r_plbc = bench_large_n("v0.1 PLBC Tier-2 VM", [str(compiler_bin), "run", str(plbc_path)], seed_path)
        r_py = bench_large_n("Python 3.12 stdlib", ["python3", str(py_path)], seed_path)

        print(
            f"\n  {'Runtime':<24} | {'10k Load':>8} | {'RSS':>6} | {'8-Cli Req/s':>11} | {'Get p50':>7} | {'Get p95':>7} | {'10k Qry':>8} | {'10k Agg':>8}"
        )
        print("  " + "-" * 102)
        for r in (r_rs, r_aot, r_plbc, r_py):
            print(
                f"  {r['label']:<24} | {r['boot_load_ms']:>6.1f}ms | {r['rss_mb']:>4.1f}MB | "
                f"{r['conc_rps']:>11,.0f} | {r['get_p50']:>5.2f}ms | {r['get_p95']:>5.2f}ms | "
                f"{r['query_p50']:>6.1f}ms | {r['agg_p50']:>6.1f}ms"
            )


if __name__ == "__main__":
    main()
