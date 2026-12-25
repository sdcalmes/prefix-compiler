# MiniDocDB — Persistent Document Database & Query Engine

[`docdb.plang`](./docdb.plang) is a full embedded JSON document database, dynamic query & aggregation engine, transactional batch processor, TTL sweeper, and 11-endpoint HTTP/1.1 REST API—written 100% in the v0.1 English DSL (`1,901` verified Prefix IR tokens / `5.3 KB` binary `PLBC` bytecode / `984 KB` standalone AOT native binary).

## Capabilities

- **Disk Persistence & Secondary Indexes**: Persists snapshots as JSON (`fs.read`/`fs.write`/`fs.exists` + `json.parse`/`json.dump`) and rebuilds in-memory O(1) `by_id` and `by_col` hash indexes (`dict{}`) on startup.
- **Dynamic Query Engine** (`POST /col/:col/query`):
  - `where` conditions (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `contains`, `exists`)—single condition or ANDed list
  - `sort_by` + `order` (`"asc"` | `"desc"`)
  - `offset` & `limit` pagination with `total` count
- **Grouping & Metric Aggregations** (`POST /col/:col/aggregate`): Groups documents by any field (`group_by`) and computes `count`, plus `sum`, `min`, `max`, and `avg` over an optional numeric `metric` field.
- **TTL Expiration & Sweeper**: Optional `ttl_ms` per document (`time.now()`); expired documents are hidden immediately and reclaimed via `POST /admin/sweep`.
- **All-or-Nothing Transactional Batches** (`POST /admin/batch`): Snapshots in-memory state, executes `insert`/`update`/`delete` ops inside `try`/`catch`, and rolls back completely if any step fails.
- **Schema-Validated REST API**: Typed path params (`:id:int`) and body schemas (`{data: rec}`, `{group_by: str}`, `{ops: list}`) automatically reject bad requests with `400` / `422` before handlers execute.

## Compile, Run (VM) & Build (Tier 3 AOT Native)

```bash
# Verify grammar & compile to compact binary PLBC bytecode (5.3 KB)
cargo run --release -- check examples/docdb/docdb.plang
cargo run --release -- compile examples/docdb/docdb.plang -o /tmp/docdb.plbc

# Run on the Tier 2 VM (from .plang or precompiled .plbc)
DB_PATH=/tmp/minidocdb.json PORT=8090 cargo run --release -- run /tmp/docdb.plbc

# Tier 3 AOT: compile to a standalone native binary (~984 KB ELF/Mach-O, zero deps)
cargo run --release -- build examples/docdb/docdb.plang -o /tmp/docdb_bin
DB_PATH=/tmp/minidocdb.json PORT=8090 /tmp/docdb_bin
```

## Benchmarks (vs. Python 3.12 & Hand-Written Rust)

This directory includes equivalent reference implementations in Python ([`docdb.py`](./docdb.py)) and hand-written Rust ([`../docdb_native.rs`](../docdb_native.rs)), plus two automated benchmark harnesses:

```bash
# Functional + latency comparison across v0.1 AOT, v0.1 Tier-2 VM, Rust, and Python
python3 examples/docdb/benchmark_vs_python.py

# 10,000-document (1.4 MB JSON) + 8 concurrent keep-alive clients stress benchmark
python3 examples/docdb/benchmark_large_n.py
```

## Example `curl` Session

```bash
# Insert documents (with optional ttl_ms)
curl -s -X POST http://127.0.0.1:8090/col/users \
  -H 'Content-Type: application/json' \
  -d '{"data":{"name":"Ada","role":"admin","score":98}}'

curl -s -X POST http://127.0.0.1:8090/col/users \
  -H 'Content-Type: application/json' \
  -d '{"data":{"name":"Linus","role":"eng","score":92}}'

# Query: filter + descending sort + pagination
curl -s -X POST http://127.0.0.1:8090/col/users/query \
  -H 'Content-Type: application/json' \
  -d '{"where":[{"field":"score","op":"gte","value":90}],"sort_by":"score","order":"desc","limit":10}'

# Aggregate: group by role with metric stats
curl -s -X POST http://127.0.0.1:8090/col/users/aggregate \
  -H 'Content-Type: application/json' \
  -d '{"group_by":"role","metric":"score"}'

# Transactional batch (all-or-nothing rollback on error)
curl -s -X POST http://127.0.0.1:8090/admin/batch \
  -H 'Content-Type: application/json' \
  -d '{"ops":[{"op":"insert","col":"logs","data":{"msg":"boot"}},{"op":"update","col":"users","id":1,"data":{"name":"Ada","role":"admin","score":99}}]}'

# Health & TTL sweep
curl -s http://127.0.0.1:8090/health
curl -s -X POST http://127.0.0.1:8090/admin/sweep
```
