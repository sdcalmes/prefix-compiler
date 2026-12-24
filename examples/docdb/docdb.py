#!/usr/bin/env python3
"""MiniDocDB — Functional 1:1 Python 3 stdlib equivalent of examples/docdb/docdb.plang.

Implements the exact same 11 HTTP/1.1 endpoints, disk JSON persistence, secondary
indexes (by_id / by_col), 8-operator query engine with sort/pagination, grouped
metric aggregations, TTL expiration/sweep, and all-or-nothing batch transactions.
"""

from __future__ import annotations

import copy
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import urlparse


def now_ms() -> int:
    return int(time.time() * 1000)


class MiniDocDB:
    def __init__(self, path: str) -> None:
        self.path = path
        self.next_id = 1
        self.ops = 0
        self.started_at = now_ms()
        self.in_tx = False
        self.docs: list[dict[str, Any]] = []
        self.by_id: dict[int, dict[str, Any]] = {}
        self.by_col: dict[str, list[dict[str, Any]]] = {}
        self._load()

    def _is_live(self, doc: dict[str, Any], now: int) -> bool:
        return doc["expires_at"] == 0 or doc["expires_at"] > now

    def rebuild_indexes(self) -> None:
        by_id: dict[int, dict[str, Any]] = {}
        by_col: dict[str, list[dict[str, Any]]] = {}
        for d in self.docs:
            by_id[d["id"]] = d
            by_col.setdefault(d["col"], []).append(d)
        self.by_id = by_id
        self.by_col = by_col

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                snap = json.load(f)
            if isinstance(snap, dict):
                self.next_id = int(snap.get("next_id", 1))
                self.ops = int(snap.get("ops", 0))
                self.docs = list(snap.get("docs", []))
                self.rebuild_indexes()
        except Exception:
            pass

    def persist(self) -> None:
        self.in_tx = True
        try:
            payload = json.dumps(
                {"next_id": self.next_id, "ops": self.ops, "docs": self.docs},
                separators=(",", ":"),
            )
            with open(self.path, "w", encoding="utf-8") as f:
                f.write(payload)
        finally:
            self.in_tx = False

    def col_live_docs(self, col: str, now: int) -> list[dict[str, Any]]:
        return [d for d in self.by_col.get(col, []) if self._is_live(d, now)]

    def get_live_doc(self, col: str, doc_id: int, now: int) -> dict[str, Any] | None:
        doc = self.by_id.get(doc_id)
        if doc is None or doc["col"] != col or not self._is_live(doc, now):
            return None
        return doc

    def insert_doc_mem(
        self, col: str, data: dict[str, Any], ttl_ms: int, now: int
    ) -> dict[str, Any]:
        exp = now + ttl_ms if ttl_ms > 0 else 0
        doc = {
            "id": self.next_id,
            "col": col,
            "data": data,
            "created_at": now,
            "updated_at": now,
            "expires_at": exp,
        }
        self.next_id += 1
        self.ops += 1
        self.docs.append(doc)
        self.by_id[doc["id"]] = doc
        self.by_col.setdefault(col, []).append(doc)
        return doc

    def insert_doc(self, col: str, data: dict[str, Any], ttl_ms: int) -> dict[str, Any]:
        doc = self.insert_doc_mem(col, data, ttl_ms, now_ms())
        self.persist()
        return doc

    def update_doc_mem(
        self, col: str, doc_id: int, data: dict[str, Any], now: int
    ) -> dict[str, Any] | None:
        doc = self.get_live_doc(col, doc_id, now)
        if doc is None:
            return None
        doc["data"] = data
        doc["updated_at"] = now
        self.ops += 1
        return doc

    def update_doc(
        self, col: str, doc_id: int, data: dict[str, Any]
    ) -> dict[str, Any] | None:
        doc = self.update_doc_mem(col, doc_id, data, now_ms())
        if doc is None:
            return None
        self.persist()
        return doc

    def delete_doc_mem(self, col: str, doc_id: int, now: int) -> bool:
        doc = self.get_live_doc(col, doc_id, now)
        if doc is None:
            return False
        self.docs = [d for d in self.docs if d["id"] != doc_id]
        self.ops += 1
        self.rebuild_indexes()
        return True

    def delete_doc(self, col: str, doc_id: int) -> bool:
        ok = self.delete_doc_mem(col, doc_id, now_ms())
        if not ok:
            return False
        self.persist()
        return True

    def sweep_expired(self) -> dict[str, int]:
        now = now_ms()
        before = len(self.docs)
        self.docs = [d for d in self.docs if self._is_live(d, now)]
        purged = before - len(self.docs)
        if purged > 0:
            self.rebuild_indexes()
            self.persist()
        return {"purged": purged, "remaining": len(self.docs)}

    @staticmethod
    def _read_field(doc: dict[str, Any], field: str) -> Any:
        if field in ("id", "created_at", "updated_at"):
            return doc[field]
        return doc["data"].get(field)

    def _eval_cond(self, doc: dict[str, Any], cond: dict[str, Any]) -> bool:
        field = cond.get("field")
        op = cond.get("op", "eq")
        target = cond.get("value")
        if not field:
            raise ValueError("filter condition missing `field`")
        val = self._read_field(doc, field)
        if op == "eq":
            return val == target
        if op == "neq":
            return val != target
        if op == "gt":
            return val is not None and val > target
        if op == "gte":
            return val is not None and val >= target
        if op == "lt":
            return val is not None and val < target
        if op == "lte":
            return val is not None and val <= target
        if op == "contains":
            return val is not None and target in val
        if op == "exists":
            return (field in doc["data"]) == target
        raise ValueError(f"unsupported query operator: {op}")

    def run_query(self, col: str, spec: dict[str, Any]) -> dict[str, Any]:
        rows = self.col_live_docs(col, now_ms())
        where_spec = spec.get("where")
        if where_spec is not None:
            if isinstance(where_spec, list):
                conds = where_spec
            elif isinstance(where_spec, dict):
                conds = [where_spec]
            else:
                raise ValueError("`where` must be a condition record or list of conditions")
            rows = [r for r in rows if all(self._eval_cond(r, c) for c in conds)]

        sort_field = spec.get("sort_by")
        if sort_field:
            reverse = spec.get("order", "asc") == "desc"
            rows = sorted(
                rows,
                key=lambda d: (self._read_field(d, sort_field) is None, self._read_field(d, sort_field)),
                reverse=reverse,
            )

        total = len(rows)
        offset = int(spec.get("offset", 0))
        limit = int(spec.get("limit", 100))
        page = rows[offset : offset + limit]
        return {
            "total": total,
            "count": len(page),
            "offset": offset,
            "limit": limit,
            "items": page,
        }

    def run_aggregate(
        self, col: str, group_by: str, metric: str | None
    ) -> list[dict[str, Any]]:
        rows = self.col_live_docs(col, now_ms())
        groups: dict[str, list[dict[str, Any]]] = {}
        for d in rows:
            val = self._read_field(d, group_by)
            gkey = "none" if val is None else str(val)
            groups.setdefault(gkey, []).append(d)

        results: list[dict[str, Any]] = []
        for gkey in sorted(groups):
            members = groups[gkey]
            entry: dict[str, Any] = {"group": gkey, "count": len(members)}
            if metric:
                nums = [
                    v
                    for m in members
                    if (v := self._read_field(m, metric)) is not None
                ]
                if nums:
                    s = sum(nums)
                    entry = {
                        "group": gkey,
                        "count": len(members),
                        "metric": metric,
                        "sum": s,
                        "min": min(nums),
                        "max": max(nums),
                        "avg": s / len(nums),
                    }
            results.append(entry)
        return results

    def run_batch(self, ops: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        snap_next_id = self.next_id
        snap_ops = self.ops
        snap_docs = copy.deepcopy(self.docs)
        now = now_ms()
        try:
            results = []
            for step in ops:
                kind = step.get("op", "")
                col = step.get("col")
                if not col:
                    raise ValueError("batch op missing `col`")
                if kind == "insert":
                    data = step.get("data")
                    if not isinstance(data, dict):
                        raise ValueError("insert op missing `data`")
                    ttl = int(step.get("ttl_ms", 0))
                    doc = self.insert_doc_mem(col, data, ttl, now)
                    results.append({"op": "insert", "id": doc["id"], "col": col})
                elif kind == "update":
                    doc_id = step.get("id")
                    data = step.get("data")
                    if not doc_id or not isinstance(data, dict):
                        raise ValueError("update op requires `id` and `data`")
                    doc = self.update_doc_mem(col, int(doc_id), data, now)
                    if doc is None:
                        raise ValueError(f"update target not found: {col}/{doc_id}")
                    results.append({"op": "update", "id": doc["id"], "col": col})
                elif kind == "delete":
                    doc_id = step.get("id")
                    if not doc_id:
                        raise ValueError("delete op missing `id`")
                    if not self.delete_doc_mem(col, int(doc_id), now):
                        raise ValueError(f"delete target not found: {col}/{doc_id}")
                    results.append({"op": "delete", "id": int(doc_id), "col": col})
                else:
                    raise ValueError(f"unknown batch op: {kind}")
            self.persist()
            return 200, {"committed": len(results), "results": results}
        except Exception as e:
            self.next_id = snap_next_id
            self.ops = snap_ops
            self.docs = snap_docs
            self.rebuild_indexes()
            return 400, {"error": f"batch rolled back: {e}"}


def make_handler(db: MiniDocDB):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send(self, status: int, body: Any) -> None:
            raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> tuple[Any | None, str | None]:
            length = int(self.headers.get("Content-Length", "0"))
            if length == 0:
                return None, None
            raw = self.rfile.read(length)
            if not raw.strip():
                return None, None
            try:
                return json.loads(raw.decode("utf-8")), None
            except Exception as e:
                return None, f"invalid JSON body: {e}"

        def _route(self, method: str) -> None:
            path = urlparse(self.path).path
            segs = [s for s in path.split("/") if s]
            body, err = self._read_json()
            if err:
                self._send(400, {"error": err})
                return

            if method == "GET" and segs == ["health"]:
                now = now_ms()
                live = [d for d in db.docs if db._is_live(d, now)]
                self._send(
                    200,
                    {
                        "status": "ok",
                        "db_path": db.path,
                        "live_docs": len(live),
                        "collections": sorted(db.by_col.keys()),
                        "ops": db.ops,
                        "uptime_ms": now - db.started_at,
                    },
                )
            elif method == "GET" and segs == ["collections"]:
                now = now_ms()
                summary = [
                    {"name": c, "count": len(db.col_live_docs(c, now))}
                    for c in sorted(db.by_col.keys())
                ]
                self._send(200, summary)
            elif method == "GET" and len(segs) == 2 and segs[0] == "col":
                docs = db.col_live_docs(segs[1], now_ms())
                self._send(200, {"col": segs[1], "count": len(docs), "items": docs})
            elif method == "POST" and len(segs) == 2 and segs[0] == "col":
                if not isinstance(body, dict) or not isinstance(body.get("data"), dict):
                    self._send(422, {"error": "missing or invalid `data` object"})
                    return
                ttl = int(body.get("ttl_ms", 0))
                doc = db.insert_doc(segs[1], body["data"], ttl)
                self._send(201, doc)
            elif method == "POST" and len(segs) == 3 and segs[0] == "col" and segs[2] == "query":
                try:
                    spec = body if isinstance(body, dict) else {}
                    self._send(200, db.run_query(segs[1], spec))
                except Exception as e:
                    self._send(400, {"error": str(e)})
            elif method == "POST" and len(segs) == 3 and segs[0] == "col" and segs[2] == "aggregate":
                if not isinstance(body, dict) or not isinstance(body.get("group_by"), str):
                    self._send(422, {"error": "missing or invalid `group_by` string"})
                    return
                try:
                    res = db.run_aggregate(segs[1], body["group_by"], body.get("metric"))
                    self._send(
                        200,
                        {"col": segs[1], "group_by": body["group_by"], "groups": res},
                    )
                except Exception as e:
                    self._send(400, {"error": str(e)})
            elif len(segs) == 3 and segs[0] == "col":
                try:
                    doc_id = int(segs[2])
                except ValueError:
                    self._send(400, {"error": "invalid int param `id`"})
                    return
                if method == "GET":
                    doc = db.get_live_doc(segs[1], doc_id, now_ms())
                    if doc is None:
                        self._send(404, {"error": "document not found"})
                    else:
                        self._send(200, doc)
                elif method == "PUT":
                    if not isinstance(body, dict) or not isinstance(body.get("data"), dict):
                        self._send(422, {"error": "missing or invalid `data` object"})
                        return
                    doc = db.update_doc(segs[1], doc_id, body["data"])
                    if doc is None:
                        self._send(404, {"error": "document not found"})
                    else:
                        self._send(200, doc)
                elif method == "DELETE":
                    if not db.delete_doc(segs[1], doc_id):
                        self._send(404, {"error": "document not found"})
                    else:
                        self._send(200, {"deleted": doc_id, "col": segs[1]})
                else:
                    self._send(404, {"error": "not found"})
            elif method == "POST" and segs == ["admin", "sweep"]:
                self._send(200, db.sweep_expired())
            elif method == "POST" and segs == ["admin", "batch"]:
                if not isinstance(body, dict) or not isinstance(body.get("ops"), list):
                    self._send(422, {"error": "missing or invalid `ops` list"})
                    return
                status, res = db.run_batch(body["ops"])
                self._send(status, res)
            else:
                self._send(404, {"error": "not found"})

        def do_GET(self) -> None:
            self._route("GET")

        def do_POST(self) -> None:
            self._route("POST")

        def do_PUT(self) -> None:
            self._route("PUT")

        def do_DELETE(self) -> None:
            self._route("DELETE")

    return Handler


def main() -> None:
    db_path = os.environ.get("DB_PATH", "/tmp/minidocdb_py.json")
    port = int(os.environ.get("PORT", "8091"))
    db = MiniDocDB(db_path)
    server = HTTPServer(("127.0.0.1", port), make_handler(db))
    print(f"MiniDocDB (Python) loaded {len(db.docs)} docs from {db_path} — listening on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
