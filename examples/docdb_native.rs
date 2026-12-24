//! MiniDocDB — 1:1 Native Rust Implementation (zero external crates).
//!
//! Implements the exact same 11 HTTP/1.1 endpoints, disk JSON persistence, secondary
//! indexes (by_id / by_col), 8-operator query engine with sort/pagination, grouped
//! metric aggregations, TTL expiration/sweep, and all-or-nothing batch transactions
//! as `examples/docdb/docdb.plang` and `examples/docdb/docdb.py`.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// =============================================================================
// Minimal JSON Value, Parser & Serializer (stdlib-only; in production: serde_json)
// =============================================================================

#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Int(i) => Some(*i),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Int(i) => Some(*i as f64),
            Json::Float(f) => Some(*f),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(f) => Some(f),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    fn dump(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(i) => out.push_str(&i.to_string()),
            Json::Float(f) => {
                if f.is_finite() {
                    out.push_str(&format!("{f}"));
                } else {
                    out.push_str("null");
                }
            }
            Json::Str(s) => write_escaped_str(s, out),
            Json::Arr(items) => {
                out.push('[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write_json(out);
                }
                out.push(']');
            }
            Json::Obj(fields) => {
                out.push('{');
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_escaped_str(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }

    fn cmp_val(&self, other: &Json) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match (self, other) {
            (Json::Null, Json::Null) => Ordering::Equal,
            (Json::Null, _) => Ordering::Less,
            (_, Json::Null) => Ordering::Greater,
            (Json::Int(a), Json::Int(b)) => a.cmp(b),
            (Json::Float(a), Json::Float(b)) => a.partial_cmp(b).unwrap_or(Ordering::Equal),
            (Json::Int(a), Json::Float(b)) => (*a as f64).partial_cmp(b).unwrap_or(Ordering::Equal),
            (Json::Float(a), Json::Int(b)) => a.partial_cmp(&(*b as f64)).unwrap_or(Ordering::Equal),
            (Json::Str(a), Json::Str(b)) => a.cmp(b),
            (Json::Bool(a), Json::Bool(b)) => a.cmp(b),
            _ => Ordering::Equal,
        }
    }
}

fn write_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn parse_json(src: &str) -> Result<Json, String> {
    struct P<'a> {
        b: &'a [u8],
        pos: usize,
    }
    impl<'a> P<'a> {
        fn ws(&mut self) {
            while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            }
        }
        fn val(&mut self) -> Result<Json, String> {
            self.ws();
            let &c = self.b.get(self.pos).ok_or("EOF")?;
            match c {
                b'n' if self.b[self.pos..].starts_with(b"null") => {
                    self.pos += 4;
                    Ok(Json::Null)
                }
                b't' if self.b[self.pos..].starts_with(b"true") => {
                    self.pos += 4;
                    Ok(Json::Bool(true))
                }
                b'f' if self.b[self.pos..].starts_with(b"false") => {
                    self.pos += 5;
                    Ok(Json::Bool(false))
                }
                b'"' => self.str_lit().map(Json::Str),
                b'[' => {
                    self.pos += 1;
                    let mut out = Vec::new();
                    self.ws();
                    if self.b.get(self.pos) == Some(&b']') {
                        self.pos += 1;
                        return Ok(Json::Arr(out));
                    }
                    loop {
                        out.push(self.val()?);
                        self.ws();
                        match self.b.get(self.pos) {
                            Some(&b',') => self.pos += 1,
                            Some(&b']') => {
                                self.pos += 1;
                                break;
                            }
                            _ => return Err("expected ',' or ']'".into()),
                        }
                    }
                    Ok(Json::Arr(out))
                }
                b'{' => {
                    self.pos += 1;
                    let mut out = Vec::new();
                    self.ws();
                    if self.b.get(self.pos) == Some(&b'}') {
                        self.pos += 1;
                        return Ok(Json::Obj(out));
                    }
                    loop {
                        self.ws();
                        let k = self.str_lit()?;
                        self.ws();
                        if self.b.get(self.pos) != Some(&b':') {
                            return Err("expected ':'".into());
                        }
                        self.pos += 1;
                        let v = self.val()?;
                        out.push((k, v));
                        self.ws();
                        match self.b.get(self.pos) {
                            Some(&b',') => self.pos += 1,
                            Some(&b'}') => {
                                self.pos += 1;
                                break;
                            }
                            _ => return Err("expected ',' or '}'".into()),
                        }
                    }
                    Ok(Json::Obj(out))
                }
                b'-' | b'0'..=b'9' => {
                    let start = self.pos;
                    if c == b'-' {
                        self.pos += 1;
                    }
                    let mut is_flt = false;
                    while let Some(&d) = self.b.get(self.pos) {
                        if d.is_ascii_digit() {
                            self.pos += 1;
                        } else if matches!(d, b'.' | b'e' | b'E' | b'+' | b'-') {
                            is_flt = true;
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    let s = std::str::from_utf8(&self.b[start..self.pos]).map_err(|e| e.to_string())?;
                    if is_flt {
                        s.parse::<f64>().map(Json::Float).map_err(|e| e.to_string())
                    } else {
                        s.parse::<i64>().map(Json::Int).map_err(|e| e.to_string())
                    }
                }
                _ => Err("unexpected byte".into()),
            }
        }
        fn str_lit(&mut self) -> Result<String, String> {
            if self.b.get(self.pos) != Some(&b'"') {
                return Err("expected '\"'".into());
            }
            self.pos += 1;
            let start = self.pos;
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                if c == b'"' {
                    let s = std::str::from_utf8(&self.b[start..self.pos])
                        .map_err(|e| e.to_string())?
                        .to_string();
                    self.pos += 1;
                    return Ok(s);
                }
                if c == b'\\' {
                    break;
                }
                self.pos += 1;
            }
            let mut out = std::str::from_utf8(&self.b[start..self.pos])
                .map_err(|e| e.to_string())?
                .to_string();
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                self.pos += 1;
                match c {
                    b'"' => return Ok(out),
                    b'\\' => {
                        let e = *self.b.get(self.pos).ok_or("EOF escape")?;
                        self.pos += 1;
                        match e {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            other => out.push(other as char),
                        }
                    }
                    c if c < 0x80 => out.push(c as char),
                    _ => {
                        let s0 = self.pos - 1;
                        let width = if c & 0xE0 == 0xC0 {
                            2
                        } else if c & 0xF0 == 0xE0 {
                            3
                        } else {
                            4
                        };
                        let end = (s0 + width).min(self.b.len());
                        let s = std::str::from_utf8(&self.b[s0..end]).map_err(|e| e.to_string())?;
                        out.push_str(s);
                        self.pos = end;
                    }
                }
            }
            Err("unterminated string".into())
        }
    }
    let mut p = P { b: src.as_bytes(), pos: 0 };
    p.val()
}

// =============================================================================
// MiniDocDB Core Storage, Indexing, Query, Aggregation & Batch Engine
// =============================================================================

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

#[derive(Debug, Clone)]
struct Doc {
    id: i64,
    col: String,
    data: Json,
    created_at: i64,
    updated_at: i64,
    expires_at: i64,
}

impl Doc {
    fn is_live(&self, now: i64) -> bool {
        self.expires_at == 0 || self.expires_at > now
    }

    fn to_json(&self) -> Json {
        Json::Obj(vec![
            ("id".into(), Json::Int(self.id)),
            ("col".into(), Json::Str(self.col.clone())),
            ("data".into(), self.data.clone()),
            ("created_at".into(), Json::Int(self.created_at)),
            ("updated_at".into(), Json::Int(self.updated_at)),
            ("expires_at".into(), Json::Int(self.expires_at)),
        ])
    }

    fn from_json(v: &Json) -> Option<Self> {
        Some(Self {
            id: v.get("id")?.as_i64()?,
            col: v.get("col")?.as_str()?.to_string(),
            data: v.get("data")?.clone(),
            created_at: v.get("created_at").and_then(Json::as_i64).unwrap_or(0),
            updated_at: v.get("updated_at").and_then(Json::as_i64).unwrap_or(0),
            expires_at: v.get("expires_at").and_then(Json::as_i64).unwrap_or(0),
        })
    }

    fn read_field(&self, field: &str) -> Json {
        match field {
            "id" => Json::Int(self.id),
            "created_at" => Json::Int(self.created_at),
            "updated_at" => Json::Int(self.updated_at),
            _ => self.data.get(field).cloned().unwrap_or(Json::Null),
        }
    }
}

struct MiniDocDB {
    path: String,
    next_id: i64,
    ops: i64,
    started_at: i64,
    docs: Vec<Doc>,
    by_id: HashMap<i64, usize>,
    by_col: HashMap<String, Vec<usize>>,
}

impl MiniDocDB {
    fn load(path: String) -> Self {
        let mut db = Self {
            path: path.clone(),
            next_id: 1,
            ops: 0,
            started_at: now_ms(),
            docs: Vec::new(),
            by_id: HashMap::new(),
            by_col: HashMap::new(),
        };
        if Path::new(&path).exists()
            && let Ok(raw) = fs::read_to_string(&path)
            && let Ok(snap) = parse_json(&raw)
        {
            db.next_id = snap.get("next_id").and_then(Json::as_i64).unwrap_or(1);
            db.ops = snap.get("ops").and_then(Json::as_i64).unwrap_or(0);
            if let Some(arr) = snap.get("docs").and_then(Json::as_arr) {
                db.docs = arr.iter().filter_map(Doc::from_json).collect();
            }
            db.rebuild_indexes();
        }
        db
    }

    fn rebuild_indexes(&mut self) {
        self.by_id.clear();
        self.by_col.clear();
        for (idx, doc) in self.docs.iter().enumerate() {
            self.by_id.insert(doc.id, idx);
            self.by_col.entry(doc.col.clone()).or_default().push(idx);
        }
    }

    fn persist(&self) -> Result<(), String> {
        let snap = Json::Obj(vec![
            ("next_id".into(), Json::Int(self.next_id)),
            ("ops".into(), Json::Int(self.ops)),
            (
                "docs".into(),
                Json::Arr(self.docs.iter().map(Doc::to_json).collect()),
            ),
        ]);
        fs::write(&self.path, snap.dump()).map_err(|e| e.to_string())
    }

    fn col_live_docs(&self, col: &str, now: i64) -> Vec<&Doc> {
        self.by_col
            .get(col)
            .map(|idxs| {
                idxs.iter()
                    .map(|&i| &self.docs[i])
                    .filter(|d| d.is_live(now))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn get_live_doc(&self, col: &str, id: i64, now: i64) -> Option<&Doc> {
        let &idx = self.by_id.get(&id)?;
        let doc = &self.docs[idx];
        (doc.col == col && doc.is_live(now)).then_some(doc)
    }

    fn insert_mem(&mut self, col: String, data: Json, ttl_ms: i64, now: i64) -> Doc {
        let doc = Doc {
            id: self.next_id,
            col: col.clone(),
            data,
            created_at: now,
            updated_at: now,
            expires_at: if ttl_ms > 0 { now + ttl_ms } else { 0 },
        };
        let idx = self.docs.len();
        self.next_id += 1;
        self.ops += 1;
        self.by_id.insert(doc.id, idx);
        self.by_col.entry(col).or_default().push(idx);
        self.docs.push(doc.clone());
        doc
    }

    fn update_mem(&mut self, col: &str, id: i64, data: Json, now: i64) -> Option<Doc> {
        let &idx = self.by_id.get(&id)?;
        let doc = &mut self.docs[idx];
        if doc.col != col || !doc.is_live(now) {
            return None;
        }
        doc.data = data;
        doc.updated_at = now;
        self.ops += 1;
        Some(doc.clone())
    }

    fn delete_mem(&mut self, col: &str, id: i64, now: i64) -> bool {
        let Some(&idx) = self.by_id.get(&id) else {
            return false;
        };
        if self.docs[idx].col != col || !self.docs[idx].is_live(now) {
            return false;
        }
        self.docs.retain(|d| d.id != id);
        self.ops += 1;
        self.rebuild_indexes();
        true
    }

    fn sweep_expired(&mut self) -> Result<Json, String> {
        let now = now_ms();
        let before = self.docs.len();
        self.docs.retain(|d| d.is_live(now));
        let purged = before - self.docs.len();
        if purged > 0 {
            self.rebuild_indexes();
            self.persist()?;
        }
        Ok(Json::Obj(vec![
            ("purged".into(), Json::Int(purged as i64)),
            ("remaining".into(), Json::Int(self.docs.len() as i64)),
        ]))
    }

    fn eval_cond(doc: &Doc, cond: &Json) -> Result<bool, String> {
        let field = cond
            .get("field")
            .and_then(Json::as_str)
            .ok_or("filter condition missing `field`")?;
        let op = cond.get("op").and_then(Json::as_str).unwrap_or("eq");
        let target = cond.get("value").cloned().unwrap_or(Json::Null);
        let val = doc.read_field(field);
        Ok(match op {
            "eq" => val == target,
            "neq" => val != target,
            "gt" => val != Json::Null && val.cmp_val(&target).is_gt(),
            "gte" => val != Json::Null && val.cmp_val(&target).is_ge(),
            "lt" => val != Json::Null && val.cmp_val(&target).is_lt(),
            "lte" => val != Json::Null && val.cmp_val(&target).is_le(),
            "contains" => match (&val, &target) {
                (Json::Str(s), Json::Str(sub)) => s.contains(sub.as_str()),
                (Json::Arr(a), t) => a.iter().any(|x| x == t),
                _ => false,
            },
            "exists" => Json::Bool(doc.data.get(field).is_some()) == target,
            other => return Err(format!("unsupported query operator: {other}")),
        })
    }

    fn run_query(&self, col: &str, spec: &Json) -> Result<Json, String> {
        let mut rows = self.col_live_docs(col, now_ms());
        if let Some(where_spec) = spec.get("where") {
            let conds: Vec<&Json> = match where_spec {
                Json::Arr(a) => a.iter().collect(),
                Json::Obj(_) => vec![where_spec],
                _ => return Err("`where` must be a condition record or list of conditions".into()),
            };
            let mut filtered = Vec::with_capacity(rows.len());
            for doc in rows {
                let mut ok = true;
                for c in &conds {
                    if !Self::eval_cond(doc, c)? {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    filtered.push(doc);
                }
            }
            rows = filtered;
        }
        if let Some(sf) = spec.get("sort_by").and_then(Json::as_str) {
            rows.sort_by(|a, b| a.read_field(sf).cmp_val(&b.read_field(sf)));
            if spec.get("order").and_then(Json::as_str) == Some("desc") {
                rows.reverse();
            }
        }
        let total = rows.len();
        let offset = spec.get("offset").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
        let limit = spec.get("limit").and_then(Json::as_i64).unwrap_or(100).max(0) as usize;
        let page: Vec<Json> = rows
            .into_iter()
            .skip(offset)
            .take(limit)
            .map(Doc::to_json)
            .collect();
        Ok(Json::Obj(vec![
            ("total".into(), Json::Int(total as i64)),
            ("count".into(), Json::Int(page.len() as i64)),
            ("offset".into(), Json::Int(offset as i64)),
            ("limit".into(), Json::Int(limit as i64)),
            ("items".into(), Json::Arr(page)),
        ]))
    }

    fn run_aggregate(&self, col: &str, group_by: &str, metric: Option<&str>) -> Json {
        let rows = self.col_live_docs(col, now_ms());
        let mut groups: BTreeMap<String, Vec<&Doc>> = BTreeMap::new();
        for doc in rows {
            let gkey = match doc.read_field(group_by) {
                Json::Null => "none".to_string(),
                Json::Str(s) => s,
                other => other.dump(),
            };
            groups.entry(gkey).or_default().push(doc);
        }
        let mut results = Vec::with_capacity(groups.len());
        for (gkey, members) in groups {
            let mut fields = vec![
                ("group".into(), Json::Str(gkey)),
                ("count".into(), Json::Int(members.len() as i64)),
            ];
            if let Some(m) = metric {
                let nums: Vec<f64> = members
                    .iter()
                    .filter_map(|d| d.read_field(m).as_f64())
                    .collect();
                if !nums.is_empty() {
                    let s: f64 = nums.iter().sum();
                    let mn = nums.iter().copied().fold(f64::INFINITY, f64::min);
                    let mx = nums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    fields.push(("metric".into(), Json::Str(m.to_string())));
                    fields.push(("sum".into(), Json::Float(s)));
                    fields.push(("min".into(), Json::Float(mn)));
                    fields.push(("max".into(), Json::Float(mx)));
                    fields.push(("avg".into(), Json::Float(s / nums.len() as f64)));
                }
            }
            results.push(Json::Obj(fields));
        }
        Json::Arr(results)
    }

    fn run_batch(&mut self, ops: &[Json]) -> (u16, Json) {
        let snap_next = self.next_id;
        let snap_ops = self.ops;
        let snap_docs = self.docs.clone();
        let now = now_ms();

        let run = (|| -> Result<Vec<Json>, String> {
            let mut results = Vec::with_capacity(ops.len());
            for step in ops {
                let kind = step.get("op").and_then(Json::as_str).unwrap_or("");
                let col = step
                    .get("col")
                    .and_then(Json::as_str)
                    .ok_or("batch op missing `col`")?;
                match kind {
                    "insert" => {
                        let data = step
                            .get("data")
                            .filter(|v| v.as_obj().is_some())
                            .ok_or("insert op missing `data`")?
                            .clone();
                        let ttl = step.get("ttl_ms").and_then(Json::as_i64).unwrap_or(0);
                        let doc = self.insert_mem(col.to_string(), data, ttl, now);
                        results.push(Json::Obj(vec![
                            ("op".into(), Json::Str("insert".into())),
                            ("id".into(), Json::Int(doc.id)),
                            ("col".into(), Json::Str(col.into())),
                        ]));
                    }
                    "update" => {
                        let id = step
                            .get("id")
                            .and_then(Json::as_i64)
                            .ok_or("update op requires `id` and `data`")?;
                        let data = step
                            .get("data")
                            .filter(|v| v.as_obj().is_some())
                            .ok_or("update op requires `id` and `data`")?
                            .clone();
                        let doc = self
                            .update_mem(col, id, data, now)
                            .ok_or_else(|| format!("update target not found: {col}/{id}"))?;
                        results.push(Json::Obj(vec![
                            ("op".into(), Json::Str("update".into())),
                            ("id".into(), Json::Int(doc.id)),
                            ("col".into(), Json::Str(col.into())),
                        ]));
                    }
                    "delete" => {
                        let id = step
                            .get("id")
                            .and_then(Json::as_i64)
                            .ok_or("delete op missing `id`")?;
                        if !self.delete_mem(col, id, now) {
                            return Err(format!("delete target not found: {col}/{id}"));
                        }
                        results.push(Json::Obj(vec![
                            ("op".into(), Json::Str("delete".into())),
                            ("id".into(), Json::Int(id)),
                            ("col".into(), Json::Str(col.into())),
                        ]));
                    }
                    other => return Err(format!("unknown batch op: {other}")),
                }
            }
            self.persist()?;
            Ok(results)
        })();

        match run {
            Ok(results) => (
                200,
                Json::Obj(vec![
                    ("committed".into(), Json::Int(results.len() as i64)),
                    ("results".into(), Json::Arr(results)),
                ]),
            ),
            Err(e) => {
                self.next_id = snap_next;
                self.ops = snap_ops;
                self.docs = snap_docs;
                self.rebuild_indexes();
                (400, Json::Obj(vec![("error".into(), Json::Str(format!("batch rolled back: {e}")))]))
            }
        }
    }

    fn dispatch(&mut self, method: &str, path: &str, body: Option<Json>) -> (u16, Json) {
        let segs: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
        let err = |code: u16, msg: &str| {
            (code, Json::Obj(vec![("error".into(), Json::Str(msg.into()))]))
        };

        match (method, segs.as_slice()) {
            ("GET", ["health"]) => {
                let now = now_ms();
                let live = self.docs.iter().filter(|d| d.is_live(now)).count() as i64;
                let mut cols: Vec<String> = self.by_col.keys().cloned().collect();
                cols.sort();
                (
                    200,
                    Json::Obj(vec![
                        ("status".into(), Json::Str("ok".into())),
                        ("db_path".into(), Json::Str(self.path.clone())),
                        ("live_docs".into(), Json::Int(live)),
                        ("collections".into(), Json::Arr(cols.into_iter().map(Json::Str).collect())),
                        ("ops".into(), Json::Int(self.ops)),
                        ("uptime_ms".into(), Json::Int(now - self.started_at)),
                    ]),
                )
            }
            ("GET", ["collections"]) => {
                let now = now_ms();
                let mut cols: Vec<String> = self.by_col.keys().cloned().collect();
                cols.sort();
                let summary = cols
                    .into_iter()
                    .map(|c| {
                        let cnt = self.col_live_docs(&c, now).len() as i64;
                        Json::Obj(vec![
                            ("name".into(), Json::Str(c)),
                            ("count".into(), Json::Int(cnt)),
                        ])
                    })
                    .collect();
                (200, Json::Arr(summary))
            }
            ("GET", ["col", col]) => {
                let items: Vec<Json> = self
                    .col_live_docs(col, now_ms())
                    .into_iter()
                    .map(Doc::to_json)
                    .collect();
                (
                    200,
                    Json::Obj(vec![
                        ("col".into(), Json::Str((*col).into())),
                        ("count".into(), Json::Int(items.len() as i64)),
                        ("items".into(), Json::Arr(items)),
                    ]),
                )
            }
            ("POST", ["col", col]) => {
                let Some(b) = body else {
                    return err(422, "missing `data` object");
                };
                let Some(data) = b.get("data").filter(|v| v.as_obj().is_some()).cloned() else {
                    return err(422, "missing `data` object");
                };
                let ttl = b.get("ttl_ms").and_then(Json::as_i64).unwrap_or(0);
                let doc = self.insert_mem((*col).into(), data, ttl, now_ms());
                if let Err(e) = self.persist() {
                    return err(500, &e);
                }
                (201, doc.to_json())
            }
            ("POST", ["col", col, "query"]) => {
                let spec = body.unwrap_or(Json::Obj(vec![]));
                match self.run_query(col, &spec) {
                    Ok(res) => (200, res),
                    Err(e) => err(400, &e),
                }
            }
            ("POST", ["col", col, "aggregate"]) => {
                let Some(b) = body else {
                    return err(422, "missing `group_by` string");
                };
                let Some(gb) = b.get("group_by").and_then(Json::as_str) else {
                    return err(422, "missing `group_by` string");
                };
                let metric = b.get("metric").and_then(Json::as_str);
                let groups = self.run_aggregate(col, gb, metric);
                (
                    200,
                    Json::Obj(vec![
                        ("col".into(), Json::Str((*col).into())),
                        ("group_by".into(), Json::Str(gb.into())),
                        ("groups".into(), groups),
                    ]),
                )
            }
            ("GET", ["col", col, id_s]) => {
                let Ok(id) = id_s.parse::<i64>() else {
                    return err(400, "invalid int param `id`");
                };
                match self.get_live_doc(col, id, now_ms()) {
                    Some(doc) => (200, doc.to_json()),
                    None => err(404, "document not found"),
                }
            }
            ("PUT", ["col", col, id_s]) => {
                let Ok(id) = id_s.parse::<i64>() else {
                    return err(400, "invalid int param `id`");
                };
                let Some(data) = body
                    .as_ref()
                    .and_then(|b| b.get("data"))
                    .filter(|v| v.as_obj().is_some())
                    .cloned()
                else {
                    return err(422, "missing `data` object");
                };
                match self.update_mem(col, id, data, now_ms()) {
                    Some(doc) => {
                        if let Err(e) = self.persist() {
                            return err(500, &e);
                        }
                        (200, doc.to_json())
                    }
                    None => err(404, "document not found"),
                }
            }
            ("DELETE", ["col", col, id_s]) => {
                let Ok(id) = id_s.parse::<i64>() else {
                    return err(400, "invalid int param `id`");
                };
                if !self.delete_mem(col, id, now_ms()) {
                    return err(404, "document not found");
                }
                if let Err(e) = self.persist() {
                    return err(500, &e);
                }
                (
                    200,
                    Json::Obj(vec![
                        ("deleted".into(), Json::Int(id)),
                        ("col".into(), Json::Str((*col).into())),
                    ]),
                )
            }
            ("POST", ["admin", "sweep"]) => match self.sweep_expired() {
                Ok(res) => (200, res),
                Err(e) => err(500, &e),
            },
            ("POST", ["admin", "batch"]) => {
                let Some(ops) = body.as_ref().and_then(|b| b.get("ops")).and_then(Json::as_arr) else {
                    return err(422, "missing `ops` list");
                };
                self.run_batch(ops)
            }
            _ => err(404, "not found"),
        }
    }
}

fn handle_conn(db: &mut MiniDocDB, stream: &mut TcpStream) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let target = parts.next().unwrap_or("/");
    let path = target.split_once('?').map(|(p, _)| p).unwrap_or(target).to_string();

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':')
            && k.trim().eq_ignore_ascii_case("content-length")
        {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }

    let (status, payload) = if content_len > 0 {
        let mut buf = vec![0u8; content_len];
        if reader.read_exact(&mut buf).is_err() {
            return;
        }
        let s = String::from_utf8_lossy(&buf);
        if s.trim().is_empty() {
            db.dispatch(&method, &path, None)
        } else {
            match parse_json(&s) {
                Ok(v) => db.dispatch(&method, &path, Some(v)),
                Err(e) => (400, Json::Obj(vec![("error".into(), Json::Str(e))])),
            }
        }
    } else {
        db.dispatch(&method, &path, None)
    };

    let body = payload.dump();
    let reason = match status {
        200 => "OK",
        201 => "Created",
        400 => "Bad Request",
        404 => "Not Found",
        422 => "Unprocessable Entity",
        _ => "Internal Server Error",
    };
    let wire = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(wire.as_bytes());
    let _ = stream.flush();
}

fn main() {
    let db_path = env::var("DB_PATH").unwrap_or_else(|_| "/tmp/minidocdb_rs.json".to_string());
    let port: u16 = env::var("PORT").ok().and_then(|s| s.parse().ok()).unwrap_or(8092);
    let mut db = MiniDocDB::load(db_path.clone());
    let listener = TcpListener::bind(("127.0.0.1", port)).expect("bind port");
    println!("MiniDocDB (Native Rust) loaded {} docs from {db_path} — listening on http://127.0.0.1:{port}", db.docs.len());
    for stream in listener.incoming().flatten() {
        let mut s = stream;
        handle_conn(&mut db, &mut s);
    }
}
