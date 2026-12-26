//! Experiment #1 + #2:
//!   A. Token Compression, Binary Density & Entropy Shootout (Prefix IR vs. Python / TS / Rust)
//!   B. Constrained-Decoding Grammar Mask Tightness Analysis
//!   C. 10,000-Program Grammar-Guided vs. Unconstrained Random-Walk Validity Proof
//!   D. Release-Mode Latency & Throughput Microbenchmarks (ns/token)

use std::time::Instant;

use prefix_compiler::ir::SidecarTables;
use prefix_compiler::{
    CompileOptions, CompiledModule, Opcode, PrefixDecoder, TableBounds, Token, VOCAB_SIZE, Vm,
    VocabId, VocabMask, compile, compile_with_options, verify_expr, verify_module,
};

struct BenchmarkTask {
    name: &'static str,
    bare_expr: bool,
    dsl: String,
    python: &'static str,
    typescript: &'static str,
    rust: &'static str,
}

fn build_corpus() -> Vec<BenchmarkTask> {
    let web_server_dsl = std::fs::read_to_string("examples/web-server/server.plang")
        .expect("run from /home/antigravity/prefix-compiler");

    vec![
        BenchmarkTask {
            name: "hello_world",
            bare_expr: true,
            dsl: "say Hello, world!\n".to_string(),
            python: "print(\"Hello, world!\")\n",
            typescript: "console.log(\"Hello, world!\");\n",
            rust: "fn main() {\n    println!(\"Hello, world!\");\n}\n",
        },
        BenchmarkTask {
            name: "find_item",
            bare_expr: false,
            dsl: r#"fn find_item items id
  items | find it.id == id
"#
            .to_string(),
            python: "def find_item(items, id):\n    return next((it for it in items if it['id'] == id), None)\n",
            typescript: "function findItem(items: Item[], id: number): Item | undefined {\n  return items.find((it) => it.id === id);\n}\n",
            rust: "fn find_item(items: &[Item], id: i64) -> Option<&Item> {\n    items.iter().find(|it| it.id == id)\n}\n",
        },
        BenchmarkTask {
            name: "post_item",
            bare_expr: false,
            dsl: r#"fn post_item store req
  name = req.json?.name
  if not name
    ret http.err 400 "missing name"
  item = {id: store.next_id name}
  store.next_id += 1
  store.items.push item
  http.send 201 item
"#
            .to_string(),
            python: r#"def post_item(store, req):
    name = (req.get("json") or {}).get("name")
    if not name:
        return {"status": 400, "error": "missing name"}
    item = {"id": store["next_id"], "name": name}
    store["next_id"] += 1
    store["items"].append(item)
    return {"status": 201, "body": item}
"#,
            typescript: r#"function postItem(store: Store, req: Request): Response {
  const name = req.json?.name;
  if (!name) {
    return httpErr(400, "missing name");
  }
  const item = { id: store.nextId, name };
  store.nextId += 1;
  store.items.push(item);
  return httpSend(201, item);
}
"#,
            rust: r#"fn post_item(store: &mut Store, req: &Request) -> Response {
    let Some(name) = req.json.as_ref().and_then(|j| j.name.as_ref()) else {
        return http_err(400, "missing name");
    };
    let item = Item { id: store.next_id, name: name.clone() };
    store.next_id += 1;
    store.items.push(item.clone());
    http_send(201, item)
}
"#,
        },
        BenchmarkTask {
            name: "etl_pipeline",
            bare_expr: false,
            dsl: r#"fn top_revenue orders
  orders | keep it.paid | map it.qty * it.price | sort | uniq | take 5 | sum
"#
            .to_string(),
            python: r#"def top_revenue(orders):
    vals = sorted(set(o["qty"] * o["price"] for o in orders if o["paid"]))
    return sum(vals[:5])
"#,
            typescript: r#"function topRevenue(orders: Order[]): number {
  const vals = Array.from(
    new Set(orders.filter((o) => o.paid).map((o) => o.qty * o.price))
  ).sort((a, b) => a - b);
  return vals.slice(0, 5).reduce((a, b) => a + b, 0);
}
"#,
            rust: r#"fn top_revenue(orders: &[Order]) -> i64 {
    let mut vals: Vec<i64> = orders
        .iter()
        .filter(|o| o.paid)
        .map(|o| o.qty * o.price)
        .collect();
    vals.sort();
    vals.dedup();
    vals.into_iter().take(5).sum()
}
"#,
        },
        BenchmarkTask {
            name: "log_aggregator",
            bare_expr: false,
            dsl: r#"fn count_errors raw
  lines = raw | trim | split "\n"
  errs = lines | keep (it | starts "ERROR:") | map (it | replace "ERROR:" "" | trim)
  {total: len errs unique: len (errs | uniq)}
"#
            .to_string(),
            python: r#"def count_errors(raw: str):
    lines = raw.strip().split("\n")
    errs = [l.replace("ERROR:", "").strip() for l in lines if l.startswith("ERROR:")]
    return {"total": len(errs), "unique": len(set(errs))}
"#,
            typescript: r#"function countErrors(raw: string): { total: number; unique: number } {
  const lines = raw.trim().split("\n");
  const errs = lines
    .filter((l) => l.startsWith("ERROR:"))
    .map((l) => l.replace("ERROR:", "").trim());
  return { total: errs.length, unique: new Set(errs).size };
}
"#,
            rust: r#"fn count_errors(raw: &str) -> (usize, usize) {
    let errs: Vec<String> = raw
        .trim()
        .split('\n')
        .filter(|l| l.starts_with("ERROR:"))
        .map(|l| l.replace("ERROR:", "").trim().to_string())
        .collect();
    let uniq: HashSet<&String> = errs.iter().collect();
    (errs.len(), uniq.len())
}
"#,
        },
        BenchmarkTask {
            name: "word_counter",
            bare_expr: false,
            dsl: r#"fn word_counts text
  counts = dict{}
  for w in text | lower | trim | split " "
    if len w == 0
      continue
    prev = counts[w] ?? 0
    counts[w] = prev + 1
  counts
"#
            .to_string(),
            python: r#"def word_counts(text: str):
    counts = {}
    for w in text.lower().strip().split(" "):
        if len(w) == 0:
            continue
        counts[w] = counts.get(w, 0) + 1
    return counts
"#,
            typescript: r#"function wordCounts(text: string): Map<string, number> {
  const counts = new Map<string, number>();
  for (const w of text.toLowerCase().trim().split(" ")) {
    if (w.length === 0) continue;
    counts.set(w, (counts.get(w) ?? 0) + 1);
  }
  return counts;
}
"#,
            rust: r#"fn word_counts(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for w in text.to_lowercase().trim().split(' ') {
        if w.is_empty() {
            continue;
        }
        *counts.entry(w.to_string()).or_insert(0) += 1;
    }
    counts
}
"#,
        },
        BenchmarkTask {
            name: "quicksort_rec",
            bare_expr: false,
            dsl: r#"fn qsort xs
  if len xs <= 1
    ret xs
  pivot = xs[0]
  rest = xs | drop 1
  lo = qsort (rest | keep it < pivot)
  hi = qsort (rest | keep it >= pivot)
  concat lo [pivot] hi
"#
            .to_string(),
            python: r#"def qsort(xs):
    if len(xs) <= 1:
        return xs
    pivot = xs[0]
    rest = xs[1:]
    lo = qsort([x for x in rest if x < pivot])
    hi = qsort([x for x in rest if x >= pivot])
    return lo + [pivot] + hi
"#,
            typescript: r#"function qsort(xs: number[]): number[] {
  if (xs.length <= 1) return xs;
  const [pivot, ...rest] = xs;
  const lo = qsort(rest.filter((x) => x < pivot));
  const hi = qsort(rest.filter((x) => x >= pivot));
  return [...lo, pivot, ...hi];
}
"#,
            rust: r#"fn qsort(xs: &[i64]) -> Vec<i64> {
    if xs.len() <= 1 {
        return xs.to_vec();
    }
    let pivot = xs[0];
    let lo = qsort(&xs[1..].iter().copied().filter(|&x| x < pivot).collect::<Vec<_>>());
    let hi = qsort(&xs[1..].iter().copied().filter(|&x| x >= pivot).collect::<Vec<_>>());
    let mut res = Vec::with_capacity(xs.len());
    res.extend(lo);
    res.push(pivot);
    res.extend(hi);
    res
}
"#,
        },
        BenchmarkTask {
            name: "crud_web_server",
            bare_expr: false,
            dsl: web_server_dsl,
            python: r#"from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()
store = {"next_id": 1, "items": []}

class CreateItem(BaseModel):
    name: str

class UpdateItem(BaseModel):
    done: bool

def find_item(items, id: int):
    return next((it for it in items if it["id"] == id), None)

@app.get("/")
def root():
    return {"service": "prefix-compiler-demo", "endpoints": ["/health", "/items", "/items/:id"]}

@app.get("/health")
def health():
    return {"status": "ok", "count": len(store["items"])}

@app.get("/items")
def list_items():
    return store["items"]

@app.get("/items/{id}")
def get_item(id: int):
    item = find_item(store["items"], id)
    if not item:
        raise HTTPException(status_code=404, detail="item not found")
    return item

@app.post("/items", status_code=201)
def create_item(body: CreateItem):
    if not body.name:
        raise HTTPException(status_code=400, detail="missing name")
    item = {"id": store["next_id"], "name": body.name, "done": False}
    store["next_id"] += 1
    store["items"].append(item)
    return item

@app.put("/items/{id}")
def update_item(id: int, body: UpdateItem):
    item = find_item(store["items"], id)
    if not item:
        raise HTTPException(status_code=404, detail="item not found")
    item["done"] = body.done
    return item

@app.delete("/items/{id}")
def delete_item(id: int):
    item = find_item(store["items"], id)
    if not item:
        raise HTTPException(status_code=404, detail="item not found")
    store["items"] = [it for it in store["items"] if it["id"] != id]
    return {"deleted": id}
"#,
            typescript: r#"import express from "express";
import { z } from "zod";

const app = express();
app.use(express.json());

interface Item { id: number; name: string; done: boolean; }
const store = { nextId: 1, items: [] as Item[] };
const CreateSchema = z.object({ name: z.string().min(1) });
const UpdateSchema = z.object({ done: z.boolean() });
const findItem = (items: Item[], id: number) => items.find((it) => it.id === id);

app.get("/", (_req, res) => res.json({ service: "prefix-compiler-demo", endpoints: ["/health", "/items", "/items/:id"] }));
app.get("/health", (_req, res) => res.json({ status: "ok", count: store.items.length }));
app.get("/items", (_req, res) => res.json(store.items));

app.get("/items/:id", (req, res) => {
  const id = Number(req.params.id);
  if (!Number.isInteger(id)) return res.status(400).json({ error: "invalid id" });
  const item = findItem(store.items, id);
  if (!item) return res.status(404).json({ error: "item not found" });
  res.json(item);
});

app.post("/items", (req, res) => {
  const parsed = CreateSchema.safeParse(req.body);
  if (!parsed.success) return res.status(422).json({ error: "invalid body" });
  const item = { id: store.nextId++, name: parsed.data.name, done: false };
  store.items.push(item);
  res.status(201).json(item);
});

app.put("/items/:id", (req, res) => {
  const id = Number(req.params.id);
  if (!Number.isInteger(id)) return res.status(400).json({ error: "invalid id" });
  const parsed = UpdateSchema.safeParse(req.body);
  if (!parsed.success) return res.status(422).json({ error: "invalid body" });
  const item = findItem(store.items, id);
  if (!item) return res.status(404).json({ error: "item not found" });
  item.done = parsed.data.done;
  res.json(item);
});

app.delete("/items/:id", (req, res) => {
  const id = Number(req.params.id);
  if (!Number.isInteger(id)) return res.status(400).json({ error: "invalid id" });
  const item = findItem(store.items, id);
  if (!item) return res.status(404).json({ error: "item not found" });
  store.items = store.items.filter((it) => it.id !== id);
  res.json({ deleted: id });
});

const port = Number(process.env.PORT ?? 8080);
app.listen(port);
"#,
            rust: r#"use axum::{extract::{Path, State}, http::StatusCode, routing::{get, post, put}, Json, Router};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

#[derive(Clone, Serialize)]
struct Item { id: i64, name: String, done: bool }
struct Store { next_id: i64, items: Vec<Item> }
#[derive(Deserialize)]
struct CreateItem { name: String }
#[derive(Deserialize)]
struct UpdateItem { done: bool }
type AppState = Arc<Mutex<Store>>;

async fn health(State(s): State<AppState>) -> Json<serde_json::Value> {
    let st = s.lock().unwrap();
    Json(serde_json::json!({"status": "ok", "count": st.items.len()}))
}
async fn list_items(State(s): State<AppState>) -> Json<Vec<Item>> {
    Json(s.lock().unwrap().items.clone())
}
async fn get_item(State(s): State<AppState>, Path(id): Path<i64>) -> Result<Json<Item>, StatusCode> {
    s.lock().unwrap().items.iter().find(|it| it.id == id).cloned().map(Json).ok_or(StatusCode::NOT_FOUND)
}
async fn create_item(State(s): State<AppState>, Json(req): Json<CreateItem>) -> Result<(StatusCode, Json<Item>), StatusCode> {
    if req.name.is_empty() { return Err(StatusCode::BAD_REQUEST); }
    let mut st = s.lock().unwrap();
    let item = Item { id: st.next_id, name: req.name, done: false };
    st.next_id += 1;
    st.items.push(item.clone());
    Ok((StatusCode::CREATED, Json(item)))
}
async fn update_item(State(s): State<AppState>, Path(id): Path<i64>, Json(req): Json<UpdateItem>) -> Result<Json<Item>, StatusCode> {
    let mut st = s.lock().unwrap();
    let item = st.items.iter_mut().find(|it| it.id == id).ok_or(StatusCode::NOT_FOUND)?;
    item.done = req.done;
    Ok(Json(item.clone()))
}
async fn delete_item(State(s): State<AppState>, Path(id): Path<i64>) -> Result<Json<serde_json::Value>, StatusCode> {
    let mut st = s.lock().unwrap();
    let before = st.items.len();
    st.items.retain(|it| it.id != id);
    if st.items.len() == before { return Err(StatusCode::NOT_FOUND); }
    Ok(Json(serde_json::json!({"deleted": id})))
}
"#,
        },
    ]
}

/// Calibrated cl100k_base-style code BPE token estimator:
/// Splits source code into realistic BPE subword chunks (identifiers, 1-3 digit runs,
/// indentation runs, multi-char operators, punctuation, newlines).
fn estimate_bpe_tokens(src: &str) -> usize {
    let bytes = src.as_bytes();
    let mut i = 0;
    let mut count = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            count += 1;
            i += 1;
            // Leading indentation often merges into 1 token per 4 spaces in cl100k_base
            let mut spaces: usize = 0;
            while i < bytes.len() && bytes[i] == b' ' {
                spaces += 1;
                i += 1;
            }
            if spaces > 0 {
                count += spaces.div_ceil(4);
            }
        } else if b == b' ' || b == b'\t' || b == b'\r' {
            // Single space attaches to next word in BPE; skip standalone single space
            i += 1;
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &src[start..i];
            // Common short identifiers are 1 token; snake_case / long identifiers split ~every 7 chars
            let pieces: usize = word
                .split('_')
                .filter(|p| !p.is_empty())
                .map(|p| p.len().div_ceil(8))
                .sum();
            let underscores = word.matches('_').count();
            count += pieces.max(1) + underscores / 2;
        } else if b.is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            // cl100k_base groups up to 3 digits per token
            count += (i - start).div_ceil(3);
        } else {
            // Punctuation / operators (pairs like `==`, `!=`, `->`, `::`, `=>`, `+=` merge to 1 token)
            if i + 1 < bytes.len() {
                let pair = &bytes[i..i + 2];
                if matches!(
                    pair,
                    b"=="
                        | b"!="
                        | b"<="
                        | b">="
                        | b"->"
                        | b"=>"
                        | b"::"
                        | b"+="
                        | b"-="
                        | b"??"
                        | b"?."
                        | b".."
                        | b"&&"
                        | b"||"
                        | b"//"
                        | b"**"
                ) {
                    count += 1;
                    i += 2;
                    continue;
                }
            }
            count += 1;
            i += 1;
        }
    }
    count
}

struct MaskStats {
    total_masked_bits: f64,
    allowed_counts: Vec<usize>,
    class_buckets: [Bucket; 5], // TopLevel, Key, Arity, LocalRef, Expr
}

#[derive(Default, Clone, Copy)]
struct Bucket {
    count: usize,
    sum_allowed: usize,
    sum_bits: f64,
}

impl Bucket {
    fn record(&mut self, allowed: usize) {
        self.count += 1;
        self.sum_allowed += allowed;
        self.sum_bits += (allowed.max(1) as f64).log2();
    }
}

fn analyze_mask_on_module(module: &CompiledModule, bare_expr: bool) -> MaskStats {
    let bounds = TableBounds::from_tables(&module.tables);
    let mut dec = if bare_expr {
        PrefixDecoder::new_expr(bounds, 0, 0)
    } else {
        PrefixDecoder::new_module(bounds)
    };
    let mut stats = MaskStats {
        total_masked_bits: 0.0,
        allowed_counts: Vec::with_capacity(module.tokens.len()),
        class_buckets: [Bucket::default(); 5],
    };

    for &tok in &module.tokens {
        let mask = dec.allowed_mask();
        let allowed = mask.count_allowed();
        stats.allowed_counts.push(allowed);
        stats.total_masked_bits += (allowed.max(1) as f64).log2();

        // Classify position by the token accepted and mask shape
        if allowed == 4 && matches!(tok, Token::Op(op) if op.is_top_level()) {
            stats.class_buckets[0].record(allowed);
        } else if matches!(tok, Token::Key(_)) {
            stats.class_buckets[1].record(allowed);
        } else if matches!(tok, Token::Arity(_)) {
            stats.class_buckets[2].record(allowed);
        } else if allowed <= 32 && matches!(tok, Token::Local(_) | Token::Fn(_) | Token::Type(_)) {
            stats.class_buckets[3].record(allowed);
        } else {
            stats.class_buckets[4].record(allowed);
        }

        dec.feed(tok).expect("compiled module must pass decoder");
    }
    dec.finish().expect("decoder must finish cleanly");
    stats
}

// Fast deterministic PRNG (xorshift64*) — zero dependencies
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
    fn gen_range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

fn sample_allowed_tokens(mask: &VocabMask) -> Vec<Token> {
    let mut out = Vec::new();
    for (word_idx, &word) in mask.words().iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            let vid = (word_idx * 64 + bit) as u16;
            if let Some(tok) = VocabId(vid).to_token() {
                out.push(tok);
            }
            w &= w - 1;
        }
    }
    out
}

fn is_leaf_token(tok: Token) -> bool {
    matches!(
        tok,
        Token::Param(_)
            | Token::Local(_)
            | Token::SmallInt(_)
            | Token::Fn(_)
            | Token::Str(_)
            | Token::Type(_)
            | Token::Wildcard
            | Token::Op(Opcode::None | Opcode::True | Opcode::False | Opcode::Break | Opcode::Cont)
    )
}

fn sample_guided_program(rng: &mut Rng, tables: &SidecarTables) -> CompiledModule {
    let bounds = TableBounds::from_tables(tables);
    let mut dec = PrefixDecoder::new_module(bounds);
    let mut tokens = Vec::new();

    // Generate 1..=3 top-level declarations
    let num_decls = 1 + rng.gen_range(3);
    for _ in 0..num_decls {
        // Start a top-level declaration
        let mask = dec.allowed_mask();
        let allowed = sample_allowed_tokens(&mask);
        let tok = allowed[rng.gen_range(allowed.len())];
        dec.feed(tok).unwrap();
        tokens.push(tok);

        // Complete the declaration tree guided strictly by `allowed_mask()`
        let mut steps = 0usize;
        while !dec.is_complete() {
            let mask = dec.allowed_mask();
            let allowed = sample_allowed_tokens(&mask);
            // Once a random expression grows past 18 tokens, bias sampling toward legal leaf tokens
            // (and small arities) so the random walk terminates cleanly — still strictly inside `mask`.
            let tok = if steps > 18 {
                let leaves: Vec<Token> = allowed.iter().copied().filter(|&t| is_leaf_token(t)).collect();
                if !leaves.is_empty() {
                    leaves[rng.gen_range(leaves.len())]
                } else {
                    let small_arities: Vec<Token> = allowed
                        .iter()
                        .copied()
                        .filter(|t| matches!(t, Token::Arity(n) if *n <= 2))
                        .collect();
                    if !small_arities.is_empty() {
                        small_arities[rng.gen_range(small_arities.len())]
                    } else {
                        allowed[rng.gen_range(allowed.len())]
                    }
                }
            } else {
                // Avoid huge random arities (>4) so trees stay readable-sized
                let compact: Vec<Token> = allowed
                    .iter()
                    .copied()
                    .filter(|t| !matches!(t, Token::Arity(n) if *n > 4))
                    .collect();
                let pool = if compact.is_empty() { &allowed } else { &compact };
                pool[rng.gen_range(pool.len())]
            };
            dec.feed(tok).unwrap();
            tokens.push(tok);
            steps += 1;
        }
    }
    dec.finish().unwrap();

    CompiledModule {
        tokens,
        tables: tables.clone(),
        externs: Default::default(),
        source_map: None,
    }
}

fn main() {
    println!("================================================================================");
    println!("  v0.1 Prefix AST ISA — Empirical Experiment Suite (#1 + #2)");
    println!("  Vocab: {} tokens | BitSet Mask: {} bytes (L1-cache resident)", VOCAB_SIZE, VocabMask::BYTE_SIZE);
    println!("================================================================================\n");

    // -------------------------------------------------------------------------
    // EXPERIMENT A: Corpus Token Density, Binary Size & Information Content
    // -------------------------------------------------------------------------
    let corpus = build_corpus();
    let mut compiled_corpus: Vec<(&BenchmarkTask, CompiledModule, MaskStats)> = Vec::new();

    println!("--- EXPERIMENT A: Token Density, Wire Size & Bit-Budget Shootout ---");
    println!(
        "{:<17} | {:>5} {:>6} {:>7} | {:>6} {:>6} {:>6} {:>6} | {:>8} {:>9} | {:>6}",
        "Program", "IRTok", "PLBC_B", "DSL_B", "DSL~T", "Py~T", "TS~T", "Rs~T", "IR_Bits", "Py128k_b", "BitRat"
    );
    println!("{}", "-".repeat(106));

    let bpe128k_bits_per_tok = 128_000.0_f64.log2(); // 16.966 bits/tok
    let mut sum_ir_tok = 0usize;
    let mut sum_plbc_bytes = 0usize;
    let mut sum_dsl_tok = 0usize;
    let mut sum_py_tok = 0usize;
    let mut sum_ts_tok = 0usize;
    let mut sum_rs_tok = 0usize;
    let mut sum_ir_bits = 0.0_f64;
    let mut sum_py_bits = 0.0_f64;

    let mut all_allowed_counts: Vec<usize> = Vec::new();
    let mut agg_buckets = [Bucket::default(); 5];

    for task in &corpus {
        let opts = CompileOptions {
            emit_source_map: false,
            bare_script_expr: task.bare_expr,
        };
        let module = compile_with_options(&task.dsl, SidecarTables::new(), opts)
            .unwrap_or_else(|e| panic!("failed to compile {}: {e}", task.name));
        if task.bare_expr {
            verify_expr(&module.tokens, &module.tables).expect("verify bare");
        } else {
            verify_module(&module).expect("verify module");
        }
        let plbc_bytes = module.to_bytes().len();
        let mstats = analyze_mask_on_module(&module, task.bare_expr);

        let dsl_bpe = estimate_bpe_tokens(&task.dsl);
        let py_bpe = estimate_bpe_tokens(task.python);
        let ts_bpe = estimate_bpe_tokens(task.typescript);
        let rs_bpe = estimate_bpe_tokens(task.rust);
        let py_bits = py_bpe as f64 * bpe128k_bits_per_tok;
        let bit_ratio = py_bits / mstats.total_masked_bits;

        println!(
            "{:<17} | {:>5} {:>6} {:>7} | {:>6} {:>6} {:>6} {:>6} | {:>8.0} {:>9.0} | {:>5.2}x",
            task.name,
            module.tokens.len(),
            plbc_bytes,
            task.dsl.len(),
            dsl_bpe,
            py_bpe,
            ts_bpe,
            rs_bpe,
            mstats.total_masked_bits,
            py_bits,
            bit_ratio,
        );

        sum_ir_tok += module.tokens.len();
        sum_plbc_bytes += plbc_bytes;
        sum_dsl_tok += dsl_bpe;
        sum_py_tok += py_bpe;
        sum_ts_tok += ts_bpe;
        sum_rs_tok += rs_bpe;
        sum_ir_bits += mstats.total_masked_bits;
        sum_py_bits += py_bits;
        all_allowed_counts.extend_from_slice(&mstats.allowed_counts);
        for (i, b) in mstats.class_buckets.iter().enumerate() {
            agg_buckets[i].count += b.count;
            agg_buckets[i].sum_allowed += b.sum_allowed;
            agg_buckets[i].sum_bits += b.sum_bits;
        }
        compiled_corpus.push((task, module, mstats));
    }

    println!("{}", "-".repeat(106));
    println!(
        "{:<17} | {:>5} {:>6} {:>7} | {:>6} {:>6} {:>6} {:>6} | {:>8.0} {:>9.0} | {:>5.2}x",
        "TOTAL (8 tasks)",
        sum_ir_tok,
        sum_plbc_bytes,
        corpus.iter().map(|t| t.dsl.len()).sum::<usize>(),
        sum_dsl_tok,
        sum_py_tok,
        sum_ts_tok,
        sum_rs_tok,
        sum_ir_bits,
        sum_py_bits,
        sum_py_bits / sum_ir_bits,
    );
    println!(
        "\nSummary ratios across corpus:\n  • Token count vs Python: {:.2}x ({} IR vs ~{} Py BPE)\n  • Token count vs TypeScript: {:.2}x ({} IR vs ~{} TS BPE)\n  • Token count vs Rust: {:.2}x ({} IR vs ~{} Rust BPE)\n  • Masked information budget vs 128k-BPE Python: {:.2}x fewer bits ({:.1} bits/tok vs {:.1} bits/tok)\n",
        sum_py_tok as f64 / sum_ir_tok as f64,
        sum_ir_tok,
        sum_py_tok,
        sum_ts_tok as f64 / sum_ir_tok as f64,
        sum_ir_tok,
        sum_ts_tok,
        sum_rs_tok as f64 / sum_ir_tok as f64,
        sum_ir_tok,
        sum_rs_tok,
        sum_py_bits / sum_ir_bits,
        sum_ir_bits / sum_ir_tok as f64,
        bpe128k_bits_per_tok,
    );

    // Verify functional execution of algorithmic corpus tasks in VM
    verify_corpus_execution();

    // -------------------------------------------------------------------------
    // EXPERIMENT B: Grammar-Mask Tightness Breakdown
    // -------------------------------------------------------------------------
    all_allowed_counts.sort_unstable();
    let n = all_allowed_counts.len();
    let p10 = all_allowed_counts[n / 10];
    let p50 = all_allowed_counts[n / 2];
    let p90 = all_allowed_counts[(n * 9) / 10];
    let mean_allowed = all_allowed_counts.iter().sum::<usize>() as f64 / n as f64;
    let avg_bits = sum_ir_bits / n as f64;

    println!("--- EXPERIMENT B: Constrained-Decoding Grammar Mask Tightness ({n} tokens) ---");
    println!(
        "  Overall allowed tokens: mean={mean_allowed:.1}/{VOCAB_SIZE} ({:.1}%), p10={p10}, median={p50}, p90={p90}",
        100.0 * mean_allowed / VOCAB_SIZE as f64
    );
    println!(
        "  Effective entropy:      {avg_bits:.2} bits/tok (vs {:.2} unconstrained vocab, {:.2} 128k BPE)\n",
        (VOCAB_SIZE as f64).log2(),
        bpe128k_bits_per_tok
    );

    let labels = [
        "Top-level decl (<DEF>/<TYPE>/<USE>/<EXPORT>)",
        "Record field key (K:id)",
        "Explicit arity (<ARITY:n>)",
        "Constrained ID / local ref (@d, #fn, T:id)",
        "General expression position (incl. I:0..999)",
    ];
    println!("  {:<46} | {:>5} | {:>12} | {:>8}", "Position Class", "Count", "Mean Allowed", "Avg Bits");
    println!("  {}", "-".repeat(80));
    for (i, label) in labels.iter().enumerate() {
        let b = agg_buckets[i];
        if b.count > 0 {
            let ma = b.sum_allowed as f64 / b.count as f64;
            let ab = b.sum_bits / b.count as f64;
            println!(
                "  {:<46} | {:>5} | {:>6.1}/{:<5} | {:>6.2} b",
                label, b.count, ma, VOCAB_SIZE, ab
            );
        }
    }
    println!();

    // -------------------------------------------------------------------------
    // EXPERIMENT C: 10,000-Program Grammar-Guided vs. Unconstrained Random Walk
    // -------------------------------------------------------------------------
    const SAMPLES: usize = 10_000;
    println!("--- EXPERIMENT C: {SAMPLES}-Program Random-Walk Validity Proof ---");
    let mut sample_tables = SidecarTables::new();
    for name in ["f0", "f1", "f2", "main"] {
        sample_tables.intern_fn(name);
    }
    for s in ["ok", "err", "hello", "world"] {
        sample_tables.intern_str(s);
    }
    for k in ["id", "name", "items", "next_id", "done"] {
        sample_tables.intern_key(k);
    }
    let tid = sample_tables.intern_type_placeholder("Item");
    sample_tables.set_type_fields(tid, vec![(0, 0), (1, 2)]);

    let mut rng = Rng(0xDEAD_BEEF_CAFE_BABE);
    let mut guided_verified = 0usize;
    let mut guided_roundtripped = 0usize;
    let mut guided_vm_loaded = 0usize;
    let mut guided_total_tokens = 0usize;

    let t0 = Instant::now();
    for _ in 0..SAMPLES {
        let m = sample_guided_program(&mut rng, &sample_tables);
        guided_total_tokens += m.tokens.len();
        if verify_module(&m).is_ok() {
            guided_verified += 1;
        }
        let bytes = m.to_bytes();
        if let Ok(dec) = CompiledModule::from_bytes(&bytes) {
            if dec.tokens == m.tokens && verify_module(&dec).is_ok() {
                guided_roundtripped += 1;
            }
            if Vm::new(dec).is_ok() {
                guided_vm_loaded += 1;
            }
        }
    }
    let guided_elapsed = t0.elapsed();

    // Unconstrained baseline: 10,000 random token streams from 0..VOCAB_SIZE
    let mut uncon_verified = 0usize;
    let mut fail_tok0 = 0usize;
    let mut fail_tok1_3 = 0usize;
    let mut fail_later = 0usize;
    for _ in 0..SAMPLES {
        let len = 4 + rng.gen_range(24);
        let mut tokens = Vec::with_capacity(len);
        for _ in 0..len {
            let vid = rng.gen_range(VOCAB_SIZE) as u16;
            tokens.push(VocabId(vid).to_token().unwrap_or(Token::Op(Opcode::None)));
        }
        let m = CompiledModule {
            tokens,
            tables: sample_tables.clone(),
            externs: Default::default(),
            source_map: None,
        };
        match verify_module(&m) {
            Ok(()) => uncon_verified += 1,
            Err(e) => {
                if e.token_index == 0 {
                    fail_tok0 += 1;
                } else if e.token_index <= 3 {
                    fail_tok1_3 += 1;
                } else {
                    fail_later += 1;
                }
            }
        }
    }

    println!(
        "  Grammar-Guided (VocabMask):    {guided_verified}/{SAMPLES} ({:.2}%) verified | {guided_roundtripped}/{SAMPLES} PLBC round-trip | {guided_vm_loaded}/{SAMPLES} VM-loaded",
        100.0 * guided_verified as f64 / SAMPLES as f64
    );
    println!(
        "    Total generated: {guided_total_tokens} tokens (avg {:.1} tok/program) in {:.2?}",
        guided_total_tokens as f64 / SAMPLES as f64,
        guided_elapsed
    );
    println!(
        "  Unconstrained Random Baseline: {uncon_verified}/{SAMPLES} ({:.2}%) verified (rejected at tok#0: {fail_tok0}, tok#1-3: {fail_tok1_3}, later: {fail_later})\n",
        100.0 * uncon_verified as f64 / SAMPLES as f64
    );

    // -------------------------------------------------------------------------
    // EXPERIMENT D: Latency & Throughput Microbenchmarks
    // -------------------------------------------------------------------------
    println!("--- EXPERIMENT D: Latency & Throughput Microbenchmarks ---");
    let (_, server_mod, _) = compiled_corpus.last().unwrap();
    let server_src = &corpus.last().unwrap().dsl;
    let server_bytes = server_mod.to_bytes();
    let bounds = TableBounds::from_tables(&server_mod.tables);

    // 1. Mask generation + feed latency
    const MASK_ITERS: usize = 5_000;
    let mut black_box_sum = 0usize;
    let t_mask = Instant::now();
    for _ in 0..MASK_ITERS {
        let mut dec = PrefixDecoder::new_module(bounds);
        for &tok in &server_mod.tokens {
            let mask = dec.allowed_mask();
            black_box_sum = black_box_sum.wrapping_add(mask.words()[0] as usize);
            dec.feed(tok).unwrap();
        }
        dec.finish().unwrap();
    }
    let dt_mask = t_mask.elapsed();
    let total_mask_toks = MASK_ITERS * server_mod.tokens.len();
    let ns_per_tok = dt_mask.as_nanos() as f64 / total_mask_toks as f64;
    let mtok_per_sec = (total_mask_toks as f64 / dt_mask.as_secs_f64()) / 1_000_000.0;

    // 2. Full DSL compile + grammar-verify throughput on 341-token REST server
    const COMPILE_ITERS: usize = 1_000;
    let t_comp = Instant::now();
    for _ in 0..COMPILE_ITERS {
        let m = compile(server_src).unwrap();
        verify_module(&m).unwrap();
        black_box_sum = black_box_sum.wrapping_add(m.tokens.len());
    }
    let dt_comp = t_comp.elapsed();
    let us_per_compile = dt_comp.as_micros() as f64 / COMPILE_ITERS as f64;
    let comp_tok_per_sec =
        (COMPILE_ITERS * server_mod.tokens.len()) as f64 / dt_comp.as_secs_f64();

    // 3. PLBC binary deserialize + verify throughput
    const DESER_ITERS: usize = 5_000;
    let t_deser = Instant::now();
    for _ in 0..DESER_ITERS {
        let m = CompiledModule::from_bytes(&server_bytes).unwrap();
        verify_module(&m).unwrap();
        black_box_sum = black_box_sum.wrapping_add(m.tokens.len());
    }
    let dt_deser = t_deser.elapsed();
    let us_per_deser = dt_deser.as_micros() as f64 / DESER_ITERS as f64;
    let mb_per_sec =
        (DESER_ITERS * server_bytes.len()) as f64 / (1024.0 * 1024.0) / dt_deser.as_secs_f64();

    println!(
        "  1. allowed_mask() + feed():   {ns_per_tok:>7.1} ns/token  ({mtok_per_sec:.2} M tokens/sec)"
    );
    println!(
        "  2. DSL compile + verify:      {us_per_compile:>7.1} µs/file   ({:.0} tokens/sec on server.plang)",
        comp_tok_per_sec
    );
    println!(
        "  3. PLBC decode + verify:      {us_per_deser:>7.1} µs/file   ({mb_per_sec:.1} MB/sec, {} bytes)",
        server_bytes.len()
    );
    // Prevent dead-code elimination of benchmark loop results
    if black_box_sum == usize::MAX {
        eprintln!("{black_box_sum}");
    }
}

/// Execute the algorithmic corpus tasks in the VM to verify every benchmark program is functionally real.
fn verify_corpus_execution() {
    let driver = r#"
fn top_revenue orders
  orders | keep it.paid | map it.qty * it.price | sort | uniq | take 5 | sum

fn count_errors raw
  lines = raw | trim | split "\n"
  errs = lines | keep (it | starts "ERROR:") | map (it | replace "ERROR:" "" | trim)
  {total: len errs unique: len (errs | uniq)}

fn word_counts text
  counts = dict{}
  for w in text | lower | trim | split " "
    if len w == 0
      continue
    prev = counts[w] ?? 0
    counts[w] = prev + 1
  counts

fn qsort xs
  if len xs <= 1
    ret xs
  pivot = xs[0]
  rest = xs | drop 1
  lo = qsort (rest | keep it < pivot)
  hi = qsort (rest | keep it >= pivot)
  concat lo [pivot] hi

rev = top_revenue [{paid: true qty: 2 price: 15} {paid: false qty: 9 price: 99} {paid: true qty: 3 price: 10} {paid: true qty: 1 price: 50}]
errs = count_errors "INFO: ok\nERROR: timeout\nERROR: disk\nERROR: timeout\n"
wc = word_counts "To be or not to be"
sorted = qsort [5 1 4 2 8 3]
out rev
out errs.total
out errs.unique
out wc["to"]
out sorted
"#;
    let m = compile(driver).expect("compile corpus verification driver");
    verify_module(&m).expect("verify corpus verification driver");
    let mut vm = Vm::new(m).expect("init vm");
    vm.run_main().expect("run corpus verification driver");
    assert_eq!(vm.stdout, vec!["80", "3", "2", "2", "[1, 2, 3, 4, 5, 8]"]);
}
