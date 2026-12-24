//! Verified synthetic dataset generator for fine-tuning Qwen3.5-9B (Path 1: English DSL via mlx-lm,
//! Path 2: Native 4,120-token Prefix IR with VocabMask).
//!
//! Every generated example is compiled, verified with `verify_module`, and executed against its
//! VM test driver before being written to disk — guaranteeing 100% valid training & eval data.
//!
//! Usage:
//!   cargo run --release --example gen_dataset -- --out training/data --count 2000 --seed 42

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use prefix_compiler::{Vm, VocabId, compile, verify_module};

pub const SYSTEM_PROMPT: &str = concat!(
    "You are an expert programmer in the v0.1 Prefix DSL (indentation-based English DSL). ",
    "Output ONLY valid v0.1 DSL code with no markdown fences or explanation.\n",
    "Core rules: indentation blocks (2 spaces); `use mod` / `pub fn` / `pub type` for modules; `fn name p0 p1` for functions; `fn x -> expr` for closures; ",
    "`x = val` binds/reassigns; `+=` etc. mutate; `ret expr` returns early; `if`/`elif`/`else`, `match x` (`pat -> expr`), ",
    "`for x in iter`, `while cond`, `try`/`catch e`/`fail`, `defer`; `say raw text` and `out expr`; ",
    "arithmetic `+ - * / // % ** -` is strictly numeric; string interpolation `\"$a\"` / `\"${a + b}\"`; ",
    "lists `[a b]`, records `{a: 1 b}`, dicts `dict{\"k\": v}`, ranges `0..n`, slices `xs[a..b]`, `len xs`, `x in xs`, `xs.push v`, `obj?.k`, `a ?? b`; ",
    "pipes `xs | keep it > 0 | map it * 2 | find it.id == id | fold 0 fn a b -> a + b | sort | uniq | take n | drop n | concat ys | rev | zip ys | enum | sum`; ",
    "records/dicts `keys`, `vals`, `copy`, `merge`; ",
    "strings `split`, `join`, `trim`, `lower`, `upper`, `replace`, `starts`, `ends`, `index`, `repeat`; ",
    "http routes `get \"/path/:id:int\" req`, `post \"/path\" {name: str} req`, `http.send 200 body`, `http.err 400 \"msg\"`; ",
    "json `json.parse`, `json.dump`; math/conversions `int`, `float`, `str`, `bool`, `abs`, `min`, `max`, `round`, `floor`, `ceil`, `sqrt`, `clamp`."
);

struct Sample {
    category: &'static str,
    prompt: String,
    dsl: String,
    test_driver: String,
    expected_stdout: Vec<String>,
}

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
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo)
    }
    fn irange(&mut self, lo: i64, hi: i64) -> i64 {
        lo + ((self.next_u64() as usize) % ((hi - lo) as usize)) as i64
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.range(0, items.len())]
    }
}

const NUM_FAMILIES: usize = 17;

fn gen_sample(rng: &mut Rng, family: usize) -> Sample {
    match family % NUM_FAMILIES {
        0 => gen_math_fn(rng),
        1 => gen_find_record(rng),
        2 => gen_collection_pipe(rng),
        3 => gen_concat_task(rng),
        4 => gen_string_pipeline(rng),
        5 => gen_stateful_handler(rng),
        6 => gen_dict_counter(rng),
        7 => gen_boxed_closure(rng),
        8 => gen_loop_control(rng),
        9 => gen_match_schema(rng),
        10 => gen_try_defer(rng),
        11 => gen_recursion(rng),
        12 => gen_json_task(rng),
        13 => gen_http_route_task(rng),
        14 => gen_math_clamp_sqrt(rng),
        15 => gen_records_merge_copy(rng),
        _ => gen_seq_rev_zip_enum_str(rng),
    }
}

fn gen_math_fn(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["compute", "scale_val", "score_of", "adjust", "calc_metric"]);
    let a = rng.irange(2, 12);
    let b = rng.irange(1, 25);
    let d = rng.irange(2, 7);
    let x1 = rng.irange(3, 40);
    let x2 = rng.irange(-20, 15);
    let variant = rng.range(0, 3);

    match variant {
        0 => {
            let prompt = format!(
                "Write a function `{fname} x` that returns `(x * {a} + {b}) // {d}`."
            );
            let dsl = format!("fn {fname} x\n  (x * {a} + {b}) // {d}\n");
            let driver = format!("out {fname} {x1}\nout {fname} ({x2})\n");
            let exp = vec![
                ((x1 * a + b) / d).to_string(),
                ((x2 * a + b) / d).to_string(),
            ];
            Sample {
                category: "math",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: exp,
            }
        }
        1 => {
            let lo = rng.irange(0, 10);
            let hi = rng.irange(20, 60);
            let prompt = format!(
                "Write a function `{fname} x` that clamps `x` into the closed range `[{lo}, {hi}]` using `min` and `max`."
            );
            let dsl = format!("fn {fname} x\n  min(max(x, {lo}), {hi})\n");
            let t1 = lo - 5;
            let t2 = (lo + hi) / 2;
            let t3 = hi + 10;
            let driver = format!("out {fname} ({t1})\nout {fname} {t2}\nout {fname} {t3}\n");
            let exp = vec![lo.to_string(), t2.to_string(), hi.to_string()];
            Sample {
                category: "math",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: exp,
            }
        }
        _ => {
            let prompt = format!(
                "Write a function `{fname} x y` that returns `abs(x - y) + (x % {d})`."
            );
            let dsl = format!("fn {fname} x y\n  abs(x - y) + (x % {d})\n");
            let y1 = rng.irange(1, 30);
            let driver = format!("out {fname} {x1} {y1}\n");
            let exp = vec![((x1 - y1).abs() + (x1 % d)).to_string()];
            Sample {
                category: "math",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: exp,
            }
        }
    }
}

fn gen_find_record(rng: &mut Rng) -> Sample {
    let col = *rng.pick(&["items", "users", "tasks", "books", "nodes", "products"]);
    let key = *rng.pick(&["id", "code", "sku", "uid"]);
    let val_field = *rng.pick(&["name", "title", "label"]);
    let fallback = *rng.pick(&["unknown", "missing", "none_found", "default"]);
    let fname = format!("find_{}", &col[..col.len() - 1]);
    let target = rng.irange(1, 4);

    let prompt = format!(
        "Write a function `{fname} {col} target` that finds the first record in `{col}` where `{key} == target` using a pipe and returns its `{val_field}` field, or `\"{fallback}\"` if not found."
    );
    let dsl = format!(
        "fn {fname} {col} target\n  hit = {col} | find it.{key} == target\n  hit?.{val_field} ?? \"{fallback}\"\n"
    );
    let driver = format!(
        "data = [{{{key}: 1 {val_field}: \"alpha\"}} {{{key}: 2 {val_field}: \"beta\"}} {{{key}: 3 {val_field}: \"gamma\"}}]\n\
         out {fname} data {target}\n\
         out {fname} data 99\n"
    );
    let found_str = match target {
        1 => "alpha",
        2 => "beta",
        _ => "gamma",
    };
    Sample {
        category: "find_opt",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![found_str.to_string(), fallback.to_string()],
    }
}

fn gen_collection_pipe(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["process_nums", "filter_sum", "pipe_total", "top_score"]);
    let thresh = rng.irange(2, 8);
    let mult = rng.irange(2, 6);
    let k = rng.range(2, 5);
    let nums = [1, 3, 5, 2, 9, 4, 5, 7, 10, 3];

    let prompt = format!(
        "Write a function `{fname} xs` using pipes that keeps elements `> {thresh}`, multiplies each by `{mult}`, sorts, deduplicates, takes the first `{k}`, and returns their sum."
    );
    let dsl = format!(
        "fn {fname} xs\n  xs | keep it > {thresh} | map it * {mult} | sort | uniq | take {k} | sum\n"
    );
    let mut vals: Vec<i64> = nums
        .iter()
        .copied()
        .filter(|&v| v > thresh)
        .map(|v| v * mult)
        .collect();
    vals.sort();
    vals.dedup();
    let expected: i64 = vals.into_iter().take(k).sum();
    let list_lit = nums
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let driver = format!("out {fname} [{list_lit}]\n");
    Sample {
        category: "pipe",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![expected.to_string()],
    }
}

fn gen_concat_task(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let fname = *rng.pick(&["merge_three", "join_lists", "combine_all"]);
            let mid = rng.irange(10, 99);
            let prompt = format!(
                "Write a function `{fname} a b` that uses `concat` to return `a`, `[{mid}]`, and `b` combined into one list."
            );
            let dsl = format!("fn {fname} a b\n  concat a [{mid}] b\n");
            let driver = format!("out {fname} [1 2] [3 4]\n");
            Sample {
                category: "concat",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("[1, 2, {mid}, 3, 4]")],
            }
        }
        1 => {
            let fname = *rng.pick(&["flatten_sum", "merge_nested", "flat_total"]);
            let prompt = format!(
                "Write a function `{fname} groups` that flattens a list of integer lists one level with `concat` and returns their `sum`."
            );
            let dsl = format!("fn {fname} groups\n  groups | concat | sum\n");
            let a = rng.irange(1, 10);
            let b = rng.irange(1, 10);
            let c = rng.irange(1, 10);
            let driver = format!("out {fname} [[{a} {b}] [{c}]]\n");
            Sample {
                category: "concat",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![(a + b + c).to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&["partition_join", "split_reorder", "evens_first"]);
            let thresh = rng.irange(3, 8);
            let prompt = format!(
                "Write a function `{fname} xs` that puts all elements `< {thresh}` before all elements `>= {thresh}` using `keep` and `concat`."
            );
            let dsl = format!(
                "fn {fname} xs\n  lo = xs | keep it < {thresh}\n  hi = xs | keep it >= {thresh}\n  concat lo hi\n"
            );
            let input = [9, 2, 7, 1, 5, 4];
            let mut expected: Vec<i64> = input.iter().copied().filter(|&v| v < thresh).collect();
            expected.extend(input.iter().copied().filter(|&v| v >= thresh));
            let exp_s = format!(
                "[{}]",
                expected
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            let driver = format!("out {fname} [9 2 7 1 5 4]\n");
            Sample {
                category: "concat",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp_s],
            }
        }
    }
}

fn gen_string_pipeline(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["slugify", "normalize_tag", "clean_key", "format_slug"]);
    let sep = *rng.pick(&["-", "_", "."]);
    let prefix = *rng.pick(&["tag", "doc", "item", "env"]);
    let prompt = format!(
        "Write a function `{fname} raw` that trims `raw`, lowercases it, splits on `\" \"`, joins with `\"{sep}\"`, and prepends `\"{prefix}{sep}\"` via string interpolation."
    );
    let dsl = format!(
        "fn {fname} raw\n  body = raw | trim | lower | split \" \" | join \"{sep}\"\n  \"{prefix}{sep}$body\"\n"
    );
    let driver = format!("out {fname} \"  Hello World  \"\n");
    Sample {
        category: "strings",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![format!("{prefix}{sep}hello{sep}world")],
    }
}

fn gen_stateful_handler(rng: &mut Rng) -> Sample {
    let entity = *rng.pick(&["item", "note", "task", "ticket", "event"]);
    let field = *rng.pick(&["name", "title", "label"]);
    let err_msg = format!("missing {field}");
    let fname = format!("post_{entity}");

    let prompt = format!(
        "Write a handler `{fname} store req` that reads `req.json?.{field}`; if falsy returns `http.err 400 \"{err_msg}\"`; otherwise creates `{{id: store.next_id {field}}}`, increments `store.next_id` by 1, pushes the record onto `store.items`, and returns `http.send 201` with the created record."
    );
    let dsl = format!(
        "fn {fname} store req\n  {field} = req.json?.{field}\n  if not {field}\n    ret http.err 400 \"{err_msg}\"\n  rec = {{id: store.next_id {field}}}\n  store.next_id += 1\n  store.items.push rec\n  http.send 201 rec\n"
    );
    let driver = format!(
        "st = {{next_id: 1 items: []}}\n\
         r1 = {fname} st {{json: none}}\n\
         r2 = {fname} st {{json: {{{field}: \"first\"}}}}\n\
         out r1.status\n\
         out r2.status\n\
         out r2.body.id\n\
         out st.next_id\n"
    );
    Sample {
        category: "handler",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![
            "400".to_string(),
            "201".to_string(),
            "1".to_string(),
            "2".to_string(),
        ],
    }
}

fn gen_dict_counter(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["word_freq", "count_tokens", "tally_words"]);
    let target = *rng.pick(&["rust", "code", "data", "fast"]);
    let prompt = format!(
        "Write a function `{fname} text` that splits lowercased trimmed `text` by spaces, skips empty words, counts occurrences in a `dict{{}}`, and returns the dict."
    );
    let dsl = format!(
        "fn {fname} text\n  counts = dict{{}}\n  for w in text | lower | trim | split \" \"\n    if len w == 0\n      continue\n    counts[w] = (counts[w] ?? 0) + 1\n  counts\n"
    );
    let driver = format!(
        "c = {fname} \"  {target} other {target} {target}  \"\n\
         out c[\"{target}\"]\n\
         out c[\"other\"]\n"
    );
    Sample {
        category: "dict",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec!["3".to_string(), "1".to_string()],
    }
}

fn gen_boxed_closure(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["make_counter", "make_adder", "new_acc", "create_tally"]);
    let start = rng.irange(0, 20);
    let s1 = rng.irange(1, 10);
    let s2 = rng.irange(1, 10);

    let prompt = format!(
        "Write a function `{fname} start` that initializes a mutable local `n = start` and returns a closure `fn step ->` that adds `step` to `n` and returns the updated `n`."
    );
    let dsl = format!("fn {fname} start\n  n = start\n  fn step ->\n    n += step\n    n\n");
    let driver = format!("c = {fname} {start}\nout c({s1})\nout c({s2})\n");
    Sample {
        category: "closure_box",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![(start + s1).to_string(), (start + s1 + s2).to_string()],
    }
}

fn gen_loop_control(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["sum_odds_until", "odd_total", "bounded_odd_sum"]);
    let limit = rng.irange(8, 22);
    let stop = rng.irange(5, limit);

    let prompt = format!(
        "Write a function `{fname} n` that iterates `i` from `0..n`, skips even numbers with `continue`, breaks once `i > {stop}`, and returns the accumulated sum."
    );
    let dsl = format!(
        "fn {fname} n\n  total = 0\n  for i in 0..n\n    if i % 2 == 0\n      continue\n    if i > {stop}\n      break\n    total += i\n  total\n"
    );
    let mut expected = 0i64;
    for i in 0..limit {
        if i % 2 == 0 {
            continue;
        }
        if i > stop {
            break;
        }
        expected += i;
    }
    let driver = format!("out {fname} {limit}\n");
    Sample {
        category: "loops",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![expected.to_string()],
    }
}

fn gen_match_schema(rng: &mut Rng) -> Sample {
    let tname = *rng.pick(&["User", "Account", "Record", "Metric"]);
    let fname = *rng.pick(&["describe", "classify", "tag_of"]);
    let code = rng.irange(100, 500);

    let prompt = format!(
        "Declare `type {tname} {{id: int name: str}}` and write `fn {fname} x` using `match x` returning `\"special\"` for `{code}`, `\"schema\"` for `{tname}`, `\"text\"` for `str`, and `\"other\"` for `_`."
    );
    let dsl = format!(
        "type {tname} {{id: int name: str}}\n\nfn {fname} x\n  match x\n    {code} -> \"special\"\n    {tname} -> \"schema\"\n    str -> \"text\"\n    _ -> \"other\"\n"
    );
    let driver = format!(
        "out {fname} {code}\n\
         out {fname} {{id: 1 name: \"a\"}}\n\
         out {fname} \"hi\"\n\
         out {fname} false\n"
    );
    Sample {
        category: "match_type",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![
            "special".to_string(),
            "schema".to_string(),
            "text".to_string(),
            "other".to_string(),
        ],
    }
}

fn gen_try_defer(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["safe_div", "checked_div", "try_div"]);
    let err_msg = *rng.pick(&["div_zero", "zero_divisor", "cannot_divide"]);
    let a = rng.irange(10, 50);
    let b = rng.irange(2, 6);

    let prompt = format!(
        "Write `fn {fname} a b` that uses `try` / `catch e`: if `b == 0`, call `fail \"{err_msg}\"`, otherwise return `a // b`; in `catch e`, return `\"err:$e\"`."
    );
    let dsl = format!(
        "fn {fname} a b\n  try\n    if b == 0\n      fail \"{err_msg}\"\n    a // b\n  catch e\n    \"err:$e\"\n"
    );
    let driver = format!("out {fname} {a} {b}\nout {fname} {a} 0\n");
    Sample {
        category: "try_catch",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec![(a / b).to_string(), format!("err:{err_msg}")],
    }
}

fn gen_recursion(rng: &mut Rng) -> Sample {
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let fname = *rng.pick(&["fact", "factorial"]);
            let n = rng.irange(4, 9);
            let prompt = format!(
                "Write a recursive function `{fname} n` that returns `1` when `n <= 1` and `n * {fname} (n - 1)` otherwise."
            );
            let dsl = format!(
                "fn {fname} n\n  if n <= 1\n    ret 1\n  n * {fname}(n - 1)\n"
            );
            let mut fact = 1i64;
            for i in 2..=n {
                fact *= i;
            }
            let driver = format!("out {fname} {n}\n");
            Sample {
                category: "recursion",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![fact.to_string()],
            }
        }
        1 => {
            let fname = *rng.pick(&["fib", "fibonacci"]);
            let n = rng.irange(5, 11);
            let prompt = format!(
                "Write a recursive function `{fname} n` that returns `n` when `n <= 1` and `{fname}(n - 1) + {fname}(n - 2)` otherwise."
            );
            let dsl = format!(
                "fn {fname} n\n  if n <= 1\n    ret n\n  {fname}(n - 1) + {fname}(n - 2)\n"
            );
            let (mut a, mut b) = (0i64, 1i64);
            for _ in 0..n {
                let t = a + b;
                a = b;
                b = t;
            }
            let driver = format!("out {fname} {n}\n");
            Sample {
                category: "recursion",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![a.to_string()],
            }
        }
        _ => {
            let fname = *rng.pick(&["qsort", "quick_sort"]);
            let prompt = format!(
                "Write a recursive quicksort `{fname} xs` using `drop 1`, `keep`, and `concat`."
            );
            let dsl = format!(
                "fn {fname} xs\n  if len xs <= 1\n    ret xs\n  pivot = xs[0]\n  rest = xs | drop 1\n  lo = {fname}(rest | keep it < pivot)\n  hi = {fname}(rest | keep it >= pivot)\n  concat lo [pivot] hi\n"
            );
            let driver = format!("out {fname} [6 2 9 1 5]\n");
            Sample {
                category: "recursion",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["[1, 2, 5, 6, 9]".to_string()],
            }
        }
    }
}

fn gen_json_task(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["extract_field", "read_json_key", "parse_val"]);
    let key = *rng.pick(&["name", "status", "role", "city"]);
    let fallback = *rng.pick(&["none", "default", "guest"]);

    let prompt = format!(
        "Write `fn {fname} raw` that parses `raw` with `json.parse` and returns `obj?.{key} ?? \"{fallback}\"`."
    );
    let dsl = format!(
        "fn {fname} raw\n  obj = json.parse raw\n  obj?.{key} ?? \"{fallback}\"\n"
    );
    let driver = format!(
        "out {fname} \"{{\\\"{key}\\\": \\\"ok\\\"}}\"\n\
         out {fname} \"invalid\"\n"
    );
    Sample {
        category: "json",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec!["ok".to_string(), fallback.to_string()],
    }
}

fn gen_http_route_task(rng: &mut Rng) -> Sample {
    let res = *rng.pick(&["items", "tasks", "notes", "books"]);
    let field = *rng.pick(&["name", "title"]);
    let prompt = format!(
        "Write a small HTTP module using `use http` with an in-memory `store = {{next_id: 1 items: []}}`, a `get \"/{res}/:id:int\" req` route that finds by `id` (or returns 404), and a `post \"/{res}\" {{{field}: str}} req` route that appends a new record and returns `http.send 201`."
    );
    let dsl = format!(
        "use http\n\n\
         store = {{next_id: 1 items: []}}\n\n\
         get \"/{res}/:id:int\" req\n  \
           id = req.params.id\n  \
           hit = store.items | find it.id == id\n  \
           if not hit\n    \
             ret http.err 404 \"not found\"\n  \
           http.send 200 hit\n\n\
         post \"/{res}\" {{{field}: str}} req\n  \
           rec = {{id: store.next_id {field}: req.json.{field}}}\n  \
           store.next_id += 1\n  \
           store.items.push rec\n  \
           http.send 201 rec\n"
    );
    // Test driver verifies route registration runs cleanly without errors
    let driver = "out len store.items\n".to_string();
    Sample {
        category: "http_routes",
        prompt,
        dsl,
        test_driver: driver,
        expected_stdout: vec!["0".to_string()],
    }
}

fn gen_math_clamp_sqrt(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["bound_val", "safe_norm", "clamped_hypot", "limit_score"]);
    let variant = rng.range(0, 2);
    if variant == 0 {
        let lo = rng.irange(0, 15);
        let hi = rng.irange(30, 100);
        let prompt = format!(
            "Write `fn {fname} xs` that clamps every integer in `xs` to `[{lo}, {hi}]` using `clamp` and returns their sum."
        );
        let dsl = format!(
            "fn {fname} xs\n  xs | map clamp(it, {lo}, {hi}) | sum\n"
        );
        let a = lo - 8;
        let b = (lo + hi) / 2;
        let c = hi + 20;
        let driver = format!("out {fname} [{a} {b} {c}]\n");
        let exp = (lo + b + hi).to_string();
        Sample {
            category: "clamp_sqrt",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![exp],
        }
    } else {
        let (a, b, h) = *rng.pick(&[(3, 4, 5), (5, 12, 13), (6, 8, 10), (8, 15, 17)]);
        let prompt = format!(
            "Write `fn {fname} a b` that computes the Euclidean hypotenuse `round(sqrt(a * a + b * b))`."
        );
        let dsl = format!("fn {fname} a b\n  round(sqrt(a * a + b * b))\n");
        let driver = format!("out {fname} {a} {b}\n");
        Sample {
            category: "clamp_sqrt",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![h.to_string()],
        }
    }
}

fn gen_records_merge_copy(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["override_cfg", "sorted_keys", "clone_and_push", "merge_defaults"]);
    let variant = rng.range(0, 2);
    if variant == 0 {
        let k1 = *rng.pick(&["host", "env", "mode"]);
        let k2 = *rng.pick(&["port", "retries", "limit"]);
        let v_def = rng.irange(1, 20);
        let v_ov = rng.irange(30, 90);
        let prompt = format!(
            "Write `fn {fname} base over` that merges two records with `merge` and returns the sorted list of keys joined by `\",\"`."
        );
        let dsl = format!(
            "fn {fname} base over\n  merged = merge base over\n  merged | keys | sort | join \",\"\n"
        );
        let driver = format!(
            "out {fname} {{{k1}: \"a\" {k2}: {v_def}}} {{{k2}: {v_ov} ok: true}}\n"
        );
        let mut ks = [k1, k2, "ok"];
        ks.sort();
        Sample {
            category: "records_merge",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec![ks.join(",")],
        }
    } else {
        let extra = rng.irange(10, 99);
        let prompt = format!(
            "Write `fn {fname} rec val` that deep-copies `rec` with `copy`, pushes `val` onto the copy's `items` list, and returns `len(rec.items) + len(cloned.items)` (proving the original was untouched)."
        );
        let dsl = format!(
            "fn {fname} rec val\n  cloned = copy rec\n  cloned.items.push val\n  len rec.items + len cloned.items\n"
        );
        let driver = format!("out {fname} {{items: [1 2 3]}} {extra}\n");
        Sample {
            category: "records_merge",
            prompt,
            dsl,
            test_driver: driver,
            expected_stdout: vec!["7".to_string()],
        }
    }
}

fn gen_seq_rev_zip_enum_str(rng: &mut Rng) -> Sample {
    let fname = *rng.pick(&["tag_items", "pair_sum", "rev_banner", "find_needle"]);
    let variant = rng.range(0, 3);
    match variant {
        0 => {
            let prompt = format!(
                "Write `fn {fname} xs` that reverses `xs` with `rev`, enumerates it with `enum`, and formats each item as `\"${{it.i}}:${{it.val}}\"`."
            );
            let dsl = format!(
                "fn {fname} xs\n  xs | rev | enum | map \"${{it.i}}:${{it.val}}\"\n"
            );
            let driver = format!("out {fname} [\"a\" \"b\" \"c\"]\n");
            Sample {
                category: "seq_utils",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec!["[\"0:c\", \"1:b\", \"2:a\"]".to_string()],
            }
        }
        1 => {
            let a1 = rng.irange(1, 9);
            let a2 = rng.irange(1, 9);
            let b1 = rng.irange(1, 9);
            let b2 = rng.irange(1, 9);
            let prompt = format!(
                "Write `fn {fname} xs ys` that pairs elements with `zip` and returns a list of pairwise sums (`it[0] + it[1]`)."
            );
            let dsl = format!(
                "fn {fname} xs ys\n  xs | zip ys | map (it[0] + it[1])\n"
            );
            let driver = format!("out {fname} [{a1} {a2}] [{b1} {b2}]\n");
            let exp = format!("[{}, {}]", a1 + b1, a2 + b2);
            Sample {
                category: "seq_utils",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![exp],
            }
        }
        _ => {
            let ch = *rng.pick(&["*", "#", "-", "="]);
            let n = rng.irange(2, 5);
            let prompt = format!(
                "Write `fn {fname} text needle` that returns the character index of `needle` in `text` via `index`, or `-1` if absent, and repeats `\"{ch}\"` {n} times if found (`\"{ch}\" | repeat {n}`)."
            );
            let dsl = format!(
                "fn {fname} text needle\n  pos = text | index needle\n  if pos == none\n    ret \"missing\"\n  pad = \"{ch}\" | repeat {n}\n  \"$pad$pos\"\n"
            );
            let driver = format!(
                "out {fname} \"hello rust\" \"rust\"\nout {fname} \"hello\" \"zzz\"\n"
            );
            let pad = ch.repeat(n as usize);
            Sample {
                category: "seq_utils",
                prompt,
                dsl,
                test_driver: driver,
                expected_stdout: vec![format!("{pad}6"), "missing".to_string()],
            }
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_chat_jsonl(w: &mut BufWriter<File>, prompt: &str, dsl: &str) -> std::io::Result<()> {
    writeln!(
        w,
        "{{\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}},{{\"role\":\"assistant\",\"content\":{}}}]}}",
        json_escape(SYSTEM_PROMPT),
        json_escape(prompt),
        json_escape(dsl.trim_end()),
    )
}

fn write_ir_jsonl(
    w: &mut BufWriter<File>,
    sample: &Sample,
    flat_ir: &str,
    vocab_ids: &[u16],
) -> std::io::Result<()> {
    let ids_str: Vec<String> = vocab_ids.iter().map(ToString::to_string).collect();
    let exp_str: Vec<String> = sample
        .expected_stdout
        .iter()
        .map(|s| json_escape(s))
        .collect();
    writeln!(
        w,
        "{{\"category\":{},\"prompt\":{},\"dsl\":{},\"flat_ir\":{},\"vocab_ids\":[{}],\"ir_tokens\":{},\"test_driver\":{},\"expected_stdout\":[{}]}}",
        json_escape(sample.category),
        json_escape(&sample.prompt),
        json_escape(sample.dsl.trim_end()),
        json_escape(flat_ir),
        ids_str.join(","),
        vocab_ids.len(),
        json_escape(&sample.test_driver),
        exp_str.join(","),
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut out_dir = "training/data".to_string();
    let mut count: usize = 2550;
    let mut seed: u64 = 42;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_dir = args[i + 1].clone();
                i += 2;
            }
            "--count" if i + 1 < args.len() => {
                count = args[i + 1].parse().expect("valid --count");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().expect("valid --seed");
                i += 2;
            }
            _ => i += 1,
        }
    }

    fs::create_dir_all(&out_dir).expect("create output directory");
    let out_path = Path::new(&out_dir);

    let mut f_train = BufWriter::new(File::create(out_path.join("train.jsonl")).unwrap());
    let mut f_valid = BufWriter::new(File::create(out_path.join("valid.jsonl")).unwrap());
    let mut f_test = BufWriter::new(File::create(out_path.join("test.jsonl")).unwrap());
    let mut f_eval = BufWriter::new(File::create(out_path.join("eval_suite.jsonl")).unwrap());
    let mut f_ir_train = BufWriter::new(File::create(out_path.join("ir_train.jsonl")).unwrap());
    let mut f_ir_valid = BufWriter::new(File::create(out_path.join("ir_valid.jsonl")).unwrap());

    let mut rng = Rng(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut train_n = 0usize;
    let mut valid_n = 0usize;
    let mut test_n = 0usize;
    let mut total_ir_tokens = 0usize;

    for idx in 0..count {
        let sample = gen_sample(&mut rng, idx);

        // 1. Compile & grammar-verify the standalone solution DSL
        let sol_mod = compile(&sample.dsl).unwrap_or_else(|e| {
            panic!("generator produced invalid DSL ({}): {e}\n{}", sample.category, sample.dsl)
        });
        verify_module(&sol_mod).unwrap_or_else(|e| {
            panic!("generator failed grammar verify ({}): {e}", sample.category)
        });

        let vocab_ids: Vec<u16> = sol_mod
            .tokens
            .iter()
            .map(|&t| VocabId::from_token(t).expect("within v0.1 vocab").0)
            .collect();
        let flat_ir = sol_mod.format_flat();
        total_ir_tokens += vocab_ids.len();

        // 2. Compile + verify + execute solution + test driver in VM
        let combined = format!("{}\n{}", sample.dsl, sample.test_driver);
        let run_mod = compile(&combined).unwrap_or_else(|e| {
            panic!("combined test failed compile ({}): {e}\n{combined}", sample.category)
        });
        verify_module(&run_mod).expect("verify combined");
        let mut vm = Vm::new(run_mod).expect("init vm");
        vm.run_main().unwrap_or_else(|e| {
            panic!("VM execution failed ({}): {e}\n{combined}", sample.category)
        });
        assert_eq!(
            vm.stdout, sample.expected_stdout,
            "VM output mismatch in {}:\n{}",
            sample.category, combined
        );

        // 3. Deterministic 80 / 10 / 10 split stratified evenly across all NUM_FAMILIES
        match (idx / NUM_FAMILIES) % 10 {
            8 => {
                write_chat_jsonl(&mut f_valid, &sample.prompt, &sample.dsl).unwrap();
                write_ir_jsonl(&mut f_ir_valid, &sample, &flat_ir, &vocab_ids).unwrap();
                valid_n += 1;
            }
            9 => {
                write_chat_jsonl(&mut f_test, &sample.prompt, &sample.dsl).unwrap();
                write_ir_jsonl(&mut f_eval, &sample, &flat_ir, &vocab_ids).unwrap();
                test_n += 1;
            }
            _ => {
                write_chat_jsonl(&mut f_train, &sample.prompt, &sample.dsl).unwrap();
                write_ir_jsonl(&mut f_ir_train, &sample, &flat_ir, &vocab_ids).unwrap();
                train_n += 1;
            }
        }
    }

    println!(
        "Generated {count} 100%-verified examples into `{out_dir}` across {NUM_FAMILIES} families (avg {:.1} IR tokens/example):",
        total_ir_tokens as f64 / count as f64
    );
    println!("  • train.jsonl / ir_train.jsonl: {train_n}");
    println!("  • valid.jsonl / ir_valid.jsonl: {valid_n}");
    println!("  • test.jsonl  / eval_suite.jsonl: {test_n}");
}
