use prefix_compiler::ir::{decode_num_payload, encode_float, encode_int};
use prefix_compiler::{
    CompileOptions, CompiledModule, NumValue, Opcode, PrefixDecoder, SidecarTables, TableBounds,
    Token, VOCAB_SIZE, Value, Vm, VocabId, VocabMask, compile, compile_and_run,
    compile_with_options, decompile, decompile_expr, verify_expr, verify_module,
};

/// Build the exact pre-seeded sidecar tables from Section 4 of the v0.1 specification.
fn spec_section4_tables() -> SidecarTables {
    let mut t = SidecarTables::new();
    // K:0="id", K:1="name", K:2="json", K:3="next_id", K:4="items"
    assert_eq!(t.intern_key("id"), 0);
    assert_eq!(t.intern_key("name"), 1);
    assert_eq!(t.intern_key("json"), 2);
    assert_eq!(t.intern_key("next_id"), 3);
    assert_eq!(t.intern_key("items"), 4);
    // S:0="missing name", S:1="Hello, world!"
    assert_eq!(t.intern_str("missing name"), 0);
    assert_eq!(t.intern_str("Hello, world!"), 1);
    // #128=find_item, #129=post_item
    assert_eq!(t.intern_fn("find_item"), 128);
    assert_eq!(t.intern_fn("post_item"), 129);
    t
}

#[test]
fn spec_example_hello_world_exact_tokens() {
    let src = "say Hello, world!\n";

    // Bare expression mode: exact 2 tokens `<SAY> S:1`
    let bare = compile_with_options(
        src,
        spec_section4_tables(),
        CompileOptions {
            emit_source_map: true,
            bare_script_expr: true,
        },
    )
    .expect("compile bare hello world");
    assert_eq!(bare.tokens.len(), 2);
    assert_eq!(bare.format_flat(), "<SAY> S:1");
    verify_expr(&bare.tokens, &bare.tables).expect("verify bare hello world");

    // Full module mode: implicit `<DEF> #main <ARITY:0> <SAY> S:0`
    let (ret, stdout) = compile_and_run(src).expect("run hello world");
    assert!(matches!(ret, Value::None));
    assert_eq!(stdout, vec!["Hello, world!"]);
}

#[test]
fn spec_example_find_item_exact_tokens_and_execution() {
    let src = r#"
fn find_item items id
  items | find it.id == id
"#;
    let module = compile_with_options(src, spec_section4_tables(), CompileOptions::default())
        .expect("compile find_item");
    verify_module(&module).expect("verify find_item");

    assert_eq!(
        module.format_flat(),
        "<DEF> #128 <ARITY:2> <CALL> #18 <ARITY:2> %0 <FN> <ARITY:1> <EQ> <GET_K> @0 K:0 %1"
    );

    // Execute end-to-end with a driver main
    let full = r#"
fn find_item items id
  items | find it.id == id

items = [{id: 1 name: "alpha"} {id: 2 name: "beta"}]
found = find_item items 2
missing = find_item items 99
out found.name
out missing
"#;
    let (_, stdout) = compile_and_run(full).expect("run find_item");
    assert_eq!(stdout, vec!["beta", "none"]);
}

#[test]
fn spec_example_post_item_exact_50_tokens_and_execution() {
    let src = r#"
fn post_item store req
  name = req.json?.name
  if not name
    ret http.err 400 "missing name"
  item = {id: store.next_id name}
  store.next_id += 1
  store.items.push item
  http.send 201 item
"#;
    let module = compile_with_options(src, spec_section4_tables(), CompileOptions::default())
        .expect("compile post_item");
    verify_module(&module).expect("verify post_item");

    let expected = concat!(
        "<DEF> #129 <ARITY:2> ",
        "<LET> <OPT_GET> <GET_K> %1 K:2 K:1 ",
        "<SEQ> <ARITY:2> ",
        "<IF> <NOT> @0 ",
        "<RET> <CALL> #55 <ARITY:2> 400 S:0 ",
        "<NONE> ",
        "<LET> <REC> <ARITY:2> K:0 <GET_K> %0 K:3 K:1 @0 ",
        "<SEQ> <ARITY:3> ",
        "<SET_K> %0 K:3 <ADD> <GET_K> %0 K:3 1 ",
        "<PUSH> <GET_K> %0 K:4 @0 ",
        "<CALL> #54 <ARITY:2> 201 @0"
    );
    assert_eq!(module.tokens.len(), 50);
    assert_eq!(module.format_flat(), expected);

    // Execute both error path and happy path in VM
    let full = r#"
fn post_item store req
  name = req.json?.name
  if not name
    ret http.err 400 "missing name"
  item = {id: store.next_id name}
  store.next_id += 1
  store.items.push item
  http.send 201 item

store = {next_id: 1 items: []}
r1 = post_item store {json: none}
r2 = post_item store {json: {name: "widget"}}
r3 = post_item store {json: {name: "gadget"}}
out r1.status
out r1.error
out r2.status
out r2.body.id
out r2.body.name
out r3.body.id
out store.next_id
out len store.items
"#;
    let (_, stdout) = compile_and_run(full).expect("run post_item");
    assert_eq!(
        stdout,
        vec!["400", "missing name", "201", "1", "widget", "2", "3", "2"]
    );
}

#[test]
fn vocab_budget_and_l1_cache_mask_size() {
    const {
        assert!(Opcode::COUNT == 64);
        assert!(VOCAB_SIZE <= 5000);
        assert!(VocabMask::BYTE_SIZE < 1024);
    }

    // Every single opcode 0x00..=0x3F round-trips through u8, mnemonic, and VocabId
    for byte in 0u8..64u8 {
        let op = Opcode::from_u8(byte).expect("valid opcode");
        assert_eq!(op.as_u8(), byte);
        assert_eq!(Opcode::from_mnemonic(op.mnemonic()), Some(op));
        let vid = VocabId::from_token(Token::Op(op)).expect("vocab id");
        assert_eq!(vid.to_token(), Some(Token::Op(op)));
    }
}

#[test]
fn numeric_base1000_encoding_roundtrip() {
    for &v in &[0i64, 1, 201, 404, 999] {
        let toks = encode_int(v);
        assert_eq!(toks, vec![Token::SmallInt(v as u16)]);
    }
    for &v in &[1000i64, 1024, -1, -5, -1024, 1_000_000_000, i64::MAX, i64::MIN] {
        let toks = encode_int(v);
        assert_eq!(toks[0], Token::Op(Opcode::Num));
        let (decoded, consumed) = decode_num_payload(&toks[1..]).expect("decode int");
        assert_eq!(consumed, toks.len() - 1);
        assert_eq!(decoded, NumValue::Int(v));
    }
    for &f in &[0.0f64, 0.85, -0.5, std::f64::consts::PI, 1.5e20, -2.5e-12] {
        let toks = encode_float(f);
        assert_eq!(toks[0], Token::Op(Opcode::Num));
        let (decoded, consumed) = decode_num_payload(&toks[1..]).expect("decode float");
        assert_eq!(consumed, toks.len() - 1);
        match decoded {
            NumValue::Float(df) => assert!((df - f).abs() <= f.abs() * 1e-15 + 1e-300),
            other => panic!("expected float, got {other:?}"),
        }
    }
}

#[test]
fn grammar_mask_rejects_invalid_streams() {
    let tables = spec_section4_tables();
    let bounds = TableBounds::from_tables(&tables);

    // 1. Unbound param %2 inside arity-2 <DEF>
    let mut dec = PrefixDecoder::new_module(bounds);
    dec.feed(Token::Op(Opcode::Def)).unwrap();
    dec.feed(Token::Fn(128)).unwrap();
    dec.feed(Token::Arity(2)).unwrap();
    assert!(dec.allowed_mask().is_token_allowed(Token::Param(0)));
    assert!(dec.allowed_mask().is_token_allowed(Token::Param(1)));
    assert!(!dec.allowed_mask().is_token_allowed(Token::Param(2)));
    assert!(dec.feed(Token::Param(2)).is_err());

    // 2. Unbound local @0 at depth 0
    let mut dec = PrefixDecoder::new_expr(bounds, 0, 0);
    assert!(!dec.allowed_mask().is_token_allowed(Token::Local(0)));
    assert!(dec.feed(Token::Local(0)).is_err());

    // 3. <BREAK> outside loop is masked out
    let mut dec = PrefixDecoder::new_expr(bounds, 0, 0);
    assert!(!dec.allowed_mask().is_token_allowed(Token::Op(Opcode::Break)));
    assert!(dec.feed(Token::Op(Opcode::Break)).is_err());

    // 4. <RET> outside function is masked out
    let mut dec = PrefixDecoder::new_expr(bounds, 0, 0);
    assert!(!dec.allowed_mask().is_token_allowed(Token::Op(Opcode::Ret)));
    assert!(dec.feed(Token::Op(Opcode::Ret)).is_err());

    // 5. <SET> at local_depth 0 is masked out; allowed inside <BOX>
    let mut dec = PrefixDecoder::new_expr(bounds, 0, 0);
    assert!(!dec.allowed_mask().is_token_allowed(Token::Op(Opcode::Set)));
    dec.feed(Token::Op(Opcode::Box)).unwrap();
    dec.feed(Token::SmallInt(0)).unwrap();
    assert_eq!(dec.local_depth, 1);
    assert!(dec.allowed_mask().is_token_allowed(Token::Op(Opcode::Set)));
    dec.feed(Token::Op(Opcode::Set)).unwrap();
    // Immediately after <SET>, ONLY @0 is valid!
    assert_eq!(dec.allowed_mask().count_allowed(), 1);
    assert!(dec.allowed_mask().is_token_allowed(Token::Local(0)));
    dec.feed(Token::Local(0)).unwrap();
    dec.feed(Token::SmallInt(42)).unwrap();
    assert!(dec.is_complete());
    dec.finish().unwrap();

    // 6. Incomplete prefix AST rejected by finish()
    let mut dec = PrefixDecoder::new_expr(bounds, 0, 0);
    dec.feed(Token::Op(Opcode::Add)).unwrap();
    dec.feed(Token::SmallInt(1)).unwrap();
    assert!(!dec.is_complete());
    assert!(dec.finish().is_err());
}

#[test]
fn boxes_closures_and_mutation() {
    let src = r#"
fn make_counter start
  n = start
  fn step ->
    n += step
    n

c = make_counter 10
out c(5)
out c(3)
out c(-8)
"#;
    let module = compile(src).expect("compile counter");
    verify_module(&module).expect("verify counter");
    // Must contain <BOX> and <SET> because `n` is mutated by the closure
    assert!(module.tokens.contains(&Token::Op(Opcode::Box)));
    assert!(module.tokens.contains(&Token::Op(Opcode::Set)));

    let mut vm = Vm::new(module).unwrap();
    vm.run_main().unwrap();
    assert_eq!(vm.stdout, vec!["15", "18", "10"]);
}

#[test]
fn multi_param_closure_de_bruijn_order() {
    // Spec: `<FN> <ARITY:n> body` — params push onto @d stack (@0 = last param)
    let src = r#"
sub = fn a b -> a - b
out sub(10, 3)
"#;
    let module = compile(src).expect("compile sub closure");
    verify_module(&module).expect("verify sub closure");
    // Inside `<FN> <ARITY:2>`, `a` is `@1` and `b` is `@0`, so `a - b` is `<SUB> @1 @0`
    assert!(module.format_flat().contains("<FN> <ARITY:2> <SUB> @1 @0"));
    let (_, stdout) = compile_and_run(src).expect("run sub closure");
    assert_eq!(stdout, vec!["7"]);
}

#[test]
fn control_flow_loops_match_try_defer() {
    let src = r#"
type User {id: int name: str}

fn classify x
  match x
    0 -> "zero"
    1 -> "one"
    User -> "user_record"
    str -> "some_string"
    _ -> "other"

fn test_defer
  log = []
  defer log.push "cleanup_1"
  defer log.push "cleanup_2"
  log.push "body"
  log

fn main
  # while + break + continue + boxed local
  i = 0
  total = 0
  while i < 10
    i += 1
    if i % 2 == 0
      continue
    if i > 7
      break
    total += i
  out total

  # for over range
  rsum = 0
  for k in 0..5
    rsum += k
  out rsum

  # match
  out classify 0
  out classify 1
  out classify {id: 7 name: "Ada"}
  out classify "hi"
  out classify true

  # try / catch / fail
  res = try
    fail "boom"
  catch e
    "caught: $e"
  out res

  # defer runs LIFO on scope exit
  out test_defer()
"#;
    let (_, stdout) = compile_and_run(src).expect("run control flow");
    assert_eq!(
        stdout,
        vec![
            "16", // 1 + 3 + 5 + 7
            "10", // 0 + 1 + 2 + 3 + 4
            "zero",
            "one",
            "user_record",
            "some_string",
            "other",
            "caught: boom",
            "[\"body\", \"cleanup_2\", \"cleanup_1\"]",
        ]
    );
}

#[test]
fn arithmetic_comparison_logic_bitwise_collections_and_interp() {
    let src = r#"
# Arithmetic & numeric literals
out 2 + 2
out 10 - 3
out 6 * 7
out 5 / 2
out 7 // 2
out 10 % 3
out 2 ** 10
out -42
out 1024 + 0.85

# Comparisons
out 3 < 4 and 4 <= 4 and 5 > 4 and 5 >= 5 and 2 != 3

# Short-circuit logic & bitwise
flag = 0
bump = fn v ->
  flag = v
  true
_ = false and bump(1)
_ = true or bump(2)
out flag
out (6 band 3)
out (6 bor 1)
out (6 bxor 3)
out (1 shl 4)
out (32 shr 2)
out (bnot 0)

# Collections, dicts, slicing, membership, coalesce, optional get
xs = [10 20 30 40]
xs[1] = 25
out xs[1]
out xs[1..3]
out 30 in xs
out 99 in xs
d = dict{"a": 1 "b": 2}
d["c"] = 3
out d["c"]
out "b" in d
out none ?? "fallback"
out "ok" ?? "fallback"
u = none
out u?.name ?? "anon"

# Interpolation & say
who = "Ada"
n = 3
say $who has ${n + 1} items
"#;
    let (_, stdout) = compile_and_run(src).expect("run operators and collections");
    assert_eq!(
        stdout,
        vec![
            "4",
            "7",
            "42",
            "2.5",
            "3",
            "1",
            "1024",
            "-42",
            "1024.85",
            "true",
            "0",
            "2",
            "7",
            "5",
            "16",
            "8",
            "-1",
            "25",
            "[25, 30]",
            "true",
            "false",
            "3",
            "true",
            "fallback",
            "ok",
            "anon",
            "Ada has 4 items",
        ]
    );
}

#[test]
fn strict_numeric_add_rejects_strings() {
    let res = compile_and_run("out \"a\" + \"b\"\n");
    assert!(res.is_err(), "<ADD> must reject string concatenation");
}

#[test]
fn stdlib_intrinsics_pipes_and_json() {
    let src = r#"
nums = [5 1 4 1 3 2]
out (nums | keep it > 1 | map it * 10 | sort | uniq | take 3 | sum)
out (nums | drop 4)
out (nums | any it == 4)
out (nums | all it > 0)
out (nums | fold 0 fn acc x -> acc + x)

# Strings
s = "  Hello, World  " | trim | lower | replace "world" "rust"
out s
out (s | starts "hello")
out (s | ends "rust")
out ("a,b,c" | split "," | join "-")

# Conversions & Math
out int("42")
out int("not_a_number")
out abs(-9)
out min(3, 1, 2)
out max(3, 1, 2)
out floor(3.9)
out ceil(3.1)

# JSON round-trip
obj = json.parse "{\"k\": [1, 2, 3], \"ok\": true}"
out obj.ok
out len obj.k
out json.dump {a: 1 b: "x"}

# Structured concurrency thunks
tasks = [fn -> 10 + 1 fn -> 20 + 2]
out task.all tasks

# #28 concat (multi-arg, piped, and 1-level flatten)
out concat [1 2] [3] [4 5]
out ([1 2] | concat [3 4])
out concat [[1 2] [3 4] [5]]
"#;
    let (_, stdout) = compile_and_run(src).expect("run stdlib intrinsics");
    assert_eq!(
        stdout,
        vec![
            "90", // [20, 30, 40] -> 90
            "[3, 2]",
            "true",
            "true",
            "16",
            "hello, rust",
            "true",
            "true",
            "a-b-c",
            "42",
            "none",
            "9",
            "1",
            "3",
            "3",
            "4",
            "true",
            "3",
            "{\"a\":1,\"b\":\"x\"}",
            "[11, 22]",
            "[1, 2, 3, 4, 5]",
            "[1, 2, 3, 4]",
            "[1, 2, 3, 4, 5]",
        ]
    );
}

#[test]
fn declarative_http_routes_with_schema_validation() {
    let src = r#"
use http

store = {next_id: 1 items: []}

get "/items/:id:int" req
  id = req.params.id
  found = store.items | find it.id == id
  if not found
    ret http.err 404 "item not found"
  http.send 200 found

post "/items" {name: str} req
  item = {id: store.next_id name: req.json.name}
  store.next_id += 1
  store.items.push item
  http.send 201 item
"#;
    let module = compile(src).expect("compile routes");
    verify_module(&module).expect("verify routes");

    let mut vm = Vm::new(module).expect("load routes vm");
    vm.run_main().expect("register routes");
    assert_eq!(vm.routes.len(), 2);

    // Malformed path param -> 400 before handler
    let bad_id = vm.dispatch_http("GET", "/items/abc", None).unwrap();
    assert!(bad_id.format_with_tables(&vm.module.tables).contains("status: 400"));

    // Missing required body schema field -> 422 before handler
    let bad_body = vm.dispatch_http("POST", "/items", None).unwrap();
    assert!(bad_body.format_with_tables(&vm.module.tables).contains("status: 422"));

    // Valid POST -> 201 {id: 1, name: "book"}
    let k_name = vm.module.tables.intern_key("name");
    let body = Value::Rec(std::rc::Rc::new(std::cell::RefCell::new(vec![(
        k_name,
        Value::str_val("book"),
    )])));
    let created = vm.dispatch_http("POST", "/items", Some(body)).unwrap();
    let created_s = created.format_with_tables(&vm.module.tables);
    assert!(created_s.contains("status: 201"));
    assert!(created_s.contains("name: \"book\""));

    // Valid GET /items/1 -> 200
    let fetched = vm.dispatch_http("GET", "/items/1", None).unwrap();
    let fetched_s = fetched.format_with_tables(&vm.module.tables);
    assert!(fetched_s.contains("status: 200"));
    assert!(fetched_s.contains("name: \"book\""));

    // Missing GET /items/99 -> 404
    let not_found = vm.dispatch_http("GET", "/items/99", None).unwrap();
    assert!(not_found.format_with_tables(&vm.module.tables).contains("status: 404"));
}

#[test]
fn binary_bytecode_serialization_roundtrip() {
    let src = r#"
pub type Point {x: int y: int}

pub fn dist2 p
  p.x * p.x + p.y * p.y

out dist2 {x: 3 y: 4}
"#;
    let module = compile(src).expect("compile");
    verify_module(&module).expect("verify");

    let bytes = module.to_bytes();
    let decoded = CompiledModule::from_bytes(&bytes).expect("decode PLBC");
    assert_eq!(module.tokens, decoded.tokens);
    assert_eq!(module.tables, decoded.tables);
    verify_module(&decoded).expect("verify decoded");

    let mut vm = Vm::new(decoded).unwrap();
    vm.run_main().unwrap();
    assert_eq!(vm.stdout, vec!["25"]);
    assert_eq!(vm.exports.len(), 2);
}

#[test]
fn all_64_opcodes_compiled_verified_and_executed() {
    let src = r#"
use math
pub type Pair {a: int b: str}

pub fn exercise p
  if p == 0
    ret 999
  p + 1

fn main
  x = 1
  x = 2
  rec = {a: 10 b: "hi"}
  rec.a = 11
  xs = [1 2 3]
  xs[0] = 5
  xs.push 4
  d = dict{"k": 7}
  d["m"] = 8
  f = fn a -> a + 1
  _ = f(1)
  _ = exercise(0)
  _ = exercise(1)
  if true
    _ = 1
  elif false
    _ = 2
  else
    _ = 3
  _ = match x
    2 -> "two"
    _ -> "other"
  for i in 0..3
    if i == 1
      continue
    if i == 2
      break
  w = 0
  while w < 1
    w += 1
  _ = try
    fail "err"
  catch e
    e
  defer say deferred
  _ = none
  _ = true
  _ = false
  _ = 1024
  _ = "hello $x"
  say hello
  out 1 + 2 - (1 * 2 / 2) + (5 // 2) % 2 ** 2 + (-x)
  _ = 1 == 1 and 1 != 2 and 1 < 2 and 1 <= 2 and 2 > 1 and 2 >= 2 or false
  _ = not false
  _ = (6 band 3) bor (1 bxor (bnot 0))
  _ = (1 shl 2) shr 1
  _ = rec.a
  _ = xs[0]
  _ = none?.a ?? 42
  _ = len xs
  _ = 5 in xs
  _ = xs[0..2]
"#;
    let module = compile(src).expect("compile all-64 program");
    verify_module(&module).expect("verify all-64 program");

    let mut seen = [false; 64];
    for tok in &module.tokens {
        if let Token::Op(op) = tok {
            seen[op.as_u8() as usize] = true;
        }
    }
    let missing: Vec<Opcode> = Opcode::ALL
        .iter()
        .copied()
        .filter(|op| !seen[op.as_u8() as usize])
        .collect();
    assert!(
        missing.is_empty(),
        "missing opcodes in compiled stream: {missing:?}"
    );

    // Binary round-trip and execute
    let decoded = CompiledModule::from_bytes(&module.to_bytes()).expect("roundtrip PLBC");
    verify_module(&decoded).expect("verify decoded all-64");
    let mut vm = Vm::new(decoded).expect("init vm");
    vm.run_main().expect("run all-64");
    assert_eq!(vm.stdout.first().map(String::as_str), Some("hello"));
    assert_eq!(vm.stdout.last().map(String::as_str), Some("deferred"));
}

#[test]
fn live_web_server_example_http_roundtrip() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    // Load the actual example web server source, verify it compiles & passes grammar-mask checks
    let full_src = std::fs::read_to_string("examples/web-server/server.plang")
        .expect("read examples/web-server/server.plang");
    let full_mod = compile(&full_src).expect("compile server.plang");
    verify_module(&full_mod).expect("verify server.plang");

    // Strip the blocking `http.listen port` call so we can bind port 0 deterministically in-test
    let reg_src = full_src.replace("http.listen port", "");
    let reg_mod = compile(&reg_src).expect("compile route registration");
    verify_module(&reg_mod).expect("verify route registration");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().unwrap();

    let server_thread = std::thread::spawn(move || {
        let mut vm = Vm::new(reg_mod).expect("init server vm");
        vm.max_http_requests = Some(8);
        vm.run_main().expect("register routes");
        vm.serve_http_on_listener(listener).expect("serve http");
    });

    let send_req = |raw: &str| -> String {
        let mut s = TcpStream::connect(addr).expect("connect to server");
        let with_close = raw.replacen("\r\n\r\n", "\r\nConnection: close\r\n\r\n", 1);
        s.write_all(with_close.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        resp
    };

    // 1. GET /health
    let r1 = send_req("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r1.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(r1.ends_with("{\"status\":\"ok\",\"count\":0}"));

    // 2. POST /items (valid -> 201 Created)
    let body = "{\"name\":\"build compiler\"}";
    let r2 = send_req(&format!(
        "POST /items HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    ));
    assert!(r2.starts_with("HTTP/1.1 201 Created\r\n"));
    assert!(r2.ends_with("{\"id\":1,\"name\":\"build compiler\",\"done\":false}"));

    // 3. POST /items (missing required field -> 422 Unprocessable Entity)
    let bad = "{}";
    let r3 = send_req(&format!(
        "POST /items HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{bad}",
        bad.len()
    ));
    assert!(r3.starts_with("HTTP/1.1 422 Unprocessable Entity\r\n"));

    // 4. GET /items/1 (200 OK)
    let r4 = send_req("GET /items/1 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r4.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(r4.contains("\"name\":\"build compiler\""));

    // 5. GET /items/notanint (400 Bad Request from :id:int validation)
    let r5 = send_req("GET /items/notanint HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r5.starts_with("HTTP/1.1 400 Bad Request\r\n"));

    // 6. PUT /items/1 (update done -> true)
    let upd = "{\"done\":true}";
    let r6 = send_req(&format!(
        "PUT /items/1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{upd}",
        upd.len()
    ));
    assert!(r6.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(r6.ends_with("{\"id\":1,\"name\":\"build compiler\",\"done\":true}"));

    // 7. DELETE /items/1 (200 OK)
    let r7 = send_req("DELETE /items/1 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r7.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(r7.ends_with("{\"deleted\":1}"));

    // 8. GET /items/1 after delete (404 Not Found)
    let r8 = send_req("GET /items/1 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r8.starts_with("HTTP/1.1 404 Not Found\r\n"));

    server_thread.join().expect("server thread finished cleanly");
}

#[test]
fn live_minidocdb_persistence_query_agg_tx_and_ttl() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    let full_src =
        std::fs::read_to_string("examples/docdb/docdb.plang").expect("read docdb.plang");
    let full_mod = compile(&full_src).expect("compile docdb.plang");
    verify_module(&full_mod).expect("verify docdb.plang");

    // Verify PLBC binary round-trip on the full ~1,840-token database program
    let plbc = full_mod.to_bytes();
    let rt_mod = CompiledModule::from_bytes(&plbc).expect("decode docdb PLBC");
    verify_module(&rt_mod).expect("verify decoded docdb PLBC");
    assert_eq!(full_mod.tokens, rt_mod.tokens);

    // Unique temporary DB file on disk to test persistence across VM restarts
    let db_file = format!(
        "/tmp/minidocdb_test_{}_{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let _ = std::fs::remove_file(&db_file);

    // Prepare server source bound to our unique DB_PATH without blocking listen
    let reg_src = full_src
        .replace(
            "env.get(\"DB_PATH\") ?? \"/tmp/minidocdb.json\"",
            &format!("\"{db_file}\""),
        )
        .replace("http.listen port", "");
    let reg_mod_1 = compile(&reg_src).expect("compile docdb phase 1");
    let reg_mod_2 = reg_mod_1.clone();

    let send_req = |addr: std::net::SocketAddr, raw: &str| -> (String, String) {
        let mut s = TcpStream::connect(addr).expect("connect to docdb");
        let with_close = raw.replacen("\r\n\r\n", "\r\nConnection: close\r\n\r\n", 1);
        s.write_all(with_close.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let (head, body) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
        (
            head.lines().next().unwrap_or("").to_string(),
            body.to_string(),
        )
    };
    let post_json = |addr: std::net::SocketAddr, path: &str, body: &str| {
        send_req(
            addr,
            &format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
    };
    let put_json = |addr: std::net::SocketAddr, path: &str, body: &str| {
        send_req(
            addr,
            &format!(
                "PUT {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
    };

    // ===== PHASE 1: Boot VM #1, run CRUD, query, aggregate, batch rollback/commit, TTL =====
    let listener1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr1 = listener1.local_addr().unwrap();
    let t1 = std::thread::spawn(move || {
        let mut vm = Vm::new(reg_mod_1).unwrap();
        vm.max_http_requests = Some(13);
        vm.run_main().unwrap();
        vm.serve_http_on_listener(listener1).unwrap();
    });

    // 1-3. Insert 3 users
    let (st, b) = post_json(
        addr1,
        "/col/users",
        r#"{"data":{"name":"Ada","role":"admin","score":98}}"#,
    );
    assert_eq!(st, "HTTP/1.1 201 Created");
    assert!(b.contains("\"id\":1"));

    let (st, _) = post_json(
        addr1,
        "/col/users",
        r#"{"data":{"name":"Linus","role":"eng","score":90}}"#,
    );
    assert_eq!(st, "HTTP/1.1 201 Created");

    let (st, _) = post_json(
        addr1,
        "/col/users",
        r#"{"data":{"name":"Grace","role":"admin","score":94}}"#,
    );
    assert_eq!(st, "HTTP/1.1 201 Created");

    // 4. Schema validation rejection (missing `data` -> 422)
    let (st, _) = post_json(addr1, "/col/users", r#"{"wrong":1}"#);
    assert_eq!(st, "HTTP/1.1 422 Unprocessable Entity");

    // 5. Update user #2
    let (st, b) = put_json(
        addr1,
        "/col/users/2",
        r#"{"data":{"name":"Linus","role":"eng","score":92}}"#,
    );
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"score\":92"));

    // 6. Rich Query: score >= 92, sorted desc, limit 2
    let (st, b) = post_json(
        addr1,
        "/col/users/query",
        r#"{"where":[{"field":"score","op":"gte","value":92}],"sort_by":"score","order":"desc","limit":2}"#,
    );
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"total\":3"));
    assert!(b.contains("\"count\":2"));
    let ada_pos = b.find("\"Ada\"").expect("Ada in top 2");
    let grace_pos = b.find("\"Grace\"").expect("Grace in top 2");
    assert!(ada_pos < grace_pos, "expected Ada (98) before Grace (94)");

    // 7. Aggregation: group_by role with metric score (admin: avg=96, eng: avg=92)
    let (st, b) = post_json(
        addr1,
        "/col/users/aggregate",
        r#"{"group_by":"role","metric":"score"}"#,
    );
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(
        b.contains("\"group\":\"admin\",\"count\":2,\"metric\":\"score\",\"sum\":192,\"min\":94,\"max\":98,\"avg\":96"),
        "unexpected aggregate response: {b}"
    );
    assert!(
        b.contains("\"group\":\"eng\",\"count\":1,\"metric\":\"score\",\"sum\":92,\"min\":92,\"max\":92,\"avg\":92"),
        "unexpected aggregate response: {b}"
    );

    // 8. Transactional batch ROLLBACK (insert succeeds in-mem, then delete #999 fails -> full rollback!)
    let (st, b) = post_json(
        addr1,
        "/admin/batch",
        r#"{"ops":[{"op":"insert","col":"users","data":{"name":"Ghost","role":"eng","score":1}},{"op":"delete","col":"users","id":999}]}"#,
    );
    assert_eq!(st, "HTTP/1.1 400 Bad Request");
    assert!(b.contains("batch rolled back"));

    // 9. Verify Ghost was rolled back (still only 3 users)
    let (st, b) = send_req(addr1, "GET /col/users HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"count\":3"));
    assert!(!b.contains("Ghost"));

    // 10. Transactional batch COMMIT (insert into `logs` + delete user #2)
    let (st, b) = post_json(
        addr1,
        "/admin/batch",
        r#"{"ops":[{"op":"insert","col":"logs","data":{"msg":"migrated"}},{"op":"delete","col":"users","id":2}]}"#,
    );
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"committed\":2"));

    // 11. TTL Expiration: insert doc with 1ms TTL, wait, verify 404 + sweep
    let (st, b) = post_json(
        addr1,
        "/col/cache",
        r#"{"data":{"k":"temp"},"ttl_ms":1}"#,
    );
    assert_eq!(st, "HTTP/1.1 201 Created");
    assert!(b.contains("\"id\":5"));
    std::thread::sleep(std::time::Duration::from_millis(10));

    // 12. Expired doc returns 404
    let (st, _) = send_req(addr1, "GET /col/cache/5 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, "HTTP/1.1 404 Not Found");

    // 13. Sweep reclaims expired doc
    let (st, b) = post_json(addr1, "/admin/sweep", "{}");
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"purged\":1"));
    assert!(b.contains("\"remaining\":3"));

    t1.join().expect("phase 1 server shutdown");

    // ===== PHASE 2: Boot brand-new VM #2 from the persisted JSON file on disk! =====
    let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr2 = listener2.local_addr().unwrap();
    let t2 = std::thread::spawn(move || {
        let mut vm = Vm::new(reg_mod_2).unwrap();
        vm.max_http_requests = Some(3);
        vm.run_main().unwrap();
        vm.serve_http_on_listener(listener2).unwrap();
    });

    // 1. Health shows 3 live docs across ["logs", "users"] survived restart
    let (st, b) = send_req(addr2, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"live_docs\":3"));
    assert!(b.contains("[\"logs\",\"users\"]"));

    // 2. O(1) rebuilt secondary index finds user #1 (Ada)
    let (st, b) = send_req(addr2, "GET /col/users/1 HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"name\":\"Ada\""));

    // 3. Monotonic next_id survived restart (new insert gets id >= 6)
    let (st, b) = post_json(
        addr2,
        "/col/logs",
        r#"{"data":{"msg":"after_restart"}}"#,
    );
    assert_eq!(st, "HTTP/1.1 201 Created");
    assert!(b.contains("\"id\":6"));

    t2.join().expect("phase 2 server shutdown");
    let _ = std::fs::remove_file(&db_file);
}

#[test]
fn decompiler_resugars_spec_examples_and_roundtrips_token_for_token() {
    // 1. Hello World (bare 2 tokens)
    let bare = compile_with_options(
        "say Hello, world!\n",
        spec_section4_tables(),
        CompileOptions {
            emit_source_map: false,
            bare_script_expr: true,
        },
    )
    .unwrap();
    let dsl_hello = decompile_expr(&bare.tokens, &bare.tables).unwrap();
    assert_eq!(dsl_hello.trim(), "say Hello, world!");
    let bare2 = compile_with_options(
        &dsl_hello,
        spec_section4_tables(),
        CompileOptions {
            emit_source_map: false,
            bare_script_expr: true,
        },
    )
    .unwrap();
    assert_eq!(bare.tokens, bare2.tokens);

    // 2. find_item (re-sugars pipe + `it` and round-trips identically)
    let find_src = "fn find_item items id\n  items | find it.id == id\n";
    let m1 = compile_with_options(find_src, spec_section4_tables(), CompileOptions::default()).unwrap();
    let dsl = decompile(&m1).unwrap();
    assert!(
        dsl.contains("p0 | find it.id == p1"),
        "expected re-sugared pipe with `it`, got:\n{dsl}"
    );
    let m2 = compile_with_options(&dsl, spec_section4_tables(), CompileOptions::default()).unwrap();
    assert_eq!(m1.tokens, m2.tokens);

    // 3. post_item (re-sugars `?.`, `+=`, `.push`, and round-trips exact 50 tokens!)
    let post_src = r#"
fn post_item store req
  name = req.json?.name
  if not name
    ret http.err 400 "missing name"
  item = {id: store.next_id name}
  store.next_id += 1
  store.items.push item
  http.send 201 item
"#;
    let p1 = compile_with_options(post_src, spec_section4_tables(), CompileOptions::default()).unwrap();
    let post_dsl = decompile(&p1).unwrap();
    assert!(
        post_dsl.contains("p0.next_id += 1"),
        "expected re-sugared `+=`, got:\n{post_dsl}"
    );
    assert!(
        post_dsl.contains("p1.json?.name"),
        "expected `?.` optional get, got:\n{post_dsl}"
    );
    let p2 = compile_with_options(&post_dsl, spec_section4_tables(), CompileOptions::default()).unwrap();
    assert_eq!(p1.tokens.len(), 50);
    assert_eq!(p1.tokens, p2.tokens);
}

#[test]
fn decompiler_roundtrips_real_apps_and_complex_programs() {
    // Round-trip both real-world example applications: server.plang (341 tokens) and docdb.plang (1,842 tokens)!
    for path in [
        "examples/web-server/server.plang",
        "examples/docdb/docdb.plang",
    ] {
        let src = std::fs::read_to_string(path).unwrap();
        let m1 = compile(&src).expect("compile original");
        verify_module(&m1).expect("verify original");

        let dsl = decompile(&m1).expect("decompile");
        let m2 = compile(&dsl).unwrap_or_else(|e| {
            panic!("re-compile failed on decompiled `{path}`: {e}\n--- DECOMPILED ---\n{dsl}")
        });
        verify_module(&m2).expect("verify recompiled");

        // Exact token-for-token invariance (PLBC -> DSL -> PLBC)!
        assert_eq!(
            m1.tokens.len(),
            m2.tokens.len(),
            "token count drifted on `{path}`: {} vs {}\n--- DECOMPILED ---\n{dsl}",
            m1.tokens.len(),
            m2.tokens.len()
        );
        assert_eq!(
            m1.tokens, m2.tokens,
            "token stream mismatch after round-trip on `{path}`"
        );
    }

    // Also verify behavioral + token round-trip on closures, <BOX>, match, try/catch, defer, loops, and concat
    let complex = r#"
pub type Item {id: int name: str}

pub fn make_acc start
  n = start
  fn delta ->
    n += delta
    n

fn qsort xs
  if len xs <= 1
    ret xs
  p = xs[0]
  rest = xs | drop 1
  concat (qsort (rest | keep it < p)) [p] (qsort (rest | keep it >= p))

fn main
  acc = make_acc 10
  out acc(5)
  out acc(-3)
  out qsort [4 1 7 2 5]
  res = try
    fail "oops"
  catch e
    "caught:$e"
  out res
  log = []
  defer log.push "end"
  log.push "start"
  out log
  out match {id: 1 name: "a"}
    Item -> "is_item"
    _ -> "other"
"#;
    let (v1, out1) = compile_and_run(complex).expect("run original");
    let m1 = compile(complex).unwrap();
    let dsl = decompile(&m1).unwrap();
    let m2 = compile(&dsl).unwrap_or_else(|e| {
        panic!("recompile complex failed: {e}\n{dsl}")
    });
    verify_module(&m2).unwrap();
    assert_eq!(m1.tokens, m2.tokens);
    let (v2, out2) = compile_and_run(&dsl).expect("run decompiled");
    assert!(v1.structural_eq(&v2));
    assert_eq!(out1, out2);
}

#[test]
fn expanded_stdlib_intrinsics_and_decompiler_roundtrip() {
    let src = r#"
fn main
  # #11 sqrt & #12 clamp
  out sqrt 16
  out clamp 15 0 10
  out clamp(-3, 0, 10)
  out clamp 5 0 10

  # #29 rev (list and string)
  out ([1 2 3 4] | rev)
  out ("hello" | rev)

  # #30 keys & #31 vals (record and dict)
  r = {b: 2 a: 1}
  out (r | keys)
  out (r | vals)
  d = dict{"x": 10 "y": 20}
  out (d | keys)
  out (d | vals)

  # #40 index & #41 repeat
  out ("hello world" | index "world")
  out ("hello" | index "xyz")
  out ("ab" | repeat 3)

  # #96 copy (deep clone isolates mutation)
  orig = {items: [1 2] meta: {v: 1}}
  cloned = copy orig
  cloned.items.push 99
  cloned.meta.v = 42
  out len orig.items
  out orig.meta.v
  out len cloned.items
  out cloned.meta.v

  # #97 merge (records and dicts)
  m = merge {a: 1 b: 2} {b: 20 c: 30}
  out m.a
  out m.b
  out m.c
  dm = merge dict{"k": 1} dict{"k": 9 "z": 2}
  out dm["k"]
  out dm["z"]

  # #98 zip & #99 enum
  out ([1 2 3] | zip ["a" "b" "c"])
  out (["x" "y"] | enum | map "${it.i}:${it.val}")
"#;
    let m1 = compile(src).expect("compile expanded stdlib");
    verify_module(&m1).expect("verify expanded stdlib");
    let dsl = decompile(&m1).expect("decompile expanded stdlib");
    let m2 = compile(&dsl).expect("recompile expanded stdlib");
    verify_module(&m2).expect("verify recompiled expanded stdlib");
    assert_eq!(m1.tokens, m2.tokens);

    let (_, stdout) = compile_and_run(src).expect("run expanded stdlib");
    assert_eq!(
        stdout,
        vec![
            "4.0",
            "10",
            "0",
            "5",
            "[4, 3, 2, 1]",
            "olleh",
            "[\"b\", \"a\"]",
            "[2, 1]",
            "[\"x\", \"y\"]",
            "[10, 20]",
            "6",
            "none",
            "ababab",
            "2",
            "1",
            "3",
            "42",
            "1",
            "20",
            "30",
            "9",
            "2",
            "[[1, \"a\"], [2, \"b\"], [3, \"c\"]]",
            "[\"0:x\", \"1:y\"]",
        ]
    );
}

#[test]
fn multi_file_use_module_resolution_visibility_and_cycles() {
    use prefix_compiler::compile_file;

    // 1. Real multi-module example (diamond import: main -> stats -> math_ext & main -> math_ext)
    let module = compile_file("examples/multi-module/main.plang").expect("compile multi-module");
    verify_module(&module).expect("verify multi-module");
    let mut vm = Vm::new(module).expect("init multi-module vm");
    vm.run_main().expect("run multi-module main");
    assert_eq!(
        vm.stdout,
        vec![
            "sensors",
            "5",
            "180",
            "[30, 100, 40, 10, 0]",
            "100",
            "avg,count,label,reversed,rms,total",
        ]
    );

    // 2. Private symbol access must fail at compile time
    let tmp_dir = std::env::temp_dir().join(format!(
        "prefix_mod_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    std::fs::write(
        tmp_dir.join("secret.plang"),
        "fn hidden x\n  x + 1\npub fn visible x\n  hidden x\n",
    )
    .unwrap();
    std::fs::write(
        tmp_dir.join("bad_caller.plang"),
        "use secret\nout secret.hidden 5\n",
    )
    .unwrap();
    let err = compile_file(tmp_dir.join("bad_caller.plang")).unwrap_err();
    assert!(
        err.message.contains("not exported") || err.message.contains("hidden"),
        "expected visibility error, got: {err}"
    );

    // 3. Circular import detection (a -> b -> a)
    std::fs::write(tmp_dir.join("cyc_a.plang"), "use cyc_b\npub fn fa\n  1\n").unwrap();
    std::fs::write(tmp_dir.join("cyc_b.plang"), "use cyc_a\npub fn fb\n  2\n").unwrap();
    let cyc_err = compile_file(tmp_dir.join("cyc_a.plang")).unwrap_err();
    assert!(
        cyc_err.message.contains("circular"),
        "expected circular import error, got: {cyc_err}"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn concurrent_http_keep_alive_and_parallel_clients() {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};

    let src = r#"
use http

state = {count: 0}

post "/inc" req
  state.count += 1
  http.send 200 {count: state.count}

get "/count" req
  http.send 200 {count: state.count}
"#;
    let module = compile(src).expect("compile concurrent server");
    verify_module(&module).expect("verify concurrent server");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let addr = listener.local_addr().unwrap();

    // 8 parallel clients x 4 keep-alive requests each + 1 final GET /count = 33 requests
    let server = std::thread::spawn(move || {
        let mut vm = Vm::new(module).unwrap();
        vm.max_http_requests = Some(33);
        vm.run_main().unwrap();
        vm.serve_http_on_listener(listener).unwrap();
    });

    fn read_http_response(reader: &mut BufReader<TcpStream>) -> (String, String) {
        let mut status_line = String::new();
        reader.read_line(&mut status_line).unwrap();
        let mut content_len = 0usize;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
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
        let mut body = vec![0u8; content_len];
        reader.read_exact(&mut body).unwrap();
        (
            status_line.trim().to_string(),
            String::from_utf8(body).unwrap(),
        )
    }

    let mut handles = Vec::new();
    for _ in 0..8 {
        handles.push(std::thread::spawn(move || {
            let mut stream = TcpStream::connect(addr).expect("connect client");
            let cloned = stream.try_clone().unwrap();
            let mut reader = BufReader::new(cloned);
            // Send 4 requests over a SINGLE persistent HTTP/1.1 keep-alive connection!
            for i in 0..4 {
                let conn = if i == 3 { "close" } else { "keep-alive" };
                let req = format!(
                    "POST /inc HTTP/1.1\r\nHost: localhost\r\nConnection: {conn}\r\nContent-Length: 2\r\n\r\n{{}}"
                );
                stream.write_all(req.as_bytes()).unwrap();
                let (status, body) = read_http_response(&mut reader);
                assert_eq!(status, "HTTP/1.1 200 OK");
                assert!(body.contains("\"count\":"));
            }
        }));
    }
    for h in handles {
        h.join().expect("client finished cleanly");
    }

    // Verify exact atomic total = 32 across all 8 parallel clients
    let mut final_s = TcpStream::connect(addr).unwrap();
    final_s
        .write_all(b"GET /count HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut final_resp = String::new();
    final_s.read_to_string(&mut final_resp).unwrap();
    assert!(
        final_resp.ends_with("{\"count\":32}"),
        "expected exact count 32, got:\n{final_resp}"
    );

    server.join().expect("concurrent server shutdown cleanly");
}

#[test]
fn ordered_dict_o1_scaling_10k_entries() {
    let src = r#"
fn main
  d = dict{}
  i = 0
  while i < 10000
    d["k$i"] = i * 3
    i += 1
  total = 0
  j = 0
  while j < 10000
    total += d["k$j"]
    j += 1
  out len d
  out d["k0"]
  out d["k9999"]
  out total
"#;
    let t0 = std::time::Instant::now();
    let (_, stdout) = compile_and_run(src).expect("run 10k dict scaling test");
    let elapsed_ms = t0.elapsed().as_millis();
    assert_eq!(stdout, vec!["10000", "0", "29997", "149985000"]);
    // O(1) HashMap-backed OrderedDict must easily finish 20k ops well under 5s even in debug mode
    assert!(
        elapsed_ms < 5000,
        "10k dict insert+lookup took too long: {elapsed_ms}ms"
    );
}

#[test]
fn aot_matches_vm_on_all_core_features_and_stdlib() {
    let src = r#"
type User {id: int name: str}

fn make_counter start
  n = start
  fn step ->
    n += step
    n

fn test_defer_and_ret x
  log = []
  defer log.push "d1"
  defer log.push "d2"
  if x > 0
    ret {val: x * 2 log}
  {val: 0 log}

fn classify v
  match v
    0 -> "zero"
    "hi" -> "greeting"
    User -> "user_schema"
    int -> "some_int"
    _ -> "other"

fn main
  c = make_counter 10
  out c 5
  out c 7

  # Loops + break/continue inside and outside try
  acc = 0
  for i in 0..10
    if i == 2
      continue
    if i == 6
      break
    acc += i
  out acc

  # Try inside loop + break from inside try
  acc2 = 0
  for i in 0..8
    try
      if i == 3
        fail "skip3"
      if i == 5
        break
      acc2 += i
    catch e
      acc2 += 100
  out acc2

  # Defer order on early return
  r = test_defer_and_ret 21
  out r.val
  out r.log | join ","

  # Match patterns
  out classify 0
  out classify "hi"
  out classify {id: 1 name: "Ada"}
  out classify 42
  out classify true

  # Pipes, collections, dicts, math, strings, json
  nums = [5 2 8 2 1 9 4]
  out nums | keep it > 2 | sort | uniq | map it * 10 | sum
  d = dict{"a": 1 "b": 2}
  d["c"] = 3
  out len d
  out "b" in d
  out d | keys | sort | join "-"
  parsed = json.parse "{\"ok\":true,\"items\":[10,20,30]}"
  out parsed.ok
  out parsed.items[1]
  out repeat "ab" 3
  out index "prefix-compiler" "comp"
  out clamp 150 0 100
  out sqrt 16
  out [1 2 3] | rev | map (str it) | join ","
  m = merge {a: 1 b: 2} {b: 20 c: 30}
  out m.b
  out m.c
  out len (zip [1 2] ["x" "y"])
  out len (enum ["a" "b" "c"])
  say Done AOT parity!
"#;

    let module = compile(src).expect("compile AOT parity test");
    verify_module(&module).expect("verify AOT parity test");

    // 1. Run on Tier 2 VM for ground-truth stdout
    let mut vm = Vm::new(module.clone()).expect("vm init");
    vm.run_main().expect("vm run");

    // 2. Build standalone native AOT binary and execute it
    let out_bin = std::env::temp_dir().join(format!("prefix_aot_parity_{}", std::process::id()));
    prefix_compiler::build_native_binary(&module, &out_bin, None).expect("AOT build");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT binary");
    let _ = std::fs::remove_file(&out_bin);

    assert!(
        output.status.success(),
        "AOT binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, vm.stdout, "AOT stdout must match VM stdout identically");
}

#[test]
fn aot_compiles_multi_module_from_plbc() {
    let module = prefix_compiler::compile_file(std::path::Path::new(
        "examples/multi-module/main.plang",
    ))
    .expect("compile multi-module");
    verify_module(&module).expect("verify multi-module");

    // Round-trip through .plbc binary format before AOT compilation
    let plbc_bytes = module.to_bytes();
    let decoded = CompiledModule::from_bytes(&plbc_bytes).expect("decode plbc");

    let mut vm = Vm::new(decoded.clone()).expect("vm init");
    vm.run_main().expect("vm run");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_multimod_{}", std::process::id()));
    prefix_compiler::build_native_binary(&decoded, &out_bin, None).expect("AOT build from plbc");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT multi-module binary");
    let _ = std::fs::remove_file(&out_bin);

    assert!(
        output.status.success(),
        "AOT multi-module binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, vm.stdout);
}

#[test]
fn aot_compiles_docdb_and_serves_live_http() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    // Reserve a free ephemeral port
    let tmp_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = tmp_listener.local_addr().unwrap().port();
    drop(tmp_listener);

    let module = prefix_compiler::compile_file(std::path::Path::new(
        "examples/docdb/docdb.plang",
    ))
    .expect("compile docdb.plang");
    verify_module(&module).expect("verify docdb.plang");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_docdb_{}", std::process::id()));
    let db_file = std::env::temp_dir().join(format!("prefix_aot_docdb_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&db_file);

    prefix_compiler::build_native_binary(&module, &out_bin, None).expect("AOT build docdb");

    let mut child = std::process::Command::new(&out_bin)
        .env("PORT", port.to_string())
        .env("DB_PATH", db_file.to_string_lossy().as_ref())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn AOT docdb binary");

    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    // Wait up to 3 seconds for server socket to listen
    let mut ready = false;
    for _ in 0..60 {
        if TcpStream::connect(addr).is_ok() {
            ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(ready, "AOT docdb server failed to start listening on port {port}");

    let http_req = |method: &str, path: &str, body: Option<&str>| -> (String, String) {
        let mut s = TcpStream::connect(addr).expect("connect to AOT docdb");
        let req = match body {
            Some(b) => format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                b.len()
            ),
            None => format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
        };
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let (head, body_part) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
        let status = head.lines().next().unwrap_or("").to_string();
        (status, body_part.to_string())
    };

    // 1. Health
    let (st, b) = http_req("GET", "/health", None);
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"status\":\"ok\""));

    // 2. Insert 2 docs
    let (st, b) = http_req("POST", "/col/users", Some(r#"{"data":{"name":"Ada","role":"eng","score":98}}"#));
    assert_eq!(st, "HTTP/1.1 201 Created");
    assert!(b.contains("\"id\":1"));

    let (st, b) = http_req("POST", "/col/users", Some(r#"{"data":{"name":"Grace","role":"eng","score":92}}"#));
    assert_eq!(st, "HTTP/1.1 201 Created");
    assert!(b.contains("\"id\":2"));

    // 3. Query with filter + sort
    let (st, b) = http_req(
        "POST",
        "/col/users/query",
        Some(r#"{"where":[{"field":"role","op":"eq","value":"eng"}],"sort_by":"score","order":"desc"}"#),
    );
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"count\":2"));
    assert!(b.find("Ada").unwrap() < b.find("Grace").unwrap());

    // 4. Aggregate
    let (st, b) = http_req(
        "POST",
        "/col/users/aggregate",
        Some(r#"{"group_by":"role","metric":"score"}"#),
    );
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"sum\":190"));
    assert!(b.contains("\"avg\":95"));

    // 5. Batch rollback on error
    let (st, b) = http_req(
        "POST",
        "/admin/batch",
        Some(r#"{"ops":[{"op":"insert","col":"users","data":{"name":"Ghost","role":"eng","score":1}},{"op":"delete","col":"users","id":999}]}"#),
    );
    assert_eq!(st, "HTTP/1.1 400 Bad Request");
    assert!(b.contains("batch rolled back"));

    let (st, b) = http_req("GET", "/col/users", None);
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(b.contains("\"count\":2"));
    assert!(!b.contains("Ghost"));

    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_file(&out_bin);
    let _ = std::fs::remove_file(&db_file);
}

#[test]
fn http_fetch_get_post_headers_chunked_and_timeout_vm_and_aot() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::Duration;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);

    let srv = std::thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    std::thread::spawn(move || {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = Vec::new();
                        let mut tmp = [0u8; 4096];
                        let header_end = loop {
                            if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                break p;
                            }
                            match stream.read(&mut tmp) {
                                Ok(0) | Err(_) => return,
                                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                            }
                        };
                        let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                        let mut lines = head.split("\r\n");
                        let req_line = lines.next().unwrap_or("");
                        let mut parts = req_line.split_whitespace();
                        let method = parts.next().unwrap_or("GET");
                        let path = parts.next().unwrap_or("/");
                        let mut cl: usize = 0;
                        let mut x_token = String::new();
                        for l in lines {
                            if let Some((k, v)) = l.split_once(':') {
                                if k.trim().eq_ignore_ascii_case("content-length") {
                                    cl = v.trim().parse().unwrap_or(0);
                                } else if k.trim().eq_ignore_ascii_case("x-token") {
                                    x_token = v.trim().to_string();
                                }
                            }
                        }
                        let body_start = header_end + 4;
                        while buf.len() < body_start + cl {
                            match stream.read(&mut tmp) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                            }
                        }
                        let req_body = String::from_utf8_lossy(&buf[body_start..(body_start + cl).min(buf.len())]).into_owned();

                        match (method, path) {
                            ("GET", "/json") => {
                                let payload = r#"{"msg":"hello","n":42}"#;
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nX-Server: prefix-mock\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                                    payload.len()
                                );
                                let _ = stream.write_all(resp.as_bytes());
                            }
                            ("POST", "/echo") => {
                                let payload = format!(r#"{{"token":"{x_token}","received":{req_body}}}"#);
                                let resp = format!(
                                    "HTTP/1.1 201 Created\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                                    payload.len()
                                );
                                let _ = stream.write_all(resp.as_bytes());
                            }
                            ("GET", "/chunked") => {
                                let resp = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n8\r\nchunked-\r\n9\r\nresponse-\r\n2\r\nok\r\n0\r\n\r\n";
                                let _ = stream.write_all(resp.as_bytes());
                            }
                            ("GET", "/slow") => {
                                std::thread::sleep(Duration::from_millis(250));
                                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nlate");
                            }
                            _ => {
                                let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                            }
                        }
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    let src = format!(
        r#"
fn main
  base = "http://127.0.0.1:{port}"

  # 1. GET JSON + custom response header
  r1 = http.fetch "$base/json"
  out r1.status
  out r1.ok
  out r1.headers["x-server"]
  out r1.json.msg
  out r1.json.n

  # 2. POST JSON + custom request header
  r2 = http.fetch "$base/echo" {{method: "POST" headers: dict{{"X-Token": "sec123"}} json: {{name: "Ada" score: 99}}}}
  out r2.status
  out r2.json.token
  out r2.json.received.name
  out r2.json.received.score

  # 3. Chunked Transfer-Encoding decoding
  r3 = http.fetch "$base/chunked"
  out r3.status
  out r3.body

  # 4. Client timeout caught cleanly via try/catch
  timed_out = false
  try
    http.fetch "$base/slow" {{timeout_ms: 40}}
  catch e
    timed_out = "timed out" in str(e)
  out timed_out
"#
    );

    let expected = vec![
        "200",
        "true",
        "prefix-mock",
        "hello",
        "42",
        "201",
        "sec123",
        "Ada",
        "99",
        "200",
        "chunked-response-ok",
        "true",
    ];

    let module = compile(&src).expect("compile http.fetch test");
    verify_module(&module).expect("verify http.fetch test");

    // 1. Run on Tier 2 VM
    let mut vm = Vm::new(module.clone()).expect("vm init");
    vm.run_main().expect("vm run http.fetch");
    assert_eq!(vm.stdout, expected, "VM http.fetch mismatch");

    // 2. Run on Tier 3 AOT Native binary
    let out_bin = std::env::temp_dir().join(format!("prefix_aot_fetch_{}", std::process::id()));
    prefix_compiler::build_native_binary(&module, &out_bin, None).expect("AOT build http.fetch");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT http.fetch");
    let _ = std::fs::remove_file(&out_bin);

    assert!(
        output.status.success(),
        "AOT http.fetch failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT http.fetch mismatch");

    stop.store(true, Ordering::Relaxed);
    let _ = srv.join();
}

#[test]
fn parallel_task_all_and_task_race_http_fanout_vm_and_aot() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::time::{Duration, Instant};

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);

    let srv = std::thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    std::thread::spawn(move || {
                        let _ = stream.set_nonblocking(false);
                        let mut buf = [0u8; 1024];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let path = req
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/");
                        // `/delay/<ms>/<tag>`
                        let segs: Vec<&str> = path.trim_start_matches('/').split('/').collect();
                        let delay_ms: u64 = segs.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
                        let tag = segs.get(2).copied().unwrap_or("x");
                        if delay_ms > 0 {
                            std::thread::sleep(Duration::from_millis(delay_ms));
                        }
                        let body = format!(r#"{{"tag":"{tag}","delay":{delay_ms}}}"#);
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });

    // Program runs:
    //  1) `task.all` across 3 parallel 90ms HTTP requests (sequential >= 270ms, parallel ~95ms)
    //  2) `task.race` between a 450ms HTTP request, a 450ms sleep, and a 25ms HTTP request
    //     (winner is "fast" in ~35ms with losing threads cancelled cleanly before returning)
    let src = format!(
        r#"
fn slow_sleep_task
  time.sleep 450
  {{json: {{tag: "slow_sleep"}}}}

fn main
  base = "http://127.0.0.1:{port}"
  t0 = time.now()
  res = task.all [
    fn -> http.fetch "$base/delay/90/alpha",
    fn -> http.fetch "$base/delay/90/beta",
    fn -> http.fetch "$base/delay/90/gamma"
  ]
  all_ms = time.now() - t0
  tags = res | map it.json.tag | join ","
  out tags
  out all_ms < 230

  t1 = time.now()
  win = task.race [
    fn -> http.fetch "$base/delay/450/slow_http",
    slow_sleep_task,
    fn -> http.fetch "$base/delay/25/fast_http"
  ]
  race_ms = time.now() - t1
  out win.json.tag
  out race_ms < 200
"#
    );

    let expected = vec!["alpha,beta,gamma", "true", "fast_http", "true"];

    let module = compile(&src).expect("compile parallel task test");
    verify_module(&module).expect("verify parallel task test");

    // 1. Verify on Tier 2 VM
    let t_vm = Instant::now();
    let mut vm = Vm::new(module.clone()).expect("vm init");
    vm.run_main().expect("vm run parallel tasks");
    assert_eq!(
        vm.stdout, expected,
        "VM parallel task.all/task.race mismatch (elapsed {}ms)",
        t_vm.elapsed().as_millis()
    );

    // 2. Verify on Tier 3 AOT Native binary
    let out_bin = std::env::temp_dir().join(format!("prefix_aot_tasks_{}", std::process::id()));
    prefix_compiler::build_native_binary(&module, &out_bin, None).expect("AOT build parallel tasks");
    let t_aot = Instant::now();
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT parallel tasks");
    let _ = std::fs::remove_file(&out_bin);

    assert!(
        output.status.success(),
        "AOT parallel task binary failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        aot_stdout, expected,
        "AOT parallel task.all/task.race mismatch (elapsed {}ms)",
        t_aot.elapsed().as_millis()
    );

    stop.store(true, Ordering::Relaxed);
    let _ = srv.join();
}

#[test]
fn issue1_runtime_hardening_vm_and_aot() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    // 1. Recursion depth guard, deeply nested JSON cap, self-referential containers,
    //    and self-keyed dict RefCell double-borrow safety (`d[d] = 42`).
    let src = r#"
fn inf n
  inf (n + 1)

fn main
  # Infinite recursion caught cleanly instead of stack overflow
  rec_err = try
    inf 0
  catch e
    str e
  out ("recursion depth" in rec_err)

  # Deeply nested JSON (> 128 levels) returns none cleanly
  lj = "[" | repeat 180
  rj = "]" | repeat 180
  deep_json = "$lj$rj"
  out (json.parse deep_json == none)

  # Self-referential list & dict: eq, str, copy, json.dump all terminate safely
  a = [1]
  a.push a
  out (a == a)
  out ("..." in str a)
  out (len (json.dump a) > 0)
  c = copy a
  out (len c == 2)

  # Self-keyed dict (`d[d] = 42`) must not RefCell double-borrow panic
  d = dict{}
  d[d] = 42
  out (len d)
  out (d[d])
"#;

    let expected = vec!["true", "true", "true", "true", "true", "true", "1", "42"];

    let module = compile(src).expect("compile issue1 test");
    verify_module(&module).expect("verify issue1 test");

    // Tier 2 VM
    let mut vm = Vm::new(module.clone()).expect("vm init");
    vm.run_main().expect("vm run issue1");
    assert_eq!(vm.stdout, expected, "VM issue1 mismatch");

    // Tier 3 AOT Native binary
    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue1_{}", std::process::id()));
    prefix_compiler::build_native_binary(&module, &out_bin, None).expect("AOT build issue1");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue1");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue1 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue1 mismatch");

    // 2. HTTP server header/body caps & invalid Content-Length hardening (431 / 413 / 400 / 200)
    let srv_src = r#"
get "/ok" req
  http.send 200 {ok: true}
"#;
    let srv_mod = compile(srv_src).expect("compile http hardening srv");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let t = std::thread::spawn(move || {
        let mut vm = Vm::new(srv_mod).unwrap();
        vm.max_http_requests = Some(1);
        vm.run_main().unwrap();
        vm.serve_http_on_listener(listener).unwrap();
    });

    let send_raw = |bytes: &[u8]| -> String {
        let mut s = TcpStream::connect(addr).expect("connect hardening srv");
        let _ = s.write_all(bytes);
        let _ = s.shutdown(std::net::Shutdown::Write);
        let mut resp = String::new();
        let _ = s.read_to_string(&mut resp);
        resp.lines().next().unwrap_or("").to_string()
    };

    // Oversized header (> 64 KiB) -> 431
    let mut big_hdr = b"GET /ok HTTP/1.1\r\nX-Big: ".to_vec();
    big_hdr.resize(70 * 1024, b'A');
    big_hdr.extend_from_slice(b"\r\n\r\n");
    assert_eq!(send_raw(&big_hdr), "HTTP/1.1 431 Request Header Fields Too Large");

    // Oversized Content-Length (> 32 MiB) -> 413
    assert_eq!(
        send_raw(b"POST /ok HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999999999\r\n\r\n"),
        "HTTP/1.1 413 Payload Too Large"
    );

    // Non-numeric / overflowing Content-Length -> 400
    assert_eq!(
        send_raw(b"POST /ok HTTP/1.1\r\nHost: localhost\r\nContent-Length: not_a_num\r\n\r\n"),
        "HTTP/1.1 400 Bad Request"
    );

    // Server still healthy after malformed requests -> 200
    assert_eq!(
        send_raw(b"GET /ok HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
        "HTTP/1.1 200 OK"
    );

    t.join().expect("hardening server shutdown");
}

#[test]
fn issue2_collections_chars_fs_vm_aot_and_roundtrip() {
    let uid = format!(
        "prefix_issue2_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tmp_dir = std::env::temp_dir().join(&uid).to_string_lossy().to_string();

    let src = format!(
        r#"
fn main
  # pop (intrinsic + .pop() sugar, including empty -> none)
  xs = [10 20 30]
  out xs.pop()
  out (pop xs)
  out xs.pop()
  out xs.pop()

  # del on list (positive & negative index) and dict (key + re-index check)
  ys = ["a" "b" "c" "d"]
  del ys 1
  del ys (-1)
  out (ys | join ",")

  d = dict{{"k1": 1 "k2": 2 "k3": 3}}
  del d "k2"
  del d "missing"
  out (d | keys | join ",")
  out d["k3"]

  # chr & ord (ASCII + Unicode) + invalid codepoint catch
  out (ord "A")
  out (chr 65)
  out (chr (ord "🚀"))
  bad_chr = try
    chr -1
  catch e
    "caught"
  out bad_chr

  # str.lines (LF, CRLF, trailing newline)
  out ("one\r\ntwo\nthree\n" | str.lines | join "|")

  # fs.mkdir, fs.stat, fs.remove (with defer cleanup)
  root = "{tmp_dir}"
  nested = "$root/sub/deep"
  fs.mkdir nested
  defer fs.remove root
  st_dir = fs.stat nested
  out st_dir.is_dir
  out st_dir.is_file

  f = "$nested/hello.txt"
  fs.write f "hello!"
  st_f = fs.stat f
  out st_f.is_file
  out st_f.size
  out (st_f.modified_ms > 0)

  fs.remove f
  out (fs.exists f)
  missing_stat = try
    fs.stat f
  catch e
    "missing"
  out missing_stat
"#
    );

    let expected = vec![
        "30",
        "20",
        "10",
        "none",
        "a,c",
        "k1,k3",
        "3",
        "65",
        "A",
        "🚀",
        "caught",
        "one|two|three",
        "true",
        "false",
        "true",
        "6",
        "true",
        "false",
        "missing",
    ];

    // 1. Compile, verify, and decompiler round-trip exact token equality
    let m1 = compile(&src).expect("compile issue2");
    verify_module(&m1).expect("verify issue2");
    let dsl = decompile(&m1).expect("decompile issue2");
    let m2 = compile(&dsl).expect("recompile issue2");
    verify_module(&m2).expect("verify recompiled issue2");
    assert_eq!(m1.tokens, m2.tokens, "issue2 decompiler roundtrip token mismatch");

    // 2. Tier 2 VM
    let mut vm = Vm::new(m1.clone()).expect("vm init issue2");
    vm.run_main().expect("vm run issue2");
    assert_eq!(vm.stdout, expected, "VM issue2 mismatch");
    assert!(!std::path::Path::new(&tmp_dir).exists(), "VM defer fs.remove failed");

    // 3. Tier 3 AOT Native binary
    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue2_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m1, &out_bin, None).expect("AOT build issue2");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue2");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue2 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue2 mismatch");
    assert!(!std::path::Path::new(&tmp_dir).exists(), "AOT defer fs.remove failed");
}

#[test]
fn issue3_cli_stdin_proc_and_exit_vm_and_aot() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    // Part A: io.read_line, io.stdin, and proc.run (env, stdin, cwd, non-zero exit)
    let src_io_proc = r#"
fn main
  l1 = io.read_line()
  l2 = io.read_line()
  rest = io.stdin()
  out l1
  out l2
  out (rest | trim)

  r_env = proc.run "printenv" ["PLANG_TEST_VAR"] {env: dict{"PLANG_TEST_VAR": "ok_42"}}
  out r_env.ok
  out (r_env.stdout | trim)

  r_in = proc.run "cat" [] {stdin: "lineA\nlineB\n"}
  out (r_in.stdout | str.lines | join "+")

  r_cwd = proc.run "pwd" [] {cwd: "/tmp"}
  out (r_cwd.stdout | trim | ends "tmp")

  r_fail = proc.run "sh" ["-c" "echo bad_err >&2; exit 7"]
  out r_fail.ok
  out r_fail.status
  out (r_fail.stderr | trim)
"#;

    let expected_io = vec![
        "first line",
        "second line",
        "third line",
        "true",
        "ok_42",
        "lineA+lineB",
        "true",
        "false",
        "7",
        "bad_err",
    ];
    let stdin_data = b"first line\r\nsecond line\nthird line\n";

    let mod_io = compile(src_io_proc).expect("compile issue3 io/proc");
    verify_module(&mod_io).expect("verify issue3 io/proc");

    // VM with stdin_override
    let mut vm = Vm::new(mod_io.clone()).expect("vm init issue3");
    vm.stdin_override = Some(std::io::Cursor::new(stdin_data.to_vec()));
    vm.run_main().expect("vm run issue3 io/proc");
    assert_eq!(vm.stdout, expected_io, "VM issue3 io/proc mismatch");

    // AOT with piped stdin
    let bin_io = std::env::temp_dir().join(format!("prefix_aot_issue3_io_{}", std::process::id()));
    prefix_compiler::build_native_binary(&mod_io, &bin_io, None).expect("AOT build issue3 io");
    let mut child = Command::new(&bin_io)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn AOT issue3 io");
    child.stdin.as_mut().unwrap().write_all(stdin_data).unwrap();
    let out_io = child.wait_with_output().expect("wait AOT issue3 io");
    let _ = std::fs::remove_file(&bin_io);
    assert!(
        out_io.status.success(),
        "AOT issue3 io failed: {}",
        String::from_utf8_lossy(&out_io.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&out_io.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected_io, "AOT issue3 io/proc mismatch");

    // Part B: proc.exit(42) unwinds defer AND cannot be swallowed by try...catch
    let marker = std::env::temp_dir()
        .join(format!("prefix_exit_marker_{}.txt", std::process::id()))
        .to_string_lossy()
        .to_string();
    let _ = std::fs::remove_file(&marker);

    let src_exit = format!(
        r#"
fn main
  defer fs.write "{marker}" "cleaned"
  try
    out "before_exit"
    proc.exit 42
    out "unreachable"
  catch e
    out "must_not_catch"
"#
    );
    let mod_exit = compile(&src_exit).expect("compile issue3 exit");
    verify_module(&mod_exit).expect("verify issue3 exit");

    // VM exit check
    let mut vm_exit = Vm::new(mod_exit.clone()).expect("vm init exit");
    vm_exit.run_main().expect("vm run exit");
    assert_eq!(vm_exit.exit_code, Some(42));
    assert_eq!(vm_exit.stdout, vec!["before_exit"]);
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "cleaned");
    let _ = std::fs::remove_file(&marker);

    // AOT native binary exit status check
    let bin_exit =
        std::env::temp_dir().join(format!("prefix_aot_issue3_exit_{}", std::process::id()));
    prefix_compiler::build_native_binary(&mod_exit, &bin_exit, None).expect("AOT build issue3 exit");
    let out_exit = Command::new(&bin_exit).output().expect("run AOT issue3 exit");
    let _ = std::fs::remove_file(&bin_exit);
    assert_eq!(out_exit.status.code(), Some(42), "AOT proc.exit status mismatch");
    assert_eq!(String::from_utf8_lossy(&out_exit.stdout).trim(), "before_exit");
    assert_eq!(std::fs::read_to_string(&marker).unwrap(), "cleaned");
    let _ = std::fs::remove_file(&marker);
}

#[test]
fn issue4_bytes_type_and_binary_io_vm_and_aot() {
    use std::net::TcpListener;

    let uid = format!(
        "prefix_issue4_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let bin_file = std::env::temp_dir()
        .join(format!("{uid}.jpg"))
        .to_string_lossy()
        .to_string();

    // Start a .plang binary HTTP echo/XOR server (serves 2 requests: 1 from VM, 1 from AOT)
    let srv_src = r#"
post "/xor" req
  raw = req.bytes
  out_buf = bytes.new (len raw)
  for i in 0..len raw
    out_buf[i] = raw[i] bxor 90
  http.send 200 out_buf
"#;
    let srv_mod = compile(srv_src).expect("compile binary http srv");
    verify_module(&srv_mod).expect("verify binary http srv");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv_thread = std::thread::spawn(move || {
        let mut vm = Vm::new(srv_mod).unwrap();
        vm.max_http_requests = Some(2);
        vm.run_main().unwrap();
        vm.serve_http_on_listener(listener).unwrap();
    });

    let src = format!(
        r#"
fn main
  # Constructors, indexing, mutation, slicing, pop, del, concat, rev, membership, iteration
  z = bytes.new 3
  z[0] = 255
  z[1] = 216
  z[2] = 255
  z.push 224
  out len z
  out z[0]
  out z[-1]
  out (216 in z)
  out (0 in z)
  out (bytes.hex_enc z[1..3])
  out z.pop()
  del z 0
  out (bytes.hex_enc z)

  # concat, rev, take, drop, index, copy, type, match
  c = concat (bytes.hex_dec "0102") (bytes.hex_dec "0304")
  out (bytes.hex_enc (c | rev))
  out (bytes.hex_enc (c | take 2))
  out (bytes.hex_enc (c | drop 2))
  out (c | index 3)
  c2 = copy c
  c2[0] = 99
  out c[0]
  out (type c == bytes)
  tag = match c
    bytes -> "matched_bytes"
    _ -> "other"
  out tag

  # Base64 & UTF-8 round-trip + invalid UTF-8 / invalid byte errors
  b_str = bytes.from_str "Hello, bytes!"
  b64 = bytes.b64_enc b_str
  out b64
  out (bytes.to_str (bytes.b64_dec b64))
  bad_utf8 = try
    bytes.to_str (bytes.hex_dec "fffe")
  catch e
    "bad_utf8"
  out bad_utf8
  bad_byte = try
    bytes.new [256]
  catch e
    "bad_byte"
  out bad_byte

  # Binary file I/O (raw non-UTF-8 JPEG header/footer bytes)
  jpeg = bytes.hex_dec "ffd8ffe000104a46494600ffd9"
  fs.write_bytes "{bin_file}" jpeg
  defer fs.remove "{bin_file}"
  loaded = fs.read_bytes "{bin_file}"
  out (loaded == jpeg)
  out (bytes.hex_enc loaded)

  # task.all passing bytes across threads
  t_res = task.all [
    fn -> bytes.hex_dec "deadbeef",
    fn -> bytes.hex_dec "cafebabe"
  ]
  out (bytes.hex_enc (concat t_res[0] t_res[1]))

  # Binary HTTP round-trip: POST raw bytes -> XOR 0x5A on server -> verify resp.bytes
  resp = http.fetch "http://127.0.0.1:{port}/xor" {{method: "POST" body: jpeg}}
  out resp.status
  out (len resp.bytes == len jpeg)
  # XORing again with 90 recovers original JPEG bytes exactly
  recovered = resp.bytes
  for i in 0..len recovered
    recovered[i] = recovered[i] bxor 90
  out (recovered == jpeg)
"#
    );

    let expected = vec![
        "4",
        "255",
        "224",
        "true",
        "false",
        "d8ff",
        "224",
        "d8ff",
        "04030201",
        "0102",
        "0304",
        "2",
        "1",
        "true",
        "matched_bytes",
        "SGVsbG8sIGJ5dGVzIQ==",
        "Hello, bytes!",
        "bad_utf8",
        "bad_byte",
        "true",
        "ffd8ffe000104a46494600ffd9",
        "deadbeefcafebabe",
        "200",
        "true",
        "true",
    ];

    // Compile, verify, and decompiler round-trip
    let m1 = compile(&src).expect("compile issue4");
    verify_module(&m1).expect("verify issue4");
    let dsl = decompile(&m1).expect("decompile issue4");
    let m2 = compile(&dsl).expect("recompile issue4");
    verify_module(&m2).expect("verify recompiled issue4");
    assert_eq!(m1.tokens, m2.tokens, "issue4 decompiler roundtrip token mismatch");

    // 1. Tier 2 VM
    let mut vm = Vm::new(m1.clone()).expect("vm init issue4");
    vm.run_main().expect("vm run issue4");
    assert_eq!(vm.stdout, expected, "VM issue4 mismatch");

    // 2. Tier 3 AOT Native binary
    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue4_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m1, &out_bin, None).expect("AOT build issue4");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue4");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue4 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue4 mismatch");

    srv_thread.join().expect("binary http server shutdown");
}

#[test]
fn issue5_math_and_crypto_vm_and_aot() {
    let src = r#"
fn approx a b
  abs (a - b) < 0.000001

fn main
  # 1. Pure-Rust transcendental math + rand
  pi = 4.0 * atan2 1 1
  out (approx pi 3.141592653589793)
  out (approx (sin 0) 0.0)
  out (approx (cos 0) 1.0)
  out (approx (sin (pi / 2)) 1.0)
  out (approx (cos pi) (-1.0))
  out (approx (atan2 0 (-1)) pi)
  out (approx (exp 0) 1.0)
  out (approx (log (exp 2.5)) 2.5)
  out (approx (log 1000 10) 3.0)
  out (approx (log 64 2) 6.0)

  # Domain error on log(<= 0) and bad base is catchable
  bad_log = try
    log 0
  catch e
    "caught_log"
  out bad_log
  bad_base = try
    log 10 1
  catch e
    "caught_base"
  out bad_base

  # rand() returns floats in [0.0, 1.0) and varies across samples
  r1 = rand()
  r2 = rand()
  r3 = rand()
  out (r1 >= 0.0 and r1 < 1.0 and r2 >= 0.0 and r2 < 1.0)
  out (r1 != r2 or r2 != r3)

  # 2. NIST FIPS 180-4 SHA-256 test vectors (str and bytes)
  out (crypto.sha256 "")
  out (crypto.sha256 "abc")
  out (crypto.sha256 "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")
  out (crypto.sha256 (bytes.from_str "abc"))

  # 3. RFC 4231 HMAC-SHA256 test cases 1, 2, 3, and 6 (long >64-byte key)
  k1 = bytes.hex_dec "0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b"
  out (crypto.hmac_sha256 k1 "Hi There")
  out (crypto.hmac_sha256 "Jefe" "what do ya want for nothing?")
  k3 = bytes.hex_dec "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
  d3 = bytes.hex_dec "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
  out (crypto.hmac_sha256 k3 d3)
  # Case 6: 131-byte key (0xaa * 131) -> exercises SHA-256 key hashing branch (>64B)
  k6_hex = repeat "aa" 131
  k6 = bytes.hex_dec k6_hex
  out (crypto.hmac_sha256 k6 "Test Using Larger Than Block-Size Key - Hash Key First")

  # 4. crypto.random_bytes
  rb1 = crypto.random_bytes 32
  rb2 = crypto.random_bytes 32
  out (len rb1 == 32)
  out (type rb1 == bytes)
  out (rb1 != rb2)
  out (len (crypto.random_bytes 0) == 0)

  # 5. crypto.eq (constant-time equality across str & bytes)
  out (crypto.eq "secret-token" "secret-token")
  out (crypto.eq "secret-token" "secret-tokeN")
  out (crypto.eq "short" "longer")
  out (crypto.eq (bytes.from_str "abc") (bytes.from_str "abc"))
  out (crypto.eq "abc" (bytes.from_str "abc"))
  out (crypto.eq (bytes.hex_dec "0102") (bytes.hex_dec "0103"))
"#;

    let expected = vec![
        "true",
        "true",
        "true",
        "true",
        "true",
        "true",
        "true",
        "true",
        "true",
        "true",
        "caught_log",
        "caught_base",
        "true",
        "true",
        // NIST FIPS 180-4 SHA-256 vectors
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        // RFC 4231 HMAC-SHA256 vectors (Cases 1, 2, 3, 6)
        "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7",
        "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843",
        "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe",
        "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54",
        // random_bytes
        "true",
        "true",
        "true",
        "true",
        // crypto.eq
        "true",
        "false",
        "false",
        "true",
        "true",
        "false",
    ];

    // Compile, verify, and decompiler round-trip
    let m1 = compile(src).expect("compile issue5");
    verify_module(&m1).expect("verify issue5");
    let dsl = decompile(&m1).expect("decompile issue5");
    let m2 = compile(&dsl).expect("recompile issue5");
    verify_module(&m2).expect("verify recompiled issue5");
    assert_eq!(m1.tokens, m2.tokens, "issue5 decompiler roundtrip mismatch");

    // 1. Tier 2 VM
    let mut vm = Vm::new(m1.clone()).expect("vm init issue5");
    vm.run_main().expect("vm run issue5");
    assert_eq!(vm.stdout, expected, "VM issue5 mismatch");

    // 2. Tier 3 AOT Native binary
    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue5_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m1, &out_bin, None).expect("AOT build issue5");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue5");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue5 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue5 mismatch");
}

#[test]
fn issue6_large_literals_and_http_polish_vm_and_aot() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    // Part A: Large (>31 item) list, rec, and dict literals + url.encode / url.decode
    let mut list_items = Vec::new();
    for i in 0..64 {
        list_items.push(i.to_string());
    }
    let list_lit = format!("[{}]", list_items.join(" "));

    let mut rec_fields = Vec::new();
    for i in 0..40 {
        rec_fields.push(format!("f{i}: {}", i * 2));
    }
    let rec_lit = format!("{{{}}}", rec_fields.join(" "));

    let mut dict_entries = Vec::new();
    for i in 0..40 {
        dict_entries.push(format!("\"k{i}\": {}", i * 3));
    }
    let dict_lit = format!("dict{{{}}}", dict_entries.join(" "));

    let src = format!(
        r#"
fn main
  # 64-element list literal (JPEG table size > MAX_ARITY 31)
  tbl = {list_lit}
  out len tbl
  out tbl[0]
  out tbl[31]
  out tbl[63]
  out (tbl | sum)

  # 40-field record literal (> MAX_ARITY 31)
  r = {rec_lit}
  out len (keys r)
  out r.f0
  out r.f31
  out r.f39

  # 40-entry dict literal (> MAX_ARITY 31)
  d = {dict_lit}
  out len d
  out d["k0"]
  out d["k31"]
  out d["k39"]

  # url.encode and url.decode (spaces, reserved chars, UTF-8, +, invalid % catchable)
  enc = url.encode "hello world/a+b&c=d?café"
  out enc
  out (url.decode enc)
  out (url.decode "foo+bar%20baz%21")
  bad_url = try
    url.decode "bad%ZZescape"
  catch e
    "bad_pct"
  out bad_url
"#
    );

    let expected = vec![
        "64",
        "0",
        "31",
        "63",
        "2016",
        "40",
        "0",
        "62",
        "78",
        "40",
        "0",
        "93",
        "117",
        "hello%20world%2Fa%2Bb%26c%3Dd%3Fcaf%C3%A9",
        "hello world/a+b&c=d?café",
        "foo bar baz!",
        "bad_pct",
    ];

    let m1 = compile(&src).expect("compile issue6 literals/url");
    verify_module(&m1).expect("verify issue6 literals/url");

    // Decompiler round-trip compiles & executes identically
    let dsl = decompile(&m1).expect("decompile issue6");
    let m2 = compile(&dsl).expect("recompile issue6");
    verify_module(&m2).expect("verify recompiled issue6");

    let mut vm = Vm::new(m1.clone()).expect("vm init issue6");
    vm.run_main().expect("vm run issue6");
    assert_eq!(vm.stdout, expected, "VM issue6 literals/url mismatch");

    let mut vm2 = Vm::new(m2).expect("vm init issue6 roundtrip");
    vm2.run_main().expect("vm run issue6 roundtrip");
    assert_eq!(vm2.stdout, expected, "VM issue6 roundtrip mismatch");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue6_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m1, &out_bin, None).expect("AOT build issue6");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue6");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue6 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue6 literals/url mismatch");

    // Part B: HTTP PATCH declarative route + http.use middleware chain (auth + CORS) on both VM and AOT
    let srv_src = r#"
http.use fn req next ->
  res = next req
  res.headers = dict{"Access-Control-Allow-Origin": "*" "X-Method-Seen": req.method}
  res

http.use fn req next ->
  if req.headers["x-api-key"] != "secret"
    ret (http.err 401 "unauthorized")
  req.actor = "authed-user"
  next req

patch "/items/:id:int" {name: str} req
  http.send 200 {patched_id: req.params.id name: req.json.name actor: req.actor q: req.query}
"#;
    let srv_mod = compile(srv_src).expect("compile issue6 http server");
    verify_module(&srv_mod).expect("verify issue6 http server");
    // Verify `patch` declarative route re-sugars cleanly on decompile
    let srv_dsl = decompile(&srv_mod).expect("decompile issue6 http server");
    assert!(
        srv_dsl.contains("patch \"/items/:id:int\""),
        "expected decompiled patch route sugar, got:\n{srv_dsl}"
    );
    let srv_mod2 = compile(&srv_dsl).expect("recompile issue6 http server");
    assert_eq!(srv_mod.tokens, srv_mod2.tokens, "patch route roundtrip token mismatch");

    let send_http = |addr: std::net::SocketAddr, raw_req: &str| -> (String, String, String) {
        let mut s = TcpStream::connect(addr).expect("connect http test server");
        s.write_all(raw_req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let (head, body) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
        let status = head.lines().next().unwrap_or("").to_string();
        (status, head.to_string(), body.to_string())
    };

    // Run against VM HTTP server (3 requests: 401, 422, 200)
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let vm_mod = srv_mod.clone();
    let vm_srv = std::thread::spawn(move || {
        let mut vm = Vm::new(vm_mod).unwrap();
        vm.max_http_requests = Some(3);
        vm.run_main().unwrap();
        vm.serve_http_on_listener(listener).unwrap();
    });

    // 1. Missing API key -> middleware 2 short-circuits 401, middleware 1 still attaches CORS header
    let (st, head, body) = send_http(
        addr,
        "PATCH /items/7 HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 14\r\nConnection: close\r\n\r\n{\"name\":\"new\"}",
    );
    assert_eq!(st, "HTTP/1.1 401 Unauthorized");
    assert!(head.contains("Access-Control-Allow-Origin: *"), "missing CORS header: {head}");
    assert!(head.contains("X-Method-Seen: PATCH"), "missing method header: {head}");
    assert!(body.contains("unauthorized"));

    // 2. Authed PATCH with invalid body schema -> 422
    let (st, head, _body) = send_http(
        addr,
        "PATCH /items/7 HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: secret\r\nContent-Type: application/json\r\nContent-Length: 10\r\nConnection: close\r\n\r\n{\"name\":5}",
    );
    assert_eq!(st, "HTTP/1.1 422 Unprocessable Entity");
    assert!(head.contains("Access-Control-Allow-Origin: *"));

    // 3. Valid authed PATCH with query string -> 200
    let (st, head, body) = send_http(
        addr,
        "PATCH /items/42?dry=1 HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: secret\r\nContent-Type: application/json\r\nContent-Length: 16\r\nConnection: close\r\n\r\n{\"name\":\"alpha\"}",
    );
    assert_eq!(st, "HTTP/1.1 200 OK");
    assert!(head.contains("Access-Control-Allow-Origin: *"));
    assert!(body.contains("\"patched_id\":42"));
    assert!(body.contains("\"name\":\"alpha\""));
    assert!(body.contains("\"actor\":\"authed-user\""));
    assert!(body.contains("\"q\":\"dry=1\""));

    vm_srv.join().expect("VM http server join");

    // Also verify AOT HTTP server with PATCH + middleware
    let tmp_l = TcpListener::bind("127.0.0.1:0").unwrap();
    let aot_port = tmp_l.local_addr().unwrap().port();
    drop(tmp_l);
    let aot_srv_src = format!(
        r#"
{srv_src}
http.listen {aot_port}
"#
    );
    let aot_srv_mod = compile(&aot_srv_src).expect("compile AOT http patch/mw");
    let srv_bin = std::env::temp_dir().join(format!("prefix_aot_issue6_srv_{}", std::process::id()));
    prefix_compiler::build_native_binary(&aot_srv_mod, &srv_bin, None).expect("AOT build http patch/mw");
    let mut child = std::process::Command::new(&srv_bin)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn AOT http patch/mw");
    let aot_addr = std::net::SocketAddr::from(([127, 0, 0, 1], aot_port));
    let mut ready = false;
    for _ in 0..60 {
        if TcpStream::connect(aot_addr).is_ok() {
            ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(ready, "AOT patch/middleware server failed to start");

    let (st1, head1, _) = send_http(
        aot_addr,
        "PATCH /items/9 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    );
    assert_eq!(st1, "HTTP/1.1 401 Unauthorized");
    assert!(head1.contains("Access-Control-Allow-Origin: *"));

    let (st2, head2, body2) = send_http(
        aot_addr,
        "PATCH /items/9?v=2 HTTP/1.1\r\nHost: localhost\r\nX-Api-Key: secret\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"name\":\"beta\"}",
    );
    assert_eq!(st2, "HTTP/1.1 200 OK");
    assert!(head2.contains("Access-Control-Allow-Origin: *"));
    assert!(body2.contains("\"patched_id\":9"));
    assert!(body2.contains("\"name\":\"beta\""));
    assert!(body2.contains("\"actor\":\"authed-user\""));
    assert!(body2.contains("\"q\":\"v=2\""));

    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_file(&srv_bin);
}

#[test]
fn issue7_hash_set_type_vm_and_aot() {
    let src = r#"
type Tagged {name: str tags: set}

fn main
  # Constructors: empty, list (dedup), str, dict keys
  e = set()
  out len e
  out (bool e)

  s = set [3 1 2 1 3]
  out len s
  out (bool s)
  out (2 in s)
  out (9 in s)
  out (s | sum)

  # set.add / set.del return bool indicating whether set changed; del intrinsic also works
  out (set.add s 4)
  out (set.add s 2)
  out (set.del s 1)
  out (set.del s 99)
  del s 3
  out len s

  # Insertion-order iteration and pipe operations
  acc = []
  for x in s
    acc.push x
  out (acc | map (str it) | join ",")

  # Set algebra: union, inter, diff (non-mutating)
  a = set ["x" "y" "z"]
  b = set ["y" "z" "w"]
  u = set.union a b
  i = set.inter a b
  d = set.diff a b
  out (u | sort | join ",")
  out (i | sort | join ",")
  out (d | sort | join ",")
  out len a

  # Order-independent equality & copy isolation
  s1 = set [10 20 30]
  s2 = set [30 10 20]
  out (s1 == s2)
  c = copy s1
  set.add c 40
  out (len s1)
  out (len c)

  # json.dump, match pattern, type schema, str/dict constructors
  out (json.dump (set [1 2 3]))
  out (len (set "abracadabra"))
  out (len (set dict{"a": 1 "b": 2}))

  tag = match s1
    set -> "matched_set"
    _ -> "other"
  out tag

  rec_ok = match {name: "doc" tags: (set ["rust" "plang"])}
    Tagged -> "schema_ok"
    _ -> "schema_fail"
  out rec_ok

  # Passing sets across threads via task.all (SendVal)
  res = task.all [
    fn -> set.union (set [1 2]) (set [2 3]),
    fn -> set.inter (set [2 3 4]) (set [3 4 5])
  ]
  out (res[0] | sort | map (str it) | join ",")
  out (res[1] | sort | map (str it) | join ",")
"#;

    let expected = vec![
        "0",
        "false",
        "3",
        "true",
        "true",
        "false",
        "6",
        "true",
        "false",
        "true",
        "false",
        "2",
        "2,4",
        "w,x,y,z",
        "y,z",
        "x",
        "3",
        "true",
        "3",
        "4",
        "[1,2,3]",
        "5",
        "2",
        "matched_set",
        "schema_ok",
        "1,2,3",
        "3,4",
    ];

    let m1 = compile(src).expect("compile issue7");
    verify_module(&m1).expect("verify issue7");
    let dsl = decompile(&m1).expect("decompile issue7");
    let m2 = compile(&dsl).expect("recompile issue7");
    verify_module(&m2).expect("verify recompiled issue7");
    assert_eq!(m1.tokens, m2.tokens, "issue7 decompiler roundtrip mismatch");

    let mut vm = Vm::new(m1.clone()).expect("vm init issue7");
    vm.run_main().expect("vm run issue7");
    assert_eq!(vm.stdout, expected, "VM issue7 mismatch");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue7_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m1, &out_bin, None).expect("AOT build issue7");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue7");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue7 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue7 mismatch");
}

#[test]
fn issue8_shared_concurrency_vm_and_aot() {
    let src = r#"
fn main
  # 1. Channels: unbounded & bounded producer-consumer across threads via task.all
  ch = chan.new 2
  out (type ch == chan)
  ch_match = match ch
    chan -> "is_chan"
    _ -> "no"
  out ch_match

  prod = fn ->
    for i in 1..21
      chan.send ch i
    chan.close ch
    "prod_done"
  cons = fn ->
    total = 0
    while true
      v = chan.recv ch
      if v == none
        break
      total += v
    total
  res = task.all [prod cons]
  out res[0]
  out res[1]

  # Sending to a closed channel returns false; recv with timeout on open empty channel returns none
  out (chan.send ch 99)
  ch2 = chan.new()
  t0 = time.now()
  got = chan.recv ch2 35
  dt = time.now() - t0
  out (got == none)
  out (dt >= 20)

  # 2. Atoms: 4 concurrent threads x 100 atomic swaps = exact 400 with zero lost updates
  counter = atom.new 0
  out (type counter == atom)
  a_match = match counter
    atom -> "is_atom"
    _ -> "no"
  out a_match

  inc100 = fn ->
    for i in 0..100
      atom.swap counter fn n -> n + 1
    0
  task.all [inc100 inc100 inc100 inc100]
  out (atom.get counter)
  out (atom.set counter 777)
  out (atom.get counter)

  # 3. task.timeout: succeeds before deadline; throws catchable "task.timeout" & cancels worker promptly
  fast = task.timeout 500 fn ->
    time.sleep 10
    "completed"
  out fast

  t1 = time.now()
  slow_err = try
    task.timeout 40 fn ->
      time.sleep 2000
      "unreachable"
  catch e
    str e
  slow_ms = time.now() - t1
  out slow_err
  out (slow_ms < 500)

  # task.timeout also cancels a worker blocked in chan.recv promptly
  ch3 = chan.new()
  t2 = time.now()
  recv_err = try
    task.timeout 40 fn ->
      chan.recv ch3
  catch e
    str e
  recv_ms = time.now() - t2
  out recv_err
  out (recv_ms < 500)
"#;

    let expected = vec![
        "true",
        "is_chan",
        "prod_done",
        "210",
        "false",
        "true",
        "true",
        "true",
        "is_atom",
        "400",
        "777",
        "777",
        "completed",
        "task.timeout",
        "true",
        "task.timeout",
        "true",
    ];

    let m1 = compile(src).expect("compile issue8");
    verify_module(&m1).expect("verify issue8");
    let dsl = decompile(&m1).expect("decompile issue8");
    let m2 = compile(&dsl).expect("recompile issue8");
    verify_module(&m2).expect("verify recompiled issue8");
    assert_eq!(m1.tokens, m2.tokens, "issue8 decompiler roundtrip mismatch");

    let mut vm = Vm::new(m1.clone()).expect("vm init issue8");
    vm.run_main().expect("vm run issue8");
    assert_eq!(vm.stdout, expected, "VM issue8 mismatch");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue8_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m1, &out_bin, None).expect("AOT build issue8");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue8");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue8 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue8 mismatch");
}

#[test]
fn issue9_raw_tcp_sockets_vm_and_aot() {
    let src = r#"
fn main
  # 1. Loopback echo server + client with defer cleanup & binary read/write
  srv = net.tcp_listen "127.0.0.1" 0
  defer net.close srv
  port = srv.port
  out (port > 0)

  server = fn ->
    conn = net.tcp_accept srv 3000
    defer net.close conn
    data = net.read conn 1024 3000
    n = net.write conn (concat (bytes.from_str "echo:") data)
    # Wait for client close -> EOF yields empty bytes
    eof_buf = net.read conn 64 3000
    "${n}:${len eof_buf}"

  client = fn ->
    c = net.tcp_connect "127.0.0.1" port 3000
    defer net.close c
    w = net.write c "hello_tcp"
    reply = net.read c 1024 3000
    "${w}:${bytes.to_str reply}"

  res = task.all [server client]
  out res[0]
  out res[1]

  # 2. Accept timeout raises catchable fault
  srv2 = net.tcp_listen "127.0.0.1" 0
  defer net.close srv2
  acc_err = try
    net.tcp_accept srv2 35
    "unexpected"
  catch e
    if "timed out" in (str e)
      "accept_timeout"
    else
      str e
  out acc_err

  # 3. Read timeout raises catchable fault on idle connected socket
  srv3 = net.tcp_listen "127.0.0.1" 0
  defer net.close srv3
  p3 = srv3.port
  hold_peer = fn ->
    peer = net.tcp_accept srv3 2000
    defer net.close peer
    time.sleep 150
    "held"
  read_timeout_client = fn ->
    c3 = net.tcp_connect "127.0.0.1" p3 2000
    defer net.close c3
    try
      net.read c3 64 35
      "unexpected"
    catch e
      if "timed out" in (str e)
        "read_timeout"
      else
        str e
  r3 = task.all [hold_peer read_timeout_client]
  out r3[1]

  # 4. Cooperative cancellation via task.race interrupts blocked net.tcp_accept promptly
  t0 = time.now()
  slow_acc = fn ->
    c = net.tcp_accept srv2 5000
    net.close c
    "slow_accept"
  fast_win = fn ->
    time.sleep 30
    "fast_cancel"
  winner = task.race [slow_acc fast_win]
  dt = time.now() - t0
  out winner
  out (dt < 800)
"#;

    let expected = vec![
        "true",
        "14:0",
        "9:echo:hello_tcp",
        "accept_timeout",
        "read_timeout",
        "fast_cancel",
        "true",
    ];

    let m1 = compile(src).expect("compile issue9");
    verify_module(&m1).expect("verify issue9");
    let dsl = decompile(&m1).expect("decompile issue9");
    let m2 = compile(&dsl).expect("recompile issue9");
    verify_module(&m2).expect("verify recompiled issue9");
    assert_eq!(m1.tokens, m2.tokens, "issue9 decompiler roundtrip mismatch");

    let mut vm = Vm::new(m1.clone()).expect("vm init issue9");
    vm.run_main().expect("vm run issue9");
    assert_eq!(vm.stdout, expected, "VM issue9 mismatch");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue9_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m1, &out_bin, None).expect("AOT build issue9");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue9");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue9 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue9 mismatch");
}

#[test]
fn issue10_thompson_nfa_regex_vm_and_aot() {
    let src = r#"
fn main
  # 1. Compiled regex type T:14, type check, match dispatch
  rx = re.compile "([a-z]+)-(\\d{2,4})"
  out (type rx == regex)
  tag = match rx
    regex -> "is_regex"
    _ -> "other"
  out tag

  # 2. re.match with anchors, character classes, alternation, quantifiers
  out (re.match rx "order abc-1234 done")
  out (re.match "^[A-Z][^0-9]+\\s+\\w+$" "Hello world_9")
  out (re.match "^cat|dog$" "my dog")
  out (re.match "^cat|dog$" "bird")
  out (re.match "a.?b" "axb")
  out (re.match "a{3,5}z" "aaaz")
  out (re.match "a{3,5}z" "aaz")

  # 3. re.find returning {text, start, end, groups} or none
  m = re.find rx "pre item-420 post"
  out "${m.text}@${m.start}..${m.end}|${m.groups[0]}:${m.groups[1]}"
  out (re.find rx "no match here")

  # 4. re.find_all returning all non-overlapping matches
  all_m = re.find_all "\\d+" "a12 b345 c6"
  out (all_m | map it.text | join ",")

  # 5. re.replace with capture group backreferences ($1, $2)
  out (re.replace "(\\w+)=(\\d+)" "x=10 y=25" "$1:[$2]")

  # 6. Invalid regex syntax raises catchable fault
  bad = try
    re.compile "[unclosed"
    "ok"
  catch e
    "bad_regex"
  out bad

  # 7. Pathological ReDoS pattern (a+)+b must complete in linear time O(N * M)
  evil_text = "a" | repeat 200
  t0 = time.now()
  matched = re.match "(a+)+b" evil_text
  dt = time.now() - t0
  out matched
  out (dt < 200)
"#;

    let expected = vec![
        "true",
        "is_regex",
        "true",
        "true",
        "true",
        "false",
        "true",
        "true",
        "false",
        "item-420@4..12|item:420",
        "none",
        "12,345,6",
        "x:[10] y:[25]",
        "bad_regex",
        "false",
        "true",
    ];

    let m1 = compile(src).expect("compile issue10");
    verify_module(&m1).expect("verify issue10");
    let dsl = decompile(&m1).expect("decompile issue10");
    let m2 = compile(&dsl).expect("recompile issue10");
    verify_module(&m2).expect("verify recompiled issue10");
    assert_eq!(m1.tokens, m2.tokens, "issue10 decompiler roundtrip mismatch");

    let mut vm = Vm::new(m1.clone()).expect("vm init issue10");
    vm.run_main().expect("vm run issue10");
    assert_eq!(vm.stdout, expected, "VM issue10 mismatch");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue10_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m1, &out_bin, None).expect("AOT build issue10");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue10");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue10 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue10 mismatch");
}

#[test]
fn issue11_ext_table_overflow_vm_and_aot() {
    use std::fmt::Write as _;

    assert_eq!(VOCAB_SIZE, 4120);

    // Build a valid .plang program exceeding all 4 direct table limits:
    //   - >240 user types  (245 types -> T:16..=T:260)
    //   - >512 keys        (520 keys  -> K:0..=K:519)
    //   - >1,024 strings   (1,035 strs -> S:0..=S:1034)
    //   - >1,024 user fns  (1,035 fns  -> #128..=#1162)
    let mut src = String::with_capacity(64 * 1024);

    for i in 0..245 {
        let _ = writeln!(src, "type Ty{i} {{k{i}: int}}");
    }
    // Emit 1,034 helper functions; functions 0..520 also touch keys k0..k519 via record literals,
    // and every function touches a distinct string literal s0..s1033.
    for i in 0..1034 {
        let _ = writeln!(src, "fn f{i}");
        if i < 520 {
            let _ = writeln!(src, "  r = {{k{i}: {i}}}");
            let _ = writeln!(src, "  \"s{i}_${{r.k{i}}}\"");
        } else {
            let _ = writeln!(src, "  \"s{i}\"");
        }
    }
    src.push_str(
        "fn main\n\
         \x20\x20out f0()\n\
         \x20\x20out f518()\n\
         \x20\x20out f1033()\n\
         \x20\x20v = {k244: 99}\n\
         \x20\x20tag = match v\n\
         \x20\x20\x20\x20Ty244 -> \"matched_overflow_type\"\n\
         \x20\x20\x20\x20_ -> \"miss\"\n\
         \x20\x20out tag\n",
    );

    let m1 = compile(&src).expect("compile overflow module");
    assert!(m1.tables.types.len() >= 245, "types={}", m1.tables.types.len());
    assert!(m1.tables.keys.len() >= 520, "keys={}", m1.tables.keys.len());
    assert!(m1.tables.strs.len() >= 1034, "strs={}", m1.tables.strs.len());
    assert!(m1.tables.fns.len() >= 1035, "fns={}", m1.tables.fns.len());

    // Verify <EXT> tokens were emitted and every token maps into the fixed 4,120 vocab.
    let ext_count = m1
        .tokens
        .iter()
        .filter(|t| matches!(t, Token::Ext(0)))
        .count();
    assert!(ext_count >= 30, "expected <EXT> tokens across all 4 tables, got {ext_count}");
    for &tok in &m1.tokens {
        let vid = VocabId::from_token(tok).expect("all emitted tokens must fit in 4120 vocab");
        assert!((vid.0 as usize) < VOCAB_SIZE);
    }

    // Verify 520-byte PrefixDecoder accepts the entire overflow module.
    verify_module(&m1).expect("PrefixDecoder must accept valid <EXT> overflow module");

    // Negative check: PrefixDecoder must REJECT an out-of-bounds <EXT> string ID.
    let mut bad_dec = PrefixDecoder::new_module(TableBounds::from_tables(&m1.tables));
    // Feed <DEF> #128 <ARITY:0> <SAY> <EXT> 1 50 0  (S:50000 is out of bounds)
    bad_dec.feed(Token::Op(Opcode::Def)).unwrap();
    bad_dec.feed(Token::Fn(128)).unwrap();
    bad_dec.feed(Token::Arity(0)).unwrap();
    bad_dec.feed(Token::Op(Opcode::Say)).unwrap();
    bad_dec.feed(Token::Ext(0)).unwrap();
    bad_dec.feed(Token::SmallInt(1)).unwrap(); // EXT_CLASS_STR
    assert!(
        bad_dec.feed(Token::SmallInt(50)).is_err(),
        "PrefixDecoder must reject out-of-bounds <EXT> hi chunk"
    );

    // Binary .plbc round-trip
    let bytes = m1.to_bytes();
    let decoded = CompiledModule::from_bytes(&bytes).expect("decode overflow .plbc");
    assert_eq!(decoded.tokens, m1.tokens);
    assert_eq!(decoded.tables, m1.tables);

    // Lossless decompiler round-trip
    let dsl = decompile(&decoded).expect("decompile overflow module");
    let m2 = compile(&dsl).expect("recompile overflow module");
    verify_module(&m2).expect("verify recompiled overflow module");
    assert_eq!(m1.tokens, m2.tokens, "overflow decompiler roundtrip mismatch");

    let expected = vec![
        "s0_0",
        "s518_518",
        "s1033",
        "matched_overflow_type",
    ];

    // VM execution
    let mut vm = Vm::new(m1.clone()).expect("vm init issue11");
    vm.run_main().expect("vm run issue11");
    assert_eq!(vm.stdout, expected, "VM issue11 mismatch");

    // AOT native execution
    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue11_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m1, &out_bin, None).expect("AOT build issue11");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue11");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue11 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue11 mismatch");
}

#[test]
fn issue12_extern_cargo_ffi_bridge_vm_and_aot() {
    let manifest_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let example_path = manifest_dir.join("examples/extern-crate/main.plang");

    let m1 = prefix_compiler::compile_file(&example_path).expect("compile extern example");
    verify_module(&m1).expect("verify extern example (0 new opcodes)");
    assert_eq!(m1.externs.crates.len(), 1);
    assert_eq!(m1.externs.fns.len(), 5);

    // .plbc round-trip preserves EXTN section
    let plbc = m1.to_bytes();
    let decoded = CompiledModule::from_bytes(&plbc).expect("decode extern .plbc");
    assert_eq!(decoded.tokens, m1.tokens);
    assert_eq!(decoded.externs, m1.externs);

    // Decompiler round-trip preserves extern crate + extern fn + tokens
    let dsl = decompile(&decoded).expect("decompile extern example");
    let m2 = compile(&dsl).expect("recompile decompiled extern example");
    verify_module(&m2).expect("verify recompiled extern example");
    assert_eq!(m1.tokens, m2.tokens);
    assert_eq!(m1.externs, m2.externs);

    // VM behavior 1: calling an extern fn without a host callback yields a clean catchable fault
    let catch_src = r#"
extern crate my_native_crate {path: "./my_native_crate"}
extern fn my_native_crate.hypotenuse(a: flt, b: flt) -> flt

msg = try
  my_native_crate.hypotenuse(3.0, 4.0)
catch e
  str e
out ("--cargo" in msg)
"#;
    let (_, catch_out) = compile_and_run(catch_src).expect("vm catch extern fault");
    assert_eq!(catch_out, vec!["true"]);

    // VM behavior 2: host-registered callback via Vm::register_extern succeeds
    let cb_src = r#"
extern crate my_native_crate {path: "./my_native_crate"}
extern fn my_native_crate.hypotenuse(a: flt, b: flt) -> flt
out my_native_crate.hypotenuse(3.0, 4.0)
"#;
    let cb_mod = compile(cb_src).expect("compile cb_src");
    let mut vm_cb = Vm::new(cb_mod).expect("vm init cb");
    vm_cb.register_extern("my_native_crate.hypotenuse", |args| {
        let a = match args.first() {
            Some(Value::Float(f)) => *f,
            Some(Value::Int(i)) => *i as f64,
            _ => return Err("expected flt".to_string()),
        };
        let b = match args.get(1) {
            Some(Value::Float(f)) => *f,
            Some(Value::Int(i)) => *i as f64,
            _ => return Err("expected flt".to_string()),
        };
        Ok(Value::Float(a.hypot(b)))
    });
    vm_cb.run_main().expect("run vm with register_extern");
    assert_eq!(vm_cb.stdout, vec!["5.0"]);

    // Tier 3 AOT `--cargo` build: verify Cargo.toml + src/main.rs + src/aot_runtime.rs generated & native binary runs
    let cargo_dir = std::env::temp_dir().join(format!(
        "prefix_issue12_cargo_{}",
        std::process::id()
    ));
    let out_bin = std::env::temp_dir().join(format!(
        "prefix_aot_issue12_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cargo_dir);
    let _ = std::fs::remove_file(&out_bin);

    let opts = prefix_compiler::AotBuildOptions {
        cargo_mode: true,
        cargo_dir: Some(cargo_dir.clone()),
        enable_tls: false,
        enable_sqlite: false,
        source_dir: example_path.parent().map(std::path::Path::to_path_buf),
    };
    prefix_compiler::build_native_binary_with_options(&m1, &out_bin, None, &opts)
        .expect("AOT --cargo build issue12");

    assert!(cargo_dir.join("Cargo.toml").is_file(), "Cargo.toml must be generated");
    assert!(cargo_dir.join("src/main.rs").is_file(), "src/main.rs must be generated");
    assert!(
        cargo_dir.join("src/aot_runtime.rs").is_file(),
        "src/aot_runtime.rs must be generated"
    );

    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue12");
    let _ = std::fs::remove_dir_all(&cargo_dir);
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue12 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(
        aot_stdout,
        vec![
            "5.0",
            "hello",
            "32",
            "30:75",
            "localhost:8080",
            "malformed key=value segment: `bad-segment`",
        ]
    );
}

#[cfg(not(any(feature = "tls", feature = "sqlite")))]
#[test]
fn issue13_default_zero_dep_clean_errors_vm_and_aot() {
    let src = r#"
fn main
  tls_err = try
    http.fetch "https://127.0.0.1:443/"
    "ok"
  catch e
    if "TLS" in (str e)
      "tls_disabled"
    else
      str e
  out tls_err

  db_err = try
    db.open ":memory:"
    "ok"
  catch e
    if "SQLite" in (str e)
      "sqlite_disabled"
    else
      str e
  out db_err
"#;
    let m = compile(src).expect("compile issue13 zero-dep");
    verify_module(&m).expect("verify issue13 zero-dep");

    let mut vm = Vm::new(m.clone()).expect("vm init");
    vm.run_main().expect("vm run");
    assert_eq!(vm.stdout, vec!["tls_disabled", "sqlite_disabled"]);

    let out_bin =
        std::env::temp_dir().join(format!("prefix_aot_issue13_nodep_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m, &out_bin, None).expect("AOT pure build");
    let output = std::process::Command::new(&out_bin).output().expect("run");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT pure zero-dep failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, vec!["tls_disabled", "sqlite_disabled"]);
}

#[cfg(all(feature = "tls", feature = "sqlite"))]
#[test]
fn issue13_https_tls_and_sqlite_vm_and_aot() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let uid = format!(
        "prefix_issue13_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let work_dir = std::env::temp_dir().join(&uid);
    std::fs::create_dir_all(&work_dir).expect("mkdir work_dir");
    let cert_path = work_dir.join("cert.pem");
    let key_path = work_dir.join("key.pem");
    let db_path = work_dir.join("test.sqlite");

    // 1. Generate a self-signed TLS certificate for 127.0.0.1 using system openssl
    let openssl_out = std::process::Command::new("openssl")
        .args([
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            key_path.to_str().unwrap(),
            "-out",
            cert_path.to_str().unwrap(),
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ])
        .output()
        .expect("run openssl to generate loopback test cert");
    assert!(
        openssl_out.status.success(),
        "openssl req failed: {}",
        String::from_utf8_lossy(&openssl_out.stderr)
    );

    // 2. Spawn loopback HTTPS server serving 6 connections (2 per run x {VM, AOT rustc, AOT cargo})
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind TLS test server");
    let port = listener.local_addr().unwrap().port();
    let cert_srv = cert_path.to_string_lossy().to_string();
    let key_srv = key_path.to_string_lossy().to_string();
    let srv_handle = std::thread::spawn(move || {
        for _ in 0..6 {
            let Ok((tcp, _)) = listener.accept() else {
                break;
            };
            let _ = tcp.set_read_timeout(Some(std::time::Duration::from_secs(3)));
            let _ = tcp.set_write_timeout(Some(std::time::Duration::from_secs(3)));
            match prefix_compiler::tls_native::TlsStream::accept(tcp, &cert_srv, &key_srv) {
                Ok(mut tls) => {
                    let mut buf = [0u8; 2048];
                    let _ = tls.read(&mut buf);
                    let body = r#"{"tls":"verified","ok":true}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = tls.write_all(resp.as_bytes());
                    let _ = tls.flush();
                }
                Err(_) => {
                    // Expected when untrusted client rejects self-signed cert during handshake
                }
            }
        }
    });

    let cert_str = cert_path.to_string_lossy().to_string();
    let db_str = db_path.to_string_lossy().to_string();

    let src = format!(
        r#"
fn main
  # A. Native HTTPS/TLS via http.fetch
  resp = http.fetch "https://127.0.0.1:{port}/hello" {{ca_cert: "{cert_str}" timeout_ms: 5000}}
  out resp.status
  out resp.ok
  out resp.json.tls

  # Untrusted self-signed cert must fail verification when ca_cert is omitted
  untrusted = try
    http.fetch "https://127.0.0.1:{port}/hello" {{timeout_ms: 5000}}
    "unexpected_ok"
  catch e
    "cert_rejected"
  out untrusted

  # B. Embedded SQLite: in-memory CRUD + parameterized positional & named queries + BLOB/NULL + transactions
  conn = db.open ":memory:"
  defer db.close conn
  out (type conn == db)
  tag = match conn
    db -> "is_db"
    _ -> "other"
  out tag

  db.exec conn "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, score REAL, raw BLOB, note TEXT)"
  n1 = db.exec conn "INSERT INTO items (name, score, raw, note) VALUES (?, ?, ?, ?)" ["alpha" 9.5 (bytes.hex_dec "deadbeef") none]
  n2 = db.exec conn "INSERT INTO items (name, score, raw, note) VALUES (:name, :score, :raw, :note)" {{name: "beta" score: 4.25 raw: (bytes.from_str "ok") note: "memo"}}
  out "${{n1}}:${{n2}}"

  rows = db.query conn "SELECT id, name, score, raw, note FROM items WHERE score > ? ORDER BY id" [4.0]
  out (len rows)
  out "${{rows[0].name}}:${{rows[0].score}}:${{bytes.hex_enc rows[0].raw}}:${{rows[0].note}}"
  out "${{rows[1].name}}:${{rows[1].score}}:${{bytes.to_str rows[1].raw}}:${{rows[1].note}}"

  # Update & Delete returning affected row counts
  upd = db.exec conn "UPDATE items SET score = ? WHERE name = ?" [10.0 "alpha"]
  del_n = db.exec conn "DELETE FROM items WHERE name = ?" ["beta"]
  out "${{upd}}:${{del_n}}"

  # Transactions: ROLLBACK reverts, COMMIT persists
  db.exec conn "BEGIN"
  db.exec conn "INSERT INTO items (name, score) VALUES (?, ?)" ["temp_row" 1.0]
  db.exec conn "ROLLBACK"
  after_rb = db.query conn "SELECT COUNT(*) AS cnt FROM items"
  out after_rb[0].cnt

  db.exec conn "BEGIN"
  db.exec conn "INSERT INTO items (name, score) VALUES (?, ?)" ["committed_row" 7.0]
  db.exec conn "COMMIT"
  after_cm = db.query conn "SELECT name FROM items ORDER BY id"
  out (after_cm | map it.name | join ",")

  # File-backed SQLite persistence check
  fdb = db.open "{db_str}"
  db.exec fdb "CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)"
  db.exec fdb "INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)" ["greeting" "hello_sqlite"]
  db.close fdb

  fdb2 = db.open "{db_str}"
  defer db.close fdb2
  kv_rows = db.query fdb2 "SELECT v FROM kv WHERE k = :k" {{k: "greeting"}}
  out kv_rows[0].v
"#
    );

    let expected = vec![
        "200",
        "true",
        "verified",
        "cert_rejected",
        "true",
        "is_db",
        "1:1",
        "2",
        "alpha:9.5:deadbeef:none",
        "beta:4.25:ok:memo",
        "1:1",
        "1",
        "alpha,committed_row",
        "hello_sqlite",
    ];

    let m = compile(&src).expect("compile issue13");
    verify_module(&m).expect("verify issue13");

    // 1. VM run
    let mut vm = Vm::new(m.clone()).expect("vm init issue13");
    vm.run_main().expect("vm run issue13");
    assert_eq!(vm.stdout, expected, "VM issue13 mismatch");

    // 2. AOT single-file rustc run (--tls --sqlite)
    let out_bin_rustc = work_dir.join("issue13_rustc");
    let opts_rustc = prefix_compiler::AotBuildOptions {
        cargo_mode: false,
        cargo_dir: None,
        enable_tls: true,
        enable_sqlite: true,
        source_dir: None,
    };
    prefix_compiler::build_native_binary_with_options(&m, &out_bin_rustc, None, &opts_rustc)
        .expect("AOT rustc --tls --sqlite build");
    let out_r = std::process::Command::new(&out_bin_rustc)
        .output()
        .expect("run AOT rustc issue13");
    assert!(
        out_r.status.success(),
        "AOT rustc issue13 failed: {}",
        String::from_utf8_lossy(&out_r.stderr)
    );
    let r_stdout: Vec<String> = String::from_utf8_lossy(&out_r.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(r_stdout, expected, "AOT rustc issue13 mismatch");

    // 3. AOT Cargo run (--cargo --tls --sqlite)
    let out_bin_cargo = work_dir.join("issue13_cargo");
    let opts_cargo = prefix_compiler::AotBuildOptions {
        cargo_mode: true,
        cargo_dir: None,
        enable_tls: true,
        enable_sqlite: true,
        source_dir: None,
    };
    prefix_compiler::build_native_binary_with_options(&m, &out_bin_cargo, None, &opts_cargo)
        .expect("AOT cargo --tls --sqlite build");
    let out_c = std::process::Command::new(&out_bin_cargo)
        .output()
        .expect("run AOT cargo issue13");
    assert!(
        out_c.status.success(),
        "AOT cargo issue13 failed: {}",
        String::from_utf8_lossy(&out_c.stderr)
    );
    let c_stdout: Vec<String> = String::from_utf8_lossy(&out_c.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(c_stdout, expected, "AOT cargo issue13 mismatch");

    let _ = srv_handle.join();
    let _ = std::fs::remove_dir_all(&work_dir);
}

fn send_raw_http_req(port: u16, method: &str, path: &str, content_type: Option<&str>, body: &[u8]) -> (u16, String) {
    use std::io::{Read, Write};
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).expect("connect http test server");
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(ct) = content_type {
        req.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    stream.write_all(body).unwrap();
    let mut resp = Vec::new();
    let _ = stream.read_to_end(&mut resp);
    let text = String::from_utf8_lossy(&resp).to_string();
    let status = text
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    let resp_body = text
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_string())
        .unwrap_or_default();
    (status, resp_body)
}

#[test]
fn issue26_http_non_json_utf8_bodies_vm_and_aot() {
    let srv_src = r#"
post "/raw" req
  has_json = req.json != none
  http.send 200 {body: req.body byte_len: len req.bytes has_json}

post "/typed" {name: str count: int} req
  http.send 200 {name: req.json.name count: req.json.count}
"#;

    let run_suite = |port: u16, label: &str| {
        // 1. text/plain -> 200, req.json == none, body/bytes intact
        let (st, b) = send_raw_http_req(port, "POST", "/raw", Some("text/plain; charset=utf-8"), b"hello plain text");
        assert_eq!(st, 200, "{label} text/plain status: {b}");
        assert!(b.contains("\"body\":\"hello plain text\"") && b.contains("\"has_json\":false") && b.contains("\"byte_len\":16"), "{label} text/plain body: {b}");

        // 2. image/svg+xml -> 200, req.json == none
        let (st, b) = send_raw_http_req(port, "POST", "/raw", Some("image/svg+xml"), b"<svg/>");
        assert_eq!(st, 200, "{label} svg status: {b}");
        assert!(b.contains("\"body\":\"<svg/>\"") && b.contains("\"has_json\":false"), "{label} svg body: {b}");

        // 3. application/x-www-form-urlencoded -> 200, req.json == none
        let (st, b) = send_raw_http_req(port, "POST", "/raw", Some("application/x-www-form-urlencoded"), b"a=1&b=2");
        assert_eq!(st, 200, "{label} form status: {b}");
        assert!(b.contains("\"body\":\"a=1&b=2\"") && b.contains("\"has_json\":false"), "{label} form body: {b}");

        // 4. UTF-8 multipart/form-data -> 200, req.json == none
        let mp = b"--B\r\nContent-Disposition: form-data; name=\"k\"\r\n\r\nval\r\n--B--\r\n";
        let (st, b) = send_raw_http_req(port, "POST", "/raw", Some("multipart/form-data; boundary=B"), mp);
        assert_eq!(st, 200, "{label} multipart status: {b}");
        assert!(b.contains("\"has_json\":false") && b.contains(&format!("\"byte_len\":{}", mp.len())), "{label} multipart body: {b}");

        // 5. application/json with invalid JSON -> 400
        let (st, b) = send_raw_http_req(port, "POST", "/raw", Some("application/json"), b"{bad");
        assert_eq!(st, 400, "{label} invalid json status: {b}");

        // 6. +json suffix with valid JSON -> 200, req.json parsed
        let (st, b) = send_raw_http_req(port, "POST", "/raw", Some("application/vnd.api+json; charset=utf-8"), b"{\"ok\":true}");
        assert_eq!(st, 200, "{label} +json status: {b}");
        assert!(b.contains("\"has_json\":true"), "{label} +json body: {b}");

        // 7. Route with explicit {name: str count: int} schema validates JSON even without application/json header
        let (st, b) = send_raw_http_req(port, "POST", "/typed", Some("text/plain"), b"{\"name\":\"ok\",\"count\":7}");
        assert_eq!(st, 200, "{label} typed valid status: {b}");
        assert!(b.contains("\"name\":\"ok\"") && b.contains("\"count\":7"), "{label} typed valid body: {b}");

        // 8. Route with schema rejects missing field with 422
        let (st, b) = send_raw_http_req(port, "POST", "/typed", Some("application/json"), b"{\"name\":\"ok\"}");
        assert_eq!(st, 422, "{label} typed missing field status: {b}");

        // 9. Route with schema rejects invalid JSON with 400
        let (st, b) = send_raw_http_req(port, "POST", "/typed", Some("text/plain"), b"not-json");
        assert_eq!(st, 400, "{label} typed invalid json status: {b}");
    };

    // Tier 2 VM live HTTP test
    let vm_mod = compile(srv_src).expect("compile issue26 vm");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind vm listener");
    let vm_port = listener.local_addr().unwrap().port();
    let vm_thread = std::thread::spawn(move || {
        let mut vm = Vm::new(vm_mod).expect("vm init issue26");
        vm.run_main().expect("register routes");
        vm.max_http_requests = Some(9);
        vm.serve_http_on_listener(listener).expect("vm serve issue26");
    });
    run_suite(vm_port, "VM");
    vm_thread.join().expect("join vm http thread");

    // Tier 3 AOT live HTTP test
    let aot_port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let aot_src = format!("{srv_src}\nhttp.listen \"127.0.0.1\" {aot_port}\n");
    let aot_mod = compile(&aot_src).expect("compile issue26 aot");
    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue26_{}", std::process::id()));
    prefix_compiler::build_native_binary(&aot_mod, &out_bin, None).expect("AOT build issue26");
    let mut child = std::process::Command::new(&out_bin)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn AOT issue26");

    let mut ready = false;
    for _ in 0..50 {
        if std::net::TcpStream::connect(("127.0.0.1", aot_port)).is_ok() {
            ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(ready, "AOT HTTP server failed to bind on port {aot_port}");
    run_suite(aot_port, "AOT");
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_file(&out_bin);
}

#[test]
fn issue27_lexer_literals_discard_and_record_calls_vm_and_aot() {
    assert_eq!(VOCAB_SIZE, 4120);
    assert_eq!(VocabMask::BYTE_SIZE, 520);

    // 1. Hex/binary/separator literals lower identically to decimal literals
    let lit_hex = "out (0xFF + 0b1010_0101 + 1_000_000 + 0x0101_0000)\n";
    let lit_dec = "out (255 + 165 + 1000000 + 16842752)\n";
    let m_hex = compile(lit_hex).expect("compile hex/bin/sep");
    let m_dec = compile(lit_dec).expect("compile dec");
    assert_eq!(m_hex.tokens, m_dec.tokens, "hex/bin/sep must lower to identical IR tokens");

    // Invalid hex/binary literals must produce lex errors
    assert!(compile("x = 0b102\n").is_err(), "0b102 must fail lexing");
    assert!(compile("x = 0x1G\n").is_err(), "0x1G must fail lexing");
    assert!(compile("x = 0x\n").is_err(), "0x must fail lexing");
    assert!(compile("x = 0b_\n").is_err(), "0b_ must fail lexing");

    // 2. Full feature test: hex/bin/sep, for _ in ..., _ = expr, discard closure param, record space-calls & shorthand
    let src = r#"
fn main
  out (0xFF == 255)
  out (0b1010_0101 == 165)
  out (1_000_000 == 1000000)
  out (0x0101_0000 == 16_842_752)
  out (1_234.5_0 == 1234.5)
  out (-0x10 == -16)

  ticks = 0
  for _ in 0..10
    ticks += 1
  out ticks

  _ = ticks + 1
  cnt = [10 20 30] | fold 0 fn acc _ -> acc + 1
  out cnt

  id = 7
  name = "comp"
  rec1 = {id name plane: bytes.new 0 tag: bytes.from_str "ok"}
  out "${rec1.id}:${rec1.name}:${len rec1.plane}:${bytes.to_str rec1.tag}"
"#;

    // Linter must report zero errors and zero L007/L005 warnings on `for _ in 0..10`
    let diags = prefix_compiler::lint_source(src, None, prefix_compiler::LintOptions::default())
        .expect("lint issue27");
    assert!(
        diags.is_empty(),
        "expected zero diagnostics for issue27, got: {diags:?}"
    );

    // Formatter preserves `for _ in 0..10` cleanly and is idempotent
    let fmt1 = prefix_compiler::format_source(src).expect("fmt issue27");
    assert!(fmt1.contains("for _ in 0..10"), "fmt must preserve `for _ in 0..10`:\n{fmt1}");
    let fmt2 = prefix_compiler::format_source(&fmt1).expect("fmt issue27 idempotent");
    assert_eq!(fmt1, fmt2, "fmt must be idempotent");

    let expected = vec![
        "true",
        "true",
        "true",
        "true",
        "true",
        "true",
        "10",
        "3",
        "7:comp:0:ok",
    ];

    let m = compile(src).expect("compile issue27");
    verify_module(&m).expect("verify issue27");

    let mut vm = Vm::new(m.clone()).expect("vm init issue27");
    vm.run_main().expect("vm run issue27");
    assert_eq!(vm.stdout, expected, "VM issue27 mismatch");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue27_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m, &out_bin, None).expect("AOT build issue27");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue27");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue27 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue27 mismatch");
}

#[test]
fn issue28_bulk_bytes_endian_list_fill_ushr_vm_and_aot() {
    assert_eq!(VOCAB_SIZE, 4120);
    assert_eq!(VocabMask::BYTE_SIZE, 520);
    prefix_compiler::verify_doc_completeness().expect("all issue28 intrinsics documented");
    for name in [
        "bytes.extend",
        "bytes.index_from",
        "bytes.fill",
        "bytes.copy_into",
        "bytes.u16_be",
        "bytes.u32_be",
        "bytes.u16_le",
        "bytes.u32_le",
        "bytes.push_u16_be",
        "bytes.push_u32_be",
        "bytes.push_u16_le",
        "bytes.push_u32_le",
        "list.fill",
        "ushr",
    ] {
        assert!(
            prefix_compiler::lookup_intrinsic_doc(name).is_some(),
            "missing doc for `{name}`"
        );
    }

    let src = r##"
fn main
  # 1. bytes.extend with bytes, str, list<int>, and self-aliasing
  dst = bytes.new 0
  bytes.extend dst (bytes.from_str "ab")
  bytes.extend dst "cd"
  bytes.extend dst [0x65 0x66]
  bytes.extend dst dst
  out (bytes.to_str dst)

  # 2. bytes.index_from (zero-copy scan over repeated delimiters + byte int)
  hay = bytes.from_str "one--two--three--four"
  delim = bytes.from_str "--"
  p0 = bytes.index_from hay delim 0
  p1 = bytes.index_from hay delim (p0 + 2)
  p2 = bytes.index_from hay delim (p1 + 2)
  p3 = bytes.index_from hay delim (p2 + 2)
  pb = bytes.index_from hay 0x2D 5
  out "$p0,$p1,$p2,$p3,$pb"

  # 3. bytes.fill + bytes.copy_into (separate + overlapping same-buffer)
  buf = bytes.new 8
  bytes.fill buf 0x41
  src_b = bytes.from_str "01234567"
  bytes.copy_into buf 2 src_b 4 4
  out (bytes.to_str buf)
  bytes.copy_into buf 0 buf 2 4
  out (bytes.to_str buf)

  # 4. Endian push/read round-trip (BE and LE, u16 and u32)
  hdr = bytes.new 0
  bytes.push_u16_be hdr 0xFFD8
  bytes.push_u32_be hdr 0x0102_0304
  bytes.push_u16_le hdr 0x1234
  bytes.push_u32_le hdr 0xDEAD_BEEF
  out "${bytes.u16_be hdr 0}:${bytes.u32_be hdr 2}:${bytes.u16_le hdr 6}:${bytes.u32_le hdr 8}:${len hdr}"
  out (bytes.hex_enc hdr)

  # 5. list.fill creates mutable n-element list
  zs = list.fill 5 (-1)
  zs[2] = 42
  out zs

  # 6. ushr logical unsigned right shift (zero-fills sign bit unlike arithmetic shr)
  neg_msb = 0x8000_0000_0000_0000
  out (ushr neg_msb 63)
  out (ushr (-1) 56)
  out (neg_msb shr 63)

  # 7. Bounds errors raise catchable faults
  oob = try
    bytes.u32_be hdr 10
    "ok"
  catch e
    "oob"
  out oob

  # 8. Performance sanity check: 64 KB extend + zero-copy index_from scan
  chunk = bytes.new 1024
  bytes.fill chunk 0x78
  big = bytes.new 0
  for _ in 0..64
    bytes.extend big chunk
    bytes.extend big "@@"
  pos = 0
  hits = 0
  while true
    f = bytes.index_from big "@@" pos
    if f == none
      break
    hits += 1
    pos = f + 2
  out "${len big}:$hits"
"##;

    let expected = vec![
        "abcdefabcdef",
        "3,8,15,none,8",
        "AA4567AA",
        "456767AA",
        "65496:16909060:4660:3735928559:12",
        "ffd8010203043412efbeadde",
        "[-1, -1, 42, -1, -1]",
        "1",
        "255",
        "-1",
        "oob",
        "65664:64",
    ];

    let m = compile(src).expect("compile issue28");
    verify_module(&m).expect("verify issue28");

    let mut vm = Vm::new(m.clone()).expect("vm init issue28");
    vm.run_main().expect("vm run issue28");
    assert_eq!(vm.stdout, expected, "VM issue28 mismatch");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue28_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m, &out_bin, None).expect("AOT build issue28");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue28");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue28 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue28 mismatch");
}

#[test]
fn issue29_module_consts_once_init_and_tooling_vm_and_aot() {
    assert_eq!(VOCAB_SIZE, 4120);
    assert_eq!(VocabMask::BYTE_SIZE, 520);

    let dir = std::env::temp_dir().join(format!("prefix_issue29_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Multi-file project with `pub const`, private `const`, once-init counter, and `test "..."`
    let dep_src = r#"pub const MAGIC = 0xFFD8
pub const HEADER = bytes.hex_dec "ffd8ffe0"
const INIT_COUNTER = atom.new 0
const ZIGZAG = build_zigzag()

fn build_zigzag
  atom.swap INIT_COUNTER fn n -> n + 1
  bytes.hex_dec "000108100902"

pub fn zigzag_at i
  ZIGZAG[i]

pub fn init_count
  atom.get INIT_COUNTER
"#;

    let main_src = r#"use dep

const LOCAL_OFFSET = dep.MAGIC + 2

fn compute
  a = dep.zigzag_at 2
  b = dep.zigzag_at 3
  c = dep.zigzag_at 4
  d = dep.zigzag_at 5
  a + b + c + d

fn main
  # Call multiple times + across parallel task.all to prove once-only init
  r1 = compute()
  r2 = compute()
  par = task.all [fn -> dep.zigzag_at 1, fn -> dep.HEADER[0]]
  out "$r1:$r2:${dep.init_count()}:${LOCAL_OFFSET}:${len dep.HEADER}:${par[0]}:${par[1]}"

test "module consts work in test runner"
  assert_eq dep.MAGIC 0xFFD8
  assert_eq LOCAL_OFFSET (0xFFD8 + 2)
  assert_eq (dep.zigzag_at 2) 8
  assert_eq (dep.init_count()) 1
"#;

    let dep_path = dir.join("dep.plang");
    let main_path = dir.join("main.plang");
    std::fs::write(&dep_path, dep_src).unwrap();
    std::fs::write(&main_path, main_src).unwrap();

    // 1. Multi-file compile, grammar-verify, VM & AOT parity
    let m = prefix_compiler::compile_file(&main_path).expect("compile_file issue29");
    verify_module(&m).expect("verify issue29");

    let expected = vec!["35:35:1:65498:4:1:255"];

    let mut vm = Vm::new(m.clone()).expect("vm init issue29");
    vm.run_main().expect("vm run issue29");
    assert_eq!(vm.stdout, expected, "VM issue29 mismatch");

    let out_bin = dir.join("issue29_aot");
    prefix_compiler::build_native_binary(&m, &out_bin, None).expect("AOT build issue29");
    let output = std::process::Command::new(&out_bin)
        .output()
        .expect("run AOT issue29");
    assert!(
        output.status.success(),
        "AOT issue29 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue29 mismatch");

    // 2. Built-in test runner supports module constants in both VM and AOT
    let rep_vm = prefix_compiler::run_tests(
        &main_path,
        &prefix_compiler::TestOptions {
            filter: None,
            timeout_ms: Some(5000),
            aot: false,
        },
    )
    .expect("run_tests VM issue29");
    assert_eq!(rep_vm.passed, 1, "VM test runner issue29: {rep_vm:?}");
    assert_eq!(rep_vm.failed, 0);

    let rep_aot = prefix_compiler::run_tests(
        &main_path,
        &prefix_compiler::TestOptions {
            filter: None,
            timeout_ms: Some(15000),
            aot: true,
        },
    )
    .expect("run_tests AOT issue29");
    assert_eq!(rep_aot.passed, 1, "AOT test runner issue29: {rep_aot:?}");
    assert_eq!(rep_aot.failed, 0);

    // 3. Tooling: outline, fmt, check (linter), decompiler round-trip
    let outline_pub = prefix_compiler::outline_path(&dep_path, false).expect("outline pub");
    let outline_text = prefix_compiler::format_outline_text(&outline_pub);
    assert!(outline_text.contains("pub const MAGIC"), "outline text missing pub const:\n{outline_text}");
    assert!(!outline_text.contains("const ZIGZAG"), "outline pub should hide private const:\n{outline_text}");
    let outline_all = prefix_compiler::outline_path(&dep_path, true).expect("outline all");
    let outline_json = prefix_compiler::format_outline_json(&outline_all);
    assert!(outline_json.contains("\"consts\"") && outline_json.contains("\"ZIGZAG\""), "outline json:\n{outline_json}");

    let fmt1 = prefix_compiler::format_source(dep_src).expect("fmt dep");
    assert!(fmt1.contains("pub const MAGIC = ") && fmt1.contains("const ZIGZAG = build_zigzag()"));
    assert_eq!(fmt1, prefix_compiler::format_source(&fmt1).expect("fmt dep idempotent"));

    let diags = prefix_compiler::lint_file(&main_path, prefix_compiler::LintOptions::default())
        .expect("lint main.plang");
    assert!(diags.is_empty(), "expected zero lint diagnostics on main.plang, got: {diags:?}");

    let single_const = "pub const K = 42\nconst LUT = bytes.hex_dec \"0102\"\n\nfn main\n  out (K + LUT[1])\n";
    let m1 = compile(single_const).expect("compile single_const");
    let dec = decompile(&m1).expect("decompile single_const");
    assert!(dec.contains("pub const K = 42") && dec.contains("const LUT = "), "decompiled:\n{dec}");
    let m2 = compile(&dec).expect("recompile single_const");
    assert_eq!(m1.tokens, m2.tokens, "const decompiler roundtrip mismatch");

    // 4. Negative checks: private const access, reassignment, and circular init
    let bad_priv = dir.join("bad_priv.plang");
    std::fs::write(&bad_priv, "use dep\nout dep.ZIGZAG\n").unwrap();
    assert!(
        prefix_compiler::compile_file(&bad_priv).is_err(),
        "accessing private const across module boundary must fail"
    );

    assert!(
        compile("const X = 10\nfn main\n  X = 20\n").is_err(),
        "reassigning immutable const must fail"
    );
    assert!(
        compile("const X = 10\nfn main\n  X += 1\n").is_err(),
        "compound-assigning immutable const must fail"
    );

    let cyc_mod = compile("const A = B\nconst B = A\nfn main\n  out A\n").expect("compile cyclic");
    let mut cyc_vm = Vm::new(cyc_mod).expect("vm init cyclic");
    let cyc_err = cyc_vm.run_main().expect_err("circular const must error at runtime");
    assert!(
        cyc_err.to_string().contains("circular constant"),
        "expected circular constant error, got: {cyc_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn issue30_locals_scoping_and_ext_overflow_vm_and_aot() {
    assert_eq!(VOCAB_SIZE, 4120);
    assert_eq!(VocabMask::BYTE_SIZE, 520);

    // Part A: >32 sequential non-overlapping locals reuse slots via dead-local scoping
    // with ZERO <EXT> local overflow tokens emitted.
    let mut seq_src = String::from("fn main\n  acc = 0\n");
    for i in 0..45 {
        seq_src.push_str(&format!("  a{i} = {i} + 1\n"));
        seq_src.push_str(&format!("  b{i} = a{i} * 2\n"));
        seq_src.push_str(&format!("  acc += b{i}\n"));
    }
    seq_src.push_str("  out acc\n");
    let seq_mod = compile(&seq_src).expect("compile issue30 sequential locals");
    verify_module(&seq_mod).expect("verify issue30 sequential locals");
    assert!(
        !seq_mod.tokens.iter().any(|t| matches!(t, Token::Ext(_))),
        "expected zero <EXT> tokens for non-overlapping sequential locals, got tokens containing <EXT>"
    );
    let expected_seq = vec![((1..=45).map(|x| x * 2).sum::<i64>()).to_string()];
    let mut seq_vm = Vm::new(seq_mod.clone()).expect("vm init seq");
    seq_vm.run_main().expect("vm run seq");
    assert_eq!(seq_vm.stdout, expected_seq);

    // Part B: 50 simultaneously live locals (both immutable and mutable, plus closure capture,
    // loop, try/catch, and defer) exercising <EXT> local overflow up to MAX_EXT_LOCALS.
    let mut live_src = String::from("fn main\n");
    for i in 0..50 {
        live_src.push_str(&format!("  v{i} = {}\n", i + 1));
    }
    live_src.push_str("  v0 = v0 + 100\n"); // mutate deepest local (depth >= 49)
    live_src.push_str("  v49 = v49 + 10\n"); // mutate shallowest local
    live_src.push_str("  f = fn x -> v0 + v25 + v49 + x\n");
    live_src.push_str("  sum_all = 0\n");
    for i in 0..50 {
        live_src.push_str(&format!("  sum_all += v{i}\n"));
    }
    live_src.push_str("  out sum_all\n");
    live_src.push_str("  out (f 5)\n");
    live_src.push_str("  caught = try\n    fail \"e${v0}\"\n  catch e\n    \"$e:${v49}\"\n");
    live_src.push_str("  out caught\n");

    let live_mod = compile(&live_src).expect("compile issue30 50 live locals");
    verify_module(&live_mod).expect("verify issue30 50 live locals");
    assert!(
        live_mod.tokens.iter().any(|t| matches!(t, Token::Ext(_))),
        "expected <EXT> tokens for 50 simultaneously live locals"
    );

    // Binary .plbc roundtrip preserves <EXT> locals identically
    let bc = live_mod.to_bytes();
    let decoded = prefix_compiler::CompiledModule::from_bytes(&bc).expect("from_bytes issue30");
    assert_eq!(decoded.tokens, live_mod.tokens, ".plbc roundtrip mismatch");
    verify_module(&decoded).expect("verify decoded issue30");

    // Decompile -> recompile roundtrip preserves execution semantics
    let decomp = decompile(&live_mod).expect("decompile issue30");
    let recompiled = compile(&decomp).expect("recompile decompiled issue30");
    verify_module(&recompiled).expect("verify recompiled issue30");

    let base_sum: i64 = (1..=50).sum::<i64>() + 100 + 10; // 1275 + 110 = 1385
    let expected_live = vec![
        base_sum.to_string(),
        (101 + 26 + 60 + 5).to_string(),
        "e101:60".to_string(),
    ];

    let mut vm = Vm::new(live_mod.clone()).expect("vm init issue30");
    vm.run_main().expect("vm run issue30");
    assert_eq!(vm.stdout, expected_live, "VM issue30 mismatch");

    let mut vm2 = Vm::new(recompiled).expect("vm init recompiled issue30");
    vm2.run_main().expect("vm run recompiled issue30");
    assert_eq!(vm2.stdout, expected_live, "VM recompiled issue30 mismatch");

    // AOT parity for BOTH sequential scoping and 50-live-local overflow
    for (tag, module, expected) in [("seq", &seq_mod, &expected_seq), ("live", &live_mod, &expected_live)] {
        let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue30_{tag}_{}", std::process::id()));
        prefix_compiler::build_native_binary(module, &out_bin, None).expect("AOT build issue30");
        let output = std::process::Command::new(&out_bin).output().expect("run AOT issue30");
        let _ = std::fs::remove_file(&out_bin);
        assert!(
            output.status.success(),
            "AOT issue30 {tag} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(&aot_stdout, expected, "AOT issue30 {tag} mismatch");
    }
}

#[test]
fn issue31_aot_unboxing_and_hoisted_slice_parity() {
    let src = r##"
fn sum_and_clamp src dst n factor
  acc = 0
  for i in 0..n
    v = src[i]
    lo = i * 2
    if v > lo
      lo = v
    scaled = lo * factor
    c = clamp scaled 0 255
    dst[i] = c
    acc += c
  acc

fn read_edge xs idx
  v = xs[idx]
  if v == none
    ret "none"
  "$v"

fn copy_add a b n
  for i in 0..n
    b[i] = a[i] + 1
  b

fn float_kernel xs n
  acc = 0.0
  for i in 0..n
    acc = acc + xs[i] * 1.5
  acc / 2.0

fn main
  # 1. Hoisted bytes + OptIntMut + hoisted int param fast path
  s = bytes.from_str "ABCDEFGH"
  d = bytes.new 8
  out (sum_and_clamp s d 8 2)
  out "${d[0]}:${d[7]}:${d[-1]}"

  # 2. Mixed-type list fallback & float factor fallback (must match VM, never panic)
  mixed = [10 20 30 40]
  d2 = list.fill 4 0
  out (sum_and_clamp mixed d2 4 2)
  out d2
  # Float factor triggers slow fallback on hoisted int param check
  d3 = list.fill 4 0
  out (sum_and_clamp mixed d3 4 1.5)
  out d3

  # 3. Aliased buffers (same Rc<RefCell> for read and write -> try_borrow_mut falls back cleanly)
  aliased = [10 20 30 40]
  out (copy_add aliased aliased 4)
  ab = bytes.new 4
  ab[0] = 1
  ab[1] = 2
  ab[2] = 3
  ab[3] = 4
  copy_add ab ab 4
  out "${ab[0]},${ab[1]},${ab[2]},${ab[3]}"

  # 4. Out-of-bounds reads return none; negative index works; OOB/bad-byte writes error
  out (read_edge s 0)
  out (read_edge s (-1))
  out (read_edge s 99)
  oob_w = try
    d[99] = 1
    "ok"
  catch e
    "oob_err"
  out oob_w
  bad_b = try
    d[0] = 300
    "ok"
  catch e
    "byte_err"
  out bad_b

  # 5. Div-by-zero, mod-by-zero, float arithmetic, NaN comparison error
  dz = try
    x = 10
    y = 0
    x // y
  catch e
    "div0"
  out dz
  mz = try
    x = 10
    y = 0
    x % y
  catch e
    "mod0"
  out mz
  out (float_kernel [1.0 2.0 3.0 4.0] 4)
  nan_cmp = try
    f = 0.0 / 1.0
    n = sqrt (-1.0)
    n < f
  catch e
    "nan_err"
  out nan_cmp
"##;

    let m = compile(src).expect("compile issue31");
    verify_module(&m).expect("verify issue31");

    let mut vm = Vm::new(m.clone()).expect("vm init issue31");
    vm.run_main().expect("vm run issue31");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue31_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m, &out_bin, None).expect("AOT build issue31");
    let output = std::process::Command::new(&out_bin).output().expect("run AOT issue31");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue31 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, vm.stdout, "VM vs AOT issue31 parity mismatch");
    assert_eq!(vm.stdout[0], "1096");
    assert_eq!(vm.stdout[1], "130:144:144");
    assert_eq!(vm.stdout[6], "[11, 21, 31, 41]");
    assert_eq!(vm.stdout[7], "2,3,4,5");
    assert_eq!(vm.stdout[10], "none");
    assert_eq!(vm.stdout[11], "oob_err");
    assert_eq!(vm.stdout[12], "byte_err");
    assert_eq!(vm.stdout[13], "div0");
    assert_eq!(vm.stdout[14], "mod0");
    assert_eq!(vm.stdout[15], "7.5");
    assert_eq!(vm.stdout[16], "nan_err");
}

#[test]
fn issue32_http_query_params_lifecycle_and_multicore_vm_and_aot() {
    let src = r##"
fn main
  # 1. url.parse_query standalone edge cases
  q = url.parse_query "?a=1&b=hello+world&c=%2Ffoo%20bar&empty=&flag&dup=1&dup=2&eq=x=y=z"
  out "${q["a"]}|${q["b"]}|${q["c"]}|${q["empty"]}|${q["flag"]}|${q["dup"]}|${q["eq"]}"

  # 2. Multi-core non-blocking http.start on port 0 + atom counter + req.query_params + req.multipart
  hits = atom.new 0
  h_echo = fn req ->
    http.send 200 "${req.query_params["name"]}:${req.query_params["tag"]}:${req.query}"
  http.get "/echo" h_echo
  h_work = fn req ->
    s = 0
    for i in 0..20000
      s += i
    n = atom.swap hits fn c -> c + 1
    http.send 200 "$n:$s"
  http.get "/work" h_work
  h_up = fn req ->
    mp = req.multipart
    f0 = mp.parts[0]
    f1 = mp.parts[1]
    http.send 200 "${mp.fields["title"]}|${f1.filename}|${len f1.bytes}|${f0.text}"
  http.post "/up" h_up

  srv = http.start "127.0.0.1" 0
  out (srv.port > 0)
  base = srv.url

  r_echo = http.fetch "$base/echo?name=Alice+Smith&tag=a%2Fb"
  out "${r_echo.status}:${r_echo.json}"

  # Concurrent burst across 6 tasks -> exercises multi-core HTTP worker pool + shared atom
  reqs = []
  for _ in 0..6
    t = fn ->
      r = http.fetch "$base/work"
      r.status
    reqs.push t
  statuses = task.all reqs
  out "${len statuses}:${atom.get hits}:${statuses[0]}"

  # Multipart upload parsed automatically into req.multipart
  bnd = "----PlangTestBnd"
  body_str = "--$bnd\r\nContent-Disposition: form-data; name=\"title\"\r\n\r\nThumb\r\n--$bnd\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.bin\"\r\nContent-Type: application/octet-stream\r\n\r\nHELLO!\r\n--$bnd--\r\n"
  r_up = http.fetch "$base/up" {method: "POST" headers: dict{"content-type": "multipart/form-data; boundary=$bnd"} body: body_str}
  out "${r_up.status}:${r_up.json}"

  # Close handle (both method and http.close are idempotent)
  srv.close()
  http.close srv
  out "closed_ok"
"##;

    let expected = vec![
        "1|hello world|/foo bar|||2|x=y=z",
        "true",
        "200:Alice Smith:a/b:name=Alice+Smith&tag=a%2Fb",
        "6:6:200",
        "200:Thumb|a.bin|6|Thumb",
        "closed_ok",
    ];

    let m = compile(src).expect("compile issue32");
    verify_module(&m).expect("verify issue32");

    let mut vm = Vm::new(m.clone()).expect("vm init issue32");
    vm.run_main().expect("vm run issue32");
    assert_eq!(vm.stdout, expected, "VM issue32 mismatch");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue32_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m, &out_bin, None).expect("AOT build issue32");
    let output = std::process::Command::new(&out_bin).output().expect("run AOT issue32");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue32 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue32 mismatch");

    // Verify stateful mutable Rec capture falls back cleanly to single-threaded loop (zero lost updates)
    let stateful_src = r##"
fn main
  stats = {count: 0}
  h_inc = fn req ->
    stats.count += 1
    http.send 200 stats.count
  http.get "/inc" h_inc
  h_cnt = fn req ->
    http.send 200 stats.count
  http.get "/count" h_cnt
  srv = http.start "127.0.0.1" 0
  base = srv.url
  reqs = []
  for _ in 0..6
    t = fn ->
      r = http.fetch "$base/inc"
      r.json
    reqs.push t
  vals = task.all reqs | sort
  final = http.fetch "$base/count"
  srv.close()
  out "${vals | join ","}|${final.json}"
"##;
    let ms = compile(stateful_src).expect("compile issue32 stateful");
    verify_module(&ms).expect("verify issue32 stateful");
    let mut vms = Vm::new(ms.clone()).expect("vm init stateful");
    vms.run_main().expect("vm run stateful");
    assert_eq!(vms.stdout, vec!["1,2,3,4,5,6|6"]);

    let out_bin_s = std::env::temp_dir().join(format!("prefix_aot_issue32_s_{}", std::process::id()));
    prefix_compiler::build_native_binary(&ms, &out_bin_s, None).expect("AOT build stateful");
    let output_s = std::process::Command::new(&out_bin_s).output().expect("run AOT stateful");
    let _ = std::fs::remove_file(&out_bin_s);
    assert!(
        output_s.status.success(),
        "AOT issue32 stateful failed: {}",
        String::from_utf8_lossy(&output_s.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output_s.stdout).trim(), "1,2,3,4,5,6|6");
}

#[test]
fn issue33_compression_checksums_and_multipart_vm_and_aot() {
    // Verify Python stdlib zlib/gzip interop fixtures (generated in Python if available, plus pure Rust check)
    let py_raw = b"Hello from Python zlib/gzip interop! ".repeat(40);
    let rust_zlib = prefix_compiler::codec_native::zlib_compress(&py_raw, 6);
    let rust_gzip = prefix_compiler::codec_native::gzip_compress(&py_raw, 6);
    assert_eq!(
        prefix_compiler::codec_native::zlib_decompress(&rust_zlib).expect("rust unzlib"),
        py_raw
    );
    assert_eq!(
        prefix_compiler::codec_native::gzip_decompress(&rust_gzip).expect("rust ungzip"),
        py_raw
    );

    if let Ok(py_out) = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            "import sys, zlib, gzip, binascii\n\
             z = bytes.fromhex(sys.argv[1])\n\
             g = bytes.fromhex(sys.argv[2])\n\
             raw = b'Hello from Python zlib/gzip interop! ' * 40\n\
             assert zlib.decompress(z) == raw\n\
             assert gzip.decompress(g) == raw\n\
             pz = zlib.compress(raw, 9)\n\
             pg = gzip.compress(b'part1-', compresslevel=6) + gzip.compress(b'part2!', compresslevel=9)\n\
             print(pz.hex())\n\
             print(pg.hex())\n",
        )
        .arg(rust_zlib.iter().map(|b| format!("{b:02x}")).collect::<String>())
        .arg(rust_gzip.iter().map(|b| format!("{b:02x}")).collect::<String>())
        .output()
        && py_out.status.success()
    {
        let lines: Vec<String> = String::from_utf8_lossy(&py_out.stdout)
            .lines()
            .map(str::to_string)
            .collect();
        let hex_to_bytes = |h: &str| -> Vec<u8> {
            (0..h.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&h[i..i + 2], 16).unwrap())
                .collect()
        };
        let py_z = hex_to_bytes(&lines[0]);
        let py_g = hex_to_bytes(&lines[1]);
        assert_eq!(
            prefix_compiler::codec_native::zlib_decompress(&py_z).expect("decompress python zlib"),
            py_raw
        );
        assert_eq!(
            prefix_compiler::codec_native::gzip_decompress(&py_g).expect("decompress python multi-member gzip"),
            b"part1-part2!"
        );
    }

    let src = r##"
fn main
  # 1. Canonical CRC32 & Adler32 vectors
  out "${crypto.crc32 "123456789"}:${crypto.adler32 "123456789"}"
  out "${crypto.crc32 ""}:${crypto.adler32 ""}"

  # 2. zlib.compress / decompress across levels 0, 1, 6, 9 + empty + large (>64KB)
  empty_z = zlib.compress (bytes.new 0)
  out "${len (zlib.decompress empty_z)}"

  rep = bytes.new 0
  for _ in 0..200
    bytes.extend rep "The quick brown fox jumps over the lazy dog. 0123456789!\n"
  z0 = zlib.compress rep 0
  z6 = zlib.compress rep 6
  z9 = zlib.compress rep 9
  out "${len z6 < len rep}:${len (zlib.decompress z0) == len rep}:${crypto.crc32 (zlib.decompress z6) == crypto.crc32 rep}:${crypto.crc32 (zlib.decompress z9) == crypto.crc32 rep}"

  # Large >64KB repetitive payload (exercises multi-block deflate + distance backrefs)
  big = bytes.new 0
  for i in 0..2500
    bytes.extend big "line-${i % 17}-payload-abcdef0123456789\n"
  big_z = zlib.compress big
  big_back = zlib.decompress big_z
  out "${len big > 65536}:${len big_z < len big // 5}:${crypto.crc32 big_back == crypto.crc32 big}"

  # 3. Raw deflate / inflate + gzip / gunzip (including magic bytes 0x1f 0x8b)
  raw_d = zlib.deflate rep
  out "${crypto.crc32 (zlib.inflate raw_d) == crypto.crc32 rep}"
  gz = zlib.gzip rep 6
  out "${gz[0]}:${gz[1]}:${crypto.crc32 (zlib.gunzip gz) == crypto.crc32 rep}"

  # 4. Incompressible pseudo-random bytes (stored fallback preserves exact bytes)
  rnd = bytes.new 512
  s = 1234567
  for i in 0..512
    s = (s * 1103515245 + 12345) band 0x7FFFFFFF
    rnd[i] = (s shr 16) band 255
  rnd_z = zlib.compress rnd
  out "${crypto.crc32 (zlib.decompress rnd_z) == crypto.crc32 rnd}"

  # 5. Corrupt payloads fail cleanly
  bad_z = try
    corrupt = copy z6
    corrupt[len corrupt - 1] = corrupt[len corrupt - 1] bxor 0xFF
    zlib.decompress corrupt
    "ok"
  catch e
    "bad_zlib"
  out bad_z

  bad_g = try
    zlib.gunzip (bytes.from_str "not a gzip stream")
    "ok"
  catch e
    "bad_gzip"
  out bad_g

  # 6. http.parse_multipart with quoted boundary, text field, and binary non-UTF-8 file
  raw_mp = bytes.new 0
  bytes.extend raw_mp "--mybnd\r\nContent-Disposition: form-data; name=\"mode\"\r\n\r\nfast\r\n"
  bytes.extend raw_mp "--mybnd\r\nContent-Disposition: form-data; name=\"img\"; filename=\"pic.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n"
  bytes.extend raw_mp [0xFF 0xD8 0xFF 0xE0 0x00 0x10]
  bytes.extend raw_mp "\r\n--mybnd--\r\n"
  parsed = http.parse_multipart "multipart/form-data; boundary=\"mybnd\"" raw_mp
  p1 = parsed.parts[1]
  out "${len parsed.parts}|${parsed.fields["mode"]}|${p1.name}|${p1.filename}|${p1.content_type}|${len p1.bytes}|${p1.text == none}|${p1.bytes[0]}:${p1.bytes[1]}"
"##;

    let expected = vec![
        "3421780262:152961502",
        "0:1",
        "0",
        "true:true:true:true",
        "true:true:true",
        "true",
        "31:139:true",
        "true",
        "bad_zlib",
        "bad_gzip",
        "2|fast|img|pic.jpg|image/jpeg|6|true|255:216",
    ];

    let m = compile(src).expect("compile issue33");
    verify_module(&m).expect("verify issue33");

    let mut vm = Vm::new(m.clone()).expect("vm init issue33");
    vm.run_main().expect("vm run issue33");
    assert_eq!(vm.stdout, expected, "VM issue33 mismatch");

    let out_bin = std::env::temp_dir().join(format!("prefix_aot_issue33_{}", std::process::id()));
    prefix_compiler::build_native_binary(&m, &out_bin, None).expect("AOT build issue33");
    let output = std::process::Command::new(&out_bin).output().expect("run AOT issue33");
    let _ = std::fs::remove_file(&out_bin);
    assert!(
        output.status.success(),
        "AOT issue33 failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let aot_stdout: Vec<String> = String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(aot_stdout, expected, "AOT issue33 mismatch");
}





