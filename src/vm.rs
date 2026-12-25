//! Tier 2 Flat Linear Bytecode VM with O(1) HashMap-backed OrderedDict,
//! all 64 core opcodes, #0..=#99 stdlib intrinsics, and concurrent HTTP/1.1 I/O workers.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::bytecode::{BytecodeProgram, Inst, Pat, lower_module};
use crate::intrinsics::{
    TYPE_ANY, TYPE_BOOL, TYPE_DICT, TYPE_FLT, TYPE_FN, TYPE_INT, TYPE_LIST, TYPE_NONE, TYPE_REC,
    TYPE_STR,
};
use crate::ir::{CompiledModule, SidecarTables, Token, decode_num_payload};
use crate::opcode::Opcode;

// =============================================================================
// O(1) HashMap-Backed OrderedDict (zero-alloc lookups + preserves insertion order)
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum DictKey {
    None,
    Bool(bool),
    Int(i64),
    Str(Rc<str>),
}

impl DictKey {
    fn from_value(v: &Value) -> Option<Self> {
        match v {
            Value::None => Some(DictKey::None),
            Value::Bool(b) => Some(DictKey::Bool(*b)),
            Value::Int(i) => Some(DictKey::Int(*i)),
            Value::Str(s) => Some(DictKey::Str(Rc::clone(s))),
            _ => None,
        }
    }
}

use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic FxHash for internal VM dictionaries (zero external dependencies).
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.0;
        let (chunks, rem) = bytes.as_chunks::<8>();
        for c in chunks {
            let v = u64::from_ne_bytes(*c);
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
        }
        for &b in rem {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(K);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64);
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Insertion-ordered dictionary with zero-allocation O(1) lookups for `str` and `int` keys.
#[derive(Debug, Clone, Default)]
pub struct OrderedDict {
    entries: Vec<(Value, Value)>,
    str_index: FxHashMap<Rc<str>, usize>,
    int_index: FxHashMap<i64, usize>,
}

impl OrderedDict {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            str_index: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
            int_index: FxHashMap::default(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn get(&self, key: &Value) -> Option<&Value> {
        match key {
            Value::Str(s) => self.str_index.get(s.as_ref()).map(|&i| &self.entries[i].1),
            Value::Int(n) => self.int_index.get(n).map(|&i| &self.entries[i].1),
            _ => self
                .entries
                .iter()
                .find(|(k, _)| k.structural_eq(key))
                .map(|(_, v)| v),
        }
    }

    #[inline]
    pub fn contains_key(&self, key: &Value) -> bool {
        match key {
            Value::Str(s) => self.str_index.contains_key(s.as_ref()),
            Value::Int(n) => self.int_index.contains_key(n),
            _ => self.entries.iter().any(|(k, _)| k.structural_eq(key)),
        }
    }

    pub fn set(&mut self, key: Value, val: Value) {
        match &key {
            Value::Str(s) => {
                if let Some(&idx) = self.str_index.get(s.as_ref()) {
                    self.entries[idx].1 = val;
                } else {
                    let idx = self.entries.len();
                    let k_clone = Rc::clone(s);
                    self.entries.push((key, val));
                    self.str_index.insert(k_clone, idx);
                }
            }
            Value::Int(n) => {
                let n = *n;
                if let Some(&idx) = self.int_index.get(&n) {
                    self.entries[idx].1 = val;
                } else {
                    let idx = self.entries.len();
                    self.entries.push((key, val));
                    self.int_index.insert(n, idx);
                }
            }
            _ => {
                if let Some((_, slot)) = self
                    .entries
                    .iter_mut()
                    .find(|(k, _)| k.structural_eq(&key))
                {
                    *slot = val;
                } else {
                    self.entries.push((key, val));
                }
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &(Value, Value)> {
        self.entries.iter()
    }
}

// =============================================================================
// Runtime Values & Closures
// =============================================================================

#[derive(Debug, Clone)]
pub struct ClosureObj {
    pub chunk_id: u32,
    pub arity: u8,
    pub captured_params: Rc<[Value]>,
    pub captured_locals: Vec<Slot>,
}

#[derive(Debug, Clone)]
pub enum Slot {
    Val(Value),
    Boxed(Rc<RefCell<Value>>),
}

impl Slot {
    #[inline]
    fn get(&self) -> Value {
        match self {
            Slot::Val(v) => v.clone(),
            Slot::Boxed(b) => b.borrow().clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    List(Rc<RefCell<Vec<Value>>>),
    Rec(Rc<RefCell<Vec<(u16, Value)>>>),
    Dict(Rc<RefCell<OrderedDict>>),
    Range(i64, i64),
    FnRef(u16),
    Closure(Rc<ClosureObj>),
    TypeRef(u16),
}

impl Value {
    #[inline]
    pub fn str_val(s: &str) -> Self {
        Value::Str(Rc::from(s))
    }
    #[inline]
    pub fn is_truthy(&self) -> bool {
        match self {
            Value::None => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0 && !f.is_nan(),
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.borrow().is_empty(),
            Value::Rec(r) => !r.borrow().is_empty(),
            Value::Dict(d) => !d.borrow().is_empty(),
            Value::Range(a, b) => a < b,
            Value::FnRef(_) | Value::Closure(_) | Value::TypeRef(_) => true,
        }
    }

    pub fn type_id(&self) -> u16 {
        match self {
            Value::Int(_) => TYPE_INT,
            Value::Float(_) => TYPE_FLT,
            Value::Str(_) => TYPE_STR,
            Value::Bool(_) => TYPE_BOOL,
            Value::None => TYPE_NONE,
            Value::List(_) | Value::Range(_, _) => TYPE_LIST,
            Value::Rec(_) => TYPE_REC,
            Value::Dict(_) => TYPE_DICT,
            Value::FnRef(_) | Value::Closure(_) => TYPE_FN,
            Value::TypeRef(_) => TYPE_ANY,
        }
    }

    pub fn deep_copy(&self) -> Value {
        match self {
            Value::List(l) => {
                let cloned: Vec<Value> = l.borrow().iter().map(Value::deep_copy).collect();
                Value::List(Rc::new(RefCell::new(cloned)))
            }
            Value::Rec(r) => {
                let cloned: Vec<(u16, Value)> = r
                    .borrow()
                    .iter()
                    .map(|(k, v)| (*k, v.deep_copy()))
                    .collect();
                Value::Rec(Rc::new(RefCell::new(cloned)))
            }
            Value::Dict(d) => {
                let mut nd = OrderedDict::with_capacity(d.borrow().len());
                for (k, v) in d.borrow().iter() {
                    nd.set(k.deep_copy(), v.deep_copy());
                }
                Value::Dict(Rc::new(RefCell::new(nd)))
            }
            other => other.clone(),
        }
    }

    pub fn structural_eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::None, Value::None) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Int(a), Value::Float(b)) => (*a as f64) == *b,
            (Value::Float(a), Value::Int(b)) => *a == (*b as f64),
            (Value::Str(a), Value::Str(b)) => Rc::ptr_eq(a, b) || a == b,
            (Value::Range(a1, b1), Value::Range(a2, b2)) => a1 == a2 && b1 == b2,
            (Value::FnRef(a), Value::FnRef(b)) => a == b,
            (Value::TypeRef(a), Value::TypeRef(b)) => a == b,
            (Value::List(a), Value::List(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.structural_eq(y))
            }
            (Value::Rec(a), Value::Rec(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                if a.len() != b.len() {
                    return false;
                }
                a.iter().all(|(k, v)| {
                    b.iter()
                        .find(|(k2, _)| k2 == k)
                        .is_some_and(|(_, v2)| v.structural_eq(v2))
                })
            }
            (Value::Dict(a), Value::Dict(b)) => {
                let a = a.borrow();
                let b = b.borrow();
                if a.len() != b.len() {
                    return false;
                }
                a.iter()
                    .all(|(k, v)| b.get(k).is_some_and(|v2| v.structural_eq(v2)))
            }
            _ => false,
        }
    }

    pub fn format_with_tables(&self, tables: &SidecarTables) -> String {
        match self {
            Value::None => "none".to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => {
                if f.fract() == 0.0 && f.is_finite() {
                    format!("{f:.1}")
                } else {
                    format!("{f}")
                }
            }
            Value::Str(s) => s.to_string(),
            Value::List(l) => {
                let parts: Vec<String> = l
                    .borrow()
                    .iter()
                    .map(|v| format_repr(v, tables))
                    .collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Rec(r) => {
                let parts: Vec<String> = r
                    .borrow()
                    .iter()
                    .map(|(k, v)| {
                        let kn = tables
                            .keys
                            .get(*k as usize)
                            .map(String::as_str)
                            .unwrap_or("?");
                        format!("{kn}: {}", format_repr(v, tables))
                    })
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            Value::Dict(d) => {
                let parts: Vec<String> = d
                    .borrow()
                    .iter()
                    .map(|(k, v)| {
                        format!("{}: {}", format_repr(k, tables), format_repr(v, tables))
                    })
                    .collect();
                format!("dict{{{}}}", parts.join(", "))
            }
            Value::Range(a, b) => format!("{a}..{b}"),
            Value::FnRef(id) => {
                let name = tables.fn_name(*id).unwrap_or("?");
                format!("<fn #{id}:{name}>")
            }
            Value::Closure(c) => format!("<closure/{}>", c.arity),
            Value::TypeRef(id) => {
                let name = tables.type_name(*id).unwrap_or("?");
                format!("<type T:{id}:{name}>")
            }
        }
    }
}

fn format_repr(v: &Value, tables: &SidecarTables) -> String {
    match v {
        Value::Str(s) => format!("{s:?}"),
        other => other.format_with_tables(tables),
    }
}

#[derive(Debug, Clone)]
pub enum VmError {
    UncaughtThrow(String),
    Runtime(String),
}

impl fmt::Display for VmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VmError::UncaughtThrow(msg) => write!(f, "uncaught fault: {msg}"),
            VmError::Runtime(msg) => write!(f, "runtime error: {msg}"),
        }
    }
}

impl std::error::Error for VmError {}

enum Signal {
    Throw(Value),
    Error(String),
    Cancelled,
}

type EvalResult = Result<Value, Signal>;

#[derive(Debug, Clone)]
struct DeferEntry {
    chunk_id: u32,
    params: Rc<[Value]>,
    locals: Vec<Slot>,
}

enum IterState {
    Range(i64, i64),
    List { list: Rc<RefCell<Vec<Value>>>, idx: usize },
    Vec { items: Vec<Value>, idx: usize },
}

impl IterState {
    #[inline]
    fn next(&mut self) -> Option<Value> {
        match self {
            IterState::Range(cur, end) => {
                if *cur < *end {
                    let v = *cur;
                    *cur += 1;
                    Some(Value::Int(v))
                } else {
                    None
                }
            }
            IterState::List { list, idx } => {
                let borrow = list.borrow();
                if *idx < borrow.len() {
                    let v = borrow[*idx].clone();
                    *idx += 1;
                    Some(v)
                } else {
                    None
                }
            }
            IterState::Vec { items, idx } => {
                if *idx < items.len() {
                    let v = items[*idx].clone();
                    *idx += 1;
                    Some(v)
                } else {
                    None
                }
            }
        }
    }
}

/// Registered HTTP route (from `get`/`post`/`put`/`del` / `#49..#52`).
#[derive(Debug, Clone)]
pub struct RegisteredRoute {
    pub method: String,
    pub path: String,
    pub schema_type: Option<u16>,
    pub handler: Value,
}

pub struct Vm {
    pub module: CompiledModule,
    program: Arc<BytecodeProgram>,
    pub exports: HashSet<u16>,
    pub imports: Vec<String>,
    pub stdout: Vec<String>,
    /// If true, `<SAY>` and `<OUT>` print immediately to process stdout as well as `self.stdout`.
    pub live_stdout: bool,
    /// Optional request cap for `http.listen` (useful for deterministic testing).
    pub max_http_requests: Option<usize>,
    pub routes: Vec<RegisteredRoute>,
    defers: Vec<DeferEntry>,
    /// Optional cooperative cancellation flag for structured concurrency (`task.all` / `task.race`).
    cancel: Option<Arc<AtomicBool>>,
    // Pre-interned Rc<str> literal pool (zero heap alloc on Inst::PushStr)
    str_pool: Vec<Rc<str>>,
    // 4-slot pointer-equality inline cache for dynamic `rec[field_str]` lookups
    key_cache: [Option<(Rc<str>, u16)>; 4],
    key_cache_next: usize,
    // Persistent reusable execution stacks (zero heap allocation per call/closure)
    val_stack: Vec<Value>,
    param_stack: Vec<Value>,
    local_stack: Vec<Slot>,
    iter_stack: Vec<IterState>,
    try_stack: Vec<(usize, usize, usize, usize, usize)>,
    defer_scopes: Vec<usize>,
    empty_rc_vals: Rc<[Value]>,
}

impl Vm {
    pub fn new(module: CompiledModule) -> Result<Self, VmError> {
        let program = lower_module(&module).map_err(VmError::Runtime)?;
        let exports = program.exports.clone();
        let imports = program.imports.clone();
        let str_pool: Vec<Rc<str>> = module
            .tables
            .strs
            .iter()
            .map(|s| Rc::from(s.as_str()))
            .collect();
        Ok(Self {
            module,
            program: Arc::new(program),
            exports,
            imports,
            stdout: Vec::new(),
            live_stdout: false,
            max_http_requests: None,
            routes: Vec::new(),
            defers: Vec::new(),
            cancel: None,
            str_pool,
            key_cache: [None, None, None, None],
            key_cache_next: 0,
            val_stack: Vec::with_capacity(128),
            param_stack: Vec::with_capacity(64),
            local_stack: Vec::with_capacity(64),
            iter_stack: Vec::with_capacity(16),
            try_stack: Vec::with_capacity(8),
            defer_scopes: Vec::with_capacity(16),
            empty_rc_vals: Rc::from(&[][..]),
        })
    }

    fn new_worker(
        tables: SidecarTables,
        program: Arc<BytecodeProgram>,
        cancel: Arc<AtomicBool>,
        live_stdout: bool,
    ) -> Self {
        let str_pool: Vec<Rc<str>> = tables.strs.iter().map(|s| Rc::from(s.as_str())).collect();
        let module = CompiledModule {
            tokens: Vec::new(),
            tables,
            source_map: None,
        };
        Self {
            module,
            program,
            exports: HashSet::new(),
            imports: Vec::new(),
            stdout: Vec::new(),
            live_stdout,
            max_http_requests: None,
            routes: Vec::new(),
            defers: Vec::new(),
            cancel: Some(cancel),
            str_pool,
            key_cache: [None, None, None, None],
            key_cache_next: 0,
            val_stack: Vec::with_capacity(64),
            param_stack: Vec::with_capacity(32),
            local_stack: Vec::with_capacity(32),
            iter_stack: Vec::with_capacity(8),
            try_stack: Vec::with_capacity(4),
            defer_scopes: Vec::with_capacity(8),
            empty_rc_vals: Rc::from(&[][..]),
        }
    }

    #[inline]
    fn lookup_key_cached(&mut self, key: &Rc<str>) -> Option<u16> {
        for slot in &self.key_cache {
            if let Some((cached, kid)) = slot
                && Rc::ptr_eq(cached, key)
            {
                return Some(*kid);
            }
        }
        let kid = self.module.tables.lookup_key(key)?;
        let idx = self.key_cache_next & 3;
        self.key_cache[idx] = Some((Rc::clone(key), kid));
        self.key_cache_next = idx + 1;
        Some(kid)
    }

    /// Run `#main` if defined, or execute the module as a bare expression.
    pub fn run_main(&mut self) -> Result<Value, VmError> {
        if let Some(main_id) = self.module.tables.lookup_user_fn("main")
            && self.program.fn_chunks.contains_key(&main_id)
        {
            return self.call_by_id(main_id, vec![]);
        }
        if let Some(bare_id) = self.program.bare_chunk {
            let param_base = self.param_stack.len();
            let local_base = self.local_stack.len();
            let res = self.exec_chunk(bare_id, param_base, 0, local_base);
            return self.finish_signal(res);
        }
        Ok(Value::None)
    }

    /// Call a named user function in the compiled module.
    pub fn call_by_name(&mut self, name: &str, args: Vec<Value>) -> Result<Value, VmError> {
        let id = self
            .module
            .tables
            .lookup_user_fn(name)
            .ok_or_else(|| VmError::Runtime(format!("no function named `{name}`")))?;
        self.call_by_id(id, args)
    }

    /// Call a function or stdlib intrinsic by numeric ID.
    pub fn call_by_id(&mut self, id: u16, args: Vec<Value>) -> Result<Value, VmError> {
        let res = self.call_value(Value::FnRef(id), args);
        self.finish_signal(res)
    }

    /// Dispatch an HTTP request against registered declarative routes, enforcing
    /// path-param parsing and T:id schema validation (400/422 before calling handler).
    pub fn dispatch_http(
        &mut self,
        method: &str,
        req_path: &str,
        json_body: Option<Value>,
    ) -> Result<Value, VmError> {
        let routes = self.routes.clone();
        for route in routes {
            if !route.method.eq_ignore_ascii_case(method) {
                continue;
            }
            let Some(raw_params) = match_route_path(&route.path, req_path) else {
                continue;
            };

            let mut params_fields: Vec<(u16, Value)> = Vec::new();
            for (k_name, raw_val, expected_ty) in raw_params {
                let kid = self.module.tables.intern_key(&k_name);
                let parsed = match expected_ty.as_deref() {
                    Some("int") => match raw_val.parse::<i64>() {
                        Ok(i) => Value::Int(i),
                        Err(_) => {
                            return Ok(self.make_http_err(
                                400,
                                &format!("invalid int param `{k_name}`"),
                            ));
                        }
                    },
                    Some("flt" | "float") => match raw_val.parse::<f64>() {
                        Ok(f) => Value::Float(f),
                        Err(_) => {
                            return Ok(self.make_http_err(
                                400,
                                &format!("invalid float param `{k_name}`"),
                            ));
                        }
                    },
                    _ => Value::Str(Rc::from(raw_val)),
                };
                params_fields.push((kid, parsed));
            }

            if let Some(tid) = route.schema_type
                && let Some(schema) = self.module.tables.type_schema(tid).cloned()
            {
                let path_param_keys: HashSet<u16> =
                    params_fields.iter().map(|(k, _)| *k).collect();
                let body_required: Vec<(u16, u16)> = schema
                    .fields
                    .into_iter()
                    .filter(|(k, _)| !path_param_keys.contains(k))
                    .collect();
                if !body_required.is_empty() {
                    let Some(Value::Rec(body_rec)) = &json_body else {
                        return Ok(self.make_http_err(422, "missing or invalid JSON object body"));
                    };
                    let body_borrow = body_rec.borrow();
                    for (req_k, req_t) in body_required {
                        let found = body_borrow.iter().find(|(k, _)| *k == req_k);
                        match found {
                            None => {
                                let kn = self
                                    .module
                                    .tables
                                    .keys
                                    .get(req_k as usize)
                                    .map(String::as_str)
                                    .unwrap_or("?");
                                return Ok(self.make_http_err(
                                    422,
                                    &format!("missing required field `{kn}`"),
                                ));
                            }
                            Some((_, val)) => {
                                if !value_matches_type(val, req_t, &self.module.tables) {
                                    let kn = self
                                        .module
                                        .tables
                                        .keys
                                        .get(req_k as usize)
                                        .map(String::as_str)
                                        .unwrap_or("?");
                                    return Ok(self.make_http_err(
                                        422,
                                        &format!("field `{kn}` failed schema validation"),
                                    ));
                                }
                            }
                        }
                    }
                }
            }

            let k_params = self.module.tables.intern_key("params");
            let k_json = self.module.tables.intern_key("json");
            let k_path = self.module.tables.intern_key("path");
            let req = Value::Rec(Rc::new(RefCell::new(vec![
                (k_params, Value::Rec(Rc::new(RefCell::new(params_fields)))),
                (k_json, json_body.unwrap_or(Value::None)),
                (k_path, Value::Str(Rc::from(req_path))),
            ])));
            let res = self.call_unary(&route.handler, req);
            return self.finish_signal(res);
        }
        Ok(self.make_http_err(404, "not found"))
    }

    fn make_http_err(&mut self, status: i64, msg: &str) -> Value {
        let k_status = self.module.tables.intern_key("status");
        let k_error = self.module.tables.intern_key("error");
        Value::Rec(Rc::new(RefCell::new(vec![
            (k_status, Value::Int(status)),
            (k_error, Value::Str(Rc::from(msg))),
        ])))
    }

    /// Run a concurrent HTTP/1.1 server over `TcpListener` (multi-threaded I/O worker pool
    /// supporting concurrent clients + HTTP/1.1 keep-alive, feeding the lock-free VM thread).
    pub fn serve_http(&mut self, host: &str, port: u16) -> Result<(), String> {
        let addr = format!("{host}:{port}");
        let listener =
            TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
        self.serve_http_on_listener(listener)
    }

    /// Serve concurrent HTTP/1.1 requests on an already-bound `TcpListener`.
    pub fn serve_http_on_listener(&mut self, listener: TcpListener) -> Result<(), String> {
        let io_workers = thread::available_parallelism()
            .map(|n| n.get() * 4)
            .unwrap_or(16)
            .clamp(16, 64);
        let local_addr = listener.local_addr().map_err(|e| e.to_string())?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shared_listener = Arc::new(Mutex::new(listener));
        let (job_tx, job_rx) = mpsc::channel::<HttpJob>();

        // Workers accept connections directly (no intermediate acceptor/condvar hop)
        // and reuse one read buffer + one reply channel across all requests.
        let mut workers = Vec::with_capacity(io_workers);
        for _ in 0..io_workers {
            let lst = Arc::clone(&shared_listener);
            let sd = Arc::clone(&shutdown);
            let tx = job_tx.clone();
            workers.push(thread::spawn(move || {
                let mut read_buf = Vec::<u8>::with_capacity(4096);
                let (reply_tx, reply_rx) = mpsc::sync_channel::<(i64, String)>(1);
                loop {
                    let stream = {
                        let guard = lst.lock().unwrap();
                        if sd.load(Ordering::Acquire) {
                            break;
                        }
                        match guard.accept() {
                            Ok((s, _)) => s,
                            Err(_) => {
                                if sd.load(Ordering::Acquire) {
                                    break;
                                }
                                continue;
                            }
                        }
                    };
                    if sd.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = stream.set_nodelay(true);
                    serve_io_connection(stream, &tx, &reply_tx, &reply_rx, &mut read_buf, &sd);
                }
            }));
        }
        drop(job_tx);

        // Main VM execution loop: processes parsed HTTP jobs with zero lock contention on `Rc`
        let mut handled = 0usize;
        for job in job_rx {
            let mut parse_err: Option<String> = None;
            let json_body = match job.raw_body {
                Some(ref s) if !s.trim().is_empty() => {
                    match parse_json(s, &mut self.module.tables) {
                        Ok(v) => Some(v),
                        Err(e) => {
                            parse_err = Some(format!("invalid JSON body: {e}"));
                            None
                        }
                    }
                }
                _ => None,
            };

            let response_val = if let Some(err_msg) = parse_err {
                self.make_http_err(400, &err_msg)
            } else {
                match self.dispatch_http(&job.method, &job.path, json_body) {
                    Ok(v) => v,
                    Err(VmError::UncaughtThrow(msg)) | Err(VmError::Runtime(msg)) => {
                        self.make_http_err(500, &msg)
                    }
                }
            };

            let resp = self.format_http_response(&response_val);
            let _ = job.reply.send(resp);
            handled += 1;
            if let Some(limit) = self.max_http_requests
                && handled >= limit
            {
                break;
            }
        }

        // Clean shutdown: wake the single worker currently blocked in `accept()`
        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(local_addr);
        for w in workers {
            let _ = w.join();
        }
        Ok(())
    }

    fn format_http_response(&self, val: &Value) -> (i64, String) {
        if let Value::Rec(r) = val {
            let fields = r.borrow();
            let mut status: Option<i64> = None;
            let mut body: Option<Value> = None;
            let mut error: Option<Value> = None;
            for (kid, v) in fields.iter() {
                if let Some(name) = self.module.tables.keys.get(*kid as usize) {
                    match name.as_str() {
                        "status" => {
                            if let Value::Int(code) = v {
                                status = Some(*code);
                            }
                        }
                        "body" => body = Some(v.clone()),
                        "error" => error = Some(v.clone()),
                        _ => {}
                    }
                }
            }
            if let Some(code) = status {
                if let Some(err) = error {
                    let err_json = dump_json(&err, &self.module.tables);
                    return (code, format!("{{\"error\":{err_json}}}"));
                }
                if let Some(b) = body {
                    return (code, dump_json(&b, &self.module.tables));
                }
            }
        }
        (200, dump_json(val, &self.module.tables))
    }

    fn finish_signal(&self, res: EvalResult) -> Result<Value, VmError> {
        match res {
            Ok(v) => Ok(v),
            Err(Signal::Throw(v)) => Err(VmError::UncaughtThrow(
                v.format_with_tables(&self.module.tables),
            )),
            Err(Signal::Error(e)) => Err(VmError::Runtime(e)),
            Err(Signal::Cancelled) => Err(VmError::Runtime("task cancelled".to_string())),
        }
    }

    fn run_defers_from(&mut self, base: usize) {
        while self.defers.len() > base {
            let entry = self.defers.pop().unwrap();
            let param_base = self.param_stack.len();
            let param_len = entry.params.len();
            self.param_stack.extend_from_slice(&entry.params);
            let local_base = self.local_stack.len();
            self.local_stack.extend(entry.locals);
            let _ = self.exec_chunk(entry.chunk_id, param_base, param_len, local_base);
        }
    }

    #[inline]
    fn snapshot_params(&self, param_base: usize, param_len: usize) -> Rc<[Value]> {
        if param_len == 0 {
            Rc::clone(&self.empty_rc_vals)
        } else {
            Rc::from(&self.param_stack[param_base..param_base + param_len])
        }
    }

    /// Zero-Vec fast path for 1-argument callbacks (`keep`, `map`, `find`, `sort`, `group`, `any`, `all`).
    #[inline]
    fn call_unary(&mut self, target: &Value, arg: Value) -> EvalResult {
        match target {
            Value::Closure(cl) => {
                if cl.arity != 1 {
                    return Err(Signal::Error(format!(
                        "closure expects {} args, got 1",
                        cl.arity
                    )));
                }
                let param_base = self.param_stack.len();
                let param_len = cl.captured_params.len();
                if param_len > 0 {
                    self.param_stack.extend_from_slice(&cl.captured_params);
                }
                let local_base = self.local_stack.len();
                if !cl.captured_locals.is_empty() {
                    self.local_stack.extend_from_slice(&cl.captured_locals);
                }
                self.local_stack.push(Slot::Val(arg));
                self.exec_chunk(cl.chunk_id, param_base, param_len, local_base)
            }
            Value::FnRef(id) if *id < 128 => {
                let arg_base = self.val_stack.len();
                self.val_stack.push(arg);
                self.call_intrinsic_stack(*id, arg_base, 1)
            }
            Value::FnRef(id) => {
                let Some(&chunk_id) = self.program.fn_chunks.get(id) else {
                    return Err(Signal::Error(format!("undefined function #{id}")));
                };
                let expected_arity = self.program.chunks[chunk_id as usize].arity;
                if expected_arity != 1 {
                    return Err(Signal::Error(format!(
                        "function expects {expected_arity} args, got 1"
                    )));
                }
                let param_base = self.param_stack.len();
                self.param_stack.push(arg);
                let local_base = self.local_stack.len();
                self.exec_chunk(chunk_id, param_base, 1, local_base)
            }
            other => Err(Signal::Error(format!(
                "attempted to call non-callable value `{}`",
                other.format_with_tables(&self.module.tables)
            ))),
        }
    }

    fn call_value(&mut self, target: Value, args: Vec<Value>) -> EvalResult {
        match target {
            Value::FnRef(id) if id < 128 => {
                let arg_base = self.val_stack.len();
                let arg_len = args.len();
                self.val_stack.extend(args);
                self.call_intrinsic_stack(id, arg_base, arg_len)
            }
            Value::FnRef(id) => {
                let Some(&chunk_id) = self.program.fn_chunks.get(&id) else {
                    return Err(Signal::Error(format!("undefined function #{id}")));
                };
                let expected_arity = self.program.chunks[chunk_id as usize].arity;
                if args.len() != expected_arity as usize {
                    return Err(Signal::Error(format!(
                        "function expects {} args, got {}",
                        expected_arity,
                        args.len()
                    )));
                }
                let param_base = self.param_stack.len();
                let param_len = args.len();
                self.param_stack.extend(args);
                let local_base = self.local_stack.len();
                self.exec_chunk(chunk_id, param_base, param_len, local_base)
            }
            Value::Closure(cl) => {
                if args.len() != cl.arity as usize {
                    return Err(Signal::Error(format!(
                        "closure expects {} args, got {}",
                        cl.arity,
                        args.len()
                    )));
                }
                let param_base = self.param_stack.len();
                let param_len = cl.captured_params.len();
                if param_len > 0 {
                    self.param_stack.extend_from_slice(&cl.captured_params);
                }
                let local_base = self.local_stack.len();
                if !cl.captured_locals.is_empty() {
                    self.local_stack.extend_from_slice(&cl.captured_locals);
                }
                for a in args {
                    self.local_stack.push(Slot::Val(a));
                }
                self.exec_chunk(cl.chunk_id, param_base, param_len, local_base)
            }
            other => Err(Signal::Error(format!(
                "attempted to call non-callable value `{}`",
                other.format_with_tables(&self.module.tables)
            ))),
        }
    }

    // =========================================================================
    // Tier 2 Flat Linear Bytecode Execution Loop (persistent reusable stacks)
    // =========================================================================

    #[inline]
    fn exec_chunk(
        &mut self,
        chunk_id: u32,
        param_base: usize,
        param_len: usize,
        local_base: usize,
    ) -> EvalResult {
        let prog = Arc::clone(&self.program);
        self.exec_chunk_with(&prog, chunk_id, param_base, param_len, local_base, local_base, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_chunk_with(
        &mut self,
        prog: &BytecodeProgram,
        chunk_id: u32,
        param_base: usize,
        param_len: usize,
        local_base: usize,
        local_restore: usize,
        restore_params: bool,
    ) -> EvalResult {
        let chunk = &prog.chunks[chunk_id as usize];
        let code = &chunk.code;

        let stack_base = self.val_stack.len();
        let iter_base = self.iter_stack.len();
        let try_base = self.try_stack.len();
        let defer_scope_base = self.defer_scopes.len();
        let fn_defer_base = self.defers.len();
        let mut ip: usize = 0;

        macro_rules! unwind_or_err {
            ($sig:expr) => {{
                let sig = $sig;
                if !matches!(sig, Signal::Cancelled) && self.try_stack.len() > try_base {
                    let (handler_ip, s_len, l_len, i_len, d_len) = self.try_stack.pop().unwrap();
                    let caught = match sig {
                        Signal::Throw(v) => v,
                        Signal::Error(msg) => Value::Str(Rc::from(msg)),
                        Signal::Cancelled => unreachable!(),
                    };
                    self.val_stack.truncate(s_len);
                    self.local_stack.truncate(l_len);
                    self.iter_stack.truncate(i_len);
                    while self.defer_scopes.len() > defer_scope_base
                        && *self.defer_scopes.last().unwrap() > d_len
                    {
                        self.defer_scopes.pop();
                    }
                    self.run_defers_from(d_len);
                    self.val_stack.push(caught);
                    ip = handler_ip;
                    continue;
                } else {
                    self.val_stack.truncate(stack_base);
                    if restore_params {
                        self.param_stack.truncate(param_base);
                    }
                    self.local_stack.truncate(local_restore);
                    self.iter_stack.truncate(iter_base);
                    self.try_stack.truncate(try_base);
                    self.defer_scopes.truncate(defer_scope_base);
                    if self.defers.len() > fn_defer_base {
                        self.run_defers_from(fn_defer_base);
                    }
                    return Err(sig);
                }
            }};
        }

        loop {
            let inst = &code[ip];
            ip += 1;
            match inst {
                Inst::PushNone => self.val_stack.push(Value::None),
                Inst::PushBool(b) => self.val_stack.push(Value::Bool(*b)),
                Inst::PushInt(i) => self.val_stack.push(Value::Int(*i)),
                Inst::PushFloat(f) => self.val_stack.push(Value::Float(*f)),
                Inst::PushStr(sid) => {
                    let s = self
                        .str_pool
                        .get(*sid as usize)
                        .map(Rc::clone)
                        .unwrap_or_else(|| Rc::from(""));
                    self.val_stack.push(Value::Str(s));
                }
                Inst::PushFn(id) => self.val_stack.push(Value::FnRef(*id)),
                Inst::PushType(id) => self.val_stack.push(Value::TypeRef(*id)),

                Inst::LoadParam(i) => {
                    let idx = *i as usize;
                    if idx < param_len {
                        self.val_stack
                            .push(self.param_stack[param_base + idx].clone());
                    } else {
                        unwind_or_err!(Signal::Error(format!("param %{i} out of bounds")));
                    }
                }
                Inst::LoadLocal(d) => {
                    let idx = self.local_stack.len().wrapping_sub(1 + *d as usize);
                    if idx >= local_base {
                        self.val_stack.push(self.local_stack[idx].get());
                    } else {
                        unwind_or_err!(Signal::Error(format!("local @{d} out of bounds")));
                    }
                }
                Inst::PushLocal => {
                    let v = self.val_stack.pop().unwrap();
                    self.local_stack.push(Slot::Val(v));
                }
                Inst::PushBox => {
                    let v = self.val_stack.pop().unwrap();
                    self.local_stack.push(Slot::Boxed(Rc::new(RefCell::new(v))));
                }
                Inst::PopLocals(n) => {
                    let new_len = self
                        .local_stack
                        .len()
                        .saturating_sub(*n as usize)
                        .max(local_base);
                    self.local_stack.truncate(new_len);
                }
                Inst::StoreBox(d) => {
                    let val = self.val_stack.last().unwrap().clone();
                    let idx = self.local_stack.len().wrapping_sub(1 + *d as usize);
                    if idx >= local_base {
                        match &self.local_stack[idx] {
                            Slot::Boxed(cell) => {
                                *cell.borrow_mut() = val;
                            }
                            Slot::Val(_) => {
                                unwind_or_err!(Signal::Error(format!(
                                    "cannot <SET> immutable <LET> slot @{d}"
                                )))
                            }
                        }
                    } else {
                        unwind_or_err!(Signal::Error(format!("local @{d} out of bounds")));
                    }
                }
                Inst::Pop => {
                    self.val_stack.pop();
                }

                Inst::MakeClosure(cid, arity) => {
                    let captured_params = self.snapshot_params(param_base, param_len);
                    self.val_stack.push(Value::Closure(Rc::new(ClosureObj {
                        chunk_id: *cid,
                        arity: *arity,
                        captured_params,
                        captured_locals: self.local_stack[local_base..].to_vec(),
                    })));
                }
                Inst::CallIntrinsic(id, n) => {
                    let arg_len = *n as usize;
                    let arg_base = self.val_stack.len() - arg_len;
                    match self.call_intrinsic_stack(*id, arg_base, arg_len) {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::CallUserFn(cid, n) => {
                    let n = *n as usize;
                    let expected_arity = prog.chunks[*cid as usize].arity as usize;
                    if n != expected_arity {
                        unwind_or_err!(Signal::Error(format!(
                            "function expects {expected_arity} args, got {n}"
                        )));
                    }
                    let start = self.val_stack.len() - n;
                    let callee_param_base = self.param_stack.len();
                    self.param_stack.extend(self.val_stack.drain(start..));
                    let callee_local_base = self.local_stack.len();
                    match self.exec_chunk_with(
                        prog,
                        *cid,
                        callee_param_base,
                        n,
                        callee_local_base,
                        callee_local_base,
                        true,
                    ) {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Call(n) => {
                    let n = *n as usize;
                    let start = self.val_stack.len() - n;
                    let target = self.val_stack[start - 1].clone();
                    let res = match target {
                        Value::FnRef(id) if id < 128 => {
                            let r = self.call_intrinsic_stack(id, start, n);
                            self.val_stack.pop(); // pop target
                            r
                        }
                        Value::FnRef(id) => {
                            if let Some(&cid) = prog.fn_chunks.get(&id) {
                                let expected = prog.chunks[cid as usize].arity as usize;
                                if n != expected {
                                    self.val_stack.truncate(start - 1);
                                    Err(Signal::Error(format!(
                                        "function expects {expected} args, got {n}"
                                    )))
                                } else {
                                    let pbase = self.param_stack.len();
                                    self.param_stack.extend(self.val_stack.drain(start..));
                                    self.val_stack.pop(); // pop target
                                    let lbase = self.local_stack.len();
                                    self.exec_chunk_with(prog, cid, pbase, n, lbase, lbase, true)
                                }
                            } else {
                                self.val_stack.truncate(start - 1);
                                Err(Signal::Error(format!("undefined function #{id}")))
                            }
                        }
                        Value::Closure(cl) => {
                            if n != cl.arity as usize {
                                self.val_stack.truncate(start - 1);
                                Err(Signal::Error(format!(
                                    "closure expects {} args, got {n}",
                                    cl.arity
                                )))
                            } else {
                                let pbase = self.param_stack.len();
                                let plen = cl.captured_params.len();
                                if plen > 0 {
                                    self.param_stack.extend_from_slice(&cl.captured_params);
                                }
                                let lbase = self.local_stack.len();
                                if !cl.captured_locals.is_empty() {
                                    self.local_stack.extend_from_slice(&cl.captured_locals);
                                }
                                for a in self.val_stack.drain(start..) {
                                    self.local_stack.push(Slot::Val(a));
                                }
                                self.val_stack.pop(); // pop target
                                self.exec_chunk_with(
                                    prog,
                                    cl.chunk_id,
                                    pbase,
                                    plen,
                                    lbase,
                                    lbase,
                                    true,
                                )
                            }
                        }
                        other => {
                            self.val_stack.truncate(start - 1);
                            Err(Signal::Error(format!(
                                "attempted to call non-callable value `{}`",
                                other.format_with_tables(&self.module.tables)
                            )))
                        }
                    };
                    match res {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Ret => {
                    let ret_val = self.val_stack.pop().unwrap_or(Value::None);
                    if self.val_stack.len() != stack_base {
                        self.val_stack.truncate(stack_base);
                    }
                    if restore_params && self.param_stack.len() != param_base {
                        self.param_stack.truncate(param_base);
                    }
                    if self.local_stack.len() != local_restore {
                        self.local_stack.truncate(local_restore);
                    }
                    if self.iter_stack.len() != iter_base {
                        self.iter_stack.truncate(iter_base);
                    }
                    if self.try_stack.len() != try_base {
                        self.try_stack.truncate(try_base);
                    }
                    if self.defer_scopes.len() != defer_scope_base {
                        self.defer_scopes.truncate(defer_scope_base);
                    }
                    if self.defers.len() > fn_defer_base {
                        self.run_defers_from(fn_defer_base);
                    }
                    return Ok(ret_val);
                }

                Inst::Jump(target) => {
                    let t = *target as usize;
                    if t <= ip
                        && self
                            .cancel
                            .as_ref()
                            .is_some_and(|c| c.load(Ordering::Relaxed))
                    {
                        unwind_or_err!(Signal::Cancelled);
                    }
                    ip = t;
                }
                Inst::JumpIfFalse(target) => {
                    let cond = self.val_stack.pop().unwrap();
                    if !cond.is_truthy() {
                        ip = *target as usize;
                    }
                }
                Inst::JumpIfFalseKeep(target) => {
                    if !self.val_stack.last().unwrap().is_truthy() {
                        ip = *target as usize;
                    }
                }
                Inst::JumpIfTrueKeep(target) => {
                    if self.val_stack.last().unwrap().is_truthy() {
                        ip = *target as usize;
                    }
                }
                Inst::JumpIfNotNoneKeep(target) => {
                    if !matches!(self.val_stack.last().unwrap(), Value::None) {
                        ip = *target as usize;
                    }
                }

                Inst::MatchPat(pat_idx, miss_ip) => {
                    let val = self.val_stack.last().unwrap();
                    let pat = &chunk.patterns[*pat_idx as usize];
                    let matched = match pat {
                        Pat::Wildcard => true,
                        Pat::None => matches!(val, Value::None),
                        Pat::Bool(b) => matches!(val, Value::Bool(vb) if vb == b),
                        Pat::Int(i) => val.structural_eq(&Value::Int(*i)),
                        Pat::Float(f) => val.structural_eq(&Value::Float(*f)),
                        Pat::Str(sid) => {
                            let s = self
                                .str_pool
                                .get(*sid as usize)
                                .map(Rc::as_ref)
                                .unwrap_or("");
                            matches!(val, Value::Str(vs) if vs.as_ref() == s)
                        }
                        Pat::Type(tid) => value_matches_type(val, *tid, &self.module.tables),
                    };
                    if !matched {
                        ip = *miss_ip as usize;
                    }
                }

                Inst::IterInit => {
                    let iter_val = self.val_stack.pop().unwrap();
                    let state = match iter_val {
                        Value::Range(a, b) => IterState::Range(a, b),
                        Value::List(l) => IterState::List { list: l, idx: 0 },
                        Value::Str(s) => IterState::Vec {
                            items: s
                                .chars()
                                .map(|c| Value::Str(Rc::from(c.to_string())))
                                .collect(),
                            idx: 0,
                        },
                        Value::Dict(d) => IterState::Vec {
                            items: d.borrow().iter().map(|(k, _)| k.clone()).collect(),
                            idx: 0,
                        },
                        Value::Rec(r) => IterState::Vec {
                            items: r
                                .borrow()
                                .iter()
                                .filter_map(|(k, _)| {
                                    self.module
                                        .tables
                                        .keys
                                        .get(*k as usize)
                                        .map(|s| Value::Str(Rc::from(s.as_str())))
                                })
                                .collect(),
                            idx: 0,
                        },
                        _ => unwind_or_err!(Signal::Error(
                            "value is not iterable in <FOR>".to_string()
                        )),
                    };
                    self.iter_stack.push(state);
                }
                Inst::IterNext(exit_ip) => {
                    if self
                        .cancel
                        .as_ref()
                        .is_some_and(|c| c.load(Ordering::Relaxed))
                    {
                        unwind_or_err!(Signal::Cancelled);
                    }
                    let it = self.iter_stack.last_mut().unwrap();
                    if let Some(item) = it.next() {
                        self.local_stack.push(Slot::Val(item));
                    } else {
                        ip = *exit_ip as usize;
                    }
                }
                Inst::IterPop => {
                    self.iter_stack.pop();
                }

                Inst::PushTry(handler_ip) => {
                    self.try_stack.push((
                        *handler_ip as usize,
                        self.val_stack.len(),
                        self.local_stack.len(),
                        self.iter_stack.len(),
                        self.defers.len(),
                    ));
                }
                Inst::PopTry => {
                    self.try_stack.pop();
                }
                Inst::Throw => {
                    let v = self.val_stack.pop().unwrap();
                    unwind_or_err!(Signal::Throw(v));
                }
                Inst::PushDefer(cid) => {
                    let captured_params = self.snapshot_params(param_base, param_len);
                    self.defers.push(DeferEntry {
                        chunk_id: *cid,
                        params: captured_params,
                        locals: self.local_stack[local_base..].to_vec(),
                    });
                }
                Inst::EnterDeferScope => {
                    self.defer_scopes.push(self.defers.len());
                }
                Inst::ExitDeferScope => {
                    if self.defer_scopes.len() > defer_scope_base {
                        let base = self.defer_scopes.pop().unwrap();
                        self.run_defers_from(base);
                    }
                }

                // Arithmetic
                Inst::Add => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match num_binop(
                        a,
                        b,
                        |x, y| Ok(Value::Int(x.wrapping_add(y))),
                        |x, y| Ok(Value::Float(x + y)),
                    ) {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Sub => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match num_binop(
                        a,
                        b,
                        |x, y| Ok(Value::Int(x.wrapping_sub(y))),
                        |x, y| Ok(Value::Float(x - y)),
                    ) {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Mul => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match num_binop(
                        a,
                        b,
                        |x, y| Ok(Value::Int(x.wrapping_mul(y))),
                        |x, y| Ok(Value::Float(x * y)),
                    ) {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Div => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    let res = (|| {
                        let fa = as_f64(&a)?;
                        let fb = as_f64(&b)?;
                        if fb == 0.0 {
                            Err(Signal::Throw(Value::Str(Rc::from("division by zero"))))
                        } else {
                            Ok(Value::Float(fa / fb))
                        }
                    })();
                    match res {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Idiv => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    let res = (|| {
                        let ia = as_i64(&a)?;
                        let ib = as_i64(&b)?;
                        if ib == 0 {
                            Err(Signal::Throw(Value::Str(Rc::from(
                                "integer division by zero",
                            ))))
                        } else {
                            Ok(Value::Int(ia / ib))
                        }
                    })();
                    match res {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Mod => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    let res = num_binop(
                        a,
                        b,
                        |x, y| {
                            if y == 0 {
                                Err(Signal::Throw(Value::Str(Rc::from("modulo by zero"))))
                            } else {
                                Ok(Value::Int(x % y))
                            }
                        },
                        |x, y| Ok(Value::Float(x % y)),
                    );
                    match res {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Pow => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    let res = match (a, b) {
                        (Value::Int(x), Value::Int(y)) if y >= 0 => Ok(Value::Int(x.pow(y as u32))),
                        (a, b) => (|| Ok(Value::Float(as_f64(&a)?.powf(as_f64(&b)?))))(),
                    };
                    match res {
                        Ok(v) => self.val_stack.push(v),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Neg => {
                    let a = self.val_stack.pop().unwrap();
                    match a {
                        Value::Int(i) => self.val_stack.push(Value::Int(-i)),
                        Value::Float(f) => self.val_stack.push(Value::Float(-f)),
                        _ => unwind_or_err!(Signal::Error(
                            "<NEG> requires numeric operand".to_string()
                        )),
                    }
                }

                // Comparisons
                Inst::Eq => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    self.val_stack.push(Value::Bool(a.structural_eq(&b)));
                }
                Inst::Neq => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    self.val_stack.push(Value::Bool(!a.structural_eq(&b)));
                }
                Inst::Lt => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match compare_values(&a, &b) {
                        Ok(o) => self.val_stack.push(Value::Bool(o.is_lt())),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Lte => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match compare_values(&a, &b) {
                        Ok(o) => self.val_stack.push(Value::Bool(o.is_le())),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Gt => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match compare_values(&a, &b) {
                        Ok(o) => self.val_stack.push(Value::Bool(o.is_gt())),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::Gte => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match compare_values(&a, &b) {
                        Ok(o) => self.val_stack.push(Value::Bool(o.is_ge())),
                        Err(sig) => unwind_or_err!(sig),
                    }
                }

                // Logic & Bitwise
                Inst::Not => {
                    let a = self.val_stack.pop().unwrap();
                    self.val_stack.push(Value::Bool(!a.is_truthy()));
                }
                Inst::Band => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match (as_i64(&a), as_i64(&b)) {
                        (Ok(x), Ok(y)) => self.val_stack.push(Value::Int(x & y)),
                        (Err(s), _) | (_, Err(s)) => unwind_or_err!(s),
                    }
                }
                Inst::Bor => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match (as_i64(&a), as_i64(&b)) {
                        (Ok(x), Ok(y)) => self.val_stack.push(Value::Int(x | y)),
                        (Err(s), _) | (_, Err(s)) => unwind_or_err!(s),
                    }
                }
                Inst::Bxor => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match (as_i64(&a), as_i64(&b)) {
                        (Ok(x), Ok(y)) => self.val_stack.push(Value::Int(x ^ y)),
                        (Err(s), _) | (_, Err(s)) => unwind_or_err!(s),
                    }
                }
                Inst::Bnot => {
                    let a = self.val_stack.pop().unwrap();
                    match as_i64(&a) {
                        Ok(x) => self.val_stack.push(Value::Int(!x)),
                        Err(s) => unwind_or_err!(s),
                    }
                }
                Inst::Shl => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match (as_i64(&a), as_i64(&b)) {
                        (Ok(x), Ok(y)) => self.val_stack.push(Value::Int(x.wrapping_shl(y as u32))),
                        (Err(s), _) | (_, Err(s)) => unwind_or_err!(s),
                    }
                }
                Inst::Shr => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match (as_i64(&a), as_i64(&b)) {
                        (Ok(x), Ok(y)) => self.val_stack.push(Value::Int(x.wrapping_shr(y as u32))),
                        (Err(s), _) | (_, Err(s)) => unwind_or_err!(s),
                    }
                }

                // Collections, Records & Output
                Inst::MakeList(n) => {
                    let start = self.val_stack.len() - *n as usize;
                    let items: Vec<Value> = self.val_stack.drain(start..).collect();
                    self.val_stack.push(Value::List(Rc::new(RefCell::new(items))));
                }
                Inst::MakeRec(rec_id) => {
                    let keys = &chunk.rec_keys[*rec_id as usize];
                    let start = self.val_stack.len() - keys.len();
                    let mut fields = Vec::with_capacity(keys.len());
                    for (&k, v) in keys.iter().zip(self.val_stack.drain(start..)) {
                        fields.push((k, v));
                    }
                    self.val_stack.push(Value::Rec(Rc::new(RefCell::new(fields))));
                }
                Inst::MakeDict(n) => {
                    let count = *n as usize;
                    let start = self.val_stack.len() - count * 2;
                    let mut dict = OrderedDict::with_capacity(count);
                    {
                        let mut drain = self.val_stack.drain(start..);
                        while let (Some(k), Some(v)) = (drain.next(), drain.next()) {
                            dict.set(k, v);
                        }
                    }
                    self.val_stack.push(Value::Dict(Rc::new(RefCell::new(dict))));
                }
                Inst::Range => {
                    let b = self.val_stack.pop().unwrap();
                    let a = self.val_stack.pop().unwrap();
                    match (as_i64(&a), as_i64(&b)) {
                        (Ok(x), Ok(y)) => self.val_stack.push(Value::Range(x, y)),
                        (Err(s), _) | (_, Err(s)) => unwind_or_err!(s),
                    }
                }
                Inst::GetK(kid) => {
                    let obj = self.val_stack.pop().unwrap();
                    match obj {
                        Value::Rec(r) => {
                            let val = r
                                .borrow()
                                .iter()
                                .find(|(k, _)| k == kid)
                                .map(|(_, v)| v.clone())
                                .unwrap_or(Value::None);
                            self.val_stack.push(val);
                        }
                        _ => unwind_or_err!(Signal::Error(
                            "<GET_K> requires record operand".to_string()
                        )),
                    }
                }
                Inst::OptGet(kid) => {
                    let obj = self.val_stack.pop().unwrap();
                    let val = match obj {
                        Value::Rec(r) => r
                            .borrow()
                            .iter()
                            .find(|(k, _)| k == kid)
                            .map(|(_, v)| v.clone())
                            .unwrap_or(Value::None),
                        _ => Value::None,
                    };
                    self.val_stack.push(val);
                }
                Inst::SetK(kid) => {
                    let val = self.val_stack.pop().unwrap();
                    let obj = self.val_stack.pop().unwrap();
                    match obj {
                        Value::Rec(r) => {
                            let mut fields = r.borrow_mut();
                            if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| k == kid) {
                                *slot = val.clone();
                            } else {
                                fields.push((*kid, val.clone()));
                            }
                            self.val_stack.push(val);
                        }
                        _ => unwind_or_err!(Signal::Error(
                            "<SET_K> target must be a record".to_string()
                        )),
                    }
                }
                Inst::GetI => {
                    let idx = self.val_stack.pop().unwrap();
                    let col = self.val_stack.pop().unwrap();
                    let val = match (col, idx) {
                        (Value::List(l), Value::Int(i)) => {
                            let items = l.borrow();
                            resolve_index(i, items.len())
                                .map(|ui| items[ui].clone())
                                .unwrap_or(Value::None)
                        }
                        (Value::Str(s), Value::Int(i)) => {
                            let chars: Vec<char> = s.chars().collect();
                            resolve_index(i, chars.len())
                                .map(|ui| Value::Str(Rc::from(chars[ui].to_string())))
                                .unwrap_or(Value::None)
                        }
                        (Value::Dict(d), key) => {
                            d.borrow().get(&key).cloned().unwrap_or(Value::None)
                        }
                        (Value::Rec(r), Value::Str(key)) => self
                            .lookup_key_cached(&key)
                            .and_then(|kid| {
                                r.borrow()
                                    .iter()
                                    .find(|(k, _)| *k == kid)
                                    .map(|(_, v)| v.clone())
                            })
                            .unwrap_or(Value::None),
                        _ => Value::None,
                    };
                    self.val_stack.push(val);
                }
                Inst::SetI => {
                    let val = self.val_stack.pop().unwrap();
                    let idx = self.val_stack.pop().unwrap();
                    let col = self.val_stack.pop().unwrap();
                    match (col, idx) {
                        (Value::List(l), Value::Int(i)) => {
                            let mut items = l.borrow_mut();
                            let Some(ui) = resolve_index(i, items.len()) else {
                                unwind_or_err!(Signal::Error(format!(
                                    "list index {i} out of bounds"
                                )));
                            };
                            items[ui] = val.clone();
                            self.val_stack.push(val);
                        }
                        (Value::Dict(d), key) => {
                            d.borrow_mut().set(key, val.clone());
                            self.val_stack.push(val);
                        }
                        (Value::Rec(r), Value::Str(key)) => {
                            let kid = self.module.tables.intern_key(&key);
                            let mut fields = r.borrow_mut();
                            if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| *k == kid) {
                                *slot = val.clone();
                            } else {
                                fields.push((kid, val.clone()));
                            }
                            self.val_stack.push(val);
                        }
                        _ => unwind_or_err!(Signal::Error(
                            "<SET_I> target must be list[int], dict[key], or rec[str]".to_string()
                        )),
                    }
                }
                Inst::Len => {
                    let col = self.val_stack.pop().unwrap();
                    let n = match col {
                        Value::List(l) => l.borrow().len() as i64,
                        Value::Str(s) => s.chars().count() as i64,
                        Value::Rec(r) => r.borrow().len() as i64,
                        Value::Dict(d) => d.borrow().len() as i64,
                        Value::Range(a, b) => (b - a).max(0),
                        _ => unwind_or_err!(Signal::Error(
                            "<LEN> requires collection or string".to_string()
                        )),
                    };
                    self.val_stack.push(Value::Int(n));
                }
                Inst::Has => {
                    let col = self.val_stack.pop().unwrap();
                    let item = self.val_stack.pop().unwrap();
                    let found = match col {
                        Value::List(l) => l.borrow().iter().any(|x| x.structural_eq(&item)),
                        Value::Dict(d) => d.borrow().contains_key(&item),
                        Value::Rec(r) => match item {
                            Value::Str(key) => self
                                .module
                                .tables
                                .lookup_key(&key)
                                .is_some_and(|kid| r.borrow().iter().any(|(k, _)| *k == kid)),
                            _ => false,
                        },
                        Value::Str(s) => match item {
                            Value::Str(sub) => s.contains(sub.as_ref()),
                            _ => false,
                        },
                        Value::Range(a, b) => match item {
                            Value::Int(i) => i >= a && i < b,
                            _ => false,
                        },
                        _ => false,
                    };
                    self.val_stack.push(Value::Bool(found));
                }
                Inst::Push => {
                    let val = self.val_stack.pop().unwrap();
                    let list = self.val_stack.pop().unwrap();
                    match list {
                        Value::List(l) => {
                            l.borrow_mut().push(val);
                            self.val_stack.push(Value::None);
                        }
                        _ => unwind_or_err!(Signal::Error(
                            "<PUSH> requires list operand".to_string()
                        )),
                    }
                }
                Inst::Slice => {
                    let end_v = self.val_stack.pop().unwrap();
                    let start_v = self.val_stack.pop().unwrap();
                    let col = self.val_stack.pop().unwrap();
                    let (start, end) = match (as_i64(&start_v), as_i64(&end_v)) {
                        (Ok(s), Ok(e)) => (s, e),
                        (Err(sig), _) | (_, Err(sig)) => unwind_or_err!(sig),
                    };
                    match col {
                        Value::List(l) => {
                            let items = l.borrow();
                            let len = items.len() as i64;
                            let s = clamp_slice_idx(start, len);
                            let e = clamp_slice_idx(end, len).max(s);
                            self.val_stack
                                .push(Value::List(Rc::new(RefCell::new(items[s..e].to_vec()))));
                        }
                        Value::Str(st) => {
                            let chars: Vec<char> = st.chars().collect();
                            let len = chars.len() as i64;
                            let s = clamp_slice_idx(start, len);
                            let e = clamp_slice_idx(end, len).max(s);
                            let sliced: String = chars[s..e].iter().collect();
                            self.val_stack.push(Value::Str(Rc::from(sliced)));
                        }
                        _ => unwind_or_err!(Signal::Error(
                            "<SLICE> requires list or string".to_string()
                        )),
                    }
                }
                Inst::StrCat(n) => {
                    let start = self.val_stack.len() - *n as usize;
                    let mut out = String::new();
                    for v in self.val_stack.drain(start..) {
                        match &v {
                            Value::Str(s) => out.push_str(s),
                            _ => out.push_str(&v.format_with_tables(&self.module.tables)),
                        }
                    }
                    self.val_stack.push(Value::Str(Rc::from(out)));
                }
                Inst::Say => {
                    let v = self.val_stack.pop().unwrap();
                    let line = v.format_with_tables(&self.module.tables);
                    if self.live_stdout {
                        println!("{line}");
                    }
                    self.stdout.push(line);
                    self.val_stack.push(Value::None);
                }
                Inst::Out => {
                    let v = self.val_stack.pop().unwrap();
                    let line = v.format_with_tables(&self.module.tables);
                    if self.live_stdout {
                        println!("{line}");
                    }
                    self.stdout.push(line);
                    self.val_stack.push(v);
                }
            }
        }
    }

    // =========================================================================
    // Standard Library Intrinsics (#0..=#99)
    // =========================================================================

    /// Run a unary callback across `items`, hoisting closure capture setup and
    /// `Rc::clone(&self.program)` ONCE outside the loop (eliminates per-item capture copies).
    #[inline]
    fn for_each_unary_hoisted<T, F>(
        &mut self,
        target: &Value,
        items: Vec<Value>,
        mut on_item: F,
    ) -> Result<Option<T>, Signal>
    where
        F: FnMut(Value, Value) -> Option<T>,
    {
        if let Value::Closure(cl) = target {
            if cl.arity != 1 {
                return Err(Signal::Error(format!(
                    "closure expects {} args, got 1",
                    cl.arity
                )));
            }
            let prog = Arc::clone(&self.program);
            let param_base = self.param_stack.len();
            let param_len = cl.captured_params.len();
            if param_len > 0 {
                self.param_stack.extend_from_slice(&cl.captured_params);
            }
            let local_base = self.local_stack.len();
            if !cl.captured_locals.is_empty() {
                self.local_stack.extend_from_slice(&cl.captured_locals);
            }
            let local_restore = self.local_stack.len();
            let cid = cl.chunk_id;

            let mut out = Ok(None);
            for item in items {
                self.local_stack.push(Slot::Val(item.clone()));
                match self.exec_chunk_with(
                    &prog,
                    cid,
                    param_base,
                    param_len,
                    local_base,
                    local_restore,
                    false,
                ) {
                    Ok(res) => {
                        if let Some(early) = on_item(item, res) {
                            out = Ok(Some(early));
                            break;
                        }
                    }
                    Err(sig) => {
                        out = Err(sig);
                        break;
                    }
                }
            }
            self.param_stack.truncate(param_base);
            self.local_stack.truncate(local_base);
            return out;
        }
        for item in items {
            let res = self.call_unary(target, item.clone())?;
            if let Some(early) = on_item(item, res) {
                return Ok(Some(early));
            }
        }
        Ok(None)
    }

    fn call_intrinsic_stack(&mut self, id: u16, arg_base: usize, arg_len: usize) -> EvalResult {
        // Higher-order / reentrant intrinsics pop their arguments off `self.val_stack`
        // BEFORE invoking callbacks so nested calls see a clean stack top.
        match id {
            // #16 keep (filter)
            16 => {
                let pred = if arg_len >= 2 {
                    self.val_stack[arg_base + 1].clone()
                } else {
                    Value::None
                };
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let items = collect_iterable(col)?;
                let mut out = Vec::with_capacity(items.len() / 2);
                self.for_each_unary_hoisted(&pred, items, |item, res| -> Option<()> {
                    if res.is_truthy() {
                        out.push(item);
                    }
                    None
                })?;
                return Ok(Value::List(Rc::new(RefCell::new(out))));
            }
            // #17 map
            17 => {
                let func = if arg_len >= 2 {
                    self.val_stack[arg_base + 1].clone()
                } else {
                    Value::None
                };
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let items = collect_iterable(col)?;
                let mut out = Vec::with_capacity(items.len());
                self.for_each_unary_hoisted(&func, items, |_item, res| -> Option<()> {
                    out.push(res);
                    None
                })?;
                return Ok(Value::List(Rc::new(RefCell::new(out))));
            }
            // #18 find
            18 => {
                let pred = if arg_len >= 2 {
                    self.val_stack[arg_base + 1].clone()
                } else {
                    Value::None
                };
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let items = collect_iterable(col)?;
                let found = self.for_each_unary_hoisted(&pred, items, |item, res| {
                    if res.is_truthy() { Some(item) } else { None }
                })?;
                return Ok(found.unwrap_or(Value::None));
            }
            // #19 fold
            19 => {
                let func = if arg_len >= 3 {
                    self.val_stack[arg_base + 2].clone()
                } else {
                    Value::None
                };
                let mut acc = if arg_len >= 2 {
                    std::mem::replace(&mut self.val_stack[arg_base + 1], Value::None)
                } else {
                    Value::None
                };
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let items = collect_iterable(col)?;
                for item in items {
                    acc = self.call_value(func.clone(), vec![acc, item])?;
                }
                return Ok(acc);
            }
            // #20 any
            20 => {
                let pred = if arg_len >= 2 {
                    Some(self.val_stack[arg_base + 1].clone())
                } else {
                    None
                };
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let items = collect_iterable(col)?;
                if let Some(f) = pred {
                    let hit = self.for_each_unary_hoisted(&f, items, |_item, res| {
                        if res.is_truthy() { Some(true) } else { None }
                    })?;
                    return Ok(Value::Bool(hit.unwrap_or(false)));
                }
                return Ok(Value::Bool(items.iter().any(Value::is_truthy)));
            }
            // #21 all
            21 => {
                let pred = if arg_len >= 2 {
                    Some(self.val_stack[arg_base + 1].clone())
                } else {
                    None
                };
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let items = collect_iterable(col)?;
                if let Some(f) = pred {
                    let miss = self.for_each_unary_hoisted(&f, items, |_item, res| {
                        if !res.is_truthy() { Some(false) } else { None }
                    })?;
                    return Ok(Value::Bool(miss.unwrap_or(true)));
                }
                return Ok(Value::Bool(items.iter().all(Value::is_truthy)));
            }
            // #22 sort
            22 => {
                let key_fn = if arg_len >= 2 {
                    Some(self.val_stack[arg_base + 1].clone())
                } else {
                    None
                };
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let mut items = collect_iterable(col)?;
                if let Some(kf) = key_fn {
                    let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(items.len());
                    self.for_each_unary_hoisted(&kf, items, |item, k| -> Option<()> {
                        keyed.push((k, item));
                        None
                    })?;
                    keyed.sort_by(|(a, _), (b, _)| {
                        compare_values(a, b).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    items = keyed.into_iter().map(|(_, v)| v).collect();
                } else {
                    items.sort_by(|a, b| {
                        compare_values(a, b).unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
                return Ok(Value::List(Rc::new(RefCell::new(items))));
            }
            // #23 group (O(1) per item via FxHashMap OrderedDict + hoisted closure!)
            23 => {
                let key_fn = if arg_len >= 2 {
                    self.val_stack[arg_base + 1].clone()
                } else {
                    Value::None
                };
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let items = collect_iterable(col)?;
                let mut groups = OrderedDict::new();
                self.for_each_unary_hoisted(&key_fn, items, |item, k| -> Option<()> {
                    if let Some(Value::List(bucket)) = groups.get(&k) {
                        bucket.borrow_mut().push(item);
                    } else {
                        groups.set(k, Value::List(Rc::new(RefCell::new(vec![item]))));
                    }
                    None
                })?;
                return Ok(Value::Dict(Rc::new(RefCell::new(groups))));
            }
            // #53 http.listen (reentrant via HTTP handler dispatch)
            53 => {
                let (host, port) = {
                    let args = &self.val_stack[arg_base..arg_base + arg_len];
                    match args {
                        [Value::Int(p)] => ("127.0.0.1".to_string(), *p as u16),
                        [Value::Str(h), Value::Int(p)] => (h.to_string(), *p as u16),
                        [_, Value::Int(p)] => ("127.0.0.1".to_string(), *p as u16),
                        [_, Value::Str(h), Value::Int(p)] => (h.to_string(), *p as u16),
                        _ => {
                            self.val_stack.truncate(arg_base);
                            return Err(Signal::Error(
                                "http.listen expects (port) or (host, port)".to_string(),
                            ));
                        }
                    }
                };
                self.val_stack.truncate(arg_base);
                self.serve_http(&host, port)
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e))))?;
                return Ok(Value::None);
            }
            // #80 task.all (structured parallel execution via thread::scope)
            80 => {
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let tasks = collect_iterable(col)?;
                if tasks.is_empty() {
                    return Ok(Value::List(Rc::new(RefCell::new(Vec::new()))));
                }
                if tasks.len() == 1 {
                    let v = self.call_value(tasks.into_iter().next().unwrap(), vec![])?;
                    return Ok(Value::List(Rc::new(RefCell::new(vec![v]))));
                }
                let send_tasks: Option<Vec<SendVal>> = tasks
                    .iter()
                    .map(|t| to_send_val(t, &self.module.tables))
                    .collect();
                let Some(send_tasks) = send_tasks else {
                    // Graceful sequential fallback when a closure captures a mutable <BOX>
                    let mut results = Vec::with_capacity(tasks.len());
                    for task in tasks {
                        results.push(self.call_value(task, vec![])?);
                    }
                    return Ok(Value::List(Rc::new(RefCell::new(results))));
                };
                let cancel = Arc::new(AtomicBool::new(false));
                let program = Arc::clone(&self.program);
                let tables_snap = self.module.tables.clone();
                let live_stdout = self.live_stdout;
                let n = send_tasks.len();

                let outcomes: Vec<(Result<SendVal, SendSignal>, Vec<String>)> =
                    thread::scope(|scope| {
                        let handles: Vec<_> = send_tasks
                            .into_iter()
                            .map(|st| {
                                let prog = Arc::clone(&program);
                                let tbl = tables_snap.clone();
                                let c = Arc::clone(&cancel);
                                scope.spawn(move || {
                                    let mut worker = Vm::new_worker(tbl, prog, Arc::clone(&c), live_stdout);
                                    let task_val = from_send_val(st, &mut worker.module.tables);
                                    let res = match worker.call_value(task_val, vec![]) {
                                        Ok(v) => match to_send_val(&v, &worker.module.tables) {
                                            Some(sv) => Ok(sv),
                                            None => {
                                                c.store(true, Ordering::Release);
                                                Err(SendSignal::Error(
                                                    "task.all result contains non-sendable mutable box".to_string(),
                                                ))
                                            }
                                        },
                                        Err(sig) => {
                                            c.store(true, Ordering::Release);
                                            Err(to_send_signal(sig, &worker.module.tables))
                                        }
                                    };
                                    (res, worker.stdout)
                                })
                            })
                            .collect();
                        let mut out = Vec::with_capacity(n);
                        for h in handles {
                            match h.join() {
                                Ok(pair) => out.push(pair),
                                Err(_) => out.push((
                                    Err(SendSignal::Error("task worker thread panicked".to_string())),
                                    Vec::new(),
                                )),
                            }
                        }
                        out
                    });

                let mut results = Vec::with_capacity(n);
                let mut first_err: Option<Signal> = None;
                for (res, out_lines) in outcomes {
                    self.stdout.extend(out_lines);
                    match res {
                        Ok(sv) => results.push(from_send_val(sv, &mut self.module.tables)),
                        Err(sig) => {
                            if first_err.is_none() {
                                first_err = Some(from_send_signal(sig, &mut self.module.tables));
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                return Ok(Value::List(Rc::new(RefCell::new(results))));
            }
            // #81 task.race (parallel race with structured scope & cooperative cancellation)
            81 => {
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let tasks = collect_iterable(col)?;
                if tasks.is_empty() {
                    return Ok(Value::None);
                }
                if tasks.len() == 1 {
                    return self.call_value(tasks.into_iter().next().unwrap(), vec![]);
                }
                let send_tasks: Option<Vec<SendVal>> = tasks
                    .iter()
                    .map(|t| to_send_val(t, &self.module.tables))
                    .collect();
                let Some(send_tasks) = send_tasks else {
                    return self.call_value(tasks.into_iter().next().unwrap(), vec![]);
                };
                let cancel = Arc::new(AtomicBool::new(false));
                let program = Arc::clone(&self.program);
                let tables_snap = self.module.tables.clone();
                let live_stdout = self.live_stdout;

                let winner: Option<(Result<SendVal, SendSignal>, Vec<String>)> =
                    thread::scope(|scope| {
                        let (tx, rx) = mpsc::channel();
                        for st in send_tasks {
                            let prog = Arc::clone(&program);
                            let tbl = tables_snap.clone();
                            let c = Arc::clone(&cancel);
                            let tx = tx.clone();
                            scope.spawn(move || {
                                let mut worker = Vm::new_worker(tbl, prog, Arc::clone(&c), live_stdout);
                                let task_val = from_send_val(st, &mut worker.module.tables);
                                let res = match worker.call_value(task_val, vec![]) {
                                    Ok(v) => match to_send_val(&v, &worker.module.tables) {
                                        Some(sv) => Ok(sv),
                                        None => Err(SendSignal::Error(
                                            "task.race result contains non-sendable mutable box".to_string(),
                                        )),
                                    },
                                    Err(sig) => Err(to_send_signal(sig, &worker.module.tables)),
                                };
                                // Only signal winner if this task actually completed (not cancelled)
                                if !matches!(res, Err(SendSignal::Cancelled)) {
                                    c.store(true, Ordering::Release);
                                    let _ = tx.send((res, worker.stdout));
                                }
                            });
                        }
                        drop(tx);
                        let first = rx.recv().ok();
                        cancel.store(true, Ordering::Release);
                        first
                    });

                match winner {
                    Some((Ok(sv), out_lines)) => {
                        self.stdout.extend(out_lines);
                        return Ok(from_send_val(sv, &mut self.module.tables));
                    }
                    Some((Err(sig), out_lines)) => {
                        self.stdout.extend(out_lines);
                        return Err(from_send_signal(sig, &mut self.module.tables));
                    }
                    None => return Ok(Value::None),
                }
            }
            _ => {}
        }

        // Non-reentrant intrinsics read `&self.val_stack[arg_base..]` in place with ZERO `Vec` alloc!
        let result: EvalResult = match id {
            // #0 int
            0 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                Ok(match args.first() {
                    Some(Value::Int(i)) => Value::Int(*i),
                    Some(Value::Float(f)) => Value::Int(*f as i64),
                    Some(Value::Bool(b)) => Value::Int(if *b { 1 } else { 0 }),
                    Some(Value::Str(s)) => s.trim().parse::<i64>().map(Value::Int).unwrap_or(Value::None),
                    _ => Value::None,
                })
            }
            // #1 float
            1 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                Ok(match args.first() {
                    Some(Value::Float(f)) => Value::Float(*f),
                    Some(Value::Int(i)) => Value::Float(*i as f64),
                    Some(Value::Str(s)) => s.trim().parse::<f64>().map(Value::Float).unwrap_or(Value::None),
                    _ => Value::None,
                })
            }
            // #2 str (zero-alloc fast path when already Value::Str!)
            2 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    Some(Value::Str(s)) => Ok(Value::Str(Rc::clone(s))),
                    Some(v) => Ok(Value::Str(Rc::from(v.format_with_tables(&self.module.tables)))),
                    None => Ok(Value::Str(Rc::from("none"))),
                }
            }
            // #3 bool
            3 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                Ok(Value::Bool(args.first().is_some_and(Value::is_truthy)))
            }
            // #4 type
            4 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                Ok(Value::TypeRef(
                    args.first().map(Value::type_id).unwrap_or(TYPE_NONE),
                ))
            }
            // #5 abs
            5 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    Some(Value::Int(i)) => Ok(Value::Int(i.abs())),
                    Some(Value::Float(f)) => Ok(Value::Float(f.abs())),
                    _ => Err(Signal::Error("abs expects a number".to_string())),
                }
            }
            // #6 min (borrows list directly, zero clone)
            6 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                if args.len() == 1
                    && let Value::List(l) = &args[0]
                {
                    let items = l.borrow();
                    let mut best = items.first().cloned().unwrap_or(Value::None);
                    let mut err = None;
                    for x in items.iter().skip(1) {
                        match compare_values(x, &best) {
                            Ok(ord) if ord.is_lt() => best = x.clone(),
                            Ok(_) => {}
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(e) = err { Err(e) } else { Ok(best) }
                } else {
                    let mut best = args.first().cloned().unwrap_or(Value::None);
                    let mut err = None;
                    for x in args.iter().skip(1) {
                        match compare_values(x, &best) {
                            Ok(ord) if ord.is_lt() => best = x.clone(),
                            Ok(_) => {}
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(e) = err { Err(e) } else { Ok(best) }
                }
            }
            // #7 max (borrows list directly, zero clone)
            7 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                if args.len() == 1
                    && let Value::List(l) = &args[0]
                {
                    let items = l.borrow();
                    let mut best = items.first().cloned().unwrap_or(Value::None);
                    let mut err = None;
                    for x in items.iter().skip(1) {
                        match compare_values(x, &best) {
                            Ok(ord) if ord.is_gt() => best = x.clone(),
                            Ok(_) => {}
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(e) = err { Err(e) } else { Ok(best) }
                } else {
                    let mut best = args.first().cloned().unwrap_or(Value::None);
                    let mut err = None;
                    for x in args.iter().skip(1) {
                        match compare_values(x, &best) {
                            Ok(ord) if ord.is_gt() => best = x.clone(),
                            Ok(_) => {}
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(e) = err { Err(e) } else { Ok(best) }
                }
            }
            // #8 round
            8 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_f64(args.first().unwrap_or(&Value::Int(0))).map(|f| Value::Int(f.round() as i64))
            }
            // #9 floor
            9 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_f64(args.first().unwrap_or(&Value::Int(0))).map(|f| Value::Int(f.floor() as i64))
            }
            // #10 ceil
            10 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_f64(args.first().unwrap_or(&Value::Int(0))).map(|f| Value::Int(f.ceil() as i64))
            }
            // #11 sqrt
            11 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_f64(args.first().unwrap_or(&Value::Int(0))).map(|f| Value::Float(f.sqrt()))
            }
            // #12 clamp(x, lo, hi)
            12 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let x = args.first().unwrap_or(&Value::Int(0));
                let lo = args.get(1).unwrap_or(&Value::Int(0));
                let hi = args.get(2).unwrap_or(&Value::Int(0));
                match (compare_values(x, lo), compare_values(x, hi)) {
                    (Ok(o), _) if o.is_lt() => Ok(lo.clone()),
                    (_, Ok(o)) if o.is_gt() => Ok(hi.clone()),
                    (Ok(_), Ok(_)) => Ok(x.clone()),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #24 sum (borrows list directly, zero clone!)
            24 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    Some(Value::List(l)) => {
                        let items = l.borrow();
                        sum_slice(&items)
                    }
                    Some(Value::Range(a, b)) => {
                        let n = (*b - *a).max(0);
                        Ok(Value::Int(n * (*a + *b - 1) / 2))
                    }
                    _ => Err(Signal::Error("expected list or range".to_string())),
                }
            }
            // #25 uniq (O(N) via HashSet for primitive values)
            25 => {
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                collect_iterable(col).map(|items| {
                    let mut seen: HashSet<DictKey> = HashSet::with_capacity(items.len());
                    let mut out: Vec<Value> = Vec::new();
                    for item in items {
                        if let Some(dk) = DictKey::from_value(&item) {
                            if seen.insert(dk) {
                                out.push(item);
                            }
                        } else if !out.iter().any(|x| x.structural_eq(&item)) {
                            out.push(item);
                        }
                    }
                    Value::List(Rc::new(RefCell::new(out)))
                })
            }
            // #26 take (borrows list directly!)
            26 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_i64(args.get(1).unwrap_or(&Value::Int(0))).and_then(|n_raw| {
                    let n = n_raw.max(0) as usize;
                    match args.first() {
                        Some(Value::List(l)) => {
                            let items = l.borrow();
                            let k = n.min(items.len());
                            Ok(Value::List(Rc::new(RefCell::new(items[..k].to_vec()))))
                        }
                        Some(other) => {
                            let items = collect_iterable(other.clone())?;
                            Ok(Value::List(Rc::new(RefCell::new(
                                items.into_iter().take(n).collect(),
                            ))))
                        }
                        None => Err(Signal::Error("expected list or range".to_string())),
                    }
                })
            }
            // #27 drop (borrows list directly!)
            27 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_i64(args.get(1).unwrap_or(&Value::Int(0))).and_then(|n_raw| {
                    let n = n_raw.max(0) as usize;
                    match args.first() {
                        Some(Value::List(l)) => {
                            let items = l.borrow();
                            let s = n.min(items.len());
                            Ok(Value::List(Rc::new(RefCell::new(items[s..].to_vec()))))
                        }
                        Some(other) => {
                            let items = collect_iterable(other.clone())?;
                            Ok(Value::List(Rc::new(RefCell::new(
                                items.into_iter().skip(n).collect(),
                            ))))
                        }
                        None => Err(Signal::Error("expected list or range".to_string())),
                    }
                })
            }
            // #28 concat
            28 => {
                let mut out = Vec::new();
                if arg_len == 1 {
                    let col = std::mem::replace(&mut self.val_stack[arg_base], Value::None);
                    collect_iterable(col).map(|outer| {
                        for item in outer {
                            match item {
                                Value::List(l) => out.extend(l.borrow().iter().cloned()),
                                Value::Range(a, b) => out.extend((a..b).map(Value::Int)),
                                other => out.push(other),
                            }
                        }
                        Value::List(Rc::new(RefCell::new(out)))
                    })
                } else {
                    let mut err = None;
                    for i in 0..arg_len {
                        let v = std::mem::replace(&mut self.val_stack[arg_base + i], Value::None);
                        match collect_iterable(v) {
                            Ok(items) => out.extend(items),
                            Err(e) => {
                                err = Some(e);
                                break;
                            }
                        }
                    }
                    if let Some(e) = err {
                        Err(e)
                    } else {
                        Ok(Value::List(Rc::new(RefCell::new(out))))
                    }
                }
            }
            // #29 rev (reverse list or string)
            29 => {
                let v = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                match v {
                    Value::Str(s) => {
                        let rev_s: String = s.chars().rev().collect();
                        Ok(Value::Str(Rc::from(rev_s)))
                    }
                    other => collect_iterable(other).map(|mut items| {
                        items.reverse();
                        Value::List(Rc::new(RefCell::new(items)))
                    }),
                }
            }
            // #30 keys (keys of Dict or Rec)
            30 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    Some(Value::Dict(d)) => {
                        let ks: Vec<Value> = d.borrow().iter().map(|(k, _)| k.clone()).collect();
                        Ok(Value::List(Rc::new(RefCell::new(ks))))
                    }
                    Some(Value::Rec(r)) => {
                        let ks: Vec<Value> = r
                            .borrow()
                            .iter()
                            .filter_map(|(k, _)| {
                                self.module
                                    .tables
                                    .keys
                                    .get(*k as usize)
                                    .map(|s| Value::Str(Rc::from(s.as_str())))
                            })
                            .collect();
                        Ok(Value::List(Rc::new(RefCell::new(ks))))
                    }
                    _ => Err(Signal::Error("keys expects a dict or record".to_string())),
                }
            }
            // #31 vals (values of Dict or Rec)
            31 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    Some(Value::Dict(d)) => {
                        let vs: Vec<Value> = d.borrow().iter().map(|(_, v)| v.clone()).collect();
                        Ok(Value::List(Rc::new(RefCell::new(vs))))
                    }
                    Some(Value::Rec(r)) => {
                        let vs: Vec<Value> = r.borrow().iter().map(|(_, v)| v.clone()).collect();
                        Ok(Value::List(Rc::new(RefCell::new(vs))))
                    }
                    _ => Err(Signal::Error("vals expects a dict or record".to_string())),
                }
            }

            // #32 split
            32 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (as_str(args.first()), as_str(args.get(1))) {
                    (Ok(s), Ok(sep)) => {
                        let parts: Vec<Value> = if sep.is_empty() {
                            s.split_whitespace().map(|p| Value::Str(Rc::from(p))).collect()
                        } else {
                            s.split(sep).map(|p| Value::Str(Rc::from(p))).collect()
                        };
                        Ok(Value::List(Rc::new(RefCell::new(parts))))
                    }
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #33 join
            33 => {
                let sep = as_str(self.val_stack.get(arg_base + 1)).map(str::to_string);
                let col = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                match (collect_iterable(col), sep) {
                    (Ok(items), Ok(sep)) => {
                        let mut out = String::new();
                        for (i, v) in items.iter().enumerate() {
                            if i > 0 {
                                out.push_str(&sep);
                            }
                            match v {
                                Value::Str(s) => out.push_str(s),
                                _ => out.push_str(&v.format_with_tables(&self.module.tables)),
                            }
                        }
                        Ok(Value::Str(Rc::from(out)))
                    }
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #34 trim
            34 => as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                .map(|s| Value::Str(Rc::from(s.trim()))),
            // #35 lower
            35 => as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                .map(|s| Value::Str(Rc::from(s.to_lowercase()))),
            // #36 upper
            36 => as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                .map(|s| Value::Str(Rc::from(s.to_uppercase()))),
            // #37 replace
            37 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (as_str(args.first()), as_str(args.get(1)), as_str(args.get(2))) {
                    (Ok(s), Ok(from), Ok(to)) => Ok(Value::Str(Rc::from(s.replace(from, to)))),
                    (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => Err(e),
                }
            }
            // #38 starts
            38 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (as_str(args.first()), as_str(args.get(1))) {
                    (Ok(s), Ok(prefix)) => Ok(Value::Bool(s.starts_with(prefix))),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #39 ends
            39 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (as_str(args.first()), as_str(args.get(1))) {
                    (Ok(s), Ok(suffix)) => Ok(Value::Bool(s.ends_with(suffix))),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #40 index
            40 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Str(s)), Some(Value::Str(sub))) => {
                        if let Some(byte_idx) = s.find(sub.as_ref()) {
                            let char_idx = s[..byte_idx].chars().count() as i64;
                            Ok(Value::Int(char_idx))
                        } else {
                            Ok(Value::None)
                        }
                    }
                    (Some(Value::List(l)), Some(target)) => Ok(l
                        .borrow()
                        .iter()
                        .position(|x| x.structural_eq(target))
                        .map(|i| Value::Int(i as i64))
                        .unwrap_or(Value::None)),
                    _ => Ok(Value::None),
                }
            }
            // #41 repeat(s, n)
            41 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (
                    as_str(args.first()),
                    as_i64(args.get(1).unwrap_or(&Value::Int(0))),
                ) {
                    (Ok(s), Ok(n)) => Ok(Value::Str(Rc::from(s.repeat(n.max(0) as usize)))),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }

            // #48 http.app
            48 => {
                let k = self.module.tables.intern_key("routes");
                Ok(Value::Rec(Rc::new(RefCell::new(vec![(
                    k,
                    Value::List(Rc::new(RefCell::new(Vec::new()))),
                )]))))
            }
            // #49..=#52 http.get / post / put / del
            49..=52 => {
                let method = match id {
                    49 => "GET",
                    50 => "POST",
                    51 => "PUT",
                    52 => "DELETE",
                    _ => unreachable!(),
                };
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_str(args.first()).map(|path_s| {
                    let path = path_s.to_string();
                    let (schema_type, handler) = if args.len() >= 3 {
                        let st = match &args[1] {
                            Value::TypeRef(tid) => Some(*tid),
                            _ => None,
                        };
                        (st, args[2].clone())
                    } else {
                        (None, args.get(1).cloned().unwrap_or(Value::None))
                    };
                    self.routes.push(RegisteredRoute {
                        method: method.to_string(),
                        path,
                        schema_type,
                        handler,
                    });
                    Value::None
                })
            }
            // #54 http.send
            54 => {
                let status = self
                    .val_stack
                    .get(arg_base)
                    .cloned()
                    .unwrap_or(Value::Int(200));
                let body = if arg_len >= 2 {
                    self.val_stack[arg_base + 1].clone()
                } else {
                    Value::None
                };
                let k_status = self.module.tables.intern_key("status");
                let k_body = self.module.tables.intern_key("body");
                Ok(Value::Rec(Rc::new(RefCell::new(vec![
                    (k_status, status),
                    (k_body, body),
                ]))))
            }
            // #55 http.err
            55 => {
                let status = self
                    .val_stack
                    .get(arg_base)
                    .cloned()
                    .unwrap_or(Value::Int(500));
                let msg = if arg_len >= 2 {
                    self.val_stack[arg_base + 1].clone()
                } else {
                    Value::Str(Rc::from("error"))
                };
                let k_status = self.module.tables.intern_key("status");
                let k_error = self.module.tables.intern_key("error");
                Ok(Value::Rec(Rc::new(RefCell::new(vec![
                    (k_status, status),
                    (k_error, msg),
                ]))))
            }
            // #56 http.fetch(url [, opts]) -> {status, ok, headers, body, json}
            56 => {
                let url = as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                    .map(str::to_string);
                let opts = if arg_len >= 2 {
                    Some(self.val_stack[arg_base + 1].clone())
                } else {
                    None
                };
                match url {
                    Ok(url) => self.exec_http_fetch(&url, opts.as_ref()),
                    Err(e) => Err(e),
                }
            }

            // #64 json.parse
            64 => {
                let raw = as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                    .map(str::to_string);
                match raw {
                    Ok(s) => match parse_json(&s, &mut self.module.tables) {
                        Ok(v) => Ok(v),
                        Err(_) => Ok(Value::None),
                    },
                    Err(e) => Err(e),
                }
            }
            // #65 json.dump
            65 => {
                let v = self.val_stack[arg_base..arg_base + arg_len]
                    .first()
                    .unwrap_or(&Value::None);
                Ok(Value::Str(Rc::from(dump_json(v, &self.module.tables))))
            }
            // #66 fs.read
            66 => as_str(self.val_stack[arg_base..arg_base + arg_len].first()).and_then(|path| {
                std::fs::read_to_string(path)
                    .map(|s| Value::Str(Rc::from(s)))
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string()))))
            }),
            // #67 fs.write
            67 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (as_str(args.first()), as_str(args.get(1))) {
                    (Ok(path), Ok(data)) => std::fs::write(path, data)
                        .map(|()| Value::None)
                        .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string())))),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #68 fs.exists
            68 => as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                .map(|path| Value::Bool(std::path::Path::new(path).exists())),
            // #69 fs.list
            69 => as_str(self.val_stack[arg_base..arg_base + arg_len].first()).and_then(|path| {
                let entries = std::fs::read_dir(path)
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string()))))?;
                let mut out = Vec::new();
                for entry in entries.flatten() {
                    if let Some(name) = entry.file_name().to_str() {
                        out.push(Value::Str(Rc::from(name)));
                    }
                }
                out.sort_by(|a, b| compare_values(a, b).unwrap_or(std::cmp::Ordering::Equal));
                Ok(Value::List(Rc::new(RefCell::new(out))))
            }),
            // #70 env.get
            70 => as_str(self.val_stack[arg_base..arg_base + arg_len].first()).map(|key| {
                std::env::var(key)
                    .map(|v| Value::Str(Rc::from(v)))
                    .unwrap_or(Value::None)
            }),
            // #71 env.args
            71 => {
                let out: Vec<Value> = std::env::args().map(|a| Value::Str(Rc::from(a))).collect();
                Ok(Value::List(Rc::new(RefCell::new(out))))
            }
            // #72 time.now
            72 => {
                let ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as i64;
                Ok(Value::Int(ms))
            }
            // #73 time.sleep
            73 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match as_i64(args.first().unwrap_or(&Value::Int(0))) {
                    Ok(ms) => {
                        let total = ms.max(0) as u64;
                        if let Some(flag) = &self.cancel {
                            let deadline = Instant::now() + Duration::from_millis(total);
                            loop {
                                if flag.load(Ordering::Relaxed) {
                                    break Err(Signal::Cancelled);
                                }
                                let now = Instant::now();
                                if now >= deadline {
                                    break Ok(Value::None);
                                }
                                let rem = deadline.saturating_duration_since(now);
                                thread::sleep(rem.min(Duration::from_millis(5)));
                            }
                        } else {
                            thread::sleep(Duration::from_millis(total));
                            Ok(Value::None)
                        }
                    }
                    Err(e) => Err(e),
                }
            }
            // #74 time.fmt
            74 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_i64(args.first().unwrap_or(&Value::Int(0)))
                    .map(|ms| Value::Str(Rc::from(format!("{ms}ms"))))
            }
            // #96 copy (deep-clone value)
            96 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                Ok(args.first().map(Value::deep_copy).unwrap_or(Value::None))
            }
            // #97 merge (shallow merge two records or two dicts into a new one)
            97 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Rec(a)), Some(Value::Rec(b))) => {
                        let mut fields = a.borrow().clone();
                        for (k, v) in b.borrow().iter() {
                            if let Some((_, slot)) = fields.iter_mut().find(|(fk, _)| fk == k) {
                                *slot = v.clone();
                            } else {
                                fields.push((*k, v.clone()));
                            }
                        }
                        Ok(Value::Rec(Rc::new(RefCell::new(fields))))
                    }
                    (Some(Value::Dict(a)), Some(Value::Dict(b))) => {
                        let mut nd = a.borrow().clone();
                        for (k, v) in b.borrow().iter() {
                            nd.set(k.clone(), v.clone());
                        }
                        Ok(Value::Dict(Rc::new(RefCell::new(nd))))
                    }
                    _ => Err(Signal::Error(
                        "merge expects two records or two dicts".to_string(),
                    )),
                }
            }
            // #98 zip(xs, ys) -> [[x0, y0], ...]
            98 => {
                let x = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                let y = if arg_len >= 2 {
                    std::mem::replace(&mut self.val_stack[arg_base + 1], Value::None)
                } else {
                    Value::None
                };
                match (collect_iterable(x), collect_iterable(y)) {
                    (Ok(xs), Ok(ys)) => {
                        let out: Vec<Value> = xs
                            .into_iter()
                            .zip(ys)
                            .map(|(a, b)| Value::List(Rc::new(RefCell::new(vec![a, b]))))
                            .collect();
                        Ok(Value::List(Rc::new(RefCell::new(out))))
                    }
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #99 enum(xs) -> [{i: idx, val: item}, ...]
            99 => {
                let x = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                collect_iterable(x).map(|xs| {
                    let ki = self.module.tables.intern_key("i");
                    let kv = self.module.tables.intern_key("val");
                    let out: Vec<Value> = xs
                        .into_iter()
                        .enumerate()
                        .map(|(idx, v)| {
                            Value::Rec(Rc::new(RefCell::new(vec![
                                (ki, Value::Int(idx as i64)),
                                (kv, v),
                            ])))
                        })
                        .collect();
                    Value::List(Rc::new(RefCell::new(out)))
                })
            }
            _ => Err(Signal::Error(format!("unimplemented intrinsic #{id}"))),
        };
        self.val_stack.truncate(arg_base);
        result
    }
}

struct HttpJob {
    method: String,
    path: String,
    raw_body: Option<String>,
    reply: mpsc::SyncSender<(i64, String)>,
}

/// Handle one TCP connection on an I/O worker thread (supports HTTP/1.1 keep-alive & close,
/// zero `try_clone()`, zero per-request `BufReader` / `sync_channel` allocations).
fn serve_io_connection(
    mut stream: TcpStream,
    job_tx: &mpsc::Sender<HttpJob>,
    reply_tx: &mpsc::SyncSender<(i64, String)>,
    reply_rx: &mpsc::Receiver<(i64, String)>,
    read_buf: &mut Vec<u8>,
    shutdown: &AtomicBool,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
    read_buf.clear();
    let mut tmp = [0u8; 4096];

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }

        // Read until we have the full HTTP header terminator `\r\n\r\n`
        let mut idle_ticks = 0u32;
        let header_end = loop {
            if let Some(pos) = read_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
            match stream.read(&mut tmp) {
                Ok(0) => return,
                Ok(n) => {
                    read_buf.extend_from_slice(&tmp[..n]);
                    idle_ticks = 0;
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    if shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    idle_ticks += 1;
                    if idle_ticks >= 100 {
                        return;
                    }
                }
                Err(_) => return,
            }
        };

        let head_str = String::from_utf8_lossy(&read_buf[..header_end]);
        let mut lines = head_str.split("\r\n");
        let req_line = lines.next().unwrap_or("");
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("GET").to_string();
        let raw_target = parts.next().unwrap_or("/");
        let version = parts.next().unwrap_or("HTTP/1.1");
        let path = raw_target
            .split_once('?')
            .map(|(p, _)| p)
            .unwrap_or(raw_target)
            .to_string();

        let mut content_length: usize = 0;
        let mut keep_alive = version.ends_with("1.1");
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim();
                let vl = v.trim();
                if kl.eq_ignore_ascii_case("content-length") {
                    content_length = vl.parse().unwrap_or(0);
                } else if kl.eq_ignore_ascii_case("connection") {
                    if vl.eq_ignore_ascii_case("close") {
                        keep_alive = false;
                    } else if vl.eq_ignore_ascii_case("keep-alive") {
                        keep_alive = true;
                    }
                }
            }
        }
        drop(head_str);

        let body_start = header_end + 4;
        let total_req_len = body_start + content_length;
        while read_buf.len() < total_req_len {
            match stream.read(&mut tmp) {
                Ok(0) => return,
                Ok(n) => read_buf.extend_from_slice(&tmp[..n]),
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    if shutdown.load(Ordering::Acquire) {
                        return;
                    }
                }
                Err(_) => return,
            }
        }

        let raw_body = if content_length > 0 {
            Some(String::from_utf8_lossy(&read_buf[body_start..total_req_len]).into_owned())
        } else {
            None
        };
        read_buf.drain(..total_req_len);

        if job_tx
            .send(HttpJob {
                method,
                path,
                raw_body,
                reply: reply_tx.clone(),
            })
            .is_err()
        {
            break;
        }
        let Ok((status_code, json_payload)) = reply_rx.recv() else {
            break;
        };
        let reason = http_status_reason(status_code);
        let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
        let wire = format!(
            "HTTP/1.1 {status_code} {reason}\r\n\
             Content-Type: application/json; charset=utf-8\r\n\
             Content-Length: {}\r\n\
             Connection: {conn_hdr}\r\n\
             \r\n\
             {json_payload}",
            json_payload.len()
        );
        if stream.write_all(wire.as_bytes()).is_err() {
            break;
        }
        if !keep_alive {
            break;
        }
    }
}

/// Skip exactly one prefix AST node starting at `*pos` (used by Tier 2 bytecode lowering).
pub fn skip_node(tokens: &[Token], pos: &mut usize) -> Result<(), String> {
    let tok = *tokens
        .get(*pos)
        .ok_or_else(|| "unexpected EOF while skipping node".to_string())?;
    *pos += 1;

    let Token::Op(op) = tok else {
        return Ok(());
    };

    match op {
        Opcode::None | Opcode::True | Opcode::False | Opcode::Break | Opcode::Cont => Ok(()),
        Opcode::Use | Opcode::Export => {
            *pos += 1;
            Ok(())
        }
        Opcode::Num => {
            let (_, consumed) = decode_num_payload(&tokens[*pos..])?;
            *pos += consumed;
            Ok(())
        }
        Opcode::Ret
        | Opcode::Throw
        | Opcode::Defer
        | Opcode::Say
        | Opcode::Out
        | Opcode::Neg
        | Opcode::Not
        | Opcode::Bnot
        | Opcode::Len => skip_node(tokens, pos),
        Opcode::GetK | Opcode::OptGet => {
            skip_node(tokens, pos)?;
            *pos += 1;
            Ok(())
        }
        Opcode::Set => {
            *pos += 1;
            skip_node(tokens, pos)
        }
        Opcode::SetK => {
            skip_node(tokens, pos)?;
            *pos += 1;
            skip_node(tokens, pos)
        }
        Opcode::Let
        | Opcode::Box
        | Opcode::For
        | Opcode::While
        | Opcode::Try
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Div
        | Opcode::Idiv
        | Opcode::Mod
        | Opcode::Pow
        | Opcode::Eq
        | Opcode::Neq
        | Opcode::Lt
        | Opcode::Lte
        | Opcode::Gt
        | Opcode::Gte
        | Opcode::And
        | Opcode::Or
        | Opcode::Band
        | Opcode::Bor
        | Opcode::Bxor
        | Opcode::Shl
        | Opcode::Shr
        | Opcode::Range
        | Opcode::GetI
        | Opcode::Coalesce
        | Opcode::Has
        | Opcode::Push => {
            skip_node(tokens, pos)?;
            skip_node(tokens, pos)
        }
        Opcode::SetI | Opcode::If | Opcode::Slice => {
            skip_node(tokens, pos)?;
            skip_node(tokens, pos)?;
            skip_node(tokens, pos)
        }
        Opcode::Fn => {
            *pos += 1;
            skip_node(tokens, pos)
        }
        Opcode::Def => {
            *pos += 2;
            skip_node(tokens, pos)
        }
        Opcode::Type => {
            *pos += 1;
            let n = match tokens.get(*pos) {
                Some(&Token::Arity(n)) => {
                    *pos += 1;
                    n as usize
                }
                other => return Err(format!("expected Arity in <TYPE>, got {other:?}")),
            };
            *pos += n * 2;
            Ok(())
        }
        Opcode::Seq | Opcode::StrCat | Opcode::List => {
            let n = match tokens.get(*pos) {
                Some(&Token::Arity(n)) => {
                    *pos += 1;
                    n as usize
                }
                other => return Err(format!("expected Arity in {op}, got {other:?}")),
            };
            for _ in 0..n {
                skip_node(tokens, pos)?;
            }
            Ok(())
        }
        Opcode::Call => {
            skip_node(tokens, pos)?;
            let n = match tokens.get(*pos) {
                Some(&Token::Arity(n)) => {
                    *pos += 1;
                    n as usize
                }
                other => return Err(format!("expected Arity in <CALL>, got {other:?}")),
            };
            for _ in 0..n {
                skip_node(tokens, pos)?;
            }
            Ok(())
        }
        Opcode::Rec => {
            let n = match tokens.get(*pos) {
                Some(&Token::Arity(n)) => {
                    *pos += 1;
                    n as usize
                }
                other => return Err(format!("expected Arity in <REC>, got {other:?}")),
            };
            for _ in 0..n {
                *pos += 1;
                skip_node(tokens, pos)?;
            }
            Ok(())
        }
        Opcode::Dict => {
            let n = match tokens.get(*pos) {
                Some(&Token::Arity(n)) => {
                    *pos += 1;
                    n as usize
                }
                other => return Err(format!("expected Arity in <DICT>, got {other:?}")),
            };
            for _ in 0..n {
                skip_node(tokens, pos)?;
                skip_node(tokens, pos)?;
            }
            Ok(())
        }
        Opcode::Match => {
            skip_node(tokens, pos)?;
            let n = match tokens.get(*pos) {
                Some(&Token::Arity(n)) => {
                    *pos += 1;
                    n as usize
                }
                other => return Err(format!("expected Arity in <MATCH>, got {other:?}")),
            };
            for _ in 0..n {
                skip_node(tokens, pos)?;
                skip_node(tokens, pos)?;
            }
            Ok(())
        }
    }
}

fn value_matches_type(val: &Value, tid: u16, tables: &SidecarTables) -> bool {
    match tid {
        TYPE_ANY => true,
        TYPE_INT => matches!(val, Value::Int(_)),
        TYPE_FLT => matches!(val, Value::Float(_) | Value::Int(_)),
        TYPE_STR => matches!(val, Value::Str(_)),
        TYPE_BOOL => matches!(val, Value::Bool(_)),
        TYPE_NONE => matches!(val, Value::None),
        TYPE_LIST => matches!(val, Value::List(_) | Value::Range(_, _)),
        TYPE_REC => matches!(val, Value::Rec(_)),
        TYPE_DICT => matches!(val, Value::Dict(_)),
        TYPE_FN => matches!(val, Value::FnRef(_) | Value::Closure(_)),
        user_tid => {
            let Some(schema) = tables.type_schema(user_tid) else {
                return false;
            };
            let Value::Rec(rec) = val else {
                return false;
            };
            let fields = rec.borrow();
            schema.fields.iter().all(|&(k, ft)| {
                fields
                    .iter()
                    .find(|(fk, _)| *fk == k)
                    .is_some_and(|(_, fv)| value_matches_type(fv, ft, tables))
            })
        }
    }
}

fn match_route_path(
    template: &str,
    actual: &str,
) -> Option<Vec<(String, String, Option<String>)>> {
    let t_segs: Vec<&str> = template.split('/').filter(|s| !s.is_empty()).collect();
    let a_segs: Vec<&str> = actual.split('/').filter(|s| !s.is_empty()).collect();
    if t_segs.len() != a_segs.len() {
        return None;
    }
    let mut params = Vec::new();
    for (ts, asg) in t_segs.iter().zip(a_segs.iter()) {
        if let Some(rest) = ts.strip_prefix(':') {
            let (name, ty) = match rest.split_once(':') {
                Some((n, t)) => (n.to_string(), Some(t.to_string())),
                None => (rest.to_string(), None),
            };
            params.push((name, (*asg).to_string(), ty));
        } else if ts != asg {
            return None;
        }
    }
    Some(params)
}

fn http_status_reason(code: i64) -> &'static str {
    match code {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        422 => "Unprocessable Entity",
        500 => "Internal Server Error",
        _ => "OK",
    }
}

fn as_i64(v: &Value) -> Result<i64, Signal> {
    match v {
        Value::Int(i) => Ok(*i),
        _ => Err(Signal::Error("expected integer operand".to_string())),
    }
}

fn as_f64(v: &Value) -> Result<f64, Signal> {
    match v {
        Value::Int(i) => Ok(*i as f64),
        Value::Float(f) => Ok(*f),
        _ => Err(Signal::Error("expected numeric operand".to_string())),
    }
}

fn as_str(v: Option<&Value>) -> Result<&str, Signal> {
    match v {
        Some(Value::Str(s)) => Ok(s.as_ref()),
        _ => Err(Signal::Error("expected string argument".to_string())),
    }
}

fn sum_slice(items: &[Value]) -> EvalResult {
    let mut is_float = false;
    let mut int_acc: i64 = 0;
    let mut flt_acc: f64 = 0.0;
    for item in items {
        match item {
            Value::Int(i) => {
                if is_float {
                    flt_acc += *i as f64;
                } else {
                    int_acc += *i;
                }
            }
            Value::Float(f) => {
                if !is_float {
                    flt_acc = int_acc as f64;
                    is_float = true;
                }
                flt_acc += *f;
            }
            _ => return Err(Signal::Error("sum requires numeric elements".to_string())),
        }
    }
    Ok(if is_float {
        Value::Float(flt_acc)
    } else {
        Value::Int(int_acc)
    })
}

fn num_binop(
    a: Value,
    b: Value,
    int_op: fn(i64, i64) -> EvalResult,
    flt_op: fn(f64, f64) -> EvalResult,
) -> EvalResult {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => int_op(x, y),
        (Value::Float(x), Value::Float(y)) => flt_op(x, y),
        (Value::Int(x), Value::Float(y)) => flt_op(x as f64, y),
        (Value::Float(x), Value::Int(y)) => flt_op(x, y as f64),
        _ => Err(Signal::Error(
            "arithmetic operators require numeric operands".to_string(),
        )),
    }
}

fn compare_values(a: &Value, b: &Value) -> Result<std::cmp::Ordering, Signal> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Ok(x.cmp(y)),
        (Value::Float(x), Value::Float(y)) => x
            .partial_cmp(y)
            .ok_or_else(|| Signal::Error("cannot compare NaN".to_string())),
        (Value::Int(x), Value::Float(y)) => (*x as f64)
            .partial_cmp(y)
            .ok_or_else(|| Signal::Error("cannot compare NaN".to_string())),
        (Value::Float(x), Value::Int(y)) => x
            .partial_cmp(&(*y as f64))
            .ok_or_else(|| Signal::Error("cannot compare NaN".to_string())),
        (Value::Str(x), Value::Str(y)) => Ok(x.cmp(y)),
        (Value::Bool(x), Value::Bool(y)) => Ok(x.cmp(y)),
        (Value::None, Value::None) => Ok(std::cmp::Ordering::Equal),
        (Value::None, _) => Ok(std::cmp::Ordering::Less),
        (_, Value::None) => Ok(std::cmp::Ordering::Greater),
        _ => Err(Signal::Error("incomparable value types".to_string())),
    }
}

fn resolve_index(i: i64, len: usize) -> Option<usize> {
    let idx = if i < 0 { len as i64 + i } else { i };
    if idx >= 0 && (idx as usize) < len {
        Some(idx as usize)
    } else {
        None
    }
}

fn clamp_slice_idx(i: i64, len: i64) -> usize {
    let idx = if i < 0 { len + i } else { i };
    idx.clamp(0, len) as usize
}

fn collect_iterable(v: Value) -> Result<Vec<Value>, Signal> {
    match v {
        Value::List(l) => match Rc::try_unwrap(l) {
            Ok(cell) => Ok(cell.into_inner()),
            Err(l) => Ok(l.borrow().clone()),
        },
        Value::Range(a, b) => Ok((a..b).map(Value::Int).collect()),
        Value::Str(s) => Ok(s
            .chars()
            .map(|c| Value::Str(Rc::from(c.to_string())))
            .collect()),
        _ => Err(Signal::Error("expected list or range".to_string())),
    }
}

// =========================================================================
// Minimal Zero-Dependency JSON Parser & Serializer
// =========================================================================

fn dump_json(val: &Value, tables: &SidecarTables) -> String {
    match val {
        Value::None => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => {
            if f.is_finite() {
                format!("{f}")
            } else {
                "null".to_string()
            }
        }
        Value::Str(s) => escape_json_str(s),
        Value::List(l) => {
            let parts: Vec<String> = l.borrow().iter().map(|v| dump_json(v, tables)).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Rec(r) => {
            let parts: Vec<String> = r
                .borrow()
                .iter()
                .map(|(k, v)| {
                    let kn = tables.keys.get(*k as usize).map(String::as_str).unwrap_or("?");
                    format!("{}:{}", escape_json_str(kn), dump_json(v, tables))
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Dict(d) => {
            let parts: Vec<String> = d
                .borrow()
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}:{}",
                        escape_json_str(&k.format_with_tables(tables)),
                        dump_json(v, tables)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        other => escape_json_str(&other.format_with_tables(tables)),
    }
}

fn escape_json_str(s: &str) -> String {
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

fn parse_json(src: &str, tables: &mut SidecarTables) -> Result<Value, String> {
    let mut p = JsonParser {
        bytes: src.as_bytes(),
        pos: 0,
    };
    let val = p.parse_val(tables)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err("trailing data in JSON".to_string());
    }
    Ok(val)
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_val(&mut self, tables: &mut SidecarTables) -> Result<Value, String> {
        self.skip_ws();
        let &b = self.bytes.get(self.pos).ok_or("unexpected EOF in JSON")?;
        match b {
            b'n' if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(Value::None)
            }
            b't' if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(Value::Bool(true))
            }
            b'f' if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(Value::Bool(false))
            }
            b'"' => self.parse_str().map(|s| Value::Str(Rc::from(s))),
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Ok(Value::List(Rc::new(RefCell::new(items))));
                }
                loop {
                    items.push(self.parse_val(tables)?);
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b']') => {
                            self.pos += 1;
                            break;
                        }
                        _ => return Err("expected ',' or ']' in JSON array".to_string()),
                    }
                }
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            b'{' => {
                self.pos += 1;
                let mut fields = Vec::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Ok(Value::Rec(Rc::new(RefCell::new(fields))));
                }
                loop {
                    self.skip_ws();
                    let k = self.parse_str()?;
                    let kid = tables.intern_key(&k);
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return Err("expected ':' in JSON object".to_string());
                    }
                    self.pos += 1;
                    let v = self.parse_val(tables)?;
                    fields.push((kid, v));
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b',') => self.pos += 1,
                        Some(&b'}') => {
                            self.pos += 1;
                            break;
                        }
                        _ => return Err("expected ',' or '}' in JSON object".to_string()),
                    }
                }
                Ok(Value::Rec(Rc::new(RefCell::new(fields))))
            }
            b'-' | b'0'..=b'9' => {
                let start = self.pos;
                if b == b'-' {
                    self.pos += 1;
                }
                let mut is_float = false;
                while let Some(&c) = self.bytes.get(self.pos) {
                    if c.is_ascii_digit() {
                        self.pos += 1;
                    } else if matches!(c, b'.' | b'e' | b'E' | b'+' | b'-') {
                        is_float = true;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| e.to_string())?;
                if is_float {
                    raw.parse::<f64>().map(Value::Float).map_err(|e| e.to_string())
                } else {
                    raw.parse::<i64>().map(Value::Int).map_err(|e| e.to_string())
                }
            }
            _ => Err(format!("unexpected JSON byte `{}`", b as char)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("expected '\"' in JSON string".to_string());
        }
        self.pos += 1;
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| e.to_string())?
                    .to_string();
                self.pos += 1;
                return Ok(s);
            }
            if b == b'\\' {
                break;
            }
            self.pos += 1;
        }
        let mut out = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| e.to_string())?
            .to_string();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.bytes.get(self.pos).ok_or("unterminated JSON escape")?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => out.push(esc as char),
                    }
                }
                b if b < 0x80 => out.push(b as char),
                _ => {
                    let s0 = self.pos - 1;
                    let width = if b & 0xE0 == 0xC0 {
                        2
                    } else if b & 0xF0 == 0xE0 {
                        3
                    } else {
                        4
                    };
                    let end = (s0 + width).min(self.bytes.len());
                    let s = std::str::from_utf8(&self.bytes[s0..end])
                        .map_err(|e| e.to_string())?;
                    out.push_str(s);
                    self.pos = end;
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }
}

// =============================================================================
// Thread-Safe Value Snapshots (for Structured Parallel `task.all` / `task.race`)
// =============================================================================

enum SendVal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<SendVal>),
    Rec(Vec<(String, SendVal)>),
    Dict(Vec<(SendVal, SendVal)>),
    Range(i64, i64),
    FnRef(u16),
    TypeRef(u16),
    Closure {
        chunk_id: u32,
        arity: u8,
        captured_params: Vec<SendVal>,
        captured_locals: Vec<SendVal>,
    },
}

enum SendSignal {
    Throw(SendVal),
    Error(String),
    Cancelled,
}

fn to_send_val(v: &Value, tables: &SidecarTables) -> Option<SendVal> {
    Some(match v {
        Value::None => SendVal::None,
        Value::Bool(b) => SendVal::Bool(*b),
        Value::Int(i) => SendVal::Int(*i),
        Value::Float(f) => SendVal::Float(*f),
        Value::Str(s) => SendVal::Str(s.to_string()),
        Value::Range(a, b) => SendVal::Range(*a, *b),
        Value::FnRef(id) => SendVal::FnRef(*id),
        Value::TypeRef(tid) => SendVal::TypeRef(*tid),
        Value::List(l) => {
            let items = l.borrow();
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                out.push(to_send_val(item, tables)?);
            }
            SendVal::List(out)
        }
        Value::Rec(r) => {
            let fields = r.borrow();
            let mut out = Vec::with_capacity(fields.len());
            for (kid, val) in fields.iter() {
                let kname = tables
                    .keys
                    .get(*kid as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("k{kid}"));
                out.push((kname, to_send_val(val, tables)?));
            }
            SendVal::Rec(out)
        }
        Value::Dict(d) => {
            let borrow = d.borrow();
            let mut out = Vec::with_capacity(borrow.len());
            for (k, val) in borrow.iter() {
                out.push((to_send_val(k, tables)?, to_send_val(val, tables)?));
            }
            SendVal::Dict(out)
        }
        Value::Closure(cl) => {
            let mut c_params = Vec::with_capacity(cl.captured_params.len());
            for p in cl.captured_params.iter() {
                c_params.push(to_send_val(p, tables)?);
            }
            let mut c_locals = Vec::with_capacity(cl.captured_locals.len());
            for slot in &cl.captured_locals {
                match slot {
                    Slot::Val(val) => c_locals.push(to_send_val(val, tables)?),
                    // Mutable `<BOX>` shared with parent scope cannot safely execute concurrently
                    Slot::Boxed(_) => return None,
                }
            }
            SendVal::Closure {
                chunk_id: cl.chunk_id,
                arity: cl.arity,
                captured_params: c_params,
                captured_locals: c_locals,
            }
        }
    })
}

fn from_send_val(sv: SendVal, tables: &mut SidecarTables) -> Value {
    match sv {
        SendVal::None => Value::None,
        SendVal::Bool(b) => Value::Bool(b),
        SendVal::Int(i) => Value::Int(i),
        SendVal::Float(f) => Value::Float(f),
        SendVal::Str(s) => Value::Str(Rc::from(s)),
        SendVal::Range(a, b) => Value::Range(a, b),
        SendVal::FnRef(id) => Value::FnRef(id),
        SendVal::TypeRef(tid) => Value::TypeRef(tid),
        SendVal::List(items) => {
            let out: Vec<Value> = items
                .into_iter()
                .map(|x| from_send_val(x, tables))
                .collect();
            Value::List(Rc::new(RefCell::new(out)))
        }
        SendVal::Rec(fields) => {
            let out: Vec<(u16, Value)> = fields
                .into_iter()
                .map(|(k, v)| {
                    let kid = tables.intern_key(&k);
                    (kid, from_send_val(v, tables))
                })
                .collect();
            Value::Rec(Rc::new(RefCell::new(out)))
        }
        SendVal::Dict(pairs) => {
            let mut d = OrderedDict::with_capacity(pairs.len());
            for (k, v) in pairs {
                d.set(from_send_val(k, tables), from_send_val(v, tables));
            }
            Value::Dict(Rc::new(RefCell::new(d)))
        }
        SendVal::Closure {
            chunk_id,
            arity,
            captured_params,
            captured_locals,
        } => {
            let params: Vec<Value> = captured_params
                .into_iter()
                .map(|p| from_send_val(p, tables))
                .collect();
            let locals: Vec<Slot> = captured_locals
                .into_iter()
                .map(|l| Slot::Val(from_send_val(l, tables)))
                .collect();
            Value::Closure(Rc::new(ClosureObj {
                chunk_id,
                arity,
                captured_params: Rc::from(params),
                captured_locals: locals,
            }))
        }
    }
}

fn to_send_signal(sig: Signal, tables: &SidecarTables) -> SendSignal {
    match sig {
        Signal::Throw(v) => SendSignal::Throw(
            to_send_val(&v, tables).unwrap_or_else(|| SendVal::Str(v.format_with_tables(tables))),
        ),
        Signal::Error(e) => SendSignal::Error(e),
        Signal::Cancelled => SendSignal::Cancelled,
    }
}

fn from_send_signal(sig: SendSignal, tables: &mut SidecarTables) -> Signal {
    match sig {
        SendSignal::Throw(sv) => Signal::Throw(from_send_val(sv, tables)),
        SendSignal::Error(e) => Signal::Error(e),
        SendSignal::Cancelled => Signal::Cancelled,
    }
}

// =============================================================================
// Zero-Dependency HTTP/1.1 Client (`#56 http.fetch`)
// =============================================================================

struct HttpFetchReq {
    method: String,
    url: String,
    headers: Vec<(String, String)>,
    body: Option<Vec<u8>>,
    timeout_ms: u64,
}

struct HttpFetchResp {
    status: i64,
    headers: Vec<(String, String)>,
    body: String,
}

enum HttpFetchErr {
    Failed(String),
    Cancelled,
}

impl Vm {
    fn exec_http_fetch(&mut self, url: &str, opts: Option<&Value>) -> EvalResult {
        let mut method = "GET".to_string();
        let mut headers: Vec<(String, String)> = Vec::new();
        let mut body: Option<Vec<u8>> = None;
        let mut auto_json_ct = false;
        let mut timeout_ms: u64 = 10_000;

        if let Some(opt_val) = opts {
            let get_opt = |name: &str| -> Option<Value> {
                match opt_val {
                    Value::Rec(r) => {
                        let kid = self.module.tables.lookup_key(name)?;
                        r.borrow()
                            .iter()
                            .find(|(k, _)| *k == kid)
                            .map(|(_, v)| v.clone())
                    }
                    Value::Dict(d) => d.borrow().get(&Value::str_val(name)).cloned(),
                    _ => None,
                }
            };

            if let Some(Value::Str(m)) = get_opt("method") {
                method = m.to_ascii_uppercase();
            }
            if let Some(Value::Int(t)) = get_opt("timeout_ms") {
                timeout_ms = t.max(1) as u64;
            }
            if let Some(hdrs) = get_opt("headers") {
                match hdrs {
                    Value::Rec(r) => {
                        for (kid, v) in r.borrow().iter() {
                            if let Some(kname) = self.module.tables.keys.get(*kid as usize) {
                                headers.push((kname.clone(), v.format_with_tables(&self.module.tables)));
                            }
                        }
                    }
                    Value::Dict(d) => {
                        for (k, v) in d.borrow().iter() {
                            headers.push((
                                k.format_with_tables(&self.module.tables),
                                v.format_with_tables(&self.module.tables),
                            ));
                        }
                    }
                    _ => {}
                }
            }
            if let Some(jval) = get_opt("json")
                && !matches!(jval, Value::None)
            {
                body = Some(dump_json(&jval, &self.module.tables).into_bytes());
                auto_json_ct = true;
            } else if let Some(bval) = get_opt("body") {
                match bval {
                    Value::None => {}
                    Value::Str(s) => body = Some(s.as_bytes().to_vec()),
                    other => {
                        body = Some(dump_json(&other, &self.module.tables).into_bytes());
                        auto_json_ct = true;
                    }
                }
            }
        }

        if auto_json_ct
            && !headers
                .iter()
                .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        {
            headers.push(("Content-Type".to_string(), "application/json".to_string()));
        }

        let req = HttpFetchReq {
            method,
            url: url.to_string(),
            headers,
            body,
            timeout_ms,
        };
        let resp = match http_fetch_raw(&req, self.cancel.as_deref()) {
            Ok(r) => r,
            Err(HttpFetchErr::Cancelled) => return Err(Signal::Cancelled),
            Err(HttpFetchErr::Failed(msg)) => {
                return Err(Signal::Throw(Value::Str(Rc::from(msg))));
            }
        };

        let mut hdr_dict = OrderedDict::with_capacity(resp.headers.len());
        for (k, v) in resp.headers {
            hdr_dict.set(Value::Str(Rc::from(k)), Value::Str(Rc::from(v)));
        }
        let parsed_json = if resp.body.trim().is_empty() {
            Value::None
        } else {
            parse_json(&resp.body, &mut self.module.tables).unwrap_or(Value::None)
        };

        let k_status = self.module.tables.intern_key("status");
        let k_ok = self.module.tables.intern_key("ok");
        let k_headers = self.module.tables.intern_key("headers");
        let k_body = self.module.tables.intern_key("body");
        let k_json = self.module.tables.intern_key("json");

        Ok(Value::Rec(Rc::new(RefCell::new(vec![
            (k_status, Value::Int(resp.status)),
            (k_ok, Value::Bool((200..300).contains(&resp.status))),
            (k_headers, Value::Dict(Rc::new(RefCell::new(hdr_dict)))),
            (k_body, Value::Str(Rc::from(resp.body))),
            (k_json, parsed_json),
        ]))))
    }
}

fn parse_http_url(url: &str) -> Result<(String, u16, String, String), String> {
    if url.starts_with("https://") {
        return Err(
            "https:// requires TLS (use http:// or a local TLS proxy in zero-dep std mode)"
                .to_string(),
        );
    }
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("http.fetch requires an `http://` URL, got `{url}`"))?;
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => match rest.find('?') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        },
    };
    let req_target = if path.starts_with('?') {
        format!("/{path}")
    } else {
        path.to_string()
    };
    let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
        let close = after_bracket
            .find(']')
            .ok_or_else(|| format!("invalid IPv6 host in URL `{url}`"))?;
        let h = &after_bracket[..close];
        let rem = &after_bracket[close + 1..];
        let p = if let Some(ps) = rem.strip_prefix(':') {
            ps.parse::<u16>()
                .map_err(|_| format!("invalid port in URL `{url}`"))?
        } else {
            80
        };
        (h.to_string(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps
            .parse::<u16>()
            .map_err(|_| format!("invalid port in URL `{url}`"))?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), 80)
    };
    if host.is_empty() {
        return Err(format!("missing host in URL `{url}`"));
    }
    Ok((host, port, authority.to_string(), req_target))
}

fn decode_chunked_body(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let crlf = raw[pos..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "malformed chunked HTTP response".to_string())?;
        let line = std::str::from_utf8(&raw[pos..pos + crlf])
            .map_err(|e| format!("invalid chunk header: {e}"))?;
        let size_hex = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid chunk size `{size_hex}`"))?;
        pos += crlf + 2;
        if size == 0 {
            break;
        }
        if pos + size > raw.len() {
            return Err("truncated chunked HTTP response".to_string());
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size;
        if raw.get(pos..pos + 2) == Some(b"\r\n") {
            pos += 2;
        }
    }
    Ok(out)
}

fn http_fetch_raw(req: &HttpFetchReq, cancel: Option<&AtomicBool>) -> Result<HttpFetchResp, HttpFetchErr> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(HttpFetchErr::Cancelled);
    }
    let (host, port, authority, target) =
        parse_http_url(&req.url).map_err(HttpFetchErr::Failed)?;
    let deadline = Instant::now() + Duration::from_millis(req.timeout_ms);

    let addrs: Vec<_> = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| HttpFetchErr::Failed(format!("DNS resolve `{host}:{port}` failed: {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(HttpFetchErr::Failed(format!(
            "no addresses found for `{host}:{port}`"
        )));
    }

    let mut stream = None;
    let mut last_err = String::new();
    for addr in addrs {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(HttpFetchErr::Cancelled);
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(HttpFetchErr::Failed("http.fetch timed out connecting".to_string()));
        }
        match TcpStream::connect_timeout(&addr, rem) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    let mut stream = stream.ok_or_else(|| {
        HttpFetchErr::Failed(format!("http.fetch connect `{host}:{port}` failed: {last_err}"))
    })?;
    let _ = stream.set_nodelay(true);

    let rem_write = deadline.saturating_duration_since(Instant::now());
    let _ = stream.set_write_timeout(Some(rem_write.max(Duration::from_millis(1))));

    // Build HTTP/1.1 request wire bytes
    let mut wire = Vec::with_capacity(256 + req.body.as_ref().map_or(0, Vec::len));
    wire.extend_from_slice(format!("{} {} HTTP/1.1\r\n", req.method, target).as_bytes());
    let has_hdr = |name: &str| req.headers.iter().any(|(k, _)| k.eq_ignore_ascii_case(name));
    if !has_hdr("host") {
        wire.extend_from_slice(format!("Host: {authority}\r\n").as_bytes());
    }
    if !has_hdr("user-agent") {
        wire.extend_from_slice(b"User-Agent: prefix-compiler/0.1\r\n");
    }
    if !has_hdr("connection") {
        wire.extend_from_slice(b"Connection: close\r\n");
    }
    for (k, v) in &req.headers {
        wire.extend_from_slice(format!("{k}: {v}\r\n").as_bytes());
    }
    if let Some(body) = &req.body {
        if !has_hdr("content-length") {
            wire.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
        }
        wire.extend_from_slice(b"\r\n");
        wire.extend_from_slice(body);
    } else {
        if matches!(req.method.as_str(), "POST" | "PUT" | "PATCH") && !has_hdr("content-length") {
            wire.extend_from_slice(b"Content-Length: 0\r\n");
        }
        wire.extend_from_slice(b"\r\n");
    }

    stream
        .write_all(&wire)
        .map_err(|e| HttpFetchErr::Failed(format!("http.fetch write failed: {e}")))?;

    // Read response with cooperative cancel polling
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(HttpFetchErr::Cancelled);
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(HttpFetchErr::Failed("http.fetch timed out reading headers".to_string()));
        }
        let slice = if cancel.is_some() {
            rem.min(Duration::from_millis(20))
        } else {
            rem
        };
        let _ = stream.set_read_timeout(Some(slice.max(Duration::from_millis(1))));
        match stream.read(&mut tmp) {
            Ok(0) => {
                return Err(HttpFetchErr::Failed(
                    "http.fetch unexpected EOF before headers".to_string(),
                ));
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue;
            }
            Err(e) => return Err(HttpFetchErr::Failed(format!("http.fetch read failed: {e}"))),
        }
    };

    let head_str = String::from_utf8_lossy(&buf[..header_end]);
    let mut lines = head_str.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status: i64 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| {
            HttpFetchErr::Failed(format!("invalid HTTP status line `{status_line}`"))
        })?;

    let mut headers: Vec<(String, String)> = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim().to_string();
            if kl == "content-length" {
                content_length = vl.parse().ok();
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                is_chunked = true;
            }
            headers.push((kl, vl));
        }
    }
    drop(head_str);

    let body_start = header_end + 4;
    let no_body = req.method == "HEAD" || status == 204 || status == 304 || (100..200).contains(&status);
    let body_bytes = if no_body {
        Vec::new()
    } else if let Some(cl) = content_length {
        let total = body_start + cl;
        while buf.len() < total {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(HttpFetchErr::Cancelled);
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(HttpFetchErr::Failed("http.fetch timed out reading body".to_string()));
            }
            let slice = if cancel.is_some() {
                rem.min(Duration::from_millis(20))
            } else {
                rem
            };
            let _ = stream.set_read_timeout(Some(slice.max(Duration::from_millis(1))));
            match stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    continue;
                }
                Err(e) => {
                    return Err(HttpFetchErr::Failed(format!("http.fetch body read failed: {e}")));
                }
            }
        }
        let end = total.min(buf.len());
        buf[body_start..end].to_vec()
    } else {
        // Chunked or Connection: close -> read until EOF or chunk terminator
        loop {
            if is_chunked && buf[body_start..].windows(5).any(|w| w == b"0\r\n\r\n") {
                break;
            }
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(HttpFetchErr::Cancelled);
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(HttpFetchErr::Failed("http.fetch timed out reading body".to_string()));
            }
            let slice = if cancel.is_some() {
                rem.min(Duration::from_millis(20))
            } else {
                rem
            };
            let _ = stream.set_read_timeout(Some(slice.max(Duration::from_millis(1))));
            match stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    continue;
                }
                Err(e) => {
                    return Err(HttpFetchErr::Failed(format!("http.fetch body read failed: {e}")));
                }
            }
        }
        if is_chunked {
            decode_chunked_body(&buf[body_start..]).map_err(HttpFetchErr::Failed)?
        } else {
            buf[body_start..].to_vec()
        }
    };

    Ok(HttpFetchResp {
        status,
        headers,
        body: String::from_utf8_lossy(&body_bytes).into_owned(),
    })
}

