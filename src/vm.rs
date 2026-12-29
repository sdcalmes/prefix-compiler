//! Tier 2 Flat Linear Bytecode VM with O(1) HashMap-backed OrderedDict,
//! all 64 core opcodes, #0..=#99 stdlib intrinsics, and concurrent HTTP/1.1 I/O workers.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::io::{BufRead, Cursor, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::bytecode::{BytecodeProgram, Inst, Pat, lower_module};
use crate::intrinsics::{
    TYPE_ANY, TYPE_ATOM, TYPE_BOOL, TYPE_BYTES, TYPE_CHAN, TYPE_DB, TYPE_DICT, TYPE_FLT, TYPE_FN,
    TYPE_INT, TYPE_LIST, TYPE_NONE, TYPE_REC, TYPE_REGEX, TYPE_SET, TYPE_STR,
};
use crate::ir::{CompiledModule, SidecarTables, Span, Token, decode_num_payload};
use crate::net_native::{NetErr, SharedTcpListener, SharedTcpStream, tcp_connect};
use crate::opcode::Opcode;
use crate::regex_engine::{CompiledRegex, RegexMatch};
#[cfg(feature = "sqlite")]
use crate::sqlite_native::{DbParams, DbVal, SharedDb};
#[cfg(not(feature = "sqlite"))]
#[derive(Debug, Clone)]
pub struct SharedDb;
#[cfg(not(feature = "sqlite"))]
impl SharedDb {
    fn ptr_eq(&self, _other: &Self) -> bool {
        true
    }
}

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

#[cfg(debug_assertions)]
const MAX_CALL_DEPTH: usize = 40;
#[cfg(not(debug_assertions))]
const MAX_CALL_DEPTH: usize = 256;
const MAX_JSON_DEPTH: usize = 128;
const MAX_STRUCT_DEPTH: usize = 64;
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;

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

    /// Locate an existing non-primitive (`!Str && !Int`) key using shared borrows only,
    /// avoiding `RefCell` double-borrow panics when a dict is indexed by itself (`d[d] = v`).
    pub fn find_non_primitive_index(&self, key: &Value) -> Option<usize> {
        self.entries.iter().position(|(k, _)| k.structural_eq(key))
    }

    /// Update an entry at a pre-located index or push a new non-primitive key without invoking `structural_eq`.
    pub fn set_non_primitive_at(&mut self, existing: Option<usize>, key: Value, val: Value) {
        if let Some(idx) = existing
            && idx < self.entries.len()
        {
            self.entries[idx].1 = val;
        } else {
            self.entries.push((key, val));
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

    pub fn remove_at(&mut self, idx: usize) -> Option<Value> {
        if idx >= self.entries.len() {
            return None;
        }
        let (_, removed) = self.entries.remove(idx);
        self.rebuild_indices();
        Some(removed)
    }

    pub fn find_index(&self, key: &Value) -> Option<usize> {
        match key {
            Value::Str(s) => self.str_index.get(s.as_ref()).copied(),
            Value::Int(n) => self.int_index.get(n).copied(),
            _ => self.entries.iter().position(|(k, _)| k.structural_eq(key)),
        }
    }

    fn rebuild_indices(&mut self) {
        self.str_index.clear();
        self.int_index.clear();
        for (i, (k, _)) in self.entries.iter().enumerate() {
            match k {
                Value::Str(s) => {
                    self.str_index.insert(Rc::clone(s), i);
                }
                Value::Int(n) => {
                    self.int_index.insert(*n, i);
                }
                _ => {}
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &(Value, Value)> {
        self.entries.iter()
    }
}

/// Insertion-ordered hash set with zero-allocation O(1) lookups for `str` and `int` elements.
#[derive(Debug, Clone, Default)]
pub struct OrderedSet {
    items: Vec<Value>,
    str_index: FxHashMap<Rc<str>, usize>,
    int_index: FxHashMap<i64, usize>,
}

impl OrderedSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            str_index: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
            int_index: FxHashMap::default(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    pub fn contains(&self, val: &Value) -> bool {
        match val {
            Value::Str(s) => self.str_index.contains_key(s.as_ref()),
            Value::Int(n) => self.int_index.contains_key(n),
            _ => self.items.iter().any(|x| x.structural_eq(val)),
        }
    }

    pub fn find_non_primitive_index(&self, val: &Value) -> Option<usize> {
        self.items.iter().position(|x| x.structural_eq(val))
    }

    pub fn insert_non_primitive(&mut self, existing: Option<usize>, val: Value) -> bool {
        if existing.is_some() {
            false
        } else {
            self.items.push(val);
            true
        }
    }

    pub fn insert(&mut self, val: Value) -> bool {
        match &val {
            Value::Str(s) => {
                if self.str_index.contains_key(s.as_ref()) {
                    false
                } else {
                    let idx = self.items.len();
                    let s_clone = Rc::clone(s);
                    self.items.push(val);
                    self.str_index.insert(s_clone, idx);
                    true
                }
            }
            Value::Int(n) => {
                let n = *n;
                if self.int_index.contains_key(&n) {
                    false
                } else {
                    let idx = self.items.len();
                    self.items.push(val);
                    self.int_index.insert(n, idx);
                    true
                }
            }
            _ => {
                if self.items.iter().any(|x| x.structural_eq(&val)) {
                    false
                } else {
                    self.items.push(val);
                    true
                }
            }
        }
    }

    pub fn find_index(&self, val: &Value) -> Option<usize> {
        match val {
            Value::Str(s) => self.str_index.get(s.as_ref()).copied(),
            Value::Int(n) => self.int_index.get(n).copied(),
            _ => self.items.iter().position(|x| x.structural_eq(val)),
        }
    }

    pub fn remove_at(&mut self, idx: usize) -> Option<Value> {
        if idx >= self.items.len() {
            return None;
        }
        let removed = self.items.remove(idx);
        self.rebuild_indices();
        Some(removed)
    }

    fn rebuild_indices(&mut self) {
        self.str_index.clear();
        self.int_index.clear();
        for (i, v) in self.items.iter().enumerate() {
            match v {
                Value::Str(s) => {
                    self.str_index.insert(Rc::clone(s), i);
                }
                Value::Int(n) => {
                    self.int_index.insert(*n, i);
                }
                _ => {}
            }
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = &Value> {
        self.items.iter()
    }
}

// =============================================================================
// Thread-Safe Shared Concurrency Handles (`chan` T:12, `atom` T:13)
// =============================================================================

struct ChanState {
    queue: VecDeque<SendVal>,
    cap: Option<usize>,
    closed: bool,
}

#[derive(Clone)]
pub struct SharedChan {
    inner: Arc<(Mutex<ChanState>, Condvar)>,
}

impl fmt::Debug for SharedChan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SharedChan")
    }
}

impl SharedChan {
    fn new(cap: Option<usize>) -> Self {
        Self {
            inner: Arc::new((
                Mutex::new(ChanState {
                    queue: VecDeque::new(),
                    cap,
                    closed: false,
                }),
                Condvar::new(),
            )),
        }
    }

    fn len(&self) -> usize {
        self.inner.0.lock().unwrap().queue.len()
    }

    fn close(&self) {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        st.closed = true;
        cvar.notify_all();
    }

    /// Send a value into the channel, respecting bounded capacity and cooperative cancellation.
    /// Returns `Ok(true)` if sent, `Ok(false)` if channel is closed, `Err(Signal::Cancelled)` if cancelled.
    fn send(&self, val: SendVal, cancel: Option<&AtomicBool>) -> Result<bool, Signal> {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Signal::Cancelled);
            }
            if st.closed {
                return Ok(false);
            }
            if st.cap.is_none_or(|cap| st.queue.len() < cap) {
                st.queue.push_back(val);
                cvar.notify_one();
                return Ok(true);
            }
            if cancel.is_some() {
                let (guard, _) = cvar.wait_timeout(st, Duration::from_millis(5)).unwrap();
                st = guard;
            } else {
                st = cvar.wait(st).unwrap();
            }
        }
    }

    /// Receive a value from the channel, with optional timeout (ms) and cooperative cancellation.
    /// Returns `Ok(Some(v))` on receive, `Ok(None)` on close/timeout, `Err(Signal::Cancelled)` if cancelled.
    fn recv(
        &self,
        timeout_ms: Option<u64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<SendVal>, Signal> {
        let (lock, cvar) = &*self.inner;
        let deadline = timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms));
        let mut st = lock.lock().unwrap();
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Signal::Cancelled);
            }
            if let Some(v) = st.queue.pop_front() {
                cvar.notify_one();
                return Ok(Some(v));
            }
            if st.closed {
                return Ok(None);
            }
            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl {
                    return Ok(None);
                }
                let rem = dl.saturating_duration_since(now);
                let wait = if cancel.is_some() {
                    rem.min(Duration::from_millis(5))
                } else {
                    rem
                };
                let (guard, _) = cvar.wait_timeout(st, wait).unwrap();
                st = guard;
            } else if cancel.is_some() {
                let (guard, _) = cvar.wait_timeout(st, Duration::from_millis(5)).unwrap();
                st = guard;
            } else {
                st = cvar.wait(st).unwrap();
            }
        }
    }
}

#[derive(Clone)]
pub struct SharedAtom {
    inner: Arc<Mutex<SendVal>>,
}

impl fmt::Debug for SharedAtom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SharedAtom")
    }
}

impl SharedAtom {
    fn new(val: SendVal) -> Self {
        Self {
            inner: Arc::new(Mutex::new(val)),
        }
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

#[derive(Clone)]
pub struct SharedHttpServer {
    inner: Arc<HttpServerInner>,
}

struct HttpServerInner {
    local_addr: std::net::SocketAddr,
    shutdown: Arc<AtomicBool>,
    threads: Mutex<Vec<thread::JoinHandle<()>>>,
    closed: AtomicBool,
}

impl std::fmt::Debug for SharedHttpServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HttpServer({})", self.inner.local_addr)
    }
}

impl SharedHttpServer {
    fn new(
        local_addr: std::net::SocketAddr,
        shutdown: Arc<AtomicBool>,
        threads: Vec<thread::JoinHandle<()>>,
    ) -> Self {
        Self {
            inner: Arc::new(HttpServerInner {
                local_addr,
                shutdown,
                threads: Mutex::new(threads),
                closed: AtomicBool::new(false),
            }),
        }
    }

    pub fn close(&self) {
        self.inner.close_inner();
    }
}

impl HttpServerInner {
    fn close_inner(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        self.shutdown.store(true, Ordering::Release);
        let wake_addr = if self.local_addr.ip().is_unspecified() {
            if self.local_addr.is_ipv6() {
                std::net::SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], self.local_addr.port()))
            } else {
                std::net::SocketAddr::from(([127, 0, 0, 1], self.local_addr.port()))
            }
        } else {
            self.local_addr
        };
        let _ = TcpStream::connect(wake_addr);
        let handles: Vec<_> = {
            let mut guard = self.threads.lock().unwrap();
            std::mem::take(&mut *guard)
        };
        let cur = thread::current().id();
        for h in handles {
            if h.thread().id() != cur {
                let _ = h.join();
            }
        }
    }
}

impl Drop for HttpServerInner {
    fn drop(&mut self) {
        self.close_inner();
    }
}

#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    Bytes(Rc<RefCell<Vec<u8>>>),
    List(Rc<RefCell<Vec<Value>>>),
    Rec(Rc<RefCell<Vec<(u16, Value)>>>),
    Dict(Rc<RefCell<OrderedDict>>),
    Set(Rc<RefCell<OrderedSet>>),
    Chan(SharedChan),
    Atom(SharedAtom),
    TcpStream(SharedTcpStream),
    TcpListener(SharedTcpListener),
    Regex(Arc<CompiledRegex>),
    Db(SharedDb),
    Range(i64, i64),
    FnRef(u16),
    Closure(Rc<ClosureObj>),
    HttpNext(u64, usize),
    HttpServerClose(SharedHttpServer),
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
            Value::Bytes(b) => !b.borrow().is_empty(),
            Value::List(l) => !l.borrow().is_empty(),
            Value::Rec(r) => !r.borrow().is_empty(),
            Value::Dict(d) => !d.borrow().is_empty(),
            Value::Set(s) => !s.borrow().is_empty(),
            Value::Range(a, b) => a < b,
            Value::Chan(_)
            | Value::Atom(_)
            | Value::TcpStream(_)
            | Value::TcpListener(_)
            | Value::Regex(_)
            | Value::Db(_)
            | Value::FnRef(_)
            | Value::Closure(_)
            | Value::HttpNext(_, _)
            | Value::HttpServerClose(_)
            | Value::TypeRef(_) => true,
        }
    }

    pub fn type_id(&self) -> u16 {
        match self {
            Value::Int(_) => TYPE_INT,
            Value::Float(_) => TYPE_FLT,
            Value::Str(_) => TYPE_STR,
            Value::Bool(_) => TYPE_BOOL,
            Value::None => TYPE_NONE,
            Value::Bytes(_) => TYPE_BYTES,
            Value::List(_) | Value::Range(_, _) => TYPE_LIST,
            Value::Rec(_) => TYPE_REC,
            Value::Dict(_) => TYPE_DICT,
            Value::Set(_) => TYPE_SET,
            Value::Chan(_) => TYPE_CHAN,
            Value::Atom(_) => TYPE_ATOM,
            Value::Regex(_) => TYPE_REGEX,
            Value::Db(_) => TYPE_DB,
            Value::FnRef(_)
            | Value::Closure(_)
            | Value::HttpNext(_, _)
            | Value::HttpServerClose(_) => TYPE_FN,
            Value::TcpStream(_) | Value::TcpListener(_) | Value::TypeRef(_) => TYPE_ANY,
        }
    }

    pub fn deep_copy(&self) -> Value {
        let mut seen: HashMap<usize, Value> = HashMap::new();
        self.deep_copy_inner(&mut seen, 0)
    }

    fn deep_copy_inner(&self, seen: &mut HashMap<usize, Value>, depth: usize) -> Value {
        if depth >= MAX_STRUCT_DEPTH {
            return self.clone();
        }
        match self {
            Value::Bytes(b) => Value::Bytes(Rc::new(RefCell::new(b.borrow().clone()))),
            Value::List(l) => {
                let ptr = Rc::as_ptr(l) as usize;
                if let Some(existing) = seen.get(&ptr) {
                    return existing.clone();
                }
                let src = l.borrow();
                let new_rc = Rc::new(RefCell::new(Vec::with_capacity(src.len())));
                let new_val = Value::List(Rc::clone(&new_rc));
                seen.insert(ptr, new_val.clone());
                let cloned: Vec<Value> = src
                    .iter()
                    .map(|v| v.deep_copy_inner(seen, depth + 1))
                    .collect();
                *new_rc.borrow_mut() = cloned;
                new_val
            }
            Value::Rec(r) => {
                let ptr = Rc::as_ptr(r) as usize;
                if let Some(existing) = seen.get(&ptr) {
                    return existing.clone();
                }
                let src = r.borrow();
                let new_rc = Rc::new(RefCell::new(Vec::with_capacity(src.len())));
                let new_val = Value::Rec(Rc::clone(&new_rc));
                seen.insert(ptr, new_val.clone());
                let cloned: Vec<(u16, Value)> = src
                    .iter()
                    .map(|(k, v)| (*k, v.deep_copy_inner(seen, depth + 1)))
                    .collect();
                *new_rc.borrow_mut() = cloned;
                new_val
            }
            Value::Dict(d) => {
                let ptr = Rc::as_ptr(d) as usize;
                if let Some(existing) = seen.get(&ptr) {
                    return existing.clone();
                }
                let src = d.borrow();
                let new_rc = Rc::new(RefCell::new(OrderedDict::with_capacity(src.len())));
                let new_val = Value::Dict(Rc::clone(&new_rc));
                seen.insert(ptr, new_val.clone());
                let mut pairs = Vec::with_capacity(src.len());
                for (k, v) in src.iter() {
                    pairs.push((
                        k.deep_copy_inner(seen, depth + 1),
                        v.deep_copy_inner(seen, depth + 1),
                    ));
                }
                let mut nd = new_rc.borrow_mut();
                for (k, v) in pairs {
                    nd.set(k, v);
                }
                drop(nd);
                new_val
            }
            Value::Set(s) => {
                let ptr = Rc::as_ptr(s) as usize;
                if let Some(existing) = seen.get(&ptr) {
                    return existing.clone();
                }
                let src = s.borrow();
                let new_rc = Rc::new(RefCell::new(OrderedSet::with_capacity(src.len())));
                let new_val = Value::Set(Rc::clone(&new_rc));
                seen.insert(ptr, new_val.clone());
                let items: Vec<Value> = src
                    .iter()
                    .map(|v| v.deep_copy_inner(seen, depth + 1))
                    .collect();
                let mut ns = new_rc.borrow_mut();
                for v in items {
                    ns.insert(v);
                }
                drop(ns);
                new_val
            }
            other => other.clone(),
        }
    }

    pub fn structural_eq(&self, other: &Value) -> bool {
        let mut seen: Vec<(usize, usize)> = Vec::new();
        self.structural_eq_inner(other, &mut seen, 0)
    }

    fn structural_eq_inner(
        &self,
        other: &Value,
        seen: &mut Vec<(usize, usize)>,
        depth: usize,
    ) -> bool {
        if depth >= MAX_STRUCT_DEPTH {
            return false;
        }
        match (self, other) {
            (Value::None, Value::None) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Int(a), Value::Float(b)) => (*a as f64) == *b,
            (Value::Float(a), Value::Int(b)) => *a == (*b as f64),
            (Value::Str(a), Value::Str(b)) => Rc::ptr_eq(a, b) || a == b,
            (Value::Bytes(a), Value::Bytes(b)) => Rc::ptr_eq(a, b) || *a.borrow() == *b.borrow(),
            (Value::Chan(a), Value::Chan(b)) => Arc::ptr_eq(&a.inner, &b.inner),
            (Value::Atom(a), Value::Atom(b)) => Arc::ptr_eq(&a.inner, &b.inner),
            (Value::TcpStream(a), Value::TcpStream(b)) => a.ptr_eq(b),
            (Value::TcpListener(a), Value::TcpListener(b)) => a.ptr_eq(b),
            (Value::Regex(a), Value::Regex(b)) => a.pattern == b.pattern,
            (Value::Db(a), Value::Db(b)) => a.ptr_eq(b),
            (Value::Range(a1, b1), Value::Range(a2, b2)) => a1 == a2 && b1 == b2,
            (Value::FnRef(a), Value::FnRef(b)) => a == b,
            (Value::TypeRef(a), Value::TypeRef(b)) => a == b,
            (Value::List(a), Value::List(b)) => {
                if Rc::ptr_eq(a, b) {
                    return true;
                }
                let pair = (Rc::as_ptr(a) as usize, Rc::as_ptr(b) as usize);
                if seen.contains(&pair) {
                    return true;
                }
                seen.push(pair);
                let a = a.borrow();
                let b = b.borrow();
                let eq = a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(x, y)| x.structural_eq_inner(y, seen, depth + 1));
                seen.pop();
                eq
            }
            (Value::Rec(a), Value::Rec(b)) => {
                if Rc::ptr_eq(a, b) {
                    return true;
                }
                let pair = (Rc::as_ptr(a) as usize, Rc::as_ptr(b) as usize);
                if seen.contains(&pair) {
                    return true;
                }
                seen.push(pair);
                let a = a.borrow();
                let b = b.borrow();
                let eq = if a.len() != b.len() {
                    false
                } else {
                    a.iter().all(|(k, v)| {
                        b.iter()
                            .find(|(k2, _)| k2 == k)
                            .is_some_and(|(_, v2)| v.structural_eq_inner(v2, seen, depth + 1))
                    })
                };
                seen.pop();
                eq
            }
            (Value::Dict(a), Value::Dict(b)) => {
                if Rc::ptr_eq(a, b) {
                    return true;
                }
                let pair = (Rc::as_ptr(a) as usize, Rc::as_ptr(b) as usize);
                if seen.contains(&pair) {
                    return true;
                }
                seen.push(pair);
                let a = a.borrow();
                let b = b.borrow();
                let eq = if a.len() != b.len() {
                    false
                } else {
                    a.iter().all(|(k, v)| {
                        let b_val = match k {
                            Value::Str(s) => b.str_index.get(s.as_ref()).map(|&i| &b.entries[i].1),
                            Value::Int(n) => b.int_index.get(n).map(|&i| &b.entries[i].1),
                            _ => b
                                .entries
                                .iter()
                                .find(|(k2, _)| k2.structural_eq_inner(k, seen, depth + 1))
                                .map(|(_, v2)| v2),
                        };
                        b_val.is_some_and(|v2| v.structural_eq_inner(v2, seen, depth + 1))
                    })
                };
                seen.pop();
                eq
            }
            (Value::Set(a), Value::Set(b)) => {
                if Rc::ptr_eq(a, b) {
                    return true;
                }
                let pair = (Rc::as_ptr(a) as usize, Rc::as_ptr(b) as usize);
                if seen.contains(&pair) {
                    return true;
                }
                seen.push(pair);
                let a = a.borrow();
                let b = b.borrow();
                let eq = if a.len() != b.len() {
                    false
                } else {
                    a.iter().all(|v| match v {
                        Value::Str(s) => b.str_index.contains_key(s.as_ref()),
                        Value::Int(n) => b.int_index.contains_key(n),
                        _ => b
                            .items
                            .iter()
                            .any(|v2| v.structural_eq_inner(v2, seen, depth + 1)),
                    })
                };
                seen.pop();
                eq
            }
            _ => false,
        }
    }

    pub fn format_with_tables(&self, tables: &SidecarTables) -> String {
        let mut seen: Vec<usize> = Vec::new();
        self.format_with_tables_inner(tables, &mut seen)
    }

    fn format_with_tables_inner(&self, tables: &SidecarTables, seen: &mut Vec<usize>) -> String {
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
            Value::Bytes(b) => {
                let parts: Vec<String> = b.borrow().iter().map(|x| x.to_string()).collect();
                format!("bytes[{}]", parts.join(", "))
            }
            Value::List(l) => {
                let ptr = Rc::as_ptr(l) as usize;
                if seen.contains(&ptr) {
                    return "[...]".to_string();
                }
                seen.push(ptr);
                let parts: Vec<String> = l
                    .borrow()
                    .iter()
                    .map(|v| format_repr_inner(v, tables, seen))
                    .collect();
                seen.pop();
                format!("[{}]", parts.join(", "))
            }
            Value::Rec(r) => {
                let ptr = Rc::as_ptr(r) as usize;
                if seen.contains(&ptr) {
                    return "{...}".to_string();
                }
                seen.push(ptr);
                let parts: Vec<String> = r
                    .borrow()
                    .iter()
                    .map(|(k, v)| {
                        let kn = tables
                            .keys
                            .get(*k as usize)
                            .map(String::as_str)
                            .unwrap_or("?");
                        format!("{kn}: {}", format_repr_inner(v, tables, seen))
                    })
                    .collect();
                seen.pop();
                format!("{{{}}}", parts.join(", "))
            }
            Value::Dict(d) => {
                let ptr = Rc::as_ptr(d) as usize;
                if seen.contains(&ptr) {
                    return "dict{...}".to_string();
                }
                seen.push(ptr);
                let parts: Vec<String> = d
                    .borrow()
                    .iter()
                    .map(|(k, v)| {
                        format!(
                            "{}: {}",
                            format_repr_inner(k, tables, seen),
                            format_repr_inner(v, tables, seen)
                        )
                    })
                    .collect();
                seen.pop();
                format!("dict{{{}}}", parts.join(", "))
            }
            Value::Set(s) => {
                let ptr = Rc::as_ptr(s) as usize;
                if seen.contains(&ptr) {
                    return "set[...]".to_string();
                }
                seen.push(ptr);
                let parts: Vec<String> = s
                    .borrow()
                    .iter()
                    .map(|v| format_repr_inner(v, tables, seen))
                    .collect();
                seen.pop();
                format!("set[{}]", parts.join(", "))
            }
            Value::Chan(_) => "<chan>".to_string(),
            Value::Atom(_) => "<atom>".to_string(),
            Value::TcpStream(_) => "<tcp:stream>".to_string(),
            Value::TcpListener(_) => "<tcp:listener>".to_string(),
            Value::Regex(r) => format!("<regex:/{}/>", r.pattern),
            Value::Db(_) => "<db:sqlite>".to_string(),
            Value::Range(a, b) => format!("{a}..{b}"),
            Value::FnRef(id) => {
                let name = tables.fn_name(*id).unwrap_or("?");
                format!("<fn #{id}:{name}>")
            }
            Value::Closure(c) => format!("<closure/{}>", c.arity),
            Value::HttpNext(_, _) => "<fn http.next>".to_string(),
            Value::HttpServerClose(_) => "<fn http.close>".to_string(),
            Value::TypeRef(id) => {
                let name = tables.type_name(*id).unwrap_or("?");
                format!("<type T:{id}:{name}>")
            }
        }
    }
}

fn format_repr_inner(v: &Value, tables: &SidecarTables, seen: &mut Vec<usize>) -> String {
    match v {
        Value::Str(s) => format!("{s:?}"),
        other => other.format_with_tables_inner(tables, seen),
    }
}

/// Produce a clear, human-readable structural diff when `assert_eq` fails.
pub fn format_value_diff(tables: &SidecarTables, actual: &Value, expected: &Value) -> String {
    let mut diffs: Vec<String> = Vec::new();
    match (actual, expected) {
        (Value::List(a), Value::List(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            if a.len() != b.len() {
                diffs.push(format!(
                    "length mismatch: actual {} vs expected {}",
                    a.len(),
                    b.len()
                ));
            }
            for i in 0..a.len().min(b.len()) {
                if !a[i].structural_eq(&b[i]) {
                    diffs.push(format!(
                        "[{i}]: actual {} != expected {}",
                        a[i].format_with_tables(tables),
                        b[i].format_with_tables(tables)
                    ));
                    if diffs.len() >= 8 {
                        diffs.push("...".to_string());
                        break;
                    }
                }
            }
        }
        (Value::Rec(a), Value::Rec(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            for (k, ev) in b.iter() {
                let kname = tables.keys.get(*k as usize).map(String::as_str).unwrap_or("?");
                match a.iter().find(|(ak, _)| ak == k) {
                    None => diffs.push(format!(
                        ".{kname}: missing in actual (expected {})",
                        ev.format_with_tables(tables)
                    )),
                    Some((_, av)) if !av.structural_eq(ev) => diffs.push(format!(
                        ".{kname}: actual {} != expected {}",
                        av.format_with_tables(tables),
                        ev.format_with_tables(tables)
                    )),
                    _ => {}
                }
            }
            for (k, av) in a.iter() {
                if !b.iter().any(|(bk, _)| bk == k) {
                    let kname = tables.keys.get(*k as usize).map(String::as_str).unwrap_or("?");
                    diffs.push(format!(
                        ".{kname}: unexpected extra field = {}",
                        av.format_with_tables(tables)
                    ));
                }
            }
        }
        (Value::Dict(a), Value::Dict(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            for (k, ev) in b.iter() {
                let ks = k.format_with_tables(tables);
                match a.get(k) {
                    None => diffs.push(format!(
                        "[{ks}]: missing in actual (expected {})",
                        ev.format_with_tables(tables)
                    )),
                    Some(av) if !av.structural_eq(ev) => diffs.push(format!(
                        "[{ks}]: actual {} != expected {}",
                        av.format_with_tables(tables),
                        ev.format_with_tables(tables)
                    )),
                    _ => {}
                }
            }
            for (k, av) in a.iter() {
                if !b.contains_key(k) {
                    diffs.push(format!(
                        "[{}]: unexpected extra key = {}",
                        k.format_with_tables(tables),
                        av.format_with_tables(tables)
                    ));
                }
            }
        }
        (Value::Set(a), Value::Set(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            for item in b.iter() {
                if !a.contains(item) {
                    diffs.push(format!(
                        "missing element: {}",
                        item.format_with_tables(tables)
                    ));
                }
            }
            for item in a.iter() {
                if !b.contains(item) {
                    diffs.push(format!(
                        "unexpected element: {}",
                        item.format_with_tables(tables)
                    ));
                }
            }
        }
        (Value::Bytes(a), Value::Bytes(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            if a.len() != b.len() {
                diffs.push(format!(
                    "bytes length mismatch: actual {} vs expected {}",
                    a.len(),
                    b.len()
                ));
            }
            for i in 0..a.len().min(b.len()) {
                if a[i] != b[i] {
                    diffs.push(format!(
                        "byte[{i}]: actual 0x{:02x} ({}) != expected 0x{:02x} ({})",
                        a[i], a[i], b[i], b[i]
                    ));
                    if diffs.len() >= 8 {
                        diffs.push("...".to_string());
                        break;
                    }
                }
            }
        }
        _ => {}
    }
    let mut msg = format!(
        "assertion failed: actual != expected\n  actual:   {}\n  expected: {}",
        actual.format_with_tables(tables),
        expected.format_with_tables(tables)
    );
    if !diffs.is_empty() {
        msg.push_str("\n  diff:\n    ");
        msg.push_str(&diffs.join("\n    "));
    }
    msg
}

#[inline]
fn intrinsic_allocates(id: u16) -> bool {
    matches!(
        id,
        2 | 16
            | 17
            | 22
            | 23
            | 25..=37
            | 41
            | 42
            | 44
            | 45
            | 54..=56
            | 59
            | 60
            | 64..=66
            | 69
            | 71
            | 74
            | 75
            | 79
            | 80
            | 93..=99
            | 102..=104
            | 106..=112
            | 116..=118
    )
}

/// A single frame in a source-mapped VM runtime stack trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackFrame {
    pub fn_name: String,
    pub span: Span,
}

/// Heap container allocation counts recorded by the VM profiler.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocCounts {
    pub list: u64,
    pub dict: u64,
    pub rec: u64,
    pub bytes: u64,
    pub str: u64,
}

impl AllocCounts {
    pub fn total(&self) -> u64 {
        self.list + self.dict + self.rec + self.bytes + self.str
    }

    pub fn add_assign(&mut self, other: &AllocCounts) {
        self.list += other.list;
        self.dict += other.dict;
        self.rec += other.rec;
        self.bytes += other.bytes;
        self.str += other.str;
    }
}

/// Per-function profiling metrics collected by `VmProfiler`.
#[derive(Debug, Clone)]
pub struct FunctionProfile {
    pub name: String,
    pub calls: u64,
    pub self_time_ns: u128,
    pub total_time_ns: u128,
    pub opcodes: u64,
    pub allocs: AllocCounts,
}

/// Complete profiling report produced by `Vm::profile_report()`.
#[derive(Debug, Clone)]
pub struct ProfileReport {
    pub total_time_ns: u128,
    pub total_opcodes: u64,
    pub total_allocs: AllocCounts,
    pub functions: Vec<FunctionProfile>,
}

impl ProfileReport {
    pub fn format_text(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let total_ms = self.total_time_ns as f64 / 1_000_000.0;
        let _ = writeln!(
            out,
            "VM Profile: {:.3} ms total | {} opcodes | {} allocs (list:{} dict:{} rec:{} bytes:{} str:{})",
            total_ms,
            self.total_opcodes,
            self.total_allocs.total(),
            self.total_allocs.list,
            self.total_allocs.dict,
            self.total_allocs.rec,
            self.total_allocs.bytes,
            self.total_allocs.str
        );
        let _ = writeln!(
            out,
            "{:<28} {:>8} {:>10} {:>10} {:>12} {:>28}",
            "Function", "Calls", "Self (ms)", "Total (ms)", "Opcodes", "Allocs (L/D/R/B/S)"
        );
        let _ = writeln!(out, "{}", "-".repeat(102));
        for f in &self.functions {
            let self_ms = f.self_time_ns as f64 / 1_000_000.0;
            let tot_ms = f.total_time_ns as f64 / 1_000_000.0;
            let allocs = format!(
                "{}/{}/{}/{}/{}",
                f.allocs.list, f.allocs.dict, f.allocs.rec, f.allocs.bytes, f.allocs.str
            );
            let _ = writeln!(
                out,
                "{:<28} {:>8} {:>10.3} {:>10.3} {:>12} {:>28}",
                f.name, f.calls, self_ms, tot_ms, f.opcodes, allocs
            );
        }
        out
    }

    pub fn to_json(&self) -> String {
        use crate::json_util::{json_f64, json_str};
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = write!(
            out,
            "{{\"total_time_ms\":{},\"total_opcodes\":{},\"total_allocations\":{{\"list\":{},\"dict\":{},\"rec\":{},\"bytes\":{},\"str\":{}}},\"functions\":[",
            json_f64(self.total_time_ns as f64 / 1_000_000.0),
            self.total_opcodes,
            self.total_allocs.list,
            self.total_allocs.dict,
            self.total_allocs.rec,
            self.total_allocs.bytes,
            self.total_allocs.str
        );
        for (i, f) in self.functions.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"name\":{},\"calls\":{},\"self_ms\":{},\"total_ms\":{},\"opcodes\":{},\"allocations\":{{\"list\":{},\"dict\":{},\"rec\":{},\"bytes\":{},\"str\":{}}}}}",
                json_str(&f.name),
                f.calls,
                json_f64(f.self_time_ns as f64 / 1_000_000.0),
                json_f64(f.total_time_ns as f64 / 1_000_000.0),
                f.opcodes,
                f.allocs.list,
                f.allocs.dict,
                f.allocs.rec,
                f.allocs.bytes,
                f.allocs.str
            );
        }
        out.push_str("]}");
        out
    }
}

#[derive(Debug, Clone, Default)]
struct FnProfEntry {
    calls: u64,
    self_time_ns: u128,
    total_time_ns: u128,
    opcodes: u64,
    allocs: AllocCounts,
    active_depth: u32,
}

#[derive(Debug, Clone)]
struct VmProfiler {
    stats: Vec<FnProfEntry>,
    frames: Vec<(usize, Instant, u128)>,
    wall_start: Option<Instant>,
}

impl VmProfiler {
    fn new(num_chunks: usize) -> Self {
        Self {
            stats: vec![FnProfEntry::default(); num_chunks],
            frames: Vec::with_capacity(32),
            wall_start: None,
        }
    }

    #[inline]
    fn enter(&mut self, cid: usize) {
        if self.wall_start.is_none() {
            self.wall_start = Some(Instant::now());
        }
        if cid >= self.stats.len() {
            self.stats.resize_with(cid + 1, FnProfEntry::default);
        }
        let e = &mut self.stats[cid];
        e.calls += 1;
        e.active_depth += 1;
        self.frames.push((cid, Instant::now(), 0));
    }

    #[inline]
    fn exit(&mut self) {
        if let Some((cid, start, child_ns)) = self.frames.pop() {
            let elapsed = start.elapsed().as_nanos();
            let self_ns = elapsed.saturating_sub(child_ns);
            if let Some(e) = self.stats.get_mut(cid) {
                e.self_time_ns += self_ns;
                e.active_depth = e.active_depth.saturating_sub(1);
                if e.active_depth == 0 {
                    e.total_time_ns += elapsed;
                }
            }
            if let Some(parent) = self.frames.last_mut() {
                parent.2 += elapsed;
            }
        }
    }

    #[inline]
    fn record_opcode(&mut self, cid: usize) {
        if let Some(e) = self.stats.get_mut(cid) {
            e.opcodes += 1;
        }
    }

    #[inline]
    fn record_value_alloc(&mut self, cid: usize, v: &Value) {
        if let Some(e) = self.stats.get_mut(cid) {
            match v {
                Value::List(_) => e.allocs.list += 1,
                Value::Dict(_) => e.allocs.dict += 1,
                Value::Rec(_) => e.allocs.rec += 1,
                Value::Bytes(_) => e.allocs.bytes += 1,
                Value::Str(_) => e.allocs.str += 1,
                _ => {}
            }
        }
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
    Exit(i32),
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
    Bytes { bytes: Rc<RefCell<Vec<u8>>>, idx: usize },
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
            IterState::Bytes { bytes, idx } => {
                let borrow = bytes.borrow();
                if *idx < borrow.len() {
                    let v = Value::Int(borrow[*idx] as i64);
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

/// Registered HTTP route (from `get`/`post`/`put`/`del`/`patch` / `#49..#52|#57`).
#[derive(Debug, Clone)]
pub struct RegisteredRoute {
    pub method: String,
    pub path: String,
    pub schema_type: Option<u16>,
    pub handler: Value,
}

struct ActiveHttpDispatch {
    id: u64,
    method: String,
    req_path: String,
    json_body: Option<Value>,
}

type ExternFnCallback = Rc<dyn Fn(&[Value]) -> Result<Value, String>>;
type SendRouteEntry = (String, String, Option<u16>, SendVal);
type HttpHandlerSnapshot = (Vec<SendRouteEntry>, Vec<SendVal>);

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
    pub middlewares: Vec<Value>,
    http_dispatch_stack: Vec<ActiveHttpDispatch>,
    next_http_dispatch_id: u64,
    defers: Vec<DeferEntry>,
    /// Optional cooperative cancellation flag for structured concurrency (`task.all` / `task.race` / `task.timeout`).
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
    call_depth: usize,
    /// Active call frames `(chunk_id, call_site_ip)` for zero-cost stack trace capture on uncaught errors.
    call_frames: Vec<(u32, usize)>,
    /// Source span of the most recent uncaught runtime error / fault (when source map was emitted).
    pub last_error_span: Option<Span>,
    /// Call stack (innermost frame first) of the most recent uncaught runtime error / fault.
    pub last_error_stack: Vec<StackFrame>,
    /// Optional execution profiler (`prefix-compiler profile`).
    profiler: Option<VmProfiler>,
    /// Exit code set by `proc.exit(code)` when executed inside the VM.
    pub exit_code: Option<i32>,
    /// Optional in-memory stdin buffer for deterministic testing of `io.stdin` / `io.read_line`.
    pub stdin_override: Option<Cursor<Vec<u8>>>,
    pending_http_bytes: Option<Vec<u8>>,
    pending_http_headers: Option<Vec<(String, String)>>,
    pending_http_query: Option<String>,
    /// Optional host-registered callbacks for `extern fn` declarations in VM mode.
    extern_fns: HashMap<String, ExternFnCallback>,
    /// Once-initialized module-level `const` cache indexed by const slot.
    const_cache: Vec<Option<Value>>,
    /// Cycle guard while evaluating module-level `const` initializers.
    const_initializing: Vec<bool>,
    /// True once eager module-level `const` initialization has completed.
    consts_initialized: bool,
}

impl Vm {
    pub fn new(module: CompiledModule) -> Result<Self, VmError> {
        let program = lower_module(&module).map_err(VmError::Runtime)?;
        let exports = program.exports.clone();
        let imports = program.imports.clone();
        let num_consts = program.const_chunks.len();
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
            middlewares: Vec::new(),
            http_dispatch_stack: Vec::new(),
            next_http_dispatch_id: 1,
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
            call_depth: 0,
            call_frames: Vec::with_capacity(32),
            last_error_span: None,
            last_error_stack: Vec::new(),
            profiler: None,
            exit_code: None,
            stdin_override: None,
            pending_http_bytes: None,
            pending_http_headers: None,
            pending_http_query: None,
            extern_fns: HashMap::new(),
            const_cache: vec![None; num_consts],
            const_initializing: vec![false; num_consts],
            consts_initialized: num_consts == 0,
        })
    }

    /// Attach a cooperative cancellation flag (e.g. for test timeouts).
    pub fn set_cancel(&mut self, cancel: Arc<AtomicBool>) {
        self.cancel = Some(cancel);
    }

    /// Enable the VM execution profiler (tracks per-function calls, wall time, opcodes, and container allocs).
    pub fn enable_profiler(&mut self) {
        self.profiler = Some(VmProfiler::new(self.program.chunks.len()));
    }

    /// Extract the collected profile report (if profiling was enabled).
    pub fn profile_report(&self) -> Option<ProfileReport> {
        let prof = self.profiler.as_ref()?;
        let mut total_opcodes = 0u64;
        let mut total_allocs = AllocCounts::default();
        let mut functions = Vec::new();
        for (cid, st) in prof.stats.iter().enumerate() {
            if st.calls == 0 {
                continue;
            }
            let name = self
                .program
                .chunks
                .get(cid)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| format!("<chunk:{cid}>"));
            total_opcodes += st.opcodes;
            total_allocs.add_assign(&st.allocs);
            functions.push(FunctionProfile {
                name,
                calls: st.calls,
                self_time_ns: st.self_time_ns,
                total_time_ns: st.total_time_ns,
                opcodes: st.opcodes,
                allocs: st.allocs,
            });
        }
        functions.sort_by(|a, b| {
            b.self_time_ns
                .cmp(&a.self_time_ns)
                .then_with(|| b.opcodes.cmp(&a.opcodes))
        });
        let total_time_ns = prof
            .wall_start
            .map(|t| t.elapsed().as_nanos())
            .unwrap_or_else(|| functions.iter().map(|f| f.self_time_ns).sum());
        Some(ProfileReport {
            total_time_ns,
            total_opcodes,
            total_allocs,
            functions,
        })
    }

    /// Return a `.plang`-specific hint for a runtime error message, if applicable.
    pub fn error_hint(err: &VmError) -> Option<String> {
        let msg = match err {
            VmError::Runtime(m) | VmError::UncaughtThrow(m) => m.as_str(),
        };
        if msg.contains("`+` to string") || msg.contains("numeric operands") {
            Some("`+` is strictly numeric in .plang; use string interpolation `\"$a$b\"` for strings or `concat a b` for lists/bytes".to_string())
        } else if msg.contains("`+` to list/bytes") {
            Some("use `concat a b` to concatenate lists or bytes".to_string())
        } else if msg.contains("attempted to call non-callable") {
            Some("check for unparenthesized nested calls in method/space calls (e.g. write `xs.push (chr (ord c))`) or local variables shadowing a function name".to_string())
        } else if msg.contains("expects ") && msg.contains("args, got") {
            Some("if passing a negative argument like `-1` in a space call (`del ys -1`), parenthesize it (`del ys (-1)`) or use `del(ys, -1)`".to_string())
        } else {
            None
        }
    }

    /// Format a `VmError` with source location (`file:line:col`), source snippet, hint, and stack trace.
    pub fn format_error_with_source(
        &self,
        err: &VmError,
        file: Option<&str>,
        source: Option<&str>,
    ) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let file_label = file.unwrap_or("<input>");
        if let Some(sp) = self.last_error_span
            && sp.line > 0
        {
            let _ = writeln!(out, "{file_label}:{}:{}: {err}", sp.line, sp.col);
            if let Some(src) = source
                && let Some(line_str) = src.lines().nth(sp.line - 1)
            {
                let _ = writeln!(out, "  {:>4} | {line_str}", sp.line);
                let pad = sp.col.saturating_sub(1);
                let _ = writeln!(out, "       | {}^", " ".repeat(pad));
            }
        } else {
            let _ = writeln!(out, "{err}");
        }
        if let Some(hint) = Self::error_hint(err) {
            let _ = writeln!(out, "hint: {hint}");
        }
        if !self.last_error_stack.is_empty() {
            out.push_str("stack trace:\n");
            for frame in &self.last_error_stack {
                if frame.span.line > 0 {
                    let _ = writeln!(
                        out,
                        "  at {} ({file_label}:{}:{})",
                        frame.fn_name, frame.span.line, frame.span.col
                    );
                } else {
                    let _ = writeln!(out, "  at {}", frame.fn_name);
                }
            }
        }
        out.trim_end().to_string()
    }

    /// Register a host-provided Rust callback for an `extern fn` name (e.g. `"my_math.hypotenuse"`).
    pub fn register_extern<F>(&mut self, name: impl Into<String>, callback: F)
    where
        F: Fn(&[Value]) -> Result<Value, String> + 'static,
    {
        self.extern_fns.insert(name.into(), Rc::new(callback));
    }

    fn snapshot_consts(&self) -> Vec<Option<SendVal>> {
        self.const_cache
            .iter()
            .map(|opt| opt.as_ref().and_then(|v| to_send_val(v, &self.module.tables)))
            .collect()
    }

    fn new_worker(
        mut tables: SidecarTables,
        program: Arc<BytecodeProgram>,
        cancel: Arc<AtomicBool>,
        live_stdout: bool,
        consts_snap: &[Option<SendVal>],
    ) -> Self {
        let num_consts = program.const_chunks.len();
        let mut const_cache = Vec::with_capacity(num_consts);
        for i in 0..num_consts {
            let val = consts_snap
                .get(i)
                .and_then(|o| o.as_ref())
                .map(|sv| from_send_val(sv.clone(), &mut tables));
            const_cache.push(val);
        }
        let str_pool: Vec<Rc<str>> = tables.strs.iter().map(|s| Rc::from(s.as_str())).collect();
        let module = CompiledModule {
            tokens: Vec::new(),
            tables,
            externs: crate::ir::ExternTable::default(),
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
            middlewares: Vec::new(),
            http_dispatch_stack: Vec::new(),
            next_http_dispatch_id: 1,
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
            call_depth: 0,
            call_frames: Vec::with_capacity(16),
            last_error_span: None,
            last_error_stack: Vec::new(),
            profiler: None,
            exit_code: None,
            stdin_override: None,
            pending_http_bytes: None,
            pending_http_headers: None,
            pending_http_query: None,
            extern_fns: HashMap::new(),
            const_cache,
            const_initializing: vec![false; num_consts],
            consts_initialized: true,
        }
    }

    fn eval_const_slot(&mut self, slot: u16) -> EvalResult {
        let idx = slot as usize;
        if let Some(Some(val)) = self.const_cache.get(idx) {
            return Ok(val.clone());
        }
        if self.const_initializing.get(idx).copied().unwrap_or(false) {
            let chunk_id = self.program.const_chunks[idx];
            let raw_name = &self.program.chunks[chunk_id as usize].name;
            let disp = raw_name
                .strip_prefix(crate::compiler::CONST_FN_PREFIX)
                .unwrap_or(raw_name);
            return Err(Signal::Error(format!(
                "circular constant initialization involving `{disp}`"
            )));
        }
        self.const_initializing[idx] = true;
        let chunk_id = self.program.const_chunks[idx];
        let param_base = self.param_stack.len();
        let local_base = self.local_stack.len();
        let res = self.exec_chunk(chunk_id, param_base, 0, local_base);
        self.const_initializing[idx] = false;
        let val = res?;
        self.const_cache[idx] = Some(val.clone());
        Ok(val)
    }

    fn ensure_consts_initialized(&mut self) -> Result<(), VmError> {
        if self.consts_initialized {
            return Ok(());
        }
        let num_consts = self.program.const_chunks.len();
        for slot in 0..num_consts {
            if self.const_cache[slot].is_none() {
                let res = self.eval_const_slot(slot as u16);
                self.finish_signal(res)?;
            }
        }
        self.consts_initialized = true;
        Ok(())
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
        self.last_error_span = None;
        self.last_error_stack.clear();
        self.ensure_consts_initialized()?;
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
        self.last_error_span = None;
        self.last_error_stack.clear();
        self.ensure_consts_initialized()?;
        let id = self
            .module
            .tables
            .lookup_user_fn(name)
            .ok_or_else(|| VmError::Runtime(format!("no function named `{name}`")))?;
        self.call_by_id(id, args)
    }

    /// Call a function or stdlib intrinsic by numeric ID.
    pub fn call_by_id(&mut self, id: u16, args: Vec<Value>) -> Result<Value, VmError> {
        self.last_error_span = None;
        self.last_error_stack.clear();
        self.ensure_consts_initialized()?;
        let res = self.call_value(Value::FnRef(id), args);
        self.finish_signal(res)
    }

    /// Dispatch an HTTP request against registered middlewares and declarative routes, enforcing
    /// path-param parsing and T:id schema validation (400/422 before calling handler).
    pub fn dispatch_http(
        &mut self,
        method: &str,
        req_path: &str,
        json_body: Option<Value>,
    ) -> Result<Value, VmError> {
        let raw_bytes_val = self.pending_http_bytes.take().unwrap_or_default();
        let raw_body_str = String::from_utf8_lossy(&raw_bytes_val).into_owned();
        let raw_headers = self.pending_http_headers.take().unwrap_or_default();
        let raw_query = self.pending_http_query.take().unwrap_or_default();

        let mut hdr_dict = OrderedDict::with_capacity(raw_headers.len());
        let mut ct_header: Option<String> = None;
        for (k, v) in raw_headers {
            if k.eq_ignore_ascii_case("content-type") {
                ct_header = Some(v.clone());
            }
            hdr_dict.set(Value::Str(Rc::from(k)), Value::Str(Rc::from(v)));
        }

        let qp_pairs = crate::codec_native::parse_query_pairs(&raw_query);
        let mut qp_dict = OrderedDict::with_capacity(qp_pairs.len());
        for (k, v) in qp_pairs {
            qp_dict.set(Value::Str(Rc::from(k)), Value::Str(Rc::from(v)));
        }

        let multipart_val = if let Some(ct) = ct_header.as_deref()
            && ct.to_ascii_lowercase().starts_with("multipart/form-data")
            && let Ok(parts) = crate::codec_native::parse_multipart(ct, &raw_bytes_val)
        {
            self.build_multipart_value(parts)
        } else {
            Value::None
        };

        let k_params = self.module.tables.intern_key("params");
        let k_json = self.module.tables.intern_key("json");
        let k_path = self.module.tables.intern_key("path");
        let k_body = self.module.tables.intern_key("body");
        let k_bytes = self.module.tables.intern_key("bytes");
        let k_method = self.module.tables.intern_key("method");
        let k_headers = self.module.tables.intern_key("headers");
        let k_query = self.module.tables.intern_key("query");
        let k_query_params = self.module.tables.intern_key("query_params");
        let k_multipart = self.module.tables.intern_key("multipart");

        let req = Value::Rec(Rc::new(RefCell::new(vec![
            (k_params, Value::Rec(Rc::new(RefCell::new(Vec::new())))),
            (k_json, json_body.clone().unwrap_or(Value::None)),
            (k_path, Value::Str(Rc::from(req_path))),
            (k_body, Value::Str(Rc::from(raw_body_str))),
            (k_bytes, Value::Bytes(Rc::new(RefCell::new(raw_bytes_val)))),
            (k_method, Value::Str(Rc::from(method.to_ascii_uppercase()))),
            (k_headers, Value::Dict(Rc::new(RefCell::new(hdr_dict)))),
            (k_query, Value::Str(Rc::from(raw_query))),
            (k_query_params, Value::Dict(Rc::new(RefCell::new(qp_dict)))),
            (k_multipart, multipart_val),
        ])));

        let dispatch_id = self.next_http_dispatch_id;
        self.next_http_dispatch_id = self.next_http_dispatch_id.wrapping_add(1);
        self.http_dispatch_stack.push(ActiveHttpDispatch {
            id: dispatch_id,
            method: method.to_string(),
            req_path: req_path.to_string(),
            json_body,
        });
        let res = self.run_http_chain(dispatch_id, 0, req);
        self.http_dispatch_stack.pop();
        self.finish_signal(res)
    }

    fn run_http_chain(&mut self, dispatch_id: u64, mw_idx: usize, req: Value) -> EvalResult {
        if mw_idx < self.middlewares.len() {
            let mw = self.middlewares[mw_idx].clone();
            let next_fn = Value::HttpNext(dispatch_id, mw_idx + 1);
            return self.call_value(mw, vec![req, next_fn]);
        }
        let Some(active) = self
            .http_dispatch_stack
            .iter()
            .rev()
            .find(|d| d.id == dispatch_id)
        else {
            return Err(Signal::Error(
                "http middleware `next` called outside active request".to_string(),
            ));
        };
        let method = active.method.clone();
        let req_path = active.req_path.clone();
        let json_body = active.json_body.clone();
        self.dispatch_http_route(&method, &req_path, json_body, req)
    }

    fn dispatch_http_route(
        &mut self,
        method: &str,
        req_path: &str,
        json_body: Option<Value>,
        req: Value,
    ) -> EvalResult {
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

            // Populate parsed `params` into `req` while keeping any fields added by middleware
            let k_params = self.module.tables.intern_key("params");
            if let Value::Rec(r) = &req {
                let params_val = Value::Rec(Rc::new(RefCell::new(params_fields)));
                let mut fields = r.borrow_mut();
                if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| *k == k_params) {
                    *slot = params_val;
                } else {
                    fields.push((k_params, params_val));
                }
            }
            return self.call_unary(&route.handler, req);
        }
        Ok(self.make_http_err(404, "not found"))
    }

    fn matched_route_expects_json_body(&self, method: &str, req_path: &str) -> bool {
        for route in &self.routes {
            if !route.method.eq_ignore_ascii_case(method) {
                continue;
            }
            let Some(raw_params) = match_route_path(&route.path, req_path) else {
                continue;
            };
            if let Some(tid) = route.schema_type
                && let Some(schema) = self.module.tables.type_schema(tid)
            {
                let path_param_names: HashSet<&str> =
                    raw_params.iter().map(|(k, _, _)| k.as_str()).collect();
                return schema.fields.iter().any(|(k, _)| {
                    self.module
                        .tables
                        .keys
                        .get(*k as usize)
                        .is_none_or(|name| !path_param_names.contains(name.as_str()))
                });
            }
            return false;
        }
        false
    }

    fn make_http_err(&mut self, status: i64, msg: &str) -> Value {
        let k_status = self.module.tables.intern_key("status");
        let k_error = self.module.tables.intern_key("error");
        Value::Rec(Rc::new(RefCell::new(vec![
            (k_status, Value::Int(status)),
            (k_error, Value::Str(Rc::from(msg))),
        ])))
    }

    fn build_multipart_value(&mut self, parts: Vec<crate::codec_native::MultipartPart>) -> Value {
        let k_parts = self.module.tables.intern_key("parts");
        let k_fields = self.module.tables.intern_key("fields");
        let k_files = self.module.tables.intern_key("files");
        let k_name = self.module.tables.intern_key("name");
        let k_filename = self.module.tables.intern_key("filename");
        let k_content_type = self.module.tables.intern_key("content_type");
        let k_headers = self.module.tables.intern_key("headers");
        let k_bytes = self.module.tables.intern_key("bytes");
        let k_text = self.module.tables.intern_key("text");

        let mut parts_list = Vec::with_capacity(parts.len());
        let mut fields_dict = OrderedDict::new();
        let mut files_dict = OrderedDict::new();

        for part in parts {
            let mut hdr_dict = OrderedDict::with_capacity(part.headers.len());
            for (hk, hv) in part.headers {
                hdr_dict.set(Value::Str(Rc::from(hk)), Value::Str(Rc::from(hv)));
            }
            let text_opt = std::str::from_utf8(&part.bytes).ok().map(String::from);
            let is_file = part.filename.is_some();
            let part_name_for_map = part.name.clone();
            if !is_file && !part.name.is_empty() {
                let field_val = text_opt
                    .clone()
                    .unwrap_or_else(|| String::from_utf8_lossy(&part.bytes).into_owned());
                fields_dict.set(
                    Value::Str(Rc::from(part.name.clone())),
                    Value::Str(Rc::from(field_val)),
                );
            }
            let part_rec = Value::Rec(Rc::new(RefCell::new(vec![
                (k_name, Value::Str(Rc::from(part.name))),
                (
                    k_filename,
                    part.filename
                        .map(|f| Value::Str(Rc::from(f)))
                        .unwrap_or(Value::None),
                ),
                (
                    k_content_type,
                    part.content_type
                        .map(|c| Value::Str(Rc::from(c)))
                        .unwrap_or(Value::None),
                ),
                (k_headers, Value::Dict(Rc::new(RefCell::new(hdr_dict)))),
                (k_bytes, Value::Bytes(Rc::new(RefCell::new(part.bytes)))),
                (
                    k_text,
                    text_opt
                        .map(|t| Value::Str(Rc::from(t)))
                        .unwrap_or(Value::None),
                ),
            ])));
            if is_file && !part_name_for_map.is_empty() {
                files_dict.set(Value::Str(Rc::from(part_name_for_map)), part_rec.clone());
            }
            parts_list.push(part_rec);
        }

        Value::Rec(Rc::new(RefCell::new(vec![
            (k_parts, Value::List(Rc::new(RefCell::new(parts_list)))),
            (k_fields, Value::Dict(Rc::new(RefCell::new(fields_dict)))),
            (k_files, Value::Dict(Rc::new(RefCell::new(files_dict)))),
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

    fn handle_http_job(&mut self, job: HttpJob) {
        let mut parse_err: Option<String> = None;
        let should_parse_json = is_json_content_type(job.content_type.as_deref())
            || self.matched_route_expects_json_body(&job.method, &job.path);
        let json_body = match job.raw_bytes {
            Some(ref raw) if !raw.is_empty() && should_parse_json => {
                match std::str::from_utf8(raw) {
                    Ok(s) if !s.trim().is_empty() => {
                        match parse_json(s, &mut self.module.tables) {
                            Ok(v) => Some(v),
                            Err(e) => {
                                parse_err = Some(format!("invalid JSON body: {e}"));
                                None
                            }
                        }
                    }
                    Ok(_) => None,
                    Err(_) => {
                        parse_err = Some("invalid JSON body: invalid UTF-8".to_string());
                        None
                    }
                }
            }
            _ => None,
        };

        self.pending_http_bytes = job.raw_bytes;
        self.pending_http_headers = Some(job.headers);
        self.pending_http_query = Some(job.query);
        let response_val = if let Some(err_msg) = parse_err {
            self.pending_http_bytes = None;
            self.pending_http_headers = None;
            self.pending_http_query = None;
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
    }

    fn snapshot_http_handlers(&self, strict_shared: bool) -> Option<HttpHandlerSnapshot> {
        let mut alias_map = (!strict_shared).then(HashMap::new);
        let mut s_routes = Vec::with_capacity(self.routes.len());
        for r in &self.routes {
            let sh = if strict_shared {
                to_send_val_strict(&r.handler, &self.module.tables)?
            } else {
                to_send_val_aliased(&r.handler, &self.module.tables, alias_map.as_mut().unwrap())?
            };
            s_routes.push((r.method.clone(), r.path.clone(), r.schema_type, sh));
        }
        let mut s_mws = Vec::with_capacity(self.middlewares.len());
        for mw in &self.middlewares {
            let sm = if strict_shared {
                to_send_val_strict(mw, &self.module.tables)?
            } else {
                to_send_val_aliased(mw, &self.module.tables, alias_map.as_mut().unwrap())?
            };
            s_mws.push(sm);
        }
        Some((s_routes, s_mws))
    }

    /// Serve concurrent HTTP/1.1 requests on an already-bound `TcpListener`.
    /// When all registered routes & middlewares capture only thread-safe values
    /// (stateless / `atom` / `chan` / `db` / `regex`), handlers execute concurrently
    /// across a multi-core VM worker pool; otherwise they serialize safely on `&mut self`.
    pub fn serve_http_on_listener(&mut self, listener: TcpListener) -> Result<(), String> {
        let io_workers = thread::available_parallelism()
            .map(|n| n.get() * 4)
            .unwrap_or(16)
            .clamp(16, 64);
        let local_addr = listener.local_addr().map_err(|e| e.to_string())?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let shared_listener = Arc::new(Mutex::new(listener));
        let (job_tx, job_rx) = mpsc::channel::<HttpJob>();

        let mut workers = Vec::with_capacity(io_workers);
        for _ in 0..io_workers {
            let lst = Arc::clone(&shared_listener);
            let sd = Arc::clone(&shutdown);
            let tx = job_tx.clone();
            workers.push(thread::spawn(move || {
                let mut read_buf = Vec::<u8>::with_capacity(4096);
                let (reply_tx, reply_rx) = mpsc::sync_channel::<HttpReply>(1);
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

        // Multi-core handler pool when all routes/middlewares are strictly thread-safe
        let pool_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 16);
        if self.max_http_requests != Some(1)
            && let Some((s_routes, s_mws)) = self.snapshot_http_handlers(true)
        {
            let shared_rx = Arc::new(Mutex::new(job_rx));
            let program = Arc::clone(&self.program);
            let tables_snap = self.module.tables.clone();
            let consts_snap = Arc::new(self.snapshot_consts());
            let live_stdout = self.live_stdout;
            let routes_arc = Arc::new(s_routes);
            let mws_arc = Arc::new(s_mws);
            let max_reqs = self.max_http_requests;
            let handled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let wake_addr = if local_addr.ip().is_unspecified() {
                if local_addr.is_ipv6() {
                    std::net::SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], local_addr.port()))
                } else {
                    std::net::SocketAddr::from(([127, 0, 0, 1], local_addr.port()))
                }
            } else {
                local_addr
            };

            let mut handler_workers = Vec::with_capacity(pool_threads);
            for _ in 0..pool_threads {
                let rx = Arc::clone(&shared_rx);
                let prog = Arc::clone(&program);
                let tbl = tables_snap.clone();
                let csnap = Arc::clone(&consts_snap);
                let sd = Arc::clone(&shutdown);
                let r_snap = Arc::clone(&routes_arc);
                let mw_snap = Arc::clone(&mws_arc);
                let cnt = Arc::clone(&handled);
                handler_workers.push(thread::spawn(move || {
                    let mut worker = Vm::new_worker(tbl, prog, Arc::clone(&sd), live_stdout, &csnap);
                    worker.routes = r_snap
                        .iter()
                        .map(|(m, p, st, h)| RegisteredRoute {
                            method: m.clone(),
                            path: p.clone(),
                            schema_type: *st,
                            handler: from_send_val(h.clone(), &mut worker.module.tables),
                        })
                        .collect();
                    worker.middlewares = mw_snap
                        .iter()
                        .map(|mw| from_send_val(mw.clone(), &mut worker.module.tables))
                        .collect();
                    loop {
                        let job = {
                            let guard = rx.lock().unwrap();
                            match guard.recv() {
                                Ok(j) => j,
                                Err(_) => break,
                            }
                        };
                        worker.handle_http_job(job);
                        let done = cnt.fetch_add(1, Ordering::AcqRel) + 1;
                        if let Some(limit) = max_reqs
                            && done >= limit
                        {
                            sd.store(true, Ordering::Release);
                            let _ = TcpStream::connect(wake_addr);
                            break;
                        }
                    }
                }));
            }
            for hw in handler_workers {
                let _ = hw.join();
            }
        } else {
            // Single-threaded fallback for stateful non-atomic route captures
            let mut handled = 0usize;
            for job in job_rx {
                self.handle_http_job(job);
                handled += 1;
                if let Some(limit) = self.max_http_requests
                    && handled >= limit
                {
                    break;
                }
            }
        }

        // Clean shutdown: wake the single worker currently blocked in `accept()`
        shutdown.store(true, Ordering::Release);
        let wake_addr = if local_addr.ip().is_unspecified() {
            if local_addr.is_ipv6() {
                std::net::SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], local_addr.port()))
            } else {
                std::net::SocketAddr::from(([127, 0, 0, 1], local_addr.port()))
            }
        } else {
            local_addr
        };
        let _ = TcpStream::connect(wake_addr);
        for w in workers {
            let _ = w.join();
        }
        Ok(())
    }

    /// Start a non-blocking HTTP/1.1 server (supporting `port == 0` ephemeral binding)
    /// and return `{host, port, url, close}`.
    pub fn start_http_server(&mut self, host: &str, port: u16) -> Result<Value, String> {
        let addr = format!("{host}:{port}");
        let listener =
            TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
        let local_addr = listener.local_addr().map_err(|e| e.to_string())?;
        let actual_port = local_addr.port();

        let (s_routes, s_mws, handler_count) =
            if let Some((sr, sm)) = self.snapshot_http_handlers(true) {
                let n = thread::available_parallelism()
                    .map(|c| c.get())
                    .unwrap_or(4)
                    .clamp(2, 16);
                (sr, sm, n)
            } else if let Some((sr, sm)) = self.snapshot_http_handlers(false) {
                (sr, sm, 1usize)
            } else {
                return Err(
                    "http.start: route/middleware captures non-sendable mutable box; use atom.new for shared state"
                        .to_string(),
                );
            };

        let io_workers = thread::available_parallelism()
            .map(|n| n.get() * 2)
            .unwrap_or(8)
            .clamp(4, 32);
        let shutdown = Arc::new(AtomicBool::new(false));
        let shared_listener = Arc::new(Mutex::new(listener));
        let (job_tx, job_rx) = mpsc::channel::<HttpJob>();

        let mut threads = Vec::with_capacity(io_workers + handler_count);
        for _ in 0..io_workers {
            let lst = Arc::clone(&shared_listener);
            let sd = Arc::clone(&shutdown);
            let tx = job_tx.clone();
            threads.push(thread::spawn(move || {
                let mut read_buf = Vec::<u8>::with_capacity(4096);
                let (reply_tx, reply_rx) = mpsc::sync_channel::<HttpReply>(1);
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

        let shared_rx = Arc::new(Mutex::new(job_rx));
        let program = Arc::clone(&self.program);
        let tables_snap = self.module.tables.clone();
        let consts_snap = Arc::new(self.snapshot_consts());
        let live_stdout = self.live_stdout;
        let routes_arc = Arc::new(s_routes);
        let mws_arc = Arc::new(s_mws);

        for _ in 0..handler_count {
            let rx = Arc::clone(&shared_rx);
            let prog = Arc::clone(&program);
            let tbl = tables_snap.clone();
            let csnap = Arc::clone(&consts_snap);
            let sd = Arc::clone(&shutdown);
            let r_snap = Arc::clone(&routes_arc);
            let mw_snap = Arc::clone(&mws_arc);
            threads.push(thread::spawn(move || {
                let mut worker = Vm::new_worker(tbl, prog, Arc::clone(&sd), live_stdout, &csnap);
                let mut restore_map = HashMap::new();
                worker.routes = r_snap
                    .iter()
                    .map(|(m, p, st, h)| RegisteredRoute {
                        method: m.clone(),
                        path: p.clone(),
                        schema_type: *st,
                        handler: from_send_val_aliased(
                            h.clone(),
                            &mut worker.module.tables,
                            &mut restore_map,
                        ),
                    })
                    .collect();
                worker.middlewares = mw_snap
                    .iter()
                    .map(|mw| {
                        from_send_val_aliased(
                            mw.clone(),
                            &mut worker.module.tables,
                            &mut restore_map,
                        )
                    })
                    .collect();
                loop {
                    let job = {
                        let guard = rx.lock().unwrap();
                        match guard.recv() {
                            Ok(j) => j,
                            Err(_) => break,
                        }
                    };
                    worker.handle_http_job(job);
                }
            }));
        }

        let srv = SharedHttpServer::new(local_addr, shutdown, threads);
        let k_host = self.module.tables.intern_key("host");
        let k_port = self.module.tables.intern_key("port");
        let k_url = self.module.tables.intern_key("url");
        let k_close = self.module.tables.intern_key("close");
        let url_host = if host == "0.0.0.0" { "127.0.0.1" } else { host };
        Ok(Value::Rec(Rc::new(RefCell::new(vec![
            (k_host, Value::Str(Rc::from(host))),
            (k_port, Value::Int(actual_port as i64)),
            (k_url, Value::Str(Rc::from(format!("http://{url_host}:{actual_port}")))),
            (k_close, Value::HttpServerClose(srv)),
        ]))))
    }

    fn format_http_response(&self, val: &Value) -> HttpReply {
        let mut extra_headers: Vec<(String, String)> = Vec::new();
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
                        "headers" => match v {
                            Value::Dict(d) => {
                                for (hk, hv) in d.borrow().iter() {
                                    let ks = hk.format_with_tables(&self.module.tables);
                                    let vs = hv.format_with_tables(&self.module.tables);
                                    if !ks.contains(['\r', '\n', ':'])
                                        && !vs.contains(['\r', '\n'])
                                    {
                                        extra_headers.push((ks, vs));
                                    }
                                }
                            }
                            Value::Rec(hr) => {
                                for (hkid, hv) in hr.borrow().iter() {
                                    if let Some(ks) = self.module.tables.keys.get(*hkid as usize) {
                                        let vs = hv.format_with_tables(&self.module.tables);
                                        if !ks.contains(['\r', '\n', ':'])
                                            && !vs.contains(['\r', '\n'])
                                        {
                                            extra_headers.push((ks.clone(), vs));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        },
                        _ => {}
                    }
                }
            }
            if let Some(code) = status {
                if let Some(err) = error {
                    let err_json = dump_json(&err, &self.module.tables);
                    return (
                        code,
                        "application/json",
                        extra_headers,
                        format!("{{\"error\":{err_json}}}").into_bytes(),
                    );
                }
                if let Some(b) = body {
                    if let Value::Bytes(raw) = b {
                        return (
                            code,
                            "application/octet-stream",
                            extra_headers,
                            raw.borrow().clone(),
                        );
                    }
                    return (
                        code,
                        "application/json",
                        extra_headers,
                        dump_json(&b, &self.module.tables).into_bytes(),
                    );
                }
            }
        }
        (
            200,
            "application/json",
            extra_headers,
            dump_json(val, &self.module.tables).into_bytes(),
        )
    }

    fn finish_signal(&mut self, res: EvalResult) -> Result<Value, VmError> {
        match res {
            Ok(v) => Ok(v),
            Err(Signal::Exit(code)) => {
                self.exit_code = Some(code);
                Ok(Value::None)
            }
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
                if let Some(&chunk_id) = self.program.fn_chunks.get(id) {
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
                } else {
                    self.call_ext_fn(*id, &[arg])
                }
            }
            Value::HttpNext(did, next_idx) => self.run_http_chain(*did, *next_idx, arg),
            other => Err(Signal::Error(format!(
                "attempted to call non-callable value `{}`",
                other.format_with_tables(&self.module.tables)
            ))),
        }
    }

    fn call_ext_fn(&mut self, id: u16, args: &[Value]) -> EvalResult {
        let name = self
            .module
            .tables
            .fn_name(id)
            .map(str::to_string)
            .ok_or_else(|| Signal::Error(format!("undefined function #{id}")))?;

        // 1. Check host-registered extern callbacks first (allows overriding/mocking in VM)
        if let Some(cb) = self.extern_fns.get(&name).cloned() {
            return cb(args).map_err(|msg| Signal::Throw(Value::str_val(&msg)));
        }

        // 2. Built-in extended stdlib intrinsics (`db.*`)
        if crate::intrinsics::is_ext_intrinsic(&name) {
            return self.call_ext_intrinsic(&name, args);
        }

        // 3. Declared `extern fn` without host callback in VM mode
        if self.module.externs.lookup_fn_by_id(id).is_some()
            || self.module.externs.lookup_fn_by_name(&name).is_some()
        {
            return Err(Signal::Throw(Value::str_val(&format!(
                "extern function `{name}` requires Tier 3 AOT (--cargo) or Vm::register_extern"
            ))));
        }

        Err(Signal::Error(format!("undefined function `{name}` (#{id})")))
    }

    fn call_ext_intrinsic(&mut self, name: &str, args: &[Value]) -> EvalResult {
        match name {
            "assert" => {
                let cond = args.first().ok_or_else(|| {
                    Signal::Throw(Value::str_val("assert expects (cond, [msg])"))
                })?;
                if cond.is_truthy() {
                    return Ok(Value::None);
                }
                let detail = match args.get(1) {
                    Some(m) => format!(
                        "assertion failed: {}",
                        m.format_with_tables(&self.module.tables)
                    ),
                    None => format!(
                        "assertion failed: expected truthy value, got {}",
                        cond.format_with_tables(&self.module.tables)
                    ),
                };
                return Err(Signal::Throw(Value::str_val(&detail)));
            }
            "assert_eq" => {
                let (Some(actual), Some(expected)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(
                        "assert_eq expects (actual, expected, [msg])",
                    )));
                };
                if actual.structural_eq(expected) {
                    return Ok(Value::None);
                }
                let mut detail = format_value_diff(&self.module.tables, actual, expected);
                if let Some(m) = args.get(2) {
                    detail = format!(
                        "{}: {detail}",
                        m.format_with_tables(&self.module.tables)
                    );
                }
                return Err(Signal::Throw(Value::str_val(&detail)));
            }
            "assert_neq" => {
                let (Some(actual), Some(unexpected)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(
                        "assert_neq expects (actual, unexpected, [msg])",
                    )));
                };
                if !actual.structural_eq(unexpected) {
                    return Ok(Value::None);
                }
                let mut detail = format!(
                    "assertion failed: values should not be equal\n  value: {}",
                    actual.format_with_tables(&self.module.tables)
                );
                if let Some(m) = args.get(2) {
                    detail = format!(
                        "{}: {detail}",
                        m.format_with_tables(&self.module.tables)
                    );
                }
                return Err(Signal::Throw(Value::str_val(&detail)));
            }
            "bytes.extend" => {
                let (Some(Value::Bytes(dst)), Some(src)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(
                        "bytes.extend expects (dst: bytes, src: bytes | str | list<int>)",
                    )));
                };
                match src {
                    Value::Bytes(s) => {
                        if Rc::ptr_eq(dst, s) {
                            let mut d = dst.borrow_mut();
                            let n = d.len();
                            d.extend_from_within(0..n);
                        } else {
                            dst.borrow_mut().extend_from_slice(&s.borrow());
                        }
                        return Ok(Value::None);
                    }
                    Value::Str(s) => {
                        dst.borrow_mut().extend_from_slice(s.as_bytes());
                        return Ok(Value::None);
                    }
                    Value::List(l) => {
                        let items = l.borrow();
                        let mut tmp = Vec::with_capacity(items.len());
                        for item in items.iter() {
                            tmp.push(as_byte(item)?);
                        }
                        dst.borrow_mut().extend_from_slice(&tmp);
                        return Ok(Value::None);
                    }
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "bytes.extend expects src to be bytes, str, or list<int>",
                        )));
                    }
                }
            }
            "bytes.index_from" => {
                let (Some(Value::Bytes(hay)), Some(needle), Some(off_val)) =
                    (args.first(), args.get(1), args.get(2))
                else {
                    return Err(Signal::Throw(Value::str_val(
                        "bytes.index_from expects (hay: bytes, needle: bytes | str | int, offset: int)",
                    )));
                };
                let off = as_i64(off_val)?;
                let start = if off < 0 { 0usize } else { off as usize };
                match needle {
                    Value::Bytes(sub) => {
                        if Rc::ptr_eq(hay, sub) {
                            let h = hay.borrow();
                            if start > h.len() {
                                return Ok(Value::None);
                            }
                            return Ok(if start == 0 || h.is_empty() {
                                Value::Int(start as i64)
                            } else {
                                Value::None
                            });
                        }
                        let h = hay.borrow();
                        if start > h.len() {
                            return Ok(Value::None);
                        }
                        let n = sub.borrow();
                        if n.is_empty() {
                            return Ok(Value::Int(start as i64));
                        }
                        return Ok(h[start..]
                            .windows(n.len())
                            .position(|w| w == n.as_slice())
                            .map(|rel| Value::Int((start + rel) as i64))
                            .unwrap_or(Value::None));
                    }
                    Value::Str(s) => {
                        let h = hay.borrow();
                        if start > h.len() {
                            return Ok(Value::None);
                        }
                        let n = s.as_bytes();
                        if n.is_empty() {
                            return Ok(Value::Int(start as i64));
                        }
                        return Ok(h[start..]
                            .windows(n.len())
                            .position(|w| w == n)
                            .map(|rel| Value::Int((start + rel) as i64))
                            .unwrap_or(Value::None));
                    }
                    Value::Int(v) => {
                        if !(0..=255).contains(v) {
                            return Ok(Value::None);
                        }
                        let h = hay.borrow();
                        if start >= h.len() {
                            return Ok(Value::None);
                        }
                        return Ok(h[start..]
                            .iter()
                            .position(|&b| b == *v as u8)
                            .map(|rel| Value::Int((start + rel) as i64))
                            .unwrap_or(Value::None));
                    }
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "bytes.index_from expects needle to be bytes, str, or int",
                        )));
                    }
                }
            }
            "bytes.fill" => {
                let (Some(Value::Bytes(buf)), Some(val)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(
                        "bytes.fill expects (buf: bytes, val: int)",
                    )));
                };
                let b = as_byte(val)?;
                buf.borrow_mut().fill(b);
                return Ok(Value::None);
            }
            "bytes.copy_into" => {
                let (
                    Some(Value::Bytes(dst)),
                    Some(dst_off_v),
                    Some(Value::Bytes(src)),
                    Some(src_off_v),
                    Some(len_v),
                ) = (
                    args.first(),
                    args.get(1),
                    args.get(2),
                    args.get(3),
                    args.get(4),
                )
                else {
                    return Err(Signal::Throw(Value::str_val(
                        "bytes.copy_into expects (dst: bytes, dst_off: int, src: bytes, src_off: int, len: int)",
                    )));
                };
                let dst_off = as_i64(dst_off_v)?;
                let src_off = as_i64(src_off_v)?;
                let count = as_i64(len_v)?;
                if dst_off < 0 || src_off < 0 || count < 0 {
                    return Err(Signal::Throw(Value::str_val(
                        "bytes.copy_into offsets and length must be non-negative",
                    )));
                }
                let doff = dst_off as usize;
                let soff = src_off as usize;
                let cnt = count as usize;
                let Some(dend) = doff.checked_add(cnt) else {
                    return Err(Signal::Throw(Value::str_val(
                        "bytes.copy_into destination range overflow",
                    )));
                };
                let Some(send) = soff.checked_add(cnt) else {
                    return Err(Signal::Throw(Value::str_val(
                        "bytes.copy_into source range overflow",
                    )));
                };
                if Rc::ptr_eq(dst, src) {
                    let mut d = dst.borrow_mut();
                    if dend > d.len() || send > d.len() {
                        return Err(Signal::Throw(Value::str_val(
                            "bytes.copy_into range out of bounds",
                        )));
                    }
                    d.copy_within(soff..send, doff);
                } else {
                    let mut d = dst.borrow_mut();
                    let s = src.borrow();
                    if dend > d.len() || send > s.len() {
                        return Err(Signal::Throw(Value::str_val(
                            "bytes.copy_into range out of bounds",
                        )));
                    }
                    d[doff..dend].copy_from_slice(&s[soff..send]);
                }
                return Ok(Value::None);
            }
            "bytes.u16_be" | "bytes.u16_le" => {
                let (Some(Value::Bytes(buf)), Some(off_v)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(&format!(
                        "{name} expects (buf: bytes, off: int)"
                    ))));
                };
                let off = as_i64(off_v)?;
                let b = buf.borrow();
                if off < 0 || (off as usize).checked_add(2).is_none_or(|e| e > b.len()) {
                    return Err(Signal::Throw(Value::str_val(&format!(
                        "{name}: offset {off} out of bounds for length {}",
                        b.len()
                    ))));
                }
                let i = off as usize;
                let raw = [b[i], b[i + 1]];
                let val = if name == "bytes.u16_be" {
                    u16::from_be_bytes(raw)
                } else {
                    u16::from_le_bytes(raw)
                };
                return Ok(Value::Int(val as i64));
            }
            "bytes.u32_be" | "bytes.u32_le" => {
                let (Some(Value::Bytes(buf)), Some(off_v)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(&format!(
                        "{name} expects (buf: bytes, off: int)"
                    ))));
                };
                let off = as_i64(off_v)?;
                let b = buf.borrow();
                if off < 0 || (off as usize).checked_add(4).is_none_or(|e| e > b.len()) {
                    return Err(Signal::Throw(Value::str_val(&format!(
                        "{name}: offset {off} out of bounds for length {}",
                        b.len()
                    ))));
                }
                let i = off as usize;
                let raw = [b[i], b[i + 1], b[i + 2], b[i + 3]];
                let val = if name == "bytes.u32_be" {
                    u32::from_be_bytes(raw)
                } else {
                    u32::from_le_bytes(raw)
                };
                return Ok(Value::Int(val as i64));
            }
            "bytes.push_u16_be" | "bytes.push_u16_le" => {
                let (Some(Value::Bytes(dst)), Some(val_v)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(&format!(
                        "{name} expects (dst: bytes, val: int)"
                    ))));
                };
                let v = as_i64(val_v)? as u16;
                let enc = if name == "bytes.push_u16_be" {
                    v.to_be_bytes()
                } else {
                    v.to_le_bytes()
                };
                dst.borrow_mut().extend_from_slice(&enc);
                return Ok(Value::None);
            }
            "bytes.push_u32_be" | "bytes.push_u32_le" => {
                let (Some(Value::Bytes(dst)), Some(val_v)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(&format!(
                        "{name} expects (dst: bytes, val: int)"
                    ))));
                };
                let v = as_i64(val_v)? as u32;
                let enc = if name == "bytes.push_u32_be" {
                    v.to_be_bytes()
                } else {
                    v.to_le_bytes()
                };
                dst.borrow_mut().extend_from_slice(&enc);
                return Ok(Value::None);
            }
            "list.fill" => {
                let (Some(n_v), Some(val)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(
                        "list.fill expects (n: int, val: any)",
                    )));
                };
                let n = as_i64(n_v)?;
                if n < 0 {
                    return Err(Signal::Throw(Value::str_val(
                        "list.fill length must be non-negative",
                    )));
                }
                return Ok(Value::List(Rc::new(RefCell::new(vec![
                    val.clone();
                    n as usize
                ]))));
            }
            "ushr" => {
                let (Some(x_v), Some(s_v)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(
                        "ushr expects (x: int, shift: int)",
                    )));
                };
                let x = as_i64(x_v)?;
                let shift = as_i64(s_v)?;
                return Ok(Value::Int(((x as u64).wrapping_shr(shift as u32)) as i64));
            }
            "crypto.crc32" | "crypto.adler32" => {
                let bytes_vec = match args.first() {
                    Some(Value::Bytes(b)) => b.borrow().clone(),
                    Some(Value::Str(s)) => s.as_bytes().to_vec(),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(&format!(
                            "{name} expects (data: bytes | str)"
                        ))));
                    }
                };
                let sum = if name == "crypto.crc32" {
                    crate::codec_native::crc32(&bytes_vec)
                } else {
                    crate::codec_native::adler32(&bytes_vec)
                };
                return Ok(Value::Int(sum as i64));
            }
            "zlib.compress" | "zlib.deflate" | "zlib.gzip" => {
                let bytes_vec = match args.first() {
                    Some(Value::Bytes(b)) => b.borrow().clone(),
                    Some(Value::Str(s)) => s.as_bytes().to_vec(),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(&format!(
                            "{name} expects (data: bytes | str [, level: int])"
                        ))));
                    }
                };
                let level = match args.get(1) {
                    None | Some(Value::None) => 6u8,
                    Some(v) => {
                        let lv = as_i64(v)?;
                        if !(0..=9).contains(&lv) {
                            return Err(Signal::Throw(Value::str_val(&format!(
                                "{name}: compression level must be 0..=9, got {lv}"
                            ))));
                        }
                        lv as u8
                    }
                };
                let out = match name {
                    "zlib.compress" => crate::codec_native::zlib_compress(&bytes_vec, level),
                    "zlib.deflate" => crate::codec_native::deflate_raw(&bytes_vec, level),
                    _ => crate::codec_native::gzip_compress(&bytes_vec, level),
                };
                return Ok(Value::Bytes(Rc::new(RefCell::new(out))));
            }
            "zlib.decompress" | "zlib.inflate" | "zlib.gunzip" => {
                let bytes_vec = match args.first() {
                    Some(Value::Bytes(b)) => b.borrow().clone(),
                    Some(Value::Str(s)) => s.as_bytes().to_vec(),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(&format!(
                            "{name} expects (data: bytes)"
                        ))));
                    }
                };
                let res = match name {
                    "zlib.decompress" => crate::codec_native::zlib_decompress(&bytes_vec),
                    "zlib.inflate" => crate::codec_native::inflate_raw(&bytes_vec),
                    _ => crate::codec_native::gzip_decompress(&bytes_vec),
                };
                return match res {
                    Ok(out) => Ok(Value::Bytes(Rc::new(RefCell::new(out)))),
                    Err(e) => Err(Signal::Throw(Value::str_val(&format!("{name}: {e}")))),
                };
            }
            "url.parse_query" => {
                let qs = match args.first() {
                    Some(Value::Str(s)) => s.to_string(),
                    Some(Value::None) | None => String::new(),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "url.parse_query expects (qs: str)",
                        )));
                    }
                };
                let pairs = crate::codec_native::parse_query_pairs(&qs);
                let mut d = OrderedDict::with_capacity(pairs.len());
                for (k, v) in pairs {
                    d.set(Value::Str(Rc::from(k)), Value::Str(Rc::from(v)));
                }
                return Ok(Value::Dict(Rc::new(RefCell::new(d))));
            }
            "http.parse_multipart" => {
                let (Some(Value::Str(ct)), Some(body_v)) = (args.first(), args.get(1)) else {
                    return Err(Signal::Throw(Value::str_val(
                        "http.parse_multipart expects (content_type: str, body: bytes | str)",
                    )));
                };
                let ct_s = ct.to_string();
                let body_bytes = match body_v {
                    Value::Bytes(b) => b.borrow().clone(),
                    Value::Str(s) => s.as_bytes().to_vec(),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "http.parse_multipart expects body to be bytes or str",
                        )));
                    }
                };
                let parts = crate::codec_native::parse_multipart(&ct_s, &body_bytes)
                    .map_err(|e| Signal::Throw(Value::str_val(&format!("http.parse_multipart: {e}"))))?;
                return Ok(self.build_multipart_value(parts));
            }
            "http.start" => {
                let (host, port_i) = match args {
                    [Value::Int(p)] => ("127.0.0.1".to_string(), *p),
                    [Value::Str(h), Value::Int(p)] => (h.to_string(), *p),
                    [_, Value::Int(p)] => ("127.0.0.1".to_string(), *p),
                    [_, Value::Str(h), Value::Int(p)] => (h.to_string(), *p),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "http.start expects (port) or (host, port)",
                        )));
                    }
                };
                let port = u16::try_from(port_i).map_err(|_| {
                    Signal::Throw(Value::str_val(&format!("http.start: invalid port {port_i}")))
                })?;
                return self
                    .start_http_server(&host, port)
                    .map_err(|e| Signal::Throw(Value::str_val(&e)));
            }
            "http.close" => {
                match args.first() {
                    Some(Value::HttpServerClose(srv)) => {
                        srv.close();
                        return Ok(Value::None);
                    }
                    Some(Value::Rec(r)) => {
                        let k_close = self.module.tables.intern_key("close");
                        let close_fn = r
                            .borrow()
                            .iter()
                            .find(|(k, _)| *k == k_close)
                            .map(|(_, v)| v.clone());
                        match close_fn {
                            Some(Value::HttpServerClose(srv)) => {
                                srv.close();
                                return Ok(Value::None);
                            }
                            Some(f) => {
                                return self.call_value(f, vec![]);
                            }
                            None => {}
                        }
                    }
                    _ => {}
                }
                return Err(Signal::Throw(Value::str_val(
                    "http.close expects a server handle returned by http.start",
                )));
            }
            _ => {}
        }

        #[cfg(feature = "sqlite")]
        {
            return self.call_db_intrinsic(name, args);
        }
        #[cfg(not(feature = "sqlite"))]
        {
            let _ = args;
            Err(Signal::Throw(Value::str_val(&format!(
                "`{name}` requires SQLite support (compile with `--features sqlite` or `--features full`)"
            ))))
        }
    }

    #[cfg(feature = "sqlite")]
    fn parse_db_params(&self, val: Option<&Value>) -> Result<DbParams, Signal> {
        let to_db_val = |v: &Value| -> Result<DbVal, Signal> {
            match v {
                Value::None => Ok(DbVal::Null),
                Value::Bool(b) => Ok(DbVal::Int(i64::from(*b))),
                Value::Int(i) => Ok(DbVal::Int(*i)),
                Value::Float(f) => Ok(DbVal::Float(*f)),
                Value::Str(s) => Ok(DbVal::Text(s.to_string())),
                Value::Bytes(b) => Ok(DbVal::Blob(b.borrow().clone())),
                other => Err(Signal::Throw(Value::str_val(&format!(
                    "unsupported SQL parameter value: {}",
                    other.format_with_tables(&self.module.tables)
                )))),
            }
        };
        match val {
            None | Some(Value::None) => Ok(DbParams::Positional(Vec::new())),
            Some(Value::List(l)) => {
                let items = l.borrow();
                let mut out = Vec::with_capacity(items.len());
                for item in items.iter() {
                    out.push(to_db_val(item)?);
                }
                Ok(DbParams::Positional(out))
            }
            Some(Value::Rec(r)) => {
                let fields = r.borrow();
                let mut out = Vec::with_capacity(fields.len());
                for (kid, v) in fields.iter() {
                    if let Some(kname) = self.module.tables.keys.get(*kid as usize) {
                        out.push((kname.clone(), to_db_val(v)?));
                    }
                }
                Ok(DbParams::Named(out))
            }
            Some(Value::Dict(d)) => {
                let mut out = Vec::new();
                for (k, v) in d.borrow().iter() {
                    out.push((k.format_with_tables(&self.module.tables), to_db_val(v)?));
                }
                Ok(DbParams::Named(out))
            }
            _ => Err(Signal::Throw(Value::str_val(
                "db params must be a list, record, dict, or none",
            ))),
        }
    }

    #[cfg(feature = "sqlite")]
    fn call_db_intrinsic(&mut self, name: &str, args: &[Value]) -> EvalResult {
        match name {
            "db.open" => {
                let path = as_str(args.first())?;
                SharedDb::open(path)
                    .map(Value::Db)
                    .map_err(|e| Signal::Throw(Value::str_val(&e)))
            }
            "db.exec" => {
                let Some(Value::Db(db)) = args.first() else {
                    return Err(Signal::Throw(Value::str_val(
                        "db.exec expects (db, sql, params?)",
                    )));
                };
                let sql = as_str(args.get(1))?;
                let params = self.parse_db_params(args.get(2))?;
                db.exec(sql, &params)
                    .map(Value::Int)
                    .map_err(|e| Signal::Throw(Value::str_val(&e)))
            }
            "db.query" => {
                let Some(Value::Db(db)) = args.first() else {
                    return Err(Signal::Throw(Value::str_val(
                        "db.query expects (db, sql, params?)",
                    )));
                };
                let sql = as_str(args.get(1))?;
                let params = self.parse_db_params(args.get(2))?;
                let rows = db
                    .query(sql, &params)
                    .map_err(|e| Signal::Throw(Value::str_val(&e)))?;
                let mut out = Vec::with_capacity(rows.len());
                for row in rows {
                    let mut fields = Vec::with_capacity(row.len());
                    for (col, v) in row {
                        let kid = self.module.tables.intern_key(&col);
                        let val = match v {
                            DbVal::Null => Value::None,
                            DbVal::Int(i) => Value::Int(i),
                            DbVal::Float(f) => Value::Float(f),
                            DbVal::Text(s) => Value::Str(Rc::from(s)),
                            DbVal::Blob(b) => Value::Bytes(Rc::new(RefCell::new(b))),
                        };
                        fields.push((kid, val));
                    }
                    out.push(Value::Rec(Rc::new(RefCell::new(fields))));
                }
                Ok(Value::List(Rc::new(RefCell::new(out))))
            }
            "db.close" => {
                if let Some(Value::Db(db)) = args.first() {
                    db.close();
                    Ok(Value::None)
                } else {
                    Err(Signal::Throw(Value::str_val(
                        "db.close expects a db handle",
                    )))
                }
            }
            _ => Err(Signal::Error(format!("unknown extended intrinsic `{name}`"))),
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
                if let Some(&chunk_id) = self.program.fn_chunks.get(&id) {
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
                } else {
                    self.call_ext_fn(id, &args)
                }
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
            Value::HttpNext(did, next_idx) => {
                if args.len() != 1 {
                    return Err(Signal::Error(format!(
                        "http middleware `next` expects 1 arg, got {}",
                        args.len()
                    )));
                }
                let req = args.into_iter().next().unwrap();
                self.run_http_chain(did, next_idx, req)
            }
            Value::HttpServerClose(srv) => {
                if !args.is_empty() {
                    return Err(Signal::Error(format!(
                        "http server `close` expects 0 args, got {}",
                        args.len()
                    )));
                }
                srv.close();
                Ok(Value::None)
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
        if self.call_depth >= MAX_CALL_DEPTH {
            self.local_stack.truncate(local_restore);
            if restore_params {
                self.param_stack.truncate(param_base);
            }
            return Err(Signal::Error("maximum recursion depth exceeded".to_string()));
        }
        self.call_depth += 1;
        self.call_frames.push((chunk_id, 0));
        if let Some(ref mut prof) = self.profiler {
            prof.enter(chunk_id as usize);
        }
        let res = self.exec_chunk_inner(
            prog,
            chunk_id,
            param_base,
            param_len,
            local_base,
            local_restore,
            restore_params,
        );
        if let Some(ref mut prof) = self.profiler {
            prof.exit();
        }
        self.call_frames.pop();
        self.call_depth -= 1;
        res
    }

    #[cold]
    #[inline(never)]
    fn record_error_trace(
        &mut self,
        prog: &BytecodeProgram,
        chunk: &crate::bytecode::Chunk,
        ip: usize,
    ) {
        if !self.last_error_stack.is_empty() {
            return;
        }
        let cur_ip = ip.saturating_sub(1);
        let top_span = chunk.spans.get(cur_ip).copied().unwrap_or_default();
        if top_span.line > 0 {
            self.last_error_span = Some(top_span);
        }
        if let Some(top) = self.call_frames.last_mut() {
            top.1 = cur_ip;
        }
        let mut frames = Vec::with_capacity(self.call_frames.len());
        for &(fcid, fip) in self.call_frames.iter().rev() {
            if let Some(fc) = prog.chunks.get(fcid as usize) {
                let sp = fc.spans.get(fip).copied().unwrap_or_default();
                frames.push(StackFrame {
                    fn_name: fc.name.clone(),
                    span: sp,
                });
            }
        }
        self.last_error_stack = frames;
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_chunk_inner(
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
                if !matches!(sig, Signal::Cancelled | Signal::Exit(_))
                    && self.try_stack.len() > try_base
                {
                    let (handler_ip, s_len, l_len, i_len, d_len) = self.try_stack.pop().unwrap();
                    let caught = match sig {
                        Signal::Throw(v) => v,
                        Signal::Error(msg) => Value::Str(Rc::from(msg)),
                        Signal::Cancelled | Signal::Exit(_) => unreachable!(),
                    };
                    self.last_error_span = None;
                    self.last_error_stack.clear();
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
                    if !matches!(sig, Signal::Exit(_)) {
                        self.record_error_trace(prog, chunk, ip);
                    }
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
            if let Some(ref mut prof) = self.profiler {
                prof.record_opcode(chunk_id as usize);
            }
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
                    if let Some(top) = self.call_frames.last_mut() {
                        top.1 = ip - 1;
                    }
                    let arg_len = *n as usize;
                    let arg_base = self.val_stack.len() - arg_len;
                    match self.call_intrinsic_stack(*id, arg_base, arg_len) {
                        Ok(v) => {
                            if let Some(ref mut prof) = self.profiler
                                && intrinsic_allocates(*id)
                            {
                                prof.record_value_alloc(chunk_id as usize, &v);
                            }
                            self.val_stack.push(v);
                        }
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::CallUserFn(cid, n) => {
                    if let Some(top) = self.call_frames.last_mut() {
                        top.1 = ip - 1;
                    }
                    let n = *n as usize;
                    let expected_arity = prog.chunks[*cid as usize].arity as usize;
                    if n != expected_arity {
                        unwind_or_err!(Signal::Error(format!(
                            "function `{}` expects {expected_arity} args, got {n}",
                            prog.chunks[*cid as usize].name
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
                Inst::CallExtFn(fid, n) => {
                    if let Some(top) = self.call_frames.last_mut() {
                        top.1 = ip - 1;
                    }
                    let n = *n as usize;
                    let start = self.val_stack.len() - n;
                    let args: Vec<Value> = self.val_stack.drain(start..).collect();
                    match self.call_ext_fn(*fid, &args) {
                        Ok(v) => {
                            if let Some(ref mut prof) = self.profiler {
                                prof.record_value_alloc(chunk_id as usize, &v);
                            }
                            self.val_stack.push(v);
                        }
                        Err(sig) => unwind_or_err!(sig),
                    }
                }
                Inst::LoadConst(slot) => {
                    if let Some(Some(val)) = self.const_cache.get(*slot as usize) {
                        self.val_stack.push(val.clone());
                    } else {
                        if let Some(top) = self.call_frames.last_mut() {
                            top.1 = ip - 1;
                        }
                        match self.eval_const_slot(*slot) {
                            Ok(v) => self.val_stack.push(v),
                            Err(sig) => unwind_or_err!(sig),
                        }
                    }
                }
                Inst::Call(n) => {
                    if let Some(top) = self.call_frames.last_mut() {
                        top.1 = ip - 1;
                    }
                    let n = *n as usize;
                    let start = self.val_stack.len() - n;
                    let target = self.val_stack[start - 1].clone();
                    let res = match target {
                        Value::FnRef(id) if id < 128 => {
                            let r = self.call_intrinsic_stack(id, start, n);
                            self.val_stack.pop(); // pop target
                            if let Ok(ref v) = r
                                && let Some(ref mut prof) = self.profiler
                                && intrinsic_allocates(id)
                            {
                                prof.record_value_alloc(chunk_id as usize, v);
                            }
                            r
                        }
                        Value::FnRef(id) => {
                            if let Some(&cid) = prog.fn_chunks.get(&id) {
                                let expected = prog.chunks[cid as usize].arity as usize;
                                if n != expected {
                                    self.val_stack.truncate(start - 1);
                                    Err(Signal::Error(format!(
                                        "function `{}` expects {expected} args, got {n}",
                                        prog.chunks[cid as usize].name
                                    )))
                                } else {
                                    let pbase = self.param_stack.len();
                                    self.param_stack.extend(self.val_stack.drain(start..));
                                    self.val_stack.pop(); // pop target
                                    let lbase = self.local_stack.len();
                                    self.exec_chunk_with(prog, cid, pbase, n, lbase, lbase, true)
                                }
                            } else {
                                let args: Vec<Value> = self.val_stack.drain(start..).collect();
                                self.val_stack.pop(); // pop target
                                self.call_ext_fn(id, &args)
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
                        Value::HttpNext(did, next_idx) => {
                            if n != 1 {
                                self.val_stack.truncate(start - 1);
                                Err(Signal::Error(format!(
                                    "http middleware `next` expects 1 arg, got {n}"
                                )))
                            } else {
                                let req = self.val_stack.pop().unwrap();
                                self.val_stack.pop(); // pop target
                                self.run_http_chain(did, next_idx, req)
                            }
                        }
                        Value::HttpServerClose(srv) => {
                            self.val_stack.truncate(start - 1);
                            if n != 0 {
                                Err(Signal::Error(format!(
                                    "http server `close` expects 0 args, got {n}"
                                )))
                            } else {
                                srv.close();
                                Ok(Value::None)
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
                        Value::Bytes(b) => IterState::Bytes { bytes: b, idx: 0 },
                        Value::Set(s) => IterState::Vec {
                            items: s.borrow().iter().cloned().collect(),
                            idx: 0,
                        },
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
                    if matches!(&a, Value::Str(_)) || matches!(&b, Value::Str(_)) {
                        unwind_or_err!(Signal::Error(
                            "cannot apply `+` to string operand (use string interpolation `\"$a$b\"`)"
                                .to_string()
                        ));
                    }
                    if matches!(&a, Value::List(_) | Value::Bytes(_))
                        || matches!(&b, Value::List(_) | Value::Bytes(_))
                    {
                        unwind_or_err!(Signal::Error(
                            "cannot apply `+` to list/bytes operand (use `concat a b`)".to_string()
                        ));
                    }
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
                    if let Some(ref mut prof) = self.profiler
                        && let Some(e) = prof.stats.get_mut(chunk_id as usize)
                    {
                        e.allocs.list += 1;
                    }
                    self.val_stack.push(Value::List(Rc::new(RefCell::new(items))));
                }
                Inst::MakeRec(rec_id) => {
                    let keys = &chunk.rec_keys[*rec_id as usize];
                    let start = self.val_stack.len() - keys.len();
                    let mut fields = Vec::with_capacity(keys.len());
                    for (&k, v) in keys.iter().zip(self.val_stack.drain(start..)) {
                        fields.push((k, v));
                    }
                    if let Some(ref mut prof) = self.profiler
                        && let Some(e) = prof.stats.get_mut(chunk_id as usize)
                    {
                        e.allocs.rec += 1;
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
                    if let Some(ref mut prof) = self.profiler
                        && let Some(e) = prof.stats.get_mut(chunk_id as usize)
                    {
                        e.allocs.dict += 1;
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
                        Value::TcpListener(l) => {
                            let kname = self
                                .module
                                .tables
                                .keys
                                .get(*kid as usize)
                                .map(String::as_str)
                                .unwrap_or("");
                            let val = match kname {
                                "port" => l.local_port().map(Value::Int).unwrap_or(Value::None),
                                "addr" | "local_addr" => l
                                    .local_addr()
                                    .map(|s| Value::Str(Rc::from(s)))
                                    .unwrap_or(Value::None),
                                _ => Value::None,
                            };
                            self.val_stack.push(val);
                        }
                        Value::TcpStream(s) => {
                            let kname = self
                                .module
                                .tables
                                .keys
                                .get(*kid as usize)
                                .map(String::as_str)
                                .unwrap_or("");
                            let val = match kname {
                                "port" => s.local_port().map(Value::Int).unwrap_or(Value::None),
                                "addr" | "local_addr" => s
                                    .local_addr()
                                    .map(|a| Value::Str(Rc::from(a)))
                                    .unwrap_or(Value::None),
                                "peer_addr" => s
                                    .peer_addr()
                                    .map(|a| Value::Str(Rc::from(a)))
                                    .unwrap_or(Value::None),
                                _ => Value::None,
                            };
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
                        Value::TcpListener(l) => {
                            let kname = self
                                .module
                                .tables
                                .keys
                                .get(*kid as usize)
                                .map(String::as_str)
                                .unwrap_or("");
                            match kname {
                                "port" => l.local_port().map(Value::Int).unwrap_or(Value::None),
                                "addr" | "local_addr" => l
                                    .local_addr()
                                    .map(|s| Value::Str(Rc::from(s)))
                                    .unwrap_or(Value::None),
                                _ => Value::None,
                            }
                        }
                        Value::TcpStream(s) => {
                            let kname = self
                                .module
                                .tables
                                .keys
                                .get(*kid as usize)
                                .map(String::as_str)
                                .unwrap_or("");
                            match kname {
                                "port" => s.local_port().map(Value::Int).unwrap_or(Value::None),
                                "addr" | "local_addr" => s
                                    .local_addr()
                                    .map(|a| Value::Str(Rc::from(a)))
                                    .unwrap_or(Value::None),
                                "peer_addr" => s
                                    .peer_addr()
                                    .map(|a| Value::Str(Rc::from(a)))
                                    .unwrap_or(Value::None),
                                _ => Value::None,
                            }
                        }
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
                        (Value::Bytes(b), Value::Int(i)) => {
                            let items = b.borrow();
                            resolve_index(i, items.len())
                                .map(|ui| Value::Int(items[ui] as i64))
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
                        (Value::Bytes(b), Value::Int(i)) => {
                            let byte = match as_byte(&val) {
                                Ok(v) => v,
                                Err(sig) => unwind_or_err!(sig),
                            };
                            let mut items = b.borrow_mut();
                            let Some(ui) = resolve_index(i, items.len()) else {
                                unwind_or_err!(Signal::Error(format!(
                                    "bytes index {i} out of bounds"
                                )));
                            };
                            items[ui] = byte;
                            self.val_stack.push(Value::Int(byte as i64));
                        }
                        (Value::Dict(d), key) => {
                            if matches!(&key, Value::Str(_) | Value::Int(_)) {
                                d.borrow_mut().set(key, val.clone());
                            } else {
                                let existing = d.borrow().find_non_primitive_index(&key);
                                d.borrow_mut().set_non_primitive_at(existing, key, val.clone());
                            }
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
                            "<SET_I> target must be list[int], bytes[int], dict[key], or rec[str]"
                                .to_string()
                        )),
                    }
                }
                Inst::Len => {
                    let col = self.val_stack.pop().unwrap();
                    let n = match col {
                        Value::List(l) => l.borrow().len() as i64,
                        Value::Bytes(b) => b.borrow().len() as i64,
                        Value::Str(s) => s.chars().count() as i64,
                        Value::Rec(r) => r.borrow().len() as i64,
                        Value::Dict(d) => d.borrow().len() as i64,
                        Value::Set(s) => s.borrow().len() as i64,
                        Value::Chan(c) => c.len() as i64,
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
                        Value::Bytes(b) => match item {
                            Value::Int(v) if (0..=255).contains(&v) => b.borrow().contains(&(v as u8)),
                            Value::Bytes(sub) => {
                                let hay = b.borrow();
                                let needle = sub.borrow();
                                needle.is_empty()
                                    || hay.windows(needle.len()).any(|w| w == needle.as_slice())
                            }
                            _ => false,
                        },
                        Value::Dict(d) => d.borrow().contains_key(&item),
                        Value::Set(s) => s.borrow().contains(&item),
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
                        Value::Bytes(b) => {
                            let byte = match as_byte(&val) {
                                Ok(v) => v,
                                Err(sig) => unwind_or_err!(sig),
                            };
                            b.borrow_mut().push(byte);
                            self.val_stack.push(Value::None);
                        }
                        _ => unwind_or_err!(Signal::Error(
                            "<PUSH> requires list or bytes operand".to_string()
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
                            if let Some(ref mut prof) = self.profiler
                                && let Some(st) = prof.stats.get_mut(chunk_id as usize)
                            {
                                st.allocs.list += 1;
                            }
                            self.val_stack
                                .push(Value::List(Rc::new(RefCell::new(items[s..e].to_vec()))));
                        }
                        Value::Bytes(b) => {
                            let items = b.borrow();
                            let len = items.len() as i64;
                            let s = clamp_slice_idx(start, len);
                            let e = clamp_slice_idx(end, len).max(s);
                            if let Some(ref mut prof) = self.profiler
                                && let Some(st) = prof.stats.get_mut(chunk_id as usize)
                            {
                                st.allocs.bytes += 1;
                            }
                            self.val_stack
                                .push(Value::Bytes(Rc::new(RefCell::new(items[s..e].to_vec()))));
                        }
                        Value::Str(st) => {
                            let chars: Vec<char> = st.chars().collect();
                            let len = chars.len() as i64;
                            let s = clamp_slice_idx(start, len);
                            let e = clamp_slice_idx(end, len).max(s);
                            let sliced: String = chars[s..e].iter().collect();
                            if let Some(ref mut prof) = self.profiler
                                && let Some(entry) = prof.stats.get_mut(chunk_id as usize)
                            {
                                entry.allocs.str += 1;
                            }
                            self.val_stack.push(Value::Str(Rc::from(sliced)));
                        }
                        _ => unwind_or_err!(Signal::Error(
                            "<SLICE> requires list, bytes, or string".to_string()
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
                    if let Some(ref mut prof) = self.profiler
                        && let Some(e) = prof.stats.get_mut(chunk_id as usize)
                    {
                        e.allocs.str += 1;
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
                let consts_snap = Arc::new(self.snapshot_consts());
                let live_stdout = self.live_stdout;
                let n = send_tasks.len();

                let outcomes: Vec<(Result<SendVal, SendSignal>, Vec<String>)> =
                    thread::scope(|scope| {
                        let handles: Vec<_> = send_tasks
                            .into_iter()
                            .map(|st| {
                                let prog = Arc::clone(&program);
                                let tbl = tables_snap.clone();
                                let csnap = Arc::clone(&consts_snap);
                                let c = Arc::clone(&cancel);
                                scope.spawn(move || {
                                    let mut worker = Vm::new_worker(tbl, prog, Arc::clone(&c), live_stdout, &csnap);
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
                let consts_snap = Arc::new(self.snapshot_consts());
                let live_stdout = self.live_stdout;

                let winner: Option<(Result<SendVal, SendSignal>, Vec<String>)> =
                    thread::scope(|scope| {
                        let (tx, rx) = mpsc::channel();
                        for st in send_tasks {
                            let prog = Arc::clone(&program);
                            let tbl = tables_snap.clone();
                            let csnap = Arc::clone(&consts_snap);
                            let c = Arc::clone(&cancel);
                            let tx = tx.clone();
                            scope.spawn(move || {
                                let mut worker = Vm::new_worker(tbl, prog, Arc::clone(&c), live_stdout, &csnap);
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
            // #82 task.timeout(ms, fn) -> runs closure with cooperative cancellation after `ms` ms
            82 => {
                let ms_val = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::Int(0)
                };
                let task = if arg_len >= 2 {
                    std::mem::replace(&mut self.val_stack[arg_base + 1], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let ms = as_i64(&ms_val)?.max(0) as u64;
                let deadline = Instant::now() + Duration::from_millis(ms);
                let parent_cancel = self.cancel.clone();

                if let Some(send_task) = to_send_val(&task, &self.module.tables) {
                    let cancel = Arc::new(AtomicBool::new(false));
                    let program = Arc::clone(&self.program);
                    let tables_snap = self.module.tables.clone();
                    let consts_snap = self.snapshot_consts();
                    let live_stdout = self.live_stdout;

                    let outcome: Option<(Result<SendVal, SendSignal>, Vec<String>)> =
                        thread::scope(|scope| {
                            let (tx, rx) = mpsc::channel();
                            let c = Arc::clone(&cancel);
                            scope.spawn(move || {
                                let mut worker =
                                    Vm::new_worker(tables_snap, program, Arc::clone(&c), live_stdout, &consts_snap);
                                let task_val = from_send_val(send_task, &mut worker.module.tables);
                                let res = match worker.call_value(task_val, vec![]) {
                                    Ok(v) => match to_send_val(&v, &worker.module.tables) {
                                        Some(sv) => Ok(sv),
                                        None => Err(SendSignal::Error(
                                            "task.timeout result contains non-sendable mutable box"
                                                .to_string(),
                                        )),
                                    },
                                    Err(sig) => Err(to_send_signal(sig, &worker.module.tables)),
                                };
                                let _ = tx.send((res, worker.stdout));
                            });
                            loop {
                                if parent_cancel
                                    .as_ref()
                                    .is_some_and(|pc| pc.load(Ordering::Relaxed))
                                {
                                    cancel.store(true, Ordering::Release);
                                    return Some((Err(SendSignal::Cancelled), Vec::new()));
                                }
                                let now = Instant::now();
                                if now >= deadline {
                                    cancel.store(true, Ordering::Release);
                                    return None;
                                }
                                let rem = deadline.saturating_duration_since(now);
                                let wait = if parent_cancel.is_some() {
                                    rem.min(Duration::from_millis(5))
                                } else {
                                    rem
                                };
                                match rx.recv_timeout(wait) {
                                    Ok(pair) => return Some(pair),
                                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                                    Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                                }
                            }
                        });

                    return match outcome {
                        Some((Ok(sv), out_lines)) => {
                            self.stdout.extend(out_lines);
                            Ok(from_send_val(sv, &mut self.module.tables))
                        }
                        Some((Err(sig), out_lines)) => {
                            self.stdout.extend(out_lines);
                            Err(from_send_signal(sig, &mut self.module.tables))
                        }
                        None => Err(Signal::Throw(Value::Str(Rc::from("task.timeout")))),
                    };
                }

                // Fallback for closures capturing outer mutable <BOX>: cooperative timer thread
                let timer_cancel = Arc::new(AtomicBool::new(false));
                let done = Arc::new(AtomicBool::new(false));
                let prev_cancel = self.cancel.replace(Arc::clone(&timer_cancel));
                let res = thread::scope(|scope| {
                    let tc = Arc::clone(&timer_cancel);
                    let dn = Arc::clone(&done);
                    let pc = parent_cancel.clone();
                    scope.spawn(move || {
                        while !dn.load(Ordering::Acquire) {
                            if pc.as_ref().is_some_and(|p| p.load(Ordering::Relaxed))
                                || Instant::now() >= deadline
                            {
                                tc.store(true, Ordering::Release);
                                break;
                            }
                            let rem = deadline.saturating_duration_since(Instant::now());
                            thread::sleep(rem.min(Duration::from_millis(5)));
                        }
                    });
                    let r = self.call_value(task, vec![]);
                    done.store(true, Ordering::Release);
                    r
                });
                self.cancel = prev_cancel;
                return match res {
                    Err(Signal::Cancelled) => {
                        if parent_cancel
                            .as_ref()
                            .is_some_and(|p| p.load(Ordering::Relaxed))
                        {
                            Err(Signal::Cancelled)
                        } else {
                            Err(Signal::Throw(Value::Str(Rc::from("task.timeout"))))
                        }
                    }
                    other => other,
                };
            }
            // #90 atom.swap(a, fn) -> atomically apply `fn(cur)` under mutex and return new value
            90 => {
                let atom_val = if arg_len >= 1 {
                    std::mem::replace(&mut self.val_stack[arg_base], Value::None)
                } else {
                    Value::None
                };
                let func = if arg_len >= 2 {
                    std::mem::replace(&mut self.val_stack[arg_base + 1], Value::None)
                } else {
                    Value::None
                };
                self.val_stack.truncate(arg_base);
                let Value::Atom(atom) = atom_val else {
                    return Err(Signal::Error("atom.swap expects an atom handle".to_string()));
                };
                let mut guard = atom.inner.lock().unwrap();
                let cur = from_send_val(guard.clone(), &mut self.module.tables);
                let next_val = self.call_unary(&func, cur)?;
                let Some(next_sv) = to_send_val(&next_val, &self.module.tables) else {
                    return Err(Signal::Error(
                        "atom.swap result contains non-sendable value".to_string(),
                    ));
                };
                *guard = next_sv;
                drop(guard);
                return Ok(next_val);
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
            // #13 sin(x)
            13 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_f64(args.first().unwrap_or(&Value::Int(0))).map(|f| Value::Float(f.sin()))
            }
            // #14 cos(x)
            14 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_f64(args.first().unwrap_or(&Value::Int(0))).map(|f| Value::Float(f.cos()))
            }
            // #15 atan2(y, x)
            15 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (
                    as_f64(args.first().unwrap_or(&Value::Int(0))),
                    as_f64(args.get(1).unwrap_or(&Value::Int(0))),
                ) {
                    (Ok(y), Ok(x)) => Ok(Value::Float(y.atan2(x))),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #24 sum (borrows list/set directly, zero clone!)
            24 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    Some(Value::List(l)) => {
                        let items = l.borrow();
                        sum_slice(&items)
                    }
                    Some(Value::Set(s)) => {
                        let items = s.borrow();
                        sum_slice(&items.items)
                    }
                    Some(Value::Range(a, b)) => {
                        let n = (*b - *a).max(0);
                        Ok(Value::Int(n * (*a + *b - 1) / 2))
                    }
                    _ => Err(Signal::Error("expected list, set, or range".to_string())),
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
            // #26 take (borrows list/bytes directly!)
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
                        Some(Value::Bytes(b)) => {
                            let items = b.borrow();
                            let k = n.min(items.len());
                            Ok(Value::Bytes(Rc::new(RefCell::new(items[..k].to_vec()))))
                        }
                        Some(other) => {
                            let items = collect_iterable(other.clone())?;
                            Ok(Value::List(Rc::new(RefCell::new(
                                items.into_iter().take(n).collect(),
                            ))))
                        }
                        None => Err(Signal::Error("expected list, bytes, or range".to_string())),
                    }
                })
            }
            // #27 drop (borrows list/bytes directly!)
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
                        Some(Value::Bytes(b)) => {
                            let items = b.borrow();
                            let s = n.min(items.len());
                            Ok(Value::Bytes(Rc::new(RefCell::new(items[s..].to_vec()))))
                        }
                        Some(other) => {
                            let items = collect_iterable(other.clone())?;
                            Ok(Value::List(Rc::new(RefCell::new(
                                items.into_iter().skip(n).collect(),
                            ))))
                        }
                        None => Err(Signal::Error("expected list, bytes, or range".to_string())),
                    }
                })
            }
            // #28 concat
            28 => {
                if arg_len >= 2
                    && (0..arg_len)
                        .all(|i| matches!(self.val_stack[arg_base + i], Value::Bytes(_)))
                {
                    let mut out = Vec::new();
                    for i in 0..arg_len {
                        if let Value::Bytes(b) = &self.val_stack[arg_base + i] {
                            out.extend_from_slice(&b.borrow());
                        }
                    }
                    Ok(Value::Bytes(Rc::new(RefCell::new(out))))
                } else {
                    let mut out = Vec::new();
                    if arg_len == 1 {
                        let col = std::mem::replace(&mut self.val_stack[arg_base], Value::None);
                        collect_iterable(col).map(|outer| {
                            if !outer.is_empty()
                                && outer.iter().all(|item| matches!(item, Value::Bytes(_)))
                            {
                                let mut bout = Vec::new();
                                for item in outer {
                                    if let Value::Bytes(b) = item {
                                        bout.extend_from_slice(&b.borrow());
                                    }
                                }
                                Value::Bytes(Rc::new(RefCell::new(bout)))
                            } else {
                                for item in outer {
                                    match item {
                                        Value::List(l) => out.extend(l.borrow().iter().cloned()),
                                        Value::Bytes(b) => out
                                            .extend(b.borrow().iter().map(|&x| Value::Int(x as i64))),
                                        Value::Range(a, b) => out.extend((a..b).map(Value::Int)),
                                        other => out.push(other),
                                    }
                                }
                                Value::List(Rc::new(RefCell::new(out)))
                            }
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
            }
            // #29 rev (reverse list, bytes, or string)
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
                    Value::Bytes(b) => {
                        let mut out = b.borrow().clone();
                        out.reverse();
                        Ok(Value::Bytes(Rc::new(RefCell::new(out))))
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
                    (Some(Value::Bytes(b)), Some(Value::Int(v))) if (0..=255).contains(v) => Ok(b
                        .borrow()
                        .iter()
                        .position(|&x| x == *v as u8)
                        .map(|i| Value::Int(i as i64))
                        .unwrap_or(Value::None)),
                    (Some(Value::Bytes(b)), Some(Value::Bytes(sub))) => {
                        let hay = b.borrow();
                        let needle = sub.borrow();
                        if needle.is_empty() {
                            Ok(Value::Int(0))
                        } else {
                            Ok(hay
                                .windows(needle.len())
                                .position(|w| w == needle.as_slice())
                                .map(|i| Value::Int(i as i64))
                                .unwrap_or(Value::None))
                        }
                    }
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
            // #42 chr(code) -> single-character UTF-8 str
            42 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_i64(args.first().unwrap_or(&Value::None)).and_then(|code| {
                    u32::try_from(code)
                        .ok()
                        .and_then(char::from_u32)
                        .map(|c| Value::Str(Rc::from(c.to_string())))
                        .ok_or_else(|| {
                            Signal::Error(format!("chr: invalid Unicode scalar value {code}"))
                        })
                })
            }
            // #43 ord(s) -> Unicode codepoint int (or none if empty)
            43 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_str(args.first()).map(|s| match s.chars().next() {
                    Some(c) => Value::Int(c as i64),
                    None => Value::None,
                })
            }
            // #44 str.lines(s) -> list of lines stripping \r\n and \n
            44 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_str(args.first()).map(|s| {
                    let items: Vec<Value> = s.lines().map(|l| Value::Str(Rc::from(l))).collect();
                    Value::List(Rc::new(RefCell::new(items)))
                })
            }
            // #45 net.read(sock, max_bytes, timeout_ms?) -> bytes
            45 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let sock = match args.first() {
                    Some(Value::TcpStream(s)) => s.clone(),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "net.read expects a TCP socket handle",
                        )));
                    }
                };
                let max_bytes = match args.get(1) {
                    Some(v) => as_i64(v)?.max(0) as usize,
                    None => 4096,
                };
                let timeout_ms = match args.get(2) {
                    Some(Value::None) | None => None,
                    Some(v) => Some(as_i64(v)?.max(1) as u64),
                };
                match sock.read(max_bytes, timeout_ms, self.cancel.as_deref()) {
                    Ok(buf) => Ok(Value::Bytes(Rc::new(RefCell::new(buf)))),
                    Err(NetErr::Cancelled) => Err(Signal::Cancelled),
                    Err(NetErr::Failed(msg)) => Err(Signal::Throw(Value::str_val(&msg))),
                }
            }
            // #46 net.write(sock, data) -> bytes written (int)
            46 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let sock = match args.first() {
                    Some(Value::TcpStream(s)) => s.clone(),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "net.write expects a TCP socket handle",
                        )));
                    }
                };
                let data: Vec<u8> = match args.get(1) {
                    Some(Value::Bytes(b)) => b.borrow().clone(),
                    Some(Value::Str(s)) => s.as_bytes().to_vec(),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "net.write expects bytes or str data",
                        )));
                    }
                };
                match sock.write(&data, self.cancel.as_deref()) {
                    Ok(n) => Ok(Value::Int(n as i64)),
                    Err(NetErr::Cancelled) => Err(Signal::Cancelled),
                    Err(NetErr::Failed(msg)) => Err(Signal::Throw(Value::str_val(&msg))),
                }
            }
            // #47 net.close(sock_or_listener) -> none
            47 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    Some(Value::TcpStream(s)) => {
                        s.close();
                        Ok(Value::None)
                    }
                    Some(Value::TcpListener(l)) => {
                        l.close();
                        Ok(Value::None)
                    }
                    _ => Err(Signal::Throw(Value::str_val(
                        "net.close expects a TCP socket or listener handle",
                    ))),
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
            // #49..=#52 | #57 http.get / post / put / del / patch
            49..=52 | 57 => {
                let method = match id {
                    49 => "GET",
                    50 => "POST",
                    51 => "PUT",
                    52 => "DELETE",
                    57 => "PATCH",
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
            // #54 http.send(status, body [, headers])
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
                let headers = if arg_len >= 3 {
                    Some(self.val_stack[arg_base + 2].clone())
                } else {
                    None
                };
                let k_status = self.module.tables.intern_key("status");
                let k_body = self.module.tables.intern_key("body");
                let mut fields = vec![(k_status, status), (k_body, body)];
                if let Some(hdrs) = headers {
                    let k_headers = self.module.tables.intern_key("headers");
                    fields.push((k_headers, hdrs));
                }
                Ok(Value::Rec(Rc::new(RefCell::new(fields))))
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
            // #58 http.use(fn) -> register router middleware `fn req next -> resp`
            58 => {
                let mw = if arg_len >= 1 {
                    self.val_stack[arg_base].clone()
                } else {
                    Value::None
                };
                match mw {
                    Value::FnRef(_) | Value::Closure(_) => {
                        self.middlewares.push(mw);
                        Ok(Value::None)
                    }
                    _ => Err(Signal::Error(
                        "http.use expects a middleware function".to_string(),
                    )),
                }
            }
            // #59 url.encode(s) -> RFC 3986 percent-encoded str
            59 => as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                .map(|s| Value::Str(Rc::from(url_encode(s)))),
            // #60 url.decode(s) -> percent-decoded str (throws on invalid escape/UTF-8)
            60 => as_str(self.val_stack[arg_base..arg_base + arg_len].first()).and_then(|s| {
                url_decode(s)
                    .map(|dec| Value::Str(Rc::from(dec)))
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e))))
            }),
            // #61 net.tcp_connect(host, port, timeout_ms?) -> opaque TcpStream handle
            61 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let host = as_str(args.first())?.to_string();
                let port_i = as_i64(args.get(1).unwrap_or(&Value::None))?;
                let port = u16::try_from(port_i).map_err(|_| {
                    Signal::Throw(Value::str_val(&format!(
                        "net.tcp_connect: invalid port {port_i}"
                    )))
                })?;
                let timeout_ms = match args.get(2) {
                    Some(Value::None) | None => None,
                    Some(v) => Some(as_i64(v)?.max(1) as u64),
                };
                match tcp_connect(&host, port, timeout_ms, self.cancel.as_deref()) {
                    Ok(sock) => Ok(Value::TcpStream(sock)),
                    Err(NetErr::Cancelled) => Err(Signal::Cancelled),
                    Err(NetErr::Failed(msg)) => Err(Signal::Throw(Value::str_val(&msg))),
                }
            }
            // #62 net.tcp_listen(host, port) -> opaque TcpListener handle
            62 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let host = as_str(args.first())?.to_string();
                let port_i = as_i64(args.get(1).unwrap_or(&Value::None))?;
                let port = u16::try_from(port_i).map_err(|_| {
                    Signal::Throw(Value::str_val(&format!(
                        "net.tcp_listen: invalid port {port_i}"
                    )))
                })?;
                match SharedTcpListener::listen(&host, port) {
                    Ok(l) => Ok(Value::TcpListener(l)),
                    Err(NetErr::Cancelled) => Err(Signal::Cancelled),
                    Err(NetErr::Failed(msg)) => Err(Signal::Throw(Value::str_val(&msg))),
                }
            }
            // #63 net.tcp_accept(listener, timeout_ms?) -> opaque TcpStream handle
            63 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let listener = match args.first() {
                    Some(Value::TcpListener(l)) => l.clone(),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "net.tcp_accept expects a TCP listener handle",
                        )));
                    }
                };
                let timeout_ms = match args.get(1) {
                    Some(Value::None) | None => None,
                    Some(v) => Some(as_i64(v)?.max(1) as u64),
                };
                match listener.accept(timeout_ms, self.cancel.as_deref()) {
                    Ok(sock) => Ok(Value::TcpStream(sock)),
                    Err(NetErr::Cancelled) => Err(Signal::Cancelled),
                    Err(NetErr::Failed(msg)) => Err(Signal::Throw(Value::str_val(&msg))),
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
            // #75 fs.read_bytes(path) -> bytes
            75 => as_str(self.val_stack[arg_base..arg_base + arg_len].first()).and_then(|path| {
                std::fs::read(path)
                    .map(|raw| Value::Bytes(Rc::new(RefCell::new(raw))))
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string()))))
            }),
            // #76 fs.write_bytes(path, bytes_or_str) -> none
            76 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (as_str(args.first()), args.get(1)) {
                    (Ok(path), Some(Value::Bytes(b))) => std::fs::write(path, &*b.borrow())
                        .map(|()| Value::None)
                        .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string())))),
                    (Ok(path), Some(Value::Str(s))) => std::fs::write(path, s.as_bytes())
                        .map(|()| Value::None)
                        .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string())))),
                    (Err(e), _) => Err(e),
                    _ => Err(Signal::Error(
                        "fs.write_bytes expects (path: str, data: bytes|str)".to_string(),
                    )),
                }
            }
            // #77 fs.remove(path) -> none (removes file or directory recursively)
            77 => as_str(self.val_stack[arg_base..arg_base + arg_len].first()).and_then(|path| {
                let p = std::path::Path::new(path);
                let res = if p.is_dir() {
                    std::fs::remove_dir_all(p)
                } else {
                    std::fs::remove_file(p)
                };
                res.map(|()| Value::None)
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string()))))
            }),
            // #78 fs.mkdir(path) -> none (recursive create_dir_all)
            78 => as_str(self.val_stack[arg_base..arg_base + arg_len].first()).and_then(|path| {
                std::fs::create_dir_all(path)
                    .map(|()| Value::None)
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string()))))
            }),
            // #79 fs.stat(path) -> {size, is_dir, is_file, modified_ms}
            79 => {
                let path = as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                    .map(str::to_string);
                match path {
                    Ok(path) => match std::fs::metadata(&path) {
                        Ok(meta) => {
                            let modified_ms = meta
                                .modified()
                                .ok()
                                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                                .map(|d| d.as_millis() as i64)
                                .unwrap_or(0);
                            let k_size = self.module.tables.intern_key("size");
                            let k_is_dir = self.module.tables.intern_key("is_dir");
                            let k_is_file = self.module.tables.intern_key("is_file");
                            let k_mod = self.module.tables.intern_key("modified_ms");
                            Ok(Value::Rec(Rc::new(RefCell::new(vec![
                                (k_size, Value::Int(meta.len() as i64)),
                                (k_is_dir, Value::Bool(meta.is_dir())),
                                (k_is_file, Value::Bool(meta.is_file())),
                                (k_mod, Value::Int(modified_ms)),
                            ]))))
                        }
                        Err(e) => Err(Signal::Throw(Value::Str(Rc::from(e.to_string())))),
                    },
                    Err(e) => Err(e),
                }
            }
            // #83 chan.new([cap]) -> bounded or unbounded channel handle
            83 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    None | Some(Value::None) => Ok(Value::Chan(SharedChan::new(None))),
                    Some(v) => as_i64(v).and_then(|cap| {
                        if cap <= 0 {
                            Err(Signal::Error(
                                "chan.new capacity must be a positive integer".to_string(),
                            ))
                        } else {
                            Ok(Value::Chan(SharedChan::new(Some(cap as usize))))
                        }
                    }),
                }
            }
            // #84 chan.send(ch, val) -> bool (true if sent, false if closed)
            84 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Chan(ch)), Some(val)) => {
                        let ch = ch.clone();
                        match to_send_val(val, &self.module.tables) {
                            Some(sv) => ch.send(sv, self.cancel.as_deref()).map(Value::Bool),
                            None => Err(Signal::Error(
                                "chan.send value contains non-sendable mutable box or cycle"
                                    .to_string(),
                            )),
                        }
                    }
                    _ => Err(Signal::Error("chan.send expects (chan, value)".to_string())),
                }
            }
            // #85 chan.recv(ch [, timeout_ms]) -> value or none on close/timeout
            85 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    Some(Value::Chan(ch)) => {
                        let ch = ch.clone();
                        let timeout_ms = match args.get(1) {
                            None | Some(Value::None) => Ok(None),
                            Some(v) => as_i64(v).map(|ms| Some(ms.max(0) as u64)),
                        };
                        match timeout_ms {
                            Ok(tm) => ch.recv(tm, self.cancel.as_deref()).map(|opt| match opt {
                                Some(sv) => from_send_val(sv, &mut self.module.tables),
                                None => Value::None,
                            }),
                            Err(e) => Err(e),
                        }
                    }
                    _ => Err(Signal::Error(
                        "chan.recv expects (chan [, timeout_ms])".to_string(),
                    )),
                }
            }
            // #86 chan.close(ch) -> none
            86 => match self.val_stack[arg_base..arg_base + arg_len].first() {
                Some(Value::Chan(ch)) => {
                    ch.close();
                    Ok(Value::None)
                }
                _ => Err(Signal::Error("chan.close expects a chan handle".to_string())),
            },
            // #87 atom.new(val) -> thread-safe atomic cell handle
            87 => {
                let val = self.val_stack[arg_base..arg_base + arg_len]
                    .first()
                    .unwrap_or(&Value::None);
                match to_send_val(val, &self.module.tables) {
                    Some(sv) => Ok(Value::Atom(SharedAtom::new(sv))),
                    None => Err(Signal::Error(
                        "atom.new value contains non-sendable mutable box or cycle".to_string(),
                    )),
                }
            }
            // #88 atom.get(a) -> current value
            88 => match self.val_stack[arg_base..arg_base + arg_len].first() {
                Some(Value::Atom(a)) => {
                    let sv = a.inner.lock().unwrap().clone();
                    Ok(from_send_val(sv, &mut self.module.tables))
                }
                _ => Err(Signal::Error("atom.get expects an atom handle".to_string())),
            },
            // #89 atom.set(a, val) -> val
            89 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Atom(a)), Some(val)) => {
                        match to_send_val(val, &self.module.tables) {
                            Some(sv) => {
                                *a.inner.lock().unwrap() = sv;
                                Ok(val.clone())
                            }
                            None => Err(Signal::Error(
                                "atom.set value contains non-sendable mutable box or cycle"
                                    .to_string(),
                            )),
                        }
                    }
                    _ => Err(Signal::Error("atom.set expects (atom, value)".to_string())),
                }
            }
            // #91 re.compile(pattern) -> regex (T:14)
            91 => {
                let pat = as_str(self.val_stack[arg_base..arg_base + arg_len].first())?;
                CompiledRegex::compile(pat)
                    .map(|r| Value::Regex(Arc::new(r)))
                    .map_err(|e| Signal::Throw(Value::str_val(&e)))
            }
            // #92 re.match(pat_or_re, text) -> bool
            92 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let re = match args.first() {
                    Some(Value::Regex(r)) => Arc::clone(r),
                    Some(Value::Str(p)) => Arc::new(
                        CompiledRegex::compile(p)
                            .map_err(|e| Signal::Throw(Value::str_val(&e)))?,
                    ),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "re.match expects (regex_or_str, text)",
                        )));
                    }
                };
                let text = as_str(args.get(1))?;
                Ok(Value::Bool(re.is_match(text)))
            }
            // #93 re.find(pat_or_re, text) -> {text, start, end, groups} or none
            93 => {
                let re = match self.val_stack[arg_base..arg_base + arg_len].first() {
                    Some(Value::Regex(r)) => Arc::clone(r),
                    Some(Value::Str(p)) => Arc::new(
                        CompiledRegex::compile(p)
                            .map_err(|e| Signal::Throw(Value::str_val(&e)))?,
                    ),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "re.find expects (regex_or_str, text)",
                        )));
                    }
                };
                let text = as_str(self.val_stack[arg_base..arg_base + arg_len].get(1))?.to_string();
                match re.find(&text) {
                    Some(m) => Ok(regex_match_to_value(m, &mut self.module.tables)),
                    None => Ok(Value::None),
                }
            }
            // #94 re.find_all(pat_or_re, text) -> list of {text, start, end, groups}
            94 => {
                let re = match self.val_stack[arg_base..arg_base + arg_len].first() {
                    Some(Value::Regex(r)) => Arc::clone(r),
                    Some(Value::Str(p)) => Arc::new(
                        CompiledRegex::compile(p)
                            .map_err(|e| Signal::Throw(Value::str_val(&e)))?,
                    ),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "re.find_all expects (regex_or_str, text)",
                        )));
                    }
                };
                let text = as_str(self.val_stack[arg_base..arg_base + arg_len].get(1))?.to_string();
                let matches: Vec<Value> = re
                    .find_all(&text)
                    .into_iter()
                    .map(|m| regex_match_to_value(m, &mut self.module.tables))
                    .collect();
                Ok(Value::List(Rc::new(RefCell::new(matches))))
            }
            // #95 re.replace(pat_or_re, text, replacement) -> str
            95 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let re = match args.first() {
                    Some(Value::Regex(r)) => Arc::clone(r),
                    Some(Value::Str(p)) => Arc::new(
                        CompiledRegex::compile(p)
                            .map_err(|e| Signal::Throw(Value::str_val(&e)))?,
                    ),
                    _ => {
                        return Err(Signal::Throw(Value::str_val(
                            "re.replace expects (regex_or_str, text, replacement)",
                        )));
                    }
                };
                let text = as_str(args.get(1))?;
                let repl = as_str(args.get(2))?;
                Ok(Value::Str(Rc::from(re.replace_all(text, repl))))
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
            // #100 pop(list_or_bytes) -> last element or none
            100 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    Some(Value::List(l)) => Ok(l.borrow_mut().pop().unwrap_or(Value::None)),
                    Some(Value::Bytes(b)) => Ok(b
                        .borrow_mut()
                        .pop()
                        .map(|x| Value::Int(x as i64))
                        .unwrap_or(Value::None)),
                    _ => Err(Signal::Error("pop expects a list or bytes".to_string())),
                }
            }
            // #101 del(col, key_or_idx) -> removed value or none
            101 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Dict(d)), Some(key)) => {
                        let idx = d.borrow().find_index(key);
                        Ok(idx
                            .and_then(|i| d.borrow_mut().remove_at(i))
                            .unwrap_or(Value::None))
                    }
                    (Some(Value::List(l)), Some(Value::Int(i))) => {
                        let mut items = l.borrow_mut();
                        if let Some(ui) = resolve_index(*i, items.len()) {
                            Ok(items.remove(ui))
                        } else {
                            Ok(Value::None)
                        }
                    }
                    (Some(Value::Bytes(b)), Some(Value::Int(i))) => {
                        let mut items = b.borrow_mut();
                        if let Some(ui) = resolve_index(*i, items.len()) {
                            Ok(Value::Int(items.remove(ui) as i64))
                        } else {
                            Ok(Value::None)
                        }
                    }
                    (Some(Value::Set(s)), Some(val)) => {
                        let idx = s.borrow().find_index(val);
                        Ok(idx
                            .and_then(|i| s.borrow_mut().remove_at(i))
                            .unwrap_or(Value::None))
                    }
                    _ => Err(Signal::Error(
                        "del expects (dict, key), (set, val), (list, int), or (bytes, int)"
                            .to_string(),
                    )),
                }
            }
            // #102 io.stdin() -> read all UTF-8 text from stdin
            102 => {
                let mut s = String::new();
                let res = if let Some(cur) = self.stdin_override.as_mut() {
                    cur.read_to_string(&mut s)
                } else {
                    std::io::stdin().read_to_string(&mut s)
                };
                res.map(|_| Value::Str(Rc::from(s)))
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string()))))
            }
            // #103 io.read_line() -> next line from stdin (without trailing newline) or none on EOF
            103 => {
                let mut line = String::new();
                let res = if let Some(cur) = self.stdin_override.as_mut() {
                    cur.read_line(&mut line)
                } else {
                    std::io::stdin().read_line(&mut line)
                };
                match res {
                    Ok(0) => Ok(Value::None),
                    Ok(_) => {
                        if line.ends_with('\n') {
                            line.pop();
                            if line.ends_with('\r') {
                                line.pop();
                            }
                        }
                        Ok(Value::Str(Rc::from(line)))
                    }
                    Err(e) => Err(Signal::Throw(Value::Str(Rc::from(e.to_string())))),
                }
            }
            // #104 proc.run(cmd [, args [, opts]]) -> {status, ok, stdout, stderr}
            104 => {
                let cmd_name = as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                    .map(str::to_string);
                let cmd_args = if arg_len >= 2 {
                    match &self.val_stack[arg_base + 1] {
                        Value::List(l) => {
                            let mut out = Vec::new();
                            for item in l.borrow().iter() {
                                out.push(item.format_with_tables(&self.module.tables));
                            }
                            Ok(out)
                        }
                        Value::None => Ok(Vec::new()),
                        _ => Err(Signal::Error("proc.run args must be a list".to_string())),
                    }
                } else {
                    Ok(Vec::new())
                };
                let opts_val = if arg_len >= 3 {
                    Some(self.val_stack[arg_base + 2].clone())
                } else {
                    None
                };
                match (cmd_name, cmd_args) {
                    (Ok(cmd_name), Ok(cmd_args)) => {
                        let mut command = Command::new(&cmd_name);
                        command.args(&cmd_args);
                        let mut stdin_bytes: Option<Vec<u8>> = None;
                        if let Some(opts) = opts_val {
                            let get_opt = |name: &str| -> Option<Value> {
                                match &opts {
                                    Value::Rec(r) => {
                                        let kid = self.module.tables.lookup_key(name)?;
                                        r.borrow()
                                            .iter()
                                            .find(|(k, _)| *k == kid)
                                            .map(|(_, v)| v.clone())
                                    }
                                    Value::Dict(d) => {
                                        d.borrow().get(&Value::str_val(name)).cloned()
                                    }
                                    _ => None,
                                }
                            };
                            if let Some(Value::Str(cwd)) = get_opt("cwd") {
                                command.current_dir(cwd.as_ref());
                            }
                            if let Some(env_v) = get_opt("env") {
                                match env_v {
                                    Value::Rec(r) => {
                                        for (kid, v) in r.borrow().iter() {
                                            if let Some(k) =
                                                self.module.tables.keys.get(*kid as usize)
                                            {
                                                command.env(
                                                    k,
                                                    v.format_with_tables(&self.module.tables),
                                                );
                                            }
                                        }
                                    }
                                    Value::Dict(d) => {
                                        for (k, v) in d.borrow().iter() {
                                            command.env(
                                                k.format_with_tables(&self.module.tables),
                                                v.format_with_tables(&self.module.tables),
                                            );
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if let Some(sin) = get_opt("stdin") {
                                match sin {
                                    Value::Str(s) => stdin_bytes = Some(s.as_bytes().to_vec()),
                                    Value::Bytes(b) => stdin_bytes = Some(b.borrow().clone()),
                                    _ => {}
                                }
                            }
                        }
                        let output_res = if let Some(input) = stdin_bytes {
                            command
                                .stdin(std::process::Stdio::piped())
                                .stdout(std::process::Stdio::piped())
                                .stderr(std::process::Stdio::piped())
                                .spawn()
                                .and_then(|mut child| {
                                    if let Some(mut child_stdin) = child.stdin.take() {
                                        let _ = child_stdin.write_all(&input);
                                    }
                                    child.wait_with_output()
                                })
                        } else {
                            command.output()
                        };
                        match output_res {
                            Ok(out) => {
                                let code = out.status.code().unwrap_or(-1) as i64;
                                let ok = out.status.success();
                                let stdout_s = String::from_utf8_lossy(&out.stdout).into_owned();
                                let stderr_s = String::from_utf8_lossy(&out.stderr).into_owned();
                                let k_status = self.module.tables.intern_key("status");
                                let k_ok = self.module.tables.intern_key("ok");
                                let k_stdout = self.module.tables.intern_key("stdout");
                                let k_stderr = self.module.tables.intern_key("stderr");
                                Ok(Value::Rec(Rc::new(RefCell::new(vec![
                                    (k_status, Value::Int(code)),
                                    (k_ok, Value::Bool(ok)),
                                    (k_stdout, Value::Str(Rc::from(stdout_s))),
                                    (k_stderr, Value::Str(Rc::from(stderr_s))),
                                ]))))
                            }
                            Err(e) => Err(Signal::Throw(Value::Str(Rc::from(e.to_string())))),
                        }
                    }
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #105 proc.exit(code) -> unwind defers and exit with status code
            105 => {
                let code = self.val_stack[arg_base..arg_base + arg_len]
                    .first()
                    .map(as_i64)
                    .transpose();
                match code {
                    Ok(c) => Err(Signal::Exit(c.unwrap_or(0) as i32)),
                    Err(e) => Err(e),
                }
            }
            // #106 bytes.new(n_or_list) -> bytes
            106 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    None => Ok(Value::Bytes(Rc::new(RefCell::new(Vec::new())))),
                    Some(Value::Int(n)) => {
                        if *n < 0 {
                            Err(Signal::Error(
                                "bytes.new length must be non-negative".to_string(),
                            ))
                        } else {
                            Ok(Value::Bytes(Rc::new(RefCell::new(vec![0u8; *n as usize]))))
                        }
                    }
                    Some(Value::List(l)) => {
                        let items = l.borrow();
                        let mut out = Vec::with_capacity(items.len());
                        let mut err = None;
                        for item in items.iter() {
                            match as_byte(item) {
                                Ok(b) => out.push(b),
                                Err(e) => {
                                    err = Some(e);
                                    break;
                                }
                            }
                        }
                        if let Some(e) = err {
                            Err(e)
                        } else {
                            Ok(Value::Bytes(Rc::new(RefCell::new(out))))
                        }
                    }
                    Some(Value::Bytes(b)) => {
                        Ok(Value::Bytes(Rc::new(RefCell::new(b.borrow().clone()))))
                    }
                    Some(Value::Str(s)) => {
                        Ok(Value::Bytes(Rc::new(RefCell::new(s.as_bytes().to_vec()))))
                    }
                    _ => Err(Signal::Error(
                        "bytes.new expects an int length, list of bytes, str, or bytes".to_string(),
                    )),
                }
            }
            // #107 bytes.from_str(s) -> UTF-8 bytes
            107 => as_str(self.val_stack[arg_base..arg_base + arg_len].first())
                .map(|s| Value::Bytes(Rc::new(RefCell::new(s.as_bytes().to_vec())))),
            // #108 bytes.to_str(b) -> UTF-8 str (throws on invalid UTF-8)
            108 => match self.val_stack[arg_base..arg_base + arg_len].first() {
                Some(Value::Bytes(b)) => String::from_utf8(b.borrow().clone())
                    .map(|s| Value::Str(Rc::from(s)))
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e.to_string())))),
                Some(Value::Str(s)) => Ok(Value::Str(Rc::clone(s))),
                _ => Err(Signal::Error("bytes.to_str expects bytes".to_string())),
            },
            // #109 bytes.b64_enc(bytes_or_str) -> base64 str
            109 => match self.val_stack[arg_base..arg_base + arg_len].first() {
                Some(Value::Bytes(b)) => Ok(Value::Str(Rc::from(b64_encode(&b.borrow())))),
                Some(Value::Str(s)) => Ok(Value::Str(Rc::from(b64_encode(s.as_bytes())))),
                _ => Err(Signal::Error(
                    "bytes.b64_enc expects bytes or str".to_string(),
                )),
            },
            // #110 bytes.b64_dec(s) -> bytes (throws on invalid base64)
            110 => as_str(self.val_stack[arg_base..arg_base + arg_len].first()).and_then(|s| {
                b64_decode(s)
                    .map(|raw| Value::Bytes(Rc::new(RefCell::new(raw))))
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e))))
            }),
            // #111 bytes.hex_enc(bytes_or_str) -> lowercase hex str
            111 => match self.val_stack[arg_base..arg_base + arg_len].first() {
                Some(Value::Bytes(b)) => Ok(Value::Str(Rc::from(hex_encode(&b.borrow())))),
                Some(Value::Str(s)) => Ok(Value::Str(Rc::from(hex_encode(s.as_bytes())))),
                _ => Err(Signal::Error(
                    "bytes.hex_enc expects bytes or str".to_string(),
                )),
            },
            // #112 bytes.hex_dec(s) -> bytes (throws on invalid hex)
            112 => as_str(self.val_stack[arg_base..arg_base + arg_len].first()).and_then(|s| {
                hex_decode(s)
                    .map(|raw| Value::Bytes(Rc::new(RefCell::new(raw))))
                    .map_err(|e| Signal::Throw(Value::Str(Rc::from(e))))
            }),
            // #113 log(x [, base]) -> natural log (or log_base(x))
            113 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match as_f64(args.first().unwrap_or(&Value::Int(0))) {
                    Ok(x) if x <= 0.0 || x.is_nan() => Err(Signal::Throw(Value::Str(Rc::from(
                        "log domain error: argument must be > 0",
                    )))),
                    Ok(x) => match args.get(1) {
                        None | Some(Value::None) => Ok(Value::Float(x.ln())),
                        Some(bv) => match as_f64(bv) {
                            Ok(b) if b <= 0.0 || b == 1.0 || b.is_nan() => Err(Signal::Throw(
                                Value::Str(Rc::from("log domain error: invalid base")),
                            )),
                            Ok(b) => Ok(Value::Float(x.log(b))),
                            Err(e) => Err(e),
                        },
                    },
                    Err(e) => Err(e),
                }
            }
            // #114 exp(x) -> e^x
            114 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                as_f64(args.first().unwrap_or(&Value::Int(0))).map(|f| Value::Float(f.exp()))
            }
            // #115 rand() -> uniform float in [0.0, 1.0)
            115 => Ok(Value::Float(csprng_f64())),
            // #116 crypto.sha256(str_or_bytes) -> 64-char lowercase hex str
            116 => match self.val_stack[arg_base..arg_base + arg_len].first() {
                Some(Value::Str(s)) => Ok(Value::Str(Rc::from(hex_encode(&sha256_raw(
                    s.as_bytes(),
                ))))),
                Some(Value::Bytes(b)) => Ok(Value::Str(Rc::from(hex_encode(&sha256_raw(
                    &b.borrow(),
                ))))),
                _ => Err(Signal::Error(
                    "crypto.sha256 expects str or bytes".to_string(),
                )),
            },
            // #117 crypto.hmac_sha256(key, msg) -> 64-char lowercase hex str
            117 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let key_bytes = match args.first() {
                    Some(Value::Str(s)) => Ok(s.as_bytes().to_vec()),
                    Some(Value::Bytes(b)) => Ok(b.borrow().clone()),
                    _ => Err(Signal::Error(
                        "crypto.hmac_sha256 expects (str|bytes, str|bytes)".to_string(),
                    )),
                };
                let msg_bytes = match args.get(1) {
                    Some(Value::Str(s)) => Ok(s.as_bytes().to_vec()),
                    Some(Value::Bytes(b)) => Ok(b.borrow().clone()),
                    _ => Err(Signal::Error(
                        "crypto.hmac_sha256 expects (str|bytes, str|bytes)".to_string(),
                    )),
                };
                match (key_bytes, msg_bytes) {
                    (Ok(k), Ok(m)) => Ok(Value::Str(Rc::from(hex_encode(&hmac_sha256_raw(&k, &m))))),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #118 crypto.random_bytes(n) -> n OS-CSPRNG bytes
            118 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match as_i64(args.first().unwrap_or(&Value::Int(0))) {
                    Ok(n) if n < 0 => Err(Signal::Error(
                        "crypto.random_bytes length must be non-negative".to_string(),
                    )),
                    Ok(n) => {
                        let mut buf = vec![0u8; n as usize];
                        fill_random_bytes(&mut buf)
                            .map(|()| Value::Bytes(Rc::new(RefCell::new(buf))))
                            .map_err(|e| Signal::Throw(Value::Str(Rc::from(e))))
                    }
                    Err(e) => Err(e),
                }
            }
            // #119 crypto.eq(a, b) -> constant-time equality on str/bytes
            119 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                let a_bytes = match args.first() {
                    Some(Value::Str(s)) => Ok(s.as_bytes().to_vec()),
                    Some(Value::Bytes(b)) => Ok(b.borrow().clone()),
                    _ => Err(Signal::Error(
                        "crypto.eq expects (str|bytes, str|bytes)".to_string(),
                    )),
                };
                let b_bytes = match args.get(1) {
                    Some(Value::Str(s)) => Ok(s.as_bytes().to_vec()),
                    Some(Value::Bytes(b)) => Ok(b.borrow().clone()),
                    _ => Err(Signal::Error(
                        "crypto.eq expects (str|bytes, str|bytes)".to_string(),
                    )),
                };
                match (a_bytes, b_bytes) {
                    (Ok(a), Ok(b)) => Ok(Value::Bool(constant_time_eq(&a, &b))),
                    (Err(e), _) | (_, Err(e)) => Err(e),
                }
            }
            // #120 set([iterable]) -> insertion-ordered hash set (T:11)
            120 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match args.first() {
                    None | Some(Value::None) => {
                        Ok(Value::Set(Rc::new(RefCell::new(OrderedSet::new()))))
                    }
                    Some(Value::Set(s)) => {
                        Ok(Value::Set(Rc::new(RefCell::new(s.borrow().clone()))))
                    }
                    Some(Value::Dict(d)) => {
                        let borrow = d.borrow();
                        let mut set = OrderedSet::with_capacity(borrow.len());
                        for (k, _) in borrow.iter() {
                            set.insert(k.clone());
                        }
                        Ok(Value::Set(Rc::new(RefCell::new(set))))
                    }
                    Some(other) => collect_iterable(other.clone()).map(|items| {
                        let mut set = OrderedSet::with_capacity(items.len());
                        for item in items {
                            set.insert(item);
                        }
                        Value::Set(Rc::new(RefCell::new(set)))
                    }),
                }
            }
            // #121 set.add(s, val) -> bool (true if newly inserted)
            121 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Set(s)), Some(val)) => {
                        let inserted = if matches!(val, Value::Str(_) | Value::Int(_)) {
                            s.borrow_mut().insert(val.clone())
                        } else {
                            let existing = s.borrow().find_non_primitive_index(val);
                            s.borrow_mut().insert_non_primitive(existing, val.clone())
                        };
                        Ok(Value::Bool(inserted))
                    }
                    _ => Err(Signal::Error("set.add expects (set, value)".to_string())),
                }
            }
            // #122 set.del(s, val) -> bool (true if present and removed)
            122 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Set(s)), Some(val)) => {
                        let idx = s.borrow().find_index(val);
                        let removed = idx.and_then(|i| s.borrow_mut().remove_at(i)).is_some();
                        Ok(Value::Bool(removed))
                    }
                    _ => Err(Signal::Error("set.del expects (set, value)".to_string())),
                }
            }
            // #123 set.union(a, b) -> new set
            123 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Set(a)), Some(Value::Set(b))) => {
                        let mut out = a.borrow().clone();
                        for v in b.borrow().iter() {
                            out.insert(v.clone());
                        }
                        Ok(Value::Set(Rc::new(RefCell::new(out))))
                    }
                    _ => Err(Signal::Error("set.union expects (set, set)".to_string())),
                }
            }
            // #124 set.inter(a, b) -> new set
            124 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Set(a)), Some(Value::Set(b))) => {
                        let ab = a.borrow();
                        let bb = b.borrow();
                        let mut out = OrderedSet::with_capacity(ab.len().min(bb.len()));
                        for v in ab.iter() {
                            if bb.contains(v) {
                                out.insert(v.clone());
                            }
                        }
                        Ok(Value::Set(Rc::new(RefCell::new(out))))
                    }
                    _ => Err(Signal::Error("set.inter expects (set, set)".to_string())),
                }
            }
            // #125 set.diff(a, b) -> new set
            125 => {
                let args = &self.val_stack[arg_base..arg_base + arg_len];
                match (args.first(), args.get(1)) {
                    (Some(Value::Set(a)), Some(Value::Set(b))) => {
                        let ab = a.borrow();
                        let bb = b.borrow();
                        let mut out = OrderedSet::with_capacity(ab.len());
                        for v in ab.iter() {
                            if !bb.contains(v) {
                                out.insert(v.clone());
                            }
                        }
                        Ok(Value::Set(Rc::new(RefCell::new(out))))
                    }
                    _ => Err(Signal::Error("set.diff expects (set, set)".to_string())),
                }
            }
            _ => Err(Signal::Error(format!("unimplemented intrinsic #{id}"))),
        };
        self.val_stack.truncate(arg_base);
        result
    }
}

type HttpReply = (i64, &'static str, Vec<(String, String)>, Vec<u8>);

struct HttpJob {
    method: String,
    path: String,
    query: String,
    headers: Vec<(String, String)>,
    content_type: Option<String>,
    raw_bytes: Option<Vec<u8>>,
    reply: mpsc::SyncSender<HttpReply>,
}

/// Handle one TCP connection on an I/O worker thread (supports HTTP/1.1 keep-alive & close,
/// zero `try_clone()`, zero per-request `BufReader` / `sync_channel` allocations).
fn serve_io_connection(
    mut stream: TcpStream,
    job_tx: &mpsc::Sender<HttpJob>,
    reply_tx: &mpsc::SyncSender<HttpReply>,
    reply_rx: &mpsc::Receiver<HttpReply>,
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
                    if read_buf.len() > MAX_HTTP_HEADER_BYTES {
                        let _ = stream.write_all(
                            b"HTTP/1.1 431 Request Header Fields Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                        return;
                    }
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
        let (path_s, query_s) = raw_target
            .split_once('?')
            .unwrap_or((raw_target, ""));
        let path = path_s.to_string();
        let query = query_s.to_string();

        let mut content_length: usize = 0;
        let mut invalid_content_length = false;
        let mut content_type: Option<String> = None;
        let mut keep_alive = version.ends_with("1.1");
        let mut req_headers: Vec<(String, String)> = Vec::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim();
                let vl = v.trim();
                req_headers.push((kl.to_ascii_lowercase(), vl.to_string()));
                if kl.eq_ignore_ascii_case("content-length") {
                    match vl.parse::<usize>() {
                        Ok(n) => content_length = n,
                        Err(_) => invalid_content_length = true,
                    }
                } else if kl.eq_ignore_ascii_case("content-type") {
                    content_type = Some(vl.to_string());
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

        if invalid_content_length {
            let _ = stream.write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        }
        if content_length > MAX_HTTP_BODY_BYTES {
            let _ = stream.write_all(
                b"HTTP/1.1 413 Payload Too Large\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        }

        let body_start = header_end + 4;
        let Some(total_req_len) = body_start.checked_add(content_length) else {
            let _ = stream.write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        };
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

        let raw_bytes = if content_length > 0 {
            Some(read_buf[body_start..total_req_len].to_vec())
        } else {
            None
        };
        read_buf.drain(..total_req_len);

        if job_tx
            .send(HttpJob {
                method,
                path,
                query,
                headers: req_headers,
                content_type,
                raw_bytes,
                reply: reply_tx.clone(),
            })
            .is_err()
        {
            break;
        }
        let Ok((status_code, resp_ct, extra_headers, payload_bytes)) = reply_rx.recv() else {
            break;
        };
        let reason = http_status_reason(status_code);
        let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
        let has_custom_ct = extra_headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"));
        let ct_hdr = if resp_ct == "application/json" {
            "application/json; charset=utf-8"
        } else {
            resp_ct
        };
        let mut header = format!("HTTP/1.1 {status_code} {reason}\r\n");
        if !has_custom_ct {
            header.push_str(&format!("Content-Type: {ct_hdr}\r\n"));
        }
        for (hk, hv) in &extra_headers {
            if !hk.eq_ignore_ascii_case("content-length")
                && !hk.eq_ignore_ascii_case("connection")
            {
                header.push_str(&format!("{hk}: {hv}\r\n"));
            }
        }
        header.push_str(&format!(
            "Content-Length: {}\r\nConnection: {conn_hdr}\r\n\r\n",
            payload_bytes.len()
        ));
        let mut wire = Vec::with_capacity(header.len() + payload_bytes.len());
        wire.extend_from_slice(header.as_bytes());
        wire.extend_from_slice(&payload_bytes);
        if stream.write_all(&wire).is_err() {
            break;
        }
        if !keep_alive {
            break;
        }
    }
}

/// Skip exactly one prefix AST node starting at `*pos` (used by Tier 2 bytecode lowering).
pub fn skip_node(tokens: &[Token], pos: &mut usize) -> Result<(), String> {
    let tok = crate::ir::read_resolved_token(tokens, pos)?;

    let Token::Op(op) = tok else {
        return Ok(());
    };

    match op {
        Opcode::None | Opcode::True | Opcode::False | Opcode::Break | Opcode::Cont => Ok(()),
        Opcode::Use | Opcode::Export => {
            let _ = crate::ir::read_resolved_token(tokens, pos)?;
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
            let _ = crate::ir::read_resolved_token(tokens, pos)?;
            Ok(())
        }
        Opcode::Set => {
            let _ = crate::ir::read_resolved_token(tokens, pos)?;
            skip_node(tokens, pos)
        }
        Opcode::SetK => {
            skip_node(tokens, pos)?;
            let _ = crate::ir::read_resolved_token(tokens, pos)?;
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
            let _ = crate::ir::read_resolved_token(tokens, pos)?;
            *pos += 1;
            skip_node(tokens, pos)
        }
        Opcode::Type => {
            let _ = crate::ir::read_resolved_token(tokens, pos)?;
            let n = match tokens.get(*pos) {
                Some(&Token::Arity(n)) => {
                    *pos += 1;
                    n as usize
                }
                other => return Err(format!("expected Arity in <TYPE>, got {other:?}")),
            };
            for _ in 0..(n * 2) {
                let _ = crate::ir::read_resolved_token(tokens, pos)?;
            }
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
                let _ = crate::ir::read_resolved_token(tokens, pos)?;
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
        TYPE_FN => matches!(
            val,
            Value::FnRef(_)
            | Value::Closure(_)
            | Value::HttpNext(_, _)
            | Value::HttpServerClose(_)
        ),
        TYPE_BYTES => matches!(val, Value::Bytes(_)),
        TYPE_SET => matches!(val, Value::Set(_)),
        TYPE_CHAN => matches!(val, Value::Chan(_)),
        TYPE_ATOM => matches!(val, Value::Atom(_)),
        TYPE_REGEX => matches!(val, Value::Regex(_)),
        TYPE_DB => matches!(val, Value::Db(_)),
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

fn regex_match_to_value(m: RegexMatch, tables: &mut SidecarTables) -> Value {
    let k_text = tables.intern_key("text");
    let k_start = tables.intern_key("start");
    let k_end = tables.intern_key("end");
    let k_groups = tables.intern_key("groups");
    let groups: Vec<Value> = m
        .groups
        .into_iter()
        .map(|g| match g {
            Some(s) => Value::Str(Rc::from(s)),
            None => Value::None,
        })
        .collect();
    Value::Rec(Rc::new(RefCell::new(vec![
        (k_text, Value::Str(Rc::from(m.text))),
        (k_start, Value::Int(m.start as i64)),
        (k_end, Value::Int(m.end as i64)),
        (k_groups, Value::List(Rc::new(RefCell::new(groups)))),
    ])))
}

fn is_json_content_type(ct: Option<&str>) -> bool {
    let Some(ct) = ct else {
        return false;
    };
    let media = ct
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    media == "application/json" || media.ends_with("+json")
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
        401 => "Unauthorized",
        403 => "Forbidden",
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
        Value::Bytes(b) => Ok(b.borrow().iter().map(|&x| Value::Int(x as i64)).collect()),
        Value::Set(s) => Ok(s.borrow().iter().cloned().collect()),
        Value::Range(a, b) => Ok((a..b).map(Value::Int).collect()),
        Value::Str(s) => Ok(s
            .chars()
            .map(|c| Value::Str(Rc::from(c.to_string())))
            .collect()),
        _ => Err(Signal::Error(
            "expected list, set, bytes, or range".to_string(),
        )),
    }
}

// =========================================================================
// Minimal Zero-Dependency JSON Parser & Serializer
// =========================================================================

fn dump_json(val: &Value, tables: &SidecarTables) -> String {
    let mut seen: Vec<usize> = Vec::new();
    dump_json_inner(val, tables, &mut seen)
}

fn dump_json_inner(val: &Value, tables: &SidecarTables, seen: &mut Vec<usize>) -> String {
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
        Value::Bytes(b) => {
            let parts: Vec<String> = b.borrow().iter().map(|x| x.to_string()).collect();
            format!("[{}]", parts.join(","))
        }
        Value::List(l) => {
            let ptr = Rc::as_ptr(l) as usize;
            if seen.contains(&ptr) {
                return "null".to_string();
            }
            seen.push(ptr);
            let parts: Vec<String> = l
                .borrow()
                .iter()
                .map(|v| dump_json_inner(v, tables, seen))
                .collect();
            seen.pop();
            format!("[{}]", parts.join(","))
        }
        Value::Set(s) => {
            let ptr = Rc::as_ptr(s) as usize;
            if seen.contains(&ptr) {
                return "null".to_string();
            }
            seen.push(ptr);
            let parts: Vec<String> = s
                .borrow()
                .iter()
                .map(|v| dump_json_inner(v, tables, seen))
                .collect();
            seen.pop();
            format!("[{}]", parts.join(","))
        }
        Value::Rec(r) => {
            let ptr = Rc::as_ptr(r) as usize;
            if seen.contains(&ptr) {
                return "null".to_string();
            }
            seen.push(ptr);
            let parts: Vec<String> = r
                .borrow()
                .iter()
                .map(|(k, v)| {
                    let kn = tables.keys.get(*k as usize).map(String::as_str).unwrap_or("?");
                    format!("{}:{}", escape_json_str(kn), dump_json_inner(v, tables, seen))
                })
                .collect();
            seen.pop();
            format!("{{{}}}", parts.join(","))
        }
        Value::Dict(d) => {
            let ptr = Rc::as_ptr(d) as usize;
            if seen.contains(&ptr) {
                return "null".to_string();
            }
            seen.push(ptr);
            let parts: Vec<String> = d
                .borrow()
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}:{}",
                        escape_json_str(&k.format_with_tables(tables)),
                        dump_json_inner(v, tables, seen)
                    )
                })
                .collect();
            seen.pop();
            format!("{{{}}}", parts.join(","))
        }
        Value::Chan(_)
        | Value::Atom(_)
        | Value::TcpStream(_)
        | Value::TcpListener(_)
        | Value::Regex(_)
        | Value::Db(_) => "null".to_string(),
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
        depth: 0,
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
    depth: usize,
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
                if self.depth >= MAX_JSON_DEPTH {
                    return Err("JSON nesting depth exceeded".to_string());
                }
                self.depth += 1;
                self.pos += 1;
                let mut items = Vec::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    self.depth -= 1;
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
                self.depth -= 1;
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            b'{' => {
                if self.depth >= MAX_JSON_DEPTH {
                    return Err("JSON nesting depth exceeded".to_string());
                }
                self.depth += 1;
                self.pos += 1;
                let mut fields = Vec::new();
                self.skip_ws();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    self.depth -= 1;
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
                self.depth -= 1;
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

#[derive(Clone)]
enum SendVal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<SendVal>),
    Rec(Vec<(String, SendVal)>),
    Dict(Vec<(SendVal, SendVal)>),
    Set(Vec<SendVal>),
    Chan(SharedChan),
    Atom(SharedAtom),
    TcpStream(SharedTcpStream),
    TcpListener(SharedTcpListener),
    Regex(Arc<CompiledRegex>),
    Db(SharedDb),
    Range(i64, i64),
    FnRef(u16),
    TypeRef(u16),
    Closure {
        chunk_id: u32,
        arity: u8,
        captured_params: Vec<SendVal>,
        captured_locals: Vec<SendVal>,
    },
    Shared(usize, Box<SendVal>),
    Alias(usize),
}

enum SendSignal {
    Throw(SendVal),
    Error(String),
    Cancelled,
    Exit(i32),
}

fn to_send_val(v: &Value, tables: &SidecarTables) -> Option<SendVal> {
    let mut seen: Vec<usize> = Vec::new();
    to_send_val_inner(v, tables, &mut seen, false, None)
}

/// Strict snapshot for multi-core HTTP handlers: rejects mutable `Rc<RefCell<...>>` containers
/// (`List`/`Rec`/`Dict`/`Set`/`Bytes`) so thread-local mutations cannot diverge across workers.
fn to_send_val_strict(v: &Value, tables: &SidecarTables) -> Option<SendVal> {
    let mut seen: Vec<usize> = Vec::new();
    to_send_val_inner(v, tables, &mut seen, true, None)
}

/// Alias-preserving snapshot for single-threaded `http.start` fallback so multiple routes
/// capturing the same mutable `Rec`/`List`/`Dict`/`Set`/`Bytes` share one live instance.
fn to_send_val_aliased(
    v: &Value,
    tables: &SidecarTables,
    alias_map: &mut HashMap<usize, usize>,
) -> Option<SendVal> {
    let mut seen: Vec<usize> = Vec::new();
    to_send_val_inner(v, tables, &mut seen, false, Some(alias_map))
}

fn to_send_val_inner(
    v: &Value,
    tables: &SidecarTables,
    seen: &mut Vec<usize>,
    strict_shared: bool,
    mut alias_map: Option<&mut HashMap<usize, usize>>,
) -> Option<SendVal> {
    if seen.len() >= MAX_STRUCT_DEPTH {
        return None;
    }
    Some(match v {
        Value::None => SendVal::None,
        Value::Bool(b) => SendVal::Bool(*b),
        Value::Int(i) => SendVal::Int(*i),
        Value::Float(f) => SendVal::Float(*f),
        Value::Str(s) => SendVal::Str(s.to_string()),
        Value::Bytes(b) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(b) as usize;
            if let Some(map) = alias_map.as_deref_mut() {
                if let Some(&id) = map.get(&ptr) {
                    return Some(SendVal::Alias(id));
                }
                let id = map.len();
                map.insert(ptr, id);
                SendVal::Shared(id, Box::new(SendVal::Bytes(b.borrow().clone())))
            } else {
                SendVal::Bytes(b.borrow().clone())
            }
        }
        Value::Chan(c) => SendVal::Chan(c.clone()),
        Value::Atom(a) => SendVal::Atom(a.clone()),
        Value::TcpStream(s) => SendVal::TcpStream(s.clone()),
        Value::TcpListener(l) => SendVal::TcpListener(l.clone()),
        Value::Regex(r) => SendVal::Regex(Arc::clone(r)),
        Value::Db(d) => SendVal::Db(d.clone()),
        Value::Range(a, b) => SendVal::Range(*a, *b),
        Value::FnRef(id) => SendVal::FnRef(*id),
        Value::TypeRef(tid) => SendVal::TypeRef(*tid),
        Value::HttpNext(_, _) | Value::HttpServerClose(_) => return None,
        Value::List(l) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(l) as usize;
            if seen.contains(&ptr) {
                return None;
            }
            let shared_id = if let Some(map) = alias_map.as_deref_mut() {
                if let Some(&id) = map.get(&ptr) {
                    return Some(SendVal::Alias(id));
                }
                let id = map.len();
                map.insert(ptr, id);
                Some(id)
            } else {
                None
            };
            seen.push(ptr);
            let items = l.borrow();
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                let Some(sv) =
                    to_send_val_inner(item, tables, seen, strict_shared, alias_map.as_deref_mut())
                else {
                    seen.pop();
                    return None;
                };
                out.push(sv);
            }
            seen.pop();
            let sv = SendVal::List(out);
            match shared_id {
                Some(id) => SendVal::Shared(id, Box::new(sv)),
                None => sv,
            }
        }
        Value::Rec(r) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(r) as usize;
            if seen.contains(&ptr) {
                return None;
            }
            let shared_id = if let Some(map) = alias_map.as_deref_mut() {
                if let Some(&id) = map.get(&ptr) {
                    return Some(SendVal::Alias(id));
                }
                let id = map.len();
                map.insert(ptr, id);
                Some(id)
            } else {
                None
            };
            seen.push(ptr);
            let fields = r.borrow();
            let mut out = Vec::with_capacity(fields.len());
            for (kid, val) in fields.iter() {
                let kname = tables
                    .keys
                    .get(*kid as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("k{kid}"));
                let Some(sv) =
                    to_send_val_inner(val, tables, seen, strict_shared, alias_map.as_deref_mut())
                else {
                    seen.pop();
                    return None;
                };
                out.push((kname, sv));
            }
            seen.pop();
            let sv = SendVal::Rec(out);
            match shared_id {
                Some(id) => SendVal::Shared(id, Box::new(sv)),
                None => sv,
            }
        }
        Value::Dict(d) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(d) as usize;
            if seen.contains(&ptr) {
                return None;
            }
            let shared_id = if let Some(map) = alias_map.as_deref_mut() {
                if let Some(&id) = map.get(&ptr) {
                    return Some(SendVal::Alias(id));
                }
                let id = map.len();
                map.insert(ptr, id);
                Some(id)
            } else {
                None
            };
            seen.push(ptr);
            let borrow = d.borrow();
            let mut out = Vec::with_capacity(borrow.len());
            for (k, val) in borrow.iter() {
                let (Some(sk), Some(sv)) = (
                    to_send_val_inner(k, tables, seen, strict_shared, alias_map.as_deref_mut()),
                    to_send_val_inner(val, tables, seen, strict_shared, alias_map.as_deref_mut()),
                ) else {
                    seen.pop();
                    return None;
                };
                out.push((sk, sv));
            }
            seen.pop();
            let sv = SendVal::Dict(out);
            match shared_id {
                Some(id) => SendVal::Shared(id, Box::new(sv)),
                None => sv,
            }
        }
        Value::Set(s) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(s) as usize;
            if seen.contains(&ptr) {
                return None;
            }
            let shared_id = if let Some(map) = alias_map.as_deref_mut() {
                if let Some(&id) = map.get(&ptr) {
                    return Some(SendVal::Alias(id));
                }
                let id = map.len();
                map.insert(ptr, id);
                Some(id)
            } else {
                None
            };
            seen.push(ptr);
            let borrow = s.borrow();
            let mut out = Vec::with_capacity(borrow.len());
            for item in borrow.iter() {
                let Some(sv) =
                    to_send_val_inner(item, tables, seen, strict_shared, alias_map.as_deref_mut())
                else {
                    seen.pop();
                    return None;
                };
                out.push(sv);
            }
            seen.pop();
            let sv = SendVal::Set(out);
            match shared_id {
                Some(id) => SendVal::Shared(id, Box::new(sv)),
                None => sv,
            }
        }
        Value::Closure(cl) => {
            let ptr = Rc::as_ptr(cl) as usize;
            if seen.contains(&ptr) {
                return None;
            }
            seen.push(ptr);
            let mut c_params = Vec::with_capacity(cl.captured_params.len());
            for p in cl.captured_params.iter() {
                let Some(sv) =
                    to_send_val_inner(p, tables, seen, strict_shared, alias_map.as_deref_mut())
                else {
                    seen.pop();
                    return None;
                };
                c_params.push(sv);
            }
            let mut c_locals = Vec::with_capacity(cl.captured_locals.len());
            for slot in &cl.captured_locals {
                match slot {
                    Slot::Val(val) => {
                        let Some(sv) = to_send_val_inner(
                            val,
                            tables,
                            seen,
                            strict_shared,
                            alias_map.as_deref_mut(),
                        ) else {
                            seen.pop();
                            return None;
                        };
                        c_locals.push(sv);
                    }
                    // Mutable `<BOX>` shared with parent scope cannot safely execute concurrently
                    Slot::Boxed(_) => {
                        seen.pop();
                        return None;
                    }
                }
            }
            seen.pop();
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
    from_send_val_inner(sv, tables, None)
}

fn from_send_val_aliased(
    sv: SendVal,
    tables: &mut SidecarTables,
    restore_map: &mut HashMap<usize, Value>,
) -> Value {
    from_send_val_inner(sv, tables, Some(restore_map))
}

fn from_send_val_inner(
    sv: SendVal,
    tables: &mut SidecarTables,
    mut restore_map: Option<&mut HashMap<usize, Value>>,
) -> Value {
    match sv {
        SendVal::None => Value::None,
        SendVal::Bool(b) => Value::Bool(b),
        SendVal::Int(i) => Value::Int(i),
        SendVal::Float(f) => Value::Float(f),
        SendVal::Str(s) => Value::Str(Rc::from(s)),
        SendVal::Bytes(b) => Value::Bytes(Rc::new(RefCell::new(b))),
        SendVal::Chan(c) => Value::Chan(c),
        SendVal::Atom(a) => Value::Atom(a),
        SendVal::TcpStream(s) => Value::TcpStream(s),
        SendVal::TcpListener(l) => Value::TcpListener(l),
        SendVal::Regex(r) => Value::Regex(r),
        SendVal::Db(d) => Value::Db(d),
        SendVal::Range(a, b) => Value::Range(a, b),
        SendVal::FnRef(id) => Value::FnRef(id),
        SendVal::TypeRef(tid) => Value::TypeRef(tid),
        SendVal::Shared(id, inner) => {
            let v = from_send_val_inner(*inner, tables, restore_map.as_deref_mut());
            if let Some(map) = restore_map {
                map.insert(id, v.clone());
            }
            v
        }
        SendVal::Alias(id) => restore_map
            .and_then(|map| map.get(&id).cloned())
            .unwrap_or(Value::None),
        SendVal::List(items) => {
            let out: Vec<Value> = items
                .into_iter()
                .map(|x| from_send_val_inner(x, tables, restore_map.as_deref_mut()))
                .collect();
            Value::List(Rc::new(RefCell::new(out)))
        }
        SendVal::Rec(fields) => {
            let out: Vec<(u16, Value)> = fields
                .into_iter()
                .map(|(k, v)| {
                    let kid = tables.intern_key(&k);
                    (kid, from_send_val_inner(v, tables, restore_map.as_deref_mut()))
                })
                .collect();
            Value::Rec(Rc::new(RefCell::new(out)))
        }
        SendVal::Dict(pairs) => {
            let mut d = OrderedDict::with_capacity(pairs.len());
            for (k, v) in pairs {
                let kv = from_send_val_inner(k, tables, restore_map.as_deref_mut());
                let vv = from_send_val_inner(v, tables, restore_map.as_deref_mut());
                d.set(kv, vv);
            }
            Value::Dict(Rc::new(RefCell::new(d)))
        }
        SendVal::Set(items) => {
            let mut s = OrderedSet::with_capacity(items.len());
            for item in items {
                s.insert(from_send_val_inner(item, tables, restore_map.as_deref_mut()));
            }
            Value::Set(Rc::new(RefCell::new(s)))
        }
        SendVal::Closure {
            chunk_id,
            arity,
            captured_params,
            captured_locals,
        } => {
            let params: Vec<Value> = captured_params
                .into_iter()
                .map(|p| from_send_val_inner(p, tables, restore_map.as_deref_mut()))
                .collect();
            let locals: Vec<Slot> = captured_locals
                .into_iter()
                .map(|l| Slot::Val(from_send_val_inner(l, tables, restore_map.as_deref_mut())))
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
        Signal::Exit(c) => SendSignal::Exit(c),
    }
}

fn from_send_signal(sig: SendSignal, tables: &mut SidecarTables) -> Signal {
    match sig {
        SendSignal::Throw(sv) => Signal::Throw(from_send_val(sv, tables)),
        SendSignal::Error(e) => Signal::Error(e),
        SendSignal::Cancelled => Signal::Cancelled,
        SendSignal::Exit(c) => Signal::Exit(c),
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
    ca_cert: Option<String>,
    insecure: bool,
}

struct HttpFetchResp {
    status: i64,
    headers: Vec<(String, String)>,
    body: String,
    body_bytes: Vec<u8>,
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
        let mut auto_bin_ct = false;
        let mut timeout_ms: u64 = 10_000;
        let mut ca_cert: Option<String> = None;
        let mut insecure = false;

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
            if let Some(Value::Str(ca)) = get_opt("ca_cert") {
                ca_cert = Some(ca.to_string());
            }
            if let Some(Value::Bool(ins)) = get_opt("insecure") {
                insecure = ins;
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
                    Value::Bytes(b) => {
                        body = Some(b.borrow().clone());
                        auto_bin_ct = true;
                    }
                    other => {
                        body = Some(dump_json(&other, &self.module.tables).into_bytes());
                        auto_json_ct = true;
                    }
                }
            }
        }

        if !headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
        {
            if auto_json_ct {
                headers.push(("Content-Type".to_string(), "application/json".to_string()));
            } else if auto_bin_ct {
                headers.push((
                    "Content-Type".to_string(),
                    "application/octet-stream".to_string(),
                ));
            }
        }

        let req = HttpFetchReq {
            method,
            url: url.to_string(),
            headers,
            body,
            timeout_ms,
            ca_cert,
            insecure,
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
        let k_bytes = self.module.tables.intern_key("bytes");
        let k_json = self.module.tables.intern_key("json");

        Ok(Value::Rec(Rc::new(RefCell::new(vec![
            (k_status, Value::Int(resp.status)),
            (k_ok, Value::Bool((200..300).contains(&resp.status))),
            (k_headers, Value::Dict(Rc::new(RefCell::new(hdr_dict)))),
            (k_body, Value::Str(Rc::from(resp.body))),
            (k_bytes, Value::Bytes(Rc::new(RefCell::new(resp.body_bytes)))),
            (k_json, parsed_json),
        ]))))
    }
}

fn parse_http_url(url: &str) -> Result<(bool, String, u16, String, String), String> {
    let (is_https, rest, default_port) = if let Some(r) = url.strip_prefix("https://") {
        #[cfg(not(feature = "tls"))]
        {
            let _ = r;
            return Err(
                "https:// requires TLS (build with `--features tls` / `--tls`, or use http:// in zero-dep std mode)"
                    .to_string(),
            );
        }
        #[cfg(feature = "tls")]
        {
            (true, r, 443u16)
        }
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r, 80u16)
    } else {
        return Err(format!(
            "http.fetch requires an `http://` or `https://` URL, got `{url}`"
        ));
    };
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
            default_port
        };
        (h.to_string(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps
            .parse::<u16>()
            .map_err(|_| format!("invalid port in URL `{url}`"))?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), default_port)
    };
    if host.is_empty() {
        return Err(format!("missing host in URL `{url}`"));
    }
    Ok((is_https, host, port, authority.to_string(), req_target))
}

enum HttpTransport {
    Plain(TcpStream),
    #[cfg(feature = "tls")]
    Tls(crate::tls_native::TlsStream),
}

impl HttpTransport {
    fn set_read_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        match self {
            HttpTransport::Plain(s) => s.set_read_timeout(dur),
            #[cfg(feature = "tls")]
            HttpTransport::Tls(s) => s.set_read_timeout(dur),
        }
    }

    fn set_write_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        match self {
            HttpTransport::Plain(s) => s.set_write_timeout(dur),
            #[cfg(feature = "tls")]
            HttpTransport::Tls(s) => s.set_write_timeout(dur),
        }
    }
}

impl Read for HttpTransport {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            HttpTransport::Plain(s) => s.read(buf),
            #[cfg(feature = "tls")]
            HttpTransport::Tls(s) => s.read(buf),
        }
    }
}

impl Write for HttpTransport {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            HttpTransport::Plain(s) => s.write(buf),
            #[cfg(feature = "tls")]
            HttpTransport::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            HttpTransport::Plain(s) => s.flush(),
            #[cfg(feature = "tls")]
            HttpTransport::Tls(s) => s.flush(),
        }
    }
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
    let (is_https, host, port, authority, target) =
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

    let mut tcp = None;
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
                tcp = Some(s);
                break;
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    let tcp = tcp.ok_or_else(|| {
        HttpFetchErr::Failed(format!("http.fetch connect `{host}:{port}` failed: {last_err}"))
    })?;
    let _ = tcp.set_nodelay(true);

    let rem_hs = deadline.saturating_duration_since(Instant::now());
    let _ = tcp.set_read_timeout(Some(rem_hs.max(Duration::from_millis(1))));
    let _ = tcp.set_write_timeout(Some(rem_hs.max(Duration::from_millis(1))));

    let mut stream = if is_https {
        #[cfg(feature = "tls")]
        {
            let tls = crate::tls_native::TlsStream::connect(
                tcp,
                &host,
                req.ca_cert.as_deref(),
                req.insecure,
            )
            .map_err(HttpFetchErr::Failed)?;
            HttpTransport::Tls(tls)
        }
        #[cfg(not(feature = "tls"))]
        {
            let _ = (&req.ca_cert, req.insecure);
            unreachable!("parse_http_url rejects https:// without tls feature")
        }
    } else {
        let _ = (&req.ca_cert, req.insecure);
        HttpTransport::Plain(tcp)
    };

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
            Ok(n) => {
                buf.extend_from_slice(&tmp[..n]);
                if buf.len() > MAX_HTTP_HEADER_BYTES {
                    return Err(HttpFetchErr::Failed(
                        "http.fetch response headers exceed limit".to_string(),
                    ));
                }
            }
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
        if cl > MAX_HTTP_BODY_BYTES {
            return Err(HttpFetchErr::Failed(
                "http.fetch response body exceeds limit".to_string(),
            ));
        }
        let total = body_start.checked_add(cl).ok_or_else(|| {
            HttpFetchErr::Failed("http.fetch Content-Length overflow".to_string())
        })?;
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
                Ok(n) => {
                    buf.extend_from_slice(&tmp[..n]);
                    if buf.len().saturating_sub(body_start) > MAX_HTTP_BODY_BYTES {
                        return Err(HttpFetchErr::Failed(
                            "http.fetch response body exceeds limit".to_string(),
                        ));
                    }
                }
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
                Ok(n) => {
                    buf.extend_from_slice(&tmp[..n]);
                    if buf.len().saturating_sub(body_start) > MAX_HTTP_BODY_BYTES {
                        return Err(HttpFetchErr::Failed(
                            "http.fetch response body exceeds limit".to_string(),
                        ));
                    }
                }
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

    let body = String::from_utf8_lossy(&body_bytes).into_owned();
    Ok(HttpFetchResp {
        status,
        headers,
        body,
        body_bytes,
    })
}

// =============================================================================
// Zero-Dependency Bytes, Base64 (RFC 4648), and Hex Helpers
// =============================================================================

#[inline]
fn as_byte(v: &Value) -> Result<u8, Signal> {
    match v {
        Value::Int(i) if (0..=255).contains(i) => Ok(*i as u8),
        Value::Int(i) => Err(Signal::Error(format!(
            "byte value {i} out of range 0..=255"
        ))),
        _ => Err(Signal::Error("expected integer byte 0..=255".to_string())),
    }
}

const B64_ALPHA: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHA[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_ALPHA[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_ALPHA[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_ALPHA[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn b64_decode(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_string());
    }
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for (ci, chunk) in clean.chunks(4).enumerate() {
        let is_last = (ci + 1) * 4 == clean.len();
        let v0 = b64_val(chunk[0]).ok_or_else(|| "invalid base64 character".to_string())?;
        let v1 = b64_val(chunk[1]).ok_or_else(|| "invalid base64 character".to_string())?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        if (pad2 || pad3) && !is_last {
            return Err("invalid base64 padding".to_string());
        }
        if pad2 && !pad3 {
            return Err("invalid base64 padding".to_string());
        }
        let v2 = if pad2 {
            0
        } else {
            b64_val(chunk[2]).ok_or_else(|| "invalid base64 character".to_string())?
        };
        let v3 = if pad3 {
            0
        } else {
            b64_val(chunk[3]).ok_or_else(|| "invalid base64 character".to_string())?
        };
        let triple = ((v0 as u32) << 18) | ((v1 as u32) << 12) | ((v2 as u32) << 6) | (v3 as u32);
        out.push(((triple >> 16) & 0xFF) as u8);
        if !pad2 {
            out.push(((triple >> 8) & 0xFF) as u8);
        }
        if !pad3 {
            out.push((triple & 0xFF) as u8);
        }
    }
    Ok(out)
}

const HEX_CHARS: &[u8; 16] = b"0123456789abcdef";

fn hex_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for &b in input {
        out.push(HEX_CHARS[(b >> 4) as usize] as char);
        out.push(HEX_CHARS[(b & 0x0F) as usize] as char);
    }
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn hex_decode(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if !clean.len().is_multiple_of(2) {
        return Err("invalid hex string length (must be even)".to_string());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    for pair in clean.chunks(2) {
        let hi = hex_nibble(pair[0]).ok_or_else(|| "invalid hex character".to_string())?;
        let lo = hex_nibble(pair[1]).ok_or_else(|| "invalid hex character".to_string())?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

// =============================================================================
// Pure-Rust URL Percent-Encoding & Cryptographic Primitives (Zero Dependencies)
// =============================================================================

const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";

fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX_UPPER[(b >> 4) as usize] as char);
            out.push(HEX_UPPER[(b & 0x0F) as usize] as char);
        }
    }
    out
}

fn url_decode(input: &str) -> Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' => {
                if i + 2 >= bytes.len() {
                    return Err("truncated percent-escape in url.decode".to_string());
                }
                let hi = hex_nibble(bytes[i + 1])
                    .ok_or_else(|| "invalid hex digit in url.decode".to_string())?;
                let lo = hex_nibble(bytes[i + 2])
                    .ok_or_else(|| "invalid hex digit in url.decode".to_string())?;
                out.push((hi << 4) | lo);
                i += 3;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8(out).map_err(|e| format!("invalid UTF-8 in url.decode: {e}"))
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_raw(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hmac_sha256_raw(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k0 = [0u8; 64];
    if key.len() > 64 {
        let hashed = sha256_raw(key);
        k0[..32].copy_from_slice(&hashed);
    } else {
        k0[..key.len()].copy_from_slice(key);
    }
    let mut inner = Vec::with_capacity(64 + msg.len());
    for &b in &k0 {
        inner.push(b ^ 0x36);
    }
    inner.extend_from_slice(msg);
    let inner_hash = sha256_raw(&inner);

    let mut outer = [0u8; 96];
    for i in 0..64 {
        outer[i] = k0[i] ^ 0x5c;
    }
    outer[64..96].copy_from_slice(&inner_hash);
    sha256_raw(&outer)
}

fn fill_random_bytes(buf: &mut [u8]) -> Result<(), String> {
    if buf.is_empty() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        if let Ok(mut f) = std::fs::File::open("/dev/urandom")
            && f.read_exact(buf).is_ok()
        {
            return Ok(());
        }
    }
    // Fallback PRNG seeded from OS RandomState + nanosecond clock + atomic counter
    static FALLBACK_CTR: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    use std::collections::hash_map::RandomState;
    use std::hash::BuildHasher;
    let mut seed = RandomState::new().hash_one((
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        FALLBACK_CTR.fetch_add(1, Ordering::Relaxed),
    ));
    for chunk in buf.chunks_mut(8) {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let bytes = z.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    Ok(())
}

fn csprng_f64() -> f64 {
    let mut buf = [0u8; 8];
    let _ = fill_random_bytes(&mut buf);
    let u = u64::from_le_bytes(buf);
    ((u >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let min_len = a.len().min(b.len());
    for i in 0..min_len {
        diff |= (a[i] ^ b[i]) as usize;
    }
    std::hint::black_box(diff) == 0
}

