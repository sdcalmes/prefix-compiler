#![allow(unused, dead_code, unused_variables, unused_mut, unused_parens, unreachable_code, unexpected_cfgs, clippy::all)]

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{BufRead, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const TYPE_INT: u16 = 0;
const TYPE_FLT: u16 = 1;
const TYPE_STR: u16 = 2;
const TYPE_BOOL: u16 = 3;
const TYPE_NONE: u16 = 4;
const TYPE_ANY: u16 = 5;
const TYPE_LIST: u16 = 6;
const TYPE_REC: u16 = 7;
const TYPE_DICT: u16 = 8;
const TYPE_FN: u16 = 9;
const TYPE_BYTES: u16 = 10;
const TYPE_SET: u16 = 11;
const TYPE_CHAN: u16 = 12;
const TYPE_ATOM: u16 = 13;
const TYPE_REGEX: u16 = 14;
const TYPE_DB: u16 = 15;
const FIRST_USER_TYPE_ID: u16 = 16;

#[cfg(not(any(plang_sqlite, feature = "plang_sqlite")))]
#[derive(Clone)]
struct SharedDb;
#[cfg(not(any(plang_sqlite, feature = "plang_sqlite")))]
impl SharedDb {
    fn ptr_eq(&self, _other: &Self) -> bool {
        true
    }
}
#[cfg(any(plang_sqlite, feature = "plang_sqlite"))]
use sqlite_native::{DbParams, DbVal, SharedDb};
use net_native::{NetErr, SharedTcpListener, SharedTcpStream, tcp_connect};
use regex_engine::{CompiledRegex, RegexMatch};

// =============================================================================
// Fast Zero-Dependency FxHashMap & O(1) OrderedDict
// =============================================================================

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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum DictKey {
    None,
    Bool(bool),
    Int(i64),
    Str(Rc<str>),
}

impl DictKey {
    fn from_val(v: &Val) -> Option<Self> {
        match v {
            Val::None => Some(DictKey::None),
            Val::Bool(b) => Some(DictKey::Bool(*b)),
            Val::Int(i) => Some(DictKey::Int(*i)),
            Val::Str(s) => Some(DictKey::Str(Rc::clone(s))),
            _ => None,
        }
    }
}

const MAX_CALL_DEPTH: usize = 256;
const MAX_JSON_DEPTH: usize = 128;
const MAX_STRUCT_DEPTH: usize = 64;
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Default)]
struct OrderedDict {
    entries: Vec<(Val, Val)>,
    str_index: FxHashMap<Rc<str>, usize>,
    int_index: FxHashMap<i64, usize>,
}

impl OrderedDict {
    fn new() -> Self {
        Self::default()
    }
    fn with_capacity(cap: usize) -> Self {
        Self {
            entries: Vec::with_capacity(cap),
            str_index: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
            int_index: FxHashMap::default(),
        }
    }
    #[inline]
    fn len(&self) -> usize {
        self.entries.len()
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    #[inline]
    fn get(&self, key: &Val) -> Option<&Val> {
        match key {
            Val::Str(s) => self.str_index.get(s.as_ref()).map(|&i| &self.entries[i].1),
            Val::Int(n) => self.int_index.get(n).map(|&i| &self.entries[i].1),
            _ => self
                .entries
                .iter()
                .find(|(k, _)| k.structural_eq(key))
                .map(|(_, v)| v),
        }
    }
    #[inline]
    fn contains_key(&self, key: &Val) -> bool {
        match key {
            Val::Str(s) => self.str_index.contains_key(s.as_ref()),
            Val::Int(n) => self.int_index.contains_key(n),
            _ => self.entries.iter().any(|(k, _)| k.structural_eq(key)),
        }
    }
    fn find_non_primitive_index(&self, key: &Val) -> Option<usize> {
        self.entries.iter().position(|(k, _)| k.structural_eq(key))
    }
    fn set_non_primitive_at(&mut self, existing: Option<usize>, key: Val, val: Val) {
        if let Some(idx) = existing
            && idx < self.entries.len()
        {
            self.entries[idx].1 = val;
        } else {
            self.entries.push((key, val));
        }
    }
    fn set(&mut self, key: Val, val: Val) {
        match &key {
            Val::Str(s) => {
                if let Some(&idx) = self.str_index.get(s.as_ref()) {
                    self.entries[idx].1 = val;
                } else {
                    let idx = self.entries.len();
                    let k_clone = Rc::clone(s);
                    self.entries.push((key, val));
                    self.str_index.insert(k_clone, idx);
                }
            }
            Val::Int(n) => {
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
    fn find_index(&self, key: &Val) -> Option<usize> {
        match key {
            Val::Str(s) => self.str_index.get(s.as_ref()).copied(),
            Val::Int(n) => self.int_index.get(n).copied(),
            _ => self.entries.iter().position(|(k, _)| k.structural_eq(key)),
        }
    }
    fn remove_at(&mut self, idx: usize) -> Option<Val> {
        if idx >= self.entries.len() {
            return None;
        }
        let (_, removed) = self.entries.remove(idx);
        self.rebuild_indices();
        Some(removed)
    }
    fn rebuild_indices(&mut self) {
        self.str_index.clear();
        self.int_index.clear();
        for (i, (k, _)) in self.entries.iter().enumerate() {
            match k {
                Val::Str(s) => {
                    self.str_index.insert(Rc::clone(s), i);
                }
                Val::Int(n) => {
                    self.int_index.insert(*n, i);
                }
                _ => {}
            }
        }
    }
    fn iter(&self) -> impl Iterator<Item = &(Val, Val)> {
        self.entries.iter()
    }
}

#[derive(Clone, Default)]
struct OrderedSet {
    items: Vec<Val>,
    str_index: FxHashMap<Rc<str>, usize>,
    int_index: FxHashMap<i64, usize>,
}

impl OrderedSet {
    fn new() -> Self {
        Self::default()
    }
    fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            str_index: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
            int_index: FxHashMap::default(),
        }
    }
    #[inline]
    fn len(&self) -> usize {
        self.items.len()
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
    #[inline]
    fn contains(&self, val: &Val) -> bool {
        match val {
            Val::Str(s) => self.str_index.contains_key(s.as_ref()),
            Val::Int(n) => self.int_index.contains_key(n),
            _ => self.items.iter().any(|x| x.structural_eq(val)),
        }
    }
    fn find_non_primitive_index(&self, val: &Val) -> Option<usize> {
        self.items.iter().position(|x| x.structural_eq(val))
    }
    fn insert_non_primitive(&mut self, existing: Option<usize>, val: Val) -> bool {
        if existing.is_some() {
            false
        } else {
            self.items.push(val);
            true
        }
    }
    fn insert(&mut self, val: Val) -> bool {
        match &val {
            Val::Str(s) => {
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
            Val::Int(n) => {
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
    fn find_index(&self, val: &Val) -> Option<usize> {
        match val {
            Val::Str(s) => self.str_index.get(s.as_ref()).copied(),
            Val::Int(n) => self.int_index.get(n).copied(),
            _ => self.items.iter().position(|x| x.structural_eq(val)),
        }
    }
    fn remove_at(&mut self, idx: usize) -> Option<Val> {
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
                Val::Str(s) => {
                    self.str_index.insert(Rc::clone(s), i);
                }
                Val::Int(n) => {
                    self.int_index.insert(*n, i);
                }
                _ => {}
            }
        }
    }
    fn iter(&self) -> impl Iterator<Item = &Val> {
        self.items.iter()
    }
}

struct ChanState {
    queue: VecDeque<SendVal>,
    cap: Option<usize>,
    closed: bool,
}

#[derive(Clone)]
struct SharedChan {
    inner: Arc<(Mutex<ChanState>, Condvar)>,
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
    fn send(&self, val: SendVal, cancel: Option<&AtomicBool>) -> Result<bool, Sig> {
        let (lock, cvar) = &*self.inner;
        let mut st = lock.lock().unwrap();
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Sig::Cancelled);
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
    fn recv(
        &self,
        timeout_ms: Option<u64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<SendVal>, Sig> {
        let (lock, cvar) = &*self.inner;
        let deadline = timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms));
        let mut st = lock.lock().unwrap();
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(Sig::Cancelled);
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
struct SharedAtom {
    inner: Arc<Mutex<SendVal>>,
}

impl SharedAtom {
    fn new(val: SendVal) -> Self {
        Self {
            inner: Arc::new(Mutex::new(val)),
        }
    }
}

// =============================================================================
// Runtime Values, Control Signals & Execution Context
// =============================================================================

type ParallelTask = Box<dyn FnOnce(&mut Rt) -> Res + Send>;
type ParallelFactory = Box<dyn Fn(&Rt) -> Option<ParallelTask>>;
type ParallelWorkerInit = Box<dyn Fn(&mut Rt) -> Val + Send + Sync>;
type ParallelCallFactory = Box<dyn Fn(&Rt, bool) -> Option<ParallelWorkerInit>>;

struct AotClosure {
    call: Box<dyn Fn(&mut Rt, &[Val]) -> Res>,
    parallel: Option<ParallelFactory>,
    parallel_call: Option<ParallelCallFactory>,
}

#[derive(Clone)]
enum Val {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(Rc<str>),
    Bytes(Rc<RefCell<Vec<u8>>>),
    List(Rc<RefCell<Vec<Val>>>),
    Rec(Rc<RefCell<Vec<(u16, Val)>>>),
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
    Closure(Rc<AotClosure>),
    TypeRef(u16),
}

enum Sig {
    Throw(Val),
    Err(String),
    Ret(Val),
    Break,
    Cont,
    Cancelled,
    Exit(i32),
}

type Res = Result<Val, Sig>;

impl Val {
    #[inline]
    fn is_truthy(&self) -> bool {
        match self {
            Val::None => false,
            Val::Bool(b) => *b,
            Val::Int(i) => *i != 0,
            Val::Float(f) => *f != 0.0 && !f.is_nan(),
            Val::Str(s) => !s.is_empty(),
            Val::Bytes(b) => !b.borrow().is_empty(),
            Val::List(l) => !l.borrow().is_empty(),
            Val::Rec(r) => !r.borrow().is_empty(),
            Val::Dict(d) => !d.borrow().is_empty(),
            Val::Set(s) => !s.borrow().is_empty(),
            Val::Range(a, b) => a < b,
            Val::Chan(_)
            | Val::Atom(_)
            | Val::TcpStream(_)
            | Val::TcpListener(_)
            | Val::Regex(_)
            | Val::Db(_)
            | Val::FnRef(_)
            | Val::Closure(_)
            | Val::TypeRef(_) => true,
        }
    }

    fn type_id(&self) -> u16 {
        match self {
            Val::Int(_) => TYPE_INT,
            Val::Float(_) => TYPE_FLT,
            Val::Str(_) => TYPE_STR,
            Val::Bool(_) => TYPE_BOOL,
            Val::None => TYPE_NONE,
            Val::Bytes(_) => TYPE_BYTES,
            Val::List(_) | Val::Range(_, _) => TYPE_LIST,
            Val::Rec(_) => TYPE_REC,
            Val::Dict(_) => TYPE_DICT,
            Val::Set(_) => TYPE_SET,
            Val::Chan(_) => TYPE_CHAN,
            Val::Atom(_) => TYPE_ATOM,
            Val::Regex(_) => TYPE_REGEX,
            Val::Db(_) => TYPE_DB,
            Val::FnRef(_) | Val::Closure(_) => TYPE_FN,
            Val::TcpStream(_) | Val::TcpListener(_) | Val::TypeRef(_) => TYPE_ANY,
        }
    }

    fn deep_copy(&self) -> Val {
        let mut seen: HashMap<usize, Val> = HashMap::new();
        self.deep_copy_inner(&mut seen, 0)
    }

    fn deep_copy_inner(&self, seen: &mut HashMap<usize, Val>, depth: usize) -> Val {
        if depth >= MAX_STRUCT_DEPTH {
            return self.clone();
        }
        match self {
            Val::Bytes(b) => Val::Bytes(Rc::new(RefCell::new(b.borrow().clone()))),
            Val::List(l) => {
                let ptr = Rc::as_ptr(l) as usize;
                if let Some(existing) = seen.get(&ptr) {
                    return existing.clone();
                }
                let src = l.borrow();
                let new_rc = Rc::new(RefCell::new(Vec::with_capacity(src.len())));
                let new_val = Val::List(Rc::clone(&new_rc));
                seen.insert(ptr, new_val.clone());
                let cloned: Vec<Val> = src
                    .iter()
                    .map(|v| v.deep_copy_inner(seen, depth + 1))
                    .collect();
                *new_rc.borrow_mut() = cloned;
                new_val
            }
            Val::Rec(r) => {
                let ptr = Rc::as_ptr(r) as usize;
                if let Some(existing) = seen.get(&ptr) {
                    return existing.clone();
                }
                let src = r.borrow();
                let new_rc = Rc::new(RefCell::new(Vec::with_capacity(src.len())));
                let new_val = Val::Rec(Rc::clone(&new_rc));
                seen.insert(ptr, new_val.clone());
                let cloned: Vec<(u16, Val)> = src
                    .iter()
                    .map(|(k, v)| (*k, v.deep_copy_inner(seen, depth + 1)))
                    .collect();
                *new_rc.borrow_mut() = cloned;
                new_val
            }
            Val::Dict(d) => {
                let ptr = Rc::as_ptr(d) as usize;
                if let Some(existing) = seen.get(&ptr) {
                    return existing.clone();
                }
                let src = d.borrow();
                let new_rc = Rc::new(RefCell::new(OrderedDict::with_capacity(src.len())));
                let new_val = Val::Dict(Rc::clone(&new_rc));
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
            Val::Set(s) => {
                let ptr = Rc::as_ptr(s) as usize;
                if let Some(existing) = seen.get(&ptr) {
                    return existing.clone();
                }
                let src = s.borrow();
                let new_rc = Rc::new(RefCell::new(OrderedSet::with_capacity(src.len())));
                let new_val = Val::Set(Rc::clone(&new_rc));
                seen.insert(ptr, new_val.clone());
                let items: Vec<Val> = src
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

    #[inline]
    fn structural_eq(&self, other: &Val) -> bool {
        let mut seen: Vec<(usize, usize)> = Vec::new();
        self.structural_eq_inner(other, &mut seen, 0)
    }

    fn structural_eq_inner(
        &self,
        other: &Val,
        seen: &mut Vec<(usize, usize)>,
        depth: usize,
    ) -> bool {
        if depth >= MAX_STRUCT_DEPTH {
            return false;
        }
        match (self, other) {
            (Val::None, Val::None) => true,
            (Val::Bool(a), Val::Bool(b)) => a == b,
            (Val::Int(a), Val::Int(b)) => a == b,
            (Val::Float(a), Val::Float(b)) => a == b,
            (Val::Int(a), Val::Float(b)) => (*a as f64) == *b,
            (Val::Float(a), Val::Int(b)) => *a == (*b as f64),
            (Val::Str(a), Val::Str(b)) => Rc::ptr_eq(a, b) || a == b,
            (Val::Bytes(a), Val::Bytes(b)) => Rc::ptr_eq(a, b) || *a.borrow() == *b.borrow(),
            (Val::Chan(a), Val::Chan(b)) => Arc::ptr_eq(&a.inner, &b.inner),
            (Val::Atom(a), Val::Atom(b)) => Arc::ptr_eq(&a.inner, &b.inner),
            (Val::TcpStream(a), Val::TcpStream(b)) => a.ptr_eq(b),
            (Val::TcpListener(a), Val::TcpListener(b)) => a.ptr_eq(b),
            (Val::Regex(a), Val::Regex(b)) => a.pattern == b.pattern,
            (Val::Db(a), Val::Db(b)) => a.ptr_eq(b),
            (Val::Range(a1, b1), Val::Range(a2, b2)) => a1 == a2 && b1 == b2,
            (Val::FnRef(a), Val::FnRef(b)) => a == b,
            (Val::TypeRef(a), Val::TypeRef(b)) => a == b,
            (Val::List(a), Val::List(b)) => {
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
            (Val::Rec(a), Val::Rec(b)) => {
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
            (Val::Dict(a), Val::Dict(b)) => {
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
                            Val::Str(s) => b.str_index.get(s.as_ref()).map(|&i| &b.entries[i].1),
                            Val::Int(n) => b.int_index.get(n).map(|&i| &b.entries[i].1),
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
            (Val::Set(a), Val::Set(b)) => {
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
                        Val::Str(s) => b.str_index.contains_key(s.as_ref()),
                        Val::Int(n) => b.int_index.contains_key(n),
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

    fn format_rt(&self, rt: &Rt) -> String {
        let mut seen: Vec<usize> = Vec::new();
        self.format_rt_inner(rt, &mut seen)
    }

    fn format_rt_inner(&self, rt: &Rt, seen: &mut Vec<usize>) -> String {
        match self {
            Val::None => "none".to_string(),
            Val::Bool(b) => b.to_string(),
            Val::Int(i) => i.to_string(),
            Val::Float(f) => {
                if f.fract() == 0.0 && f.is_finite() {
                    format!("{f:.1}")
                } else {
                    format!("{f}")
                }
            }
            Val::Str(s) => s.to_string(),
            Val::Bytes(b) => {
                let parts: Vec<String> = b.borrow().iter().map(|x| x.to_string()).collect();
                format!("bytes[{}]", parts.join(", "))
            }
            Val::List(l) => {
                let ptr = Rc::as_ptr(l) as usize;
                if seen.contains(&ptr) {
                    return "[...]".to_string();
                }
                seen.push(ptr);
                let parts: Vec<String> = l
                    .borrow()
                    .iter()
                    .map(|v| format_repr_inner(v, rt, seen))
                    .collect();
                seen.pop();
                format!("[{}]", parts.join(", "))
            }
            Val::Rec(r) => {
                let ptr = Rc::as_ptr(r) as usize;
                if seen.contains(&ptr) {
                    return "{...}".to_string();
                }
                seen.push(ptr);
                let parts: Vec<String> = r
                    .borrow()
                    .iter()
                    .map(|(k, v)| {
                        let kn = rt.keys.get(*k as usize).map(String::as_str).unwrap_or("?");
                        format!("{kn}: {}", format_repr_inner(v, rt, seen))
                    })
                    .collect();
                seen.pop();
                format!("{{{}}}", parts.join(", "))
            }
            Val::Dict(d) => {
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
                            format_repr_inner(k, rt, seen),
                            format_repr_inner(v, rt, seen)
                        )
                    })
                    .collect();
                seen.pop();
                format!("dict{{{}}}", parts.join(", "))
            }
            Val::Set(s) => {
                let ptr = Rc::as_ptr(s) as usize;
                if seen.contains(&ptr) {
                    return "set[...]".to_string();
                }
                seen.push(ptr);
                let parts: Vec<String> = s
                    .borrow()
                    .iter()
                    .map(|v| format_repr_inner(v, rt, seen))
                    .collect();
                seen.pop();
                format!("set[{}]", parts.join(", "))
            }
            Val::Chan(_) => "<chan>".to_string(),
            Val::Atom(_) => "<atom>".to_string(),
            Val::TcpStream(_) => "<tcp:stream>".to_string(),
            Val::TcpListener(_) => "<tcp:listener>".to_string(),
            Val::Regex(r) => format!("<regex:/{}/>", r.pattern),
            Val::Db(_) => "<db:sqlite>".to_string(),
            Val::Range(a, b) => format!("{a}..{b}"),
            Val::FnRef(id) => format!("#{id}"),
            Val::Closure(_) => "<fn>".to_string(),
            Val::TypeRef(tid) => rt.type_name(*tid).to_string(),
        }
    }
}

fn format_repr_inner(v: &Val, rt: &Rt, seen: &mut Vec<usize>) -> String {
    match v {
        Val::Str(s) => format!("{s:?}"),
        other => other.format_rt_inner(rt, seen),
    }
}

#[derive(Clone)]
struct Route {
    method: String,
    path: String,
    schema_type: Option<u16>,
    handler: Val,
}

struct TypeSchema {
    name: String,
    fields: Vec<(u16, u16)>,
}

#[derive(Clone)]
struct WorkerRtCfg {
    raw_strs: &'static [&'static str],
    keys: Vec<String>,
    raw_types: &'static [(&'static str, &'static [(u16, u16)])],
    user_dispatch: fn(&mut Rt, u16, &[Val]) -> Res,
    const_cache: Vec<Option<SendVal>>,
}

struct Rt {
    raw_strs: &'static [&'static str],
    raw_types: &'static [(&'static str, &'static [(u16, u16)])],
    strs: Vec<Rc<str>>,
    keys: Vec<String>,
    key_index: FxHashMap<String, u16>,
    key_cache: [Option<(Rc<str>, u16)>; 4],
    key_cache_next: usize,
    types: Vec<TypeSchema>,
    routes: Vec<Route>,
    middlewares: Vec<Val>,
    defers: Vec<Box<dyn FnOnce(&mut Rt)>>,
    cancel: Option<Arc<AtomicBool>>,
    user_dispatch: fn(&mut Rt, u16, &[Val]) -> Res,
    call_depth: usize,
    pending_http_bytes: Option<Vec<u8>>,
    pending_http_headers: Option<Vec<(String, String)>>,
    pending_http_query: Option<String>,
    const_cache: Vec<Option<Val>>,
    const_initializing: Vec<bool>,
    send_alias_map: RefCell<Option<HashMap<usize, usize>>>,
    recv_alias_map: Option<HashMap<usize, Val>>,
}

impl Rt {
    fn new(
        strs: &'static [&'static str],
        keys: &[&str],
        types: &'static [(&'static str, &'static [(u16, u16)])],
        user_dispatch: fn(&mut Rt, u16, &[Val]) -> Res,
    ) -> Self {
        let mut key_index = FxHashMap::with_capacity_and_hasher(keys.len(), Default::default());
        let mut key_vec = Vec::with_capacity(keys.len());
        for (i, &k) in keys.iter().enumerate() {
            key_vec.push(k.to_string());
            key_index.insert(k.to_string(), i as u16);
        }
        Self {
            raw_strs: strs,
            raw_types: types,
            strs: strs.iter().map(|&s| Rc::from(s)).collect(),
            keys: key_vec,
            key_index,
            key_cache: [None, None, None, None],
            key_cache_next: 0,
            types: types
                .iter()
                .map(|(name, fields)| TypeSchema {
                    name: (*name).to_string(),
                    fields: fields.to_vec(),
                })
                .collect(),
            routes: Vec::new(),
            middlewares: Vec::new(),
            defers: Vec::new(),
            cancel: None,
            user_dispatch,
            call_depth: 0,
            pending_http_bytes: None,
            pending_http_headers: None,
            pending_http_query: None,
            const_cache: Vec::new(),
            const_initializing: Vec::new(),
            send_alias_map: RefCell::new(None),
            recv_alias_map: None,
        }
    }

    fn init_const_slots(&mut self, count: usize) {
        self.const_cache.resize(count, None);
        self.const_initializing.resize(count, false);
    }

    fn worker_cfg(&self) -> WorkerRtCfg {
        let const_cache = self
            .const_cache
            .iter()
            .map(|opt| opt.as_ref().and_then(|v| to_send_val(self, v)))
            .collect();
        WorkerRtCfg {
            raw_strs: self.raw_strs,
            keys: self.keys.clone(),
            raw_types: self.raw_types,
            user_dispatch: self.user_dispatch,
            const_cache,
        }
    }

    fn from_worker_cfg(cfg: WorkerRtCfg, cancel: Arc<AtomicBool>) -> Self {
        let mut key_index = FxHashMap::with_capacity_and_hasher(cfg.keys.len(), Default::default());
        for (i, k) in cfg.keys.iter().enumerate() {
            key_index.insert(k.clone(), i as u16);
        }
        let num_consts = cfg.const_cache.len();
        let mut rt = Self {
            raw_strs: cfg.raw_strs,
            raw_types: cfg.raw_types,
            strs: cfg.raw_strs.iter().map(|&s| Rc::from(s)).collect(),
            keys: cfg.keys,
            key_index,
            key_cache: [None, None, None, None],
            key_cache_next: 0,
            types: cfg
                .raw_types
                .iter()
                .map(|(name, fields)| TypeSchema {
                    name: (*name).to_string(),
                    fields: fields.to_vec(),
                })
                .collect(),
            routes: Vec::new(),
            middlewares: Vec::new(),
            defers: Vec::new(),
            cancel: Some(cancel),
            user_dispatch: cfg.user_dispatch,
            call_depth: 0,
            pending_http_bytes: None,
            pending_http_headers: None,
            pending_http_query: None,
            const_cache: vec![None; num_consts],
            const_initializing: vec![false; num_consts],
            send_alias_map: RefCell::new(None),
            recv_alias_map: None,
        };
        for (i, opt) in cfg.const_cache.into_iter().enumerate() {
            if let Some(sv) = opt {
                let v = from_send_val(&mut rt, sv);
                rt.const_cache[i] = Some(v);
            }
        }
        rt
    }

    #[inline]
    fn with_call_depth<F: FnOnce(&mut Rt) -> Res>(&mut self, f: F) -> Res {
        if self.call_depth >= MAX_CALL_DEPTH {
            return Err(Sig::Err("maximum recursion depth exceeded".to_string()));
        }
        self.call_depth += 1;
        let res = f(self);
        self.call_depth -= 1;
        res
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|c| c.load(Ordering::Relaxed))
    }

    #[inline]
    fn intern_key(&mut self, k: &str) -> u16 {
        if let Some(&id) = self.key_index.get(k) {
            return id;
        }
        let id = self.keys.len() as u16;
        self.keys.push(k.to_string());
        self.key_index.insert(k.to_string(), id);
        id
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
        let kid = self.key_index.get(key.as_ref()).copied()?;
        let idx = self.key_cache_next & 3;
        self.key_cache[idx] = Some((Rc::clone(key), kid));
        self.key_cache_next = idx + 1;
        Some(kid)
    }

    #[inline]
    fn str_lit(&self, sid: u16) -> Val {
        Val::Str(Rc::clone(&self.strs[sid as usize]))
    }

    fn type_name(&self, tid: u16) -> &str {
        match tid {
            TYPE_INT => "int",
            TYPE_FLT => "flt",
            TYPE_STR => "str",
            TYPE_BOOL => "bool",
            TYPE_NONE => "none",
            TYPE_ANY => "any",
            TYPE_LIST => "list",
            TYPE_REC => "rec",
            TYPE_DICT => "dict",
            TYPE_FN => "fn",
            TYPE_BYTES => "bytes",
            TYPE_SET => "set",
            TYPE_CHAN => "chan",
            TYPE_ATOM => "atom",
            TYPE_REGEX => "regex",
            TYPE_DB => "db",
            u if u >= FIRST_USER_TYPE_ID => self
                .types
                .get((u - FIRST_USER_TYPE_ID) as usize)
                .map(|t| t.name.as_str())
                .unwrap_or("type"),
            _ => "type",
        }
    }

    fn run_defers(&mut self, base: usize) {
        while self.defers.len() > base {
            if let Some(f) = self.defers.pop() {
                f(self);
            }
        }
    }

    #[inline]
    fn call_val(&mut self, target: &Val, args: &[Val]) -> Res {
        match target {
            Val::Closure(f) => (f.call)(self, args),
            Val::FnRef(id) if *id < 128 => rt_intrinsic(self, *id, args),
            Val::FnRef(id) => (self.user_dispatch)(self, *id, args),
            other => Err(Sig::Err(format!(
                "attempted to call non-callable value `{}`",
                other.format_rt(self)
            ))),
        }
    }

    fn make_http_err(&mut self, status: i64, msg: &str) -> Val {
        let k_status = self.intern_key("status");
        let k_error = self.intern_key("error");
        Val::Rec(Rc::new(RefCell::new(vec![
            (k_status, Val::Int(status)),
            (k_error, Val::Str(Rc::from(msg))),
        ])))
    }

    fn build_multipart_value(&mut self, parts: Vec<codec_native::MultipartPart>) -> Val {
        let k_parts = self.intern_key("parts");
        let k_fields = self.intern_key("fields");
        let k_files = self.intern_key("files");
        let k_name = self.intern_key("name");
        let k_filename = self.intern_key("filename");
        let k_content_type = self.intern_key("content_type");
        let k_headers = self.intern_key("headers");
        let k_bytes = self.intern_key("bytes");
        let k_text = self.intern_key("text");

        let mut parts_list = Vec::with_capacity(parts.len());
        let mut fields_dict = OrderedDict::new();
        let mut files_dict = OrderedDict::new();

        for part in parts {
            let mut hdr_dict = OrderedDict::with_capacity(part.headers.len());
            for (hk, hv) in part.headers {
                hdr_dict.set(Val::Str(Rc::from(hk)), Val::Str(Rc::from(hv)));
            }
            let text_opt = std::str::from_utf8(&part.bytes).ok().map(String::from);
            let is_file = part.filename.is_some();
            let part_name_for_map = part.name.clone();
            if !is_file && !part.name.is_empty() {
                let field_val = text_opt
                    .clone()
                    .unwrap_or_else(|| String::from_utf8_lossy(&part.bytes).into_owned());
                fields_dict.set(
                    Val::Str(Rc::from(part.name.clone())),
                    Val::Str(Rc::from(field_val)),
                );
            }
            let part_rec = Val::Rec(Rc::new(RefCell::new(vec![
                (k_name, Val::Str(Rc::from(part.name))),
                (
                    k_filename,
                    part.filename
                        .map(|f| Val::Str(Rc::from(f)))
                        .unwrap_or(Val::None),
                ),
                (
                    k_content_type,
                    part.content_type
                        .map(|c| Val::Str(Rc::from(c)))
                        .unwrap_or(Val::None),
                ),
                (k_headers, Val::Dict(Rc::new(RefCell::new(hdr_dict)))),
                (k_bytes, Val::Bytes(Rc::new(RefCell::new(part.bytes)))),
                (
                    k_text,
                    text_opt
                        .map(|t| Val::Str(Rc::from(t)))
                        .unwrap_or(Val::None),
                ),
            ])));
            if is_file && !part_name_for_map.is_empty() {
                files_dict.set(Val::Str(Rc::from(part_name_for_map)), part_rec.clone());
            }
            parts_list.push(part_rec);
        }

        Val::Rec(Rc::new(RefCell::new(vec![
            (k_parts, Val::List(Rc::new(RefCell::new(parts_list)))),
            (k_fields, Val::Dict(Rc::new(RefCell::new(fields_dict)))),
            (k_files, Val::Dict(Rc::new(RefCell::new(files_dict)))),
        ])))
    }

    fn dispatch_http(&mut self, method: &str, req_path: &str, json_body: Option<Val>) -> Val {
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
            hdr_dict.set(Val::Str(Rc::from(k)), Val::Str(Rc::from(v)));
        }

        let qp_pairs = codec_native::parse_query_pairs(&raw_query);
        let mut qp_dict = OrderedDict::with_capacity(qp_pairs.len());
        for (k, v) in qp_pairs {
            qp_dict.set(Val::Str(Rc::from(k)), Val::Str(Rc::from(v)));
        }

        let multipart_val = if let Some(ct) = ct_header.as_deref()
            && ct.to_ascii_lowercase().starts_with("multipart/form-data")
            && let Ok(parts) = codec_native::parse_multipart(ct, &raw_bytes_val)
        {
            self.build_multipart_value(parts)
        } else {
            Val::None
        };

        let k_params = self.intern_key("params");
        let k_json = self.intern_key("json");
        let k_path = self.intern_key("path");
        let k_body = self.intern_key("body");
        let k_bytes = self.intern_key("bytes");
        let k_method = self.intern_key("method");
        let k_headers = self.intern_key("headers");
        let k_query = self.intern_key("query");
        let k_query_params = self.intern_key("query_params");
        let k_multipart = self.intern_key("multipart");

        let req = Val::Rec(Rc::new(RefCell::new(vec![
            (k_params, Val::Rec(Rc::new(RefCell::new(Vec::new())))),
            (k_json, json_body.clone().unwrap_or(Val::None)),
            (k_path, Val::Str(Rc::from(req_path))),
            (k_body, Val::Str(Rc::from(raw_body_str))),
            (k_bytes, Val::Bytes(Rc::new(RefCell::new(raw_bytes_val)))),
            (k_method, Val::Str(Rc::from(method.to_ascii_uppercase()))),
            (k_headers, Val::Dict(Rc::new(RefCell::new(hdr_dict)))),
            (k_query, Val::Str(Rc::from(raw_query))),
            (k_query_params, Val::Dict(Rc::new(RefCell::new(qp_dict)))),
            (k_multipart, multipart_val),
        ])));

        let mws = self.middlewares.clone();
        let method_owned = method.to_string();
        let path_owned = req_path.to_string();
        let mut chain: Val = Val::Closure(Rc::new(AotClosure {
            call: Box::new(move |rt: &mut Rt, args: &[Val]| -> Res {
                let r = args.first().cloned().unwrap_or(Val::None);
                rt.dispatch_http_route(&method_owned, &path_owned, json_body.clone(), r)
            }),
            parallel: None,
            parallel_call: None,
        }));
        for mw in mws.into_iter().rev() {
            let next_val = chain;
            chain = Val::Closure(Rc::new(AotClosure {
                call: Box::new(move |rt: &mut Rt, args: &[Val]| -> Res {
                    let r = args.first().cloned().unwrap_or(Val::None);
                    rt.call_val(&mw, &[r, next_val.clone()])
                }),
                parallel: None,
                parallel_call: None,
            }));
        }
        match self.call_val(&chain, &[req]) {
            Ok(v) | Err(Sig::Ret(v)) => v,
            Err(Sig::Throw(v)) => {
                let msg = v.format_rt(self);
                self.make_http_err(500, &msg)
            }
            Err(Sig::Err(e)) => self.make_http_err(500, &e),
            Err(_) => self.make_http_err(500, "unexpected control signal"),
        }
    }

    fn dispatch_http_route(
        &mut self,
        method: &str,
        req_path: &str,
        json_body: Option<Val>,
        req: Val,
    ) -> Res {
        let routes = self.routes.clone();
        for route in routes {
            if !route.method.eq_ignore_ascii_case(method) {
                continue;
            }
            let Some(raw_params) = match_route_path(&route.path, req_path) else {
                continue;
            };
            let mut params_fields: Vec<(u16, Val)> = Vec::new();
            for (k_name, raw_val, expected_ty) in raw_params {
                let kid = self.intern_key(&k_name);
                let parsed = match expected_ty.as_deref() {
                    Some("int") => match raw_val.parse::<i64>() {
                        Ok(i) => Val::Int(i),
                        Err(_) => {
                            return Ok(
                                self.make_http_err(400, &format!("invalid int param `{k_name}`"))
                            );
                        }
                    },
                    Some("flt" | "float") => match raw_val.parse::<f64>() {
                        Ok(f) => Val::Float(f),
                        Err(_) => {
                            return Ok(
                                self.make_http_err(400, &format!("invalid float param `{k_name}`"))
                            );
                        }
                    },
                    _ => Val::Str(Rc::from(raw_val)),
                };
                params_fields.push((kid, parsed));
            }

            if let Some(tid) = route.schema_type
                && tid >= FIRST_USER_TYPE_ID
                && let Some(schema) = self.types.get((tid - FIRST_USER_TYPE_ID) as usize)
            {
                let fields_clone = schema.fields.clone();
                let path_keys: HashSet<u16> = params_fields.iter().map(|(k, _)| *k).collect();
                let body_required: Vec<(u16, u16)> = fields_clone
                    .into_iter()
                    .filter(|(k, _)| !path_keys.contains(k))
                    .collect();
                if !body_required.is_empty() {
                    let Some(Val::Rec(body_rec)) = &json_body else {
                        return Ok(self.make_http_err(422, "missing or invalid JSON object body"));
                    };
                    let body_borrow = body_rec.borrow();
                    for (req_k, req_t) in body_required {
                        match body_borrow.iter().find(|(k, _)| *k == req_k) {
                            None => {
                                let kn = self
                                    .keys
                                    .get(req_k as usize)
                                    .cloned()
                                    .unwrap_or_else(|| "?".to_string());
                                return Ok(self.make_http_err(
                                    422,
                                    &format!("missing required field `{kn}`"),
                                ));
                            }
                            Some((_, val)) => {
                                if !rt_match_type(self, val, req_t) {
                                    let kn = self
                                        .keys
                                        .get(req_k as usize)
                                        .cloned()
                                        .unwrap_or_else(|| "?".to_string());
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

            let k_params = self.intern_key("params");
            if let Val::Rec(r) = &req {
                let params_val = Val::Rec(Rc::new(RefCell::new(params_fields)));
                let mut fields = r.borrow_mut();
                if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| *k == k_params) {
                    *slot = params_val;
                } else {
                    fields.push((k_params, params_val));
                }
            }
            return self.call_val(&route.handler, &[req]);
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
                && tid >= FIRST_USER_TYPE_ID
                && let Some(schema) = self.types.get((tid - FIRST_USER_TYPE_ID) as usize)
            {
                let path_param_names: HashSet<&str> =
                    raw_params.iter().map(|(k, _, _)| k.as_str()).collect();
                return schema.fields.iter().any(|(k, _)| {
                    self.keys
                        .get(*k as usize)
                        .is_none_or(|name| !path_param_names.contains(name.as_str()))
                });
            }
            return false;
        }
        false
    }

    fn format_http_response(&self, val: &Val) -> HttpReply {
        let mut extra_headers: Vec<(String, String)> = Vec::new();
        if let Val::Rec(r) = val {
            let fields = r.borrow();
            let mut status: Option<i64> = None;
            let mut body: Option<Val> = None;
            let mut error: Option<Val> = None;
            for (kid, v) in fields.iter() {
                if let Some(name) = self.keys.get(*kid as usize) {
                    match name.as_str() {
                        "status" => {
                            if let Val::Int(code) = v {
                                status = Some(*code);
                            }
                        }
                        "body" => body = Some(v.clone()),
                        "error" => error = Some(v.clone()),
                        "headers" => match v {
                            Val::Dict(d) => {
                                for (hk, hv) in d.borrow().iter() {
                                    let ks = hk.format_rt(self);
                                    let vs = hv.format_rt(self);
                                    if !ks.contains(['\r', '\n', ':'])
                                        && !vs.contains(['\r', '\n'])
                                    {
                                        extra_headers.push((ks, vs));
                                    }
                                }
                            }
                            Val::Rec(hr) => {
                                for (hkid, hv) in hr.borrow().iter() {
                                    if let Some(ks) = self.keys.get(*hkid as usize) {
                                        let vs = hv.format_rt(self);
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
                    let payload = format!("{{\"error\":{}}}", dump_json(&err, self));
                    return (code, "application/json", extra_headers, payload.into_bytes());
                }
                if let Some(b) = body {
                    if let Val::Bytes(raw) = b {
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
                        dump_json(&b, self).into_bytes(),
                    );
                }
            }
        }
        (
            200,
            "application/json",
            extra_headers,
            dump_json(val, self).into_bytes(),
        )
    }

    fn handle_http_job(&mut self, job: HttpJob) {
        let mut parse_err: Option<String> = None;
        let should_parse_json = is_json_content_type(job.content_type.as_deref())
            || self.matched_route_expects_json_body(&job.method, &job.path);
        let json_body = match job.raw_bytes {
            Some(ref raw) if !raw.is_empty() && should_parse_json => match std::str::from_utf8(raw)
            {
                Ok(s) if !s.trim().is_empty() => match parse_json(s, self) {
                    Ok(v) => Some(v),
                    Err(e) => {
                        parse_err = Some(format!("invalid JSON body: {e}"));
                        None
                    }
                },
                Ok(_) => None,
                Err(_) => {
                    parse_err = Some("invalid JSON body: invalid UTF-8".to_string());
                    None
                }
            },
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
            self.dispatch_http(&job.method, &job.path, json_body)
        };
        let resp = self.format_http_response(&response_val);
        let _ = job.reply.send(resp);
    }

    fn snapshot_http_handlers(
        &self,
        strict_shared: bool,
    ) -> Option<(Vec<SendRouteSpec>, Vec<Arc<ParallelWorkerInit>>)> {
        if !strict_shared {
            *self.send_alias_map.borrow_mut() = Some(HashMap::new());
        }
        let res = (|| {
            let make_init = |v: &Val| -> Option<Arc<ParallelWorkerInit>> {
                match v {
                    Val::FnRef(id) => {
                        let fid = *id;
                        Some(Arc::new(
                            Box::new(move |_rt: &mut Rt| Val::FnRef(fid)) as ParallelWorkerInit
                        ))
                    }
                    Val::Closure(cl) => cl
                        .parallel_call
                        .as_ref()
                        .and_then(|f| f(self, strict_shared))
                        .map(Arc::new),
                    _ => None,
                }
            };
            let mut s_routes = Vec::with_capacity(self.routes.len());
            for r in &self.routes {
                let init = make_init(&r.handler)?;
                s_routes.push(SendRouteSpec {
                    method: r.method.clone(),
                    path: r.path.clone(),
                    schema_type: r.schema_type,
                    handler: init,
                });
            }
            let mut s_mws = Vec::with_capacity(self.middlewares.len());
            for mw in &self.middlewares {
                s_mws.push(make_init(mw)?);
            }
            Some((s_routes, s_mws))
        })();
        if !strict_shared {
            *self.send_alias_map.borrow_mut() = None;
        }
        res
    }

    fn serve_http(&mut self, host: &str, port: u16) -> Result<(), String> {
        let addr = format!("{host}:{port}");
        let listener =
            TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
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

        if let Some((s_routes, s_mws)) = self.snapshot_http_handlers(true) {
            let pool_threads = thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(2, 16);
            let shared_rx = Arc::new(Mutex::new(job_rx));
            let base_cfg = self.worker_cfg();
            let routes_arc = Arc::new(s_routes);
            let mws_arc = Arc::new(s_mws);
            let mut handler_workers = Vec::with_capacity(pool_threads);
            for _ in 0..pool_threads {
                let rx = Arc::clone(&shared_rx);
                let cfg = base_cfg.clone();
                let sd = Arc::clone(&shutdown);
                let r_snap = Arc::clone(&routes_arc);
                let mw_snap = Arc::clone(&mws_arc);
                handler_workers.push(thread::spawn(move || {
                    let mut worker = Rt::from_worker_cfg(cfg, Arc::clone(&sd));
                    worker.routes = r_snap
                        .iter()
                        .map(|sr| Route {
                            method: sr.method.clone(),
                            path: sr.path.clone(),
                            schema_type: sr.schema_type,
                            handler: (sr.handler)(&mut worker),
                        })
                        .collect();
                    worker.middlewares = mw_snap
                        .iter()
                        .map(|mw| (mw)(&mut worker))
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
            for hw in handler_workers {
                let _ = hw.join();
            }
        } else {
            for job in job_rx {
                self.handle_http_job(job);
            }
        }

        shutdown.store(true, Ordering::Release);
        let wake_addr = wake_socket_addr(local_addr);
        let _ = TcpStream::connect(wake_addr);
        for w in workers {
            let _ = w.join();
        }
        Ok(())
    }

    fn start_http_server(&mut self, host: &str, port: u16) -> Result<Val, String> {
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
                    "http.start: route/middleware captures non-sendable mutable variable; use atom.new for shared state"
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
        let base_cfg = self.worker_cfg();
        let routes_arc = Arc::new(s_routes);
        let mws_arc = Arc::new(s_mws);
        for _ in 0..handler_count {
            let rx = Arc::clone(&shared_rx);
            let cfg = base_cfg.clone();
            let sd = Arc::clone(&shutdown);
            let r_snap = Arc::clone(&routes_arc);
            let mw_snap = Arc::clone(&mws_arc);
            threads.push(thread::spawn(move || {
                let mut worker = Rt::from_worker_cfg(cfg, Arc::clone(&sd));
                worker.recv_alias_map = Some(HashMap::new());
                worker.routes = r_snap
                    .iter()
                    .map(|sr| Route {
                        method: sr.method.clone(),
                        path: sr.path.clone(),
                        schema_type: sr.schema_type,
                        handler: (sr.handler)(&mut worker),
                    })
                    .collect();
                worker.middlewares = mw_snap
                    .iter()
                    .map(|mw| (mw)(&mut worker))
                    .collect();
                worker.recv_alias_map = None;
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
        let srv_close = srv.clone();
        let close_closure = Val::Closure(Rc::new(AotClosure {
            call: Box::new(move |_rt: &mut Rt, args: &[Val]| -> Res {
                if !args.is_empty() {
                    return Err(Sig::Err(format!(
                        "http server `close` expects 0 args, got {}",
                        args.len()
                    )));
                }
                srv_close.close();
                Ok(Val::None)
            }),
            parallel: None,
            parallel_call: None,
        }));
        let k_host = self.intern_key("host");
        let k_port = self.intern_key("port");
        let k_url = self.intern_key("url");
        let k_close = self.intern_key("close");
        let url_host = if host == "0.0.0.0" { "127.0.0.1" } else { host };
        Ok(Val::Rec(Rc::new(RefCell::new(vec![
            (k_host, Val::Str(Rc::from(host))),
            (k_port, Val::Int(actual_port as i64)),
            (k_url, Val::Str(Rc::from(format!("http://{url_host}:{actual_port}")))),
            (k_close, close_closure),
        ]))))
    }
}

fn wake_socket_addr(local_addr: std::net::SocketAddr) -> std::net::SocketAddr {
    if local_addr.ip().is_unspecified() {
        if local_addr.is_ipv6() {
            std::net::SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], local_addr.port()))
        } else {
            std::net::SocketAddr::from(([127, 0, 0, 1], local_addr.port()))
        }
    } else {
        local_addr
    }
}

#[derive(Clone)]
struct SharedHttpServer {
    inner: Arc<HttpServerInner>,
}

struct HttpServerInner {
    local_addr: std::net::SocketAddr,
    shutdown: Arc<AtomicBool>,
    threads: Mutex<Vec<thread::JoinHandle<()>>>,
    closed: AtomicBool,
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

    fn close(&self) {
        self.inner.close_inner();
    }
}

impl HttpServerInner {
    fn close_inner(&self) {
        if self.closed.swap(true, Ordering::AcqRel) {
            return;
        }
        self.shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(wake_socket_addr(self.local_addr));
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

struct SendRouteSpec {
    method: String,
    path: String,
    schema_type: Option<u16>,
    handler: Arc<ParallelWorkerInit>,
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
        let (path_s, query_s) = raw_target.split_once('?').unwrap_or((raw_target, ""));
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

// =============================================================================
// Core Opcode Runtime Helpers (All #[inline] for LLVM Inlining)
// =============================================================================

#[inline]
fn as_i64(v: &Val) -> Result<i64, Sig> {
    match v {
        Val::Int(i) => Ok(*i),
        _ => Err(Sig::Err("expected integer operand".to_string())),
    }
}

#[inline]
fn as_f64(v: &Val) -> Result<f64, Sig> {
    match v {
        Val::Int(i) => Ok(*i as f64),
        Val::Float(f) => Ok(*f),
        _ => Err(Sig::Err("expected numeric operand".to_string())),
    }
}

#[inline]
fn as_str(v: Option<&Val>) -> Result<&str, Sig> {
    match v {
        Some(Val::Str(s)) => Ok(s.as_ref()),
        _ => Err(Sig::Err("expected string argument".to_string())),
    }
}

#[inline]
fn rt_add(a: &Val, b: &Val) -> Res {
    match (a, b) {
        (Val::Int(x), Val::Int(y)) => Ok(Val::Int(x.wrapping_add(*y))),
        (Val::Float(x), Val::Float(y)) => Ok(Val::Float(x + y)),
        (Val::Int(x), Val::Float(y)) => Ok(Val::Float(*x as f64 + y)),
        (Val::Float(x), Val::Int(y)) => Ok(Val::Float(x + *y as f64)),
        _ => Err(Sig::Err("arithmetic operators require numeric operands".to_string())),
    }
}

#[inline]
fn rt_sub(a: &Val, b: &Val) -> Res {
    match (a, b) {
        (Val::Int(x), Val::Int(y)) => Ok(Val::Int(x.wrapping_sub(*y))),
        (Val::Float(x), Val::Float(y)) => Ok(Val::Float(x - y)),
        (Val::Int(x), Val::Float(y)) => Ok(Val::Float(*x as f64 - y)),
        (Val::Float(x), Val::Int(y)) => Ok(Val::Float(x - *y as f64)),
        _ => Err(Sig::Err("arithmetic operators require numeric operands".to_string())),
    }
}

#[inline]
fn rt_mul(a: &Val, b: &Val) -> Res {
    match (a, b) {
        (Val::Int(x), Val::Int(y)) => Ok(Val::Int(x.wrapping_mul(*y))),
        (Val::Float(x), Val::Float(y)) => Ok(Val::Float(x * y)),
        (Val::Int(x), Val::Float(y)) => Ok(Val::Float(*x as f64 * y)),
        (Val::Float(x), Val::Int(y)) => Ok(Val::Float(x * *y as f64)),
        _ => Err(Sig::Err("arithmetic operators require numeric operands".to_string())),
    }
}

#[inline]
fn rt_div(a: &Val, b: &Val) -> Res {
    let fa = as_f64(a)?;
    let fb = as_f64(b)?;
    if fb == 0.0 {
        Err(Sig::Throw(Val::Str(Rc::from("division by zero"))))
    } else {
        Ok(Val::Float(fa / fb))
    }
}

#[inline]
fn rt_idiv(a: &Val, b: &Val) -> Res {
    let ia = as_i64(a)?;
    let ib = as_i64(b)?;
    if ib == 0 {
        Err(Sig::Throw(Val::Str(Rc::from("integer division by zero"))))
    } else {
        Ok(Val::Int(ia / ib))
    }
}

#[inline]
fn rt_mod(a: &Val, b: &Val) -> Res {
    match (a, b) {
        (Val::Int(x), Val::Int(y)) => {
            if *y == 0 {
                Err(Sig::Throw(Val::Str(Rc::from("modulo by zero"))))
            } else {
                Ok(Val::Int(x % y))
            }
        }
        (Val::Float(x), Val::Float(y)) => Ok(Val::Float(x % y)),
        (Val::Int(x), Val::Float(y)) => Ok(Val::Float(*x as f64 % y)),
        (Val::Float(x), Val::Int(y)) => Ok(Val::Float(x % *y as f64)),
        _ => Err(Sig::Err("arithmetic operators require numeric operands".to_string())),
    }
}

#[inline]
fn rt_pow(a: &Val, b: &Val) -> Res {
    match (a, b) {
        (Val::Int(x), Val::Int(y)) if *y >= 0 => Ok(Val::Int(x.pow(*y as u32))),
        (a, b) => Ok(Val::Float(as_f64(a)?.powf(as_f64(b)?))),
    }
}

#[inline]
fn rt_neg(a: &Val) -> Res {
    match a {
        Val::Int(i) => Ok(Val::Int(-i)),
        Val::Float(f) => Ok(Val::Float(-f)),
        _ => Err(Sig::Err("<NEG> requires numeric operand".to_string())),
    }
}

#[inline]
fn compare_vals(a: &Val, b: &Val) -> Result<std::cmp::Ordering, Sig> {
    match (a, b) {
        (Val::Int(x), Val::Int(y)) => Ok(x.cmp(y)),
        (Val::Float(x), Val::Float(y)) => x
            .partial_cmp(y)
            .ok_or_else(|| Sig::Err("cannot compare NaN".to_string())),
        (Val::Int(x), Val::Float(y)) => (*x as f64)
            .partial_cmp(y)
            .ok_or_else(|| Sig::Err("cannot compare NaN".to_string())),
        (Val::Float(x), Val::Int(y)) => x
            .partial_cmp(&(*y as f64))
            .ok_or_else(|| Sig::Err("cannot compare NaN".to_string())),
        (Val::Str(x), Val::Str(y)) => Ok(x.cmp(y)),
        (Val::Bool(x), Val::Bool(y)) => Ok(x.cmp(y)),
        (Val::None, Val::None) => Ok(std::cmp::Ordering::Equal),
        (Val::None, _) => Ok(std::cmp::Ordering::Less),
        (_, Val::None) => Ok(std::cmp::Ordering::Greater),
        _ => Err(Sig::Err("incomparable value types".to_string())),
    }
}

#[inline]
fn rt_lt(a: &Val, b: &Val) -> Res {
    Ok(Val::Bool(compare_vals(a, b)?.is_lt()))
}
#[inline]
fn rt_lte(a: &Val, b: &Val) -> Res {
    Ok(Val::Bool(compare_vals(a, b)?.is_le()))
}
#[inline]
fn rt_gt(a: &Val, b: &Val) -> Res {
    Ok(Val::Bool(compare_vals(a, b)?.is_gt()))
}
#[inline]
fn rt_gte(a: &Val, b: &Val) -> Res {
    Ok(Val::Bool(compare_vals(a, b)?.is_ge()))
}

#[inline]
fn rt_band(a: &Val, b: &Val) -> Res {
    Ok(Val::Int(as_i64(a)? & as_i64(b)?))
}
#[inline]
fn rt_bor(a: &Val, b: &Val) -> Res {
    Ok(Val::Int(as_i64(a)? | as_i64(b)?))
}
#[inline]
fn rt_bxor(a: &Val, b: &Val) -> Res {
    Ok(Val::Int(as_i64(a)? ^ as_i64(b)?))
}
#[inline]
fn rt_bnot(a: &Val) -> Res {
    Ok(Val::Int(!as_i64(a)?))
}
#[inline]
fn rt_shl(a: &Val, b: &Val) -> Res {
    Ok(Val::Int(as_i64(a)?.wrapping_shl(as_i64(b)? as u32)))
}
#[inline]
fn rt_shr(a: &Val, b: &Val) -> Res {
    Ok(Val::Int(as_i64(a)?.wrapping_shr(as_i64(b)? as u32)))
}

#[inline]
fn rt_range(a: &Val, b: &Val) -> Res {
    Ok(Val::Range(as_i64(a)?, as_i64(b)?))
}

#[inline]
fn rt_eq_str(v: &Val, s: &str) -> bool {
    matches!(v, Val::Str(vs) if vs.as_ref() == s)
}

#[inline]
fn rt_to_str(rt: &Rt, v: &Val) -> Val {
    match v {
        Val::Str(s) => Val::Str(Rc::clone(s)),
        other => Val::Str(Rc::from(other.format_rt(rt))),
    }
}

#[inline]
fn rt_to_str_owned(rt: &Rt, v: Val) -> Val {
    match v {
        Val::Str(s) => Val::Str(s),
        other => Val::Str(Rc::from(other.format_rt(rt))),
    }
}

#[inline]
fn rt_add_assign_slot(slot: &mut Val, rhs: &Val) -> Result<(), Sig> {
    match (&*slot, rhs) {
        (Val::Int(x), Val::Int(y)) => {
            *slot = Val::Int(x.wrapping_add(*y));
            Ok(())
        }
        (Val::Float(x), Val::Float(y)) => {
            *slot = Val::Float(x + y);
            Ok(())
        }
        (Val::Int(x), Val::Float(y)) => {
            *slot = Val::Float(*x as f64 + y);
            Ok(())
        }
        (Val::Float(x), Val::Int(y)) => {
            *slot = Val::Float(x + *y as f64);
            Ok(())
        }
        _ => Err(Sig::Err("arithmetic operators require numeric operands".to_string())),
    }
}

#[inline]
fn rt_add_assign_k(obj: &Val, kid: u16, rhs: &Val) -> Result<(), Sig> {
    match obj {
        Val::Rec(r) => {
            let mut fields = r.borrow_mut();
            if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| *k == kid) {
                rt_add_assign_slot(slot, rhs)
            } else {
                Err(Sig::Err("arithmetic operators require numeric operands".to_string()))
            }
        }
        _ => Err(Sig::Err("<SET_K> target must be a record".to_string())),
    }
}

#[inline]
fn rt_drop_take(col: &Val, drop_v: &Val, take_v: &Val) -> Res {
    let drop_n = as_i64(drop_v)?.max(0) as usize;
    let take_n = as_i64(take_v)?.max(0) as usize;
    match col {
        Val::List(l) => {
            let items = l.borrow();
            let s = drop_n.min(items.len());
            let e = s.saturating_add(take_n).min(items.len());
            Ok(Val::List(Rc::new(RefCell::new(items[s..e].to_vec()))))
        }
        Val::Range(a, b) => {
            let len = (*b - *a).max(0) as usize;
            let s = drop_n.min(len);
            let e = s.saturating_add(take_n).min(len);
            let start = *a + s as i64;
            let end = *a + e as i64;
            Ok(Val::List(Rc::new(RefCell::new(
                (start..end).map(Val::Int).collect(),
            ))))
        }
        other => {
            let items = collect_iterable(other.clone())?;
            Ok(Val::List(Rc::new(RefCell::new(
                items.into_iter().skip(drop_n).take(take_n).collect(),
            ))))
        }
    }
}

#[inline]
fn rt_get_k(obj: &Val, kid: u16) -> Res {
    match obj {
        Val::Rec(r) => {
            let v = r
                .borrow()
                .iter()
                .find(|(k, _)| *k == kid)
                .map(|(_, v)| v.clone())
                .unwrap_or(Val::None);
            Ok(v)
        }
        Val::TcpListener(l) => {
            let kname = KEYS.get(kid as usize).copied().unwrap_or("");
            Ok(match kname {
                "port" => l.local_port().map(Val::Int).unwrap_or(Val::None),
                "addr" | "local_addr" => l
                    .local_addr()
                    .map(|s| Val::Str(Rc::from(s)))
                    .unwrap_or(Val::None),
                _ => Val::None,
            })
        }
        Val::TcpStream(s) => {
            let kname = KEYS.get(kid as usize).copied().unwrap_or("");
            Ok(match kname {
                "port" => s.local_port().map(Val::Int).unwrap_or(Val::None),
                "addr" | "local_addr" => s
                    .local_addr()
                    .map(|a| Val::Str(Rc::from(a)))
                    .unwrap_or(Val::None),
                "peer_addr" => s
                    .peer_addr()
                    .map(|a| Val::Str(Rc::from(a)))
                    .unwrap_or(Val::None),
                _ => Val::None,
            })
        }
        _ => Err(Sig::Err("<GET_K> requires record operand".to_string())),
    }
}

#[inline]
fn rt_opt_get(obj: &Val, kid: u16) -> Val {
    match obj {
        Val::Rec(r) => r
            .borrow()
            .iter()
            .find(|(k, _)| *k == kid)
            .map(|(_, v)| v.clone())
            .unwrap_or(Val::None),
        Val::TcpListener(l) => {
            let kname = KEYS.get(kid as usize).copied().unwrap_or("");
            match kname {
                "port" => l.local_port().map(Val::Int).unwrap_or(Val::None),
                "addr" | "local_addr" => l
                    .local_addr()
                    .map(|s| Val::Str(Rc::from(s)))
                    .unwrap_or(Val::None),
                _ => Val::None,
            }
        }
        Val::TcpStream(s) => {
            let kname = KEYS.get(kid as usize).copied().unwrap_or("");
            match kname {
                "port" => s.local_port().map(Val::Int).unwrap_or(Val::None),
                "addr" | "local_addr" => s
                    .local_addr()
                    .map(|a| Val::Str(Rc::from(a)))
                    .unwrap_or(Val::None),
                "peer_addr" => s
                    .peer_addr()
                    .map(|a| Val::Str(Rc::from(a)))
                    .unwrap_or(Val::None),
                _ => Val::None,
            }
        }
        _ => Val::None,
    }
}

#[inline]
fn rt_set_k(obj: &Val, kid: u16, val: Val) -> Res {
    match obj {
        Val::Rec(r) => {
            let mut fields = r.borrow_mut();
            if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| *k == kid) {
                *slot = val.clone();
            } else {
                fields.push((kid, val.clone()));
            }
            Ok(val)
        }
        _ => Err(Sig::Err("<SET_K> target must be a record".to_string())),
    }
}

#[inline]
fn rt_set_k_stmt(obj: &Val, kid: u16, val: Val) -> Result<(), Sig> {
    match obj {
        Val::Rec(r) => {
            let mut fields = r.borrow_mut();
            if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| *k == kid) {
                *slot = val;
            } else {
                fields.push((kid, val));
            }
            Ok(())
        }
        _ => Err(Sig::Err("<SET_K> target must be a record".to_string())),
    }
}

#[inline]
fn resolve_index(i: i64, len: usize) -> Option<usize> {
    let idx = if i < 0 { len as i64 + i } else { i };
    if idx >= 0 && (idx as usize) < len {
        Some(idx as usize)
    } else {
        None
    }
}

#[inline]
fn clamp_slice_idx(i: i64, len: i64) -> usize {
    let idx = if i < 0 { len + i } else { i };
    idx.clamp(0, len) as usize
}

#[inline]
fn rt_get_i(rt: &mut Rt, col: &Val, idx: &Val) -> Val {
    match (col, idx) {
        (Val::List(l), Val::Int(i)) => {
            let items = l.borrow();
            resolve_index(*i, items.len())
                .map(|ui| items[ui].clone())
                .unwrap_or(Val::None)
        }
        (Val::Bytes(b), Val::Int(i)) => {
            let items = b.borrow();
            resolve_index(*i, items.len())
                .map(|ui| Val::Int(items[ui] as i64))
                .unwrap_or(Val::None)
        }
        (Val::Str(s), Val::Int(i)) => {
            let chars: Vec<char> = s.chars().collect();
            resolve_index(*i, chars.len())
                .map(|ui| Val::Str(Rc::from(chars[ui].to_string())))
                .unwrap_or(Val::None)
        }
        (Val::Dict(d), key) => d.borrow().get(key).cloned().unwrap_or(Val::None),
        (Val::Rec(r), Val::Str(key)) => rt
            .lookup_key_cached(key)
            .and_then(|kid| {
                r.borrow()
                    .iter()
                    .find(|(k, _)| *k == kid)
                    .map(|(_, v)| v.clone())
            })
            .unwrap_or(Val::None),
        _ => Val::None,
    }
}

#[inline]
fn rt_get_k_i(rt: &mut Rt, obj: &Val, kid: u16, idx: &Val) -> Res {
    match obj {
        Val::Rec(r) => {
            let fields = r.borrow();
            if let Some((_, inner)) = fields.iter().find(|(k, _)| *k == kid) {
                Ok(rt_get_i(rt, inner, idx))
            } else {
                Ok(Val::None)
            }
        }
        _ => Err(Sig::Err("<GET_K> requires record operand".to_string())),
    }
}

#[inline(always)]
fn rt_idiv_i64(a: i64, b: i64) -> Result<i64, Sig> {
    if b == 0 {
        Err(Sig::Throw(Val::Str(Rc::from("integer division by zero"))))
    } else {
        Ok(a / b)
    }
}

#[inline(always)]
fn rt_mod_i64(a: i64, b: i64) -> Result<i64, Sig> {
    if b == 0 {
        Err(Sig::Throw(Val::Str(Rc::from("modulo by zero"))))
    } else {
        Ok(a % b)
    }
}

#[inline(always)]
fn rt_div_f64(a: f64, b: f64) -> Result<f64, Sig> {
    if b == 0.0 {
        Err(Sig::Throw(Val::Str(Rc::from("division by zero"))))
    } else {
        Ok(a / b)
    }
}

#[inline(always)]
fn rt_clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(always)]
fn rt_clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[inline(always)]
fn rt_opt_i64_to_val(v: Option<i64>) -> Val {
    match v {
        Some(i) => Val::Int(i),
        None => Val::None,
    }
}

#[inline(always)]
fn rt_opt_i64_unwrap(v: Option<i64>) -> Result<i64, Sig> {
    v.ok_or_else(|| Sig::Err("expected integer operand".to_string()))
}

#[inline]
fn rt_sub_assign_k(obj: &Val, kid: u16, rhs: &Val) -> Result<(), Sig> {
    match obj {
        Val::Rec(r) => {
            let mut fields = r.borrow_mut();
            if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| *k == kid) {
                match (&*slot, rhs) {
                    (Val::Int(x), Val::Int(y)) => {
                        *slot = Val::Int(x.wrapping_sub(*y));
                        Ok(())
                    }
                    (Val::Float(x), Val::Float(y)) => {
                        *slot = Val::Float(x - y);
                        Ok(())
                    }
                    (Val::Int(x), Val::Float(y)) => {
                        *slot = Val::Float(*x as f64 - y);
                        Ok(())
                    }
                    (Val::Float(x), Val::Int(y)) => {
                        *slot = Val::Float(x - *y as f64);
                        Ok(())
                    }
                    _ => Err(Sig::Err("arithmetic operators require numeric operands".to_string())),
                }
            } else {
                Err(Sig::Err("arithmetic operators require numeric operands".to_string()))
            }
        }
        _ => Err(Sig::Err("<SET_K> target must be a record".to_string())),
    }
}

#[inline]
fn rt_get_k_i64(obj: &Val, kid: u16) -> Result<i64, Sig> {
    match obj {
        Val::Rec(r) => {
            let fields = r.borrow();
            match fields.iter().find(|(k, _)| *k == kid).map(|(_, v)| v) {
                Some(Val::Int(i)) => Ok(*i),
                _ => Err(Sig::Err("expected integer operand".to_string())),
            }
        }
        _ => {
            let v = rt_get_k(obj, kid)?;
            as_i64(&v)
        }
    }
}

#[inline]
fn rt_get_i_i64(col: &Val, i: i64) -> Result<i64, Sig> {
    match col {
        Val::Bytes(b) => {
            let items = b.borrow();
            resolve_index(i, items.len())
                .map(|ui| items[ui] as i64)
                .ok_or_else(|| Sig::Err("expected integer operand".to_string()))
        }
        Val::List(l) => {
            let items = l.borrow();
            match resolve_index(i, items.len()).and_then(|ui| items.get(ui)) {
                Some(Val::Int(v)) => Ok(*v),
                _ => Err(Sig::Err("expected integer operand".to_string())),
            }
        }
        Val::Dict(d) => match d.borrow().get(&Val::Int(i)) {
            Some(Val::Int(v)) => Ok(*v),
            _ => Err(Sig::Err("expected integer operand".to_string())),
        },
        _ => Err(Sig::Err("expected integer operand".to_string())),
    }
}

#[inline]
fn rt_get_k_i_i64(obj: &Val, kid: u16, i: i64) -> Result<i64, Sig> {
    match obj {
        Val::Rec(r) => {
            let fields = r.borrow();
            if let Some((_, inner)) = fields.iter().find(|(k, _)| *k == kid) {
                rt_get_i_i64(inner, i)
            } else {
                Err(Sig::Err("expected integer operand".to_string()))
            }
        }
        _ => Err(Sig::Err("<GET_K> requires record operand".to_string())),
    }
}

#[inline]
fn rt_set_i_i64(col: &Val, i: i64, v: i64) -> Result<(), Sig> {
    match col {
        Val::Bytes(b) => {
            if (v as u64) > 255 {
                return Err(Sig::Err(format!("byte value {v} out of range 0..=255")));
            }
            let mut items = b.borrow_mut();
            let Some(ui) = resolve_index(i, items.len()) else {
                return Err(Sig::Err(format!("bytes index {i} out of bounds")));
            };
            items[ui] = v as u8;
            Ok(())
        }
        Val::List(l) => {
            let mut items = l.borrow_mut();
            let Some(ui) = resolve_index(i, items.len()) else {
                return Err(Sig::Err(format!("list index {i} out of bounds")));
            };
            items[ui] = Val::Int(v);
            Ok(())
        }
        Val::Dict(d) => {
            d.borrow_mut().set(Val::Int(i), Val::Int(v));
            Ok(())
        }
        _ => Err(Sig::Err(
            "<SET_I> target must be list[int], bytes[int], dict[key], or rec[str]".to_string(),
        )),
    }
}

#[inline]
fn rt_set_i_stmt(rt: &mut Rt, col: &Val, idx: Val, val: Val) -> Result<(), Sig> {
    match (col, idx) {
        (Val::List(l), Val::Int(i)) => {
            let mut items = l.borrow_mut();
            let Some(ui) = resolve_index(i, items.len()) else {
                return Err(Sig::Err(format!("list index {i} out of bounds")));
            };
            items[ui] = val;
            Ok(())
        }
        (Val::Bytes(b), Val::Int(i)) => {
            let byte = as_byte(&val)?;
            let mut items = b.borrow_mut();
            let Some(ui) = resolve_index(i, items.len()) else {
                return Err(Sig::Err(format!("bytes index {i} out of bounds")));
            };
            items[ui] = byte;
            Ok(())
        }
        (Val::Dict(d), key) => {
            if matches!(&key, Val::Str(_) | Val::Int(_)) {
                d.borrow_mut().set(key, val);
            } else {
                let existing = d.borrow().find_non_primitive_index(&key);
                d.borrow_mut().set_non_primitive_at(existing, key, val);
            }
            Ok(())
        }
        (Val::Rec(r), Val::Str(key)) => {
            let kid = rt.intern_key(&key);
            let mut fields = r.borrow_mut();
            if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| *k == kid) {
                *slot = val;
            } else {
                fields.push((kid, val));
            }
            Ok(())
        }
        _ => Err(Sig::Err(
            "<SET_I> target must be list[int], bytes[int], dict[key], or rec[str]".to_string(),
        )),
    }
}

enum HoistRoGuard<'a> {
    Bytes(std::cell::Ref<'a, Vec<u8>>),
    Ints(std::cell::Ref<'a, Vec<Val>>),
}

impl<'a> HoistRoGuard<'a> {
    #[inline(always)]
    fn get_opt_i64(&self, i: i64) -> Option<i64> {
        match self {
            HoistRoGuard::Bytes(b) => {
                let idx = if i >= 0 {
                    i as usize
                } else {
                    let n = b.len() as i64 + i;
                    if n < 0 {
                        return None;
                    }
                    n as usize
                };
                b.get(idx).map(|&x| x as i64)
            }
            HoistRoGuard::Ints(l) => {
                let idx = if i >= 0 {
                    i as usize
                } else {
                    let n = l.len() as i64 + i;
                    if n < 0 {
                        return None;
                    }
                    n as usize
                };
                match l.get(idx) {
                    Some(Val::Int(v)) => Some(*v),
                    _ => None,
                }
            }
        }
    }

    #[inline(always)]
    fn get_i64(&self, i: i64) -> Result<i64, Sig> {
        self.get_opt_i64(i)
            .ok_or_else(|| Sig::Err("expected integer operand".to_string()))
    }

    #[inline(always)]
    fn get_val(&self, i: i64) -> Val {
        match self.get_opt_i64(i) {
            Some(v) => Val::Int(v),
            None => Val::None,
        }
    }

    #[inline(always)]
    fn len_i64(&self) -> i64 {
        match self {
            HoistRoGuard::Bytes(b) => b.len() as i64,
            HoistRoGuard::Ints(l) => l.len() as i64,
        }
    }
}

enum HoistRwGuard<'a> {
    Bytes(std::cell::RefMut<'a, Vec<u8>>),
    Ints(std::cell::RefMut<'a, Vec<Val>>),
}

impl<'a> HoistRwGuard<'a> {
    #[inline(always)]
    fn get_opt_i64(&self, i: i64) -> Option<i64> {
        match self {
            HoistRwGuard::Bytes(b) => {
                let idx = if i >= 0 {
                    i as usize
                } else {
                    let n = b.len() as i64 + i;
                    if n < 0 {
                        return None;
                    }
                    n as usize
                };
                b.get(idx).map(|&x| x as i64)
            }
            HoistRwGuard::Ints(l) => {
                let idx = if i >= 0 {
                    i as usize
                } else {
                    let n = l.len() as i64 + i;
                    if n < 0 {
                        return None;
                    }
                    n as usize
                };
                match l.get(idx) {
                    Some(Val::Int(v)) => Some(*v),
                    _ => None,
                }
            }
        }
    }

    #[inline(always)]
    fn get_i64(&self, i: i64) -> Result<i64, Sig> {
        self.get_opt_i64(i)
            .ok_or_else(|| Sig::Err("expected integer operand".to_string()))
    }

    #[inline(always)]
    fn get_val(&self, i: i64) -> Val {
        match self.get_opt_i64(i) {
            Some(v) => Val::Int(v),
            None => Val::None,
        }
    }

    #[inline(always)]
    fn set_i64(&mut self, i: i64, v: i64) -> Result<(), Sig> {
        match self {
            HoistRwGuard::Bytes(b) => {
                if (v as u64) > 255 {
                    return Err(Sig::Err(format!("byte value {v} out of range 0..=255")));
                }
                let idx = if i >= 0 {
                    i as usize
                } else {
                    let n = b.len() as i64 + i;
                    if n < 0 {
                        return Err(Sig::Err(format!("bytes index {i} out of bounds")));
                    }
                    n as usize
                };
                if let Some(slot) = b.get_mut(idx) {
                    *slot = v as u8;
                    Ok(())
                } else {
                    Err(Sig::Err(format!("bytes index {i} out of bounds")))
                }
            }
            HoistRwGuard::Ints(l) => {
                let idx = if i >= 0 {
                    i as usize
                } else {
                    let n = l.len() as i64 + i;
                    if n < 0 {
                        return Err(Sig::Err(format!("list index {i} out of bounds")));
                    }
                    n as usize
                };
                if let Some(slot) = l.get_mut(idx) {
                    *slot = Val::Int(v);
                    Ok(())
                } else {
                    Err(Sig::Err(format!("list index {i} out of bounds")))
                }
            }
        }
    }

    #[inline(always)]
    fn len_i64(&self) -> i64 {
        match self {
            HoistRwGuard::Bytes(b) => b.len() as i64,
            HoistRwGuard::Ints(l) => l.len() as i64,
        }
    }
}

#[inline]
fn rt_hoist_ro(v: &Val, max_list_scan: usize) -> Option<HoistRoGuard<'_>> {
    match v {
        Val::Bytes(b) => b.try_borrow().ok().map(HoistRoGuard::Bytes),
        Val::List(l) => {
            let r = l.try_borrow().ok()?;
            if r.len() <= max_list_scan && r.iter().all(|x| matches!(x, Val::Int(_))) {
                Some(HoistRoGuard::Ints(r))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn rt_hoist_rw(v: &Val, max_list_scan: usize) -> Option<HoistRwGuard<'_>> {
    match v {
        Val::Bytes(b) => b.try_borrow_mut().ok().map(HoistRwGuard::Bytes),
        Val::List(l) => {
            let r = l.try_borrow_mut().ok()?;
            if r.len() <= max_list_scan && r.iter().all(|x| matches!(x, Val::Int(_))) {
                Some(HoistRwGuard::Ints(r))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn rt_len_i64(col: &Val) -> Result<i64, Sig> {
    match col {
        Val::List(l) => Ok(l.borrow().len() as i64),
        Val::Bytes(b) => Ok(b.borrow().len() as i64),
        Val::Str(s) => Ok(s.chars().count() as i64),
        Val::Rec(r) => Ok(r.borrow().len() as i64),
        Val::Dict(d) => Ok(d.borrow().len() as i64),
        Val::Set(s) => Ok(s.borrow().len() as i64),
        Val::Range(a, b) => Ok((*b - *a).max(0)),
        _ => Err(Sig::Err("<LEN> requires collection or string".to_string())),
    }
}

#[inline]
fn rt_set_i(rt: &mut Rt, col: &Val, idx: Val, val: Val) -> Res {
    match (col, idx) {
        (Val::List(l), Val::Int(i)) => {
            let mut items = l.borrow_mut();
            let Some(ui) = resolve_index(i, items.len()) else {
                return Err(Sig::Err(format!("list index {i} out of bounds")));
            };
            items[ui] = val.clone();
            Ok(val)
        }
        (Val::Bytes(b), Val::Int(i)) => {
            let byte = as_byte(&val)?;
            let mut items = b.borrow_mut();
            let Some(ui) = resolve_index(i, items.len()) else {
                return Err(Sig::Err(format!("bytes index {i} out of bounds")));
            };
            items[ui] = byte;
            Ok(Val::Int(byte as i64))
        }
        (Val::Dict(d), key) => {
            if matches!(&key, Val::Str(_) | Val::Int(_)) {
                d.borrow_mut().set(key, val.clone());
            } else {
                let existing = d.borrow().find_non_primitive_index(&key);
                d.borrow_mut().set_non_primitive_at(existing, key, val.clone());
            }
            Ok(val)
        }
        (Val::Rec(r), Val::Str(key)) => {
            let kid = rt.intern_key(&key);
            let mut fields = r.borrow_mut();
            if let Some((_, slot)) = fields.iter_mut().find(|(k, _)| *k == kid) {
                *slot = val.clone();
            } else {
                fields.push((kid, val.clone()));
            }
            Ok(val)
        }
        _ => Err(Sig::Err(
            "<SET_I> target must be list[int], bytes[int], dict[key], or rec[str]".to_string(),
        )),
    }
}

#[inline]
fn rt_len(col: &Val) -> Res {
    let n = match col {
        Val::List(l) => l.borrow().len() as i64,
        Val::Bytes(b) => b.borrow().len() as i64,
        Val::Str(s) => s.chars().count() as i64,
        Val::Rec(r) => r.borrow().len() as i64,
        Val::Dict(d) => d.borrow().len() as i64,
        Val::Set(s) => s.borrow().len() as i64,
        Val::Chan(c) => c.len() as i64,
        Val::Range(a, b) => (b - a).max(0),
        _ => return Err(Sig::Err("<LEN> requires collection or string".to_string())),
    };
    Ok(Val::Int(n))
}

#[inline]
fn rt_has_bool(rt: &mut Rt, item: &Val, col: &Val) -> bool {
    match col {
        Val::List(l) => l.borrow().iter().any(|x| x.structural_eq(item)),
        Val::Bytes(b) => match item {
            Val::Int(v) if (0..=255).contains(v) => b.borrow().contains(&(*v as u8)),
            Val::Bytes(sub) => {
                let hay = b.borrow();
                let needle = sub.borrow();
                needle.is_empty() || hay.windows(needle.len()).any(|w| w == needle.as_slice())
            }
            _ => false,
        },
        Val::Dict(d) => d.borrow().contains_key(item),
        Val::Set(s) => s.borrow().contains(item),
        Val::Rec(r) => match item {
            Val::Str(key) => rt
                .lookup_key_cached(key)
                .is_some_and(|kid| r.borrow().iter().any(|(k, _)| *k == kid)),
            _ => false,
        },
        Val::Str(s) => match item {
            Val::Str(sub) => s.contains(sub.as_ref()),
            _ => false,
        },
        Val::Range(a, b) => match item {
            Val::Int(i) => i >= a && i < b,
            _ => false,
        },
        _ => false,
    }
}

#[inline]
fn rt_has(rt: &mut Rt, item: &Val, col: &Val) -> Val {
    Val::Bool(rt_has_bool(rt, item, col))
}

#[inline]
fn rt_push(list: &Val, val: Val) -> Res {
    match list {
        Val::List(l) => {
            l.borrow_mut().push(val);
            Ok(Val::None)
        }
        Val::Bytes(b) => {
            let byte = as_byte(&val)?;
            b.borrow_mut().push(byte);
            Ok(Val::None)
        }
        _ => Err(Sig::Err("<PUSH> requires list or bytes operand".to_string())),
    }
}

#[inline]
fn rt_push_k(obj: &Val, kid: u16, val: Val) -> Res {
    match obj {
        Val::Rec(r) => {
            let fields = r.borrow();
            match fields.iter().find(|(k, _)| *k == kid) {
                Some((_, Val::List(l))) => {
                    l.borrow_mut().push(val);
                    Ok(Val::None)
                }
                Some((_, Val::Bytes(b))) => {
                    let byte = as_byte(&val)?;
                    b.borrow_mut().push(byte);
                    Ok(Val::None)
                }
                _ => Err(Sig::Err("<PUSH> requires list or bytes operand".to_string())),
            }
        }
        _ => Err(Sig::Err("<GET_K> requires record operand".to_string())),
    }
}

#[inline]
fn rt_slice(col: &Val, start_v: &Val, end_v: &Val) -> Res {
    let start = as_i64(start_v)?;
    let end = as_i64(end_v)?;
    match col {
        Val::List(l) => {
            let items = l.borrow();
            let len = items.len() as i64;
            let s = clamp_slice_idx(start, len);
            let e = clamp_slice_idx(end, len).max(s);
            Ok(Val::List(Rc::new(RefCell::new(items[s..e].to_vec()))))
        }
        Val::Bytes(b) => {
            let items = b.borrow();
            let len = items.len() as i64;
            let s = clamp_slice_idx(start, len);
            let e = clamp_slice_idx(end, len).max(s);
            Ok(Val::Bytes(Rc::new(RefCell::new(items[s..e].to_vec()))))
        }
        Val::Str(st) => {
            let chars: Vec<char> = st.chars().collect();
            let len = chars.len() as i64;
            let s = clamp_slice_idx(start, len);
            let e = clamp_slice_idx(end, len).max(s);
            let sliced: String = chars[s..e].iter().collect();
            Ok(Val::Str(Rc::from(sliced)))
        }
        _ => Err(Sig::Err("<SLICE> requires list, bytes, or string".to_string())),
    }
}

#[inline]
fn rt_str_cat(rt: &Rt, parts: &[Val]) -> Val {
    let mut out = String::new();
    for v in parts {
        match v {
            Val::Str(s) => out.push_str(s),
            _ => out.push_str(&v.format_rt(rt)),
        }
    }
    Val::Str(Rc::from(out))
}

#[inline]
fn rt_say(rt: &Rt, v: Val) -> Val {
    println!("{}", v.format_rt(rt));
    Val::None
}

#[inline]
fn rt_out(rt: &Rt, v: Val) -> Val {
    println!("{}", v.format_rt(rt));
    v
}

#[inline]
fn rt_make_dict(pairs: &[(Val, Val)]) -> Val {
    let mut d = OrderedDict::with_capacity(pairs.len());
    for (k, v) in pairs {
        d.set(k.clone(), v.clone());
    }
    Val::Dict(Rc::new(RefCell::new(d)))
}

enum IterIter {
    Range(i64, i64),
    List { list: Rc<RefCell<Vec<Val>>>, idx: usize },
    Bytes { bytes: Rc<RefCell<Vec<u8>>>, idx: usize },
    Vec(std::vec::IntoIter<Val>),
}

impl Iterator for IterIter {
    type Item = Val;
    #[inline]
    fn next(&mut self) -> Option<Val> {
        match self {
            IterIter::Range(cur, end) => {
                if *cur < *end {
                    let v = *cur;
                    *cur += 1;
                    Some(Val::Int(v))
                } else {
                    None
                }
            }
            IterIter::List { list, idx } => {
                let b = list.borrow();
                if *idx < b.len() {
                    let v = b[*idx].clone();
                    *idx += 1;
                    Some(v)
                } else {
                    None
                }
            }
            IterIter::Bytes { bytes, idx } => {
                let b = bytes.borrow();
                if *idx < b.len() {
                    let v = Val::Int(b[*idx] as i64);
                    *idx += 1;
                    Some(v)
                } else {
                    None
                }
            }
            IterIter::Vec(it) => it.next(),
        }
    }
}

#[inline]
fn rt_iter(rt: &Rt, val: &Val) -> Result<IterIter, Sig> {
    match val {
        Val::Range(a, b) => Ok(IterIter::Range(*a, *b)),
        Val::List(l) => Ok(IterIter::List {
            list: Rc::clone(l),
            idx: 0,
        }),
        Val::Bytes(b) => Ok(IterIter::Bytes {
            bytes: Rc::clone(b),
            idx: 0,
        }),
        Val::Set(s) => Ok(IterIter::Vec(
            s.borrow().iter().cloned().collect::<Vec<_>>().into_iter(),
        )),
        Val::Str(s) => Ok(IterIter::Vec(
            s.chars()
                .map(|c| Val::Str(Rc::from(c.to_string())))
                .collect::<Vec<_>>()
                .into_iter(),
        )),
        Val::Dict(d) => Ok(IterIter::Vec(
            d.borrow()
                .iter()
                .map(|(k, _)| k.clone())
                .collect::<Vec<_>>()
                .into_iter(),
        )),
        Val::Rec(r) => Ok(IterIter::Vec(
            r.borrow()
                .iter()
                .filter_map(|(k, _)| {
                    rt.keys
                        .get(*k as usize)
                        .map(|s| Val::Str(Rc::from(s.as_str())))
                })
                .collect::<Vec<_>>()
                .into_iter(),
        )),
        _ => Err(Sig::Err("value is not iterable in <FOR>".to_string())),
    }
}

fn rt_match_type(rt: &Rt, val: &Val, tid: u16) -> bool {
    match tid {
        TYPE_ANY => true,
        TYPE_INT => matches!(val, Val::Int(_)),
        TYPE_FLT => matches!(val, Val::Float(_) | Val::Int(_)),
        TYPE_STR => matches!(val, Val::Str(_)),
        TYPE_BOOL => matches!(val, Val::Bool(_)),
        TYPE_NONE => matches!(val, Val::None),
        TYPE_LIST => matches!(val, Val::List(_) | Val::Range(_, _)),
        TYPE_REC => matches!(val, Val::Rec(_)),
        TYPE_DICT => matches!(val, Val::Dict(_)),
        TYPE_FN => matches!(val, Val::FnRef(_) | Val::Closure(_)),
        TYPE_BYTES => matches!(val, Val::Bytes(_)),
        TYPE_SET => matches!(val, Val::Set(_)),
        TYPE_CHAN => matches!(val, Val::Chan(_)),
        TYPE_ATOM => matches!(val, Val::Atom(_)),
        TYPE_REGEX => matches!(val, Val::Regex(_)),
        TYPE_DB => matches!(val, Val::Db(_)),
        u if u >= FIRST_USER_TYPE_ID => {
            let Some(schema) = rt.types.get((u - FIRST_USER_TYPE_ID) as usize) else {
                return false;
            };
            let Val::Rec(rec) = val else {
                return false;
            };
            let fields = rec.borrow();
            schema.fields.iter().all(|&(k, ft)| {
                fields
                    .iter()
                    .find(|(fk, _)| *fk == k)
                    .is_some_and(|(_, fv)| rt_match_type(rt, fv, ft))
            })
        }
        _ => false,
    }
}

fn collect_iterable(v: Val) -> Result<Vec<Val>, Sig> {
    match v {
        Val::List(l) => match Rc::try_unwrap(l) {
            Ok(cell) => Ok(cell.into_inner()),
            Err(l) => Ok(l.borrow().clone()),
        },
        Val::Bytes(b) => Ok(b.borrow().iter().map(|&x| Val::Int(x as i64)).collect()),
        Val::Set(s) => Ok(s.borrow().iter().cloned().collect()),
        Val::Range(a, b) => Ok((a..b).map(Val::Int).collect()),
        Val::Str(s) => Ok(s
            .chars()
            .map(|c| Val::Str(Rc::from(c.to_string())))
            .collect()),
        _ => Err(Sig::Err("expected list, set, bytes, or range".to_string())),
    }
}

fn sum_slice(items: &[Val]) -> Res {
    let mut is_float = false;
    let mut int_acc: i64 = 0;
    let mut flt_acc: f64 = 0.0;
    for item in items {
        match item {
            Val::Int(i) => {
                if is_float {
                    flt_acc += *i as f64;
                } else {
                    int_acc += *i;
                }
            }
            Val::Float(f) => {
                if !is_float {
                    flt_acc = int_acc as f64;
                    is_float = true;
                }
                flt_acc += *f;
            }
            _ => return Err(Sig::Err("sum requires numeric elements".to_string())),
        }
    }
    Ok(if is_float {
        Val::Float(flt_acc)
    } else {
        Val::Int(int_acc)
    })
}

// =============================================================================
// Standard Library Intrinsics (#0..=#99)
// =============================================================================

fn rt_intrinsic(rt: &mut Rt, id: u16, args: &[Val]) -> Res {
    match id {
        0 => Ok(match args.first() {
            Some(Val::Int(i)) => Val::Int(*i),
            Some(Val::Float(f)) => Val::Int(*f as i64),
            Some(Val::Bool(b)) => Val::Int(if *b { 1 } else { 0 }),
            Some(Val::Str(s)) => s.trim().parse::<i64>().map(Val::Int).unwrap_or(Val::None),
            _ => Val::None,
        }),
        1 => Ok(match args.first() {
            Some(Val::Float(f)) => Val::Float(*f),
            Some(Val::Int(i)) => Val::Float(*i as f64),
            Some(Val::Str(s)) => s.trim().parse::<f64>().map(Val::Float).unwrap_or(Val::None),
            _ => Val::None,
        }),
        2 => match args.first() {
            Some(Val::Str(s)) => Ok(Val::Str(Rc::clone(s))),
            Some(v) => Ok(Val::Str(Rc::from(v.format_rt(rt)))),
            None => Ok(Val::Str(Rc::from("none"))),
        },
        3 => Ok(Val::Bool(args.first().is_some_and(Val::is_truthy))),
        4 => Ok(Val::TypeRef(
            args.first().map(Val::type_id).unwrap_or(TYPE_NONE),
        )),
        5 => match args.first() {
            Some(Val::Int(i)) => Ok(Val::Int(i.abs())),
            Some(Val::Float(f)) => Ok(Val::Float(f.abs())),
            _ => Err(Sig::Err("abs expects a number".to_string())),
        },
        6 => {
            if args.len() == 1
                && let Val::List(l) = &args[0]
            {
                let items = l.borrow();
                if items.is_empty() {
                    return Ok(Val::None);
                }
                if let Val::Int(mut best_i) = items[0] {
                    let mut all_int = true;
                    for x in &items[1..] {
                        if let Val::Int(v) = *x {
                            if v < best_i {
                                best_i = v;
                            }
                        } else {
                            all_int = false;
                            break;
                        }
                    }
                    if all_int {
                        return Ok(Val::Int(best_i));
                    }
                }
                let mut best = &items[0];
                for x in &items[1..] {
                    if compare_vals(x, best)?.is_lt() {
                        best = x;
                    }
                }
                return Ok(best.clone());
            }
            let mut best = args.first().cloned().unwrap_or(Val::None);
            for x in args.iter().skip(1) {
                if compare_vals(x, &best)?.is_lt() {
                    best = x.clone();
                }
            }
            Ok(best)
        }
        7 => {
            if args.len() == 1
                && let Val::List(l) = &args[0]
            {
                let items = l.borrow();
                if items.is_empty() {
                    return Ok(Val::None);
                }
                if let Val::Int(mut best_i) = items[0] {
                    let mut all_int = true;
                    for x in &items[1..] {
                        if let Val::Int(v) = *x {
                            if v > best_i {
                                best_i = v;
                            }
                        } else {
                            all_int = false;
                            break;
                        }
                    }
                    if all_int {
                        return Ok(Val::Int(best_i));
                    }
                }
                let mut best = &items[0];
                for x in &items[1..] {
                    if compare_vals(x, best)?.is_gt() {
                        best = x;
                    }
                }
                return Ok(best.clone());
            }
            let mut best = args.first().cloned().unwrap_or(Val::None);
            for x in args.iter().skip(1) {
                if compare_vals(x, &best)?.is_gt() {
                    best = x.clone();
                }
            }
            Ok(best)
        }
        8 => Ok(Val::Int(as_f64(args.first().unwrap_or(&Val::Int(0)))?.round() as i64)),
        9 => Ok(Val::Int(as_f64(args.first().unwrap_or(&Val::Int(0)))?.floor() as i64)),
        10 => Ok(Val::Int(as_f64(args.first().unwrap_or(&Val::Int(0)))?.ceil() as i64)),
        11 => Ok(Val::Float(as_f64(args.first().unwrap_or(&Val::Int(0)))?.sqrt())),
        12 => {
            let x = args.first().unwrap_or(&Val::Int(0));
            let lo = args.get(1).unwrap_or(&Val::Int(0));
            let hi = args.get(2).unwrap_or(&Val::Int(0));
            if compare_vals(x, lo)?.is_lt() {
                Ok(lo.clone())
            } else if compare_vals(x, hi)?.is_gt() {
                Ok(hi.clone())
            } else {
                Ok(x.clone())
            }
        }
        13 => Ok(Val::Float(as_f64(args.first().unwrap_or(&Val::Int(0)))?.sin())),
        14 => Ok(Val::Float(as_f64(args.first().unwrap_or(&Val::Int(0)))?.cos())),
        15 => {
            let y = as_f64(args.first().unwrap_or(&Val::Int(0)))?;
            let x = as_f64(args.get(1).unwrap_or(&Val::Int(0)))?;
            Ok(Val::Float(y.atan2(x)))
        }
        // #16 keep
        16 => {
            let pred = args.get(1).cloned().unwrap_or(Val::None);
            let items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            let mut out = Vec::with_capacity(items.len() / 2);
            if let Val::Closure(cl) = &pred {
                let f = &*cl.call;
                for item in items {
                    if f(rt, std::slice::from_ref(&item))?.is_truthy() {
                        out.push(item);
                    }
                }
            } else {
                for item in items {
                    if rt.call_val(&pred, std::slice::from_ref(&item))?.is_truthy() {
                        out.push(item);
                    }
                }
            }
            Ok(Val::List(Rc::new(RefCell::new(out))))
        }
        // #17 map
        17 => {
            let func = args.get(1).cloned().unwrap_or(Val::None);
            let items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            let mut out = Vec::with_capacity(items.len());
            if let Val::Closure(cl) = &func {
                let f = &*cl.call;
                for item in items {
                    out.push(f(rt, std::slice::from_ref(&item))?);
                }
            } else {
                for item in items {
                    out.push(rt.call_val(&func, &[item])?);
                }
            }
            Ok(Val::List(Rc::new(RefCell::new(out))))
        }
        // #18 find
        18 => {
            let pred = args.get(1).cloned().unwrap_or(Val::None);
            let items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            for item in items {
                if rt.call_val(&pred, std::slice::from_ref(&item))?.is_truthy() {
                    return Ok(item);
                }
            }
            Ok(Val::None)
        }
        // #19 fold
        19 => {
            let func = args.get(2).cloned().unwrap_or(Val::None);
            let mut acc = args.get(1).cloned().unwrap_or(Val::None);
            let items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            for item in items {
                acc = rt.call_val(&func, &[acc, item])?;
            }
            Ok(acc)
        }
        // #20 any
        20 => {
            let pred = args.get(1).cloned();
            let items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            for item in items {
                let ok = match &pred {
                    Some(f) => rt.call_val(f, &[item])?.is_truthy(),
                    None => item.is_truthy(),
                };
                if ok {
                    return Ok(Val::Bool(true));
                }
            }
            Ok(Val::Bool(false))
        }
        // #21 all
        21 => {
            let pred = args.get(1).cloned();
            let items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            for item in items {
                let ok = match &pred {
                    Some(f) => rt.call_val(f, &[item])?.is_truthy(),
                    None => item.is_truthy(),
                };
                if !ok {
                    return Ok(Val::Bool(false));
                }
            }
            Ok(Val::Bool(true))
        }
        // #22 sort (hoisted closure + unboxed i64 fast path)
        22 => {
            let key_fn = args.get(1);
            if let Some(Val::List(l)) = args.first()
                && let Some(kf) = key_fn
            {
                let len = l.borrow().len();
                let mut int_keys: Vec<(i64, usize)> = Vec::with_capacity(len);
                let mut val_keys: Vec<(Val, usize)> = Vec::new();
                let mut all_int = true;

                let mut push_key = |k: Val, i: usize| {
                    if all_int {
                        if let Val::Int(n) = k {
                            int_keys.push((n, i));
                        } else {
                            all_int = false;
                            val_keys.reserve(len);
                            for (kn, ki) in int_keys.drain(..) {
                                val_keys.push((Val::Int(kn), ki));
                            }
                            val_keys.push((k, i));
                        }
                    } else {
                        val_keys.push((k, i));
                    }
                };

                if let Val::Closure(cl) = kf {
                    let f = &*cl.call;
                    for i in 0..len {
                        let item = l.borrow()[i].clone();
                        let k = f(rt, std::slice::from_ref(&item))?;
                        push_key(k, i);
                    }
                } else {
                    for i in 0..len {
                        let item = l.borrow()[i].clone();
                        let k = rt.call_val(kf, std::slice::from_ref(&item))?;
                        push_key(k, i);
                    }
                }

                let items = l.borrow();
                let out: Vec<Val> = if all_int {
                    int_keys.sort_by_key(|&(k, _)| k);
                    int_keys.into_iter().map(|(_, i)| items[i].clone()).collect()
                } else {
                    val_keys.sort_by(|(a, _), (b, _)| {
                        compare_vals(a, b).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    val_keys.into_iter().map(|(_, i)| items[i].clone()).collect()
                };
                return Ok(Val::List(Rc::new(RefCell::new(out))));
            }
            let key_fn = key_fn.cloned();
            let mut items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            if let Some(kf) = key_fn {
                let mut keyed: Vec<(Val, Val)> = Vec::with_capacity(items.len());
                for item in items {
                    let k = rt.call_val(&kf, std::slice::from_ref(&item))?;
                    keyed.push((k, item));
                }
                keyed.sort_by(|(a, _), (b, _)| {
                    compare_vals(a, b).unwrap_or(std::cmp::Ordering::Equal)
                });
                items = keyed.into_iter().map(|(_, v)| v).collect();
            } else {
                items.sort_by(|a, b| compare_vals(a, b).unwrap_or(std::cmp::Ordering::Equal));
            }
            Ok(Val::List(Rc::new(RefCell::new(items))))
        }
        // #23 group
        23 => {
            let key_fn = args.get(1).cloned().unwrap_or(Val::None);
            let items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            let mut groups = OrderedDict::new();
            for item in items {
                let k = rt.call_val(&key_fn, std::slice::from_ref(&item))?;
                if let Some(Val::List(bucket)) = groups.get(&k) {
                    bucket.borrow_mut().push(item);
                } else {
                    groups.set(k, Val::List(Rc::new(RefCell::new(vec![item]))));
                }
            }
            Ok(Val::Dict(Rc::new(RefCell::new(groups))))
        }
        // #24 sum
        24 => match args.first() {
            Some(Val::List(l)) => sum_slice(&l.borrow()),
            Some(Val::Set(s)) => sum_slice(&s.borrow().items),
            Some(Val::Range(a, b)) => {
                let n = (*b - *a).max(0);
                Ok(Val::Int(n * (*a + *b - 1) / 2))
            }
            _ => Err(Sig::Err("expected list, set, or range".to_string())),
        },
        // #25 uniq
        25 => {
            let items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            let mut seen: HashSet<DictKey> = HashSet::with_capacity(items.len());
            let mut out = Vec::new();
            for item in items {
                if let Some(dk) = DictKey::from_val(&item) {
                    if seen.insert(dk) {
                        out.push(item);
                    }
                } else if !out.iter().any(|x| x.structural_eq(&item)) {
                    out.push(item);
                }
            }
            Ok(Val::List(Rc::new(RefCell::new(out))))
        }
        // #26 take
        26 => {
            let n = as_i64(args.get(1).unwrap_or(&Val::Int(0)))?.max(0) as usize;
            match args.first() {
                Some(Val::List(l)) => {
                    let items = l.borrow();
                    let k = n.min(items.len());
                    Ok(Val::List(Rc::new(RefCell::new(items[..k].to_vec()))))
                }
                Some(Val::Bytes(b)) => {
                    let items = b.borrow();
                    let k = n.min(items.len());
                    Ok(Val::Bytes(Rc::new(RefCell::new(items[..k].to_vec()))))
                }
                Some(other) => {
                    let items = collect_iterable(other.clone())?;
                    Ok(Val::List(Rc::new(RefCell::new(
                        items.into_iter().take(n).collect(),
                    ))))
                }
                None => Err(Sig::Err("expected list, bytes, or range".to_string())),
            }
        }
        // #27 drop
        27 => {
            let n = as_i64(args.get(1).unwrap_or(&Val::Int(0)))?.max(0) as usize;
            match args.first() {
                Some(Val::List(l)) => {
                    let items = l.borrow();
                    let s = n.min(items.len());
                    Ok(Val::List(Rc::new(RefCell::new(items[s..].to_vec()))))
                }
                Some(Val::Bytes(b)) => {
                    let items = b.borrow();
                    let s = n.min(items.len());
                    Ok(Val::Bytes(Rc::new(RefCell::new(items[s..].to_vec()))))
                }
                Some(other) => {
                    let items = collect_iterable(other.clone())?;
                    Ok(Val::List(Rc::new(RefCell::new(
                        items.into_iter().skip(n).collect(),
                    ))))
                }
                None => Err(Sig::Err("expected list, bytes, or range".to_string())),
            }
        }
        // #28 concat
        28 => {
            if args.len() >= 2 && args.iter().all(|a| matches!(a, Val::Bytes(_))) {
                let mut bout = Vec::new();
                for arg in args {
                    if let Val::Bytes(b) = arg {
                        bout.extend_from_slice(&b.borrow());
                    }
                }
                return Ok(Val::Bytes(Rc::new(RefCell::new(bout))));
            }
            let mut out = Vec::new();
            if args.len() == 1 {
                let outer = collect_iterable(args[0].clone())?;
                if !outer.is_empty() && outer.iter().all(|item| matches!(item, Val::Bytes(_))) {
                    let mut bout = Vec::new();
                    for item in outer {
                        if let Val::Bytes(b) = item {
                            bout.extend_from_slice(&b.borrow());
                        }
                    }
                    return Ok(Val::Bytes(Rc::new(RefCell::new(bout))));
                }
                for item in outer {
                    match item {
                        Val::List(l) => out.extend(l.borrow().iter().cloned()),
                        Val::Bytes(b) => {
                            out.extend(b.borrow().iter().map(|&x| Val::Int(x as i64)))
                        }
                        Val::Range(a, b) => out.extend((a..b).map(Val::Int)),
                        other => out.push(other),
                    }
                }
            } else {
                for arg in args {
                    out.extend(collect_iterable(arg.clone())?);
                }
            }
            Ok(Val::List(Rc::new(RefCell::new(out))))
        }
        // #29 rev
        29 => match args.first().cloned().unwrap_or(Val::None) {
            Val::Str(s) => {
                let r: String = s.chars().rev().collect();
                Ok(Val::Str(Rc::from(r)))
            }
            Val::Bytes(b) => {
                let mut out = b.borrow().clone();
                out.reverse();
                Ok(Val::Bytes(Rc::new(RefCell::new(out))))
            }
            other => {
                let mut items = collect_iterable(other)?;
                items.reverse();
                Ok(Val::List(Rc::new(RefCell::new(items))))
            }
        },
        // #30 keys
        30 => match args.first() {
            Some(Val::Dict(d)) => Ok(Val::List(Rc::new(RefCell::new(
                d.borrow().iter().map(|(k, _)| k.clone()).collect(),
            )))),
            Some(Val::Rec(r)) => Ok(Val::List(Rc::new(RefCell::new(
                r.borrow()
                    .iter()
                    .filter_map(|(k, _)| {
                        rt.keys
                            .get(*k as usize)
                            .map(|s| Val::Str(Rc::from(s.as_str())))
                    })
                    .collect(),
            )))),
            _ => Err(Sig::Err("keys expects a dict or record".to_string())),
        },
        // #31 vals
        31 => match args.first() {
            Some(Val::Dict(d)) => Ok(Val::List(Rc::new(RefCell::new(
                d.borrow().iter().map(|(_, v)| v.clone()).collect(),
            )))),
            Some(Val::Rec(r)) => Ok(Val::List(Rc::new(RefCell::new(
                r.borrow().iter().map(|(_, v)| v.clone()).collect(),
            )))),
            _ => Err(Sig::Err("vals expects a dict or record".to_string())),
        },
        // #32 split
        32 => {
            let s = as_str(args.first())?;
            let sep = as_str(args.get(1))?;
            let parts: Vec<Val> = if sep.is_empty() {
                s.split_whitespace().map(|p| Val::Str(Rc::from(p))).collect()
            } else {
                s.split(sep).map(|p| Val::Str(Rc::from(p))).collect()
            };
            Ok(Val::List(Rc::new(RefCell::new(parts))))
        }
        // #33 join
        33 => {
            let sep = as_str(args.get(1))?.to_string();
            let items = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            let mut out = String::new();
            for (i, v) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(&sep);
                }
                match v {
                    Val::Str(s) => out.push_str(s),
                    _ => out.push_str(&v.format_rt(rt)),
                }
            }
            Ok(Val::Str(Rc::from(out)))
        }
        // #34..#39 strings
        34 => Ok(Val::Str(Rc::from(as_str(args.first())?.trim()))),
        35 => Ok(Val::Str(Rc::from(as_str(args.first())?.to_lowercase()))),
        36 => Ok(Val::Str(Rc::from(as_str(args.first())?.to_uppercase()))),
        37 => Ok(Val::Str(Rc::from(
            as_str(args.first())?.replace(as_str(args.get(1))?, as_str(args.get(2))?),
        ))),
        38 => Ok(Val::Bool(as_str(args.first())?.starts_with(as_str(args.get(1))?))),
        39 => Ok(Val::Bool(as_str(args.first())?.ends_with(as_str(args.get(1))?))),
        // #40 index
        40 => match (args.first(), args.get(1)) {
            (Some(Val::Str(s)), Some(Val::Str(sub))) => {
                if let Some(bi) = s.find(sub.as_ref()) {
                    Ok(Val::Int(s[..bi].chars().count() as i64))
                } else {
                    Ok(Val::None)
                }
            }
            (Some(Val::List(l)), Some(target)) => Ok(l
                .borrow()
                .iter()
                .position(|x| x.structural_eq(target))
                .map(|i| Val::Int(i as i64))
                .unwrap_or(Val::None)),
            (Some(Val::Bytes(b)), Some(Val::Int(v))) if (0..=255).contains(v) => Ok(b
                .borrow()
                .iter()
                .position(|&x| x == *v as u8)
                .map(|i| Val::Int(i as i64))
                .unwrap_or(Val::None)),
            (Some(Val::Bytes(b)), Some(Val::Bytes(sub))) => {
                let hay = b.borrow();
                let needle = sub.borrow();
                if needle.is_empty() {
                    Ok(Val::Int(0))
                } else {
                    Ok(hay
                        .windows(needle.len())
                        .position(|w| w == needle.as_slice())
                        .map(|i| Val::Int(i as i64))
                        .unwrap_or(Val::None))
                }
            }
            _ => Ok(Val::None),
        },
        // #41 repeat
        41 => {
            let s = as_str(args.first())?;
            let n = as_i64(args.get(1).unwrap_or(&Val::Int(0)))?.max(0) as usize;
            Ok(Val::Str(Rc::from(s.repeat(n))))
        }
        // #42 chr
        42 => {
            let code = as_i64(args.first().unwrap_or(&Val::None))?;
            u32::try_from(code)
                .ok()
                .and_then(char::from_u32)
                .map(|c| Val::Str(Rc::from(c.to_string())))
                .ok_or_else(|| Sig::Err(format!("chr: invalid Unicode scalar value {code}")))
        }
        // #43 ord
        43 => {
            let s = as_str(args.first())?;
            Ok(match s.chars().next() {
                Some(c) => Val::Int(c as i64),
                None => Val::None,
            })
        }
        // #44 str.lines
        44 => {
            let s = as_str(args.first())?;
            let items: Vec<Val> = s.lines().map(|l| Val::Str(Rc::from(l))).collect();
            Ok(Val::List(Rc::new(RefCell::new(items))))
        }
        // #45 net.read(sock, max_bytes, timeout_ms?) -> bytes
        45 => {
            let sock = match args.first() {
                Some(Val::TcpStream(s)) => s.clone(),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "net.read expects a TCP socket handle",
                    ))));
                }
            };
            let max_bytes = match args.get(1) {
                Some(v) => as_i64(v)?.max(0) as usize,
                None => 4096,
            };
            let timeout_ms = match args.get(2) {
                Some(Val::None) | None => None,
                Some(v) => Some(as_i64(v)?.max(1) as u64),
            };
            match sock.read(max_bytes, timeout_ms, rt.cancel.as_deref()) {
                Ok(buf) => Ok(Val::Bytes(Rc::new(RefCell::new(buf)))),
                Err(NetErr::Cancelled) => Err(Sig::Cancelled),
                Err(NetErr::Failed(msg)) => Err(Sig::Throw(Val::Str(Rc::from(msg)))),
            }
        }
        // #46 net.write(sock, data) -> bytes written (int)
        46 => {
            let sock = match args.first() {
                Some(Val::TcpStream(s)) => s.clone(),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "net.write expects a TCP socket handle",
                    ))));
                }
            };
            let data: Vec<u8> = match args.get(1) {
                Some(Val::Bytes(b)) => b.borrow().clone(),
                Some(Val::Str(s)) => s.as_bytes().to_vec(),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "net.write expects bytes or str data",
                    ))));
                }
            };
            match sock.write(&data, rt.cancel.as_deref()) {
                Ok(n) => Ok(Val::Int(n as i64)),
                Err(NetErr::Cancelled) => Err(Sig::Cancelled),
                Err(NetErr::Failed(msg)) => Err(Sig::Throw(Val::Str(Rc::from(msg)))),
            }
        }
        // #47 net.close(sock_or_listener) -> none
        47 => match args.first() {
            Some(Val::TcpStream(s)) => {
                s.close();
                Ok(Val::None)
            }
            Some(Val::TcpListener(l)) => {
                l.close();
                Ok(Val::None)
            }
            _ => Err(Sig::Throw(Val::Str(Rc::from(
                "net.close expects a TCP socket or listener handle",
            )))),
        },
        // #48 http.app
        48 => {
            let k = rt.intern_key("routes");
            Ok(Val::Rec(Rc::new(RefCell::new(vec![(
                k,
                Val::List(Rc::new(RefCell::new(Vec::new()))),
            )]))))
        }
        // #49..#52 | #57 http routes
        49..=52 | 57 => {
            let method = match id {
                49 => "GET",
                50 => "POST",
                51 => "PUT",
                52 => "DELETE",
                57 => "PATCH",
                _ => unreachable!(),
            };
            let path = as_str(args.first())?.to_string();
            let (schema_type, handler) = if args.len() >= 3 {
                let st = match &args[1] {
                    Val::TypeRef(tid) => Some(*tid),
                    _ => None,
                };
                (st, args[2].clone())
            } else {
                (None, args.get(1).cloned().unwrap_or(Val::None))
            };
            rt.routes.push(Route {
                method: method.to_string(),
                path,
                schema_type,
                handler,
            });
            Ok(Val::None)
        }
        // #53 http.listen
        53 => {
            let (host, port) = match args {
                [Val::Int(p)] => ("127.0.0.1".to_string(), *p as u16),
                [Val::Str(h), Val::Int(p)] => (h.to_string(), *p as u16),
                [_, Val::Int(p)] => ("127.0.0.1".to_string(), *p as u16),
                [_, Val::Str(h), Val::Int(p)] => (h.to_string(), *p as u16),
                _ => {
                    return Err(Sig::Err(
                        "http.listen expects (port) or (host, port)".to_string(),
                    ));
                }
            };
            rt.serve_http(&host, port)
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))?;
            Ok(Val::None)
        }
        // #54 http.send(status, body [, headers])
        54 => {
            let status = args.first().cloned().unwrap_or(Val::Int(200));
            let body = args.get(1).cloned().unwrap_or(Val::None);
            let ks = rt.intern_key("status");
            let kb = rt.intern_key("body");
            let mut fields = vec![(ks, status), (kb, body)];
            if let Some(hdrs) = args.get(2) {
                let kh = rt.intern_key("headers");
                fields.push((kh, hdrs.clone()));
            }
            Ok(Val::Rec(Rc::new(RefCell::new(fields))))
        }
        // #55 http.err
        55 => {
            let status = args.first().cloned().unwrap_or(Val::Int(500));
            let msg = args
                .get(1)
                .cloned()
                .unwrap_or_else(|| Val::Str(Rc::from("error")));
            let ks = rt.intern_key("status");
            let ke = rt.intern_key("error");
            Ok(Val::Rec(Rc::new(RefCell::new(vec![
                (ks, status),
                (ke, msg),
            ]))))
        }
        // #56 http.fetch(url [, opts]) -> {status, ok, headers, body, json}
        56 => {
            let url = as_str(args.first())?.to_string();
            rt.exec_http_fetch(&url, args.get(1))
        }
        // #58 http.use(fn) -> register router middleware `fn req next -> resp`
        58 => match args.first() {
            Some(mw @ (Val::FnRef(_) | Val::Closure(_))) => {
                rt.middlewares.push(mw.clone());
                Ok(Val::None)
            }
            _ => Err(Sig::Err(
                "http.use expects a middleware function".to_string(),
            )),
        },
        // #59 url.encode(s)
        59 => Ok(Val::Str(Rc::from(url_encode(as_str(args.first())?)))),
        // #60 url.decode(s)
        60 => url_decode(as_str(args.first())?)
            .map(|dec| Val::Str(Rc::from(dec)))
            .map_err(|e| Sig::Throw(Val::Str(Rc::from(e)))),
        // #61 net.tcp_connect(host, port, timeout_ms?)
        61 => {
            let host = as_str(args.first())?.to_string();
            let port_i = as_i64(args.get(1).unwrap_or(&Val::None))?;
            let port = u16::try_from(port_i).map_err(|_| {
                Sig::Throw(Val::Str(Rc::from(format!(
                    "net.tcp_connect: invalid port {port_i}"
                ))))
            })?;
            let timeout_ms = match args.get(2) {
                Some(Val::None) | None => None,
                Some(v) => Some(as_i64(v)?.max(1) as u64),
            };
            match tcp_connect(&host, port, timeout_ms, rt.cancel.as_deref()) {
                Ok(sock) => Ok(Val::TcpStream(sock)),
                Err(NetErr::Cancelled) => Err(Sig::Cancelled),
                Err(NetErr::Failed(msg)) => Err(Sig::Throw(Val::Str(Rc::from(msg)))),
            }
        }
        // #62 net.tcp_listen(host, port)
        62 => {
            let host = as_str(args.first())?.to_string();
            let port_i = as_i64(args.get(1).unwrap_or(&Val::None))?;
            let port = u16::try_from(port_i).map_err(|_| {
                Sig::Throw(Val::Str(Rc::from(format!(
                    "net.tcp_listen: invalid port {port_i}"
                ))))
            })?;
            match SharedTcpListener::listen(&host, port) {
                Ok(l) => Ok(Val::TcpListener(l)),
                Err(NetErr::Cancelled) => Err(Sig::Cancelled),
                Err(NetErr::Failed(msg)) => Err(Sig::Throw(Val::Str(Rc::from(msg)))),
            }
        }
        // #63 net.tcp_accept(listener, timeout_ms?)
        63 => {
            let listener = match args.first() {
                Some(Val::TcpListener(l)) => l.clone(),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "net.tcp_accept expects a TCP listener handle",
                    ))));
                }
            };
            let timeout_ms = match args.get(1) {
                Some(Val::None) | None => None,
                Some(v) => Some(as_i64(v)?.max(1) as u64),
            };
            match listener.accept(timeout_ms, rt.cancel.as_deref()) {
                Ok(sock) => Ok(Val::TcpStream(sock)),
                Err(NetErr::Cancelled) => Err(Sig::Cancelled),
                Err(NetErr::Failed(msg)) => Err(Sig::Throw(Val::Str(Rc::from(msg)))),
            }
        }
        // #64 json.parse
        64 => {
            let s = as_str(args.first())?.to_string();
            Ok(parse_json(&s, rt).unwrap_or(Val::None))
        }
        // #65 json.dump
        65 => {
            let v = args.first().unwrap_or(&Val::None);
            Ok(Val::Str(Rc::from(dump_json(v, rt))))
        }
        // #66 fs.read
        66 => std::fs::read_to_string(as_str(args.first())?)
            .map(|s| Val::Str(Rc::from(s)))
            .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string())))),
        // #67 fs.write
        67 => std::fs::write(as_str(args.first())?, as_str(args.get(1))?)
            .map(|()| Val::None)
            .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string())))),
        // #68 fs.exists
        68 => Ok(Val::Bool(std::path::Path::new(as_str(args.first())?).exists())),
        // #69 fs.list
        69 => {
            let entries = std::fs::read_dir(as_str(args.first())?)
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string()))))?;
            let mut out = Vec::new();
            for e in entries.flatten() {
                if let Some(name) = e.file_name().to_str() {
                    out.push(Val::Str(Rc::from(name)));
                }
            }
            out.sort_by(|a, b| compare_vals(a, b).unwrap_or(std::cmp::Ordering::Equal));
            Ok(Val::List(Rc::new(RefCell::new(out))))
        }
        // #70 env.get
        70 => Ok(std::env::var(as_str(args.first())?)
            .map(|v| Val::Str(Rc::from(v)))
            .unwrap_or(Val::None)),
        // #71 env.args
        71 => Ok(Val::List(Rc::new(RefCell::new(
            std::env::args().map(|a| Val::Str(Rc::from(a))).collect(),
        )))),
        // #72 time.now
        72 => Ok(Val::Int(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as i64,
        )),
        // #73 time.sleep (with cooperative cancellation for task.race / task.all)
        73 => {
            let total = as_i64(args.first().unwrap_or(&Val::Int(0)))?.max(0) as u64;
            if let Some(flag) = &rt.cancel {
                let deadline = Instant::now() + Duration::from_millis(total);
                loop {
                    if flag.load(Ordering::Relaxed) {
                        return Err(Sig::Cancelled);
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let rem = deadline.saturating_duration_since(now);
                    thread::sleep(rem.min(Duration::from_millis(5)));
                }
            } else {
                thread::sleep(Duration::from_millis(total));
            }
            Ok(Val::None)
        }
        // #74 time.fmt
        74 => Ok(Val::Str(Rc::from(format!(
            "{}ms",
            as_i64(args.first().unwrap_or(&Val::Int(0)))?
        )))),
        // #75 fs.read_bytes
        75 => std::fs::read(as_str(args.first())?)
            .map(|raw| Val::Bytes(Rc::new(RefCell::new(raw))))
            .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string())))),
        // #76 fs.write_bytes
        76 => {
            let path = as_str(args.first())?;
            match args.get(1) {
                Some(Val::Bytes(b)) => std::fs::write(path, &*b.borrow())
                    .map(|()| Val::None)
                    .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string())))),
                Some(Val::Str(s)) => std::fs::write(path, s.as_bytes())
                    .map(|()| Val::None)
                    .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string())))),
                _ => Err(Sig::Err(
                    "fs.write_bytes expects (path: str, data: bytes|str)".to_string(),
                )),
            }
        }
        // #77 fs.remove
        77 => {
            let path = as_str(args.first())?;
            let p = std::path::Path::new(path);
            let res = if p.is_dir() {
                std::fs::remove_dir_all(p)
            } else {
                std::fs::remove_file(p)
            };
            res.map(|()| Val::None)
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string()))))
        }
        // #78 fs.mkdir
        78 => std::fs::create_dir_all(as_str(args.first())?)
            .map(|()| Val::None)
            .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string())))),
        // #79 fs.stat
        79 => {
            let path = as_str(args.first())?;
            let meta = std::fs::metadata(path)
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string()))))?;
            let modified_ms = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            let k_size = rt.intern_key("size");
            let k_is_dir = rt.intern_key("is_dir");
            let k_is_file = rt.intern_key("is_file");
            let k_mod = rt.intern_key("modified_ms");
            Ok(Val::Rec(Rc::new(RefCell::new(vec![
                (k_size, Val::Int(meta.len() as i64)),
                (k_is_dir, Val::Bool(meta.is_dir())),
                (k_is_file, Val::Bool(meta.is_file())),
                (k_mod, Val::Int(modified_ms)),
            ]))))
        }
        // #80 task.all (structured parallel execution via thread::scope)
        80 => {
            let tasks = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            if tasks.is_empty() {
                return Ok(Val::List(Rc::new(RefCell::new(Vec::new()))));
            }
            if tasks.len() == 1 {
                let v = rt.call_val(&tasks[0], &[])?;
                return Ok(Val::List(Rc::new(RefCell::new(vec![v]))));
            }
            let par_tasks: Option<Vec<ParallelTask>> = tasks
                .iter()
                .map(|t| to_parallel_task(rt, t))
                .collect();
            let Some(par_tasks) = par_tasks else {
                let mut results = Vec::with_capacity(tasks.len());
                for task in tasks {
                    results.push(rt.call_val(&task, &[])?);
                }
                return Ok(Val::List(Rc::new(RefCell::new(results))));
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let base_cfg = rt.worker_cfg();
            let n = par_tasks.len();

            let outcomes: Vec<Result<SendVal, SendSig>> = thread::scope(|scope| {
                let handles: Vec<_> = par_tasks
                    .into_iter()
                    .map(|task_fn| {
                        let cfg = base_cfg.clone();
                        let c = Arc::clone(&cancel);
                        scope.spawn(move || {
                            let mut worker = Rt::from_worker_cfg(cfg, Arc::clone(&c));
                            match task_fn(&mut worker) {
                                Ok(v) => match to_send_val(&worker, &v) {
                                    Some(sv) => Ok(sv),
                                    None => {
                                        c.store(true, Ordering::Release);
                                        Err(SendSig::Err(
                                            "task.all result contains non-sendable closure".to_string(),
                                        ))
                                    }
                                },
                                Err(sig) => {
                                    c.store(true, Ordering::Release);
                                    Err(to_send_sig(&worker, sig))
                                }
                            }
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(n);
                for h in handles {
                    match h.join() {
                        Ok(r) => out.push(r),
                        Err(_) => out.push(Err(SendSig::Err(
                            "task worker thread panicked".to_string(),
                        ))),
                    }
                }
                out
            });

            let mut results = Vec::with_capacity(n);
            let mut first_err: Option<Sig> = None;
            for r in outcomes {
                match r {
                    Ok(sv) => results.push(from_send_val(rt, sv)),
                    Err(sig) => {
                        if first_err.is_none() {
                            first_err = Some(from_send_sig(rt, sig));
                        }
                    }
                }
            }
            if let Some(err) = first_err {
                return Err(err);
            }
            Ok(Val::List(Rc::new(RefCell::new(results))))
        }
        // #81 task.race (parallel race with structured scope & cooperative cancellation)
        81 => {
            let tasks = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            if tasks.is_empty() {
                return Ok(Val::None);
            }
            if tasks.len() == 1 {
                return rt.call_val(&tasks[0], &[]);
            }
            let par_tasks: Option<Vec<ParallelTask>> = tasks
                .iter()
                .map(|t| to_parallel_task(rt, t))
                .collect();
            let Some(par_tasks) = par_tasks else {
                return rt.call_val(&tasks[0], &[]);
            };
            let cancel = Arc::new(AtomicBool::new(false));
            let base_cfg = rt.worker_cfg();

            let winner: Option<Result<SendVal, SendSig>> = thread::scope(|scope| {
                let (tx, rx) = mpsc::channel();
                for task_fn in par_tasks {
                    let cfg = base_cfg.clone();
                    let c = Arc::clone(&cancel);
                    let tx = tx.clone();
                    scope.spawn(move || {
                        let mut worker = Rt::from_worker_cfg(cfg, Arc::clone(&c));
                        let res = match task_fn(&mut worker) {
                            Ok(v) => match to_send_val(&worker, &v) {
                                Some(sv) => Ok(sv),
                                None => Err(SendSig::Err(
                                    "task.race result contains non-sendable closure".to_string(),
                                )),
                            },
                            Err(sig) => Err(to_send_sig(&worker, sig)),
                        };
                        if !matches!(res, Err(SendSig::Cancelled)) {
                            c.store(true, Ordering::Release);
                            let _ = tx.send(res);
                        }
                    });
                }
                drop(tx);
                let first = rx.recv().ok();
                cancel.store(true, Ordering::Release);
                first
            });

            match winner {
                Some(Ok(sv)) => Ok(from_send_val(rt, sv)),
                Some(Err(sig)) => Err(from_send_sig(rt, sig)),
                None => Ok(Val::None),
            }
        }
        // #82 task.timeout(ms, fn)
        82 => {
            let ms = as_i64(args.first().unwrap_or(&Val::Int(0)))?.max(0) as u64;
            let task = args.get(1).cloned().unwrap_or(Val::None);
            let deadline = Instant::now() + Duration::from_millis(ms);
            let parent_cancel = rt.cancel.clone();

            if let Some(par_task) = to_parallel_task(rt, &task) {
                let cancel = Arc::new(AtomicBool::new(false));
                let base_cfg = rt.worker_cfg();
                let outcome: Option<Result<SendVal, SendSig>> = thread::scope(|scope| {
                    let (tx, rx) = mpsc::channel();
                    let c = Arc::clone(&cancel);
                    scope.spawn(move || {
                        let mut worker = Rt::from_worker_cfg(base_cfg, Arc::clone(&c));
                        let res = match par_task(&mut worker) {
                            Ok(v) => match to_send_val(&worker, &v) {
                                Some(sv) => Ok(sv),
                                None => Err(SendSig::Err(
                                    "task.timeout result contains non-sendable closure".to_string(),
                                )),
                            },
                            Err(sig) => Err(to_send_sig(&worker, sig)),
                        };
                        let _ = tx.send(res);
                    });
                    loop {
                        if parent_cancel
                            .as_ref()
                            .is_some_and(|pc| pc.load(Ordering::Relaxed))
                        {
                            cancel.store(true, Ordering::Release);
                            return Some(Err(SendSig::Cancelled));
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
                            Ok(r) => return Some(r),
                            Err(mpsc::RecvTimeoutError::Timeout) => {}
                            Err(mpsc::RecvTimeoutError::Disconnected) => return None,
                        }
                    }
                });
                return match outcome {
                    Some(Ok(sv)) => Ok(from_send_val(rt, sv)),
                    Some(Err(sig)) => Err(from_send_sig(rt, sig)),
                    None => Err(Sig::Throw(Val::Str(Rc::from("task.timeout")))),
                };
            }

            let timer_cancel = Arc::new(AtomicBool::new(false));
            let done = Arc::new(AtomicBool::new(false));
            let prev_cancel = rt.cancel.replace(Arc::clone(&timer_cancel));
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
                let r = rt.call_val(&task, &[]);
                done.store(true, Ordering::Release);
                r
            });
            rt.cancel = prev_cancel;
            match res {
                Err(Sig::Cancelled) => {
                    if parent_cancel
                        .as_ref()
                        .is_some_and(|p| p.load(Ordering::Relaxed))
                    {
                        Err(Sig::Cancelled)
                    } else {
                        Err(Sig::Throw(Val::Str(Rc::from("task.timeout"))))
                    }
                }
                other => other,
            }
        }
        // #83 chan.new([cap])
        83 => match args.first() {
            None | Some(Val::None) => Ok(Val::Chan(SharedChan::new(None))),
            Some(v) => {
                let cap = as_i64(v)?;
                if cap <= 0 {
                    Err(Sig::Err(
                        "chan.new capacity must be a positive integer".to_string(),
                    ))
                } else {
                    Ok(Val::Chan(SharedChan::new(Some(cap as usize))))
                }
            }
        },
        // #84 chan.send(ch, val)
        84 => match (args.first(), args.get(1)) {
            (Some(Val::Chan(ch)), Some(val)) => {
                let ch = ch.clone();
                match to_send_val(rt, val) {
                    Some(sv) => ch.send(sv, rt.cancel.as_deref()).map(Val::Bool),
                    None => Err(Sig::Err(
                        "chan.send value contains non-sendable closure or cycle".to_string(),
                    )),
                }
            }
            _ => Err(Sig::Err("chan.send expects (chan, value)".to_string())),
        },
        // #85 chan.recv(ch [, timeout_ms])
        85 => match args.first() {
            Some(Val::Chan(ch)) => {
                let ch = ch.clone();
                let timeout_ms = match args.get(1) {
                    None | Some(Val::None) => None,
                    Some(v) => Some(as_i64(v)?.max(0) as u64),
                };
                match ch.recv(timeout_ms, rt.cancel.as_deref())? {
                    Some(sv) => Ok(from_send_val(rt, sv)),
                    None => Ok(Val::None),
                }
            }
            _ => Err(Sig::Err(
                "chan.recv expects (chan [, timeout_ms])".to_string(),
            )),
        },
        // #86 chan.close(ch)
        86 => match args.first() {
            Some(Val::Chan(ch)) => {
                ch.close();
                Ok(Val::None)
            }
            _ => Err(Sig::Err("chan.close expects a chan handle".to_string())),
        },
        // #87 atom.new(val)
        87 => {
            let val = args.first().unwrap_or(&Val::None);
            match to_send_val(rt, val) {
                Some(sv) => Ok(Val::Atom(SharedAtom::new(sv))),
                None => Err(Sig::Err(
                    "atom.new value contains non-sendable closure or cycle".to_string(),
                )),
            }
        }
        // #88 atom.get(a)
        88 => match args.first() {
            Some(Val::Atom(a)) => {
                let sv = a.inner.lock().unwrap().clone();
                Ok(from_send_val(rt, sv))
            }
            _ => Err(Sig::Err("atom.get expects an atom handle".to_string())),
        },
        // #89 atom.set(a, val)
        89 => match (args.first(), args.get(1)) {
            (Some(Val::Atom(a)), Some(val)) => match to_send_val(rt, val) {
                Some(sv) => {
                    *a.inner.lock().unwrap() = sv;
                    Ok(val.clone())
                }
                None => Err(Sig::Err(
                    "atom.set value contains non-sendable closure or cycle".to_string(),
                )),
            },
            _ => Err(Sig::Err("atom.set expects (atom, value)".to_string())),
        },
        // #90 atom.swap(a, fn)
        90 => match (args.first(), args.get(1)) {
            (Some(Val::Atom(a)), Some(func)) => {
                let atom = a.clone();
                let func = func.clone();
                let mut guard = atom.inner.lock().unwrap();
                let cur = from_send_val(rt, guard.clone());
                let next_val = rt.call_val(&func, &[cur])?;
                let Some(next_sv) = to_send_val(rt, &next_val) else {
                    return Err(Sig::Err(
                        "atom.swap result contains non-sendable value".to_string(),
                    ));
                };
                *guard = next_sv;
                drop(guard);
                Ok(next_val)
            }
            _ => Err(Sig::Err("atom.swap expects (atom, fn)".to_string())),
        },
        // #91 re.compile(pattern) -> regex (T:14)
        91 => {
            let pat = as_str(args.first())?;
            CompiledRegex::compile(pat)
                .map(|r| Val::Regex(Arc::new(r)))
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))
        }
        // #92 re.match(pat_or_re, text) -> bool
        92 => {
            let re = match args.first() {
                Some(Val::Regex(r)) => Arc::clone(r),
                Some(Val::Str(p)) => Arc::new(
                    CompiledRegex::compile(p).map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))?,
                ),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "re.match expects (regex_or_str, text)",
                    ))));
                }
            };
            let text = as_str(args.get(1))?;
            Ok(Val::Bool(re.is_match(text)))
        }
        // #93 re.find(pat_or_re, text) -> {text, start, end, groups} or none
        93 => {
            let re = match args.first() {
                Some(Val::Regex(r)) => Arc::clone(r),
                Some(Val::Str(p)) => Arc::new(
                    CompiledRegex::compile(p).map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))?,
                ),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "re.find expects (regex_or_str, text)",
                    ))));
                }
            };
            let text = as_str(args.get(1))?;
            match re.find(text) {
                Some(m) => Ok(regex_match_to_val(rt, m)),
                None => Ok(Val::None),
            }
        }
        // #94 re.find_all(pat_or_re, text) -> list of {text, start, end, groups}
        94 => {
            let re = match args.first() {
                Some(Val::Regex(r)) => Arc::clone(r),
                Some(Val::Str(p)) => Arc::new(
                    CompiledRegex::compile(p).map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))?,
                ),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "re.find_all expects (regex_or_str, text)",
                    ))));
                }
            };
            let text = as_str(args.get(1))?;
            let matches: Vec<Val> = re
                .find_all(text)
                .into_iter()
                .map(|m| regex_match_to_val(rt, m))
                .collect();
            Ok(Val::List(Rc::new(RefCell::new(matches))))
        }
        // #95 re.replace(pat_or_re, text, replacement) -> str
        95 => {
            let re = match args.first() {
                Some(Val::Regex(r)) => Arc::clone(r),
                Some(Val::Str(p)) => Arc::new(
                    CompiledRegex::compile(p).map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))?,
                ),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "re.replace expects (regex_or_str, text, replacement)",
                    ))));
                }
            };
            let text = as_str(args.get(1))?;
            let repl = as_str(args.get(2))?;
            Ok(Val::Str(Rc::from(re.replace_all(text, repl))))
        }
        // #96 copy
        96 => Ok(args.first().map(Val::deep_copy).unwrap_or(Val::None)),
        // #97 merge
        97 => match (args.first(), args.get(1)) {
            (Some(Val::Rec(a)), Some(Val::Rec(b))) => {
                let mut fields = a.borrow().clone();
                for (k, v) in b.borrow().iter() {
                    if let Some((_, slot)) = fields.iter_mut().find(|(fk, _)| fk == k) {
                        *slot = v.clone();
                    } else {
                        fields.push((*k, v.clone()));
                    }
                }
                Ok(Val::Rec(Rc::new(RefCell::new(fields))))
            }
            (Some(Val::Dict(a)), Some(Val::Dict(b))) => {
                let mut nd = a.borrow().clone();
                for (k, v) in b.borrow().iter() {
                    nd.set(k.clone(), v.clone());
                }
                Ok(Val::Dict(Rc::new(RefCell::new(nd))))
            }
            _ => Err(Sig::Err("merge expects two records or two dicts".to_string())),
        },
        // #98 zip
        98 => {
            let xs = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            let ys = collect_iterable(args.get(1).cloned().unwrap_or(Val::None))?;
            let out: Vec<Val> = xs
                .into_iter()
                .zip(ys)
                .map(|(a, b)| Val::List(Rc::new(RefCell::new(vec![a, b]))))
                .collect();
            Ok(Val::List(Rc::new(RefCell::new(out))))
        }
        // #99 enum
        99 => {
            let xs = collect_iterable(args.first().cloned().unwrap_or(Val::None))?;
            let ki = rt.intern_key("i");
            let kv = rt.intern_key("val");
            let out: Vec<Val> = xs
                .into_iter()
                .enumerate()
                .map(|(idx, v)| {
                    Val::Rec(Rc::new(RefCell::new(vec![
                        (ki, Val::Int(idx as i64)),
                        (kv, v),
                    ])))
                })
                .collect();
            Ok(Val::List(Rc::new(RefCell::new(out))))
        }
        // #100 pop
        100 => match args.first() {
            Some(Val::List(l)) => Ok(l.borrow_mut().pop().unwrap_or(Val::None)),
            Some(Val::Bytes(b)) => Ok(b
                .borrow_mut()
                .pop()
                .map(|x| Val::Int(x as i64))
                .unwrap_or(Val::None)),
            _ => Err(Sig::Err("pop expects a list or bytes".to_string())),
        },
        // #101 del
        101 => match (args.first(), args.get(1)) {
            (Some(Val::Dict(d)), Some(key)) => {
                let idx = d.borrow().find_index(key);
                Ok(idx
                    .and_then(|i| d.borrow_mut().remove_at(i))
                    .unwrap_or(Val::None))
            }
            (Some(Val::List(l)), Some(Val::Int(i))) => {
                let mut items = l.borrow_mut();
                if let Some(ui) = resolve_index(*i, items.len()) {
                    Ok(items.remove(ui))
                } else {
                    Ok(Val::None)
                }
            }
            (Some(Val::Bytes(b)), Some(Val::Int(i))) => {
                let mut items = b.borrow_mut();
                if let Some(ui) = resolve_index(*i, items.len()) {
                    Ok(Val::Int(items.remove(ui) as i64))
                } else {
                    Ok(Val::None)
                }
            }
            (Some(Val::Set(s)), Some(val)) => {
                let idx = s.borrow().find_index(val);
                Ok(idx
                    .and_then(|i| s.borrow_mut().remove_at(i))
                    .unwrap_or(Val::None))
            }
            _ => Err(Sig::Err(
                "del expects (dict, key), (set, val), (list, int), or (bytes, int)".to_string(),
            )),
        },
        // #102 io.stdin
        102 => {
            let mut s = String::new();
            std::io::stdin()
                .read_to_string(&mut s)
                .map(|_| Val::Str(Rc::from(s)))
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string()))))
        }
        // #103 io.read_line
        103 => {
            let mut line = String::new();
            match std::io::stdin().read_line(&mut line) {
                Ok(0) => Ok(Val::None),
                Ok(_) => {
                    if line.ends_with('\n') {
                        line.pop();
                        if line.ends_with('\r') {
                            line.pop();
                        }
                    }
                    Ok(Val::Str(Rc::from(line)))
                }
                Err(e) => Err(Sig::Throw(Val::Str(Rc::from(e.to_string())))),
            }
        }
        // #104 proc.run
        104 => {
            let cmd_name = as_str(args.first())?.to_string();
            let cmd_args = match args.get(1) {
                None | Some(Val::None) => Vec::new(),
                Some(Val::List(l)) => l.borrow().iter().map(|v| v.format_rt(rt)).collect(),
                _ => return Err(Sig::Err("proc.run args must be a list".to_string())),
            };
            let mut command = Command::new(&cmd_name);
            command.args(&cmd_args);
            let mut stdin_bytes: Option<Vec<u8>> = None;
            if let Some(opts) = args.get(2) {
                let get_opt = |rt_ref: &Rt, name: &str| -> Option<Val> {
                    match opts {
                        Val::Rec(r) => {
                            let kid = rt_ref.key_index.get(name).copied()?;
                            r.borrow()
                                .iter()
                                .find(|(k, _)| *k == kid)
                                .map(|(_, v)| v.clone())
                        }
                        Val::Dict(d) => d.borrow().get(&Val::Str(Rc::from(name))).cloned(),
                        _ => None,
                    }
                };
                if let Some(Val::Str(cwd)) = get_opt(rt, "cwd") {
                    command.current_dir(cwd.as_ref());
                }
                if let Some(env_v) = get_opt(rt, "env") {
                    match env_v {
                        Val::Rec(r) => {
                            for (kid, v) in r.borrow().iter() {
                                if let Some(k) = rt.keys.get(*kid as usize) {
                                    command.env(k, v.format_rt(rt));
                                }
                            }
                        }
                        Val::Dict(d) => {
                            for (k, v) in d.borrow().iter() {
                                command.env(k.format_rt(rt), v.format_rt(rt));
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(sin) = get_opt(rt, "stdin") {
                    match sin {
                        Val::Str(s) => stdin_bytes = Some(s.as_bytes().to_vec()),
                        Val::Bytes(b) => stdin_bytes = Some(b.borrow().clone()),
                        _ => {}
                    }
                }
            }
            let output = if let Some(input) = stdin_bytes {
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
            }
            .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string()))))?;
            let code = output.status.code().unwrap_or(-1) as i64;
            let ok = output.status.success();
            let stdout_s = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr_s = String::from_utf8_lossy(&output.stderr).into_owned();
            let k_status = rt.intern_key("status");
            let k_ok = rt.intern_key("ok");
            let k_stdout = rt.intern_key("stdout");
            let k_stderr = rt.intern_key("stderr");
            Ok(Val::Rec(Rc::new(RefCell::new(vec![
                (k_status, Val::Int(code)),
                (k_ok, Val::Bool(ok)),
                (k_stdout, Val::Str(Rc::from(stdout_s))),
                (k_stderr, Val::Str(Rc::from(stderr_s))),
            ]))))
        }
        // #105 proc.exit
        105 => {
            let code = match args.first() {
                Some(v) => as_i64(v)? as i32,
                None => 0,
            };
            Err(Sig::Exit(code))
        }
        // #106 bytes.new
        106 => match args.first() {
            None => Ok(Val::Bytes(Rc::new(RefCell::new(Vec::new())))),
            Some(Val::Int(n)) => {
                if *n < 0 {
                    Err(Sig::Err("bytes.new length must be non-negative".to_string()))
                } else {
                    Ok(Val::Bytes(Rc::new(RefCell::new(vec![0u8; *n as usize]))))
                }
            }
            Some(Val::List(l)) => {
                let items = l.borrow();
                let mut out = Vec::with_capacity(items.len());
                for item in items.iter() {
                    out.push(as_byte(item)?);
                }
                Ok(Val::Bytes(Rc::new(RefCell::new(out))))
            }
            Some(Val::Bytes(b)) => Ok(Val::Bytes(Rc::new(RefCell::new(b.borrow().clone())))),
            Some(Val::Str(s)) => Ok(Val::Bytes(Rc::new(RefCell::new(s.as_bytes().to_vec())))),
            _ => Err(Sig::Err(
                "bytes.new expects an int length, list of bytes, str, or bytes".to_string(),
            )),
        },
        // #107 bytes.from_str
        107 => Ok(Val::Bytes(Rc::new(RefCell::new(
            as_str(args.first())?.as_bytes().to_vec(),
        )))),
        // #108 bytes.to_str
        108 => match args.first() {
            Some(Val::Bytes(b)) => String::from_utf8(b.borrow().clone())
                .map(|s| Val::Str(Rc::from(s)))
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(e.to_string())))),
            Some(Val::Str(s)) => Ok(Val::Str(Rc::clone(s))),
            _ => Err(Sig::Err("bytes.to_str expects bytes".to_string())),
        },
        // #109 bytes.b64_enc
        109 => match args.first() {
            Some(Val::Bytes(b)) => Ok(Val::Str(Rc::from(b64_encode(&b.borrow())))),
            Some(Val::Str(s)) => Ok(Val::Str(Rc::from(b64_encode(s.as_bytes())))),
            _ => Err(Sig::Err("bytes.b64_enc expects bytes or str".to_string())),
        },
        // #110 bytes.b64_dec
        110 => b64_decode(as_str(args.first())?)
            .map(|raw| Val::Bytes(Rc::new(RefCell::new(raw))))
            .map_err(|e| Sig::Throw(Val::Str(Rc::from(e)))),
        // #111 bytes.hex_enc
        111 => match args.first() {
            Some(Val::Bytes(b)) => Ok(Val::Str(Rc::from(hex_encode(&b.borrow())))),
            Some(Val::Str(s)) => Ok(Val::Str(Rc::from(hex_encode(s.as_bytes())))),
            _ => Err(Sig::Err("bytes.hex_enc expects bytes or str".to_string())),
        },
        // #112 bytes.hex_dec
        112 => hex_decode(as_str(args.first())?)
            .map(|raw| Val::Bytes(Rc::new(RefCell::new(raw))))
            .map_err(|e| Sig::Throw(Val::Str(Rc::from(e)))),
        // #113 log(x [, base])
        113 => {
            let x = as_f64(args.first().unwrap_or(&Val::Int(0)))?;
            if x <= 0.0 || x.is_nan() {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "log domain error: argument must be > 0",
                ))));
            }
            match args.get(1) {
                None | Some(Val::None) => Ok(Val::Float(x.ln())),
                Some(bv) => {
                    let b = as_f64(bv)?;
                    if b <= 0.0 || b == 1.0 || b.is_nan() {
                        Err(Sig::Throw(Val::Str(Rc::from(
                            "log domain error: invalid base",
                        ))))
                    } else {
                        Ok(Val::Float(x.log(b)))
                    }
                }
            }
        }
        // #114 exp(x)
        114 => Ok(Val::Float(as_f64(args.first().unwrap_or(&Val::Int(0)))?.exp())),
        // #115 rand()
        115 => Ok(Val::Float(csprng_f64())),
        // #116 crypto.sha256
        116 => match args.first() {
            Some(Val::Str(s)) => Ok(Val::Str(Rc::from(hex_encode(&sha256_raw(s.as_bytes()))))),
            Some(Val::Bytes(b)) => Ok(Val::Str(Rc::from(hex_encode(&sha256_raw(&b.borrow()))))),
            _ => Err(Sig::Err("crypto.sha256 expects str or bytes".to_string())),
        },
        // #117 crypto.hmac_sha256
        117 => {
            let k = match args.first() {
                Some(Val::Str(s)) => s.as_bytes().to_vec(),
                Some(Val::Bytes(b)) => b.borrow().clone(),
                _ => {
                    return Err(Sig::Err(
                        "crypto.hmac_sha256 expects (str|bytes, str|bytes)".to_string(),
                    ));
                }
            };
            let m = match args.get(1) {
                Some(Val::Str(s)) => s.as_bytes().to_vec(),
                Some(Val::Bytes(b)) => b.borrow().clone(),
                _ => {
                    return Err(Sig::Err(
                        "crypto.hmac_sha256 expects (str|bytes, str|bytes)".to_string(),
                    ));
                }
            };
            Ok(Val::Str(Rc::from(hex_encode(&hmac_sha256_raw(&k, &m)))))
        }
        // #118 crypto.random_bytes
        118 => {
            let n = as_i64(args.first().unwrap_or(&Val::Int(0)))?;
            if n < 0 {
                return Err(Sig::Err(
                    "crypto.random_bytes length must be non-negative".to_string(),
                ));
            }
            let mut buf = vec![0u8; n as usize];
            fill_random_bytes(&mut buf)
                .map(|()| Val::Bytes(Rc::new(RefCell::new(buf))))
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))
        }
        // #119 crypto.eq
        119 => {
            let a = match args.first() {
                Some(Val::Str(s)) => s.as_bytes().to_vec(),
                Some(Val::Bytes(b)) => b.borrow().clone(),
                _ => {
                    return Err(Sig::Err(
                        "crypto.eq expects (str|bytes, str|bytes)".to_string(),
                    ));
                }
            };
            let b = match args.get(1) {
                Some(Val::Str(s)) => s.as_bytes().to_vec(),
                Some(Val::Bytes(b)) => b.borrow().clone(),
                _ => {
                    return Err(Sig::Err(
                        "crypto.eq expects (str|bytes, str|bytes)".to_string(),
                    ));
                }
            };
            Ok(Val::Bool(constant_time_eq(&a, &b)))
        }
        // #120 set([iterable])
        120 => match args.first() {
            None | Some(Val::None) => Ok(Val::Set(Rc::new(RefCell::new(OrderedSet::new())))),
            Some(Val::Set(s)) => Ok(Val::Set(Rc::new(RefCell::new(s.borrow().clone())))),
            Some(Val::Dict(d)) => {
                let borrow = d.borrow();
                let mut set = OrderedSet::with_capacity(borrow.len());
                for (k, _) in borrow.iter() {
                    set.insert(k.clone());
                }
                Ok(Val::Set(Rc::new(RefCell::new(set))))
            }
            Some(other) => {
                let items = collect_iterable(other.clone())?;
                let mut set = OrderedSet::with_capacity(items.len());
                for item in items {
                    set.insert(item);
                }
                Ok(Val::Set(Rc::new(RefCell::new(set))))
            }
        },
        // #121 set.add(s, val)
        121 => match (args.first(), args.get(1)) {
            (Some(Val::Set(s)), Some(val)) => {
                let inserted = if matches!(val, Val::Str(_) | Val::Int(_)) {
                    s.borrow_mut().insert(val.clone())
                } else {
                    let existing = s.borrow().find_non_primitive_index(val);
                    s.borrow_mut().insert_non_primitive(existing, val.clone())
                };
                Ok(Val::Bool(inserted))
            }
            _ => Err(Sig::Err("set.add expects (set, value)".to_string())),
        },
        // #122 set.del(s, val)
        122 => match (args.first(), args.get(1)) {
            (Some(Val::Set(s)), Some(val)) => {
                let idx = s.borrow().find_index(val);
                let removed = idx.and_then(|i| s.borrow_mut().remove_at(i)).is_some();
                Ok(Val::Bool(removed))
            }
            _ => Err(Sig::Err("set.del expects (set, value)".to_string())),
        },
        // #123 set.union(a, b)
        123 => match (args.first(), args.get(1)) {
            (Some(Val::Set(a)), Some(Val::Set(b))) => {
                let mut out = a.borrow().clone();
                for v in b.borrow().iter() {
                    out.insert(v.clone());
                }
                Ok(Val::Set(Rc::new(RefCell::new(out))))
            }
            _ => Err(Sig::Err("set.union expects (set, set)".to_string())),
        },
        // #124 set.inter(a, b)
        124 => match (args.first(), args.get(1)) {
            (Some(Val::Set(a)), Some(Val::Set(b))) => {
                let ab = a.borrow();
                let bb = b.borrow();
                let mut out = OrderedSet::with_capacity(ab.len().min(bb.len()));
                for v in ab.iter() {
                    if bb.contains(v) {
                        out.insert(v.clone());
                    }
                }
                Ok(Val::Set(Rc::new(RefCell::new(out))))
            }
            _ => Err(Sig::Err("set.inter expects (set, set)".to_string())),
        },
        // #125 set.diff(a, b)
        125 => match (args.first(), args.get(1)) {
            (Some(Val::Set(a)), Some(Val::Set(b))) => {
                let ab = a.borrow();
                let bb = b.borrow();
                let mut out = OrderedSet::with_capacity(ab.len());
                for v in ab.iter() {
                    if !bb.contains(v) {
                        out.insert(v.clone());
                    }
                }
                Ok(Val::Set(Rc::new(RefCell::new(out))))
            }
            _ => Err(Sig::Err("set.diff expects (set, set)".to_string())),
        },
        _ => Err(Sig::Err(format!("unimplemented intrinsic #{id}"))),
    }
}

// =============================================================================
// Route Matching & Fast O(N) Zero-Dependency JSON Parser / Serializer
// =============================================================================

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

fn dump_json(val: &Val, rt: &Rt) -> String {
    let mut seen: Vec<usize> = Vec::new();
    dump_json_inner(val, rt, &mut seen)
}

fn dump_json_inner(val: &Val, rt: &Rt, seen: &mut Vec<usize>) -> String {
    match val {
        Val::None => "null".to_string(),
        Val::Bool(b) => b.to_string(),
        Val::Int(i) => i.to_string(),
        Val::Float(f) => {
            if f.is_finite() {
                format!("{f}")
            } else {
                "null".to_string()
            }
        }
        Val::Str(s) => escape_json_str(s),
        Val::Bytes(b) => {
            let parts: Vec<String> = b.borrow().iter().map(|x| x.to_string()).collect();
            format!("[{}]", parts.join(","))
        }
        Val::List(l) => {
            let ptr = Rc::as_ptr(l) as usize;
            if seen.contains(&ptr) {
                return "null".to_string();
            }
            seen.push(ptr);
            let parts: Vec<String> = l
                .borrow()
                .iter()
                .map(|v| dump_json_inner(v, rt, seen))
                .collect();
            seen.pop();
            format!("[{}]", parts.join(","))
        }
        Val::Set(s) => {
            let ptr = Rc::as_ptr(s) as usize;
            if seen.contains(&ptr) {
                return "null".to_string();
            }
            seen.push(ptr);
            let parts: Vec<String> = s
                .borrow()
                .iter()
                .map(|v| dump_json_inner(v, rt, seen))
                .collect();
            seen.pop();
            format!("[{}]", parts.join(","))
        }
        Val::Rec(r) => {
            let ptr = Rc::as_ptr(r) as usize;
            if seen.contains(&ptr) {
                return "null".to_string();
            }
            seen.push(ptr);
            let parts: Vec<String> = r
                .borrow()
                .iter()
                .map(|(k, v)| {
                    let kn = rt.keys.get(*k as usize).map(String::as_str).unwrap_or("?");
                    format!("{}:{}", escape_json_str(kn), dump_json_inner(v, rt, seen))
                })
                .collect();
            seen.pop();
            format!("{{{}}}", parts.join(","))
        }
        Val::Dict(d) => {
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
                        escape_json_str(&k.format_rt(rt)),
                        dump_json_inner(v, rt, seen)
                    )
                })
                .collect();
            seen.pop();
            format!("{{{}}}", parts.join(","))
        }
        Val::Chan(_)
        | Val::Atom(_)
        | Val::TcpStream(_)
        | Val::TcpListener(_)
        | Val::Regex(_)
        | Val::Db(_) => "null".to_string(),
        other => escape_json_str(&other.format_rt(rt)),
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

fn parse_json(src: &str, rt: &mut Rt) -> Result<Val, String> {
    let mut p = JsonParser {
        bytes: src.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_val(rt)?;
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
    fn parse_val(&mut self, rt: &mut Rt) -> Result<Val, String> {
        self.skip_ws();
        let &b = self.bytes.get(self.pos).ok_or("unexpected EOF in JSON")?;
        match b {
            b'n' if self.bytes[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(Val::None)
            }
            b't' if self.bytes[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(Val::Bool(true))
            }
            b'f' if self.bytes[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(Val::Bool(false))
            }
            b'"' => self.parse_str().map(|s| Val::Str(Rc::from(s))),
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
                    return Ok(Val::List(Rc::new(RefCell::new(items))));
                }
                loop {
                    items.push(self.parse_val(rt)?);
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
                Ok(Val::List(Rc::new(RefCell::new(items))))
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
                    return Ok(Val::Rec(Rc::new(RefCell::new(fields))));
                }
                loop {
                    self.skip_ws();
                    let k = self.parse_str()?;
                    let kid = rt.intern_key(&k);
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return Err("expected ':' in JSON object".to_string());
                    }
                    self.pos += 1;
                    let v = self.parse_val(rt)?;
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
                Ok(Val::Rec(Rc::new(RefCell::new(fields))))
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
                    raw.parse::<f64>().map(Val::Float).map_err(|e| e.to_string())
                } else {
                    raw.parse::<i64>().map(Val::Int).map_err(|e| e.to_string())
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
// Thread-Safe Value Snapshots (for Parallel `task.all` / `task.race`)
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
    Shared(usize, Box<SendVal>),
    Alias(usize),
}

enum SendSig {
    Throw(SendVal),
    Err(String),
    Cancelled,
    Exit(i32),
}

fn to_send_val(rt: &Rt, v: &Val) -> Option<SendVal> {
    let mut seen: Vec<usize> = Vec::new();
    to_send_val_inner(rt, v, &mut seen, false)
}

fn to_send_val_for_http(rt: &Rt, v: &Val, strict_shared: bool) -> Option<SendVal> {
    let mut seen: Vec<usize> = Vec::new();
    to_send_val_inner(rt, v, &mut seen, strict_shared)
}

fn send_alias_lookup_or_insert(rt: &Rt, ptr: usize) -> (Option<usize>, Option<usize>) {
    let mut guard = rt.send_alias_map.borrow_mut();
    let Some(map) = guard.as_mut() else {
        return (None, None);
    };
    if let Some(&id) = map.get(&ptr) {
        return (Some(id), None);
    }
    let id = map.len();
    map.insert(ptr, id);
    (None, Some(id))
}

fn to_send_val_inner(
    rt: &Rt,
    v: &Val,
    seen: &mut Vec<usize>,
    strict_shared: bool,
) -> Option<SendVal> {
    if seen.len() >= MAX_STRUCT_DEPTH {
        return None;
    }
    Some(match v {
        Val::None => SendVal::None,
        Val::Bool(b) => SendVal::Bool(*b),
        Val::Int(i) => SendVal::Int(*i),
        Val::Float(f) => SendVal::Float(*f),
        Val::Str(s) => SendVal::Str(s.to_string()),
        Val::Bytes(b) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(b) as usize;
            let (existing, new_id) = send_alias_lookup_or_insert(rt, ptr);
            if let Some(id) = existing {
                return Some(SendVal::Alias(id));
            }
            let sv = SendVal::Bytes(b.borrow().clone());
            match new_id {
                Some(id) => SendVal::Shared(id, Box::new(sv)),
                None => sv,
            }
        }
        Val::Chan(c) => SendVal::Chan(c.clone()),
        Val::Atom(a) => SendVal::Atom(a.clone()),
        Val::TcpStream(s) => SendVal::TcpStream(s.clone()),
        Val::TcpListener(l) => SendVal::TcpListener(l.clone()),
        Val::Regex(r) => SendVal::Regex(Arc::clone(r)),
        Val::Db(d) => SendVal::Db(d.clone()),
        Val::Range(a, b) => SendVal::Range(*a, *b),
        Val::FnRef(id) => SendVal::FnRef(*id),
        Val::TypeRef(tid) => SendVal::TypeRef(*tid),
        Val::List(l) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(l) as usize;
            if seen.contains(&ptr) {
                return None;
            }
            let (existing, new_id) = send_alias_lookup_or_insert(rt, ptr);
            if let Some(id) = existing {
                return Some(SendVal::Alias(id));
            }
            seen.push(ptr);
            let items = l.borrow();
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                let Some(sv) = to_send_val_inner(rt, item, seen, strict_shared) else {
                    seen.pop();
                    return None;
                };
                out.push(sv);
            }
            seen.pop();
            let sv = SendVal::List(out);
            match new_id {
                Some(id) => SendVal::Shared(id, Box::new(sv)),
                None => sv,
            }
        }
        Val::Rec(r) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(r) as usize;
            if seen.contains(&ptr) {
                return None;
            }
            let (existing, new_id) = send_alias_lookup_or_insert(rt, ptr);
            if let Some(id) = existing {
                return Some(SendVal::Alias(id));
            }
            seen.push(ptr);
            let fields = r.borrow();
            let mut out = Vec::with_capacity(fields.len());
            for (kid, val) in fields.iter() {
                let kname = rt
                    .keys
                    .get(*kid as usize)
                    .cloned()
                    .unwrap_or_else(|| format!("k{kid}"));
                let Some(sv) = to_send_val_inner(rt, val, seen, strict_shared) else {
                    seen.pop();
                    return None;
                };
                out.push((kname, sv));
            }
            seen.pop();
            let sv = SendVal::Rec(out);
            match new_id {
                Some(id) => SendVal::Shared(id, Box::new(sv)),
                None => sv,
            }
        }
        Val::Dict(d) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(d) as usize;
            if seen.contains(&ptr) {
                return None;
            }
            let (existing, new_id) = send_alias_lookup_or_insert(rt, ptr);
            if let Some(id) = existing {
                return Some(SendVal::Alias(id));
            }
            seen.push(ptr);
            let borrow = d.borrow();
            let mut out = Vec::with_capacity(borrow.len());
            for (k, val) in borrow.iter() {
                let (Some(sk), Some(sv)) = (
                    to_send_val_inner(rt, k, seen, strict_shared),
                    to_send_val_inner(rt, val, seen, strict_shared),
                ) else {
                    seen.pop();
                    return None;
                };
                out.push((sk, sv));
            }
            seen.pop();
            let sv = SendVal::Dict(out);
            match new_id {
                Some(id) => SendVal::Shared(id, Box::new(sv)),
                None => sv,
            }
        }
        Val::Set(s) => {
            if strict_shared {
                return None;
            }
            let ptr = Rc::as_ptr(s) as usize;
            if seen.contains(&ptr) {
                return None;
            }
            let (existing, new_id) = send_alias_lookup_or_insert(rt, ptr);
            if let Some(id) = existing {
                return Some(SendVal::Alias(id));
            }
            seen.push(ptr);
            let borrow = s.borrow();
            let mut out = Vec::with_capacity(borrow.len());
            for item in borrow.iter() {
                let Some(sv) = to_send_val_inner(rt, item, seen, strict_shared) else {
                    seen.pop();
                    return None;
                };
                out.push(sv);
            }
            seen.pop();
            let sv = SendVal::Set(out);
            match new_id {
                Some(id) => SendVal::Shared(id, Box::new(sv)),
                None => sv,
            }
        }
        Val::Closure(_) => return None,
    })
}

fn from_send_val(rt: &mut Rt, sv: SendVal) -> Val {
    match sv {
        SendVal::None => Val::None,
        SendVal::Bool(b) => Val::Bool(b),
        SendVal::Int(i) => Val::Int(i),
        SendVal::Float(f) => Val::Float(f),
        SendVal::Str(s) => Val::Str(Rc::from(s)),
        SendVal::Bytes(b) => Val::Bytes(Rc::new(RefCell::new(b))),
        SendVal::Chan(c) => Val::Chan(c),
        SendVal::Atom(a) => Val::Atom(a),
        SendVal::TcpStream(s) => Val::TcpStream(s),
        SendVal::TcpListener(l) => Val::TcpListener(l),
        SendVal::Regex(r) => Val::Regex(r),
        SendVal::Db(d) => Val::Db(d),
        SendVal::Range(a, b) => Val::Range(a, b),
        SendVal::FnRef(id) => Val::FnRef(id),
        SendVal::TypeRef(tid) => Val::TypeRef(tid),
        SendVal::Shared(id, inner) => {
            let v = from_send_val(rt, *inner);
            if let Some(map) = rt.recv_alias_map.as_mut() {
                map.insert(id, v.clone());
            }
            v
        }
        SendVal::Alias(id) => rt
            .recv_alias_map
            .as_ref()
            .and_then(|map| map.get(&id).cloned())
            .unwrap_or(Val::None),
        SendVal::List(items) => {
            let out: Vec<Val> = items.into_iter().map(|x| from_send_val(rt, x)).collect();
            Val::List(Rc::new(RefCell::new(out)))
        }
        SendVal::Rec(fields) => {
            let out: Vec<(u16, Val)> = fields
                .into_iter()
                .map(|(k, v)| {
                    let kid = rt.intern_key(&k);
                    (kid, from_send_val(rt, v))
                })
                .collect();
            Val::Rec(Rc::new(RefCell::new(out)))
        }
        SendVal::Dict(pairs) => {
            let mut d = OrderedDict::with_capacity(pairs.len());
            for (k, v) in pairs {
                let kv = from_send_val(rt, k);
                let vv = from_send_val(rt, v);
                d.set(kv, vv);
            }
            Val::Dict(Rc::new(RefCell::new(d)))
        }
        SendVal::Set(items) => {
            let mut s = OrderedSet::with_capacity(items.len());
            for item in items {
                let iv = from_send_val(rt, item);
                s.insert(iv);
            }
            Val::Set(Rc::new(RefCell::new(s)))
        }
    }
}

fn to_send_sig(rt: &Rt, sig: Sig) -> SendSig {
    match sig {
        Sig::Throw(v) => SendSig::Throw(
            to_send_val(rt, &v).unwrap_or_else(|| SendVal::Str(v.format_rt(rt))),
        ),
        Sig::Err(e) => SendSig::Err(e),
        Sig::Cancelled => SendSig::Cancelled,
        Sig::Exit(c) => SendSig::Exit(c),
        Sig::Ret(v) => SendSig::Throw(
            to_send_val(rt, &v).unwrap_or_else(|| SendVal::Str(v.format_rt(rt))),
        ),
        Sig::Break | Sig::Cont => SendSig::Err("unexpected loop signal".to_string()),
    }
}

fn from_send_sig(rt: &mut Rt, sig: SendSig) -> Sig {
    match sig {
        SendSig::Throw(sv) => Sig::Throw(from_send_val(rt, sv)),
        SendSig::Err(e) => Sig::Err(e),
        SendSig::Cancelled => Sig::Cancelled,
        SendSig::Exit(c) => Sig::Exit(c),
    }
}

fn to_parallel_task(rt: &Rt, task: &Val) -> Option<ParallelTask> {
    match task {
        Val::FnRef(id) => {
            let id = *id;
            Some(Box::new(move |w: &mut Rt| w.call_val(&Val::FnRef(id), &[])))
        }
        Val::Closure(c) => c.parallel.as_ref().and_then(|f| f(rt)),
        _ => None,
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

impl Rt {
    fn exec_http_fetch(&mut self, url: &str, opts: Option<&Val>) -> Res {
        let mut method = "GET".to_string();
        let mut headers: Vec<(String, String)> = Vec::new();
        let mut body: Option<Vec<u8>> = None;
        let mut auto_json_ct = false;
        let mut auto_bin_ct = false;
        let mut timeout_ms: u64 = 10_000;
        let mut ca_cert: Option<String> = None;
        let mut insecure = false;

        if let Some(opt_val) = opts {
            let get_opt = |rt_ref: &Rt, name: &str| -> Option<Val> {
                match opt_val {
                    Val::Rec(r) => {
                        let kid = rt_ref.key_index.get(name).copied()?;
                        r.borrow()
                            .iter()
                            .find(|(k, _)| *k == kid)
                            .map(|(_, v)| v.clone())
                    }
                    Val::Dict(d) => d.borrow().get(&Val::Str(Rc::from(name))).cloned(),
                    _ => None,
                }
            };

            if let Some(Val::Str(m)) = get_opt(self, "method") {
                method = m.to_ascii_uppercase();
            }
            if let Some(Val::Int(t)) = get_opt(self, "timeout_ms") {
                timeout_ms = t.max(1) as u64;
            }
            if let Some(Val::Str(ca)) = get_opt(self, "ca_cert") {
                ca_cert = Some(ca.to_string());
            }
            if let Some(Val::Bool(ins)) = get_opt(self, "insecure") {
                insecure = ins;
            }
            if let Some(hdrs) = get_opt(self, "headers") {
                match hdrs {
                    Val::Rec(r) => {
                        for (kid, v) in r.borrow().iter() {
                            if let Some(kname) = self.keys.get(*kid as usize) {
                                headers.push((kname.clone(), v.format_rt(self)));
                            }
                        }
                    }
                    Val::Dict(d) => {
                        for (k, v) in d.borrow().iter() {
                            headers.push((k.format_rt(self), v.format_rt(self)));
                        }
                    }
                    _ => {}
                }
            }
            if let Some(jval) = get_opt(self, "json")
                && !matches!(jval, Val::None)
            {
                body = Some(dump_json(&jval, self).into_bytes());
                auto_json_ct = true;
            } else if let Some(bval) = get_opt(self, "body") {
                match bval {
                    Val::None => {}
                    Val::Str(s) => body = Some(s.as_bytes().to_vec()),
                    Val::Bytes(b) => {
                        body = Some(b.borrow().clone());
                        auto_bin_ct = true;
                    }
                    other => {
                        body = Some(dump_json(&other, self).into_bytes());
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
            Err(HttpFetchErr::Cancelled) => return Err(Sig::Cancelled),
            Err(HttpFetchErr::Failed(msg)) => {
                return Err(Sig::Throw(Val::Str(Rc::from(msg))));
            }
        };

        let mut hdr_dict = OrderedDict::with_capacity(resp.headers.len());
        for (k, v) in resp.headers {
            hdr_dict.set(Val::Str(Rc::from(k)), Val::Str(Rc::from(v)));
        }
        let parsed_json = if resp.body.trim().is_empty() {
            Val::None
        } else {
            parse_json(&resp.body, self).unwrap_or(Val::None)
        };

        let k_status = self.intern_key("status");
        let k_ok = self.intern_key("ok");
        let k_headers = self.intern_key("headers");
        let k_body = self.intern_key("body");
        let k_bytes = self.intern_key("bytes");
        let k_json = self.intern_key("json");

        Ok(Val::Rec(Rc::new(RefCell::new(vec![
            (k_status, Val::Int(resp.status)),
            (k_ok, Val::Bool((200..300).contains(&resp.status))),
            (k_headers, Val::Dict(Rc::new(RefCell::new(hdr_dict)))),
            (k_body, Val::Str(Rc::from(resp.body))),
            (k_bytes, Val::Bytes(Rc::new(RefCell::new(resp.body_bytes)))),
            (k_json, parsed_json),
        ]))))
    }
}

fn parse_http_url(url: &str) -> Result<(bool, String, u16, String, String), String> {
    let (is_https, rest, default_port) = if let Some(r) = url.strip_prefix("https://") {
        #[cfg(not(any(plang_tls, feature = "plang_tls")))]
        {
            let _ = r;
            return Err(
                "https:// requires TLS (build with `--tls` / `--cargo`, or use http:// in zero-dep std mode)"
                    .to_string(),
            );
        }
        #[cfg(any(plang_tls, feature = "plang_tls"))]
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
    #[cfg(any(plang_tls, feature = "plang_tls"))]
    Tls(tls_native::TlsStream),
}

impl HttpTransport {
    fn set_read_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        match self {
            HttpTransport::Plain(s) => s.set_read_timeout(dur),
            #[cfg(any(plang_tls, feature = "plang_tls"))]
            HttpTransport::Tls(s) => s.set_read_timeout(dur),
        }
    }

    fn set_write_timeout(&self, dur: Option<Duration>) -> std::io::Result<()> {
        match self {
            HttpTransport::Plain(s) => s.set_write_timeout(dur),
            #[cfg(any(plang_tls, feature = "plang_tls"))]
            HttpTransport::Tls(s) => s.set_write_timeout(dur),
        }
    }
}

impl Read for HttpTransport {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            HttpTransport::Plain(s) => s.read(buf),
            #[cfg(any(plang_tls, feature = "plang_tls"))]
            HttpTransport::Tls(s) => s.read(buf),
        }
    }
}

impl Write for HttpTransport {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            HttpTransport::Plain(s) => s.write(buf),
            #[cfg(any(plang_tls, feature = "plang_tls"))]
            HttpTransport::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            HttpTransport::Plain(s) => s.flush(),
            #[cfg(any(plang_tls, feature = "plang_tls"))]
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
        #[cfg(any(plang_tls, feature = "plang_tls"))]
        {
            let tls = tls_native::TlsStream::connect(
                tcp,
                &host,
                req.ca_cert.as_deref(),
                req.insecure,
            )
            .map_err(HttpFetchErr::Failed)?;
            HttpTransport::Tls(tls)
        }
        #[cfg(not(any(plang_tls, feature = "plang_tls")))]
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
    let no_body =
        req.method == "HEAD" || status == 204 || status == 304 || (100..200).contains(&status);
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
fn as_byte(v: &Val) -> Result<u8, Sig> {
    match v {
        Val::Int(i) if (0..=255).contains(i) => Ok(*i as u8),
        Val::Int(i) => Err(Sig::Err(format!("byte value {i} out of range 0..=255"))),
        _ => Err(Sig::Err("expected integer byte 0..=255".to_string())),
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
    if clean.len() % 4 != 0 {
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
    if clean.len() % 2 != 0 {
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
    for chunk in padded.chunks_exact(64) {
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

fn regex_match_to_val(rt: &mut Rt, m: RegexMatch) -> Val {
    let k_text = rt.intern_key("text");
    let k_start = rt.intern_key("start");
    let k_end = rt.intern_key("end");
    let k_groups = rt.intern_key("groups");
    let groups: Vec<Val> = m
        .groups
        .into_iter()
        .map(|g| match g {
            Some(s) => Val::Str(Rc::from(s)),
            None => Val::None,
        })
        .collect();
    Val::Rec(Rc::new(RefCell::new(vec![
        (k_text, Val::Str(Rc::from(m.text))),
        (k_start, Val::Int(m.start as i64)),
        (k_end, Val::Int(m.end as i64)),
        (k_groups, Val::List(Rc::new(RefCell::new(groups)))),
    ])))
}

// =============================================================================
// Extended Stdlib: Embedded SQLite (`db.*`)
// =============================================================================

#[cfg(any(plang_sqlite, feature = "plang_sqlite"))]
fn parse_db_params(rt: &Rt, val: Option<&Val>) -> Result<DbParams, Sig> {
    let to_db_val = |v: &Val| -> Result<DbVal, Sig> {
        match v {
            Val::None => Ok(DbVal::Null),
            Val::Bool(b) => Ok(DbVal::Int(i64::from(*b))),
            Val::Int(i) => Ok(DbVal::Int(*i)),
            Val::Float(f) => Ok(DbVal::Float(*f)),
            Val::Str(s) => Ok(DbVal::Text(s.to_string())),
            Val::Bytes(b) => Ok(DbVal::Blob(b.borrow().clone())),
            other => Err(Sig::Throw(Val::Str(Rc::from(format!(
                "unsupported SQL parameter value: {}",
                other.format_rt(rt)
            ))))),
        }
    };
    match val {
        None | Some(Val::None) => Ok(DbParams::Positional(Vec::new())),
        Some(Val::List(l)) => {
            let items = l.borrow();
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                out.push(to_db_val(item)?);
            }
            Ok(DbParams::Positional(out))
        }
        Some(Val::Rec(r)) => {
            let fields = r.borrow();
            let mut out = Vec::with_capacity(fields.len());
            for (kid, v) in fields.iter() {
                if let Some(kname) = rt.keys.get(*kid as usize) {
                    out.push((kname.clone(), to_db_val(v)?));
                }
            }
            Ok(DbParams::Named(out))
        }
        Some(Val::Dict(d)) => {
            let mut out = Vec::new();
            for (k, v) in d.borrow().iter() {
                out.push((k.format_rt(rt), to_db_val(v)?));
            }
            Ok(DbParams::Named(out))
        }
        _ => Err(Sig::Throw(Val::Str(Rc::from(
            "db params must be a list, record, dict, or none",
        )))),
    }
}

fn format_val_diff(rt: &Rt, actual: &Val, expected: &Val) -> String {
    let mut diffs: Vec<String> = Vec::new();
    match (actual, expected) {
        (Val::List(a), Val::List(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            if a.len() != b.len() {
                diffs.push(format!("length mismatch: actual {} vs expected {}", a.len(), b.len()));
            }
            for i in 0..a.len().min(b.len()) {
                if !a[i].structural_eq(&b[i]) {
                    diffs.push(format!(
                        "[{i}]: actual {} != expected {}",
                        a[i].format_rt(rt),
                        b[i].format_rt(rt)
                    ));
                    if diffs.len() >= 8 {
                        diffs.push("...".to_string());
                        break;
                    }
                }
            }
        }
        (Val::Rec(a), Val::Rec(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            for (k, ev) in b.iter() {
                let kname = rt.keys.get(*k as usize).map(String::as_str).unwrap_or("?");
                match a.iter().find(|(ak, _)| ak == k) {
                    None => diffs.push(format!(".{kname}: missing in actual (expected {})", ev.format_rt(rt))),
                    Some((_, av)) if !av.structural_eq(ev) => diffs.push(format!(
                        ".{kname}: actual {} != expected {}",
                        av.format_rt(rt),
                        ev.format_rt(rt)
                    )),
                    _ => {}
                }
            }
            for (k, av) in a.iter() {
                if !b.iter().any(|(bk, _)| bk == k) {
                    let kname = rt.keys.get(*k as usize).map(String::as_str).unwrap_or("?");
                    diffs.push(format!(".{kname}: unexpected extra field = {}", av.format_rt(rt)));
                }
            }
        }
        (Val::Dict(a), Val::Dict(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            for (k, ev) in b.iter() {
                let ks = k.format_rt(rt);
                match a.get(k) {
                    None => diffs.push(format!("[{ks}]: missing in actual (expected {})", ev.format_rt(rt))),
                    Some(av) if !av.structural_eq(ev) => diffs.push(format!(
                        "[{ks}]: actual {} != expected {}",
                        av.format_rt(rt),
                        ev.format_rt(rt)
                    )),
                    _ => {}
                }
            }
            for (k, av) in a.iter() {
                if !b.contains_key(k) {
                    diffs.push(format!("[{}]: unexpected extra key = {}", k.format_rt(rt), av.format_rt(rt)));
                }
            }
        }
        (Val::Set(a), Val::Set(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            for item in b.iter() {
                if !a.contains(item) {
                    diffs.push(format!("missing element: {}", item.format_rt(rt)));
                }
            }
            for item in a.iter() {
                if !b.contains(item) {
                    diffs.push(format!("unexpected element: {}", item.format_rt(rt)));
                }
            }
        }
        (Val::Bytes(a), Val::Bytes(b)) => {
            let a = a.borrow();
            let b = b.borrow();
            if a.len() != b.len() {
                diffs.push(format!("bytes length mismatch: actual {} vs expected {}", a.len(), b.len()));
            }
            for i in 0..a.len().min(b.len()) {
                if a[i] != b[i] {
                    diffs.push(format!("byte[{i}]: actual 0x{:02x} ({}) != expected 0x{:02x} ({})", a[i], a[i], b[i], b[i]));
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
        actual.format_rt(rt),
        expected.format_rt(rt)
    );
    if !diffs.is_empty() {
        msg.push_str("\n  diff:\n    ");
        msg.push_str(&diffs.join("\n    "));
    }
    msg
}

fn rt_ext_intrinsic(rt: &mut Rt, name: &str, args: &[Val]) -> Res {
    match name {
        "assert" => {
            let cond = args.first().ok_or_else(|| {
                Sig::Throw(Val::Str(Rc::from("assert expects (cond, [msg])")))
            })?;
            if cond.is_truthy() {
                return Ok(Val::None);
            }
            let detail = match args.get(1) {
                Some(m) => format!("assertion failed: {}", m.format_rt(rt)),
                None => format!("assertion failed: expected truthy value, got {}", cond.format_rt(rt)),
            };
            return Err(Sig::Throw(Val::Str(Rc::from(detail))));
        }
        "assert_eq" => {
            let (Some(actual), Some(expected)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "assert_eq expects (actual, expected, [msg])",
                ))));
            };
            if actual.structural_eq(expected) {
                return Ok(Val::None);
            }
            let mut detail = format_val_diff(rt, actual, expected);
            if let Some(m) = args.get(2) {
                detail = format!("{}: {detail}", m.format_rt(rt));
            }
            return Err(Sig::Throw(Val::Str(Rc::from(detail))));
        }
        "assert_neq" => {
            let (Some(actual), Some(unexpected)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "assert_neq expects (actual, unexpected, [msg])",
                ))));
            };
            if !actual.structural_eq(unexpected) {
                return Ok(Val::None);
            }
            let mut detail = format!(
                "assertion failed: values should not be equal\n  value: {}",
                actual.format_rt(rt)
            );
            if let Some(m) = args.get(2) {
                detail = format!("{}: {detail}", m.format_rt(rt));
            }
            return Err(Sig::Throw(Val::Str(Rc::from(detail))));
        }
        "bytes.extend" => {
            let (Some(Val::Bytes(dst)), Some(src)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "bytes.extend expects (dst: bytes, src: bytes | str | list<int>)",
                ))));
            };
            match src {
                Val::Bytes(s) => {
                    if Rc::ptr_eq(dst, s) {
                        let mut d = dst.borrow_mut();
                        let n = d.len();
                        d.extend_from_within(0..n);
                    } else {
                        dst.borrow_mut().extend_from_slice(&s.borrow());
                    }
                    return Ok(Val::None);
                }
                Val::Str(s) => {
                    dst.borrow_mut().extend_from_slice(s.as_bytes());
                    return Ok(Val::None);
                }
                Val::List(l) => {
                    let items = l.borrow();
                    let mut tmp = Vec::with_capacity(items.len());
                    for item in items.iter() {
                        tmp.push(as_byte(item)?);
                    }
                    dst.borrow_mut().extend_from_slice(&tmp);
                    return Ok(Val::None);
                }
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "bytes.extend expects src to be bytes, str, or list<int>",
                    ))));
                }
            }
        }
        "bytes.index_from" => {
            let (Some(Val::Bytes(hay)), Some(needle), Some(off_val)) =
                (args.first(), args.get(1), args.get(2))
            else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "bytes.index_from expects (hay: bytes, needle: bytes | str | int, offset: int)",
                ))));
            };
            let off = as_i64(off_val)?;
            let start = if off < 0 { 0usize } else { off as usize };
            match needle {
                Val::Bytes(sub) => {
                    if Rc::ptr_eq(hay, sub) {
                        let h = hay.borrow();
                        if start > h.len() {
                            return Ok(Val::None);
                        }
                        return Ok(if start == 0 || h.is_empty() {
                            Val::Int(start as i64)
                        } else {
                            Val::None
                        });
                    }
                    let h = hay.borrow();
                    if start > h.len() {
                        return Ok(Val::None);
                    }
                    let n = sub.borrow();
                    if n.is_empty() {
                        return Ok(Val::Int(start as i64));
                    }
                    return Ok(h[start..]
                        .windows(n.len())
                        .position(|w| w == n.as_slice())
                        .map(|rel| Val::Int((start + rel) as i64))
                        .unwrap_or(Val::None));
                }
                Val::Str(s) => {
                    let h = hay.borrow();
                    if start > h.len() {
                        return Ok(Val::None);
                    }
                    let n = s.as_bytes();
                    if n.is_empty() {
                        return Ok(Val::Int(start as i64));
                    }
                    return Ok(h[start..]
                        .windows(n.len())
                        .position(|w| w == n)
                        .map(|rel| Val::Int((start + rel) as i64))
                        .unwrap_or(Val::None));
                }
                Val::Int(v) => {
                    if !(0..=255).contains(v) {
                        return Ok(Val::None);
                    }
                    let h = hay.borrow();
                    if start >= h.len() {
                        return Ok(Val::None);
                    }
                    return Ok(h[start..]
                        .iter()
                        .position(|&b| b == *v as u8)
                        .map(|rel| Val::Int((start + rel) as i64))
                        .unwrap_or(Val::None));
                }
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "bytes.index_from expects needle to be bytes, str, or int",
                    ))));
                }
            }
        }
        "bytes.fill" => {
            let (Some(Val::Bytes(buf)), Some(val)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "bytes.fill expects (buf: bytes, val: int)",
                ))));
            };
            let b = as_byte(val)?;
            buf.borrow_mut().fill(b);
            return Ok(Val::None);
        }
        "bytes.copy_into" => {
            let (
                Some(Val::Bytes(dst)),
                Some(dst_off_v),
                Some(Val::Bytes(src)),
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
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "bytes.copy_into expects (dst: bytes, dst_off: int, src: bytes, src_off: int, len: int)",
                ))));
            };
            let dst_off = as_i64(dst_off_v)?;
            let src_off = as_i64(src_off_v)?;
            let count = as_i64(len_v)?;
            if dst_off < 0 || src_off < 0 || count < 0 {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "bytes.copy_into offsets and length must be non-negative",
                ))));
            }
            let doff = dst_off as usize;
            let soff = src_off as usize;
            let cnt = count as usize;
            let Some(dend) = doff.checked_add(cnt) else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "bytes.copy_into destination range overflow",
                ))));
            };
            let Some(send) = soff.checked_add(cnt) else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "bytes.copy_into source range overflow",
                ))));
            };
            if Rc::ptr_eq(dst, src) {
                let mut d = dst.borrow_mut();
                if dend > d.len() || send > d.len() {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "bytes.copy_into range out of bounds",
                    ))));
                }
                d.copy_within(soff..send, doff);
            } else {
                let mut d = dst.borrow_mut();
                let s = src.borrow();
                if dend > d.len() || send > s.len() {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "bytes.copy_into range out of bounds",
                    ))));
                }
                d[doff..dend].copy_from_slice(&s[soff..send]);
            }
            return Ok(Val::None);
        }
        "bytes.u16_be" | "bytes.u16_le" => {
            let (Some(Val::Bytes(buf)), Some(off_v)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(format!(
                    "{name} expects (buf: bytes, off: int)"
                )))));
            };
            let off = as_i64(off_v)?;
            let b = buf.borrow();
            if off < 0 || (off as usize).checked_add(2).is_none_or(|e| e > b.len()) {
                return Err(Sig::Throw(Val::Str(Rc::from(format!(
                    "{name}: offset {off} out of bounds for length {}",
                    b.len()
                )))));
            }
            let i = off as usize;
            let raw = [b[i], b[i + 1]];
            let val = if name == "bytes.u16_be" {
                u16::from_be_bytes(raw)
            } else {
                u16::from_le_bytes(raw)
            };
            return Ok(Val::Int(val as i64));
        }
        "bytes.u32_be" | "bytes.u32_le" => {
            let (Some(Val::Bytes(buf)), Some(off_v)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(format!(
                    "{name} expects (buf: bytes, off: int)"
                )))));
            };
            let off = as_i64(off_v)?;
            let b = buf.borrow();
            if off < 0 || (off as usize).checked_add(4).is_none_or(|e| e > b.len()) {
                return Err(Sig::Throw(Val::Str(Rc::from(format!(
                    "{name}: offset {off} out of bounds for length {}",
                    b.len()
                )))));
            }
            let i = off as usize;
            let raw = [b[i], b[i + 1], b[i + 2], b[i + 3]];
            let val = if name == "bytes.u32_be" {
                u32::from_be_bytes(raw)
            } else {
                u32::from_le_bytes(raw)
            };
            return Ok(Val::Int(val as i64));
        }
        "bytes.push_u16_be" | "bytes.push_u16_le" => {
            let (Some(Val::Bytes(dst)), Some(val_v)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(format!(
                    "{name} expects (dst: bytes, val: int)"
                )))));
            };
            let v = as_i64(val_v)? as u16;
            let enc = if name == "bytes.push_u16_be" {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            };
            dst.borrow_mut().extend_from_slice(&enc);
            return Ok(Val::None);
        }
        "bytes.push_u32_be" | "bytes.push_u32_le" => {
            let (Some(Val::Bytes(dst)), Some(val_v)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(format!(
                    "{name} expects (dst: bytes, val: int)"
                )))));
            };
            let v = as_i64(val_v)? as u32;
            let enc = if name == "bytes.push_u32_be" {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            };
            dst.borrow_mut().extend_from_slice(&enc);
            return Ok(Val::None);
        }
        "list.fill" => {
            let (Some(n_v), Some(val)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "list.fill expects (n: int, val: any)",
                ))));
            };
            let n = as_i64(n_v)?;
            if n < 0 {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "list.fill length must be non-negative",
                ))));
            }
            return Ok(Val::List(Rc::new(RefCell::new(vec![
                val.clone();
                n as usize
            ]))));
        }
        "ushr" => {
            let (Some(x_v), Some(s_v)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "ushr expects (x: int, shift: int)",
                ))));
            };
            let x = as_i64(x_v)?;
            let shift = as_i64(s_v)?;
            return Ok(Val::Int(((x as u64).wrapping_shr(shift as u32)) as i64));
        }
        "crypto.crc32" | "crypto.adler32" => {
            let bytes_vec = match args.first() {
                Some(Val::Bytes(b)) => b.borrow().clone(),
                Some(Val::Str(s)) => s.as_bytes().to_vec(),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(format!(
                        "{name} expects (data: bytes | str)"
                    )))));
                }
            };
            let sum = if name == "crypto.crc32" {
                codec_native::crc32(&bytes_vec)
            } else {
                codec_native::adler32(&bytes_vec)
            };
            return Ok(Val::Int(sum as i64));
        }
        "zlib.compress" | "zlib.deflate" | "zlib.gzip" => {
            let bytes_vec = match args.first() {
                Some(Val::Bytes(b)) => b.borrow().clone(),
                Some(Val::Str(s)) => s.as_bytes().to_vec(),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(format!(
                        "{name} expects (data: bytes | str [, level: int])"
                    )))));
                }
            };
            let level = match args.get(1) {
                None | Some(Val::None) => 6u8,
                Some(v) => {
                    let lv = as_i64(v)?;
                    if !(0..=9).contains(&lv) {
                        return Err(Sig::Throw(Val::Str(Rc::from(format!(
                            "{name}: compression level must be 0..=9, got {lv}"
                        )))));
                    }
                    lv as u8
                }
            };
            let out = match name {
                "zlib.compress" => codec_native::zlib_compress(&bytes_vec, level),
                "zlib.deflate" => codec_native::deflate_raw(&bytes_vec, level),
                _ => codec_native::gzip_compress(&bytes_vec, level),
            };
            return Ok(Val::Bytes(Rc::new(RefCell::new(out))));
        }
        "zlib.decompress" | "zlib.inflate" | "zlib.gunzip" => {
            let bytes_vec = match args.first() {
                Some(Val::Bytes(b)) => b.borrow().clone(),
                Some(Val::Str(s)) => s.as_bytes().to_vec(),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(format!(
                        "{name} expects (data: bytes)"
                    )))));
                }
            };
            let res = match name {
                "zlib.decompress" => codec_native::zlib_decompress(&bytes_vec),
                "zlib.inflate" => codec_native::inflate_raw(&bytes_vec),
                _ => codec_native::gzip_decompress(&bytes_vec),
            };
            return match res {
                Ok(out) => Ok(Val::Bytes(Rc::new(RefCell::new(out)))),
                Err(e) => Err(Sig::Throw(Val::Str(Rc::from(format!("{name}: {e}"))))),
            };
        }
        "url.parse_query" => {
            let qs = match args.first() {
                Some(Val::Str(s)) => s.to_string(),
                Some(Val::None) | None => String::new(),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "url.parse_query expects (qs: str)",
                    ))));
                }
            };
            let pairs = codec_native::parse_query_pairs(&qs);
            let mut d = OrderedDict::with_capacity(pairs.len());
            for (k, v) in pairs {
                d.set(Val::Str(Rc::from(k)), Val::Str(Rc::from(v)));
            }
            return Ok(Val::Dict(Rc::new(RefCell::new(d))));
        }
        "http.parse_multipart" => {
            let (Some(Val::Str(ct)), Some(body_v)) = (args.first(), args.get(1)) else {
                return Err(Sig::Throw(Val::Str(Rc::from(
                    "http.parse_multipart expects (content_type: str, body: bytes | str)",
                ))));
            };
            let ct_s = ct.to_string();
            let body_bytes = match body_v {
                Val::Bytes(b) => b.borrow().clone(),
                Val::Str(s) => s.as_bytes().to_vec(),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "http.parse_multipart expects body to be bytes or str",
                    ))));
                }
            };
            let parts = codec_native::parse_multipart(&ct_s, &body_bytes)
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(format!("http.parse_multipart: {e}")))))?;
            return Ok(rt.build_multipart_value(parts));
        }
        "http.start" => {
            let (host, port_i) = match args {
                [Val::Int(p)] => ("127.0.0.1".to_string(), *p),
                [Val::Str(h), Val::Int(p)] => (h.to_string(), *p),
                [_, Val::Int(p)] => ("127.0.0.1".to_string(), *p),
                [_, Val::Str(h), Val::Int(p)] => (h.to_string(), *p),
                _ => {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "http.start expects (port) or (host, port)",
                    ))));
                }
            };
            let port = u16::try_from(port_i).map_err(|_| {
                Sig::Throw(Val::Str(Rc::from(format!("http.start: invalid port {port_i}"))))
            })?;
            return rt
                .start_http_server(&host, port)
                .map_err(|e| Sig::Throw(Val::Str(Rc::from(e))));
        }
        "http.close" => {
            if let Some(Val::Rec(r)) = args.first() {
                let k_close = rt.intern_key("close");
                let close_fn = r
                    .borrow()
                    .iter()
                    .find(|(k, _)| *k == k_close)
                    .map(|(_, v)| v.clone());
                if let Some(f) = close_fn {
                    return rt.call_val(&f, &[]);
                }
            } else if let Some(f @ Val::Closure(_)) = args.first() {
                return rt.call_val(f, &[]);
            }
            return Err(Sig::Throw(Val::Str(Rc::from(
                "http.close expects a server handle returned by http.start",
            ))));
        }
        _ => {}
    }

    #[cfg(any(plang_sqlite, feature = "plang_sqlite"))]
    {
        match name {
            "db.open" => {
                let path = as_str(args.first())?;
                SharedDb::open(path)
                    .map(Val::Db)
                    .map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))
            }
            "db.exec" => {
                let Some(Val::Db(db)) = args.first() else {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "db.exec expects (db, sql, params?)",
                    ))));
                };
                let sql = as_str(args.get(1))?;
                let params = parse_db_params(rt, args.get(2))?;
                db.exec(sql, &params)
                    .map(Val::Int)
                    .map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))
            }
            "db.query" => {
                let Some(Val::Db(db)) = args.first() else {
                    return Err(Sig::Throw(Val::Str(Rc::from(
                        "db.query expects (db, sql, params?)",
                    ))));
                };
                let sql = as_str(args.get(1))?;
                let params = parse_db_params(rt, args.get(2))?;
                let rows = db
                    .query(sql, &params)
                    .map_err(|e| Sig::Throw(Val::Str(Rc::from(e))))?;
                let mut out = Vec::with_capacity(rows.len());
                for row in rows {
                    let mut fields = Vec::with_capacity(row.len());
                    for (col, v) in row {
                        let kid = rt.intern_key(&col);
                        let val = match v {
                            DbVal::Null => Val::None,
                            DbVal::Int(i) => Val::Int(i),
                            DbVal::Float(f) => Val::Float(f),
                            DbVal::Text(s) => Val::Str(Rc::from(s)),
                            DbVal::Blob(b) => Val::Bytes(Rc::new(RefCell::new(b))),
                        };
                        fields.push((kid, val));
                    }
                    out.push(Val::Rec(Rc::new(RefCell::new(fields))));
                }
                Ok(Val::List(Rc::new(RefCell::new(out))))
            }
            "db.close" => {
                if let Some(Val::Db(db)) = args.first() {
                    db.close();
                    Ok(Val::None)
                } else {
                    Err(Sig::Throw(Val::Str(Rc::from(
                        "db.close expects a db handle",
                    ))))
                }
            }
            _ => Err(Sig::Err(format!("unknown extended intrinsic `{name}`"))),
        }
    }
    #[cfg(not(any(plang_sqlite, feature = "plang_sqlite")))]
    {
        let _ = (rt, args);
        Err(Sig::Throw(Val::Str(Rc::from(format!(
            "`{name}` requires SQLite support (build with `--sqlite` or `--cargo`)"
        )))))
    }
}

// =============================================================================
// Typed Marshaling Helpers for Tier 3 AOT `extern fn` Rust Crate Calls
// =============================================================================

fn ext_to_i64(v: &Val) -> Result<i64, Sig> {
    match v {
        Val::Int(i) => Ok(*i),
        Val::Bool(b) => Ok(i64::from(*b)),
        _ => Err(Sig::Throw(Val::Str(Rc::from(
            "extern arg type mismatch: expected int",
        )))),
    }
}

fn ext_to_f64(v: &Val) -> Result<f64, Sig> {
    match v {
        Val::Float(f) => Ok(*f),
        Val::Int(i) => Ok(*i as f64),
        _ => Err(Sig::Throw(Val::Str(Rc::from(
            "extern arg type mismatch: expected flt",
        )))),
    }
}

fn ext_to_bool(v: &Val) -> Result<bool, Sig> {
    Ok(v.is_truthy())
}

fn ext_to_str(v: &Val) -> Result<&str, Sig> {
    match v {
        Val::Str(s) => Ok(s.as_ref()),
        _ => Err(Sig::Throw(Val::Str(Rc::from(
            "extern arg type mismatch: expected str",
        )))),
    }
}

fn ext_to_bytes(v: &Val) -> Result<Vec<u8>, Sig> {
    match v {
        Val::Bytes(b) => Ok(b.borrow().clone()),
        Val::Str(s) => Ok(s.as_bytes().to_vec()),
        _ => Err(Sig::Throw(Val::Str(Rc::from(
            "extern arg type mismatch: expected bytes",
        )))),
    }
}

fn ext_to_list_i64(v: &Val) -> Result<Vec<i64>, Sig> {
    let Val::List(l) = v else {
        return Err(Sig::Throw(Val::Str(Rc::from(
            "extern arg type mismatch: expected list<int>",
        ))));
    };
    let borrow = l.borrow();
    let mut out = Vec::with_capacity(borrow.len());
    for item in borrow.iter() {
        out.push(ext_to_i64(item)?);
    }
    Ok(out)
}

fn ext_to_list_f64(v: &Val) -> Result<Vec<f64>, Sig> {
    let Val::List(l) = v else {
        return Err(Sig::Throw(Val::Str(Rc::from(
            "extern arg type mismatch: expected list<flt>",
        ))));
    };
    let borrow = l.borrow();
    let mut out = Vec::with_capacity(borrow.len());
    for item in borrow.iter() {
        out.push(ext_to_f64(item)?);
    }
    Ok(out)
}

fn ext_to_list_str(rt: &Rt, v: &Val) -> Result<Vec<String>, Sig> {
    let Val::List(l) = v else {
        return Err(Sig::Throw(Val::Str(Rc::from(
            "extern arg type mismatch: expected list<str>",
        ))));
    };
    let borrow = l.borrow();
    Ok(borrow.iter().map(|item| item.format_rt(rt)).collect())
}

fn ext_to_rec_map(rt: &Rt, v: &Val) -> Result<BTreeMap<String, String>, Sig> {
    let Val::Rec(r) = v else {
        return Err(Sig::Throw(Val::Str(Rc::from(
            "extern arg type mismatch: expected rec",
        ))));
    };
    let mut map = BTreeMap::new();
    for (kid, val) in r.borrow().iter() {
        if let Some(kname) = rt.keys.get(*kid as usize) {
            map.insert(kname.clone(), val.format_rt(rt));
        }
    }
    Ok(map)
}

fn ext_to_dict_str(rt: &Rt, v: &Val) -> Result<HashMap<String, String>, Sig> {
    let mut map = HashMap::new();
    match v {
        Val::Dict(d) => {
            for (k, val) in d.borrow().iter() {
                map.insert(k.format_rt(rt), val.format_rt(rt));
            }
        }
        Val::Rec(r) => {
            for (kid, val) in r.borrow().iter() {
                if let Some(kname) = rt.keys.get(*kid as usize) {
                    map.insert(kname.clone(), val.format_rt(rt));
                }
            }
        }
        _ => {
            return Err(Sig::Throw(Val::Str(Rc::from(
                "extern arg type mismatch: expected dict",
            ))));
        }
    }
    Ok(map)
}

fn ext_to_dict_i64(rt: &Rt, v: &Val) -> Result<HashMap<String, i64>, Sig> {
    let mut map = HashMap::new();
    match v {
        Val::Dict(d) => {
            for (k, val) in d.borrow().iter() {
                map.insert(k.format_rt(rt), ext_to_i64(val)?);
            }
        }
        Val::Rec(r) => {
            for (kid, val) in r.borrow().iter() {
                if let Some(kname) = rt.keys.get(*kid as usize) {
                    map.insert(kname.clone(), ext_to_i64(val)?);
                }
            }
        }
        _ => {
            return Err(Sig::Throw(Val::Str(Rc::from(
                "extern arg type mismatch: expected dict<int>",
            ))));
        }
    }
    Ok(map)
}

fn ext_to_dict_f64(rt: &Rt, v: &Val) -> Result<HashMap<String, f64>, Sig> {
    let mut map = HashMap::new();
    match v {
        Val::Dict(d) => {
            for (k, val) in d.borrow().iter() {
                map.insert(k.format_rt(rt), ext_to_f64(val)?);
            }
        }
        Val::Rec(r) => {
            for (kid, val) in r.borrow().iter() {
                if let Some(kname) = rt.keys.get(*kid as usize) {
                    map.insert(kname.clone(), ext_to_f64(val)?);
                }
            }
        }
        _ => {
            return Err(Sig::Throw(Val::Str(Rc::from(
                "extern arg type mismatch: expected dict<flt>",
            ))));
        }
    }
    Ok(map)
}

fn ext_from_list_i64(xs: Vec<i64>) -> Val {
    Val::List(Rc::new(RefCell::new(
        xs.into_iter().map(Val::Int).collect(),
    )))
}

fn ext_from_list_f64(xs: Vec<f64>) -> Val {
    Val::List(Rc::new(RefCell::new(
        xs.into_iter().map(Val::Float).collect(),
    )))
}

fn ext_from_list_str(xs: Vec<String>) -> Val {
    Val::List(Rc::new(RefCell::new(
        xs.into_iter().map(|s| Val::Str(Rc::from(s))).collect(),
    )))
}

fn ext_from_rec_map(rt: &mut Rt, map: BTreeMap<String, String>) -> Val {
    let mut fields = Vec::with_capacity(map.len());
    for (k, v) in map {
        let kid = rt.intern_key(&k);
        fields.push((kid, Val::Str(Rc::from(v))));
    }
    Val::Rec(Rc::new(RefCell::new(fields)))
}

fn ext_from_dict_str(map: HashMap<String, String>) -> Val {
    let mut entries: Vec<(String, String)> = map.into_iter().collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut d = OrderedDict::with_capacity(entries.len());
    for (k, v) in entries {
        d.set(Val::Str(Rc::from(k)), Val::Str(Rc::from(v)));
    }
    Val::Dict(Rc::new(RefCell::new(d)))
}

fn ext_from_dict_i64(map: HashMap<String, i64>) -> Val {
    let mut entries: Vec<(String, i64)> = map.into_iter().collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut d = OrderedDict::with_capacity(entries.len());
    for (k, v) in entries {
        d.set(Val::Str(Rc::from(k)), Val::Int(v));
    }
    Val::Dict(Rc::new(RefCell::new(d)))
}

fn ext_from_dict_f64(map: HashMap<String, f64>) -> Val {
    let mut entries: Vec<(String, f64)> = map.into_iter().collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut d = OrderedDict::with_capacity(entries.len());
    for (k, v) in entries {
        d.set(Val::Str(Rc::from(k)), Val::Float(v));
    }
    Val::Dict(Rc::new(RefCell::new(d)))
}


