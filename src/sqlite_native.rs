//! Native embedded SQLite 3 wrapper (`db.*`, `T:15` = `db`) for VM (`--features sqlite`) and AOT (`--sqlite`).
//! Zero external Rust crate dependencies; links system `libsqlite3` only when explicitly enabled.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fmt;
use std::ptr;
use std::sync::{Arc, Mutex};

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;

const SQLITE_INTEGER: c_int = 1;
const SQLITE_FLOAT: c_int = 2;
const SQLITE_TEXT: c_int = 3;
const SQLITE_BLOB: c_int = 4;
const SQLITE_NULL: c_int = 5;

const SQLITE_TRANSIENT: isize = -1;

#[link(name = "sqlite3")]
unsafe extern "C" {
    fn sqlite3_open(filename: *const c_char, pp_db: *mut *mut c_void) -> c_int;
    fn sqlite3_close_v2(db: *mut c_void) -> c_int;
    fn sqlite3_busy_timeout(db: *mut c_void, ms: c_int) -> c_int;
    fn sqlite3_prepare_v2(
        db: *mut c_void,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut c_void,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_step(stmt: *mut c_void) -> c_int;
    fn sqlite3_finalize(stmt: *mut c_void) -> c_int;
    fn sqlite3_changes(db: *mut c_void) -> c_int;
    fn sqlite3_errmsg(db: *mut c_void) -> *const c_char;
    fn sqlite3_column_count(stmt: *mut c_void) -> c_int;
    fn sqlite3_column_name(stmt: *mut c_void, i_col: c_int) -> *const c_char;
    fn sqlite3_column_type(stmt: *mut c_void, i_col: c_int) -> c_int;
    fn sqlite3_column_int64(stmt: *mut c_void, i_col: c_int) -> i64;
    fn sqlite3_column_double(stmt: *mut c_void, i_col: c_int) -> f64;
    fn sqlite3_column_text(stmt: *mut c_void, i_col: c_int) -> *const u8;
    fn sqlite3_column_blob(stmt: *mut c_void, i_col: c_int) -> *const c_void;
    fn sqlite3_column_bytes(stmt: *mut c_void, i_col: c_int) -> c_int;
    fn sqlite3_bind_null(stmt: *mut c_void, idx: c_int) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut c_void, idx: c_int, val: i64) -> c_int;
    fn sqlite3_bind_double(stmt: *mut c_void, idx: c_int, val: f64) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut c_void,
        idx: c_int,
        val: *const c_char,
        len: c_int,
        destr: isize,
    ) -> c_int;
    fn sqlite3_bind_blob(
        stmt: *mut c_void,
        idx: c_int,
        val: *const c_void,
        len: c_int,
        destr: isize,
    ) -> c_int;
    fn sqlite3_bind_parameter_index(stmt: *mut c_void, z_name: *const c_char) -> c_int;
}

#[derive(Debug, Clone)]
pub enum DbVal {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Blob(Vec<u8>),
}

#[derive(Debug, Clone)]
pub enum DbParams {
    Positional(Vec<DbVal>),
    Named(Vec<(String, DbVal)>),
}

struct SqliteConn {
    raw: *mut c_void,
}

// Access to `SqliteConn` is serialized by `Mutex` in `SharedDb` and SQLite defaults to serialized mode.
unsafe impl Send for SqliteConn {}

impl Drop for SqliteConn {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = sqlite3_close_v2(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

struct StmtGuard(*mut c_void);

impl Drop for StmtGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = sqlite3_finalize(self.0);
            }
            self.0 = ptr::null_mut();
        }
    }
}

fn last_errmsg(db: *mut c_void) -> String {
    if db.is_null() {
        return "unknown sqlite3 error".to_string();
    }
    unsafe {
        let p = sqlite3_errmsg(db);
        if p.is_null() {
            "unknown sqlite3 error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

fn bind_val(db: *mut c_void, stmt: *mut c_void, idx: c_int, val: &DbVal) -> Result<(), String> {
    let rc = match val {
        DbVal::Null => unsafe { sqlite3_bind_null(stmt, idx) },
        DbVal::Int(i) => unsafe { sqlite3_bind_int64(stmt, idx, *i) },
        DbVal::Float(f) => unsafe { sqlite3_bind_double(stmt, idx, *f) },
        DbVal::Text(s) => unsafe {
            let ptr = if s.is_empty() {
                c"".as_ptr()
            } else {
                s.as_ptr() as *const c_char
            };
            sqlite3_bind_text(stmt, idx, ptr, s.len() as c_int, SQLITE_TRANSIENT)
        },
        DbVal::Blob(b) => unsafe {
            let ptr = if b.is_empty() {
                ptr::null()
            } else {
                b.as_ptr() as *const c_void
            };
            sqlite3_bind_blob(stmt, idx, ptr, b.len() as c_int, SQLITE_TRANSIENT)
        },
    };
    if rc != SQLITE_OK {
        return Err(format!("sqlite bind error at param {idx}: {}", last_errmsg(db)));
    }
    Ok(())
}

fn bind_params(db: *mut c_void, stmt: *mut c_void, params: &DbParams) -> Result<(), String> {
    match params {
        DbParams::Positional(vals) => {
            for (i, val) in vals.iter().enumerate() {
                bind_val(db, stmt, (i + 1) as c_int, val)?;
            }
        }
        DbParams::Named(entries) => {
            for (name, val) in entries {
                let mut found_idx = 0;
                for prefix in [":", "@", "$", ""] {
                    let full = format!("{prefix}{name}");
                    if let Ok(cname) = CString::new(full) {
                        let idx = unsafe { sqlite3_bind_parameter_index(stmt, cname.as_ptr()) };
                        if idx > 0 {
                            found_idx = idx;
                            break;
                        }
                    }
                }
                if found_idx > 0 {
                    bind_val(db, stmt, found_idx, val)?;
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone)]
pub struct SharedDb(Arc<Mutex<Option<SqliteConn>>>);

impl fmt::Debug for SharedDb {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<db:sqlite>")
    }
}

impl SharedDb {
    pub fn open(path: &str) -> Result<Self, String> {
        let cpath = CString::new(path).map_err(|_| "db.open: path contains NUL byte".to_string())?;
        let mut raw: *mut c_void = ptr::null_mut();
        let rc = unsafe { sqlite3_open(cpath.as_ptr(), &mut raw) };
        if rc != SQLITE_OK {
            let msg = last_errmsg(raw);
            if !raw.is_null() {
                unsafe {
                    let _ = sqlite3_close_v2(raw);
                }
            }
            return Err(format!("db.open `{path}` failed: {msg}"));
        }
        unsafe {
            let _ = sqlite3_busy_timeout(raw, 5_000);
        }
        Ok(Self(Arc::new(Mutex::new(Some(SqliteConn { raw })))))
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn close(&self) {
        if let Ok(mut guard) = self.0.lock() {
            let _ = guard.take();
        }
    }

    pub fn exec(&self, sql: &str, params: &DbParams) -> Result<i64, String> {
        let guard = self
            .0
            .lock()
            .map_err(|_| "db.exec: lock poisoned".to_string())?;
        let conn = guard
            .as_ref()
            .ok_or_else(|| "db.exec: database connection is closed".to_string())?;
        let db = conn.raw;

        let csql = CString::new(sql).map_err(|_| "db.exec: SQL contains NUL byte".to_string())?;
        let mut cur: *const c_char = csql.as_ptr();
        let mut total_changes: i64 = 0;
        let mut stmt_count = 0usize;

        loop {
            let mut stmt_ptr: *mut c_void = ptr::null_mut();
            let mut tail: *const c_char = ptr::null();
            let rc = unsafe { sqlite3_prepare_v2(db, cur, -1, &mut stmt_ptr, &mut tail) };
            if rc != SQLITE_OK {
                return Err(format!("db.exec prepare failed: {}", last_errmsg(db)));
            }
            if stmt_ptr.is_null() {
                break;
            }
            let _stmt = StmtGuard(stmt_ptr);
            if stmt_count == 0 {
                bind_params(db, stmt_ptr, params)?;
            }
            stmt_count += 1;

            loop {
                let step_rc = unsafe { sqlite3_step(stmt_ptr) };
                match step_rc {
                    SQLITE_ROW => continue,
                    SQLITE_DONE => break,
                    _ => return Err(format!("db.exec step failed: {}", last_errmsg(db))),
                }
            }
            total_changes += unsafe { sqlite3_changes(db) } as i64;

            if tail.is_null() || unsafe { *tail } == 0 {
                break;
            }
            cur = tail;
        }

        Ok(total_changes)
    }

    pub fn query(&self, sql: &str, params: &DbParams) -> Result<Vec<Vec<(String, DbVal)>>, String> {
        let guard = self
            .0
            .lock()
            .map_err(|_| "db.query: lock poisoned".to_string())?;
        let conn = guard
            .as_ref()
            .ok_or_else(|| "db.query: database connection is closed".to_string())?;
        let db = conn.raw;

        let csql = CString::new(sql).map_err(|_| "db.query: SQL contains NUL byte".to_string())?;
        let mut stmt_ptr: *mut c_void = ptr::null_mut();
        let rc = unsafe { sqlite3_prepare_v2(db, csql.as_ptr(), -1, &mut stmt_ptr, ptr::null_mut()) };
        if rc != SQLITE_OK {
            return Err(format!("db.query prepare failed: {}", last_errmsg(db)));
        }
        if stmt_ptr.is_null() {
            return Ok(Vec::new());
        }
        let _stmt = StmtGuard(stmt_ptr);
        bind_params(db, stmt_ptr, params)?;

        let col_count = unsafe { sqlite3_column_count(stmt_ptr) };
        let mut col_names = Vec::with_capacity(col_count as usize);
        for c in 0..col_count {
            let name = unsafe {
                let p = sqlite3_column_name(stmt_ptr, c);
                if p.is_null() {
                    format!("col_{c}")
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            col_names.push(name);
        }

        let mut rows = Vec::new();
        loop {
            let step_rc = unsafe { sqlite3_step(stmt_ptr) };
            match step_rc {
                SQLITE_ROW => {
                    let mut row = Vec::with_capacity(col_count as usize);
                    for c in 0..col_count {
                        let ty = unsafe { sqlite3_column_type(stmt_ptr, c) };
                        let val = match ty {
                            SQLITE_INTEGER => DbVal::Int(unsafe { sqlite3_column_int64(stmt_ptr, c) }),
                            SQLITE_FLOAT => DbVal::Float(unsafe { sqlite3_column_double(stmt_ptr, c) }),
                            SQLITE_TEXT => unsafe {
                                let ptr = sqlite3_column_text(stmt_ptr, c);
                                let len = sqlite3_column_bytes(stmt_ptr, c).max(0) as usize;
                                if ptr.is_null() || len == 0 {
                                    DbVal::Text(String::new())
                                } else {
                                    let slice = std::slice::from_raw_parts(ptr, len);
                                    DbVal::Text(String::from_utf8_lossy(slice).into_owned())
                                }
                            },
                            SQLITE_BLOB => unsafe {
                                let ptr = sqlite3_column_blob(stmt_ptr, c) as *const u8;
                                let len = sqlite3_column_bytes(stmt_ptr, c).max(0) as usize;
                                if ptr.is_null() || len == 0 {
                                    DbVal::Blob(Vec::new())
                                } else {
                                    let slice = std::slice::from_raw_parts(ptr, len);
                                    DbVal::Blob(slice.to_vec())
                                }
                            },
                            SQLITE_NULL | _ => DbVal::Null,
                        };
                        row.push((col_names[c as usize].clone(), val));
                    }
                    rows.push(row);
                }
                SQLITE_DONE => break,
                _ => return Err(format!("db.query step failed: {}", last_errmsg(db))),
            }
        }
        Ok(rows)
    }
}
