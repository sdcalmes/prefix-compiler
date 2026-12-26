//! Native HTTPS/TLS client (and loopback test server) wrapper over system OpenSSL 3 (`libssl` + `libcrypto`).
//! Zero external Rust crate dependencies; linked only when `--features tls` (VM) or `--tls` (AOT) is enabled.

use std::ffi::{CStr, CString, c_char, c_int, c_long, c_ulong, c_void};
use std::io::{self, ErrorKind, Read, Write};
use std::net::{IpAddr, TcpStream};
use std::os::unix::io::AsRawFd;
use std::ptr;
use std::time::Duration;

const SSL_VERIFY_NONE: c_int = 0x00;
const SSL_VERIFY_PEER: c_int = 0x01;
const SSL_ERROR_WANT_READ: c_int = 2;
const SSL_ERROR_WANT_WRITE: c_int = 3;
const SSL_ERROR_ZERO_RETURN: c_int = 6;
const SSL_CTRL_SET_TLSEXT_HOSTNAME: c_int = 55;
const TLSEXT_NAMETYPE_HOST_NAME: c_long = 0;
const SSL_FILETYPE_PEM: c_int = 1;

#[link(name = "ssl")]
#[link(name = "crypto")]
unsafe extern "C" {
    fn TLS_client_method() -> *const c_void;
    fn TLS_server_method() -> *const c_void;
    fn SSL_CTX_new(method: *const c_void) -> *mut c_void;
    fn SSL_CTX_free(ctx: *mut c_void);
    fn SSL_CTX_set_default_verify_paths(ctx: *mut c_void) -> c_int;
    fn SSL_CTX_load_verify_locations(
        ctx: *mut c_void,
        ca_file: *const c_char,
        ca_path: *const c_char,
    ) -> c_int;
    fn SSL_CTX_set_verify(ctx: *mut c_void, mode: c_int, cb: *const c_void);
    fn SSL_CTX_use_certificate_file(
        ctx: *mut c_void,
        file: *const c_char,
        ty: c_int,
    ) -> c_int;
    fn SSL_CTX_use_PrivateKey_file(
        ctx: *mut c_void,
        file: *const c_char,
        ty: c_int,
    ) -> c_int;
    fn SSL_new(ctx: *mut c_void) -> *mut c_void;
    fn SSL_free(ssl: *mut c_void);
    fn SSL_set_fd(ssl: *mut c_void, fd: c_int) -> c_int;
    fn SSL_ctrl(ssl: *mut c_void, cmd: c_int, larg: c_long, parg: *mut c_void) -> c_long;
    fn SSL_set1_host(ssl: *mut c_void, hostname: *const c_char) -> c_int;
    fn SSL_get0_param(ssl: *mut c_void) -> *mut c_void;
    fn X509_VERIFY_PARAM_set1_ip_asc(param: *mut c_void, ipasc: *const c_char) -> c_int;
    fn SSL_connect(ssl: *mut c_void) -> c_int;
    fn SSL_accept(ssl: *mut c_void) -> c_int;
    fn SSL_read(ssl: *mut c_void, buf: *mut c_void, num: c_int) -> c_int;
    fn SSL_write(ssl: *mut c_void, buf: *const c_void, num: c_int) -> c_int;
    fn SSL_shutdown(ssl: *mut c_void) -> c_int;
    fn SSL_get_error(ssl: *const c_void, ret: c_int) -> c_int;
    fn ERR_get_error() -> c_ulong;
    fn ERR_error_string_n(e: c_ulong, buf: *mut c_char, len: usize);
}

fn openssl_last_error() -> String {
    let mut errs = Vec::new();
    loop {
        let code = unsafe { ERR_get_error() };
        if code == 0 {
            break;
        }
        let mut buf = [0i8; 256];
        unsafe {
            ERR_error_string_n(code, buf.as_mut_ptr() as *mut c_char, buf.len());
            let msg = CStr::from_ptr(buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();
            errs.push(msg);
        }
    }
    if errs.is_empty() {
        "OpenSSL TLS error".to_string()
    } else {
        errs.join("; ")
    }
}

pub struct TlsStream {
    ssl: *mut c_void,
    ctx: *mut c_void,
    // Declared after `ssl`/`ctx` or dropped after `SSL_free` inside Drop
    stream: TcpStream,
}

impl Drop for TlsStream {
    fn drop(&mut self) {
        if !self.ssl.is_null() {
            unsafe {
                let _ = SSL_shutdown(self.ssl);
                SSL_free(self.ssl);
            }
            self.ssl = ptr::null_mut();
        }
        if !self.ctx.is_null() {
            unsafe {
                SSL_CTX_free(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

impl TlsStream {
    pub fn connect(
        stream: TcpStream,
        host: &str,
        ca_cert: Option<&str>,
        insecure: bool,
    ) -> Result<Self, String> {
        let method = unsafe { TLS_client_method() };
        if method.is_null() {
            return Err(format!("TLS_client_method failed: {}", openssl_last_error()));
        }
        let ctx = unsafe { SSL_CTX_new(method) };
        if ctx.is_null() {
            return Err(format!("SSL_CTX_new failed: {}", openssl_last_error()));
        }

        if insecure {
            unsafe {
                SSL_CTX_set_verify(ctx, SSL_VERIFY_NONE, ptr::null());
            }
        } else {
            unsafe {
                SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, ptr::null());
            }
            if let Some(ca_path) = ca_cert {
                let c_ca = CString::new(ca_path)
                    .map_err(|_| "TLS ca_cert path contains NUL byte".to_string())?;
                let rc = unsafe { SSL_CTX_load_verify_locations(ctx, c_ca.as_ptr(), ptr::null()) };
                if rc != 1 {
                    unsafe { SSL_CTX_free(ctx) };
                    return Err(format!(
                        "TLS failed to load CA cert `{ca_path}`: {}",
                        openssl_last_error()
                    ));
                }
            } else {
                let rc = unsafe { SSL_CTX_set_default_verify_paths(ctx) };
                if rc != 1 {
                    unsafe { SSL_CTX_free(ctx) };
                    return Err(format!(
                        "TLS failed to load system root CAs: {}",
                        openssl_last_error()
                    ));
                }
            }
        }

        let ssl = unsafe { SSL_new(ctx) };
        if ssl.is_null() {
            unsafe { SSL_CTX_free(ctx) };
            return Err(format!("SSL_new failed: {}", openssl_last_error()));
        }

        let c_host =
            CString::new(host).map_err(|_| "TLS host contains NUL byte".to_string())?;
        let is_ip = host.parse::<IpAddr>().is_ok();
        if !is_ip {
            unsafe {
                let _ = SSL_ctrl(
                    ssl,
                    SSL_CTRL_SET_TLSEXT_HOSTNAME,
                    TLSEXT_NAMETYPE_HOST_NAME,
                    c_host.as_ptr() as *mut c_void,
                );
            }
        }
        if !insecure {
            let ok = if is_ip {
                unsafe {
                    let param = SSL_get0_param(ssl);
                    X509_VERIFY_PARAM_set1_ip_asc(param, c_host.as_ptr())
                }
            } else {
                unsafe { SSL_set1_host(ssl, c_host.as_ptr()) }
            };
            if ok != 1 {
                unsafe {
                    SSL_free(ssl);
                    SSL_CTX_free(ctx);
                }
                return Err(format!(
                    "TLS host verification setup failed for `{host}`: {}",
                    openssl_last_error()
                ));
            }
        }

        let fd = stream.as_raw_fd();
        if unsafe { SSL_set_fd(ssl, fd) } != 1 {
            unsafe {
                SSL_free(ssl);
                SSL_CTX_free(ctx);
            }
            return Err(format!("SSL_set_fd failed: {}", openssl_last_error()));
        }

        let rc = unsafe { SSL_connect(ssl) };
        if rc != 1 {
            let err_msg = openssl_last_error();
            unsafe {
                SSL_free(ssl);
                SSL_CTX_free(ctx);
            }
            return Err(format!("TLS handshake with `{host}` failed: {err_msg}"));
        }

        Ok(Self { ssl, ctx, stream })
    }

    #[allow(dead_code)]
    pub fn accept(stream: TcpStream, cert_pem: &str, key_pem: &str) -> Result<Self, String> {
        let method = unsafe { TLS_server_method() };
        if method.is_null() {
            return Err(format!("TLS_server_method failed: {}", openssl_last_error()));
        }
        let ctx = unsafe { SSL_CTX_new(method) };
        if ctx.is_null() {
            return Err(format!("SSL_CTX_new failed: {}", openssl_last_error()));
        }
        let c_cert = CString::new(cert_pem).map_err(|_| "cert path NUL".to_string())?;
        let c_key = CString::new(key_pem).map_err(|_| "key path NUL".to_string())?;
        if unsafe { SSL_CTX_use_certificate_file(ctx, c_cert.as_ptr(), SSL_FILETYPE_PEM) } != 1 {
            let e = openssl_last_error();
            unsafe { SSL_CTX_free(ctx) };
            return Err(format!("SSL_CTX_use_certificate_file failed: {e}"));
        }
        if unsafe { SSL_CTX_use_PrivateKey_file(ctx, c_key.as_ptr(), SSL_FILETYPE_PEM) } != 1 {
            let e = openssl_last_error();
            unsafe { SSL_CTX_free(ctx) };
            return Err(format!("SSL_CTX_use_PrivateKey_file failed: {e}"));
        }
        let ssl = unsafe { SSL_new(ctx) };
        if ssl.is_null() {
            unsafe { SSL_CTX_free(ctx) };
            return Err(format!("SSL_new failed: {}", openssl_last_error()));
        }
        if unsafe { SSL_set_fd(ssl, stream.as_raw_fd()) } != 1 {
            unsafe {
                SSL_free(ssl);
                SSL_CTX_free(ctx);
            }
            return Err(format!("SSL_set_fd failed: {}", openssl_last_error()));
        }
        if unsafe { SSL_accept(ssl) } != 1 {
            let e = openssl_last_error();
            unsafe {
                SSL_free(ssl);
                SSL_CTX_free(ctx);
            }
            return Err(format!("SSL_accept failed: {e}"));
        }
        Ok(Self { ssl, ctx, stream })
    }

    pub fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.stream.set_read_timeout(dur)
    }

    pub fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.stream.set_write_timeout(dur)
    }
}

impl Read for TlsStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = buf.len().min(c_int::MAX as usize) as c_int;
        let rc = unsafe { SSL_read(self.ssl, buf.as_mut_ptr() as *mut c_void, n) };
        if rc > 0 {
            return Ok(rc as usize);
        }
        let err = unsafe { SSL_get_error(self.ssl, rc) };
        match err {
            SSL_ERROR_ZERO_RETURN => Ok(0),
            SSL_ERROR_WANT_READ | SSL_ERROR_WANT_WRITE => {
                Err(io::Error::new(ErrorKind::WouldBlock, "TLS would block"))
            }
            _ => {
                let last_os = io::Error::last_os_error();
                if matches!(
                    last_os.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) {
                    return Err(last_os);
                }
                if rc == 0 {
                    return Ok(0);
                }
                Err(io::Error::other(openssl_last_error()))
            }
        }
    }
}

impl Write for TlsStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = buf.len().min(c_int::MAX as usize) as c_int;
        let rc = unsafe { SSL_write(self.ssl, buf.as_ptr() as *const c_void, n) };
        if rc > 0 {
            return Ok(rc as usize);
        }
        let err = unsafe { SSL_get_error(self.ssl, rc) };
        match err {
            SSL_ERROR_WANT_READ | SSL_ERROR_WANT_WRITE => {
                Err(io::Error::new(ErrorKind::WouldBlock, "TLS write would block"))
            }
            _ => Err(io::Error::other(openssl_last_error())),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}
