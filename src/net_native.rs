//! Shared zero-dependency raw TCP client/listener primitives (`net.*`) for both VM and Tier 3 AOT.

use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub enum NetErr {
    Cancelled,
    Failed(String),
}

#[derive(Clone)]
pub struct SharedTcpStream(Arc<Mutex<Option<TcpStream>>>);

impl fmt::Debug for SharedTcpStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<tcp:stream>")
    }
}

impl SharedTcpStream {
    pub fn from_stream(stream: TcpStream) -> Self {
        Self(Arc::new(Mutex::new(Some(stream))))
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn close(&self) {
        let stream = self.0.lock().ok().and_then(|mut g| g.take());
        if let Some(s) = stream {
            let _ = s.shutdown(Shutdown::Both);
        }
    }

    pub fn local_addr(&self) -> Option<String> {
        let guard = self.0.lock().ok()?;
        guard
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .map(|a| a.to_string())
    }

    pub fn peer_addr(&self) -> Option<String> {
        let guard = self.0.lock().ok()?;
        guard
            .as_ref()
            .and_then(|s| s.peer_addr().ok())
            .map(|a| a.to_string())
    }

    pub fn local_port(&self) -> Option<i64> {
        let guard = self.0.lock().ok()?;
        guard
            .as_ref()
            .and_then(|s| s.local_addr().ok())
            .map(|a| a.port() as i64)
    }

    pub fn read(
        &self,
        max_bytes: usize,
        timeout_ms: Option<u64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<u8>, NetErr> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(NetErr::Cancelled);
        }
        if max_bytes == 0 {
            return Ok(Vec::new());
        }
        let mut stream = {
            let guard = self
                .0
                .lock()
                .map_err(|_| NetErr::Failed("net.read: lock poisoned".to_string()))?;
            let s = guard
                .as_ref()
                .ok_or_else(|| NetErr::Failed("net.read: socket closed".to_string()))?;
            s.try_clone()
                .map_err(|e| NetErr::Failed(format!("net.read: clone failed: {e}")))?
        };

        let cap = max_bytes.min(16 * 1024 * 1024);
        let mut buf = vec![0u8; cap];
        let deadline = timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms));

        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(NetErr::Cancelled);
            }
            let slice = match deadline {
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return Err(NetErr::Failed("net.read timed out".to_string()));
                    }
                    let step = if cancel.is_some() {
                        Duration::from_millis(25)
                    } else {
                        Duration::from_millis(250)
                    };
                    Some(rem.min(step))
                }
                None if cancel.is_some() => Some(Duration::from_millis(25)),
                None => None,
            };
            let _ = stream.set_read_timeout(slice);
            match stream.read(&mut buf) {
                Ok(n) => {
                    buf.truncate(n);
                    return Ok(buf);
                }
                Err(e)
                    if e.kind() == ErrorKind::WouldBlock || e.kind() == ErrorKind::TimedOut =>
                {
                    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                        return Err(NetErr::Cancelled);
                    }
                    if let Some(dl) = deadline
                        && Instant::now() >= dl
                    {
                        return Err(NetErr::Failed("net.read timed out".to_string()));
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(NetErr::Failed(format!("net.read failed: {e}"))),
            }
        }
    }

    pub fn write(&self, data: &[u8], cancel: Option<&AtomicBool>) -> Result<usize, NetErr> {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(NetErr::Cancelled);
        }
        let mut stream = {
            let guard = self
                .0
                .lock()
                .map_err(|_| NetErr::Failed("net.write: lock poisoned".to_string()))?;
            let s = guard
                .as_ref()
                .ok_or_else(|| NetErr::Failed("net.write: socket closed".to_string()))?;
            s.try_clone()
                .map_err(|e| NetErr::Failed(format!("net.write: clone failed: {e}")))?
        };
        stream
            .write_all(data)
            .map_err(|e| NetErr::Failed(format!("net.write failed: {e}")))?;
        Ok(data.len())
    }
}

#[derive(Clone)]
pub struct SharedTcpListener(Arc<Mutex<Option<TcpListener>>>);

impl fmt::Debug for SharedTcpListener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<tcp:listener>")
    }
}

impl SharedTcpListener {
    pub fn listen(host: &str, port: u16) -> Result<Self, NetErr> {
        let listener = TcpListener::bind((host, port)).map_err(|e| {
            NetErr::Failed(format!("net.tcp_listen `{host}:{port}` failed: {e}"))
        })?;
        listener.set_nonblocking(true).map_err(|e| {
            NetErr::Failed(format!("net.tcp_listen nonblocking failed: {e}"))
        })?;
        Ok(Self(Arc::new(Mutex::new(Some(listener)))))
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn close(&self) {
        if let Ok(mut guard) = self.0.lock() {
            let _ = guard.take();
        }
    }

    pub fn local_addr(&self) -> Option<String> {
        let guard = self.0.lock().ok()?;
        guard
            .as_ref()
            .and_then(|l| l.local_addr().ok())
            .map(|a| a.to_string())
    }

    pub fn local_port(&self) -> Option<i64> {
        let guard = self.0.lock().ok()?;
        guard
            .as_ref()
            .and_then(|l| l.local_addr().ok())
            .map(|a| a.port() as i64)
    }

    pub fn accept(
        &self,
        timeout_ms: Option<u64>,
        cancel: Option<&AtomicBool>,
    ) -> Result<SharedTcpStream, NetErr> {
        let deadline = timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms));
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err(NetErr::Cancelled);
            }
            let res = {
                let guard = self
                    .0
                    .lock()
                    .map_err(|_| NetErr::Failed("net.tcp_accept: lock poisoned".to_string()))?;
                let l = guard.as_ref().ok_or_else(|| {
                    NetErr::Failed("net.tcp_accept: listener closed".to_string())
                })?;
                l.accept()
            };
            match res {
                Ok((stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    return Ok(SharedTcpStream::from_stream(stream));
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if let Some(dl) = deadline {
                        let rem = dl.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            return Err(NetErr::Failed("net.tcp_accept timed out".to_string()));
                        }
                        thread::sleep(rem.min(Duration::from_millis(2)));
                    } else {
                        thread::sleep(Duration::from_millis(2));
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(NetErr::Failed(format!("net.tcp_accept failed: {e}"))),
            }
        }
    }
}

pub fn tcp_connect(
    host: &str,
    port: u16,
    timeout_ms: Option<u64>,
    cancel: Option<&AtomicBool>,
) -> Result<SharedTcpStream, NetErr> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(NetErr::Cancelled);
    }
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| NetErr::Failed(format!("net.tcp_connect DNS `{host}:{port}` failed: {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(NetErr::Failed(format!(
            "net.tcp_connect: no addresses for `{host}:{port}`"
        )));
    }
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.unwrap_or(30_000));
    let mut last_err = String::new();
    for addr in addrs {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(NetErr::Cancelled);
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(NetErr::Failed("net.tcp_connect timed out".to_string()));
        }
        match TcpStream::connect_timeout(&addr, rem) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                return Ok(SharedTcpStream::from_stream(stream));
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(NetErr::Failed(format!(
        "net.tcp_connect `{host}:{port}` failed: {last_err}"
    )))
}
