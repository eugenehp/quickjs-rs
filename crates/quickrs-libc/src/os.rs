//! The `os` module: files by descriptor, the file system, and timers.

use quickrs_core::context::Context;
use quickrs_core::gc::Gc;
use quickrs_core::object::{JsObject, PropFlags};
use quickrs_core::value::{JsResult, PropKey, Value};

pub fn build(ctx: &mut Context) -> Gc<JsObject> {
    let m = ctx.new_object();

    ctx.define_method(&m, "platform", platform, 0, 0);
    ctx.define_method(&m, "getcwd", getcwd, 0, 0);
    ctx.define_method(&m, "chdir", chdir, 1, 0);
    ctx.define_method(&m, "remove", remove, 1, 0);
    ctx.define_method(&m, "rename", rename, 2, 0);
    ctx.define_method(&m, "mkdir", mkdir, 2, 0);
    ctx.define_method(&m, "readdir", readdir, 1, 0);
    ctx.define_method(&m, "stat", stat, 1, STAT);
    ctx.define_method(&m, "lstat", stat, 1, LSTAT);
    ctx.define_method(&m, "realpath", realpath, 1, 0);
    ctx.define_method(&m, "setTimeout", set_timeout, 2, 0);
    ctx.define_method(&m, "clearTimeout", clear_timeout, 1, 0);
    ctx.define_method(&m, "sleep", sleep, 1, 0);
    ctx.define_method(&m, "now", now, 0, 0);
    ctx.define_method(&m, "setInterval", set_interval, 2, 0);
    ctx.define_method(&m, "clearInterval", clear_timeout, 1, 0);
    #[cfg(unix)]
    {
        ctx.define_method(&m, "open", open_fd, 3, 0);
        ctx.define_method(&m, "close", close_fd, 1, 0);
        ctx.define_method(&m, "seek", seek_fd, 3, 0);
        ctx.define_method(&m, "read", read_fd, 4, 0);
        ctx.define_method(&m, "write", write_fd, 4, 0);
        ctx.define_method(&m, "isatty", isatty, 1, 0);
        ctx.define_method(&m, "ttyGetWinSize", tty_get_win_size, 1, 0);
        ctx.define_method(&m, "ttySetRaw", tty_set_raw, 1, 0);
        ctx.define_method(&m, "utimes", utimes, 3, 0);
    }
    ctx.define_method(&m, "readlink", readlink, 1, 0);
    ctx.define_method(&m, "symlink", symlink, 2, 0);
    #[cfg(unix)]
    {
        ctx.define_method(&m, "exec", exec, 2, 0);
        ctx.define_method(&m, "waitpid", waitpid, 2, 0);
        ctx.define_method(&m, "pipe", pipe, 0, 0);
        ctx.define_method(&m, "kill", kill, 2, 0);
        ctx.define_method(&m, "dup", dup, 1, 0);
        ctx.define_method(&m, "dup2", dup2, 2, 0);
        ctx.define_method(&m, "signal", signal, 2, 0);
    }
    ctx.define_method(&m, "setReadHandler", set_handler, 2, READ_HANDLER);
    ctx.define_method(&m, "mkdtemp", mkdtemp, 1, 0);
    ctx.define_method(&m, "mkstemp", mkstemp, 1, 0);
    ctx.define_method(&m, "setWriteHandler", set_handler, 2, WRITE_HANDLER);
    crate::worker::install(ctx, &m);

    // `stat` mode bits.
    for (name, v) in [
        ("S_IFMT", 0o170000),
        ("S_IFDIR", 0o040000),
        ("S_IFREG", 0o100000),
        ("S_IFLNK", 0o120000),
        ("S_IFCHR", 0o020000),
        ("S_IFBLK", 0o060000),
        ("S_IFIFO", 0o010000),
        ("S_IFSOCK", 0o140000),
    ] {
        ctx.define_value(&m, name, Value::Int(v), PropFlags::NONE);
    }
    // The open flags, with the values this platform actually uses.
    for (name, v) in open_flags() {
        ctx.define_value(&m, name, Value::Int(v), PropFlags::NONE);
    }
    for (name, v) in [
        ("SIGINT", 2),
        ("SIGQUIT", 3),
        ("SIGABRT", 6),
        ("SIGKILL", 9),
        ("SIGSEGV", 11),
        ("SIGPIPE", 13),
        ("SIGALRM", 14),
        ("SIGTERM", 15),
        ("WNOHANG", 1),
    ] {
        ctx.define_value(&m, name, Value::Int(v), PropFlags::NONE);
    }

    m
}

const STAT: i32 = 0;
const LSTAT: i32 = 1;

fn platform(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    // The names upstream reports, so a script branching on this behaves the
    // same way.
    let name = if cfg!(target_os = "macos") {
        "darwin"
    } else if cfg!(target_os = "windows") {
        "win32"
    } else if cfg!(target_os = "linux") {
        "linux"
    } else {
        "unknown"
    };
    Ok(Value::Str(ctx.intern(name)))
}

fn getcwd(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    match std::env::current_dir() {
        Ok(p) => {
            let s = ctx.intern(&p.to_string_lossy());
            // `os` functions report `[value, errno]`.
            Ok(Value::Object(
                ctx.new_array_from(vec![Value::Str(s), Value::Int(0)]),
            ))
        }
        Err(e) => {
            Ok(Value::Object(ctx.new_array_from(vec![
                Value::Undefined,
                Value::Int(errno_of(&e)),
            ])))
        }
    }
}

fn chdir(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let p = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    Ok(Value::Int(match std::env::set_current_dir(&p) {
        Ok(()) => 0,
        Err(e) => errno_of(&e),
    }))
}

fn remove(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let p = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    // A directory needs a different call from a file.
    let r = if std::fs::metadata(&p).map(|m| m.is_dir()).unwrap_or(false) {
        std::fs::remove_dir(&p)
    } else {
        std::fs::remove_file(&p)
    };
    Ok(Value::Int(match r {
        Ok(()) => 0,
        Err(e) => errno_of(&e),
    }))
}

fn rename(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let from = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let to = ctx.to_rust_string(args.get(1).unwrap_or(&Value::Undefined))?;
    Ok(Value::Int(match std::fs::rename(&from, &to) {
        Ok(()) => 0,
        Err(e) => errno_of(&e),
    }))
}

fn mkdir(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let p = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    Ok(Value::Int(match std::fs::create_dir(&p) {
        Ok(()) => 0,
        Err(e) => errno_of(&e),
    }))
}

fn readdir(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let p = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    match std::fs::read_dir(&p) {
        Ok(entries) => {
            // `.` and `..` are listed first, as the C library reports them.
            let mut names = vec![Value::Str(ctx.intern(".")), Value::Str(ctx.intern(".."))];
            for e in entries.flatten() {
                let n = ctx.intern(&e.file_name().to_string_lossy());
                names.push(Value::Str(n));
            }
            let arr = ctx.new_array_from(names);
            Ok(Value::Object(
                ctx.new_array_from(vec![Value::Object(arr), Value::Int(0)]),
            ))
        }
        Err(e) => {
            Ok(Value::Object(ctx.new_array_from(vec![
                Value::Undefined,
                Value::Int(errno_of(&e)),
            ])))
        }
    }
}

fn stat(ctx: &mut Context, _t: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let p = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let meta = if magic == LSTAT {
        std::fs::symlink_metadata(&p)
    } else {
        std::fs::metadata(&p)
    };
    match meta {
        Ok(m) => {
            let o = ctx.new_object();
            // Only the fields `std` exposes portably are filled in; the mode
            // carries the file type bits, which is what scripts test.
            let mode = if m.is_dir() {
                0o040000
            } else if m.file_type().is_symlink() {
                0o120000
            } else {
                0o100000
            };
            ctx.define_value(&o, "mode", Value::Int(mode), PropFlags::C_W_E);
            ctx.define_value(&o, "size", Value::number(m.len() as f64), PropFlags::C_W_E);
            let secs = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as f64)
                .unwrap_or(0.0);
            ctx.define_value(&o, "mtime", Value::number(secs), PropFlags::C_W_E);
            Ok(Value::Object(
                ctx.new_array_from(vec![Value::Object(o), Value::Int(0)]),
            ))
        }
        Err(e) => {
            Ok(Value::Object(ctx.new_array_from(vec![
                Value::Undefined,
                Value::Int(errno_of(&e)),
            ])))
        }
    }
}

fn realpath(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let p = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    match std::fs::canonicalize(&p) {
        Ok(r) => {
            let s = ctx.intern(&r.to_string_lossy());
            Ok(Value::Object(
                ctx.new_array_from(vec![Value::Str(s), Value::Int(0)]),
            ))
        }
        Err(e) => {
            Ok(Value::Object(ctx.new_array_from(vec![
                Value::Undefined,
                Value::Int(errno_of(&e)),
            ])))
        }
    }
}

/// `os.setTimeout`.
///
/// Timers are queued as ordinary jobs rather than being scheduled against a
/// clock: the delay is accepted and ignored, so a zero-delay timer behaves
/// correctly and a longer one fires earlier than it should. A real timer queue
/// needs an event loop, which belongs to the embedder.
/// One pending timer.
struct Timer {
    id: i64,
    /// When it is due, in milliseconds since the epoch.
    due: f64,
    /// How often it repeats; `None` for a one-shot.
    period: Option<f64>,
    callback: Value,
}

thread_local! {
    static TIMERS: std::cell::RefCell<Vec<Timer>> = const {
        std::cell::RefCell::new(Vec::new())
    };
    static NEXT_TIMER_ID: std::cell::Cell<i64> = const { std::cell::Cell::new(1) };
}

fn now_ms() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

fn add_timer(ctx: &mut Context, args: &[Value], repeating: bool) -> JsResult<Value> {
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the timer callback must be callable");
    }
    let delay = match args.get(1) {
        Some(v) => ctx.to_number(v)?.max(0.0),
        None => 0.0,
    };
    let delay = if delay.is_finite() { delay } else { 0.0 };
    let id = NEXT_TIMER_ID.with(|n| {
        let id = n.get();
        n.set(id + 1);
        id
    });
    TIMERS.with(|t| {
        t.borrow_mut().push(Timer {
            id,
            due: now_ms() + delay,
            period: repeating.then_some(delay.max(1.0)),
            callback,
        })
    });
    Ok(Value::number(id as f64))
}

fn set_timeout(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    add_timer(ctx, args, false)
}

fn set_interval(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    add_timer(ctx, args, true)
}

fn clear_timeout(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let id = ctx.to_number(args.first().unwrap_or(&Value::Undefined))? as i64;
    TIMERS.with(|t| t.borrow_mut().retain(|x| x.id != id));
    Ok(Value::Undefined)
}

/// When the earliest pending timer is due, or `None` if there are none.
fn next_timer_due() -> Option<f64> {
    let due = TIMERS.with(|t| {
        t.borrow()
            .iter()
            .map(|x| x.due)
            .fold(f64::INFINITY, f64::min)
    });
    due.is_finite().then_some(due)
}

/// Take the timer that is due first, if it is due now.
///
/// A repeating timer is rescheduled before it runs, so clearing it from inside
/// its own callback still works.
fn take_due_timer() -> Option<Value> {
    TIMERS.with(|t| {
        let mut timers = t.borrow_mut();
        let now = now_ms();
        let i = timers
            .iter()
            .enumerate()
            .filter(|(_, x)| x.due <= now)
            .min_by(|a, b| a.1.due.total_cmp(&b.1.due))
            .map(|(i, _)| i)?;
        let callback = timers[i].callback.clone();
        match timers[i].period {
            Some(p) => timers[i].due = now + p,
            None => {
                timers.remove(i);
            }
        }
        Some(callback)
    })
}

/// Run every timer that is already due, without waiting for any that is not.
pub fn run_due_timers(ctx: &mut Context) -> JsResult<()> {
    while let Some(callback) = take_due_timer() {
        ctx.call(callback, Value::Undefined, &[])?;
        ctx.run_jobs()?;
    }
    Ok(())
}

/// Run the event loop: timers, and messages from any worker this agent
/// created, until neither can produce anything more.
///
/// Returns false, as it always has, once nothing is left to wait for.
pub fn run_timers(ctx: &mut Context) -> JsResult<bool> {
    let result = event_loop(ctx);
    // However the loop ended, the worker threads have to be wound up: a
    // process that runs one script after another must not pile them up.
    if crate::worker::any_workers() {
        crate::worker::shutdown(ctx);
    }
    result
}

fn event_loop(ctx: &mut Context) -> JsResult<bool> {
    loop {
        run_due_timers(ctx)?;
        let next_due = next_timer_due();
        // A worker or a descriptor can become ready at any time, so the wait is
        // bounded even when the next timer is far off.
        let wait = match next_due {
            Some(due) => (due - now_ms()).max(0.0),
            None => 50.0,
        };
        let wait = std::time::Duration::from_millis(wait.min(50.0).ceil() as u64);
        let mut alive = next_due.is_some();
        if crate::worker::any_workers() && crate::worker::pump(ctx, wait)? {
            continue;
        }
        if has_handlers() {
            alive = true;
            if poll_handlers(ctx, wait)? {
                continue;
            }
        }
        if !alive {
            return Ok(false);
        }
        let Some(due) = next_due else {
            continue;
        };
        let remaining = due - now_ms();
        if remaining > 0.0 {
            let nap = remaining.min(50.0).ceil() as u64;
            std::thread::sleep(std::time::Duration::from_millis(nap));
        }
    }
}

fn sleep(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let ms = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    if ms > 0.0 && ms.is_finite() {
        std::thread::sleep(std::time::Duration::from_millis(ms as u64));
    }
    Ok(Value::Int(0))
}

fn now(_ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0);
    Ok(Value::number(t))
}

/// The negated errno an `os` function reports for a failure.
fn errno_of(e: &std::io::Error) -> i32 {
    match e.raw_os_error() {
        Some(code) => -code,
        None => -1,
    }
}

/// Keeps the key type named above referenced.
const _: Option<PropKey> = None;

// ---------------------------------------------------------------------------
// File descriptors
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn open_flags() -> [(&'static str, i32); 7] {
    [
        ("O_RDONLY", libc::O_RDONLY),
        ("O_WRONLY", libc::O_WRONLY),
        ("O_RDWR", libc::O_RDWR),
        ("O_APPEND", libc::O_APPEND),
        ("O_CREAT", libc::O_CREAT),
        ("O_EXCL", libc::O_EXCL),
        ("O_TRUNC", libc::O_TRUNC),
    ]
}

#[cfg(not(unix))]
fn open_flags() -> [(&'static str, i32); 7] {
    [
        ("O_RDONLY", 0),
        ("O_WRONLY", 1),
        ("O_RDWR", 2),
        ("O_APPEND", 8),
        ("O_CREAT", 0x100),
        ("O_EXCL", 0x400),
        ("O_TRUNC", 0x200),
    ]
}

/// `os.open(path, flags, mode)`: a raw descriptor, or a negative errno.
#[cfg(unix)]
fn open_fd(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let path = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let flags = ctx.to_int32(args.get(1).unwrap_or(&Value::Int(0)))?;
    let mode = match args.get(2) {
        Some(v) if !v.is_undefined() => ctx.to_int32(v)?,
        _ => 0o666,
    };
    let Ok(c_path) = std::ffi::CString::new(path) else {
        return Ok(Value::Int(-(libc::EINVAL)));
    };
    let fd = unsafe { libc::open(c_path.as_ptr(), flags, mode as libc::c_uint) };
    Ok(Value::Int(if fd < 0 { -errno() } else { fd }))
}

#[cfg(unix)]
fn close_fd(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let r = unsafe { libc::close(fd) };
    Ok(Value::Int(if r < 0 { -errno() } else { 0 }))
}

#[cfg(unix)]
fn seek_fd(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let offset = args.get(1).cloned().unwrap_or(Value::Int(0));
    // A BigInt offset asks for a BigInt result, which is how a file larger than
    // 2^53 bytes stays exact.
    let big = matches!(offset, Value::BigInt(_));
    let off = match &offset {
        Value::BigInt(b) => b.to_i64().unwrap_or(0),
        v => ctx.to_integer_or_infinity(v)? as i64,
    };
    let whence = ctx.to_int32(args.get(2).unwrap_or(&Value::Int(0)))?;
    let r = unsafe { libc::lseek(fd, off as libc::off_t, whence) };
    if r < 0 {
        return Ok(Value::Int(-errno()));
    }
    Ok(if big {
        Value::bigint(quickrs_core::num::bigint::BigInt::from_i64(r as i64))
    } else {
        Value::number(r as f64)
    })
}

#[cfg(unix)]
fn read_fd(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let buffer = args.get(1).cloned().unwrap_or(Value::Undefined);
    let pos = ctx.to_index(args.get(2).unwrap_or(&Value::Int(0)))?;
    let len = ctx.to_index(args.get(3).unwrap_or(&Value::Int(0)))?;
    let mut scratch = vec![0u8; len];
    let n = unsafe { libc::read(fd, scratch.as_mut_ptr() as *mut libc::c_void, len) };
    if n < 0 {
        return Ok(Value::Int(-errno()));
    }
    crate::std_module::copy_into_buffer(ctx, &buffer, pos, &scratch[..n as usize])?;
    Ok(Value::number(n as f64))
}

#[cfg(unix)]
fn write_fd(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let buffer = args.get(1).cloned().unwrap_or(Value::Undefined);
    let pos = ctx.to_index(args.get(2).unwrap_or(&Value::Int(0)))?;
    let len = ctx.to_index(args.get(3).unwrap_or(&Value::Int(0)))?;
    let bytes = crate::std_module::buffer_bytes(ctx, &buffer)?;
    let end = (pos + len).min(bytes.len());
    let slice = if pos < end { &bytes[pos..end] } else { &[][..] };
    let n = unsafe { libc::write(fd, slice.as_ptr() as *const libc::c_void, slice.len()) };
    Ok(if n < 0 {
        Value::Int(-errno())
    } else {
        Value::number(n as f64)
    })
}

#[cfg(unix)]
fn isatty(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    Ok(Value::Bool(unsafe { libc::isatty(fd) } == 1))
}

#[cfg(unix)]
fn tty_get_win_size(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let mut ws: libc::winsize = unsafe { core::mem::zeroed() };
    let r = unsafe { libc::ioctl(fd, libc::TIOCGWINSZ, &mut ws) };
    if r < 0 {
        return Ok(Value::Null);
    }
    let arr = ctx.new_array_from(vec![
        Value::Int(ws.ws_col as i32),
        Value::Int(ws.ws_row as i32),
    ]);
    Ok(Value::Object(arr))
}

#[cfg(unix)]
fn tty_set_raw(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    unsafe {
        let mut t: libc::termios = core::mem::zeroed();
        if libc::tcgetattr(fd, &mut t) == 0 {
            libc::cfmakeraw(&mut t);
            libc::tcsetattr(fd, libc::TCSANOW, &t);
        }
    }
    Ok(Value::Undefined)
}

#[cfg(unix)]
fn dup(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let r = unsafe { libc::dup(fd) };
    Ok(Value::Int(if r < 0 { -errno() } else { r }))
}

#[cfg(unix)]
fn dup2(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let a = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let b = ctx.to_int32(args.get(1).unwrap_or(&Value::Undefined))?;
    let r = unsafe { libc::dup2(a, b) };
    Ok(Value::Int(if r < 0 { -errno() } else { r }))
}

#[cfg(unix)]
fn pipe(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let mut fds = [0i32; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } < 0 {
        return Ok(Value::Null);
    }
    let arr = ctx.new_array_from(vec![Value::Int(fds[0]), Value::Int(fds[1])]);
    Ok(Value::Object(arr))
}

#[cfg(unix)]
fn kill(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let pid = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let sig = ctx.to_int32(args.get(1).unwrap_or(&Value::Int(15)))?;
    let r = unsafe { libc::kill(pid, sig) };
    Ok(Value::Int(if r < 0 { -errno() } else { 0 }))
}

#[cfg(unix)]
fn waitpid(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let pid = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let options = ctx.to_int32(args.get(1).unwrap_or(&Value::Int(0)))?;
    let mut status = 0i32;
    let r = unsafe { libc::waitpid(pid, &mut status, options) };
    let pair = if r < 0 {
        vec![Value::Int(-errno()), Value::Int(0)]
    } else {
        vec![Value::Int(r), Value::Int(status)]
    };
    let arr = ctx.new_array_from(pair);
    Ok(Value::Object(arr))
}

#[cfg(unix)]
fn utimes(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let path = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let atime = ctx.to_number(args.get(1).unwrap_or(&Value::Int(0)))?;
    let mtime = ctx.to_number(args.get(2).unwrap_or(&Value::Int(0)))?;
    let Ok(c_path) = std::ffi::CString::new(path) else {
        return Ok(Value::Int(-(libc::EINVAL)));
    };
    // The times arrive in milliseconds, as every other date in the API does.
    let to_tv = |ms: f64| libc::timeval {
        tv_sec: (ms / 1000.0).floor() as libc::time_t,
        tv_usec: (((ms / 1000.0).fract() * 1_000_000.0) as i64) as libc::suseconds_t,
    };
    let times = [to_tv(atime), to_tv(mtime)];
    let r = unsafe { libc::utimes(c_path.as_ptr(), times.as_ptr()) };
    Ok(Value::Int(if r < 0 { -errno() } else { 0 }))
}

#[cfg(unix)]
fn signal(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    // Only the ignore and default dispositions are supported; a JavaScript
    // handler would have to run between instructions, which this engine does
    // not arrange.
    let sig = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let handler = args.get(1).cloned().unwrap_or(Value::Undefined);
    let disposition = if handler.is_null() {
        libc::SIG_IGN
    } else if handler.is_undefined() {
        libc::SIG_DFL
    } else {
        return Ok(Value::Undefined);
    };
    unsafe { libc::signal(sig, disposition) };
    Ok(Value::Undefined)
}

#[cfg(unix)]
fn errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// `os.exec(args, options)`: run a program, optionally without waiting.
#[cfg(unix)]
fn exec(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    use std::process::{Command, Stdio};
    let list = args.first().cloned().unwrap_or(Value::Undefined);
    let argv: Vec<String> = {
        let items = ctx.array_like_to_vec(&list)?;
        let mut out = Vec::with_capacity(items.len());
        for i in items {
            out.push(ctx.to_rust_string(&i)?);
        }
        out
    };
    let Some((program, rest)) = argv.split_first() else {
        return ctx.throw_type("exec needs a command");
    };

    let options = args.get(1).cloned().unwrap_or(Value::Undefined);
    let option = |ctx: &mut Context, name: &str| -> JsResult<Value> {
        if !options.is_object() {
            return Ok(Value::Undefined);
        }
        let key = PropKey::from_string(&ctx.intern(name));
        ctx.get_property(&options, &key)
    };

    let mut cmd = Command::new(program);
    cmd.args(rest);
    let cwd = option(ctx, "cwd")?;
    if !cwd.is_undefined() {
        cmd.current_dir(ctx.to_rust_string(&cwd)?);
    }
    for (name, which) in [("stdin", 0), ("stdout", 1), ("stderr", 2)] {
        let v = option(ctx, name)?;
        if v.is_undefined() {
            continue;
        }
        let fd = ctx.to_int32(&v)?;
        let stdio = unsafe { Stdio::from_raw_fd_checked(fd) };
        match which {
            0 => cmd.stdin(stdio),
            1 => cmd.stdout(stdio),
            _ => cmd.stderr(stdio),
        };
    }
    let env = option(ctx, "env")?;
    if env.is_object() {
        cmd.env_clear();
        if let Value::Object(o) = &env {
            let keys = ctx.own_property_keys(o)?;
            for k in keys {
                let Some(name) = k.to_js_string() else {
                    continue;
                };
                let v = ctx.get_property(&env, &k)?;
                let value = ctx.to_rust_string(&v)?;
                cmd.env(name.to_string_lossy(), value);
            }
        }
    }

    let block = match option(ctx, "block")? {
        Value::Undefined => true,
        v => v.to_boolean(),
    };
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(_) => return Ok(Value::Int(-errno())),
    };
    if !block {
        return Ok(Value::Int(child.id() as i32));
    }
    match child.wait() {
        Ok(status) => Ok(Value::Int(status.code().unwrap_or(0))),
        Err(_) => Ok(Value::Int(-errno())),
    }
}

#[cfg(unix)]
trait FromRawFdChecked {
    /// Build a `Stdio` from a descriptor the caller still owns.
    unsafe fn from_raw_fd_checked(fd: i32) -> std::process::Stdio;
}

#[cfg(unix)]
impl FromRawFdChecked for std::process::Stdio {
    unsafe fn from_raw_fd_checked(fd: i32) -> std::process::Stdio {
        use std::os::fd::FromRawFd;
        // The child gets its own copy, so the caller's descriptor stays open.
        let duplicate = unsafe { libc::dup(fd) };
        unsafe { std::process::Stdio::from_raw_fd(duplicate) }
    }
}

fn readlink(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let path = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let pair = match std::fs::read_link(&path) {
        Ok(p) => vec![Value::Str(ctx.intern(&p.to_string_lossy())), Value::Int(0)],
        Err(e) => vec![
            Value::Str(quickrs_core::string::JsString::empty()),
            Value::Int(e.raw_os_error().unwrap_or(-1)),
        ],
    };
    let arr = ctx.new_array_from(pair);
    Ok(Value::Object(arr))
}

fn symlink(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let target = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let link = ctx.to_rust_string(args.get(1).unwrap_or(&Value::Undefined))?;
    #[cfg(unix)]
    let r = std::os::unix::fs::symlink(&target, &link);
    #[cfg(not(unix))]
    let r: std::io::Result<()> = Err(std::io::Error::other("symlinks are not supported"));
    Ok(Value::Int(match r {
        Ok(()) => 0,
        Err(e) => -e.raw_os_error().unwrap_or(1),
    }))
}

/// `os.setReadHandler` / `os.setWriteHandler`: this engine has no event loop
/// of its own, so a handler is accepted and never called.
/// A callback waiting for a descriptor to become ready.
struct Handler {
    fd: i32,
    /// True for a write handler, false for a read one.
    write: bool,
    callback: Value,
}

thread_local! {
    static HANDLERS: std::cell::RefCell<Vec<Handler>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}

const READ_HANDLER: i32 = 0;
const WRITE_HANDLER: i32 = 1;

/// `os.setReadHandler(fd, cb)` and `os.setWriteHandler(fd, cb)`.
///
/// A null or undefined callback removes the handler, which is how a script
/// says it is finished with the descriptor.
fn set_handler(ctx: &mut Context, _t: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let callback = args.get(1).cloned().unwrap_or(Value::Undefined);
    let write = magic == WRITE_HANDLER;
    HANDLERS.with(|h| {
        let mut list = h.borrow_mut();
        list.retain(|x| x.fd != fd || x.write != write);
        if ctx.is_callable(&callback) {
            list.push(Handler {
                fd,
                write,
                callback,
            });
        }
    });
    Ok(Value::Undefined)
}

/// Whether any descriptor is still being watched, which keeps the event loop
/// alive just as a pending timer does.
fn has_handlers() -> bool {
    HANDLERS.with(|h| !h.borrow().is_empty())
}

/// Wait up to `timeout` for a watched descriptor to become ready and run the
/// handlers of those that are. Returns whether any ran.
#[cfg(unix)]
fn poll_handlers(ctx: &mut Context, timeout: std::time::Duration) -> JsResult<bool> {
    let watched: Vec<(i32, bool)> =
        HANDLERS.with(|h| h.borrow().iter().map(|x| (x.fd, x.write)).collect());
    if watched.is_empty() {
        return Ok(false);
    }
    let mut fds: Vec<libc::pollfd> = watched
        .iter()
        .map(|(fd, write)| libc::pollfd {
            fd: *fd,
            events: if *write { libc::POLLOUT } else { libc::POLLIN },
            revents: 0,
        })
        .collect();
    let ms = timeout.as_millis().min(i32::MAX as u128) as i32;
    // SAFETY: the vector owns the descriptors array for the call's duration.
    let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, ms) };
    if ready <= 0 {
        return Ok(false);
    }
    let mut ran = false;
    for (i, entry) in fds.iter().enumerate() {
        if entry.revents == 0 {
            continue;
        }
        let (fd, write) = watched[i];
        // The handler may have been replaced while an earlier one ran, so it
        // is looked up again rather than captured.
        let callback = HANDLERS.with(|h| {
            h.borrow()
                .iter()
                .find(|x| x.fd == fd && x.write == write)
                .map(|x| x.callback.clone())
        });
        let Some(callback) = callback else { continue };
        ran = true;
        ctx.call(callback, Value::Undefined, &[])?;
        ctx.run_jobs()?;
    }
    Ok(ran)
}

/// Without `poll` there is nothing to wait on, so a handler never fires.
#[cfg(not(unix))]
fn poll_handlers(_ctx: &mut Context, timeout: std::time::Duration) -> JsResult<bool> {
    std::thread::sleep(timeout);
    Ok(false)
}

/// `os.mkdtemp(template)`: create a uniquely named directory.
fn mkdtemp(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let template = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_rust_string(v)?,
        _ => "tmpXXXXXX".to_string(),
    };
    let path = unique_path(&template);
    let pair = match std::fs::create_dir(&path) {
        Ok(()) => vec![Value::Str(ctx.intern(&path)), Value::Int(0)],
        Err(e) => vec![
            Value::Str(quickrs_core::string::JsString::empty()),
            Value::Int(e.raw_os_error().unwrap_or(-1)),
        ],
    };
    let arr = ctx.new_array_from(pair);
    Ok(Value::Object(arr))
}

/// `os.mkstemp(template)`: create a uniquely named file and open it.
#[cfg(unix)]
fn mkstemp(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let template = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let path = unique_path(&template);
    let Ok(c_path) = std::ffi::CString::new(path.clone()) else {
        let arr = ctx.new_array_from(vec![
            Value::Str(quickrs_core::string::JsString::empty()),
            Value::Int(-(libc::EINVAL)),
        ]);
        return Ok(Value::Object(arr));
    };
    let fd = unsafe {
        libc::open(
            c_path.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
            0o600 as libc::c_uint,
        )
    };
    let pair = if fd < 0 {
        vec![
            Value::Str(quickrs_core::string::JsString::empty()),
            Value::Int(-errno()),
        ]
    } else {
        vec![Value::Str(ctx.intern(&path)), Value::Int(fd)]
    };
    let arr = ctx.new_array_from(pair);
    Ok(Value::Object(arr))
}

#[cfg(not(unix))]
fn mkstemp(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let arr = ctx.new_array_from(vec![
        Value::Str(quickrs_core::string::JsString::empty()),
        Value::Int(-1),
    ]);
    Ok(Value::Object(arr))
}

/// Replace the trailing `XXXXXX` of a template with something unique.
fn unique_path(template: &str) -> String {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let suffix = format!("{:06}", unique % 1_000_000);
    match template.rfind("XXXXXX") {
        Some(i) => format!("{}{}{}", &template[..i], suffix, &template[i + 6..]),
        None => format!("{template}{suffix}"),
    }
}
