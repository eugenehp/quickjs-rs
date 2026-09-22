//! The `std` module: files, formatting and process bits.

use quickrs_core::context::Context;
use quickrs_core::gc::Gc;
use quickrs_core::object::{JsObject, PropFlags};
use quickrs_core::value::{JsResult, PropKey, Value};
use std::io::{Read, Seek, SeekFrom, Write};

pub fn build(ctx: &mut Context) -> Gc<JsObject> {
    let m = ctx.new_object();

    ctx.define_method(&m, "printf", printf, 1, STDOUT);
    ctx.define_method(&m, "sprintf", sprintf, 1, 0);
    ctx.define_method(&m, "loadFile", load_file, 1, 0);
    ctx.define_method(&m, "writeFile", write_file, 2, 0);
    ctx.define_method(&m, "open", open, 2, 0);
    ctx.define_method(&m, "tmpfile", tmpfile, 0, 0);
    ctx.define_method(&m, "exit", exit, 1, 0);
    ctx.define_method(&m, "gc", gc, 0, 0);
    ctx.define_method(&m, "getenv", getenv, 1, 0);
    ctx.define_method(&m, "evalScript", eval_script, 1, 0);
    ctx.define_method(&m, "parseExtJSON", parse_ext_json, 1, 0);
    ctx.define_method(&m, "setenv", setenv, 2, 0);
    ctx.define_method(&m, "unsetenv", unsetenv, 1, 0);
    ctx.define_method(&m, "getenviron", getenviron, 0, 0);
    ctx.define_method(&m, "strerror", strerror, 1, 0);
    ctx.define_method(&m, "loadScript", load_script, 1, 0);
    ctx.define_method(&m, "popen", popen, 2, 0);
    ctx.define_method(&m, "fdopen", fdopen, 2, 0);

    for (name, v) in [("SEEK_SET", 0), ("SEEK_CUR", 1), ("SEEK_END", 2)] {
        ctx.define_value(&m, name, Value::Int(v), PropFlags::NONE);
    }

    // The three standard streams, as file objects.
    for (name, fd) in [("in", 0), ("out", 1), ("err", 2)] {
        let f = make_file(ctx, FileHandle::Std(fd));
        ctx.define_value(&m, name, Value::Object(f), PropFlags::NONE);
    }

    m
}

const STDOUT: i32 = 0;

// ---------------------------------------------------------------------------
// printf
// ---------------------------------------------------------------------------

fn printf(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = format_printf(ctx, args)?;
    let mut out = std::io::stdout();
    let _ = out.write_all(text.as_bytes());
    let _ = out.flush();
    Ok(Value::number(text.len() as f64))
}

fn sprintf(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = format_printf(ctx, args)?;
    Ok(Value::Str(ctx.intern(&text)))
}

/// A `printf`-style formatter covering the conversions upstream's own tests
/// use: `%d`, `%i`, `%u`, `%x`, `%X`, `%o`, `%b`, `%f`, `%e`, `%g`, `%s`, `%c`
/// and `%%`, with width, precision, and the `-`, `0`, `+` and space flags.
fn format_printf(ctx: &mut Context, args: &[Value]) -> JsResult<String> {
    let fmt = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let mut out = String::new();
    let mut arg = 1usize;
    let chars: Vec<char> = fmt.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        if chars[i] != '%' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= chars.len() {
            break;
        }
        if chars[i] == '%' {
            out.push('%');
            i += 1;
            continue;
        }

        // Flags.
        let (mut left, mut zero, mut plus, mut space, mut alt) =
            (false, false, false, false, false);
        while i < chars.len() {
            match chars[i] {
                '-' => left = true,
                '0' => zero = true,
                '+' => plus = true,
                ' ' => space = true,
                '#' => alt = true,
                _ => break,
            }
            i += 1;
        }
        // Width, possibly taken from an argument.
        let mut width = 0usize;
        if i < chars.len() && chars[i] == '*' {
            i += 1;
            let v = args.get(arg).cloned().unwrap_or(Value::Undefined);
            arg += 1;
            width = ctx.to_integer_or_infinity(&v)?.max(0.0) as usize;
        } else {
            while i < chars.len() && chars[i].is_ascii_digit() {
                width = width * 10 + chars[i].to_digit(10).unwrap() as usize;
                i += 1;
            }
        }
        // Precision.
        let mut precision: Option<usize> = None;
        if i < chars.len() && chars[i] == '.' {
            i += 1;
            let mut p = 0usize;
            if i < chars.len() && chars[i] == '*' {
                i += 1;
                let v = args.get(arg).cloned().unwrap_or(Value::Undefined);
                arg += 1;
                p = ctx.to_integer_or_infinity(&v)?.max(0.0) as usize;
            } else {
                while i < chars.len() && chars[i].is_ascii_digit() {
                    p = p * 10 + chars[i].to_digit(10).unwrap() as usize;
                    i += 1;
                }
            }
            precision = Some(p);
        }
        // `l`, `ll`, `z` and `j` select 64-bit width; the rest are accepted and
        // ignored.
        let mut wide = false;
        while i < chars.len() && matches!(chars[i], 'l' | 'h' | 'z' | 'j' | 't' | 'L') {
            if matches!(chars[i], 'l' | 'z' | 'j') {
                wide = true;
            }
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let conv = chars[i];
        i += 1;

        let value = args.get(arg).cloned().unwrap_or(Value::Undefined);
        arg += 1;

        let mut body = match conv {
            'd' | 'i' if value.is_bigint() => {
                let b = ctx.to_bigint(&value)?;
                b.to_string_radix(10)
            }
            'd' | 'i' => {
                let n = ctx.to_integer_or_infinity(&value)?;
                let mut s = format!("{}", n as i64);
                if n >= 0.0 {
                    if plus {
                        s.insert(0, '+');
                    } else if space {
                        s.insert(0, ' ');
                    }
                }
                s
            }
            // A BigInt keeps its full width rather than being truncated to 32
            // bits, which is the whole point of passing one.
            'u' | 'x' | 'X' | 'o' | 'b' if value.is_bigint() => {
                let b = ctx.to_bigint(&value)?;
                let radix = match conv {
                    'x' | 'X' => 16,
                    'o' => 8,
                    'b' => 2,
                    _ => 10,
                };
                let s = b.to_string_radix(radix);
                if conv == 'X' {
                    s.to_uppercase()
                } else {
                    s
                }
            }
            // At 64-bit width a negative value shows its full two's-complement
            // form, which is what `%lx` is asked for.
            'u' | 'x' | 'X' | 'o' | 'b' if wide => {
                let n = ctx.to_integer_or_infinity(&value)? as i64 as u64;
                let s = match conv {
                    'x' | 'X' => format!("{n:x}"),
                    'o' => format!("{n:o}"),
                    'b' => format!("{n:b}"),
                    _ => format!("{n}"),
                };
                if conv == 'X' {
                    s.to_uppercase()
                } else {
                    s
                }
            }
            'u' => format!("{}", ctx.to_uint32(&value)?),
            'x' => format!("{:x}", ctx.to_uint32(&value)?),
            'X' => format!("{:X}", ctx.to_uint32(&value)?),
            'o' => format!("{:o}", ctx.to_uint32(&value)?),
            'b' => format!("{:b}", ctx.to_uint32(&value)?),
            'c' => {
                // A number is a code point; a string contributes its first.
                match &value {
                    Value::Str(s) => {
                        quickrs_core::string::JsString::substring(s, 0, 1).to_string_lossy()
                    }
                    _ => {
                        let n = ctx.to_uint32(&value)?;
                        char::from_u32(n).map(String::from).unwrap_or_default()
                    }
                }
            }
            'f' | 'F' => {
                let n = ctx.to_number(&value)?;
                quickrs_core::num::dtoa::to_fixed(n, precision.unwrap_or(6))
            }
            'e' | 'E' => {
                let n = ctx.to_number(&value)?;
                let s = quickrs_core::num::dtoa::to_exponential(n, Some(precision.unwrap_or(6)));
                if conv == 'E' {
                    s.to_uppercase()
                } else {
                    s
                }
            }
            'g' | 'G' => {
                let n = ctx.to_number(&value)?;
                let p = precision.unwrap_or(6).max(1);
                let s = quickrs_core::num::dtoa::to_precision(n, p);
                if conv == 'G' {
                    s.to_uppercase()
                } else {
                    s
                }
            }
            's' => {
                let mut s = crate::display(ctx, &value)?;
                if let Some(p) = precision {
                    s.truncate(p);
                }
                s
            }
            other => {
                // An unknown conversion is emitted literally, with its `%`.
                arg -= 1;
                format!("%{other}")
            }
        };

        // `#` prefixes the radix, which only the integer conversions carry.
        if alt {
            match conv {
                'x' => body.insert_str(0, "0x"),
                'X' => body.insert_str(0, "0X"),
                'o' => body.insert(0, '0'),
                'b' => body.insert_str(0, "0b"),
                _ => {}
            }
        }

        // Zero padding only applies to the numeric conversions and only when
        // the field is not left-aligned.
        if body.len() < width {
            let pad = width - body.len();
            if left {
                body.push_str(&" ".repeat(pad));
            } else if zero
                && matches!(
                    conv,
                    'd' | 'i' | 'u' | 'x' | 'X' | 'o' | 'b' | 'f' | 'e' | 'g'
                )
            {
                let at = usize::from(body.starts_with('-') || body.starts_with('+'));
                body.insert_str(at, &"0".repeat(pad));
            } else {
                body.insert_str(0, &" ".repeat(pad));
            }
        }
        out.push_str(&body);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

/// What a `std` file object wraps.
enum FileHandle {
    /// One of the three standard streams, by descriptor.
    Std(i32),
    /// A real file, held open by index in the context's table.
    Open(usize),
}

/// Build a file object.
///
/// The handle is kept as hidden properties rather than in an internal slot,
/// which keeps the `std` module free of engine-side plumbing.
fn make_file(ctx: &mut Context, handle: FileHandle) -> Gc<JsObject> {
    let f = ctx.new_object();
    let (kind, index) = match handle {
        FileHandle::Std(fd) => (0, fd as i64),
        FileHandle::Open(i) => (1, i as i64),
    };
    ctx.define_value(&f, "__kind", Value::Int(kind), PropFlags::NONE);
    ctx.define_value(&f, "__index", Value::number(index as f64), PropFlags::NONE);

    ctx.define_method(&f, "puts", file_puts, 1, 0);
    ctx.define_method(&f, "write", file_write, 3, 0);
    ctx.define_method(&f, "close", file_close, 0, 0);
    ctx.define_method(&f, "flush", file_flush, 0, 0);
    ctx.define_method(&f, "seek", file_seek, 2, 0);
    ctx.define_method(&f, "tell", file_tell, 0, 0);
    ctx.define_method(&f, "readAsString", file_read_as_string, 1, 0);
    ctx.define_method(&f, "getline", file_getline, 0, 0);
    ctx.define_method(&f, "eof", file_eof, 0, 0);
    ctx.define_method(&f, "printf", file_printf, 1, 0);
    ctx.define_method(&f, "read", file_read, 3, 0);
    ctx.define_method(&f, "readAsArrayBuffer", file_read_as_array_buffer, 0, 0);
    ctx.define_method(&f, "getByte", file_get_byte, 0, 0);
    ctx.define_method(&f, "putByte", file_put_byte, 1, 0);
    ctx.define_method(&f, "error", file_error, 0, 0);
    ctx.define_method(&f, "clearerr", file_clearerr, 0, 0);
    ctx.define_method(&f, "fileno", file_fileno, 0, 0);
    f
}

/// `f.read(buffer, position, length)`: fill part of an `ArrayBuffer`.
///
/// With no length the rest of the buffer is filled, and a position past its end
/// reads nothing -- the clamping upstream does.
fn file_read(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let buffer = args.first().cloned().unwrap_or(Value::Undefined);
    let size = buffer_size(ctx, &buffer)?;
    let pos = match args.get(1) {
        Some(v) => ctx.to_index(v)?.min(size),
        None => 0,
    };
    let len = match args.get(2) {
        Some(v) => ctx.to_index(v)?.min(size - pos),
        None => size - pos,
    };
    let mut scratch = vec![0u8; len];
    let read = with_file(ctx, this, |f| {
        use std::io::Read;
        f.read(&mut scratch)
    })?
    .unwrap_or(0);
    write_bytes(ctx, &buffer, pos, &scratch[..read])?;
    Ok(Value::number(read as f64))
}

/// The byte length of an `ArrayBuffer` or a view over one.
fn buffer_size(ctx: &mut Context, v: &Value) -> JsResult<usize> {
    let Value::Object(o) = v else {
        return ctx.throw_type("expected a buffer");
    };
    let size = match &o.borrow().data {
        quickrs_core::object::ObjectData::Buffer(b) => Some(b.bytes.len()),
        quickrs_core::object::ObjectData::View(_) => None,
        _ => return ctx.throw_type("expected a buffer"),
    };
    Ok(match size {
        Some(n) => n,
        None => ctx.typed_array_length(o),
    })
}

/// `f.readAsArrayBuffer()`: the rest of the file as bytes.
fn file_read_as_array_buffer(
    ctx: &mut Context,
    this: &Value,
    _a: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let bytes = with_file(ctx, this, |f| {
        use std::io::Read;
        let mut v = Vec::new();
        f.read_to_end(&mut v).map(|_| v)
    })?
    .unwrap_or_default();
    let buffer = ctx.new_array_buffer(bytes.len(), false);
    if let quickrs_core::object::ObjectData::Buffer(b) = &mut buffer.borrow_mut().data {
        b.bytes.copy_from_slice(&bytes);
    }
    Ok(Value::Object(buffer))
}

/// `f.getByte()`: one byte, or -1 at end of file.
fn file_get_byte(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let byte = with_file(ctx, this, |f| {
        use std::io::Read;
        let mut b = [0u8; 1];
        f.read(&mut b)
            .map(|n| if n == 1 { b[0] as i32 } else { -1 })
    })?
    .unwrap_or(-1);
    Ok(Value::Int(byte))
}

/// `f.putByte(b)`.
fn file_put_byte(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let v = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))? as u8;
    if std_stream(ctx, this)?.is_some() {
        let text = (v as char).to_string();
        write_text(ctx, this, &text)?;
        return Ok(Value::Int(0));
    }
    with_file(ctx, this, |f| {
        use std::io::Write;
        f.write_all(&[v])
    })?;
    Ok(Value::Int(0))
}

/// `f.error()`: this engine reports errors by throwing, so there is never a
/// sticky error flag to read.
fn file_error(_ctx: &mut Context, _this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    Ok(Value::Int(0))
}

fn file_clearerr(_ctx: &mut Context, _this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    Ok(Value::Undefined)
}

/// `f.fileno()`.
fn file_fileno(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    if let Some(fd) = std_stream(ctx, this)? {
        return Ok(Value::Int(fd));
    }
    let index = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__index")))?;
    let i = ctx.to_length(&index)? as i32;
    // A descriptor the host can use; the three standard ones are taken.
    Ok(Value::Int(i + 3))
}

/// Copy bytes into an `ArrayBuffer` or typed array at `pos`.
pub(crate) fn copy_into_buffer(
    ctx: &mut Context,
    target: &Value,
    pos: usize,
    bytes: &[u8],
) -> JsResult<()> {
    write_bytes(ctx, target, pos, bytes)
}

fn write_bytes(ctx: &mut Context, target: &Value, pos: usize, bytes: &[u8]) -> JsResult<()> {
    let Value::Object(o) = target else {
        return ctx.throw_type("expected an ArrayBuffer");
    };
    let buffer = match &o.borrow().data {
        quickrs_core::object::ObjectData::Buffer(_) => o.clone(),
        quickrs_core::object::ObjectData::View(v) => v.buffer.clone(),
        _ => return ctx.throw_type("expected an ArrayBuffer"),
    };
    if let quickrs_core::object::ObjectData::Buffer(b) = &mut buffer.borrow_mut().data {
        let end = (pos + bytes.len()).min(b.bytes.len());
        if pos < end {
            b.bytes[pos..end].copy_from_slice(&bytes[..end - pos]);
        }
    }
    Ok(())
}

/// The open files a context holds, addressed by the index stored on the file
/// object.
struct OpenFiles {
    files: Vec<Option<std::fs::File>>,
}

thread_local! {
    static OPEN_FILES: std::cell::RefCell<OpenFiles> =
        const { std::cell::RefCell::new(OpenFiles { files: Vec::new() }) };
}

fn register_file(f: std::fs::File) -> usize {
    OPEN_FILES.with(|o| {
        let mut o = o.borrow_mut();
        o.files.push(Some(f));
        o.files.len() - 1
    })
}

/// Run `body` against an open file, or report that it is closed.
fn with_file<T>(
    ctx: &mut Context,
    this: &Value,
    body: impl FnOnce(&mut std::fs::File) -> std::io::Result<T>,
) -> JsResult<Option<T>> {
    let kind = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__kind")))?;
    if ctx.to_int32(&kind)? == 0 {
        // A standard stream is not a real file here.
        return Ok(None);
    }
    let index = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__index")))?;
    let i = ctx.to_length(&index)? as usize;
    let r = OPEN_FILES.with(|o| {
        let mut o = o.borrow_mut();
        o.files.get_mut(i).and_then(|s| s.as_mut()).map(body)
    });
    match r {
        Some(Ok(v)) => Ok(Some(v)),
        Some(Err(e)) => Err(ctx.make_error(
            quickrs_core::context::ErrorKind::Internal,
            &format!("I/O error: {e}"),
        )),
        None => ctx.throw_type("the file is closed"),
    }
}

/// Which standard stream a file object refers to, if any.
fn std_stream(ctx: &mut Context, this: &Value) -> JsResult<Option<i32>> {
    let kind = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__kind")))?;
    if ctx.to_int32(&kind)? != 0 {
        return Ok(None);
    }
    let index = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__index")))?;
    Ok(Some(ctx.to_int32(&index)?))
}

fn file_puts(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    // Every argument is written in turn, which is what lets `puts(line, "\n")`
    // stand in for a formatted write.
    for a in args {
        let s = ctx.to_rust_string(a)?;
        write_text(ctx, this, &s)?;
    }
    Ok(Value::Undefined)
}

fn file_printf(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = format_printf(ctx, args)?;
    write_text(ctx, this, &text)?;
    Ok(Value::number(text.len() as f64))
}

fn write_text(ctx: &mut Context, this: &Value, text: &str) -> JsResult<()> {
    if let Some(fd) = std_stream(ctx, this)? {
        let bytes = text.as_bytes();
        if fd == 2 {
            let _ = std::io::stderr().write_all(bytes);
        } else {
            let mut out = std::io::stdout();
            let _ = out.write_all(bytes);
            let _ = out.flush();
        }
        return Ok(());
    }
    with_file(ctx, this, |f| f.write_all(text.as_bytes()))?;
    Ok(())
}

fn file_write(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    // `write(buffer, position, length)` takes a typed array, an array buffer,
    // or a string, whose bytes are written as they stand.
    let buffer = args.first().cloned().unwrap_or(Value::Undefined);
    let bytes = match &buffer {
        Value::Str(s) => s.to_string_lossy().into_bytes(),
        other => read_bytes(ctx, other)?,
    };
    let pos = match args.get(1) {
        Some(v) => ctx.to_index(v)?,
        None => 0,
    };
    let len = match args.get(2) {
        Some(v) => ctx.to_index(v)?,
        None => bytes.len().saturating_sub(pos),
    };
    let end = (pos + len).min(bytes.len());
    let slice = &bytes[pos.min(end)..end];
    if std_stream(ctx, this)?.is_some() {
        let _ = std::io::stdout().write_all(slice);
        return Ok(Value::number(slice.len() as f64));
    }
    with_file(ctx, this, |f| f.write_all(slice))?;
    Ok(Value::number(slice.len() as f64))
}

/// The bytes of a typed array or array buffer.
pub(crate) fn buffer_bytes(ctx: &mut Context, v: &Value) -> JsResult<Vec<u8>> {
    read_bytes(ctx, v)
}

fn read_bytes(ctx: &mut Context, v: &Value) -> JsResult<Vec<u8>> {
    let Value::Object(o) = v else {
        return ctx.throw_type("expected a buffer");
    };
    // A bare `ArrayBuffer` is read straight out of its storage; a view is read
    // element by element, which keeps this independent of its type.
    let raw = match &o.borrow().data {
        quickrs_core::object::ObjectData::Buffer(b) => Some(b.bytes.to_vec()),
        _ => None,
    };
    if let Some(bytes) = raw {
        return Ok(bytes);
    }
    let len = ctx.typed_array_length(o);
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let item = ctx.typed_array_get(o, i).unwrap_or(Value::Int(0));
        out.push(ctx.to_uint32(&item)? as u8);
    }
    Ok(out)
}

fn file_close(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    if std_stream(ctx, this)?.is_some() {
        // The three standard streams outlive any script, so closing one is an
        // error rather than a silent no-op.
        return Err(ctx.make_error(quickrs_core::context::ErrorKind::Type, "cannot close stdio"));
    }
    let index = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__index")))?;
    let i = ctx.to_length(&index)? as usize;
    OPEN_FILES.with(|o| {
        if let Some(slot) = o.borrow_mut().files.get_mut(i) {
            *slot = None;
        }
    });
    Ok(Value::Int(0))
}

fn file_flush(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    if std_stream(ctx, this)?.is_some() {
        let _ = std::io::stdout().flush();
        return Ok(Value::Undefined);
    }
    with_file(ctx, this, |f| f.flush())?;
    Ok(Value::Undefined)
}

fn file_seek(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let offset = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))? as i64;
    let whence = match args.get(1) {
        Some(v) => ctx.to_int32(v)?,
        None => 0,
    };
    let from = match whence {
        1 => SeekFrom::Current(offset),
        2 => SeekFrom::End(offset),
        _ => SeekFrom::Start(offset.max(0) as u64),
    };
    with_file(ctx, this, |f| f.seek(from))?;
    Ok(Value::Int(0))
}

fn file_tell(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let p = with_file(ctx, this, |f| f.stream_position())?;
    Ok(Value::number(p.unwrap_or(0) as f64))
}

fn file_read_as_string(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    if std_stream(ctx, this)? == Some(0) {
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        return Ok(Value::Str(ctx.intern(&s)));
    }
    let s = with_file(ctx, this, |f| {
        let mut s = String::new();
        f.read_to_string(&mut s).map(|_| s)
    })?;
    Ok(Value::Str(ctx.intern(&s.unwrap_or_default())))
}

fn file_getline(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    if std_stream(ctx, this)? == Some(0) {
        let mut line = String::new();
        let n = std::io::stdin().read_line(&mut line).unwrap_or(0);
        if n == 0 {
            return Ok(Value::Null);
        }
        // The terminator is not part of the line.
        while line.ends_with('\n') || line.ends_with('\r') {
            line.pop();
        }
        return Ok(Value::Str(ctx.intern(&line)));
    }
    // Reading a line byte by byte keeps the file position exact.
    let line = with_file(ctx, this, |f| {
        let mut buf = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            match f.read(&mut byte) {
                Ok(0) => break,
                Ok(_) => {
                    if byte[0] == b'\n' {
                        break;
                    }
                    buf.push(byte[0]);
                }
                Err(e) => return Err(e),
            }
        }
        Ok(buf)
    })?;
    match line {
        Some(b) if b.is_empty() => Ok(Value::Null),
        Some(b) => Ok(Value::Str(ctx.intern(&String::from_utf8_lossy(&b)))),
        None => Ok(Value::Null),
    }
}

fn file_eof(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    // Position at or past the end means end of file.
    let at_end = with_file(ctx, this, |f| {
        let pos = f.stream_position()?;
        let len = f.metadata()?.len();
        Ok(pos >= len)
    })?;
    Ok(Value::Bool(at_end.unwrap_or(false)))
}

fn open(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let path = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let mode = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_rust_string(v)?,
        _ => "r".to_string(),
    };
    let mut opts = std::fs::OpenOptions::new();
    match mode.chars().next().unwrap_or('r') {
        'r' => {
            opts.read(true);
            if mode.contains('+') {
                opts.write(true);
            }
        }
        'w' => {
            opts.write(true).create(true).truncate(true);
            if mode.contains('+') {
                opts.read(true);
            }
        }
        'a' => {
            opts.append(true).create(true);
            if mode.contains('+') {
                opts.read(true);
            }
        }
        _ => {
            opts.read(true);
        }
    }
    match opts.open(&path) {
        Ok(f) => {
            let i = register_file(f);
            Ok(Value::Object(make_file(ctx, FileHandle::Open(i))))
        }
        // `std.open` reports failure as `null` rather than throwing.
        Err(_) => Ok(Value::Null),
    }
}

fn tmpfile(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    // A temporary file is created with a unique name and removed by the caller;
    // `std::env::temp_dir` gives a directory the process may write to.
    let mut path = std::env::temp_dir();
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    path.push(format!("qjs-rs-{unique}.tmp"));
    match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
    {
        Ok(f) => {
            let i = register_file(f);
            Ok(Value::Object(make_file(ctx, FileHandle::Open(i))))
        }
        Err(_) => Ok(Value::Null),
    }
}

fn load_file(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let path = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    match crate::read_file(&path) {
        Ok(s) => Ok(Value::Str(ctx.intern(&s))),
        Err(_) => Ok(Value::Null),
    }
}

fn write_file(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let path = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let data = args.get(1).cloned().unwrap_or(Value::Undefined);
    // A typed array or buffer is written as bytes; anything else as its text.
    let bytes = match &data {
        Value::Object(o)
            if matches!(
                o.borrow().data,
                quickrs_core::object::ObjectData::Buffer(_)
                    | quickrs_core::object::ObjectData::View(_)
            ) =>
        {
            read_bytes(ctx, &data)?
        }
        _ => ctx.to_rust_string(&data)?.into_bytes(),
    };
    match std::fs::write(&path, &bytes) {
        Ok(()) => Ok(Value::Int(0)),
        Err(_) => Ok(Value::Int(-1)),
    }
}

fn exit(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let code = match args.first() {
        Some(v) => ctx.to_int32(v)?,
        None => 0,
    };
    std::process::exit(code);
}

fn gc(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    ctx.heap.collect();
    Ok(Value::Undefined)
}

fn getenv(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let name = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    Ok(match std::env::var(&name) {
        Ok(v) => Value::Str(ctx.intern(&v)),
        Err(_) => Value::Undefined,
    })
}

fn eval_script(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let source = args.first().cloned().unwrap_or(Value::Undefined);
    let options = args.get(1).cloned().unwrap_or(Value::Undefined);
    let option = |ctx: &mut Context, name: &str| -> JsResult<bool> {
        if !options.is_object() {
            return Ok(false);
        }
        let key = PropKey::from_string(&ctx.intern(name));
        Ok(ctx.get_property(&options, &key)?.to_boolean())
    };

    // `eval_function` turns a compiled object back into a callable; without it
    // the argument is source text.
    if option(ctx, "eval_function")? {
        let text = crate::bjson::bytecode_source_of(ctx, &source)
            .ok_or_else(|| ctx.type_error("not a compiled function"))?;
        return ctx.eval(&text);
    }
    let src = ctx.to_rust_string(&source)?;
    if option(ctx, "compile_only")? {
        // Compilation is checked now; the result is an opaque object that only
        // `bjson` and `eval_function` understand.
        ctx.eval(&format!("(function () {{ {src} }})"))?;
        return Ok(crate::bjson::make_bytecode_object(ctx, &src));
    }
    // An evaluation the host started is a boundary: an interruption that
    // escapes it stops being uncatchable, so the caller may handle it like any
    // other error.
    ctx.eval(&src).map_err(|e| {
        ctx.set_uncatchable(&e, false);
        e
    })
}

/// `std.parseExtJSON`, which accepts the relaxed JSON upstream allows.
///
/// Only strict JSON is supported here; the extensions -- comments, trailing
/// commas, unquoted keys -- are not.
fn parse_ext_json(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let src = args.first().cloned().unwrap_or(Value::Undefined);
    let json = ctx.get_property(
        &Value::Object(ctx.global()),
        &PropKey::from_string(&ctx.intern("JSON")),
    )?;
    let parse = ctx.get_property(&json, &PropKey::from_string(&ctx.intern("parse")))?;
    ctx.call(parse, json, &[src])
}

/// `std.setenv(name, value)`.
fn setenv(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let name = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let value = ctx.to_rust_string(args.get(1).unwrap_or(&Value::Undefined))?;
    // Safety: the engine is single-threaded here, which is the condition the
    // platform attaches to changing the environment.
    unsafe { std::env::set_var(name, value) };
    Ok(Value::Undefined)
}

/// `std.unsetenv(name)`.
fn unsetenv(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let name = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    unsafe { std::env::remove_var(name) };
    Ok(Value::Undefined)
}

/// `std.getenviron()`: the whole environment as an object.
fn getenviron(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let out = ctx.new_object();
    for (k, v) in std::env::vars() {
        let value = Value::Str(ctx.intern(&v));
        ctx.define_value(&out, &k, value, PropFlags::C_W_E);
    }
    Ok(Value::Object(out))
}

/// `std.strerror(errno)`.
fn strerror(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let n = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let text = std::io::Error::from_raw_os_error(n).to_string();
    Ok(Value::Str(ctx.intern(&text)))
}

/// `std.loadScript(filename)`: read a file and evaluate it as a script.
fn load_script(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let name = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let source = std::fs::read_to_string(&name).map_err(|e| {
        ctx.make_error(
            quickrs_core::context::ErrorKind::Reference,
            &format!("cannot load '{name}': {e}"),
        )
    })?;
    ctx.eval_named(&source, quickrs_core::ast::SourceType::Script, &name)
}

/// `std.popen(command, mode)`: run a shell command and pipe its input or
/// output. The pipe is one-directional, so the mode must be `r` or `w`.
fn popen(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    use std::process::{Command, Stdio};
    let command = ctx.to_rust_string(args.first().unwrap_or(&Value::Undefined))?;
    let mode = ctx.to_rust_string(args.get(1).unwrap_or(&Value::Undefined))?;
    let reading = match mode.as_str() {
        "r" => true,
        "w" => false,
        _ => {
            return Err(ctx.make_error(quickrs_core::context::ErrorKind::Type, "invalid file mode"))
        }
    };

    let shell = if cfg!(windows) { "cmd" } else { "sh" };
    let flag = if cfg!(windows) { "/C" } else { "-c" };
    let mut cmd = Command::new(shell);
    cmd.arg(flag).arg(&command);
    if reading {
        cmd.stdout(Stdio::piped());
    } else {
        cmd.stdin(Stdio::piped());
    }
    let child = cmd.spawn().map_err(|e| {
        ctx.make_error(
            quickrs_core::context::ErrorKind::Internal,
            &format!("cannot run '{command}': {e}"),
        )
    })?;

    // The output is captured into a temporary file, which gives the result the
    // same seekable interface every other `std` file has.
    let mut path = std::env::temp_dir();
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    path.push(format!("qjs-rs-pipe-{unique}.tmp"));
    let mut temp = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .map_err(|e| {
            ctx.make_error(
                quickrs_core::context::ErrorKind::Internal,
                &format!("cannot create a pipe buffer: {e}"),
            )
        })?;
    let _ = std::fs::remove_file(&path);
    let output = child.wait_with_output().map_err(|e| {
        ctx.make_error(
            quickrs_core::context::ErrorKind::Internal,
            &format!("cannot run '{command}': {e}"),
        )
    })?;
    if reading {
        use std::io::{Seek, SeekFrom, Write};
        temp.write_all(&output.stdout).ok();
        temp.seek(SeekFrom::Start(0)).ok();
    }
    let index = register_file(temp);
    Ok(Value::Object(make_file(ctx, FileHandle::Open(index))))
}

/// `std.fdopen(fd, mode)`: wrap a descriptor the `os` module handed out.
#[cfg(unix)]
fn fdopen(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    use std::os::fd::FromRawFd;
    let fd = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let mode = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_rust_string(v)?,
        _ => "r".to_string(),
    };
    if mode.is_empty() || !mode.starts_with(['r', 'w', 'a']) {
        return Err(ctx.make_error(quickrs_core::context::ErrorKind::Type, "invalid file mode"));
    }
    // The file takes ownership of the descriptor, as `fdopen` does.
    let f = unsafe { std::fs::File::from_raw_fd(fd) };
    let index = register_file(f);
    Ok(Value::Object(make_file(ctx, FileHandle::Open(index))))
}

#[cfg(not(unix))]
fn fdopen(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    ctx.throw_type("fdopen is not supported on this platform")
}
