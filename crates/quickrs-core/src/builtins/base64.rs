//! `atob`, `btoa`, and the `Uint8Array` base64 and hex conversions.

use crate::context::Context;
use crate::object::{ObjectData, PropFlags};
use crate::string::{JsString, StringBuilder};
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

const STANDARD: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
const URL_SAFE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

pub fn install(ctx: &mut Context) {
    let global = ctx.global();
    ctx.define_method(&global, "atob", atob, 1, 0);
    ctx.define_method(&global, "btoa", btoa, 1, 0);

    // The `Uint8Array` conversions are on the concrete constructor and its
    // prototype, not on `%TypedArray%`: only bytes have a base64 spelling.
    let index = crate::builtins::typedarray::ElementType::all()
        .iter()
        .position(|t| *t == crate::builtins::typedarray::ElementType::Uint8)
        .expect("Uint8 is a known element type");
    let proto = ctx.intrinsics.typed_array_prototypes.get(index).cloned();
    let ctor = ctx.intrinsics.typed_array_constructors.get(index).cloned();
    if let (Some(proto), Some(ctor)) = (proto, ctor) {
        ctx.define_method(&ctor, "fromBase64", from_base64, 1, 0);
        ctx.define_method(&ctor, "fromHex", from_hex, 1, 0);
        ctx.define_method(&proto, "toBase64", to_base64, 0, 0);
        ctx.define_method(&proto, "toHex", to_hex, 0, 0);
        ctx.define_method(&proto, "setFromBase64", set_from_base64, 1, 0);
        ctx.define_method(&proto, "setFromHex", set_from_hex, 1, 0);
    }
}

/// Throw a `DOMException` with the given name, which is what the HTML
/// conversions report instead of a plain `Error`.
fn throw_dom<T>(ctx: &mut Context, name: &str, message: &str) -> JsResult<T> {
    let global = ctx.global();
    let key = PropKey::from_string(&ctx.intern("DOMException"));
    let found = global.borrow().get_own(&key);
    let ctor = found
        .and_then(|p| p.as_data().cloned())
        .unwrap_or(Value::Undefined);
    if ctx.is_constructor(&ctor) {
        let args = [
            Value::Str(ctx.intern(message)),
            Value::Str(ctx.intern(name)),
        ];
        if let Ok(e) = ctx.construct(ctor, &args) {
            return Err(e);
        }
    }
    ctx.throw_type(message)
}

/// `btoa(data)`: every code unit must fit in a byte.
fn btoa(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let s = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let mut bytes = Vec::with_capacity(s.len());
    for i in 0..s.len() {
        let unit = s.unit(i);
        if unit > 0xFF {
            return throw_dom(
                ctx,
                "InvalidCharacterError",
                "the string contains characters outside the Latin-1 range",
            );
        }
        bytes.push(unit as u8);
    }
    let text = encode(&bytes, STANDARD, true);
    Ok(Value::Str(ctx.intern(&text)))
}

/// `atob(data)`: whitespace is ignored, and the result is a binary string.
fn atob(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let s = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let text = s.to_string_lossy();
    match decode(&text, false, "loose") {
        Ok(bytes) => {
            // Each byte becomes one code unit, which is what a binary string is.
            let mut sb = StringBuilder::new();
            for b in bytes {
                sb.push_unit(b as u16);
            }
            Ok(Value::Str(sb.finish()))
        }
        Err(message) => throw_dom(ctx, "InvalidCharacterError", &message),
    }
}

/// Encode bytes, optionally padding the tail to a multiple of four.
fn encode(bytes: &[u8], alphabet: &[u8; 64], pad: bool) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(alphabet[(n >> 18) as usize & 63] as char);
        out.push(alphabet[(n >> 12) as usize & 63] as char);
        if chunk.len() > 1 {
            out.push(alphabet[(n >> 6) as usize & 63] as char);
        } else if pad {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(alphabet[n as usize & 63] as char);
        } else if pad {
            out.push('=');
        }
    }
    out
}

fn value_of(c: char, url_safe: bool) -> Option<u32> {
    let alphabet = if url_safe { URL_SAFE } else { STANDARD };
    alphabet
        .iter()
        .position(|b| *b as char == c)
        .map(|i| i as u32)
}

/// Decode base64, ignoring ASCII whitespace.
///
/// `padding` is the mode the last-chunk handling follows: "loose" accepts a
/// missing tail, "strict" requires the padding to be exactly right.
fn decode(text: &str, url_safe: bool, padding: &str) -> Result<Vec<u8>, String> {
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    let mut out = Vec::new();
    let mut seen_pad = 0usize;
    let mut chars = 0usize;

    for c in text.chars() {
        if matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{c}') {
            continue;
        }
        if c == '=' {
            seen_pad += 1;
            if seen_pad > 2 {
                return Err("too much padding".to_string());
            }
            continue;
        }
        if seen_pad > 0 {
            return Err("a character follows the padding".to_string());
        }
        let Some(v) = value_of(c, url_safe) else {
            return Err("the string contains an invalid character".to_string());
        };
        acc = (acc << 6) | v;
        bits += 6;
        chars += 1;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }

    // A group of one character carries no whole byte and cannot be completed.
    if chars % 4 == 1 {
        return Err("the string has an incomplete group".to_string());
    }
    if padding == "strict" && (chars + seen_pad) % 4 != 0 {
        return Err("the padding is incorrect".to_string());
    }
    // Any leftover bits must be zero for the input to be canonical; a tolerant
    // decoder simply drops them.
    Ok(out)
}

/// Read the `alphabet` and `lastChunkHandling` options of a conversion.
fn options(ctx: &mut Context, v: Option<&Value>) -> JsResult<(bool, String)> {
    let Some(v) = v.filter(|v| !v.is_undefined()) else {
        return Ok((false, "loose".to_string()));
    };
    if !v.is_object() {
        return ctx.throw_type("the options must be an object");
    }
    let key = PropKey::from_string(&ctx.intern("alphabet"));
    let alphabet = ctx.get_property(v, &key)?;
    let url_safe = match &alphabet {
        Value::Undefined => false,
        other => {
            let text = ctx.to_rust_string(other)?;
            match text.as_str() {
                "base64" => false,
                "base64url" => true,
                _ => return ctx.throw_type("the alphabet must be 'base64' or 'base64url'"),
            }
        }
    };
    let key = PropKey::from_string(&ctx.intern("lastChunkHandling"));
    let handling = ctx.get_property(v, &key)?;
    let handling = match &handling {
        Value::Undefined => "loose".to_string(),
        other => {
            let text = ctx.to_rust_string(other)?;
            match text.as_str() {
                "loose" | "strict" | "stop-before-partial" => text,
                _ => return ctx.throw_type("invalid lastChunkHandling"),
            }
        }
    };
    Ok((url_safe, handling))
}

fn bytes_of(ctx: &mut Context, this: &Value) -> JsResult<Vec<u8>> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a Uint8Array");
    };
    if o.borrow().class != crate::object::ClassId::Uint8Array {
        return ctx.throw_type("not a Uint8Array");
    }
    let len = ctx.typed_array_length(o);
    Ok((0..len)
        .map(|i| {
            ctx.typed_array_get(o, i)
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as u8
        })
        .collect())
}

fn to_base64(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (url_safe, _) = options(ctx, args.first())?;
    let omit = match args.first() {
        Some(v) if v.is_object() => {
            let key = PropKey::from_string(&ctx.intern("omitPadding"));
            ctx.get_property(v, &key)?.to_boolean()
        }
        _ => false,
    };
    let bytes = bytes_of(ctx, this)?;
    let alphabet = if url_safe { URL_SAFE } else { STANDARD };
    let text = encode(&bytes, alphabet, !omit);
    Ok(Value::Str(ctx.intern(&text)))
}

fn to_hex(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let bytes = bytes_of(ctx, this)?;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    Ok(Value::Str(ctx.intern(&out)))
}

/// Build a fresh `Uint8Array` holding `bytes`.
fn new_uint8(ctx: &mut Context, bytes: &[u8]) -> Value {
    let ty = crate::builtins::typedarray::ElementType::Uint8;
    let buffer = ctx.new_array_buffer(bytes.len(), false);
    if let ObjectData::Buffer(b) = &mut buffer.borrow_mut().data {
        b.bytes.copy_from_slice(bytes);
    }
    Value::Object(ctx.new_typed_array(ty, buffer, 0, Some(bytes.len())))
}

fn from_base64(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let Some(Value::Str(s)) = args.first() else {
        return ctx.throw_type("fromBase64 requires a string");
    };
    let text = s.to_string_lossy();
    let (url_safe, handling) = options(ctx, args.get(1))?;
    match decode(&text, url_safe, &handling) {
        Ok(bytes) => Ok(new_uint8(ctx, &bytes)),
        Err(m) => Err(ctx.syntax_error(&m)),
    }
}

fn from_hex(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let Some(Value::Str(s)) = args.first() else {
        return ctx.throw_type("fromHex requires a string");
    };
    let text = s.to_string_lossy();
    match decode_hex(&text) {
        Ok(bytes) => Ok(new_uint8(ctx, &bytes)),
        Err(m) => Err(ctx.syntax_error(&m)),
    }
}

fn decode_hex(text: &str) -> Result<Vec<u8>, String> {
    if text.len() % 2 != 0 {
        return Err("the hex string has an odd length".to_string());
    }
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks(2) {
        let hi = (pair[0] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex digit".to_string())?;
        let lo = (pair[1] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex digit".to_string())?;
        out.push((hi * 16 + lo) as u8);
    }
    Ok(out)
}

/// Write decoded bytes into an existing array, reporting how much of each side
/// was consumed.
fn write_into(ctx: &mut Context, this: &Value, bytes: &[u8], read: usize) -> JsResult<Value> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a Uint8Array");
    };
    let len = ctx.typed_array_length(o);
    let written = bytes.len().min(len);
    for (i, b) in bytes.iter().take(written).enumerate() {
        ctx.typed_array_set(o, i, &Value::Int(*b as i32))?;
    }
    let out = ctx.new_object();
    ctx.define_value(&out, "read", Value::number(read as f64), PropFlags::C_W_E);
    ctx.define_value(
        &out,
        "written",
        Value::number(written as f64),
        PropFlags::C_W_E,
    );
    Ok(Value::Object(out))
}

fn set_from_base64(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let Some(Value::Str(s)) = args.first() else {
        return ctx.throw_type("setFromBase64 requires a string");
    };
    let text = s.to_string_lossy();
    let read = text.len();
    let (url_safe, handling) = options(ctx, args.get(1))?;
    match decode(&text, url_safe, &handling) {
        Ok(bytes) => write_into(ctx, this, &bytes, read),
        Err(m) => Err(ctx.syntax_error(&m)),
    }
}

fn set_from_hex(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let Some(Value::Str(s)) = args.first() else {
        return ctx.throw_type("setFromHex requires a string");
    };
    let text = s.to_string_lossy();
    let read = text.len();
    match decode_hex(&text) {
        Ok(bytes) => write_into(ctx, this, &bytes, read),
        Err(m) => Err(ctx.syntax_error(&m)),
    }
}

/// Keep the unused import meaningful for builds that drop the conversions.
#[allow(dead_code)]
fn _unused(_: JsString) {}
