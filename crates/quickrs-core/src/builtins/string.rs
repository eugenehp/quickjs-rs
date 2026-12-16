//! `String`, `String.prototype` and the string iterator.
//!
//! Every method works in UTF-16 code units, which is the unit JavaScript
//! exposes, so an astral character counts as two except where the method is
//! explicitly code-point-aware (`codePointAt`, `fromCodePoint`, iteration).

use crate::context::Context;
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags};
use crate::string::{JsStr, JsString, StringBuilder};
use crate::sys::fmath;
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .string_prototype
        .clone()
        .expect("installed during bootstrap");

    ctx.define_value(&proto, "length", Value::Int(0), PropFlags::NONE);
    ctx.define_method(&proto, "charAt", char_at, 1, 0);
    ctx.define_method(&proto, "charCodeAt", char_code_at, 1, 0);
    ctx.define_method(&proto, "codePointAt", code_point_at, 1, 0);
    ctx.define_method(&proto, "at", at, 1, 0);
    ctx.define_method(&proto, "indexOf", index_of, 1, FORWARD);
    ctx.define_method(&proto, "lastIndexOf", index_of, 1, BACKWARD);
    ctx.define_method(&proto, "includes", contains, 1, INCLUDES);
    ctx.define_method(&proto, "startsWith", contains, 1, STARTS_WITH);
    ctx.define_method(&proto, "endsWith", contains, 1, ENDS_WITH);
    ctx.define_method(&proto, "slice", slice, 2, 0);
    ctx.define_method(&proto, "substring", substring, 2, 0);
    ctx.define_method(&proto, "substr", substr, 2, 0);
    ctx.define_method(&proto, "concat", concat, 1, 0);
    ctx.define_method(&proto, "repeat", repeat, 1, 0);
    ctx.define_method(&proto, "padStart", pad, 1, START);
    ctx.define_method(&proto, "padEnd", pad, 1, END);
    ctx.define_method(&proto, "trim", trim, 0, BOTH);
    ctx.define_method(&proto, "trimStart", trim, 0, START);
    ctx.define_method(&proto, "trimEnd", trim, 0, END);
    ctx.define_method(&proto, "toLowerCase", change_case, 0, LOWER);
    ctx.define_method(&proto, "toUpperCase", change_case, 0, UPPER);
    ctx.define_method(&proto, "toLocaleLowerCase", change_case, 0, LOWER);
    ctx.define_method(&proto, "toLocaleUpperCase", change_case, 0, UPPER);
    ctx.define_method(&proto, "split", split, 2, 0);
    ctx.define_method(&proto, "replace", replace, 2, ONCE);
    ctx.define_method(&proto, "replaceAll", replace, 2, ALL);
    ctx.define_method(&proto, "match", pattern_method, 1, MATCH);
    ctx.define_method(&proto, "matchAll", pattern_method, 1, MATCH_ALL);
    ctx.define_method(&proto, "search", pattern_method, 1, SEARCH);
    ctx.define_method(&proto, "localeCompare", locale_compare, 1, 0);
    #[cfg(feature = "unicode-normalize")]
    ctx.define_method(&proto, "normalize", normalize, 0, 0);
    ctx.define_method(&proto, "isWellFormed", well_formed, 0, IS_WELL_FORMED);
    ctx.define_method(&proto, "toWellFormed", well_formed, 0, TO_WELL_FORMED);
    // Annex B aliases.
    ctx.define_method(&proto, "trimLeft", trim, 0, START);
    ctx.define_method(&proto, "trimRight", trim, 0, END);
    ctx.define_method(&proto, "toString", value_of, 0, 0);
    ctx.define_method(&proto, "valueOf", value_of, 0, 0);

    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    ctx.define_symbol_method(&proto, sym, "[Symbol.iterator]", iterator, 0, 0);
    install_iterator_prototype(ctx);

    let ctor = ctx.new_constructor("String", string_constructor, 1, &proto, 0);
    ctx.define_method(&ctor, "fromCharCode", from_char_code, 1, 0);
    ctx.define_method(&ctor, "fromCodePoint", from_code_point, 1, 0);
    ctx.define_method(&ctor, "raw", raw, 1, 0);
}

const FORWARD: i32 = 0;
const BACKWARD: i32 = 1;
const INCLUDES: i32 = 0;
const STARTS_WITH: i32 = 1;
const ENDS_WITH: i32 = 2;
const START: i32 = 0;
const END: i32 = 1;
const BOTH: i32 = 2;
const LOWER: i32 = 0;
const UPPER: i32 = 1;
const ONCE: i32 = 0;
const ALL: i32 = 1;
const IS_WELL_FORMED: i32 = 0;
const TO_WELL_FORMED: i32 = 1;

#[cfg(feature = "unicode-normalize")]
/// `String.prototype.normalize`.
///
/// Only the identity case is supported: the generated tables carry no
/// decomposition data, so a request for a form the string is not already in is
/// rejected rather than silently returning unnormalised text.
fn normalize(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let form = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_js_string(v)?.to_string_lossy(),
        _ => "NFC".to_string(),
    };
    let Some(form) = crate::unicode::normalize::Form::parse(&form) else {
        return ctx.throw_range("the normalization form must be NFC, NFD, NFKC or NFKD");
    };
    // Code units become code points first: normalisation is defined over code
    // points, and a surrogate pair has to travel as one. An unpaired surrogate
    // is left exactly as it is, which every form does anyway.
    let mut cps: Vec<u32> = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let c = s.unit(i) as u32;
        if (0xD800..0xDC00).contains(&c) && i + 1 < s.len() {
            let low = s.unit(i + 1) as u32;
            if (0xDC00..0xE000).contains(&low) {
                cps.push(0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00));
                i += 2;
                continue;
            }
        }
        cps.push(c);
        i += 1;
    }
    if crate::unicode::normalize::is_trivially_normalized(&cps, form) {
        return Ok(Value::Str(s));
    }
    let out = crate::unicode::normalize::normalize(&cps, form);
    let mut builder = StringBuilder::with_capacity(out.len());
    for cp in out {
        // A lone surrogate is pushed as the code unit it is; `push_code_point`
        // is for scalar values.
        if (0xD800..0xE000).contains(&cp) {
            builder.push_unit(cp as u16);
        } else {
            builder.push_code_point(cp);
        }
    }
    Ok(Value::Str(builder.finish()))
}

/// `isWellFormed` and `toWellFormed`, which deal with unpaired surrogates.
fn well_formed(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let mut out = StringBuilder::with_capacity(s.len());
    let mut ok = true;
    let mut i = 0;
    while i < s.len() {
        let c = s.unit(i);
        let paired = (0xD800..0xDC00).contains(&c)
            && i + 1 < s.len()
            && (0xDC00..0xE000).contains(&s.unit(i + 1));
        if paired {
            out.push_unit(c);
            out.push_unit(s.unit(i + 1));
            i += 2;
            continue;
        }
        if (0xD800..0xE000).contains(&c) {
            ok = false;
            // A lone surrogate becomes the replacement character.
            out.push_unit(0xFFFD);
        } else {
            out.push_unit(c);
        }
        i += 1;
    }
    Ok(if magic == IS_WELL_FORMED {
        Value::Bool(ok)
    } else {
        Value::Str(out.finish())
    })
}

const MATCH: i32 = 0;
const MATCH_ALL: i32 = 1;
const SEARCH: i32 = 2;

/// `match`, `matchAll` and `search`, which all hand off to the corresponding
/// well-known symbol on the argument.
fn pattern_method(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    if this.is_nullish() {
        return ctx.throw_type("String.prototype method called on null or undefined");
    }
    let (sym, needs_global) = match magic {
        MATCH => (WellKnownSymbol::Match, false),
        MATCH_ALL => (WellKnownSymbol::MatchAll, true),
        _ => (WellKnownSymbol::Search, false),
    };
    let pattern = args.first().cloned().unwrap_or(Value::Undefined);

    if !pattern.is_nullish() {
        // `matchAll` requires a global pattern, which is the one place the
        // argument is validated before dispatch.
        if needs_global && is_regexp(&pattern) {
            let flags = ctx.get_property(&pattern, &PropKey::from_string(&ctx.intern("flags")))?;
            let flags = ctx.to_js_string(&flags)?;
            if !flags.to_string_lossy().contains('g') {
                return ctx.throw_type("matchAll requires a global regular expression");
            }
        }
        let method = ctx.get_property(&pattern, &PropKey::Sym(ctx.well_known.get(sym).clone()))?;
        if ctx.is_callable(&method) {
            return ctx.call(method, pattern, core::slice::from_ref(this));
        }
    }

    // A non-pattern argument becomes a pattern verbatim, not as a literal: the
    // specification builds `RegExp(arg)`, so `'a.c'.match('.')` matches any
    // character and `'x'.search('+')` is a syntax error.
    let source = if pattern.is_undefined() {
        JsString::empty()
    } else {
        ctx.to_js_string(&pattern)?
    };
    let flags = ctx.intern(if needs_global { "g" } else { "" });
    let re = ctx.new_regexp(source, flags)?;
    let method = ctx.get_property(&re, &PropKey::Sym(ctx.well_known.get(sym).clone()))?;
    ctx.call(method, re, core::slice::from_ref(this))
}

/// True for an object with a compiled pattern.
fn is_regexp(v: &Value) -> bool {
    matches!(v, Value::Object(o)
        if matches!(o.borrow().data, crate::object::ObjectData::RegExp(_)))
}

/// `String(value)` and `new String(value)`.
pub(crate) fn string_constructor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let s = match args.first() {
        None => JsString::empty(),
        // `String(symbol)` is allowed and gives the description form, even
        // though `ToString(symbol)` throws.
        Some(Value::Sym(sym)) if !ctx.is_constructing() => {
            let desc = sym
                .description
                .as_ref()
                .map(|d| d.to_string_lossy())
                .unwrap_or_default();
            ctx.intern(&format!("Symbol({desc})"))
        }
        Some(v) => ctx.to_js_string(v)?,
    };
    if ctx.is_constructing() {
        let boxed = ctx.to_object(&Value::Str(s))?;
        return ctx.finish_fresh_constructor(boxed);
    }
    Ok(Value::Str(s))
}

/// `ToString(this)` for a `String.prototype` method, rejecting null/undefined.
fn this_string(ctx: &mut Context, this: &Value) -> JsResult<JsStr> {
    if this.is_nullish() {
        return ctx.throw_type("String.prototype method called on null or undefined");
    }
    // A `String` wrapper unwraps to its primitive.
    if let Value::Object(o) = this {
        let inner = match &o.borrow().data {
            ObjectData::Primitive(Value::Str(s)) => Some(s.clone()),
            _ => None,
        };
        if let Some(s) = inner {
            return Ok(s);
        }
    }
    ctx.to_js_string(this)
}

fn value_of(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    Ok(Value::Str(this_string(ctx, this)?))
}

/// Only immediate primitive arguments may be folded. In particular pattern
/// operations can dispatch through a user-defined symbol even on a primitive.
pub(crate) fn pure_method(f: crate::object::NativeFn) -> bool {
    [
        char_at as crate::object::NativeFn,
        char_code_at,
        code_point_at,
        index_of,
        contains,
        slice,
        substring,
        substr,
        trim,
        change_case,
        repeat,
    ]
    .iter()
    .any(|x| *x as usize == f as usize)
}
pub(crate) fn bounded_args(f: crate::object::NativeFn, args: &[Value]) -> bool {
    f as usize != repeat as *const () as usize
        || matches!(args,[Value::Int(n)] if (0..=8).contains(n))
}
fn char_at(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let i = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    if i < 0.0 || i >= s.len() as f64 {
        return Ok(Value::Str(JsString::empty()));
    }
    Ok(Value::Str(JsString::substring(
        &s,
        i as usize,
        i as usize + 1,
    )))
}

pub(crate) fn char_code_at(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let i = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    if i < 0.0 || i >= s.len() as f64 {
        return Ok(Value::Float(f64::NAN));
    }
    Ok(Value::Int(s.unit(i as usize) as i32))
}

pub(crate) fn code_point_at(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let i = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    if i < 0.0 || i >= s.len() as f64 {
        return Ok(Value::Undefined);
    }
    match s.code_point_at(i as usize) {
        Some((cp, _)) => Ok(Value::number(cp as f64)),
        None => Ok(Value::Undefined),
    }
}

fn at(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let n = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    let idx = if n < 0.0 { s.len() as f64 + n } else { n };
    if idx < 0.0 || idx >= s.len() as f64 {
        return Ok(Value::Undefined);
    }
    Ok(Value::Str(JsString::substring(
        &s,
        idx as usize,
        idx as usize + 1,
    )))
}

fn index_of(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let needle = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let found = if magic == FORWARD {
        let from = match args.get(1) {
            Some(v) => ctx.to_integer_or_infinity(v)?.max(0.0) as usize,
            None => 0,
        };
        s.index_of(&needle, from)
    } else {
        let from = match args.get(1) {
            Some(v) if !v.is_undefined() => {
                let n = ctx.to_number(v)?;
                if n.is_nan() {
                    s.len()
                } else {
                    n.max(0.0) as usize
                }
            }
            _ => s.len(),
        };
        if needle.len() > s.len() {
            None
        } else {
            s.last_index_of(&needle, from)
        }
    };
    Ok(match found {
        Some(i) => Value::number(i as f64),
        None => Value::Int(-1),
    })
}

fn contains(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    // These three take a string, not a pattern: a regular expression here is
    // a mistake the language reports rather than silently stringifying.
    if let Some(arg) = args.first() {
        if arg.is_object() && {
            let sym = PropKey::Sym(ctx.well_known.get(WellKnownSymbol::Match).clone());
            let matcher = ctx.get_property(arg, &sym)?;
            if matcher.is_undefined() {
                is_regexp(arg)
            } else {
                matcher.to_boolean()
            }
        } {
            return ctx.throw_type("the search argument must not be a regular expression");
        }
    }
    let needle = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let pos = match args.get(1) {
        Some(v) if !v.is_undefined() => {
            // Clamp before integer arithmetic, including +Infinity.
            (ctx.to_integer_or_infinity(v)?.max(0.0) as usize).min(s.len())
        }
        _ => {
            if magic == ENDS_WITH {
                s.len()
            } else {
                0
            }
        }
    };
    let r = match magic {
        INCLUDES => s.index_of(&needle, pos).is_some(),
        STARTS_WITH => {
            needle.len() <= s.len() - pos
                && (0..needle.len()).all(|j| s.unit(pos + j) == needle.unit(j))
        }
        _ => {
            let end = pos.min(s.len());
            end >= needle.len() && {
                let start = end - needle.len();
                (0..needle.len()).all(|j| s.unit(start + j) == needle.unit(j))
            }
        }
    };
    Ok(Value::Bool(r))
}

/// Resolve a possibly-negative index against a length.
fn relative(value: f64, len: usize) -> usize {
    if value < 0.0 {
        (len as f64 + value).max(0.0) as usize
    } else {
        (value as usize).min(len)
    }
}

pub(crate) fn slice(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let len = s.len();
    let start = match args.first() {
        Some(v) if !v.is_undefined() => relative(ctx.to_integer_or_infinity(v)?, len),
        _ => 0,
    };
    let end = match args.get(1) {
        Some(v) if !v.is_undefined() => relative(ctx.to_integer_or_infinity(v)?, len),
        _ => len,
    };
    Ok(Value::Str(if start < end {
        JsString::substring(&s, start, end)
    } else {
        JsString::empty()
    }))
}

/// `substring`, which differs from `slice` in clamping negatives to zero and
/// swapping the bounds when they are reversed.
fn substring(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let len = s.len();
    let clamp = |n: f64| -> usize { n.max(0.0).min(len as f64) as usize };
    let a = match args.first() {
        Some(v) if !v.is_undefined() => clamp(ctx.to_integer_or_infinity(v)?),
        _ => 0,
    };
    let b = match args.get(1) {
        Some(v) if !v.is_undefined() => clamp(ctx.to_integer_or_infinity(v)?),
        _ => len,
    };
    let (start, end) = if a <= b { (a, b) } else { (b, a) };
    Ok(Value::Str(JsString::substring(&s, start, end)))
}

/// `substr`, the Annex B length-taking form.
fn substr(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let len = s.len();
    let start = match args.first() {
        Some(v) => relative(ctx.to_integer_or_infinity(v)?, len),
        None => 0,
    };
    let count = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_integer_or_infinity(v)?.max(0.0) as usize,
        _ => len - start,
    };
    Ok(Value::Str(JsString::substring(&s, start, start + count)))
}

fn concat(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let mut sb = StringBuilder::new();
    sb.push_js_string(&s);
    for a in args {
        let part = ctx.to_js_string(a)?;
        if sb.len() + part.len() > crate::string::MAX_LENGTH {
            return ctx.throw_range("the concatenated string is too long");
        }
        sb.push_js_string(&part);
    }
    Ok(Value::Str(sb.finish()))
}

fn repeat(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let n = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    if n < 0.0 || n.is_infinite() {
        return ctx.throw_range("invalid repeat count");
    }
    if s.is_empty() || n == 1.0 {
        return Ok(Value::Str(s));
    }
    let n = n as usize;
    // Guard against an allocation that cannot succeed.
    if s.len().saturating_mul(n) > crate::string::MAX_LENGTH {
        return ctx.throw_range("repeat count results in an over-long string");
    }
    let mut sb = StringBuilder::with_capacity(s.len() * n);
    for _ in 0..n {
        sb.push_js_string(&s);
    }
    Ok(Value::Str(sb.finish()))
}

fn pad(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let target = ctx.to_length(args.first().unwrap_or(&Value::Undefined))? as usize;
    if target <= s.len() {
        return Ok(Value::Str(s));
    }
    let filler = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_js_string(v)?,
        _ => ctx.intern(" "),
    };
    // Padding with an empty string cannot make progress, so the input is
    // returned unchanged.
    if filler.is_empty() {
        return Ok(Value::Str(s));
    }
    // Checked before anything is reserved, so `padEnd(2147483620)` is a
    // `RangeError` rather than a two-gigabyte allocation. It comes after the
    // empty-filler case, which the specification answers without looking at
    // the length at all.
    if target > crate::string::MAX_LENGTH {
        return ctx.throw_range("padding results in an over-long string");
    }
    let needed = target - s.len();
    let mut padding = StringBuilder::with_capacity(needed);
    while padding.len() < needed {
        padding.push_js_string(&filler);
    }
    let padding = padding.finish();
    let padding = JsString::substring(&padding, 0, needed);

    let mut sb = StringBuilder::with_capacity(target);
    if magic == START {
        sb.push_js_string(&padding);
        sb.push_js_string(&s);
    } else {
        sb.push_js_string(&s);
        sb.push_js_string(&padding);
    }
    Ok(Value::Str(sb.finish()))
}

fn trim(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let is_trim = |u: u16| {
        crate::unicode::is_white_space(u as u32) || crate::unicode::is_line_terminator(u as u32)
    };
    let mut start = 0;
    let mut end = s.len();
    if magic == START || magic == BOTH {
        while start < end && is_trim(s.unit(start)) {
            start += 1;
        }
    }
    if magic == END || magic == BOTH {
        while end > start && is_trim(s.unit(end - 1)) {
            end -= 1;
        }
    }
    Ok(Value::Str(JsString::substring(&s, start, end)))
}

/// `toLowerCase` and `toUpperCase`, using full Unicode case mapping so that
/// one code point can map to several.
fn change_case(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    if let crate::string::Repr::Latin1(bytes) = s.repr() {
        if bytes.is_ascii() {
            let change = if magic == LOWER {
                u8::is_ascii_uppercase
            } else {
                u8::is_ascii_lowercase
            };
            if !bytes.iter().any(change) {
                return Ok(Value::Str(s));
            }
            let mapped = if magic == LOWER {
                bytes.to_ascii_lowercase()
            } else {
                bytes.to_ascii_uppercase()
            };
            return Ok(Value::Str(JsString::from_latin1(mapped)));
        }
    }
    // Final sigma depends on the surrounding cased letters. Keep
    // unpaired UTF-16 surrogates as boundaries and preserve their units.
    if magic == LOWER && (0..s.len()).any(|i| s.unit(i) == 0x03a3) {
        let mut sb = StringBuilder::with_capacity(s.len());
        let mut run = String::new();
        for c in char::decode_utf16(s.to_utf16()) {
            match c {
                Ok(c) => run.push(c),
                Err(e) => {
                    sb.push_str(&run.to_lowercase());
                    run.clear();
                    sb.push_unit(e.unpaired_surrogate())
                }
            }
        }
        sb.push_str(&run.to_lowercase());
        return Ok(Value::Str(sb.finish()));
    }
    let mut sb = StringBuilder::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let (cp, width) = s.code_point_at(i).expect("in range");
        match char::from_u32(cp) {
            Some(c) => {
                if magic == LOWER {
                    for m in c.to_lowercase() {
                        sb.push_char(m);
                    }
                } else {
                    for m in c.to_uppercase() {
                        sb.push_char(m);
                    }
                }
            }
            // An unpaired surrogate has no case mapping and passes through.
            None => sb.push_unit(s.unit(i)),
        }
        i += width;
    }
    Ok(Value::Str(sb.finish()))
}

pub(crate) fn split(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    // A separator with a `Symbol.split` method takes over entirely.
    if let Some(sep) = args.first() {
        if sep.is_object() {
            let m = ctx.get_property(
                sep,
                &PropKey::Sym(ctx.well_known.get(WellKnownSymbol::Split).clone()),
            )?;
            if !m.is_nullish() && !ctx.is_callable(&m) {
                return ctx.throw_type("symbol method is not callable");
            }
            if ctx.is_callable(&m) {
                let limit = args.get(1).cloned().unwrap_or(Value::Undefined);
                return ctx.call(m, sep.clone(), &[this.clone(), limit]);
            }
        }
    }
    let s = this_string(ctx, this)?;
    let limit = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_uint32(v)? as usize,
        _ => usize::MAX,
    };
    let separator = args.first().cloned().unwrap_or(Value::Undefined);

    let sep = ctx.to_js_string(&separator)?;
    if limit == 0 {
        return Ok(Value::Object(ctx.new_array_from(Vec::new())));
    }
    // An absent separator yields the whole string as the only element.
    if separator.is_undefined() {
        return Ok(Value::Object(ctx.new_array_from(vec![Value::Str(s)])));
    }
    let mut out: Vec<Value> = Vec::new();
    // An empty separator splits into individual code units.
    if sep.is_empty() {
        for i in 0..s.len().min(limit) {
            out.push(Value::Str(JsString::substring(&s, i, i + 1)));
        }
        return Ok(Value::Object(ctx.new_array_from(out)));
    }
    let mut start = 0usize;
    while out.len() < limit {
        match s.index_of(&sep, start) {
            Some(at) => {
                out.push(Value::Str(JsString::substring(&s, start, at)));
                start = at + sep.len();
            }
            None => break,
        }
    }
    if out.len() < limit {
        out.push(Value::Str(JsString::substring(&s, start, s.len())));
    }
    Ok(Value::Object(ctx.new_array_from(out)))
}

/// `replace` and `replaceAll` for a string pattern.
///
/// A `RegExp` pattern goes through `Symbol.replace`, which is not implemented
/// yet; this handles the string-pattern forms.
pub(crate) fn replace(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    // A pattern with a `Symbol.replace` method takes over entirely.
    if let Some(pattern) = args.first() {
        if pattern.is_object() {
            // `replaceAll` rejects a non-global pattern.
            if magic == ALL && is_regexp(pattern) {
                let flags =
                    ctx.get_property(pattern, &PropKey::from_string(&ctx.intern("flags")))?;
                let flags = ctx.to_js_string(&flags)?;
                if !flags.to_string_lossy().contains('g') {
                    return ctx.throw_type("replaceAll requires a global regular expression");
                }
            }
            let m = ctx.get_property(
                pattern,
                &PropKey::Sym(ctx.well_known.get(WellKnownSymbol::Replace).clone()),
            )?;
            if !m.is_nullish() && !ctx.is_callable(&m) {
                return ctx.throw_type("symbol method is not callable");
            }
            if ctx.is_callable(&m) {
                let replacement = args.get(1).cloned().unwrap_or(Value::Undefined);
                return ctx.call(m, pattern.clone(), &[this.clone(), replacement]);
            }
        }
    }
    let s = this_string(ctx, this)?;
    let pattern = args.first().cloned().unwrap_or(Value::Undefined);
    let replacement = args.get(1).cloned().unwrap_or(Value::Undefined);
    let search = ctx.to_js_string(&pattern)?;

    let replace_fn = ctx.is_callable(&replacement);
    let replacement_str = if replace_fn {
        JsString::empty()
    } else {
        ctx.to_js_string(&replacement)?
    };

    let mut sb = StringBuilder::new();
    let mut start = 0usize;
    while let Some(at) = s.index_of(&search, start) {
        sb.push_js_slice(&s, start, at);
        if replace_fn {
            let r = ctx.call(
                replacement.clone(),
                Value::Undefined,
                &[
                    Value::Str(search.clone()),
                    Value::number(at as f64),
                    Value::Str(s.clone()),
                ],
            )?;
            let r = ctx.to_js_string(&r)?;
            sb.push_js_string(&r);
        } else {
            expand_replacement(&mut sb, &replacement_str, &s, at, search.len());
        }
        // An empty search would otherwise loop forever at the same position.
        start = if search.is_empty() {
            at + 1
        } else {
            at + search.len()
        };
        if search.is_empty() && at < s.len() {
            sb.push_js_slice(&s, at, at + 1);
        }
        if magic == ONCE || start > s.len() {
            break;
        }
    }
    sb.push_js_slice(&s, start.min(s.len()), s.len());
    Ok(Value::Str(sb.finish()))
}

/// Expand `$$`, `` $` ``, `$'` and `$&` in a replacement template.
fn expand_replacement(
    sb: &mut StringBuilder,
    template: &JsStr,
    subject: &JsStr,
    at: usize,
    matched_len: usize,
) {
    let mut i = 0;
    while i < template.len() {
        let c = template.unit(i);
        if c != b'$' as u16 || i + 1 >= template.len() {
            sb.push_unit(c);
            i += 1;
            continue;
        }
        match template.unit(i + 1) as u8 {
            b'$' => {
                sb.push_unit(b'$' as u16);
                i += 2;
            }
            b'&' => {
                sb.push_js_slice(subject, at, at + matched_len);
                i += 2;
            }
            b'`' => {
                sb.push_js_slice(subject, 0, at);
                i += 2;
            }
            b'\'' => {
                sb.push_js_slice(subject, at + matched_len, subject.len());
                i += 2;
            }
            // Anything else is literal, including a lone `$`.
            _ => {
                sb.push_unit(c);
                i += 1;
            }
        }
    }
}

/// `localeCompare`, which without a locale database is code-unit ordering.
fn locale_compare(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let a = this_string(ctx, this)?;
    let b = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    Ok(Value::Int(match a.compare(&b) {
        core::cmp::Ordering::Less => -1,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }))
}

fn from_char_code(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let mut sb = StringBuilder::with_capacity(args.len());
    for a in args {
        // Each argument is truncated to 16 bits, so a lone surrogate survives.
        let n = ctx.to_uint32(a)?;
        sb.push_unit(n as u16);
    }
    Ok(Value::Str(sb.finish()))
}

fn from_code_point(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let mut sb = StringBuilder::with_capacity(args.len());
    for a in args {
        let n = ctx.to_number(a)?;
        if n < 0.0 || n > 0x10FFFF as f64 || fmath::fract(n) != 0.0 {
            return ctx.throw_range("invalid code point");
        }
        sb.push_code_point(n as u32);
    }
    Ok(Value::Str(sb.finish()))
}

/// `String.raw`.
fn raw(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let strings = args.first().cloned().unwrap_or(Value::Undefined);
    let raw = ctx.get_property(&strings, &PropKey::from_string(&ctx.intern("raw")))?;
    let len = ctx.length_of(&raw)?;
    let mut sb = StringBuilder::new();
    for i in 0..len {
        let part = ctx.get_property(&raw, &crate::builtins::function::index_key(i))?;
        let part = ctx.to_js_string(&part)?;
        sb.push_js_string(&part);
        // Substitutions go between the pieces, so the last one has none.
        if i + 1 < len {
            if let Some(sub) = args.get(i as usize + 1) {
                let sub = ctx.to_js_string(sub)?;
                sb.push_js_string(&sub);
            }
        }
    }
    Ok(Value::Str(sb.finish()))
}

// ---------------------------------------------------------------------------
// The string iterator, which walks code points rather than code units
// ---------------------------------------------------------------------------

fn iterator(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = this_string(ctx, this)?;
    let proto = ctx.intrinsics.string_iterator_prototype.clone();
    let it = ctx.alloc_object(JsObject::with_data(
        ClassId::StringIterator,
        proto,
        ObjectData::Primitive(Value::Str(s)),
    ));
    ctx.define_value(&it, "__index", Value::Int(0), PropFlags::WRITABLE);
    Ok(Value::Object(it))
}

fn install_iterator_prototype(ctx: &mut Context) {
    let base = ctx.intrinsics.iterator_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::StringIterator, base));
    ctx.define_method(&proto, "next", iterator_next, 0, 0);
    super::set_to_string_tag(ctx, &proto, "String Iterator");
    ctx.intrinsics.string_iterator_prototype = Some(proto);
}

fn iterator_next(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a string iterator");
    };
    let s = match &o.borrow().data {
        ObjectData::Primitive(Value::Str(s)) => s.clone(),
        _ => return ctx.throw_type("not a string iterator"),
    };
    let index_name = PropKey::from_string(&ctx.intern("__index"));
    let index = ctx.get_property(this, &index_name)?;
    let i = ctx.to_length(&index)? as usize;

    let result = ctx.new_object();
    match s.code_point_at(i) {
        Some((_, width)) => {
            ctx.set_property(this, &index_name, Value::number((i + width) as f64), true)?;
            let piece = Value::Str(JsString::substring(&s, i, i + width));
            ctx.define_value(&result, "value", piece, PropFlags::C_W_E);
            ctx.define_value(&result, "done", Value::Bool(false), PropFlags::C_W_E);
        }
        None => {
            ctx.define_value(&result, "value", Value::Undefined, PropFlags::C_W_E);
            ctx.define_value(&result, "done", Value::Bool(true), PropFlags::C_W_E);
        }
    }
    Ok(Value::Object(result))
}
