//! Global-object properties that are not constructors.

use crate::context::Context;
use crate::object::PropFlags;
use crate::value::{JsResult, Value};

pub fn install(ctx: &mut Context) {
    let global = ctx.global();

    // `undefined`, `NaN` and `Infinity` are immutable.
    ctx.define_value(&global, "undefined", Value::Undefined, PropFlags::NONE);
    ctx.define_value(&global, "NaN", Value::Float(f64::NAN), PropFlags::NONE);
    ctx.define_value(
        &global,
        "Infinity",
        Value::Float(f64::INFINITY),
        PropFlags::NONE,
    );

    ctx.define_method(&global, "parseInt", parse_int, 2, 0);
    ctx.define_method(&global, "parseFloat", parse_float, 1, 0);
    ctx.define_method(&global, "isNaN", is_nan, 1, 0);
    ctx.define_method(&global, "isFinite", is_finite, 1, 0);
    let eval_fn = ctx.define_method(&global, "eval", eval, 1, 0);
    // Remembered so that a call through the bare name can be recognised as a
    // *direct* eval, which runs in its caller's scope.
    ctx.intrinsics.eval_function = Some(eval_fn);
}

/// `eval`.
///
/// This is the indirect form, reached when `eval` is called through anything
/// but the name itself: the source is evaluated in the global scope and cannot
/// see the caller's bindings. The compiler handles a direct `eval` at the call
/// site, where the caller's scope is still known.
fn eval(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let Some(source) = args.first() else {
        return Ok(Value::Undefined);
    };
    // A non-string argument is returned unchanged.
    let Value::Str(source) = source else {
        return Ok(source.clone());
    };
    let text = source.to_string_lossy();
    ctx.eval_indirect(&text)
}

/// `parseInt`.
fn parse_int(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let radix = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_int32(v)?,
        _ => 0,
    };
    // Radix 0 means "infer", and anything outside 2..=36 is NaN.
    let radix = if radix == 0 {
        0
    } else if !(2..=36).contains(&radix) {
        return Ok(Value::Float(f64::NAN));
    } else {
        radix
    };
    let text = s.to_string_lossy();
    let trimmed = text.trim_start_matches(|c: char| {
        crate::unicode::is_white_space(c as u32) || crate::unicode::is_line_terminator(c as u32)
    });
    Ok(Value::number(crate::num::dtoa::parse_int_prefix(
        trimmed,
        radix as u32,
    )))
}

/// `parseFloat`.
fn parse_float(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let s = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let text = s.to_string_lossy();
    let trimmed = text.trim_start_matches(|c: char| {
        crate::unicode::is_white_space(c as u32) || crate::unicode::is_line_terminator(c as u32)
    });
    // `parseFloat` takes the longest valid prefix and ignores the rest.
    match crate::num::dtoa::scan_number(trimmed, crate::num::dtoa::NumberSyntax::parse_float()) {
        Some(n) => Ok(Value::number(n.value)),
        None => Ok(Value::Float(f64::NAN)),
    }
}

/// `isNaN`.
fn is_nan(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let n = ctx.to_number(args.first().unwrap_or(&Value::Undefined))?;
    Ok(Value::Bool(n.is_nan()))
}

/// `isFinite`.
fn is_finite(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let n = ctx.to_number(args.first().unwrap_or(&Value::Undefined))?;
    Ok(Value::Bool(n.is_finite()))
}
