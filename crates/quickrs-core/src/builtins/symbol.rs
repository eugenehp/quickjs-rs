//! `Symbol` and `Symbol.prototype`.

use crate::context::Context;
use crate::names::WellKnownSymbol;
use crate::object::{ObjectData, PropFlags};
use crate::string::JsString;
use crate::symbol::{new_symbol, Symbol};
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .symbol_prototype
        .clone()
        .expect("installed during bootstrap");

    ctx.define_method(&proto, "toString", to_string, 0, 0);
    ctx.define_method(&proto, "valueOf", value_of, 0, 0);
    ctx.define_accessor(&proto, "description", Some(description), None);
    super::set_to_string_tag(ctx, &proto, "Symbol");

    let ctor = ctx.new_constructor("Symbol", symbol_constructor, 0, &proto, 0);
    // `Symbol` is not a constructor: `new Symbol()` is a TypeError.
    ctx.set_ctor_kind(&ctor, crate::object::CtorKind::None);

    ctx.define_method(&ctor, "for", symbol_for, 1, 0);
    ctx.define_method(&ctor, "keyFor", key_for, 1, 0);

    // The well-known symbols are exposed as non-writable, non-configurable
    // properties of the constructor.
    let entries: Vec<(String, Symbol)> = ctx
        .well_known
        .iter()
        .map(|(w, s)| (w.js_name().to_string(), s.clone()))
        .collect();
    for (name, sym) in entries {
        ctx.define_value(&ctor, &name, Value::Sym(sym), PropFlags::NONE);
    }
}

/// `Symbol(description)`.
fn symbol_constructor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if ctx.is_constructing() {
        return ctx.throw_type("Symbol is not a constructor");
    }
    let description = match args.first() {
        None | Some(Value::Undefined) => None,
        Some(v) => Some(ctx.to_js_string(v)?),
    };
    Ok(Value::Sym(new_symbol(description)))
}

/// `Symbol.for`.
fn symbol_for(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let key = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    Ok(Value::Sym(ctx.symbol_for(&key.to_string_lossy())))
}

/// `Symbol.keyFor`.
fn key_for(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let Some(Value::Sym(sym)) = args.first() else {
        return ctx.throw_type("Symbol.keyFor expects a Symbol");
    };
    Ok(match ctx.symbol_key_for(sym) {
        Some(k) => Value::Str(k),
        None => Value::Undefined,
    })
}

/// `ThisSymbolValue`.
fn this_symbol(ctx: &mut Context, this: &Value) -> JsResult<Symbol> {
    if let Value::Sym(s) = this {
        return Ok(s.clone());
    }
    if let Value::Object(o) = this {
        let inner = match &o.borrow().data {
            ObjectData::Primitive(Value::Sym(s)) => Some(s.clone()),
            _ => None,
        };
        if let Some(s) = inner {
            return Ok(s);
        }
    }
    ctx.throw_type("Symbol.prototype method called on a non-symbol")
}

fn to_string(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let sym = this_symbol(ctx, this)?;
    let desc = sym
        .description
        .as_ref()
        .map(|d| d.to_string_lossy())
        .unwrap_or_default();
    Ok(Value::Str(ctx.intern(&format!("Symbol({desc})"))))
}

fn value_of(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    Ok(Value::Sym(this_symbol(ctx, this)?))
}

fn description(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let sym = this_symbol(ctx, this)?;
    Ok(match &sym.description {
        Some(d) => Value::Str(d.clone()),
        None => Value::Undefined,
    })
}

/// Keeps the types named above referenced.
const _: Option<JsString> = None;
const _: Option<PropKey> = None;
const _: Option<WellKnownSymbol> = None;
