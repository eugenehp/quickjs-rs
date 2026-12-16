//! `Function.prototype`.

use crate::context::Context;
use crate::gc::Gc;
use crate::object::{ClassId, CtorKind, FunctionData, JsObject, ObjectData, PropFlags, Property};
use crate::string::JsString;
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .function_prototype
        .clone()
        .expect("installed during bootstrap");

    ctx.define_method(&proto, "call", call, 1, 0);
    ctx.define_method(&proto, "apply", apply, 2, 0);
    ctx.define_method(&proto, "bind", bind, 1, 0);
    ctx.define_method(&proto, "toString", to_string, 0, 0);

    // `Function.prototype` itself reports a `length` of 0 and an empty `name`.
    ctx.define_own(
        &proto,
        PropKey::Str(ctx.names.length.clone()),
        Property::data(Value::Int(0), PropFlags::CONFIGURABLE),
    );
    ctx.define_own(
        &proto,
        PropKey::Str(ctx.names.name.clone()),
        Property::data(Value::Str(JsString::empty()), PropFlags::CONFIGURABLE),
    );

    // `caller` and `arguments` are the restricted properties: reading or
    // writing either one through a function that has no legacy answer for it
    // throws, which is what keeps a strict function's caller private.
    let thrower = Value::Object(ctx.thrower());
    for name in ["caller", "arguments"] {
        let key = PropKey::from_string(&ctx.intern(name));
        ctx.define_own(
            &proto,
            key,
            Property::accessor(
                Some(thrower.clone()),
                Some(thrower.clone()),
                PropFlags::CONFIGURABLE,
            ),
        );
    }
    // The thrower itself is sealed, as upstream seals it.
    {
        let t = ctx.thrower();
        let mut t = t.borrow_mut();
        t.prevent_extensions();
        let keys: Vec<PropKey> = t.props().own_keys();
        for k in keys {
            if let Some(p) = t.props_mut().get_mut(&k) {
                p.flags = p.flags.without(PropFlags::CONFIGURABLE);
            }
        }
    }

    // Where a function was written. Not standard, but QuickJS exposes it and
    // scripts use it to report positions, so it is part of the surface.
    ctx.define_accessor(&proto, "fileName", Some(file_name), None);
    ctx.define_accessor(&proto, "lineNumber", Some(line_number), None);
    ctx.define_accessor(&proto, "columnNumber", Some(column_number), None);

    let sym = ctx
        .well_known
        .get(crate::names::WellKnownSymbol::HasInstance)
        .clone();
    ctx.define_symbol_method(&proto, sym, "[Symbol.hasInstance]", has_instance, 1, 0);
}

/// The compiled body behind a function object, or `None` for a native one.
fn script_body(this: &Value) -> Option<crate::sys::Ptr<crate::bytecode::FunctionBytecode>> {
    let Value::Object(o) = this else {
        return None;
    };
    match &o.borrow().data {
        ObjectData::Function(FunctionData::Script { closure, .. }) => Some(closure.func.clone()),
        _ => None,
    }
}

/// `Function.prototype.fileName`, `undefined` for a native function.
fn file_name(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    match script_body(this).and_then(|f| f.filename.clone()) {
        Some(name) => {
            let _ = &ctx;
            Ok(Value::Str(name))
        }
        None => Ok(Value::Undefined),
    }
}

/// The 1-based line and column of the `function` keyword, or of the parameter
/// list for an arrow, which is where the recorded span begins.
fn declaration_position(this: &Value) -> Option<(u32, u32)> {
    let func = script_body(this)?;
    let source = func.source.as_ref()?;
    let (start, _) = func.source_range?;
    let text = source.to_string_lossy();
    let start = (start as usize).min(text.len());
    let line_start = text[..start].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let line = text[..start].matches('\n').count() + 1;
    let column = text[line_start..start].chars().count() + 1;
    Some((line as u32, column as u32))
}

/// `Function.prototype.lineNumber`.
fn line_number(_ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    Ok(match declaration_position(this) {
        Some((line, _)) => Value::Int(line as i32),
        None => Value::Undefined,
    })
}

/// `Function.prototype.columnNumber`.
fn column_number(
    _ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    Ok(match declaration_position(this) {
        Some((_, column)) => Value::Int(column as i32),
        None => Value::Undefined,
    })
}

/// `Function.prototype.call`.
pub(crate) fn call(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if !ctx.is_callable(this) {
        return ctx.throw_type("Function.prototype.call called on a non-function");
    }
    let target_this = args.first().cloned().unwrap_or(Value::Undefined);
    let rest = if args.len() > 1 { &args[1..] } else { &[][..] };
    ctx.call(this.clone(), target_this, rest)
}

/// `Function.prototype.apply`.
pub(crate) fn apply(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if !ctx.is_callable(this) {
        return ctx.throw_type("Function.prototype.apply called on a non-function");
    }
    let target_this = args.first().cloned().unwrap_or(Value::Undefined);
    let list = args.get(1).cloned().unwrap_or(Value::Undefined);
    // A null or undefined argument list means no arguments at all.
    let call_args = if list.is_nullish() {
        Vec::new()
    } else {
        if !list.is_object() {
            return ctx.throw_type("apply expects an object argument list");
        }
        ctx.array_like_to_vec(&list)?
    };
    ctx.call(this.clone(), target_this, &call_args)
}

/// `Function.prototype.bind`.
fn bind(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    if !ctx.is_callable(this) {
        return ctx.throw_type("Function.prototype.bind called on a non-function");
    }
    let bound_this = args.first().cloned().unwrap_or(Value::Undefined);
    let bound_args: Vec<Value> = args.iter().skip(1).cloned().collect();
    let extra = bound_args.len() as f64;

    let target = this.as_object().expect("callable target");
    let proto = ctx.get_prototype_of(target)?;
    let f = ctx.alloc_object(JsObject::with_data(
        ClassId::BoundFunction,
        proto,
        ObjectData::Function(FunctionData::Bound {
            target: this.clone(),
            this: bound_this,
            args: bound_args,
        }),
    ));

    // The bound function's `length` is the target's less the bound arguments,
    // floored at zero, and its name is "bound " followed by the target's.
    let key = PropKey::Str(ctx.names.length.clone());
    let target_len = if ctx.get_own_property(target, &key)?.is_some() {
        ctx.get_property(this, &key)?
    } else {
        Value::Undefined
    };
    let len = if target_len.is_number() {
        (ctx.to_integer_or_infinity(&target_len)? - extra).max(0.0)
    } else {
        0.0
    };
    ctx.define_own(
        &f,
        PropKey::Str(ctx.names.length.clone()),
        Property::data(Value::number(len), PropFlags::CONFIGURABLE),
    );

    let target_name = ctx.get_property(this, &PropKey::Str(ctx.names.name.clone()))?;
    let target_name = if target_name.is_string() {
        ctx.to_js_string(&target_name)?
    } else {
        JsString::empty()
    };
    let name = ctx.intern(&format!("bound {}", target_name.to_string_lossy()));
    ctx.define_own(
        &f,
        PropKey::Str(ctx.names.name.clone()),
        Property::data(Value::Str(name), PropFlags::CONFIGURABLE),
    );
    Ok(Value::Object(f))
}

/// `Function.prototype.toString`.
///
/// Source text is not retained yet, so this produces the native-function form
/// that the specification allows for any function whose source is unavailable.
fn to_string(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    if !ctx.is_callable(this) {
        return ctx.throw_type("Function.prototype.toString called on a non-function");
    }
    // A compiled function gives back the text it was written as.
    if let Value::Object(o) = this {
        let func = match &o.borrow().data {
            ObjectData::Function(FunctionData::Script { closure, .. }) => {
                Some(closure.func.clone())
            }
            _ => None,
        };
        if let Some(func) = func {
            if let (Some(source), Some((start, end))) = (&func.source, func.source_range) {
                let text = source.to_string_lossy();
                let (start, end) = (start as usize, end as usize);
                if start <= end && end <= text.len() {
                    return Ok(Value::Str(ctx.intern(&text[start..end])));
                }
            }
        }
    }
    let name = ctx.get_property(this, &PropKey::Str(ctx.names.name.clone()))?;
    let name = ctx.to_js_string(&name)?;
    let text = format!("function {}() {{ [native code] }}", name.to_string_lossy());
    Ok(Value::Str(ctx.intern(&text)))
}

/// `Function.prototype[Symbol.hasInstance]`.
fn has_instance(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    Ok(Value::Bool(ctx.ordinary_has_instance(&v, this)?))
}

impl Context {
    /// Read an array-like into a vector by index, which is what `apply`,
    /// `Reflect.apply` and `Function.prototype.bind` need.
    pub fn array_like_to_vec(&mut self, v: &Value) -> JsResult<Vec<Value>> {
        // A dense array can be read directly.
        if let Value::Object(o) = v {
            let fast = {
                let b = o.borrow();
                match b.array() {
                    Some(a) if a.dense => Some(a.elements.clone()),
                    _ => None,
                }
            };
            if let Some(items) = fast {
                return Ok(items);
            }
        }
        // A string is array-like: it answers `length` and integer indices, so
        // it needs no wrapper object here.
        if !v.is_object() && !v.is_string() {
            return self.throw_type("expected an array-like object");
        }
        let len = self.length_of(v)?;
        let mut out = Vec::with_capacity(len.min(4096) as usize);
        for i in 0..len {
            let key = index_key(i);
            out.push(self.get_property(v, &key)?);
        }
        Ok(out)
    }
}

/// A property key for an integer index, falling back to a string for indices
/// beyond the array-index range.
pub fn index_key(i: u64) -> PropKey {
    if i <= crate::value::ARRAY_INDEX_MAX as u64 {
        PropKey::Index(i as u32)
    } else {
        PropKey::Str(JsString::from_str(&i.to_string()))
    }
}

/// Keep the constructor kinds referenced for the tables above.
const _: Option<CtorKind> = None;
const _: Option<Gc<JsObject>> = None;
