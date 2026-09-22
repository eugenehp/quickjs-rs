//! `Error` and the native error constructors.

use crate::context::{Context, ErrorKind};
use crate::object::{ClassId, JsObject, PropFlags, Property};
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .error_prototype
        .clone()
        .expect("installed during bootstrap");
    let base = ctx.new_constructor("Error", error_constructor, 1, &proto, BASE_ERROR);
    ctx.intrinsics.error_constructors.push(base.clone());

    // The V8 stack-trace extensions, which upstream implements in full.
    ctx.define_method(&base, "captureStackTrace", capture_stack_trace, 2, 0);
    ctx.define_method(&base, "isError", is_error, 1, 0);
    ctx.define_accessor(
        &base,
        "stackTraceLimit",
        Some(get_stack_trace_limit),
        Some(set_stack_trace_limit),
    );
    ctx.define_accessor(
        &base,
        "prepareStackTrace",
        Some(get_prepare_stack_trace),
        Some(set_prepare_stack_trace),
    );

    // Each native error constructor inherits from `Error`, and its prototype
    // inherits from `Error.prototype`, which is what makes
    // `new TypeError() instanceof Error` true.
    for kind in ErrorKind::all() {
        let kind_proto = ctx.intrinsics.native_error_prototypes[kind as usize].clone();
        let ctor = ctx.new_constructor(
            kind.name(),
            error_constructor,
            1,
            &kind_proto,
            kind as i32 + 1,
        );
        ctor.borrow_mut().set_proto(Some(base.clone()));
        ctx.intrinsics.error_constructors.push(ctor);
    }

    install_suppressed_error(ctx, &base, &proto);
    install_aggregate_error(ctx, &base, &proto);
}

/// `AggregateError`, which carries several errors at once -- what
/// `Promise.any` reports when every input rejected.
fn install_aggregate_error(
    ctx: &mut Context,
    base_ctor: &crate::gc::Gc<JsObject>,
    error_proto: &crate::gc::Gc<JsObject>,
) {
    let proto = ctx.alloc_object(JsObject::new(ClassId::Error, Some(error_proto.clone())));
    ctx.define_value(
        &proto,
        "name",
        Value::Str(ctx.intern("AggregateError")),
        PropFlags::C_W,
    );
    ctx.define_value(
        &proto,
        "message",
        Value::Str(crate::string::JsString::empty()),
        PropFlags::C_W,
    );
    let ctor = ctx.new_constructor("AggregateError", aggregate_error, 2, &proto, 0);
    ctor.borrow_mut().set_proto(Some(base_ctor.clone()));
    ctx.intrinsics.aggregate_error_prototype = Some(proto);
}

fn aggregate_error(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    // The errors are taken from an iterable, so a generator or a `Set` serves
    // as well as an array.
    let errors = match args.first() {
        Some(v) if !v.is_nullish() => {
            let items = ctx.iterate_to_vec(v)?;
            Value::Object(ctx.new_array_from(items))
        }
        _ => Value::Object(ctx.new_array_from(Vec::new())),
    };
    let message = match args.get(1) {
        Some(v) if !v.is_undefined() => Some(ctx.to_js_string(v)?),
        _ => None,
    };
    let obj = ctx.new_aggregate_error(errors, message);
    // A subclass reaches here through `super()`.
    if let (Value::Object(o), Some(proto)) = (&obj, subclass_prototype(ctx, None)?) {
        o.borrow_mut().set_proto(Some(proto));
    }
    // `new AggregateError(errors, message, { cause })`.
    if let (Some(options), Value::Object(o)) = (args.get(2), &obj) {
        if options.is_object() {
            let key = PropKey::from_string(&ctx.intern("cause"));
            if let Value::Object(opt) = options {
                if ctx.has_property(opt, &key)? {
                    let cause = ctx.get_property(options, &key)?;
                    ctx.define_own(o, key, Property::data(cause, PropFlags::C_W));
                }
            }
        }
    }
    Ok(obj)
}

/// `SuppressedError`, which chains the errors thrown while disposing a
/// `using` scope.
fn install_suppressed_error(
    ctx: &mut Context,
    base_ctor: &crate::gc::Gc<JsObject>,
    error_proto: &crate::gc::Gc<JsObject>,
) {
    let proto = ctx.alloc_object(JsObject::new(ClassId::Error, Some(error_proto.clone())));
    ctx.define_value(
        &proto,
        "name",
        Value::Str(ctx.intern("SuppressedError")),
        PropFlags::C_W,
    );
    ctx.define_value(
        &proto,
        "message",
        Value::Str(crate::string::JsString::empty()),
        PropFlags::C_W,
    );
    let ctor = ctx.new_constructor("SuppressedError", suppressed_error, 3, &proto, 0);
    ctor.borrow_mut().set_proto(Some(base_ctor.clone()));
    ctx.intrinsics.suppressed_error_prototype = Some(proto);
}

fn suppressed_error(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let error = args.first().cloned().unwrap_or(Value::Undefined);
    let suppressed = args.get(1).cloned().unwrap_or(Value::Undefined);
    let message = match args.get(2) {
        Some(v) if !v.is_undefined() => Some(ctx.to_js_string(v)?),
        _ => None,
    };
    let obj = ctx.new_suppressed_error(error, suppressed);
    if let (Some(m), Value::Object(o)) = (message, &obj) {
        ctx.define_own(
            o,
            PropKey::Str(ctx.names.message.clone()),
            Property::data(Value::Str(m), PropFlags::C_W),
        );
    }
    Ok(obj)
}

/// The prototype an error being constructed should inherit from.
///
/// `new.target` is the constructor the `new` named, which for `class E extends
/// TypeError {}` is `E` and not `TypeError`; the object has to inherit from
/// `E.prototype` so that it is an `E`.
fn subclass_prototype(
    ctx: &mut Context,
    fallback: Option<crate::gc::Gc<JsObject>>,
) -> JsResult<Option<crate::gc::Gc<JsObject>>> {
    let target = ctx.new_target().clone();
    let Value::Object(_) = &target else {
        return Ok(fallback);
    };
    let key = PropKey::Str(ctx.names.prototype.clone());
    let proto = ctx.get_property(&target, &key)?;
    Ok(match proto {
        Value::Object(o) => Some(o),
        _ => fallback,
    })
}

/// Magic value for the base `Error`; the native kinds use `kind + 1`.
const BASE_ERROR: i32 = 0;

/// `Error(message, options)` and every `NativeError` equivalent.
///
/// Calling one without `new` behaves exactly like constructing it, which is the
/// one place `Error` differs from the other wrapper constructors.
fn error_constructor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let proto = if magic == BASE_ERROR {
        ctx.intrinsics.error_prototype.clone()
    } else {
        ctx.intrinsics
            .native_error_prototypes
            .get((magic - 1) as usize)
            .cloned()
    };
    // A subclass reaches here through `super()`, and the object it is making
    // inherits from the subclass's own `prototype` rather than from the one
    // this constructor would have used.
    let proto = subclass_prototype(ctx, proto)?;
    let obj = ctx.alloc_object(JsObject::new(ClassId::Error, proto));

    // An absent message leaves the inherited empty string in place rather than
    // creating an own property.
    if let Some(message) = args.first() {
        if !message.is_undefined() {
            let text = ctx.to_js_string(message)?;
            ctx.define_own(
                &obj,
                PropKey::Str(ctx.names.message.clone()),
                Property::data(Value::Str(text), PropFlags::C_W),
            );
        }
    }

    // `new Error(msg, { cause })` attaches the cause, but only when the option
    // is actually present -- an absent one must not create the property.
    if let Some(options) = args.get(1) {
        if options.is_object() {
            let key = PropKey::from_string(&ctx.intern("cause"));
            if let Value::Object(o) = options {
                if ctx.has_property(o, &key)? {
                    let cause = ctx.get_property(options, &key)?;
                    ctx.define_own(&obj, key, Property::data(cause, PropFlags::C_W));
                }
            }
        }
    }

    // `stack` is recorded where the error is created, which is what a script
    // reads without ever throwing it.
    // The constructor's own frame is not part of where the error came from.
    ctx.attach_stack_skipping(&obj, 1);
    Ok(Value::Object(obj))
}

/// `Error.stackTraceLimit`, which caps how many frames a trace records.
fn get_stack_trace_limit(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if this.is_undefined() || this.is_null() {
        return ctx.throw_type("not an object");
    }
    Ok(ctx.error_stack_trace_limit.clone())
}

fn set_stack_trace_limit(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if this.is_undefined() || this.is_null() {
        return ctx.throw_type("not an object");
    }
    // Stored verbatim: reading it back must give what was written, even when
    // that is not a number.
    ctx.error_stack_trace_limit = args.first().cloned().unwrap_or(Value::Undefined);
    Ok(Value::Undefined)
}

/// `Error.prepareStackTrace`, the hook that turns frames into a `stack` value.
fn get_prepare_stack_trace(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if this.is_undefined() || this.is_null() {
        return ctx.throw_type("not an object");
    }
    Ok(ctx.error_prepare_stack.clone())
}

fn set_prepare_stack_trace(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if this.is_undefined() || this.is_null() {
        return ctx.throw_type("not an object");
    }
    ctx.error_prepare_stack = args.first().cloned().unwrap_or(Value::Undefined);
    Ok(Value::Undefined)
}

/// `Error.captureStackTrace(target, filter)`: give any object a `stack`.
///
/// The optional filter names a function whose frame, and everything above it,
/// is hidden -- the idiom a library uses to point at its own caller.
fn capture_stack_trace(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let target = match args.first() {
        Some(Value::Object(o)) => o.clone(),
        _ => return ctx.throw_type("not an object"),
    };
    let filter = args.get(1).filter(|v| ctx.is_callable(v)).cloned();
    // The caller's own frame is never part of what it captures.
    let depth = ctx.frame_trace_depth().saturating_sub(1);
    let stack = ctx.build_stack_value(depth, filter.as_ref());
    let key = PropKey::from_string(&ctx.intern("stack"));
    ctx.define_own(&target, key, Property::data(stack, PropFlags::C_W));
    Ok(Value::Undefined)
}

/// `Error.isError(v)`: true for a genuine error object, forgeries excluded.
fn is_error(_ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let yes = matches!(
        args.first(),
        Some(Value::Object(o))
            if matches!(o.borrow().class, ClassId::Error | ClassId::DomException)
    );
    Ok(Value::Bool(yes))
}
