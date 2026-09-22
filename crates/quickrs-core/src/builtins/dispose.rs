//! `DisposableStack` and `AsyncDisposableStack`.
//!
//! Both hold resources registered through `use`, `adopt` and `defer` and
//! release them in reverse on disposal, which is what makes them the imperative
//! counterpart of a `using` declaration.

use crate::context::Context;
use crate::gc::{Gc, Trace, Tracer};
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags, Property};
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

/// The resources a stack still holds, plus whether it has been disposed.
pub struct DisposableStackData {
    /// Each entry is the function to call and the receiver to call it on.
    pub entries: Vec<(Value, Value)>,
    pub disposed: bool,
    pub is_async: bool,
}

impl Trace for DisposableStackData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        for (f, t) in &self.entries {
            f.trace(tracer);
            t.trace(tracer);
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.disposed = true;
    }
}

const USE: i32 = 0;
const ADOPT: i32 = 1;
const DEFER: i32 = 2;
const MOVE: i32 = 3;
const DISPOSE: i32 = 4;

pub fn install(ctx: &mut Context) {
    for is_async in [false, true] {
        let name = if is_async {
            "AsyncDisposableStack"
        } else {
            "DisposableStack"
        };
        let base = ctx.intrinsics.object_prototype.clone();
        let class = if is_async {
            ClassId::AsyncDisposableStack
        } else {
            ClassId::DisposableStack
        };
        let proto = ctx.alloc_object(JsObject::new(class, base));
        let magic_base = if is_async { 16 } else { 0 };

        ctx.define_method(&proto, "use", method, 1, magic_base + USE);
        ctx.define_method(&proto, "adopt", method, 2, magic_base + ADOPT);
        ctx.define_method(&proto, "defer", method, 1, magic_base + DEFER);
        ctx.define_method(&proto, "move", method, 0, magic_base + MOVE);
        ctx.define_accessor(&proto, "disposed", Some(get_disposed), None);

        let dispose_name = if is_async { "disposeAsync" } else { "dispose" };
        let f = ctx.define_method(&proto, dispose_name, method, 0, magic_base + DISPOSE);
        // `[Symbol.dispose]` is the same function object as `dispose`, which is
        // what makes a stack usable as a `using` resource.
        let sym = if is_async {
            WellKnownSymbol::AsyncDispose
        } else {
            WellKnownSymbol::Dispose
        };
        let key = PropKey::Sym(ctx.well_known.get(sym).clone());
        ctx.define_own(
            &proto,
            key,
            Property::data(Value::Object(f), PropFlags::C_W),
        );
        super::set_to_string_tag(ctx, &proto, name);

        let magic = if is_async { 1 } else { 0 };
        ctx.new_constructor(name, constructor, 0, &proto, magic);
        if is_async {
            ctx.intrinsics.async_disposable_stack_prototype = Some(proto);
        } else {
            ctx.intrinsics.disposable_stack_prototype = Some(proto);
        }
    }
}

fn constructor(ctx: &mut Context, _t: &Value, _a: &[Value], magic: i32) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("a disposable stack requires 'new'");
    }
    Ok(Value::Object(new_stack(ctx, magic == 1)))
}

/// Build an empty stack from the intrinsic prototype, which is what `move`
/// needs: a script replacing the global constructor must not redirect it.
fn new_stack(ctx: &mut Context, is_async: bool) -> Gc<JsObject> {
    let (proto, class) = if is_async {
        (
            ctx.intrinsics.async_disposable_stack_prototype.clone(),
            ClassId::AsyncDisposableStack,
        )
    } else {
        (
            ctx.intrinsics.disposable_stack_prototype.clone(),
            ClassId::DisposableStack,
        )
    };
    ctx.alloc_object(JsObject::with_data(
        class,
        proto,
        ObjectData::DisposableStack(DisposableStackData {
            entries: Vec::new(),
            disposed: false,
            is_async,
        }),
    ))
}

fn this_stack(ctx: &mut Context, this: &Value, is_async: bool) -> JsResult<Gc<JsObject>> {
    let ok = matches!(this, Value::Object(o)
        if matches!(&o.borrow().data, ObjectData::DisposableStack(d) if d.is_async == is_async));
    match (ok, this) {
        (true, Value::Object(o)) => Ok(o.clone()),
        _ => ctx.throw_type("not a disposable stack"),
    }
}

fn with_stack<T>(obj: &Gc<JsObject>, f: impl FnOnce(&mut DisposableStackData) -> T) -> T {
    let mut b = obj.borrow_mut();
    match &mut b.data {
        ObjectData::DisposableStack(d) => f(d),
        _ => unreachable!("checked by the caller"),
    }
}

fn get_disposed(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a disposable stack");
    };
    let d = match &o.borrow().data {
        ObjectData::DisposableStack(d) => d.disposed,
        _ => return ctx.throw_type("not a disposable stack"),
    };
    Ok(Value::Bool(d))
}

fn method(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let is_async = magic >= 16;
    let op = magic & 15;
    let obj = this_stack(ctx, this, is_async)?;

    if op != DISPOSE && with_stack(&obj, |d| d.disposed) {
        return ctx.throw_reference("the disposable stack has already been disposed");
    }

    match op {
        USE => {
            let value = args.first().cloned().unwrap_or(Value::Undefined);
            if !value.is_nullish() {
                let method = dispose_method(ctx, &value, is_async)?;
                with_stack(&obj, |d| d.entries.push((method, value.clone())));
            }
            Ok(value)
        }

        ADOPT => {
            let value = args.first().cloned().unwrap_or(Value::Undefined);
            let on_dispose = args.get(1).cloned().unwrap_or(Value::Undefined);
            if !ctx.is_callable(&on_dispose) {
                return ctx.throw_type("the dispose callback must be callable");
            }
            // The callback is invoked with the value as its argument, so it is
            // stored as a bound function rather than needing a wrapper class.
            let proto = ctx.intrinsics.function_prototype.clone();
            let bound = ctx.alloc_object(JsObject::with_data(
                ClassId::BoundFunction,
                proto,
                ObjectData::Function(crate::object::FunctionData::Bound {
                    target: on_dispose,
                    this: Value::Undefined,
                    args: vec![value.clone()],
                }),
            ));
            with_stack(&obj, |d| {
                d.entries.push((Value::Object(bound), Value::Undefined))
            });
            Ok(value)
        }

        DEFER => {
            let on_dispose = args.first().cloned().unwrap_or(Value::Undefined);
            if !ctx.is_callable(&on_dispose) {
                return ctx.throw_type("the dispose callback must be callable");
            }
            with_stack(&obj, |d| d.entries.push((on_dispose, Value::Undefined)));
            Ok(Value::Undefined)
        }

        MOVE => {
            let moved = new_stack(ctx, is_async);
            let entries = with_stack(&obj, |d| core::mem::take(&mut d.entries));
            with_stack(&moved, |d| d.entries = entries);
            // The emptied stack is marked disposed, so it cannot be reused.
            with_stack(&obj, |d| d.disposed = true);
            Ok(Value::Object(moved))
        }

        _ => {
            let already = with_stack(&obj, |d| {
                let was = d.disposed;
                d.disposed = true;
                was
            });
            let entries = if already {
                Vec::new()
            } else {
                with_stack(&obj, |d| core::mem::take(&mut d.entries))
            };
            // The asynchronous form waits for each disposer in turn, which
            // means chaining them through `then` rather than calling them all
            // here.
            if is_async {
                // `disposeAsync` reports through its promise and never throws
                // synchronously, however the handlers behave.
                return match dispose_async(ctx, entries) {
                    Ok(v) => Ok(v),
                    Err(e) => {
                        let p = ctx.new_promise();
                        ctx.settle_promise(&p, e, true);
                        Ok(Value::Object(p))
                    }
                };
            }
            let mut pending: Option<Value> = None;
            for (f, receiver) in entries.into_iter().rev() {
                if let Err(e) = ctx.call(f, receiver, &[]) {
                    pending = Some(match pending.take() {
                        Some(previous) => ctx.new_suppressed_error(e, previous),
                        None => e,
                    });
                }
            }
            match pending {
                Some(e) => Err(e),
                None => Ok(Value::Undefined),
            }
        }
    }
}

/// The dispose method of a resource, rejecting one that has none.
fn dispose_method(ctx: &mut Context, value: &Value, is_async: bool) -> JsResult<Value> {
    if !value.is_object() {
        return ctx.throw_type("a disposable resource must be an object");
    }
    let primary = if is_async {
        WellKnownSymbol::AsyncDispose
    } else {
        WellKnownSymbol::Dispose
    };
    let key = PropKey::Sym(ctx.well_known.get(primary).clone());
    let f = ctx.get_property(value, &key)?;
    if ctx.is_callable(&f) {
        return Ok(f);
    }
    if is_async {
        let key = PropKey::Sym(ctx.well_known.get(WellKnownSymbol::Dispose).clone());
        let f = ctx.get_property(value, &key)?;
        if ctx.is_callable(&f) {
            return Ok(f);
        }
    }
    ctx.throw_type("the resource has no dispose method")
}

// ---------------------------------------------------------------------------
// Asynchronous disposal
// ---------------------------------------------------------------------------

/// Chain every disposer through `then`, so each one's result is awaited before
/// the next runs and a rejection does not skip the rest.
fn dispose_async(ctx: &mut Context, entries: Vec<(Value, Value)>) -> JsResult<Value> {
    // A plain object carries the pending error between the handlers, since a
    // bound function can hold a reference but not a mutable slot.
    let state = ctx.new_object();
    let mut chain = {
        let p = ctx.new_promise();
        ctx.settle_promise(&p, Value::Undefined, false);
        Value::Object(p)
    };

    for (f, receiver) in entries.into_iter().rev() {
        let args = vec![f, receiver, Value::Object(state.clone())];
        let on_ok = bound(ctx, step, args.clone());
        let on_err = bound(ctx, step_after_error, args);
        // A `then` that fails outright -- a host that replaced it, a handler it
        // ran synchronously -- must not abandon the disposers still queued, so
        // the failure is recorded and the chain restarts from a fresh promise.
        chain = match then(ctx, chain, on_ok, on_err) {
            Ok(v) => v,
            Err(e) => {
                record(ctx, &Value::Object(state.clone()), e)?;
                let p = ctx.new_promise();
                ctx.settle_promise(&p, Value::Undefined, false);
                Value::Object(p)
            }
        };
    }

    let finish_args = vec![Value::Object(state.clone())];
    let on_ok = bound(ctx, finish, finish_args.clone());
    let on_err = bound(ctx, finish_after_error, finish_args);
    then(ctx, chain, on_ok, on_err)
}

/// Build a native function with `args` already supplied.
fn bound(ctx: &mut Context, func: crate::object::NativeFn, args: Vec<Value>) -> Value {
    let target = ctx.new_native_function(func, "", 1, 0);
    let proto = ctx.intrinsics.function_prototype.clone();
    let f = ctx.alloc_object(JsObject::with_data(
        ClassId::BoundFunction,
        proto,
        ObjectData::Function(crate::object::FunctionData::Bound {
            target: Value::Object(target),
            this: Value::Undefined,
            args,
        }),
    ));
    Value::Object(f)
}

/// `promise.then(onOk, onErr)`, read from the promise itself so that a host
/// that replaced `then` sees the calls.
fn then(ctx: &mut Context, promise: Value, on_ok: Value, on_err: Value) -> JsResult<Value> {
    let key = PropKey::from_string(&ctx.intern("then"));
    let f = ctx.get_property(&promise, &key)?;
    if !ctx.is_callable(&f) {
        return ctx.throw_type("the promise has no 'then' method");
    }
    ctx.call(f, promise, &[on_ok, on_err])
}

/// Record an error on the shared state, chaining it with any earlier one.
fn record(ctx: &mut Context, state: &Value, error: Value) -> JsResult<()> {
    let key = PropKey::from_string(&ctx.intern("error"));
    let previous = ctx.get_property(state, &key)?;
    let chained = if previous.is_undefined() {
        error
    } else {
        ctx.new_suppressed_error(error, previous)
    };
    ctx.set_property(state, &key, chained, false)
}

fn step(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let f = args.first().cloned().unwrap_or(Value::Undefined);
    let receiver = args.get(1).cloned().unwrap_or(Value::Undefined);
    ctx.call(f, receiver, &[])
}

fn step_after_error(ctx: &mut Context, t: &Value, args: &[Value], m: i32) -> JsResult<Value> {
    let state = args.get(2).cloned().unwrap_or(Value::Undefined);
    let error = args.get(3).cloned().unwrap_or(Value::Undefined);
    record(ctx, &state, error)?;
    step(ctx, t, args, m)
}

fn finish(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let state = args.first().cloned().unwrap_or(Value::Undefined);
    let key = PropKey::from_string(&ctx.intern("error"));
    let pending = ctx.get_property(&state, &key)?;
    if pending.is_undefined() {
        return Ok(Value::Undefined);
    }
    Err(pending)
}

fn finish_after_error(ctx: &mut Context, t: &Value, args: &[Value], m: i32) -> JsResult<Value> {
    let state = args.first().cloned().unwrap_or(Value::Undefined);
    let error = args.get(1).cloned().unwrap_or(Value::Undefined);
    record(ctx, &state, error)?;
    finish(ctx, t, args, m)
}
