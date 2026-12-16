//! `Iterator`, its helpers, and the wrapper `Iterator.from` builds.
//!
//! The helpers are lazy: each one holds the iterator it draws from and pulls a
//! value only when its own `next` is called, which is what lets
//! `it.map(f).take(2)` stop after two calls to `f`.

use crate::context::Context;
use crate::gc::{Gc, Trace, Tracer};
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags, Property};
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

/// An iterator together with the `next` method captured when it was obtained,
/// which is what the specification calls an Iterator Record.
#[derive(Clone)]
pub struct IterRecord {
    pub iterator: Value,
    pub next: Value,
}

impl Trace for IterRecord {
    fn trace(&self, tracer: &mut dyn Tracer) {
        self.iterator.trace(tracer);
        self.next.trace(tracer);
    }

    fn clear(&mut self) {
        self.iterator = Value::Undefined;
        self.next = Value::Undefined;
    }
}

/// The state of one iterator helper.
pub struct IteratorHelperData {
    pub kind: i32,
    pub source: IterRecord,
    /// The mapper, predicate, or -- for `take` and `drop` -- nothing.
    pub callback: Value,
    /// How many values `take` may still yield, or `drop` must still discard.
    /// Infinite when the count was `Infinity`.
    pub remaining: f64,
    /// The index handed to the callback.
    pub counter: f64,
    /// `flatMap`'s current inner iterator, while one is open.
    pub inner: Option<IterRecord>,
    pub state: HelperState,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HelperState {
    Suspended,
    Running,
    Done,
}

impl Trace for IteratorHelperData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        self.source.trace(tracer);
        self.callback.trace(tracer);
        if let Some(i) = &self.inner {
            i.trace(tracer);
        }
    }

    fn clear(&mut self) {
        self.source.clear();
        self.callback = Value::Undefined;
        self.inner = None;
        self.state = HelperState::Done;
    }
}

pub const MAP: i32 = 0;
pub const FILTER: i32 = 1;
pub const TAKE: i32 = 2;
pub const DROP: i32 = 3;
pub const FLAT_MAP: i32 = 4;

const FOR_EACH: i32 = 0;
const REDUCE: i32 = 1;
const SOME: i32 = 2;
const EVERY: i32 = 3;
const FIND: i32 = 4;

/// Which half of the `constructor` / `@@toStringTag` accessor pair to build.
const TAG_CONSTRUCTOR: i32 = 0;
const TAG_TO_STRING: i32 = 1;

pub fn install(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .iterator_prototype
        .clone()
        .expect("installed during bootstrap");

    ctx.define_method(&proto, "map", helper, 1, MAP);
    ctx.define_method(&proto, "filter", helper, 1, FILTER);
    ctx.define_method(&proto, "take", helper, 1, TAKE);
    ctx.define_method(&proto, "drop", helper, 1, DROP);
    ctx.define_method(&proto, "flatMap", helper, 1, FLAT_MAP);
    ctx.define_method(&proto, "toArray", to_array, 0, 0);
    ctx.define_method(&proto, "forEach", consume, 1, FOR_EACH);
    ctx.define_method(&proto, "reduce", consume, 1, REDUCE);
    ctx.define_method(&proto, "some", consume, 1, SOME);
    ctx.define_method(&proto, "every", consume, 1, EVERY);
    ctx.define_method(&proto, "find", consume, 1, FIND);

    // `Iterator.prototype[Symbol.iterator]` returns the iterator itself.
    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    ctx.define_symbol_method(&proto, sym, "[Symbol.iterator]", self_iterator, 0, 0);

    let ctor = ctx.new_constructor("Iterator", iterator_constructor, 0, &proto, 0);
    ctx.define_method(&ctor, "from", iterator_from, 1, 0);
    install_concat(ctx, &ctor);

    // `constructor` and `@@toStringTag` are accessors whose setters write to the
    // receiver rather than to `Iterator.prototype`, so that a subclass can
    // assign them without corrupting the shared prototype.
    install_ignoring_setter(ctx, &proto, "constructor", TAG_CONSTRUCTOR);
    install_ignoring_setter(ctx, &proto, "Symbol.toStringTag", TAG_TO_STRING);

    install_helper_prototype(ctx);
    install_wrap_prototype(ctx);
}

/// Define one of the two `%Iterator.prototype%` accessors.
fn install_ignoring_setter(ctx: &mut Context, proto: &Gc<JsObject>, name: &str, magic: i32) {
    let get = ctx.new_native_function(tag_get, &format!("get {name}"), 0, magic);
    let set = ctx.new_native_function(tag_set, &format!("set {name}"), 1, magic);
    let key = if magic == TAG_CONSTRUCTOR {
        PropKey::Str(ctx.names.constructor.clone())
    } else {
        PropKey::Sym(ctx.well_known.get(WellKnownSymbol::ToStringTag).clone())
    };
    ctx.define_own(
        proto,
        key,
        Property::accessor(
            Some(Value::Object(get)),
            Some(Value::Object(set)),
            PropFlags::CONFIGURABLE,
        ),
    );
}

fn tag_get(ctx: &mut Context, _t: &Value, _a: &[Value], magic: i32) -> JsResult<Value> {
    if magic == TAG_CONSTRUCTOR {
        return Ok(iterator_ctor(ctx));
    }
    Ok(Value::Str(ctx.intern("Iterator")))
}

/// The `Iterator` constructor as the realm holds it.
fn iterator_ctor(ctx: &mut Context) -> Value {
    let global = ctx.global();
    let key = PropKey::from_string(&ctx.intern("Iterator"));
    let found = global.borrow().get_own(&key);
    found
        .and_then(|p| p.as_data().cloned())
        .unwrap_or(Value::Undefined)
}

/// `SetterThatIgnoresPrototypeProperties`: writing through the accessor lands
/// on the receiver, and writing to the prototype itself is refused.
fn tag_set(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let Value::Object(obj) = this else {
        return ctx.throw_type("not an object");
    };
    let home = ctx
        .intrinsics
        .iterator_prototype
        .clone()
        .expect("installed during bootstrap");
    if Gc::ptr_eq(obj, &home) {
        return ctx.throw_type("cannot assign to a property of Iterator.prototype");
    }
    let key = if magic == TAG_CONSTRUCTOR {
        PropKey::Str(ctx.names.constructor.clone())
    } else {
        PropKey::Sym(ctx.well_known.get(WellKnownSymbol::ToStringTag).clone())
    };
    let value = args.first().cloned().unwrap_or(Value::Undefined);
    match ctx.get_own_property(obj, &key)? {
        // An existing property is assigned through, so its attributes and any
        // setter of its own still apply.
        Some(_) => {
            ctx.set_property(this, &key, value, true)?;
        }
        None => {
            if !ctx.is_extensible(obj)? {
                return ctx.throw_type("the object is not extensible");
            }
            ctx.define_own(obj, key, Property::data(value, PropFlags::C_W_E));
        }
    }
    Ok(Value::Undefined)
}

fn self_iterator(_ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    Ok(this.clone())
}

fn iterator_constructor(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("Iterator requires 'new'");
    }
    // Abstract: only a subclass may reach the body, and even then only through
    // `super()`, which supplies a different new.target.
    let target = ctx.new_target().clone();
    let iterator = iterator_ctor(ctx);
    if let Value::Object(ctor) = &target {
        let is_base = matches!(&iterator, Value::Object(o) if Gc::ptr_eq(o, ctor));
        if !is_base {
            let key = PropKey::Str(ctx.names.prototype.clone());
            let proto = ctx.get_property(&target, &key)?;
            let obj =
                ctx.alloc_object(JsObject::new(ClassId::Iterator, proto.as_object().cloned()));
            return Ok(Value::Object(obj));
        }
    }
    ctx.throw_type("Iterator is abstract and cannot be constructed directly")
}

// ---------------------------------------------------------------------------
// Iterator records
// ---------------------------------------------------------------------------

/// `GetIteratorDirect`: pair an iterator with the `next` it has right now.
///
/// The `next` lookup is observable -- an accessor there runs exactly once -- so
/// it happens here rather than on every pull.
pub(crate) fn get_iterator_direct(ctx: &mut Context, iterator: Value) -> JsResult<IterRecord> {
    let next = ctx.get_property(&iterator, &PropKey::Str(ctx.names.next.clone()))?;
    Ok(IterRecord { iterator, next })
}

/// `GetIteratorFlattenable`: accept an iterable or a bare iterator.
fn get_iterator_flattenable(
    ctx: &mut Context,
    obj: Value,
    allow_strings: bool,
) -> JsResult<IterRecord> {
    if !obj.is_object() && !(allow_strings && matches!(obj, Value::Str(_))) {
        return ctx.throw_type("not an object");
    }
    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    let method = ctx.get_property(&obj, &PropKey::Sym(sym))?;
    let iterator = if method.is_undefined() || method.is_null() {
        obj
    } else if ctx.is_callable(&method) {
        ctx.call(method, obj, &[])?
    } else {
        return ctx.throw_type("Symbol.iterator is not callable");
    };
    if !iterator.is_object() {
        return ctx.throw_type("the iterator is not an object");
    }
    get_iterator_direct(ctx, iterator)
}

/// Pull one value. `Ok(None)` means the iterator is finished.
pub(crate) fn step(ctx: &mut Context, record: &IterRecord) -> JsResult<Option<Value>> {
    if !ctx.is_callable(&record.next) {
        return ctx.throw_type("the iterator has no 'next' method");
    }
    let r = ctx.call(record.next.clone(), record.iterator.clone(), &[])?;
    if !r.is_object() {
        return ctx.throw_type("the iterator result is not an object");
    }
    let done = ctx.get_property(&r, &PropKey::Str(ctx.names.done.clone()))?;
    if done.to_boolean() {
        return Ok(None);
    }
    let value = ctx.get_property(&r, &PropKey::Str(ctx.names.value.clone()))?;
    Ok(Some(value))
}

/// `IteratorClose`: give the iterator a chance to clean up.
///
/// A pending throw takes precedence over errors from the return method.
/// On normal completion only a missing method or an object result is valid.
pub(crate) fn close(ctx: &mut Context, iterator: &Value, had_error: bool) -> JsResult<()> {
    let key = PropKey::Str(ctx.names.r#return.clone());
    let f = match ctx.get_property(iterator, &key) {
        Ok(f) => f,
        Err(e) => return if had_error { Ok(()) } else { Err(e) },
    };
    if f.is_undefined() || f.is_null() {
        return Ok(());
    }
    if !ctx.is_callable(&f) {
        return if had_error {
            Ok(())
        } else {
            ctx.throw_type("'return' is not callable")
        };
    }
    match ctx.call(f, iterator.clone(), &[]) {
        Ok(r) => {
            if !had_error && !r.is_object() {
                return ctx.throw_type("the iterator result is not an object");
            }
            Ok(())
        }
        Err(e) => {
            if had_error {
                Ok(())
            } else {
                Err(e)
            }
        }
    }
}

/// Run `body`, closing `iterator` if it fails.
fn guard<T>(ctx: &mut Context, iterator: &Value, r: JsResult<T>) -> JsResult<T> {
    match r {
        Ok(v) => Ok(v),
        Err(e) => {
            let _ = close(ctx, iterator, true);
            Err(e)
        }
    }
}

// ---------------------------------------------------------------------------
// The helpers
// ---------------------------------------------------------------------------

fn helper(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    if !this.is_object() {
        return ctx.throw_type("an iterator helper requires an object");
    }
    let arg = args.first().cloned().unwrap_or(Value::Undefined);

    // The argument is validated before the iterator is touched, but a failure
    // still closes it -- which is observable when `this` is a live iterator.
    let mut remaining = f64::INFINITY;
    if matches!(magic, TAKE | DROP) {
        let n = match ctx.to_number(&arg) {
            Ok(n) => n,
            Err(e) => {
                let _ = close(ctx, this, true);
                return Err(e);
            }
        };
        if n.is_nan() || n < 0.0 {
            let _ = close(ctx, this, true);
            return ctx.throw_range("the count must not be negative");
        }
        remaining = crate::sys::fmath::trunc(n);
    } else if !ctx.is_callable(&arg) {
        let _ = close(ctx, this, true);
        return ctx.throw_type("the callback must be callable");
    }

    let source = get_iterator_direct(ctx, this.clone())?;
    let proto = ctx.intrinsics.iterator_helper_prototype.clone();
    let h = ctx.alloc_object(JsObject::with_data(
        ClassId::IteratorHelper,
        proto,
        ObjectData::IteratorHelper(Box::new(IteratorHelperData {
            kind: magic,
            source,
            callback: if matches!(magic, TAKE | DROP) {
                Value::Undefined
            } else {
                arg
            },
            remaining,
            counter: 0.0,
            inner: None,
            state: HelperState::Suspended,
        })),
    ));
    Ok(Value::Object(h))
}

fn install_helper_prototype(ctx: &mut Context) {
    let base = ctx.intrinsics.iterator_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::IteratorHelper, base));
    ctx.define_method(&proto, "next", helper_next, 0, 0);
    ctx.define_method(&proto, "return", helper_return, 0, 0);
    super::set_to_string_tag(ctx, &proto, "Iterator Helper");
    ctx.intrinsics.iterator_helper_prototype = Some(proto);
}

/// Read a helper's state, rejecting anything that is not one.
fn helper_of(ctx: &mut Context, this: &Value) -> JsResult<Gc<JsObject>> {
    match this {
        Value::Object(o) if matches!(o.borrow().data, ObjectData::IteratorHelper(_)) => {
            Ok(o.clone())
        }
        _ => ctx.throw_type("not an iterator helper"),
    }
}

/// Read one field out of a helper without holding the borrow.
fn with_helper<T>(obj: &Gc<JsObject>, f: impl FnOnce(&mut IteratorHelperData) -> T) -> T {
    let mut b = obj.borrow_mut();
    match &mut b.data {
        ObjectData::IteratorHelper(d) => f(d),
        _ => unreachable!("checked by the caller"),
    }
}

fn helper_return(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let obj = helper_of(ctx, this)?;
    let (state, source, inner) = with_helper(&obj, |d| {
        let s = d.state;
        d.state = HelperState::Done;
        (s, d.source.iterator.clone(), d.inner.take())
    });
    if state == HelperState::Running {
        return ctx.throw_type("the iterator helper is already running");
    }
    if state == HelperState::Suspended {
        if let Some(i) = inner {
            close(ctx, &i.iterator, false)?;
        }
        close(ctx, &source, false)?;
    }
    ctx.iter_result(Value::Undefined, true)
}

fn helper_next(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let obj = helper_of(ctx, this)?;
    let state = with_helper(&obj, |d| d.state);
    match state {
        HelperState::Running => return ctx.throw_type("the iterator helper is already running"),
        HelperState::Done => return ctx.iter_result(Value::Undefined, true),
        HelperState::Suspended => {}
    }
    with_helper(&obj, |d| d.state = HelperState::Running);

    let result = helper_pull(ctx, &obj);

    // Whatever happened, the helper is no longer running: it either has a value
    // to hand back or is finished for good.
    with_helper(&obj, |d| {
        d.state = match &result {
            Ok(Some(_)) => HelperState::Suspended,
            _ => HelperState::Done,
        }
    });
    match result {
        Ok(Some(v)) => ctx.iter_result(v, false),
        Ok(None) => ctx.iter_result(Value::Undefined, true),
        Err(e) => Err(e),
    }
}

/// Produce the helper's next value, or `None` once it is exhausted.
fn helper_pull(ctx: &mut Context, obj: &Gc<JsObject>) -> JsResult<Option<Value>> {
    let (kind, source, callback) =
        with_helper(obj, |d| (d.kind, d.source.clone(), d.callback.clone()));

    match kind {
        TAKE => {
            let left = with_helper(obj, |d| d.remaining);
            if left <= 0.0 {
                close(ctx, &source.iterator, false)?;
                return Ok(None);
            }
            with_helper(obj, |d| {
                if d.remaining.is_finite() {
                    d.remaining -= 1.0;
                }
            });
            step(ctx, &source)
        }

        DROP => {
            // The skipped values are pulled on the first call, not at
            // construction, which is what makes `drop` lazy.
            loop {
                let left = with_helper(obj, |d| d.remaining);
                if left <= 0.0 {
                    break;
                }
                with_helper(obj, |d| {
                    if d.remaining.is_finite() {
                        d.remaining -= 1.0;
                    }
                });
                if step(ctx, &source)?.is_none() {
                    return Ok(None);
                }
            }
            step(ctx, &source)
        }

        MAP => {
            let Some(value) = step(ctx, &source)? else {
                return Ok(None);
            };
            let index = with_helper(obj, |d| {
                let i = d.counter;
                d.counter += 1.0;
                i
            });
            let mapped = ctx.call(callback, Value::Undefined, &[value, Value::number(index)]);
            guard(ctx, &source.iterator, mapped).map(Some)
        }

        FILTER => loop {
            let Some(value) = step(ctx, &source)? else {
                return Ok(None);
            };
            let index = with_helper(obj, |d| {
                let i = d.counter;
                d.counter += 1.0;
                i
            });
            let keep = ctx.call(
                callback.clone(),
                Value::Undefined,
                &[value.clone(), Value::number(index)],
            );
            if guard(ctx, &source.iterator, keep)?.to_boolean() {
                return Ok(Some(value));
            }
        },

        _ => loop {
            // An inner iterator, if one is open, is drained before the outer
            // one is pulled again.
            let inner = with_helper(obj, |d| d.inner.clone());
            if let Some(inner) = inner {
                match step(ctx, &inner) {
                    Ok(Some(v)) => return Ok(Some(v)),
                    Ok(None) => {
                        with_helper(obj, |d| d.inner = None);
                    }
                    Err(e) => {
                        with_helper(obj, |d| d.inner = None);
                        let _ = close(ctx, &source.iterator, true);
                        return Err(e);
                    }
                }
                continue;
            }
            let Some(value) = step(ctx, &source)? else {
                return Ok(None);
            };
            let index = with_helper(obj, |d| {
                let i = d.counter;
                d.counter += 1.0;
                i
            });
            let mapped = ctx.call(
                callback.clone(),
                Value::Undefined,
                &[value, Value::number(index)],
            );
            let mapped = guard(ctx, &source.iterator, mapped)?;
            // Strings are not flattened, so that `flatMap` over words yields
            // words rather than characters.
            let record = get_iterator_flattenable(ctx, mapped, false);
            let record = guard(ctx, &source.iterator, record)?;
            with_helper(obj, |d| d.inner = Some(record));
        },
    }
}

// ---------------------------------------------------------------------------
// Iterator.from and its wrapper
// ---------------------------------------------------------------------------

fn iterator_from(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let source = args.first().cloned().unwrap_or(Value::Undefined);
    let record = get_iterator_flattenable(ctx, source, true)?;
    // Something that already inherits from `Iterator.prototype` needs no
    // wrapper: it has the helpers already.
    let proto = ctx
        .intrinsics
        .iterator_prototype
        .clone()
        .expect("installed during bootstrap");
    if let Value::Object(o) = &record.iterator {
        let mut cur = ctx.get_prototype_of(o)?;
        while let Some(p) = cur {
            if Gc::ptr_eq(&p, &proto) {
                return Ok(record.iterator.clone());
            }
            cur = ctx.get_prototype_of(&p)?;
        }
    }
    let wrap_proto = ctx.intrinsics.iterator_wrap_prototype.clone();
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::IteratorWrap,
        wrap_proto,
        ObjectData::IteratorWrap(record),
    ));
    Ok(Value::Object(obj))
}

fn install_wrap_prototype(ctx: &mut Context) {
    let base = ctx.intrinsics.iterator_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::IteratorWrap, base));
    ctx.define_method(&proto, "next", wrap_next, 0, 0);
    ctx.define_method(&proto, "return", wrap_return, 0, 0);
    ctx.intrinsics.iterator_wrap_prototype = Some(proto);
}

fn wrap_record(ctx: &mut Context, this: &Value) -> JsResult<IterRecord> {
    match this {
        Value::Object(o) => match &o.borrow().data {
            ObjectData::IteratorWrap(r) => Ok(r.clone()),
            _ => ctx.throw_type("not a wrapped iterator"),
        },
        _ => ctx.throw_type("not a wrapped iterator"),
    }
}

fn wrap_next(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let r = wrap_record(ctx, this)?;
    ctx.call(r.next, r.iterator, &[])
}

fn wrap_return(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let r = wrap_record(ctx, this)?;
    let key = PropKey::Str(ctx.names.r#return.clone());
    let f = ctx.get_property(&r.iterator, &key)?;
    if f.is_undefined() || f.is_null() {
        return ctx.iter_result(Value::Undefined, true);
    }
    ctx.call(f, r.iterator, &[])
}

// ---------------------------------------------------------------------------
// The consuming helpers
// ---------------------------------------------------------------------------

fn to_array(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    if !this.is_object() {
        return ctx.throw_type("an iterator helper requires an object");
    }
    let record = get_iterator_direct(ctx, this.clone())?;
    let mut out = Vec::new();
    while let Some(v) = step(ctx, &record)? {
        out.push(v);
    }
    Ok(Value::Object(ctx.new_array_from(out)))
}

fn consume(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    if !this.is_object() {
        return ctx.throw_type("an iterator helper requires an object");
    }
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        let _ = close(ctx, this, true);
        return ctx.throw_type("the callback must be callable");
    }
    let record = get_iterator_direct(ctx, this.clone())?;
    let mut acc = if magic == REDUCE {
        args.get(1).cloned()
    } else {
        None
    };
    let mut index = 0.0f64;

    loop {
        let Some(v) = step(ctx, &record)? else { break };
        let i = Value::number(index);
        index += 1.0;
        match magic {
            FOR_EACH => {
                let r = ctx.call(callback.clone(), Value::Undefined, &[v, i]);
                guard(ctx, &record.iterator, r)?;
            }
            REDUCE => {
                acc = Some(match acc.take() {
                    Some(a) => {
                        let r = ctx.call(callback.clone(), Value::Undefined, &[a, v, i]);
                        guard(ctx, &record.iterator, r)?
                    }
                    // With no initial value the first item seeds the fold, and
                    // the callback is not called for it.
                    None => {
                        index = 1.0;
                        v
                    }
                });
            }
            SOME => {
                let r = ctx.call(callback.clone(), Value::Undefined, &[v, i]);
                if guard(ctx, &record.iterator, r)?.to_boolean() {
                    close(ctx, &record.iterator, false)?;
                    return Ok(Value::Bool(true));
                }
            }
            EVERY => {
                let r = ctx.call(callback.clone(), Value::Undefined, &[v, i]);
                if !guard(ctx, &record.iterator, r)?.to_boolean() {
                    close(ctx, &record.iterator, false)?;
                    return Ok(Value::Bool(false));
                }
            }
            _ => {
                let r = ctx.call(callback.clone(), Value::Undefined, &[v.clone(), i]);
                if guard(ctx, &record.iterator, r)?.to_boolean() {
                    close(ctx, &record.iterator, false)?;
                    return Ok(v);
                }
            }
        }
    }

    Ok(match magic {
        REDUCE => match acc {
            Some(a) => a,
            None => return ctx.throw_type("reduce of an empty iterator with no initial value"),
        },
        SOME => Value::Bool(false),
        EVERY => Value::Bool(true),
        _ => Value::Undefined,
    })
}

// ---------------------------------------------------------------------------
// Iterator.concat
// ---------------------------------------------------------------------------

/// The state of an `Iterator.concat` result: the iterables still to visit and
/// the one currently open.
pub struct IteratorConcatData {
    /// Each argument paired with the `Symbol.iterator` method read from it,
    /// which is looked up once, when `concat` is called.
    pub pending: Vec<(Value, Value)>,
    pub index: usize,
    pub current: Option<IterRecord>,
    pub state: HelperState,
}

impl Trace for IteratorConcatData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        for (a, b) in &self.pending {
            a.trace(tracer);
            b.trace(tracer);
        }
        if let Some(c) = &self.current {
            c.trace(tracer);
        }
    }

    fn clear(&mut self) {
        self.pending.clear();
        self.current = None;
        self.state = HelperState::Done;
    }
}

pub(crate) fn install_concat(ctx: &mut Context, ctor: &Gc<JsObject>) {
    ctx.define_method(ctor, "concat", concat, 0, 0);

    let base = ctx.intrinsics.iterator_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::IteratorConcat, base));
    ctx.define_method(&proto, "next", concat_next, 0, 0);
    ctx.define_method(&proto, "return", concat_return, 0, 0);
    super::set_to_string_tag(ctx, &proto, "Iterator Helper");
    ctx.intrinsics.iterator_concat_prototype = Some(proto);
}

fn concat(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    let mut pending = Vec::with_capacity(args.len());
    for a in args {
        if !a.is_object() {
            return ctx.throw_type("Iterator.concat requires objects");
        }
        let method = ctx.get_property(a, &PropKey::Sym(sym.clone()))?;
        if !ctx.is_callable(&method) {
            return ctx.throw_type("the argument is not iterable");
        }
        pending.push((a.clone(), method));
    }
    let proto = ctx.intrinsics.iterator_concat_prototype.clone();
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::IteratorConcat,
        proto,
        ObjectData::IteratorConcat(Box::new(IteratorConcatData {
            pending,
            index: 0,
            current: None,
            state: HelperState::Suspended,
        })),
    ));
    Ok(Value::Object(obj))
}

fn concat_of(ctx: &mut Context, this: &Value) -> JsResult<Gc<JsObject>> {
    match this {
        Value::Object(o) if matches!(o.borrow().data, ObjectData::IteratorConcat(_)) => {
            Ok(o.clone())
        }
        _ => ctx.throw_type("not an Iterator.concat result"),
    }
}

fn with_concat<T>(obj: &Gc<JsObject>, f: impl FnOnce(&mut IteratorConcatData) -> T) -> T {
    let mut b = obj.borrow_mut();
    match &mut b.data {
        ObjectData::IteratorConcat(d) => f(d),
        _ => unreachable!("checked by the caller"),
    }
}

fn concat_next(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let obj = concat_of(ctx, this)?;
    match with_concat(&obj, |d| d.state) {
        // User code reached from inside a pull -- a `Symbol.iterator` method, a
        // `next` getter, a `value` getter -- must not re-enter.
        HelperState::Running => return ctx.throw_type("the iterator is already running"),
        HelperState::Done => return ctx.iter_result(Value::Undefined, true),
        HelperState::Suspended => {}
    }
    with_concat(&obj, |d| d.state = HelperState::Running);
    let result = concat_pull(ctx, &obj);
    with_concat(&obj, |d| {
        d.state = match &result {
            Ok(Some(_)) => HelperState::Suspended,
            _ => HelperState::Done,
        }
    });
    match result {
        Ok(Some(v)) => ctx.iter_result(v, false),
        Ok(None) => ctx.iter_result(Value::Undefined, true),
        Err(e) => Err(e),
    }
}

fn concat_pull(ctx: &mut Context, obj: &Gc<JsObject>) -> JsResult<Option<Value>> {
    loop {
        let current = with_concat(obj, |d| d.current.clone());
        if let Some(record) = current {
            match step(ctx, &record)? {
                Some(v) => return Ok(Some(v)),
                None => with_concat(obj, |d| d.current = None),
            }
            continue;
        }
        let next_source = with_concat(obj, |d| {
            let item = d.pending.get(d.index).cloned();
            if item.is_some() {
                d.index += 1;
            }
            item
        });
        let Some((source, method)) = next_source else {
            return Ok(None);
        };
        let iterator = ctx.call(method, source, &[])?;
        if !iterator.is_object() {
            return ctx.throw_type("the iterator is not an object");
        }
        let record = get_iterator_direct(ctx, iterator)?;
        with_concat(obj, |d| d.current = Some(record));
    }
}

fn concat_return(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let obj = concat_of(ctx, this)?;
    let (state, current) = with_concat(&obj, |d| (d.state, d.current.clone()));
    if state == HelperState::Running {
        return ctx.throw_type("the iterator is already running");
    }
    with_concat(&obj, |d| {
        d.state = HelperState::Done;
        d.current = None;
    });
    if state == HelperState::Suspended {
        if let Some(r) = current {
            close(ctx, &r.iterator, false)?;
        }
    }
    ctx.iter_result(Value::Undefined, true)
}
