//! `Promise`.
//!
//! State transitions are one-way and happen at most once, which the
//! `already_settled` latch on each resolving-function pair enforces. Reactions
//! never run synchronously: settling a promise queues a microtask, so the order
//! in which `then` callbacks run is the order they were queued, independent of
//! when the promise settled.

use crate::context::Context;
use crate::gc::{Gc, Trace, Tracer};
use crate::object::{ClassId, JsObject, ObjectData, PropFlags};
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

/// A promise's settled state.
#[derive(Clone)]
pub enum PromiseState {
    Pending,
    Fulfilled(Value),
    Rejected(Value),
}

/// One `then` registration, waiting for the promise to settle.
pub struct Reaction {
    pub on_fulfilled: Value,
    pub on_rejected: Value,
    /// The promise `then` returned, which the handler's result settles.
    pub result: Value,
}

pub struct PromiseData {
    pub state: PromiseState,
    pub reactions: Vec<Reaction>,
    /// Set once a rejection has a handler, so an unhandled-rejection report can
    /// tell the two cases apart.
    pub handled: bool,
    /// Set once the host has been told this promise rejected with nothing to
    /// handle it, so that telling it the rejection was handled happens at most
    /// once and only after the first report.
    pub reported: bool,
}

impl Trace for PromiseData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        match &self.state {
            PromiseState::Fulfilled(v) | PromiseState::Rejected(v) => v.trace(tracer),
            PromiseState::Pending => {}
        }
        for r in &self.reactions {
            r.on_fulfilled.trace(tracer);
            r.on_rejected.trace(tracer);
            r.result.trace(tracer);
        }
    }

    fn clear(&mut self) {
        self.state = PromiseState::Pending;
        self.reactions.clear();
    }
}

pub fn install(ctx: &mut Context) {
    let base = ctx.intrinsics.object_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::Promise, base));
    ctx.define_method(&proto, "then", then, 2, 0);
    ctx.define_method(&proto, "catch", catch, 1, 0);
    ctx.define_method(&proto, "finally", finally, 1, 0);
    super::set_to_string_tag(ctx, &proto, "Promise");
    ctx.intrinsics.promise_prototype = Some(proto.clone());

    let ctor = ctx.new_constructor("Promise", constructor, 1, &proto, 0);
    ctx.define_method(&ctor, "resolve", promise_resolve_static, 1, 0);
    ctx.define_method(&ctor, "reject", promise_reject_static, 1, 0);
    ctx.define_method(&ctor, "all", combinator, 1, ALL);
    ctx.define_method(&ctor, "allSettled", combinator, 1, ALL_SETTLED);
    ctx.define_method(&ctor, "race", combinator, 1, RACE);
    ctx.define_method(&ctor, "any", combinator, 1, ANY);
    ctx.define_method(&ctor, "withResolvers", with_resolvers, 0, 0);
    ctx.define_method(&ctor, "try", promise_try, 1, 0);
    super::install_species(ctx, &ctor);
    ctx.intrinsics.promise_constructor = Some(ctor);
}

const ALL: i32 = 0;
const ALL_SETTLED: i32 = 1;
const RACE: i32 = 2;
const ANY: i32 = 3;

impl Context {
    /// A fresh pending promise.
    pub fn new_promise(&mut self) -> Gc<JsObject> {
        self.new_promise_from(None)
    }

    /// A fresh pending promise derived from `parent`, which is what `then`
    /// produces. A host watching promises is told which one it came from.
    pub fn new_promise_from(&mut self, parent: Option<&Gc<JsObject>>) -> Gc<JsObject> {
        let p = self.alloc_promise();
        self.notify_promise(crate::context::PromiseStage::Init, &p, parent);
        p
    }

    fn alloc_promise(&mut self) -> Gc<JsObject> {
        let proto = self.intrinsics.promise_prototype.clone();
        self.alloc_object(JsObject::with_data(
            ClassId::Promise,
            proto,
            ObjectData::Promise(PromiseData {
                state: PromiseState::Pending,
                reactions: Vec::new(),
                handled: false,
                reported: false,
            }),
        ))
    }

    /// The `(resolve, reject)` pair for `promise`.
    ///
    /// They share a latch so that only the first call to either has any effect,
    /// which is what makes a promise settle at most once even when an executor
    /// calls both.
    pub fn promise_resolving_functions(&mut self, promise: &Gc<JsObject>) -> (Value, Value) {
        let latch = self.new_object();
        let resolve = self.new_native_function(resolve_fn, "", 1, 0);
        let reject = self.new_native_function(reject_fn, "", 1, 0);
        for f in [&resolve, &reject] {
            self.define_value(
                f,
                "__promise",
                Value::Object(promise.clone()),
                PropFlags::NONE,
            );
            self.define_value(f, "__latch", Value::Object(latch.clone()), PropFlags::NONE);
        }
        (Value::Object(resolve), Value::Object(reject))
    }

    /// Settle `promise`, queueing every reaction that was waiting.
    pub fn settle_promise(&mut self, promise: &Gc<JsObject>, value: Value, rejected: bool) {
        let reactions = {
            let mut b = promise.borrow_mut();
            let ObjectData::Promise(p) = &mut b.data else {
                return;
            };
            // Only a pending promise can settle.
            if !matches!(p.state, PromiseState::Pending) {
                return;
            }
            p.state = if rejected {
                PromiseState::Rejected(value.clone())
            } else {
                PromiseState::Fulfilled(value.clone())
            };
            core::mem::take(&mut p.reactions)
        };
        // Only a fulfilment is a resolution; a rejection is reported through
        // the rejection tracker instead.
        if !rejected {
            self.notify_promise(crate::context::PromiseStage::Resolve, promise, None);
        }
        // A rejection nobody is waiting for is reported to the host, which is
        // how an embedder learns about an unhandled rejection.
        if rejected && reactions.is_empty() {
            self.report_rejection(promise, value.clone());
        }
        for r in reactions {
            self.queue_reaction(r, value.clone(), rejected);
        }
    }

    /// Tell the host a promise rejected with nothing to handle it.
    fn report_rejection(&mut self, promise: &Gc<JsObject>, reason: Value) {
        let report = {
            let mut b = promise.borrow_mut();
            match &mut b.data {
                ObjectData::Promise(p) if !p.handled && !p.reported => {
                    p.reported = true;
                    true
                }
                _ => false,
            }
        };
        if report {
            self.notify_rejection(promise, reason, false);
        }
    }

    /// Tell the host a rejection that was reported has since been handled.
    pub fn report_rejection_handled(&mut self, promise: &Gc<JsObject>) {
        let reason = {
            let mut b = promise.borrow_mut();
            match &mut b.data {
                ObjectData::Promise(p) if p.reported && !p.handled => {
                    p.handled = true;
                    match &p.state {
                        PromiseState::Rejected(v) => v.clone(),
                        _ => Value::Undefined,
                    }
                }
                _ => return,
            }
        };
        self.notify_rejection(promise, reason, true);
    }

    /// Queue the microtask that runs one reaction.
    fn queue_reaction(&mut self, reaction: Reaction, value: Value, rejected: bool) {
        let handler = if rejected {
            reaction.on_rejected.clone()
        } else {
            reaction.on_fulfilled.clone()
        };
        let job = self.new_native_function(run_reaction, "", 0, 0);
        self.define_value(&job, "__handler", handler, PropFlags::NONE);
        self.define_value(&job, "__result", reaction.result, PropFlags::NONE);
        self.define_value(&job, "__value", value, PropFlags::NONE);
        self.define_value(&job, "__rejected", Value::Bool(rejected), PropFlags::NONE);
        self.enqueue_job(Value::Object(job), Vec::new());
    }

    /// Register a reaction, running it immediately as a job when the promise has
    /// already settled.
    pub fn promise_then(
        &mut self,
        promise: &Gc<JsObject>,
        on_fulfilled: Value,
        on_rejected: Value,
        result: Value,
    ) {
        let state = {
            let mut b = promise.borrow_mut();
            let ObjectData::Promise(p) = &mut b.data else {
                return;
            };
            let was_reported = p.reported && !p.handled;
            p.handled = true;
            (p.state.clone(), was_reported)
        };
        // Attaching a handler to a rejection the host already heard about
        // takes it back.
        let (state, was_reported) = state;
        if was_reported {
            let reason = match &state {
                PromiseState::Rejected(v) => v.clone(),
                _ => Value::Undefined,
            };
            self.notify_rejection(promise, reason, true);
        }
        let reaction = Reaction {
            on_fulfilled,
            on_rejected,
            result,
        };
        match state {
            PromiseState::Pending => {
                let mut b = promise.borrow_mut();
                if let ObjectData::Promise(p) = &mut b.data {
                    p.reactions.push(reaction);
                }
            }
            PromiseState::Fulfilled(v) => self.queue_reaction(reaction, v, false),
            PromiseState::Rejected(v) => self.queue_reaction(reaction, v, true),
        }
    }

    /// `PromiseResolve`: return `value` if it is already a promise, otherwise a
    /// promise fulfilled with it.
    pub fn promise_resolve_value(&mut self, value: Value) -> JsResult<Gc<JsObject>> {
        if let Value::Object(o) = &value {
            if matches!(o.borrow().data, ObjectData::Promise(_)) {
                return Ok(o.clone());
            }
        }
        let p = self.new_promise();
        let (resolve, _) = self.promise_resolving_functions(&p);
        self.call(resolve, Value::Undefined, &[value])?;
        Ok(p)
    }

    /// A promise already rejected with `reason`.
    pub fn promise_rejected(&mut self, reason: Value) -> Gc<JsObject> {
        let p = self.new_promise();
        self.settle_promise(&p, reason, true);
        p
    }
}

/// The `resolve` half of a resolving-function pair.
fn resolve_fn(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let Some((promise, latched)) = take_latch(ctx)? else {
        return Ok(Value::Undefined);
    };
    let _ = latched;
    let value = args.first().cloned().unwrap_or(Value::Undefined);

    // Resolving with the promise itself would make it wait on itself forever.
    if let Value::Object(o) = &value {
        if Gc::ptr_eq(o, &promise) {
            let e = ctx.type_error("a promise cannot be resolved with itself");
            ctx.settle_promise(&promise, e, true);
            return Ok(Value::Undefined);
        }
    }

    // A thenable is adopted: this promise settles however that one does.
    if value.is_object() {
        let then = ctx.get_property(&value, &PropKey::from_string(&ctx.intern("then")))?;
        if ctx.is_callable(&then) {
            let job = ctx.new_native_function(adopt_thenable, "", 0, 0);
            ctx.define_value(&job, "__promise", Value::Object(promise), PropFlags::NONE);
            ctx.define_value(&job, "__thenable", value, PropFlags::NONE);
            ctx.define_value(&job, "__then", then, PropFlags::NONE);
            ctx.enqueue_job(Value::Object(job), Vec::new());
            return Ok(Value::Undefined);
        }
    }

    ctx.settle_promise(&promise, value, false);
    Ok(Value::Undefined)
}

fn reject_fn(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let Some((promise, _)) = take_latch(ctx)? else {
        return Ok(Value::Undefined);
    };
    let reason = args.first().cloned().unwrap_or(Value::Undefined);
    ctx.settle_promise(&promise, reason, true);
    Ok(Value::Undefined)
}

/// Claim the shared latch, returning the promise when this is the first call.
fn take_latch(ctx: &mut Context) -> JsResult<Option<(Gc<JsObject>, bool)>> {
    let latch = ctx.callee_slot("__latch")?;
    let Value::Object(latch) = latch else {
        return Ok(None);
    };
    let done_key = PropKey::from_string(&ctx.intern("done"));
    if latch.borrow().has_own(&done_key) {
        return Ok(None);
    }
    ctx.define_own(
        &latch,
        done_key,
        crate::object::Property::data(Value::Bool(true), PropFlags::NONE),
    );
    let promise = ctx.callee_slot("__promise")?;
    let Value::Object(promise) = promise else {
        return Ok(None);
    };
    Ok(Some((promise, true)))
}

/// Call a thenable's `then` with this promise's resolving functions.
fn adopt_thenable(ctx: &mut Context, _this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let promise = ctx.callee_slot("__promise")?;
    let thenable = ctx.callee_slot("__thenable")?;
    let then = ctx.callee_slot("__then")?;
    let Value::Object(promise) = promise else {
        return Ok(Value::Undefined);
    };
    let (resolve, reject) = ctx.promise_resolving_functions(&promise);
    // A host watching promises sees the adoption bracketed: this is the one
    // job that runs code on a promise's behalf rather than a handler the
    // script attached.
    ctx.notify_promise(crate::context::PromiseStage::Before, &promise, None);
    // A `then` that throws rejects this promise, unless it already settled.
    let outcome = ctx.call(then, thenable, &[resolve, reject.clone()]);
    ctx.notify_promise(crate::context::PromiseStage::After, &promise, None);
    if let Err(e) = outcome {
        ctx.call(reject, Value::Undefined, &[e])?;
    }
    Ok(Value::Undefined)
}

/// Run one queued reaction.
fn run_reaction(ctx: &mut Context, _this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let handler = ctx.callee_slot("__handler")?;
    let result = ctx.callee_slot("__result")?;
    let value = ctx.callee_slot("__value")?;
    let rejected = ctx.callee_slot("__rejected")?.to_boolean();

    let Value::Object(result_promise) = result else {
        return Ok(Value::Undefined);
    };

    if !ctx.is_callable(&handler) {
        // With no handler the outcome passes straight through.
        ctx.settle_promise(&result_promise, value, rejected);
        return Ok(Value::Undefined);
    }

    run_handler(ctx, handler, value, &result_promise)
}

/// Call one reaction's handler and settle the promise it feeds.
fn run_handler(
    ctx: &mut Context,
    handler: Value,
    value: Value,
    result_promise: &Gc<JsObject>,
) -> JsResult<Value> {
    let result_promise = result_promise.clone();
    match ctx.call(handler, Value::Undefined, &[value]) {
        Ok(v) => {
            // The handler's result is resolved, so returning a promise chains.
            let (resolve, _) = ctx.promise_resolving_functions(&result_promise);
            ctx.call(resolve, Value::Undefined, &[v])?;
        }
        // An uncatchable error is not a rejection: it leaves the job, which is
        // how an embedder's interrupt reaches the host through async code.
        Err(e) if ctx.is_uncatchable(&e) => return Err(e),
        Err(e) => ctx.settle_promise(&result_promise, e, true),
    }
    Ok(Value::Undefined)
}

/// `new Promise(executor)`.
fn constructor(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("Promise requires 'new'");
    }
    let executor = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&executor) {
        return ctx.throw_type("the Promise executor must be callable");
    }
    let promise = ctx.new_promise();
    let fallback = promise.borrow().proto().cloned();
    let proto = ctx.prototype_from_new_target(fallback)?;
    promise.borrow_mut().set_proto(proto);
    let (resolve, reject) = ctx.promise_resolving_functions(&promise);
    // An executor that throws rejects the promise, unless it already settled.
    if let Err(e) = ctx.call(executor, Value::Undefined, &[resolve, reject.clone()]) {
        ctx.call(reject, Value::Undefined, &[e])?;
    }
    Ok(Value::Object(promise))
}

fn this_promise(ctx: &mut Context, this: &Value) -> JsResult<Gc<JsObject>> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a promise");
    };
    if !matches!(o.borrow().data, ObjectData::Promise(_)) {
        return ctx.throw_type("not a promise");
    }
    Ok(o.clone())
}

fn then(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let promise = this_promise(ctx, this)?;
    let on_fulfilled = args.first().cloned().unwrap_or(Value::Undefined);
    let on_rejected = args.get(1).cloned().unwrap_or(Value::Undefined);
    let result = ctx.new_promise_from(Some(&promise));
    ctx.promise_then(
        &promise,
        on_fulfilled,
        on_rejected,
        Value::Object(result.clone()),
    );
    Ok(Value::Object(result))
}

fn catch(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let on_rejected = args.first().cloned().unwrap_or(Value::Undefined);
    let f = ctx.get_property(this, &PropKey::from_string(&ctx.intern("then")))?;
    ctx.call(f, this.clone(), &[Value::Undefined, on_rejected])
}

/// `finally` runs its callback on either outcome and passes the original
/// settlement through.
fn finally(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    let on_finally = ctx.new_native_function(finally_pass_through, "", 1, 0);
    ctx.define_value(&on_finally, "__callback", callback.clone(), PropFlags::NONE);
    ctx.define_value(
        &on_finally,
        "__rethrow",
        Value::Bool(false),
        PropFlags::NONE,
    );
    let on_reject = ctx.new_native_function(finally_pass_through, "", 1, 0);
    ctx.define_value(&on_reject, "__callback", callback, PropFlags::NONE);
    ctx.define_value(&on_reject, "__rethrow", Value::Bool(true), PropFlags::NONE);

    let f = ctx.get_property(this, &PropKey::from_string(&ctx.intern("then")))?;
    ctx.call(
        f,
        this.clone(),
        &[Value::Object(on_finally), Value::Object(on_reject)],
    )
}

fn finally_pass_through(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let callback = ctx.callee_slot("__callback")?;
    let rethrow = ctx.callee_slot("__rethrow")?.to_boolean();
    if ctx.is_callable(&callback) {
        ctx.call(callback, Value::Undefined, &[])?;
    }
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    if rethrow {
        Err(v)
    } else {
        Ok(v)
    }
}

fn promise_resolve_static(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    Ok(Value::Object(ctx.promise_resolve_value(v)?))
}

fn promise_reject_static(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    Ok(Value::Object(ctx.promise_rejected(v)))
}

/// `Promise.all`, `allSettled`, `race` and `any`, which differ only in how they
/// combine the individual outcomes.
fn combinator(ctx: &mut Context, _this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let iterable = args.first().cloned().unwrap_or(Value::Undefined);
    let items = ctx.iterate_to_vec(&iterable)?;
    let result = ctx.new_promise();
    let count = items.len();

    // An empty input settles immediately, and each combinator settles it
    // differently.
    if count == 0 {
        match magic {
            ALL | ALL_SETTLED => {
                let empty = ctx.new_array_from(Vec::new());
                ctx.settle_promise(&result, Value::Object(empty), false);
            }
            ANY => {
                let errors = Value::Object(ctx.new_array_from(Vec::new()));
                let message = ctx.intern("all input promises were rejected");
                let e = ctx.new_aggregate_error(errors, Some(message));
                ctx.settle_promise(&result, e, true);
            }
            // `race` on an empty iterable never settles.
            _ => {}
        }
        return Ok(Value::Object(result));
    }

    // Shared bookkeeping, held in an ordinary object so the per-item callbacks
    // can reach it without needing capturing closures.
    let state = ctx.new_object();
    let slots = ctx.new_array_from(vec![Value::Undefined; count]);
    ctx.define_value(
        &state,
        "__result",
        Value::Object(result.clone()),
        PropFlags::NONE,
    );
    ctx.define_value(&state, "__slots", Value::Object(slots), PropFlags::NONE);
    ctx.define_value(
        &state,
        "__remaining",
        Value::number(count as f64),
        PropFlags::C_W,
    );
    ctx.define_value(&state, "__mode", Value::Int(magic), PropFlags::NONE);

    for (i, item) in items.into_iter().enumerate() {
        let p = ctx.promise_resolve_value(item)?;
        let on_ok = ctx.new_native_function(combinator_settle, "", 1, 0);
        let on_err = ctx.new_native_function(combinator_settle, "", 1, 0);
        for (f, rejected) in [(&on_ok, false), (&on_err, true)] {
            ctx.define_value(f, "__state", Value::Object(state.clone()), PropFlags::NONE);
            ctx.define_value(f, "__index", Value::number(i as f64), PropFlags::NONE);
            ctx.define_value(f, "__rejected", Value::Bool(rejected), PropFlags::NONE);
        }
        let inner = ctx.new_promise();
        ctx.promise_then(
            &p,
            Value::Object(on_ok),
            Value::Object(on_err),
            Value::Object(inner),
        );
    }

    Ok(Value::Object(result))
}

/// One input promise of a combinator has settled.
fn combinator_settle(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let state = ctx.callee_slot("__state")?;
    let index = ctx.callee_slot("__index")?;
    let rejected = ctx.callee_slot("__rejected")?.to_boolean();
    let value = args.first().cloned().unwrap_or(Value::Undefined);

    let result = ctx.get_property(&state, &PropKey::from_string(&ctx.intern("__result")))?;
    let slots = ctx.get_property(&state, &PropKey::from_string(&ctx.intern("__slots")))?;
    let mode_value = ctx.get_property(&state, &PropKey::from_string(&ctx.intern("__mode")))?;
    let mode = ctx.to_int32(&mode_value)?;
    let Value::Object(result_promise) = result else {
        return Ok(Value::Undefined);
    };
    let i = ctx.to_length(&index)? as usize;

    match mode {
        RACE => {
            // The first to settle wins, in either direction.
            ctx.settle_promise(&result_promise, value, rejected);
            return Ok(Value::Undefined);
        }
        ALL if rejected => {
            ctx.settle_promise(&result_promise, value, true);
            return Ok(Value::Undefined);
        }
        ANY if !rejected => {
            ctx.settle_promise(&result_promise, value, false);
            return Ok(Value::Undefined);
        }
        _ => {}
    }

    // Record this outcome in its slot.
    let slot_value = if mode == ALL_SETTLED {
        let o = ctx.new_object();
        if rejected {
            ctx.define_value(
                &o,
                "status",
                Value::Str(ctx.intern("rejected")),
                PropFlags::C_W_E,
            );
            ctx.define_value(&o, "reason", value, PropFlags::C_W_E);
        } else {
            ctx.define_value(
                &o,
                "status",
                Value::Str(ctx.intern("fulfilled")),
                PropFlags::C_W_E,
            );
            ctx.define_value(&o, "value", value, PropFlags::C_W_E);
        }
        Value::Object(o)
    } else {
        value
    };
    ctx.set_property(&slots, &PropKey::Index(i as u32), slot_value, false)?;

    // The last outstanding input settles the combined promise.
    let remaining_key = PropKey::from_string(&ctx.intern("__remaining"));
    let remaining_value = ctx.get_property(&state, &remaining_key)?;
    let remaining = ctx.to_length(&remaining_value)? - 1;
    ctx.set_property(
        &state,
        &remaining_key,
        Value::number(remaining as f64),
        false,
    )?;
    if remaining == 0 {
        match mode {
            ANY => {
                let message = ctx.intern("all input promises were rejected");
                let e = ctx.new_aggregate_error(slots, Some(message));
                ctx.settle_promise(&result_promise, e, true);
            }
            _ => ctx.settle_promise(&result_promise, slots, false),
        }
    }
    Ok(Value::Undefined)
}

/// `Promise.withResolvers()`: a promise together with the two functions that
/// settle it, which saves the executor-closure dance.
fn with_resolvers(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let promise = ctx.new_promise();
    let (resolve, reject) = ctx.promise_resolving_functions(&promise);
    let out = ctx.new_object();
    ctx.define_value(&out, "promise", Value::Object(promise), PropFlags::C_W_E);
    ctx.define_value(&out, "resolve", resolve, PropFlags::C_W_E);
    ctx.define_value(&out, "reject", reject, PropFlags::C_W_E);
    Ok(Value::Object(out))
}

/// `Promise.try(f, ...args)`: run `f` now and capture its outcome.
fn promise_try(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let f = args.first().cloned().unwrap_or(Value::Undefined);
    let rest: Vec<Value> = args.iter().skip(1).cloned().collect();
    let promise = ctx.new_promise();
    let (resolve, reject) = ctx.promise_resolving_functions(&promise);
    match ctx.call(f, Value::Undefined, &rest) {
        Ok(v) => {
            ctx.call(resolve, Value::Undefined, &[v])?;
        }
        Err(e) => {
            ctx.call(reject, Value::Undefined, &[e])?;
        }
    }
    Ok(Value::Object(promise))
}
