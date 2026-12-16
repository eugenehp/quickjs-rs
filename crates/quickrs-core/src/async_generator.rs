//! Async generators: `async function*`.
//!
//! An async generator combines the two suspension points the interpreter
//! already supports. `await` parks the frame on a promise, exactly as in an
//! async function; `yield` parks it on the next request from the consumer.
//! Requests queue up, so calling `next` twice before the first settles is well
//! defined.

use crate::context::Context;
use crate::gc::{Gc, Trace, Tracer};
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags};
use crate::sys::prelude::*;
use crate::sys::{Lock, SlotBool};
use crate::value::{JsResult, Value};
use crate::vm::{Frame, Resumed};

/// One pending `next`, `return` or `throw`.
pub struct AsyncRequest {
    pub promise: Gc<JsObject>,
    pub kind: RequestKind,
    pub value: Value,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RequestKind {
    Next,
    Return,
    Throw,
}

/// A suspended async generator.
pub struct AsyncGeneratorData {
    pub frame: Lock<Option<Box<Frame>>>,
    pub queue: Lock<Vec<AsyncRequest>>,
    /// True while the body is running or parked on an `await`, so that a new
    /// request waits its turn instead of re-entering the frame.
    pub running: SlotBool,
}

impl Trace for AsyncGeneratorData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        if let Ok(f) = self.frame.try_borrow() {
            if let Some(frame) = f.as_ref() {
                frame.trace(tracer);
            }
        }
        if let Ok(q) = self.queue.try_borrow() {
            for r in q.iter() {
                tracer.visit(&r.promise);
                r.value.trace(tracer);
            }
        }
    }

    fn clear(&mut self) {
        if let Ok(mut f) = self.frame.try_borrow_mut() {
            *f = None;
        }
        if let Ok(mut q) = self.queue.try_borrow_mut() {
            q.clear();
        }
    }
}

/// How a parked async generator is being woken.
enum Step {
    /// The next queued request.
    Request,
    /// The awaited value fulfilled.
    Resume(Value),
    /// The awaited value rejected.
    Throw(Value),
}

impl Context {
    /// Build the object `async function*` returns.
    pub(crate) fn make_async_generator(&mut self, frame: Box<Frame>) -> JsResult<Value> {
        let callee = frame.callee().clone();
        let proto = {
            let from_callee = if callee.is_object() {
                let key = crate::value::PropKey::Str(self.names.prototype.clone());
                match self.get_property(&callee, &key)? {
                    Value::Object(p) => Some(p),
                    _ => None,
                }
            } else {
                None
            };
            from_callee.or_else(|| self.intrinsics.async_generator_prototype.clone())
        };
        let obj = self.alloc_object(JsObject::with_data(
            ClassId::AsyncGenerator,
            proto,
            ObjectData::AsyncGenerator(AsyncGeneratorData {
                frame: Lock::new(Some(frame)),
                queue: Lock::new(Vec::new()),
                running: SlotBool::new(false),
            }),
        ));
        Ok(Value::Object(obj))
    }

    /// Queue a request and start it if the generator is idle.
    fn enqueue(&mut self, this: &Value, kind: RequestKind, value: Value) -> JsResult<Value> {
        let Value::Object(obj) = this else {
            return self.throw_type("not an async generator");
        };
        if !matches!(obj.borrow().data, ObjectData::AsyncGenerator(_)) {
            return self.throw_type("not an async generator");
        }
        let promise = self.new_promise();
        if let ObjectData::AsyncGenerator(g) = &obj.borrow().data {
            g.queue.borrow_mut().push(AsyncRequest {
                promise: promise.clone(),
                kind,
                value,
            });
        }
        let obj = obj.clone();
        self.drive(&obj, Step::Request)?;
        Ok(Value::Object(promise))
    }

    /// Advance the generator as far as it will go for the head request.
    fn drive(&mut self, obj: &Gc<JsObject>, step: Step) -> JsResult<()> {
        let busy = match &obj.borrow().data {
            ObjectData::AsyncGenerator(g) => g.running.get(),
            _ => return Ok(()),
        };
        // A wake-up from an `await` belongs to the request already in flight.
        let resuming = !matches!(step, Step::Request);
        if busy && !resuming {
            return Ok(());
        }

        let head = match &obj.borrow().data {
            ObjectData::AsyncGenerator(g) => {
                let q = g.queue.borrow();
                q.first()
                    .map(|r| (r.promise.clone(), r.kind, r.value.clone()))
            }
            _ => None,
        };
        let Some((promise, kind, sent)) = head else {
            if let ObjectData::AsyncGenerator(g) = &obj.borrow().data {
                g.running.set(false);
            }
            return Ok(());
        };

        if let ObjectData::AsyncGenerator(g) = &obj.borrow().data {
            g.running.set(true);
        }

        let taken = match &obj.borrow().data {
            ObjectData::AsyncGenerator(g) => g.frame.borrow_mut().take(),
            _ => None,
        };
        let Some(mut frame) = taken else {
            // Exhausted: `throw` still throws, the rest report completion.
            match kind {
                RequestKind::Throw => self.settle_promise(&promise, sent, true),
                RequestKind::Return => {
                    let r = self.iter_result(sent, true)?;
                    self.settle_promise(&promise, r, false);
                }
                RequestKind::Next => {
                    let r = self.iter_result(Value::Undefined, true)?;
                    self.settle_promise(&promise, r, false);
                }
            }
            self.finish_request(obj);
            return self.drive(obj, Step::Request);
        };

        // Deliver whatever the frame is waiting for.
        match step {
            Step::Resume(v) => frame.push_value(v),
            Step::Throw(e) => {
                if !self.unwind_for_throw(&mut frame, e.clone())? {
                    self.settle_promise(&promise, e, true);
                    self.finish_request(obj);
                    return self.drive(obj, Step::Request);
                }
            }
            Step::Request => match kind {
                RequestKind::Next => frame.push_value(sent),
                RequestKind::Return => match self.unwind_for_return(&mut frame, sent.clone())? {
                    // A suspended return goes straight to finally. There is
                    // no normal yield result above the saved handler stack.
                    true => {}
                    false => {
                        let r = self.iter_result(sent, true)?;
                        self.settle_promise(&promise, r, false);
                        self.finish_request(obj);
                        return self.drive(obj, Step::Request);
                    }
                },
                RequestKind::Throw => {
                    if !self.unwind_for_throw(&mut frame, sent.clone())? {
                        self.settle_promise(&promise, sent, true);
                        self.finish_request(obj);
                        return self.drive(obj, Step::Request);
                    }
                }
            },
        }

        match self.run_generator_frame(frame) {
            Ok(Resumed::Awaited(value, frame)) => {
                if let ObjectData::AsyncGenerator(g) = &obj.borrow().data {
                    *g.frame.borrow_mut() = Some(frame);
                }
                // Still the same request: the frame resumes when the awaited
                // value settles.
                self.subscribe(obj, value)
            }
            Ok(Resumed::Yielded(value, frame)) => {
                if let ObjectData::AsyncGenerator(g) = &obj.borrow().data {
                    *g.frame.borrow_mut() = Some(frame);
                }
                let r = self.iter_result(value, false)?;
                self.settle_promise(&promise, r, false);
                self.finish_request(obj);
                self.drive(obj, Step::Request)
            }
            Ok(Resumed::Returned(value)) => {
                let r = self.iter_result(value, true)?;
                self.settle_promise(&promise, r, false);
                self.finish_request(obj);
                self.drive(obj, Step::Request)
            }
            Err(e) => {
                self.settle_promise(&promise, e, true);
                self.finish_request(obj);
                self.drive(obj, Step::Request)
            }
        }
    }

    /// Drop the head request and let the next one in.
    fn finish_request(&mut self, obj: &Gc<JsObject>) {
        if let ObjectData::AsyncGenerator(g) = &obj.borrow().data {
            let mut q = g.queue.borrow_mut();
            if !q.is_empty() {
                q.remove(0);
            }
            g.running.set(false);
        }
    }

    /// Resume the frame once `value` settles.
    fn subscribe(&mut self, obj: &Gc<JsObject>, value: Value) -> JsResult<()> {
        let awaited = self.promise_resolve_value(value)?;
        let on_ok = self.new_native_function(resume_ok, "", 1, 0);
        let on_err = self.new_native_function(resume_err, "", 1, 0);
        for f in [&on_ok, &on_err] {
            self.define_value(f, "__gen", Value::Object(obj.clone()), PropFlags::NONE);
        }
        let ignored = self.new_promise();
        self.promise_then(
            &awaited,
            Value::Object(on_ok),
            Value::Object(on_err),
            Value::Object(ignored),
        );
        Ok(())
    }
}

fn resume_ok(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if let Value::Object(g) = ctx.callee_slot("__gen")? {
        let v = args.first().cloned().unwrap_or(Value::Undefined);
        ctx.drive(&g, Step::Resume(v))?;
    }
    Ok(Value::Undefined)
}

fn resume_err(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if let Value::Object(g) = ctx.callee_slot("__gen")? {
        let e = args.first().cloned().unwrap_or(Value::Undefined);
        ctx.drive(&g, Step::Throw(e))?;
    }
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

pub fn install(ctx: &mut Context) {
    let base = ctx.intrinsics.object_prototype.clone();
    // `%AsyncIteratorPrototype%` only carries `[Symbol.asyncIterator]`.
    let async_iterator = ctx.alloc_object(JsObject::new(ClassId::Object, base));
    let sym = ctx.well_known.get(WellKnownSymbol::AsyncIterator).clone();
    ctx.define_symbol_method(
        &async_iterator,
        sym,
        "[Symbol.asyncIterator]",
        self_iterator,
        0,
        0,
    );

    let proto = ctx.alloc_object(JsObject::new(ClassId::AsyncGenerator, Some(async_iterator)));
    ctx.define_method(&proto, "next", next, 1, 0);
    ctx.define_method(&proto, "return", generator_return, 1, 0);
    ctx.define_method(&proto, "throw", generator_throw, 1, 0);
    crate::builtins::set_to_string_tag(ctx, &proto, "AsyncGenerator");
    ctx.intrinsics.async_generator_prototype = Some(proto);
}

fn self_iterator(_ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    Ok(this.clone())
}

fn next(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    request(ctx, this, RequestKind::Next, v)
}

fn generator_return(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    request(ctx, this, RequestKind::Return, v)
}

fn generator_throw(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    request(ctx, this, RequestKind::Throw, v)
}

/// Every entry point reports failure through its promise rather than by
/// throwing, which is what an async iterator's consumer expects.
fn request(ctx: &mut Context, this: &Value, kind: RequestKind, value: Value) -> JsResult<Value> {
    match ctx.enqueue(this, kind, value) {
        Ok(v) => Ok(v),
        Err(e) => {
            let p = ctx.new_promise();
            ctx.settle_promise(&p, e, true);
            Ok(Value::Object(p))
        }
    }
}
