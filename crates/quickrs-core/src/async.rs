//! `async` functions and `await`.
//!
//! An async function is a frame that suspends at each `await`. Calling one
//! returns a promise immediately and starts the body; each suspension subscribes
//! to the awaited value and resumes the frame from a microtask when it settles.
//! The machinery is the same as for generators -- both rely on the interpreter
//! keeping frames in an explicit stack.

use crate::context::Context;
use crate::gc::{Gc, Trace, Tracer};
use crate::object::{ClassId, JsObject, ObjectData, PropFlags};
use crate::sys::prelude::*;
use crate::sys::Lock;
use crate::value::{JsResult, Value};
use crate::vm::{Frame, Resumed};

/// A suspended async function: its frame and the promise it returned.
pub struct AsyncState {
    pub frame: Lock<Option<Box<Frame>>>,
    pub promise: Gc<JsObject>,
}

impl Trace for AsyncState {
    fn trace(&self, tracer: &mut dyn Tracer) {
        if let Ok(f) = self.frame.try_borrow() {
            if let Some(frame) = f.as_ref() {
                frame.trace(tracer);
            }
        }
        tracer.visit(&self.promise);
    }

    fn clear(&mut self) {
        if let Ok(mut f) = self.frame.try_borrow_mut() {
            *f = None;
        }
    }
}

impl Context {
    /// Begin running an async function's body, returning its promise.
    pub(crate) fn start_async(&mut self, frame: Box<Frame>) -> JsResult<Value> {
        let promise = self.new_promise();
        let state = self.alloc_object(JsObject::with_data(
            ClassId::AsyncFunction,
            None,
            ObjectData::AsyncState(AsyncState {
                frame: Lock::new(Some(frame)),
                promise: promise.clone(),
            }),
        ));
        // The body runs synchronously up to the first `await`, which is what
        // makes an async function with no `await` still observe its arguments
        // before returning.
        self.step_async(&state, Step::Start)?;
        Ok(Value::Object(promise))
    }

    /// Advance a suspended async function.
    fn step_async(&mut self, state: &Gc<JsObject>, step: Step) -> JsResult<()> {
        let taken = match &state.borrow().data {
            ObjectData::AsyncState(s) => s.frame.borrow_mut().take(),
            _ => None,
        };
        let Some(mut frame) = taken else {
            return Ok(());
        };
        let promise = match &state.borrow().data {
            ObjectData::AsyncState(s) => s.promise.clone(),
            _ => return Ok(()),
        };

        // Deliver the settled value to the suspended `await`.
        match step {
            Step::Start => {}
            Step::Resume(v) => frame.push_value(v),
            Step::Throw(e) => {
                // An uncatchable error is not the body's to handle, and must
                // not become a rejection either: it leaves the job entirely.
                if self.is_uncatchable(&e) {
                    return Err(e);
                }
                if !self.unwind_for_throw(&mut frame, e.clone())? {
                    // Nothing in the body catches it, so the promise rejects.
                    self.settle_promise(&promise, e, true);
                    return Ok(());
                }
            }
        }

        match self.run_generator_frame(frame) {
            Ok(Resumed::Awaited(value, frame)) => {
                if let ObjectData::AsyncState(s) = &state.borrow().data {
                    *s.frame.borrow_mut() = Some(frame);
                }
                self.subscribe_await(state, value)
            }
            Ok(Resumed::Returned(value)) => {
                // Returning a promise chains, so the result is resolved rather
                // than fulfilled directly.
                let (resolve, _) = self.promise_resolving_functions(&promise);
                self.call(resolve, Value::Undefined, &[value])?;
                Ok(())
            }
            Ok(Resumed::Yielded(..)) => {
                let e = self.type_error("'yield' in an async function");
                self.settle_promise(&promise, e, true);
                Ok(())
            }
            Err(e) => {
                // As above: an interruption propagates rather than settling.
                if self.is_uncatchable(&e) {
                    return Err(e);
                }
                self.settle_promise(&promise, e, true);
                Ok(())
            }
        }
    }

    /// Attach the continuations that resume the frame once `value` settles.
    fn subscribe_await(&mut self, state: &Gc<JsObject>, value: Value) -> JsResult<()> {
        let awaited = self.promise_resolve_value(value)?;
        let on_ok = self.new_native_function(resume_ok, "", 1, 0);
        let on_err = self.new_native_function(resume_err, "", 1, 0);
        for f in [&on_ok, &on_err] {
            self.define_value(f, "__state", Value::Object(state.clone()), PropFlags::NONE);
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

/// How an async frame is being advanced.
enum Step {
    /// First entry into the body.
    Start,
    /// The awaited value fulfilled.
    Resume(Value),
    /// The awaited value rejected.
    Throw(Value),
}

fn resume_ok(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let state = ctx.callee_slot("__state")?;
    if let Value::Object(state) = state {
        let v = args.first().cloned().unwrap_or(Value::Undefined);
        ctx.step_async(&state, Step::Resume(v))?;
    }
    Ok(Value::Undefined)
}

fn resume_err(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let state = ctx.callee_slot("__state")?;
    if let Value::Object(state) = state {
        let e = args.first().cloned().unwrap_or(Value::Undefined);
        ctx.step_async(&state, Step::Throw(e))?;
    }
    Ok(Value::Undefined)
}
