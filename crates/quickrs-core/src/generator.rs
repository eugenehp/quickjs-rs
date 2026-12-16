//! Generators.
//!
//! A generator object owns a suspended [`Frame`]. `next` puts that frame back on
//! an interpreter stack and runs until it yields or returns, then takes it back.
//! This only works because the interpreter keeps its activation records in an
//! explicit stack: a frame on the host stack could not be set aside and resumed.

use crate::context::Context;
use crate::gc::{Gc, Trace, Tracer};
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags};
use crate::sys::prelude::*;
use crate::sys::Lock;
use crate::value::{JsResult, PropKey, Value};
use crate::vm::{Frame, Resumed};

/// The state of a generator between resumptions.
pub struct GeneratorData {
    /// The suspended frame. `None` once the generator has finished, which is
    /// also how `done` is represented.
    pub frame: Lock<Option<Box<Frame>>>,
    /// Set while the body is running, so that a re-entrant `next` is rejected
    /// rather than corrupting the frame.
    pub running: crate::sys::SlotBool,
}

impl Trace for GeneratorData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        if let Ok(f) = self.frame.try_borrow() {
            if let Some(frame) = f.as_ref() {
                frame.trace(tracer);
            }
        }
    }

    fn clear(&mut self) {
        if let Ok(mut f) = self.frame.try_borrow_mut() {
            *f = None;
        }
    }
}

/// How a generator was resumed, which decides what happens at the `yield`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Resume {
    /// `next(v)`: the `yield` expression evaluates to `v`.
    Next,
    /// `return(v)`: the generator unwinds as if the `yield` were a `return`.
    Return,
    /// `throw(e)`: the `yield` throws `e`.
    Throw,
}

impl Context {
    /// Build the generator object a call to a generator function produces.
    pub(crate) fn make_generator(&mut self, frame: Box<Frame>) -> JsResult<Value> {
        let proto = self.generator_instance_prototype(&frame)?;
        let obj = self.alloc_object(JsObject::with_data(
            ClassId::Generator,
            proto,
            ObjectData::Generator(GeneratorData {
                frame: Lock::new(Some(frame)),
                running: crate::sys::SlotBool::new(false),
            }),
        ));
        Ok(Value::Object(obj))
    }

    /// The prototype a generator instance gets: the function's own `prototype`
    /// when it is an object, otherwise the shared `%GeneratorPrototype%`.
    fn generator_instance_prototype(&mut self, frame: &Frame) -> JsResult<Option<Gc<JsObject>>> {
        let callee = frame.callee().clone();
        if callee.is_object() {
            let p = self.get_property(&callee, &PropKey::Str(self.names.prototype.clone()))?;
            if let Value::Object(p) = p {
                return Ok(Some(p));
            }
        }
        Ok(self.intrinsics.generator_prototype.clone())
    }

    /// Resume a generator, returning its `{ value, done }` result object.
    fn resume_generator(&mut self, this: &Value, sent: Value, how: Resume) -> JsResult<Value> {
        let Value::Object(obj) = this else {
            return self.throw_type("not a generator");
        };
        let is_generator = matches!(obj.borrow().data, ObjectData::Generator(_));
        if !is_generator {
            return self.throw_type("not a generator");
        }

        // Re-entering a running generator would resume a frame that is already
        // on an interpreter stack.
        let already_running = match &obj.borrow().data {
            ObjectData::Generator(g) => g.running.get(),
            _ => false,
        };
        if already_running {
            return self.throw_type("the generator is already running");
        }

        // Take the frame out for the duration, so nothing else can resume it.
        let taken = match &obj.borrow().data {
            ObjectData::Generator(g) => g.frame.borrow_mut().take(),
            _ => None,
        };

        let Some(mut frame) = taken else {
            // An exhausted generator: `next` reports done, `throw` still throws,
            // and `return` reports the value it was given.
            return match how {
                Resume::Throw => Err(sent),
                _ => self.iter_result(sent_or_undefined(how, sent), true),
            };
        };

        // Deliver the resumption value to the suspended `yield`.
        if frame.delegation.is_some() {
            // The inner iterator handles abrupt completions first. The VM
            // routes any resulting throw/return through the outer handlers.
            frame.delegation = Some(how);
            frame.push_value(sent);
        } else {
            match how {
                Resume::Next => frame.push_value(sent),
                Resume::Return => {
                    // Unwind the frame as though the `yield` had been a `return`,
                    // so that any `finally` blocks still run.
                    let value = sent;
                    match self.unwind_for_return(&mut frame, value.clone())? {
                        // A suspended return goes straight to finally. There is
                        // no normal yield result above the saved handler stack.
                        true => {}
                        false => {
                            self.finish_generator(obj);
                            return self.iter_result(value, true);
                        }
                    }
                }
                Resume::Throw => {
                    if !self.unwind_for_throw(&mut frame, sent.clone())? {
                        self.finish_generator(obj);
                        return Err(sent);
                    }
                }
            }
        }
        if let ObjectData::Generator(g) = &obj.borrow().data {
            g.running.set(true);
        }
        let outcome = self.run_generator_frame(frame);
        if let ObjectData::Generator(g) = &obj.borrow().data {
            g.running.set(false);
        }

        match outcome {
            Ok(Resumed::Yielded(value, frame)) => {
                let delegated = frame.delegation.is_some();
                if let ObjectData::Generator(g) = &obj.borrow().data {
                    *g.frame.borrow_mut() = Some(frame);
                }
                if delegated {
                    Ok(value)
                } else {
                    self.iter_result(value, false)
                }
            }
            Ok(Resumed::Returned(value)) => {
                self.finish_generator(obj);
                self.iter_result(value, true)
            }
            Ok(Resumed::Awaited(..)) => {
                // `await` is only legal in an async generator, which drives its
                // frame through the async machinery instead.
                self.finish_generator(obj);
                self.throw_type("'await' in a synchronous generator")
            }
            Err(e) => {
                self.finish_generator(obj);
                Err(e)
            }
        }
    }

    /// Mark a generator as exhausted, releasing its frame.
    fn finish_generator(&mut self, obj: &Gc<JsObject>) {
        if let ObjectData::Generator(g) = &obj.borrow().data {
            *g.frame.borrow_mut() = None;
        }
    }

    /// Build an `{ value, done }` iterator result object.
    pub(crate) fn iter_result(&mut self, value: Value, done: bool) -> JsResult<Value> {
        let o = self.new_object();
        self.define_value(&o, "value", value, PropFlags::C_W_E);
        self.define_value(&o, "done", Value::Bool(done), PropFlags::C_W_E);
        Ok(Value::Object(o))
    }
}

/// The value an exhausted generator reports for a given resumption.
fn sent_or_undefined(how: Resume, sent: Value) -> Value {
    match how {
        Resume::Return => sent,
        _ => Value::Undefined,
    }
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

/// Install `%GeneratorFunction%`, `%GeneratorPrototype%` and their members.
pub fn install(ctx: &mut Context) {
    let iterator_proto = ctx.intrinsics.iterator_prototype.clone();

    // `%GeneratorPrototype%` is what every generator object inherits from.
    let proto = ctx.alloc_object(JsObject::new(ClassId::Generator, iterator_proto));
    ctx.define_method(&proto, "next", next, 1, 0);
    ctx.define_method(&proto, "return", generator_return, 1, 0);
    ctx.define_method(&proto, "throw", generator_throw, 1, 0);
    crate::builtins::set_to_string_tag(ctx, &proto, "Generator");

    // A generator object is its own iterator.
    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    ctx.define_symbol_method(&proto, sym, "[Symbol.iterator]", self_iterator, 0, 0);

    ctx.intrinsics.generator_prototype = Some(proto);
}

fn self_iterator(_ctx: &mut Context, this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    Ok(this.clone())
}

fn next(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    ctx.resume_generator(this, v, Resume::Next)
}

fn generator_return(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    ctx.resume_generator(this, v, Resume::Return)
}

fn generator_throw(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    ctx.resume_generator(this, v, Resume::Throw)
}
