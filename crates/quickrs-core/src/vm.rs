//! The interpreter.
//!
//! A straightforward stack machine over [`Instr`]. Each call gets a [`Frame`]
//! holding its operand stack, locals and boxes; frames live on the Rust stack,
//! so native recursion depth is bounded by [`Context::enter_call`] rather than
//! by the host's stack.
//!
//! Exceptions unwind through `Result`, with a per-frame stack of protected
//! regions ([`Handler`]) catching them at the right instruction. That keeps the
//! error path identical whether a throw originates in compiled code or in a Rust
//! built-in.

use crate::bytecode::{BinKind, Capture, Closure, CmpOp, FunctionBytecode, Instr, Label, VarBox};
use crate::context::Context;
use crate::gc::{Gc, Trace};
use crate::object::{
    ArrayData, ClassId, CtorKind, FunctionData, JsObject, ObjectData, PropFlags, PropValue,
    Property,
};
use crate::ops::{ArithOp, BitOp};
use crate::string::JsString;
use crate::sys::prelude::*;
use crate::sys::Ptr;
use crate::value::{JsResult, PropKey, Value};

/// A protected region entered by `PushCatch` or `PushFinally`.
struct Handler {
    /// Where to resume when an exception arrives.
    target: Label,
    /// Operand stack depth to restore before resuming.
    stack_depth: usize,
    /// True for a `finally`, which re-raises after running.
    is_finally: bool,
}

/// What a `finally` block must do once it completes.
#[derive(Clone)]
enum Pending {
    /// Re-throw the exception that entered the `finally`.
    Throw(Value),
    /// Return this value, which is how `generator.return()` unwinds through a
    /// `finally` without losing the value it was given.
    Return(Value),
    /// Nothing outstanding.
    None,
}

/// One activation record.
///
/// Frames live in an explicit [`CallStack`] rather than on the host stack, so a
/// JavaScript call costs a heap push instead of native recursion. That is what
/// lets recursion go deep, and what lets a generator detach its frame and resume
/// it later.
/// How much room every interpreted frame takes beyond its own slots: the
/// operand stack, the handler list, and the fixed fields.
const FRAME_OVERHEAD_SLOTS: usize = 24;

/// The total number of value slots all live frames may hold, which bounds what
/// a runaway recursion can allocate however wide its frames are.
const MAX_FRAME_SLOTS: usize = 1 << 20;

/// However wide a frame is, this much recursion is always allowed.
const MIN_CALL_DEPTH: usize = 64;

pub struct Frame {
    func: Ptr<FunctionBytecode>,
    /// Index of the next instruction to execute.
    pc: usize,
    stack: Vec<Value>,
    locals: Vec<Value>,
    boxes: Vec<Gc<VarBox>>,
    /// The closure being run. Its upvalues and home object are read through
    /// here rather than copied in, which for a call that uses neither is the
    /// difference between one reference count and a vector's worth.
    closure: Ptr<Closure>,
    this: Value,
    /// The function object being executed, for a named function expression's
    /// self-reference and for resolving `super`.
    callee: Value,
    /// The arguments as passed, for `arguments` and rest parameters.
    args: Vec<Value>,
    new_target: Value,
    handlers: Vec<Handler>,
    pending: Pending,
    /// The object a constructor call created, used when the body returns a
    /// non-object and the fresh `this` must be produced instead.
    construct_this: Option<Value>,
    /// Set when the caller does not want this frame's result, as for `super()`.
    discard_result: bool,
    /// Set when this frame's result becomes the caller's `this`, which is what
    /// `super()` does with what the parent constructor made.
    binds_caller_this: bool,
    /// Objects pushed by `with`, innermost last. A name is looked up here
    /// before the global object.
    with_scopes: Vec<Value>,
    /// Iterators and `for...in` enumerators currently open, addressed by the
    /// handle left on the operand stack.
    iterators: Vec<IterState>,
    /// Holds the `var` bindings a direct `eval` added to this frame.
    eval_vars: Option<Gc<JsObject>>,
    /// For a derived constructor, the cell that records whether `super()` has
    /// run. Arrows created here share it, so one written after `super()` sees
    /// an initialised `this`.
    derived_this: Option<Gc<VarBox>>,
    /// Resources registered by `using` declarations, one list per enclosing
    /// scope, each disposed in reverse on the way out.
    dispose_scopes: Vec<Vec<DisposableResource>>,
    /// Set when a synchronous source feeding a `for await` has run out, since
    /// the awaited value alone cannot say so.
    sync_iter_done: bool,
}

/// One `using` binding: what to call, and on what.
struct DisposableResource {
    resource: Value,
    method: Value,
}

/// The state behind an iterator handle on the operand stack.
enum IterState {
    /// A `for...in` enumeration over a pre-collected key list.
    ForIn { keys: Vec<Value>, index: usize },
    /// A `for...of` iterator object and its `next` method.
    ///
    /// `done` records whether it ran out on its own, which decides whether
    /// leaving the loop early has to call its `return`.
    Iterator {
        iterator: Value,
        next: Value,
        done: bool,
        /// True when the iterator came from `Symbol.asyncIterator`, so its
        /// `next` yields a promise for the whole result rather than a result
        /// whose value may be a promise.
        is_async: bool,
    },
    /// Iteration over an array without going through the iterator protocol,
    /// used when the iterable is a plain dense array with the untouched
    /// built-in iterator.
    ArrayFast { values: Vec<Value>, index: usize },
}

impl IterState {
    fn trace(&self, tracer: &mut dyn crate::gc::Tracer) {
        match self {
            IterState::ForIn { keys, .. } => {
                for k in keys {
                    k.trace(tracer);
                }
            }
            IterState::ArrayFast { values, .. } => {
                for v in values {
                    v.trace(tracer);
                }
            }
            IterState::Iterator { iterator, next, .. } => {
                iterator.trace(tracer);
                next.trace(tracer);
            }
        }
    }
}

impl Frame {
    /// The function object this frame is running.
    pub fn callee(&self) -> &Value {
        &self.callee
    }

    /// The source line and column of the instruction about to run.
    ///
    /// Recovered from the recorded byte offset rather than stored directly,
    /// which keeps the per-instruction cost to one `u32`.
    pub fn position(&self) -> Option<(usize, usize)> {
        let source = self.func.source.as_ref()?;
        // `pc` has already advanced past the instruction that threw.
        let index = self.pc.saturating_sub(1);
        let offset = *self.func.offsets.get(index)? as usize;
        let text = source.to_string_lossy();
        let offset = offset.min(text.len());
        let line_start = text[..offset].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let line = text[..offset].matches('\n').count() + 1;
        let column = text[line_start..offset].chars().count() + 1;
        Some((line, column))
    }

    /// Push a value onto the frame's operand stack, which is how a resumed
    /// generator delivers the value sent to `next`.
    pub fn push_value(&mut self, v: Value) {
        self.stack.push(v);
    }

    /// Report every heap reference the frame holds, for the cycle collector.
    pub fn trace(&self, tracer: &mut dyn crate::gc::Tracer) {
        for v in &self.stack {
            v.trace(tracer);
        }
        for v in &self.locals {
            v.trace(tracer);
        }
        for b in &self.boxes {
            tracer.visit(b);
        }
        self.closure.trace(tracer);
        self.this.trace(tracer);
        self.callee.trace(tracer);
        self.new_target.trace(tracer);
        for a in &self.args {
            a.trace(tracer);
        }
        for it in &self.iterators {
            it.trace(tracer);
        }
    }

    // `inline(always)`: the dispatch function these sit in is large enough
    // that an ordinary hint does not carry, and a stack push left out of line
    // is a call for what should be a store.
    /// A frame with nothing in it, pointing at the blank function a pooled
    /// frame holds until it is used.
    fn blank(func: Ptr<FunctionBytecode>, closure: Ptr<Closure>) -> Frame {
        Frame {
            func,
            pc: 0,
            stack: Vec::new(),
            locals: Vec::new(),
            boxes: Vec::new(),
            closure,
            this: Value::Undefined,
            callee: Value::Undefined,
            args: Vec::new(),
            new_target: Value::Undefined,
            handlers: Vec::new(),
            pending: Pending::None,
            construct_this: None,
            discard_result: false,
            binds_caller_this: false,
            with_scopes: Vec::new(),
            iterators: Vec::new(),
            eval_vars: None,
            derived_this: None,
            dispose_scopes: Vec::new(),
            sync_iter_done: false,
        }
    }

    #[inline(always)]
    fn push(&mut self, v: Value) {
        self.stack.push(v);
    }

    #[inline(always)]
    fn pop(&mut self) -> Value {
        self.stack.pop().unwrap_or(Value::Undefined)
    }

    #[inline]
    fn peek(&self) -> Value {
        self.stack.last().cloned().unwrap_or(Value::Undefined)
    }
}

/// Take what a parent constructor made as the frame's `this`.
///
/// `super()` leaves the derived constructor holding the object the parent
/// built, rather than one made for it in advance: only the parent knows what
/// an `Array` or a `Map` has to be.
fn bind_constructed_this(frame: &mut Frame, made: Value) {
    if !made.is_object() {
        return;
    }
    frame.this = made.clone();
    // The body's `return` gives back this object when it returns anything
    // that is not one of its own.
    frame.construct_this = Some(made.clone());
    if let Some(cell) = &frame.derived_this {
        cell.borrow_mut().value = made;
    }
}

/// Let go of a value without calling the drop glue for the ones that own
/// nothing.
///
/// A number, a boolean, `undefined` and `null` have nothing to release, and
/// they are most of what an interpreter moves about. Dropping one normally
/// still calls out to `Value`'s glue to look at the tag and come back; this
/// looks at the tag where it stands, and only the four variants that hold a
/// reference go on to the glue. Forgetting the others is exactly right:
/// there is nothing in them to forget.
#[inline(always)]
fn release(v: Value) {
    // Written out rather than with a catch-all: a variant added later that
    // does hold something must not silently end up being forgotten.
    match v {
        Value::Str(_) | Value::Sym(_) | Value::BigInt(_) | Value::Object(_) => drop(v),
        Value::Uninitialized
        | Value::Undefined
        | Value::Null
        | Value::Bool(_)
        | Value::Int(_)
        | Value::Float(_) => core::mem::forget(v),
    }
}

/// Cut a value stack back to `len`, letting go of what is above it.
#[inline(always)]
fn release_above(stack: &mut Vec<Value>, len: usize) {
    while stack.len() > len {
        match stack.pop() {
            Some(v) => release(v),
            None => break,
        }
    }
}

/// What the interpreter should do after an instruction.
pub enum Flow {
    /// Continue with the next instruction.
    Next,
    /// The frame is finished; this is its result.
    Return(Value),
    /// Transfer control into another function. The request itself waits in
    /// `Context::pending_call`, which is a slot rather than a box because a
    /// call is far too common a thing to allocate for.
    Call,
    /// Suspend the frame and hand the value to whoever resumed it.
    Yield(Value),
    /// Suspend the frame until the awaited value settles.
    Await(Value),
}

/// A pending transfer of control, produced by a call instruction and carried out
/// by the interpreter loop rather than by native recursion.
pub struct CallRequest {
    callee: Value,
    this: Value,
    args: Vec<Value>,
    new_target: Value,
    /// Construct rather than call: an object result replaces the fresh `this`.
    construct: bool,
    /// Whether the caller wants the result on its operand stack. A `super()`
    /// call does not, because its value is not the expression's value.
    push_result: bool,
    /// Whether the result becomes the caller's `this`. `super()` constructs
    /// the parent and takes what it made: a parent that is a built-in --
    /// `Array`, `Map`, `Error` -- makes something this engine could not have
    /// made for it, and that object is the instance.
    bind_this: bool,
}

/// The explicit stack of activation records.
///
/// Because this is a plain `Vec` rather than the host call stack, a JavaScript
/// call costs a push, recursion is bounded by the heap, and a suspended
/// generator is just a `Frame` that has been moved out of it.
/// The stack holds each frame behind a pointer rather than inline: a frame is
/// three hundred bytes, and a call would otherwise copy all of them into the
/// stack and a return would copy them out again. The boxes are pooled, so a
/// call reuses a frame -- and everything it had allocated -- rather than
/// making one.
type CallStack = Vec<Box<Frame>>;

/// How a resumed frame finished.
pub enum Resumed {
    /// The frame ran to completion.
    Returned(Value),
    /// The frame suspended at a `yield`.
    Yielded(Value, Box<Frame>),
    /// The frame suspended at an `await`.
    Awaited(Value, Box<Frame>),
}

impl Context {
    /// Call a function value.
    pub fn call(&mut self, func: Value, this: Value, args: &[Value]) -> JsResult<Value> {
        self.call_internal(func, this, args, Value::Undefined, false)
    }

    /// `new func(...args)`.
    pub fn construct(&mut self, func: Value, args: &[Value]) -> JsResult<Value> {
        self.call_internal(func.clone(), Value::Undefined, args, func, true)
    }

    /// Construct with a `new.target` that is not the constructor itself, which
    /// is what `Reflect.construct` and an embedder's subclassing need.
    pub fn construct_with_target(
        &mut self,
        func: Value,
        args: &[Value],
        new_target: Value,
    ) -> JsResult<Value> {
        self.call_internal(func, Value::Undefined, args, new_target, true)
    }

    /// The single entry point for every call and construction.
    ///
    /// A native function is invoked directly, which costs host stack; a compiled
    /// function gets a frame and runs on the interpreter's own stack.
    fn call_internal(
        &mut self,
        func: Value,
        this: Value,
        args: &[Value],
        new_target: Value,
        construct: bool,
    ) -> JsResult<Value> {
        let req = CallRequest {
            callee: func,
            this,
            args: args.to_vec(),
            new_target,
            construct,
            push_result: true,
            bind_this: false,
        };
        // Room for a nesting a call is likely to reach, since growing the
        // stack copies every frame already on it.
        let mut frames: CallStack = Vec::with_capacity(INITIAL_CALL_DEPTH);
        match self.begin_call(&mut frames, req)? {
            Some(v) => Ok(v),
            // A frame was pushed; run it, and anything it calls, to completion.
            None => self.run(&mut frames),
        }
    }

    /// Prepare a call. Returns `Some(result)` when it completed without needing a
    /// frame -- a native function, a revoked proxy, and so on -- or `None` after
    /// pushing a frame for the interpreter to run.
    fn begin_call(&mut self, frames: &mut CallStack, req: CallRequest) -> JsResult<Option<Value>> {
        let CallRequest {
            callee,
            this,
            args,
            new_target,
            construct,
            push_result: _,
            // Read by the loop before the call is begun.
            bind_this: _,
        } = req;

        if construct && !self.is_constructor(&callee) {
            let name = self.describe(&callee);
            return self.throw_type(&format!("{name} is not a constructor"));
        }

        let Value::Object(obj) = &callee else {
            let name = self.describe(&callee);
            return self.throw_type(&format!("{name} is not a function"));
        };

        // Read the payload out without holding the borrow across the call, and
        // in one look rather than one per kind.
        enum Callable {
            /// Forwards through an `apply` or `construct` trap.
            Proxy,
            Native(crate::object::NativeFn, i32, CtorKind),
            Host(Ptr<dyn crate::host::HostCallable>, Vec<Value>, CtorKind),
            Script(Ptr<Closure>, CtorKind),
            Bound(Value, Value, Vec<Value>),
        }
        let callable = match &obj.borrow().data {
            ObjectData::Proxy(_) => Callable::Proxy,
            ObjectData::Function(FunctionData::Native { func, magic, ctor }) => {
                Callable::Native(*func, *magic, *ctor)
            }
            ObjectData::Function(FunctionData::Host { call, data, ctor }) => {
                Callable::Host(call.clone(), data.clone(), *ctor)
            }
            ObjectData::Function(FunctionData::Script { closure, ctor }) => {
                Callable::Script(closure.clone(), *ctor)
            }
            ObjectData::Function(FunctionData::Bound { target, this, args }) => {
                Callable::Bound(target.clone(), this.clone(), args.clone())
            }
            _ => {
                let name = self.describe(&callee);
                return self.throw_type(&format!("{name} is not a function"));
            }
        };

        match callable {
            Callable::Proxy => {
                let obj = obj.clone();
                let r = if construct {
                    self.proxy_construct(&obj, &args, new_target)?
                } else {
                    self.proxy_apply(&obj, this, &args)?
                };
                Ok(Some(r))
            }
            Callable::Bound(target, bound_this, bound_args) => {
                let mut all = bound_args;
                all.extend_from_slice(&args);
                // A bound function forwards to its target, keeping `new.target`
                // pointing at the bound function itself when constructing.
                let inner_this = if construct { this } else { bound_this };
                let r = self.call_internal(target, inner_this, &all, new_target, construct)?;
                Ok(Some(r))
            }

            // A host callable goes through the same entry, exit and trace
            // bookkeeping as a built-in: to everything else it is one.
            Callable::Host(call, data, ctor) => {
                if ctor == CtorKind::ClassConstructor && new_target.is_undefined() {
                    return self.throw_type("a class constructor must be called with 'new'");
                }
                self.enter_call()?;
                let this = if construct { Value::Undefined } else { this };
                self.push_trace_frame(crate::context::TraceFrame {
                    func: None,
                    pc: 0,
                    callee: callee.clone(),
                    is_ctor: construct,
                    // Worked out only if a trace is ever built. A built-in's
                    // name is a property of its function object, and reading
                    // it on every call -- for a trace almost no call ever
                    // produces -- is much of what entering one costs.
                    name: None,
                });
                let saved = self.swap_new_target(new_target.clone());
                let saved_callee = self.swap_callee(callee.clone());
                let r = call.call(self, &this, &args, &data, &new_target);
                self.swap_callee(saved_callee);
                self.swap_new_target(saved);
                self.pop_trace_frame();
                self.leave_call();
                self.recycle_args(args);
                Ok(Some(r?))
            }

            Callable::Native(f, magic, ctor) => {
                if ctor == CtorKind::ClassConstructor && new_target.is_undefined() {
                    return self.throw_type("a class constructor must be called with 'new'");
                }
                self.enter_call()?;
                let this = if construct {
                    // A native constructor builds its own result, so it gets no
                    // pre-made `this`.
                    Value::Undefined
                } else {
                    this
                };
                // A built-in is on the stack too: a trace taken inside one has
                // to show where it was entered from.
                self.push_trace_frame(crate::context::TraceFrame {
                    func: None,
                    pc: 0,
                    callee: callee.clone(),
                    is_ctor: construct,
                    // Worked out only if a trace is ever built. A built-in's
                    // name is a property of its function object, and reading
                    // it on every call -- for a trace almost no call ever
                    // produces -- is much of what entering one costs.
                    name: None,
                });
                let saved = self.swap_new_target(new_target);
                let saved_callee = self.swap_callee(callee.clone());
                let r = f(self, &this, &args, magic);
                self.swap_callee(saved_callee);
                self.swap_new_target(saved);
                self.pop_trace_frame();
                self.leave_call();
                // A built-in leaves no frame behind, so its arguments go back
                // to the pool here rather than when a frame is recycled.
                self.recycle_args(args);
                Ok(Some(r?))
            }

            Callable::Script(closure, ctor) => {
                if ctor == CtorKind::ClassConstructor && new_target.is_undefined() {
                    return self.throw_type("a class constructor must be called with 'new'");
                }
                // Constructing builds `this` from `new.target`'s `prototype`,
                // which for `class B extends A {}` is `B` even while `A`'s
                // constructor is the one running.
                let (this, construct_this) = if construct {
                    let from = match &new_target {
                        Value::Object(_) => new_target.clone(),
                        _ => callee.clone(),
                    };
                    let proto =
                        self.get_property(&from, &PropKey::Str(self.names.prototype.clone()))?;
                    let proto = match proto {
                        Value::Object(p) => Some(p),
                        _ => self.intrinsics.object_prototype.clone(),
                    };
                    let obj = self.alloc_object(JsObject::new(ClassId::Object, proto));
                    let v = Value::Object(obj);
                    (v.clone(), Some(v))
                } else {
                    (this, None)
                };

                // With frames on the heap rather than the host stack, the depth
                // limit is a frame count: the host stack no longer grows with
                // JavaScript recursion, so measuring it would never trip.
                //
                // The count is scaled by how much room a frame of this function
                // needs, so that recursion through a function with a thousand
                // parameters runs out of depth at the same amount of memory a
                // small one would, rather than a thousand times as much.
                //
                // The limit is never below `MIN_CALL_DEPTH`, so a call shallower
                // than that cannot be over it -- which spares almost every call
                // the division that works the limit out.
                if frames.len() >= MIN_CALL_DEPTH {
                    let slots = closure.func.num_locals as usize
                        + closure.func.num_boxes as usize
                        + args.len();
                    let limit = self
                        .max_depth()
                        .min(MAX_FRAME_SLOTS / (slots + FRAME_OVERHEAD_SLOTS))
                        .max(MIN_CALL_DEPTH);
                    if frames.len() >= limit {
                        // No room is left to run a `prepareStackTrace` hook, so
                        // the error is built with the plain renderer.
                        let e = self.without_stack_hook(|ctx| {
                            ctx.range_error("maximum call stack size exceeded")
                        });
                        return Err(e);
                    }
                }

                let frame = self.make_frame(&closure, this, args, new_target, callee)?;
                let mut frame = frame;
                frame.construct_this = construct_this;

                // Neither a generator nor an async function runs its body here.
                // A generator captures the frame for later; an async function
                // starts running immediately but returns a promise.
                if frame.func.kind.is_generator() {
                    let g = if frame.func.kind.is_async() {
                        self.make_async_generator(frame)?
                    } else {
                        self.make_generator(frame)?
                    };
                    return Ok(Some(g));
                }
                if frame.func.kind.is_async() {
                    let p = self.start_async(frame)?;
                    return Ok(Some(p));
                }

                self.push_trace_frame(crate::context::TraceFrame {
                    // Taken from the bytecode when a trace is built.
                    name: None,
                    func: Some(frame.func.clone()),
                    pc: 0,
                    callee: frame.callee.clone(),
                    is_ctor: !frame.new_target.is_undefined(),
                });
                frames.push(frame);
                Ok(None)
            }
        }
    }

    /// Build an activation record for a compiled function.
    fn make_frame(
        &mut self,
        closure: &Ptr<Closure>,
        this: Value,
        args: Vec<Value>,
        new_target: Value,
        callee: Value,
    ) -> JsResult<Box<Frame>> {
        let func = closure.func.clone();

        // An arrow uses the `new.target` captured where it was created.
        let new_target = match &closure.captured_new_target {
            Some(t) => t.clone(),
            None => new_target,
        };

        // An arrow uses the `this` captured where it was created.
        let this = match &closure.captured_this {
            Some(t) => t.clone(),
            None => {
                // A sloppy-mode function called with no receiver gets the global
                // object; a strict one keeps `undefined`.
                if !func.is_strict && this.is_nullish() {
                    Value::Object(self.global())
                } else {
                    this
                }
            }
        };

        // A derived constructor's `this` is unavailable until `super()` runs;
        // an arrow inside one shares the same cell.
        let derived_this = match &closure.captured_derived_this {
            Some(cell) => Some(cell.clone()),
            None if func.is_derived_constructor => Some(self.alloc_box(Value::Uninitialized)),
            None => None,
        };

        // A recycled frame comes back empty, with what it had allocated still
        // in it; only the fields a call decides are written here.
        let mut frame = self.take_frame();
        frame
            .locals
            .resize(func.num_locals as usize, Value::Uninitialized);
        frame.boxes.reserve(func.num_boxes as usize);
        for _ in 0..func.num_boxes {
            let b = self.alloc_box(Value::Uninitialized);
            frame.boxes.push(b);
        }
        frame.pc = 0;
        frame.this = this;
        frame.callee = callee;
        frame.args = args;
        frame.new_target = new_target;
        frame
            .with_scopes
            .extend(closure.with_scopes.iter().cloned());
        frame.derived_this = derived_this;
        frame.closure = closure.clone();
        frame.func = func;
        Ok(frame)
    }

    /// A frame to run a call in, from the pool if there is one.
    fn take_frame(&mut self) -> Box<Frame> {
        match self.spare_frames.pop() {
            Some(f) => f,
            None => Box::new(Frame::blank(
                self.blank_func.clone(),
                self.blank_closure.clone(),
            )),
        }
    }

    /// The interpreter loop.
    ///
    /// Runs until `frames` is empty, which is when the bottom frame returned.
    fn run(&mut self, frames: &mut CallStack) -> JsResult<Value> {
        match self.run_until(frames, 0)? {
            Resumed::Returned(v) => Ok(v),
            // Only a generator's or async function's own loop can observe a
            // suspension, and neither calls this entry point.
            Resumed::Yielded(..) => self.throw_type("'yield' outside a generator"),
            Resumed::Awaited(..) => self.throw_type("'await' outside an async function"),
        }
    }

    /// The interpreter loop, stopping when the stack shrinks back to `floor`.
    ///
    /// A generator resumes its frame through this with `floor` at zero, so that
    /// a `yield` in the bottom frame suspends rather than returning.
    fn run_until(&mut self, frames: &mut CallStack, floor: usize) -> JsResult<Resumed> {
        // Whatever the loop leaves behind -- an error, a suspension -- its
        // frames are gone once it returns, so the trace shrinks back with it.
        let trace_floor = self.frame_trace_depth();
        let result = self.run_loop(frames, floor);
        self.truncate_trace(trace_floor);
        result
    }

    fn run_loop(&mut self, frames: &mut CallStack, floor: usize) -> JsResult<Resumed> {
        loop {
            if frames.len() <= floor {
                return Ok(Resumed::Returned(Value::Undefined));
            }
            let top = frames.len() - 1;

            // The top frame stays where it is until an instruction says
            // otherwise, so the inner loop below holds it, and the code it is
            // running, rather than finding both again for every instruction.
            // Only the flows that disturb the frame stack leave that loop.
            let func = frames[top].func.clone();
            let flow = {
                let code: &[Instr] = &func.code;
                let frame = &mut frames[top];
                loop {
                    // Running off the end is an implicit `return undefined`.
                    // Fetching through `get` asks once whether the program
                    // counter is in range, where indexing would ask again.
                    let Some(&instr) = code.get(frame.pc) else {
                        break Ok(Flow::Return(Value::Undefined));
                    };
                    frame.pc += 1;

                    if !self.tick() {
                        // An interruption and an exhausted budget both stop
                        // the loop, but they are different errors and only the
                        // first is beyond catching.
                        break Err(if self.take_interrupt() {
                            let e =
                                self.make_error(crate::context::ErrorKind::Internal, "interrupted");
                            self.set_uncatchable(&e, true);
                            e
                        } else {
                            self.range_error("the instruction budget was exhausted")
                        });
                    }

                    if self.step_common(frame, instr) {
                        continue;
                    }

                    // Where the innermost frame has reached, so an error
                    // created by anything this instruction calls reports the
                    // right position. Only the instructions that reach this
                    // far can throw or call, and only those consult it.
                    self.set_trace_pc(frame.pc);

                    match self.step(frame, instr) {
                        Ok(Flow::Next) => {}
                        other => break other,
                    }
                }
            };

            match flow {
                Ok(Flow::Next) => {}

                Ok(Flow::Return(v)) => {
                    self.pop_trace_frame();
                    let done = frames.pop().expect("a frame is running");
                    let binds_this = done.binds_caller_this;
                    let v = self.finish_frame(done, v);
                    if frames.len() <= floor {
                        return Ok(Resumed::Returned(v));
                    }
                    let caller = frames.len() - 1;
                    if binds_this {
                        bind_constructed_this(&mut frames[caller], v);
                    } else {
                        frames[caller].push(v);
                    }
                }

                Ok(flow @ (Flow::Yield(_) | Flow::Await(_))) => {
                    // Only the bottom frame of a generator's or async
                    // function's own loop may suspend; anything else is a
                    // compiler bug.
                    if frames.len() != floor + 1 {
                        return self.throw_type("suspended in a nested frame");
                    }
                    let frame = frames.pop().expect("checked above");
                    self.pop_trace_frame();
                    return Ok(match flow {
                        Flow::Await(v) => Resumed::Awaited(v, frame),
                        Flow::Yield(v) => Resumed::Yielded(v, frame),
                        _ => unreachable!("matched above"),
                    });
                }

                Ok(Flow::Call) => {
                    let req = self
                        .pending_call
                        .take()
                        .expect("a call instruction left one");
                    let push_result = req.push_result;
                    let bind_this = req.bind_this;
                    match self.begin_call(frames, req) {
                        Ok(Some(v)) => {
                            if bind_this {
                                bind_constructed_this(&mut frames[top], v);
                            } else if push_result {
                                frames[top].push(v);
                            }
                        }
                        // A frame was pushed; it will deliver its own result.
                        Ok(None) => {
                            let started = frames.last_mut().expect("just pushed");
                            started.binds_caller_this = bind_this;
                            if !push_result {
                                started.discard_result = true;
                            }
                        }
                        Err(e) => {
                            if !self.unwind(frames, floor, e.clone())? {
                                return Err(e);
                            }
                        }
                    }
                }

                Err(e) => {
                    // The stack is attached where the throw happened, while the
                    // frames are still standing.
                    self.attach_stack(&e);
                    if !self.unwind(frames, floor, e.clone())? {
                        return Err(e);
                    }
                }
            }
        }
    }

    /// Give an `Error` object a `stack`, if it does not have one yet.
    ///
    /// Attached at the throw site rather than at construction, so that an error
    /// created in one place and thrown in another reports where it was thrown --
    /// which is what a reader of the trace is looking for.
    fn attach_stack(&mut self, err: &Value) {
        let Value::Object(o) = err else { return };
        // Only an `Error` carries a stack, and only the first throw sets it.
        if o.borrow().class != ClassId::Error && o.borrow().class != ClassId::DomException {
            return;
        }
        let key = PropKey::from_string(&self.intern("stack"));
        if o.borrow().has_own(&key) {
            return;
        }
        // The trace is the one the interpreter has been keeping, which spans
        // nested loops; `frames` is only the innermost of them.
        let value = self.build_stack_value(self.frame_trace_depth(), None);
        self.define_own(o, key, Property::data(value, PropFlags::C_W));
    }

    /// Look for a handler for `exception`, unwinding frames until one is found.
    ///
    /// Returns false when the stack drains to `floor` without finding one, in
    /// which case the caller propagates the exception outwards.
    fn unwind(&mut self, frames: &mut CallStack, floor: usize, exception: Value) -> JsResult<bool> {
        // An interruption unwinds past every handler: a `catch` around an
        // endless loop must not be able to keep it running.
        let catchable = !self.is_uncatchable(&exception);
        while frames.len() > floor {
            let top = frames.len() - 1;
            let frame = &mut frames[top];
            if let Some(h) = frame.handlers.pop().filter(|_| catchable) {
                frame.stack.truncate(h.stack_depth);
                frame.pc = h.target as usize;
                if h.is_finally {
                    // Run the `finally` block, then re-raise.
                    frame.pending = Pending::Throw(exception);
                } else {
                    frame.push(exception);
                }
                return Ok(true);
            }
            // Nothing here catches it; discard the frame and keep going.
            frames.pop();
            self.pop_trace_frame();
        }
        Ok(false)
    }

    /// The dispose method a `using` declaration must call, rejecting a value
    /// that has none.
    fn dispose_method(&mut self, resource: &Value, is_async: bool) -> JsResult<Value> {
        if !resource.is_object() {
            return self.throw_type("a 'using' declaration requires an object");
        }
        let sym = if is_async {
            crate::names::WellKnownSymbol::AsyncDispose
        } else {
            crate::names::WellKnownSymbol::Dispose
        };
        let key = PropKey::Sym(self.well_known.get(sym).clone());
        let f = self.get_property(resource, &key)?;
        if self.is_callable(&f) {
            return Ok(f);
        }
        // `await using` falls back to the synchronous method, which is then
        // awaited like any other result.
        if is_async {
            let key = PropKey::Sym(
                self.well_known
                    .get(crate::names::WellKnownSymbol::Dispose)
                    .clone(),
            );
            let f = self.get_property(resource, &key)?;
            if self.is_callable(&f) {
                return Ok(f);
            }
        }
        self.throw_type("the resource has no dispose method")
    }

    /// Run a generator's frame until it yields or returns.
    ///
    /// The frame becomes the bottom of its own interpreter stack, so a `yield`
    /// there suspends instead of propagating out as an error.
    pub(crate) fn run_generator_frame(&mut self, frame: Box<Frame>) -> JsResult<Resumed> {
        let trace_floor = self.frame_trace_depth();
        self.push_trace_frame(crate::context::TraceFrame {
            name: None,
            func: Some(frame.func.clone()),
            pc: frame.pc,
            callee: frame.callee.clone(),
            is_ctor: false,
        });
        let mut frames: CallStack = Vec::with_capacity(INITIAL_CALL_DEPTH);
        frames.push(frame);
        let result = self.run_until(&mut frames, 0);
        self.truncate_trace(trace_floor);
        result
    }

    /// Redirect a single suspended frame to its innermost handler for a thrown
    /// value. Returns false when nothing in the frame catches it.
    pub(crate) fn unwind_for_throw(
        &mut self,
        frame: &mut Frame,
        exception: Value,
    ) -> JsResult<bool> {
        if let Some(h) = frame.handlers.pop() {
            frame.stack.truncate(h.stack_depth);
            frame.pc = h.target as usize;
            if h.is_finally {
                frame.pending = Pending::Throw(exception);
            } else {
                frame.push(exception);
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Redirect a suspended frame to a pending `finally` so that
    /// `generator.return()` still runs cleanup. Returns false when there is
    /// none, in which case the generator simply finishes.
    pub(crate) fn unwind_for_return(&mut self, frame: &mut Frame, value: Value) -> JsResult<bool> {
        while let Some(h) = frame.handlers.pop() {
            // A `catch` does not intercept a return; only a `finally` does.
            if !h.is_finally {
                continue;
            }
            frame.stack.truncate(h.stack_depth);
            frame.pc = h.target as usize;
            frame.pending = Pending::Return(value);
            return Ok(true);
        }
        Ok(false)
    }

    /// A short description of a value, for error messages.
    fn describe(&self, v: &Value) -> String {
        match v {
            Value::Undefined | Value::Uninitialized => "undefined".to_string(),
            Value::Null => "null".to_string(),
            Value::Str(s) => format!("\"{}\"", s.to_string_lossy()),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => crate::num::dtoa::number_to_string(*f),
            Value::Bool(b) => b.to_string(),
            Value::Sym(_) => "a Symbol".to_string(),
            Value::BigInt(_) => "a BigInt".to_string(),
            // A function is named after itself, which is what makes
            // "G is not a constructor" readable at the call site.
            Value::Object(o) => {
                let key = PropKey::Str(self.names.name.clone());
                let name = o.borrow().get_own(&key).and_then(|p| p.as_data().cloned());
                match name {
                    Some(Value::Str(s)) if !s.is_empty() => s.to_string_lossy(),
                    _ => "value".to_string(),
                }
            }
        }
    }

    /// Wrap a compiled function in a callable object.
    pub fn make_closure(
        &mut self,
        func: Ptr<FunctionBytecode>,
        upvalues: Vec<Gc<VarBox>>,
        this: Option<Value>,
    ) -> Gc<JsObject> {
        self.make_closure_with(func, upvalues, this, None)
    }

    /// Wrap a compiled function, also fixing the `new.target` an arrow reports.
    pub fn make_closure_with(
        &mut self,
        func: Ptr<FunctionBytecode>,
        upvalues: Vec<Gc<VarBox>>,
        this: Option<Value>,
        new_target: Option<Value>,
    ) -> Gc<JsObject> {
        let is_arrow = func.is_arrow;
        let is_method = func.is_method;
        let is_generator = func.kind.is_generator();
        let is_async = func.kind.is_async();
        let length = func.length;
        let name = func.name.clone();
        let closure = Ptr::new(Closure {
            func,
            upvalues,
            home_object: None,
            captured_this: this,
            captured_new_target: new_target,
            captured_derived_this: None,
            with_scopes: Vec::new(),
        });
        // Each kind of function has its own prototype object, which is what
        // makes `(async function(){}).constructor` the `AsyncFunction`
        // constructor rather than `Function`.
        let proto = match (is_generator, is_async) {
            (true, true) => self
                .intrinsics
                .async_generator_function_prototype
                .clone()
                .or_else(|| self.intrinsics.function_prototype.clone()),
            (true, false) => self
                .intrinsics
                .generator_function_prototype
                .clone()
                .or_else(|| self.intrinsics.function_prototype.clone()),
            (false, true) => self
                .intrinsics
                .async_function_prototype
                .clone()
                .or_else(|| self.intrinsics.function_prototype.clone()),
            (false, false) => self.intrinsics.function_prototype.clone(),
        };
        // Arrows, methods, generators and async functions are not constructors.
        let ctor = if is_arrow || is_method || is_generator || is_async {
            CtorKind::None
        } else {
            CtorKind::Constructor
        };
        let class = match (is_generator, is_async) {
            (true, true) => ClassId::AsyncGeneratorFunction,
            (true, false) => ClassId::GeneratorFunction,
            (false, true) => ClassId::AsyncFunction,
            (false, false) => ClassId::BytecodeFunction,
        };
        let obj = self.alloc_object(JsObject::with_data(
            class,
            proto,
            ObjectData::Function(FunctionData::Script { closure, ctor }),
        ));

        self.define_own(
            &obj,
            PropKey::Str(self.names.length.clone()),
            Property::data(Value::Int(length as i32), PropFlags::CONFIGURABLE),
        );
        let name_value = match &name {
            Some(n) => Value::Str(n.clone()),
            None => Value::Str(JsString::empty()),
        };
        self.define_own(
            &obj,
            PropKey::Str(self.names.name.clone()),
            Property::data(name_value, PropFlags::CONFIGURABLE),
        );

        // A generator function, and a constructible one, each have a
        // `prototype`: the object their instances inherit from. The property
        // is defined here but the object behind it is not made until somebody
        // reads it, because most functions are called and never constructed
        // from, and the object is two allocations that would then go unused.
        //
        // `Value::Uninitialized` stands in. Nothing else can put it in a
        // property -- it is the marker for a binding in its temporal dead
        // zone -- so finding one is unambiguous.
        if is_generator || ctor == CtorKind::Constructor {
            self.define_own(
                &obj,
                PropKey::Str(self.names.prototype.clone()),
                Property::data(Value::Uninitialized, PropFlags::WRITABLE),
            );
        }
        obj
    }

    /// Build the `prototype` object a function promised.
    ///
    /// Called the first time one is read. What it inherits from, and whether
    /// it points back at the function, depend on what kind of function asked.
    pub(crate) fn materialise_prototype(&mut self, f: &Gc<JsObject>) -> Value {
        let class = f.borrow().class;
        let (base, back_reference) = match class {
            ClassId::GeneratorFunction => (self.intrinsics.generator_prototype.clone(), false),
            ClassId::AsyncGeneratorFunction => {
                (self.intrinsics.async_generator_prototype.clone(), false)
            }
            _ => (self.intrinsics.object_prototype.clone(), true),
        };
        let prototype = self.alloc_object(JsObject::new(ClassId::Object, base));
        if back_reference {
            self.define_own(
                &prototype,
                PropKey::Str(self.names.constructor.clone()),
                Property::data(Value::Object(f.clone()), PropFlags::C_W),
            );
        }
        let value = Value::Object(prototype);
        // Written straight into the slot the sentinel is in, so that whatever
        // the property's attributes have become since are kept.
        let key = PropKey::Str(self.names.prototype.clone());
        if let Some(p) = f.borrow_mut().props_mut().get_mut(&key) {
            p.value = PropValue::Value(value.clone());
        }
        value
    }

    /// Execute one instruction and report what the interpreter should do next.
    /// The instructions that make up most of a run, carried out without
    /// leaving the interpreter loop.
    ///
    /// Returns whether the instruction is finished. Everything here either
    /// completes or reports that it did nothing at all, so [`Self::step`] can
    /// run it in full afterwards -- which means every test below has to be
    /// made before anything is changed.
    ///
    /// The point is not that these are faster than the same arms in `step`,
    /// which they are not; it is that a call and a returned `Flow` are most of
    /// what an instruction like `GetLocal` costs.
    #[inline(always)]
    fn step_common(&mut self, frame: &mut Frame, instr: Instr) -> bool {
        // Every slot is reached through `get`, never by indexing. A slot out
        // of range cannot happen -- the compiler allots them -- but saying so
        // with a bounds check puts a panicking path into the middle of the
        // interpreter loop, which costs far more in code than the check does
        // in time. Here it is one more reason to hand the instruction on.
        match instr {
            Instr::GetLocal(i) => {
                let Some(v) = frame.locals.get(i as usize) else {
                    return false;
                };
                let v = v.clone();
                frame.push(v);
            }
            Instr::SetLocal(i) => {
                let v = frame.pop();
                match frame.locals.get_mut(i as usize) {
                    Some(slot) => release(core::mem::replace(slot, v)),
                    None => {
                        frame.push(v);
                        return false;
                    }
                }
            }
            Instr::Int(n) => frame.push(Value::Int(n)),
            Instr::Undefined => frame.push(Value::Undefined),
            Instr::Null => frame.push(Value::Null),
            Instr::True => frame.push(Value::Bool(true)),
            Instr::False => frame.push(Value::Bool(false)),
            Instr::Const(i) => {
                let Some(v) = frame.func.constants.get(i as usize) else {
                    return false;
                };
                let v = v.clone();
                frame.push(v);
            }
            Instr::LoadArg(i) => {
                let v = frame
                    .args
                    .get(i as usize)
                    .cloned()
                    .unwrap_or(Value::Undefined);
                frame.push(v);
            }
            Instr::GetBox(i) => {
                let Some(b) = frame.boxes.get(i as usize) else {
                    return false;
                };
                let v = b.borrow().value.clone();
                frame.push(v);
            }
            Instr::SetBox(i) => {
                let v = frame.pop();
                match frame.boxes.get(i as usize) {
                    Some(b) => b.borrow_mut().value = v,
                    None => {
                        frame.push(v);
                        return false;
                    }
                }
            }
            Instr::Jump(t) => frame.pc = t as usize,
            // `ToBoolean` is total, so a branch on one cannot fail.
            Instr::JumpIfFalse(t) => {
                let v = frame.pop();
                let taken = !v.to_boolean();
                release(v);
                if taken {
                    frame.pc = t as usize;
                }
            }
            Instr::JumpIfTrue(t) => {
                let v = frame.pop();
                let taken = v.to_boolean();
                release(v);
                if taken {
                    frame.pc = t as usize;
                }
            }
            Instr::Pop => {
                release(frame.pop());
            }
            Instr::Dup => {
                let v = frame.peek();
                frame.push(v);
            }
            Instr::Swap => {
                let n = frame.stack.len();
                if n < 2 {
                    return false;
                }
                frame.stack.swap(n - 1, n - 2);
            }
            // The step of a loop counter that has not run out of integers.
            Instr::StepLocal { local, up } => {
                let Some(slot) = frame.locals.get_mut(local as usize) else {
                    return false;
                };
                let Value::Int(n) = slot else { return false };
                let Some(next) = (if up {
                    n.checked_add(1)
                } else {
                    n.checked_sub(1)
                }) else {
                    return false;
                };
                *slot = Value::Int(next);
            }
            // A loop condition on two integers.
            Instr::BranchCmpLocals {
                op,
                on_true,
                a,
                b,
                target,
            } => {
                let (Some(Value::Int(x)), Some(Value::Int(y))) =
                    (frame.locals.get(a as usize), frame.locals.get(b as usize))
                else {
                    return false;
                };
                let holds = match op {
                    CmpOp::Lt => x < y,
                    CmpOp::Le => x <= y,
                    CmpOp::Gt => x > y,
                    CmpOp::Ge => x >= y,
                    CmpOp::Eq | CmpOp::StrictEq => x == y,
                    CmpOp::Ne | CmpOp::StrictNe => x != y,
                };
                if holds == on_true {
                    frame.pc = target as usize;
                }
            }
            // Arithmetic on integers that stays in the integers.
            Instr::LocalBinOpLocal { op, left, right } => {
                let (Some(Value::Int(x)), Some(Value::Int(y))) = (
                    frame.locals.get(left as usize),
                    frame.locals.get(right as usize),
                ) else {
                    return false;
                };
                let Some(v) = crate::bytecode::int_binop(op, *x, *y) else {
                    return false;
                };
                frame.push(Value::Int(v));
            }
            Instr::LocalBinOpInt { op, left, imm } => {
                let Some(Value::Int(x)) = frame.locals.get(left as usize) else {
                    return false;
                };
                let Some(v) = crate::bytecode::int_binop(op, *x, imm) else {
                    return false;
                };
                frame.push(Value::Int(v));
            }
            // A binary operator on integers with the left operand on the
            // stack, which is what the fused forms above fall back to.
            Instr::BinOpLocal { op, local } => {
                let n = frame.stack.len();
                let (Some(Value::Int(x)), Some(Value::Int(y))) =
                    (frame.stack.last(), frame.locals.get(local as usize))
                else {
                    return false;
                };
                let Some(v) = crate::bytecode::int_binop(op, *x, *y) else {
                    return false;
                };
                release(core::mem::replace(&mut frame.stack[n - 1], Value::Int(v)));
            }
            Instr::BinOpInt { op, imm } => {
                let n = frame.stack.len();
                let Some(Value::Int(x)) = frame.stack.last() else {
                    return false;
                };
                let Some(v) = crate::bytecode::int_binop(op, *x, imm) else {
                    return false;
                };
                release(core::mem::replace(&mut frame.stack[n - 1], Value::Int(v)));
            }
            Instr::Add | Instr::Sub | Instr::Mul => {
                let n = frame.stack.len();
                if n < 2 {
                    return false;
                }
                let (Value::Int(x), Value::Int(y)) = (&frame.stack[n - 2], &frame.stack[n - 1])
                else {
                    return false;
                };
                let op = match instr {
                    Instr::Add => BinKind::Add,
                    Instr::Sub => BinKind::Sub,
                    _ => BinKind::Mul,
                };
                let Some(v) = crate::bytecode::int_binop(op, *x, *y) else {
                    return false;
                };
                release_above(&mut frame.stack, n - 1);
                release(core::mem::replace(&mut frame.stack[n - 2], Value::Int(v)));
            }
            // A named property that the object has of its own.
            Instr::GetLocalProp { local, key, keep } => {
                let Some(slot) = frame.locals.get(local as usize) else {
                    return false;
                };
                let found = match (slot, frame.func.key_at(key)) {
                    (Value::Object(o), Some(k)) => {
                        o.borrow().own_value(k, &self.names.length).cloned()
                    }
                    _ => None,
                };
                let Some(v) = found else { return false };
                if keep {
                    let obj = match frame.locals.get(local as usize) {
                        Some(obj) => obj.clone(),
                        None => return false,
                    };
                    frame.push(obj);
                }
                frame.push(v);
            }
            // Writing over a property that is already there. The value is
            // lifted out and put back if the object will not take it, so a
            // refusal leaves the stack as it was found.
            Instr::SetProp(i) => {
                let n = frame.stack.len();
                if n < 2 || !matches!(frame.stack[n - 2], Value::Object(_)) {
                    return false;
                }
                let Some(key) = frame.func.key_at(i) else {
                    return false;
                };
                let value = core::mem::replace(&mut frame.stack[n - 1], Value::Undefined);
                let stored = {
                    let Value::Object(o) = &frame.stack[n - 2] else {
                        unreachable!("checked above")
                    };
                    o.borrow_mut().set_own_value(key, value, &self.names.length)
                };
                match stored {
                    None => release_above(&mut frame.stack, n - 2),
                    Some(back) => {
                        frame.stack[n - 1] = back;
                        return false;
                    }
                }
            }
            Instr::SetPropDyn => {
                let n = frame.stack.len();
                if n < 3 {
                    return false;
                }
                // A typed array writes into its buffer rather than into a
                // property map, and is settled here.
                let typed = match (&frame.stack[n - 3], &frame.stack[n - 2]) {
                    (Value::Object(o), Value::Int(i)) if *i >= 0 => {
                        let class = o.borrow().class;
                        if class.is_typed_array() {
                            // Converting a number for an ordinary typed array
                            // runs nothing and so cannot fail. A BigInt array,
                            // or a value that is not already a number, has to
                            // go the long way round.
                            if !matches!(frame.stack[n - 1], Value::Int(_) | Value::Float(_))
                                || matches!(class, ClassId::BigInt64Array | ClassId::BigUint64Array)
                            {
                                return false;
                            }
                            Some(*i as usize)
                        } else {
                            None
                        }
                    }
                    _ => return false,
                };
                if let Some(index) = typed {
                    let stored = {
                        let (Value::Object(o), value) = (&frame.stack[n - 3], &frame.stack[n - 1])
                        else {
                            unreachable!("checked above")
                        };
                        self.typed_array_set(o, index, value)
                    };
                    // Unreachable by the test above; re-running the write
                    // would store the same number again, so deferring is safe
                    // whatever happens.
                    if stored.is_err() {
                        return false;
                    }
                    release_above(&mut frame.stack, n - 3);
                    return true;
                }
                let key = match (&frame.stack[n - 3], &frame.stack[n - 2]) {
                    (Value::Object(_), Value::Int(i)) if *i >= 0 => PropKey::Index(*i as u32),
                    _ => return false,
                };
                let value = core::mem::replace(&mut frame.stack[n - 1], Value::Undefined);
                let stored = {
                    let Value::Object(o) = &frame.stack[n - 3] else {
                        unreachable!("checked above")
                    };
                    o.borrow_mut()
                        .set_own_value(&key, value, &self.names.length)
                };
                match stored {
                    None => release_above(&mut frame.stack, n - 3),
                    Some(back) => {
                        frame.stack[n - 1] = back;
                        return false;
                    }
                }
            }
            // An element of a dense array or a typed array, addressed by an
            // integer.
            Instr::GetPropDyn => {
                let n = frame.stack.len();
                if n < 2 {
                    return false;
                }
                let found = match (&frame.stack[n - 2], &frame.stack[n - 1]) {
                    (Value::Object(o), Value::Int(i)) if *i >= 0 => {
                        if o.borrow().class.is_typed_array() {
                            // An index past the end of a typed array reads as
                            // `undefined` rather than going to the prototype.
                            Some(
                                self.typed_array_get(o, *i as usize)
                                    .unwrap_or(Value::Undefined),
                            )
                        } else {
                            o.borrow()
                                .own_value(&PropKey::Index(*i as u32), &self.names.length)
                                .cloned()
                        }
                    }
                    _ => None,
                };
                let Some(v) = found else { return false };
                release_above(&mut frame.stack, n - 2);
                frame.push(v);
            }
            _ => return false,
        }
        true
    }

    fn step(&mut self, frame: &mut Frame, instr: Instr) -> JsResult<Flow> {
        let line = 0u32;
        let _ = line;
        match instr {
            // ---- constants and stack --------------------------------------
            Instr::Const(i) => {
                let v = frame.func.constants[i as usize].clone();
                frame.push(v);
            }
            Instr::Undefined => frame.push(Value::Undefined),
            Instr::Null => frame.push(Value::Null),
            Instr::True => frame.push(Value::Bool(true)),
            Instr::False => frame.push(Value::Bool(false)),
            Instr::Int(n) => frame.push(Value::Int(n)),
            Instr::Dup => {
                let v = frame.peek();
                frame.push(v);
            }
            Instr::Dup2 => {
                let n = frame.stack.len();
                let a = frame.stack[n - 2].clone();
                let b = frame.stack[n - 1].clone();
                frame.push(a);
                frame.push(b);
            }
            Instr::Pop => {
                frame.pop();
            }
            Instr::Swap => {
                let n = frame.stack.len();
                frame.stack.swap(n - 1, n - 2);
            }
            Instr::Rot3 => {
                // `a b c` becomes `c a b`.
                let c = frame.pop();
                let b = frame.pop();
                let a = frame.pop();
                frame.push(c);
                frame.push(a);
                frame.push(b);
            }
            Instr::Rot4 => {
                // `a b c d` becomes `d a b c`.
                let d = frame.pop();
                let c = frame.pop();
                let b = frame.pop();
                let a = frame.pop();
                frame.push(d);
                frame.push(a);
                frame.push(b);
                frame.push(c);
            }
            Instr::Pick(n) => {
                let idx = frame.stack.len() - 1 - n as usize;
                let v = frame.stack[idx].clone();
                frame.push(v);
            }
            Instr::Nop => {}
            // ---- variables -------------------------------------------------
            Instr::GetLocal(i) => {
                let v = frame.locals[i as usize].clone();
                frame.push(v);
            }
            Instr::GetLocalProp { local, key, keep } => {
                // The key was worked out when the instruction was compiled and
                // is borrowed from it. When the object is to be kept, the
                // receiver is taken before the read, since a getter runs in
                // between; otherwise the object is read where it sits, rather
                // than copied onto the stack and dropped again.
                let (obj, v) = match frame.func.key_at(key) {
                    Some(k) if keep => {
                        let obj = frame.locals[local as usize].clone();
                        let v = self.get_property(&obj, k)?;
                        (Some(obj), v)
                    }
                    Some(k) => (None, self.get_property(&frame.locals[local as usize], k)?),
                    None => {
                        let k = self.const_key(frame, key)?;
                        let obj = frame.locals[local as usize].clone();
                        let v = self.get_property(&obj, &k)?;
                        (keep.then_some(obj), v)
                    }
                };
                if let Some(obj) = obj {
                    frame.push(obj);
                }
                frame.push(v);
            }
            Instr::StepLocal { local, up } => {
                let slot = &mut frame.locals[local as usize];
                // The overwhelming case is a loop counter that has not yet
                // reached the end of the integers.
                if let Value::Int(n) = slot {
                    if let Some(next) = if up {
                        n.checked_add(1)
                    } else {
                        n.checked_sub(1)
                    } {
                        *slot = Value::Int(next);
                        return Ok(Flow::Next);
                    }
                }
                let a = self.to_numeric(&frame.locals[local as usize])?;
                frame.locals[local as usize] = self.step_value(&a, up);
            }
            Instr::GetLocalChecked(i) => {
                let v = frame.locals[i as usize].clone();
                if v.is_uninitialized() {
                    return Err(
                        self.reference_error("cannot access a binding before it is initialised")
                    );
                }
                frame.push(v);
            }
            Instr::SetLocal(i) | Instr::InitLocal(i) => {
                let v = frame.pop();
                release(core::mem::replace(&mut frame.locals[i as usize], v));
            }
            Instr::GetBox(i) => {
                let v = frame.boxes[i as usize].borrow().value.clone();
                frame.push(v);
            }
            Instr::GetBoxChecked(i) => {
                let v = frame.boxes[i as usize].borrow().value.clone();
                if v.is_uninitialized() {
                    return Err(
                        self.reference_error("cannot access a binding before it is initialised")
                    );
                }
                frame.push(v);
            }
            Instr::SetBox(i) | Instr::InitBox(i) => {
                let v = frame.pop();
                frame.boxes[i as usize].borrow_mut().value = v;
            }
            Instr::NewBox(i) => {
                let fresh = self.alloc_box(Value::Uninitialized);
                frame.boxes[i as usize] = fresh;
            }
            Instr::LoadArg(i) => {
                let v = frame
                    .args
                    .get(i as usize)
                    .cloned()
                    .unwrap_or(Value::Undefined);
                frame.push(v);
            }
            Instr::RestArgs(i) => {
                let rest: Vec<Value> = frame.args.iter().skip(i as usize).cloned().collect();
                let a = self.new_array_from(rest);
                frame.push(Value::Object(a));
            }
            Instr::GetUpvalue(i) => {
                let v = frame.closure.upvalues[i as usize].borrow().value.clone();
                frame.push(v);
            }
            Instr::GetUpvalueChecked(i) => {
                let v = frame.closure.upvalues[i as usize].borrow().value.clone();
                if v.is_uninitialized() {
                    return Err(
                        self.reference_error("cannot access a binding before it is initialised")
                    );
                }
                frame.push(v);
            }
            Instr::SetUpvalue(i) => {
                let v = frame.pop();
                frame.closure.upvalues[i as usize].borrow_mut().value = v;
            }

            Instr::GetGlobal(i) => {
                let name = self.const_string(frame, i)?;
                if let Some(v) = self.get_global_lexical(&name) {
                    let v = v.clone();
                    if v.is_uninitialized() {
                        return Err(self
                            .reference_error("cannot access a binding before it is initialised"));
                    }
                    frame.push(v);
                } else {
                    let g = self.global();
                    let key = PropKey::from_string(&name);
                    // The common case is an own data property of the global,
                    // which one lookup settles.
                    let own = g.borrow().get_own(&key);
                    if let Some(p) = &own {
                        if let Some(v) = p.as_data() {
                            let v = v.clone();
                            frame.push(v);
                            return Ok(Flow::Next);
                        }
                    }
                    if own.is_none() && !self.has_property(&g, &key)? {
                        return Err(self.reference_error(&format!(
                            "{} is not defined",
                            name.to_string_lossy()
                        )));
                    }
                    let v = self.get_object_property(&g, &key, &Value::Object(g.clone()))?;
                    frame.push(v);
                }
            }
            Instr::GetGlobalOrUndefined(i) => {
                let name = self.const_string(frame, i)?;
                if let Some(v) = self.get_global_lexical(&name) {
                    frame.push(v.clone());
                } else {
                    let g = self.global();
                    let key = PropKey::from_string(&name);
                    let v = self.get_object_property(&g, &key, &Value::Object(g.clone()))?;
                    frame.push(v);
                }
            }
            Instr::SetGlobal(i) => {
                let name = self.const_string(frame, i)?;
                let v = frame.pop();
                if self.has_global_lexical(&name) {
                    self.set_global_lexical(&name, v)?;
                } else {
                    let g = self.global();
                    let key = PropKey::from_string(&name);
                    // Overwriting an existing writable data property is the
                    // common case and needs no chain walk.
                    let writable_data = {
                        let b = g.borrow();
                        match b.props().get(&key) {
                            Some(p) => p.as_data().is_some() && p.flags.writable(),
                            None => false,
                        }
                    };
                    if writable_data {
                        let flags = g
                            .borrow()
                            .props()
                            .get(&key)
                            .map(|p| p.flags)
                            .unwrap_or(PropFlags::C_W_E);
                        self.define_own(&g, key, Property::data(v, flags));
                        return Ok(Flow::Next);
                    }
                    let strict = frame.func.is_strict;
                    // Strict code may not create a global by assignment: an
                    // unresolvable reference is a ReferenceError, not an
                    // implicit declaration.
                    if strict && !self.has_property(&g, &key)? {
                        return Err(self.reference_error(&format!(
                            "{} is not defined",
                            name.to_string_lossy()
                        )));
                    }
                    self.set_property(&Value::Object(g), &key, v, strict)?;
                }
            }
            Instr::DefineGlobalVar(i) => {
                // A lexical binding of this name is a conflict, not something
                // to shadow: one script's `let` and the next one's `var` name
                // the same global.
                let name = self.const_string(frame, i)?;
                if self.has_global_lexical(&name) {
                    return self
                        .throw_syntax(&format!("redeclaration of '{}'", name.to_string_lossy()));
                }
                // The key was worked out when this instruction was compiled;
                // rebuilding it would scan the name and take a reference to it
                // for nothing.
                let g = self.global();
                let key = self.const_key(frame, i)?;
                // A `var` does not overwrite an existing binding.
                if !g.borrow().has_own(&key) {
                    self.define_own(
                        &g,
                        key,
                        // `var` globals are writable and enumerable but not
                        // configurable.
                        Property::data(
                            Value::Undefined,
                            PropFlags::WRITABLE.union(PropFlags::ENUMERABLE),
                        ),
                    );
                }
            }
            Instr::DefineGlobalLexical { name, writable } => {
                let name = self.const_string(frame, name)?;
                // The binding starts in its temporal dead zone.
                self.define_global_lexical(&name, Value::Uninitialized, writable);
            }
            Instr::InitGlobalLexical(name) => {
                let name = self.const_string(frame, name)?;
                let v = frame.pop();
                self.init_global_lexical(&name, v);
            }
            // ---- control flow ------------------------------------------------
            Instr::Jump(t) => frame.pc = t as usize,
            Instr::JumpIfFalse(t) => {
                if !frame.pop().to_boolean() {
                    frame.pc = t as usize;
                }
            }
            Instr::BranchCmpLocals {
                op,
                on_true,
                a,
                b,
                target,
            } => {
                let holds = {
                    let (x, y) = (&frame.locals[a as usize], &frame.locals[b as usize]);
                    // Two integers is what a loop counter against its bound
                    // almost always is, and it needs nothing else.
                    if let (Value::Int(x), Value::Int(y)) = (x, y) {
                        match op {
                            CmpOp::Lt => x < y,
                            CmpOp::Le => x <= y,
                            CmpOp::Gt => x > y,
                            CmpOp::Ge => x >= y,
                            CmpOp::Eq | CmpOp::StrictEq => x == y,
                            CmpOp::Ne | CmpOp::StrictNe => x != y,
                        }
                    } else {
                        let (x, y) = (x.clone(), y.clone());
                        self.compare_op(op, &x, &y)?
                    }
                };
                if holds == on_true {
                    frame.pc = target as usize;
                }
            }

            // ---- calls --------------------------------------------------
            //
            // The two ordinary forms are here rather than with the rest of
            // the call instructions, because a call is common enough that the
            // second dispatch is worth not making.
            Instr::Call(argc) => {
                let args = self.take_args(frame, argc as usize);
                let callee = frame.pop();
                self.pending_call = Some(CallRequest {
                    callee,
                    this: Value::Undefined,
                    args,
                    new_target: Value::Undefined,
                    construct: false,
                    push_result: true,
                    bind_this: false,
                });
                return Ok(Flow::Call);
            }
            Instr::CallMethod(argc) => {
                let args = self.take_args(frame, argc as usize);
                let callee = frame.pop();
                let this = frame.pop();
                self.pending_call = Some(CallRequest {
                    callee,
                    this,
                    args,
                    new_target: Value::Undefined,
                    construct: false,
                    push_result: true,
                    bind_this: false,
                });
                return Ok(Flow::Call);
            }
            Instr::BranchCmp {
                op,
                on_true,
                target,
            } => {
                let b = frame.pop();
                let a = frame.pop();
                if self.compare_op(op, &a, &b)? == on_true {
                    frame.pc = target as usize;
                }
            }
            Instr::JumpIfTrue(t) => {
                if frame.pop().to_boolean() {
                    frame.pc = t as usize;
                }
            }
            Instr::JumpIfTrueKeep(t) => {
                if frame.peek().to_boolean() {
                    frame.pc = t as usize;
                } else {
                    frame.pop();
                }
            }
            Instr::JumpIfFalseKeep(t) => {
                if !frame.peek().to_boolean() {
                    frame.pc = t as usize;
                } else {
                    frame.pop();
                }
            }
            Instr::JumpIfNotNullishKeep(t) => {
                if !frame.peek().is_nullish() {
                    frame.pc = t as usize;
                } else {
                    frame.pop();
                }
            }
            Instr::JumpIfNullish(t) => {
                if frame.pop().is_nullish() {
                    frame.pc = t as usize;
                }
            }
            Instr::JumpIfNullishKeep(t) => {
                if frame.peek().is_nullish() {
                    frame.pc = t as usize;
                }
            }
            Instr::JumpIfStrictEq(t) => {
                let b = frame.pop();
                let a = frame.peek();
                if Value::strict_equals(&a, &b) {
                    frame.pc = t as usize;
                }
            }

            Instr::GetProp(_)
            | Instr::GetPropDyn
            | Instr::SetProp(_)
            | Instr::SetPropKeep(_)
            | Instr::SetPropKeepValue(_)
            | Instr::SetPropDynKeepValue
            | Instr::SetPropDyn
            | Instr::DeleteProp(_)
            | Instr::DeletePropDyn
            | Instr::DefineField(_)
            | Instr::DefineFieldDyn
            | Instr::DefineAccessor { .. }
            | Instr::DefineAccessorDyn { .. }
            | Instr::NewObject
            | Instr::NewArray
            | Instr::ArrayPush
            | Instr::ArrayHole
            | Instr::ArraySpread
            | Instr::ObjectSpread
            | Instr::SetLiteralProto
            | Instr::ObjectRest(_)
            | Instr::DefineClass
            | Instr::SetHomeObject
            | Instr::SetHomeObjectDeep
            | Instr::DefineMethod(_)
            | Instr::DefineMethodDyn
            | Instr::DefineClassAccessor { .. }
            | Instr::DefineClassAccessorDyn { .. }
            | Instr::GetSuperProp(_)
            | Instr::GetSuperPropDyn
            | Instr::SetSuperProp(_)
            | Instr::SetSuperPropDyn
            | Instr::NewRegExp { .. }
            | Instr::NewPrivateName(_)
            | Instr::GetPrivate
            | Instr::SetPrivate
            | Instr::DefinePrivate
            | Instr::HasPrivate => return self.step_prop(frame, instr),

            Instr::Add
            | Instr::Sub
            | Instr::Mul
            | Instr::Div
            | Instr::Mod
            | Instr::Pow
            | Instr::Neg
            | Instr::ToNumber
            | Instr::DirectEval { .. }
            | Instr::Step(_)
            | Instr::Not
            | Instr::ToBoolean
            | Instr::BitNot
            | Instr::BinOpLocal { .. }
            | Instr::BinOpInt { .. }
            | Instr::LocalBinOpLocal { .. }
            | Instr::LocalBinOpInt { .. }
            | Instr::BitAnd
            | Instr::BitOr
            | Instr::BitXor
            | Instr::Shl
            | Instr::Shr
            | Instr::UShr
            | Instr::Eq
            | Instr::Ne
            | Instr::StrictEq
            | Instr::StrictNe
            | Instr::Lt
            | Instr::Le
            | Instr::Gt
            | Instr::Ge
            | Instr::In
            | Instr::InstanceOf
            | Instr::TypeOf
            | Instr::Void
            | Instr::ToPropertyKey
            | Instr::ToJsString
            | Instr::ToObject => return self.step_oper(frame, instr),

            Instr::CallSpread
            | Instr::CallMethodSpread
            | Instr::New(_)
            | Instr::NewSpread
            | Instr::Return
            | Instr::ReturnUndefined
            | Instr::Closure(_)
            | Instr::SetFunctionName(_)
            | Instr::Throw
            | Instr::PushCatch(_)
            | Instr::PushFinally(_)
            | Instr::PopCatch
            | Instr::ThrowConstAssign(_)
            | Instr::ThrowReference(_)
            | Instr::DefineEvalVar(_)
            | Instr::DisposeEnter
            | Instr::DisposeAdd(_)
            | Instr::DisposeNext(_)
            | Instr::DisposeExit
            | Instr::FinallyEnd
            | Instr::SuperCall(_)
            | Instr::SuperCallSpread => return self.step_call(frame, instr),

            Instr::ForInStart
            | Instr::ForInNext(_)
            | Instr::IterStart
            | Instr::IterStartAsync
            | Instr::IterNextRaw
            | Instr::IterUnpack(_)
            | Instr::IterNext(_)
            | Instr::IterDelegate(_)
            | Instr::IterRest
            | Instr::IterClose
            | Instr::IterCloseAwait
            | Instr::This
            | Instr::Callee
            | Instr::NewTarget
            | Instr::Arguments
            | Instr::Yield
            | Instr::Await
            | Instr::PushWithScope
            | Instr::PopWithScope
            | Instr::GetWithBinding(_)
            | Instr::SetWithBinding(_)
            | Instr::HasWithBinding(_)
            | Instr::ImportCall => return self.step_iter(frame, instr),

            other => {
                return self.throw_type(&format!("unimplemented instruction: {other:?}"));
            }
        }
        Ok(Flow::Next)
    }

    /// Property access and object or array construction.
    ///
    /// Split out of [`Context::step`] so that each group of instructions gets
    /// its own stack frame. A single `match` over every opcode makes an
    /// unoptimised build reserve slots for every arm at once, which multiplies
    /// the native stack each interpreted call consumes.
    #[inline(never)]
    fn step_prop(&mut self, frame: &mut Frame, instr: Instr) -> JsResult<Flow> {
        match instr {
            // ---- property access -------------------------------------------
            Instr::GetProp(i) => {
                // The key was worked out when this instruction was compiled,
                // and is borrowed rather than copied: taking a reference to
                // the name only to drop it again is most of what a property
                // access costs once the property is found.
                let obj = frame.pop();
                let v = match frame.func.key_at(i) {
                    Some(k) => self.get_property(&obj, k)?,
                    None => {
                        let k = self.const_key(frame, i)?;
                        self.get_property(&obj, &k)?
                    }
                };
                frame.push(v);
            }
            Instr::GetPropDyn => {
                let key = frame.pop();
                let obj = frame.pop();
                let key = self.to_property_key(&key)?;
                let v = self.get_property(&obj, &key)?;
                frame.push(v);
            }
            Instr::SetProp(i) => {
                // The key was worked out when this instruction was compiled,
                // and is borrowed rather than copied: taking a reference to
                // the name only to drop it again is most of what a property
                // access costs once the property is found.
                let value = frame.pop();
                let obj = frame.pop();
                let strict = frame.func.is_strict;
                match frame.func.key_at(i) {
                    Some(k) => self.set_property(&obj, k, value, strict)?,
                    None => {
                        let k = self.const_key(frame, i)?;
                        self.set_property(&obj, &k, value, strict)?
                    }
                }
            }
            Instr::SetPropKeepValue(i) => {
                // The value an assignment evaluates to is the one stored, and
                // leaving it here spares the caller a duplicate-and-rotate.
                let value = frame.pop();
                let obj = frame.pop();
                let strict = frame.func.is_strict;
                let stored = value.clone();
                match frame.func.key_at(i) {
                    Some(k) => self.set_property(&obj, k, stored, strict)?,
                    None => {
                        let k = self.const_key(frame, i)?;
                        self.set_property(&obj, &k, stored, strict)?
                    }
                }
                frame.push(value);
            }
            Instr::SetPropDynKeepValue => {
                let value = frame.pop();
                let key = frame.pop();
                let obj = frame.pop();
                let key = self.to_property_key(&key)?;
                let strict = frame.func.is_strict;
                self.set_property(&obj, &key, value.clone(), strict)?;
                frame.push(value);
            }
            Instr::SetPropKeep(i) => {
                // The key was worked out when this instruction was compiled,
                // and is borrowed rather than copied: taking a reference to
                // the name only to drop it again is most of what a property
                // access costs once the property is found.
                let value = frame.pop();
                let obj = frame.peek();
                let strict = frame.func.is_strict;
                match frame.func.key_at(i) {
                    Some(k) => self.set_property(&obj, k, value, strict)?,
                    None => {
                        let k = self.const_key(frame, i)?;
                        self.set_property(&obj, &k, value, strict)?
                    }
                }
            }
            Instr::SetPropDyn => {
                let value = frame.pop();
                let key = frame.pop();
                let obj = frame.pop();
                let key = self.to_property_key(&key)?;
                let strict = frame.func.is_strict;
                self.set_property(&obj, &key, value, strict)?;
            }
            Instr::DeleteProp(i) => {
                // The key was worked out when this instruction was compiled;
                // rebuilding it would scan the name and take a reference to it
                // for nothing.
                let obj = frame.pop();
                let o = self.to_object(&obj)?;
                let key = self.const_key(frame, i)?;
                let strict = frame.func.is_strict;
                let ok = self.delete_property(&o, &key, strict)?;
                frame.push(Value::Bool(ok));
            }
            Instr::DeletePropDyn => {
                let key = frame.pop();
                let obj = frame.pop();
                let o = self.to_object(&obj)?;
                let key = self.to_property_key(&key)?;
                let strict = frame.func.is_strict;
                let ok = self.delete_property(&o, &key, strict)?;
                frame.push(Value::Bool(ok));
            }
            Instr::DefineField(i) => {
                let value = frame.pop();
                let obj = frame.peek();
                let Value::Object(o) = obj else {
                    return self.throw_type("cannot define a property on a non-object");
                };
                // The key was worked out when the instruction was compiled;
                // building it again would scan the name for a canonical array
                // index that the compiler already looked for.
                let key = match frame.func.key_at(i) {
                    Some(k) => k.clone(),
                    None => {
                        let name = self.const_string(frame, i)?;
                        PropKey::from_string(&name)
                    }
                };
                self.define_own(&o, key, Property::data(value, PropFlags::C_W_E));
            }
            Instr::DefineFieldDyn => {
                let value = frame.pop();
                let key = frame.pop();
                let obj = frame.peek();
                let Value::Object(o) = obj else {
                    return self.throw_type("cannot define a property on a non-object");
                };
                let key = self.to_property_key(&key)?;
                self.define_own(&o, key, Property::data(value, PropFlags::C_W_E));
            }
            Instr::DefineAccessor { key, is_getter } => {
                let name = self.const_string(frame, key)?;
                let f = frame.pop();
                let obj = frame.peek();
                let Value::Object(o) = obj else {
                    return self.throw_type("cannot define an accessor on a non-object");
                };
                let key = PropKey::from_string(&name);
                self.merge_accessor(&o, key, f, is_getter);
            }
            Instr::DefineAccessorDyn { is_getter } => {
                let f = frame.pop();
                let key = frame.pop();
                let obj = frame.peek();
                let Value::Object(o) = obj else {
                    return self.throw_type("cannot define an accessor on a non-object");
                };
                let key = self.to_property_key(&key)?;
                self.merge_accessor(&o, key, f, is_getter);
            }
            // ---- object and array construction -----------------------------
            Instr::DefineClass => {
                let ctor = frame.pop();
                let superclass = frame.pop();
                self.define_class(&ctor, &superclass)?;
                frame.push(ctor);
            }
            Instr::SetHomeObject | Instr::SetHomeObjectDeep => {
                let n = frame.stack.len();
                let f = frame.stack[n - 1].clone();
                let depth = if matches!(instr, Instr::SetHomeObjectDeep) {
                    3
                } else {
                    2
                };
                let home = frame.stack[n - depth].clone();
                if let (Value::Object(f), Value::Object(home)) = (&f, &home) {
                    if let ObjectData::Function(FunctionData::Script { closure, .. }) =
                        &mut f.borrow_mut().data
                    {
                        // The closure is shared with nothing else at this point,
                        // so mutating it in place is safe.
                        if let Some(c) = Ptr::get_mut(closure) {
                            c.home_object = Some(home.clone());
                        }
                    }
                }
            }
            Instr::DefineMethod(i) => {
                let name = self.const_string(frame, i)?;
                let value = frame.pop();
                let obj = frame.peek();
                let Value::Object(o) = obj else {
                    return self.throw_type("cannot define a method on a non-object");
                };
                let key = PropKey::from_string(&name);
                self.define_own(&o, key, Property::data(value, PropFlags::C_W));
            }
            Instr::DefineMethodDyn => {
                let value = frame.pop();
                let key = frame.pop();
                let obj = frame.peek();
                let Value::Object(o) = obj else {
                    return self.throw_type("cannot define a method on a non-object");
                };
                let key = self.to_property_key(&key)?;
                self.define_own(&o, key, Property::data(value, PropFlags::C_W));
            }
            Instr::DefineClassAccessor { key, is_getter } => {
                let name = self.const_string(frame, key)?;
                let f = frame.pop();
                let obj = frame.peek();
                let Value::Object(o) = obj else {
                    return self.throw_type("cannot define an accessor on a non-object");
                };
                let key = PropKey::from_string(&name);
                self.merge_class_accessor(&o, key, f, is_getter);
            }
            Instr::DefineClassAccessorDyn { is_getter } => {
                let f = frame.pop();
                let key = frame.pop();
                let obj = frame.peek();
                let Value::Object(o) = obj else {
                    return self.throw_type("cannot define an accessor on a non-object");
                };
                let key = self.to_property_key(&key)?;
                self.merge_class_accessor(&o, key, f, is_getter);
            }
            Instr::GetSuperProp(i) => {
                // The key was worked out when this instruction was compiled;
                // rebuilding it would scan the name and take a reference to it
                // for nothing.
                let base = self.super_base(frame)?;
                let key = self.const_key(frame, i)?;
                let this = frame.this.clone();
                let v = match base {
                    Some(b) => self.get_object_property(&b, &key, &this)?,
                    None => Value::Undefined,
                };
                frame.push(v);
            }
            Instr::SetSuperProp(i) => {
                let value = frame.pop();
                // The key was worked out when this instruction was compiled;
                // rebuilding it would scan the name and take a reference to it
                // for nothing.
                let key = self.const_key(frame, i)?;
                let base = self.super_base(frame)?;
                let this = frame.this.clone();
                if let Some(b) = base {
                    let target = Value::Object(b);
                    self.set_property_with_receiver(&target, &key, value, &this, true)?;
                }
            }
            Instr::SetSuperPropDyn => {
                let value = frame.pop();
                let key = frame.pop();
                let key = self.to_property_key(&key)?;
                let base = self.super_base(frame)?;
                let this = frame.this.clone();
                if let Some(b) = base {
                    let target = Value::Object(b);
                    self.set_property_with_receiver(&target, &key, value, &this, true)?;
                }
            }
            Instr::GetSuperPropDyn => {
                let key = frame.pop();
                let key = self.to_property_key(&key)?;
                let base = self.super_base(frame)?;
                let this = frame.this.clone();
                let v = match base {
                    Some(b) => self.get_object_property(&b, &key, &this)?,
                    None => Value::Undefined,
                };
                frame.push(v);
            }
            Instr::NewRegExp { pattern, flags } => {
                let pattern = self.const_string(frame, pattern)?;
                let flags = self.const_string(frame, flags)?;
                let re = self.new_regexp(pattern, flags)?;
                frame.push(re);
            }
            Instr::NewPrivateName(i) => {
                let name = self.const_string(frame, i)?;
                // A private name is a symbol that no ordinary property
                // operation can produce, so it cannot leak to script.
                let sym = crate::symbol::new_private(Some(name));
                frame.push(Value::Sym(sym));
            }
            Instr::GetPrivate => {
                let key = frame.pop();
                let obj = frame.pop();
                let Value::Sym(sym) = &key else {
                    return self.throw_type("not a private name");
                };
                let Value::Object(o) = &obj else {
                    return self.throw_type("cannot read a private member of a non-object");
                };
                let k = PropKey::Sym(sym.clone());
                // A private *method* is installed on the prototype, so presence
                // is a chain walk rather than an own-property check. The name is
                // unforgeable, so nothing outside the class can be reached.
                if !self.has_property(o, &k)? {
                    return self.throw_type(&format!(
                        "no private member #{} on this object",
                        sym.description
                            .as_ref()
                            .map(|d| d.to_string_lossy())
                            .unwrap_or_default()
                    ));
                }
                let v = self.get_object_property(o, &k, &obj)?;
                frame.push(v);
            }
            Instr::SetPrivate => {
                let value = frame.pop();
                let key = frame.pop();
                let obj = frame.pop();
                let Value::Sym(sym) = &key else {
                    return self.throw_type("not a private name");
                };
                let Value::Object(o) = &obj else {
                    return self.throw_type("cannot write a private member of a non-object");
                };
                let k = PropKey::Sym(sym.clone());
                if !self.has_property(o, &k)? {
                    return self.throw_type("no such private member on this object");
                }
                self.define_own(o, k, Property::data(value, PropFlags::WRITABLE));
            }
            Instr::DefinePrivate => {
                let value = frame.pop();
                let key = frame.pop();
                let obj = frame.peek();
                let (Value::Sym(sym), Value::Object(o)) = (&key, &obj) else {
                    return self.throw_type("cannot define a private member here");
                };
                // A private field is neither enumerable nor configurable.
                self.define_own(
                    o,
                    PropKey::Sym(sym.clone()),
                    Property::data(value, PropFlags::WRITABLE),
                );
            }
            Instr::HasPrivate => {
                let key = frame.pop();
                let obj = frame.pop();
                let present = match (&key, &obj) {
                    (Value::Sym(sym), Value::Object(o)) => {
                        self.has_property(o, &PropKey::Sym(sym.clone()))?
                    }
                    _ => false,
                };
                frame.push(Value::Bool(present));
            }
            Instr::NewObject => {
                let o = self.new_object();
                frame.push(Value::Object(o));
            }
            Instr::NewArray => {
                let a = self.new_array();
                frame.push(Value::Object(a));
            }
            Instr::ArrayPush => {
                let v = frame.pop();
                let arr = frame.peek();
                let Value::Object(o) = arr else {
                    return self.throw_type("not an array");
                };
                // An array that a hole has made sparse keeps its elements in
                // the property map, so appending to one is defining the index
                // `length` names rather than pushing onto the vector.
                let sparse_at = {
                    let mut b = o.borrow_mut();
                    match b.array_mut() {
                        Some(a) if !a.dense => {
                            let at = a.length;
                            a.length = at + 1;
                            Some(at)
                        }
                        _ => None,
                    }
                };
                match sparse_at {
                    Some(at) => {
                        o.borrow_mut()
                            .props_mut()
                            .insert(PropKey::Index(at), Property::data(v, PropFlags::C_W_E));
                    }
                    None => {
                        let mut b = o.borrow_mut();
                        if let Some(a) = b.array_mut() {
                            a.elements.push(v);
                            a.length = a.elements.len() as u32;
                        }
                    }
                }
            }
            Instr::ArrayHole => {
                let arr = frame.peek();
                let Value::Object(o) = arr else {
                    return self.throw_type("not an array");
                };
                // A hole cannot be described by the dense form, which has an
                // element for every index below `length`, so the elements so
                // far move into the property map -- the same thing `delete`
                // does to an element in the middle.
                let spill = {
                    let mut b = o.borrow_mut();
                    match b.array_mut() {
                        Some(a) if a.dense => {
                            let spill: Vec<Value> = core::mem::take(&mut a.elements);
                            a.dense = false;
                            a.length = spill.len() as u32 + 1;
                            Some(spill)
                        }
                        Some(a) => {
                            a.length += 1;
                            None
                        }
                        None => None,
                    }
                };
                if let Some(spill) = spill {
                    for (n, v) in spill.into_iter().enumerate() {
                        o.borrow_mut().props_mut().insert(
                            PropKey::Index(n as u32),
                            Property::data(v, PropFlags::C_W_E),
                        );
                    }
                }
            }
            Instr::ArraySpread => {
                let iterable = frame.pop();
                let arr = frame.peek();
                let Value::Object(target) = arr else {
                    return self.throw_type("not an array");
                };
                let items = self.iterate_to_vec(&iterable)?;
                let mut b = target.borrow_mut();
                if let Some(a) = b.array_mut() {
                    a.elements.extend(items);
                    a.length = a.elements.len() as u32;
                }
            }
            Instr::ObjectRest(n) => {
                let source = frame.pop();
                let mut excluded = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    let k = frame.pop();
                    excluded.push(self.to_property_key(&k)?);
                }
                let target = self.new_object();
                self.copy_own_enumerable_except(&source, &target, &excluded)?;
                frame.push(Value::Object(target));
            }
            Instr::SetLiteralProto => {
                let v = frame.pop();
                let target = frame.peek();
                let Value::Object(o) = target else {
                    return self.throw_type("not an object");
                };
                // Anything that is not an object or `null` is ignored, which
                // is what makes `{__proto__: 1}` harmless.
                match v {
                    Value::Object(p) => o.borrow_mut().set_proto(Some(p)),
                    Value::Null => o.borrow_mut().set_proto(None),
                    _ => {}
                }
            }
            Instr::ObjectSpread => {
                let source = frame.pop();
                let target = frame.peek();
                let Value::Object(t) = target else {
                    return self.throw_type("not an object");
                };
                self.copy_own_enumerable(&source, &t)?;
            }
            other => {
                unreachable!("instruction {other:?} is not in this group")
            }
        }
        Ok(Flow::Next)
    }

    /// The unary, binary and conversion operators.
    ///
    /// Split out of [`Context::step`] so that each group of instructions gets
    /// its own stack frame. A single `match` over every opcode makes an
    /// unoptimised build reserve slots for every arm at once, which multiplies
    /// the native stack each interpreted call consumes.
    #[inline(never)]
    fn step_oper(&mut self, frame: &mut Frame, instr: Instr) -> JsResult<Flow> {
        match instr {
            // ---- operators --------------------------------------------------
            Instr::LocalBinOpLocal { op, left, right } => {
                let v = {
                    let (a, b) = (&frame.locals[left as usize], &frame.locals[right as usize]);
                    self.binop(op, a, b)?
                };
                frame.push(v);
            }
            Instr::LocalBinOpInt { op, left, imm } => {
                let v = {
                    let a = &frame.locals[left as usize];
                    self.binop(op, a, &Value::Int(imm))?
                };
                frame.push(v);
            }
            Instr::BinOpLocal { op, local } => {
                let a = frame.pop();
                let v = {
                    let b = &frame.locals[local as usize];
                    self.binop(op, &a, b)?
                };
                frame.push(v);
            }
            Instr::BinOpInt { op, imm } => {
                let a = frame.pop();
                let v = self.binop(op, &a, &Value::Int(imm))?;
                frame.push(v);
            }
            Instr::Add => {
                let b = frame.pop();
                let a = frame.pop();
                let v = self.op_add(&a, &b)?;
                frame.push(v);
            }
            Instr::Sub | Instr::Mul | Instr::Div | Instr::Mod | Instr::Pow => {
                let op = match instr {
                    Instr::Sub => ArithOp::Sub,
                    Instr::Mul => ArithOp::Mul,
                    Instr::Div => ArithOp::Div,
                    Instr::Mod => ArithOp::Mod,
                    _ => ArithOp::Pow,
                };
                let b = frame.pop();
                let a = frame.pop();
                let v = self.op_arith(op, &a, &b)?;
                frame.push(v);
            }
            Instr::Neg => {
                let a = frame.pop();
                let v = self.op_neg(&a)?;
                frame.push(v);
            }
            Instr::DirectEval { scope, argc } => {
                let mut args: Vec<Value> = Vec::with_capacity(argc as usize);
                for _ in 0..argc {
                    args.push(frame.pop());
                }
                args.reverse();
                let callee = frame.pop();
                // Only a call to the realm's own `eval` is direct; anything
                // else assigned to the name is an ordinary call.
                let is_eval = matches!((&callee, &self.intrinsics.eval_function),
                    (Value::Object(a), Some(b)) if Gc::ptr_eq(a, b));
                if !is_eval {
                    self.pending_call = Some(CallRequest {
                        callee,
                        this: Value::Undefined,
                        args,
                        new_target: Value::Undefined,
                        construct: false,
                        push_result: true,
                        bind_this: false,
                    });
                    return Ok(Flow::Call);
                }
                let source = args.first().cloned().unwrap_or(Value::Undefined);
                let Value::Str(text) = &source else {
                    // A non-string argument is returned unchanged.
                    frame.push(source);
                    return Ok(Flow::Next);
                };

                let descriptor = frame.func.eval_scopes[scope as usize].clone();
                let mut names = Vec::with_capacity(descriptor.bindings.len());
                let mut cells = Vec::with_capacity(descriptor.bindings.len());
                for (name, slot, role) in &descriptor.bindings {
                    let cell = match slot {
                        crate::bytecode::EvalSlot::Boxed(i) => frame.boxes.get(*i as usize),
                        crate::bytecode::EvalSlot::Upvalue(i) => {
                            frame.closure.upvalues.get(*i as usize)
                        }
                    };
                    if let Some(cell) = cell {
                        names.push((name.clone(), *role));
                        cells.push(cell.clone());
                    }
                }

                let body = text.to_string_lossy();
                let in_method = frame.closure.home_object.is_some();
                let in_with = !frame.with_scopes.is_empty();
                // A `var` in code evaluated inside a function belongs to that
                // function, not to the global object; a per-frame scope object
                // holds them and sits at the front of the scope chain.
                let in_function = !frame.func.is_global_scope;
                if in_function && frame.eval_vars.is_none() {
                    let scope = self.new_object();
                    frame.eval_vars = Some(scope.clone());
                    frame.with_scopes.push(Value::Object(scope));
                }
                let bytecode = self.compile_direct_eval(
                    &body,
                    &names,
                    crate::compiler::EnclosingCode {
                        strict: frame.func.is_strict,
                        own_use_strict: frame.func.own_use_strict,
                        in_method,
                        in_with: in_with || in_function,
                        in_function,
                        in_parameters: descriptor.in_parameters,
                        lexicals: descriptor.lexicals.clone(),
                    },
                )?;
                // The upvalue vector follows the capture descriptors, which
                // index the very list of cells assembled above.
                let upvalues: Vec<Gc<VarBox>> = bytecode
                    .captures
                    .iter()
                    .map(|c| match c {
                        Capture::Local(i) | Capture::Upvalue(i) => cells[*i as usize].clone(),
                    })
                    .collect();
                let closure = Ptr::new(Closure {
                    func: bytecode,
                    upvalues,
                    home_object: frame.closure.home_object.clone(),
                    captured_this: None,
                    captured_new_target: None,
                    captured_derived_this: frame.derived_this.clone(),
                    with_scopes: frame.with_scopes.clone(),
                });
                let mut eval_frame = self.make_frame(
                    &closure,
                    frame.this.clone(),
                    Vec::new(),
                    frame.new_target.clone(),
                    frame.callee.clone(),
                )?;
                // The evaluated code is part of the caller: `this`, `new.target`
                // and `super` all mean what they mean here.
                eval_frame.with_scopes = frame.with_scopes.clone();
                // A `var` the evaluated code declares belongs to the calling
                // frame's scope object, not to a fresh one.
                eval_frame.eval_vars = frame.eval_vars.clone();
                let result = match self.run_generator_frame(eval_frame)? {
                    Resumed::Returned(v) => v,
                    _ => return self.throw_type("'eval' suspended"),
                };
                frame.push(result);
            }
            Instr::ToNumber => {
                let a = frame.pop();
                let v = self.to_numeric(&a)?;
                frame.push(v);
            }
            Instr::Step(up) => {
                let a = frame.pop();
                let v = self.step_value(&a, up);
                frame.push(v);
            }
            Instr::Not => {
                let a = frame.pop();
                frame.push(Value::Bool(!a.to_boolean()));
            }
            Instr::ToBoolean => {
                let a = frame.pop();
                frame.push(Value::Bool(a.to_boolean()));
            }
            Instr::BitNot => {
                let a = frame.pop();
                let v = self.op_bitnot(&a)?;
                frame.push(v);
            }
            Instr::BitAnd
            | Instr::BitOr
            | Instr::BitXor
            | Instr::Shl
            | Instr::Shr
            | Instr::UShr => {
                let op = match instr {
                    Instr::BitAnd => BitOp::And,
                    Instr::BitOr => BitOp::Or,
                    Instr::BitXor => BitOp::Xor,
                    Instr::Shl => BitOp::Shl,
                    Instr::Shr => BitOp::Shr,
                    _ => BitOp::UShr,
                };
                let b = frame.pop();
                let a = frame.pop();
                let v = self.op_bitwise(op, &a, &b)?;
                frame.push(v);
            }
            Instr::Eq | Instr::Ne => {
                let b = frame.pop();
                let a = frame.pop();
                let eq = self.loose_equals(&a, &b)?;
                frame.push(Value::Bool(if instr == Instr::Eq { eq } else { !eq }));
            }
            Instr::StrictEq | Instr::StrictNe => {
                let b = frame.pop();
                let a = frame.pop();
                let eq = Value::strict_equals(&a, &b);
                frame.push(Value::Bool(if instr == Instr::StrictEq { eq } else { !eq }));
            }
            Instr::Lt | Instr::Le | Instr::Gt | Instr::Ge => {
                use core::cmp::Ordering;
                let b = frame.pop();
                let a = frame.pop();
                let ord = self.compare(&a, &b)?;
                let r = match (instr, ord) {
                    (_, None) => false,
                    (Instr::Lt, Some(o)) => o == Ordering::Less,
                    (Instr::Le, Some(o)) => o != Ordering::Greater,
                    (Instr::Gt, Some(o)) => o == Ordering::Greater,
                    (Instr::Ge, Some(o)) => o != Ordering::Less,
                    _ => unreachable!(),
                };
                frame.push(Value::Bool(r));
            }
            Instr::In => {
                let obj = frame.pop();
                let key = frame.pop();
                let Value::Object(o) = &obj else {
                    return self.throw_type("the right operand of 'in' must be an object");
                };
                let key = self.to_property_key(&key)?;
                let has = self.has_property(o, &key)?;
                frame.push(Value::Bool(has));
            }
            Instr::InstanceOf => {
                let target = frame.pop();
                let value = frame.pop();
                let r = self.instance_of(&value, &target)?;
                frame.push(Value::Bool(r));
            }
            Instr::TypeOf => {
                let a = frame.pop();
                let t = self.type_of(&a);
                frame.push(Value::Str(self.intern(t)));
            }
            Instr::Void => {
                frame.pop();
                frame.push(Value::Undefined);
            }
            Instr::ToJsString => {
                let v = frame.pop();
                let s = self.to_js_string(&v)?;
                frame.push(Value::Str(s));
            }
            Instr::ToPropertyKey => {
                let a = frame.pop();
                let k = self.to_property_key(&a)?;
                frame.push(k.to_value());
            }
            Instr::ToObject => {
                let a = frame.pop();
                let o = self.to_object(&a)?;
                frame.push(Value::Object(o));
            }
            other => {
                unreachable!("instruction {other:?} is not in this group")
            }
        }
        Ok(Flow::Next)
    }

    /// Calls, returns, closure creation and exception handling.
    ///
    /// Split out of [`Context::step`] so that each group of instructions gets
    /// its own stack frame. A single `match` over every opcode makes an
    /// unoptimised build reserve slots for every arm at once, which multiplies
    /// the native stack each interpreted call consumes.
    #[inline(never)]
    fn step_call(&mut self, frame: &mut Frame, instr: Instr) -> JsResult<Flow> {
        match instr {
            // ---- calls --------------------------------------------------------
            Instr::CallSpread => {
                let args_array = frame.pop();
                let callee = frame.pop();
                let args = self.array_to_vec(&args_array);
                self.pending_call = Some(CallRequest {
                    callee,
                    this: Value::Undefined,
                    args,
                    new_target: Value::Undefined,
                    construct: false,
                    push_result: true,
                    bind_this: false,
                });
                return Ok(Flow::Call);
            }
            Instr::CallMethodSpread => {
                let args_array = frame.pop();
                let callee = frame.pop();
                let this = frame.pop();
                let args = self.array_to_vec(&args_array);
                self.pending_call = Some(CallRequest {
                    callee,
                    this,
                    args,
                    new_target: Value::Undefined,
                    construct: false,
                    push_result: true,
                    bind_this: false,
                });
                return Ok(Flow::Call);
            }
            Instr::New(argc) => {
                let args = self.take_args(frame, argc as usize);
                let callee = frame.pop();
                self.pending_call = Some(CallRequest {
                    callee: callee.clone(),
                    this: Value::Undefined,
                    args,
                    new_target: callee,
                    construct: true,
                    push_result: true,
                    bind_this: false,
                });
                return Ok(Flow::Call);
            }
            Instr::NewSpread => {
                let args_array = frame.pop();
                let callee = frame.pop();
                let args = self.array_to_vec(&args_array);
                self.pending_call = Some(CallRequest {
                    callee: callee.clone(),
                    this: Value::Undefined,
                    args,
                    new_target: callee,
                    construct: true,
                    push_result: true,
                    bind_this: false,
                });
                return Ok(Flow::Call);
            }
            Instr::SuperCall(_) | Instr::SuperCallSpread => {
                let args = match instr {
                    Instr::SuperCall(argc) => self.take_args(frame, argc as usize),
                    _ => {
                        let list = frame.pop();
                        self.array_to_vec(&list)
                    }
                };
                // The parent constructor is the prototype of the running
                // function, which is what `DefineClass` linked it to.
                let parent = match &frame.callee {
                    Value::Object(f) => f.borrow().proto().cloned(),
                    _ => None,
                };
                let Some(parent) = parent else {
                    return self.throw_type("'super' called outside a derived constructor");
                };
                let parent = Value::Object(parent);
                if !self.is_constructor(&parent) {
                    return self.throw_type("the superclass is not a constructor");
                }
                // The parent constructs, and what it makes becomes this
                // constructor's `this`. A built-in parent -- `Array`, `Map`,
                // `Error` -- makes something with state no ordinary object
                // has, which is why taking its result is the only way a
                // subclass of one can work.
                let this = frame.this.clone();
                if let Some(cell) = &frame.derived_this {
                    if !cell.borrow().value.is_uninitialized() {
                        return self.throw_reference("'super' has already been called");
                    }
                    cell.borrow_mut().value = this.clone();
                }
                let nt = frame.new_target.clone();
                self.pending_call = Some(CallRequest {
                    callee: parent,
                    this,
                    args,
                    new_target: nt,
                    construct: true,
                    push_result: false,
                    bind_this: true,
                });
                return Ok(Flow::Call);
            }
            Instr::Return => {
                let v = frame.pop();
                return Ok(Flow::Return(v));
            }
            Instr::ReturnUndefined => return Ok(Flow::Return(Value::Undefined)),

            Instr::Closure(i) => {
                let child = frame.func.children[i as usize].clone();
                // Capture the cells the child's descriptors name.
                let upvalues: Vec<Gc<VarBox>> = child
                    .captures
                    .iter()
                    .map(|c| match c {
                        Capture::Local(slot) => frame.boxes[*slot as usize].clone(),
                        Capture::Upvalue(slot) => frame.closure.upvalues[*slot as usize].clone(),
                    })
                    .collect();
                // An arrow closes over the enclosing `this` and `new.target`.
                let (captured_this, captured_new_target) = if child.is_arrow {
                    (Some(frame.this.clone()), Some(frame.new_target.clone()))
                } else {
                    (None, None)
                };
                let is_arrow = child.is_arrow;
                let enclosing_with = frame.with_scopes.clone();
                let enclosing_derived_this = is_arrow.then(|| frame.derived_this.clone()).flatten();
                let f = self.make_closure_with(child, upvalues, captured_this, captured_new_target);
                // A function written inside a `with` keeps that scope chain,
                // and an arrow inside a derived constructor keeps its `this`.
                if !enclosing_with.is_empty() || enclosing_derived_this.is_some() {
                    if let ObjectData::Function(FunctionData::Script { closure, .. }) =
                        &mut f.borrow_mut().data
                    {
                        if let Some(c) = Ptr::get_mut(closure) {
                            c.with_scopes = enclosing_with;
                            c.captured_derived_this = enclosing_derived_this;
                        }
                    }
                }
                // An arrow also inherits the home object, so `super` inside one
                // resolves against the enclosing method's.
                if is_arrow {
                    if let Some(home) = &frame.closure.home_object {
                        if let ObjectData::Function(FunctionData::Script { closure, .. }) =
                            &mut f.borrow_mut().data
                        {
                            if let Some(c) = Ptr::get_mut(closure) {
                                c.home_object = Some(home.clone());
                            }
                        }
                    }
                }
                frame.push(Value::Object(f));
            }

            Instr::SetFunctionName(i) => {
                let name = self.const_string(frame, i)?;
                let v = frame.peek();
                if let Value::Object(o) = &v {
                    let is_anonymous =
                        match o.borrow().get_own(&PropKey::Str(self.names.name.clone())) {
                            Some(p) => matches!(p.as_data(), Some(Value::Str(s)) if s.is_empty()),
                            None => false,
                        };
                    if is_anonymous {
                        self.define_own(
                            o,
                            PropKey::Str(self.names.name.clone()),
                            Property::data(Value::Str(name), PropFlags::CONFIGURABLE),
                        );
                    }
                }
            }
            // ---- exceptions ---------------------------------------------------
            Instr::Throw => {
                let v = frame.pop();
                return Err(v);
            }
            Instr::PushCatch(target) => {
                frame.handlers.push(Handler {
                    target,
                    stack_depth: frame.stack.len(),
                    is_finally: false,
                });
            }
            Instr::PushFinally(target) => {
                frame.handlers.push(Handler {
                    target,
                    stack_depth: frame.stack.len(),
                    is_finally: true,
                });
            }
            Instr::PopCatch => {
                frame.handlers.pop();
            }
            Instr::ThrowReference(i) => {
                let message = self.const_string(frame, i)?;
                let text = message.to_string_lossy();
                return Err(self.reference_error(&text));
            }
            Instr::ThrowConstAssign(i) => {
                frame.pop();
                let name = frame.func.constants[i as usize].clone();
                let text = self.to_rust_string(&name)?;
                return self.throw_type(&format!("cannot assign to the constant '{text}'"));
            }
            Instr::DefineEvalVar(i) => {
                // The key was worked out when this instruction was compiled;
                // rebuilding it would scan the name and take a reference to it
                // for nothing.
                let key = self.const_key(frame, i)?;
                let target = frame.eval_vars.clone();
                match target {
                    Some(scope) => {
                        if !scope.borrow().has_own(&key) {
                            self.define_own(
                                &scope,
                                key,
                                Property::data(Value::Undefined, PropFlags::C_W_E),
                            );
                        }
                    }
                    None => {
                        let name = self.const_string(frame, i)?;
                        if self.has_global_lexical(&name) {
                            return self.throw_syntax(&format!(
                                "redeclaration of '{}'",
                                name.to_string_lossy()
                            ));
                        }
                        let g = self.global();
                        if !self.has_property(&g, &key)? {
                            self.define_own(
                                &g,
                                key,
                                Property::data(Value::Undefined, PropFlags::C_W_E),
                            );
                        }
                    }
                }
            }
            Instr::DisposeEnter => {
                frame.dispose_scopes.push(Vec::new());
            }
            Instr::DisposeAdd(is_async) => {
                let resource = frame.peek();
                // `null` and `undefined` are allowed and register nothing, so
                // that an optional resource needs no guard at the use site.
                if !resource.is_nullish() {
                    let method = self.dispose_method(&resource, is_async)?;
                    if let Some(scope) = frame.dispose_scopes.last_mut() {
                        scope.push(DisposableResource { resource, method });
                    }
                }
            }
            Instr::DisposeExit => {
                let scope = frame.dispose_scopes.pop().unwrap_or_default();
                // Every disposer runs, innermost first; if more than one
                // throws, the errors chain rather than the first one winning.
                let mut pending: Option<Value> = None;
                for r in scope.into_iter().rev() {
                    match self.call(r.method, r.resource, &[]) {
                        Ok(_) => {}
                        Err(e) => {
                            pending = Some(match pending.take() {
                                Some(previous) => self.new_suppressed_error(e, previous),
                                None => e,
                            });
                        }
                    }
                }
                if let Some(e) = pending {
                    return Err(e);
                }
            }
            Instr::DisposeNext(target) => {
                let next = frame
                    .dispose_scopes
                    .last_mut()
                    .and_then(|scope| scope.pop());
                match next {
                    Some(r) => {
                        self.pending_call = Some(CallRequest {
                            callee: r.method,
                            this: r.resource,
                            args: Vec::new(),
                            new_target: Value::Undefined,
                            construct: false,
                            push_result: true,
                            bind_this: false,
                        });
                        return Ok(Flow::Call);
                    }
                    None => {
                        frame.dispose_scopes.pop();
                        frame.pc = target as usize;
                    }
                }
            }
            Instr::FinallyEnd => {
                // Resume whatever the `finally` interrupted.
                match core::mem::replace(&mut frame.pending, Pending::None) {
                    Pending::Throw(v) => return Err(v),
                    Pending::Return(v) => return Ok(Flow::Return(v)),
                    Pending::None => {}
                }
            }
            other => {
                unreachable!("instruction {other:?} is not in this group")
            }
        }
        Ok(Flow::Next)
    }

    /// Iteration and the remaining miscellaneous instructions.
    ///
    /// Split out of [`Context::step`] so that each group of instructions gets
    /// its own stack frame. A single `match` over every opcode makes an
    /// unoptimised build reserve slots for every arm at once, which multiplies
    /// the native stack each interpreted call consumes.
    #[inline(never)]
    fn step_iter(&mut self, frame: &mut Frame, instr: Instr) -> JsResult<Flow> {
        match instr {
            // ---- iteration ------------------------------------------------------
            Instr::ForInStart => {
                let obj = frame.pop();
                let keys = self.for_in_keys(&obj)?;
                frame.iterators.push(IterState::ForIn { keys, index: 0 });
                // The handle is the iterator's index in the frame's table.
                frame.push(Value::Int((frame.iterators.len() - 1) as i32));
            }
            Instr::ForInNext(done) => {
                let handle = frame.peek();
                let Value::Int(h) = handle else {
                    return self.throw_type("corrupt for-in state");
                };
                let IterState::ForIn { keys, index } = &mut frame.iterators[h as usize] else {
                    return self.throw_type("corrupt for-in state");
                };
                if *index >= keys.len() {
                    frame.pc = done as usize;
                } else {
                    let k = keys[*index].clone();
                    *index += 1;
                    frame.push(k);
                }
            }
            Instr::IterStart => {
                let iterable = frame.pop();
                let state = self.make_iterator(&iterable)?;
                frame.iterators.push(state);
                frame.push(Value::Int((frame.iterators.len() - 1) as i32));
            }
            Instr::IterStartAsync => {
                let iterable = frame.pop();
                let state = self.make_async_iterator(&iterable)?;
                frame.iterators.push(state);
                frame.push(Value::Int((frame.iterators.len() - 1) as i32));
            }
            Instr::IterNextRaw => {
                let handle = frame.peek();
                let Value::Int(h) = handle else {
                    return self.throw_type("corrupt iterator state");
                };
                let step = match &frame.iterators[h as usize] {
                    IterState::Iterator {
                        iterator,
                        next,
                        is_async: true,
                        ..
                    } => Some((next.clone(), iterator.clone())),
                    _ => None,
                };
                match step {
                    // A genuine async iterator hands back a promise for the
                    // whole result object.
                    Some((next, iterator)) => {
                        let r = self.call(next, iterator, &[])?;
                        frame.push(r);
                    }
                    // A synchronous source is stepped here and only its value
                    // is awaited, which is what wrapping one gives.
                    None => {
                        let v = self.iterator_next(frame, h as usize)?;
                        match v {
                            Some(v) => frame.push(v),
                            None => {
                                if let Some(IterState::Iterator { done, .. }) =
                                    frame.iterators.get_mut(h as usize)
                                {
                                    *done = true;
                                }
                                frame.sync_iter_done = true;
                                frame.push(Value::Undefined);
                            }
                        }
                    }
                }
            }
            Instr::IterUnpack(done_label) => {
                let awaited = frame.pop();
                let handle = frame.peek();
                let Value::Int(h) = handle else {
                    return self.throw_type("corrupt iterator state");
                };
                let is_async = matches!(
                    frame.iterators.get(h as usize),
                    Some(IterState::Iterator { is_async: true, .. })
                );
                if !is_async {
                    // The awaited value is the element itself; the end of the
                    // sequence was recorded when `next` ran dry.
                    if core::mem::take(&mut frame.sync_iter_done) {
                        frame.pc = done_label as usize;
                    } else {
                        frame.push(awaited);
                    }
                    return Ok(Flow::Next);
                }
                if !awaited.is_object() {
                    return self.throw_type("the iterator result is not an object");
                }
                let done = self.get_property(&awaited, &PropKey::Str(self.names.done.clone()))?;
                if done.to_boolean() {
                    // Mark it exhausted so leaving the loop does not call
                    // `return` on an iterator that already finished.
                    if let Some(IterState::Iterator { done, .. }) =
                        frame.iterators.get_mut(h as usize)
                    {
                        *done = true;
                    }
                    frame.pc = done_label as usize;
                } else {
                    let value =
                        self.get_property(&awaited, &PropKey::Str(self.names.value.clone()))?;
                    frame.push(value);
                }
            }
            Instr::IterNext(done) => {
                let handle = frame.peek();
                let Value::Int(h) = handle else {
                    return self.throw_type("corrupt iterator state");
                };
                match self.iterator_next(frame, h as usize)? {
                    Some(v) => frame.push(v),
                    None => frame.pc = done as usize,
                }
            }
            Instr::IterDelegate(done) => {
                let sent = frame.pop();
                let handle = frame.peek();
                let Value::Int(h) = handle else {
                    return self.throw_type("corrupt iterator state");
                };
                let step = match &frame.iterators[h as usize] {
                    IterState::Iterator { iterator, next, .. } => {
                        Some((next.clone(), iterator.clone()))
                    }
                    _ => None,
                };
                match step {
                    Some((next, iterator)) => {
                        let r = self.call(next, iterator, &[sent])?;
                        if !r.is_object() {
                            return self.throw_type("the iterator result is not an object");
                        }
                        let finished =
                            self.get_property(&r, &PropKey::Str(self.names.done.clone()))?;
                        let value =
                            self.get_property(&r, &PropKey::Str(self.names.value.clone()))?;
                        frame.push(value);
                        if finished.to_boolean() {
                            frame.pc = done as usize;
                        }
                    }
                    // A fast path over an array or string ignores the sent
                    // value and returns `undefined` when it runs out.
                    None => match self.iterator_next(frame, h as usize)? {
                        Some(v) => frame.push(v),
                        None => {
                            frame.push(Value::Undefined);
                            frame.pc = done as usize;
                        }
                    },
                }
            }
            Instr::IterRest => {
                let handle = frame.peek();
                let Value::Int(h) = handle else {
                    return self.throw_type("corrupt iterator state");
                };
                let mut rest = Vec::new();
                while let Some(v) = self.iterator_next(frame, h as usize)? {
                    rest.push(v);
                }
                let a = self.new_array_from(rest);
                frame.push(Value::Object(a));
            }
            Instr::IterCloseAwait => {
                let handle = frame.pop();
                let mut result = Value::Undefined;
                if let Value::Int(h) = handle {
                    let pending = match frame.iterators.get(h as usize) {
                        Some(IterState::Iterator {
                            iterator,
                            done: false,
                            ..
                        }) => Some(iterator.clone()),
                        _ => None,
                    };
                    if let Some(iterator) = pending {
                        let key = PropKey::Str(self.names.r#return.clone());
                        let f = self.get_property(&iterator, &key)?;
                        if self.is_callable(&f) {
                            result = self.call(f, iterator, &[])?;
                        }
                    }
                }
                frame.push(result);
            }
            Instr::IterClose => {
                // Leaving a loop before the iterator is exhausted gives it a
                // chance to clean up, which is what `return` is for.
                let handle = frame.pop();
                if let Value::Int(h) = handle {
                    let pending = match frame.iterators.get(h as usize) {
                        Some(IterState::Iterator {
                            iterator,
                            done: false,
                            ..
                        }) => Some(iterator.clone()),
                        _ => None,
                    };
                    if let Some(iterator) = pending {
                        let key = PropKey::Str(self.names.r#return.clone());
                        let f = self.get_property(&iterator, &key)?;
                        if self.is_callable(&f) {
                            // A `return` that throws is reported, but one that
                            // yields a non-object is simply ignored.
                            self.call(f, iterator, &[])?;
                        }
                    }
                }
            }

            // ---- miscellaneous ------------------------------------------
            Instr::Yield => {
                let v = frame.pop();
                return Ok(Flow::Yield(v));
            }
            Instr::Await => {
                let v = frame.pop();
                return Ok(Flow::Await(v));
            }
            Instr::PushWithScope => {
                let v = frame.pop();
                let o = self.to_object(&v)?;
                frame.with_scopes.push(Value::Object(o));
            }
            Instr::PopWithScope => {
                frame.with_scopes.pop();
            }
            Instr::GetWithBinding(i) => {
                // The key was worked out when this instruction was compiled;
                // rebuilding it would scan the name and take a reference to it
                // for nothing.
                let name = self.const_string(frame, i)?;
                let key = self.const_key(frame, i)?;
                // The innermost `with` object that has the name wins.
                let mut found = None;
                for scope in frame.with_scopes.iter().rev() {
                    if let Value::Object(o) = scope {
                        if self.has_property(o, &key)? && !self.is_unscopable(o, &key)? {
                            found = Some(scope.clone());
                            break;
                        }
                    }
                }
                match found {
                    Some(scope) => {
                        let v = self.get_property(&scope, &key)?;
                        frame.push(v);
                    }
                    None => {
                        // Fall back to the global lookup, dead zone and all.
                        if let Some(v) = self.get_global_lexical(&name) {
                            let v = v.clone();
                            if v.is_uninitialized() {
                                return Err(self.reference_error(
                                    "cannot access a binding before it is initialised",
                                ));
                            }
                            frame.push(v);
                        } else {
                            let g = self.global();
                            if !self.has_property(&g, &key)? {
                                return Err(self.reference_error(&format!(
                                    "{} is not defined",
                                    name.to_string_lossy()
                                )));
                            }
                            let v =
                                self.get_object_property(&g, &key, &Value::Object(g.clone()))?;
                            frame.push(v);
                        }
                    }
                }
            }
            Instr::SetWithBinding(i) => {
                // The key was worked out when this instruction was compiled;
                // rebuilding it would scan the name and take a reference to it
                // for nothing.
                let name = self.const_string(frame, i)?;
                let key = self.const_key(frame, i)?;
                let v = frame.pop();
                let mut target = None;
                for scope in frame.with_scopes.iter().rev() {
                    if let Value::Object(o) = scope {
                        if self.has_property(o, &key)? && !self.is_unscopable(o, &key)? {
                            target = Some(scope.clone());
                            break;
                        }
                    }
                }
                let strict = frame.func.is_strict;
                match target {
                    Some(scope) => self.set_property(&scope, &key, v, strict)?,
                    None => {
                        if self.has_global_lexical(&name) {
                            self.set_global_lexical(&name, v)?;
                        } else {
                            let g = self.global();
                            // Strict code may not create a global by
                            // assignment, whatever scope chain the store
                            // walked to get here.
                            if strict && !self.has_property(&g, &key)? {
                                return Err(self.reference_error(&format!(
                                    "{} is not defined",
                                    name.to_string_lossy()
                                )));
                            }
                            self.set_property(&Value::Object(g), &key, v, strict)?;
                        }
                    }
                }
            }
            Instr::HasWithBinding(i) => {
                // The key was worked out when this instruction was compiled;
                // rebuilding it would scan the name and take a reference to it
                // for nothing.
                let key = self.const_key(frame, i)?;
                let mut found = Value::Undefined;
                for scope in frame.with_scopes.iter().rev() {
                    if let Value::Object(o) = scope {
                        if self.has_property(o, &key)? && !self.is_unscopable(o, &key)? {
                            found = scope.clone();
                            break;
                        }
                    }
                }
                frame.push(found);
            }
            Instr::ImportCall => {
                let options = frame.pop();
                let specifier = frame.pop();
                let mut text = self.to_rust_string(&specifier)?;
                // `import(spec, { with: { type } })` names the same module a
                // static `with { type }` clause would.
                if options.is_object() {
                    let key = PropKey::from_string(&self.intern("with"));
                    let with = self.get_property(&options, &key)?;
                    if with.is_object() {
                        let key = PropKey::from_string(&self.intern("type"));
                        let ty = self.get_property(&with, &key)?;
                        if !ty.is_undefined() {
                            let ty = self.to_rust_string(&ty)?;
                            text.push(crate::module::ATTRIBUTE_SEPARATOR);
                            text.push_str(&ty);
                        }
                    }
                }
                // Dynamic import always yields a promise, so a failure to
                // resolve rejects rather than throwing at the call site.
                let promise = self.new_promise();
                // A module that was never statically imported is fetched now,
                // if the host gave us a loader.
                if self.lookup_module(&text).is_none() {
                    if let Some(mut loader) = self.module_loader.take() {
                        let base = frame
                            .func
                            .filename
                            .as_ref()
                            .map(|f| f.to_string_lossy())
                            .unwrap_or_default();
                        let (spec, ty) = crate::module::split_module_key(&text);
                        let resolved = loader.resolve(&base, spec).unwrap_or(spec.to_string());
                        let resolved = match ty {
                            Some(t) => {
                                format!("{resolved}{}{t}", crate::module::ATTRIBUTE_SEPARATOR)
                            }
                            None => resolved,
                        };
                        let r = self
                            .load_module(&resolved, loader.as_mut())
                            .and_then(|m| self.load_module_deps(&m, loader.as_mut()));
                        self.module_loader = Some(loader);
                        match r {
                            Ok(m) => {
                                let done = self
                                    .link_module(&m)
                                    .and_then(|_| self.evaluate_module(&m))
                                    .and_then(|_| self.module_namespace(&m));
                                match done {
                                    Ok(ns) => {
                                        let (resolve, _) =
                                            self.promise_resolving_functions(&promise);
                                        self.call(resolve, Value::Undefined, &[Value::Object(ns)])?;
                                    }
                                    Err(e) => self.settle_promise(&promise, e, true),
                                }
                            }
                            Err(e) => self.settle_promise(&promise, e, true),
                        }
                        frame.push(Value::Object(promise));
                        return Ok(Flow::Next);
                    }
                }
                match self.lookup_module(&text) {
                    Some(m) => {
                        let r = self
                            .link_module(&m)
                            .and_then(|_| self.evaluate_module(&m))
                            .and_then(|_| self.module_namespace(&m));
                        match r {
                            Ok(ns) => {
                                let (resolve, _) = self.promise_resolving_functions(&promise);
                                self.call(resolve, Value::Undefined, &[Value::Object(ns)])?;
                            }
                            Err(e) => self.settle_promise(&promise, e, true),
                        }
                    }
                    None => {
                        let e = self.make_error(
                            crate::context::ErrorKind::Reference,
                            &format!("module '{text}' was not loaded"),
                        );
                        self.settle_promise(&promise, e, true);
                    }
                }
                frame.push(Value::Object(promise));
            }
            Instr::This => {
                if let Some(cell) = &frame.derived_this {
                    if cell.borrow().value.is_uninitialized() {
                        return Err(self.reference_error("this is not initialized"));
                    }
                }
                frame.push(frame.this.clone())
            }
            Instr::Callee => frame.push(frame.callee.clone()),
            Instr::NewTarget => frame.push(frame.new_target.clone()),
            Instr::Arguments => {
                let args = frame.args.clone();
                let callee = frame.callee.clone();
                let strict = frame.func.is_strict;
                // Only the arguments that were passed, and that a parameter
                // was bound to, share a cell with one.
                let mapped: Vec<Option<Gc<VarBox>>> = frame
                    .func
                    .mapped_args
                    .iter()
                    .take(args.len())
                    .map(|slot| frame.boxes.get(*slot as usize).cloned())
                    .collect();
                let a = self.new_arguments(&args, callee, strict, mapped);
                frame.push(Value::Object(a));
            }
            other => {
                unreachable!("instruction {other:?} is not in this group")
            }
        }
        Ok(Flow::Next)
    }

    /// The string constant at `index` in the running function's pool.
    /// The property key a constant names.
    ///
    /// Worked out once when the function was compiled, so this is a lookup
    /// rather than a fresh key. A constant that is not a string -- which the
    /// compiler does not emit for these instructions, but which a
    /// hand-assembled function could -- falls back to converting it.
    #[inline]
    /// One step of `++` or `--` on an already numeric value.
    fn step_value(&mut self, a: &Value, up: bool) -> Value {
        match a {
            // `++` on a BigInt stays in BigInt arithmetic; mixing in a plain
            // `1` would be a TypeError.
            Value::BigInt(b) => {
                let one = crate::num::bigint::BigInt::from_i64(1);
                Value::bigint(if up {
                    crate::num::bigint::BigInt::add(b, &one)
                } else {
                    crate::num::bigint::BigInt::sub(b, &one)
                })
            }
            _ => {
                let n = a.as_f64().unwrap_or(f64::NAN);
                Value::number(if up { n + 1.0 } else { n - 1.0 })
            }
        }
    }

    /// Apply a binary operator, for the fused forms that carry which one.
    fn binop(&mut self, op: BinKind, a: &Value, b: &Value) -> JsResult<Value> {
        use crate::ops::{ArithOp, BitOp};
        match op {
            BinKind::Add => self.op_add(a, b),
            BinKind::Sub => self.op_arith(ArithOp::Sub, a, b),
            BinKind::Mul => self.op_arith(ArithOp::Mul, a, b),
            BinKind::Div => self.op_arith(ArithOp::Div, a, b),
            BinKind::Mod => self.op_arith(ArithOp::Mod, a, b),
            BinKind::Pow => self.op_arith(ArithOp::Pow, a, b),
            BinKind::BitAnd => self.op_bitwise(BitOp::And, a, b),
            BinKind::BitOr => self.op_bitwise(BitOp::Or, a, b),
            BinKind::BitXor => self.op_bitwise(BitOp::Xor, a, b),
            BinKind::Shl => self.op_bitwise(BitOp::Shl, a, b),
            BinKind::Shr => self.op_bitwise(BitOp::Shr, a, b),
            BinKind::UShr => self.op_bitwise(BitOp::UShr, a, b),
        }
    }

    /// Whether the comparison holds, for the fused compare-and-branch.
    fn compare_op(&mut self, op: CmpOp, a: &Value, b: &Value) -> JsResult<bool> {
        use core::cmp::Ordering;
        // Two integers is what a loop condition almost always compares, and it
        // needs none of the conversion machinery below.
        if let (Value::Int(x), Value::Int(y)) = (a, b) {
            return Ok(match op {
                CmpOp::Lt => x < y,
                CmpOp::Le => x <= y,
                CmpOp::Gt => x > y,
                CmpOp::Ge => x >= y,
                CmpOp::Eq | CmpOp::StrictEq => x == y,
                CmpOp::Ne | CmpOp::StrictNe => x != y,
            });
        }
        Ok(match op {
            CmpOp::Eq => self.loose_equals(a, b)?,
            CmpOp::Ne => !self.loose_equals(a, b)?,
            CmpOp::StrictEq => Value::strict_equals(a, b),
            CmpOp::StrictNe => !Value::strict_equals(a, b),
            _ => match (op, self.compare(a, b)?) {
                (_, None) => false,
                (CmpOp::Lt, Some(o)) => o == Ordering::Less,
                (CmpOp::Le, Some(o)) => o != Ordering::Greater,
                (CmpOp::Gt, Some(o)) => o == Ordering::Greater,
                (CmpOp::Ge, Some(o)) => o != Ordering::Less,
                _ => unreachable!("handled above"),
            },
        })
    }

    fn const_key(
        &mut self,
        frame: &Frame,
        index: crate::bytecode::ConstIndex,
    ) -> JsResult<PropKey> {
        if let Some(key) = frame.func.key_at(index) {
            return Ok(key.clone());
        }
        let name = self.const_string(frame, index)?;
        Ok(PropKey::from_string(&name))
    }

    fn const_string(
        &mut self,
        frame: &Frame,
        index: crate::bytecode::ConstIndex,
    ) -> JsResult<crate::string::JsStr> {
        match &frame.func.constants[index as usize] {
            Value::Str(s) => Ok(s.clone()),
            other => {
                let v = other.clone();
                self.to_js_string(&v)
            }
        }
    }

    /// Pop `n` arguments, preserving their order.
    /// Keep an argument vector for the next call that needs one.
    fn recycle_args(&mut self, mut args: Vec<Value>) {
        if self.spare_args.len() < MAX_SPARE_FRAMES {
            args.clear();
            self.spare_args.push(args);
        }
    }

    fn take_args(&mut self, frame: &mut Frame, n: usize) -> Vec<Value> {
        let at = frame.stack.len() - n;
        let mut args = self
            .spare_args
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(8));
        args.extend(frame.stack.drain(at..));
        args
    }

    /// Merge a getter or setter into an existing accessor, so that a `get` and a
    /// `set` for the same key form one property.
    fn merge_accessor(&mut self, obj: &Gc<JsObject>, key: PropKey, f: Value, is_getter: bool) {
        // An accessor is named "get x" or "set x", which is what a stack trace
        // and `Function.prototype.name` report.
        self.name_accessor(&f, &key, is_getter);
        let existing = obj.borrow().get_own(&key);
        let (mut get, mut set) = match existing {
            Some(Property {
                value: PropValue::Accessor(a),
                ..
            }) => (a.get, a.set),
            _ => (None, None),
        };
        if is_getter {
            get = Some(f);
        } else {
            set = Some(f);
        }
        self.define_own(
            obj,
            key,
            Property::accessor(
                get,
                set,
                PropFlags::CONFIGURABLE.union(PropFlags::ENUMERABLE),
            ),
        );
    }

    /// Give an accessor function the "get x"/"set x" name the specification
    /// requires, unless it already has one.
    pub(crate) fn name_accessor(&mut self, f: &Value, key: &PropKey, is_getter: bool) {
        let Value::Object(o) = f else { return };
        if !self.is_callable(f) {
            return;
        }
        let name_key = PropKey::Str(self.names.name.clone());
        let current = o
            .borrow()
            .get_own(&name_key)
            .and_then(|p| p.as_data().cloned());
        if matches!(&current, Some(Value::Str(s)) if !s.is_empty()) {
            return;
        }
        let prefix = if is_getter { "get " } else { "set " };
        let text = format!("{prefix}{}", self.key_display(key));
        let name = self.intern(&text);
        self.define_own(
            o,
            name_key,
            Property::data(Value::Str(name), PropFlags::CONFIGURABLE),
        );
    }

    /// How a property key reads inside a function name.
    fn key_display(&self, key: &PropKey) -> String {
        match key {
            PropKey::Index(i) => i.to_string(),
            PropKey::Str(s) => s.to_string_lossy(),
            PropKey::Sym(s) => match &s.description {
                Some(d) => format!("[{}]", d.to_string_lossy()),
                None => String::new(),
            },
        }
    }

    /// Whether `Symbol.unscopables` hides a name from a `with` scope.
    fn is_unscopable(&mut self, obj: &Gc<JsObject>, key: &PropKey) -> JsResult<bool> {
        let sym = self
            .well_known
            .get(crate::names::WellKnownSymbol::Unscopables)
            .clone();
        let table =
            self.get_object_property(obj, &PropKey::Sym(sym), &Value::Object(obj.clone()))?;
        if !table.is_object() {
            return Ok(false);
        }
        let v = self.get_property(&table, key)?;
        Ok(v.to_boolean())
    }

    /// Link a freshly built class: constructor to prototype, prototype to the
    /// superclass's prototype, and constructor to the superclass.
    fn define_class(&mut self, ctor: &Value, superclass: &Value) -> JsResult<()> {
        let Value::Object(ctor_obj) = ctor else {
            return self.throw_type("a class constructor must be a function");
        };
        // The constructor's `prototype` was created by `make_closure`.
        let prototype = self.get_property(ctor, &PropKey::Str(self.names.prototype.clone()))?;
        let Value::Object(prototype) = prototype else {
            return self.throw_type("a class constructor must have a prototype");
        };

        if !superclass.is_undefined() {
            if superclass.is_null() {
                // `class C extends null` gives a prototype with no parent.
                prototype.borrow_mut().set_proto(None);
            } else {
                if !self.is_constructor(superclass) {
                    return self.throw_type("a class can only extend a constructor or null");
                }
                let parent_proto =
                    self.get_property(superclass, &PropKey::Str(self.names.prototype.clone()))?;
                let parent_proto = match parent_proto {
                    Value::Object(p) => Some(p),
                    Value::Null => None,
                    _ => {
                        return self
                            .throw_type("the superclass prototype must be an object or null")
                    }
                };
                prototype.borrow_mut().set_proto(parent_proto);
                // Static members are inherited through the constructor chain.
                if let Value::Object(sc) = superclass {
                    ctor_obj.borrow_mut().set_proto(Some(sc.clone()));
                }
            }
        }

        // A class constructor may not be called without `new`.
        self.set_ctor_kind(ctor_obj, CtorKind::ClassConstructor);
        // Its `prototype` is neither writable nor configurable.
        self.define_own(
            ctor_obj,
            PropKey::Str(self.names.prototype.clone()),
            Property::data(Value::Object(prototype), PropFlags::NONE),
        );
        Ok(())
    }

    /// The object `super.x` reads from: the home object's prototype.
    fn super_base(&mut self, frame: &Frame) -> JsResult<Option<Gc<JsObject>>> {
        let Some(home) = &frame.closure.home_object else {
            return self.throw_type("'super' used outside a method");
        };
        Ok(home.borrow().proto().cloned())
    }

    /// Merge a class getter or setter, which unlike an object-literal accessor
    /// is not enumerable.
    fn merge_class_accessor(
        &mut self,
        obj: &Gc<JsObject>,
        key: PropKey,
        f: Value,
        is_getter: bool,
    ) {
        self.name_accessor(&f, &key, is_getter);
        let existing = obj.borrow().get_own(&key);
        let (mut get, mut set) = match existing {
            Some(Property {
                value: PropValue::Accessor(a),
                ..
            }) => (a.get, a.set),
            _ => (None, None),
        };
        if is_getter {
            get = Some(f);
        } else {
            set = Some(f);
        }
        self.define_own(
            obj,
            key,
            Property::accessor(get, set, PropFlags::CONFIGURABLE),
        );
    }

    /// The keys a `for...in` enumerates: own and inherited enumerable string
    /// keys, each seen once.
    fn for_in_keys(&mut self, v: &Value) -> JsResult<Vec<Value>> {
        if v.is_nullish() {
            // `for (x in null)` iterates zero times rather than throwing.
            return Ok(Vec::new());
        }
        let obj = self.to_object(v)?;
        let mut out = Vec::new();
        let mut seen = crate::sys::HashSet::new();
        let mut current = Some(obj);
        while let Some(o) = current {
            let keys = self.own_property_keys(&o)?;
            for k in keys {
                if k.is_symbol() {
                    continue;
                }
                let text = match k.to_js_string() {
                    Some(s) => s,
                    None => continue,
                };
                let id = text.to_string_lossy();
                if !seen.insert(id) {
                    continue;
                }
                let enumerable = self
                    .get_own_property(&o, &k)?
                    .is_some_and(|p| p.flags.enumerable());
                if enumerable {
                    out.push(Value::Str(text));
                }
            }
            current = self.get_prototype_of(&o)?;
        }
        Ok(out)
    }

    /// Set up iteration over `iterable`.
    fn make_iterator(&mut self, iterable: &Value) -> JsResult<IterState> {
        // A plain dense array with an untouched iterator is walked directly.
        if let Value::Object(o) = iterable {
            let fast = {
                let b = o.borrow();
                match b.array() {
                    Some(a) if a.dense && b.class == ClassId::Array => Some(a.elements.clone()),
                    _ => None,
                }
            };
            if let Some(values) = fast {
                return Ok(IterState::ArrayFast { values, index: 0 });
            }
        }
        // A string iterates by code point.
        if let Value::Str(s) = iterable {
            let mut values = Vec::new();
            let mut i = 0;
            while let Some((cp, width)) = s.code_point_at(i) {
                let _ = cp;
                values.push(Value::Str(JsString::substring(s, i, i + width)));
                i += width;
            }
            return Ok(IterState::ArrayFast { values, index: 0 });
        }

        let sym = self
            .well_known
            .get(crate::names::WellKnownSymbol::Iterator)
            .clone();
        let method = self.get_property(iterable, &PropKey::Sym(sym))?;
        if !self.is_callable(&method) {
            return self.throw_type("value is not iterable");
        }
        let iterator = self.call(method, iterable.clone(), &[])?;
        let next = self.get_property(&iterator, &PropKey::Str(self.names.next.clone()))?;
        Ok(IterState::Iterator {
            iterator,
            next,
            done: false,
            is_async: false,
        })
    }

    /// The iterator a `for await` draws from: an asynchronous one where the
    /// value has one, and otherwise the synchronous protocol, whose results are
    /// awaited individually.
    fn make_async_iterator(&mut self, iterable: &Value) -> JsResult<IterState> {
        let sym = self
            .well_known
            .get(crate::names::WellKnownSymbol::AsyncIterator)
            .clone();
        let method = self.get_property(iterable, &PropKey::Sym(sym))?;
        if self.is_callable(&method) {
            let iterator = self.call(method, iterable.clone(), &[])?;
            if !iterator.is_object() {
                return self.throw_type("the async iterator is not an object");
            }
            let next = self.get_property(&iterator, &PropKey::Str(self.names.next.clone()))?;
            return Ok(IterState::Iterator {
                iterator,
                next,
                done: false,
                is_async: true,
            });
        }
        self.make_iterator(iterable)
    }

    /// Advance an iterator, returning `None` when it is done.
    fn iterator_next(&mut self, frame: &mut Frame, handle: usize) -> JsResult<Option<Value>> {
        // Read out what is needed, then release the borrow so a `next` call can
        // re-enter the VM.
        enum Step {
            Value(Value),
            Done,
            Call(Value, Value),
        }
        let step = match &mut frame.iterators[handle] {
            IterState::ForIn { keys, index } => {
                if *index >= keys.len() {
                    Step::Done
                } else {
                    let v = keys[*index].clone();
                    *index += 1;
                    Step::Value(v)
                }
            }
            IterState::ArrayFast { values, index } => {
                if *index >= values.len() {
                    Step::Done
                } else {
                    let v = values[*index].clone();
                    *index += 1;
                    Step::Value(v)
                }
            }
            IterState::Iterator { iterator, next, .. } => {
                Step::Call(next.clone(), iterator.clone())
            }
        };

        match step {
            Step::Value(v) => Ok(Some(v)),
            Step::Done => Ok(None),
            Step::Call(next, iterator) => {
                let result = self.call(next, iterator, &[])?;
                if !result.is_object() {
                    return self.throw_type("an iterator result must be an object");
                }
                let done = self.get_property(&result, &PropKey::Str(self.names.done.clone()))?;
                if done.to_boolean() {
                    // Exhausting the iterator means `return` must not be called
                    // when the loop is left.
                    if let IterState::Iterator { done, .. } = &mut frame.iterators[handle] {
                        *done = true;
                    }
                    return Ok(None);
                }
                let value = self.get_property(&result, &PropKey::Str(self.names.value.clone()))?;
                Ok(Some(value))
            }
        }
    }

    /// Drain an iterable into a vector, as spread and `Array.from` need.
    pub fn iterate_to_vec(&mut self, iterable: &Value) -> JsResult<Vec<Value>> {
        let mut state = self.make_iterator(iterable)?;
        let mut out = Vec::new();
        loop {
            let step = match &mut state {
                IterState::ForIn { keys, index }
                | IterState::ArrayFast {
                    values: keys,
                    index,
                } => {
                    if *index >= keys.len() {
                        None
                    } else {
                        let v = keys[*index].clone();
                        *index += 1;
                        Some(v)
                    }
                }
                IterState::Iterator { iterator, next, .. } => {
                    let result = self.call(next.clone(), iterator.clone(), &[])?;
                    if !result.is_object() {
                        return self.throw_type("an iterator result must be an object");
                    }
                    let done =
                        self.get_property(&result, &PropKey::Str(self.names.done.clone()))?;
                    if done.to_boolean() {
                        None
                    } else {
                        Some(self.get_property(&result, &PropKey::Str(self.names.value.clone()))?)
                    }
                }
            };
            match step {
                Some(v) => out.push(v),
                None => return Ok(out),
            }
        }
    }

    /// The elements of a dense array, for the spread-call paths.
    fn array_to_vec(&mut self, v: &Value) -> Vec<Value> {
        match v {
            Value::Object(o) => o
                .borrow()
                .array()
                .map(|a| a.elements.clone())
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// Copy every own enumerable property of `source` onto `target`, which is
    /// what object spread and `Object.assign` do.
    pub fn copy_own_enumerable(&mut self, source: &Value, target: &Gc<JsObject>) -> JsResult<()> {
        self.copy_own_enumerable_except(source, target, &[])
    }

    /// The same, leaving out the keys a destructuring has already taken.
    pub fn copy_own_enumerable_except(
        &mut self,
        source: &Value,
        target: &Gc<JsObject>,
        excluded: &[PropKey],
    ) -> JsResult<()> {
        if source.is_nullish() {
            // Spreading `null` or `undefined` contributes nothing.
            return Ok(());
        }
        let obj = self.to_object(source)?;
        let keys = self.own_property_keys(&obj)?;
        for k in keys {
            if excluded.contains(&k) {
                continue;
            }
            let enumerable = self
                .get_own_property(&obj, &k)?
                .is_some_and(|p| p.flags.enumerable());
            if !enumerable {
                continue;
            }
            let v = self.get_object_property(&obj, &k, source)?;
            self.define_own(target, k, Property::data(v, PropFlags::C_W_E));
        }
        Ok(())
    }
}

/// The value a finished frame produces.
///
/// A constructor whose body returns a non-object yields the object that was
/// created for it instead, which is what makes `function F() { return 1; }`
/// still produce an instance.
/// How many finished frames to keep. Deep recursion is what fills the pool,
/// and past a point the memory is better given back.
const MAX_SPARE_FRAMES: usize = 64;

/// How deep a call stack starts out. A frame is large enough that growing the
/// stack is worth avoiding for the nesting ordinary code reaches.
const INITIAL_CALL_DEPTH: usize = 32;

impl Context {
    /// Take a frame out of service, keeping it for the next call.
    fn finish_frame(&mut self, mut frame: Box<Frame>, returned: Value) -> Value {
        let result = match frame.construct_this.take() {
            Some(this) if !returned.is_object() => this,
            _ => returned,
        };
        self.recycle_frame(frame);
        result
    }

    /// Keep a finished frame's buffers, if there is room for them.
    /// Put a finished frame back in the pool, emptied.
    ///
    /// Everything it held is dropped here rather than left for the frame's own
    /// drop, because a pooled frame is not something the collector traces: a
    /// reference left in one would be kept alive where nothing could see it.
    /// The fields are destructured so that one added later has to be
    /// considered here rather than quietly carried along.
    pub(crate) fn recycle_frame(&mut self, mut frame: Box<Frame>) {
        // The argument vector goes back to its own pool before anything else,
        // since `take_args` fills the next call's from there and the frame
        // this one came in on is about to be given a different one.
        if self.spare_args.len() < MAX_SPARE_FRAMES {
            frame.args.clear();
            let args = core::mem::take(&mut frame.args);
            self.spare_args.push(args);
        }
        if self.spare_frames.len() >= MAX_SPARE_FRAMES {
            return;
        }
        {
            let Frame {
                func,
                pc,
                stack,
                locals,
                boxes,
                closure,
                this,
                callee,
                args,
                new_target,
                handlers,
                pending,
                construct_this,
                discard_result,
                binds_caller_this,
                with_scopes,
                iterators,
                eval_vars,
                derived_this,
                dispose_scopes,
                sync_iter_done,
            } = &mut *frame;
            *pc = 0;
            // Clearing drops what the call left behind; the capacity stays.
            stack.clear();
            locals.clear();
            boxes.clear();
            args.clear();
            handlers.clear();
            with_scopes.clear();
            iterators.clear();
            dispose_scopes.clear();
            *this = Value::Undefined;
            *callee = Value::Undefined;
            *new_target = Value::Undefined;
            *pending = Pending::None;
            *construct_this = None;
            *eval_vars = None;
            *derived_this = None;
            *discard_result = false;
            *binds_caller_this = false;
            *sync_iter_done = false;
            *closure = self.blank_closure.clone();
            *func = self.blank_func.clone();
        }
        self.spare_frames.push(frame);
    }
}

/// Keep `ArrayData` reachable for the array fast paths above.
const _: Option<ArrayData> = None;
