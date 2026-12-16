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

pub(crate) mod counting;
mod delegation;
mod literals;
mod recurrence;
pub(crate) use literals::IndexedNames;
pub(crate) mod registers;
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

enum UnpackSource {
    Stack,
    Argument(u16),
    Local(u16),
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
    pub(crate) delegation: Option<crate::generator::Resume>,
    /// Last loop whose shape was ineligible in this invocation. A miss
    /// suppresses repeated speculative linking, never normal execution.
    rejected_loop: u32,
    /// Return opcodes owed only on successful completion of a tail chain.
    return_ticks: u64,
}

/// One `using` binding: what to call, and on what.
struct DisposableResource {
    resource: Value,
    method: Value,
}

/// Snapshot one level at a time, checking descriptors only as keys are visited.
struct Enumeration {
    source: Option<Gc<JsObject>>,
    keys: Option<Vec<PropKey>>,
    seen: crate::sys::HashSet<crate::string::JsStr>,
    levels: usize,
}

/// The state behind an iterator handle on the operand stack.
enum IterState {
    ForIn(Box<Enumeration>),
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
    /// The original array-values method and next were checked at entry.
    /// Read length and elements live. None means exhausted or a failed step.
    LiveArray {
        source: Gc<JsObject>,
        index: Option<u32>,
    },
}

impl IterState {
    fn trace(&self, tracer: &mut dyn crate::gc::Tracer) {
        match self {
            IterState::ForIn(state) => {
                if let Some(source) = &state.source {
                    tracer.visit(source);
                }
            }
            IterState::LiveArray { source, .. } => tracer.visit(source),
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
            delegation: None,
            rejected_loop: 0,
            return_ticks: 0,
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
fn bind_constructed_this(frame: &mut Frame, made: Value) -> bool {
    // BindThisValue follows Construct. Even a second super() runs the
    // parent constructor and propagates its errors before this check.
    if frame
        .derived_this
        .as_ref()
        .is_some_and(|c| !c.borrow().value.is_uninitialized())
    {
        return false;
    }
    if !made.is_object() {
        return true;
    }
    frame.this = made.clone();
    // The body's `return` gives back this object when it returns anything
    // that is not one of its own.
    if frame.construct_this.is_some() {
        frame.construct_this = Some(made.clone());
    }
    if let Some(cell) = &frame.derived_this {
        cell.borrow_mut().value = made;
    }
    true
}

fn active_constructor(frame: &Frame) -> Option<&Gc<JsObject>> {
    frame
        .closure
        .captured_constructor
        .as_ref()
        .or(match &frame.callee {
            Value::Object(f) => Some(f),
            _ => None,
        })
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
pub(crate) type CallStack = Vec<Box<Frame>>;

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
    #[cold]
    pub(crate) fn instruction_limit(&mut self) -> Value {
        if self.take_interrupt() {
            let e = self.make_error(crate::context::ErrorKind::Internal, "interrupted");
            self.set_uncatchable(&e, true);
            e
        } else {
            self.range_error("the instruction budget was exhausted")
        }
    }

    /// Call a function value.
    pub fn call(&mut self, func: Value, this: Value, args: &[Value]) -> JsResult<Value> {
        // Accessors and callbacks entered by the host already have a
        // borrowed argument slice. Native code needs no interpreter stack.
        if let Value::Object(obj) = &func {
            let native = match &obj.borrow().data {
                ObjectData::Function(FunctionData::Native { func, magic, ctor })
                    if *ctor != CtorKind::ClassConstructor =>
                {
                    Some((*func, *magic))
                }
                _ => None,
            };
            if let Some((f, magic)) = native {
                return self.invoke_native(func, this, args, Value::Undefined, (f, magic), false);
            }
        }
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
        if !construct && new_target.is_undefined() && args.len() <= 4 {
            if let Some(v) = self.borrowed_leaf(&func, &this, args) {
                return Ok(v);
            }
        }
        let mut owned = self.spare_args.pop().unwrap_or_default();
        owned.extend_from_slice(args);
        self.call_owned(func, this, owned, new_target, construct)
    }

    pub(crate) fn call_array_callback(
        &mut self,
        func: Value,
        this: Value,
        args: [Value; 3],
    ) -> JsResult<Value> {
        if let Some(v) = self.borrowed_leaf(&func, &this, &args) {
            return Ok(v);
        }
        let mut owned = self.spare_args.pop().unwrap_or_default();
        owned.extend(args);
        self.call_owned(func, this, owned, Value::Undefined, false)
    }

    fn call_owned(
        &mut self,
        func: Value,
        this: Value,
        owned: Vec<Value>,
        new_target: Value,
        construct: bool,
    ) -> JsResult<Value> {
        let req = CallRequest {
            callee: func,
            this,
            args: owned,
            new_target,
            construct,
            push_result: true,
            bind_this: false,
        };

        let mut frames = self.spare_stacks.pop().unwrap_or_default();
        let result = match self.begin_call(&mut frames, req) {
            Ok(Some(v)) => Ok(v),
            Ok(None) => self.run(&mut frames),
            Err(e) => Err(e),
        };
        if frames.is_empty()
            && frames.capacity() <= INITIAL_CALL_DEPTH
            && self.spare_stacks.len() < MAX_SPARE_FRAMES
        {
            self.spare_stacks.push(frames);
        }
        result
    }

    fn invoke_native(
        &mut self,
        callee: Value,
        this: Value,
        args: &[Value],
        new_target: Value,
        (f, magic): (crate::object::NativeFn, i32),
        construct: bool,
    ) -> JsResult<Value> {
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
        let saved_callee = self.swap_callee(callee);
        count_event!("native");
        let r = f(self, &this, args, magic);
        // This frame owns the consumed receiver. A callback that kept it,
        // returned it, or exposed it via a weak reference defeats uniqueness.
        if f as usize == crate::builtins::array::iterative as *const () as usize
            && matches!(
                magic,
                crate::builtins::array::MAP | crate::builtins::array::FILTER
            )
            && r.is_ok()
        {
            if let Value::Object(array) = &this {
                self.retire_array(array);
            }
        }
        self.swap_callee(saved_callee);
        self.swap_new_target(saved);
        self.pop_trace_frame();
        self.leave_call();
        r
    }

    /// Prepare a call. Returns `Some(result)` when it completed without needing a
    /// frame -- a native function, a revoked proxy, and so on -- or `None` after
    /// pushing a frame for the interpreter to run.
    fn begin_call(&mut self, frames: &mut CallStack, req: CallRequest) -> JsResult<Option<Value>> {
        count_event!("calls");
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
                // Replace only the matching bound target, one link at a time.
                let new_target = if construct && Value::same_value(&new_target, &callee) {
                    target.clone()
                } else {
                    new_target
                };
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
                let r = self.invoke_native(callee, this, &args, new_target, (f, magic), construct);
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

                let this = if !construct
                    && closure.captured_this.is_none()
                    && !closure.func.is_strict
                    && !this.is_object()
                    && !this.is_nullish()
                {
                    Value::Object(self.to_object(&this)?)
                } else {
                    this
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

                // Keep the normal depth check above. A pure numeric leaf
                // can complete without creating any observable frame.
                if !construct && new_target.is_undefined() {
                    if args.len() == 1
                        && closure.func.register_code.enabled()
                        && !closure.upvalues.is_empty()
                        && closure.func.code.len() >= 10
                    {
                        if let Some(v) =
                            recurrence::evaluate(self, &closure, &callee, &args, frames.len())
                        {
                            self.recycle_args(args);
                            return Ok(Some(v));
                        }
                    }
                    if let Some(value) = self.bound_expression(&closure, &this, &args) {
                        self.recycle_args(args);
                        return Ok(Some(value));
                    }
                    if let Some(value) = self.step_capture(&closure) {
                        self.recycle_args(args);
                        return Ok(Some(value));
                    }
                    if let Some((v, cost)) = numeric_leaf(&closure, &args) {
                        if self.tick_precharged(cost) {
                            count_event!("numeric_leaf");
                            self.recycle_args(args);
                            return Ok(Some(v));
                        }
                    }
                }
                let frame = self.make_frame(&closure, this, args, new_target, callee)?;
                let mut frame = frame;
                frame.construct_this = construct_this;

                // Generator parameter initializers run at call time, before
                // the suspended body. Abrupt completion escapes to the caller.
                if frame.func.kind.is_generator() {
                    if frame
                        .func
                        .code
                        .iter()
                        .any(|i| matches!(i, Instr::GeneratorStart))
                    {
                        self.enter_call()?;
                        let prepared = self.run_generator_frame(frame);
                        self.leave_call();
                        let Resumed::Yielded(_, start) = prepared? else {
                            return self.throw_type("missing generator body entry");
                        };
                        frame = start;
                    }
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
            let b = self
                .spare_bindings
                .pop()
                .unwrap_or_else(|| self.alloc_box(Value::Uninitialized));
            frame.boxes.push(b);
        }
        for &(boxed, slot) in &func.hoisted_vars {
            if boxed {
                frame.boxes[slot as usize].borrow_mut().value = Value::Undefined
            } else {
                frame.locals[slot as usize] = Value::Undefined
            }
        }
        frame.pc = 0;
        frame.rejected_loop = 0;
        frame.this = this;
        frame.callee = callee;
        frame.args = args;
        frame.new_target = new_target;
        frame
            .with_scopes
            .extend(closure.with_scopes.iter().cloned());
        // Functions closed over before a sloppy direct eval must see
        // any var bindings later introduced into that same environment.
        if func.has_direct_eval
            && !func.is_global_scope
            && !func.is_strict
            && func
                .code
                .iter()
                .any(|i| matches!(i, Instr::DirectEval { .. }))
        {
            let scope = self.alloc_object(JsObject::new(ClassId::Object, None));
            frame.eval_vars = Some(scope.clone());
            frame.with_scopes.push(Value::Object(scope));
        }
        frame.derived_this = derived_this;
        frame.closure = closure.clone();
        frame.func = func;
        Ok(frame)
    }

    /// A frame to run a call in, from the pool if there is one.
    fn take_frame(&mut self) -> Box<Frame> {
        count_event!("frames");
        match self.spare_frames.pop() {
            Some(f) => {
                count_event!("frame_reuse");
                f
            }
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

    // Select once per frame. The stack-only instantiation has no side-table
    // lookup, including when a large function was deliberately left unlowered.
    #[inline(never)]
    fn dispatch_frame<const REGISTER: bool>(
        &mut self,
        frame: &mut Frame,
        func: &FunctionBytecode,
        top: usize,
    ) -> JsResult<Flow> {
        let code = &func.code;
        let program = if REGISTER {
            func.register_code.get(code)
        } else {
            None
        };
        loop {
            if let Some(program) = program {
                if let Some(flow) = program.resume(self, frame, top + 1) {
                    match flow {
                        Flow::Next => continue,
                        v => break Ok(v),
                    }
                }
            }
            // Running off the end is an implicit `return undefined`.
            // Fetching through `get` asks once whether the program
            // counter is in range, where indexing would ask again.
            let Some(&instr) = code.get(frame.pc) else {
                break Ok(Flow::Return(Value::Undefined));
            };
            frame.pc += 1;

            #[cfg(feature = "diagnostics")]
            crate::diagnostics::opcode(instr);
            if !self.tick() {
                break Err(self.instruction_limit());
            }

            // These opcodes cannot throw. The outer loop still owns
            // frame cleanup, constructor returns and tracing.
            match instr {
                Instr::Call(argc)
                    if top + 1 < MIN_CALL_DEPTH && self.stack_leaf(frame, argc as usize) =>
                {
                    continue
                }
                Instr::CallMethod(argc) if top + 1 < MIN_CALL_DEPTH => {
                    let argc = argc as usize;
                    if let Some(base) = frame.stack.len().checked_sub(argc + 2) {
                        if let Some(result) = self.borrowed_leaf(
                            &frame.stack[base + 1],
                            &frame.stack[base],
                            &frame.stack[base + 2..],
                        ) {
                            frame.stack.truncate(base);
                            frame.push(result);
                            continue;
                        }
                    }
                }
                Instr::Return => break Ok(Flow::Return(frame.pop())),
                Instr::ReturnUndefined => break Ok(Flow::Return(Value::Undefined)),
                _ => {}
            }
            if self.step_common(frame, instr, top + 1) {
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
    }

    // The callee, receiver and arguments are already owned by the request.
    // Elide only a strict, synchronous call whose sole continuation returns
    // the unchanged result. No catch/finally, iterator or resource may remain.
    fn tail_return(frame: &Frame, req: &CallRequest) -> u64 {
        if !frame.func.is_strict
            || req.construct
            || req.bind_this
            || !req.push_result
            || frame.discard_result
            || frame.binds_caller_this
            || frame.construct_this.is_some()
            || !frame.handlers.is_empty()
            || !frame.iterators.is_empty()
            || !frame.dispose_scopes.is_empty()
            || !matches!(frame.pending, Pending::None)
            || frame.func.kind.is_generator()
            || frame.func.kind.is_async()
            || frame.func.is_derived_constructor
            || !frame.new_target.is_undefined()
        {
            return 0;
        }
        let mut pc = frame.pc;
        for cost in 1..=8 {
            match frame.func.code.get(pc) {
                Some(Instr::Jump(target)) if (*target as usize) > pc => pc = *target as usize,
                Some(Instr::Return) => {
                    let Value::Object(obj) = &req.callee else {
                        return 0;
                    };
                    let Ok(b) = obj.try_borrow() else {
                        return 0;
                    };
                    if !matches!(&b.data,ObjectData::Function(FunctionData::Script{closure,ctor})
                       if *ctor!=CtorKind::ClassConstructor && !closure.func.kind.is_generator() && !closure.func.kind.is_async())
                    {
                        return 0;
                    }
                    return frame.return_ticks.saturating_add(cost);
                }
                _ => return 0,
            }
        }
        0
    }

    // Charging at entry could pre-empt a side effect in the callee. A
    // throwing call does not execute its return continuation at all.
    fn finish_tail_ticks(&mut self, cost: u64) -> JsResult<()> {
        if cost != 0 && !self.tick_precharged(cost) {
            for _ in 0..cost {
                if !self.tick() {
                    return Err(self.instruction_limit());
                }
            }
        }
        Ok(())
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
            let frame = &mut frames[top];
            let flow = if func.register_code.get(&func.code).is_some() {
                self.dispatch_frame::<true>(frame, &func, top)
            } else {
                self.dispatch_frame::<false>(frame, &func, top)
            };

            match flow {
                Ok(Flow::Next) => {}

                Ok(Flow::Return(v)) => {
                    if !frame.handlers.is_empty() && self.unwind_for_return(frame, v.clone())? {
                        continue;
                    }
                    self.pop_trace_frame();
                    let done = frames.pop().expect("a frame is running");
                    self.finish_tail_ticks(done.return_ticks)?;
                    let binds_this = done.binds_caller_this;
                    let v = self.finish_frame(done, v);
                    if frames.len() <= floor {
                        return Ok(Resumed::Returned(v));
                    }
                    let caller = frames.len() - 1;
                    if binds_this {
                        if !bind_constructed_this(&mut frames[caller], v) {
                            let err = self.reference_error("'super' has already been called");
                            if !self.unwind(frames, floor, err.clone())? {
                                return Err(err);
                            }
                        }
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
                    let ticks = Self::tail_return(&frames[top], &req);
                    let tail = ticks != 0;
                    if tail {
                        self.pop_trace_frame();
                        self.recycle_frame(frames.pop().expect("call has a caller"));
                        count_event!("tail_call");
                    }
                    match self.begin_call(frames, req) {
                        Ok(Some(v)) => {
                            if tail {
                                self.finish_tail_ticks(ticks)?;
                                if frames.len() <= floor {
                                    return Ok(Resumed::Returned(v));
                                }
                                frames.last_mut().expect("parent").push(v);
                            } else if bind_this {
                                if !bind_constructed_this(&mut frames[top], v) {
                                    let err =
                                        self.reference_error("'super' has already been called");
                                    if !self.unwind(frames, floor, err.clone())? {
                                        return Err(err);
                                    }
                                }
                            } else if push_result {
                                frames[top].push(v);
                            }
                        }
                        // A frame was pushed; it will deliver its own result.
                        Ok(None) => {
                            let started = frames.last_mut().expect("just pushed");
                            started.return_ticks = ticks;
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
            captured_constructor: None,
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
        let set_metadata = |obj: &mut JsObject| {
            obj.props_mut().insert_fresh(
                PropKey::Str(self.names.length.clone()),
                Property::data(Value::Int(length as i32), PropFlags::CONFIGURABLE),
            );
            let name_value = match name {
                Some(n) => Value::Str(n),
                None => Value::Str(self.names.empty_string.clone()),
            };
            obj.props_mut().insert_fresh(
                PropKey::Str(self.names.name.clone()),
                Property::data(name_value, PropFlags::CONFIGURABLE),
            );
        };
        let data = ObjectData::Function(FunctionData::Script { closure, ctor });
        if is_arrow && class == ClassId::BytecodeFunction {
            if let Some(shell) = self.spare_arrow.take().filter(|o| self.heap.owns_unique(o)) {
                let mut obj = shell.borrow_mut();
                obj.set_proto(proto);
                obj.data = data;
                set_metadata(&mut obj);
                drop(obj);
                return shell;
            }
        }
        let mut obj = JsObject::with_data(class, proto, data);

        obj.reserve_properties(if is_generator || !is_arrow && !is_method && !is_async {
            3
        } else {
            2
        });
        set_metadata(&mut obj);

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
            obj.props_mut().insert_fresh(
                PropKey::Str(self.names.prototype.clone()),
                Property::data(Value::Uninitialized, PropFlags::WRITABLE),
            );
        }
        self.alloc_object(obj)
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
    fn step_common(&mut self, frame: &mut Frame, instr: Instr, depth: usize) -> bool {
        // Every slot is reached through `get`, never by indexing. A slot out
        // of range cannot happen -- the compiler allots them -- but saying so
        // with a bounds check puts a panicking path into the middle of the
        // interpreter loop, which costs far more in code than the check does
        // in time. Here it is one more reason to hand the instruction on.
        match instr {
            Instr::ObjectLiteral(n) if frame.func.register_code.enabled() => {
                if frame.stack.len() >= 2 {
                    if let Some(skip) = self.overwrite_record(frame, n as usize) {
                        let keep = frame.stack.len() - 2;
                        release_above(&mut frame.stack, keep);
                        frame.pc += skip;
                        return true;
                    }
                }
                let Some((skip, v)) = self.literal_fields(frame, n as usize) else {
                    return false;
                };
                frame.pc += skip;
                frame.push(v);
            }
            Instr::Closure(k) if depth < MIN_CALL_DEPTH && frame.func.register_code.enabled() => {
                let Some((n, v)) = self.inline_factory(frame, k as usize) else {
                    return false;
                };
                frame.pc += n;
                frame.push(v)
            }

            // Literal construction uses CreateDataProperty. Keep holes
            // and sparse writes on the property-map path.
            Instr::ArrayPush => {
                let Some(value) = frame.stack.pop() else {
                    return false;
                };
                if let Some(Value::Object(obj)) = frame.stack.last() {
                    let mut b = obj.borrow_mut();
                    if let Some(a) = b.array_mut() {
                        if a.dense {
                            a.elements.push(value);
                            a.length = a.elements.len() as u32;
                            return true;
                        }
                    }
                }
                frame.push(value);
                return false;
            }
            // No conversions or stack traffic for numeric unary ops.
            // In particular, unary plus and ++ disagree on BigInt.
            Instr::ToNumber | Instr::ToNumeric => {
                return matches!(frame.stack.last(), Some(Value::Int(_) | Value::Float(_)));
            }
            Instr::Neg => {
                let Some(v) = frame.stack.last_mut() else {
                    return false;
                };
                let Some(n) = v.as_f64() else { return false };
                *v = Value::number(-n);
            }
            Instr::BitNot => {
                let Some(v) = frame.stack.last_mut() else {
                    return false;
                };
                let n = match v {
                    Value::Int(n) => *n,
                    Value::Float(n) => crate::ops::f64_to_int32(*n),
                    _ => return false,
                };
                *v = Value::Int(!n);
            }
            Instr::Not => {
                let Some(v) = frame.stack.last_mut() else {
                    return false;
                };
                *v = Value::Bool(!v.to_boolean());
            }
            Instr::GetLocalChecked(i) => {
                let Some(v) = frame.locals.get(i as usize) else {
                    return false;
                };
                match v {
                    Value::Uninitialized => return false,
                    Value::Int(_) | Value::Float(_) => {
                        if self.local_expression(frame, i, depth) {
                            return true;
                        }
                        frame.push(frame.locals[i as usize].clone());
                    }
                    Value::Object(_)
                        if matches!(
                            frame.func.code.get(frame.pc..),
                            Some([Instr::IterStart, Instr::IterNext(_), ..])
                        ) && frame.func.register_code.enabled() =>
                    {
                        return self.unpack_dense(frame, UnpackSource::Local(i)).is_some();
                    }
                    Value::Object(obj) => {
                        if let Some(Instr::GetProp(index)) = frame.func.code.get(frame.pc) {
                            if let Some(value) = frame
                                .func
                                .key_at(*index)
                                .and_then(|key| self.cached_read(frame, obj, key, frame.pc + 1))
                            {
                                if self.tick_precharged(1) {
                                    frame.pc += 1;
                                    count_event!("local_read");
                                    self.push_read(frame, value);
                                    return true;
                                }
                            }
                        }
                        if frame.func.register_code.enabled() {
                            if let Some((skip, keep, v)) = self.read_operands(frame, obj, v, depth)
                            {
                                if keep {
                                    frame.push(Value::Object(obj.clone()));
                                }
                                frame.pc += skip;
                                if !keep {
                                    match frame.func.code.get(frame.pc) {
                                        Some(Instr::Pop) if self.tick_precharged(1) => {
                                            frame.pc += 1;
                                            return true;
                                        }
                                        Some(Instr::JumpIfNotNullishKeep(target))
                                            if !v.is_nullish() && self.tick_precharged(1) =>
                                        {
                                            frame.pc = *target as usize;
                                        }
                                        _ => {}
                                    }
                                }
                                if keep {
                                    frame.push(v);
                                } else {
                                    self.push_read(frame, v);
                                }
                                return true;
                            }
                        }
                        if matches!(frame.func.code.get(frame.pc), Some(Instr::In))
                            && frame.func.register_code.enabled()
                        {
                            if let Some(Value::Int(k)) = frame.stack.last() {
                                if *k >= 0 {
                                    if let Some(hit) = obj.borrow().indexed_data(*k as u32, 8) {
                                        if self.tick_precharged(1) {
                                            *frame.stack.last_mut().unwrap() =
                                                Value::Bool(hit.is_some());
                                            frame.pc += 1;
                                            return true;
                                        }
                                    }
                                }
                            }
                        }
                        if let [Instr::GetLocal(j) | Instr::GetLocalChecked(j), Instr::SetProp(key), ..] =
                            &frame.func.code[frame.pc..]
                        {
                            if let (Some(value), Some(key)) =
                                (frame.locals.get(*j as usize), frame.func.key_at(*key))
                            {
                                if self.update_plain(obj, key, value, 2) {
                                    frame.pc += 2;
                                    count_event!("local_property_store");
                                    return true;
                                }
                            }
                        }
                        frame.push(v.clone());
                    }
                    Value::Str(s)
                        if frame.func.register_code.enabled()
                            && matches!(frame.func.code.get(frame.pc), Some(Instr::GetProp(k))
                            if matches!(frame.func.key_at(*k),Some(PropKey::Str(name)) if *name == self.names.length))
                            && self.tick_precharged(1) =>
                    {
                        frame.pc += 1;
                        frame.push(Value::number(s.len() as f64));
                    }
                    _ => frame.push(v.clone()),
                }
            }
            Instr::GetUpvalue(i) | Instr::GetUpvalueChecked(i) => {
                let Some(cell) = frame.closure.upvalues.get(i as usize) else {
                    return false;
                };
                let v = cell.borrow().value.clone();
                if v.is_uninitialized() {
                    return false;
                }
                self.push_binding(frame, v);
            }
            Instr::SetUpvalue(i) | Instr::SetUpvalueChecked(i) => {
                let Some(cell) = frame.closure.upvalues.get(i as usize) else {
                    return false;
                };
                let mut cell = cell.borrow_mut();
                if matches!(instr, Instr::SetUpvalueChecked(_)) && cell.value.is_uninitialized() {
                    return false;
                }
                let Some(v) = frame.stack.pop() else {
                    return false;
                };
                cell.value = v;
            }
            Instr::GetLocal(i) => {
                let Some(v) = frame.locals.get(i as usize) else {
                    return false;
                };
                if let (Value::Object(base), Some(Instr::GetProp(k))) =
                    (v, frame.func.code.get(frame.pc))
                {
                    if let Some(value) = frame
                        .func
                        .key_at(*k)
                        .and_then(|key| self.cached_read(frame, base, key, frame.pc + 1))
                    {
                        if self.tick_precharged(1) {
                            frame.pc += 1;
                            self.push_read(frame, value);
                            return true;
                        }
                    }
                }
                let v = v.clone();
                frame.push(v);
            }
            Instr::SetLocal(i) | Instr::InitLocal(i) => {
                let v = frame.pop();
                match frame.locals.get_mut(i as usize) {
                    Some(slot) => {
                        let old = core::mem::replace(slot, v);
                        if let Value::Object(obj) = &old {
                            if matches!(instr, Instr::InitLocal(_))
                                && frame.func.register_code.enabled()
                                && matches!(frame.func.code.get(frame.pc), Some(Instr::Closure(_)))
                            {
                                self.retire_capture(obj);
                            } else if matches!(instr, Instr::InitLocal(_))
                                && obj.borrow().class == ClassId::Array
                            {
                                self.retire_array(obj);
                            }
                        }
                        release(old);
                    }
                    None => {
                        frame.push(v);
                        return false;
                    }
                }
                if matches!(instr, Instr::InitLocal(_))
                    && depth < MIN_CALL_DEPTH
                    && matches!(frame.func.code.get(frame.pc),Some(Instr::GetLocalChecked(j)) if *j==i)
                    && frame.func.register_code.enabled()
                {
                    counting::enter(self, frame);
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
                if let Value::Str(prefix) = v {
                    if frame.func.register_code.enabled() {
                        if let Some((joined, cost)) = self.indexed_name(frame, prefix) {
                            frame.pc += cost;
                            frame.push(Value::Str(joined));
                            return true;
                        }
                    }
                }
                let v = v.clone();
                frame.push(v);
            }
            Instr::BindArgument { arg, local } => {
                if !self.tick_precharged(1) {
                    return false;
                }
                let v = frame
                    .args
                    .get(arg as usize)
                    .cloned()
                    .unwrap_or(Value::Undefined);
                release(core::mem::replace(&mut frame.locals[local as usize], v));
            }
            Instr::IterStart
                if matches!(frame.func.code.get(frame.pc), Some(Instr::IterNext(_))) =>
            {
                return self.unpack_dense(frame, UnpackSource::Stack).is_some();
            }
            Instr::IterStart => {
                let Some(Value::Object(source)) = frame.stack.last() else {
                    return false;
                };
                let obj = source.borrow();
                if obj.class != ClassId::Array
                    || !obj.array().is_some_and(|a| a.dense)
                    || !crate::builtins::array::standard_iteration(self, &obj)
                {
                    return false;
                }
                drop(obj);
                // Transfer ownership from the consumed operand. Keep the
                // index live: callbacks can shrink, grow or sparsify it.
                let Value::Object(source) = frame.pop() else {
                    unreachable!()
                };
                let handle = frame.iterators.len();
                frame.iterators.push(IterState::LiveArray {
                    source,
                    index: Some(0),
                });
                frame.push(Value::Int(handle as i32));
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
            Instr::IterClose => {
                // Only a completed iterator can skip the close protocol.
                let Some(Value::Int(slot)) = frame.stack.last() else {
                    return false;
                };
                if (*slot as usize).checked_add(1) != Some(frame.iterators.len())
                    || !matches!(
                        frame.iterators.last(),
                        Some(IterState::LiveArray { index: None, .. })
                    )
                {
                    return false;
                }
                frame.pop();
                frame.iterators.pop();
            }
            Instr::IterNext(done) => {
                let Some(Value::Int(handle)) = frame.stack.last() else {
                    return false;
                };
                let Some(IterState::LiveArray { source, index }) =
                    frame.iterators.get_mut(*handle as usize)
                else {
                    return false;
                };
                let Some(i) = *index else {
                    frame.pc = done as usize;
                    return true;
                };
                let obj = source.borrow();
                let Some(a) = obj.array() else { return false };
                if i >= a.length {
                    *index = None;
                    frame.pc = done as usize;
                    return true;
                }
                if !a.dense {
                    return false;
                }
                let Some(v) = a.elements.get(i as usize) else {
                    return false;
                };
                let v = v.clone();
                drop(obj);
                *index = Some(i + 1);
                if depth < MIN_CALL_DEPTH
                    && frame.func.register_code.enabled()
                    && self.apply_iterated_function(frame, &v)
                {
                    return true;
                }
                if let Some(Instr::InitLocal(i)) = frame.func.code.get(frame.pc) {
                    if let Some(slot) = frame.locals.get_mut(*i as usize) {
                        if self.tick_precharged(1) {
                            *slot = v;
                            frame.pc += 1;
                            return true;
                        }
                    }
                }
                frame.push(v)
            }
            Instr::LoadArg(i) => {
                if matches!(frame.func.code.get(frame.pc), Some(Instr::IterStart))
                    && self
                        .unpack_dense(frame, UnpackSource::Argument(i))
                        .is_some()
                {
                    return true;
                }
                let v = frame
                    .args
                    .get(i as usize)
                    .cloned()
                    .unwrap_or(Value::Undefined);
                frame.push(v);
            }
            Instr::GetBoxChecked(i) => {
                let Some(cell) = frame.boxes.get(i as usize) else {
                    return false;
                };
                let v = cell.borrow().value.clone();
                if v.is_uninitialized() {
                    return false;
                }
                frame.push(v);
            }
            Instr::GetBox(i) => {
                let Some(b) = frame.boxes.get(i as usize) else {
                    return false;
                };
                let v = b.borrow().value.clone();
                self.push_binding(frame, v);
            }
            Instr::SetBox(i) | Instr::InitBox(i) => {
                let v = frame.pop();
                match frame.boxes.get(i as usize) {
                    Some(b) => b.borrow_mut().value = v,
                    None => {
                        frame.push(v);
                        return false;
                    }
                }
            }
            Instr::JumpIfStrictEq(t) => {
                let b = frame.pop();
                if frame
                    .stack
                    .last()
                    .is_some_and(|a| Value::strict_equals(a, &b))
                {
                    frame.pc = t as usize;
                }
            }
            Instr::Jump(t) => {
                let pc = frame.pc - 1;
                frame.pc = t as usize;
                if frame.pc < pc && depth < MIN_CALL_DEPTH && frame.rejected_loop as usize != pc {
                    counting::resume(self, frame, pc)
                }
            }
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
                // A method read keeps the receiver. Read through its
                // existing stack handle instead of cloning it just to pop it.
                if let (Some(Value::Object(obj)), Some(Instr::GetProp(index))) =
                    (frame.stack.last(), frame.func.code.get(frame.pc))
                {
                    if let Some(value) = frame
                        .func
                        .key_at(*index)
                        .and_then(|key| self.cached_read(frame, obj, key, frame.pc + 1))
                    {
                        if self.tick_precharged(1) {
                            frame.pc += 1;
                            count_event!("receiver_read");
                            frame.push(value);
                            return true;
                        }
                    }
                }
                if let (Some(Value::Str(s)), Some(Instr::GetProp(k))) =
                    (frame.stack.last(), frame.func.code.get(frame.pc))
                {
                    if let Some(v) = frame
                        .func
                        .key_at(*k)
                        .and_then(|key| self.string_own(s, key))
                    {
                        if self.tick_precharged(1) {
                            frame.pc += 1;
                            frame.push(v);
                            return true;
                        }
                    }
                }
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
                let holds = int_cmp(op, *x, *y);
                if holds == on_true {
                    frame.pc = target as usize;
                }
            }

            Instr::LocalBinOpLocal { op, left, right } => {
                let (Some(x), Some(y)) = (
                    frame.locals.get(left as usize),
                    frame.locals.get(right as usize),
                ) else {
                    return false;
                };
                let Some(v) = number_pair(op, x, y) else {
                    return false;
                };
                frame.push(v);
            }
            Instr::LocalBinOpInt { op, left, imm } => {
                let Some(x) = frame.locals.get(left as usize) else {
                    return false;
                };
                let Some(v) = number_pair(op, x, &Value::Int(imm)) else {
                    return false;
                };
                frame.push(v);
            }
            Instr::BinOpLocal { op, local } => {
                let (Some(x), Some(y)) = (frame.stack.last_mut(), frame.locals.get(local as usize))
                else {
                    return false;
                };
                let Some(v) = number_pair(op, x, y) else {
                    return false;
                };
                *x = v;
            }
            Instr::BinOpConst { op, index } => {
                let (Some(x), Some(y)) = (
                    frame.stack.last_mut(),
                    frame.func.constants.get(index as usize),
                ) else {
                    return false;
                };
                let Some(v) = number_pair(op, x, y) else {
                    return false;
                };
                *x = v;
            }
            Instr::BinOpInt { op, imm } => {
                let Some(x) = frame.stack.last_mut() else {
                    return false;
                };
                let Some(v) = number_pair(op, x, &Value::Int(imm)) else {
                    return false;
                };
                *x = v;
            }
            Instr::Add | Instr::Sub | Instr::Mul | Instr::Div | Instr::Mod | Instr::Pow => {
                let op = match instr {
                    Instr::Add => BinKind::Add,
                    Instr::Sub => BinKind::Sub,
                    Instr::Mul => BinKind::Mul,
                    Instr::Div => BinKind::Div,
                    Instr::Mod => BinKind::Mod,
                    _ => BinKind::Pow,
                };
                let [.., x, y] = frame.stack.as_mut_slice() else {
                    return false;
                };
                let Some(v) = number_pair(op, x, y) else {
                    return false;
                };
                *x = v;
                frame.stack.pop();
            }
            Instr::GetProp(i) => {
                if let (Some(Value::Str(s)), Some(k)) = (frame.stack.last(), frame.func.key_at(i)) {
                    if let Some(v) = self.string_own(s, k) {
                        frame.pop();
                        frame.push(v);
                        return true;
                    }
                }
                let (Some(Value::Object(obj)), Some(key)) =
                    (frame.stack.last(), frame.func.key_at(i))
                else {
                    return false;
                };
                let Some(v) = self.cached_read(frame, obj, key, frame.pc) else {
                    return false;
                };
                frame.pop();
                frame.push(v);
            }
            Instr::GetGlobal(i) => {
                let Some(key @ PropKey::Str(name)) = frame.func.key_at(i) else {
                    return false;
                };
                if self.json_record.is_some()
                    && frame.func.register_code.enabled()
                    && matches!(frame.func.code.get(frame.pc + 4), Some(Instr::InitLocal(_)))
                    && name.eq_str("JSON")
                    && self.refresh_record(frame, i).is_some()
                {
                    frame.pc += 5;
                    return true;
                }
                if frame.func.register_code.enabled()
                    && matches!(frame.func.code.get(frame.pc), Some(Instr::Dup))
                    && (name.eq_str("Math")
                        || name.eq_str("Object")
                        || matches!(frame.func.code.get(frame.pc + 4), Some(Instr::GetProp(_))))
                {
                    if let Some((skip, value)) = self.global_operands(frame, i) {
                        frame.pc += skip;
                        if matches!(frame.func.code.get(frame.pc), Some(Instr::Pop))
                            && self.tick_precharged(1)
                        {
                            frame.pc += 1;
                        } else {
                            frame.push(value);
                        }
                        return true;
                    }
                }
                let value = if let Some(v) = self.get_global_lexical(name) {
                    if v.is_uninitialized() {
                        return false;
                    }
                    v.clone()
                } else {
                    let Some(v) = self
                        .global_ref()
                        .borrow()
                        .own_value(key, &self.names.length)
                        .cloned()
                    else {
                        return false;
                    };
                    v
                };
                self.push_binding(frame, value);
            }
            // A named property that the object has of its own.
            Instr::GetLocalProp { local, key, keep } => {
                let Some(slot) = frame.locals.get(local as usize) else {
                    return false;
                };
                let found = match (slot, frame.func.key_at(key)) {
                    (Value::Object(o), Some(k)) => self.cached_read(frame, o, k, frame.pc),
                    (Value::Str(s), Some(k)) => self.string_own(s, k),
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
                let [.., Value::Object(obj), key, value] = frame.stack.as_mut_slice() else {
                    return false;
                };
                // A computed string on an ordinary record has the same
                // descriptor rules as a static key. Refusal must restore the
                // original stack for accessors, inherited keys and strict errors.
                if let Value::Str(name) = key {
                    let mut record = obj.borrow_mut();
                    if record.class != ClassId::Object || !matches!(record.data, ObjectData::None) {
                        return false;
                    }
                    let key = PropKey::from_string(name);
                    let moved = core::mem::replace(value, Value::Undefined);
                    if let Some(back) = record.set_own_value(&key, moved, &self.names.length) {
                        *value = back;
                        return false;
                    }
                    drop(record);
                    release_above(&mut frame.stack, n - 3);
                    return true;
                }
                let Value::Int(i) = key else { return false };
                if *i < 0 {
                    return false;
                }
                let index = *i as usize;
                {
                    let mut object = obj.borrow_mut();
                    if object.class.is_typed_array() {
                        let class = object.class;
                        drop(object);
                        // Do not run a coercion or user code on the fast path.
                        if !value.is_number()
                            || matches!(class, ClassId::BigInt64Array | ClassId::BigUint64Array)
                        {
                            return false;
                        }
                        if self.typed_array_set(obj, index, value).is_err() {
                            return false;
                        }
                    } else {
                        let old = core::mem::replace(value, Value::Undefined);
                        if let Some(slot) = object
                            .array_mut()
                            .filter(|a| a.dense)
                            .and_then(|a| a.elements.get_mut(index))
                        {
                            let previous = core::mem::replace(slot, old);
                            drop(object);
                            // A displaced arrow can release a captured binding
                            // only after the last observer has gone away.
                            if let Value::Object(old) = &previous {
                                if old.borrow().class == ClassId::BytecodeFunction {
                                    self.retire_capture(old);
                                } else {
                                    self.retire_record(previous);
                                }
                            }
                        } else if let Some(back) = object.set_own_value(
                            &PropKey::Index(index as u32),
                            old,
                            &self.names.length,
                        ) {
                            *value = back;
                            return false;
                        }
                    }
                }
                release_above(&mut frame.stack, n - 3);
            }
            // An element of a dense array or a typed array, addressed by an
            // integer.
            Instr::GetPropDyn => {
                let n = frame.stack.len();
                if n < 2 {
                    return false;
                }
                let found = match (&frame.stack[n - 2], &frame.stack[n - 1]) {
                    (Value::Object(o), Value::Str(s)) if !o.borrow().class.is_typed_array() => {
                        self.cached_read(frame, o, &PropKey::from_string(s), frame.pc)
                    }
                    (Value::Object(o), Value::Int(i)) if *i >= 0 => {
                        let object = o.borrow();
                        if object.class.is_typed_array() {
                            drop(object);
                            // An index past the end of a typed array reads as
                            // `undefined` rather than going to the prototype.
                            Some(
                                self.typed_array_get(o, *i as usize)
                                    .unwrap_or(Value::Undefined),
                            )
                        } else {
                            object
                                .own_value(&PropKey::Index(*i as u32), &self.names.length)
                                .cloned()
                        }
                    }
                    _ => None,
                };
                let Some(v) = found else { return false };
                release_above(&mut frame.stack, n - 2);
                self.push_read(frame, v);
            }
            _ => return false,
        }
        true
    }

    /// A prefix update returning the new integer. Do not speculate on
    /// conversions or write to the cell until the full budget is available.
    fn step_capture(&mut self, closure: &Closure) -> Option<Value> {
        let f = &closure.func;
        let [Instr::GetUpvalueChecked(i) | Instr::GetUpvalue(i), Instr::ToNumeric, Instr::Step(up), Instr::Dup, Instr::SetUpvalue(to) | Instr::SetUpvalueChecked(to), Instr::Return, ..] =
            f.code.as_slice()
        else {
            return None;
        };
        if i != to || !leaf_eligible(f) {
            return None;
        }
        let mut cell = closure.upvalues.get(*i as usize)?.borrow_mut();
        let Value::Int(n) = cell.value else {
            return None;
        };
        let next = n.checked_add(if *up { 1 } else { -1 })?;
        if !self.tick_precharged(6) {
            return None;
        }
        cell.value = Value::Int(next);
        count_event!("captured_step");
        Some(Value::Int(next))
    }

    /// Fuse only straight-line destructuring without default expressions,
    /// rest, observable iterator hooks or writes to captured variables.
    fn unpack_dense(&mut self, f: &mut Frame, arg: UnpackSource) -> Option<()> {
        let on_stack = matches!(arg, UnpackSource::Stack);
        let source = match arg {
            UnpackSource::Argument(i) => f.args.get(i as usize)?,
            UnpackSource::Stack => f.stack.last()?,
            UnpackSource::Local(i) => f.locals.get(i as usize)?,
        };
        let Value::Object(o) = source else {
            return None;
        };
        let b = o.borrow();
        let array = b.array()?;
        if !array.dense
            || b.class != ClassId::Array
            || !crate::builtins::array::standard_iteration(self, &b)
        {
            return None;
        }
        let code = &f.func.code;
        let mut pc = f.pc + usize::from(!on_stack);
        let mut dest = [0; 8];
        let mut n = 0;
        while let [Instr::IterNext(empty), Instr::InitLocal(i), Instr::Jump(next), Instr::Undefined, Instr::InitLocal(other), ..] =
            &code[pc..]
        {
            if *empty as usize != pc + 3
                || *next as usize != pc + 5
                || i != other
                || *i as usize >= f.locals.len()
            {
                return None;
            }
            *dest.get_mut(n)? = *i as usize;
            n += 1;
            pc += 5;
        }
        if n == 0
            || n > array.elements.len()
            || !matches!(code.get(pc), Some(Instr::IterClose))
            || !self.tick_precharged(1 + u64::from(!on_stack) + 3 * n as u64)
        {
            return None;
        }
        // Keep the numeric case free of temporary reference-counted
        // Values. A destination may alias the source local.
        let mut numbers = [0i32; 8];
        let all_int = array.elements[..n]
            .iter()
            .zip(&mut numbers)
            .all(|(v, dst)| {
                let Value::Int(i) = v else { return false };
                *dst = *i;
                true
            });
        if all_int {
            drop(b);
            for (&i, &x) in dest[..n].iter().zip(&numbers) {
                release(core::mem::replace(&mut f.locals[i], Value::Int(x)));
            }
        } else {
            // Pin this receiver only for the general case. No callback or
            // fallible access is permitted after the charge.
            let source = o.clone();
            drop(b);
            let obj = source.borrow();
            let values = &obj.array().expect("validated dense receiver").elements;
            for (&i, v) in dest[..n].iter().zip(values) {
                release(core::mem::replace(&mut f.locals[i], v.clone()));
            }
        }
        if on_stack {
            f.stack.pop();
        }
        f.pc = pc + 1;
        count_event!("dense_unpack");
        Some(())
    }

    // Only non-escaping, non-coercing operations. A user getter, changed
    // receiver or non-numeric operand must re-enter the ordinary call.
    fn update_plain(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        value: &Value,
        cost: u64,
    ) -> bool {
        // No coercion, shape change, callback, lazy initialization or finalizer.
        if !value.is_number() {
            return false;
        }
        let Ok(mut obj) = obj.try_borrow_mut() else {
            return false;
        };
        if obj.class != ClassId::Object || !matches!(obj.data, ObjectData::None) {
            return false;
        }
        let Some(slot) = obj.props_mut().get_mut(key) else {
            return false;
        };
        if !slot.flags.writable() {
            return false;
        }
        let PropValue::Value(current) = &mut slot.value else {
            return false;
        };
        if !current.is_number() || !self.tick_precharged(cost) {
            return false;
        }
        *current = value.clone();
        true
    }

    // A discarded ++/-- on a captured integer can precede a plain
    // receiver read. Nobody can observe their order only if the read and
    // arithmetic are pure. Commit the single write after all guards.
    #[inline(never)]
    fn counted_read(&mut self, closure: &Closure, this: &Value) -> Option<Value> {
        use Instr::*;
        let f = &closure.func;
        let [GetUpvalue(i) | GetUpvalueChecked(i), ToNumeric, Step(up), SetUpvalue(j) | SetUpvalueChecked(j), This, GetProp(k), ops @ .., Return] =
            f.code.as_slice()
        else {
            return None;
        };
        if i != j
            || closure.captured_this.is_some()
            || !closure.with_scopes.is_empty()
            || !leaf_eligible(f)
        {
            return None;
        }
        let mut cell = closure.upvalues.get(*i as usize)?.try_borrow_mut().ok()?;
        let Value::Int(n) = cell.value else {
            return None;
        };
        let next = n.checked_add(if *up { 1 } else { -1 })?;
        let obj = this.as_object()?.try_borrow().ok()?;
        if obj.class != ClassId::Object || !matches!(obj.data, ObjectData::None) {
            return None;
        }
        let mut v = obj.props().get(f.key_at(*k)?)?.as_data()?.clone();
        if !v.is_number() {
            return None;
        }
        for instr in ops {
            v = match instr {
                BinOpInt { op, imm } => number_pair(*op, &v, &Value::Int(*imm))?,
                BinOpConst { op, index } => {
                    number_pair(*op, &v, f.constants.get(*index as usize)?)?
                }
                _ => return None,
            };
        }
        self.enter_call().ok()?;
        self.leave_call();
        self.tick_precharged(f.code.len() as u64).then_some(())?;
        cell.value = Value::Int(next);
        count_event!("counted_read");
        Some(v)
    }

    fn bound_expression(
        &mut self,
        closure: &Closure,
        this: &Value,
        args: &[Value],
    ) -> Option<Value> {
        let f = &closure.func;
        if f.code.len() > 6 {
            return self.counted_read(closure, this);
        }
        if !leaf_eligible(f) {
            return None;
        }
        let own = |key: u32| {
            if closure.captured_this.is_some() {
                return None;
            }
            let Value::Object(o) = this else { return None };
            let b = o.borrow();
            if b.class != ClassId::Object || !matches!(b.data, ObjectData::None) {
                return None;
            }
            b.own_value(f.key_at(key)?, &self.names.length).cloned()
        };
        let (value, cost) = match f.code.as_slice() {
            [Instr::GetUpvalue(i) | Instr::GetUpvalueChecked(i), Instr::Return] => {
                let v = closure.upvalues.get(*i as usize)?.borrow().value.clone();
                if v.is_uninitialized() {
                    return None;
                }
                (v, 2)
            }
            [Instr::This, Instr::GetProp(key), Instr::Return] => (own(*key)?, 3),
            [Instr::This, Instr::GetProp(key), tail @ .., Instr::Return]
                if !tail.is_empty() && !f.is_arrow =>
            {
                // Only own numeric data and literal arithmetic. Never call
                // valueOf or traverse a prototype during speculation.
                let mut value = own(*key)?;
                for op in tail {
                    value = match op {
                        Instr::BinOpInt { op, imm } => number_pair(*op, &value, &Value::Int(*imm))?,
                        Instr::BinOpConst { op, index } => {
                            number_pair(*op, &value, f.constants.get(*index as usize)?)?
                        }
                        _ => return None,
                    };
                }
                self.enter_call().ok()?;
                self.leave_call();
                (value, f.code.len() as u64)
            }
            [Instr::BindArgument { arg, local }, Instr::This, Instr::GetLocal(i), Instr::SetProp(k), Instr::ReturnUndefined]
                if local == i && closure.captured_this.is_none() =>
            {
                let Value::Object(obj) = this else {
                    return None;
                };
                self.enter_call().ok()?;
                self.leave_call();
                // BindArgument includes a second tick for initializing
                // the local. A partially funded call must run normally.
                if self.update_plain(obj, f.key_at(*k)?, args.get(*arg as usize)?, 6) {
                    count_event!("receiver_store");
                    return Some(Value::Undefined);
                }
                return None;
            }
            [Instr::BindArgument { arg, local }, Instr::GetLocal(i), Instr::This, Instr::GetProp(k), op, Instr::Return]
                if local == i =>
            {
                let n = number_pair(
                    crate::bytecode::bin_kind(op)?,
                    args.get(*arg as usize)?,
                    &own(*k)?,
                )?;
                (n, 7)
            }
            [Instr::BindArgument { arg, local }, Instr::GetUpvalueChecked(i) | Instr::GetUpvalue(i), Instr::BinOpLocal { op, local: j }, Instr::Dup, Instr::SetUpvalue(to) | Instr::SetUpvalueChecked(to), Instr::Return]
                if local == j && i == to =>
            {
                let mut cell = closure.upvalues.get(*i as usize)?.borrow_mut();
                let n = number_pair(*op, &cell.value, args.get(*arg as usize)?)?;
                if !self.tick_precharged(7) {
                    return None;
                }
                cell.value = n.clone();
                count_event!("capture_update");
                return Some(n);
            }
            _ => return None,
        };
        if !self.tick_precharged(cost) {
            return None;
        }
        count_event!("receiver_leaf");
        Some(value)
    }

    // No vector or CallRequest for a callback or accessor whose entire
    // bytecode is known to complete without a JS re-entry or an exception.
    #[inline(never)]
    fn borrowed_leaf(&mut self, func: &Value, this: &Value, args: &[Value]) -> Option<Value> {
        let Value::Object(o) = func else {
            return None;
        };
        let b = o.try_borrow().ok()?;
        if let ObjectData::Function(FunctionData::Native {
            func,
            magic,
            ctor: CtorKind::None,
        }) = &b.data
        {
            use crate::builtins::number::{atan2, hypot, imul, min_max, pow, unary, unary_value};
            let f = *func;
            let m = *magic;
            drop(b);
            if let [a] = args {
                if f as usize == unary as *const () as usize {
                    let x = a.as_f64()?;
                    self.enter_call().ok()?;
                    let result = unary_value(x, m);
                    self.leave_call();
                    count_event!("direct_unary");
                    return Some(result);
                }
            }
            if args.len() == 2
                && [atan2 as crate::object::NativeFn, imul, min_max, pow, hypot]
                    .iter()
                    .any(|v| *v as usize == f as usize)
                && args.iter().all(Value::is_number)
            {
                self.enter_call().ok()?;
                let result = f(self, this, args, m);
                self.leave_call();
                count_event!("direct_binary");
                return result.ok();
            }
            return crate::builtins::collections::direct_method(self, this, f, m, args);
        }
        let ObjectData::Function(FunctionData::Script { closure, ctor }) = &b.data else {
            return None;
        };
        if *ctor == CtorKind::ClassConstructor || !closure.with_scopes.is_empty() {
            return None;
        }
        // Plain callbacks returning a record of a captured binding do
        // not need a frame. Copy the binding, never the caller's object.
        if let [Instr::NewObject, Instr::GetUpvalue(slot) | Instr::GetUpvalueChecked(slot), Instr::DefineField(field), Instr::Return] =
            closure.func.code.as_slice()
        {
            if leaf_eligible(&closure.func) {
                let key = closure.func.key_at(*field)?.clone();
                let value = closure
                    .upvalues
                    .get(*slot as usize)?
                    .try_borrow()
                    .ok()?
                    .value
                    .clone();
                if value.is_uninitialized() || !self.tick_precharged(4) {
                    return None;
                }
                drop(b);
                let mut o =
                    JsObject::new(ClassId::Object, self.intrinsics.object_prototype.clone());
                o.reserve_properties(1);
                o.props_mut()
                    .insert_fresh(key, Property::data(value, PropFlags::C_W_E));
                count_event!("captured_record");
                return Some(Value::Object(self.alloc_object(o)));
            }
        }
        if let Some(plan) = closure.func.register_code.get(&closure.func.code) {
            if let Some(v) = plan.direct(self, closure, args) {
                return Some(v);
            }
        }
        if closure.func.code.len() > 8 {
            return None;
        }
        let result = if let Some(v) = self.bound_expression(closure, this, args) {
            v
        } else if let Some(v) = self.step_capture(closure) {
            v
        } else {
            let (v, cost) = numeric_leaf(closure, args)?;
            if !self.tick_precharged(cost) {
                return None;
            }
            v
        };
        count_event!("borrowed_leaf");
        Some(result)
    }

    fn string_own(&self, s: &crate::string::JsStr, key: &PropKey) -> Option<Value> {
        let PropKey::Str(name) = key else {
            return None;
        };
        if name.eq_str("length") {
            return Some(Value::number(s.len() as f64));
        }
        self.intrinsics
            .string_prototype
            .as_ref()?
            .borrow()
            .own_value(key, &self.names.length)
            .cloned()
    }

    // Called before copying arguments or constructing the pending call.
    // The escaping closure needs the *cell*, not an entire activation.
    // Only plain arrow factories with no implicit bindings can skip the frame.
    fn capture_argument(&mut self, outer: &Closure, args: &[Value]) -> Option<Value> {
        let f = &outer.func;
        let [Instr::LoadArg(arg), Instr::InitBox(slot), Instr::Closure(i), Instr::Return] =
            f.code.as_slice()
        else {
            return None;
        };
        if !f.is_arrow
            || f.num_boxes != 1
            || *slot != 0
            || f.uses_arguments
            || f.has_direct_eval
            || f.kind.is_generator()
            || f.kind.is_async()
            || outer.home_object.is_some()
            || outer.captured_derived_this.is_some()
            || !outer.with_scopes.is_empty()
        {
            return None;
        }
        let child = f.children.get(*i as usize)?;
        if !child.is_arrow
            || outer.captured_this.is_none()
            || outer.captured_new_target.is_none()
            || !self.tick_precharged(4)
        {
            return None;
        }
        let cell = self.alloc_box(args.get(*arg as usize).cloned().unwrap_or(Value::Undefined));
        let captures = child
            .captures
            .iter()
            .map(|c| match c {
                Capture::Local(_) => cell.clone(),
                Capture::Upvalue(k) => outer.upvalues[*k as usize].clone(),
            })
            .collect();
        count_event!("capture_argument");
        Some(Value::Object(self.make_closure_with(
            child.clone(),
            captures,
            outer.captured_this.clone(),
            outer.captured_new_target.clone(),
        )))
    }

    fn stack_leaf(&mut self, frame: &mut Frame, argc: usize) -> bool {
        let Some(base) = frame.stack.len().checked_sub(argc + 1) else {
            return false;
        };
        let v = {
            let Value::Object(obj) = &frame.stack[base] else {
                return false;
            };
            let b = obj.borrow();
            let ObjectData::Function(FunctionData::Script { closure, ctor }) = &b.data else {
                return false;
            };
            if *ctor == CtorKind::ClassConstructor {
                return false;
            }
            if let Some(v) = closure
                .func
                .register_code
                .get(&closure.func.code)
                .and_then(|plan| plan.direct(self, closure, &frame.stack[base + 1..]))
            {
                v
            } else if closure.func.code.len() > 8 {
                return false;
            } else if let Some(v) = self.capture_argument(closure, &frame.stack[base + 1..]) {
                v
            } else if let Some(v) = self.step_capture(closure) {
                v
            } else if let Some((v, cost)) = numeric_leaf(closure, &frame.stack[base + 1..]) {
                if !self.tick_precharged(cost) {
                    return false;
                }
                count_event!("numeric_leaf");
                v
            } else {
                return false;
            }
        };
        count_event!("stack_leaf");
        frame.stack.truncate(base);
        frame.push(v);
        true
    }

    // Consume only an own data read. Accessors and inherited names keep
    // the original receiver and continue at the first uncharged instruction.
    #[inline]
    fn push_binding(&mut self, frame: &mut Frame, v: Value) {
        if let Value::Object(receiver) = &v {
            if frame.func.register_code.enabled() {
                let (key, cost) = match &frame.func.code[frame.pc..] {
                    [Instr::GetProp(k), ..] => (*k, 1),
                    [Instr::Dup, Instr::GetProp(k), ..] => (*k, 2),
                    _ => return frame.push(v),
                };
                if let Some(hit) = frame
                    .func
                    .key_at(key)
                    .and_then(|k| self.cached_read(frame, receiver, k, frame.pc + cost))
                {
                    if self.tick_precharged(cost as u64) {
                        frame.pc += cost;
                        if cost == 2 {
                            frame.push(v);
                        }
                        count_event!("binding_read");
                        frame.push(hit);
                        return;
                    }
                }
            }
        }
        frame.push(v)
    }

    fn push_read(&mut self, frame: &mut Frame, mut value: Value) {
        // Consecutive reads use the actual receiver and descriptor at each
        // step. A miss leaves the last object on the stack for normal Get.
        while let (Value::Object(o), Some(Instr::GetProp(k))) =
            (&value, frame.func.code.get(frame.pc))
        {
            let Some(next) = frame
                .func
                .key_at(*k)
                .and_then(|key| self.cached_read(frame, o, key, frame.pc + 1))
            else {
                break;
            };
            if !self.tick_precharged(1) {
                break;
            }
            value = next;
            frame.pc += 1;
        }
        // Common numeric accumulation after a local, indexed or chained
        // read. Keep the operands on the ordinary stack at a poll boundary.
        if let [Instr::Add, Instr::SetLocal(slot), ..] = &frame.func.code[frame.pc..] {
            if let Some(sum) = frame
                .stack
                .last()
                .and_then(|x| number_pair(BinKind::Add, x, &value))
            {
                if !frame.locals[*slot as usize].is_uninitialized() && self.tick_precharged(2) {
                    frame.stack.pop();
                    frame.locals[*slot as usize] = sum;
                    frame.pc += 2;
                    return;
                }
            }
        }
        frame.push(value);
    }

    #[inline]
    fn cached_read(
        &mut self,
        frame: &Frame,
        obj: &Gc<JsObject>,
        key: &PropKey,
        pc: usize,
    ) -> Option<Value> {
        let slot = (pc ^ ((Ptr::as_ptr(&frame.func) as usize) >> 5)) & 255;
        obj.borrow().lookup_cached(
            key,
            &self.names.length,
            &mut self.read_cache[slot],
            &mut self.layout_slots,
        )
    }

    // Consume just the local comparison after an increment and jump.
    // There is no speculative loop body. On a poll boundary the PC
    // remains on the first uncharged read and the step is already visible.
    #[inline]
    fn local_condition(&mut self, f: &mut Frame, slot: u16) {
        use Instr::*;
        let Some(
            [GetLocal(k) | GetLocalChecked(k), rhs, BranchCmp {
                op,
                on_true,
                target,
            }, ..],
        ) = f.func.code.get(f.pc..)
        else {
            return;
        };
        if *k != slot {
            return;
        }
        let Value::Int(x) = f.locals[slot as usize] else {
            return;
        };
        let y = match rhs {
            Int(y) => *y,
            GetLocal(j) | GetLocalChecked(j) => {
                let Some(Value::Int(y)) = f.locals.get(*j as usize) else {
                    return;
                };
                *y
            }
            _ => return,
        };
        if self.tick_precharged(3) {
            f.pc = if int_cmp(*op, x, y) == *on_true {
                *target as usize
            } else {
                f.pc + 3
            };
            count_event!("step_condition");
        }
    }

    // Consume just one already-yielded callback. Do not hoist a
    // closure, an upvalue or the next element past an observable call.
    fn apply_iterated_function(&mut self, frame: &mut Frame, item: &Value) -> bool {
        use Instr::*;
        let Value::Object(fun) = item else {
            return false;
        };
        let [InitLocal(dst), GetLocal(a) | GetLocalChecked(a), GetLocal(fn_slot) | GetLocalChecked(fn_slot), GetLocal(x) | GetLocalChecked(x), transform, Call(1), combine, SetLocal(out), ..] =
            &frame.func.code[frame.pc..]
        else {
            return false;
        };
        if dst != fn_slot || dst == a || dst == x || a != out {
            return false;
        }
        let evaluate = || {
            let argument = frame.locals.get(*x as usize)?;
            let value = match transform {
                BinOpInt { op, imm } => number_pair(*op, argument, &Value::Int(*imm))?,
                BinOpConst { op, index } => {
                    number_pair(*op, argument, frame.func.constants.get(*index as usize)?)?
                }
                _ => return None,
            };
            let b = fun.try_borrow().ok()?;
            let ObjectData::Function(FunctionData::Script {
                closure,
                ctor: CtorKind::Constructor | CtorKind::None,
            }) = &b.data
            else {
                return None;
            };
            if !closure.with_scopes.is_empty() {
                return None;
            }
            let (result, cost) = numeric_leaf(closure, &[value])?;
            let acc = frame.locals.get(*a as usize)?;
            Some((
                number_pair(crate::bytecode::bin_kind(combine)?, acc, &result)?,
                cost,
            ))
        };
        let Some((value, cost)) = evaluate() else {
            return false;
        };
        if !self.tick_precharged(8 + cost) {
            return false;
        }
        frame.locals[*dst as usize] = item.clone();
        frame.locals[*out as usize] = value;
        frame.pc += 8;
        count_event!("iterated_call");
        true
    }

    // Evaluate a numeric projection only when every lookup is an own
    // data property. Never cache the handler, target or capture across
    // calls. Frozen fields must go through the full Proxy invariant check.
    fn projected_number(&mut self, object: &Gc<JsObject>, key: &PropKey) -> Option<(Value, u64)> {
        use Instr::*;
        let PropKey::Str(name) = key else { return None };
        let proxy = object.try_borrow().ok()?;
        let ObjectData::Proxy(Some((target, handler))) = &proxy.data else {
            return None;
        };
        let target = target.try_borrow().ok()?;
        let handler = handler.try_borrow().ok()?;
        if [&*target, &*handler]
            .into_iter()
            .any(|obj| obj.class != ClassId::Object || !matches!(obj.data, ObjectData::None))
        {
            return None;
        }
        let field = target.props().borrowed_name(name)?;
        if !field.flags.writable() {
            return None;
        }
        let value = field.as_data()?;
        if !value.is_number() {
            return None;
        }
        let trap = handler
            .props()
            .borrowed_name(&self.names.get)?
            .as_data()?
            .as_object()?
            .try_borrow()
            .ok()?;
        let ObjectData::Function(FunctionData::Script {
            closure,
            ctor: CtorKind::None | CtorKind::Constructor,
        }) = &trap.data
        else {
            return None;
        };
        if !leaf_eligible(&closure.func) || !closure.with_scopes.is_empty() {
            return None;
        }
        let [BindArgument { arg: 0, local: a }, BindArgument { arg: 1, local: b }, GetLocal(x), GetLocal(y), GetPropDyn, rest @ ..] =
            closure.func.code.as_slice()
        else {
            return None;
        };
        if a == b || a != x || b != y {
            return None;
        }
        // Each BindArgument retains both logical steps.
        let result = match rest {
            [Return] => (value.clone(), 8),
            [GetUpvalue(slot) | GetUpvalueChecked(slot), op, Return] => {
                let captured = closure.upvalues.get(*slot as usize)?.try_borrow().ok()?;
                (
                    number_pair(crate::bytecode::bin_kind(op)?, value, &captured.value)?,
                    10,
                )
            }
            _ => return None,
        };
        self.enter_call().ok()?;
        self.leave_call();
        Some(result)
    }

    /// Execute numeric runs directly from the local slots. The original
    /// instructions remain valid entry points for branches and interruptions.
    /// Only commit after all guards, including the entire tick cost, pass.
    fn local_expression(&mut self, frame: &mut Frame, i: u16, depth: usize) -> bool {
        let code = &frame.func.code[frame.pc..];
        let left = &frame.locals[i as usize];
        match code {
            [Instr::Int(_), _, Instr::JumpIfFalseKeep(_), ..]
                if frame.func.register_code.enabled() =>
            {
                let Some((stop, cursor)) = self.guarded_index_scan(frame, i) else {
                    return false;
                };
                frame.locals[i as usize] = Value::Int(cursor);
                frame.pc = stop;
            }
            [Instr::BinOpInt { op, imm }, Instr::Int(y), Instr::BranchCmp {
                op: cmp,
                on_true,
                target,
            }, ..]
                if frame.func.register_code.enabled() =>
            {
                let Value::Int(x) = left else { return false };
                let Some(v) = crate::bytecode::int_binop(*op, *x, *imm) else {
                    return false;
                };
                if !self.tick_precharged(3) {
                    return false;
                }
                frame.pc = if int_cmp(*cmp, v, *y) == *on_true {
                    *target as usize
                } else {
                    frame.pc + 3
                };
                count_event!("computed_branch");
            }
            [Instr::BinOpInt { op, imm }, Instr::BinOpInt { op: op2, imm: k }, tail @ ..]
                if frame.func.register_code.enabled() =>
            {
                let Some(v) = number_pair(*op, left, &Value::Int(*imm))
                    .and_then(|v| number_pair(*op2, &v, &Value::Int(*k)))
                else {
                    return false;
                };
                if let [Instr::InitLocal(to), ..] = tail {
                    if !self.tick_precharged(3) {
                        return false;
                    }
                    frame.locals[*to as usize] = v;
                    frame.pc += 3;
                } else {
                    if !self.tick_precharged(2) {
                        return false;
                    }
                    frame.push(v);
                    frame.pc += 2;
                }
            }
            [Instr::Int(y), Instr::BranchCmp {
                op,
                on_true,
                target,
            }, ..] => {
                let Value::Int(x) = left else { return false };
                if !self.tick_precharged(2) {
                    return false;
                }
                frame.pc = if int_cmp(*op, *x, *y) == *on_true {
                    *target as usize
                } else {
                    frame.pc + 2
                };
                count_event!("constant_branch");
            }
            [Instr::ToNumeric, a, b, Instr::SetLocal(to), Instr::JumpIfFalse(target), ..]
                if i == *to =>
            {
                let Value::Int(n) = left else { return false };
                let (up, postfix) = match (a, b) {
                    (Instr::Dup, Instr::Step(up)) => (*up, true),
                    (Instr::Step(up), Instr::Dup) => (*up, false),
                    _ => return false,
                };
                let Some(next) = n.checked_add(if up { 1 } else { -1 }) else {
                    return false;
                };
                if !self.tick_precharged(5) {
                    return false;
                }
                let test = if postfix { *n } else { next };
                frame.locals[i as usize] = Value::Int(next);
                frame.pc = if test == 0 {
                    *target as usize
                } else {
                    frame.pc + 5
                };
                count_event!("step_branch");
            }
            [op, Instr::SetLocal(to), ..] if *to == i => {
                let pair = match *op {
                    Instr::BinOpInt { op, imm } => number_pair(op, left, &Value::Int(imm)),
                    Instr::BinOpLocal { op, local } => frame
                        .locals
                        .get(local as usize)
                        .and_then(|v| number_pair(op, left, v)),
                    Instr::BinOpConst { op, index } => frame
                        .func
                        .constants
                        .get(index as usize)
                        .and_then(|v| number_pair(op, left, v)),
                    _ => None,
                };
                let Some(v) = pair else { return false };
                if !self.tick_precharged(2) {
                    return false;
                }
                frame.locals[i as usize] = v;
                frame.pc += 2;
                count_event!("scalar_register");
            }
            [Instr::ToNumeric, Instr::Step(up), Instr::SetLocal(to), ..] if *to == i => {
                let Value::Int(n) = left else { return false };
                let Some(next) = n.checked_add(if *up { 1 } else { -1 }) else {
                    return false;
                };
                if !self.tick_precharged(3) {
                    return false;
                }
                frame.locals[i as usize] = Value::Int(next);
                frame.pc += 3;
                if let Some(&Instr::Jump(target)) = frame.func.code.get(frame.pc) {
                    if self.tick_precharged(1) {
                        let back = frame.pc;
                        frame.pc = target as usize;
                        if frame.pc < back
                            && depth < MIN_CALL_DEPTH
                            && frame.rejected_loop as usize != back
                        {
                            counting::resume(self, frame, back)
                        }
                        if frame.func.register_code.enabled() && frame.pc == target as usize {
                            self.local_condition(frame, i);
                        }
                    }
                }
                count_event!("local_step");
            }
            [Instr::GetLocal(j) | Instr::GetLocalChecked(j), op, tail @ ..] => {
                let Some(right) = frame.locals.get(*j as usize) else {
                    return false;
                };
                if let (Value::Object(obj), Instr::GetLocalChecked(idx) | Instr::GetLocal(idx)) =
                    (right, op)
                {
                    if !frame.func.register_code.enabled() {
                        return false;
                    }
                    let Some((pc, v, cursor)) = self.indexed_pair(frame, left, obj, *idx, tail)
                    else {
                        return false;
                    };
                    frame.pc = pc;
                    if let Some(next) = cursor {
                        frame.locals[*idx as usize] = Value::Int(next);
                    }
                    if let Some(value) = v {
                        frame.push(value)
                    }
                } else if let (
                    Value::Object(obj),
                    Instr::GetProp(k),
                    [bin, Instr::SetLocal(to), ..],
                ) = (right, op, tail)
                {
                    if *to != i {
                        return false;
                    }
                    let Some(kind) = crate::bytecode::bin_kind(bin) else {
                        return false;
                    };
                    let Some(key) = frame.func.key_at(*k) else {
                        return false;
                    };
                    let (rhs, extra) =
                        if let Some(v) = self.cached_read(frame, obj, key, frame.pc + 2) {
                            (v, 0)
                        } else if depth < MIN_CALL_DEPTH && frame.func.register_code.enabled() {
                            let Some(v) = self.projected_number(obj, key) else {
                                return false;
                            };
                            v
                        } else {
                            return false;
                        };
                    let Some(result) = number_pair(kind, left, &rhs) else {
                        return false;
                    };
                    if !self.tick_precharged(4 + extra) {
                        return false;
                    }
                    frame.locals[i as usize] = result;
                    frame.pc += 4;
                    count_event!("property_accumulate");
                } else if let Instr::BranchCmp {
                    op,
                    on_true,
                    target,
                } = op
                {
                    let (Value::Int(x), Value::Int(y)) = (left, right) else {
                        return false;
                    };
                    if !self.tick_precharged(2) {
                        return false;
                    }
                    frame.pc = if int_cmp(*op, *x, *y) == *on_true {
                        *target as usize
                    } else {
                        frame.pc + 2
                    };
                    count_event!("local_branch");
                } else {
                    let Some(kind) = crate::bytecode::bin_kind(op) else {
                        return false;
                    };
                    let Some(result) = number_pair(kind, left, right) else {
                        return false;
                    };
                    if matches!(tail.first(),Some(Instr::SetLocal(to)) if *to==i) {
                        if !self.tick_precharged(3) {
                            return false;
                        }
                        frame.locals[i as usize] = result;
                        frame.pc += 3;
                        count_event!("local_update");
                    } else {
                        if !self.tick_precharged(2) {
                            return false;
                        }
                        frame.push(result);
                        frame.pc += 2;
                        count_event!("local_pair");
                    }
                }
            }
            _ => return false,
        }
        true
    }

    fn step(&mut self, frame: &mut Frame, instr: Instr) -> JsResult<Flow> {
        count_event!("secondary_dispatch");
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
            Instr::DupReference => {
                let n = frame.stack.len();
                if frame.stack[n - 2].is_nullish() {
                    return self.throw_type("cannot read property of null or undefined");
                }
                // Primitive names have no observable conversion. Keep small
                // integers unboxed for the dense-element read and write.
                if frame.stack[n - 1].is_object() {
                    let key = self.to_property_key(&frame.stack[n - 1])?;
                    frame.stack[n - 1] = key.to_value();
                }
                frame.push(frame.stack[n - 2].clone());
                frame.push(frame.stack[n - 1].clone());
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
                self.reset_binding(&mut frame.boxes[i as usize]);
            }
            Instr::BindArgument { arg, local } => {
                if !self.tick() {
                    return Err(self.instruction_limit());
                }
                let v = frame
                    .args
                    .get(arg as usize)
                    .cloned()
                    .unwrap_or(Value::Undefined);
                release(core::mem::replace(&mut frame.locals[local as usize], v));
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
            Instr::SetUpvalue(i) | Instr::SetUpvalueChecked(i) => {
                let v = frame.pop();
                let mut cell = frame.closure.upvalues[i as usize].borrow_mut();
                if matches!(instr, Instr::SetUpvalueChecked(_)) && cell.value.is_uninitialized() {
                    return Err(
                        self.reference_error("cannot access a binding before it is initialised")
                    );
                }
                cell.value = v;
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
                // Keep the normal native trace, stack and callee handling.
                // Arguments remain rooted in the current frame for the call.
                if let Some(base) = frame.stack.len().checked_sub(argc as usize + 2) {
                    let native = match &frame.stack[base + 1] {
                        Value::Object(o) => match &o.borrow().data {
                            ObjectData::Function(FunctionData::Native { func, magic, ctor })
                                if *ctor != CtorKind::ClassConstructor =>
                            {
                                Some((*func, *magic))
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(method) = native {
                        // Both handles are consumed even on an exception.
                        // Move them into invoke_native and leave the argument
                        // slice in place. Do not move anything on a guard miss.
                        let callee =
                            core::mem::replace(&mut frame.stack[base + 1], Value::Undefined);
                        let receiver = core::mem::replace(&mut frame.stack[base], Value::Undefined);
                        let result = self.invoke_native(
                            callee,
                            receiver,
                            &frame.stack[base + 2..],
                            Value::Undefined,
                            method,
                            false,
                        );
                        // A transient callback can release its shell even if
                        // the outer frame still owns the captured bindings.
                        // The result or retained callback disqualifies reuse.
                        if argc > 0 && self.spare_arrow.is_none() && result.is_ok() {
                            if let Value::Object(arg) = &frame.stack[base + 2] {
                                if arg.borrow().class == ClassId::BytecodeFunction
                                    && self.heap.owns_unique(arg)
                                {
                                    let mut obj = arg.borrow_mut();
                                    if matches!(&obj.data, ObjectData::Function(FunctionData::Script {closure,..}) if closure.func.is_arrow)
                                        && obj.clear_arrow()
                                    {
                                        self.spare_arrow = Some(arg.clone());
                                    }
                                }
                            }
                        }
                        frame.stack.truncate(base);
                        frame.push(result?);
                        count_event!("borrowed_method");
                        return Ok(Flow::Next);
                    }
                }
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
            | Instr::DefineStaticField(_)
            | Instr::DefineAccessor { .. }
            | Instr::DefineAccessorDyn { .. }
            | Instr::NewObject
            | Instr::ObjectLiteral(_)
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
            | Instr::DefinePrivate { .. }
            | Instr::HasPrivate => return self.step_prop(frame, instr),

            Instr::Add
            | Instr::Sub
            | Instr::Mul
            | Instr::Div
            | Instr::Mod
            | Instr::Pow
            | Instr::Neg
            | Instr::ToNumber
            | Instr::ToNumeric
            | Instr::DirectEval { .. }
            | Instr::Step(_)
            | Instr::Not
            | Instr::ToBoolean
            | Instr::BitNot
            | Instr::BinOpLocal { .. }
            | Instr::BinOpConst { .. }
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
            | Instr::RequireObjectCoercible
            | Instr::ToObject => return self.step_oper(frame, instr),

            Instr::CallSpread
            | Instr::CallMethodSpread
            | Instr::New(_)
            | Instr::NewSpread
            | Instr::Return
            | Instr::ReturnUndefined
            | Instr::Closure(_)
            | Instr::SetFunctionNameDyn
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
            | Instr::DelegateStart
            | Instr::DelegateStep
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
            | Instr::GeneratorStart
            | Instr::Yield
            | Instr::Await
            | Instr::PushWithScope
            | Instr::PopWithScope
            | Instr::GetResolvedWith(_)
            | Instr::DeleteGlobalBinding(_)
            | Instr::GetWithBinding(_)
            | Instr::SetWithBinding(_)
            | Instr::SetResolvedWith(_)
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
                if obj.is_nullish() {
                    return self.throw_type("cannot access property of null or undefined");
                }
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
                if obj.is_nullish() {
                    return self.throw_type("cannot access property of null or undefined");
                }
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
            Instr::DefineStaticField(index) => {
                let value = frame.pop();
                let key = match index {
                    Some(i) => PropKey::from_string(&self.const_string(frame, i)?),
                    None => self.to_property_key(&frame.pop())?,
                };
                let Value::Object(o) = frame.peek() else {
                    return self.throw_type("expected a class constructor");
                };
                let desc = crate::object::PropertyDescriptor {
                    value: Some(value),
                    writable: Some(true),
                    enumerable: Some(true),
                    configurable: Some(true),
                    ..Default::default()
                };
                self.define_property(&o, &key, desc, true)?;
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
                if matches!(&key,PropKey::Sym(s) if s.kind==crate::symbol::SymbolKind::Private) {
                    let mut b = o.borrow_mut();
                    if let Some(existing) = b.props_mut().get_mut(&key) {
                        let PropValue::Accessor(pair) = &mut existing.value else {
                            return self.throw_type("duplicate private member");
                        };
                        let slot = if is_getter {
                            &mut pair.get
                        } else {
                            &mut pair.set
                        };
                        if slot.is_some() {
                            return self.throw_type("private accessor already initialized");
                        }
                        *slot = Some(f);
                    } else {
                        let (get, set) = if is_getter {
                            (Some(f), None)
                        } else {
                            (None, Some(f))
                        };
                        b.props_mut()
                            .insert_fresh(key, Property::accessor(get, set, PropFlags::NONE));
                    }
                } else {
                    self.merge_class_accessor(&o, key, f, is_getter);
                }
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
                let re = self.regexp_literal(pattern, flags)?;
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
                // Borrow the slot until the value or getter has been copied.
                // Never clone an accessor pair or hold a borrow across JS.
                let b = o.borrow();
                let v = match b.props().borrowed_symbol(sym).map(|p| &p.value) {
                    Some(PropValue::Value(v)) => v.clone(),
                    Some(PropValue::Accessor(pair)) => {
                        let Some(getter) = pair.get.clone() else {
                            return self.throw_type("private member has no getter");
                        };
                        drop(b);
                        self.call(getter, obj, &[])?
                    }
                    None => return self.throw_type("no such private member on this object"),
                };
                frame.push(v);
            }
            Instr::SetPrivate => {
                let value = frame.pop();
                let key = frame.pop();
                let obj = frame.pop();
                let (Value::Sym(sym), Value::Object(o)) = (key, &obj) else {
                    return self.throw_type("invalid private member write");
                };
                let k = PropKey::Sym(sym);
                let setter = {
                    let mut b = o.borrow_mut();
                    let Some(prop) = b.props_mut().get_mut(&k) else {
                        return self.throw_type("no such private member on this object");
                    };
                    let writable = prop.flags.writable();
                    match &mut prop.value {
                        PropValue::Value(slot) if writable => {
                            *slot = value.clone();
                            None
                        }
                        PropValue::Accessor(pair) if pair.set.is_some() => pair.set.clone(),
                        _ => return self.throw_type("private member is not writable"),
                    }
                };
                if let Some(setter) = setter {
                    self.call(setter, obj, &[value])?;
                }
            }
            Instr::DefinePrivate { method } => {
                let value = frame.pop();
                let key = frame.pop();
                let obj = frame.peek();
                let (Value::Sym(sym), Value::Object(o)) = (&key, &obj) else {
                    return self.throw_type("cannot define a private member here");
                };
                let mut b = o.borrow_mut();
                if b.props().borrowed_symbol(sym).is_some() {
                    return self.throw_type("private member already initialized");
                }
                let flags = if method {
                    PropFlags::NONE
                } else {
                    PropFlags::WRITABLE
                };
                b.props_mut()
                    .insert_fresh(PropKey::Sym(sym.clone()), Property::data(value, flags));
            }
            Instr::HasPrivate => {
                let key = frame.pop();
                let obj = frame.pop();
                let Value::Object(o) = obj else {
                    return self.throw_type("right operand of private in must be an object");
                };
                let present = matches!(key,Value::Sym(sym) if o.borrow().props().borrowed_symbol(&sym).is_some());
                frame.push(Value::Bool(present));
            }
            Instr::ObjectLiteral(n) => {
                let o = self.new_object();
                o.borrow_mut().reserve_properties(n as usize);
                frame.push(Value::Object(o));
            }
            Instr::NewObject => {
                let o = self.new_object();
                frame.push(Value::Object(o));
            }
            Instr::NewArray => {
                if registers::store(self, frame) {
                    return Ok(Flow::Next);
                }
                if frame.func.register_code.enabled() {
                    if let Some((skip, values)) = self.dense_literal(frame) {
                        let a = self.new_array_from(values);
                        frame.pc += skip;
                        frame.push(Value::Object(a));
                        return Ok(Flow::Next);
                    }
                }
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
                    if a.dense {
                        a.elements.extend(items);
                        a.length = a.elements.len() as u32;
                    } else {
                        let start = a.length;
                        a.length = start
                            .checked_add(items.len() as u32)
                            .ok_or_else(|| self.range_error("invalid array length"))?;
                        for (i, value) in items.into_iter().enumerate() {
                            b.props_mut().insert(
                                PropKey::Index(start + i as u32),
                                Property::data(value, PropFlags::C_W_E),
                            );
                        }
                    }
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
            Instr::BinOpConst { op, index } => {
                let a = frame.pop();
                let b = &frame.func.constants[index as usize];
                let v = self.binop(op, &a, b)?;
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
            Instr::DirectEval {
                scope,
                argc,
                spread,
            } => {
                let args = if spread {
                    self.array_to_vec(&frame.pop())
                } else {
                    frame.stack.split_off(frame.stack.len() - argc as usize)
                };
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
                    let scope = self.alloc_object(JsObject::new(ClassId::Object, None));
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
                        allows_new_target: descriptor.allows_new_target,
                        in_initializer: descriptor.in_initializer,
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
                    captured_constructor: frame.closure.captured_constructor.clone(),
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
                frame.push(Value::number(self.to_number(&a)?));
            }
            Instr::ToNumeric => {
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
            Instr::RequireObjectCoercible => {
                if frame.peek().is_nullish() {
                    return self.throw_type("cannot destructure null or undefined");
                }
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
                // An exact intrinsic and a single integral size require no
                // coercion, options lookup, or derived newTarget. Keep both
                // resource charging and allocation observable.
                if argc == 1 {
                    use crate::builtins::typedarray as ta;
                    if let [.., Value::Object(c), Value::Int(n)] = &frame.stack[..] {
                        let len = *n as usize;
                        if len <= ta::MAX_BUFFER_LENGTH
                            && matches!(&c.borrow().data,
                            ObjectData::Function(FunctionData::Native { func, magic: 0, ctor: CtorKind::Constructor })
                            if *func as usize == ta::buffer_constructor as *const () as usize)
                        {
                            self.enter_call()?;
                            let buffer = self.try_new_array_buffer(len, false);
                            self.leave_call();
                            let Some(buf) = buffer else {
                                return self.throw_internal("out of memory");
                            };
                            frame.stack.truncate(frame.stack.len() - 2);
                            // This is a fresh object. Honor any replacement of
                            // the prototype getter and charge the read itself.
                            let direct = if let Some(Instr::GetProp(k)) =
                                frame.func.code.get(frame.pc)
                            {
                                frame.func.key_at(*k).is_some_and(|key| {
                                    self.intrinsics.array_buffer_prototype.as_ref().is_some_and(|p| {
                                        let p=p.borrow();
                                        let Some(crate::object::PropValue::Accessor(a)) = p.props().get(key).map(|v|&v.value) else {return false};
                                        a.get.as_ref().and_then(Value::as_object).is_some_and(|get|matches!(&get.borrow().data,
                                            ObjectData::Function(FunctionData::Native{func,..}) if *func as usize==ta::buffer_byte_length as *const () as usize))
                                    })
                                })
                            } else {
                                false
                            };
                            if direct && self.tick_precharged(1) {
                                self.enter_call()?;
                                self.leave_call();
                                frame.pc += 1;
                                frame.stack.push(Value::number(len as f64));
                            } else {
                                frame.stack.push(Value::Object(buf));
                            }
                            return Ok(Flow::Next);
                        }
                    }
                }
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
                let parent = active_constructor(frame).and_then(|f| f.borrow().proto().cloned());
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
                // Recycle only the empty vector. Capture descriptors always
                // resolve against the current frame and its parent closure.
                let mut upvalues = if !child.captures.is_empty()
                    && self.spare_capture.is_empty()
                    && self.spare_capture.capacity() >= child.captures.len()
                {
                    core::mem::take(&mut self.spare_capture)
                } else {
                    Vec::with_capacity(child.captures.len())
                };
                upvalues.extend(child.captures.iter().map(|c| match c {
                    Capture::Local(slot) => frame.boxes[*slot as usize].clone(),
                    Capture::Upvalue(slot) => frame.closure.upvalues[*slot as usize].clone(),
                }));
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
                            if enclosing_derived_this.is_some() {
                                c.captured_constructor = active_constructor(frame).cloned();
                            }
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

            Instr::SetFunctionName(_) | Instr::SetFunctionNameDyn => {
                let name = if let Instr::SetFunctionName(i) = instr {
                    self.const_string(frame, i)?
                } else {
                    // ToPropertyKey has already run before the method was created.
                    let key = self.to_property_key(&frame.stack[frame.stack.len() - 2])?;
                    match key {
                        PropKey::Str(s) => s,
                        _ => self.intern(&self.key_display(&key)),
                    }
                };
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
                let source = if obj.is_nullish() {
                    None
                } else {
                    Some(self.to_object(&obj)?)
                };
                frame.iterators.push(IterState::ForIn(Box::new(Enumeration {
                    source,
                    keys: None,
                    seen: crate::sys::HashSet::new(),
                    levels: 0,
                })));
                // The handle is the iterator's index in the frame's table.
                frame.push(Value::Int((frame.iterators.len() - 1) as i32));
            }
            Instr::ForInNext(done) => {
                let handle = frame.peek();
                let Value::Int(h) = handle else {
                    return self.throw_type("corrupt for-in state");
                };
                let IterState::ForIn(state) = &mut frame.iterators[h as usize] else {
                    return self.throw_type("corrupt for-in state");
                };
                if let Some(k) = self.next_for_in_key(state)? {
                    frame.push(k)
                } else {
                    frame.pc = done as usize
                }
            }
            Instr::IterStart => {
                let iterable = frame.pop();
                let state = self.make_iterator(&iterable)?;
                frame.iterators.push(state);
                frame.push(Value::Int((frame.iterators.len() - 1) as i32));
            }
            Instr::DelegateStart => return self.start_delegation(frame),
            Instr::DelegateStep => return self.delegate_step(frame),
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
                if let Value::Int(h) = frame.pop() {
                    let slot = h as usize;
                    let pending = match frame.iterators.get(slot) {
                        Some(IterState::Iterator {
                            iterator,
                            done: false,
                            ..
                        }) => Some(iterator.clone()),
                        Some(IterState::LiveArray {
                            source,
                            index: Some(i),
                        }) if crate::builtins::array::needs_close(self) => Some(
                            crate::builtins::array::values_at(self, source.clone(), u64::from(*i)),
                        ),
                        _ => None,
                    };
                    if slot.checked_add(1) == Some(frame.iterators.len()) {
                        frame.iterators.pop();
                    }
                    if let Some(it) = pending {
                        let throwing = matches!(frame.pending, Pending::Throw(_))
                            && matches!(frame.func.code.get(frame.pc), Some(Instr::FinallyEnd));
                        crate::builtins::iterator::close(self, &it, throwing)?;
                    }
                }
            }

            // ---- miscellaneous ------------------------------------------
            Instr::GeneratorStart => return Ok(Flow::Yield(Value::Undefined)),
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
            Instr::DeleteGlobalBinding(i) => {
                let key = self.const_key(frame, i)?;
                let name = self.const_string(frame, i)?;
                let ok = !self.has_global_lexical(&name)
                    && self.delete_property(&self.global(), &key, false)?;
                frame.push(Value::Bool(ok));
            }
            Instr::GetWithBinding(i) | Instr::GetResolvedWith(i) => {
                // The key was worked out when this instruction was compiled;
                // rebuilding it would scan the name and take a reference to it
                // for nothing.
                let name = self.const_string(frame, i)?;
                let key = self.const_key(frame, i)?;
                let found = if matches!(instr, Instr::GetResolvedWith(_)) {
                    Some(frame.pop())
                } else {
                    let mut resolved = None;
                    for scope in frame.with_scopes.iter().rev() {
                        if let Value::Object(o) = scope {
                            if self.has_property(o, &key)? && !self.is_unscopable(o, &key)? {
                                resolved = Some(scope.clone());
                                break;
                            }
                        }
                    }
                    resolved
                };
                match found {
                    Some(scope) => {
                        // @@unscopables may delete the property after HasBinding.
                        let Value::Object(obj) = &scope else {
                            return Err(self.reference_error("missing binding environment"));
                        };
                        if !self.has_property(obj, &key)? && frame.func.is_strict {
                            return Err(self.reference_error("binding no longer exists"));
                        }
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
            Instr::SetResolvedWith(i) => {
                let key = self.const_key(frame, i)?;
                let target = frame.pop();
                let v = frame.pop();
                let strict = frame.func.is_strict;
                let Value::Object(obj) = &target else {
                    return Err(self.reference_error("missing binding environment"));
                };
                if !self.has_property(obj, &key)? && strict {
                    return Err(self.reference_error("binding no longer exists"));
                }
                self.set_property(&target, &key, v, strict)?;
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
                let v = if let Some(cell) = &frame.derived_this {
                    let v = cell.borrow().value.clone();
                    if v.is_uninitialized() {
                        return Err(self.reference_error("this is not initialized"));
                    }
                    v
                } else {
                    frame.this.clone()
                };
                frame.push(v)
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
        if self.spare_args.len() < MAX_SPARE_FRAMES && args.capacity() <= 256 {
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
        match n {
            0 => {}
            1 => args.push(frame.pop()),
            2 => {
                let second = frame.pop();
                args.push(frame.pop());
                args.push(second);
            }
            _ => args.extend(frame.stack.drain(at..)),
        }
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
        let base = self.get_prototype_of(home)?;
        if base.is_none() {
            return self.throw_type("cannot access super on a null prototype");
        }
        Ok(base)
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

    fn next_for_in_key(&mut self, state: &mut Enumeration) -> JsResult<Option<Value>> {
        while let Some(o) = &state.source {
            if state.keys.is_none() {
                // A proxy may report a cyclic or unbounded prototype chain.
                if state.levels >= 65536 {
                    return self.throw_range("too many prototype levels");
                }
                state.levels += 1;
                // The usual terminal Object.prototype has no enumerable
                // names. Check its current contents, not an assumed shape:
                // inherited keys may have been added since the last yield.
                let empty_tail = {
                    let obj = o.borrow();
                    obj.class == ClassId::Object
                        && matches!(obj.data, ObjectData::None)
                        && obj.proto().is_none()
                        && obj
                            .props()
                            .iter()
                            .all(|(k, p)| k.is_symbol() || !p.flags.enumerable())
                };
                if empty_tail {
                    state.source = None;
                    return Ok(None);
                }
                let mut keys = self.own_property_keys(o)?;
                keys.reverse();
                state.keys = Some(keys);
            }
            let keys = state.keys.as_mut().unwrap();
            while let Some(k) = keys.pop() {
                let Some(text) = k.to_js_string() else {
                    continue;
                };
                if state.seen.contains(&text) {
                    continue;
                }
                let plain = {
                    let obj = o.borrow();
                    (obj.class == ClassId::Object && matches!(obj.data, ObjectData::None))
                        .then(|| obj.props().get(&k).map(|p| p.flags))
                };
                let Some(flags) = (match plain {
                    Some(flags) => flags,
                    None => self.get_own_property(o, &k)?.map(|p| p.flags),
                }) else {
                    continue;
                };
                // Even a non-enumerable property shadows inherited names.
                state.seen.insert(text.clone());
                if flags.enumerable() {
                    return Ok(Some(Value::Str(text)));
                }
            }
            state.source = self.get_prototype_of(o)?;
            state.keys = None;
        }
        Ok(None)
    }

    /// Set up iteration over `iterable`.
    fn make_iterator(&mut self, iterable: &Value) -> JsResult<IterState> {
        if let Value::Object(source) = iterable {
            let b = source.borrow();
            if b.class == ClassId::Array
                && b.array().is_some_and(|a| a.dense)
                && crate::builtins::array::standard_iteration(self, &b)
            {
                return Ok(IterState::LiveArray {
                    source: source.clone(),
                    index: Some(0),
                });
            }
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
        if !iterator.is_object() {
            return self.throw_type("iterator must be an object");
        }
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
            Call(Value, Value),
        }
        let step = match &mut frame.iterators[handle] {
            IterState::ForIn(state) => return self.next_for_in_key(state),
            IterState::LiveArray { source, index } => {
                let Some(i) = index.take() else {
                    return Ok(None);
                };
                if source.borrow().array().map_or(true, |a| i >= a.length) {
                    return Ok(None);
                }
                let v = self.get_property(&Value::Object(source.clone()), &PropKey::Index(i))?;
                *index = Some(i + 1);
                Step::Value(v)
            }
            IterState::Iterator {
                iterator,
                next,
                done,
                ..
            } => {
                if *done {
                    return Ok(None);
                }
                // An abrupt completion of next, done or value must not
                // cause IteratorClose. Re-enable close after a good step.
                *done = true;
                Step::Call(next.clone(), iterator.clone())
            }
        };

        match step {
            Step::Value(v) => Ok(Some(v)),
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
                if let IterState::Iterator { done, .. } = &mut frame.iterators[handle] {
                    *done = false;
                }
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
                // This immediate drain cannot call back between dense reads.
                IterState::LiveArray { source, .. } => {
                    let b = source.borrow();
                    let a = b.array().expect("validated array");
                    if a.elements.len() == a.length as usize {
                        return Ok(a.elements.clone());
                    }
                    drop(b);
                    let mut i = 0;
                    while source.borrow().array().is_some_and(|a| i < a.length) {
                        out.push(self.get_property(iterable, &PropKey::Index(i))?);
                        i += 1;
                    }
                    return Ok(out);
                }
                IterState::ForIn(_) => unreachable!("make_iterator does not enumerate keys"),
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
            Some(this) if !returned.is_object() => match &frame.derived_this {
                Some(cell) if cell.borrow().value.is_object() => cell.borrow().value.clone(),
                _ => this,
            },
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
        if self.spare_args.len() < MAX_SPARE_FRAMES && frame.args.capacity() <= 256 {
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
                delegation,
                rejected_loop,
                return_ticks,
            } = &mut *frame;
            *pc = 0;
            // Clearing drops what the call left behind; the capacity stays.
            stack.clear();
            locals.clear();
            for cell in boxes.drain(..) {
                if self.spare_bindings.len() < 64 && cell.private_to_frame() {
                    cell.borrow_mut().value = Value::Uninitialized;
                    self.spare_bindings.push(cell);
                }
            }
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
            *delegation = None;
            *rejected_loop = 0;
            *return_ticks = 0;
            *closure = self.blank_closure.clone();
            *func = self.blank_func.clone();
        }
        self.spare_frames.push(frame);
    }
}

/// Keep `ArrayData` reachable for the array fast paths above.
const _: Option<ArrayData> = None;

/// Only primitive numbers qualify. Leave string concatenation, coercion,
/// BigInt and all observable conversions to the generic interpreter.
#[inline]
fn int_cmp(op: CmpOp, x: i32, y: i32) -> bool {
    match op {
        CmpOp::Lt => x < y,
        CmpOp::Le => x <= y,
        CmpOp::Gt => x > y,
        CmpOp::Ge => x >= y,
        CmpOp::Eq | CmpOp::StrictEq => x == y,
        CmpOp::Ne | CmpOp::StrictNe => x != y,
    }
}

#[inline]
fn number_pair(op: BinKind, x: &Value, y: &Value) -> Option<Value> {
    if let (Value::Int(a), Value::Int(b)) = (x, y) {
        if let Some(n) = crate::bytecode::int_binop(op, *a, *b) {
            return Some(Value::Int(n));
        }
    }
    let (a, b) = (x.as_f64()?, y.as_f64()?);
    Some(Value::number(match op {
        BinKind::Add => a + b,
        BinKind::Sub => a - b,
        BinKind::Mul => a * b,
        BinKind::Div => a / b,
        BinKind::Mod => a % b,
        BinKind::Pow if b == 2.0 => a * a,
        BinKind::Pow => crate::ops::js_pow(a, b),
        _ => return None,
    }))
}

fn leaf_eligible(f: &FunctionBytecode) -> bool {
    f.code.len() <= 24
        && f.num_boxes == 0
        && !f.uses_arguments
        && !f.has_direct_eval
        && !f.kind.is_generator()
        && !f.kind.is_async()
        && !f.is_derived_constructor
}

/// Recognize straight-line numeric expressions over positional parameters.
/// Speculation must have no observable side effects: no property lookup,
/// conversions, cell writes, callbacks, allocation or jumps. On a miss
/// (including crossing an interrupt boundary) the full VM runs from pc 0.
fn numeric_leaf(closure: &Closure, args: &[Value]) -> Option<(Value, u64)> {
    let f = &closure.func;
    if !leaf_eligible(f) {
        return None;
    }
    if let [Instr::RestArgs(start), Instr::InitLocal(i), Instr::GetLocalProp {
        local,
        key,
        keep: false,
    }, Instr::Return] = f.code.as_slice()
    {
        if local == i && matches!(f.key_at(*key),Some(PropKey::Str(s)) if s.eq_str("length")) {
            return Some((
                Value::number(args.len().saturating_sub(*start as usize) as f64),
                4,
            ));
        }
    }
    let mut bindings = [None; 8];
    let mut cost = 0;
    let mut acc = None;
    let mut ops = f.code.iter();
    while let Some(&op) = ops.next() {
        cost += 1;
        match op {
            Instr::BindArgument { arg, local } if acc.is_none() => {
                let value = args.get(arg as usize)?;
                if !value.is_number() {
                    return None;
                }
                *bindings.get_mut(local as usize)? = Some(value);
                cost += 1;
            }
            Instr::GetUpvalue(i) | Instr::GetUpvalueChecked(i) => {
                // Read the current cell on each call, never cache its value.
                let cell = closure.upvalues.get(i as usize)?.borrow();
                if !cell.value.is_number() {
                    return None;
                }
                acc = Some(if let Some(lhs) = acc {
                    let op = crate::bytecode::bin_kind(ops.next()?)?;
                    cost += 1;
                    number_pair(op, &lhs, &cell.value)?
                } else {
                    cell.value.clone()
                });
            }
            Instr::Int(n) if acc.is_none() => acc = Some(Value::Int(n)),
            Instr::GetLocal(slot) if acc.is_none() => {
                acc = Some((*bindings.get(slot as usize)?)?.clone())
            }
            Instr::LocalBinOpLocal { op, left, right } if acc.is_none() => {
                acc = Some(number_pair(
                    op,
                    (*bindings.get(left as usize)?)?,
                    (*bindings.get(right as usize)?)?,
                )?);
            }
            Instr::LocalBinOpInt { op, left, imm } if acc.is_none() => {
                acc = Some(number_pair(
                    op,
                    (*bindings.get(left as usize)?)?,
                    &Value::Int(imm),
                )?);
            }
            Instr::BinOpLocal { op, local } => {
                acc = Some(number_pair(
                    op,
                    acc.as_ref()?,
                    (*bindings.get(local as usize)?)?,
                )?);
            }
            Instr::BinOpInt { op, imm } => {
                acc = Some(number_pair(op, acc.as_ref()?, &Value::Int(imm))?)
            }
            Instr::BinOpConst { op, index } => {
                acc = Some(number_pair(
                    op,
                    acc.as_ref()?,
                    f.constants.get(index as usize)?,
                )?)
            }
            Instr::Return => return Some((acc?, cost)),
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
mod numeric_leaf_tests {
    use super::*;

    #[test]
    fn compiled_leaf_is_eligible_and_charges_bindings() {
        let mut c = Context::new();
        let Value::Object(f) = c.eval("((a,b)=>a+b)").unwrap() else {
            panic!()
        };
        let obj = f.borrow();
        let ObjectData::Function(FunctionData::Script { closure, .. }) = &obj.data else {
            panic!()
        };
        let (v, cost) = numeric_leaf(closure, &[Value::Int(2), Value::Int(3)])
            .unwrap_or_else(|| panic!("unexpected bytecode: {:?}", closure.func.code));
        assert_eq!(v.as_f64(), Some(5.0));
        assert!(cost >= 6);
        assert!(numeric_leaf(closure, &[Value::string("a"), Value::Int(1)]).is_none());
    }
}
