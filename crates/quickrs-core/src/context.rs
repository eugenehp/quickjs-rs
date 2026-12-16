//! The runtime and its realm.
//!
//! [`Context`] owns everything an evaluation needs: the heap, the string table,
//! the global object and the intrinsics. Upstream splits this between
//! `JSRuntime` (memory and atoms) and `JSContext` (one realm); here a single
//! type holds both, because Rust's borrow rules make a split ownership graph
//! much more intrusive than it is in C and nothing yet needs two realms over one
//! heap.

use crate::bytecode::VarBox;
use crate::gc::{Gc, GcHeap, WeakGc};
use crate::lexer::Interner;
use crate::names::Names;
use crate::object::{
    ArrayData, ClassId, CtorKind, FunctionData, JsObject, NativeFn, ObjectData, PropFlags,
    PropValue, Property,
};
use crate::string::{JsStr, JsString};
use crate::symbol::{new_symbol, Symbol, WellKnown};
use crate::sys::prelude::*;
use crate::sys::{HashMap, Ptr};
use crate::value::{JsResult, PropKey, Value};

/// The prototypes and constructors of one realm.
///
/// Every built-in is reachable from here rather than by looking it up on the
/// global object, so that a script reassigning `Array` cannot change what
/// `[]`'s prototype is.
#[derive(Default)]
pub struct Intrinsics {
    pub object_prototype: Option<Gc<JsObject>>,
    pub function_prototype: Option<Gc<JsObject>>,
    pub array_prototype: Option<Gc<JsObject>>,
    pub string_prototype: Option<Gc<JsObject>>,
    pub number_prototype: Option<Gc<JsObject>>,
    pub boolean_prototype: Option<Gc<JsObject>>,
    pub symbol_prototype: Option<Gc<JsObject>>,
    pub bigint_prototype: Option<Gc<JsObject>>,
    pub error_prototype: Option<Gc<JsObject>>,
    pub native_error_prototypes: Vec<Gc<JsObject>>,
    pub iterator_prototype: Option<Gc<JsObject>>,
    pub iterator_helper_prototype: Option<Gc<JsObject>>,
    pub array_iterator_prototype: Option<Gc<JsObject>>,
    pub string_iterator_prototype: Option<Gc<JsObject>>,
    pub map_iterator_prototype: Option<Gc<JsObject>>,
    pub set_iterator_prototype: Option<Gc<JsObject>>,
    pub regexp_string_iterator_prototype: Option<Gc<JsObject>>,
    pub generator_prototype: Option<Gc<JsObject>>,
    pub async_generator_prototype: Option<Gc<JsObject>>,
    pub promise_prototype: Option<Gc<JsObject>>,
    pub regexp_prototype: Option<Gc<JsObject>>,
    pub date_prototype: Option<Gc<JsObject>>,
    pub map_prototype: Option<Gc<JsObject>>,
    pub set_prototype: Option<Gc<JsObject>>,
    pub weak_map_prototype: Option<Gc<JsObject>>,
    pub weak_set_prototype: Option<Gc<JsObject>>,
    pub array_buffer_prototype: Option<Gc<JsObject>>,
    pub shared_array_buffer_prototype: Option<Gc<JsObject>>,
    pub data_view_prototype: Option<Gc<JsObject>>,
    pub typed_array_prototype: Option<Gc<JsObject>>,
    pub typed_array_prototypes: Vec<Gc<JsObject>>,
    pub object_constructor: Option<Gc<JsObject>>,
    pub array_constructor: Option<Gc<JsObject>>,
    pub function_constructor: Option<Gc<JsObject>>,
    pub promise_constructor: Option<Gc<JsObject>>,
    pub error_constructors: Vec<Gc<JsObject>>,
    pub callsite_prototype: Option<Gc<JsObject>>,
    pub iterator_wrap_prototype: Option<Gc<JsObject>>,
    pub iterator_concat_prototype: Option<Gc<JsObject>>,
    pub typed_array_constructor: Option<Gc<JsObject>>,
    pub typed_array_constructors: Vec<Gc<JsObject>>,
    pub suppressed_error_prototype: Option<Gc<JsObject>>,
    /// `AggregateError.prototype`, which `Promise.any` needs when every input
    /// rejects.
    pub aggregate_error_prototype: Option<Gc<JsObject>>,
    pub disposable_stack_prototype: Option<Gc<JsObject>>,
    pub async_disposable_stack_prototype: Option<Gc<JsObject>>,
    pub async_function_prototype: Option<Gc<JsObject>>,
    pub generator_function_prototype: Option<Gc<JsObject>>,
    pub async_generator_function_prototype: Option<Gc<JsObject>>,
    /// The realm's own `eval`, which is what makes a call to it *direct*.
    pub eval_function: Option<Gc<JsObject>>,
    /// `Array.prototype.values`, which an `arguments` object carries as its
    /// own iterator rather than inheriting.
    pub array_values: Option<Value>,
    /// `%ThrowTypeError%`, the one function every poisoned accessor uses.
    pub thrower: Option<Gc<JsObject>>,
}

/// `%ThrowTypeError%`, which refuses both halves of a poisoned accessor.
///
/// Upstream lets the legacy `caller` and `arguments` of a sloppy function read
/// as `undefined` rather than throwing, which is what this reports for one.
fn throw_type_error(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if let Value::Object(o) = this {
        let lenient = match &o.borrow().data {
            crate::object::ObjectData::Function(crate::object::FunctionData::Script {
                closure,
                ..
            }) => {
                !closure.func.is_strict
                    && !closure.func.is_arrow
                    && !closure.func.is_method
                    && !closure.func.kind.is_generator()
                    && !closure.func.kind.is_async()
            }
            _ => false,
        };
        if lenient {
            return Ok(Value::Undefined);
        }
    }
    ctx.throw_type("invalid property access")
}

/// The kinds of built-in `Error`, in the order upstream assigns them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum ErrorKind {
    Eval = 0,
    Range,
    Reference,
    Syntax,
    Type,
    Uri,
    Internal,
}

impl ErrorKind {
    pub const COUNT: usize = 7;

    pub fn name(self) -> &'static str {
        match self {
            ErrorKind::Eval => "EvalError",
            ErrorKind::Range => "RangeError",
            ErrorKind::Reference => "ReferenceError",
            ErrorKind::Syntax => "SyntaxError",
            ErrorKind::Type => "TypeError",
            ErrorKind::Uri => "URIError",
            ErrorKind::Internal => "InternalError",
        }
    }

    pub fn all() -> [ErrorKind; Self::COUNT] {
        use ErrorKind::*;
        [Eval, Range, Reference, Syntax, Type, Uri, Internal]
    }
}

/// One frame as a stack trace remembers it.
#[derive(Clone)]
pub(crate) struct TraceFrame {
    /// `None` for a built-in, which has no code and therefore no position.
    pub func: Option<Ptr<crate::bytecode::FunctionBytecode>>,
    pub pc: usize,
    /// The function object being run, which `CallSite.getFunction` hands back.
    pub callee: Value,
    pub is_ctor: bool,
    /// The name to report, which for a built-in has to come from the function
    /// object rather than from bytecode.
    pub name: Option<JsStr>,
}

/// Render one frame as a line of a textual stack trace.
pub(crate) fn format_frame(frame: &TraceFrame) -> String {
    let name = frame
        .name
        .as_ref()
        .map(|n| n.to_string_lossy())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "<anonymous>".to_string());
    let Some(func) = frame.func.as_ref() else {
        return format!("    at {name} (native)\n");
    };
    let file = func
        .filename
        .as_ref()
        .map(|f| f.to_string_lossy())
        .unwrap_or_else(|| "<input>".to_string());
    match position_in(func, frame.pc) {
        Some((line, column)) => format!("    at {name} ({file}:{line}:{column})\n"),
        None => format!("    at {name}\n"),
    }
}

/// The source line and column of instruction `pc` in `func`.
pub(crate) fn position_in(
    func: &crate::bytecode::FunctionBytecode,
    pc: usize,
) -> Option<(usize, usize)> {
    let source = func.source.as_ref()?;
    let index = pc.saturating_sub(1);
    let offset = *func.offsets.get(index)? as usize;
    let text = source.to_string_lossy();
    let offset = offset.min(text.len());
    let line_start = text[..offset].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let line = text[..offset].matches('\n').count() + 1;
    let column = text[line_start..offset].chars().count() + 1;
    Some((line, column))
}

/// Where a promise is in its life, as a host watching them sees it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PromiseStage {
    /// Just created. `parent` is the promise it derives from, for one `then`
    /// produced.
    Init,
    /// About to run one of its reactions.
    Before,
    /// Finished running one of its reactions.
    After,
    /// Settled with a value. A rejection is not a resolution.
    Resolve,
}

/// A host callback told about each stage of a promise's life.
pub trait PromiseHook {
    fn on_promise(
        &mut self,
        ctx: &mut Context,
        stage: PromiseStage,
        promise: &crate::gc::Gc<JsObject>,
        parent: Option<&crate::gc::Gc<JsObject>>,
    );
}

/// A host callback told about promise rejections.
///
/// `is_handled` is false for a rejection nothing was waiting for, and true
/// when such a rejection later acquires a handler after all.
pub trait RejectionTracker {
    fn on_rejection(
        &mut self,
        ctx: &mut Context,
        promise: &crate::gc::Gc<JsObject>,
        reason: &Value,
        is_handled: bool,
    );
}

/// A host callback the engine consults to decide whether to stop.
pub trait InterruptHandler {
    /// True to interrupt whatever is running.
    fn should_interrupt(&mut self) -> bool;
}

/// How many instructions run between consultations of the interrupt handler.
///
/// Small enough that a runaway loop stops promptly, large enough that the
/// check costs nothing measurable.
const INTERRUPT_INTERVAL: u32 = 10_000;

/// Seed for `Math.random`, taken from the host clock where one is available.
fn initial_random_seed() -> u64 {
    #[cfg(feature = "std")]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E3779B97F4A7C15);
        if nanos == 0 {
            0x9E3779B97F4A7C15
        } else {
            nanos
        }
    }
    #[cfg(not(feature = "std"))]
    {
        // A `no_std` target has no portable entropy source, so the sequence is
        // deterministic unless the embedder calls `set_random_seed`.
        0x9E3779B97F4A7C15
    }
}

/// Native stack interpreted code may use before a `RangeError` is thrown.
///
/// Chosen to sit well inside the 2 MiB a spawned thread gets by default, since
/// exceeding the real stack aborts the process rather than unwinding.
pub(crate) const DEFAULT_STACK_HEADROOM: usize = 512 * 1024;

/// The address of a local, which approximates the current stack pointer closely
/// enough to measure how much stack a call chain has consumed.
#[inline(never)]
pub(crate) fn approximate_stack_pointer() -> usize {
    let probe = 0u8;
    // `black_box` keeps the local from being optimised away entirely.
    core::hint::black_box(&probe) as *const u8 as usize
}

/// A queued microtask, such as a promise reaction.
pub struct Job {
    pub func: Value,
    pub args: Vec<Value>,
}

/// Select the execution plan for newly compiled functions. Existing functions
/// retain their original plan, including suspended generator frames.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum VmMode {
    /// Original interpreter, including the pre-existing counted-loop fast paths.
    Stack,
    /// Lower profitable regions and retain the existing loop specializations.
    #[default]
    Hybrid,
    /// Lower every eligible basic block, including short blocks.
    Register,
}

pub struct Context {
    vm_mode: VmMode,
    pub heap: GcHeap,
    pub interner: Interner,
    pub names: Names,
    pub well_known: WellKnown,
    pub intrinsics: Intrinsics,
    /// The global object. `None` only during bootstrap.
    global: Option<Gc<JsObject>>,
    /// Bindings made by a top-level `let`/`const`, which live in a declarative
    /// record rather than as properties of the global object. The flag records
    /// whether the binding may be reassigned, so a `const` can be rejected.
    global_lexicals: HashMap<usize, (Value, bool)>,
    /// `Symbol.for` registry, keyed by description.
    symbol_registry: HashMap<String, Symbol>,
    /// Compiled modules, keyed by their resolved specifier, so that importing
    /// the same module twice evaluates it once.
    modules: HashMap<String, Gc<JsObject>>,
    /// Pending microtasks, drained by [`Context::run_jobs`].
    jobs: Vec<Job>,
    /// Every live `FinalizationRegistry`, held weakly so that being on the list
    /// does not stop one from being collected. Sweeping these is how a dead
    /// registration turns into a queued cleanup job.
    registries: Vec<WeakGc<JsObject>>,
    /// Current native recursion depth, checked to turn runaway recursion into a
    /// catchable error rather than a host stack overflow.
    depth: usize,
    max_depth: usize,
    /// Approximate native stack address of the outermost interpreted call.
    stack_base: crate::sys::SlotUsize,
    /// How much native stack interpreted code may consume below `stack_base`.
    stack_headroom: usize,
    /// Set when execution should unwind for a reason other than a thrown value,
    /// such as an interrupt request.
    interrupted: bool,
    /// The host's interrupt callback, consulted every so often.
    interrupt_handler: Option<Box<dyn InterruptHandler>>,
    buffer_budget: Option<usize>,
    /// Told about rejections nothing is waiting for.
    rejection_tracker: Option<Box<dyn RejectionTracker>>,
    /// Told about each stage of a promise's life.
    promise_hook: Option<Box<dyn PromiseHook>>,
    /// Whether a `SharedArrayBuffer` may reserve room to grow into.
    growable_shared_allowed: bool,
    /// Buffers from finished calls, kept so that a call in a loop does not
    /// allocate an operand stack and a locals array every time.
    // Boxed on purpose: a frame is three hundred bytes, and the pool hands
    // out the box so that putting a frame back and taking it out again moves a
    // pointer rather than the frame.
    #[allow(clippy::vec_box)]
    pub(crate) spare_frames: Vec<Box<crate::vm::Frame>>,
    /// What a pooled frame points at while it waits: a function with no code
    /// and a closure over nothing, so that a frame in the pool holds no
    /// reference the collector cannot see.
    pub(crate) blank_func: Ptr<crate::bytecode::FunctionBytecode>,
    pub(crate) blank_closure: Ptr<crate::bytecode::Closure>,
    /// Arrays currently being joined, by address. An array that contains
    /// itself would otherwise be joined for ever; every engine stops, and
    /// contributes the empty string for the repeat.
    pub(crate) joining: Vec<usize>,
    /// The call a call instruction asked for, waiting for the interpreter loop
    /// to carry it out. A slot rather than a box: a call is far too common a
    /// thing to allocate for.
    pub(crate) pending_call: Option<crate::vm::CallRequest>,
    /// Monomorphic shape and slot hints at hashed bytecode sites.
    /// Bounded per realm. The key table holds only immutable names.
    pub(crate) json_keys: Vec<Option<JsStr>>,
    pub(crate) indexed_names: Option<Box<crate::vm::IndexedNames>>,
    pub(crate) json_record: Option<Box<crate::builtins::json::RecordTemplate>>,
    pub(crate) literal_program: Option<(JsStr, JsStr, Ptr<crate::regexp::Program>)>,
    pub(crate) json_tree: Option<Box<crate::builtins::json::TreeCache>>,
    pub(crate) layout_slots: [(u32, usize); 128],
    pub(crate) read_cache: [[(u32, usize); 2]; 256],
    /// Only cleared cells without escaped references may survive here.
    pub(crate) spare_bindings: Vec<Gc<VarBox>>,
    spare_record: Option<Gc<JsObject>>,
    /// One cleared dense array discarded by a local assignment.
    // Two shells let a projection consume a temporary array while the
    // previous destination is still live. Never retain unbounded capacity.
    spare_arrays: [Option<Gc<JsObject>>; 2],
    /// At most one cleared single-binding environment. No function,
    /// lexical value or parent reference is kept alive by this slot.
    pub(crate) spare_capture: Vec<Gc<VarBox>>,
    /// Cleared function shell. Holds neither bytecode nor a prototype.
    pub(crate) spare_arrow: Option<Gc<JsObject>>,
    pub(crate) spare_stacks: Vec<crate::vm::CallStack>,
    /// Argument vectors from finished calls. Every call builds one, so keeping
    /// a few saves an allocation and a free per call.
    pub(crate) spare_args: Vec<Vec<Value>>,
    /// Instructions left before the handler is consulted again.
    /// Instructions until the interrupt handler and the budget are next
    /// consulted: the smaller of what is left of each.
    countdown: u64,
    /// State of the `Math.random` generator.
    random: u64,
    /// Instructions left before execution is interrupted, or `None` for no
    /// limit. Lets an embedder bound a run that might not terminate.
    budget: Option<u64>,
    /// The interpreted frames below the running built-in, refreshed whenever one
    /// is entered.
    ///
    /// An `Error` records its stack when it is constructed, and the constructor
    /// is a built-in, so the trace has to be reachable from there. Keeping a
    /// reused buffer means a native call costs a copy proportional to the call
    /// depth rather than an allocation.
    frame_trace: Vec<TraceFrame>,
    /// Where the innermost recorded frame has reached. Kept apart from the
    /// trace because it is written once per instruction.
    trace_pc: usize,
    /// The loader a dynamic `import()` uses, when the host installed one.
    pub(crate) module_loader: Option<Box<dyn crate::module::ModuleLoader>>,
    /// `Error.prepareStackTrace`, which turns frames into whatever a host
    /// wants `stack` to be.
    pub(crate) error_prepare_stack: Value,
    /// `Error.stackTraceLimit`, held as the value a script last stored so that
    /// reading it back gives the same thing.
    pub(crate) error_stack_trace_limit: Value,
    /// Guards against an error raised while a trace is being built, which would
    /// otherwise recurse.
    in_build_stack_trace: bool,
    /// `new.target` of the call currently executing, so that a built-in can
    /// tell `Number(x)` from `new Number(x)` without every native taking an
    /// extra parameter.
    new_target: Value,
    /// The function object currently executing, so that a built-in can reach
    /// state stored on itself. This is how the promise resolving functions find
    /// the promise they belong to without needing capturing closures.
    current_callee: Value,
}

impl Context {
    /// Create a realm with nothing on its global object.
    ///
    /// The prototype roots exist, so objects can be made and errors thrown,
    /// but a script sees no bindings at all -- not even `globalThis`. Call
    /// [`Context::add_intrinsic_base_objects`] to fill it in.
    pub fn new_raw() -> Context {
        Context::build(false)
    }

    /// Add the intrinsics a full realm has, to a realm made raw.
    ///
    /// Adding them twice would build a second set of prototypes, so a realm
    /// that already has them is left alone.
    pub fn add_intrinsic_base_objects(&mut self) {
        if self.intrinsics.array_prototype.is_some() && self.global_value("Object").is_object() {
            return;
        }
        crate::builtins::install_base_objects(self);
    }

    /// Choose the execution plan for functions compiled after this call.
    pub fn set_vm_mode(&mut self, mode: VmMode) {
        self.vm_mode = mode;
    }

    pub fn vm_mode(&self) -> VmMode {
        self.vm_mode
    }

    /// Create a realm with its intrinsics installed.
    pub fn new() -> Context {
        Context::build(true)
    }

    /// The shared construction path. `full` says whether the intrinsics beyond
    /// the prototype roots are installed.
    fn build(full: bool) -> Context {
        let interner = Interner::new();
        let mut make = |s: &str| interner.intern(s);
        let names = Names::new(&mut make);
        let well_known = WellKnown::new(&mut make);
        let blank_func = Ptr::new(crate::bytecode::FunctionBytecode::blank());
        let mut ctx = Context {
            vm_mode: VmMode::default(),
            heap: GcHeap::new(),
            interner,
            names,
            well_known,
            intrinsics: Intrinsics::default(),
            global: None,
            global_lexicals: HashMap::new(),
            symbol_registry: HashMap::new(),
            modules: HashMap::new(),
            jobs: Vec::new(),
            registries: Vec::new(),
            depth: 0,
            max_depth: 10_000,
            stack_base: crate::sys::SlotUsize::new(0),
            stack_headroom: DEFAULT_STACK_HEADROOM,
            interrupted: false,
            interrupt_handler: None,
            buffer_budget: None,
            rejection_tracker: None,
            promise_hook: None,
            growable_shared_allowed: true,
            spare_frames: Vec::new(),
            blank_func: blank_func.clone(),
            blank_closure: Ptr::new(crate::bytecode::Closure::blank(blank_func)),
            joining: Vec::new(),
            pending_call: None,
            json_keys: Vec::new(),
            indexed_names: None,
            json_record: None,
            literal_program: None,
            json_tree: None,
            layout_slots: [(0, usize::MAX); 128],
            read_cache: [[(0, usize::MAX); 2]; 256],
            spare_bindings: Vec::new(),
            spare_record: None,
            spare_arrays: [None, None],
            spare_capture: Vec::new(),
            spare_arrow: None,
            spare_stacks: Vec::new(),
            spare_args: Vec::new(),
            countdown: 0,
            random: initial_random_seed(),
            budget: None,
            frame_trace: Vec::new(),
            trace_pc: 0,
            module_loader: None,
            error_prepare_stack: Value::Undefined,
            error_stack_trace_limit: Value::Int(10),
            in_build_stack_trace: false,
            new_target: Value::Undefined,
            current_callee: Value::Undefined,
        };
        crate::builtins::install_roots(&mut ctx);
        if full {
            crate::builtins::install_base_objects(&mut ctx);
        }
        ctx
    }

    /// The global object.
    #[inline]
    pub fn global(&self) -> Gc<JsObject> {
        self.global_ref().clone()
    }

    #[inline]
    pub(crate) fn global_ref(&self) -> &Gc<JsObject> {
        self.global.as_ref().expect("global object is installed")
    }

    pub fn set_global(&mut self, g: Gc<JsObject>) {
        self.global = Some(g);
    }

    #[inline]
    pub fn intern(&self, s: &str) -> JsStr {
        self.interner.intern(s)
    }

    /// Maximum interpreted call depth before a `RangeError` is thrown.
    pub fn set_max_depth(&mut self, n: usize) {
        self.max_depth = n;
    }

    /// The configured interpreted call depth limit.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// How much native stack interpreted code may consume, in bytes.
    ///
    /// The interpreter recurses on the host stack, so runaway JavaScript
    /// recursion would otherwise abort the process rather than throw. Counting
    /// frames alone is not enough, because a frame costs far more stack in an
    /// unoptimised build than an optimised one; measuring the stack directly is
    /// what upstream's `js_check_stack_overflow` does, and it adapts to both.
    ///
    /// Raise this if the embedder runs the engine on a thread with a larger
    /// stack than the default.
    /// How much native stack interpreted code -- and the parser and compiler
    /// that prepare it -- may consume.
    pub fn stack_headroom(&self) -> usize {
        self.stack_headroom
    }

    pub fn set_stack_headroom(&mut self, bytes: usize) {
        self.stack_headroom = bytes;
    }

    /// Enter a nested call, failing when either limit is reached.
    pub(crate) fn enter_call(&mut self) -> JsResult<()> {
        if self.depth >= self.max_depth {
            return Err(self.range_error("maximum call stack size exceeded"));
        }
        let sp = approximate_stack_pointer();
        let base = self.stack_base.get();
        if base == 0 {
            self.stack_base.set(sp);
        } else {
            // The stack grows downwards on every supported target, so the
            // amount consumed is how far below the base the current frame sits.
            // A `saturating_sub` keeps an unexpected direction from wrapping.
            if base.saturating_sub(sp) > self.stack_headroom {
                return Err(self.range_error("maximum call stack size exceeded"));
            }
        }
        self.depth += 1;
        Ok(())
    }

    pub(crate) fn leave_call(&mut self) {
        self.depth -= 1;
        if self.depth == 0 {
            // Re-measure from scratch next time, so a deep call made from a
            // shallower host frame is not charged for the earlier one.
            self.stack_base.set(0);
        }
    }

    /// True when the running built-in was invoked with `new`.
    pub fn is_constructing(&self) -> bool {
        !self.new_target.is_undefined()
    }

    /// `new.target` of the running call.
    /// The prototype an object being constructed should inherit from.
    ///
    /// `new.target` is the constructor the `new` named, which for `class A
    /// extends Map {}` is `A` and not `Map`. A built-in that ignores it makes
    /// an object that is not an instance of the class that asked for it.
    pub fn prototype_from_new_target(
        &mut self,
        fallback: Option<Gc<JsObject>>,
    ) -> JsResult<Option<Gc<JsObject>>> {
        let target = self.new_target().clone();
        if !target.is_object() {
            return Ok(fallback);
        }
        let key = PropKey::Str(self.names.prototype.clone());
        let proto = self.get_property(&target, &key)?;
        Ok(match proto {
            Value::Object(o) => Some(o),
            _ => fallback,
        })
    }

    /// Only use for a freshly allocated result, before publishing it to JS.
    pub(crate) fn finish_fresh_constructor(&mut self, obj: Gc<JsObject>) -> JsResult<Value> {
        if self.is_constructing() {
            let intrinsic = obj.borrow().proto().cloned();
            let proto = self.prototype_from_new_target(intrinsic)?;
            obj.borrow_mut().set_proto(proto);
        }
        Ok(Value::Object(obj))
    }

    pub fn new_target(&self) -> &Value {
        &self.new_target
    }

    /// Set `new.target` for the duration of a call, returning the previous one
    /// so the caller can restore it.
    pub(crate) fn swap_new_target(&mut self, v: Value) -> Value {
        core::mem::replace(&mut self.new_target, v)
    }

    /// The function object currently executing.
    ///
    /// A built-in that needs per-instance state stores it on itself and reads it
    /// back through this, which is what stands in for a capturing closure.
    pub fn callee(&self) -> &Value {
        &self.current_callee
    }

    pub(crate) fn swap_callee(&mut self, v: Value) -> Value {
        core::mem::replace(&mut self.current_callee, v)
    }

    /// Read a value stashed on the running built-in.
    pub fn callee_slot(&mut self, name: &str) -> JsResult<Value> {
        let callee = self.current_callee.clone();
        let key = PropKey::from_string(&self.intern(name));
        self.get_property(&callee, &key)
    }

    /// Stash a value on a built-in for it to read back later.
    pub fn set_slot(&mut self, f: &Gc<JsObject>, name: &str, value: Value) {
        self.define_value(f, name, value, PropFlags::NONE);
    }

    pub(crate) fn random_state(&self) -> u64 {
        self.random
    }

    pub(crate) fn set_random_state(&mut self, v: u64) {
        self.random = v;
    }

    /// Reseed `Math.random`, for reproducible runs.
    pub fn set_random_seed(&mut self, seed: u64) {
        // Zero is a fixed point of xorshift, so it is never used as a seed.
        self.random = if seed == 0 { 0x9E3779B97F4A7C15 } else { seed };
    }

    /// Limit how many instructions may run before a `RangeError` is thrown.
    ///
    /// Intended for a host that must stay responsive, or a test harness that
    /// has to survive a script that does not terminate.
    pub fn set_instruction_budget(&mut self, instructions: Option<u64>) {
        self.budget = instructions;
        // Whatever the running block had left is forgotten, so a new limit
        // takes effect on the next instruction rather than the next block.
        self.countdown = 0;
    }

    /// Cumulative JS backing-store allocation allowance until explicitly reset.
    /// This is not a total process or live-heap limit. Trusted host allocations
    /// via new_array_buffer bypass it. Use try_new_array_buffer for metered calls.
    pub fn set_buffer_budget(&mut self, bytes: Option<usize>) {
        self.buffer_budget = bytes;
    }
    /// Bytes still available to this invocation, or None when unmetered.
    pub fn buffer_budget(&self) -> Option<usize> {
        self.buffer_budget
    }
    pub(crate) fn charge_buffer(&mut self, bytes: usize) -> Option<()> {
        if let Some(left) = &mut self.buffer_budget {
            *left = left.checked_sub(bytes)?;
        }
        Some(())
    }

    /// Install a callback the engine consults periodically, so that an
    /// embedder can stop a script that will not stop itself.
    ///
    /// The interruption is not catchable: a `try`/`catch` around an endless
    /// loop must not be able to swallow it.
    pub fn set_interrupt_handler(&mut self, handler: Option<Box<dyn InterruptHandler>>) {
        self.interrupt_handler = handler;
        self.countdown = 0;
    }

    /// Whether a `SharedArrayBuffer` may reserve room to grow into.
    ///
    /// True here, because this engine allocates the region itself. An embedder
    /// whose agents share memory through its own allocator can turn it off
    /// until that allocator is installed, which is the contract upstream's C
    /// API states.
    pub fn set_growable_shared_allowed(&mut self, allowed: bool) {
        self.growable_shared_allowed = allowed;
    }

    pub fn growable_shared_allowed(&self) -> bool {
        self.growable_shared_allowed
    }

    /// Install a callback told about each stage of a promise's life.
    pub fn set_promise_hook(&mut self, hook: Option<Box<dyn PromiseHook>>) {
        self.promise_hook = hook;
    }

    /// Tell the host about a promise. Takes the hook out for the call, so that
    /// a hook running script cannot re-enter itself.
    pub(crate) fn notify_promise(
        &mut self,
        stage: PromiseStage,
        promise: &crate::gc::Gc<JsObject>,
        parent: Option<&crate::gc::Gc<JsObject>>,
    ) {
        let Some(mut hook) = self.promise_hook.take() else {
            return;
        };
        hook.on_promise(self, stage, promise, parent);
        if self.promise_hook.is_none() {
            self.promise_hook = Some(hook);
        }
    }

    /// Install a callback told about promise rejections nothing is waiting
    /// for, and about such a rejection later acquiring a handler.
    pub fn set_rejection_tracker(&mut self, tracker: Option<Box<dyn RejectionTracker>>) {
        self.rejection_tracker = tracker;
    }

    /// Tell the host about a rejection. Takes the tracker out for the call, so
    /// that a tracker running script cannot re-enter itself.
    pub(crate) fn notify_rejection(
        &mut self,
        promise: &crate::gc::Gc<JsObject>,
        reason: Value,
        is_handled: bool,
    ) {
        let Some(mut tracker) = self.rejection_tracker.take() else {
            return;
        };
        tracker.on_rejection(self, promise, &reason, is_handled);
        if self.rejection_tracker.is_none() {
            self.rejection_tracker = Some(tracker);
        }
    }

    /// Mark an error so that no `catch` can intercept it.
    pub fn set_uncatchable(&mut self, value: &Value, uncatchable: bool) {
        if let Value::Object(o) = value {
            o.borrow_mut().uncatchable = uncatchable;
        }
    }

    /// Whether a thrown value is one no handler may catch.
    pub fn is_uncatchable(&self, value: &Value) -> bool {
        match value {
            Value::Object(o) => o.borrow().uncatchable,
            _ => false,
        }
    }

    /// Whole iterations that fit before the next mandatory poll.
    #[inline]
    pub(crate) fn available_steps(&self, per_step: u64) -> u64 {
        self.countdown / per_step
    }
    /// Consume precharged instructions without crossing an interrupt
    /// boundary. On failure leave the following opcode for normal dispatch.
    #[inline]
    pub(crate) fn tick_precharged(&mut self, count: u64) -> bool {
        if self.countdown < count {
            return false;
        }
        self.countdown -= count;
        #[cfg(feature = "diagnostics")]
        crate::diagnostics::charge("precharged_ticks", count);
        true
    }

    /// Charge one instruction against the budget.
    ///
    /// Returns false when it is exhausted, which the interpreter turns into a
    /// thrown error.
    ///
    /// One counter for both limits, because this runs on every instruction and
    /// the limits themselves are only consulted when it runs out.
    #[inline]
    pub(crate) fn tick(&mut self) -> bool {
        count_event!("single_tick_attempts");
        match self.countdown.checked_sub(1) {
            Some(left) => {
                self.countdown = left;
                true
            }
            None => self.tick_expired(),
        }
    }

    /// Consult the interrupt handler and the budget, and charge the block of
    /// instructions that is about to run.
    ///
    /// Reached once every [`INTERRUPT_INTERVAL`] instructions. The budget is
    /// charged a block at a time, so a script that stops in the middle of one
    /// is charged for the whole of it -- which against a limit meant to catch
    /// a runaway loop is not a difference anyone can see.
    #[cold]
    fn tick_expired(&mut self) -> bool {
        if self.budget == Some(0) {
            return false;
        }
        if !self.check_interrupt() {
            return false;
        }
        let interval = INTERRUPT_INTERVAL as u64;
        self.countdown = match &mut self.budget {
            Some(left) => {
                let block = (*left).min(interval);
                *left -= block;
                block
            }
            // With neither quota nor callback there is no poll to service.
            // Installing either one clears countdown even mid-invocation.
            None if self.interrupt_handler.is_none() => u64::MAX,
            None => interval,
        };
        true
    }

    /// Ask the host whether to stop. Off the hot path: reached once every
    /// [`INTERRUPT_INTERVAL`] instructions.
    #[cold]
    fn check_interrupt(&mut self) -> bool {
        let Some(mut handler) = self.interrupt_handler.take() else {
            return true;
        };
        let stop = handler.should_interrupt();
        self.interrupt_handler = Some(handler);
        if stop {
            self.interrupted = true;
            return false;
        }
        true
    }

    /// Record a frame the interpreter has just entered.
    ///
    /// The trace is maintained as frames are pushed and popped rather than
    /// rebuilt when an error is created, so that a stack spanning several
    /// nested interpreter loops -- a getter, an iterator's `return`, a native
    /// that calls back -- is complete.
    pub(crate) fn push_trace_frame(&mut self, frame: TraceFrame) {
        self.flush_trace_pc();
        self.frame_trace.push(frame);
        self.trace_pc = 0;
    }

    pub(crate) fn pop_trace_frame(&mut self) {
        self.frame_trace.pop();
        self.trace_pc = self.frame_trace.last().map_or(0, |t| t.pc);
    }

    pub(crate) fn truncate_trace(&mut self, len: usize) {
        self.frame_trace.truncate(len);
        self.trace_pc = self.frame_trace.last().map_or(0, |t| t.pc);
    }

    /// Note where the innermost frame has reached, which is the position an
    /// error created from here reports.
    ///
    /// Written to a field rather than into the trace itself: this happens once
    /// per instruction, and the innermost frame is whichever the trace ends
    /// with, so the two are reconciled only when someone asks for a trace.
    #[inline]
    pub(crate) fn set_trace_pc(&mut self, pc: usize) {
        self.trace_pc = pc;
    }

    /// Put the running position into the frame it belongs to, which is what
    /// makes the recorded trace complete.
    fn flush_trace_pc(&mut self) {
        let pc = self.trace_pc;
        if let Some(t) = self.frame_trace.last_mut() {
            t.pc = pc;
        }
    }

    /// How many frames the recorded trace currently holds.
    pub(crate) fn frame_trace_depth(&self) -> usize {
        self.frame_trace.len()
    }

    /// How many frames a trace may record, as `Error.stackTraceLimit` says.
    fn stack_trace_limit(&mut self) -> usize {
        let v = self.error_stack_trace_limit.clone();
        // A limit that does not convert is treated as zero, which is what a
        // `NaN` comparison gives anyway.
        let d = self.to_number(&v).unwrap_or(f64::NAN);
        if d.is_nan() || d < 0.0 {
            0
        } else if d > 64.0 {
            64
        } else {
            d as usize
        }
    }

    /// Render the recorded frame trace, innermost first.
    pub fn current_stack(&mut self) -> String {
        self.flush_trace_pc();
        let mut frames: Vec<TraceFrame> = self.frame_trace.clone();
        self.name_frames(&mut frames);
        let mut out = String::new();
        for frame in frames.iter().rev() {
            out.push_str(&format_frame(frame));
        }
        out
    }

    /// Work out the name of every frame that has not needed one yet.
    ///
    /// Neither kind of name is taken when the frame is pushed: a function's
    /// own name is in its bytecode, and a built-in's is a property of its
    /// function object, and a trace is built for almost none of the calls
    /// that record a frame.
    fn name_frames(&mut self, frames: &mut [TraceFrame]) {
        for f in frames.iter_mut() {
            if f.name.is_some() {
                continue;
            }
            f.name = match f.func.as_ref() {
                Some(func) => func.name.clone(),
                None => self.function_name(&f.callee),
            };
        }
    }

    /// Install the loader a dynamic `import()` will use.
    ///
    /// A static import is resolved by the host ahead of time; `import()` can
    /// name a module that was never mentioned, so it needs a loader of its own.
    pub fn set_module_loader(&mut self, loader: Box<dyn crate::module::ModuleLoader>) {
        self.module_loader = Some(loader);
    }

    /// Request that execution unwind at the next safe point.
    pub fn interrupt(&mut self) {
        self.interrupted = true;
    }

    pub fn take_interrupt(&mut self) -> bool {
        core::mem::take(&mut self.interrupted)
    }

    // ---- allocation --------------------------------------------------------

    /// Allocate an object, collecting first if enough has accumulated.
    pub fn alloc_object(&mut self, obj: JsObject) -> Gc<JsObject> {
        if self.heap.should_collect() {
            self.heap.collect_automatic();
        }
        self.heap.alloc(obj)
    }

    /// Only the unobservable previous value of an overwritten slot qualifies.
    /// Keep one empty, bounded allocation. Never cache a property or payload.
    #[inline]
    pub(crate) fn retire_record(&mut self, old: Value) {
        let Value::Object(cell) = old else { return };
        if self.spare_record.is_none()
            && self.heap.owns_unique(&cell)
            && cell
                .try_borrow_mut()
                .is_ok_and(|mut o| o.reset_record(&self.intrinsics.object_prototype))
        {
            self.spare_record = Some(cell);
        }
    }

    pub(crate) fn take_record(&mut self) -> Option<Gc<JsObject>> {
        let cell = self.spare_record.take()?;
        // The embedder can swap out the public heap between calls.
        if !self.heap.owns_unique(&cell)
            || !matches!((cell.borrow().proto(), &self.intrinsics.object_prototype),
                         (Some(old), Some(current)) if Gc::ptr_eq(old,current))
        {
            return None;
        }
        count_event!("reused_record");
        Some(cell)
    }

    pub(crate) fn retire_array(&mut self, cell: &Gc<JsObject>) {
        if self.spare_arrays[1].is_some() || !self.heap.owns_unique(cell) {
            return;
        }
        let Ok(mut obj) = cell.try_borrow_mut() else {
            return;
        };
        if obj.class != ClassId::Array
            || !obj.is_extensible()
            || obj.uncatchable
            || !obj.props().is_empty()
            || !matches!((obj.proto(), self.intrinsics.array_prototype.as_ref()),
                (Some(a), Some(b)) if Gc::ptr_eq(a,b))
        {
            return;
        }
        let Some(a) = obj.array_mut() else { return };
        if !a.dense || !a.length_writable || a.elements.capacity() > 128 {
            return;
        }
        a.elements.clear();
        a.length = 0;
        self.spare_arrays[1] = self.spare_arrays[0].replace(cell.clone());
    }

    pub(crate) fn take_array(&mut self) -> Option<Gc<JsObject>> {
        let cell = self.spare_arrays[0].take()?;
        self.spare_arrays[0] = self.spare_arrays[1].take();
        if !self.heap.owns_unique(&cell)
            || !matches!((cell.borrow().proto(), self.intrinsics.array_prototype.as_ref()),
                (Some(a), Some(b)) if Gc::ptr_eq(a,b))
        {
            return None;
        }
        Some(cell)
    }

    pub fn alloc_box(&mut self, value: Value) -> Gc<VarBox> {
        self.heap.alloc(VarBox::new(value))
    }

    /// A plain object with `Object.prototype`.
    pub fn new_object(&mut self) -> Gc<JsObject> {
        let proto = self.intrinsics.object_prototype.clone();
        self.alloc_object(JsObject::new(ClassId::Object, proto))
    }

    /// An object with an explicit prototype and class.
    pub fn new_object_with(
        &mut self,
        class: ClassId,
        proto: Option<Gc<JsObject>>,
        data: ObjectData,
    ) -> Gc<JsObject> {
        self.alloc_object(JsObject::with_data(class, proto, data))
    }

    /// An empty dense array.
    pub fn new_array(&mut self) -> Gc<JsObject> {
        let proto = self.intrinsics.array_prototype.clone();
        self.alloc_object(JsObject::with_data(
            ClassId::Array,
            proto,
            ObjectData::Array(ArrayData::new()),
        ))
    }

    #[allow(rustdoc::private_intra_doc_links)]
    /// `%ThrowTypeError%`: the function every poisoned accessor calls.
    ///
    /// One per realm, which script can observe by comparing the accessors of
    /// two different `arguments` objects.
    pub fn thrower(&mut self) -> Gc<JsObject> {
        if let Some(f) = &self.intrinsics.thrower {
            return f.clone();
        }
        let f = self.new_native_function(throw_type_error, "", 0, 0);
        self.intrinsics.thrower = Some(f.clone());
        f
    }

    /// Build an `arguments` object.
    ///
    /// It is an ordinary object, not an array: `Array.isArray` says so and
    /// `concat` does not spread it, which is why it carries `length` and the
    /// array iterator itself. Sloppy code also gets `callee`, where strict
    /// code gets an accessor that throws.
    pub fn new_arguments(
        &mut self,
        args: &[Value],
        callee: Value,
        strict: bool,
        mapped: Vec<Option<Gc<VarBox>>>,
    ) -> Gc<JsObject> {
        let proto = self.intrinsics.object_prototype.clone();
        let (class, data) = if mapped.iter().any(|c| c.is_some()) {
            (
                ClassId::MappedArguments,
                ObjectData::MappedArguments(mapped),
            )
        } else {
            (ClassId::Arguments, ObjectData::None)
        };
        let obj = self.alloc_object(JsObject::with_data(class, proto, data));
        // Reserve indices, length, iterator and callee in one allocation.
        obj.borrow_mut().reserve_properties(args.len() + 3);
        // The indices come first, so they lead the key order.
        for (i, v) in args.iter().enumerate() {
            self.define_own(
                &obj,
                PropKey::Index(i as u32),
                Property::data(v.clone(), PropFlags::C_W_E),
            );
        }
        let length = self.names.length.clone();
        self.define_own(
            &obj,
            PropKey::Str(length),
            Property::data(Value::Int(args.len() as i32), PropFlags::C_W),
        );
        if let Some(values) = self.intrinsics.array_values.clone() {
            let sym = self
                .well_known
                .get(crate::names::WellKnownSymbol::Iterator)
                .clone();
            self.define_own(
                &obj,
                PropKey::Sym(sym),
                Property::data(values, PropFlags::C_W),
            );
        }
        let callee_key = PropKey::Str(self.names.callee.clone());
        if strict {
            let thrower = Value::Object(self.thrower());
            self.define_own(
                &obj,
                callee_key,
                Property::accessor(Some(thrower.clone()), Some(thrower), PropFlags::NONE),
            );
        } else {
            self.define_own(&obj, callee_key, Property::data(callee, PropFlags::C_W));
        }
        obj
    }

    /// An array holding `values`.
    pub fn new_array_from(&mut self, values: Vec<Value>) -> Gc<JsObject> {
        let arr = self.new_array();
        {
            let mut o = arr.borrow_mut();
            let a = o.array_mut().expect("just created as an array");
            a.length = values.len() as u32;
            a.elements = values;
        }
        arr
    }

    /// Wrap a Rust function as a callable object.
    pub fn new_native_function(
        &mut self,
        func: NativeFn,
        name: &str,
        length: u32,
        magic: i32,
    ) -> Gc<JsObject> {
        let proto = self.intrinsics.function_prototype.clone();
        let obj = self.alloc_object(JsObject::with_data(
            ClassId::CFunction,
            proto,
            ObjectData::Function(FunctionData::Native {
                func,
                magic,
                ctor: CtorKind::None,
            }),
        ));
        obj.borrow_mut().reserve_properties(2);
        // `length` and `name` are configurable but not writable or enumerable,
        // which is what every built-in has.
        let name_str = self.intern(name);
        self.define_own(
            &obj,
            PropKey::Str(self.names.length.clone()),
            Property::data(Value::Int(length as i32), PropFlags::CONFIGURABLE),
        );
        self.define_own(
            &obj,
            PropKey::Str(self.names.name.clone()),
            Property::data(Value::Str(name_str), PropFlags::CONFIGURABLE),
        );
        obj
    }

    /// Wrap a callable an embedder supplied.
    ///
    /// `data` is kept alive with the function and handed back on every call,
    /// which is what a host closure needs to capture JavaScript values without
    /// hiding them from the cycle collector.
    pub fn new_host_function(
        &mut self,
        call: Ptr<dyn crate::host::HostCallable>,
        data: Vec<Value>,
        name: &str,
        length: u32,
    ) -> Gc<JsObject> {
        let proto = self.intrinsics.function_prototype.clone();
        let obj = self.alloc_object(JsObject::with_data(
            ClassId::CFunction,
            proto,
            ObjectData::Function(FunctionData::Host {
                call,
                data,
                ctor: CtorKind::None,
            }),
        ));
        let name_str = self.intern(name);
        self.define_own(
            &obj,
            PropKey::Str(self.names.length.clone()),
            Property::data(Value::Int(length as i32), PropFlags::CONFIGURABLE),
        );
        self.define_own(
            &obj,
            PropKey::Str(self.names.name.clone()),
            Property::data(Value::Str(name_str), PropFlags::CONFIGURABLE),
        );
        obj
    }

    /// Build an object carrying host data, with `proto` as its prototype.
    pub fn new_host_object(
        &mut self,
        proto: Option<Gc<JsObject>>,
        host: crate::host::HostObject,
    ) -> Gc<JsObject> {
        self.alloc_object(JsObject::with_data(
            ClassId::Object,
            proto,
            ObjectData::Host(Box::new(host)),
        ))
    }

    /// Build a constructor function and link it to its prototype object.
    ///
    /// The two links differ in attributes: a constructor's `prototype` is
    /// neither writable nor configurable, while the `constructor` back-link is
    /// writable and configurable.
    pub fn new_constructor(
        &mut self,
        name: &str,
        func: NativeFn,
        length: u32,
        prototype: &Gc<JsObject>,
        magic: i32,
    ) -> Gc<JsObject> {
        let ctor = self.new_native_function(func, name, length, magic);
        if let ObjectData::Function(FunctionData::Native { ctor: kind, .. }) =
            &mut ctor.borrow_mut().data
        {
            *kind = CtorKind::Constructor;
        }
        self.define_own(
            &ctor,
            PropKey::Str(self.names.prototype.clone()),
            Property::data(Value::Object(prototype.clone()), PropFlags::NONE),
        );
        self.define_own(
            prototype,
            PropKey::Str(self.names.constructor.clone()),
            Property::data(Value::Object(ctor.clone()), PropFlags::C_W),
        );
        // Constructors are exposed on the global object as writable,
        // configurable, non-enumerable properties.
        let global = self.global();
        self.define_value(&global, name, Value::Object(ctor.clone()), PropFlags::C_W);
        ctor
    }

    /// Mark an existing function object as constructible.
    pub fn set_ctor_kind(&mut self, f: &Gc<JsObject>, kind: CtorKind) {
        if let ObjectData::Function(data) = &mut f.borrow_mut().data {
            match data {
                FunctionData::Native { ctor, .. }
                | FunctionData::Script { ctor, .. }
                | FunctionData::Host { ctor, .. } => *ctor = kind,
                FunctionData::Bound { .. } => {}
            }
        }
    }

    /// The `length` of an array-like, as every generic `Array.prototype` method
    /// reads it.
    pub fn length_of(&mut self, v: &Value) -> JsResult<u64> {
        let len = self.get_property(v, &PropKey::Str(self.names.length.clone()))?;
        self.to_length(&len)
    }

    /// Install a method on `target`, with the attributes every built-in method
    /// has: writable and configurable, not enumerable.
    pub fn define_method(
        &mut self,
        target: &Gc<JsObject>,
        name: &str,
        func: NativeFn,
        length: u32,
        magic: i32,
    ) -> Gc<JsObject> {
        let f = self.new_native_function(func, name, length, magic);
        let key = PropKey::from_string(&self.intern(name));
        self.define_own(
            target,
            key,
            Property::data(Value::Object(f.clone()), PropFlags::C_W),
        );
        f
    }

    /// Install a method keyed by a well-known symbol.
    pub fn define_symbol_method(
        &mut self,
        target: &Gc<JsObject>,
        sym: Symbol,
        name: &str,
        func: NativeFn,
        length: u32,
        magic: i32,
    ) {
        let f = self.new_native_function(func, name, length, magic);
        self.define_own(
            target,
            PropKey::Sym(sym),
            Property::data(Value::Object(f), PropFlags::C_W),
        );
    }

    /// Install a getter, optionally with a setter.
    pub fn define_accessor(
        &mut self,
        target: &Gc<JsObject>,
        name: &str,
        getter: Option<NativeFn>,
        setter: Option<NativeFn>,
    ) {
        let get = getter
            .map(|g| Value::Object(self.new_native_function(g, &format!("get {name}"), 0, 0)));
        let set = setter
            .map(|s| Value::Object(self.new_native_function(s, &format!("set {name}"), 1, 0)));
        let key = PropKey::from_string(&self.intern(name));
        self.define_own(
            target,
            key,
            Property::accessor(get, set, PropFlags::CONFIGURABLE),
        );
    }

    /// Install a plain data property with the given attributes.
    pub fn define_value(
        &mut self,
        target: &Gc<JsObject>,
        name: &str,
        value: Value,
        flags: PropFlags,
    ) {
        let key = PropKey::from_string(&self.intern(name));
        self.define_own(target, key, Property::data(value, flags));
    }

    /// Define an own property, bypassing every check. Only for bootstrap and
    /// for paths that have already validated the change.
    pub fn define_own(&mut self, obj: &Gc<JsObject>, key: PropKey, prop: Property) {
        // An index property on a dense array must go through the array path so
        // that `length` stays consistent.
        if let PropKey::Index(i) = key {
            let mut o = obj.borrow_mut();
            if let Some(arr) = o.array_mut() {
                if arr.dense {
                    let idx = i as usize;
                    // The dense form can only hold plain, fully-attributed
                    // elements that keep the run contiguous.
                    let plain = prop.flags == PropFlags::C_W_E && !prop.is_accessor();
                    if plain && idx < arr.elements.len() {
                        arr.elements[idx] = prop.as_data().cloned().unwrap_or(Value::Undefined);
                        return;
                    }
                    if plain && idx == arr.elements.len() {
                        arr.elements
                            .push(prop.as_data().cloned().unwrap_or(Value::Undefined));
                        arr.length = arr.length.max(arr.elements.len() as u32);
                        return;
                    }
                    // Anything else -- a gap, an accessor, an attribute out of
                    // the ordinary -- spills the dense storage first.
                    let spill: Vec<Value> = core::mem::take(&mut arr.elements);
                    arr.dense = false;
                    let length = arr.length;
                    drop(o);
                    for (n, v) in spill.into_iter().enumerate() {
                        obj.borrow_mut().props_mut().insert(
                            PropKey::Index(n as u32),
                            Property::data(v, PropFlags::C_W_E),
                        );
                    }
                    let mut o = obj.borrow_mut();
                    if let Some(a) = o.array_mut() {
                        a.length = length.max(i + 1);
                    }
                    o.props_mut().insert(key, prop);
                    return;
                }
                // Sparse elements and accessors extend length just as dense
                // elements do, including after a prior descriptor spill.
                arr.length = arr.length.max(i.saturating_add(1));
            }
        }
        obj.borrow_mut().props_mut().insert(key, prop);
    }

    // ---- errors ------------------------------------------------------------

    /// Build an error object of the given kind.
    pub fn make_error(&mut self, kind: ErrorKind, message: &str) -> Value {
        let proto = self
            .intrinsics
            .native_error_prototypes
            .get(kind as usize)
            .cloned();
        let obj = self.alloc_object(JsObject::new(ClassId::Error, proto));
        let msg = self.intern(message);
        self.define_own(
            &obj,
            PropKey::Str(self.names.message.clone()),
            Property::data(Value::Str(msg), PropFlags::C_W),
        );
        self.attach_current_stack(&obj);
        Value::Object(obj)
    }

    /// Build a plain `Error`, the base class rather than one of the native
    /// kinds that [`Context::make_error`] produces.
    pub fn make_plain_error(&mut self, message: &str) -> Value {
        let proto = self.intrinsics.error_prototype.clone();
        let obj = self.alloc_object(JsObject::new(ClassId::Error, proto));
        let msg = self.intern(message);
        self.define_own(
            &obj,
            PropKey::Str(self.names.message.clone()),
            Property::data(Value::Str(msg), PropFlags::C_W),
        );
        self.attach_current_stack(&obj);
        Value::Object(obj)
    }

    /// Give an error object the stack as it stands now.
    pub fn attach_current_stack(&mut self, obj: &Gc<JsObject>) {
        self.attach_stack_skipping(obj, 0)
    }

    /// Give an error object a stack that omits the innermost `skip` frames.
    ///
    /// A constructor that records its own stack has to hide its own frame:
    /// `new Error()` reports where it was called, not the constructor itself.
    pub fn attach_stack_skipping(&mut self, obj: &Gc<JsObject>, skip: usize) {
        let depth = self.frame_trace.len().saturating_sub(skip);
        let value = self.build_stack_value(depth, None);
        let key = PropKey::from_string(&self.intern("stack"));
        self.define_own(obj, key, Property::data(value, PropFlags::C_W));
    }

    /// A global by name, or `undefined`.
    pub fn global_value(&mut self, name: &str) -> Value {
        let key = PropKey::from_string(&self.intern(name));
        let global = self.global();
        let found = global.borrow().get_own(&key);
        found
            .and_then(|p| p.as_data().cloned())
            .unwrap_or(Value::Undefined)
    }

    /// The `name` own property of a function object, if it has one.
    pub(crate) fn function_name(&mut self, f: &Value) -> Option<JsStr> {
        let Value::Object(o) = f else { return None };
        let key = PropKey::Str(self.names.name.clone());
        let p = o.borrow().get_own(&key);
        match p.and_then(|p| p.as_data().cloned()) {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }

    /// Refuse to run `Error.prepareStackTrace` for the duration of `f`.
    ///
    /// The stack-overflow error is raised with no room left to call anything,
    /// so the hook has to be skipped rather than invoked and failed.
    pub(crate) fn without_stack_hook<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let saved = self.in_build_stack_trace;
        self.in_build_stack_trace = true;
        let r = f(self);
        self.in_build_stack_trace = saved;
        r
    }

    /// The `stack` an error raised by the parser should carry.
    ///
    /// There is no frame to describe the failure, so a synthetic one carrying
    /// the file and position stands in for it.
    pub(crate) fn build_parse_stack(&mut self, filename: &str, line: u32, column: u32) -> Value {
        let prepare = self.error_prepare_stack.clone();
        if !self.is_callable(&prepare) || self.in_build_stack_trace {
            let text = format!("    at {filename}:{line}:{column}\n");
            return Value::Str(self.intern(&text));
        }
        self.in_build_stack_trace = true;
        let site = crate::builtins::callsite::CallSiteData {
            filename: Value::Str(self.intern(filename)),
            func: Value::Null,
            func_name: Value::Null,
            native: false,
            constructor: false,
            line: line as i32,
            column: column as i32,
        };
        let array = crate::builtins::callsite::callsite_array(self, vec![site]);
        let result = self
            .call(prepare, Value::Undefined, &[Value::Undefined, array])
            .unwrap_or(Value::Null);
        self.in_build_stack_trace = false;
        result
    }

    /// The value `stack` should hold for an error created right now.
    ///
    /// `depth` is how many of the recorded frames to consider, counted from the
    /// outermost, and `skip_above` names a function to start below -- which is
    /// how `Error.captureStackTrace` hides its own caller.
    pub(crate) fn build_stack_value(&mut self, depth: usize, skip_above: Option<&Value>) -> Value {
        // An error thrown while a hook runs must not re-enter the hook.
        if self.in_build_stack_trace {
            return Value::Str(self.intern(""));
        }
        self.flush_trace_pc();
        let limit = self.stack_trace_limit();
        let depth = depth.min(self.frame_trace.len());

        // The recorded trace runs outermost-first, so walking it backwards
        // visits the innermost frame first, as a stack trace reads.
        let mut chosen: Vec<TraceFrame> = Vec::new();
        let mut skipping = skip_above.is_some();
        for frame in self.frame_trace[..depth].iter().rev().cloned() {
            if skipping {
                // Everything up to and including the named function is hidden.
                if let Some(target) = skip_above {
                    if Value::same_value(&frame.callee, target) {
                        skipping = false;
                    }
                }
                continue;
            }
            if chosen.len() >= limit {
                break;
            }
            chosen.push(frame);
        }
        // A filter that matched nothing leaves the whole trace visible.
        if skipping {
            for frame in self.frame_trace[..depth].iter().rev().cloned() {
                if chosen.len() >= limit {
                    break;
                }
                chosen.push(frame);
            }
        }

        self.name_frames(&mut chosen);

        let prepare = self.error_prepare_stack.clone();
        if !self.is_callable(&prepare) {
            let mut out = String::new();
            for frame in &chosen {
                out.push_str(&format_frame(frame));
            }
            return Value::Str(self.intern(&out));
        }

        self.in_build_stack_trace = true;
        let sites: Vec<crate::builtins::callsite::CallSiteData> = chosen
            .iter()
            .map(|frame| self.callsite_data(frame))
            .collect();
        let array = crate::builtins::callsite::callsite_array(self, sites);
        // The hook decides what `stack` means; one that throws leaves it null,
        // exactly as upstream does rather than letting the failure escape.
        let result = self
            .call(prepare, Value::Undefined, &[Value::Undefined, array])
            .unwrap_or(Value::Null);
        self.in_build_stack_trace = false;
        result
    }

    /// Describe one recorded frame the way a `CallSite` reports it.
    fn callsite_data(&mut self, frame: &TraceFrame) -> crate::builtins::callsite::CallSiteData {
        let func_name = match frame.name.as_ref() {
            Some(n) if !n.is_empty() => Value::Str(n.clone()),
            _ => Value::Null,
        };
        // A built-in has no source, so every position reads back as null.
        let (filename, line, column) = match frame.func.as_ref() {
            Some(func) => {
                let file = match func.filename.as_ref() {
                    Some(f) => Value::Str(f.clone()),
                    None => Value::Null,
                };
                let (l, c) = position_in(func, frame.pc)
                    .map(|(l, c)| (l as i32, c as i32))
                    .unwrap_or((-1, -1));
                (file, l, c)
            }
            None => (Value::Null, -1, -1),
        };
        crate::builtins::callsite::CallSiteData {
            filename,
            func: frame.callee.clone(),
            func_name,
            native: frame.func.is_none(),
            constructor: frame.is_ctor,
            line,
            column,
        }
    }

    /// Build a `SuppressedError` from the intrinsic directly, so that a script
    /// cannot redirect it by replacing `SuppressedError.prototype.constructor`.
    /// An `AggregateError` over `errors`, which is what `Promise.any` reports
    /// when every input rejected.
    pub fn new_aggregate_error(&mut self, errors: Value, message: Option<JsStr>) -> Value {
        let proto = self
            .intrinsics
            .aggregate_error_prototype
            .clone()
            .or_else(|| self.intrinsics.error_prototype.clone());
        let obj = self.alloc_object(JsObject::new(ClassId::Error, proto));
        let key = PropKey::from_string(&self.intern("errors"));
        self.define_own(&obj, key, Property::data(errors, PropFlags::C_W));
        if let Some(m) = message {
            self.define_own(
                &obj,
                PropKey::Str(self.names.message.clone()),
                Property::data(Value::Str(m), PropFlags::C_W),
            );
        }
        self.attach_current_stack(&obj);
        Value::Object(obj)
    }

    pub fn new_suppressed_error(&mut self, error: Value, suppressed: Value) -> Value {
        let proto = self
            .intrinsics
            .suppressed_error_prototype
            .clone()
            .or_else(|| self.intrinsics.error_prototype.clone());
        let obj = self.alloc_object(JsObject::new(ClassId::Error, proto));
        for (name, v) in [("error", error), ("suppressed", suppressed)] {
            let key = PropKey::from_string(&self.intern(name));
            self.define_own(&obj, key, Property::data(v, PropFlags::C_W));
        }
        let msg = self.intern("An error was suppressed during disposal");
        self.define_own(
            &obj,
            PropKey::Str(self.names.message.clone()),
            Property::data(Value::Str(msg), PropFlags::C_W),
        );
        self.attach_current_stack(&obj);
        Value::Object(obj)
    }

    pub fn type_error(&mut self, message: &str) -> Value {
        self.make_error(ErrorKind::Type, message)
    }

    pub fn range_error(&mut self, message: &str) -> Value {
        self.make_error(ErrorKind::Range, message)
    }

    pub fn reference_error(&mut self, message: &str) -> Value {
        self.make_error(ErrorKind::Reference, message)
    }

    pub fn syntax_error(&mut self, message: &str) -> Value {
        self.make_error(ErrorKind::Syntax, message)
    }

    /// Throw a `TypeError`, as an `Err` ready to propagate.
    pub fn throw_type<T>(&mut self, message: &str) -> JsResult<T> {
        Err(self.type_error(message))
    }

    pub fn throw_range<T>(&mut self, message: &str) -> JsResult<T> {
        Err(self.range_error(message))
    }

    pub fn throw_syntax<T>(&mut self, message: &str) -> JsResult<T> {
        Err(self.syntax_error(message))
    }

    pub fn throw_reference<T>(&mut self, message: &str) -> JsResult<T> {
        Err(self.reference_error(message))
    }

    /// An `InternalError`, which is what an allocation the engine could not
    /// make is reported as.
    pub fn throw_internal<T>(&mut self, message: &str) -> JsResult<T> {
        Err(self.make_error(ErrorKind::Internal, message))
    }

    // ---- symbols -----------------------------------------------------------

    /// `Symbol.for`: look up or create a registered symbol.
    pub fn symbol_for(&mut self, key: &str) -> Symbol {
        if let Some(s) = self.symbol_registry.get(key) {
            return s.clone();
        }
        let desc = self.intern(key);
        let sym = new_symbol(Some(desc));
        sym.registered.set(true);
        self.symbol_registry.insert(key.to_string(), sym.clone());
        sym
    }

    /// The name of a well-known symbol, for a host that needs to write one
    /// down and find it again.
    pub fn well_known_name(&self, s: &Symbol) -> Option<&'static str> {
        crate::names::WellKnownSymbol::all()
            .iter()
            .find(|w| crate::symbol::same_symbol(self.well_known.get(**w), s))
            .map(|w| w.description())
    }

    /// The well-known symbol a name refers to.
    pub fn well_known_by_name(&self, name: &str) -> Option<Symbol> {
        crate::names::WellKnownSymbol::all()
            .iter()
            .find(|w| w.description() == name)
            .map(|w| self.well_known.get(*w).clone())
    }

    /// Whether a symbol came from `Symbol.for`.
    pub fn is_registered_symbol(&self, s: &Symbol) -> bool {
        s.registered.get()
    }

    /// Build a fresh unique symbol.
    pub fn new_symbol(&mut self, description: Option<JsStr>) -> Symbol {
        crate::symbol::new_symbol(description)
    }

    /// `Symbol.keyFor`: the registry key of a registered symbol.
    pub fn symbol_key_for(&self, sym: &Symbol) -> Option<JsStr> {
        if !sym.registered.get() {
            return None;
        }
        sym.description.clone()
    }

    // ---- global lexical bindings -------------------------------------------

    /// Top-level `let`/`const` live in a declarative record, not on the global
    /// object, so `let x` does not create `globalThis.x`.
    pub fn define_global_lexical(&mut self, name: &JsStr, value: Value, writable: bool) {
        self.global_lexicals
            .insert(lexical_key(name), (value, writable));
    }

    pub fn get_global_lexical(&self, name: &JsStr) -> Option<&Value> {
        self.global_lexicals.get(&lexical_key(name)).map(|(v, _)| v)
    }

    /// Assign to a global lexical binding.
    ///
    /// Returns `Ok(false)` when there is no such binding, and an error when it
    /// is a `const`.
    pub fn set_global_lexical(&mut self, name: &JsStr, value: Value) -> JsResult<bool> {
        let writable = match self.global_lexicals.get(&lexical_key(name)) {
            Some((v, _)) if v.is_uninitialized() => {
                return Err(
                    self.reference_error("cannot access a binding before it is initialised")
                );
            }
            Some((_, w)) => *w,
            None => return Ok(false),
        };
        if !writable {
            let text = name.to_string_lossy();
            return Err(self.type_error(&format!("assignment to the constant '{text}'")));
        }
        self.global_lexicals
            .insert(lexical_key(name), (value, true));
        Ok(true)
    }

    /// Initialise a global lexical binding, which is allowed even for a
    /// `const` because it is what leaves the temporal dead zone.
    pub fn init_global_lexical(&mut self, name: &JsStr, value: Value) {
        let writable = self
            .global_lexicals
            .get(&lexical_key(name))
            .map(|(_, w)| *w)
            .unwrap_or(true);
        self.global_lexicals
            .insert(lexical_key(name), (value, writable));
    }

    pub fn has_global_lexical(&self, name: &JsStr) -> bool {
        self.global_lexicals.contains_key(&lexical_key(name))
    }

    // ---- modules -----------------------------------------------------------

    pub fn register_module(&mut self, specifier: &str, module: Gc<JsObject>) {
        self.modules.insert(specifier.to_string(), module);
    }

    pub fn lookup_module(&self, specifier: &str) -> Option<Gc<JsObject>> {
        self.modules.get(specifier).cloned()
    }

    // ---- jobs --------------------------------------------------------------

    pub fn enqueue_job(&mut self, func: Value, args: Vec<Value>) {
        // A registration that has just become unreachable has to be cleaned up
        // before the job being queued now, since the queue runs in order and a
        // script may well be queueing the very task that observes the cleanup.
        self.sweep_registries();
        self.jobs.push(Job { func, args });
    }

    /// Record a new `FinalizationRegistry` for later sweeps.
    pub(crate) fn register_registry(&mut self, weak: WeakGc<JsObject>) {
        self.registries.push(weak);
    }

    pub(crate) fn take_registries(&mut self) -> Vec<WeakGc<JsObject>> {
        core::mem::take(&mut self.registries)
    }

    /// Put back the registries that are still alive, keeping any registered
    /// while the sweep was running.
    pub(crate) fn restore_registries(&mut self, mut live: Vec<WeakGc<JsObject>>) {
        live.append(&mut self.registries);
        self.registries = live;
    }

    /// Queue a cleanup job for every registration whose target has died.
    pub fn sweep_registries(&mut self) {
        if self.registries.is_empty() {
            return;
        }
        crate::builtins::misc::sweep_registries(self);
    }

    pub fn has_pending_jobs(&self) -> bool {
        !self.jobs.is_empty()
    }

    /// Drain the microtask queue, running each job to completion.
    ///
    /// Returns the first error a job produced, after draining the rest, since an
    /// unhandled job failure must not silently strand the remaining queue.
    pub fn run_jobs(&mut self) -> JsResult<()> {
        let mut first_error = None;
        self.sweep_registries();
        while !self.jobs.is_empty() {
            let batch: Vec<Job> = core::mem::take(&mut self.jobs);
            for job in batch {
                let r = self.call(job.func.clone(), Value::Undefined, &job.args);
                if let Err(e) = r {
                    if first_error.is_none() {
                        first_error = Some(e);
                    }
                }
            }
        }
        match first_error {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// Key a global lexical binding by its interned string's identity.
///
/// Names are interned, so the allocation address uniquely identifies the text.
fn lexical_key(name: &JsStr) -> usize {
    Ptr::as_ptr(name) as *const u8 as usize
}

impl Drop for Context {
    /// Let go of the roots, then collect.
    ///
    /// The global object refers to itself through `globalThis`, and the
    /// intrinsics form cycles of their own, so reference counting alone would
    /// leave them behind. Dropping the roots first and running the collector
    /// once means a finaliser an embedder attached still runs when the realm
    /// goes away.
    fn drop(&mut self) {
        self.global = None;
        self.intrinsics = Intrinsics::default();
        self.global_lexicals.clear();
        self.symbol_registry.clear();
        self.modules.clear();
        self.jobs.clear();
        self.registries.clear();
        self.frame_trace.clear();
        self.trace_pc = 0;
        self.spare_frames.clear();
        self.spare_args.clear();
        self.spare_stacks.clear();
        self.spare_bindings.clear();
        self.spare_record = None;
        self.spare_arrays = [None, None];
        self.spare_capture.clear();
        self.spare_arrow = None;
        self.interrupt_handler = None;
        self.rejection_tracker = None;
        self.promise_hook = None;
        self.error_prepare_stack = Value::Undefined;
        self.error_stack_trace_limit = Value::Undefined;
        self.new_target = Value::Undefined;
        self.current_callee = Value::Undefined;
        self.heap.collect();
    }
}

impl Default for Context {
    fn default() -> Self {
        Context::new()
    }
}

/// Convenience for reading a property of an object without a borrow guard
/// escaping to the caller.
pub fn own_property(obj: &Gc<JsObject>, key: &PropKey) -> Option<Property> {
    obj.borrow().get_own(key)
}

/// True when the property is an accessor with no getter, which reads as
/// `undefined` rather than calling anything.
pub fn accessor_get(prop: &Property) -> Option<Value> {
    match &prop.value {
        PropValue::Accessor(a) => a.get.clone(),
        PropValue::Value(_) => None,
    }
}

/// The `JsString` re-export keeps call sites in this module short.
pub(crate) type _JsString = JsString;
