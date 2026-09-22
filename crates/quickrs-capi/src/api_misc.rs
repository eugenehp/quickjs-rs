//! Buffers, typed arrays, promises, modules and the job queue.

#![allow(non_snake_case)]

use crate::api_core::{borrow_args, cstr};
use crate::conv::*;
use crate::state::*;
use crate::types::*;
use core::ffi::{c_char, c_int, c_void};
use quickrs_core::builtins::typedarray::ElementType;
use quickrs_core::object::{ClassId, ObjectData};
use quickrs_core::value::{PropKey, Value};
extern crate alloc;

// ---------------------------------------------------------------------------
// ArrayBuffer
// ---------------------------------------------------------------------------

/// The host's reallocation callback, which the engine calls once with a size
/// of zero when it is finished with the memory.
struct ExternalBuffer {
    rt: *mut JSRuntime,
    realloc: Option<JSReallocArrayBufferDataFunc>,
    opaque: *mut c_void,
}

// SAFETY: only ever used on the thread that owns the buffer's heap.
unsafe impl Send for ExternalBuffer {}
unsafe impl Sync for ExternalBuffer {}

impl quickrs_core::buffer::ExternalMemory for ExternalBuffer {
    fn resize(&self, ptr: *mut u8, _old_len: usize, new_len: usize) -> Option<*mut u8> {
        let f = self.realloc?;
        // A non-zero size asks for a resize; the host answers with where the
        // block now lives, or null if it cannot.
        // SAFETY: the host registered this function with the memory.
        let p = unsafe { f(self.rt, self.opaque, ptr as *mut c_void, new_len) };
        (!p.is_null()).then_some(p as *mut u8)
    }

    fn release(&self, ptr: *mut u8, _len: usize) {
        let Some(f) = self.realloc else { return };
        // A size of zero is upstream's signal to free.
        // SAFETY: the host registered this function with the memory.
        unsafe { f(self.rt, self.opaque, ptr as *mut c_void, 0) };
    }
}

/// Wrap memory the host allocated, without copying it.
///
/// The buffer reads and writes the caller's bytes in place, and calls
/// `realloc_func` with a size of zero exactly once -- when the buffer is
/// detached, or when it is collected, whichever comes first.
///
/// # Safety
/// `buf` must point to `len` bytes that stay valid until the engine releases
/// them.
#[no_mangle]
pub unsafe extern "C" fn JS_NewArrayBuffer(
    c: *mut JSContext,
    buf: *mut u8,
    len: usize,
    max_len: usize,
    realloc_func: Option<JSReallocArrayBufferDataFunc>,
    opaque: *mut c_void,
    is_shared: bool,
) -> JSValue {
    let state = unsafe { ctx(c) };
    // With no memory to adopt there is nothing external about it.
    if buf.is_null() {
        let obj = state.core.new_array_buffer(len, is_shared);
        if max_len > 0 {
            if let ObjectData::Buffer(b) = &mut obj.borrow_mut().data {
                b.max_byte_length = Some(max_len);
            }
        }
        return to_js(Value::Object(obj));
    }
    let obj = state.core.new_array_buffer(0, is_shared);
    let release: Option<quickrs_core::sys::Ptr<dyn quickrs_core::buffer::ExternalMemory>> =
        realloc_func.map(|f| {
            quickrs_core::sys::Ptr::new(ExternalBuffer {
                rt: state.rt as *mut JSRuntime,
                realloc: Some(f),
                opaque,
            }) as quickrs_core::sys::Ptr<dyn quickrs_core::buffer::ExternalMemory>
        });
    {
        let mut borrowed = obj.borrow_mut();
        if let ObjectData::Buffer(b) = &mut borrowed.data {
            // SAFETY: the caller promised the memory outlives the buffer.
            b.bytes = unsafe { quickrs_core::buffer::Bytes::external(buf, len, release) };
            // A non-zero maximum is what makes the buffer resizable.
            b.max_byte_length = (max_len > 0).then_some(max_len);
        }
    }
    to_js(Value::Object(obj))
}

/// # Safety
/// `buf` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn JS_NewArrayBufferCopy(
    c: *mut JSContext,
    buf: *const u8,
    len: usize,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let obj = state.core.new_array_buffer(len, false);
    if len > 0 && !buf.is_null() {
        if let ObjectData::Buffer(b) = &mut obj.borrow_mut().data {
            // SAFETY: the caller promised `len` readable bytes.
            let src = unsafe { core::slice::from_raw_parts(buf, len) };
            b.bytes.copy_from_slice(src);
        }
    }
    to_js(Value::Object(obj))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_DetachArrayBuffer(_ctx: *mut JSContext, obj: JSValue) {
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return;
    };
    let mut borrowed = o.borrow_mut();
    if let ObjectData::Buffer(b) = &mut borrowed.data {
        b.detached = true;
        // Replacing the bytes drops them, which releases external memory back
        // to the host exactly once: the buffer no longer holds any.
        b.bytes = quickrs_core::buffer::Bytes::default();
    }
}

/// The bytes behind an `ArrayBuffer`.
///
/// The pointer is into the engine's own allocation and stays valid while the
/// buffer does and is not resized.
///
/// # Safety
/// `psize` must be writable or null.
#[no_mangle]
pub unsafe extern "C" fn JS_GetArrayBuffer(
    _ctx: *mut JSContext,
    psize: *mut usize,
    obj: JSValue,
) -> *mut u8 {
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return core::ptr::null_mut();
    };
    let mut b = o.borrow_mut();
    match &mut b.data {
        ObjectData::Buffer(buf) if !buf.detached => {
            if !psize.is_null() {
                unsafe { *psize = buf.bytes.len() };
            }
            buf.bytes.as_mut_ptr()
        }
        _ => {
            if !psize.is_null() {
                unsafe { *psize = 0 };
            }
            core::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn JS_IsImmutableArrayBuffer(obj: JSValue) -> c_int {
    // Anything that is not a buffer at all is `-1`, not `false`.
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return -1;
    };
    let b = o.borrow();
    match &b.data {
        ObjectData::Buffer(buf) => c_int::from(buf.immutable),
        _ => -1,
    }
}

#[no_mangle]
pub extern "C" fn JS_SetImmutableArrayBuffer(obj: JSValue, immutable: bool) -> c_int {
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return -1;
    };
    let mut borrowed = o.borrow_mut();
    match &mut borrowed.data {
        ObjectData::Buffer(buf) => {
            buf.immutable = immutable;
            0
        }
        _ => -1,
    }
}

// ---------------------------------------------------------------------------
// Typed arrays
// ---------------------------------------------------------------------------

/// The engine's element type for upstream's `JSTypedArrayEnum`.
fn element_type(kind: c_int) -> Option<ElementType> {
    Some(match kind {
        JS_TYPED_ARRAY_UINT8C => ElementType::Uint8Clamped,
        JS_TYPED_ARRAY_INT8 => ElementType::Int8,
        JS_TYPED_ARRAY_UINT8 => ElementType::Uint8,
        JS_TYPED_ARRAY_INT16 => ElementType::Int16,
        JS_TYPED_ARRAY_UINT16 => ElementType::Uint16,
        JS_TYPED_ARRAY_INT32 => ElementType::Int32,
        JS_TYPED_ARRAY_UINT32 => ElementType::Uint32,
        JS_TYPED_ARRAY_BIG_INT64 => ElementType::BigInt64,
        JS_TYPED_ARRAY_BIG_UINT64 => ElementType::BigUint64,
        JS_TYPED_ARRAY_FLOAT16 => ElementType::Float16,
        JS_TYPED_ARRAY_FLOAT32 => ElementType::Float32,
        JS_TYPED_ARRAY_FLOAT64 => ElementType::Float64,
        _ => return None,
    })
}

/// The reverse, for `JS_GetTypedArrayType`.
fn element_kind(ty: ElementType) -> c_int {
    match ty {
        ElementType::Uint8Clamped => JS_TYPED_ARRAY_UINT8C,
        ElementType::Int8 => JS_TYPED_ARRAY_INT8,
        ElementType::Uint8 => JS_TYPED_ARRAY_UINT8,
        ElementType::Int16 => JS_TYPED_ARRAY_INT16,
        ElementType::Uint16 => JS_TYPED_ARRAY_UINT16,
        ElementType::Int32 => JS_TYPED_ARRAY_INT32,
        ElementType::Uint32 => JS_TYPED_ARRAY_UINT32,
        ElementType::BigInt64 => JS_TYPED_ARRAY_BIG_INT64,
        ElementType::BigUint64 => JS_TYPED_ARRAY_BIG_UINT64,
        ElementType::Float16 => JS_TYPED_ARRAY_FLOAT16,
        ElementType::Float32 => JS_TYPED_ARRAY_FLOAT32,
        ElementType::Float64 => JS_TYPED_ARRAY_FLOAT64,
    }
}

#[no_mangle]
pub extern "C" fn JS_GetTypedArrayType(obj: JSValue) -> c_int {
    let value = unsafe { from_js_borrowed(obj) };
    match quickrs_core::context::Context::typed_array_type(&value) {
        Some(ty) => element_kind(ty),
        None => -1,
    }
}

/// # Safety
/// `c` must be live and `argv` hold `argc` borrowed values.
#[no_mangle]
pub unsafe extern "C" fn JS_NewTypedArray(
    c: *mut JSContext,
    argc: c_int,
    argv: *mut JSValue,
    array_type: c_int,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let Some(ty) = element_type(array_type) else {
        let e = state.core.make_error(
            quickrs_core::context::ErrorKind::Range,
            "invalid typed array type",
        );
        return state.throw(e);
    };
    let args = unsafe { borrow_args(argc, argv) };
    // Built by calling the constructor, so every form the specification
    // accepts -- a length, a buffer, an iterable -- behaves as script sees it.
    let name = ty.name();
    let key = PropKey::from_string(&state.core.intern(name));
    let global = Value::Object(state.core.global());
    let r = state
        .core
        .get_property(&global, &key)
        .and_then(|ctor| state.core.construct(ctor, &args));
    state.result(r)
}

/// # Safety
/// `c` must be a live context; the offsets are written when non-null.
#[no_mangle]
pub unsafe extern "C" fn JS_GetTypedArrayBuffer(
    c: *mut JSContext,
    obj: JSValue,
    pbyte_offset: *mut usize,
    pbyte_length: *mut usize,
    pbytes_per_element: *mut usize,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return JS_EXCEPTION;
    };
    let (buffer, offset, length) = {
        let b = o.borrow();
        match &b.data {
            ObjectData::View(v) => (v.buffer.clone(), v.byte_offset, v.byte_length),
            _ => {
                let e = state
                    .core
                    .make_error(quickrs_core::context::ErrorKind::Type, "not a typed array");
                return state.throw(e);
            }
        }
    };
    if !pbyte_offset.is_null() {
        unsafe { *pbyte_offset = offset };
    }
    if !pbyte_length.is_null() {
        let len = length.unwrap_or_else(|| state.core.view_byte_length(&o));
        unsafe { *pbyte_length = len };
    }
    if !pbytes_per_element.is_null() {
        let size = quickrs_core::context::Context::typed_array_type(&Value::Object(o.clone()))
            .map(|t| t.size())
            .unwrap_or(1);
        unsafe { *pbytes_per_element = size };
    }
    to_js(Value::Object(buffer))
}

/// The bytes of a `Uint8Array`, or of any typed array viewing them.
///
/// # Safety
/// `psize` must be writable or null.
#[no_mangle]
pub unsafe extern "C" fn JS_GetUint8Array(
    c: *mut JSContext,
    psize: *mut usize,
    obj: JSValue,
) -> *mut u8 {
    let state = unsafe { ctx(c) };
    if !psize.is_null() {
        unsafe { *psize = 0 };
    }
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return core::ptr::null_mut();
    };
    // Upstream answers for a `Uint8Array` and nothing else, so an array of a
    // different element type reports no bytes rather than reinterpreting them.
    if o.borrow().class != ClassId::Uint8Array {
        return core::ptr::null_mut();
    }
    let (buffer, offset, length) = {
        let b = o.borrow();
        match &b.data {
            ObjectData::View(v) => (v.buffer.clone(), v.byte_offset, v.byte_length),
            _ => return core::ptr::null_mut(),
        }
    };
    let len = length.unwrap_or_else(|| state.core.view_byte_length(&o));
    if !psize.is_null() {
        unsafe { *psize = len };
    }
    let mut b = buffer.borrow_mut();
    match &mut b.data {
        ObjectData::Buffer(buf) if !buf.detached && offset <= buf.bytes.len() => {
            // SAFETY: the offset was just checked against the length.
            unsafe { buf.bytes.as_mut_ptr().add(offset) }
        }
        _ => core::ptr::null_mut(),
    }
}

/// # Safety
/// `buf` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn JS_NewUint8Array(
    c: *mut JSContext,
    buf: *mut u8,
    len: usize,
    realloc_func: Option<JSReallocArrayBufferDataFunc>,
    opaque: *mut c_void,
    is_shared: bool,
) -> JSValue {
    let buffer = unsafe { JS_NewArrayBuffer(c, buf, len, 0, realloc_func, opaque, is_shared) };
    let state = unsafe { ctx(c) };
    let Value::Object(b) = (unsafe { from_js(buffer) }) else {
        return JS_EXCEPTION;
    };
    let array = state.core.new_typed_array(ElementType::Uint8, b, 0, None);
    to_js(Value::Object(array))
}

/// # Safety
/// `buf` must point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn JS_NewUint8ArrayCopy(
    c: *mut JSContext,
    buf: *const u8,
    len: usize,
) -> JSValue {
    let buffer = unsafe { JS_NewArrayBufferCopy(c, buf, len) };
    let state = unsafe { ctx(c) };
    let Value::Object(b) = (unsafe { from_js(buffer) }) else {
        return JS_EXCEPTION;
    };
    let array = state.core.new_typed_array(ElementType::Uint8, b, 0, None);
    to_js(Value::Object(array))
}

// ---------------------------------------------------------------------------
// Promises
// ---------------------------------------------------------------------------

/// # Safety
/// `c` must be live; `resolving_funcs` takes two values when non-null.
#[no_mangle]
pub unsafe extern "C" fn JS_NewPromiseCapability(
    c: *mut JSContext,
    resolving_funcs: *mut JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let promise = state.core.new_promise();
    let (resolve, reject) = state.core.promise_resolving_functions(&promise);
    if !resolving_funcs.is_null() {
        unsafe {
            *resolving_funcs = to_js(resolve);
            *resolving_funcs.add(1) = to_js(reject);
        }
    }
    to_js(Value::Object(promise))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewSettledPromise(
    c: *mut JSContext,
    is_reject: bool,
    value: JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let promise = state.core.new_promise();
    let v = unsafe { from_js_borrowed(value) };
    state.core.settle_promise(&promise, v, is_reject);
    to_js(Value::Object(promise))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_PromiseState(c: *mut JSContext, promise: JSValue) -> c_int {
    let _ = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(promise) }) else {
        return -1;
    };
    let b = o.borrow();
    match &b.data {
        ObjectData::Promise(p) => match p.state {
            quickrs_core::builtins::promise::PromiseState::Pending => JS_PROMISE_PENDING,
            quickrs_core::builtins::promise::PromiseState::Fulfilled(_) => JS_PROMISE_FULFILLED,
            quickrs_core::builtins::promise::PromiseState::Rejected(_) => JS_PROMISE_REJECTED,
        },
        _ => -1,
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_PromiseResult(c: *mut JSContext, promise: JSValue) -> JSValue {
    let _ = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(promise) }) else {
        return JS_UNDEFINED;
    };
    let b = o.borrow();
    match &b.data {
        ObjectData::Promise(p) => match &p.state {
            quickrs_core::builtins::promise::PromiseState::Fulfilled(v)
            | quickrs_core::builtins::promise::PromiseState::Rejected(v) => to_js(v.clone()),
            quickrs_core::builtins::promise::PromiseState::Pending => JS_UNDEFINED,
        },
        _ => JS_UNDEFINED,
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_PromiseMarkAsHandled(c: *mut JSContext, promise: JSValue) {
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(promise) }) else {
        return;
    };
    // If the host was told this promise rejected unhandled, it is told once
    // more that it has been taken care of; otherwise the flag is simply set.
    state.core.report_rejection_handled(&o);
    let mut borrowed = o.borrow_mut();
    if let ObjectData::Promise(p) = &mut borrowed.data {
        p.handled = true;
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_PromiseThen(
    c: *mut JSContext,
    promise: JSValue,
    on_fulfilled: JSValue,
    on_rejected: JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let p = unsafe { from_js_borrowed(promise) };
    let f = unsafe { from_js_borrowed(on_fulfilled) };
    let r = unsafe { from_js_borrowed(on_rejected) };
    let key = PropKey::from_string(&state.core.intern("then"));
    let result = state
        .core
        .get_property(&p, &key)
        .and_then(|then| state.core.call(then, p.clone(), &[f, r]));
    state.result(result)
}

/// The host's rejection callback, in the shape the engine reports to.
struct CRejectionTracker {
    ctx: *mut JSContext,
    func: JSHostPromiseRejectionTracker,
    opaque: *mut c_void,
}

impl quickrs_core::context::RejectionTracker for CRejectionTracker {
    fn on_rejection(
        &mut self,
        _core: &mut quickrs_core::context::Context,
        promise: &quickrs_core::gc::Gc<quickrs_core::object::JsObject>,
        reason: &Value,
        is_handled: bool,
    ) {
        let p = to_js_borrowed(&Value::Object(promise.clone()));
        let r = to_js_borrowed(reason);
        // SAFETY: the host registered this function for this runtime.
        unsafe { (self.func)(self.ctx, p, r, is_handled, self.opaque) };
    }
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetHostPromiseRejectionTracker(
    rt_ptr: *mut JSRuntime,
    cb: Option<JSHostPromiseRejectionTracker>,
    opaque: *mut c_void,
) {
    let r = unsafe { rt(rt_ptr) };
    r.rejection_tracker = cb.map(|f| (f, opaque));
    for c in &r.contexts {
        if c.is_null() {
            continue;
        }
        install_rejection_tracker(*c, cb, opaque);
    }
}

/// Give one context the runtime's rejection tracker.
pub(crate) fn install_rejection_tracker(
    c: *mut ContextState,
    cb: Option<JSHostPromiseRejectionTracker>,
    opaque: *mut c_void,
) {
    let tracker: Option<Box<dyn quickrs_core::context::RejectionTracker>> = cb.map(|f| {
        Box::new(CRejectionTracker {
            ctx: c as *mut JSContext,
            func: f,
            opaque,
        }) as Box<dyn quickrs_core::context::RejectionTracker>
    });
    // SAFETY: the caller passed a live context.
    unsafe { &mut *c }.core.set_rejection_tracker(tracker);
}

/// The host's promise hook, in the shape the engine reports to.
struct CPromiseHook {
    ctx: *mut JSContext,
    func: JSPromiseHook,
    opaque: *mut c_void,
}

impl quickrs_core::context::PromiseHook for CPromiseHook {
    fn on_promise(
        &mut self,
        _core: &mut quickrs_core::context::Context,
        stage: quickrs_core::context::PromiseStage,
        promise: &quickrs_core::gc::Gc<quickrs_core::object::JsObject>,
        parent: Option<&quickrs_core::gc::Gc<quickrs_core::object::JsObject>>,
    ) {
        use quickrs_core::context::PromiseStage::*;
        let kind = match stage {
            Init => JS_PROMISE_HOOK_INIT,
            Before => JS_PROMISE_HOOK_BEFORE,
            After => JS_PROMISE_HOOK_AFTER,
            Resolve => JS_PROMISE_HOOK_RESOLVE,
        };
        let p = to_js_borrowed(&Value::Object(promise.clone()));
        let parent = match parent {
            Some(o) => to_js_borrowed(&Value::Object(o.clone())),
            None => JS_UNDEFINED,
        };
        // SAFETY: the host registered this function for this runtime.
        unsafe { (self.func)(self.ctx, kind, p, parent, self.opaque) };
    }
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetPromiseHook(
    rt_ptr: *mut JSRuntime,
    hook: Option<JSPromiseHook>,
    opaque: *mut c_void,
) {
    let r = unsafe { rt(rt_ptr) };
    r.promise_hook = hook.map(|f| (f, opaque));
    for c in &r.contexts {
        if c.is_null() {
            continue;
        }
        install_promise_hook(*c, hook, opaque);
    }
}

/// Give one context the runtime's promise hook.
pub(crate) fn install_promise_hook(
    c: *mut ContextState,
    hook: Option<JSPromiseHook>,
    opaque: *mut c_void,
) {
    let installed: Option<Box<dyn quickrs_core::context::PromiseHook>> = hook.map(|f| {
        Box::new(CPromiseHook {
            ctx: c as *mut JSContext,
            func: f,
            opaque,
        }) as Box<dyn quickrs_core::context::PromiseHook>
    });
    // SAFETY: the caller passed a live context.
    unsafe { &mut *c }.core.set_promise_hook(installed);
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

/// # Safety
/// `c` must be live and `argv` hold `argc` borrowed values.
#[no_mangle]
pub unsafe extern "C" fn JS_EnqueueJob(
    c: *mut JSContext,
    job_func: JSJobFunc,
    argc: c_int,
    argv: *mut JSValue,
) -> c_int {
    let state = unsafe { ctx(c) };
    let args = unsafe { borrow_args(argc, argv) };
    let r = unsafe { runtime_of(state) };
    r.jobs.push_back(PendingJob {
        ctx: c,
        func: job_func,
        args,
    });
    0
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_IsJobPending(rt_ptr: *mut JSRuntime) -> bool {
    let r = unsafe { rt(rt_ptr) };
    if !r.jobs.is_empty() {
        return true;
    }
    r.contexts
        .iter()
        .any(|c| !c.is_null() && unsafe { &**c }.core.has_pending_jobs())
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_GetPendingJobContext(rt_ptr: *mut JSRuntime) -> *mut JSContext {
    let r = unsafe { rt(rt_ptr) };
    if let Some(job) = r.jobs.front() {
        return job.ctx;
    }
    for c in &r.contexts {
        if !c.is_null() && unsafe { &**c }.core.has_pending_jobs() {
            return *c as *mut JSContext;
        }
    }
    core::ptr::null_mut()
}

/// Run one pending job, reporting 1 if one ran, 0 if none was waiting and -1
/// if the job threw.
///
/// # Safety
/// `rt` must be live and `pctx` writable or null.
#[no_mangle]
pub unsafe extern "C" fn JS_ExecutePendingJob(
    rt_ptr: *mut JSRuntime,
    pctx: *mut *mut JSContext,
) -> c_int {
    let r = unsafe { rt(rt_ptr) };
    if let Some(job) = r.jobs.pop_front() {
        if !pctx.is_null() {
            unsafe { *pctx = job.ctx };
        }
        let mut argv: Vec<JSValue> = job.args.iter().map(to_js_borrowed).collect();
        // SAFETY: the host registered this function when it queued the job.
        let ret = unsafe { (job.func)(job.ctx, argv.len() as c_int, argv.as_mut_ptr()) };
        if ret.tag == JS_TAG_EXCEPTION {
            return -1;
        }
        unsafe { free_js(ret) };
        return 1;
    }
    // The engine's own microtasks, queued by promises rather than by a host.
    for c in &r.contexts {
        if c.is_null() {
            continue;
        }
        let state = unsafe { &mut **c };
        if !state.core.has_pending_jobs() {
            continue;
        }
        if !pctx.is_null() {
            unsafe { *pctx = *c as *mut JSContext };
        }
        return match state.core.run_jobs() {
            Ok(()) => 1,
            Err(e) => {
                state.exception = Some(e);
                -1
            }
        };
    }
    if !pctx.is_null() {
        unsafe { *pctx = core::ptr::null_mut() };
    }
    0
}

// ---------------------------------------------------------------------------
// Modules
// ---------------------------------------------------------------------------

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetModuleLoaderFunc(
    rt_ptr: *mut JSRuntime,
    normalize: Option<JSModuleNormalizeFunc>,
    loader: Option<JSModuleLoaderFunc>,
    opaque: *mut c_void,
) {
    let r = unsafe { rt(rt_ptr) };
    r.module_normalize = normalize.map(|f| (f, opaque));
    r.module_loader = loader.map(|f| (f, opaque));
}

/// # Safety
/// As [`JS_SetModuleLoaderFunc`].
#[no_mangle]
pub unsafe extern "C" fn JS_SetModuleLoaderFunc2(
    rt_ptr: *mut JSRuntime,
    normalize: Option<JSModuleNormalizeFunc>,
    loader: Option<JSModuleLoaderFunc>,
    _check: *mut c_void,
    opaque: *mut c_void,
) {
    unsafe { JS_SetModuleLoaderFunc(rt_ptr, normalize, loader, opaque) }
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetModuleNormalizeFunc2(
    rt_ptr: *mut JSRuntime,
    normalize: Option<JSModuleNormalizeFunc>,
    opaque: *mut c_void,
) {
    unsafe { rt(rt_ptr) }.module_normalize = normalize.map(|f| (f, opaque));
}

/// # Safety
/// `c` must be live and `name_str` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn JS_NewCModule(
    c: *mut JSContext,
    name_str: *const c_char,
    init: Option<JSModuleInitFunc>,
) -> *mut JSModuleDef {
    let state = unsafe { ctx(c) };
    let name = unsafe { cstr(name_str) };
    let module = Box::new(CModule {
        name,
        init,
        export_names: Vec::new(),
        exports: std::collections::HashMap::new(),
        private_value: Value::Undefined,
        namespace: None,
    });
    let p = Box::into_raw(module);
    // SAFETY: the box is put straight back under the context's ownership.
    state.c_modules.push(unsafe { Box::from_raw(p) });
    p as *mut JSModuleDef
}

/// # Safety
/// `m` must have come from `JS_NewCModule` on this context.
unsafe fn cmodule<'a>(m: *mut JSModuleDef) -> &'a mut CModule {
    unsafe { &mut *(m as *mut CModule) }
}

/// Whether a `JSModuleDef *` names a module a host built with `JS_NewCModule`.
///
/// The other kind is one the engine compiled, whose pointer is the module
/// object itself; the two are told apart by the context's own list.
fn is_c_module(c: *mut JSContext, m: *mut JSModuleDef) -> bool {
    // SAFETY: the caller passed a live context.
    let state = unsafe { ctx(c) };
    state
        .c_modules
        .iter()
        .any(|b| core::ptr::eq(&**b as *const CModule, m as *const CModule))
}

/// The engine module a `JSModuleDef *` stands for.
///
/// A module a host built from C has no compiled body, so it has none.
pub(crate) fn module_object(
    c: *mut JSContext,
    m: *mut JSModuleDef,
) -> Option<quickrs_core::gc::Gc<quickrs_core::object::JsObject>> {
    if m.is_null() {
        return None;
    }
    if is_c_module(c, m) {
        // SAFETY: the pointer was just recognised as one of ours.
        let module = unsafe { cmodule(m) };
        return match &module.namespace {
            Some(Value::Object(o)) => Some(o.clone()),
            _ => None,
        };
    }
    // SAFETY: anything else is a module object this library handed out, whose
    // reference the caller still holds.
    Some(unsafe {
        quickrs_core::gc::Gc::clone_from_raw(
            m as *const quickrs_core::gc::GcCell<quickrs_core::object::JsObject>,
        )
    })
}

/// The `JSModuleDef *` for a module object, which is its address.
pub fn module_handle(
    module: &quickrs_core::gc::Gc<quickrs_core::object::JsObject>,
) -> *mut JSModuleDef {
    module.as_raw() as *mut JSModuleDef
}

/// # Safety
/// `m` must be a C module and `name_str` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn JS_AddModuleExport(
    _ctx: *mut JSContext,
    m: *mut JSModuleDef,
    name_str: *const c_char,
) -> c_int {
    let module = unsafe { cmodule(m) };
    module.export_names.push(unsafe { cstr(name_str) });
    0
}

/// # Safety
/// `tab` must hold `len` entries.
#[no_mangle]
pub unsafe extern "C" fn JS_AddModuleExportList(
    ctx_ptr: *mut JSContext,
    m: *mut JSModuleDef,
    tab: *const JSCFunctionListEntry,
    len: c_int,
) -> c_int {
    for i in 0..len.max(0) as usize {
        let e = unsafe { &*tab.add(i) };
        unsafe { JS_AddModuleExport(ctx_ptr, m, e.name) };
    }
    0
}

/// # Safety
/// `m` must be a C module; `val` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_SetModuleExport(
    c: *mut JSContext,
    m: *mut JSModuleDef,
    export_name: *const c_char,
    val: JSValue,
) -> c_int {
    let module = unsafe { cmodule(m) };
    let name = unsafe { cstr(export_name) };
    let value = unsafe { from_js(val) };
    module.exports.insert(name, value);
    let _ = c;
    0
}

/// # Safety
/// `tab` must hold `len` entries.
#[no_mangle]
pub unsafe extern "C" fn JS_SetModuleExportList(
    c: *mut JSContext,
    m: *mut JSModuleDef,
    tab: *const JSCFunctionListEntry,
    len: c_int,
) -> c_int {
    // The entries are turned into values the same way a property list is, then
    // recorded as exports.
    let holder = unsafe { crate::api_obj::JS_NewObject(c) };
    unsafe { crate::api_obj::JS_SetPropertyFunctionList(c, holder, tab, len) };
    for i in 0..len.max(0) as usize {
        let e = unsafe { &*tab.add(i) };
        let atom = unsafe { crate::api_core::JS_NewAtom(c, e.name) };
        let v = unsafe { crate::api_obj::JS_GetProperty(c, holder, atom) };
        unsafe { crate::api_core::JS_FreeAtom(c, atom) };
        unsafe { JS_SetModuleExport(c, m, e.name, v) };
    }
    unsafe { free_js(holder) };
    0
}

/// Make the module visible to `import`, building its namespace from the
/// exports the host set.
///
/// # Safety
/// `m` must be a C module of this context.
#[no_mangle]
pub unsafe extern "C" fn JS_RegisterCModule(c: *mut JSContext, m: *mut JSModuleDef) -> c_int {
    let state = unsafe { ctx(c) };
    let module = unsafe { cmodule(m) };
    if let Some(init) = module.init {
        // SAFETY: the host supplied it alongside the module.
        unsafe { init(c, m) };
    }
    let ns = state.core.new_object();
    let module = unsafe { cmodule(m) };
    for (name, value) in module.exports.iter() {
        let key = PropKey::from_string(&state.core.intern(name));
        state.core.define_own(
            &ns,
            key,
            quickrs_core::object::Property::data(
                value.clone(),
                quickrs_core::object::PropFlags::C_W_E,
            ),
        );
    }
    let name = module.name.clone();
    module.namespace = Some(Value::Object(ns.clone()));
    state.core.register_native_module(&name, ns);
    0
}

/// # Safety
/// `m` must be a C module of this context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetModuleNamespace(c: *mut JSContext, m: *mut JSModuleDef) -> JSValue {
    let state = unsafe { ctx(c) };
    if is_c_module(c, m) {
        let module = unsafe { cmodule(m) };
        return match &module.namespace {
            Some(v) => to_js(v.clone()),
            None => JS_UNDEFINED,
        };
    }
    let Some(module) = module_object(c, m) else {
        return JS_UNDEFINED;
    };
    let r = state.core.module_namespace(&module).map(Value::Object);
    state.result(r)
}

/// # Safety
/// `m` must be a C module of this context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetModuleName(c: *mut JSContext, m: *mut JSModuleDef) -> JSAtom {
    let state = unsafe { ctx(c) };
    let name = if is_c_module(c, m) {
        unsafe { cmodule(m) }.name.clone()
    } else {
        match module_object(c, m).and_then(|o| module_specifier(&o)) {
            Some(n) => n,
            None => return JS_ATOM_NULL,
        }
    };
    unsafe { runtime_of(state) }.atom_for_text(&name)
}

/// The specifier a compiled module was registered under.
fn module_specifier(
    module: &quickrs_core::gc::Gc<quickrs_core::object::JsObject>,
) -> Option<String> {
    match &module.borrow().data {
        ObjectData::Module(d) => Some(d.specifier.to_string_lossy()),
        _ => None,
    }
}

/// # Safety
/// `m` must be a C module of this context.
#[no_mangle]
pub unsafe extern "C" fn JS_SetModulePrivateValue(
    c: *mut JSContext,
    m: *mut JSModuleDef,
    val: JSValue,
) -> c_int {
    let _ = unsafe { ctx(c) };
    unsafe { cmodule(m) }.private_value = unsafe { from_js(val) };
    0
}

/// # Safety
/// `m` must be a C module of this context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetModulePrivateValue(
    c: *mut JSContext,
    m: *mut JSModuleDef,
) -> JSValue {
    let _ = unsafe { ctx(c) };
    to_js(unsafe { cmodule(m) }.private_value.clone())
}

/// `import.meta` for a C module, which this engine does not furnish.
#[no_mangle]
pub extern "C" fn JS_GetImportMeta(_ctx: *mut JSContext, _m: *mut JSModuleDef) -> JSValue {
    JS_UNDEFINED
}

/// Modules are resolved and linked when they are evaluated, so there is
/// nothing left to do here.
#[no_mangle]
pub extern "C" fn JS_ResolveModule(_ctx: *mut JSContext, _obj: JSValue) -> c_int {
    0
}

/// # Safety
/// `c` must be live; both names NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn JS_LoadModule(
    c: *mut JSContext,
    basename: *const c_char,
    filename: *const c_char,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let base = unsafe { cstr(basename) };
    let name = unsafe { cstr(filename) };
    let specifier = if base.is_empty() {
        name.clone()
    } else {
        format!("{base}/{name}")
    };
    // Loading resolves through whatever module loader the host installed; a
    // context without one has nothing to resolve against and says so.
    let mut loader = crate::state::HostLoader { ctx: c };
    let r = state.core.eval_module(&specifier, &mut loader);
    state.result(r)
}

// ---------------------------------------------------------------------------
// Serialisation
// ---------------------------------------------------------------------------

/// Write a value out for `JS_ReadObject` to take back.
///
/// This engine's compiled form is a Rust value, not a packed byte stream, so
/// what travels for a module is its identity: the runtime keeps the compiled
/// module, and reading looks it up again. The bytes are therefore this port's
/// own and do not interchange with `qjsc` output, which is recorded as a
/// deliberate difference. Anything that is not a module is refused.
///
/// # Safety
/// `psize` must be writable or null.
#[no_mangle]
pub unsafe extern "C" fn JS_WriteObject(
    c: *mut JSContext,
    psize: *mut usize,
    obj: JSValue,
    _flags: c_int,
) -> *mut u8 {
    let state = unsafe { ctx(c) };
    if !psize.is_null() {
        unsafe { *psize = 0 };
    }
    let name = (obj.tag == JS_TAG_MODULE)
        .then(|| unsafe { from_js_borrowed(obj) })
        .and_then(|v| match v {
            Value::Object(o) => module_specifier(&o),
            _ => None,
        });
    let Some(name) = name else {
        let e = state.core.make_error(
            quickrs_core::context::ErrorKind::Internal,
            "JS_WriteObject supports a module only: this engine has no packed bytecode",
        );
        state.exception = Some(e);
        return core::ptr::null_mut();
    };
    let mut out = MODULE_MAGIC.to_vec();
    out.extend_from_slice(&(name.len() as u32).to_le_bytes());
    out.extend_from_slice(name.as_bytes());
    if !psize.is_null() {
        unsafe { *psize = out.len() };
    }
    // Allocated the way `js_free` releases it, which is what a caller does.
    let p = crate::api_core::js_malloc(c, out.len()) as *mut u8;
    if p.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `p` owns `out.len()` bytes.
    unsafe { core::ptr::copy_nonoverlapping(out.as_ptr(), p, out.len()) };
    p
}

/// Opens every record `JS_WriteObject` produces, so a buffer from elsewhere is
/// refused rather than misread.
const MODULE_MAGIC: [u8; 4] = *b"QJRM";

/// # Safety
/// As [`JS_WriteObject`].
#[no_mangle]
pub unsafe extern "C" fn JS_WriteObject2(
    c: *mut JSContext,
    psize: *mut usize,
    obj: JSValue,
    flags: c_int,
    _psab_tab: *mut *mut u8,
    _psab_tab_len: *mut usize,
) -> *mut u8 {
    unsafe { JS_WriteObject(c, psize, obj, flags) }
}

/// # Safety
/// `buf` must hold `buf_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn JS_ReadObject(
    c: *mut JSContext,
    buf: *const u8,
    buf_len: usize,
    _flags: c_int,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let bytes = if buf.is_null() || buf_len == 0 {
        &[][..]
    } else {
        unsafe { core::slice::from_raw_parts(buf, buf_len) }
    };
    const HEADER: usize = MODULE_MAGIC.len() + 4;
    let name = (bytes.len() >= HEADER && bytes[..MODULE_MAGIC.len()] == MODULE_MAGIC)
        .then(|| {
            let len = u32::from_le_bytes(
                bytes[MODULE_MAGIC.len()..HEADER]
                    .try_into()
                    .expect("four bytes"),
            ) as usize;
            (bytes.len() >= HEADER + len)
                .then(|| String::from_utf8_lossy(&bytes[HEADER..HEADER + len]).into_owned())
        })
        .flatten();
    let Some(name) = name else {
        let e = Err(state.core.syntax_error("unrecognised serialised object"));
        return state.result(e);
    };
    // The module is still in the runtime's registry, which is what the record
    // named; a specifier this runtime has never seen cannot be rebuilt.
    let Some(module) = state.core.lookup_module(&name) else {
        let text = alloc::format!("module '{name}' is not in this runtime");
        let e = state
            .core
            .make_error(quickrs_core::context::ErrorKind::Reference, &text);
        return state.throw(e);
    };
    JSValue::mkptr(JS_TAG_MODULE, module.into_raw() as *mut c_void)
}

/// # Safety
/// As [`JS_ReadObject`].
#[no_mangle]
pub unsafe extern "C" fn JS_ReadObject2(
    c: *mut JSContext,
    buf: *const u8,
    buf_len: usize,
    flags: c_int,
    _sab_tab: *mut *mut u8,
    _sab_tab_len: usize,
) -> JSValue {
    unsafe { JS_ReadObject(c, buf, buf_len, flags) }
}

/// A helper upstream exposes for its own tests.
///
/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn js_string_codePointRange(
    c: *mut JSContext,
    _this_val: JSValue,
    argc: c_int,
    argv: *mut JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let args = unsafe { borrow_args(argc, argv) };
    let start = args
        .first()
        .and_then(|v| state.core.to_int32(v).ok())
        .unwrap_or(0)
        .max(0) as u32;
    let end = args
        .get(1)
        .and_then(|v| state.core.to_int32(v).ok())
        .unwrap_or(0)
        .max(0) as u32;
    let mut out = quickrs_core::string::StringBuilder::new();
    for cp in start..end.min(start.saturating_add(1 << 20)) {
        out.push_code_point(cp);
    }
    to_js(Value::Str(out.finish()))
}

/// Upstream's private command channel for its shell; not part of the engine.
#[cfg(not(feature = "libc"))]
#[no_mangle]
pub extern "C" fn js_std_cmd() -> usize {
    0
}

/// Keeps the class-id type named in this file.
const _: Option<ClassId> = None;
