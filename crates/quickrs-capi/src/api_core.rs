//! Runtime and context lifecycle, atoms, values and conversions.

#![allow(non_snake_case)]

use crate::conv::*;
use crate::state::*;
use crate::types::*;
use core::ffi::{c_char, c_double, c_int, c_void};
use quickrs_core::context::Context;
use quickrs_core::value::{PropKey, Value};
use std::ffi::{CStr, CString};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Borrow a C string as `&str`, treating invalid UTF-8 as lossy.
///
/// # Safety
///
/// `p` must be null or a NUL-terminated string.
pub unsafe fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

thread_local! {
    /// Every string handed to C, with the size of its allocation.
    ///
    /// A JavaScript string may contain a NUL, so the length cannot be
    /// recovered with `strlen` at free time; it is recorded instead.
    static CSTRINGS: std::cell::RefCell<std::collections::HashMap<usize, usize>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Hand raw bytes to C with a NUL after them, for `JS_FreeCString` to release.
pub fn out_bytes(mut bytes: Vec<u8>) -> *const c_char {
    bytes.push(0);
    let len = bytes.len();
    let p = Box::into_raw(bytes.into_boxed_slice()) as *const c_char;
    CSTRINGS.with(|m| m.borrow_mut().insert(p as usize, len));
    p
}

/// Release a string handed out by [`out_bytes`].
///
/// # Safety
/// `p` must have come from [`out_bytes`] and not been freed.
unsafe fn free_out_bytes(p: *const c_char) {
    let Some(len) = CSTRINGS.with(|m| m.borrow_mut().remove(&(p as usize))) else {
        return;
    };
    let slice = core::ptr::slice_from_raw_parts_mut(p as *mut u8, len);
    drop(unsafe { Box::from_raw(slice) });
}

/// Hand a string to C, allocated so `JS_FreeCString` can release it.
pub fn out_cstring(s: &str) -> *const c_char {
    out_bytes(s.as_bytes().to_vec())
}

/// Borrow the argument array a C caller passed.
///
/// # Safety
///
/// `argv` must point to `argc` values, or be null when `argc` is zero.
pub unsafe fn borrow_args(argc: c_int, argv: *mut JSValue) -> Vec<Value> {
    if argv.is_null() || argc <= 0 {
        return Vec::new();
    }
    (0..argc as usize)
        .map(|i| unsafe { from_js_borrowed(*argv.add(i)) })
        .collect()
}

// ---------------------------------------------------------------------------
// Runtime
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn JS_NewRuntime() -> *mut JSRuntime {
    Box::into_raw(Runtime::new()) as *mut JSRuntime
}

/// Upstream lets a host supply its own allocator. This engine allocates
/// through Rust's global allocator, so the functions are accepted and the
/// opaque is kept, but allocation does not route through them.
#[no_mangle]
pub extern "C" fn JS_NewRuntime2(
    _mf: *const JSMallocFunctions,
    opaque: *mut c_void,
) -> *mut JSRuntime {
    let mut rt = Runtime::new();
    rt.opaque = opaque;
    Box::into_raw(rt) as *mut JSRuntime
}

/// # Safety
/// `rt` must be a runtime from `JS_NewRuntime` that is not yet freed.
#[no_mangle]
pub unsafe extern "C" fn JS_FreeRuntime(rt_ptr: *mut JSRuntime) {
    if rt_ptr.is_null() {
        return;
    }
    let r = unsafe { rt(rt_ptr) };
    // Contexts first: their heaps hold everything the finalizers will want to
    // have seen the last of.
    let contexts = core::mem::take(&mut r.contexts);
    for c in contexts {
        if !c.is_null() {
            drop(unsafe { Box::from_raw(c) });
        }
    }
    let finalizers = core::mem::take(&mut r.finalizers);
    for (f, opaque) in finalizers.into_iter().rev() {
        unsafe { f(rt_ptr, opaque) };
    }
    drop(unsafe { Box::from_raw(rt_ptr as *mut Runtime) });
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_GetRuntimeOpaque(rt_ptr: *mut JSRuntime) -> *mut c_void {
    unsafe { rt(rt_ptr) }.opaque
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetRuntimeOpaque(rt_ptr: *mut JSRuntime, opaque: *mut c_void) {
    unsafe { rt(rt_ptr) }.opaque = opaque;
}

/// # Safety
/// `rt` must be a live runtime and `info` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn JS_SetRuntimeInfo(rt_ptr: *mut JSRuntime, info: *const c_char) {
    let r = unsafe { rt(rt_ptr) };
    r.info = CString::new(unsafe { cstr(info) }).ok();
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetMemoryLimit(rt_ptr: *mut JSRuntime, limit: usize) {
    unsafe { rt(rt_ptr) }.memory_limit = limit;
    // The counter is process-wide, since that is the only scope a global
    // allocator has; a program with one runtime -- which is the usual shape --
    // sees exactly what it asked for.
    crate::alloc::set_limit(limit);
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetGCThreshold(rt_ptr: *mut JSRuntime, threshold: usize) {
    unsafe { rt(rt_ptr) }.gc_threshold = threshold;
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_GetGCThreshold(rt_ptr: *mut JSRuntime) -> usize {
    unsafe { rt(rt_ptr) }.gc_threshold
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetDumpFlags(rt_ptr: *mut JSRuntime, flags: u64) {
    unsafe { rt(rt_ptr) }.dump_flags = flags;
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_GetDumpFlags(rt_ptr: *mut JSRuntime) -> u64 {
    unsafe { rt(rt_ptr) }.dump_flags
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetMaxStackSize(rt_ptr: *mut JSRuntime, size: usize) {
    let r = unsafe { rt(rt_ptr) };
    r.max_stack_size = size;
    for c in &r.contexts {
        if !c.is_null() {
            unsafe { &mut **c }.core.set_stack_headroom(size);
        }
    }
}

/// Frames live on the heap here, so there is no host stack top to record.
#[no_mangle]
pub extern "C" fn JS_UpdateStackTop(_rt: *mut JSRuntime) {}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetCanBlock(rt_ptr: *mut JSRuntime, can_block: bool) {
    unsafe { rt(rt_ptr) }.can_block = can_block;
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_AddRuntimeFinalizer(
    rt_ptr: *mut JSRuntime,
    finalizer: unsafe extern "C" fn(*mut JSRuntime, *mut c_void),
    opaque: *mut c_void,
) -> c_int {
    unsafe { rt(rt_ptr) }.finalizers.push((finalizer, opaque));
    0
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_RunGC(rt_ptr: *mut JSRuntime) {
    let r = unsafe { rt(rt_ptr) };
    for c in &r.contexts {
        if !c.is_null() {
            unsafe { &mut **c }.core.heap.collect();
        }
    }
}

/// Every value this API hands out owns its reference, so anything a caller
/// still holds is live by construction.
#[no_mangle]
pub extern "C" fn JS_IsLiveObject(_rt: *mut JSRuntime, _obj: JSValue) -> bool {
    true
}

/// Marking is the cycle collector's business here, and it walks the heap
/// itself rather than asking a host to enumerate.
#[no_mangle]
pub extern "C" fn JS_MarkValue(_rt: *mut JSRuntime, _val: JSValue, _mark: JS_MarkFunc) {}

/// The host's interrupt callback, in the shape the engine consults.
struct CInterrupt {
    rt: *mut JSRuntime,
    func: JSInterruptHandler,
    opaque: *mut c_void,
}

impl quickrs_core::context::InterruptHandler for CInterrupt {
    fn should_interrupt(&mut self) -> bool {
        // SAFETY: the host registered this function for this runtime, which
        // outlives every context that consults it.
        unsafe { (self.func)(self.rt, self.opaque) != 0 }
    }
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetInterruptHandler(
    rt_ptr: *mut JSRuntime,
    cb: Option<JSInterruptHandler>,
    opaque: *mut c_void,
) {
    let r = unsafe { rt(rt_ptr) };
    r.interrupt = cb.map(|f| (f, opaque));
    for c in &r.contexts {
        if c.is_null() {
            continue;
        }
        let handler: Option<Box<dyn quickrs_core::context::InterruptHandler>> = cb.map(|f| {
            Box::new(CInterrupt {
                rt: rt_ptr,
                func: f,
                opaque,
            }) as Box<dyn quickrs_core::context::InterruptHandler>
        });
        unsafe { &mut **c }.core.set_interrupt_handler(handler);
    }
}

/// Shared memory is allocated by the engine, so the functions themselves are
/// not called. What installing them does say is that the host is prepared for
/// agents to share a region, which is what upstream requires before a
/// `SharedArrayBuffer` may reserve room to grow into.
///
/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_SetSharedArrayBufferFunctions(
    rt_ptr: *mut JSRuntime,
    sf: *const JSSharedArrayBufferFunctions,
) {
    let r = unsafe { rt(rt_ptr) };
    r.shared_allocator = !sf.is_null();
    for c in &r.contexts {
        if !c.is_null() {
            unsafe { &mut **c }
                .core
                .set_growable_shared_allowed(r.shared_allocator);
        }
    }
}

// ---------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_NewContext(rt_ptr: *mut JSRuntime) -> *mut JSContext {
    unsafe { new_context(rt_ptr, true) }
}

/// # Safety
/// `rt` must be a live runtime.
unsafe fn new_context(rt_ptr: *mut JSRuntime, full: bool) -> *mut JSContext {
    let r = unsafe { rt(rt_ptr) };
    let mut core = if full {
        Context::new()
    } else {
        Context::new_raw()
    };
    // A realm reached through this API follows upstream's rule: reserving room
    // for a shared buffer to grow into waits on the host's allocator.
    core.set_growable_shared_allowed(r.shared_allocator);
    core.set_stack_headroom(r.max_stack_size);
    let state = Box::new(ContextState {
        rt: rt_ptr as *mut Runtime,
        core,
        exception: None,
        uncatchable: false,
        opaque: core::ptr::null_mut(),
        refcount: 1,
        class_protos: std::collections::HashMap::new(),
        utf16_strings: std::collections::HashMap::new(),
        c_modules: Vec::new(),
    });
    let p = Box::into_raw(state);
    r.contexts.push(p);
    // Hooks installed before this context existed still apply to it.
    if let Some((f, opaque)) = r.rejection_tracker {
        crate::api_misc::install_rejection_tracker(p, Some(f), opaque);
    }
    if let Some((f, opaque)) = r.promise_hook {
        crate::api_misc::install_promise_hook(p, Some(f), opaque);
    }
    if let Some((f, opaque)) = r.interrupt {
        let handler = Box::new(CInterrupt {
            rt: rt_ptr,
            func: f,
            opaque,
        });
        unsafe { &mut *p }.core.set_interrupt_handler(Some(handler));
    }
    p as *mut JSContext
}

/// A realm with nothing on its global object.
///
/// The prototype roots are there, so objects can be made and errors thrown,
/// but a script sees no bindings -- not even `globalThis` -- until
/// `JS_AddIntrinsicBaseObjects` is called.
///
/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_NewContextRaw(rt_ptr: *mut JSRuntime) -> *mut JSContext {
    unsafe { new_context(rt_ptr, false) }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_FreeContext(c: *mut JSContext) {
    if c.is_null() {
        return;
    }
    let state = unsafe { ctx(c) };
    state.refcount -= 1;
    if state.refcount > 0 {
        return;
    }
    let r = unsafe { runtime_of(state) };
    r.contexts.retain(|p| *p != (c as *mut ContextState));
    drop(unsafe { Box::from_raw(c as *mut ContextState) });
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_DupContext(c: *mut JSContext) -> *mut JSContext {
    unsafe { ctx(c) }.refcount += 1;
    c
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetContextOpaque(c: *mut JSContext) -> *mut c_void {
    unsafe { ctx(c) }.opaque
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_SetContextOpaque(c: *mut JSContext, opaque: *mut c_void) {
    unsafe { ctx(c) }.opaque = opaque;
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetRuntime(c: *mut JSContext) -> *mut JSRuntime {
    unsafe { ctx(c) }.rt as *mut JSRuntime
}

/// Fill in the intrinsics of a realm made with `JS_NewContextRaw`.
///
/// This engine installs them as one set rather than piecemeal, so this adds
/// all of them and the narrower `JS_AddIntrinsic*` calls that follow find
/// their work already done.
///
/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_AddIntrinsicBaseObjects(c: *mut JSContext) -> c_int {
    unsafe { ctx(c) }.core.add_intrinsic_base_objects();
    0
}

/// Each of these names a group inside the set `JS_AddIntrinsicBaseObjects`
/// installs, so on its own it succeeds without doing anything. A realm that
/// wants only some of them is not something this engine can build.
macro_rules! intrinsic_noop {
    ($($name:ident),* $(,)?) => {
        $(
            #[no_mangle]
            pub extern "C" fn $name(_ctx: *mut JSContext) -> c_int { 0 }
        )*
    };
}

intrinsic_noop!(
    JS_AddIntrinsicDate,
    JS_AddIntrinsicEval,
    JS_AddIntrinsicRegExp,
    JS_AddIntrinsicJSON,
    JS_AddIntrinsicProxy,
    JS_AddIntrinsicMapSet,
    JS_AddIntrinsicTypedArrays,
    JS_AddIntrinsicPromise,
    JS_AddIntrinsicBigInt,
    JS_AddIntrinsicWeakRef,
    JS_AddPerformance,
    JS_AddIntrinsicDOMException,
    JS_AddIntrinsicAToB,
);

#[no_mangle]
pub extern "C" fn JS_AddIntrinsicRegExpCompiler(_ctx: *mut JSContext) {}

#[no_mangle]
pub extern "C" fn JS_GetVersion() -> *const c_char {
    // A NUL-terminated literal, so the pointer stays valid for ever.
    c"0.16.2".as_ptr()
}

// ---------------------------------------------------------------------------
// Memory reporting
// ---------------------------------------------------------------------------

/// # Safety
/// `s` must point to a writable `JSMemoryUsage`.
#[no_mangle]
pub unsafe extern "C" fn JS_ComputeMemoryUsage(rt_ptr: *mut JSRuntime, s: *mut JSMemoryUsage) {
    if s.is_null() {
        return;
    }
    let mut usage = JSMemoryUsage {
        // `malloc_size` is what the process is holding. `memory_used_size` is
        // upstream's tally of engine objects, which this engine does not keep,
        // so it stays zero rather than being the same number under another
        // name -- a caller comparing two samples of it would otherwise see
        // noise.
        malloc_size: crate::alloc::allocated() as i64,
        ..JSMemoryUsage::default()
    };
    if !rt_ptr.is_null() {
        let r = unsafe { rt(rt_ptr) };
        usage.malloc_limit = r.memory_limit as i64;
        usage.atom_count = r.atoms.iter().filter(|a| a.is_some()).count() as i64;
        for c in &r.contexts {
            if !c.is_null() {
                usage.obj_count += unsafe { &**c }.core.heap.live_count() as i64;
            }
        }
    }
    unsafe { *s = usage };
}

/// # Safety
/// `fp` must be a `FILE *` or null; the report is written to stderr either way,
/// since this crate does not link the C standard library.
#[no_mangle]
pub unsafe extern "C" fn JS_DumpMemoryUsage(
    _fp: *mut c_void,
    s: *const JSMemoryUsage,
    _rt: *mut JSRuntime,
) {
    if s.is_null() {
        return;
    }
    let s = unsafe { &*s };
    eprintln!(
        "objects: {}, atoms: {}, malloc limit: {}",
        s.obj_count, s.atom_count, s.malloc_limit
    );
}

// ---------------------------------------------------------------------------
// Allocation
// ---------------------------------------------------------------------------
//
// A host may allocate through these and hand the result back, so they have to
// be a matched pair with `js_free`. They use Rust's allocator with a header
// recording the size, which `js_realloc` and `js_malloc_usable_size` need.

const ALLOC_HEADER: usize = 16;

fn raw_alloc(size: usize, zeroed: bool) -> *mut c_void {
    if size == 0 {
        return core::ptr::null_mut();
    }
    let Some(total) = size.checked_add(ALLOC_HEADER) else {
        return core::ptr::null_mut();
    };
    let Ok(layout) = std::alloc::Layout::from_size_align(total, ALLOC_HEADER) else {
        return core::ptr::null_mut();
    };
    // SAFETY: the layout is non-zero and correctly aligned.
    let p = unsafe {
        if zeroed {
            std::alloc::alloc_zeroed(layout)
        } else {
            std::alloc::alloc(layout)
        }
    };
    if p.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `p` owns at least `ALLOC_HEADER` bytes.
    unsafe { (p as *mut usize).write(size) };
    unsafe { p.add(ALLOC_HEADER) as *mut c_void }
}

/// # Safety
/// `p` must have come from [`raw_alloc`].
unsafe fn raw_size(p: *mut c_void) -> usize {
    unsafe { ((p as *mut u8).sub(ALLOC_HEADER) as *mut usize).read() }
}

/// # Safety
/// `p` must have come from [`raw_alloc`] and not been freed.
unsafe fn raw_free(p: *mut c_void) {
    if p.is_null() {
        return;
    }
    let size = unsafe { raw_size(p) };
    let base = unsafe { (p as *mut u8).sub(ALLOC_HEADER) };
    let layout = std::alloc::Layout::from_size_align(size + ALLOC_HEADER, ALLOC_HEADER)
        .expect("the layout was valid when it was allocated");
    unsafe { std::alloc::dealloc(base, layout) };
}

#[no_mangle]
pub extern "C" fn js_malloc_rt(_rt: *mut JSRuntime, size: usize) -> *mut c_void {
    raw_alloc(size, false)
}

#[no_mangle]
pub extern "C" fn js_mallocz_rt(_rt: *mut JSRuntime, size: usize) -> *mut c_void {
    raw_alloc(size, true)
}

#[no_mangle]
pub extern "C" fn js_calloc_rt(_rt: *mut JSRuntime, count: usize, size: usize) -> *mut c_void {
    match count.checked_mul(size) {
        Some(n) => raw_alloc(n, true),
        None => core::ptr::null_mut(),
    }
}

/// # Safety
/// `p` must be null or have come from one of the allocators here.
#[no_mangle]
pub unsafe extern "C" fn js_free_rt(_rt: *mut JSRuntime, p: *mut c_void) {
    unsafe { raw_free(p) }
}

/// # Safety
/// `p` must be null or have come from one of the allocators here.
#[no_mangle]
pub unsafe extern "C" fn js_realloc_rt(
    _rt: *mut JSRuntime,
    p: *mut c_void,
    size: usize,
) -> *mut c_void {
    if p.is_null() {
        return raw_alloc(size, false);
    }
    if size == 0 {
        unsafe { raw_free(p) };
        return core::ptr::null_mut();
    }
    let old = unsafe { raw_size(p) };
    let fresh = raw_alloc(size, false);
    if fresh.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: both blocks are at least `min(old, size)` bytes and do not overlap.
    unsafe { core::ptr::copy_nonoverlapping(p as *const u8, fresh as *mut u8, old.min(size)) };
    unsafe { raw_free(p) };
    fresh
}

/// # Safety
/// `p` must be null or have come from one of the allocators here.
#[no_mangle]
pub unsafe extern "C" fn js_malloc_usable_size_rt(_rt: *mut JSRuntime, p: *const c_void) -> usize {
    if p.is_null() {
        0
    } else {
        unsafe { raw_size(p as *mut c_void) }
    }
}

#[no_mangle]
pub extern "C" fn js_malloc(_ctx: *mut JSContext, size: usize) -> *mut c_void {
    raw_alloc(size, false)
}

#[no_mangle]
pub extern "C" fn js_mallocz(_ctx: *mut JSContext, size: usize) -> *mut c_void {
    raw_alloc(size, true)
}

#[no_mangle]
pub extern "C" fn js_calloc(_ctx: *mut JSContext, count: usize, size: usize) -> *mut c_void {
    js_calloc_rt(core::ptr::null_mut(), count, size)
}

/// # Safety
/// `p` must be null or have come from one of the allocators here.
#[no_mangle]
pub unsafe extern "C" fn js_free(_ctx: *mut JSContext, p: *mut c_void) {
    unsafe { raw_free(p) }
}

/// # Safety
/// `p` must be null or have come from one of the allocators here.
#[no_mangle]
pub unsafe extern "C" fn js_realloc(
    _ctx: *mut JSContext,
    p: *mut c_void,
    size: usize,
) -> *mut c_void {
    unsafe { js_realloc_rt(core::ptr::null_mut(), p, size) }
}

/// # Safety
/// `p` must be null or have come from one of the allocators here.
#[no_mangle]
pub unsafe extern "C" fn js_malloc_usable_size(_ctx: *mut JSContext, p: *const c_void) -> usize {
    unsafe { js_malloc_usable_size_rt(core::ptr::null_mut(), p) }
}

/// # Safety
/// `s` must be a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn js_strdup(_ctx: *mut JSContext, s: *const c_char) -> *mut c_char {
    let text = unsafe { cstr(s) };
    let bytes = text.as_bytes();
    let p = raw_alloc(bytes.len() + 1, false) as *mut u8;
    if p.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: `p` owns `bytes.len() + 1` bytes.
    unsafe {
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        p.add(bytes.len()).write(0);
    }
    p as *mut c_char
}

/// # Safety
/// `s` must point to at least `n` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn js_strndup(
    _ctx: *mut JSContext,
    s: *const c_char,
    n: usize,
) -> *mut c_char {
    let p = raw_alloc(n + 1, false) as *mut u8;
    if p.is_null() {
        return core::ptr::null_mut();
    }
    // SAFETY: the caller promised `n` readable bytes and `p` owns `n + 1`.
    unsafe {
        core::ptr::copy_nonoverlapping(s as *const u8, p, n);
        p.add(n).write(0);
    }
    p as *mut c_char
}

// ---------------------------------------------------------------------------
// Atoms
// ---------------------------------------------------------------------------

/// # Safety
/// `c` must be a live context and `str` point to `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn JS_NewAtomLen(c: *mut JSContext, s: *const c_char, len: usize) -> JSAtom {
    let bytes = if s.is_null() || len == 0 {
        &[][..]
    } else {
        unsafe { core::slice::from_raw_parts(s as *const u8, len) }
    };
    let text = String::from_utf8_lossy(bytes).into_owned();
    let state = unsafe { ctx(c) };
    unsafe { runtime_of(state) }.atom_for_text(&text)
}

/// # Safety
/// `c` must be a live context and `s` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn JS_NewAtom(c: *mut JSContext, s: *const c_char) -> JSAtom {
    let text = unsafe { cstr(s) };
    let state = unsafe { ctx(c) };
    unsafe { runtime_of(state) }.atom_for_text(&text)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewAtomUInt32(c: *mut JSContext, n: u32) -> JSAtom {
    let state = unsafe { ctx(c) };
    unsafe { runtime_of(state) }.atom_for_text(&n.to_string())
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_DupAtom(c: *mut JSContext, atom: JSAtom) -> JSAtom {
    let state = unsafe { ctx(c) };
    unsafe { runtime_of(state) }.atom_dup(atom)
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_DupAtomRT(rt_ptr: *mut JSRuntime, atom: JSAtom) -> JSAtom {
    unsafe { rt(rt_ptr) }.atom_dup(atom)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_FreeAtom(c: *mut JSContext, atom: JSAtom) {
    let state = unsafe { ctx(c) };
    unsafe { runtime_of(state) }.atom_free(atom);
}

/// # Safety
/// `rt` must be a live runtime.
#[no_mangle]
pub unsafe extern "C" fn JS_FreeAtomRT(rt_ptr: *mut JSRuntime, atom: JSAtom) {
    unsafe { rt(rt_ptr) }.atom_free(atom);
}

/// The property key an atom names, in this context's interner.
///
/// # Safety
/// `c` must be a live context.
pub unsafe fn atom_key(c: *mut JSContext, atom: JSAtom) -> PropKey {
    let state = unsafe { ctx(c) };
    let r = unsafe { runtime_of(state) };
    match r.atom_kind(atom) {
        Some(AtomKind::Text(t)) => {
            let s = state.core.intern(t);
            PropKey::from_string(&s)
        }
        Some(AtomKind::Symbol(s)) => PropKey::Sym(s.clone()),
        None => PropKey::from_string(&state.core.intern("")),
    }
}

/// The value an atom names: a string, or the symbol itself.
///
/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_AtomToValue(c: *mut JSContext, atom: JSAtom) -> JSValue {
    let state = unsafe { ctx(c) };
    let r = unsafe { runtime_of(state) };
    match r.atom_kind(atom) {
        Some(AtomKind::Text(t)) => {
            let s = state.core.intern(t);
            to_js(Value::Str(s))
        }
        Some(AtomKind::Symbol(s)) => to_js(Value::Sym(s.clone())),
        None => JS_UNDEFINED,
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_AtomToString(c: *mut JSContext, atom: JSAtom) -> JSValue {
    let state = unsafe { ctx(c) };
    let r = unsafe { runtime_of(state) };
    let text = match r.atom_kind(atom) {
        Some(AtomKind::Text(t)) => t.clone(),
        Some(AtomKind::Symbol(s)) => s
            .description
            .as_ref()
            .map(|d| d.to_string_lossy())
            .unwrap_or_default(),
        None => String::new(),
    };
    let s = state.core.intern(&text);
    to_js(Value::Str(s))
}

/// # Safety
/// `c` must be a live context; `plen` may be null.
#[no_mangle]
pub unsafe extern "C" fn JS_AtomToCStringLen(
    c: *mut JSContext,
    plen: *mut usize,
    atom: JSAtom,
) -> *const c_char {
    let state = unsafe { ctx(c) };
    let r = unsafe { runtime_of(state) };
    let text = match r.atom_kind(atom) {
        Some(AtomKind::Text(t)) => t.clone(),
        Some(AtomKind::Symbol(s)) => s
            .description
            .as_ref()
            .map(|d| d.to_string_lossy())
            .unwrap_or_default(),
        None => String::new(),
    };
    if !plen.is_null() {
        unsafe { *plen = text.len() };
    }
    out_cstring(&text)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ValueToAtom(c: *mut JSContext, v: JSValue) -> JSAtom {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    if let Value::Sym(s) = &value {
        return unsafe { runtime_of(state) }.atom_for_symbol(s);
    }
    let text = match state.core.to_rust_string(&value) {
        Ok(t) => t,
        Err(e) => {
            state.exception = Some(e);
            return JS_ATOM_NULL;
        }
    };
    unsafe { runtime_of(state) }.atom_for_text(&text)
}

// ---------------------------------------------------------------------------
// Value lifetime
// ---------------------------------------------------------------------------

/// # Safety
/// `v` must own the reference it gives up.
#[no_mangle]
pub unsafe extern "C" fn JS_FreeValue(_ctx: *mut JSContext, v: JSValue) {
    unsafe { free_js(v) }
}

/// # Safety
/// `v` must own the reference it gives up.
#[no_mangle]
pub unsafe extern "C" fn JS_FreeValueRT(_rt: *mut JSRuntime, v: JSValue) {
    unsafe { free_js(v) }
}

/// # Safety
/// `v` must currently own at least one reference.
#[no_mangle]
pub unsafe extern "C" fn JS_DupValue(_ctx: *mut JSContext, v: JSValue) -> JSValue {
    unsafe { dup_js(v) }
}

/// # Safety
/// `v` must currently own at least one reference.
#[no_mangle]
pub unsafe extern "C" fn JS_DupValueRT(_rt: *mut JSRuntime, v: JSValue) -> JSValue {
    unsafe { dup_js(v) }
}

// ---------------------------------------------------------------------------
// Value construction and conversion
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn JS_NewNumber(_ctx: *mut JSContext, d: c_double) -> JSValue {
    to_js(Value::number(d))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewBigInt64(c: *mut JSContext, v: i64) -> JSValue {
    let _ = unsafe { ctx(c) };
    to_js(Value::BigInt(quickrs_core::sys::Ptr::new(
        quickrs_core::num::bigint::BigInt::from_i64(v),
    )))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewBigUint64(c: *mut JSContext, v: u64) -> JSValue {
    let _ = unsafe { ctx(c) };
    to_js(Value::BigInt(quickrs_core::sys::Ptr::new(
        quickrs_core::num::bigint::BigInt::from_u64(v),
    )))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ToBool(c: *mut JSContext, v: JSValue) -> c_int {
    let _ = unsafe { ctx(c) };
    c_int::from(unsafe { from_js_borrowed(v) }.to_boolean())
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ToNumber(c: *mut JSContext, v: JSValue) -> JSValue {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    let r = state.core.to_number(&value).map(Value::number);
    state.result(r)
}

macro_rules! to_integer {
    ($name:ident, $ty:ty, $method:ident) => {
        /// # Safety
        /// `c` must be a live context and `pres` writable.
        #[no_mangle]
        pub unsafe extern "C" fn $name(c: *mut JSContext, pres: *mut $ty, v: JSValue) -> c_int {
            let state = unsafe { ctx(c) };
            let value = unsafe { from_js_borrowed(v) };
            match state.core.$method(&value) {
                Ok(n) => {
                    if !pres.is_null() {
                        unsafe { *pres = n as $ty };
                    }
                    0
                }
                Err(e) => {
                    state.exception = Some(e);
                    -1
                }
            }
        }
    };
}

to_integer!(JS_ToInt32, i32, to_int32);
// `JS_ToUint32` is a `static inline` in the header that forwards to
// `JS_ToInt32`, so it needs no symbol of its own.
to_integer!(JS_ToFloat64, f64, to_number);

/// # Safety
/// `c` must be a live context and `pres` writable.
#[no_mangle]
pub unsafe extern "C" fn JS_ToInt64(c: *mut JSContext, pres: *mut i64, v: JSValue) -> c_int {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    match state.core.to_number(&value) {
        Ok(n) => {
            if !pres.is_null() {
                // `ToInteger` then truncate, which is what upstream does.
                let n = if n.is_finite() { n.trunc() } else { 0.0 };
                unsafe { *pres = n as i64 };
            }
            0
        }
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// Like `JS_ToInt64` but accepting a BigInt as well.
///
/// # Safety
/// `c` must be a live context and `pres` writable.
#[no_mangle]
pub unsafe extern "C" fn JS_ToInt64Ext(c: *mut JSContext, pres: *mut i64, v: JSValue) -> c_int {
    let _state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    if let Value::BigInt(b) = &value {
        if !pres.is_null() {
            unsafe { *pres = bigint_as_i64(b) };
        }
        return 0;
    }
    unsafe { JS_ToInt64(c, pres, v) }
}

/// # Safety
/// `c` must be a live context and `plen` writable.
#[no_mangle]
pub unsafe extern "C" fn JS_ToIndex(c: *mut JSContext, plen: *mut u64, v: JSValue) -> c_int {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    match state.core.to_index(&value) {
        Ok(n) => {
            if !plen.is_null() {
                unsafe { *plen = n as u64 };
            }
            0
        }
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// A BigInt truncated to 64 bits, which is what the two conversions below
/// report: `BigInt.asIntN(64, v)` is exactly the wrapping the API wants.
pub fn bigint_as_i64(b: &quickrs_core::num::bigint::BigInt) -> i64 {
    b.as_int_n(64).to_i64().unwrap_or(0)
}

/// # Safety
/// `c` must be a live context and `pres` writable.
#[no_mangle]
pub unsafe extern "C" fn JS_ToBigInt64(c: *mut JSContext, pres: *mut i64, v: JSValue) -> c_int {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    match state.core.to_bigint(&value) {
        Ok(b) => {
            if !pres.is_null() {
                unsafe { *pres = bigint_as_i64(&b) };
            }
            0
        }
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context and `pres` writable.
#[no_mangle]
pub unsafe extern "C" fn JS_ToBigUint64(c: *mut JSContext, pres: *mut u64, v: JSValue) -> c_int {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    match state.core.to_bigint(&value) {
        Ok(b) => {
            if !pres.is_null() {
                unsafe { *pres = bigint_as_i64(&b) as u64 };
            }
            0
        }
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context and `str1` point to `len1` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn JS_NewStringLen(
    c: *mut JSContext,
    str1: *const c_char,
    len1: usize,
) -> JSValue {
    let state = unsafe { ctx(c) };
    if len1 > quickrs_core::string::MAX_LENGTH {
        let e = state.core.make_error(
            quickrs_core::context::ErrorKind::Range,
            "invalid string length",
        );
        return state.throw(e);
    }
    let bytes = if str1.is_null() || len1 == 0 {
        &[][..]
    } else {
        unsafe { core::slice::from_raw_parts(str1 as *const u8, len1) }
    };
    let text = String::from_utf8_lossy(bytes);
    to_js(Value::Str(state.core.intern(&text)))
}

/// # Safety
/// `c` must be a live context and `buf` point to `len` readable code units.
#[no_mangle]
pub unsafe extern "C" fn JS_NewStringUTF16(
    c: *mut JSContext,
    buf: *const u16,
    len: usize,
) -> JSValue {
    let state = unsafe { ctx(c) };
    // Checked before the slice is even formed: a length past what a string can
    // hold is a `RangeError`, not an allocation attempt.
    if len > quickrs_core::string::MAX_LENGTH {
        let e = state.core.make_error(
            quickrs_core::context::ErrorKind::Range,
            "invalid string length",
        );
        return state.throw(e);
    }
    let units = if buf.is_null() || len == 0 {
        &[][..]
    } else {
        unsafe { core::slice::from_raw_parts(buf, len) }
    };
    to_js(Value::Str(quickrs_core::string::JsString::from_utf16(
        units.to_vec(),
    )))
}

/// # Safety
/// `c` must be a live context and `s` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn JS_NewAtomString(c: *mut JSContext, s: *const c_char) -> JSValue {
    let state = unsafe { ctx(c) };
    let text = unsafe { cstr(s) };
    to_js(Value::Str(state.core.intern(&text)))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ToString(c: *mut JSContext, v: JSValue) -> JSValue {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    let r = state.core.to_js_string(&value).map(Value::Str);
    state.result(r)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ToPropertyKey(c: *mut JSContext, v: JSValue) -> JSValue {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    let r = state.core.to_property_key(&value).map(|k| k.to_value());
    state.result(r)
}

/// # Safety
/// `c` must be a live context; `plen` may be null.
#[no_mangle]
pub unsafe extern "C" fn JS_ToCStringLen2(
    c: *mut JSContext,
    plen: *mut usize,
    v: JSValue,
    _cesu8: bool,
) -> *const c_char {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    let s = match state.core.to_js_string(&value) {
        Ok(s) => s,
        Err(e) => {
            state.exception = Some(e);
            return core::ptr::null();
        }
    };
    let bytes = encode_cesu8(&s);
    if !plen.is_null() {
        unsafe { *plen = bytes.len() };
    }
    out_bytes(bytes)
}

/// Encode a JavaScript string as UTF-8, spelling a lone surrogate out as the
/// three bytes its code point would take.
///
/// A surrogate has no UTF-8 encoding, so upstream writes the CESU-8 form
/// rather than losing it to a replacement character; a caller that round-trips
/// the text gets back what it put in.
fn encode_cesu8(s: &quickrs_core::string::JsStr) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let c = s.unit(i) as u32;
        if (0xD800..0xDC00).contains(&c) && i + 1 < s.len() {
            let low = s.unit(i + 1) as u32;
            if (0xDC00..0xE000).contains(&low) {
                let cp = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
                push_utf8(&mut out, cp);
                i += 2;
                continue;
            }
        }
        push_utf8(&mut out, c);
        i += 1;
    }
    out
}

/// Write one code point, surrogates included, in the UTF-8 pattern.
fn push_utf8(out: &mut Vec<u8>, cp: u32) {
    match cp {
        0..=0x7F => out.push(cp as u8),
        0x80..=0x7FF => {
            out.push(0xC0 | (cp >> 6) as u8);
            out.push(0x80 | (cp & 0x3F) as u8);
        }
        0x800..=0xFFFF => {
            out.push(0xE0 | (cp >> 12) as u8);
            out.push(0x80 | ((cp >> 6) & 0x3F) as u8);
            out.push(0x80 | (cp & 0x3F) as u8);
        }
        _ => {
            out.push(0xF0 | (cp >> 18) as u8);
            out.push(0x80 | ((cp >> 12) & 0x3F) as u8);
            out.push(0x80 | ((cp >> 6) & 0x3F) as u8);
            out.push(0x80 | (cp & 0x3F) as u8);
        }
    }
}

/// # Safety
/// `c` must be a live context; `plen` may be null.
#[no_mangle]
pub unsafe extern "C" fn JS_ToCStringLenUTF16(
    c: *mut JSContext,
    plen: *mut usize,
    v: JSValue,
) -> *const u16 {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    let s = match state.core.to_js_string(&value) {
        Ok(s) => s,
        Err(e) => {
            state.exception = Some(e);
            return core::ptr::null();
        }
    };
    let mut units: Vec<u16> = (0..s.len()).map(|i| s.unit(i)).collect();
    units.push(0);
    let len = units.len() - 1;
    let boxed = units.into_boxed_slice();
    let p = Box::into_raw(boxed) as *mut u16;
    // The length has to be remembered: rebuilding the box to free it needs it.
    state.utf16_strings.insert(p as usize, len + 1);
    if !plen.is_null() {
        unsafe { *plen = len };
    }
    p
}

/// # Safety
/// `ptr` must have come from `JS_ToCStringLen2` and not been freed.
#[no_mangle]
pub unsafe extern "C" fn JS_FreeCString(_ctx: *mut JSContext, ptr: *const c_char) {
    unsafe { free_out_bytes(ptr) }
}

/// # Safety
/// As [`JS_FreeCString`].
#[no_mangle]
pub unsafe extern "C" fn JS_FreeCStringRT(_rt: *mut JSRuntime, ptr: *const c_char) {
    unsafe { free_out_bytes(ptr) }
}

/// # Safety
/// `ptr` must have come from `JS_ToCStringLenUTF16` on this context.
#[no_mangle]
pub unsafe extern "C" fn JS_FreeCStringUTF16(c: *mut JSContext, ptr: *const u16) {
    if ptr.is_null() || c.is_null() {
        return;
    }
    let state = unsafe { ctx(c) };
    if let Some(len) = state.utf16_strings.remove(&(ptr as usize)) {
        let slice = core::ptr::slice_from_raw_parts_mut(ptr as *mut u16, len);
        drop(unsafe { Box::from_raw(slice) });
    }
}

/// Without a context the length is unknown, so the allocation is left alone
/// rather than freed at a guessed size.
#[no_mangle]
pub extern "C" fn JS_FreeCStringRT_UTF16(_rt: *mut JSRuntime, _ptr: *const u16) {}
