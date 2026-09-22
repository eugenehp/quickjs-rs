//! The `quickjs-libc.h` entry points, on top of `quickrs-libc`.
//!
//! Only what an embedder actually reaches for is here: registering the `std`
//! and `os` modules, the helper globals, and the two loops that drain the job
//! queue. Everything else in upstream's header belongs to its shell rather
//! than to the library.

#![allow(non_snake_case)]

use crate::api_core::cstr;
use crate::conv::*;
use crate::state::*;
use crate::types::*;
use core::ffi::{c_char, c_int, c_void};
use quickrs_core::object::PropFlags;
use quickrs_core::value::Value;

/// Register the `std` module under `name`, so a script can import it.
///
/// # Safety
/// `c` must be a live context and `name` a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn js_init_module_std(
    c: *mut JSContext,
    name: *const c_char,
) -> *mut JSModuleDef {
    let state = unsafe { ctx(c) };
    let name = unsafe { cstr(name) };
    let m = quickrs_libc::std_module::build(&mut state.core);
    state.core.register_native_module(&name, m.clone());
    crate::api_misc::module_handle(&m)
}

/// Register the `os` module under `name`.
///
/// # Safety
/// As [`js_init_module_std`].
#[no_mangle]
pub unsafe extern "C" fn js_init_module_os(
    c: *mut JSContext,
    name: *const c_char,
) -> *mut JSModuleDef {
    let state = unsafe { ctx(c) };
    let name = unsafe { cstr(name) };
    let m = quickrs_libc::os::build(&mut state.core);
    state.core.register_native_module(&name, m.clone());
    crate::api_misc::module_handle(&m)
}

/// Upstream keeps its timers and signal handlers on the runtime; here they
/// live with the context that made them, so there is nothing to set up.
#[no_mangle]
pub extern "C" fn js_std_init_handlers(_rt: *mut JSRuntime) {}

#[no_mangle]
pub extern "C" fn js_std_free_handlers(_rt: *mut JSRuntime) {}

/// Add `print`, `console`, `scriptArgs` and the `std`/`os` globals.
///
/// # Safety
/// `c` must be live; `argv` must hold `argc` NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn js_std_add_helpers(
    c: *mut JSContext,
    argc: c_int,
    argv: *mut *mut c_char,
) {
    let state = unsafe { ctx(c) };
    quickrs_libc::install(&mut state.core);
    if argv.is_null() || argc < 0 {
        return;
    }
    let args: Vec<String> = (0..argc as usize)
        .map(|i| unsafe { cstr(*argv.add(i)) })
        .collect();
    quickrs_libc::set_script_args(&mut state.core, &args);
}

/// Run until nothing is left: the microtask queue, then the timers.
///
/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn js_std_loop(c: *mut JSContext) {
    let state = unsafe { ctx(c) };
    if let Err(e) = state.core.run_jobs() {
        state.exception = Some(e);
        return;
    }
    if let Err(e) = quickrs_libc::os::run_timers(&mut state.core) {
        state.exception = Some(e);
    }
}

/// Drain the job queue until `obj` settles, answering with its value.
///
/// A rejection is rethrown, which is how a caller written against upstream
/// tells the two apart.
///
/// # Safety
/// `c` must be live; `obj` is consumed.
#[no_mangle]
pub unsafe extern "C" fn js_std_await(c: *mut JSContext, obj: JSValue) -> JSValue {
    let value = unsafe { from_js(obj) };
    let Value::Object(promise) = value.clone() else {
        return to_js(value);
    };
    loop {
        let state = unsafe { ctx(c) };
        let settled = {
            let b = promise.borrow();
            match &b.data {
                quickrs_core::object::ObjectData::Promise(p) => match &p.state {
                    quickrs_core::builtins::promise::PromiseState::Pending => None,
                    quickrs_core::builtins::promise::PromiseState::Fulfilled(v) => {
                        Some((v.clone(), false))
                    }
                    quickrs_core::builtins::promise::PromiseState::Rejected(v) => {
                        Some((v.clone(), true))
                    }
                },
                // Not a promise at all: hand it straight back.
                _ => return to_js(value.clone()),
            }
        };
        match settled {
            Some((v, true)) => return state.throw(v),
            Some((v, false)) => return to_js(v),
            None => {
                // Nothing left to run and still pending: waiting longer would
                // not help.
                let mut which = core::ptr::null_mut();
                if unsafe {
                    crate::api_misc::JS_ExecutePendingJob(state.rt as *mut JSRuntime, &mut which)
                } <= 0
                {
                    return JS_UNDEFINED;
                }
            }
        }
    }
}

/// Upstream's private command channel, behind whatever variadic trampoline
/// the platform needs. See [`crate::varargs`].
///
/// # Safety
/// `arg` must be what the command expects -- a `JSRuntime *` for those below.
pub unsafe fn std_cmd(cmd: c_int, arg: *mut c_void) -> usize {
    const GET_INTERRUPT_HANDLER: c_int = 5;
    const GET_INTERRUPT_OPAQUE: c_int = 6;
    match cmd {
        GET_INTERRUPT_HANDLER | GET_INTERRUPT_OPAQUE if !arg.is_null() => {
            let r = unsafe { rt(arg as *mut JSRuntime) };
            match r.interrupt {
                Some((f, opaque)) => {
                    if cmd == GET_INTERRUPT_HANDLER {
                        f as usize
                    } else {
                        opaque as usize
                    }
                }
                None => 0,
            }
        }
        _ => 0,
    }
}

/// Keeps the flag type named here too.
const _: Option<PropFlags> = None;
