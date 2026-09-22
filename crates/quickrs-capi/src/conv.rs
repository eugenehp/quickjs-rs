//! Moving values across the boundary.
//!
//! A `JSValue` carrying a heap value holds a raw pointer that *is* a reference
//! count: `JS_DupValue` takes another and `JS_FreeValue` gives one back, which
//! is exactly what upstream does. The same object always yields the same
//! pointer, so a caller comparing `JS_VALUE_GET_PTR` still gets identity.

use crate::types::*;
use core::ffi::c_void;
use quickrs_core::gc::{Gc, GcCell};
use quickrs_core::num::bigint::BigInt;
use quickrs_core::object::JsObject;
use quickrs_core::string::JsString;
use quickrs_core::symbol::SymbolData;
use quickrs_core::sys::Ptr;
use quickrs_core::value::Value;

/// Hand a value to C, transferring one reference with it.
pub fn to_js(v: Value) -> JSValue {
    match v {
        Value::Undefined => JS_UNDEFINED,
        Value::Uninitialized => JS_UNINITIALIZED,
        Value::Null => JS_NULL,
        Value::Bool(b) => JSValue::mkval(JS_TAG_BOOL, b as i32),
        Value::Int(i) => JSValue::mkval(JS_TAG_INT, i),
        Value::Float(f) => JSValue::float64(f),
        Value::Str(s) => JSValue::mkptr(JS_TAG_STRING, Ptr::into_raw(s) as *mut c_void),
        Value::Sym(s) => JSValue::mkptr(JS_TAG_SYMBOL, Ptr::into_raw(s) as *mut c_void),
        Value::BigInt(b) => JSValue::mkptr(JS_TAG_BIG_INT, Ptr::into_raw(b) as *mut c_void),
        Value::Object(o) => JSValue::mkptr(JS_TAG_OBJECT, o.into_raw() as *mut c_void),
    }
}

/// Show a value to C without transferring anything.
///
/// This is what upstream calls a `JSValueConst`: the callee must not free it,
/// and must `JS_DupValue` if it wants to keep it.
pub fn to_js_borrowed(v: &Value) -> JSValue {
    match v {
        Value::Undefined => JS_UNDEFINED,
        Value::Uninitialized => JS_UNINITIALIZED,
        Value::Null => JS_NULL,
        Value::Bool(b) => JSValue::mkval(JS_TAG_BOOL, *b as i32),
        Value::Int(i) => JSValue::mkval(JS_TAG_INT, *i),
        Value::Float(f) => JSValue::float64(*f),
        Value::Str(s) => JSValue::mkptr(JS_TAG_STRING, Ptr::as_ptr(s) as *mut c_void),
        Value::Sym(s) => JSValue::mkptr(JS_TAG_SYMBOL, Ptr::as_ptr(s) as *mut c_void),
        Value::BigInt(b) => JSValue::mkptr(JS_TAG_BIG_INT, Ptr::as_ptr(b) as *mut c_void),
        Value::Object(o) => JSValue::mkptr(JS_TAG_OBJECT, o.as_raw() as *mut c_void),
    }
}

/// Take a value from C, consuming the reference it carries.
///
/// # Safety
///
/// `v` must be a value this library produced and must not be used again.
pub unsafe fn from_js(v: JSValue) -> Value {
    match v.tag {
        JS_TAG_NULL => Value::Null,
        JS_TAG_BOOL => Value::Bool(v.int32() != 0),
        JS_TAG_INT => Value::Int(v.int32()),
        JS_TAG_FLOAT64 => Value::Float(v.f64()),
        JS_TAG_UNINITIALIZED => Value::Uninitialized,
        JS_TAG_STRING => Value::Str(unsafe { Ptr::from_raw(v.ptr() as *const JsString) }),
        JS_TAG_SYMBOL => Value::Sym(unsafe { Ptr::from_raw(v.ptr() as *const SymbolData) }),
        JS_TAG_BIG_INT => Value::BigInt(unsafe { Ptr::from_raw(v.ptr() as *const BigInt) }),
        // A module is an object too; the separate tag is what lets a caller
        // tell one apart and read a `JSModuleDef *` out of it.
        JS_TAG_OBJECT | JS_TAG_MODULE => {
            Value::Object(unsafe { Gc::from_raw(v.ptr() as *const GcCell<JsObject>) })
        }
        // An exception marker carries no value of its own; the thrown value is
        // held on the context until `JS_GetException` asks for it.
        _ => Value::Undefined,
    }
}

/// Look at a value from C without consuming its reference.
///
/// # Safety
///
/// As [`from_js`], except the caller keeps its reference.
pub unsafe fn from_js_borrowed(v: JSValue) -> Value {
    match v.tag {
        JS_TAG_NULL => Value::Null,
        JS_TAG_BOOL => Value::Bool(v.int32() != 0),
        JS_TAG_INT => Value::Int(v.int32()),
        JS_TAG_FLOAT64 => Value::Float(v.f64()),
        JS_TAG_UNINITIALIZED => Value::Uninitialized,
        JS_TAG_STRING => Value::Str(unsafe { clone_ptr(v.ptr() as *const JsString) }),
        JS_TAG_SYMBOL => Value::Sym(unsafe { clone_ptr(v.ptr() as *const SymbolData) }),
        JS_TAG_BIG_INT => Value::BigInt(unsafe { clone_ptr(v.ptr() as *const BigInt) }),
        JS_TAG_OBJECT | JS_TAG_MODULE => {
            Value::Object(unsafe { Gc::clone_from_raw(v.ptr() as *const GcCell<JsObject>) })
        }
        _ => Value::Undefined,
    }
}

/// Take another reference to a raw pointer without consuming the one there.
///
/// # Safety
///
/// `raw` must currently own at least one reference.
unsafe fn clone_ptr<T>(raw: *const T) -> Ptr<T> {
    let borrowed = core::mem::ManuallyDrop::new(unsafe { Ptr::from_raw(raw) });
    Ptr::clone(&borrowed)
}

/// Drop one reference a `JSValue` holds.
///
/// # Safety
///
/// `v` must own the reference it is about to give up.
pub unsafe fn free_js(v: JSValue) {
    if v.has_ref_count() {
        drop(unsafe { from_js(v) });
    }
}

/// Take another reference, for `JS_DupValue`.
///
/// # Safety
///
/// `v` must currently own at least one reference.
pub unsafe fn dup_js(v: JSValue) -> JSValue {
    if v.has_ref_count() {
        core::mem::forget(unsafe { from_js_borrowed(v) });
    }
    v
}
