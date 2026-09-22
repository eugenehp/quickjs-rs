//! Objects, properties, calls, errors and evaluation.

#![allow(non_snake_case)]

use crate::api_core::{atom_key, borrow_args, cstr, out_cstring};
use crate::conv::*;
use crate::state::*;
use crate::types::*;
use core::ffi::{c_char, c_int, c_void};
use quickrs_core::host::HostCallable;
use quickrs_core::object::{ClassId, ObjectData, PropFlags, Property, PropertyDescriptor};
use quickrs_core::sys::Ptr;
use quickrs_core::value::{JsResult, PropKey, Value};

// ---------------------------------------------------------------------------
// Errors and exceptions
// ---------------------------------------------------------------------------

/// # Safety
/// `c` must be a live context; `obj` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_Throw(c: *mut JSContext, obj: JSValue) -> JSValue {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js(obj) };
    state.throw(value)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetException(c: *mut JSContext) -> JSValue {
    let state = unsafe { ctx(c) };
    state.uncatchable = false;
    match state.exception.take() {
        Some(v) => to_js(v),
        None => JS_UNDEFINED,
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_HasException(c: *mut JSContext) -> bool {
    unsafe { ctx(c) }.exception.is_some()
}

#[no_mangle]
pub extern "C" fn JS_IsError(v: JSValue) -> bool {
    if v.tag != JS_TAG_OBJECT {
        return false;
    }
    let value = unsafe { from_js_borrowed(v) };
    matches!(&value, Value::Object(o) if o.borrow().class == ClassId::Error)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_SetUncatchableError(c: *mut JSContext, v: JSValue) {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    state.core.set_uncatchable(&value, true);
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ClearUncatchableError(c: *mut JSContext, v: JSValue) {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    state.core.set_uncatchable(&value, false);
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ResetUncatchableError(c: *mut JSContext) {
    let state = unsafe { ctx(c) };
    let pending = state.exception.clone();
    if let Some(v) = pending {
        state.core.set_uncatchable(&v, false);
    }
}

#[no_mangle]
pub extern "C" fn JS_IsUncatchableError(v: JSValue) -> bool {
    if v.tag != JS_TAG_OBJECT {
        return false;
    }
    let value = unsafe { from_js_borrowed(v) };
    matches!(&value, Value::Object(o) if o.borrow().uncatchable)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewError(c: *mut JSContext) -> JSValue {
    let state = unsafe { ctx(c) };
    to_js(state.core.make_plain_error(""))
}

/// # Safety
/// `c` must be a live context; `name` and `fmt` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn JS_ThrowDOMException(
    c: *mut JSContext,
    name: *const c_char,
    fmt: *const c_char,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let name = unsafe { cstr(name) };
    let message = unsafe { cstr(fmt) };
    let text = format!("{name}: {message}");
    let e = state.core.make_plain_error(&text);
    state.throw(e)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ThrowOutOfMemory(c: *mut JSContext) -> JSValue {
    let state = unsafe { ctx(c) };
    let e = state
        .core
        .make_error(quickrs_core::context::ErrorKind::Internal, "out of memory");
    state.throw(e)
}

// ---------------------------------------------------------------------------
// Equality
// ---------------------------------------------------------------------------

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_IsEqual(c: *mut JSContext, a: JSValue, b: JSValue) -> c_int {
    let state = unsafe { ctx(c) };
    let (x, y) = unsafe { (from_js_borrowed(a), from_js_borrowed(b)) };
    match state.core.loose_equals(&x, &y) {
        Ok(v) => c_int::from(v),
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn JS_IsStrictEqual(_ctx: *mut JSContext, a: JSValue, b: JSValue) -> bool {
    let (x, y) = unsafe { (from_js_borrowed(a), from_js_borrowed(b)) };
    Value::strict_equals(&x, &y)
}

#[no_mangle]
pub extern "C" fn JS_IsSameValue(_ctx: *mut JSContext, a: JSValue, b: JSValue) -> bool {
    let (x, y) = unsafe { (from_js_borrowed(a), from_js_borrowed(b)) };
    Value::same_value(&x, &y)
}

#[no_mangle]
pub extern "C" fn JS_IsSameValueZero(_ctx: *mut JSContext, a: JSValue, b: JSValue) -> bool {
    let (x, y) = unsafe { (from_js_borrowed(a), from_js_borrowed(b)) };
    Value::same_value_zero(&x, &y)
}

// ---------------------------------------------------------------------------
// Object creation
// ---------------------------------------------------------------------------

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewObject(c: *mut JSContext) -> JSValue {
    let state = unsafe { ctx(c) };
    to_js(Value::Object(state.core.new_object()))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewObjectProto(c: *mut JSContext, proto: JSValue) -> JSValue {
    let state = unsafe { ctx(c) };
    let proto = match unsafe { from_js_borrowed(proto) } {
        Value::Object(o) => Some(o),
        _ => None,
    };
    let obj = state
        .core
        .alloc_object(quickrs_core::object::JsObject::new(ClassId::Object, proto));
    to_js(Value::Object(obj))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewObjectProtoClass(
    c: *mut JSContext,
    proto: JSValue,
    class_id: JSClassID,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let proto = match unsafe { from_js_borrowed(proto) } {
        Value::Object(o) => Some(o),
        _ => None,
    };
    let host = quickrs_core::host::HostObject {
        class_id,
        opaque: 0,
        finalizer: crate::classes::finalizer_for(state, class_id),
        exotic: crate::classes::exotic_for(state, class_id),
        data: Vec::new(),
    };
    to_js(Value::Object(state.core.new_host_object(proto, host)))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewObjectClass(c: *mut JSContext, class_id: JSClassID) -> JSValue {
    let state = unsafe { ctx(c) };
    let proto = match state.class_protos.get(&class_id) {
        Some(Value::Object(o)) => Some(o.clone()),
        _ => state.core.intrinsics.object_prototype.clone(),
    };
    let host = quickrs_core::host::HostObject {
        class_id,
        opaque: 0,
        finalizer: crate::classes::finalizer_for(state, class_id),
        exotic: crate::classes::exotic_for(state, class_id),
        data: Vec::new(),
    };
    to_js(Value::Object(state.core.new_host_object(proto, host)))
}

/// # Safety
/// `c` must be live; `props` and `values` must each hold `count` entries.
#[no_mangle]
pub unsafe extern "C" fn JS_NewObjectFrom(
    c: *mut JSContext,
    count: c_int,
    props: *const JSAtom,
    values: *mut JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let obj = state.core.new_object();
    for i in 0..count.max(0) as usize {
        let atom = unsafe { *props.add(i) };
        let key = unsafe { atom_key(c, atom) };
        let v = unsafe { from_js(*values.add(i)) };
        state
            .core
            .define_own(&obj, key, Property::data(v, PropFlags::C_W_E));
    }
    to_js(Value::Object(obj))
}

/// # Safety
/// As [`JS_NewObjectFrom`], with names as C strings.
#[no_mangle]
pub unsafe extern "C" fn JS_NewObjectFromStr(
    c: *mut JSContext,
    count: c_int,
    props: *const *const c_char,
    values: *mut JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let obj = state.core.new_object();
    for i in 0..count.max(0) as usize {
        let name = unsafe { cstr(*props.add(i)) };
        let key = PropKey::from_string(&state.core.intern(&name));
        let v = unsafe { from_js(*values.add(i)) };
        state
            .core
            .define_own(&obj, key, Property::data(v, PropFlags::C_W_E));
    }
    to_js(Value::Object(obj))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewArray(c: *mut JSContext) -> JSValue {
    let state = unsafe { ctx(c) };
    to_js(Value::Object(state.core.new_array()))
}

/// # Safety
/// `c` must be live and `values` hold `count` entries, each consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_NewArrayFrom(
    c: *mut JSContext,
    count: c_int,
    values: *mut JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let items: Vec<Value> = (0..count.max(0) as usize)
        .map(|i| unsafe { from_js(*values.add(i)) })
        .collect();
    to_js(Value::Object(state.core.new_array_from(items)))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ToObject(c: *mut JSContext, v: JSValue) -> JSValue {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    let r = state.core.to_object(&value).map(Value::Object);
    state.result(r)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ToObjectString(c: *mut JSContext, v: JSValue) -> JSValue {
    unsafe { crate::api_core::JS_ToString(c, v) }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetGlobalObject(c: *mut JSContext) -> JSValue {
    let state = unsafe { ctx(c) };
    to_js(Value::Object(state.core.global()))
}

// ---------------------------------------------------------------------------
// Predicates
// ---------------------------------------------------------------------------

fn class_of(v: JSValue) -> Option<ClassId> {
    if v.tag != JS_TAG_OBJECT {
        return None;
    }
    let value = unsafe { from_js_borrowed(v) };
    match value {
        Value::Object(o) => {
            let class = o.borrow().class;
            Some(class)
        }
        _ => None,
    }
}

macro_rules! is_class {
    ($name:ident, $class:ident) => {
        #[no_mangle]
        pub extern "C" fn $name(v: JSValue) -> bool {
            class_of(v) == Some(ClassId::$class)
        }
    };
}

is_class!(JS_IsRegExp, RegExp);
is_class!(JS_IsMap, Map);
is_class!(JS_IsSet, Set);
is_class!(JS_IsWeakRef, WeakRef);
is_class!(JS_IsWeakSet, WeakSet);
is_class!(JS_IsWeakMap, WeakMap);
is_class!(JS_IsDataView, DataView);
is_class!(JS_IsDate, Date);
is_class!(JS_IsPromise, Promise);
is_class!(JS_IsProxy, Proxy);

#[no_mangle]
pub extern "C" fn JS_IsArray(v: JSValue) -> bool {
    class_of(v) == Some(ClassId::Array)
}

#[no_mangle]
pub extern "C" fn JS_IsArrayBuffer(v: JSValue) -> bool {
    matches!(
        class_of(v),
        Some(ClassId::ArrayBuffer) | Some(ClassId::SharedArrayBuffer)
    )
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_IsFunction(c: *mut JSContext, v: JSValue) -> bool {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    state.core.is_callable(&value)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_IsConstructor(c: *mut JSContext, v: JSValue) -> bool {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    state.core.is_constructor(&value)
}

#[no_mangle]
pub extern "C" fn JS_IsAsyncFunction(v: JSValue) -> bool {
    let Some(Value::Object(o)) = (v.tag == JS_TAG_OBJECT).then(|| unsafe { from_js_borrowed(v) })
    else {
        return false;
    };
    let b = o.borrow();
    match &b.data {
        ObjectData::Function(quickrs_core::object::FunctionData::Script { closure, .. }) => {
            matches!(
                closure.func.kind,
                quickrs_core::ast::FunctionKind::Async
                    | quickrs_core::ast::FunctionKind::AsyncGenerator
            )
        }
        _ => false,
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_SetConstructorBit(
    c: *mut JSContext,
    func_obj: JSValue,
    val: bool,
) -> bool {
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(func_obj) }) else {
        return false;
    };
    let kind = if val {
        quickrs_core::object::CtorKind::Constructor
    } else {
        quickrs_core::object::CtorKind::None
    };
    state.core.set_ctor_kind(&o, kind);
    true
}

#[no_mangle]
pub extern "C" fn JS_GetClassID(v: JSValue) -> JSClassID {
    let Some(Value::Object(o)) = (v.tag == JS_TAG_OBJECT).then(|| unsafe { from_js_borrowed(v) })
    else {
        return 0;
    };
    let b = o.borrow();
    match &b.data {
        ObjectData::Host(h) => h.class_id,
        // An object of the engine's own making reports the reserved id for
        // its class, which `JS_GetClassName` can name.
        _ => b.class as u16 as JSClassID,
    }
}

// ---------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetProperty(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: JSAtom,
) -> JSValue {
    let key = unsafe { atom_key(c, prop) };
    let state = unsafe { ctx(c) };
    let target = unsafe { from_js_borrowed(this_obj) };
    let r = state.core.get_property(&target, &key);
    state.result(r)
}

/// # Safety
/// `c` must be a live context and `prop` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn JS_GetPropertyStr(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: *const c_char,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let name = unsafe { cstr(prop) };
    let key = PropKey::from_string(&state.core.intern(&name));
    let target = unsafe { from_js_borrowed(this_obj) };
    let r = state.core.get_property(&target, &key);
    state.result(r)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetPropertyUint32(
    c: *mut JSContext,
    this_obj: JSValue,
    idx: u32,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let target = unsafe { from_js_borrowed(this_obj) };
    let r = state.core.get_property(&target, &PropKey::Index(idx));
    state.result(r)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetPropertyInt64(
    c: *mut JSContext,
    this_obj: JSValue,
    idx: i64,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let target = unsafe { from_js_borrowed(this_obj) };
    let key = index_key(state, idx);
    let r = state.core.get_property(&target, &key);
    state.result(r)
}

/// An index that may not fit the fast array form becomes a string key.
fn index_key(state: &mut ContextState, idx: i64) -> PropKey {
    match u32::try_from(idx) {
        Ok(i) if i < u32::MAX => PropKey::Index(i),
        _ => PropKey::from_string(&state.core.intern(&idx.to_string())),
    }
}

/// # Safety
/// `c` must be a live context; `prop_value` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_GetPropertyValue(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let key_value = unsafe { from_js(prop) };
    let target = unsafe { from_js_borrowed(this_obj) };
    let r = state
        .core
        .to_property_key(&key_value)
        .and_then(|k| state.core.get_property(&target, &k));
    state.result(r)
}

/// # Safety
/// `c` must be a live context; `val` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_SetProperty(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: JSAtom,
    val: JSValue,
) -> c_int {
    let key = unsafe { atom_key(c, prop) };
    let state = unsafe { ctx(c) };
    let target = unsafe { from_js_borrowed(this_obj) };
    let value = unsafe { from_js(val) };
    match state.core.set_property(&target, &key, value, true) {
        Ok(()) => 1,
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context; `val` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_SetPropertyStr(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: *const c_char,
    val: JSValue,
) -> c_int {
    let state = unsafe { ctx(c) };
    let name = unsafe { cstr(prop) };
    let key = PropKey::from_string(&state.core.intern(&name));
    let target = unsafe { from_js_borrowed(this_obj) };
    let value = unsafe { from_js(val) };
    match state.core.set_property(&target, &key, value, true) {
        Ok(()) => 1,
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context; `val` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_SetPropertyUint32(
    c: *mut JSContext,
    this_obj: JSValue,
    idx: u32,
    val: JSValue,
) -> c_int {
    let state = unsafe { ctx(c) };
    let target = unsafe { from_js_borrowed(this_obj) };
    let value = unsafe { from_js(val) };
    match state
        .core
        .set_property(&target, &PropKey::Index(idx), value, true)
    {
        Ok(()) => 1,
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context; `val` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_SetPropertyInt64(
    c: *mut JSContext,
    this_obj: JSValue,
    idx: i64,
    val: JSValue,
) -> c_int {
    let state = unsafe { ctx(c) };
    let key = index_key(state, idx);
    let target = unsafe { from_js_borrowed(this_obj) };
    let value = unsafe { from_js(val) };
    match state.core.set_property(&target, &key, value, true) {
        Ok(()) => 1,
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context; both `prop` and `val` are consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_SetPropertyValue(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: JSValue,
    val: JSValue,
) -> c_int {
    let state = unsafe { ctx(c) };
    let key_value = unsafe { from_js(prop) };
    let target = unsafe { from_js_borrowed(this_obj) };
    let value = unsafe { from_js(val) };
    let r = state
        .core
        .to_property_key(&key_value)
        .and_then(|k| state.core.set_property(&target, &k, value, true));
    match r {
        Ok(()) => 1,
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_HasProperty(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: JSAtom,
) -> c_int {
    let key = unsafe { atom_key(c, prop) };
    let state = unsafe { ctx(c) };
    let target = unsafe { from_js_borrowed(this_obj) };
    let Value::Object(o) = target else {
        return 0;
    };
    match state.core.has_property(&o, &key) {
        Ok(v) => c_int::from(v),
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_DeleteProperty(
    c: *mut JSContext,
    obj: JSValue,
    prop: JSAtom,
    flags: c_int,
) -> c_int {
    let key = unsafe { atom_key(c, prop) };
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return 0;
    };
    let throw = flags & JS_PROP_THROW != 0;
    match state.core.delete_property(&o, &key, throw) {
        Ok(v) => c_int::from(v),
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_IsExtensible(c: *mut JSContext, obj: JSValue) -> c_int {
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return 0;
    };
    match state.core.is_extensible(&o) {
        Ok(v) => c_int::from(v),
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_PreventExtensions(c: *mut JSContext, obj: JSValue) -> c_int {
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return 0;
    };
    match state.core.prevent_extensions(&o) {
        Ok(v) => c_int::from(v),
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetPrototype(c: *mut JSContext, v: JSValue) -> JSValue {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    let Value::Object(o) = value else {
        return JS_NULL;
    };
    let r = state.core.get_prototype_of(&o).map(|p| match p {
        Some(proto) => Value::Object(proto),
        None => Value::Null,
    });
    state.result(r)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_SetPrototype(
    c: *mut JSContext,
    obj: JSValue,
    proto_val: JSValue,
) -> c_int {
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return -1;
    };
    let proto = match unsafe { from_js_borrowed(proto_val) } {
        Value::Object(p) => Some(p),
        _ => None,
    };
    match state.core.set_prototype_of(&o, proto) {
        Ok(v) => c_int::from(v),
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context and `pres` writable.
#[no_mangle]
pub unsafe extern "C" fn JS_GetLength(c: *mut JSContext, obj: JSValue, pres: *mut i64) -> c_int {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(obj) };
    match state.core.length_of(&value) {
        Ok(n) => {
            if !pres.is_null() {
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

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_SetLength(c: *mut JSContext, obj: JSValue, len: i64) -> c_int {
    let state = unsafe { ctx(c) };
    let target = unsafe { from_js_borrowed(obj) };
    let key = PropKey::from_string(&state.core.intern("length"));
    let r = state
        .core
        .set_property(&target, &key, Value::number(len as f64), true);
    match r {
        Ok(_) => 0,
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// Apply `Object.seal` or `Object.freeze` by hand: make every own property
/// non-configurable, and for freezing non-writable too, then stop extensions.
unsafe fn lock_object(c: *mut JSContext, obj: JSValue, freeze: bool) -> c_int {
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return -1;
    };
    let keys = match state.core.own_property_keys(&o) {
        Ok(k) => k,
        Err(e) => {
            state.exception = Some(e);
            return -1;
        }
    };
    for key in keys {
        let current = match state.core.get_own_property(&o, &key) {
            Ok(Some(p)) => p,
            Ok(None) => continue,
            Err(e) => {
                state.exception = Some(e);
                return -1;
            }
        };
        let is_data = current.as_data().is_some();
        let desc = PropertyDescriptor {
            value: None,
            get: None,
            set: None,
            writable: (freeze && is_data).then_some(false),
            enumerable: None,
            configurable: Some(false),
        };
        if let Err(e) = state.core.define_property(&o, &key, desc, true) {
            state.exception = Some(e);
            return -1;
        }
    }
    match state.core.prevent_extensions(&o) {
        Ok(_) => 0,
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_SealObject(c: *mut JSContext, obj: JSValue) -> c_int {
    unsafe { lock_object(c, obj, false) }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_FreezeObject(c: *mut JSContext, obj: JSValue) -> c_int {
    unsafe { lock_object(c, obj, true) }
}

/// # Safety
/// `c` must be live; `ptab` and `plen` writable.
#[no_mangle]
pub unsafe extern "C" fn JS_GetOwnPropertyNames(
    c: *mut JSContext,
    ptab: *mut *mut JSPropertyEnum,
    plen: *mut u32,
    obj: JSValue,
    flags: c_int,
) -> c_int {
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return -1;
    };
    let keys = match state.core.own_property_keys(&o) {
        Ok(k) => k,
        Err(e) => {
            state.exception = Some(e);
            return -1;
        }
    };
    let want_strings = flags & JS_GPN_STRING_MASK != 0;
    let want_symbols = flags & JS_GPN_SYMBOL_MASK != 0;
    let enum_only = flags & JS_GPN_ENUM_ONLY != 0;

    let mut out: Vec<JSPropertyEnum> = Vec::new();
    for key in keys {
        let is_symbol = key.is_symbol();
        if (is_symbol && !want_symbols) || (!is_symbol && !want_strings) {
            continue;
        }
        let enumerable = match state.core.get_own_property(&o, &key) {
            Ok(Some(p)) => p.flags.enumerable(),
            _ => false,
        };
        if enum_only && !enumerable {
            continue;
        }
        let r = unsafe { runtime_of(state) };
        let atom = match &key {
            PropKey::Sym(s) => r.atom_for_symbol(s),
            other => {
                let text = state.core.key_text(other);
                unsafe { runtime_of(state) }.atom_for_text(&text)
            }
        };
        out.push(JSPropertyEnum {
            is_enumerable: enumerable,
            atom,
        });
    }
    if !plen.is_null() {
        unsafe { *plen = out.len() as u32 };
    }
    if !ptab.is_null() {
        let boxed = out.into_boxed_slice();
        unsafe { *ptab = Box::into_raw(boxed) as *mut JSPropertyEnum };
    }
    0
}

/// # Safety
/// `tab` must have come from `JS_GetOwnPropertyNames` with the same `len`.
#[no_mangle]
pub unsafe extern "C" fn JS_FreePropertyEnum(
    c: *mut JSContext,
    tab: *mut JSPropertyEnum,
    len: u32,
) {
    if tab.is_null() {
        return;
    }
    let state = unsafe { ctx(c) };
    let r = unsafe { runtime_of(state) };
    let slice = core::ptr::slice_from_raw_parts_mut(tab, len as usize);
    // SAFETY: the allocation came from a `Box<[JSPropertyEnum]>` of this length.
    let boxed = unsafe { Box::from_raw(slice) };
    for entry in boxed.iter() {
        r.atom_free(entry.atom);
    }
    drop(boxed);
}

/// # Safety
/// `c` must be live; `desc` writable or null.
#[no_mangle]
pub unsafe extern "C" fn JS_GetOwnProperty(
    c: *mut JSContext,
    desc: *mut JSPropertyDescriptor,
    obj: JSValue,
    prop: JSAtom,
) -> c_int {
    let key = unsafe { atom_key(c, prop) };
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return -1;
    };
    let found = match state.core.get_own_property(&o, &key) {
        Ok(p) => p,
        Err(e) => {
            state.exception = Some(e);
            return -1;
        }
    };
    let Some(p) = found else { return 0 };
    if !desc.is_null() {
        let mut flags = 0;
        if p.flags.configurable() {
            flags |= JS_PROP_CONFIGURABLE;
        }
        if p.flags.enumerable() {
            flags |= JS_PROP_ENUMERABLE;
        }
        let (value, getter, setter) = match &p.value {
            quickrs_core::object::PropValue::Value(v) => {
                if p.flags.writable() {
                    flags |= JS_PROP_WRITABLE;
                }
                (to_js(v.clone()), JS_UNDEFINED, JS_UNDEFINED)
            }
            quickrs_core::object::PropValue::Accessor(a) => {
                flags |= JS_PROP_GETSET;
                (
                    JS_UNDEFINED,
                    to_js(a.get.clone().unwrap_or(Value::Undefined)),
                    to_js(a.set.clone().unwrap_or(Value::Undefined)),
                )
            }
        };
        unsafe {
            *desc = JSPropertyDescriptor {
                flags,
                value,
                getter,
                setter,
            }
        };
    }
    1
}

/// Turn a descriptor a host filled in into a property.
pub fn property_from_descriptor(desc: &JSPropertyDescriptor) -> Property {
    let flags = prop_flags(desc.flags);
    if desc.flags & JS_PROP_GETSET != 0 || desc.flags & (JS_PROP_HAS_GET | JS_PROP_HAS_SET) != 0 {
        let get = unsafe { from_js_borrowed(desc.getter) };
        let set = unsafe { from_js_borrowed(desc.setter) };
        return Property::accessor(
            (!get.is_undefined()).then_some(get),
            (!set.is_undefined()).then_some(set),
            flags,
        );
    }
    Property::data(unsafe { from_js_borrowed(desc.value) }, flags)
}

/// Build a descriptor from the `JS_PROP_HAS_*` flags upstream uses.
fn descriptor_from_flags(
    flags: c_int,
    value: Option<Value>,
    get: Option<Value>,
    set: Option<Value>,
) -> PropertyDescriptor {
    PropertyDescriptor {
        value: (flags & JS_PROP_HAS_VALUE != 0).then_some(value).flatten(),
        get: (flags & JS_PROP_HAS_GET != 0).then_some(get).flatten(),
        set: (flags & JS_PROP_HAS_SET != 0).then_some(set).flatten(),
        writable: (flags & JS_PROP_HAS_WRITABLE != 0).then_some(flags & JS_PROP_WRITABLE != 0),
        enumerable: (flags & JS_PROP_HAS_ENUMERABLE != 0)
            .then_some(flags & JS_PROP_ENUMERABLE != 0),
        configurable: (flags & JS_PROP_HAS_CONFIGURABLE != 0)
            .then_some(flags & JS_PROP_CONFIGURABLE != 0),
    }
}

/// # Safety
/// `c` must be live; `val`, `getter` and `setter` are borrowed.
#[no_mangle]
pub unsafe extern "C" fn JS_DefineProperty(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: JSAtom,
    val: JSValue,
    getter: JSValue,
    setter: JSValue,
    flags: c_int,
) -> c_int {
    let key = unsafe { atom_key(c, prop) };
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(this_obj) }) else {
        return -1;
    };
    let desc = unsafe {
        descriptor_from_flags(
            flags,
            Some(from_js_borrowed(val)),
            Some(from_js_borrowed(getter)),
            Some(from_js_borrowed(setter)),
        )
    };
    let throw = flags & JS_PROP_THROW != 0;
    match state.core.define_property(&o, &key, desc, throw) {
        Ok(v) => c_int::from(v),
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

/// Translate the plain `JS_PROP_*` attribute bits into engine flags.
fn prop_flags(flags: c_int) -> PropFlags {
    let mut out = PropFlags::NONE;
    if flags & JS_PROP_CONFIGURABLE != 0 {
        out = out.union(PropFlags::CONFIGURABLE);
    }
    if flags & JS_PROP_WRITABLE != 0 {
        out = out.union(PropFlags::WRITABLE);
    }
    if flags & JS_PROP_ENUMERABLE != 0 {
        out = out.union(PropFlags::ENUMERABLE);
    }
    out
}

/// # Safety
/// `c` must be live; `val` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_DefinePropertyValue(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: JSAtom,
    val: JSValue,
    flags: c_int,
) -> c_int {
    let key = unsafe { atom_key(c, prop) };
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(this_obj) }) else {
        unsafe { free_js(val) };
        return -1;
    };
    let value = unsafe { from_js(val) };
    state
        .core
        .define_own(&o, key, Property::data(value, prop_flags(flags)));
    1
}

/// # Safety
/// `c` must be live; `val` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_DefinePropertyValueUint32(
    c: *mut JSContext,
    this_obj: JSValue,
    idx: u32,
    val: JSValue,
    flags: c_int,
) -> c_int {
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(this_obj) }) else {
        unsafe { free_js(val) };
        return -1;
    };
    let value = unsafe { from_js(val) };
    state.core.define_own(
        &o,
        PropKey::Index(idx),
        Property::data(value, prop_flags(flags)),
    );
    1
}

/// # Safety
/// `c` must be live; `val` is consumed and `prop` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn JS_DefinePropertyValueStr(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: *const c_char,
    val: JSValue,
    flags: c_int,
) -> c_int {
    let state = unsafe { ctx(c) };
    let name = unsafe { cstr(prop) };
    let key = PropKey::from_string(&state.core.intern(&name));
    let Value::Object(o) = (unsafe { from_js_borrowed(this_obj) }) else {
        unsafe { free_js(val) };
        return -1;
    };
    let value = unsafe { from_js(val) };
    state
        .core
        .define_own(&o, key, Property::data(value, prop_flags(flags)));
    1
}

/// # Safety
/// `c` must be live; `getter` and `setter` are consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_DefinePropertyGetSet(
    c: *mut JSContext,
    this_obj: JSValue,
    prop: JSAtom,
    getter: JSValue,
    setter: JSValue,
    flags: c_int,
) -> c_int {
    let key = unsafe { atom_key(c, prop) };
    let state = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(this_obj) }) else {
        unsafe {
            free_js(getter);
            free_js(setter);
        }
        return -1;
    };
    let get = unsafe { from_js(getter) };
    let set = unsafe { from_js(setter) };
    let get = (!get.is_undefined()).then_some(get);
    let set = (!set.is_undefined()).then_some(set);
    state
        .core
        .define_own(&o, key, Property::accessor(get, set, prop_flags(flags)));
    1
}

// ---------------------------------------------------------------------------
// Calling
// ---------------------------------------------------------------------------

/// # Safety
/// `c` must be live and `argv` hold `argc` borrowed values.
#[no_mangle]
pub unsafe extern "C" fn JS_Call(
    c: *mut JSContext,
    func_obj: JSValue,
    this_obj: JSValue,
    argc: c_int,
    argv: *mut JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let func = unsafe { from_js_borrowed(func_obj) };
    let this = unsafe { from_js_borrowed(this_obj) };
    let args = unsafe { borrow_args(argc, argv) };
    let r = state.core.call(func, this, &args);
    state.result(r)
}

/// # Safety
/// As [`JS_Call`].
#[no_mangle]
pub unsafe extern "C" fn JS_Invoke(
    c: *mut JSContext,
    this_val: JSValue,
    atom: JSAtom,
    argc: c_int,
    argv: *mut JSValue,
) -> JSValue {
    let key = unsafe { atom_key(c, atom) };
    let state = unsafe { ctx(c) };
    let this = unsafe { from_js_borrowed(this_val) };
    let args = unsafe { borrow_args(argc, argv) };
    let r = state
        .core
        .get_property(&this, &key)
        .and_then(|f| state.core.call(f, this.clone(), &args));
    state.result(r)
}

/// # Safety
/// As [`JS_Call`].
#[no_mangle]
pub unsafe extern "C" fn JS_CallConstructor(
    c: *mut JSContext,
    func_obj: JSValue,
    argc: c_int,
    argv: *mut JSValue,
) -> JSValue {
    unsafe { JS_CallConstructor2(c, func_obj, func_obj, argc, argv) }
}

/// # Safety
/// As [`JS_Call`].
#[no_mangle]
pub unsafe extern "C" fn JS_CallConstructor2(
    c: *mut JSContext,
    func_obj: JSValue,
    new_target: JSValue,
    argc: c_int,
    argv: *mut JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let func = unsafe { from_js_borrowed(func_obj) };
    let target = unsafe { from_js_borrowed(new_target) };
    let args = unsafe { borrow_args(argc, argv) };
    let r = state.core.construct_with_target(func, &args, target);
    state.result(r)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_IsInstanceOf(c: *mut JSContext, val: JSValue, obj: JSValue) -> c_int {
    let state = unsafe { ctx(c) };
    let v = unsafe { from_js_borrowed(val) };
    let o = unsafe { from_js_borrowed(obj) };
    match state.core.instance_of(&v, &o) {
        Ok(b) => c_int::from(b),
        Err(e) => {
            state.exception = Some(e);
            -1
        }
    }
}

// ---------------------------------------------------------------------------
// Host functions
// ---------------------------------------------------------------------------

/// A C function wearing this engine's callable interface.
pub struct CFunction {
    pub ctx: *mut JSContext,
    /// The C entry point, cast on use according to `proto`.
    pub func: *mut c_void,
    pub proto: u8,
    pub magic: i32,
    /// Set for `JS_NewCClosure`, passed through as the last argument.
    pub opaque: *mut c_void,
    /// Run on the opaque when the function object is collected.
    pub opaque_finalize: *mut c_void,
}

// SAFETY: The C API embedder owns the callback and opaque-pointer contracts.
// When the engine is built with `sync`, moving the context may move this
// adapter to another thread, just like the other C API host adapters.
unsafe impl Send for CFunction {}
unsafe impl Sync for CFunction {}

impl Drop for CFunction {
    fn drop(&mut self) {
        if self.opaque_finalize.is_null() {
            return;
        }
        type Finalize = unsafe extern "C" fn(*mut c_void);
        // SAFETY: `JS_NewCClosure` declared it with this signature.
        let f: Finalize = unsafe { core::mem::transmute(self.opaque_finalize) };
        unsafe { f(self.opaque) };
    }
}

impl HostCallable for CFunction {
    fn call(
        &self,
        _core: &mut quickrs_core::context::Context,
        this: &Value,
        args: &[Value],
        data: &[Value],
        new_target: &Value,
    ) -> JsResult<Value> {
        // The arguments are shown to C borrowed: upstream's contract is that a
        // `JSValueConst` argument is not the callee's to free.
        let mut argv: Vec<JSValue> = args.iter().map(to_js_borrowed).collect();
        let mut data_js: Vec<JSValue> = data.iter().map(to_js_borrowed).collect();
        let argc = argv.len() as c_int;
        let this_js = to_js_borrowed(this);
        let target_js = to_js_borrowed(new_target);
        let argv_ptr = argv.as_mut_ptr();

        // SAFETY: `proto` says which signature the pointer was registered with,
        // and it is only ever set alongside the pointer.
        let ret = unsafe {
            match self.proto {
                JS_CFUNC_GENERIC => {
                    let f: JSCFunction = core::mem::transmute(self.func);
                    f(self.ctx, this_js, argc, argv_ptr)
                }
                JS_CFUNC_GENERIC_MAGIC => {
                    let f: JSCFunctionMagic = core::mem::transmute(self.func);
                    f(self.ctx, this_js, argc, argv_ptr, self.magic)
                }
                JS_CFUNC_CONSTRUCTOR | JS_CFUNC_CONSTRUCTOR_OR_FUNC => {
                    let f: JSCFunction = core::mem::transmute(self.func);
                    f(self.ctx, target_js, argc, argv_ptr)
                }
                JS_CFUNC_CONSTRUCTOR_MAGIC | JS_CFUNC_CONSTRUCTOR_OR_FUNC_MAGIC => {
                    let f: JSCFunctionMagic = core::mem::transmute(self.func);
                    f(self.ctx, target_js, argc, argv_ptr, self.magic)
                }
                JS_CFUNC_GETTER | JS_CFUNC_ITERATOR_NEXT => {
                    let f: JSGetterFunction = core::mem::transmute(self.func);
                    f(self.ctx, this_js)
                }
                JS_CFUNC_SETTER => {
                    let f: JSSetterFunction = core::mem::transmute(self.func);
                    f(
                        self.ctx,
                        this_js,
                        argv.first().copied().unwrap_or(JS_UNDEFINED),
                    )
                }
                JS_CFUNC_GETTER_MAGIC => {
                    let f: JSGetterMagicFunction = core::mem::transmute(self.func);
                    f(self.ctx, this_js, self.magic)
                }
                JS_CFUNC_SETTER_MAGIC => {
                    let f: JSSetterMagicFunction = core::mem::transmute(self.func);
                    f(
                        self.ctx,
                        this_js,
                        argv.first().copied().unwrap_or(JS_UNDEFINED),
                        self.magic,
                    )
                }
                // `JS_NewCFunctionData` and `JS_NewCClosure`.
                PROTO_DATA => {
                    let f: JSCFunctionData = core::mem::transmute(self.func);
                    f(
                        self.ctx,
                        this_js,
                        argc,
                        argv_ptr,
                        self.magic,
                        data_js.as_mut_ptr(),
                    )
                }
                PROTO_CLOSURE => {
                    let f: JSCClosure = core::mem::transmute(self.func);
                    f(self.ctx, this_js, argc, argv_ptr, self.magic, self.opaque)
                }
                _ => JS_UNDEFINED,
            }
        };

        // SAFETY: the context pointer was captured when the function was made
        // and outlives it.
        let state = unsafe { ctx(self.ctx) };
        if ret.tag == JS_TAG_EXCEPTION {
            let e = state.exception.take().unwrap_or(Value::Undefined);
            return Err(e);
        }
        // A C function that both threw and returned a value is taken at its
        // word about the value; the pending exception stays for the next look.
        Ok(unsafe { from_js(ret) })
    }
}

/// Proto tags of this crate's own, for the two entry points whose signature
/// upstream does not give a `JSCFunctionEnum` name.
pub const PROTO_DATA: u8 = 200;
pub const PROTO_CLOSURE: u8 = 201;

/// Build a callable object around a C entry point.
///
/// # Safety
/// `func` must match the signature `proto` names.
// The argument list is upstream's: `JS_NewCFunction3` takes all of these, and
// splitting them into a struct here would only have to be unpacked again.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_c_function(
    c: *mut JSContext,
    func: *mut c_void,
    proto: u8,
    magic: i32,
    name: &str,
    length: c_int,
    data: Vec<Value>,
    opaque: *mut c_void,
) -> JSValue {
    unsafe {
        make_c_function_with(
            c,
            func,
            proto,
            magic,
            name,
            length,
            data,
            opaque,
            core::ptr::null_mut(),
        )
    }
}

/// As [`make_c_function`], with a finaliser for the opaque.
///
/// # Safety
/// `func` must match the signature `proto` names.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_c_function_with(
    c: *mut JSContext,
    func: *mut c_void,
    proto: u8,
    magic: i32,
    name: &str,
    length: c_int,
    data: Vec<Value>,
    opaque: *mut c_void,
    opaque_finalize: *mut c_void,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let callable: Ptr<dyn HostCallable> = Ptr::new(CFunction {
        ctx: c,
        func,
        proto,
        magic,
        opaque,
        opaque_finalize,
    });
    let obj = state
        .core
        .new_host_function(callable, data, name, length.max(0) as u32);
    let constructs = matches!(
        proto,
        JS_CFUNC_CONSTRUCTOR
            | JS_CFUNC_CONSTRUCTOR_MAGIC
            | JS_CFUNC_CONSTRUCTOR_OR_FUNC
            | JS_CFUNC_CONSTRUCTOR_OR_FUNC_MAGIC
    );
    if constructs {
        state
            .core
            .set_ctor_kind(&obj, quickrs_core::object::CtorKind::Constructor);
    }
    to_js(Value::Object(obj))
}

/// # Safety
/// `c` must be live, `func` a real C function, `name` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn JS_NewCFunction2(
    c: *mut JSContext,
    func: *mut c_void,
    name: *const c_char,
    length: c_int,
    cproto: c_int,
    magic: c_int,
) -> JSValue {
    let name = unsafe { cstr(name) };
    unsafe {
        make_c_function(
            c,
            func,
            cproto as u8,
            magic,
            &name,
            length,
            Vec::new(),
            core::ptr::null_mut(),
        )
    }
}

/// # Safety
/// As [`JS_NewCFunction2`]; `proto_val` gives the `prototype` property.
#[no_mangle]
pub unsafe extern "C" fn JS_NewCFunction3(
    c: *mut JSContext,
    func: *mut c_void,
    name: *const c_char,
    length: c_int,
    cproto: c_int,
    magic: c_int,
    proto_val: JSValue,
) -> JSValue {
    let f = unsafe { JS_NewCFunction2(c, func, name, length, cproto, magic) };
    let state = unsafe { ctx(c) };
    if let (Value::Object(fo), Value::Object(p)) =
        unsafe { (from_js_borrowed(f), from_js_borrowed(proto_val)) }
    {
        let key = PropKey::from_string(&state.core.intern("prototype"));
        state
            .core
            .define_own(&fo, key, Property::data(Value::Object(p), PropFlags::NONE));
    }
    f
}

/// # Safety
/// `c` must be live; `data` holds `data_len` borrowed values.
#[no_mangle]
pub unsafe extern "C" fn JS_NewCFunctionData(
    c: *mut JSContext,
    func: *mut c_void,
    length: c_int,
    magic: c_int,
    data_len: c_int,
    data: *mut JSValue,
) -> JSValue {
    let held: Vec<Value> = (0..data_len.max(0) as usize)
        .map(|i| unsafe { from_js_borrowed(*data.add(i)) })
        .collect();
    unsafe {
        make_c_function(
            c,
            func,
            PROTO_DATA,
            magic,
            "",
            length,
            held,
            core::ptr::null_mut(),
        )
    }
}

/// # Safety
/// As [`JS_NewCFunctionData`], with a name.
#[no_mangle]
pub unsafe extern "C" fn JS_NewCFunctionData2(
    c: *mut JSContext,
    func: *mut c_void,
    name: *const c_char,
    length: c_int,
    magic: c_int,
    data_len: c_int,
    data: *mut JSValue,
) -> JSValue {
    let name = unsafe { cstr(name) };
    let held: Vec<Value> = (0..data_len.max(0) as usize)
        .map(|i| unsafe { from_js_borrowed(*data.add(i)) })
        .collect();
    unsafe {
        make_c_function(
            c,
            func,
            PROTO_DATA,
            magic,
            &name,
            length,
            held,
            core::ptr::null_mut(),
        )
    }
}

/// # Safety
/// `c` must be live and `func` a real closure entry point.
#[no_mangle]
pub unsafe extern "C" fn JS_NewCClosure(
    c: *mut JSContext,
    func: *mut c_void,
    name: *const c_char,
    opaque_finalize: *mut c_void,
    length: c_int,
    magic: c_int,
    opaque: *mut c_void,
) -> JSValue {
    let name = unsafe { cstr(name) };
    unsafe {
        make_c_function_with(
            c,
            func,
            PROTO_CLOSURE,
            magic,
            &name,
            length,
            Vec::new(),
            opaque,
            opaque_finalize,
        )
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_SetConstructor(
    c: *mut JSContext,
    func_obj: JSValue,
    proto: JSValue,
) -> c_int {
    let state = unsafe { ctx(c) };
    let (Value::Object(f), Value::Object(p)) = (unsafe { from_js_borrowed(func_obj) }, unsafe {
        from_js_borrowed(proto)
    }) else {
        return -1;
    };
    state
        .core
        .set_ctor_kind(&f, quickrs_core::object::CtorKind::Constructor);
    let prototype = PropKey::from_string(&state.core.intern("prototype"));
    state.core.define_own(
        &f,
        prototype,
        Property::data(Value::Object(p.clone()), PropFlags::NONE),
    );
    let constructor = PropKey::from_string(&state.core.intern("constructor"));
    state.core.define_own(
        &p,
        constructor,
        Property::data(Value::Object(f), PropFlags::C_W),
    );
    0
}

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn JS_DetectModule(input: *const c_char, input_len: usize) -> bool {
    let bytes = if input.is_null() || input_len == 0 {
        &[][..]
    } else {
        // SAFETY: the caller promised `input_len` readable bytes.
        unsafe { core::slice::from_raw_parts(input as *const u8, input_len) }
    };
    let text = String::from_utf8_lossy(bytes);
    // A throwaway realm: detection only parses.
    let mut probe = quickrs_core::context::Context::new();
    probe.detect_module(&text)
}

/// # Safety
/// `c` must be live; `input` holds `input_len` bytes and `filename` is
/// NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn JS_Eval(
    c: *mut JSContext,
    input: *const c_char,
    input_len: usize,
    filename: *const c_char,
    eval_flags: c_int,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let bytes = if input.is_null() || input_len == 0 {
        &[][..]
    } else {
        unsafe { core::slice::from_raw_parts(input as *const u8, input_len) }
    };
    let source = String::from_utf8_lossy(bytes).into_owned();
    let name = unsafe { cstr(filename) };
    let name = if name.is_empty() {
        "<input>".to_string()
    } else {
        name
    };
    let as_module = eval_flags & JS_EVAL_TYPE_MASK == JS_EVAL_TYPE_MODULE;
    if as_module {
        // Compiling resolves what the module imports, which is where a host's
        // module loader is asked for anything not already known.
        let mut loader = crate::state::HostLoader { ctx: c };
        let compiled = state
            .core
            .compile_module(&name, &source)
            .and_then(|m| state.core.load_module_deps(&m, &mut loader));
        let module = match compiled {
            Ok(m) => m,
            Err(e) => return state.throw(e),
        };
        // `COMPILE_ONLY` hands the module back for the caller to evaluate
        // later, with `JS_EvalFunction`.
        if eval_flags & JS_EVAL_FLAG_COMPILE_ONLY != 0 {
            return JSValue::mkptr(JS_TAG_MODULE, module.into_raw() as *mut c_void);
        }
        return unsafe { evaluate_module_value(c, module) };
    }
    let r = state
        .core
        .eval_named(&source, quickrs_core::ast::SourceType::Script, &name);
    state.result(r)
}

/// Link and evaluate a module, answering with its evaluation promise.
///
/// Upstream's module records settle a promise rather than returning a value,
/// and a caller written against it waits on that.
///
/// # Safety
/// `c` must be a live context.
pub unsafe fn evaluate_module_value(
    c: *mut JSContext,
    module: quickrs_core::gc::Gc<quickrs_core::object::JsObject>,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let result = state
        .core
        .link_module(&module)
        .and_then(|()| state.core.evaluate_module(&module));

    // A module record has two promises: an inner one for the body's own
    // evaluation and an outer one the caller is handed. A caller written
    // against upstream counts both -- an unhandled rejection is reported
    // against each, with the outer taking the inner's in hand as it chains.
    let inner = state.core.new_promise();
    let outer = state.core.new_promise();
    match result {
        Ok(v) => {
            // Nothing is left to wait for, so both settle now and no job is
            // queued. A body that awaited yields a promise of its own, which
            // resolving adopts rather than wrapping twice.
            for p in [&inner, &outer] {
                let (resolve, _) = state.core.promise_resolving_functions(p);
                let one = core::slice::from_ref(&v);
                if let Err(e) = state.core.call(resolve, Value::Undefined, one) {
                    return state.throw(e);
                }
            }
        }
        Err(e) => {
            // Rejecting the inner promise is reported at once, since nothing
            // is waiting for it yet. Chaining the outer to it then takes that
            // report back and hands the rejection on, so the outer is reported
            // in its turn when the job runs with nothing waiting for it.
            state.core.settle_promise(&inner, e, true);
            state.core.promise_then(
                &inner,
                Value::Undefined,
                Value::Undefined,
                Value::Object(outer.clone()),
            );
        }
    }
    to_js(Value::Object(outer))
}

/// # Safety
/// As [`JS_Eval`].
#[no_mangle]
pub unsafe extern "C" fn JS_Eval2(
    c: *mut JSContext,
    input: *const c_char,
    input_len: usize,
    filename: *const c_char,
    eval_flags: c_int,
    _evalopts: *mut c_void,
) -> JSValue {
    unsafe { JS_Eval(c, input, input_len, filename, eval_flags) }
}

/// This engine evaluates a program in the realm's own global scope, so a
/// caller-supplied `this` is accepted and the global one is used.
///
/// # Safety
/// As [`JS_Eval`].
#[no_mangle]
pub unsafe extern "C" fn JS_EvalThis(
    c: *mut JSContext,
    _this_obj: JSValue,
    input: *const c_char,
    input_len: usize,
    filename: *const c_char,
    eval_flags: c_int,
) -> JSValue {
    unsafe { JS_Eval(c, input, input_len, filename, eval_flags) }
}

/// # Safety
/// As [`JS_Eval`].
#[no_mangle]
pub unsafe extern "C" fn JS_EvalThis2(
    c: *mut JSContext,
    _this_obj: JSValue,
    input: *const c_char,
    input_len: usize,
    filename: *const c_char,
    eval_flags: c_int,
    _evalopts: *mut c_void,
) -> JSValue {
    unsafe { JS_Eval(c, input, input_len, filename, eval_flags) }
}

/// Evaluate what `JS_Eval` compiled without running.
///
/// For a module that means linking and evaluating it, which answers with its
/// evaluation promise. Anything else is handed straight back: this engine
/// compiles a script and runs it in one step.
///
/// The module value is borrowed rather than consumed. A module belongs to the
/// runtime's registry for as long as the runtime lives, so the reference the
/// caller holds is still theirs to release afterwards -- which is what callers
/// written against upstream do.
///
/// # Safety
/// `c` must be live and `fun_obj` a value this library produced.
#[no_mangle]
pub unsafe extern "C" fn JS_EvalFunction(c: *mut JSContext, fun_obj: JSValue) -> JSValue {
    if fun_obj.tag != JS_TAG_MODULE {
        return fun_obj;
    }
    let Value::Object(module) = (unsafe { from_js_borrowed(fun_obj) }) else {
        return JS_UNDEFINED;
    };
    unsafe { evaluate_module_value(c, module) }
}

// ---------------------------------------------------------------------------
// Strings from the property-list helper
// ---------------------------------------------------------------------------

/// Install a table of properties, the way upstream's built-ins are declared.
///
/// # Safety
/// `tab` must hold `len` well-formed entries.
#[no_mangle]
pub unsafe extern "C" fn JS_SetPropertyFunctionList(
    c: *mut JSContext,
    obj: JSValue,
    tab: *const JSCFunctionListEntry,
    len: c_int,
) -> c_int {
    for i in 0..len.max(0) as usize {
        let e = unsafe { &*tab.add(i) };
        let name = unsafe { cstr(e.name) };
        let flags = e.prop_flags as c_int;
        // SAFETY: `def_type` says which arm of the union is live.
        let value = unsafe {
            match e.def_type {
                JS_DEF_CFUNC => {
                    let f = e.u.func;
                    make_c_function(
                        c,
                        f.cfunc.generic,
                        f.cproto,
                        e.magic as i32,
                        &name,
                        f.length as c_int,
                        Vec::new(),
                        core::ptr::null_mut(),
                    )
                }
                JS_DEF_PROP_STRING => {
                    let s = cstr(e.u.str_);
                    let state = ctx(c);
                    to_js(Value::Str(state.core.intern(&s)))
                }
                JS_DEF_PROP_INT32 => to_js(Value::Int(e.u.i32_)),
                JS_DEF_PROP_INT64 => to_js(Value::number(e.u.i64_ as f64)),
                JS_DEF_PROP_DOUBLE => to_js(Value::number(e.u.f64_)),
                JS_DEF_PROP_UNDEFINED => JS_UNDEFINED,
                JS_DEF_OBJECT => {
                    let inner = JS_NewObject(c);
                    let list = e.u.prop_list;
                    JS_SetPropertyFunctionList(c, inner, list.tab, list.len);
                    inner
                }
                JS_DEF_CGETSET | JS_DEF_CGETSET_MAGIC => {
                    // Handled below, since it defines an accessor rather than
                    // a data property.
                    let gs = e.u.getset;
                    let magic = e.magic as i32;
                    let (gproto, sproto) = if e.def_type == JS_DEF_CGETSET {
                        (JS_CFUNC_GETTER, JS_CFUNC_SETTER)
                    } else {
                        (JS_CFUNC_GETTER_MAGIC, JS_CFUNC_SETTER_MAGIC)
                    };
                    let getter = if gs.get.generic.is_null() {
                        JS_UNDEFINED
                    } else {
                        make_c_function(
                            c,
                            gs.get.generic,
                            gproto,
                            magic,
                            &format!("get {name}"),
                            0,
                            Vec::new(),
                            core::ptr::null_mut(),
                        )
                    };
                    let setter = if gs.set.generic.is_null() {
                        JS_UNDEFINED
                    } else {
                        make_c_function(
                            c,
                            gs.set.generic,
                            sproto,
                            magic,
                            &format!("set {name}"),
                            1,
                            Vec::new(),
                            core::ptr::null_mut(),
                        )
                    };
                    let atom = crate::api_core::JS_NewAtom(c, e.name);
                    JS_DefinePropertyGetSet(
                        c,
                        obj,
                        atom,
                        getter,
                        setter,
                        flags | JS_PROP_HAS_GET | JS_PROP_HAS_SET,
                    );
                    crate::api_core::JS_FreeAtom(c, atom);
                    continue;
                }
                JS_DEF_ALIAS => {
                    let alias = e.u.alias;
                    let from = cstr(alias.name);
                    let state = ctx(c);
                    let key = PropKey::from_string(&state.core.intern(&from));
                    let target = from_js_borrowed(obj);
                    match state.core.get_property(&target, &key) {
                        Ok(v) => to_js(v),
                        Err(_) => JS_UNDEFINED,
                    }
                }
                _ => JS_UNDEFINED,
            }
        };
        let atom = unsafe { crate::api_core::JS_NewAtom(c, e.name) };
        unsafe { JS_DefinePropertyValue(c, obj, atom, value, flags) };
        unsafe { crate::api_core::JS_FreeAtom(c, atom) };
    }
    0
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetFunctionProto(c: *mut JSContext) -> JSValue {
    let state = unsafe { ctx(c) };
    match state.core.intrinsics.function_prototype.clone() {
        Some(p) => to_js(Value::Object(p)),
        None => JS_NULL,
    }
}

/// The name of the script or module `n_stack_levels` frames up, which this
/// engine does not expose; the caller gets the null atom.
#[no_mangle]
pub extern "C" fn JS_GetScriptOrModuleName(_ctx: *mut JSContext, _n: c_int) -> JSAtom {
    JS_ATOM_NULL
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewSymbol(
    c: *mut JSContext,
    description: *const c_char,
    is_global: bool,
) -> JSValue {
    let state = unsafe { ctx(c) };
    // A null description is the string "undefined" for a registered symbol --
    // `Symbol.for(undefined)` stringifies its key -- and no description at all
    // for a unique one.
    let described = !description.is_null();
    let text = unsafe { cstr(description) };
    if is_global {
        let key = if described {
            text
        } else {
            "undefined".to_string()
        };
        let sym = state.core.symbol_for(&key);
        return to_js(Value::Sym(sym));
    }
    let d = described.then(|| state.core.intern(&text));
    to_js(Value::Sym(state.core.new_symbol(d)))
}

/// A private symbol is a unique one here: the engine has no separate kind.
///
/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewPrivateSymbol(
    c: *mut JSContext,
    description: *const c_char,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let described = !description.is_null();
    let text = unsafe { cstr(description) };
    let d = described.then(|| state.core.intern(&text));
    to_js(Value::Sym(quickrs_core::symbol::new_private(d)))
}

/// `JS_IsHTMLDDA` marks the one object whose `typeof` is `"undefined"`, a
/// web-compatibility quirk this engine does not model.
#[no_mangle]
pub extern "C" fn JS_SetIsHTMLDDA(_ctx: *mut JSContext, _obj: JSValue) {}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_ParseJSON(
    c: *mut JSContext,
    buf: *const c_char,
    buf_len: usize,
    _filename: *const c_char,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let bytes = if buf.is_null() || buf_len == 0 {
        &[][..]
    } else {
        unsafe { core::slice::from_raw_parts(buf as *const u8, buf_len) }
    };
    let text = String::from_utf8_lossy(bytes).into_owned();
    // Parsing goes through the realm's own `JSON.parse`, so a host and a
    // script see exactly the same acceptance and the same errors.
    let source = Value::Str(state.core.intern(&text));
    let r = call_global_method(state, "JSON", "parse", &[source]);
    state.result(r)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_JSONStringify(
    c: *mut JSContext,
    obj: JSValue,
    replacer: JSValue,
    space0: JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(obj) };
    let replacer = unsafe { from_js_borrowed(replacer) };
    let space = unsafe { from_js_borrowed(space0) };
    let r = call_global_method(state, "JSON", "stringify", &[value, replacer, space]);
    state.result(r)
}

/// Call `name.method(args)` on a global object, which is how the C API reaches
/// built-ins the engine does not expose as Rust methods.
fn call_global_method(
    state: &mut ContextState,
    name: &str,
    method: &str,
    args: &[Value],
) -> JsResult<Value> {
    let global = Value::Object(state.core.global());
    let holder_key = PropKey::from_string(&state.core.intern(name));
    let holder = state.core.get_property(&global, &holder_key)?;
    let method_key = PropKey::from_string(&state.core.intern(method));
    let f = state.core.get_property(&holder, &method_key)?;
    state.core.call(f, holder, args)
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewDate(c: *mut JSContext, epoch_ms: f64) -> JSValue {
    let state = unsafe { ctx(c) };
    to_js(state.core.new_date(epoch_ms))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewProxy(
    c: *mut JSContext,
    target: JSValue,
    handler: JSValue,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let (Value::Object(t), Value::Object(h)) = (unsafe { from_js_borrowed(target) }, unsafe {
        from_js_borrowed(handler)
    }) else {
        let e = state.core.make_error(
            quickrs_core::context::ErrorKind::Type,
            "a proxy needs two objects",
        );
        return state.throw(e);
    };
    to_js(Value::Object(state.core.new_proxy(t, h)))
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetProxyTarget(c: *mut JSContext, proxy: JSValue) -> JSValue {
    let _ = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(proxy) }) else {
        return JS_UNDEFINED;
    };
    let b = o.borrow();
    match &b.data {
        ObjectData::Proxy(Some((t, _))) => to_js(Value::Object(t.clone())),
        _ => JS_UNDEFINED,
    }
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetProxyHandler(c: *mut JSContext, proxy: JSValue) -> JSValue {
    let _ = unsafe { ctx(c) };
    let Value::Object(o) = (unsafe { from_js_borrowed(proxy) }) else {
        return JS_UNDEFINED;
    };
    let b = o.borrow();
    match &b.data {
        ObjectData::Proxy(Some((_, h))) => to_js(Value::Object(h.clone())),
        _ => JS_UNDEFINED,
    }
}

/// Render the pending exception, for a host that wants to print it.
///
/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_FormatException(c: *mut JSContext, v: JSValue) -> *const c_char {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js_borrowed(v) };
    let text = state.core.format_exception(&value);
    out_cstring(&text)
}
