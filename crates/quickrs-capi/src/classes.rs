//! Host classes: `JS_NewClass`, opaque data and finalizers.

#![allow(non_snake_case)]

use crate::api_core::cstr;
use crate::conv::*;
use crate::state::*;
use crate::types::*;
use core::ffi::{c_char, c_int, c_void};
use quickrs_core::host::{HostFinalizer, HostObject};
use quickrs_core::object::ObjectData;
use quickrs_core::sys::Ptr;
use quickrs_core::value::Value;

/// Runs a registered class's C finalizer when an object of it is collected.
pub struct ClassFinalizer {
    pub rt: *mut JSRuntime,
    pub func: JSClassFinalizer,
}

// SAFETY: the pointer is only ever used on the thread that made it, which is
// the one the object's heap belongs to.
unsafe impl Send for ClassFinalizer {}
unsafe impl Sync for ClassFinalizer {}

thread_local! {
    /// The opaque of the object being finalised, so that a finalizer calling
    /// `JS_GetOpaque` on the value it was handed still finds it. The object
    /// itself is already on its way out and must not be resurrected.
    static FINALIZING: std::cell::RefCell<Vec<(usize, u32, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl HostFinalizer for ClassFinalizer {
    fn finalize(&self, class_id: u32, opaque: usize) {
        // A synthetic value with no reference behind it: the finalizer may
        // read the opaque out of it and must not keep it.
        let marker = opaque;
        FINALIZING.with(|f| f.borrow_mut().push((marker, class_id, opaque)));
        let value = JSValue::mkptr(JS_TAG_OBJECT, marker as *mut c_void);
        // SAFETY: the host registered this function for this class.
        unsafe { (self.func)(self.rt, value) };
        FINALIZING.with(|f| {
            let mut list = f.borrow_mut();
            if let Some(i) = list.iter().position(|e| e.0 == marker) {
                list.remove(i);
            }
        });
    }
}

/// The finalizer to attach to a new object of `class_id`, if the host gave one.
pub fn finalizer_for(state: &ContextState, class_id: JSClassID) -> Option<Ptr<dyn HostFinalizer>> {
    // SAFETY: a context holds a live runtime pointer for its whole life.
    let r = unsafe { runtime_of(state) };
    let record = r.classes.get(class_id as usize)?.as_ref()?;
    let func = record.finalizer?;
    Some(Ptr::new(ClassFinalizer {
        rt: state.rt as *mut JSRuntime,
        func,
    }))
}

/// The exotic behaviour to attach to a new object of `class_id`, if its class
/// declared any.
pub fn exotic_for(
    state: &ContextState,
    class_id: JSClassID,
) -> Option<Ptr<dyn quickrs_core::host::HostExotic>> {
    // SAFETY: a context holds a live runtime pointer for its whole life.
    let r = unsafe { runtime_of(state) };
    let record = r.classes.get(class_id as usize)?.as_ref()?;
    let get_own_property = record.exotic?.get_own_property?;
    Some(Ptr::new(ClassExotic {
        ctx: state as *const ContextState as *mut ContextState as *mut JSContext,
        get_own_property,
    }))
}

/// # Safety
/// `rt` must be live; `pclass_id` writable or null.
#[no_mangle]
pub unsafe extern "C" fn JS_NewClassID(
    rt_ptr: *mut JSRuntime,
    pclass_id: *mut JSClassID,
) -> JSClassID {
    // Upstream hands back an id the caller already holds if it is non-zero,
    // which is how the one-time-initialisation idiom in its examples works.
    if !pclass_id.is_null() {
        let existing = unsafe { *pclass_id };
        if existing != 0 {
            return existing;
        }
    }
    let r = unsafe { rt(rt_ptr) };
    r.classes.push(None);
    let id = (r.classes.len() - 1) as JSClassID;
    if !pclass_id.is_null() {
        unsafe { *pclass_id = id };
    }
    id
}

/// # Safety
/// `rt` must be live and `class_def` well-formed.
#[no_mangle]
pub unsafe extern "C" fn JS_NewClass(
    rt_ptr: *mut JSRuntime,
    class_id: JSClassID,
    class_def: *const JSClassDef,
) -> c_int {
    if class_def.is_null() {
        return -1;
    }
    let def = unsafe { &*class_def };
    let r = unsafe { rt(rt_ptr) };
    while r.classes.len() <= class_id as usize {
        r.classes.push(None);
    }
    // The caller's table need not outlive this call, so what is consulted is
    // copied rather than kept by reference.
    let exotic = (!def.exotic.is_null()).then(|| {
        // SAFETY: the caller said the pointer is a `JSClassExoticMethods`.
        let e = unsafe { &*def.exotic };
        ExoticMethods {
            get_own_property: e.get_own_property,
        }
    });
    r.classes[class_id as usize] = Some(ClassRecord {
        name: unsafe { cstr(def.class_name) },
        finalizer: def.finalizer,
        gc_mark: def.gc_mark,
        call: def.call,
        exotic,
    });
    0
}

/// Answers `[[GetOwnProperty]]` through a class's exotic table.
pub struct ClassExotic {
    pub ctx: *mut JSContext,
    pub get_own_property:
        unsafe extern "C" fn(*mut JSContext, *mut JSPropertyDescriptor, JSValue, JSAtom) -> c_int,
}

// SAFETY: only used on the thread that owns the object's heap.
unsafe impl Send for ClassExotic {}
unsafe impl Sync for ClassExotic {}

impl quickrs_core::host::HostExotic for ClassExotic {
    fn get_own_property(
        &self,
        core: &mut quickrs_core::context::Context,
        object: &quickrs_core::gc::Gc<quickrs_core::object::JsObject>,
        key: &quickrs_core::value::PropKey,
    ) -> quickrs_core::value::JsResult<Option<quickrs_core::object::Property>> {
        // The atom is minted for the call and released after it, which is the
        // ownership upstream's hook documents.
        let atom = {
            let state = unsafe { ctx(self.ctx) };
            let r = unsafe { runtime_of(state) };
            match key {
                quickrs_core::value::PropKey::Sym(s) => r.atom_for_symbol(s),
                other => {
                    let text = core.key_text(other);
                    r.atom_for_text(&text)
                }
            }
        };
        let obj = to_js_borrowed(&Value::Object(object.clone()));
        let mut desc = JSPropertyDescriptor {
            flags: 0,
            value: JS_UNDEFINED,
            getter: JS_UNDEFINED,
            setter: JS_UNDEFINED,
        };
        // SAFETY: the host registered this function for this class.
        let found = unsafe { (self.get_own_property)(self.ctx, &mut desc, obj, atom) };
        let state = unsafe { ctx(self.ctx) };
        unsafe { runtime_of(state) }.atom_free(atom);
        if found < 0 {
            let e = state.exception.take().unwrap_or(Value::Undefined);
            return Err(e);
        }
        if found == 0 {
            return Ok(None);
        }
        Ok(Some(crate::api_obj::property_from_descriptor(&desc)))
    }
}

/// # Safety
/// `rt` must be live.
#[no_mangle]
pub unsafe extern "C" fn JS_IsRegisteredClass(rt_ptr: *mut JSRuntime, class_id: JSClassID) -> bool {
    let r = unsafe { rt(rt_ptr) };
    if matches!(r.classes.get(class_id as usize), Some(Some(_))) {
        return true;
    }
    // The engine's own classes are registered from the start.
    builtin_class(class_id).is_some()
}

/// The engine class a reserved id stands for.
fn builtin_class(class_id: JSClassID) -> Option<quickrs_core::object::ClassId> {
    if class_id == 0 || class_id >= crate::state::FIRST_USER_CLASS_ID {
        return None;
    }
    quickrs_core::object::ClassId::from_u16(class_id as u16)
}

/// # Safety
/// `rt` must be live.
#[no_mangle]
pub unsafe extern "C" fn JS_GetClassName(rt_ptr: *mut JSRuntime, class_id: JSClassID) -> JSAtom {
    let r = unsafe { rt(rt_ptr) };
    let name = match r.classes.get(class_id as usize) {
        Some(Some(record)) => record.name.clone(),
        // Below the user range the id stands for one of the engine's own
        // classes, whose name it knows without a registration.
        _ => match builtin_class(class_id) {
            Some(class) => class.class_name(),
            None => return JS_ATOM_NULL,
        },
    };
    r.atom_for_text(&name)
}

/// # Safety
/// `c` must be live; `obj` is consumed.
#[no_mangle]
pub unsafe extern "C" fn JS_SetClassProto(c: *mut JSContext, class_id: JSClassID, obj: JSValue) {
    let state = unsafe { ctx(c) };
    let value = unsafe { from_js(obj) };
    state.class_protos.insert(class_id, value);
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_GetClassProto(c: *mut JSContext, class_id: JSClassID) -> JSValue {
    let state = unsafe { ctx(c) };
    match state.class_protos.get(&class_id) {
        Some(v) => to_js(v.clone()),
        None => JS_NULL,
    }
}

/// # Safety
/// `obj` must be a value this library produced.
#[no_mangle]
pub unsafe extern "C" fn JS_SetOpaque(obj: JSValue, opaque: *mut c_void) -> c_int {
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return -1;
    };
    let mut b = o.borrow_mut();
    match &mut b.data {
        ObjectData::Host(h) => {
            h.opaque = opaque as usize;
            0
        }
        _ => -1,
    }
}

/// Read the opaque, checking the class first.
///
/// # Safety
/// `obj` must be a value this library produced.
#[no_mangle]
pub unsafe extern "C" fn JS_GetOpaque(obj: JSValue, class_id: JSClassID) -> *mut c_void {
    // During finalization the object is already going; the opaque is served
    // from the record made for the call.
    if let Some(p) = finalizing_opaque(obj, Some(class_id)) {
        return p;
    }
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return core::ptr::null_mut();
    };
    let b = o.borrow();
    match &b.data {
        ObjectData::Host(h) if h.class_id == class_id => h.opaque as *mut c_void,
        _ => core::ptr::null_mut(),
    }
}

/// # Safety
/// As [`JS_GetOpaque`]; throws a `TypeError` when the class does not match.
#[no_mangle]
pub unsafe extern "C" fn JS_GetOpaque2(
    c: *mut JSContext,
    obj: JSValue,
    class_id: JSClassID,
) -> *mut c_void {
    let p = unsafe { JS_GetOpaque(obj, class_id) };
    if p.is_null() {
        let state = unsafe { ctx(c) };
        let e = state
            .core
            .make_error(quickrs_core::context::ErrorKind::Type, "invalid class");
        state.exception = Some(e);
    }
    p
}

/// # Safety
/// `obj` must be a value this library produced; `class_id` writable or null.
#[no_mangle]
pub unsafe extern "C" fn JS_GetAnyOpaque(obj: JSValue, class_id: *mut JSClassID) -> *mut c_void {
    if let Some(p) = finalizing_opaque(obj, None) {
        return p;
    }
    let Value::Object(o) = (unsafe { from_js_borrowed(obj) }) else {
        return core::ptr::null_mut();
    };
    let b = o.borrow();
    match &b.data {
        ObjectData::Host(h) => {
            if !class_id.is_null() {
                unsafe { *class_id = h.class_id };
            }
            h.opaque as *mut c_void
        }
        _ => {
            if !class_id.is_null() {
                unsafe { *class_id = 0 };
            }
            core::ptr::null_mut()
        }
    }
}

/// The opaque of an object currently being finalised, if `obj` is one.
fn finalizing_opaque(obj: JSValue, want: Option<JSClassID>) -> Option<*mut c_void> {
    if obj.tag != JS_TAG_OBJECT {
        return None;
    }
    let marker = obj.ptr() as usize;
    FINALIZING.with(|f| {
        f.borrow()
            .iter()
            .find(|(m, class, _)| *m == marker && want.map_or(true, |w| w == *class))
            .map(|(_, _, opaque)| *opaque as *mut c_void)
    })
}

/// # Safety
/// `c` must be a live context.
#[no_mangle]
pub unsafe extern "C" fn JS_NewObjectProtoClassExt(
    c: *mut JSContext,
    proto: JSValue,
    class_id: JSClassID,
    opaque: *mut c_void,
) -> JSValue {
    let state = unsafe { ctx(c) };
    let proto = match unsafe { from_js_borrowed(proto) } {
        Value::Object(o) => Some(o),
        _ => None,
    };
    let host = HostObject {
        class_id,
        opaque: opaque as usize,
        finalizer: finalizer_for(state, class_id),
        exotic: exotic_for(state, class_id),
        data: Vec::new(),
    };
    to_js(Value::Object(state.core.new_host_object(proto, host)))
}

/// Unused, but named so the header's `char` type is referenced here too.
const _: Option<*const c_char> = None;
