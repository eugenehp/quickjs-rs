//! The types `quickjs.h` declares, laid out to match it byte for byte.
//!
//! Nothing here may be reordered or resized: a caller compiled against
//! upstream's header reads these structures directly.

#![allow(non_camel_case_types, non_snake_case)]

use core::ffi::{c_char, c_int, c_void};

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

/// `JSValueUnion`. The pointer arm is opaque to the caller: it never
/// dereferences it, and refcounting goes through `JS_DupValue`/`JS_FreeValue`,
/// which upstream exports as real functions rather than inlining.
#[repr(C)]
#[derive(Clone, Copy)]
pub union JSValueUnion {
    pub int32: i32,
    pub float64: f64,
    pub ptr: *mut c_void,
    pub short_big_int: i32,
}

/// `JSValue`: sixteen bytes, a payload and a tag.
///
/// This is the non-NaN-boxed layout, which is what upstream uses on every
/// 64-bit target. A 32-bit build of the header would pick NaN boxing instead
/// and would not be ABI-compatible with this.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JSValue {
    pub u: JSValueUnion,
    pub tag: i64,
}

// SAFETY: a `JSValue` is a tagged word; it is no more shareable than the heap
// it points into, and the engine's own rules still govern that. Declaring it
// here only lets the value be named in a `static`.
unsafe impl Send for JSValue {}

pub const JS_TAG_BIG_INT: i64 = -9;
pub const JS_TAG_SYMBOL: i64 = -8;
pub const JS_TAG_STRING: i64 = -7;
pub const JS_TAG_STRING_ROPE: i64 = -6;
pub const JS_TAG_MODULE: i64 = -3;
pub const JS_TAG_FUNCTION_BYTECODE: i64 = -2;
pub const JS_TAG_OBJECT: i64 = -1;
pub const JS_TAG_INT: i64 = 0;
pub const JS_TAG_BOOL: i64 = 1;
pub const JS_TAG_NULL: i64 = 2;
pub const JS_TAG_UNDEFINED: i64 = 3;
pub const JS_TAG_UNINITIALIZED: i64 = 4;
pub const JS_TAG_CATCH_OFFSET: i64 = 5;
pub const JS_TAG_EXCEPTION: i64 = 6;
pub const JS_TAG_SHORT_BIG_INT: i64 = 7;
pub const JS_TAG_FLOAT64: i64 = 8;

impl JSValue {
    pub const fn mkval(tag: i64, int32: i32) -> JSValue {
        JSValue {
            u: JSValueUnion { int32 },
            tag,
        }
    }

    pub fn mkptr(tag: i64, ptr: *mut c_void) -> JSValue {
        JSValue {
            u: JSValueUnion { ptr },
            tag,
        }
    }

    pub fn float64(d: f64) -> JSValue {
        JSValue {
            u: JSValueUnion { float64: d },
            tag: JS_TAG_FLOAT64,
        }
    }

    /// Whether the tag is one whose payload is a counted reference.
    pub fn has_ref_count(&self) -> bool {
        self.tag <= JS_TAG_OBJECT && self.tag >= JS_TAG_BIG_INT
    }

    pub fn ptr(&self) -> *mut c_void {
        // SAFETY: only read when the tag says the arm is a pointer.
        unsafe { self.u.ptr }
    }

    pub fn int32(&self) -> i32 {
        // SAFETY: as above, for the integer arm.
        unsafe { self.u.int32 }
    }

    pub fn f64(&self) -> f64 {
        // SAFETY: as above, for the double arm.
        unsafe { self.u.float64 }
    }
}

pub const JS_UNDEFINED: JSValue = JSValue::mkval(JS_TAG_UNDEFINED, 0);
pub const JS_NULL: JSValue = JSValue::mkval(JS_TAG_NULL, 0);
pub const JS_FALSE: JSValue = JSValue::mkval(JS_TAG_BOOL, 0);
pub const JS_TRUE: JSValue = JSValue::mkval(JS_TAG_BOOL, 1);
pub const JS_EXCEPTION: JSValue = JSValue::mkval(JS_TAG_EXCEPTION, 0);
pub const JS_UNINITIALIZED: JSValue = JSValue::mkval(JS_TAG_UNINITIALIZED, 0);

// ---------------------------------------------------------------------------
// Atoms and classes
// ---------------------------------------------------------------------------

pub type JSAtom = u32;
pub const JS_ATOM_NULL: JSAtom = 0;

pub type JSClassID = u32;

// ---------------------------------------------------------------------------
// Flags
// ---------------------------------------------------------------------------

pub const JS_PROP_CONFIGURABLE: c_int = 1 << 0;
pub const JS_PROP_WRITABLE: c_int = 1 << 1;
pub const JS_PROP_ENUMERABLE: c_int = 1 << 2;
pub const JS_PROP_C_W_E: c_int = JS_PROP_CONFIGURABLE | JS_PROP_WRITABLE | JS_PROP_ENUMERABLE;
pub const JS_PROP_LENGTH: c_int = 1 << 3;
pub const JS_PROP_TMASK: c_int = 3 << 4;
pub const JS_PROP_NORMAL: c_int = 0 << 4;
pub const JS_PROP_GETSET: c_int = 1 << 4;
pub const JS_PROP_VARREF: c_int = 2 << 4;
pub const JS_PROP_AUTOINIT: c_int = 3 << 4;

pub const JS_PROP_HAS_SHIFT: c_int = 8;
pub const JS_PROP_HAS_CONFIGURABLE: c_int = 1 << 8;
pub const JS_PROP_HAS_WRITABLE: c_int = 1 << 9;
pub const JS_PROP_HAS_ENUMERABLE: c_int = 1 << 10;
pub const JS_PROP_HAS_GET: c_int = 1 << 11;
pub const JS_PROP_HAS_SET: c_int = 1 << 12;
pub const JS_PROP_HAS_VALUE: c_int = 1 << 13;
pub const JS_PROP_THROW: c_int = 1 << 14;
pub const JS_PROP_THROW_STRICT: c_int = 1 << 15;
pub const JS_PROP_NO_ADD: c_int = 1 << 16;
pub const JS_PROP_NO_EXOTIC: c_int = 1 << 17;
pub const JS_PROP_DEFINE_PROPERTY: c_int = 1 << 18;
pub const JS_PROP_REFLECT_DEFINE_PROPERTY: c_int = 1 << 19;

pub const JS_EVAL_TYPE_GLOBAL: c_int = 0;
pub const JS_EVAL_TYPE_MODULE: c_int = 1;
pub const JS_EVAL_TYPE_DIRECT: c_int = 2;
pub const JS_EVAL_TYPE_INDIRECT: c_int = 3;
pub const JS_EVAL_TYPE_MASK: c_int = 3;
pub const JS_EVAL_FLAG_STRICT: c_int = 1 << 3;
pub const JS_EVAL_FLAG_COMPILE_ONLY: c_int = 1 << 5;
pub const JS_EVAL_FLAG_BACKTRACE_BARRIER: c_int = 1 << 6;
pub const JS_EVAL_FLAG_ASYNC: c_int = 1 << 7;

pub const JS_GPN_STRING_MASK: c_int = 1 << 0;
pub const JS_GPN_SYMBOL_MASK: c_int = 1 << 1;
pub const JS_GPN_PRIVATE_MASK: c_int = 1 << 2;
pub const JS_GPN_ENUM_ONLY: c_int = 1 << 4;
pub const JS_GPN_SET_ENUM: c_int = 1 << 5;

pub const JS_WRITE_OBJ_BYTECODE: c_int = 1 << 0;
pub const JS_WRITE_OBJ_BSWAP: c_int = 1 << 1;
pub const JS_WRITE_OBJ_SAB: c_int = 1 << 2;
pub const JS_WRITE_OBJ_REFERENCE: c_int = 1 << 3;
pub const JS_WRITE_OBJ_STRIP_SOURCE: c_int = 1 << 4;
pub const JS_WRITE_OBJ_STRIP_DEBUG: c_int = 1 << 5;
pub const JS_READ_OBJ_BYTECODE: c_int = 1 << 0;
pub const JS_READ_OBJ_ROM_DATA: c_int = 1 << 1;
pub const JS_READ_OBJ_SAB: c_int = 1 << 2;
pub const JS_READ_OBJ_REFERENCE: c_int = 1 << 3;

/// `JSTypedArrayEnum`.
pub const JS_TYPED_ARRAY_UINT8C: c_int = 0;
pub const JS_TYPED_ARRAY_INT8: c_int = 1;
pub const JS_TYPED_ARRAY_UINT8: c_int = 2;
pub const JS_TYPED_ARRAY_INT16: c_int = 3;
pub const JS_TYPED_ARRAY_UINT16: c_int = 4;
pub const JS_TYPED_ARRAY_INT32: c_int = 5;
pub const JS_TYPED_ARRAY_UINT32: c_int = 6;
pub const JS_TYPED_ARRAY_BIG_INT64: c_int = 7;
pub const JS_TYPED_ARRAY_BIG_UINT64: c_int = 8;
pub const JS_TYPED_ARRAY_FLOAT16: c_int = 9;
pub const JS_TYPED_ARRAY_FLOAT32: c_int = 10;
pub const JS_TYPED_ARRAY_FLOAT64: c_int = 11;

/// `JSPromiseStateEnum`.
pub const JS_PROMISE_PENDING: c_int = 0;
pub const JS_PROMISE_FULFILLED: c_int = 1;
pub const JS_PROMISE_REJECTED: c_int = 2;

// ---------------------------------------------------------------------------
// Callbacks
// ---------------------------------------------------------------------------

pub type JSCFunction = unsafe extern "C" fn(
    ctx: *mut JSContext,
    this_val: JSValue,
    argc: c_int,
    argv: *mut JSValue,
) -> JSValue;

pub type JSCFunctionMagic = unsafe extern "C" fn(
    ctx: *mut JSContext,
    this_val: JSValue,
    argc: c_int,
    argv: *mut JSValue,
    magic: c_int,
) -> JSValue;

pub type JSCFunctionData = unsafe extern "C" fn(
    ctx: *mut JSContext,
    this_val: JSValue,
    argc: c_int,
    argv: *mut JSValue,
    magic: c_int,
    func_data: *mut JSValue,
) -> JSValue;

pub type JSCClosure = unsafe extern "C" fn(
    ctx: *mut JSContext,
    this_val: JSValue,
    argc: c_int,
    argv: *mut JSValue,
    magic: c_int,
    opaque: *mut c_void,
) -> JSValue;

pub type JSGetterFunction = unsafe extern "C" fn(ctx: *mut JSContext, this_val: JSValue) -> JSValue;
pub type JSSetterFunction =
    unsafe extern "C" fn(ctx: *mut JSContext, this_val: JSValue, val: JSValue) -> JSValue;
pub type JSGetterMagicFunction =
    unsafe extern "C" fn(ctx: *mut JSContext, this_val: JSValue, magic: c_int) -> JSValue;
pub type JSSetterMagicFunction = unsafe extern "C" fn(
    ctx: *mut JSContext,
    this_val: JSValue,
    val: JSValue,
    magic: c_int,
) -> JSValue;

pub type JSClassFinalizer = unsafe extern "C" fn(rt: *mut JSRuntime, val: JSValue);
pub type JSClassGCMark =
    unsafe extern "C" fn(rt: *mut JSRuntime, val: JSValue, mark_func: JS_MarkFunc);
pub type JS_MarkFunc = unsafe extern "C" fn(rt: *mut JSRuntime, gp: *mut c_void);
pub type JSClassCall = unsafe extern "C" fn(
    ctx: *mut JSContext,
    func_obj: JSValue,
    this_val: JSValue,
    argc: c_int,
    argv: *mut JSValue,
    flags: c_int,
) -> JSValue;

/// `JSReallocArrayBufferDataFunc`: grows, shrinks or -- with a size of zero --
/// frees the memory behind an external `ArrayBuffer`.
pub type JSReallocArrayBufferDataFunc = unsafe extern "C" fn(
    rt: *mut JSRuntime,
    opaque: *mut c_void,
    ptr: *mut c_void,
    size: usize,
) -> *mut c_void;

pub type JSInterruptHandler =
    unsafe extern "C" fn(rt: *mut JSRuntime, opaque: *mut c_void) -> c_int;
pub type JSJobFunc =
    unsafe extern "C" fn(ctx: *mut JSContext, argc: c_int, argv: *mut JSValue) -> JSValue;
pub type JSModuleNormalizeFunc = unsafe extern "C" fn(
    ctx: *mut JSContext,
    module_base_name: *const c_char,
    module_name: *const c_char,
    opaque: *mut c_void,
) -> *mut c_char;
pub type JSModuleLoaderFunc = unsafe extern "C" fn(
    ctx: *mut JSContext,
    module_name: *const c_char,
    opaque: *mut c_void,
) -> *mut JSModuleDef;
pub type JSModuleInitFunc = unsafe extern "C" fn(ctx: *mut JSContext, m: *mut JSModuleDef) -> c_int;
/// `JSPromiseHookType`.
pub const JS_PROMISE_HOOK_INIT: c_int = 0;
pub const JS_PROMISE_HOOK_BEFORE: c_int = 1;
pub const JS_PROMISE_HOOK_AFTER: c_int = 2;
pub const JS_PROMISE_HOOK_RESOLVE: c_int = 3;

pub type JSPromiseHook = unsafe extern "C" fn(
    ctx: *mut JSContext,
    kind: c_int,
    promise: JSValue,
    parent_promise: JSValue,
    opaque: *mut c_void,
);

pub type JSHostPromiseRejectionTracker = unsafe extern "C" fn(
    ctx: *mut JSContext,
    promise: JSValue,
    reason: JSValue,
    is_handled: bool,
    opaque: *mut c_void,
);

/// `JSClassExoticMethods`. Only `get_own_property` is consulted; the rest are
/// accepted and ignored.
#[repr(C)]
pub struct JSClassExoticMethods {
    pub get_own_property: Option<
        unsafe extern "C" fn(*mut JSContext, *mut JSPropertyDescriptor, JSValue, JSAtom) -> c_int,
    >,
    pub get_own_property_names: Option<*mut c_void>,
    pub delete_property: Option<*mut c_void>,
    pub define_own_property: Option<*mut c_void>,
    pub has_property: Option<*mut c_void>,
    pub get_property: Option<*mut c_void>,
    pub set_property: Option<*mut c_void>,
}

#[repr(C)]
pub struct JSClassDef {
    pub class_name: *const c_char,
    pub finalizer: Option<JSClassFinalizer>,
    pub gc_mark: Option<JSClassGCMark>,
    pub call: Option<JSClassCall>,
    pub exotic: *mut JSClassExoticMethods,
}

#[repr(C)]
pub struct JSMallocFunctions {
    pub js_calloc: Option<*mut c_void>,
    pub js_malloc: Option<*mut c_void>,
    pub js_free: Option<*mut c_void>,
    pub js_realloc: Option<*mut c_void>,
    pub js_malloc_usable_size: Option<*mut c_void>,
}

#[repr(C)]
pub struct JSSharedArrayBufferFunctions {
    pub sab_alloc: Option<*mut c_void>,
    pub sab_free: Option<*mut c_void>,
    pub sab_dup: Option<*mut c_void>,
    pub sab_opaque: *mut c_void,
}

#[repr(C)]
pub struct JSPropertyEnum {
    pub is_enumerable: bool,
    pub atom: JSAtom,
}

#[repr(C)]
pub struct JSPropertyDescriptor {
    pub flags: c_int,
    pub value: JSValue,
    pub getter: JSValue,
    pub setter: JSValue,
}

/// `JSMemoryUsage`. Every field upstream reports, filled in as far as this
/// engine can account for them.
#[repr(C)]
#[derive(Default)]
pub struct JSMemoryUsage {
    pub malloc_size: i64,
    pub malloc_limit: i64,
    pub memory_used_size: i64,
    pub malloc_count: i64,
    pub memory_used_count: i64,
    pub atom_count: i64,
    pub atom_size: i64,
    pub str_count: i64,
    pub str_size: i64,
    pub obj_count: i64,
    pub obj_size: i64,
    pub prop_count: i64,
    pub prop_size: i64,
    pub shape_count: i64,
    pub shape_size: i64,
    pub js_func_count: i64,
    pub js_func_size: i64,
    pub js_func_code_size: i64,
    pub js_func_pc2line_count: i64,
    pub js_func_pc2line_size: i64,
    pub c_func_count: i64,
    pub array_count: i64,
    pub fast_array_count: i64,
    pub fast_array_elements: i64,
    pub binary_object_count: i64,
    pub binary_object_size: i64,
}

/// `JSCFunctionEnum`, which says how to read the union in a list entry.
pub const JS_CFUNC_GENERIC: u8 = 0;
pub const JS_CFUNC_GENERIC_MAGIC: u8 = 1;
pub const JS_CFUNC_CONSTRUCTOR: u8 = 2;
pub const JS_CFUNC_CONSTRUCTOR_MAGIC: u8 = 3;
pub const JS_CFUNC_CONSTRUCTOR_OR_FUNC: u8 = 4;
pub const JS_CFUNC_CONSTRUCTOR_OR_FUNC_MAGIC: u8 = 5;
pub const JS_CFUNC_F_F: u8 = 6;
pub const JS_CFUNC_F_F_F: u8 = 7;
pub const JS_CFUNC_GETTER: u8 = 8;
pub const JS_CFUNC_SETTER: u8 = 9;
pub const JS_CFUNC_GETTER_MAGIC: u8 = 10;
pub const JS_CFUNC_SETTER_MAGIC: u8 = 11;
pub const JS_CFUNC_ITERATOR_NEXT: u8 = 12;

/// The kind of a `JSCFunctionListEntry`.
pub const JS_DEF_CFUNC: u8 = 0;
pub const JS_DEF_CGETSET: u8 = 1;
pub const JS_DEF_CGETSET_MAGIC: u8 = 2;
pub const JS_DEF_PROP_STRING: u8 = 3;
pub const JS_DEF_PROP_INT32: u8 = 4;
pub const JS_DEF_PROP_INT64: u8 = 5;
pub const JS_DEF_PROP_DOUBLE: u8 = 6;
pub const JS_DEF_PROP_UNDEFINED: u8 = 7;
pub const JS_DEF_OBJECT: u8 = 8;
pub const JS_DEF_ALIAS: u8 = 9;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JSCFunctionType {
    /// Every arm of upstream's union is a function pointer or equivalent, so
    /// one pointer-sized field stands in for all of them and each use casts.
    pub generic: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JSCFunctionListEntryFunc {
    pub length: u8,
    pub cproto: u8,
    pub cfunc: JSCFunctionType,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JSCFunctionListEntryGetSet {
    pub get: JSCFunctionType,
    pub set: JSCFunctionType,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JSCFunctionListEntryAlias {
    pub name: *const c_char,
    pub base: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JSCFunctionListEntryPropList {
    pub tab: *const JSCFunctionListEntry,
    pub len: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union JSCFunctionListEntryUnion {
    pub func: JSCFunctionListEntryFunc,
    pub getset: JSCFunctionListEntryGetSet,
    pub alias: JSCFunctionListEntryAlias,
    pub prop_list: JSCFunctionListEntryPropList,
    pub str_: *const c_char,
    pub i32_: i32,
    pub i64_: i64,
    pub f64_: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct JSCFunctionListEntry {
    pub name: *const c_char,
    pub prop_flags: u8,
    pub def_type: u8,
    pub magic: i16,
    pub u: JSCFunctionListEntryUnion,
}

// ---------------------------------------------------------------------------
// Opaque handles
// ---------------------------------------------------------------------------

/// Declared only so the pointer type has a name; the caller never looks inside.
#[repr(C)]
pub struct JSRuntime {
    _private: [u8; 0],
}

#[repr(C)]
pub struct JSContext {
    _private: [u8; 0],
}

#[repr(C)]
pub struct JSModuleDef {
    _private: [u8; 0],
}
