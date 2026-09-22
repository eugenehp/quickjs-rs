//! The parts of the ABI a caller compiled against `quickjs.h` depends on.
//!
//! These check layout and the reference-count contract from the Rust side, so
//! a change that would break a C caller fails here rather than at someone's
//! link step.

#![cfg(feature = "capi")]

use quickjs::types::*;

#[test]
fn jsvalue_has_the_layout_the_header_declares() {
    // `struct JSValue { JSValueUnion u; int64_t tag; }` on every 64-bit
    // target: eight bytes of payload then eight of tag.
    assert_eq!(core::mem::size_of::<JSValue>(), 16);
    assert_eq!(core::mem::align_of::<JSValue>(), 8);
    assert_eq!(core::mem::size_of::<JSValueUnion>(), 8);
    assert_eq!(core::mem::size_of::<JSAtom>(), 4);
    assert_eq!(core::mem::size_of::<JSClassID>(), 4);
}

#[test]
fn the_tag_constants_match_the_header() {
    assert_eq!(JS_TAG_BIG_INT, -9);
    assert_eq!(JS_TAG_SYMBOL, -8);
    assert_eq!(JS_TAG_STRING, -7);
    assert_eq!(JS_TAG_OBJECT, -1);
    assert_eq!(JS_TAG_INT, 0);
    assert_eq!(JS_TAG_BOOL, 1);
    assert_eq!(JS_TAG_NULL, 2);
    assert_eq!(JS_TAG_UNDEFINED, 3);
    assert_eq!(JS_TAG_EXCEPTION, 6);
    assert_eq!(JS_TAG_FLOAT64, 8);
    // Everything from `JS_TAG_FIRST` up to and including `JS_TAG_OBJECT`
    // carries a reference; nothing else does.
    assert!(JSValue::mkptr(JS_TAG_OBJECT, core::ptr::null_mut()).has_ref_count());
    assert!(JSValue::mkptr(JS_TAG_STRING, core::ptr::null_mut()).has_ref_count());
    assert!(!JSValue::mkval(JS_TAG_INT, 0).has_ref_count());
    assert!(!JSValue::mkval(JS_TAG_UNDEFINED, 0).has_ref_count());
    assert!(!JSValue::float64(1.5).has_ref_count());
}

#[test]
fn a_value_survives_a_round_trip_through_c() {
    use quickjs::api_core::*;
    use quickjs::api_obj::*;

    // SAFETY: every pointer here comes from the call above it.
    unsafe {
        let rt = JS_NewRuntime();
        let ctx = JS_NewContext(rt);

        let src = c"({ a: 1, b: 'two' })";
        let name = c"<abi>";
        let v = JS_Eval(ctx, src.as_ptr(), 20, name.as_ptr(), 0);
        assert_eq!(v.tag, JS_TAG_OBJECT);

        // The same object always shows the same pointer, which is what makes
        // `JS_VALUE_GET_PTR` usable for identity.
        let again = JS_DupValue(ctx, v);
        assert_eq!(v.ptr(), again.ptr());
        JS_FreeValue(ctx, again);

        let key = c"a";
        let a = JS_GetPropertyStr(ctx, v, key.as_ptr());
        assert_eq!(a.tag, JS_TAG_INT);
        assert_eq!(a.int32(), 1);
        JS_FreeValue(ctx, a);

        JS_FreeValue(ctx, v);
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
    }
}

#[test]
fn a_format_string_renders_its_arguments() {
    use quickjs::varargs::{format, VaArgs};

    let name = c"needle";
    let words = [name.as_ptr() as u64, 42, 255];
    // SAFETY: the words outlive the cursor, and the format below asks for
    // exactly the three of them.
    let mut args = unsafe { VaArgs::new(core::ptr::null(), 0, words.as_ptr()) };
    assert_eq!(
        format("the %s, %d times, %02x", &mut args),
        "the needle, 42 times, ff"
    );

    // A conversion this does not do is shown rather than swallowed, and does
    // not take an argument with it.
    let words = [7u64];
    let mut args = unsafe { VaArgs::new(core::ptr::null(), 0, words.as_ptr()) };
    assert_eq!(format("%q then %d", &mut args), "%q then 7");

    // Asking past the end answers zero rather than reading on.
    let mut args = unsafe { VaArgs::new(core::ptr::null(), 0, core::ptr::null()) };
    assert_eq!(format("%d and %s", &mut args), "0 and (null)");
    // A bare percent, and one with nothing after it.
    let mut args = unsafe { VaArgs::new(core::ptr::null(), 0, core::ptr::null()) };
    assert_eq!(format("100%% sure%", &mut args), "100% sure%");
}

#[test]
fn a_variadic_error_constructor_formats_its_message() {
    use quickjs::api_core::*;
    use quickjs::api_obj::*;

    // Declared the way upstream's header does, so the call site is a real
    // variadic one -- which is the half of this that Rust cannot write.
    extern "C" {
        fn JS_ThrowTypeError(ctx: *mut JSContext, fmt: *const core::ffi::c_char, ...) -> JSValue;
    }

    // SAFETY: every pointer here comes from the call above it.
    unsafe {
        let rt = JS_NewRuntime();
        let ctx = JS_NewContext(rt);

        let fmt = c"expected %s, got %d";
        let what = c"a string";
        let v = JS_ThrowTypeError(ctx, fmt.as_ptr(), what.as_ptr(), 7);
        assert_eq!(v.tag, JS_TAG_EXCEPTION);

        let e = JS_GetException(ctx);
        let s = JS_ToCStringLen2(ctx, core::ptr::null_mut(), e, false);
        let text = std::ffi::CStr::from_ptr(s).to_string_lossy().into_owned();
        assert_eq!(text, "TypeError: expected a string, got 7");
        JS_FreeCString(ctx, s);

        JS_FreeValue(ctx, e);
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
    }
}

#[test]
fn an_exception_is_reported_through_the_sentinel() {
    use quickjs::api_core::*;
    use quickjs::api_obj::*;

    // SAFETY: as above.
    unsafe {
        let rt = JS_NewRuntime();
        let ctx = JS_NewContext(rt);

        let src = c"throw new TypeError('no')";
        let name = c"<abi>";
        let v = JS_Eval(ctx, src.as_ptr(), 25, name.as_ptr(), 0);
        assert_eq!(v.tag, JS_TAG_EXCEPTION);
        assert!(JS_HasException(ctx));

        let e = JS_GetException(ctx);
        assert!(JS_IsError(e));
        assert!(!JS_HasException(ctx));

        let mut len = 0usize;
        let s = JS_ToCStringLen2(ctx, &mut len, e, false);
        assert!(!s.is_null());
        let text = std::ffi::CStr::from_ptr(s).to_string_lossy().into_owned();
        assert_eq!(text, "TypeError: no");
        JS_FreeCString(ctx, s);

        JS_FreeValue(ctx, e);
        JS_FreeContext(ctx);
        JS_FreeRuntime(rt);
    }
}
