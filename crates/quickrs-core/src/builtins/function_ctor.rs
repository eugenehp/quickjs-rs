//! The `Function` constructor, `DOMException` and `queueMicrotask`.

use crate::context::Context;
use crate::object::{ClassId, DomExceptionData, JsObject, ObjectData, PropFlags};
use crate::string::JsString;
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    install_function_constructor(ctx);
    super::iterator::install(ctx);
    install_dom_exception(ctx);
    install_microtask(ctx);
}

// ---------------------------------------------------------------------------
// Function
// ---------------------------------------------------------------------------

fn install_function_constructor(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .function_prototype
        .clone()
        .expect("installed during bootstrap");
    let ctor = ctx.new_constructor("Function", function_constructor, 1, &proto, 0);
    ctx.intrinsics.function_constructor = Some(ctor.clone());

    // The three derived function constructors. None is a global; each is
    // reached through the `constructor` of a function of its kind.
    for kind in [ASYNC, GENERATOR, ASYNC_GENERATOR] {
        let name = match kind {
            ASYNC => "AsyncFunction",
            GENERATOR => "GeneratorFunction",
            _ => "AsyncGeneratorFunction",
        };
        let kind_proto = ctx.alloc_object(JsObject::new(ClassId::Object, Some(proto.clone())));
        let kind_ctor = ctx.new_native_function(function_constructor, name, 1, kind);
        ctx.set_ctor_kind(&kind_ctor, crate::object::CtorKind::Constructor);
        kind_ctor.borrow_mut().set_proto(Some(ctor.clone()));
        ctx.define_own(
            &kind_ctor,
            PropKey::Str(ctx.names.prototype.clone()),
            crate::object::Property::data(Value::Object(kind_proto.clone()), PropFlags::NONE),
        );
        ctx.define_own(
            &kind_proto,
            PropKey::Str(ctx.names.constructor.clone()),
            crate::object::Property::data(Value::Object(kind_ctor), PropFlags::CONFIGURABLE),
        );
        super::set_to_string_tag(ctx, &kind_proto, name);

        // A generator function's `prototype` is where its instances inherit
        // `next`/`return`/`throw` from.
        match kind {
            GENERATOR => {
                if let Some(p) = ctx.intrinsics.generator_prototype.clone() {
                    ctx.define_own(
                        &kind_proto,
                        PropKey::Str(ctx.names.prototype.clone()),
                        crate::object::Property::data(Value::Object(p), PropFlags::CONFIGURABLE),
                    );
                }
                ctx.intrinsics.generator_function_prototype = Some(kind_proto);
            }
            ASYNC_GENERATOR => {
                if let Some(p) = ctx.intrinsics.async_generator_prototype.clone() {
                    ctx.define_own(
                        &kind_proto,
                        PropKey::Str(ctx.names.prototype.clone()),
                        crate::object::Property::data(Value::Object(p), PropFlags::CONFIGURABLE),
                    );
                }
                ctx.intrinsics.async_generator_function_prototype = Some(kind_proto);
            }
            _ => ctx.intrinsics.async_function_prototype = Some(kind_proto),
        }
    }
}

/// Which flavour of function a constructor builds.
const PLAIN: i32 = 0;
const ASYNC: i32 = 1;
const GENERATOR: i32 = 2;
const ASYNC_GENERATOR: i32 = 3;

/// `new Function(arg0, ..., body)`.
///
/// The arguments and body are assembled into source text and compiled, so the
/// result closes over the global scope only -- not over whatever scope called
/// the constructor.
fn function_constructor(
    ctx: &mut Context,
    _t: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let mut params: Vec<String> = Vec::new();
    for a in args.iter().take(args.len().saturating_sub(1)) {
        params.push(ctx.to_rust_string(a)?);
    }
    let body = match args.last() {
        Some(v) => ctx.to_rust_string(v)?,
        None => String::new(),
    };
    let prefix = match magic {
        ASYNC => "async function",
        GENERATOR => "function*",
        ASYNC_GENERATOR => "async function*",
        _ => "function",
    };
    let source = format!(
        "({prefix} anonymous({}\n) {{\n{body}\n}})",
        params.join(",")
    );
    let _ = PLAIN;
    match ctx.eval(&source)? {
        Value::Object(function) => ctx.finish_fresh_constructor(function),
        other => Ok(other),
    }
}

/// The DOM error names and their legacy numeric codes, in code order. A gap is
/// a code that was retired before it was ever given a name.
const DOM_EXCEPTION_NAMES: [(Option<&str>, &str); 25] = [
    (Some("IndexSizeError"), "INDEX_SIZE_ERR"),
    (None, "DOMSTRING_SIZE_ERR"),
    (Some("HierarchyRequestError"), "HIERARCHY_REQUEST_ERR"),
    (Some("WrongDocumentError"), "WRONG_DOCUMENT_ERR"),
    (Some("InvalidCharacterError"), "INVALID_CHARACTER_ERR"),
    (None, "NO_DATA_ALLOWED_ERR"),
    (
        Some("NoModificationAllowedError"),
        "NO_MODIFICATION_ALLOWED_ERR",
    ),
    (Some("NotFoundError"), "NOT_FOUND_ERR"),
    (Some("NotSupportedError"), "NOT_SUPPORTED_ERR"),
    (Some("InUseAttributeError"), "INUSE_ATTRIBUTE_ERR"),
    (Some("InvalidStateError"), "INVALID_STATE_ERR"),
    (Some("SyntaxError"), "SYNTAX_ERR"),
    (Some("InvalidModificationError"), "INVALID_MODIFICATION_ERR"),
    (Some("NamespaceError"), "NAMESPACE_ERR"),
    (Some("InvalidAccessError"), "INVALID_ACCESS_ERR"),
    (None, "VALIDATION_ERR"),
    (Some("TypeMismatchError"), "TYPE_MISMATCH_ERR"),
    (Some("SecurityError"), "SECURITY_ERR"),
    (Some("NetworkError"), "NETWORK_ERR"),
    (Some("AbortError"), "ABORT_ERR"),
    (Some("URLMismatchError"), "URL_MISMATCH_ERR"),
    (Some("QuotaExceededError"), "QUOTA_EXCEEDED_ERR"),
    (Some("TimeoutError"), "TIMEOUT_ERR"),
    (Some("InvalidNodeTypeError"), "INVALID_NODE_TYPE_ERR"),
    (Some("DataCloneError"), "DATA_CLONE_ERR"),
];

/// Which field a `DOMException` accessor reads.
const DOM_NAME: i32 = 0;
const DOM_MESSAGE: i32 = 1;
const DOM_CODE: i32 = 2;

fn install_dom_exception(ctx: &mut Context) {
    let base = ctx.intrinsics.error_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::DomException, base));
    // Web IDL attributes are enumerable, configurable accessors -- not the data
    // properties an ordinary `Error` carries.
    for (name, magic) in [
        ("name", DOM_NAME),
        ("message", DOM_MESSAGE),
        ("code", DOM_CODE),
    ] {
        let get = ctx.new_native_function(dom_get_field, &format!("get {name}"), 0, magic);
        let key = PropKey::from_string(&ctx.intern(name));
        ctx.define_own(
            &proto,
            key,
            crate::object::Property::accessor(Some(Value::Object(get)), None, PropFlags::C_E),
        );
    }
    super::set_to_string_tag(ctx, &proto, "DOMException");

    let ctor = ctx.new_constructor("DOMException", dom_exception, 0, &proto, 0);
    // The legacy code constants live on both the constructor and the prototype.
    for (i, (_, code_name)) in DOM_EXCEPTION_NAMES.iter().enumerate() {
        let code = Value::Int(i as i32 + 1);
        ctx.define_value(&proto, code_name, code.clone(), PropFlags::ENUMERABLE);
        ctx.define_value(&ctor, code_name, code, PropFlags::ENUMERABLE);
    }
}

fn dom_exception(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let message = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_js_string(v)?,
        _ => JsString::empty(),
    };
    let name = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_js_string(v)?,
        _ => ctx.intern("Error"),
    };
    let proto = ctx
        .global_prototype_of("DOMException")
        .or_else(|| ctx.intrinsics.error_prototype.clone());
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::DomException,
        proto,
        ObjectData::DomException(Box::new(DomExceptionData {
            name: Value::Str(name),
            message: Value::Str(message),
            code: -1,
        })),
    ));
    // `stack` is the only own property a `DOMException` carries.
    ctx.attach_stack_skipping(&obj, 1);
    Ok(Value::Object(obj))
}

fn dom_get_field(ctx: &mut Context, this: &Value, _a: &[Value], magic: i32) -> JsResult<Value> {
    let obj = match this {
        Value::Object(o) => o.clone(),
        _ => return ctx.throw_type("not a DOMException"),
    };
    let field = {
        let b = obj.borrow();
        match &b.data {
            ObjectData::DomException(d) => match magic {
                DOM_NAME => Ok(d.name.clone()),
                DOM_MESSAGE => Ok(d.message.clone()),
                _ => Err(d.code),
            },
            _ => return ctx.throw_type("not a DOMException"),
        }
    };
    let cached = match field {
        Ok(v) => return Ok(v),
        Err(code) => code,
    };
    if cached >= 0 {
        return Ok(Value::Int(cached));
    }
    // The code is derived from the name the first time it is asked for, and an
    // unrecognised name -- including one with an embedded NUL -- maps to zero.
    let name = {
        let b = obj.borrow();
        match &b.data {
            ObjectData::DomException(d) => d.name.clone(),
            _ => Value::Undefined,
        }
    };
    let text = ctx.to_rust_string(&name)?;
    let code = DOM_EXCEPTION_NAMES
        .iter()
        .position(|(n, _)| *n == Some(text.as_str()))
        .map(|i| i as i32 + 1)
        .unwrap_or(0);
    if let ObjectData::DomException(d) = &mut obj.borrow_mut().data {
        d.code = code;
    }
    Ok(Value::Int(code))
}

// ---------------------------------------------------------------------------
// queueMicrotask
// ---------------------------------------------------------------------------

fn install_microtask(ctx: &mut Context) {
    let global = ctx.global();
    ctx.define_method(&global, "queueMicrotask", queue_microtask, 1, 0);
    ctx.define_method(&global, "structuredClone", structured_clone, 1, 0);
}

fn queue_microtask(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let f = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&f) {
        return ctx.throw_type("the microtask callback must be callable");
    }
    ctx.enqueue_job(f, Vec::new());
    Ok(Value::Undefined)
}

/// `structuredClone`, implemented as a deep copy of the plain data types.
fn structured_clone(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    deep_clone(ctx, &v, 0)
}

fn deep_clone(ctx: &mut Context, v: &Value, depth: usize) -> JsResult<Value> {
    if depth > 64 {
        return ctx.throw_range("the structure is too deeply nested to clone");
    }
    let Value::Object(o) = v else {
        return Ok(v.clone());
    };
    if ctx.is_callable(v) {
        return Err(ctx.make_error(
            crate::context::ErrorKind::Type,
            "a function cannot be cloned",
        ));
    }
    if o.borrow().array().is_some() {
        let items = ctx.array_like_to_vec(v)?;
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(deep_clone(ctx, &item, depth + 1)?);
        }
        return Ok(Value::Object(ctx.new_array_from(out)));
    }
    let out = ctx.new_object();
    for k in ctx.own_property_keys(o)? {
        if k.is_symbol() {
            continue;
        }
        let enumerable = ctx
            .get_own_property(o, &k)?
            .is_some_and(|p| p.flags.enumerable());
        if !enumerable {
            continue;
        }
        let item = ctx.get_object_property(o, &k, v)?;
        let cloned = deep_clone(ctx, &item, depth + 1)?;
        ctx.define_own(
            &out,
            k,
            crate::object::Property::data(cloned, PropFlags::C_W_E),
        );
    }
    Ok(Value::Object(out))
}

impl Context {
    /// The `prototype` of a constructor installed on the global object.
    pub(crate) fn global_prototype_of(&mut self, name: &str) -> Option<crate::gc::Gc<JsObject>> {
        let global = self.global();
        let ctor = global
            .borrow()
            .get_own(&PropKey::from_string(&self.intern(name)))
            .and_then(|p| p.as_data().cloned())?;
        let proto = ctor
            .as_object()?
            .borrow()
            .get_own(&PropKey::Str(self.names.prototype.clone()))
            .and_then(|p| p.as_data().cloned())?;
        proto.as_object().cloned()
    }
}
