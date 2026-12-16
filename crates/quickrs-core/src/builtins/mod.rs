//! The standard library.
//!
//! [`install`] builds a realm's intrinsics in dependency order. The ordering is
//! load-bearing: `Object.prototype` has to exist before anything can inherit
//! from it, and `Function.prototype` before any function object can be created,
//! so those two are allocated with a null prototype and linked up afterwards.

use crate::context::{Context, ErrorKind};
use crate::gc::Gc;
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, PropFlags, Property};
use crate::string::JsString;
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub mod array;
pub mod base64;
pub mod callsite;
pub mod collections;
pub mod date;
pub mod dispose;
pub mod error;
pub mod function;
pub mod function_ctor;
pub mod global;
pub mod iterator;
pub mod json;
pub mod misc;
pub mod number;
pub mod object;
pub mod promise;
pub mod proxy;
pub mod regexp;
pub mod string;
pub mod symbol;
pub mod typedarray;

/// Give a constructor the `Symbol.species` getter that returns it unchanged,
/// which is what every built-in that derives a new object consults.
pub(crate) fn install_species(ctx: &mut Context, ctor: &Gc<JsObject>) {
    let f = ctx.new_native_function(species_self, "get [Symbol.species]", 0, 0);
    let sym = ctx.well_known.get(WellKnownSymbol::Species).clone();
    ctx.define_own(
        ctor,
        PropKey::Sym(sym),
        Property::accessor(Some(Value::Object(f)), None, PropFlags::CONFIGURABLE),
    );
}

/// `SpeciesConstructor(O, default)`: which constructor a derived object uses.
pub(crate) fn species_constructor(
    ctx: &mut Context,
    obj: &Value,
    default: Value,
) -> JsResult<Value> {
    let c = ctx.get_property(obj, &PropKey::Str(ctx.names.constructor.clone()))?;
    if c.is_undefined() {
        return Ok(default);
    }
    if !c.is_object() {
        return ctx.throw_type("'constructor' is not an object");
    }
    let sym = ctx.well_known.get(WellKnownSymbol::Species).clone();
    let s = ctx.get_property(&c, &PropKey::Sym(sym))?;
    if s.is_undefined() || s.is_null() {
        return Ok(default);
    }
    if !ctx.is_constructor(&s) {
        return ctx.throw_type("Symbol.species is not a constructor");
    }
    Ok(s)
}

pub(crate) fn species_self(
    _ctx: &mut Context,
    this: &Value,
    _a: &[Value],
    _m: i32,
) -> JsResult<Value> {
    Ok(this.clone())
}

/// Build every intrinsic of a fresh realm.
pub fn install(ctx: &mut Context) {
    install_roots(ctx);
    install_base_objects(ctx);
}

/// Build the prototype roots, the error prototypes and the global object.
///
/// This is all a raw realm has: enough to make an object, call a function and
/// throw an error, but nothing a script can name. An embedder that wants a
/// bare realm starts here and adds what it wants on top.
pub fn install_roots(ctx: &mut Context) {
    // `Object.prototype` is the root of the chain, so it is the one object with
    // a null prototype.
    let object_prototype = ctx.alloc_object(JsObject::new(ClassId::Object, None));
    ctx.intrinsics.object_prototype = Some(object_prototype.clone());

    // `Function.prototype` is itself callable and inherits from
    // `Object.prototype`.
    let function_prototype = ctx.alloc_object(JsObject::with_data(
        ClassId::CFunction,
        Some(object_prototype.clone()),
        crate::object::ObjectData::Function(crate::object::FunctionData::Native {
            func: empty_function,
            magic: 0,
            ctor: crate::object::CtorKind::None,
        }),
    ));
    ctx.intrinsics.function_prototype = Some(function_prototype.clone());

    // With both roots in place, ordinary prototype objects can be made.
    let array_prototype = new_prototype(ctx, ClassId::Array);
    ctx.intrinsics.array_prototype = Some(array_prototype);
    ctx.intrinsics.string_prototype = Some(new_prototype(ctx, ClassId::Object));
    ctx.intrinsics.number_prototype = Some(new_prototype(ctx, ClassId::Object));
    ctx.intrinsics.boolean_prototype = Some(new_prototype(ctx, ClassId::Object));
    ctx.intrinsics.symbol_prototype = Some(new_prototype(ctx, ClassId::Object));
    ctx.intrinsics.bigint_prototype = Some(new_prototype(ctx, ClassId::Object));
    ctx.intrinsics.iterator_prototype = Some(new_prototype(ctx, ClassId::Object));

    install_errors(ctx);

    // The global object itself, still without a single property.
    let global = ctx.new_object();
    ctx.set_global(global.clone());
}

/// Add the constructors, the prototype methods and the global bindings: every
/// intrinsic a full realm has.
pub fn install_base_objects(ctx: &mut Context) {
    let global = ctx.global();

    object::install(ctx);
    function::install(ctx);
    object::install_constructor(ctx);
    array::install(ctx);
    string::install(ctx);

    symbol::install(ctx);
    callsite::install(ctx);
    error::install(ctx);
    json::install(ctx);
    collections::install(ctx);
    crate::generator::install(ctx);
    promise::install(ctx);
    regexp::install(ctx);
    date::install(ctx);
    typedarray::install(ctx);
    proxy::install(ctx);
    misc::install(ctx);
    crate::async_generator::install(ctx);
    dispose::install(ctx);
    base64::install(ctx);
    function_ctor::install(ctx);
    global::install(ctx);
    number::install(ctx);

    // `globalThis` refers to the global object and is writable and
    // configurable but not enumerable.
    ctx.define_value(
        &global,
        "globalThis",
        Value::Object(global.clone()),
        PropFlags::C_W,
    );

    install_self_hosted(ctx);
}

/// The few built-ins that are simpler to express in JavaScript than in Rust.
///
/// They are compiled once, at realm construction, against the intrinsics as
/// they stand now -- so replacing a global afterwards cannot redirect them.
fn install_self_hosted(ctx: &mut Context) {
    // `Array.fromAsync` is an async function in all but name: it awaits each
    // element and each mapped result, in the order the specification lays out.
    const FROM_ASYNC: &str = r#"
(function (ArrayCtor, asyncIterator, iterator, TypeErrorCtor) {
    return async function fromAsync(source, mapper, thisArg) {
        if (mapper !== undefined && typeof mapper !== "function")
            throw new TypeErrorCtor("the mapping function must be callable");
        if (source === undefined || source === null)
            throw new TypeErrorCtor("the source is not iterable");
        const out = [];
        let i = 0;
        const method = source[asyncIterator] ?? source[iterator];
        if (method !== undefined && method !== null) {
            for await (const v of source) {
                out[i] = mapper === undefined
                    ? v
                    : await mapper.call(thisArg, v, i);
                i += 1;
            }
        } else {
            const length = Math.trunc(Number(source.length)) || 0;
            for (; i < length; i += 1) {
                const v = await source[i];
                out[i] = mapper === undefined
                    ? v
                    : await mapper.call(thisArg, v, i);
            }
        }
        out.length = i;
        return out;
    };
})
"#;
    let Ok(factory) = ctx.eval(FROM_ASYNC) else {
        return;
    };
    let array_ctor = ctx.intrinsics.array_constructor.clone();
    let type_error = ctx
        .intrinsics
        .error_constructors
        .get(ErrorKind::Type as usize + 1)
        .cloned();
    let (Some(array_ctor), Some(type_error)) = (array_ctor, type_error) else {
        return;
    };
    let args = [
        Value::Object(array_ctor.clone()),
        Value::Sym(ctx.well_known.get(WellKnownSymbol::AsyncIterator).clone()),
        Value::Sym(ctx.well_known.get(WellKnownSymbol::Iterator).clone()),
        Value::Object(type_error),
    ];
    let Ok(f) = ctx.call(factory, Value::Undefined, &args) else {
        return;
    };
    if let Value::Object(f) = &f {
        // `length` counts only the source argument, as the specification says.
        ctx.define_own(
            f,
            PropKey::Str(ctx.names.length.clone()),
            Property::data(Value::Int(1), PropFlags::CONFIGURABLE),
        );
    }
    ctx.define_own(
        &array_ctor,
        PropKey::from_string(&ctx.intern("fromAsync")),
        Property::data(f, PropFlags::C_W),
    );
}

/// A prototype object inheriting from `Object.prototype`.
fn new_prototype(ctx: &mut Context, class: ClassId) -> Gc<JsObject> {
    let proto = ctx.intrinsics.object_prototype.clone();
    match class {
        ClassId::Array => ctx.alloc_object(JsObject::with_data(
            ClassId::Array,
            proto,
            crate::object::ObjectData::Array(crate::object::ArrayData::new()),
        )),
        _ => ctx.alloc_object(JsObject::new(class, proto)),
    }
}

/// `Function.prototype` is callable and returns `undefined`.
fn empty_function(
    _ctx: &mut Context,
    _this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    Ok(Value::Undefined)
}

/// Build `Error.prototype` and the seven native error prototypes.
fn install_errors(ctx: &mut Context) {
    let error_prototype = new_prototype(ctx, ClassId::Error);
    ctx.define_value(
        &error_prototype,
        "name",
        Value::Str(ctx.intern("Error")),
        PropFlags::C_W,
    );
    ctx.define_value(
        &error_prototype,
        "message",
        Value::Str(JsString::empty()),
        PropFlags::C_W,
    );
    ctx.define_method(&error_prototype, "toString", error_to_string, 0, 0);
    ctx.intrinsics.error_prototype = Some(error_prototype.clone());

    for kind in ErrorKind::all() {
        let proto = ctx.alloc_object(JsObject::new(ClassId::Error, Some(error_prototype.clone())));
        let name = ctx.intern(kind.name());
        ctx.define_value(&proto, "name", Value::Str(name), PropFlags::C_W);
        ctx.define_value(
            &proto,
            "message",
            Value::Str(JsString::empty()),
            PropFlags::C_W,
        );
        ctx.intrinsics.native_error_prototypes.push(proto);
    }
}

/// `Error.prototype.toString`.
fn error_to_string(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if !this.is_object() {
        return ctx.throw_type("Error.prototype.toString called on a non-object");
    }
    let name = ctx.get_property(this, &PropKey::Str(ctx.names.name.clone()))?;
    let name = if name.is_undefined() {
        ctx.intern("Error")
    } else {
        ctx.to_js_string(&name)?
    };
    let message = ctx.get_property(this, &PropKey::Str(ctx.names.message.clone()))?;
    let message = if message.is_undefined() {
        JsString::empty()
    } else {
        ctx.to_js_string(&message)?
    };

    let text = if message.is_empty() {
        name.to_string_lossy()
    } else if name.is_empty() {
        message.to_string_lossy()
    } else {
        format!("{}: {}", name.to_string_lossy(), message.to_string_lossy())
    };
    Ok(Value::Str(ctx.intern(&text)))
}

/// Attach a `Symbol.toStringTag` with the attributes built-ins use: neither
/// writable nor enumerable, but configurable.
pub fn set_to_string_tag(ctx: &mut Context, obj: &Gc<JsObject>, tag: &str) {
    let value = Value::Str(ctx.intern(tag));
    let key = PropKey::Sym(ctx.well_known.get(WellKnownSymbol::ToStringTag).clone());
    ctx.define_own(obj, key, Property::data(value, PropFlags::CONFIGURABLE));
}
