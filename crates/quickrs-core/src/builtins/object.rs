//! `Object.prototype` and the `Object` constructor.

use crate::context::Context;
use crate::object::PropFlags;
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .object_prototype
        .clone()
        .expect("installed during bootstrap");

    ctx.define_method(&proto, "hasOwnProperty", has_own_property, 1, 0);
    ctx.define_method(&proto, "isPrototypeOf", is_prototype_of, 1, 0);
    ctx.define_method(&proto, "propertyIsEnumerable", property_is_enumerable, 1, 0);
    ctx.define_method(&proto, "toString", to_string, 0, 0);
    ctx.define_method(&proto, "toLocaleString", to_locale_string, 0, 0);
    ctx.define_method(&proto, "valueOf", value_of, 0, 0);

    // The Annex B additions, which are normative optional but universally
    // present and relied on by ordinary code.
    ctx.define_accessor(&proto, "__proto__", Some(get_proto), Some(set_proto));
    ctx.define_method(&proto, "__defineGetter__", define_accessor_b, 2, GETTER);
    ctx.define_method(&proto, "__defineSetter__", define_accessor_b, 2, SETTER);
    ctx.define_method(&proto, "__lookupGetter__", lookup_accessor, 1, GETTER);
    ctx.define_method(&proto, "__lookupSetter__", lookup_accessor, 1, SETTER);
}

/// Which half of an accessor pair the Annex B helpers work on.
const GETTER: i32 = 0;
const SETTER: i32 = 1;

/// `get Object.prototype.__proto__`.
fn get_proto(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let obj = ctx.to_object(this)?;
    Ok(match ctx.get_prototype_of(&obj)? {
        Some(p) => Value::Object(p),
        None => Value::Null,
    })
}

/// `set Object.prototype.__proto__`.
fn set_proto(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    // A primitive receiver is ignored rather than rejected, which is what makes
    // `"".__proto__ = x` silently do nothing.
    if this.is_undefined() || this.is_null() {
        return ctx.throw_type("cannot set the prototype of undefined or null");
    }
    let Value::Object(obj) = this else {
        return Ok(Value::Undefined);
    };
    let proto = match args.first() {
        Some(Value::Object(p)) => Some(p.clone()),
        Some(Value::Null) => None,
        // Anything else is not a prototype, so the assignment is a no-op.
        _ => return Ok(Value::Undefined),
    };
    if !ctx.set_prototype_of(obj, proto)? {
        return ctx.throw_type("the object is not extensible");
    }
    Ok(Value::Undefined)
}

/// `Object.prototype.__defineGetter__` and `__defineSetter__`.
fn define_accessor_b(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let obj = ctx.to_object(this)?;
    let f = args.get(1).cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&f) {
        return ctx.throw_type("the accessor must be callable");
    }
    let key = ctx.to_property_key(args.first().unwrap_or(&Value::Undefined))?;
    let (get, set) = if magic == GETTER {
        (Some(f), None)
    } else {
        (None, Some(f))
    };
    let prop = Property::accessor(get, set, PropFlags::C_E);
    ctx.define_own(&obj, key, prop);
    Ok(Value::Undefined)
}

/// `Object.prototype.__lookupGetter__` and `__lookupSetter__`.
fn lookup_accessor(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let key = ctx.to_property_key(args.first().unwrap_or(&Value::Undefined))?;
    let mut current = Some(ctx.to_object(this)?);
    // The whole chain is searched, which is what distinguishes these from
    // `getOwnPropertyDescriptor`.
    while let Some(obj) = current {
        if let Some(p) = ctx.get_own_property(&obj, &key)? {
            if let crate::object::PropValue::Accessor(a) = &p.value {
                let f = if magic == GETTER { &a.get } else { &a.set };
                return Ok(f.clone().unwrap_or(Value::Undefined));
            }
            return Ok(Value::Undefined);
        }
        current = obj.borrow().proto().cloned();
    }
    Ok(Value::Undefined)
}

/// `Object.prototype.hasOwnProperty`.
fn has_own_property(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let key = ctx.to_property_key(args.first().unwrap_or(&Value::Undefined))?;
    let obj = ctx.to_object(this)?;
    // A dense array element is an own property even though it is not in the
    // property table.
    let has = obj.borrow().has_own(&key);
    Ok(Value::Bool(has))
}

/// `Object.prototype.isPrototypeOf`.
fn is_prototype_of(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let Some(target) = args.first().and_then(|v| v.as_object()).cloned() else {
        return Ok(Value::Bool(false));
    };
    let me = ctx.to_object(this)?;
    let mut current = ctx.get_prototype_of(&target)?;
    while let Some(p) = current {
        if crate::gc::Gc::ptr_eq(&p, &me) {
            return Ok(Value::Bool(true));
        }
        current = ctx.get_prototype_of(&p)?;
    }
    Ok(Value::Bool(false))
}

/// `Object.prototype.propertyIsEnumerable`.
fn property_is_enumerable(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let key = ctx.to_property_key(args.first().unwrap_or(&Value::Undefined))?;
    let obj = ctx.to_object(this)?;
    let prop = obj.borrow().get_own(&key);
    Ok(Value::Bool(
        prop.is_some_and(|p| p.flags.contains(PropFlags::ENUMERABLE)),
    ))
}

/// `Object.prototype.toString`, which produces the `[object X]` tag.
fn to_string(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let tag = match this {
        Value::Undefined | Value::Uninitialized => "Undefined".to_string(),
        Value::Null => "Null".to_string(),
        _ => {
            let obj = ctx.to_object(this)?;
            // An explicit `Symbol.toStringTag` overrides the class tag.
            let sym = ctx
                .well_known
                .get(crate::names::WellKnownSymbol::ToStringTag)
                .clone();
            let custom = ctx.get_property(&Value::Object(obj.clone()), &PropKey::Sym(sym))?;
            if let Value::Str(s) = custom {
                s.to_string_lossy()
            } else {
                let class = obj.borrow().class;
                // A callable object always tags as `Function`.
                if ctx.is_callable(this) {
                    "Function".to_string()
                } else {
                    class.to_string_tag().to_string()
                }
            }
        }
    };
    Ok(Value::Str(ctx.intern(&format!("[object {tag}]"))))
}

/// `Object.prototype.toLocaleString` defers to `toString`.
fn to_locale_string(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let f = ctx.get_property(this, &PropKey::Str(ctx.names.toString.clone()))?;
    if !ctx.is_callable(&f) {
        return ctx.throw_type("toString is not a function");
    }
    ctx.call(f, this.clone(), &[])
}

/// `Object.prototype.valueOf`.
fn value_of(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    Ok(Value::Object(ctx.to_object(this)?))
}

// ---------------------------------------------------------------------------
// The `Object` constructor and its statics
// ---------------------------------------------------------------------------

use crate::gc::Gc;
use crate::object::{JsObject, PropValue, Property};
use crate::value::JsResult as _JsResult;

/// Install `Object` itself. Called after `Object.prototype` is populated.
pub fn install_constructor(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .object_prototype
        .clone()
        .expect("installed during bootstrap");
    let ctor = ctx.new_constructor("Object", object_constructor, 1, &proto, 0);

    ctx.define_method(&ctor, "keys", keys, 1, KEYS);
    ctx.define_method(&ctor, "values", keys, 1, VALUES);
    ctx.define_method(&ctor, "entries", keys, 1, ENTRIES);
    ctx.define_method(&ctor, "assign", assign, 2, 0);
    ctx.define_method(&ctor, "create", create, 2, 0);
    ctx.define_method(&ctor, "defineProperty", define_property, 3, 0);
    ctx.define_method(&ctor, "defineProperties", define_properties, 2, 0);
    ctx.define_method(&ctor, "getOwnPropertyDescriptor", get_own_descriptor, 2, 0);
    ctx.define_method(&ctor, "getOwnPropertyNames", own_property_names, 1, NAMES);
    ctx.define_method(
        &ctor,
        "getOwnPropertySymbols",
        own_property_names,
        1,
        SYMBOLS,
    );
    ctx.define_method(&ctor, "getPrototypeOf", get_prototype_of, 1, 0);
    ctx.define_method(&ctor, "setPrototypeOf", set_prototype_of, 2, 0);
    ctx.define_method(&ctor, "freeze", freeze, 1, FREEZE);
    ctx.define_method(&ctor, "seal", freeze, 1, SEAL);
    ctx.define_method(&ctor, "isFrozen", is_frozen, 1, FREEZE);
    ctx.define_method(&ctor, "isSealed", is_frozen, 1, SEAL);
    ctx.define_method(&ctor, "preventExtensions", prevent_extensions, 1, 0);
    ctx.define_method(&ctor, "isExtensible", is_extensible, 1, 0);
    ctx.define_method(&ctor, "fromEntries", from_entries, 1, 0);
    ctx.define_method(&ctor, "is", object_is, 2, 0);
    ctx.define_method(&ctor, "hasOwn", has_own, 2, 0);
    ctx.define_method(&ctor, "groupBy", group_by, 2, 0);
    ctx.define_method(
        &ctor,
        "getOwnPropertyDescriptors",
        get_own_descriptors,
        1,
        0,
    );

    ctx.intrinsics.object_constructor = Some(ctor);
}

// Magic values selecting between related built-ins.
pub(crate) const KEYS: i32 = 0;
const VALUES: i32 = 1;
const ENTRIES: i32 = 2;
const NAMES: i32 = 0;
const SYMBOLS: i32 = 1;
const FREEZE: i32 = 0;
const SEAL: i32 = 1;

/// `Object(value)` and `new Object(value)`.
fn object_constructor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    if ctx.is_constructing() && !Value::same_value(ctx.new_target(), ctx.callee()) {
        let fresh = ctx.new_object();
        return ctx.finish_fresh_constructor(fresh);
    }
    match args.first() {
        None | Some(Value::Undefined) | Some(Value::Null) => Ok(Value::Object(ctx.new_object())),
        Some(v) => Ok(Value::Object(ctx.to_object(v)?)),
    }
}

/// `Object.keys`, `Object.values` and `Object.entries`, which differ only in
/// what they collect.
pub(crate) fn keys(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let obj = ctx.to_object(&target)?;
    // Plain string data properties already have enumeration order. Preflight
    // before creating pairs, since getters can mutate all following entries.
    {
        let o = obj.borrow();
        if o.class == crate::object::ClassId::Object
            && matches!(o.data, crate::object::ObjectData::None)
            && o.props().iter().all(|(k, p)| {
                !matches!(k, PropKey::Index(_))
                    && (magic == KEYS
                        || k.is_symbol()
                        || !p.flags.enumerable()
                        || matches!(&p.value, PropValue::Value(v) if !v.is_uninitialized()))
            })
        {
            let mut out = Vec::with_capacity(o.props().len());
            for (key, prop) in o.props().iter() {
                if key.is_symbol() || !prop.flags.enumerable() {
                    continue;
                }
                if magic == KEYS {
                    out.push(key.to_value());
                } else if let PropValue::Value(value) = &prop.value {
                    out.push(if magic == VALUES {
                        value.clone()
                    } else {
                        Value::Object(ctx.new_array_from(vec![key.to_value(), value.clone()]))
                    });
                }
            }
            return Ok(Value::Object(ctx.new_array_from(out)));
        }
    }
    let own = ctx.own_property_keys(&obj)?;
    let mut out = Vec::new();
    for k in own {
        // Only enumerable string-keyed properties are reported.
        if k.is_symbol() {
            continue;
        }
        let enumerable = ctx
            .get_own_property(&obj, &k)?
            .is_some_and(|p| p.flags.enumerable());
        if !enumerable {
            continue;
        }
        match magic {
            KEYS => out.push(k.to_value()),
            VALUES => out.push(ctx.get_object_property(&obj, &k, &target)?),
            _ => {
                let v = ctx.get_object_property(&obj, &k, &target)?;
                let pair = ctx.new_array_from(vec![k.to_value(), v]);
                out.push(Value::Object(pair));
            }
        }
    }
    Ok(Value::Object(ctx.new_array_from(out)))
}

/// `Object.assign`.
pub(crate) fn assign(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let to = ctx.to_object(&target)?;
    // `Object.assign` writes rather than defines: a setter on the target runs,
    // and a property it cannot write is an error in strict mode. That is what
    // separates it from the spread in an object literal, which defines.
    let to_value = Value::Object(to.clone());
    for source in args.iter().skip(1) {
        if source.is_nullish() {
            continue;
        }
        let from = ctx.to_object(source)?;
        let keys = ctx.own_property_keys(&from)?;
        if (2..=64).contains(&keys.len()) {
            let mut dst = to.borrow_mut();
            if dst.class == crate::object::ClassId::Object && dst.props().is_empty() {
                dst.reserve_properties(keys.len().next_power_of_two());
            }
        }
        for key in keys {
            // Only the keys are snapshotted. Earlier getters and target setters
            // may replace a descriptor before we reach it.
            let Some(prop) = ctx.get_own_property(&from, &key)? else {
                continue;
            };
            if !prop.flags.enumerable() {
                continue;
            }
            let v = match prop.value {
                crate::object::PropValue::Value(value)
                    if !value.is_uninitialized() && {
                        let o = from.borrow();
                        o.class == crate::object::ClassId::Object
                            && matches!(o.data, crate::object::ObjectData::None)
                    } =>
                {
                    value
                }
                _ => ctx.get_object_property(&from, &key, source)?,
            };
            ctx.set_property(&to_value, &key, v, true)?;
        }
    }
    Ok(Value::Object(to))
}

/// `Object.create`.
pub(crate) fn create(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let proto = match args.first() {
        Some(Value::Object(o)) => Some(o.clone()),
        Some(Value::Null) => None,
        _ => return ctx.throw_type("Object.create expects an object or null"),
    };
    let obj = ctx.alloc_object(JsObject::new(crate::object::ClassId::Object, proto));
    if let Some(props) = args.get(1) {
        if !props.is_undefined() {
            define_all(ctx, &obj, props)?;
        }
    }
    Ok(Value::Object(obj))
}

/// `Object.defineProperty`.
fn define_property(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let Some(Value::Object(obj)) = args.first().cloned() else {
        return ctx.throw_type("Object.defineProperty called on a non-object");
    };
    let key = ctx.to_property_key(args.get(1).unwrap_or(&Value::Undefined))?;
    let desc = args.get(2).cloned().unwrap_or(Value::Undefined);
    let written = read_descriptor(ctx, &desc)?;
    ctx.define_property(&obj, &key, written, true)?;
    Ok(Value::Object(obj))
}

/// `Object.defineProperties`.
fn define_properties(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let Some(Value::Object(obj)) = args.first().cloned() else {
        return ctx.throw_type("Object.defineProperties called on a non-object");
    };
    let props = args.get(1).cloned().unwrap_or(Value::Undefined);
    define_all(ctx, &obj, &props)?;
    Ok(Value::Object(obj))
}

/// Apply every own enumerable descriptor of `props` to `obj`.
fn define_all(ctx: &mut Context, obj: &Gc<JsObject>, props: &Value) -> JsResult<()> {
    let source = ctx.to_object(props)?;
    let names = crate::object::OwnKeyNames {
        length: ctx.names.length.clone(),
    };
    let keys = source.borrow().own_keys(&names);
    for k in keys {
        let enumerable = source
            .borrow()
            .get_own(&k)
            .is_some_and(|p| p.flags.enumerable());
        if !enumerable {
            continue;
        }
        let desc = ctx.get_object_property(&source, &k, props)?;
        let prop = to_property_descriptor(ctx, &desc, obj, &k)?;
        ctx.define_own(obj, k, prop);
    }
    Ok(())
}

/// `ToPropertyDescriptor` for a descriptor with no existing property to merge
/// into, which is what `Reflect.defineProperty` and the proxy traps use.
pub fn descriptor_from_value(ctx: &mut Context, desc: &Value) -> JsResult<Property> {
    let written = read_descriptor(ctx, desc)?;
    Ok(written.to_property(None))
}

/// `ToPropertyDescriptor`: read the fields a descriptor object actually has.
pub fn read_descriptor(
    ctx: &mut Context,
    desc: &Value,
) -> JsResult<crate::object::PropertyDescriptor> {
    let Value::Object(o) = desc else {
        return ctx.throw_type("a property descriptor must be an object");
    };
    let o = o.clone();
    let mut out = crate::object::PropertyDescriptor::default();

    let read = |ctx: &mut Context, name: &str| -> JsResult<Option<Value>> {
        let key = PropKey::from_string(&ctx.intern(name));
        if ctx.has_property(&o, &key)? {
            Ok(Some(ctx.get_property(desc, &key)?))
        } else {
            Ok(None)
        }
    };

    out.enumerable = read(ctx, "enumerable")?.map(|v| v.to_boolean());
    out.configurable = read(ctx, "configurable")?.map(|v| v.to_boolean());
    out.value = read(ctx, "value")?;
    out.writable = read(ctx, "writable")?.map(|v| v.to_boolean());
    out.get = read(ctx, "get")?;
    out.set = read(ctx, "set")?;

    if let Some(g) = &out.get {
        if !g.is_undefined() && !ctx.is_callable(g) {
            return ctx.throw_type("a getter must be callable");
        }
    }
    if let Some(s) = &out.set {
        if !s.is_undefined() && !ctx.is_callable(s) {
            return ctx.throw_type("a setter must be callable");
        }
    }
    if (out.get.is_some() || out.set.is_some()) && (out.value.is_some() || out.writable.is_some()) {
        return ctx
            .throw_type("a property descriptor cannot be both an accessor and a data descriptor");
    }
    Ok(out)
}

/// `FromPropertyDescriptor`: the object form of a property.
pub fn descriptor_to_value(ctx: &mut Context, prop: &Property) -> Value {
    let out = ctx.new_object();
    match &prop.value {
        PropValue::Value(v) => {
            ctx.define_value(&out, "value", v.clone(), PropFlags::C_W_E);
            ctx.define_value(
                &out,
                "writable",
                Value::Bool(prop.flags.writable()),
                PropFlags::C_W_E,
            );
        }
        PropValue::Accessor(a) => {
            ctx.define_value(
                &out,
                "get",
                a.get.clone().unwrap_or(Value::Undefined),
                PropFlags::C_W_E,
            );
            ctx.define_value(
                &out,
                "set",
                a.set.clone().unwrap_or(Value::Undefined),
                PropFlags::C_W_E,
            );
        }
    }
    ctx.define_value(
        &out,
        "enumerable",
        Value::Bool(prop.flags.enumerable()),
        PropFlags::C_W_E,
    );
    ctx.define_value(
        &out,
        "configurable",
        Value::Bool(prop.flags.configurable()),
        PropFlags::C_W_E,
    );
    Value::Object(out)
}

/// `ToPropertyDescriptor`, merged with any existing property so that a partial
/// descriptor leaves the unmentioned attributes alone.
fn to_property_descriptor(
    ctx: &mut Context,
    desc: &Value,
    obj: &Gc<JsObject>,
    key: &PropKey,
) -> JsResult<Property> {
    if !desc.is_object() {
        return ctx.throw_type("a property descriptor must be an object");
    }
    let existing = obj.borrow().get_own(key);

    let has = |ctx: &mut Context, name: &str| -> JsResult<bool> {
        let k = PropKey::from_string(&ctx.intern(name));
        match desc {
            Value::Object(o) => ctx.has_property(o, &k),
            _ => Ok(false),
        }
    };
    let field = |ctx: &mut Context, name: &str| -> JsResult<Value> {
        let k = PropKey::from_string(&ctx.intern(name));
        ctx.get_property(desc, &k)
    };

    let has_get = has(ctx, "get")?;
    let has_set = has(ctx, "set")?;
    let has_value = has(ctx, "value")?;
    let has_writable = has(ctx, "writable")?;

    if (has_get || has_set) && (has_value || has_writable) {
        return ctx
            .throw_type("a property descriptor cannot be both an accessor and a data descriptor");
    }

    // Unspecified attributes default to false for a new property and keep their
    // current value for an existing one.
    let default_flag = |name: &str| -> bool {
        existing
            .as_ref()
            .map(|p| match name {
                "configurable" => p.flags.configurable(),
                "enumerable" => p.flags.enumerable(),
                _ => p.flags.writable(),
            })
            .unwrap_or(false)
    };

    let configurable = if has(ctx, "configurable")? {
        field(ctx, "configurable")?.to_boolean()
    } else {
        default_flag("configurable")
    };
    let enumerable = if has(ctx, "enumerable")? {
        field(ctx, "enumerable")?.to_boolean()
    } else {
        default_flag("enumerable")
    };

    if has_get || has_set {
        let get = if has_get {
            let g = field(ctx, "get")?;
            if !g.is_undefined() && !ctx.is_callable(&g) {
                return ctx.throw_type("a getter must be callable");
            }
            (!g.is_undefined()).then_some(g)
        } else {
            existing.as_ref().and_then(|p| match &p.value {
                PropValue::Accessor(a) => a.get.clone(),
                _ => None,
            })
        };
        let set = if has_set {
            let s = field(ctx, "set")?;
            if !s.is_undefined() && !ctx.is_callable(&s) {
                return ctx.throw_type("a setter must be callable");
            }
            (!s.is_undefined()).then_some(s)
        } else {
            existing.as_ref().and_then(|p| match &p.value {
                PropValue::Accessor(a) => a.set.clone(),
                _ => None,
            })
        };
        return Ok(Property::accessor(
            get,
            set,
            PropFlags::from_parts(configurable, false, enumerable),
        ));
    }

    let writable = if has_writable {
        field(ctx, "writable")?.to_boolean()
    } else {
        default_flag("writable")
    };
    let value = if has_value {
        field(ctx, "value")?
    } else {
        existing
            .as_ref()
            .and_then(|p| p.as_data().cloned())
            .unwrap_or(Value::Undefined)
    };
    Ok(Property::data(
        value,
        PropFlags::from_parts(configurable, writable, enumerable),
    ))
}

/// `Object.getOwnPropertyDescriptor`.
fn get_own_descriptor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let obj = ctx.to_object(&target)?;
    let key = ctx.to_property_key(args.get(1).unwrap_or(&Value::Undefined))?;
    let Some(prop) = ctx.get_own_property(&obj, &key)? else {
        return Ok(Value::Undefined);
    };
    let out = ctx.new_object();
    match &prop.value {
        PropValue::Value(v) => {
            ctx.define_value(&out, "value", v.clone(), PropFlags::C_W_E);
            ctx.define_value(
                &out,
                "writable",
                Value::Bool(prop.flags.writable()),
                PropFlags::C_W_E,
            );
        }
        PropValue::Accessor(a) => {
            ctx.define_value(
                &out,
                "get",
                a.get.clone().unwrap_or(Value::Undefined),
                PropFlags::C_W_E,
            );
            ctx.define_value(
                &out,
                "set",
                a.set.clone().unwrap_or(Value::Undefined),
                PropFlags::C_W_E,
            );
        }
    }
    ctx.define_value(
        &out,
        "enumerable",
        Value::Bool(prop.flags.enumerable()),
        PropFlags::C_W_E,
    );
    ctx.define_value(
        &out,
        "configurable",
        Value::Bool(prop.flags.configurable()),
        PropFlags::C_W_E,
    );
    Ok(Value::Object(out))
}

/// `Object.getOwnPropertyNames` and `Object.getOwnPropertySymbols`.
fn own_property_names(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let obj = ctx.to_object(&target)?;
    let keys = ctx.own_property_keys(&obj)?;
    let out: Vec<Value> = keys
        .into_iter()
        .filter(|k| k.is_symbol() == (magic == SYMBOLS))
        .map(|k| k.to_value())
        .collect();
    Ok(Value::Object(ctx.new_array_from(out)))
}

/// `Object.getPrototypeOf`.
fn get_prototype_of(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let obj = ctx.to_object(&target)?;
    let proto = ctx.get_prototype_of(&obj)?;
    Ok(match proto {
        Some(p) => Value::Object(p),
        None => Value::Null,
    })
}

/// `Object.setPrototypeOf`.
pub(crate) fn set_prototype_of(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    if target.is_nullish() {
        return ctx.throw_type("Object.setPrototypeOf called on null or undefined");
    }
    let proto = match args.get(1) {
        Some(Value::Object(o)) => Some(o.clone()),
        Some(Value::Null) => None,
        _ => return ctx.throw_type("the prototype must be an object or null"),
    };
    if let Value::Object(o) = &target {
        if !ctx.set_prototype_of(o, proto)? {
            return ctx.throw_type("cannot set prototype");
        }
    }
    Ok(target)
}

/// `Object.freeze` and `Object.seal`.
fn freeze(ctx: &mut Context, _this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let Value::Object(obj) = &target else {
        // A primitive is already frozen.
        return Ok(target);
    };
    // Spill dense elements so their attributes can be changed individually.
    spill_dense(ctx, obj);
    if magic == FREEZE {
        if let Some(a) = obj.borrow_mut().array_mut() {
            a.length_writable = false;
        }
    }
    obj.borrow_mut().prevent_extensions();
    let names = crate::object::OwnKeyNames {
        length: ctx.names.length.clone(),
    };
    let keys = obj.borrow().own_keys(&names);
    for k in keys {
        let Some(mut prop) = obj.borrow().get_own(&k) else {
            continue;
        };
        prop.flags = prop.flags.without(PropFlags::CONFIGURABLE);
        if magic == FREEZE && !prop.is_accessor() {
            prop.flags = prop.flags.without(PropFlags::WRITABLE);
            // An argument that can no longer be written has stopped sharing
            // the parameter's cell; `prop` already holds its last value.
            obj.borrow_mut().unmap_argument(&k);
        }
        ctx.define_own(obj, k, prop);
    }
    Ok(target)
}

/// `Object.isFrozen` and `Object.isSealed`.
fn is_frozen(ctx: &mut Context, _this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let Value::Object(obj) = &target else {
        return Ok(Value::Bool(true));
    };
    if obj.borrow().is_extensible() {
        return Ok(Value::Bool(false));
    }
    let names = crate::object::OwnKeyNames {
        length: ctx.names.length.clone(),
    };
    let keys = obj.borrow().own_keys(&names);
    for k in keys {
        let Some(prop) = obj.borrow().get_own(&k) else {
            continue;
        };
        if prop.flags.configurable() {
            return Ok(Value::Bool(false));
        }
        if magic == FREEZE && !prop.is_accessor() && prop.flags.writable() {
            return Ok(Value::Bool(false));
        }
    }
    Ok(Value::Bool(true))
}

/// Move a dense array's elements into the property table so that individual
/// attributes can be set on them.
fn spill_dense(ctx: &mut Context, obj: &Gc<JsObject>) {
    let spill = {
        let mut b = obj.borrow_mut();
        match b.array_mut() {
            Some(a) if a.dense => {
                a.dense = false;
                Some(core::mem::take(&mut a.elements))
            }
            _ => None,
        }
    };
    if let Some(values) = spill {
        for (i, v) in values.into_iter().enumerate() {
            ctx.define_own(
                obj,
                PropKey::Index(i as u32),
                Property::data(v, PropFlags::C_W_E),
            );
        }
    }
}

/// `Object.preventExtensions`.
fn prevent_extensions(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    if let Value::Object(o) = &target {
        // A refusal is a TypeError here; `Reflect.preventExtensions` is the
        // form that reports it as `false`.
        if !ctx.prevent_extensions(o)? {
            return ctx.throw_type("the object cannot be made non-extensible");
        }
    }
    Ok(target)
}

/// `Object.isExtensible`.
fn is_extensible(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    Ok(Value::Bool(match args.first() {
        Some(Value::Object(o)) => ctx.is_extensible(o)?,
        _ => false,
    }))
}

/// `Object.fromEntries`.
fn from_entries(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let iterable = args.first().cloned().unwrap_or(Value::Undefined);
    use crate::builtins::iterator;
    let out = ctx.new_object();
    // Plain dense pairs with primitive keys cannot run JS between steps.
    // Validate all pairs before using the borrow-only traversal.
    if let Value::Object(source) = &iterable {
        let src = source.borrow();
        if let Some(rows) = src
            .array()
            .filter(|a| a.dense && a.elements.len() == a.length as usize)
        {
            if rows.elements.len() < 256
                && crate::builtins::array::standard_iteration(ctx, &src)
                && rows.elements.iter().all(|entry| {
                    let Some(pair) = entry.as_object() else {
                        return false;
                    };
                    pair.borrow().array().is_some_and(|a| {
                        a.dense && a.elements.len() >= 2 && !a.elements[0].is_object()
                    })
                })
            {
                out.borrow_mut().reserve_properties(rows.elements.len());
                for entry in &rows.elements {
                    let pair = entry.as_object().unwrap().borrow();
                    let items = &pair.array().unwrap().elements;
                    let key = ctx.to_property_key(&items[0])?;
                    ctx.define_own(
                        &out,
                        key,
                        Property::data(items[1].clone(), PropFlags::C_W_E),
                    );
                }
                return Ok(Value::Object(out));
            }
        }
    }
    let symbol = ctx
        .well_known
        .get(crate::names::WellKnownSymbol::Iterator)
        .clone();
    let method = ctx.get_property(&iterable, &PropKey::Sym(symbol))?;
    let it = ctx.call(method, iterable, &[])?;
    if !it.is_object() {
        return ctx.throw_type("iterator must be an object");
    }
    let record = iterator::get_iterator_direct(ctx, it)?;
    while let Some(entry) = iterator::step(ctx, &record)? {
        // Only an abrupt completion while processing a yielded entry closes
        // the iterator. An exception raised by next() itself does not.
        let result = (|| {
            if !entry.is_object() {
                return ctx.throw_type("iterator value must be an entry object");
            }
            let k = ctx.get_property(&entry, &PropKey::Index(0))?;
            let v = ctx.get_property(&entry, &PropKey::Index(1))?;
            let key = ctx.to_property_key(&k)?;
            ctx.define_own(&out, key, Property::data(v, PropFlags::C_W_E));
            Ok(())
        })();
        if let Err(e) = result {
            iterator::close(ctx, &record.iterator, true)?;
            return Err(e);
        }
    }
    Ok(Value::Object(out))
}

/// `Object.is`.
fn object_is(_ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let a = args.first().cloned().unwrap_or(Value::Undefined);
    let b = args.get(1).cloned().unwrap_or(Value::Undefined);
    Ok(Value::Bool(Value::same_value(&a, &b)))
}

/// `Object.hasOwn`, the static form of `hasOwnProperty`.
fn has_own(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let obj = ctx.to_object(&target)?;
    let key = ctx.to_property_key(args.get(1).unwrap_or(&Value::Undefined))?;
    Ok(Value::Bool(ctx.get_own_property(&obj, &key)?.is_some()))
}

/// `Object.getOwnPropertyDescriptors`.
fn get_own_descriptors(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let obj = ctx.to_object(&target)?;
    let out = ctx.new_object();
    for k in ctx.own_property_keys(&obj)? {
        if let Some(p) = ctx.get_own_property(&obj, &k)? {
            let d = descriptor_to_value(ctx, &p);
            ctx.define_own(&out, k, Property::data(d, PropFlags::C_W_E));
        }
    }
    Ok(Value::Object(out))
}

/// `Object.groupBy`, which collects items into an object keyed by the callback's
/// result.
fn group_by(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let items = ctx.iterate_to_vec(args.first().unwrap_or(&Value::Undefined))?;
    let callback = args.get(1).cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the callback must be callable");
    }
    // The result has a null prototype, so a group named `toString` is not
    // confused with the inherited method.
    let out = ctx.new_object();
    out.borrow_mut().set_proto(None);
    for (i, item) in items.into_iter().enumerate() {
        let k = ctx.call(
            callback.clone(),
            Value::Undefined,
            &[item.clone(), Value::number(i as f64)],
        )?;
        let key = ctx.to_property_key(&k)?;
        let existing = ctx.get_object_property(&out, &key, &Value::Object(out.clone()))?;
        let arr = match existing {
            Value::Object(a) if a.borrow().array().is_some() => a,
            _ => {
                let a = ctx.new_array();
                ctx.define_own(
                    &out,
                    key.clone(),
                    Property::data(Value::Object(a.clone()), PropFlags::C_W_E),
                );
                a
            }
        };
        let mut b = arr.borrow_mut();
        if let Some(data) = b.array_mut() {
            data.elements.push(item);
            data.length = data.elements.len() as u32;
        }
    }
    Ok(Value::Object(out))
}

/// Keeps the alias used by the descriptor helpers referenced.
type _Unused = _JsResult<()>;

impl Context {
    /// Rebuild a primitive wrapper object of the given class.
    pub fn new_primitive_wrapper(&mut self, class: u8, inner: Value) -> Result<Value, String> {
        let (class, proto) = match class {
            c if c == crate::object::ClassId::Number as u8 => (
                crate::object::ClassId::Number,
                self.intrinsics.number_prototype.clone(),
            ),
            c if c == crate::object::ClassId::String as u8 => (
                crate::object::ClassId::String,
                self.intrinsics.string_prototype.clone(),
            ),
            c if c == crate::object::ClassId::Boolean as u8 => (
                crate::object::ClassId::Boolean,
                self.intrinsics.boolean_prototype.clone(),
            ),
            c if c == crate::object::ClassId::Symbol as u8 => (
                crate::object::ClassId::Symbol,
                self.intrinsics.symbol_prototype.clone(),
            ),
            c if c == crate::object::ClassId::BigInt as u8 => (
                crate::object::ClassId::BigInt,
                self.intrinsics.bigint_prototype.clone(),
            ),
            _ => return Err("invalid wrapper class".to_string()),
        };
        let obj = self.alloc_object(JsObject::with_data(
            class,
            proto,
            crate::object::ObjectData::Primitive(inner),
        ));
        Ok(Value::Object(obj))
    }
}
