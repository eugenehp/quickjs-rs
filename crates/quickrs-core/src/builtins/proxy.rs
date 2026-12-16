//! `Proxy` and `Reflect`.
//!
//! A proxy intercepts the object internal methods, so every one of them has to
//! check for a proxy before doing its ordinary work. Those checks live in
//! [`crate::ops`]; this module holds the trap dispatch and the invariant checks
//! that stop a handler from reporting something the target contradicts.

use crate::context::Context;
use crate::gc::Gc;
use crate::object::{
    ClassId, CtorKind, FunctionData, JsObject, ObjectData, PropFlags, PropValue, Property,
};
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    install_proxy(ctx);
    install_reflect(ctx);
}

fn install_proxy(ctx: &mut Context) {
    // `Proxy` has no prototype property and no instances of its own: a proxy
    // object's prototype is whatever its target reports.
    let proto = ctx.new_object();
    let ctor = ctx.new_constructor("Proxy", constructor, 2, &proto, 0);
    // Remove the `prototype` link, which `Proxy` does not have.
    let key = PropKey::from_string(&ctx.intern("prototype"));
    ctor.borrow_mut().props_mut().remove(&key);
    ctx.define_method(&ctor, "revocable", revocable, 2, 0);
}

fn constructor(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("Proxy requires 'new'");
    }
    let (target, handler) = check_arguments(ctx, args)?;
    Ok(Value::Object(ctx.new_proxy(target, handler)))
}

fn check_arguments(ctx: &mut Context, args: &[Value]) -> JsResult<(Gc<JsObject>, Gc<JsObject>)> {
    let (Some(Value::Object(target)), Some(Value::Object(handler))) = (args.first(), args.get(1))
    else {
        return ctx.throw_type("Proxy expects two objects");
    };
    Ok((target.clone(), handler.clone()))
}

/// `Proxy.revocable`.
fn revocable(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (target, handler) = check_arguments(ctx, args)?;
    let proxy = ctx.new_proxy(target, handler);
    let revoke = ctx.new_native_function(do_revoke, "", 0, 0);
    ctx.define_value(
        &revoke,
        "__proxy",
        Value::Object(proxy.clone()),
        PropFlags::NONE,
    );
    let out = ctx.new_object();
    ctx.define_value(&out, "proxy", Value::Object(proxy), PropFlags::C_W_E);
    ctx.define_value(&out, "revoke", Value::Object(revoke), PropFlags::C_W_E);
    Ok(Value::Object(out))
}

fn do_revoke(ctx: &mut Context, _this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let p = ctx.callee_slot("__proxy")?;
    if let Value::Object(p) = p {
        // Revoking clears both links, which makes every later operation throw.
        p.borrow_mut().data = ObjectData::Proxy(None);
    }
    Ok(Value::Undefined)
}

impl Context {
    pub fn new_proxy(&mut self, target: Gc<JsObject>, handler: Gc<JsObject>) -> Gc<JsObject> {
        // A proxy whose target is callable is itself callable; that is
        // decided by looking through to the target when it is asked, rather
        // than by the class, so there is one proxy class for both.
        self.alloc_object(JsObject::with_data(
            ClassId::Proxy,
            None,
            ObjectData::Proxy(Some((target, handler))),
        ))
    }

    /// The target and handler of a proxy, or an error when it is revoked.
    pub fn proxy_parts(&mut self, obj: &Gc<JsObject>) -> JsResult<(Gc<JsObject>, Gc<JsObject>)> {
        match &obj.borrow().data {
            ObjectData::Proxy(Some((t, h))) => Ok((t.clone(), h.clone())),
            ObjectData::Proxy(None) => {
                self.throw_type("cannot perform this operation on a revoked proxy")
            }
            _ => self.throw_type("not a proxy"),
        }
    }

    /// True when `v` is a proxy object.
    pub fn is_proxy(v: &Value) -> bool {
        matches!(v, Value::Object(o) if matches!(o.borrow().data, ObjectData::Proxy(_)))
    }

    /// Look up a trap on the handler, returning `None` when it is absent and the
    /// operation should fall through to the target.
    pub fn proxy_trap(&mut self, handler: &Gc<JsObject>, name: &str) -> JsResult<Option<Value>> {
        let key = match name {
            "get" => PropKey::Str(self.names.get.clone()),
            "set" => PropKey::Str(self.names.set.clone()),
            _ => PropKey::from_string(&self.intern(name)),
        };
        // A handler can be a proxy or have an inherited/accessor trap.
        // Only the current own data descriptor of a plain handler is pure.
        let direct = {
            let obj = handler.borrow();
            if matches!((&obj.class, &obj.data), (ClassId::Object, ObjectData::None)) {
                obj.own_value(&key, &self.names.length).cloned()
            } else {
                None
            }
        };
        let f = match direct {
            Some(value) => value,
            None => self.get_object_property(handler, &key, &Value::Object(handler.clone()))?,
        };
        if f.is_nullish() {
            return Ok(None);
        }
        if !self.is_callable(&f) {
            return self.throw_type(&format!("the '{name}' trap is not callable"));
        }
        Ok(Some(f))
    }

    // ---- the traps ---------------------------------------------------------

    pub fn proxy_get(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        receiver: &Value,
    ) -> JsResult<Value> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "get")? else {
            return self.get_object_property(&target, key, receiver);
        };
        let result = self.call(
            trap,
            Value::Object(handler),
            &[
                Value::Object(target.clone()),
                key.to_value(),
                receiver.clone(),
            ],
        )?;
        // A non-configurable, non-writable data property on the target may not
        // be reported as a different value.
        // Read the descriptor *after* the trap. Plain targets do not
        // require cloning a data value just to test its attributes.
        let object = target.borrow();
        let fallback;
        let descriptor =
            if object.class == ClassId::Object && matches!(object.data, ObjectData::None) {
                object.props().get(key)
            } else {
                fallback = object.get_own(key);
                fallback.as_ref()
            };
        if let Some(p) = descriptor {
            if !p.flags.configurable() {
                if matches!(&p.value, PropValue::Accessor(pair) if pair.get.is_none())
                    && !result.is_undefined()
                {
                    return self.throw_type("the 'get' trap cannot supply a missing getter");
                }
                if let PropValue::Value(expected) = &p.value {
                    if !p.flags.writable() && !Value::same_value(expected, &result) {
                        return self
                            .throw_type("the 'get' trap contradicts a non-configurable property");
                    }
                }
            }
        }
        Ok(result)
    }

    pub fn proxy_set(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        value: Value,
        receiver: &Value,
        throw_on_failure: bool,
    ) -> JsResult<()> {
        self.proxy_set_status(obj, key, value, receiver, throw_on_failure)
            .map(|_| ())
    }

    pub(crate) fn proxy_set_status(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        value: Value,
        receiver: &Value,
        throw_on_failure: bool,
    ) -> JsResult<bool> {
        let mut current = obj.clone();
        let (target, handler, trap) = loop {
            let (target, handler) = self.proxy_parts(&current)?;
            if let Some(trap) = self.proxy_trap(&handler, "set")? {
                break (target, handler, trap);
            }
            if !matches!(target.borrow().data, ObjectData::Proxy(_)) {
                return self.set_property_status(
                    &Value::Object(target),
                    key,
                    value,
                    receiver,
                    throw_on_failure,
                );
            }
            current = target;
        };
        let ok = self.call(
            trap,
            Value::Object(handler),
            &[
                Value::Object(target.clone()),
                key.to_value(),
                value.clone(),
                receiver.clone(),
            ],
        )?;
        if !ok.to_boolean() && throw_on_failure {
            let k = self.key_text(key);
            return self.throw_type(&format!("the 'set' trap rejected '{k}'"));
        }
        if !ok.to_boolean() {
            return Ok(false);
        }
        // The trap may itself have changed the target's descriptor.
        // Invariant violations throw even for a non-strict assignment.
        if let Some(prop) = self.get_own_property(&target, key)? {
            if !prop.flags.configurable() {
                match prop.value {
                    PropValue::Value(actual)
                        if !prop.flags.writable() && !Value::same_value(&value, &actual) =>
                    {
                        return self.throw_type("the 'set' trap changed a fixed property");
                    }
                    PropValue::Accessor(pair) if pair.set.is_none() => {
                        return self.throw_type("the 'set' trap cannot supply a missing setter");
                    }
                    _ => {}
                }
            }
        }
        Ok(true)
    }

    pub fn proxy_has(&mut self, obj: &Gc<JsObject>, key: &PropKey) -> JsResult<bool> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "has")? else {
            return self.has_property(&target, key);
        };
        let r = self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target.clone()), key.to_value()],
        )?;
        let reported = r.to_boolean();
        // A non-configurable property cannot be hidden, and neither can any
        // property of a target that is not extensible.
        if !reported {
            // The target may itself be a proxy, so its own property is read
            // through `[[GetOwnProperty]]` rather than off its table.
            let existing = self.get_own_property(&target, key)?;
            if let Some(p) = &existing {
                if !p.flags.configurable() {
                    return self.throw_type("the 'has' trap hid a non-configurable property");
                }
            }
            if existing.is_some() {
                let extensible = self.is_extensible(&target)?;
                if !extensible {
                    return self
                        .throw_type("the 'has' trap hid a property of a non-extensible target");
                }
            }
        }
        Ok(reported)
    }

    pub fn proxy_delete(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        throw_on_failure: bool,
    ) -> JsResult<bool> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "deleteProperty")? else {
            return self.delete_property(&target, key, throw_on_failure);
        };
        let r = self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target.clone()), key.to_value()],
        )?;
        let ok = r.to_boolean();
        if ok {
            if let Some(p) = target.borrow().get_own(key) {
                if !p.flags.configurable() {
                    return self.throw_type(
                        "the 'deleteProperty' trap removed a non-configurable property",
                    );
                }
            }
        } else if throw_on_failure {
            let k = self.key_text(key);
            return self.throw_type(&format!("the 'deleteProperty' trap rejected '{k}'"));
        }
        Ok(ok)
    }

    pub fn proxy_own_keys(&mut self, obj: &Gc<JsObject>) -> JsResult<Vec<PropKey>> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "ownKeys")? else {
            self.enter_call()?;
            let keys = self.own_property_keys(&target);
            self.leave_call();
            return keys;
        };
        let r = self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target.clone())],
        )?;
        // The result goes through CreateListFromArrayLike, which takes an
        // object and nothing else -- not even a string.
        if !r.is_object() {
            return self.throw_type("the 'ownKeys' trap did not return an object");
        }
        // Each element is read and validated in turn, so a list claiming four
        // billion entries fails on the first bad one instead of being
        // materialised.
        let len = self.length_of(&r)?;
        let mut out: Vec<PropKey> = Vec::new();
        for i in 0..len {
            let key = if i <= u32::MAX as u64 {
                PropKey::Index(i as u32)
            } else {
                PropKey::from_string(&self.intern(&i.to_string()))
            };
            let item = self.get_property(&r, &key)?;
            // Only strings and symbols are property keys.
            if !item.is_string() && !item.is_symbol() {
                return self.throw_type("proxy: properties must be strings or symbols");
            }
            out.push(self.to_property_key(&item)?);
        }
        // Trap results must be unique even for extensible targets. Only
        // perform target queries after the complete result has been read.
        let reported: crate::sys::HashSet<_> = out.iter().collect();
        if reported.len() != out.len() {
            return self.throw_type("the 'ownKeys' trap returned duplicate keys");
        }
        self.enter_call()?;
        let check = (|| {
            let extensible = self.is_extensible(&target)?;
            let keys = self.own_property_keys(&target)?;
            let mut missing = false;
            for key in &keys {
                let prop = self.get_own_property(&target, key)?;
                if !reported.contains(key)
                    && (!extensible || prop.is_some_and(|p| !p.flags.configurable()))
                {
                    missing = true;
                }
            }
            if missing || (!extensible && keys.len() != out.len()) {
                return self.throw_type("the 'ownKeys' trap returned inconsistent keys");
            }
            Ok(())
        })();
        self.leave_call();
        check?;
        drop(reported);
        Ok(out)
    }

    pub fn proxy_get_own_descriptor(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
    ) -> JsResult<Option<Property>> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "getOwnPropertyDescriptor")? else {
            self.enter_call()?;
            let property = self.get_own_property(&target, key);
            self.leave_call();
            return property;
        };
        let r = self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target.clone()), key.to_value()],
        )?;
        if r.is_undefined() {
            let existing = self.get_own_property(&target, key)?;
            if let Some(p) = &existing {
                if !p.flags.configurable() {
                    return self.throw_type(
                        "the 'getOwnPropertyDescriptor' trap hid a non-configurable property",
                    );
                }
            }
            // A property the target does not have cannot be hidden, so the
            // extensibility question -- which may run the target's own trap,
            // and may throw -- is only asked when it does.
            if existing.is_some() && !self.is_extensible(&target)? {
                return self.throw_type(
                    "the 'getOwnPropertyDescriptor' trap hid a property of a non-extensible target",
                );
            }
            return Ok(None);
        }
        let p = super::object::descriptor_from_value(self, &r)?;
        Ok(Some(p))
    }

    pub fn proxy_define(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        prop: Property,
    ) -> JsResult<bool> {
        let mut desc = crate::object::PropertyDescriptor {
            enumerable: Some(prop.flags.enumerable()),
            configurable: Some(prop.flags.configurable()),
            ..Default::default()
        };
        match prop.value {
            PropValue::Value(value) => {
                desc.value = Some(value);
                desc.writable = Some(prop.flags.writable());
            }
            PropValue::Accessor(a) => {
                desc.get = Some(a.get.unwrap_or(Value::Undefined));
                desc.set = Some(a.set.unwrap_or(Value::Undefined));
            }
        }
        self.proxy_define_descriptor(obj, key, desc, false)
    }

    pub(crate) fn proxy_define_descriptor(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        descriptor: crate::object::PropertyDescriptor,
        throw_on_failure: bool,
    ) -> JsResult<bool> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "defineProperty")? else {
            self.enter_call()?;
            let result = self.define_property(&target, key, descriptor, throw_on_failure);
            self.leave_call();
            return result;
        };
        // Preserve absent fields. Completing them here would change both
        // the trap's argument and subsequent forwarding to the target.
        let out = self.new_object();
        for (name, field) in [
            ("value", descriptor.value),
            ("writable", descriptor.writable.map(Value::Bool)),
            ("get", descriptor.get),
            ("set", descriptor.set),
            ("enumerable", descriptor.enumerable.map(Value::Bool)),
            ("configurable", descriptor.configurable.map(Value::Bool)),
        ] {
            if let Some(value) = field {
                self.define_value(&out, name, value, PropFlags::C_W_E);
            }
        }
        let desc = Value::Object(out);
        let r = self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target.clone()), key.to_value(), desc],
        )?;
        if !r.to_boolean() {
            if throw_on_failure {
                return self.throw_type("the 'defineProperty' trap rejected the definition");
            }
            return Ok(false);
        }
        // A definition that the target does not have is only legal when the
        // target is extensible, and that question is asked through
        // `IsExtensible` whether or not the property already exists.
        let existed = self.get_own_property(&target, key)?.is_some();
        let extensible = self.is_extensible(&target)?;
        if !existed && !extensible {
            return self.throw_type(
                "the 'defineProperty' trap added a property to a non-extensible target",
            );
        }
        Ok(true)
    }

    pub fn proxy_get_prototype(&mut self, obj: &Gc<JsObject>) -> JsResult<Option<Gc<JsObject>>> {
        // Transparent proxy chains must not grow the native stack.
        let mut current = obj.clone();
        let (target, handler, trap) = loop {
            let (target, handler) = self.proxy_parts(&current)?;
            if let Some(trap) = self.proxy_trap(&handler, "getPrototypeOf")? {
                break (target, handler, trap);
            }
            if !matches!(target.borrow().data, ObjectData::Proxy(_)) {
                return self.get_prototype_of(&target);
            }
            current = target;
        };
        let result = self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target.clone())],
        )?;
        if !matches!(result, Value::Object(_) | Value::Null) {
            return self.throw_type("the 'getPrototypeOf' trap must return an object or null");
        }
        if !self.is_extensible(&target)? {
            let actual = self
                .get_prototype_of(&target)?
                .map(Value::Object)
                .unwrap_or(Value::Null);
            if !Value::same_value(&result, &actual) {
                return self.throw_type("the 'getPrototypeOf' trap contradicted a fixed prototype");
            }
        }
        Ok(result.as_object().cloned())
    }

    pub fn proxy_set_prototype(
        &mut self,
        obj: &Gc<JsObject>,
        proto: Option<Gc<JsObject>>,
    ) -> JsResult<bool> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "setPrototypeOf")? else {
            return self.set_prototype_of(&target, proto);
        };
        let arg = match proto {
            Some(p) => Value::Object(p),
            None => Value::Null,
        };
        let accepted = self
            .call(
                trap,
                Value::Object(handler),
                &[Value::Object(target.clone()), arg.clone()],
            )?
            .to_boolean();
        if accepted && !self.is_extensible(&target)? {
            let actual = self
                .get_prototype_of(&target)?
                .map(Value::Object)
                .unwrap_or(Value::Null);
            if !Value::same_value(&arg, &actual) {
                return self.throw_type("the 'setPrototypeOf' trap changed a fixed prototype");
            }
        }
        Ok(accepted)
    }

    pub fn proxy_is_extensible(&mut self, obj: &Gc<JsObject>) -> JsResult<bool> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "isExtensible")? else {
            let e = target.borrow().is_extensible();
            return Ok(e);
        };
        let r = self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target.clone())],
        )?;
        let reported = r.to_boolean();
        // The trap may not disagree with the target.
        if reported != target.borrow().is_extensible() {
            return self.throw_type("the 'isExtensible' trap contradicts the target");
        }
        Ok(reported)
    }

    pub fn proxy_prevent_extensions(&mut self, obj: &Gc<JsObject>) -> JsResult<bool> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "preventExtensions")? else {
            target.borrow_mut().prevent_extensions();
            return Ok(true);
        };
        let r = self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target.clone())],
        )?;
        let ok = r.to_boolean();
        if ok && target.borrow().is_extensible() {
            return self.throw_type(
                "the 'preventExtensions' trap reported success on an extensible target",
            );
        }
        Ok(ok)
    }

    pub fn proxy_apply(
        &mut self,
        obj: &Gc<JsObject>,
        this: Value,
        args: &[Value],
    ) -> JsResult<Value> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "apply")? else {
            return self.call(Value::Object(target), this, args);
        };
        let list = self.new_array_from(args.to_vec());
        self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target), this, Value::Object(list)],
        )
    }

    pub fn proxy_construct(
        &mut self,
        obj: &Gc<JsObject>,
        args: &[Value],
        new_target: Value,
    ) -> JsResult<Value> {
        let (target, handler) = self.proxy_parts(obj)?;
        let Some(trap) = self.proxy_trap(&handler, "construct")? else {
            return self.construct(Value::Object(target), args);
        };
        let list = self.new_array_from(args.to_vec());
        let r = self.call(
            trap,
            Value::Object(handler),
            &[Value::Object(target), Value::Object(list), new_target],
        )?;
        if !r.is_object() {
            return self.throw_type("the 'construct' trap must return an object");
        }
        Ok(r)
    }
}

// ---------------------------------------------------------------------------
// Reflect
// ---------------------------------------------------------------------------

fn install_reflect(ctx: &mut Context) {
    let reflect = ctx.new_object();
    let global = ctx.global();
    ctx.define_value(
        &global,
        "Reflect",
        Value::Object(reflect.clone()),
        PropFlags::C_W,
    );
    super::set_to_string_tag(ctx, &reflect, "Reflect");

    ctx.define_method(&reflect, "get", reflect_get, 2, 0);
    ctx.define_method(&reflect, "set", reflect_set, 3, 0);
    ctx.define_method(&reflect, "has", reflect_has, 2, 0);
    ctx.define_method(&reflect, "deleteProperty", reflect_delete, 2, 0);
    ctx.define_method(&reflect, "ownKeys", reflect_own_keys, 1, 0);
    ctx.define_method(&reflect, "getPrototypeOf", reflect_get_proto, 1, 0);
    ctx.define_method(&reflect, "setPrototypeOf", reflect_set_proto, 2, 0);
    ctx.define_method(&reflect, "isExtensible", reflect_is_extensible, 1, 0);
    ctx.define_method(&reflect, "preventExtensions", reflect_prevent, 1, 0);
    ctx.define_method(&reflect, "apply", reflect_apply, 3, 0);
    ctx.define_method(&reflect, "construct", reflect_construct, 2, 0);
    ctx.define_method(&reflect, "defineProperty", reflect_define, 3, 0);
    ctx.define_method(
        &reflect,
        "getOwnPropertyDescriptor",
        reflect_get_descriptor,
        2,
        0,
    );
}

fn require_object(ctx: &mut Context, v: Option<&Value>) -> JsResult<Gc<JsObject>> {
    match v {
        Some(Value::Object(o)) => Ok(o.clone()),
        _ => ctx.throw_type("Reflect expects an object"),
    }
}

fn reflect_get(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    let key = ctx.to_property_key(args.get(1).unwrap_or(&Value::Undefined))?;
    let receiver = args
        .get(2)
        .cloned()
        .unwrap_or_else(|| Value::Object(obj.clone()));
    ctx.get_object_property(&obj, &key, &receiver)
}

fn reflect_set(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    let key = ctx.to_property_key(args.get(1).unwrap_or(&Value::Undefined))?;
    let value = args.get(2).cloned().unwrap_or(Value::Undefined);
    // A fourth argument names the receiver, which is where a new own property
    // lands and what a setter sees as `this`.
    let target = Value::Object(obj);
    let receiver = args.get(3).cloned().unwrap_or_else(|| target.clone());
    // `Reflect.set` reports failure rather than throwing.
    ctx.set_property_status(&target, &key, value, &receiver, false)
        .map(Value::Bool)
}

fn reflect_has(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    let key = ctx.to_property_key(args.get(1).unwrap_or(&Value::Undefined))?;
    Ok(Value::Bool(ctx.has_property(&obj, &key)?))
}

fn reflect_delete(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    let key = ctx.to_property_key(args.get(1).unwrap_or(&Value::Undefined))?;
    Ok(Value::Bool(ctx.delete_property(&obj, &key, false)?))
}

fn reflect_own_keys(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    let keys = ctx.own_property_keys(&obj)?;
    let items = keys.iter().map(|k| k.to_value()).collect();
    Ok(Value::Object(ctx.new_array_from(items)))
}

fn reflect_get_proto(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    let p = ctx.get_prototype_of(&obj)?;
    Ok(match p {
        Some(o) => Value::Object(o),
        None => Value::Null,
    })
}

fn reflect_set_proto(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    let proto = match args.get(1) {
        Some(Value::Object(o)) => Some(o.clone()),
        Some(Value::Null) => None,
        _ => return ctx.throw_type("the prototype must be an object or null"),
    };
    Ok(Value::Bool(ctx.set_prototype_of(&obj, proto)?))
}

fn reflect_is_extensible(
    ctx: &mut Context,
    _t: &Value,
    args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    Ok(Value::Bool(ctx.is_extensible(&obj)?))
}

fn reflect_prevent(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    Ok(Value::Bool(ctx.prevent_extensions(&obj)?))
}

fn reflect_apply(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let f = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&f) {
        return ctx.throw_type("Reflect.apply expects a function");
    }
    let this = args.get(1).cloned().unwrap_or(Value::Undefined);
    let list = args.get(2).cloned().unwrap_or(Value::Undefined);
    let call_args = ctx.array_like_to_vec(&list)?;
    ctx.call(f, this, &call_args)
}

fn reflect_construct(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let f = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_constructor(&f) {
        return ctx.throw_type("Reflect.construct expects a constructor");
    }
    let list = args.get(1).cloned().unwrap_or(Value::Undefined);
    let new_target = args.get(2).unwrap_or(&f);
    if !ctx.is_constructor(new_target) {
        return ctx.throw_type("newTarget is not a constructor");
    }
    if !list.is_object() {
        return ctx.throw_type("argumentsList must be an object");
    }
    let call_args = ctx.array_like_to_vec(&list)?;
    ctx.construct_with_target(f.clone(), &call_args, new_target.clone())
}

fn reflect_define(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    let key = ctx.to_property_key(args.get(1).unwrap_or(&Value::Undefined))?;
    let desc = args.get(2).cloned().unwrap_or(Value::Undefined);
    let written = super::object::read_descriptor(ctx, &desc)?;
    // `Reflect.defineProperty` reports a refusal rather than throwing.
    Ok(Value::Bool(
        ctx.define_property(&obj, &key, written, false)?,
    ))
}

fn reflect_get_descriptor(
    ctx: &mut Context,
    _t: &Value,
    args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let obj = require_object(ctx, args.first())?;
    let key = ctx.to_property_key(args.get(1).unwrap_or(&Value::Undefined))?;
    let p = ctx.get_own_property(&obj, &key)?;
    Ok(match p {
        Some(p) => super::object::descriptor_to_value(ctx, &p),
        None => Value::Undefined,
    })
}

/// Keeps the types named in the trap signatures referenced.
const _: Option<CtorKind> = None;
const _: Option<FunctionData> = None;
