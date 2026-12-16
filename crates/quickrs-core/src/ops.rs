//! The abstract operations: conversions, property access, and the operators.
//!
//! These are the specification's algorithms, and they are where most observable
//! behaviour lives -- the order in which a conversion calls back into script is
//! as much a part of the contract as the value it returns, so the sequencing
//! here follows the specification step for step rather than taking shortcuts
//! that would be equivalent for well-behaved inputs.

use crate::context::Context;
use crate::gc::Gc;
use crate::names::WellKnownSymbol;
use crate::num::bigint::BigInt;
use crate::num::dtoa;
use crate::object::{
    ClassId, CtorKind, FunctionData, JsObject, ObjectData, PropFlags, PropValue, Property,
};
use crate::string::{JsStr, JsString, StringBuilder};
use crate::sys::fmath;
use crate::sys::prelude::*;
use crate::sys::Ptr;
use crate::value::{JsResult, PropKey, Value};

/// The hint `ToPrimitive` passes to `Symbol.toPrimitive`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Hint {
    Default,
    Number,
    String,
}

impl Hint {
    fn as_str(self) -> &'static str {
        match self {
            Hint::Default => "default",
            Hint::Number => "number",
            Hint::String => "string",
        }
    }
}

impl Context {
    // ---- type tests --------------------------------------------------------

    /// `IsCallable`.
    pub fn is_callable(&self, v: &Value) -> bool {
        match v {
            Value::Object(o) => match &o.borrow().data {
                ObjectData::Function(_) => true,
                // A proxy is callable exactly when its target is.
                ObjectData::Proxy(Some((target, _))) => {
                    self.is_callable(&Value::Object(target.clone()))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// `IsConstructor`.
    pub fn is_constructor(&self, v: &Value) -> bool {
        let Value::Object(o) = v else { return false };
        let obj = o.borrow();
        match &obj.data {
            ObjectData::Function(FunctionData::Native { ctor, .. }) => *ctor != CtorKind::None,
            ObjectData::Function(FunctionData::Script { ctor, .. }) => *ctor != CtorKind::None,
            ObjectData::Function(FunctionData::Host { ctor, .. }) => *ctor != CtorKind::None,
            // A bound function is a constructor exactly when its target is,
            // and so is a proxy.
            ObjectData::Function(FunctionData::Bound { target, .. }) => {
                let t = target.clone();
                drop(obj);
                self.is_constructor(&t)
            }
            ObjectData::Proxy(Some((target, _))) => {
                let t = target.clone();
                drop(obj);
                self.is_constructor(&Value::Object(t))
            }
            _ => false,
        }
    }

    /// `typeof`.
    pub fn type_of(&self, v: &Value) -> &'static str {
        match v.type_of_primitive() {
            Some(s) => s,
            None => {
                if self.is_callable(v) {
                    "function"
                } else {
                    "object"
                }
            }
        }
    }

    // ---- conversions -------------------------------------------------------

    /// `ToPrimitive`.
    pub fn to_primitive(&mut self, v: &Value, hint: Hint) -> JsResult<Value> {
        let Value::Object(obj) = v else {
            return Ok(v.clone());
        };

        // A `Symbol.toPrimitive` method takes precedence over the ordinary
        // `valueOf`/`toString` ordering.
        let exotic = self.get_property(
            v,
            &PropKey::Sym(self.well_known.get(WellKnownSymbol::ToPrimitive).clone()),
        )?;
        if !exotic.is_nullish() {
            if !self.is_callable(&exotic) {
                return self.throw_type("Symbol.toPrimitive is not a function");
            }
            let hint_str = Value::Str(self.intern(hint.as_str()));
            let result = self.call(exotic, v.clone(), &[hint_str])?;
            if result.is_primitive() {
                return Ok(result);
            }
            return self.throw_type("Symbol.toPrimitive returned an object");
        }

        let _ = obj;
        let order = match hint {
            Hint::String => [self.names.toString.clone(), self.names.valueOf.clone()],
            // `default` behaves as `number` for every built-in except `Date`.
            _ => [self.names.valueOf.clone(), self.names.toString.clone()],
        };
        for name in order {
            let method = self.get_property(v, &PropKey::Str(name))?;
            if self.is_callable(&method) {
                let result = self.call(method, v.clone(), &[])?;
                if result.is_primitive() {
                    return Ok(result);
                }
            }
        }
        self.throw_type("cannot convert an object to a primitive value")
    }

    /// `ToNumber`.
    pub fn to_number(&mut self, v: &Value) -> JsResult<f64> {
        match v {
            Value::Int(i) => Ok(*i as f64),
            Value::Float(f) => Ok(*f),
            Value::Undefined | Value::Uninitialized => Ok(f64::NAN),
            Value::Null => Ok(0.0),
            Value::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
            Value::Str(s) => Ok(string_to_number(s)),
            Value::Sym(_) => self.throw_type("cannot convert a Symbol to a number"),
            Value::BigInt(_) => self.throw_type("cannot convert a BigInt to a number"),
            Value::Object(_) => {
                let prim = self.to_primitive(v, Hint::Number)?;
                self.to_number(&prim)
            }
        }
    }

    /// `ToNumeric`: like `ToNumber` but leaves a BigInt as one.
    pub fn to_numeric(&mut self, v: &Value) -> JsResult<Value> {
        // Already numeric: hand it straight back rather than copying it out,
        // converting to a double and building a fresh value from that.
        match v {
            Value::Int(_) | Value::Float(_) => return Ok(v.clone()),
            Value::BigInt(_) => return Ok(v.clone()),
            _ => {}
        }
        let prim = if v.is_object() {
            self.to_primitive(v, Hint::Number)?
        } else {
            v.clone()
        };
        if prim.is_bigint() {
            return Ok(prim);
        }
        Ok(Value::number(self.to_number(&prim)?))
    }

    /// `ToString`.
    pub fn to_js_string(&mut self, v: &Value) -> JsResult<JsStr> {
        match v {
            Value::Str(s) => Ok(s.clone()),
            Value::Int(i) => Ok(self.intern(&i.to_string())),
            Value::Float(f) => Ok(self.intern(&dtoa::number_to_string(*f))),
            Value::Undefined => Ok(self.names.undefined.clone()),
            Value::Uninitialized => Ok(self.names.undefined.clone()),
            Value::Null => Ok(self.names.null.clone()),
            Value::Bool(b) => Ok(if *b {
                self.names.r#true.clone()
            } else {
                self.names.r#false.clone()
            }),
            Value::BigInt(b) => Ok(self.intern(&b.to_string_radix(10))),
            Value::Sym(_) => self.throw_type("cannot convert a Symbol to a string"),
            Value::Object(_) => {
                let prim = self.to_primitive(v, Hint::String)?;
                self.to_js_string(&prim)
            }
        }
    }

    /// `ToString`, as a Rust string. Convenient for host-side use; lossy for
    /// unpaired surrogates.
    pub fn to_rust_string(&mut self, v: &Value) -> JsResult<String> {
        Ok(self.to_js_string(v)?.to_string_lossy())
    }

    /// `ToPropertyKey`.
    pub fn to_property_key(&mut self, v: &Value) -> JsResult<PropKey> {
        // A fast path for the common `a[i]` with a small integer index.
        if let Value::Int(i) = v {
            if *i >= 0 {
                return Ok(PropKey::Index(*i as u32));
            }
        }
        let prim = if v.is_object() {
            self.to_primitive(v, Hint::String)?
        } else {
            v.clone()
        };
        if let Value::Sym(s) = &prim {
            return Ok(PropKey::Sym(s.clone()));
        }
        let s = self.to_js_string(&prim)?;
        Ok(PropKey::from_string(&s))
    }

    /// `ToObject`.
    pub fn to_object(&mut self, v: &Value) -> JsResult<Gc<JsObject>> {
        match v {
            Value::Object(o) => Ok(o.clone()),
            Value::Undefined | Value::Uninitialized => {
                self.throw_type("cannot convert undefined to an object")
            }
            Value::Null => self.throw_type("cannot convert null to an object"),
            Value::Bool(_) => {
                let proto = self.intrinsics.boolean_prototype.clone();
                Ok(self.new_object_with(ClassId::Boolean, proto, ObjectData::Primitive(v.clone())))
            }
            Value::Int(_) | Value::Float(_) => {
                let proto = self.intrinsics.number_prototype.clone();
                Ok(self.new_object_with(ClassId::Number, proto, ObjectData::Primitive(v.clone())))
            }
            Value::Str(s) => {
                let proto = self.intrinsics.string_prototype.clone();
                let obj =
                    self.new_object_with(ClassId::String, proto, ObjectData::Primitive(v.clone()));
                // A `String` wrapper exposes a non-writable, non-configurable
                // `length`.
                self.define_own(
                    &obj,
                    PropKey::Str(self.names.length.clone()),
                    Property::data(Value::Int(s.len() as i32), PropFlags::NONE),
                );
                Ok(obj)
            }
            Value::Sym(_) => {
                let proto = self.intrinsics.symbol_prototype.clone();
                Ok(self.new_object_with(ClassId::Symbol, proto, ObjectData::Primitive(v.clone())))
            }
            Value::BigInt(_) => {
                let proto = self.intrinsics.bigint_prototype.clone();
                Ok(self.new_object_with(ClassId::BigInt, proto, ObjectData::Primitive(v.clone())))
            }
        }
    }

    /// `ToIntegerOrInfinity`.
    pub fn to_integer_or_infinity(&mut self, v: &Value) -> JsResult<f64> {
        let n = self.to_number(v)?;
        if n.is_nan() {
            return Ok(0.0);
        }
        if n.is_infinite() {
            return Ok(n);
        }
        Ok(fmath::trunc(n))
    }

    /// `ToInt32`, with the modular wrap-around the spec defines.
    pub fn to_int32(&mut self, v: &Value) -> JsResult<i32> {
        if let Value::Int(i) = v {
            return Ok(*i);
        }
        let n = self.to_number(v)?;
        Ok(f64_to_int32(n))
    }

    /// `ToUint32`.
    pub fn to_uint32(&mut self, v: &Value) -> JsResult<u32> {
        if let Value::Int(i) = v {
            return Ok(*i as u32);
        }
        let n = self.to_number(v)?;
        Ok(f64_to_int32(n) as u32)
    }

    /// `ToLength`: clamped to `0..=2^53-1`.
    pub fn to_length(&mut self, v: &Value) -> JsResult<u64> {
        let n = self.to_integer_or_infinity(v)?;
        if n <= 0.0 {
            return Ok(0);
        }
        Ok(n.min(9007199254740991.0) as u64)
    }

    /// `ToIndex`: a length that must be an exact, in-range integer.
    pub fn to_index(&mut self, v: &Value) -> JsResult<usize> {
        if v.is_undefined() {
            return Ok(0);
        }
        let n = self.to_integer_or_infinity(v)?;
        if !(0.0..=9007199254740991.0).contains(&n) {
            return self.throw_range("invalid index");
        }
        Ok(n as usize)
    }

    /// `ToBigInt`.
    pub fn to_bigint(&mut self, v: &Value) -> JsResult<Ptr<BigInt>> {
        let prim = if v.is_object() {
            self.to_primitive(v, Hint::Number)?
        } else {
            v.clone()
        };
        match &prim {
            Value::BigInt(b) => Ok(b.clone()),
            Value::Bool(b) => Ok(Ptr::new(BigInt::from_i64(*b as i64))),
            Value::Str(s) => match string_integer(s) {
                Some(b) => Ok(Ptr::new(b)),
                None => Err(self.syntax_error("cannot convert string to a BigInt")),
            },
            Value::Int(_) | Value::Float(_) => {
                self.throw_type("cannot convert a number to a BigInt")
            }
            _ => self.throw_type("cannot convert value to a BigInt"),
        }
    }

    // ---- property access ---------------------------------------------------

    /// `GetV`: read a property from any value, boxing primitives as needed
    /// without materialising a wrapper object for the common cases.
    pub fn get_property(&mut self, target: &Value, key: &PropKey) -> JsResult<Value> {
        count_event!("generic_read");
        // An own data property of an ordinary object is what almost every read
        // is, and answering it here costs neither a call nor a reference taken
        // and given back on the object.
        if let Value::Object(o) = target {
            {
                let b = o.borrow();
                if let Some(v) = b.own_value(key, &self.names.length) {
                    return Ok(v.clone());
                }
            }
            return self.get_object_property(o, key, target);
        }
        match target {
            Value::Object(o) => self.get_object_property(o, key, target),
            Value::Undefined | Value::Uninitialized => {
                let k = self.key_text(key);
                self.throw_type(&format!("cannot read property '{k}' of undefined"))
            }
            Value::Null => {
                let k = self.key_text(key);
                self.throw_type(&format!("cannot read property '{k}' of null"))
            }
            // A string answers indices and `length` itself, and delegates the
            // rest to `String.prototype`.
            Value::Str(s) => {
                if let PropKey::Index(i) = key {
                    if let Some(u) = s.at(*i as usize) {
                        return Ok(Value::Str(JsString::from_utf16(vec![u])));
                    }
                }
                if let PropKey::Str(name) = key {
                    if Ptr::ptr_eq(name, &self.names.length) || name.eq_str("length") {
                        return Ok(Value::Int(s.len() as i32));
                    }
                }
                let proto = self.intrinsics.string_prototype.clone();
                match proto {
                    Some(p) => self.get_object_property(&p, key, target),
                    None => Ok(Value::Undefined),
                }
            }
            _ => {
                let proto = self.primitive_prototype(target);
                match proto {
                    Some(p) => self.get_object_property(&p, key, target),
                    None => Ok(Value::Undefined),
                }
            }
        }
    }

    /// The prototype a primitive's property lookups go to.
    fn primitive_prototype(&self, v: &Value) -> Option<Gc<JsObject>> {
        match v {
            Value::Bool(_) => self.intrinsics.boolean_prototype.clone(),
            Value::Int(_) | Value::Float(_) => self.intrinsics.number_prototype.clone(),
            Value::Str(_) => self.intrinsics.string_prototype.clone(),
            Value::Sym(_) => self.intrinsics.symbol_prototype.clone(),
            Value::BigInt(_) => self.intrinsics.bigint_prototype.clone(),
            _ => None,
        }
    }

    /// `[[OwnPropertyKeys]]`, honouring a proxy's `ownKeys` trap.
    pub fn own_property_keys(&mut self, obj: &Gc<JsObject>) -> JsResult<Vec<PropKey>> {
        if Context::is_proxy(&Value::Object(obj.clone())) {
            return self.proxy_own_keys(obj);
        }
        let namespace = match &obj.borrow().data {
            ObjectData::Namespace(m) => Some(m.clone()),
            _ => None,
        };
        if let Some(m) = namespace {
            let names = self.namespace_names(&m)?;
            return Ok(names.into_iter().map(PropKey::Str).collect());
        }
        let names = crate::object::OwnKeyNames {
            length: self.names.length.clone(),
        };
        let keys = obj.borrow().own_keys(&names);
        Ok(keys)
    }

    /// `[[GetOwnProperty]]`.
    pub fn get_own_property(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
    ) -> JsResult<Option<Property>> {
        if Context::is_proxy(&Value::Object(obj.clone())) {
            return self.proxy_get_own_descriptor(obj, key);
        }
        // A host class may answer for itself. The hook is taken out of the
        // object for the call, since it may run script that looks at it.
        let exotic = match &obj.borrow().data {
            ObjectData::Host(h) => h.exotic.clone(),
            _ => None,
        };
        if let Some(exotic) = exotic {
            return exotic.get_own_property(self, obj, key);
        }
        let namespace = match &obj.borrow().data {
            ObjectData::Namespace(m) => Some(m.clone()),
            _ => None,
        };
        if let Some(m) = namespace {
            if let Some(name) = key.to_js_string() {
                if let Some(v) = self.namespace_get(&m, &name)? {
                    // A namespace property is writable and enumerable but never
                    // configurable.
                    return Ok(Some(Property::data(
                        v,
                        PropFlags::WRITABLE.union(PropFlags::ENUMERABLE),
                    )));
                }
            }
            return Ok(None);
        }
        // A typed array element carries its value, which the raw accessor does
        // not know how to read. A key that spells a number but names no
        // element -- `-1`, `1.5` -- names no property either.
        if obj.borrow().class.is_typed_array() && crate::value::is_element_key(key) {
            let found = match key {
                PropKey::Index(i) => self.typed_array_get(obj, *i as usize),
                _ => None,
            };
            return Ok(found.map(|v| Property::data(v, PropFlags::C_W_E)));
        }
        let p = obj.borrow().get_own(key);
        // A function's `prototype` is promised when the function is made and
        // built when something first looks; a descriptor is looking.
        if let Some(Property {
            value: PropValue::Value(Value::Uninitialized),
            flags,
        }) = p
        {
            let value = self.materialise_prototype(obj);
            return Ok(Some(Property::data(value, flags)));
        }
        Ok(p)
    }

    /// `[[GetPrototypeOf]]`.
    pub fn get_prototype_of(&mut self, obj: &Gc<JsObject>) -> JsResult<Option<Gc<JsObject>>> {
        if Context::is_proxy(&Value::Object(obj.clone())) {
            return self.proxy_get_prototype(obj);
        }
        let p = obj.borrow().proto().cloned();
        Ok(p)
    }

    /// `[[SetPrototypeOf]]`.
    pub fn set_prototype_of(
        &mut self,
        obj: &Gc<JsObject>,
        proto: Option<Gc<JsObject>>,
    ) -> JsResult<bool> {
        if Context::is_proxy(&Value::Object(obj.clone())) {
            return self.proxy_set_prototype(obj, proto);
        }
        {
            let current = obj.borrow();
            let same = match (current.proto(), &proto) {
                (None, None) => true,
                (Some(a), Some(b)) => Gc::ptr_eq(a, b),
                _ => false,
            };
            if same {
                return Ok(true);
            }
            if !current.is_extensible() {
                return Ok(false);
            }
        }
        // OrdinarySetPrototypeOf stops at an exotic [[GetPrototypeOf]].
        let mut cursor = proto.clone();
        while let Some(candidate) = cursor {
            if Gc::ptr_eq(&candidate, obj) {
                return Ok(false);
            }
            let parent = candidate.borrow();
            if matches!(parent.data, ObjectData::Proxy(_)) {
                break;
            }
            cursor = parent.proto().cloned();
        }
        obj.borrow_mut().set_proto(proto);
        Ok(true)
    }

    /// `[[IsExtensible]]`.
    pub fn is_extensible(&mut self, obj: &Gc<JsObject>) -> JsResult<bool> {
        if Context::is_proxy(&Value::Object(obj.clone())) {
            return self.proxy_is_extensible(obj);
        }
        let e = obj.borrow().is_extensible();
        Ok(e)
    }

    /// `[[PreventExtensions]]`.
    pub fn prevent_extensions(&mut self, obj: &Gc<JsObject>) -> JsResult<bool> {
        if Context::is_proxy(&Value::Object(obj.clone())) {
            return self.proxy_prevent_extensions(obj);
        }
        // A length-tracking typed array cannot be made non-extensible: its own
        // set of indices is not fixed, so the invariant could not be kept.
        if obj.borrow().class.is_typed_array() {
            let tracking = matches!(
                &obj.borrow().data,
                ObjectData::View(v) if v.byte_length.is_none()
            );
            if tracking {
                return Ok(false);
            }
        }
        obj.borrow_mut().prevent_extensions();
        Ok(true)
    }

    /// `[[Get]]` with the prototype chain walked and accessors invoked.
    ///
    /// `receiver` is the original target, which is what a getter sees as `this`
    /// even when the property was found further up the chain.
    pub fn get_object_property(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        receiver: &Value,
    ) -> JsResult<Value> {
        // Inspect ordinary named descriptors once per level. Hold no
        // borrows across user getters and keep the original receiver.
        // Exotic and lazy descriptors defer to the full algorithm below.
        if matches!(key, PropKey::Str(_)) {
            let mut current = obj.clone();
            for _ in 0..16 {
                let b = current.borrow();
                if b.class != ClassId::Object || !matches!(b.data, ObjectData::None) {
                    break;
                }
                if let Some(prop) = b.props().get(key) {
                    match &prop.value {
                        PropValue::Value(Value::Uninitialized) => break,
                        PropValue::Value(v) => return Ok(v.clone()),
                        PropValue::Accessor(a) => {
                            let getter = a.get.clone();
                            drop(b);
                            return match getter {
                                Some(g) => self.call(g, receiver.clone(), &[]),
                                None => Ok(Value::Undefined),
                            };
                        }
                    }
                }
                let Some(next) = b.proto().cloned() else {
                    return Ok(Value::Undefined);
                };
                drop(b);
                count_event!("prototype_step");
                current = next;
            }
        }
        // Almost every read is an own data property of an ordinary object.
        // That answer is here, ahead of the checks for the objects that answer
        // for themselves and ahead of the walk up the prototype chain.
        {
            let b = obj.borrow();
            if let Some(v) = b.own_value(key, &self.names.length) {
                return Ok(v.clone());
            }
        }
        // A proxy intercepts the whole operation.
        if matches!(obj.borrow().data, ObjectData::Proxy(_)) {
            return self.proxy_get(obj, key, receiver);
        }
        // A module namespace reads through to the module's live bindings.
        let namespace = match &obj.borrow().data {
            ObjectData::Namespace(m) => Some(m.clone()),
            _ => None,
        };
        if let Some(m) = namespace {
            if let Some(name) = key.to_js_string() {
                if let Some(v) = self.namespace_get(&m, &name)? {
                    return Ok(v);
                }
            }
            // A name the module does not export is simply absent.
            if !key.is_symbol() {
                return Ok(Value::Undefined);
            }
        }
        // A typed array is integer-indexed: an index reads the buffer, and
        // anything else that spells a number -- an index out of range, `-1`,
        // `1.5` -- is `undefined` rather than a prototype lookup.
        if obj.borrow().class.is_typed_array() && crate::value::is_element_key(key) {
            let v = match key {
                PropKey::Index(i) => self.typed_array_get(obj, *i as usize),
                _ => None,
            };
            return Ok(v.unwrap_or(Value::Undefined));
        }
        let mut current = obj.clone();
        loop {
            // A proxy further up the chain intercepts just as one at the head
            // would, which is what makes `Object.create(proxy)` work.
            if !Gc::ptr_eq(&current, obj) && matches!(current.borrow().data, ObjectData::Proxy(_)) {
                return self.proxy_get(&current, key, receiver);
            }
            // A host class answers for itself, at any point in the chain.
            let exotic = match &current.borrow().data {
                ObjectData::Host(h) => h.exotic.clone(),
                _ => None,
            };
            let found = match exotic {
                Some(e) => e.get_own_property(self, &current, key)?,
                None => current.borrow().get_own(key),
            };
            if let Some(prop) = found {
                return match prop.value {
                    // A function's `prototype`, promised and not yet made.
                    PropValue::Value(Value::Uninitialized) => {
                        Ok(self.materialise_prototype(&current))
                    }
                    PropValue::Value(v) => Ok(v),
                    PropValue::Accessor(a) => match a.get {
                        Some(g) => self.call(g, receiver.clone(), &[]),
                        // An accessor with no getter reads as `undefined`.
                        None => Ok(Value::Undefined),
                    },
                };
            }
            // A `String` wrapper exposes its characters as own properties.
            if current.borrow().class == ClassId::String {
                if let (PropKey::Index(i), ObjectData::Primitive(Value::Str(s))) =
                    (key, &current.borrow().data)
                {
                    if let Some(u) = s.at(*i as usize) {
                        return Ok(Value::Str(JsString::from_utf16(vec![u])));
                    }
                }
            }
            let next = current.borrow().proto().cloned();
            match next {
                Some(p) => {
                    count_event!("prototype_step");
                    current = p
                }
                None => return Ok(Value::Undefined),
            }
        }
    }

    /// `HasProperty`, walking the prototype chain.
    pub fn has_property(&mut self, obj: &Gc<JsObject>, key: &PropKey) -> JsResult<bool> {
        if matches!(obj.borrow().data, ObjectData::Proxy(_)) {
            return self.proxy_has(obj, key);
        }
        let namespace = match &obj.borrow().data {
            ObjectData::Namespace(m) => Some(m.clone()),
            _ => None,
        };
        if let Some(m) = namespace {
            if let Some(name) = key.to_js_string() {
                return Ok(self.namespace_get(&m, &name)?.is_some());
            }
        }
        if obj.borrow().class.is_typed_array() && crate::value::is_element_key(key) {
            return Ok(match key {
                PropKey::Index(i) => (*i as usize) < self.typed_array_length(obj),
                _ => false,
            });
        }
        let mut current = obj.clone();
        loop {
            if !Gc::ptr_eq(&current, obj) && matches!(current.borrow().data, ObjectData::Proxy(_)) {
                return self.proxy_has(&current, key);
            }
            // As in the read above, a host class answers for itself.
            let exotic = match &current.borrow().data {
                ObjectData::Host(h) => h.exotic.clone(),
                _ => None,
            };
            let present = match exotic {
                Some(e) => e.get_own_property(self, &current, key)?.is_some(),
                None => current.borrow().has_own(key),
            };
            if present {
                return Ok(true);
            }
            if current.borrow().class == ClassId::String {
                if let (PropKey::Index(i), ObjectData::Primitive(Value::Str(s))) =
                    (key, &current.borrow().data)
                {
                    if (*i as usize) < s.len() {
                        return Ok(true);
                    }
                }
            }
            let next = current.borrow().proto().cloned();
            match next {
                Some(p) => current = p,
                None => return Ok(false),
            }
        }
    }

    /// `Set`: assign through the prototype chain, honouring setters and
    /// non-writable properties.
    ///
    /// `throw_on_failure` is the strict-mode flag: a rejected write is silent in
    /// sloppy mode and a `TypeError` in strict mode.
    pub fn set_property(
        &mut self,
        target: &Value,
        key: &PropKey,
        value: Value,
        throw_on_failure: bool,
    ) -> JsResult<()> {
        // Overwriting a value already there is what almost every write is.
        // The receiver is the target itself, so it is passed along rather than
        // copied -- which for an object would be a reference taken and given
        // back on every write.
        let value = match target {
            Value::Object(o) => {
                match o.borrow_mut().set_own_value(key, value, &self.names.length) {
                    None => return Ok(()),
                    Some(unwritten) => unwritten,
                }
            }
            _ => value,
        };
        self.set_property_with_receiver(target, key, value, target, throw_on_failure)
    }

    /// `[[Set]]` with a receiver that differs from where the search starts,
    /// which is what `super.x = v` and `Reflect.set` need: the chain is walked
    /// from `target`, but a new own property lands on `receiver`.
    pub fn set_property_with_receiver(
        &mut self,
        target: &Value,
        key: &PropKey,
        value: Value,
        receiver: &Value,
        throw_on_failure: bool,
    ) -> JsResult<()> {
        self.set_property_status(target, key, value, receiver, throw_on_failure)
            .map(|_| ())
    }

    /// Reflect needs the ordinary rejection bit, separately from an exception
    /// thrown by a setter, a conversion, or a proxy trap.
    pub(crate) fn set_property_status(
        &mut self,
        target: &Value,
        key: &PropKey,
        value: Value,
        receiver: &Value,
        throw_on_failure: bool,
    ) -> JsResult<bool> {
        // Almost every write replaces a value that is already there. When the
        // property is an ordinary writable one of this very object, that is a
        // store and nothing else -- no prototype walk, and no copy of the
        // object reference to walk it with.
        let value = match (target, receiver) {
            (Value::Object(o), Value::Object(r)) if Gc::ptr_eq(o, r) => {
                match o.borrow_mut().set_own_value(key, value, &self.names.length) {
                    Some(unwritten) => unwritten,
                    None => return Ok(true),
                }
            }
            _ => value,
        };

        let obj = match target {
            Value::Object(o) => o.clone(),
            Value::Undefined | Value::Uninitialized | Value::Null => {
                let k = self.key_text(key);
                return self.throw_type(&format!(
                    "cannot set property '{k}' of {}",
                    self.type_of(target)
                ));
            }
            // Assigning to a property of a primitive is a no-op in sloppy mode
            // and a TypeError in strict mode, except where a setter exists on
            // the prototype.
            _ => {
                let proto = self.primitive_prototype(target);
                if let Some(p) = proto {
                    if let Some(setter) = self.find_setter(&p, key)? {
                        self.call(setter, receiver.clone(), &[value])?;
                        return Ok(true);
                    }
                }
                if throw_on_failure {
                    return self.throw_type("cannot assign to a property of a primitive");
                }
                return Ok(false);
            }
        };

        // A proxy intercepts the whole operation.
        if matches!(obj.borrow().data, ObjectData::Proxy(_)) {
            return self.proxy_set_status(&obj, key, value, receiver, throw_on_failure);
        }

        // An index written to a typed array goes to the buffer, and one out of
        // range is discarded rather than creating a property. With a different
        // receiver the index is simply dropped, without even coercing the
        // value, which is observable through `Reflect.set`.
        if obj.borrow().class.is_typed_array() && crate::value::is_element_key(key) {
            let index = match key {
                PropKey::Index(i) => Some(*i as usize),
                _ => None,
            };
            let same_receiver = matches!(receiver, Value::Object(r) if Gc::ptr_eq(r, &obj));
            if !same_receiver {
                let in_range = index.is_some_and(|i| i < self.typed_array_length(&obj));
                if !in_range {
                    return Ok(true);
                }
            } else {
                // Past the end stands for a key that names no element: the value
                // is still converted, because that is observable, and then
                // dropped.
                self.typed_array_set(&obj, index.unwrap_or(usize::MAX), &value)?;
                return Ok(true);
            }
        }

        // `length` on an array is not an ordinary property: assigning it
        // truncates. Handle it before the chain walk, which would otherwise see
        // the synthesised descriptor and write it into the property table.
        if let PropKey::Str(name) = key {
            if obj.borrow().array().is_some()
                && name.eq_str("length")
                && matches!(receiver, Value::Object(r) if Gc::ptr_eq(r,&obj))
            {
                return self.set_array_length(&obj, value, throw_on_failure);
            }
        }

        // Walk for an accessor or a non-writable data property.
        let mut current = obj.clone();
        loop {
            let found = current.borrow().get_own(key);
            if let Some(prop) = found {
                match prop.value {
                    PropValue::Accessor(a) => {
                        return match a.set {
                            Some(s) => {
                                self.call(s, receiver.clone(), &[value])?;
                                Ok(true)
                            }
                            None => {
                                if throw_on_failure {
                                    let k = self.key_text(key);
                                    self.throw_type(&format!(
                                        "cannot set property '{k}', which has only a getter"
                                    ))
                                } else {
                                    Ok(false)
                                }
                            }
                        };
                    }
                    PropValue::Value(_) => {
                        if !prop.flags.writable() {
                            if throw_on_failure {
                                let k = self.key_text(key);
                                return self.throw_type(&format!(
                                    "cannot assign to the read-only property '{k}'"
                                ));
                            }
                            return Ok(false);
                        }
                        // Found a writable data property: if it is the
                        // receiver's own, update it in place; otherwise the
                        // write shadows it on the receiver.
                        let is_receiver = matches!(receiver, Value::Object(r)
                            if Gc::ptr_eq(&current, r));
                        if is_receiver {
                            self.define_own(
                                &current,
                                key.clone(),
                                Property::data(value, prop.flags),
                            );
                            return Ok(true);
                        }
                        break;
                    }
                }
            }
            let next = current.borrow().proto().cloned();
            match next {
                // Delegate to the prototype with the original receiver.
                Some(p) if matches!(p.borrow().data, ObjectData::Proxy(_)) => {
                    return self.proxy_set_status(&p, key, value, receiver, throw_on_failure);
                }
                // A typed-array prototype's [[Set]] consumes invalid integer
                // keys even when the receiver is an ordinary object.
                Some(p)
                    if p.borrow().class.is_typed_array() && crate::value::is_element_key(key) =>
                {
                    return self.set_property_status(
                        &Value::Object(p),
                        key,
                        value,
                        receiver,
                        throw_on_failure,
                    );
                }
                Some(p) => current = p,
                None => break,
            }
        }

        // The write lands on the receiver, which may be a different object and
        // may not even be one.
        let Value::Object(target_obj) = receiver else {
            if throw_on_failure {
                return self.throw_type("cannot assign to a property of a primitive");
            }
            return Ok(false);
        };
        let target_obj = target_obj.clone();

        if matches!(target_obj.borrow().data, ObjectData::Proxy(_)) {
            let mut desc = crate::object::PropertyDescriptor {
                value: Some(value),
                ..Default::default()
            };
            if let Some(existing) = self.get_own_property(&target_obj, key)? {
                if !existing.flags.writable() || matches!(existing.value, PropValue::Accessor(_)) {
                    return self.reject(throw_on_failure, "cannot write receiver property");
                }
            } else {
                desc.writable = Some(true);
                desc.enumerable = Some(true);
                desc.configurable = Some(true);
            }
            return self.define_property(&target_obj, key, desc, throw_on_failure);
        }

        // An own property of the receiver is updated rather than re-created, so
        // a non-extensible receiver that already has the property still accepts
        // the write.
        if let Some(existing) = self.get_own_property(&target_obj, key)? {
            match existing.value {
                PropValue::Accessor(_) => {
                    if throw_on_failure {
                        let k = self.key_text(key);
                        return self
                            .throw_type(&format!("cannot set property '{k}' on the receiver"));
                    }
                    return Ok(false);
                }
                PropValue::Value(_) if !existing.flags.writable() => {
                    if throw_on_failure {
                        let k = self.key_text(key);
                        return self
                            .throw_type(&format!("cannot assign to the read-only property '{k}'"));
                    }
                    return Ok(false);
                }
                PropValue::Value(_) => {
                    self.define_own(
                        &target_obj,
                        key.clone(),
                        Property::data(value, existing.flags),
                    );
                    return Ok(true);
                }
            }
        }

        if let PropKey::Index(i) = key {
            let read_only = target_obj
                .borrow()
                .array()
                .is_some_and(|a| *i >= a.length && !a.length_writable);
            if read_only {
                if throw_on_failure {
                    return self.throw_type("cannot extend an array with read-only length");
                }
                return Ok(false);
            }
        }
        if !self.is_extensible(&target_obj)? {
            if throw_on_failure {
                let k = self.key_text(key);
                return self.throw_type(&format!(
                    "cannot add property '{k}' to a non-extensible object"
                ));
            }
            return Ok(false);
        }
        self.define_own(
            &target_obj,
            key.clone(),
            Property::data(value, PropFlags::C_W_E),
        );
        // Growing past `length` extends it.
        if let PropKey::Index(i) = key {
            let mut o = target_obj.borrow_mut();
            if let Some(arr) = o.array_mut() {
                if *i >= arr.length {
                    arr.length = i + 1;
                }
            }
        }
        Ok(true)
    }

    /// Find a setter for `key` anywhere on the chain rooted at `obj`.
    fn find_setter(&mut self, obj: &Gc<JsObject>, key: &PropKey) -> JsResult<Option<Value>> {
        let mut current = obj.clone();
        loop {
            if let Some(prop) = current.borrow().get_own(key) {
                return Ok(match prop.value {
                    PropValue::Accessor(a) => a.set,
                    PropValue::Value(_) => None,
                });
            }
            let next = current.borrow().proto().cloned();
            match next {
                Some(p) => current = p,
                None => return Ok(None),
            }
        }
    }

    /// Assigning `array.length`, which truncates and can be rejected element by
    /// element when a non-configurable element is in the way.
    fn set_array_length(
        &mut self,
        obj: &Gc<JsObject>,
        value: Value,
        throw_on_failure: bool,
    ) -> JsResult<bool> {
        let len = self.array_length_value(&value)?;
        self.resize_array(obj, len, throw_on_failure)
    }

    fn array_length_value(&mut self, value: &Value) -> JsResult<u32> {
        // These are distinct, observable coercions, in ArraySetLength order.
        let len = self.to_uint32(value)?;
        if len as f64 != self.to_number(value)? {
            return self.throw_range("invalid array length");
        }
        Ok(len)
    }

    fn resize_array(
        &mut self,
        obj: &Gc<JsObject>,
        len: u32,
        throw_on_failure: bool,
    ) -> JsResult<bool> {
        let mut o = obj.borrow_mut();
        let Some(arr) = o.array_mut() else {
            return Ok(false);
        };
        if !arr.length_writable {
            drop(o);
            if throw_on_failure {
                return self.throw_type("cannot assign to the read-only property 'length'");
            }
            return Ok(false);
        }
        arr.length = len;
        if arr.dense && (len as usize) < arr.elements.len() {
            arr.elements.truncate(len as usize);
        }
        let sparse = !arr.dense;
        drop(o);
        if sparse {
            // Drop every index at or above the new length, highest first: a
            // non-configurable element stops the truncation there.
            let mut doomed: Vec<u32> = obj
                .borrow()
                .props()
                .own_keys()
                .into_iter()
                .filter_map(|k| match k {
                    PropKey::Index(i) if i >= len => Some(i),
                    _ => None,
                })
                .collect();
            doomed.sort_unstable();
            for i in doomed.into_iter().rev() {
                let key = PropKey::Index(i);
                let configurable = obj
                    .borrow()
                    .get_own(&key)
                    .map_or(true, |p| p.flags.configurable());
                if !configurable {
                    // `length` settles just above the element that would not go.
                    if let Some(a) = obj.borrow_mut().array_mut() {
                        a.length = i + 1;
                    }
                    if throw_on_failure {
                        return self.throw_type(
                            "cannot shorten the array past a non-configurable element",
                        );
                    }
                    return Ok(false);
                }
                obj.borrow_mut().props_mut().remove(&key);
            }
        }
        Ok(true)
    }

    /// `[[DefineOwnProperty]]` with the validation the specification requires.
    ///
    /// Returns false when the change is rejected; `throw_on_failure` turns that
    /// into a `TypeError`, which is what `Object.defineProperty` wants and
    /// `Reflect.defineProperty` does not.
    pub fn define_property(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        desc: crate::object::PropertyDescriptor,
        throw_on_failure: bool,
    ) -> JsResult<bool> {
        if matches!(obj.borrow().data, ObjectData::Proxy(_)) {
            return self.proxy_define_descriptor(obj, key, desc, throw_on_failure);
        }
        // Redefining a mapped argument writes the value through to the
        // parameter first; making it an accessor, or read-only, ends the
        // sharing, and the property left behind keeps the value it had.
        if obj.borrow().mapped_cell(key).is_some() {
            let accessor = desc.get.is_some() || desc.set.is_some();
            if let Some(v) = &desc.value {
                if let Some(cell) = obj.borrow().mapped_cell(key) {
                    cell.borrow_mut().value = v.clone();
                }
            }
            if accessor || desc.writable == Some(false) {
                let current = obj
                    .borrow()
                    .mapped_cell(key)
                    .map(|c| c.borrow().value.clone());
                obj.borrow_mut().unmap_argument(key);
                if let (Some(v), false) = (current, accessor) {
                    if let Some(p) = obj.borrow_mut().props_mut().get_mut(key) {
                        p.value = crate::object::PropValue::Value(v);
                    }
                }
            }
        }
        // A typed-array element is not an ordinary property: defining one
        // writes through to the buffer.
        if obj.borrow().class.is_typed_array() && crate::value::is_element_key(key) {
            {
                // A key that spells a number but names no element -- `-1`,
                // `1.5`, or an index past the end -- names no property that
                // could be defined.
                let index = match key {
                    PropKey::Index(i) if (*i as usize) < self.typed_array_length(obj) => {
                        *i as usize
                    }
                    _ => return self.reject(throw_on_failure, "the index is out of range"),
                };
                if desc.get.is_some() || desc.set.is_some() {
                    return self.reject(
                        throw_on_failure,
                        "a typed array element cannot be an accessor",
                    );
                }
                for (written, required) in [
                    (desc.configurable, true),
                    (desc.enumerable, true),
                    (desc.writable, true),
                ] {
                    if written == Some(!required) {
                        return self.reject(
                            throw_on_failure,
                            "a typed array element is writable, enumerable and configurable",
                        );
                    }
                }
                if let Some(v) = desc.value.clone() {
                    self.typed_array_set(obj, index, &v)?;
                }
                return Ok(true);
            }
        }
        // The array length is a non-configurable data property. Coercion
        // can change the receiver, so re-read the flags only afterwards.
        match key {
            PropKey::Str(name) if name.eq_str("length") && obj.borrow().array().is_some() => {
                let next = desc
                    .value
                    .as_ref()
                    .map(|v| self.array_length_value(v))
                    .transpose()?;
                let (len, writable) = {
                    let o = obj.borrow();
                    let a = o.array().expect("array receiver");
                    (a.length, a.length_writable)
                };
                if desc.configurable == Some(true)
                    || desc.enumerable == Some(true)
                    || desc.get.is_some()
                    || desc.set.is_some()
                    || (!writable
                        && (desc.writable == Some(true) || next.is_some_and(|n| n != len)))
                {
                    return self.reject(throw_on_failure, "invalid array length descriptor");
                }
                let ok = match next {
                    Some(n) if n != len => self.resize_array(obj, n, false)?,
                    _ => true,
                };
                // A blocked shrink still commits the requested write lock.
                if desc.writable == Some(false) {
                    obj.borrow_mut()
                        .array_mut()
                        .expect("array receiver")
                        .length_writable = false;
                }
                return if ok {
                    Ok(true)
                } else {
                    self.reject(
                        throw_on_failure,
                        "cannot shorten the array past a non-configurable element",
                    )
                };
            }
            PropKey::Index(i)
                if *i != u32::MAX
                    && obj
                        .borrow()
                        .array()
                        .is_some_and(|a| *i >= a.length && !a.length_writable) =>
            {
                return self.reject(
                    throw_on_failure,
                    "cannot extend an array with read-only length",
                );
            }
            _ => {}
        }

        let current = self.get_own_property(obj, key)?;
        let Some(current) = current else {
            if !self.is_extensible(obj)? {
                return self.reject(throw_on_failure, "the object is not extensible");
            }
            self.define_own(obj, key.clone(), desc.to_property(None));
            return Ok(true);
        };

        // A non-configurable property admits almost no change.
        if !current.flags.configurable() {
            if desc.configurable == Some(true) {
                return self.reject(throw_on_failure, "the property is not configurable");
            }
            if let Some(e) = desc.enumerable {
                if e != current.flags.enumerable() {
                    return self.reject(throw_on_failure, "the property is not configurable");
                }
            }
            let becoming_accessor = desc.get.is_some() || desc.set.is_some();
            if becoming_accessor != current.is_accessor()
                && (becoming_accessor || desc.value.is_some() || desc.writable.is_some())
            {
                return self.reject(throw_on_failure, "the property is not configurable");
            }
            if let PropValue::Accessor(old) = &current.value {
                for (requested, existing) in [(&desc.get, &old.get), (&desc.set, &old.set)] {
                    if requested.as_ref().is_some_and(|v| {
                        !Value::same_value(v, existing.as_ref().unwrap_or(&Value::Undefined))
                    }) {
                        return self.reject(throw_on_failure, "the accessor is not configurable");
                    }
                }
            }
            if !current.is_accessor() && !current.flags.writable() {
                if desc.writable == Some(true) {
                    return self.reject(throw_on_failure, "the property is not writable");
                }
                if let Some(v) = &desc.value {
                    let same = current.as_data().is_some_and(|c| Value::same_value(c, v));
                    if !same {
                        return self.reject(throw_on_failure, "the property is not writable");
                    }
                }
            }
        }

        self.define_own(obj, key.clone(), desc.to_property(Some(&current)));
        Ok(true)
    }

    fn reject(&mut self, throw: bool, message: &str) -> JsResult<bool> {
        if throw {
            return self.throw_type(message);
        }
        Ok(false)
    }

    /// `[[Delete]]`.
    pub fn delete_property(
        &mut self,
        obj: &Gc<JsObject>,
        key: &PropKey,
        throw_on_failure: bool,
    ) -> JsResult<bool> {
        if matches!(obj.borrow().data, ObjectData::Proxy(_)) {
            return self.proxy_delete(obj, key, throw_on_failure);
        }
        // An integer-indexed exotic can grow while a sort comparator is running.
        // Query the live view at deletion, not the length captured by the caller.
        if obj.borrow().class.is_typed_array() && crate::value::is_element_key(key) {
            let present =
                matches!(key,PropKey::Index(i) if (*i as usize)<self.typed_array_length(obj));
            if present && throw_on_failure {
                return self.throw_type("cannot delete a typed array element");
            }
            return Ok(!present);
        }
        // Deleting a mapped argument ends the sharing: the parameter keeps
        // its value, and the property goes as any other would.
        if obj.borrow().mapped_cell(key).is_some() {
            obj.borrow_mut().unmap_argument(key);
        }
        // A dense element is always configurable.
        if let PropKey::Index(i) = key {
            let mut o = obj.borrow_mut();
            if let Some(arr) = o.array_mut() {
                if arr.dense {
                    let idx = *i as usize;
                    if idx < arr.elements.len() {
                        // Deleting leaves a hole, and `length` does not move, so
                        // the dense form can no longer describe the array --
                        // even at the end, where the hole is still observable.
                        let spill: Vec<Value> = core::mem::take(&mut arr.elements);
                        arr.dense = false;
                        drop(o);
                        for (n, v) in spill.into_iter().enumerate() {
                            if n != idx {
                                obj.borrow_mut().props_mut().insert(
                                    PropKey::Index(n as u32),
                                    Property::data(v, PropFlags::C_W_E),
                                );
                            }
                        }
                        return Ok(true);
                    }
                    return Ok(true);
                }
            }
        }
        // Include virtual own properties such as the non-configurable
        // array length and boxed string indices.
        let existing = obj.borrow().get_own(key);
        match existing {
            None => Ok(true),
            Some(p) if p.flags.configurable() => {
                obj.borrow_mut().props_mut().remove(key);
                Ok(true)
            }
            Some(_) => {
                if throw_on_failure {
                    let k = self.key_text(key);
                    self.throw_type(&format!(
                        "cannot delete the non-configurable property '{k}'"
                    ))
                } else {
                    Ok(false)
                }
            }
        }
    }

    /// Render a key for an error message.
    pub fn key_text(&self, key: &PropKey) -> String {
        match key {
            PropKey::Index(i) => i.to_string(),
            PropKey::Str(s) => s.to_string_lossy(),
            PropKey::Sym(s) => format!(
                "Symbol({})",
                s.description
                    .as_ref()
                    .map(|d| d.to_string_lossy())
                    .unwrap_or_default()
            ),
        }
    }

    // ---- operators ---------------------------------------------------------

    /// The `+` operator, which is string concatenation when either operand
    /// becomes a string.
    pub fn op_add(&mut self, a: &Value, b: &Value) -> JsResult<Value> {
        // Fast path: two integers that do not overflow.
        if let (Value::Int(x), Value::Int(y)) = (a, b) {
            if let Some(sum) = x.checked_add(*y) {
                return Ok(Value::Int(sum));
            }
            return Ok(Value::Float(*x as f64 + *y as f64));
        }

        // Any other pair of numbers adds directly too: neither side can have
        // a `valueOf` to call, so there is nothing for the general path below
        // to discover.
        if let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) {
            return Ok(Value::number(x + y));
        }

        if let (Value::Str(s), Value::Int(n)) | (Value::Int(n), Value::Str(s)) = (a, b) {
            if s.len() <= 32 {
                return Ok(Value::Str(self.join_integer(s, *n, a.is_string())));
            }
        }

        let pa = self.to_primitive(a, Hint::Default)?;
        let pb = self.to_primitive(b, Hint::Default)?;

        if pa.is_string() || pb.is_string() {
            if let (Value::Str(s), Value::Int(n)) | (Value::Int(n), Value::Str(s)) = (&pa, &pb) {
                if pa.is_string() && s.len() <= 32 && (0..64).contains(n) {
                    return Ok(Value::Str(self.decimal_name(s, *n)));
                }
                return match JsString::concat_integer(s, *n, pa.is_string()) {
                    Some(v) => Ok(Value::Str(v)),
                    None => self.throw_range("the concatenated string is too long"),
                };
            }
            let sa = self.to_js_string(&pa)?;
            let sb = self.to_js_string(&pb)?;
            if sa.len() + sb.len() > crate::string::MAX_LENGTH {
                return self.throw_range("the concatenated string is too long");
            }
            return Ok(Value::Str(JsString::concat(&sa, &sb)));
        }

        let na = self.to_numeric(&pa)?;
        let nb = self.to_numeric(&pb)?;
        match (&na, &nb) {
            (Value::BigInt(x), Value::BigInt(y)) => Ok(Value::bigint(BigInt::add(x, y))),
            (Value::BigInt(_), _) | (_, Value::BigInt(_)) => {
                self.throw_type("cannot mix BigInt and other types")
            }
            _ => Ok(Value::number(na.as_f64().unwrap() + nb.as_f64().unwrap())),
        }
    }

    /// The arithmetic operators other than `+`.
    pub fn op_arith(&mut self, op: ArithOp, a: &Value, b: &Value) -> JsResult<Value> {
        // Two integers that do not overflow, as `op_add` already does for
        // `+`. Division and the rest are float arithmetic whatever the
        // operands, so they fall through.
        if let (Value::Int(x), Value::Int(y)) = (a, b) {
            let (x, y) = (*x, *y);
            let exact = match op {
                ArithOp::Sub => x.checked_sub(y),
                ArithOp::Mul => x.checked_mul(y),
                // Division and remainder answer only when the result is an
                // integer, which rules out an infinity and a negative zero.
                // `checked_rem` rather than `%`: the remainder of `i32::MIN`
                // by `-1` overflows.
                ArithOp::Div if y != 0 && x.checked_rem(y) == Some(0) && !(x == 0 && y < 0) => {
                    x.checked_div(y)
                }
                ArithOp::Mod if y != 0 => match x.checked_rem(y) {
                    Some(0) if x < 0 => None,
                    other => other,
                },
                _ => None,
            };
            if let Some(v) = exact {
                return Ok(Value::Int(v));
            }
        }
        // Two numbers go straight to the arithmetic, which is what almost
        // every one of these is.
        if let (Some(x), Some(y)) = (a.as_f64(), b.as_f64()) {
            return Ok(Value::number(match op {
                ArithOp::Sub => x - y,
                ArithOp::Mul => x * y,
                ArithOp::Div => x / y,
                ArithOp::Mod => fmath::rem(x, y),
                ArithOp::Pow => js_pow(x, y),
            }));
        }
        let na = self.to_numeric(a)?;
        let nb = self.to_numeric(b)?;
        match (&na, &nb) {
            (Value::BigInt(x), Value::BigInt(y)) => {
                let r = match op {
                    ArithOp::Sub => BigInt::sub(x, y),
                    ArithOp::Mul => BigInt::mul(x, y),
                    ArithOp::Div => match BigInt::divrem(x, y) {
                        Some((q, _)) => q,
                        None => return self.throw_range("division by zero"),
                    },
                    ArithOp::Mod => match BigInt::divrem(x, y) {
                        Some((_, r)) => r,
                        None => return self.throw_range("division by zero"),
                    },
                    ArithOp::Pow => match x.pow(y) {
                        Some(p) => p,
                        None => return self.throw_range("a BigInt exponent must not be negative"),
                    },
                };
                Ok(Value::bigint(r))
            }
            (Value::BigInt(_), _) | (_, Value::BigInt(_)) => {
                self.throw_type("cannot mix BigInt and other types")
            }
            _ => {
                let x = na.as_f64().unwrap();
                let y = nb.as_f64().unwrap();
                Ok(Value::number(match op {
                    ArithOp::Sub => x - y,
                    ArithOp::Mul => x * y,
                    ArithOp::Div => x / y,
                    ArithOp::Mod => fmath::rem(x, y),
                    ArithOp::Pow => js_pow(x, y),
                }))
            }
        }
    }

    /// Unary `-`.
    pub fn op_neg(&mut self, v: &Value) -> JsResult<Value> {
        let n = self.to_numeric(v)?;
        match &n {
            Value::BigInt(b) => Ok(Value::bigint(b.neg())),
            _ => Ok(Value::number(-n.as_f64().unwrap())),
        }
    }

    /// The bitwise binary operators.
    pub fn op_bitwise(&mut self, op: BitOp, a: &Value, b: &Value) -> JsResult<Value> {
        // Two integers are what a bitwise operator almost always gets, and
        // they need no conversion at all.
        if let (Value::Int(x), Value::Int(y)) = (a, b) {
            let (x, y) = (*x, *y);
            return Ok(match op {
                BitOp::And => Value::Int(x & y),
                BitOp::Or => Value::Int(x | y),
                BitOp::Xor => Value::Int(x ^ y),
                // Only the low five bits of the shift count are used.
                BitOp::Shl => Value::Int(x.wrapping_shl(y as u32 & 31)),
                BitOp::Shr => Value::Int(x.wrapping_shr(y as u32 & 31)),
                BitOp::UShr => Value::number(((x as u32).wrapping_shr(y as u32 & 31)) as f64),
            });
        }
        let na = self.to_numeric(a)?;
        let nb = self.to_numeric(b)?;
        if let (Value::BigInt(x), Value::BigInt(y)) = (&na, &nb) {
            let r = match op {
                BitOp::And => BigInt::bitand(x, y),
                BitOp::Or => BigInt::bitor(x, y),
                BitOp::Xor => BigInt::bitxor(x, y),
                BitOp::Shl => match y.to_i64() {
                    Some(n) => x.shl(n),
                    None => return self.throw_range("BigInt shift count is out of range"),
                },
                BitOp::Shr => match y.to_i64() {
                    Some(n) => x.shr(n),
                    None => return self.throw_range("BigInt shift count is out of range"),
                },
                // `>>>` has no BigInt form, since BigInts have no fixed width.
                BitOp::UShr => return self.throw_type("BigInts have no unsigned right shift"),
            };
            return Ok(Value::bigint(r));
        }
        if na.is_bigint() || nb.is_bigint() {
            return self.throw_type("cannot mix BigInt and other types");
        }
        let x = f64_to_int32(na.as_f64().unwrap());
        let y = f64_to_int32(nb.as_f64().unwrap());
        Ok(match op {
            BitOp::And => Value::Int(x & y),
            BitOp::Or => Value::Int(x | y),
            BitOp::Xor => Value::Int(x ^ y),
            // Only the low five bits of the shift count are used.
            BitOp::Shl => Value::Int(x.wrapping_shl(y as u32 & 31)),
            BitOp::Shr => Value::Int(x.wrapping_shr(y as u32 & 31)),
            BitOp::UShr => Value::number(((x as u32).wrapping_shr(y as u32 & 31)) as f64),
        })
    }

    /// `~`.
    pub fn op_bitnot(&mut self, v: &Value) -> JsResult<Value> {
        let n = self.to_numeric(v)?;
        match &n {
            Value::BigInt(b) => Ok(Value::bigint(b.bitnot())),
            _ => Ok(Value::Int(!f64_to_int32(n.as_f64().unwrap()))),
        }
    }

    /// Abstract relational comparison, shared by `<`, `>`, `<=` and `>=`.
    ///
    /// Returns `None` for the undefined result an operand of `NaN` produces.
    pub fn compare(&mut self, a: &Value, b: &Value) -> JsResult<Option<core::cmp::Ordering>> {
        // Two numbers are the overwhelmingly common case and neither can have
        // a `valueOf` to call, so the general path below -- which allocates a
        // primitive for each side -- is skipped entirely.
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => return Ok(Some(x.cmp(y))),
            (Value::Int(_) | Value::Float(_), Value::Int(_) | Value::Float(_)) => {
                let (x, y) = (
                    a.as_f64().unwrap_or(f64::NAN),
                    b.as_f64().unwrap_or(f64::NAN),
                );
                if x.is_nan() || y.is_nan() {
                    return Ok(None);
                }
                return Ok(x.partial_cmp(&y));
            }
            _ => {}
        }

        let pa = self.to_primitive(a, Hint::Number)?;
        let pb = self.to_primitive(b, Hint::Number)?;

        if let (Value::Str(x), Value::Str(y)) = (&pa, &pb) {
            return Ok(Some(x.compare(y)));
        }

        // Mixed BigInt and number comparisons are exact, not rounded.
        match (&pa, &pb) {
            (Value::BigInt(x), Value::BigInt(y)) => {
                return Ok(Some(BigInt::compare(x, y)));
            }
            (Value::BigInt(x), Value::Str(y)) => {
                return Ok(string_integer(y).map(|v| BigInt::compare(x, &v)))
            }
            (Value::Str(x), Value::BigInt(y)) => {
                return Ok(string_integer(x).map(|v| BigInt::compare(&v, y)))
            }
            (Value::BigInt(x), _) => {
                let y = self.to_number(&pb)?;
                return Ok(compare_bigint_f64(x, y));
            }
            (_, Value::BigInt(y)) => {
                let x = self.to_number(&pa)?;
                return Ok(compare_bigint_f64(y, x).map(|o| o.reverse()));
            }
            _ => {}
        }

        let x = self.to_number(&pa)?;
        let y = self.to_number(&pb)?;
        if x.is_nan() || y.is_nan() {
            return Ok(None);
        }
        Ok(x.partial_cmp(&y))
    }

    /// Abstract equality (`==`).
    pub fn loose_equals(&mut self, a: &Value, b: &Value) -> JsResult<bool> {
        use Value::*;
        match (a, b) {
            // Same type: strict equality.
            (Undefined | Uninitialized, Undefined | Uninitialized) => Ok(true),
            (Null, Null) => Ok(true),
            (Undefined | Uninitialized, Null) | (Null, Undefined | Uninitialized) => Ok(true),
            (Int(_) | Float(_), Int(_) | Float(_)) => Ok(Value::strict_equals(a, b)),
            (Str(x), Str(y)) => Ok(x.equals(y)),
            (Bool(x), Bool(y)) => Ok(x == y),
            (Sym(_), Sym(_)) => Ok(Value::strict_equals(a, b)),
            (BigInt(x), BigInt(y)) => Ok(x == y),
            (Object(x), Object(y)) => Ok(Gc::ptr_eq(x, y)),

            // Number and string.
            (Int(_) | Float(_), Str(s)) => {
                let n = string_to_number(s);
                Ok(a.as_f64().unwrap() == n)
            }
            (Str(s), Int(_) | Float(_)) => {
                let n = string_to_number(s);
                Ok(n == b.as_f64().unwrap())
            }

            // BigInt and string.
            (BigInt(x), Str(s)) | (Str(s), BigInt(x)) => Ok(match string_integer(s) {
                Some(y) => **x == y,
                None => false,
            }),

            // BigInt and number: exact.
            (BigInt(x), Int(_) | Float(_)) => {
                Ok(compare_bigint_f64(x, b.as_f64().unwrap()) == Some(core::cmp::Ordering::Equal))
            }
            (Int(_) | Float(_), BigInt(y)) => {
                Ok(compare_bigint_f64(y, a.as_f64().unwrap()) == Some(core::cmp::Ordering::Equal))
            }

            // Booleans convert to numbers first.
            (Bool(_), _) => {
                let n = Value::number(self.to_number(a)?);
                self.loose_equals(&n, b)
            }
            (_, Bool(_)) => {
                let n = Value::number(self.to_number(b)?);
                self.loose_equals(a, &n)
            }

            // An object compares by its primitive value, except against
            // null/undefined, which is always false.
            (Object(_), Undefined | Uninitialized | Null)
            | (Undefined | Uninitialized | Null, Object(_)) => Ok(false),
            (Object(_), _) => {
                let p = self.to_primitive(a, Hint::Default)?;
                self.loose_equals(&p, b)
            }
            (_, Object(_)) => {
                let p = self.to_primitive(b, Hint::Default)?;
                self.loose_equals(a, &p)
            }

            _ => Ok(false),
        }
    }

    /// `instanceof`, including the `Symbol.hasInstance` protocol.
    pub fn instance_of(&mut self, value: &Value, target: &Value) -> JsResult<bool> {
        if !target.is_object() {
            return self.throw_type("the right operand of 'instanceof' is not an object");
        }
        let has_instance = self.get_property(
            target,
            &PropKey::Sym(self.well_known.get(WellKnownSymbol::HasInstance).clone()),
        )?;
        if !has_instance.is_nullish() {
            if !self.is_callable(&has_instance) {
                return self.throw_type("Symbol.hasInstance is not a function");
            }
            let r = self.call(has_instance, target.clone(), core::slice::from_ref(value))?;
            return Ok(r.to_boolean());
        }
        if !self.is_callable(target) {
            return self.throw_type("the right operand of 'instanceof' is not callable");
        }
        self.ordinary_has_instance(value, target)
    }

    /// `OrdinaryHasInstance`: walk the value's prototype chain looking for the
    /// constructor's `prototype`.
    pub fn ordinary_has_instance(&mut self, value: &Value, target: &Value) -> JsResult<bool> {
        let Value::Object(obj) = value else {
            return Ok(false);
        };
        // A bound function defers to its target.
        if let Value::Object(t) = target {
            let bound = match &t.borrow().data {
                ObjectData::Function(FunctionData::Bound { target, .. }) => Some(target.clone()),
                _ => None,
            };
            if let Some(inner) = bound {
                return self.instance_of(value, &inner);
            }
        }
        let proto = self.get_property(target, &PropKey::Str(self.names.prototype.clone()))?;
        let Value::Object(proto) = proto else {
            return self.throw_type("the 'prototype' of the right operand is not an object");
        };
        let mut current = self.get_prototype_of(obj)?;
        while let Some(p) = current {
            if Gc::ptr_eq(&p, &proto) {
                return Ok(true);
            }
            if matches!(p.borrow().data, ObjectData::Proxy(_)) && !self.tick() {
                return Err(self.instruction_limit());
            }
            current = self.get_prototype_of(&p)?;
        }
        Ok(false)
    }
}

/// The arithmetic operators handled by [`Context::op_arith`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArithOp {
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
}

/// The bitwise and shift operators handled by [`Context::op_bitwise`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BitOp {
    And,
    Or,
    Xor,
    Shl,
    Shr,
    UShr,
}

/// `**`, which differs from `f64::powf` for a `NaN` base with a zero exponent
/// and for the `+/-1 ** +/-Infinity` cases.
pub fn js_pow(x: f64, y: f64) -> f64 {
    if y.is_nan() {
        return f64::NAN;
    }
    if y == 0.0 {
        // Even `NaN ** 0` is 1.
        return 1.0;
    }
    if (x == 1.0 || x == -1.0) && y.is_infinite() {
        // Unlike C's `pow`, these are NaN in JavaScript.
        return f64::NAN;
    }
    fmath::pow(x, y)
}

/// `ToInt32`, with the modular wrap-around the spec defines for values outside
/// the 32-bit range.
pub fn f64_to_int32(n: f64) -> i32 {
    if !n.is_finite() || n == 0.0 {
        return 0;
    }
    let t = fmath::trunc(n);
    // Reduce modulo 2^32 into the signed range.
    let m = fmath::rem(t, 4294967296.0);
    let m = if m < 0.0 { m + 4294967296.0 } else { m };
    if m >= 2147483648.0 {
        (m - 4294967296.0) as i32
    } else {
        m as i32
    }
}

/// `StringToNumber`: the whole string must parse, with whitespace allowed at
/// either end and an empty string meaning zero.
pub fn string_to_number(s: &JsStr) -> f64 {
    let text = s.to_string_lossy();
    let trimmed = text.trim_matches(|c: char| {
        crate::unicode::is_white_space(c as u32) || crate::unicode::is_line_terminator(c as u32)
    });
    if trimmed.is_empty() {
        return 0.0;
    }
    match dtoa::scan_number(trimmed, dtoa::NumberSyntax::string_numeric()) {
        // Trailing characters make the whole string invalid.
        Some(scanned) if scanned.len == trimmed.len() && !scanned.bigint => scanned.value,
        _ => f64::NAN,
    }
}

fn string_integer(text: &JsStr) -> Option<BigInt> {
    let s = text.to_string_lossy();
    let trimmed = s.trim_matches(|c: char| {
        crate::unicode::is_white_space(c as u32) || crate::unicode::is_line_terminator(c as u32)
    });
    if trimmed.is_empty() {
        Some(BigInt::zero())
    } else {
        parse_bigint_literal(trimmed)
    }
}

/// Parse the `StringIntegerLiteral` grammar that `BigInt(string)` accepts.
fn parse_bigint_literal(s: &str) -> Option<BigInt> {
    let (radix, body) = if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        (16, rest)
    } else if let Some(rest) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        (8, rest)
    } else if let Some(rest) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        (2, rest)
    } else {
        (10, s)
    };
    if body.is_empty() {
        return None;
    }
    // A sign is only allowed on a decimal literal.
    if radix != 10 && (body.starts_with('+') || body.starts_with('-')) {
        return None;
    }
    BigInt::parse_radix(body, radix)
}

/// Compare a BigInt with a double exactly, without rounding either side.
///
/// Returns `None` when the double is `NaN`, which makes every comparison false.
fn compare_bigint_f64(a: &BigInt, b: f64) -> Option<core::cmp::Ordering> {
    use core::cmp::Ordering;
    if b.is_nan() {
        return None;
    }
    if b.is_infinite() {
        return Some(if b > 0.0 {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    // Split the double into its integral and fractional parts: comparing the
    // BigInt against the integral part decides the result unless they are equal,
    // in which case the fraction breaks the tie.
    let truncated = fmath::trunc(b);
    let fraction = b - truncated;
    let as_bigint = BigInt::from_f64(truncated)?;
    Some(match BigInt::compare(a, &as_bigint) {
        Ordering::Equal => {
            if fraction > 0.0 {
                Ordering::Less
            } else if fraction < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        other => other,
    })
}

/// A shared scratch builder used by the string-producing operators.
pub(crate) fn _unused_builder() -> StringBuilder {
    StringBuilder::new()
}
