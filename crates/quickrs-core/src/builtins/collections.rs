//! `Map`, `Set`, `WeakMap` and `WeakSet`.
//!
//! Insertion order is observable through iteration, so entries live in a vector
//! and a hash index points into it. Deleting tombstones the slot rather than
//! removing it, because an iterator may already be positioned past that point
//! and the specification requires it to continue correctly.

use crate::context::Context;
use crate::gc::Gc;
use crate::names::WellKnownSymbol;
use crate::object::{map_key, ClassId, JsObject, MapData, ObjectData, PropFlags};
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    install_one(ctx, Kind::Map);
    install_one(ctx, Kind::Set);
    install_one(ctx, Kind::WeakMap);
    install_one(ctx, Kind::WeakSet);
    install_iterator_prototypes(ctx);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Map,
    Set,
    WeakMap,
    WeakSet,
}

impl Kind {
    fn from_magic(m: i32) -> Kind {
        match m {
            0 => Kind::Map,
            1 => Kind::Set,
            2 => Kind::WeakMap,
            _ => Kind::WeakSet,
        }
    }

    fn magic(self) -> i32 {
        match self {
            Kind::Map => 0,
            Kind::Set => 1,
            Kind::WeakMap => 2,
            Kind::WeakSet => 3,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Kind::Map => "Map",
            Kind::Set => "Set",
            Kind::WeakMap => "WeakMap",
            Kind::WeakSet => "WeakSet",
        }
    }

    fn class(self) -> ClassId {
        match self {
            Kind::Map => ClassId::Map,
            Kind::Set => ClassId::Set,
            Kind::WeakMap => ClassId::WeakMap,
            Kind::WeakSet => ClassId::WeakSet,
        }
    }

    /// True for the two that store a value alongside the key.
    fn keyed(self) -> bool {
        matches!(self, Kind::Map | Kind::WeakMap)
    }

    fn weak(self) -> bool {
        matches!(self, Kind::WeakMap | Kind::WeakSet)
    }
}

fn install_one(ctx: &mut Context, kind: Kind) {
    let base = ctx.intrinsics.object_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(kind.class(), base));

    let m = kind.magic();
    ctx.define_method(&proto, "has", has, 1, m);
    ctx.define_method(&proto, "delete", delete, 1, m);
    if kind.keyed() {
        ctx.define_method(&proto, "get", get, 1, m);
        ctx.define_method(&proto, "set", add, 2, m);
    } else {
        ctx.define_method(&proto, "add", add, 1, m);
    }

    // The weak collections are deliberately not iterable and have no size.
    if !kind.weak() {
        ctx.define_method(&proto, "clear", clear, 0, m);
        ctx.define_method(&proto, "forEach", for_each, 1, m);
        ctx.define_accessor(&proto, "size", Some(size), None);
        ctx.define_method(&proto, "keys", iterator_method, 0, m * 4 + ITER_KEYS);
        ctx.define_method(&proto, "values", iterator_method, 0, m * 4 + ITER_VALUES);
        ctx.define_method(&proto, "entries", iterator_method, 0, m * 4 + ITER_ENTRIES);

        // `Map`'s default iterator is `entries`; `Set`'s is `values`.
        let default = if kind == Kind::Map {
            "entries"
        } else {
            "values"
        };
        let f = proto
            .borrow()
            .get_own(&PropKey::from_string(&ctx.intern(default)))
            .and_then(|p| p.as_data().cloned())
            .expect("just installed");
        let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
        ctx.define_own(
            &proto,
            PropKey::Sym(sym),
            crate::object::Property::data(f, PropFlags::C_W),
        );
    }

    if kind == Kind::Set {
        for (name, magic) in [
            ("union", UNION),
            ("intersection", INTERSECTION),
            ("difference", DIFFERENCE),
            ("symmetricDifference", SYMMETRIC_DIFFERENCE),
            ("isSubsetOf", IS_SUBSET_OF),
            ("isSupersetOf", IS_SUPERSET_OF),
            ("isDisjointFrom", IS_DISJOINT_FROM),
        ] {
            ctx.define_method(&proto, name, set_operation, 1, magic);
        }
    }

    super::set_to_string_tag(ctx, &proto, kind.name());
    ctx.new_constructor(kind.name(), constructor, 0, &proto, m);

    match kind {
        Kind::Map => ctx.intrinsics.map_prototype = Some(proto),
        Kind::Set => ctx.intrinsics.set_prototype = Some(proto),
        Kind::WeakMap => ctx.intrinsics.weak_map_prototype = Some(proto),
        Kind::WeakSet => ctx.intrinsics.weak_set_prototype = Some(proto),
    }
}

fn prototype_for(ctx: &Context, kind: Kind) -> Option<Gc<JsObject>> {
    match kind {
        Kind::Map => ctx.intrinsics.map_prototype.clone(),
        Kind::Set => ctx.intrinsics.set_prototype.clone(),
        Kind::WeakMap => ctx.intrinsics.weak_map_prototype.clone(),
        Kind::WeakSet => ctx.intrinsics.weak_set_prototype.clone(),
    }
}

fn constructor(ctx: &mut Context, _this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    if !ctx.is_constructing() {
        return ctx.throw_type(&format!("{} requires 'new'", kind.name()));
    }
    let proto = prototype_for(ctx, kind);
    let proto = ctx.prototype_from_new_target(proto)?;
    let obj = ctx.alloc_object(JsObject::with_data(
        kind.class(),
        proto,
        ObjectData::Map(MapData {
            weak: kind.weak(),
            ..MapData::default()
        }),
    ));

    // An iterable argument seeds the collection.
    if let Some(iterable) = args.first() {
        if !iterable.is_nullish() {
            let items = ctx.iterate_to_vec(iterable)?;
            for item in items {
                if kind.keyed() {
                    let k = ctx.get_property(&item, &PropKey::Index(0))?;
                    let v = ctx.get_property(&item, &PropKey::Index(1))?;
                    insert(ctx, &obj, k, v, kind)?;
                } else {
                    insert(ctx, &obj, item.clone(), item, kind)?;
                }
            }
        }
    }
    Ok(Value::Object(obj))
}

/// Check that `this` is the right kind of collection and return it.
fn this_collection(ctx: &mut Context, this: &Value, kind: Kind) -> JsResult<Gc<JsObject>> {
    let Value::Object(o) = this else {
        return ctx.throw_type(&format!("not a {}", kind.name()));
    };
    let ok = o.borrow().class == kind.class() && matches!(o.borrow().data, ObjectData::Map(_));
    if !ok {
        return ctx.throw_type(&format!("not a {}", kind.name()));
    }
    Ok(o.clone())
}

/// A weak collection rejects a key that cannot be held weakly.
fn check_weak_key(ctx: &mut Context, kind: Kind, key: &Value) -> JsResult<()> {
    // A registered symbol lives as long as the realm, so holding one weakly
    // would never release anything; the specification rejects it outright.
    let holdable = key.is_object() || matches!(key, Value::Sym(s) if !ctx.is_registered_symbol(s));
    if kind.weak() && !holdable {
        // Upstream's wording, which its own tests compare against.
        return ctx.throw_type(&format!("invalid value used as {} key", kind.name()));
    }
    Ok(())
}

fn insert(
    ctx: &mut Context,
    obj: &Gc<JsObject>,
    key: Value,
    value: Value,
    kind: Kind,
) -> JsResult<()> {
    check_weak_key(ctx, kind, &key)?;
    let hash = map_key(&key);
    let mut b = obj.borrow_mut();
    let ObjectData::Map(m) = &mut b.data else {
        return Ok(());
    };
    // Re-setting an existing key updates the value and keeps its position.
    if let Some(&i) = m.index.get(&hash) {
        if let Some(Some(entry)) = m.entries.get_mut(i) {
            entry.1 = value;
            return Ok(());
        }
    }
    m.index.insert(hash, m.entries.len());
    m.entries.push(Some((key, value)));
    m.live += 1;
    Ok(())
}

fn add(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let key = args.first().cloned().unwrap_or(Value::Undefined);
    let value = if kind.keyed() {
        args.get(1).cloned().unwrap_or(Value::Undefined)
    } else {
        key.clone()
    };
    // `-0` is stored as `+0`, which is what `SameValueZero` requires.
    let key = canonicalize(key);
    insert(ctx, &obj, key, value, kind)?;
    Ok(this.clone())
}

fn get(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let hash = map_key(args.first().unwrap_or(&Value::Undefined));
    let b = obj.borrow();
    let ObjectData::Map(m) = &b.data else {
        return Ok(Value::Undefined);
    };
    Ok(m.index
        .get(&hash)
        .and_then(|&i| m.entries.get(i))
        .and_then(|slot| slot.as_ref())
        .map(|e| e.1.clone())
        .unwrap_or(Value::Undefined))
}

fn has(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let hash = map_key(args.first().unwrap_or(&Value::Undefined));
    let b = obj.borrow();
    let ObjectData::Map(m) = &b.data else {
        return Ok(Value::Bool(false));
    };
    Ok(Value::Bool(
        m.index
            .get(&hash)
            .and_then(|&i| m.entries.get(i))
            .is_some_and(|slot| slot.is_some()),
    ))
}

fn delete(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let hash = map_key(args.first().unwrap_or(&Value::Undefined));
    let mut b = obj.borrow_mut();
    let ObjectData::Map(m) = &mut b.data else {
        return Ok(Value::Bool(false));
    };
    let Some(i) = m.index.remove(&hash) else {
        return Ok(Value::Bool(false));
    };
    // Tombstone rather than remove, so live iterators keep their positions.
    let existed = m.entries.get_mut(i).map(|slot| slot.take()).is_some();
    if existed {
        m.live -= 1;
    }
    Ok(Value::Bool(existed))
}

fn clear(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let mut b = obj.borrow_mut();
    if let ObjectData::Map(m) = &mut b.data {
        // Every slot is tombstoned so that iterators created before the clear
        // simply run out rather than seeing stale entries.
        for slot in m.entries.iter_mut() {
            *slot = None;
        }
        m.index.clear();
        m.live = 0;
    }
    Ok(Value::Undefined)
}

fn size(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a collection");
    };
    let b = o.borrow();
    let ObjectData::Map(m) = &b.data else {
        return ctx.throw_type("not a collection");
    };
    Ok(Value::number(m.live as f64))
}

fn for_each(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the callback must be callable");
    }
    let this_arg = args.get(1).cloned().unwrap_or(Value::Undefined);

    // Walk by index and re-read each time, since the callback may mutate the
    // collection.
    let mut i = 0;
    loop {
        let entry = {
            let b = obj.borrow();
            let ObjectData::Map(m) = &b.data else { break };
            if i >= m.entries.len() {
                break;
            }
            m.entries[i].clone()
        };
        i += 1;
        if let Some((k, v)) = entry {
            ctx.call(callback.clone(), this_arg.clone(), &[v, k, this.clone()])?;
        }
    }
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Iterators
// ---------------------------------------------------------------------------

const ITER_KEYS: i32 = 0;
const ITER_VALUES: i32 = 1;
const ITER_ENTRIES: i32 = 2;

fn iterator_method(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let kind = Kind::from_magic(magic / 4);
    let which = magic % 4;
    let obj = this_collection(ctx, this, kind)?;
    let proto = if kind == Kind::Map {
        ctx.intrinsics.map_iterator_prototype.clone()
    } else {
        ctx.intrinsics.set_iterator_prototype.clone()
    };
    let class = if kind == Kind::Map {
        ClassId::MapIterator
    } else {
        ClassId::SetIterator
    };
    let it = ctx.alloc_object(JsObject::with_data(class, proto, ObjectData::None));
    ctx.define_value(&it, "__target", Value::Object(obj), PropFlags::NONE);
    ctx.define_value(&it, "__index", Value::Int(0), PropFlags::WRITABLE);
    ctx.define_value(&it, "__kind", Value::Int(which), PropFlags::NONE);
    Ok(Value::Object(it))
}

fn install_iterator_prototypes(ctx: &mut Context) {
    let base = ctx.intrinsics.iterator_prototype.clone();
    for (class, tag) in [
        (ClassId::MapIterator, "Map Iterator"),
        (ClassId::SetIterator, "Set Iterator"),
    ] {
        let proto = ctx.alloc_object(JsObject::new(class, base.clone()));
        ctx.define_method(&proto, "next", iterator_next, 0, 0);
        super::set_to_string_tag(ctx, &proto, tag);
        if class == ClassId::MapIterator {
            ctx.intrinsics.map_iterator_prototype = Some(proto);
        } else {
            ctx.intrinsics.set_iterator_prototype = Some(proto);
        }
    }
}

fn iterator_next(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let target = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__target")))?;
    let index_name = PropKey::from_string(&ctx.intern("__index"));
    let index = ctx.get_property(this, &index_name)?;
    let which = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__kind")))?;
    let mut i = ctx.to_length(&index)? as usize;
    let which = ctx.to_int32(&which)?;

    let Value::Object(obj) = &target else {
        return ctx.throw_type("not a collection iterator");
    };

    // Skip tombstones left by `delete`.
    let entry = loop {
        let e = {
            let b = obj.borrow();
            let ObjectData::Map(m) = &b.data else {
                return ctx.throw_type("not a collection iterator");
            };
            if i >= m.entries.len() {
                break None;
            }
            m.entries[i].clone()
        };
        i += 1;
        if e.is_some() {
            break e;
        }
    };
    ctx.set_property(this, &index_name, Value::number(i as f64), true)?;

    let result = ctx.new_object();
    match entry {
        Some((k, v)) => {
            let value = match which {
                ITER_KEYS => k,
                ITER_VALUES => v,
                _ => Value::Object(ctx.new_array_from(vec![k, v])),
            };
            ctx.define_value(&result, "value", value, PropFlags::C_W_E);
            ctx.define_value(&result, "done", Value::Bool(false), PropFlags::C_W_E);
        }
        None => {
            ctx.define_value(&result, "value", Value::Undefined, PropFlags::C_W_E);
            ctx.define_value(&result, "done", Value::Bool(true), PropFlags::C_W_E);
        }
    }
    Ok(Value::Object(result))
}

// ---------------------------------------------------------------------------
// The set operations
// ---------------------------------------------------------------------------

const UNION: i32 = 0;
const INTERSECTION: i32 = 1;
const DIFFERENCE: i32 = 2;
const SYMMETRIC_DIFFERENCE: i32 = 3;
const IS_SUBSET_OF: i32 = 4;
const IS_SUPERSET_OF: i32 = 5;
const IS_DISJOINT_FROM: i32 = 6;

/// The other operand of a set operation: anything with `size`, `has` and
/// `keys`, which is what the specification calls a set-like object.
struct SetLike {
    size: f64,
    has: Value,
    keys: Value,
    object: Value,
}

/// `GetSetRecord`: read the three members a set-like must supply, in order.
fn set_record(ctx: &mut Context, v: &Value) -> JsResult<SetLike> {
    if !v.is_object() {
        return ctx.throw_type("not a set-like object");
    }
    let size_key = PropKey::from_string(&ctx.intern("size"));
    let raw = ctx.get_property(v, &size_key)?;
    if raw.is_undefined() {
        return ctx.throw_type("the set-like object has no size");
    }
    let size = ctx.to_number(&raw)?;
    if size.is_nan() {
        return ctx.throw_type("the set-like object's .size is not a number");
    }
    let size = crate::sys::fmath::trunc(size);
    if size < 0.0 {
        return ctx.throw_range("the set-like object's .size must not be negative");
    }
    let has = ctx.get_property(v, &PropKey::from_string(&ctx.intern("has")))?;
    if !ctx.is_callable(&has) {
        return ctx.throw_type("the set-like object has no callable 'has'");
    }
    let keys = ctx.get_property(v, &PropKey::from_string(&ctx.intern("keys")))?;
    if !ctx.is_callable(&keys) {
        return ctx.throw_type("the set-like object has no callable 'keys'");
    }
    Ok(SetLike {
        size,
        has,
        keys,
        object: v.clone(),
    })
}

/// Every live key of a `Set`, in insertion order.
fn set_keys(obj: &Gc<JsObject>) -> Vec<Value> {
    let b = obj.borrow();
    match &b.data {
        ObjectData::Map(m) => m
            .entries
            .iter()
            .filter_map(|e| e.as_ref().map(|(k, _)| k.clone()))
            .collect(),
        _ => Vec::new(),
    }
}

fn set_has(obj: &Gc<JsObject>, key: &Value) -> bool {
    let b = obj.borrow();
    match &b.data {
        ObjectData::Map(m) => m
            .index
            .get(&map_key(key))
            .is_some_and(|i| m.entries[*i].is_some()),
        _ => false,
    }
}

fn set_size(obj: &Gc<JsObject>) -> usize {
    let b = obj.borrow();
    match &b.data {
        ObjectData::Map(m) => m.live,
        _ => 0,
    }
}

/// Build the `Set` a set operation returns.
fn new_set(ctx: &mut Context, keys: Vec<Value>) -> JsResult<Value> {
    let proto = ctx.intrinsics.set_prototype.clone();
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::Set,
        proto,
        ObjectData::Map(MapData::default()),
    ));
    for k in keys {
        insert(ctx, &obj, k.clone(), k, Kind::Set)?;
    }
    Ok(Value::Object(obj))
}

/// Open the set-like's `keys()` iterator.
fn open_keys(
    ctx: &mut Context,
    other: &SetLike,
) -> JsResult<crate::builtins::iterator::IterRecord> {
    let iterator = ctx.call(other.keys.clone(), other.object.clone(), &[])?;
    if !iterator.is_object() {
        return ctx.throw_type("'keys' did not return an object");
    }
    crate::builtins::iterator::get_iterator_direct(ctx, iterator)
}

/// Pull one key, normalising `-0` as CanonicalizeKeyedCollectionKey does.
fn next_key(
    ctx: &mut Context,
    record: &crate::builtins::iterator::IterRecord,
) -> JsResult<Option<Value>> {
    let r = ctx.call(record.next.clone(), record.iterator.clone(), &[])?;
    if !r.is_object() {
        return ctx.throw_type("the iterator result is not an object");
    }
    let done = ctx.get_property(&r, &PropKey::Str(ctx.names.done.clone()))?;
    if done.to_boolean() {
        return Ok(None);
    }
    let v = ctx.get_property(&r, &PropKey::Str(ctx.names.value.clone()))?;
    Ok(Some(canonicalize(v)))
}

/// Drain a set-like's `keys()` iterator.
fn other_keys(ctx: &mut Context, other: &SetLike) -> JsResult<Vec<Value>> {
    let record = open_keys(ctx, other)?;
    let mut out = Vec::new();
    while let Some(v) = next_key(ctx, &record)? {
        out.push(v);
    }
    Ok(out)
}

/// `-0` is stored as `+0`, so that the two are one key.
// The guard, not the `Value::Float(0.0)` pattern clippy suggests: that pattern
// matches `-0.0` as well, by an equality rule a reader has to already know,
// and the sign of zero is the one thing this function is about.
#[allow(clippy::redundant_guards)]
fn canonicalize(v: Value) -> Value {
    match v {
        Value::Float(f) if f == 0.0 => Value::Int(0),
        other => other,
    }
}

fn set_operation(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let me = this_collection(ctx, this, Kind::Set)?;
    let other = set_record(ctx, args.first().unwrap_or(&Value::Undefined))?;

    match magic {
        UNION => {
            let mut keys = set_keys(&me);
            for k in other_keys(ctx, &other)? {
                keys.push(k);
            }
            new_set(ctx, keys)
        }

        INTERSECTION => {
            // Whichever side is smaller is the one iterated, so the work is
            // proportional to the smaller set.
            let mut keys = Vec::new();
            if (set_size(&me) as f64) <= other.size {
                for k in set_keys(&me) {
                    let found = ctx.call(
                        other.has.clone(),
                        other.object.clone(),
                        core::slice::from_ref(&k),
                    )?;
                    // `has` may have mutated this set, so the membership is
                    // rechecked before the key is kept.
                    if found.to_boolean() && set_has(&me, &k) {
                        keys.push(k);
                    }
                }
            } else {
                for k in other_keys(ctx, &other)? {
                    if set_has(&me, &k) {
                        keys.push(k);
                    }
                }
            }
            new_set(ctx, keys)
        }

        DIFFERENCE => {
            let mut keys = Vec::new();
            if (set_size(&me) as f64) <= other.size {
                for k in set_keys(&me) {
                    let found = ctx.call(
                        other.has.clone(),
                        other.object.clone(),
                        core::slice::from_ref(&k),
                    )?;
                    if !found.to_boolean() {
                        keys.push(k);
                    }
                }
            } else {
                let drop: Vec<Value> = other_keys(ctx, &other)?;
                for k in set_keys(&me) {
                    if !drop.iter().any(|d| Value::same_value_zero(d, &k)) {
                        keys.push(k);
                    }
                }
            }
            new_set(ctx, keys)
        }

        SYMMETRIC_DIFFERENCE => {
            let theirs = other_keys(ctx, &other)?;
            let mut keys: Vec<Value> = set_keys(&me)
                .into_iter()
                .filter(|k| !theirs.iter().any(|t| Value::same_value_zero(t, k)))
                .collect();
            for k in theirs {
                if !set_has(&me, &k) {
                    keys.push(k);
                }
            }
            new_set(ctx, keys)
        }

        IS_SUBSET_OF => {
            if (set_size(&me) as f64) > other.size {
                return Ok(Value::Bool(false));
            }
            for k in set_keys(&me) {
                let found = ctx.call(other.has.clone(), other.object.clone(), &[k])?;
                if !found.to_boolean() {
                    return Ok(Value::Bool(false));
                }
            }
            Ok(Value::Bool(true))
        }

        IS_SUPERSET_OF => {
            if (set_size(&me) as f64) < other.size {
                return Ok(Value::Bool(false));
            }
            // The first missing key settles it, and the iterator is closed
            // rather than drained.
            let record = open_keys(ctx, &other)?;
            while let Some(k) = next_key(ctx, &record)? {
                if !set_has(&me, &k) {
                    crate::builtins::iterator::close(ctx, &record.iterator, false)?;
                    return Ok(Value::Bool(false));
                }
            }
            Ok(Value::Bool(true))
        }

        _ => {
            if (set_size(&me) as f64) <= other.size {
                for k in set_keys(&me) {
                    let found = ctx.call(other.has.clone(), other.object.clone(), &[k])?;
                    if found.to_boolean() {
                        return Ok(Value::Bool(false));
                    }
                }
            } else {
                // The first shared key settles it.
                let record = open_keys(ctx, &other)?;
                while let Some(k) = next_key(ctx, &record)? {
                    if set_has(&me, &k) {
                        crate::builtins::iterator::close(ctx, &record.iterator, false)?;
                        return Ok(Value::Bool(false));
                    }
                }
            }
            Ok(Value::Bool(true))
        }
    }
}

impl Context {
    /// Build an empty `Map` or `Set`, for a host rebuilding one from bytes.
    pub fn new_collection(&mut self, is_map: bool) -> Value {
        let kind = if is_map { Kind::Map } else { Kind::Set };
        let proto = prototype_for(self, kind);
        let obj = self.alloc_object(JsObject::with_data(
            kind.class(),
            proto,
            ObjectData::Map(MapData::default()),
        ));
        Value::Object(obj)
    }

    /// Add an entry to a `Map` or `Set` built by [`Self::new_collection`].
    pub fn collection_insert(&mut self, collection: &Value, key: Value, value: Value) {
        let Value::Object(o) = collection else { return };
        let kind = if o.borrow().class == ClassId::Map {
            Kind::Map
        } else {
            Kind::Set
        };
        let _ = insert(self, o, key, value, kind);
    }
}
