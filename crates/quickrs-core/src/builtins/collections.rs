//! `Map`, `Set`, `WeakMap` and `WeakSet`.
//!
//! Insertion order is observable through iteration, so entries live in a vector
//! and a hash index points into it. Deleting tombstones the slot rather than
//! removing it, because an iterator may already be positioned past that point
//! and the specification requires it to continue correctly.

use crate::context::Context;
use crate::gc::Gc;
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, MapData, ObjectData, PropFlags};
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
        ctx.define_method(&proto, "getOrInsert", get_or_insert, 2, m);
        ctx.define_method(&proto, "getOrInsertComputed", get_or_insert_computed, 2, m);
    } else {
        ctx.define_method(&proto, "add", add, 1, m);
    }

    // The weak collections are deliberately not iterable and have no size.
    if !kind.weak() {
        ctx.define_method(&proto, "clear", clear, 0, m);
        ctx.define_method(&proto, "forEach", for_each, 1, m);
        let getter = ctx.new_native_function(size, "get size", 0, m);
        let key = PropKey::from_string(&ctx.intern("size"));
        ctx.define_own(
            &proto,
            key,
            crate::object::Property::accessor(
                Some(Value::Object(getter)),
                None,
                PropFlags::CONFIGURABLE,
            ),
        );
        if kind == Kind::Map {
            ctx.define_method(&proto, "keys", iterator_method, 0, m * 4 + ITER_KEYS);
        }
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
        if kind == Kind::Set {
            let keys = PropKey::from_string(&ctx.intern("keys"));
            ctx.define_own(
                &proto,
                keys,
                crate::object::Property::data(f.clone(), PropFlags::C_W),
            );
        }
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
    let ctor = ctx.new_constructor(kind.name(), constructor, 0, &proto, m);
    if !kind.weak() {
        super::install_species(ctx, &ctor);
    }
    if kind == Kind::Map {
        ctx.define_method(&ctor, "groupBy", group_by, 2, 0);
    }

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

    let target = Value::Object(obj);
    if let Some(iterable) = args.first().filter(|v| !v.is_nullish()) {
        // Fetch once, before opening the iterator. Subclasses can override
        // the adder, including with a getter that mutates the input.
        let key = PropKey::from_string(&ctx.intern(if kind.keyed() { "set" } else { "add" }));
        let adder = ctx.get_property(&target, &key)?;
        if !ctx.is_callable(&adder) {
            return ctx.throw_type("collection adder must be callable");
        }
        if seed_dense(ctx, &target, iterable, &adder, kind) {
            return Ok(target);
        }
        visit_items(ctx, iterable, |ctx, item, _| {
            if kind.keyed() {
                if !item.is_object() {
                    return ctx.throw_type("expected a key-value entry");
                }
                let k = ctx.get_property(&item, &PropKey::Index(0))?;
                let v = ctx.get_property(&item, &PropKey::Index(1))?;
                ctx.call(adder.clone(), target.clone(), &[k, v])?;
            } else {
                ctx.call(adder.clone(), target.clone(), &[item])?;
            }
            Ok(())
        })?;
    }
    Ok(target)
}

/// No iterator or adder callbacks are observable in this path. Stage
/// entries privately until every row passes, so a late accessor or a
/// budget boundary can restart through the regular iterator exactly once.
fn seed_dense(
    ctx: &mut Context,
    target: &Value,
    source: &Value,
    adder: &Value,
    kind: Kind,
) -> bool {
    use crate::object::FunctionData;
    let (Value::Object(dest), Value::Object(array), Value::Object(method)) =
        (target, source, adder)
    else {
        return false;
    };
    if kind.weak()
        || !matches!(&method.borrow().data,
        ObjectData::Function(FunctionData::Native{func,magic,..})
          if *func as usize == add as *const () as usize && *magic==kind.magic())
    {
        return false;
    }
    // Reading the adder may already have published and modified this object.
    if !matches!(&dest.borrow().data,ObjectData::Map(m) if m.entries.is_empty()) {
        return false;
    }
    let src = array.borrow();
    let Some(a) = src.array() else { return false };
    if !a.dense
        || a.elements.len() != a.length as usize
        || !super::array::standard_iteration(ctx, &src)
    {
        return false;
    }
    let charge = u64::from(a.length) / 256;
    if charge > ctx.available_steps(1) || ctx.enter_call().is_err() {
        return false;
    }
    ctx.leave_call();
    let mut staged = MapData::default();
    staged.entries.reserve(a.elements.len().min(256));
    for item in &a.elements {
        let (key, value) = if kind.keyed() {
            let Value::Object(row) = item else {
                return false;
            };
            let row = row.borrow();
            let Some(pair) = row.array() else {
                return false;
            };
            if !pair.dense || pair.elements.len() < 2 {
                return false;
            }
            (
                canonicalize(pair.elements[0].clone()),
                pair.elements[1].clone(),
            )
        } else {
            let key = canonicalize(item.clone());
            (key.clone(), key)
        };
        if let Some(i) = staged.position(&key) {
            staged.entries[i].as_mut().expect("live entry").1 = value;
        } else {
            staged.append_new(key, value);
        }
    }
    if !ctx.tick_precharged(charge) {
        return false;
    }
    dest.borrow_mut().data = ObjectData::Map(staged);
    true
}

/// Fetch one item at a time. Failures in next/done/value do not close
/// the iterator, but a failure in the consumer must run IteratorClose.
fn visit_items(
    ctx: &mut Context,
    source: &Value,
    mut visit: impl FnMut(&mut Context, Value, u64) -> JsResult<()>,
) -> JsResult<()> {
    use super::iterator;
    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    let method = ctx.get_property(source, &PropKey::Sym(sym))?;
    if !ctx.is_callable(&method) {
        return ctx.throw_type("value is not iterable");
    }
    let it = ctx.call(method, source.clone(), &[])?;
    if !it.is_object() {
        return ctx.throw_type("iterator must be an object");
    }
    let record = iterator::get_iterator_direct(ctx, it)?;
    let mut i = 0;
    while let Some(item) = iterator::step(ctx, &record)? {
        if i % 256 == 255 && !ctx.tick() {
            return Err(ctx.instruction_limit());
        }
        if let Err(error) = visit(ctx, item, i) {
            let _ = iterator::close(ctx, &record.iterator, true);
            return Err(error);
        }
        i += 1;
    }
    Ok(())
}

fn group_by(ctx: &mut Context, _this: &Value, args: &[Value], _: i32) -> JsResult<Value> {
    let source = args.first().unwrap_or(&Value::Undefined);
    let callback = args.get(1).unwrap_or(&Value::Undefined);
    if source.is_nullish() || !ctx.is_callable(callback) {
        return ctx.throw_type("expected items and a callable grouping function");
    }
    // Neither the result nor its dense arrays escape before iteration
    // finishes. No observable Map.set or Array.push lookup is permitted.
    let mut groups = MapData::default();
    visit_items(ctx, source, |ctx, item, index| {
        if index >= (1u64 << 53) - 1 {
            return ctx.throw_type("too many items to group");
        }
        let key = canonicalize(ctx.call(
            callback.clone(),
            Value::Undefined,
            &[item.clone(), Value::number(index as f64)],
        )?);
        if let Some(slot) = groups.position(&key) {
            let (_, value) = groups.entries[slot].as_ref().expect("live group");
            let mut array = value.as_object().expect("group object").borrow_mut();
            let data = array.array_mut().expect("group array");
            if data.length == u32::MAX {
                return ctx.throw_range("group exceeds array capacity");
            }
            data.elements.push(item);
            data.length += 1;
        } else {
            let array = ctx.new_array_from(vec![item]);
            groups.append_new(key, Value::Object(array));
        }
        Ok(())
    })?;
    Ok(Value::Object(ctx.new_object_with(
        ClassId::Map,
        ctx.intrinsics.map_prototype.clone(),
        ObjectData::Map(groups),
    )))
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
    let mut b = obj.borrow_mut();
    let ObjectData::Map(m) = &mut b.data else {
        return Ok(());
    };
    // Re-setting an existing key updates the value and keeps its position.
    if let Some(i) = m.position(&key) {
        if let Some(Some(entry)) = m.entries.get_mut(i) {
            entry.1 = value;
            return Ok(());
        }
    }
    m.append_new(key, value);
    Ok(())
}

/// Borrow the entry until the last plain read. Reject getters and exotic
/// receivers before charging, so ordinary property access stays observable.
pub(crate) fn read_field(
    ctx: &mut Context,
    receiver: &Value,
    key: &Value,
    field: &PropKey,
    charge: u64,
) -> Option<Value> {
    let b = receiver.as_object()?.try_borrow().ok()?;
    let ObjectData::Map(m) = &b.data else {
        return None;
    };
    if b.class != ClassId::Map || m.weak {
        return None;
    }
    let (_, value) = m.entries.get(m.position(key)?)?.as_ref()?;
    let row = value.as_object()?.try_borrow().ok()?;
    if row.class != ClassId::Object || !matches!(row.data, ObjectData::None) {
        return None;
    }
    let result = row.props().get(field)?.as_data()?;
    if result.is_uninitialized() || ctx.available_steps(charge) == 0 {
        return None;
    }
    ctx.enter_call().ok()?;
    ctx.leave_call();
    ctx.tick_precharged(charge).then_some(())?;
    Some(result.clone())
}

/// Replace the sole field of an unreachable prior record. No lookup
/// survives a callback. The map entry stays in its original iteration
/// position, and a live alias or weak observer always forces allocation.
#[inline]
pub(crate) fn replace_record(
    ctx: &mut Context,
    receiver: &Value,
    key: &Value,
    field: &PropKey,
    value: &Value,
    charge: u64,
) -> Option<()> {
    let b = receiver.as_object()?.try_borrow().ok()?;
    let ObjectData::Map(m) = &b.data else {
        return None;
    };
    if m.weak || b.class != ClassId::Map {
        return None;
    }
    let Value::Int(_) = key else { return None };
    let slot = m.position(key)?;
    let (_, prev) = m.entries.get(slot)?.as_ref()?;
    let cell = prev.as_object()?;
    if !ctx.heap.owns_unique(cell) {
        return None;
    }
    let mut old = cell.try_borrow_mut().ok()?;
    if old.class != ClassId::Object
        || !matches!(old.data, ObjectData::None)
        || !old.is_extensible()
        || old.uncatchable
        || old.props().len() != 1
        || !Gc::ptr_eq(old.proto()?, ctx.intrinsics.object_prototype.as_ref()?)
    {
        return None;
    }
    let prop = old.props_mut().get_mut(field)?;
    if prop.flags != crate::object::PropFlags::C_W_E || !prop.as_data()?.is_number() {
        return None;
    }
    ctx.enter_call().ok()?;
    ctx.leave_call();
    if !ctx.tick_precharged(charge) {
        return None;
    }
    prop.value = crate::object::PropValue::Value(value.clone());
    count_event!("map_record_update");
    Some(())
}

/// Operations on an exact strong collection with non-observable arguments.
/// No receiver coercion, callbacks, iteration or weak-key validation.
pub(crate) fn direct_method(
    ctx: &mut Context,
    this: &Value,
    func: crate::object::NativeFn,
    magic: i32,
    args: &[Value],
) -> Option<Value> {
    let ptr = func as usize;
    let kind = Kind::from_magic(magic);
    if kind.weak()
        || !(ptr == get as *const () as usize
            || ptr == has as *const () as usize
            || ptr == delete as *const () as usize
            || ptr == add as *const () as usize)
    {
        return None;
    }
    let obj = this.as_object()?;
    let mut b = obj.try_borrow_mut().ok()?;
    if b.class != kind.class() {
        return None;
    }
    let ObjectData::Map(m) = &mut b.data else {
        return None;
    };
    ctx.enter_call().ok()?;
    let key = args.first().unwrap_or(&Value::Undefined);
    if ptr == delete as *const () as usize {
        let removed = m.remove(key);
        let existed = removed.is_some();
        if let Some((_, old)) = removed {
            ctx.retire_record(old);
        }
        ctx.leave_call();
        count_event!("direct_delete");
        return Some(Value::Bool(existed));
    }
    let entry = m
        .position(key)
        .and_then(|i| m.entries.get_mut(i))
        .and_then(Option::as_mut);
    let result = if ptr == get as *const () as usize {
        entry.map(|e| e.1.clone()).unwrap_or(Value::Undefined)
    } else if ptr == has as *const () as usize {
        Value::Bool(entry.is_some())
    } else {
        let value = if kind.keyed() {
            args.get(1).unwrap_or(&Value::Undefined)
        } else {
            key
        };
        if let Some(e) = entry {
            ctx.retire_record(core::mem::replace(&mut e.1, value.clone()));
        } else {
            let key = canonicalize(key.clone());
            let value = if kind.keyed() {
                value.clone()
            } else {
                key.clone()
            };
            m.append_new(key, value);
        }
        this.clone()
    };
    ctx.leave_call();
    count_event!("direct_collection");
    Some(result)
}

pub(crate) fn add(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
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

fn get_or_insert(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    lookup_or_insert(ctx, this, args, Kind::from_magic(magic), false)
}

fn get_or_insert_computed(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    lookup_or_insert(ctx, this, args, Kind::from_magic(magic), true)
}

fn lookup_or_insert(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    kind: Kind,
    computed: bool,
) -> JsResult<Value> {
    let obj = this_collection(ctx, this, kind)?;
    let arg = args.get(1).unwrap_or(&Value::Undefined);
    if computed && !ctx.is_callable(arg) {
        return ctx.throw_type("expected a callable initializer");
    }
    let key = canonicalize(args.first().cloned().unwrap_or(Value::Undefined));
    check_weak_key(ctx, kind, &key)?;
    {
        let b = obj.borrow();
        if let ObjectData::Map(m) = &b.data {
            if let Some(i) = m.position(&key) {
                if let Some((_, value)) = &m.entries[i] {
                    return Ok(value.clone());
                }
            }
        }
    }
    // A callback can clear or repopulate the collection. Do not retain
    // an entry index or a borrow across that call.
    let value = if computed {
        ctx.call(arg.clone(), Value::Undefined, core::slice::from_ref(&key))?
    } else {
        arg.clone()
    };
    insert(ctx, &obj, key, value.clone(), kind)?;
    Ok(value)
}

pub(crate) fn get(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let key = args.first().unwrap_or(&Value::Undefined);
    let b = obj.borrow();
    let ObjectData::Map(m) = &b.data else {
        return Ok(Value::Undefined);
    };
    Ok(m.position(key)
        .and_then(|i| m.entries.get(i))
        .and_then(|slot| slot.as_ref())
        .map(|e| e.1.clone())
        .unwrap_or(Value::Undefined))
}

pub(crate) fn has(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let key = args.first().unwrap_or(&Value::Undefined);
    let b = obj.borrow();
    let ObjectData::Map(m) = &b.data else {
        return Ok(Value::Bool(false));
    };
    Ok(Value::Bool(m.position(key).is_some()))
}

fn delete(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let key = args.first().unwrap_or(&Value::Undefined);
    let mut b = obj.borrow_mut();
    let ObjectData::Map(m) = &mut b.data else {
        return Ok(Value::Bool(false));
    };
    Ok(Value::Bool(m.remove(key).is_some()))
}

fn clear(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let kind = Kind::from_magic(magic);
    let obj = this_collection(ctx, this, kind)?;
    let mut b = obj.borrow_mut();
    if let ObjectData::Map(m) = &mut b.data {
        m.clear_live();
    }
    Ok(Value::Undefined)
}

fn size(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let o = this_collection(ctx, this, Kind::from_magic(magic))?;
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
    // Once exhausted the iterator stays done even if the collection grows.
    let next = if entry.is_some() {
        i as f64
    } else {
        9_007_199_254_740_991.0
    };
    ctx.set_property(this, &index_name, Value::number(next), true)?;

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

/// Keep only the cursor across user calls. Deleted entries are tombstones,
/// and entries added by a callback follow the original insertion order.
fn live_keys(obj: &Gc<JsObject>) -> impl Iterator<Item = Value> + '_ {
    let mut i = 0;
    core::iter::from_fn(move || {
        let b = obj.borrow();
        let ObjectData::Map(m) = &b.data else {
            return None;
        };
        while let Some(entry) = m.entries.get(i) {
            i += 1;
            if let Some((key, _)) = entry {
                return Some(key.clone());
            }
        }
        None
    })
}

fn copy_set(obj: &Gc<JsObject>) -> MapData {
    let mut result = MapData::default();
    result.entries.reserve(set_size(obj));
    for key in live_keys(obj) {
        result.append_new(key.clone(), key);
    }
    result
}

fn set_has(obj: &Gc<JsObject>, key: &Value) -> bool {
    let b = obj.borrow();
    match &b.data {
        ObjectData::Map(m) => m.position(key).is_some(),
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

fn new_set(ctx: &mut Context, data: MapData) -> JsResult<Value> {
    let proto = ctx.intrinsics.set_prototype.clone();
    Ok(Value::Object(ctx.new_object_with(
        ClassId::Set,
        proto,
        ObjectData::Map(data),
    )))
}

// Only operations that always exhaust their iterator may bypass the
// result objects. Short-circuit consumers must still observe return().
enum FullKeys {
    Dense(Gc<JsObject>, usize),
    Custom(super::iterator::IterRecord),
}

impl FullKeys {
    fn next(&mut self, ctx: &mut Context) -> JsResult<Option<Value>> {
        match self {
            Self::Custom(record) => next_key(ctx, record),
            Self::Dense(obj, cursor) => {
                let b = obj.borrow();
                let ObjectData::Map(m) = &b.data else {
                    unreachable!("verified set")
                };
                while let Some(item) = m.entries.get(*cursor) {
                    *cursor += 1;
                    if let Some((key, _)) = item {
                        return Ok(Some(key.clone()));
                    }
                }
                Ok(None)
            }
        }
    }
}

fn full_keys(ctx: &mut Context, other: &SetLike) -> JsResult<FullKeys> {
    use crate::object::FunctionData;
    let original = |v: &Value, expected: crate::object::NativeFn, tag: i32| {
        let Some(obj) = v.as_object() else {
            return false;
        };
        matches!(&obj.borrow().data,ObjectData::Function(FunctionData::Native{func,magic,..}) if *func as usize==expected as usize && *magic==tag)
    };
    if let Some(obj) = other.object.as_object() {
        let plain = obj.borrow().class == ClassId::Set
            && matches!(&obj.borrow().data,ObjectData::Map(m) if !m.weak)
            && original(
                &other.keys,
                iterator_method,
                Kind::Set.magic() * 4 + ITER_VALUES,
            )
            && ctx
                .intrinsics
                .set_iterator_prototype
                .as_ref()
                .is_some_and(|proto| {
                    let b = proto.borrow();
                    b.props()
                        .get(&PropKey::Str(ctx.names.next.clone()))
                        .and_then(|p| p.as_data())
                        .is_some_and(|v| original(v, iterator_next, 0))
                });
        if plain {
            // Both native calls occur at the same depth. No script runs
            // between the guarded method read and the end of the walk.
            ctx.enter_call()?;
            ctx.leave_call();
            return Ok(FullKeys::Dense(obj.clone(), 0));
        }
    }
    open_keys(ctx, other).map(FullKeys::Custom)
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
        UNION | SYMMETRIC_DIFFERENCE => {
            let mut record = full_keys(ctx, &other)?;
            let mut result = copy_set(&me);
            while let Some(k) = record.next(ctx)? {
                if magic == SYMMETRIC_DIFFERENCE && set_has(&me, &k) {
                    result.remove(&k);
                } else if result.position(&k).is_none() {
                    result.append_new(k.clone(), k);
                }
            }
            new_set(ctx, result)
        }

        INTERSECTION => {
            let mut result = MapData::default();
            if (set_size(&me) as f64) <= other.size {
                for k in live_keys(&me) {
                    let found = ctx.call(
                        other.has.clone(),
                        other.object.clone(),
                        core::slice::from_ref(&k),
                    )?;
                    if found.to_boolean() && result.position(&k).is_none() {
                        result.append_new(k.clone(), k);
                    }
                }
            } else {
                let mut record = full_keys(ctx, &other)?;
                while let Some(k) = record.next(ctx)? {
                    if set_has(&me, &k) && result.position(&k).is_none() {
                        result.append_new(k.clone(), k);
                    }
                }
            }
            new_set(ctx, result)
        }

        DIFFERENCE => {
            // Difference walks a snapshot even if the other side changes us.
            let mut result = copy_set(&me);
            if (result.live as f64) <= other.size {
                for i in 0..result.entries.len() {
                    let k = result.entries[i].as_ref().expect("dense copy").0.clone();
                    if ctx
                        .call(
                            other.has.clone(),
                            other.object.clone(),
                            core::slice::from_ref(&k),
                        )?
                        .to_boolean()
                    {
                        result.remove(&k);
                    }
                }
            } else {
                let mut record = full_keys(ctx, &other)?;
                while let Some(k) = record.next(ctx)? {
                    result.remove(&k);
                }
            }
            new_set(ctx, result)
        }

        IS_SUBSET_OF => {
            if (set_size(&me) as f64) > other.size {
                return Ok(Value::Bool(false));
            }
            for k in live_keys(&me) {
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
                for k in live_keys(&me) {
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
