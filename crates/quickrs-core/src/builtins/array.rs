//! `Array`, `Array.prototype` and the array iterator.
//!
//! The methods are written against the generic array-like protocol -- read
//! `length`, then index -- because `Array.prototype.map.call(arguments, f)` and
//! friends must work on anything with those properties, not just real arrays.
//! A dense array still takes the fast path through [`Context::array_like_to_vec`].

use crate::builtins::function::index_key;
use crate::context::Context;
use crate::gc::Gc;
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags, Property};
use crate::string::JsString;
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .array_prototype
        .clone()
        .expect("installed during bootstrap");

    // Mutators.
    ctx.define_method(&proto, "push", push, 1, 0);
    ctx.define_method(&proto, "pop", pop, 0, 0);
    ctx.define_method(&proto, "shift", shift, 0, 0);
    ctx.define_method(&proto, "unshift", unshift, 1, 0);
    ctx.define_method(&proto, "splice", splice, 2, 0);
    ctx.define_method(&proto, "reverse", reverse, 0, 0);
    ctx.define_method(&proto, "sort", sort, 1, 0);
    ctx.define_method(&proto, "fill", fill, 1, 0);

    // Accessors.
    ctx.define_method(&proto, "slice", slice, 2, 0);
    ctx.define_method(&proto, "concat", concat, 1, 0);
    ctx.define_method(&proto, "join", join, 1, 0);
    ctx.define_method(&proto, "indexOf", index_of, 1, FORWARD);
    ctx.define_method(&proto, "lastIndexOf", index_of, 1, BACKWARD);
    ctx.define_method(&proto, "includes", includes, 1, 0);
    ctx.define_method(&proto, "at", at, 1, 0);
    ctx.define_method(&proto, "flat", flat, 0, 0);
    ctx.define_method(&proto, "toString", to_string, 0, 0);
    ctx.define_method(&proto, "toLocaleString", to_locale_string, 0, 0);
    ctx.define_method(&proto, "copyWithin", copy_within, 2, 0);
    ctx.define_method(&proto, "flatMap", flat_map, 1, 0);
    // The ES2023 change-by-copy methods, which return a new array rather than
    // mutating in place.
    ctx.define_method(&proto, "toSorted", to_sorted, 1, 0);
    ctx.define_method(&proto, "toReversed", to_reversed, 0, 0);
    ctx.define_method(&proto, "toSpliced", to_spliced, 2, 0);
    ctx.define_method(&proto, "with", array_with, 2, 0);

    // Iteration.
    ctx.define_method(&proto, "forEach", iterative, 1, FOR_EACH);
    ctx.define_method(&proto, "map", iterative, 1, MAP);
    ctx.define_method(&proto, "filter", iterative, 1, FILTER);
    ctx.define_method(&proto, "find", iterative, 1, FIND);
    ctx.define_method(&proto, "findIndex", iterative, 1, FIND_INDEX);
    ctx.define_method(&proto, "findLast", iterative, 1, FIND_LAST);
    ctx.define_method(&proto, "findLastIndex", iterative, 1, FIND_LAST_INDEX);
    ctx.define_method(&proto, "some", iterative, 1, SOME);
    ctx.define_method(&proto, "every", iterative, 1, EVERY);
    ctx.define_method(&proto, "reduce", reduce, 1, FORWARD);
    ctx.define_method(&proto, "reduceRight", reduce, 1, BACKWARD);

    ctx.define_method(&proto, "keys", iterator_method, 0, ITER_KEYS);
    ctx.define_method(&proto, "values", iterator_method, 0, ITER_VALUES);
    ctx.define_method(&proto, "entries", iterator_method, 0, ITER_ENTRIES);

    // `Array.prototype[Symbol.iterator]` must be the very same function object
    // as `values`, which script can observe with `===`.
    let values = proto
        .borrow()
        .get_own(&PropKey::from_string(&ctx.intern("values")))
        .and_then(|p| p.as_data().cloned())
        .expect("values was just installed");
    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    ctx.define_own(
        &proto,
        PropKey::Sym(sym),
        Property::data(values.clone(), PropFlags::C_W),
    );
    // An `arguments` object has the same function as its own property.
    ctx.intrinsics.array_values = Some(values);

    install_iterator_prototype(ctx);

    let ctor = ctx.new_constructor("Array", array_constructor, 1, &proto, 0);
    // `Array[Symbol.species]` gives back whichever constructor was asked, so a
    // subclass gets one of its own from `map` and its relatives.
    super::install_species(ctx, &ctor);
    ctx.define_method(&ctor, "isArray", is_array, 1, 0);
    ctx.define_method(&ctor, "of", of, 0, 0);
    ctx.define_method(&ctor, "from", from, 1, 0);
    ctx.intrinsics.array_constructor = Some(ctor);
}

// Magic values distinguishing the shared implementations.
pub(crate) const FORWARD: i32 = 0;
const BACKWARD: i32 = 1;
pub(crate) const FOR_EACH: i32 = 0;
pub(crate) const MAP: i32 = 1;
pub(crate) const FILTER: i32 = 2;
const FIND: i32 = 3;
const FIND_INDEX: i32 = 4;
const SOME: i32 = 5;
const EVERY: i32 = 6;
const FIND_LAST: i32 = 7;
const FIND_LAST_INDEX: i32 = 8;
const ITER_KEYS: i32 = 0;
const ITER_VALUES: i32 = 1;
const ITER_ENTRIES: i32 = 2;

/// `Array(len)` / `Array(...items)`.
fn array_constructor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    // A single numeric argument is a length, not an element.
    if args.len() == 1 {
        if let Some(n) = args[0].as_f64() {
            let len = n as u32;
            if (len as f64) != n {
                return ctx.throw_range("invalid array length");
            }
            let arr = ctx.new_array();
            {
                let mut b = arr.borrow_mut();
                let a = b.array_mut().expect("just created");
                // A length-only array is sparse: the elements are absent, not
                // `undefined`.
                a.dense = false;
                a.length = len;
            }
            set_subclass_prototype(ctx, &arr)?;
            return Ok(Value::Object(arr));
        }
    }
    let arr = ctx.new_array_from(args.to_vec());
    set_subclass_prototype(ctx, &arr)?;
    Ok(Value::Object(arr))
}

/// Point a freshly built array at the prototype the `new` asked for.
///
/// `class A extends Array {}` reaches this constructor through `super()` with
/// `new.target` naming `A`, and what it makes has to be an `A`.
fn set_subclass_prototype(ctx: &mut Context, arr: &Gc<JsObject>) -> JsResult<()> {
    let fallback = arr.borrow().proto().cloned();
    let proto = ctx.prototype_from_new_target(fallback)?;
    arr.borrow_mut().set_proto(proto);
    Ok(())
}

/// `Array.isArray`, which sees through proxies to their target.
///
/// The walk is a loop rather than a recursion: a chain of proxies can be as
/// long as memory allows, and a revoked one ends it with a `TypeError`.
pub(super) fn is_array(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let Some(Value::Object(start)) = args.first() else {
        return Ok(Value::Bool(false));
    };
    let mut current = start.clone();
    loop {
        if current.borrow().class == ClassId::Array {
            return Ok(Value::Bool(true));
        }
        let target = match &current.borrow().data {
            crate::object::ObjectData::Proxy(Some((t, _))) => Some(t.clone()),
            crate::object::ObjectData::Proxy(None) => {
                return ctx.throw_type("the proxy has been revoked")
            }
            _ => None,
        };
        match target {
            Some(t) => current = t,
            None => return Ok(Value::Bool(false)),
        }
    }
}

/// `Array.of`.
fn of(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    Ok(Value::Object(ctx.new_array_from(args.to_vec())))
}

/// `Array.from`.
fn from(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let source = args.first().cloned().unwrap_or(Value::Undefined);
    let mapper = args.get(1).cloned().unwrap_or(Value::Undefined);
    if !mapper.is_undefined() && !ctx.is_callable(&mapper) {
        return ctx.throw_type("the mapping function must be callable");
    }
    let this_arg = args.get(2).cloned().unwrap_or(Value::Undefined);

    // Perform mapping and CreateDataProperty while consuming the source,
    // so observable writes and iterator closing occur in source order.
    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    let iter = ctx.get_property(&source, &PropKey::Sym(sym))?;
    let array_like = iter.is_nullish();
    if !array_like && !ctx.is_callable(&iter) {
        return ctx.throw_type("invalid iterator");
    }
    let source = if array_like {
        Value::Object(ctx.to_object(&source)?)
    } else {
        source
    };
    let len = if array_like {
        ctx.length_of(&source)?
    } else {
        0
    };
    let custom = ctx.is_constructor(this)
        && !matches!(this,Value::Object(o) if ctx.intrinsics.array_constructor.as_ref().is_some_and(|a|Gc::ptr_eq(a,o)));
    let target = if custom {
        let args = [Value::number(len as f64)];
        Some(ctx.construct(this.clone(), if array_like { &args } else { &[] })?)
    } else {
        if len > u32::MAX as u64 {
            return Err(ctx.range_error("invalid array length"));
        }
        None
    };
    let record = if array_like {
        None
    } else {
        let it = ctx.call(iter, source.clone(), &[])?;
        if !it.is_object() {
            return ctx.throw_type("iterator expected");
        }
        Some(super::iterator::get_iterator_direct(ctx, it)?)
    };
    let mut out = Vec::with_capacity(if custom { 0 } else { len.min(4096) as usize });
    let mut i = 0;
    loop {
        if i % 256 == 255 && !ctx.tick() {
            return Err(ctx.instruction_limit());
        }
        let next = match &record {
            Some(rec) => super::iterator::step(ctx, rec)?,
            None if i < len => Some(ctx.get_property(&source, &index_key(i))?),
            None => None,
        };
        let Some(item) = next else { break };
        let result = (|| -> JsResult<()> {
            if i >= 9_007_199_254_740_991 {
                return ctx.throw_type("array-like length exceeded");
            }
            let v = if mapper.is_undefined() {
                item
            } else {
                ctx.call(
                    mapper.clone(),
                    this_arg.clone(),
                    &[item, Value::number(i as f64)],
                )?
            };
            if let Some(Value::Object(o)) = &target {
                let desc = crate::object::PropertyDescriptor {
                    value: Some(v),
                    writable: Some(true),
                    configurable: Some(true),
                    enumerable: Some(true),
                    ..Default::default()
                };
                if !ctx.define_property(o, &index_key(i), desc, true)? {
                    return ctx.throw_type("cannot define array element");
                }
            } else {
                out.push(v)
            }
            Ok(())
        })();
        if let Err(err) = result {
            if let Some(rec) = &record {
                let _ = super::iterator::close(ctx, &rec.iterator, true);
            }
            return Err(err);
        }
        i += 1;
    }
    if let Some(result) = target {
        ctx.set_property(
            &result,
            &PropKey::Str(ctx.names.length.clone()),
            Value::number(i as f64),
            true,
        )?;
        Ok(result)
    } else {
        Ok(Value::Object(ctx.new_array_from(out)))
    }
}

/// Read `this` as an array-like into a vector.
fn elements(ctx: &mut Context, this: &Value) -> JsResult<Vec<Value>> {
    if this.is_nullish() {
        return ctx.throw_type("Array.prototype method called on null or undefined");
    }
    ctx.array_like_to_vec(this)
}

/// The elements of an array-like, with `None` where there is no element.
///
/// The array methods are divided on holes: `forEach` and its relatives skip
/// them, while `find` and `includes` see `undefined` in their place. This is
/// for the first group.
fn elements_present(ctx: &mut Context, this: &Value) -> JsResult<Vec<Option<Value>>> {
    if this.is_nullish() {
        return ctx.throw_type("Array.prototype method called on null or undefined");
    }
    // A dense array has an element at every index below its length, so there
    // is nothing to ask about.
    if let Value::Object(o) = this {
        let dense = {
            let b = o.borrow();
            matches!(b.array(), Some(a) if a.dense)
        };
        if dense {
            let b = o.borrow();
            let a = b.array().expect("checked just above");
            return Ok(a.elements.iter().cloned().map(Some).collect());
        }
    }
    let len = ctx.length_of(this)?;
    let mut out = Vec::with_capacity((len as usize).min(4096));
    for i in 0..len {
        let key = index_key(i);
        let present = match this {
            Value::Object(o) => ctx.has_property(o, &key)?,
            // A string has every index below its length.
            _ => true,
        };
        out.push(match present {
            true => Some(ctx.get_property(this, &key)?),
            false => None,
        });
    }
    Ok(out)
}

/// `ArraySpeciesCreate`: where an array method builds its result.
///
/// A subclass of `Array` gets back one of its own, unless it says otherwise
/// through `Symbol.species`. `None` means an ordinary array will do, which is
/// the answer for every array nobody has subclassed.
fn species_target(
    ctx: &mut Context,
    original: &Value,
    create_len: usize,
) -> JsResult<Option<Gc<JsObject>>> {
    let Value::Object(o) = original else {
        return Ok(None);
    };
    if crate::vm::registers::default_array_species(ctx, original) {
        return Ok(None);
    }
    // Only a real array asks its constructor.
    if o.borrow().array().is_none()
        && !is_array(ctx, &Value::Undefined, core::slice::from_ref(original), 0)?.to_boolean()
    {
        return Ok(None);
    }
    let Some(array_ctor) = ctx.intrinsics.array_constructor.clone() else {
        return Ok(None);
    };
    let default = Value::Object(array_ctor);
    let ctor = crate::builtins::species_constructor(ctx, original, default.clone())?;
    if let (Value::Object(a), Value::Object(b)) = (&ctor, &default) {
        if Gc::ptr_eq(a, b) {
            return Ok(None);
        }
    }
    let made = ctx.construct(ctor, &[Value::number(create_len as f64)])?;
    match made {
        Value::Object(o) => Ok(Some(o)),
        _ => ctx.throw_type("the species constructor did not return an object"),
    }
}

/// The result of a method that gives back an array: one of the subclass's own
/// where there is a species, and an ordinary array otherwise.
fn species_result(
    ctx: &mut Context,
    original: &Value,
    slots: Vec<Option<Value>>,
    create_len: usize,
) -> JsResult<Value> {
    let Some(target) = species_target(ctx, original, create_len)? else {
        return Ok(Value::Object(array_from_slots(ctx, slots)));
    };
    let len = slots.len();
    for (i, slot) in slots.into_iter().enumerate() {
        if let Some(v) = slot {
            ctx.define_own(
                &target,
                PropKey::Index(i as u32),
                Property::data(v, PropFlags::C_W_E),
            );
        }
    }
    let key = PropKey::Str(ctx.names.length.clone());
    let target = Value::Object(target);
    ctx.set_property(&target, &key, Value::number(len as f64), true)?;
    Ok(target)
}

/// Build an array from slots, leaving a hole where there is no value.
fn array_from_slots(ctx: &mut Context, slots: Vec<Option<Value>>) -> Gc<JsObject> {
    if slots.iter().all(Option::is_some) {
        return ctx.new_array_from(slots.into_iter().flatten().collect());
    }
    let len = slots.len();
    let arr = ctx.new_array_from(Vec::new());
    {
        let mut b = arr.borrow_mut();
        if let Some(a) = b.array_mut() {
            a.dense = false;
            a.length = len as u32;
        }
    }
    for (i, slot) in slots.into_iter().enumerate() {
        if let Some(v) = slot {
            arr.borrow_mut().props_mut().insert(
                PropKey::Index(i as u32),
                Property::data(v, PropFlags::C_W_E),
            );
        }
    }
    arr
}

/// Search a dense array where it lies, rather than copying it out first.
///
/// `indexOf`, `lastIndexOf` and `includes` only ever look: the comparisons
/// they make cannot run script, so nothing can change the array while the
/// borrow is held. Copying it first would be an allocation and a reference
/// count for every element, to find one.
fn search_dense(
    this: &Value,
    length: usize,
    positions: Sweep,
    target: &Value,
    same_value_zero: bool,
) -> Option<Option<usize>> {
    let Value::Object(o) = this else {
        return None;
    };
    let b = o.borrow();
    let a = b.array()?;
    if !a.dense || a.elements.len() != length {
        return None;
    }
    for i in positions {
        let Some(v) = a.elements.get(i) else { continue };
        let hit = if same_value_zero {
            Value::same_value_zero(v, target)
        } else {
            Value::strict_equals(v, target)
        };
        if hit {
            return Some(Some(i));
        }
    }
    Some(None)
}

/// A run of indices in one direction or the other.
///
/// The methods that walk an array backwards need the same loop as the ones
/// that walk it forwards, and a `Vec` of the indices they mean to visit is a
/// whole array's worth of allocation to say `for i in 0..len`.
#[derive(Clone)]
pub(crate) enum Sweep {
    Forward(core::ops::Range<usize>),
    Backward(core::iter::Rev<core::ops::Range<usize>>),
}

impl Sweep {
    /// `start..end` forwards, or the same indices in reverse.
    pub(crate) fn new(range: core::ops::Range<usize>, forwards: bool) -> Sweep {
        if forwards {
            Sweep::Forward(range)
        } else {
            Sweep::Backward(range.rev())
        }
    }
}

impl Iterator for Sweep {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        match self {
            Sweep::Forward(r) => r.next(),
            Sweep::Backward(r) => r.next(),
        }
    }
}

/// Write a vector back to `this`, which must be a real array.
fn set_elements(ctx: &mut Context, this: &Value, values: Vec<Value>) -> JsResult<()> {
    let Value::Object(o) = this else {
        return ctx.throw_type("expected an array");
    };
    let is_array = o.borrow().array().is_some();
    if is_array {
        let mut b = o.borrow_mut();
        let a = b.array_mut().expect("checked above");
        a.dense = true;
        a.length = values.len() as u32;
        a.elements = values;
        return Ok(());
    }
    // A generic array-like is written index by index.
    let len = values.len();
    for (i, v) in values.into_iter().enumerate() {
        ctx.set_property(this, &index_key(i as u64), v, true)?;
    }
    ctx.set_property(
        this,
        &PropKey::Str(ctx.names.length.clone()),
        Value::number(len as f64),
        true,
    )
}

/// `Array.prototype.push`.
pub(crate) fn push(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    // A prototype may supply an indexed setter. Only bypass ordinary
    // [[Set]] when every appended index is provably free.
    let this = &Value::Object(ctx.to_object(this)?);
    if let Value::Object(o) = this {
        let appended = {
            let mut b = o.borrow_mut();
            let clear = b.is_extensible()
                && b.array().is_some_and(|a| {
                    let first = a.length as usize;
                    a.length_writable
                        && first.saturating_add(args.len()) <= u32::MAX as usize
                        && args.len() <= 16
                        && {
                            let mut proto = b.proto().cloned();
                            for _ in 0..8 {
                                let Some(p) = proto.take() else { return true };
                                let Ok(obj) = p.try_borrow() else {
                                    return false;
                                };
                                if !matches!(obj.class, ClassId::Object | ClassId::Array)
                                    || (first..first + args.len())
                                        .any(|i| obj.has_own(&PropKey::Index(i as u32)))
                                {
                                    return false;
                                }
                                proto = obj.proto().cloned();
                            }
                            proto.is_none()
                        }
                });
            match b.array_mut() {
                // The dense form only describes the array while its elements
                // account for the whole length.
                Some(a) if clear && a.dense && a.length as usize == a.elements.len() => {
                    a.elements.extend_from_slice(args);
                    a.length = a.elements.len() as u32;
                    Some(a.length)
                }
                _ => None,
            }
        };
        if let Some(len) = appended {
            return Ok(Value::number(len as f64));
        }
    }
    let mut len = ctx.length_of(this)?;
    if len.saturating_add(args.len() as u64) > (1u64 << 53) - 1 {
        return ctx.throw_type("array-like length exceeds the safe integer limit");
    }
    for v in args {
        ctx.set_property(this, &index_key(len), v.clone(), true)?;
        len += 1;
    }
    let out = Value::number(len as f64);
    ctx.set_property(
        this,
        &PropKey::Str(ctx.names.length.clone()),
        out.clone(),
        true,
    )?;
    Ok(out)
}

/// `Array.prototype.pop`.
pub(crate) fn pop(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let this = &Value::Object(ctx.to_object(this)?);
    if let Value::Object(o) = this {
        let popped = {
            let mut b = o.borrow_mut();
            match b.array_mut() {
                Some(a)
                    if a.dense && a.length_writable && a.elements.len() == a.length as usize =>
                {
                    let v = a.elements.pop();
                    a.length = a.elements.len() as u32;
                    Some(v)
                }
                _ => None,
            }
        };
        if let Some(v) = popped {
            return Ok(v.unwrap_or(Value::Undefined));
        }
    }
    let len = ctx.length_of(this)?;
    if len == 0 {
        ctx.set_property(
            this,
            &PropKey::Str(ctx.names.length.clone()),
            Value::Int(0),
            true,
        )?;
        return Ok(Value::Undefined);
    }
    let key = index_key(len - 1);
    let v = ctx.get_property(this, &key)?;
    if let Value::Object(o) = this {
        ctx.delete_property(o, &key, true)?;
    }
    ctx.set_property(
        this,
        &PropKey::Str(ctx.names.length.clone()),
        Value::number((len - 1) as f64),
        true,
    )?;
    Ok(v)
}

/// `Array.prototype.shift`.
fn shift(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let mut items = elements(ctx, this)?;
    if items.is_empty() {
        return Ok(Value::Undefined);
    }
    let first = items.remove(0);
    set_elements(ctx, this, items)?;
    Ok(first)
}

/// `Array.prototype.unshift`.
fn unshift(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let mut items = elements(ctx, this)?;
    for (i, v) in args.iter().enumerate() {
        items.insert(i, v.clone());
    }
    let len = items.len();
    set_elements(ctx, this, items)?;
    Ok(Value::number(len as f64))
}

/// Resolve a possibly-negative index against a length, clamping to range.
fn relative_index(value: f64, len: usize) -> usize {
    if value < 0.0 {
        let from_end = len as f64 + value;
        if from_end < 0.0 {
            0
        } else {
            from_end as usize
        }
    } else {
        (value as usize).min(len)
    }
}

/// `Array.prototype.slice`.
fn slice(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len =
        usize::try_from(ctx.length_of(&source)?).map_err(|_| ctx.range_error("invalid length"))?;
    let start = relative_index(
        ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?,
        len,
    );
    let end = match args.get(1) {
        Some(v) if !v.is_undefined() => relative_index(ctx.to_integer_or_infinity(v)?, len),
        _ => len,
    };
    let count = end.saturating_sub(start);
    let target = species_target(ctx, &source, count)?;
    if target.is_none() && count > u32::MAX as usize {
        return ctx.throw_range("invalid array length");
    }
    let out = target.unwrap_or_else(|| ctx.new_array());
    for (i, k) in (start..end).enumerate() {
        if let Some(v) = present(ctx, &source, k)? {
            create_at(ctx, &out, i as u64, v)?;
        }
    }
    let out = Value::Object(out);
    ctx.set_property(
        &out,
        &PropKey::Str(ctx.names.length.clone()),
        Value::number(count as f64),
        true,
    )?;
    Ok(out)
}

/// HasProperty and Get at visit time. Never snapshot the entire receiver:
/// a prior callback, proxy trap or species constructor may change its shape.
fn present(ctx: &mut Context, source: &Value, index: usize) -> JsResult<Option<Value>> {
    if index % 256 == 255 && !ctx.tick() {
        return Err(ctx.instruction_limit());
    }
    let Value::Object(o) = source else {
        return ctx.throw_type("expected object");
    };
    if let Some(v) = o
        .borrow()
        .array()
        .filter(|a| a.dense)
        .and_then(|a| a.elements.get(index))
        .cloned()
    {
        return Ok(Some(v));
    }
    let key = index_key(index as u64);
    if ctx.has_property(o, &key)? {
        ctx.get_property(source, &key).map(Some)
    } else {
        Ok(None)
    }
}

fn create_at(ctx: &mut Context, out: &Gc<JsObject>, i: u64, v: Value) -> JsResult<()> {
    if i >= 9_007_199_254_740_991 {
        return ctx.throw_type("array-like length exceeded");
    }
    let desc = crate::object::PropertyDescriptor {
        value: Some(v),
        writable: Some(true),
        enumerable: Some(true),
        configurable: Some(true),
        ..Default::default()
    };
    if !ctx.define_property(out, &index_key(i), desc, true)? {
        return ctx.throw_type("cannot define element");
    }
    Ok(())
}

/// `Array.prototype.splice`.
fn splice(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let mut items = elements(ctx, this)?;
    let len = items.len();
    let start = match args.first() {
        Some(v) => relative_index(ctx.to_integer_or_infinity(v)?, len),
        None => 0,
    };
    // Omitting the count removes everything from `start` onwards; passing one
    // clamps it to what remains.
    let delete_count = match args.get(1) {
        None if args.is_empty() => 0,
        None => len - start,
        Some(v) => {
            let n = ctx.to_integer_or_infinity(v)?;
            (n.max(0.0) as usize).min(len - start)
        }
    };
    let removed: Vec<Value> = items
        .splice(start..start + delete_count, args.iter().skip(2).cloned())
        .collect();
    set_elements(ctx, this, items)?;
    Ok(Value::Object(ctx.new_array_from(removed)))
}

/// `Array.prototype.reverse`.
fn reverse(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let mut items = elements(ctx, this)?;
    items.reverse();
    set_elements(ctx, this, items)?;
    Ok(this.clone())
}

/// `Array.prototype.sort`.
///
/// Sorts with the comparator if given, otherwise by the `ToString` of each
/// element. `undefined` always sorts last regardless of the comparator, and the
/// sort is stable.
fn sort(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let comparator = args.first().cloned().unwrap_or(Value::Undefined);
    if !comparator.is_undefined() && !ctx.is_callable(&comparator) {
        return ctx.throw_type("the comparison function must be callable");
    }
    if this.is_nullish() {
        return ctx.throw_type("Array.prototype method called on null or undefined");
    }
    let this = &Value::Object(ctx.to_object(this)?);
    if let Value::Object(obj) = this {
        let mut b = obj.borrow_mut();
        // Fully populated dense elements are ordinary writable data.
        // The numeric comparator is proven pure and the sort commits only
        // if the complete merge tree fits before the next interrupt.
        if b.class == ClassId::Array && b.is_extensible() {
            if let Some(a) = b.array_mut() {
                if a.dense
                    && a.length as usize == a.elements.len()
                    && a.length_writable
                    && numeric_sort(ctx, &mut a.elements, &comparator).is_some()
                {
                    return Ok(this.clone());
                }
            }
        }
    }
    // A hole is neither compared nor written back: the sorted values fill the
    // front and the rest of the array is deleted, so the holes end up at the
    // end rather than becoming `undefined`.
    let len = ctx.length_of(this)?;
    let mut present = Vec::new();
    let mut undefined = 0usize;
    for i in 0..len {
        let key = index_key(i);
        let present_here = match this {
            Value::Object(o) => ctx.has_property(o, &key)?,
            _ => true,
        };
        if !present_here {
            continue;
        }
        let v = ctx.get_property(this, &key)?;
        if v.is_undefined() {
            undefined += 1;
        } else {
            present.push(v);
        }
    }

    // A merge sort, because it is stable and because the comparator can throw,
    // which a comparison-based library sort has no way to propagate.
    if numeric_sort(ctx, &mut present, &comparator).is_none() {
        present = merge_sort(ctx, present, &comparator)?;
    }
    let kept = present.len() + undefined;
    present.resize(kept, Value::Undefined);
    for (i, v) in present.into_iter().enumerate() {
        ctx.set_property(this, &index_key(i as u64), v, true)?;
    }
    for i in kept as u64..len {
        if let Value::Object(o) = this {
            ctx.delete_property(o, &index_key(i), true)?;
        }
    }
    Ok(this.clone())
}

/// Pure numeric difference comparators need no per-comparison call frame.
/// Mirror the ordinary merge tree (including NaN ties) so both stable order
/// and the number of charged bytecodes are independent of the fast path.
fn numeric_sort(ctx: &mut Context, items: &mut Vec<Value>, comparator: &Value) -> Option<()> {
    use crate::bytecode::{BinKind, Instr::*};
    use crate::object::{CtorKind, FunctionData, ObjectData};
    if !(4..=1024).contains(&items.len()) {
        return None;
    }
    let func = comparator.as_object()?.try_borrow().ok()?;
    let ObjectData::Function(FunctionData::Script {
        closure,
        ctor: CtorKind::None | CtorKind::Constructor,
    }) = &func.data
    else {
        return None;
    };
    let f = &closure.func;
    let [BindArgument { arg: 0, local: a }, BindArgument { arg: 1, local: b }, LocalBinOpLocal {
        op: BinKind::Sub,
        left,
        right,
    }, Return] = f.code.as_slice()
    else {
        return None;
    };
    if !f.register_code.enabled()
        || f.uses_arguments
        || f.num_boxes != 0
        || f.kind.is_generator()
        || f.kind.is_async()
        || f.has_direct_eval
        || f.is_derived_constructor
        || !closure.with_scopes.is_empty()
    {
        return None;
    }
    let descending = if a == left && b == right {
        false
    } else if a == right && b == left {
        true
    } else {
        return None;
    };
    fn sort_indices(order: &mut [usize], scratch: &mut [usize], values: &[f64], desc: bool) -> u64 {
        let len = order.len();
        if len < 2 {
            return 0;
        }
        let mid = len / 2;
        let mut comparisons = sort_indices(&mut order[..mid], scratch, values, desc)
            + sort_indices(&mut order[mid..], scratch, values, desc);
        let (mut i, mut j) = (0, mid);
        for dest in &mut scratch[..len] {
            let right = if i == mid {
                true
            } else if j == len {
                false
            } else {
                comparisons += 1;
                let (a, b) = (values[order[i]], values[order[j]]);
                if desc {
                    a < b
                } else {
                    a > b
                }
            };
            if right {
                *dest = order[j];
                j += 1
            } else {
                *dest = order[i];
                i += 1
            }
        }
        order.copy_from_slice(&scratch[..len]);
        comparisons
    }
    let values: Vec<_> = items.iter().map(Value::as_f64).collect::<Option<_>>()?;
    let mut order: Vec<_> = (0..items.len()).collect();
    let mut scratch = vec![0; items.len()];
    let comparisons = sort_indices(&mut order, &mut scratch, &values, descending);
    if !ctx.tick_precharged(6 * comparisons) {
        return None;
    }
    *items = order.into_iter().map(|i| items[i].clone()).collect();
    Some(())
}

fn merge_sort(ctx: &mut Context, items: Vec<Value>, comparator: &Value) -> JsResult<Vec<Value>> {
    if items.len() <= 1 {
        return Ok(items);
    }
    let mid = items.len() / 2;
    let mut right = items;
    let left = right.drain(..mid).collect::<Vec<_>>();
    let left = merge_sort(ctx, left, comparator)?;
    let right = merge_sort(ctx, right, comparator)?;

    let mut out = Vec::with_capacity(left.len() + right.len());
    let mut i = 0;
    let mut j = 0;
    while i < left.len() && j < right.len() {
        // `<= 0` keeps equal elements in their original order.
        if compare_elements(ctx, &left[i], &right[j], comparator)? <= 0.0 {
            out.push(left[i].clone());
            i += 1;
        } else {
            out.push(right[j].clone());
            j += 1;
        }
    }
    out.extend_from_slice(&left[i..]);
    out.extend_from_slice(&right[j..]);
    Ok(out)
}

fn compare_elements(ctx: &mut Context, a: &Value, b: &Value, comparator: &Value) -> JsResult<f64> {
    if comparator.is_undefined() {
        let sa = ctx.to_js_string(a)?;
        let sb = ctx.to_js_string(b)?;
        return Ok(match sa.compare(&sb) {
            core::cmp::Ordering::Less => -1.0,
            core::cmp::Ordering::Equal => 0.0,
            core::cmp::Ordering::Greater => 1.0,
        });
    }
    let r = ctx.call(
        comparator.clone(),
        Value::Undefined,
        &[a.clone(), b.clone()],
    )?;
    let n = ctx.to_number(&r)?;
    // A NaN result is treated as "equal".
    Ok(if n.is_nan() { 0.0 } else { n })
}

/// `Array.prototype.fill`.
fn fill(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let mut items = elements(ctx, this)?;
    let len = items.len();
    let value = args.first().cloned().unwrap_or(Value::Undefined);
    let start = match args.get(1) {
        Some(v) if !v.is_undefined() => relative_index(ctx.to_integer_or_infinity(v)?, len),
        _ => 0,
    };
    let end = match args.get(2) {
        Some(v) if !v.is_undefined() => relative_index(ctx.to_integer_or_infinity(v)?, len),
        _ => len,
    };
    for slot in items.iter_mut().take(end).skip(start) {
        *slot = value.clone();
    }
    set_elements(ctx, this, items)?;
    Ok(this.clone())
}

/// `Array.prototype.concat`.
fn concat(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    // Holes survive being concatenated, on either side.
    let mut out = elements_present(ctx, this)?;
    for arg in args {
        // An array argument is spread; anything else is appended whole.
        let is_array = matches!(arg, Value::Object(o) if o.borrow().class == ClassId::Array);
        if is_array {
            out.extend(elements_present(ctx, arg)?);
        } else {
            out.push(Some(arg.clone()));
        }
    }
    species_result(ctx, this, out, 0)
}

/// `Array.prototype.join`.
fn join(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    // An array that contains itself contributes the empty string for the
    // repeat rather than being joined for ever.
    let mark = match this {
        Value::Object(o) => {
            let at = o.addr();
            if ctx.joining.contains(&at) {
                return Ok(Value::Str(JsString::empty()));
            }
            ctx.joining.push(at);
            Some(at)
        }
        _ => None,
    };
    let joined = join_inner(ctx, this, args);
    if mark.is_some() {
        ctx.joining.pop();
    }
    joined
}

fn join_inner(ctx: &mut Context, this: &Value, args: &[Value]) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len = ctx.length_of(&source)?;
    let sep = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_js_string(v)?,
        _ => ctx.intern(","),
    };
    let mut sb = crate::string::StringBuilder::new();
    for i in 0..len {
        if i > 0 {
            sb.push_js_string(&sep);
        }
        let v = read_at(ctx, &source, i)?;
        if !v.is_nullish() {
            let text = ctx.to_js_string(&v)?;
            sb.push_js_string(&text);
        }
    }
    Ok(Value::Str(sb.finish()))
}

/// The non-Intl operation invokes each method before reading the next
/// element. Share the recursion guard with join, including exceptional exits.
fn to_locale_string(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let obj = ctx.to_object(this)?;
    let id = obj.addr();
    let array = Value::Object(obj);
    let len = ctx.length_of(&array)?;
    if ctx.joining.contains(&id) {
        return Ok(Value::Str(JsString::empty()));
    }
    ctx.joining.push(id);
    let result = (|| {
        let key = PropKey::Str(ctx.intern("toLocaleString"));
        let mut text = crate::string::StringBuilder::new();
        for i in 0..len {
            if i % 256 == 255 && !ctx.tick() {
                return Err(ctx.instruction_limit());
            }
            if i != 0 {
                text.push_char(',');
            }
            let item = ctx.get_property(&array, &index_key(i))?;
            if !item.is_nullish() {
                let method = ctx.get_property(&item, &key)?;
                let formatted = ctx.call(method, item, &[])?;
                let part = ctx.to_js_string(&formatted)?;
                text.push_js_string(&part);
            }
        }
        Ok(Value::Str(text.finish()))
    })();
    ctx.joining.pop();
    result
}

/// `Array.prototype.toString`, which defers to `join`.
fn to_string(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let f = ctx.get_property(this, &PropKey::from_string(&ctx.intern("join")))?;
    if ctx.is_callable(&f) {
        return ctx.call(f, this.clone(), &[]);
    }
    // A replaced `join` that is not callable falls back to the ordinary object
    // representation.
    Ok(Value::Str(ctx.intern("[object Array]")))
}

/// `Array.prototype.indexOf` and `lastIndexOf`.
fn index_of(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    search(ctx, this, args, magic == FORWARD, false)
}

fn includes(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    search(ctx, this, args, true, true)
}

// Read length once before converting fromIndex. Conversion may shrink
// the receiver, expose inherited indices or change its representation.
fn search(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    forward: bool,
    includes: bool,
) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len =
        usize::try_from(ctx.length_of(&source)?).map_err(|_| ctx.range_error("invalid length"))?;
    let target = args.first().unwrap_or(&Value::Undefined);
    let result = |found: Option<usize>| {
        if includes {
            Value::Bool(found.is_some())
        } else {
            found.map_or(Value::Int(-1), |i| Value::number(i as f64))
        }
    };
    if len == 0 {
        return Ok(result(None));
    }
    let positions = if forward {
        let from = match args.get(1) {
            Some(v) => relative_index(ctx.to_integer_or_infinity(v)?, len),
            None => 0,
        };
        Sweep::new(from..len, true)
    } else {
        let from = match args.get(1) {
            Some(v) => {
                let n = ctx.to_integer_or_infinity(v)?;
                if n < 0.0 {
                    let i = len as f64 + n;
                    if i < 0.0 {
                        return Ok(Value::Int(-1));
                    }
                    i as usize
                } else {
                    (n as usize).min(len - 1)
                }
            }
            None => len - 1,
        };
        Sweep::new(0..from + 1, false)
    };
    if let Some(found) = search_dense(&source, len, positions.clone(), target, includes) {
        return Ok(result(found));
    }
    for i in positions {
        let hit = if includes {
            let v = read_at(ctx, &source, i as u64)?;
            Value::same_value_zero(&v, target)
        } else {
            present(ctx, &source, i)?.is_some_and(|v| Value::strict_equals(&v, target))
        };
        if hit {
            return Ok(result(Some(i)));
        }
    }
    Ok(result(None))
}

/// Unconditional Get, including holes and inherited indices.
fn read_at(ctx: &mut Context, source: &Value, index: u64) -> JsResult<Value> {
    if index % 256 == 255 && !ctx.tick() {
        return Err(ctx.instruction_limit());
    }
    if let Value::Object(o) = source {
        if let Some(v) = o
            .borrow()
            .array()
            .filter(|a| a.dense)
            .and_then(|a| a.elements.get(usize::try_from(index).ok()?))
            .cloned()
        {
            return Ok(v);
        }
    }
    ctx.get_property(source, &index_key(index))
}

/// `Array.prototype.at`.
fn at(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len = ctx.length_of(&source)? as f64;
    let n = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    let k = if n < 0.0 { len + n } else { n };
    if k < 0.0 || k >= len {
        return Ok(Value::Undefined);
    }
    ctx.get_property(&source, &index_key(k as u64))
}

/// `Array.prototype.flat`.
fn flat(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len =
        usize::try_from(ctx.length_of(&source)?).map_err(|_| ctx.range_error("invalid length"))?;
    let depth = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_integer_or_infinity(v)?,
        _ => 1.0,
    };
    let out = species_target(ctx, &source, 0)?.unwrap_or_else(|| ctx.new_array());
    // FlattenIntoArray observes each HasProperty/Get before the next one.
    // An explicit stack also keeps deep inputs off the native call stack.
    let mut pending = vec![(source, 0usize, len, depth)];
    let mut at = 0;
    while let Some((array, i, length, depth)) = pending.last_mut() {
        if *i == *length {
            pending.pop();
            continue;
        }
        let index = *i;
        *i += 1;
        let Some(v) = present(ctx, array, index)? else {
            continue;
        };
        if *depth >= 1.0
            && is_array(ctx, &Value::Undefined, core::slice::from_ref(&v), 0)?.to_boolean()
        {
            let child_depth = *depth - 1.;
            if !ctx.tick() {
                return Err(ctx.instruction_limit());
            }
            if pending.len() >= 16384 {
                return ctx.throw_range("array nesting too deep");
            }
            let n = usize::try_from(ctx.length_of(&v)?)
                .map_err(|_| ctx.range_error("invalid length"))?;
            pending.push((v, 0, n, child_depth));
        } else {
            create_at(ctx, &out, at, v)?;
            at += 1;
        }
    }
    Ok(Value::Object(out))
}

/// The callback-taking methods, which differ only in what they do with each
/// result.
pub(crate) fn iterative(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    // Length is observable and precedes validation of the callback.
    let boxed;
    let this = if this.is_object() {
        this
    } else {
        boxed = Value::Object(ctx.to_object(this)?);
        &boxed
    };
    let len = usize::try_from(ctx.length_of(this)?)
        .map_err(|_| ctx.range_error("invalid array length"))?;
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the callback must be callable");
    }
    let this_arg = args.get(1).cloned().unwrap_or(Value::Undefined);

    if matches!(magic, FIND | SOME) {
        if let Some(value) =
            crate::vm::registers::find_field(ctx, this, &callback, len, magic == SOME)
        {
            return Ok(value);
        }
    }
    // The `findLast` family walks backwards.
    if matches!(magic, EVERY | SOME) {
        if let Some(ok) = crate::vm::registers::predicate(ctx, this, &callback, len, magic == EVERY)
        {
            return Ok(Value::Bool(ok));
        }
    }
    let backwards = matches!(magic, FIND_LAST | FIND_LAST_INDEX);
    let mut retry = if magic == FOR_EACH { 0 } else { usize::MAX };
    let mut done = 0;
    let order = Sweep::new(0..len, !backwards);

    // `forEach` and its relatives do not visit an index that has no element;
    // the `find` family does, and sees `undefined` there.
    let skips_holes = matches!(magic, FOR_EACH | MAP | FILTER | SOME | EVERY);
    // Species construction can change the source. For default arrays, transfer
    // the dense vector directly; materialize sparse storage only at a hole.
    let make = matches!(magic, MAP | FILTER);
    let mut target = if make {
        species_target(ctx, this, if magic == MAP { len } else { 0 })?
    } else {
        None
    };
    if make && target.is_none() && len == 0 {
        return Ok(Value::Object(
            ctx.take_array().unwrap_or_else(|| ctx.new_array()),
        ));
    }
    let ordinary_map = magic == MAP && target.is_none();
    if ordinary_map {
        if let Some(result) = crate::vm::registers::map_numbers(ctx, this, &callback, len) {
            return Ok(result);
        }
    }
    if make && target.is_none() {
        if let Some(result) =
            crate::vm::registers::collect_fields(ctx, this, &callback, len, ordinary_map)
        {
            return Ok(result);
        }
    }
    if ordinary_map && len > u32::MAX as usize {
        return ctx.throw_range("invalid array length");
    }
    let mut mapped = if make && target.is_none() {
        Vec::with_capacity(len.min(4096))
    } else {
        Vec::new()
    };
    let mut kept = 0;
    for i in order {
        if i < done {
            continue;
        }
        if i == retry && len - i >= 4 {
            // On a poll or a guard failure, run the first uncommitted
            // callback normally. It can mutate the remaining array.
            match crate::vm::registers::for_each(ctx, this, &callback, len, i) {
                None => retry = usize::MAX,
                Some(0) => retry = i.saturating_add(4),
                Some(n) => {
                    done = i + n;
                    retry = done.saturating_add(1);
                    continue;
                }
            }
        }
        if i % 256 == 255 && !ctx.tick() {
            return Err(ctx.instruction_limit());
        }
        // Only length is snapshotted. A callback may delete or replace the next value.
        let direct = match this {
            Value::Object(o) if i < u32::MAX as usize => o.borrow().indexed_data(i as u32, 8),
            _ => None,
        };
        let value = match direct {
            Some(v) => v,
            None => {
                let key = index_key(i as u64);
                if skips_holes && matches!(this,Value::Object(o) if !ctx.has_property(o,&key)?) {
                    None
                } else {
                    Some(ctx.get_property(this, &key)?)
                }
            }
        };
        let v = match value {
            Some(v) => v,
            None if skips_holes => {
                if ordinary_map && target.is_none() {
                    target = Some(ctx.new_array_from(core::mem::take(&mut mapped)));
                }
                continue;
            }
            None => Value::Undefined,
        };
        let saved = if matches!(magic, FILTER | FIND | FIND_LAST) {
            v.clone()
        } else {
            Value::Undefined
        };
        let r = ctx.call_array_callback(
            callback.clone(),
            this_arg.clone(),
            [v, Value::number(i as f64), this.clone()],
        )?;
        let v = saved;
        match magic {
            FOR_EACH => {}
            MAP | FILTER if magic == MAP || r.to_boolean() => {
                let item = if magic == MAP { r } else { v };
                if let Some(out) = &target {
                    if ordinary_map {
                        // The fresh default result is private until map returns.
                        // Its final length is set once, including trailing holes.
                        ctx.define_own(
                            out,
                            PropKey::Index(i as u32),
                            Property::data(item, PropFlags::C_W_E),
                        );
                    } else {
                        create_at(ctx, out, if magic == MAP { i as u64 } else { kept }, item)?;
                    }
                    kept += 1;
                } else {
                    mapped.push(item);
                }
            }
            FIND | FIND_LAST => {
                if r.to_boolean() {
                    return Ok(v);
                }
            }
            FIND_INDEX | FIND_LAST_INDEX => {
                if r.to_boolean() {
                    return Ok(Value::number(i as f64));
                }
            }
            SOME => {
                if r.to_boolean() {
                    return Ok(Value::Bool(true));
                }
            }
            EVERY if !r.to_boolean() => {
                return Ok(Value::Bool(false));
            }
            _ => {}
        }
    }

    Ok(match magic {
        // `map` builds a result as long as the original; `filter` starts
        // empty and takes what it keeps.
        MAP | FILTER => {
            if let Some(out) = target {
                let out = Value::Object(out);
                if ordinary_map {
                    ctx.set_property(
                        &out,
                        &PropKey::Str(ctx.names.length.clone()),
                        Value::number(len as f64),
                        true,
                    )?;
                }
                out
            } else {
                Value::Object(ctx.new_array_from(mapped))
            }
        }
        FIND | FIND_LAST => Value::Undefined,
        FIND_INDEX | FIND_LAST_INDEX => Value::Int(-1),
        SOME => Value::Bool(false),
        EVERY => Value::Bool(true),
        _ => Value::Undefined,
    })
}

/// `Array.prototype.reduce` and `reduceRight`.
pub(crate) fn reduce(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len =
        usize::try_from(ctx.length_of(&source)?).map_err(|_| ctx.range_error("invalid length"))?;
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the callback must be callable");
    }
    let mut acc = args.get(1).cloned();
    for i in Sweep::new(0..len, magic == FORWARD) {
        let Some(v) = present(ctx, &source, i)? else {
            continue;
        };
        acc = Some(if let Some(prev) = acc {
            ctx.call(
                callback.clone(),
                Value::Undefined,
                &[prev, v, Value::number(i as f64), source.clone()],
            )?
        } else {
            v
        });
    }
    acc.ok_or_else(|| ctx.type_error("reduce of an empty array with no initial value"))
}

/// `Array.prototype.copyWithin`.
fn copy_within(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let items = elements(ctx, this)?;
    let len = items.len();
    let target = relative_index(
        ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?,
        len,
    );
    let start = match args.get(1) {
        Some(v) if !v.is_undefined() => relative_index(ctx.to_integer_or_infinity(v)?, len),
        _ => 0,
    };
    let end = match args.get(2) {
        Some(v) if !v.is_undefined() => relative_index(ctx.to_integer_or_infinity(v)?, len),
        _ => len,
    };
    // The copied run is taken first, so overlapping ranges behave as if the
    // source were read in full before anything is written.
    let slice: Vec<Value> = if start < end {
        items[start..end].to_vec()
    } else {
        Vec::new()
    };
    let mut out = items;
    for (i, v) in slice.into_iter().enumerate() {
        if target + i >= len {
            break;
        }
        out[target + i] = v;
    }
    set_elements(ctx, this, out)?;
    Ok(this.clone())
}

/// `Array.prototype.flatMap`.
fn flat_map(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len =
        usize::try_from(ctx.length_of(&source)?).map_err(|_| ctx.range_error("invalid length"))?;
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the callback must be callable");
    }
    let receiver = args.get(1).cloned().unwrap_or(Value::Undefined);
    let out = species_target(ctx, &source, 0)?.unwrap_or_else(|| ctx.new_array());
    let mut at = 0;
    for i in 0..len {
        let Some(v) = present(ctx, &source, i)? else {
            continue;
        };
        let mapped = ctx.call_array_callback(
            callback.clone(),
            receiver.clone(),
            [v, Value::number(i as f64), source.clone()],
        )?;
        if is_array(ctx, &Value::Undefined, core::slice::from_ref(&mapped), 0)?.to_boolean() {
            let n = usize::try_from(ctx.length_of(&mapped)?)
                .map_err(|_| ctx.range_error("invalid length"))?;
            for j in 0..n {
                if let Some(item) = present(ctx, &mapped, j)? {
                    create_at(ctx, &out, at, item)?;
                    at += 1;
                }
            }
        } else {
            create_at(ctx, &out, at, mapped)?;
            at += 1;
        }
    }
    Ok(Value::Object(out))
}

fn to_sorted(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let comparator = args.first().cloned().unwrap_or(Value::Undefined);
    if !comparator.is_undefined() && !ctx.is_callable(&comparator) {
        return ctx.throw_type("the comparison function must be callable");
    }
    let obj = Value::Object(ctx.to_object(this)?);
    let len = ctx.length_of(&obj)?;
    if len > u32::MAX as u64 {
        return ctx.throw_range("invalid array length");
    }
    let mut items = Vec::with_capacity(len.min(4096) as usize);
    for i in 0..len {
        items.push(ctx.get_property(&obj, &index_key(i))?)
    }
    let (present, undefined): (Vec<Value>, Vec<Value>) =
        items.into_iter().partition(|v| !v.is_undefined());
    let mut sorted = merge_sort(ctx, present, &comparator)?;
    sorted.extend(undefined);
    Ok(Value::Object(ctx.new_array_from(sorted)))
}

fn to_reversed(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len = ctx.length_of(&source)?;
    let mut items = copy_storage(ctx, len)?;
    for i in (0..len).rev() {
        items.push(read_at(ctx, &source, i)?);
    }
    Ok(Value::Object(ctx.new_array_from(items)))
}

fn copy_storage(ctx: &mut Context, len: u64) -> JsResult<Vec<Value>> {
    if len > u32::MAX as u64 {
        return ctx.throw_range("invalid array length");
    }
    Ok(Vec::with_capacity(len.min(4096) as usize))
}

fn to_spliced(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len = ctx.length_of(&source)?;
    let n = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    let start = if n < 0.0 {
        (len as f64 + n).max(0.0) as u64
    } else {
        (n as u64).min(len)
    };
    let delete = match args.get(1) {
        None if args.is_empty() => 0,
        None => len - start,
        Some(v) => (ctx.to_integer_or_infinity(v)? as u64).min(len - start),
    };
    let size = len - delete + args.len().saturating_sub(2) as u64;
    if size > 9_007_199_254_740_991 {
        return ctx.throw_type("array-like length exceeded");
    }
    let mut items = copy_storage(ctx, size)?;
    for i in 0..start {
        items.push(read_at(ctx, &source, i)?);
    }
    items.extend(args.iter().skip(2).cloned());
    for i in start + delete..len {
        items.push(read_at(ctx, &source, i)?);
    }
    Ok(Value::Object(ctx.new_array_from(items)))
}

/// `Array.prototype.with` skips the replaced index entirely.
fn array_with(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let source = Value::Object(ctx.to_object(this)?);
    let len = ctx.length_of(&source)?;
    let n = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    let at = if n < 0.0 { len as f64 + n } else { n };
    if at < 0.0 || at >= len as f64 {
        return ctx.throw_range("the index is out of range");
    }
    let mut items = copy_storage(ctx, len)?;
    for i in 0..len {
        items.push(if i == at as u64 {
            args.get(1).cloned().unwrap_or(Value::Undefined)
        } else {
            read_at(ctx, &source, i)?
        });
    }
    Ok(Value::Object(ctx.new_array_from(items)))
}

// ---------------------------------------------------------------------------
// The array iterator
// ---------------------------------------------------------------------------

// Fast iteration is only valid with the built-in iterator, next and
// return protocol. Never invoke a getter while inspecting the descriptors.
pub(crate) fn standard_iteration(ctx: &Context, array: &JsObject) -> bool {
    standard_row(ctx, array, false)
}

// Only the first row in an interrupt-free span needs to check the
// shared prototype chain. Check identity and own overrides on every row.
pub(crate) fn standard_row(ctx: &Context, array: &JsObject, prototype_checked: bool) -> bool {
    fn original(v: Option<&Value>, expected: crate::object::NativeFn, tag: i32) -> bool {
        let Some(Value::Object(obj)) = v else {
            return false;
        };
        matches!(&obj.borrow().data,ObjectData::Function(crate::object::FunctionData::Native{func,magic,..}) if *magic==tag && *func as usize == expected as usize)
    }
    let Some(proto) = array.proto() else {
        return false;
    };
    if !ctx
        .intrinsics
        .array_prototype
        .as_ref()
        .is_some_and(|p| Gc::ptr_eq(p, proto))
    {
        return false;
    }
    let symbol = ctx.well_known.get(WellKnownSymbol::Iterator);
    if array.props().borrowed_symbol(symbol).is_some() {
        return false;
    }
    if prototype_checked {
        return true;
    }
    if !original(
        proto
            .borrow()
            .props()
            .borrowed_symbol(symbol)
            .and_then(|p| p.as_data()),
        iterator_method,
        ITER_VALUES,
    ) {
        return false;
    }
    let Some(it) = &ctx.intrinsics.array_iterator_prototype else {
        return false;
    };
    // Borrow the short intrinsic chain in place. Only absence is useful:
    // an accessor, proxy or changed return method needs IteratorClose.
    let Ok(it) = it.try_borrow() else {
        return false;
    };
    original(
        it.props()
            .borrowed_name(&ctx.names.next)
            .and_then(|p| p.as_data()),
        iterator_next,
        0,
    ) && no_close(&it, &ctx.names.r#return, 4)
}

fn no_close(o: &JsObject, close: &crate::string::JsStr, depth: u8) -> bool {
    if !matches!(o.data, ObjectData::None | ObjectData::Array(_)) || o.props().contains_name(close)
    {
        return false;
    }
    match o.proto() {
        None => true,
        Some(p) if depth > 1 => p.try_borrow().is_ok_and(|b| no_close(&b, close, depth - 1)),
        _ => false,
    }
}

pub(crate) fn needs_close(ctx: &Context) -> bool {
    ctx.intrinsics
        .array_iterator_prototype
        .as_ref()
        .is_some_and(|p| {
            !p.try_borrow()
                .is_ok_and(|b| no_close(&b, &ctx.names.r#return, 4))
        })
}

/// `keys`, `values` and `entries` all produce an array iterator.
fn iterator_method(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let obj = ctx.to_object(this)?;
    Ok(iterator_at(ctx, obj, 0, magic))
}

pub(crate) fn values_at(ctx: &mut Context, obj: Gc<JsObject>, index: u64) -> Value {
    iterator_at(ctx, obj, index, ITER_VALUES)
}

fn iterator_at(ctx: &mut Context, obj: Gc<JsObject>, index: u64, kind: i32) -> Value {
    let proto = ctx.intrinsics.array_iterator_prototype.clone();
    Value::Object(ctx.alloc_object(JsObject::with_data(
        ClassId::ArrayIterator,
        proto,
        ObjectData::ArrayIterator {
            target: Value::Object(obj),
            index,
            kind,
        },
    )))
}

fn install_iterator_prototype(ctx: &mut Context) {
    let base = ctx.intrinsics.iterator_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::ArrayIterator, base.clone()));
    ctx.define_method(&proto, "next", iterator_next, 0, 0);
    super::set_to_string_tag(ctx, &proto, "Array Iterator");
    ctx.intrinsics.array_iterator_prototype = Some(proto);

    // `%IteratorPrototype%[Symbol.iterator]` returns the iterator itself, which
    // is what makes an iterator iterable.
    if let Some(base) = base {
        let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
        ctx.define_symbol_method(&base, sym, "[Symbol.iterator]", self_iterator, 0, 0);
    }
}

fn self_iterator(
    _ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    Ok(this.clone())
}

fn iterator_next(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let Value::Object(obj) = this else {
        return ctx.throw_type("incompatible array iterator");
    };
    let (target, i, kind) = {
        let b = obj.borrow();
        let ObjectData::ArrayIterator {
            target,
            index,
            kind,
        } = &b.data
        else {
            drop(b);
            return ctx.throw_type("incompatible array iterator");
        };
        (target.clone(), *index, *kind)
    };
    let len = if target.is_undefined() {
        0
    } else if let Some(ty) = Context::typed_array_type(&target) {
        let Value::Object(o) = &target else {
            unreachable!()
        };
        super::typedarray::checked_length(ctx, o, ty, false)? as u64
    } else {
        ctx.length_of(&target)?
    };

    let result = ctx.new_object();
    if i >= len {
        if let ObjectData::ArrayIterator { target, .. } = &mut obj.borrow_mut().data {
            *target = Value::Undefined;
        }
        ctx.define_value(&result, "value", Value::Undefined, PropFlags::C_W_E);
        ctx.define_value(&result, "done", Value::Bool(true), PropFlags::C_W_E);
        return Ok(Value::Object(result));
    }
    if let ObjectData::ArrayIterator { index, .. } = &mut obj.borrow_mut().data {
        *index = i + 1;
    }

    let value = match kind {
        ITER_KEYS => Value::number(i as f64),
        ITER_VALUES => ctx.get_property(&target, &index_key(i))?,
        _ => {
            let v = ctx.get_property(&target, &index_key(i))?;
            let pair = ctx.new_array_from(vec![Value::number(i as f64), v]);
            Value::Object(pair)
        }
    };
    ctx.define_value(&result, "value", value, PropFlags::C_W_E);
    ctx.define_value(&result, "done", Value::Bool(false), PropFlags::C_W_E);
    Ok(Value::Object(result))
}

/// Keeps types named in the signatures above referenced.
const _: Option<Gc<JsObject>> = None;
const _: Option<JsString> = None;
