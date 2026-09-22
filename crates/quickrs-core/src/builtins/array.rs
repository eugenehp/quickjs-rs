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
const FORWARD: i32 = 0;
const BACKWARD: i32 = 1;
const FOR_EACH: i32 = 0;
const MAP: i32 = 1;
const FILTER: i32 = 2;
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
fn is_array(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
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
fn from(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let source = args.first().cloned().unwrap_or(Value::Undefined);
    let mapper = args.get(1).cloned().unwrap_or(Value::Undefined);
    if !mapper.is_undefined() && !ctx.is_callable(&mapper) {
        return ctx.throw_type("the mapping function must be callable");
    }
    let this_arg = args.get(2).cloned().unwrap_or(Value::Undefined);

    // Prefer the iterator protocol; fall back to the array-like protocol.
    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    let iter_method = ctx.get_property(&source, &PropKey::Sym(sym))?;
    let items = if !iter_method.is_nullish() {
        ctx.iterate_to_vec(&source)?
    } else {
        ctx.array_like_to_vec(&source)?
    };

    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.into_iter().enumerate() {
        let v = if mapper.is_undefined() {
            item
        } else {
            ctx.call(
                mapper.clone(),
                this_arg.clone(),
                &[item, Value::Int(i as i32)],
            )?
        };
        out.push(v);
    }
    Ok(Value::Object(ctx.new_array_from(out)))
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
    // Only a real array asks its constructor.
    if o.borrow().array().is_none() {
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
    positions: Sweep,
    target: &Value,
    same_value_zero: bool,
) -> Option<Option<usize>> {
    let Value::Object(o) = this else {
        return None;
    };
    let b = o.borrow();
    let a = b.array()?;
    if !a.dense {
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

/// How long an array-like is, without reading its elements.
fn dense_len(this: &Value) -> Option<usize> {
    let Value::Object(o) = this else {
        return None;
    };
    let b = o.borrow();
    let a = b.array()?;
    a.dense.then_some(a.elements.len())
}

/// A run of indices in one direction or the other.
///
/// The methods that walk an array backwards need the same loop as the ones
/// that walk it forwards, and a `Vec` of the indices they mean to visit is a
/// whole array's worth of allocation to say `for i in 0..len`.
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
fn push(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    // A dense array appends without reading the whole thing first.
    if let Value::Object(o) = this {
        let appended = {
            let mut b = o.borrow_mut();
            match b.array_mut() {
                // The dense form only describes the array while its elements
                // account for the whole length.
                Some(a) if a.dense && a.length as usize == a.elements.len() => {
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
fn pop(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    if let Value::Object(o) = this {
        let popped = {
            let mut b = o.borrow_mut();
            match b.array_mut() {
                Some(a) if a.dense => {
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
        ctx.delete_property(o, &key, false)?;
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
    // A slice of an array keeps its shape: where there was no element there
    // is still none.
    let items = elements_present(ctx, this)?;
    let len = items.len();
    let start = match args.first() {
        Some(v) if !v.is_undefined() => relative_index(ctx.to_integer_or_infinity(v)?, len),
        _ => 0,
    };
    let end = match args.get(1) {
        Some(v) if !v.is_undefined() => relative_index(ctx.to_integer_or_infinity(v)?, len),
        _ => len,
    };
    let out = if start < end {
        items[start..end].to_vec()
    } else {
        Vec::new()
    };
    let n = out.len();
    species_result(ctx, this, out, n)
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
    present = merge_sort(ctx, present, &comparator)?;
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
    let items = elements(ctx, this)?;
    let sep = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_js_string(v)?,
        _ => ctx.intern(","),
    };
    let mut sb = crate::string::StringBuilder::new();
    for (i, v) in items.iter().enumerate() {
        if i > 0 {
            sb.push_js_string(&sep);
        }
        // `null` and `undefined` contribute the empty string.
        if v.is_nullish() {
            continue;
        }
        let s = ctx.to_js_string(v)?;
        sb.push_js_string(&s);
    }
    Ok(Value::Str(sb.finish()))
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
    // The arguments are converted first, since that can run script, and only
    // then is the array looked at.
    // `indexOf` passes over an index with no element: a hole is not an
    // element that happens to be `undefined`.
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let dense = dense_len(this);
    let items = match dense {
        Some(_) => Vec::new(),
        None => elements_present(ctx, this)?,
    };
    let len = dense.unwrap_or(items.len());
    if len == 0 {
        return Ok(Value::Int(-1));
    }
    let positions = if magic == FORWARD {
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
    // `indexOf` uses strict equality, so `NaN` is never found.
    if let Some(found) = search_dense(this, positions, &target, false) {
        return Ok(match found {
            Some(i) => Value::number(i as f64),
            None => Value::Int(-1),
        });
    }
    for i in Sweep::new(0..len, magic == FORWARD) {
        let Some(v) = &items[i] else { continue };
        if Value::strict_equals(v, &target) {
            return Ok(Value::number(i as f64));
        }
    }
    Ok(Value::Int(-1))
}

/// `Array.prototype.includes`, which unlike `indexOf` does find `NaN`.
fn includes(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let dense = dense_len(this);
    let items = match dense {
        Some(_) => Vec::new(),
        None => elements(ctx, this)?,
    };
    let len = dense.unwrap_or(items.len());
    let from = match args.get(1) {
        Some(v) => relative_index(ctx.to_integer_or_infinity(v)?, len),
        None => 0,
    };
    if let Some(found) = search_dense(this, Sweep::new(from..len, true), &target, true) {
        return Ok(Value::Bool(found.is_some()));
    }
    Ok(Value::Bool(
        items
            .iter()
            .skip(from)
            .any(|v| Value::same_value_zero(v, &target)),
    ))
}

/// `Array.prototype.at`.
fn at(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let items = elements(ctx, this)?;
    let n = match args.first() {
        Some(v) => ctx.to_integer_or_infinity(v)?,
        None => 0.0,
    };
    let idx = if n < 0.0 { items.len() as f64 + n } else { n };
    if idx < 0.0 || idx >= items.len() as f64 {
        return Ok(Value::Undefined);
    }
    Ok(items[idx as usize].clone())
}

/// `Array.prototype.flat`.
fn flat(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let depth = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_integer_or_infinity(v)?,
        _ => 1.0,
    };
    let items = elements(ctx, this)?;
    let mut out = Vec::new();
    flatten(ctx, items, depth, &mut out)?;
    Ok(Value::Object(ctx.new_array_from(out)))
}

fn flatten(ctx: &mut Context, items: Vec<Value>, depth: f64, out: &mut Vec<Value>) -> JsResult<()> {
    for v in items {
        let is_array = matches!(&v, Value::Object(o) if o.borrow().class == ClassId::Array);
        if depth >= 1.0 && is_array {
            let inner = ctx.array_like_to_vec(&v)?;
            flatten(ctx, inner, depth - 1.0, out)?;
        } else {
            out.push(v);
        }
    }
    Ok(())
}

/// The callback-taking methods, which differ only in what they do with each
/// result.
fn iterative(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the callback must be callable");
    }
    let this_arg = args.get(1).cloned().unwrap_or(Value::Undefined);
    let items = elements_present(ctx, this)?;
    let len = items.len();

    // The `findLast` family walks backwards.
    let backwards = matches!(magic, FIND_LAST | FIND_LAST_INDEX);
    let order = Sweep::new(0..len, !backwards);

    // `forEach` and its relatives do not visit an index that has no element;
    // the `find` family does, and sees `undefined` there.
    let skips_holes = matches!(magic, FOR_EACH | MAP | FILTER | SOME | EVERY);
    // `map` gives back an array of the same shape, hole for hole.
    let mut mapped: Vec<Option<Value>> = if magic == MAP {
        vec![None; len]
    } else {
        Vec::new()
    };
    for i in order {
        let v = match items[i].clone() {
            Some(v) => v,
            None if skips_holes => continue,
            None => Value::Undefined,
        };
        let r = ctx.call(
            callback.clone(),
            this_arg.clone(),
            &[v.clone(), Value::number(i as f64), this.clone()],
        )?;
        match magic {
            FOR_EACH => {}
            MAP => mapped[i] = Some(r),
            FILTER => {
                if r.to_boolean() {
                    mapped.push(Some(v));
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
        MAP => species_result(ctx, this, mapped, len)?,
        FILTER => species_result(ctx, this, mapped, 0)?,
        FIND | FIND_LAST => Value::Undefined,
        FIND_INDEX | FIND_LAST_INDEX => Value::Int(-1),
        SOME => Value::Bool(false),
        EVERY => Value::Bool(true),
        _ => Value::Undefined,
    })
}

/// `Array.prototype.reduce` and `reduceRight`.
fn reduce(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the callback must be callable");
    }
    // `reduce` passes over an index with no element rather than folding
    // `undefined` into the accumulator.
    let items = elements_present(ctx, this)?;
    let len = items.len();
    let mut iter = Sweep::new(0..len, magic == FORWARD).filter(|i| items[*i].is_some());
    let mut acc = match args.get(1) {
        Some(v) => v.clone(),
        None => {
            // With no initial value the first element seeds the accumulator,
            // and an empty array is an error rather than `undefined`.
            match iter.next().and_then(|i| items[i].clone()) {
                Some(v) => v,
                None => return ctx.throw_type("reduce of an empty array with no initial value"),
            }
        }
    };
    for i in iter {
        acc = ctx.call(
            callback.clone(),
            Value::Undefined,
            &[
                acc,
                items[i].clone().unwrap_or(Value::Undefined),
                Value::number(i as f64),
                this.clone(),
            ],
        )?;
    }
    Ok(acc)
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
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the callback must be callable");
    }
    let this_arg = args.get(1).cloned().unwrap_or(Value::Undefined);
    let items = elements(ctx, this)?;
    let mut mapped = Vec::with_capacity(items.len());
    for (i, v) in items.iter().enumerate() {
        mapped.push(ctx.call(
            callback.clone(),
            this_arg.clone(),
            &[v.clone(), Value::number(i as f64), this.clone()],
        )?);
    }
    // Exactly one level is flattened.
    let mut out = Vec::new();
    flatten(ctx, mapped, 1.0, &mut out)?;
    Ok(Value::Object(ctx.new_array_from(out)))
}

fn to_sorted(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let comparator = args.first().cloned().unwrap_or(Value::Undefined);
    if !comparator.is_undefined() && !ctx.is_callable(&comparator) {
        return ctx.throw_type("the comparison function must be callable");
    }
    let items = elements(ctx, this)?;
    let (present, undefined): (Vec<Value>, Vec<Value>) =
        items.into_iter().partition(|v| !v.is_undefined());
    let mut sorted = merge_sort(ctx, present, &comparator)?;
    sorted.extend(undefined);
    Ok(Value::Object(ctx.new_array_from(sorted)))
}

fn to_reversed(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let mut items = elements(ctx, this)?;
    items.reverse();
    Ok(Value::Object(ctx.new_array_from(items)))
}

fn to_spliced(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let mut items = elements(ctx, this)?;
    let len = items.len();
    let start = match args.first() {
        Some(v) => relative_index(ctx.to_integer_or_infinity(v)?, len),
        None => 0,
    };
    let delete_count = match args.get(1) {
        None if args.is_empty() => 0,
        None => len - start,
        Some(v) => {
            let n = ctx.to_integer_or_infinity(v)?;
            (n.max(0.0) as usize).min(len - start)
        }
    };
    items.splice(start..start + delete_count, args.iter().skip(2).cloned());
    Ok(Value::Object(ctx.new_array_from(items)))
}

/// `Array.prototype.with`, which replaces one element by copy.
fn array_with(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let mut items = elements(ctx, this)?;
    let len = items.len() as f64;
    let n = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    let i = if n < 0.0 { len + n } else { n };
    if i < 0.0 || i >= len {
        return ctx.throw_range("the index is out of range");
    }
    items[i as usize] = args.get(1).cloned().unwrap_or(Value::Undefined);
    Ok(Value::Object(ctx.new_array_from(items)))
}

// ---------------------------------------------------------------------------
// The array iterator
// ---------------------------------------------------------------------------

/// `keys`, `values` and `entries` all produce an array iterator.
fn iterator_method(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let obj = ctx.to_object(this)?;
    let proto = ctx.intrinsics.array_iterator_prototype.clone();
    let it = ctx.alloc_object(JsObject::with_data(
        ClassId::ArrayIterator,
        proto,
        ObjectData::None,
    ));
    // The iteration state lives in non-enumerable own properties, which keeps
    // the iterator ordinary while remaining invisible to script.
    ctx.define_value(&it, "__target", Value::Object(obj), PropFlags::NONE);
    ctx.define_value(&it, "__index", Value::Int(0), PropFlags::WRITABLE);
    ctx.define_value(&it, "__kind", Value::Int(magic), PropFlags::NONE);
    Ok(Value::Object(it))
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
    let target = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__target")))?;
    let index_key_name = PropKey::from_string(&ctx.intern("__index"));
    let index = ctx.get_property(this, &index_key_name)?;
    let kind = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__kind")))?;
    let i = ctx.to_length(&index)?;
    let kind = ctx.to_int32(&kind)?;
    let len = ctx.length_of(&target)?;

    let result = ctx.new_object();
    if i >= len {
        ctx.define_value(&result, "value", Value::Undefined, PropFlags::C_W_E);
        ctx.define_value(&result, "done", Value::Bool(true), PropFlags::C_W_E);
        return Ok(Value::Object(result));
    }
    ctx.set_property(this, &index_key_name, Value::number((i + 1) as f64), true)?;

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
