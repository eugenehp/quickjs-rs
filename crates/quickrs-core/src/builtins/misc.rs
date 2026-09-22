//! The remaining global functions and smaller built-ins.
//!
//! URI handling, `WeakRef`, `FinalizationRegistry` and `Atomics` live here
//! rather than each having a file of their own.

use crate::context::Context;
use crate::gc::{Gc, Trace, Tracer, WeakGc};
use crate::object::{ClassId, JsObject, ObjectData, PropFlags};
use crate::string::{JsStr, JsString, StringBuilder};
use crate::sys::prelude::*;
use crate::sys::Ptr;
use crate::value::{JsResult, Value};

pub fn install(ctx: &mut Context) {
    install_uri(ctx);
    install_weak_ref(ctx);
    install_atomics(ctx);
}

// ---------------------------------------------------------------------------
// URI encoding
// ---------------------------------------------------------------------------

fn install_uri(ctx: &mut Context) {
    let global = ctx.global();
    ctx.define_method(&global, "encodeURI", encode, 1, URI);
    ctx.define_method(&global, "encodeURIComponent", encode, 1, COMPONENT);
    ctx.define_method(&global, "decodeURI", decode, 1, URI);
    ctx.define_method(&global, "decodeURIComponent", decode, 1, COMPONENT);
    ctx.define_method(&global, "escape", escape, 1, 0);
    ctx.define_method(&global, "unescape", unescape, 1, 0);
}

const URI: i32 = 0;
const COMPONENT: i32 = 1;

/// Characters `encodeURI` leaves alone beyond the unreserved set.
const URI_RESERVED: &str = ";/?:@&=+$,#";
/// Always left alone by both encoders.
const UNRESERVED: &str = "-_.!~*'()";

fn is_unreserved(c: u32) -> bool {
    let Some(ch) = char::from_u32(c) else {
        return false;
    };
    ch.is_ascii_alphanumeric() || UNRESERVED.contains(ch)
}

fn encode(ctx: &mut Context, _t: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let s = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let mut out = StringBuilder::new();
    let mut i = 0;
    while i < s.len() {
        let Some((cp, width)) = s.code_point_at(i) else {
            break;
        };
        // An unpaired surrogate cannot be encoded as UTF-8.
        if (0xD800..0xE000).contains(&cp) {
            return Err(ctx.make_error(
                crate::context::ErrorKind::Uri,
                "URI malformed: lone surrogate",
            ));
        }
        let keep = is_unreserved(cp)
            || (magic == URI && char::from_u32(cp).is_some_and(|c| URI_RESERVED.contains(c)));
        if keep {
            out.push_code_point(cp);
        } else {
            // Percent-encode the UTF-8 bytes.
            let ch = char::from_u32(cp).expect("checked above");
            let mut buf = [0u8; 4];
            for b in ch.encode_utf8(&mut buf).as_bytes() {
                out.push_str(&format!("%{b:02X}"));
            }
        }
        i += width;
    }
    Ok(Value::Str(out.finish()))
}

fn decode(ctx: &mut Context, _t: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let s = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let mut bytes: Vec<u8> = Vec::new();
    let mut out = StringBuilder::new();
    let mut i = 0;

    // Bytes accumulate until a non-escape is reached, so a multi-byte sequence
    // decodes as one character.
    let flush = |bytes: &mut Vec<u8>, out: &mut StringBuilder| -> Result<(), ()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let text = core::str::from_utf8(bytes).map_err(|_| ())?;
        out.push_str(text);
        bytes.clear();
        Ok(())
    };

    while i < s.len() {
        let c = s.unit(i);
        if c == b'%' as u16 {
            if i + 2 >= s.len() {
                return Err(ctx.make_error(crate::context::ErrorKind::Uri, "URI malformed"));
            }
            let hi = char::from_u32(s.unit(i + 1) as u32).and_then(|c| c.to_digit(16));
            let lo = char::from_u32(s.unit(i + 2) as u32).and_then(|c| c.to_digit(16));
            let (Some(hi), Some(lo)) = (hi, lo) else {
                return Err(ctx.make_error(crate::context::ErrorKind::Uri, "URI malformed"));
            };
            let byte = (hi * 16 + lo) as u8;
            // `decodeURI` leaves the reserved set escaped.
            if magic == URI
                && byte < 0x80
                && char::from_u32(byte as u32).is_some_and(|c| URI_RESERVED.contains(c))
            {
                if flush(&mut bytes, &mut out).is_err() {
                    return Err(ctx.make_error(crate::context::ErrorKind::Uri, "URI malformed"));
                }
                out.push_str(&format!("%{:02X}", byte));
            } else {
                bytes.push(byte);
            }
            i += 3;
            continue;
        }
        if flush(&mut bytes, &mut out).is_err() {
            return Err(ctx.make_error(crate::context::ErrorKind::Uri, "URI malformed"));
        }
        out.push_unit(c);
        i += 1;
    }
    if flush(&mut bytes, &mut out).is_err() {
        return Err(ctx.make_error(crate::context::ErrorKind::Uri, "URI malformed"));
    }
    Ok(Value::Str(out.finish()))
}

/// The Annex B `escape`, which predates UTF-8 and encodes code units.
fn escape(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let s = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let mut out = StringBuilder::new();
    for i in 0..s.len() {
        let c = s.unit(i);
        let keep = char::from_u32(c as u32)
            .is_some_and(|ch| ch.is_ascii_alphanumeric() || "@*_+-./".contains(ch));
        if keep {
            out.push_unit(c);
        } else if c < 256 {
            out.push_str(&format!("%{c:02X}"));
        } else {
            out.push_str(&format!("%u{c:04X}"));
        }
    }
    Ok(Value::Str(out.finish()))
}

fn unescape(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let s = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let mut out = StringBuilder::new();
    let mut i = 0;
    let hex = |s: &JsStr, at: usize, n: usize| -> Option<u32> {
        let mut v = 0u32;
        for k in 0..n {
            let d = char::from_u32(s.at(at + k)? as u32)?.to_digit(16)?;
            v = v * 16 + d;
        }
        Some(v)
    };
    while i < s.len() {
        let c = s.unit(i);
        if c == b'%' as u16 {
            if s.at(i + 1) == Some(b'u' as u16) {
                if let Some(v) = hex(&s, i + 2, 4) {
                    out.push_unit(v as u16);
                    i += 6;
                    continue;
                }
            }
            if let Some(v) = hex(&s, i + 1, 2) {
                out.push_unit(v as u16);
                i += 3;
                continue;
            }
        }
        out.push_unit(c);
        i += 1;
    }
    Ok(Value::Str(out.finish()))
}

// ---------------------------------------------------------------------------
// WeakRef and FinalizationRegistry
// ---------------------------------------------------------------------------

/// A weak reference to an object.
pub struct WeakRefData {
    pub target: WeakGc<JsObject>,
}

impl Trace for WeakRefData {
    // Deliberately not traced: that is what makes the reference weak.
    fn trace(&self, _tracer: &mut dyn Tracer) {}
    fn clear(&mut self) {}
}

/// One `FinalizationRegistry` registration.
///
/// Both the target and the unregister token are held weakly, so a registration
/// never keeps alive the thing whose death it is waiting for.
pub struct Registration {
    target: WeakTarget,
    held: Value,
    token: WeakTarget,
}

/// A weakly held target or unregister token.
///
/// Symbols are reference-counted rather than collected, so a symbol target is
/// kept as-is: it simply never becomes unreachable, and its callback never runs.
pub enum WeakTarget {
    None,
    Object(WeakGc<JsObject>),
    Symbol(crate::symbol::Symbol),
}

impl WeakTarget {
    fn from_value(v: &Value) -> Option<WeakTarget> {
        match v {
            Value::Object(o) => Some(WeakTarget::Object(o.downgrade())),
            Value::Sym(s) => Some(WeakTarget::Symbol(s.clone())),
            _ => None,
        }
    }

    /// Whether the target has been collected, which is what makes a
    /// registration ready to fire.
    fn is_dead(&self) -> bool {
        match self {
            WeakTarget::Object(o) => o.upgrade().is_none(),
            _ => false,
        }
    }

    fn matches(&self, v: &Value) -> bool {
        match (self, v) {
            (WeakTarget::Object(a), Value::Object(b)) => match a.upgrade() {
                Some(a) => Gc::ptr_eq(&a, b),
                None => false,
            },
            (WeakTarget::Symbol(a), Value::Sym(b)) => Ptr::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// The registrations a `FinalizationRegistry` is holding.
pub struct RegistryData {
    pub callback: Value,
    entries: Vec<Registration>,
}

impl Trace for RegistryData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        // The callback and the held values are strong; the targets are not.
        self.callback.trace(tracer);
        for entry in &self.entries {
            entry.held.trace(tracer);
        }
    }

    fn clear(&mut self) {
        self.callback = Value::Undefined;
        self.entries.clear();
    }
}

impl RegistryData {
    /// Take the held values of every registration whose target has died.
    fn take_dead(&mut self) -> Vec<Value> {
        let mut dead = Vec::new();
        self.entries.retain(|entry| {
            if entry.target.is_dead() {
                dead.push(entry.held.clone());
                false
            } else {
                true
            }
        });
        dead
    }
}

/// Hand every registry the chance to notice that one of its targets has gone,
/// queueing a cleanup job for each registration that is ready to fire.
///
/// Reference counting frees an unreachable target immediately, so a
/// registration becomes ready as soon as the last reference to its target is
/// dropped; there is no collector pass to wait for.
pub fn sweep_registries(ctx: &mut Context) {
    let registries = ctx.take_registries();
    let mut live = Vec::with_capacity(registries.len());
    for weak in registries {
        let Some(registry) = weak.upgrade() else {
            continue;
        };
        let (callback, dead) = {
            let mut borrowed = registry.borrow_mut();
            match &mut borrowed.data {
                ObjectData::FinalizationRegistry(r) => (r.callback.clone(), r.take_dead()),
                _ => (Value::Undefined, Vec::new()),
            }
        };
        for held in dead {
            ctx.enqueue_job(callback.clone(), vec![held]);
        }
        live.push(weak);
    }
    ctx.restore_registries(live);
}

fn install_weak_ref(ctx: &mut Context) {
    let base = ctx.intrinsics.object_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::WeakRef, base.clone()));
    ctx.define_method(&proto, "deref", weak_ref_deref, 0, 0);
    super::set_to_string_tag(ctx, &proto, "WeakRef");
    ctx.new_constructor("WeakRef", weak_ref_constructor, 1, &proto, 0);

    let reg_proto = ctx.alloc_object(JsObject::new(ClassId::FinalizationRegistry, base));
    ctx.define_method(&reg_proto, "register", registry_register, 2, 0);
    ctx.define_method(&reg_proto, "unregister", registry_unregister, 1, 0);
    ctx.define_method(&reg_proto, "cleanupSome", registry_cleanup_some, 0, 0);
    super::set_to_string_tag(ctx, &reg_proto, "FinalizationRegistry");
    ctx.new_constructor(
        "FinalizationRegistry",
        registry_constructor,
        1,
        &reg_proto,
        0,
    );
}

fn weak_ref_constructor(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("WeakRef requires 'new'");
    }
    let Some(Value::Object(target)) = args.first() else {
        return ctx.throw_type("a WeakRef target must be an object");
    };
    let proto = ctx.intrinsics.object_prototype.clone();
    let _ = proto;
    let p = ctx
        .global_prototype_of("WeakRef")
        .or_else(|| ctx.intrinsics.object_prototype.clone());
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::WeakRef,
        p,
        ObjectData::WeakRef(WeakRefData {
            target: target.downgrade(),
        }),
    ));
    Ok(Value::Object(obj))
}

fn weak_ref_deref(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a WeakRef");
    };
    let target = match &o.borrow().data {
        ObjectData::WeakRef(w) => w.target.upgrade(),
        _ => return ctx.throw_type("not a WeakRef"),
    };
    Ok(match target {
        Some(t) => Value::Object(t),
        None => Value::Undefined,
    })
}

fn registry_constructor(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("FinalizationRegistry requires 'new'");
    }
    let callback = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&callback) {
        return ctx.throw_type("the cleanup callback must be callable");
    }
    let p = ctx
        .global_prototype_of("FinalizationRegistry")
        .or_else(|| ctx.intrinsics.object_prototype.clone());
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::FinalizationRegistry,
        p,
        ObjectData::FinalizationRegistry(Box::new(RegistryData {
            callback,
            entries: Vec::new(),
        })),
    ));
    // The sweep walks the registries rather than every object, so each one has
    // to announce itself. The list holds weak references, so being on it does
    // not keep the registry alive.
    ctx.register_registry(obj.downgrade());
    Ok(Value::Object(obj))
}

/// The registry `this` must be, with a message naming the method that wanted it.
fn registry_this(ctx: &mut Context, this: &Value, method: &str) -> JsResult<Gc<JsObject>> {
    match this {
        Value::Object(o) if matches!(o.borrow().data, ObjectData::FinalizationRegistry(_)) => {
            Ok(o.clone())
        }
        _ => {
            let msg = alloc::format!("FinalizationRegistry.prototype.{method} on a non-registry");
            ctx.throw_type(&msg)
        }
    }
}

fn registry_register(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let registry = registry_this(ctx, this, "register")?;
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let Some(target) = WeakTarget::from_value(&target) else {
        return ctx.throw_type("the target must be an object or symbol");
    };
    let held = args.get(1).cloned().unwrap_or(Value::Undefined);
    if target.matches(&held) {
        return ctx.throw_type("the held value must not be the target itself");
    }
    let token = match args.get(2) {
        None | Some(Value::Undefined) => WeakTarget::None,
        Some(v) => match WeakTarget::from_value(v) {
            Some(t) => t,
            None => return ctx.throw_type("the unregister token must be an object or symbol"),
        },
    };
    let mut borrowed = registry.borrow_mut();
    if let ObjectData::FinalizationRegistry(r) = &mut borrowed.data {
        r.entries.push(Registration {
            target,
            held,
            token,
        });
    }
    Ok(Value::Undefined)
}

fn registry_unregister(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let registry = registry_this(ctx, this, "unregister")?;
    let token = args.first().cloned().unwrap_or(Value::Undefined);
    if !token.is_object() && !token.is_symbol() {
        return ctx.throw_type("the unregister token must be an object or symbol");
    }
    let mut borrowed = registry.borrow_mut();
    let mut removed = false;
    if let ObjectData::FinalizationRegistry(r) = &mut borrowed.data {
        r.entries.retain(|entry| {
            if entry.token.matches(&token) {
                removed = true;
                false
            } else {
                true
            }
        });
    }
    Ok(Value::Bool(removed))
}

/// Run the pending cleanups now rather than waiting for the job queue.
fn registry_cleanup_some(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let registry = registry_this(ctx, this, "cleanupSome")?;
    let callback = match args.first() {
        None | Some(Value::Undefined) => match &registry.borrow().data {
            ObjectData::FinalizationRegistry(r) => r.callback.clone(),
            _ => Value::Undefined,
        },
        Some(v) if ctx.is_callable(v) => v.clone(),
        Some(_) => return ctx.throw_type("the cleanup callback must be callable"),
    };
    let dead = {
        let mut borrowed = registry.borrow_mut();
        match &mut borrowed.data {
            ObjectData::FinalizationRegistry(r) => r.take_dead(),
            _ => Vec::new(),
        }
    };
    for held in dead {
        ctx.call(callback.clone(), Value::Undefined, &[held])?;
    }
    Ok(Value::Undefined)
}

// ---------------------------------------------------------------------------
// Atomics
// ---------------------------------------------------------------------------

fn install_atomics(ctx: &mut Context) {
    let atomics = ctx.new_object();
    let global = ctx.global();
    ctx.define_value(
        &global,
        "Atomics",
        Value::Object(atomics.clone()),
        PropFlags::C_W,
    );
    super::set_to_string_tag(ctx, &atomics, "Atomics");

    for (i, name) in ATOMIC_OPS.iter().enumerate() {
        ctx.define_method(&atomics, name, atomic_op, 3, i as i32);
    }
    ctx.define_method(&atomics, "load", atomic_load, 2, 0);
    ctx.define_method(&atomics, "store", atomic_store, 3, 0);
    ctx.define_method(&atomics, "compareExchange", atomic_compare_exchange, 4, 0);
    ctx.define_method(&atomics, "isLockFree", atomic_is_lock_free, 1, 0);
    ctx.define_method(&atomics, "wait", atomic_wait, 4, 0);
    ctx.define_method(&atomics, "notify", atomic_notify, 3, 0);
}

/// The read-modify-write operations, in magic order.
static ATOMIC_OPS: &[&str] = &["add", "sub", "and", "or", "xor", "exchange"];

/// Resolve the `(array, index)` pair every `Atomics` method starts with.
fn atomic_target(ctx: &mut Context, args: &[Value]) -> JsResult<(Gc<JsObject>, usize)> {
    let Some(Value::Object(a)) = args.first() else {
        return ctx.throw_type("Atomics expects a typed array");
    };
    let ty = super::typedarray::ElementType::from_class(a.borrow().class);
    let Some(ty) = ty else {
        return ctx.throw_type("Atomics expects an integer typed array");
    };
    // Only the integer types may be operated on atomically.
    use super::typedarray::ElementType::*;
    if matches!(ty, Float16 | Float32 | Float64 | Uint8Clamped) {
        return ctx.throw_type("Atomics does not support this element type");
    }
    let index = ctx.to_index(args.get(1).unwrap_or(&Value::Undefined))?;
    if index >= ctx.typed_array_length(a) {
        return ctx.throw_range("the index is out of range");
    }
    Ok((a.clone(), index))
}

fn atomic_load(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (a, i) = atomic_target(ctx, args)?;
    Ok(ctx.typed_array_get(&a, i).unwrap_or(Value::Undefined))
}

fn atomic_store(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (a, i) = atomic_target(ctx, args)?;
    let raw = args.get(2).cloned().unwrap_or(Value::Undefined);
    // The value is converted before the store, and the conversion can detach
    // or shrink the buffer -- so the index is checked again afterwards.
    let ty = super::typedarray::ElementType::from_class(a.borrow().class);
    let converted = if ty.is_some_and(|t| t.is_bigint()) {
        Value::BigInt(ctx.to_bigint(&raw)?)
    } else {
        Value::number(ctx.to_number(&raw)?)
    };
    if i >= ctx.typed_array_length(&a) {
        return ctx.throw_range("the index is out of range");
    }
    ctx.typed_array_set(&a, i, &converted)?;
    // `store` returns the value it was given, converted, not what was stored.
    Ok(converted)
}

fn atomic_op(ctx: &mut Context, _t: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let (a, i) = atomic_target(ctx, args)?;
    let operand = args.get(2).cloned().unwrap_or(Value::Undefined);
    let old = ctx.typed_array_get(&a, i).unwrap_or(Value::Undefined);

    // A BigInt array operates on BigInt values; every other one on numbers.
    let new = if old.is_bigint() {
        let x = ctx.to_bigint(&old)?;
        let y = ctx.to_bigint(&operand)?;
        use crate::num::bigint::BigInt;
        let r = match magic {
            0 => BigInt::add(&x, &y),
            1 => BigInt::sub(&x, &y),
            2 => BigInt::bitand(&x, &y),
            3 => BigInt::bitor(&x, &y),
            4 => BigInt::bitxor(&x, &y),
            _ => (*y).clone(),
        };
        Value::bigint(r)
    } else {
        let x = crate::ops::f64_to_int32(ctx.to_number(&old)?);
        let y = crate::ops::f64_to_int32(ctx.to_number(&operand)?);
        let r = match magic {
            0 => x.wrapping_add(y),
            1 => x.wrapping_sub(y),
            2 => x & y,
            3 => x | y,
            4 => x ^ y,
            _ => y,
        };
        Value::Int(r)
    };
    ctx.typed_array_set(&a, i, &new)?;
    Ok(old)
}

fn atomic_compare_exchange(
    ctx: &mut Context,
    _t: &Value,
    args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let (a, i) = atomic_target(ctx, args)?;
    let expected = args.get(2).cloned().unwrap_or(Value::Undefined);
    let replacement = args.get(3).cloned().unwrap_or(Value::Undefined);
    let old = ctx.typed_array_get(&a, i).unwrap_or(Value::Undefined);
    // The comparison is on the stored representation, so the expected value is
    // converted the same way a store would convert it.
    let scratch_matches = {
        let before = old.clone();
        ctx.typed_array_set(&a, i, &expected)?;
        let converted = ctx.typed_array_get(&a, i).unwrap_or(Value::Undefined);
        ctx.typed_array_set(&a, i, &before)?;
        Value::same_value_zero(&converted, &old)
    };
    if scratch_matches {
        ctx.typed_array_set(&a, i, &replacement)?;
    }
    Ok(old)
}

fn atomic_is_lock_free(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let n = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    // Every access in this engine is under the runtime's own lock, so the
    // answer is the same for each width the specification asks about.
    Ok(Value::Bool(matches!(n as i64, 1 | 2 | 4 | 8)))
}

/// The address of element `index` inside a typed array's shared region, which
/// is what agents agree on when they wait and notify.
///
/// `None` when the array is not backed by shared memory, which `wait` refuses
/// and `notify` treats as having no one to wake.
fn shared_address(ctx: &mut Context, a: &Gc<JsObject>, index: usize) -> Option<usize> {
    let (buffer, offset) = match &a.borrow().data {
        crate::object::ObjectData::View(v) => (v.buffer.clone(), v.byte_offset),
        _ => return None,
    };
    let ty = super::typedarray::ElementType::from_class(a.borrow().class)?;
    let region = match &buffer.borrow().data {
        ObjectData::Buffer(b) => b.bytes.region(),
        _ => None,
    }?;
    let _ = ctx;
    Some(region.as_slice().as_ptr() as usize + offset + index * ty.size())
}

/// One agent parked on an address, waiting to be woken.
#[cfg(feature = "std")]
struct Waiter {
    address: usize,
    woken: bool,
    /// Identifies the entry across the removals other agents make, which an
    /// index into the list would not survive.
    id: u64,
}

#[cfg(feature = "std")]
struct WaitList {
    parked: std::sync::Mutex<Vec<Waiter>>,
    woke: std::sync::Condvar,
}

#[cfg(feature = "std")]
fn wait_list() -> &'static WaitList {
    // Shared by every agent in the process, which is the scope the
    // specification gives the wait list.
    static LIST: std::sync::OnceLock<WaitList> = std::sync::OnceLock::new();
    LIST.get_or_init(|| WaitList {
        parked: std::sync::Mutex::new(Vec::new()),
        woke: std::sync::Condvar::new(),
    })
}

fn atomic_wait(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (a, i) = atomic_target(ctx, args)?;
    // Only the two 32- and 64-bit signed types may be waited on.
    let ty = super::typedarray::ElementType::from_class(a.borrow().class);
    use super::typedarray::ElementType::*;
    if !matches!(ty, Some(Int32) | Some(BigInt64)) {
        return ctx.throw_type("Atomics.wait expects an Int32Array or a BigInt64Array");
    }
    let Some(address) = shared_address(ctx, &a, i) else {
        return ctx.throw_type("Atomics.wait expects a SharedArrayBuffer");
    };
    let expected = args.get(2).cloned().unwrap_or(Value::Undefined);
    let expected = if matches!(ty, Some(BigInt64)) {
        Value::BigInt(ctx.to_bigint(&expected)?)
    } else {
        Value::Int(ctx.to_int32(&expected)?)
    };
    let timeout = match args.get(3) {
        Some(v) if !v.is_undefined() => {
            let n = ctx.to_number(v)?;
            if n.is_nan() {
                f64::INFINITY
            } else {
                n.max(0.0)
            }
        }
        _ => f64::INFINITY,
    };

    let current = ctx.typed_array_get(&a, i).unwrap_or(Value::Undefined);
    if !Value::strict_equals(&current, &expected) {
        return Ok(Value::Str(ctx.intern("not-equal")));
    }
    Ok(Value::Str(ctx.intern(park(address, timeout))))
}

/// Block until woken or the timeout runs out, reporting which happened.
#[cfg(feature = "std")]
fn park(address: usize, timeout: f64) -> &'static str {
    use std::time::{Duration, Instant};
    let list = wait_list();
    let deadline = timeout
        .is_finite()
        .then(|| Instant::now() + Duration::from_secs_f64(timeout / 1000.0));
    let mut parked = list.parked.lock().expect("the wait list is never poisoned");
    static NEXT: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
    let id = NEXT.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    parked.push(Waiter {
        address,
        woken: false,
        id,
    });
    let outcome = loop {
        let slot = parked.iter().position(|w| w.id == id);
        // Gone from the list at all means something removed it, which only
        // happens on the way out.
        let Some(slot) = slot else { break "ok" };
        if parked[slot].woken {
            break "ok";
        }
        let wait = match deadline {
            Some(d) => match d.checked_duration_since(Instant::now()) {
                Some(left) if !left.is_zero() => left,
                _ => break "timed-out",
            },
            None => Duration::from_millis(50),
        };
        let (guard, _) = list
            .woke
            .wait_timeout(parked, wait)
            .expect("the wait list is never poisoned");
        parked = guard;
    };
    if let Some(slot) = parked.iter().position(|w| w.id == id) {
        parked.remove(slot);
    }
    outcome
}

/// Without threads no other agent exists, so a wait can only time out.
#[cfg(not(feature = "std"))]
fn park(_address: usize, _timeout: f64) -> &'static str {
    "timed-out"
}

fn atomic_notify(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (a, i) = atomic_target(ctx, args)?;
    let count = match args.get(2) {
        Some(v) if !v.is_undefined() => {
            let n = ctx.to_integer_or_infinity(v)?;
            if n <= 0.0 {
                0
            } else if n >= usize::MAX as f64 {
                usize::MAX
            } else {
                n as usize
            }
        }
        _ => usize::MAX,
    };
    // A buffer that is not shared has no other agent looking at it.
    let Some(address) = shared_address(ctx, &a, i) else {
        return Ok(Value::Int(0));
    };
    Ok(Value::Int(unpark(address, count) as i32))
}

#[cfg(feature = "std")]
fn unpark(address: usize, count: usize) -> usize {
    let list = wait_list();
    let mut parked = list.parked.lock().expect("the wait list is never poisoned");
    let mut woken = 0;
    for waiter in parked.iter_mut() {
        if woken >= count {
            break;
        }
        if waiter.address == address && !waiter.woken {
            waiter.woken = true;
            woken += 1;
        }
    }
    if woken > 0 {
        list.woke.notify_all();
    }
    woken
}

#[cfg(not(feature = "std"))]
fn unpark(_address: usize, _count: usize) -> usize {
    0
}

/// Keeps the string type named above referenced.
const _: Option<JsString> = None;
