//! `ArrayBuffer`, the typed array views, and `DataView`.
//!
//! A typed array is an *integer-indexed exotic object*: `a[0]` does not consult
//! the property table at all, it reads the backing buffer. That is hooked into
//! the object model in [`crate::ops`], so ordinary property access finds
//! elements without every call site knowing about typed arrays.
//!
//! An index outside the view is not an error and not a prototype lookup: reading
//! gives `undefined` and writing is discarded, which is what distinguishes a
//! typed array from an `Array`.

use crate::context::Context;
use crate::gc::Gc;
use crate::names::WellKnownSymbol;
use crate::num::bigint::BigInt;
use crate::object::{BufferData, ClassId, JsObject, ObjectData, PropFlags, Property, ViewData};
use crate::sys::prelude::*;
use crate::sys::Ptr;
use crate::value::{JsResult, PropKey, Value};

/// The element type of a view.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ElementType {
    Int8,
    Uint8,
    Uint8Clamped,
    Int16,
    Uint16,
    Int32,
    Uint32,
    BigInt64,
    BigUint64,
    Float16,
    Float32,
    Float64,
}

impl ElementType {
    pub fn size(self) -> usize {
        use ElementType::*;
        match self {
            Int8 | Uint8 | Uint8Clamped => 1,
            Int16 | Uint16 | Float16 => 2,
            Int32 | Uint32 | Float32 => 4,
            BigInt64 | BigUint64 | Float64 => 8,
        }
    }

    /// True for the two that hold BigInt values rather than numbers.
    pub fn is_bigint(self) -> bool {
        matches!(self, ElementType::BigInt64 | ElementType::BigUint64)
    }

    pub fn class(self) -> ClassId {
        use ElementType::*;
        match self {
            Int8 => ClassId::Int8Array,
            Uint8 => ClassId::Uint8Array,
            Uint8Clamped => ClassId::Uint8ClampedArray,
            Int16 => ClassId::Int16Array,
            Uint16 => ClassId::Uint16Array,
            Int32 => ClassId::Int32Array,
            Uint32 => ClassId::Uint32Array,
            BigInt64 => ClassId::BigInt64Array,
            BigUint64 => ClassId::BigUint64Array,
            Float16 => ClassId::Float16Array,
            Float32 => ClassId::Float32Array,
            Float64 => ClassId::Float64Array,
        }
    }

    pub fn from_class(c: ClassId) -> Option<ElementType> {
        use ElementType::*;
        Some(match c {
            ClassId::Int8Array => Int8,
            ClassId::Uint8Array => Uint8,
            ClassId::Uint8ClampedArray => Uint8Clamped,
            ClassId::Int16Array => Int16,
            ClassId::Uint16Array => Uint16,
            ClassId::Int32Array => Int32,
            ClassId::Uint32Array => Uint32,
            ClassId::BigInt64Array => BigInt64,
            ClassId::BigUint64Array => BigUint64,
            ClassId::Float16Array => Float16,
            ClassId::Float32Array => Float32,
            ClassId::Float64Array => Float64,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        use ElementType::*;
        match self {
            Int8 => "Int8Array",
            Uint8 => "Uint8Array",
            Uint8Clamped => "Uint8ClampedArray",
            Int16 => "Int16Array",
            Uint16 => "Uint16Array",
            Int32 => "Int32Array",
            Uint32 => "Uint32Array",
            BigInt64 => "BigInt64Array",
            BigUint64 => "BigUint64Array",
            Float16 => "Float16Array",
            Float32 => "Float32Array",
            Float64 => "Float64Array",
        }
    }

    /// Every type, in the order the class ids are assigned.
    pub fn all() -> &'static [ElementType] {
        use ElementType::*;
        &[
            Uint8Clamped,
            Int8,
            Uint8,
            Int16,
            Uint16,
            Int32,
            Uint32,
            BigInt64,
            BigUint64,
            Float16,
            Float32,
            Float64,
        ]
    }
}

// ---------------------------------------------------------------------------
// Reading and writing elements
// ---------------------------------------------------------------------------

/// Decode one element from `bytes` at `offset`.
pub fn read_element(
    bytes: &[u8],
    offset: usize,
    ty: ElementType,
    little_endian: bool,
) -> Option<Value> {
    use ElementType::*;
    let size = ty.size();
    if offset + size > bytes.len() {
        return None;
    }
    let mut buf = [0u8; 8];
    buf[..size].copy_from_slice(&bytes[offset..offset + size]);
    // The engine's own views are always native order; `DataView` may ask for
    // the other one.
    if !little_endian {
        buf[..size].reverse();
    }
    Some(match ty {
        Int8 => Value::Int(buf[0] as i8 as i32),
        Uint8 | Uint8Clamped => Value::Int(buf[0] as i32),
        Int16 => Value::Int(i16::from_le_bytes([buf[0], buf[1]]) as i32),
        Uint16 => Value::Int(u16::from_le_bytes([buf[0], buf[1]]) as i32),
        Int32 => Value::Int(i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])),
        Uint32 => Value::number(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as f64),
        Float16 => Value::number(f16_to_f64(u16::from_le_bytes([buf[0], buf[1]]))),
        Float32 => Value::number(f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as f64),
        Float64 => Value::Float(f64::from_le_bytes(buf)),
        BigInt64 => Value::bigint(BigInt::from_i64(i64::from_le_bytes(buf))),
        BigUint64 => Value::bigint(BigInt::from_u64(u64::from_le_bytes(buf))),
    })
}

/// Encode one element into `bytes` at `offset`.
pub fn write_element(
    bytes: &mut [u8],
    offset: usize,
    ty: ElementType,
    little_endian: bool,
    raw: RawElement,
) {
    use ElementType::*;
    let size = ty.size();
    if offset + size > bytes.len() {
        return;
    }
    let mut buf = [0u8; 8];
    match (ty, raw) {
        (Int8 | Uint8, RawElement::Number(n)) => buf[0] = to_int32(n) as u8,
        (Uint8Clamped, RawElement::Number(n)) => buf[0] = clamp_u8(n),
        (Int16 | Uint16, RawElement::Number(n)) => {
            buf[..2].copy_from_slice(&(to_int32(n) as u16).to_le_bytes())
        }
        (Int32 | Uint32, RawElement::Number(n)) => {
            buf[..4].copy_from_slice(&to_int32(n).to_le_bytes())
        }
        (Float16, RawElement::Number(n)) => buf[..2].copy_from_slice(&f64_to_f16(n).to_le_bytes()),
        (Float32, RawElement::Number(n)) => buf[..4].copy_from_slice(&(n as f32).to_le_bytes()),
        (Float64, RawElement::Number(n)) => buf.copy_from_slice(&n.to_le_bytes()),
        (BigInt64 | BigUint64, RawElement::Big(v)) => buf.copy_from_slice(&v.to_le_bytes()),
        // A mismatched pair cannot happen: the caller converts by element type.
        _ => return,
    }
    if !little_endian {
        buf[..size].reverse();
    }
    bytes[offset..offset + size].copy_from_slice(&buf[..size]);
}

/// A value already converted for storage.
pub enum RawElement {
    Number(f64),
    Big(u64),
}

fn to_int32(n: f64) -> i32 {
    crate::ops::f64_to_int32(n)
}

/// `ToUint8Clamp`: round half to even, then clamp.
pub(crate) fn clamp_u8(n: f64) -> u8 {
    if n.is_nan() {
        return 0;
    }
    if n <= 0.0 {
        return 0;
    }
    if n >= 255.0 {
        return 255;
    }
    let f = crate::sys::fmath::floor(n);
    let diff = n - f;
    let r = if diff < 0.5 {
        f
    } else if diff > 0.5 {
        f + 1.0
    } else if (f as u64) % 2 == 0 {
        f
    } else {
        f + 1.0
    };
    r as u8
}

/// IEEE-754 half precision to double.
pub fn f16_to_f64(bits: u16) -> f64 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as f64;
    match exp {
        // Zero and subnormals.
        0 => sign * frac * crate::sys::fmath::powi(2.0, -24),
        // Infinity and NaN.
        31 => {
            if frac == 0.0 {
                sign * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => sign * (1.0 + frac / 1024.0) * crate::sys::fmath::powi(2.0, exp - 15),
    }
}

/// Double to IEEE-754 half precision, rounding to nearest even.
pub fn f64_to_f16(v: f64) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    let sign: u16 = if v.is_sign_negative() { 0x8000 } else { 0 };
    let a = crate::sys::fmath::abs(v);
    if a.is_infinite() || a >= 65520.0 {
        // Values at or above the rounding boundary become infinity.
        return sign | 0x7C00;
    }
    if a < crate::sys::fmath::powi(2.0, -24) {
        return sign;
    }
    if a < crate::sys::fmath::powi(2.0, -14) {
        // Subnormal.
        let scaled = a * crate::sys::fmath::powi(2.0, 24);
        return sign | (round_half_even(scaled) as u16);
    }
    let exp = crate::sys::fmath::floor(crate::sys::fmath::log2(a)) as i32;
    let exp = exp.clamp(-14, 15);
    let frac = a / crate::sys::fmath::powi(2.0, exp) - 1.0;
    let mut f = round_half_even(frac * 1024.0) as u16;
    let mut e = (exp + 15) as u16;
    // Rounding the fraction up can carry into the exponent.
    if f == 1024 {
        f = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
    }
    sign | (e << 10) | f
}

fn round_half_even(x: f64) -> f64 {
    let f = crate::sys::fmath::floor(x);
    let diff = x - f;
    if diff < 0.5 {
        f
    } else if diff > 0.5 {
        f + 1.0
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    }
}

// ---------------------------------------------------------------------------
// Access from the object model
// ---------------------------------------------------------------------------

impl Context {
    /// The element type of a typed array, if it is one.
    pub fn typed_array_type(v: &Value) -> Option<ElementType> {
        let Value::Object(o) = v else { return None };
        ElementType::from_class(o.borrow().class)
    }

    /// Number of elements currently in view.
    ///
    /// Recomputed each time rather than cached, because a resizable buffer can
    /// shrink underneath a length-tracking view.
    pub fn typed_array_length(&self, obj: &Gc<JsObject>) -> usize {
        let Some(ty) = ElementType::from_class(obj.borrow().class) else {
            return 0;
        };
        let b = obj.borrow();
        let ObjectData::View(view) = &b.data else {
            return 0;
        };
        let bb = view.buffer.borrow();
        let ObjectData::Buffer(buf) = &bb.data else {
            return 0;
        };
        Self::view_len(view, buf, ty)
    }

    #[inline]
    pub(crate) fn view_len(view: &ViewData, buf: &BufferData, ty: ElementType) -> usize {
        let len = buf.bytes.len();
        let detached = buf.detached;
        if detached || view.byte_offset > len {
            return 0;
        }
        let available = len - view.byte_offset;
        let byte_length = match view.byte_length {
            // A fixed-length view that no longer fits is out of bounds
            // entirely, not merely shortened.
            Some(n) if n > available => return 0,
            Some(n) => n,
            // A length-tracking view grows and shrinks with its buffer.
            None => available,
        };
        byte_length / ty.size()
    }

    /// The byte length of a `DataView`, which for a length-tracking view is
    /// whatever its buffer currently leaves after the offset.
    pub fn view_byte_length(&self, obj: &Gc<JsObject>) -> usize {
        let b = obj.borrow();
        let ObjectData::View(view) = &b.data else {
            return 0;
        };
        let bb = view.buffer.borrow();
        let (len, detached) = match &bb.data {
            ObjectData::Buffer(buf) => (buf.bytes.len(), buf.detached),
            _ => (0, true),
        };
        if detached || view.byte_offset > len {
            return 0;
        }
        let available = len - view.byte_offset;
        match view.byte_length {
            Some(n) if n > available => 0,
            Some(n) => n,
            None => available,
        }
    }

    /// Read element `index`, or `None` when it is out of range.
    pub fn typed_array_get(&self, obj: &Gc<JsObject>, index: usize) -> Option<Value> {
        let b = obj.borrow();
        let ty = ElementType::from_class(b.class)?;
        let ObjectData::View(view) = &b.data else {
            return None;
        };
        let bb = view.buffer.borrow();
        let ObjectData::Buffer(buf) = &bb.data else {
            return None;
        };
        if index >= Self::view_len(view, buf, ty) {
            return None;
        }
        let offset = view.byte_offset + index * ty.size();
        if ty == ElementType::Float32 {
            let bytes = buf.bytes.get(offset..offset + 4)?.try_into().ok()?;
            return Some(Value::number(f32::from_le_bytes(bytes) as f64));
        }
        read_element(&buf.bytes, offset, ty, true)
    }

    /// Write element `index`. Out of range writes are discarded, as the
    /// specification requires.
    pub fn typed_array_set(
        &mut self,
        obj: &Gc<JsObject>,
        index: usize,
        value: &Value,
    ) -> JsResult<()> {
        let Some(ty) = ElementType::from_class(obj.borrow().class) else {
            return Ok(());
        };
        // The value is converted even when the index is out of range, because
        // the conversion is observable.
        let raw = if ty.is_bigint() {
            let b = self.to_bigint(value)?;
            let truncated = b.as_uint_n(64);
            RawElement::Big(truncated.to_i64().map(|v| v as u64).unwrap_or_else(|| {
                // A 64-bit value that does not fit an `i64` is still exact in
                // the low 64 bits.
                u64::from_str_radix(&truncated.to_string_radix(16), 16).unwrap_or(0)
            }))
        } else {
            RawElement::Number(self.to_number(value)?)
        };
        // Coercion above may resize or detach the backing buffer.
        let b = obj.borrow();
        let ObjectData::View(view) = &b.data else {
            return Ok(());
        };
        let mut bb = view.buffer.borrow_mut();
        if let ObjectData::Buffer(buf) = &mut bb.data {
            if index >= Self::view_len(view, buf, ty) {
                return Ok(());
            }
            let offset = view.byte_offset + index * ty.size();
            // An immutable buffer silently absorbs the write, as assigning to
            // a non-writable property does in sloppy mode.
            if !buf.immutable {
                if let (ElementType::Float32, RawElement::Number(v)) = (ty, &raw) {
                    buf.bytes[offset..offset + 4].copy_from_slice(&(*v as f32).to_le_bytes());
                } else {
                    write_element(&mut buf.bytes, offset, ty, true, raw);
                }
            }
        }
        Ok(())
    }

    /// Allocate an `ArrayBuffer`, or `None` when the memory cannot be had.
    ///
    /// The length comes from script, so the allocation is asked for rather
    /// than assumed: a request the machine -- or an embedder's memory limit --
    /// cannot meet becomes an exception instead of an abort.
    pub fn try_new_array_buffer(&mut self, len: usize, shared: bool) -> Option<Gc<JsObject>> {
        count_event!("buffer_request");
        self.charge_buffer(len)?;
        let bytes = if shared {
            crate::buffer::Bytes::shared(len)
        } else {
            crate::buffer::Bytes::try_zeroed(len)?
        };
        let proto = if shared {
            self.intrinsics.shared_array_buffer_prototype.clone()
        } else {
            self.intrinsics.array_buffer_prototype.clone()
        };
        let class = if shared {
            ClassId::SharedArrayBuffer
        } else {
            ClassId::ArrayBuffer
        };
        Some(self.alloc_object(JsObject::with_data(
            class,
            proto,
            ObjectData::Buffer(BufferData {
                bytes,
                detached: false,
                max_byte_length: None,
                immutable: false,
                shared,
            }),
        )))
    }

    /// Allocate an `ArrayBuffer`.
    pub fn new_array_buffer(&mut self, len: usize, shared: bool) -> Gc<JsObject> {
        let proto = if shared {
            self.intrinsics.shared_array_buffer_prototype.clone()
        } else {
            self.intrinsics.array_buffer_prototype.clone()
        };
        let class = if shared {
            ClassId::SharedArrayBuffer
        } else {
            ClassId::ArrayBuffer
        };
        self.alloc_object(JsObject::with_data(
            class,
            proto,
            ObjectData::Buffer(BufferData {
                // A shared buffer's memory is reachable from every agent that
                // is handed it, so it is allocated apart from the object.
                bytes: if shared {
                    crate::buffer::Bytes::shared(len)
                } else {
                    crate::buffer::Bytes::zeroed(len)
                },
                detached: false,
                max_byte_length: None,
                immutable: false,
                shared,
            }),
        ))
    }

    /// Build a typed array over a buffer.
    /// Build a `DataView` over `buffer`.
    pub fn new_data_view(
        &mut self,
        buffer: Gc<JsObject>,
        byte_offset: usize,
        byte_length: Option<usize>,
    ) -> Value {
        let proto = self.intrinsics.data_view_prototype.clone();
        let obj = self.alloc_object(JsObject::with_data(
            ClassId::DataView,
            proto,
            ObjectData::View(ViewData {
                buffer,
                byte_offset,
                byte_length,
            }),
        ));
        Value::Object(obj)
    }

    pub fn new_typed_array(
        &mut self,
        ty: ElementType,
        buffer: Gc<JsObject>,
        byte_offset: usize,
        byte_length: Option<usize>,
    ) -> Gc<JsObject> {
        let index = ElementType::all()
            .iter()
            .position(|t| *t == ty)
            .unwrap_or(0);
        let proto = self.intrinsics.typed_array_prototypes.get(index).cloned();
        self.alloc_object(JsObject::with_data(
            ty.class(),
            proto,
            ObjectData::View(ViewData {
                buffer,
                byte_offset,
                byte_length,
            }),
        ))
    }
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

pub fn install(ctx: &mut Context) {
    install_array_buffer(ctx, false);
    install_array_buffer(ctx, true);
    install_typed_arrays(ctx);
    install_data_view(ctx);
}

fn install_array_buffer(ctx: &mut Context, shared: bool) {
    let base = ctx.intrinsics.object_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::Object, base));
    let magic = shared as i32;

    ctx.define_accessor(&proto, "byteLength", Some(buffer_byte_length), None);
    ctx.define_method(&proto, "slice", buffer_slice, 2, magic);
    ctx.define_accessor(&proto, "maxByteLength", Some(buffer_max_byte_length), None);
    ctx.define_accessor(&proto, "immutable", Some(buffer_immutable), None);
    ctx.define_method(&proto, "sliceToImmutable", buffer_slice_immutable, 2, magic);
    ctx.define_method(
        &proto,
        "transferToImmutable",
        buffer_transfer,
        0,
        TRANSFER_IMMUTABLE,
    );
    // The two spellings: an `ArrayBuffer` is resizable in both directions, a
    // `SharedArrayBuffer` only grows.
    if shared {
        ctx.define_accessor(&proto, "growable", Some(buffer_resizable), None);
        ctx.define_method(&proto, "grow", buffer_resize, 1, GROW_ONLY);
    } else {
        ctx.define_accessor(&proto, "resizable", Some(buffer_resizable), None);
        ctx.define_method(&proto, "resize", buffer_resize, 1, RESIZE_ANY);
    }
    if !shared {
        ctx.define_accessor(&proto, "detached", Some(buffer_detached), None);
        ctx.define_method(&proto, "transfer", buffer_transfer, 0, TRANSFER_KEEP);
        ctx.define_method(
            &proto,
            "transferToFixedLength",
            buffer_transfer,
            0,
            TRANSFER_FIXED,
        );
    }
    let name = if shared {
        "SharedArrayBuffer"
    } else {
        "ArrayBuffer"
    };
    super::set_to_string_tag(ctx, &proto, name);

    if shared {
        ctx.intrinsics.shared_array_buffer_prototype = Some(proto.clone());
    } else {
        ctx.intrinsics.array_buffer_prototype = Some(proto.clone());
    }
    let ctor = ctx.new_constructor(name, buffer_constructor, 1, &proto, magic);
    super::install_species(ctx, &ctor);
    if !shared {
        ctx.define_method(&ctor, "isView", is_view, 1, 0);
    }
}

/// The largest buffer this engine will consider, whatever the caller asks for.
///
/// A terabyte where a pointer is 64 bits wide, and half the address space where
/// it is 32, which is past anything that could actually be allocated either
/// way.
pub(crate) const MAX_BUFFER_LENGTH: usize = if usize::BITS >= 64 {
    1 << 40
} else {
    1 << (usize::BITS - 1)
};

pub(crate) fn buffer_constructor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("ArrayBuffer requires 'new'");
    }
    let len = ctx.to_index(args.first().unwrap_or(&Value::Undefined))?;
    // Coercion and the observable newTarget.prototype lookup precede
    // allocation. An options getter may itself allocate or throw.
    let mut maximum = None;
    if let Some(options) = args.get(1).filter(|v| v.is_object()) {
        let key = PropKey::from_string(&ctx.intern("maxByteLength"));
        let max = ctx.get_property(options, &key)?;
        if !max.is_undefined() {
            maximum = Some(ctx.to_index(&max)?);
        }
    }
    if maximum.is_some_and(|m| m < len) {
        return ctx.throw_range("maxByteLength must be at least the initial length");
    }
    let target = ctx.new_target().clone();
    let proto = if Value::same_value(&target, ctx.callee()) {
        None
    } else {
        let key = PropKey::Str(ctx.names.prototype.clone());
        ctx.get_property(&target, &key)?.as_object().cloned()
    };
    if len > MAX_BUFFER_LENGTH || maximum.is_some_and(|m| m > MAX_BUFFER_LENGTH) {
        return ctx.throw_range("invalid array buffer length");
    }
    if magic != 0 && maximum.is_some_and(|m| m > len) && !ctx.growable_shared_allowed() {
        return ctx.throw_range("a growable SharedArrayBuffer needs the host's allocator");
    }
    let Some(buffer) = ctx.try_new_array_buffer(len, magic != 0) else {
        return ctx.throw_internal("out of memory");
    };
    if let Some(proto) = proto {
        buffer.borrow_mut().set_proto(Some(proto));
    }
    if let Some(max) = maximum {
        if magic != 0 && ctx.charge_buffer(max - len).is_none() {
            return ctx.throw_range("buffer budget exceeded");
        }
        if let ObjectData::Buffer(b) = &mut buffer.borrow_mut().data {
            b.max_byte_length = Some(max);
            if magic != 0 {
                b.bytes = crate::buffer::Bytes::shared_reserved(len, max);
            }
        }
    }
    Ok(Value::Object(buffer))
}

fn this_buffer(ctx: &mut Context, this: &Value) -> JsResult<Gc<JsObject>> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not an ArrayBuffer");
    };
    if !matches!(o.borrow().data, ObjectData::Buffer(_)) {
        return ctx.throw_type("not an ArrayBuffer");
    }
    Ok(o.clone())
}

pub(crate) fn buffer_byte_length(
    ctx: &mut Context,
    this: &Value,
    _a: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let b = this_buffer(ctx, this)?;
    let n = match &b.borrow().data {
        ObjectData::Buffer(buf) if !buf.detached => buf.bytes.len(),
        _ => 0,
    };
    Ok(Value::number(n as f64))
}

fn buffer_detached(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let b = this_buffer(ctx, this)?;
    let d = match &b.borrow().data {
        ObjectData::Buffer(buf) => buf.detached,
        _ => false,
    };
    Ok(Value::Bool(d))
}

fn buffer_max_byte_length(
    ctx: &mut Context,
    this: &Value,
    _a: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let b = this_buffer(ctx, this)?;
    let n = match &b.borrow().data {
        // A fixed buffer reports its own length.
        ObjectData::Buffer(buf) => buf.max_byte_length.unwrap_or(buf.bytes.len()),
        _ => 0,
    };
    Ok(Value::number(n as f64))
}

fn buffer_resizable(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let b = this_buffer(ctx, this)?;
    let r = match &b.borrow().data {
        ObjectData::Buffer(buf) => buf.max_byte_length.is_some(),
        _ => false,
    };
    Ok(Value::Bool(r))
}

/// `ArrayBuffer.prototype.resize` and `SharedArrayBuffer.prototype.grow`.
const RESIZE_ANY: i32 = 0;
const GROW_ONLY: i32 = 1;

fn buffer_resize(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let b = this_buffer(ctx, this)?;
    let current = match &b.borrow().data {
        ObjectData::Buffer(buf) => buf.bytes.len(),
        _ => 0,
    };
    let requested = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_index(v)?,
        // `resize()` with no argument shrinks to nothing, which is what the
        // tests use to detach a view's backing range.
        _ => 0,
    };
    let max = match &b.borrow().data {
        ObjectData::Buffer(buf) => buf.max_byte_length,
        _ => None,
    };
    let Some(max) = max else {
        return ctx.throw_type("the buffer is not resizable");
    };
    if requested > max {
        return ctx.throw_range("invalid array buffer length");
    }
    // `SharedArrayBuffer.prototype.grow` only ever grows.
    if magic == GROW_ONLY && requested < current {
        return ctx.throw_range("invalid array buffer length");
    }
    if magic != GROW_ONLY
        && ctx
            .charge_buffer(requested.saturating_sub(current))
            .is_none()
    {
        return ctx.throw_range("buffer budget exceeded");
    }
    let resized = match &mut b.borrow_mut().data {
        // Growing zero-fills, which is what a fresh allocation would give.
        ObjectData::Buffer(buf) => buf.bytes.resize(requested, 0),
        _ => false,
    };
    if !resized {
        // Only external memory can refuse, and only because the host did.
        return ctx.throw_internal("out of memory");
    }
    Ok(Value::Undefined)
}

/// `ArrayBuffer.prototype.immutable`.
fn buffer_immutable(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let b = this_buffer(ctx, this)?;
    let immutable = match &b.borrow().data {
        ObjectData::Buffer(buf) => buf.immutable,
        _ => false,
    };
    Ok(Value::Bool(immutable))
}

/// `ArrayBuffer.prototype.sliceToImmutable`: like `slice`, but the result can
/// never be written to, so it needs no species constructor.
fn buffer_slice_immutable(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let b = this_buffer(ctx, this)?;
    let bytes = match &b.borrow().data {
        ObjectData::Buffer(buf) if !buf.detached => buf.bytes.clone(),
        _ => return ctx.throw_type("the buffer is detached"),
    };
    let len = bytes.len();
    let start = relative_index(ctx, args.first(), len)?;
    let end = match args.get(1) {
        Some(v) if !v.is_undefined() => relative_index(ctx, Some(v), len)?,
        _ => len,
    };
    if ctx.charge_buffer(end.saturating_sub(start)).is_none() {
        return ctx.throw_range("buffer budget exceeded");
    }
    let slice = if start < end {
        bytes[start..end].to_vec()
    } else {
        Vec::new()
    };
    let out = ctx.new_array_buffer(0, magic != 0);
    if let ObjectData::Buffer(buf) = &mut out.borrow_mut().data {
        buf.bytes = slice.into();
        buf.immutable = true;
    }
    Ok(Value::Object(out))
}

fn buffer_slice(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let b = this_buffer(ctx, this)?;
    let len = match &b.borrow().data {
        ObjectData::Buffer(buf) if !buf.detached => buf.bytes.len(),
        _ => return ctx.throw_type("the buffer is detached"),
    };
    let start = relative_index(ctx, args.first(), len)?;
    let end = match args.get(1) {
        Some(v) if !v.is_undefined() => relative_index(ctx, Some(v), len)?,
        _ => len,
    };
    let count = end.saturating_sub(start);

    // The result comes from the species constructor, which is script and may
    // detach or resize this very buffer before it returns.
    let name = if magic != 0 {
        "SharedArrayBuffer"
    } else {
        "ArrayBuffer"
    };
    let default = ctx.global_value(name);
    let ctor = super::species_constructor(ctx, this, default)?;
    let out = ctx.construct(ctor, &[Value::number(count as f64)])?;
    let Value::Object(out_obj) = &out else {
        return ctx.throw_type("the species constructor did not return a buffer");
    };
    let out_len = match &out_obj.borrow().data {
        ObjectData::Buffer(buf) if !buf.detached => buf.bytes.len(),
        _ => return ctx.throw_type("the species constructor did not return a buffer"),
    };
    if out_len < count {
        return ctx.throw_type("the species constructor returned too small a buffer");
    }

    let bytes = match &b.borrow().data {
        ObjectData::Buffer(buf) if !buf.detached => buf.bytes.clone(),
        _ => return ctx.throw_type("ArrayBuffer is detached"),
    };
    if start + count > bytes.len() {
        return ctx.throw_type("ArrayBuffer is detached");
    }
    if let ObjectData::Buffer(buf) = &mut out_obj.borrow_mut().data {
        buf.bytes[..count].copy_from_slice(&bytes[start..start + count]);
    }
    Ok(out)
}

/// `ArrayBuffer.prototype.transfer` and `transferToFixedLength`.
///
/// Both detach the source and hand its bytes to a new buffer. They differ in
/// what the result may become: `transfer` keeps a resizable buffer resizable,
/// while `transferToFixedLength` always produces a fixed one.
fn buffer_transfer(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let immutable = magic == TRANSFER_IMMUTABLE;
    let fixed = immutable || magic == TRANSFER_FIXED;
    let b = this_buffer(ctx, this)?;
    // The new length is read before the source is detached: converting it can
    // run script, which must still see an attached buffer.
    let requested = match args.first() {
        Some(v) if !v.is_undefined() => Some(ctx.to_index(v)?),
        _ => None,
    };
    // The resize happens while the source is still attached: if the host
    // refuses, nothing has been disturbed and the source is left as it was.
    if let Some(n) = requested {
        let current = match &b.borrow().data {
            ObjectData::Buffer(buf) => buf.bytes.len(),
            _ => 0,
        };
        if ctx.charge_buffer(n.saturating_sub(current)).is_none() {
            return ctx.throw_range("buffer budget exceeded");
        }
        let resized = match &mut b.borrow_mut().data {
            ObjectData::Buffer(buf) if !buf.detached => buf.bytes.resize(n, 0),
            ObjectData::Buffer(_) => return ctx.throw_type("the buffer is already detached"),
            _ => false,
        };
        if !resized {
            return ctx.throw_internal("out of memory");
        }
    }
    let (bytes, max) = match &mut b.borrow_mut().data {
        ObjectData::Buffer(buf) if !buf.detached => {
            buf.detached = true;
            (core::mem::take(&mut buf.bytes), buf.max_byte_length)
        }
        _ => return ctx.throw_type("the buffer is already detached"),
    };
    let out = ctx.new_array_buffer(0, false);
    if let ObjectData::Buffer(buf) = &mut out.borrow_mut().data {
        buf.bytes = bytes;
        buf.max_byte_length = if fixed { None } else { max };
        buf.immutable = immutable;
    }
    Ok(Value::Object(out))
}

const TRANSFER_KEEP: i32 = 0;
const TRANSFER_FIXED: i32 = 1;
const TRANSFER_IMMUTABLE: i32 = 2;

fn is_view(_ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    Ok(Value::Bool(matches!(args.first(), Some(Value::Object(o))
        if matches!(o.borrow().data, ObjectData::View(_)))))
}

fn relative_index(ctx: &mut Context, v: Option<&Value>, len: usize) -> JsResult<usize> {
    let Some(v) = v else { return Ok(0) };
    if v.is_undefined() {
        return Ok(0);
    }
    let n = ctx.to_integer_or_infinity(v)?;
    Ok(if n < 0.0 {
        (len as f64 + n).max(0.0) as usize
    } else {
        (n as usize).min(len)
    })
}

// ---------------------------------------------------------------------------
// The typed array constructors
// ---------------------------------------------------------------------------

fn install_typed_arrays(ctx: &mut Context) {
    // `%TypedArray%` is the shared abstract superclass: the concrete
    // constructors inherit from it, and the methods live on its prototype.
    let object_proto = ctx.intrinsics.object_prototype.clone();
    let base_proto = ctx.alloc_object(JsObject::new(ClassId::Object, object_proto));

    ctx.define_accessor(&base_proto, "length", Some(ta_length), None);
    ctx.define_accessor(&base_proto, "byteLength", Some(ta_byte_length), None);
    ctx.define_accessor(&base_proto, "byteOffset", Some(ta_byte_offset), None);
    ctx.define_accessor(&base_proto, "buffer", Some(ta_buffer), None);
    ctx.define_method(&base_proto, "set", ta_set, 1, 0);
    ctx.define_method(&base_proto, "subarray", ta_subarray, 2, 0);
    ctx.define_method(&base_proto, "fill", ta_fill, 1, 0);
    ctx.define_method(&base_proto, "at", ta_at, 1, 0);
    ctx.define_method(&base_proto, "slice", ta_slice, 2, 0);
    ctx.define_method(&base_proto, "join", ta_join, 1, 0);
    ctx.define_method(&base_proto, "toString", ta_to_string, 0, 0);
    ctx.define_method(&base_proto, "copyWithin", ta_copy_within, 2, 0);
    ctx.define_method(&base_proto, "with", ta_with, 2, 0);
    ctx.define_method(&base_proto, "toReversed", ta_to_reversed, 0, 0);
    ctx.define_method(&base_proto, "toSorted", ta_to_sorted, 1, 0);
    ctx.define_method(&base_proto, "sort", ta_sort, 1, 0);
    ctx.define_method(&base_proto, "indexOf", ta_index_of, 1, FORWARD);
    ctx.define_method(&base_proto, "lastIndexOf", ta_index_of, 1, BACKWARD);
    ctx.define_method(&base_proto, "includes", ta_index_of, 1, INCLUDES);
    ctx.define_method(&base_proto, "reverse", ta_reverse, 0, 0);
    ctx.define_method(&base_proto, "map", ta_map, 1, MAP);
    ctx.define_method(&base_proto, "filter", ta_map, 1, FILTER);

    ctx.define_method(&base_proto, "forEach", ta_for_each, 1, 0);

    // The generic iteration methods work by reading `length` and indexing, so
    // the `Array.prototype` implementations apply unchanged.
    let array_proto = ctx
        .intrinsics
        .array_prototype
        .clone()
        .expect("installed earlier");
    for name in [
        "find",
        "findIndex",
        "findLast",
        "findLastIndex",
        "some",
        "every",
        "reduce",
        "reduceRight",
        "keys",
        "values",
        "entries",
        "toLocaleString",
    ] {
        let key = PropKey::from_string(&ctx.intern(name));
        let f = array_proto
            .borrow()
            .get_own(&key)
            .and_then(|p| p.as_data().cloned());
        if let Some(f) = f {
            ctx.define_own(&base_proto, key, Property::data(f, PropFlags::C_W));
        }
    }
    let values = base_proto
        .borrow()
        .get_own(&PropKey::from_string(&ctx.intern("values")))
        .and_then(|p| p.as_data().cloned());
    if let Some(v) = values {
        let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
        ctx.define_own(
            &base_proto,
            PropKey::Sym(sym),
            Property::data(v, PropFlags::C_W),
        );
    }

    // `%TypedArray%.prototype[Symbol.toStringTag]` is a getter that reports the
    // concrete constructor's name, and `undefined` for anything else.
    let tag = ctx.new_native_function(ta_to_string_tag, "get [Symbol.toStringTag]", 0, 0);
    let sym = ctx.well_known.get(WellKnownSymbol::ToStringTag).clone();
    ctx.define_own(
        &base_proto,
        PropKey::Sym(sym),
        Property::accessor(Some(Value::Object(tag)), None, PropFlags::CONFIGURABLE),
    );

    ctx.intrinsics.typed_array_prototype = Some(base_proto.clone());

    // `%TypedArray%` itself: not reachable by name, but it is the prototype of
    // every concrete constructor and the home of `from`, `of` and the species
    // hook they all inherit.
    let base_ctor = ctx.new_native_function(ta_abstract, "TypedArray", 0, 0);
    ctx.set_ctor_kind(&base_ctor, crate::object::CtorKind::Constructor);
    ctx.define_own(
        &base_ctor,
        PropKey::Str(ctx.names.prototype.clone()),
        Property::data(Value::Object(base_proto.clone()), PropFlags::NONE),
    );
    ctx.define_own(
        &base_proto,
        PropKey::Str(ctx.names.constructor.clone()),
        Property::data(Value::Object(base_ctor.clone()), PropFlags::C_W),
    );
    ctx.define_method(&base_ctor, "from", ta_from, 1, 0);
    ctx.define_method(&base_ctor, "of", ta_of, 0, 0);
    super::install_species(ctx, &base_ctor);
    ctx.intrinsics.typed_array_constructor = Some(base_ctor.clone());

    for (i, ty) in ElementType::all().iter().enumerate() {
        let proto = ctx.alloc_object(JsObject::new(ClassId::Object, Some(base_proto.clone())));
        ctx.define_value(
            &proto,
            "BYTES_PER_ELEMENT",
            Value::number(ty.size() as f64),
            PropFlags::NONE,
        );
        ctx.intrinsics.typed_array_prototypes.push(proto.clone());
        let ctor = ctx.new_constructor(ty.name(), ta_constructor, 3, &proto, i as i32);
        ctor.borrow_mut().set_proto(Some(base_ctor.clone()));
        ctx.intrinsics.typed_array_constructors.push(ctor.clone());
        ctx.define_value(
            &ctor,
            "BYTES_PER_ELEMENT",
            Value::number(ty.size() as f64),
            PropFlags::NONE,
        );
    }
}

fn ta_to_string_tag(_ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let Value::Object(o) = this else {
        return Ok(Value::Undefined);
    };
    let class = o.borrow().class;
    Ok(match ElementType::from_class(class) {
        Some(ty) => Value::Str(crate::string::JsString::from_str(ty.name())),
        None => Value::Undefined,
    })
}

pub(crate) fn ta_constructor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let target = ctx.new_target().clone();
    if Value::same_value(&target, ctx.callee()) || target.is_undefined() {
        return make_typed_array(ctx, args, magic);
    }
    let key = PropKey::Str(ctx.names.prototype.clone());
    let proto = ctx.get_property(&target, &key)?.as_object().cloned();
    let value = make_typed_array(ctx, args, magic)?;
    if let (Some(p), Value::Object(o)) = (proto, &value) {
        o.borrow_mut().set_proto(Some(p))
    }
    Ok(value)
}
fn make_typed_array(ctx: &mut Context, args: &[Value], magic: i32) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("a typed array constructor requires 'new'");
    }
    let ty = ElementType::all()[magic as usize];
    let size = ty.size();

    match args.first() {
        // `new Int8Array(length)`
        None | Some(Value::Undefined) => {
            let buffer = ctx.new_array_buffer(0, false);
            Ok(Value::Object(ctx.new_typed_array(ty, buffer, 0, Some(0))))
        }
        Some(Value::Object(o)) if matches!(o.borrow().data, ObjectData::Buffer(_)) => {
            // `new Int8Array(buffer, byteOffset, length)`
            let buffer = o.clone();
            let (buffer_len, detached) = match &buffer.borrow().data {
                ObjectData::Buffer(b) => (b.bytes.len(), b.detached),
                _ => (0, false),
            };
            // A detached buffer has no storage to view, and saying so as a
            // TypeError is what distinguishes it from a bad offset.
            if detached {
                return ctx.throw_type("the buffer is detached");
            }
            let offset = match args.get(1) {
                Some(v) => ctx.to_index(v)?,
                None => 0,
            };
            if offset % size != 0 {
                return ctx.throw_range("the byte offset must be a multiple of the element size");
            }
            if offset > buffer_len {
                return ctx.throw_range("the byte offset is out of range");
            }
            let byte_length = match args.get(2) {
                Some(v) if !v.is_undefined() => {
                    let n = ctx.to_index(v)?;
                    let bytes = n * size;
                    if offset + bytes > buffer_len {
                        return ctx.throw_range("the length is out of range");
                    }
                    Some(bytes)
                }
                _ => {
                    // A view onto a resizable buffer with no explicit length
                    // tracks it, so growing the buffer grows the view.
                    let resizable = matches!(
                        &buffer.borrow().data,
                        ObjectData::Buffer(b) if b.max_byte_length.is_some()
                    );
                    if resizable {
                        None
                    } else {
                        if (buffer_len - offset) % size != 0 {
                            return ctx.throw_range(
                                "the buffer length must be a multiple of the element size",
                            );
                        }
                        Some(buffer_len - offset)
                    }
                }
            };
            Ok(Value::Object(ctx.new_typed_array(
                ty,
                buffer,
                offset,
                byte_length,
            )))
        }
        Some(Value::Object(_)) => {
            // `new Int8Array(arrayLike | iterable)`
            let source = args[0].clone();
            let source_ty = match &source {
                Value::Object(o) => ElementType::from_class(o.borrow().class),
                _ => None,
            };
            // A BigInt array and a number array hold different content types,
            // and one cannot be built from the other.
            if let Some(src_ty) = source_ty {
                if src_ty.is_bigint() != ty.is_bigint() {
                    return ctx.throw_type("cannot mix BigInt and number typed arrays");
                }
            }
            let items = if source_ty.is_some() {
                // Copying from another typed array reads it element by element.
                let Value::Object(src) = &source else {
                    unreachable!()
                };
                let n = ctx.typed_array_length(src);
                (0..n)
                    .map(|i| ctx.typed_array_get(src, i).unwrap_or(Value::Undefined))
                    .collect()
            } else {
                let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
                let iter = ctx.get_property(&source, &PropKey::Sym(sym))?;
                if ctx.is_callable(&iter) {
                    ctx.iterate_to_vec(&source)?
                } else {
                    ctx.array_like_to_vec(&source)?
                }
            };
            let Some(buffer) = ctx.try_new_array_buffer(items.len() * size, false) else {
                return ctx.throw_internal("out of memory");
            };
            let arr = ctx.new_typed_array(ty, buffer, 0, Some(items.len() * size));
            for (i, v) in items.iter().enumerate() {
                ctx.typed_array_set(&arr, i, v)?;
            }
            Ok(Value::Object(arr))
        }
        Some(v) => {
            let n = ctx.to_index(v)?;
            let Some(buffer) = ctx.try_new_array_buffer(n * size, false) else {
                return ctx.throw_internal("out of memory");
            };
            Ok(Value::Object(ctx.new_typed_array(
                ty,
                buffer,
                0,
                Some(n * size),
            )))
        }
    }
}

/// Whether the buffer behind a view has been detached.
fn is_detached(obj: &Gc<JsObject>) -> bool {
    let b = obj.borrow();
    let ObjectData::View(v) = &b.data else {
        return false;
    };
    let bb = v.buffer.borrow();
    match &bb.data {
        ObjectData::Buffer(buf) => buf.detached,
        _ => true,
    }
}

fn this_typed_array(ctx: &mut Context, this: &Value) -> JsResult<(Gc<JsObject>, ElementType)> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a typed array");
    };
    match ElementType::from_class(o.borrow().class) {
        Some(ty) => Ok((o.clone(), ty)),
        None => ctx.throw_type("not a typed array"),
    }
}

/// Methods that validate a typed array must distinguish an empty view
/// from a detached or out-of-bounds view, even if both report length 0.
pub(super) fn checked_length(
    ctx: &mut Context,
    obj: &Gc<JsObject>,
    ty: ElementType,
    writing: bool,
) -> JsResult<usize> {
    let result = (|| {
        let b = obj.borrow();
        let ObjectData::View(view) = &b.data else {
            return None;
        };
        let bb = view.buffer.borrow();
        let ObjectData::Buffer(buf) = &bb.data else {
            return None;
        };
        let room = buf.bytes.len().checked_sub(view.byte_offset)?;
        if buf.detached || (writing && buf.immutable) || view.byte_length.is_some_and(|n| n > room)
        {
            return None;
        }
        Some(view.byte_length.unwrap_or(room) / ty.size())
    })();
    result.ok_or_else(|| ctx.type_error("invalid typed array view"))
}

fn ta_for_each(ctx: &mut Context, this: &Value, args: &[Value], _: i32) -> JsResult<Value> {
    let (obj, ty) = this_typed_array(ctx, this)?;
    let len = checked_length(ctx, &obj, ty, false)?;
    let callback = args.first().unwrap_or(&Value::Undefined);
    if !ctx.is_callable(callback) {
        return ctx.throw_type("the callback must be callable");
    }
    let bound = args.get(1).unwrap_or(&Value::Undefined);
    for i in 0..len {
        if i % 256 == 255 && !ctx.tick() {
            return Err(ctx.instruction_limit());
        }
        let v = ctx.typed_array_get(&obj, i).unwrap_or(Value::Undefined);
        ctx.call_array_callback(
            callback.clone(),
            bound.clone(),
            [v, Value::number(i as f64), this.clone()],
        )?;
    }
    Ok(Value::Undefined)
}

fn ta_length(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let (o, _) = this_typed_array(ctx, this)?;
    Ok(Value::number(ctx.typed_array_length(&o) as f64))
}

fn ta_byte_length(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let (o, ty) = this_typed_array(ctx, this)?;
    Ok(Value::number(
        (ctx.typed_array_length(&o) * ty.size()) as f64,
    ))
}

fn ta_byte_offset(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let (o, _) = this_typed_array(ctx, this)?;
    let n = match &o.borrow().data {
        ObjectData::View(v) => v.byte_offset,
        _ => 0,
    };
    Ok(Value::number(n as f64))
}

fn ta_buffer(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let (o, _) = this_typed_array(ctx, this)?;
    let b = match &o.borrow().data {
        ObjectData::View(v) => Some(v.buffer.clone()),
        _ => None,
    };
    Ok(match b {
        Some(b) => Value::Object(b),
        None => Value::Undefined,
    })
}

/// Bulk Float32 stores. No reentrant operations while either backing store
/// is borrowed. Exotic, sparse, shared and coercing inputs use normal Set.
fn copy_floats(ctx: &Context, target: &Gc<JsObject>, source: &Gc<JsObject>, offset: usize) -> bool {
    let room = ctx.typed_array_length(target);
    if offset > room {
        return false;
    }
    let t = target.borrow();
    let ObjectData::View(tv) = &t.data else {
        return false;
    };
    let start = tv.byte_offset + offset * 4;
    let src = source.borrow();
    if let Some(a) = src.array() {
        if !a.dense
            || a.length as usize != a.elements.len()
            || a.elements.len() > room - offset
            || (a.elements.len() != 4 && !a.elements.iter().all(Value::is_number))
        {
            return false;
        }
        let mut store = tv.buffer.borrow_mut();
        let ObjectData::Buffer(dst) = &mut store.data else {
            return false;
        };
        if dst.shared || dst.detached || dst.immutable {
            return false;
        }
        let Some(part) = dst.bytes.get_mut(start..start + 4 * a.elements.len()) else {
            return false;
        };
        // Check all four lanes of a vector before
        // committing so coercing input can fall back without partial writes.
        if let [x, y, z, w] = a.elements.as_slice() {
            let (Some(x), Some(y), Some(z), Some(w)) =
                (x.as_f64(), y.as_f64(), z.as_f64(), w.as_f64())
            else {
                return false;
            };
            for (bytes, n) in part.chunks_exact_mut(4).zip([x, y, z, w]) {
                bytes.copy_from_slice(&(n as f32).to_le_bytes());
            }
            return true;
        }
        for (v, b) in a.elements.iter().zip(part.chunks_exact_mut(4)) {
            b.copy_from_slice(&(v.as_f64().unwrap() as f32).to_le_bytes());
        }
        return true;
    }
    if ElementType::from_class(src.class) != Some(ElementType::Float32) {
        return false;
    }
    let ObjectData::View(sv) = &src.data else {
        return false;
    };
    let n = ctx.typed_array_length(source);
    if n > room - offset || n == 0 {
        return false;
    }
    let range = sv.byte_offset..sv.byte_offset + n * 4;
    let mut store = tv.buffer.borrow_mut();
    let ObjectData::Buffer(dst) = &mut store.data else {
        return false;
    };
    if dst.shared || dst.detached || dst.immutable {
        return false;
    }
    if Gc::ptr_eq(&sv.buffer, &tv.buffer) {
        dst.bytes.copy_within(range, start);
    } else {
        let other = sv.buffer.borrow();
        let ObjectData::Buffer(input) = &other.data else {
            return false;
        };
        if input.shared || input.detached {
            return false;
        }
        dst.bytes[start..start + n * 4].copy_from_slice(&input.bytes[range]);
    }
    true
}

pub(crate) fn ta_set(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (target, ty) = this_typed_array(ctx, this)?;
    if let ObjectData::View(view) = &target.borrow().data {
        if matches!(&view.buffer.borrow().data,ObjectData::Buffer(b) if b.immutable) {
            return ctx.throw_type("immutable typed array");
        }
    }
    let source = args.first().cloned().unwrap_or(Value::Undefined);
    let offset = match args.get(1) {
        Some(v) => ctx.to_index(v)?,
        None => 0,
    };
    let room = checked_length(ctx, &target, ty, true)?;
    if let (ElementType::Float32, Value::Object(o)) = (ty, &source) {
        if copy_floats(ctx, &target, o, offset) {
            return Ok(Value::Undefined);
        }
    }
    if let (Some(source_ty), Value::Object(o)) = (Context::typed_array_type(&source), &source) {
        let n = checked_length(ctx, o, source_ty, false)?;
        if offset > room || n > room - offset {
            return ctx.throw_range("the source is too large for the target");
        }
        if source_ty.is_bigint() != ty.is_bigint() {
            return ctx.throw_type("incompatible typed array content types");
        }
        // Snapshot only for aliased stores. Conversion of typed values never runs JS.
        let aliases = matches!((&target.borrow().data,&o.borrow().data),
            (ObjectData::View(a), ObjectData::View(b)) if Gc::ptr_eq(&a.buffer,&b.buffer));
        let items = aliases.then(|| {
            (0..n)
                .map(|i| ctx.typed_array_get(o, i).unwrap_or(Value::Undefined))
                .collect::<Vec<_>>()
        });
        for i in 0..n {
            if let Some(values) = &items {
                ctx.typed_array_set(&target, offset + i, &values[i])?;
            } else {
                let v = ctx.typed_array_get(o, i).unwrap_or(Value::Undefined);
                ctx.typed_array_set(&target, offset + i, &v)?;
            }
        }
    } else {
        // Get and convert each value immediately. Getters may observe prior
        // writes, resize the backing store or throw after partial progress.
        let obj = Value::Object(ctx.to_object(&source)?);
        let n = ctx.length_of(&obj)?;
        if offset > room || n > (room - offset) as u64 {
            return ctx.throw_range("the source is too large for the target");
        }
        for i in 0..n {
            if i % 256 == 255 && !ctx.tick() {
                return Err(ctx.instruction_limit());
            }
            let v = ctx.get_property(&obj, &super::function::index_key(i))?;
            ctx.typed_array_set(&target, offset + i as usize, &v)?;
        }
    }
    Ok(Value::Undefined)
}

pub(crate) fn ta_subarray(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let (o, ty) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o);
    let (buffer, base, tracking) = match &o.borrow().data {
        ObjectData::View(v) => (v.buffer.clone(), v.byte_offset, v.byte_length.is_none()),
        _ => return ctx.throw_type("not a typed array"),
    };
    let start = relative_index(ctx, args.first(), len)?;
    let end = match args.get(1) {
        Some(v) if !v.is_undefined() => relative_index(ctx, Some(v), len)?,
        _ => len,
    };
    let count = end.saturating_sub(start);

    // The arguments come from the slots as they were read, not from the buffer
    // as it stands now: coercing `end` may have detached or resized it, and the
    // species constructor still gets the original offset.
    let offset = Value::number((base + start * ty.size()) as f64);
    let mut ctor_args = vec![Value::Object(buffer), offset];
    // A length-tracking view stays length-tracking, so it gets no count.
    if !(tracking && args.get(1).map_or(true, |v| v.is_undefined())) {
        ctor_args.push(Value::number(count as f64));
    }
    let (_, out) = species_create(ctx, this, ty, &ctor_args)?;
    Ok(out)
}

fn ta_slice(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (o, ty) = this_typed_array(ctx, this)?;
    let len = checked_length(ctx, &o, ty, false)?;
    let start = relative_index(ctx, args.first(), len)?;
    let end = match args.get(1) {
        Some(v) if !v.is_undefined() => relative_index(ctx, Some(v), len)?,
        _ => len,
    };
    let count = end.saturating_sub(start);
    let (target, out) = species_create(ctx, this, ty, &[Value::number(count as f64)])?;
    // Start/end conversion and species construction can invalidate the
    // source. A zero-length copy performs no further source access.
    let count = if count == 0 {
        0
    } else {
        count.min(checked_length(ctx, &o, ty, false)?.saturating_sub(start))
    };
    // Copied one element at a time in increasing order, re-reading the source
    // each time: a species result that overlaps the source sees its own writes,
    // which is what the specification prescribes.
    for i in 0..count {
        if let Some(v) = ctx.typed_array_get(&o, start + i) {
            ctx.typed_array_set(&target, i, &v)?;
        }
    }
    Ok(out)
}

fn ta_fill(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (o, _) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o);
    let value = args.first().cloned().unwrap_or(Value::Undefined);
    let start = relative_index(ctx, args.get(1), len)?;
    let end = match args.get(2) {
        Some(v) if !v.is_undefined() => relative_index(ctx, Some(v), len)?,
        _ => len,
    };
    for i in start..end {
        ctx.typed_array_set(&o, i, &value)?;
    }
    Ok(this.clone())
}

fn ta_at(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (o, _) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o) as f64;
    let n = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    let i = if n < 0.0 { len + n } else { n };
    if i < 0.0 || i >= len {
        return Ok(Value::Undefined);
    }
    Ok(ctx
        .typed_array_get(&o, i as usize)
        .unwrap_or(Value::Undefined))
}

fn ta_join(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (o, _) = this_typed_array(ctx, this)?;
    let sep = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_js_string(v)?,
        _ => ctx.intern(","),
    };
    let len = ctx.typed_array_length(&o);
    let mut sb = crate::string::StringBuilder::new();
    for i in 0..len {
        if i > 0 {
            sb.push_js_string(&sep);
        }
        if let Some(v) = ctx.typed_array_get(&o, i) {
            let s = ctx.to_js_string(&v)?;
            sb.push_js_string(&s);
        }
    }
    Ok(Value::Str(sb.finish()))
}

fn ta_to_string(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    ta_join(ctx, this, &[], 0)
}

// ---------------------------------------------------------------------------
// DataView
// ---------------------------------------------------------------------------

fn install_data_view(ctx: &mut Context) {
    let base = ctx.intrinsics.object_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::DataView, base));

    ctx.define_accessor(&proto, "buffer", Some(dv_buffer), None);
    ctx.define_accessor(&proto, "byteLength", Some(dv_byte_length), None);
    ctx.define_accessor(&proto, "byteOffset", Some(dv_byte_offset), None);

    // Getters and setters, one pair per element type.
    for (i, ty) in DV_TYPES.iter().enumerate() {
        ctx.define_method(&proto, &format!("get{}", ty.1), dv_get, 1, i as i32);
        ctx.define_method(&proto, &format!("set{}", ty.1), dv_set, 2, i as i32);
    }
    super::set_to_string_tag(ctx, &proto, "DataView");

    ctx.intrinsics.data_view_prototype = Some(proto.clone());
    ctx.new_constructor("DataView", dv_constructor, 1, &proto, 0);
}

/// The element types `DataView` exposes, with the names its methods use.
pub(crate) static DV_TYPES: &[(ElementType, &str)] = &[
    (ElementType::Int8, "Int8"),
    (ElementType::Uint8, "Uint8"),
    (ElementType::Int16, "Int16"),
    (ElementType::Uint16, "Uint16"),
    (ElementType::Int32, "Int32"),
    (ElementType::Uint32, "Uint32"),
    (ElementType::Float16, "Float16"),
    (ElementType::Float32, "Float32"),
    (ElementType::Float64, "Float64"),
    (ElementType::BigInt64, "BigInt64"),
    (ElementType::BigUint64, "BigUint64"),
];

fn dv_constructor(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("DataView requires 'new'");
    }
    let Some(Value::Object(buffer)) = args.first().cloned() else {
        return ctx.throw_type("the first argument must be an ArrayBuffer");
    };
    if !matches!(&buffer.borrow().data, ObjectData::Buffer(_)) {
        return ctx.throw_type("the first argument must be an ArrayBuffer");
    }
    let offset = match args.get(1) {
        Some(v) => ctx.to_index(v)?,
        None => 0,
    };
    let buffer_len = match &buffer.borrow().data {
        ObjectData::Buffer(b) if !b.detached => b.bytes.len(),
        _ => return ctx.throw_type("the buffer is detached"),
    };
    if offset > buffer_len {
        return ctx.throw_range("the byte offset is out of range");
    }
    let byte_length = match args.get(2) {
        Some(v) if !v.is_undefined() => {
            let n = ctx.to_index(v)?;
            if n > buffer_len - offset {
                return ctx.throw_range("the length is out of range");
            }
            Some(n)
        }
        _ => {
            // A view onto a resizable buffer with no explicit length tracks it.
            let resizable = matches!(
                &buffer.borrow().data,
                ObjectData::Buffer(b) if b.max_byte_length.is_some()
            );
            if resizable {
                None
            } else {
                Some(buffer_len - offset)
            }
        }
    };
    let proto = ctx.prototype_from_new_target(ctx.intrinsics.data_view_prototype.clone())?;
    // Converting the length and reading the prototype can both run user code.
    match &buffer.borrow().data {
        ObjectData::Buffer(b) if !b.detached => {
            if offset > b.bytes.len() || byte_length.unwrap_or(0) > b.bytes.len() - offset {
                return ctx.throw_range("the view is out of range");
            }
        }
        _ => return ctx.throw_type("the buffer is detached"),
    }
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::DataView,
        proto,
        ObjectData::View(ViewData {
            buffer,
            byte_offset: offset,
            byte_length,
        }),
    ));
    Ok(Value::Object(obj))
}

fn this_data_view(ctx: &mut Context, this: &Value) -> JsResult<Gc<JsObject>> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a DataView");
    };
    if o.borrow().class != ClassId::DataView {
        return ctx.throw_type("not a DataView");
    }
    Ok(o.clone())
}

fn dv_buffer(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let o = this_data_view(ctx, this)?;
    let b = match &o.borrow().data {
        ObjectData::View(v) => Some(v.buffer.clone()),
        _ => None,
    };
    Ok(b.map(Value::Object).unwrap_or(Value::Undefined))
}

fn dv_byte_length(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let o = this_data_view(ctx, this)?;
    let n = checked_length(ctx, &o, ElementType::Uint8, false)?;
    Ok(Value::number(n as f64))
}

fn dv_byte_offset(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let o = this_data_view(ctx, this)?;
    checked_length(ctx, &o, ElementType::Uint8, false)?;
    let n = match &o.borrow().data {
        ObjectData::View(v) => v.byte_offset,
        _ => 0,
    };
    Ok(Value::number(n as f64))
}

pub(crate) fn dv_get(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let (ty, _) = DV_TYPES[magic as usize];
    let o = this_data_view(ctx, this)?;
    let index = ctx.to_index(args.first().unwrap_or(&Value::Undefined))?;
    // A single-byte type has no byte order, so the flag is ignored for it.
    let little = args.get(1).map(|v| v.to_boolean()).unwrap_or(false);

    let len = checked_length(ctx, &o, ElementType::Uint8, false)?;
    let (buffer, base) = match &o.borrow().data {
        ObjectData::View(v) => (v.buffer.clone(), v.byte_offset),
        _ => return ctx.throw_type("not a DataView"),
    };
    if index + ty.size() > len {
        return ctx.throw_range("the offset is out of range");
    }
    let bb = buffer.borrow();
    let ObjectData::Buffer(buf) = &bb.data else {
        return ctx.throw_type("the buffer is detached");
    };
    if buf.detached {
        return ctx.throw_type("the buffer is detached");
    }
    Ok(read_element(&buf.bytes, base + index, ty, little).unwrap_or(Value::Undefined))
}

pub(crate) fn dv_set(
    ctx: &mut Context,
    this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let (ty, _) = DV_TYPES[magic as usize];
    let o = this_data_view(ctx, this)?;
    // Immutable views reject writes before either argument can run script.
    if let ObjectData::View(view) = &o.borrow().data {
        if matches!(&view.buffer.borrow().data, ObjectData::Buffer(buf) if buf.immutable) {
            return ctx.throw_type("immutable DataView");
        }
    }
    let index = ctx.to_index(args.first().unwrap_or(&Value::Undefined))?;
    let value = args.get(1).cloned().unwrap_or(Value::Undefined);
    let little = args.get(2).map(|v| v.to_boolean()).unwrap_or(false);

    let raw = if ty.is_bigint() {
        let b = ctx.to_bigint(&value)?;
        let truncated = b.as_uint_n(64);
        RawElement::Big(truncated.to_i64().map(|v| v as u64).unwrap_or_else(|| {
            u64::from_str_radix(&truncated.to_string_radix(16), 16).unwrap_or(0)
        }))
    } else {
        RawElement::Number(ctx.to_number(&value)?)
    };

    let len = checked_length(ctx, &o, ElementType::Uint8, true)?;
    let (buffer, base) = match &o.borrow().data {
        ObjectData::View(v) => (v.buffer.clone(), v.byte_offset),
        _ => return ctx.throw_type("not a DataView"),
    };
    if index + ty.size() > len {
        return ctx.throw_range("the offset is out of range");
    }
    let mut bb = buffer.borrow_mut();
    if let ObjectData::Buffer(buf) = &mut bb.data {
        if buf.detached {
            return ctx.throw_type("the buffer is detached");
        }
        write_element(&mut buf.bytes, base + index, ty, little, raw);
    }
    Ok(Value::Undefined)
}

/// Keeps the shared pointer type named above referenced.
const _: Option<Ptr<()>> = None;

// ---------------------------------------------------------------------------
// The abstract constructor and its statics
// ---------------------------------------------------------------------------

fn ta_abstract(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    ctx.throw_type("%TypedArray% is abstract and cannot be called")
}

/// `%TypedArray%.from(source, mapfn, thisArg)`.
fn ta_from(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if !ctx.is_constructor(this) {
        return ctx.throw_type("'this' is not a constructor");
    }
    let source = args.first().cloned().unwrap_or(Value::Undefined);
    let mapfn = args.get(1).cloned().unwrap_or(Value::Undefined);
    if !mapfn.is_undefined() && !ctx.is_callable(&mapfn) {
        return ctx.throw_type("the map function must be callable");
    }
    let this_arg = args.get(2).cloned().unwrap_or(Value::Undefined);

    // An iterable is drained first; anything else is read as an array-like.
    let sym = ctx.well_known.get(WellKnownSymbol::Iterator).clone();
    let method = ctx.get_property(&source, &PropKey::Sym(sym))?;
    let mut items = if ctx.is_callable(&method) {
        ctx.iterate_to_vec(&source)?
    } else {
        ctx.array_like_to_vec(&source)?
    };
    if !mapfn.is_undefined() {
        for (i, v) in items.iter_mut().enumerate() {
            *v = ctx.call(
                mapfn.clone(),
                this_arg.clone(),
                &[v.clone(), Value::number(i as f64)],
            )?;
        }
    }
    let len = items.len();
    let out = ctx.construct(this.clone(), &[Value::number(len as f64)])?;
    let (target, _) = this_typed_array(ctx, &out)?;
    for (i, v) in items.iter().enumerate() {
        ctx.typed_array_set(&target, i, v)?;
    }
    Ok(out)
}

/// `%TypedArray%.of(...items)`.
fn ta_of(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if !ctx.is_constructor(this) {
        return ctx.throw_type("'this' is not a constructor");
    }
    let out = ctx.construct(this.clone(), &[Value::number(args.len() as f64)])?;
    let (target, _) = this_typed_array(ctx, &out)?;
    for (i, v) in args.iter().enumerate() {
        ctx.typed_array_set(&target, i, v)?;
    }
    Ok(out)
}

/// `TypedArraySpeciesCreate`: build the array a derived operation returns.
fn species_create(
    ctx: &mut Context,
    exemplar: &Value,
    ty: ElementType,
    args: &[Value],
) -> JsResult<(Gc<JsObject>, Value)> {
    let index = ElementType::all()
        .iter()
        .position(|t| *t == ty)
        .expect("a known element type");
    let default = ctx
        .intrinsics
        .typed_array_constructors
        .get(index)
        .cloned()
        .map(Value::Object)
        .unwrap_or(Value::Undefined);
    let ctor = super::species_constructor(ctx, exemplar, default)?;
    let out = ctx.construct(ctor, args)?;
    let (obj, out_ty) = this_typed_array(ctx, &out)?;
    // A single-length request must be honoured; a shorter result would let the
    // copy below run off the end.
    if let [n] = args {
        let n = n.as_f64().unwrap_or(0.0) as usize;
        if args.len() == 1
            && !matches!(args[0], Value::Object(_))
            && ctx.typed_array_length(&obj) < n
        {
            return ctx.throw_type("the species constructor returned too short an array");
        }
    }
    if out_ty.is_bigint() != ty.is_bigint() {
        return ctx.throw_type("incompatible typed array species");
    }
    checked_length(ctx, &obj, out_ty, args.len() == 1)?;
    Ok((obj, out))
}

// ---------------------------------------------------------------------------
// The copying methods
// ---------------------------------------------------------------------------

/// `%TypedArray%.prototype.copyWithin`.
fn ta_copy_within(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (o, _) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o);
    let target = relative_index(ctx, args.first(), len)?;
    let start = relative_index(ctx, args.get(1), len)?;
    let end = match args.get(2) {
        Some(v) if !v.is_undefined() => relative_index(ctx, Some(v), len)?,
        _ => len,
    };
    // The buffer may have shrunk while the arguments were coerced.
    let len = ctx.typed_array_length(&o).min(len);
    let count = end.saturating_sub(start).min(len.saturating_sub(target));
    if count == 0 {
        return Ok(this.clone());
    }
    // Read everything first, so an overlapping move is not corrupted by its own
    // writes.
    let slice: Vec<Value> = (0..count)
        .filter_map(|i| ctx.typed_array_get(&o, start + i))
        .collect();
    for (i, v) in slice.iter().enumerate() {
        ctx.typed_array_set(&o, target + i, v)?;
    }
    Ok(this.clone())
}

/// `%TypedArray%.prototype.with(index, value)`.
fn ta_with(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let (o, ty) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o);
    let n = ctx.to_integer_or_infinity(args.first().unwrap_or(&Value::Undefined))?;
    let actual = if n < 0.0 { len as f64 + n } else { n };
    let raw = args.get(1).cloned().unwrap_or(Value::Undefined);
    // The value is coerced before the index is checked, and the coercion may
    // resize the buffer, so the length is read again afterwards.
    let value = if ty.is_bigint() {
        Value::BigInt(ctx.to_bigint(&raw)?)
    } else {
        Value::number(ctx.to_number(&raw)?)
    };
    // The coercion may have detached or resized the buffer, which the index
    // check has to see: a detached buffer is a TypeError, an index that no
    // longer exists a RangeError.
    if is_detached(&o) {
        return ctx.throw_type("the buffer is detached");
    }
    let now = ctx.typed_array_length(&o);
    if actual < 0.0 || actual >= len as f64 || actual >= now as f64 {
        return ctx.throw_range("the index is out of range");
    }
    let actual = actual as usize;

    let Some(buffer) = ctx.try_new_array_buffer(len * ty.size(), false) else {
        return ctx.throw_internal("out of memory");
    };
    let out = ctx.new_typed_array(ty, buffer, 0, Some(len * ty.size()));
    for i in 0..len {
        let v = if i == actual {
            value.clone()
        } else {
            // An element that vanished when the buffer shrank reads as zero,
            // which is what an out-of-range read gives.
            ctx.typed_array_get(&o, i).unwrap_or(Value::Int(0))
        };
        ctx.typed_array_set(&out, i, &v)?;
    }
    Ok(Value::Object(out))
}

/// `%TypedArray%.prototype.toReversed`.
fn ta_to_reversed(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let (o, ty) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o);
    let Some(buffer) = ctx.try_new_array_buffer(len * ty.size(), false) else {
        return ctx.throw_internal("out of memory");
    };
    let out = ctx.new_typed_array(ty, buffer, 0, Some(len * ty.size()));
    for i in 0..len {
        let v = ctx
            .typed_array_get(&o, len - 1 - i)
            .unwrap_or(Value::Int(0));
        ctx.typed_array_set(&out, i, &v)?;
    }
    Ok(Value::Object(out))
}

const MAP: i32 = 0;
const FILTER: i32 = 1;
const FORWARD: i32 = 0;
const BACKWARD: i32 = 1;
const INCLUDES: i32 = 2;

/// `indexOf`, `lastIndexOf` and `includes`, which share a scan.
///
/// The length is read before the `fromIndex` argument is coerced, but the scan
/// itself is bounded by the length as it stands afterwards: coercion can resize
/// the buffer underneath.
fn ta_index_of(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let (o, _) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o);
    let target = args.first().cloned().unwrap_or(Value::Undefined);
    let miss = if magic == INCLUDES {
        Value::Bool(false)
    } else {
        Value::Int(-1)
    };
    if len == 0 {
        return Ok(miss);
    }

    let raw = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_integer_or_infinity(v)?,
        _ if magic == BACKWARD => (len - 1) as f64,
        _ => 0.0,
    };
    // The buffer may have shrunk while the index was coerced.
    let now = ctx.typed_array_length(&o).min(len);
    if now == 0 {
        return Ok(miss);
    }

    // A run of indices rather than a list of them: building the list is a
    // whole array's worth of allocation to say which way to count.
    let positions = if magic == BACKWARD {
        let from = if raw < 0.0 { len as f64 + raw } else { raw };
        if from < 0.0 {
            return Ok(miss);
        }
        let start = (from as usize).min(now - 1);
        crate::builtins::array::Sweep::new(0..start + 1, false)
    } else {
        let from = if raw < 0.0 {
            (len as f64 + raw).max(0.0)
        } else {
            raw
        };
        if from >= now as f64 {
            return Ok(miss);
        }
        crate::builtins::array::Sweep::new(from as usize..now, true)
    };

    for i in positions {
        let Some(v) = ctx.typed_array_get(&o, i) else {
            continue;
        };
        let hit = if magic == INCLUDES {
            Value::same_value_zero(&v, &target)
        } else {
            Value::strict_equals(&v, &target)
        };
        if hit {
            return Ok(if magic == INCLUDES {
                Value::Bool(true)
            } else {
                Value::Int(i as i32)
            });
        }
    }
    Ok(miss)
}

/// `%TypedArray%.prototype.sort`, which sorts in place and never reads or
/// writes `length`.
/// The most elements a sort will copy, which bounds its scratch space at a
/// gigabyte. Well past any array a comparator could finish sorting: at this
/// size the comparison count alone is in the billions.
const MAX_SORT_ELEMENTS: usize = 1 << 26;

fn ta_sort(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let compare = args.first().cloned().unwrap_or(Value::Undefined);
    if !compare.is_undefined() && !ctx.is_callable(&compare) {
        return ctx.throw_type("the comparator must be callable");
    }
    let (o, _) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o);
    // Sorting copies the elements out at a word each, so a length that is
    // reasonable as bytes need not be as values: a gigabyte of `Uint8` would
    // be sixteen gigabytes of scratch. The ceiling is checked before anything
    // is reserved, so an impossible sort is a `RangeError` rather than an
    // allocation the machine cannot honour -- which is also what upstream's
    // memory limit produces.
    if len > MAX_SORT_ELEMENTS {
        return ctx.throw_internal("out of memory");
    }
    let mut items: Vec<Value> = Vec::with_capacity(len);
    for i in 0..len {
        items.push(ctx.typed_array_get(&o, i).unwrap_or(Value::Int(0)));
    }

    if compare.is_undefined() {
        // The default order is numeric, with `NaN` last and `-0` before `+0`.
        items.sort_by(default_order);
    } else {
        // A comparator may resize the buffer, so the sort works on the copy and
        // only writes back what still fits.
        let mut err = None;
        merge_sort(ctx, &mut items, &compare, &mut err);
        if let Some(e) = err {
            return Err(e);
        }
    }

    let now = ctx.typed_array_length(&o);
    for (i, v) in items.iter().enumerate().take(now) {
        ctx.typed_array_set(&o, i, v)?;
    }
    Ok(this.clone())
}

/// The order `sort` uses with no comparator.
fn default_order(a: &Value, b: &Value) -> core::cmp::Ordering {
    use core::cmp::Ordering;
    if let (Value::BigInt(x), Value::BigInt(y)) = (a, b) {
        return crate::num::bigint::BigInt::compare(x, y);
    }
    let (x, y) = (
        a.as_f64().unwrap_or(f64::NAN),
        b.as_f64().unwrap_or(f64::NAN),
    );
    match (x.is_nan(), y.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => match x.partial_cmp(&y) {
            Some(Ordering::Equal) => {
                // `-0` sorts before `+0`.
                let (sx, sy) = (x.is_sign_negative(), y.is_sign_negative());
                sy.cmp(&sx)
            }
            Some(o) => o,
            None => Ordering::Equal,
        },
    }
}

/// A stable merge sort driven by a user comparator, which may throw.
fn merge_sort(ctx: &mut Context, items: &mut Vec<Value>, cmp: &Value, err: &mut Option<Value>) {
    let n = items.len();
    if n < 2 {
        return;
    }
    let mut right = items.split_off(n / 2);
    merge_sort(ctx, items, cmp, err);
    merge_sort(ctx, &mut right, cmp, err);
    let left = core::mem::take(items);
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        let take_left = if err.is_some() {
            true
        } else {
            match ctx.call(
                cmp.clone(),
                Value::Undefined,
                &[left[i].clone(), right[j].clone()],
            ) {
                Ok(v) => match ctx.to_number(&v) {
                    Ok(d) => d <= 0.0 || d.is_nan(),
                    Err(e) => {
                        *err = Some(e);
                        true
                    }
                },
                Err(e) => {
                    *err = Some(e);
                    true
                }
            }
        };
        if take_left {
            items.push(left[i].clone());
            i += 1;
        } else {
            items.push(right[j].clone());
            j += 1;
        }
    }
    items.extend_from_slice(&left[i..]);
    items.extend_from_slice(&right[j..]);
}

/// `%TypedArray%.prototype.reverse`, in place.
fn ta_reverse(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let (o, _) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o);
    for i in 0..len / 2 {
        let a = ctx.typed_array_get(&o, i).unwrap_or(Value::Int(0));
        let b = ctx
            .typed_array_get(&o, len - 1 - i)
            .unwrap_or(Value::Int(0));
        ctx.typed_array_set(&o, i, &b)?;
        ctx.typed_array_set(&o, len - 1 - i, &a)?;
    }
    Ok(this.clone())
}

/// `%TypedArray%.prototype.map` and `filter`, which build a typed array rather
/// than the plain one `Array.prototype` would give.
fn ta_map(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let (o, ty) = this_typed_array(ctx, this)?;
    let f = args.first().cloned().unwrap_or(Value::Undefined);
    if !ctx.is_callable(&f) {
        return ctx.throw_type("the callback must be callable");
    }
    let this_arg = args.get(1).cloned().unwrap_or(Value::Undefined);
    let len = checked_length(ctx, &o, ty, false)?;

    if magic == MAP {
        let (target, out) = species_create(ctx, this, ty, &[Value::number(len as f64)])?;
        for i in 0..len {
            let v = ctx.typed_array_get(&o, i).unwrap_or(Value::Undefined);
            let mapped = ctx.call(
                f.clone(),
                this_arg.clone(),
                &[v, Value::number(i as f64), this.clone()],
            )?;
            ctx.typed_array_set(&target, i, &mapped)?;
        }
        return Ok(out);
    }

    let mut kept = Vec::new();
    for i in 0..len {
        let v = ctx.typed_array_get(&o, i).unwrap_or(Value::Undefined);
        let keep = ctx.call(
            f.clone(),
            this_arg.clone(),
            &[v.clone(), Value::number(i as f64), this.clone()],
        )?;
        if keep.to_boolean() {
            kept.push(v);
        }
    }
    let (target, out) = species_create(ctx, this, ty, &[Value::number(kept.len() as f64)])?;
    for (i, v) in kept.iter().enumerate() {
        ctx.typed_array_set(&target, i, v)?;
    }
    Ok(out)
}

/// `%TypedArray%.prototype.toSorted`.
fn ta_to_sorted(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let compare = args.first().cloned().unwrap_or(Value::Undefined);
    if !compare.is_undefined() && !ctx.is_callable(&compare) {
        return ctx.throw_type("the comparator must be callable");
    }
    let copy = ta_to_reversed(ctx, this, &[], 0)?;
    // Reversing and reversing back is cheaper than a second copy path, and the
    // sort below overwrites everything anyway.
    let (out, _) = this_typed_array(ctx, &copy)?;
    let (o, _) = this_typed_array(ctx, this)?;
    let len = ctx.typed_array_length(&o);
    for i in 0..len {
        let v = ctx.typed_array_get(&o, i).unwrap_or(Value::Int(0));
        ctx.typed_array_set(&out, i, &v)?;
    }
    ta_sort(ctx, &copy, &[compare], 0)?;
    Ok(copy)
}
