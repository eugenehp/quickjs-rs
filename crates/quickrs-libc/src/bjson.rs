//! `qjs:bjson`: serialising a value to bytes and back.
//!
//! The byte format is this port's own -- upstream's is tied to its packed
//! bytecode, which this engine does not have -- but the surface and the
//! semantics match: shared references and cycles under the reference flag,
//! typed arrays that keep sharing one buffer, and compiled functions that only
//! cross the boundary when the bytecode flag is set.

use quickrs_core::context::Context;
use quickrs_core::gc::Gc;
use quickrs_core::object::{ClassId, JsObject, ObjectData, PropFlags};
use quickrs_core::value::{JsResult, PropKey, Value};

/// Written and required by the reader, so a buffer from another version is
/// rejected rather than misread.
const MAGIC: [u8; 4] = *b"BJS1";

const WRITE_OBJ_BYTECODE: i32 = 1;
const WRITE_OBJ_REFERENCE: i32 = 8;
const READ_OBJ_BYTECODE: i32 = 1;
const READ_OBJ_REFERENCE: i32 = 8;

// The tag that opens each encoded value.
const T_UNDEFINED: u8 = 0;
const T_NULL: u8 = 1;
const T_FALSE: u8 = 2;
const T_TRUE: u8 = 3;
const T_INT: u8 = 4;
const T_FLOAT: u8 = 5;
const T_STRING: u8 = 6;
const T_BIGINT: u8 = 7;
const T_ARRAY: u8 = 8;
const T_OBJECT: u8 = 9;
const T_DATE: u8 = 10;
const T_MAP: u8 = 11;
const T_SET: u8 = 12;
const T_REGEXP: u8 = 13;
const T_BUFFER: u8 = 14;
const T_TYPED_ARRAY: u8 = 15;
const T_REFERENCE: u8 = 16;
const T_SYMBOL_UNIQUE: u8 = 17;
const T_SYMBOL_REGISTERED: u8 = 18;
const T_SYMBOL_WELL_KNOWN: u8 = 19;
const T_WRAPPER: u8 = 20;
const T_BYTECODE: u8 = 21;
const T_DATA_VIEW: u8 = 22;
/// A `SharedArrayBuffer` passed by reference rather than by copy, which only
/// the structured clone a worker message uses can do.
const T_SHARED_BUFFER: u8 = 23;

pub fn build(ctx: &mut Context) -> Gc<JsObject> {
    let m = ctx.new_object();
    ctx.define_method(&m, "read", read, 4, 0);
    ctx.define_method(&m, "write", write, 2, 0);
    for (name, v) in [
        ("WRITE_OBJ_BYTECODE", WRITE_OBJ_BYTECODE),
        ("WRITE_OBJ_REFERENCE", WRITE_OBJ_REFERENCE),
        ("READ_OBJ_BYTECODE", READ_OBJ_BYTECODE),
        ("READ_OBJ_REFERENCE", READ_OBJ_REFERENCE),
    ] {
        ctx.define_value(&m, name, Value::Int(v), PropFlags::NONE);
    }
    m
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

struct Writer {
    out: Vec<u8>,
    /// Objects already written, so a second sighting becomes a back reference.
    seen: Vec<(Gc<JsObject>, u32)>,
    references: bool,
    bytecode: bool,
    /// Shared regions carried alongside the bytes. `None` when the result has
    /// to stand on its own -- a file, say -- in which case a shared buffer is
    /// copied like any other.
    regions: Option<Vec<quickrs_core::buffer::SharedRef>>,
}

impl Writer {
    fn u8(&mut self, v: u8) {
        self.out.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn f64(&mut self, v: f64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.out.extend_from_slice(b);
    }

    fn text(&mut self, s: &str) {
        let b = s.as_bytes().to_vec();
        self.bytes(&b);
    }
}

fn write(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let value = args.first().cloned().unwrap_or(Value::Undefined);
    let flags = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_int32(v)?,
        _ => 0,
    };
    let mut w = Writer {
        out: Vec::new(),
        seen: Vec::new(),
        references: flags & WRITE_OBJ_REFERENCE != 0,
        bytecode: flags & WRITE_OBJ_BYTECODE != 0,
        regions: None,
    };
    write_value(ctx, &mut w, &value)?;
    // The header is the magic and a checksum over the body, so a buffer that
    // was tampered with is rejected rather than misread.
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&checksum(&w.out).to_le_bytes());
    out.extend_from_slice(&w.out);
    let buffer = ctx.new_array_buffer(out.len(), false);
    if let ObjectData::Buffer(b) = &mut buffer.borrow_mut().data {
        b.bytes.copy_from_slice(&out);
    }
    Ok(Value::Object(buffer))
}

/// Serialise a value for another agent, keeping shared memory shared.
///
/// This is the structured clone a `postMessage` performs: the value is copied,
/// except for a `SharedArrayBuffer`, whose region travels by handle so both
/// agents see one another's writes.
pub fn clone_for_transfer(
    ctx: &mut Context,
    value: &Value,
) -> JsResult<(Vec<u8>, Vec<quickrs_core::buffer::SharedRef>)> {
    let mut w = Writer {
        out: Vec::new(),
        seen: Vec::new(),
        references: true,
        bytecode: false,
        regions: Some(Vec::new()),
    };
    write_value(ctx, &mut w, value)?;
    let regions = w.regions.take().unwrap_or_default();
    Ok((w.out, regions))
}

/// Rebuild a value [`clone_for_transfer`] produced.
pub fn restore_transferred(
    ctx: &mut Context,
    bytes: &[u8],
    regions: &[quickrs_core::buffer::SharedRef],
) -> JsResult<Value> {
    let mut r = Reader {
        bytes,
        pos: 0,
        made: Vec::new(),
        references: true,
        bytecode: false,
        regions,
    };
    match read_value(ctx, &mut r) {
        Ok(v) => Ok(v),
        Err(message) => Err(ctx.syntax_error(&message)),
    }
}

/// FNV-1a, which changes for any single-byte edit.
fn checksum(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for b in bytes {
        h ^= *b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

fn write_value(ctx: &mut Context, w: &mut Writer, v: &Value) -> JsResult<()> {
    match v {
        Value::Undefined | Value::Uninitialized => w.u8(T_UNDEFINED),
        Value::Null => w.u8(T_NULL),
        Value::Bool(false) => w.u8(T_FALSE),
        Value::Bool(true) => w.u8(T_TRUE),
        Value::Int(i) => {
            w.u8(T_INT);
            w.u32(*i as u32);
        }
        Value::Float(f) => {
            w.u8(T_FLOAT);
            w.f64(*f);
        }
        Value::Str(s) => {
            w.u8(T_STRING);
            let text = s.to_string_lossy();
            w.text(&text);
        }
        Value::BigInt(b) => {
            w.u8(T_BIGINT);
            let text = b.to_string_radix(16);
            w.text(&text);
        }
        Value::Sym(s) => write_symbol(ctx, w, s)?,
        Value::Object(o) => write_object(ctx, w, o)?,
    }
    Ok(())
}

fn write_symbol(
    ctx: &mut Context,
    w: &mut Writer,
    s: &quickrs_core::symbol::Symbol,
) -> JsResult<()> {
    let description = s
        .description
        .as_ref()
        .map(|d| d.to_string_lossy())
        .unwrap_or_default();
    // A well-known or registered symbol is named, so reading it back finds the
    // very same symbol; a unique one can only be recreated.
    if let Some(name) = ctx.well_known_name(s) {
        w.u8(T_SYMBOL_WELL_KNOWN);
        w.text(name);
        return Ok(());
    }
    if ctx.is_registered_symbol(s) {
        w.u8(T_SYMBOL_REGISTERED);
        w.text(&description);
        return Ok(());
    }
    w.u8(T_SYMBOL_UNIQUE);
    w.u8(u8::from(s.description.is_some()));
    w.text(&description);
    Ok(())
}

fn write_object(ctx: &mut Context, w: &mut Writer, o: &Gc<JsObject>) -> JsResult<()> {
    if let Some((_, index)) = w.seen.iter().find(|(seen, _)| Gc::ptr_eq(seen, o)) {
        // Only with the reference flag is a repeat allowed to be shared; a
        // cycle would otherwise recurse for ever.
        let index = *index;
        if w.references {
            w.u8(T_REFERENCE);
            w.u32(index);
            return Ok(());
        }
        return ctx.throw_type("a circular reference needs WRITE_OBJ_REFERENCE");
    }
    let index = w.seen.len() as u32;
    w.seen.push((o.clone(), index));

    let class = o.borrow().class;
    match class {
        ClassId::Array => {
            w.u8(T_ARRAY);
            let len = ctx.length_of(&Value::Object(o.clone()))?;
            w.u32(len as u32);
            for i in 0..len {
                let item =
                    ctx.get_property(&Value::Object(o.clone()), &PropKey::Index(i as u32))?;
                write_value(ctx, w, &item)?;
            }
        }
        ClassId::Date => {
            w.u8(T_DATE);
            let t = match &o.borrow().data {
                ObjectData::Date(t) => *t,
                _ => f64::NAN,
            };
            w.f64(t);
        }
        ClassId::Number
        | ClassId::String
        | ClassId::Boolean
        | ClassId::Symbol
        | ClassId::BigInt => {
            w.u8(T_WRAPPER);
            w.u8(class as u8);
            let inner = match &o.borrow().data {
                ObjectData::Primitive(v) => v.clone(),
                _ => Value::Undefined,
            };
            write_value(ctx, w, &inner)?;
        }
        ClassId::Map | ClassId::Set => {
            w.u8(if class == ClassId::Map { T_MAP } else { T_SET });
            let entries: Vec<(Value, Value)> = match &o.borrow().data {
                ObjectData::Map(m) => m.entries.iter().flatten().cloned().collect(),
                _ => Vec::new(),
            };
            w.u32(entries.len() as u32);
            for (k, v) in entries {
                write_value(ctx, w, &k)?;
                if class == ClassId::Map {
                    write_value(ctx, w, &v)?;
                }
            }
        }
        ClassId::RegExp => {
            w.u8(T_REGEXP);
            let (source, flags) = match &o.borrow().data {
                ObjectData::RegExp(r) => (r.source.to_string_lossy(), r.flags.to_string_lossy()),
                _ => (String::new(), String::new()),
            };
            w.text(&source);
            w.text(&flags);
        }
        ClassId::ArrayBuffer | ClassId::SharedArrayBuffer => {
            // A shared buffer handed to another agent keeps its memory: the
            // bytes stay where they are and only the handle travels.
            if w.regions.is_some() {
                let region = match &o.borrow().data {
                    ObjectData::Buffer(b) => b.bytes.region(),
                    _ => None,
                };
                if let Some(region) = region {
                    let list = w.regions.as_mut().expect("checked above");
                    let index = list.len() as u32;
                    list.push(region);
                    w.u8(T_SHARED_BUFFER);
                    w.u32(index);
                    return Ok(());
                }
            }
            w.u8(T_BUFFER);
            let (bytes, max, shared) = match &o.borrow().data {
                ObjectData::Buffer(b) => (b.bytes.to_vec(), b.max_byte_length, b.shared),
                _ => (Vec::new(), None, false),
            };
            w.u8(u8::from(shared));
            w.u32(max.unwrap_or(bytes.len()) as u32);
            w.u8(u8::from(max.is_some()));
            w.bytes(&bytes);
        }
        ClassId::DataView => {
            w.u8(T_DATA_VIEW);
            write_view(ctx, w, o, 0)?;
        }
        _ if class.is_typed_array() => {
            w.u8(T_TYPED_ARRAY);
            let index = quickrs_core::builtins::typedarray::ElementType::all()
                .iter()
                .position(|t| t.class() == class)
                .unwrap_or(0) as u8;
            write_view(ctx, w, o, index)?;
        }
        _ => {
            // A compiled function only travels with the bytecode flag, and
            // then as the source it was compiled from.
            if let Some(source) = bytecode_source(ctx, o) {
                if !w.bytecode {
                    return ctx.throw_type("a function needs WRITE_OBJ_BYTECODE");
                }
                w.u8(T_BYTECODE);
                w.text(&source);
                return Ok(());
            }
            w.u8(T_OBJECT);
            let keys = ctx.own_property_keys(o)?;
            let mut named: Vec<(PropKey, Value)> = Vec::new();
            for k in keys {
                let enumerable = ctx
                    .get_own_property(o, &k)?
                    .is_some_and(|p| p.flags.enumerable());
                if !enumerable {
                    continue;
                }
                let v = ctx.get_property(&Value::Object(o.clone()), &k)?;
                named.push((k, v));
            }
            w.u32(named.len() as u32);
            for (k, v) in named {
                match k {
                    PropKey::Sym(s) => {
                        w.u8(1);
                        write_symbol(ctx, w, &s)?;
                    }
                    other => {
                        w.u8(0);
                        let text = ctx.key_text(&other);
                        w.text(&text);
                    }
                }
                write_value(ctx, w, &v)?;
            }
        }
    }
    Ok(())
}

/// Write a view's buffer, offset and length. The buffer goes through the same
/// reference table, so two views over one buffer stay sharing it.
fn write_view(ctx: &mut Context, w: &mut Writer, o: &Gc<JsObject>, element: u8) -> JsResult<()> {
    w.u8(element);
    let (buffer, offset, length) = match &o.borrow().data {
        ObjectData::View(v) => (v.buffer.clone(), v.byte_offset, v.byte_length),
        _ => return ctx.throw_type("not a view"),
    };
    w.u32(offset as u32);
    w.u8(u8::from(length.is_some()));
    w.u32(length.unwrap_or(0) as u32);
    write_object(ctx, w, &buffer)
}

/// The source a compiled-function object carries, if it is one.
pub fn bytecode_source_of(ctx: &mut Context, v: &Value) -> Option<String> {
    match v {
        Value::Object(o) => bytecode_source(ctx, o),
        _ => None,
    }
}

fn bytecode_source(ctx: &mut Context, o: &Gc<JsObject>) -> Option<String> {
    let key = PropKey::from_string(&ctx.intern("__bytecode_source"));
    let p = o.borrow().get_own(&key)?;
    match p.as_data() {
        Some(Value::Str(s)) => Some(s.to_string_lossy()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    made: Vec<Value>,
    references: bool,
    bytecode: bool,
    /// Shared regions the sender passed alongside the bytes, indexed by the
    /// order they were written in.
    regions: &'a [quickrs_core::buffer::SharedRef],
}

impl Reader<'_> {
    fn u8(&mut self) -> Result<u8, String> {
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| "truncated input".to_string())?;
        self.pos += 1;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let end = self.pos + 4;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated input".to_string())?;
        self.pos = end;
        Ok(u32::from_le_bytes(slice.try_into().expect("four bytes")))
    }

    fn f64(&mut self) -> Result<f64, String> {
        let end = self.pos + 8;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated input".to_string())?;
        self.pos = end;
        Ok(f64::from_le_bytes(slice.try_into().expect("eight bytes")))
    }

    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let len = self.u32()? as usize;
        let end = self.pos + len;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| "truncated input".to_string())?;
        self.pos = end;
        Ok(slice.to_vec())
    }

    fn text(&mut self) -> Result<String, String> {
        let b = self.bytes()?;
        String::from_utf8(b).map_err(|_| "invalid text".to_string())
    }
}

fn read(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let buffer = args.first().cloned().unwrap_or(Value::Undefined);
    let pos = ctx.to_index(args.get(1).unwrap_or(&Value::Int(0)))?;
    let len = ctx.to_index(args.get(2).unwrap_or(&Value::Int(0)))?;
    let flags = match args.get(3) {
        Some(v) if !v.is_undefined() => ctx.to_int32(v)?,
        _ => 0,
    };
    let Value::Object(o) = &buffer else {
        return ctx.throw_type("bjson.read expects an ArrayBuffer");
    };
    let all = match &o.borrow().data {
        ObjectData::Buffer(b) => b.bytes.clone(),
        _ => return ctx.throw_type("bjson.read expects an ArrayBuffer"),
    };
    if pos + len > all.len() {
        return ctx.throw_range("array buffer overflow");
    }
    let slice = &all[pos..pos + len];
    const HEADER: usize = MAGIC.len() + 4;
    if slice.len() < HEADER || slice[..MAGIC.len()] != MAGIC {
        // Deliberately not "invalid version": upstream's fuzz corpus treats
        // that message as a sign its own format changed.
        return Err(ctx.syntax_error("unrecognised serialised object"));
    }
    let stored = u32::from_le_bytes(slice[MAGIC.len()..HEADER].try_into().expect("four bytes"));
    if stored != checksum(&slice[HEADER..]) {
        return Err(ctx.syntax_error("checksum error"));
    }
    let mut r = Reader {
        bytes: slice,
        pos: HEADER,
        made: Vec::new(),
        references: flags & READ_OBJ_REFERENCE != 0,
        bytecode: flags & READ_OBJ_BYTECODE != 0,
        regions: &[],
    };
    match read_value(ctx, &mut r) {
        Ok(v) => Ok(v),
        Err(message) => Err(ctx.syntax_error(&message)),
    }
}

fn read_value(ctx: &mut Context, r: &mut Reader) -> Result<Value, String> {
    let tag = r.u8()?;
    match tag {
        T_UNDEFINED => Ok(Value::Undefined),
        T_NULL => Ok(Value::Null),
        T_FALSE => Ok(Value::Bool(false)),
        T_TRUE => Ok(Value::Bool(true)),
        T_INT => Ok(Value::Int(r.u32()? as i32)),
        T_FLOAT => Ok(Value::Float(r.f64()?)),
        T_STRING => {
            let s = r.text()?;
            Ok(Value::Str(ctx.intern(&s)))
        }
        T_BIGINT => {
            let s = r.text()?;
            let b = quickrs_core::num::bigint::BigInt::parse_radix(&s, 16)
                .ok_or_else(|| "invalid BigInt".to_string())?;
            Ok(Value::bigint(b))
        }
        T_SYMBOL_WELL_KNOWN => {
            let name = r.text()?;
            ctx.well_known_by_name(&name)
                .map(Value::Sym)
                .ok_or_else(|| "unknown well-known symbol".to_string())
        }
        T_SYMBOL_REGISTERED => {
            let key = r.text()?;
            Ok(Value::Sym(ctx.symbol_for(&key)))
        }
        T_SYMBOL_UNIQUE => {
            let described = r.u8()? != 0;
            let text = r.text()?;
            let description = described.then(|| ctx.intern(&text));
            Ok(Value::Sym(ctx.new_symbol(description)))
        }
        T_REFERENCE => {
            if !r.references {
                return Err("a reference needs READ_OBJ_REFERENCE".to_string());
            }
            let index = r.u32()? as usize;
            r.made
                .get(index)
                .cloned()
                .ok_or_else(|| "invalid reference".to_string())
        }
        T_BYTECODE => {
            let source = r.text()?;
            if !r.bytecode {
                return Err("no bytecode allowed".to_string());
            }
            Ok(make_bytecode_object(ctx, &source))
        }
        _ => read_object(ctx, r, tag),
    }
}

fn read_object(ctx: &mut Context, r: &mut Reader, tag: u8) -> Result<Value, String> {
    // The slot is reserved before the contents are read, so a cycle pointing
    // back at this object finds it.
    let slot = r.made.len();
    r.made.push(Value::Undefined);

    let value = match tag {
        T_ARRAY => {
            let arr = ctx.new_array();
            r.made[slot] = Value::Object(arr.clone());
            let len = r.u32()? as usize;
            for i in 0..len {
                let item = read_value(ctx, r)?;
                ctx.define_own(
                    &arr,
                    PropKey::Index(i as u32),
                    quickrs_core::object::Property::data(item, PropFlags::C_W_E),
                );
            }
            Value::Object(arr)
        }
        T_OBJECT => {
            let obj = ctx.new_object();
            r.made[slot] = Value::Object(obj.clone());
            let n = r.u32()? as usize;
            for _ in 0..n {
                let is_symbol = r.u8()? != 0;
                let key = if is_symbol {
                    match read_value(ctx, r)? {
                        Value::Sym(s) => PropKey::Sym(s),
                        _ => return Err("invalid key".to_string()),
                    }
                } else {
                    let text = r.text()?;
                    PropKey::from_string(&ctx.intern(&text))
                };
                let v = read_value(ctx, r)?;
                ctx.define_own(
                    &obj,
                    key,
                    quickrs_core::object::Property::data(v, PropFlags::C_W_E),
                );
            }
            Value::Object(obj)
        }
        T_DATE => {
            let t = r.f64()?;
            let v = ctx.new_date(t);
            r.made[slot] = v.clone();
            v
        }
        T_WRAPPER => {
            let class = r.u8()?;
            let inner = read_value(ctx, r)?;
            let v = ctx.new_primitive_wrapper(class, inner)?;
            r.made[slot] = v.clone();
            v
        }
        T_MAP | T_SET => {
            let is_map = tag == T_MAP;
            let v = ctx.new_collection(is_map);
            r.made[slot] = v.clone();
            let n = r.u32()? as usize;
            for _ in 0..n {
                let k = read_value(ctx, r)?;
                let item = if is_map {
                    read_value(ctx, r)?
                } else {
                    k.clone()
                };
                ctx.collection_insert(&v, k, item);
            }
            v
        }
        T_REGEXP => {
            let source = r.text()?;
            let flags = r.text()?;
            let pattern = ctx.intern(&source);
            let flags = ctx.intern(&flags);
            let v = ctx
                .new_regexp(pattern, flags)
                .map_err(|_| "invalid regular expression".to_string())?;
            r.made[slot] = v.clone();
            v
        }
        T_SHARED_BUFFER => {
            let index = r.u32()? as usize;
            let region = r
                .regions
                .get(index)
                .ok_or_else(|| "missing shared region".to_string())?
                .clone();
            let buffer = ctx.new_array_buffer(0, true);
            if let ObjectData::Buffer(b) = &mut buffer.borrow_mut().data {
                b.bytes = region.into();
            }
            let v = Value::Object(buffer);
            r.made[slot] = v.clone();
            v
        }
        T_BUFFER => {
            let shared = r.u8()? != 0;
            let max = r.u32()? as usize;
            let resizable = r.u8()? != 0;
            let bytes = r.bytes()?;
            let buffer = ctx.new_array_buffer(bytes.len(), shared);
            if let ObjectData::Buffer(b) = &mut buffer.borrow_mut().data {
                b.bytes.copy_from_slice(&bytes);
                b.max_byte_length = resizable.then_some(max);
            }
            let v = Value::Object(buffer);
            r.made[slot] = v.clone();
            v
        }
        T_TYPED_ARRAY | T_DATA_VIEW => {
            let element = r.u8()?;
            let offset = r.u32()? as usize;
            let has_length = r.u8()? != 0;
            let length = r.u32()? as usize;
            let buffer = read_value(ctx, r)?;
            let Value::Object(buffer) = buffer else {
                return Err("invalid view buffer".to_string());
            };
            let byte_length = has_length.then_some(length);
            let v = if tag == T_DATA_VIEW {
                ctx.new_data_view(buffer, offset, byte_length)
            } else {
                let ty = *quickrs_core::builtins::typedarray::ElementType::all()
                    .get(element as usize)
                    .ok_or_else(|| "invalid element type".to_string())?;
                Value::Object(ctx.new_typed_array(ty, buffer, offset, byte_length))
            };
            r.made[slot] = v.clone();
            v
        }
        _ => return Err("invalid tag".to_string()),
    };
    r.made[slot] = value.clone();
    Ok(value)
}

/// Build the opaque object a compiled function is represented by.
pub fn make_bytecode_object(ctx: &mut Context, source: &str) -> Value {
    let o = ctx.new_object();
    let text = Value::Str(ctx.intern(source));
    ctx.define_value(&o, "__bytecode_source", text, PropFlags::NONE);
    ctx.define_method(&o, "toString", bytecode_to_string, 0, 0);
    let tag = Value::Str(ctx.intern("[function bytecode]"));
    ctx.define_value(&o, "__tag", tag, PropFlags::NONE);
    Value::Object(o)
}

fn bytecode_to_string(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    let key = PropKey::from_string(&ctx.intern("__tag"));
    ctx.get_property(this, &key)
}
