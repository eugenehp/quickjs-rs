//! `JSON.parse` and `JSON.stringify`.

use crate::context::Context;
use crate::gc::Gc;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags, Property};
use crate::string::{JsStr, JsString, StringBuilder};
use crate::sys::prelude::*;
use crate::sys::{HashMap, HashSet};
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    let json = ctx.new_object();
    let global = ctx.global();
    ctx.define_value(&global, "JSON", Value::Object(json.clone()), PropFlags::C_W);
    super::set_to_string_tag(ctx, &json, "JSON");

    ctx.define_method(&json, "rawJSON", raw_json, 1, 0);
    ctx.define_method(&json, "isRawJSON", is_raw_json, 1, 0);
    ctx.define_method(&json, "parse", parse, 2, 0);
    ctx.define_method(&json, "stringify", stringify, 3, 0);
}

// ---------------------------------------------------------------------------
// JSON.parse
// ---------------------------------------------------------------------------

fn is_raw_json(_: &mut Context, _: &Value, args: &[Value], _: i32) -> JsResult<Value> {
    Ok(Value::Bool(
        matches!(args.first(),Some(Value::Object(o)) if matches!(o.borrow().data,ObjectData::RawJson(_))),
    ))
}

// Keep source offsets in UTF-16 units, including lone surrogates. A
// short Latin-1 packet does not need a second heap allocation.
fn input_units<'a>(text: &'a JsStr, scratch: &'a mut [u16]) -> alloc::borrow::Cow<'a, [u16]> {
    use crate::string::Repr;
    match text.repr() {
        Repr::Utf16(u) => alloc::borrow::Cow::Borrowed(u),
        Repr::Latin1(b) if b.len() <= scratch.len() => {
            for (out, c) in scratch.iter_mut().zip(b.iter()) {
                *out = u16::from(*c);
            }
            alloc::borrow::Cow::Borrowed(&scratch[..b.len()])
        }
        _ => alloc::borrow::Cow::Owned(text.to_utf16()),
    }
}

fn raw_json(ctx: &mut Context, _: &Value, args: &[Value], _: i32) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let mut scratch = [0; 128];
    let units = input_units(&text, &mut scratch);
    let mut parser = JsonParser {
        units: &units,
        pos: 0,
        sources: None,
    };
    // Validate precisely one primitive, with neither surrounding whitespace
    // nor structural tokens. Keep the source spelling, including large digits.
    if matches!(parser.peek(), None | Some(9 | 10 | 13 | 32 | 91 | 123)) {
        return Err(ctx.syntax_error("expected a JSON primitive"));
    }
    parser.parse_value(ctx)?;
    if parser.pos != parser.units.len() {
        return Err(ctx.syntax_error("trailing raw JSON data"));
    }
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::Object,
        None,
        ObjectData::RawJson(text.clone()),
    ));
    ctx.define_value(
        &obj,
        "rawJSON",
        Value::Str(text),
        PropFlags::from_parts(false, false, true),
    );
    obj.borrow_mut().prevent_extensions();
    Ok(Value::Object(obj))
}

/// One small immutable JSON record per realm. No JS object, accessor,
/// nested container or host buffer is retained. Identity implies the
/// original UTF-16 contents were validated by this very parser.
pub(crate) struct RecordTemplate {
    text: JsStr,
    fields: Vec<(PropKey, Value)>,
}

impl RecordTemplate {
    fn instantiate(&self, ctx: &Context) -> JsObject {
        let mut object = JsObject::new(ClassId::Object, ctx.intrinsics.object_prototype.clone());
        object.reserve_properties(self.fields.len().next_power_of_two());
        self.fill(&mut object);
        object
    }

    pub(crate) fn matches_text(&self, text: &JsStr) -> bool {
        crate::sys::Ptr::ptr_eq(&self.text, text)
    }

    pub(crate) fn fill(&self, object: &mut JsObject) {
        for (key, value) in &self.fields {
            object
                .props_mut()
                .insert_fresh(key.clone(), Property::data(value.clone(), PropFlags::C_W_E));
        }
    }
}

// Keep a single bounded parse plan for short, repeatedly decoded JSON.
// Never retain a live JS container. Every hit constructs a fresh graph
// with the current realm's prototypes and ordinary data properties.
pub(crate) struct TreeCache {
    text: JsStr,
    plan: Option<Tree>,
    hits: u8,
}

enum Tree {
    Primitive(Value),
    Array(Vec<Tree>),
    Scalars(Vec<Value>),
    Record(Vec<(PropKey, Tree)>),
}

impl Tree {
    fn capture(value: &Value, depth: u8) -> Option<Self> {
        let Value::Object(obj) = value else {
            return Some(Self::Primitive(value.clone()));
        };
        let depth = depth.checked_sub(1)?;
        let obj = obj.try_borrow().ok()?;
        match &obj.data {
            ObjectData::Array(a) if a.dense => {
                // JSON primitives can be copied directly. Nested containers
                // still require a fresh graph on every parse.
                if a.elements.iter().all(|v| !matches!(v, Value::Object(_))) {
                    return Some(Self::Scalars(a.elements.clone()));
                }
                let items = a
                    .elements
                    .iter()
                    .map(|v| Self::capture(v, depth))
                    .collect::<Option<_>>()?;
                Some(Self::Array(items))
            }
            ObjectData::None if obj.class == ClassId::Object => {
                let fields = obj
                    .props()
                    .iter()
                    .map(|(k, p)| Some((k.clone(), Self::capture(p.as_data()?, depth)?)))
                    .collect::<Option<_>>()?;
                Some(Self::Record(fields))
            }
            _ => None,
        }
    }

    fn instantiate(&self, ctx: &mut Context) -> Value {
        match self {
            Self::Primitive(v) => v.clone(),
            Self::Scalars(items) => {
                let mut data = Vec::new();
                data.extend_from_slice(items);
                Value::Object(ctx.new_array_from(data))
            }
            Self::Array(items) => {
                // Use the same minimum allocation as a growing dense array.
                let values = items.iter().map(|item| item.instantiate(ctx));
                let data = if (1..4).contains(&items.len()) {
                    let mut data = Vec::with_capacity(4);
                    data.extend(values);
                    data
                } else {
                    values.collect()
                };
                Value::Object(ctx.new_array_from(data))
            }
            Self::Record(fields) => {
                let mut obj =
                    JsObject::new(ClassId::Object, ctx.intrinsics.object_prototype.clone());
                obj.reserve_properties(fields.len());
                for (k, item) in fields {
                    let value = item.instantiate(ctx);
                    obj.props_mut()
                        .insert_fresh(k.clone(), Property::data(value, PropFlags::C_W_E));
                }
                Value::Object(ctx.alloc_object(obj))
            }
        }
    }
}

pub(crate) fn parse(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let reviver = args.get(1).cloned().unwrap_or(Value::Undefined);
    let template = reviver.is_undefined() && text.len() <= 128 && text.at(0) == Some(b'{' as u16);
    if template {
        if let Some(last) = &ctx.json_record {
            if crate::sys::Ptr::ptr_eq(&last.text, &text) {
                let obj = last.instantiate(ctx);
                count_event!("json_record");
                return Ok(Value::Object(ctx.alloc_object(obj)));
            }
        }
    }
    // A substring can hold a large parent alive. Only store owned, small
    // inputs. Do not allocate a tree for the short-lived pair of reads
    // made by a speculative reduction followed by normal dispatch.
    let cacheable = reviver.is_undefined()
        && text.len() <= 192
        && matches!(text.at(0), Some(123 | 91))
        && !matches!(text.repr(), crate::string::Repr::Slice { .. });
    let repeated = cacheable
        && ctx
            .json_tree
            .as_ref()
            .is_some_and(|last| last.text.equals(&text));
    if repeated {
        if let Some(cache) = ctx.json_tree.take() {
            let hit = cache.plan.as_ref().map(|p| p.instantiate(ctx));
            ctx.json_tree = Some(cache);
            if let Some(value) = hit {
                return Ok(value);
            }
        }
    }
    let mut scratch = [0; 128];
    let units = input_units(&text, &mut scratch);
    let mut p = JsonParser {
        units: &units,
        pos: 0,
        sources: ctx.is_callable(&reviver).then(Vec::new),
    };
    let value = if p.sources.is_some() {
        p.record_value(ctx, PropKey::Str(ctx.intern("")))?
    } else {
        p.parse_value(ctx)?
    };
    p.skip_whitespace();
    if p.pos != p.units.len() {
        return Err(ctx.syntax_error("unexpected trailing characters in JSON"));
    }

    if template {
        if let Value::Object(obj) = &value {
            let o = obj.borrow();
            if (1..=8).contains(&o.props().len())
                && o.props()
                    .iter()
                    .all(|(_, p)| p.as_data().is_some_and(|v| !v.is_object()))
            {
                let record = ctx.json_record.get_or_insert_with(|| {
                    Box::new(RecordTemplate {
                        text: text.clone(),
                        fields: Vec::new(),
                    })
                });
                record.text = text.clone();
                record.fields.clear();
                record.fields.extend(
                    o.props()
                        .iter()
                        .map(|(k, p)| (k.clone(), p.as_data().unwrap().clone())),
                );
            }
        }
    }

    if cacheable
        && !ctx
            .json_record
            .as_ref()
            .is_some_and(|v| v.matches_text(&text))
    {
        let hits = ctx
            .json_tree
            .as_ref()
            .filter(|_| repeated)
            .map_or(1, |last| last.hits.saturating_add(1));
        let plan = if hits == 4 {
            Tree::capture(&value, 8)
        } else {
            None
        };
        match ctx.json_tree.as_mut() {
            Some(cache) => {
                **cache = TreeCache {
                    text: text.clone(),
                    plan,
                    hits,
                }
            }
            None => {
                ctx.json_tree = Some(Box::new(TreeCache {
                    text: text.clone(),
                    plan,
                    hits,
                }))
            }
        }
    }

    // A reviver walks the result bottom-up, replacing each value.
    if let Some(mut stack) = p.sources {
        let holder = ctx.new_object();
        let empty = ctx.intern("");
        ctx.define_own(
            &holder,
            PropKey::from_string(&empty),
            Property::data(value, PropFlags::C_W_E),
        );
        let key = PropKey::from_string(&empty);
        let sources = stack.pop().unwrap();
        return revive(ctx, &holder, &key, &reviver, 0, sources.get(&key), p.units);
    }
    Ok(value)
}

/// `InternalizeJSONProperty`.
fn revive(
    ctx: &mut Context,
    holder: &Gc<JsObject>,
    key: &PropKey,
    reviver: &Value,
    depth: usize,
    source: Option<&Source>,
    units: &[u16],
) -> JsResult<Value> {
    if depth > 128 {
        return Err(ctx.range_error("JSON reviver nesting limit"));
    }
    let holder_value = Value::Object(holder.clone());
    let value = ctx.get_object_property(holder, key, &holder_value)?;
    let source = source.filter(|s| Value::same_value(&value, &s.value));
    let context = ctx.new_object();
    if let Value::Object(obj) = &value {
        let visit = |ctx: &mut Context, k: PropKey| -> JsResult<()> {
            let revived = revive(
                ctx,
                obj,
                &k,
                reviver,
                depth + 1,
                source.and_then(|s| s.children.get(&k)),
                units,
            )?;
            if revived.is_undefined() {
                ctx.delete_property(obj, &k, false)?;
            } else {
                let desc = crate::object::PropertyDescriptor {
                    value: Some(revived),
                    enumerable: Some(true),
                    configurable: Some(true),
                    writable: Some(true),
                    ..Default::default()
                };
                ctx.define_property(obj, &k, desc, false)?;
            }
            Ok(())
        };
        if super::array::is_array(ctx, &Value::Undefined, core::slice::from_ref(&value), 0)?
            .to_boolean()
        {
            let len = ctx.length_of(&value)?;
            for i in 0..len {
                if i % 256 == 255 && !ctx.tick() {
                    return Err(ctx.instruction_limit());
                }
                visit(ctx, super::function::index_key(i))?;
            }
        } else {
            let mut keys = Vec::new();
            for k in ctx.own_property_keys(obj)? {
                if !k.is_symbol()
                    && ctx
                        .get_own_property(obj, &k)?
                        .is_some_and(|p| p.flags.enumerable())
                {
                    keys.push(k);
                }
            }
            for k in keys {
                visit(ctx, k)?;
            }
        }
    } else if let Some(s) = source {
        let spelling = JsString::from_utf16(units[s.start..s.end].to_vec());
        ctx.define_value(&context, "source", Value::Str(spelling), PropFlags::C_W_E);
    }
    let key_value = key.to_value();
    ctx.call(
        reviver.clone(),
        holder_value,
        &[key_value, value, Value::Object(context)],
    )
}

// Retain input spans only for a callable reviver. Repeated keys replace
// earlier records. A replaced subtree cannot inherit the former source.
struct Source {
    start: usize,
    end: usize,
    value: Value,
    children: HashMap<PropKey, Source>,
}
struct JsonParser<'a> {
    sources: Option<Vec<HashMap<PropKey, Source>>>,
    units: &'a [u16],
    pos: usize,
}

impl JsonParser<'_> {
    fn peek(&self) -> Option<u16> {
        self.units.get(self.pos).copied()
    }

    /// JSON whitespace is only these four characters, unlike ECMAScript's.
    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(0x20 | 0x09 | 0x0A | 0x0D)) {
            self.pos += 1;
        }
    }

    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c as u16) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn record_value(&mut self, ctx: &mut Context, key: PropKey) -> JsResult<Value> {
        if self.sources.is_none() {
            return self.parse_value(ctx);
        }
        self.skip_whitespace();
        let start = self.pos;
        if let Some(v) = self.sources.as_mut() {
            if v.is_empty() {
                v.push(HashMap::new());
            }
            v.push(HashMap::new());
        }
        let value = self.parse_value(ctx)?;
        if let Some(v) = self.sources.as_mut() {
            let children = v.pop().unwrap();
            v.last_mut().unwrap().insert(
                key,
                Source {
                    start,
                    end: self.pos,
                    value: value.clone(),
                    children,
                },
            );
        }
        Ok(value)
    }
    fn parse_value(&mut self, ctx: &mut Context) -> JsResult<Value> {
        self.skip_whitespace();
        let Some(c) = self.peek() else {
            return Err(ctx.syntax_error("unexpected end of JSON input"));
        };
        if c > 127 {
            return Err(ctx.syntax_error("invalid token in JSON"));
        }
        match c as u8 {
            b'{' => self.parse_object(ctx),
            b'[' => self.parse_array(ctx),
            b'"' => {
                let s = self.parse_string(ctx)?;
                Ok(Value::Str(s))
            }
            b't' => self.parse_literal(ctx, "true", Value::Bool(true)),
            b'f' => self.parse_literal(ctx, "false", Value::Bool(false)),
            b'n' => self.parse_literal(ctx, "null", Value::Null),
            _ => self.parse_number(ctx),
        }
    }

    fn parse_literal(&mut self, ctx: &mut Context, text: &str, value: Value) -> JsResult<Value> {
        for (i, b) in text.bytes().enumerate() {
            if self.units.get(self.pos + i).copied() != Some(b as u16) {
                return Err(ctx.syntax_error("unexpected token in JSON"));
            }
        }
        self.pos += text.len();
        Ok(value)
    }

    fn parse_number(&mut self, ctx: &mut Context) -> JsResult<Value> {
        let start = self.pos;
        let negative = self.eat(b'-');
        // JSON forbids a leading `+`, leading zeros and a bare `.`, so the
        // grammar is checked here rather than delegated to the lexer's scanner.
        if !matches!(self.peek(), Some(c) if (b'0' as u16..=b'9' as u16).contains(&c)) {
            return Err(ctx.syntax_error("invalid number in JSON"));
        }
        if self.peek() == Some(b'0' as u16) {
            self.pos += 1;
        } else {
            while matches!(self.peek(), Some(c) if (b'0' as u16..=b'9' as u16).contains(&c)) {
                self.pos += 1;
            }
        }
        // Up to nine decimal digits always fit in i32. Preserve negative
        // zero and let the general converter round fractions and exponents.
        let digits = &self.units[start + usize::from(negative)..self.pos];
        if digits.len() <= 9 && !matches!(self.peek(), Some(46 | 69 | 101)) {
            let mut n = 0i32;
            for &unit in digits {
                n = n * 10 + i32::from(unit - 48);
            }
            return Ok(match (negative, n) {
                (true, 0) => Value::Float(-0.0),
                (true, _) => Value::Int(-n),
                _ => Value::Int(n),
            });
        }
        if self.peek() == Some(b'.' as u16) {
            self.pos += 1;
            if !matches!(self.peek(), Some(c) if (b'0' as u16..=b'9' as u16).contains(&c)) {
                return Err(ctx.syntax_error("invalid number in JSON"));
            }
            while matches!(self.peek(), Some(c) if (b'0' as u16..=b'9' as u16).contains(&c)) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(c) if c == b'e' as u16 || c == b'E' as u16) {
            self.pos += 1;
            if matches!(self.peek(), Some(c) if c == b'+' as u16 || c == b'-' as u16) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(c) if (b'0' as u16..=b'9' as u16).contains(&c)) {
                return Err(ctx.syntax_error("invalid number in JSON"));
            }
            while matches!(self.peek(), Some(c) if (b'0' as u16..=b'9' as u16).contains(&c)) {
                self.pos += 1;
            }
        }

        // Common small integers and decimal fractions need no heap string.
        let units = &self.units[start..self.pos];
        if units.len() <= 32 {
            let mut digits = [0u8; 32];
            for (b, u) in digits.iter_mut().zip(units) {
                *b = *u as u8;
            }
            if let Some(v) = core::str::from_utf8(&digits[..units.len()])
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
            {
                return Ok(Value::number(v));
            }
        }
        let text: String = self.units[start..self.pos]
            .iter()
            .map(|&u| u as u8 as char)
            .collect();
        match text.parse::<f64>() {
            Ok(v) => Ok(Value::number(v)),
            Err(_) => Err(ctx.syntax_error("invalid number in JSON")),
        }
    }

    fn parse_string(&mut self, ctx: &mut Context) -> JsResult<JsStr> {
        if !self.eat(b'"') {
            return Err(ctx.syntax_error("expected a string in JSON"));
        }

        let start = self.pos;
        let mut narrow = true;
        for (i, &unit) in self.units[start..].iter().enumerate() {
            if unit == 34 {
                self.pos += i + 1;
                let units = &self.units[start..start + i];
                return Ok(if narrow {
                    JsString::from_latin1(units.iter().map(|&u| u as u8).collect())
                } else {
                    JsString::from_utf16_wide(units.to_vec())
                });
            }
            narrow &= unit <= 255;
            if unit == 92 || unit < 32 {
                break;
            }
        }
        let mut sb = StringBuilder::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(ctx.syntax_error("unterminated string in JSON"));
            };
            self.pos += 1;
            match c as u8 {
                b'"' if c == b'"' as u16 => return Ok(sb.finish()),
                b'\\' if c == b'\\' as u16 => {
                    let Some(e) = self.peek() else {
                        return Err(ctx.syntax_error("unterminated escape in JSON"));
                    };
                    self.pos += 1;
                    if e > 127 {
                        return Err(ctx.syntax_error("bad escape in JSON"));
                    }
                    match e as u8 {
                        b'"' => sb.push_unit(b'"' as u16),
                        b'\\' => sb.push_unit(b'\\' as u16),
                        b'/' => sb.push_unit(b'/' as u16),
                        b'b' => sb.push_unit(0x08),
                        b'f' => sb.push_unit(0x0C),
                        b'n' => sb.push_unit(0x0A),
                        b'r' => sb.push_unit(0x0D),
                        b't' => sb.push_unit(0x09),
                        b'u' => {
                            let mut v: u32 = 0;
                            for _ in 0..4 {
                                let Some(d) = self.peek() else {
                                    return Err(ctx.syntax_error("bad escape in JSON"));
                                };
                                let Some(digit) =
                                    char::from_u32(d as u32).and_then(|c| c.to_digit(16))
                                else {
                                    return Err(ctx.syntax_error("bad escape in JSON"));
                                };
                                v = v * 16 + digit;
                                self.pos += 1;
                            }
                            // A lone surrogate is preserved verbatim.
                            sb.push_unit(v as u16);
                        }
                        _ => return Err(ctx.syntax_error("bad escape in JSON")),
                    }
                }
                _ => {
                    // Control characters must be escaped.
                    if c < 0x20 {
                        return Err(ctx.syntax_error("unescaped control character in JSON"));
                    }
                    sb.push_unit(c);
                }
            }
        }
    }

    fn parse_array(&mut self, ctx: &mut Context) -> JsResult<Value> {
        self.pos += 1; // `[`
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.eat(b']') {
            return Ok(Value::Object(ctx.new_array_from(items)));
        }
        loop {
            items.push(self.record_value(ctx, PropKey::Index(items.len() as u32))?);
            self.skip_whitespace();
            if self.eat(b',') {
                continue;
            }
            if self.eat(b']') {
                return Ok(Value::Object(ctx.new_array_from(items)));
            }
            return Err(ctx.syntax_error("expected ',' or ']' in JSON"));
        }
    }

    // Cache short unescaped field names across JSON documents. Compare the
    // entire UTF-16 sequence on a hit; escapes still use the normal decoder.
    fn parse_key(&mut self, ctx: &mut Context) -> JsResult<JsStr> {
        if self.peek() == Some(34) {
            let tail = &self.units[self.pos + 1..];
            for (len, &u) in tail.iter().take(49).enumerate() {
                if u < 32 || u == 92 {
                    break;
                }
                if u != 34 {
                    continue;
                }
                let slot = (len * 19 + tail[0] as usize * 3 + tail[len / 2] as usize) & 63;
                if let Some(Some(s)) = ctx.json_keys.get(slot) {
                    if s.len() == len
                        && tail[..len]
                            .iter()
                            .enumerate()
                            .all(|(i, v)| s.at(i) == Some(*v))
                    {
                        self.pos += len + 2;
                        count_event!("json_key_hit");
                        return Ok(s.clone());
                    }
                }
                let key = self.parse_string(ctx)?;
                if ctx.json_keys.is_empty() {
                    ctx.json_keys.resize(64, None);
                }
                ctx.json_keys[slot] = Some(key.clone());
                return Ok(key);
            }
        }
        self.parse_string(ctx)
    }

    fn parse_object(&mut self, ctx: &mut Context) -> JsResult<Value> {
        self.pos += 1; // `{`
        let mut obj = JsObject::new(ClassId::Object, ctx.intrinsics.object_prototype.clone());
        self.skip_whitespace();
        if self.eat(b'}') {
            return Ok(Value::Object(ctx.alloc_object(obj)));
        }
        // Non-empty JSON objects typically have several members. Avoid
        // repeated resizing while leaving empty objects allocation-free.
        obj.reserve_properties(4);
        loop {
            self.skip_whitespace();
            let key = self.parse_key(ctx)?;
            self.skip_whitespace();
            if !self.eat(b':') {
                return Err(ctx.syntax_error("expected ':' in JSON"));
            }
            let key = PropKey::from_string(&key);
            let value = if self.sources.is_some() {
                self.record_value(ctx, key.clone())?
            } else {
                self.parse_value(ctx)?
            };
            obj.props_mut()
                .insert(key, Property::data(value, PropFlags::C_W_E));
            self.skip_whitespace();
            if self.eat(b',') {
                continue;
            }
            if self.eat(b'}') {
                return Ok(Value::Object(ctx.alloc_object(obj)));
            }
            return Err(ctx.syntax_error("expected ',' or '}' in JSON"));
        }
    }
}

// ---------------------------------------------------------------------------
// JSON.stringify
// ---------------------------------------------------------------------------

// Serialize plain data in one traversal. All reads are internal data
// descriptors. Never run a getter, proxy or conversion in this speculative
// walk. On any unsupported shape discard the scratch output and let the
// ordinary algorithm perform observable operations exactly once.
struct DataWriter<'a, S> {
    root: &'a Gc<JsObject>,
    array: &'a Gc<JsObject>,
    to_json: &'a JsStr,
    ancestors: [usize; 24],
    out: S,
}
/// Both paths use the same ordering, escape, number, and prototype checks.
/// Counting is valid only when the string itself cannot escape.
trait Output {
    fn quoted(&mut self, s: &JsStr);
    fn push_integer(&mut self, n: i32);
    fn push_escape(&mut self, unit: u16);
    fn push_unit(&mut self, x: u16);
    fn push_str(&mut self, s: &str);
    fn push_js_string(&mut self, s: &JsStr);
}
impl Output for StringBuilder {
    fn quoted(&mut self, s: &JsStr) {
        write_quoted(self, s)
    }
    fn push_integer(&mut self, n: i32) {
        write_integer(self, n)
    }
    fn push_escape(&mut self, unit: u16) {
        // Control characters and lone surrogates require exactly four
        // lowercase hex digits. Avoid allocating an intermediate String.
        const DIGITS: &[u8] = b"0123456789abcdef";
        self.push_str("\\u");
        for shift in [12, 8, 4, 0] {
            self.push_unit(DIGITS[((unit >> shift) & 15) as usize] as u16);
        }
    }
    fn push_unit(&mut self, x: u16) {
        StringBuilder::push_unit(self, x)
    }
    fn push_str(&mut self, s: &str) {
        StringBuilder::push_str(self, s)
    }
    fn push_js_string(&mut self, s: &JsStr) {
        StringBuilder::push_js_string(self, s)
    }
}
struct Units(usize);
impl Output for Units {
    fn quoted(&mut self, s: &JsStr) {
        let length = s.quoted_units.get();
        if length != 0 {
            self.0 = self.0.saturating_add(length as usize);
            return;
        }
        let mut measure = Units(0);
        write_quoted(&mut measure, s);
        if let Ok(n) = u32::try_from(measure.0) {
            s.quoted_units.set(n);
        }
        self.0 = self.0.saturating_add(measure.0);
    }
    fn push_integer(&mut self, n: i32) {
        let digits = n.unsigned_abs().checked_ilog10().unwrap_or(0) as usize + 1;
        self.0 = self.0.saturating_add(digits + usize::from(n < 0))
    }
    fn push_escape(&mut self, _: u16) {
        self.0 = self.0.saturating_add(6)
    }
    fn push_unit(&mut self, _: u16) {
        self.0 = self.0.saturating_add(1)
    }
    fn push_str(&mut self, s: &str) {
        debug_assert!(s.is_ascii());
        self.0 = self.0.saturating_add(s.len())
    }
    fn push_js_string(&mut self, s: &JsStr) {
        self.0 = self.0.saturating_add(s.len())
    }
}
pub(crate) fn encoded_length(ctx: &Context, v: &Value) -> Option<Value> {
    let count = DataWriter::encode(ctx, v, Units(0))?.0;
    i32::try_from(count).ok().map(Value::Int)
}
impl<'a, S: Output> DataWriter<'a, S> {
    fn encode(ctx: &'a Context, value: &Value, out: S) -> Option<S> {
        let root = ctx.intrinsics.object_prototype.as_ref()?;
        let array = ctx.intrinsics.array_prototype.as_ref()?;
        let to_json = &ctx.names.toJSON;
        {
            let op = root.try_borrow().ok()?;
            let ap = array.try_borrow().ok()?;
            if op.proto().is_some()
                || !matches!(op.data, ObjectData::None)
                || !matches!(ap.data, ObjectData::Array(_))
                || !ap.proto().is_some_and(|p| Gc::ptr_eq(p, root))
                || op.props().contains_name(to_json)
                || ap.props().contains_name(to_json)
            {
                return None;
            }
        }
        let mut writer = Self {
            root,
            array,
            to_json,
            ancestors: [0; 24],
            out,
        };
        writer.append(value, 0)?;
        Some(writer.out)
    }
    fn append(&mut self, v: &Value, depth: usize) -> Option<()> {
        match v {
            Value::Int(n) => self.out.push_integer(*n),
            Value::Float(n) if !n.is_finite() => self.out.push_str("null"),
            Value::Float(n) if *n == (*n as i32) as f64 => self.out.push_integer(*n as i32),
            Value::Float(n) if short_decimal(&mut self.out, *n) => {}
            Value::Float(n) => self.out.push_str(&crate::num::dtoa::number_to_string(*n)),
            Value::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            Value::Null => self.out.push_str("null"),
            Value::Str(s) => self.out.quoted(s),
            Value::Object(o) => {
                if depth >= self.ancestors.len() || self.ancestors[..depth].contains(&o.addr()) {
                    return None;
                }
                self.ancestors[depth] = o.addr();
                let b = o.try_borrow().ok()?;
                if b.props().contains_name(self.to_json) {
                    return None;
                }
                match &b.data {
                    ObjectData::Array(a)
                        if a.dense
                            && b.class == ClassId::Array
                            && a.elements.len() == a.length as usize =>
                    {
                        if b.proto().is_some_and(|p| !Gc::ptr_eq(p, self.array)) {
                            return None;
                        }
                        self.out.push_unit(91);
                        for (i, item) in a.elements.iter().enumerate() {
                            if i > 0 {
                                self.out.push_unit(44)
                            }
                            if matches!(item, Value::Undefined | Value::Sym(_)) {
                                self.out.push_str("null");
                            } else {
                                self.append(item, depth + 1)?;
                            }
                        }
                        self.out.push_unit(93);
                    }
                    ObjectData::None if b.class == ClassId::Object => {
                        if b.proto().is_some_and(|p| !Gc::ptr_eq(p, self.root)) {
                            return None;
                        }
                        self.out.push_unit(123);
                        let mut first = true;
                        for (k, p) in b.props().iter() {
                            if !p.flags.enumerable() || k.is_symbol() {
                                continue;
                            }
                            // Integer keys require sorting, done by the general writer.
                            let PropKey::Str(name) = k else { return None };
                            let crate::object::PropValue::Value(item) = &p.value else {
                                return None;
                            };
                            if matches!(item, Value::Undefined | Value::Sym(_)) {
                                continue;
                            }
                            if !first {
                                self.out.push_unit(44)
                            }
                            first = false;
                            self.out.quoted(name);
                            self.out.push_unit(58);
                            self.append(item, depth + 1)?;
                        }
                        self.out.push_unit(125);
                    }
                    _ => return None,
                }
            }
            _ => return None,
        }
        Some(())
    }
}

// On this bounded interval a binary64 rounding bin is far narrower
// than a millionth. If this candidate round-trips it is the only
// decimal on the grid, and stripping trailing zeros is shortest.
// Nonzero candidates are in the fixed-notation range [1e-6, 2148).
fn short_decimal(out: &mut impl Output, n: f64) -> bool {
    let scaled = (n.abs() * 1_000_000. + 0.5) as i32;
    if scaled == 0 || scaled as f64 / 1_000_000. != n.abs() {
        return false;
    }
    if n < 0. {
        out.push_unit(45);
    }
    write_integer(out, scaled / 1_000_000);
    let mut fraction = scaled % 1_000_000;
    if fraction != 0 {
        out.push_unit(46);
        let mut place = 100_000;
        while fraction != 0 {
            out.push_unit(48 + (fraction / place) as u16);
            fraction %= place;
            place /= 10;
        }
    }
    true
}

fn write_integer(out: &mut impl Output, n: i32) {
    let mut u = n.unsigned_abs();
    if n < 0 {
        out.push_unit(45)
    }
    if u < 10 {
        out.push_unit(48 + u as u16);
        return;
    }
    let mut digits = [0u8; 10];
    let mut pos = digits.len();
    while u > 0 {
        pos -= 1;
        digits[pos] = 48 + (u % 10) as u8;
        u /= 10;
    }
    for &d in &digits[pos..] {
        out.push_unit(d as u16)
    }
}

fn array_value(ctx: &mut Context, value: &Value) -> JsResult<bool> {
    Ok(matches!(
        super::array::is_array(ctx, &Value::Undefined, core::slice::from_ref(value), 0)?,
        Value::Bool(true)
    ))
}

pub(crate) fn stringify(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let value = args.first().cloned().unwrap_or(Value::Undefined);
    if args.len() == 1 && value.is_object() {
        if let Some(text) = DataWriter::encode(ctx, &value, StringBuilder::with_capacity(192)) {
            count_event!("data_json");
            return Ok(Value::Str(text.finish()));
        }
    }
    let replacer = args.get(1).cloned().unwrap_or(Value::Undefined);
    // Replacer getters and coercions precede any user code in space.
    let (replacer_fn, allow_list) = if ctx.is_callable(&replacer) {
        (Some(replacer.clone()), None)
    } else if array_value(ctx, &replacer)? {
        let len = ctx.length_of(&replacer)?;
        let mut keys = Vec::new();
        let mut seen = HashSet::new();
        for i in 0..len {
            let item = ctx.get_property(&replacer, &super::function::index_key(i))?;
            let wrapper = matches!(&item,Value::Object(o) if matches!(o.borrow().class,ClassId::String | ClassId::Number));
            if item.is_string() || item.is_number() || wrapper {
                let key = PropKey::from_string(&ctx.to_js_string(&item)?);
                if seen.insert(key.clone()) {
                    keys.push(key)
                }
            }
        }
        (None, Some(keys))
    } else {
        (None, None)
    };

    let mut space = args.get(2).cloned().unwrap_or(Value::Undefined);
    if let Value::Object(o) = &space {
        let class = o.borrow().class;
        space = match class {
            ClassId::Number => Value::number(ctx.to_number(&space)?),
            ClassId::String => Value::Str(ctx.to_js_string(&space)?),
            _ => Value::Undefined,
        };
    }
    let indent = if space.is_number() {
        let n = ctx.to_integer_or_infinity(&space)?.clamp(0.0, 10.0) as usize;
        JsString::from_str(&" ".repeat(n))
    } else if let Value::Str(s) = &space {
        JsString::substring(s, 0, s.len().min(10))
    } else {
        JsString::empty()
    };

    let mut state = Stringifier {
        indent,
        replacer: replacer_fn,
        allow_list,
        stack: HashSet::new(),
        depth: 0,
    };

    // Only a replacer function can observe the root holder.
    let empty = PropKey::from_string(&JsString::empty());
    let holder = if state.replacer.is_some() {
        let obj = ctx.new_object();
        ctx.define_own(
            &obj,
            empty.clone(),
            Property::data(value.clone(), PropFlags::C_W_E),
        );
        Value::Object(obj)
    } else {
        Value::Undefined
    };
    let mut out = StringBuilder::new();
    let wrote = state.write_resolved(ctx, &mut out, &holder, &empty, value)?;
    Ok(if wrote {
        Value::Str(out.finish())
    } else {
        // A value that serialises to nothing -- `undefined`, a function, a
        // symbol -- makes the whole call return `undefined`.
        Value::Undefined
    })
}

struct Stringifier {
    indent: JsStr,
    replacer: Option<Value>,
    allow_list: Option<Vec<PropKey>>,
    /// Objects currently being serialised, for cycle detection.
    stack: HashSet<usize>,
    depth: usize,
}

impl Stringifier {
    /// Serialise `holder[key]`, returning false when the value has no JSON form.
    fn write_value(
        &mut self,
        ctx: &mut Context,
        out: &mut StringBuilder,
        holder: &Value,
        key: &PropKey,
    ) -> JsResult<bool> {
        let value = ctx.get_property(holder, key)?;
        self.write_resolved(ctx, out, holder, key, value)
    }

    fn write_resolved(
        &mut self,
        ctx: &mut Context,
        out: &mut StringBuilder,
        holder: &Value,
        key: &PropKey,
        mut value: Value,
    ) -> JsResult<bool> {
        // `toJSON` takes precedence over the value itself.
        if value.is_object() || value.is_bigint() {
            let to_json = ctx.get_property(&value, &PropKey::Str(ctx.names.toJSON.clone()))?;
            if ctx.is_callable(&to_json) {
                let k = key.to_value();
                value = ctx.call(to_json, value.clone(), &[k])?;
            }
        }

        if let Some(replacer) = self.replacer.clone() {
            let k = key.to_value();
            value = ctx.call(replacer, holder.clone(), &[k, value])?;
        }

        // A wrapper object serialises as its primitive.
        if let Value::Object(o) = &value {
            let inner = match &o.borrow().data {
                ObjectData::RawJson(s) => {
                    out.push_js_string(s);
                    return Ok(true);
                }
                ObjectData::Primitive(p) => Some(p.clone()),
                _ => None,
            };
            if let Some(p) = inner {
                value = match p {
                    Value::Str(_) => Value::Str(ctx.to_js_string(&value)?),
                    Value::Int(_) | Value::Float(_) => Value::number(ctx.to_number(&value)?),
                    Value::Sym(_) => value.clone(),
                    other => other,
                };
            }
        }

        match &value {
            Value::Null => {
                out.push_str("null");
                Ok(true)
            }
            Value::Bool(b) => {
                out.push_str(if *b { "true" } else { "false" });
                Ok(true)
            }
            Value::Int(n) => {
                // Decimal small integers need neither dtoa nor a heap string.
                let mut digits = [0u8; 11];
                let mut value = n.unsigned_abs();
                let mut pos = digits.len();
                loop {
                    pos -= 1;
                    digits[pos] = b'0' + (value % 10) as u8;
                    value /= 10;
                    if value == 0 {
                        break;
                    }
                }
                if *n < 0 {
                    pos -= 1;
                    digits[pos] = b'-';
                }
                out.push_str(core::str::from_utf8(&digits[pos..]).unwrap());
                Ok(true)
            }
            Value::Float(_) => {
                let n = value.as_f64().unwrap();
                // A non-finite number has no JSON form and becomes `null`.
                if n.is_finite() {
                    out.push_str(&crate::num::dtoa::number_to_string(n));
                } else {
                    out.push_str("null");
                }
                Ok(true)
            }
            Value::Str(s) => {
                write_quoted(out, s);
                Ok(true)
            }
            Value::BigInt(_) => Err(ctx.type_error("BigInt values cannot be serialised to JSON")),
            Value::Object(o) => {
                if ctx.is_callable(&value) {
                    return Ok(false);
                }
                let addr = o.addr();
                if !self.stack.insert(addr) {
                    return Err(ctx.type_error("cyclic object value"));
                }
                let is_array = array_value(ctx, &value)?;
                let r = if is_array {
                    self.write_array(ctx, out, &value)
                } else {
                    self.write_object(ctx, out, &value)
                };
                self.stack.remove(&addr);
                r.map(|_| true)
            }
            // `undefined`, symbols and holes produce nothing.
            _ => Ok(false),
        }
    }

    /// Emit a newline and the indent for the current depth, if indenting.
    fn newline(&self, out: &mut StringBuilder, depth: usize) {
        if self.indent.is_empty() {
            return;
        }
        out.push_str("\n");
        for _ in 0..depth {
            out.push_js_string(&self.indent);
        }
    }

    fn write_array(
        &mut self,
        ctx: &mut Context,
        out: &mut StringBuilder,
        value: &Value,
    ) -> JsResult<()> {
        let len = ctx.length_of(value)?;
        out.push_str("[");
        self.depth += 1;
        for i in 0..len {
            if i > 0 {
                out.push_str(",");
            }
            self.newline(out, self.depth);
            let key = crate::builtins::function::index_key(i);
            // An element with no JSON form becomes `null` inside an array.
            if !self.write_value(ctx, out, value, &key)? {
                out.push_str("null");
            }
        }
        self.depth -= 1;
        if len > 0 {
            self.newline(out, self.depth);
        }
        out.push_str("]");
        Ok(())
    }

    fn write_object(
        &mut self,
        ctx: &mut Context,
        out: &mut StringBuilder,
        value: &Value,
    ) -> JsResult<()> {
        let Value::Object(obj) = value else {
            return Ok(());
        };
        let keys: Vec<PropKey> = match &self.allow_list {
            // An allow-list fixes both the set of keys and their order.
            Some(list) => list.clone(),
            // Snapshot all enumerable names before any value getter or
            // replacer can delete, hide or recreate a later property.
            None => {
                let mut keys = Vec::new();
                for key in ctx.own_property_keys(obj)? {
                    if !key.is_symbol()
                        && ctx
                            .get_own_property(obj, &key)?
                            .is_some_and(|p| p.flags.enumerable())
                    {
                        keys.push(key);
                    }
                }
                keys
            }
        };

        out.push_str("{");
        self.depth += 1;
        let mut first = true;
        for k in keys {
            let checkpoint = out.len();
            if !first {
                out.push_str(",");
            }
            self.newline(out, self.depth);
            let key_text = k.to_js_string().expect("not a symbol");
            write_quoted(out, &key_text);
            out.push_str(":");
            if !self.indent.is_empty() {
                out.push_str(" ");
            }
            if self.write_value(ctx, out, value, &k)? {
                first = false;
            } else {
                out.rollback(checkpoint);
            }
        }
        self.depth -= 1;
        if !first {
            self.newline(out, self.depth);
        }
        out.push_str("}");
        Ok(())
    }
}

/// Write a JSON string literal, escaping what the grammar requires.
fn write_quoted(out: &mut impl Output, s: &JsStr) {
    out.push_unit(b'"' as u16);
    if s.is_latin1()
        && (0..s.len()).all(|i| matches!(s.unit(i),0x20..=0x21|0x23..=0x5b|0x5d..=0xff))
    {
        out.push_js_string(s);
        out.push_unit(0x22);
        return;
    }
    for i in 0..s.len() {
        let c = s.unit(i);
        match c {
            0x22 => out.push_str("\\\""),
            0x5C => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0C => out.push_str("\\f"),
            0x0A => out.push_str("\\n"),
            0x0D => out.push_str("\\r"),
            0x09 => out.push_str("\\t"),
            _ if c < 0x20 => {
                out.push_escape(c);
            }
            // A lone surrogate is escaped so the output stays well-formed.
            _ if (0xD800..0xE000).contains(&c) => {
                let paired = (0xD800..0xDC00).contains(&c)
                    && i + 1 < s.len()
                    && (0xDC00..0xE000).contains(&s.unit(i + 1));
                let trailing = (0xDC00..0xE000).contains(&c)
                    && i > 0
                    && (0xD800..0xDC00).contains(&s.unit(i - 1));
                if paired || trailing {
                    out.push_unit(c);
                } else {
                    out.push_escape(c);
                }
            }
            _ => out.push_unit(c),
        }
    }
    out.push_unit(b'"' as u16);
}
