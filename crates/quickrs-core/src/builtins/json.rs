//! `JSON.parse` and `JSON.stringify`.

use crate::context::Context;
use crate::gc::Gc;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags, Property};
use crate::string::{JsStr, JsString, StringBuilder};
use crate::sys::prelude::*;
use crate::sys::HashSet;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    let json = ctx.new_object();
    let global = ctx.global();
    ctx.define_value(&global, "JSON", Value::Object(json.clone()), PropFlags::C_W);
    super::set_to_string_tag(ctx, &json, "JSON");

    ctx.define_method(&json, "parse", parse, 2, 0);
    ctx.define_method(&json, "stringify", stringify, 3, 0);
}

// ---------------------------------------------------------------------------
// JSON.parse
// ---------------------------------------------------------------------------

fn parse(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let mut p = JsonParser {
        units: text.to_utf16(),
        pos: 0,
    };
    p.skip_whitespace();
    let value = p.parse_value(ctx)?;
    p.skip_whitespace();
    if p.pos != p.units.len() {
        return Err(ctx.syntax_error("unexpected trailing characters in JSON"));
    }

    // A reviver walks the result bottom-up, replacing each value.
    let reviver = args.get(1).cloned().unwrap_or(Value::Undefined);
    if ctx.is_callable(&reviver) {
        let holder = ctx.new_object();
        let empty = JsString::empty();
        ctx.define_own(
            &holder,
            PropKey::from_string(&empty),
            Property::data(value, PropFlags::C_W_E),
        );
        return revive(ctx, &holder, &PropKey::from_string(&empty), &reviver);
    }
    Ok(value)
}

/// `InternalizeJSONProperty`.
fn revive(
    ctx: &mut Context,
    holder: &Gc<JsObject>,
    key: &PropKey,
    reviver: &Value,
) -> JsResult<Value> {
    let holder_value = Value::Object(holder.clone());
    let value = ctx.get_object_property(holder, key, &holder_value)?;
    if let Value::Object(obj) = &value {
        let names = crate::object::OwnKeyNames {
            length: ctx.names.length.clone(),
        };
        let keys = obj.borrow().own_keys(&names);
        for k in keys {
            if k.is_symbol() {
                continue;
            }
            // `length` is synthesised for arrays and must not be revived.
            if matches!(&k, PropKey::Str(s) if s.eq_str("length")) && obj.borrow().array().is_some()
            {
                continue;
            }
            let revived = revive(ctx, obj, &k, reviver)?;
            if revived.is_undefined() {
                ctx.delete_property(obj, &k, false)?;
            } else {
                ctx.define_own(obj, k, Property::data(revived, PropFlags::C_W_E));
            }
        }
    }
    let key_value = key.to_value();
    ctx.call(reviver.clone(), holder_value, &[key_value, value])
}

struct JsonParser {
    units: Vec<u16>,
    pos: usize,
}

impl JsonParser {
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

    fn parse_value(&mut self, ctx: &mut Context) -> JsResult<Value> {
        self.skip_whitespace();
        let Some(c) = self.peek() else {
            return Err(ctx.syntax_error("unexpected end of JSON input"));
        };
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
        self.eat(b'-');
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
            items.push(self.parse_value(ctx)?);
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

    fn parse_object(&mut self, ctx: &mut Context) -> JsResult<Value> {
        self.pos += 1; // `{`
        let obj = ctx.new_object();
        self.skip_whitespace();
        if self.eat(b'}') {
            return Ok(Value::Object(obj));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string(ctx)?;
            self.skip_whitespace();
            if !self.eat(b':') {
                return Err(ctx.syntax_error("expected ':' in JSON"));
            }
            let value = self.parse_value(ctx)?;
            ctx.define_own(
                &obj,
                PropKey::from_string(&key),
                Property::data(value, PropFlags::C_W_E),
            );
            self.skip_whitespace();
            if self.eat(b',') {
                continue;
            }
            if self.eat(b'}') {
                return Ok(Value::Object(obj));
            }
            return Err(ctx.syntax_error("expected ',' or '}' in JSON"));
        }
    }
}

// ---------------------------------------------------------------------------
// JSON.stringify
// ---------------------------------------------------------------------------

fn stringify(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let value = args.first().cloned().unwrap_or(Value::Undefined);
    let replacer = args.get(1).cloned().unwrap_or(Value::Undefined);
    let mut space = args.get(2).cloned().unwrap_or(Value::Undefined);
    // A `Number` or `String` wrapper is unwrapped first; any other object is
    // ignored.
    if let Value::Object(o) = &space {
        let class = o.borrow().class;
        let inner = match &o.borrow().data {
            crate::object::ObjectData::Primitive(v) => Some(v.clone()),
            _ => None,
        };
        space = match (class, inner) {
            (ClassId::Number, Some(v)) => Value::number(ctx.to_number(&v)?),
            (ClassId::String, Some(v)) => Value::Str(ctx.to_js_string(&v)?),
            _ => Value::Undefined,
        };
    }

    // The indent is either a repeated space count or a literal string, capped
    // at ten in both cases.
    let indent = if space.is_number() {
        let n = ctx.to_integer_or_infinity(&space)?.clamp(0.0, 10.0) as usize;
        " ".repeat(n)
    } else if space.is_string() {
        let s = ctx.to_js_string(&space)?.to_string_lossy();
        s.chars().take(10).collect()
    } else {
        String::new()
    };

    // A replacer is either a function or an allow-list of keys.
    let (replacer_fn, allow_list) = if ctx.is_callable(&replacer) {
        (Some(replacer.clone()), None)
    } else if matches!(&replacer, Value::Object(o) if o.borrow().class == ClassId::Array) {
        let items = ctx.array_like_to_vec(&replacer)?;
        let mut keys = Vec::new();
        for item in items {
            if item.is_string() || item.is_number() {
                keys.push(ctx.to_js_string(&item)?.to_string_lossy());
            }
        }
        (None, Some(keys))
    } else {
        (None, None)
    };

    let mut state = Stringifier {
        indent,
        replacer: replacer_fn,
        allow_list,
        stack: HashSet::new(),
        depth: 0,
    };

    // The value is wrapped in a holder so a top-level replacer sees key "".
    let holder = ctx.new_object();
    let empty = JsString::empty();
    ctx.define_own(
        &holder,
        PropKey::from_string(&empty),
        Property::data(value, PropFlags::C_W_E),
    );
    let mut out = StringBuilder::new();
    let wrote = state.write_value(
        ctx,
        &mut out,
        &Value::Object(holder),
        &PropKey::from_string(&empty),
    )?;
    Ok(if wrote {
        Value::Str(out.finish())
    } else {
        // A value that serialises to nothing -- `undefined`, a function, a
        // symbol -- makes the whole call return `undefined`.
        Value::Undefined
    })
}

struct Stringifier {
    indent: String,
    replacer: Option<Value>,
    allow_list: Option<Vec<String>>,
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
        let mut value = ctx.get_property(holder, key)?;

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
                ObjectData::Primitive(p) => Some(p.clone()),
                _ => None,
            };
            if let Some(p) = inner {
                value = match p {
                    Value::Str(_) => Value::Str(ctx.to_js_string(&p)?),
                    Value::Int(_) | Value::Float(_) => Value::number(ctx.to_number(&p)?),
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
            Value::Int(_) | Value::Float(_) => {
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
                let is_array = o.borrow().class == ClassId::Array;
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
            out.push_str(&self.indent);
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
            Some(list) => list
                .iter()
                .map(|k| PropKey::from_string(&ctx.intern(k)))
                .collect(),
            // Through `[[OwnPropertyKeys]]`, so a proxy's trap runs and its
            // result is validated.
            None => ctx
                .own_property_keys(obj)?
                .into_iter()
                .filter(|k| !k.is_symbol())
                .collect(),
        };

        out.push_str("{");
        self.depth += 1;
        let mut first = true;
        for k in keys {
            if self.allow_list.is_none() {
                let enumerable = obj
                    .borrow()
                    .get_own(&k)
                    .is_some_and(|p| p.flags.enumerable());
                if !enumerable {
                    continue;
                }
            }
            // Serialise into a scratch buffer so a key with no JSON form can be
            // dropped along with its separator.
            let mut scratch = StringBuilder::new();
            if !self.write_value(ctx, &mut scratch, value, &k)? {
                continue;
            }
            if !first {
                out.push_str(",");
            }
            first = false;
            self.newline(out, self.depth);
            let key_text = k.to_js_string().expect("not a symbol");
            write_quoted(out, &key_text);
            out.push_str(":");
            if !self.indent.is_empty() {
                out.push_str(" ");
            }
            out.push_js_string(&scratch.finish());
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
fn write_quoted(out: &mut StringBuilder, s: &JsStr) {
    out.push_unit(b'"' as u16);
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
                out.push_str(&format!("\\u{c:04x}"));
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
                    out.push_str(&format!("\\u{c:04x}"));
                }
            }
            _ => out.push_unit(c),
        }
    }
    out.push_unit(b'"' as u16);
}
