//! `RegExp` and the `Symbol.match`/`replace`/`search`/`split` protocols.
//!
//! The pattern is compiled once, when the object is created, and shared by every
//! evaluation. `lastIndex` is an ordinary writable property, because script can
//! set it and a `g` or `y` pattern reads it back on each call.

use crate::context::Context;
use crate::gc::Gc;
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags, Property, RegExpData};
use crate::regexp::{self, Flags};
use crate::string::{JsStr, JsString, StringBuilder};
use crate::sys::prelude::*;
use crate::sys::Ptr;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    let base = ctx.intrinsics.object_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::Object, base));

    ctx.define_method(&proto, "exec", exec, 1, 0);
    ctx.define_method(&proto, "test", test, 1, 0);
    ctx.define_method(&proto, "toString", to_string, 0, 0);
    ctx.define_method(&proto, "compile", compile_method, 2, 0);

    ctx.define_accessor(&proto, "source", Some(get_source), None);
    ctx.define_accessor(&proto, "flags", Some(get_flags), None);
    for (name, magic) in [
        ("global", 0),
        ("ignoreCase", 1),
        ("multiline", 2),
        ("dotAll", 3),
        ("unicode", 4),
        ("sticky", 5),
        ("hasIndices", 6),
        ("unicodeSets", 7),
    ] {
        let f = ctx.new_native_function(get_flag, &format!("get {name}"), 0, magic);
        let key = PropKey::from_string(&ctx.intern(name));
        ctx.define_own(
            &proto,
            key,
            Property::accessor(Some(Value::Object(f)), None, PropFlags::CONFIGURABLE),
        );
    }

    for (sym, name, f, len) in [
        (
            WellKnownSymbol::Match,
            "[Symbol.match]",
            symbol_match as crate::object::NativeFn,
            1,
        ),
        (
            WellKnownSymbol::MatchAll,
            "[Symbol.matchAll]",
            symbol_match_all,
            1,
        ),
        (
            WellKnownSymbol::Replace,
            "[Symbol.replace]",
            symbol_replace,
            2,
        ),
        (WellKnownSymbol::Search, "[Symbol.search]", symbol_search, 1),
        (WellKnownSymbol::Split, "[Symbol.split]", symbol_split, 2),
    ] {
        let s = ctx.well_known.get(sym).clone();
        ctx.define_symbol_method(&proto, s, name, f, len, 0);
    }

    ctx.intrinsics.regexp_prototype = Some(proto.clone());
    let ctor = ctx.new_constructor("RegExp", constructor, 2, &proto, 0);
    ctx.define_method(&ctor, "escape", escape, 1, 0);
    super::install_species(ctx, &ctor);
    install_string_iterator(ctx);
}

/// `RegExp.escape`: quote a string so it matches itself literally.
fn escape(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let Some(Value::Str(s)) = args.first() else {
        return ctx.throw_type("RegExp.escape requires a string");
    };
    let text = s.to_string_lossy();
    let mut out = String::with_capacity(text.len());
    for (i, c) in text.chars().enumerate() {
        match c {
            // A leading identifier character is escaped numerically, so that
            // the result cannot be spliced into a larger pattern as a name.
            _ if i == 0 && (c.is_ascii_alphanumeric() || c == '_') => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            '^' | '$' | '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|'
            | '/' => {
                out.push('\\');
                out.push(c);
            }
            ',' | '-' | '=' | '<' | '>' | '#' | '&' | '!' | '%' | ':' | ';' | '@' | '~' | '\''
            | '"' | '`' => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\u{b}' => out.push_str("\\v"),
            '\u{c}' => out.push_str("\\f"),
            '\r' => out.push_str("\\r"),
            // The remaining format and line-separator characters have no short
            // escape, so they are spelled out.
            '\u{a0}' | '\u{feff}' | '\u{2028}' | '\u{2029}' => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            _ => out.push(c),
        }
    }
    Ok(Value::Str(ctx.intern(&out)))
}

impl Context {
    /// Build a `RegExp` object, compiling the pattern.
    pub fn new_regexp(&mut self, pattern: JsStr, flags: JsStr) -> JsResult<Value> {
        self.make_regexp(pattern, flags, false)
    }

    pub(crate) fn regexp_literal(&mut self, pattern: JsStr, flags: JsStr) -> JsResult<Value> {
        // A literal may share its immutable code, never its mutable lastIndex.
        if let Some((source, modifiers, program)) = &self.literal_program {
            if Ptr::ptr_eq(source, &pattern) && Ptr::ptr_eq(modifiers, &flags) {
                return self.instantiate_regexp(pattern, flags, program.clone());
            }
        }
        self.make_regexp(pattern, flags, true)
    }

    fn make_regexp(&mut self, pattern: JsStr, flags: JsStr, literal: bool) -> JsResult<Value> {
        let parsed = match Flags::parse(&flags) {
            Ok(f) => f,
            Err(e) => return Err(self.syntax_error(&e)),
        };
        let program = match regexp::compile(&pattern, parsed) {
            Ok(p) => Ptr::new(p),
            // The parser's message stands on its own, as upstream's does: a
            // script that compares messages should see exactly what it said.
            Err(e) => return Err(self.syntax_error(&e)),
        };
        if literal
            && pattern.len() <= 128
            && program.ops.len() <= 256
            && program.classes.len() <= 16
        {
            self.literal_program = Some((pattern.clone(), flags.clone(), program.clone()));
        }
        self.instantiate_regexp(pattern, flags, program)
    }

    fn instantiate_regexp(
        &mut self,
        pattern: JsStr,
        flags: JsStr,
        program: Ptr<regexp::Program>,
    ) -> JsResult<Value> {
        let proto = self.intrinsics.regexp_prototype.clone();
        let obj = self.alloc_object(JsObject::with_data(
            ClassId::RegExp,
            proto,
            ObjectData::RegExp(RegExpData {
                source: pattern,
                flags,
                program: Some(program),
                last_index: 0,
            }),
        ));
        // `lastIndex` is writable but neither enumerable nor configurable.
        self.define_own(
            &obj,
            PropKey::from_string(&self.intern("lastIndex")),
            Property::data(Value::Int(0), PropFlags::WRITABLE),
        );
        Ok(Value::Object(obj))
    }

    /// The compiled program and flags of a `RegExp`.
    fn regexp_parts(&mut self, v: &Value) -> JsResult<(Ptr<regexp::Program>, Flags, JsStr)> {
        let Value::Object(o) = v else {
            return self.throw_type("not a regular expression");
        };
        let parts = match &o.borrow().data {
            ObjectData::RegExp(r) => r
                .program
                .clone()
                .map(|p| (p, r.flags.clone(), r.source.clone())),
            _ => None,
        };
        match parts {
            Some((p, flags, source)) => {
                let f = Flags::parse(&flags).unwrap_or_default();
                Ok((p, f, source))
            }
            None => self.throw_type("not a regular expression"),
        }
    }

    /// `RegExpBuiltinExec`: run the pattern and build the result array.
    pub fn regexp_exec(&mut self, re: &Value, text: &JsStr) -> JsResult<Value> {
        self.match_regexp(re, text, true)
    }

    // test() still runs the matcher and updates lastIndex, but no capture
    // array, groups, indices or substrings can escape the boolean query.
    fn match_regexp(&mut self, re: &Value, text: &JsStr, materialize: bool) -> JsResult<Value> {
        let (program, flags, _) = self.regexp_parts(re)?;
        let last_index_key = PropKey::from_string(&self.intern("lastIndex"));

        // RegExpBuiltinExec performs Get and ToLength even when the
        // starting position will be reset to zero.
        let last = self.get_property(re, &last_index_key)?;
        let position = self.to_length(&last)?;
        let uses_index = flags.global || flags.sticky;
        let start = if uses_index { position as usize } else { 0 };
        if start > text.len() {
            if uses_index {
                self.set_property(re, &last_index_key, Value::Int(0), true)?;
            }
            return Ok(Value::Null);
        }

        let Some(caps) = regexp::exec(&program, text, start) else {
            if uses_index {
                self.set_property(re, &last_index_key, Value::Int(0), true)?;
            }
            return Ok(Value::Null);
        };

        let (match_start, match_end) = match (caps[0], caps[1]) {
            (Some(a), Some(b)) => (a, b),
            _ => return Ok(Value::Null),
        };
        if uses_index {
            self.set_property(re, &last_index_key, Value::number(match_end as f64), true)?;
        }

        if !materialize {
            return Ok(Value::Bool(true));
        }
        self.build_match_result(&program, text, &caps, match_start, flags.indices)
    }

    // Populate names in source order. An unmatched arm of a disjunction
    // must not overwrite a participating capture with the same name.
    fn match_groups(&mut self, program: &regexp::Program, values: &[Value]) -> Value {
        if !program.group_names.iter().skip(1).any(Option::is_some) {
            return Value::Undefined;
        }
        let g = self.new_object();
        g.borrow_mut().set_proto(None);
        for (i, name) in program.group_names.iter().enumerate().skip(1) {
            let Some(name) = name else { continue };
            let key = PropKey::from_string(name);
            let v = &values[i];
            if !v.is_undefined() || !g.borrow().has_own(&key) {
                self.define_own(&g, key, Property::data(v.clone(), PropFlags::C_W_E));
            }
        }
        Value::Object(g)
    }

    /// Assemble the array `exec` returns: the matched text, each group, and the
    /// `index`, `input` and `groups` properties.
    fn build_match_result(
        &mut self,
        program: &regexp::Program,
        text: &JsStr,
        caps: &[Option<usize>],
        match_start: usize,
        indices: bool,
    ) -> JsResult<Value> {
        let mut items = Vec::with_capacity(program.group_count + 1);
        for i in 0..=program.group_count {
            items.push(
                match (
                    caps.get(i * 2).copied().flatten(),
                    caps.get(i * 2 + 1).copied().flatten(),
                ) {
                    (Some(a), Some(b)) if b >= a => Value::Str(JsString::substring(text, a, b)),
                    // A group that did not participate reads as `undefined`.
                    _ => Value::Undefined,
                },
            );
        }
        let groups = self.match_groups(program, &items);
        let arr = self.new_array_from(items);

        self.define_value(
            &arr,
            "index",
            Value::number(match_start as f64),
            PropFlags::C_W_E,
        );
        self.define_value(&arr, "input", Value::Str(text.clone()), PropFlags::C_W_E);

        self.define_value(&arr, "groups", groups, PropFlags::C_W_E);

        // The `d` flag adds an `indices` array parallel to the groups.
        if indices {
            let mut pairs = Vec::with_capacity(program.group_count + 1);
            for i in 0..=program.group_count {
                pairs.push(
                    match (
                        caps.get(i * 2).copied().flatten(),
                        caps.get(i * 2 + 1).copied().flatten(),
                    ) {
                        (Some(a), Some(b)) => {
                            let p = self.new_array_from(vec![
                                Value::number(a as f64),
                                Value::number(b as f64),
                            ]);
                            Value::Object(p)
                        }
                        _ => Value::Undefined,
                    },
                );
            }
            let groups = self.match_groups(program, &pairs);
            let idx = self.new_array_from(pairs);
            self.define_value(&idx, "groups", groups, PropFlags::C_W_E);
            self.define_value(&arr, "indices", Value::Object(idx), PropFlags::C_W_E);
        }

        Ok(Value::Object(arr))
    }
}

fn constructor(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let pattern = args.first().cloned().unwrap_or(Value::Undefined);
    let flags_arg = args.get(1).cloned().unwrap_or(Value::Undefined);

    let proto = ctx.prototype_from_new_target(ctx.intrinsics.regexp_prototype.clone())?;
    // `RegExp(re)` reuses the source, and `RegExp(re, f)` replaces the flags.
    let (source, flags) = if let Value::Object(o) = &pattern {
        let existing = match &o.borrow().data {
            ObjectData::RegExp(r) => Some((r.source.clone(), r.flags.clone())),
            _ => None,
        };
        match existing {
            Some((s, f)) => {
                let flags = if flags_arg.is_undefined() {
                    f
                } else {
                    ctx.to_js_string(&flags_arg)?
                };
                (s, flags)
            }
            None => (
                ctx.to_js_string(&pattern)?,
                if flags_arg.is_undefined() {
                    JsString::empty()
                } else {
                    ctx.to_js_string(&flags_arg)?
                },
            ),
        }
    } else {
        let source = if pattern.is_undefined() {
            JsString::empty()
        } else {
            ctx.to_js_string(&pattern)?
        };
        let flags = if flags_arg.is_undefined() {
            JsString::empty()
        } else {
            ctx.to_js_string(&flags_arg)?
        };
        (source, flags)
    };
    let result = ctx.new_regexp(source, flags)?;
    if let Value::Object(obj) = &result {
        obj.borrow_mut().set_proto(proto);
    }
    Ok(result)
}

/// `RegExp.prototype.compile`, which replaces the pattern in place.
fn compile_method(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let replacement = constructor(ctx, this, args, 0)?;
    let (Value::Object(target), Value::Object(source)) = (this, &replacement) else {
        return ctx.throw_type("not a regular expression");
    };
    let data = match &source.borrow().data {
        ObjectData::RegExp(r) => Some(RegExpData {
            source: r.source.clone(),
            flags: r.flags.clone(),
            program: r.program.clone(),
            last_index: 0,
        }),
        _ => None,
    };
    if let Some(d) = data {
        target.borrow_mut().data = ObjectData::RegExp(d);
    }
    ctx.set_property(
        this,
        &PropKey::from_string(&ctx.intern("lastIndex")),
        Value::Int(0),
        false,
    )?;
    Ok(this.clone())
}

pub(crate) fn exec(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    ctx.regexp_exec(this, &text)
}

pub(crate) fn test(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let r = ctx.match_regexp(this, &text, false)?;
    Ok(Value::Bool(!r.is_null()))
}

fn to_string(ctx: &mut Context, this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let source = ctx.get_property(this, &PropKey::from_string(&ctx.intern("source")))?;
    let flags = ctx.get_property(this, &PropKey::from_string(&ctx.intern("flags")))?;
    let source = ctx.to_js_string(&source)?;
    let flags = ctx.to_js_string(&flags)?;
    let text = format!("/{}/{}", source.to_string_lossy(), flags.to_string_lossy());
    Ok(Value::Str(ctx.intern(&text)))
}

fn regexp_data(ctx: &mut Context, this: &Value) -> JsResult<(JsStr, JsStr)> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a regular expression");
    };
    let d = match &o.borrow().data {
        ObjectData::RegExp(r) => Some((r.source.clone(), r.flags.clone())),
        _ => None,
    };
    match d {
        Some(d) => Ok(d),
        None => ctx.throw_type("not a regular expression"),
    }
}

fn get_source(ctx: &mut Context, this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let (source, _) = regexp_data(ctx, this)?;
    // An empty pattern reports `(?:)` so that the result still round-trips.
    Ok(Value::Str(if source.is_empty() {
        ctx.intern("(?:)")
    } else {
        source
    }))
}

fn get_flags(ctx: &mut Context, this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let (_, flags) = regexp_data(ctx, this)?;
    Ok(Value::Str(flags))
}

fn get_flag(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let (_, flags) = regexp_data(ctx, this)?;
    let f = Flags::parse(&flags).unwrap_or_default();
    Ok(Value::Bool(match magic {
        0 => f.global,
        1 => f.ignore_case,
        2 => f.multiline,
        3 => f.dot_all,
        4 => f.unicode,
        5 => f.sticky,
        6 => f.indices,
        _ => f.unicode_sets,
    }))
}

// ---------------------------------------------------------------------------
// The `Symbol.*` protocols
// ---------------------------------------------------------------------------

/// Whether a regular expression object has the `g` flag.
fn is_global(ctx: &mut Context, re: &Value) -> JsResult<bool> {
    let v = ctx.get_property(re, &PropKey::from_string(&ctx.intern("global")))?;
    Ok(v.to_boolean())
}

fn reset_last_index(ctx: &mut Context, re: &Value) -> JsResult<()> {
    ctx.set_property(
        re,
        &PropKey::from_string(&ctx.intern("lastIndex")),
        Value::Int(0),
        true,
    )
}

fn symbol_match(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    if !is_global(ctx, this)? {
        return ctx.regexp_exec(this, &text);
    }
    // A global match collects every matched substring rather than the groups.
    reset_last_index(ctx, this)?;
    let mut out = Vec::new();
    loop {
        let r = ctx.regexp_exec(this, &text)?;
        if r.is_null() {
            break;
        }
        let m = ctx.get_property(&r, &PropKey::Index(0))?;
        let s = ctx.to_js_string(&m)?;
        // An empty match would otherwise never advance `lastIndex`.
        if s.is_empty() {
            advance_last_index(ctx, this, &text)?;
        }
        out.push(Value::Str(s));
    }
    if out.is_empty() {
        return Ok(Value::Null);
    }
    Ok(Value::Object(ctx.new_array_from(out)))
}

/// Move `lastIndex` past an empty match, by a whole code point under `u`.
fn advance_last_index(ctx: &mut Context, re: &Value, text: &JsStr) -> JsResult<()> {
    let key = PropKey::from_string(&ctx.intern("lastIndex"));
    let v = ctx.get_property(re, &key)?;
    let i = ctx.to_length(&v)? as usize;
    let unicode = ctx
        .get_property(re, &PropKey::from_string(&ctx.intern("unicode")))?
        .to_boolean();
    let step = if unicode {
        text.code_point_at(i).map(|(_, w)| w).unwrap_or(1)
    } else {
        1
    };
    ctx.set_property(re, &key, Value::number((i + step) as f64), true)
}

fn symbol_search(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    // `search` ignores and preserves `lastIndex`.
    let key = PropKey::from_string(&ctx.intern("lastIndex"));
    let saved = ctx.get_property(this, &key)?;
    ctx.set_property(this, &key, Value::Int(0), true)?;
    let r = ctx.regexp_exec(this, &text)?;
    ctx.set_property(this, &key, saved, true)?;
    if r.is_null() {
        return Ok(Value::Int(-1));
    }
    ctx.get_property(&r, &PropKey::from_string(&ctx.intern("index")))
}

fn symbol_replace(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let replacement = args.get(1).cloned().unwrap_or(Value::Undefined);
    let functional = ctx.is_callable(&replacement);
    let replacement_str = if functional {
        JsString::empty()
    } else {
        ctx.to_js_string(&replacement)?
    };

    let global = is_global(ctx, this)?;
    if global {
        reset_last_index(ctx, this)?;
    }

    let mut out = StringBuilder::new();
    let mut copied = 0usize;
    loop {
        let r = ctx.regexp_exec(this, &text)?;
        if r.is_null() {
            break;
        }
        let index = ctx.get_property(&r, &PropKey::from_string(&ctx.intern("index")))?;
        let at = ctx.to_length(&index)? as usize;
        let matched = ctx.get_property(&r, &PropKey::Index(0))?;
        let matched = ctx.to_js_string(&matched)?;

        // A match before the copy point can happen when script has moved
        // `lastIndex` backwards; skip it rather than emitting text twice.
        if at >= copied {
            out.push_js_slice(&text, copied, at);
            if functional {
                let mut call_args = Vec::new();
                let count = ctx.length_of(&r)?;
                for i in 0..count {
                    call_args.push(ctx.get_property(&r, &PropKey::Index(i as u32))?);
                }
                call_args.push(Value::number(at as f64));
                call_args.push(Value::Str(text.clone()));
                let v = ctx.call(replacement.clone(), Value::Undefined, &call_args)?;
                let v = ctx.to_js_string(&v)?;
                out.push_js_string(&v);
            } else {
                expand(ctx, &mut out, &replacement_str, &r, &text, at, &matched)?;
            }
            copied = at + matched.len();
        }

        if !global {
            break;
        }
        if matched.is_empty() {
            advance_last_index(ctx, this, &text)?;
        }
    }
    out.push_js_slice(&text, copied.min(text.len()), text.len());
    Ok(Value::Str(out.finish()))
}

/// Expand `$1`, `$<name>`, `` $` ``, `$'`, `$&` and `$$` in a replacement.
fn expand(
    ctx: &mut Context,
    out: &mut StringBuilder,
    template: &JsStr,
    result: &Value,
    subject: &JsStr,
    at: usize,
    matched: &JsStr,
) -> JsResult<()> {
    let mut i = 0;
    while i < template.len() {
        let c = template.unit(i);
        if c != b'$' as u16 || i + 1 >= template.len() {
            out.push_unit(c);
            i += 1;
            continue;
        }
        let next = template.unit(i + 1);
        match next as u8 {
            b'$' => {
                out.push_unit(b'$' as u16);
                i += 2;
            }
            b'&' => {
                out.push_js_string(matched);
                i += 2;
            }
            b'`' => {
                out.push_js_slice(subject, 0, at);
                i += 2;
            }
            b'\'' => {
                out.push_js_slice(subject, at + matched.len(), subject.len());
                i += 2;
            }
            b'<' => {
                // `$<name>` refers to a named group.
                let mut j = i + 2;
                let mut name = String::new();
                while j < template.len() && template.unit(j) != b'>' as u16 {
                    if let Some(c) = char::from_u32(template.unit(j) as u32) {
                        name.push(c);
                    }
                    j += 1;
                }
                if j >= template.len() {
                    // No closing `>`: the text is literal.
                    out.push_unit(c);
                    i += 1;
                    continue;
                }
                let groups =
                    ctx.get_property(result, &PropKey::from_string(&ctx.intern("groups")))?;
                if groups.is_undefined() {
                    out.push_unit(c);
                    i += 1;
                    continue;
                }
                let key = PropKey::from_string(&ctx.intern(&name));
                let v = ctx.get_property(&groups, &key)?;
                if !v.is_undefined() {
                    let s = ctx.to_js_string(&v)?;
                    out.push_js_string(&s);
                }
                i = j + 1;
            }
            b'0'..=b'9' => {
                // One or two digits, preferring the longer group number that
                // actually exists.
                let count = ctx.length_of(result)? as usize;
                let d1 = (next as u8 - b'0') as usize;
                let mut n = d1;
                let mut width = 2;
                if i + 2 < template.len() {
                    let d2 = template.unit(i + 2);
                    if (b'0' as u16..=b'9' as u16).contains(&d2) {
                        let two = d1 * 10 + (d2 as u8 - b'0') as usize;
                        if two >= 1 && two < count {
                            n = two;
                            width = 3;
                        }
                    }
                }
                if n >= 1 && n < count {
                    let v = ctx.get_property(result, &PropKey::Index(n as u32))?;
                    if !v.is_undefined() {
                        let s = ctx.to_js_string(&v)?;
                        out.push_js_string(&s);
                    }
                    i += width;
                } else {
                    out.push_unit(c);
                    i += 1;
                }
            }
            _ => {
                out.push_unit(c);
                i += 1;
            }
        }
    }
    Ok(())
}

fn symbol_split(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let limit = match args.get(1) {
        Some(v) if !v.is_undefined() => ctx.to_uint32(v)? as usize,
        _ => usize::MAX,
    };
    if limit == 0 {
        return Ok(Value::Object(ctx.new_array_from(Vec::new())));
    }

    let (program, flags, _) = ctx.regexp_parts(this)?;
    let mut out: Vec<Value> = Vec::new();
    let mut last = 0usize;
    let mut pos = 0usize;

    // An empty subject splits into one piece unless the pattern matches it.
    if text.is_empty() {
        if regexp::exec(&program, &text, 0).is_none() {
            out.push(Value::Str(text));
        }
        return Ok(Value::Object(ctx.new_array_from(out)));
    }

    while pos < text.len() {
        let Some(caps) = regexp::exec(&program, &text, pos) else {
            break;
        };
        let (a, b) = match (caps[0], caps[1]) {
            (Some(a), Some(b)) => (a, b),
            _ => break,
        };
        // An empty match at the current position would not advance.
        if b == last {
            pos = if flags.unicode {
                pos + text.code_point_at(pos).map(|(_, w)| w).unwrap_or(1)
            } else {
                pos + 1
            };
            continue;
        }
        out.push(Value::Str(JsString::substring(&text, last, a)));
        if out.len() >= limit {
            return Ok(Value::Object(ctx.new_array_from(out)));
        }
        // Captured groups are interleaved with the pieces.
        for i in 1..=program.group_count {
            let v = match (
                caps.get(i * 2).copied().flatten(),
                caps.get(i * 2 + 1).copied().flatten(),
            ) {
                (Some(x), Some(y)) if y >= x => Value::Str(JsString::substring(&text, x, y)),
                _ => Value::Undefined,
            };
            out.push(v);
            if out.len() >= limit {
                return Ok(Value::Object(ctx.new_array_from(out)));
            }
        }
        last = b;
        pos = if b == a { b + 1 } else { b };
    }
    out.push(Value::Str(JsString::substring(&text, last, text.len())));
    Ok(Value::Object(ctx.new_array_from(out)))
}

// ---------------------------------------------------------------------------
// `Symbol.matchAll` and its iterator
// ---------------------------------------------------------------------------

fn symbol_match_all(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    let (_, flags, source) = ctx.regexp_parts(this)?;
    // The iterator works on its own copy, so advancing it does not disturb the
    // original's `lastIndex`.
    let clone = ctx.new_regexp(source, ctx.intern(&flags.to_string()))?;
    if flags.global || flags.sticky {
        let key = PropKey::from_string(&ctx.intern("lastIndex"));
        let v = ctx.get_property(this, &key)?;
        ctx.set_property(&clone, &key, v, true)?;
    }

    let proto = ctx.intrinsics.regexp_string_iterator_prototype.clone();
    let it = ctx.alloc_object(JsObject::with_data(
        ClassId::RegExpStringIterator,
        proto,
        ObjectData::None,
    ));
    ctx.define_value(&it, "__regexp", clone, PropFlags::NONE);
    ctx.define_value(&it, "__text", Value::Str(text), PropFlags::NONE);
    ctx.define_value(&it, "__global", Value::Bool(flags.global), PropFlags::NONE);
    ctx.define_value(&it, "__done", Value::Bool(false), PropFlags::WRITABLE);
    Ok(Value::Object(it))
}

fn install_string_iterator(ctx: &mut Context) {
    let base = ctx.intrinsics.iterator_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::RegExpStringIterator, base));
    ctx.define_method(&proto, "next", match_all_next, 0, 0);
    super::set_to_string_tag(ctx, &proto, "RegExp String Iterator");
    ctx.intrinsics.regexp_string_iterator_prototype = Some(proto);
}

fn match_all_next(ctx: &mut Context, this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let done_key = PropKey::from_string(&ctx.intern("__done"));
    if ctx.get_property(this, &done_key)?.to_boolean() {
        return ctx.iter_result(Value::Undefined, true);
    }
    let re = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__regexp")))?;
    let text = ctx.get_property(this, &PropKey::from_string(&ctx.intern("__text")))?;
    let global = ctx
        .get_property(this, &PropKey::from_string(&ctx.intern("__global")))?
        .to_boolean();
    let text = ctx.to_js_string(&text)?;

    let r = ctx.regexp_exec(&re, &text)?;
    if r.is_null() {
        ctx.set_property(this, &done_key, Value::Bool(true), true)?;
        return ctx.iter_result(Value::Undefined, true);
    }
    // A non-global pattern yields exactly one result.
    if !global {
        ctx.set_property(this, &done_key, Value::Bool(true), true)?;
    } else {
        let m = ctx.get_property(&r, &PropKey::Index(0))?;
        let s = ctx.to_js_string(&m)?;
        if s.is_empty() {
            advance_last_index(ctx, &re, &text)?;
        }
    }
    ctx.iter_result(r, false)
}

/// Keeps the handle type named in the signatures above referenced.
const _: Option<Gc<JsObject>> = None;
