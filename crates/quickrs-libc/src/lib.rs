//! Host integration: the `std` and `os` modules, and the globals a script
//! expects from a command-line engine.
//!
//! Counterpart to upstream's `quickjs-libc.c`. Everything here needs a host, so
//! the crate is `std`-only; the engine itself stays `no_std`-capable.

use quickrs_core::context::Context;
use quickrs_core::object::PropFlags;
use quickrs_core::value::{JsResult, PropKey, Value};
use std::io::{Read, Write};

pub mod bjson;
pub mod loader;
pub mod os;
pub mod std_module;
pub mod worker;

pub use loader::FileLoader;

/// Install `print`, `console` and the `std`/`os` module objects.
///
/// The two modules are also exposed as globals, which is what upstream's
/// `--std` flag does and what its own test suite relies on.
pub fn install(ctx: &mut Context) {
    let global = ctx.global();
    ctx.define_method(&global, "print", print, 1, 0);
    // `gc` is a global of the `qjs` shell, not of the engine, and the tests
    // call it directly.
    ctx.define_method(&global, "gc", collect_garbage, 0, 0);

    let console = ctx.new_object();
    ctx.define_method(&console, "log", print, 1, 0);
    ctx.define_method(&console, "info", print, 1, 0);
    ctx.define_method(&console, "warn", print_err, 1, 0);
    ctx.define_method(&console, "error", print_err, 1, 0);
    ctx.define_method(&console, "debug", print, 1, 0);
    ctx.define_value(&global, "console", Value::Object(console), PropFlags::C_W);

    let std = std_module::build(ctx);
    ctx.define_value(&global, "std", Value::Object(std), PropFlags::C_W);
    let os = os::build(ctx);
    ctx.define_value(&global, "os", Value::Object(os.clone()), PropFlags::C_W);

    // `import * as std from "qjs:std"` resolves to the same objects, which is
    // how upstream exposes them to module code.
    let std_ns = ctx.global();
    let std_value = ctx
        .get_property(
            &Value::Object(std_ns),
            &PropKey::from_string(&ctx.intern("std")),
        )
        .unwrap_or(Value::Undefined);
    if let Value::Object(s) = std_value {
        ctx.register_native_module("qjs:std", s);
    }
    ctx.register_native_module("qjs:os", os);
    let bjson = bjson::build(ctx);
    ctx.register_native_module("qjs:bjson", bjson);

    // `scriptArgs` starts out as the raw process arguments; a host that knows
    // which of them belong to the script replaces it with `set_script_args`.
    let args: Vec<String> = std::env::args().collect();
    set_script_args(ctx, &args);
}

/// Render the arguments the way `print` does: space-separated, newline
/// terminated.
fn format_args(ctx: &mut Context, args: &[Value]) -> JsResult<String> {
    let mut out = String::new();
    for (i, a) in args.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&display(ctx, a)?);
    }
    Ok(out)
}

/// A readable rendering of a value, which for an object shows its contents
/// rather than `[object Object]`.
pub fn display(ctx: &mut Context, v: &Value) -> JsResult<String> {
    display_depth(ctx, v, 0)
}

fn display_depth(ctx: &mut Context, v: &Value, depth: usize) -> JsResult<String> {
    // A string nested inside an object is quoted; a top-level one is not.
    if let Value::Str(s) = v {
        return Ok(if depth == 0 {
            s.to_string_lossy()
        } else {
            format!("\"{}\"", s.to_string_lossy())
        });
    }
    if depth > 4 {
        return Ok("...".to_string());
    }
    let Value::Object(o) = v else {
        return ctx.to_rust_string(v);
    };
    if ctx.is_callable(v) {
        let name = ctx.get_property(v, &PropKey::from_string(&ctx.intern("name")))?;
        let name = ctx.to_rust_string(&name)?;
        return Ok(if name.is_empty() {
            "function".to_string()
        } else {
            format!("function {name}()")
        });
    }
    let is_array = o.borrow().array().is_some();
    if is_array {
        let len = ctx.length_of(v)?;
        let mut parts = Vec::new();
        for i in 0..len.min(100) {
            let item = ctx.get_property(v, &PropKey::Index(i as u32))?;
            parts.push(display_depth(ctx, &item, depth + 1)?);
        }
        if len > 100 {
            parts.push(format!("... {} more", len - 100));
        }
        return Ok(format!("[ {} ]", parts.join(", ")));
    }
    // An object with a custom `toString` uses it.
    let tag = ctx.to_rust_string(v);
    if let Ok(t) = &tag {
        if t != "[object Object]" && !t.starts_with("[object ") {
            return Ok(t.clone());
        }
    }
    let keys = ctx.own_property_keys(o)?;
    let mut parts = Vec::new();
    for k in keys {
        if k.is_symbol() {
            continue;
        }
        let enumerable = ctx
            .get_own_property(o, &k)?
            .is_some_and(|p| p.flags.enumerable());
        if !enumerable {
            continue;
        }
        let item = ctx.get_object_property(o, &k, v)?;
        let name = k
            .to_js_string()
            .map(|s| s.to_string_lossy())
            .unwrap_or_default();
        parts.push(format!("{name}: {}", display_depth(ctx, &item, depth + 1)?));
    }
    Ok(if parts.is_empty() {
        "{}".to_string()
    } else {
        format!("{{ {} }}", parts.join(", "))
    })
}

fn print(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = format_args(ctx, args)?;
    let mut out = std::io::stdout();
    let _ = writeln!(out, "{text}");
    let _ = out.flush();
    Ok(Value::Undefined)
}

fn print_err(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let text = format_args(ctx, args)?;
    let _ = writeln!(std::io::stderr(), "{text}");
    Ok(Value::Undefined)
}

/// Read a whole file, for the loader and for `std.loadFile`.
pub fn read_file(path: &str) -> std::io::Result<String> {
    let mut s = String::new();
    std::fs::File::open(path)?.read_to_string(&mut s)?;
    Ok(s)
}

/// `gc()`: run a collection now.
fn collect_garbage(ctx: &mut Context, _t: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    ctx.heap.collect();
    Ok(Value::Undefined)
}

/// Set `scriptArgs`: the script's name followed by its own arguments.
pub fn set_script_args(ctx: &mut Context, args: &[String]) {
    // A worker's module specifier is relative to the script that starts it,
    // which is the first argument -- the same thing an `import` resolves
    // against.
    if let Some(first) = args.first() {
        if let Some(dir) = std::path::Path::new(first).parent() {
            worker::set_base_dir(dir.to_path_buf());
        }
    }
    let values: Vec<Value> = args.iter().map(|a| Value::Str(ctx.intern(a))).collect();
    let arr = ctx.new_array_from(values);
    let global = ctx.global();
    ctx.define_value(&global, "scriptArgs", Value::Object(arr), PropFlags::C_W);
}
