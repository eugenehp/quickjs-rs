//! Run a script with nothing but `print`, so the engine can be measured on a
//! target the `qjs` shell cannot be built for.
//!
//!     cargo run -p quickrs-core --release --example runjs -- script.js
//!     cargo build -p quickrs-core --release --example runjs --target wasm32-wasip1
use quickrs_core::context::Context;
use quickrs_core::value::{JsResult, Value};

fn print(ctx: &mut Context, _this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let mut out = String::new();
    for (i, a) in args.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&ctx.to_rust_string(a)?);
    }
    println!("{out}");
    Ok(Value::Undefined)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("a script to run");
    let src = std::fs::read_to_string(&path).expect("the script reads");
    let mut ctx = Context::new();
    let global = ctx.global();
    ctx.define_method(&global, "print", print, 1, 0);
    // `scriptArgs`, which the benchmark uses to select cases.
    let rest: Vec<Value> = core::iter::once(path.clone())
        .chain(args)
        .map(|a| Value::Str(ctx.intern(&a)))
        .collect();
    let arr = ctx.new_array_from(rest);
    ctx.define_value(
        &global,
        "scriptArgs",
        Value::Object(arr),
        quickrs_core::object::PropFlags::C_W,
    );
    if let Err(e) = ctx.eval(&src) {
        eprintln!("{}", ctx.format_exception(&e));
        std::process::exit(1);
    }
    if let Err(e) = ctx.run_jobs() {
        eprintln!("{}", ctx.format_exception(&e));
        std::process::exit(1);
    }
}
