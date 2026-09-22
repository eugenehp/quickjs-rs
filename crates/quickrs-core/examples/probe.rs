use quickrs_core::context::Context;
fn main() {
    let mut ctx = Context::new();
    for src in [
        "typeof Promise",
        "typeof Promise.resolve",
        "var p = Promise.resolve(1); typeof p",
        "var r = 'none'; Promise.resolve(1).then(function (v) { r = 'got' + v; }); r",
    ] {
        match ctx.eval(src) {
            Ok(v) => println!("{src:60} => {}", ctx.to_rust_string(&v).unwrap()),
            Err(e) => println!("{src:60} => ERR {}", ctx.format_exception(&e)),
        }
    }
    println!("pending jobs: {}", ctx.has_pending_jobs());
    match ctx.run_jobs() {
        Ok(()) => println!("jobs ran"),
        Err(e) => println!("job error: {}", ctx.format_exception(&e)),
    }
    match ctx.eval("r") {
        Ok(v) => println!("after jobs r = {}", ctx.to_rust_string(&v).unwrap()),
        Err(e) => println!("ERR {}", ctx.format_exception(&e)),
    }
}
