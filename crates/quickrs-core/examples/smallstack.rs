//! Parsing, compiling and running on a target whose stack is kilobytes, not
//! megabytes.
//!
//!     cargo run -p quickrs-core --example smallstack
fn main() {
    for headroom in [4 * 1024usize, 16 * 1024, 64 * 1024, 512 * 1024] {
        let mut ctx = quickrs_core::context::Context::new();
        ctx.set_stack_headroom(headroom);
        let say = |ctx: &mut quickrs_core::context::Context, src: &str| match ctx.eval(src) {
            Ok(v) => ctx.to_rust_string(&v).unwrap_or_else(|_| "?".into()),
            Err(e) => ctx.format_exception(&e),
        };
        let one = say(&mut ctx, "(1)");
        let mut depth = |make: &dyn Fn(usize) -> String| {
            let (mut lo, mut hi) = (0usize, 1 << 16);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                match ctx.eval(&make(mid)) {
                    Ok(_) => lo = mid,
                    Err(_) => hi = mid - 1,
                }
            }
            lo
        };
        let parens = depth(&|n| format!("{}1{}", "(".repeat(n), ")".repeat(n)));
        let arrays = depth(&|n| format!("{}{}", "[".repeat(n), "]".repeat(n)));
        let chain = depth(&|n| format!("1{}", "+1".repeat(n)));
        println!(
            "{:>4} KiB headroom -> `(1)` = {one:<40} parens {parens}, arrays {arrays}, chain {chain}",
            headroom / 1024
        );
    }
}
