//! The engine running real JavaScript, with nothing from the host.
//!
//! Every other test drives the engine on the machine it was built on. This one
//! exists to be run somewhere else -- without `std`, or where a pointer is
//! thirty-two bits wide -- so that the language works there and not merely
//! compiles:
//!
//! ```sh
//! cargo test -p quickrs-core --no-default-features
//! cargo test -p quickrs-core --no-default-features --target wasm32-wasip1
//! ```
//!
//! Nothing here reaches for a clock, a file or a thread, so it says the same
//! thing on a microcontroller as it does on a workstation.

use quickrs_core::context::Context;

/// Evaluate and render, so a case reads as `source => result`.
fn run(source: &str) -> String {
    let mut ctx = Context::new();
    match ctx.eval(source) {
        Ok(v) => ctx.to_rust_string(&v).unwrap_or_else(|_| "?".into()),
        Err(e) => format!("!{}", ctx.format_exception(&e)),
    }
}

/// Check a batch, reporting every difference rather than only the first.
fn check(cases: &[(&str, &str)]) {
    let mut wrong = Vec::new();
    for (source, expected) in cases {
        let got = run(source);
        if got != *expected {
            wrong.push(format!(
                "  {source}\n    expected {expected:?}\n    got      {got:?}"
            ));
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

#[test]
fn the_language_works() {
    check(&[
        // Closures, classes and inheritance.
        ("var f = x => y => x + y; f(2)(3)", "5"),
        (
            "class A { constructor(x) { this.x = x } get двойной() { return this.x * 2 } }\
             class B extends A { constructor() { super(21) } }\
             new B().двойной",
            "42",
        ),
        (
            "class C { #n = 7; read() { return this.#n } } new C().read()",
            "7",
        ),
        // Generators and iteration.
        ("function* g() { yield 1; yield 2 } [...g()].join()", "1,2"),
        ("[...'añ😀'].length", "3"),
        ("Array.from({length: 3}, (_, i) => i * i).join()", "0,1,4"),
        // Destructuring, spread, optional chaining.
        ("var {a, b: [c] = [9]} = {a: 1}; `${a}${c}`", "19"),
        ("({}).x?.y ?? 'none'", "none"),
        // Exceptions and finally.
        (
            "(() => { try { throw 1 } catch (e) { return e } finally { } })()",
            "1",
        ),
        (
            "try { null.x } catch (e) { e.constructor.name }",
            "TypeError",
        ),
    ]);
}

#[test]
fn numbers_and_strings_are_exact() {
    check(&[
        // The hard parts of number formatting, which a shortcut gets wrong.
        ("0.1 + 0.2", "0.30000000000000004"),
        ("(1e21).toString()", "1e+21"),
        ("(0.000001).toString()", "0.000001"),
        ("(0.0000001).toString()", "1e-7"),
        ("(123.456).toFixed(2)", "123.46"),
        ("(1.005).toFixed(2)", "1.00"),
        ("(255).toString(16)", "ff"),
        ("(-0).toString()", "0"),
        ("1/(-0)", "-Infinity"),
        ("Number('0x10')", "16"),
        ("parseInt('  -42abc')", "-42"),
        // Arbitrary precision, which is where a wrong word size shows.
        ("(2n ** 100n).toString()", "1267650600228229401496703205376"),
        ("(-7n / 2n).toString()", "-3"),
        ("BigInt.asIntN(8, 255n).toString()", "-1"),
        (
            "(0xffffffffffffffffn + 1n).toString(16)",
            "10000000000000000",
        ),
        // Strings, including the surrogate cases.
        ("'añ😀'.length", "4"),
        ("'😀'.codePointAt(0)", "128512"),
        ("'abc'.at(-1)", "c"),
        ("'a'.repeat(3)", "aaa"),
        ("'  x '.trim()", "x"),
        (
            "JSON.stringify({a: [1, 'two', null]})",
            r#"{"a":[1,"two",null]}"#,
        ),
    ]);
}

#[test]
fn indexed_data_works() {
    check(&[
        // Array indices reach the whole 32-bit range, which is the width a
        // small target is most likely to get wrong.
        ("var a = []; a[4294967294] = 1; a.length", "4294967295"),
        ("var a = []; a[4294967294] = 1; a[4294967294]", "1"),
        ("Object.keys({1: 0, 0: 0}).join()", "0,1"),
        ("[3, 1, 2].sort().join()", "1,2,3"),
        ("[1, 2, 3].reduce((a, b) => a + b)", "6"),
        // Typed arrays and the bytes behind them.
        ("new Uint8Array([1, 2, 3]).byteLength", "3"),
        (
            "var v = new DataView(new ArrayBuffer(4)); v.setInt32(0, -1); v.getUint32(0)",
            "4294967295",
        ),
        ("new Float64Array([1.5])[0]", "1.5"),
        ("new BigInt64Array([-1n])[0].toString()", "-1"),
        (
            "var b = new ArrayBuffer(8, {maxByteLength: 16}); b.resize(16); b.byteLength",
            "16",
        ),
        (
            "var s = new SharedArrayBuffer(4, {maxByteLength: 8});\
             var u = new Uint8Array(s); u[0] = 5; s.grow(8); `${u.length}:${u[0]}`",
            "8:5",
        ),
        // A length nothing could allocate is refused rather than attempted.
        (
            "try { new ArrayBuffer(2 ** 53) } catch (e) { e.constructor.name }",
            "RangeError",
        ),
    ]);
}

#[test]
fn the_standard_library_works() {
    check(&[
        ("new Map([[1, 'a']]).get(1)", "a"),
        ("[...new Set([1, 1, 2])].join()", "1,2"),
        ("new WeakSet().has({})", "false"),
        ("/(\\w+)\\s(\\w+)/.exec('john smith')[2]", "smith"),
        ("'a1b2'.replace(/\\d/g, d => d * 2)", "a2b4"),
        ("[...'a,b'.matchAll(/(\\w)/g)].length", "2"),
        ("Object.entries({a: 1}).flat().join()", "a,1"),
        ("Reflect.has({a: 1}, 'a')", "true"),
        ("new Proxy({}, {get: () => 7}).anything", "7"),
        ("Math.max(...[1, 5, 3])", "5"),
        ("[1, [2, [3]]].flat(2).join()", "1,2,3"),
        ("Iterator.from([1, 2, 3]).take(2).toArray().join()", "1,2"),
        ("structuredClone({a: [1]}).a[0]", "1"),
        ("atob(btoa('hi'))", "hi"),
    ]);
}

#[test]
fn promises_and_generators_settle() {
    // No host to pump the queue, so the jobs are drained explicitly.
    let mut ctx = Context::new();
    ctx.eval(
        "globalThis.out = [];\
         async function go() { out.push(1); await null; out.push(2); return 3 }\
         go().then(v => out.push(v));",
    )
    .expect("the async function starts");
    ctx.run_jobs().expect("the queue drains");
    let got = ctx
        .eval("out.join()")
        .and_then(|v| ctx.to_rust_string(&v))
        .expect("the result reads back");
    assert_eq!(got, "1,2,3");
}

#[test]
fn modules_link_and_evaluate() {
    use quickrs_core::module::MapLoader;

    let mut ctx = Context::new();
    let mut loader = MapLoader::new();
    loader.add("dep", "export const n = 6; export default x => x * 7;");
    loader.add("main", "import f, {n} from 'dep'; globalThis.r = f(n)");
    ctx.eval_module("main", &mut loader)
        .expect("the module graph evaluates");
    let got = ctx
        .eval("r")
        .and_then(|v| ctx.to_rust_string(&v))
        .expect("the result reads back");
    assert_eq!(got, "42");
}

/// The two tables a small target may leave out, checked where they are in.
#[test]
#[cfg(feature = "unicode-normalize")]
fn normalisation_works() {
    check(&[(r"'\u00e9' === '\u0065\u0301'.normalize('NFC')", "true")]);
}

#[test]
#[cfg(feature = "unicode-properties")]
fn property_escapes_work() {
    check(&[(r"/\p{Letter}/u.test('é')", "true")]);
}
