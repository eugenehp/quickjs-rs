/*
 * A benchmark that reports as it runs.
 *
 * Upstream's `microbench.js` calibrates each case against the clock, which on
 * a slower engine means it never finishes; this runs a fixed number of
 * iterations instead and prints each line as soon as it has it, so a run can
 * be watched, cut short, or compared against another build line by line.
 *
 *   quickrs crates/quickrs-test/bench/bench.js [substring ...]
 *
 * Naming a substring runs only the cases that match it.
 */
"use strict";

var only = typeof scriptArgs !== "undefined" ? scriptArgs.slice(1) : [];
var results = [];

function bench(name, iterations, f) {
    if (only.length && !only.some(s => name.indexOf(s) >= 0))
        return;
    // One untimed pass, so a case is not charged for whatever it allocates
    // the first time round.
    f(Math.max(1, iterations >> 6));
    var t = Date.now();
    f(iterations);
    var ms = Date.now() - t;
    var ns = ms * 1e6 / iterations;
    results.push([name, ms, ns]);
    print(pad(name, 22) + pad(ms + " ms", 10) + pad(ns.toFixed(1) + " ns/op", 14));
}

function pad(s, n) {
    s = "" + s;
    while (s.length < n) s += " ";
    return s;
}

/* ---- the object model ------------------------------------------------- */

bench("prop read", 3e6, function (n) {
    var o = { a: 1, b: 2, c: 3 }, s = 0;
    for (var i = 0; i < n; i++) s += o.a + o.b + o.c;
    return s;
});

bench("prop write", 3e6, function (n) {
    var o = { a: 1, b: 2, c: 3 };
    for (var i = 0; i < n; i++) { o.a = i; o.b = i; o.c = i; }
});

bench("prop create", 3e5, function (n) {
    for (var i = 0; i < n; i++) { var o = {}; o.a = 1; o.b = 2; o.c = 3; }
});

bench("prop delete", 3e5, function (n) {
    for (var i = 0; i < n; i++) { var o = { a: 1, b: 2, c: 3 }; delete o.b; }
});

bench("proto chain read", 2e6, function (n) {
    function A() {} A.prototype.m = function () { return 1 };
    var a = new A(), s = 0;
    for (var i = 0; i < n; i++) s += a.m();
    return s;
});

/* ---- arrays ------------------------------------------------------------ */

bench("array read", 5e6, function (n) {
    var a = [1, 2, 3, 4, 5, 6, 7, 8], s = 0;
    for (var i = 0; i < n; i++) s += a[i & 7];
    return s;
});

bench("array write", 5e6, function (n) {
    var a = [1, 2, 3, 4, 5, 6, 7, 8];
    for (var i = 0; i < n; i++) a[i & 7] = i;
});

bench("array push/pop", 1e6, function (n) {
    var a = [];
    for (var i = 0; i < n; i++) { a.push(i); if (a.length > 64) a.pop(); }
});

bench("typed array rw", 5e6, function (n) {
    var a = new Float64Array(256), s = 0;
    for (var i = 0; i < n; i++) { a[i & 255] = i; s += a[i & 255]; }
    return s;
});

/* ---- control flow and arithmetic --------------------------------------- */

bench("empty loop", 1e7, function (n) {
    for (var i = 0; i < n; i++);
});

bench("local int arith", 5e6, function (n) {
    var s = 0;
    for (var i = 0; i < n; i++) s = (s + i) | 0;
    return s;
});

bench("local float arith", 5e6, function (n) {
    var s = 0.5;
    for (var i = 0; i < n; i++) s = s * 1.0000001 + 0.5;
    return s;
});

bench("global read/write", 2e6, function (n) {
    globalThis.g = 0;
    for (var i = 0; i < n; i++) g = g + 1;
    return g;
});

bench("func call", 3e6, function (n) {
    function f(a, b) { return a + b; }
    var s = 0;
    for (var i = 0; i < n; i++) s = f(s, 1);
    return s;
});

bench("closure call", 2e6, function (n) {
    var c = 0, f = function () { c++; };
    for (var i = 0; i < n; i++) f();
    return c;
});

bench("method call", 2e6, function (n) {
    var o = { v: 0, add: function (x) { this.v += x; return this.v } };
    for (var i = 0; i < n; i++) o.add(1);
    return o.v;
});

bench("fib(24)", 1, function () {
    function fib(x) { return x < 2 ? x : fib(x - 1) + fib(x - 2); }
    return fib(24);
});

/* ---- strings ----------------------------------------------------------- */

bench("string concat", 3e5, function (n) {
    var s = "";
    for (var i = 0; i < n; i++) { s += "x"; if (s.length > 1000) s = ""; }
});

bench("string index", 2e6, function (n) {
    var s = "abcdefghij", t = 0;
    for (var i = 0; i < n; i++) t += s.charCodeAt(i % 10);
    return t;
});

bench("string compare", 2e6, function (n) {
    var a = "hello world", b = "hello worlds", c = 0;
    for (var i = 0; i < n; i++) if (a < b) c++;
    return c;
});

/* ---- the standard library ---------------------------------------------- */

bench("map set/get", 5e5, function (n) {
    var m = new Map();
    for (var i = 0; i < n; i++) { m.set(i & 1023, i); m.get(i & 1023); }
});

bench("regexp exec", 3e5, function (n) {
    var re = /(\w+)@(\w+)\.com/, s = "name@example.com", c = 0;
    for (var i = 0; i < n; i++) if (re.exec(s)) c++;
    return c;
});

bench("json roundtrip", 3e4, function (n) {
    var o = { a: 1, b: "two", c: [1, 2, 3], d: { e: true } };
    for (var i = 0; i < n; i++) JSON.parse(JSON.stringify(o));
});

bench("array sort", 3e3, function (n) {
    for (var i = 0; i < n; i++) {
        var a = [];
        for (var j = 0; j < 100; j++) a.push((j * 7919) % 100);
        a.sort(function (x, y) { return x - y });
    }
});

bench("array iterate", 1e4, function (n) {
    var a = [];
    for (var j = 0; j < 100; j++) a.push(j);
    var s = 0;
    for (var i = 0; i < n; i++) s += a.map(x => x + 1).filter(x => x & 1).reduce((p, c) => p + c, 0);
    return s;
});

/* ---- the total --------------------------------------------------------- */

var total = results.reduce((s, r) => s + r[1], 0);
print(pad("", 22) + pad("-----", 10));
print(pad("total", 22) + pad(total + " ms", 10));
