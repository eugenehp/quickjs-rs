# quickjs-rs

A pure-Rust reimplementation of the [QuickJS-ng](https://github.com/quickjs-ng/quickjs)
JavaScript engine (v0.16.2). No C or C++ is compiled, linked, or bound to: the
lexer, parser, compiler, interpreter, garbage collector, numeric conversions and
standard library are all written in Rust.

```rust
use quickrs_core::prelude::*;

let mut ctx = Context::new();
let value = ctx.eval("var s = 0; for (let i = 0; i < 5; i++) s += i; s")?;
assert_eq!(ctx.to_rust_string(&value)?, "10");
```

The `quickrs_core::prelude` re-exports the types most embedders use, including
`Context`, `Value`, `JsResult`, `PropKey`, object types, and GC handles. Import
individual modules when you need a more specific part of the engine.

## Status

**All 86 of upstream's tests pass**, along with 349 of this port's own across
every feature combination. The engine runs substantial real programs: classes,
generators, `async`/`await` and async generators, modules with dynamic import
and import attributes, regular expressions including the `v` flag, typed arrays
with species constructors, `Proxy` with its invariant checks, explicit resource
management, direct `eval` that sees its caller's scope, `os.Worker` threads with
genuinely shared `SharedArrayBuffer` memory, and Unicode normalisation.

[PARITY.md](PARITY.md) records what is covered and every deliberate deviation
that remains.

```sh
cargo test                              # this port's tests
cargo run -p quickrs-test --release         # upstream's tests
cargo run -p quickrs -- script.js           # the command line
```

## Drop-in for `libquickjs`

With the `capi` feature, `quickrs-capi` builds a library with upstream's symbols
and `JSValue` layout, so a program written against `quickjs.h` links against it
unchanged:

```sh
cargo build -p quickrs-capi --features libc --release
cc app.c -I/path/to/quickjs -Ltarget/release -lquickjs -o app
```

All 264 `JS_EXTERN` entry points are exported. Upstream's own `api-test.c`
compiles against it unmodified and **all 39 of its cases pass**. Use
`--features libc` rather than `--features capi` to bring the `quickjs-libc.h`
entry points -- the `std` and `os` modules and the helpers around them -- with
it; that is what the last of the 39 wants. The crate is outside the default
workspace members, so a plain `cargo build` neither compiles it nor overwrites
the library. [PARITY.md](PARITY.md) records where it still differs.

## Publishing

Publish the crates in dependency order with:

```sh
./scripts/publish.sh
```

The script skips versions already visible on crates.io, waits for each newly
published dependency to become available, and retries registry rate limits
with exponential backoff. Adjust `PUBLISH_DELAY`, `POLL_INTERVAL`,
`POLL_TIMEOUT`, `MAX_RETRIES`, or `USER_AGENT` through environment variables
when needed.

## Design

The port follows upstream's module layout so the two can be read side by side,
and deviates only where Rust makes a different choice clearly better. The
deviations that matter are documented in [PARITY.md](PARITY.md); the two most
visible are:

* **Reference counting plus a cycle collector**, as upstream does, rather than a
  tracing collector. Ordinary garbage dies promptly by refcount -- including
  values held only in Rust locals, which is what makes the collector safe
  without a shadow stack -- and a trial-deletion pass reclaims cycles.
* **An AST between the parser and the code generator.** Upstream emits bytecode
  directly in a single pass. Parsing to a tree first costs one traversal but
  makes the constructs that need revision rather than lookahead -- arrow
  parameters, destructuring patterns, the cover grammars -- far easier to get
  right.

## Feature flags

| feature | default | effect |
|---|:-:|---|
| `capi` | off | On `quickrs-capi`: export the `JS_*` symbols with C linkage, producing a drop-in for upstream's `libquickjs`. |
| `libc` | off | On `quickrs-capi`: also export the `quickjs-libc.h` entry points, so an embedder gets the `std` and `os` modules too. Implies `capi`. |
| `std` | on | Host integration. Without it the crate is `#![no_std]` and needs only `alloc`, with float math from `libm`. |
| `sync` | off | Makes `Runtime` movable between threads by switching the internal `Rc` to `Arc` and the interior-mutability cells to atomics. One heap per thread, as upstream does; sharing stays explicit through `SharedArrayBuffer` and workers, neither of which needs this flag. |
| `async` | off | `Future`-based evaluation and job pumping, with no executor dependency. |

All four combinations are built and tested, with and without `std`:

```sh
cargo test
cargo test --no-default-features          # no_std + alloc
cargo test --features sync                # Runtime: Send
cargo test --no-default-features --features sync
```

Because compiling for a target says nothing about running on one, the engine is
also run as 32-bit WebAssembly, and compiled for targets with no operating
system at all -- `thumbv7em-none-eabi`, `riscv32imc-unknown-none-elf`,
`wasm32v1-none`. See [PARITY.md](PARITY.md#portability) for how.

## Speed and size

```sh
cargo run -p quickrs --release -- crates/quickrs-test/bench/bench.js
```

The benchmark reports as it runs, one line per case, so two builds can be
compared case by case. The interpreter costs a third of the CPU time it did
before the last round of work -- from emitting fewer instructions, carrying the
common ones out in the loop itself, taking a shorter way through the property
access almost every program is made of, keeping integer arithmetic in the
integers, and no longer copying a three-hundred-byte frame in and out of the
call stack on every call.

A realm costs 222 KiB, and a bare-metal image is 805 KiB of flash -- 677 KiB
without the two sets of Unicode tables a small target can leave out;
[PARITY.md](PARITY.md#footprint) records how both were measured, and
[PARITY.md](PARITY.md#speed) what was changed to get there.

## Layout

| path | upstream counterpart |
|---|---|
| `src/gc.rs` | the reference counting and `gc_decref`/`gc_scan` in `quickjs.c` |
| `src/string.rs`, `src/names.rs` | `JSString`, `JSAtom`, `quickjs-atom.h` |
| `src/num/bigint.rs` | the `JSBigInt` arithmetic in `quickjs.c` |
| `src/num/dtoa.rs` | `dtoa.c` |
| `src/unicode/` | `libunicode.c`, `libunicode-table.h` |
| `src/lexer.rs`, `src/parser.rs`, `src/ast.rs` | the parser in `quickjs.c` |
| `src/bytecode.rs`, `src/compiler.rs` | `quickjs-opcode.h` and the code generator |
| `src/vm.rs` | `JS_CallInternal` |
| `src/object.rs`, `src/ops.rs`, `src/context.rs` | the object model and abstract operations |
| `src/builtins/` | the `js_*_proto_funcs` tables |
| `src/regexp/` | `libregexp.c` |
| `src/module.rs` | the module loader and linker |
| `src/generator.rs`, `src/async.rs` | the coroutine machinery |
| `src/buffer.rs` | `JSArrayBuffer` and its shared memory |
| `crates/quickrs-libc/` | `quickjs-libc.c` |
| `crates/quickrs/` | `qjs.c` |
| `crates/quickrs-test/` | `run-test262.c`'s harness role |
| `crates/quickrs-capi/` | `quickjs.h`, as an ABI-compatible shim |

`names.rs` and the table files under `unicode/` are generated from
`quickjs-atom.h` and the Unicode Character Database respectively, so atom
numbering, keyword ranges, character classes and the normalisation mappings
match upstream rather than being retyped.

## Licence

MIT, matching upstream.
