# Parity with QuickJS-ng 0.16.2

Tracks this port against the C sources in `../quickjs`. Upstream is ~87k lines of
C across `quickjs.c` (64,943), `quickjs-libc.c` (5,057), `libregexp.c` (3,522),
`libunicode.c` (2,074) and `dtoa.c` (1,619). This port is ~63k lines of Rust,
of which ~14k are generated tables.

## Measured status

| suite | result |
|---|---|
| Upstream's own tests (`../quickjs/tests`) | **86 / 86** |
| Upstream's C API test (`../quickjs/api-test.c`) | **39 / 39** |
| This port's tests | **349**, across every feature combination, with and without `std` |
| The same, run as 32-bit WebAssembly | **340** (a `should_panic` case the harness skips where there is no unwinding) |
| test262 | not measured -- the submodule in `../quickjs` is not checked out |

The suite count follows upstream's own `tests.conf`, which excludes the
benchmark, the empty file and the worker's own module (a fixture, run by
`test_worker.js` rather than on its own).

Run the upstream suite with `cargo run -p quickrs-test --release`. Each test gets a
fresh context and an instruction budget, so one that does not terminate is
reported rather than hanging the run.

### Portability

Building for a target is not the same as working on one, so the engine is also
*run* where it is meant to be portable. `tests/portable.rs` drives it with
nothing from the host -- no clock, no file, no thread -- and is run as 32-bit
WebAssembly as well as on the build machine:

```sh
cargo test -p quickrs-core --no-default-features
cargo test -p quickrs-core --no-default-features --target wasm32-wasip1   # needs a WASI runner
```

Compiling for a target with no operating system at all is checked separately,
since those cannot run a test harness:

```sh
for t in thumbv7em-none-eabi riscv32imc-unknown-none-elf wasm32v1-none; do
    cargo build -p quickrs-core --no-default-features --target "$t"
done
```

The `sync` feature needs atomic pointer operations, so a target without them --
`riscv32imc`, say -- says so in one line rather than several dozen. There a
`SharedArrayBuffer` is shared with nobody, which is all it could mean where
there are no threads.

### How much host stack the engine uses

The interpreter keeps its frames on the heap, so JavaScript recursion is
bounded by memory rather than by the host stack. The parser and the compiler
are ordinary recursive descent: nesting in the *source* is nesting on the host
stack, the syntax tree they build is walked by the compiler just as
recursively, and it is taken apart by its own drop the same way.

That used to be unbounded. A thousand open parentheses ran the stack out and
took the process with it -- an abort where there is a guard page, and something
worse where there is not, which on a microcontroller is everywhere. It is now
bounded by `Context::set_stack_headroom`, the same budget the interpreter
already kept to, and reported as a catchable `RangeError` -- which is the error
upstream and every other engine gives for this.

Two measures, because neither is enough alone. The stack pointer is exact where
it can be read; on WebAssembly the addresses of locals live in a shadow stack
that most frames never touch, so it barely moves while the real call stack
grows, and a count of levels catches what it misses. A chain of operators is a
third case: it nests as deeply as it is long without the parser recursing at
all, so what walking it will later cost is charged as it is built.

What a budget buys, measured with `cargo run -p quickrs-core --example smallstack`:

| budget | `((( 1 )))` | `[[[ ]]]` | `{{{ }}}` | `1+1+1...` |
|---|---|---|---|---|
| 512 KiB (the default) | 153 | 175 | 256 | 961 |
| 64 KiB | 18 | 22 | — | 119 |
| 16 KiB | 4 | 6 | — | 27 |

A level of nesting is expensive: about 3.3 KiB of stack for an expression,
since recursive descent passes through six or seven functions to get from one
level to the next, each with a frame of four hundred to a thousand bytes. A
target with a few kilobytes of stack can therefore run JavaScript but can
barely *parse* it, and should compile elsewhere. Statements were made much
smaller along the way -- 240 bytes to 104, by putting the wide forms' parts
behind pointers -- which is both less of the stack per level and less memory
for a syntax tree, but the recursion is what dominates.

### What a small target can leave out

Two sets of generated tables are most of what is not code, and a target that
will not use them can say so:

| | image | |
|---|---|---|
| everything (the default) | **805 KiB** | |
| without `unicode-normalize` | **707 KiB** | -98 KiB; `''.normalize` is not installed |
| without `unicode-properties` | **775 KiB** | -30 KiB; `\p{...}` is a `SyntaxError` |
| without either | **677 KiB** | **-128 KiB, a sixth of the image** |

```sh
cargo build -p quickrs-core --no-default-features                      # neither
cargo build -p quickrs-core --no-default-features \
    --features unicode-normalize,unicode-properties                # both, no `std`
```

What stays is everything the language needs to run: regular expressions, case
mapping, and Unicode identifiers all use the character-class tables, which are
not optional. What goes is the decomposition data behind
`String.prototype.normalize` and the general-category data behind `\p{...}`,
neither of which any program uses without asking for it by name.

### What it costs to leave the host

The same work, timed on one machine, with everything but the target held still
(2 million property reads, 2 million array reads, a million calls, a million
float operations and 200,000 `Math` calls):

| | |
|---|---|
| native, `std` | 1,480 ms |
| native, `no_std` | 1,500 ms (+1.4%) |
| 32-bit WebAssembly | 3,180 ms (2.15x) |

Going without `std` costs almost nothing: the engine's own code is the same,
and what changes is which `fmod` and `sin` it calls. WebAssembly costs a
little over twice, evenly across every kind of work rather than in any one
place -- `+nontrapping-fptoint`, `+bulk-memory` and `+simd128` were each
measured and none of them moved it.

### Speed

`crates/qjs-test/bench/bench.js` reports as it runs, one line per case, so two
builds can be compared case by case:

```sh
cargo run -p quickrs --release -- crates/qjs-test/bench/bench.js
cargo run -p quickrs --release -- crates/qjs-test/bench/bench.js "prop read" "func call"
```

Upstream's own `microbench.js` calibrates each case against the clock, which
means it does not finish on a slower engine; this runs a fixed number of
iterations instead. Compare builds by *user CPU time* rather than wall clock --
under any other load the wall clock says more about the machine than the
change.

Across those cases the interpreter now costs **a third of the CPU time** it did
before the work below, which was directed by profiles rather than by guessing:

| | |
|---|---|
| empty loop | -88% |
| local int arith | -86% |
| array write | -84% |
| array read, prop read, prop write | -78% to -80% |
| typed array read/write | -69% |
| global read/write | -64% |
| string index | -61% |
| method call, closure call, func call | -55% to -58% |
| proto chain read | -51% |
| array iterate | -40% |
| map, array sort | -38% to -39% |
| regexp exec | -9% |
| **all seventeen cases** | **-65%** |

Nearly all of it came from doing less per operation, not from doing each
operation faster. Six things, in the order the profiles asked for them.

**Fewer instructions.** The compiler emits every construct on its own terms,
which is what keeps it readable, and leaves obvious sequences where two
constructs meet; `bytecode::optimize` rewrites those once, at the end of each
function:

* An assignment used as a statement duplicated its value so the expression
  would have a result, then threw the copy away.
* A comparison built a boolean for the branch on the next line to consume.
* A loop condition, a property read through a local, a binary operator on two
  locals, and a `for` loop's `i++` each passed values through the operand stack
  that never needed to leave a local.

A `for` loop over an array went from sixteen instructions an iteration to eight.

The same pass now also does the things a compiler is expected to do once the
code is in front of it, all of which need the jump targets it already tracks:

* **Constant folding.** `1 + 2 * 3` is worked out here rather than on every
  run -- but only where the answer is an integer, so `1 / 0`, `5 / 2`,
  `0 / -1` and `-4 % 2` are left for the float arithmetic that gets an
  infinity, a fraction and the two negative zeros right.
* **Dead code.** Everything between a jump, a return or a throw and the next
  instruction something jumps to.
* **Jump threading.** A jump whose target is another jump goes where it ends
  up; a jump to the very next instruction is not a jump at all.
* **Branches that cannot go both ways.** `while (true)` tests a constant, and
  `if (0)` picks its side at compile time. Removing the test usually makes the
  branch of it that cannot run dead, which the pass above then takes.
* **`!x` as a condition** branches the other way rather than negating first.

Measured over upstream's own test files and this port's benchmark, that is
**14.7% of all the instructions compiled** -- 9,548 down to 8,143, with
`cargo run -p quickrs-core --example bcsize`.

**A shorter way through the common case.** Reading or writing an own data
property of an ordinary object is what almost every property access is, and it
now answers before the checks for the objects that decide for themselves what a
property means -- proxies, module namespaces, host classes, typed arrays,
`String` wrappers -- and before the walk up the prototype chain. `own_value`
and `set_own_value` return `None` for every case they cannot settle, so the
full machinery is still what decides; they only skip ahead when there is
nothing to decide.

**What the generated code says.** `--emit=llvm-ir` on the release build shows
what the interpreter loop actually became, and three things in it were worth
removing. Twenty-one **bounds-check panics**: every frame slot is now reached
through `get` rather than by indexing, so a slot out of range -- which the
compiler's own allotment makes impossible -- is one more reason to hand the
instruction to the full `step` instead of a panicking path sitting in the
middle of the loop. Sixty-six **calls to `Value`'s drop glue**: a number, a
boolean, `undefined` and `null` own nothing, and `release` now settles that by
looking at the tag where it stands. And **`JsString::eq_str` at 3% of the whole
benchmark**, all of it an array being asked whether a property name was
`length`: the interned name is passed in now and the answer is a pointer
comparison.

**A function's `prototype` before anyone asks for it.** Every constructible
function was given one when it was made: an object, and a `constructor`
property pointing back -- two allocations for something most functions never
use, since most are called and never constructed from. The property is still
defined when the function is made, but what it holds until something reads it
is `Value::Uninitialized`, which nothing else can put in a property (it is the
marker for a binding in its temporal dead zone) and so is unambiguous. A
closure costs six allocations where it cost eight, and the realm four fewer
objects.

**Two allocations for every object, and one more for every object collected.**
The cycle collector's registry held each cell in a `Box<dyn ...>`, so making an
object meant two trips to the allocator, and every collection boxed a handle
for every live cell on top of that. A `Gc<T>` can be erased to a `Gc<dyn
Trace>` without boxing -- the unsizing has to be written as a binding with the
type spelled out, since stable Rust will not do it inside a call -- so the
registry now holds the erased handles directly. An empty object costs one
allocation where it cost two. An arrow function costs five where it cost seven:
the `this` and `new.target` it captures are held inline rather than boxed,
which is sixteen bytes against two allocations, and arrows are most of the
functions in modern code.

**Less bookkeeping per instruction.** The interpreter loop holds the running
frame and its code across a whole run of instructions rather than finding both
again for each one, and fetches through `get` so the program counter is
bounds-checked once instead of twice. The instruction budget and the interrupt
interval became one countdown, since both are only ever consulted when it runs
out. The position an error would report is a field written once per
instruction instead of a lookup into the recorded trace -- and only by the
instructions that can throw.

**The common instructions never leave the loop.** `GetLocal`, `SetLocal`, a
jump, a branch on two integers, arithmetic that stays in the integers, a
property read through a local, an element of a dense array: these are most of
what runs, and each is now carried out in the loop itself rather than through a
call that returns a twenty-four byte `Flow`. Each fast path either finishes the
instruction or reports that it did nothing at all, so the full `step` runs it
afterwards -- which means every test has to be made before anything is changed,
and nothing is duplicated except the cheap cases.

**Integer arithmetic stays in the integers.** Addition already had a path for
two `i32`s that do not overflow; subtraction, multiplication, division and
remainder now have one too -- each answering only when the result really is an
integer, so that `1 / 0`, `5 / 2`, `0 / -1` and `-4 % 2` all leave for the
float arithmetic that gets an infinity, a fraction and the two negative zeros
right. An element of a typed array is read and written in the loop as well,
when the index is an integer and the value is already a number, which is the
one conversion that runs nothing and so cannot fail.

**A call stops copying the frame.** A frame is three hundred bytes, and the
call stack held them inline: every call copied one in and every return copied
one out. The stack holds boxes now, and the boxes are pooled, so a call takes a
frame that already has its vectors allocated and fills in the fields a call
decides. A frame going back to the pool is emptied field by field -- the
pattern that does it is a destructuring one, so a field added later has to be
considered there rather than quietly carried along, which matters because the
pool is not something the collector traces. A built-in's name is read off its
function object only if a stack trace is ever built, rather than on every call
into one; and the arithmetic that scales the recursion limit by frame width is
skipped below the depth at which no limit can have been reached.

Restructuring the assignment path to emit those shorter sequences turned up two
order-of-evaluation bugs that had been there all along, both now fixed and
covered by tests: `a[k()] = v` evaluated `k()` *after* the right-hand side, and
`a[k()] += v` evaluated it twice. The language says the reference comes first,
and once.

A fifth came out of counting allocations. Every call was allocating an
argument vector, because the pool it comes from was never refilled once frames
began to be recycled whole -- a regression the benchmark could not see and the
allocation count showed at once. A call allocates nothing now, and a built-in
call one thing fewer. `indexOf` and `includes` search a dense array where it
lies rather than copying it out first, and four array methods stopped building
a `Vec` of the indices they meant to visit.

And a sixth, found the same way: **an array had no holes**. `[1, , 3]` was
three elements with `undefined` in the middle, so `1 in [1, , 3]` said yes,
`Object.keys` gave three keys, and `forEach` ran three times. An elision now
leaves the index genuinely absent, and the methods divide on it the way the
specification does -- `forEach`, `filter`, `reduce`, `some`, `every`,
`indexOf` and `lastIndexOf` pass over a hole; `find`, `includes` and `join` see
`undefined` in its place; and `map`, `slice` and `concat` give back an array of
the same shape, hole for hole. Sixteen cases were compared against another
engine, and all sixteen now agree.

A fourth turned up while looking at what a target with a small stack can do:
source that nests too deeply to walk crashed the process rather than being
refused. That is recorded under [how much host stack the engine
uses](#how-much-host-stack-the-engine-uses).

Writing the tests for indexed access turned up a third. A typed array absorbs
every key that spells a number, even one naming no element it has: `a[-1] = 1`
converts the value and drops it, and `a[-1]` reads back `undefined`. This
engine was making an ordinary property named `-1`, which then showed up in
`Object.keys`. Keys are checked against `CanonicalNumericIndexString` now, so
`-1`, `1.5`, `-0` and `NaN` are absorbed while `1e21` -- which is not how
`1e+21` is spelled -- stays an ordinary name. The behaviour was compared
against another engine case by case, and matches it exactly.

Nothing is rewritten across a jump target, since code entered from elsewhere is
not the sequence that was matched, and the pass asserts that every jump target
it rewrote is still in range -- an instruction that grows a target and is not
added to `for_each_label` would otherwise jump somewhere silently wrong, which
is a mistake this pass made twice before the check existed.

The rest came from not copying what can be borrowed: a frame now shares its
closure rather than cloning its upvalue vector per call, argument vectors are
recycled, `Value::clone` is written out so it carries an inlining hint, and two
property names that differ in their first character settle it without a call
into `memcmp`.

Reading the bytecode for a snippet is the quickest way to see what the
compiler does with it:

```sh
cargo run -p quickrs-core --example dump -- 'for (var i = 0; i < n; i++) s += a[i]'
```

### Footprint

Measured, not estimated. Code size is a linked bare-metal image for
`riscv32imc-unknown-none-elf` built with `opt-level = "z"`, LTO and
`panic = "abort"`, discarding the unwind tables in the linker script. Memory is
the high-water mark of a counting allocator, run as 32-bit WebAssembly so the
pointers are the width a small target actually has.

| | |
|---|---|
| `.text` | 617 KiB |
| `.rodata` | 188 KiB |
| **flash total** | **805 KiB** (894 KiB if `.eh_frame` is kept) |
| A realm with every intrinsic | **222 KiB** |
| An empty object | 145 bytes |
| An object with one property | 196 bytes |
| An array element | 26 bytes |
| A raw realm (`Context::new_raw`) | **27 KiB** |
| After the realm is dropped | back to nothing |

A realm was 375 KiB before three changes, each measured to cost nothing in
speed:

* `ObjectData` is held inline in every object, so its widest variant set the
  size of all of them -- an iterator helper made a plain `{}` carry 104 bytes
  it never used. The wide, rare variants are boxed.
* A property map kept an ordered list *and* a hash index from the first
  property on, and the index allocated more than the entries it indexed. It is
  built only past eight entries now, so a small object pays for a list alone.
* `PropValue` held a getter and a setter inline, which widened every ordinary
  property by a word for the sake of the few dozen accessors in a realm.

What is left is 62 KiB of objects, 56 KiB of property slots and 107 KiB of
strings, bytecode and collector bookkeeping. Almost all of it is the standard
library: the difference between a raw realm and a full one is about 200 KiB. A
host that wants the engine on a small device would build up from the raw realm
instead, which needs `JS_AddIntrinsic*` to install its groups separately --
this engine installs them as one set, which is recorded under the C ABI
above.

The speed work above cost about 16 KiB of that flash, in fused instructions
and the fast paths through the loop and through property access -- two percent
of an image for very nearly three times the speed.

So a board with a megabyte of flash and a few hundred kilobytes of free heap
is comfortable; one with only the heap left over from a network stack is
tighter, though 225 KiB is within reach of more of them than 375 KiB was. `quickrs-libc` is unix-only and plays no part in such a
build: the engine is driven through [`host`](crates/qjs-core/src/host.rs)
instead.

## Working

| area | notes |
|---|---|
| Garbage collection | Reference counting plus a trial-deletion cycle collector. |
| Strings | Latin-1/UTF-16 dual representation, unpaired surrogates preserved, slice strings for a cheap `slice` of a long string, and upstream's `JS_STRING_LEN_MAX` enforced before anything is reserved rather than after. |
| Numbers | Exact `toFixed`/`toExponential`/`toPrecision` (ties away from zero), shortest round-tripping `toString(radix)`, correctly-rounded parsing. |
| BigInt | Full arbitrary precision: Knuth division, two's-complement bitwise ops, `asIntN`/`asUintN`, the `BigInt` constructor. |
| Lexer and parser | The full ES2025 grammar including modules, classes, generators, `async`, optional chaining, `using` declarations, import attributes, both cover grammars, and the Annex B forms. |
| Interpreter | Frames live in an explicit stack, not the host stack, so recursion is bounded by the heap and a frame can suspend. |
| Language | Closures, classes with inheritance and `super` (including assignment through it), private members, generators, async functions, async generators, `for await`, top-level `await`, destructuring, spread, `with`, labelled control flow, `try`/`catch`/`finally`, explicit resource management (`using`, `await using`, `DisposableStack`, `AsyncDisposableStack`, `SuppressedError`), and direct `eval` -- which sees the caller's bindings, `this`, `new.target`, `super`, `with` scopes, and adds its `var`s to the calling frame. |
| Modules | Compiling, linking, evaluation, live bindings, cycles, re-exports validated at link time, namespaces, dynamic `import()` with a host loader, JSON modules, text modules, and identity keyed by import attributes. |
| Regular expressions | Pattern parser, compiler and backtracking matcher: classes, quantifiers, captures, named groups scoped per alternative, back references, lookahead and lookbehind, all eight flags, `\p{...}` general categories under either spelling (`\p{Letter}` as well as `\p{L}`), the `v` flag's class-set grammar including `\q{...}` string disjunctions, and the `Symbol.match`/`replace`/`search`/`split`/`matchAll` protocols. |
| Embedding | A C ABI that is a drop-in for upstream's `libquickjs`, plus the host hooks behind it: callables and opaque data on the heap, a class's own `[[GetOwnProperty]]`, an interrupt callback whose error no `catch` can swallow, a promise hook, an unhandled-rejection tracker, and an enforceable memory limit. |
| Buffers | Resizable `ArrayBuffer` (`resize`, `resizable`, `maxByteLength`), growable `SharedArrayBuffer` (`grow`, `growable`), `transfer`, `transferToFixedLength`, `transferToImmutable`, and memory an embedder owns and lends to a buffer. |
| Standard library | `Object` (with the Annex B additions and validating `defineProperty`), `Function.prototype` (with source-faithful `toString`), `Array` (including `fromAsync`), `String`, `Number`, `BigInt`, `Boolean`, `Math`, `JSON`, `Error` and the native errors, `SuppressedError`, `Symbol`, `Map`/`Set` (with the set operations)/`WeakMap`/`WeakSet`, `Promise` (with `withResolvers` and `try`), `RegExp` (with `escape`), `Date`, `ArrayBuffer`/`SharedArrayBuffer`/`DataView` and the twelve typed arrays with species constructors, `Proxy` with the full invariant checks, `Reflect`, `WeakRef`, `FinalizationRegistry`, `Atomics`, `Iterator` with its helpers and `Iterator.concat`, `DisposableStack`, `DOMException`, `atob`/`btoa` and the `Uint8Array` base64 and hex conversions, the URI functions, `queueMicrotask`, `structuredClone`. |
| Stack traces | `Error.prototype.stack`, `Error.captureStackTrace`, `Error.stackTraceLimit`, and `Error.prepareStackTrace` with real `CallSite` objects reporting file, line, column, function, and whether the frame is native or a constructor. |
| Host integration | `qjs` command line, `print`/`console`, the `std` and `os` modules (`printf`, files by handle and by descriptor, `popen`, `exec`, pipes, signals, a real timer queue, descriptor read and write handlers driven by `poll`), the `qjs:bjson` serialiser, a file-system module loader. |
| Agents | `os.Worker` runs a module on an OS thread with a heap of its own. `postMessage` structured-clones, a `SharedArrayBuffer` crosses by reference so both agents write the same memory, and `Atomics.wait`/`notify` really park and wake. |
| Unicode | Character classes, case mapping, and all four normalisation forms (NFC, NFD, NFKC, NFKD) including Hangul, canonical ordering and the composition exclusions. |

### Checked against another engine, case by case

Upstream's suite passes, and this port's own tests pass, but neither says much
about the corners nobody wrote a test for. Two hundred small expressions --
coercion order, property enumeration, destructuring, holes, regular
expressions, `JSON`, classes, generators, proxies, collections, control flow --
were run here and under another engine and the answers compared. Ten
disagreed on the first pass, and each was a real fault here:

* `{a, ...rest}` put `a` in the rest as well, and ran a getter for it twice.
* `Object.assign` defined properties instead of writing them, so a setter on
  the target never ran.
* A `String` wrapper had no index properties at all: `Object.keys(Object("ab"))`
  was empty.
* `${o}` asked the object for a number before a string.
* `join` on an array containing itself ran out of stack instead of stopping.
* `AggregateError` did not exist, so `Promise.any` reported a `TypeError`.
* `{__proto__: p}` defined a property called `__proto__` rather than setting
  the prototype.
* `"a".includes(/a/)` answered instead of refusing.
* An array had no holes, which is recorded above.
* **`super()` never constructed.** It called the parent with an object made in
  advance, so a built-in parent -- which makes something with state no
  ordinary object has -- had its work thrown away. `class A extends Map {}`
  threw, `extends Array` was not an array, `extends Error` lost its message.
  `super()` constructs now and takes what the parent made, and `new.target`
  decides the prototype, which is what makes the result an instance of the
  class that asked for it.

A second pass went after the scopes and the objects the first pass had only
brushed against -- `eval`, parameter lists, `arguments`, early errors -- and
found ten more, now fixed as well:

* **`arguments` was an `Array`.** `Array.isArray` said true, the tag read
  `[object Array]`, `concat` spread it, `callee` was missing, and assigning
  `length` truncated it. It is an ordinary object of its own class now, with
  `length`, `callee` and the array iterator as its own properties.
* **It was not mapped to the parameters.** In sloppy code with a simple
  parameter list the two names are one binding: `f(a){ a = 2 }` is visible as
  `arguments[0]`, and writing `arguments[0]` is visible as `a`. The object
  holds the parameters' own cells, and `delete`, a read-only redefinition and
  `Object.freeze` each end the sharing where the spec says they do.
* **`let` in an `eval` leaked.** `eval("let x = 1")` left an `x` behind, at
  global scope and inside a function alike. Only `var` and function
  declarations leave anything behind now, and an indirect `eval` keeps its
  lexicals to itself too.
* **A `var` in an `eval` could redeclare a lexical binding** of the function it
  was called from -- or silently assign to an enclosing `const`, which threw a
  `TypeError` from code that should not have compiled.
* **Nothing was ever declared twice.** `let a; let a`, `let a; var a`,
  `function f(x) { let x }`, two `let`s in one `switch` -- every one of them
  compiled. They are early errors now, in upstream's wording, with Annex
  B.3.4's sloppy block functions still allowed.
* **Duplicate parameter names were always allowed**, including in strict code,
  in arrows and methods, and in a list with defaults.
* **A parameter list with an expression shared the body's scope**, so
  `f(a, b = () => a) { var a = 2 }` let the body's assignment reach the
  closure the list had made. The body gets its own variable environment now.
* **Parameters had no dead zone**, so `(a = b, b = 1) => {}` read a global `b`
  instead of throwing.
* **A parameter captured by another parameter's initialiser was never boxed**,
  so `f(a, b = () => a)` threw `ReferenceError: a is not defined`. The
  pre-scan that decides what to box never looked at the parameter list.
* **`Function.prototype.caller` and `.arguments` were ordinary lookups.** They
  are the poisoned accessors now, sharing one `%ThrowTypeError%`, which is
  what keeps a strict function's caller out of reach.

`Array.prototype.map` and friends consult `Symbol.species` as well, which the
first pass had listed as missing.

What still differs, and is known: the messages. A redeclaration reports
`invalid redefinition of lexical identifier`, which is upstream's wording, not
the other engine's; and `caller` on a *sloppy* function reads as `undefined`
rather than naming the caller, which is also upstream's behaviour.

## Upstream failures

None in the JavaScript suite: every test in `../quickjs/tests` that upstream's
own `tests.conf` runs passes here.

## The C ABI

`quickrs-capi` builds `libquickjs`, a drop-in for upstream's library: the same
symbols, the same `JSValue` layout, and upstream's own `quickjs.h` as the
header. It is behind a feature flag and outside the default workspace members,
so an ordinary build does not pay for it.

All 264 `JS_EXTERN` entry points are present, so anything written against the
header links. Upstream's own `api-test.c` compiles against it unmodified and
**every one of its 39 cases passes**, with the `libc` feature -- which adds the
`quickjs-libc.h` entry points an embedder reaches for: the `std` and `os`
modules, the helper globals, `js_std_await` and `js_std_loop`. With `capi`
alone, 38 pass; the odd one out wants the `std` module.

```sh
cargo build -p quickrs-capi --features libc --release
cc app.c -I/path/to/quickjs -Ltarget/release -lquickjs -o app
```

### Variadic entry points

`JS_ThrowTypeError` and its siblings, and `js_std_cmd`, are declared variadic.
Stable Rust cannot *define* a variadic function, so the symbol is defined in
assembly and hands its arguments to a Rust one -- which is all a variadic
prologue does. On AArch64 under Apple every variadic argument is on the stack,
so the trampoline is a register move and a tail call; on x86-64 System V it
spills the four registers a variadic argument could be in and passes the save
area along. The formatter covers the conversions upstream's own messages use
(`%s`, `%d`, `%u`, `%x` and friends, with flags and width); a conversion it
does not know is left in the message rather than silently dropped, and does not
consume an argument. On a platform neither trampoline covers, the format string
becomes the message as given.

### Other differences

* A runtime may hold several contexts, but a value belongs to the context that
  made it; upstream lets objects move between contexts of one runtime.
* `JS_WriteObject`/`JS_ReadObject` carry a module by identity rather than as
  packed bytecode: they round-trip within a runtime, which is what a module
  cache needs, but the bytes do not interchange with `qjsc` output.
* Of `JSClassExoticMethods` only `get_own_property` is consulted.
* `JS_NewContextRaw` gives a realm with nothing on its global object;
  `JS_AddIntrinsicBaseObjects` fills it in. The narrower `JS_AddIntrinsic*`
  calls each name a group inside that one set, so on their own they succeed
  without doing anything -- a realm with only some of the intrinsics is not
  something this engine can build.
* With the `capi` feature the crate installs a global allocator, which is what
  makes `JS_SetMemoryLimit` enforceable and `JS_ComputeMemoryUsage.malloc_size`
  truthful. The limit refuses allocations of 64 KB or more, which is where a
  script can run away, and lets smaller ones through so that building and
  throwing the error still has room. Do not link the `rlib` into a Rust program
  that picks its own allocator.
* `JS_SetSharedArrayBufferFunctions` does not supply the memory -- the engine
  allocates it -- but installing it does say the host is ready for agents to
  share a region, which is what upstream requires before a `SharedArrayBuffer`
  may reserve room to grow into. Through the Rust API that restriction is off
  by default; `Context::set_growable_shared_allowed` turns it on.

## Known deviations

These are deliberate, and documented rather than hidden.

1. **Bytecode format.** Instructions are a Rust enum, not a packed byte stream,
   so compiled output is not interchangeable with `qjsc`'s.
2. **An AST between parser and code generator**, where upstream is single-pass.
3. **Unicode 16.0.0**, from the host Python's UCD, where upstream builds tables
   from 17.0.0. Regenerating `unicode/tables.rs`, `unicode/category.rs` and
   `unicode/normalize_tables.rs` from UCD 17 data files closes this.
4. **No rope representation.** Upstream keeps both ropes and slices to make
   concatenation and `slice` cheap; this port has slices but copies on
   concatenation. `qjs.getStringKind` reports the same values upstream's own
   test expects, so this is a cost, not a difference in behaviour.
5. **`WeakRef` reclaims sooner, and `FinalizationRegistry` fires sooner.**
   Reference counting frees an unreferenced target immediately, so
   `new WeakRef({}).deref()` is already `undefined` and a registration becomes
   ready to clean up as soon as its target goes. The specification permits
   both; a tracing collector would not do either as early.
6. **Regular expression matching is bounded** at 2 million steps, so a
   catastrophically backtracking pattern fails instead of hanging.
7. **Assignment to a named function expression's own name** follows upstream:
   it is refused only when a `"use strict"` directive is in force, not when
   strictness comes from the code being a module.
8. **A direct `eval` boxes every binding in the compilation unit.** The
   decision is made from the source text mentioning `eval` at all, which
   costs an allocation per binding in such a unit and never correctness.
9. **`os.setReadHandler`/`setWriteHandler` need `poll`,** so on a platform
   without it -- anything not Unix -- a handler is accepted and never called.
10. **Sorting a typed array copies its elements**, so it is refused past 2^26
    of them: the scratch space is a word each, and the comparison count at
    that size is already in the billions. Upstream reaches the same answer
    through its memory limit.
11. **The call-depth limit is scaled by frame width.** Frames live on the heap,
    so the limit bounds memory rather than host stack: a function with a
    thousand arguments runs out of depth after far fewer calls than a small
    one, which keeps a runaway recursion inside the same budget either way.
