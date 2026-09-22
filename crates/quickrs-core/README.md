# quickrs-core

The reusable Rust implementation of the QuickJS-ng JavaScript engine.

`quickrs-core` provides the parser, compiler, interpreter, garbage collector,
JavaScript built-ins, modules, regular expressions, promises, generators, and
host-independent runtime APIs. It supports `no_std` targets with `alloc`.

## Usage

```toml
[dependencies]
quickrs-core = "0.16.2"
```

```rust
use quickrs_core::prelude::*;

let mut context = Context::new();
let value = context.eval("1 + 2")?;
assert_eq!(context.to_rust_string(&value)?, "3");
# Ok::<(), quickrs_core::value::Value>(())
```

The [`prelude`](https://docs.rs/quickrs-core/0.16.2/quickrs_core/prelude/index.html)
contains the types most embedders need. More specialized APIs are organized by
module, including `context`, `object`, `value`, `module`, and `gc`.

## Features

- `std` (default): host integration and standard-library support.
- `sync`: use thread-safe runtime storage and make runtimes movable between
  threads.
- `async`: expose `Future`-based evaluation and job pumping.
- `unicode-normalize` (default): install `String.prototype.normalize`.
- `unicode-properties` (default): enable Unicode property escapes in regular
  expressions.

Disable the default features for a `no_std` build:

```sh
cargo build -p quickrs-core --no-default-features
```

This crate's bytecode is an internal representation and is not compatible with
QuickJS `qjsc` output. See the repository's `PARITY.md` for runtime differences.

## License

MIT.
