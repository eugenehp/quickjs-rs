# quickrs-libc

Host integration for [`quickrs-core`](https://crates.io/crates/quickrs-core),
modeled after QuickJS-ng's `quickjs-libc.c`.

This crate installs the host-facing globals and modules used by the command-line
engine and upstream test suite:

- `print`, `console`, `gc`, and `scriptArgs`
- the `std` module for files, errors, and process helpers
- the `os` module for timers, workers, and platform operations
- `qjs:bjson` serialization helpers

## Usage

```toml
[dependencies]
quickrs-core = "0.16.2"
quickrs-libc = "0.16.2"
```

```rust
use quickrs_core::prelude::Context;

let mut context = Context::new();
quickrs_libc::install(&mut context);
# Ok::<(), quickrs_core::value::Value>(())
```

`quickrs-libc` requires the standard library and a host environment. The core
engine remains usable without it on `no_std` targets. Use
`quickrs_libc::FileLoader` when installing a file-backed module loader.

## License

MIT.
