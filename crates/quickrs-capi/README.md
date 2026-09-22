# quickrs-capi

A C ABI implementation for [`quickrs-core`](https://crates.io/crates/quickrs-core)
with the public surface expected by QuickJS-ng's `quickjs.h`.

## Build a drop-in library

The crate is intentionally excluded from the workspace's default members. Build
it explicitly with the C API feature:

```sh
cargo build -p quickrs-capi --features capi --release
```

To include the `std` and `os` helpers from `quickjs-libc.h`, use `libc` instead:

```sh
cargo build -p quickrs-capi --features libc --release
```

The resulting library keeps the upstream artifact name, `libquickjs`, so an
existing C build can link against it with the upstream headers:

```sh
cc app.c -I/path/to/quickjs -Ltarget/release -lquickjs -o app
```

The upstream `api-test.c` passes against the generated library. This is C API
drop-in compatibility, not bytecode compatibility: serialized output cannot be
exchanged with `qjsc`, and the deliberate runtime differences are documented in
`PARITY.md` in the repository.

## Features

- `capi`: exports the `JS_*` C API symbols.
- `libc`: also exports the `js_std_*` and `js_os_*` helpers; implies `capi`.

The `capi` build installs a global allocator so QuickJS memory limits can be
enforced. Do not link its Rust `rlib` into an application that selects a
conflicting global allocator.

## License

MIT.
