# quickrs

The `quickrs` command-line JavaScript engine.

It combines [`quickrs-core`](https://crates.io/crates/quickrs-core) with
[`quickrs-libc`](https://crates.io/crates/quickrs-libc) to run scripts with the
host modules and globals expected by QuickJS-ng.

## Install and run

```sh
cargo install quickrs
quickrs script.js
```

Evaluate source directly or force module/script mode:

```sh
quickrs --eval 'console.log(1 + 2)'
quickrs --module app.js
quickrs --script app.js
```

A file ending in `.mjs`, or one containing module syntax, is treated as a
module automatically. Use `quickrs --help` for the complete option list.

## Library choice

For embedding from Rust, depend on `quickrs-core` directly. Add
`quickrs-libc` when the application needs file access, timers, workers, or the
`std` and `os` JavaScript modules. This package is the executable shell, not
the reusable engine library.

## License

MIT.
