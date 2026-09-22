# quickrs-test

Runs QuickJS-ng's upstream JavaScript test suite against the Rust engine.

The harness creates a fresh context for each test, installs the host modules,
and reports failures without allowing one test's state to affect the next.

## Usage

From the repository root, with the sibling upstream checkout at `../quickjs`:

```sh
cargo run -p quickrs-test --release
```

Pass a different test directory, filter by name, or enable verbose output:

```sh
cargo run -p quickrs-test --release -- /path/to/quickjs/tests
cargo run -p quickrs-test --release -- --filter promise
cargo run -p quickrs-test --release -- --verbose
```

The suite selection follows upstream's `tests.conf`; fixtures, the benchmark,
and the worker's own module are excluded in the same way as the upstream
harness. The repository currently records 86 passing upstream tests. This is a
regression suite, not a replacement for the full `test262` conformance suite.

## License

MIT.
