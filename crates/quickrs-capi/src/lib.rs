//! The QuickJS-ng C ABI, implemented on `quickrs-core`.
//!
//! Building this crate with the `capi` feature produces `libquickjs`, a
//! drop-in for upstream's library: the same symbols, the same `JSValue`
//! layout, and upstream's own `quickjs.h` as the header. Without the feature
//! the crate compiles to nothing, so an ordinary workspace build does not pay
//! for it.
//!
//! ```sh
//! cargo build -p quickrs-capi --features capi --release
//! # or, to bring the `std` and `os` modules with it:
//! cargo build -p quickrs-capi --features libc --release
//! cc app.c -I/path/to/quickjs -Ltarget/release -lquickjs -o app
//! ```
//!
//! # What a caller sees
//!
//! Upstream exports `JS_DupValue` and `JS_FreeValue` as real functions rather
//! than inlining a poke at a reference-count header, so the heap layout is not
//! part of the contract: a `JSValue` here carries an opaque pointer that *is*
//! a reference, and the same object always yields the same pointer.
//!
//! # Where it differs
//!
//! * The `printf`-style entry points work through an assembly trampoline, since
//!   stable Rust cannot define a variadic function; see [`varargs`] for which
//!   platforms that covers and which conversions it renders.
//! * `JS_WriteObject`/`JS_ReadObject` carry a module by identity rather than
//!   as packed bytecode, so they round-trip within a runtime but do not
//!   interchange with `qjsc` output.
//! * With the `capi` feature this crate installs a global allocator, so that
//!   `JS_SetMemoryLimit` can be enforced. That is a choice a final artefact
//!   may make; do not link the `rlib` into a Rust program that picks its own.
//! * A runtime may hold several contexts, but a value belongs to the context
//!   that made it; upstream lets objects move between contexts of one runtime.
//! * Of `JSClassExoticMethods` only `get_own_property` is consulted; the rest
//!   are accepted and ignored.
//! * `JS_SetSharedArrayBufferFunctions` does not supply the memory, but
//!   installing it does allow a `SharedArrayBuffer` to reserve room to grow
//!   into, which is the rule upstream states.
//!
//! Each of these is spelled out in the project's `PARITY.md`.

#![cfg(feature = "capi")]

pub mod alloc;
pub mod api_core;
pub mod api_misc;
pub mod api_obj;
pub mod classes;
pub mod conv;
#[cfg(feature = "libc")]
pub mod libc_compat;
pub mod state;
pub mod types;
pub mod varargs;

/// Counting the bytes held is what makes `JS_SetMemoryLimit` enforceable and
/// `JS_ComputeMemoryUsage` truthful. See [`alloc`] for why it lives here.
#[global_allocator]
static ALLOCATOR: alloc::Counting = alloc::Counting;

pub use types::*;
