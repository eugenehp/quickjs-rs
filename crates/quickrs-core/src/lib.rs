//! A pure-Rust implementation of the QuickJS-ng JavaScript engine.
//!
//! The module layout follows the upstream C sources so the two can be read side
//! by side: [`string`] and [`names`] cover `JSString`/`JSAtom`, [`num`] covers
//! `dtoa.c` and the BigInt code, and so on.
//!
//! # Feature flags
//!
//! | feature | effect |
//! |---|---|
//! | `std` *(default)* | Host integration. Without it the crate is `#![no_std]` and needs only `alloc`. |
//! | `sync` | Makes `Runtime` movable between threads by switching `Rc` to `Arc` and the cells to atomics. |
//! | `async` | `Future`-based evaluation and job pumping, with no executor dependency. |
//!
//! Everything a feature switches lives in [`sys`]; the rest of the engine is
//! written once against those aliases.

#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;

#[cfg(feature = "diagnostics")]
pub mod diagnostics;

macro_rules! count_event {
    ($key:literal) => {{
        #[cfg(feature = "diagnostics")]
        crate::diagnostics::event($key);
    }};
}

pub mod ast;
pub mod r#async;
pub mod async_generator;
pub mod buffer;
pub mod builtins;
pub mod bytecode;
pub mod compiler;
pub mod context;
pub mod eval;
pub mod gc;
pub mod generator;
pub mod host;
pub mod lexer;
pub mod module;
pub mod names;
pub mod num;
pub mod object;
pub mod ops;
pub mod parser;
pub mod prelude;
pub mod regexp;
pub mod string;
pub mod symbol;
pub mod sys;
pub mod unicode;
pub mod value;
pub mod vm;

#[cfg(feature = "std")]
pub mod worker_memory;
