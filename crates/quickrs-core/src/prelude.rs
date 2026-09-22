//! Commonly used types for embedding the QuickJS engine.
//!
//! This module is intentionally small: it gathers the types most applications
//! need without hiding the rest of the crate's module structure.

pub use crate::context::Context;
pub use crate::gc::Gc;
pub use crate::object::{CtorKind, JsObject, NativeFn, PropFlags};
pub use crate::string::JsStr;
pub use crate::symbol::Symbol;
pub use crate::value::{JsResult, PropKey, Value};
