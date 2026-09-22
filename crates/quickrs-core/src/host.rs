//! Hooks an embedder uses to put its own callables and data on the heap.
//!
//! The engine never looks inside what a host attaches: it calls the callback,
//! traces the values the host declared, and runs the finaliser when the object
//! dies. The C API in `quickrs-capi` is built entirely out of these, but nothing
//! here is specific to C.

use crate::context::Context;
use crate::gc::{Trace, Tracer};
use crate::sys::prelude::*;
use crate::sys::Ptr;
use crate::value::{JsResult, Value};

/// The thread-safety a host type needs in this build.
///
/// With the `sync` feature the engine's pointers are `Arc`s, so anything they
/// hold has to be `Send + Sync`; without it nothing crosses a thread and the
/// bound is empty.
#[cfg(feature = "sync")]
pub trait HostSafe: Send + Sync {}
#[cfg(feature = "sync")]
impl<T: Send + Sync + ?Sized> HostSafe for T {}

#[cfg(not(feature = "sync"))]
pub trait HostSafe {}
#[cfg(not(feature = "sync"))]
impl<T: ?Sized> HostSafe for T {}

/// A callable an embedder supplied.
///
/// `data` is whatever the host asked to have kept alive alongside the
/// function, handed back on every call; `new_target` is `undefined` unless the
/// function is being constructed.
pub trait HostCallable: HostSafe {
    fn call(
        &self,
        ctx: &mut Context,
        this: &Value,
        args: &[Value],
        data: &[Value],
        new_target: &Value,
    ) -> JsResult<Value>;
}

/// Run when an object carrying host data is collected.
pub trait HostFinalizer: HostSafe {
    fn finalize(&self, class_id: u32, opaque: usize);
}

/// A host's own answers to the object operations, for a class that behaves
/// unlike an ordinary object.
///
/// Only the operations an embedder actually overrides need answering; the
/// default is `None`, which means "do what an ordinary object would".
pub trait HostExotic: HostSafe {
    /// `[[GetOwnProperty]]`. `None` means the property is not there and the
    /// ordinary lookup should not be retried.
    fn get_own_property(
        &self,
        ctx: &mut Context,
        object: &crate::gc::Gc<crate::object::JsObject>,
        key: &crate::value::PropKey,
    ) -> JsResult<Option<crate::object::Property>>;
}

/// Host data attached to an object.
///
/// `opaque` is a token the engine only ever copies -- typically a pointer the
/// host cast -- while `data` holds JavaScript values that have to stay alive
/// and be visible to the cycle collector.
pub struct HostObject {
    /// Which host class this object belongs to, so a host can check before
    /// trusting `opaque`.
    pub class_id: u32,
    pub opaque: usize,
    pub finalizer: Option<Ptr<dyn HostFinalizer>>,
    /// Set when the class overrides an object operation.
    pub exotic: Option<Ptr<dyn HostExotic>>,
    pub data: Vec<Value>,
}

impl Trace for HostObject {
    fn trace(&self, tracer: &mut dyn Tracer) {
        for v in &self.data {
            v.trace(tracer);
        }
    }

    fn clear(&mut self) {
        self.data.clear();
    }
}

impl Drop for HostObject {
    fn drop(&mut self) {
        if let Some(f) = &self.finalizer {
            f.finalize(self.class_id, self.opaque);
        }
    }
}
