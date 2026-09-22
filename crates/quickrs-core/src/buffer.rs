//! Backing bytes for an `ArrayBuffer`.

use crate::sys::prelude::*;
use crate::sys::Ptr;
use core::cell::UnsafeCell;
use core::ops::{Deref, DerefMut};

/// Memory a `SharedArrayBuffer` owns, which more than one agent may hold.
///
/// Unlike every other allocation in the engine this one is genuinely shared
/// between threads: that is what a `SharedArrayBuffer` is for, and the memory
/// model it exposes defines the races rather than forbidding them.
pub struct SharedRegion {
    data: Box<[UnsafeCell<u8>]>,
}

// SAFETY: the region holds plain bytes with no interior pointers, and
// concurrent access is the type's reason to exist. Every read and write goes
// through a raw pointer, so no `&`/`&mut` aliasing rule is relied upon.
unsafe impl Send for SharedRegion {}
unsafe impl Sync for SharedRegion {}

impl SharedRegion {
    pub fn zeroed(len: usize) -> SharedRegion {
        let mut data = Vec::new();
        data.resize_with(len, || UnsafeCell::new(0));
        SharedRegion {
            data: data.into_boxed_slice(),
        }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `UnsafeCell<u8>` has the same layout as `u8`.
        unsafe { core::slice::from_raw_parts(self.data.as_ptr().cast::<u8>(), self.data.len()) }
    }

    /// The bytes, mutable through a shared reference.
    ///
    /// Every agent holding the region may write at once; that is the contract.
    #[allow(clippy::mut_from_ref)]
    pub fn as_mut_slice(&self) -> &mut [u8] {
        // SAFETY: as above, plus the deliberate sharing this type documents.
        unsafe { core::slice::from_raw_parts_mut(self.data.as_ptr() as *mut u8, self.data.len()) }
    }
}

/// A handle to a shared region.
///
/// An `Arc`, even in a build whose ordinary pointers are `Rc`s: a region is the
/// one thing that really does cross threads. A target without atomic pointer
/// operations has no `Arc` and no threads either, so there it is an `Rc` and
/// `SharedArrayBuffer` is shared with nobody -- which is the only thing it
/// could mean on such a target.
#[cfg(target_has_atomic = "ptr")]
pub type SharedRef = alloc::sync::Arc<SharedRegion>;

#[cfg(not(target_has_atomic = "ptr"))]
pub type SharedRef = alloc::rc::Rc<SharedRegion>;

/// Memory an embedder owns and lent to a buffer.
///
/// The engine reads and writes it in place and calls `release` once, when the
/// buffer is detached or collected, so the host can free it exactly then.
pub struct External {
    ptr: *mut u8,
    len: usize,
    release: Option<Ptr<dyn ExternalMemory>>,
}

/// How the engine talks to the host about memory the host owns.
pub trait ExternalMemory: crate::host::HostSafe {
    /// Grow or shrink the block, returning where it now lives.
    ///
    /// `None` means the host could not, and the engine falls back to a copy of
    /// its own.
    fn resize(&self, ptr: *mut u8, old_len: usize, new_len: usize) -> Option<*mut u8>;

    /// Give the memory back. Called exactly once.
    fn release(&self, ptr: *mut u8, len: usize);
}

// SAFETY: the pointer names memory the host owns and promised not to touch
// while the engine holds it; the engine itself uses one heap per thread.
unsafe impl Send for External {}
unsafe impl Sync for External {}

impl External {
    /// # Safety
    ///
    /// `ptr` must point to `len` bytes that stay valid and unaliased until
    /// `release` is called.
    pub unsafe fn new(
        ptr: *mut u8,
        len: usize,
        release: Option<Ptr<dyn ExternalMemory>>,
    ) -> External {
        External { ptr, len, release }
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for External {
    fn drop(&mut self) {
        if let Some(r) = self.release.take() {
            r.release(self.ptr, self.len);
        }
    }
}

/// An `ArrayBuffer`'s bytes.
///
/// A plain buffer owns its own vector; a `SharedArrayBuffer` points at a region
/// that other agents may hold at the same time; an external one borrows memory
/// the host allocated.
pub enum Bytes {
    Owned(Vec<u8>),
    /// A shared region and how much of it is currently visible. A growable
    /// buffer reserves its maximum up front and raises the visible length,
    /// which is what lets it grow without moving memory other agents hold.
    Shared(SharedRef, usize),
    External(External),
}

impl Bytes {
    pub fn zeroed(len: usize) -> Bytes {
        Bytes::Owned(vec![0; len])
    }

    /// As [`Bytes::zeroed`], but answering `None` rather than aborting when
    /// the allocation cannot be made.
    ///
    /// Buffer sizes come straight from script, so this is the one allocation
    /// that has to be asked for rather than assumed.
    pub fn try_zeroed(len: usize) -> Option<Bytes> {
        let mut v: Vec<u8> = Vec::new();
        v.try_reserve_exact(len).ok()?;
        v.resize(len, 0);
        Some(Bytes::Owned(v))
    }

    pub fn shared(len: usize) -> Bytes {
        Bytes::shared_reserved(len, len)
    }

    /// A shared buffer of `len` bytes that may later grow to `capacity`.
    pub fn shared_reserved(len: usize, capacity: usize) -> Bytes {
        let capacity = capacity.max(len);
        Bytes::Shared(SharedRef::new(SharedRegion::zeroed(capacity)), len)
    }

    /// Take over memory the host allocated.
    ///
    /// # Safety
    ///
    /// As [`External::new`].
    pub unsafe fn external(
        ptr: *mut u8,
        len: usize,
        release: Option<Ptr<dyn ExternalMemory>>,
    ) -> Bytes {
        Bytes::External(unsafe { External::new(ptr, len, release) })
    }

    /// The region behind a shared buffer, for handing to another agent.
    pub fn region(&self) -> Option<SharedRef> {
        match self {
            Bytes::Shared(r, _) => Some(r.clone()),
            _ => None,
        }
    }

    /// Resize.
    ///
    /// A shared buffer has a fixed length for as long as any agent can see it,
    /// so it never moves. External memory is resized by asking the host; if it
    /// declines, the bytes are copied into an allocation of the engine's own
    /// and the host gets its block back.
    /// Returns false when the host owns the memory and declined to resize it,
    /// which the caller reports as an allocation failure.
    #[must_use]
    pub fn resize(&mut self, len: usize, fill: u8) -> bool {
        // Asking for the length it already has changes nothing, and must not
        // disturb memory the host owns.
        if len == self.len() {
            return true;
        }
        match self {
            Bytes::Owned(v) => {
                v.resize(len, fill);
                true
            }
            // A shared region never moves, so growth is a matter of showing
            // more of what was reserved; shrinking is not allowed at all.
            Bytes::Shared(r, visible) => {
                if len < *visible || len > r.len() {
                    return false;
                }
                *visible = len;
                true
            }
            Bytes::External(_) if len == 0 => {
                // Nothing is left to hold, so the block goes back to the host
                // rather than being reallocated to a zero size.
                *self = Bytes::Owned(Vec::new());
                true
            }
            Bytes::External(e) => {
                let old = e.len;
                let Some(p) = e.release.as_ref().and_then(|r| r.resize(e.ptr, old, len)) else {
                    return false;
                };
                e.ptr = p;
                e.len = len;
                if len > old {
                    // SAFETY: the host just said the block is `len` bytes, and
                    // the tail of a grown one is ours to initialise.
                    unsafe { core::ptr::write_bytes(p.add(old), fill, len - old) };
                }
                true
            }
        }
    }

    pub fn clear(&mut self) {
        if let Bytes::Owned(v) = self {
            v.clear();
        }
    }

    /// Whether the host owns these bytes.
    pub fn is_external(&self) -> bool {
        matches!(self, Bytes::External(_))
    }
}

impl Default for Bytes {
    fn default() -> Bytes {
        Bytes::Owned(Vec::new())
    }
}

impl Clone for Bytes {
    /// Cloning an owned buffer copies it; cloning a shared one keeps sharing.
    /// External memory cannot be shared twice, so a clone of it is a copy.
    fn clone(&self) -> Bytes {
        match self {
            Bytes::Owned(v) => Bytes::Owned(v.clone()),
            Bytes::Shared(r, n) => Bytes::Shared(r.clone(), *n),
            Bytes::External(_) => Bytes::Owned(self.to_vec()),
        }
    }
}

impl From<Vec<u8>> for Bytes {
    fn from(v: Vec<u8>) -> Bytes {
        Bytes::Owned(v)
    }
}

impl From<SharedRef> for Bytes {
    fn from(r: SharedRef) -> Bytes {
        let len = r.len();
        Bytes::Shared(r, len)
    }
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Owned(v) => v,
            Bytes::Shared(r, n) => &r.as_slice()[..*n],
            // SAFETY: the host promised the memory stays valid until release.
            Bytes::External(e) => unsafe { core::slice::from_raw_parts(e.ptr, e.len) },
        }
    }
}

impl DerefMut for Bytes {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Bytes::Owned(v) => v,
            Bytes::Shared(r, n) => &mut r.as_mut_slice()[..*n],
            // SAFETY: as above, and `&mut self` rules out engine-side aliasing.
            Bytes::External(e) => unsafe { core::slice::from_raw_parts_mut(e.ptr, e.len) },
        }
    }
}
