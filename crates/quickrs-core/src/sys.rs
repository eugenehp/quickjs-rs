//! Portability layer.
//!
//! Everything whose implementation depends on a cargo feature lives here, so
//! the rest of the engine can be written once:
//!
//! * **`std`** (default) -- without it the crate is `#![no_std]` and float math
//!   comes from `libm` instead of the standard library.
//! * **`sync`** -- swaps the reference-counted pointer from `Rc` to `Arc` and
//!   the interior-mutability cells to synchronised equivalents, which is what
//!   makes a `Runtime` movable between threads.
//!
//! Prefer these aliases over naming `Rc`/`RefCell`/`HashMap` directly; using the
//! concrete types would silently break one of the feature combinations.

pub use core::cell::Cell as PlainCell;

/// Items that `no_std` drops from the prelude. Every module imports this.
pub mod prelude {
    pub use alloc::borrow::ToOwned;
    pub use alloc::boxed::Box;
    pub use alloc::format;
    pub use alloc::string::{String, ToString};
    pub use alloc::vec;
    pub use alloc::vec::Vec;
}

// ---------------------------------------------------------------------------
// Reference-counted pointer
// ---------------------------------------------------------------------------

#[cfg(not(feature = "sync"))]
pub use alloc::rc::{Rc as Ptr, Weak as WeakPtr};

#[cfg(feature = "sync")]
pub use alloc::sync::{Arc as Ptr, Weak as WeakPtr};

// `sync` exists to let a runtime move between threads, which needs `Arc` and so
// needs atomics. Saying so here is clearer than the several dozen errors that
// a missing `alloc::sync` produces further down.
#[cfg(all(feature = "sync", not(target_has_atomic = "ptr")))]
compile_error!(
    "the `sync` feature needs atomic pointer operations, which this target does \
     not have; build without it for a single-threaded runtime"
);

// ---------------------------------------------------------------------------
// Maps
// ---------------------------------------------------------------------------

pub use hashbrown::{HashMap, HashSet};

// ---------------------------------------------------------------------------
// Interior mutability
// ---------------------------------------------------------------------------

#[cfg(not(feature = "sync"))]
mod cells {
    use core::cell::Cell;

    macro_rules! slot {
        ($name:ident, $ty:ty) => {
            /// A `Copy` value mutable through a shared reference.
            #[derive(Debug, Default)]
            pub struct $name(Cell<$ty>);

            impl $name {
                #[inline]
                pub const fn new(v: $ty) -> Self {
                    $name(Cell::new(v))
                }
                #[inline]
                pub fn get(&self) -> $ty {
                    self.0.get()
                }
                #[inline]
                pub fn set(&self, v: $ty) {
                    self.0.set(v)
                }
            }
        };
    }

    slot!(SlotUsize, usize);
    slot!(SlotU32, u32);
    slot!(SlotU8, u8);
    slot!(SlotBool, bool);
}

#[cfg(feature = "sync")]
mod cells {
    use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, AtomicUsize, Ordering};

    macro_rules! slot {
        ($name:ident, $ty:ty, $atomic:ty) => {
            /// A `Copy` value mutable through a shared reference.
            ///
            /// Relaxed ordering is sufficient: these hold collector bookkeeping
            /// and memoised hashes, none of which publish other data.
            #[derive(Debug, Default)]
            pub struct $name($atomic);

            impl $name {
                #[inline]
                pub const fn new(v: $ty) -> Self {
                    $name(<$atomic>::new(v))
                }
                #[inline]
                pub fn get(&self) -> $ty {
                    self.0.load(Ordering::Relaxed)
                }
                #[inline]
                pub fn set(&self, v: $ty) {
                    self.0.store(v, Ordering::Relaxed)
                }
            }
        };
    }

    slot!(SlotUsize, usize, AtomicUsize);
    slot!(SlotU32, u32, AtomicU32);
    slot!(SlotU8, u8, AtomicU8);
    slot!(SlotBool, bool, AtomicBool);
}

pub use cells::{SlotBool, SlotU32, SlotU8, SlotUsize};

/// Shared mutable state.
///
/// Without `sync` this is a plain `RefCell`. With `sync` it is a reader-writer
/// lock, since an `Arc` can only be `Send` when its contents are `Sync`.
#[cfg(not(feature = "sync"))]
pub mod lock {
    use core::cell::{Ref, RefCell, RefMut};

    pub use core::cell::{BorrowError, BorrowMutError};

    #[derive(Debug, Default)]
    pub struct Lock<T: ?Sized>(RefCell<T>);

    pub type ReadGuard<'a, T> = Ref<'a, T>;
    pub type WriteGuard<'a, T> = RefMut<'a, T>;

    impl<T> Lock<T> {
        #[inline]
        pub fn new(v: T) -> Self {
            Lock(RefCell::new(v))
        }
    }

    impl<T: ?Sized> Lock<T> {
        #[inline]
        pub fn borrow(&self) -> ReadGuard<'_, T> {
            self.0.borrow()
        }
        #[inline]
        pub fn borrow_mut(&self) -> WriteGuard<'_, T> {
            self.0.borrow_mut()
        }
        #[inline]
        pub fn try_borrow(&self) -> Result<ReadGuard<'_, T>, BorrowError> {
            self.0.try_borrow()
        }
        #[inline]
        pub fn try_borrow_mut(&self) -> Result<WriteGuard<'_, T>, BorrowMutError> {
            self.0.try_borrow_mut()
        }
    }
}

#[cfg(feature = "sync")]
pub mod lock {
    use core::cell::UnsafeCell;
    use core::ops::{Deref, DerefMut};
    use core::sync::atomic::{AtomicIsize, Ordering};

    /// Returned when a borrow would conflict with one already outstanding.
    #[derive(Debug)]
    pub struct BorrowError;
    #[derive(Debug)]
    pub struct BorrowMutError;

    /// A spinning reader-writer lock.
    ///
    /// A spin lock rather than a blocking one because `no_std` has no parking
    /// primitive, and because contention is not expected: a runtime is driven by
    /// one thread at a time, and this exists to satisfy `Arc`'s `Sync` bound
    /// rather than to arbitrate real concurrency.
    #[derive(Default)]
    pub struct Lock<T: ?Sized> {
        /// -1 while write-locked, otherwise the number of active readers.
        state: AtomicIsize,
        value: UnsafeCell<T>,
    }

    // Safety: all access to `value` goes through `state`, which serialises a
    // writer against every other borrow.
    unsafe impl<T: ?Sized + Send> Send for Lock<T> {}
    unsafe impl<T: ?Sized + Send> Sync for Lock<T> {}

    impl<T> Lock<T> {
        #[inline]
        pub fn new(v: T) -> Self {
            Lock {
                state: AtomicIsize::new(0),
                value: UnsafeCell::new(v),
            }
        }
    }

    pub struct ReadGuard<'a, T: ?Sized> {
        lock: &'a Lock<T>,
    }

    impl<'a, T: ?Sized> Deref for ReadGuard<'a, T> {
        type Target = T;
        #[inline]
        fn deref(&self) -> &T {
            // Safety: a read guard exists only while `state >= 1`, which
            // excludes any writer.
            unsafe { &*self.lock.value.get() }
        }
    }

    impl<'a, T: ?Sized> Drop for ReadGuard<'a, T> {
        #[inline]
        fn drop(&mut self) {
            self.lock.state.fetch_sub(1, Ordering::Release);
        }
    }

    pub struct WriteGuard<'a, T: ?Sized> {
        lock: &'a Lock<T>,
    }

    impl<'a, T: ?Sized> Deref for WriteGuard<'a, T> {
        type Target = T;
        #[inline]
        fn deref(&self) -> &T {
            // Safety: a write guard is exclusive, so no other guard exists.
            unsafe { &*self.lock.value.get() }
        }
    }

    impl<'a, T: ?Sized> DerefMut for WriteGuard<'a, T> {
        #[inline]
        fn deref_mut(&mut self) -> &mut T {
            // Safety: as above; the guard holds the only access.
            unsafe { &mut *self.lock.value.get() }
        }
    }

    impl<'a, T: ?Sized> Drop for WriteGuard<'a, T> {
        #[inline]
        fn drop(&mut self) {
            self.lock.state.store(0, Ordering::Release);
        }
    }

    impl<T: ?Sized> Lock<T> {
        pub fn try_borrow(&self) -> Result<ReadGuard<'_, T>, BorrowError> {
            loop {
                let cur = self.state.load(Ordering::Relaxed);
                if cur < 0 {
                    return Err(BorrowError);
                }
                if self
                    .state
                    .compare_exchange_weak(cur, cur + 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return Ok(ReadGuard { lock: self });
                }
                core::hint::spin_loop();
            }
        }

        pub fn try_borrow_mut(&self) -> Result<WriteGuard<'_, T>, BorrowMutError> {
            match self
                .state
                .compare_exchange(0, -1, Ordering::Acquire, Ordering::Relaxed)
            {
                Ok(_) => Ok(WriteGuard { lock: self }),
                Err(_) => Err(BorrowMutError),
            }
        }

        #[inline]
        pub fn borrow(&self) -> ReadGuard<'_, T> {
            self.try_borrow().expect("value is mutably borrowed")
        }

        #[inline]
        pub fn borrow_mut(&self) -> WriteGuard<'_, T> {
            self.try_borrow_mut().expect("value is already borrowed")
        }
    }

    impl<T: ?Sized + core::fmt::Debug> core::fmt::Debug for Lock<T> {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            match self.try_borrow() {
                Ok(v) => f.debug_tuple("Lock").field(&&*v).finish(),
                Err(_) => f.write_str("Lock(<locked>)"),
            }
        }
    }
}

pub use lock::Lock;

// ---------------------------------------------------------------------------
// Float math
// ---------------------------------------------------------------------------

/// The floating-point operations `core` does not provide.
///
/// `Math.*` and the number formatters both route through here so that a
/// `no_std` build behaves identically to a hosted one.
pub mod fmath {
    /// Each entry pairs the `std` method name with libm's, which differ for
    /// the logarithms.
    macro_rules! unary {
        ($( $name:ident => $libm:ident ),* $(,)?) => {
            $(
                #[inline]
                pub fn $name(x: f64) -> f64 {
                    #[cfg(feature = "std")]
                    { f64::$name(x) }
                    #[cfg(not(feature = "std"))]
                    { libm::$libm(x) }
                }
            )*
        };
    }

    unary!(
        floor => floor,
        ceil => ceil,
        round => round,
        trunc => trunc,
        sqrt => sqrt,
        cbrt => cbrt,
        exp => exp,
        exp2 => exp2,
        exp_m1 => expm1,
        log2 => log2,
        log10 => log10,
        ln => log,
        ln_1p => log1p,
        sin => sin,
        cos => cos,
        tan => tan,
        asin => asin,
        acos => acos,
        atan => atan,
        sinh => sinh,
        cosh => cosh,
        tanh => tanh,
        asinh => asinh,
        acosh => acosh,
        atanh => atanh,
    );

    #[inline]
    pub fn abs(x: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            x.abs()
        }
        #[cfg(not(feature = "std"))]
        {
            libm::fabs(x)
        }
    }

    #[inline]
    pub fn fract(x: f64) -> f64 {
        x - trunc(x)
    }

    #[inline]
    pub fn pow(x: f64, y: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            x.powf(y)
        }
        #[cfg(not(feature = "std"))]
        {
            libm::pow(x, y)
        }
    }

    #[inline]
    pub fn powi(x: f64, n: i32) -> f64 {
        #[cfg(feature = "std")]
        {
            x.powi(n)
        }
        #[cfg(not(feature = "std"))]
        {
            libm::pow(x, n as f64)
        }
    }

    #[inline]
    pub fn atan2(y: f64, x: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            y.atan2(x)
        }
        #[cfg(not(feature = "std"))]
        {
            libm::atan2(y, x)
        }
    }

    #[inline]
    pub fn hypot(x: f64, y: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            x.hypot(y)
        }
        #[cfg(not(feature = "std"))]
        {
            libm::hypot(x, y)
        }
    }

    /// Floating-point remainder with the sign of `x`, which is what `%` means
    /// for JavaScript numbers.
    #[inline]
    pub fn rem(x: f64, y: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            x % y
        }
        #[cfg(not(feature = "std"))]
        {
            libm::fmod(x, y)
        }
    }
}
