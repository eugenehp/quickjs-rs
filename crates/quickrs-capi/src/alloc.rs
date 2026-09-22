//! Allocation accounting, so `JS_SetMemoryLimit` means something.
//!
//! Upstream routes every allocation through the runtime and can therefore
//! count and cap them. This crate reaches the same place from the other end:
//! it installs a global allocator that keeps a running total and refuses a
//! request that would pass the limit. The engine asks for the allocations a
//! script controls -- buffer and string sizes -- rather than assuming them, so
//! a refusal surfaces as an exception rather than an abort.
//!
//! The allocator is defined here rather than in the engine because a library
//! must not choose one for its dependents; `quickrs-capi` with the `capi` feature
//! is a final artefact -- a `cdylib` or `staticlib` a C program links -- so it
//! is the right place to choose.

use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

/// Bytes currently held.
static ALLOCATED: AtomicUsize = AtomicUsize::new(0);

/// The ceiling. `usize::MAX` means none, which is where it starts.
static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

/// How much the process is holding, which `JS_ComputeMemoryUsage` reports.
pub fn allocated() -> usize {
    ALLOCATED.load(Ordering::Relaxed)
}

/// Cap what may be held. Zero clears the cap, as upstream's does.
pub fn set_limit(limit: usize) {
    LIMIT.store(
        if limit == 0 { usize::MAX } else { limit },
        Ordering::Relaxed,
    );
}

pub struct Counting;

// SAFETY: every path forwards to the system allocator with the same layout it
// was given, and the counter is only bookkeeping alongside.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !take(layout.size()) {
            return core::ptr::null_mut();
        }
        let p = unsafe { System.alloc(layout) };
        if p.is_null() {
            give(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !take(layout.size()) {
            return core::ptr::null_mut();
        }
        let p = unsafe { System.alloc_zeroed(layout) };
        if p.is_null() {
            give(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        give(layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() && !take(new_size - layout.size()) {
            return core::ptr::null_mut();
        }
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if p.is_null() {
            if new_size > layout.size() {
                give(new_size - layout.size());
            }
        } else if new_size < layout.size() {
            give(layout.size() - new_size);
        }
        p
    }
}

/// The smallest request the limit is allowed to refuse.
///
/// A refusal becomes a null pointer, and Rust aborts on any allocation that is
/// not explicitly asked for with `try_reserve`. The engine asks for the bulk
/// ones -- buffers, strings -- because their sizes come from script; the small
/// bookkeeping ones it does not, and those are also what building and throwing
/// the error needs. So the limit bites where a script can run away and leaves
/// the headroom to report it.
const BULK: usize = 64 * 1024;

/// Account for `size` more bytes, refusing if that would pass the limit.
fn take(size: usize) -> bool {
    let limit = LIMIT.load(Ordering::Relaxed);
    if limit == usize::MAX || size < BULK {
        ALLOCATED.fetch_add(size, Ordering::Relaxed);
        return true;
    }
    // A compare-and-swap loop, so two threads cannot both slip past the last
    // of the budget.
    let mut held = ALLOCATED.load(Ordering::Relaxed);
    loop {
        let Some(next) = held.checked_add(size) else {
            return false;
        };
        if next > limit {
            return false;
        }
        match ALLOCATED.compare_exchange_weak(held, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => held = actual,
        }
    }
}

fn give(size: usize) {
    ALLOCATED.fetch_sub(size, Ordering::Relaxed);
}
