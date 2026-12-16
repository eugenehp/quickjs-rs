//! Optional process allocator for an isolated script worker. Install once
//! with #[global_allocator]. Counters cover requested Rust bytes including
//! VM, strings, objects and host allocations in the same process. Use an
//! OS process limit as well for stacks, libraries and allocator overhead.
//! An infallible allocation at the ceiling may terminate the worker.
use core::alloc::{GlobalAlloc, Layout};
use core::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::alloc::System;

pub struct WorkerAllocator {
    live: AtomicUsize,
    peak: AtomicUsize,
    limit: usize,
}
impl WorkerAllocator {
    /// Immutable ceiling prevents races with concurrent allocation.
    pub const fn new(limit: usize) -> Self {
        Self {
            live: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            limit,
        }
    }
    pub fn live(&self) -> usize {
        self.live.load(Relaxed)
    }
    pub fn peak(&self) -> usize {
        self.peak.load(Relaxed)
    }
    fn reserve(&self, n: usize) -> bool {
        if let Ok(old) = self.live.fetch_update(Relaxed, Relaxed, |v| {
            v.checked_add(n).filter(|v| *v <= self.limit)
        }) {
            if old + n > self.peak.load(Relaxed) {
                self.peak.fetch_max(old + n, Relaxed);
            }
            true
        } else {
            false
        }
    }
    fn release(&self, n: usize) {
        self.live.fetch_sub(n, Relaxed);
    }
}
// SAFETY: forward the exact pointer and layout to System, never allocate
// during accounting, and roll back growth if System rejects a request.
unsafe impl GlobalAlloc for WorkerAllocator {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if !self.reserve(l.size()) {
            return core::ptr::null_mut();
        }
        let p = unsafe { System.alloc(l) };
        if p.is_null() {
            self.release(l.size())
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        self.release(l.size());
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        let growth = size.saturating_sub(l.size());
        if growth > 0 && !self.reserve(growth) {
            return core::ptr::null_mut();
        }
        let out = unsafe { System.realloc(p, l, size) };
        if out.is_null() {
            self.release(growth)
        } else if size < l.size() {
            self.release(l.size() - size)
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refused_growth_leaves_previous_allocation_live() {
        let a = WorkerAllocator::new(64);
        let layout = Layout::from_size_align(40, 8).unwrap();
        // SAFETY: all operations below use the originating allocator and exact layouts.
        unsafe {
            let p = a.alloc(layout);
            assert!(!p.is_null());
            assert!(a.alloc(layout).is_null());
            assert!(a.realloc(p, layout, 65).is_null());
            assert_eq!(a.live(), 40);
            let p = a.realloc(p, layout, 64);
            assert!(!p.is_null());
            let p = a.realloc(p, Layout::from_size_align(64, 8).unwrap(), 16);
            assert!(!p.is_null());
            assert_eq!((a.live(), a.peak()), (16, 64));
            a.dealloc(p, Layout::from_size_align(16, 8).unwrap());
            assert_eq!(a.live(), 0);
        }
    }
}
