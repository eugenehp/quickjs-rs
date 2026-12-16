//! Garbage collection.
//!
//! QuickJS uses reference counting for prompt reclamation plus a mark-and-sweep
//! pass that breaks reference cycles. We mirror that design:
//!
//! * `Gc<T>` is an `Rc`-backed handle, so ordinary (acyclic) garbage dies as soon
//!   as the last handle is dropped -- including handles that only live in Rust
//!   locals, which is what makes the collector safe without a shadow stack.
//! * The runtime keeps a `Weak` registry of every live cell so the cycle
//!   collector can enumerate the heap without keeping it alive.
//!
//! The cycle collector is the same trial-deletion scheme QuickJS implements in
//! `gc_decref`/`gc_scan`: subtract all *internal* references from each cell's
//! refcount; whatever still has a positive count is referenced from outside the
//! object graph and is therefore a root; everything unreachable from a root is a
//! cycle and gets torn down.

use crate::sys::prelude::*;
use crate::sys::{lock, Lock, Ptr, SlotBool, SlotU8, SlotUsize, WeakPtr};
use core::fmt;
use core::ops::Deref;

/// Per-cell colour used by the cycle collector.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Color {
    /// Not currently being collected.
    White = 0,
    /// Refcount has been decremented for each inbound internal reference.
    Gray = 1,
    /// Proven reachable from outside the object graph.
    Black = 2,
    /// Scheduled for teardown.
    Removed = 3,
}

/// A heap cell: the payload plus the collector's bookkeeping.
pub struct GcCell<T: Trace + ?Sized> {
    /// Scratch refcount used during cycle collection.
    scratch: SlotUsize,
    /// Current [`Color`], stored as its discriminant so the slot stays `Copy`.
    color: SlotU8,
    /// Set once the cell's contents have been dropped by the collector.
    dead: SlotBool,
    value: Lock<T>,
}

impl<T: Trace + ?Sized> GcCell<T> {
    #[inline]
    pub fn borrow(&self) -> lock::ReadGuard<'_, T> {
        count_event!("borrow");
        self.value.borrow()
    }

    #[inline]
    pub fn borrow_mut(&self) -> lock::WriteGuard<'_, T> {
        count_event!("borrow_mut");
        self.value.borrow_mut()
    }

    #[inline]
    pub fn try_borrow(&self) -> Result<lock::ReadGuard<'_, T>, lock::BorrowError> {
        count_event!("borrow_try");
        self.value.try_borrow()
    }

    #[inline]
    pub fn try_borrow_mut(&self) -> Result<lock::WriteGuard<'_, T>, lock::BorrowMutError> {
        self.value.try_borrow_mut()
    }

    /// True once the cycle collector has torn this cell down. Reaching a dead
    /// cell means a finalizer resurrected a reference to it; callers treat the
    /// contents as empty rather than trusting them.
    #[inline]
    pub fn is_dead(&self) -> bool {
        self.dead.get()
    }
}

/// A strong handle to a heap cell.
pub struct Gc<T: Trace + ?Sized> {
    ptr: Ptr<GcCell<T>>,
}

impl<T: Trace> Gc<T> {
    pub fn new(value: T) -> Self {
        Gc {
            ptr: Ptr::new(GcCell {
                scratch: SlotUsize::new(0),
                color: SlotU8::new(Color::White as u8),
                dead: SlotBool::new(false),
                value: Lock::new(value),
            }),
        }
    }
}

impl<T: Trace + ?Sized> Gc<T> {
    #[inline]
    pub fn as_cell(&self) -> &GcCell<T> {
        &self.ptr
    }

    #[inline]
    pub fn downgrade(&self) -> WeakGc<T> {
        WeakGc {
            ptr: Ptr::downgrade(&self.ptr),
        }
    }

    /// Pointer identity, which is what JavaScript's `===` means for objects.
    #[inline]
    pub fn ptr_eq(a: &Self, b: &Self) -> bool {
        Ptr::ptr_eq(&a.ptr, &b.ptr)
    }

    /// Stable address, usable as a hash key for object identity.
    #[inline]
    pub fn addr(&self) -> usize {
        Ptr::as_ptr(&self.ptr) as *const u8 as usize
    }

    #[inline]
    pub fn strong_count(&self) -> usize {
        Ptr::strong_count(&self.ptr)
    }

    /// The collector is the only permitted weak observer. A retained
    /// weak handle must never be allowed to observe a future activation.
    pub(crate) fn private_to_frame(&self) -> bool {
        Ptr::weak_count(&self.ptr) == 1 && Ptr::strong_count(&self.ptr) == 1
    }

    /// Give up this handle as a raw pointer that still owns its reference.
    ///
    /// For an embedder that has to hold a reference somewhere the compiler
    /// cannot see it -- across a C ABI, say. Every pointer taken out here has
    /// to be given back to [`Gc::from_raw`] exactly once.
    #[inline]
    pub fn into_raw(self) -> *const GcCell<T> {
        Ptr::into_raw(self.ptr)
    }

    /// The address this handle would hand out, without giving up the handle.
    ///
    /// Two handles to the same cell give the same address, which is what makes
    /// it usable as an identity across a boundary.
    #[inline]
    pub fn as_raw(&self) -> *const GcCell<T> {
        Ptr::as_ptr(&self.ptr)
    }

    /// Take back a reference handed out by [`Gc::into_raw`].
    ///
    /// # Safety
    ///
    /// `raw` must have come from [`Gc::into_raw`] on a handle of the same type
    /// and must not have been given back already.
    #[inline]
    pub unsafe fn from_raw(raw: *const GcCell<T>) -> Gc<T> {
        Gc {
            ptr: unsafe { Ptr::from_raw(raw) },
        }
    }

    /// Borrow a raw pointer as a handle without consuming the reference.
    ///
    /// # Safety
    ///
    /// As [`Gc::from_raw`], except that the reference stays where it was: the
    /// returned handle owns a new one of its own.
    #[inline]
    pub unsafe fn clone_from_raw(raw: *const GcCell<T>) -> Gc<T> {
        let borrowed = core::mem::ManuallyDrop::new(unsafe { Ptr::from_raw(raw) });
        Gc {
            ptr: Ptr::clone(&borrowed),
        }
    }
}

impl<T: Trace + ?Sized> Clone for Gc<T> {
    #[inline]
    fn clone(&self) -> Self {
        count_event!("gc_clone");
        Gc {
            ptr: Ptr::clone(&self.ptr),
        }
    }
}

impl<T: Trace + ?Sized> Deref for Gc<T> {
    type Target = GcCell<T>;
    #[inline]
    fn deref(&self) -> &GcCell<T> {
        &self.ptr
    }
}

impl<T: Trace + ?Sized> PartialEq for Gc<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Gc::ptr_eq(self, other)
    }
}
impl<T: Trace + ?Sized> Eq for Gc<T> {}

impl<T: Trace + ?Sized> core::hash::Hash for Gc<T> {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.addr().hash(state)
    }
}

impl<T: Trace + ?Sized> fmt::Debug for Gc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gc(0x{:x})", self.addr())
    }
}

/// A non-owning handle, used by the heap registry and by `WeakRef`/`WeakMap`.
pub struct WeakGc<T: Trace + ?Sized> {
    ptr: WeakPtr<GcCell<T>>,
}

impl<T: Trace + ?Sized> WeakGc<T> {
    #[inline]
    pub fn upgrade(&self) -> Option<Gc<T>> {
        self.ptr.upgrade().map(|ptr| Gc { ptr })
    }

    /// Address of the cell even if it is gone; only valid for identity
    /// comparison against a live `Gc` obtained from the same allocation.
    #[inline]
    pub fn addr(&self) -> usize {
        self.ptr.as_ptr() as *const u8 as usize
    }

    #[inline]
    pub fn is_alive(&self) -> bool {
        self.ptr.strong_count() > 0
    }
}

impl<T: Trace + ?Sized> Clone for WeakGc<T> {
    fn clone(&self) -> Self {
        WeakGc {
            ptr: WeakPtr::clone(&self.ptr),
        }
    }
}

/// Visitor handed to `Trace::trace`.
pub trait Tracer {
    fn visit(&mut self, cell: &dyn AnyGc);
}

/// Type-erased view of a heap cell, so the collector can walk a heterogeneous
/// object graph.
pub trait AnyGc {
    fn gc_addr(&self) -> usize;
    fn gc_scratch(&self) -> usize;
    fn gc_set_scratch(&self, n: usize);
    fn gc_color(&self) -> u8;
    fn gc_set_color(&self, c: u8);
    fn gc_strong_count(&self) -> usize;
    fn gc_trace(&self, tracer: &mut dyn Tracer);
    /// Drop the cell's outgoing references, breaking any cycle it is part of.
    fn gc_clear(&self);
    /// The same cell, with its type forgotten, so the collector can keep hold
    /// of it without boxing one handle per object.
    fn gc_erased(&self) -> Gc<dyn Trace>;
}

/// The collector's view of a cell, written once for every `T` and delegated
/// to by the two `AnyGc` impls below -- one for a cell whose type is known,
/// one for a cell whose type has already been forgotten.
impl<T: Trace + ?Sized + 'static> Gc<T> {
    fn scratch(&self) -> usize {
        self.ptr.scratch.get()
    }
    fn set_scratch(&self, n: usize) {
        self.ptr.scratch.set(n)
    }
    fn color(&self) -> u8 {
        self.ptr.color.get()
    }
    fn set_color(&self, c: u8) {
        self.ptr.color.set(c)
    }
    fn cell_strong_count(&self) -> usize {
        Ptr::strong_count(&self.ptr)
    }
    fn trace_cell(&self, tracer: &mut dyn Tracer) {
        // A cell that is mutably borrowed is being operated on by a live Rust
        // frame; that frame is a root, so skipping its edges is conservative
        // (we may retain garbage, never free live data).
        if let Ok(v) = self.ptr.try_borrow() {
            v.trace(tracer);
        }
    }
    fn clear_cell(&self) {
        self.ptr.dead.set(true);
        if let Ok(mut v) = self.ptr.try_borrow_mut() {
            v.clear();
        }
    }
}

/// A cell whose type is still known. Forgetting it is an unsizing coercion,
/// which stable Rust will make at a binding with a written-out type but not
/// inside a call or a struct literal -- hence the two steps.
impl<T: Trace + 'static> AnyGc for Gc<T> {
    fn gc_erased(&self) -> Gc<dyn Trace> {
        let known: Ptr<GcCell<T>> = Ptr::clone(&self.ptr);
        let forgotten: Ptr<GcCell<dyn Trace>> = known;
        Gc { ptr: forgotten }
    }
    fn gc_addr(&self) -> usize {
        self.addr()
    }
    fn gc_scratch(&self) -> usize {
        self.scratch()
    }
    fn gc_set_scratch(&self, n: usize) {
        self.set_scratch(n)
    }
    fn gc_color(&self) -> u8 {
        self.color()
    }
    fn gc_set_color(&self, c: u8) {
        self.set_color(c)
    }
    fn gc_strong_count(&self) -> usize {
        self.cell_strong_count()
    }
    fn gc_trace(&self, tracer: &mut dyn Tracer) {
        self.trace_cell(tracer)
    }
    fn gc_clear(&self) {
        self.clear_cell()
    }
}

/// A cell the collector already holds erased, where forgetting the type again
/// is nothing but a clone.
impl AnyGc for Gc<dyn Trace> {
    fn gc_erased(&self) -> Gc<dyn Trace> {
        self.clone()
    }
    fn gc_addr(&self) -> usize {
        self.addr()
    }
    fn gc_scratch(&self) -> usize {
        self.scratch()
    }
    fn gc_set_scratch(&self, n: usize) {
        self.set_scratch(n)
    }
    fn gc_color(&self) -> u8 {
        self.color()
    }
    fn gc_set_color(&self, c: u8) {
        self.set_color(c)
    }
    fn gc_strong_count(&self) -> usize {
        self.cell_strong_count()
    }
    fn gc_trace(&self, tracer: &mut dyn Tracer) {
        self.trace_cell(tracer)
    }
    fn gc_clear(&self) {
        self.clear_cell()
    }
}

/// Implemented by every type that can hold references to other heap cells.
pub trait Trace: 'static {
    /// Report every heap cell directly referenced by `self`, once per reference.
    fn trace(&self, tracer: &mut dyn Tracer);

    /// Drop all outgoing heap references. Called by the cycle collector to break
    /// a cycle; the cell itself is then freed by refcounting.
    fn clear(&mut self);
}

/// Registry of every live cell, plus the collector itself.
pub struct GcHeap {
    /// Every cell, weakly. Held as erased handles rather than boxed ones: a
    /// box here would be a second allocation for every object the engine
    /// makes, and a third for every object every collection walks.
    cells: Lock<Vec<WeakGc<dyn Trace>>>,
    // Empty outside a scan. The backing store is bounded, never a root.
    scan_storage: Lock<Vec<Snapshot>>,
    /// Allocations since the last collection.
    alloc_count: SlotUsize,
    retired: SlotUsize,
    completed: SlotUsize,
    /// Collect once this many allocations have accumulated.
    threshold: SlotUsize,
    skipped: SlotUsize,
    enabled: SlotBool,
    /// Re-entrancy guard: the collector must not run inside itself.
    collecting: SlotBool,
}

// Keep the amount of weak storage released at a time small. Four
// such batches still give the original 4096 allocation cycle interval.
const INITIAL_THRESHOLD: usize = 1024;

impl Default for GcHeap {
    fn default() -> Self {
        Self::new()
    }
}

impl GcHeap {
    pub fn new() -> Self {
        GcHeap {
            cells: Lock::new(Vec::new()),
            scan_storage: Lock::new(Vec::new()),
            alloc_count: SlotUsize::new(0),
            retired: SlotUsize::new(0),
            completed: SlotUsize::new(0),
            threshold: SlotUsize::new(INITIAL_THRESHOLD),
            skipped: SlotUsize::new(0),
            enabled: SlotBool::new(true),
            collecting: SlotBool::new(false),
        }
    }

    /// Allocate `value` and enrol it in the cycle collector.
    pub fn alloc<T: Trace + 'static>(&self, value: T) -> Gc<T> {
        count_event!("gc_alloc");
        let gc = Gc::new(value);
        let known: WeakPtr<GcCell<T>> = Ptr::downgrade(&gc.ptr);
        let forgotten: WeakPtr<GcCell<dyn Trace>> = known;
        let mut cells = self.cells.borrow_mut();
        // A hint only. Pruning can move the registry slot and collection
        // reuses scratch for its own pinned table.
        gc.ptr.scratch.set(cells.len());
        cells.push(WeakGc { ptr: forgotten });
        let n = self.alloc_count.get() + 1;
        self.alloc_count.set(n);
        // Amortize freeing expired weak handles across allocations. Look
        // behind the active frame, never touching the survivor prefix.
        // The collection threshold and the maximum cycle delay are unchanged.
        if n & 31 == 0 && n - self.retired.get() >= 96 {
            let end = cells.len() - 64;
            let before = cells.len();
            for i in (end - 32..end).rev() {
                if !cells[i].is_alive() {
                    if cells.len() == before {
                        gc.ptr.scratch.set(i);
                    }
                    cells.swap_remove(i);
                }
            }
            self.retired.set(self.retired.get() + before - cells.len());
        }
        gc
    }

    /// One strong owner and exactly one weak owner, proved to be this
    /// registry. A lone external weak handle or a stale slot is a miss.
    #[inline]
    pub(crate) fn owns_unique<T: Trace>(&self, cell: &Gc<T>) -> bool {
        cell.private_to_frame()
            && !cell.is_dead()
            && !self.collecting.get()
            && self
                .cells
                .borrow()
                .get(cell.ptr.scratch.get())
                .is_some_and(|weak| weak.addr() == cell.addr())
    }

    /// Number of registered cells that are still alive.
    pub fn live_count(&self) -> usize {
        self.cells.borrow().iter().filter(|e| e.is_alive()).count()
    }

    pub fn set_enabled(&self, on: bool) {
        self.enabled.set(on)
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.get()
    }

    /// True when enough has been allocated to justify a collection.
    pub fn should_collect(&self) -> bool {
        self.enabled.get()
            && !self.collecting.get()
            && self.alloc_count.get() >= self.threshold.get()
    }

    /// Discard dead weak handles without tracing the whole graph when
    /// reference counting reclaimed most allocations. Bound cycle deferral.
    pub(crate) fn collect_automatic(&self) {
        if self.skipped.get() == 3 {
            self.collect();
            return;
        }
        // Only newly registered weak entries contribute to this heuristic.
        // Keep the survivor prefix untouched until the next full collection.
        let removed = {
            let mut cells = self.cells.borrow_mut();
            let before = cells.len();
            let start = before.saturating_sub(self.alloc_count.get() - self.retired.get());
            for i in (start..before).rev() {
                if !cells[i].is_alive() {
                    cells.swap_remove(i);
                }
            }
            self.retired.get() + before - cells.len()
        };
        if removed >= self.alloc_count.get() - self.alloc_count.get() / 4 {
            self.skipped.set(self.skipped.get() + 1);
            self.alloc_count.set(0);
            self.retired.set(0);
        } else {
            self.collect();
        }
    }

    /// Run a full cycle collection. Returns the number of cells torn down.
    pub fn collect(&self) -> usize {
        count_event!("collections");
        if self.collecting.get() {
            return 0;
        }
        self.collecting.set(true);
        self.skipped.set(0);
        let freed = self.collect_inner();
        self.completed.set(self.completed.get().wrapping_add(1));
        self.collecting.set(false);
        freed
    }

    /// Full cycle scans completed, excluding cheap weak-slot pruning.
    pub fn collection_count(&self) -> usize {
        self.completed.get()
    }

    fn collect_inner(&self) -> usize {
        // Snapshot the live set. Dropping cells during the walk would invalidate
        // the registry, so we hold strong handles for the duration.
        let mut live: Vec<Snapshot> = {
            let mut cells = self.cells.borrow_mut();
            let mut snapshot = core::mem::take(&mut *self.scan_storage.borrow_mut());
            snapshot.reserve_exact(cells.len());
            cells.retain(|e| {
                if let Some(cell) = e.upgrade() {
                    // The upgraded handle is the only extra strong reference.
                    let refs = core::cell::Cell::new(cell.gc_strong_count().saturating_sub(1));
                    cell.gc_set_scratch(snapshot.len());
                    cell.gc_set_color(Color::Gray as u8);
                    snapshot.push(Snapshot { cell, refs });
                    true
                } else {
                    false
                }
            });
            snapshot
        };

        // Subtract internal edges. The pinned table doubles as a membership
        // index and the mark stack holds slots, never extra strong handles.
        let mut decrementer = DecRefTracer(&live);
        for entry in &live {
            entry.cell.gc_trace(&mut decrementer);
        }
        let mut marker = MarkTracer {
            live: &live,
            head: usize::MAX,
        };
        for (slot, entry) in live.iter().enumerate() {
            if entry.refs.get() != 0 {
                entry.cell.gc_set_color(Color::Black as u8);
                marker.push(slot);
            }
        }
        while let Some(slot) = marker.pop() {
            live[slot].cell.gc_trace(&mut marker);
        }

        // Phase 4 -- anything still gray is unreachable and part of a cycle.
        // Every cell remains pinned by the snapshot. Mark all peers before
        // invoking clear; avoid a second allocation even for cycle-heavy heaps.
        let mut freed = 0;
        for Snapshot { cell, .. } in &live {
            if cell.gc_color() == Color::Gray as u8 {
                cell.gc_set_color(Color::Removed as u8);
                freed += 1;
            }
        }
        if freed != 0 {
            for Snapshot { cell, .. } in &live {
                if cell.gc_color() == Color::Removed as u8 {
                    cell.gc_clear();
                }
            }
        }
        for Snapshot { cell, .. } in &live {
            if cell.gc_color() != Color::Removed as u8 {
                cell.gc_set_color(Color::White as u8);
            }
        }
        live.clear();
        // Never hold either lock while dropping the last strong handle.
        if live.capacity() <= 4096 {
            *self.scan_storage.borrow_mut() = live;
        }
        self.prune();
        self.alloc_count.set(0);
        self.retired.set(0);
        // Grow the threshold with the surviving heap so collection stays
        // proportional to live data rather than to total allocations.
        let live_now = self.cells.borrow().len();
        self.threshold
            .set(core::cmp::max(INITIAL_THRESHOLD, live_now));
        freed
    }

    /// Drop registry slots whose cell is gone.
    fn prune(&self) {
        let mut cells = self.cells.borrow_mut();
        cells.retain(|e| e.is_alive());
    }
}

struct Snapshot {
    cell: Gc<dyn Trace>,
    refs: core::cell::Cell<usize>,
}

// A stale index, another heap's cell or a fresh allocation can alias a
// slot number. Only the identical pinned allocation may use that slot.
fn snapshot_index(live: &[Snapshot], cell: &dyn AnyGc) -> Option<usize> {
    let i = cell.gc_scratch();
    (live.get(i)?.cell.gc_addr() == cell.gc_addr()).then_some(i)
}

struct DecRefTracer<'a>(&'a [Snapshot]);

impl Tracer for DecRefTracer<'_> {
    fn visit(&mut self, cell: &dyn AnyGc) {
        if let Some(i) = snapshot_index(self.0, cell) {
            let refs = &self.0[i].refs;
            refs.set(refs.get().saturating_sub(1));
        }
    }
}

struct MarkTracer<'a> {
    live: &'a [Snapshot],
    head: usize,
}

impl MarkTracer<'_> {
    // The external count is no longer needed after choosing roots.
    // Every blackened slot is pushed once, so it can hold the prior head
    // without allocating a second work vector on the triggering frame.
    fn push(&mut self, slot: usize) {
        self.live[slot].refs.set(self.head);
        self.head = slot;
    }

    fn pop(&mut self) -> Option<usize> {
        let slot = self.head;
        self.head = self.live.get(slot)?.refs.get();
        Some(slot)
    }
}

impl Tracer for MarkTracer<'_> {
    fn visit(&mut self, cell: &dyn AnyGc) {
        if cell.gc_color() == Color::Gray as u8 {
            if let Some(i) = snapshot_index(self.live, cell) {
                cell.gc_set_color(Color::Black as u8);
                self.push(i);
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::arc_with_non_send_sync)]
mod tests {
    use super::*;
    use core::cell::Cell as StdCell;

    /// A node that can point at other nodes, so cycles can be built.
    struct Node {
        links: Vec<Gc<Node>>,
        /// Shared tally so a test can observe when the payload is torn down.
        dropped: Ptr<StdCell<usize>>,
    }

    impl Trace for Node {
        fn trace(&self, tracer: &mut dyn Tracer) {
            for l in &self.links {
                tracer.visit(l);
            }
        }

        fn clear(&mut self) {
            self.dropped.set(self.dropped.get() + 1);
            self.links.clear();
        }
    }

    fn node(heap: &GcHeap, dropped: &Ptr<StdCell<usize>>) -> Gc<Node> {
        heap.alloc(Node {
            links: Vec::new(),
            dropped: dropped.clone(),
        })
    }

    #[test]
    fn recycling_checks_the_actual_weak_owner() {
        let heap = GcHeap::new();
        let other = GcHeap::new();
        let tally = Ptr::new(StdCell::new(0));
        let a = node(&heap, &tally);
        let b = node(&other, &tally);
        assert!(heap.owns_unique(&a));
        assert!(!heap.owns_unique(&b));
        let link = a.downgrade();
        assert!(!heap.owns_unique(&a));
        drop(link);
        let plain = Gc::new(Node {
            links: Vec::new(),
            dropped: tally,
        });
        let external = plain.downgrade();
        assert!(!heap.owns_unique(&plain));
        assert!(external.upgrade().is_some());
    }

    #[test]
    fn snapshot_slots_are_heap_local() {
        let a = GcHeap::new();
        let b = GcHeap::new();
        let count = Ptr::new(StdCell::new(0));
        let local = node(&a, &count);
        let foreign = node(&b, &count);
        local
            .borrow_mut()
            .links
            .extend([local.clone(), foreign.clone()]);
        foreign.borrow_mut().links.push(foreign.clone());
        drop(foreign);
        assert_eq!(b.collect(), 0);
        assert_eq!(a.collect(), 0);
        assert_eq!(count.get(), 0);
        drop(local);
        assert_eq!(a.collect(), 1);
        assert_eq!(b.collect(), 1);
        assert_eq!(a.collection_count(), 2);
    }

    #[test]
    fn acyclic_garbage_dies_without_the_collector() {
        let heap = GcHeap::new();
        let dropped = Ptr::new(StdCell::new(0));
        {
            let a = node(&heap, &dropped);
            let b = node(&heap, &dropped);
            a.borrow_mut().links.push(b);
            assert_eq!(heap.live_count(), 2);
        }
        // Reference counting alone reclaims a chain with no cycle.
        assert_eq!(heap.live_count(), 0, "refcounting frees acyclic garbage");
    }

    #[test]
    fn collector_breaks_a_cycle() {
        let heap = GcHeap::new();
        let dropped = Ptr::new(StdCell::new(0));
        {
            let a = node(&heap, &dropped);
            let b = node(&heap, &dropped);
            a.borrow_mut().links.push(b.clone());
            b.borrow_mut().links.push(a.clone());
        }
        // The cycle keeps both alive despite being unreachable.
        assert_eq!(heap.live_count(), 2, "a cycle survives refcounting");

        let freed = heap.collect();
        assert_eq!(freed, 2, "both cycle members are collected");
        assert_eq!(dropped.get(), 2);
        assert_eq!(heap.live_count(), 0);
    }

    #[test]
    fn collector_keeps_a_cycle_that_is_still_rooted() {
        let heap = GcHeap::new();
        let dropped = Ptr::new(StdCell::new(0));
        let a = node(&heap, &dropped);
        let b = node(&heap, &dropped);
        a.borrow_mut().links.push(b.clone());
        b.borrow_mut().links.push(a.clone());

        // `a` and `b` are still held by this frame, so the cycle is reachable.
        let freed = heap.collect();
        assert_eq!(freed, 0, "an externally held cycle is not garbage");
        assert_eq!(dropped.get(), 0);
        assert_eq!(heap.live_count(), 2);

        drop(a);
        drop(b);
        assert_eq!(heap.collect(), 2, "it is collected once the roots go away");
    }

    #[test]
    fn collector_handles_self_reference() {
        let heap = GcHeap::new();
        let dropped = Ptr::new(StdCell::new(0));
        {
            let a = node(&heap, &dropped);
            a.borrow_mut().links.push(a.clone());
        }
        assert_eq!(heap.live_count(), 1);
        assert_eq!(heap.collect(), 1, "a self-loop is a cycle of one");
        assert_eq!(dropped.get(), 1);
    }

    #[test]
    fn collector_handles_a_partially_rooted_graph() {
        let heap = GcHeap::new();
        let dropped = Ptr::new(StdCell::new(0));
        let root = node(&heap, &dropped);
        {
            // root -> a <-> b  : reachable, must survive
            let a = node(&heap, &dropped);
            let b = node(&heap, &dropped);
            a.borrow_mut().links.push(b.clone());
            b.borrow_mut().links.push(a.clone());
            root.borrow_mut().links.push(a);

            // c <-> d : unreachable, must go
            let c = node(&heap, &dropped);
            let d = node(&heap, &dropped);
            c.borrow_mut().links.push(d.clone());
            d.borrow_mut().links.push(c.clone());
        }
        assert_eq!(heap.live_count(), 5);
        assert_eq!(heap.collect(), 2, "only the unreachable cycle is freed");
        assert_eq!(heap.live_count(), 3);
        assert_eq!(dropped.get(), 2);
    }

    #[test]
    fn duplicate_edges_are_counted_once_each() {
        let heap = GcHeap::new();
        let dropped = Ptr::new(StdCell::new(0));
        {
            let a = node(&heap, &dropped);
            let b = node(&heap, &dropped);
            // Two edges from a to b, so b's refcount is 3 (a x2 + the local).
            a.borrow_mut().links.push(b.clone());
            a.borrow_mut().links.push(b.clone());
            b.borrow_mut().links.push(a.clone());
        }
        assert_eq!(
            heap.collect(),
            2,
            "both decrements land, so neither looks externally rooted"
        );
    }

    #[test]
    fn automatic_pruning_does_not_defer_cycles_indefinitely() {
        let heap = GcHeap::new();
        let dropped = Ptr::new(StdCell::new(0));
        let cycle = node(&heap, &dropped);
        cycle.borrow_mut().links.push(cycle.clone());
        drop(cycle);
        for _ in 0..4 {
            for _ in 0..4096 {
                drop(node(&heap, &dropped));
            }
            assert!(heap.should_collect());
            heap.collect_automatic();
        }
        assert_eq!(heap.live_count(), 0);
    }

    #[test]
    fn allocation_threshold_triggers_eventually() {
        let heap = GcHeap::new();
        assert!(!heap.should_collect(), "a fresh heap has nothing to do");
        let dropped = Ptr::new(StdCell::new(0));
        for _ in 0..5000 {
            let a = node(&heap, &dropped);
            a.borrow_mut().links.push(a.clone());
        }
        assert!(heap.should_collect(), "enough allocation schedules a pass");
        heap.collect();
        assert!(!heap.should_collect(), "collecting resets the counter");
    }

    /// `sync` exists so a runtime can move between threads; if the graph types
    /// are not `Send` that has silently failed.
    #[test]
    #[cfg(feature = "sync")]
    fn graph_types_are_send_under_the_sync_feature() {
        fn assert_send<T: Send>() {}
        assert_send::<Gc<crate::object::JsObject>>();
        assert_send::<crate::value::Value>();
        assert_send::<crate::string::JsStr>();
    }
}
