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
use crate::sys::{lock, HashSet, Lock, Ptr, SlotBool, SlotU8, SlotUsize, WeakPtr};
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
        self.value.borrow()
    }

    #[inline]
    pub fn borrow_mut(&self) -> lock::WriteGuard<'_, T> {
        self.value.borrow_mut()
    }

    #[inline]
    pub fn try_borrow(&self) -> Result<lock::ReadGuard<'_, T>, lock::BorrowError> {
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
    /// Allocations since the last collection.
    alloc_count: SlotUsize,
    /// Collect once this many allocations have accumulated.
    threshold: SlotUsize,
    enabled: SlotBool,
    /// Re-entrancy guard: the collector must not run inside itself.
    collecting: SlotBool,
}

const INITIAL_THRESHOLD: usize = 4096;

impl Default for GcHeap {
    fn default() -> Self {
        Self::new()
    }
}

impl GcHeap {
    pub fn new() -> Self {
        GcHeap {
            cells: Lock::new(Vec::new()),
            alloc_count: SlotUsize::new(0),
            threshold: SlotUsize::new(INITIAL_THRESHOLD),
            enabled: SlotBool::new(true),
            collecting: SlotBool::new(false),
        }
    }

    /// Allocate `value` and enrol it in the cycle collector.
    pub fn alloc<T: Trace + 'static>(&self, value: T) -> Gc<T> {
        let gc = Gc::new(value);
        let known: WeakPtr<GcCell<T>> = Ptr::downgrade(&gc.ptr);
        let forgotten: WeakPtr<GcCell<dyn Trace>> = known;
        self.cells.borrow_mut().push(WeakGc { ptr: forgotten });
        self.alloc_count.set(self.alloc_count.get() + 1);
        gc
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

    /// Run a full cycle collection. Returns the number of cells torn down.
    pub fn collect(&self) -> usize {
        if self.collecting.get() {
            return 0;
        }
        self.collecting.set(true);
        let freed = self.collect_inner();
        self.collecting.set(false);
        freed
    }

    fn collect_inner(&self) -> usize {
        // Snapshot the live set. Dropping cells during the walk would invalidate
        // the registry, so we hold strong handles for the duration.
        let live: Vec<Gc<dyn Trace>> = {
            let cells = self.cells.borrow();
            cells.iter().filter_map(|e| e.upgrade()).collect()
        };

        // The snapshot itself adds one reference per cell; discount it.
        const SNAPSHOT_REF: usize = 1;

        // Phase 1 -- seed each cell's scratch count with its true refcount.
        for cell in &live {
            cell.gc_set_scratch(cell.gc_strong_count().saturating_sub(SNAPSHOT_REF));
            cell.gc_set_color(Color::Gray as u8);
        }

        // Phase 2 -- subtract references that originate inside the object graph.
        // Whatever is left is held from outside it (globals, the VM stack, Rust
        // locals), i.e. a root.
        let index: HashSet<usize> = live.iter().map(|c| c.gc_addr()).collect();
        let mut decrementer = DecRefTracer { index: &index };
        for cell in &live {
            cell.gc_trace(&mut decrementer);
        }

        // Phase 3 -- everything with a surviving reference is a root; mark the
        // transitive closure black.
        let mut work: Vec<Gc<dyn Trace>> = Vec::new();
        for cell in &live {
            if cell.gc_scratch() > 0 && cell.gc_color() != Color::Black as u8 {
                cell.gc_set_color(Color::Black as u8);
                work.push(cell.clone());
            }
        }
        while let Some(cell) = work.pop() {
            let mut marker = MarkTracer { work: &mut work };
            cell.gc_trace(&mut marker);
        }

        // Phase 4 -- anything still gray is unreachable and part of a cycle.
        let garbage: Vec<&Gc<dyn Trace>> = live
            .iter()
            .filter(|c| c.gc_color() == Color::Gray as u8)
            .collect();
        let freed = garbage.len();

        // Tear down in two steps so that a cell's `clear` can still safely
        // observe (but not resurrect) its cycle peers.
        for cell in &garbage {
            cell.gc_set_color(Color::Removed as u8);
        }
        for cell in &garbage {
            cell.gc_clear();
        }

        // Reset survivors for the next round.
        for cell in &live {
            if cell.gc_color() != Color::Removed as u8 {
                cell.gc_set_color(Color::White as u8);
            }
        }

        drop(live);

        self.prune();
        self.alloc_count.set(0);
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

/// Phase 2 visitor: one decrement per internal reference.
struct DecRefTracer<'a> {
    index: &'a HashSet<usize>,
}

impl<'a> Tracer for DecRefTracer<'a> {
    fn visit(&mut self, cell: &dyn AnyGc) {
        // Only cells in the snapshot participate; anything else was allocated
        // after the snapshot and is by definition rooted.
        if self.index.contains(&cell.gc_addr()) {
            cell.gc_set_scratch(cell.gc_scratch().saturating_sub(1));
        }
    }
}

/// Phase 3 visitor: paint reachable cells black.
struct MarkTracer<'a> {
    work: &'a mut Vec<Gc<dyn Trace>>,
}

impl<'a> Tracer for MarkTracer<'a> {
    fn visit(&mut self, cell: &dyn AnyGc) {
        if cell.gc_color() != Color::Black as u8 {
            cell.gc_set_color(Color::Black as u8);
            self.work.push(cell.gc_erased());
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
