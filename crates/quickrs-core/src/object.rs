//! Objects: classes, property storage, and the prototype link.
//!
//! Property *order* is observable in JavaScript -- `Object.keys`, `for...in`,
//! `JSON.stringify` and spread all expose it -- and the rule is not insertion
//! order: integer-like keys come first in ascending numeric order, then string
//! keys in insertion order, then symbol keys in insertion order. [`PropertyMap`]
//! stores insertion order and applies the integer-first rule when the key list
//! is materialised, so the common case costs nothing.

use crate::bytecode::Closure;
use crate::gc::{Gc, Trace, Tracer};
use crate::string::JsStr;
use crate::sys::prelude::*;
use crate::sys::{HashMap, Ptr};
use crate::value::{PropKey, Value};

/// Built-in class identifiers, in the same order as upstream's `JS_CLASS_*`.
///
/// The class decides an object's internal slots, how `Object.prototype
/// .toString` tags it, and which exotic behaviours apply.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u16)]
pub enum ClassId {
    Object = 1,
    Array,
    Error,
    Number,
    String,
    Boolean,
    Symbol,
    Arguments,
    MappedArguments,
    Date,
    ModuleNamespace,
    CFunction,
    BytecodeFunction,
    BoundFunction,
    CFunctionData,
    CClosure,
    GeneratorFunction,
    ForInIterator,
    RegExp,
    ArrayBuffer,
    SharedArrayBuffer,
    Uint8ClampedArray,
    Int8Array,
    Uint8Array,
    Int16Array,
    Uint16Array,
    Int32Array,
    Uint32Array,
    BigInt64Array,
    BigUint64Array,
    Float16Array,
    Float32Array,
    Float64Array,
    DataView,
    BigInt,
    Map,
    Set,
    WeakMap,
    WeakSet,
    Iterator,
    IteratorConcat,
    IteratorHelper,
    IteratorWrap,
    MapIterator,
    SetIterator,
    ArrayIterator,
    StringIterator,
    RegExpStringIterator,
    Generator,
    DisposableStack,
    Proxy,
    Promise,
    PromiseResolveFunction,
    PromiseRejectFunction,
    AsyncFunction,
    AsyncFunctionResolve,
    AsyncFunctionReject,
    AsyncFromSyncIterator,
    AsyncGeneratorFunction,
    AsyncGenerator,
    AsyncDisposableStack,
    WeakRef,
    FinalizationRegistry,
    DomException,
    CallSite,
    RawJson,
}

impl ClassId {
    /// The highest discriminant, which bounds [`ClassId::from_u16`].
    const LAST: ClassId = ClassId::RawJson;

    /// The class's own name, which is what an embedder asking through the C
    /// API gets back. Unlike [`ClassId::to_string_tag`] this is the class, not
    /// the `[object X]` tag: an `Error` subclass is still `Error`, but a
    /// `Uint8Array` is `Uint8Array` rather than the shared `Object` tag.
    /// The class a numeric id stands for, or `None` if it names none.
    ///
    /// The discriminants are stable: an embedder reaching through the C API
    /// holds them.
    pub fn from_u16(id: u16) -> Option<ClassId> {
        (1..=Self::LAST as u16)
            .contains(&id)
            // SAFETY: the range check is exactly the set of discriminants,
            // which run consecutively from 1.
            .then(|| unsafe { core::mem::transmute::<u16, ClassId>(id) })
    }

    pub fn class_name(self) -> alloc::string::String {
        use ClassId::*;
        match self {
            // Every callable form is just `Function` to an embedder.
            CFunction | BytecodeFunction | BoundFunction | CFunctionData => "Function".into(),
            // Every other variant is named after its class already, so the
            // derived `Debug` spelling is the answer.
            other => alloc::format!("{other:?}"),
        }
    }

    /// The name `Object.prototype.toString` reports, i.e. the `[object X]` tag
    /// for classes that have a built-in one.
    pub fn to_string_tag(self) -> &'static str {
        use ClassId::*;
        match self {
            Array => "Array",
            Error | DomException => "Error",
            Number => "Number",
            String => "String",
            Boolean => "Boolean",
            Symbol => "Symbol",
            Arguments | MappedArguments => "Arguments",
            Date => "Date",
            RegExp => "RegExp",
            CFunction
            | BytecodeFunction
            | BoundFunction
            | CFunctionData
            | CClosure
            | GeneratorFunction
            | AsyncFunction
            | AsyncGeneratorFunction
            | PromiseResolveFunction
            | PromiseRejectFunction
            | AsyncFunctionResolve
            | AsyncFunctionReject => "Function",
            _ => "Object",
        }
    }

    /// True for the classes that are callable, which is what `typeof` reports as
    /// `"function"` and what `IsCallable` tests.
    pub fn is_function(self) -> bool {
        use ClassId::*;
        matches!(
            self,
            CFunction
                | BytecodeFunction
                | BoundFunction
                | CFunctionData
                | CClosure
                | GeneratorFunction
                | AsyncFunction
                | AsyncGeneratorFunction
                | PromiseResolveFunction
                | PromiseRejectFunction
                | AsyncFunctionResolve
                | AsyncFunctionReject
        )
    }

    /// True for the twelve typed-array classes.
    pub fn is_typed_array(self) -> bool {
        use ClassId::*;
        matches!(
            self,
            Uint8ClampedArray
                | Int8Array
                | Uint8Array
                | Int16Array
                | Uint16Array
                | Int32Array
                | Uint32Array
                | BigInt64Array
                | BigUint64Array
                | Float16Array
                | Float32Array
                | Float64Array
        )
    }

    /// Bytes per element for a typed-array class.
    pub fn element_size(self) -> Option<usize> {
        use ClassId::*;
        Some(match self {
            Uint8ClampedArray | Int8Array | Uint8Array => 1,
            Int16Array | Uint16Array | Float16Array => 2,
            Int32Array | Uint32Array | Float32Array => 4,
            BigInt64Array | BigUint64Array | Float64Array => 8,
            _ => return None,
        })
    }
}

/// Property attributes.
///
/// A plain `u16` bitset rather than a struct of `bool`s, because these are
/// copied on every property read and are frequently tested in groups.
#[derive(Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct PropFlags(pub u16);

impl PropFlags {
    pub const CONFIGURABLE: PropFlags = PropFlags(1 << 0);
    pub const WRITABLE: PropFlags = PropFlags(1 << 1);
    pub const ENUMERABLE: PropFlags = PropFlags(1 << 2);
    /// Marks the `length` of an array, whose writability is tracked but which is
    /// never an ordinary data property.
    pub const LENGTH: PropFlags = PropFlags(1 << 3);

    /// The attributes a plain assignment creates: all three set.
    pub const C_W_E: PropFlags = PropFlags(0b111);
    /// What most built-in methods get: writable and configurable, not enumerable.
    pub const C_W: PropFlags = PropFlags(0b011);
    /// What a Web IDL attribute gets: an enumerable, configurable accessor.
    pub const C_E: PropFlags = PropFlags(0b101);
    /// What built-in accessors and constructor `prototype` links get.
    pub const NONE: PropFlags = PropFlags(0);

    #[inline]
    pub const fn contains(self, other: PropFlags) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: PropFlags) -> PropFlags {
        PropFlags(self.0 | other.0)
    }

    #[inline]
    pub const fn without(self, other: PropFlags) -> PropFlags {
        PropFlags(self.0 & !other.0)
    }

    #[inline]
    pub const fn configurable(self) -> bool {
        self.contains(PropFlags::CONFIGURABLE)
    }

    #[inline]
    pub const fn writable(self) -> bool {
        self.contains(PropFlags::WRITABLE)
    }

    #[inline]
    pub const fn enumerable(self) -> bool {
        self.contains(PropFlags::ENUMERABLE)
    }

    /// Build from the three spec booleans.
    pub const fn from_parts(configurable: bool, writable: bool, enumerable: bool) -> PropFlags {
        PropFlags((configurable as u16) | ((writable as u16) << 1) | ((enumerable as u16) << 2))
    }
}

impl core::fmt::Debug for PropFlags {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{}{}{}",
            if self.configurable() { "c" } else { "-" },
            if self.writable() { "w" } else { "-" },
            if self.enumerable() { "e" } else { "-" },
        )
    }
}

/// What a property holds: a value, or a getter/setter pair.
#[derive(Clone)]
pub enum PropValue {
    Value(Value),
    /// Boxed because accessors are rare -- a few dozen in a whole realm --
    /// and a pair of values held inline would widen every ordinary property
    /// by a word. The indirection costs nothing next to the call an accessor
    /// makes anyway.
    Accessor(Box<Accessors>),
}

/// A getter and a setter. Either half may be absent, which reads back as
/// `undefined`.
#[derive(Clone, Default)]
pub struct Accessors {
    pub get: Option<Value>,
    pub set: Option<Value>,
}

/// A property descriptor as written, with every field optional.
///
/// This is what `Object.defineProperty` receives: an absent field means "leave
/// it alone" for an existing property and "use the default" for a new one.
#[derive(Clone, Default)]
pub struct PropertyDescriptor {
    pub value: Option<Value>,
    pub get: Option<Value>,
    pub set: Option<Value>,
    pub writable: Option<bool>,
    pub enumerable: Option<bool>,
    pub configurable: Option<bool>,
}

impl PropertyDescriptor {
    /// Merge with the property as it stands, or with the all-false defaults
    /// when there is none.
    pub fn to_property(&self, current: Option<&Property>) -> Property {
        let mut flags = PropFlags::NONE;
        let take = |written: Option<bool>, existing: bool| written.unwrap_or(existing);
        let has_accessor = self.get.is_some()
            || self.set.is_some()
            || (self.value.is_none()
                && self.writable.is_none()
                && current.is_some_and(|c| c.is_accessor()));
        if take(
            self.configurable,
            current.is_some_and(|c| c.flags.configurable()),
        ) {
            flags = flags.union(PropFlags::CONFIGURABLE);
        }
        if take(
            self.enumerable,
            current.is_some_and(|c| c.flags.enumerable()),
        ) {
            flags = flags.union(PropFlags::ENUMERABLE);
        }
        if has_accessor {
            let (cur_get, cur_set) = match current.map(|c| &c.value) {
                Some(PropValue::Accessor(a)) => (a.get.clone(), a.set.clone()),
                _ => (None, None),
            };
            let get = self.get.clone().or(cur_get);
            let set = self.set.clone().or(cur_set);
            return Property::accessor(
                get.filter(|v| !v.is_undefined()),
                set.filter(|v| !v.is_undefined()),
                flags,
            );
        }
        if take(
            self.writable,
            current.is_some_and(|c| !c.is_accessor() && c.flags.writable()),
        ) {
            flags = flags.union(PropFlags::WRITABLE);
        }
        let value = self
            .value
            .clone()
            .or_else(|| current.and_then(|c| c.as_data().cloned()))
            .unwrap_or(Value::Undefined);
        Property::data(value, flags)
    }
}

#[derive(Clone)]
pub struct Property {
    pub value: PropValue,
    pub flags: PropFlags,
}

impl Property {
    pub fn data(value: Value, flags: PropFlags) -> Property {
        Property {
            value: PropValue::Value(value),
            flags,
        }
    }

    pub fn accessor(get: Option<Value>, set: Option<Value>, flags: PropFlags) -> Property {
        Property {
            value: PropValue::Accessor(Box::new(Accessors { get, set })),
            flags,
        }
    }

    #[inline]
    pub fn is_accessor(&self) -> bool {
        matches!(self.value, PropValue::Accessor(_))
    }

    /// The stored value of a data property. Accessors return `None`; reading
    /// them requires calling the getter.
    #[inline]
    pub fn as_data(&self) -> Option<&Value> {
        match &self.value {
            PropValue::Value(v) => Some(v),
            PropValue::Accessor(_) => None,
        }
    }
}

impl Trace for Property {
    fn trace(&self, tracer: &mut dyn Tracer) {
        match &self.value {
            PropValue::Value(v) => v.trace(tracer),
            PropValue::Accessor(a) => {
                if let Some(g) = &a.get {
                    g.trace(tracer);
                }
                if let Some(s) = &a.set {
                    s.trace(tracer);
                }
            }
        }
    }

    fn clear(&mut self) {
        self.value = PropValue::Value(Value::Undefined);
    }
}

/// An insertion-ordered property table.
///
/// Entries are appended and never moved, so a deletion leaves a hole rather
/// than shifting every later index. Holes are compacted once they outnumber
/// live entries.
#[derive(Default)]
pub struct PropertyMap {
    // Rolling fingerprint of the slot layout. A cache hit must still
    // validate its actual key and descriptor, even with a matching shape.
    shape: u32,
    // A set bit is only a hint. A clear bit proves absence even on
    // prototype walks. Deletes leave stale positives until recycling.
    presence: u32,
    entries: Vec<Option<(PropKey, Property)>>,
    /// Filled in only once there are enough entries for a hash to beat a
    /// scan, and empty until then.
    ///
    /// Most objects have a handful of properties, and for those the table
    /// costs more than the lookups it saves -- its own allocation is larger
    /// than the entries it indexes. An empty map allocates nothing, so a small
    /// object carries the field and pays for no memory.
    index: HashMap<PropKey, usize>,
    /// Number of `Some` entries.
    live: usize,
}

/// How many entries an object may hold before its keys are indexed.
///
/// Below this a lookup scans, which for a few entries is a handful of pointer
/// comparisons -- interned keys make the common case a pointer equality -- and
/// costs no memory at all.
const INDEX_THRESHOLD: usize = 8;

impl PropertyMap {
    pub fn new() -> PropertyMap {
        PropertyMap::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.live
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// Whether lookups go through the index rather than scanning.
    #[inline]
    fn indexed(&self) -> bool {
        self.entries.len() > INDEX_THRESHOLD
    }

    #[inline]
    fn possible(&self, key: &PropKey) -> bool {
        let token = match key {
            PropKey::Str(n) => n.hash(),
            PropKey::Index(i) => *i,
            _ => 0,
        };
        self.presence & 1u32.rotate_left(token) != 0
    }

    /// Borrow the interned name for a presence check. The common negative
    /// case need not construct a temporary, reference-counted property key.
    #[inline]
    pub(crate) fn contains_name(&self, name: &JsStr) -> bool {
        self.borrowed_name(name).is_some()
    }

    #[inline]
    pub(crate) fn borrowed_name(&self, name: &JsStr) -> Option<&Property> {
        if self.presence & 1u32.rotate_left(name.hash()) == 0 {
            return None;
        }
        if self.indexed() {
            let i = *self.index.get(&PropKey::Str(name.clone()))?;
            return self.entries[i].as_ref().map(|(_, p)| p);
        }
        self.entries.iter().find_map(|entry| match entry {
            Some((PropKey::Str(key), prop)) if Ptr::ptr_eq(key, name) || key == name => Some(prop),
            _ => None,
        })
    }

    /// Cache only the location of a data property. Recheck both name
    /// and descriptor on each use, including after a hash collision.
    #[inline]
    pub(crate) fn cached_slot(&self, key: &PropKey, cache: &mut (u32, usize)) -> Option<&Property> {
        if self.shape == cache.0 {
            if let Some(Some((found, p))) = self.entries.get(cache.1) {
                if found == key {
                    return Some(p);
                }
            }
        }
        let idx = self.position(key)?;
        *cache = (self.shape, idx);
        Some(&self.entries[idx].as_ref()?.1)
    }

    /// Avoid owning a Symbol just to check an iterator override.
    #[inline]
    pub(crate) fn borrowed_symbol(&self, symbol: &crate::symbol::Symbol) -> Option<&Property> {
        if self.presence & 1 == 0 {
            return None;
        }
        if self.indexed() {
            return self.get(&PropKey::Sym(symbol.clone()));
        }
        self.entries.iter().find_map(|entry| match entry {
            Some((PropKey::Sym(key), p)) if crate::symbol::same_symbol(key, symbol) => Some(p),
            _ => None,
        })
    }

    /// Where `key` lives, by whichever route this map is using.
    #[inline]
    fn position(&self, key: &PropKey) -> Option<usize> {
        count_event!("map_search");
        if self.live == 0 || !self.possible(key) {
            return None;
        }
        if self.indexed() {
            return self.index.get(key).copied();
        }
        self.entries
            .iter()
            .position(|e| matches!(e, Some((k, _)) if k == key))
    }

    #[inline]
    pub fn get(&self, key: &PropKey) -> Option<&Property> {
        let i = self.position(key)?;
        self.entries[i].as_ref().map(|(_, p)| p)
    }

    #[inline]
    pub fn get_mut(&mut self, key: &PropKey) -> Option<&mut Property> {
        let i = self.position(key)?;
        self.entries[i].as_mut().map(|(_, p)| p)
    }

    #[inline]
    pub fn contains(&self, key: &PropKey) -> bool {
        self.position(key).is_some()
    }

    /// Insert or overwrite. A re-inserted key keeps its original position, which
    /// is what makes `o.x = 1; delete o.x; o.x = 2` differ from `o.x = 1; o.x = 2`
    /// only when the delete actually happened.
    pub fn insert(&mut self, key: PropKey, prop: Property) {
        if let Some(i) = self.position(&key) {
            self.entries[i] = Some((key, prop));
            return;
        }
        self.insert_fresh(key, prop);
    }

    /// Only for known-distinct keys of a new object.
    #[inline]
    pub(crate) fn insert_fresh(&mut self, key: PropKey, prop: Property) {
        debug_assert!(!self.contains(&key));
        let at = self.entries.len();
        if self.indexed() {
            self.index.insert(key.clone(), at);
        }
        if self.entries.len() == self.entries.capacity() && self.entries.len() < INDEX_THRESHOLD {
            // Bound unused space for single-key objects without reallocating each insert.
            self.entries
                .reserve_exact(at.max(1).min(INDEX_THRESHOLD - at));
        }
        let token = match &key {
            PropKey::Str(n) => n.hash(),
            PropKey::Index(i) => *i,
            _ => 0,
        };
        self.presence |= 1u32.rotate_left(token);
        self.shape = self.shape.rotate_left(5) ^ token.wrapping_add(at as u32);
        self.entries.push(Some((key, prop)));
        self.live += 1;
        // The entry that crosses the threshold is what builds the table.
        if at == INDEX_THRESHOLD {
            self.build_index();
        }
    }

    /// Start indexing, now that scanning would cost more than the table.
    fn build_index(&mut self) {
        self.index.clear();
        self.index
            .reserve(self.entries.len().max(self.entries.capacity().min(64)));
        for (i, slot) in self.entries.iter().enumerate() {
            if let Some((k, _)) = slot {
                self.index.insert(k.clone(), i);
            }
        }
    }

    pub fn remove(&mut self, key: &PropKey) -> Option<Property> {
        let i = self.position(key)?;
        if self.indexed() {
            self.index.remove(key);
        }
        self.shape = self.shape.rotate_left(3) ^ !(i as u32);
        let taken = self.entries[i].take();
        if taken.is_some() {
            self.live -= 1;
        }
        // A deleted suffix cannot affect the order of any surviving key.
        if i + 1 == self.entries.len() {
            while matches!(self.entries.last(), Some(None)) {
                self.entries.pop();
            }
            if !self.indexed() && !self.index.is_empty() {
                self.index = HashMap::new();
            }
        }
        // Compact once more than half the slots are holes.
        if self.entries.len() > 16 && self.live * 2 < self.entries.len() {
            self.compact();
        }
        taken.map(|(_, p)| p)
    }

    fn compact(&mut self) {
        let mut entries = Vec::with_capacity(self.live);
        for e in self.entries.drain(..).flatten() {
            entries.push(Some(e));
        }
        self.entries = entries;
        self.shape = self.shape.wrapping_add(1);
        // The positions have all moved, so the index is rebuilt or let go.
        if self.indexed() {
            self.build_index();
        } else {
            self.index = HashMap::new();
        }
    }

    /// Iterate in insertion order. This is *not* the spec's key order; use
    /// [`own_keys`](Self::own_keys) for anything script can observe.
    pub fn iter(&self) -> impl Iterator<Item = (&PropKey, &Property)> {
        self.entries
            .iter()
            .filter_map(|e| e.as_ref().map(|(k, p)| (k, p)))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (&PropKey, &mut Property)> {
        self.entries
            .iter_mut()
            .filter_map(|e| e.as_mut().map(|(k, p)| (&*k, p)))
    }

    /// Keys in the order `[[OwnPropertyKeys]]` specifies: ascending integer
    /// indices, then strings in insertion order, then symbols in insertion
    /// order.
    pub fn own_keys(&self) -> Vec<PropKey> {
        let mut indices: Vec<u32> = Vec::new();
        let mut strings: Vec<PropKey> = Vec::new();
        let mut symbols: Vec<PropKey> = Vec::new();
        for (k, _) in self.iter() {
            match k {
                PropKey::Index(i) => indices.push(*i),
                PropKey::Str(_) => strings.push(k.clone()),
                // Private slots are not own property keys. In particular,
                // freezing public descriptors cannot freeze private state.
                PropKey::Sym(s) if s.kind == crate::symbol::SymbolKind::Private => {}
                PropKey::Sym(_) => symbols.push(k.clone()),
            }
        }
        indices.sort_unstable();
        let mut out = Vec::with_capacity(indices.len() + strings.len() + symbols.len());
        out.extend(indices.into_iter().map(PropKey::Index));
        out.extend(strings);
        out.extend(symbols);
        out
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.index = HashMap::new();
        self.live = 0;
    }
}

impl Trace for PropertyMap {
    fn trace(&self, tracer: &mut dyn Tracer) {
        for (key, prop) in self.iter() {
            // A symbol key holds no object reference, but a property value can.
            let _ = key;
            prop.trace(tracer);
        }
    }

    fn clear(&mut self) {
        PropertyMap::clear(self);
    }
}

/// Dense storage for array elements.
///
/// While an array is dense -- every index from 0 to `length` present, no
/// accessors, no non-default attributes -- elements live here rather than in the
/// property table, which is what keeps `a[i]` a bounds check and an index.
#[derive(Default)]
pub struct ArrayData {
    /// Covers indices `0..elements.len()`. Emptied when the array develops a
    /// hole or a non-default element attribute, after which the property table
    /// is authoritative.
    pub elements: Vec<Value>,
    /// True while `elements` is authoritative.
    pub dense: bool,
    /// The `length` property, which can exceed `elements.len()` for a sparse
    /// array.
    pub length: u32,
    /// False once `length` has been made non-writable by `defineProperty`.
    pub length_writable: bool,
}

impl ArrayData {
    pub fn new() -> ArrayData {
        ArrayData {
            elements: Vec::new(),
            dense: true,
            length: 0,
            length_writable: true,
        }
    }
}

impl Trace for ArrayData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        for v in &self.elements {
            v.trace(tracer);
        }
    }

    fn clear(&mut self) {
        self.elements.clear();
        self.dense = false;
    }
}

/// The signature of a built-in implemented in Rust.
///
/// `magic` lets one Rust function back several JavaScript ones that differ only
/// in a constant -- `Math.min`/`Math.max`, the twelve typed-array constructors,
/// and so on -- which is the same trick upstream uses to keep the table small.
pub type NativeFn =
    fn(&mut crate::context::Context, &Value, &[Value], i32) -> crate::value::JsResult<Value>;

/// Whether and how a function may be used with `new`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CtorKind {
    /// Not a constructor: `new f()` is a TypeError. Arrows, methods, accessors
    /// and most built-ins.
    None,
    /// Constructible and callable.
    Constructor,
    /// Constructible only: a class constructor throws when called without `new`.
    ClassConstructor,
    /// A derived class constructor, whose `this` is not bound until `super()`.
    DerivedConstructor,
}

/// The callable payload of a function object.
pub enum FunctionData {
    /// A built-in.
    Native {
        func: NativeFn,
        magic: i32,
        ctor: CtorKind,
    },
    /// A callable an embedder supplied, with whatever values it asked to have
    /// kept alive alongside it.
    Host {
        call: Ptr<dyn crate::host::HostCallable>,
        data: Vec<Value>,
        ctor: CtorKind,
    },
    /// A function compiled from source.
    Script {
        closure: Ptr<Closure>,
        ctor: CtorKind,
    },
    /// The result of `Function.prototype.bind`.
    Bound {
        target: Value,
        this: Value,
        args: Vec<Value>,
    },
}

impl Trace for FunctionData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        match self {
            FunctionData::Native { .. } => {}
            FunctionData::Host { data, .. } => {
                for v in data {
                    v.trace(tracer);
                }
            }
            FunctionData::Script { closure, .. } => closure.trace(tracer),
            FunctionData::Bound { target, this, args } => {
                target.trace(tracer);
                this.trace(tracer);
                for a in args {
                    a.trace(tracer);
                }
            }
        }
    }

    fn clear(&mut self) {
        if let FunctionData::Bound { target, this, args } = self {
            *target = Value::Undefined;
            *this = Value::Undefined;
            args.clear();
        }
    }
}

/// Backing storage shared by `ArrayBuffer` and every view onto it.
pub struct BufferData {
    pub bytes: crate::buffer::Bytes,
    /// False once the buffer has been detached by a transfer, after which every
    /// view reads as out of bounds.
    pub detached: bool,
    /// `maxByteLength` for a resizable buffer.
    pub max_byte_length: Option<usize>,
    /// True for a buffer whose bytes can never change again, which makes every
    /// write through a view over it a silent no-op.
    pub immutable: bool,
    pub shared: bool,
}

impl Trace for BufferData {
    fn trace(&self, _tracer: &mut dyn Tracer) {}
    fn clear(&mut self) {
        self.bytes.clear();
        self.detached = true;
    }
}

/// A typed-array or `DataView` view onto a buffer.
pub struct ViewData {
    pub buffer: Gc<JsObject>,
    pub byte_offset: usize,
    /// `None` for a length-tracking view onto a resizable buffer.
    pub byte_length: Option<usize>,
}

impl Trace for ViewData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        tracer.visit(&self.buffer);
    }
    fn clear(&mut self) {}
}

/// The entries of a `Map` or `Set`.
///
/// Insertion order is observable, so entries live in a vector and the hash index
/// points into it. A deleted entry is tombstoned rather than removed, because an
/// iterator may be positioned past it.
#[derive(Default)]
pub struct MapData {
    pub entries: Vec<Option<(Value, Value)>>,
    /// Keys outside their natural integer slot. Access through position()
    /// so insertion-order iteration never has to merge two containers.
    pub(crate) index: HashMap<MapKey, usize>,
    pub live: usize,
    /// True for `WeakMap`/`WeakSet`, whose keys do not keep their targets alive.
    pub weak: bool,
}

/// A hashable projection of a `Map` key, following `SameValueZero`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum MapKey {
    Undefined,
    Null,
    Bool(bool),
    /// Numbers are keyed by their bit pattern with `-0` folded to `+0` and every
    /// `NaN` folded together, which is what `SameValueZero` requires.
    Number(u64),
    Str(JsStr),
    BigInt(String),
    /// Identity, by address.
    Object(usize),
    Symbol(usize),
}

impl MapData {
    #[inline]
    fn natural_slot(key: &Value) -> Option<usize> {
        match key {
            Value::Int(i) if *i >= 0 => Some(*i as usize),
            Value::Float(x) if *x >= 0.0 && (*x as i32) as f64 == *x => Some(*x as usize),
            _ => None,
        }
    }

    #[inline]
    fn occupied_slot(&self, key: &Value) -> Option<usize> {
        let i = Self::natural_slot(key)?;
        let (stored, _) = self.entries.get(i)?.as_ref()?;
        (Self::natural_slot(stored) == Some(i)).then_some(i)
    }

    #[inline]
    pub(crate) fn position(&self, key: &Value) -> Option<usize> {
        if let Some(i) = self.occupied_slot(key) {
            return Some(i);
        }
        if self.index.is_empty() {
            return None;
        }
        self.index.get(&map_key(key)).copied()
    }

    /// Caller has already ruled out an existing entry. Reinsertions
    /// append after the tombstone so live iterators see the new key.
    #[inline]
    pub(crate) fn append_new(&mut self, key: Value, value: Value) {
        let i = self.entries.len();
        if Self::natural_slot(&key) != Some(i) {
            self.index.insert(map_key(&key), i);
        }
        self.entries.push(Some((key, value)));
        self.live += 1;
    }

    pub(crate) fn remove(&mut self, key: &Value) -> Option<(Value, Value)> {
        let i = self
            .occupied_slot(key)
            .or_else(|| self.index.remove(&map_key(key)))?;
        let removed = self.entries[i].take()?;
        self.live -= 1;
        Some(removed)
    }

    pub(crate) fn clear_live(&mut self) {
        self.entries.fill_with(|| None);
        self.index.clear();
        self.live = 0;
    }
}

impl Trace for MapData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        // A weak collection's keys are deliberately not traced; its values are,
        // since they are only reachable while the key is.
        for slot in self.entries.iter().flatten() {
            if !self.weak {
                slot.0.trace(tracer);
            }
            slot.1.trace(tracer);
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.index.clear();
        self.live = 0;
    }
}

/// Class-specific internal slots.
///
/// Upstream keeps these in a union discriminated by the class id; an enum makes
/// the pairing checkable.
pub enum ObjectData {
    /// Internal brand and original validated spelling for JSON.rawJSON.
    RawJson(JsStr),
    /// No internal slots beyond the ordinary ones.
    None,
    /// `[[ArrayData]]` for `Array` and `Arguments`.
    Array(ArrayData),
    /// Internal slots, never discoverable by ownKeys or inherited by a
    /// plain object that borrows an array iterator's prototype.
    ArrayIterator {
        target: Value,
        index: u64,
        kind: i32,
    },
    /// `[[ParameterMap]]`: the cells a mapped `arguments` object shares with
    /// the parameters it was built from, one per index, `None` where the
    /// mapping has been broken by a delete or a redefinition.
    MappedArguments(Vec<Option<Gc<crate::bytecode::VarBox>>>),
    /// `[[NumberData]]`, `[[StringData]]`, `[[BooleanData]]`, `[[SymbolData]]`,
    /// `[[BigIntData]]` -- the wrapped primitive of a boxed value.
    Primitive(Value),
    /// `[[DateValue]]`, in milliseconds since the epoch. `NaN` for an invalid
    /// date.
    Date(f64),
    /// `[[Call]]` and, where applicable, `[[Construct]]`.
    Function(FunctionData),
    /// `ArrayBuffer` and `SharedArrayBuffer` storage.
    Buffer(BufferData),
    /// A typed array or `DataView`.
    View(ViewData),
    /// `Map`, `Set`, `WeakMap`, `WeakSet`.
    Map(MapData),
    /// A compiled regular expression and its `lastIndex`.
    RegExp(RegExpData),
    /// A `Proxy`'s target and handler. `None` once the proxy is revoked.
    Proxy(Option<(Gc<JsObject>, Gc<JsObject>)>),
    /// A suspended generator's frame.
    Generator(crate::generator::GeneratorData),
    /// A promise's state and pending reactions.
    Promise(crate::builtins::promise::PromiseData),
    /// A suspended async function's frame and its promise.
    AsyncState(crate::r#async::AsyncState),
    /// A module record.
    Module(Box<crate::module::ModuleData>),
    /// A module namespace, which reads its properties from the module's
    /// bindings rather than holding copies.
    Namespace(Gc<JsObject>),
    /// A weak reference to an object.
    WeakRef(crate::builtins::misc::WeakRefData),
    /// The registrations a `FinalizationRegistry` is holding.
    FinalizationRegistry(Box<crate::builtins::misc::RegistryData>),
    /// Data an embedder attached, which the engine only keeps and traces.
    Host(Box<crate::host::HostObject>),
    /// One frame of a structured stack trace.
    CallSite(Box<crate::builtins::callsite::CallSiteData>),
    /// A `DOMException`'s Web IDL attributes.
    DomException(Box<DomExceptionData>),
    /// A lazy iterator helper: `map`, `filter`, `take`, `drop`, `flatMap`.
    IteratorHelper(Box<crate::builtins::iterator::IteratorHelperData>),
    /// The wrapper `Iterator.from` puts around a foreign iterator.
    IteratorWrap(crate::builtins::iterator::IterRecord),
    /// The lazy concatenation `Iterator.concat` builds.
    IteratorConcat(Box<crate::builtins::iterator::IteratorConcatData>),
    /// The resources a `DisposableStack` still holds.
    DisposableStack(crate::builtins::dispose::DisposableStackData),
    /// A suspended async generator.
    AsyncGenerator(crate::async_generator::AsyncGeneratorData),
}

/// The internal slots of a `DOMException`.
pub struct DomExceptionData {
    pub name: Value,
    pub message: Value,
    /// The legacy numeric code, derived from the name on first read. Negative
    /// until then.
    pub code: i32,
}

impl Trace for DomExceptionData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        self.name.trace(tracer);
        self.message.trace(tracer);
    }

    fn clear(&mut self) {
        self.name = Value::Undefined;
        self.message = Value::Undefined;
    }
}

/// A regular expression's compiled form and mutable state.
pub struct RegExpData {
    pub source: JsStr,
    pub flags: JsStr,
    /// The compiled program, once the engine is wired in.
    pub program: Option<Ptr<crate::regexp::Program>>,
    pub last_index: usize,
}

impl Trace for RegExpData {
    fn trace(&self, _tracer: &mut dyn Tracer) {}
    fn clear(&mut self) {}
}

impl Trace for ObjectData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        match self {
            ObjectData::None | ObjectData::Date(_) | ObjectData::RawJson(_) => {}
            ObjectData::Array(a) => a.trace(tracer),
            ObjectData::MappedArguments(cells) => {
                for cell in cells.iter().flatten() {
                    tracer.visit(cell);
                }
            }
            ObjectData::Primitive(v) | ObjectData::ArrayIterator { target: v, .. } => {
                v.trace(tracer)
            }
            ObjectData::Function(f) => f.trace(tracer),
            ObjectData::Buffer(b) => b.trace(tracer),
            ObjectData::View(v) => v.trace(tracer),
            ObjectData::Map(m) => m.trace(tracer),
            ObjectData::RegExp(r) => r.trace(tracer),
            ObjectData::Proxy(p) => {
                if let Some((t, h)) = p {
                    tracer.visit(t);
                    tracer.visit(h);
                }
            }
            ObjectData::Generator(g) => g.trace(tracer),
            ObjectData::Promise(p) => p.trace(tracer),
            ObjectData::AsyncState(a) => a.trace(tracer),
            ObjectData::Module(m) => m.trace(tracer),
            ObjectData::Namespace(m) => tracer.visit(m),
            // A weak reference is deliberately not traced.
            ObjectData::WeakRef(_) => {}
            ObjectData::FinalizationRegistry(r) => r.trace(tracer),
            ObjectData::Host(h) => h.trace(tracer),
            ObjectData::CallSite(c) => c.trace(tracer),
            ObjectData::DomException(d) => d.trace(tracer),
            ObjectData::IteratorHelper(h) => h.trace(tracer),
            ObjectData::IteratorWrap(r) => r.trace(tracer),
            ObjectData::IteratorConcat(c) => c.trace(tracer),
            ObjectData::DisposableStack(d) => d.trace(tracer),
            ObjectData::AsyncGenerator(g) => g.trace(tracer),
        }
    }

    fn clear(&mut self) {
        match self {
            ObjectData::Array(a) => a.clear(),
            ObjectData::Primitive(v) | ObjectData::ArrayIterator { target: v, .. } => {
                *v = Value::Undefined
            }
            ObjectData::Function(f) => f.clear(),
            ObjectData::Buffer(b) => b.clear(),
            ObjectData::Map(m) => m.clear(),
            ObjectData::Proxy(p) => *p = None,
            ObjectData::Generator(g) => g.clear(),
            ObjectData::Promise(p) => p.clear(),
            ObjectData::AsyncState(a) => a.clear(),
            ObjectData::Module(m) => m.clear(),
            ObjectData::CallSite(c) => c.clear(),
            ObjectData::DomException(d) => d.clear(),
            ObjectData::IteratorHelper(h) => h.clear(),
            ObjectData::IteratorWrap(r) => r.clear(),
            ObjectData::IteratorConcat(c) => c.clear(),
            ObjectData::DisposableStack(d) => d.clear(),
            ObjectData::AsyncGenerator(g) => g.clear(),
            _ => {}
        }
    }
}

/// Project a value onto its `SameValueZero` hash key.
pub fn map_key(v: &Value) -> MapKey {
    match v {
        Value::Undefined | Value::Uninitialized => MapKey::Undefined,
        Value::Null => MapKey::Null,
        Value::Bool(b) => MapKey::Bool(*b),
        Value::Int(i) => MapKey::Number(normalise_number_key(*i as f64)),
        Value::Float(f) => MapKey::Number(normalise_number_key(*f)),
        Value::Str(s) => MapKey::Str(s.clone()),
        Value::BigInt(b) => MapKey::BigInt(b.to_string_radix(10)),
        Value::Object(o) => MapKey::Object(o.addr()),
        Value::Sym(s) => MapKey::Symbol(Ptr::as_ptr(s) as *const u8 as usize),
    }
}

/// Fold `-0` into `+0` and every `NaN` into one bit pattern, so that
/// `SameValueZero` holds for the hashed form.
fn normalise_number_key(f: f64) -> u64 {
    if f == 0.0 {
        return 0.0f64.to_bits();
    }
    if f.is_nan() {
        return f64::NAN.to_bits();
    }
    f.to_bits()
}

/// A JavaScript object.
pub struct JsObject {
    pub class: ClassId,
    /// `[[Prototype]]`. `None` is the null prototype.
    proto: Option<Gc<JsObject>>,
    props: PropertyMap,
    /// `[[Extensible]]`.
    extensible: bool,
    /// Set on an error that no `catch` may intercept, which is how an
    /// embedder's interrupt handler stops a script that guards itself with
    /// `try`.
    pub uncatchable: bool,
    pub data: ObjectData,
}

/// Free an object's contents from a work list rather than inline.
///
/// A chain of objects -- a proxy wrapping a proxy wrapping a proxy, a linked
/// list, a deep prototype chain -- would otherwise be released by one nested
/// `drop` per link, and a long enough chain exhausts the native stack. Taking
/// the contents out and freeing them from a queue keeps the work flat.
#[cfg(feature = "std")]
mod deferred_drop {
    use super::{JsObject, ObjectData, PropertyMap};
    use crate::gc::Gc;
    use core::cell::{Cell, RefCell};

    /// What an object holds, once detached from it. The payloads exist to be
    /// dropped, not read.
    pub enum Contents {
        Data(#[allow(dead_code)] ObjectData),
        Props(#[allow(dead_code)] PropertyMap),
        Proto(#[allow(dead_code)] Gc<JsObject>),
    }

    std::thread_local! {
        static QUEUE: RefCell<Vec<Contents>> = const { RefCell::new(Vec::new()) };
        static DRAINING: Cell<bool> = const { Cell::new(false) };
        // One empty backing store per small power of two, per thread.
        // Never keep a key, value or prototype alive across a collection.
        static SPARES: [Cell<Option<PropertyMap>>; 7] = Default::default();
    }

    pub(super) fn take(n: usize) -> Option<PropertyMap> {
        if !(1..=64).contains(&n) || !n.is_power_of_two() {
            return None;
        }
        SPARES
            .try_with(|slots| slots[n.trailing_zeros() as usize].take())
            .ok()
            .flatten()
    }

    fn recycle(mut props: PropertyMap) {
        let n = props.entries.capacity();
        if !(1..=64).contains(&n) || !n.is_power_of_two() || props.index.capacity() > 112 {
            return;
        }
        // Destruction can enqueue more objects; do it outside any TLS borrow.
        props.entries.clear();
        props.index.clear();
        props.shape = 0;
        props.presence = 0;
        props.live = 0;
        let _ = SPARES.try_with(|slots| slots[n.trailing_zeros() as usize].set(Some(props)));
    }

    pub fn release(object: &mut JsObject) {
        let data = core::mem::replace(&mut object.data, ObjectData::None);
        let props = core::mem::take(&mut object.props);
        let proto = object.proto.take();

        // Only nested destruction needs a queue. Release the outer
        // object directly in the same LIFO order; a recursive release
        // sees DRAINING and merely appends work, never borrows the
        // queue while arbitrary contents are being dropped.
        if DRAINING.with(|d| d.replace(true)) {
            QUEUE.with(|q| {
                let mut q = q.borrow_mut();
                if !matches!(data, ObjectData::None) {
                    q.push(Contents::Data(data))
                }
                if !props.is_empty() {
                    q.push(Contents::Props(props))
                }
                if let Some(p) = proto {
                    q.push(Contents::Proto(p))
                }
            });
            return;
        }
        drop(proto);
        if !props.is_empty() {
            recycle(props)
        }
        drop(data);
        loop {
            let next = QUEUE.with(|q| q.borrow_mut().pop());
            match next {
                // Dropping this may queue more, which the loop picks up.
                Some(Contents::Props(props)) => recycle(props),
                Some(item) => drop(item),
                None => break,
            }
        }
        DRAINING.with(|d| d.set(false));
    }
}

impl Drop for JsObject {
    fn drop(&mut self) {
        #[cfg(feature = "std")]
        deferred_drop::release(self);
    }
}

impl JsObject {
    pub fn new(class: ClassId, proto: Option<Gc<JsObject>>) -> JsObject {
        JsObject {
            class,
            proto,
            props: PropertyMap::new(),
            extensible: true,
            uncatchable: false,
            data: ObjectData::None,
        }
    }

    pub fn with_data(class: ClassId, proto: Option<Gc<JsObject>>, data: ObjectData) -> JsObject {
        JsObject {
            class,
            proto,
            props: PropertyMap::new(),
            extensible: true,
            uncatchable: false,
            data,
        }
    }

    #[inline]
    pub fn proto(&self) -> Option<&Gc<JsObject>> {
        self.proto.as_ref()
    }

    #[inline]
    pub fn set_proto(&mut self, proto: Option<Gc<JsObject>>) {
        self.proto = proto;
    }

    #[inline]
    pub fn is_extensible(&self) -> bool {
        self.extensible
    }

    #[inline]
    pub fn prevent_extensions(&mut self) {
        self.extensible = false;
    }

    #[inline]
    pub fn props(&self) -> &PropertyMap {
        &self.props
    }

    #[inline]
    pub fn props_mut(&mut self) -> &mut PropertyMap {
        &mut self.props
    }

    /// How many elements a typed array currently has in view.
    ///
    /// Computed rather than stored, because a length-tracking view onto a
    /// resizable buffer changes size without the view being touched.
    pub fn typed_array_element_count(&self) -> Option<usize> {
        let size = self.class.element_size()?;
        let ObjectData::View(view) = &self.data else {
            return Some(0);
        };
        let buffer = view.buffer.borrow();
        let ObjectData::Buffer(buf) = &buffer.data else {
            return Some(0);
        };
        if buf.detached || view.byte_offset > buf.bytes.len() {
            return Some(0);
        }
        let available = buf.bytes.len() - view.byte_offset;
        let bytes = match view.byte_length {
            Some(n) => n.min(available),
            None => available,
        };
        Some(bytes / size)
    }

    /// The array slots, for classes that have them.
    #[inline]
    pub fn array(&self) -> Option<&ArrayData> {
        match &self.data {
            ObjectData::Array(a) => Some(a),
            _ => None,
        }
    }

    #[inline]
    pub fn array_mut(&mut self) -> Option<&mut ArrayData> {
        match &mut self.data {
            ObjectData::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Look up an own property, consulting dense array storage first.
    ///
    /// An array's `length` is synthesised from [`ArrayData`] rather than stored
    /// in the property table, so that pushing an element cannot leave the two
    /// out of step.
    /// The value of an own data property, when reading it needs nothing but a
    /// look inside this object.
    ///
    /// This is what almost every property read is, and answering it here skips
    /// the checks for the objects that answer for themselves -- proxies,
    /// namespaces, host classes, typed arrays, `String` wrappers -- and the
    /// copy of the whole property that [`Self::get_own`] hands back. `None`
    /// means only that the caller has to do the full work, never that the
    /// property is absent.
    /// `length_name` is the interned `"length"`, so that the one key an array
    /// answers for itself is recognised by comparing a pointer rather than by
    /// reading the name: every method call on an array passes through here.
    #[inline]
    /// A character of a `String` wrapper, as a property.
    ///
    /// Non-writable and non-configurable, and enumerable, which is what makes
    /// `Object.keys` of one list its indices.
    pub fn string_character(&self, key: &PropKey) -> Option<Property> {
        let n = self.string_characters()?;
        let PropKey::Index(i) = key else { return None };
        if (*i as usize) >= n {
            return None;
        }
        let ObjectData::Primitive(Value::Str(s)) = &self.data else {
            return None;
        };
        let u = s.at(*i as usize)?;
        Some(Property::data(
            Value::Str(crate::string::JsString::from_utf16(vec![u])),
            PropFlags::ENUMERABLE,
        ))
    }

    pub(crate) fn reset_record(&mut self, proto: &Option<Gc<JsObject>>) -> bool {
        if self.class != ClassId::Object
            || !matches!(self.data, ObjectData::None)
            || self.uncatchable
            || !self.extensible
            || self.props.entries.capacity() > INDEX_THRESHOLD
            || !matches!((&self.proto,proto), (Some(a),Some(b)) if Gc::ptr_eq(a,b))
            || !self
                .props
                .iter()
                .all(|(_, p)| p.as_data().is_some_and(|v| !v.is_object()))
        {
            return false;
        }
        self.props.entries.clear();
        self.props.live = 0;
        self.props.shape = 0;
        self.props.presence = 0;
        true
    }

    /// The VM has already established exclusive ownership of the function.
    /// Discard every visible property and reference before caching the slot.
    pub(crate) fn clear_arrow(&mut self) -> bool {
        if self.class != ClassId::BytecodeFunction
            || !self.extensible
            || self.uncatchable
            || self.props.entries.capacity() > INDEX_THRESHOLD
        {
            return false;
        }
        self.data = ObjectData::None;
        self.proto = None;
        self.props.clear();
        self.props.shape = 0;
        self.props.presence = 0;
        true
    }

    pub(crate) fn reserve_properties(&mut self, n: usize) {
        #[cfg(feature = "std")]
        if self.props.entries.capacity() == 0 {
            if let Some(store) = deferred_drop::take(n) {
                self.props = store;
                return;
            }
        }
        self.props.entries.reserve_exact(n);
    }

    /// Cache the descriptor position, never a value, object or absence.
    /// Re-check shadowing and the actual key on every level. A shape hash
    /// collision or a replacement in the same slot must be harmless.
    #[inline]
    pub(crate) fn lookup_cached(
        &self,
        key: &PropKey,
        length: &JsStr,
        slots: &mut [(u32, usize); 2],
        shared: &mut [(u32, usize); 128],
    ) -> Option<Value> {
        let PropKey::Str(name) = key else {
            return self.own_value(key, length).cloned();
        };
        match &self.data {
            ObjectData::None if self.class == ClassId::Object => (),
            ObjectData::Array(array) => {
                // An array's own length is virtual. Read it on every access,
                // including sparse arrays, without caching a descriptor.
                if Ptr::ptr_eq(name, length) || name.eq_str("length") {
                    count_event!("array_length");
                    return Some(Value::number(array.length as f64));
                }
            }
            ObjectData::View(_)
                if self.class.is_typed_array() && !crate::value::is_element_key(key) => {}
            ObjectData::Map(_) => (),
            _ => return self.own_value(key, length).cloned(),
        }
        // Match the ordinary descriptor walk in get_object_property.
        // Bound the number of live guards even for a very long chain.
        self.named_data(key, slots, shared, 15)
    }

    /// A single descriptor walk for HasProperty + Get. Missing is distinct
    /// from an own undefined. Never speculate through a getter or exotic.
    pub(crate) fn indexed_data(&self, i: u32, depth: u8) -> Option<Option<Value>> {
        match (&self.class, &self.data) {
            (ClassId::Array, ObjectData::Array(a)) if a.dense => {
                if let Some(v) = a.elements.get(i as usize) {
                    return Some(Some(v.clone()));
                }
            }
            (ClassId::Object, ObjectData::None) | (ClassId::Array, ObjectData::Array(_)) => {}
            _ => return None,
        }
        if let Some(prop) = self.props.get(&PropKey::Index(i)) {
            return Some(Some(plain_value(prop)?));
        }
        match self.proto() {
            None => Some(None),
            Some(next) if depth > 0 => next.try_borrow().ok()?.indexed_data(i, depth - 1),
            _ => None,
        }
    }

    fn named_data(
        &self,
        key: &PropKey,
        slots: &mut [(u32, usize); 2],
        shared: &mut [(u32, usize); 128],
        remaining: u8,
    ) -> Option<Value> {
        let map = &self.props;
        // A verified descriptor hit needs no presence hash. In particular
        // never infer absence from a cache miss or skip a shadowing getter.
        for &(shape, index) in slots.iter() {
            if shape == map.shape {
                if let Some(Some((k, p))) = map.entries.get(index) {
                    if k == key {
                        count_event!("cache_hit");
                        return plain_value(p);
                    }
                }
            }
        }
        if map.possible(key) {
            count_event!("cache_miss");
            // Cross-site layout cache. No object is retained. Deletion,
            // accessors and hash collisions all recheck the actual slot.
            let found = if map.entries.len() <= 2 {
                map.position(key)
            } else {
                let PropKey::Str(name) = key else { return None };
                let entry = &mut shared[((map.shape.rotate_left(9) ^ name.hash()) as usize) & 127];
                if entry.0 == map.shape
                    && matches!(map.entries.get(entry.1),Some(Some((k,_))) if k==key)
                {
                    count_event!("layout_hit");
                    Some(entry.1)
                } else {
                    let found = map.position(key);
                    if let Some(index) = found {
                        *entry = (map.shape, index)
                    }
                    found
                }
            };
            if let Some(index) = found {
                slots[1] = slots[0];
                slots[0] = (map.shape, index);
                // Accessors shadow the rest of the chain. Never call user
                // code with any of the guards below still held.
                return plain_value(&map.entries[index].as_ref()?.1);
            }
        }
        let Some(proto) = self.proto() else {
            return Some(Value::Undefined);
        };
        if remaining == 0 {
            return None;
        }
        let parent = proto.try_borrow().ok()?;
        // Named reads may cross Array.prototype. Length and numeric
        // indexes are virtual properties and must use their own path.
        if !(matches!(parent.class, ClassId::Object | ClassId::Map | ClassId::Set)
            && matches!(parent.data, ObjectData::None)
            || parent.class == ClassId::Array
                && matches!(parent.data, ObjectData::Array(_))
                && matches!(key,PropKey::Str(name) if !name.eq_str("length")))
        {
            return None;
        }
        count_event!("cached_prototype_step");
        // An empty child often inherits a stable data slot even when
        // setPrototypeOf swaps the parent every iteration. Check the actual
        // parent, key and descriptor each time. Never cache its identity.
        let (shape, index) = slots[0];
        if parent.props.shape == shape {
            if let Some(Some((actual, prop))) = parent.props.entries.get(index) {
                if actual == key {
                    count_event!("inherited_slot");
                    return plain_value(prop);
                }
            }
        }
        parent.named_data(key, slots, shared, remaining - 1)
    }

    #[inline]
    pub fn own_value(&self, key: &PropKey, length_name: &JsStr) -> Option<&Value> {
        if matches!(
            self.data,
            ObjectData::Proxy(_)
                | ObjectData::Namespace(_)
                | ObjectData::Host(_)
                | ObjectData::MappedArguments(_)
        ) || self.class.is_typed_array()
            || self.class == ClassId::String
        {
            return None;
        }
        if let Some(arr) = self.array() {
            match key {
                // A dense element is in the vector, not in the map.
                PropKey::Index(i) if arr.dense => return arr.elements.get(*i as usize),
                // `length` is a number made up on the spot, so there is no
                // reference to give back.
                PropKey::Str(s) if Ptr::ptr_eq(s, length_name) || s.eq_str("length") => {
                    return None
                }
                _ => {}
            }
        }
        match &self.props.get(key)?.value {
            // A function's `prototype` before anything has asked for it.
            // Making it needs the context, so the caller has to.
            PropValue::Value(Value::Uninitialized) => None,
            PropValue::Value(v) => Some(v),
            PropValue::Accessor(_) => None,
        }
    }

    /// Overwrite an own writable data property in place, giving `value` back
    /// when the write needs more than that.
    ///
    /// The counterpart of [`Self::own_value`] for assignment: an exotic
    /// object, an accessor, a property that is not writable, and one this
    /// object does not have yet all come back to the caller unwritten.
    #[inline]
    pub fn set_own_value(
        &mut self,
        key: &PropKey,
        value: Value,
        length_name: &JsStr,
    ) -> Option<Value> {
        // A write to a mapped argument goes to the parameter's own cell, which
        // is what makes the two names one binding.
        if let Some(cell) = self.mapped_cell(key) {
            let writable = self
                .props
                .get(key)
                .map_or(true, |p| p.flags.contains(PropFlags::WRITABLE));
            if writable {
                cell.borrow_mut().value = value;
                return None;
            }
            return Some(value);
        }
        if matches!(
            self.data,
            ObjectData::Proxy(_) | ObjectData::Namespace(_) | ObjectData::Host(_)
        ) || self.class.is_typed_array()
            || self.class == ClassId::String
        {
            return Some(value);
        }
        if let Some(arr) = self.array_mut() {
            match key {
                // In range and dense is a store; past the end would move the
                // length, which is not this function's business.
                PropKey::Index(i) if arr.dense => {
                    return match arr.elements.get_mut(*i as usize) {
                        Some(slot) => {
                            *slot = value;
                            None
                        }
                        None => Some(value),
                    };
                }
                PropKey::Str(s) if Ptr::ptr_eq(s, length_name) || s.eq_str("length") => {
                    return Some(value)
                }
                _ => {}
            }
        }
        match self.props.get_mut(key) {
            Some(p) if p.flags.contains(PropFlags::WRITABLE) => match &mut p.value {
                PropValue::Value(v) => {
                    *v = value;
                    None
                }
                PropValue::Accessor(_) => Some(value),
            },
            _ => Some(value),
        }
    }

    /// The parameter cell a mapped `arguments` object shares for `key`.
    #[inline]
    pub fn mapped_cell(&self, key: &PropKey) -> Option<&Gc<crate::bytecode::VarBox>> {
        let ObjectData::MappedArguments(cells) = &self.data else {
            return None;
        };
        let PropKey::Index(i) = key else {
            return None;
        };
        cells.get(*i as usize)?.as_ref()
    }

    /// Break the mapping for `key`, after which the stored property stands on
    /// its own. Deleting the argument, or redefining it as anything but a
    /// writable data property, does this.
    pub fn unmap_argument(&mut self, key: &PropKey) {
        if let (ObjectData::MappedArguments(cells), PropKey::Index(i)) = (&mut self.data, key) {
            if let Some(slot) = cells.get_mut(*i as usize) {
                *slot = None;
            }
        }
    }

    pub fn get_own(&self, key: &PropKey) -> Option<Property> {
        // A mapped argument reads through to the parameter, which the function
        // may have assigned since; only the attributes are kept here.
        if let Some(cell) = self.mapped_cell(key) {
            let flags = self
                .props
                .get(key)
                .map(|p| p.flags)
                .unwrap_or(PropFlags::C_W_E);
            return Some(Property::data(cell.borrow().value.clone(), flags));
        }
        if let Some(p) = self.string_character(key) {
            return Some(p);
        }
        if let Some(n) = self.typed_array_element_count() {
            if let PropKey::Index(i) = key {
                // The value is read through the context, so only presence is
                // reported here; `get_object_property` supplies the element.
                return ((*i as usize) < n)
                    .then(|| Property::data(Value::Undefined, PropFlags::C_W_E));
            }
            return self.props.get(key).cloned();
        }
        if let Some(arr) = self.array() {
            match key {
                PropKey::Index(i) if arr.dense => {
                    return arr
                        .elements
                        .get(*i as usize)
                        .map(|v| Property::data(v.clone(), PropFlags::C_W_E));
                }
                PropKey::Str(s) if s.eq_str("length") => {
                    let flags = if arr.length_writable {
                        PropFlags::WRITABLE
                    } else {
                        PropFlags::NONE
                    };
                    return Some(Property::data(Value::number(arr.length as f64), flags));
                }
                _ => {}
            }
        }
        self.props.get(key).cloned()
    }

    /// True when the object has the own property, without materialising it.
    pub fn has_own(&self, key: &PropKey) -> bool {
        if self.string_character(key).is_some() {
            return true;
        }
        if let Some(n) = self.typed_array_element_count() {
            if let PropKey::Index(i) = key {
                return (*i as usize) < n;
            }
            return self.props.contains(key);
        }
        if let Some(arr) = self.array() {
            match key {
                PropKey::Index(i) if arr.dense => {
                    return (*i as usize) < arr.elements.len();
                }
                PropKey::Str(s) if s.eq_str("length") => return true,
                _ => {}
            }
        }
        self.props.contains(key)
    }

    /// Own keys in spec order, including the synthetic keys dense arrays and
    /// string wrappers expose.
    /// The characters of a `String` wrapper, which are own properties of it
    /// even though they live in the string rather than the property table.
    pub fn string_characters(&self) -> Option<usize> {
        if self.class != ClassId::String {
            return None;
        }
        match &self.data {
            ObjectData::Primitive(Value::Str(s)) => Some(s.len()),
            _ => None,
        }
    }

    pub fn own_keys(&self, names: &OwnKeyNames) -> Vec<PropKey> {
        let mut out: Vec<PropKey> = Vec::new();
        // A `String` wrapper's characters come first, then `length`, then
        // whatever has been put on it since.
        if let Some(n) = self.string_characters() {
            // `length` is a real property of the wrapper and comes back with
            // the rest; only the characters are missing from the table.
            out.extend((0..n as u32).map(PropKey::Index));
            let mut rest = self.props.own_keys();
            out.append(&mut rest);
            return out;
        }
        // A typed array's elements are own properties even though they live in
        // the buffer rather than the property table.
        if let Some(n) = self.typed_array_element_count() {
            out.extend((0..n as u32).map(PropKey::Index));
            let mut rest = self.props.own_keys();
            out.append(&mut rest);
            return out;
        }
        if let Some(arr) = self.array() {
            if arr.dense {
                out.extend((0..arr.elements.len() as u32).map(PropKey::Index));
            }
        }
        let mut rest = self.props.own_keys();
        if self.array().is_some() {
            // `length` follows the indices and precedes any other string key.
            rest.insert(0, PropKey::Str(names.length.clone()));
        }
        if out.is_empty() {
            return rest;
        }
        // Dense indices already lead; merge any remaining index keys in order.
        let mut indices: Vec<u32> = Vec::new();
        let mut others: Vec<PropKey> = Vec::new();
        for k in rest {
            match k {
                PropKey::Index(i) => indices.push(i),
                other => others.push(other),
            }
        }
        if !indices.is_empty() {
            let mut all: Vec<u32> = out
                .iter()
                .filter_map(|k| match k {
                    PropKey::Index(i) => Some(*i),
                    _ => None,
                })
                .chain(indices)
                .collect();
            all.sort_unstable();
            all.dedup();
            out = all.into_iter().map(PropKey::Index).collect();
        }
        out.extend(others);
        out
    }
}

/// Placeholder for the interned names the key-ordering path needs once string
/// wrappers and typed arrays contribute synthetic keys.
pub struct OwnKeyNames {
    pub length: JsStr,
}

impl Trace for JsObject {
    fn trace(&self, tracer: &mut dyn Tracer) {
        if let Some(p) = &self.proto {
            tracer.visit(p);
        }
        self.props.trace(tracer);
        self.data.trace(tracer);
    }

    fn clear(&mut self) {
        self.proto = None;
        self.props.clear();
        self.data.clear();
    }
}

impl core::fmt::Debug for JsObject {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "[object {}]", self.class.to_string_tag())
    }
}

#[inline]
fn plain_value(property: &Property) -> Option<Value> {
    match &property.value {
        PropValue::Value(v) if !v.is_uninitialized() => Some(v.clone()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::string::JsString;
    use crate::symbol::new_symbol;

    fn skey(s: &str) -> PropKey {
        PropKey::from_string(&JsString::from_str(s))
    }

    #[test]
    fn own_keys_put_indices_first_in_numeric_order() {
        let mut m = PropertyMap::new();
        for k in ["b", "2", "a", "10", "1"] {
            m.insert(skey(k), Property::data(Value::Undefined, PropFlags::C_W_E));
        }
        let sym = new_symbol(None);
        m.insert(
            PropKey::Sym(sym),
            Property::data(Value::Undefined, PropFlags::C_W_E),
        );

        let keys: Vec<String> = m
            .own_keys()
            .iter()
            .map(|k| match k {
                PropKey::Index(i) => i.to_string(),
                PropKey::Str(s) => s.to_string_lossy(),
                PropKey::Sym(_) => "<sym>".to_string(),
            })
            .collect();
        assert_eq!(
            keys,
            vec!["1", "2", "10", "b", "a", "<sym>"],
            "indices ascending, then strings in insertion order, then symbols"
        );
    }

    #[test]
    fn reinserting_a_key_keeps_its_position() {
        let mut m = PropertyMap::new();
        m.insert(skey("a"), Property::data(Value::Int(1), PropFlags::C_W_E));
        m.insert(skey("b"), Property::data(Value::Int(2), PropFlags::C_W_E));
        m.insert(skey("a"), Property::data(Value::Int(3), PropFlags::C_W_E));
        let keys: Vec<String> = m
            .own_keys()
            .iter()
            .map(|k| k.to_js_string().unwrap().to_string_lossy())
            .collect();
        assert_eq!(keys, vec!["a", "b"]);
        assert!(matches!(
            m.get(&skey("a")).unwrap().as_data(),
            Some(Value::Int(3))
        ));
    }

    #[test]
    fn delete_then_reinsert_moves_to_the_end() {
        let mut m = PropertyMap::new();
        m.insert(skey("a"), Property::data(Value::Int(1), PropFlags::C_W_E));
        m.insert(skey("b"), Property::data(Value::Int(2), PropFlags::C_W_E));
        m.remove(&skey("a"));
        m.insert(skey("a"), Property::data(Value::Int(3), PropFlags::C_W_E));
        let keys: Vec<String> = m
            .own_keys()
            .iter()
            .map(|k| k.to_js_string().unwrap().to_string_lossy())
            .collect();
        assert_eq!(keys, vec!["b", "a"]);
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn compaction_preserves_order_and_lookup() {
        let mut m = PropertyMap::new();
        for i in 0..40 {
            m.insert(
                skey(&format!("k{i}")),
                Property::data(Value::Int(i), PropFlags::C_W_E),
            );
        }
        for i in 0..30 {
            m.remove(&skey(&format!("k{i}")));
        }
        assert_eq!(m.len(), 10);
        for i in 30..40 {
            assert!(
                matches!(m.get(&skey(&format!("k{i}"))).unwrap().as_data(), Some(Value::Int(v)) if *v == i),
                "k{i} survives compaction"
            );
        }
        let keys: Vec<String> = m
            .own_keys()
            .iter()
            .map(|k| k.to_js_string().unwrap().to_string_lossy())
            .collect();
        assert_eq!(keys.first().map(|s| s.as_str()), Some("k30"));
    }

    #[test]
    fn prop_flags_round_trip() {
        let f = PropFlags::from_parts(true, false, true);
        assert!(f.configurable() && !f.writable() && f.enumerable());
        assert_eq!(PropFlags::C_W_E, PropFlags::from_parts(true, true, true));
        assert!(!PropFlags::NONE.configurable());
        assert_eq!(format!("{:?}", PropFlags::C_W_E), "cwe");
        assert_eq!(format!("{:?}", PropFlags::NONE), "---");
    }

    #[test]
    fn class_metadata_matches_upstream_groupings() {
        assert!(ClassId::BytecodeFunction.is_function());
        assert!(!ClassId::Object.is_function());
        assert!(ClassId::Float64Array.is_typed_array());
        assert_eq!(ClassId::Float64Array.element_size(), Some(8));
        assert_eq!(ClassId::Uint8ClampedArray.element_size(), Some(1));
        assert_eq!(ClassId::Object.element_size(), None);
        assert_eq!(ClassId::Array.to_string_tag(), "Array");
        assert_eq!(ClassId::Map.to_string_tag(), "Object");
    }
}
