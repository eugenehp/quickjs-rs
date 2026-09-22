//! The runtime and context objects a caller holds pointers to.
//!
//! Upstream splits a `JSRuntime` (the heap and everything global to it) from a
//! `JSContext` (one realm). This engine has one type doing both, so a runtime
//! here owns a list of contexts and everything that is genuinely per-heap:
//! atoms, classes, the job queue and the host hooks.

use crate::types::*;
use core::ffi::{c_int, c_void};
use quickrs_core::context::Context;
use quickrs_core::symbol::Symbol;
use quickrs_core::value::Value;
use std::collections::HashMap;
use std::ffi::CString;

/// The first class id `JS_NewClassID` hands out.
///
/// Below it sit the engine's own classes, so that `JS_GetClassID` on an
/// ordinary object reports something `JS_GetClassName` can name.
pub const FIRST_USER_CLASS_ID: JSClassID = 256;

/// What a `JSAtom` names.
pub enum AtomKind {
    Text(String),
    Symbol(Symbol),
}

pub struct AtomEntry {
    pub kind: AtomKind,
    pub refcount: usize,
}

/// A class an embedder registered with `JS_NewClass`.
pub struct ClassRecord {
    pub name: String,
    pub finalizer: Option<JSClassFinalizer>,
    pub gc_mark: Option<JSClassGCMark>,
    pub call: Option<JSClassCall>,
    /// The host's own answers to the object operations, copied out of the
    /// `JSClassDef` because the caller's table need not outlive the call.
    pub exotic: Option<ExoticMethods>,
}

/// The subset of `JSClassExoticMethods` this engine consults.
#[derive(Clone, Copy)]
pub struct ExoticMethods {
    pub get_own_property: Option<
        unsafe extern "C" fn(*mut JSContext, *mut JSPropertyDescriptor, JSValue, JSAtom) -> c_int,
    >,
}

/// A job queued by `JS_EnqueueJob`, waiting for `JS_ExecutePendingJob`.
pub struct PendingJob {
    pub ctx: *mut JSContext,
    pub func: JSJobFunc,
    pub args: Vec<Value>,
}

pub struct Runtime {
    pub opaque: *mut c_void,
    pub info: Option<CString>,
    /// Every context made on this runtime, in creation order.
    pub contexts: Vec<*mut ContextState>,
    /// Class records indexed by id. Index 0 is never used: `JS_NewClassID`
    /// starts at 1, as upstream does.
    pub classes: Vec<Option<ClassRecord>>,
    pub atoms: Vec<Option<AtomEntry>>,
    pub atoms_by_text: HashMap<String, JSAtom>,
    pub free_atoms: Vec<JSAtom>,
    pub interrupt: Option<(JSInterruptHandler, *mut c_void)>,
    pub rejection_tracker: Option<(JSHostPromiseRejectionTracker, *mut c_void)>,
    pub promise_hook: Option<(JSPromiseHook, *mut c_void)>,
    /// Set once the host has supplied an allocator for shared memory, which
    /// is what a growable `SharedArrayBuffer` needs.
    pub shared_allocator: bool,
    pub module_loader: Option<(JSModuleLoaderFunc, *mut c_void)>,
    pub module_normalize: Option<(JSModuleNormalizeFunc, *mut c_void)>,
    pub jobs: std::collections::VecDeque<PendingJob>,
    pub memory_limit: usize,
    pub gc_threshold: usize,
    pub max_stack_size: usize,
    pub dump_flags: u64,
    pub can_block: bool,
    /// Finalizers registered with `JS_AddRuntimeFinalizer`, run in reverse.
    pub finalizers: Vec<(
        unsafe extern "C" fn(*mut JSRuntime, *mut c_void),
        *mut c_void,
    )>,
}

impl Runtime {
    pub fn new() -> Box<Runtime> {
        Box::new(Runtime {
            opaque: core::ptr::null_mut(),
            info: None,
            contexts: Vec::new(),
            // Slots up to `FIRST_USER_CLASS_ID` stand for the engine's own
            // classes, so `JS_GetClassID` on a built-in object names one.
            classes: (0..FIRST_USER_CLASS_ID).map(|_| None).collect(),
            // Atom 0 is `JS_ATOM_NULL`, which never names anything.
            atoms: vec![None],
            atoms_by_text: HashMap::new(),
            free_atoms: Vec::new(),
            interrupt: None,
            rejection_tracker: None,
            promise_hook: None,
            shared_allocator: false,
            module_loader: None,
            module_normalize: None,
            jobs: std::collections::VecDeque::new(),
            memory_limit: usize::MAX,
            gc_threshold: 256 * 1024,
            max_stack_size: 1 << 20,
            dump_flags: 0,
            can_block: true,
            finalizers: Vec::new(),
        })
    }

    // ---- atoms ----------------------------------------------------------

    /// Intern `text`, taking a reference to the atom that names it.
    pub fn atom_for_text(&mut self, text: &str) -> JSAtom {
        if let Some(&atom) = self.atoms_by_text.get(text) {
            if let Some(entry) = self.atoms[atom as usize].as_mut() {
                entry.refcount += 1;
            }
            return atom;
        }
        let entry = AtomEntry {
            kind: AtomKind::Text(text.to_string()),
            refcount: 1,
        };
        let atom = match self.free_atoms.pop() {
            Some(a) => {
                self.atoms[a as usize] = Some(entry);
                a
            }
            None => {
                self.atoms.push(Some(entry));
                (self.atoms.len() - 1) as JSAtom
            }
        };
        self.atoms_by_text.insert(text.to_string(), atom);
        atom
    }

    /// Intern a symbol as an atom. Symbols are compared by identity, so this
    /// scans rather than using the text index.
    pub fn atom_for_symbol(&mut self, sym: &Symbol) -> JSAtom {
        for (i, slot) in self.atoms.iter_mut().enumerate() {
            if let Some(entry) = slot {
                if let AtomKind::Symbol(s) = &entry.kind {
                    if quickrs_core::sys::Ptr::ptr_eq(s, sym) {
                        entry.refcount += 1;
                        return i as JSAtom;
                    }
                }
            }
        }
        let entry = AtomEntry {
            kind: AtomKind::Symbol(sym.clone()),
            refcount: 1,
        };
        match self.free_atoms.pop() {
            Some(a) => {
                self.atoms[a as usize] = Some(entry);
                a
            }
            None => {
                self.atoms.push(Some(entry));
                (self.atoms.len() - 1) as JSAtom
            }
        }
    }

    pub fn atom_dup(&mut self, atom: JSAtom) -> JSAtom {
        if let Some(Some(entry)) = self.atoms.get_mut(atom as usize) {
            entry.refcount += 1;
        }
        atom
    }

    pub fn atom_free(&mut self, atom: JSAtom) {
        if atom == JS_ATOM_NULL {
            return;
        }
        let Some(Some(entry)) = self.atoms.get_mut(atom as usize) else {
            return;
        };
        entry.refcount -= 1;
        if entry.refcount > 0 {
            return;
        }
        if let AtomKind::Text(text) = &entry.kind {
            let text = text.clone();
            self.atoms_by_text.remove(&text);
        }
        self.atoms[atom as usize] = None;
        self.free_atoms.push(atom);
    }

    pub fn atom_kind(&self, atom: JSAtom) -> Option<&AtomKind> {
        self.atoms.get(atom as usize)?.as_ref().map(|e| &e.kind)
    }
}

/// One realm, plus the bookkeeping the C API needs around it.
pub struct ContextState {
    pub rt: *mut Runtime,
    pub core: Context,
    /// The thrown value, held until `JS_GetException` asks for it. This is how
    /// a `Result`-returning engine presents itself to an API whose failure
    /// signal is a sentinel return value.
    pub exception: Option<Value>,
    /// Set for an error that `catch` must not see.
    pub uncatchable: bool,
    pub opaque: *mut c_void,
    pub refcount: usize,
    /// Prototypes registered per class id by `JS_SetClassProto`.
    pub class_protos: HashMap<JSClassID, Value>,
    /// Lengths of the UTF-16 strings handed out, so `JS_FreeCStringUTF16` can
    /// rebuild the allocation it has to release.
    pub utf16_strings: HashMap<usize, usize>,
    /// Modules created with `JS_NewCModule`, kept alive for the runtime's life.
    pub c_modules: Vec<Box<CModule>>,
}

/// A module whose exports a host fills in from C.
pub struct CModule {
    pub name: String,
    pub init: Option<JSModuleInitFunc>,
    pub export_names: Vec<String>,
    pub exports: HashMap<String, Value>,
    pub private_value: Value,
    /// The namespace object, built when the module is first needed.
    pub namespace: Option<Value>,
}

impl ContextState {
    /// Record a thrown value and answer with the exception sentinel.
    pub fn throw(&mut self, value: Value) -> JSValue {
        self.exception = Some(value);
        JS_EXCEPTION
    }

    /// Turn a `Result` into what C expects: the value, or the sentinel with
    /// the error stored for `JS_GetException`.
    pub fn result(&mut self, r: quickrs_core::value::JsResult<Value>) -> JSValue {
        match r {
            Ok(v) => crate::conv::to_js(v),
            Err(e) => self.throw(e),
        }
    }

    /// The same, for the functions that report failure as `-1`.
    pub fn status(&mut self, r: quickrs_core::value::JsResult<()>) -> core::ffi::c_int {
        match r {
            Ok(()) => 0,
            Err(e) => {
                self.exception = Some(e);
                -1
            }
        }
    }
}

/// A module loader that asks the host through the callbacks it registered with
/// `JS_SetModuleLoaderFunc`.
///
/// The C loader hands back a `JSModuleDef *`, which only a C module can be
/// here, so what a host script loader returns is reported as unresolvable
/// rather than guessed at.
pub struct HostLoader {
    pub ctx: *mut JSContext,
}

impl HostLoader {
    /// Resolve what a C loader handed back into the engine's own module.
    fn load_from_host(
        &mut self,
        specifier: &str,
    ) -> Option<quickrs_core::gc::Gc<quickrs_core::object::JsObject>> {
        // SAFETY: the loader never outlives the call it was made for.
        let state = unsafe { ctx(self.ctx) };
        let r = unsafe { runtime_of(state) };
        let (loader, opaque) = r.module_loader?;
        let name = std::ffi::CString::new(specifier).ok()?;
        // SAFETY: the host registered this function and the name is
        // NUL-terminated for the duration of the call.
        let m = unsafe { loader(self.ctx, name.as_ptr(), opaque) };
        if m.is_null() {
            return None;
        }
        crate::api_misc::module_object(self.ctx, m)
    }
}

impl quickrs_core::module::ModuleLoader for HostLoader {
    fn resolve(&mut self, base: &str, specifier: &str) -> Result<String, String> {
        // SAFETY: the loader never outlives the call it was made for.
        let state = unsafe { ctx(self.ctx) };
        let r = unsafe { runtime_of(state) };
        let Some((normalize, opaque)) = r.module_normalize else {
            return Ok(specifier.to_string());
        };
        let base_c = std::ffi::CString::new(base).map_err(|e| e.to_string())?;
        let spec_c = std::ffi::CString::new(specifier).map_err(|e| e.to_string())?;
        // SAFETY: the host registered this function and both strings are
        // NUL-terminated for the duration of the call.
        let out = unsafe { normalize(self.ctx, base_c.as_ptr(), spec_c.as_ptr(), opaque) };
        if out.is_null() {
            return Err(alloc_message(specifier));
        }
        let text = unsafe { std::ffi::CStr::from_ptr(out) }
            .to_string_lossy()
            .into_owned();
        Ok(text)
    }

    fn load(&mut self, specifier: &str) -> Result<String, String> {
        Err(alloc_message(specifier))
    }

    fn provide(
        &mut self,
        specifier: &str,
    ) -> Option<quickrs_core::gc::Gc<quickrs_core::object::JsObject>> {
        self.load_from_host(specifier)
    }
}

fn alloc_message(specifier: &str) -> String {
    format!("cannot load module '{specifier}': no module loader answered for it")
}

// ---------------------------------------------------------------------------
// Pointer traffic
// ---------------------------------------------------------------------------

/// Reinterpret a caller's `JSContext *`.
///
/// # Safety
///
/// `ctx` must be a pointer this library handed out and not yet freed.
#[inline]
pub unsafe fn ctx<'a>(ctx: *mut JSContext) -> &'a mut ContextState {
    unsafe { &mut *(ctx as *mut ContextState) }
}

/// Reinterpret a caller's `JSRuntime *`.
///
/// # Safety
///
/// As [`ctx`], for a runtime.
#[inline]
pub unsafe fn rt<'a>(rt: *mut JSRuntime) -> &'a mut Runtime {
    unsafe { &mut *(rt as *mut Runtime) }
}

/// The runtime a context belongs to.
///
/// # Safety
///
/// `c` must hold a live runtime pointer, which it does for its whole life.
#[inline]
pub unsafe fn runtime_of<'a>(c: &ContextState) -> &'a mut Runtime {
    unsafe { &mut *c.rt }
}
