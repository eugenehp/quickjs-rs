//! ECMAScript modules.
//!
//! A module's top-level bindings are compiled as *upvalues* of its body
//! function rather than as frame locals. Linking then builds the upvalue array
//! from the module's own cells plus the cells of whatever it imports, which is
//! what makes an import a live binding: the importer and the exporter share one
//! heap cell, so a later assignment in the exporter is visible through the
//! import.

use crate::bytecode::{FunctionBytecode, VarBox};
use crate::context::Context;
use crate::gc::{Gc, Trace, Tracer};
use crate::object::{ClassId, JsObject, ObjectData};
use crate::string::JsStr;
use crate::sys::prelude::*;
use crate::sys::{HashMap, Lock, Ptr};
use crate::value::{JsResult, PropKey, Value};

/// Where a module is in its life cycle.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ModuleStatus {
    /// Parsed, not yet linked.
    Unlinked,
    /// Being linked, which is how an import cycle is detected.
    Linking,
    Linked,
    /// Being evaluated; a cycle sees the partially-initialised bindings.
    Evaluating,
    Evaluated,
    /// Linking or evaluation threw.
    Failed,
}

/// How one of a module's own top-level bindings is created.
#[derive(Clone, Debug)]
pub enum BindingSource {
    /// Declared by this module.
    Local,
    /// `import { name } from "specifier"`.
    Import { specifier: JsStr, name: JsStr },
    /// `import * as ns from "specifier"`.
    Namespace { specifier: JsStr },
}

/// What a module exports under a given name.
#[derive(Clone, Debug)]
pub enum ExportSource {
    /// A binding of this module, by index.
    Local(u16),
    /// `export { name } from "specifier"`.
    Indirect { specifier: JsStr, name: JsStr },
    /// `export * from "specifier"`.
    Star { specifier: JsStr },
}

/// In-memory compiled code. Hosts own cache lifetime and invalidation.
/// Unlike a registered module, it never stores live JS bindings or a namespace.
#[derive(Clone)]
pub struct PreparedModule {
    specifier: JsStr,
    body: Ptr<FunctionBytecode>,
    bindings: Vec<(JsStr, BindingSource)>,
    exports: Vec<(JsStr, ExportSource)>,
    requests: Vec<JsStr>,
}

/// Bounded, in-memory LRU for trusted host use. Use one cache per context.
/// The byte limit counts UTF-8 keys and source, not total heap usage.
/// Entries never contain evaluated module cells. Discard on policy changes.
pub struct ModuleCache {
    entries: Vec<(String, String, PreparedModule)>,
    capacity: usize,
    max_bytes: usize,
    bytes: usize,
}
impl ModuleCache {
    pub fn new(capacity: usize, max_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            capacity,
            max_bytes,
            bytes: 0,
        }
    }
    /// Returns a fresh, unlinked instance and whether compilation was avoided.
    pub fn load(
        &mut self,
        ctx: &mut Context,
        name: &str,
        source: &str,
    ) -> JsResult<(Gc<JsObject>, bool)> {
        if let Some(index) = self
            .entries
            .iter()
            .position(|(n, s, _)| n == name && s == source)
        {
            let entry = self.entries.remove(index);
            let module = ctx.instantiate_module(&entry.2);
            self.entries.push(entry);
            return Ok((module, true));
        }
        let size = name.len().saturating_add(source.len());
        if self.capacity == 0 || size > self.max_bytes {
            return Ok((ctx.compile_module(name, source)?, false));
        }
        let code = ctx.prepare_module(name, source)?;
        while self.entries.len() >= self.capacity || self.bytes > self.max_bytes - size {
            let (n, s, _) = self.entries.remove(0);
            self.bytes -= n.len() + s.len();
        }
        let module = ctx.instantiate_module(&code);
        self.bytes += size;
        self.entries.push((name.into(), source.into(), code));
        Ok((module, false))
    }
}

pub struct ModuleData {
    pub specifier: JsStr,
    pub body: Ptr<FunctionBytecode>,
    /// One entry per top-level binding, in the order the compiler assigned.
    pub bindings: Vec<(JsStr, BindingSource)>,
    /// Exported name to its source.
    pub exports: Vec<(JsStr, ExportSource)>,
    /// Specifiers this module imports from, in source order.
    pub requests: Vec<JsStr>,
    /// True once the recorded specifiers have been rewritten to their resolved
    /// form, so that linking can find each dependency by the key it was
    /// registered under.
    pub resolved: Lock<bool>,
    pub status: Lock<ModuleStatus>,
    /// The cells for this module's own bindings, created at link time.
    pub cells: Lock<Vec<Gc<VarBox>>>,
    /// The namespace object, created on first use.
    pub namespace: Lock<Option<Gc<JsObject>>>,
    /// True for a module the host supplied as a ready-made namespace object,
    /// whose exports are read off that object rather than from bindings.
    pub native: bool,
}

impl Trace for ModuleData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        if let Ok(cells) = self.cells.try_borrow() {
            for c in cells.iter() {
                tracer.visit(c);
            }
        }
        if let Ok(ns) = self.namespace.try_borrow() {
            if let Some(n) = ns.as_ref() {
                tracer.visit(n);
            }
        }
    }

    fn clear(&mut self) {
        if let Ok(mut c) = self.cells.try_borrow_mut() {
            c.clear();
        }
        if let Ok(mut n) = self.namespace.try_borrow_mut() {
            *n = None;
        }
    }
}

/// A body for a native module, which is never run.
fn empty_body() -> FunctionBytecode {
    FunctionBytecode {
        name: None,
        register_spans: false,
        register_code: Default::default(),
        number_loops: Vec::new(),
        numeric_stores: Vec::new(),
        code: vec![crate::bytecode::Instr::ReturnUndefined],
        lines: vec![0],
        offsets: vec![0],
        constants: Vec::new(),
        keys: Vec::new(),
        length: 0,
        num_locals: 0,
        num_boxes: 0,
        hoisted_vars: Default::default(),
        captures: Vec::new(),
        children: Vec::new(),
        kind: crate::ast::FunctionKind::Normal,
        is_strict: true,
        own_use_strict: false,
        is_arrow: false,
        is_method: false,
        is_derived_constructor: false,
        uses_arguments: false,
        mapped_args: Vec::new(),
        has_direct_eval: false,
        is_global_scope: false,
        eval_scopes: Vec::new(),
        source: None,
        filename: None,
        source_range: None,
        line: 0,
    }
}

/// Resolves a specifier to source text.
///
/// The engine does no I/O of its own, so an embedder supplies this; the `qjs`
/// command line reads from the file system.
/// Separates a specifier from the import type that qualifies it.
///
/// A code point that cannot appear in a module specifier, so the two halves are
/// always recoverable.
pub const ATTRIBUTE_SEPARATOR: char = '\u{1}';

/// Split a registry key back into the specifier and its import type.
pub fn split_module_key(key: &str) -> (&str, Option<&str>) {
    match key.split_once(ATTRIBUTE_SEPARATOR) {
        Some((spec, ty)) => (spec, Some(ty)),
        None => (key, None),
    }
}

pub trait ModuleLoader {
    /// Turn `specifier`, as written in the importing module, into a canonical
    /// name. The default treats it as already canonical.
    fn resolve(&mut self, base: &str, specifier: &str) -> Result<String, String> {
        let _ = base;
        Ok(specifier.to_string())
    }

    /// Fetch the source of a resolved specifier.
    fn load(&mut self, specifier: &str) -> Result<String, String>;

    /// Hand back a module the loader built itself, rather than source for the
    /// engine to compile.
    ///
    /// This is what a host that keeps its own module objects -- one written in
    /// C, say -- answers with. The default has none, so [`ModuleLoader::load`]
    /// is used instead.
    fn provide(&mut self, specifier: &str) -> Option<Gc<JsObject>> {
        let _ = specifier;
        None
    }
}

/// A loader backed by a fixed table, for tests and embedders with no file
/// system.
#[derive(Default)]
pub struct MapLoader {
    pub sources: HashMap<String, String>,
}

impl MapLoader {
    pub fn new() -> MapLoader {
        MapLoader::default()
    }

    pub fn add(&mut self, specifier: &str, source: &str) {
        self.sources
            .insert(specifier.to_string(), source.to_string());
    }
}

impl ModuleLoader for MapLoader {
    fn load(&mut self, specifier: &str) -> Result<String, String> {
        self.sources
            .get(specifier)
            .cloned()
            .ok_or_else(|| format!("module '{specifier}' not found"))
    }
}

impl Context {
    /// Build a module whose default export is the parsed JSON of `source`.
    fn make_json_module(&mut self, specifier: &str, source: &str) -> JsResult<Gc<JsObject>> {
        let json = self.get_property(
            &Value::Object(self.global()),
            &PropKey::from_string(&self.intern("JSON")),
        )?;
        let parse = self.get_property(&json, &PropKey::from_string(&self.intern("parse")))?;
        let text = Value::Str(self.intern(source));
        let value = self.call(parse, json, &[text])?;

        let ns = self.new_object();
        self.define_value(
            &ns,
            "default",
            value,
            crate::object::PropFlags::WRITABLE.union(crate::object::PropFlags::ENUMERABLE),
        );
        self.register_native_module(specifier, ns);
        self.lookup_module(specifier)
            .ok_or_else(|| self.type_error("failed to register the JSON module"))
    }

    /// Build the module `with { type: "text" }` asks for: the file's contents
    /// as the default export.
    fn make_text_module(&mut self, specifier: &str, source: &str) -> JsResult<Gc<JsObject>> {
        let ns = self.new_object();
        let text = Value::Str(self.intern(source));
        self.define_value(
            &ns,
            "default",
            text,
            crate::object::PropFlags::WRITABLE.union(crate::object::PropFlags::ENUMERABLE),
        );
        self.register_native_module(specifier, ns);
        self.lookup_module(specifier)
            .ok_or_else(|| self.type_error("failed to register the text module"))
    }

    /// Attach the module's name to a compile error.
    fn annotate_module_error(&mut self, err: Value, specifier: &str) -> Value {
        let Value::Object(o) = &err else {
            return err;
        };
        let key = PropKey::Str(self.names.message.clone());
        let Ok(message) = self.get_object_property(o, &key, &err) else {
            return err;
        };
        let Ok(text) = self.to_rust_string(&message) else {
            return err;
        };
        let combined = self.intern(&format!("{text}, in module '{specifier}'"));
        self.define_own(
            o,
            key,
            crate::object::Property::data(Value::Str(combined), crate::object::PropFlags::C_W),
        );
        err
    }

    /// Register an object as the namespace of a built-in module.
    ///
    /// `import * as std from "qjs:std"` then yields that object directly, with
    /// no source to compile or link.
    pub fn register_native_module(&mut self, specifier: &str, namespace: Gc<JsObject>) {
        let data = ModuleData {
            specifier: self.intern(specifier),
            body: Ptr::new(empty_body()),
            bindings: Vec::new(),
            exports: Vec::new(),
            requests: Vec::new(),
            resolved: Lock::new(true),
            status: Lock::new(ModuleStatus::Evaluated),
            cells: Lock::new(Vec::new()),
            namespace: Lock::new(Some(namespace.clone())),
            native: true,
        };
        let obj = self.alloc_object(JsObject::with_data(
            ClassId::ModuleNamespace,
            None,
            ObjectData::Module(Box::new(data)),
        ));
        self.register_module(specifier, obj);
    }

    /// Compile `source` as a module registered under `specifier`.
    pub fn compile_module(&mut self, specifier: &str, source: &str) -> JsResult<Gc<JsObject>> {
        let code = self.prepare_module(specifier, source)?;
        Ok(self.install_module(specifier, code))
    }

    /// Compile without registering or running. Keep the result in a bounded
    /// host cache keyed by specifier and exact source, within this context.
    pub fn prepare_module(&mut self, specifier: &str, source: &str) -> JsResult<PreparedModule> {
        use crate::ast::SourceType;
        let (program, direct_eval) = {
            let mut parser =
                crate::parser::Parser::new(source, SourceType::Module, self.interner.clone())
                    .map_err(|e| self.syntax_error(&e.message))?;
            parser.set_stack_headroom(self.stack_headroom());
            let program = parser
                .parse_program()
                .map_err(|e| self.syntax_error(&e.message))?;
            (program, parser.direct_eval)
        };

        let mut compiler = crate::compiler::Compiler::with_interner(self.interner.clone());
        compiler.set_stack_headroom(self.stack_headroom());
        let filename = self.intern(specifier);
        // A module body already owns its source. Avoid a duplicate copy
        // and a permanent interner entry for the entire script.
        compiler.set_source(crate::string::JsString::from_str(source));
        compiler.set_filename(filename.clone());
        compiler.vm_mode = self.vm_mode();
        compiler.set_has_direct_eval(direct_eval);
        let compiled = compiler
            .compile_module(&program)
            .map_err(|e| self.syntax_error(&e.message))?;

        Ok(PreparedModule {
            specifier: filename,
            body: Ptr::new(compiled.body),
            bindings: compiled.bindings,
            exports: compiled.exports,
            requests: compiled.requests,
        })
    }

    /// Register a fresh instance, resetting cells and link state on every use.
    pub fn instantiate_module(&mut self, code: &PreparedModule) -> Gc<JsObject> {
        let name = code.specifier.to_string_lossy();
        self.install_module(&name, code.clone())
    }

    fn install_module(&mut self, specifier: &str, code: PreparedModule) -> Gc<JsObject> {
        let data = ModuleData {
            specifier: code.specifier,
            body: code.body,
            bindings: code.bindings,
            exports: code.exports,
            requests: code.requests,
            resolved: Lock::new(false),
            status: Lock::new(ModuleStatus::Unlinked),
            cells: Lock::new(Vec::new()),
            namespace: Lock::new(None),
            native: false,
        };
        let obj = self.alloc_object(JsObject::with_data(
            ClassId::ModuleNamespace,
            None,
            ObjectData::Module(Box::new(data)),
        ));
        self.register_module(specifier, obj.clone());
        obj
    }

    /// Load, link and evaluate a module and everything it imports.
    pub fn eval_module(
        &mut self,
        specifier: &str,
        loader: &mut dyn ModuleLoader,
    ) -> JsResult<Value> {
        let m = self.load_module(specifier, loader)?;
        self.link_module(&m)?;
        self.evaluate_module(&m)
    }

    /// Rewrite a module's recorded specifiers into their resolved form.
    ///
    /// The compiler records what the source wrote -- `./dep.js` -- but linking
    /// looks modules up by the key they were registered under, which is what the
    /// loader resolved that to.
    fn resolve_specifiers(
        &mut self,
        module: &Gc<JsObject>,
        loader: &mut dyn ModuleLoader,
    ) -> JsResult<()> {
        let already = match &module.borrow().data {
            ObjectData::Module(d) => *d.resolved.borrow(),
            _ => true,
        };
        if already {
            return Ok(());
        }

        let (base, requests) = match &module.borrow().data {
            ObjectData::Module(d) => (
                d.specifier.to_string_lossy(),
                d.requests
                    .iter()
                    .map(|r| r.to_string_lossy())
                    .collect::<Vec<_>>(),
            ),
            _ => return Ok(()),
        };

        let (base, _) = split_module_key(&base);
        let base = base.to_string();
        let mut mapping: Vec<(String, JsStr)> = Vec::with_capacity(requests.len());
        for raw in &requests {
            // The import type travels with the specifier but is not part of
            // what the loader resolves.
            let (spec, ty) = split_module_key(raw);
            let resolved = loader
                .resolve(&base, spec)
                .map_err(|e| self.make_error(crate::context::ErrorKind::Reference, &e))?;
            let key = match ty {
                Some(t) => format!("{resolved}{ATTRIBUTE_SEPARATOR}{t}"),
                None => resolved,
            };
            mapping.push((raw.clone(), self.intern(&key)));
        }
        let lookup = |raw: &JsStr, mapping: &[(String, JsStr)]| -> JsStr {
            let text = raw.to_string_lossy();
            mapping
                .iter()
                .find(|(k, _)| *k == text)
                .map(|(_, v)| v.clone())
                .unwrap_or_else(|| raw.clone())
        };

        let mut b = module.borrow_mut();
        let ObjectData::Module(d) = &mut b.data else {
            return Ok(());
        };
        for r in d.requests.iter_mut() {
            *r = lookup(r, &mapping);
        }
        for (_, source) in d.bindings.iter_mut() {
            match source {
                BindingSource::Import { specifier, .. }
                | BindingSource::Namespace { specifier } => {
                    *specifier = lookup(specifier, &mapping);
                }
                BindingSource::Local => {}
            }
        }
        for (_, source) in d.exports.iter_mut() {
            match source {
                ExportSource::Indirect { specifier, .. } | ExportSource::Star { specifier } => {
                    *specifier = lookup(specifier, &mapping);
                }
                ExportSource::Local(_) => {}
            }
        }
        *d.resolved.borrow_mut() = true;
        Ok(())
    }

    /// Load the dependencies of an already-compiled module.
    ///
    /// `compile_module` does not fetch anything, so a caller that compiled the
    /// entry point itself uses this to bring in what it imports.
    pub fn load_module_deps(
        &mut self,
        module: &Gc<JsObject>,
        loader: &mut dyn ModuleLoader,
    ) -> JsResult<Gc<JsObject>> {
        self.resolve_specifiers(module, loader)?;
        let requests = match &module.borrow().data {
            ObjectData::Module(d) => d
                .requests
                .iter()
                .map(|r| r.to_string_lossy())
                .collect::<Vec<_>>(),
            _ => return self.throw_type("not a module"),
        };
        for r in requests {
            self.load_module(&r, loader)?;
        }
        Ok(module.clone())
    }

    /// Fetch and compile a module and, recursively, its imports.
    pub fn load_module(
        &mut self,
        specifier: &str,
        loader: &mut dyn ModuleLoader,
    ) -> JsResult<Gc<JsObject>> {
        if let Some(m) = self.lookup_module(specifier) {
            return Ok(m);
        }
        let (path, ty) = split_module_key(specifier);
        // A loader that builds its own modules answers here and is done.
        if let Some(m) = loader.provide(path) {
            self.register_module(specifier, m.clone());
            return Ok(m);
        }
        let source = loader
            .load(path)
            .map_err(|e| self.make_error(crate::context::ErrorKind::Reference, &e))?;

        // A JSON module is data, not code: it parses as JSON and exports the
        // result as its default. An explicit `with { type: "json" }` says so,
        // and so does the `.json` extension on its own.
        if ty == Some("json") || (ty.is_none() && path.ends_with(".json")) {
            return self.make_json_module(specifier, &source);
        }
        // `with { type: "text" }` exports the file's contents verbatim.
        if ty == Some("text") {
            return self.make_text_module(specifier, &source);
        }

        let m = self.compile_module(specifier, &source).map_err(|e| {
            // Name the module that failed, since the importer's line number
            // says nothing about where the error actually is.
            self.annotate_module_error(e, specifier)
        })?;
        // Load what it imports, so that linking has everything to hand.
        self.load_module_deps(&m, loader)
    }

    /// Create every binding cell and wire imports to their exporters.
    pub fn link_module(&mut self, module: &Gc<JsObject>) -> JsResult<()> {
        let status = self.module_status(module);
        match status {
            // A cycle reaches a module that is already being linked; its cells
            // exist by then, so there is nothing more to do.
            ModuleStatus::Linking
            | ModuleStatus::Linked
            | ModuleStatus::Evaluated
            | ModuleStatus::Evaluating => return Ok(()),
            ModuleStatus::Failed => return self.throw_type("the module failed to link"),
            ModuleStatus::Unlinked => {}
        }
        self.set_module_status(module, ModuleStatus::Linking);

        // Own cells first, so an import cycle can find them.
        // A self-contained module has no foreign cells to resolve and
        // no links that can re-enter this module. Keep one distinct cell
        // per local and skip cloning both tables on that path.
        let (count, imports) = match &module.borrow().data {
            ObjectData::Module(d) => {
                let local = d.requests.is_empty()
                    && d.bindings
                        .iter()
                        .all(|(_, b)| matches!(b, BindingSource::Local))
                    && d.exports
                        .iter()
                        .all(|(_, e)| matches!(e, ExportSource::Local(_)));
                (d.bindings.len(), (!local).then(|| d.bindings.clone()))
            }
            _ => return self.throw_type("not a module"),
        };
        let mut cells = Vec::with_capacity(count);
        for _ in 0..count {
            cells.push(self.alloc_box(Value::Uninitialized));
        }
        if let ObjectData::Module(d) = &module.borrow().data {
            *d.cells.borrow_mut() = cells;
        }

        let Some(bindings) = imports else {
            self.set_module_status(module, ModuleStatus::Linked);
            return Ok(());
        };

        // Link what this module imports.
        let requests: Vec<JsStr> = match &module.borrow().data {
            ObjectData::Module(d) => d.requests.clone(),
            _ => Vec::new(),
        };
        for r in &requests {
            let Some(dep) = self.lookup_module(&r.to_string_lossy()) else {
                return Err(self.make_error(
                    crate::context::ErrorKind::Reference,
                    &format!("module '{}' was not loaded", r.to_string_lossy()),
                ));
            };
            self.link_module(&dep)?;
        }

        // Replace each imported binding's cell with the exporter's, which is
        // what makes the binding live rather than a copy.
        for (i, (_, source)) in bindings.iter().enumerate() {
            match source {
                BindingSource::Local => {}
                BindingSource::Import { specifier, name } => {
                    let cell = self.resolve_export(specifier, name)?;
                    if let ObjectData::Module(d) = &module.borrow().data {
                        d.cells.borrow_mut()[i] = cell;
                    }
                }
                BindingSource::Namespace { specifier } => {
                    let Some(dep) = self.lookup_module(&specifier.to_string_lossy()) else {
                        return self.throw_type("module not found");
                    };
                    let ns = self.module_namespace(&dep)?;
                    let cell = self.alloc_box(Value::Object(ns));
                    if let ObjectData::Module(d) = &module.borrow().data {
                        d.cells.borrow_mut()[i] = cell;
                    }
                }
            }
        }

        // A re-export names a binding of another module, which has to exist:
        // `export { missing } from "..."` fails exactly where a direct import
        // of the same name would.
        let exports = match &module.borrow().data {
            ObjectData::Module(d) => d.exports.clone(),
            _ => Vec::new(),
        };
        for (_, source) in &exports {
            if let ExportSource::Indirect { specifier, name } = source {
                self.resolve_export(specifier, name)?;
            }
        }

        self.set_module_status(module, ModuleStatus::Linked);
        Ok(())
    }

    /// The cell an exported name resolves to.
    fn resolve_export(&mut self, specifier: &JsStr, name: &JsStr) -> JsResult<Gc<VarBox>> {
        // A native module has no bindings; its namespace object is the source
        // of every export.
        let key = specifier.to_string_lossy();
        let Some(dep) = self.lookup_module(&key) else {
            return Err(self.make_error(
                crate::context::ErrorKind::Reference,
                &format!("module '{}' was not loaded", key),
            ));
        };
        let native = match &dep.borrow().data {
            ObjectData::Module(d) if d.native => d.namespace.borrow().clone(),
            _ => None,
        };
        if let Some(ns) = native {
            let key = PropKey::from_string(name);
            let v = self.get_object_property(&ns, &key, &Value::Object(ns.clone()))?;
            return Ok(self.alloc_box(v));
        }
        self.link_module(&dep)?;

        let exports = match &dep.borrow().data {
            ObjectData::Module(d) => {
                // Resolve local exports by their live cell without copying
                // a whole export table on each namespace read.
                if let Some((_, ExportSource::Local(i))) =
                    d.exports.iter().find(|(exported, _)| exported.equals(name))
                {
                    if let Some(cell) = d.cells.borrow().get(*i as usize) {
                        return Ok(cell.clone());
                    }
                }
                d.exports.clone()
            }
            _ => return self.throw_type("not a module"),
        };
        for (exported, source) in &exports {
            if !exported.equals(name) {
                continue;
            }
            return match source {
                ExportSource::Local(_) => self.throw_type("the module binding is missing"),
                // A re-export forwards to the module it came from.
                ExportSource::Indirect { specifier, name } => self.resolve_export(specifier, name),
                ExportSource::Star { .. } => {
                    self.throw_type("'export *' does not provide a named binding")
                }
            };
        }

        // `export * from` contributes every name the other module exports.
        for (_, source) in &exports {
            if let ExportSource::Star { specifier } = source {
                if let Ok(cell) = self.resolve_export(specifier, name) {
                    return Ok(cell);
                }
            }
        }

        Err(self.make_error(
            crate::context::ErrorKind::Syntax,
            &format!(
                "module '{}' does not export '{}'",
                specifier.to_string_lossy(),
                name.to_string_lossy()
            ),
        ))
    }

    /// Run a module's body, after its dependencies.
    pub fn evaluate_module(&mut self, module: &Gc<JsObject>) -> JsResult<Value> {
        match self.module_status(module) {
            // A cycle reaches a module already running; its bindings are
            // partially initialised, which is what the specification exposes.
            ModuleStatus::Evaluating | ModuleStatus::Evaluated => return Ok(Value::Undefined),
            ModuleStatus::Failed => return self.throw_type("the module failed to evaluate"),
            ModuleStatus::Unlinked => self.link_module(module)?,
            ModuleStatus::Linking | ModuleStatus::Linked => {}
        }
        self.set_module_status(module, ModuleStatus::Evaluating);

        let requests: Vec<JsStr> = match &module.borrow().data {
            ObjectData::Module(d) => d.requests.clone(),
            _ => Vec::new(),
        };
        for r in &requests {
            if let Some(dep) = self.lookup_module(&r.to_string_lossy()) {
                self.evaluate_module(&dep)?;
            }
        }

        let (body, cells) = match &module.borrow().data {
            ObjectData::Module(d) => (d.body.clone(), d.cells.borrow().clone()),
            _ => return self.throw_type("not a module"),
        };
        let f = self.make_closure(body, cells, None);
        let r = self.call(Value::Object(f), Value::Undefined, &[]);
        match r {
            Ok(v) => {
                self.set_module_status(module, ModuleStatus::Evaluated);
                // A module with top-level `await` evaluates to a promise; its
                // body only finishes once the queue has drained, and a rejection
                // is the module's failure.
                if let Value::Object(p) = &v {
                    if matches!(p.borrow().data, ObjectData::Promise(_)) {
                        self.run_jobs()?;
                        if let ObjectData::Promise(data) = &p.borrow().data {
                            if let crate::builtins::promise::PromiseState::Rejected(reason) =
                                &data.state
                            {
                                let reason = reason.clone();
                                self.set_module_status(module, ModuleStatus::Failed);
                                return Err(reason);
                            }
                        }
                    }
                }
                Ok(v)
            }
            Err(e) => {
                self.set_module_status(module, ModuleStatus::Failed);
                Err(e)
            }
        }
    }

    /// The module namespace object.
    ///
    /// Its properties are read from the module's binding cells each time rather
    /// than copied, so a namespace obtained before evaluation still reports the
    /// right values afterwards.
    pub fn module_namespace(&mut self, module: &Gc<JsObject>) -> JsResult<Gc<JsObject>> {
        if let ObjectData::Module(d) = &module.borrow().data {
            if let Some(ns) = d.namespace.borrow().as_ref() {
                return Ok(ns.clone());
            }
        }
        self.link_module(module)?;

        let ns = self.alloc_object(JsObject::with_data(
            ClassId::ModuleNamespace,
            None,
            ObjectData::Namespace(module.clone()),
        ));
        crate::builtins::set_to_string_tag(self, &ns, "Module");
        ns.borrow_mut().prevent_extensions();

        if let ObjectData::Module(d) = &module.borrow().data {
            *d.namespace.borrow_mut() = Some(ns.clone());
        }
        Ok(ns)
    }

    /// The names a module namespace exposes, sorted as the specification
    /// requires.
    pub fn namespace_names(&mut self, module: &Gc<JsObject>) -> JsResult<Vec<JsStr>> {
        // A native module reports whatever its namespace object has.
        let native = match &module.borrow().data {
            ObjectData::Module(d) if d.native => d.namespace.borrow().clone(),
            _ => None,
        };
        if let Some(ns) = native {
            let keys = self.own_property_keys(&ns)?;
            let mut names: Vec<JsStr> = keys.iter().filter_map(|k| k.to_js_string()).collect();
            names.sort_by(|a, b| a.compare(b));
            return Ok(names);
        }
        let (exports, specifier) = match &module.borrow().data {
            ObjectData::Module(d) => (d.exports.clone(), d.specifier.clone()),
            _ => return self.throw_type("not a module"),
        };
        let _ = specifier;
        let mut names: Vec<JsStr> = Vec::new();
        for (name, source) in &exports {
            match source {
                ExportSource::Star { specifier } => {
                    // `export *` contributes every name of the other module
                    // except `default`.
                    if let Some(dep) = self.lookup_module(&specifier.to_string_lossy()) {
                        for n in self.namespace_names(&dep)? {
                            if !n.eq_str("default") {
                                names.push(n);
                            }
                        }
                    }
                }
                _ => names.push(name.clone()),
            }
        }
        names.sort_by(|a, b| a.compare(b));
        names.dedup_by(|a, b| a.equals(b));
        Ok(names)
    }

    /// Read an exported binding through a namespace.
    pub fn namespace_get(
        &mut self,
        module: &Gc<JsObject>,
        name: &JsStr,
    ) -> JsResult<Option<Value>> {
        let specifier = match &module.borrow().data {
            ObjectData::Module(d) => d.specifier.clone(),
            _ => return Ok(None),
        };
        match self.resolve_export(&specifier, name) {
            Ok(cell) => {
                let v = cell.borrow().value.clone();
                // A binding still in its dead zone is an error to read.
                if v.is_uninitialized() {
                    return Err(self.reference_error(&format!(
                        "cannot access '{}' before it is initialised",
                        name.to_string_lossy()
                    )));
                }
                Ok(Some(v))
            }
            Err(_) => Ok(None),
        }
    }

    fn module_status(&self, module: &Gc<JsObject>) -> ModuleStatus {
        match &module.borrow().data {
            ObjectData::Module(d) => *d.status.borrow(),
            _ => ModuleStatus::Failed,
        }
    }

    fn set_module_status(&self, module: &Gc<JsObject>, s: ModuleStatus) {
        if let ObjectData::Module(d) = &module.borrow().data {
            *d.status.borrow_mut() = s;
        }
    }
}
