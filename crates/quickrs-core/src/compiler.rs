//! The compiler: [`Program`] in, [`FunctionBytecode`] out.
//!
//! # Capture analysis
//!
//! A binding referenced by a nested function has to outlive the frame that
//! declared it, so it is allocated a heap cell instead of a frame slot. Deciding
//! that needs to happen *before* any instruction mentioning the binding is
//! emitted, so each function body is pre-scanned: [`collect_captured_names`]
//! gathers every identifier mentioned anywhere inside a nested function, and any
//! declaration whose name is in that set is boxed.
//!
//! The scan deliberately ignores shadowing inside the nested function, so it can
//! over-approximate -- a binding may be boxed that did not need to be. That
//! costs an allocation and an indirection, never correctness, and it keeps the
//! analysis to a single linear walk with no environment to thread through.

use crate::ast::*;
use crate::bytecode::{
    BindingRole, Capture, CodeBuilder, ConstIndex, FunctionBytecode, Instr, Label, SlotIndex,
};
use crate::lexer::SyntaxError;
use crate::string::JsStr;
use crate::sys::prelude::*;
use crate::sys::{HashMap, HashSet, Ptr};
use crate::value::Value;

type CompileResult<T> = Result<T, SyntaxError>;

/// Where a resolved binding lives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Storage {
    /// A plain frame slot.
    Local(SlotIndex),
    /// A heap cell in the frame's box array.
    Boxed(SlotIndex),
    /// A cell captured from an enclosing function.
    Upvalue(SlotIndex),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BindingKind {
    /// `var` and function declarations: hoisted, no dead zone.
    Var,
    /// `let`, class declarations, and catch parameters.
    Let,
    /// `const`, which rejects assignment.
    Const,
    /// A function parameter.
    Param,
    /// The self-reference of a named function expression: immutable, but
    /// assigning to it is a silent no-op in sloppy mode rather than an error.
    SelfName,
}

impl BindingKind {
    /// True for the forms that start in a temporal dead zone.
    fn has_tdz(self) -> bool {
        matches!(self, BindingKind::Let | BindingKind::Const)
    }

    fn is_immutable(self) -> bool {
        matches!(self, BindingKind::Const | BindingKind::SelfName)
    }
}

#[derive(Clone, Copy, Debug)]
struct Binding {
    storage: Storage,
    kind: BindingKind,
}

/// One lexical scope: a function body, a block, or a loop head.
#[derive(Default)]
struct Scope {
    /// Bindings keyed by the identity of their interned name.
    names: HashMap<usize, Binding>,
    /// The same names in declaration order, which a direct `eval` needs so that
    /// the cells it is handed line up with the code compiled against them.
    order: Vec<JsStr>,
    /// Boxed bindings declared here, which a loop re-creates each iteration.
    boxed_slots: Vec<SlotIndex>,
    /// Names bound by a `catch` parameter, which a `var` in evaluated code is
    /// allowed to redeclare even though the binding is lexical.
    catch_params: Vec<usize>,
}

// A jump that crosses the target of a nested loop must unwind its
// handler and iterator, interleaved with the enclosing finally blocks.
#[derive(Clone)]
enum ExitAction {
    Statements(Vec<Stmt>),
    Catch(u32),
    Iteration { close: Option<bool>, line: u32 },
}

/// A statement a `break` or `continue` can target.
struct BreakableScope {
    labels: Vec<JsStr>,
    /// `continue` only targets a loop; `break` targets a loop or a `switch`.
    is_loop: bool,
    /// Depth of the `finally` stack when this statement began, so that a jump
    /// out of it knows how many `finally` blocks it escapes.
    finally_depth: usize,
}

/// A jump awaiting a `break` or `continue` target.
struct PendingJump {
    span: Span,
    patch: crate::bytecode::Patch,
    label: Option<JsStr>,
    is_continue: bool,
}

/// How a function being compiled differs from a plain one.
///
/// These arrive together at `push_function`, where as positional booleans they
/// read as `(true, true, false, false, false)` and say nothing.
#[derive(Clone, Copy, Default)]
struct FunctionShape {
    /// The body is strict code.
    is_strict: bool,
    /// The body itself began with a `"use strict"` directive, which nested
    /// functions inherit even though implicit strictness is not inherited.
    own_use_strict: bool,
    is_arrow: bool,
    is_method: bool,
    /// The outermost scope of a script, whose `var`s become global properties.
    is_global_scope: bool,
}

/// The shape of the code a direct `eval` is being compiled inside.
///
/// The caller's frame decides all of these, and they travel together from the
/// interpreter through `Context::compile_direct_eval` into the compiler. Not
/// to be confused with [`crate::bytecode::EvalScope`], which is what a call
/// site records for the bindings an `eval` there can reach.
#[derive(Clone, Default)]
pub struct EnclosingCode {
    /// The caller is strict, so the evaluated code is too.
    pub strict: bool,
    /// The caller's body began with a `"use strict"` directive.
    pub own_use_strict: bool,
    /// The caller is a method, which decides whether `super` may appear.
    pub in_method: bool,
    /// A `with` scope, or a function's `eval` scope object, is on the chain.
    pub in_with: bool,
    /// Whether the enclosing non-arrow function provides new.target.
    pub allows_new_target: bool,
    /// Direct eval in a field initializer may not reference arguments.
    pub in_initializer: bool,
    /// The caller is a function rather than the global scope.
    pub in_function: bool,
    /// The call sits in a parameter initialiser, where `var` is not allowed to
    /// reach the enclosing variable environment.
    pub in_parameters: bool,
    /// Lexical bindings of the calling function, which a `var` here collides
    /// with rather than shadows.
    pub lexicals: Vec<JsStr>,
}

/// State for one function being compiled.
struct FunctionState {
    builder: CodeBuilder,
    scopes: Vec<Scope>,
    num_locals: u32,
    num_boxes: u32,
    hoisted_vars: Vec<(bool, SlotIndex)>,
    captures: Vec<Capture>,
    /// Maps an enclosing binding's name identity to the upvalue index that
    /// forwards it.
    upvalue_map: HashMap<usize, SlotIndex>,
    children: Vec<Ptr<FunctionBytecode>>,
    /// Names that must be boxed because a nested function refers to them.
    captured_names: HashSet<usize>,
    kind: FunctionKind,
    is_strict: bool,
    /// True when this function carries its own `"use strict"`, which is what
    /// decides whether assignment to its own name is refused.
    own_use_strict: bool,
    is_arrow: bool,
    is_method: bool,
    is_derived_constructor: bool,
    allows_new_target: bool,
    in_initializer: bool,
    super_initializer: Option<JsStr>,
    uses_arguments: bool,
    /// Open `break`/`continue` jumps for the enclosing breakable statements.
    pending: Vec<PendingJump>,
    /// Bodies of the `finally` blocks currently in scope, outermost first.
    ///
    /// A `break`, `continue` or `return` that leaves a protected region has to
    /// run each `finally` it escapes before the jump takes effect, so the
    /// compiler emits a copy of every one of them at that point.
    finally_stack: Vec<ExitAction>,
    /// The enclosing statements a `break` or `continue` can target, innermost
    /// last.
    breakables: Vec<BreakableScope>,
    /// Labels attached to the statement currently being compiled.
    pending_labels: Vec<JsStr>,
    /// True at the top level of a script, where `var` becomes a global.
    is_global_scope: bool,
    /// True inside a `with` body, where an unresolved name goes through the
    /// scope chain rather than straight to the global object.
    in_with: bool,
    outer_with: bool,
    /// Scope descriptors for the direct `eval` calls in this function.
    eval_scopes: Vec<crate::bytecode::EvalScope>,
    /// True while a parameter list is being compiled, where a direct `eval`
    /// may not declare `arguments`.
    in_parameters: bool,
    /// True when a parameter list contains an expression, which gives the body
    /// a variable environment separate from the parameters'.
    params_have_expressions: bool,
    /// True while the parameters of a function with a mapped `arguments`
    /// object are being declared: each needs a cell the object can share.
    box_params: bool,
    /// Box slot of each parameter, for a mapped `arguments` object.
    mapped_args: Vec<SlotIndex>,
    /// Slot that accumulates the script's completion value.
    ///
    /// `eval` reports the value of the last expression statement, so at the top
    /// level an expression statement stores into this slot instead of
    /// discarding its value. Inside a function there is no completion value and
    /// this stays `None`.
    completion_slot: Option<SlotIndex>,
}

/// A compiled module: its body plus the tables linking needs.
pub struct CompiledModule {
    pub body: FunctionBytecode,
    /// Top-level bindings, in upvalue index order.
    pub bindings: Vec<(JsStr, crate::module::BindingSource)>,
    pub exports: Vec<(JsStr, crate::module::ExportSource)>,
    pub requests: Vec<JsStr>,
}

/// What one level of the tree costs to walk, for the targets where the stack
/// pointer cannot be read usefully. Measured at around 460 bytes; rounded up.
const LEVEL_BYTES: usize = 512;

pub struct Compiler {
    /// Where the stack stood when compiling began, and how far below that the
    /// compiler may go. It walks the syntax tree by recursion, so a tree that
    /// parsed on a generous stack can still be too deep to compile on a
    /// smaller one -- which has to be an error rather than a crash.
    stack_base: usize,
    stack_headroom: usize,
    /// Levels of the tree currently open.
    depth: usize,
    stack: Vec<FunctionState>,
    strict: bool,
    /// Set while compiling the body of an `eval`, whose lexical declarations
    /// are scoped to it however they would be scoped in a script.
    in_eval: bool,
    /// Lexical bindings of the function an `eval` was called from, which its
    /// `var`s collide with instead of shadowing.
    eval_lexicals: HashSet<usize>,
    /// Top-level bindings of the module being compiled, if any. A module's
    /// bindings are upvalues rather than frame slots, so that linking can
    /// substitute an exporter's cell for an import and make the binding live.
    module_bindings: Vec<(JsStr, crate::module::BindingSource)>,
    module_index: HashMap<usize, SlotIndex>,
    module_exports: Vec<(JsStr, crate::module::ExportSource)>,
    module_requests: Vec<JsStr>,
    in_module: bool,
    /// Names the compiler synthesises -- `*default*`, a rest parameter's
    /// placeholder -- interned locally so that two uses of the same name are
    /// the same allocation and therefore the same binding.
    synthetic: HashMap<&'static str, JsStr>,
    /// Shared with the parser, so a name the compiler builds compares equal to
    /// one the source spelled.
    intern: crate::lexer::Interner,
    /// Source offset of the construct being compiled, recorded with each
    /// instruction so a stack trace can name the exact position.
    current_offset: u32,
    /// The source text, retained so that a stack trace can turn an offset back
    /// into a line and column.
    source: Option<JsStr>,
    /// The name the source was loaded under, which stack traces report.
    filename: Option<JsStr>,
    /// Names declared as global lexical bindings by this compilation, so that
    /// their initialisation uses `InitGlobalLexical` rather than assignment.
    global_lexicals: HashSet<usize>,
    /// True when the source contains a direct `eval`, which forces every
    /// binding into a box: the evaluated code may read or write any of them.
    has_direct_eval: bool,
    pub(crate) vm_mode: crate::context::VmMode,
    /// True while compiling code evaluated by a direct `eval` inside a
    /// function, where a `var` belongs to the calling frame.
    eval_in_function: bool,
    /// Set while compiling code a direct `eval` in a parameter initialiser is
    /// running. Such code declares into the parameter scope, which is separate
    /// from the function body's, so a name the caller already has is still a
    /// fresh binding here.
    eval_in_parameters: bool,
    /// Names the caller's variable environment already holds, which a `var` in
    /// evaluated code reuses instead of creating a binding of its own.
    eval_var_env: HashSet<usize>,
}

/// A key for a module binding in a nested function's upvalue map, kept apart
/// from ordinary name keys by the high bit.
fn module_upvalue_key(index: SlotIndex) -> usize {
    (index as usize) | (1usize << (usize::BITS - 1))
}

/// Names a declaration statement introduces.
fn declaration_names(stmt: &Stmt, out: &mut Vec<JsStr>) {
    match &stmt.kind {
        StmtKind::Var { decls, .. } => {
            for d in decls {
                pattern_binding_names(&d.pattern, out);
            }
        }
        StmtKind::Function(f) => {
            if let Some(n) = &f.name {
                out.push(n.clone());
            }
        }
        StmtKind::Class(c) => {
            if let Some(n) = &c.name {
                out.push(n.clone());
            }
        }
        _ => {}
    }
}

/// Identity of an interned name, used as a scope-map key.
#[inline]
fn name_key(s: &JsStr) -> usize {
    Ptr::as_ptr(s) as *const u8 as usize
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Compiler {
    /// Build a compiler sharing `intern` with the parser that produced the AST.
    pub fn with_interner(intern: crate::lexer::Interner) -> Compiler {
        let mut c = Compiler::new();
        c.intern = intern;
        c
    }

    /// How much host stack the compiler may use before the tree counts as too
    /// deeply nested. The engine passes its own budget; the default matches.
    pub fn set_stack_headroom(&mut self, bytes: usize) {
        self.stack_headroom = bytes;
    }

    /// Refuse a tree that nests more deeply than the stack can walk.
    ///
    /// Counted as well as measured, because on WebAssembly the addresses of
    /// locals live in a shadow stack that most frames never touch, so the
    /// stack pointer barely moves while the real call stack grows.
    fn check_nesting(&self, span: Span) -> CompileResult<()> {
        let sp = crate::context::approximate_stack_pointer();
        let too_deep = self.depth > (self.stack_headroom / LEVEL_BYTES).max(8);
        if too_deep || self.stack_base.saturating_sub(sp) > self.stack_headroom {
            let mut e = self.error::<()>("too much nesting", span).unwrap_err();
            e.message = "maximum call stack size exceeded".into();
            e.over_stack = true;
            return Err(e);
        }
        Ok(())
    }

    /// Retain the source text, so compiled code can report positions.
    pub fn set_source(&mut self, source: JsStr) {
        self.source = Some(source);
    }

    /// Name the file being compiled, which its stack frames report.
    pub fn set_filename(&mut self, filename: JsStr) {
        self.filename = Some(filename);
    }

    pub fn new() -> Compiler {
        Compiler {
            stack_base: crate::context::approximate_stack_pointer(),
            stack_headroom: crate::context::DEFAULT_STACK_HEADROOM,
            depth: 0,
            stack: Vec::new(),
            strict: false,
            global_lexicals: HashSet::new(),
            in_eval: false,
            eval_lexicals: HashSet::new(),
            module_bindings: Vec::new(),
            module_index: HashMap::new(),
            module_exports: Vec::new(),
            module_requests: Vec::new(),
            in_module: false,
            synthetic: HashMap::new(),
            intern: crate::lexer::Interner::new(),
            current_offset: 0,
            source: None,
            filename: None,
            has_direct_eval: false,
            vm_mode: crate::context::VmMode::default(),
            eval_in_function: false,
            eval_in_parameters: false,
            eval_var_env: HashSet::new(),
        }
    }

    /// Note that the source contains a direct `eval`, so every binding has to
    /// be boxed for the evaluated code to reach it.
    pub fn set_has_direct_eval(&mut self, yes: bool) {
        self.has_direct_eval = yes;
    }

    /// Compile a program that runs inside an enclosing scope.
    ///
    /// `outer` names the bindings the caller will supply cells for, in order;
    /// references to them become upvalues whose capture slots are those very
    /// indices, so the caller can build the upvalue vector directly.
    pub fn compile_eval_program(
        &mut self,
        program: &Program,
        outer: &[(JsStr, BindingRole)],
        scope: EnclosingCode,
    ) -> CompileResult<FunctionBytecode> {
        let EnclosingCode {
            strict,
            own_use_strict,
            in_with,
            in_function,
            in_parameters,
            ref lexicals,
            ..
        } = scope;
        self.eval_lexicals = lexicals.iter().map(name_key).collect();
        // Strict code evaluated by `eval` gets a variable environment of its
        // own, so its `var`s do not leak into the caller.
        let own_vars = strict || program.strict;
        self.in_eval = true;
        self.eval_in_function = in_function && !own_vars;
        self.eval_in_parameters = in_parameters;
        // A synthetic enclosing function holds the caller's bindings. Its own
        // code is never emitted; only its scope matters.
        self.strict = strict;
        self.push_function(
            FunctionKind::Normal,
            FunctionShape {
                is_strict: strict,
                own_use_strict,
                ..FunctionShape::default()
            },
            HashSet::new(),
        );
        self.eval_var_env = outer
            .iter()
            .filter(|(_, role)| *role == BindingRole::VarEnv)
            .map(|(name, _)| name_key(name))
            .collect();
        for (i, (name, role)) in outer.iter().enumerate() {
            let binding = Binding {
                storage: Storage::Boxed(i as SlotIndex),
                kind: match role {
                    BindingRole::Const => BindingKind::Const,
                    BindingRole::SelfName => BindingKind::SelfName,
                    BindingRole::Mutable | BindingRole::VarEnv => BindingKind::Var,
                },
            };
            let scope = self.f().scopes.last_mut().expect("the synthetic scope");
            scope.names.insert(name_key(name), binding);
            scope.order.push(name.clone());
        }
        self.f().num_boxes = outer.len() as u32;

        let body = self.compile_program_in_with(
            program,
            in_with || (in_function && !own_vars),
            !own_vars,
            scope.allows_new_target,
            scope.in_initializer,
        )?;
        self.stack.pop();
        Ok(body)
    }

    /// Compile a whole program into a function that, when called, runs it.
    pub fn compile_program(&mut self, program: &Program) -> CompileResult<FunctionBytecode> {
        self.compile_program_in_with(program, false, true, false, false)
    }

    /// Compile source handed to an indirect `eval`.
    ///
    /// Sloppy code's `var`s become properties of the global object, as a
    /// script's do, but its lexical declarations belong to the evaluation and
    /// go out with it; strict code keeps both to itself.
    pub fn compile_indirect_eval(&mut self, program: &Program) -> CompileResult<FunctionBytecode> {
        self.in_eval = true;
        self.compile_program_in_with(program, false, !program.strict, false, false)
    }

    /// Compile a program that may sit inside an enclosing `with` body.
    ///
    /// `global_vars` says whether a `var` here becomes a property of a variable
    /// environment -- true for a script and a sloppy `eval`, false for strict
    /// evaluated code, whose declarations stay local.
    fn compile_program_in_with(
        &mut self,
        program: &Program,
        in_with: bool,
        global_vars: bool,
        allows_new_target: bool,
        in_initializer: bool,
    ) -> CompileResult<FunctionBytecode> {
        self.strict = program.strict || self.strict;
        let strict = self.strict;
        let captured = collect_captured_names(&program.body);
        self.push_function(
            FunctionKind::Normal,
            FunctionShape {
                is_strict: strict,
                own_use_strict: program.own_use_strict,
                is_global_scope: global_vars,
                ..FunctionShape::default()
            },
            captured,
        );
        self.f().allows_new_target = allows_new_target;
        self.f().in_initializer = in_initializer;
        // Code evaluated inside a `with` body resolves names through the scope
        // objects first, just as the surrounding code does.
        self.f().in_with = in_with;

        // Reserve the completion slot first, so it is not confused with a
        // parameter slot, and seed it with `undefined` for a program whose last
        // statement is not an expression.
        let completion = self.f().num_locals as SlotIndex;
        self.f().num_locals += 1;
        self.f().completion_slot = Some(completion);
        self.emit(Instr::Undefined, 0);
        self.emit(Instr::SetLocal(completion), 0);

        self.hoist_declarations(&program.body, true)?;
        self.compile_body(&program.body, 0)?;
        self.emit(Instr::GetLocal(completion), 0);
        self.emit(Instr::Return, 0);
        // Upstream names every program body `<eval>`, which is what a stack
        // trace shows for the outermost frame.
        let name = self.intern_name("<eval>");
        self.pop_function(Some(name), 0, None, 0)
    }

    /// Compile a module body, collecting its import and export tables.
    pub fn compile_module(&mut self, program: &Program) -> CompileResult<CompiledModule> {
        self.strict = true;
        self.in_module = true;

        // Every top-level binding is assigned an upvalue index up front, so a
        // function declared before its import is still able to refer to it.
        self.collect_module_bindings(&program.body)?;

        // A module whose top level awaits is itself asynchronous, so its body is
        // compiled as an async function and evaluating it yields a promise.
        let kind = if has_top_level_await(&program.body) {
            FunctionKind::Async
        } else {
            FunctionKind::Normal
        };
        let captured = collect_captured_names(&program.body);
        self.push_function(
            kind,
            FunctionShape {
                is_strict: true,
                own_use_strict: true,
                ..FunctionShape::default()
            },
            captured,
        );

        // Hoisted function declarations, which a module evaluates before any
        // statement runs.
        for stmt in &program.body {
            // `export default function () {}` binds the default export; a named
            // one binds its own name as well.
            let (inner, is_default) = match &stmt.kind {
                StmtKind::Function(_) => (Some(stmt), false),
                StmtKind::Export(ExportDecl::Declaration(inner)) => (
                    matches!(inner.kind, StmtKind::Function(_)).then_some(&**inner),
                    false,
                ),
                StmtKind::Export(ExportDecl::Default(inner)) => (
                    matches!(inner.kind, StmtKind::Function(_)).then_some(&**inner),
                    true,
                ),
                _ => (None, false),
            };
            let Some(stmt) = inner else { continue };
            let StmtKind::Function(f) = &stmt.kind else {
                continue;
            };
            self.compile_function_value(f, stmt.span, false)?;
            match (&f.name, is_default) {
                (Some(name), false) => self.emit_module_store(name, stmt.span.line),
                (Some(name), true) => {
                    // Bound under both its own name and the default export.
                    self.emit(Instr::Dup, stmt.span.line);
                    self.emit_module_store(name, stmt.span.line);
                    let d = self.intern_name("*default*");
                    self.emit_module_store(&d, stmt.span.line);
                }
                (None, _) => {
                    let d = self.intern_name("*default*");
                    self.emit_module_store(&d, stmt.span.line);
                }
            }
        }

        for stmt in &program.body {
            self.compile_module_stmt(stmt)?;
        }
        self.emit(Instr::ReturnUndefined, 0);

        let name = self.intern_name("<eval>");
        let body = self.pop_function(Some(name), 0, None, 0)?;
        Ok(CompiledModule {
            body,
            bindings: core::mem::take(&mut self.module_bindings),
            exports: core::mem::take(&mut self.module_exports),
            requests: core::mem::take(&mut self.module_requests),
        })
    }

    /// Assign an upvalue index to every top-level binding and record where it
    /// comes from.
    fn collect_module_bindings(&mut self, body: &[Stmt]) -> CompileResult<()> {
        for stmt in body {
            match &stmt.kind {
                StmtKind::Import(decl) => {
                    let decorated = self.decorate(&decl.source, &decl.attributes);
                    let decl = &crate::ast::ImportDecl {
                        specifiers: decl.specifiers.clone(),
                        source: decorated,
                        attributes: Vec::new(),
                    };
                    self.note_request(&decl.source);
                    for spec in &decl.specifiers {
                        let (local, source) = match spec {
                            ImportSpecifier::Default(local) => (
                                local.clone(),
                                crate::module::BindingSource::Import {
                                    specifier: decl.source.clone(),
                                    name: self.intern_name("default"),
                                },
                            ),
                            ImportSpecifier::Namespace(local) => (
                                local.clone(),
                                crate::module::BindingSource::Namespace {
                                    specifier: decl.source.clone(),
                                },
                            ),
                            ImportSpecifier::Named { imported, local } => (
                                local.clone(),
                                crate::module::BindingSource::Import {
                                    specifier: decl.source.clone(),
                                    name: imported.clone(),
                                },
                            ),
                        };
                        self.add_module_binding(local, source);
                    }
                }
                StmtKind::Export(decl) => self.collect_export(decl, stmt)?,
                StmtKind::Var { decls, .. } => {
                    for d in decls {
                        let mut names = Vec::new();
                        pattern_binding_names(&d.pattern, &mut names);
                        for n in names {
                            self.add_module_binding(n, crate::module::BindingSource::Local);
                        }
                    }
                }
                StmtKind::Function(f) => {
                    if let Some(n) = &f.name {
                        self.add_module_binding(n.clone(), crate::module::BindingSource::Local);
                    }
                }
                StmtKind::Class(c) => {
                    if let Some(n) = &c.name {
                        self.add_module_binding(n.clone(), crate::module::BindingSource::Local);
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn collect_export(&mut self, decl: &ExportDecl, stmt: &Stmt) -> CompileResult<()> {
        match decl {
            ExportDecl::Declaration(inner) => {
                // The declaration itself introduces the bindings, and each is
                // exported under its own name.
                self.collect_module_bindings(core::slice::from_ref(&**inner))?;
                let mut names = Vec::new();
                declaration_names(inner, &mut names);
                for n in names {
                    let idx = self.module_binding_index(&n);
                    self.module_exports
                        .push((n, crate::module::ExportSource::Local(idx)));
                }
            }
            ExportDecl::Default(inner) => {
                let name = self.intern_name("*default*");
                self.add_module_binding(name.clone(), crate::module::BindingSource::Local);
                let idx = self.module_binding_index(&name);
                let exported = self.intern_name("default");
                self.module_exports
                    .push((exported, crate::module::ExportSource::Local(idx)));
                // A named declaration is also bound under its own name.
                let mut names = Vec::new();
                declaration_names(inner, &mut names);
                for n in names {
                    self.add_module_binding(n, crate::module::BindingSource::Local);
                }
            }
            ExportDecl::Named {
                specifiers,
                source,
                attributes,
            } => match source.as_ref().map(|s| self.decorate(s, attributes)) {
                Some(specifier) => {
                    let specifier = &specifier;
                    self.note_request(specifier);
                    for spec in specifiers {
                        self.module_exports.push((
                            spec.exported.clone(),
                            crate::module::ExportSource::Indirect {
                                specifier: specifier.clone(),
                                name: spec.local.clone(),
                            },
                        ));
                    }
                }
                None => {
                    for spec in specifiers {
                        let idx = self.module_binding_index(&spec.local);
                        self.module_exports.push((
                            spec.exported.clone(),
                            crate::module::ExportSource::Local(idx),
                        ));
                    }
                }
            },
            ExportDecl::All {
                alias,
                source,
                attributes,
            } => {
                let source = &self.decorate(source, attributes);
                self.note_request(source);
                match alias {
                    Some(name) => self.module_exports.push((
                        name.clone(),
                        crate::module::ExportSource::Star {
                            specifier: source.clone(),
                        },
                    )),
                    None => {
                        // An anonymous star export has no name of its own; the
                        // empty key marks it for the namespace walk.
                        let key = self.intern_name("");
                        self.module_exports.push((
                            key,
                            crate::module::ExportSource::Star {
                                specifier: source.clone(),
                            },
                        ));
                    }
                }
            }
        }
        let _ = stmt;
        Ok(())
    }

    /// Fold a module's import attributes into its specifier.
    ///
    /// Module identity is keyed by the pair, so the same file imported as JSON
    /// and as text is two modules; a single key keeps the registry and every
    /// binding source in step without threading attributes through all of them.
    fn decorate(&mut self, specifier: &JsStr, attributes: &[(JsStr, JsStr)]) -> JsStr {
        let type_attr = attributes
            .iter()
            .find(|(k, _)| k.eq_str("type"))
            .map(|(_, v)| v.to_string_lossy());
        match type_attr {
            Some(t) => self.intern.intern(&format!(
                "{}{}{t}",
                specifier.to_string_lossy(),
                crate::module::ATTRIBUTE_SEPARATOR
            )),
            None => specifier.clone(),
        }
    }

    fn note_request(&mut self, specifier: &JsStr) {
        if !self.module_requests.iter().any(|r| r.equals(specifier)) {
            self.module_requests.push(specifier.clone());
        }
    }

    fn add_module_binding(&mut self, name: JsStr, source: crate::module::BindingSource) {
        let key = name_key(&name);
        if self.module_index.contains_key(&key) {
            return;
        }
        let idx = self.module_bindings.len() as SlotIndex;
        self.module_index.insert(key, idx);
        self.module_bindings.push((name, source));
    }

    fn module_binding_index(&mut self, name: &JsStr) -> SlotIndex {
        let key = name_key(name);
        match self.module_index.get(&key) {
            Some(i) => *i,
            None => {
                self.add_module_binding(name.clone(), crate::module::BindingSource::Local);
                self.module_index[&key]
            }
        }
    }

    /// Emit a statement of a module body, unwrapping the export wrappers.
    fn compile_module_stmt(&mut self, stmt: &Stmt) -> CompileResult<()> {
        match &stmt.kind {
            // Imports are resolved at link time and emit nothing.
            StmtKind::Import(_) => Ok(()),
            StmtKind::Function(_) => Ok(()),
            StmtKind::Export(decl) => match decl {
                ExportDecl::Declaration(inner) => self.compile_module_stmt(inner),
                ExportDecl::Default(inner) => {
                    let name = self.intern_name("*default*");
                    match &inner.kind {
                        StmtKind::Expr(e) => {
                            self.compile_expr(e)?;
                            self.emit_module_store(&name, stmt.span.line);
                        }
                        StmtKind::Function(f) => {
                            // Already emitted by the hoisting pass; bind the
                            // default name to the same function.
                            if let Some(n) = &f.name {
                                self.emit_load(n, stmt.span.line);
                                self.emit_module_store(&name, stmt.span.line);
                            }
                        }
                        StmtKind::Class(c) => {
                            self.compile_class(c, stmt.span)?;
                            self.emit(Instr::Dup, stmt.span.line);
                            self.emit_module_store(&name, stmt.span.line);
                            match &c.name {
                                Some(n) => self.emit_module_store(n, stmt.span.line),
                                None => self.emit(Instr::Pop, stmt.span.line),
                            }
                        }
                        _ => return self.error("invalid default export", stmt.span),
                    }
                    Ok(())
                }
                // A re-export emits nothing; linking does the work.
                ExportDecl::Named {
                    source: Some(_), ..
                }
                | ExportDecl::All { .. } => Ok(()),
                ExportDecl::Named { .. } => Ok(()),
            },
            _ => self.compile_stmt(stmt),
        }
    }

    /// Store the top of the stack into a module binding.
    fn emit_module_store(&mut self, name: &JsStr, line: u32) {
        let idx = self.module_binding_index(name);
        self.emit(Instr::SetUpvalue(idx), line);
    }

    // ---- function state ----------------------------------------------------

    fn push_function(
        &mut self,
        kind: FunctionKind,
        shape: FunctionShape,
        captured_names: HashSet<usize>,
    ) {
        let FunctionShape {
            is_strict,
            own_use_strict,
            is_arrow,
            is_method,
            is_global_scope,
        } = shape;
        let inherited_directive = self.stack.last().map(|f| f.own_use_strict).unwrap_or(false);
        let outer_with = self.stack.last().is_some_and(|f| f.in_with || f.outer_with);
        self.stack.push(FunctionState {
            builder: CodeBuilder::new(),
            scopes: vec![Scope::default()],
            num_locals: 0,
            num_boxes: 0,
            hoisted_vars: Vec::new(),
            captures: Vec::new(),
            upvalue_map: HashMap::new(),
            children: Vec::new(),
            captured_names,
            kind,
            is_strict,
            // Strictness written as a directive propagates inwards; a module's
            // implicit strictness does not.
            own_use_strict: own_use_strict || inherited_directive,
            is_arrow,
            is_method,
            is_derived_constructor: false,
            allows_new_target: false,
            in_initializer: false,
            super_initializer: None,
            uses_arguments: false,
            pending: Vec::new(),
            finally_stack: Vec::new(),
            breakables: Vec::new(),
            pending_labels: Vec::new(),
            is_global_scope,
            in_with: false,
            outer_with,
            eval_scopes: Vec::new(),
            in_parameters: false,
            params_have_expressions: false,
            box_params: false,
            mapped_args: Vec::new(),
            completion_slot: None,
        });
    }

    fn pop_function(
        &mut self,
        name: Option<JsStr>,
        length: u32,
        source: Option<JsStr>,
        line: u32,
    ) -> CompileResult<FunctionBytecode> {
        self.pop_function_spanned(name, length, source, line, None)
    }

    fn pop_function_spanned(
        &mut self,
        name: Option<JsStr>,
        length: u32,
        source: Option<JsStr>,
        line: u32,
        source_range: Option<(u32, u32)>,
    ) -> CompileResult<FunctionBytecode> {
        let mut f = self.stack.pop().expect("a function is being compiled");
        // Labels never cross a function or eval boundary. Do not let an
        // unresolved jump sentinel reach bytecode optimization.
        if let Some(jump) = f.pending.first() {
            return self.error(
                if jump.is_continue {
                    "invalid continue target"
                } else {
                    "invalid break target"
                },
                jump.span,
            );
        }
        crate::bytecode::optimize(
            &mut f.builder.code,
            &mut f.builder.lines,
            &mut f.builder.offsets,
        );
        let constants = f.builder.constants;
        let keys = FunctionBytecode::index_keys(&constants);
        Ok(FunctionBytecode {
            name,
            register_spans: self.vm_mode != crate::context::VmMode::Stack
                && !self.has_direct_eval
                && !f.outer_with
                && !f.in_with,
            register_code: if self.has_direct_eval || f.in_with || f.outer_with {
                Default::default()
            } else {
                crate::vm::registers::Compiled::new(&f.builder.code, self.vm_mode)
            },
            number_loops: crate::vm::counting::Loop::lower(&f.builder.code),
            numeric_stores: crate::vm::registers::Plan::lower(&f.builder.code),
            code: f.builder.code,
            lines: f.builder.lines,
            offsets: f.builder.offsets,
            constants,
            keys,
            length,
            num_locals: f.num_locals,
            num_boxes: f.num_boxes,
            hoisted_vars: f.hoisted_vars.into_boxed_slice(),
            captures: f.captures,
            children: f.children,
            kind: f.kind,
            is_strict: f.is_strict,
            own_use_strict: f.own_use_strict,
            is_arrow: f.is_arrow,
            is_method: f.is_method,
            is_derived_constructor: f.is_derived_constructor,
            uses_arguments: f.uses_arguments,
            mapped_args: f.mapped_args,
            has_direct_eval: self.has_direct_eval,
            eval_scopes: f.eval_scopes,
            // Every function shares the program's source text, so a position
            // recorded against it resolves without copying the text per
            // function.
            is_global_scope: f.is_global_scope,
            source: source.or_else(|| self.source.clone()),
            filename: self.filename.clone(),
            source_range,
            line,
        })
    }

    #[inline]
    fn f(&mut self) -> &mut FunctionState {
        self.stack.last_mut().expect("a function is being compiled")
    }

    #[inline]
    fn emit(&mut self, instr: Instr, line: u32) {
        let offset = self.current_offset;
        self.f().builder.emit(instr, line, offset);
    }

    fn emit_jump(&mut self, make: fn(Label) -> Instr, line: u32) -> crate::bytecode::Patch {
        let offset = self.current_offset;
        self.f().builder.emit_jump(make, line, offset)
    }

    fn constant(&mut self, v: Value) -> ConstIndex {
        self.f().builder.constant(v)
    }

    fn string_const(&mut self, s: &JsStr) -> ConstIndex {
        self.f().builder.string_constant(s.clone())
    }

    fn error<T>(&self, message: impl Into<String>, span: Span) -> CompileResult<T> {
        Err(SyntaxError {
            message: message.into(),
            line: span.line,
            column: 0,
            offset: span.start as usize,
            over_stack: false,
        })
    }

    // ---- scopes and bindings ----------------------------------------------

    fn push_scope(&mut self, is_block: bool) {
        // `is_block` is accepted for symmetry with the call sites; `var`
        // hoisting does not consult it because `collect_var_declarations`
        // already walks past block boundaries.
        let _ = is_block;
        self.f().scopes.push(Scope {
            names: HashMap::new(),
            order: Vec::new(),
            boxed_slots: Vec::new(),
            catch_params: Vec::new(),
        });
    }

    fn pop_scope(&mut self) {
        self.f().scopes.pop();
    }

    /// Declare a binding in the innermost scope, choosing boxed storage when a
    /// nested function refers to the name.
    fn declare(&mut self, name: &JsStr, kind: BindingKind) -> Binding {
        let key = name_key(name);
        // A direct `eval` can reach every binding in scope, so with one present
        // they all have to live in cells the evaluated code can be handed.
        let boxed = self.has_direct_eval
            || self.f().captured_names.contains(&key)
            || (kind == BindingKind::Param && self.f().box_params);
        let storage = if boxed {
            let slot = self.f().num_boxes as SlotIndex;
            self.f().num_boxes += 1;
            self.f()
                .scopes
                .last_mut()
                .expect("at least one scope")
                .boxed_slots
                .push(slot);
            Storage::Boxed(slot)
        } else {
            let slot = self.f().num_locals as SlotIndex;
            self.f().num_locals += 1;
            Storage::Local(slot)
        };
        if kind == BindingKind::Var {
            let slot = match storage {
                Storage::Local(i) => (false, i),
                Storage::Boxed(i) => (true, i),
                Storage::Upvalue(_) => unreachable!(),
            };
            self.f().hoisted_vars.push(slot);
        }
        let binding = Binding { storage, kind };
        // A `var` redeclaring an existing binding keeps the original slot, which
        // is why an existing entry is not overwritten for `Var`.
        let scope = self.f().scopes.last_mut().expect("at least one scope");
        if kind == BindingKind::Var {
            if let Some(existing) = scope.names.get(&key) {
                // A named function expression is outside the variable
                // environment. A body var shadows it, even without an
                // initializer. Parameter defaults retain their original cell.
                if existing.kind != BindingKind::SelfName {
                    return *existing;
                }
                scope.names.insert(key, binding);
                return binding;
            }
        }
        scope.names.insert(key, binding);
        scope.order.push(name.clone());
        binding
    }

    /// Declare a binding that is always heap-allocated.
    ///
    /// Used for a class's private names, which every method of the class
    /// captures and which the identifier-based capture scan therefore never
    /// sees: a method refers to them through `this.#x`, not by name.
    fn declare_boxed(&mut self, name: &JsStr, kind: BindingKind) -> Binding {
        let slot = self.f().num_boxes as SlotIndex;
        self.f().num_boxes += 1;
        self.f()
            .scopes
            .last_mut()
            .expect("at least one scope")
            .boxed_slots
            .push(slot);
        let binding = Binding {
            storage: Storage::Boxed(slot),
            kind,
        };
        let scope = self.f().scopes.last_mut().expect("at least one scope");
        scope.names.insert(name_key(name), binding);
        scope.order.push(name.clone());
        binding
    }

    /// Find a binding in the current function's scopes.
    fn lookup_local(&self, name: &JsStr) -> Option<Binding> {
        let key = name_key(name);
        let f = self.stack.last()?;
        for scope in f.scopes.iter().rev() {
            if let Some(b) = scope.names.get(&key) {
                return Some(*b);
            }
        }
        None
    }

    /// Find a binding in an enclosing function, threading an upvalue through
    /// every intervening function so each has a capture descriptor for it.
    fn lookup_upvalue(&mut self, name: &JsStr) -> Option<Binding> {
        let key = name_key(name);
        self.resolve_upvalue(self.stack.len() - 1, key)
            .map(|(slot, kind)| Binding {
                storage: Storage::Upvalue(slot),
                kind,
            })
    }

    /// Recursively thread a capture from the function at `level` outwards.
    fn resolve_upvalue(&mut self, level: usize, key: usize) -> Option<(SlotIndex, BindingKind)> {
        if level == 0 {
            return None;
        }
        // Already captured here?
        if let Some(&slot) = self.stack[level].upvalue_map.get(&key) {
            // The kind is recorded by the original declaration; look it up
            // again so that assignment to a captured `const` is still rejected.
            let kind = self
                .find_binding_kind(level - 1, key)
                .unwrap_or(BindingKind::Var);
            return Some((slot, kind));
        }

        let parent = level - 1;
        // Is it a binding of the immediately enclosing function?
        let mut found: Option<(Storage, BindingKind)> = None;
        for scope in self.stack[parent].scopes.iter().rev() {
            if let Some(b) = scope.names.get(&key) {
                found = Some((b.storage, b.kind));
                break;
            }
        }

        let capture = match found {
            Some((Storage::Boxed(slot), kind)) => (Capture::Local(slot), kind),
            Some((Storage::Local(_), _)) => {
                // The pre-scan should have boxed anything a nested function
                // mentions, so an unboxed hit here means the analysis and the
                // lookup disagree.
                debug_assert!(false, "a captured binding was not boxed");
                return None;
            }
            Some((Storage::Upvalue(slot), kind)) => (Capture::Upvalue(slot), kind),
            None => {
                // Keep going outwards.
                let (outer_slot, kind) = self.resolve_upvalue(parent, key)?;
                (Capture::Upvalue(outer_slot), kind)
            }
        };

        let slot = self.stack[level].captures.len() as SlotIndex;
        self.stack[level].captures.push(capture.0);
        self.stack[level].upvalue_map.insert(key, slot);
        Some((slot, capture.1))
    }

    fn find_binding_kind(&self, level: usize, key: usize) -> Option<BindingKind> {
        for scope in self.stack[level].scopes.iter().rev() {
            if let Some(b) = scope.names.get(&key) {
                return Some(b.kind);
            }
        }
        if level == 0 {
            return None;
        }
        self.find_binding_kind(level - 1, key)
    }

    /// Resolve a name to a binding, or `None` for a global.
    fn resolve(&mut self, name: &JsStr) -> Option<Binding> {
        if let Some(b) = self.lookup_local(name) {
            return Some(b);
        }
        if let Some(b) = self.lookup_upvalue(name) {
            return Some(b);
        }
        // A module's top-level bindings are upvalues of its body, threaded
        // outwards through any nested function that mentions them.
        if self.in_module {
            if let Some(&index) = self.module_index.get(&name_key(name)) {
                return Some(self.thread_module_binding(index));
            }
        }
        None
    }

    /// Give every function between the module body and the current one an
    /// upvalue for the module binding at `index`.
    fn thread_module_binding(&mut self, index: SlotIndex) -> Binding {
        let mut slot = index;
        // Level 0 is the module body, where the index is the upvalue index
        // directly; each nested function forwards it.
        for level in 1..self.stack.len() {
            let key = module_upvalue_key(index);
            if let Some(&existing) = self.stack[level].upvalue_map.get(&key) {
                slot = existing;
                continue;
            }
            let next = self.stack[level].captures.len() as SlotIndex;
            self.stack[level]
                .captures
                .push(crate::bytecode::Capture::Upvalue(slot));
            self.stack[level].upvalue_map.insert(key, next);
            slot = next;
        }
        Binding {
            storage: Storage::Upvalue(slot),
            kind: BindingKind::Var,
        }
    }

    // ---- reading and writing bindings --------------------------------------

    fn emit_load(&mut self, name: &JsStr, line: u32) {
        // Inside a `with` body the scope object comes first, even ahead of a
        // binding of the same name, so the lexical load is the fallback.
        // A `with` object shadows even a binding of the same name. The scope
        // object a direct `eval` writes into shadows only what lies further
        // out: a binding of this very function wins over it.
        if self.f().in_with || self.shadowed_by_eval_scope(name) {
            if let Some(b) = self.resolve(name) {
                let idx = self.string_const(name);
                self.emit(Instr::HasWithBinding(idx), line);
                self.emit(Instr::Dup, line);
                let to_local = self.emit_jump(Instr::JumpIfFalse, line);
                self.emit(Instr::GetResolvedWith(idx), line);
                let to_end = self.emit_jump(Instr::Jump, line);
                self.f().builder.patch(to_local);
                self.emit(Instr::Pop, line);
                let instr = match (b.storage, b.kind.has_tdz()) {
                    (Storage::Local(i), false) => Instr::GetLocal(i),
                    (Storage::Local(i), true) => Instr::GetLocalChecked(i),
                    (Storage::Boxed(i), false) => Instr::GetBox(i),
                    (Storage::Boxed(i), true) => Instr::GetBoxChecked(i),
                    (Storage::Upvalue(i), false) => Instr::GetUpvalue(i),
                    (Storage::Upvalue(i), true) => Instr::GetUpvalueChecked(i),
                };
                self.emit(instr, line);
                self.f().builder.patch(to_end);
                return;
            }
        }
        self.emit_lexical_read(name, line, self.in_dynamic_scope());
    }

    fn emit_lexical_read(&mut self, name: &JsStr, line: u32, dynamic: bool) {
        match self.resolve(name) {
            Some(b) => {
                let instr = match (b.storage, b.kind.has_tdz()) {
                    (Storage::Local(i), false) => Instr::GetLocal(i),
                    (Storage::Local(i), true) => Instr::GetLocalChecked(i),
                    (Storage::Boxed(i), false) => Instr::GetBox(i),
                    (Storage::Boxed(i), true) => Instr::GetBoxChecked(i),
                    (Storage::Upvalue(i), false) => Instr::GetUpvalue(i),
                    (Storage::Upvalue(i), true) => Instr::GetUpvalueChecked(i),
                };
                self.emit(instr, line);
            }
            None => {
                let idx = self.string_const(name);
                if dynamic {
                    self.emit(Instr::GetWithBinding(idx), line);
                } else {
                    self.emit(Instr::GetGlobal(idx), line);
                }
            }
        }
    }

    /// Emit a store, consuming the value on the stack.
    fn emit_store(&mut self, name: &JsStr, line: u32, span: Span) -> CompileResult<()> {
        if self.f().in_with || self.shadowed_by_eval_scope(name) {
            if let Some(b) = self.resolve(name) {
                if b.kind != BindingKind::SelfName && !b.kind.is_immutable() {
                    let idx = self.string_const(name);
                    self.emit(Instr::HasWithBinding(idx), line);
                    let to_local = self.emit_jump(Instr::JumpIfFalse, line);
                    self.emit(Instr::SetWithBinding(idx), line);
                    let to_end = self.emit_jump(Instr::Jump, line);
                    self.f().builder.patch(to_local);
                    let instr = match b.storage {
                        Storage::Local(i) => Instr::SetLocal(i),
                        Storage::Boxed(i) => Instr::SetBox(i),
                        Storage::Upvalue(i) if b.kind.has_tdz() => Instr::SetUpvalueChecked(i),
                        Storage::Upvalue(i) => Instr::SetUpvalue(i),
                    };
                    self.emit(instr, line);
                    self.f().builder.patch(to_end);
                    return Ok(());
                }
            }
        }
        self.emit_lexical_write(name, line, span, self.in_dynamic_scope())
    }

    fn emit_lexical_write(
        &mut self,
        name: &JsStr,
        line: u32,
        span: Span,
        dynamic: bool,
    ) -> CompileResult<()> {
        match self.resolve(name) {
            Some(b) => {
                if b.kind == BindingKind::SelfName {
                    // Assigning to a function expression's own name fails
                    // silently in sloppy mode and throws in strict mode; either
                    // way the binding does not change.
                    if self.f().is_strict {
                        let idx = self.string_const(name);
                        self.emit(Instr::ThrowConstAssign(idx), line);
                    } else {
                        self.emit(Instr::Pop, line);
                    }
                    return Ok(());
                }
                if b.kind.is_immutable() {
                    // Assigning to a `const` is a runtime TypeError, not an
                    // early error: the assignment may never be reached.
                    let _ = span;
                    let idx = self.string_const(name);
                    self.emit(Instr::ThrowConstAssign(idx), line);
                    return Ok(());
                }
                let instr = match b.storage {
                    Storage::Local(i) => Instr::SetLocal(i),
                    Storage::Boxed(i) => Instr::SetBox(i),
                    Storage::Upvalue(i) if b.kind.has_tdz() => Instr::SetUpvalueChecked(i),
                    Storage::Upvalue(i) => Instr::SetUpvalue(i),
                };
                self.emit(instr, line);
            }
            None => {
                let idx = self.string_const(name);
                if dynamic {
                    self.emit(Instr::SetWithBinding(idx), line);
                } else {
                    self.emit(Instr::SetGlobal(idx), line);
                }
            }
        }
        Ok(())
    }

    /// Emit the initialising store of a lexical binding, which leaves the dead
    /// zone even for a `const`.
    fn emit_init(&mut self, name: &JsStr, line: u32) {
        match self.resolve(name) {
            Some(b) => {
                let instr = match b.storage {
                    Storage::Local(i) => Instr::InitLocal(i),
                    Storage::Boxed(i) => Instr::InitBox(i),
                    // An upvalue is never the target of an initialisation, since
                    // a declaration always happens in its own function.
                    Storage::Upvalue(i) => Instr::SetUpvalue(i),
                };
                self.emit(instr, line);
            }
            None => {
                let idx = self.string_const(name);
                // Initialising a global lexical is allowed even for a `const`,
                // so it does not go through the assignment path.
                if self.global_lexicals.contains(&name_key(name)) {
                    self.emit(Instr::InitGlobalLexical(idx), line);
                } else if self.in_dynamic_scope() {
                    // A function declared by a sloppy direct `eval` binds into
                    // the scope object that `eval` created, which is where a
                    // later read of the name will look. Storing it globally
                    // instead would leave the nearer binding undefined.
                    self.emit(Instr::SetWithBinding(idx), line);
                } else {
                    self.emit(Instr::SetGlobal(idx), line);
                }
            }
        }
    }

    /// True at the top level of a script, where declarations are global.
    /// Whether a name could be shadowed by a binding a direct `eval` added.
    ///
    /// Only a binding of an enclosing function can be: one declared here is
    /// nearer than the scope object the evaluated code writes into.
    fn shadowed_by_eval_scope(&mut self, name: &JsStr) -> bool {
        if !self.has_direct_eval {
            if !self.f().outer_with {
                return false;
            }
            // A captured binding can lie outside a with block in the parent.
            // Do not look through a nearer parameter or a nearer closure local.
            let key = name_key(name);
            for parent in self.stack.iter().rev().skip(1) {
                if parent.in_with {
                    break;
                }
                if parent
                    .scopes
                    .iter()
                    .any(|scope| scope.names.contains_key(&key))
                {
                    return false;
                }
            }
        }
        matches!(
            self.resolve(name).map(|b| b.storage),
            Some(Storage::Upvalue(_))
        )
    }

    /// Whether names have to be looked up through the frame's scope chain
    /// rather than straight in the global object: inside a `with`, and in any
    /// function a direct `eval` can add bindings to.
    fn in_dynamic_scope(&self) -> bool {
        self.has_direct_eval || self.stack.last().is_some_and(|f| f.in_with || f.outer_with)
    }

    fn at_global_top(&self) -> bool {
        match self.stack.last() {
            Some(f) => f.is_global_scope && f.scopes.len() == 1,
            None => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Capture analysis
// ---------------------------------------------------------------------------

/// Every identifier mentioned inside a nested function of `body`.
///
/// Over-approximates: shadowing inside the nested function is ignored, so a name
/// may be reported that the nested function actually rebinds. That only causes
/// unnecessary boxing.
fn collect_captured_names(body: &[Stmt]) -> HashSet<usize> {
    let mut out = HashSet::new();
    for s in body {
        scan_stmt(s, &mut out, false);
    }
    out
}

/// Walk a statement. `inside` is true once the walk has entered a nested
/// function, at which point every identifier is recorded.
fn scan_stmt(s: &Stmt, out: &mut HashSet<usize>, inside: bool) {
    match &s.kind {
        StmtKind::Expr(e) | StmtKind::Throw(e) => scan_expr(e, out, inside),
        StmtKind::Block(b) => b.iter().for_each(|s| scan_stmt(s, out, inside)),
        StmtKind::Empty
        | StmtKind::Debugger
        | StmtKind::DisposeScope { .. }
        | StmtKind::Break(_)
        | StmtKind::Continue(_) => {}
        StmtKind::With { object, body } => {
            scan_expr(object, out, inside);
            scan_stmt(body, out, inside);
        }
        StmtKind::Return(e) => {
            if let Some(e) = e {
                scan_expr(e, out, inside);
            }
        }
        StmtKind::Labeled { body, .. } => scan_stmt(body, out, inside),
        StmtKind::If {
            test,
            consequent,
            alternate,
        } => {
            scan_expr(test, out, inside);
            scan_stmt(consequent, out, inside);
            if let Some(a) = alternate {
                scan_stmt(a, out, inside);
            }
        }
        StmtKind::Switch { disc, cases } => {
            scan_expr(disc, out, inside);
            for c in cases {
                if let Some(t) = &c.test {
                    scan_expr(t, out, inside);
                }
                c.body.iter().for_each(|s| scan_stmt(s, out, inside));
            }
        }
        StmtKind::Try {
            block,
            handler,
            finalizer,
        } => {
            block.iter().for_each(|s| scan_stmt(s, out, inside));
            if let Some(h) = handler {
                if inside {
                    if let Some(p) = &h.param {
                        scan_pattern(p, out, inside);
                    }
                }
                h.body.iter().for_each(|s| scan_stmt(s, out, inside));
            }
            if let Some(f) = finalizer {
                f.iter().for_each(|s| scan_stmt(s, out, inside));
            }
        }
        StmtKind::While { test, body } => {
            scan_expr(test, out, inside);
            scan_stmt(body, out, inside);
        }
        StmtKind::DoWhile { body, test } => {
            scan_stmt(body, out, inside);
            scan_expr(test, out, inside);
        }
        StmtKind::For {
            init,
            test,
            update,
            body,
        } => {
            match init.as_deref() {
                Some(ForInit::Expr(e)) => scan_expr(e, out, inside),
                Some(ForInit::Var { decls, .. }) => {
                    for d in decls {
                        if inside {
                            scan_pattern(&d.pattern, out, inside);
                        }
                        if let Some(i) = &d.init {
                            scan_expr(i, out, inside);
                        }
                    }
                }
                None => {}
            }
            if let Some(t) = test {
                scan_expr(t, out, inside);
            }
            if let Some(u) = update {
                scan_expr(u, out, inside);
            }
            scan_stmt(body, out, inside);
        }
        StmtKind::ForIn { left, right, body }
        | StmtKind::ForOf {
            left, right, body, ..
        } => {
            match &**left {
                ForTarget::Declaration { pattern, .. } => {
                    if inside {
                        scan_pattern(pattern, out, inside);
                    }
                }
                ForTarget::Target(t) => scan_assign_target(t, out, inside),
            }
            scan_expr(right, out, inside);
            scan_stmt(body, out, inside);
        }
        StmtKind::Var { decls, .. } => {
            for d in decls {
                if inside {
                    scan_pattern(&d.pattern, out, inside);
                }
                if let Some(i) = &d.init {
                    scan_expr(i, out, inside);
                }
            }
        }
        StmtKind::Function(f) => scan_function(f, out),
        StmtKind::Class(c) => scan_class(c, out, inside),
        StmtKind::Import(_) => {}
        StmtKind::Export(e) => match e {
            ExportDecl::Default(s) | ExportDecl::Declaration(s) => scan_stmt(s, out, inside),
            _ => {}
        },
    }
}

/// Record every identifier in a nested function's body and parameters.
fn scan_function(f: &Function, out: &mut HashSet<usize>) {
    // Reuse the parent's set without losing any entry already contributed
    // by siblings. A default expression can mention a later parameter.
    let mut cleanup = [None; 8];
    let mut overflow = Vec::new();
    for (i, p) in f.params.iter().enumerate() {
        if let Pattern::Ident(name) = &p.pattern {
            let key = name_key(name);
            if !out.contains(&key) {
                if let Some(entry) = cleanup.get_mut(i) {
                    *entry = Some(key)
                } else {
                    overflow.push(key)
                }
            }
        }
    }
    for p in &f.params {
        scan_pattern(&p.pattern, out, true);
    }
    match &f.body {
        FunctionBody::Block(b) => b.iter().for_each(|s| scan_stmt(s, out, true)),
        FunctionBody::Expr(e) => scan_expr(e, out, true),
    }
    for key in cleanup.into_iter().flatten().chain(overflow) {
        out.remove(&key);
    }
}

fn scan_class(c: &Class, out: &mut HashSet<usize>, inside: bool) {
    if let Some(s) = &c.super_class {
        scan_expr(s, out, inside);
    }
    for m in &c.members {
        match m {
            ClassMember::Method { key, value, .. } => {
                scan_property_key(key, out, inside);
                scan_function(value, out);
            }
            ClassMember::Field { key, value, .. } => {
                // Keys execute in the enclosing scope, but both kinds of
                // initialiser run inside a separate function.
                scan_property_key(key, out, inside);
                if let Some(v) = value {
                    scan_expr(v, out, true);
                }
            }
            ClassMember::StaticBlock(b) => b.iter().for_each(|s| scan_stmt(s, out, true)),
        }
    }
}

fn scan_property_key(k: &PropertyKey, out: &mut HashSet<usize>, inside: bool) {
    if let PropertyKey::Computed(e) = k {
        scan_expr(e, out, inside);
    }
}

fn scan_pattern(p: &Pattern, out: &mut HashSet<usize>, inside: bool) {
    match p {
        Pattern::Ident(n) => {
            if inside {
                out.insert(name_key(n));
            }
        }
        Pattern::Member(e) => scan_expr(e, out, inside),
        Pattern::Array { elements, rest } => {
            for e in elements.iter().flatten() {
                scan_pattern(e, out, inside);
            }
            if let Some(r) = rest {
                scan_pattern(r, out, inside);
            }
        }
        Pattern::Object { properties, rest } => {
            for p in properties {
                scan_property_key(&p.key, out, inside);
                scan_pattern(&p.value, out, inside);
            }
            if let Some(r) = rest {
                scan_pattern(r, out, inside);
            }
        }
        Pattern::Default { pattern, default } => {
            scan_pattern(pattern, out, inside);
            scan_expr(default, out, inside);
        }
    }
}

fn scan_assign_target(t: &AssignTarget, out: &mut HashSet<usize>, inside: bool) {
    match t {
        AssignTarget::Simple(e) => scan_expr(e, out, inside),
        AssignTarget::Pattern(p) => scan_pattern(p, out, inside),
    }
}

fn scan_expr(e: &Expr, out: &mut HashSet<usize>, inside: bool) {
    match &e.kind {
        ExprKind::Ident(n) => {
            if inside {
                out.insert(name_key(n));
            }
        }
        ExprKind::Null
        | ExprKind::Bool(_)
        | ExprKind::Number(_)
        | ExprKind::BigInt(_)
        | ExprKind::String(_)
        | ExprKind::Regexp { .. }
        | ExprKind::This
        | ExprKind::PrivateName(_)
        | ExprKind::MetaProperty(_) => {}
        ExprKind::Array(els) => {
            for el in els {
                match el {
                    ArrayElement::Hole => {}
                    ArrayElement::Item(e) | ArrayElement::Spread(e) => scan_expr(e, out, inside),
                }
            }
        }
        ExprKind::Object(props) => {
            for p in props {
                match p {
                    PropertyDef::Spread(e) => scan_expr(e, out, inside),
                    PropertyDef::Property { key, value, .. } => {
                        scan_property_key(key, out, inside);
                        scan_expr(value, out, inside);
                    }
                }
            }
        }
        ExprKind::Template { exprs, .. } => exprs.iter().for_each(|e| scan_expr(e, out, inside)),
        ExprKind::TaggedTemplate { tag, exprs, .. } => {
            scan_expr(tag, out, inside);
            exprs.iter().for_each(|e| scan_expr(e, out, inside));
        }
        ExprKind::Function(f) | ExprKind::Arrow(f) => scan_function(f, out),
        ExprKind::Class(c) => scan_class(c, out, inside),
        ExprKind::Unary { arg, .. } | ExprKind::Update { arg, .. } => scan_expr(arg, out, inside),
        ExprKind::Binary { left, right, .. } | ExprKind::Logical { left, right, .. } => {
            scan_expr(left, out, inside);
            scan_expr(right, out, inside);
        }
        ExprKind::Assign { target, value, .. } => {
            scan_assign_target(target, out, inside);
            scan_expr(value, out, inside);
        }
        ExprKind::Conditional {
            test,
            consequent,
            alternate,
        } => {
            scan_expr(test, out, inside);
            scan_expr(consequent, out, inside);
            scan_expr(alternate, out, inside);
        }
        ExprKind::Sequence(items) => items.iter().for_each(|e| scan_expr(e, out, inside)),
        ExprKind::Member {
            object, property, ..
        } => {
            scan_expr(object, out, inside);
            if let MemberKey::Computed(e) = property {
                scan_expr(e, out, inside);
            }
        }
        ExprKind::Call { callee, args, .. } => {
            scan_expr(callee, out, inside);
            args.iter().for_each(|a| scan_expr(&a.expr, out, inside));
        }
        ExprKind::New { callee, args } => {
            scan_expr(callee, out, inside);
            args.iter().for_each(|a| scan_expr(&a.expr, out, inside));
        }
        ExprKind::OptionalChain(e) | ExprKind::Await(e) => scan_expr(e, out, inside),
        ExprKind::ClassFieldKey(_) | ExprKind::ClassFieldCall(_) => {}
        ExprKind::DefinePrivateField { value, .. } => scan_expr(value, out, inside),
        ExprKind::SuperMember { property } => {
            if let MemberKey::Computed(e) = property {
                scan_expr(e, out, inside);
            }
        }
        ExprKind::SuperCall(args) => args.iter().for_each(|a| scan_expr(&a.expr, out, inside)),
        ExprKind::Yield { arg, .. } => {
            if let Some(a) = arg {
                scan_expr(a, out, inside);
            }
        }
        ExprKind::ImportCall { specifier, options } => {
            scan_expr(specifier, out, inside);
            if let Some(o) = options {
                scan_expr(o, out, inside);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

impl Compiler {
    /// Create the bindings a scope introduces before any of its code runs.
    ///
    /// `var` and function declarations hoist to the function (or global) scope;
    /// `let`, `const` and class declarations are created here but left in their
    /// dead zone until their declaration is reached.
    /// Create a hoisted `var` of a function body.
    ///
    /// Where the parameter list contains an expression the body has a variable
    /// environment of its own, so a `var` that repeats a parameter name is a
    /// new binding seeded from it: assigning to it afterwards is invisible to a
    /// closure the parameter list made.
    fn declare_body_var(&mut self, name: &JsStr) -> Binding {
        let key = name_key(name);
        let existing = self
            .f()
            .scopes
            .last()
            .and_then(|s| s.names.get(&key))
            .copied();
        if existing.is_some_and(|b| b.kind == BindingKind::SelfName) {
            let fresh = self.declare(name, BindingKind::Var);
            self.emit(Instr::Undefined, 0);
            self.emit_init(name, 0);
            return fresh;
        }
        let param = existing.filter(|b| b.kind == BindingKind::Param);
        let Some(param) = param.filter(|_| self.f().params_have_expressions) else {
            return self.declare(name, BindingKind::Var);
        };
        self.f()
            .scopes
            .last_mut()
            .expect("the parameter scope")
            .names
            .remove(&key);
        let fresh = self.declare(name, BindingKind::Var);
        self.emit_storage_load(param.storage, 0);
        self.emit_storage_store(fresh.storage, 0);
        fresh
    }

    fn emit_storage_load(&mut self, storage: Storage, line: u32) {
        let instr = match storage {
            Storage::Local(i) => Instr::GetLocal(i),
            Storage::Boxed(i) => Instr::GetBox(i),
            Storage::Upvalue(i) => Instr::GetUpvalue(i),
        };
        self.emit(instr, line);
    }

    fn emit_storage_store(&mut self, storage: Storage, line: u32) {
        let instr = match storage {
            Storage::Local(i) => Instr::SetLocal(i),
            Storage::Boxed(i) => Instr::SetBox(i),
            Storage::Upvalue(i) => Instr::SetUpvalue(i),
        };
        self.emit(instr, line);
    }

    /// Create a hoisted `var` in the variable environment this code belongs
    /// to: the global object for a script, or the scope object a direct `eval`
    /// inside a function is given.
    fn define_hoisted_var(&mut self, name: &JsStr, line: u32) -> CompileResult<()> {
        let key = name_key(name);
        // A `var` reaching a lexical binding of the caller redeclares it, which
        // it may not do; one further out it merely shadows.
        if self.eval_lexicals.contains(&key) {
            return self.error(
                REDEF_LEXICAL,
                Span {
                    line,
                    ..Span::default()
                },
            );
        }
        if !self.eval_in_function {
            let idx = self.string_const(name);
            self.emit(Instr::DefineGlobalVar(idx), line);
            return Ok(());
        }
        // A `var` the caller already has is that same binding, not a new one in
        // the scope object: creating it here would shadow the caller's and
        // swallow the write.
        if self.eval_in_parameters || !self.eval_var_env.contains(&key) {
            let idx = self.string_const(name);
            self.emit(Instr::DefineEvalVar(idx), line);
            // Anything else of that name the caller has is a binding of some
            // other scope, which this declaration shadows: dropping it from the
            // synthetic scope sends references to the new one.
            if let Some(outer) = self.stack.first_mut() {
                for scope in &mut outer.scopes {
                    scope.names.remove(&key);
                }
            }
        }
        Ok(())
    }

    /// Report the early errors a scope's declarations carry: a name may be
    /// declared lexically only once, and a `var` may not reach out through a
    /// block to a name a lexical declaration here has taken.
    fn check_redeclarations(&mut self, body: &[Stmt], function_scope: bool) -> CompileResult<()> {
        // Inside a block a function declaration is lexical; at the top of a
        // function body or a script it is a `var`, where repeating one is fine.
        let mut lexical: Vec<(JsStr, Span, bool)> = Vec::new();
        let mut functions: Vec<JsStr> = Vec::new();
        for stmt in body {
            match &stmt.kind {
                StmtKind::Var { kind, decls } if kind.is_lexical() => {
                    for d in decls {
                        let mut names = Vec::new();
                        pattern_binding_names(&d.pattern, &mut names);
                        lexical.extend(names.into_iter().map(|n| (n, stmt.span, false)));
                    }
                }
                StmtKind::Class(c) => {
                    if let Some(n) = &c.name {
                        lexical.push((n.clone(), stmt.span, false));
                    }
                }
                StmtKind::Function(f) => {
                    if let Some(n) = &f.name {
                        if function_scope {
                            functions.push(n.clone());
                        } else {
                            lexical.push((n.clone(), stmt.span, true));
                        }
                    }
                }
                _ => {}
            }
        }
        if lexical.is_empty() {
            return Ok(());
        }

        let strict = self.f().is_strict;
        for (i, (name, span, from_function)) in lexical.iter().enumerate() {
            let key = name_key(name);
            // Annex B.3.4 lets sloppy code repeat a function declaration in a
            // block; every other pair of lexical declarations is an error.
            let repeated = lexical[..i].iter().any(|(other, _, other_function)| {
                name_key(other) == key && !(*from_function && *other_function && !strict)
            });
            if repeated {
                return self.error(REDEF_LEXICAL, *span);
            }
            // A parameter, or a `catch` parameter, shares the scope the body's
            // lexical declarations go into.
            match self.f().scopes.last().and_then(|s| s.names.get(&key)) {
                Some(b) if b.kind == BindingKind::Param => {
                    return self.error("invalid redefinition of parameter name", *span);
                }
                Some(b) if b.kind.has_tdz() => return self.error(REDEF_LEXICAL, *span),
                _ => {}
            }
        }

        // A `var` in this scope collides with a lexical declaration here, and
        // so does one in a block below, which hoists out to the same place.
        let mut here = functions;
        for stmt in body {
            if matches!(&stmt.kind, StmtKind::Var { kind, .. } if !kind.is_lexical()) {
                collect_var_declarations(stmt, &mut here);
            }
        }
        let mut nested = Vec::new();
        for stmt in body {
            collect_var_declarations(stmt, &mut nested);
        }
        for (name, message) in here.iter().map(|n| (n, REDEF_LEXICAL)).chain(
            nested
                .iter()
                .map(|n| (n, "invalid redefinition of a variable")),
        ) {
            let key = name_key(name);
            if let Some((_, span, _)) = lexical.iter().find(|(n, _, _)| name_key(n) == key) {
                return self.error(message, *span);
            }
        }
        Ok(())
    }

    fn hoist_declarations(&mut self, body: &[Stmt], function_scope: bool) -> CompileResult<()> {
        // At the top level of a script, declarations belong to the global
        // environment rather than to the frame: a `var` becomes a property of
        // the global object and a `let` a binding in the global declarative
        // record. Anything nested -- a block, a function body -- uses frame
        // slots as usual.
        // Inside a module the top level is the module's own scope, not the
        // global object's.
        self.check_redeclarations(body, function_scope)?;
        let first_box = self.f().num_boxes;

        let global_top = self.at_global_top() && !self.in_module;
        // A `let` or a `class` in an `eval` belongs to the evaluated code and
        // goes out with it -- `eval("let x = 1")` leaves no `x` behind, even
        // at the top level, where a `var` would.
        let global_lexical = global_top && !self.in_eval;

        // Lexical declarations of this block.
        for stmt in body {
            match &stmt.kind {
                StmtKind::Var { kind, decls } if kind.is_lexical() => {
                    let bk = match kind {
                        VarKind::Const => BindingKind::Const,
                        _ => BindingKind::Let,
                    };
                    for d in decls {
                        if global_lexical {
                            let mut names = Vec::new();
                            pattern_binding_names(&d.pattern, &mut names);
                            for n in names {
                                self.global_lexicals.insert(name_key(&n));
                                let idx = self.string_const(&n);
                                self.emit(
                                    Instr::DefineGlobalLexical {
                                        name: idx,
                                        writable: bk != BindingKind::Const,
                                    },
                                    stmt.span.line,
                                );
                            }
                        } else {
                            self.declare_pattern(&d.pattern, bk)?;
                        }
                    }
                }
                StmtKind::Class(c) => {
                    if let Some(n) = &c.name {
                        if global_lexical {
                            self.global_lexicals.insert(name_key(n));
                            let idx = self.string_const(n);
                            self.emit(
                                Instr::DefineGlobalLexical {
                                    name: idx,
                                    writable: true,
                                },
                                stmt.span.line,
                            );
                        } else {
                            self.declare(n, BindingKind::Let);
                        }
                    }
                }
                _ => {}
            }
        }

        // `var` and function declarations, which hoist through blocks.
        if function_scope {
            let mut vars = Vec::new();
            for stmt in body {
                collect_var_declarations(stmt, &mut vars);
            }
            // Annex B.3.3: in sloppy code a function declared inside a block
            // also gets a `var` of the same name in the enclosing function,
            // assigned when the declaration is reached. A name already taken by
            // a lexical binding here keeps its own meaning instead.
            if !self.f().is_strict {
                let mut nested = Vec::new();
                for stmt in body {
                    if matches!(stmt.kind, StmtKind::Function(_)) {
                        continue;
                    }
                    collect_block_functions(stmt, &mut nested);
                }
                for name in nested {
                    let lexical = self
                        .lookup_local(&name)
                        .is_some_and(|b| b.kind != BindingKind::Var);
                    if !lexical && !self.global_lexicals.contains(&name_key(&name)) {
                        vars.push(name);
                    }
                }
            }
            for name in vars {
                if global_top {
                    self.define_hoisted_var(&name, 0)?;
                } else {
                    self.declare_body_var(&name);
                }
            }
        }

        // Function declarations are initialised immediately, not lazily, so a
        // call before the textual declaration works.
        // Every declaration is bound before any of them is compiled, so that
        // one function body can refer to a sibling declared after it.
        // In a block, the enclosing function's `var` of the same name -- the
        // one Annex B.3.3 created -- has to be found before the block's own
        // binding shadows it.
        let annex_b = !function_scope && !global_top && !self.f().is_strict;
        let mut declared = Vec::new();
        for stmt in body {
            if let StmtKind::Function(f) = &stmt.kind {
                let name = f.name.clone().expect("a declaration is named");
                let outer = if annex_b {
                    match self.lookup_local(&name) {
                        Some(b) if b.kind == BindingKind::Var => Some(Some(b.storage)),
                        Some(_) => None,
                        // Not a frame binding: a script's blocks hoist into the
                        // global object instead.
                        None if self.f().is_global_scope => Some(None),
                        None => None,
                    }
                } else {
                    None
                };
                if global_top {
                    // The binding has to exist before it is initialised: strict
                    // code may not create a global by assignment.
                    self.define_hoisted_var(&name, stmt.span.line)?;
                } else {
                    self.declare(&name, BindingKind::Var);
                }
                declared.push((f, stmt.span, name, outer));
            }
        }
        // Hoisted functions must capture this entry's cells, even when
        // their lexical declarations are initialized later in the block.
        if !function_scope {
            self.refresh_block_cells(first_box, body.first().map_or(0, |stmt| stmt.span.line));
        }
        for (f, span, name, outer) in declared {
            self.compile_function_value(f, span, false)?;
            if let Some(outer) = outer {
                self.emit(Instr::Dup, span.line);
                match outer {
                    Some(Storage::Local(i)) => self.emit(Instr::SetLocal(i), span.line),
                    Some(Storage::Boxed(i)) => self.emit(Instr::SetBox(i), span.line),
                    Some(Storage::Upvalue(i)) => self.emit(Instr::SetUpvalue(i), span.line),
                    None => {
                        let idx = self.string_const(&name);
                        if self.in_dynamic_scope() {
                            self.emit(Instr::SetWithBinding(idx), span.line);
                        } else {
                            self.emit(Instr::SetGlobal(idx), span.line);
                        }
                    }
                }
            }
            self.emit_init(&name, span.line);
        }
        Ok(())
    }

    /// Declare every name a binding pattern introduces.
    fn declare_pattern(&mut self, p: &Pattern, kind: BindingKind) -> CompileResult<()> {
        match p {
            Pattern::Ident(n) => {
                self.declare(n, kind);
            }
            Pattern::Member(_) => {}
            Pattern::Array { elements, rest } => {
                for e in elements.iter().flatten() {
                    self.declare_pattern(e, kind)?;
                }
                if let Some(r) = rest {
                    self.declare_pattern(r, kind)?;
                }
            }
            Pattern::Object { properties, rest } => {
                for prop in properties {
                    self.declare_pattern(&prop.value, kind)?;
                }
                if let Some(r) = rest {
                    self.declare_pattern(r, kind)?;
                }
            }
            Pattern::Default { pattern, .. } => self.declare_pattern(pattern, kind)?,
        }
        Ok(())
    }

    fn compile_stmt(&mut self, stmt: &Stmt) -> CompileResult<()> {
        self.depth += 1;
        let r = self
            .check_nesting(stmt.span)
            .and_then(|()| self.compile_stmt_nested(stmt));
        self.depth -= 1;
        r
    }

    fn compile_stmt_nested(&mut self, stmt: &Stmt) -> CompileResult<()> {
        let line = stmt.span.line;
        self.current_offset = stmt.span.start;
        // Iteration statements own a fresh completion value, including if
        // their body never runs. A naked block instead preserves Empty.
        if let Some(slot) = self.f().completion_slot {
            if matches!(
                &stmt.kind,
                StmtKind::While { .. }
                    | StmtKind::DoWhile { .. }
                    | StmtKind::For { .. }
                    | StmtKind::ForIn { .. }
                    | StmtKind::ForOf { .. }
                    | StmtKind::Switch { .. }
                    | StmtKind::Try { .. }
                    | StmtKind::With { .. }
                    | StmtKind::If { .. }
            ) {
                self.emit(Instr::Undefined, line);
                self.emit(Instr::SetLocal(slot), line);
            }
        }
        match &stmt.kind {
            StmtKind::Empty | StmtKind::Debugger => Ok(()),

            StmtKind::Expr(e) => {
                self.compile_expr(e)?;
                match self.f().completion_slot {
                    Some(slot) => self.emit(Instr::SetLocal(slot), line),
                    None => self.emit(Instr::Pop, line),
                }
                Ok(())
            }

            StmtKind::Block(body) => {
                self.push_scope(true);
                self.hoist_declarations(body, false)?;
                self.compile_body(body, line)?;
                self.pop_scope();
                Ok(())
            }

            StmtKind::DisposeScope { is_async } => {
                self.emit_dispose_loop(*is_async, line);
                Ok(())
            }

            StmtKind::Var { kind, decls } => self.compile_var(*kind, decls, line),

            // Already emitted by the hoisting pass.
            StmtKind::Function(_) => Ok(()),

            StmtKind::Return(arg) => {
                // The operand is evaluated before the `finally` blocks run, and
                // its value survives them on the operand stack.
                match arg {
                    Some(e) => self.compile_expr(e)?,
                    None => self.emit(Instr::Undefined, line),
                }
                // Return follows the live handler chain at run time. This
                // also unwinds iterators interleaved with explicit finally
                // blocks, in their original nesting order.
                self.emit(Instr::Return, line);
                Ok(())
            }

            StmtKind::Throw(e) => {
                self.compile_expr(e)?;
                self.emit(Instr::Throw, line);
                Ok(())
            }

            StmtKind::If {
                test,
                consequent,
                alternate,
            } => {
                self.compile_expr(test)?;
                let to_else = self.emit_jump(Instr::JumpIfFalse, line);
                self.compile_stmt(consequent)?;
                match alternate {
                    Some(alt) => {
                        let to_end = self.emit_jump(Instr::Jump, line);
                        self.f().builder.patch(to_else);
                        self.compile_stmt(alt)?;
                        self.f().builder.patch(to_end);
                    }
                    None => self.f().builder.patch(to_else),
                }
                Ok(())
            }

            StmtKind::While { test, body } => {
                let labels = core::mem::take(&mut self.f().pending_labels);
                let mark = self.f().pending.len();
                self.push_breakable(labels.clone(), true);
                let top = self.f().builder.here();
                self.compile_expr(test)?;
                let exit = self.emit_jump(Instr::JumpIfFalse, line);
                self.compile_stmt(body)?;
                self.emit(Instr::Jump(top), line);
                self.f().builder.patch(exit);
                self.pop_breakable();
                self.resolve_loop_jumps(mark, top, &labels);
                Ok(())
            }

            StmtKind::DoWhile { body, test } => {
                let labels = core::mem::take(&mut self.f().pending_labels);
                let mark = self.f().pending.len();
                self.push_breakable(labels.clone(), true);
                let top = self.f().builder.here();
                self.compile_stmt(body)?;
                let continue_target = self.f().builder.here();
                self.compile_expr(test)?;
                let exit = self.emit_jump(Instr::JumpIfFalse, line);
                self.emit(Instr::Jump(top), line);
                self.f().builder.patch(exit);
                self.pop_breakable();
                self.resolve_loop_jumps(mark, continue_target, &labels);
                Ok(())
            }

            StmtKind::For {
                init,
                test,
                update,
                body,
            } => self.compile_for(
                init.as_deref(),
                test.as_deref(),
                update.as_deref(),
                body,
                line,
            ),

            StmtKind::ForIn { left, right, body } => {
                self.compile_for_in_of(left, right, body, false, line)
            }

            StmtKind::ForOf {
                left,
                right,
                body,
                is_await,
            } => self.compile_for_in_of_awaiting(left, right, body, true, *is_await, line),

            StmtKind::Break(label) => {
                // Leaving a protected region runs its `finally` first.
                if let Some(depth) = self.target_finally_depth(label, false) {
                    self.emit_finally_copies(depth)?;
                }
                let patch = self.emit_jump(Instr::Jump, line);
                self.f().pending.push(PendingJump {
                    span: stmt.span,
                    patch,
                    label: label.clone(),
                    is_continue: false,
                });
                Ok(())
            }

            StmtKind::Continue(label) => {
                if let Some(depth) = self.target_finally_depth(label, true) {
                    self.emit_finally_copies(depth)?;
                }
                let patch = self.emit_jump(Instr::Jump, line);
                self.f().pending.push(PendingJump {
                    span: stmt.span,
                    patch,
                    label: label.clone(),
                    is_continue: true,
                });
                Ok(())
            }

            StmtKind::Labeled { label, body } => {
                let mark = self.f().pending.len();
                // Only labels applied directly to an iteration statement
                // belong to it. A loop inside a labelled block must not
                // consume the block's break target.
                let mut target = body.as_ref();
                while let StmtKind::Labeled { body: next, .. } = &target.kind {
                    target = next.as_ref();
                }
                let is_loop = matches!(
                    target.kind,
                    StmtKind::While { .. }
                        | StmtKind::DoWhile { .. }
                        | StmtKind::For { .. }
                        | StmtKind::ForIn { .. }
                        | StmtKind::ForOf { .. }
                );
                if is_loop {
                    self.f().pending_labels.push(label.clone());
                } else {
                    self.push_breakable(vec![label.clone()], false);
                }
                self.compile_stmt(body)?;
                if !is_loop {
                    self.pop_breakable();
                    // A label on a non-loop statement only supports `break`,
                    // which lands after the statement.
                    let end = self.f().builder.here();
                    let mut remaining = Vec::new();
                    for p in self.f().pending.split_off(mark) {
                        if !p.is_continue && p.label.as_ref().is_some_and(|l| l.equals(label)) {
                            self.f().builder.patch_to(p.patch, end);
                        } else {
                            remaining.push(p);
                        }
                    }
                    self.f().pending.extend(remaining);
                }
                Ok(())
            }

            StmtKind::Switch { disc, cases } => self.compile_switch(disc, cases, line),

            StmtKind::Try {
                block,
                handler,
                finalizer,
            } => self.compile_try(block, handler.as_deref(), finalizer, line),

            StmtKind::Class(c) => {
                self.compile_class(c, stmt.span)?;
                if let Some(name) = &c.name {
                    self.emit_init(name, line);
                } else {
                    self.emit(Instr::Pop, line);
                }
                Ok(())
            }

            StmtKind::With { object, body } => {
                self.compile_expr(object)?;
                self.emit(Instr::PushWithScope, line);
                // Inside the body, an unresolved name consults the scope object
                // before the global one.
                let outer = self.f().in_with;
                self.f().in_with = true;
                let r = self.compile_stmt(body);
                self.f().in_with = outer;
                self.emit(Instr::PopWithScope, line);
                r
            }

            StmtKind::Import(_) | StmtKind::Export(_) => {
                self.error("import and export are only valid in a module", stmt.span)
            }
        }
    }

    /// Whether a statement list declares any resource that must be disposed.
    fn using_kind(body: &[Stmt]) -> Option<bool> {
        let mut found = None;
        for s in body {
            if let StmtKind::Var { kind, .. } = &s.kind {
                match kind {
                    VarKind::Using => found = Some(found.unwrap_or(false)),
                    // One `await using` makes the whole scope an asynchronous
                    // one, so every disposer in it is awaited.
                    VarKind::AwaitUsing => return Some(true),
                    _ => {}
                }
            }
        }
        found
    }

    /// Compile a statement list, giving it a disposal scope if it needs one.
    fn compile_body(&mut self, body: &[Stmt], line: u32) -> CompileResult<()> {
        let Some(is_async) = Self::using_kind(body) else {
            for s in body {
                self.compile_stmt(s)?;
            }
            return Ok(());
        };

        // The disposers run on every exit path, which is exactly what the
        // `finally` machinery already arranges.
        self.emit(Instr::DisposeEnter, line);
        let finalizer = vec![Stmt {
            span: crate::ast::Span {
                start: 0,
                end: 0,
                line,
            },
            kind: StmtKind::DisposeScope { is_async },
        }];
        let finally_patch = self.emit_jump(Instr::PushFinally, line);
        self.f()
            .finally_stack
            .push(ExitAction::Statements(finalizer));
        for s in body {
            self.compile_stmt(s)?;
        }
        self.f().finally_stack.pop();

        self.emit(Instr::PopCatch, line);
        let to_normal = self.emit_jump(Instr::Jump, line);
        self.f().builder.patch(finally_patch);
        self.emit_dispose_loop(is_async, line);
        self.emit(Instr::FinallyEnd, line);
        self.f().builder.patch(to_normal);
        self.emit_dispose_loop(is_async, line);
        Ok(())
    }

    /// Close the iterator whose handle is on top of the stack.
    fn emit_iter_close(&mut self, is_await: bool, line: u32) {
        if is_await {
            // The close is itself awaited, so a `return` that yields a promise
            // settles before the loop is left.
            self.emit(Instr::IterCloseAwait, line);
            self.emit(Instr::Await, line);
            self.emit(Instr::Pop, line);
        } else {
            self.emit(Instr::IterClose, line);
        }
    }

    /// Run every disposer of the innermost scope, innermost first.
    fn emit_dispose_loop(&mut self, is_async: bool, line: u32) {
        if !is_async {
            // A synchronous scope disposes in one step, which is what lets the
            // errors chain.
            self.emit(Instr::DisposeExit, line);
            return;
        }
        let top = self.f().builder.here();
        let done = self.emit_jump(Instr::DisposeNext, line);
        if is_async {
            self.emit(Instr::Await, line);
        }
        self.emit(Instr::Pop, line);
        let back = self.emit_jump(Instr::Jump, line);
        self.f().builder.patch_to(back, top);
        self.f().builder.patch(done);
    }

    fn compile_var(
        &mut self,
        kind: VarKind,
        decls: &[VarDeclarator],
        line: u32,
    ) -> CompileResult<()> {
        for d in decls {
            match &d.init {
                Some(init) => {
                    let name = match &d.pattern {
                        Pattern::Ident(name) => Some(name),
                        _ => None,
                    };
                    self.compile_named_value(init, name, line)?;
                    // A resource is validated and registered as it is bound, so
                    // that a missing `Symbol.dispose` is caught before the rest
                    // of the block runs.
                    match kind {
                        VarKind::Using => self.emit(Instr::DisposeAdd(false), line),
                        VarKind::AwaitUsing => self.emit(Instr::DisposeAdd(true), line),
                        _ => {}
                    }
                    self.bind_pattern(&d.pattern, kind.is_lexical(), line)?;
                }
                None => {
                    if kind.is_lexical() {
                        // `let x;` initialises to `undefined`, leaving the dead
                        // zone; `var x;` without an initialiser leaves any
                        // existing value alone.
                        self.emit(Instr::Undefined, line);
                        self.bind_pattern(&d.pattern, true, line)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Store the value on the stack into a binding pattern, consuming it.
    // A destructuring reference is evaluated between ToPropertyKey
    // (for the source) and Get / IteratorStep. The target's own key
    // is coerced only by PutValue, after any default initializer.
    fn early_target<'a>(
        &mut self,
        p: &'a Pattern,
        initialising: bool,
    ) -> Option<(Expr, Option<&'a Expr>)> {
        if initialising {
            return None;
        }
        let (inner, default) = match p {
            Pattern::Default { pattern, default } => (pattern.as_ref(), Some(default.as_ref())),
            _ => (p, None),
        };
        let t = match inner {
            Pattern::Member(e) => (*e).clone(),
            Pattern::Ident(name) if self.dynamic_reference(name) => Expr {
                span: Span::default(),
                kind: ExprKind::Ident(name.clone()),
            },
            _ => return None,
        };
        (self.ref_width(&t) > 0).then_some((t, default))
    }
    // Both element and rest targets evaluate the reference before
    // advancing. Restore the handle below the reference before storing.
    fn bind_iterator_reference(
        &mut self,
        t: &Expr,
        default: Option<&Expr>,
        rest: bool,
        line: u32,
    ) -> CompileResult<()> {
        self.compile_ref(t)?;
        let w = self.ref_width(t);
        if w == 1 {
            self.emit(Instr::Swap, line)
        } else {
            self.emit(Instr::Rot3, line);
            self.emit(Instr::Rot3, line);
        }
        if rest {
            self.emit(Instr::IterRest, line);
        } else {
            let empty = self.emit_jump(Instr::IterNext, line);
            let ready = self.emit_jump(Instr::Jump, line);
            self.f().builder.patch(empty);
            self.emit(Instr::Undefined, line);
            self.f().builder.patch(ready);
        }
        self.emit(Instr::Swap, line);
        self.emit(if w == 1 { Instr::Rot3 } else { Instr::Rot4 }, line);
        self.bind_reference(t, default, line)
    }

    fn bind_reference(&mut self, t: &Expr, default: Option<&Expr>, line: u32) -> CompileResult<()> {
        if let Some(init) = default {
            self.emit(Instr::Dup, line);
            self.emit(Instr::Undefined, line);
            self.emit(Instr::StrictEq, line);
            let skip = self.emit_jump(Instr::JumpIfFalse, line);
            self.emit(Instr::Pop, line);
            self.compile_expr(init)?;
            if let ExprKind::Ident(name) = &t.kind {
                if is_anonymous_function(init) {
                    let idx = self.string_const(name);
                    self.emit(Instr::SetFunctionName(idx), line);
                }
            }
            self.f().builder.patch(skip);
        }
        self.compile_ref_store(t, line, false)
    }
    fn bind_key_reference(
        &mut self,
        t: &Expr,
        default: Option<&Expr>,
        line: u32,
    ) -> CompileResult<()> {
        self.compile_ref(t)?;
        if self.ref_width(t) == 1 {
            self.emit(Instr::Rot3, line)
        } else {
            self.emit(Instr::Rot4, line);
            self.emit(Instr::Rot4, line)
        }
        self.emit(Instr::GetPropDyn, line);
        self.bind_reference(t, default, line)
    }

    fn bind_pattern(
        &mut self,
        pattern: &Pattern,
        initialising: bool,
        line: u32,
    ) -> CompileResult<()> {
        match pattern {
            Pattern::Ident(name) => {
                if initialising {
                    self.emit_init(name, line);
                } else {
                    self.emit_store(name, line, Span::default())?;
                }
                Ok(())
            }
            Pattern::Member(e) => {
                // `[o.x] = v`: evaluate the reference, then store.
                self.compile_member_store(e, line)
            }
            Pattern::Default { pattern, default } => {
                // Substitute the default when the value is `undefined`.
                self.emit(Instr::Dup, line);
                self.emit(Instr::Undefined, line);
                self.emit(Instr::StrictEq, line);
                let skip = self.emit_jump(Instr::JumpIfFalse, line);
                self.emit(Instr::Pop, line);
                self.compile_expr(default)?;
                if let (Pattern::Ident(name), true) =
                    (pattern.as_ref(), is_anonymous_function(default))
                {
                    let idx = self.string_const(name);
                    self.emit(Instr::SetFunctionName(idx), line);
                }
                self.f().builder.patch(skip);
                self.bind_pattern(pattern, initialising, line)
            }
            Pattern::Array { elements, rest } => {
                self.emit(Instr::IterStart, line);
                // Keep the original iterator handle below any suspended default
                // or computed reference. Plain declarations cannot invoke user
                // code between a successful next and the local store.
                let needs_close = !initialising
                    || elements
                        .iter()
                        .flatten()
                        .any(|e| !matches!(e, Pattern::Ident(_)));
                let cleanup = needs_close.then(|| self.emit_jump(Instr::PushFinally, line));
                for el in elements {
                    if let Some((t, d)) =
                        el.as_ref().and_then(|p| self.early_target(p, initialising))
                    {
                        self.bind_iterator_reference(&t, d, false, line)?;
                        continue;
                    }
                    let exhausted = self.emit_jump(Instr::IterNext, line);
                    match el {
                        Some(p) => {
                            self.bind_pattern(p, initialising, line)?;
                            let after = self.emit_jump(Instr::Jump, line);
                            self.f().builder.patch(exhausted);
                            // The iterator was exhausted, so bind `undefined`.
                            self.emit(Instr::Undefined, line);
                            self.bind_pattern(p, initialising, line)?;
                            self.f().builder.patch(after);
                        }
                        None => {
                            // A hole still advances the iterator.
                            self.emit(Instr::Pop, line);
                            let after = self.emit_jump(Instr::Jump, line);
                            self.f().builder.patch(exhausted);
                            self.f().builder.patch(after);
                        }
                    }
                }
                if let Some(r) = rest {
                    if let Some((t, d)) = self.early_target(r, initialising) {
                        self.bind_iterator_reference(&t, d, true, line)?;
                    } else {
                        self.emit(Instr::IterRest, line);
                        self.bind_pattern(r, initialising, line)?;
                    }
                }
                if let Some(cleanup) = cleanup {
                    self.emit(Instr::PopCatch, line);
                    let next = self.emit_jump(Instr::Jump, line);
                    self.f().builder.patch(cleanup);
                    self.emit(Instr::IterClose, line);
                    self.emit(Instr::FinallyEnd, line);
                    self.f().builder.patch(next);
                }
                self.emit(Instr::IterClose, line);
                Ok(())
            }
            Pattern::Object { properties, rest } => {
                // Check before evaluating computed keys, even for an empty pattern.
                self.emit(Instr::RequireObjectCoercible, line);
                match rest {
                    // Without a rest the keys are of no further interest, so
                    // each is read and forgotten.
                    None => {
                        for prop in properties {
                            self.emit(Instr::Dup, line);
                            if let Some((t, d)) = self.early_target(&prop.value, initialising) {
                                self.compile_property_key_to_stack(&prop.key, line)?;
                                self.bind_key_reference(&t, d, line)?;
                            } else {
                                self.compile_property_key_load(&prop.key, line)?;
                                self.bind_pattern(&prop.value, initialising, line)?;
                            }
                        }
                        self.emit(Instr::Pop, line);
                    }
                    // With one, every key taken has to be kept, since the rest
                    // is everything except those. They pile up beneath the
                    // source, which stays on top for the next read.
                    Some(r) => {
                        for prop in properties {
                            self.emit(Instr::Dup, line);
                            self.compile_property_key_to_stack(&prop.key, line)?;
                            self.emit(Instr::Dup, line);
                            // `source source key key` becomes `source key
                            // source key`, so the read consumes one pair and
                            // the other key is left behind.
                            self.emit(Instr::Rot3, line);
                            if let Some((t, d)) = self.early_target(&prop.value, initialising) {
                                self.bind_key_reference(&t, d, line)?;
                            } else {
                                self.emit(Instr::GetPropDyn, line);
                                self.bind_pattern(&prop.value, initialising, line)?;
                            }
                            self.emit(Instr::Swap, line);
                        }
                        let taken = u16::try_from(properties.len()).unwrap_or(u16::MAX);
                        self.emit(Instr::ObjectRest(taken), line);
                        self.bind_pattern(r, initialising, line)?;
                    }
                }
                Ok(())
            }
        }
    }

    /// Emit the key itself, for a destructuring that has to remember it.
    fn compile_property_key_to_stack(&mut self, key: &PropertyKey, line: u32) -> CompileResult<()> {
        match key {
            PropertyKey::Ident(n) | PropertyKey::String(n) | PropertyKey::Private(n) => {
                let idx = self.string_const(n);
                self.emit(Instr::Const(idx), line);
            }
            PropertyKey::Number(n) => {
                let idx = self.constant(Value::number(*n));
                self.emit(Instr::Const(idx), line);
            }
            PropertyKey::Computed(e) => {
                self.compile_expr(e)?;
                self.emit(Instr::ToPropertyKey, line);
            }
        }
        Ok(())
    }

    /// Emit a property read for a destructuring key, consuming the object.
    fn compile_property_key_load(&mut self, key: &PropertyKey, line: u32) -> CompileResult<()> {
        match key {
            PropertyKey::Ident(n) | PropertyKey::String(n) => {
                let idx = self.string_const(n);
                self.emit(Instr::GetProp(idx), line);
            }
            PropertyKey::Number(n) => {
                let idx = self.constant(Value::number(*n));
                self.emit(Instr::Const(idx), line);
                self.emit(Instr::GetPropDyn, line);
            }
            PropertyKey::Computed(e) => {
                self.compile_expr(e)?;
                self.emit(Instr::ToPropertyKey, line);
                self.emit(Instr::GetPropDyn, line);
            }
            PropertyKey::Private(n) => {
                let idx = self.string_const(n);
                self.emit(Instr::GetProp(idx), line);
            }
        }
        Ok(())
    }

    fn push_breakable(&mut self, labels: Vec<JsStr>, is_loop: bool) {
        let depth = self.f().finally_stack.len();
        self.f().breakables.push(BreakableScope {
            labels,
            is_loop,
            finally_depth: depth,
        });
    }

    fn pop_breakable(&mut self) {
        self.f().breakables.pop();
    }

    /// Emit a copy of every `finally` block from `depth` up to the innermost,
    /// which is what a jump leaving those regions has to run first.
    fn emit_finally_copies(&mut self, depth: usize) -> CompileResult<()> {
        let saved = self.f().finally_stack.clone();
        // Innermost first, since that is the order the regions are left in.
        for index in (depth..saved.len()).rev() {
            // While a block is being copied it is no longer in scope, so a
            // `return` inside it runs only the blocks *outside* it rather than
            // re-entering itself for ever.
            self.f().finally_stack.truncate(index);
            let body = match &saved[index] {
                ExitAction::Iteration { close, line } => {
                    if let Some(awaited) = close {
                        self.emit(Instr::PopCatch, *line);
                        self.emit_iter_close(*awaited, *line);
                    } else {
                        self.emit_iter_close(false, *line);
                    }
                    continue;
                }
                ExitAction::Catch(line) => {
                    self.emit(Instr::PopCatch, *line);
                    continue;
                }
                ExitAction::Statements(body) => {
                    self.emit(Instr::PopCatch, body.first().map_or(0, |s| s.span.line));
                    body.clone()
                }
            };
            self.push_scope(true);
            self.hoist_declarations(&body, false)?;
            for stmt in &body {
                self.compile_stmt(stmt)?;
            }
            self.pop_scope();
        }
        self.f().finally_stack = saved;
        Ok(())
    }

    /// The `finally` depth a `break` or `continue` unwinds to.
    ///
    /// `None` when no enclosing statement matches, which the jump resolution
    /// reports as an error later.
    fn target_finally_depth(&self, label: &Option<JsStr>, is_continue: bool) -> Option<usize> {
        self.stack.last()?.breakables.iter().rev().find_map(|b| {
            let matches = match label {
                Some(l) => b.labels.iter().any(|x| x.equals(l)),
                None => !is_continue || b.is_loop,
            };
            // `continue` never targets a `switch`.
            let usable = !is_continue || b.is_loop;
            (matches && usable).then_some(b.finally_depth)
        })
    }

    /// Resolve the `break` and `continue` jumps a loop left open.
    fn resolve_loop_jumps(&mut self, mark: usize, continue_target: Label, labels: &[JsStr]) {
        let break_target = self.f().builder.here();
        let drained: Vec<PendingJump> = self.f().pending.split_off(mark);
        let mut remaining = Vec::new();
        for p in drained {
            let mine = match &p.label {
                None => true,
                Some(l) => labels.iter().any(|x| x.equals(l)),
            };
            if mine {
                let target = if p.is_continue {
                    continue_target
                } else {
                    break_target
                };
                self.f().builder.patch_to(p.patch, target);
            } else {
                remaining.push(p);
            }
        }
        self.f().pending.extend(remaining);
    }

    // Slots are assigned once per function. A block inside a loop can be
    // entered repeatedly while closures from earlier entries are still live.
    // Only replace cells declared here, never outer bindings or hoisted vars.
    fn refresh_block_cells(&mut self, first: u32, line: u32) {
        let end = self.f().num_boxes;
        if first < end && self.f().breakables.iter().any(|b| b.is_loop) {
            for slot in first..end {
                self.emit(Instr::NewBox(slot as SlotIndex), line);
            }
        }
    }

    fn copy_loop_cells(&mut self, slots: &[SlotIndex], line: u32) {
        for &slot in slots {
            self.emit(Instr::GetBox(slot), line);
            self.emit(Instr::NewBox(slot), line);
            self.emit(Instr::SetBox(slot), line);
        }
    }

    fn compile_for(
        &mut self,
        init: Option<&ForInit>,
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
        line: u32,
    ) -> CompileResult<()> {
        let labels = core::mem::take(&mut self.f().pending_labels);
        // A `let` in the header is scoped to the loop.
        self.push_scope(true);
        let mut per_iteration: Vec<SlotIndex> = Vec::new();
        match init {
            Some(ForInit::Expr(e)) => {
                self.compile_expr(e)?;
                self.emit(Instr::Pop, line);
            }
            Some(ForInit::Var { kind, decls }) => {
                if kind.is_lexical() {
                    let bk = match kind {
                        VarKind::Const => BindingKind::Const,
                        _ => BindingKind::Let,
                    };
                    let first_box = self.f().num_boxes;
                    for d in decls {
                        self.declare_pattern(&d.pattern, bk)?;
                    }
                    self.refresh_block_cells(first_box, line);
                    // Each iteration gets a fresh copy of a captured `let`, so
                    // a closure made in the body sees that iteration's value.
                    per_iteration = self
                        .f()
                        .scopes
                        .last()
                        .expect("loop scope")
                        .boxed_slots
                        .clone();
                }
                let prior_children = self.f().children.len();
                self.compile_var(*kind, decls, line)?;
                // CreatePerIterationEnvironment also precedes the first
                // test. Only an initializer closure or direct eval can
                // retain the original header bindings at that point.
                if matches!(kind, VarKind::Let)
                    && (self.has_direct_eval || prior_children != self.f().children.len())
                {
                    self.copy_loop_cells(&per_iteration, line);
                }
            }
            None => {}
        }

        let mark = self.f().pending.len();
        self.push_breakable(labels.clone(), true);
        let top = self.f().builder.here();
        let exit = match test {
            Some(t) => {
                self.compile_expr(t)?;
                Some(self.emit_jump(Instr::JumpIfFalse, line))
            }
            None => None,
        };
        self.compile_stmt(body)?;

        let continue_target = self.f().builder.here();
        // Re-box the per-iteration bindings before the update runs, so the
        // update sees the new cell and the previous iteration's closures keep
        // the old one.
        self.copy_loop_cells(&per_iteration, line);
        if let Some(u) = update {
            self.compile_expr(u)?;
            self.emit(Instr::Pop, line);
        }
        self.emit(Instr::Jump(top), line);
        if let Some(e) = exit {
            self.f().builder.patch(e);
        }
        self.resolve_loop_jumps(mark, continue_target, &labels);
        self.pop_scope();
        Ok(())
    }

    fn compile_for_in_of(
        &mut self,
        left: &ForTarget,
        right: &Expr,
        body: &Stmt,
        is_of: bool,
        line: u32,
    ) -> CompileResult<()> {
        self.compile_for_in_of_awaiting(left, right, body, is_of, false, line)
    }

    fn compile_for_in_of_awaiting(
        &mut self,
        left: &ForTarget,
        right: &Expr,
        body: &Stmt,
        is_of: bool,
        is_await: bool,
        line: u32,
    ) -> CompileResult<()> {
        let labels = core::mem::take(&mut self.f().pending_labels);
        // The expression runs in a separate, uninitialized environment.
        // Closures made here must never see the per-iteration binding.
        if let ForTarget::Declaration { kind, pattern } = left {
            if kind.is_lexical() {
                self.push_scope(true);
                self.declare_pattern(pattern, BindingKind::Let)?;
                self.compile_expr(right)?;
                self.pop_scope();
            } else {
                self.compile_expr(right)?;
            }
        } else {
            self.compile_expr(right)?;
        }
        if is_await {
            self.emit(Instr::IterStartAsync, line);
        } else if is_of {
            self.emit(Instr::IterStart, line);
        } else {
            self.emit(Instr::ForInStart, line);
        }

        // An exception thrown by the body is an abrupt completion, which has to
        // close the iterator before it propagates.
        let close_patch = (is_of || is_await).then(|| self.emit_jump(Instr::PushFinally, line));

        self.push_scope(true);
        if let ForTarget::Declaration { kind, pattern } = left {
            let bk = match kind {
                VarKind::Var => BindingKind::Var,
                VarKind::Const => BindingKind::Const,
                _ => BindingKind::Let,
            };
            self.declare_pattern(pattern, bk)?;
        }

        let mark = self.f().pending.len();
        self.f().finally_stack.push(ExitAction::Iteration {
            close: close_patch.as_ref().map(|_| is_await),
            line,
        });
        self.push_breakable(labels.clone(), true);
        let top = self.f().builder.here();
        let done = if is_await {
            // Each result is awaited before it is unpacked, which is what makes
            // a promise-valued `next` work.
            self.emit(Instr::IterNextRaw, line);
            self.emit(Instr::Await, line);
            self.emit_jump(Instr::IterUnpack, line)
        } else if is_of {
            self.emit_jump(Instr::IterNext, line)
        } else {
            self.emit_jump(Instr::ForInNext, line)
        };

        // The next value is on the stack; bind it.
        match left {
            ForTarget::Declaration { kind, pattern } => {
                // A `using` head registers the resource before it is bound, so
                // a value with no dispose method fails before the body runs.
                match kind {
                    VarKind::Using => {
                        self.emit(Instr::DisposeEnter, line);
                        self.emit(Instr::DisposeAdd(false), line);
                    }
                    VarKind::AwaitUsing => {
                        self.emit(Instr::DisposeEnter, line);
                        self.emit(Instr::DisposeAdd(true), line);
                    }
                    _ => {}
                }
                // A per-iteration `let` binding needs a fresh cell each round.
                if kind.is_lexical() {
                    let slots: Vec<SlotIndex> = self
                        .f()
                        .scopes
                        .last()
                        .expect("loop scope")
                        .boxed_slots
                        .clone();
                    for slot in slots {
                        self.emit(Instr::NewBox(slot), line);
                    }
                }
                self.bind_pattern(pattern, kind.is_lexical(), line)?;
            }
            ForTarget::Target(t) => self.compile_assign_target_store(t, line)?,
        }

        // `for (using x of ...)` gives every iteration its own disposal scope.
        let using = match left {
            ForTarget::Declaration { kind, .. } => match kind {
                VarKind::Using => Some(false),
                VarKind::AwaitUsing => Some(true),
                _ => None,
            },
            _ => None,
        };
        match using {
            Some(is_async_using) => {
                let finalizer = vec![Stmt {
                    span: crate::ast::Span {
                        start: 0,
                        end: 0,
                        line,
                    },
                    kind: StmtKind::DisposeScope {
                        is_async: is_async_using,
                    },
                }];
                let patch = self.emit_jump(Instr::PushFinally, line);
                self.f()
                    .finally_stack
                    .push(ExitAction::Statements(finalizer));
                self.compile_stmt(body)?;
                self.f().finally_stack.pop();
                self.emit(Instr::PopCatch, line);
                let to_normal = self.emit_jump(Instr::Jump, line);
                self.f().builder.patch(patch);
                self.emit_dispose_loop(is_async_using, line);
                self.emit(Instr::FinallyEnd, line);
                self.f().builder.patch(to_normal);
                self.emit_dispose_loop(is_async_using, line);
            }
            None => self.compile_stmt(body)?,
        }
        self.emit(Instr::Jump(top), line);
        self.f().builder.patch(done);
        self.pop_breakable();
        self.resolve_loop_jumps(mark, top, &labels);
        self.f().finally_stack.pop();
        // Leaving the loop closes the iterator, which is a no-op once it has
        // run out on its own.
        match close_patch {
            Some(patch) => {
                self.emit(Instr::PopCatch, line);
                self.emit_iter_close(is_await, line);
                let to_end = self.emit_jump(Instr::Jump, line);
                // The exception path: the handle is still on the stack, since
                // the handler restores the depth it was pushed at.
                self.f().builder.patch(patch);
                self.emit_iter_close(is_await, line);
                self.emit(Instr::FinallyEnd, line);
                self.f().builder.patch(to_end);
            }
            // Release the enumeration table entry and its source as well
            // as the stack handle, including on a local break.
            None => self.emit_iter_close(false, line),
        }
        self.pop_scope();
        Ok(())
    }

    fn compile_switch(
        &mut self,
        disc: &Expr,
        cases: &[SwitchCase],
        line: u32,
    ) -> CompileResult<()> {
        let labels = core::mem::take(&mut self.f().pending_labels);
        let mark = self.f().pending.len();
        self.push_breakable(labels.clone(), false);
        self.compile_expr(disc)?;
        self.push_scope(true);

        // Hoist the lexical declarations of the whole switch block.
        let all: Vec<Stmt> = cases.iter().flat_map(|c| c.body.iter().cloned()).collect();
        self.hoist_declarations(&all, false)?;

        // Evaluate each `case` test in order, recording where its body starts.
        let mut body_jumps = Vec::new();
        let mut default_jump = None;
        for case in cases {
            match &case.test {
                Some(t) => {
                    self.emit(Instr::Dup, line);
                    self.compile_expr(t)?;
                    self.emit(Instr::StrictEq, line);
                    // Discard the discriminant before executing the body.
                    // A labelled break or outer continue may bypass its end.
                    let next = self.emit_jump(Instr::JumpIfFalse, line);
                    self.emit(Instr::Pop, line);
                    body_jumps.push(Some(self.emit_jump(Instr::Jump, line)));
                    self.f().builder.patch(next);
                }
                None => {
                    body_jumps.push(None);
                }
            }
        }
        // No case matched: go to `default` if there is one, otherwise the end.
        self.emit(Instr::Pop, line);
        let to_default = self.emit_jump(Instr::Jump, line);

        let mut case_starts = Vec::new();
        for (i, case) in cases.iter().enumerate() {
            let start = self.f().builder.here();
            case_starts.push(start);
            if case.test.is_none() {
                default_jump = Some(start);
            }
            let _ = i;
            for s in &case.body {
                self.compile_stmt(s)?;
            }
        }
        let end = self.f().builder.here();

        for (patch, target) in body_jumps.into_iter().zip(case_starts.iter()) {
            if let Some(p) = patch {
                self.f().builder.patch_to(p, *target);
            }
        }
        self.f()
            .builder
            .patch_to(to_default, default_jump.unwrap_or(end));

        self.pop_scope();
        self.pop_breakable();
        let break_target = self.f().builder.here();
        let drained: Vec<PendingJump> = self.f().pending.split_off(mark);
        let mut remaining = Vec::new();
        for p in drained {
            let mine = !p.is_continue
                && match &p.label {
                    None => true,
                    Some(l) => labels.iter().any(|x| x.equals(l)),
                };
            if mine {
                self.f().builder.patch_to(p.patch, break_target);
            } else {
                remaining.push(p);
            }
        }
        self.f().pending.extend(remaining);
        Ok(())
    }

    fn compile_try(
        &mut self,
        block: &[Stmt],
        handler: Option<&CatchClause>,
        finalizer: &Option<Vec<Stmt>>,
        line: u32,
    ) -> CompileResult<()> {
        // A `finally` wraps the whole `try`/`catch` so that it runs on every
        // exit path.
        let finally_patch = finalizer
            .as_ref()
            .map(|_| self.emit_jump(Instr::PushFinally, line));

        // While the protected region is compiled, a jump out of it must emit a
        // copy of this block first.
        if let Some(f) = finalizer {
            self.f()
                .finally_stack
                .push(ExitAction::Statements(f.clone()));
        }

        if let Some(h) = handler {
            let catch_patch = self.emit_jump(Instr::PushCatch, line);
            self.f().finally_stack.push(ExitAction::Catch(line));
            self.push_scope(true);
            self.hoist_declarations(block, false)?;
            self.compile_body(block, line)?;
            self.pop_scope();
            self.emit(Instr::PopCatch, line);
            self.f().finally_stack.pop();
            let to_end = self.emit_jump(Instr::Jump, line);

            // The handler starts with the thrown value on the stack.
            self.f().builder.patch(catch_patch);
            if let Some(slot) = self.f().completion_slot {
                self.emit(Instr::Undefined, line);
                self.emit(Instr::SetLocal(slot), line);
            }
            self.push_scope(true);
            match &h.param {
                Some(p) => {
                    let first_box = self.f().num_boxes;
                    self.declare_pattern(p, BindingKind::Let)?;
                    self.refresh_block_cells(first_box, line);
                    let mut names = Vec::new();
                    pattern_binding_names(p, &mut names);
                    let keys = names.iter().map(name_key).collect();
                    self.f()
                        .scopes
                        .last_mut()
                        .expect("the catch scope")
                        .catch_params = keys;
                    self.bind_pattern(p, true, line)?;
                }
                None => self.emit(Instr::Pop, line),
            }
            self.hoist_declarations(&h.body, false)?;
            self.compile_body(&h.body, line)?;
            self.pop_scope();
            self.f().builder.patch(to_end);
        } else {
            self.push_scope(true);
            self.hoist_declarations(block, false)?;
            self.compile_body(block, line)?;
            self.pop_scope();
        }

        // The block is no longer protected by its own `finally`.
        if finalizer.is_some() {
            self.f().finally_stack.pop();
        }

        if let (Some(f), Some(patch)) = (finalizer, finally_patch) {
            self.emit(Instr::PopCatch, line);
            let to_normal = self.emit_jump(Instr::Jump, line);
            // The abrupt-completion entry point.
            self.f().builder.patch(patch);
            self.push_scope(true);
            self.hoist_declarations(f, false)?;
            for s in f {
                self.compile_stmt(s)?;
            }
            self.pop_scope();
            self.emit(Instr::FinallyEnd, line);

            // The normal path runs the same statements and falls through.
            self.f().builder.patch(to_normal);
            // A normally completed finally does not replace the try or
            // catch result. Keep the slot active for abrupt exits.
            let completion = self.f().completion_slot;
            let saved = self.f().num_locals as SlotIndex;
            if let Some(slot) = completion {
                self.f().num_locals += 1;
                self.emit(Instr::GetLocal(slot), line);
                self.emit(Instr::SetLocal(saved), line);
                self.emit(Instr::Undefined, line);
                self.emit(Instr::SetLocal(slot), line);
            }
            self.push_scope(true);
            self.hoist_declarations(f, false)?;
            for s in f {
                self.compile_stmt(s)?;
            }
            self.pop_scope();
            if let Some(slot) = completion {
                self.emit(Instr::GetLocal(saved), line);
                self.emit(Instr::SetLocal(slot), line);
            }
        }
        Ok(())
    }
}

/// Collect the names every `var` and function declaration in a statement
/// introduces, descending through blocks but not into nested functions.
/// Names of function declarations nested below the top level of a body.
///
/// These are what Annex B.3.3 turns into `var`s of the enclosing function, so
/// the walk stops at anything that starts a new variable scope.
fn collect_block_functions(stmt: &Stmt, out: &mut Vec<JsStr>) {
    match &stmt.kind {
        StmtKind::Function(f) => {
            if let Some(n) = &f.name {
                out.push(n.clone());
            }
        }
        StmtKind::Block(b) => b.iter().for_each(|s| collect_block_functions(s, out)),
        StmtKind::If {
            consequent,
            alternate,
            ..
        } => {
            collect_block_functions(consequent, out);
            if let Some(a) = alternate {
                collect_block_functions(a, out);
            }
        }
        StmtKind::While { body, .. }
        | StmtKind::DoWhile { body, .. }
        | StmtKind::Labeled { body, .. }
        | StmtKind::With { body, .. }
        | StmtKind::For { body, .. }
        | StmtKind::ForIn { body, .. }
        | StmtKind::ForOf { body, .. } => collect_block_functions(body, out),
        StmtKind::Switch { cases, .. } => {
            for c in cases {
                c.body.iter().for_each(|s| collect_block_functions(s, out));
            }
        }
        StmtKind::Try {
            block,
            handler,
            finalizer,
        } => {
            block.iter().for_each(|s| collect_block_functions(s, out));
            if let Some(h) = handler {
                h.body.iter().for_each(|s| collect_block_functions(s, out));
            }
            if let Some(f) = finalizer {
                f.iter().for_each(|s| collect_block_functions(s, out));
            }
        }
        _ => {}
    }
}

fn collect_var_declarations(stmt: &Stmt, out: &mut Vec<JsStr>) {
    fn pattern_names(p: &Pattern, out: &mut Vec<JsStr>) {
        match p {
            Pattern::Ident(n) => out.push(n.clone()),
            Pattern::Member(_) => {}
            Pattern::Array { elements, rest } => {
                for e in elements.iter().flatten() {
                    pattern_names(e, out);
                }
                if let Some(r) = rest {
                    pattern_names(r, out);
                }
            }
            Pattern::Object { properties, rest } => {
                for p in properties {
                    pattern_names(&p.value, out);
                }
                if let Some(r) = rest {
                    pattern_names(r, out);
                }
            }
            Pattern::Default { pattern, .. } => pattern_names(pattern, out),
        }
    }

    match &stmt.kind {
        StmtKind::Var { kind, decls } if !kind.is_lexical() => {
            for d in decls {
                pattern_names(&d.pattern, out);
            }
        }
        StmtKind::Block(b) => b.iter().for_each(|s| collect_var_declarations(s, out)),
        StmtKind::If {
            consequent,
            alternate,
            ..
        } => {
            collect_var_declarations(consequent, out);
            if let Some(a) = alternate {
                collect_var_declarations(a, out);
            }
        }
        StmtKind::While { body, .. }
        | StmtKind::DoWhile { body, .. }
        | StmtKind::Labeled { body, .. }
        | StmtKind::With { body, .. } => collect_var_declarations(body, out),
        StmtKind::For { init, body, .. } => {
            if let Some(ForInit::Var { kind, decls }) = init.as_deref() {
                if !kind.is_lexical() {
                    for d in decls {
                        pattern_names(&d.pattern, out);
                    }
                }
            }
            collect_var_declarations(body, out);
        }
        StmtKind::ForIn { left, body, .. } | StmtKind::ForOf { left, body, .. } => {
            if let ForTarget::Declaration { kind, pattern } = &**left {
                if !kind.is_lexical() {
                    pattern_names(pattern, out);
                }
            }
            collect_var_declarations(body, out);
        }
        StmtKind::Switch { cases, .. } => {
            for c in cases {
                c.body.iter().for_each(|s| collect_var_declarations(s, out));
            }
        }
        StmtKind::Try {
            block,
            handler,
            finalizer,
        } => {
            block.iter().for_each(|s| collect_var_declarations(s, out));
            if let Some(h) = handler {
                h.body.iter().for_each(|s| collect_var_declarations(s, out));
            }
            if let Some(f) = finalizer {
                f.iter().for_each(|s| collect_var_declarations(s, out));
            }
        }
        _ => {}
    }
}

/// The wording upstream uses for a name a scope declares twice.
const REDEF_LEXICAL: &str = "invalid redefinition of lexical identifier";

/// Whether a parameter pattern contains an expression, which is what gives a
/// function body a variable environment of its own.
fn pattern_has_expression(p: &Pattern) -> bool {
    match p {
        Pattern::Ident(_) | Pattern::Member(_) => false,
        Pattern::Default { .. } => true,
        Pattern::Array { elements, rest } => {
            elements.iter().flatten().any(pattern_has_expression)
                || rest.as_deref().is_some_and(pattern_has_expression)
        }
        Pattern::Object { properties, rest } => {
            properties.iter().any(|p| {
                matches!(p.key, PropertyKey::Computed(_)) || pattern_has_expression(&p.value)
            }) || rest.as_deref().is_some_and(pattern_has_expression)
        }
    }
}

/// Collect the names a binding pattern introduces.
fn pattern_binding_names(p: &Pattern, out: &mut Vec<JsStr>) {
    match p {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::Member(_) => {}
        Pattern::Array { elements, rest } => {
            for e in elements.iter().flatten() {
                pattern_binding_names(e, out);
            }
            if let Some(r) = rest {
                pattern_binding_names(r, out);
            }
        }
        Pattern::Object { properties, rest } => {
            for prop in properties {
                pattern_binding_names(&prop.value, out);
            }
            if let Some(r) = rest {
                pattern_binding_names(r, out);
            }
        }
        Pattern::Default { pattern, .. } => pattern_binding_names(pattern, out),
    }
}

/// Whether a module's top level contains an `await`.
///
/// Only the top level counts: an `await` inside a nested function belongs to
/// that function.
fn has_top_level_await(body: &[Stmt]) -> bool {
    fn in_stmt(s: &Stmt) -> bool {
        match &s.kind {
            StmtKind::Expr(e) | StmtKind::Throw(e) => in_expr(e),
            StmtKind::Return(Some(e)) => in_expr(e),
            StmtKind::Block(b) => b.iter().any(in_stmt),
            StmtKind::If {
                test,
                consequent,
                alternate,
            } => {
                in_expr(test)
                    || in_stmt(consequent)
                    || alternate.as_ref().is_some_and(|a| in_stmt(a))
            }
            StmtKind::While { test, body } => in_expr(test) || in_stmt(body),
            StmtKind::DoWhile { body, test } => in_stmt(body) || in_expr(test),
            StmtKind::For {
                init,
                test,
                update,
                body,
            } => {
                let init_has = match init.as_deref() {
                    Some(ForInit::Expr(e)) => in_expr(e),
                    Some(ForInit::Var { decls, .. }) => {
                        decls.iter().any(|d| d.init.as_ref().is_some_and(in_expr))
                    }
                    None => false,
                };
                init_has
                    || test.as_deref().is_some_and(in_expr)
                    || update.as_deref().is_some_and(in_expr)
                    || in_stmt(body)
            }
            StmtKind::ForIn { right, body, .. } => in_expr(right) || in_stmt(body),
            // `for await` is itself an await.
            StmtKind::ForOf {
                right,
                body,
                is_await,
                ..
            } => *is_await || in_expr(right) || in_stmt(body),
            StmtKind::Var { decls, .. } => {
                decls.iter().any(|d| d.init.as_ref().is_some_and(in_expr))
            }
            StmtKind::Try {
                block,
                handler,
                finalizer,
            } => {
                block.iter().any(in_stmt)
                    || handler.as_ref().is_some_and(|h| h.body.iter().any(in_stmt))
                    || finalizer.as_ref().is_some_and(|f| f.iter().any(in_stmt))
            }
            StmtKind::Switch { disc, cases } => {
                in_expr(disc)
                    || cases
                        .iter()
                        .any(|c| c.test.as_ref().is_some_and(in_expr) || c.body.iter().any(in_stmt))
            }
            StmtKind::Labeled { body, .. } | StmtKind::With { body, .. } => in_stmt(body),
            StmtKind::Export(ExportDecl::Declaration(inner))
            | StmtKind::Export(ExportDecl::Default(inner)) => in_stmt(inner),
            _ => false,
        }
    }

    fn in_expr(e: &Expr) -> bool {
        match &e.kind {
            ExprKind::Await(_) => true,
            // A nested function has its own `await`.
            ExprKind::Function(_) | ExprKind::Arrow(_) | ExprKind::Class(_) => false,
            ExprKind::Binary { left, right, .. } | ExprKind::Logical { left, right, .. } => {
                in_expr(left) || in_expr(right)
            }
            ExprKind::Unary { arg, .. } | ExprKind::Update { arg, .. } => in_expr(arg),
            ExprKind::Assign { value, .. } => in_expr(value),
            ExprKind::Conditional {
                test,
                consequent,
                alternate,
            } => in_expr(test) || in_expr(consequent) || in_expr(alternate),
            ExprKind::Sequence(items) => items.iter().any(in_expr),
            ExprKind::Member { object, .. } => in_expr(object),
            ExprKind::Call { callee, args, .. } | ExprKind::New { callee, args } => {
                in_expr(callee) || args.iter().any(|a| in_expr(&a.expr))
            }
            ExprKind::OptionalChain(inner) => in_expr(inner),
            ExprKind::Array(els) => els.iter().any(|el| match el {
                ArrayElement::Item(e) | ArrayElement::Spread(e) => in_expr(e),
                ArrayElement::Hole => false,
            }),
            ExprKind::Object(props) => props.iter().any(|p| match p {
                PropertyDef::Spread(e) => in_expr(e),
                PropertyDef::Property { value, .. } => in_expr(value),
            }),
            ExprKind::Template { exprs, .. } => exprs.iter().any(in_expr),
            _ => false,
        }
    }

    body.iter().any(in_stmt)
}

/// True when a class member key names the constructor.
fn key_is_constructor(key: &PropertyKey) -> bool {
    match key {
        PropertyKey::Ident(n) | PropertyKey::String(n) => n.eq_str("constructor"),
        _ => false,
    }
}

/// Only declarations introduce private names. A use inside a nested
/// class can capture a private binding of an enclosing class.
fn collect_private_names(c: &Class, out: &mut Vec<JsStr>) {
    for member in &c.members {
        let (ClassMember::Method {
            key: PropertyKey::Private(name),
            ..
        }
        | ClassMember::Field {
            key: PropertyKey::Private(name),
            ..
        }) = member
        else {
            continue;
        };
        if !out.iter().any(|n| n.equals(name)) {
            out.push(name.clone());
        }
    }
}

/// Build the `this.key = init` statement that an instance field compiles to.
fn field_init_stmt(
    key: &PropertyKey,
    value: &Option<Expr>,
    span: Span,
    computed: Option<&JsStr>,
) -> Stmt {
    // A private field is installed, not assigned.
    if let PropertyKey::Private(name) = key {
        let init = value.clone().unwrap_or(Expr {
            span,
            kind: ExprKind::Unary {
                op: UnaryOp::Void,
                arg: Box::new(Expr {
                    span,
                    kind: ExprKind::Number(0.0),
                }),
            },
        });
        return Stmt {
            span,
            kind: StmtKind::Expr(Expr {
                span,
                kind: ExprKind::DefinePrivateField {
                    kind: PropertyKind::Init,
                    name: name.clone(),
                    value: Box::new(init),
                },
            }),
        };
    }
    let this = Expr {
        span,
        kind: ExprKind::This,
    };
    let property = match key {
        PropertyKey::Ident(n) | PropertyKey::String(n) | PropertyKey::Private(n) => {
            MemberKey::Static(n.clone())
        }
        PropertyKey::Number(n) => MemberKey::Static(crate::string::JsString::from_str(
            &crate::num::dtoa::number_to_string(*n),
        )),
        PropertyKey::Computed(_) => MemberKey::Computed(Box::new(Expr {
            span,
            kind: ExprKind::ClassFieldKey(computed.expect("computed field slot").clone()),
        })),
    };
    let target = Expr {
        span,
        kind: ExprKind::Member {
            object: Box::new(this),
            property,
            optional: false,
        },
    };
    let init = value.clone().unwrap_or(Expr {
        span,
        kind: ExprKind::Null,
    });
    // A field with no initialiser is `undefined`, which `void 0` produces
    // without needing a name to be in scope.
    let init = match value {
        Some(_) => init,
        None => Expr {
            span,
            kind: ExprKind::Unary {
                op: UnaryOp::Void,
                arg: Box::new(Expr {
                    span,
                    kind: ExprKind::Number(0.0),
                }),
            },
        },
    };
    Stmt {
        span,
        kind: StmtKind::Expr(Expr {
            span,
            kind: ExprKind::Assign {
                op: AssignOp::Assign,
                target: Box::new(AssignTarget::Simple(target)),
                value: Box::new(init),
            },
        }),
    }
}

/// True when an initialiser is a function that would otherwise be anonymous, so
/// that `const f = () => {}` gives the function the name `f`.
fn is_anonymous_function(e: &Expr) -> bool {
    match &e.kind {
        ExprKind::Arrow(_) => true,
        ExprKind::Function(f) => f.name.is_none(),
        ExprKind::Class(c) => c.name.is_none(),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

impl Compiler {
    fn compile_expr(&mut self, e: &Expr) -> CompileResult<()> {
        self.depth += 1;
        let r = self
            .check_nesting(e.span)
            .and_then(|()| self.compile_expr_nested(e));
        self.depth -= 1;
        r
    }

    fn compile_expr_nested(&mut self, e: &Expr) -> CompileResult<()> {
        let line = e.span.line;
        self.current_offset = e.span.start;
        match &e.kind {
            ExprKind::Null => self.emit(Instr::Null, line),
            ExprKind::Bool(true) => self.emit(Instr::True, line),
            ExprKind::Bool(false) => self.emit(Instr::False, line),
            ExprKind::Number(n) => {
                // A small integer is encoded inline rather than pooled.
                match Value::number(*n) {
                    Value::Int(i) => self.emit(Instr::Int(i), line),
                    v => {
                        let idx = self.constant(v);
                        self.emit(Instr::Const(idx), line);
                    }
                }
            }
            ExprKind::BigInt(b) => {
                let idx = self.constant(Value::bigint(b.clone()));
                self.emit(Instr::Const(idx), line);
            }
            ExprKind::String(s) => {
                let idx = self.string_const(s);
                self.emit(Instr::Const(idx), line);
            }
            ExprKind::Ident(name) => {
                if self.f().in_initializer && name.equals(&self.intern.intern("arguments")) {
                    return self.error("arguments in a class field initializer", e.span);
                }
                self.emit_load(name, line);
            }
            ExprKind::ClassFieldKey(slot) => self.emit_lexical_read(slot, line, false),
            ExprKind::ClassFieldCall(slot) => {
                self.emit(Instr::This, line);
                self.emit_lexical_read(slot, line, false);
                self.emit(Instr::CallMethod(0), line);
            }
            ExprKind::This => {
                self.emit(Instr::This, line);
            }
            ExprKind::DefinePrivateField { name, value, kind } => {
                // Stack: object, private name, value -- then `DefinePrivate`
                // consumes the last two and leaves the object.
                self.emit(Instr::This, line);
                self.emit_private_load(name, line)?;
                self.compile_expr(value)?;
                let op = match kind {
                    PropertyKind::Get | PropertyKind::Set => Instr::DefineClassAccessorDyn {
                        is_getter: *kind == PropertyKind::Get,
                    },
                    _ => Instr::DefinePrivate {
                        method: *kind == PropertyKind::Method,
                    },
                };
                self.emit(op, line);
            }
            ExprKind::MetaProperty(MetaProperty::NewTarget) => {
                if !self.f().allows_new_target {
                    return self.error("new.target outside a function", e.span);
                }
                self.emit(Instr::NewTarget, line);
            }
            ExprKind::MetaProperty(MetaProperty::ImportMeta) => self.emit(Instr::ImportMeta, line),

            ExprKind::Array(elements) => {
                self.emit(Instr::NewArray, line);
                for el in elements {
                    match el {
                        // A hole leaves the slot absent while still advancing
                        // `length`: `[1, , 3]` has no element at index 1, and
                        // asking whether it does must say no.
                        ArrayElement::Hole => self.emit(Instr::ArrayHole, line),
                        ArrayElement::Item(v) => {
                            self.compile_expr(v)?;
                            self.emit(Instr::ArrayPush, line);
                        }
                        ArrayElement::Spread(v) => {
                            self.compile_expr(v)?;
                            self.emit(Instr::ArraySpread, line);
                        }
                    }
                }
            }

            ExprKind::Object(props) => self.compile_object_literal(props, line)?,

            ExprKind::Template { quasis, exprs } => {
                // Build the string by concatenating quasis and substitutions in
                // order, which is also the order the substitutions must be
                // evaluated in.
                let first = quasis
                    .first()
                    .and_then(|q| q.cooked.clone())
                    .unwrap_or_else(crate::string::JsString::empty);
                let idx = self.string_const(&first);
                self.emit(Instr::Const(idx), line);
                for (i, sub) in exprs.iter().enumerate() {
                    self.compile_expr(sub)?;
                    // A substitution is converted with `ToString`, which asks
                    // an object for a string; leaving it to the concatenation
                    // would ask for whichever the object prefers.
                    self.emit(Instr::ToJsString, line);
                    self.emit(Instr::Add, line);
                    if let Some(q) = quasis.get(i + 1) {
                        let text = q
                            .cooked
                            .clone()
                            .unwrap_or_else(crate::string::JsString::empty);
                        if !text.is_empty() {
                            let idx = self.string_const(&text);
                            self.emit(Instr::Const(idx), line);
                            self.emit(Instr::Add, line);
                        }
                    }
                }
            }

            ExprKind::Unary { op, arg } => self.compile_unary(*op, arg, line)?,

            ExprKind::Update {
                increment,
                prefix,
                arg,
            } => self.compile_update(*increment, *prefix, arg, line)?,

            ExprKind::Binary { op, left, right } => {
                // `#name in obj` is a presence test, not an ordinary `in`.
                if *op == BinaryOp::In {
                    if let ExprKind::PrivateName(name) = &left.kind {
                        self.compile_expr(right)?;
                        self.emit_private_load(name, line)?;
                        self.emit(Instr::HasPrivate, line);
                        return Ok(());
                    }
                }
                self.compile_expr(left)?;
                self.compile_expr(right)?;
                let instr = match op {
                    BinaryOp::Add => Instr::Add,
                    BinaryOp::Sub => Instr::Sub,
                    BinaryOp::Mul => Instr::Mul,
                    BinaryOp::Div => Instr::Div,
                    BinaryOp::Mod => Instr::Mod,
                    BinaryOp::Pow => Instr::Pow,
                    BinaryOp::Eq => Instr::Eq,
                    BinaryOp::Ne => Instr::Ne,
                    BinaryOp::StrictEq => Instr::StrictEq,
                    BinaryOp::StrictNe => Instr::StrictNe,
                    BinaryOp::Lt => Instr::Lt,
                    BinaryOp::Le => Instr::Le,
                    BinaryOp::Gt => Instr::Gt,
                    BinaryOp::Ge => Instr::Ge,
                    BinaryOp::Shl => Instr::Shl,
                    BinaryOp::Shr => Instr::Shr,
                    BinaryOp::UShr => Instr::UShr,
                    BinaryOp::BitAnd => Instr::BitAnd,
                    BinaryOp::BitOr => Instr::BitOr,
                    BinaryOp::BitXor => Instr::BitXor,
                    BinaryOp::In => Instr::In,
                    BinaryOp::InstanceOf => Instr::InstanceOf,
                };
                self.emit(instr, line);
            }

            ExprKind::Logical { op, left, right } => {
                self.compile_expr(left)?;
                let patch = match op {
                    LogicalOp::And => self.emit_jump(Instr::JumpIfFalseKeep, line),
                    LogicalOp::Or => self.emit_jump(Instr::JumpIfTrueKeep, line),
                    LogicalOp::Coalesce => self.emit_jump(Instr::JumpIfNotNullishKeep, line),
                };
                self.compile_expr(right)?;
                self.f().builder.patch(patch);
            }

            ExprKind::Conditional {
                test,
                consequent,
                alternate,
            } => {
                self.compile_expr(test)?;
                let to_alt = self.emit_jump(Instr::JumpIfFalse, line);
                self.compile_expr(consequent)?;
                let to_end = self.emit_jump(Instr::Jump, line);
                self.f().builder.patch(to_alt);
                self.compile_expr(alternate)?;
                self.f().builder.patch(to_end);
            }

            ExprKind::Sequence(items) => {
                for (i, item) in items.iter().enumerate() {
                    self.compile_expr(item)?;
                    // Every value but the last is discarded.
                    if i + 1 < items.len() {
                        self.emit(Instr::Pop, line);
                    }
                }
            }

            ExprKind::Assign { op, target, value } => {
                self.compile_assign(*op, target, value, line, e.span.start)?
            }

            ExprKind::Member {
                object, property, ..
            } => {
                self.compile_expr(object)?;
                self.compile_member_load(property, line)?;
            }

            ExprKind::Call {
                callee,
                args,
                optional: _,
            } => self.compile_call(callee, args, line)?,

            ExprKind::New { callee, args } => {
                self.compile_expr(callee)?;
                let spread = args.iter().any(|a| a.spread);
                if spread {
                    self.compile_spread_args(args, line)?;
                    self.current_offset = callee.span.start;
                    self.emit(Instr::NewSpread, line);
                } else {
                    for a in args {
                        self.compile_expr(&a.expr)?;
                    }
                    // A frame in a stack trace names the position of the thing
                    // being constructed, not of the last argument that happened
                    // to be compiled, so the offset is put back first.
                    self.current_offset = callee.span.start;
                    self.emit(Instr::New(args.len() as u16), line);
                }
            }

            ExprKind::OptionalChain(inner) => {
                // The chain short-circuits to `undefined`; each `?.` inside
                // jumps here.
                self.compile_optional_chain(inner, line)?;
            }

            ExprKind::Function(f) => self.compile_function_value(f, e.span, true)?,
            ExprKind::Arrow(f) => self.compile_function_value(f, e.span, false)?,
            ExprKind::Class(c) => self.compile_class(c, e.span)?,

            ExprKind::Regexp { pattern, flags } => {
                let p = self.string_const(pattern);
                let f = self.string_const(flags);
                self.emit(
                    Instr::NewRegExp {
                        pattern: p,
                        flags: f,
                    },
                    line,
                );
            }
            ExprKind::TaggedTemplate { tag, quasis, exprs } => {
                // The tag is called with the strings array first and the
                // substitutions after it.
                self.compile_expr(tag)?;
                self.emit(Instr::NewArray, line);
                for q in quasis {
                    match &q.cooked {
                        Some(c) => {
                            let idx = self.string_const(c);
                            self.emit(Instr::Const(idx), line);
                        }
                        // An invalid escape makes the cooked value `undefined`,
                        // which only a tagged template may observe.
                        None => self.emit(Instr::Undefined, line),
                    }
                    self.emit(Instr::ArrayPush, line);
                }
                // `.raw` carries the uninterpreted text.
                self.emit(Instr::Dup, line);
                self.emit(Instr::NewArray, line);
                for q in quasis {
                    let idx = self.string_const(&q.raw);
                    self.emit(Instr::Const(idx), line);
                    self.emit(Instr::ArrayPush, line);
                }
                let raw_key = self.string_const(&crate::string::JsString::from_str("raw"));
                self.emit(Instr::DefineField(raw_key), line);
                self.emit(Instr::Pop, line);

                for sub in exprs {
                    self.compile_expr(sub)?;
                }
                self.emit(Instr::Call(exprs.len() as u16 + 1), line);
            }
            ExprKind::Yield { arg, delegate } => {
                match arg {
                    Some(a) => self.compile_expr(a)?,
                    None => self.emit(Instr::Undefined, line),
                }
                if *delegate && !self.f().kind.is_async() {
                    self.emit(Instr::DelegateStart, line);
                    self.emit(Instr::Undefined, line);
                    self.emit(Instr::DelegateStep, line);
                } else if *delegate {
                    // `yield*` drives an inner iterator, forwarding each of its
                    // values outwards and taking its return value as the result.
                    self.emit(Instr::IterStart, line);
                    // The first `next` is passed `undefined`; afterwards it
                    // receives whatever the consumer sent in.
                    self.emit(Instr::Undefined, line);
                    let top = self.f().builder.here();
                    let done = self.emit_jump(Instr::IterDelegate, line);
                    self.emit(Instr::Yield, line);
                    self.emit(Instr::Jump(top), line);
                    self.f().builder.patch(done);
                    // The inner iterator's return value is the result; drop the
                    // handle from under it.
                    self.emit(Instr::Swap, line);
                    self.emit(Instr::Pop, line);
                } else {
                    self.emit(Instr::Yield, line);
                }
            }
            ExprKind::Await(inner) => {
                self.compile_expr(inner)?;
                self.emit(Instr::Await, line);
            }
            ExprKind::SuperMember { property } => match property {
                MemberKey::Static(n) | MemberKey::Private(n) => {
                    let idx = self.string_const(n);
                    self.emit(Instr::GetSuperProp(idx), line);
                }
                MemberKey::Computed(k) => {
                    self.compile_expr(k)?;
                    self.emit(Instr::GetSuperPropDyn, line);
                }
            },
            ExprKind::SuperCall(args) => {
                // `super(...args)` with a spread builds the list as an array
                // first, which the plain form does not need.
                if args.iter().any(|a| a.spread) {
                    self.compile_spread_args(args, line)?;
                    self.emit(Instr::SuperCallSpread, line);
                } else {
                    for a in args {
                        self.compile_expr(&a.expr)?;
                    }
                    self.emit(Instr::SuperCall(args.len() as u16), line);
                }
                // Binding precedes field initialization. A throwing or
                // repeated super() never reaches this code. An arrow uses
                // its enclosing constructor's lexical initializer.
                self.emit(Instr::This, line);
                if let Some(slot) = self
                    .stack
                    .iter()
                    .rev()
                    .find(|f| !f.is_arrow)
                    .and_then(|f| f.super_initializer.clone())
                {
                    self.emit(Instr::Dup, line);
                    self.emit_lexical_read(&slot, line, false);
                    self.emit(Instr::CallMethod(0), line);
                    self.emit(Instr::Pop, line);
                }
            }
            ExprKind::PrivateName(name) => {
                // Only reachable as the left operand of `in`, which the binary
                // case rewrites; on its own it is a syntax error.
                self.emit_private_load(name, line)?;
            }
            ExprKind::ImportCall { specifier, options } => {
                self.compile_expr(specifier)?;
                match options {
                    Some(o) => self.compile_expr(o)?,
                    None => self.emit(Instr::Undefined, line),
                }
                self.emit(Instr::ImportCall, line);
            }
        }
        Ok(())
    }

    fn compile_unary(&mut self, op: UnaryOp, arg: &Expr, line: u32) -> CompileResult<()> {
        match op {
            UnaryOp::Delete => {
                match &arg.kind {
                    ExprKind::Ident(name) => {
                        // Delete the reference without reading it (a getter
                        // or an unresolvable identifier must not be evaluated).
                        let key = self.string_const(name);
                        let mut finish = None;
                        if self.in_dynamic_scope() || self.f().in_with {
                            self.emit(Instr::HasWithBinding(key), line);
                            self.emit(Instr::Dup, line);
                            let outer = self.emit_jump(Instr::JumpIfFalse, line);
                            self.emit(Instr::DeleteProp(key), line);
                            finish = Some(self.emit_jump(Instr::Jump, line));
                            self.f().builder.patch(outer);
                            self.emit(Instr::Pop, line);
                        }
                        if self.resolve(name).is_some() {
                            self.emit(Instr::False, line)
                        } else {
                            self.emit(Instr::DeleteGlobalBinding(key), line)
                        }
                        if let Some(end) = finish {
                            self.f().builder.patch(end);
                        }
                    }
                    ExprKind::Member {
                        object, property, ..
                    } => {
                        self.compile_expr(object)?;
                        match property {
                            MemberKey::Static(n) => {
                                let idx = self.string_const(n);
                                self.emit(Instr::DeleteProp(idx), line);
                            }
                            MemberKey::Computed(k) => {
                                self.compile_expr(k)?;
                                self.emit(Instr::DeletePropDyn, line);
                            }
                            MemberKey::Private(_) => {
                                return self.error("a private member cannot be deleted", arg.span)
                            }
                        }
                    }
                    // `delete a?.b.c` short-circuits to `true` when the chain
                    // stops early, so the delete itself is the last link.
                    ExprKind::OptionalChain(inner) => {
                        return self.compile_optional_delete(inner, line);
                    }
                    // `delete super.x` is always a runtime ReferenceError: the
                    // reference is valid syntax but has no deletable base.
                    ExprKind::SuperMember { .. } => {
                        let idx = self
                            .string_const(&self.intern.intern("cannot delete a 'super' property"));
                        self.emit(Instr::ThrowReference(idx), line);
                    }
                    // A non-reference operand is evaluated for effects.
                    _ => {
                        self.compile_expr(arg)?;
                        self.emit(Instr::Pop, line);
                        self.emit(Instr::True, line);
                    }
                }
                return Ok(());
            }
            UnaryOp::Typeof => {
                // `typeof undeclared` must not throw, so an identifier operand
                // reads through the non-throwing global accessor.
                if let ExprKind::Ident(name) = &arg.kind {
                    if self.f().in_initializer && name.equals(&self.intern.intern("arguments")) {
                        return self.error("arguments in a class field initializer", arg.span);
                    }
                    if self.resolve(name).is_none() {
                        let idx = self.string_const(name);
                        if self.in_dynamic_scope() {
                            // A `with` object or a direct `eval` may have put
                            // the name there while this was running, so the
                            // scope chain is asked before the global -- and
                            // only asked, since `typeof` must not throw.
                            self.emit(Instr::HasWithBinding(idx), line);
                            self.emit(Instr::Dup, line);
                            let to_global = self.emit_jump(Instr::JumpIfFalse, line);
                            self.emit(Instr::GetResolvedWith(idx), line);
                            let to_end = self.emit_jump(Instr::Jump, line);
                            self.f().builder.patch(to_global);
                            self.emit(Instr::Pop, line);
                            self.emit(Instr::GetGlobalOrUndefined(idx), line);
                            self.f().builder.patch(to_end);
                        } else {
                            self.emit(Instr::GetGlobalOrUndefined(idx), line);
                        }
                        self.emit(Instr::TypeOf, line);
                        return Ok(());
                    }
                }
            }
            _ => {}
        }

        self.compile_expr(arg)?;
        let instr = match op {
            UnaryOp::Neg => Instr::Neg,
            UnaryOp::Pos => Instr::ToNumber,
            UnaryOp::Not => Instr::Not,
            UnaryOp::BitNot => Instr::BitNot,
            UnaryOp::Typeof => Instr::TypeOf,
            UnaryOp::Void => Instr::Void,
            UnaryOp::Delete => unreachable!("handled above"),
        };
        self.emit(instr, line);
        Ok(())
    }

    fn compile_update(
        &mut self,
        increment: bool,
        prefix: bool,
        arg: &Expr,
        line: u32,
    ) -> CompileResult<()> {
        // `x++` has to yield the numeric value of the operand *before* the
        // update, which is `ToNumeric(old)` rather than `old` itself.
        match &arg.kind {
            ExprKind::Ident(name) if !self.dynamic_reference(name) => {
                // Postfix keeps a copy of the old value beneath the new one;
                // prefix keeps a copy of the new one. Either way the store
                // consumes the top and the survivor is the result.
                self.emit_load(name, line);
                self.emit(Instr::ToNumeric, line);
                if !prefix {
                    self.emit(Instr::Dup, line);
                }
                self.emit(Instr::Step(increment), line);
                if prefix {
                    self.emit(Instr::Dup, line);
                }
                self.emit_store(name, line, arg.span)?;
                Ok(())
            }
            ExprKind::Ident(_) | ExprKind::Member { .. } | ExprKind::SuperMember { .. } => {
                self.compile_ref(arg)?;
                self.compile_ref_load(arg, line)?;
                self.emit(Instr::ToNumeric, line);
                if prefix {
                    // The result is the stepped value, which the store leaves.
                    self.emit(Instr::Step(increment), line);
                    self.compile_ref_store(arg, line, true)?;
                } else {
                    // The result is the value from before the step, so a copy
                    // of it goes underneath the reference and stays there.
                    self.emit(Instr::Dup, line);
                    match self.ref_width(arg) {
                        0 => {}
                        1 => self.emit(Instr::Rot3, line),
                        _ => self.emit(Instr::Rot4, line),
                    }
                    self.emit(Instr::Step(increment), line);
                    self.compile_ref_store(arg, line, false)?;
                }
                Ok(())
            }
            _ => self.error("invalid increment or decrement target", arg.span),
        }
    }

    fn compile_member_load(&mut self, key: &MemberKey, line: u32) -> CompileResult<()> {
        match key {
            MemberKey::Static(n) => {
                let idx = self.string_const(n);
                self.emit(Instr::GetProp(idx), line);
            }
            MemberKey::Computed(e) => {
                self.compile_expr(e)?;
                self.emit(Instr::GetPropDyn, line);
            }
            MemberKey::Private(n) => {
                // The private name is a value in scope; reading through it
                // throws when the object does not carry the field.
                self.emit_private_load(n, line)?;
                self.emit(Instr::GetPrivate, line);
            }
        }
        Ok(())
    }

    /// Store into a member whose object and value are already on the stack as
    /// `object, value`.
    fn compile_member_store_raw(&mut self, key: &MemberKey, line: u32) -> CompileResult<()> {
        match key {
            MemberKey::Private(n) => {
                // `SetPrivate` wants `object, name, value`; the stack holds
                // `object, value`, so the name is pushed and swapped under it.
                self.emit_private_load(n, line)?;
                self.emit(Instr::Swap, line);
                self.emit(Instr::SetPrivate, line);
            }
            MemberKey::Static(n) => {
                let idx = self.string_const(n);
                self.emit(Instr::SetProp(idx), line);
            }
            MemberKey::Computed(e) => {
                // The key has to be evaluated before the value in source order,
                // so a computed store re-evaluates it here only for the simple
                // paths that reach this helper.
                self.compile_expr(e)?;
                self.emit(Instr::Swap, line);
                self.emit(Instr::SetPropDyn, line);
            }
        }
        Ok(())
    }

    /// `[o.x] = v`: the value is on the stack, so evaluate the reference and
    /// store into it.
    fn compile_member_store(&mut self, e: &Expr, line: u32) -> CompileResult<()> {
        let ExprKind::Member {
            object, property, ..
        } = &e.kind
        else {
            return self.error("invalid assignment target", e.span);
        };
        // The value is already on the stack; pushing the object above it and
        // swapping gives `object, value`, which the store consumes entirely.
        self.compile_expr(object)?;
        self.emit(Instr::Swap, line);
        self.compile_member_store_raw(property, line)
    }

    fn compile_assign(
        &mut self,
        op: AssignOp,
        target: &AssignTarget,
        value: &Expr,
        line: u32,
        start: u32,
    ) -> CompileResult<()> {
        // A parenthesized identifier is a reference, but not an IdentifierRef
        // for anonymous function name inference. Its span starts after the cover.
        let infer = matches!(target, AssignTarget::Simple(t) if t.span.start==start)
            && is_anonymous_function(value);
        if let Some(logical) = op.logical() {
            // `a ||= b` only assigns when the short circuit does not fire.
            let AssignTarget::Simple(t) = target else {
                return self.error("invalid assignment target", value.span);
            };
            self.compile_read_target(t, line)?;
            let patch = match logical {
                LogicalOp::And => self.emit_jump(Instr::JumpIfFalseKeep, line),
                LogicalOp::Or => self.emit_jump(Instr::JumpIfTrueKeep, line),
                LogicalOp::Coalesce => self.emit_jump(Instr::JumpIfNotNullishKeep, line),
            };
            let name = match &t.kind {
                ExprKind::Ident(name) if infer => Some(name),
                _ => None,
            };
            self.compile_named_value(value, name, line)?;
            self.compile_write_target(t, line)?;
            // A skipped assignment still has a reference beneath the result.
            let width = self.ref_width(t);
            if width == 0 {
                self.f().builder.patch(patch);
            } else {
                let end = self.emit_jump(Instr::Jump, line);
                self.f().builder.patch(patch);
                for _ in 0..width {
                    self.emit(Instr::Swap, line);
                    self.emit(Instr::Pop, line);
                }
                self.f().builder.patch(end);
            }
            return Ok(());
        }

        match op.binary() {
            Some(bin) => {
                let AssignTarget::Simple(t) = target else {
                    return self.error("invalid assignment target", value.span);
                };
                self.compile_read_target(t, line)?;
                self.compile_expr(value)?;
                let instr = match bin {
                    BinaryOp::Add => Instr::Add,
                    BinaryOp::Sub => Instr::Sub,
                    BinaryOp::Mul => Instr::Mul,
                    BinaryOp::Div => Instr::Div,
                    BinaryOp::Mod => Instr::Mod,
                    BinaryOp::Pow => Instr::Pow,
                    BinaryOp::Shl => Instr::Shl,
                    BinaryOp::Shr => Instr::Shr,
                    BinaryOp::UShr => Instr::UShr,
                    BinaryOp::BitAnd => Instr::BitAnd,
                    BinaryOp::BitOr => Instr::BitOr,
                    BinaryOp::BitXor => Instr::BitXor,
                    _ => unreachable!("not a compound assignment operator"),
                };
                self.emit(instr, line);
                self.compile_write_target(t, line)
            }
            None => {
                // Plain `=`. The target's object, and the key of a computed
                // member, are evaluated before the value -- both because the
                // language says so and because the store expects to find them
                // beneath it, which is the layout the compound path leaves.
                if let AssignTarget::Simple(t) = target {
                    self.compile_ref(t)?;
                }
                let name = match target {
                    AssignTarget::Simple(t) if infer => match &t.kind {
                        ExprKind::Ident(name) => Some(name),
                        _ => None,
                    },
                    _ => None,
                };
                self.compile_named_value(value, name, line)?;
                match target {
                    AssignTarget::Simple(t) => self.compile_write_target(t, line),
                    AssignTarget::Pattern(p) => {
                        // The assignment's own value is the right-hand side, so
                        // keep a copy for the expression result.
                        self.emit(Instr::Dup, line);
                        self.bind_pattern(p, false, line)?;
                        Ok(())
                    }
                }
            }
        }
    }

    /// Read an assignment target, leaving its current value on the stack.
    /// Whether a callee is the bare identifier `eval`, which is what makes an
    /// eval direct.
    fn is_direct_eval(&self, callee: &Expr) -> bool {
        matches!(&callee.kind, ExprKind::Ident(n) if n.eq_str("eval"))
    }

    /// Record every binding visible here, so the evaluated code can be compiled
    /// against them and handed their cells.
    fn capture_eval_scope(&mut self) -> ConstIndex {
        use crate::bytecode::EvalSlot;
        // Innermost first, so a shadowed name keeps the nearer binding.
        let mut names: Vec<(JsStr, bool)> = Vec::new();
        let mut seen: HashSet<usize> = HashSet::new();
        let caller = self.stack.len() - 1;
        for level in (0..self.stack.len()).rev() {
            for scope in self.stack[level].scopes.iter().rev() {
                for name in &scope.order {
                    if seen.insert(name_key(name)) {
                        names.push((name.clone(), level == caller));
                    }
                }
            }
        }

        // An arrow has no `arguments` of its own, so its parameter scope places
        // no restriction on the name.
        let in_parameters = self.f().in_parameters && !self.f().is_arrow;
        let mut out: Vec<(JsStr, EvalSlot, BindingRole)> = Vec::new();
        for (name, in_caller) in names {
            // Resolving here forces an upvalue where the binding belongs to an
            // enclosing function, which is what makes its cell reachable.
            if let Some(b) = self.resolve(&name) {
                let role = match b.kind {
                    BindingKind::Const => BindingRole::Const,
                    BindingKind::SelfName => BindingRole::SelfName,
                    // Only the calling function's own `var`s and parameters
                    // are its variable environment; a binding further out is a
                    // different scope that a `var` here must not reach into.
                    BindingKind::Var | BindingKind::Param if in_caller => BindingRole::VarEnv,
                    _ => BindingRole::Mutable,
                };
                match b.storage {
                    Storage::Boxed(slot) => out.push((name, EvalSlot::Boxed(slot), role)),
                    Storage::Upvalue(slot) => out.push((name, EvalSlot::Upvalue(slot), role)),
                    // Every binding is boxed when a direct `eval` is present,
                    // so a plain local here would be a compiler bug.
                    Storage::Local(_) => {}
                }
            }
        }
        let mut lexicals = Vec::new();
        for scope in self.f().scopes.iter().rev() {
            for name in &scope.order {
                let key = name_key(name);
                let lexical = scope.names.get(&key).is_some_and(|b| b.kind.has_tdz());
                if lexical && !scope.catch_params.contains(&key) {
                    lexicals.push(name.clone());
                }
            }
        }
        let index = self.f().eval_scopes.len() as ConstIndex;
        let allows_new_target = self.f().allows_new_target;
        let in_initializer = self.f().in_initializer;
        self.f().eval_scopes.push(crate::bytecode::EvalScope {
            allows_new_target,
            in_initializer,
            bindings: out,
            lexicals,
            in_parameters,
        });
        index
    }

    fn compile_read_target(&mut self, t: &Expr, line: u32) -> CompileResult<()> {
        self.compile_ref(t)?;
        self.compile_ref_load(t, line)
    }

    /// Push the parts of an assignment target that the store will consume: the
    /// object, and the key of a computed member.
    ///
    /// They are evaluated here, before the value, because that is the order the
    /// language specifies, and once, because evaluating a key twice would run
    /// its side effects twice.
    fn dynamic_reference(&mut self, name: &JsStr) -> bool {
        self.f().in_with
            || (self.in_dynamic_scope()
                && matches!(
                    self.resolve(name).map(|b| b.storage),
                    None | Some(Storage::Upvalue(_))
                ))
    }

    fn compile_ref(&mut self, t: &Expr) -> CompileResult<()> {
        match &t.kind {
            ExprKind::Ident(name) if self.dynamic_reference(name) => {
                // Save the actual environment object (or the lexical sentinel)
                // before any getter, conversion or RHS can change the chain.
                let idx = self.string_const(name);
                self.emit(Instr::HasWithBinding(idx), t.span.line);
            }
            ExprKind::Member {
                object, property, ..
            } => {
                self.compile_expr(object)?;
                if let MemberKey::Computed(k) = property {
                    self.compile_expr(k)?;
                }
            }
            // `super.x` has no object to push: the home object supplies it.
            ExprKind::SuperMember {
                property: MemberKey::Computed(k),
            } => self.compile_expr(k)?,
            _ => {}
        }
        Ok(())
    }

    /// How many stack slots [`Self::compile_ref`] left behind.
    fn ref_width(&mut self, t: &Expr) -> usize {
        match &t.kind {
            ExprKind::Ident(name) if self.dynamic_reference(name) => 1,
            ExprKind::Member { property, .. } => match property {
                MemberKey::Computed(_) => 2,
                _ => 1,
            },
            ExprKind::SuperMember {
                property: MemberKey::Computed(_),
            } => 1,
            _ => 0,
        }
    }

    /// With the reference on the stack, push the value it names and leave the
    /// reference beneath it for the store that follows.
    fn compile_ref_load(&mut self, t: &Expr, line: u32) -> CompileResult<()> {
        match &t.kind {
            ExprKind::Ident(name) if self.dynamic_reference(name) => {
                let idx = self.string_const(name);
                self.emit(Instr::Dup, line);
                let lexical = self.emit_jump(Instr::JumpIfFalse, line);
                self.emit(Instr::Dup, line);
                self.emit(Instr::GetProp(idx), line);
                let done = self.emit_jump(Instr::Jump, line);
                self.f().builder.patch(lexical);
                self.emit_lexical_read(name, line, false);
                self.f().builder.patch(done);
                Ok(())
            }
            ExprKind::Ident(name) => {
                self.emit_load(name, line);
                Ok(())
            }
            ExprKind::Member { property, .. } => {
                match property {
                    MemberKey::Static(n) => {
                        let idx = self.string_const(n);
                        self.emit(Instr::Dup, line);
                        self.emit(Instr::GetProp(idx), line);
                    }
                    MemberKey::Computed(_) => {
                        self.emit(Instr::DupReference, line);
                        self.emit(Instr::GetPropDyn, line);
                    }
                    MemberKey::Private(n) => {
                        // The name is a binding, so reading it again at the
                        // store costs nothing and has no side effects.
                        self.emit(Instr::Dup, line);
                        self.emit_private_load(n, line)?;
                        self.emit(Instr::GetPrivate, line);
                    }
                }
                Ok(())
            }
            ExprKind::SuperMember { property } => match property {
                MemberKey::Static(name) => {
                    let idx = self.string_const(name);
                    self.emit(Instr::GetSuperProp(idx), line);
                    Ok(())
                }
                MemberKey::Computed(_) => {
                    self.emit(Instr::Dup, line);
                    self.emit(Instr::GetSuperPropDyn, line);
                    Ok(())
                }
                MemberKey::Private(_) => self.error("a private name has no 'super' form", t.span),
            },
            _ => self.error("invalid assignment target", t.span),
        }
    }

    /// Store the value on the stack into an assignment target, leaving the value
    /// as the expression's result.
    fn compile_write_target(&mut self, t: &Expr, line: u32) -> CompileResult<()> {
        self.compile_ref_store(t, line, true)
    }

    /// Store the value on top of the stack through the reference beneath it.
    ///
    /// `keep` says whether to leave the stored value behind, which an
    /// assignment expression needs and a `++` statement does not.
    fn compile_ref_store(&mut self, t: &Expr, line: u32, keep: bool) -> CompileResult<()> {
        match &t.kind {
            ExprKind::Ident(name) if self.dynamic_reference(name) => {
                let idx = self.string_const(name);
                if keep {
                    self.emit(Instr::Dup, line);
                    self.emit(Instr::Rot3, line);
                }
                self.emit(Instr::Swap, line);
                self.emit(Instr::Dup, line);
                let lexical = self.emit_jump(Instr::JumpIfFalse, line);
                self.emit(Instr::SetResolvedWith(idx), line);
                let done = self.emit_jump(Instr::Jump, line);
                self.f().builder.patch(lexical);
                self.emit(Instr::Pop, line);
                self.emit_lexical_write(name, line, t.span, false)?;
                self.f().builder.patch(done);
                Ok(())
            }
            ExprKind::Ident(name) => {
                if keep {
                    self.emit(Instr::Dup, line);
                }
                self.emit_store(name, line, t.span)
            }
            ExprKind::Member { property, .. } => {
                match property {
                    MemberKey::Static(n) => {
                        let idx = self.string_const(n);
                        let instr = if keep {
                            Instr::SetPropKeepValue(idx)
                        } else {
                            Instr::SetProp(idx)
                        };
                        self.emit(instr, line);
                    }
                    MemberKey::Computed(_) => {
                        let instr = if keep {
                            Instr::SetPropDynKeepValue
                        } else {
                            Instr::SetPropDyn
                        };
                        self.emit(instr, line);
                    }
                    MemberKey::Private(n) => {
                        // `SetPrivate` wants `object, name, value`, and the
                        // name is a binding rather than an expression.
                        if keep {
                            self.emit(Instr::Dup, line);
                            self.emit(Instr::Rot3, line);
                        }
                        self.emit_private_load(n, line)?;
                        self.emit(Instr::Swap, line);
                        self.emit(Instr::SetPrivate, line);
                    }
                }
                Ok(())
            }
            ExprKind::SuperMember { property } => {
                match property {
                    MemberKey::Static(name) => {
                        if keep {
                            self.emit(Instr::Dup, line);
                        }
                        let idx = self.string_const(name);
                        self.emit(Instr::SetSuperProp(idx), line);
                    }
                    MemberKey::Computed(_) => {
                        // The key is already beneath the value.
                        if keep {
                            self.emit(Instr::Dup, line);
                            self.emit(Instr::Rot3, line);
                        }
                        self.emit(Instr::SetSuperPropDyn, line);
                    }
                    MemberKey::Private(_) => {
                        return self.error("a private name has no 'super' form", t.span)
                    }
                }
                Ok(())
            }
            _ => self.error("invalid assignment target", t.span),
        }
    }

    /// Store the value on the stack into `super.x`, consuming it.
    fn compile_super_store(&mut self, property: &MemberKey, line: u32) -> CompileResult<()> {
        match property {
            MemberKey::Static(name) => {
                let idx = self.string_const(name);
                self.emit(Instr::SetSuperProp(idx), line);
            }
            MemberKey::Computed(e) => {
                // The instruction wants `key, value`, so the key is computed
                // beneath the value that is already on the stack.
                self.compile_expr(e)?;
                self.emit(Instr::Swap, line);
                self.emit(Instr::SetSuperPropDyn, line);
            }
            MemberKey::Private(_) => {}
        }
        Ok(())
    }

    /// Store into an assignment target that appears as a `for...of` head.
    fn compile_assign_target_store(&mut self, t: &AssignTarget, line: u32) -> CompileResult<()> {
        match t {
            AssignTarget::Simple(e) => match &e.kind {
                ExprKind::Ident(name) => self.emit_store(name, line, e.span),
                ExprKind::Member { .. } => self.compile_member_store(e, line),
                ExprKind::SuperMember { property } => self.compile_super_store(property, line),
                _ => self.error("invalid assignment target", e.span),
            },
            AssignTarget::Pattern(p) => self.bind_pattern(p, false, line),
        }
    }

    fn compile_call(&mut self, callee: &Expr, args: &[Argument], line: u32) -> CompileResult<()> {
        let spread = args.iter().any(|a| a.spread);

        // `(a?.b)()` ends the chain at the parentheses but keeps the reference,
        // so the call still has `a` as its receiver.
        if let ExprKind::OptionalChain(inner) = &callee.kind {
            if let ExprKind::Member {
                object,
                property,
                optional,
            } = &inner.kind
            {
                let mut shorts = Vec::new();
                self.compile_chain_link(object, &mut shorts)?;
                if *optional {
                    shorts.push(self.emit_jump(Instr::JumpIfNullishKeep, line));
                }
                self.emit(Instr::Dup, line);
                self.compile_member_load(property, line)?;
                let to_args = self.emit_jump(Instr::Jump, line);
                // A short circuit leaves the nullish base as the receiver
                // and `undefined` as the callee, which the call rejects.
                for p in shorts {
                    self.f().builder.patch(p);
                }
                self.emit(Instr::Undefined, line);
                self.f().builder.patch(to_args);
                if spread {
                    self.compile_spread_args(args, line)?;
                    self.emit(Instr::CallMethodSpread, line);
                    return Ok(());
                }
                for a in args {
                    self.compile_expr(&a.expr)?;
                }
                self.emit(Instr::CallMethod(args.len() as u16), line);
                return Ok(());
            }
        }

        // A call to the bare name `eval` is a *direct* eval: the evaluated code
        // runs in this scope, so the scope it can see travels with the call.
        if self.is_direct_eval(callee) {
            self.emit_load(&self.intern.intern("eval"), line);
            if spread {
                self.compile_spread_args(args, line)?;
            } else {
                for a in args {
                    self.compile_expr(&a.expr)?;
                }
            }
            let scope = self.capture_eval_scope();
            self.emit(
                Instr::DirectEval {
                    scope,
                    spread,
                    argc: args.len() as u16,
                },
                line,
            );
            return Ok(());
        }
        // `super.m()` is a method call whose receiver is `this`, not the
        // super base.
        if let ExprKind::SuperMember { property } = &callee.kind {
            self.emit(Instr::This, line);
            match property {
                MemberKey::Static(n) | MemberKey::Private(n) => {
                    let idx = self.string_const(n);
                    self.emit(Instr::GetSuperProp(idx), line);
                }
                MemberKey::Computed(k) => {
                    self.compile_expr(k)?;
                    self.emit(Instr::GetSuperPropDyn, line);
                }
            }
            for a in args {
                self.compile_expr(&a.expr)?;
            }
            self.emit(Instr::CallMethod(args.len() as u16), line);
            return Ok(());
        }

        // A method call passes the object as `this`.
        if let ExprKind::Member {
            object, property, ..
        } = &callee.kind
        {
            self.compile_expr(object)?;
            self.emit(Instr::Dup, line);
            self.compile_member_load(property, line)?;
            if spread {
                self.compile_spread_args(args, line)?;
                self.emit(Instr::CallMethodSpread, line);
            } else {
                for a in args {
                    self.compile_expr(&a.expr)?;
                }
                self.emit(Instr::CallMethod(args.len() as u16), line);
            }
            return Ok(());
        }

        // Calling a name that a `with` object supplies passes that object as
        // the receiver, which is the one place `with` changes `this`.
        if self.f().in_with {
            if let ExprKind::Ident(name) = &callee.kind {
                let idx = self.string_const(name);
                self.emit(Instr::HasWithBinding(idx), line);
                self.emit(Instr::Dup, line);
                let local = self.emit_jump(Instr::JumpIfFalse, line);
                self.emit(Instr::Dup, line);
                self.emit(Instr::GetResolvedWith(idx), line);
                let end = self.emit_jump(Instr::Jump, line);
                self.f().builder.patch(local);
                // The unresolved receiver is undefined, retained for the call.
                self.emit_lexical_read(name, line, false);
                self.f().builder.patch(end);
                if spread {
                    self.compile_spread_args(args, line)?;
                    self.emit(Instr::CallMethodSpread, line);
                } else {
                    for a in args {
                        self.compile_expr(&a.expr)?;
                    }
                    self.emit(Instr::CallMethod(args.len() as u16), line);
                }
                return Ok(());
            }
        }

        self.compile_expr(callee)?;
        if spread {
            self.compile_spread_args(args, line)?;
            self.emit(Instr::CallSpread, line);
        } else {
            for a in args {
                self.compile_expr(&a.expr)?;
            }
            self.emit(Instr::Call(args.len() as u16), line);
        }
        Ok(())
    }

    /// Build an argument list as an array, for a call with a spread element.
    fn compile_spread_args(&mut self, args: &[Argument], line: u32) -> CompileResult<()> {
        self.emit(Instr::NewArray, line);
        for a in args {
            self.compile_expr(&a.expr)?;
            if a.spread {
                self.emit(Instr::ArraySpread, line);
            } else {
                self.emit(Instr::ArrayPush, line);
            }
        }
        Ok(())
    }

    /// Compile an optional chain, routing every `?.` short circuit to a single
    /// `undefined` result.
    /// `delete` applied to an optional chain: a chain that short-circuits
    /// deletes nothing and reports success.
    fn compile_optional_delete(&mut self, e: &Expr, line: u32) -> CompileResult<()> {
        let ExprKind::Member {
            object, property, ..
        } = &e.kind
        else {
            // Not a member at the end of the chain: evaluate and report true,
            // which is what `delete` of a non-reference does.
            self.compile_optional_chain(e, line)?;
            self.emit(Instr::Pop, line);
            self.emit(Instr::True, line);
            return Ok(());
        };
        let mut shorts = Vec::new();
        self.compile_chain_link(object, &mut shorts)?;
        if matches!(&e.kind, ExprKind::Member { optional: true, .. }) {
            shorts.push(self.emit_jump(Instr::JumpIfNullishKeep, line));
        }
        match property {
            MemberKey::Static(n) => {
                let idx = self.string_const(n);
                self.emit(Instr::DeleteProp(idx), line);
            }
            MemberKey::Computed(k) => {
                self.compile_expr(k)?;
                self.emit(Instr::DeletePropDyn, line);
            }
            MemberKey::Private(_) => {
                return self.error("a private member cannot be deleted", e.span)
            }
        }
        if shorts.is_empty() {
            return Ok(());
        }
        let to_end = self.emit_jump(Instr::Jump, line);
        for p in shorts {
            self.f().builder.patch(p);
        }
        // A short circuit deletes nothing and reports success; the nullish
        // base is still on the stack.
        self.emit(Instr::Pop, line);
        self.emit(Instr::True, line);
        self.f().builder.patch(to_end);
        Ok(())
    }

    fn compile_optional_chain(&mut self, e: &Expr, line: u32) -> CompileResult<()> {
        let mut shorts = Vec::new();
        self.compile_chain_link(e, &mut shorts)?;
        if shorts.is_empty() {
            return Ok(());
        }
        let to_end = self.emit_jump(Instr::Jump, line);
        for p in shorts {
            self.f().builder.patch(p);
        }
        // The short-circuit path still has the nullish base on the stack.
        self.emit(Instr::Pop, line);
        self.emit(Instr::Undefined, line);
        self.f().builder.patch(to_end);
        Ok(())
    }

    fn compile_chain_link(
        &mut self,
        e: &Expr,
        shorts: &mut Vec<crate::bytecode::Patch>,
    ) -> CompileResult<()> {
        let line = e.span.line;
        match &e.kind {
            ExprKind::Member {
                object,
                property,
                optional,
            } => {
                self.compile_chain_link(object, shorts)?;
                if *optional {
                    shorts.push(self.emit_jump(Instr::JumpIfNullishKeep, line));
                }
                self.compile_member_load(property, line)
            }
            ExprKind::Call {
                callee,
                args,
                optional,
            } => {
                let reference = match &callee.kind {
                    ExprKind::OptionalChain(inner) if *optional => &inner.kind,
                    kind => kind,
                };
                let method = match reference {
                    ExprKind::Member {
                        object,
                        property,
                        optional: guard,
                    } => {
                        self.compile_chain_link(object, shorts)?;
                        if *guard {
                            shorts.push(self.emit_jump(Instr::JumpIfNullishKeep, line));
                        }
                        self.emit(Instr::Dup, line);
                        self.compile_member_load(property, line)?;
                        true
                    }
                    ExprKind::SuperMember { .. } => {
                        self.emit(Instr::This, line);
                        self.compile_expr(callee)?;
                        true
                    }
                    _ => {
                        self.compile_chain_link(callee, shorts)?;
                        false
                    }
                };
                if *optional {
                    if method {
                        // On a nullish call discard the function, leaving only
                        // the receiver for the shared short-circuit epilogue.
                        let invoke = self.emit_jump(Instr::JumpIfNotNullishKeep, line);
                        shorts.push(self.emit_jump(Instr::Jump, line));
                        self.f().builder.patch(invoke);
                    } else {
                        shorts.push(self.emit_jump(Instr::JumpIfNullishKeep, line));
                    }
                }
                if args.iter().any(|a| a.spread) {
                    self.compile_spread_args(args, line)?;
                    self.emit(
                        if method {
                            Instr::CallMethodSpread
                        } else {
                            Instr::CallSpread
                        },
                        line,
                    );
                } else {
                    for a in args {
                        self.compile_expr(&a.expr)?;
                    }
                    let n = args.len() as u16;
                    self.emit(
                        if method {
                            Instr::CallMethod(n)
                        } else {
                            Instr::Call(n)
                        },
                        line,
                    );
                }
                Ok(())
            }
            _ => self.compile_expr(e),
        }
    }

    fn compile_object_literal(&mut self, props: &[PropertyDef], line: u32) -> CompileResult<()> {
        // Small object maps otherwise grow one entry at a time. Keep
        // this a bounded hint: spreads and repeated keys may differ.
        self.emit(
            if props.len() > 1 {
                Instr::ObjectLiteral(props.len().min(16) as u8)
            } else {
                Instr::NewObject
            },
            line,
        );
        for p in props {
            match p {
                PropertyDef::Spread(e) => {
                    self.compile_expr(e)?;
                    self.emit(Instr::ObjectSpread, line);
                }
                // `{__proto__: v}` names the prototype rather than a
                // property. Only this spelling does: a shorthand, a method and
                // a computed key all define an ordinary property.
                PropertyDef::Property {
                    key: PropertyKey::Ident(n) | PropertyKey::String(n),
                    value,
                    kind: PropertyKind::Init,
                    shorthand: false,
                } if n.eq_str("__proto__") => {
                    self.compile_expr(value)?;
                    self.emit(Instr::SetLiteralProto, line);
                }
                PropertyDef::Property {
                    key, value, kind, ..
                } => match kind {
                    PropertyKind::Get | PropertyKind::Set => {
                        let is_getter = *kind == PropertyKind::Get;
                        match key {
                            PropertyKey::Computed(k) => {
                                self.compile_expr(k)?;
                                self.emit(Instr::ToPropertyKey, line);
                                self.compile_expr(value)?;
                                self.emit(Instr::SetHomeObjectDeep, line);
                                self.emit(Instr::DefineAccessorDyn { is_getter }, line);
                            }
                            _ => {
                                let idx = self.property_key_constant(key)?;
                                self.compile_expr(value)?;
                                self.emit(Instr::SetHomeObject, line);
                                self.emit(
                                    Instr::DefineAccessor {
                                        key: idx,
                                        is_getter,
                                    },
                                    line,
                                );
                            }
                        }
                    }
                    _ => match key {
                        PropertyKey::Computed(k) => {
                            self.compile_expr(k)?;
                            self.emit(Instr::ToPropertyKey, line);
                            self.compile_expr(value)?;
                            if method_like(value) || is_anonymous_function(value) {
                                self.emit(Instr::SetFunctionNameDyn, line);
                            }
                            if method_like(value) {
                                self.emit(Instr::SetHomeObjectDeep, line);
                            }
                            self.emit(Instr::DefineFieldDyn, line);
                        }
                        _ => {
                            let idx = self.property_key_constant(key)?;
                            self.compile_expr(value)?;
                            if is_anonymous_function(value) {
                                self.emit(Instr::SetFunctionName(idx), line);
                            }
                            // A shorthand method gets the literal as its home
                            // object, which is what `super` resolves against.
                            if method_like(value) {
                                self.emit(Instr::SetHomeObject, line);
                            }
                            self.emit(Instr::DefineField(idx), line);
                        }
                    },
                },
            }
        }
        Ok(())
    }

    /// Pool a non-computed property key as its string form.
    fn property_key_constant(&mut self, key: &PropertyKey) -> CompileResult<ConstIndex> {
        Ok(match key {
            PropertyKey::Ident(n) | PropertyKey::String(n) | PropertyKey::Private(n) => {
                self.string_const(n)
            }
            PropertyKey::Number(n) => {
                // A numeric key is its `ToString` form.
                let text = crate::num::dtoa::number_to_string(*n);
                let s = crate::string::JsString::from_str(&text);
                self.f().builder.string_constant(s)
            }
            PropertyKey::Computed(_) => {
                unreachable!("a computed key is never pooled")
            }
        })
    }

    // ---- functions and classes --------------------------------------------

    /// Compile a function and leave a closure for it on the stack.
    ///
    /// `bind_own_name` is true for a named function *expression*, whose name is
    /// bound inside its own body. A function *declaration*'s name belongs to the
    /// enclosing scope instead, and binding it again here would shadow it with
    /// an uninitialised binding.
    fn compile_function_value(
        &mut self,
        f: &Function,
        span: Span,
        bind_own_name: bool,
    ) -> CompileResult<()> {
        self.compile_function_body(f, span, bind_own_name, false, None)
    }

    fn compile_function_body(
        &mut self,
        f: &Function,
        span: Span,
        bind_own_name: bool,
        initializer: bool,
        super_initializer: Option<JsStr>,
    ) -> CompileResult<()> {
        let in_initializer = initializer || (f.is_arrow && self.f().in_initializer);
        let captured = match &f.body {
            FunctionBody::Block(b) => collect_captured_names(b),
            FunctionBody::Expr(e) => {
                let mut out = HashSet::new();
                scan_expr(e, &mut out, false);
                out
            }
        };
        // A parameter referenced by a nested function must be boxed too --
        // including by one in another parameter's initialiser, which is
        // compiled before the body and captures the parameter all the same.
        let mut captured = captured;
        for p in &f.params {
            scan_pattern(&p.pattern, &mut captured, false);
        }

        let strict = f.strict || self.strict;
        let allows_new_target = !f.is_arrow || self.f().allows_new_target;
        self.push_function(
            f.kind,
            FunctionShape {
                is_strict: strict,
                own_use_strict: f.own_use_strict,
                is_arrow: f.is_arrow,
                is_method: f.is_method,
                is_global_scope: false,
            },
            captured,
        );
        self.f().allows_new_target = allows_new_target;
        self.f().in_initializer = in_initializer;
        self.f().is_derived_constructor = f.is_derived_constructor;
        self.f().super_initializer = super_initializer;

        // A named function expression can refer to itself; the binding is the
        // function object, which `Callee` supplies.
        if bind_own_name {
            if let Some(name) = &f.name {
                self.declare(name, BindingKind::SelfName);
                self.emit(Instr::Callee, span.line);
                self.emit_init(name, span.line);
            }
        }

        // `arguments` is bound before the parameters, so a parameter of that
        // name shadows it rather than the other way round. It is only
        // materialised when the body mentions it, since building the object for
        // every call would cost an allocation per call.
        // A direct `eval` can name `arguments` without the body doing so, so
        // the object is materialised whenever one is present.
        let materialises_arguments =
            !in_initializer && !f.is_arrow && (self.has_direct_eval || self.mentions_arguments(f));
        if materialises_arguments {
            let name = self.intern.intern("arguments");
            self.declare(&name, BindingKind::Var);
            self.emit(Instr::Arguments, span.line);
            self.emit_init(&name, span.line);
        }

        // A parameter name may repeat only in a sloppy function whose
        // parameter list is simple, where the last of them wins.
        let simple = f
            .params
            .iter()
            .all(|p| !p.rest && matches!(p.pattern, Pattern::Ident(_)));
        if !simple || f.strict || f.is_arrow || f.is_method {
            let mut seen = Vec::new();
            for p in &f.params {
                let mut names = Vec::new();
                pattern_binding_names(&p.pattern, &mut names);
                for n in names {
                    let key = name_key(&n);
                    if seen.contains(&key) {
                        return self
                            .error("Duplicate parameter name not allowed in this context", span);
                    }
                    seen.push(key);
                }
            }
        }

        // A parameter list that contains an expression -- a default, or a
        // computed key in a pattern -- can observe the others being created:
        // every name exists before the first initialiser runs, in its dead
        // zone, so an initialiser naming a later parameter throws rather than
        // reaching a global of that name. The list also gives the body its own
        // variable environment, which `hoist_declarations` sets up.
        let has_expressions = f.params.iter().any(|p| pattern_has_expression(&p.pattern));
        self.f().params_have_expressions = has_expressions;
        let param_kind = if has_expressions {
            BindingKind::Let
        } else {
            BindingKind::Param
        };

        // Sloppy code with a simple parameter list shares each argument with
        // its parameter: the `arguments` object holds the parameters' own
        // cells, so every parameter needs one.
        let mapped = simple && !f.strict && materialises_arguments;
        self.f().box_params = mapped;

        // Parameters occupy the first slots.
        for p in &f.params {
            self.declare_pattern(&p.pattern, param_kind)?;
        }
        if mapped {
            // The slots the `arguments` object shares, in parameter order. A
            // repeated name maps the later parameter, as the binding does.
            let mut slots: Vec<SlotIndex> = f
                .params
                .iter()
                .map(|p| match &p.pattern {
                    Pattern::Ident(n) => match self.lookup_local(n).map(|b| b.storage) {
                        Some(Storage::Boxed(i)) => i,
                        _ => unreachable!("a mapped parameter is boxed"),
                    },
                    _ => unreachable!("a mapped parameter list is simple"),
                })
                .collect();
            // A repeated name is one binding, which the last of them owns; the
            // earlier indices are left out of the map.
            for i in 0..slots.len() {
                if slots[i + 1..].contains(&slots[i]) {
                    slots[i] = SlotIndex::MAX;
                }
            }
            self.f().mapped_args = slots;
            self.f().box_params = false;
        }

        // Bind the incoming arguments to the parameter patterns. Going through
        // `bind_pattern` means defaults and destructuring work the same way here
        // as they do in a declaration.
        self.f().in_parameters = true;
        for (i, p) in f.params.iter().enumerate() {
            if p.rest {
                self.emit(Instr::RestArgs(i as SlotIndex), span.line);
            } else {
                self.emit(Instr::LoadArg(i as SlotIndex), span.line);
            }
            self.bind_pattern(&p.pattern, true, span.line)?;
        }
        self.f().in_parameters = false;
        if f.kind.is_generator() && !simple {
            self.emit(Instr::GeneratorStart, span.line);
        }
        // The dead zone ends with the list, so the body reads them directly.
        if has_expressions {
            let scope = self.f().scopes.last_mut().expect("the parameter scope");
            for b in scope.names.values_mut() {
                if b.kind == BindingKind::Let {
                    b.kind = BindingKind::Param;
                }
            }
        }

        match &f.body {
            FunctionBody::Block(body) => {
                self.hoist_declarations(body, true)?;
                self.compile_body(body, span.line)?;
                self.emit(Instr::ReturnUndefined, span.line);
            }
            FunctionBody::Expr(e) => {
                self.compile_expr(e)?;
                self.emit(Instr::Return, span.line);
            }
        }

        // `length` counts the parameters before the first default or rest.
        let length = f
            .params
            .iter()
            .take_while(|p| !p.rest && !matches!(p.pattern, Pattern::Default { .. }))
            .count() as u32;

        // The span covers the whole function expression or declaration, which
        // is exactly what `Function.prototype.toString` must give back.
        let range = Some((span.start, span.end));
        let compiled = self.pop_function_spanned(f.name.clone(), length, None, span.line, range)?;
        let index = self.f().children.len() as SlotIndex;
        self.f().children.push(Ptr::new(compiled));
        self.emit(Instr::Closure(index), span.line);
        Ok(())
    }

    /// Compile a class, leaving its constructor on the stack.
    ///
    /// Instance field expressions share a strict method with its own
    /// receiver and lexical scope, independent of constructor parameters.
    fn compile_named_value(
        &mut self,
        expr: &Expr,
        name: Option<&JsStr>,
        line: u32,
    ) -> CompileResult<()> {
        if let (Some(name), ExprKind::Class(class)) = (name, &expr.kind) {
            if class.name.is_none() {
                // An inferred name is visible to static initializers but
                // must not create a lexical binding in the class body.
                return self.compile_class_with_name(class, expr.span, Some(name));
            }
        }
        self.compile_expr(expr)?;
        if let Some(name) = name.filter(|_| is_anonymous_function(expr)) {
            let idx = self.string_const(name);
            self.emit(Instr::SetFunctionName(idx), line);
        }
        Ok(())
    }

    fn compile_class(&mut self, c: &Class, span: Span) -> CompileResult<()> {
        self.compile_class_with_name(c, span, None)
    }

    fn compile_class_with_name(
        &mut self,
        c: &Class,
        span: Span,
        inferred: Option<&JsStr>,
    ) -> CompileResult<()> {
        let line = span.line;
        let derived = c.super_class.is_some();

        // The class name is in its temporal dead zone during heritage
        // and computed key evaluation, including repeated class expressions.
        self.push_scope(true);
        let start = self.f().num_boxes;
        if let Some(name) = &c.name {
            self.declare_boxed(name, BindingKind::Const);
        }
        self.refresh_block_cells(start, line);

        // The superclass is evaluated before anything else in the class body.
        match &c.super_class {
            Some(e) => self.compile_expr(e)?,
            None => self.emit(Instr::Undefined, line),
        }

        // Every instance captures the same already-coerced key. Synthetic
        // names have distinct identities and never enter dynamic resolution.
        let start = self.f().num_boxes;
        let mut keys = Vec::with_capacity(c.members.len());
        let mut fields = Vec::new();
        for member in &c.members {
            if let ClassMember::Method {
                key: PropertyKey::Private(name),
                kind,
                is_static: false,
                ..
            } = member
            {
                // Share the function across instances, but install its brand
                // directly on each receiver before any field initializers.
                let slot = crate::string::JsString::from_str("<private member>");
                self.declare_boxed(&slot, BindingKind::Const);
                fields.push(Stmt {
                    span,
                    kind: StmtKind::Expr(Expr {
                        span,
                        kind: ExprKind::DefinePrivateField {
                            name: name.clone(),
                            kind: *kind,
                            value: Box::new(Expr {
                                span,
                                kind: ExprKind::ClassFieldKey(slot.clone()),
                            }),
                        },
                    }),
                });
                keys.push(Some(slot));
            } else if matches!(
                member,
                ClassMember::Field {
                    key: PropertyKey::Computed(_),
                    ..
                }
            ) {
                let slot = crate::string::JsString::from_str("<class key>");
                self.declare_boxed(&slot, BindingKind::Const);
                keys.push(Some(slot));
            } else {
                keys.push(None);
            }
        }

        fields.extend(c.members.iter().zip(&keys).filter_map(|(m, slot)| match m {
            ClassMember::Field {
                key,
                value,
                is_static: false,
            } => Some(field_init_stmt(key, value, span, slot.as_ref())),
            _ => None,
        }));
        let initializer = (!fields.is_empty()).then(|| {
            let slot = crate::string::JsString::from_str("<class initializer>");
            self.declare_boxed(&slot, BindingKind::Const);
            slot
        });
        // Each `#name` gets a fresh private symbol, held in a binding of the
        // class scope so that every method of this class -- and only this class
        // -- can reach it.
        let mut private_names: Vec<JsStr> = Vec::new();
        collect_private_names(c, &mut private_names);
        for name in &private_names {
            let binding = self.private_binding_name(name);
            self.declare_boxed(&binding, BindingKind::Const);
        }
        self.refresh_block_cells(start, line);
        for name in &private_names {
            let binding = self.private_binding_name(name);
            let idx = self.string_const(name);
            self.emit(Instr::NewPrivateName(idx), line);
            self.emit_init(&binding, line);
        }

        let ctor_fn = self.build_constructor(c, derived, span, initializer.as_ref())?;
        self.compile_function_body(
            &ctor_fn,
            span,
            false,
            false,
            if derived { initializer.clone() } else { None },
        )?;
        if let Some(name) = c.name.as_ref().or(inferred) {
            let idx = self.string_const(name);
            self.emit(Instr::SetFunctionName(idx), line);
        }
        self.emit(Instr::DefineClass, line);

        // `super.x` inside the constructor resolves against the prototype, so
        // the constructor needs it as its home object too.
        let prototype_name_early = self.names_prototype();
        let proto_const_early = self.string_const(&prototype_name_early);
        self.emit(Instr::Dup, line);
        self.emit(Instr::GetProp(proto_const_early), line);
        self.emit(Instr::Swap, line);
        self.emit(Instr::SetHomeObject, line);
        self.emit(Instr::Swap, line);
        self.emit(Instr::Pop, line);

        // Static members go on the constructor; instance members on its
        // prototype.
        let prototype_name = self.names_prototype();
        let prototype_const = self.string_const(&prototype_name);
        for (member, slot) in c.members.iter().zip(&keys) {
            match member {
                ClassMember::Method {
                    key,
                    value,
                    kind,
                    is_static,
                } => {
                    // `constructor` is the function itself, already handled.
                    if !is_static && *kind == PropertyKind::Method && key_is_constructor(key) {
                        continue;
                    }
                    // Put the target object on the stack: the constructor for a
                    // static member, its prototype otherwise.
                    self.emit(Instr::Dup, line);
                    if !*is_static {
                        self.emit(Instr::GetProp(prototype_const), line);
                    }
                    if let (PropertyKey::Private(name), Some(slot)) = (key, slot) {
                        self.compile_function_value(value, span, false)?;
                        let binding = self.private_binding_name(name);
                        let function_name = match kind {
                            PropertyKind::Get => self
                                .intern
                                .intern(&format!("get {}", binding.to_string_lossy())),
                            PropertyKind::Set => self
                                .intern
                                .intern(&format!("set {}", binding.to_string_lossy())),
                            _ => binding,
                        };
                        let idx = self.string_const(&function_name);
                        self.emit(Instr::SetFunctionName(idx), line);
                        self.emit(Instr::SetHomeObject, line);
                        self.emit_init(slot, line);
                    } else {
                        self.compile_class_member(key, value, *kind, span)?;
                    }
                    self.emit(Instr::Pop, line);
                }
                ClassMember::Field {
                    key: PropertyKey::Computed(expr),
                    ..
                } => {
                    self.compile_expr(expr)?;
                    self.emit(Instr::ToPropertyKey, line);
                    self.emit_init(slot.as_ref().expect("computed field slot"), line);
                }
                _ => {}
            }
        }
        if let Some(name) = &c.name {
            self.emit(Instr::Dup, line);
            self.emit_init(name, line);
        }
        if let Some(slot) = initializer {
            let init = Function {
                own_use_strict: true,
                is_derived_constructor: false,
                name: None,
                params: Vec::new(),
                body: FunctionBody::Block(fields),
                kind: FunctionKind::Normal,
                is_arrow: false,
                is_method: true,
                strict: true,
                span,
            };
            self.emit(Instr::Dup, line);
            self.emit(Instr::GetProp(prototype_const), line);
            self.compile_function_body(&init, span, false, true, None)?;
            self.emit(Instr::SetHomeObject, line);
            self.emit_init(&slot, line);
            self.emit(Instr::Pop, line);
        }
        // Static field values and blocks run after all method definitions
        // and key evaluations, in their original relative order.
        for (member, slot) in c.members.iter().zip(&keys) {
            match member {
                ClassMember::Method { .. }
                | ClassMember::Field {
                    is_static: false, ..
                } => continue,
                ClassMember::Field {
                    key,
                    value,
                    is_static: true,
                } => {
                    self.emit(Instr::Dup, line);
                    // The receiver must remain the constructor while the
                    // initializer runs. Only push the precomputed key after
                    // the call, then place it below the returned value.
                    self.compile_static_initialiser(value, span)?;
                    let infer = value.as_ref().is_some_and(is_anonymous_function);
                    match key {
                        PropertyKey::Private(n) => {
                            if infer {
                                let name = self.private_binding_name(n);
                                let idx = self.string_const(&name);
                                self.emit(Instr::SetFunctionName(idx), line);
                            }
                            self.emit_private_load(n, line)?;
                            self.emit(Instr::Swap, line);
                            self.emit(Instr::DefinePrivate { method: false }, line);
                        }
                        PropertyKey::Computed(_) => {
                            self.emit_lexical_read(
                                slot.as_ref().expect("computed field slot"),
                                line,
                                false,
                            );
                            self.emit(Instr::Swap, line);
                            if infer {
                                self.emit(Instr::SetFunctionNameDyn, line);
                            }
                            self.emit(Instr::DefineStaticField(None), line);
                        }
                        _ => {
                            let idx = self.property_key_constant(key)?;
                            if infer {
                                self.emit(Instr::SetFunctionName(idx), line);
                            }
                            self.emit(Instr::DefineStaticField(Some(idx)), line);
                        }
                    }
                    self.emit(Instr::Pop, line);
                }
                ClassMember::StaticBlock(body) => {
                    // A static block runs once, with `this` bound to the class.
                    let block = Function {
                        own_use_strict: true,
                        is_derived_constructor: false,
                        name: None,
                        params: Vec::new(),
                        body: FunctionBody::Block(body.clone()),
                        kind: FunctionKind::Normal,
                        is_arrow: false,
                        is_method: true,
                        strict: true,
                        span,
                    };
                    // Stack: [ctor] -> [ctor, ctor] -> [ctor, ctor, block],
                    // then `CallMethod` consumes the receiver and the callee.
                    self.emit(Instr::Dup, line);
                    self.compile_function_body(&block, span, false, true, None)?;
                    self.emit(Instr::SetHomeObject, line);
                    self.emit(Instr::CallMethod(0), line);
                    self.emit(Instr::Pop, line);
                }
            }
        }

        self.pop_scope();
        Ok(())
    }

    /// Evaluate a static field's initialiser with `this` bound to the class.
    ///
    /// The initialiser is a method body of its own, so `this` and `super` mean
    /// what they do inside a static method rather than what they mean outside
    /// the class.
    fn compile_static_initialiser(
        &mut self,
        value: &Option<Expr>,
        span: Span,
    ) -> CompileResult<()> {
        let line = span.line;
        let Some(v) = value else {
            self.emit(Instr::Undefined, line);
            return Ok(());
        };
        let init = Function {
            own_use_strict: true,
            is_derived_constructor: false,
            name: None,
            params: Vec::new(),
            body: FunctionBody::Expr(Box::new(v.clone())),
            kind: FunctionKind::Normal,
            is_arrow: false,
            is_method: true,
            strict: true,
            span,
        };
        // The constructor is already on the stack; it is both the receiver and
        // what the call leaves behind.
        self.emit(Instr::Dup, line);
        self.compile_function_body(&init, span, false, true, None)?;
        self.emit(Instr::SetHomeObject, line);
        self.emit(Instr::CallMethod(0), line);
        Ok(())
    }

    /// Emit a method, accessor or shorthand onto the object on top of the stack.
    fn compile_class_member(
        &mut self,
        key: &PropertyKey,
        value: &Function,
        kind: PropertyKind,
        span: Span,
    ) -> CompileResult<()> {
        let line = span.line;
        // A private method is defined through its private name rather than a
        // string key, so it behaves like a computed key whose value is a symbol.
        let private = matches!(key, PropertyKey::Private(_));
        let computed = matches!(key, PropertyKey::Computed(_)) || private;
        match key {
            PropertyKey::Computed(e) => {
                self.compile_expr(e)?;
                self.emit(Instr::ToPropertyKey, line);
            }
            PropertyKey::Private(n) => {
                self.emit_private_load(n, line)?;
            }
            _ => {}
        }

        // The home object is the target, which sits under the key (if any).
        self.compile_function_value(value, span, false)?;
        if private {
            self.emit(Instr::SetHomeObjectDeep, line);
        }
        if !computed {
            // A method's `name` comes from its key, which the function itself
            // does not carry. An accessor is named "get x"/"set x" instead, and
            // the definition instruction does that.
            if !matches!(kind, PropertyKind::Get | PropertyKind::Set) {
                let idx = self.property_key_constant(key)?;
                self.emit(Instr::SetFunctionName(idx), line);
            }
            self.emit(Instr::SetHomeObject, line);
        }

        match kind {
            _ if private && kind == PropertyKind::Method => {
                // The internal symbol is unique, but the public function
                // name is the source identifier including its leading '#'.
                if let PropertyKey::Private(n) = key {
                    let name = self.private_binding_name(n);
                    let idx = self.string_const(&name);
                    self.emit(Instr::SetFunctionName(idx), line);
                }
                self.emit(Instr::DefinePrivate { method: true }, line);
            }
            PropertyKind::Get | PropertyKind::Set => {
                let is_getter = kind == PropertyKind::Get;
                if computed {
                    self.emit(Instr::DefineClassAccessorDyn { is_getter }, line);
                } else {
                    let idx = self.property_key_constant(key)?;
                    self.emit(
                        Instr::DefineClassAccessor {
                            key: idx,
                            is_getter,
                        },
                        line,
                    );
                }
            }
            _ => {
                if computed {
                    self.emit(Instr::DefineMethodDyn, line);
                } else {
                    let idx = self.property_key_constant(key)?;
                    self.emit(Instr::DefineMethod(idx), line);
                }
            }
        }
        Ok(())
    }

    /// Build the constructor function, synthesising a default one when the class
    /// declares none and splicing in the instance field initialisers.
    fn build_constructor(
        &mut self,
        c: &Class,
        derived: bool,
        span: Span,
        initializer: Option<&JsStr>,
    ) -> CompileResult<Function> {
        let declared = c.members.iter().find_map(|m| match m {
            ClassMember::Method {
                key,
                value,
                kind,
                is_static: false,
            } if *kind == PropertyKind::Method && key_is_constructor(key) => Some(value.clone()),
            _ => None,
        });

        let mut ctor = match declared {
            Some(f) => f,
            None => {
                // The default constructor forwards its arguments to the
                // superclass, or does nothing for a base class.
                // `constructor(...args) { super(...args); }`, spelled with a
                // rest parameter rather than `arguments`.
                let args_name = self.intern_name("%args");
                let (params, body) = if derived {
                    (
                        vec![Param {
                            pattern: Pattern::Ident(args_name.clone()),
                            rest: true,
                        }],
                        vec![Stmt {
                            span,
                            kind: StmtKind::Expr(Expr {
                                span,
                                kind: ExprKind::SuperCall(vec![Argument {
                                    expr: Expr {
                                        span,
                                        kind: ExprKind::Ident(args_name),
                                    },
                                    spread: true,
                                }]),
                            }),
                        }],
                    )
                } else {
                    (Vec::new(), Vec::new())
                };
                Function {
                    own_use_strict: true,
                    is_derived_constructor: derived,
                    name: c.name.clone(),
                    params,
                    body: FunctionBody::Block(body),
                    kind: FunctionKind::Normal,
                    is_arrow: false,
                    // A constructor is not a "method" for the purposes of
                    // constructibility, but it does get a home object.
                    is_method: false,
                    strict: true,
                    span,
                }
            }
        };
        ctor.name = c.name.clone();
        ctor.strict = true;
        ctor.own_use_strict = true;
        // A constructor is not a "method" for the purposes of constructibility:
        // it needs a `prototype` object and must be callable with `new`.
        ctor.is_method = false;
        // In a derived class `this` is unavailable until `super()` runs.
        ctor.is_derived_constructor = derived;

        if let (false, Some(slot), FunctionBody::Block(body)) =
            (derived, initializer, &mut ctor.body)
        {
            body.insert(
                0,
                Stmt {
                    span,
                    kind: StmtKind::Expr(Expr {
                        span,
                        kind: ExprKind::ClassFieldCall(slot.clone()),
                    }),
                },
            );
        }

        Ok(ctor)
    }

    /// Whether a function body refers to `arguments`.
    ///
    /// Over-approximates by counting uses inside nested functions too, which
    /// only costs an unnecessary allocation: a nested non-arrow function binds
    /// its own `arguments`, and an arrow's use refers to this one anyway.
    ///
    /// The comparison is by name identity, which works because the compiler and
    /// the parser share one interner.
    fn mentions_arguments(&mut self, f: &Function) -> bool {
        let probe = self.intern.intern("arguments");
        let key = name_key(&probe);
        let mut names = HashSet::new();
        match &f.body {
            FunctionBody::Block(b) => {
                for s in b {
                    scan_stmt(s, &mut names, true);
                }
            }
            FunctionBody::Expr(e) => scan_expr(e, &mut names, true),
        }
        for p in &f.params {
            scan_pattern(&p.pattern, &mut names, true);
        }
        names.contains(&key)
    }

    /// A synthesised name, interned so repeated uses share one allocation.
    /// The binding a private name is held in.
    ///
    /// Prefixed so that it cannot collide with a source identifier, since `#` is
    /// not valid in one.
    fn emit_private_load(&mut self, name: &JsStr, line: u32) -> CompileResult<()> {
        let key = self.private_binding_name(name);
        // Neither a with object nor a global property may supply a private name.
        let Some(binding) = self.resolve(&key) else {
            return self.error(
                "undeclared private name",
                Span {
                    line,
                    ..Span::default()
                },
            );
        };
        self.emit(
            match binding.storage {
                Storage::Boxed(slot) => Instr::GetBoxChecked(slot),
                Storage::Upvalue(slot) => Instr::GetUpvalueChecked(slot),
                Storage::Local(slot) => Instr::GetLocalChecked(slot),
            },
            line,
        );
        Ok(())
    }

    fn private_binding_name(&mut self, name: &JsStr) -> JsStr {
        let text = format!("#{}", name.to_string_lossy());
        self.intern.intern(&text)
    }

    fn intern_name(&mut self, s: &'static str) -> JsStr {
        if let Some(v) = self.synthetic.get(s) {
            return v.clone();
        }
        let v = crate::string::JsString::from_str(s);
        self.synthetic.insert(s, v.clone());
        v
    }

    fn names_prototype(&mut self) -> JsStr {
        crate::string::JsString::from_str("prototype")
    }
}

/// Whether `source` could contain a direct `eval`.
///
/// Conservatively recognise the identifier, not substrings of names such
/// as evaluate. Only reject certain ASCII continuations. Unicode escapes can
/// spell the identifier itself, so keep dynamic lookup in that case.
pub fn mentions_eval(source: &str) -> bool {
    source.contains(r"\u")
        || source.match_indices("eval").any(|(i, _)| {
            !matches!(
                source.as_bytes().get(i + 4),
                Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'$')
            )
        })
}

/// Whether a property value is a method definition, which is what gets a home
/// object so that `super` works inside it.
fn method_like(e: &Expr) -> bool {
    matches!(&e.kind, ExprKind::Function(f) if f.is_method)
}
