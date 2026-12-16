//! The abstract syntax tree.
//!
//! Upstream QuickJS emits bytecode directly from the parser in a single pass.
//! This port parses to a tree first and compiles from it. That costs one extra
//! traversal but makes the constructs that need lookahead or reinterpretation --
//! arrow parameters, destructuring patterns, class field initialisers -- far
//! easier to get right, because the parser can revise a node instead of having
//! to have guessed correctly before emitting.

use crate::num::bigint::BigInt;
use crate::string::JsStr;
use crate::sys::prelude::*;

/// Source location of a node, used for error messages and for
/// `Function.prototype.toString`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Span {
    pub start: u32,
    pub end: u32,
    pub line: u32,
}

impl Span {
    pub fn new(start: usize, end: usize, line: u32) -> Span {
        Span {
            start: start as u32,
            end: end as u32,
            line,
        }
    }
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UnaryOp {
    /// `-x`
    Neg,
    /// `+x`
    Pos,
    /// `!x`
    Not,
    /// `~x`
    BitNot,
    Typeof,
    Void,
    Delete,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Eq,
    Ne,
    StrictEq,
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
    Shl,
    Shr,
    UShr,
    BitAnd,
    BitOr,
    BitXor,
    In,
    InstanceOf,
}

/// The three short-circuiting operators, kept separate from [`BinaryOp`]
/// because they do not evaluate both operands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LogicalOp {
    And,
    Or,
    /// `??`
    Coalesce,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AssignOp {
    /// `=`
    Assign,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Shl,
    Shr,
    UShr,
    BitAnd,
    BitOr,
    BitXor,
    /// `&&=`
    LogicalAnd,
    /// `||=`
    LogicalOr,
    /// `??=`
    Coalesce,
}

impl AssignOp {
    /// The plain binary operator a compound assignment applies, if any.
    pub fn binary(self) -> Option<BinaryOp> {
        use AssignOp::*;
        Some(match self {
            Add => BinaryOp::Add,
            Sub => BinaryOp::Sub,
            Mul => BinaryOp::Mul,
            Div => BinaryOp::Div,
            Mod => BinaryOp::Mod,
            Pow => BinaryOp::Pow,
            Shl => BinaryOp::Shl,
            Shr => BinaryOp::Shr,
            UShr => BinaryOp::UShr,
            BitAnd => BinaryOp::BitAnd,
            BitOr => BinaryOp::BitOr,
            BitXor => BinaryOp::BitXor,
            Assign | LogicalAnd | LogicalOr | Coalesce => return None,
        })
    }

    /// The logical operator a short-circuiting assignment uses, if any.
    pub fn logical(self) -> Option<LogicalOp> {
        use AssignOp::*;
        Some(match self {
            LogicalAnd => LogicalOp::And,
            LogicalOr => LogicalOp::Or,
            Coalesce => LogicalOp::Coalesce,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub span: Span,
    pub kind: ExprKind,
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Null,
    Bool(bool),
    Number(f64),
    BigInt(BigInt),
    String(JsStr),
    Regexp {
        pattern: JsStr,
        flags: JsStr,
    },
    Ident(JsStr),
    /// `#name`, only valid inside a class body.
    PrivateName(JsStr),
    This,

    Array(Vec<ArrayElement>),
    Object(Vec<PropertyDef>),

    /// A template literal. `quasis` always has one more entry than `exprs`.
    Template {
        quasis: Vec<TemplateElement>,
        exprs: Vec<Expr>,
    },
    TaggedTemplate {
        tag: Box<Expr>,
        quasis: Vec<TemplateElement>,
        exprs: Vec<Expr>,
    },

    Function(Box<Function>),
    Arrow(Box<Function>),
    Class(Box<Class>),

    Unary {
        op: UnaryOp,
        arg: Box<Expr>,
    },
    /// `++x` / `x--`
    Update {
        /// `true` for `++`, `false` for `--`.
        increment: bool,
        prefix: bool,
        arg: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Logical {
        op: LogicalOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Assign {
        op: AssignOp,
        /// For `=` this may be a destructuring pattern; for compound operators
        /// it is always a simple target.
        target: Box<AssignTarget>,
        value: Box<Expr>,
    },
    Conditional {
        test: Box<Expr>,
        consequent: Box<Expr>,
        alternate: Box<Expr>,
    },
    /// The comma operator.
    Sequence(Vec<Expr>),

    Member {
        object: Box<Expr>,
        property: MemberKey,
        /// True for `?.`, which short-circuits the whole chain.
        optional: bool,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Argument>,
        optional: bool,
    },
    New {
        callee: Box<Expr>,
        args: Vec<Argument>,
    },
    /// Wraps an optional chain so the compiler knows where short-circuiting
    /// unwinds to. `a?.b.c` is one chain; `(a?.b).c` is not.
    OptionalChain(Box<Expr>),

    /// A `super.x` or `super[x]` reference.
    SuperMember {
        property: MemberKey,
    },
    /// A `super(...)` call.
    SuperCall(Vec<Argument>),

    Yield {
        arg: Option<Box<Expr>>,
        /// `yield*`
        delegate: bool,
    },
    Await(Box<Expr>),

    /// Internal lexical slot holding a class field's evaluated property key.
    ClassFieldKey(JsStr),
    /// Invoke the class's instance initializer with the constructed receiver.
    ClassFieldCall(JsStr),
    /// Installing a private field on `this`.
    ///
    /// Distinct from an assignment because a field initialiser *creates* the
    /// member, whereas `this.#x = v` requires it to exist already.
    DefinePrivateField {
        kind: PropertyKind,
        name: JsStr,
        value: Box<Expr>,
    },
    /// `new.target` or `import.meta`.
    MetaProperty(MetaProperty),
    /// `import(specifier, options)`.
    ImportCall {
        specifier: Box<Expr>,
        options: Option<Box<Expr>>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MetaProperty {
    NewTarget,
    ImportMeta,
}

/// How a member expression names its property.
#[derive(Clone, Debug)]
pub enum MemberKey {
    /// `.name`
    Static(JsStr),
    /// `[expr]`
    Computed(Box<Expr>),
    /// `.#name`
    Private(JsStr),
}

/// One argument in a call, which may be spread.
#[derive(Clone, Debug)]
pub struct Argument {
    pub expr: Expr,
    pub spread: bool,
}

/// One element of an array literal. `None` is a hole, as in `[1, , 3]`.
#[derive(Clone, Debug)]
pub enum ArrayElement {
    Hole,
    Item(Expr),
    Spread(Expr),
}

#[derive(Clone, Debug)]
pub struct TemplateElement {
    /// `None` when the part contains an escape that is invalid in an untagged
    /// template; such a part may only appear in a tagged template.
    pub cooked: Option<JsStr>,
    pub raw: JsStr,
}

/// A property in an object literal.
#[derive(Clone, Debug)]
pub enum PropertyDef {
    /// `key: value`, `key` (shorthand), or a method.
    Property {
        key: PropertyKey,
        value: Expr,
        kind: PropertyKind,
        /// True for `{ a }`, which the compiler treats as `{ a: a }` but which
        /// destructuring may revise into `{ a = default }`.
        shorthand: bool,
    },
    /// `...expr`
    Spread(Expr),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PropertyKind {
    Init,
    Get,
    Set,
    /// A shorthand method, which differs from `Init` with a function value in
    /// that it has no `prototype` and cannot be constructed.
    Method,
}

#[derive(Clone, Debug)]
pub enum PropertyKey {
    Ident(JsStr),
    String(JsStr),
    Number(f64),
    Computed(Box<Expr>),
    Private(JsStr),
}

// ---------------------------------------------------------------------------
// Assignment targets and binding patterns
// ---------------------------------------------------------------------------

/// The left-hand side of an assignment, which may be a destructuring pattern.
#[derive(Clone, Debug)]
pub enum AssignTarget {
    /// A simple reference: an identifier or a member expression.
    Simple(Expr),
    Pattern(Pattern),
}

/// A binding or assignment pattern.
#[derive(Clone, Debug)]
pub enum Pattern {
    Ident(JsStr),
    /// A member expression target, only valid in an *assignment* pattern -- a
    /// `let`/`const` declaration cannot bind to `o.x`.
    Member(Expr),
    Array {
        elements: Vec<Option<Pattern>>,
        rest: Option<Box<Pattern>>,
    },
    Object {
        properties: Vec<ObjectPatternProp>,
        rest: Option<Box<Pattern>>,
    },
    /// `pattern = default`
    Default {
        pattern: Box<Pattern>,
        default: Box<Expr>,
    },
}

#[derive(Clone, Debug)]
pub struct ObjectPatternProp {
    pub key: PropertyKey,
    pub value: Pattern,
    pub shorthand: bool,
}

// ---------------------------------------------------------------------------
// Functions and classes
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FunctionKind {
    Normal,
    Generator,
    Async,
    AsyncGenerator,
}

impl FunctionKind {
    pub fn is_async(self) -> bool {
        matches!(self, FunctionKind::Async | FunctionKind::AsyncGenerator)
    }

    pub fn is_generator(self) -> bool {
        matches!(self, FunctionKind::Generator | FunctionKind::AsyncGenerator)
    }
}

#[derive(Clone, Debug)]
pub struct Param {
    pub pattern: Pattern,
    pub rest: bool,
}

#[derive(Clone, Debug)]
pub struct Function {
    /// True when the body carries its own `"use strict"` directive, as opposed
    /// to inheriting strictness from its surroundings. Assignment to a named
    /// function expression's own name is refused only in the first case, which
    /// is the behaviour upstream has.
    pub own_use_strict: bool,
    /// Absent for anonymous function expressions and arrows.
    pub name: Option<JsStr>,
    pub params: Vec<Param>,
    pub body: FunctionBody,
    pub kind: FunctionKind,
    /// True for arrows, which have no `this`, `arguments`, `super` or
    /// `new.target` of their own.
    pub is_arrow: bool,
    /// True for shorthand methods and accessors, which have no `prototype` and
    /// are not constructors.
    pub is_method: bool,
    /// True for the constructor of a class with an `extends` clause, whose
    /// `this` is unavailable until `super()` runs.
    pub is_derived_constructor: bool,
    /// True when the body or an enclosing scope is strict.
    pub strict: bool,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum FunctionBody {
    Block(Vec<Stmt>),
    /// A concise arrow body: `x => expr`.
    Expr(Box<Expr>),
}

#[derive(Clone, Debug)]
pub struct Class {
    pub name: Option<JsStr>,
    pub super_class: Option<Box<Expr>>,
    pub members: Vec<ClassMember>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum ClassMember {
    Method {
        key: PropertyKey,
        value: Function,
        kind: PropertyKind,
        is_static: bool,
    },
    Field {
        key: PropertyKey,
        /// `None` for a field with no initialiser, which is `undefined`.
        value: Option<Expr>,
        is_static: bool,
    },
    /// A `static { ... }` initialisation block.
    StaticBlock(Vec<Stmt>),
}

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Stmt {
    pub span: Span,
    pub kind: StmtKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VarKind {
    Var,
    Let,
    Const,
    /// `using` from explicit resource management.
    Using,
    /// `await using`
    AwaitUsing,
}

impl VarKind {
    /// True for the declaration forms that are block-scoped and start in a
    /// temporal dead zone.
    pub fn is_lexical(self) -> bool {
        !matches!(self, VarKind::Var)
    }
}

#[derive(Clone, Debug)]
pub struct VarDeclarator {
    pub pattern: Pattern,
    pub init: Option<Expr>,
}

#[derive(Clone, Debug)]
/// A statement.
///
/// The wide forms hold their parts behind pointers. Every statement is as big
/// as the widest one, and a `for` with three expressions in its head is four
/// times the size of the expression statement that most statements are -- in
/// the syntax tree, and on the stack of the recursive descent that builds it.
pub enum StmtKind {
    Expr(Expr),
    Block(Vec<Stmt>),
    Empty,
    Debugger,
    With {
        object: Expr,
        body: Box<Stmt>,
    },
    Return(Option<Expr>),
    Labeled {
        label: JsStr,
        body: Box<Stmt>,
    },
    Break(Option<JsStr>),
    Continue(Option<JsStr>),
    If {
        test: Expr,
        consequent: Box<Stmt>,
        alternate: Option<Box<Stmt>>,
    },
    Switch {
        disc: Box<Expr>,
        cases: Vec<SwitchCase>,
    },
    Throw(Expr),
    Try {
        block: Vec<Stmt>,
        handler: Option<Box<CatchClause>>,
        finalizer: Option<Vec<Stmt>>,
    },
    While {
        test: Expr,
        body: Box<Stmt>,
    },
    DoWhile {
        body: Box<Stmt>,
        test: Expr,
    },
    For {
        init: Option<Box<ForInit>>,
        test: Option<Box<Expr>>,
        update: Option<Box<Expr>>,
        body: Box<Stmt>,
    },
    ForIn {
        left: Box<ForTarget>,
        right: Box<Expr>,
        body: Box<Stmt>,
    },
    ForOf {
        left: Box<ForTarget>,
        right: Box<Expr>,
        body: Box<Stmt>,
        /// `for await (... of ...)`
        is_await: bool,
    },
    Var {
        kind: VarKind,
        decls: Vec<VarDeclarator>,
    },
    Function(Box<Function>),
    Class(Box<Class>),
    /// Synthesised by the compiler: run the disposers registered by the
    /// enclosing `using` scope. Never produced by the parser.
    DisposeScope {
        is_async: bool,
    },

    // Module-only forms.
    Import(ImportDecl),
    Export(ExportDecl),
}

#[derive(Clone, Debug)]
pub struct SwitchCase {
    /// `None` for `default:`.
    pub test: Option<Expr>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub struct CatchClause {
    /// `None` for the parameterless `catch {}` form.
    pub param: Option<Pattern>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub enum ForInit {
    Var {
        kind: VarKind,
        decls: Vec<VarDeclarator>,
    },
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub enum ForTarget {
    /// `for (let x of ...)`
    Declaration { kind: VarKind, pattern: Pattern },
    /// `for (x of ...)` and `for ([a, b] of ...)`
    Target(AssignTarget),
}

// ---------------------------------------------------------------------------
// Modules
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ImportDecl {
    pub specifiers: Vec<ImportSpecifier>,
    pub source: JsStr,
    /// `with { type: "json" }`
    pub attributes: Vec<(JsStr, JsStr)>,
}

#[derive(Clone, Debug)]
pub enum ImportSpecifier {
    /// `import def from "m"`
    Default(JsStr),
    /// `import * as ns from "m"`
    Namespace(JsStr),
    /// `import { a as b } from "m"`
    Named { imported: JsStr, local: JsStr },
}

#[derive(Clone, Debug)]
pub enum ExportDecl {
    /// `export { a as b }` and `export { a } from "m"`.
    Named {
        specifiers: Vec<ExportSpecifier>,
        source: Option<JsStr>,
        attributes: Vec<(JsStr, JsStr)>,
    },
    /// `export default <expr|function|class>`
    Default(Box<Stmt>),
    /// `export <declaration>`
    Declaration(Box<Stmt>),
    /// `export * from "m"` and `export * as ns from "m"`.
    All {
        alias: Option<JsStr>,
        source: JsStr,
        attributes: Vec<(JsStr, JsStr)>,
    },
}

#[derive(Clone, Debug)]
pub struct ExportSpecifier {
    pub local: JsStr,
    pub exported: JsStr,
}

// ---------------------------------------------------------------------------
// Program
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SourceType {
    Script,
    Module,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub body: Vec<Stmt>,
    pub source_type: SourceType,
    /// True when the program begins with a `"use strict"` directive, or is a
    /// module (which is always strict).
    pub strict: bool,
    /// True only when a `"use strict"` directive was actually written. A
    /// module is strict without one, and that difference decides whether
    /// assignment to a function expression's own name is refused.
    pub own_use_strict: bool,
}
