//! The instruction set and compiled function representation.
//!
//! A stack machine, like upstream's. The one structural difference is that
//! instructions are a Rust enum rather than a packed byte stream: the dispatch
//! cost is similar once the discriminant is matched, and having the operands
//! typed removes a whole class of decoding bug. It does mean the on-disk format
//! is this port's own rather than byte-compatible with `qjsc` output.
//!
//! # Variables
//!
//! Every binding is resolved at compile time to one of four storage classes:
//!
//! * **Local** -- a slot in the frame, for bindings no inner function captures.
//! * **Boxed** -- a heap cell in the frame's box array, for bindings that *are*
//!   captured. Boxing at the declaration rather than tracking open upvalues
//!   keeps closure creation to a handle copy.
//! * **Upvalue** -- a box captured from an enclosing function.
//! * **Global** -- a property of the global object, resolved by name at run time
//!   because a script may introduce one at any point.
//!
//! Bindings in their temporal dead zone hold [`Value::Uninitialized`], and the
//! checked accessors turn a read of one into a `ReferenceError`.

use crate::ast::FunctionKind;
use crate::gc::{Gc, Trace, Tracer};
use crate::string::JsStr;
use crate::sys::prelude::*;
use crate::sys::Ptr;
use crate::value::Value;

/// Index into a function's constant pool.
pub type ConstIndex = u32;
/// Index of a frame slot, box, upvalue, or nested function.
pub type SlotIndex = u16;
/// An absolute instruction index within a function's code.
pub type Label = u32;

/// A heap cell holding one captured binding.
///
/// Boxing is decided by the resolver: a binding gets a cell only if some inner
/// function refers to it, so the common case stays a plain frame slot.
pub struct VarBox {
    pub value: Value,
}

impl VarBox {
    pub fn new(value: Value) -> VarBox {
        VarBox { value }
    }
}

impl Trace for VarBox {
    fn trace(&self, tracer: &mut dyn Tracer) {
        self.value.trace(tracer);
    }

    fn clear(&mut self) {
        self.value = Value::Undefined;
    }
}

/// What a direct `eval` at one call site can see.
#[derive(Clone)]
pub struct EvalScope {
    /// Direct eval inherits this permission through arrows and nested evals.
    pub allows_new_target: bool,
    /// Preserve the restriction through direct eval and nested arrows.
    pub in_initializer: bool,
    /// The visible bindings: name, where its cell lives, and whether it is
    /// immutable.
    pub bindings: Vec<(JsStr, EvalSlot, BindingRole)>,
    /// Names the calling function itself declared with `let`, `const` or a
    /// class, which a `var` in the evaluated code may not redeclare. A binding
    /// further out belongs to another variable environment and is shadowed
    /// instead, and a `catch` parameter is exempt by Annex B.3.5.
    pub lexicals: Vec<JsStr>,
    /// True when the call sits in a parameter list, where the evaluated code
    /// may not declare `arguments`.
    pub in_parameters: bool,
}

/// What kind of binding a name refers to, as far as assignment is concerned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BindingRole {
    Mutable,
    /// A mutable binding that is part of the caller's variable environment, so
    /// a `var` of the same name in evaluated code is this binding rather than a
    /// new one.
    VarEnv,
    /// A `const`, which always refuses assignment.
    Const,
    /// A named function expression's own name, which refuses assignment only
    /// in strict code, and silently.
    SelfName,
}

/// Where a binding visible to a direct `eval` lives in its caller's frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EvalSlot {
    Boxed(SlotIndex),
    Upvalue(SlotIndex),
}

/// What a `Closure` instruction should capture for each upvalue of the new
/// function.
#[derive(Clone, Copy, Debug)]
pub enum Capture {
    /// Take the box from the enclosing frame's box array.
    Local(SlotIndex),
    /// Forward one of the enclosing closure's own upvalues.
    Upvalue(SlotIndex),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Instr {
    // ---- constants and stack ----------------------------------------------
    /// Push a pooled constant.
    Const(ConstIndex),
    Undefined,
    Null,
    True,
    False,
    /// Push a small integer without consulting the pool.
    Int(i32),
    /// Duplicate the top of the stack.
    Dup,
    /// Duplicate the top two values: `a b` becomes `a b a b`.
    Dup2,
    /// Duplicate a computed reference after resolving its property key once.
    DupReference,
    /// Discard the top of the stack.
    Pop,
    /// Exchange the top two values.
    Swap,
    /// `a b c` becomes `c a b`, used to slide a value under a receiver pair.
    Rot3,
    /// `a b c d` becomes `d a b c`, which slides a value under an object and
    /// the computed key that goes with it.
    Rot4,
    /// Copy the value `n` deep to the top without disturbing the rest.
    Pick(u16),

    // ---- variables --------------------------------------------------------
    GetLocal(SlotIndex),
    /// `x.name`, where `x` is a local: the pair this replaces copies the
    /// object onto the stack and drops it again for nothing, and a named read
    /// through a local is what most property access looks like.
    GetLocalProp {
        local: SlotIndex,
        key: ConstIndex,
        /// Leave the object beneath the value, as a method call and a
        /// compound assignment both need.
        keep: bool,
    },
    /// `x++` or `x--` on a local whose result is discarded, which is every
    /// `for` loop's step.
    StepLocal {
        local: SlotIndex,
        up: bool,
    },
    SetLocal(SlotIndex),
    /// Read a local that may still be in its temporal dead zone.
    GetLocalChecked(SlotIndex),
    /// Write the initialising value of a lexical binding, leaving the dead zone.
    InitLocal(SlotIndex),

    GetBox(SlotIndex),
    SetBox(SlotIndex),
    GetBoxChecked(SlotIndex),
    InitBox(SlotIndex),
    /// Create a fresh cell for a boxed binding. Emitted at the top of each loop
    /// iteration so that a `let` captured by a closure gets a new binding per
    /// iteration.
    NewBox(SlotIndex),

    /// Push argument `n` as passed, or `undefined` when fewer were supplied.
    ///
    /// Parameters are bound by emitted code rather than by slot position,
    /// because a named function expression, a default value, or a destructuring
    /// parameter all shift what slot a parameter would otherwise occupy.
    LoadArg(SlotIndex),
    /// Bind a positional argument directly into an ordinary local.
    BindArgument {
        arg: SlotIndex,
        local: SlotIndex,
    },
    /// Push an array of the arguments from index `n` onwards, for a rest
    /// parameter.
    RestArgs(SlotIndex),

    GetUpvalue(SlotIndex),
    SetUpvalue(SlotIndex),
    /// Store to a captured lexical only after it has been initialised.
    SetUpvalueChecked(SlotIndex),
    GetUpvalueChecked(SlotIndex),

    /// Read a global by name, throwing a `ReferenceError` when absent.
    GetGlobal(ConstIndex),
    /// Read a global by name, pushing `undefined` when absent. Used by `typeof`.
    GetGlobalOrUndefined(ConstIndex),
    SetGlobal(ConstIndex),
    /// Create a `var`-scoped global binding, which is writable and
    /// non-configurable.
    DefineGlobalVar(ConstIndex),
    /// Create a lexical global binding for a top-level `let`/`const`.
    DefineGlobalLexical {
        name: ConstIndex,
        writable: bool,
    },
    /// Give a global lexical binding its initial value, leaving the dead zone.
    /// Permitted even for a `const`, which plain assignment is not.
    InitGlobalLexical(ConstIndex),

    // ---- property access --------------------------------------------------
    /// `obj.name` -- pops the object, pushes the value.
    GetProp(ConstIndex),
    /// `obj[key]` -- pops key then object.
    GetPropDyn,
    /// `obj.name = v` -- pops value then object.
    SetProp(ConstIndex),
    /// `obj[key] = v` -- pops value, key, object.
    SetPropDyn,
    /// Like [`Instr::SetProp`] but leaves the object on the stack, for chained
    /// initialisation.
    SetPropKeep(ConstIndex),
    /// Like [`Instr::SetProp`] but leaves the stored value, which is what an
    /// assignment evaluates to.
    SetPropKeepValue(ConstIndex),
    /// Like [`Instr::SetPropDyn`] but leaves the stored value.
    SetPropDynKeepValue,
    /// `delete obj.name`
    DeleteProp(ConstIndex),
    DeletePropDyn,
    /// Define an own data property with the given attributes, used by object
    /// literals and class fields.
    DefineField(ConstIndex),
    DefineFieldDyn,
    /// Static initializers can run after arbitrary changes to the constructor.
    DefineStaticField(Option<ConstIndex>),
    /// Define an accessor half. `is_getter` selects which.
    DefineAccessor {
        key: ConstIndex,
        is_getter: bool,
    },
    DefineAccessorDyn {
        is_getter: bool,
    },

    // ---- object and array construction ------------------------------------
    NewObject,
    /// Bounded storage hint for a multi-property literal.
    ObjectLiteral(u8),
    NewArray,
    /// Append the top of stack to the array beneath it.
    ArrayPush,
    /// Leave the next index of the array on the stack absent, advancing its
    /// `length` past it. An elision in an array literal is a hole, not an
    /// element that happens to be `undefined`.
    ArrayHole,
    /// Spread an iterable onto the array beneath it.
    ArraySpread,
    /// Copy every own enumerable property of the top of stack onto the object
    /// beneath it, for `{...x}`.
    ObjectSpread,
    /// `{__proto__: v}` -- set the prototype of the object beneath, rather
    /// than defining a property called `__proto__`. Only the `key: value`
    /// spelling does this; a shorthand, a method or a computed key all define
    /// an ordinary property.
    SetLiteralProto,
    /// `{a, b, ...rest}` -- build an object of every own enumerable property
    /// of the source except the named ones, which the destructuring has
    /// already taken. The source is on top of the stack with the excluded
    /// keys beneath it.
    ///
    /// The keys are skipped rather than copied and removed, because a getter
    /// for one of them must not run a second time.
    ObjectRest(u16),

    // ---- operators ---------------------------------------------------------
    /// A binary operator whose right operand is a local, rather than a copy of
    /// one pushed and popped again.
    BinOpLocal {
        op: BinKind,
        local: SlotIndex,
    },
    /// A binary operator whose right operand is a small integer written in the
    /// source.
    BinOpInt {
        op: BinKind,
        imm: i32,
    },
    /// Inline the constant load without folding or rounding the arithmetic.
    BinOpConst {
        op: BinKind,
        index: ConstIndex,
    },
    /// A binary operator on two locals, with neither pushed first.
    LocalBinOpLocal {
        op: BinKind,
        left: SlotIndex,
        right: SlotIndex,
    },
    /// A binary operator on a local and a small integer.
    LocalBinOpInt {
        op: BinKind,
        left: SlotIndex,
        imm: i32,
    },
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Neg,
    /// Declare a `var` introduced by a direct `eval` inside a function: it
    /// belongs to the calling frame, not to the global object.
    DefineEvalVar(ConstIndex),
    /// A direct `eval` call: the scope descriptor says what the evaluated code
    /// can see, and the count is the number of arguments on the stack.
    DirectEval {
        scope: ConstIndex,
        spread: bool,
        argc: u16,
    },
    /// Unary plus rejects BigInt, even after object-to-primitive conversion.
    ToNumber,
    /// Increment and decrement keep BigInt in its own numeric domain.
    ToNumeric,
    /// Add or subtract one, keeping a BigInt a BigInt. The operand must
    /// already be numeric.
    Step(bool),
    Not,
    BitNot,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
    /// `==`
    Eq,
    /// `!=`
    Ne,
    /// `===`
    StrictEq,
    /// `!==`
    StrictNe,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    InstanceOf,
    /// Create a fresh private name for a `#field`, one per class evaluation.
    NewPrivateName(ConstIndex),
    /// `obj.#name`: pops the private name then the object, and throws when the
    /// object does not carry that field.
    GetPrivate,
    /// `obj.#name = v`: pops the value, the private name, then the object.
    SetPrivate,
    /// Define a private field or method, which unlike assignment does not
    /// require the field to exist already.
    DefinePrivate {
        method: bool,
    },
    /// `#name in obj`: pops the private name then the object.
    HasPrivate,
    TypeOf,
    /// `typeof` applied to a possibly-undeclared global, which must not throw.
    Void,
    /// Coerce to boolean, for the value of `!!x` and for `ToBoolean` positions
    /// that need a value rather than a branch.
    ToBoolean,
    /// `ToPropertyKey`, applied before a computed key is used.
    ToPropertyKey,
    /// `ToString`, which asks an object for a string rather than letting the
    /// concatenation ask for whichever it prefers. A template substitution is
    /// converted this way, so `${o}` reaches `toString` before `valueOf`.
    ToJsString,
    /// `ToObject`, used by `with` and by the head of a `for...in`.
    ToObject,
    /// Reject nullish values before destructuring without boxing primitives.
    RequireObjectCoercible,

    // ---- control flow ------------------------------------------------------
    Jump(Label),
    /// A comparison and the branch that reads it. Every loop condition ends in
    /// this pair, and fusing them spares a boolean its trip through the stack.
    BranchCmp {
        op: CmpOp,
        /// Whether to branch when the comparison holds.
        on_true: bool,
        target: Label,
    },
    /// The same, with both operands read from locals -- which is what a `for`
    /// loop's condition is, in full.
    BranchCmpLocals {
        op: CmpOp,
        on_true: bool,
        a: SlotIndex,
        b: SlotIndex,
        target: Label,
    },
    /// Pop and branch when falsy.
    JumpIfFalse(Label),
    /// Pop and branch when truthy.
    JumpIfTrue(Label),
    /// Branch when the top of stack is truthy, leaving it in place; pop and fall
    /// through otherwise. Implements `||`.
    JumpIfTrueKeep(Label),
    /// The `&&` counterpart.
    JumpIfFalseKeep(Label),
    /// Branch when the top of stack is neither `null` nor `undefined`, leaving
    /// it in place. Implements `??` and optional chaining.
    JumpIfNotNullishKeep(Label),
    /// Branch when the top of stack *is* nullish, popping it. Used to
    /// short-circuit an optional chain to `undefined`.
    JumpIfNullish(Label),
    /// Branch when the value on the stack is `null` or `undefined`, leaving it
    /// there either way: an optional chain needs it on the taken path too.
    JumpIfNullishKeep(Label),
    /// Compare without popping the discriminant, for `switch`.
    JumpIfStrictEq(Label),

    // ---- calls -------------------------------------------------------------
    /// Call with `argc` arguments. Stack: `callee, arg0..argN`.
    Call(u16),
    /// Call a method. Stack: `this, callee, arg0..argN`.
    CallMethod(u16),
    /// Call with the argument list built as an array, for spread calls.
    CallSpread,
    CallMethodSpread,
    /// `new callee(...)`. Stack: `callee, arg0..argN`.
    New(u16),
    NewSpread,
    /// `super(...)` in a derived constructor.
    SuperCall(u16),
    SuperCallSpread,
    Return,
    ReturnUndefined,

    /// Build a closure over nested function `index`, capturing as its
    /// descriptor says.
    Closure(SlotIndex),

    // ---- exceptions --------------------------------------------------------
    Throw,
    /// Enter a protected region; on a throw, control resumes at the label with
    /// the exception on the stack.
    PushCatch(Label),
    /// Enter a region protected by a `finally` block.
    PushFinally(Label),
    /// Leave the innermost protected region.
    PopCatch,
    /// Discard the value on the stack and throw a `TypeError` naming the
    /// constant that could not be assigned.
    ThrowConstAssign(ConstIndex),
    /// Throw a `ReferenceError` carrying the constant as its message.
    ThrowReference(ConstIndex),
    /// Open a scope for `using` declarations.
    DisposeEnter,
    /// Register the value on the stack as a disposable resource, leaving it
    /// there. The flag selects `Symbol.asyncDispose` over `Symbol.dispose`.
    DisposeAdd(bool),
    /// Call the next registered disposer, innermost first, pushing its result.
    /// With none left, close the scope and jump to the label.
    DisposeNext(Label),
    /// Run every disposer of the innermost scope and close it, chaining any
    /// errors they throw into a `SuppressedError`.
    DisposeExit,
    /// Re-enter the pending control-flow action a `finally` interrupted, whether
    /// that is a return, a throw, or a break.
    FinallyEnd,

    // ---- iteration ---------------------------------------------------------
    /// Begin `for...in`: pops an object, pushes an enumerator.
    ForInStart,
    /// Advance a `for...in` enumerator. Branches to the label when exhausted;
    /// otherwise pushes the next key.
    ForInNext(Label),
    /// Begin `for...of`: pops an iterable, pushes the iterator and its `next`.
    IterStart,
    /// Begin `for await...of`: prefer `Symbol.asyncIterator`, falling back to
    /// the synchronous protocol.
    IterStartAsync,
    /// Begin synchronous delegation with a live iterator and cached next.
    DelegateStart,
    /// Forward a completion, suspending with the exact iterator result.
    DelegateStep,
    /// Call `next` and push its raw result, which the caller awaits.
    IterNextRaw,
    /// Unpack an awaited iterator result, jumping to the label when it is done.
    IterUnpack(Label),
    /// Advance an iterator, branching to the label when done.
    IterNext(Label),
    /// One step of `yield*`: pop the value sent in, pass it to the inner
    /// iterator's `next`, and push what came back. When the inner iterator is
    /// done its return value is pushed and control jumps to the label.
    IterDelegate(Label),
    /// Collect everything the iterator has left into a new array, for a rest
    /// element in a destructuring pattern.
    IterRest,
    /// Close an iterator early and push what its `return` gave back, so that a
    /// `for await` can wait for it.
    IterCloseAwait,
    /// Close an iterator early, as an abrupt exit from a `for...of` requires.
    IterClose,

    // ---- generators and async ----------------------------------------------
    /// Parameter initialization is complete; suspend before any body code.
    GeneratorStart,
    /// Suspend and yield the top of stack.
    Yield,
    /// `yield*`: delegate to the iterator on the stack.
    YieldStar,
    /// Suspend until the awaited value settles.
    Await,

    // ---- miscellaneous -----------------------------------------------------
    /// Push the current `this`.
    This,
    /// Push the function object currently executing.
    ///
    /// Used to initialise the self-reference of a named function expression:
    /// `var f = function g() { return g; }` binds `g` inside the body, and that
    /// binding is the function itself.
    Callee,
    /// Push `new.target`.
    NewTarget,
    /// Push the home object's prototype, for `super.x`.
    SuperBase,
    /// Push the active function's `import.meta`.
    ImportMeta,
    /// Dynamic `import()`: pops the options then the specifier, and pushes a
    /// promise for the module's namespace.
    ImportCall,
    /// Push an object onto the scope chain for a `with` body.
    PushWithScope,
    /// Remove the innermost `with` scope.
    PopWithScope,
    /// Read a name, consulting the `with` scopes before the global object.
    GetWithBinding(ConstIndex),
    /// GetBindingValue for a reference already resolved by HasWithBinding.
    GetResolvedWith(ConstIndex),
    /// Sloppy deletion after exhausting the dynamic binding chain.
    DeleteGlobalBinding(ConstIndex),
    /// Assign to a name, consulting the `with` scopes first.
    SetWithBinding(ConstIndex),
    /// Pop the original with environment and then its incoming value.
    SetResolvedWith(ConstIndex),
    /// Whether the innermost `with` object has the name, used to decide whether
    /// a call's receiver is that object.
    HasWithBinding(ConstIndex),
    /// Push the `arguments` object, creating it on first use.
    Arguments,
    /// Set the inferred name of the function on the top of stack, for
    /// `const f = () => {}`.
    SetFunctionName(ConstIndex),
    /// Infer the name of an anonymous method from a computed key.
    SetFunctionNameDyn,
    /// Build a class from `[superclass, constructor]`, leaving the constructor.
    ///
    /// Links the constructor to its prototype object, the prototype object to
    /// the superclass's prototype, and the constructor itself to the superclass,
    /// which is the chain that makes both `instanceof` and inherited statics
    /// work.
    DefineClass,
    /// Record the object `super` resolves against for the function on top of the
    /// stack, which is the object beneath it. Leaves both in place.
    SetHomeObject,
    /// Like `SetHomeObject`, but with a computed key between the object and the
    /// function on the stack.
    SetHomeObjectDeep,
    /// Define a method: like [`Instr::DefineField`] but non-enumerable, as every
    /// class and object-literal method is.
    DefineMethod(ConstIndex),
    DefineMethodDyn,
    /// Define a class accessor, non-enumerable.
    DefineClassAccessor {
        key: ConstIndex,
        is_getter: bool,
    },
    DefineClassAccessorDyn {
        is_getter: bool,
    },
    /// `super.name`, which reads from the home object's prototype but with the
    /// current `this` as the receiver.
    GetSuperProp(ConstIndex),
    GetSuperPropDyn,
    /// `super.x = v`: the value is on the stack, and the write goes through
    /// the home object's prototype with `this` as the receiver.
    SetSuperProp(ConstIndex),
    SetSuperPropDyn,
    /// Build a `RegExp` from a literal's pattern and flags.
    ///
    /// A literal produces a fresh object each time it is evaluated, so the
    /// pattern is compiled at run time rather than being shared by the closure.
    NewRegExp {
        pattern: ConstIndex,
        flags: ConstIndex,
    },
    /// No operation; left behind by peephole rewrites so labels stay valid.
    Nop,
}

/// One compiled function.
pub struct FunctionBytecode {
    pub(crate) register_spans: bool,
    pub(crate) register_code: crate::vm::registers::Compiled,
    pub(crate) number_loops: Vec<crate::vm::counting::Loop>,
    pub(crate) numeric_stores: Vec<crate::vm::registers::Plan>,
    pub name: Option<JsStr>,
    pub code: Vec<Instr>,
    /// Source line of each instruction.
    pub lines: Vec<u32>,
    /// Source byte offset of each instruction, from which a stack trace
    /// recovers the exact line and column.
    pub offsets: Vec<u32>,
    pub constants: Vec<Value>,
    /// The property key each string constant names, worked out once when the
    /// function is compiled.
    ///
    /// A named property access happens far more often than it is compiled, and
    /// building the key each time means scanning the name to see whether it is
    /// an array index and taking a reference to it, only to drop both again.
    pub keys: Vec<Option<crate::value::PropKey>>,
    /// Number of declared parameters, which is what `Function.prototype.length`
    /// reports.
    pub length: u32,
    /// Frame slots needed for plain locals.
    pub num_locals: u32,
    /// Frame slots needed for boxed locals.
    pub num_boxes: u32,
    /// Fresh var slots start as undefined. Lexical slots retain their TDZ.
    pub(crate) hoisted_vars: Box<[(bool, u16)]>,
    /// How to populate each upvalue when a closure is built.
    pub captures: Vec<Capture>,
    /// Nested functions, referenced by [`Instr::Closure`].
    pub children: Vec<Ptr<FunctionBytecode>>,
    pub kind: FunctionKind,
    pub is_strict: bool,
    /// True when strictness came from a `"use strict"` directive here or in an
    /// enclosing function, rather than from being module code.
    pub own_use_strict: bool,
    pub is_arrow: bool,
    pub is_method: bool,
    /// True for a derived class constructor, whose `this` starts uninitialised.
    /// True for a derived class constructor, whose `this` starts uninitialised.
    pub is_derived_constructor: bool,
    /// True when the body mentions `arguments`, so the frame must materialise it.
    pub uses_arguments: bool,
    /// Box slot of each parameter of a function whose `arguments` object is
    /// mapped: sloppy code with a simple parameter list, where the two names
    /// for an argument are one binding. Empty for every other function.
    pub mapped_args: Vec<SlotIndex>,
    /// True when the body contains a direct `eval`, which forces every binding
    /// into a box because `eval` may reference any of them.
    pub has_direct_eval: bool,
    /// The scopes a direct `eval` in this function can see, one entry per
    /// call site.
    pub eval_scopes: Vec<EvalScope>,
    /// True for the body of a script or an `eval`, where a `var` becomes a
    /// property of the variable environment rather than a frame slot.
    pub is_global_scope: bool,
    /// Source text of the function, for `Function.prototype.toString`.
    pub source: Option<JsStr>,
    /// Name of the file the source came from, reported by stack traces.
    pub filename: Option<JsStr>,
    /// Byte range of the function's own text within `source`, which is what
    /// `Function.prototype.toString` gives back.
    pub source_range: Option<(u32, u32)>,
    pub line: u32,
}

impl FunctionBytecode {
    /// A function with no code, for a recycled frame to point at.
    ///
    /// A frame in the pool must hold nothing the collector cannot see, and its
    /// `func` and `closure` are the two fields that cannot simply be emptied.
    /// This stands in for both until the frame is used again.
    pub fn blank() -> FunctionBytecode {
        FunctionBytecode {
            name: None,
            register_spans: false,
            register_code: Default::default(),
            number_loops: Vec::new(),
            numeric_stores: Vec::new(),
            code: Vec::new(),
            lines: Vec::new(),
            offsets: Vec::new(),
            constants: Vec::new(),
            keys: Vec::new(),
            length: 0,
            num_locals: 0,
            num_boxes: 0,
            hoisted_vars: Default::default(),
            captures: Vec::new(),
            children: Vec::new(),
            kind: FunctionKind::Normal,
            is_strict: false,
            own_use_strict: false,
            is_arrow: false,
            is_method: false,
            is_derived_constructor: false,
            uses_arguments: false,
            mapped_args: Vec::new(),
            has_direct_eval: false,
            eval_scopes: Vec::new(),
            is_global_scope: false,
            source: None,
            filename: None,
            source_range: None,
            line: 0,
        }
    }

    /// The key a string constant names, or `None` if the constant is not one.
    #[inline]
    pub fn key_at(&self, index: ConstIndex) -> Option<&crate::value::PropKey> {
        self.keys.get(index as usize)?.as_ref()
    }

    /// Work out the key for every string constant.
    pub fn index_keys(constants: &[Value]) -> Vec<Option<crate::value::PropKey>> {
        constants
            .iter()
            .map(|c| match c {
                Value::Str(s) => Some(crate::value::PropKey::from_string(s)),
                _ => None,
            })
            .collect()
    }

    /// The maximum stack depth the code can reach, computed by walking the
    /// instruction stream. Used to size a frame in one allocation.
    pub fn max_stack(&self) -> usize {
        // A conservative bound: no instruction pushes more than two values, so
        // the depth can never exceed twice the instruction count.
        self.code.len() * 2 + 8
    }
}

impl core::fmt::Debug for FunctionBytecode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "FunctionBytecode({}, {} instrs)",
            self.name
                .as_ref()
                .map(|n| n.to_string_lossy())
                .unwrap_or_else(|| "<anonymous>".to_string()),
            self.code.len()
        )
    }
}

/// A callable closure: compiled code plus the cells it captured.
pub struct Closure {
    pub func: Ptr<FunctionBytecode>,
    pub upvalues: Vec<Gc<VarBox>>,
    /// The object `super` resolves against, for methods.
    pub home_object: Option<Gc<crate::object::JsObject>>,
    /// `this` captured at creation, for arrows.
    ///
    /// Held inline rather than behind a box: a closure is one allocation
    /// whichever way, and an arrow -- which is most functions in modern code
    /// -- would otherwise cost two more just to record what it captured.
    pub captured_this: Option<Value>,
    /// `new.target` captured at creation, for arrows: an arrow has none of its
    /// own and reports the enclosing function's.
    pub captured_new_target: Option<Value>,
    /// For an arrow written inside a derived constructor, the cell that says
    /// whether `super()` has run.
    pub captured_derived_this: Option<Gc<VarBox>>,
    /// The active constructor for a lexical super call. It may differ from
    /// new.target and must not be inferred from a public prototype property.
    pub captured_constructor: Option<Gc<crate::object::JsObject>>,
    /// The `with` objects in scope where the function was written, which stay
    /// part of its scope chain however it is later called.
    pub with_scopes: Vec<Value>,
}

impl Closure {
    /// A closure over nothing, paired with [`FunctionBytecode::blank`].
    pub fn blank(func: Ptr<FunctionBytecode>) -> Closure {
        Closure {
            func,
            upvalues: Vec::new(),
            home_object: None,
            captured_this: None,
            captured_new_target: None,
            captured_derived_this: None,
            captured_constructor: None,
            with_scopes: Vec::new(),
        }
    }
}

impl Trace for Closure {
    fn trace(&self, tracer: &mut dyn Tracer) {
        for u in &self.upvalues {
            tracer.visit(u);
        }
        if let Some(t) = &self.captured_new_target {
            t.trace(tracer);
        }
        if let Some(c) = &self.captured_derived_this {
            tracer.visit(c);
        }
        if let Some(c) = &self.captured_constructor {
            tracer.visit(c);
        }
        for w in &self.with_scopes {
            w.trace(tracer);
        }
        if let Some(h) = &self.home_object {
            tracer.visit(h);
        }
        if let Some(t) = &self.captured_this {
            t.trace(tracer);
        }
    }

    fn clear(&mut self) {
        self.upvalues.clear();
        self.home_object = None;
        self.captured_this = None;
    }
}

/// A builder that tracks labels while instructions are still being appended.
///
/// Jump targets are not known when the jump is emitted, so a forward jump is
/// written with a placeholder and patched once its target is reached.
#[derive(Default)]
pub struct CodeBuilder {
    pub code: Vec<Instr>,
    pub lines: Vec<u32>,
    pub offsets: Vec<u32>,
    pub constants: Vec<Value>,
}

/// Call `f` with every jump target an instruction carries.
pub(crate) fn for_each_label(instr: &mut Instr, mut f: impl FnMut(&mut Label)) {
    use Instr::*;
    match instr {
        Jump(l)
        | JumpIfFalse(l)
        | JumpIfTrue(l)
        | JumpIfTrueKeep(l)
        | JumpIfFalseKeep(l)
        | JumpIfNotNullishKeep(l)
        | JumpIfNullish(l)
        | JumpIfNullishKeep(l)
        | JumpIfStrictEq(l)
        | PushCatch(l)
        | PushFinally(l)
        | DisposeNext(l)
        | ForInNext(l)
        | IterUnpack(l)
        | IterNext(l)
        | IterDelegate(l)
        | BranchCmp { target: l, .. }
        | BranchCmpLocals { target: l, .. } => f(l),
        _ => {}
    }
}

/// Whether an instruction consumes the top of the stack and pushes nothing,
/// which is what makes the surrounding `Dup`/`Pop` pair redundant.
fn stores_one(instr: &Instr) -> bool {
    matches!(
        instr,
        Instr::SetLocal(_)
            | Instr::InitLocal(_)
            | Instr::SetBox(_)
            | Instr::InitBox(_)
            | Instr::SetUpvalue(_)
            | Instr::SetUpvalueChecked(_)
            | Instr::SetGlobal(_)
            | Instr::InitGlobalLexical(_)
    )
}

/// Remove sequences the compiler emits that do no work.
///
/// Each construct is compiled on its own terms, which is what keeps the
/// compiler readable, but it leaves patterns behind where two constructs meet.
/// An assignment used as a statement is the clearest: the expression form has
/// to leave its value behind, so a statement discards it immediately, and the
/// stack traffic in between is pure cost.
///
/// Every rewrite here preserves the stack effect of the sequence it replaces,
/// and none is applied across a jump target, since code entered from elsewhere
/// is not the sequence that was matched.
pub fn optimize(code: &mut Vec<Instr>, lines: &mut Vec<u32>, offsets: &mut Vec<u32>) {
    // Twice, because removing one sequence uncovers the next: a `for` loop's
    // `i++` only looks like a bare step once the value it discards is gone.
    // Reuse the same target table for jump threading and remapping.
    // Small functions avoid heap scratch entirely. Larger ones reserve
    // once, including the end-of-code sentinel, across all passes.
    let len = code.len();
    let mut short_labels = [0; 65];
    let mut short_flags = [false; 129];
    let (mut long_labels, mut long_flags);
    let (labels, flags) = if len <= 64 {
        (&mut short_labels[..], &mut short_flags[..])
    } else {
        long_labels = vec![0; len + 1];
        long_flags = vec![false; 2 * len + 1];
        (&mut long_labels[..], &mut long_flags[..])
    };
    while optimize_once(code, lines, offsets, labels, flags) {}
}

/// Point every jump at where it would actually end up.
///
/// A jump to a jump is common where one construct ends inside another -- a
/// `break` out of a loop inside an `if`, a `return` from a `try`. Following
/// the chain here means the interpreter never has to.
fn thread_jumps(code: &mut [Instr], dest: &mut [Label]) -> bool {
    // No unconditional jump can be the target of a chain in this case.
    if !code.iter().any(|i| matches!(i, Instr::Jump(_))) {
        return false;
    }
    for (i, slot) in dest.iter_mut().enumerate() {
        let mut at = i;
        for _ in 0..code.len() {
            match code.get(at) {
                Some(Instr::Jump(next)) if (*next as usize) != at => at = *next as usize,
                _ => break,
            }
        }
        *slot = at as Label;
    }
    let mut changed = false;
    for instr in code.iter_mut() {
        for_each_label(instr, |l| {
            if let Some(&to) = dest.get(*l as usize) {
                if to != *l {
                    *l = to;
                    changed = true;
                }
            }
        });
    }
    changed
}

/// Mark what cannot be reached: everything after a jump, a return or a throw,
/// up to the next instruction something jumps to.
fn mark_unreachable(code: &[Instr], is_target: &[bool], remove: &mut [bool]) {
    let mut dead = false;
    for (i, instr) in code.iter().enumerate() {
        if dead && is_target[i] {
            dead = false;
        }
        if dead {
            remove[i] = true;
            continue;
        }
        dead = matches!(
            instr,
            Instr::Jump(_) | Instr::Return | Instr::ReturnUndefined | Instr::Throw
        );
    }
}

/// What an instruction pushes, when that is a constant the optimiser can
/// reason about. `None` for anything else, including the constant pool, whose
/// entries are values rather than instructions.
fn pushed_constant(instr: &Instr) -> Option<Option<i32>> {
    Some(match instr {
        Instr::Int(n) => Some(*n),
        Instr::True => Some(1),
        Instr::False | Instr::Null | Instr::Undefined => None,
        _ => return None,
    })
}

/// One sweep, reporting whether it changed anything.
fn optimize_once(
    code: &mut Vec<Instr>,
    lines: &mut Vec<u32>,
    offsets: &mut Vec<u32>,
    labels: &mut [Label],
    flags: &mut [bool],
) -> bool {
    if code.is_empty() {
        return false;
    }
    let n = code.len();
    let threaded = thread_jumps(code, &mut labels[..n]);
    let flags = &mut flags[..2 * n + 1];
    flags.fill(false);
    let (is_target, remove) = flags.split_at_mut(n + 1);
    for instr in code.iter_mut() {
        for_each_label(instr, |l| {
            if let Some(slot) = is_target.get_mut(*l as usize) {
                *slot = true;
            }
        });
    }

    mark_unreachable(code, is_target, remove);
    // An interior instruction reached from elsewhere makes the match unsafe.
    let free = |from: usize, to: usize| (from..=to).all(|i| !is_target[i]);
    let mut i = 0;
    while i + 1 < code.len() {
        // What cannot run is not worth rewriting.
        if remove[i] {
            i += 1;
            continue;
        }
        // A jump to the very next instruction is the instruction after it.
        if let Instr::Jump(t) = code[i] {
            if t as usize == i + 1 {
                remove[i] = true;
                i += 1;
                continue;
            }
        }
        // An instruction that does nothing.
        if code[i] == Instr::Nop {
            remove[i] = true;
            i += 1;
            continue;
        }
        // Negating a condition is branching the other way.
        if free(i + 1, i + 1) && code[i] == Instr::Not {
            let flipped = match code[i + 1] {
                Instr::JumpIfFalse(t) => Some(Instr::JumpIfTrue(t)),
                Instr::JumpIfTrue(t) => Some(Instr::JumpIfFalse(t)),
                _ => None,
            };
            if let Some(flipped) = flipped {
                code[i] = flipped;
                remove[i + 1] = true;
                i += 2;
                continue;
            }
        }
        // A branch on a constant is not a branch.
        if free(i + 1, i + 1) {
            if let Some(value) = pushed_constant(&code[i]) {
                let holds = value.is_some_and(|n| n != 0);
                let taken = match code[i + 1] {
                    Instr::JumpIfFalse(t) => Some((!holds, t)),
                    Instr::JumpIfTrue(t) => Some((holds, t)),
                    _ => None,
                };
                if let Some((taken, target)) = taken {
                    // Either way the constant is pushed and popped for
                    // nothing; what is left is a jump, or not even that.
                    remove[i + 1] = true;
                    if taken {
                        code[i] = Instr::Jump(target);
                    } else {
                        remove[i] = true;
                    }
                    i += 2;
                    continue;
                }
            }
        }
        // Two constants and an operator, worked out here rather than on every
        // run. Only when the answer is an integer: the rest -- an overflow, a
        // division that does not divide, a negative zero -- is float
        // arithmetic, and belongs where that is done.
        if i + 2 < code.len() && free(i + 1, i + 2) {
            if let (Instr::Int(a), Instr::Int(b)) = (&code[i], &code[i + 1]) {
                if let Some(v) = bin_kind(&code[i + 2]).and_then(|op| int_binop(op, *a, *b)) {
                    code[i] = Instr::Int(v);
                    remove[i + 1] = true;
                    remove[i + 2] = true;
                    i += 3;
                    continue;
                }
            }
        }
        if free(i + 1, i + 1) {
            if let (Instr::Int(a), Instr::BinOpInt { op, imm }) = (&code[i], &code[i + 1]) {
                if let Some(v) = int_binop(*op, *a, *imm) {
                    code[i] = Instr::Int(v);
                    remove[i + 1] = true;
                    i += 2;
                    continue;
                }
            }
        }
        // `-1` is a negation of a literal, and `-0` is not an integer.
        if free(i + 1, i + 1) {
            if let (Instr::Int(a), Instr::Neg) = (&code[i], &code[i + 1]) {
                if *a != 0 {
                    if let Some(v) = a.checked_neg() {
                        code[i] = Instr::Int(v);
                        remove[i + 1] = true;
                        i += 2;
                        continue;
                    }
                }
            }
        }
        if free(i + 1, i + 1) {
            if let (Instr::LoadArg(arg), Instr::SetLocal(local) | Instr::InitLocal(local)) =
                (code[i], code[i + 1])
            {
                code[i] = Instr::BindArgument { arg, local };
                remove[i + 1] = true;
                i += 2;
                continue;
            }
        }
        // `x.name`, which the two halves of would otherwise pass through the
        // stack.
        if let (Instr::GetLocal(local), Instr::GetProp(key)) = (&code[i], &code[i + 1]) {
            if free(i + 1, i + 1) {
                let (local, key) = (*local, *key);
                code[i] = Instr::GetLocalProp {
                    local,
                    key,
                    keep: false,
                };
                remove[i + 1] = true;
                i += 2;
                continue;
            }
        }
        // The same read with the object kept beneath it, which is how a method
        // call reaches its receiver and how `x.n += 1` reaches its target.
        if i + 2 < code.len() && free(i + 1, i + 2) {
            if let (Instr::GetLocal(local), Instr::Dup, Instr::GetProp(key)) =
                (&code[i], &code[i + 1], &code[i + 2])
            {
                let (local, key) = (*local, *key);
                code[i] = Instr::GetLocalProp {
                    local,
                    key,
                    keep: true,
                };
                remove[i + 1] = true;
                remove[i + 2] = true;
                i += 3;
                continue;
            }
        }
        // An assignment used as a statement, whose result nobody reads.
        if code[i + 1] == Instr::Pop && free(i + 1, i + 1) {
            let plain = match code[i] {
                Instr::SetPropKeepValue(k) => Some(Instr::SetProp(k)),
                Instr::SetPropDynKeepValue => Some(Instr::SetPropDyn),
                _ => None,
            };
            if let Some(plain) = plain {
                code[i] = plain;
                remove[i + 1] = true;
                i += 2;
                continue;
            }
        }
        // A loop condition, in full: two locals, compared, branched on.
        if i + 2 < code.len() && free(i + 1, i + 2) {
            if let (
                Instr::GetLocal(a),
                Instr::GetLocal(b),
                Instr::BranchCmp {
                    op,
                    on_true,
                    target,
                },
            ) = (&code[i], &code[i + 1], &code[i + 2])
            {
                let (a, b) = (*a, *b);
                code[i] = Instr::BranchCmpLocals {
                    op: *op,
                    on_true: *on_true,
                    a,
                    b,
                    target: *target,
                };
                remove[i + 1] = true;
                remove[i + 2] = true;
                i += 3;
                continue;
            }
        }
        // The same again, with the left operand a local too, which the pass
        // above uncovers by taking the right one off the stack first.
        if free(i + 1, i + 1) {
            if let Instr::GetLocal(left) = code[i] {
                let fused = match code[i + 1] {
                    Instr::BinOpLocal { op, local } => Some(Instr::LocalBinOpLocal {
                        op,
                        left,
                        right: local,
                    }),
                    Instr::BinOpInt { op, imm } => Some(Instr::LocalBinOpInt { op, left, imm }),
                    _ => None,
                };
                if let Some(fused) = fused {
                    code[i] = fused;
                    remove[i + 1] = true;
                    i += 2;
                    continue;
                }
            }
        }
        // A binary operator whose right operand was just pushed.
        if free(i + 1, i + 1) {
            if let Some(op) = bin_kind(&code[i + 1]) {
                let fused = match code[i] {
                    Instr::GetLocal(local) => Some(Instr::BinOpLocal { op, local }),
                    Instr::Int(imm) => Some(Instr::BinOpInt { op, imm }),
                    Instr::Const(index) => Some(Instr::BinOpConst { op, index }),
                    _ => None,
                };
                if let Some(fused) = fused {
                    code[i] = fused;
                    remove[i + 1] = true;
                    i += 2;
                    continue;
                }
            }
        }
        // A comparison and the branch that reads it.
        if let Some(op) = cmp_op(&code[i]) {
            let branch = match code[i + 1] {
                Instr::JumpIfFalse(t) => Some((false, t)),
                Instr::JumpIfTrue(t) => Some((true, t)),
                _ => None,
            };
            if let Some((on_true, target)) = branch {
                if free(i + 1, i + 1) {
                    code[i] = Instr::BranchCmp {
                        op,
                        on_true,
                        target,
                    };
                    remove[i + 1] = true;
                    i += 2;
                    continue;
                }
            }
        }
        // `x++` with its result discarded, once the sequence below has taken
        // the discarding away.
        if i + 3 < code.len() && free(i + 1, i + 3) {
            if let (Instr::GetLocal(from), Instr::ToNumeric, Instr::Step(up), Instr::SetLocal(to)) =
                (&code[i], &code[i + 1], &code[i + 2], &code[i + 3])
            {
                if from == to {
                    let (local, up) = (*from, *up);
                    code[i] = Instr::StepLocal { local, up };
                    remove[i + 1] = true;
                    remove[i + 2] = true;
                    remove[i + 3] = true;
                    i += 4;
                    continue;
                }
            }
        }
        // `x = v` as a statement: the value is duplicated for an expression
        // result nobody reads.
        if code[i] == Instr::Dup
            && i + 2 < code.len()
            && stores_one(&code[i + 1])
            && code[i + 2] == Instr::Pop
            && free(i + 1, i + 2)
        {
            remove[i] = true;
            remove[i + 2] = true;
            i += 3;
            continue;
        }
        // `x++` as a statement, which keeps the value from before the step for
        // the same reason and discards it just as quickly.
        if code[i] == Instr::Dup
            && i + 3 < code.len()
            && matches!(code[i + 1], Instr::Step(_))
            && stores_one(&code[i + 2])
            && code[i + 3] == Instr::Pop
            && free(i + 1, i + 3)
        {
            remove[i] = true;
            remove[i + 3] = true;
            i += 4;
            continue;
        }
        i += 1;
    }

    if !remove.iter().any(|&r| r) {
        return threaded;
    }

    // Where each old index ends up. A jump to a removed instruction lands on
    // whatever follows it, which is where control would have arrived anyway.
    let moved = &mut labels[..=n];
    let mut next = 0u32;
    for (old, slot) in moved.iter_mut().enumerate() {
        *slot = next;
        if old < code.len() && !remove[old] {
            next += 1;
        }
    }

    let mut kept = 0;
    for (old, &dropped) in remove.iter().enumerate() {
        if dropped {
            continue;
        }
        code.swap(kept, old);
        lines.swap(kept, old);
        offsets.swap(kept, old);
        kept += 1;
    }
    code.truncate(kept);
    lines.truncate(kept);
    offsets.truncate(kept);

    for instr in code.iter_mut() {
        for_each_label(instr, |l| *l = moved[*l as usize]);
    }

    // An instruction whose jump target `for_each_label` does not know about
    // keeps an index into the code as it was before this pass, which is a
    // silent wrong jump rather than a crash. Saying so here turns the next
    // instruction that grows a target into a failure that names itself.
    let len = code.len();
    for instr in code.iter_mut() {
        for_each_label(instr, |l| {
            assert!(
                *l as usize <= len,
                "a jump target survived the peephole pass unmapped; \
                 `for_each_label` is missing an instruction"
            );
        });
    }
    true
}

/// The binary operator a fused instruction applies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinKind {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    UShr,
}

/// A binary operator on two integers, when the answer is one too.
///
/// `None` means the operands or the result need the full arithmetic: an
/// overflow, a division, or an operator whose result is not an integer.
#[inline(always)]
pub(crate) fn int_binop(op: BinKind, x: i32, y: i32) -> Option<i32> {
    match op {
        BinKind::Add => x.checked_add(y),
        BinKind::Sub => x.checked_sub(y),
        BinKind::Mul if (x == 0 && y < 0) || (y == 0 && x < 0) => None,
        BinKind::Mul => x.checked_mul(y),
        BinKind::BitAnd => Some(x & y),
        BinKind::BitOr => Some(x | y),
        BinKind::BitXor => Some(x ^ y),
        // The shift count is taken modulo 32, as the language says.
        BinKind::Shl => Some(x.wrapping_shl(y as u32 & 31)),
        BinKind::Shr => Some(x.wrapping_shr(y as u32 & 31)),
        // An unsigned shift of a negative number is not an `i32`.
        BinKind::UShr => i32::try_from((x as u32) >> (y as u32 & 31)).ok(),
        BinKind::Div => int_div(x, y),
        BinKind::Mod => int_rem(x, y),
        BinKind::Pow => None,
    }
}

/// `x / y` when the answer is an integer, and a positive one where the
/// language would give a negative zero.
#[inline(always)]
fn int_div(x: i32, y: i32) -> Option<i32> {
    // Dividing by zero gives an infinity, and `0 / -1` gives negative zero;
    // neither is an integer. `checked_rem` rather than `%`, because the
    // remainder of `i32::MIN` by `-1` overflows.
    if y == 0 || x.checked_rem(y) != Some(0) || (x == 0 && y < 0) {
        return None;
    }
    x.checked_div(y)
}

/// `x % y` when the answer is an integer.
#[inline(always)]
fn int_rem(x: i32, y: i32) -> Option<i32> {
    if y == 0 {
        return None;
    }
    let r = x.checked_rem(y)?;
    // A remainder of zero from a negative dividend is negative zero, which is
    // not an integer either.
    if r == 0 && x < 0 {
        return None;
    }
    Some(r)
}
/// The binary operator an instruction stands for, if it is one.
pub(crate) fn bin_kind(instr: &Instr) -> Option<BinKind> {
    Some(match instr {
        Instr::Add => BinKind::Add,
        Instr::Sub => BinKind::Sub,
        Instr::Mul => BinKind::Mul,
        Instr::Div => BinKind::Div,
        Instr::Mod => BinKind::Mod,
        Instr::Pow => BinKind::Pow,
        Instr::BitAnd => BinKind::BitAnd,
        Instr::BitOr => BinKind::BitOr,
        Instr::BitXor => BinKind::BitXor,
        Instr::Shl => BinKind::Shl,
        Instr::Shr => BinKind::Shr,
        Instr::UShr => BinKind::UShr,
        _ => return None,
    })
}

/// Which comparison [`Instr::BranchCmp`] performs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CmpOp {
    Lt,
    Le,
    Gt,
    Ge,
    /// `==`, which converts and so can run arbitrary code.
    Eq,
    Ne,
    StrictEq,
    StrictNe,
}

/// The comparison an instruction stands for, if it is one.
pub(crate) fn cmp_op(instr: &Instr) -> Option<CmpOp> {
    Some(match instr {
        Instr::Lt => CmpOp::Lt,
        Instr::Le => CmpOp::Le,
        Instr::Gt => CmpOp::Gt,
        Instr::Ge => CmpOp::Ge,
        Instr::Eq => CmpOp::Eq,
        Instr::Ne => CmpOp::Ne,
        Instr::StrictEq => CmpOp::StrictEq,
        Instr::StrictNe => CmpOp::StrictNe,
        _ => return None,
    })
}

/// A jump whose target is not yet known.
#[derive(Clone, Copy, Debug)]
pub struct Patch(usize);

impl CodeBuilder {
    pub fn new() -> CodeBuilder {
        CodeBuilder::default()
    }

    /// Append an instruction attributed to `line` and source offset `offset`.
    pub fn emit(&mut self, instr: Instr, line: u32, offset: u32) -> usize {
        self.code.push(instr);
        self.lines.push(line);
        self.offsets.push(offset);
        self.code.len() - 1
    }

    /// Append a jump with an unset target, to be resolved by [`Self::patch`].
    pub fn emit_jump(&mut self, make: fn(Label) -> Instr, line: u32, offset: u32) -> Patch {
        let at = self.emit(make(Label::MAX), line, offset);
        Patch(at)
    }

    /// The index the next instruction will occupy, i.e. a backward jump target.
    #[inline]
    pub fn here(&self) -> Label {
        self.code.len() as Label
    }

    /// Resolve a forward jump to the current position.
    pub fn patch(&mut self, p: Patch) {
        let target = self.here();
        self.patch_to(p, target);
    }

    /// Resolve a forward jump to an explicit target.
    pub fn patch_to(&mut self, p: Patch, target: Label) {
        use Instr::*;
        let instr = &mut self.code[p.0];
        *instr = match *instr {
            Jump(_) => Jump(target),
            JumpIfFalse(_) => JumpIfFalse(target),
            JumpIfTrue(_) => JumpIfTrue(target),
            JumpIfTrueKeep(_) => JumpIfTrueKeep(target),
            JumpIfFalseKeep(_) => JumpIfFalseKeep(target),
            JumpIfNotNullishKeep(_) => JumpIfNotNullishKeep(target),
            JumpIfNullish(_) => JumpIfNullish(target),
            JumpIfNullishKeep(_) => JumpIfNullishKeep(target),
            JumpIfStrictEq(_) => JumpIfStrictEq(target),
            PushCatch(_) => PushCatch(target),
            PushFinally(_) => PushFinally(target),
            DisposeNext(_) => DisposeNext(target),
            ForInNext(_) => ForInNext(target),
            IterNext(_) => IterNext(target),
            IterDelegate(_) => IterDelegate(target),
            IterUnpack(_) => IterUnpack(target),
            other => panic!("patch applied to a non-jump instruction: {other:?}"),
        };
    }

    /// Intern a constant, reusing an existing slot when the value is already
    /// present. Only primitives are deduplicated; objects have identity.
    pub fn constant(&mut self, v: Value) -> ConstIndex {
        for (i, existing) in self.constants.iter().enumerate() {
            if Value::same_value(existing, &v) && !v.is_object() {
                return i as ConstIndex;
            }
        }
        self.constants.push(v);
        (self.constants.len() - 1) as ConstIndex
    }

    /// Intern a string constant.
    pub fn string_constant(&mut self, s: JsStr) -> ConstIndex {
        self.constant(Value::Str(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::string::JsString;

    #[test]
    fn forward_jumps_are_patched_to_the_right_target() {
        let mut b = CodeBuilder::new();
        b.emit(Instr::True, 1, 0);
        let p = b.emit_jump(Instr::JumpIfFalse, 1, 0);
        b.emit(Instr::Int(1), 1, 0);
        b.patch(p);
        b.emit(Instr::Int(2), 1, 0);
        assert_eq!(b.code[1], Instr::JumpIfFalse(3));
    }

    #[test]
    fn backward_jumps_use_a_recorded_position() {
        let mut b = CodeBuilder::new();
        let top = b.here();
        b.emit(Instr::Int(1), 1, 0);
        b.emit(Instr::Jump(top), 1, 0);
        assert_eq!(b.code[1], Instr::Jump(0));
    }

    #[test]
    fn primitive_constants_are_deduplicated() {
        let mut b = CodeBuilder::new();
        let a = b.string_constant(JsString::from_str("x"));
        let c = b.string_constant(JsString::from_str("x"));
        assert_eq!(a, c, "equal strings share a pool slot");
        let d = b.constant(Value::Int(1));
        let e = b.constant(Value::Float(1.5));
        assert_ne!(d, e);
        assert_eq!(b.constants.len(), 3);
    }

    #[test]
    #[should_panic(expected = "non-jump instruction")]
    fn patching_a_non_jump_is_a_bug() {
        let mut b = CodeBuilder::new();
        let at = b.emit(Instr::Nop, 1, 0);
        b.patch(Patch(at));
    }
}

#[cfg(test)]
mod peephole_tests {
    use super::*;

    /// Optimise a code vector, with throwaway line and offset tables.
    fn opt(mut code: Vec<Instr>) -> Vec<Instr> {
        let mut lines = vec![0; code.len()];
        let mut offsets = vec![0; code.len()];
        optimize(&mut code, &mut lines, &mut offsets);
        code
    }

    #[test]
    fn a_jump_over_a_removed_sequence_follows_it() {
        // The branch aims past `Dup; SetLocal; Pop`, of which two go away, so
        // its target has to come back by two with them.
        let code = opt(vec![
            Instr::GetLocal(0),
            Instr::JumpIfFalse(6),
            Instr::Int(1),
            Instr::Dup,
            Instr::SetLocal(0),
            Instr::Pop,
            Instr::Return,
        ]);
        assert_eq!(
            code,
            vec![
                Instr::GetLocal(0),
                Instr::JumpIfFalse(4),
                Instr::Int(1),
                Instr::SetLocal(0),
                Instr::Return,
            ]
        );
    }

    #[test]
    fn a_sequence_entered_from_elsewhere_is_left_alone() {
        // Jumping into the middle means the `Dup` did not necessarily run, so
        // the three are not the sequence they look like.
        let code = vec![
            Instr::GetLocal(0),
            Instr::JumpIfFalse(3),
            Instr::Dup,
            Instr::SetLocal(0),
            Instr::Pop,
            Instr::Return,
        ];
        assert_eq!(opt(code.clone()), code);
    }

    #[test]
    fn what_cannot_run_is_removed() {
        // Everything between a return and the next place something jumps to.
        let code = opt(vec![
            Instr::GetLocal(0),
            Instr::Return,
            Instr::Int(1),
            Instr::Pop,
            Instr::ReturnUndefined,
        ]);
        assert_eq!(code, vec![Instr::GetLocal(0), Instr::Return]);
        // Unless something jumps into it.
        let code = opt(vec![
            Instr::GetLocal(0),
            Instr::JumpIfFalse(3),
            Instr::Return,
            Instr::Int(1),
            Instr::Return,
        ]);
        assert_eq!(code.len(), 5, "{code:?}");
    }

    #[test]
    fn constant_arithmetic_is_worked_out_once() {
        // `1 + 2`, and then `3 * 4`, without running anything.
        let code = opt(vec![
            Instr::Int(1),
            Instr::Int(2),
            Instr::Add,
            Instr::Int(4),
            Instr::Mul,
            Instr::Return,
        ]);
        assert_eq!(code, vec![Instr::Int(12), Instr::Return]);
        // Not when the answer is not an integer: `1 / 0` is an infinity,
        // `0 / -1` is a negative zero and `5 / 2` is a fraction, all of which
        // the float arithmetic has to produce at run time. The division may
        // still be folded *into* an instruction; what must not happen is the
        // answer being decided here.
        for (a, b) in [(1, 0), (0, -1), (5, 2), (i32::MIN, -1)] {
            let code = opt(vec![
                Instr::Int(a),
                Instr::Int(b),
                Instr::Div,
                Instr::Return,
            ]);
            assert!(
                code.len() > 2 || !matches!(code[0], Instr::Int(_)),
                "{a} / {b} was worked out as {code:?}"
            );
        }
    }

    #[test]
    fn a_branch_that_cannot_go_both_ways_is_not_a_branch() {
        // `while (true)` tests a constant.
        let code = opt(vec![
            Instr::True,
            Instr::JumpIfFalse(4),
            Instr::GetLocal(0),
            Instr::Jump(0),
            Instr::Return,
        ]);
        // The return past the loop is unreachable once the test is gone, so
        // it goes too.
        assert_eq!(code, vec![Instr::GetLocal(0), Instr::Jump(0)]);
        // `if (0)` takes the other one.
        let code = opt(vec![
            Instr::Int(0),
            Instr::JumpIfFalse(3),
            Instr::Int(1),
            Instr::Return,
        ]);
        // Once the branch is settled the body cannot run, and the jump over
        // it has nowhere left to go: all that is left is the return.
        assert_eq!(code, vec![Instr::Return]);
    }

    #[test]
    fn a_jump_to_a_jump_goes_where_it_ends_up() {
        let code = opt(vec![
            Instr::GetLocal(0),
            Instr::JumpIfFalse(3),
            Instr::Return,
            Instr::Jump(4),
            Instr::ReturnUndefined,
        ]);
        // The branch now aims at the return itself, and the jump that stood
        // in the way is gone with it.
        assert_eq!(
            code,
            vec![
                Instr::GetLocal(0),
                Instr::JumpIfFalse(3),
                Instr::Return,
                Instr::ReturnUndefined,
            ]
        );
    }

    #[test]
    fn negating_a_condition_branches_the_other_way() {
        let code = opt(vec![
            Instr::GetLocal(0),
            Instr::Not,
            Instr::JumpIfFalse(4),
            Instr::Return,
            Instr::ReturnUndefined,
        ]);
        assert_eq!(
            code,
            vec![
                Instr::GetLocal(0),
                Instr::JumpIfTrue(3),
                Instr::Return,
                Instr::ReturnUndefined,
            ]
        );
    }

    #[test]
    fn a_loop_condition_becomes_one_instruction() {
        let code = opt(vec![
            Instr::GetLocal(0),
            Instr::GetLocal(1),
            Instr::Lt,
            Instr::JumpIfFalse(5),
            Instr::Jump(0),
            Instr::Return,
        ]);
        assert_eq!(
            code,
            vec![
                Instr::BranchCmpLocals {
                    op: CmpOp::Lt,
                    on_true: false,
                    a: 0,
                    b: 1,
                    target: 2,
                },
                Instr::Jump(0),
                Instr::Return,
            ]
        );
    }

    #[test]
    fn every_jump_target_is_still_in_range() {
        // The pass rewrites targets by hand, so an instruction it does not
        // know to be a jump keeps a stale index. Each of these carries one.
        let carriers = [
            Instr::Jump(2),
            Instr::JumpIfFalse(2),
            Instr::JumpIfTrue(2),
            Instr::JumpIfTrueKeep(2),
            Instr::JumpIfFalseKeep(2),
            Instr::JumpIfNotNullishKeep(2),
            Instr::JumpIfNullish(2),
            Instr::JumpIfNullishKeep(2),
            Instr::JumpIfStrictEq(2),
            Instr::PushCatch(2),
            Instr::PushFinally(2),
            Instr::DisposeNext(2),
            Instr::ForInNext(2),
            Instr::IterUnpack(2),
            Instr::IterNext(2),
            Instr::IterDelegate(2),
            Instr::BranchCmp {
                op: CmpOp::Lt,
                on_true: false,
                target: 2,
            },
            Instr::BranchCmpLocals {
                op: CmpOp::Lt,
                on_true: false,
                a: 0,
                b: 1,
                target: 2,
            },
        ];
        for carrier in carriers {
            let mut seen = 0;
            let mut probe = carrier;
            for_each_label(&mut probe, |_| seen += 1);
            assert_eq!(seen, 1, "{carrier:?} carries a target nobody remaps");
        }
    }
}
