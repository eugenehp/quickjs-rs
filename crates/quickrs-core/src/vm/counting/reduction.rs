//! Guarded scalar reductions over a stable input graph.
//!
//! Decode one cycle of the index-dependent choices into ordered numeric
//! updates. No script, getters with effects, external allocations or unknown
//! conversions may execute during decoding. A guard miss leaves the VM at
//! the loop header. Nothing is retained across calls or a budget poll.
use super::*;
mod effects;
mod integer;
use crate::builtins::{function, string};
use crate::names::WellKnownSymbol;
use crate::object::PropValue;
pub(in crate::vm) use effects::ordinary_species;

#[derive(Clone, Copy)]
enum Term {
    Constant(f64),
    Index,
    Digits(usize),
    Binary(BinKind, f64, bool),
}
impl Term {
    fn value(self, i: i32) -> f64 {
        match self {
            Self::Constant(x) => x,
            Self::Index => i as f64,
            Self::Digits(n) => {
                (n + 1 + i.unsigned_abs().checked_ilog10().unwrap_or(0) as usize) as f64
            }
            Self::Binary(op, n, true) => binary(op, i as f64, n),
            Self::Binary(op, n, false) => binary(op, n, i as f64),
        }
    }
}

#[derive(Clone, Copy)]
enum Action {
    Skip,
    Add(Term),
    Sub(Term),
}
impl Action {
    fn run(self, a: f64, i: i32) -> f64 {
        match self {
            Self::Skip => a,
            Self::Add(t) => a + t.value(i),
            Self::Sub(t) => a - t.value(i),
        }
    }
}

#[derive(Clone)]
enum Item {
    Fixed(Value),
    IndexText(usize),
    ArrayLength(usize),
    Vary(Term),
    Acc,
    Update(Action),
    Arguments(Vec<Item>),
    // A non-escaping function returning its only closed-over argument.
    Captured(Term),
}
use Item::{Acc, Fixed, Update, Vary};

impl Item {
    fn fixed(&self) -> Option<&Value> {
        if let Fixed(v) = self {
            Some(v)
        } else {
            None
        }
    }
    fn term(&self) -> Option<Term> {
        match self {
            Vary(t) => Some(*t),
            Fixed(v) => Some(Term::Constant(v.as_f64()?)),
            _ => None,
        }
    }
    fn calc(self, op: BinKind, other: Self) -> Option<Self> {
        use BinKind::*;
        Some(match (self, other) {
            (Acc, v) => Update(match op {
                Add => Action::Add(v.term()?),
                Sub => Action::Sub(v.term()?),
                _ => return None,
            }),
            (Fixed(Value::Str(s)), Vary(Term::Index) | Self::IndexText(0))
            | (Vary(Term::Index) | Self::IndexText(0), Fixed(Value::Str(s)))
                if matches!(op, Add) && s.len() <= 256 =>
            {
                Self::IndexText(s.len())
            }
            (Fixed(Value::Str(s)), Fixed(Value::Int(n))) if matches!(op, Add) && s.len() <= 64 => {
                Fixed(Value::Str(crate::string::JsString::concat_integer(
                    &s, n, true,
                )?))
            }
            (Fixed(a), Fixed(b)) => Fixed(Value::number(binary(op, a.as_f64()?, b.as_f64()?))),
            (Vary(Term::Index), Fixed(n)) => Vary(Term::Binary(op, n.as_f64()?, true)),
            (Fixed(n), Vary(Term::Index)) => Vary(Term::Binary(op, n.as_f64()?, false)),
            _ => return None,
        })
    }
}

fn local(i: &Instr) -> Option<u16> {
    match *i {
        Instr::GetLocal(n) | Instr::GetLocalChecked(n) => Some(n),
        _ => None,
    }
}

/// Only ordinary descriptors can certify a pure read. A missing descriptor
/// and an exotic receiver are intentionally distinct from an undefined value.
fn descriptor(base: &Value, key: &PropKey) -> Option<Option<PropValue>> {
    // Keep shared borrows only during this bounded, side-effect-free
    // walk. Drop them before interpreting an accessor or a proxy.
    fn lookup(obj: &Gc<JsObject>, key: &PropKey, depth: usize) -> Option<Option<PropValue>> {
        if depth == 0 {
            return None;
        }
        let b = obj.try_borrow().ok()?;
        if !matches!(
            (&b.class, &b.data),
            (ClassId::Object, ObjectData::None)
                | (ClassId::RegExp, ObjectData::RegExp(_))
                | (_, ObjectData::Function(_))
                | (ClassId::Array, ObjectData::Array(_))
        ) {
            return None;
        }
        if let Some(p) = b.props().get(key) {
            return Some(Some(p.value.clone()));
        }
        if let (Some(a), PropKey::Index(i)) = (b.array(), key) {
            if a.dense {
                if let Some(v) = a.elements.get(*i as usize) {
                    return Some(Some(PropValue::Value(v.clone())));
                }
            }
        }
        match b.proto() {
            Some(p) => lookup(p, key, depth - 1),
            None => Some(None),
        }
    }
    lookup(base.as_object()?, key, 8)
}

fn plain(base: &Value, key: &PropKey) -> Option<Value> {
    match descriptor(base, key)?? {
        PropValue::Value(v) if !v.is_uninitialized() => Some(v),
        _ => None,
    }
}

struct Trace<'a> {
    f: &'a Frame,
    index: u16,
    acc: u16,
    period: usize,
    cost: u64,
    depth: usize,
}

impl Trace<'_> {
    fn slot(&self, i: u16) -> Option<Item> {
        if i == self.acc {
            return Some(Acc);
        }
        if i == self.index {
            return Some(Vary(Term::Index));
        }
        let v = self.f.locals.get(i as usize)?;
        if v.is_uninitialized() {
            return None;
        }
        Some(Fixed(v.clone()))
    }

    fn read(&mut self, ctx: &mut Context, base: &Value, key: &PropKey) -> Option<Item> {
        if let Value::Str(s) = base {
            if matches!(key,PropKey::Str(k) if k.eq_str("length")) {
                return Some(Fixed(Value::number(s.len() as f64)));
            }
            if matches!(key, PropKey::Index(_)) {
                return None;
            }
            let proto = ctx.intrinsics.string_prototype.as_ref()?.borrow();
            let PropValue::Value(v) = &proto.props().get(key)?.value else {
                return None;
            };
            return v.is_object().then(|| Fixed(v.clone()));
        }
        if !matches!(key, PropKey::Str(_) | PropKey::Index(_)) {
            return None;
        }
        let d = descriptor(base, key)?;
        if d.is_none()
            && matches!(key, PropKey::Index(_))
            && base.as_object()?.try_borrow().ok()?.class == ClassId::Array
        {
            return Some(Fixed(Value::Undefined));
        }
        match d? {
            PropValue::Value(v) if !v.is_uninitialized() => Some(Fixed(v)),
            PropValue::Accessor(pair) => self.call(ctx, &pair.get?, base, &[], 1),
            _ => None,
        }
    }

    fn call(
        &mut self,
        ctx: &mut Context,
        callee: &Value,
        this: &Value,
        args: &[Item],
        depth: usize,
    ) -> Option<Item> {
        use Instr::*;
        if depth > 3 {
            return None;
        }
        self.depth = self.depth.max(depth);
        let obj = callee.as_object()?.try_borrow().ok()?;
        let ObjectData::Function(data) = &obj.data else {
            return None;
        };
        match data {
            FunctionData::Bound {
                target,
                this,
                args: bound,
            } if bound.is_empty() => self.call(ctx, target, this, args, depth + 1),
            FunctionData::Native { func, magic, .. } => {
                if *func as usize == crate::builtins::object::keys as *const () as usize
                    && *magic == crate::builtins::object::KEYS
                {
                    let [x] = args else { return None };
                    let obj = x.fixed()?.as_object()?.try_borrow().ok()?;
                    if obj.class != ClassId::Object
                        || !matches!(obj.data, ObjectData::None)
                        || obj.props().len() > 128
                    {
                        return None;
                    }
                    return Some(Item::ArrayLength(
                        obj.props()
                            .iter()
                            .filter(|(k, p)| !matches!(k, PropKey::Sym(_)) && p.flags.enumerable())
                            .count(),
                    ));
                }
                if *func as usize == string::string_constructor as *const () as usize
                    && matches!(args, [Vary(Term::Index)])
                {
                    return Some(Item::IndexText(0));
                }
                if *func as usize == function::call as *const () as usize {
                    let (receiver, values) = args.split_first()?;
                    return self.call(ctx, this, receiver.fixed()?, values, depth + 1);
                }
                if *func as usize == function::apply as *const () as usize {
                    let [receiver, Item::Arguments(values)] = args else {
                        return None;
                    };
                    return self.call(ctx, this, receiver.fixed()?, values, depth + 1);
                }
                if *func as usize == number::number_constructor as *const () as usize {
                    let [x] = args else { return None };
                    if x.term().is_some() {
                        return Some(x.clone());
                    }
                    return match x.fixed()? {
                        Value::Str(s) if s.len() <= 64 => {
                            Some(Fixed(Value::number(crate::ops::string_to_number(s))))
                        }
                        Value::Bool(b) => Some(Fixed(Value::Int(*b as i32))),
                        _ => None,
                    };
                }
                if *func as usize == crate::builtins::regexp::test as *const () as usize {
                    let [Fixed(Value::Str(text))] = args else {
                        return None;
                    };
                    let b = this.as_object()?.try_borrow().ok()?;
                    let ObjectData::RegExp(r) = &b.data else {
                        return None;
                    };
                    let flags = crate::regexp::Flags::parse(&r.flags).ok()?;
                    let index_key = PropKey::from_string(&ctx.intern("lastIndex"));
                    if flags.global
                        || flags.sticky
                        || text.len() > 256
                        || !b.props().get(&index_key)?.as_data()?.is_number()
                    {
                        return None;
                    }
                    return Some(Fixed(Value::Bool(
                        crate::regexp::exec(r.program.as_ref()?, text, 0).is_some(),
                    )));
                }
                if *func as usize == crate::builtins::json::parse as *const () as usize {
                    let [Fixed(Value::Str(text))] = args else {
                        return None;
                    };
                    if text.len() > 256 {
                        return None;
                    }
                    return Some(Fixed(
                        func(ctx, this, &[Value::Str(text.clone())], *magic).ok()?,
                    ));
                }
                let Value::Str(text) = this else { return None };
                if (*func as usize == string::split as *const () as usize
                    || *func as usize == string::replace as *const () as usize)
                    && text.len() <= 128
                {
                    let split = *func as usize == string::split as *const () as usize;
                    if args.len() != if split { 1 } else { 2 } {
                        return None;
                    }
                    let sym = if split {
                        WellKnownSymbol::Split
                    } else {
                        WellKnownSymbol::Replace
                    };
                    let key = PropKey::Sym(ctx.well_known.get(sym).clone());
                    let proto = ctx
                        .intrinsics
                        .string_prototype
                        .as_ref()?
                        .try_borrow()
                        .ok()?;
                    if proto.props().contains(&key) {
                        return None;
                    }
                    if let Some(parent) = proto.proto() {
                        if descriptor(&Value::Object(parent.clone()), &key)?.is_some() {
                            return None;
                        }
                    }
                    drop(proto);
                    let values = args
                        .iter()
                        .map(|arg| match arg {
                            Fixed(Value::Str(s)) if s.len() <= 32 => Some(Value::Str(s.clone())),
                            _ => None,
                        })
                        .collect::<Option<Vec<_>>>()?;
                    let result = func(ctx, this, &values, *magic).ok()?;
                    if split {
                        return Some(Item::ArrayLength(
                            result.as_object()?.try_borrow().ok()?.array()?.length as usize,
                        ));
                    }
                    return Some(Fixed(result));
                }
                if text.len() > 256 || !string::pure_method(*func) || args.len() > 2 {
                    return None;
                }
                let mut values = [Value::Undefined, Value::Undefined];
                for (i, arg) in args.iter().enumerate() {
                    let v = arg.fixed()?;
                    if !matches!(v,Value::Str(s) if s.len()<=256)
                        && !matches!(v,Value::Int(n) if (-16..=16).contains(n))
                    {
                        return None;
                    }
                    values[i] = v.clone();
                }
                // Bound any expanding primitive operation separately.
                if !string::bounded_args(*func, &values[..args.len()]) {
                    return None;
                }
                Some(Fixed(func(ctx, this, &values[..args.len()], *magic).ok()?))
            }
            FunctionData::Script { closure, ctor } => {
                let f = &closure.func;
                if !matches!(ctor, CtorKind::None | CtorKind::Constructor)
                    || !closure.with_scopes.is_empty()
                    || f.kind.is_async()
                    || f.kind.is_generator()
                    || f.num_boxes > 1
                    || f.has_direct_eval
                    || f.is_derived_constructor
                    || (f.uses_arguments && !matches!(f.code.first(), Some(Arguments)))
                {
                    return None;
                }
                // A descending, pure self call has a bounded stack, exact
                // charge per level and no observable intermediate frame.
                if let [BindArgument { arg: 0, local: x }, GetLocal(y), JumpIfFalse(8), GetUpvalue(rec), LocalBinOpInt {
                    op: BinKind::Sub,
                    left,
                    imm: 1,
                }, Call(1), BinOpLocal { op, local: z }, Jump(9), GetUpvalue(base), Return] =
                    f.code.as_slice()
                {
                    let [Fixed(Value::Int(n))] = args else {
                        return None;
                    };
                    if !(0..=32).contains(n) || x != y || x != left || x != z || !leaf_eligible(f) {
                        return None;
                    }
                    let func = closure.upvalues.get(*rec as usize)?.try_borrow().ok()?;
                    if !Value::same_value(&func.value, callee) {
                        return None;
                    }
                    let mut result = closure
                        .upvalues
                        .get(*base as usize)?
                        .try_borrow()
                        .ok()?
                        .value
                        .as_f64()?;
                    for i in 1..=*n {
                        result = binary(*op, result, i as f64)
                    }
                    self.depth = self.depth.max(depth + *n as usize);
                    self.cost += 6 + 10 * (*n as u64);
                    return Some(Fixed(Value::number(result)));
                }
                if let [LoadArg(a), InitBox(b), Closure(c), Return] = f.code.as_slice() {
                    let child = f.children.get(*c as usize)?;
                    if !leaf_eligible(child)
                        || !matches!(child.captures.as_slice(),[crate::bytecode::Capture::Local(k)] if k==b)
                        || !matches!(
                            child.code.as_slice(),
                            [GetUpvalue(0) | GetUpvalueChecked(0), Return]
                        )
                    {
                        return None;
                    }
                    self.cost += 4;
                    return Some(Item::Captured(args.get(*a as usize)?.term()?));
                }
                if f.num_boxes != 0 {
                    return None;
                }
                let get = |k| plain(this, f.key_at(k)?).map(Fixed);
                let (item, charge) = match f.code.as_slice() {
                    [Int(n), Return] => (Fixed(Value::Int(*n)), 2),
                    [Const(k), Return] => (Fixed(f.constants.get(*k as usize)?.clone()), 2),
                    [RestArgs(start), InitLocal(slot), GetLocalProp {
                        local,
                        key,
                        keep: false,
                    }, Return]
                        if slot == local
                            && leaf_eligible(f)
                            && matches!(f.key_at(*key),Some(PropKey::Str(s)) if s.eq_str("length")) =>
                    {
                        (
                            Fixed(Value::number(
                                args.len().saturating_sub(*start as usize) as f64
                            )),
                            4,
                        )
                    }
                    [GetUpvalue(i) | GetUpvalueChecked(i), Return] => {
                        let v = closure.upvalues.get(*i as usize)?.borrow().value.clone();
                        if v.is_uninitialized() {
                            return None;
                        }
                        (Fixed(v), 2)
                    }
                    [This, GetProp(k), Return] if closure.captured_this.is_none() => (get(*k)?, 3),
                    [BindArgument { arg, local }, GetLocal(i), Return] if local == i => {
                        (args.get(*arg as usize)?.clone(), 4)
                    }
                    [BindArgument { arg, local }, GetLocal(i), This, GetProp(k), op, Return]
                        if local == i && closure.captured_this.is_none() =>
                    {
                        (
                            args.get(*arg as usize)?
                                .clone()
                                .calc(bin_kind(op)?, get(*k)?)?,
                            7,
                        )
                    }
                    [BindArgument { arg, local }, LocalBinOpInt { op, left, imm }, Return]
                        if local == left =>
                    {
                        (
                            args.get(*arg as usize)?
                                .clone()
                                .calc(*op, Fixed(Value::Int(*imm)))?,
                            4,
                        )
                    }
                    [LoadArg(i), Dup, Undefined, BranchCmp {
                        op: CmpOp::StrictEq,
                        on_true: false,
                        target: 6,
                    }, Pop, Int(d), InitLocal(t), GetLocal(k), Return]
                        if k == t =>
                    {
                        match args.get(*i as usize) {
                            None | Some(Fixed(Value::Undefined)) => (Fixed(Value::Int(*d)), 9),
                            Some(v) => (v.clone(), 7),
                        }
                    }
                    [Arguments, InitLocal(a), BindArgument { local, .. }, GetLocal(b), Int(i), GetPropDyn, Return]
                        if a == b && a != local && *i >= 0 =>
                    {
                        (args.get(*i as usize)?.clone(), 8)
                    }
                    _ => return None,
                };
                self.cost += charge;
                Some(item)
            }
            _ => None,
        }
    }

    fn construct_field(
        &mut self,
        ctx: &Context,
        callee: &Value,
        arg: &Item,
        key: &PropKey,
    ) -> Option<Item> {
        use Instr::*;
        let obj = callee.as_object()?.try_borrow().ok()?;
        let ObjectData::Function(FunctionData::Script {
            closure,
            ctor: CtorKind::Constructor,
        }) = &obj.data
        else {
            return None;
        };
        let f = &closure.func;
        let [BindArgument { arg: 0, local }, This, GetLocal(i), SetProp(k), ReturnUndefined] =
            f.code.as_slice()
        else {
            return None;
        };
        if i != local
            || !leaf_eligible(f)
            || !closure.with_scopes.is_empty()
            || closure.captured_this.is_some()
            || f.key_at(*k)? != key
        {
            return None;
        }
        // The transient object cannot escape, and the prototype cannot
        // intercept or reject the store. A lazy prototype needs the slow path.
        let proto = obj
            .props()
            .get(&PropKey::Str(ctx.names.prototype.clone()))?
            .as_data()?;
        let mut cursor = Some(proto.as_object()?.clone());
        for _ in 0..8 {
            let Some(obj) = cursor.take() else { break };
            let b = obj.try_borrow().ok()?;
            if b.class != ClassId::Object
                || !matches!(b.data, ObjectData::None)
                || b.props().get(key).is_some()
            {
                return None;
            }
            cursor = b.proto().cloned();
        }
        if cursor.is_some() {
            return None;
        }
        self.depth = self.depth.max(1);
        self.cost += 6;
        Some(arg.clone())
    }

    fn decode(&mut self, ctx: &mut Context, start: usize, end: usize, i: i32) -> Option<Action> {
        use Instr::*;
        let f = &self.f.func;
        let mut stack = Vec::<Item>::with_capacity(8);
        let mut pc = start;
        let mut result = None;

        while pc < end {
            let op = f.code.get(pc)?;
            pc += 1;
            self.cost += 1;
            let item = match *op {
                GetLocal(n) | GetLocalChecked(n) => {
                    if n == self.acc && result.is_some() {
                        return None;
                    }
                    self.slot(n)?
                }
                GetBox(slot) | GetBoxChecked(slot) => {
                    let v = self
                        .f
                        .boxes
                        .get(slot as usize)?
                        .try_borrow()
                        .ok()?
                        .value
                        .clone();
                    if v.is_uninitialized() {
                        return None;
                    }
                    Fixed(v)
                }
                GetLocalProp { local, key, keep } => {
                    if local == self.acc {
                        return None;
                    }
                    let base = self.slot(local)?;
                    let r = self.read(ctx, base.fixed()?, f.key_at(key)?)?;
                    if keep {
                        stack.push(base)
                    }
                    r
                }
                GetGlobal(k) => {
                    let key @ PropKey::Str(name) = f.key_at(k)? else {
                        return None;
                    };
                    if ctx.get_global_lexical(name).is_some() {
                        return None;
                    }
                    let b = ctx.global();
                    let b = b.borrow();
                    let PropValue::Value(v) = &b.props().get(key)?.value else {
                        return None;
                    };
                    if v.is_uninitialized() {
                        return None;
                    }
                    Fixed(v.clone())
                }
                Dup => stack.last()?.clone(),
                Pop => {
                    stack.pop()?;
                    continue;
                }
                Const(k) => Fixed(f.constants.get(k as usize)?.clone()),
                Int(k) => Fixed(Value::Int(k)),
                Null => Fixed(Value::Null),
                Undefined => Fixed(Value::Undefined),
                True | False => Fixed(Value::Bool(matches!(op, True))),
                GetProp(k) => {
                    let key = f.key_at(k)?;
                    match stack.pop()? {
                        Item::IndexText(n) if matches!(key,PropKey::Str(x) if x.eq_str("length")) => {
                            Vary(Term::Digits(n))
                        }
                        Item::ArrayLength(n) if matches!(key,PropKey::Str(x) if x.eq_str("length")) => {
                            Fixed(Value::Int(n as i32))
                        }
                        obj => self.read(ctx, obj.fixed()?, key)?,
                    }
                }
                In => {
                    let obj = stack.pop()?;
                    let v = obj.fixed()?;
                    let key = PropKey::from_string(stack.pop()?.fixed()?.as_string()?);
                    let b = v.as_object()?.try_borrow().ok()?;
                    if b.class != ClassId::Object
                        || !matches!(b.data, ObjectData::None)
                        || !b.props().contains(&key)
                    {
                        return None;
                    }
                    Fixed(Value::Bool(true))
                }
                ToJsString if matches!(stack.last(), Some(Vary(Term::Index))) => {
                    stack.pop();
                    Item::IndexText(0)
                }
                ToNumber if matches!(stack.last(), Some(Item::IndexText(0))) => {
                    stack.pop();
                    Vary(Term::Index)
                }
                GetPropDyn => {
                    let k = stack.pop()?;
                    let key = match k.fixed()? {
                        Value::Int(v) if *v >= 0 => PropKey::Index(*v as u32),
                        Value::Str(v) => PropKey::from_string(v),
                        _ => return None,
                    };
                    self.read(ctx, stack.pop()?.fixed()?, &key)?
                }
                NewArray => Item::Arguments(Vec::new()),
                ArrayPush => {
                    let v = stack.pop()?;
                    let Item::Arguments(a) = stack.last_mut()? else {
                        return None;
                    };
                    a.push(v);
                    continue;
                }
                New(1) => {
                    let GetProp(k) = f.code.get(pc)? else {
                        return None;
                    };
                    if pc >= end {
                        return None;
                    }
                    self.cost += 1;
                    pc += 1;
                    let arg = stack.pop()?;
                    self.construct_field(ctx, stack.pop()?.fixed()?, &arg, f.key_at(*k)?)?
                }
                Call(n) | CallMethod(n) if n <= 4 => {
                    let args = stack.split_off(stack.len().checked_sub(n as usize)?);
                    let callee = stack.pop()?;
                    let this = if matches!(op, CallMethod(_)) {
                        stack.pop()?
                    } else {
                        Fixed(Value::Undefined)
                    };
                    if let Item::Captured(t) = callee {
                        if n != 0 || !matches!(op, Call(0)) {
                            return None;
                        }
                        self.cost += 2;
                        Vary(t)
                    } else {
                        self.call(ctx, callee.fixed()?, this.fixed()?, &args, 1)?
                    }
                }
                ToNumeric | ToNumber => {
                    let v = stack.last()?;
                    if !matches!(v, Acc) && v.term().is_none() {
                        return None;
                    }
                    continue;
                }
                Step(up) => {
                    let Acc = stack.pop()? else { return None };
                    Update(if up {
                        Action::Add(Term::Constant(1.))
                    } else {
                        Action::Sub(Term::Constant(1.))
                    })
                }
                TypeOf => {
                    let v = stack.pop()?;
                    let v = v.fixed()?;
                    if v.is_object() {
                        return None;
                    }
                    Fixed(Value::string(ctx.type_of(v)))
                }
                SetLocal(slot) if slot == self.acc && result.is_none() => {
                    let Update(action) = stack.pop()? else {
                        return None;
                    };
                    result = Some(action);
                    continue;
                }
                Jump(t) => {
                    if (t as usize) < pc || t as usize > end {
                        return None;
                    }
                    pc = t as usize;
                    continue;
                }
                BranchCmp {
                    op: cmp,
                    on_true,
                    target,
                } => {
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    let a = a.fixed()?;
                    let b = b.fixed()?;
                    let test = match cmp {
                        CmpOp::StrictEq => Value::strict_equals(a, b),
                        CmpOp::StrictNe => !Value::strict_equals(a, b),
                        CmpOp::Eq | CmpOp::Ne => {
                            let eq = match (a, b) {
                                (Value::Str(s), v) | (v, Value::Str(s))
                                    if v.is_number() && s.len() <= 64 =>
                                {
                                    crate::ops::string_to_number(s) == v.as_f64()?
                                }
                                _ if a.is_number() && b.is_number() => a.as_f64()? == b.as_f64()?,
                                _ => return None,
                            };
                            eq == (cmp == CmpOp::Eq)
                        }
                        _ => return None,
                    };
                    if test == on_true {
                        if (target as usize) < pc || target as usize > end {
                            return None;
                        }
                        pc = target as usize;
                    }
                    continue;
                }
                JumpIfNotNullishKeep(t) if matches!(stack.last(), Some(Vary(_) | Acc)) => {
                    if (t as usize) < pc || t as usize > end {
                        return None;
                    }
                    pc = t as usize;
                    continue;
                }
                JumpIfTrue(t)
                | JumpIfFalse(t)
                | JumpIfTrueKeep(t)
                | JumpIfFalseKeep(t)
                | JumpIfNullishKeep(t)
                | JumpIfNotNullishKeep(t) => {
                    let v = stack.last()?.fixed()?;
                    let go = match op {
                        JumpIfTrue(_) | JumpIfTrueKeep(_) => v.to_boolean(),
                        JumpIfFalse(_) | JumpIfFalseKeep(_) => !v.to_boolean(),
                        JumpIfNullishKeep(_) => v.is_nullish(),
                        _ => !v.is_nullish(),
                    };
                    if matches!(op, JumpIfTrue(_) | JumpIfFalse(_))
                        || (!go && !matches!(op, JumpIfNullishKeep(_)))
                    {
                        stack.pop()?;
                    }
                    if go {
                        if (t as usize) < pc || t as usize > end {
                            return None;
                        }
                        pc = t as usize;
                    }
                    continue;
                }
                BinOpInt { op, imm } => {
                    let a = stack.pop()?;
                    if matches!(a, Vary(Term::Index))
                        && matches!(op, BinKind::BitAnd | BinKind::Mod)
                    {
                        let p = match op {
                            BinKind::BitAnd if (0..32).contains(&imm) => {
                                (imm as usize + 1).next_power_of_two()
                            }
                            BinKind::Mod if (1..=32).contains(&imm) => imm as usize,
                            _ => return None,
                        };
                        if self.period % p != 0 {
                            if p % self.period != 0 {
                                return None;
                            }
                            self.period = p;
                        }
                        Fixed(Value::number(binary(op, i as f64, imm as f64)))
                    } else {
                        a.calc(op, Fixed(Value::Int(imm)))?
                    }
                }
                BinOpLocal { op, local } if local != self.acc => {
                    stack.pop()?.calc(op, self.slot(local)?)?
                }
                BinOpConst { op, index } => stack
                    .pop()?
                    .calc(op, Fixed(f.constants.get(index as usize)?.clone()))?,
                _ => {
                    let kind = bin_kind(op)?;
                    let b = stack.pop()?;
                    let a = stack.pop()?;
                    match (&a, kind, &b) {
                        (Fixed(Value::Str(s)), BinKind::Add, Fixed(Value::Int(i)))
                            if s.len() <= 32 && (0..64).contains(i) =>
                        {
                            Fixed(Value::Str(ctx.decimal_name(s, *i)))
                        }
                        _ => a.calc(kind, b)?,
                    }
                }
            };
            stack.push(item);
        }
        if !stack.is_empty() {
            return None;
        }
        Some(result.unwrap_or(Action::Skip))
    }
}

fn guard(ctx: &mut Context, depth: usize) -> Option<()> {
    if depth == 0 {
        return Some(());
    }
    ctx.enter_call().ok()?;
    let result = guard(ctx, depth - 1);
    ctx.leave_call();
    result
}

/// Materialize at most one string per poll interval for local appends.
/// The optional length guard can restart the builder at a constant. A
/// partial iteration, including one interrupted before the reset, stays
/// on the original stack path.
fn append_text(
    ctx: &mut Context,
    f: &mut Frame,
    body: core::ops::Range<usize>,
    remaining: u64,
    control: u64,
    index: u16,
    bound: Option<u16>,
) -> Option<u64> {
    use Instr::*;
    let end = body.end;
    let [GetLocal(src), BinOpConst {
        op: BinKind::Add,
        index: k,
    }, SetLocal(dst), tail @ ..] = &f.func.code[body]
    else {
        return None;
    };
    if src != dst || *dst == index || Some(*dst) == bound {
        return None;
    }
    let Value::Str(mut base) = f.locals.get(*src as usize)?.clone() else {
        return None;
    };
    let Value::Str(suffix) = f.func.constants.get(*k as usize)? else {
        return None;
    };
    if base.len() > 32768 || suffix.len() > 128 {
        return None;
    }
    let (limit, reset) = match tail {
        [] => (usize::MAX, None),
        [GetLocalProp {
            local,
            key,
            keep: false,
        }, Int(max), BranchCmp {
            op: CmpOp::Gt,
            on_true: false,
            target,
        }, Const(c), SetLocal(to)]
            if local == src
                && to == dst
                && *max >= 0
                && *target as usize == end
                && matches!(f.func.key_at(*key)?,PropKey::Str(s) if s.eq_str("length")) =>
        {
            let Value::Str(v) = f.func.constants.get(*c as usize)? else {
                return None;
            };
            if v.len() > 32768 {
                return None;
            }
            (*max as usize, Some(v))
        }
        _ => return None,
    };
    let cost = control + 3 + if reset.is_some() { 3 } else { 0 };
    let mut credit = ctx.available_steps(1);
    let mut len = base.len();
    let (mut count, mut copies) = (0, 0);
    while count < remaining && len + suffix.len() <= 65536 {
        let next = len + suffix.len();
        let step = cost + if next > limit { 2 } else { 0 };
        if credit < step {
            break;
        }
        credit -= step;
        count += 1;
        if next > limit {
            base = reset?.clone();
            len = base.len();
            copies = 0;
        } else {
            copies += 1;
            len = next;
        }
    }
    if count < 3 || !ctx.tick_precharged(ctx.available_steps(1) - credit) {
        return None;
    }
    let mut builder = crate::string::StringBuilder::with_capacity(len);
    builder.push_js_string(&base);
    for _ in 0..copies {
        builder.push_js_string(suffix)
    }
    f.locals[*dst as usize] = Value::Str(builder.finish());
    Some(count)
}

fn plan(ctx: &mut Context, f: &mut Frame, back: usize) -> Option<(u16, u16, i32, f64)> {
    use Instr::*;
    let header = f.pc;
    let code = &f.func.code;
    if !(3..=256).contains(&back.checked_sub(header)?) {
        return None;
    }
    if back >= header + 11 && matches!(code[header], GetBox(_) | GetBoxChecked(_)) {
        let (GetBox(slot) | GetBoxChecked(slot)) = code[header] else {
            unreachable!()
        };
        return effects::closed(ctx, f, slot, back);
    }
    let RangeLoop {
        counter: index,
        limit,
        start,
        end,
    } = RangeLoop::parse(code, header, back)?;
    let boxed_bound = matches!(limit, GetBox(_) | GetBoxChecked(_));
    let bound = match limit {
        GetBox(k) | GetBoxChecked(k) => {
            let Value::Int(v) = f.boxes.get(k as usize)?.try_borrow().ok()?.value else {
                return None;
            };
            v
        }
        Int(v) => v,
        GetLocal(k) | GetLocalChecked(k) if k != index => {
            let Value::Int(v) = f.locals[k as usize] else {
                return None;
            };
            v
        }
        _ => return None,
    };
    let Value::Int(first) = f.locals[index as usize] else {
        return None;
    };
    if first < 0 || bound <= first || bound - first < 12 {
        return None;
    }
    let control = (back + 1 - header - (end - start)) as u64;
    if boxed_bound && !matches!(code[start..end], [_, _, SetProp(_), ..]) {
        return None;
    }
    if !boxed_bound
        && f.func.register_code.enabled()
        && matches!(
            code[start..end],
            [
                GetLocal(_),
                BinOpConst {
                    op: BinKind::Add,
                    ..
                },
                SetLocal(_),
                ..
            ]
        )
    {
        if let Some(count) = append_text(
            ctx,
            f,
            start..end,
            (bound - first).min(2048) as u64,
            control,
            index,
            local(&limit),
        ) {
            let past = first + count as i32;
            return Some((index, index, past, past as f64));
        }
    }
    let code = &f.func.code;
    let region = effects::Region {
        f,
        index,
        bound: local(&limit),
        start,
        control,
        first,
        remaining: (bound - first).min(2048) as u64,
        write: core::cell::Cell::new(None),
        body: &code[start..end],
    };
    if let Some((acc, end, sum)) = region.execute(ctx) {
        if let Some((k, v)) = region.write.take() {
            f.locals[k as usize] = Value::number(v)
        }
        count_event!("effect_batch");
        return Some((index, acc, end, sum));
    }
    if boxed_bound {
        return None;
    }
    let acc = code[start..end].iter().find_map(|ins| {
        if let SetLocal(i) = ins {
            Some(*i)
        } else {
            None
        }
    })?;
    if acc == index || Some(acc) == local(&limit) {
        return None;
    }
    if end - start > 80 {
        return None;
    }
    let mut total = f.locals.get(acc as usize)?.as_f64()?;
    let mut trace = Trace {
        f,
        index,
        acc,
        period: 1,
        cost: 0,
        depth: 0,
    };
    let mut actions = [Action::Skip; 32];
    let mut costs = [0; 32];
    let mut charge = 0;
    let mut n = 0;
    while n < trace.period {
        if n >= (bound - first) as usize {
            return None;
        }
        trace.cost = control;
        actions[n] = trace.decode(ctx, start, end, first + n as i32)?;
        charge += trace.cost;
        costs[n] = trace.cost;
        n += 1;
    }
    let cycles = ctx
        .available_steps(charge)
        .min((bound - first).min(2048) as u64 / n as u64);
    if cycles < 2 {
        return None;
    }
    guard(ctx, trace.depth)?;
    if !ctx.tick_precharged(cycles * charge) {
        return None;
    }
    let mut i = first;
    if let Some(result) = integer::fold(total, first, &actions[..n], cycles) {
        count_event!("exact_integers");
        total = result;
        i += cycles as i32 * n as i32;
    } else {
        match &actions[..n] {
            [Action::Add(Term::Constant(v))] => {
                for _ in 0..cycles {
                    total += *v;
                }
                i += cycles as i32;
            }
            [Action::Add(Term::Index)] => {
                for _ in 0..cycles {
                    total += i as f64;
                    i += 1;
                }
            }
            actions => {
                for _ in 0..cycles {
                    for &a in actions {
                        total = a.run(total, i);
                        i += 1;
                    }
                }
            }
        }
        // A final incomplete period still uses the same guarded descriptors.
        // Each branch can have its own cost. Stop at the first uncharged action.
    }
    let suffix = ((bound - first).min(2048) - (i - first)) as usize;
    if suffix < n {
        for k in 0..suffix {
            if !ctx.tick_precharged(costs[k]) {
                break;
            }
            total = actions[k].run(total, i);
            i += 1;
        }
    }
    Some((index, acc, i, total))
}

pub(super) fn resume(ctx: &mut Context, f: &mut Frame, back: usize) -> bool {
    if let Some((i, a, end, total)) = plan(ctx, f, back) {
        f.locals[i as usize] = Value::Int(end);
        f.locals[a as usize] = Value::number(total);
        count_event!("guarded_reduction");
        true
    } else if crate::vm::registers::span::resume(ctx, f, back).is_some() {
        true
    } else {
        if ctx.available_steps(128) > 2 {
            f.rejected_loop = back as u32;
        }
        false
    }
}

pub(super) fn enter(ctx: &mut Context, f: &mut Frame, back: usize) {
    if let Some((i, a, end, total)) = plan(ctx, f, back) {
        f.locals[i as usize] = Value::Int(end);
        f.locals[a as usize] = Value::number(total);
        count_event!("guarded_reduction");
        count_event!("early_effect");
    }
}
