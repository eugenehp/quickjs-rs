//! Translate a stable span between two backedges to unboxed register code.
//! All numeric aliases of a cell or data property share a home register.
//! Values only become observable after the whole span fits before the next
//! interrupt. Deoptimization never needs to undo a write.
use super::*;
use crate::builtins::{array, typedarray};
use crate::bytecode::Capture;
use crate::vm::counting::binary;

type Reg = u16;
const LIMIT: usize = 512;
type CellRef = Gc<VarBox>;
#[derive(Clone)]
enum Place {
    Local(u16),
    Cell(CellRef),
    Field(Gc<JsObject>, PropKey),
    View(Gc<JsObject>, u32),
    Lane(u16, usize),
    // Ordered writes are deliberately distinct, including overlapping ranges.
    Bytes(Gc<JsObject>, usize, ElementType, bool),
}
impl Place {
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Local(a), Self::Local(b)) => a == b,
            (Self::Lane(a, i), Self::Lane(b, j)) => a == b && i == j,
            (Self::Cell(a), Self::Cell(b)) => Gc::ptr_eq(a, b),
            (Self::Field(a, i), Self::Field(b, j)) => i == j && Gc::ptr_eq(a, b),
            (Self::View(a, i), Self::View(b, j)) => i == j && Gc::ptr_eq(a, b),
            _ => false,
        }
    }
}
struct Home {
    place: Place,
    reg: Reg,
    written: bool,
}
#[derive(Clone, Copy)]
enum Instruction {
    Op(BinKind, Reg, Reg),
    Add(Reg, Reg),
    Sub(Reg, Reg),
    Mul(Reg, Reg),
    Unary(i32, Reg),
    Copy(Reg),
    Round(Reg),
    Clamp(Reg),
    Digits(Reg),
    IndexRemainder(u32),
}
impl Instruction {
    fn inputs(&mut self, mut visit: impl FnMut(&mut Reg)) {
        match self {
            Self::Op(_, a, b) | Self::Add(a, b) | Self::Sub(a, b) | Self::Mul(a, b) => {
                visit(a);
                visit(b)
            }
            Self::IndexRemainder(_) => {}
            Self::Round(x)
            | Self::Unary(_, x)
            | Self::Copy(x)
            | Self::Clamp(x)
            | Self::Digits(x) => visit(x),
        }
    }
}
#[derive(Clone)]
enum Atom {
    Value(Value),
    Number(Reg),
    Index(i32),
    Child(u16),
    // A non-escaping, dense, freshly created array. Its storage is never
    // published; only guarded built-ins or constant indexes may consume it.
    List(Vec<Atom>),
    TextLength(Reg),
}
impl Atom {
    fn value(&self) -> Option<&Value> {
        if let Self::Value(x) = self {
            Some(x)
        } else {
            None
        }
    }
    fn object(&self) -> Option<&Gc<JsObject>> {
        self.value()?.as_object()
    }
    fn constant(&self) -> Option<f64> {
        self.value()?.as_f64()
    }
    fn key(&self) -> Option<PropKey> {
        match self.value()? {
            Value::Int(i) if *i >= 0 => Some(PropKey::Index(*i as u32)),
            Value::Str(s) => Some(PropKey::from_string(s)),
            _ => None,
        }
    }
}
struct Span<'a> {
    frame: &'a Frame,
    index: u16,
    bound: Option<u16>,
    boxed: Option<CellRef>,
    view: Option<Gc<JsObject>>,
    last_store: Option<(usize, ElementType, bool, Reg)>,
    first: i32,
    stop: i32,
    phase: i32,
    period: i32,
    ticks: u64,
    ops: Vec<(Reg, Instruction)>,
    data: Vec<f64>,
    homes: Vec<Home>,
    // The independent index register starts at the first uncommitted value.
    origin: Reg,
    back: usize,
    alias: Vec<(u16, Atom)>,
    // A constant assigned earlier in this phase is also visible through
    // aliases in inline callbacks. Keep the home write for final state.
    known_cell: Option<(CellRef, Value)>,
    read_slots: Vec<u16>,
    strings: Vec<(u16, Value)>,
    lists: Vec<(u16, usize)>,
}

impl Span<'_> {
    fn reg(&mut self, value: f64) -> Option<Reg> {
        let r = self.data.len();
        if r >= LIMIT {
            return None;
        }
        self.data.push(value);
        Some(r as Reg)
    }
    fn emit(&mut self, op: Instruction) -> Option<Reg> {
        let dst = self.reg(0.)?;
        self.ops.push((dst, op));
        Some(dst)
    }
    fn number(&mut self, v: &Atom) -> Option<Reg> {
        match v {
            Atom::Number(r) => Some(*r),
            Atom::Index(0) => Some(self.origin),
            Atom::Index(off) => {
                let delta = self.reg(*off as f64)?;
                self.emit(Instruction::Op(BinKind::Add, self.origin, delta))
            }
            _ => self.reg(v.constant()?),
        }
    }
    // Only the length is observable. No String conversion for objects,
    // non-integral operands or values whose spelling could be exponential.
    fn text_len(&mut self, v: &Atom) -> Option<Reg> {
        match v {
            Atom::TextLength(r) => Some(*r),
            Atom::Value(Value::Str(s)) => self.reg(s.len() as f64),
            Atom::Index(_) => {
                let r = self.number(v)?;
                self.emit(Instruction::Digits(r))
            }
            Atom::Value(Value::Int(i)) if *i >= 0 => {
                self.reg((i.checked_ilog10().unwrap_or(0) + 1) as f64)
            }
            Atom::Number(r) if matches!(self.ops.last(),Some((dst,Instruction::IndexRemainder(_))) if dst == r) => {
                self.emit(Instruction::Digits(*r))
            }
            Atom::Number(r) if matches!(self.ops.last(),Some((dst,Instruction::Op(BinKind::Mod,first,den))) if dst==r && self.index_operand(*first) && self.fixed_positive(*den)) => {
                self.emit(Instruction::Digits(*r))
            }
            _ => None,
        }
    }
    fn index_operand(&self, r: Reg) -> bool {
        r==self.origin || self.ops.iter().any(|(dst,op)|*dst==r && matches!(*op,Instruction::Op(BinKind::Add,x,y) if x==self.origin && self.fixed_positive(y)))
    }
    fn fixed_positive(&self, r: Reg) -> bool {
        let n = self.data[r as usize];
        r != self.origin
            && n > 0.
            && n == (n as i32) as f64
            && !self.homes.iter().any(|h| h.reg == r)
            && !self.ops.iter().any(|(dst, _)| *dst == r)
    }
    fn numeric(&mut self, a: Atom, kind: BinKind, b: Atom) -> Option<Atom> {
        let text = |a: &Atom| matches!(a, Atom::TextLength(_) | Atom::Value(Value::Str(_)));
        if kind == BinKind::Add && (text(&a) || text(&b)) {
            let x = self.text_len(&a)?;
            let y = self.text_len(&b)?;
            return Some(Atom::TextLength(self.emit(Instruction::Op(
                BinKind::Add,
                x,
                y,
            ))?));
        }
        if let (Some(x), Some(y)) = (a.constant(), b.constant()) {
            return Some(Atom::Value(Value::number(binary(kind, x, y))));
        }
        if let (Atom::Index(ofs), Some(y)) = (&a, b.constant()) {
            let n = y as i32;
            // A pure numeric remainder need not duplicate the whole body
            // for each phase. Keep phase specialization for computed keys
            // and branches, where translation needs a concrete value.
            if *ofs == 0
                && kind == BinKind::Mod
                && n > 0
                && y == n as f64
                && !self.frame.func.code[self.frame.pc..self.back]
                    .iter()
                    .any(|op| {
                        matches!(
                            op,
                            Instr::GetPropDyn
                                | Instr::SetPropDyn
                                | Instr::JumpIfTrue(_)
                                | Instr::JumpIfFalse(_)
                                | Instr::Call(_)
                                | Instr::CallMethod(_)
                        )
                    })
            {
                return Some(Atom::Number(
                    self.emit(Instruction::IndexRemainder(n as u32))?,
                ));
            }
            if y == n as f64 && (0..=63).contains(&n) {
                if kind == BinKind::Add && self.stop.checked_add(ofs.checked_add(n)?).is_some() {
                    return Some(Atom::Index(ofs + n));
                }
                let p = match kind {
                    BinKind::BitAnd if (n + 1).count_ones() == 1 => n + 1,
                    BinKind::Mod if n > 0 => n,
                    _ => 0,
                };
                if p > 0 {
                    let mut step = self.period;
                    while step % p != 0 {
                        step += self.period;
                        if step > 32 {
                            return None;
                        }
                    }
                    self.period = step;
                    return Some(Atom::Value(Value::Int((self.first + ofs) % p)));
                }
            }
        }
        let x = self.number(&a)?;
        let y = self.number(&b)?;
        Some(Atom::Number(self.emit(Instruction::Op(kind, x, y))?))
    }
    fn home(&mut self, place: Place, current: &Value, write: Option<Reg>) -> Option<Atom> {
        if let Some(n) = current.as_f64() {
            let value = if let Some(h) = self.homes.iter_mut().find(|h| h.place.same(&place)) {
                h.written |= write.is_some();
                h.reg
            } else {
                let reg = self.reg(n)?;
                self.homes.push(Home {
                    place,
                    reg,
                    written: write.is_some(),
                });
                reg
            };
            if let Some(r) = write {
                // A prior read still on the expression stack must keep its
                // old value. Reads therefore get a distinct SSA version.
                self.ops.push((value, Instruction::Copy(r)));
                return Some(Atom::Number(value));
            }
            return Some(Atom::Number(self.emit(Instruction::Copy(value))?));
        }
        if write.is_some() || current.is_uninitialized() {
            return None;
        }
        Some(Atom::Value(current.clone()))
    }
    fn local(&mut self, n: u16, write: Option<Reg>) -> Option<Atom> {
        if n == self.index && self.boxed.is_none() {
            return write.is_none().then_some(Atom::Index(self.phase));
        }
        if write.is_some() && self.bound == Some(n) {
            return None;
        }
        let v = self.frame.locals.get(n as usize)?;
        self.home(Place::Local(n), v, write)
    }
    fn cell(&mut self, cell: &CellRef, write: Option<Reg>) -> Option<Atom> {
        if self.boxed.as_ref().is_some_and(|b| Gc::ptr_eq(b, cell)) {
            return write.is_none().then_some(Atom::Index(self.phase));
        }
        if write.is_some() {
            // Any store, including through an outer closure, invalidates it.
            self.known_cell = None;
        } else if let Some((known, value)) = &self.known_cell {
            if Gc::ptr_eq(known, cell) {
                return Some(Atom::Value(value.clone()));
            }
        }
        self.home(
            Place::Cell(cell.clone()),
            &cell.try_borrow().ok()?.value,
            write,
        )
    }
    fn view(
        &mut self,
        ctx: &Context,
        o: &Gc<JsObject>,
        index: u32,
        write: Option<Reg>,
    ) -> Option<Atom> {
        // Reject a second view, even when both happen to be disjoint.
        if let Some(old) = &self.view {
            if !Gc::ptr_eq(old, o) {
                return None;
            }
        } else {
            self.view = Some(o.clone())
        }
        let obj = o.try_borrow().ok()?;
        let ObjectData::View(view) = &obj.data else {
            return None;
        };
        let buffer = view.buffer.try_borrow().ok()?;
        let ObjectData::Buffer(buf) = &buffer.data else {
            return None;
        };
        if buf.shared || buf.detached || buf.immutable {
            return None;
        }
        let kind = obj.class;
        if !matches!(
            kind,
            ClassId::Float32Array | ClassId::Float64Array | ClassId::Uint8ClampedArray
        ) {
            return None;
        }
        let old = ctx.typed_array_get(o, index as usize)?;
        let value = match (kind, write) {
            (ClassId::Float32Array, Some(x)) => Some(self.emit(Instruction::Round(x))?),
            (ClassId::Uint8ClampedArray, Some(x)) => Some(self.emit(Instruction::Clamp(x))?),
            _ => write,
        };
        self.home(Place::View(o.clone(), index), &old, value)
    }

    // Never invoke getters, exotic objects or proxy traps to identify a
    // native method. For virtual arrays every lookup starts on Array.prototype.
    fn method(mut base: Gc<JsObject>, key: &PropKey) -> Option<Atom> {
        for _ in 0..5 {
            let b = base.try_borrow().ok()?;
            if !matches!(
                b.class,
                ClassId::Object | ClassId::Array | ClassId::DataView
            ) && !b.class.is_typed_array()
            {
                return None;
            }
            if let Some(p) = b.props().get(key) {
                let PropValue::Value(v @ Value::Object(_)) = &p.value else {
                    return None;
                };
                return Some(Atom::Value(v.clone()));
            }
            let proto = b.proto()?.clone();
            drop(b);
            base = proto;
        }
        None
    }

    fn property(
        &mut self,
        ctx: &mut Context,
        base: &Atom,
        key: &PropKey,
        write: Option<Atom>,
        depth: usize,
    ) -> Option<Atom> {
        if matches!(key,PropKey::Str(k) if k.eq_str("length")) && write.is_none() {
            match base {
                Atom::TextLength(r) => return Some(Atom::Number(*r)),
                Atom::Value(Value::Str(v)) => {
                    return Some(Atom::Value(Value::number(v.len() as f64)))
                }
                Atom::List(items) => return Some(Atom::Value(Value::Int(items.len() as i32))),
                _ => {}
            }
        }
        if let Atom::List(values) = base {
            if write.is_some() {
                return None;
            }
            if let PropKey::Index(i) = key {
                return values.get(*i as usize).cloned();
            }
            return Self::method(ctx.intrinsics.array_prototype.clone()?, key);
        }
        let receiver = base.object()?;
        let mut obj = receiver.clone();
        for _ in 0..5 {
            let b = obj.try_borrow().ok()?;
            if b.class == ClassId::DataView && write.is_none() && Gc::ptr_eq(&obj, receiver) {
                return Self::method(obj.clone(), key);
            }
            if b.class.is_typed_array() && Gc::ptr_eq(&obj, receiver) {
                let PropKey::Index(index) = key else {
                    if write.is_some() {
                        return None;
                    }
                    return Self::method(obj.clone(), key);
                };
                let x = if let Some(v) = &write {
                    Some(self.number(v)?)
                } else {
                    None
                };
                return self.view(ctx, &obj, *index, x);
            }
            if let Some(a) = b.array() {
                if b.class != ClassId::Array
                    || !a.dense
                    || a.elements.len() != a.length as usize
                    || write.is_some()
                {
                    return None;
                }
                if let PropKey::Index(i) = key {
                    return Some(Atom::Value(a.elements.get(*i as usize)?.clone()));
                }
            } else if b.class != ClassId::Object || !matches!(b.data, ObjectData::None) {
                return None;
            }
            if let Some(prop) = b.props().get(key) {
                match &prop.value {
                    PropValue::Value(v) => {
                        let reg = if let Some(w) = &write {
                            if !Gc::ptr_eq(&obj, receiver) || !prop.flags.writable() {
                                return None;
                            }
                            Some(self.number(w)?)
                        } else {
                            None
                        };
                        return self.home(Place::Field(obj.clone(), key.clone()), v, reg);
                    }
                    PropValue::Accessor(acc) => {
                        // Invoke only a provably translatable accessor; no
                        // getter is executed as a side effect of compilation.
                        let (func, args) = if let Some(w) = write {
                            (acc.set.clone()?, vec![w])
                        } else {
                            (acc.get.clone()?, Vec::new())
                        };
                        drop(b);
                        return self.call(ctx, Atom::Value(func), base.clone(), &args, depth + 1);
                    }
                }
            }
            let next = b.proto()?.clone();
            drop(b);
            obj = next;
        }
        None
    }
}

struct Input<'a> {
    code: &'a FunctionBytecode,
    args: &'a [Atom],
    cells: &'a [CellRef],
    receiver: Atom,
    depth: usize,
}
impl Span<'_> {
    fn call(
        &mut self,
        ctx: &mut Context,
        func: Atom,
        receiver: Atom,
        args: &[Atom],
        depth: usize,
    ) -> Option<Atom> {
        if depth > 4 {
            return None;
        }
        ctx.enter_call().ok()?;
        let result = self.callee(ctx, func, receiver, args, depth);
        ctx.leave_call();
        result
    }
    fn data_view(
        &mut self,
        receiver: &Atom,
        args: &[Atom],
        kind: ElementType,
        store: bool,
    ) -> Option<Atom> {
        let obj = receiver.object()?;
        if !matches!(kind, ElementType::Float32 | ElementType::Float64) {
            return None;
        }
        if let Some(old) = &self.view {
            if !Gc::ptr_eq(old, obj) {
                return None;
            }
        } else {
            self.view = Some(obj.clone())
        }
        let offset = match args.first()? {
            Atom::Value(Value::Int(i)) => usize::try_from(*i).ok()?,
            _ => return None,
        };
        let little = match args.get(1 + usize::from(store)) {
            None => false,
            Some(Atom::Value(Value::Bool(b))) => *b,
            _ => return None,
        };
        let b = obj.try_borrow().ok()?;
        if b.class != ClassId::DataView {
            return None;
        }
        let ObjectData::View(view) = &b.data else {
            return None;
        };
        let storage = view.buffer.try_borrow().ok()?;
        let ObjectData::Buffer(buf) = &storage.data else {
            return None;
        };
        let room = buf.bytes.len().checked_sub(view.byte_offset)?;
        let len = view.byte_length.unwrap_or(room);
        if buf.detached
            || buf.shared
            || buf.immutable
            || len > room
            || offset.checked_add(kind.size())? > len
        {
            return None;
        }
        let address = view.byte_offset + offset;
        if store {
            let r = self.number(args.get(1)?)?;
            self.home(
                Place::Bytes(view.buffer.clone(), address, kind, little),
                &Value::Int(0),
                Some(r),
            )?;
            self.last_store = Some((address, kind, little, r));
            return Some(Atom::Value(Value::Undefined));
        }
        // Only forward from the most recent store, with identical byte
        // order and width. Any partial alias or live-in read deoptimizes.
        let (addr, ty, le, r) = self.last_store?;
        if (addr, ty, le) != (address, kind, little) {
            return None;
        }
        Some(Atom::Number(if kind == ElementType::Float32 {
            self.emit(Instruction::Round(r))?
        } else {
            r
        }))
    }
    fn callee(
        &mut self,
        ctx: &mut Context,
        func: Atom,
        receiver: Atom,
        args: &[Atom],
        depth: usize,
    ) -> Option<Atom> {
        let child;
        let captures;
        let body;
        let cells;
        if let Atom::Child(k) = func {
            body = self.frame.func.children.get(k as usize)?.as_ref();
            if !body.is_arrow {
                return None;
            }
            captures = body
                .captures
                .iter()
                .map(|c| match *c {
                    Capture::Local(i) => self.frame.boxes.get(i as usize).cloned(),
                    Capture::Upvalue(i) => self.frame.closure.upvalues.get(i as usize).cloned(),
                })
                .collect::<Option<Vec<_>>>()?;
            cells = &captures[..];
        } else {
            let callee = func.object()?.try_borrow().ok()?;
            match &callee.data {
                ObjectData::Function(FunctionData::Script { closure, ctor })
                    if *ctor != CtorKind::ClassConstructor && closure.with_scopes.is_empty() =>
                {
                    child = closure.clone();
                    body = &child.func;
                    cells = &child.upvalues[..];
                    if let Some(index) = &self.boxed {
                        // Pre-existing closures could point at an older loop cell.
                        if cells.iter().any(|c| Gc::ptr_eq(c, index)) {
                            return None;
                        }
                    }
                }
                ObjectData::Function(FunctionData::Native {
                    func,
                    magic,
                    ctor: CtorKind::None,
                }) => {
                    let function = *func as usize;
                    if function == number::unary as *const () as usize && args.len() == 1 {
                        let x = self.number(&args[0])?;
                        return Some(Atom::Number(self.emit(Instruction::Unary(*magic, x))?));
                    }
                    let store = function == typedarray::dv_set as *const () as usize;
                    if store || function == typedarray::dv_get as *const () as usize {
                        let ty = typedarray::DV_TYPES.get(*magic as usize)?.0;
                        return self.data_view(&receiver, args, ty, store);
                    }
                    if function == typedarray::ta_set as *const () as usize
                        && (1..=2).contains(&args.len())
                    {
                        let Atom::List(items) = &args[0] else {
                            return None;
                        };
                        if items.is_empty() {
                            return None;
                        }
                        let offset = match args.get(1) {
                            None => 0,
                            Some(Atom::Value(Value::Int(i))) => u32::try_from(*i).ok()?,
                            _ => return None,
                        };
                        for (i, x) in items.iter().enumerate() {
                            let v = self.number(x)?;
                            self.view(
                                ctx,
                                receiver.object()?,
                                offset.checked_add(i as u32)?,
                                Some(v),
                            )?;
                        }
                        return Some(Atom::Value(Value::Undefined));
                    }
                    let fold = function == array::reduce as *const () as usize
                        && *magic == array::FORWARD
                        && args.len() == 2;
                    let each = function == array::iterative as *const () as usize
                        && *magic == array::FOR_EACH
                        && args.len() == 1;
                    let project = function == array::iterative as *const () as usize
                        && matches!(*magic, array::MAP | array::FILTER)
                        && args.len() == 1;
                    if !fold && !each && !project {
                        return None;
                    }
                    let items = if let Atom::List(v) = &receiver {
                        // A derived array inherits the same unmodified constructor.
                        v.clone()
                    } else {
                        let source = receiver.object()?.try_borrow().ok()?;
                        let arr = source.array()?;
                        if source.class != ClassId::Array
                            || !arr.dense
                            || arr.length as usize != arr.elements.len()
                            || arr.length > 16
                            || arr.length == 0
                        {
                            return None;
                        }
                        if project
                            && (!Gc::ptr_eq(
                                source.proto()?,
                                ctx.intrinsics.array_prototype.as_ref()?,
                            ) || !counting::ordinary_species(
                                ctx,
                                receiver.value()?,
                                ctx.intrinsics.array_constructor.as_ref()?,
                            ))
                        {
                            return None;
                        }
                        arr.elements.iter().cloned().map(Atom::Value).collect()
                    };
                    // Empty arrays must still check callback callability.
                    if items.is_empty() {
                        return None;
                    }
                    let mut projected = Vec::new();
                    let mut acc = if fold {
                        args[1].clone()
                    } else {
                        Atom::Value(Value::Undefined)
                    };
                    for (i, v) in items.iter().enumerate() {
                        let mut inputs = Vec::with_capacity(4);
                        if fold {
                            inputs.push(acc.clone());
                        }
                        inputs.push(v.clone());
                        inputs.push(Atom::Value(Value::Int(i as i32)));
                        inputs.push(receiver.clone());
                        let result = self.call(
                            ctx,
                            args[0].clone(),
                            Atom::Value(Value::Undefined),
                            &inputs,
                            depth + 1,
                        )?;
                        if fold {
                            acc = result;
                        } else if project && *magic == array::MAP {
                            if matches!(result, Atom::List(_) | Atom::Child(_)) {
                                return None;
                            }
                            projected.push(result);
                        } else if project && result.value()?.to_boolean() {
                            projected.push(v.clone());
                        }
                    }
                    return Some(if project { Atom::List(projected) } else { acc });
                }
                _ => return None,
            }
        }
        if body.has_direct_eval
            || body.kind.is_generator()
            || body.kind.is_async()
            || body.num_boxes != 0
            || body.is_derived_constructor
            || body.uses_arguments
            || body.code.len() > 48
            || body.num_locals > 12
        {
            return None;
        }
        self.translate(
            ctx,
            Input {
                code: body,
                args,
                cells,
                receiver,
                depth,
            },
            0,
            body.code.len(),
        )
    }

    fn operand(&mut self, scope: &Input<'_>, locals: &[Option<Atom>], n: u16) -> Option<Atom> {
        if scope.depth == 0 {
            if let Some((_, v)) = self.alias.iter().find(|(k, _)| *k == n) {
                return Some(v.clone());
            }
            let v = self.local(n, None)?;
            if matches!(v, Atom::Value(Value::Str(_) | Value::Object(_))) {
                if self.strings.iter().any(|(k, _)| *k == n)
                    || self.lists.iter().any(|(k, _)| *k == n)
                {
                    return None;
                }
                self.read_slots.push(n);
            }
            Some(v)
        } else {
            locals.get(n as usize)?.clone()
        }
    }

    fn translate(
        &mut self,
        ctx: &mut Context,
        scope: Input<'_>,
        mut pc: usize,
        end: usize,
    ) -> Option<Atom> {
        use Instr::*;
        let mut stack: Vec<Atom> = Vec::with_capacity(8);
        let mut locals: [Option<Atom>; 12] = core::array::from_fn(|_| None);
        let f = scope.code;
        let mut iter: Option<alloc::vec::IntoIter<Value>> = None;
        while pc < end {
            let instr = *f.code.get(pc)?;
            pc += 1;
            self.ticks += 1;
            if self.ticks > 2048 || stack.len() > 20 {
                return None;
            }
            let atom = match instr {
                BindArgument { arg, local } if scope.depth != 0 => {
                    self.ticks += 1;
                    *locals.get_mut(local as usize)? = Some(scope.args.get(arg as usize)?.clone());
                    continue;
                }
                GetLocal(n) | GetLocalChecked(n) => self.operand(&scope, &locals, n)?,
                GetBox(n) | GetBoxChecked(n) if scope.depth == 0 => {
                    self.cell(self.frame.boxes.get(n as usize)?, None)?
                }
                GetUpvalue(n) | GetUpvalueChecked(n) => {
                    self.cell(scope.cells.get(n as usize)?, None)?
                }
                LoadArg(i) if scope.depth > 0 => scope.args.get(i as usize)?.clone(),
                IterStart if scope.depth > 0 && iter.is_none() => {
                    let v = stack.pop()?;
                    let obj = v.object()?.try_borrow().ok()?;
                    let a = obj.array()?;
                    if obj.class != ClassId::Array
                        || !a.dense
                        || a.elements.len() > 16
                        || a.elements.len() != a.length as usize
                        || !array::standard_iteration(ctx, &obj)
                    {
                        return None;
                    }
                    iter = Some(a.elements.clone().into_iter());
                    continue;
                }
                IterNext(_) => Atom::Value(iter.as_mut()?.next()?),
                IterClose => {
                    iter.take()?;
                    continue;
                }
                True | False => Atom::Value(Value::Bool(matches!(instr, True))),
                Int(i) => Atom::Value(Value::Int(i)),
                Const(i) => Atom::Value(f.constants.get(i as usize)?.clone()),
                This if scope.depth != 0 && !f.is_arrow && scope.receiver.object().is_some() => {
                    scope.receiver.clone()
                }
                GetGlobal(k) => {
                    let key @ PropKey::Str(name) = f.key_at(k)? else {
                        return None;
                    };
                    if ctx.get_global_lexical(name).is_some() {
                        return None;
                    }
                    let v = ctx
                        .global()
                        .try_borrow()
                        .ok()?
                        .own_value(key, &ctx.names.length)?
                        .clone();
                    v.as_object()?;
                    Atom::Value(v)
                }
                Closure(c) if scope.depth == 0 => Atom::Child(c),
                SetLocal(n) | InitLocal(n) => {
                    let x = stack.pop()?;
                    if scope.depth == 0 {
                        if let Atom::List(items) = &x {
                            // No live-in read of this binding. Publish the last
                            // fresh array, never the object from a prior turn.
                            if self.read_slots.contains(&n)
                                || !matches!(self.frame.locals.get(n as usize)?, Value::Object(_))
                            {
                                return None;
                            }
                            if let Some((_, len)) = self.lists.iter().find(|(k, _)| *k == n) {
                                if *len != items.len() {
                                    return None;
                                }
                            } else {
                                self.lists.push((n, items.len()));
                            }
                            for (i, value) in items.iter().enumerate() {
                                let reg = self.number(value)?;
                                self.home(Place::Lane(n, i), &Value::Int(0), Some(reg))?;
                            }
                            self.alias.retain(|(k, _)| *k != n);
                            self.alias.push((n, x));
                            continue;
                        }
                        if let Atom::Value(v @ Value::Str(_)) = &x {
                            // This slot must be overwritten before its first
                            // read in *each* phase, so no loop-carried key is lost.
                            if self.read_slots.contains(&n)
                                || !matches!(self.frame.locals.get(n as usize)?, Value::Str(_))
                            {
                                return None;
                            }
                            self.strings.retain(|(k, _)| *k != n);
                            self.strings.push((n, v.clone()));
                            self.alias.retain(|(k, _)| *k != n);
                            self.alias.push((n, x));
                            continue;
                        }
                        let r = self.number(&x)?;
                        self.local(n, Some(r))?;
                        self.alias.retain(|(k, _)| *k != n);
                        if x.constant().is_some() {
                            self.alias.push((n, x));
                        }
                    } else {
                        *locals.get_mut(n as usize)? = Some(x);
                    }
                    continue;
                }
                InitBox(n) | SetBox(n) if scope.depth == 0 => {
                    let source = stack.pop()?;
                    let x = self.number(&source)?;
                    let cell = self.frame.boxes.get(n as usize)?;
                    self.cell(cell, Some(x))?;
                    if let Atom::Value(v) = source {
                        if v.is_number() {
                            self.known_cell = Some((cell.clone(), v));
                        }
                    }
                    continue;
                }
                SetUpvalueChecked(n) | SetUpvalue(n) => {
                    let x = self.number(&stack.pop()?)?;
                    self.cell(scope.cells.get(n as usize)?, Some(x))?;
                    continue;
                }
                GetLocalProp { local, key, keep } => {
                    let obj = self.operand(&scope, &locals, local)?;
                    if keep {
                        stack.push(obj.clone())
                    }
                    self.property(ctx, &obj, f.key_at(key)?, None, scope.depth)?
                }
                GetProp(k) => self.property(ctx, &stack.pop()?, f.key_at(k)?, None, scope.depth)?,
                GetPropDyn => {
                    let key = stack.pop()?.key()?;
                    self.property(ctx, &stack.pop()?, &key, None, scope.depth)?
                }
                SetProp(k) => {
                    let value = stack.pop()?;
                    self.property(ctx, &stack.pop()?, f.key_at(k)?, Some(value), scope.depth)?;
                    continue;
                }
                SetPropDyn => {
                    let value = stack.pop()?;
                    let key = stack.pop()?.key()?;
                    self.property(ctx, &stack.pop()?, &key, Some(value), scope.depth)?;
                    continue;
                }
                NewArray => Atom::List(Vec::new()),
                ArrayPush => {
                    let value = stack.pop()?;
                    if matches!(value, Atom::List(_) | Atom::Child(_)) {
                        return None;
                    }
                    let Atom::List(v) = stack.last_mut()? else {
                        return None;
                    };
                    if v.len() >= 16 {
                        return None;
                    }
                    v.push(value);
                    continue;
                }
                Lt | Gt | Le | Ge => {
                    let b = stack.pop()?.constant()?;
                    let a = stack.pop()?.constant()?;
                    Atom::Value(Value::Bool(match instr {
                        Lt => a < b,
                        Gt => a > b,
                        Le => a <= b,
                        _ => a >= b,
                    }))
                }
                Dup => stack.last()?.clone(),
                DupReference => {
                    let idx = stack.len().checked_sub(2)?;
                    stack.push(stack[idx].clone());
                    stack[idx + 1].clone()
                }
                Pop => {
                    stack.pop()?;
                    continue;
                }
                Jump(target) if target as usize >= pc && target as usize <= end => {
                    pc = target as usize;
                    continue;
                }
                JumpIfFalse(target) | JumpIfTrue(target)
                    if target as usize >= pc && target as usize <= end =>
                {
                    if stack.pop()?.value()?.to_boolean() == matches!(instr, JumpIfTrue(_)) {
                        pc = target as usize;
                    }
                    continue;
                }
                Call(n) | CallMethod(n) if n <= 4 => {
                    let args = stack.split_off(stack.len().checked_sub(n as usize)?);
                    let func = stack.pop()?;
                    let this = if matches!(instr, CallMethod(_)) {
                        stack.pop()?
                    } else {
                        Atom::Value(Value::Undefined)
                    };
                    self.call(ctx, func, this, &args, scope.depth + 1)?
                }
                Return if scope.depth != 0 && stack.len() == 1 => return stack.pop(),
                ReturnUndefined if scope.depth != 0 && stack.is_empty() => {
                    return Some(Atom::Value(Value::Undefined))
                }
                BinOpInt { op, imm } => {
                    self.numeric(stack.pop()?, op, Atom::Value(Value::Int(imm)))?
                }
                BinOpConst { op, index } => self.numeric(
                    stack.pop()?,
                    op,
                    Atom::Value(f.constants.get(index as usize)?.clone()),
                )?,
                BinOpLocal { op, local } => {
                    let v = self.operand(&scope, &locals, local)?;
                    self.numeric(stack.pop()?, op, v)?
                }
                LocalBinOpInt { op, left, imm } => {
                    let v = self.operand(&scope, &locals, left)?;
                    self.numeric(v, op, Atom::Value(Value::Int(imm)))?
                }
                LocalBinOpLocal { op, left, right } => {
                    let a = self.operand(&scope, &locals, left)?;
                    let b = self.operand(&scope, &locals, right)?;
                    self.numeric(a, op, b)?
                }
                _ => {
                    let op = bin_kind(&instr)?;
                    let b = stack.pop()?;
                    self.numeric(stack.pop()?, op, b)?
                }
            };
            stack.push(atom);
        }
        (stack.is_empty() && scope.depth == 0).then_some(Atom::Value(Value::Undefined))
    }
}

impl Span<'_> {
    // Forward register copies within the cycle. Home registers remain live
    // until all next-state values have been read (parallel assignment).
    fn compact(&mut self) -> Vec<(Reg, Reg)> {
        let mut current = (0..self.data.len() as Reg).collect::<Vec<_>>();
        self.ops.retain_mut(|(dst, op)| {
            let resolve = |r: &mut Reg| *r = current[*r as usize];
            if let Instruction::Copy(x) = op {
                current[*dst as usize] = current[*x as usize];
                return false;
            }
            op.inputs(resolve);
            true
        });
        let mut outputs = self
            .homes
            .iter()
            .filter(|h| h.written)
            .map(|h| (h.reg, current[h.reg as usize]))
            .collect::<Vec<_>>();
        if self.ops.len() < 12 {
            return outputs;
        }

        // Mark live ranges backwards, including the simultaneous loop-carried
        // assignment. Never recycle a constant, the index or a home slot.
        let mut last = vec![0usize; current.len()];
        for &(_, r) in &outputs {
            last[r as usize] = usize::MAX;
        }
        for (i, (dest, op)) in self.ops.iter_mut().enumerate().rev() {
            if last[*dest as usize] != 0 {
                op.inputs(|x| last[*x as usize] = last[*x as usize].max(i + 1));
            }
        }
        let mut free = Vec::new();
        let mut temporary = vec![false; current.len()];
        for (r, _) in &self.ops {
            temporary[*r as usize] = true;
        }
        let mut pc = 0;
        self.ops.retain_mut(|(dst, op)| {
            pc += 1;
            let slot = *dst as usize;
            if last[slot] == 0 {
                return false;
            }
            op.inputs(|r| {
                let id = *r as usize;
                if temporary[id] {
                    *r = current[id];
                    if last[id] == pc {
                        // Both operands can consume the same value.
                        last[id] = 0;
                        free.push(*r);
                    }
                }
            });
            if let Some(r) = free.pop() {
                *dst = r;
            }
            current[slot] = *dst;
            true
        });
        for (_, r) in &mut outputs {
            if temporary[*r as usize] {
                *r = current[*r as usize]
            }
        }
        outputs
    }
    fn execute(mut self, ctx: &mut Context) -> Option<(Vec<(Place, Value)>, i32)> {
        let (start, end) = if self.boxed.is_some() {
            (self.frame.pc + 3, self.back - 7)
        } else {
            (self.frame.pc + 3, self.back - 4)
        };
        // A block-local cell can be reused only when its previous identity
        // is unobservable and initialization dominates every possible read.
        // The translator only consumes closures inline, never exports them.
        // Keep the allocation's tick in every phase, including partial spans.
        let mut overhead = if self.boxed.is_some() { 11 } else { 8 };
        let start = if let Instr::NewBox(slot) = self.frame.func.code[start] {
            use Instr::*;
            if !self.frame.boxes.get(slot as usize)?.private_to_frame() {
                return None;
            }
            let init = self
                .frame
                .func
                .code
                .get(start + 1..end)?
                .iter()
                .find(|op| {
                    !matches!(
                        op,
                        Int(_)
                            | Const(_)
                            | GetLocal(_)
                            | GetLocalChecked(_)
                            | LocalBinOpInt { .. }
                            | LocalBinOpLocal { .. }
                            | BinOpInt { .. }
                            | BinOpConst { .. }
                            | BinOpLocal { .. }
                    )
                })?;
            if !matches!(init, InitBox(i) if *i == slot) {
                return None;
            }
            overhead += 1;
            start + 1
        } else {
            start
        };
        loop {
            self.alias.clear();
            self.known_cell = None;
            self.ticks += overhead;
            self.translate(
                ctx,
                Input {
                    code: &self.frame.func,
                    args: &[],
                    cells: &self.frame.closure.upvalues,
                    receiver: Atom::Value(Value::Undefined),
                    depth: 0,
                },
                start,
                end,
            )?;
            self.phase += 1;
            if self.phase % self.period == 0 {
                break;
            }
            if self.phase >= 32 || self.first + self.phase >= self.stop {
                return None;
            }
        }
        if self.homes.len() > 96 || self.ticks == 0 {
            return None;
        }
        let count = ctx
            .available_steps(self.ticks)
            .min(((self.stop - self.first).min(2048) / self.phase) as u64);
        if count < 3 {
            return None;
        }
        let copies = self.compact();
        if copies.is_empty() {
            return None;
        }
        // A source that is also an earlier destination needs a snapshot.
        // Fresh temporaries can be copied straight to the homes.
        let parallel = copies
            .iter()
            .enumerate()
            .any(|(i, &(_, src))| copies[..i].iter().any(|&(dst, _)| dst == src));
        let mut results = if parallel {
            vec![0.; copies.len()]
        } else {
            Vec::new()
        };
        for (_, op) in &mut self.ops {
            *op = match *op {
                Instruction::Op(BinKind::Add, x, y) => Instruction::Add(x, y),
                Instruction::Op(BinKind::Sub, x, y) => Instruction::Sub(x, y),
                Instruction::Op(BinKind::Mul, x, y) => Instruction::Mul(x, y),
                other => other,
            };
        }
        let mut data = self.data;
        let mut index = self.first;
        // All guards are complete. No reference to a JS storage location
        // is used during the kernel, including view buffers and closure cells.
        if !ctx.tick_precharged(count * self.ticks) {
            return None;
        }
        // Decode short scalar recurrences once instead of redispatching
        // the two products and the ordered additions for every step.
        let mut cycles = count;
        if let [(p, Instruction::Mul(x, m)), (q, Instruction::Mul(i, k)), (v, Instruction::Add(l, r)), (s, Instruction::Add(total, term))] =
            self.ops.as_slice()
        {
            let changed = [self.origin, *x, *total, *p, *q, *v, *s];
            if *i == self.origin
                && p == l
                && q == r
                && term == v
                && copies.len() == 2
                && copies.contains(&(*x, *v))
                && copies.contains(&(*total, *s))
                && x != total
                && !changed.contains(m)
                && !changed.contains(k)
            {
                let (mut value, mut sum, scale, slope) = (
                    data[*x as usize],
                    data[*total as usize],
                    data[*m as usize],
                    data[*k as usize],
                );
                for _ in 0..count {
                    value = value * scale + index as f64 * slope;
                    sum += value;
                    index += self.phase;
                }
                data[*x as usize] = value;
                data[*total as usize] = sum;
                cycles = 0;
                count_event!("register_recurrence");
            }
        }
        for _ in 0..cycles {
            data[self.origin as usize] = index as f64;
            for &(dst, op) in &self.ops {
                let r = |i: Reg| data[i as usize];
                data[dst as usize] = match op {
                    // Span entry proves a nonnegative i32 index and
                    // the divisor is a positive integer constant.
                    Instruction::IndexRemainder(d) => (index as u32 % d) as f64,
                    Instruction::Add(x, y) => r(x) + r(y),
                    Instruction::Sub(x, y) => r(x) - r(y),
                    Instruction::Mul(x, y) => r(x) * r(y),
                    Instruction::Op(k, x, y) => binary(k, r(x), r(y)),
                    Instruction::Unary(k, x) => number::unary_numeric(r(x), k),
                    Instruction::Round(x) => r(x) as f32 as f64,
                    Instruction::Clamp(x) => typedarray::clamp_u8(r(x)) as f64,
                    Instruction::Digits(x) => {
                        ((r(x) as u32).checked_ilog10().unwrap_or(0) + 1) as f64
                    }
                    Instruction::Copy(_) => unreachable!(),
                }
            }
            if !parallel {
                for &(dst, src) in &copies {
                    data[dst as usize] = data[src as usize]
                }
            } else {
                for (v, &(_, src)) in results.iter_mut().zip(&copies) {
                    *v = data[src as usize]
                }
                for (&v, &(dst, _)) in results.iter().zip(&copies) {
                    data[dst as usize] = v
                }
            }
            index += self.phase;
        }
        let mut updates = Vec::with_capacity(self.homes.len());
        for (slot, len) in self.lists {
            let mut elements = vec![Value::Undefined; len];
            for h in &self.homes {
                if let Place::Lane(n, i) = h.place {
                    if slot == n {
                        elements[i] = Value::number(data[h.reg as usize]);
                    }
                }
            }
            updates.push((
                Place::Local(slot),
                Value::Object(ctx.new_array_from(elements)),
            ));
        }
        updates.extend(
            self.homes
                .into_iter()
                .filter(|h| h.written && !matches!(h.place, Place::Lane(..)))
                .map(|h| (h.place, Value::number(data[h.reg as usize]))),
        );
        updates.extend(self.strings.into_iter().map(|(n, v)| (Place::Local(n), v)));
        Some((updates, index))
    }
}

pub(in crate::vm) fn resume(ctx: &mut Context, f: &mut Frame, back: usize) -> Option<()> {
    use Instr::*;
    let code = &f.func.code;
    let h = f.pc;
    if !f.func.register_spans
        || f.func.has_direct_eval
        || !f.with_scopes.is_empty()
        || !f.closure.with_scopes.is_empty()
        || !(11..=152).contains(&back.checked_sub(h)?)
    {
        return None;
    }
    let BranchCmp {
        op: CmpOp::Lt,
        on_true: false,
        target,
    } = code[h + 2]
    else {
        return None;
    };
    if target as usize != back + 1 {
        return None;
    }
    let (bound, stop) = match code[h + 1] {
        Int(i) => (None, i),
        GetLocal(i) | GetLocalChecked(i) => {
            let Value::Int(n) = *f.locals.get(i as usize)? else {
                return None;
            };
            (Some(i), n)
        }
        _ => return None,
    };
    let (index, first, boxed) = match code[h] {
        GetLocal(i) | GetLocalChecked(i) => {
            if !matches!(code[back-4..back],[GetLocalChecked(k)|GetLocal(k),ToNumeric,Step(true),SetLocal(n)] if i==k && i==n)
            {
                return None;
            }
            let Value::Int(n) = *f.locals.get(i as usize)? else {
                return None;
            };
            (i, n, None)
        }
        GetBoxChecked(i) | GetBox(i) => {
            if !matches!(code[back-7..back],[GetBox(j),NewBox(k),SetBox(m),GetBoxChecked(n),ToNumeric,Step(true),SetBox(p)] if [j,k,m,n,p].iter().all(|k|*k==i))
            {
                return None;
            }
            let cell = f.boxes.get(i as usize)?;
            let Value::Int(n) = cell.try_borrow().ok()?.value else {
                return None;
            };
            (i, n, Some(cell.clone()))
        }
        _ => return None,
    };
    if first < 0 || stop <= first || stop - first < 16 {
        return None;
    }
    let needs_cell = boxed.is_some();
    let span = Span {
        frame: f,
        back,
        index,
        bound,
        boxed,
        view: None,
        last_store: None,
        first,
        stop,
        phase: 0,
        period: 1,
        ticks: 0,
        ops: Vec::new(),
        data: vec![first as f64],
        homes: Vec::new(),
        origin: 0,
        alias: Vec::new(),
        known_cell: None,
        read_slots: Vec::new(),
        strings: Vec::new(),
        lists: Vec::new(),
    };
    let (updates, end) = span.execute(ctx)?;
    for (place, v) in updates {
        match place {
            Place::Lane(..) => unreachable!(),
            Place::Local(i) => f.locals[i as usize] = v,
            Place::Cell(cell) => cell.borrow_mut().value = v,
            Place::Field(o, key) => {
                let mut obj = o.borrow_mut();
                let PropValue::Value(slot) = &mut obj
                    .props_mut()
                    .get_mut(&key)
                    .expect("guarded own field")
                    .value
                else {
                    unreachable!()
                };
                *slot = v
            }
            Place::Bytes(buffer, address, ty, little) => {
                let mut b = buffer.borrow_mut();
                let ObjectData::Buffer(buf) = &mut b.data else {
                    unreachable!()
                };
                typedarray::write_element(
                    &mut buf.bytes,
                    address,
                    ty,
                    little,
                    typedarray::RawElement::Number(v.as_f64().unwrap()),
                );
            }
            Place::View(o, i) => {
                let written = ctx.typed_array_set(&o, i as usize, &v);
                debug_assert!(written.is_ok());
            }
        }
    }
    if needs_cell {
        f.boxes[index as usize] = ctx.alloc_box(Value::Int(end))
    } else {
        f.locals[index as usize] = Value::Int(end)
    }
    count_event!("register_span");
    Some(())
}
