//! Immutable register code over the optimized bytecode. Every PC remains a
//! valid interpreter entry. A block is pure up to its single commit, so an
//! accessor, conversion, budget boundary or changed shape can retry at its
//! first instruction, even in the middle of a try/finally.
use super::*;
use crate::bytecode::{cmp_op, for_each_label};
use crate::context::VmMode;

mod lower;

const TEMPS: usize = 6;
#[derive(Clone, Copy)]
enum SourceReg {
    Slot(u16),
    Arg(u16),
    Literal(u32),
    Int(i32),
    Temp(u8),
    Bool(bool),
    Null,
    Undefined,
}
use SourceReg as R;
#[derive(Clone, Copy)]
enum Compute {
    Capture(u16),
    Boxed(u16),
    Binary(BinKind, R, R),
    Compare(CmpOp, R, R),
    Neg(R),
    Not(R),
    Property(R, u32),
    Element(R, R),
}
struct Operation {
    dst: u8,
    compute: Compute,
}
#[derive(Clone, Copy)]
enum Exit {
    Bind,
    Jump(u32),
    Push(R),
    Return(R),
    Local(u16, R),
    Capture(u16, R, bool),
    Cell(u16, R),
    Branch(R, bool, u32),
    Compare(CmpOp, R, R, bool, u32),
    Property(R, u32, R),
    Element(R, R, R),
    Step(u16, bool),
}
struct Block {
    offset: u32,
    len: u8,
    width: u8,
    end: u32,
    exit: Exit,
}
pub(crate) struct Program {
    threaded: bool,
    entries: Vec<u16>,
    blocks: Vec<Block>,
    operations: Vec<Operation>,
    leaf: Option<u16>,
    params: u16,
}

// Reading a register never executes script. Source slots remain borrowed
// until the last use, so most locals and arguments do not need Value clones.
struct Inputs<'a> {
    closure: &'a Closure,
    frame: Option<&'a Frame>,
    args: &'a [Value],
}
struct Bank<'a> {
    values: &'a mut [Value],
}
impl Bank<'_> {
    #[inline]
    fn read<'a>(&'a self, env: &'a Inputs<'_>, r: R) -> Option<&'a Value> {
        let v = match r {
            R::Temp(i) => self.values.get(i as usize)?,
            R::Slot(i) => {
                if let Some(f) = env.frame {
                    f.locals.get(i as usize)?
                } else {
                    // Direct calls only accept a prefix of one-to-one parameters.
                    env.args.get(i as usize).unwrap_or(&Value::Undefined)
                }
            }
            R::Arg(i) => env.args.get(i as usize).unwrap_or(&Value::Undefined),
            R::Literal(i) => env.closure.func.constants.get(i as usize)?,
            R::Bool(true) => &Value::Bool(true),
            R::Bool(false) => &Value::Bool(false),
            R::Undefined => &Value::Undefined,
            R::Null => &Value::Null,
            R::Int(_) => return None,
        };
        (!v.is_uninitialized()).then_some(v)
    }
    #[inline]
    fn value(&self, env: &Inputs<'_>, r: R) -> Option<Value> {
        if let R::Int(i) = r {
            Some(Value::Int(i))
        } else {
            self.read(env, r).cloned()
        }
    }
    #[inline]
    fn number(&self, env: &Inputs<'_>, r: R) -> Option<f64> {
        if let R::Int(i) = r {
            Some(i as f64)
        } else {
            self.read(env, r)?.as_f64()
        }
    }
    fn compare(&self, env: &Inputs<'_>, kind: CmpOp, x: R, y: R) -> Option<bool> {
        let (a, b) = (self.number(env, x)?, self.number(env, y)?);
        Some(match kind {
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
            CmpOp::Eq | CmpOp::StrictEq => a == b,
            CmpOp::Ne | CmpOp::StrictNe => a != b,
        })
    }
    fn key(&self, env: &Inputs<'_>, key: R) -> Option<PropKey> {
        match self.value(env, key)? {
            Value::Int(i) if i >= 0 => Some(PropKey::Index(i as u32)),
            Value::Str(s) => Some(PropKey::from_string(&s)),
            _ => None,
        }
    }
    #[inline]
    fn compute(
        &self,
        ctx: &mut Context,
        env: &Inputs<'_>,
        op: Compute,
        site: usize,
    ) -> Option<Value> {
        use Compute::*;
        let f = &env.closure.func;
        match op {
            Capture(i) => {
                let cell = env.closure.upvalues.get(i as usize)?.try_borrow().ok()?;
                (!cell.value.is_uninitialized()).then(|| cell.value.clone())
            }
            Boxed(i) => {
                let cell = env.frame?.boxes.get(i as usize)?.try_borrow().ok()?;
                (!cell.value.is_uninitialized()).then(|| cell.value.clone())
            }
            Binary(op, x, y) => {
                let a;
                let b;
                let left = if let R::Int(i) = x {
                    a = Value::Int(i);
                    &a
                } else {
                    self.read(env, x)?
                };
                let right = if let R::Int(i) = y {
                    b = Value::Int(i);
                    &b
                } else {
                    self.read(env, y)?
                };
                number_pair(op, left, right)
            }
            Compare(kind, x, y) => Some(Value::Bool(self.compare(env, kind, x, y)?)),
            Neg(x) => Some(Value::number(-self.number(env, x)?)),
            Not(x) => Some(Value::Bool(!self.value(env, x)?.to_boolean())),
            Property(obj, key) => {
                read_property(ctx, env, self.read(env, obj)?, f.key_at(key)?, site)
            }
            Element(obj, key) => {
                read_property(ctx, env, self.read(env, obj)?, &self.key(env, key)?, site)
            }
        }
    }
}

fn read_property(
    ctx: &mut Context,
    env: &Inputs<'_>,
    base: &Value,
    key: &PropKey,
    pc: usize,
) -> Option<Value> {
    let Value::Object(o) = base else {
        if let (Value::Str(s), PropKey::Str(k)) = (base, key) {
            if k.eq_str("length") {
                return Some(Value::number(s.len() as f64));
            }
        }
        return None;
    };
    let obj = o.try_borrow().ok()?;
    if let PropKey::Index(i) = key {
        if obj.class == ClassId::Array {
            let a = obj.array()?;
            if a.dense {
                return a.elements.get(*i as usize).cloned();
            }
        }
        if obj.class.is_typed_array() {
            if matches!(obj.class, ClassId::BigInt64Array | ClassId::BigUint64Array) {
                return None;
            }
            drop(obj);
            return ctx.typed_array_get(o, *i as usize);
        }
    }
    if !matches!(obj.class, ClassId::Object | ClassId::Array) {
        return None;
    }
    let slot = (pc ^ ((Ptr::as_ptr(&env.closure.func) as usize) >> 5)) & 255;
    obj.lookup_cached(
        key,
        &ctx.names.length,
        &mut ctx.read_cache[slot],
        &mut ctx.layout_slots,
    )
}

impl Program {
    #[inline]
    fn get(&self, pc: usize) -> Option<&Block> {
        let index = *self.entries.get(pc)?;
        if index == 0 {
            return None;
        }
        self.blocks.get(index as usize - 1)
    }
    fn run<'a>(
        &self,
        ctx: &mut Context,
        env: &Inputs<'_>,
        b: &Block,
        slots: &'a mut [Value],
    ) -> Option<Bank<'a>> {
        let bank = Bank { values: slots };
        let first = b.offset as usize;
        for (n, op) in self
            .operations
            .get(first..first + b.len as usize)?
            .iter()
            .enumerate()
        {
            let value = bank.compute(ctx, env, op.compute, first + n)?;
            bank.values[op.dst as usize] = value;
        }
        Some(bank)
    }
    // Short leaves can return a primitive directly. Guard the whole block,
    // including the result register, before bypassing the temporary bank.
    // Captures are read on every invocation, never baked into the program.
    #[inline]
    fn scalar_return(&self, env: &Inputs<'_>, block: &Block, result: R) -> Option<Value> {
        let R::Temp(out) = result else { return None };
        let start = block.offset as usize;
        let ops = self.operations.get(start..start + block.len as usize)?;
        let (last, prefix) = ops.split_last()?;
        if last.dst != out {
            return None;
        }
        let Compute::Binary(kind, x, y) = last.compute else {
            return None;
        };
        let read = |reg: R| -> Option<Value> {
            let value = match reg {
                R::Slot(i) | R::Arg(i) => env.args.get(i as usize)?,
                R::Literal(i) => env.closure.func.constants.get(i as usize)?,
                R::Int(i) => return Some(Value::Int(i)),
                _ => return None,
            };
            value.is_number().then(|| value.clone())
        };
        match prefix {
            [] => number_pair(kind, &read(x)?, &read(y)?),
            [Operation {
                dst,
                compute: Compute::Capture(slot),
            }] => {
                let cell = env
                    .closure
                    .upvalues
                    .get(*slot as usize)?
                    .try_borrow()
                    .ok()?;
                match (x, y) {
                    (R::Temp(i), rhs) if i == *dst => number_pair(kind, &cell.value, &read(rhs)?),
                    (lhs, R::Temp(i)) if i == *dst => number_pair(kind, &read(lhs)?, &cell.value),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn covered_positions(&self) -> usize {
        (0..self.entries.len())
            .filter_map(|pc| self.get(pc).map(|b| b.end as usize - pc))
            .sum()
    }

    // No frame, aliased arguments, hidden receiver or dynamic scope. Any
    // unsupported operand returns control before charging or mutating.
    pub(in crate::vm) fn direct(
        &self,
        ctx: &mut Context,
        closure: &Closure,
        args: &[Value],
    ) -> Option<Value> {
        self.direct_with_operands(ctx, closure, args, 0)
    }

    pub(super) fn direct_with_operands(
        &self,
        ctx: &mut Context,
        closure: &Closure,
        args: &[Value],
        caller_ticks: u64,
    ) -> Option<Value> {
        let b = self.blocks.get(self.leaf? as usize)?;
        let f = &closure.func;
        if f.num_boxes != 0
            || f.uses_arguments
            || f.has_direct_eval
            || f.kind.is_generator()
            || f.kind.is_async()
            || f.is_derived_constructor
            || !closure.with_scopes.is_empty()
        {
            return None;
        }
        let Exit::Return(r) = b.exit else { return None };
        let env = Inputs {
            closure,
            frame: None,
            args,
        };
        let cost = b.end as u64 + self.params as u64 + caller_ticks;
        if ctx.available_steps(1) < cost {
            return None;
        }
        let v = if let Some(value) = self.scalar_return(&env, b, r) {
            value
        } else {
            self.run(ctx, &env, b, &mut [const { Value::Undefined }; TEMPS])?
                .value(&env, r)?
        };
        ctx.tick_precharged(cost).then_some(())?;
        #[cfg(feature = "diagnostics")]
        crate::diagnostics::charge("register_ticks", cost - caller_ticks);
        count_event!("register_call");
        Some(v)
    }

    #[inline]
    pub(in crate::vm) fn resume(
        &self,
        ctx: &mut Context,
        frame: &mut Frame,
        depth: usize,
    ) -> Option<Flow> {
        // Run whole basic blocks until an unsupported PC or a guard miss.
        // Each committed exit has already published its exact continuation.
        loop {
            let block = self.get(frame.pc)?;
            let flow = self.execute(ctx, frame, block)?;
            if !self.threaded || !matches!(flow, Flow::Next) {
                return Some(flow);
            }
            if matches!(block.exit, Exit::Jump(_)) {
                let pc = block.end as usize - 1;
                if frame.pc < pc && depth < MIN_CALL_DEPTH && frame.rejected_loop as usize != pc {
                    counting::resume(ctx, frame, pc);
                }
            }
        }
    }

    fn execute(&self, ctx: &mut Context, frame: &mut Frame, b: &Block) -> Option<Flow> {
        let mut next = b.end as usize;
        let mut ticks = (next - frame.pc) as u64;
        if matches!(b.exit, Exit::Bind) {
            ticks *= 2;
        }
        if ctx.available_steps(1) < ticks {
            return None;
        }
        let env = Inputs {
            closure: &frame.closure,
            frame: Some(frame),
            args: &frame.args,
        };
        // Share the executor and vary only the scratch storage.
        let mut single;
        let mut full;
        let bank = match b.width {
            0 => Bank { values: &mut [] },
            1 => {
                single = [Value::Undefined];
                self.run(ctx, &env, b, &mut single)?
            }
            _ => {
                full = [const { Value::Undefined }; TEMPS];
                self.run(ctx, &env, b, &mut full)?
            }
        };
        let mut result = Flow::Next;
        match b.exit {
            Exit::Jump(t) => next = t as usize,
            Exit::Bind => {
                for op in &frame.func.code[frame.pc..next] {
                    let Instr::BindArgument { arg, local } = *op else {
                        unreachable!()
                    };
                    frame.locals[local as usize] = frame
                        .args
                        .get(arg as usize)
                        .cloned()
                        .unwrap_or(Value::Undefined);
                }
                count_event!("register_bind");
            }
            Exit::Return(x) => result = Flow::Return(bank.value(&env, x)?),
            Exit::Push(x) => frame.push(bank.value(&env, x)?),
            Exit::Local(i, x) => frame.locals[i as usize] = bank.value(&env, x)?,
            Exit::Step(i, up) => {
                let Value::Int(n) = frame.locals[i as usize] else {
                    return None;
                };
                frame.locals[i as usize] = Value::Int(n.checked_add(if up { 1 } else { -1 })?);
            }
            Exit::Capture(i, x, checked) => {
                let value = bank.value(&env, x)?;
                let mut cell = frame
                    .closure
                    .upvalues
                    .get(i as usize)?
                    .try_borrow_mut()
                    .ok()?;
                if checked && cell.value.is_uninitialized() {
                    return None;
                }
                cell.value = value;
            }
            Exit::Cell(i, x) => {
                let value = bank.value(&env, x)?;
                frame.boxes.get(i as usize)?.try_borrow_mut().ok()?.value = value;
            }
            Exit::Branch(x, on, target) => {
                if bank.value(&env, x)?.to_boolean() == on {
                    next = target as usize
                }
                count_event!("register_branch");
            }
            Exit::Compare(op, x, y, on, target) => {
                if bank.compare(&env, op, x, y)? == on {
                    next = target as usize
                }
                count_event!("register_branch");
            }
            Exit::Property(base, key, x) => {
                let Value::Object(obj) = bank.read(&env, base)? else {
                    return None;
                };
                let key = frame.func.key_at(key)?;
                if !ctx.update_plain(obj, key, &bank.value(&env, x)?, 0) {
                    return None;
                }
            }
            Exit::Element(base, key, x) => {
                let Value::Object(obj) = bank.read(&env, base)? else {
                    return None;
                };
                let key = bank.key(&env, key)?;
                let v = bank.value(&env, x)?;
                if !v.is_number() {
                    return None;
                }
                let class = obj.try_borrow().ok()?.class;
                if class.is_typed_array() {
                    let PropKey::Index(i) = key else { return None };
                    if matches!(class, ClassId::BigInt64Array | ClassId::BigUint64Array)
                        || ctx.typed_array_get(obj, i as usize).is_none()
                    {
                        return None;
                    }
                    ctx.typed_array_set(obj, i as usize, &v).ok()?;
                } else if class == ClassId::Array {
                    let PropKey::Index(i) = key else { return None };
                    let mut receiver = obj.try_borrow_mut().ok()?;
                    let arr = receiver.array_mut()?;
                    if !arr.dense || !arr.elements.get(i as usize)?.is_number() {
                        return None;
                    }
                    arr.elements[i as usize] = v;
                } else if !ctx.update_plain(obj, &key, &v, 0) {
                    return None;
                }
            }
        }
        // No polling, re-entry, allocation or exception between the budget
        // check above and the commit. The next PC always refers to source code.
        let charged = ctx.tick_precharged(ticks);
        debug_assert!(charged);
        frame.pc = next;
        #[cfg(feature = "diagnostics")]
        crate::diagnostics::charge("register_ticks", ticks);
        count_event!("register_block");
        Some(result)
    }
}
