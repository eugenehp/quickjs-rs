//! Register lowering for a basic block ending in a typed-array store.
//! The bytecode stays intact. A failed guard resumes at NewArray, with the
//! receiver, method, budget and backing store untouched.
use super::*;
use crate::builtins::number;
use crate::builtins::typedarray::{ta_set, ElementType};
use crate::bytecode::bin_kind;

const WIDTH: usize = 16;
const LANES: usize = 16;
const MAX_STEPS: usize = 192;

pub(crate) struct Plan {
    pc: usize,
    skip: usize,
    ops: Vec<Op>,
    count: usize,
    offset: Option<usize>,
}
#[derive(Clone, Copy)]
enum Op {
    Local(u8, u16),
    Capture(u8, u16),
    Boxed(u8, u16),
    Int(u8, i32),
    Constant(u8, u32),
    Binary(u8, u8, BinKind),
    Negate(u8),
    Store(u8, u8),
    Unary(u8, u32, u32),
    Scalar(u8, u8),
    Builtin(u8, i32),
}
enum Source<'a> {
    Frame(&'a Frame),
    Row {
        locals: &'a [Option<f64>; WIDTH],
        scalars: &'a [f64; MAX_STEPS],
    },
}

mod batch;
pub(crate) use batch::{collect_fields, find_field, for_each, map_numbers, predicate};
impl Plan {
    pub(crate) fn lower(code: &[Instr]) -> Vec<Self> {
        let mut plans = Vec::new();
        for (i, pair) in code.windows(2).enumerate() {
            if let [Instr::GetProp(_) | Instr::GetLocalProp { keep: true, .. }, Instr::NewArray] =
                pair
            {
                if let Some(plan) = Self::build(i + 2, &code[i + 2..]) {
                    plans.push(plan)
                }
            }
        }
        plans
    }

    fn build(pc: usize, code: &[Instr]) -> Option<Self> {
        use Instr::*;
        let mut ops = Vec::new();
        let mut depth = 0usize;
        let mut calls = Vec::new();
        let mut count = 0;
        let mut cursor = 0;
        // A postfix expression maps to registers by its current stack depth.
        // Binary results overwrite the first input, freeing the second.
        while cursor < MAX_STEPS {
            let op = *code.get(cursor)?;
            let r = depth as u8;
            if r as usize + 1 >= WIDTH {
                return None;
            }
            cursor += 1;
            match op {
                GetLocal(i) | GetLocalChecked(i) => {
                    ops.push(Op::Local(r, i));
                    depth += 1;
                }
                GetBox(i) | GetBoxChecked(i) => {
                    ops.push(Op::Boxed(r, i));
                    depth += 1;
                }
                GetUpvalue(i) | GetUpvalueChecked(i) => {
                    ops.push(Op::Capture(r, i));
                    depth += 1;
                }
                Int(v) => {
                    ops.push(Op::Int(r, v));
                    depth += 1;
                }
                Const(i) => {
                    ops.push(Op::Constant(r, i));
                    depth += 1;
                }
                Neg => ops.push(Op::Negate(r.checked_sub(1)?)),
                GetGlobal(key) => {
                    let [Dup, GetProp(method), ..] = &code[cursor..] else {
                        return None;
                    };
                    cursor += 2;
                    calls.push((r, key, *method));
                }
                CallMethod(1) if !calls.is_empty() => {
                    let (base, key, method) = calls.pop()?;
                    if base as usize + 1 != depth {
                        return None;
                    }
                    ops.push(Op::Unary(base, key, method));
                }
                ArrayPush if depth == 1 && count < LANES && calls.is_empty() => {
                    ops.push(Op::Store(count as u8, 0));
                    count += 1;
                    depth = 0;
                }
                CallMethod(n)
                    if (n == 1 || n == 2)
                        && count > 0
                        && calls.is_empty()
                        && depth + 1 == n as usize =>
                {
                    return Some(Self {
                        pc,
                        skip: cursor,
                        ops,
                        count,
                        offset: (n == 2).then_some(0),
                    })
                }
                LocalBinOpInt { op, left, .. } | LocalBinOpLocal { op, left, right: _ } => {
                    ops.push(Op::Local(r, left));
                    ops.push(match code[cursor - 1] {
                        LocalBinOpInt { imm, .. } => Op::Int(r + 1, imm),
                        LocalBinOpLocal { right, .. } => Op::Local(r + 1, right),
                        _ => unreachable!(),
                    });
                    ops.push(Op::Binary(r, r + 1, op));
                    depth += 1;
                }
                BinOpInt { op, .. } | BinOpLocal { op, .. } | BinOpConst { op, .. } => {
                    ops.push(match code[cursor - 1] {
                        BinOpInt { imm, .. } => Op::Int(r, imm),
                        BinOpLocal { local, .. } => Op::Local(r, local),
                        BinOpConst { index, .. } => Op::Constant(r, index),
                        _ => unreachable!(),
                    });
                    ops.push(Op::Binary(r.checked_sub(1)?, r, op));
                }
                _ => {
                    let kind = bin_kind(&op)?;
                    ops.push(Op::Binary(r.checked_sub(2)?, r - 1, kind));
                    depth -= 1;
                }
            }
            if depth >= WIDTH
                || calls
                    .last()
                    .is_some_and(|(base, _, _)| depth < *base as usize)
            {
                return None;
            }
        }
        None
    }

    fn execute(&self, ctx: &mut Context, f: &Frame) -> Option<()> {
        let [.., Value::Object(receiver), Value::Object(method)] = f.stack.as_slice() else {
            return None;
        };
        if !matches!(&method.borrow().data,ObjectData::Function(FunctionData::Native{func,..})
            if *func as usize == ta_set as *const () as usize)
        {
            return None;
        }
        if ElementType::from_class(receiver.borrow().class) != Some(ElementType::Float32) {
            return None;
        }
        self.write(ctx, receiver, &Source::Frame(f), self.skip as u64)
    }

    fn write(
        &self,
        ctx: &mut Context,
        receiver: &Gc<JsObject>,
        source: &Source<'_>,
        cost: u64,
    ) -> Option<()> {
        let mut regs = [0.0_f64; WIDTH];
        let mut lanes = [0f32; LANES];
        let mut last_math = None;
        for op in &self.ops {
            match *op {
                Op::Scalar(d, i) => {
                    let Source::Row { scalars, .. } = source else {
                        return None;
                    };
                    regs[d as usize] = scalars[i as usize]
                }
                Op::Builtin(d, magic) => {
                    regs[d as usize] = number::unary_numeric(regs[d as usize], magic)
                }
                Op::Constant(d, k) => {
                    let Source::Frame(f) = source else {
                        return None;
                    };
                    regs[d as usize] = f.func.constants.get(k as usize)?.as_f64()?
                }
                Op::Int(d, i) => regs[d as usize] = i as f64,
                Op::Local(d, i) => {
                    regs[d as usize] = match source {
                        Source::Frame(f) => f.locals.get(i as usize)?.as_f64()?,
                        Source::Row { locals, .. } => (*locals.get(i as usize)?)?,
                    }
                }
                Op::Boxed(d, i) => {
                    let Source::Frame(f) = source else {
                        return None;
                    };
                    regs[d as usize] = f.boxes.get(i as usize)?.borrow().value.as_f64()?
                }
                Op::Capture(d, i) => {
                    let Source::Frame(f) = source else {
                        return None;
                    };
                    regs[d as usize] = f
                        .closure
                        .upvalues
                        .get(i as usize)?
                        .borrow()
                        .value
                        .as_f64()?
                }
                Op::Store(i, d) => lanes[i as usize] = regs[d as usize] as f32,
                Op::Negate(d) => regs[d as usize] = -regs[d as usize],
                Op::Binary(a, b, op) => {
                    let (x, y) = (regs[a as usize], regs[b as usize]);
                    regs[a as usize] = match op {
                        BinKind::Add => x + y,
                        BinKind::Sub => x - y,
                        BinKind::Mul => x * y,
                        BinKind::Div => x / y,
                        BinKind::Mod => x % y,
                        BinKind::Pow if y == 2. => x * x,
                        BinKind::Pow => crate::ops::js_pow(x, y),
                        _ => return None,
                    };
                }
                Op::Unary(d, global, method) => {
                    let magic = match last_math {
                        Some((g, m, id)) if g == global && m == method => id,
                        _ => {
                            let Source::Frame(f) = source else {
                                return None;
                            };
                            let id = intrinsic(ctx, &f.func, global, method)?;
                            last_math = Some((global, method, id));
                            id
                        }
                    };
                    regs[d as usize] = number::unary_numeric(regs[d as usize], magic);
                }
            }
        }
        let offset = self.offset.map_or(0., |i| regs[i]);
        if !offset.is_finite() || offset < 0. || offset > u32::MAX as f64 {
            return None;
        }
        let offset = offset as usize;
        let target = receiver.borrow();
        let ObjectData::View(view) = &target.data else {
            return None;
        };
        let mut store = view.buffer.try_borrow_mut().ok()?;
        let ObjectData::Buffer(buf) = &mut store.data else {
            return None;
        };
        if buf.shared
            || buf.detached
            || buf.immutable
            || offset.checked_add(self.count)? > Context::view_len(view, buf, ElementType::Float32)
        {
            return None;
        }
        let start = view.byte_offset + offset * 4;
        let dst = buf.bytes.get_mut(start..start + 4 * self.count)?;
        if !ctx.tick_precharged(cost) {
            return None;
        }
        for (out, v) in dst.chunks_exact_mut(4).zip(lanes) {
            out.copy_from_slice(&v.to_le_bytes());
        }
        Some(())
    }
}

// No accessors or exotic receivers. Revalidate once per distinct method in
// the block. No user code or interrupt can run between reads of the binding.
pub(super) fn intrinsic(
    ctx: &Context,
    f: &FunctionBytecode,
    global: u32,
    method: u32,
) -> Option<i32> {
    let (func, magic) = numeric_binding(ctx, f, global, method)?;
    (func as usize == number::unary as *const () as usize).then_some(magic)
}

pub(super) fn numeric_binding(
    ctx: &Context,
    f: &FunctionBytecode,
    global: u32,
    method: u32,
) -> Option<(crate::object::NativeFn, i32)> {
    let key @ PropKey::Str(name) = f.key_at(global)? else {
        return None;
    };
    if ctx.get_global_lexical(name).is_some() {
        return None;
    }
    let root = ctx.global_ref();
    let b = root.borrow();
    let Value::Object(ns) = b.own_value(key, &ctx.names.length)? else {
        return None;
    };
    let ns = ns.borrow();
    let Value::Object(fun) = ns.own_value(f.key_at(method)?, &ctx.names.length)? else {
        return None;
    };
    let fun = fun.borrow();
    match &fun.data {
        ObjectData::Function(FunctionData::Native { func, magic, .. }) => Some((*func, *magic)),
        _ => None,
    }
}

pub(super) fn store(ctx: &mut Context, frame: &mut Frame) -> bool {
    let plans = &frame.func.numeric_stores;
    let Ok(i) = plans.binary_search_by_key(&frame.pc, |p| p.pc) else {
        return false;
    };
    let plan = &plans[i];
    if ctx.enter_call().is_err() {
        return false;
    }
    let ok = plan.execute(ctx, frame).is_some();
    ctx.leave_call();
    if !ok {
        return false;
    }
    count_event!("numeric_store");
    frame.pc += plan.skip;
    frame.stack.truncate(frame.stack.len() - 2);
    frame.push(Value::Undefined);
    true
}

mod program;
pub(crate) use program::Program;

pub(super) mod span;

/// Do not lower unused functions at module load. Only immutable bytecode
/// enters this cache. No references to objects or an execution context.
pub(crate) struct Compiled {
    mode: crate::context::VmMode,
    #[cfg(feature = "std")]
    plan: std::sync::OnceLock<Option<Box<Program>>>,
    #[cfg(not(feature = "std"))]
    plan: Option<Box<Program>>,
}
impl Default for Compiled {
    fn default() -> Self {
        Self::new(&[], crate::context::VmMode::Stack)
    }
}
impl Compiled {
    pub(crate) fn new(_code: &[Instr], mode: crate::context::VmMode) -> Self {
        #[cfg(feature = "std")]
        {
            Self {
                mode,
                plan: Default::default(),
            }
        }
        #[cfg(not(feature = "std"))]
        {
            Self {
                mode,
                plan: Program::lower(_code, mode),
            }
        }
    }
    #[inline]
    pub(crate) fn enabled(&self) -> bool {
        self.mode != crate::context::VmMode::Stack
    }

    #[inline]
    pub(super) fn get(&self, _code: &[Instr]) -> Option<&Program> {
        #[cfg(feature = "std")]
        {
            if self.mode == crate::context::VmMode::Stack {
                return None;
            }
            self.plan
                .get_or_init(|| Program::lower(_code, self.mode))
                .as_deref()
        }
        #[cfg(not(feature = "std"))]
        {
            self.plan.as_deref()
        }
    }
}

mod operands;

pub(crate) fn default_array_species(ctx: &Context, v: &Value) -> bool {
    let Some(ctor) = &ctx.intrinsics.array_constructor else {
        return false;
    };
    let Some(obj) = v.as_object() else {
        return false;
    };
    if obj.borrow().class != ClassId::Array {
        return false;
    }
    super::counting::ordinary_species(ctx, v, ctor)
}
