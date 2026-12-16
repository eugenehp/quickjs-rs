//! Numeric regions between two loop backedges. Only self-contained,
//! guarded plans can enter before the first ordinary iteration. Never
//! carry a guard, borrow or native binding across a poll.
use super::*;
use crate::builtins::number;
use crate::bytecode::bin_kind;

const WIDTH: usize = 64;
type Reg = u8;
mod indexed;
mod inline;
mod reduction;
pub(in crate::vm) use reduction::ordinary_species;
mod scalar;

#[derive(Clone, Copy)]
enum Transfer {
    Copy,
    Load,
    Store,
}
#[derive(Clone, Copy)]
enum Op {
    Transfer(Transfer),
    Neg,
    Math,
    MathPair(Reg),
    Binary(BinKind),
}
#[derive(Clone, Copy)]
struct Compute {
    op: Op,
    dst: Reg,
    x: Reg,
    y: Reg,
}
enum Input {
    Local(u16),
    Constant(u32),
    Imm(i32),
    Capture(u16),
    Boxed(u16),
    Property {
        base: u16,
        path: Vec<u32>,
        otherwise: Option<u16>,
    },
}
struct Method {
    pair: bool,
    global: u32,
    key: u32,
}
pub(crate) struct Loop {
    back: usize,
    header: usize,
    counter: u16,
    bound: Bound,
    loads: Vec<(Reg, Input)>,
    methods: Vec<Method>,
    writes: Vec<(u16, Reg)>,
    body: Vec<Compute>,
    index: Reg,
    calls: Vec<inline::Site>,
    functions: u64,
    used: Reg,
    indexed: Option<indexed::Access>,
}
/// Normalize the compact and expanded forms without changing PCs.
/// The backedge can be reached with either representation of the step.
struct RangeLoop {
    counter: u16,
    limit: Instr,
    start: usize,
    end: usize,
}

impl RangeLoop {
    fn parse(code: &[Instr], header: usize, back: usize) -> Option<Self> {
        use Instr::*;
        let window = code.get(header..back)?;
        let (counter, limit, target, start) = match window {
            [BranchCmpLocals {
                op: CmpOp::Lt,
                on_true: false,
                a,
                b,
                target,
            }, ..] => (*a, GetLocal(*b), *target, header + 1),
            [GetLocalChecked(i) | GetLocal(i), bound, BranchCmp {
                op: CmpOp::Lt,
                on_true: false,
                target,
            }, ..] => (*i, *bound, *target, header + 3),
            _ => return None,
        };
        if target as usize != back + 1 {
            return None;
        }
        let end = match window {
            [.., StepLocal { local, up: true }] if *local == counter => back - 1,
            [.., GetLocalChecked(x) | GetLocal(x), ToNumeric, Step(true), SetLocal(y)]
                if *x == counter && *y == counter =>
            {
                back - 4
            }
            _ => return None,
        };
        (start < end).then_some(Self {
            counter,
            limit,
            start,
            end,
        })
    }
}

enum Bound {
    Local(u16),
    Imm(i32),
}

struct Builder {
    next: Reg,
    locals: Vec<(u16, Reg)>,
    stack: Vec<Reg>,
    plan: Loop,
}
impl Builder {
    fn alloc(&mut self) -> Option<Reg> {
        let r = self.next;
        if r as usize >= WIDTH {
            return None;
        }
        self.next += 1;
        Some(r)
    }
    fn input(&mut self, input: Input) -> Option<Reg> {
        let r = self.alloc()?;
        self.plan.loads.push((r, input));
        Some(r)
    }
    fn local(&mut self, i: u16) -> Option<Reg> {
        if let Some(&(_, r)) = self.locals.iter().find(|(slot, _)| *slot == i) {
            return Some(r);
        }
        let r = self.input(Input::Local(i))?;
        self.locals.push((i, r));
        Some(r)
    }
    fn compute(&mut self, op: Op, x: Reg, y: Reg) -> Option<Reg> {
        let dst = self.alloc()?;
        self.plan.body.push(Compute { op, dst, x, y });
        Some(dst)
    }
    fn finish_assignment(&mut self, slot: u16) -> Option<()> {
        let r = self.stack.pop()?;
        if !self.stack.is_empty()
            || slot == self.plan.counter
            || matches!(self.plan.bound,Bound::Local(i) if slot==i)
        {
            return None;
        }
        // The first iteration has already run. Requiring numeric state
        // here also rules out TDZ, missing arguments and captured slots.
        let target = self.local(slot)?;
        if let Some(last) =
            self.plan.body.last_mut().filter(|op| {
                op.dst == r && r != target && !self.locals.iter().any(|&(_, t)| t == r)
            })
        {
            last.dst = target;
        } else if target != r {
            self.plan.body.push(Compute {
                op: Op::Transfer(Transfer::Copy),
                dst: target,
                x: r,
                y: r,
            });
        }
        if !self.plan.writes.iter().any(|&(i, _)| i == slot) {
            self.plan.writes.push((slot, target));
        }
        Some(())
    }
    fn property(&mut self, slot: u16, path: Vec<u32>, otherwise: Option<u16>) -> Option<Reg> {
        self.input(Input::Property {
            base: slot,
            path,
            otherwise,
        })
    }
    fn build(mut self, code: &[Instr], start: usize, end: usize) -> Option<Loop> {
        use Instr::*;
        let mut methods = Vec::new();
        let mut pc = start;
        self.plan.index = self.local(self.plan.counter)?;
        while pc < end {
            let op = code[pc];
            pc += 1;
            let r = match op {
                GetLocal(i) | GetLocalChecked(i) if matches!(code.get(pc), Some(GetProp(_))) => {
                    let mut path = Vec::new();
                    while let Some(GetProp(k)) = code.get(pc) {
                        path.push(*k);
                        pc += 1
                    }
                    let otherwise = if let [JumpIfNotNullishKeep(t), GetLocal(j) | GetLocalChecked(j), ..] =
                        code.get(pc..)?
                    {
                        if *t as usize != pc + 2 {
                            return None;
                        }
                        pc += 2;
                        Some(*j)
                    } else {
                        None
                    };
                    self.property(i, path, otherwise)?
                }
                GetLocalProp {
                    local,
                    key,
                    keep: false,
                } => self.property(local, vec![key], None)?,
                GetLocal(i) | GetLocalChecked(i) => self.local(i)?,
                GetUpvalue(i) | GetUpvalueChecked(i) => self.input(Input::Capture(i))?,
                GetBox(i) | GetBoxChecked(i) => self.input(Input::Boxed(i))?,
                Int(n) => self.input(Input::Imm(n))?,
                Const(i) => self.input(Input::Constant(i))?,
                InitLocal(i) | SetLocal(i) => {
                    self.finish_assignment(i)?;
                    continue;
                }
                Neg => {
                    let x = self.stack.pop()?;
                    self.compute(Op::Neg, x, x)?
                }
                GetGlobal(global) => {
                    let [Dup, GetProp(key), ..] = code.get(pc..)? else {
                        return None;
                    };
                    pc += 2;
                    methods.push((self.stack.len(), global, *key));
                    continue;
                }
                GetPropDyn => {
                    let key = self.stack.pop()?;
                    let base = self.stack.pop()?;
                    self.bind_index(base, key)?;
                    self.compute(Op::Transfer(Transfer::Load), key, key)?
                }
                SetPropDyn => {
                    let value = self.stack.pop()?;
                    let key = self.stack.pop()?;
                    let base = self.stack.pop()?;
                    self.bind_index(base, key)?;
                    self.compute(Op::Transfer(Transfer::Store), key, value)?;
                    continue;
                }
                Call(argc) if argc <= 8 => {
                    let args = self
                        .stack
                        .split_off(self.stack.len().checked_sub(argc as usize)?);
                    let callee = self.stack.pop()?;
                    if !self.plan.loads.iter().any(|(r, load)| {
                        *r == callee
                            && matches!(load, Input::Local(_) | Input::Capture(_) | Input::Boxed(_))
                    }) {
                        return None;
                    }
                    self.plan.functions |= 1u64 << callee;
                    self.plan.calls.push(inline::Site {
                        at: self.plan.body.len(),
                        callee,
                        args,
                    });
                    // Gets replaced at entry with checked numeric instructions.
                    self.compute(Op::Transfer(Transfer::Copy), callee, callee)?
                }
                CallMethod(1 | 2) => {
                    let pair = matches!(op, CallMethod(2));
                    let right = if pair { self.stack.pop()? } else { 0 };
                    let x = self.stack.pop()?;
                    let (depth, global, key) = methods.pop()?;
                    if depth != self.stack.len() || self.plan.methods.len() >= WIDTH {
                        return None;
                    }
                    let idx = self.plan.methods.len() as Reg;
                    self.plan.methods.push(Method { global, key, pair });
                    if pair {
                        self.compute(Op::MathPair(idx), x, right)?
                    } else {
                        self.compute(Op::Math, x, idx)?
                    }
                }
                _ => {
                    let (kind, x, y) = match op {
                        LocalBinOpLocal { op, left, right } => {
                            (op, self.local(left)?, self.local(right)?)
                        }
                        LocalBinOpInt { op, left, imm } => {
                            (op, self.local(left)?, self.input(Input::Imm(imm))?)
                        }
                        BinOpLocal { op, local } => (op, self.stack.pop()?, self.local(local)?),
                        BinOpInt { op, imm } => {
                            (op, self.stack.pop()?, self.input(Input::Imm(imm))?)
                        }
                        BinOpConst { op, index } => {
                            (op, self.stack.pop()?, self.input(Input::Constant(index))?)
                        }
                        _ => {
                            let y = self.stack.pop()?;
                            (bin_kind(&op)?, self.stack.pop()?, y)
                        }
                    };
                    self.compute(Op::Binary(kind), x, y)?
                }
            };
            self.stack.push(r)
        }
        if pc != end || !methods.is_empty() || !self.stack.is_empty() {
            return None;
        }
        for (_, input) in &self.plan.loads {
            if let Input::Property {
                base, otherwise, ..
            } = input
            {
                let changes =
                    |i| i == self.plan.counter || self.plan.writes.iter().any(|&(j, _)| i == j);
                if changes(*base) || otherwise.is_some_and(changes) {
                    return None;
                }
            }
        }
        if let Some(access) = &self.plan.indexed {
            // The backing object must never double as a scalar. Anything
            // requiring a call or rebinding stays in normal dispatch.
            let base = access.base;
            if base == self.plan.index
                || !self.plan.calls.is_empty()
                || self.plan.body.iter().any(|op| {
                    op.dst == base || op.x == base || (!matches!(op.op, Op::Math) && op.y == base)
                })
                || self.plan.writes.iter().any(|&(_, r)| r == base)
            {
                return None;
            }
        }
        self.plan.used = self.next;
        if !self.plan.calls.is_empty() && !inline::independent(&self.plan) {
            return None;
        }
        Some(self.plan)
    }
}

impl Loop {
    pub(crate) fn lower(code: &[Instr]) -> Vec<Self> {
        let mut plans = Vec::new();
        for (back, ins) in code.iter().enumerate() {
            let Instr::Jump(start) = ins else { continue };
            let header = *start as usize;
            if header >= back || !(3..=112).contains(&(back - header)) {
                continue;
            }
            if let Some(p) = Self::compile(code, header, back) {
                plans.push(p)
            }
        }
        plans
    }
    fn compile(code: &[Instr], header: usize, back: usize) -> Option<Self> {
        use Instr::*;
        let RangeLoop {
            counter,
            limit,
            start,
            end,
        } = RangeLoop::parse(code, header, back)?;
        let bound = match limit {
            GetLocal(i) | GetLocalChecked(i) if i != counter => Bound::Local(i),
            Int(n) => Bound::Imm(n),
            _ => return None,
        };
        let plan = Self {
            header,
            back,
            counter,
            bound,
            index: 0,
            calls: Vec::new(),
            functions: 0,
            used: 0,
            indexed: None,
            body: Vec::new(),
            loads: Vec::new(),
            methods: Vec::new(),
            writes: Vec::new(),
        };
        Builder {
            plan,
            next: 0,
            locals: Vec::new(),
            stack: Vec::new(),
        }
        .build(code, start, end)
    }

    fn range(&self, f: &Frame) -> Option<(i32, u64)> {
        let local = |i: u16| f.locals.get(i as usize);
        let Value::Int(first) = *local(self.counter)? else {
            return None;
        };
        let limit = match self.bound {
            Bound::Imm(n) => n,
            Bound::Local(i) => {
                let Value::Int(n) = *local(i)? else {
                    return None;
                };
                n
            }
        };
        let remaining = i64::from(limit) - i64::from(first);
        (remaining >= 3).then_some((first, remaining as u64))
    }
    fn execute(&self, ctx: &mut Context, f: &Frame, first: i32, remaining: u64) -> Option<Output> {
        let local = |i: u16| f.locals.get(i as usize);
        let mut regs = [0.; WIDTH];
        let mut cost = (self.back + 1 - self.header) as u64;
        for (slot, read) in &self.loads {
            if self.functions & (1u64 << slot) != 0
                || self.indexed.as_ref().is_some_and(|a| a.base == *slot)
            {
                continue;
            }
            regs[*slot as usize] = match read {
                Input::Local(i) => local(*i)?.as_f64()?,
                Input::Constant(i) => f.func.constants.get(*i as usize)?.as_f64()?,
                Input::Imm(n) => *n as f64,
                Input::Capture(i) => f
                    .closure
                    .upvalues
                    .get(*i as usize)?
                    .borrow()
                    .value
                    .as_f64()?,
                Input::Boxed(i) => f.boxes.get(*i as usize)?.borrow().value.as_f64()?,
                Input::Property {
                    base,
                    path,
                    otherwise,
                } => {
                    let mut v = local(*base)?.clone();
                    for &key in path {
                        let Value::Object(obj) = v else { return None };
                        let b = obj.borrow();
                        if b.class != ClassId::Object || !matches!(b.data, ObjectData::None) {
                            return None;
                        }
                        v = b.lookup_cached(
                            f.func.key_at(key)?,
                            &ctx.names.length,
                            &mut [(0, usize::MAX); 2],
                            &mut ctx.layout_slots,
                        )?;
                    }
                    if v.is_nullish() {
                        local((*otherwise)?)?.as_f64()?
                    } else {
                        if otherwise.is_some() {
                            cost -= 1
                        }
                        v.as_f64()?
                    }
                }
            };
        }
        let expanded;
        let body = if self.calls.is_empty() {
            self.body.as_slice()
        } else {
            expanded = inline::expand(self, f, &mut regs, &mut cost)?;
            expanded.as_slice()
        };
        let mut unary = [0; WIDTH];
        for (id, m) in self.methods.iter().enumerate() {
            unary[id] = if m.pair {
                let (func, tag) = registers::numeric_binding(ctx, &f.func, m.global, m.key)?;
                number::binary_intrinsic(func, tag)?
            } else {
                registers::intrinsic(ctx, &f.func, m.global, m.key)?
            };
        }
        let n = ctx.available_steps(cost).min(remaining).min(2048);
        if n < 3 {
            return None;
        }
        if !self.methods.is_empty() || !self.calls.is_empty() {
            ctx.enter_call().ok()?;
            ctx.leave_call();
        }
        let end = first + n as i32;
        if let Some(access) = &self.indexed {
            let mut batch = indexed::Batch {
                body,
                regs: &mut regs,
                unary: &unary,
                range: first..end,
                counter: self.index,
                charge: n * cost,
            };
            batch.indexed(ctx, f, access)?;
            count_event!("indexed_loop");
        } else {
            if !ctx.tick_precharged(n * cost) {
                return None;
            }

            execute_scalar(body, &mut regs, &unary, self.index, first..end);
        }
        count_event!("numeric_loop");
        Some(Output { end, regs })
    }
}

impl Compute {
    #[inline(always)]
    fn add(self, regs: &mut [f64; WIDTH]) {
        regs[self.dst as usize & 63] = regs[self.x as usize & 63] + regs[self.y as usize & 63];
    }

    #[inline(always)]
    fn apply(self, regs: &mut [f64; WIDTH], unary: &[i32; WIDTH]) {
        let x = regs[self.x as usize & 63];
        regs[self.dst as usize & 63] = match self.op {
            // An indexed plan takes care of all loads and stores separately.
            Op::Transfer(_) => x,
            Op::Neg => -x,
            Op::MathPair(id) => {
                number::binary_numeric(x, regs[self.y as usize & 63], unary[id as usize])
            }
            Op::Math => number::unary_numeric(x, unary[self.y as usize & 63]),
            Op::Binary(kind) => binary(kind, x, regs[self.y as usize & 63]),
        };
    }
}

/// Hoist dispatch for scalar accumulations out of the iteration. Operands can
/// alias, so keep the exact order of reads, writes and floating-point rounding.
/// The caller has already guarded all inputs and charged this range.
fn execute_scalar(
    body: &[Compute],
    regs: &mut [f64; WIDTH],
    unary: &[i32; WIDTH],
    index: Reg,
    range: core::ops::Range<i32>,
) {
    let idx = index as usize & 63;
    // A single pure move has no loop-carried dependency. The tile
    // was charged in full, including the counter updates, by execute.
    if let [op] = body {
        if matches!(op.op, Op::Transfer(Transfer::Copy)) {
            regs[idx] = f64::from(range.end - 1);
            op.apply(regs, unary);
            count_event!("last_copy");
            return;
        }
    }
    if body.len() >= 3 && scalar::index_series(body, regs, unary, index, range.clone()) {
        return;
    }
    if scalar::accumulate(body, regs, unary, index, range.clone()) {
        return;
    }
    if body.len() >= 3 && ordered_sum(body, regs, unary, index, range.clone()) {
        return;
    }
    let add = |op: &Compute| matches!(op.op, Op::Binary(BinKind::Add));
    match body {
        [step] => {
            for i in range {
                regs[idx] = i as f64;
                step.apply(regs, unary);
            }
        }
        [op, sum] if add(sum) => {
            for i in range {
                regs[idx] = i as f64;
                op.apply(regs, unary);
                sum.add(regs);
            }
        }
        [step, op, sum] if add(step) && add(sum) => {
            for i in range {
                regs[idx] = i as f64;
                step.add(regs);
                op.apply(regs, unary);
                sum.add(regs);
            }
        }
        [step, middle @ .., sum] if add(step) && add(sum) => {
            for i in range {
                regs[idx] = i as f64;
                step.add(regs);
                for op in middle {
                    op.apply(regs, unary);
                }
                sum.add(regs);
            }
        }
        [prefix @ .., sum] if add(sum) => {
            for i in range {
                regs[idx] = i as f64;
                for op in prefix {
                    op.apply(regs, unary);
                }
                sum.add(regs);
            }
        }
        _ => {
            for i in range {
                regs[idx] = i as f64;
                for op in body {
                    op.apply(regs, unary);
                }
            }
        }
    }
}

/// A masked counter can feed a periodic signal. Only fold independent
/// scalar expressions, never a running dependency or a view read. Replay
/// every addition in order; materialize the final locals on the last step.
fn ordered_sum(
    body: &[Compute],
    regs: &mut [f64; WIDTH],
    unary: &[i32; WIDTH],
    index: Reg,
    range: core::ops::Range<i32>,
) -> bool {
    let Some((sum, prefix)) = body.split_last() else {
        return false;
    };
    if !matches!(sum.op, Op::Binary(BinKind::Add))
        || sum.dst != sum.x
        || sum.x == sum.y
        || range.len() < 32
    {
        return false;
    }
    let bit = |r: Reg| 1u64 << r;
    let assigned = body.iter().fold(0, |m, op| m | bit(op.dst));
    let mut pending = assigned;
    let mut period = 1;
    let mut periodic = true;
    for op in prefix {
        let pair = matches!(op.op, Op::Binary(_) | Op::MathPair(_));
        if op.dst == sum.x
            || op.dst == index
            || pending & bit(op.x) != 0
            || (pair && pending & bit(op.y) != 0)
        {
            return false;
        }
        if pair && op.y == index {
            periodic = false
        }
        if op.x == index {
            let masked = matches!(op.op, Op::Binary(BinKind::BitAnd)) && assigned & bit(op.y) == 0;
            let mask = if masked { int(regs[op.y as usize]) } else { -1 };
            if (0..512).contains(&mask) {
                period = period.max((mask as usize + 1).next_power_of_two());
            } else {
                periodic = false
            }
        }
        pending &= !bit(op.dst);
    }
    if sum.y == index || pending & bit(sum.y) != 0 {
        return false;
    }
    if !periodic || period + 8 >= range.len() {
        // Independent expressions still permit lane-wise dispatch without
        // reusing a single result. Reserve a real final iteration so every
        // writable local is materialized, even at an interrupt boundary.
        let mut first = range.start;
        let mut acc = regs[sum.x as usize];
        let mut terms = [0.; 512];
        while range.end - first > 16 {
            let n = ((range.end - first - 1) as usize).min(terms.len()) & !15;
            if !columns(unary, prefix, regs, index, first, sum.y, &mut terms[..n]) {
                return false;
            }
            for &term in &terms[..n] {
                acc += term;
            }
            first += n as i32;
        }
        for i in first..range.end {
            regs[index as usize] = i as f64;
            for op in prefix {
                op.apply(regs, unary)
            }
            acc += regs[sum.y as usize];
        }
        regs[sum.dst as usize] = acc;
        count_event!("column_sum");
        return true;
    }
    // A charged interval may hold a single period plus a suffix.
    // Replay that suffix too, but never across a host interrupt.
    count_event!("periodic_signal");
    let mut terms = [0.; 512];
    let last = range.len() - 1;
    let mut acc = regs[sum.x as usize];
    if columns(
        unary,
        prefix,
        regs,
        index,
        range.start,
        sum.y,
        &mut terms[..period],
    ) {
        for &v in &terms[..period] {
            acc += v
        }
    } else {
        for (i, slot) in terms[..period].iter_mut().enumerate() {
            regs[index as usize] = (range.start + i as i32) as f64;
            for op in prefix {
                op.apply(regs, unary)
            }
            *slot = regs[sum.y as usize];
            acc += *slot;
        }
    }
    for i in period..last {
        acc += terms[i & (period - 1)];
    }
    regs[index as usize] = (range.end - 1) as f64;
    for op in prefix {
        op.apply(regs, unary)
    }
    regs[sum.dst as usize] = acc + regs[sum.y as usize];
    true
}

struct Output {
    end: i32,
    regs: [f64; WIDTH],
}

#[inline]
fn int(n: f64) -> i32 {
    if n >= i32::MIN as f64 && n <= i32::MAX as f64 {
        n as i32
    } else {
        crate::ops::f64_to_int32(n)
    }
}
#[inline(always)]
pub(super) fn binary(op: BinKind, x: f64, y: f64) -> f64 {
    match op {
        BinKind::Add => x + y,
        BinKind::Sub => x - y,
        BinKind::Mul => x * y,
        BinKind::Div => x / y,
        BinKind::Mod => x % y,
        BinKind::Pow if y == 2. => x * x,
        BinKind::Pow => crate::ops::js_pow(x, y),
        BinKind::BitAnd => (int(x) & int(y)) as f64,
        BinKind::BitOr => (int(x) | int(y)) as f64,
        BinKind::BitXor => (int(x) ^ int(y)) as f64,
        BinKind::Shl => int(x).wrapping_shl(int(y) as u32) as f64,
        BinKind::Shr => int(x).wrapping_shr(int(y) as u32) as f64,
        BinKind::UShr => (int(x) as u32).wrapping_shr(int(y) as u32) as f64,
    }
}

// Leave the PC at the loop header, so the final failed condition, any
// partially funded iteration and every exception go through normal dispatch.
pub(super) fn resume(ctx: &mut Context, f: &mut Frame, back: usize) {
    if f.rejected_loop as usize == back || f.func.has_direct_eval || f.eval_vars.is_some() {
        return;
    }
    if !f.func.register_code.enabled()
        && (matches!(f.func.code.get(f.pc), Some(Instr::BranchCmpLocals { .. }))
            || matches!(
                f.func.code.get(back.wrapping_sub(1)),
                Some(Instr::StepLocal { .. })
            ))
    {
        f.rejected_loop = back as u32;
        return;
    }
    let plans = &f.func.number_loops;
    let Ok(index) = plans.binary_search_by_key(&back, |p| p.back) else {
        if (matches!(f.func.code.get(f.pc+2), Some(Instr::BranchCmp{op:CmpOp::Lt, on_true:false, target}) if *target as usize == back+1)
            || matches!(f.func.code.get(f.pc), Some(Instr::BranchCmpLocals{op:CmpOp::Lt, on_true:false, target,..}) if *target as usize==back+1))
            && f.with_scopes.is_empty()
            && f.closure.with_scopes.is_empty()
        {
            reduction::resume(ctx, f, back);
        }
        return;
    };
    let plan = &plans[index];
    if plan.header != f.pc || !f.with_scopes.is_empty() || !f.closure.with_scopes.is_empty() {
        return;
    }
    let Some((first, remaining)) = plan.range(f) else {
        return;
    };
    if let Some(out) = plan.execute(ctx, f, first, remaining) {
        for &(local, r) in &plan.writes {
            f.locals[local as usize] = Value::number(out.regs[r as usize]);
        }
        f.locals[plan.counter as usize] = Value::Int(out.end);
    } else {
        // Do not disable an eligible region merely because a poll is due.
        // A leaf has at most 24 instructions, argument binds cost two.
        let max_cost = (back + 1 - plan.header + 48 * plan.calls.len()) as u64;
        if ctx.available_steps(max_cost) >= 3 && !reduction::resume(ctx, f, back) {
            count_event!("loop_fallback");
            f.rejected_loop = back as u32;
        }
    }
}

// Prefixes here have no loop-carried dependencies. Dispatch the operator
// once for a tile of consecutive indexes, but add to the running sum in
// the original order. Do not contract a multiply followed by an add.
#[inline(never)]
fn columns(
    unary: &[i32; WIDTH],
    prefix: &[Compute],
    regs: &[f64; WIDTH],
    index: Reg,
    first: i32,
    out: Reg,
    terms: &mut [f64],
) -> bool {
    use BinKind::*;
    const SIZE: usize = 16;
    if terms.len() < SIZE
        || terms.len() % SIZE != 0
        || !prefix.iter().all(|item| {
            matches!(
                item.op,
                Op::Binary(Add | Sub | Mul | Div | BitAnd)
                    | Op::Math
                    | Op::MathPair(_)
                    | Op::Neg
                    | Op::Transfer(Transfer::Copy)
            )
        })
    {
        return false;
    }
    let mut lanes = [[0.; SIZE]; WIDTH];
    for (to, &n) in lanes.iter_mut().zip(regs) {
        to.fill(n)
    }
    for (tile, values) in terms.chunks_exact_mut(SIZE).enumerate() {
        let origin = first + (tile * SIZE) as i32;
        for (k, x) in lanes[index as usize].iter_mut().enumerate() {
            *x = (origin + k as i32) as f64;
        }
        for item in prefix {
            let x = lanes[item.x as usize & 63];
            let y = lanes[item.y as usize & 63];
            let dst = &mut lanes[item.dst as usize & 63];
            macro_rules! vector {
                ($e:expr) => {
                    for k in 0..SIZE {
                        dst[k] = ($e)(x[k], y[k])
                    }
                };
            }
            match item.op {
                Op::Binary(Add) => vector!(|a, b| a + b),
                Op::Binary(Sub) => vector!(|a, b| a - b),
                Op::Binary(Mul) => vector!(|a, b| a * b),
                Op::Binary(Div) => vector!(|a, b| a / b),
                Op::Binary(BitAnd) => vector!(|a, b| (int(a) & int(b)) as f64),
                Op::MathPair(id) => {
                    let kind = unary[id as usize];
                    vector!(|a, b| number::binary_numeric(a, b, kind));
                }
                Op::Math => number::unary_lanes(&x, dst, unary[item.y as usize & 63]),
                Op::Neg => vector!(|a: f64, _| -a),
                Op::Transfer(Transfer::Copy) => *dst = x,
                _ => unreachable!(),
            }
        }
        values.copy_from_slice(&lanes[out as usize]);
    }
    true
}

/// Non-escaping records, views and temporary shadow properties can
/// be validated before the first allocation. All other loops still
/// enter at a backedge with a completed ordinary iteration.
#[inline(never)]
pub(super) fn enter(ctx: &mut Context, f: &mut Frame) {
    use Instr::*;
    let h = f.pc;
    let code = &f.func.code;
    let Some(BranchCmp {
        op: CmpOp::Lt,
        on_true: false,
        target,
    }) = code.get(h + 2)
    else {
        return;
    };
    let Some(back) = (*target as usize).checked_sub(1) else {
        return;
    };
    if back < h + 9
        || !matches!(code.get(back - 1), Some(SetLocal(_)))
        || !matches!(code.get(back),Some(Jump(t)) if *t as usize==h)
        || f.func.has_direct_eval
        || f.eval_vars.is_some()
        || !f.with_scopes.is_empty()
        || !f.closure.with_scopes.is_empty()
    {
        return;
    }
    // The literal plan checks all own descriptors before charging ticks.
    // Keep a real final iteration so observable locals are materialized.
    if matches!(
        &code[h + 3..back - 4],
        [
            NewObject | ObjectLiteral(_),
            GetLocal(_) | GetLocalChecked(_),
            ObjectSpread,
            ..
        ]
    ) {
        reduction::enter(ctx, f, back);
        return;
    }
    // These guarded plans use only the validated current inputs.
    // Attempt them before the warm-up iteration, keeping the existing
    // branch and the ordinary bytecode as the fallback.
    let body = &code[h + 3..back - 4];
    if matches!(
        body,
        [
            _,
            _,
            Dup,
            GetProp(_),
            _,
            BinOpInt {
                op: BinKind::BitAnd,
                ..
            },
            CallMethod(1),
            Add,
            SetLocal(_)
        ] | [
            _,
            _,
            Dup,
            GetProp(_),
            _,
            BinOpInt {
                op: BinKind::BitAnd,
                ..
            },
            Int(_),
            CallMethod(2),
            GetProp(_),
            Add,
            SetLocal(_)
        ] | [
            _,
            _,
            _,
            BinOpInt {
                op: BinKind::BitAnd,
                ..
            },
            GetPropDyn,
            GetProp(_),
            Add,
            SetLocal(_)
        ] | [_, _, SetProp(_), _, _, GetProp(_), Add, SetLocal(_)]
            | [
                NewObject | ObjectLiteral(_),
                _,
                DefineField(_),
                ..,
                Add,
                SetLocal(_)
            ]
            | [
                _,
                BinOpInt {
                    op: BinKind::BitAnd,
                    ..
                },
                InitLocal(_),
                ..,
                SetPropDyn,
                _,
                _,
                _,
                GetPropDyn,
                Add,
                SetLocal(_)
            ]
    ) {
        reduction::enter(ctx, f, back);
        return;
    }
    // Pure inherited reads (including verified leaf getters) and short
    // circuits have no warm-up state. The reduction planner validates
    // every reachable branch, its charge and all descriptors, or declines.
    if matches!(
        &code[h + 3..back - 4],
        [_, _, GetProp(_), Add, SetLocal(_)]
            | [
                _,
                Const(_),
                _,
                ToJsString,
                Add,
                GetProp(_),
                Add,
                SetLocal(_)
            ]
            | [
                _,
                _,
                BinOpInt { .. },
                JumpIfTrueKeep(_) | JumpIfFalseKeep(_),
                _,
                Add,
                SetLocal(_)
            ]
    ) {
        reduction::enter(ctx, f, back);
        return;
    }
    // Enter a plain numeric loop at the header, without the warm-up
    // iteration required to prove object shape or method identity.
    if let Ok(i) = f.func.number_loops.binary_search_by_key(&back, |p| p.back) {
        let plan = &f.func.number_loops[i];
        if plan.header == h
            && plan.indexed.is_none()
            && plan.calls.is_empty()
            && plan
                .loads
                .iter()
                .all(|(_, v)| matches!(v, Input::Local(_) | Input::Constant(_) | Input::Imm(_)))
            && plan.body.iter().all(|op| {
                matches!(
                    op.op,
                    Op::Binary(_)
                        | Op::Neg
                        | Op::Transfer(Transfer::Copy)
                        | Op::Math
                        | Op::MathPair(_)
                )
            })
        {
            if let Some((first, remaining)) = plan.range(f) {
                if let Some(out) = plan.execute(ctx, f, first, remaining) {
                    for &(local, reg) in &plan.writes {
                        f.locals[local as usize] = Value::number(out.regs[reg as usize]);
                    }
                    f.locals[plan.counter as usize] = Value::Int(out.end);
                    count_event!("numeric_header");
                }
            }
            return;
        }
    }
    if matches!(
        &code[h + 3..back - 4],
        [
            _,
            _,
            Dup,
            GetProp(_),
            _,
            BinOpInt {
                op: BinKind::BitAnd,
                ..
            },
            CallMethod(1),
            Int(_),
            GetPropDyn,
            Add,
            SetLocal(_)
        ] | [
            _,
            _,
            SetProp(_),
            _,
            _,
            GetProp(_),
            Add,
            SetLocal(_),
            _,
            DeleteProp(_),
            Pop,
            ..
        ]
    ) {
        reduction::enter(ctx, f, back)
    }
}
