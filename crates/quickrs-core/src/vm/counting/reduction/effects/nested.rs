//! Short, nested loops. Only private numeric temporaries may change, with
//! ordered additions to the result. Decode the reachable branches for one
//! full index period, then leave a complete ordinary iteration for live-outs.
use super::*;

#[derive(Clone, Copy)]
enum Operand {
    Number(f64),
    Array(u16),
    Total,
    Increment(f64),
}
// The symbolic decoder caps the stack at sixteen inputs, plus the
// result of the current instruction. No allocation for rejected plans.
struct Operands {
    items: [Operand; 17],
    used: usize,
}
impl Operands {
    fn pop(&mut self) -> Option<Operand> {
        self.used = self.used.checked_sub(1)?;
        Some(self.items[self.used])
    }
    fn push(&mut self, value: Operand) {
        self.items[self.used] = value;
        self.used += 1;
    }
}
impl core::ops::Deref for Operands {
    type Target = [Operand];
    fn deref(&self) -> &Self::Target {
        &self.items[..self.used]
    }
}
impl Operand {
    fn numeric(self) -> Option<f64> {
        if let Self::Number(n) = self {
            Some(n)
        } else {
            None
        }
    }
}
fn bit(k: u16) -> Option<u64> {
    1u64.checked_shl(k as u32)
}

impl Region<'_> {
    pub(super) fn nested(&self, ctx: &mut Context) -> Option<ResultRow> {
        use Operand::*;
        let start = self.start;
        if !self
            .body
            .iter()
            .enumerate()
            .any(|(i, x)| matches!(x,Jump(k) if (*k as usize)<start+i))
        {
            return None;
        }
        if let Some(r) = self.products(ctx) {
            return Some(r);
        }
        let acc = self.body.windows(2).find_map(|v| match v {
            [Add, SetLocal(k)] => Some(*k),
            _ => None,
        })?;
        if acc == self.index || self.bound == Some(acc) {
            return None;
        }
        let mut total = self.f.locals.get(acc as usize)?.as_f64()?;
        let mut scratch = 0u64;
        let mut period = 1;
        for (pc, op) in self.body.iter().enumerate() {
            match *op {
                InitLocal(k) | SetLocal(k) if k != acc => {
                    if k == self.index || self.bound == Some(k) {
                        return None;
                    }
                    scratch |= bit(k)?;
                }
                GetLocal(k) | GetLocalChecked(k) if k == self.index => {
                    let BinOpInt {
                        op: BinKind::BitAnd,
                        imm: m,
                    } = self.body.get(pc + 1)?
                    else {
                        return None;
                    };
                    if !(0..=127).contains(m) {
                        return None;
                    }
                    period = period.max((*m as usize + 1).next_power_of_two())
                }
                _ => {}
            }
        }
        if self.remaining < period as u64 * 2 + 1 {
            return None;
        }
        let mut short = [0.; 16];
        let mut used = 0;
        let mut extra = Vec::new();
        let mut stack = Operands {
            items: [Operand::Total; 17],
            used: 0,
        };
        let mut slots = [0.; 64];
        let mut cost = 0;
        // Only the final iteration has to materialize the private locals.
        // A non-integral number of periods may end with a verified prefix.
        let cycles = (self.remaining - 1) / period as u64;
        let remainder = (self.remaining - 1) % period as u64;
        let mut prefix = None;
        for i in self.first..self.first + period as i32 {
            let mut pc = 0;
            let mut valid = 0;
            cost += self.control;
            let limit = cost + 512;
            while pc < self.body.len() {
                let op = &self.body[pc];
                if let JumpIfFalseKeep(label) = op {
                    let k = (*label as usize).checked_sub(start)?;
                    if !matches!(self.body.get(k), Some(JumpIfFalse(_))) {
                        return None;
                    }
                }
                pc += 1;
                cost += 1;
                if cost >= limit || stack.len() > 16 || used > 512 {
                    return None;
                }
                let target = |label: u32| {
                    let k = (label as usize).checked_sub(start)?;
                    (k <= self.body.len()).then_some(k)
                };
                let value = match *op {
                    Int(n) => Number(n as f64),
                    GetLocal(k) | GetLocalChecked(k) => {
                        if k == self.index {
                            Number(i as f64)
                        } else if k == acc {
                            Total
                        } else if scratch & bit(k)? != 0 {
                            if valid & bit(k)? == 0 {
                                return None;
                            }
                            Number(slots[k as usize])
                        } else {
                            let v = self.f.locals.get(k as usize)?;
                            if let Some(n) = v.as_f64() {
                                Number(n)
                            } else if v.is_object() {
                                Array(k)
                            } else {
                                return None;
                            }
                        }
                    }
                    GetPropDyn => {
                        let n = stack.pop()?.numeric()?;
                        if !(0.0..=65535.0).contains(&n) || n as usize as f64 != n {
                            return None;
                        }
                        let Array(k) = stack.pop()? else { return None };
                        let obj = self.f.locals[k as usize].as_object()?.try_borrow().ok()?;
                        let a = obj.array()?;
                        if obj.class != ClassId::Array || !a.dense {
                            return None;
                        }
                        Number(a.elements.get(n as usize)?.as_f64()?)
                    }
                    SetLocal(k) if k == acc => {
                        let Increment(v) = stack.pop()? else {
                            return None;
                        };
                        if stack.iter().any(|x| matches!(x, Total | Increment(_))) {
                            return None;
                        }
                        if used < short.len() {
                            short[used] = v;
                        } else {
                            if extra.is_empty() {
                                extra.extend_from_slice(&short);
                            }
                            extra.push(v);
                        }
                        used += 1;
                        continue;
                    }
                    InitLocal(k) | SetLocal(k) if k != acc => {
                        let b = bit(k)?;
                        if matches!(op, SetLocal(_)) && valid & b == 0 {
                            return None;
                        }
                        slots[k as usize] = stack.pop()?.numeric()?;
                        valid |= b;
                        continue;
                    }
                    Jump(t) => {
                        pc = target(t)?;
                        continue;
                    }
                    BranchCmp {
                        op,
                        on_true,
                        target: t,
                    } => {
                        let b = stack.pop()?.numeric()?;
                        let a = stack.pop()?.numeric()?;
                        let test = match op {
                            CmpOp::Lt => a < b,
                            CmpOp::Le => a <= b,
                            CmpOp::Gt => a > b,
                            CmpOp::Ge => a >= b,
                            CmpOp::Eq | CmpOp::StrictEq => a == b,
                            CmpOp::Ne | CmpOp::StrictNe => a != b,
                        };
                        if test == on_true {
                            pc = target(t)?
                        }
                        continue;
                    }
                    JumpIfFalse(t) | JumpIfFalseKeep(t) => {
                        let v = stack.last()?.numeric()?;
                        let take = v == 0. || v.is_nan();
                        if !take || matches!(op, JumpIfFalse(_)) {
                            stack.pop();
                        }
                        if take {
                            pc = target(t)?
                        }
                        continue;
                    }
                    ToNumeric => {
                        stack.last()?.numeric()?;
                        continue;
                    }
                    Dup => *stack.last()?,
                    Step(up) => Number(stack.pop()?.numeric()? + if up { 1. } else { -1. }),
                    BinOpInt { op, imm } => Number(binary(op, stack.pop()?.numeric()?, imm as f64)),
                    Add | Sub | Mul | Div | Lt | Ge => {
                        let b = stack.pop()?.numeric()?;
                        let x = stack.pop()?;
                        if matches!((x, op), (Total, Add)) {
                            Increment(b)
                        } else {
                            let a = x.numeric()?;
                            match op {
                                // Boolean intermediates are consumed only as branch tests.
                                Lt | Ge
                                    if matches!(
                                        self.body.get(pc),
                                        Some(JumpIfFalse(_) | JumpIfFalseKeep(_))
                                    ) =>
                                {
                                    Number(if matches!(op, Lt) {
                                        (a < b) as u8 as f64
                                    } else {
                                        (a >= b) as u8 as f64
                                    })
                                }
                                _ => Number(binary(bin_kind(op)?, a, b)),
                            }
                        }
                    }
                    _ => return None,
                };
                stack.push(value);
            }
            if !stack.is_empty() {
                return None;
            }
            // The last normal iteration must overwrite every local that
            // was skipped. Capture the prefix excluding that iteration.
            if remainder != 0 && (i - self.first) as u64 + 1 == remainder {
                prefix = Some((cost, used));
            } else if (i - self.first) as u64 == remainder && valid != scratch {
                prefix = None;
            }
        }
        let n = ctx.available_steps(cost).min(cycles);
        if n < 2 {
            return None;
        }
        let mut tail = 0;
        let mut more = 0;
        if let Some((ticks, count)) = prefix {
            if n == cycles && ctx.available_steps(cost * n + ticks) != 0 {
                tail = remainder;
                more = count;
                cost = cost * n + ticks;
            } else {
                cost *= n;
            }
        } else {
            cost *= n;
        }
        if !ctx.tick_precharged(cost) {
            return None;
        }
        let terms = if extra.is_empty() {
            &short[..used]
        } else {
            extra.as_slice()
        };
        // All partial sums remain exact integers below 2^53. Preserve
        // signed zero for the empty / all-negative-zero cases.
        if total.abs() <= (1u64 << 51) as f64
            && total as i64 as f64 == total
            && total.to_bits() != (-0f64).to_bits()
            && n.saturating_mul(terms.len() as u64) <= 1 << 20
            && terms.iter().all(|x| *x as i32 as f64 == *x)
        {
            total += terms.iter().sum::<f64>() * n as f64;
        } else {
            for _ in 0..n {
                for v in terms {
                    total += v
                }
            }
        }
        for term in &terms[..more] {
            total += term;
        }
        Some((acc, self.first + (n * period as u64 + tail) as i32, total))
    }

    /// Recognize nested counted dot products by their control-flow edges,
    /// induction variables and strides. Do not reassociate the inner sum.
    fn products(&self, ctx: &mut Context) -> Option<ResultRow> {
        let base = self.start;
        let (row, rows, middle, tail) = counted(self.body, base)?;
        let (col, cols, cell, []) = counted(middle, base + 5)? else {
            return None;
        };
        let [Int(0), InitLocal(tmp), rest @ ..] = cell else {
            return None;
        };
        let (k, depth, product, update) = counted(rest, base + 12)?;
        let [sum, t, Add, SetLocal(acc)] = update else {
            return None;
        };
        if local(t)? != *tmp {
            return None;
        }
        let [input, x, r, BinOpInt {
            op: BinKind::Mul,
            imm: xs,
        }, i, Add, GetPropDyn, y, j, BinOpInt {
            op: BinKind::Mul,
            imm: ys,
        }, c, Add, GetPropDyn, Mul, Add, SetLocal(out)] = product
        else {
            return None;
        };
        if local(input)? != *tmp
            || out != tmp
            || local(r)? != row
            || local(i)? != k
            || local(j)? != k
            || local(c)? != col
            || *xs < 0
            || *ys < 0
        {
            return None;
        }
        let mut assigned = bit(self.index)?;
        for slot in [row, col, k, *tmp, *acc] {
            if assigned & bit(slot)? != 0 || self.bound == Some(slot) {
                return None;
            }
            assigned |= bit(slot)?;
        }
        if assigned & (bit(local(x)?)? | bit(local(y)?)?) != 0 {
            return None;
        }
        let mut a = self.numbers(x, ctx, false)?;
        let b = self.numbers(y, ctx, false)?;
        let stride = *xs as usize;
        let pitch = *ys as usize;
        if (rows - 1) * stride + depth > a.len()
            || (depth - 1) * pitch + cols > b.len()
            || rows * cols * depth > 512
        {
            return None;
        }
        let mut result = self.start(sum, *acc)?;
        let mut change = None;
        if !tail.is_empty() {
            let [dest, Int(at), DupReference, GetPropDyn, BinOpConst {
                op: BinKind::Add,
                index,
            }, SetPropDyn] = tail
            else {
                return None;
            };
            if local(dest)? != local(x)?
                || Gc::ptr_eq(self.local(x)?.as_object()?, self.local(y)?.as_object()?)
            {
                return None;
            }
            let at = usize::try_from(*at).ok()?;
            a.get(at)?;
            let mut obj = self.local(x)?.as_object()?.try_borrow_mut().ok()?;
            obj.array_mut()?;
            change = Some((
                obj,
                at,
                self.f.func.constants.get(*index as usize)?.as_f64()?,
            ));
        }
        // Each counted loop contributes initialization, a failed compare
        // and a compare/increment/backedge for every successful iteration.
        let inner = 5 + depth * (8 + product.len());
        let column = 5 + cols * (8 + 2 + inner + update.len());
        let cost = self.control as usize + 5 + rows * (8 + column) + tail.len();
        let end = self.reserve_cost(ctx, cost as u64, true)?;
        for _ in self.first..end {
            for r in 0..rows {
                for c in 0..cols {
                    let mut dot = 0.;
                    for i in 0..depth {
                        dot += a[r * stride + i] * b[i * pitch + c]
                    }
                    result += dot
                }
            }
            if let Some((_, at, bias)) = &change {
                a[*at] += bias
            }
        }
        if let Some((mut obj, at, _)) = change {
            obj.array_mut().unwrap().elements[at] = Value::number(a[at])
        }
        Some((*acc, end, result))
    }
}
type Counted<'a> = (u16, usize, &'a [Instr], &'a [Instr]);
fn counted(body: &[Instr], start: usize) -> Option<Counted<'_>> {
    let [Int(0), InitLocal(slot), read, Int(n), BranchCmp {
        op: CmpOp::Lt,
        on_true: false,
        target,
    }, ..] = body
    else {
        return None;
    };
    if !(1..=128).contains(n) || local(read)? != *slot {
        return None;
    }
    let end = (*target as usize).checked_sub(start)?;
    let (inner, tail) = (body.get(..end)?, body.get(end..)?);
    let [op @ .., step, ToNumeric, Step(true), SetLocal(write), Jump(t)] = inner.get(5..)? else {
        return None;
    };
    if local(step)? != *slot || write != slot || *t as usize != start + 2 {
        return None;
    }
    Some((*slot, *n as usize, op, tail))
}
