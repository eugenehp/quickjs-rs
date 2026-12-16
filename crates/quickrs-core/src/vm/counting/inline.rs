//! Inline unobservable leaf calls only within a validated numeric region.
//! Callees and captured values are rebound on each entry, never cached
//! between invocations or across interrupt boundaries.
use super::*;

pub(super) struct Site {
    pub at: usize,
    pub callee: Reg,
    pub args: Vec<Reg>,
}

pub(super) fn independent(plan: &Loop) -> bool {
    let is_function = |r| (plan.functions & (1u64 << r)) != 0;
    if is_function(plan.index)
        || plan
            .calls
            .iter()
            .any(|s| s.args.iter().copied().any(is_function))
    {
        return false;
    }
    if plan.writes.iter().any(|&(_, r)| is_function(r)) {
        return false;
    }
    for (i, op) in plan.body.iter().enumerate() {
        if is_function(op.dst) {
            return false;
        }
        if !plan.calls.iter().any(|s| s.at == i)
            && (is_function(op.x)
                || (matches!(op.op, Op::Binary(_) | Op::MathPair(_)) && is_function(op.y)))
        {
            return false;
        }
    }
    true
}

struct Linker<'a> {
    regs: &'a mut [f64; WIDTH],
    next: Reg,
    body: Vec<Compute>,
}
impl Linker<'_> {
    fn temp(&mut self) -> Option<Reg> {
        if self.next as usize >= WIDTH {
            return None;
        }
        let dst = self.next;
        self.next += 1;
        Some(dst)
    }
    fn scalar(&mut self, n: f64) -> Option<Reg> {
        let r = self.temp()?;
        self.regs[r as usize] = n;
        Some(r)
    }
    fn expression(&mut self, op: Op, x: Reg, y: Reg) -> Option<Reg> {
        let dst = self.temp()?;
        self.body.push(Compute { op, dst, x, y });
        Some(dst)
    }

    fn append(&mut self, callee: &Value, args: &[Reg], dst: Reg) -> Option<u64> {
        use Instr::*;
        let Value::Object(o) = callee else {
            return None;
        };
        let b = o.try_borrow().ok()?;
        let ObjectData::Function(FunctionData::Script { closure, ctor }) = &b.data else {
            return None;
        };
        let f = &closure.func;
        if *ctor == CtorKind::ClassConstructor
            || !leaf_eligible(f)
            || !closure.with_scopes.is_empty()
        {
            return None;
        }
        let mut bindings = [None; 8];
        let mut stack = Vec::with_capacity(8);
        let mut cost = 0;
        for &op in &f.code {
            cost += 1;
            let r = match op {
                BindArgument { arg, local } => {
                    *bindings.get_mut(local as usize)? = Some(*args.get(arg as usize)?);
                    cost += 1;
                    continue;
                }
                GetLocal(i) | GetLocalChecked(i) => (*bindings.get(i as usize)?)?,
                GetUpvalueChecked(i) | GetUpvalue(i) => {
                    self.scalar(closure.upvalues.get(i as usize)?.borrow().value.as_f64()?)?
                }
                Int(i) => self.scalar(i as f64)?,
                Const(i) => self.scalar(f.constants.get(i as usize)?.as_f64()?)?,
                Return => {
                    let &[r] = stack.as_slice() else { return None };
                    self.body.push(Compute {
                        op: Op::Transfer(Transfer::Copy),
                        dst,
                        x: r,
                        y: r,
                    });
                    return Some(cost);
                }
                Neg => {
                    let x = stack.pop()?;
                    self.expression(Op::Neg, x, x)?
                }
                _ => {
                    let bound = |i: u16| *bindings.get(i as usize)?;
                    let (kind, x, y) = match op {
                        LocalBinOpLocal { op, left, right } => (op, bound(left)?, bound(right)?),
                        LocalBinOpInt { op, left, imm } => {
                            (op, bound(left)?, self.scalar(imm as f64)?)
                        }
                        BinOpLocal { op, local } => (op, stack.pop()?, bound(local)?),
                        BinOpInt { op, imm } => (op, stack.pop()?, self.scalar(imm as f64)?),
                        BinOpConst { op, index } => (
                            op,
                            stack.pop()?,
                            self.scalar(f.constants.get(index as usize)?.as_f64()?)?,
                        ),
                        _ => {
                            let y = stack.pop()?;
                            (bin_kind(&op)?, stack.pop()?, y)
                        }
                    };
                    self.expression(Op::Binary(kind), x, y)?
                }
            };
            stack.push(r);
        }
        None
    }
}

pub(super) fn expand(
    plan: &Loop,
    f: &Frame,
    regs: &mut [f64; WIDTH],
    cost: &mut u64,
) -> Option<Vec<Compute>> {
    let mut linker = Linker {
        regs,
        next: plan.used,
        body: Vec::with_capacity(plan.body.len() + 8),
    };
    let mut cursor = 0;
    for site in &plan.calls {
        let (_, source) = plan.loads.iter().find(|(r, _)| *r == site.callee)?;
        let fun = match source {
            Input::Local(i) => f.locals.get(*i as usize)?.clone(),
            Input::Boxed(i) => f.boxes.get(*i as usize)?.borrow().value.clone(),
            Input::Capture(i) => f.closure.upvalues.get(*i as usize)?.borrow().value.clone(),
            _ => return None,
        };
        linker.body.extend_from_slice(&plan.body[cursor..site.at]);
        *cost += linker.append(&fun, &site.args, plan.body[site.at].dst)?;
        cursor = site.at + 1;
    }
    linker.body.extend_from_slice(&plan.body[cursor..]);
    Some(linker.body)
}
