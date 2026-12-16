//! Bounded evaluation of pure descending numeric recurrences.
//!
//! This is a local dynamic program, never a cross-call value cache. Accept
//! only a conditional with a numeric base case and a straight-line postfix
//! expression. Every call must resolve to this exact function through a
//! lexical cell. Count the full expanded call tree before committing.
use super::*;
use crate::bytecode::bin_kind;
use Instr::*;

const WINDOW: usize = 48;
const TERMS: usize = 16;

#[derive(Clone, Copy)]
enum Term {
    Input,
    Constant(f64),
    Earlier(usize),
    Binary(BinKind),
}

#[cold]
pub(super) fn evaluate(
    ctx: &mut Context,
    func: &crate::bytecode::Closure,
    callee: &Value,
    args: &[Value],
    depth: usize,
) -> Option<Value> {
    let [Value::Int(top)] = args else { return None };
    let f = &func.func;
    if !leaf_eligible(f) || !func.with_scopes.is_empty() || f.num_locals != 1 {
        return None;
    }
    let [BindArgument { arg: 0, local: arg }, GetLocal(i), Int(bound), BranchCmp {
        op,
        on_true: false,
        target,
    }, base, exit, ..] = f.code.as_slice()
    else {
        return None;
    };
    if arg != i || *target != 6 {
        return None;
    }
    let first = match op {
        CmpOp::Lt => *bound,
        CmpOp::Le => bound.checked_add(1)?,
        _ => return None,
    };
    let len = usize::try_from(top.checked_sub(first)?)
        .ok()?
        .checked_add(1)?;
    if len > WINDOW || depth + len >= MIN_CALL_DEPTH {
        return None;
    }
    let literal = |op: &Instr| match op {
        Int(i) => Some(*i as f64),
        Const(k) => f.constants.get(*k as usize)?.as_f64(),
        _ => None,
    };
    let base = match base {
        GetLocal(i) if i == arg => Term::Input,
        other => Term::Constant(literal(other)?),
    };
    let end = f.code.len() - 1;
    if !matches!(f.code[end], Return) {
        return None;
    }
    let base_ticks = match exit {
        Return => 7,
        Jump(to) if *to as usize == end => 8,
        _ => return None,
    };
    let mut max_delta = 0;
    let mut program = [Term::Input; TERMS];
    let mut count = 0;
    let mut slots = 0;
    let mut body = f.code.get(6..end)?;
    while !body.is_empty() {
        let term = match body {
            [GetUpvalue(k) | GetUpvalueChecked(k), LocalBinOpInt {
                op: BinKind::Sub,
                left,
                imm,
            }, Call(1), rest @ ..]
                if left == arg && *imm > 0 =>
            {
                let cell = func.upvalues.get(*k as usize)?.try_borrow().ok()?;
                if !Value::same_value(&cell.value, callee) {
                    return None;
                }
                max_delta = max_delta.max(*imm as usize);
                body = rest;
                Term::Earlier(*imm as usize)
            }
            [x, rest @ ..] => {
                body = rest;
                match x {
                    GetLocal(i) if i == arg => Term::Input,
                    Int(_) | Const(_) => Term::Constant(literal(x)?),
                    _ if slots >= 2 => {
                        slots -= 2;
                        Term::Binary(bin_kind(x)?)
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        *program.get_mut(count)? = term;
        count += 1;
        slots += 1;
    }
    if slots != 1 || max_delta == 0 || max_delta + len > WINDOW {
        return None;
    }
    let low = first.checked_sub(max_delta as i32)?;
    let mut values = [0.; WINDOW];
    let mut ticks = [base_ticks; WINDOW];
    let mut bank = [0.; TERMS];
    for i in 0..max_delta + len {
        let input = (low + i as i32) as f64;
        if i < max_delta {
            values[i] = if let Term::Constant(n) = base {
                n
            } else {
                input
            };
            continue;
        }
        // BindArgument consumes two ticks. The base branch is skipped.
        let mut cost = f.code.len() as u64 - 1;
        let mut sp = 0;
        for term in &program[..count] {
            let value = match *term {
                Term::Input => input,
                Term::Constant(x) => x,
                Term::Earlier(offset) => {
                    cost = cost.checked_add(ticks[i - offset])?;
                    values[i - offset]
                }
                Term::Binary(op) => {
                    sp -= 2;
                    counting::binary(op, bank[sp], bank[sp + 1])
                }
            };
            bank[sp] = value;
            sp += 1;
        }
        ticks[i] = cost;
        values[i] = bank[0];
        if ctx.available_steps(cost) == 0 {
            return None;
        }
    }
    let last = max_delta + len - 1;
    ctx.tick_precharged(ticks[last])
        .then(|| Value::number(values[last]))
}
