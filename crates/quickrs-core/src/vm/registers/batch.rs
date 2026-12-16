//! Read-only array callbacks ending in a single, checked Float32 store.
//! The generic forEach loop resumes at the first uncommitted index. All
//! borrows are released before any interrupt or user code may run.
use super::super::counting;
use super::*;

pub(crate) fn for_each(
    ctx: &mut Context,
    input: &Value,
    callback: &Value,
    len: usize,
    start: usize,
) -> Option<usize> {
    let Value::Object(fun) = callback else {
        return None;
    };
    let closure = {
        let b = fun.borrow();
        match &b.data {
            ObjectData::Function(FunctionData::Script { closure, ctor })
                if *ctor != CtorKind::ClassConstructor
                    && !closure.func.numeric_stores.is_empty() =>
            {
                closure.clone()
            }
            _ => return None,
        }
    };
    if ctx.enter_call().is_err() {
        return None;
    }
    let n = apply(ctx, input, &closure, len, start);
    ctx.leave_call();
    n
}

fn apply(
    ctx: &mut Context,
    input: &Value,
    closure: &Closure,
    len: usize,
    start: usize,
) -> Option<usize> {
    use Instr::*;
    let f = &closure.func;
    if f.kind.is_async()
        || f.kind.is_generator()
        || f.is_derived_constructor
        || f.has_direct_eval
        || f.uses_arguments
        || f.num_boxes != 0
        || f.num_locals as usize > WIDTH
        || !closure.with_scopes.is_empty()
    {
        return None;
    }
    let [plan] = f.numeric_stores.as_slice() else {
        return None;
    };
    let code = &f.code;
    if !matches!(code.get(plan.pc + plan.skip..)?, [Pop, ReturnUndefined]) {
        return None;
    }
    let [prefix @ .., GetUpvalue(dest) | GetUpvalueChecked(dest), Dup, GetProp(method_key), NewArray] =
        code.get(..plan.pc)?
    else {
        return None;
    };
    let [LoadArg(0), IterStart, ..] = prefix else {
        return None;
    };
    let mut pc = 2;
    let mut slots = [0usize; WIDTH];
    let mut count = 0;
    while let [IterNext(empty), InitLocal(i), Jump(next), Undefined, InitLocal(j), ..] =
        prefix.get(pc..)?
    {
        if *empty as usize != pc + 3
            || *next as usize != pc + 5
            || i != j
            || *i as u32 >= f.num_locals
        {
            return None;
        }
        *slots.get_mut(count)? = *i as usize;
        count += 1;
        pc += 5;
    }
    if count == 0 || !matches!(prefix.get(pc), Some(IterClose)) {
        return None;
    }
    pc += 1;
    let mut index = None;
    if let Some(BindArgument { arg: 1, local }) = prefix.get(pc) {
        if *local as u32 >= f.num_locals {
            return None;
        }
        index = Some(*local as usize);
        pc += 1;
    }
    let cost = (code.len() - count * 2 + usize::from(index.is_some())) as u64;
    // The outer loop also polls every 256th index. Leave that index
    // to generic dispatch, then rebind all inputs in the next span.
    let available = ctx.available_steps(cost).min(255) as usize;
    let available = available
        .min(len.checked_sub(start)?)
        .min(255 - start % 256);
    if available < 4 {
        return Some(0);
    }
    let Value::Object(arr) = input else {
        return None;
    };
    let b = arr.borrow();
    let rows = b.array()?;
    if !rows.dense || b.class != ClassId::Array || rows.elements.len() != len {
        return None;
    }
    let Value::Object(receiver) = closure.upvalues.get(*dest as usize)?.borrow().value.clone()
    else {
        return None;
    };
    let key = f.key_at(*method_key)?;
    if ElementType::from_class(receiver.borrow().class) != Some(ElementType::Float32) {
        return None;
    }
    let Value::Object(method) = receiver.borrow().lookup_cached(
        key,
        &ctx.names.length,
        &mut [(0, usize::MAX); 2],
        &mut ctx.layout_slots,
    )?
    else {
        return None;
    };
    if !matches!(&method.borrow().data,ObjectData::Function(FunctionData::Native{func,..}) if *func as usize==ta_set as *const () as usize)
    {
        return None;
    }

    // Check headroom for a nested native call as well as the callback.
    ctx.enter_call().ok()?;
    ctx.leave_call();

    // Bind captured numbers and real built-ins only for this interrupt-free
    // stretch. No operand in the prefix can mutate an object or closure.
    let mut scalars = [0.; MAX_STEPS];
    let mut bound = Plan {
        ops: Vec::with_capacity(plan.ops.len()),
        count: plan.count,
        offset: plan.offset,
        pc: plan.pc,
        skip: plan.skip,
    };
    for (i, &op) in plan.ops.iter().enumerate() {
        bound.ops.push(match op {
            Op::Capture(d, j) => {
                *scalars.get_mut(i)? = closure.upvalues.get(j as usize)?.borrow().value.as_f64()?;
                Op::Scalar(d, i as u8)
            }
            Op::Constant(d, j) => {
                *scalars.get_mut(i)? = f.constants.get(j as usize)?.as_f64()?;
                Op::Scalar(d, i as u8)
            }
            Op::Unary(d, g, k) => Op::Builtin(d, intrinsic(ctx, f, g, k)?),
            Op::Boxed(..) => return None,
            _ => op,
        });
    }
    let mut completed = 0;
    // Rows are independent until the stores. Evaluate columns of numbers
    // together, retaining scalar execution for short tails and guard misses.
    let window = &rows.elements[start..start + available];
    if bound.ops.len() >= 12 {
        for chunk in window.chunks_exact(BATCH) {
            let mut inputs = [[None; WIDTH]; BATCH];
            for (k, row) in chunk.iter().enumerate() {
                let Some(mut locals) = unpack(ctx, row, &slots[..count], completed + k != 0) else {
                    return (completed != 0).then_some(completed);
                };
                if let Some(slot) = index {
                    locals[slot] = Some((start + completed + k) as f64);
                }
                if prepare(&prefix[pc..], &mut locals, f).is_none() {
                    return (completed != 0).then_some(completed);
                }
                inputs[k] = locals;
            }
            if bound
                .write_batch(ctx, &receiver, &inputs, &scalars, cost)
                .is_none()
            {
                break;
            }
            completed += BATCH;
        }
    }
    for (j, row) in window.iter().enumerate().skip(completed) {
        let i = start + j;
        let Some(mut locals) = unpack(ctx, row, &slots[..count], j != 0) else {
            break;
        };
        if let Some(k) = index {
            locals[k] = Some(i as f64)
        }
        if prepare(&prefix[pc..], &mut locals, f).is_none() {
            break;
        }
        if bound
            .write(
                ctx,
                &receiver,
                &Source::Row {
                    locals: &locals,
                    scalars: &scalars,
                },
                cost,
            )
            .is_none()
        {
            break;
        }
        count_event!("row_store");
        completed += 1;
    }
    (completed != 0).then_some(completed)
}

const BATCH: usize = 8;

impl Plan {
    // A bound plan contains only primitive numeric operands. Check every
    // destination before the first write and commit in JS iteration order,
    // even for partially overlapping views or repeated offsets.
    fn write_batch(
        &self,
        ctx: &mut Context,
        receiver: &Gc<JsObject>,
        inputs: &[[Option<f64>; WIDTH]; BATCH],
        scalars: &[f64; MAX_STEPS],
        cost: u64,
    ) -> Option<()> {
        let mut regs = [[0.; BATCH]; WIDTH];
        let mut output = [[0f32; LANES]; BATCH];
        for &op in &self.ops {
            match op {
                Op::Local(d, i) => {
                    let dst = &mut regs[d as usize];
                    for (v, row) in dst.iter_mut().zip(inputs) {
                        *v = (*row.get(i as usize)?)?;
                    }
                }
                Op::Scalar(d, i) => regs[d as usize] = [scalars[i as usize]; BATCH],
                Op::Int(d, v) => regs[d as usize] = [v as f64; BATCH],
                Op::Builtin(d, kind) => {
                    for x in &mut regs[d as usize] {
                        *x = number::unary_numeric(*x, kind);
                    }
                }
                Op::Store(i, d) => {
                    for (row, x) in output.iter_mut().zip(regs[d as usize]) {
                        row[i as usize] = x as f32;
                    }
                }
                Op::Negate(d) => {
                    for x in &mut regs[d as usize] {
                        *x = -*x;
                    }
                }
                Op::Binary(a, b, op) => {
                    let rhs = regs[b as usize];
                    let lhs = &mut regs[a as usize];
                    macro_rules! apply {
                        ($op:tt) => { for (x,y) in lhs.iter_mut().zip(rhs) { *x $op y; } }
                    }
                    match op {
                        BinKind::Add => apply!(+=),
                        BinKind::Sub => apply!(-=),
                        BinKind::Mul => apply!(*=),
                        BinKind::Div => apply!(/=),
                        BinKind::Mod => apply!(%=),
                        BinKind::Pow => {
                            for (x, y) in lhs.iter_mut().zip(rhs) {
                                *x = if y == 2. {
                                    *x * *x
                                } else {
                                    crate::ops::js_pow(*x, y)
                                };
                            }
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        let view = receiver.try_borrow().ok()?;
        let ObjectData::View(view) = &view.data else {
            return None;
        };
        let mut data = view.buffer.try_borrow_mut().ok()?;
        let ObjectData::Buffer(buf) = &mut data.data else {
            return None;
        };
        if buf.shared || buf.immutable || buf.detached {
            return None;
        }
        let len = Context::view_len(view, buf, ElementType::Float32);
        let mut starts = [0; BATCH];
        for (start, n) in starts
            .iter_mut()
            .zip(self.offset.map_or([0.; BATCH], |i| regs[i]))
        {
            if !(0.0..=u32::MAX as f64).contains(&n) || (n as usize).checked_add(self.count)? > len
            {
                return None;
            }
            *start = view.byte_offset.checked_add((n as usize).checked_mul(4)?)?;
            if start.checked_add(self.count * 4)? > buf.bytes.len() {
                return None;
            }
        }
        if !ctx.tick_precharged(cost * BATCH as u64) {
            return None;
        }
        for (start, row) in starts.into_iter().zip(output) {
            for (out, x) in buf.bytes[start..start + self.count * 4]
                .chunks_exact_mut(4)
                .zip(row)
            {
                out.copy_from_slice(&x.to_le_bytes());
            }
            count_event!("row_store");
        }
        Some(())
    }
}

fn unpack(
    ctx: &Context,
    row: &Value,
    slots: &[usize],
    checked: bool,
) -> Option<[Option<f64>; WIDTH]> {
    let Value::Object(obj) = row else { return None };
    let b = obj.try_borrow().ok()?;
    let a = b.array()?;
    if b.class != ClassId::Array
        || !a.dense
        || a.elements.len() < slots.len()
        || !crate::builtins::array::standard_row(ctx, &b, checked)
    {
        return None;
    }
    let mut locals = [None; WIDTH];
    for (v, &slot) in a.elements.iter().zip(slots) {
        locals[slot] = Some(v.as_f64()?)
    }
    Some(locals)
}

fn prepare(code: &[Instr], locals: &mut [Option<f64>; WIDTH], f: &FunctionBytecode) -> Option<()> {
    use Instr::*;
    let mut stack = [0.; WIDTH];
    let mut n = 0usize;
    for &instr in code {
        let v = match instr {
            GetLocal(i) | GetLocalChecked(i) => (*locals.get(i as usize)?)?,
            Int(v) => v as f64,
            Const(k) => f.constants.get(k as usize)?.as_f64()?,
            InitLocal(i) => {
                n = n.checked_sub(1)?;
                *locals.get_mut(i as usize)? = Some(stack[n]);
                continue;
            }
            BinOpLocal { op, local } => {
                n = n.checked_sub(1)?;
                counting::binary(op, stack[n], (*locals.get(local as usize)?)?)
            }
            BinOpInt { op, imm } => {
                n = n.checked_sub(1)?;
                counting::binary(op, stack[n], imm as f64)
            }
            _ => {
                n = n.checked_sub(2)?;
                counting::binary(bin_kind(&instr)?, stack[n], stack[n + 1])
            }
        };
        *stack.get_mut(n)? = v;
        n += 1;
    }
    (n == 0).then_some(())
}

/// Stop at the same short-circuit position as every/some. Only execute
/// pure numeric predicates on own values, within a single polling window.
/// The global data properties are rebound on each call, never cached.
pub(crate) fn predicate(
    ctx: &mut Context,
    input: &Value,
    callback: &Value,
    len: usize,
    every: bool,
) -> Option<bool> {
    use Instr::*;
    if !(1..=255).contains(&len) {
        return None;
    }
    let fun = callback.as_object()?.try_borrow().ok()?;
    let ObjectData::Function(FunctionData::Script { closure, ctor }) = &fun.data else {
        return None;
    };
    let f = &closure.func;
    if *ctor == CtorKind::ClassConstructor
        || !leaf_eligible(f)
        || !f.register_code.enabled()
        || !closure.with_scopes.is_empty()
    {
        return None;
    }
    let [BindArgument { arg: 0, local }, GetGlobal(g), Dup, GetProp(k), GetLocal(x), CallMethod(1), tail @ ..] =
        f.code.as_slice()
    else {
        return None;
    };
    if x != local {
        return None;
    }
    let (method, magic) = numeric_binding(ctx, f, *g, *k)?;
    let ptr = method as usize;
    let test = if ptr == number::is_finite as *const () as usize {
        0
    } else if ptr == number::is_nan as *const () as usize {
        1
    } else if ptr == number::is_integer as *const () as usize {
        2
    } else {
        return None;
    };
    let bound = match tail {
        [Return] => None,
        [JumpIfFalseKeep(14), GetGlobal(ns), Dup, GetProp(key), GetLocal(y), CallMethod(1), Int(limit), op, Return]
            if y == local && matches!(op, Lt | Le | Gt | Ge) =>
        {
            Some((intrinsic(ctx, f, *ns, *key)?, *limit as f64, op))
        }
        _ => return None,
    };
    let obj = input.as_object()?.try_borrow().ok()?;
    let a = obj.array()?;
    if !a.dense || obj.class != ClassId::Array {
        return None;
    }
    let mut charge = 0;
    let mut result = every;
    for v in a.elements.get(..len)? {
        let n = v.as_f64()?;
        let mut yes = match test {
            0 => n.is_finite(),
            1 => n.is_nan(),
            _ => number::integer_test(n, magic),
        };
        charge += 8;
        if let Some((unary, limit, op)) = bound {
            charge += 1;
            if yes {
                let value = number::unary_numeric(n, unary);
                yes = match op {
                    Lt => value < limit,
                    Le => value <= limit,
                    Gt => value > limit,
                    _ => value >= limit,
                };
                charge += 7;
            }
        }
        if yes != every {
            result = yes;
            break;
        }
    }
    drop(obj);
    drop(fun);
    if ctx.available_steps(charge) == 0 {
        return None;
    }
    ctx.enter_call().ok()?;
    let call = ctx.enter_call();
    ctx.leave_call();
    call.ok()?;
    ctx.leave_call();
    ctx.tick_precharged(charge).then_some(())?;
    count_event!("array_predicate");
    Some(result)
}

/// Compact map for a checked, pure numeric callback. Re-read the prototype
/// chain for holes. The result is built only once the entire call fits.
pub(crate) fn map_numbers(
    ctx: &mut Context,
    input: &Value,
    callback: &Value,
    len: usize,
) -> Option<Value> {
    use Instr::*;
    if !(1..=64).contains(&len) {
        return None;
    }
    let fun = callback.as_object()?.try_borrow().ok()?;
    let ObjectData::Function(FunctionData::Script { closure, ctor }) = &fun.data else {
        return None;
    };
    let f = &closure.func;
    if *ctor == CtorKind::ClassConstructor
        || !leaf_eligible(f)
        || !f.register_code.enabled()
        || !closure.with_scopes.is_empty()
    {
        return None;
    }
    let [BindArgument { arg: 0, local }, GetLocal(x), GetUpvalueChecked(k) | GetUpvalue(k), op, Return] =
        f.code.as_slice()
    else {
        return None;
    };
    if local != x {
        return None;
    }
    let rhs = closure
        .upvalues
        .get(*k as usize)?
        .try_borrow()
        .ok()?
        .value
        .clone();
    let kind = crate::bytecode::bin_kind(op)?;
    let obj = input.as_object()?.try_borrow().ok()?;
    if obj.class != ClassId::Array {
        return None;
    }
    let mut bits = 0u64;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if let Some(v) = obj.indexed_data(i as u32, 8)? {
            out.push(number_pair(kind, &v, &rhs)?);
            bits |= 1u64 << i;
        }
    }
    drop(obj);
    drop(fun);
    if !out.is_empty() {
        ctx.enter_call().ok()?;
        ctx.leave_call();
        ctx.tick_precharged((out.len() * 6) as u64).then_some(())?;
    }
    count_event!("numeric_map");
    if out.len() == len {
        return Some(Value::Object(ctx.new_array_from(out)));
    }
    let result = ctx.new_array();
    {
        let mut target = result.borrow_mut();
        let a = target.array_mut().expect("new array");
        a.length = len as u32;
        a.dense = false;
        target.reserve_properties(out.len());
        for v in out {
            let index = bits.trailing_zeros();
            bits &= bits - 1;
            target
                .props_mut()
                .insert_fresh(PropKey::Index(index), Property::data(v, PropFlags::C_W_E));
        }
    }
    Some(Value::Object(result))
}

/// Project an own field, or select records by a primitive numeric comparison.
/// Check the entire result before consuming any budget. A failed guard
/// resumes the ordinary method at index zero with no observable reads.
pub(crate) fn collect_fields(
    ctx: &mut Context,
    input: &Value,
    callback: &Value,
    len: usize,
    map: bool,
) -> Option<Value> {
    use Instr::*;
    if !(1..=128).contains(&len) {
        return None;
    }
    let fun = callback.as_object()?.try_borrow().ok()?;
    let ObjectData::Function(FunctionData::Script { closure, ctor }) = &fun.data else {
        return None;
    };
    let f = &closure.func;
    if *ctor == CtorKind::ClassConstructor
        || !leaf_eligible(f)
        || !f.register_code.enabled()
        || !closure.with_scopes.is_empty()
    {
        return None;
    }
    let [BindArgument { arg: 0, local }, GetLocalProp {
        local: base,
        key,
        keep: false,
    }, body @ .., Return] = f.code.as_slice()
    else {
        return None;
    };
    if base != local {
        return None;
    }
    let field = f.key_at(*key)?;
    let capture = |slot: u16| {
        closure
            .upvalues
            .get(slot as usize)?
            .try_borrow()
            .ok()?
            .value
            .as_f64()
    };
    let mut transform = None;
    let test = match body {
        [] if map => None,
        [GetUpvalue(k) | GetUpvalueChecked(k), op @ (Add | Sub | Mul | Div | Mod)] if map => {
            transform = Some((op, capture(*k)?));
            None
        }
        [GetUpvalue(k) | GetUpvalueChecked(k), cmp] if !map => Some((None, capture(*k)?, cmp)),
        [GetUpvalue(i) | GetUpvalueChecked(i), Add, GetUpvalue(k) | GetUpvalueChecked(k), cmp]
            if !map =>
        {
            Some((Some(capture(*i)?), capture(*k)?, cmp))
        }
        _ => return None,
    };
    let cost = ((f.code.len() + 1) * len) as u64;
    if ctx.available_steps(cost) == 0 {
        return None;
    }
    let list = input.as_object()?.try_borrow().ok()?;
    let rows = list.array()?;
    if list.class != ClassId::Array || !rows.dense || rows.elements.len() != len {
        return None;
    }
    // Only storage discarded by a previous local assignment qualifies.
    // The caller may still hold the source array even if it has no aliases.
    let spare = ctx.take_array();
    let mut out = if let Some(obj) = &spare {
        core::mem::take(&mut obj.borrow_mut().array_mut()?.elements)
    } else {
        Vec::with_capacity(len)
    };
    let mut slot = (0, 0);
    for row in &rows.elements {
        let record = row.as_object()?.try_borrow().ok()?;
        if record.class != ClassId::Object || !matches!(record.data, ObjectData::None) {
            return None;
        }
        let v = record.props().cached_slot(field, &mut slot)?.as_data()?;
        if let Some((op, rhs)) = transform {
            // Non-numbers must use the ordinary callback (coercion,
            // string concatenation and BigInt all have distinct semantics).
            let lhs = v.as_f64()?;
            out.push(Value::number(match op {
                Add => lhs + rhs,
                Sub => lhs - rhs,
                Mul => lhs * rhs,
                Div => lhs / rhs,
                Mod => lhs % rhs,
                _ => return None,
            }));
        } else if let Some((offset, limit, cmp)) = test {
            let mut x = v.as_f64()?;
            if let Some(n) = offset {
                x += n;
            }
            if match cmp {
                Lt => x < limit,
                Le => x <= limit,
                Gt => x > limit,
                Ge => x >= limit,
                _ => return None,
            } {
                out.push(row.clone());
            }
        } else {
            if v.is_uninitialized() {
                return None;
            }
            out.push(v.clone());
        }
    }
    drop(list);
    drop(fun);
    ctx.enter_call().ok()?;
    ctx.leave_call();
    ctx.tick_precharged(cost).then_some(())?;
    if let Some(obj) = spare {
        {
            let mut target = obj.borrow_mut();
            let a = target.array_mut().expect("retired dense array");
            a.length = out.len() as u32;
            a.elements = out;
        }
        Some(Value::Object(obj))
    } else {
        Some(Value::Object(ctx.new_array_from(out)))
    }
}

/// A dense search with a strict comparison against a captured value.
/// No reads through accessors, sparse indices or exotic receivers.
pub(crate) fn find_field(
    ctx: &mut Context,
    input: &Value,
    callback: &Value,
    len: usize,
    some: bool,
) -> Option<Value> {
    use Instr::*;
    if !(1..=128).contains(&len) {
        return None;
    }
    let fun = callback.as_object()?.try_borrow().ok()?;
    let ObjectData::Function(FunctionData::Script { closure, ctor }) = &fun.data else {
        return None;
    };
    let f = &closure.func;
    if *ctor == CtorKind::ClassConstructor
        || !f.register_code.enabled()
        || !leaf_eligible(f)
        || !closure.with_scopes.is_empty()
    {
        return None;
    }
    // Both forms read only data and compare without coercion. The second
    // form destructures the first element of a row using the built-in iterator.
    let (field, slot, captured_key) = match f.code.as_slice() {
        [BindArgument { arg: 0, local }, GetLocalProp {
            local: base,
            key,
            keep: false,
        }, GetUpvalue(slot) | GetUpvalueChecked(slot), StrictEq, Return]
            if local == base =>
        {
            (Some(f.key_at(*key)?), *slot, None)
        }
        [BindArgument { arg: 0, local }, GetLocalProp {
            local: base,
            key,
            keep: false,
        }, GetUpvalue(slot) | GetUpvalueChecked(slot), GetProp(other), StrictEq, Return]
            if local == base =>
        {
            (Some(f.key_at(*key)?), *slot, Some(f.key_at(*other)?))
        }
        [LoadArg(0), IterStart, IterNext(5), InitLocal(local), Jump(7), Undefined, InitLocal(other), IterClose, GetLocal(read), GetUpvalue(slot) | GetUpvalueChecked(slot), GetProp(key), StrictEq, Return]
            if local == other && local == read =>
        {
            (None, *slot, Some(f.key_at(*key)?))
        }
        _ => return None,
    };
    let captured = closure.upvalues.get(slot as usize)?.try_borrow().ok()?;
    let needle = if let Some(key) = captured_key {
        let o = captured.value.as_object()?.try_borrow().ok()?;
        if o.class != ClassId::Object || !matches!(o.data, ObjectData::None) {
            return None;
        }
        o.props().get(key)?.as_data()?.clone()
    } else {
        captured.value.clone()
    };
    if needle.is_uninitialized() {
        return None;
    }
    let list = input.as_object()?.try_borrow().ok()?;
    let a = list.array()?;
    if list.class != ClassId::Array || !a.dense || a.elements.len() != len {
        return None;
    }
    let mut value = if some {
        Value::Bool(false)
    } else {
        Value::Undefined
    };
    let mut cost = 0;
    for item in &a.elements {
        let o = item.as_object()?.try_borrow().ok()?;
        let v = if let Some(key) = field {
            if o.class != ClassId::Object || !matches!(o.data, ObjectData::None) {
                return None;
            }
            cost += 6 + u64::from(captured_key.is_some());
            o.props().get(key)?.as_data()?
        } else {
            let row = o.array()?;
            if o.class != ClassId::Array
                || !row.dense
                || !crate::builtins::array::standard_row(ctx, &o, cost != 0)
            {
                return None;
            }
            cost += 11;
            row.elements.first()?
        };
        if v.is_uninitialized() {
            return None;
        }
        if Value::strict_equals(v, &needle) {
            value = if some {
                Value::Bool(true)
            } else {
                item.clone()
            };
            break;
        }
    }
    if ctx.available_steps(cost) == 0 {
        return None;
    }
    ctx.enter_call().ok()?;
    ctx.leave_call();
    ctx.tick_precharged(cost).then_some(())?;
    count_event!("find_field");
    Some(value)
}
