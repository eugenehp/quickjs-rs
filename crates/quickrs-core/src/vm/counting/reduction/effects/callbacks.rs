//! Elide unobservable intermediate records and callback frames. Escaping
//! closures still own independent lexical cells. No pointer lives past a poll.
use super::*;
use crate::builtins::array;
use crate::bytecode::Capture;

fn canonical_dense(ctx: &Context, obj: &JsObject) -> Option<()> {
    let a = obj.array()?;
    if obj.class != ClassId::Array
        || !a.dense
        || a.length as usize != a.elements.len()
        || !Gc::ptr_eq(obj.proto()?, ctx.intrinsics.array_prototype.as_ref()?)
    {
        return None;
    }
    Some(())
}

impl Region<'_> {
    pub(super) fn callback(&self, ctx: &mut Context) -> Option<ResultRow> {
        let mut unpacked;
        let body = if let [a, GetLocalProp {
            local,
            key,
            keep: true,
        }, tail @ ..] = self.body
        {
            if tail.len() != 13 || !matches!(tail.first(), Some(Closure(_))) {
                return None;
            }
            unpacked = Vec::with_capacity(4 + tail.len());
            unpacked.extend([*a, GetLocal(*local), Dup, GetProp(*key)]);
            unpacked.extend_from_slice(tail);
            &unpacked
        } else {
            self.body
        };
        match body {
            [a, src, Dup, GetProp(k), Closure(m), CallMethod(1), Dup, GetProp(p), Closure(t), CallMethod(1), Dup, GetProp(q), Closure(r), Int(start), CallMethod(2), Add, SetLocal(acc)] =>
            {
                let obj = self.local(src)?;
                let b = obj.as_object()?.try_borrow().ok()?;
                canonical_dense(ctx, &b)?;
                if b.props().contains(self.f.func.key_at(*p)?)
                    || b.props().contains(self.f.func.key_at(*q)?)
                {
                    return None;
                }
                if !transfer::ordinary_species(ctx, obj, ctx.intrinsics.array_constructor.as_ref()?)
                    || self.method(src, *k, array::iterative)? != array::MAP
                    || self.method(src, *p, array::iterative)? != array::FILTER
                    || self.method(src, *q, array::reduce)? != array::FORWARD
                {
                    return None;
                }
                let children = &self.f.func.children;
                let map = children.get(*m as usize)?;
                let test = children.get(*t as usize)?;
                let reduce = children.get(*r as usize)?;
                if [map, test, reduce]
                    .iter()
                    .any(|f| !leaf_eligible(f) || !f.captures.is_empty())
                {
                    return None;
                }
                let [BindArgument { arg: 0, local: x }, LocalBinOpInt { op, left, imm }, Return] =
                    map.code.as_slice()
                else {
                    return None;
                };
                let (predicate, cost): (fn(f64, f64) -> bool, u64);
                let (threshold, op_test) = match test.code.as_slice() {
                    [BindArgument { arg: 0, local: y }, GetLocal(v), Int(t), cmp, Return]
                        if y == v =>
                    {
                        cost = 10;
                        predicate = match cmp {
                            Gt => |x, y| x > y,
                            Ge => |x, y| x >= y,
                            Lt => |x, y| x < y,
                            Le => |x, y| x <= y,
                            _ => return None,
                        };
                        (*t, None)
                    }
                    [BindArgument { arg: 0, local: y }, LocalBinOpInt { op, left, imm }, Return]
                        if y == left =>
                    {
                        cost = 8;
                        predicate = |x, _| x != 0. && !x.is_nan();
                        (*imm, Some(*op))
                    }
                    _ => return None,
                };
                let [BindArgument { arg: 0, local: z }, BindArgument { arg: 1, local: w }, LocalBinOpLocal {
                    op: combine,
                    left: l,
                    right: h,
                }, Return] = reduce.code.as_slice()
                else {
                    return None;
                };
                if x != left || z != l || w != h {
                    return None;
                }
                let mut value = *start as f64;
                let mut charge = 0;
                for n in self.numbers(src, ctx, false)? {
                    let item = binary(*op, n, *imm as f64);
                    let t = threshold as f64;
                    charge += cost;
                    if predicate(op_test.map_or(item, |op| binary(op, item, t)), t) {
                        charge += 6;
                        value = binary(*combine, value, item)
                    }
                }
                guard(ctx, 2)?;
                let mut sum = self.start(a, *acc)?;
                let end = self.reserve(ctx, charge, false)?;
                for _ in self.first..end {
                    sum += value
                }
                Some((*acc, end, sum))
            }
            [src, x, BinOpInt {
                op: BinKind::BitAnd,
                imm: m,
            }, NewObject, v, DefineField(k), SetPropDyn, a, r, y, BinOpInt {
                op: BinKind::BitAnd,
                imm: mask,
            }, GetPropDyn, GetProp(h), Add, SetLocal(acc)]
                if local(src)? == local(r)?
                    && local(x)? == self.index
                    && local(v)? == self.index
                    && local(y)? == self.index
                    && m == mask
                    && (0..=255).contains(m)
                    && ((m + 1) & m) == 0 =>
            {
                let key = self.f.func.key_at(*k)?;
                if key != self.f.func.key_at(*h)? || !matches!(key, PropKey::Str(_)) {
                    return None;
                }
                let mut obj = self.local(src)?.as_object()?.try_borrow_mut().ok()?;
                canonical_dense(ctx, &obj)?;
                let period = m + 1;
                let len = obj.array()?.length as i32;
                if len < period {
                    if !obj.is_extensible() || (self.first & m) > len {
                        return None;
                    }
                    let proto = Value::Object(obj.proto()?.clone());
                    for i in len..period {
                        if descriptor(&proto, &PropKey::Index(i as u32))?.is_some() {
                            return None;
                        }
                    }
                }
                let mut sum = self.start(a, *acc)?;
                let n = self
                    .remaining
                    .min(ctx.available_steps(self.body.len() as u64 + self.control));
                if n < period as u64 {
                    return None;
                }
                let end = self.reserve(ctx, 0, false)?;
                for i in self.first..end {
                    sum += i as f64
                }
                let arr = obj.array_mut().unwrap();
                if len < period {
                    arr.elements.resize(period as usize, Value::Undefined);
                    arr.length = period as u32
                }
                for i in end - period..end {
                    let mut value =
                        JsObject::new(ClassId::Object, ctx.intrinsics.object_prototype.clone());
                    value
                        .props_mut()
                        .insert(key.clone(), Property::data(Value::Int(i), PropFlags::C_W_E));
                    let cell = ctx.alloc_object(value);
                    arr.elements[(i & m) as usize] = Value::Object(cell);
                }
                Some((*acc, end, sum))
            }
            // A non-escaping numeric initializer is still evaluated on the
            // last ordinary iteration. Conversion must use the realm builtin.
            [v, BinOpLocal { local: k, .. }, BinOpConst {
                index: constant, ..
            }, InitLocal(tmp), a, GetGlobal(g), x, Call(1), ToNumber, Add, SetLocal(acc)]
                if local(v)? == self.index
                    && local(x)? == self.index
                    && *tmp != self.index
                    && tmp != acc
                    && tmp != k
                    && self.bound != Some(*tmp) =>
            {
                self.f.locals.get(*k as usize)?.as_f64()?;
                self.f.func.constants.get(*constant as usize)?.as_f64()?;
                self.global(ctx, *g, string::string_constructor)?;
                let mut sum = self.start(a, *acc)?;
                guard(ctx, 1)?;
                let end = self.reserve(ctx, 0, true)?;
                for i in self.first..end {
                    sum += i as f64
                }
                Some((*acc, end, sum))
            }
            _ => None,
        }
    }
}

pub(in crate::vm::counting::reduction) fn closed(
    ctx: &mut Context,
    f: &mut Frame,
    slot: u16,
    back: usize,
) -> Option<(u16, u16, i32, f64)> {
    let code = &f.func.code;
    let h = f.pc;
    let BranchCmp {
        op: CmpOp::Lt,
        on_true: false,
        target,
    } = code[h + 2]
    else {
        return None;
    };
    let [GetBox(k), NewBox(n), SetBox(p), GetBoxChecked(q), ToNumeric, Step(true), SetBox(r)] =
        code[back - 7..back]
    else {
        return None;
    };
    if target as usize != back + 1 || [k, n, p, q, r].iter().any(|x| *x != slot) {
        return None;
    }
    let bound = local(&code[h + 1])?;
    let Value::Int(stop) = f.locals.get(bound as usize)? else {
        return None;
    };
    let Value::Int(first) = f.boxes.get(slot as usize)?.try_borrow().ok()?.value else {
        return None;
    };
    if first < 0 || *stop <= first || *stop - first < 12 {
        return None;
    }
    let body = &code[h + 3..back - 7];
    let read = |x: &Instr| f.locals.get(local(x)? as usize)?.as_f64();
    let get = |c: u16| {
        f.func
            .children
            .get(c as usize)
            .filter(|x| leaf_eligible(x) && x.is_arrow)
    };
    let charge = |extra: u64, tail: u64| {
        let cost = body.len() as u64 + 11 + extra;
        let n = ctx
            .available_steps(cost)
            .min((*stop - first).min(2048) as u64)
            .checked_sub(tail)?;
        (n >= 3).then_some((first + n as i32, n * cost))
    };
    let (acc, end, total) = match body {
        [Closure(c), SetFunctionName(_), InitLocal(tmp), a, fun, x, Call(1), Add, SetLocal(acc)]
            if local(a)? == *acc
                && local(fun)? == *tmp
                && local(x)? != *acc
                && local(x)? != *tmp
                && acc != tmp
                && *tmp != bound
                && *acc != bound =>
        {
            let child = get(*c)?;
            if !matches!(child.captures.as_slice(),[Capture::Local(i)] if *i==slot) {
                return None;
            }
            let [BindArgument { arg: 0, local: u }, GetLocal(v), GetUpvalueChecked(0), op, Return] =
                child.code.as_slice()
            else {
                return None;
            };
            if v != u {
                return None;
            }
            let op = bin_kind(op)?;
            let x = read(x)?;
            let mut sum = read(a)?;
            let (end, cost) = charge(6, 1)?;
            guard(ctx, 1)?;
            if !ctx.tick_precharged(cost) {
                return None;
            }
            // Only the last iteration can leave a visible closure. The
            // preceding numeric calls share the same checked affine reducer.
            let updates = [Action::Add(Term::Binary(op, x, false))];
            if let Some(result) = integer::fold(sum, first, &updates, (end - first) as u64) {
                sum = result;
                count_event!("closed_series");
            } else {
                for i in first..end {
                    sum += binary(op, x, i as f64)
                }
            }
            (*acc, end, sum)
        }
        [base, GetBoxChecked(i), BinOpInt {
            op: BinKind::BitAnd,
            imm: m,
        }, Closure(c), SetPropDyn, a, r, Dup, GetBoxChecked(j), BinOpInt {
            op: BinKind::BitAnd,
            imm: mask,
        }, GetPropDyn, CallMethod(0), Add, SetLocal(acc)]
            if i == j
                && *i == slot
                && m == mask
                && (0..=127).contains(m)
                && local(base)? == local(r)?
                && local(a)? == *acc
                && *acc != bound =>
        {
            let child = get(*c)?;
            let [Capture::Local(k), Capture::Local(x)] = child.captures.as_slice() else {
                return None;
            };
            let [GetUpvalueChecked(0), GetUpvalue(1), op, Return] = child.code.as_slice() else {
                return None;
            };
            if k != i || k == x || f.derived_this.is_some() || f.closure.home_object.is_some() {
                return None;
            }
            let op = bin_kind(op)?;
            let other = f.boxes.get(*x as usize)?;
            let v = other.try_borrow().ok()?.value.as_f64()?;
            let mut obj = f
                .locals
                .get(local(base)? as usize)?
                .as_object()?
                .try_borrow_mut()
                .ok()?;
            canonical_dense(ctx, &obj)?;
            if obj.array()?.length <= *m as u32 {
                return None;
            }
            let mut sum = read(a)?;
            let (end, cost) = charge(4, 0)?;
            guard(ctx, 1)?;
            if !ctx.tick_precharged(cost) {
                return None;
            }
            for step in first..end {
                sum += binary(op, step as f64, v)
            }
            let period = (*m as usize + 1).next_power_of_two() as i32;
            let arr = obj.array_mut().unwrap();
            for step in first.max(end - period)..end {
                let cell = ctx.alloc_box(Value::Int(step));
                let fun = ctx.make_closure_with(
                    child.clone(),
                    vec![cell, other.clone()],
                    Some(f.this.clone()),
                    Some(f.new_target.clone()),
                );
                arr.elements[(step & m) as usize] = Value::Object(fun);
            }
            (*acc, end, sum)
        }
        _ => return None,
    };
    f.boxes[slot as usize] = ctx.alloc_box(Value::Int(end));
    Some((acc, acc, end, total))
}
