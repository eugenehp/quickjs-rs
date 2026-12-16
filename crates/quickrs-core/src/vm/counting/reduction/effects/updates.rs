//! Combine consecutive writes only when no value can escape before
//! the next VM poll. The bytecode of the next partial iteration is intact.
use super::*;

impl Region<'_> {
    fn done(&self, end: i32) -> ResultRow {
        (self.index, end, end as f64)
    }

    /// A run of own numeric stores. None of their right-hand sides can
    /// observe any other store, including through aliases to the receiver.
    fn stores(&self, ctx: &mut Context) -> Option<ResultRow> {
        let mut code = self.body;
        let mut inline = [None; 4];
        let mut count = 0;
        let mut extra = Vec::new();
        let source = |value: &Instr| match value {
            Int(v) => Some(Fixed(Value::Int(*v))),
            Const(k) => Some(Fixed(self.f.func.constants.get(*k as usize)?.clone())),
            x if local(x)? == self.index => Some(Vary(Term::Index)),
            x => Some(Fixed(self.local(x)?.clone())),
        };
        while let [src, value, rest @ ..] = code {
            let obj = self.local(src)?.as_object()?;
            // A pure arithmetic operand is re-evaluated at the last
            // funded index. No property reads may observe earlier writes.
            let (term, rest) = match value {
                LocalBinOpLocal { op, left, right } => (
                    source(&GetLocal(*left))?
                        .calc(*op, source(&GetLocal(*right))?)?
                        .term()?,
                    rest,
                ),
                LocalBinOpInt { op, left, imm } => (
                    source(&GetLocal(*left))?
                        .calc(*op, Fixed(Value::Int(*imm)))?
                        .term()?,
                    rest,
                ),
                _ => {
                    let lhs = source(value)?;
                    let (expr, tail) = match rest {
                        [BinOpInt { op, imm }, tail @ ..] => {
                            (lhs.calc(*op, Fixed(Value::Int(*imm)))?, tail)
                        }
                        [BinOpConst { op, index }, tail @ ..] => {
                            (lhs.calc(*op, source(&Const(*index))?)?, tail)
                        }
                        [BinOpLocal { op, local }, tail @ ..] => {
                            (lhs.calc(*op, source(&GetLocal(*local))?)?, tail)
                        }
                        _ => (lhs, rest),
                    };
                    (expr.term()?, tail)
                }
            };
            let [SetProp(prop), tail @ ..] = rest else {
                return None;
            };
            let key = self.f.func.key_at(*prop)?;
            if !writable_number(obj, key) {
                return None;
            }
            if let Some(slot) = inline.get_mut(count) {
                *slot = Some((obj, key, term));
            } else {
                extra.push((obj, key, term));
            }
            count += 1;
            code = tail;
        }
        if count == 0 || !code.is_empty() {
            return None;
        }
        let end = self.reserve(ctx, 0, false)?;
        for (obj, key, term) in inline.into_iter().flatten().chain(extra) {
            obj.borrow_mut().props_mut().get_mut(key).unwrap().value =
                PropValue::Value(Value::number(term.value(end - 1)));
        }
        Some(self.done(end))
    }

    /// A new plain object bound to an uncaptured local. Its fields may be
    /// initialized or deleted, but no user callback can receive the object.
    /// Leave a fully funded iteration to materialize the final binding.
    fn records(&self, ctx: &mut Context) -> Option<ResultRow> {
        let [NewObject | ObjectLiteral(_), mut_tail @ ..] = self.body else {
            return None;
        };
        let mut tail = mut_tail;
        let simple = |i: &Instr| {
            matches!(
                i,
                Int(_) | Const(_) | True | False | Null | Undefined | GetLocal(_)
            )
        };
        while let [value, DefineField(key), rest @ ..] = tail {
            if !simple(value) || !matches!(self.f.func.key_at(*key)?, PropKey::Str(_)) {
                return None;
            }
            tail = rest;
        }
        let [SetLocal(slot), rest @ ..] = tail else {
            return None;
        };
        if *slot == self.index
            || Some(*slot) == self.bound
            || mut_tail[..mut_tail.len() - tail.len()]
                .iter()
                .any(|ins| local(ins) == Some(*slot))
        {
            return None;
        }
        let mut tail = rest;
        while !tail.is_empty() {
            match tail {
                [GetLocal(k), v, SetProp(prop), rest @ ..]
                    if k == slot && simple(v) && local(v) != Some(*slot) =>
                {
                    let key = self.f.func.key_at(*prop)?;
                    if !matches!(key, PropKey::Str(_)) {
                        return None;
                    }
                    if let Some(proto) = &ctx.intrinsics.object_prototype {
                        if !fresh_field(proto, key, 1) {
                            return None;
                        }
                    }
                    tail = rest
                }
                [GetLocal(k), DeleteProp(prop), Pop, rest @ ..] if k == slot => {
                    self.f.func.key_at(*prop)?;
                    tail = rest
                }
                _ => return None,
            }
        }
        Some(self.done(self.reserve(ctx, 0, true)?))
    }

    fn assign_number(
        &self,
        ctx: &mut Context,
        obj: &Gc<JsObject>,
        key: &PropKey,
        op: BinKind,
        rhs: f64,
        extra: u64,
    ) -> Option<ResultRow> {
        if !writable_number(obj, key) {
            return None;
        }
        let mut b = obj.try_borrow_mut().ok()?;
        let field = b.props_mut().get_mut(key)?;
        let mut n = field.as_data()?.as_f64()?;
        let end = self.reserve(ctx, extra, false)?;
        for _ in self.first..end {
            n = binary(op, n, rhs)
        }
        field.value = PropValue::Value(Value::number(n));
        Some(self.done(end))
    }

    /// Skipping a balanced push/pop requires proving the missing slot has
    /// neither an inherited setter nor a read-only property. A hole, proxy
    /// or custom method re-enters normal array operations.
    fn append(&self, ctx: &mut Context) -> Option<ResultRow> {
        use crate::builtins::array;
        let [GetLocalProp {
            local: base,
            key,
            keep: true,
        }, args @ ..] = self.body
        else {
            return None;
        };
        let mut expr = [(BinKind::Add, 0); 8];
        let mut count = 0;
        let mut rest = args;
        match rest {
            [LocalBinOpInt { op, left, imm }, tail @ ..] if *left == self.index => {
                expr[0] = (*op, *imm);
                count = 1;
                rest = tail;
            }
            [arg, tail @ ..] if local(arg)? == self.index => rest = tail,
            _ => return None,
        }
        while let [BinOpInt { op, imm }, tail @ ..] = rest {
            *expr.get_mut(count)? = (*op, *imm);
            count += 1;
            rest = tail
        }
        let [CallMethod(1), Pop, tail @ ..] = rest else {
            return None;
        };
        let src = GetLocal(*base);
        self.method(&src, *key, array::push)?;
        let cap = match tail {
            [] => usize::MAX,
            [GetLocalProp {
                local: a,
                key: h,
                keep: false,
            }, Int(max), BranchCmp {
                op: CmpOp::Gt,
                on_true: false,
                target,
            }, GetLocalProp {
                local: b,
                key: p,
                keep: true,
            }, CallMethod(0), Pop]
                if a == base
                    && b == base
                    && *max >= 0
                    && *target as usize == self.start + self.body.len()
                    && matches!(self.f.func.key_at(*h)?,PropKey::Str(k) if k.eq_str("length")) =>
            {
                self.method(&src, *p, array::pop)?;
                *max as usize
            }
            _ => return None,
        };
        let mut b = self.local(&src)?.as_object()?.try_borrow_mut().ok()?;
        if !b.is_extensible() || b.class != ClassId::Array {
            return None;
        }
        let a = b.array()?;
        let len = a.elements.len();
        if !a.dense || !a.length_writable || len != a.length as usize || len > 1048576 {
            return None;
        }
        let free = cap.saturating_sub(len).min(self.remaining as usize);
        let last = len + free.min(self.remaining as usize - 1);
        let mut parent = b.proto().cloned();
        for _ in 0..8 {
            let Some(p) = parent.take() else { break };
            let proto = p.try_borrow().ok()?;
            if !matches!(
                (&proto.class, &proto.data),
                (ClassId::Object, ObjectData::None) | (ClassId::Array, ObjectData::Array(_))
            ) || (len..=last).any(|i| proto.has_own(&PropKey::Index(i as u32)))
            {
                return None;
            }
            parent = proto.proto().cloned();
        }
        if parent.is_some() {
            return None;
        }
        guard(ctx, 1)?;
        let full = self.control + self.body.len() as u64;
        let short = if tail.is_empty() { full } else { full - 3 };
        let add = (free as u64).min(ctx.available_steps(short));
        let cost = add * short;
        let more = if add == free as u64 {
            (self.remaining - add).min((ctx.available_steps(1) - cost) / full)
        } else {
            0
        };
        if add + more < 3 || !ctx.tick_precharged(cost + more * full) {
            return None;
        }
        let data = b.array_mut().unwrap();
        data.elements
            .extend((self.first..self.first + add as i32).map(|i| {
                let mut val = i as f64;
                for &(op, k) in &expr[..count] {
                    val = binary(op, val, k as f64);
                }
                Value::number(val)
            }));
        data.length = data.elements.len() as u32;
        Some(self.done(self.first + (add + more) as i32))
    }

    pub(super) fn updates(&self, ctx: &mut Context) -> Option<ResultRow> {
        match self.body {
            // A boolean consumer cannot observe the result array. The actual
            // builtin must resolve through data properties on every budget slice.
            [GetLocalProp {
                local: receiver,
                key,
                keep: true,
            }, input, CallMethod(1), JumpIfFalse(skip), StepLocal { local: slot, up }]
                if *skip as usize == self.start + self.body.len()
                    && *slot != self.index
                    && self.bound != Some(*slot) =>
            {
                let base = &self.f.locals[*receiver as usize];
                let Value::Str(text) = self.local(input)? else {
                    return None;
                };
                let method = plain(base, self.f.func.key_at(*key)?)?;
                let target = method.as_object()?.try_borrow().ok()?;
                let ObjectData::Function(FunctionData::Native { func, .. }) = &target.data else {
                    return None;
                };
                if *func as usize != crate::builtins::regexp::exec as *const () as usize
                    && *func as usize != crate::builtins::regexp::test as *const () as usize
                {
                    return None;
                }
                let b = base.as_object()?.try_borrow().ok()?;
                let ObjectData::RegExp(re) = &b.data else {
                    return None;
                };
                let flags = crate::regexp::Flags::parse(&re.flags).ok()?;
                let index_key = PropKey::from_string(&ctx.intern("lastIndex"));
                if flags.global
                    || flags.sticky
                    || text.len() > 256
                    || !b.props().get(&index_key)?.as_data()?.is_number()
                {
                    return None;
                }
                guard(ctx, 1)?;
                let found = crate::regexp::exec(re.program.as_ref()?, text, 0).is_some();
                if !found {
                    return Some(self.done(self.reserve_cost(ctx, self.control + 4, false)?));
                }
                let mut n = self.f.locals[*slot as usize].as_f64()?;
                let end = self.reserve(ctx, 0, false)?;
                for _ in self.first..end {
                    n += if *up { 1. } else { -1. }
                }
                Some((*slot, end, n))
            }
            [GetLocalProp { keep: true, .. }, LocalBinOpInt { .. }, .., CallMethod(1), Pop] => {
                self.append(ctx)
            }
            [GetLocalProp { keep: true, .. }, _, CallMethod(1), Pop, ..]
                if self.body.len() > 4 || local(&self.body[1]).is_some() =>
            {
                self.append(ctx)
            }
            [NewObject | ObjectLiteral(_), ..] => self.records(ctx),
            [_, _, SetProp(_), ..]
            | [_, _, BinOpInt { .. } | BinOpLocal { .. } | BinOpConst { .. }, SetProp(_), ..] => {
                self.stores(ctx)
            }
            [GetGlobal(a), BinOpInt { op, imm }, SetGlobal(b)] if a == b => {
                let key @ PropKey::Str(name) = self.f.func.key_at(*a)? else {
                    return None;
                };
                if ctx.has_global_lexical(name) {
                    return None;
                }
                self.assign_number(ctx, &ctx.global(), key, *op, *imm as f64, 0)
            }
            [read, Call(0), Pop] => {
                let func = self.local(read)?.as_object()?.try_borrow().ok()?;
                let ObjectData::Function(FunctionData::Script {
                    closure,
                    ctor: CtorKind::None | CtorKind::Constructor,
                }) = &func.data
                else {
                    return None;
                };
                if !leaf_eligible(&closure.func) || !closure.with_scopes.is_empty() {
                    return None;
                }
                let [GetUpvalue(a) | GetUpvalueChecked(a), ToNumeric, Step(up), SetUpvalue(b) | SetUpvalueChecked(b), ReturnUndefined] =
                    closure.func.code.as_slice()
                else {
                    return None;
                };
                if a != b {
                    return None;
                }
                let mut cell = closure.upvalues.get(*a as usize)?.try_borrow_mut().ok()?;
                let mut n = cell.value.as_f64()?;
                guard(ctx, 1)?;
                let end = self.reserve(ctx, 5, false)?;
                let delta = if *up { 1. } else { -1. };
                for _ in self.first..end {
                    n += delta
                }
                cell.value = Value::number(n);
                Some(self.done(end))
            }
            [GetLocalProp {
                local,
                key,
                keep: true,
            }, Int(delta), CallMethod(1), Pop] => {
                let base = self.f.locals.get(*local as usize)?;
                let callee = plain(base, self.f.func.key_at(*key)?)?;
                let b = callee.as_object()?.try_borrow().ok()?;
                let ObjectData::Function(FunctionData::Script {
                    closure,
                    ctor: CtorKind::None | CtorKind::Constructor,
                }) = &b.data
                else {
                    return None;
                };
                if !leaf_eligible(&closure.func)
                    || closure.captured_this.is_some()
                    || !closure.with_scopes.is_empty()
                {
                    return None;
                }
                let [BindArgument { arg: 0, local: arg }, This, Dup, GetProp(x), BinOpLocal { op, local: slot }, SetProp(y), tail @ ..] =
                    closure.func.code.as_slice()
                else {
                    return None;
                };
                if arg != slot
                    || x != y
                    || !(matches!(tail, [ReturnUndefined])
                        || matches!(tail,[This,GetProp(z),Return] if z==x))
                {
                    return None;
                }
                guard(ctx, 1)?;
                self.assign_number(
                    ctx,
                    base.as_object()?,
                    closure.func.key_at(*x)?,
                    *op,
                    *delta as f64,
                    (7 + tail.len()) as u64,
                )
            }
            [BranchCmpLocals {
                a,
                b,
                op,
                on_true,
                target,
            }, StepLocal { local, up }]
                if *target as usize == self.start + 2
                    && ![*a, *b, self.index].contains(local)
                    && self.bound != Some(*local)
                    && *a != self.index
                    && *b != self.index =>
            {
                let (Value::Str(l), Value::Str(r)) =
                    (&self.f.locals[*a as usize], &self.f.locals[*b as usize])
                else {
                    return None;
                };
                let ordered = match op {
                    CmpOp::Lt => l < r,
                    CmpOp::Le => l <= r,
                    CmpOp::Gt => l > r,
                    CmpOp::Ge => l >= r,
                    _ => return None,
                };
                if ordered == *on_true {
                    return Some(self.done(self.reserve_cost(ctx, self.control + 1, false)?));
                }
                let mut v = self.f.locals[*local as usize].as_f64()?;
                let end = self.reserve(ctx, 0, false)?;
                for _ in self.first..end {
                    v += if *up { 1. } else { -1. }
                }
                Some((*local, end, v))
            }
            _ => None,
        }
    }
}
