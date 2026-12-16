//! Dense array traversals and non-escaping Float32 transfers. Method identity,
//! bounds and storage ownership are revalidated at every entry.
use super::*;
use crate::builtins::{array, typedarray as ta};
use crate::object::NativeFn;
use ta::ElementType;

struct Span {
    buffer: Gc<JsObject>,
    offset: usize,
    len: usize,
}
impl Span {
    fn new(v: &Value, data: bool) -> Option<Self> {
        let obj = v.as_object()?.try_borrow().ok()?;
        let ObjectData::View(view) = &obj.data else {
            return None;
        };
        if obj.class
            != if data {
                ClassId::DataView
            } else {
                ClassId::Float32Array
            }
        {
            return None;
        }
        let storage = view.buffer.try_borrow().ok()?;
        let ObjectData::Buffer(buf) = &storage.data else {
            return None;
        };
        if buf.immutable || buf.shared || buf.detached {
            return None;
        }
        let len = Context::view_len(view, buf, ElementType::Float32);
        Some(Self {
            buffer: view.buffer.clone(),
            offset: view.byte_offset,
            len,
        })
    }
    fn with<R>(&self, apply: impl FnOnce(&mut [u8]) -> Option<R>) -> Option<R> {
        let mut b = self.buffer.try_borrow_mut().ok()?;
        let ObjectData::Buffer(buf) = &mut b.data else {
            return None;
        };
        apply(buf.bytes.get_mut(self.offset..)?.get_mut(..self.len * 4)?)
    }
}
impl Region<'_> {
    pub(super) fn method(&self, src: &Instr, k: u32, expected: NativeFn) -> Option<i32> {
        let mut cur = self.local(src)?.as_object()?.clone();
        let key = self.f.func.key_at(k)?;
        let PropKey::Str(_) = key else { return None };
        for _ in 0..8 {
            let next = {
                let b = cur.try_borrow().ok()?;
                if !matches!(
                    b.data,
                    ObjectData::None
                        | ObjectData::Array(_)
                        | ObjectData::View(_)
                        | ObjectData::Map(_)
                ) {
                    return None;
                }
                if let Some(p) = b.props().get(key) {
                    let PropValue::Value(v) = &p.value else {
                        return None;
                    };
                    let func = v.as_object()?.try_borrow().ok()?;
                    let ObjectData::Function(FunctionData::Native { func, magic, .. }) = &func.data
                    else {
                        return None;
                    };
                    return (*func as usize == expected as usize).then_some(*magic);
                }
                b.proto()?.clone()
            };
            cur = next;
        }
        None
    }
    pub(super) fn numbers(&self, src: &Instr, ctx: &Context, iteration: bool) -> Option<Vec<f64>> {
        let b = self.local(src)?.as_object()?.try_borrow().ok()?;
        let a = b.array()?;
        if b.class != ClassId::Array
            || !a.dense
            || a.length as usize != a.elements.len()
            || a.length > 128
            || a.length == 0
            || (iteration && !array::standard_iteration(ctx, &b))
        {
            return None;
        }
        a.elements.iter().map(Value::as_f64).collect()
    }
    /// A numeric list written at a periodic stride and immediately read
    /// back. For disjoint records only the final store per slot escapes.
    /// The selected lane still rounds to Float32 before each addition.
    fn strided_store(&self, ctx: &mut Context) -> Option<ResultRow> {
        let [array, Dup, GetProp(method), NewArray, items @ .., counter, BinOpInt {
            op: BinKind::Mod,
            imm: period,
        }, BinOpInt {
            op: BinKind::Mul,
            imm: stride,
        }, CallMethod(2), Pop, acc, read, Int(width), source, BinOpInt {
            op: BinKind::Mod,
            imm: cycle,
        }, Mul, BinOpInt {
            op: BinKind::Add,
            imm: offset,
        }, GetPropDyn, Add, SetLocal(dest)] = self.body
        else {
            return None;
        };
        if local(array)? != local(read)?
            || local(counter)? != self.index
            || local(source)? != self.index
            || period != cycle
            || stride != width
            || !(1..=128).contains(stride)
            || !(1..=128).contains(period)
            || *offset < 0
        {
            return None;
        }
        let mut sum = self.start(acc, *dest)?;
        self.method(array, *method, ta::ta_set)?;
        let span = Span::new(self.local(array)?, false)?;
        if span.len < (*stride * *period) as usize {
            return None;
        }
        let input = |ins: &Instr| -> Option<Option<f64>> {
            match *ins {
                Int(x) => Some(Some(x as f64)),
                Const(id) => Some(Some(self.f.func.constants.get(id as usize)?.as_f64()?)),
                _ if local(ins)? == self.index => Some(None),
                _ if local(ins)? != *dest => Some(Some(self.local(ins)?.as_f64()?)),
                _ => None,
            }
        };
        type Lane = (Option<f64>, Option<(BinKind, Option<f64>)>);
        let mut lanes: Vec<Lane> = Vec::new();
        let mut rest = items;
        while let Some((head, tail)) = rest.split_first() {
            let x = input(head)?;
            let (expr, next) = match tail {
                [ArrayPush, r @ ..] => (None, r),
                [BinOpInt { op, imm }, ArrayPush, r @ ..] => (Some((*op, Some(*imm as f64))), r),
                [BinOpConst { op, index }, ArrayPush, r @ ..] => (
                    Some((
                        *op,
                        Some(self.f.func.constants.get(*index as usize)?.as_f64()?),
                    )),
                    r,
                ),
                [BinOpLocal { op, local: k }, ArrayPush, r @ ..] => {
                    (Some((*op, input(&GetLocal(*k))?)), r)
                }
                _ => return None,
            };
            lanes.push((x, expr));
            rest = next;
        }
        if lanes.len() > *stride as usize {
            return None;
        }
        let selected = *lanes.get(*offset as usize)?;
        let eval = |(x, expr): Lane, i: i32| {
            let x = x.unwrap_or(i as f64);
            match expr {
                None => x as f32,
                Some((op, y)) => binary(op, x, y.unwrap_or(i as f64)) as f32,
            }
        };
        guard(ctx, 1)?;
        span.with(|bytes| {
            let end = self.reserve(ctx, 0, false)?;
            for i in self.first..end {
                sum += eval(selected, i) as f64
            }
            for i in self.first.max(end - period)..end {
                let pos = ((i % period) * stride) as usize;
                for (j, &lane) in lanes.iter().enumerate() {
                    let off = (pos + j) * 4;
                    bytes[off..off + 4].copy_from_slice(&eval(lane, i).to_le_bytes());
                }
            }
            count_event!("strided_transfer");
            Some((*dest, end, sum))
        })
    }
    pub(super) fn transfer(&self, ctx: &mut Context) -> Option<ResultRow> {
        if matches!(self.body, [_, Dup, GetProp(_), NewArray, ..]) {
            if let Some(row) = self.strided_store(ctx) {
                return Some(row);
            }
        }
        match self.body {
            [ind, BinOpInt {
                op: BinKind::BitAnd,
                imm: mask,
            }, InitLocal(tmp), array, key, expr @ .., SetPropDyn, a, base, k, GetPropDyn, Add, SetLocal(acc)]
                if local(ind)? == self.index
                    && local(array)? == local(base)?
                    && local(key)? == *tmp
                    && local(k)? == *tmp
                    && ![self.index, *acc, local(array)?].contains(tmp)
                    && self.bound != Some(*tmp)
                    && (0..4096).contains(mask) =>
            {
                // The address is invariant between the write and its read.
                // Keep the actual rounded element as the accumulator operand.
                let item = self.local(array)?;
                let mut sum = self.start(a, *acc)?;
                let end = match expr {
                    [src, j, GetPropDyn, BinOpConst {
                        op: BinKind::Mul,
                        index,
                    }, x, Add]
                        if local(src)? == local(array)?
                            && local(j)? == *tmp
                            && local(x)? == self.index =>
                    {
                        let scale = self.f.func.constants.get(*index as usize)?.as_f64()?;
                        let span = Span::new(item, false)?;
                        if span.len <= *mask as usize {
                            return None;
                        }
                        span.with(|bytes| {
                            let end = self.reserve(ctx, 0, false)?;
                            for i in self.first..end {
                                let pos = (i & mask) as usize * 4;
                                let slot = &mut bytes[pos..pos + 4];
                                let old = f32::from_le_bytes(slot[..].try_into().unwrap());
                                let next = (old as f64 * scale + i as f64) as f32;
                                slot.copy_from_slice(&next.to_le_bytes());
                                sum += next as f64;
                            }
                            Some(end)
                        })?
                    }
                    [Int(offset), Int(scale), GetGlobal(g), Dup, GetProp(method), x, CallMethod(1), Mul, Add]
                        if local(x)? == self.index =>
                    {
                        let magic =
                            crate::vm::registers::intrinsic(ctx, &self.f.func, *g, *method)?;
                        guard(ctx, 1)?;
                        let obj = item.as_object()?.try_borrow().ok()?;
                        let ObjectData::View(view) = &obj.data else {
                            return None;
                        };
                        if obj.class != ClassId::Uint8ClampedArray {
                            return None;
                        }
                        let mut data = view.buffer.try_borrow_mut().ok()?;
                        let ObjectData::Buffer(buf) = &mut data.data else {
                            return None;
                        };
                        if buf.detached
                            || buf.shared
                            || buf.immutable
                            || Context::view_len(view, buf, ElementType::Uint8Clamped)
                                <= *mask as usize
                        {
                            return None;
                        }
                        let bytes = buf.bytes.get_mut(view.byte_offset..)?;
                        let end = self.reserve(ctx, 0, false)?;
                        for i in self.first..end {
                            let n = number::unary_numeric(i as f64, magic);
                            let next = ta::clamp_u8(*offset as f64 + *scale as f64 * n);
                            bytes[(i & mask) as usize] = next;
                            sum += next as f64;
                        }
                        end
                    }
                    _ => return None,
                };
                self.write.set(Some((*tmp, ((end - 1) & mask) as f64)));
                count_event!("indexed_feedback");
                Some((*acc, end, sum))
            }
            [a, src, Dup, GetProp(k), x, BinOpInt {
                op: BinKind::BitAnd,
                imm: mask,
            }, CallMethod(1), Int(offset), GetPropDyn, Add, SetLocal(acc)]
                if local(x)? == self.index && *offset >= 0 && (0..=4095).contains(mask) =>
            {
                self.method(src, *k, ta::ta_subarray)?;
                let mut sum = self.start(a, *acc)?;
                let receiver = self.local(src)?;
                let span = Span::new(receiver, false)?;
                if (*offset as usize + *mask as usize) >= span.len {
                    return None;
                }
                let id = ElementType::all()
                    .iter()
                    .position(|ty| *ty == ElementType::Float32)?;
                if !ordinary_species(
                    ctx,
                    receiver,
                    ctx.intrinsics.typed_array_constructors.get(id)?,
                ) {
                    return None;
                }
                guard(ctx, 2)?;
                span.with(|bytes| {
                    let end = self.reserve(ctx, 0, false)?;
                    let read = |i: i32| {
                        let j = (*offset + (i & mask)) as usize * 4;
                        f32::from_le_bytes(bytes[j..j + 4].try_into().unwrap()) as f64
                    };
                    let period = (*mask + 1) as usize;
                    let count = (end - self.first) as usize;
                    if period.is_power_of_two() && period <= 64 && count >= 2 * period {
                        let mut buf = [0.; 64];
                        let part = &mut buf[..period];
                        for (k, v) in part.iter_mut().enumerate() {
                            *v = read(self.first + k as i32)
                        }
                        let cycles = count / period;
                        if count <= 1 << 20
                            && sum.abs() <= (1u64 << 51) as f64
                            && sum as i64 as f64 == sum
                            && sum.to_bits() != (-0f64).to_bits()
                            && part.iter().all(|x| *x as i32 as f64 == *x)
                        {
                            sum += cycles as f64 * part.iter().sum::<f64>()
                        } else {
                            for _ in 0..cycles {
                                for &x in part.iter() {
                                    sum += x
                                }
                            }
                        }
                        for &x in &part[..count % period] {
                            sum += x
                        }
                    } else {
                        for i in self.first..end {
                            sum += read(i);
                        }
                    }
                    Some((*acc, end, sum))
                })
            }
            [base, Dup, GetProp(p), x, CallMethod(1), Pop, a, r, Dup, GetProp(q), CallMethod(0), Add, SetLocal(acc)]
                if local(base)? == local(r)? && local(x)? == self.index =>
            {
                self.method(base, *p, array::push)?;
                self.method(base, *q, array::pop)?;
                let b = self.local(base)?.as_object()?.try_borrow().ok()?;
                let arr = b.array()?;
                if !b.is_extensible()
                    || b.class != ClassId::Array
                    || !arr.length_writable
                    || !arr.dense
                    || arr.length as usize != arr.elements.len()
                    || arr.length == u32::MAX
                    || descriptor(self.local(base)?, &PropKey::Index(arr.length))?.is_some()
                {
                    return None;
                }
                guard(ctx, 1)?;
                let mut sum = self.start(a, *acc)?;
                let end = self.reserve(ctx, 0, false)?;
                for i in self.first..end {
                    sum += i as f64
                }
                Some((*acc, end, sum))
            }
            [base, IterStart, PushFinally(clean), IterNext(done), InitLocal(slot), a, x, Add, SetLocal(acc), Jump(retry), PopCatch, IterClose, Jump(out), IterClose, FinallyEnd] =>
            {
                let start = self.start as u32;
                if *clean != start + 13
                    || *done != start + 10
                    || *retry != start + 3
                    || *out != start + 15
                    || local(x)? != *slot
                    || *slot == self.index
                    || self.bound == Some(*slot)
                    || slot == acc
                    || local(base)? == *slot
                {
                    return None;
                }
                let mut sum = self.start(a, *acc)?;
                let values = self.numbers(base, ctx, true)?;
                let n = self
                    .remaining
                    .min(ctx.available_steps(self.control + 7 + 7 * values.len() as u64));
                if n < 3 || !ctx.tick_precharged(n * (self.control + 7 + 7 * values.len() as u64)) {
                    return None;
                }
                for _ in 0..n {
                    for x in &values {
                        sum += x
                    }
                }
                self.write.set(Some((*slot, values[values.len() - 1])));
                Some((*acc, self.first + n as i32, sum))
            }
            [base, Dup, GetProp(p), Closure(c), CallMethod(1), Pop] => {
                if self.method(base, *p, array::iterative)? != array::FOR_EACH {
                    return None;
                }
                let cb = self.f.func.children.get(*c as usize)?;
                let [crate::bytecode::Capture::Local(k)] = cb.captures.as_slice() else {
                    return None;
                };
                let [BindArgument { arg: 0, local: x }, GetUpvalue(0) | GetUpvalueChecked(0), BinOpLocal {
                    op: BinKind::Add,
                    local: y,
                }, Dup, SetUpvalue(0) | SetUpvalueChecked(0), Return] = cb.code.as_slice()
                else {
                    return None;
                };
                if x != y || !leaf_eligible(cb) {
                    return None;
                }
                let values = self.numbers(base, ctx, false)?;
                let mut cell = self.f.boxes.get(*k as usize)?.try_borrow_mut().ok()?;
                let mut sum = cell.value.as_f64()?;
                guard(ctx, 2)?;
                let end = self.reserve(ctx, 7 * values.len() as u64, false)?;
                for _ in self.first..end {
                    for x in &values {
                        sum += x
                    }
                }
                cell.value = Value::number(sum);
                Some((self.index, end, end as f64))
            }
            [dest, x, BinOpInt {
                op: BinKind::BitAnd,
                imm: mask,
            }, v, SetPropDyn, a, r, y, BinOpInt {
                op: BinKind::BitAnd,
                imm: m,
            }, GetPropDyn, Add, SetLocal(acc)]
                if mask == m
                    && (0..=4095).contains(mask)
                    && local(x)? == self.index
                    && local(y)? == self.index
                    && local(v)? == self.index =>
            {
                let dst = Span::new(self.local(dest)?, false)?;
                let src = Span::new(self.local(r)?, false)?;
                if !Gc::ptr_eq(&dst.buffer, &src.buffer)
                    || dst.offset != src.offset
                    || dst.len.min(src.len) <= *mask as usize
                {
                    return None;
                }
                let mut sum = self.start(a, *acc)?;
                dst.with(|span| {
                    let end = self.reserve(ctx, 0, false)?;
                    for i in self.first..end {
                        let k = (i & mask) as usize * 4;
                        span[k..k + 4].copy_from_slice(&(i as f32).to_le_bytes());
                        sum += i as f32 as f64;
                    }
                    Some((*acc, end, sum))
                })
            }
            [dest, Dup, GetProp(p), Int(pos), u, x, Add, True, CallMethod(3), Pop, a, r, Dup, GetProp(q), Int(at), True, CallMethod(2), Add, SetLocal(acc)]
                if pos == at
                    && local(dest)? == local(r)?
                    && local(x)? == self.index
                    && local(u)? != *acc =>
            {
                let setter = self.method(dest, *p, ta::dv_set)?;
                let getter = self.method(dest, *q, ta::dv_get)?;
                if setter != getter || ta::DV_TYPES.get(setter as usize)?.0 != ElementType::Float32
                {
                    return None;
                }
                let dst = Span::new(self.local(dest)?, true)?;
                let mut sum = self.start(a, *acc)?;
                let base = self.local(u)?.as_f64()?;
                guard(ctx, 1)?;
                dst.with(|span| {
                    let bytes = span.get_mut(usize::try_from(*pos).ok()?..)?.get_mut(..4)?;
                    let end = self.reserve(ctx, 0, false)?;
                    for i in self.first..end {
                        sum += (base + i as f64) as f32 as f64
                    }
                    bytes.copy_from_slice(&((base + (end - 1) as f64) as f32).to_le_bytes());
                    Some((*acc, end, sum))
                })
            }
            [prefix @ .., CallMethod(1), Pop, a, r, Int(at), GetPropDyn, Add, SetLocal(acc)] => {
                let mut sum = self.start(a, *acc)?;
                let dst = Span::new(self.local(r)?, false)?;
                let at = usize::try_from(*at).ok()?;
                let apply = |ctx: &mut Context, words: &mut [u8], position: usize| {
                    if at != position || words.len() > dst.len * 4 || position >= words.len() / 4 {
                        return None;
                    }
                    guard(ctx, 1)?;
                    dst.with(|span| {
                        let end = self.reserve(ctx, 0, false)?;
                        for i in self.first..end {
                            sum += i as f32 as f64
                        }
                        words[position * 4..position * 4 + 4]
                            .copy_from_slice(&((end - 1) as f32).to_le_bytes());
                        span[..words.len()].copy_from_slice(words);
                        Some((*acc, end, sum))
                    })
                };
                let mut apply = apply;
                match prefix {
                    [s, Int(k), x, SetPropDyn, d, Dup, GetProp(p), t]
                        if local(s)? == local(t)?
                            && local(x)? == self.index
                            && local(d)? == local(r)? =>
                    {
                        self.method(d, *p, ta::ta_set)?;
                        let src = Span::new(self.local(s)?, false)?;
                        if src.len > 128 || Gc::ptr_eq(&src.buffer, &dst.buffer) {
                            return None;
                        }
                        src.with(|words| apply(ctx, words, usize::try_from(*k).ok()?))
                    }
                    [d, Dup, GetProp(p), NewArray, elems @ ..] if local(d)? == local(r)? => {
                        self.method(d, *p, ta::ta_set)?;
                        let mut words = Vec::new();
                        let mut position = None;
                        for chunk in elems.chunks(2) {
                            let [x, ArrayPush] = chunk else { return None };
                            let v = match x {
                                Int(n) => *n as f64,
                                Const(k) => self.f.func.constants.get(*k as usize)?.as_f64()?,
                                _ if local(x)? == self.index && position.is_none() => {
                                    position = Some(words.len() / 4);
                                    0.
                                }
                                _ if local(x)? != *acc => self.local(x)?.as_f64()?,
                                _ => return None,
                            };
                            words.extend_from_slice(&(v as f32).to_le_bytes());
                        }
                        apply(ctx, &mut words, position?)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// A projection through a derived built-in requires the realm's original
/// constructor and unmodified species getter. Never call an accessor here.
pub(in crate::vm) fn ordinary_species(ctx: &Context, src: &Value, expected: &Gc<JsObject>) -> bool {
    let Some(o) = src.as_object() else {
        return false;
    };
    let key = PropKey::Str(ctx.names.constructor.clone());
    let c = {
        let b = o.borrow();
        if b.props().contains(&key) {
            return false;
        }
        let Some(proto) = b.proto() else { return false };
        let Some(Some(PropValue::Value(Value::Object(c)))) =
            descriptor(&Value::Object(proto.clone()), &key)
        else {
            return false;
        };
        c
    };
    if !Gc::ptr_eq(&c, expected) {
        return false;
    }
    let sym = PropKey::Sym(ctx.well_known.get(WellKnownSymbol::Species).clone());
    let Some(Some(PropValue::Accessor(a))) = descriptor(&Value::Object(c), &sym) else {
        return false;
    };
    let Some(Value::Object(o)) = a.get else {
        return false;
    };
    let b = o.borrow();
    matches!(&b.data,ObjectData::Function(FunctionData::Native{func,..}) if *func as usize==crate::builtins::species_self as *const ()as usize)
}
