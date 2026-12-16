//! Transactional loop effects. Validate descriptors, bindings, and aliases
//! before charging instructions. No user code or poll occurs during a batch.
use super::*;
use Instr::*;
mod callbacks;
mod nested;
mod reads;
mod storage;
mod updates;
pub(super) use callbacks::closed;
mod transfer;
pub(in crate::vm) use transfer::ordinary_species;

pub(super) struct Region<'a> {
    pub f: &'a Frame,
    pub index: u16,
    pub start: usize,
    pub control: u64,
    pub bound: Option<u16>,
    pub first: i32,
    pub remaining: u64,
    pub body: &'a [Instr],
    pub write: core::cell::Cell<Option<(u16, f64)>>,
}
type ResultRow = (u16, i32, f64);
impl Region<'_> {
    fn local(&self, ins: &Instr) -> Option<&Value> {
        let k = local(ins)?;
        if k == self.index {
            return None;
        }
        self.f.locals.get(k as usize)
    }
    fn start(&self, read: &Instr, write: u16) -> Option<f64> {
        if local(read)? != write || self.bound == Some(write) {
            return None;
        }
        self.local(read)?.as_f64()
    }
    fn reserve(&self, ctx: &mut Context, extra: u64, tail: bool) -> Option<i32> {
        let cost = self.body.len() as u64 + self.control + extra;
        self.reserve_cost(ctx, cost, tail)
    }
    fn reserve_cost(&self, ctx: &mut Context, cost: u64, tail: bool) -> Option<i32> {
        let n = self
            .remaining
            .min(ctx.available_steps(cost))
            .checked_sub(tail as u64)?;
        if n < 3 || !ctx.tick_precharged(n * cost) {
            return None;
        }
        Some(self.first + n as i32)
    }

    /// Resolve a string read once for a guarded, periodic gather. A
    /// replacement, getter, missing unit or unsupported operation goes to
    /// the original call path. No method reference survives the budget poll.
    fn text_sum(&self, ctx: &mut Context) -> Option<ResultRow> {
        let mut modulo = false;
        let counter = GetLocal(self.index);
        let (call, end_index) = match self.body {
            [a, GetLocalProp {
                local: slot,
                key,
                keep: true,
            }, LocalBinOpInt { op, left, imm }, CallMethod(1), Add, SetLocal(dst)]
                if *left == self.index && matches!(op, BinKind::BitAnd | BinKind::Mod) =>
            {
                modulo = matches!(op, BinKind::Mod);
                let mask = if modulo { imm.checked_sub(1)? } else { *imm };
                (
                    (
                        a,
                        self.f.locals.get(*slot as usize)?,
                        *key,
                        &counter,
                        mask,
                        BinKind::Add,
                        *dst,
                    ),
                    None,
                )
            }
            [a, b, Dup, GetProp(k), i, BinOpInt {
                op: BinKind::BitAnd,
                imm,
            }, Int(end), CallMethod(2), GetProp(prop), Add, SetLocal(to)]
                if matches!(self.f.func.key_at(*prop)?, PropKey::Str(s) if s.eq_str("length")) =>
            {
                (
                    (a, self.local(b)?, *k, i, *imm, BinKind::Add, *to),
                    Some(*end),
                )
            }
            _ => (
                match self.body {
                    [a, b, Dup, GetProp(k), i, BinOpInt {
                        op: BinKind::BitAnd,
                        imm,
                    }, CallMethod(1), op, SetLocal(to)] => {
                        (a, self.local(b)?, *k, i, *imm, bin_kind(op)?, *to)
                    }
                    [a, GetLocalProp {
                        local,
                        key,
                        keep: true,
                    }, i, BinOpInt {
                        op: BinKind::BitAnd,
                        imm,
                    }, CallMethod(1), op, SetLocal(to)] => (
                        a,
                        self.f.locals.get(*local as usize)?,
                        *key,
                        i,
                        *imm,
                        bin_kind(op)?,
                        *to,
                    ),
                    _ => return None,
                },
                None,
            ),
        };
        let (read, base, key, index, mask, kind, target) = call;
        if !matches!(kind, BinKind::Add) || local(index)? != self.index || !(0..=31).contains(&mask)
        {
            return None;
        }
        let mut sum = self.start(read, target)?;
        let Value::Str(s) = base else { return None };
        if end_index.is_none() && mask as usize >= s.len() {
            return None;
        }
        let key = self.f.func.key_at(key)?;
        if !matches!(key,PropKey::Str(name) if !name.eq_str("length")) {
            return None;
        }
        let proto = ctx
            .intrinsics
            .string_prototype
            .as_ref()?
            .try_borrow()
            .ok()?;
        let method = proto
            .props()
            .get(key)?
            .as_data()?
            .as_object()?
            .try_borrow()
            .ok()?;
        let ObjectData::Function(FunctionData::Native { func, .. }) = &method.data else {
            return None;
        };
        let point = *func as usize == string::code_point_at as *const () as usize;
        let end_index = if let Some(limit) = end_index {
            if *func as usize != string::slice as *const () as usize {
                return None;
            }
            Some(if limit < 0 {
                s.len().saturating_sub(limit.unsigned_abs() as usize)
            } else {
                s.len().min(limit as usize)
            })
        } else {
            if !point && *func as usize != string::char_code_at as *const () as usize {
                return None;
            }
            None
        };
        drop(method);
        drop(proto);
        guard(ctx, 1)?;
        let period = if modulo {
            mask as usize + 1
        } else {
            (mask as usize + 1).next_power_of_two()
        };
        let mut cycle = [0i64; 32];
        let mut stride = 0;
        for (k, slot) in cycle[..period].iter_mut().enumerate() {
            let i = if modulo {
                (self.first as usize + k) % period
            } else {
                (self.first as usize + k) & mask as usize
            };
            let raw = if let Some(end) = end_index {
                end.saturating_sub(i) as i64
            } else if point {
                s.code_point_at(i)?.0 as i64
            } else {
                s.unit(i) as i64
            };
            *slot = raw;
            stride += *slot;
        }
        let end = self.reserve(ctx, 0, false)?;
        let len = (end - self.first) as usize;
        // At most 2048 UTF-16 code points or lengths, each below 2^30.
        let skip = if sum.abs() <= 4503599627370496.
            && sum as i64 as f64 == sum
            && sum.to_bits() != (-0f64).to_bits()
        {
            sum += (stride * (len / period) as i64) as f64;
            len / period * period
        } else {
            0
        };
        for k in skip..len {
            sum += cycle[k % period] as f64;
        }
        count_event!("text_gather");
        Some((target, end, sum))
    }

    /// Repeated keys in a dense name table use the same property slot.
    /// The loop leaves one real iteration for the live string temporary.
    fn keyed_update(&self, ctx: &mut Context) -> Option<ResultRow> {
        let [names, i, BinOpInt {
            op: BinKind::Mod,
            imm: len,
        }, GetPropDyn, InitLocal(tmp), base, key, DupReference, GetPropDyn, operand, op, SetPropDyn, a, again, k, GetPropDyn, Add, SetLocal(acc)] =
            self.body
        else {
            return None;
        };
        if !(1..=16).contains(len)
            || local(i)? != self.index
            || local(operand)? != self.index
            || local(key)? != *tmp
            || local(k)? != *tmp
            || local(base)? != local(again)?
            || [self.index, *acc, local(base)?, local(names)?].contains(tmp)
            || self.bound == Some(*tmp)
        {
            return None;
        }
        let kind = crate::bytecode::bin_kind(op)?;
        let mut total = self.start(a, *acc)?;
        let keys = self.local(names)?.as_object()?.try_borrow().ok()?;
        let list = keys.array()?;
        if !list.dense || keys.class != ClassId::Array {
            return None;
        }
        let mut object = self.local(base)?.as_object()?.try_borrow_mut().ok()?;
        if object.class != ClassId::Object || !matches!(object.data, ObjectData::None) {
            return None;
        }
        let mut props = Vec::with_capacity(*len as usize);
        let mut slots = [0; 16];
        let mut data = [0.; 16];
        for (j, item) in list.elements.get(..*len as usize)?.iter().enumerate() {
            let Value::Str(name) = item else { return None };
            let key = PropKey::from_string(name);
            if let Some(p) = props.iter().position(|k| *k == key) {
                slots[j] = p;
                continue;
            }
            let p = object.props().get(&key)?;
            if !p.flags.writable() {
                return None;
            }
            let PropValue::Value(v) = &p.value else {
                return None;
            };
            slots[j] = props.len();
            data[props.len()] = v.as_f64()?;
            props.push(key)
        }
        let end = self.reserve(ctx, 0, true)?;
        let mut phase = (self.first % len) as usize;
        for n in self.first..end {
            let dst = &mut data[slots[phase]];
            *dst = binary(kind, *dst, n as f64);
            total += *dst;
            phase += 1;
            if phase == *len as usize {
                phase = 0
            }
        }
        for (p, v) in props.iter().zip(data) {
            object.props_mut().get_mut(p).unwrap().value = PropValue::Value(Value::number(v))
        }
        count_event!("keyed_update");
        Some((*acc, end, total))
    }

    pub fn execute(&self, ctx: &mut Context) -> Option<ResultRow> {
        if let Some(row) = self
            .f
            .func
            .register_code
            .enabled()
            .then(|| self.updates(ctx))
            .flatten()
        {
            return Some(row);
        }
        if self.body.len() == 18 {
            if let Some(row) = self.keyed_update(ctx) {
                return Some(row);
            }
        }
        // A constant string prefix and a nonnegative integer index always
        // contribute the same number of UTF-16 units for a given digit count.
        // Keep ordinary addition order when the accumulator isn't exact.
        if let [a, Const(prefix), i, ToJsString, Add, GetProp(k), Add, SetLocal(dst)] = self.body {
            if local(i)? != self.index
                || !matches!(self.f.func.key_at(*k)?,PropKey::Str(name) if name.eq_str("length"))
            {
                return None;
            }
            let Value::Str(text) = self.f.func.constants.get(*prefix as usize)? else {
                return None;
            };
            let mut sum = self.start(a, *dst)?;
            let end = self.reserve(ctx, 0, false)?;
            let count = (end - self.first) as u64;
            let action = Action::Add(Term::Digits(text.len()));
            if let Some(v) = integer::fold(sum, self.first, &[action], count) {
                sum = v;
            } else {
                for index in self.first..end {
                    sum = action.run(sum, index);
                }
            }
            count_event!("template_units");
            return Some((*dst, end, sum));
        }
        if matches!(self.body.len(), 5 | 8) {
            if let Some(result) = self.field_sum(ctx) {
                return Some(result);
            }
        }
        if matches!(self.body.len(), 6..=11) {
            if let Some(result) = self.text_sum(ctx) {
                return Some(result);
            }
        }
        match self.body {
            [NewObject | ObjectLiteral(_), ..] => self.literal(ctx).or_else(|| self.storage(ctx)),
            [x, BinOpLocal { op, local: k }, SetUpvalue(u) | SetUpvalueChecked(u), a, GetUpvalue(v) | GetUpvalueChecked(v), Add, SetLocal(acc)]
                if u == v && local(x)? == self.index && k != acc && *k != self.index =>
            {
                let mut sum = self.start(a, *acc)?;
                let right = self.f.locals.get(*k as usize)?.as_f64()?;
                let mut cell = self
                    .f
                    .closure
                    .upvalues
                    .get(*u as usize)?
                    .try_borrow_mut()
                    .ok()?;
                cell.value.as_f64()?;
                let end = self.reserve(ctx, 0, false)?;
                let mut value = 0.;
                for i in self.first..end {
                    value = binary(*op, i as f64, right);
                    sum += value
                }
                cell.value = Value::number(value);
                Some((*acc, end, sum))
            }
            [a, b, ToNumeric, x, y, SetLocal(slot), Add, SetLocal(acc)]
                if local(b)? == *slot && self.bound != Some(*slot) && slot != acc =>
            {
                let (up, post) = match (x, y) {
                    (Dup, Step(up)) => (*up, true),
                    (Step(up), Dup) => (*up, false),
                    _ => return None,
                };
                let mut sum = self.start(a, *acc)?;
                let mut value = self.local(b)?.as_f64()?;
                let end = self.reserve(ctx, 0, false)?;
                for _ in self.first..end {
                    let old = value;
                    value += if up { 1. } else { -1. };
                    sum += if post { old } else { value };
                }
                // The caller performs the local write along with the accumulator.
                self.write.set(Some((*slot, value)));
                Some((*acc, end, sum))
            }
            [a, f, Call(0), Add, SetLocal(acc)] => {
                let mut sum = self.start(a, *acc)?;
                let obj = self.local(f)?.as_object()?.try_borrow().ok()?;
                let ObjectData::Function(FunctionData::Script {
                    closure,
                    ctor: CtorKind::None | CtorKind::Constructor,
                }) = &obj.data
                else {
                    return None;
                };
                if !leaf_eligible(&closure.func) || !closure.with_scopes.is_empty() {
                    return None;
                }
                let [GetUpvalue(u) | GetUpvalueChecked(u), ToNumeric, Step(up), Dup, SetUpvalue(v) | SetUpvalueChecked(v), Return] =
                    closure.func.code.as_slice()
                else {
                    return None;
                };
                if u != v {
                    return None;
                }
                let mut cell = closure.upvalues.get(*u as usize)?.try_borrow_mut().ok()?;
                let mut value = cell.value.as_f64()?;
                guard(ctx, 1)?;
                let end = self.reserve(ctx, 6, false)?;
                let count = i64::from(end) - i64::from(self.first);
                let direction = if *up { 1. } else { -1. };
                if (2..=2048).contains(&count)
                    && value == value as i32 as f64
                    && sum == sum as i64 as f64
                    && sum.abs() <= 4503599627370496.
                {
                    // All increments and partial sums are exact integers.
                    sum += value * count as f64 + direction * ((count * (count + 1)) / 2) as f64;
                    value += direction * count as f64;
                } else {
                    for _ in self.first..end {
                        value += direction;
                        sum += value
                    }
                }
                cell.value = Value::number(value);
                Some((*acc, end, sum))
            }
            [base, src, SetProp(k), a, read, GetProp(key), Add, SetLocal(acc), tail @ ..]
                if local(base)? == local(read)? && local(src)? == self.index =>
            {
                let mut sum = self.start(a, *acc)?;
                let object = self.local(base)?;
                let key = self.f.func.key_at(*key)?;
                let written = self.f.func.key_at(*k)?;
                let target = object.as_object()?;
                let mut charge = 0;
                let mut create = false;
                let mut shadow = None;
                if tail.is_empty() {
                    if let Some(PropValue::Accessor(accessor)) = descriptor(object, written)? {
                        let fun = accessor.set?.as_object()?.clone();
                        let b = fun.try_borrow().ok()?;
                        let ObjectData::Function(FunctionData::Script {
                            closure,
                            ctor: CtorKind::None | CtorKind::Constructor,
                        }) = &b.data
                        else {
                            return None;
                        };
                        let f = &closure.func;
                        let [BindArgument { arg: 0, local: t }, This, GetLocal(s), SetProp(prop), ReturnUndefined] =
                            f.code.as_slice()
                        else {
                            return None;
                        };
                        if t != s
                            || !leaf_eligible(f)
                            || f.key_at(*prop)? != key
                            || !closure.with_scopes.is_empty()
                            || closure.captured_this.is_some()
                        {
                            return None;
                        }
                        guard(ctx, 1)?;
                        charge = 6;
                    } else if key != written {
                        return None;
                    }
                    if !writable_number(target, key) {
                        // A proven setter may create a distinct first field.
                        // Reject shadowed, inherited, read-only and exotic
                        // destinations before charging or changing the shape.
                        if charge == 0
                            || written == key
                            || !matches!(key, PropKey::Str(_))
                            || !fresh_field(target, key, 0)
                        {
                            return None;
                        }
                        create = true;
                    }
                } else {
                    // A temporary, configurable own property followed by
                    // deletion is invisible only on an extensible plain object.
                    let [d, DeleteProp(prop), Pop, rest @ ..] = tail else {
                        return None;
                    };
                    if local(d)? != local(base)?
                        || self.f.func.key_at(*prop)? != key
                        || written != key
                        || !matches!(key, PropKey::Str(_))
                    {
                        return None;
                    }
                    shadow = inherited_number(target, key, 0)?;
                    if rest.is_empty() {
                        shadow = None
                    } else {
                        let [r, m, GetProp(p), Add, SetLocal(s)] = rest else {
                            return None;
                        };
                        if s != acc
                            || local(r)? != *acc
                            || local(m)? != local(base)?
                            || self.f.func.key_at(*p)? != key
                        {
                            return None;
                        }
                        shadow?;
                    }
                }
                let end = self.reserve(ctx, charge, false)?;
                let n = i64::from(end) - i64::from(self.first);
                let extra = shadow.unwrap_or(0.);
                if n <= 1 << 19
                    && sum.abs() <= (1u64 << 51) as f64
                    && sum as i64 as f64 == sum
                    && extra as i32 as f64 == extra
                {
                    sum += ((i64::from(self.first) + i64::from(end) - 1) * n / 2) as f64
                        + extra * n as f64;
                } else if let Some(x) = shadow {
                    for i in self.first..end {
                        sum += i as f64;
                        sum += x
                    }
                } else {
                    for i in self.first..end {
                        sum += i as f64
                    }
                }
                if create {
                    target.borrow_mut().props_mut().insert_fresh(
                        key.clone(),
                        Property::data(Value::Int(end - 1), PropFlags::C_W_E),
                    );
                    count_event!("setter_first_field");
                } else if tail.is_empty() {
                    commit(target, key, end - 1)
                }
                Some((*acc, end, sum))
            }
            [base, idx, BinOpInt {
                op: BinKind::BitAnd,
                imm: mask,
            }, GetPropDyn, src, SetProp(k), a, read, idx2, BinOpInt {
                op: BinKind::BitAnd,
                imm: m,
            }, GetPropDyn, GetProp(h), Add, SetLocal(acc)] => {
                if !(0..=255).contains(mask)
                    || mask != m
                    || local(base)? != local(read)?
                    || local(idx)? != self.index
                    || local(idx2)? != self.index
                    || local(src)? != self.index
                {
                    return None;
                }
                let mut sum = self.start(a, *acc)?;
                let key = self.f.func.key_at(*k)?;
                if key != self.f.func.key_at(*h)? {
                    return None;
                }
                let b = self.local(base)?.as_object()?.try_borrow().ok()?;
                let arr = b.array()?;
                if !arr.dense {
                    return None;
                }
                let cells = arr.elements.get(..=*mask as usize)?;
                for cell in cells {
                    if !writable_number(cell.as_object()?, key) {
                        return None;
                    }
                }
                let end = self.reserve(ctx, 0, false)?;
                for i in self.first..end {
                    sum += i as f64
                }
                let period = (*mask as usize + 1).next_power_of_two() as i32;
                for i in self.first.max(end - period)..end {
                    commit(cells[(i & mask) as usize].as_object().unwrap(), key, i)
                }
                Some((*acc, end, sum))
            }
            _ => self
                .transfer(ctx)
                .or_else(|| self.storage(ctx))
                .or_else(|| self.callback(ctx))
                .or_else(|| self.nested(ctx)),
        }
    }

    /// Virtualize only a straight-line non-escaping record with primitive
    /// initializers. The final iteration in this budget block executes as
    /// ordinary bytecode so even the last local object is fully materialized.
    fn literal(&self, ctx: &mut Context) -> Option<ResultRow> {
        let mut code = &self.body[1..];
        // Retain descriptors in bytecode order. Values are materialized
        // only on lookup, so no per-entry heap vector is required.
        let mut spread = None;
        let mut from = None;
        if let [obj, ObjectSpread, rest @ ..] = code {
            let b = self.local(obj)?.as_object()?.try_borrow().ok()?;
            if b.class != ClassId::Object
                || !matches!(b.data, ObjectData::None)
                || b.props().len() > 128
                || b.props()
                    .iter()
                    .any(|(_, p)| !matches!(p.value, PropValue::Value(_)))
            {
                return None;
            }
            from = local(obj);
            spread = Some(b);
            code = rest;
        }
        let fields = code;
        let field = |v: &Instr| -> Option<Item> {
            Some(match v {
                Int(i) => Fixed(Value::Int(*i)),
                GetBox(k) | GetBoxChecked(k) => Fixed(
                    self.f
                        .boxes
                        .get(*k as usize)?
                        .try_borrow()
                        .ok()?
                        .value
                        .clone(),
                ),
                Const(k) => Fixed(self.f.func.constants.get(*k as usize)?.clone()),
                _ if local(v)? == self.index => Vary(Term::Index),
                _ => Fixed(self.local(v)?.clone()),
            })
        };
        while let [v, DefineField(key), rest @ ..] = code {
            self.f.func.key_at(*key)?;
            field(v)?.term()?;
            code = rest;
        }
        let fields = &fields[..fields.len() - code.len()];
        let [InitLocal(tmp), a, rest @ ..] = code else {
            return None;
        };
        let [rest @ .., Add, SetLocal(acc)] = rest else {
            return None;
        };
        if from == Some(*tmp)
            || from == Some(*acc)
            || tmp == acc
            || *tmp == self.index
            || self.bound == Some(*tmp)
            || fields
                .chunks_exact(2)
                .any(|pair| matches!(local(&pair[0]),Some(n) if n==*acc || n==*tmp))
        {
            return None;
        }
        let mut sum = self.start(a, *acc)?;
        let lookup = |r: &Instr, k: u32| -> Option<Item> {
            if local(r)? != *tmp {
                return None;
            }
            let key = self.f.func.key_at(k)?;
            for pair in fields.rchunks_exact(2) {
                let DefineField(index) = pair[1] else {
                    return None;
                };
                if self.f.func.key_at(index)? == key {
                    return field(&pair[0]);
                }
            }
            let prop = spread.as_ref()?.props().get(key)?;
            if !prop.flags.enumerable() {
                return None;
            }
            let PropValue::Value(v) = &prop.value else {
                return None;
            };
            Some(Fixed(v.clone()))
        };
        let term = match rest {
            [r, GetProp(k)] => lookup(r, *k)?,
            [r, GetProp(k), b, GetProp(j), op] => {
                lookup(r, *k)?.calc(bin_kind(op)?, lookup(b, *j)?)?
            }
            _ => return None,
        }
        .term()?;
        let end = self.reserve(ctx, 0, true)?;
        if let Some(result) = integer::fold(
            sum,
            self.first,
            &[Action::Add(term)],
            (end - self.first) as u64,
        ) {
            sum = result
        } else {
            for i in self.first..end {
                sum += term.value(i)
            }
        }
        Some((*acc, end, sum))
    }
}
// A temporary own assignment can only shadow a writable data field
// or a missing name. Keep ancestor borrows nested and bounded.
fn inherited_number(o: &Gc<JsObject>, key: &PropKey, depth: u8) -> Option<Option<f64>> {
    if depth >= 8 {
        return None;
    }
    let obj = o.try_borrow().ok()?;
    if obj.class != ClassId::Object || !matches!(obj.data, ObjectData::None) {
        return None;
    }
    let PropKey::Str(name) = key else { return None };
    let field = obj.props().borrowed_name(name);
    if depth == 0 {
        if !obj.is_extensible() || field.is_some() {
            return None;
        }
    } else if let Some(p) = field {
        if !p.flags.writable() {
            return None;
        }
        return Some(Some(p.as_data()?.as_f64()?));
    }
    match obj.proto() {
        Some(parent) => inherited_number(parent, key, depth + 1),
        None => Some(None),
    }
}

fn fresh_field(o: &Gc<JsObject>, key: &PropKey, depth: usize) -> bool {
    let Ok(b) = o.try_borrow() else { return false };
    if b.class != ClassId::Object
        || !matches!(b.data, ObjectData::None)
        || (depth == 0 && !b.is_extensible())
        || b.props().contains(key)
    {
        return false;
    }
    match b.proto() {
        None => true,
        Some(parent) => depth < 7 && fresh_field(parent, key, depth + 1),
    }
}
fn writable_number(o: &Gc<JsObject>, key: &PropKey) -> bool {
    let Ok(mut b) = o.try_borrow_mut() else {
        return false;
    };
    if b.class != ClassId::Object || !matches!(b.data, ObjectData::None) {
        return false;
    }
    let Some(p) = b.props_mut().get_mut(key) else {
        return false;
    };
    p.flags.writable() && matches!(&p.value, PropValue::Value(v) if v.is_number())
}
fn commit(o: &Gc<JsObject>, key: &PropKey, i: i32) {
    let mut b = o.borrow_mut();
    let p = b.props_mut().get_mut(key).unwrap();
    p.value = PropValue::Value(Value::Int(i));
}
