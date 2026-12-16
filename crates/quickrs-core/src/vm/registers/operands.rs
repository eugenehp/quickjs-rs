//! Short, non-looping expression windows. Read the source registers in
//! place and publish only one result. No live reference crosses a callback.
use super::*;

impl Context {
    pub(in crate::vm) fn read_operands(
        &mut self,
        frame: &Frame,
        obj: &Gc<JsObject>,
        receiver: &Value,
        depth: usize,
    ) -> Option<(usize, bool, Value)> {
        use Instr::*;
        let rest = &frame.func.code[frame.pc..];
        if let [Call(0), ..] = rest {
            if depth >= MIN_CALL_DEPTH {
                return None;
            }
            let obj = obj.try_borrow().ok()?;
            let ObjectData::Function(FunctionData::Script { closure, ctor }) = &obj.data else {
                return None;
            };
            if *ctor == CtorKind::ClassConstructor
                || !leaf_eligible(&closure.func)
                || !closure.with_scopes.is_empty()
            {
                return None;
            }
            let read = |slot: u16| {
                let v = closure
                    .upvalues
                    .get(slot as usize)?
                    .try_borrow()
                    .ok()?
                    .value
                    .clone();
                (!v.is_uninitialized()).then_some(v)
            };
            let code = &closure.func.code;
            let result = match code.as_slice() {
                [GetUpvalue(a) | GetUpvalueChecked(a), Return] => read(*a)?,
                [GetUpvalue(a) | GetUpvalueChecked(a), BinOpConst { op, index }, Return] => {
                    number_pair(
                        *op,
                        &read(*a)?,
                        closure.func.constants.get(*index as usize)?,
                    )?
                }
                [GetUpvalue(a) | GetUpvalueChecked(a), BinOpInt { op, imm }, Return] => {
                    number_pair(*op, &read(*a)?, &Value::Int(*imm))?
                }
                [GetUpvalue(a) | GetUpvalueChecked(a), Const(c), op, Return] => number_pair(
                    crate::bytecode::bin_kind(op)?,
                    &read(*a)?,
                    closure.func.constants.get(*c as usize)?,
                )?,
                [GetUpvalue(a) | GetUpvalueChecked(a), Int(n), op, Return] => {
                    number_pair(crate::bytecode::bin_kind(op)?, &read(*a)?, &Value::Int(*n))?
                }
                [GetUpvalue(a) | GetUpvalueChecked(a), GetUpvalue(b) | GetUpvalueChecked(b), op, Return] => {
                    number_pair(crate::bytecode::bin_kind(op)?, &read(*a)?, &read(*b)?)?
                }
                _ => return None,
            };
            self.tick_precharged(code.len() as u64 + 1).then_some(())?;
            count_event!("capture_operands");
            return Some((1, false, result));
        }
        // A single numeric argument and direct return can stay in registers.
        // The callee plan charges both sides on success.
        if depth < MIN_CALL_DEPTH {
            if let [GetLocal(i) | GetLocalChecked(i), BinOpConst { op, index }, Call(1), ..] = rest
            {
                let arg = number_pair(
                    *op,
                    frame.locals.get(*i as usize)?,
                    frame.func.constants.get(*index as usize)?,
                )?;
                let fun = obj.try_borrow().ok()?;
                let ObjectData::Function(FunctionData::Script { closure, ctor }) = &fun.data else {
                    return None;
                };
                if *ctor == CtorKind::ClassConstructor {
                    return None;
                }
                let plan = closure.func.register_code.get(&closure.func.code)?;
                let result = plan.direct_with_operands(self, closure, &[arg], 3)?;
                count_event!("argument_operands");
                return Some((3, false, result));
            }
        }
        if let [Dup, GetProp(key), ..] = rest {
            let prop = frame.func.key_at(*key)?;
            if depth < MIN_CALL_DEPTH {
                if let Some((skip, value)) =
                    self.collection_operands(frame, receiver, prop, &rest[2..])
                {
                    if let (Some(GetProp(field)), Value::Object(base)) = (rest.get(skip), &value) {
                        if let Some(key) = frame.func.key_at(*field) {
                            if let Some(next) =
                                self.cached_read(frame, base, key, frame.pc + skip + 1)
                            {
                                if self.tick_precharged(1) {
                                    return Some((skip + 1, false, next));
                                }
                            }
                        }
                    }
                    return Some((skip, false, value));
                }
            }
            let v = self.cached_read(frame, obj, prop, frame.pc + 2)?;
            if self.tick_precharged(2) {
                count_event!("method_operands");
                return Some((2, true, v));
            }
            return None;
        }
        if let [Int(k), GetPropDyn, ..] = rest {
            if *k < 0 {
                return None;
            }
            let value = obj.try_borrow().ok()?.indexed_data(*k as u32, 8)??;
            self.tick_precharged(2).then_some(())?;
            return Some((2, false, value));
        }
        let [GetLocal(i) | GetLocalChecked(i), tail @ ..] = rest else {
            return None;
        };
        let index = frame.locals.get(*i as usize)?;
        let computed;
        let (key, n) = match tail {
            [GetPropDyn, ..] => (index, 2),
            [BinOpInt { op, imm }, GetPropDyn, ..] => {
                computed = number_pair(*op, index, &Value::Int(*imm))?;
                (&computed, 3)
            }
            [BinOpLocal { op, local }, GetPropDyn, ..] => {
                computed = number_pair(*op, index, frame.locals.get(*local as usize)?)?;
                (&computed, 3)
            }
            // A computed offset followed by a stride or wrap. Only primitive
            // numeric operations are eligible, so a miss can replay the whole
            // expression without duplicating coercion or getter effects.
            [BinOpLocal { op, local }, BinOpInt { op: next, imm }, GetPropDyn, ..] => {
                let offset = number_pair(*op, index, frame.locals.get(*local as usize)?)?;
                computed = number_pair(*next, &offset, &Value::Int(*imm))?;
                (&computed, 4)
            }
            [BinOpInt { op, imm }, BinOpInt { op: next, imm: rhs }, GetPropDyn, ..] => {
                let offset = number_pair(*op, index, &Value::Int(*imm))?;
                computed = number_pair(*next, &offset, &Value::Int(*rhs))?;
                (&computed, 4)
            }
            _ => return None,
        };
        let mut value = match key {
            Value::Int(i) if *i >= 0 => {
                let o = obj.try_borrow().ok()?;
                if let Some(a) = o.array().filter(|a| a.dense) {
                    let current = a.elements.get(*i as usize)?;
                    if let (Value::Object(record), Some(GetProp(field))) = (current, rest.get(n)) {
                        if let Some((total, result)) =
                            self.read_record_pair(frame, obj, record, n, *field)
                        {
                            count_event!("indexed_record");
                            return Some((total, false, result));
                        }
                    }
                    // Two neighboring reads can share the dense-array
                    // borrow. Numeric operators cannot invoke user code.
                    if n == 3 && current.is_number() {
                        if let [GetLocal(y) | GetLocalChecked(y), GetLocal(z) | GetLocalChecked(z), GetPropDyn, op, ..] =
                            &rest[n..]
                        {
                            if let (Some(Value::Object(same)), Some(Value::Int(j)), Some(kind)) = (
                                frame.locals.get(*y as usize),
                                frame.locals.get(*z as usize),
                                bin_kind(op),
                            ) {
                                if Gc::ptr_eq(obj, same) && *j >= 0 {
                                    if let Some(result) = a
                                        .elements
                                        .get(*j as usize)
                                        .and_then(|rhs| number_pair(kind, current, rhs))
                                    {
                                        if self.tick_precharged(7) {
                                            count_event!("neighbor_read");
                                            return Some((7, false, result));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    current.clone()
                } else if o.class.is_typed_array() {
                    if matches!(o.class, ClassId::BigInt64Array | ClassId::BigUint64Array) {
                        return None;
                    }
                    drop(o);
                    self.typed_array_get(obj, *i as usize)?
                } else {
                    o.indexed_data(*i as u32, 8)??
                }
            }
            Value::Str(s) => {
                self.cached_read(frame, obj, &PropKey::from_string(s), frame.pc + n)?
            }
            _ => return None,
        };
        let mut taken = n;
        // Combine adjacent numeric reads of the same base. The actual
        // slots are read in source order and an accessor is a guard miss.
        if let [GetLocal(y) | GetLocalChecked(y), GetLocal(z) | GetLocalChecked(z), GetPropDyn, op, ..] =
            &rest[n..]
        {
            if let (Some(kind), Some(Value::Object(again)), Some(Value::Int(j))) = (
                crate::bytecode::bin_kind(op),
                frame.locals.get(*y as usize),
                frame.locals.get(*z as usize),
            ) {
                if *j >= 0 && Gc::ptr_eq(again, obj) {
                    let rhs = obj.try_borrow().ok()?.indexed_data(*j as u32, 8)??;
                    value = number_pair(kind, &value, &rhs)?;
                    taken += 4;
                }
            }
        }
        if let (Some(GetProp(k)), Value::Object(base)) = (rest.get(n), &value) {
            if let Some(next) =
                self.cached_read(frame, base, frame.func.key_at(*k)?, frame.pc + n + 1)
            {
                value = next;
                taken += 1;
            }
        }
        self.tick_precharged(taken as u64).then_some(())?;
        count_event!("indexed_operands");
        Some((taken, false, value))
    }

    #[inline(never)]
    pub(in crate::vm) fn reset_binding(&mut self, slot: &mut Gc<VarBox>) {
        // A retained closure must continue to observe its own binding.
        if let Some(cell) = self
            .spare_capture
            .pop()
            .filter(|c| self.heap.owns_unique(c))
        {
            cell.borrow_mut().value = Value::Uninitialized;
            *slot = cell;
        } else {
            *slot = self.alloc_box(Value::Uninitialized);
        }
    }

    // The dense row remains borrowed between both reads. Require the
    // same receiver and identical primitive index instructions. Restrict
    // both fields to own data so a getter cannot invalidate the second read.
    fn read_record_pair(
        &mut self,
        frame: &Frame,
        array: &Gc<JsObject>,
        record: &Gc<JsObject>,
        n: usize,
        field: u32,
    ) -> Option<(usize, Value)> {
        use Instr::*;
        let rest = &frame.func.code[frame.pc..];
        let after = &rest[n + 1..];
        let scale = usize::from(matches!(
            after.first(),
            Some(BinOpConst { .. } | BinOpInt { .. } | BinOpLocal { .. })
        ));
        let [GetLocal(a) | GetLocalChecked(a), rhs @ ..] = &after[scale..] else {
            return None;
        };
        let [GetProp(second), bin, ..] = rhs.get(n..)? else {
            return None;
        };
        if rhs[..n] != rest[..n] || !Gc::ptr_eq(frame.locals.get(*a as usize)?.as_object()?, array)
        {
            return None;
        }
        let op = bin_kind(bin)?;
        let row = record.try_borrow().ok()?;
        if row.class != ClassId::Object || !matches!(row.data, ObjectData::None) {
            return None;
        }
        let first = row.props().get(frame.func.key_at(field)?)?.as_data()?;
        let right = row.props().get(frame.func.key_at(*second)?)?.as_data()?;
        let tmp;
        let left = match after[0] {
            BinOpConst { op, index } => {
                tmp = number_pair(op, first, frame.func.constants.get(index as usize)?)?;
                &tmp
            }
            BinOpInt { op, imm } => {
                tmp = number_pair(op, first, &Value::Int(imm))?;
                &tmp
            }
            BinOpLocal { op, local } => {
                tmp = number_pair(op, first, frame.locals.get(local as usize)?)?;
                &tmp
            }
            _ => first,
        };
        let result = number_pair(op, left, right)?;
        let total = 2 * n + 4 + scale;
        self.tick_precharged(total as u64)
            .then_some((total, result))
    }

    /// Only consider a discarded function value. Aliases of any of the
    /// three layers (function object, closure, cell) disqualify reuse.
    pub(in crate::vm) fn retire_capture(&mut self, old: &Gc<JsObject>) -> Option<()> {
        if !self.spare_capture.is_empty() || !self.heap.owns_unique(old) {
            return None;
        }
        let mut obj = old.try_borrow_mut().ok()?;
        let ObjectData::Function(FunctionData::Script {
            closure,
            ctor: CtorKind::None,
        }) = &mut obj.data
        else {
            return None;
        };
        let c = Ptr::get_mut(closure)?;
        let [cell, ..] = c.upvalues.as_slice() else {
            return None;
        };
        if !c.func.is_arrow || !self.heap.owns_unique(cell) || c.upvalues.capacity() > 4 {
            return None;
        }
        // Only the binding needs exclusive ownership. Its previous
        // value can be shared and is dropped without mutating it.
        let previous = core::mem::replace(&mut cell.try_borrow_mut().ok()?.value, Value::Undefined);
        // The other cells belong to outer bindings, never to the cache.
        // A second alias of the first cell would have failed owns_unique.
        c.upvalues.truncate(1);
        self.spare_capture = core::mem::take(&mut c.upvalues);
        if self.spare_arrow.is_none() && obj.clear_arrow() {
            self.spare_arrow = Some(old.clone());
        }
        drop(obj);
        drop(previous);
        Some(())
    }

    fn single_capture(&mut self, value: Value) -> Vec<Gc<VarBox>> {
        // The public heap can be replaced between evaluations.
        let storage = core::mem::take(&mut self.spare_capture);
        if let [cell] = storage.as_slice() {
            if self.heap.owns_unique(cell) {
                cell.borrow_mut().value = value;
                count_event!("capture_reuse");
                return storage;
            }
        }
        vec![self.alloc_box(value)]
    }

    /// Inline the transient *outer* arrow only. Retain the fresh escaped
    /// cell and every parent cell by identity, including copies of this and
    /// new.target. Guarded at Closure, before either JS object exists.
    pub(in crate::vm) fn inline_factory(&mut self, f: &Frame, k: usize) -> Option<(usize, Value)> {
        use Instr::*;
        let [GetLocal(slot) | GetLocalChecked(slot), tail @ ..] = &f.func.code[f.pc..] else {
            return None;
        };
        let factory = f.func.children.get(k)?;
        let [LoadArg(0), InitBox(0), Closure(index), Return] = factory.code.as_slice() else {
            return None;
        };
        if !factory.is_arrow
            || factory.num_boxes != 1
            || factory.uses_arguments
            || factory.has_direct_eval
            || factory.kind.is_generator()
            || factory.kind.is_async()
            || !f.with_scopes.is_empty()
            || f.closure.home_object.is_some()
            || f.derived_this.is_some()
        {
            return None;
        }
        let child = factory.children.get(*index as usize)?;
        let arg = &f.locals[*slot as usize];
        if !child.is_arrow || arg.is_uninitialized() {
            return None;
        }
        let (n, v) = match tail {
            [Call(1), ..] => (2, arg.clone()),
            [BinOpConst { op, index }, Call(1), ..] => (
                3,
                number_pair(*op, arg, f.func.constants.get(*index as usize)?)?,
            ),
            [BinOpInt { op, imm }, Call(1), ..] => (3, number_pair(*op, arg, &Value::Int(*imm))?),
            _ => return None,
        };
        self.tick_precharged(n as u64 + 4).then_some(())?;
        let mut captures = Vec::new();
        if let [Capture::Local(0), outer @ ..] = child.captures.as_slice() {
            captures = self.single_capture(v);
            captures.reserve(outer.len());
            for capture in outer {
                let parent = match capture {
                    Capture::Local(_) => &captures[0],
                    Capture::Upvalue(i) => match factory.captures[*i as usize] {
                        Capture::Local(j) => &f.boxes[j as usize],
                        Capture::Upvalue(j) => &f.closure.upvalues[j as usize],
                    },
                };
                captures.push(parent.clone());
            }
        } else {
            let cell = self.alloc_box(v);
            captures.extend(child.captures.iter().map(|capture| match capture {
                Capture::Local(_) => cell.clone(),
                Capture::Upvalue(i) => match factory.captures[*i as usize] {
                    Capture::Local(j) => f.boxes[j as usize].clone(),
                    Capture::Upvalue(j) => f.closure.upvalues[j as usize].clone(),
                },
            }));
        }
        count_event!("inline_factory");
        let result = self.make_closure_with(
            child.clone(),
            captures,
            Some(f.this.clone()),
            Some(f.new_target.clone()),
        );
        Some((n, Value::Object(result)))
    }
}

impl Context {
    fn literal_member<'a>(
        f: &'a Frame,
        code: &[Instr],
        cursor: &mut usize,
    ) -> Option<(&'a PropKey, Value)> {
        use Instr::*;
        let mut v = match *code.get(*cursor)? {
            GetLocal(i) | GetLocalChecked(i) => f.locals.get(i as usize)?.clone(),
            Int(i) => Value::Int(i),
            Const(i) => f.func.constants.get(i as usize)?.clone(),
            _ => return None,
        };
        if v.is_uninitialized() {
            return None;
        }
        *cursor += 1;
        match *code.get(*cursor)? {
            BinOpLocal { op, local } => {
                v = number_pair(op, &v, f.locals.get(local as usize)?)?;
                *cursor += 1;
            }
            BinOpInt { op, imm } => {
                v = number_pair(op, &v, &Value::Int(imm))?;
                *cursor += 1;
            }
            _ => {}
        }
        let DefineField(name) = *code.get(*cursor)? else {
            return None;
        };
        *cursor += 1;
        let key = f.func.key_at(name)?;
        Some((key, v))
    }

    // A dense store can reuse the old cell only if the array slot is its
    // sole owner and even a weak observer cannot distinguish its identity.
    // Validate every member and charge SetPropDyn before touching the slot.
    pub(in crate::vm) fn overwrite_record(&mut self, f: &Frame, n: usize) -> Option<usize> {
        let [.., Value::Object(base), Value::Int(index)] = f.stack.as_slice() else {
            return None;
        };
        if n > 4 || *index < 0 {
            return None;
        }
        let array = base.try_borrow().ok()?;
        let rows = array.array()?;
        if array.class != ClassId::Array || !rows.dense {
            return None;
        }
        let old = rows.elements.get(*index as usize)?.as_object()?;
        if !self.heap.owns_unique(old) {
            return None;
        }
        let mut obj = old.try_borrow_mut().ok()?;
        if obj.class != ClassId::Object
            || !matches!(obj.data, ObjectData::None)
            || !obj.is_extensible()
            || obj.uncatchable
            || obj.props().len() != n
            || !Gc::ptr_eq(obj.proto()?, self.intrinsics.object_prototype.as_ref()?)
        {
            return None;
        }
        let code = &f.func.code[f.pc..];
        let mut cursor = 0;
        let mut values = [
            Value::Undefined,
            Value::Undefined,
            Value::Undefined,
            Value::Undefined,
        ];
        for ((key, p), slot) in obj.props().iter().zip(&mut values) {
            let (name, v) = Self::literal_member(f, code, &mut cursor)?;
            if key != name
                || p.flags != PropFlags::C_W_E
                || !p.as_data()?.is_number()
                || !v.is_number()
            {
                return None;
            }
            *slot = v;
        }
        if !matches!(code.get(cursor), Some(Instr::SetPropDyn))
            || !self.tick_precharged((cursor + 1) as u64)
        {
            return None;
        }
        for ((_, p), v) in obj.props_mut().iter_mut().zip(values) {
            p.value = crate::object::PropValue::Value(v);
        }
        Some(cursor + 1)
    }

    /// Plain literal fields can be assembled in a private object. Stop before
    /// any computed key, coercion, unknown value or callback. A miss drops the
    /// private builder, consuming neither ticks nor stack entries.
    pub(in crate::vm) fn literal_fields(&mut self, f: &Frame, n: usize) -> Option<(usize, Value)> {
        use Instr::*;
        if !(1..=16).contains(&n) {
            return None;
        }
        let code = &f.func.code[f.pc..];
        if !matches!(
            code.first()?,
            GetLocal(_) | GetLocalChecked(_) | Int(_) | Const(_)
        ) {
            return None;
        }
        let spare = self.take_record();
        let mut borrowed = spare.as_ref().map(|cell| cell.borrow_mut());
        let mut fresh = None;
        let obj = match borrowed.as_deref_mut() {
            Some(obj) => obj,
            None => fresh.insert(JsObject::new(
                ClassId::Object,
                self.intrinsics.object_prototype.clone(),
            )),
        };
        obj.reserve_properties(n);
        let mut cursor = 0;
        let mut first = None;
        for field in 0..n {
            let (key, v) = Self::literal_member(f, code, &mut cursor)?;
            let prop = Property::data(v, PropFlags::C_W_E);
            // No previous key for the first field, exactly one to compare
            // for the second. Duplicate names still replace the old value.
            if field == 0 || (field == 1 && first != Some(key)) {
                obj.props_mut().insert_fresh(key.clone(), prop);
                first = Some(key);
            } else {
                obj.props_mut().insert(key.clone(), prop);
            }
        }
        self.tick_precharged(cursor as u64).then_some(())?;
        count_event!("literal_fields");
        drop(borrowed);
        let cell = match spare {
            Some(cell) => cell,
            None => self.alloc_object(fresh?),
        };
        Some((cursor, Value::Object(cell)))
    }
}

impl Context {
    // Forward a numeric own field across Map.set(...); Map.get(...).
    // The store has already guarded the receiver, prototype and numeric
    // key expression. No intervening operation may run user code.
    fn read_stored_field(
        &mut self,
        f: &Frame,
        receiver: &Value,
        key_code: &[Instr],
        field: &PropKey,
        value: &Value,
        consumed: usize,
    ) -> Option<(usize, Value)> {
        use Instr::*;
        let [Pop, rest @ ..] = f.func.code.get(f.pc + consumed..)? else {
            return None;
        };
        let (lhs, rest) = match rest {
            [GetLocal(_) | GetLocalChecked(_), Dup, ..] => (None, rest),
            [GetLocal(i) | GetLocalChecked(i), rest @ ..] => {
                (Some(f.locals.get(*i as usize)?), rest)
            }
            _ => return None,
        };
        let [GetLocal(base) | GetLocalChecked(base), Dup, GetProp(method), args @ ..] = rest else {
            return None;
        };
        let [CallMethod(1), GetProp(prop), after @ ..] = args.get(key_code.len()..)? else {
            return None;
        };
        let map = receiver.as_object()?;
        if args[..key_code.len()] != *key_code
            || !Gc::ptr_eq(map, f.locals.get(*base as usize)?.as_object()?)
            || f.func.key_at(*prop)? != field
        {
            return None;
        }
        // The preceding intrinsic store already proved the exact prototype.
        // Nothing since then can mutate it. Still reject an own override,
        // an accessor or a changed prototype method before forwarding.
        {
            let key = f.func.key_at(*method)?;
            let PropKey::Str(name) = key else { return None };
            let target = map.try_borrow().ok()?;
            if target.props().get(key).is_some() {
                return None;
            }
            let proto = target.proto()?.try_borrow().ok()?;
            let slot = name.hash() as usize & 127;
            let get = proto
                .props()
                .cached_slot(key, &mut self.layout_slots[slot])?
                .as_data()?
                .as_object()?;
            if !matches!(&get.try_borrow().ok()?.data,
                ObjectData::Function(FunctionData::Native { func, magic: 0, ctor: CtorKind::None })
                    if *func as usize == crate::builtins::collections::get as *const () as usize)
            {
                return None;
            }
        }
        let extra = 6 + key_code.len() + 2 * usize::from(lhs.is_some());
        let result = if let Some(left) = lhs {
            number_pair(bin_kind(after.first()?)?, left, value)?
        } else {
            value.clone()
        };
        if self.available_steps(extra as u64) == 0 {
            return None;
        }
        self.enter_call().ok()?;
        self.leave_call();
        self.tick_precharged(extra as u64).then_some(())?;
        count_event!("forward_map_field");
        Some((consumed + extra, result))
    }

    // Resolve argument registers before entering a strong collection.
    // Only a successful native method can mutate the receiver. No frame
    // state has been consumed if the method was replaced or the key coerces.
    fn collection_operands(
        &mut self,
        f: &Frame,
        receiver: &Value,
        prop: &PropKey,
        code: &[Instr],
    ) -> Option<(usize, Value)> {
        use Instr::*;
        let [GetLocal(i) | GetLocalChecked(i), tail @ ..] = code else {
            return None;
        };
        // Borrow an intrinsic data property directly, without transient
        // function handles. Never carry either borrow across the operation.
        let (class, func, magic) = {
            let target = receiver.as_object()?.try_borrow().ok()?;
            let proto = match target.class {
                ClassId::Map => self.intrinsics.map_prototype.as_ref()?,
                ClassId::Set => self.intrinsics.set_prototype.as_ref()?,
                _ => return None,
            };
            if !Gc::ptr_eq(proto, target.proto()?) || target.props().get(prop).is_some() {
                return None;
            }
            let p = proto.try_borrow().ok()?;
            let PropKey::Str(name) = prop else {
                return None;
            };
            let slot = name.hash() as usize & 127;
            let method = p
                .props()
                .cached_slot(prop, &mut self.layout_slots[slot])?
                .as_data()?
                .as_object()?;
            let native = method.try_borrow().ok()?;
            let ObjectData::Function(FunctionData::Native {
                func,
                magic,
                ctor: CtorKind::None,
            }) = &native.data
            else {
                return None;
            };
            (target.class, *func, *magic)
        };
        // Keep computed integer keys unboxed until an operation needs
        // floating point or the collection consumes the key.
        let mut pc = 0;
        let mut key = match f.locals.get(*i as usize)? {
            Value::Int(initial) => {
                let mut n = *initial;
                while let Some(BinOpInt { op, imm }) = tail.get(pc) {
                    if pc == 3 {
                        return None;
                    }
                    let Some(next) = crate::bytecode::int_binop(*op, n, *imm) else {
                        break;
                    };
                    n = next;
                    pc += 1;
                }
                Value::Int(n)
            }
            v if v.is_uninitialized() => return None,
            v => v.clone(),
        };
        while let Some(BinOpInt { op, imm }) = tail.get(pc) {
            if pc == 3 {
                return None;
            }
            key = number_pair(*op, &key, &Value::Int(*imm))?;
            pc += 1;
        }
        if let [CallMethod(1), GetProp(k), ..] = &tail[pc..] {
            if class == ClassId::Map
                && magic == 0
                && func as usize == crate::builtins::collections::get as *const () as usize
            {
                if let Some(v) = crate::builtins::collections::read_field(
                    self,
                    receiver,
                    &key,
                    f.func.key_at(*k)?,
                    (pc + 5) as u64,
                ) {
                    return Some((pc + 5, v));
                }
            }
        }
        let mut args = [key, Value::Undefined];
        let (n, argc) = match &tail[pc..] {
            [NewObject, GetLocal(x) | GetLocalChecked(x), BinOpLocal { op, local }, DefineField(field), CallMethod(2), ..]
                if func as usize == crate::builtins::collections::add as *const () as usize
                    && class == ClassId::Map
                    && self.available_steps((pc + 8) as u64) > 0 =>
            {
                let value = number_pair(
                    *op,
                    f.locals.get(*x as usize)?,
                    f.locals.get(*local as usize)?,
                )?;
                let field_key = f.func.key_at(*field)?;
                if magic == 0
                    && crate::builtins::collections::replace_record(
                        self,
                        receiver,
                        &args[0],
                        field_key,
                        &value,
                        (pc + 8) as u64,
                    )
                    .is_some()
                {
                    // The store has committed. A miss below must resume
                    // after it, never re-execute the operation.
                    let consumed = pc + 8;
                    if let Some(pair) = self.read_stored_field(
                        f,
                        receiver,
                        &code[..pc + 1],
                        field_key,
                        &value,
                        consumed,
                    ) {
                        return Some(pair);
                    }
                    return Some((consumed, receiver.clone()));
                }
                let key = field_key.clone();
                let prop = Property::data(value, PropFlags::C_W_E);
                let cell = if let Some(cell) = self.take_record() {
                    cell.borrow_mut().props_mut().insert_fresh(key, prop);
                    cell
                } else {
                    let mut o =
                        JsObject::new(ClassId::Object, self.intrinsics.object_prototype.clone());
                    o.reserve_properties(1);
                    o.props_mut().insert_fresh(key, prop);
                    self.alloc_object(o)
                };
                args[1] = Value::Object(cell);
                count_event!("collection_record");
                (5, 2)
            }
            [CallMethod(1), ..] => (1, 1),
            [GetLocal(x) | GetLocalChecked(x), CallMethod(2), ..] => {
                args[1] = f.locals.get(*x as usize)?.clone();
                if args[1].is_uninitialized() {
                    return None;
                }
                (2, 2)
            }
            [GetLocal(x) | GetLocalChecked(x), BinOpLocal { op, local }, CallMethod(2), ..] => {
                args[1] = number_pair(
                    *op,
                    f.locals.get(*x as usize)?,
                    f.locals.get(*local as usize)?,
                )?;
                (3, 2)
            }
            [GetLocal(x) | GetLocalChecked(x), GetLocal(y) | GetLocalChecked(y), op, CallMethod(2), ..] =>
            {
                args[1] = number_pair(
                    crate::bytecode::bin_kind(op)?,
                    f.locals.get(*x as usize)?,
                    f.locals.get(*y as usize)?,
                )?;
                (4, 2)
            }
            _ => return None,
        };
        let charge = 3 + pc + n;
        if self.available_steps(charge as u64) == 0 {
            return None;
        }
        let result = crate::builtins::collections::direct_method(
            self,
            receiver,
            func,
            magic,
            &args[..argc],
        )?;
        // direct_method performs no polling or JS calls.
        let charged = self.tick_precharged(charge as u64);
        debug_assert!(charged);
        count_event!("collection_operands");
        Some((charge, result))
    }
}

impl Context {
    /// A two-argument intrinsic may select its second local through
    /// an integer condition. Follow only the taken arm and charge its
    /// actual length. Proxies and exceptions use the regular call.
    fn prototype_operands(
        &mut self,
        frame: &Frame,
        target: &Value,
        tail: &[Instr],
    ) -> Option<(usize, Value)> {
        use Instr::*;
        let obj = target.as_object()?;
        if !matches!(obj.try_borrow().ok()?.data, ObjectData::None) {
            return None;
        }
        let (value, skip, charge) = match tail {
            [GetLocal(slot) | GetLocalChecked(slot), CallMethod(2), ..] => {
                (frame.locals.get(*slot as usize)?, 5, 5)
            }
            [Null, CallMethod(2), ..] => (&Value::Null, 5, 5),
            [GetLocal(i) | GetLocalChecked(i), BinOpInt { op, imm }, JumpIfFalse(no), GetLocal(a) | GetLocalChecked(a), Jump(end), GetLocal(b) | GetLocalChecked(b), CallMethod(2), ..]
                if *no as usize == frame.pc + 8 && *end as usize == frame.pc + 9 =>
            {
                let Value::Int(x) = frame.locals.get(*i as usize)? else {
                    return None;
                };
                let branch = crate::bytecode::int_binop(*op, *x, *imm)? != 0;
                let slot = if branch { *a } else { *b };
                (
                    frame.locals.get(slot as usize)?,
                    10,
                    if branch { 9 } else { 8 },
                )
            }
            _ => return None,
        };
        let proto = match value {
            Value::Null => None,
            Value::Object(p) => Some(p.clone()),
            _ => return None,
        };
        if self.available_steps(charge) == 0 {
            return None;
        }
        self.enter_call().ok()?;
        self.leave_call();
        if !self.set_prototype_of(obj, proto).ok()? {
            return None;
        }
        let charged = self.tick_precharged(charge);
        debug_assert!(charged);
        count_event!("prototype_update");
        Some((skip, target.clone()))
    }

    /// Consume a parse + lexical initialization only when the previous
    /// local is unreachable from any other strong or weak JS handle. Rebuild
    /// all descriptors, including their values, from the validated template.
    pub(in crate::vm) fn refresh_record(&mut self, frame: &Frame, g: u32) -> Option<()> {
        use Instr::*;
        let [Dup, GetProp(k), GetLocal(x) | GetLocalChecked(x), CallMethod(1), InitLocal(dst), ..] =
            &frame.func.code[frame.pc..]
        else {
            return None;
        };
        let Value::Str(text) = frame.locals.get(*x as usize)? else {
            return None;
        };
        let Value::Object(cell) = frame.locals.get(*dst as usize)? else {
            return None;
        };
        if !self.json_record.as_ref()?.matches_text(text)
            || !self.heap.owns_unique(cell)
            || self.available_steps(5) == 0
            || numeric_binding(self, &frame.func, g, *k)?.0 as usize
                != crate::builtins::json::parse as *const () as usize
        {
            return None;
        }
        self.enter_call().ok()?;
        self.leave_call();
        let mut obj = cell.try_borrow_mut().ok()?;
        let template = self.json_record.as_ref()?;
        if !obj.reset_record(&self.intrinsics.object_prototype) {
            return None;
        }
        template.fill(&mut obj);
        // No user code, polls or other debits since available_steps.
        let charged = self.tick_precharged(5);
        debug_assert!(charged);
        count_event!("json_local_reuse");
        Some(())
    }

    pub(in crate::vm) fn global_operands(
        &mut self,
        frame: &Frame,
        g: u32,
    ) -> Option<(usize, Value)> {
        use Instr::*;
        let [Dup, GetProp(k), GetLocal(x) | GetLocalChecked(x), tail @ ..] =
            &frame.func.code[frame.pc..]
        else {
            return None;
        };
        let v = frame.locals.get(*x as usize)?;
        let [CallMethod(1), rest @ ..] = tail else {
            if !matches!(frame.func.key_at(*k)?,PropKey::Str(s) if s.eq_str("setPrototypeOf")) {
                return None;
            }
            let (func, _) = numeric_binding(self, &frame.func, g, *k)?;
            if func as usize != crate::builtins::object::set_prototype_of as *const () as usize {
                return None;
            }
            return self.prototype_operands(frame, v, tail);
        };
        let (func, magic) = numeric_binding(self, &frame.func, g, *k)?;
        if func as usize == number::unary as *const () as usize {
            let n = v.as_f64()?;
            self.enter_call().ok()?;
            self.leave_call();
            self.tick_precharged(4).then_some(())?;
            count_event!("unary_operands");
            return Some((4, number::unary_value(n, magic)));
        }
        if func as usize == crate::builtins::object::create as *const () as usize {
            let proto = match v {
                Value::Object(o) => Some(o.clone()),
                Value::Null => None,
                _ => return None,
            };
            self.enter_call().ok()?;
            self.leave_call();
            self.tick_precharged(4).then_some(())?;
            let obj = self.alloc_object(JsObject::new(ClassId::Object, proto));
            count_event!("prototype_create");
            return Some((4, Value::Object(obj)));
        }
        let [GetProp(prop), ..] = rest else {
            return None;
        };
        if func as usize != crate::builtins::json::stringify as *const () as usize
            || !v.is_object()
            || !matches!(frame.func.key_at(*prop)?,PropKey::Str(key) if *key==self.names.length)
            || self.available_steps(5) == 0
        {
            return None;
        }
        self.enter_call().ok()?;
        let result = crate::builtins::json::encoded_length(self, v);
        self.leave_call();
        let n = result?;
        self.tick_precharged(5).then_some(())?;
        count_event!("json_length");
        Some((5, n))
    }

    fn dense_rhs(
        f: &Frame,
        array: &Gc<JsObject>,
        row: &[Value],
        mut pc: usize,
        lhs: &Value,
    ) -> Option<(usize, Value)> {
        use Instr::*;
        let start = pc;
        let mut read = || {
            let [GetLocal(a) | GetLocalChecked(a), GetLocal(b) | GetLocalChecked(b), rest @ ..] =
                &f.func.code[pc..]
            else {
                return None;
            };
            let Value::Object(o) = f.locals.get(*a as usize)? else {
                return None;
            };
            if !Gc::ptr_eq(o, array) {
                return None;
            }
            let Value::Int(i) = f.locals.get(*b as usize)? else {
                return None;
            };
            let (key, cost) = match rest {
                [GetPropDyn, ..] => (*i, 3),
                [BinOpInt {
                    op: BinKind::Add,
                    imm,
                }, GetPropDyn, ..] => (i.checked_add(*imm)?, 4),
                [BinOpInt {
                    op: BinKind::Sub,
                    imm,
                }, GetPropDyn, ..] => (i.checked_sub(*imm)?, 4),
                _ => return None,
            };
            let element = row.get(key as usize)?;
            pc += cost;
            Some(element)
        };
        let a = read()?;
        let b = read();
        let rhs = if let Some(b) = b {
            let op = crate::bytecode::bin_kind(f.func.code.get(pc)?)?;
            pc += 1;
            number_pair(op, a, b)?
        } else {
            a.clone()
        };
        let op = crate::bytecode::bin_kind(f.func.code.get(pc)?)?;
        Some((pc + 1 - start, number_pair(op, lhs, &rhs)?))
    }

    /// For an integer bound followed by a dense numeric comparison,
    /// keep the cursor in a register until either condition fails. No
    /// user code or polling is allowed before the final commit.
    #[inline(never)]
    pub(in crate::vm) fn guarded_index_scan(
        &mut self,
        f: &Frame,
        slot: u16,
    ) -> Option<(usize, i32)> {
        use Instr::*;
        let [Int(limit), cmp, JumpIfFalseKeep(join), GetLocalChecked(lhs) | GetLocal(lhs), GetLocalChecked(array) | GetLocal(array), GetLocalChecked(idx) | GetLocal(idx), rest @ ..] =
            &f.func.code[f.pc..]
        else {
            return None;
        };
        let (offset, rest, extra) = match rest {
            [BinOpInt {
                op: BinKind::Add,
                imm,
            }, tail @ ..] => (*imm, tail, 1),
            _ => (0, rest, 0),
        };
        let [GetPropDyn, op, JumpIfFalse(exit), GetLocalChecked(from) | GetLocal(from), ToNumeric, Step(up), SetLocal(to), Jump(back), ..] =
            rest
        else {
            return None;
        };
        if slot != *idx
            || idx != from
            || from != to
            || lhs == idx
            || array == idx
            || *join as usize != f.pc + 8 + extra
            || *back as usize + 1 != f.pc
        {
            return None;
        }
        let bound = crate::bytecode::cmp_op(cmp)?;
        let compare = crate::bytecode::cmp_op(op)?;
        let Value::Int(mut cursor) = f.locals[slot as usize] else {
            return None;
        };
        let x = f.locals.get(*lhs as usize)?.as_f64()?;
        let storage = f
            .locals
            .get(*array as usize)?
            .as_object()?
            .try_borrow()
            .ok()?;
        let a = storage.array()?;
        if !a.dense || storage.class != ClassId::Array {
            return None;
        }
        let stride = 15 + extra as u64;
        let budget = self.available_steps(1);
        let mut charge = 0;
        for _ in 0..256 {
            if !int_cmp(bound, cursor, *limit) {
                return self
                    .tick_precharged(charge + 4)
                    .then_some((*exit as usize, cursor));
            }
            let Some(y) = cursor
                .checked_add(offset)
                .and_then(|k| a.elements.get(k as usize))
                .and_then(Value::as_f64)
            else {
                break;
            };
            let keep = match compare {
                CmpOp::Ge => x >= y,
                CmpOp::Gt => x > y,
                CmpOp::Le => x <= y,
                CmpOp::Lt => x < y,
                CmpOp::Eq | CmpOp::StrictEq => x == y,
                CmpOp::Ne | CmpOp::StrictNe => x != y,
            };
            if !keep {
                return self
                    .tick_precharged(charge + 9 + extra as u64)
                    .then_some((*exit as usize, cursor));
            }
            if charge + stride > budget {
                break;
            }
            let Some(updated) = cursor.checked_add(if *up { 1 } else { -1 }) else {
                break;
            };
            cursor = updated;
            charge += stride;
        }
        // Resume at the first uncommitted load. Its tick belongs to the
        // next dispatch, including on a cap, a hole or an interrupt.
        self.tick_precharged(charge.checked_sub(1)?)
            .then_some((*back as usize, cursor))
    }

    pub(in crate::vm) fn indexed_pair(
        &mut self,
        f: &Frame,
        left: &Value,
        object: &Gc<JsObject>,
        idx: u16,
        tail: &[Instr],
    ) -> Option<(usize, Option<Value>, Option<i32>)> {
        use Instr::*;
        let Value::Int(i) = f.locals.get(idx as usize)? else {
            return None;
        };
        let (j, skip, op) = match tail {
            [GetPropDyn, op, ..] => (*i, 4, op),
            [BinOpInt {
                op: BinKind::Add,
                imm,
            }, GetPropDyn, op, ..] => (i.checked_add(*imm)?, 5, op),
            _ => return None,
        };
        let o = object.try_borrow().ok()?;
        let a = o.array()?;
        if !a.dense || o.class != ClassId::Array {
            return None;
        }
        let value = a.elements.get(j as usize)?;
        let next = f.pc + skip;
        let (pc, out) = if let BranchCmp {
            op,
            on_true,
            target,
        } = op
        {
            let (x, y) = (left.as_f64()?, value.as_f64()?);
            let taken = |y: f64| {
                let test = match op {
                    CmpOp::Lt => x < y,
                    CmpOp::Le => x <= y,
                    CmpOp::Gt => x > y,
                    CmpOp::Ge => x >= y,
                    CmpOp::Eq | CmpOp::StrictEq => x == y,
                    CmpOp::Ne | CmpOp::StrictNe => x != y,
                };
                test == *on_true
            };
            if taken(y) {
                (*target as usize, None)
            } else {
                // A pure scan may repeat the same comparison with a new
                // numeric index. The left operand must stay invariant. Only
                // commit complete steps, never crossing a poll boundary.
                if let [GetLocalChecked(k) | GetLocal(k), ToNumeric, Step(up), SetLocal(to), Jump(back), ..] =
                    &f.func.code[next..]
                {
                    if *k == idx
                        && k == to
                        && *back as usize + 1 == f.pc
                        && matches!(f.func.code.get(*back as usize), Some(GetLocalChecked(lhs)) if *lhs != idx)
                    {
                        // Bound the contiguous window once. A missing or
                        // non-numeric element leaves its entire step to JS.
                        let remaining = self.available_steps(1).saturating_sub(skip as u64);
                        let funded = if skip == 4 {
                            remaining / 10
                        } else {
                            remaining / 11
                        };
                        let limit = funded.min(256) as usize;
                        let at = j as usize;
                        let mut steps = 0i32;
                        let mut pc = next;
                        let mut consume = |v: &Value| {
                            let Some(n) = v.as_f64() else { return false };
                            steps += 1;
                            if taken(n) {
                                pc = *target as usize;
                                return false;
                            }
                            true
                        };
                        if *up {
                            let start = at + 1;
                            let end = a
                                .elements
                                .len()
                                .min(start + limit)
                                .min(i32::MAX as usize + 1);
                            for v in &a.elements[start..end] {
                                if !consume(v) {
                                    break;
                                }
                            }
                        } else {
                            for v in a.elements[at.saturating_sub(limit)..at].iter().rev() {
                                if !consume(v) {
                                    break;
                                }
                            }
                        }
                        let cursor = if *up {
                            i.checked_add(steps)?
                        } else {
                            i.checked_sub(steps)?
                        };
                        let charge = skip as u64 + steps as u64 * (skip + 6) as u64;
                        self.tick_precharged(charge).then_some(())?;
                        return Some((pc, None, Some(cursor)));
                    }
                }
                (next, None)
            }
        } else {
            (
                next,
                Some(number_pair(crate::bytecode::bin_kind(op)?, left, value)?),
            )
        };
        // Adjacent numeric operands from this same dense array can share
        // the borrow. Fold only the bytecodes actually observed and charged.
        // Refuse non-numbers, holes and dynamic aliases before any write.
        if let Some(first) = &out {
            if let Some((consumed, v)) = Self::dense_rhs(f, object, &a.elements, next, first) {
                let n = skip + consumed;
                if self.tick_precharged(n as u64) {
                    count_event!("dense_rhs");
                    return Some((f.pc + n, Some(v), None));
                }
            }
        }
        self.tick_precharged(skip as u64).then_some(())?;
        count_event!("indexed_pair");
        Some((pc, out, None))
    }
}
