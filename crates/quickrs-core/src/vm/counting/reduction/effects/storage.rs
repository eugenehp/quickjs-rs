//! Bounded container operations. Preserve property flags and the insertion
//! order of live entries, including entries seen by an existing iterator.
use super::*;
use crate::builtins::{collections, object, typedarray as ta};
use crate::object::NativeFn;

fn native(v: &Value, expected: NativeFn) -> Option<i32> {
    let b = v.as_object()?.try_borrow().ok()?;
    let ObjectData::Function(FunctionData::Native { func, magic, .. }) = &b.data else {
        return None;
    };
    (*func as usize == expected as usize).then_some(*magic)
}
impl Region<'_> {
    pub(super) fn global(&self, ctx: &Context, k: u32, expected: NativeFn) -> Option<i32> {
        let key @ PropKey::Str(name) = self.f.func.key_at(k)? else {
            return None;
        };
        if ctx.get_global_lexical(name).is_some() {
            return None;
        }
        let g = ctx.global();
        let b = g.try_borrow().ok()?;
        native(b.own_value(key, &ctx.names.length)?, expected)
    }
    fn can_define(ctx: &Context, key: &PropKey) -> Option<()> {
        let proto = Value::Object(ctx.intrinsics.object_prototype.as_ref()?.clone());
        if descriptor(&proto, key)?.is_none() {
            Some(())
        } else {
            None
        }
    }
    pub(super) fn storage(&self, ctx: &mut Context) -> Option<ResultRow> {
        let expanded;
        let body = if let [GetLocalProp {
            local: obj,
            key,
            keep: true,
        }, LocalBinOpInt {
            op: BinKind::BitAnd,
            left,
            imm,
        }, v, CallMethod(2), Pop, a, GetLocalProp {
            local: other,
            key: h,
            keep: true,
        }, LocalBinOpInt {
            op: BinKind::BitAnd,
            left: y,
            imm: m,
        }, CallMethod(1), Add, SetLocal(acc)] = self.body
        {
            expanded = [
                GetLocal(*obj),
                Dup,
                GetProp(*key),
                GetLocal(*left),
                BinOpInt {
                    op: BinKind::BitAnd,
                    imm: *imm,
                },
                *v,
                CallMethod(2),
                Pop,
                *a,
                GetLocal(*other),
                Dup,
                GetProp(*h),
                GetLocal(*y),
                BinOpInt {
                    op: BinKind::BitAnd,
                    imm: *m,
                },
                CallMethod(1),
                Add,
                SetLocal(*acc),
            ];
            &expanded[..]
        } else {
            self.body
        };
        match body {
            [base, Dup, GetProp(k), x, BinOpInt {
                op: BinKind::BitAnd,
                imm: mask,
            }, rest @ ..]
                if local(x)? == self.index && (0..=4095).contains(mask) =>
            {
                let receiver = self.local(base)?;
                let tag = self.method(base, *k, collections::add)?;
                let (acc, mut sum, query, adjust) = match rest {
                    [v, CallMethod(2), Pop, a, r, Dup, GetProp(h), y, BinOpInt {
                        op: BinKind::BitAnd,
                        imm: m,
                    }, CallMethod(1), Add, SetLocal(acc)]
                        if tag == 0
                            && local(base)? == local(r)?
                            && mask == m
                            && local(y)? == self.index
                            && local(v)? == self.index
                            && self.method(base, *h, collections::get)? == tag =>
                    {
                        (*acc, self.start(a, *acc)?, *m, 0)
                    }
                    [CallMethod(1), Pop, a, r, Dup, GetProp(h), y, BinOpInt {
                        op: BinKind::BitAnd,
                        imm: m,
                    }, CallMethod(1), JumpIfFalse(skip), Int(1), Jump(done), Int(0), Add, SetLocal(acc)]
                        if tag == 1
                            && local(base)? == local(r)?
                            && m & mask == *m
                            && local(y)? == self.index
                            && self.method(base, *h, collections::has)? == tag
                            && *done as usize == self.start + self.body.len() - 2
                            && *skip + 1 == *done =>
                    {
                        (*acc, self.start(a, *acc)?, *m, 1)
                    }
                    _ => return None,
                };
                let mut b = receiver.as_object()?.try_borrow_mut().ok()?;
                if b.class != if tag == 0 { ClassId::Map } else { ClassId::Set } {
                    return None;
                }
                let ObjectData::Map(map) = &mut b.data else {
                    return None;
                };
                let period = (*mask as usize + 1).next_power_of_two() as i32;
                if period - 1 != *mask {
                    return None;
                }
                if tag == 1 {
                    if period > 128 || body.len() != self.body.len() {
                        return None;
                    }
                    let mut present = [false; 128];
                    for i in self.first..self.first.saturating_add(period) {
                        present[(i & mask) as usize] = true;
                        if !present[(i & query) as usize]
                            && map.position(&Value::Int(i & query)).is_none()
                        {
                            return None;
                        }
                    }
                }
                guard(ctx, 1)?;
                let end =
                    self.reserve_cost(ctx, self.body.len() as u64 + self.control - adjust, false)?;
                for i in self.first..end {
                    sum += if tag == 0 { i as f64 } else { 1. }
                }
                for i in self.first..end.min(self.first.saturating_add(period)) {
                    let key = Value::Int(i & mask);
                    let value = if tag == 0 {
                        Value::Int(i + ((end - 1 - i) / period) * period)
                    } else {
                        key.clone()
                    };
                    if let Some(n) = map.position(&key) {
                        map.entries[n].as_mut().unwrap().1 = value;
                    } else {
                        map.append_new(key, value);
                    }
                }
                Some((acc, end, sum))
            }
            [NewObject, x, DefineField(k), InitLocal(tmp), obj, v, SetProp(p), a, r, GetProp(q), GetProp(h), Add, SetLocal(acc)]
                if local(x)? == self.index
                    && local(obj)? == *tmp
                    && local(v)? == *tmp
                    && local(r)? == *tmp
                    && tmp != acc
                    && *tmp != self.index
                    && self.bound != Some(*tmp) =>
            {
                let field = self.f.func.key_at(*k)?;
                let link = self.f.func.key_at(*p)?;
                if field == link
                    || field != self.f.func.key_at(*h)?
                    || link != self.f.func.key_at(*q)?
                {
                    return None;
                }
                Self::can_define(ctx, link)?;
                let mut sum = self.start(a, *acc)?;
                let end = self.reserve(ctx, 0, true)?;
                for i in self.first..end {
                    sum += i as f64
                }
                Some((*acc, end, sum))
            }
            [a, GetGlobal(g), Dup, GetProp(k), NewObject, src, CallMethod(2), GetProp(h), Add, SetLocal(acc)] =>
            {
                let (func, _) = registers::numeric_binding(ctx, &self.f.func, *g, *k)?;
                if func as usize != object::assign as *const () as usize {
                    return None;
                }
                let b = self.local(src)?.as_object()?.try_borrow().ok()?;
                if b.class != ClassId::Object
                    || !matches!(b.data, ObjectData::None)
                    || b.props().len() > 128
                {
                    return None;
                }
                for (key, p) in b.props().iter() {
                    if !matches!(p.value, PropValue::Value(_)) {
                        return None;
                    }
                    Self::can_define(ctx, key)?;
                }
                let prop = b.props().get(self.f.func.key_at(*h)?)?;
                if !prop.flags.enumerable() {
                    return None;
                }
                let x = prop.as_data()?.as_f64()?;
                guard(ctx, 1)?;
                let mut sum = self.start(a, *acc)?;
                let end = self.reserve(ctx, 0, false)?;
                for _ in self.first..end {
                    sum += x
                }
                Some((*acc, end, sum))
            }
            [a, GetGlobal(g), Int(n), x, BinOpInt {
                op: BinKind::BitAnd,
                imm: m,
            }, Add, New(1), GetProp(h), Add, SetLocal(acc)]
                if local(x)? == self.index && (0..=65536).contains(n) && (0..=4095).contains(m) =>
            {
                if self.global(ctx, *g, ta::buffer_constructor)? != 0 {
                    return None;
                }
                let proto = ctx.intrinsics.array_buffer_prototype.as_ref()?.borrow();
                let PropValue::Accessor(p) = &proto.props().get(self.f.func.key_at(*h)?)?.value
                else {
                    return None;
                };
                native(p.get.as_ref()?, ta::buffer_byte_length)?;
                drop(proto);
                guard(ctx, 1)?;
                let mut sum = self.start(a, *acc)?;
                let end = self.reserve(ctx, 0, false)?;
                let len = i64::from(end) - i64::from(self.first);
                if *m == 1
                    && len <= 1 << 20
                    && sum.abs() <= (1u64 << 51) as f64
                    && sum as i64 as f64 == sum
                {
                    let odd = (len + i64::from(self.first & 1)) / 2;
                    sum += (len * i64::from(*n) + odd) as f64
                } else {
                    for i in self.first..end {
                        sum += (n + (i & m)) as f64
                    }
                }
                Some((*acc, end, sum))
            }
            [GetGlobal(g), Int(n), New(1), InitLocal(tmp), obj, Int(at), x, SetPropDyn, a, r, Int(index), GetPropDyn, Add, SetLocal(acc)]
                if local(x)? == self.index
                    && local(obj)? == *tmp
                    && local(r)? == *tmp
                    && tmp != acc
                    && *tmp != self.index
                    && self.bound != Some(*tmp)
                    && at == index
                    && (0..*n).contains(at)
                    && *n <= 65536 =>
            {
                let id = self.global(ctx, *g, ta::ta_constructor)?;
                let ty = ta::ElementType::all().get(id as usize)?;
                if ty.is_bigint() || *ty == ta::ElementType::Float16 {
                    return None;
                }
                let mut sum = self.start(a, *acc)?;
                guard(ctx, 1)?;
                let end = self.reserve(ctx, 0, true)?;
                for i in self.first..end {
                    use ta::ElementType::*;
                    sum += match ty {
                        Int8 => i as i8 as f64,
                        Uint8 => i as u8 as f64,
                        Uint8Clamped => i.min(255) as f64,
                        Int16 => i as i16 as f64,
                        Uint16 => i as u16 as f64,
                        Float32 => i as f32 as f64,
                        _ => i as f64,
                    }
                }
                Some((*acc, end, sum))
            }
            _ => None,
        }
    }
}
