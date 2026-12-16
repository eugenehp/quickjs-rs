//! A region can borrow one dense array or one fixed span of a numeric
//! view. Prove every index is in range before reserving any instructions.
//! No invocation, allocation or interruption is allowed within that span.
use super::*;
use crate::builtins::typedarray::{read_element, write_element, ElementType, RawElement};

pub(super) struct Access {
    pub base: Reg,
    slot: u16,
    max: usize,
    linear: bool,
}
impl Builder {
    pub(super) fn bind_index(&mut self, base: Reg, key: Reg) -> Option<()> {
        let &(slot, _) = self.locals.iter().find(|(_, r)| *r == base)?;
        let access = self.plan.indexed.get_or_insert(Access {
            base,
            slot,
            max: 0,
            linear: false,
        });
        if access.base != base {
            return None;
        }
        if key == self.plan.index {
            access.linear = true;
        } else {
            // A nonnegative constant or an AND with a constant mask.
            // Accept only a fresh temporary, not an assignable local.
            if self.locals.iter().any(|&(_, r)| r == key) {
                return None;
            }
            let mask = match self.plan.body.iter().find(|op| op.dst == key) {
                Some(Compute {
                    op: Op::Binary(BinKind::BitAnd),
                    y,
                    ..
                }) => *y,
                Some(_) => return None,
                None => key,
            };
            let (_, Input::Imm(v)) = self.plan.loads.iter().find(|(r, _)| *r == mask)? else {
                return None;
            };
            access.max = access.max.max(usize::try_from(*v).ok()?);
        }
        Some(())
    }
}

pub(super) struct Batch<'a> {
    pub body: &'a [Compute],
    pub regs: &'a mut [f64; WIDTH],
    pub unary: &'a [i32; WIDTH],
    pub range: core::ops::Range<i32>,
    pub counter: Reg,
    pub charge: u64,
}

pub(super) trait Storage {
    fn read(&self, i: usize) -> f64;
    fn write(&mut self, i: usize, n: f64);
    #[inline]
    fn write_read(&mut self, i: usize, n: f64) -> f64 {
        self.write(i, n);
        self.read(i)
    }
}
impl Storage for &mut [Value] {
    fn read(&self, i: usize) -> f64 {
        self[i].as_f64().expect("numeric range validated")
    }
    fn write(&mut self, i: usize, n: f64) {
        self[i] = Value::number(n);
    }
}
struct View<'a>(&'a mut [u8], ElementType);
impl Storage for View<'_> {
    // Round before forwarding, just as a read from the stored bytes would.
    #[inline(always)]
    fn write_read(&mut self, i: usize, n: f64) -> f64 {
        use ElementType::*;
        macro_rules! put {
            ($value:expr) => {{
                let value = $value;
                let bytes = value.to_le_bytes();
                let offset = i * bytes.len();
                self.0[offset..offset + bytes.len()].copy_from_slice(&bytes);
                value as f64
            }};
        }
        match self.1 {
            Float32 => put!(n as f32),
            Float64 => put!(n),
            Uint8 => put!(int(n) as u8),
            Uint16 => put!(int(n) as u16),
            Uint32 => put!(int(n) as u32),
            Int8 => put!(int(n) as i8),
            Int16 => put!(int(n) as i16),
            Int32 => put!(int(n)),
            _ => {
                self.write(i, n);
                self.read(i)
            }
        }
    }
    #[inline]
    fn read(&self, i: usize) -> f64 {
        let pos = i * self.1.size();
        use ElementType::*;
        match self.1 {
            Uint8 | Uint8Clamped => return self.0[pos] as f64,
            Int8 => return self.0[pos] as i8 as f64,
            Uint16 => return u16::from_le_bytes(self.0[pos..pos + 2].try_into().unwrap()) as f64,
            Int16 => return i16::from_le_bytes(self.0[pos..pos + 2].try_into().unwrap()) as f64,
            Uint32 => return u32::from_le_bytes(self.0[pos..pos + 4].try_into().unwrap()) as f64,
            Int32 => return i32::from_le_bytes(self.0[pos..pos + 4].try_into().unwrap()) as f64,
            Float32 => return f32::from_le_bytes(self.0[pos..pos + 4].try_into().unwrap()) as f64,
            Float64 => return f64::from_le_bytes(self.0[pos..pos + 8].try_into().unwrap()),
            _ => (),
        }
        read_element(self.0, pos, self.1, true)
            .and_then(|v| v.as_f64())
            .expect("numeric view validated")
    }
    #[inline]
    fn write(&mut self, i: usize, n: f64) {
        let pos = i * self.1.size();
        use ElementType::*;
        match self.1 {
            Int8 | Uint8 => self.0[pos] = int(n) as u8,
            Int16 | Uint16 => self.0[pos..pos + 2].copy_from_slice(&(int(n) as u16).to_le_bytes()),
            Int32 | Uint32 => self.0[pos..pos + 4].copy_from_slice(&int(n).to_le_bytes()),
            Float32 => self.0[pos..pos + 4].copy_from_slice(&(n as f32).to_le_bytes()),
            Float64 => self.0[pos..pos + 8].copy_from_slice(&n.to_le_bytes()),
            _ => write_element(self.0, pos, self.1, true, RawElement::Number(n)),
        }
    }
}

impl Batch<'_> {
    #[inline(never)]
    pub(super) fn indexed(&mut self, ctx: &mut Context, f: &Frame, access: &Access) -> Option<()> {
        let Value::Object(o) = f.locals.get(access.slot as usize)? else {
            return None;
        };
        let mut obj = o.try_borrow_mut().ok()?;
        let mut needed = access.max.checked_add(1)?;
        if access.linear {
            if self.range.start < 0 {
                return None;
            }
            needed = needed.max(self.range.end as usize);
        }
        let class = obj.class;
        match &mut obj.data {
            ObjectData::Array(a) if class == ClassId::Array && a.dense => {
                // Do not turn a small loop into an unbounded validation pass.
                if needed > 4096 {
                    return None;
                }
                let values = a.elements.get_mut(..needed)?;
                if !values.iter().all(Value::is_number) {
                    return None;
                }
                if self.masked_writes(ctx, needed, |slot, i| values[slot] = Value::Int(i)) {
                    return Some(());
                }
                self.run(ctx, values)
            }
            ObjectData::View(view) => {
                let ty = ElementType::from_class(class)?;
                if ty.is_bigint() {
                    return None;
                }
                let mut storage = view.buffer.try_borrow_mut().ok()?;
                let ObjectData::Buffer(buf) = &mut storage.data else {
                    return None;
                };
                if buf.detached
                    || buf.immutable
                    || buf.shared
                    || needed > Context::view_len(view, buf, ty)
                {
                    return None;
                }
                let span = buf
                    .bytes
                    .get_mut(view.byte_offset..)?
                    .get_mut(..needed.checked_mul(ty.size())?)?;
                let mut view = View(span, ty);
                // Only forward integers that survive the element conversion.
                // A batch crossing a rounding or wrapping boundary uses the
                // usual ordered conversion path.
                use ElementType::*;
                let exact = match ty {
                    Float64 | Int32 => true,
                    Float32 => self.range.start >= -(1 << 24) && self.range.end <= (1 << 24) + 1,
                    Uint32 => self.range.start >= 0,
                    Int16 => self.range.start >= -32768 && self.range.end <= 32768,
                    Uint16 => self.range.start >= 0 && self.range.end <= 65536,
                    Int8 => self.range.start >= -128 && self.range.end <= 128,
                    Uint8 | Uint8Clamped => self.range.start >= 0 && self.range.end <= 256,
                    _ => false,
                };
                if exact && self.masked_writes(ctx, needed, |slot, i| view.write(slot, i as f64)) {
                    return Some(());
                }
                self.run(ctx, view)
            }
            _ => None,
        }
    }
    // Dense numeric slots have no observable setters. A complete period
    // overwrites every earlier store, even for masks with gaps. Forward
    // immediate reads from the counter, keeping addition order intact.
    fn masked_writes(
        &mut self,
        ctx: &mut Context,
        len: usize,
        mut put: impl FnMut(usize, i32),
    ) -> bool {
        let [key, store, rest @ ..] = self.body else {
            return false;
        };
        let index = self.counter;
        if !matches!(key.op, Op::Binary(BinKind::BitAnd))
            || !matches!(store.op, Op::Transfer(Transfer::Store))
            || key.x != index
            || store.x != key.dst
            || store.y != index
            || key.dst == index
            || key.y == index
            || key.y == key.dst
        {
            return false;
        }
        let mask = int(self.regs[key.y as usize]);
        if !(0..=4095).contains(&mask) || mask as usize >= len || self.range.is_empty() {
            return false;
        }
        let fold = match rest {
            [] => None,
            [read, load, sum]
                if matches!(read.op, Op::Binary(BinKind::BitAnd))
                    && read.x == index
                    && int(self.regs[read.y as usize]) == mask
                    && matches!(load.op, Op::Transfer(Transfer::Load))
                    && load.x == read.dst
                    && matches!(sum.op, Op::Binary(BinKind::Add))
                    && sum.x == sum.dst
                    && sum.y == load.dst
                    && ![key.dst, read.dst, load.dst, index].contains(&sum.dst)
                    && ![key.dst, read.dst, load.dst, sum.dst, index]
                        .iter()
                        .any(|&r| r == key.y || r == read.y)
                    && read.dst != index
                    && load.dst != index =>
            {
                Some((read, load, sum))
            }
            _ => return false,
        };
        if !ctx.tick_precharged(self.charge) {
            return false;
        }
        let period = (mask as u32 + 1).next_power_of_two() as i32;
        let last = self.range.end - 1;
        for i in self.range.start.max(self.range.end.saturating_sub(period))..self.range.end {
            put((i & mask) as usize, i);
        }
        self.regs[index as usize] = last as f64;
        self.regs[key.dst as usize] = (last & mask) as f64;
        if let Some((read, load, sum)) = fold {
            self.regs[read.dst as usize] = (last & mask) as f64;
            self.regs[load.dst as usize] = last as f64;
            let total = &mut self.regs[sum.dst as usize];
            for i in self.range.clone() {
                *total += i as f64;
            }
        }
        true
    }

    pub(super) fn run(&mut self, ctx: &mut Context, mut storage: impl Storage) -> Option<()> {
        if !ctx.tick_precharged(self.charge) {
            return None;
        }
        let regs = &mut *self.regs;
        // Read-only masked gathers on validated numeric storage. Keep the
        // read index and result registers live for the post-loop locals.
        if let [mask, load, sum] = self.body {
            if matches!(mask.op, Op::Binary(BinKind::BitAnd))
                && matches!(load.op, Op::Transfer(Transfer::Load))
                && matches!(sum.op, Op::Binary(BinKind::Add))
                && mask.x == self.counter
                && load.x == mask.dst
                && sum.y == load.dst
                && sum.dst == sum.x
                && ![mask.dst, load.dst, self.counter].contains(&sum.x)
                && ![mask.dst, load.dst, sum.dst, self.counter].contains(&mask.y)
            {
                let bits = int(regs[mask.y as usize]);
                let mut total = regs[sum.x as usize];
                let period = (bits as usize + 1).next_power_of_two();
                if period <= 32 && self.range.len() >= period * 3 {
                    // Hoist numeric element conversion, preserving the exact
                    // mask phase and the addition order for fractional values.
                    let mut terms = [0.; 32];
                    for (i, t) in terms[..period].iter_mut().enumerate() {
                        *t = storage.read(((self.range.start + i as i32) & bits) as usize)
                    }
                    let whole = self.range.len() / period;
                    let prefix = &terms[..period];
                    if total.abs() <= 4503599627370496.
                        && total == total as i64 as f64
                        && total.to_bits() != (-0f64).to_bits()
                        && self.range.len() <= 2048
                        && prefix.iter().all(|&x| x == x as i32 as f64)
                    {
                        total += prefix.iter().sum::<f64>() * whole as f64;
                    } else {
                        for _ in 0..whole {
                            for &value in prefix {
                                total += value
                            }
                        }
                    }
                    for &value in &prefix[..self.range.len() % period] {
                        total += value
                    }
                } else {
                    for i in self.range.clone() {
                        total += storage.read((i & bits) as usize)
                    }
                }
                let i = self.range.end - 1;
                regs[self.counter as usize] = i as f64;
                regs[mask.dst as usize] = (i & bits) as f64;
                regs[load.dst as usize] = storage.read((i & bits) as usize);
                regs[sum.dst as usize] = total;
                return Some(());
            }
        }
        // Forward a store only across a proven equal index. Storage still
        // performs the JS element conversion. Replay the final iteration to
        // materialize every temporary, including otherwise dead locals.
        let mut begin = self.range.start;
        let last = self.range.end - 1;
        if let [a, b, c, d, load, sum] = self.body {
            let index = self.counter;
            let changed = [index, a.dst, b.dst, c.dst, d.dst, load.dst, sum.dst];
            let stable = |r: Reg| !changed.contains(&r);
            if begin < last
                && matches!(sum.op, Op::Binary(BinKind::Add))
                && sum.x == sum.dst
                && sum.y == load.dst
                && matches!(load.op, Op::Transfer(Transfer::Load))
                && changed
                    .iter()
                    .enumerate()
                    .all(|(i, t)| !changed[..i].contains(t))
            {
                let mut total = regs[sum.x as usize];
                if matches!(a.op, Op::Binary(BinKind::BitAnd))
                    && matches!(b.op, Op::Binary(BinKind::Add | BinKind::Mul))
                    && matches!(c.op, Op::Transfer(Transfer::Store))
                    && matches!(d.op, Op::Binary(BinKind::BitAnd))
                    && c.x == a.dst
                    && c.y == b.dst
                    && load.x == d.dst
                    && a.x == index
                    && (b.x == index || b.y == index)
                    && d.x == index
                    && stable(a.y)
                    && stable(if b.x == index { b.y } else { b.x })
                    && stable(d.y)
                    && int(regs[a.y as usize]) == int(regs[d.y as usize])
                {
                    let mask = int(regs[a.y as usize]);
                    let bias = regs[if b.x == index { b.y } else { b.x } as usize];
                    for i in begin..last {
                        let j = (i & mask) as usize;
                        let value = if matches!(b.op, Op::Binary(BinKind::Mul)) {
                            i as f64 * bias
                        } else {
                            i as f64 + bias
                        };
                        total += storage.write_read(j, value);
                    }
                    begin = last;
                } else if matches!(a.op, Op::Binary(BinKind::Add))
                    && matches!(b.op, Op::Binary(BinKind::Mul))
                    && matches!(c.op, Op::Binary(BinKind::Mul))
                    && matches!(d.op, Op::Transfer(Transfer::Store))
                    && a.x == index
                    && b.x == a.dst
                    && c.x == b.dst
                    && d.x == index
                    && d.y == c.dst
                    && load.x == index
                    && stable(a.y)
                    && stable(b.y)
                    && stable(c.y)
                {
                    let (bias, mul, factor) =
                        (regs[a.y as usize], regs[b.y as usize], regs[c.y as usize]);
                    for i in begin..last {
                        total += storage.write_read(i as usize, (i as f64 + bias) * mul * factor);
                    }
                    begin = last;
                }
                regs[sum.dst as usize] = total;
            }
        }
        // A linear store/read pair may consume independent lanes when
        // no other access, recurrence or callback can observe the batch.
        if let [prefix @ .., store, load, sum] = self.body {
            if last - begin >= 16
                && prefix.len() >= 3
                && matches!(store.op, Op::Transfer(Transfer::Store))
                && matches!(load.op, Op::Transfer(Transfer::Load))
                && store.x == self.counter
                && load.x == self.counter
                && matches!(sum.op, Op::Binary(BinKind::Add))
                && sum.dst == sum.x
                && sum.y == load.dst
                && sum.x != load.dst
                && sum.x != self.counter
                && load.dst != self.counter
                && independent(prefix, self.counter, store.y, load.dst, sum.dst)
            {
                let mut terms = [0.; 512];
                let mut acc = regs[sum.dst as usize];
                while last - begin >= 16 {
                    let len = ((last - begin) as usize).min(terms.len()) & !15;
                    if !columns(
                        self.unary,
                        prefix,
                        regs,
                        self.counter,
                        begin,
                        store.y,
                        &mut terms[..len],
                    ) {
                        break;
                    }
                    for &value in &terms[..len] {
                        acc += storage.write_read(begin as usize, value);
                        begin += 1;
                    }
                }
                regs[sum.dst as usize] = acc;
            }
        }
        for i in begin..self.range.end {
            regs[self.counter as usize] = i as f64;
            for ins in self.body {
                let x = regs[ins.x as usize & 63];
                regs[ins.dst as usize & 63] = match ins.op {
                    Op::Transfer(Transfer::Copy) => x,
                    Op::Neg => -x,
                    Op::MathPair(id) => number::binary_numeric(
                        x,
                        regs[ins.y as usize & 63],
                        self.unary[id as usize],
                    ),
                    Op::Math => number::unary_numeric(x, self.unary[ins.y as usize & 63]),
                    Op::Binary(kind) => binary(kind, x, regs[ins.y as usize & 63]),
                    Op::Transfer(Transfer::Load) => storage.read(x as usize),
                    Op::Transfer(Transfer::Store) => {
                        storage.write(x as usize, regs[ins.y as usize & 63]);
                        continue;
                    }
                };
            }
        }
        Some(())
    }
}

fn independent(prefix: &[Compute], counter: Reg, result: Reg, loaded: Reg, sum: Reg) -> bool {
    let mut pending = (1u64 << sum) | (1u64 << loaded);
    for c in prefix {
        if c.dst == counter
            || matches!(c.op, Op::Transfer(Transfer::Store | Transfer::Load))
            || pending & (1 << c.dst) != 0
        {
            return false;
        }
        pending |= 1 << c.dst;
    }
    for c in prefix {
        if pending & (1 << c.x) != 0
            || (matches!(c.op, Op::Binary(_) | Op::MathPair(_)) && pending & (1 << c.y) != 0)
        {
            return false;
        }
        pending &= !(1 << c.dst);
    }
    pending & (1 << result) == 0
}
