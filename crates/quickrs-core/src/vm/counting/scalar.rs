//! Reduce the live operand chain of an ordered sum. A pure dead store is
//! still materialized on the last complete iteration of every charged block.
use super::*;

#[inline]
fn fold(mut sum: f64, range: core::ops::Range<i32>, term: impl Fn(i32) -> f64) -> f64 {
    for i in range {
        sum += term(i)
    }
    sum
}
// Under this bound every partial sum fits exactly in a double.
#[inline]
fn bit_sum(start: f64, range: core::ops::Range<i32>, term: impl Fn(i32) -> i32) -> f64 {
    if !range.is_empty()
        && range.len() <= 2048
        && start.abs() <= 4503599627370496.
        && start == start as i64 as f64
    {
        start + range.map(|i| i64::from(term(i))).sum::<i64>() as f64
    } else {
        fold(start, range, |i| term(i) as f64)
    }
}

pub(super) fn accumulate(
    body: &[Compute],
    r: &mut [f64; WIDTH],
    unary: &[i32; WIDTH],
    index: Reg,
    range: core::ops::Range<i32>,
) -> bool {
    use BinKind::*;
    let Some((sum, ops)) = body.split_last() else {
        return false;
    };
    if !matches!(sum.op, Op::Binary(Add)) || sum.x != sum.dst || sum.y == sum.x || range.len() < 8 {
        return false;
    }
    let start = r[sum.x as usize];
    // A monotonic step still needs its original rounding at each add.
    // Select the builtin once, retaining all transient values at exit.
    if let [step, term] = ops {
        if let (Op::Binary(Add), Op::Math) = (step.op, term.op) {
            let writes = [step.dst, term.dst, sum.dst, index];
            if step.dst == step.x
                && term.x == step.dst
                && term.dst == sum.y
                && !writes.contains(&step.y)
                && writes
                    .iter()
                    .enumerate()
                    .all(|(i, v)| !writes[..i].contains(v))
            {
                let kind = unary[term.y as usize];
                let mut x = r[step.x as usize];
                let delta = r[step.y as usize];
                let mut total = start;
                macro_rules! ordered {
                    ($tag:expr) => {{
                        for _ in range.clone() {
                            x += delta;
                            total += number::unary_numeric(x, $tag);
                        }
                    }};
                }
                match kind {
                    0 => ordered!(0),
                    1 => ordered!(1),
                    2 => ordered!(2),
                    3 => ordered!(3),
                    4 => ordered!(4),
                    5 => ordered!(5),
                    26 => ordered!(26),
                    _ => return false,
                }
                r[step.dst as usize] = x;
                r[term.dst as usize] = number::unary_numeric(x, kind);
                r[sum.dst as usize] = total;
                r[index as usize] = (range.end - 1) as f64;
                return true;
            }
        }
    }
    // Keep a changing source and accumulator in registers. The update
    // must round before the expression, and the sum must stay ordered.
    if let [step, term] = ops {
        let writes = [step.dst, term.dst, sum.dst, index];
        if step.x == step.dst
            && term.x == step.dst
            && sum.y == term.dst
            && matches!(step.op, Op::Binary(Add))
            && !writes.contains(&step.y)
            && !writes.contains(&term.y)
            && writes
                .iter()
                .enumerate()
                .all(|(i, v)| !writes[..i].contains(v))
        {
            let (mut x, delta, k) = (r[step.x as usize], r[step.y as usize], r[term.y as usize]);
            let mut total = start;
            macro_rules! ordered {
                ($op:tt) => {{
                    for _ in range.clone() { x += delta; total += x $op k; }
                    x $op k
                }}
            }
            r[term.dst as usize] = match term.op {
                Op::Binary(Add) => ordered!(+),
                Op::Binary(Sub) => ordered!(-),
                Op::Binary(Mul) => ordered!(*),
                Op::Binary(Div) => ordered!(/),
                Op::Binary(Mod) => ordered!(%),
                _ => return false,
            };
            r[step.dst as usize] = x;
            r[sum.dst as usize] = total;
            r[index as usize] = (range.end - 1) as f64;
            count_event!("ordered_step");
            return true;
        }
    }
    // An index divided by an invariant and combined with a bit mask
    // is a common coordinate conversion. Keep IEEE division (including
    // signed zero), ToInt32 and the accumulator's exact rounding order.
    // A compiler temporary may be reused for both operations.
    if let [quotient, mask] = ops {
        let written = [index, sum.dst, quotient.dst, mask.dst];
        if matches!(quotient.op, Op::Binary(Div))
            && quotient.x == index
            && mask.x == quotient.dst
            && mask.dst == sum.y
            && !written[..2].contains(&quotient.dst)
            && !written[..2].contains(&mask.dst)
            && !written.contains(&quotient.y)
            && !written.contains(&mask.y)
        {
            let d = r[quotient.y as usize];
            let m = int(r[mask.y as usize]);
            let last = range.end - 1;
            let head = range.start..last;
            // For positive integral divisors the exact quotient is less
            // than 2^31 and any nonzero fraction is many ulps from a
            // truncation boundary. Every partial integer sum is exact.
            let total = if d >= 2.
                && d == d as i32 as f64
                && head.start >= 0
                && head.len() <= 2048
                && start.abs() <= 4503599627370496.
                && start == start as i64 as f64
            {
                let divisor = d as i32;
                let mut cursor = head.start;
                let mut q = cursor / divisor;
                let mut total = 0i64;
                while cursor < head.end {
                    let next = (q + 1).saturating_mul(divisor).min(head.end);
                    let value = match mask.op {
                        Op::Binary(BitOr) => q | m,
                        Op::Binary(BitAnd) => q & m,
                        Op::Binary(BitXor) => q ^ m,
                        _ => return false,
                    };
                    total += i64::from(value) * i64::from(next - cursor);
                    q += 1;
                    cursor = next;
                }
                start + total as f64
            } else {
                match mask.op {
                    Op::Binary(BitOr) => fold(start, head, |i| (int(i as f64 / d) | m) as f64),
                    Op::Binary(BitAnd) => fold(start, head, |i| (int(i as f64 / d) & m) as f64),
                    Op::Binary(BitXor) => fold(start, head, |i| (int(i as f64 / d) ^ m) as f64),
                    _ => return false,
                }
            };
            r[index as usize] = last as f64;
            quotient.apply(r, unary);
            mask.apply(r, unary);
            r[sum.dst as usize] = total + r[sum.y as usize];
            count_event!("integer_quotient");
            return true;
        }
    }
    // Resolve both intrinsic identities once per charged tile. Keep
    // operand order for equal signed zeros, NaN, and crossed bounds.
    if let [step, inner, outer] = ops {
        if let (Op::Binary(Add), Op::MathPair(a), Op::MathPair(b)) = (step.op, inner.op, outer.op) {
            let writes = [index, step.dst, inner.dst, outer.dst, sum.dst];
            if step.x == step.dst
                && inner.x == step.dst
                && outer.y == inner.dst
                && sum.y == outer.dst
                && !writes.contains(&step.y)
                && !writes.contains(&inner.y)
                && !writes.contains(&outer.x)
                && writes
                    .iter()
                    .enumerate()
                    .all(|(i, v)| !writes[..i].contains(v))
            {
                let (mut x, delta, bound, limit) = (
                    r[step.x as usize],
                    r[step.y as usize],
                    r[inner.y as usize],
                    r[outer.x as usize],
                );
                let (mut mid, mut result, mut total) = (0., 0., start);
                macro_rules! accumulate_bounds {
                    ($first:expr, $second:expr) => {{
                        for _ in range.clone() {
                            x += delta;
                            mid = number::binary_numeric(x, bound, $first);
                            result = number::binary_numeric(limit, mid, $second);
                            total += result;
                        }
                    }};
                }
                // Nonzero bounds cannot tie with opposite signed zero.
                // With finite inputs a monotone step cannot generate NaN.
                let kinds = (unary[a as usize], unary[b as usize]);
                if x.is_finite()
                    && delta.is_finite()
                    && bound.is_finite()
                    && limit.is_finite()
                    && bound != 0.0
                    && limit != 0.0
                {
                    macro_rules! clamp_ordered {
                        ($a:tt,$b:tt)=>{{
                            for _ in range.clone(){
                                x+=delta;
                                mid=if x $a bound{x}else{bound};
                                result=if limit $b mid{limit}else{mid};
                                total+=result;
                            }
                        }}
                    }
                    match kinds {
                        (number::MIN, number::MAX) => clamp_ordered!(<,>),
                        (number::MAX, number::MIN) => clamp_ordered!(>,<),
                        _ => return false,
                    }
                } else {
                    match kinds {
                        (number::MIN, number::MAX) => accumulate_bounds!(number::MIN, number::MAX),
                        (number::MAX, number::MIN) => accumulate_bounds!(number::MAX, number::MIN),
                        _ => return false,
                    }
                }
                r[step.dst as usize] = x;
                r[inner.dst as usize] = mid;
                r[outer.dst as usize] = result;
                r[sum.dst as usize] = total;
                r[index as usize] = (range.end - 1) as f64;
                count_event!("ordered_bounds");
                return true;
            }
        }
    }
    // Loop-carried step, product and bias. No reassociation or FMA.
    if let [step, mul, bias] = ops {
        if matches!(step.op, Op::Binary(Add))
            && matches!(mul.op, Op::Binary(Mul))
            && matches!(bias.op, Op::Binary(Add))
            && step.dst == step.x
            && mul.x == step.dst
            && bias.x == mul.dst
            && sum.y == bias.dst
        {
            let writes = [step.dst, mul.dst, bias.dst, sum.dst, index];
            if !writes.contains(&step.y)
                && !writes.contains(&mul.y)
                && !writes.contains(&bias.y)
                && writes
                    .iter()
                    .enumerate()
                    .all(|(i, v)| !writes[..i].contains(v))
            {
                let (mut v, delta, k, shift) = (
                    r[step.x as usize],
                    r[step.y as usize],
                    r[mul.y as usize],
                    r[bias.y as usize],
                );
                let mut total = start;
                for _ in range.clone() {
                    v += delta;
                    total += v * k + shift
                }
                r[step.x as usize] = v;
                r[mul.dst as usize] = v * k;
                r[bias.dst as usize] = v * k + shift;
                r[sum.dst as usize] = total;
                r[index as usize] = (range.end - 1) as f64;
                return true;
            }
        }
    }
    let mut assigned = (1u64 << sum.x) | (1u64 << index);
    for op in ops {
        if assigned & (1 << op.dst) != 0 {
            return false;
        }
        assigned |= 1 << op.dst;
    }
    // Any use before definition of a changed register is a recurrence.
    let mut pending = assigned & !(1 << index);
    for op in ops {
        if pending & (1 << op.x) != 0
            || (matches!(op.op, Op::Binary(_) | Op::MathPair(_)) && pending & (1 << op.y) != 0)
        {
            return false;
        }
        pending &= !(1 << op.dst);
    }
    let last = range.end - 1;
    let invariant = |k: Reg| assigned & (1 << k) == 0;
    let before = range.start..last;
    let mut total = if invariant(sum.y) {
        let v = r[sum.y as usize];
        fold(start, before, |_| v)
    } else if sum.y == index {
        fold(start, before, |i| i as f64)
    } else if let Some(op) = ops.iter().find(|op| op.dst == sum.y) {
        if invariant(op.x) && matches!(op.op, Op::Transfer(Transfer::Copy)) {
            let v = r[op.x as usize];
            fold(start, before, |_| v)
        } else if op.x == index && matches!(op.op, Op::Neg) {
            fold(start, before, |i| -(i as f64))
        } else if op.x == index && invariant(op.y) && matches!(op.op, Op::Binary(_)) {
            let v = r[op.y as usize];
            let b = int(v);
            match op.op {
                Op::Binary(BitAnd) => bit_sum(start, before, |i| i & b),
                Op::Binary(BitOr) => bit_sum(start, before, |i| i | b),
                Op::Binary(BitXor) => bit_sum(start, before, |i| i ^ b),
                Op::Binary(Div) => fold(start, before, |i| i as f64 / v),
                Op::Binary(Mul) => fold(start, before, |i| i as f64 * v),
                Op::Binary(Add) => fold(start, before, |i| i as f64 + v),
                Op::Binary(Sub) => fold(start, before, |i| i as f64 - v),
                Op::Binary(Shl) => fold(start, before, |i| i.wrapping_shl(b as u32) as f64),
                Op::Binary(Shr) => fold(start, before, |i| i.wrapping_shr(b as u32) as f64),
                Op::Binary(UShr) => {
                    fold(start, before, |i| (i as u32).wrapping_shr(b as u32) as f64)
                }
                _ => return false,
            }
        } else if matches!(op.op, Op::Binary(UShr))
            && invariant(op.y)
            && ops
                .iter()
                .any(|v| v.dst == op.x && matches!(v.op, Op::Neg) && v.x == index)
        {
            let b = int(r[op.y as usize]) as u32;
            fold(start, before, |i| {
                (i.wrapping_neg() as u32).wrapping_shr(b) as f64
            })
        } else {
            // A single-use chain has no cross-lane dependencies. Retain
            // expression order while moving dispatch outside the lane loop.
            let mut chain = [op; 8];
            let mut len = 0;
            let mut reg = sum.y;
            while reg != index {
                let Some(item) = ops.iter().find(|v| v.dst == reg) else {
                    return false;
                };
                if len == chain.len()
                    || !matches!(item.op, Op::Binary(_) if invariant(item.y))
                        && !matches!(item.op, Op::Neg | Op::Math | Op::Transfer(Transfer::Copy))
                {
                    return false;
                }
                chain[len] = item;
                len += 1;
                reg = item.x;
            }
            if let Some(v) = affine_sum(start, before.clone(), &chain[..len], r, unary) {
                count_event!("affine_sum");
                v
            } else {
                let mut v = start;
                let mut lanes = [0.; 64];
                let mut i = before.start;
                while i < last {
                    let n = (i64::from(last) - i64::from(i)).min(64) as usize;
                    for (k, value) in lanes[..n].iter_mut().enumerate() {
                        *value = (i + k as i32) as f64
                    }
                    for item in chain[..len].iter().rev() {
                        match item.op {
                            Op::Neg => {
                                for x in &mut lanes[..n] {
                                    *x = -*x
                                }
                                continue;
                            }
                            Op::Transfer(Transfer::Copy) => continue,
                            Op::Math => {
                                let input = lanes;
                                number::unary_lanes(&input, &mut lanes, unary[item.y as usize]);
                                continue;
                            }
                            _ => {}
                        }
                        let Op::Binary(op) = item.op else {
                            unreachable!()
                        };
                        let scalar = r[item.y as usize];
                        let slice = &mut lanes[..n];
                        match op {
                            Add => {
                                for value in slice {
                                    *value += scalar
                                }
                            }
                            Sub => {
                                for value in slice {
                                    *value -= scalar
                                }
                            }
                            Mul => {
                                for value in slice {
                                    *value *= scalar
                                }
                            }
                            Div => {
                                for value in slice {
                                    *value /= scalar
                                }
                            }
                            Pow if scalar == 2. => {
                                for value in slice {
                                    *value *= *value
                                }
                            }
                            _ => return false,
                        }
                    }
                    for value in &lanes[..n] {
                        v += *value
                    }
                    i += n as i32;
                }
                v
            }
        }
    } else {
        return false;
    };
    r[index as usize] = last as f64;
    for op in ops {
        op.apply(r, unary)
    }
    total += r[sum.y as usize];
    r[sum.x as usize] = total;
    count_event!("scalar_chain");
    true
}

/// Evaluate a scaled, translated index with optional rounding or a square in a
/// single ordered pass. All right operands are invariant by construction.
/// The caller still executes the final iteration to publish every local.
fn affine_sum(
    start: f64,
    range: core::ops::Range<i32>,
    reversed: &[&Compute],
    r: &[f64; WIDTH],
    unary: &[i32; WIDTH],
) -> Option<f64> {
    let mut nodes = reversed
        .iter()
        .rev()
        .filter(|op| !matches!(op.op, Op::Transfer(Transfer::Copy)));
    let (shift, scale) = (nodes.next()?, nodes.next()?);
    if !matches!(shift.op, Op::Binary(BinKind::Add))
        || !matches!(scale.op, Op::Binary(BinKind::Mul))
    {
        return None;
    }
    let (b, k) = (r[shift.y as usize], r[scale.y as usize]);
    match nodes.next() {
        None => Some(fold(start, range, |i| (i as f64 + b) * k)),
        Some(op) if matches!(op.op, Op::Math) && nodes.next().is_none() => {
            use crate::sys::fmath;
            match unary[op.y as usize] {
                // Truncation is floor over this monotone, nonnegative
                // range. Keep the normal path for -0, overflow and NaN.
                1 if k > 0.
                    && range.start as f64 + b > 0.
                    && (range.end as f64 + b) * k < 2147483648. =>
                {
                    Some(fold(start, range, |i| ((i as f64 + b) * k) as i32 as f64))
                }
                1 => Some(fold(start, range, |i| fmath::floor((i as f64 + b) * k))),
                2 => Some(fold(start, range, |i| fmath::ceil((i as f64 + b) * k))),
                _ => None,
            }
        }
        Some(op)
            if matches!(op.op, Op::Binary(BinKind::Pow))
                && r[op.y as usize] == 2.
                && nodes.next().is_none() =>
        {
            Some(fold(start, range, |i| {
                let v = (i as f64 + b) * k;
                v * v
            }))
        }
        _ => None,
    }
}

/// An addition DAG with the induction variable as its only input yields an
/// integer multiple of that variable. Bound *every* addition by 2^52.
/// No expressions involving the running total or a live-in temporary qualify.
pub(super) fn index_series(
    body: &[Compute],
    r: &mut [f64; WIDTH],
    unary: &[i32; WIDTH],
    index: Reg,
    range: core::ops::Range<i32>,
) -> bool {
    if range.start < 0
        || !(8..=2048).contains(&range.len())
        || !matches!(body[0].op, Op::Binary(BinKind::Add))
    {
        return false;
    }
    let Some((sum, ops)) = body.split_last() else {
        return false;
    };
    if !matches!(sum.op, Op::Binary(BinKind::Add)) || sum.dst != sum.x || sum.x == index {
        return false;
    }
    let mut units = [0u16; WIDTH];
    units[index as usize] = 1;
    for op in ops {
        if op.dst == index || op.dst == sum.dst {
            return false;
        }
        let x = units[op.x as usize];
        if x == 0 {
            return false;
        }
        units[op.dst as usize] = match op.op {
            Op::Transfer(Transfer::Copy) => x,
            Op::Binary(BinKind::Add) => {
                let y = units[op.y as usize];
                if y == 0 || x + y > 512 {
                    return false;
                }
                x + y
            }
            _ => return false,
        };
    }
    let scale = units[sum.y as usize] as i64;
    let start = r[sum.x as usize];
    if scale == 0 || start.abs() > (1u64 << 51) as f64 || start as i64 as f64 != start {
        return false;
    }
    let last = range.end - 1;
    let delta = (range.start as i64 + last as i64) * range.len() as i64 / 2 * scale;
    r[index as usize] = last as f64;
    for op in ops {
        op.apply(r, unary);
    }
    r[sum.x as usize] = start + delta as f64;
    count_event!("index_series");
    true
}
