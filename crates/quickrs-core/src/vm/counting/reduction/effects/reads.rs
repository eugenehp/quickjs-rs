//! Numeric data properties can be read without materializing JS values.
//! Each batch has to revalidate every receiver. Inherited data, accessors,
//! holes, proxies and unusual descriptors stay with the general planner.
use super::*;

fn own_number(value: &Value, key: &PropKey) -> Option<f64> {
    let obj = value.as_object()?.try_borrow().ok()?;
    if obj.class != ClassId::Object || !matches!(obj.data, ObjectData::None) {
        return None;
    }
    obj.props().get(key)?.as_data()?.as_f64()
}

impl Region<'_> {
    pub(super) fn field_sum(&self, ctx: &mut Context) -> Option<ResultRow> {
        let (read, slot, values, period) = match self.body {
            [a, b, GetProp(prop), Add, SetLocal(to)] => {
                let k = self.f.func.key_at(*prop)?;
                let n = own_number(self.local(b)?, k)?;
                let mut sum = self.start(a, *to)?;
                let end = self.reserve(ctx, 0, false)?;
                let count = (end - self.first) as u64;
                if let Some(result) =
                    integer::fold(sum, self.first, &[Action::Add(Term::Constant(n))], count)
                {
                    sum = result;
                } else {
                    for _ in 0..count {
                        sum += n;
                    }
                }
                count_event!("own_number_sum");
                return Some((*to, end, sum));
            }
            [a, b, i, BinOpInt {
                op: BinKind::BitAnd,
                imm: mask,
            }, GetPropDyn, GetProp(prop), Add, SetLocal(to)]
                if local(i)? == self.index && (0..32).contains(mask) =>
            {
                let k = self.f.func.key_at(*prop)?;
                let obj = self.local(b)?.as_object()?.try_borrow().ok()?;
                if obj.class != ClassId::Array {
                    return None;
                }
                let arr = obj.array()?;
                if !arr.dense || arr.length <= *mask as u32 {
                    return None;
                }
                let period = (*mask as usize + 1).next_power_of_two();
                let mut values = [0.; 32];
                for (phase, dest) in values.iter_mut().take(period).enumerate() {
                    let pos = (self.first as usize + phase) & *mask as usize;
                    *dest = own_number(arr.elements.get(pos)?, k)?;
                }
                (a, *to, values, period)
            }
            _ => return None,
        };
        let mut sum = self.start(read, slot)?;
        let end = self.reserve(ctx, 0, false)?;
        let count = (end - self.first) as usize;
        // Up to 2048 signed int32 additions keep all partial sums inside
        // the exact binary64 integer range. Otherwise preserve each rounding.
        let mut start = 0;
        if sum.abs() <= 4503599627370496.
            && sum == sum as i64 as f64
            && sum.to_bits() != (-0f64).to_bits()
            && values[..period].iter().all(|&n| n == n as i32 as f64)
        {
            let cycle: f64 = values[..period].iter().sum();
            sum += cycle * ((count / period) as f64);
            start = count / period * period;
        }
        for i in start..count {
            sum += values[i & (period - 1)];
        }
        count_event!("dense_number_sum");
        Some((slot, end, sum))
    }
}
