//! Sum an affine integer progression only when *every* intermediate
//! addition is exact in binary64. Allocation, branch and tick accounting
//! remain in the original guarded region.
use super::{Action, BinKind, Term};

fn small(x: f64) -> Option<i64> {
    let i = x as i32;
    (x == i as f64).then_some(i as i64)
}

fn progression(t: Term, first: i64, step: i64, count: i64) -> Option<i64> {
    let (slope, offset) = match t {
        Term::Index => (1, 0),
        Term::Constant(x) => (0, small(x)?),
        Term::Binary(BinKind::Add, c, _) => (1, small(c)?),
        Term::Binary(BinKind::Sub, c, true) => (1, -small(c)?),
        Term::Binary(BinKind::Sub, c, false) => (-1, small(c)?),
        Term::Binary(BinKind::Mul, c, _) => (small(c)?, 0),
        Term::Digits(prefix) if first >= 0 && prefix < i32::MAX as usize => {
            // Count boundaries where the decimal spelling gains a digit.
            let mut total = count * (prefix as i64 + 1);
            let end = first + (count - 1) * step;
            let mut threshold = 10;
            while threshold <= end {
                total += if step == 1 {
                    end - threshold.max(first) + 1
                } else if threshold <= first {
                    count
                } else {
                    count - (threshold - first + step - 1) / step
                };
                threshold *= 10;
            }
            return Some(total);
        }
        _ => return None,
    };
    let a = slope * first + offset;
    let b = slope * (first + (count - 1) * step) + offset;
    // At most 2048 increments of 2^40; start is at most 2^52.
    if a.abs().max(b.abs()) > 1_i64 << 40 {
        return None;
    }
    Some((a + b) * count / 2)
}

pub(super) fn fold(sum: f64, first: i32, actions: &[Action], cycles: u64) -> Option<f64> {
    if sum.abs() > 4503599627370496.
        || sum != sum as i64 as f64
        || sum.to_bits() == (-0f64).to_bits()
        || first < 0
        || actions.is_empty()
        || cycles == 0
        || cycles > 2048 / actions.len() as u64
    {
        return None;
    }
    let step = actions.len() as i64;
    let count = cycles as i64;
    if i64::from(first) + step * count > i32::MAX as i64 {
        return None;
    }
    let mut total = sum as i64;
    for (k, &op) in actions.iter().enumerate() {
        let origin = i64::from(first) + k as i64;
        match op {
            Action::Add(t) => total += progression(t, origin, step, count)?,
            Action::Sub(t) => total -= progression(t, origin, step, count)?,
            Action::Skip => {}
        }
    }
    Some(total as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_sum_preserves_sign_rounding_and_partial_cycles() {
        let phase = [
            Action::Add(Term::Index),
            Action::Sub(Term::Binary(BinKind::Sub, 19., false)),
            Action::Skip,
            Action::Add(Term::Digits(4)),
            Action::Sub(Term::Binary(BinKind::Mul, -7., true)),
        ];
        for first in [0, 9, 92, 999, 10129, i32::MAX - 4000] {
            for cycles in [1, 5, 15, 77, 401] {
                let expected =
                    (0..cycles * 5).fold(-200., |a, k| phase[k % 5].run(a, first + k as i32));
                assert_eq!(fold(-200., first, &phase, cycles as u64), Some(expected));
            }
        }
        for initial in [-0., f64::NAN, 0.1, 9_007_199_254_740_992.] {
            assert!(fold(initial, 0, &phase, 4).is_none());
        }
        assert!(fold(1., 0, &[Action::Add(Term::Constant(1.25))], 15).is_none());
        assert!(fold(
            1.,
            1 << 29,
            &[Action::Add(Term::Binary(BinKind::Mul, 1e8, true))],
            15
        )
        .is_none());
    }
}
