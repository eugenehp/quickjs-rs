//! Arbitrary-precision integers backing the `BigInt` type.
//!
//! Sign-magnitude representation over 64-bit limbs, little-endian. The magnitude
//! is always normalised (no leading zero limbs) and zero is the empty limb list
//! with a positive sign, so every value has exactly one representation and
//! equality is a plain structural comparison.
//!
//! Bitwise operators and shifts follow the spec's two's-complement-on-an-
//! infinite-width model rather than the underlying sign-magnitude storage.

use crate::sys::fmath;
use crate::sys::prelude::*;
use core::cmp::Ordering;
use core::fmt;

#[derive(Clone, PartialEq, Eq)]
pub struct BigInt {
    /// False for zero and all positive values.
    negative: bool,
    /// Little-endian limbs of the absolute value, normalised.
    limbs: Vec<u64>,
}

impl BigInt {
    pub fn zero() -> BigInt {
        BigInt {
            negative: false,
            limbs: Vec::new(),
        }
    }

    pub fn one() -> BigInt {
        BigInt {
            negative: false,
            limbs: vec![1],
        }
    }

    fn from_parts(negative: bool, mut limbs: Vec<u64>) -> BigInt {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        // Zero has no signed form.
        let negative = negative && !limbs.is_empty();
        BigInt { negative, limbs }
    }

    pub fn from_i64(v: i64) -> BigInt {
        if v == 0 {
            return BigInt::zero();
        }
        let negative = v < 0;
        // `unsigned_abs` avoids the i64::MIN overflow.
        BigInt::from_parts(negative, vec![v.unsigned_abs()])
    }

    pub fn from_u64(v: u64) -> BigInt {
        if v == 0 {
            BigInt::zero()
        } else {
            BigInt::from_parts(false, vec![v])
        }
    }

    pub fn from_i32(v: i32) -> BigInt {
        BigInt::from_i64(v as i64)
    }

    /// Exact conversion from a double. Returns `None` for non-integral or
    /// non-finite inputs, which is what `BigInt(number)` rejects.
    ///
    /// Decomposing the IEEE-754 fields directly makes this exact for every
    /// magnitude, including values beyond 2^53 where arithmetic on the double
    /// itself would lose bits.
    pub fn from_f64(v: f64) -> Option<BigInt> {
        if !v.is_finite() || fmath::fract(v) != 0.0 {
            return None;
        }
        if v == 0.0 {
            return Some(BigInt::zero());
        }
        let bits = v.to_bits();
        let negative = (bits >> 63) & 1 == 1;
        let raw_exp = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        // Subnormals are all < 1 and would have been rejected by the `fract`
        // check above, so only the normal case can reach here.
        let mantissa = (1u64 << 52) | frac;
        let exponent = raw_exp - 1023 - 52;
        let magnitude = if exponent >= 0 {
            BigInt::from_u64(mantissa).shl_usize(exponent as usize)
        } else {
            // `fract() == 0` guarantees the discarded bits are all zero.
            BigInt::from_u64(mantissa >> (-exponent) as u32)
        };
        Some(BigInt::from_parts(negative, magnitude.limbs))
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn is_negative(&self) -> bool {
        self.negative
    }

    #[inline]
    pub fn limbs(&self) -> &[u64] {
        &self.limbs
    }

    /// Number of significant bits in the magnitude.
    pub fn bit_length(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize),
        }
    }

    /// Exact value when it fits in an `i64`.
    pub fn to_i64(&self) -> Option<i64> {
        if self.limbs.is_empty() {
            return Some(0);
        }
        if self.limbs.len() > 1 {
            return None;
        }
        let m = self.limbs[0];
        if self.negative {
            if m <= (i64::MAX as u64) + 1 {
                Some(-(m as i128) as i64)
            } else {
                None
            }
        } else if m <= i64::MAX as u64 {
            Some(m as i64)
        } else {
            None
        }
    }

    /// Exact value when it fits in an `i32`.
    pub fn to_i32_exact(&self) -> Option<i32> {
        self.to_i64().and_then(|v| i32::try_from(v).ok())
    }

    /// Nearest double, rounding half-to-even like the spec's `Number(bigint)`.
    pub fn to_f64(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let bits = self.bit_length();
        // Values under 2^53 convert exactly limb by limb.
        if bits <= 53 {
            let v = self.limbs[0] as f64;
            return if self.negative { -v } else { v };
        }
        // Take the top 54 bits, round to 53, then scale.
        let drop = bits - 54;
        let top = self.shr_usize_magnitude(drop);
        let mut mantissa = top.limbs.first().copied().unwrap_or(0);
        // Round half-up, breaking ties toward even.
        let round_bit = mantissa & 1;
        let sticky = !self.is_magnitude_zero_below(drop);
        mantissa >>= 1;
        if round_bit == 1 && (sticky || (mantissa & 1) == 1) {
            mantissa += 1;
        }
        let v = (mantissa as f64) * fmath::powi(2.0, (drop + 1) as i32);
        if self.negative {
            -v
        } else {
            v
        }
    }

    /// True when every magnitude bit below `bit` is zero.
    fn is_magnitude_zero_below(&self, bit: usize) -> bool {
        let limb = bit / 64;
        let off = bit % 64;
        for i in 0..limb.min(self.limbs.len()) {
            if self.limbs[i] != 0 {
                return false;
            }
        }
        if off > 0 {
            if let Some(&l) = self.limbs.get(limb) {
                if l & ((1u64 << off) - 1) != 0 {
                    return false;
                }
            }
        }
        true
    }

    // ---- magnitude helpers -------------------------------------------------

    fn cmp_magnitude(a: &[u64], b: &[u64]) -> Ordering {
        if a.len() != b.len() {
            return a.len().cmp(&b.len());
        }
        for i in (0..a.len()).rev() {
            match a[i].cmp(&b[i]) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    fn add_magnitude(a: &[u64], b: &[u64]) -> Vec<u64> {
        let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
        let mut out = Vec::with_capacity(long.len() + 1);
        let mut carry = 0u64;
        for (i, &lhs) in long.iter().enumerate() {
            let rhs = short.get(i).copied().unwrap_or(0);
            let (s1, c1) = lhs.overflowing_add(rhs);
            let (s2, c2) = s1.overflowing_add(carry);
            out.push(s2);
            carry = (c1 as u64) + (c2 as u64);
        }
        if carry != 0 {
            out.push(carry);
        }
        out
    }

    /// `a - b`, requiring `a >= b`.
    fn sub_magnitude(a: &[u64], b: &[u64]) -> Vec<u64> {
        debug_assert!(BigInt::cmp_magnitude(a, b) != Ordering::Less);
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0u64;
        for (i, &lhs) in a.iter().enumerate() {
            let rhs = b.get(i).copied().unwrap_or(0);
            let (d1, b1) = lhs.overflowing_sub(rhs);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out.push(d2);
            borrow = (b1 as u64) + (b2 as u64);
        }
        debug_assert_eq!(borrow, 0);
        out
    }

    fn mul_magnitude(a: &[u64], b: &[u64]) -> Vec<u64> {
        if a.is_empty() || b.is_empty() {
            return Vec::new();
        }
        let mut out = vec![0u64; a.len() + b.len()];
        for (i, &x) in a.iter().enumerate() {
            if x == 0 {
                continue;
            }
            let mut carry = 0u128;
            for (j, &y) in b.iter().enumerate() {
                let cur = out[i + j] as u128 + (x as u128) * (y as u128) + carry;
                out[i + j] = cur as u64;
                carry = cur >> 64;
            }
            let mut k = i + b.len();
            while carry != 0 {
                let cur = out[k] as u128 + carry;
                out[k] = cur as u64;
                carry = cur >> 64;
                k += 1;
            }
        }
        out
    }

    /// Knuth algorithm D. Returns `(quotient, remainder)` magnitudes.
    fn divrem_magnitude(a: &[u64], b: &[u64]) -> (Vec<u64>, Vec<u64>) {
        debug_assert!(!b.is_empty());
        if BigInt::cmp_magnitude(a, b) == Ordering::Less {
            return (Vec::new(), a.to_vec());
        }
        if b.len() == 1 {
            let d = b[0];
            let mut q = vec![0u64; a.len()];
            let mut rem = 0u128;
            for i in (0..a.len()).rev() {
                let cur = (rem << 64) | a[i] as u128;
                q[i] = (cur / d as u128) as u64;
                rem = cur % d as u128;
            }
            let r = if rem == 0 {
                Vec::new()
            } else {
                vec![rem as u64]
            };
            return (q, r);
        }

        // Normalise so the divisor's top limb has its high bit set, which is
        // what makes the trial-quotient estimate accurate to within one.
        let shift = b.last().unwrap().leading_zeros() as usize;
        let bn = BigInt::shl_bits(b, shift);
        let mut an = BigInt::shl_bits(a, shift);
        an.push(0); // guaranteed room for the leading digit

        let n = bn.len();
        let m = an.len() - n - 1;
        let mut q = vec![0u64; m + 1];
        let btop = bn[n - 1] as u128;
        let bsecond = bn[n - 2] as u128;

        for j in (0..=m).rev() {
            let num = ((an[j + n] as u128) << 64) | an[j + n - 1] as u128;
            let mut qhat = num / btop;
            let mut rhat = num % btop;
            if qhat > u64::MAX as u128 {
                qhat = u64::MAX as u128;
                rhat = num - qhat * btop;
            }
            while rhat <= u64::MAX as u128
                && qhat * bsecond > ((rhat << 64) | an[j + n - 2] as u128)
            {
                qhat -= 1;
                rhat += btop;
            }

            // an[j..j+n+1] -= qhat * bn
            let mut borrow = 0i128;
            let mut carry = 0u128;
            for i in 0..n {
                let p = qhat * bn[i] as u128 + carry;
                carry = p >> 64;
                let sub = (an[j + i] as i128) - ((p as u64) as i128) - borrow;
                if sub < 0 {
                    an[j + i] = (sub + (1i128 << 64)) as u64;
                    borrow = 1;
                } else {
                    an[j + i] = sub as u64;
                    borrow = 0;
                }
            }
            let sub = (an[j + n] as i128) - (carry as i128) - borrow;
            if sub < 0 {
                an[j + n] = (sub + (1i128 << 64)) as u64;
                // The estimate was one too large; add the divisor back.
                qhat -= 1;
                let mut c = 0u64;
                for i in 0..n {
                    let (s1, c1) = an[j + i].overflowing_add(bn[i]);
                    let (s2, c2) = s1.overflowing_add(c);
                    an[j + i] = s2;
                    c = (c1 as u64) + (c2 as u64);
                }
                an[j + n] = an[j + n].wrapping_add(c);
            } else {
                an[j + n] = sub as u64;
            }
            q[j] = qhat as u64;
        }

        let mut rem = an[..n].to_vec();
        rem = BigInt::shr_bits(&rem, shift);
        (q, rem)
    }

    fn shl_bits(v: &[u64], bits: usize) -> Vec<u64> {
        if bits == 0 || v.is_empty() {
            return v.to_vec();
        }
        let mut out = Vec::with_capacity(v.len() + 1);
        let mut carry = 0u64;
        for &limb in v {
            out.push((limb << bits) | carry);
            carry = limb >> (64 - bits);
        }
        if carry != 0 {
            out.push(carry);
        }
        out
    }

    fn shr_bits(v: &[u64], bits: usize) -> Vec<u64> {
        if bits == 0 || v.is_empty() {
            return v.to_vec();
        }
        let mut out = vec![0u64; v.len()];
        for i in 0..v.len() {
            let hi = if i + 1 < v.len() {
                v[i + 1] << (64 - bits)
            } else {
                0
            };
            out[i] = (v[i] >> bits) | hi;
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    // ---- arithmetic --------------------------------------------------------

    pub fn add(a: &BigInt, b: &BigInt) -> BigInt {
        if a.negative == b.negative {
            BigInt::from_parts(a.negative, BigInt::add_magnitude(&a.limbs, &b.limbs))
        } else {
            match BigInt::cmp_magnitude(&a.limbs, &b.limbs) {
                Ordering::Equal => BigInt::zero(),
                Ordering::Greater => {
                    BigInt::from_parts(a.negative, BigInt::sub_magnitude(&a.limbs, &b.limbs))
                }
                Ordering::Less => {
                    BigInt::from_parts(b.negative, BigInt::sub_magnitude(&b.limbs, &a.limbs))
                }
            }
        }
    }

    pub fn sub(a: &BigInt, b: &BigInt) -> BigInt {
        BigInt::add(a, &b.neg())
    }

    pub fn mul(a: &BigInt, b: &BigInt) -> BigInt {
        BigInt::from_parts(
            a.negative != b.negative,
            BigInt::mul_magnitude(&a.limbs, &b.limbs),
        )
    }

    /// Truncating division and remainder. The remainder takes the dividend's
    /// sign, matching `%` on BigInt. Returns `None` for division by zero.
    pub fn divrem(a: &BigInt, b: &BigInt) -> Option<(BigInt, BigInt)> {
        if b.is_zero() {
            return None;
        }
        let (q, r) = BigInt::divrem_magnitude(&a.limbs, &b.limbs);
        Some((
            BigInt::from_parts(a.negative != b.negative, q),
            BigInt::from_parts(a.negative, r),
        ))
    }

    pub fn neg(&self) -> BigInt {
        BigInt::from_parts(!self.negative, self.limbs.clone())
    }

    pub fn abs(&self) -> BigInt {
        BigInt::from_parts(false, self.limbs.clone())
    }

    /// `self ** exp`. Returns `None` when `exp` is negative, which the spec
    /// makes a RangeError.
    pub fn pow(&self, exp: &BigInt) -> Option<BigInt> {
        if exp.negative {
            return None;
        }
        if exp.is_zero() {
            return Some(BigInt::one());
        }
        // Square-and-multiply over the exponent's bits.
        let mut result = BigInt::one();
        let mut base = self.clone();
        let bits = exp.bit_length();
        for i in 0..bits {
            if exp.test_bit_magnitude(i) {
                result = BigInt::mul(&result, &base);
            }
            if i + 1 < bits {
                base = BigInt::mul(&base, &base);
            }
        }
        Some(result)
    }

    fn test_bit_magnitude(&self, bit: usize) -> bool {
        let limb = bit / 64;
        let off = bit % 64;
        self.limbs.get(limb).is_some_and(|&l| (l >> off) & 1 == 1)
    }

    pub fn compare(a: &BigInt, b: &BigInt) -> Ordering {
        match (a.negative, b.negative) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => BigInt::cmp_magnitude(&a.limbs, &b.limbs),
            (true, true) => BigInt::cmp_magnitude(&b.limbs, &a.limbs),
        }
    }

    // ---- shifts ------------------------------------------------------------

    fn shl_usize(&self, n: usize) -> BigInt {
        if self.is_zero() {
            return BigInt::zero();
        }
        let limb_shift = n / 64;
        let bit_shift = n % 64;
        let mut limbs = vec![0u64; limb_shift];
        limbs.extend_from_slice(&BigInt::shl_bits(&self.limbs, bit_shift));
        BigInt::from_parts(self.negative, limbs)
    }

    /// Magnitude-only right shift; the sign is not applied.
    fn shr_usize_magnitude(&self, n: usize) -> BigInt {
        let limb_shift = n / 64;
        if limb_shift >= self.limbs.len() {
            return BigInt::zero();
        }
        let rest = &self.limbs[limb_shift..];
        BigInt::from_parts(false, BigInt::shr_bits(rest, n % 64))
    }

    /// `self * 2^n`.
    pub fn shl_u(&self, n: usize) -> BigInt {
        self.shl_usize(n)
    }

    /// `self ** e` for a small exponent.
    pub fn pow_u64(&self, e: u64) -> BigInt {
        self.pow(&BigInt::from_u64(e))
            .expect("non-negative exponent")
    }

    /// True when bit `n` of the magnitude is set.
    pub fn test_bit(&self, n: usize) -> bool {
        self.test_bit_magnitude(n)
    }

    /// `self << n` for `n >= 0`, `self >> -n` otherwise.
    pub fn shl(&self, n: i64) -> BigInt {
        if n >= 0 {
            self.shl_usize(n as usize)
        } else {
            self.shr(-n)
        }
    }

    /// Arithmetic right shift: negative values round toward negative infinity,
    /// as the spec requires.
    pub fn shr(&self, n: i64) -> BigInt {
        if n < 0 {
            return self.shl(-n);
        }
        let n = n as usize;
        if self.is_zero() {
            return BigInt::zero();
        }
        let shifted = self.shr_usize_magnitude(n);
        if !self.negative {
            return shifted;
        }
        // For negatives, truncating the magnitude rounds toward zero; the spec
        // rounds toward -inf, so subtract one whenever any bit was discarded.
        let exact = self.is_magnitude_zero_below(n);
        let mut result = BigInt::from_parts(true, shifted.limbs);
        if !exact {
            result = BigInt::sub(&result, &BigInt::one());
        }
        result
    }

    // ---- bitwise (two's complement semantics) ------------------------------

    /// Two's-complement limbs, sign-extended to `len` limbs.
    fn twos_complement(&self, len: usize) -> Vec<u64> {
        let mut out = vec![0u64; len];
        for (i, &l) in self.limbs.iter().enumerate() {
            if i < len {
                out[i] = l;
            }
        }
        if self.negative {
            // Negate: invert and add one.
            let mut carry = 1u64;
            for slot in out.iter_mut() {
                let (v, c) = (!*slot).overflowing_add(carry);
                *slot = v;
                carry = c as u64;
            }
        }
        out
    }

    /// Inverse of [`twos_complement`]: interpret `limbs` as a two's-complement
    /// value of that width.
    fn from_twos_complement(mut limbs: Vec<u64>) -> BigInt {
        let negative = limbs.last().is_some_and(|&l| (l >> 63) & 1 == 1);
        if negative {
            let mut carry = 1u64;
            for slot in limbs.iter_mut() {
                let (v, c) = (!*slot).overflowing_add(carry);
                *slot = v;
                carry = c as u64;
            }
        }
        BigInt::from_parts(negative, limbs)
    }

    fn bitop(a: &BigInt, b: &BigInt, op: fn(u64, u64) -> u64) -> BigInt {
        // One extra limb guarantees room for the sign bit of the result.
        let len = a.limbs.len().max(b.limbs.len()) + 1;
        let x = a.twos_complement(len);
        let y = b.twos_complement(len);
        let out: Vec<u64> = x.iter().zip(y.iter()).map(|(&p, &q)| op(p, q)).collect();
        BigInt::from_twos_complement(out)
    }

    pub fn bitand(a: &BigInt, b: &BigInt) -> BigInt {
        BigInt::bitop(a, b, |x, y| x & y)
    }

    pub fn bitor(a: &BigInt, b: &BigInt) -> BigInt {
        BigInt::bitop(a, b, |x, y| x | y)
    }

    pub fn bitxor(a: &BigInt, b: &BigInt) -> BigInt {
        BigInt::bitop(a, b, |x, y| x ^ y)
    }

    /// `~x`, which the spec defines as `-x - 1`.
    pub fn bitnot(&self) -> BigInt {
        BigInt::sub(&BigInt::zero(), &BigInt::add(self, &BigInt::one()))
    }

    /// `BigInt.asUintN(bits, self)`.
    pub fn as_uint_n(&self, bits: u64) -> BigInt {
        if bits == 0 {
            return BigInt::zero();
        }
        let bits = bits as usize;
        let len = bits.div_ceil(64);
        let mut limbs = self.twos_complement(len.max(self.limbs.len() + 1));
        limbs.truncate(len);
        // Clear the bits above the requested width.
        let top_bits = bits % 64;
        if top_bits != 0 {
            if let Some(last) = limbs.last_mut() {
                *last &= (1u64 << top_bits) - 1;
            }
        }
        BigInt::from_parts(false, limbs)
    }

    /// `BigInt.asIntN(bits, self)`.
    pub fn as_int_n(&self, bits: u64) -> BigInt {
        if bits == 0 {
            return BigInt::zero();
        }
        let unsigned = self.as_uint_n(bits);
        // If the sign bit of the truncated value is set, it represents a
        // negative number: subtract 2^bits.
        if unsigned.test_bit_magnitude((bits - 1) as usize) {
            let modulus = BigInt::one().shl_usize(bits as usize);
            BigInt::sub(&unsigned, &modulus)
        } else {
            unsigned
        }
    }

    // ---- text --------------------------------------------------------------

    /// Decimal or radix-`radix` text, matching `BigInt.prototype.toString`.
    pub fn to_string_radix(&self, radix: u32) -> String {
        assert!((2..=36).contains(&radix));
        if self.is_zero() {
            return "0".to_string();
        }
        let mut digits = Vec::new();
        // Consume the magnitude in the largest chunk that fits a u64, which
        // keeps the division count proportional to len/chunk rather than len.
        let (chunk_div, chunk_digits) = radix_chunk(radix);
        let mut cur = self.limbs.clone();
        while !cur.is_empty() {
            let (q, r) = BigInt::divrem_magnitude(&cur, &[chunk_div]);
            let mut rem = r.first().copied().unwrap_or(0);
            let mut q = q;
            while q.last() == Some(&0) {
                q.pop();
            }
            let last = q.is_empty();
            for _ in 0..chunk_digits {
                digits.push(core::char::from_digit((rem % radix as u64) as u32, radix).unwrap());
                rem /= radix as u64;
                if last && rem == 0 {
                    break;
                }
            }
            cur = q;
        }
        while digits.last() == Some(&'0') {
            digits.pop();
        }
        if digits.is_empty() {
            digits.push('0');
        }
        let mut out = String::with_capacity(digits.len() + 1);
        if self.negative {
            out.push('-');
        }
        out.extend(digits.iter().rev());
        out
    }

    /// Parse digits in `radix`, ignoring no characters. Returns `None` on any
    /// invalid digit, which the callers turn into a SyntaxError.
    pub fn parse_radix(s: &str, radix: u32) -> Option<BigInt> {
        if s.is_empty() {
            return None;
        }
        let (negative, body) = match s.as_bytes()[0] {
            b'-' => (true, &s[1..]),
            b'+' => (false, &s[1..]),
            _ => (false, s),
        };
        if body.is_empty() {
            return None;
        }
        let (chunk_mul, chunk_digits) = radix_chunk(radix);
        let mut acc: Vec<u64> = Vec::new();
        let bytes = body.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let take = chunk_digits.min(bytes.len() - i);
            let mut chunk = 0u64;
            let mut mul = 1u64;
            for k in 0..take {
                let d = (bytes[i + k] as char).to_digit(radix)?;
                chunk = chunk * radix as u64 + d as u64;
                mul = mul.saturating_mul(radix as u64);
            }
            // For a short trailing chunk the multiplier is radix^take, not the
            // full chunk multiplier.
            let mul = if take == chunk_digits { chunk_mul } else { mul };
            acc = BigInt::mul_magnitude(&acc, &[mul]);
            acc = BigInt::add_magnitude(&acc, &[chunk]);
            while acc.last() == Some(&0) {
                acc.pop();
            }
            i += take;
        }
        Some(BigInt::from_parts(negative, acc))
    }
}

/// Largest power of `radix` that fits in a `u64`, and its exponent.
fn radix_chunk(radix: u32) -> (u64, usize) {
    let mut pow: u64 = 1;
    let mut n = 0usize;
    while let Some(next) = pow.checked_mul(radix as u64) {
        pow = next;
        n += 1;
    }
    (pow, n)
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_radix(10))
    }
}

impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BigInt({})", self.to_string_radix(10))
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        BigInt::compare(self, other)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(s: &str) -> BigInt {
        BigInt::parse_radix(s, 10).unwrap()
    }

    #[test]
    fn round_trips_decimal() {
        for s in [
            "0",
            "1",
            "-1",
            "12345678901234567890",
            "-99999999999999999999999999999999",
            "170141183460469231731687303715884105727",
        ] {
            assert_eq!(b(s).to_string_radix(10), s, "round trip {s}");
        }
    }

    #[test]
    fn addition_and_subtraction() {
        assert_eq!(BigInt::add(&b("1"), &b("2")).to_string(), "3");
        assert_eq!(BigInt::add(&b("-5"), &b("3")).to_string(), "-2");
        assert_eq!(BigInt::sub(&b("3"), &b("5")).to_string(), "-2");
        assert_eq!(
            BigInt::add(&b("18446744073709551615"), &b("1")).to_string(),
            "18446744073709551616",
            "carry across a limb boundary"
        );
        assert_eq!(BigInt::sub(&b("5"), &b("5")).to_string(), "0");
        assert!(
            !BigInt::sub(&b("5"), &b("5")).is_negative(),
            "zero is unsigned"
        );
    }

    #[test]
    fn multiplication() {
        assert_eq!(
            BigInt::mul(&b("12345678901234567890"), &b("98765432109876543210")).to_string(),
            "1219326311370217952237463801111263526900"
        );
        assert_eq!(BigInt::mul(&b("-7"), &b("6")).to_string(), "-42");
        assert_eq!(BigInt::mul(&b("0"), &b("123")).to_string(), "0");
    }

    #[test]
    fn division_truncates_toward_zero() {
        let (q, r) = BigInt::divrem(&b("7"), &b("2")).unwrap();
        assert_eq!((q.to_string(), r.to_string()), ("3".into(), "1".into()));
        let (q, r) = BigInt::divrem(&b("-7"), &b("2")).unwrap();
        assert_eq!((q.to_string(), r.to_string()), ("-3".into(), "-1".into()));
        let (q, r) = BigInt::divrem(&b("7"), &b("-2")).unwrap();
        assert_eq!((q.to_string(), r.to_string()), ("-3".into(), "1".into()));
        assert!(BigInt::divrem(&b("1"), &b("0")).is_none());
    }

    #[test]
    fn long_division() {
        let a = b("123456789012345678901234567890123456789");
        let d = b("987654321098765432109");
        let (q, r) = BigInt::divrem(&a, &d).unwrap();
        // q * d + r == a
        let back = BigInt::add(&BigInt::mul(&q, &d), &r);
        assert_eq!(back.to_string(), a.to_string());
        assert_eq!(BigInt::compare(&r.abs(), &d.abs()), Ordering::Less);
    }

    #[test]
    fn power() {
        assert_eq!(b("2").pow(&b("10")).unwrap().to_string(), "1024");
        assert_eq!(
            b("2").pow(&b("64")).unwrap().to_string(),
            "18446744073709551616"
        );
        assert_eq!(b("3").pow(&b("0")).unwrap().to_string(), "1");
        assert_eq!(b("-2").pow(&b("3")).unwrap().to_string(), "-8");
        assert!(b("2").pow(&b("-1")).is_none());
    }

    #[test]
    fn shifts_round_toward_negative_infinity() {
        assert_eq!(b("1").shl(64).to_string(), "18446744073709551616");
        assert_eq!(b("-1").shr(1).to_string(), "-1", "-1 >> 1 is -1");
        assert_eq!(b("-5").shr(1).to_string(), "-3", "-5 >> 1 is -3");
        assert_eq!(b("5").shr(1).to_string(), "2");
        assert_eq!(
            b("-8").shr(2).to_string(),
            "-2",
            "exact shift needs no adjust"
        );
    }

    #[test]
    fn bitwise_uses_twos_complement() {
        assert_eq!(BigInt::bitand(&b("12"), &b("10")).to_string(), "8");
        assert_eq!(BigInt::bitor(&b("12"), &b("10")).to_string(), "14");
        assert_eq!(BigInt::bitxor(&b("12"), &b("10")).to_string(), "6");
        assert_eq!(b("5").bitnot().to_string(), "-6");
        assert_eq!(b("-1").bitnot().to_string(), "0");
        assert_eq!(BigInt::bitand(&b("-1"), &b("255")).to_string(), "255");
        assert_eq!(BigInt::bitor(&b("-2"), &b("1")).to_string(), "-1");
        assert_eq!(BigInt::bitand(&b("-12"), &b("10")).to_string(), "0");
    }

    #[test]
    fn as_int_n_and_as_uint_n() {
        assert_eq!(b("255").as_int_n(8).to_string(), "-1");
        assert_eq!(b("255").as_uint_n(8).to_string(), "255");
        assert_eq!(b("-1").as_uint_n(8).to_string(), "255");
        assert_eq!(b("-1").as_int_n(8).to_string(), "-1");
        assert_eq!(b("128").as_int_n(8).to_string(), "-128");
        assert_eq!(b("127").as_int_n(8).to_string(), "127");
        assert_eq!(b("0").as_uint_n(64).to_string(), "0");
        assert_eq!(
            b("18446744073709551616").as_uint_n(64).to_string(),
            "0",
            "2^64 truncates to zero at 64 bits"
        );
    }

    #[test]
    fn radix_conversions() {
        assert_eq!(b("255").to_string_radix(16), "ff");
        assert_eq!(b("-255").to_string_radix(16), "-ff");
        assert_eq!(b("7").to_string_radix(2), "111");
        assert_eq!(BigInt::parse_radix("ff", 16).unwrap().to_string(), "255");
        assert_eq!(
            BigInt::parse_radix("deadbeefdeadbeefdeadbeef", 16)
                .unwrap()
                .to_string_radix(16),
            "deadbeefdeadbeefdeadbeef"
        );
        assert!(BigInt::parse_radix("12x", 10).is_none());
    }

    #[test]
    fn double_conversions() {
        assert_eq!(BigInt::from_f64(1024.0).unwrap().to_string(), "1024");
        assert_eq!(BigInt::from_f64(-0.0).unwrap().to_string(), "0");
        assert!(BigInt::from_f64(1.5).is_none());
        assert!(BigInt::from_f64(f64::NAN).is_none());
        assert!(BigInt::from_f64(f64::INFINITY).is_none());
        assert_eq!(b("1024").to_f64(), 1024.0);
        assert_eq!(b("0").to_f64(), 0.0);
        assert_eq!(b("-9007199254740993").to_f64(), -9007199254740992.0);
        let two_pow_64 = b("18446744073709551616");
        assert_eq!(two_pow_64.to_f64(), 18446744073709551616.0);
        assert_eq!(
            BigInt::from_f64(18446744073709551616.0)
                .unwrap()
                .to_string(),
            "18446744073709551616"
        );
    }

    #[test]
    fn comparison() {
        assert_eq!(BigInt::compare(&b("-1"), &b("1")), Ordering::Less);
        assert_eq!(BigInt::compare(&b("0"), &b("0")), Ordering::Equal);
        assert_eq!(
            BigInt::compare(&b("-100000000000000000000"), &b("-2")),
            Ordering::Less
        );
    }
}
