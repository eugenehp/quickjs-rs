//! Exact conversions between doubles and their textual forms.
//!
//! JavaScript pins down number formatting far more tightly than C does, and in
//! two places it differs from what Rust's own formatting produces:
//!
//! * `toFixed`/`toExponential`/`toPrecision` round ties *away from zero* -- the
//!   spec picks "the larger n" -- whereas Rust rounds ties to even. `(0.5)
//!   .toFixed(0)` is `"1"` in JavaScript and `"0"` under `format!("{:.0}")`.
//! * `Number.prototype.toString(radix)` for a radix other than 10 must emit the
//!   *shortest* digit string that reads back as the same double, which Rust has
//!   no equivalent of.
//!
//! Both are handled here with exact big-integer arithmetic, so no result depends
//! on intermediate floating-point rounding.

use crate::num::bigint::BigInt;
use crate::sys::fmath;
use crate::sys::prelude::*;
use core::cmp::Ordering;

/// How to break a rounding tie.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tie {
    /// Round the magnitude up. This is what the `Number.prototype` formatters
    /// require.
    AwayFromZero,
    /// Round to the nearest even digit, used when picking the closest double.
    ToEven,
}

/// A finite double split into exact fields: `value == sign * mantissa * 2^exp`.
#[derive(Clone, Copy, Debug)]
pub struct Decomposed {
    pub negative: bool,
    pub mantissa: u64,
    pub exp: i32,
}

/// Split a finite, non-zero double into `mantissa * 2^exp`.
pub fn decompose(x: f64) -> Option<Decomposed> {
    if !x.is_finite() || x == 0.0 {
        return None;
    }
    let bits = x.to_bits();
    let negative = (bits >> 63) & 1 == 1;
    let raw_exp = ((bits >> 52) & 0x7FF) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mantissa, exp) = if raw_exp == 0 {
        // Subnormal: no implicit leading bit, fixed exponent.
        (frac, -1074)
    } else {
        ((1u64 << 52) | frac, raw_exp - 1075)
    };
    Some(Decomposed {
        negative,
        mantissa,
        exp,
    })
}

/// The double nearest to `num / den`, rounding ties to even, exactly as IEEE-754
/// requires. Both arguments must be positive.
///
/// This is the shared core of correctly-rounded string parsing and of the
/// round-trip check used when searching for the shortest representation.
pub fn rational_to_f64(num: &BigInt, den: &BigInt) -> f64 {
    debug_assert!(!den.is_zero());
    if num.is_zero() {
        return 0.0;
    }

    // Scale so that the quotient lands in [2^52, 2^53): 53 significand bits.
    let mut shift: i64 = 53 - (num.bit_length() as i64 - den.bit_length() as i64);
    // The bit-length estimate can be off by one in either direction; fix it up
    // after the first exact division.
    let (mut q, mut r) = scaled_divrem(num, den, shift);
    while q.bit_length() > 53 {
        shift -= 1;
        let (q2, r2) = scaled_divrem(num, den, shift);
        q = q2;
        r = r2;
    }
    while q.bit_length() < 53 {
        shift += 1;
        let (q2, r2) = scaled_divrem(num, den, shift);
        q = q2;
        r = r2;
    }

    // value == q * 2^-shift, with q holding exactly 53 bits.
    let mut exp2 = -shift;

    // Subnormal range: the result cannot hold 53 significant bits, so drop the
    // excess *before* rounding to avoid rounding twice.
    const MIN_EXP: i64 = -1074;
    if exp2 < MIN_EXP {
        let drop = (MIN_EXP - exp2) as usize;
        if drop >= 53 {
            return 0.0;
        }
        // Fold the discarded bits into the remainder so the sticky bit survives.
        let lost_nonzero = !r.is_zero() || (0..drop).any(|i| q.test_bit(i));
        let kept = q.shr(drop as i64);
        let half_bit = q.test_bit(drop - 1);
        let rest_nonzero = lost_nonzero || (0..drop.saturating_sub(1)).any(|i| q.test_bit(i));
        let mut m = kept.to_i64().unwrap_or(0) as u64;
        if half_bit && (rest_nonzero || (m & 1) == 1) {
            m += 1;
        }
        return (m as f64) * exp2_f64(MIN_EXP as i32);
    }

    // Round to nearest, ties to even, using the exact remainder.
    let twice_r = r.shl_u(1);
    let mut m = q;
    match BigInt::compare(&twice_r, den) {
        Ordering::Greater => m = BigInt::add(&m, &BigInt::one()),
        Ordering::Equal => {
            if m.test_bit(0) {
                m = BigInt::add(&m, &BigInt::one());
            }
        }
        Ordering::Less => {}
    }
    // Rounding up can carry into a 54th bit.
    if m.bit_length() > 53 {
        m = m.shr(1);
        exp2 += 1;
    }

    let mant = match m.to_i64() {
        Some(v) => v as u64,
        None => return f64::INFINITY,
    };
    let value = (mant as f64) * exp2_f64(exp2 as i32);
    if value.is_infinite() {
        f64::INFINITY
    } else {
        value
    }
}

/// `2^e` as a double, saturating at the extremes rather than trapping.
fn exp2_f64(e: i32) -> f64 {
    if e >= 1024 {
        return f64::INFINITY;
    }
    if e < -1074 {
        return 0.0;
    }
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        // Subnormal: build 2^-1074 and scale up.
        f64::from_bits(1) * fmath::powi(2.0, e + 1074)
    }
}

/// `divrem(num * 2^shift, den)` for either sign of `shift`.
fn scaled_divrem(num: &BigInt, den: &BigInt, shift: i64) -> (BigInt, BigInt) {
    let (n, d) = if shift >= 0 {
        (num.shl_u(shift as usize), den.clone())
    } else {
        (num.clone(), den.shl_u((-shift) as usize))
    };
    BigInt::divrem(&n, &d).expect("non-zero denominator")
}

/// `value` as the exact fraction `num / den`, both positive.
fn as_fraction(d: &Decomposed) -> (BigInt, BigInt) {
    let m = BigInt::from_u64(d.mantissa);
    if d.exp >= 0 {
        (m.shl_u(d.exp as usize), BigInt::one())
    } else {
        (m, BigInt::one().shl_u((-d.exp) as usize))
    }
}

/// Digits and exponent of a positive finite double.
///
/// The value is `0.d[0]d[1]... * radix^exp`, i.e. the radix point sits *before*
/// the first digit. Digits are raw values in `0..radix`, never ASCII.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Digits {
    pub digits: Vec<u8>,
    pub exp: i32,
}

/// `floor(log_radix(x)) + 1` for positive `x`, computed exactly.
fn estimate_exponent(num: &BigInt, den: &BigInt, radix: u32) -> i32 {
    // log2(x) is bracketed by the bit lengths; convert to the target radix and
    // then correct exactly against radix^(e-1) <= x < radix^e.
    let log2 = num.bit_length() as f64 - den.bit_length() as f64;
    let mut e = fmath::floor(log2 / fmath::log2(radix as f64)) as i32 + 1;

    // Exact correction. Each step moves one power, and the estimate is never off
    // by more than a couple.
    loop {
        // Is x >= radix^e ?
        let (lo, hi) = pow_fraction(radix, e);
        // x >= radix^e  <=>  num * hi >= lo * den
        let lhs = BigInt::mul(num, &hi);
        let rhs = BigInt::mul(&lo, den);
        if BigInt::compare(&lhs, &rhs) != Ordering::Less {
            e += 1;
            continue;
        }
        let (lo1, hi1) = pow_fraction(radix, e - 1);
        let lhs = BigInt::mul(num, &hi1);
        let rhs = BigInt::mul(&lo1, den);
        if BigInt::compare(&lhs, &rhs) == Ordering::Less {
            e -= 1;
            continue;
        }
        return e;
    }
}

/// `radix^e` as the fraction `(numerator, denominator)`, handling negative `e`.
fn pow_fraction(radix: u32, e: i32) -> (BigInt, BigInt) {
    let base = BigInt::from_u64(radix as u64);
    if e >= 0 {
        (base.pow_u64(e as u64), BigInt::one())
    } else {
        (BigInt::one(), base.pow_u64((-e) as u64))
    }
}

/// Round a positive double to exactly `precision` significant digits in `radix`.
pub fn significant_digits(x: f64, radix: u32, precision: usize, tie: Tie) -> Digits {
    debug_assert!(x > 0.0 && x.is_finite());
    debug_assert!(precision >= 1);
    let d = decompose(x).expect("finite non-zero");
    let (num, den) = as_fraction(&d);
    let mut exp = estimate_exponent(&num, &den, radix);

    // F = round(x * radix^(precision - exp)) is an integer with exactly
    // `precision` digits.
    let mut f = round_scaled(&num, &den, radix, precision as i32 - exp, tie);

    // Rounding up can push the value to radix^precision, one digit too wide.
    let limit = BigInt::from_u64(radix as u64).pow_u64(precision as u64);
    if BigInt::compare(&f, &limit) != Ordering::Less {
        exp += 1;
        f = round_scaled(&num, &den, radix, precision as i32 - exp, tie);
    }

    Digits {
        digits: to_digit_vec(&f, radix, precision),
        exp,
    }
}

/// `round(num / den * radix^scale)` with the requested tie rule.
fn round_scaled(num: &BigInt, den: &BigInt, radix: u32, scale: i32, tie: Tie) -> BigInt {
    let (pn, pd) = pow_fraction(radix, scale);
    let n = BigInt::mul(num, &pn);
    let d = BigInt::mul(den, &pd);
    let (q, r) = BigInt::divrem(&n, &d).expect("non-zero denominator");
    let twice_r = r.shl_u(1);
    match BigInt::compare(&twice_r, &d) {
        Ordering::Greater => BigInt::add(&q, &BigInt::one()),
        Ordering::Less => q,
        Ordering::Equal => match tie {
            Tie::AwayFromZero => BigInt::add(&q, &BigInt::one()),
            Tie::ToEven => {
                if q.test_bit(0) {
                    BigInt::add(&q, &BigInt::one())
                } else {
                    q
                }
            }
        },
    }
}

/// Big integer to a fixed-width, most-significant-first digit vector.
fn to_digit_vec(v: &BigInt, radix: u32, width: usize) -> Vec<u8> {
    let s = v.to_string_radix(radix);
    let mut out: Vec<u8> = s
        .bytes()
        .map(|b| match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'z' => b - b'a' + 10,
            _ => 0,
        })
        .collect();
    // Left-pad when rounding produced fewer digits than requested.
    while out.len() < width {
        out.insert(0, 0);
    }
    out.truncate(width);
    out
}

/// Largest digit count that can ever be needed for a round trip in `radix`.
/// Radix 2 needs the full 1075-bit span; higher radixes need proportionally
/// fewer digits.
fn max_round_trip_digits(radix: u32) -> usize {
    // 53 significand bits plus slack, converted into the target radix.
    let per_digit = fmath::log2(radix as f64);
    (fmath::ceil(1080.0 / per_digit) as usize).max(2)
}

/// The shortest digit string in `radix` that reads back as exactly `x`.
///
/// Mirrors the search upstream performs in `js_dtoa`'s free format: try
/// increasing precisions until the value round-trips.
pub fn shortest_digits(x: f64, radix: u32) -> Digits {
    debug_assert!(x > 0.0 && x.is_finite());
    let max = max_round_trip_digits(radix);
    for precision in 1..=max {
        let cand = significant_digits(x, radix, precision, Tie::ToEven);
        if digits_to_f64(&cand, radix) == x {
            return trim_trailing_zeros(cand);
        }
    }
    trim_trailing_zeros(significant_digits(x, radix, max, Tie::ToEven))
}

fn trim_trailing_zeros(mut d: Digits) -> Digits {
    while d.digits.len() > 1 && *d.digits.last().unwrap() == 0 {
        d.digits.pop();
    }
    d
}

/// Read a digit string back as the nearest double. Used to verify round trips.
pub fn digits_to_f64(d: &Digits, radix: u32) -> f64 {
    if d.digits.iter().all(|&c| c == 0) {
        return 0.0;
    }
    let mut mantissa = BigInt::zero();
    let base = BigInt::from_u64(radix as u64);
    for &digit in &d.digits {
        mantissa = BigInt::add(
            &BigInt::mul(&mantissa, &base),
            &BigInt::from_u64(digit as u64),
        );
    }
    // value == mantissa * radix^(exp - len)
    let scale = d.exp - d.digits.len() as i32;
    let (pn, pd) = pow_fraction(radix, scale);
    rational_to_f64(&BigInt::mul(&mantissa, &pn), &pd)
}

#[inline]
fn digit_char(d: u8) -> char {
    if d < 10 {
        (b'0' + d) as char
    } else {
        (b'a' + d - 10) as char
    }
}

// ---------------------------------------------------------------------------
// ECMAScript-facing formatters
// ---------------------------------------------------------------------------

/// `Number::toString(x)` with radix 10 -- the algorithm in ECMA-262 6.1.6.1.20.
pub fn number_to_string(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x == 0.0 {
        // Covers -0, which prints without a sign.
        return "0".to_string();
    }
    if x < 0.0 {
        return format!("-{}", number_to_string(-x));
    }
    if x.is_infinite() {
        return "Infinity".to_string();
    }

    // Rust's `{:e}` yields the shortest round-tripping decimal, which is exactly
    // the `s` and `n` the spec asks for.
    let (digits, n) = shortest_decimal(x);
    format_decimal(&digits, n)
}

/// Shortest round-tripping decimal digits of a positive finite double, plus the
/// spec's `n` such that the value is `0.digits * 10^n`.
fn shortest_decimal(x: f64) -> (Vec<u8>, i32) {
    let s = format!("{:e}", x);
    // Always of the form `d[.ddd]e[-]dd`.
    let (mantissa, exp) = s
        .split_once('e')
        .expect("LowerExp always emits an exponent");
    let exp: i32 = exp.parse().expect("integer exponent");
    let digits: Vec<u8> = mantissa
        .bytes()
        .filter(|&b| b != b'.')
        .map(|b| b - b'0')
        .collect();
    // `{:e}` normalises to one digit before the point, so the value is
    // `d.ddd * 10^exp` == `0.dddd * 10^(exp+1)`.
    let mut digits = digits;
    while digits.len() > 1 && *digits.last().unwrap() == 0 {
        digits.pop();
    }
    (digits, exp + 1)
}

/// Lay out decimal digits per ECMA-262 6.1.6.1.20 steps 5-10.
fn format_decimal(digits: &[u8], n: i32) -> String {
    let k = digits.len() as i32;
    let text: String = digits.iter().map(|&d| digit_char(d)).collect();

    if k <= n && n <= 21 {
        // Integer with trailing zeros.
        let mut out = text;
        out.extend(core::iter::repeat('0').take((n - k) as usize));
        out
    } else if 0 < n && n <= 21 {
        // Radix point inside the digits.
        format!("{}.{}", &text[..n as usize], &text[n as usize..])
    } else if -6 < n && n <= 0 {
        // Leading zeros after the point.
        let zeros: String = "0".repeat((-n) as usize);
        format!("0.{}{}", zeros, text)
    } else {
        // Exponential notation.
        let e = n - 1;
        let sign = if e >= 0 { '+' } else { '-' };
        if k == 1 {
            format!("{}e{}{}", text, sign, e.abs())
        } else {
            format!("{}.{}e{}{}", &text[..1], &text[1..], sign, e.abs())
        }
    }
}

/// `Number.prototype.toString(radix)` for a radix other than 10.
///
/// Like upstream, the integer part is emitted in full and the fraction uses the
/// fewest digits that still round-trip.
pub fn number_to_string_radix(x: f64, radix: u32) -> String {
    debug_assert!((2..=36).contains(&radix));
    if radix == 10 {
        return number_to_string(x);
    }
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    if x < 0.0 {
        return format!("-{}", number_to_string_radix(-x, radix));
    }
    if x.is_infinite() {
        return "Infinity".to_string();
    }

    let d = shortest_digits(x, radix);
    let k = d.digits.len() as i32;
    let n = d.exp;
    let text: String = d.digits.iter().map(|&c| digit_char(c)).collect();

    if n >= k {
        // Pure integer; pad with zeros.
        let mut out = text;
        out.extend(core::iter::repeat('0').take((n - k) as usize));
        out
    } else if n > 0 {
        format!("{}.{}", &text[..n as usize], &text[n as usize..])
    } else {
        let zeros: String = "0".repeat((-n) as usize);
        format!("0.{}{}", zeros, text)
    }
}

/// `Number.prototype.toFixed`. `frac_digits` is in `0..=100`.
pub fn to_fixed(x: f64, frac_digits: usize) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-Infinity" } else { "Infinity" }.to_string();
    }
    // The spec switches to the default representation past 10^21.
    if fmath::abs(x) >= 1e21 {
        return number_to_string(x);
    }
    // `(-0).toFixed(2)` is `"0.00"`, so only a genuinely negative value is signed.
    let negative = x < 0.0;
    let ax = fmath::abs(x);
    if ax == 0.0 {
        let body = if frac_digits == 0 {
            "0".to_string()
        } else {
            format!("0.{}", "0".repeat(frac_digits))
        };
        return body;
    }

    // Exact fixed-point rounding: n = round(ax * 10^frac_digits), ties up.
    let d = decompose(ax).expect("finite non-zero");
    let (num, den) = as_fraction(&d);
    let scaled = round_scaled(&num, &den, 10, frac_digits as i32, Tie::AwayFromZero);
    let mut text = scaled.to_string_radix(10);

    let body = if frac_digits == 0 {
        text
    } else {
        while text.len() <= frac_digits {
            text.insert(0, '0');
        }
        let split = text.len() - frac_digits;
        format!("{}.{}", &text[..split], &text[split..])
    };
    // The sign survives even when the magnitude rounds away, which is why
    // `(-0.0001).toFixed(2)` is `"-0.00"`.
    if negative {
        format!("-{}", body)
    } else {
        body
    }
}

/// `Number.prototype.toExponential`. `frac_digits` of `None` means "as many
/// digits as needed to round-trip".
pub fn to_exponential(x: f64, frac_digits: Option<usize>) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-Infinity" } else { "Infinity" }.to_string();
    }
    let negative = x < 0.0;
    let ax = fmath::abs(x);

    let (digits, e) = if ax == 0.0 {
        let count = frac_digits.unwrap_or(0) + 1;
        (vec![0u8; count], 0i32)
    } else {
        match frac_digits {
            Some(f) => {
                let d = significant_digits(ax, 10, f + 1, Tie::AwayFromZero);
                (d.digits, d.exp - 1)
            }
            None => {
                let (digits, n) = shortest_decimal(ax);
                (digits, n - 1)
            }
        }
    };

    let text: String = digits.iter().map(|&d| digit_char(d)).collect();
    let sign = if e >= 0 { '+' } else { '-' };
    let body = if text.len() == 1 {
        format!("{}e{}{}", text, sign, e.abs())
    } else {
        format!("{}.{}e{}{}", &text[..1], &text[1..], sign, e.abs())
    };
    if negative {
        format!("-{}", body)
    } else {
        body
    }
}

/// `Number.prototype.toPrecision`. `precision` is in `1..=100`.
pub fn to_precision(x: f64, precision: usize) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 { "-Infinity" } else { "Infinity" }.to_string();
    }
    let negative = x < 0.0;
    let ax = fmath::abs(x);

    if ax == 0.0 {
        let body = if precision == 1 {
            "0".to_string()
        } else {
            format!("0.{}", "0".repeat(precision - 1))
        };
        return if negative { format!("-{}", body) } else { body };
    }

    let d = significant_digits(ax, 10, precision, Tie::AwayFromZero);
    let e = d.exp - 1;
    let text: String = d.digits.iter().map(|&c| digit_char(c)).collect();

    let body = if e < -6 || e >= precision as i32 {
        // Exponential form.
        let sign = if e >= 0 { '+' } else { '-' };
        if text.len() == 1 {
            format!("{}e{}{}", text, sign, e.abs())
        } else {
            format!("{}.{}e{}{}", &text[..1], &text[1..], sign, e.abs())
        }
    } else if e == precision as i32 - 1 {
        text
    } else if e >= 0 {
        let split = (e + 1) as usize;
        format!("{}.{}", &text[..split], &text[split..])
    } else {
        let zeros: String = "0".repeat((-(e + 1)) as usize);
        format!("0.{}{}", zeros, text)
    };

    if negative {
        format!("-{}", body)
    } else {
        body
    }
}

// ---------------------------------------------------------------------------
// Text -> number
// ---------------------------------------------------------------------------

/// Which spellings of a numeric literal the caller is willing to accept.
///
/// These mirror the `JS_ATOD_*` flags upstream: the lexer, `Number(string)`,
/// and `parseFloat` each accept a different subset of the grammar.
#[derive(Clone, Copy, Default, Debug)]
pub struct NumberSyntax {
    /// Reject a fraction or exponent; only an integer body is consumed.
    pub int_only: bool,
    /// Accept the `0b` and `0o` prefixes alongside `0x`.
    pub bin_oct: bool,
    /// Accept a bare leading `0` as octal, per Annex B.
    pub legacy_octal: bool,
    /// Accept `_` between digits.
    pub underscores: bool,
    /// Accept a leading `+`/`-`.
    pub sign: bool,
    /// Accept the literal `Infinity`.
    pub infinity: bool,
    /// Accept the `0x` prefix. `parseFloat` does not: it reads `0x12` as the
    /// number zero followed by ignored text.
    pub hex: bool,
}

impl NumberSyntax {
    /// What the tokenizer accepts for a `NumericLiteral`.
    pub fn literal() -> NumberSyntax {
        NumberSyntax {
            bin_oct: true,
            legacy_octal: true,
            underscores: true,
            hex: true,
            ..Default::default()
        }
    }

    /// What `Number(string)` accepts for a `StringNumericLiteral`.
    pub fn string_numeric() -> NumberSyntax {
        NumberSyntax {
            bin_oct: true,
            sign: true,
            infinity: true,
            hex: true,
            ..Default::default()
        }
    }

    /// What `parseFloat` accepts.
    pub fn parse_float() -> NumberSyntax {
        NumberSyntax {
            sign: true,
            infinity: true,
            ..Default::default()
        }
    }
}

/// A successfully scanned numeric literal.
#[derive(Clone, Debug, PartialEq)]
pub struct Scanned {
    pub value: f64,
    /// Bytes consumed from the start of the input.
    pub len: usize,
    /// True when the literal carried a `n` suffix and is therefore a BigInt.
    /// The caller re-reads the digits with [`BigInt::parse_radix`].
    pub bigint: bool,
    /// Radix the body was written in, for the BigInt re-read.
    pub radix: u32,
    /// The digit body with separators removed, for the BigInt re-read.
    pub digits: String,
}

/// Scan a numeric literal at the start of `s`.
///
/// Returns `None` when `s` does not begin with a number the given syntax
/// accepts. Leading whitespace is *not* skipped; callers that allow it strip it
/// first, because the set of whitespace characters differs between the lexer and
/// `Number(string)`.
pub fn scan_number(s: &str, syntax: NumberSyntax) -> Option<Scanned> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut negative = false;

    if syntax.sign && i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        negative = bytes[i] == b'-';
        i += 1;
    }

    if syntax.infinity && s[i..].starts_with("Infinity") {
        return Some(Scanned {
            value: if negative {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            },
            len: i + "Infinity".len(),
            bigint: false,
            radix: 10,
            digits: String::new(),
        });
    }

    // Radix prefixes.
    let mut radix = 10u32;
    // A literal that starts with `0` and keeps going -- legacy octal, or the
    // Annex B decimal form -- admits no separators, and neither does a bare
    // `0`: only `NonZeroDigit` forms do.
    let mut allow_underscores = syntax.underscores;
    if i < bytes.len() && bytes[i] == b'0' {
        let next_is_digit = bytes.get(i + 1).is_some_and(|b| b.is_ascii_digit());
        let has_prefix = matches!(
            bytes.get(i + 1),
            Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
        );
        if next_is_digit || !has_prefix {
            allow_underscores = false;
        }
    }
    if i + 1 < bytes.len() && bytes[i] == b'0' {
        match bytes[i + 1] {
            b'x' | b'X' if syntax.hex => {
                radix = 16;
                i += 2;
            }
            b'b' | b'B' if syntax.bin_oct => {
                radix = 2;
                i += 2;
            }
            b'o' | b'O' if syntax.bin_oct => {
                radix = 8;
                i += 2;
            }
            b'0'..=b'7' if syntax.legacy_octal => {
                // Annex B legacy octal, but only when every digit is octal; an
                // `8` or `9` anywhere makes it a decimal literal instead.
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if bytes[i + 1..j].iter().all(|b| (b'0'..=b'7').contains(b)) {
                    radix = 8;
                    i += 1;
                }
            }
            _ => {}
        }
    }

    let digits_start = i;
    let mut digits = String::new();
    let mut saw_digit = false;
    let mut last_was_underscore = false;

    // Integer part.
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'_' && allow_underscores {
            // Separators must sit between two digits.
            if !saw_digit || last_was_underscore {
                return None;
            }
            last_was_underscore = true;
            i += 1;
            continue;
        }
        match (c as char).to_digit(radix) {
            Some(_) => {
                digits.push(c as char);
                saw_digit = true;
                last_was_underscore = false;
                i += 1;
            }
            None => break,
        }
    }
    if last_was_underscore {
        return None;
    }

    // BigInt suffix. Only valid on an integer body with no fraction or exponent.
    if saw_digit && bytes.get(i) == Some(&b'n') {
        // A legacy-octal body (`0123n`) is not a valid BigInt, but an explicitly
        // prefixed one (`0o123n`) is; the difference is whether a prefix letter
        // precedes the digits.
        let explicit_prefix = digits_start >= 2
            && matches!(
                bytes.get(digits_start - 1),
                Some(b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
            );
        if radix == 10 || explicit_prefix {
            let value = digits_to_double(&digits, radix);
            return Some(Scanned {
                value: if negative { -value } else { value },
                len: i + 1,
                bigint: true,
                radix,
                digits: if negative {
                    format!("-{digits}")
                } else {
                    digits
                },
            });
        }
    }

    // The ban on separators covers the integer digits only: `0.1_0` and
    // `0e1_0` are ordinary decimal literals.
    let allow_underscores = syntax.underscores;

    let mut is_float = false;
    if radix == 10 && !syntax.int_only {
        // Fraction.
        if i < bytes.len() && bytes[i] == b'.' {
            is_float = true;
            i += 1;
            digits.push('.');
            let mut last_underscore = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'_' && allow_underscores {
                    if last_underscore || !saw_digit {
                        return None;
                    }
                    last_underscore = true;
                    i += 1;
                    continue;
                }
                if c.is_ascii_digit() {
                    digits.push(c as char);
                    saw_digit = true;
                    last_underscore = false;
                    i += 1;
                } else {
                    break;
                }
            }
            if last_underscore {
                return None;
            }
        }
        if !saw_digit {
            return None;
        }
        // Exponent.
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            let mut j = i + 1;
            let mut exp = String::new();
            if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                exp.push(bytes[j] as char);
                j += 1;
            }
            let exp_digits_start = j;
            while j < bytes.len()
                && (bytes[j].is_ascii_digit() || (bytes[j] == b'_' && syntax.underscores))
            {
                if bytes[j] != b'_' {
                    exp.push(bytes[j] as char);
                }
                j += 1;
            }
            // A lone `e` is not part of the number; stop before it.
            if j > exp_digits_start {
                digits.push('e');
                digits.push_str(&exp);
                i = j;
                is_float = true;
            }
        }
    }

    if !saw_digit {
        return None;
    }

    let value = if is_float {
        // Rust's parser is correctly rounded for decimal input of any length.
        digits.parse::<f64>().unwrap_or(f64::NAN)
    } else {
        digits_to_double(&digits, radix)
    };

    Some(Scanned {
        value: if negative { -value } else { value },
        len: i,
        bigint: false,
        radix,
        digits: if negative {
            format!("-{digits}")
        } else {
            digits
        },
    })
}

/// Exact conversion of an integer digit string in `radix` to the nearest double.
fn digits_to_double(digits: &str, radix: u32) -> f64 {
    if digits.is_empty() {
        return 0.0;
    }
    if radix == 10 {
        // Correctly rounded, and much faster than the big-integer path.
        if let Ok(v) = digits.parse::<f64>() {
            return v;
        }
    }
    match BigInt::parse_radix(digits, radix) {
        Some(b) => rational_to_f64(&b.abs(), &BigInt::one()),
        None => f64::NAN,
    }
}

/// `parseInt(string, radix)` -- consume as many valid digits as possible and
/// ignore whatever follows, rather than requiring the whole input to parse.
pub fn parse_int_prefix(s: &str, radix: u32) -> f64 {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut negative = false;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        negative = bytes[i] == b'-';
        i += 1;
    }
    let mut radix = radix;
    if (radix == 16 || radix == 0)
        && i + 1 < bytes.len()
        && bytes[i] == b'0'
        && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
    {
        radix = 16;
        i += 2;
    } else if radix == 0 {
        radix = 10;
    }
    if !(2..=36).contains(&radix) {
        return f64::NAN;
    }
    let start = i;
    while i < bytes.len() && (bytes[i] as char).is_digit(radix) {
        i += 1;
    }
    if i == start {
        return f64::NAN;
    }
    let value = digits_to_double(&s[start..i], radix);
    if negative {
        -value
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_to_string_matches_spec_layout() {
        assert_eq!(number_to_string(0.0), "0");
        assert_eq!(number_to_string(-0.0), "0", "negative zero prints unsigned");
        assert_eq!(number_to_string(1.0), "1");
        assert_eq!(number_to_string(-1.0), "-1");
        assert_eq!(number_to_string(1.5), "1.5");
        assert_eq!(number_to_string(0.1), "0.1");
        assert_eq!(
            number_to_string(1e21),
            "1e+21",
            "switches to exponential at 1e21"
        );
        assert_eq!(number_to_string(1e20), "100000000000000000000");
        assert_eq!(number_to_string(1e-6), "0.000001");
        assert_eq!(number_to_string(1e-7), "1e-7", "switches below 1e-6");
        assert_eq!(
            number_to_string(123456789012345680000.0),
            "123456789012345680000"
        );
        assert_eq!(number_to_string(f64::NAN), "NaN");
        assert_eq!(number_to_string(f64::INFINITY), "Infinity");
        assert_eq!(number_to_string(f64::NEG_INFINITY), "-Infinity");
        assert_eq!(number_to_string(5e-324), "5e-324", "smallest subnormal");
        assert_eq!(
            number_to_string(1.7976931348623157e308),
            "1.7976931348623157e+308"
        );
    }

    #[test]
    fn to_fixed_rounds_ties_away_from_zero() {
        // The case where Rust's half-to-even formatting would disagree.
        assert_eq!(to_fixed(0.5, 0), "1");
        assert_eq!(to_fixed(1.5, 0), "2");
        assert_eq!(
            to_fixed(2.5, 0),
            "3",
            "spec picks the larger n, not the even one"
        );
        assert_eq!(to_fixed(-2.5, 0), "-3");

        assert_eq!(
            to_fixed(1.005, 2),
            "1.00",
            "1.005 is below the tie in binary"
        );
        assert_eq!(to_fixed(1.45, 1), "1.4");
        assert_eq!(to_fixed(0.0, 2), "0.00");
        // Not pi: a decimal chosen because rounding it to three places has to
        // carry, which is the case this is checking.
        #[allow(clippy::approx_constant)]
        let carries = 3.14159;
        assert_eq!(to_fixed(carries, 3), "3.142");
        assert_eq!(to_fixed(1e21, 2), "1e+21", "falls back past 10^21");
        assert_eq!(to_fixed(-0.0001, 2), "-0.00");
        assert_eq!(to_fixed(1000000000000000128.0, 0), "1000000000000000128");
    }

    #[test]
    fn to_exponential_layout() {
        assert_eq!(to_exponential(77.1234, Some(2)), "7.71e+1");
        assert_eq!(to_exponential(77.1234, Some(0)), "8e+1");
        assert_eq!(to_exponential(77.1234, None), "7.71234e+1");
        assert_eq!(to_exponential(0.0, Some(2)), "0.00e+0");
        assert_eq!(to_exponential(0.0, None), "0e+0");
        assert_eq!(to_exponential(-1.5, Some(1)), "-1.5e+0");
        assert_eq!(to_exponential(123456.0, Some(2)), "1.23e+5");
        assert_eq!(to_exponential(0.0001, Some(2)), "1.00e-4");
    }

    #[test]
    fn to_precision_layout() {
        assert_eq!(to_precision(123.456, 4), "123.5");
        assert_eq!(to_precision(123.456, 2), "1.2e+2");
        assert_eq!(to_precision(0.000555, 2), "0.00056");
        assert_eq!(
            to_precision(0.0000555, 2),
            "0.000056",
            "e == -5 is not yet exponential"
        );
        assert_eq!(
            to_precision(0.000000555, 2),
            "5.5e-7",
            "exponential once e < -6; 5.55e-7 sits just below the tie as a double"
        );
        assert_eq!(to_precision(1.0, 1), "1");
        assert_eq!(to_precision(1.0, 3), "1.00");
        assert_eq!(to_precision(0.0, 3), "0.00");
        assert_eq!(to_precision(-1.25, 2), "-1.3");
    }

    #[test]
    fn radix_conversion_is_shortest_round_trip() {
        assert_eq!(number_to_string_radix(255.0, 16), "ff");
        assert_eq!(number_to_string_radix(-255.0, 16), "-ff");
        assert_eq!(number_to_string_radix(8.0, 2), "1000");
        assert_eq!(number_to_string_radix(0.5, 2), "0.1");
        assert_eq!(
            number_to_string_radix(0.1, 2),
            "0.0001100110011001100110011001100110011001100110011001101"
        );
        assert_eq!(number_to_string_radix(35.0, 36), "z");
        assert_eq!(number_to_string_radix(0.0, 16), "0");
        assert_eq!(number_to_string_radix(1e21, 16), "3635c9adc5dea00000");
    }

    #[test]
    fn rational_rounding_is_correct() {
        // 1/3 to nearest double.
        let third = rational_to_f64(&BigInt::from_u64(1), &BigInt::from_u64(3));
        assert_eq!(third, 1.0f64 / 3.0);
        // A value needing the subnormal path.
        let tiny = rational_to_f64(&BigInt::from_u64(1), &BigInt::one().shl_u(1074));
        assert_eq!(tiny, 5e-324);
        // Exactly representable.
        assert_eq!(
            rational_to_f64(&BigInt::from_u64(1), &BigInt::from_u64(2)),
            0.5
        );
        // Overflow saturates to infinity.
        let huge = rational_to_f64(&BigInt::one().shl_u(2000), &BigInt::one());
        assert!(huge.is_infinite());
    }

    fn lit(s: &str) -> Option<Scanned> {
        scan_number(s, NumberSyntax::literal())
    }

    #[test]
    fn scans_numeric_literals() {
        let n = lit("123").unwrap();
        assert_eq!((n.value, n.len), (123.0, 3));
        let n = lit("1.5e3").unwrap();
        assert_eq!((n.value, n.len), (1500.0, 5));
        let n = lit("0xff").unwrap();
        assert_eq!((n.value, n.len), (255.0, 4));
        let n = lit("0b1010").unwrap();
        assert_eq!((n.value, n.len), (10.0, 6));
        let n = lit("0o17").unwrap();
        assert_eq!((n.value, n.len), (15.0, 4));
        let n = lit("0123").unwrap();
        assert_eq!((n.value, n.len), (83.0, 4), "Annex B legacy octal");
        let n = lit("0189").unwrap();
        assert_eq!((n.value, n.len), (189.0, 4), "an 8 or 9 makes it decimal");
        let n = lit("1_000_000").unwrap();
        assert_eq!((n.value, n.len), (1000000.0, 9));
        assert!(lit("1__0").is_none(), "doubled separator is invalid");
        assert!(lit("_1").is_none(), "leading separator is invalid");
    }

    #[test]
    fn scans_bigint_literals() {
        let n = lit("123n").unwrap();
        assert!(n.bigint);
        assert_eq!((n.len, n.radix, n.digits.as_str()), (4, 10, "123"));
        let n = lit("0xffn").unwrap();
        assert!(n.bigint);
        assert_eq!((n.len, n.radix, n.digits.as_str()), (5, 16, "ff"));
        // `1.5n` is not a BigInt; the scan stops before the `n`.
        let n = lit("1.5n").unwrap();
        assert!(!n.bigint);
        assert_eq!(n.len, 3);
    }

    #[test]
    fn stops_before_a_trailing_bare_exponent() {
        let n = lit("1e").unwrap();
        assert_eq!((n.value, n.len), (1.0, 1), "the lone `e` is not consumed");
        let n = lit("1e+").unwrap();
        assert_eq!((n.value, n.len), (1.0, 1));
    }

    #[test]
    fn string_numeric_accepts_sign_and_infinity() {
        let sn = NumberSyntax::string_numeric();
        assert_eq!(
            scan_number("-Infinity", sn).unwrap().value,
            f64::NEG_INFINITY
        );
        assert_eq!(scan_number("+12", sn).unwrap().value, 12.0);
        assert_eq!(scan_number("-0", sn).unwrap().value, -0.0);
        assert!(scan_number("0x10", sn).unwrap().value == 16.0);
        assert!(scan_number("abc", sn).is_none());
    }

    #[test]
    fn huge_integer_literals_are_correctly_rounded() {
        // More significant digits than a double holds; must round to nearest.
        let n = lit("9007199254740993").unwrap();
        assert_eq!(n.value, 9007199254740992.0);
        let n = lit("0xFFFFFFFFFFFFFFFFF").unwrap();
        assert_eq!(n.value, 295147905179352825855.0);
    }

    #[test]
    fn parse_int_consumes_a_prefix() {
        assert_eq!(parse_int_prefix("42abc", 10), 42.0);
        assert_eq!(parse_int_prefix("0x1f", 0), 31.0);
        assert_eq!(parse_int_prefix("-17", 10), -17.0);
        assert_eq!(parse_int_prefix("z", 36), 35.0);
        assert!(parse_int_prefix("abc", 10).is_nan());
        assert!(parse_int_prefix("1", 40).is_nan());
    }

    #[test]
    fn round_trips_every_shortest_decimal() {
        for &v in &[
            0.1f64,
            1.0 / 3.0,
            1e-300,
            1e300,
            2.2250738585072014e-308,
            1.7976931348623157e308,
            123.456,
            4.35,
            0.000001,
            9007199254740993.0,
        ] {
            let s = number_to_string(v);
            let back: f64 = s.parse().unwrap();
            assert_eq!(back, v, "round trip {s}");
        }
    }
}
