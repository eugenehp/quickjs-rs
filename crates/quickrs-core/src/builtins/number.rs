//! `Number`, `Boolean`, `Math` and the numeric globals.

use crate::context::Context;
use crate::num::dtoa;
use crate::object::{ObjectData, PropFlags, Property};
use crate::sys::fmath;
use crate::sys::prelude::*;
use crate::sys::Ptr;
use crate::value::{JsResult, PropKey, Value};

pub fn install(ctx: &mut Context) {
    install_number(ctx);
    install_boolean(ctx);
    install_math(ctx);
    install_bigint(ctx);
}

// ---------------------------------------------------------------------------
// Number
// ---------------------------------------------------------------------------

fn install_number(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .number_prototype
        .clone()
        .expect("installed during bootstrap");

    proto.borrow_mut().data = ObjectData::Primitive(Value::Int(0));
    ctx.define_method(&proto, "toString", to_string, 1, 0);
    ctx.define_method(&proto, "toLocaleString", to_string, 0, 0);
    ctx.define_method(&proto, "valueOf", value_of, 0, 0);
    ctx.define_method(&proto, "toFixed", to_fixed, 1, 0);
    ctx.define_method(&proto, "toExponential", to_exponential, 1, 0);
    ctx.define_method(&proto, "toPrecision", to_precision, 1, 0);

    let ctor = ctx.new_constructor("Number", number_constructor, 1, &proto, 0);

    // The numeric limits, all non-writable and non-configurable.
    for (name, value) in [
        ("MAX_SAFE_INTEGER", 9007199254740991.0),
        ("MIN_SAFE_INTEGER", -9007199254740991.0),
        ("MAX_VALUE", f64::MAX),
        ("MIN_VALUE", 5e-324),
        ("EPSILON", f64::EPSILON),
        ("POSITIVE_INFINITY", f64::INFINITY),
        ("NEGATIVE_INFINITY", f64::NEG_INFINITY),
        ("NaN", f64::NAN),
    ] {
        ctx.define_value(&ctor, name, Value::Float(value), PropFlags::NONE);
    }

    // `Number.parseInt` and `Number.parseFloat` are the very same function
    // objects as the globals, which a script can observe with `===`.
    let global = ctx.global();
    for name in ["parseInt", "parseFloat"] {
        let key = PropKey::from_string(&ctx.intern(name));
        let f = global
            .borrow()
            .get_own(&key)
            .and_then(|p| p.as_data().cloned());
        if let Some(f) = f {
            ctx.define_own(&ctor, key, Property::data(f, PropFlags::C_W));
        }
    }

    ctx.define_method(&ctor, "isInteger", is_integer, 1, INTEGER);
    ctx.define_method(&ctor, "isSafeInteger", is_integer, 1, SAFE_INTEGER);
    ctx.define_method(&ctor, "isFinite", is_finite, 1, 0);
    ctx.define_method(&ctor, "isNaN", is_nan, 1, 0);

    // `Number.parseInt` and `Number.parseFloat` are the same functions as the
    // globals, which script can observe with `===`.
    let global = ctx.global();
    for name in ["parseInt", "parseFloat"] {
        let key = crate::value::PropKey::from_string(&ctx.intern(name));
        if let Some(p) = global.borrow().get_own(&key) {
            if let Some(v) = p.as_data() {
                let v = v.clone();
                ctx.define_value(&ctor, name, v, PropFlags::C_W);
            }
        }
    }
}

const INTEGER: i32 = 0;
const SAFE_INTEGER: i32 = 1;

pub(crate) fn number_constructor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let primitive = match args.first() {
        None => Value::Int(0),
        // `Number(bigint)` is allowed and converts exactly, unlike the implicit
        // conversion that `ToNumber` performs.
        Some(Value::BigInt(b)) => Value::number(b.to_f64()),
        Some(v) => Value::number(ctx.to_number(v)?),
    };
    if ctx.is_constructing() {
        let boxed = ctx.to_object(&primitive)?;
        return ctx.finish_fresh_constructor(boxed);
    }
    Ok(primitive)
}

/// `ToNumber(this)` for a `Number.prototype` method.
fn this_number(ctx: &mut Context, this: &Value) -> JsResult<f64> {
    if let Some(n) = this.as_f64() {
        return Ok(n);
    }
    if let Value::Object(o) = this {
        let inner = match &o.borrow().data {
            ObjectData::Primitive(v) if v.is_number() => v.as_f64(),
            _ => None,
        };
        if let Some(n) = inner {
            return Ok(n);
        }
    }
    ctx.throw_type("Number.prototype method called on a non-number")
}

fn value_of(ctx: &mut Context, this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    Ok(Value::number(this_number(ctx, this)?))
}

fn to_string(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let n = this_number(ctx, this)?;
    let radix = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_integer_or_infinity(v)? as i32,
        _ => 10,
    };
    if !(2..=36).contains(&radix) {
        return ctx.throw_range("the radix must be between 2 and 36");
    }
    let text = dtoa::number_to_string_radix(n, radix as u32);
    Ok(Value::Str(ctx.intern(&text)))
}

fn to_fixed(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let n = this_number(ctx, this)?;
    let digits = match args.first() {
        Some(v) if !v.is_undefined() => ctx.to_integer_or_infinity(v)?,
        _ => 0.0,
    };
    if !(0.0..=100.0).contains(&digits) {
        return ctx.throw_range("the number of digits must be between 0 and 100");
    }
    let text = dtoa::to_fixed(n, digits as usize);
    Ok(Value::Str(ctx.intern(&text)))
}

fn to_exponential(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let n = this_number(ctx, this)?;
    let digits = match args.first() {
        Some(v) if !v.is_undefined() => {
            let d = ctx.to_integer_or_infinity(v)?;
            if !(0.0..=100.0).contains(&d) {
                return ctx.throw_range("the number of digits must be between 0 and 100");
            }
            Some(d as usize)
        }
        _ => None,
    };
    let text = dtoa::to_exponential(n, digits);
    Ok(Value::Str(ctx.intern(&text)))
}

fn to_precision(ctx: &mut Context, this: &Value, args: &[Value], _magic: i32) -> JsResult<Value> {
    let n = this_number(ctx, this)?;
    match args.first() {
        // An absent precision means the ordinary `toString`.
        None | Some(Value::Undefined) => Ok(Value::Str(ctx.intern(&dtoa::number_to_string(n)))),
        Some(v) => {
            let p = ctx.to_integer_or_infinity(v)?;
            if !(1.0..=100.0).contains(&p) {
                return ctx.throw_range("the precision must be between 1 and 100");
            }
            Ok(Value::Str(ctx.intern(&dtoa::to_precision(n, p as usize))))
        }
    }
}

/// `Number.isInteger` and `Number.isSafeInteger`.
pub(crate) fn is_integer(
    _ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    // These do not convert: a non-number argument is simply false.
    let Some(n) = args.first().and_then(|v| v.as_f64()) else {
        return Ok(Value::Bool(false));
    };
    Ok(Value::Bool(integer_test(n, magic)))
}
pub(crate) fn integer_test(n: f64, magic: i32) -> bool {
    let integral = n.is_finite() && fmath::fract(n) == 0.0;
    match magic {
        SAFE_INTEGER => integral && fmath::abs(n) <= 9007199254740991.0,
        _ => integral,
    }
}

pub(crate) fn is_finite(
    _ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    Ok(Value::Bool(
        args.first()
            .and_then(|v| v.as_f64())
            .is_some_and(|n| n.is_finite()),
    ))
}

pub(crate) fn is_nan(
    _ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    Ok(Value::Bool(
        args.first()
            .and_then(|v| v.as_f64())
            .is_some_and(|n| n.is_nan()),
    ))
}

// ---------------------------------------------------------------------------
// Boolean
// ---------------------------------------------------------------------------

fn install_boolean(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .boolean_prototype
        .clone()
        .expect("installed during bootstrap");
    ctx.define_method(&proto, "toString", boolean_to_string, 0, 0);
    ctx.define_method(&proto, "valueOf", boolean_value_of, 0, 0);
    ctx.new_constructor("Boolean", boolean_constructor, 1, &proto, 0);
}

fn boolean_constructor(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let primitive = Value::Bool(args.first().map(|v| v.to_boolean()).unwrap_or(false));
    if ctx.is_constructing() {
        let boxed = ctx.to_object(&primitive)?;
        return ctx.finish_fresh_constructor(boxed);
    }
    Ok(primitive)
}

fn this_boolean(ctx: &mut Context, this: &Value) -> JsResult<bool> {
    if let Value::Bool(b) = this {
        return Ok(*b);
    }
    if let Value::Object(o) = this {
        let inner = match &o.borrow().data {
            ObjectData::Primitive(Value::Bool(b)) => Some(*b),
            _ => None,
        };
        if let Some(b) = inner {
            return Ok(b);
        }
    }
    ctx.throw_type("Boolean.prototype method called on a non-boolean")
}

fn boolean_to_string(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let b = this_boolean(ctx, this)?;
    Ok(Value::Str(if b {
        ctx.names.r#true.clone()
    } else {
        ctx.names.r#false.clone()
    }))
}

fn boolean_value_of(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    Ok(Value::Bool(this_boolean(ctx, this)?))
}

// ---------------------------------------------------------------------------
// Math
// ---------------------------------------------------------------------------

fn install_math(ctx: &mut Context) {
    let math = ctx.new_object();
    let global = ctx.global();
    ctx.define_value(&global, "Math", Value::Object(math.clone()), PropFlags::C_W);
    super::set_to_string_tag(ctx, &math, "Math");

    for (name, value) in [
        ("E", core::f64::consts::E),
        ("LN10", core::f64::consts::LN_10),
        ("LN2", core::f64::consts::LN_2),
        ("LOG10E", core::f64::consts::LOG10_E),
        ("LOG2E", core::f64::consts::LOG2_E),
        ("PI", core::f64::consts::PI),
        ("SQRT1_2", core::f64::consts::FRAC_1_SQRT_2),
        ("SQRT2", core::f64::consts::SQRT_2),
    ] {
        ctx.define_value(&math, name, Value::Float(value), PropFlags::NONE);
    }

    // The single-argument functions, dispatched by magic.
    for (i, name) in UNARY_NAMES.iter().enumerate() {
        ctx.define_method(&math, name, unary, 1, i as i32);
    }
    ctx.define_method(&math, "atan2", atan2, 2, 0);
    ctx.define_method(&math, "pow", pow, 2, 0);
    ctx.define_method(&math, "imul", imul, 2, 0);
    ctx.define_method(&math, "min", min_max, 2, MIN);
    ctx.define_method(&math, "max", min_max, 2, MAX);
    ctx.define_method(&math, "hypot", hypot, 2, 0);
    ctx.define_method(&math, "sumPrecise", sum_precise, 1, 0);
    ctx.define_method(&math, "random", random, 0, 0);
}

/// The unary `Math` functions, in the order their magic values select them.
static UNARY_NAMES: &[&str] = &[
    "abs", "floor", "ceil", "round", "trunc", "sqrt", "cbrt", "sign", "exp", "expm1", "log",
    "log2", "log10", "log1p", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
    "asinh", "acosh", "atanh", "fround", "clz32", "f16round",
];

pub(crate) fn unary(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let x = ctx.to_number(args.first().unwrap_or(&Value::Undefined))?;
    Ok(unary_value(x, magic))
}

pub(crate) fn unary_value(x: f64, magic: i32) -> Value {
    Value::number(unary_numeric(x, magic))
}
pub(crate) fn unary_lanes<const N: usize>(input: &[f64; N], out: &mut [f64; N], magic: i32) {
    macro_rules! apply {
        ($f:expr) => {
            for (x, y) in input.iter().zip(out) {
                *y = ($f)(*x);
            }
        };
    }
    match magic {
        0 => apply!(fmath::abs),
        1 => apply!(fmath::floor),
        2 => apply!(fmath::ceil),
        26 => apply!(|x| x as f32 as f64),
        5 => apply!(fmath::sqrt),
        14 => apply!(fmath::sin),
        15 => apply!(fmath::cos),
        _ => apply!(|x| unary_numeric(x, magic)),
    }
}

pub(crate) fn unary_numeric(x: f64, magic: i32) -> f64 {
    match magic as usize {
        0 => fmath::abs(x),
        1 => fmath::floor(x),
        2 => fmath::ceil(x),
        // `Math.round` rounds halves towards positive infinity, unlike the
        // round-half-away-from-zero that `f64::round` performs.
        3 => js_round(x),
        4 => fmath::trunc(x),
        5 => fmath::sqrt(x),
        6 => fmath::cbrt(x),
        7 => js_sign(x),
        8 => fmath::exp(x),
        9 => fmath::exp_m1(x),
        10 => fmath::ln(x),
        11 => fmath::log2(x),
        12 => fmath::log10(x),
        13 => fmath::ln_1p(x),
        14 => fmath::sin(x),
        15 => fmath::cos(x),
        16 => fmath::tan(x),
        17 => fmath::asin(x),
        18 => fmath::acos(x),
        19 => fmath::atan(x),
        20 => fmath::sinh(x),
        21 => fmath::cosh(x),
        22 => fmath::tanh(x),
        23 => fmath::asinh(x),
        24 => fmath::acosh(x),
        25 => fmath::atanh(x),
        26 => x as f32 as f64,
        27 => crate::ops::f64_to_int32(x).leading_zeros() as f64,
        28 => super::typedarray::f16_to_f64(super::typedarray::f64_to_f16(x)),
        _ => f64::NAN,
    }
}

/// `Math.round`: halves go towards positive infinity, so `-0.5` rounds to `-0`
/// rather than `-1`.
fn js_round(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let floor = fmath::floor(x);
    if x - floor >= 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

/// `Math.sign`, which preserves the sign of zero and propagates `NaN`.
fn js_sign(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        x
    } else if x > 0.0 {
        1.0
    } else {
        -1.0
    }
}

pub(crate) fn atan2(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let y = ctx.to_number(args.first().unwrap_or(&Value::Undefined))?;
    let x = ctx.to_number(args.get(1).unwrap_or(&Value::Undefined))?;
    Ok(Value::number(fmath::atan2(y, x)))
}

pub(crate) fn pow(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let x = ctx.to_number(args.first().unwrap_or(&Value::Undefined))?;
    let y = ctx.to_number(args.get(1).unwrap_or(&Value::Undefined))?;
    Ok(Value::number(crate::ops::js_pow(x, y)))
}

/// `Math.imul`: 32-bit integer multiplication with wrap-around.
pub(crate) fn imul(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let a = ctx.to_int32(args.first().unwrap_or(&Value::Undefined))?;
    let b = ctx.to_int32(args.get(1).unwrap_or(&Value::Undefined))?;
    Ok(Value::Int(a.wrapping_mul(b)))
}

pub(crate) const MIN: i32 = 0;
pub(crate) const MAX: i32 = 1;

const ANGLE: i32 = 2;
const PRODUCT: i32 = 3;
const LENGTH: i32 = 4;
const POWER: i32 = 5;
pub(crate) fn binary_intrinsic(func: crate::object::NativeFn, tag: i32) -> Option<i32> {
    let p = func as usize;
    if p == min_max as *const () as usize && matches!(tag, MIN | MAX) {
        Some(tag)
    } else if p == atan2 as *const () as usize {
        Some(ANGLE)
    } else if p == imul as *const () as usize {
        Some(PRODUCT)
    } else if p == hypot as *const () as usize {
        Some(LENGTH)
    } else if p == pow as *const () as usize {
        Some(POWER)
    } else {
        None
    }
}
#[inline]
pub(crate) fn binary_numeric(x: f64, y: f64, kind: i32) -> f64 {
    match kind {
        MIN | MAX if x.is_nan() || y.is_nan() => f64::NAN,
        MIN => {
            if y < x || (y == 0. && x == 0. && y.is_sign_negative()) {
                y
            } else {
                x
            }
        }
        MAX => {
            if y > x || (y == 0. && x == 0. && x.is_sign_negative()) {
                y
            } else {
                x
            }
        }
        ANGLE => fmath::atan2(x, y),
        PRODUCT => {
            fn int(n: f64) -> i32 {
                if n >= i32::MIN as f64 && n <= i32::MAX as f64 {
                    n as i32
                } else {
                    crate::ops::f64_to_int32(n)
                }
            }
            int(x).wrapping_mul(int(y)) as f64
        }
        LENGTH if x.is_infinite() || y.is_infinite() => f64::INFINITY,
        LENGTH if x.is_nan() || y.is_nan() => f64::NAN,
        // The norm of (0, x) is exactly |x| for every finite input.
        LENGTH => fmath::hypot(x.abs(), y),
        POWER => crate::ops::js_pow(x, y),
        _ => unreachable!(),
    }
}
pub(crate) fn min_max(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    magic: i32,
) -> JsResult<Value> {
    let mut best = if magic == MIN {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    // Every argument is converted, even after a `NaN` is seen, because the
    // conversion is observable.
    let mut saw_nan = false;
    for a in args {
        let n = ctx.to_number(a)?;
        if n.is_nan() {
            saw_nan = true;
            continue;
        }
        if saw_nan {
            continue;
        }
        // `Math.min(0, -0)` is `-0`, which a plain comparison would miss.
        let take = if magic == MIN {
            n < best || (n == 0.0 && best == 0.0 && n.is_sign_negative())
        } else {
            n > best || (n == 0.0 && best == 0.0 && best.is_sign_negative())
        };
        if take {
            best = n;
        }
    }
    if saw_nan {
        return Ok(Value::Float(f64::NAN));
    }
    Ok(Value::number(best))
}

pub(crate) fn hypot(
    ctx: &mut Context,
    _this: &Value,
    args: &[Value],
    _magic: i32,
) -> JsResult<Value> {
    let mut acc = 0.0f64;
    let mut any_infinite = false;
    let mut any_nan = false;
    for a in args {
        let n = ctx.to_number(a)?;
        if n.is_infinite() {
            any_infinite = true;
        } else if n.is_nan() {
            any_nan = true;
        }
        acc = fmath::hypot(acc, n);
    }
    // An infinite argument wins over a NaN one.
    Ok(Value::number(if any_infinite {
        f64::INFINITY
    } else if any_nan {
        f64::NAN
    } else {
        acc
    }))
}

/// `Math.random`.
///
/// Seeded from the host clock when `std` is available, and from a fixed seed
/// otherwise, since a `no_std` target has no portable entropy source. The
/// generator itself is xorshift64*, which is ample for `Math.random` and is
/// what keeps this dependency-free.
fn random(ctx: &mut Context, _this: &Value, _args: &[Value], _magic: i32) -> JsResult<Value> {
    let bits = ctx.next_random();
    // Take the top 53 bits so every representable value in [0, 1) is reachable.
    Ok(Value::Float(
        (bits >> 11) as f64 * (1.0 / 9007199254740992.0),
    ))
}

impl Context {
    /// Draw the next value from the `Math.random` generator.
    pub fn next_random(&mut self) -> u64 {
        let mut x = self.random_state();
        // xorshift64*
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.set_random_state(x);
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
}

// ---------------------------------------------------------------------------
// BigInt
// ---------------------------------------------------------------------------

pub fn install_bigint(ctx: &mut Context) {
    let proto = ctx
        .intrinsics
        .bigint_prototype
        .clone()
        .expect("installed during bootstrap");

    ctx.define_method(&proto, "toString", bigint_to_string, 0, 0);
    ctx.define_method(&proto, "toLocaleString", bigint_to_string, 0, 0);
    ctx.define_method(&proto, "valueOf", bigint_value_of, 0, 0);
    super::set_to_string_tag(ctx, &proto, "BigInt");

    let ctor = ctx.new_constructor("BigInt", bigint_constructor, 1, &proto, 0);
    ctx.define_method(&ctor, "asIntN", as_n, 2, 0);
    ctx.define_method(&ctor, "asUintN", as_n, 2, 1);
}

/// `BigInt(value)`, which is callable but never constructible.
fn bigint_constructor(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if ctx.is_constructing() {
        return ctx.throw_type("BigInt is not a constructor");
    }
    let v = args.first().cloned().unwrap_or(Value::Undefined);
    // A number has to be an exact integer: `BigInt(1.5)` is a RangeError, not a
    // truncation.
    let prim = ctx.to_primitive(&v, crate::ops::Hint::Number)?;
    // `ToBigInt` refuses a number, but `BigInt(n)` converts one exactly -- and
    // rejects anything that is not an integer.
    if let Some(f) = prim.as_f64() {
        return match crate::num::bigint::BigInt::from_f64(f) {
            Some(b) => Ok(Value::BigInt(Ptr::new(b))),
            None => ctx.throw_range("the number is not an integer"),
        };
    }
    Ok(Value::BigInt(ctx.to_bigint(&prim)?))
}

/// The receiver of a `BigInt.prototype` method, unwrapping a wrapper object.
fn this_bigint(ctx: &mut Context, this: &Value) -> JsResult<Ptr<crate::num::bigint::BigInt>> {
    match this {
        Value::BigInt(b) => Ok(b.clone()),
        Value::Object(o) => match &o.borrow().data {
            crate::object::ObjectData::Primitive(Value::BigInt(b)) => Ok(b.clone()),
            _ => ctx.throw_type("not a BigInt"),
        },
        _ => ctx.throw_type("not a BigInt"),
    }
}

fn bigint_to_string(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let b = this_bigint(ctx, this)?;
    let radix = match args.first() {
        Some(v) if !v.is_undefined() => {
            let n = ctx.to_integer_or_infinity(v)?;
            if !(2.0..=36.0).contains(&n) {
                return ctx.throw_range("the radix must be between 2 and 36");
            }
            n as u32
        }
        _ => 10,
    };
    Ok(Value::Str(ctx.intern(&b.to_string_radix(radix))))
}

fn bigint_value_of(ctx: &mut Context, this: &Value, _a: &[Value], _m: i32) -> JsResult<Value> {
    Ok(Value::BigInt(this_bigint(ctx, this)?))
}

/// `BigInt.asIntN` and `BigInt.asUintN`, which differ only in signedness.
fn as_n(ctx: &mut Context, _t: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let bits = ctx.to_index(args.first().unwrap_or(&Value::Undefined))? as u64;
    let b = ctx.to_bigint(args.get(1).unwrap_or(&Value::Undefined))?;
    let out = if magic == 0 {
        b.as_int_n(bits)
    } else {
        b.as_uint_n(bits)
    };
    Ok(Value::BigInt(Ptr::new(out)))
}

/// `Math.sumPrecise(values)`: the exactly-rounded sum of an iterable of
/// numbers.
fn sum_precise(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let items = ctx.iterate_to_vec(args.first().unwrap_or(&Value::Undefined))?;
    let mut values = Vec::with_capacity(items.len());
    for item in &items {
        if !item.is_number() {
            return ctx.throw_type("Math.sumPrecise accepts only numbers");
        }
        values.push(item.as_f64().unwrap_or(f64::NAN));
    }
    if values.is_empty() {
        return Ok(Value::Float(-0.0));
    }
    // A non-finite input decides the answer on its own.
    if values.iter().any(|v| !v.is_finite()) {
        let mut total = 0.0;
        for v in &values {
            total += *v;
        }
        return Ok(Value::number(total));
    }

    match exact_sum(&values) {
        Some(total) => Ok(Value::number(total)),
        // The running total overflowed even though every input was finite, so
        // the sum is computed scaled down and scaled back afterwards.
        None => {
            let scale = fmath::powi(2.0, -600);
            let scaled: Vec<f64> = values.iter().map(|v| *v * scale).collect();
            let total = exact_sum(&scaled).unwrap_or(f64::NAN);
            Ok(Value::number(total / scale))
        }
    }
}

/// Shewchuk's expansion sum, rounded once at the end. `None` when a partial
/// overflowed.
fn exact_sum(values: &[f64]) -> Option<f64> {
    let mut partials: Vec<f64> = Vec::new();
    for x in values {
        let mut x = *x;
        let mut i = 0;
        for j in 0..partials.len() {
            let y = partials[j];
            let (hi, lo) = two_sum(x, y);
            if !hi.is_finite() {
                return None;
            }
            if lo != 0.0 {
                partials[i] = lo;
                i += 1;
            }
            x = hi;
        }
        partials.truncate(i);
        partials.push(x);
    }

    // Round once, from the largest partial down, resolving the half-way case
    // by looking at the partial below it.
    let mut n = partials.len();
    if n == 0 {
        return Some(0.0);
    }
    let mut hi = partials[n - 1];
    let mut lo = 0.0;
    n -= 1;
    while n > 0 {
        let x = hi;
        let y = partials[n - 1];
        n -= 1;
        hi = x + y;
        lo = y - (hi - x);
        if lo != 0.0 {
            break;
        }
    }
    if n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0)) {
        let y = lo * 2.0;
        let x = hi + y;
        if y == x - hi {
            hi = x;
        }
    }
    Some(hi)
}

/// The exact sum of two doubles as a high part and a rounding error.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let err = (a - (s - bb)) + (b - bb);
    (s, err)
}
