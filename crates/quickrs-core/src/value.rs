//! The `Value` type: everything a JavaScript expression can evaluate to.
//!
//! Upstream packs values into a tagged union (or NaN-boxes them). A Rust enum
//! gives the same tag dispatch with the discriminant checked by the compiler,
//! and lets reference counting fall out of `Rc`/`Gc` rather than being written
//! by hand at every use site.
//!
//! One deliberate difference: upstream has a `JS_TAG_EXCEPTION` sentinel that
//! every API returns in place of a value. Here a thrown exception is the `Err`
//! arm of [`JsResult`], so the type system tracks it instead.

use crate::gc::{Gc, Trace, Tracer};
use crate::num::bigint::BigInt;
use crate::object::JsObject;
use crate::string::{JsStr, JsString};
use crate::symbol::{same_symbol, Symbol};
use crate::sys::prelude::*;
use crate::sys::Ptr;

/// A JavaScript value.
pub enum Value {
    /// A binding in its temporal dead zone. Never observable from script: any
    /// read produces a ReferenceError.
    Uninitialized,
    Undefined,
    Null,
    Bool(bool),
    /// Integral values that fit in 32 bits, kept separate so arithmetic on them
    /// avoids the float path. `Int(n)` and `Float(n as f64)` are the same
    /// JavaScript number and must compare equal everywhere.
    Int(i32),
    Float(f64),
    Str(JsStr),
    Sym(Symbol),
    BigInt(Ptr<BigInt>),
    Object(Gc<JsObject>),
}

impl Clone for Value {
    /// Written out rather than derived so that it carries an inlining hint.
    /// The interpreter clones a value for every stack push, and for a number
    /// or a boolean that is a copy of sixteen bytes with nothing else to do.
    #[inline]
    fn clone(&self) -> Value {
        count_event!("value_clone");
        match self {
            Value::Uninitialized => Value::Uninitialized,
            Value::Undefined => Value::Undefined,
            Value::Null => Value::Null,
            Value::Bool(b) => Value::Bool(*b),
            Value::Int(i) => Value::Int(*i),
            Value::Float(f) => Value::Float(*f),
            Value::Str(s) => Value::Str(s.clone()),
            Value::Sym(s) => Value::Sym(s.clone()),
            Value::BigInt(b) => Value::BigInt(b.clone()),
            Value::Object(o) => Value::Object(o.clone()),
        }
    }
}

/// The result of any operation that can throw. `Err` carries the thrown value.
pub type JsResult<T> = Result<T, Value>;

impl Value {
    // ---- constructors ------------------------------------------------------

    #[inline]
    pub fn int(v: i32) -> Value {
        Value::Int(v)
    }

    /// Wrap a double, narrowing to `Int` when the value is an exact small
    /// integer. Normalising here keeps `Int`/`Float` from being observable.
    #[inline]
    pub fn number(v: f64) -> Value {
        let as_int = v as i32;
        // The `is_sign_positive` guard keeps -0.0 a float, since it must not
        // become `Int(0)`.
        if as_int as f64 == v && (v != 0.0 || v.is_sign_positive()) {
            Value::Int(as_int)
        } else {
            Value::Float(v)
        }
    }

    /// Wrap a double without narrowing. Used where the caller already knows the
    /// value is not a small integer.
    #[inline]
    pub fn float(v: f64) -> Value {
        Value::Float(v)
    }

    #[inline]
    pub fn bool(v: bool) -> Value {
        Value::Bool(v)
    }

    pub fn string(s: &str) -> Value {
        Value::Str(JsString::from_str(s))
    }

    pub fn bigint(b: BigInt) -> Value {
        Value::BigInt(Ptr::new(b))
    }

    // ---- predicates --------------------------------------------------------

    #[inline]
    pub fn is_undefined(&self) -> bool {
        matches!(self, Value::Undefined)
    }

    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// True for `null` and `undefined`, the two values that have no wrapper
    /// object and that `==` treats as equal to each other.
    #[inline]
    pub fn is_nullish(&self) -> bool {
        matches!(self, Value::Null | Value::Undefined)
    }

    #[inline]
    pub fn is_uninitialized(&self) -> bool {
        matches!(self, Value::Uninitialized)
    }

    #[inline]
    pub fn is_bool(&self) -> bool {
        matches!(self, Value::Bool(_))
    }

    /// True for both numeric representations, but not for BigInt.
    #[inline]
    pub fn is_number(&self) -> bool {
        matches!(self, Value::Int(_) | Value::Float(_))
    }

    #[inline]
    pub fn is_string(&self) -> bool {
        matches!(self, Value::Str(_))
    }

    #[inline]
    pub fn is_symbol(&self) -> bool {
        matches!(self, Value::Sym(_))
    }

    #[inline]
    pub fn is_bigint(&self) -> bool {
        matches!(self, Value::BigInt(_))
    }

    #[inline]
    pub fn is_object(&self) -> bool {
        matches!(self, Value::Object(_))
    }

    /// True for everything that is not an object, i.e. what `ToPrimitive`
    /// returns unchanged.
    #[inline]
    pub fn is_primitive(&self) -> bool {
        !self.is_object()
    }

    // ---- accessors ---------------------------------------------------------

    #[inline]
    pub fn as_object(&self) -> Option<&Gc<JsObject>> {
        match self {
            Value::Object(o) => Some(o),
            _ => None,
        }
    }

    #[inline]
    pub fn as_string(&self) -> Option<&JsStr> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    #[inline]
    pub fn as_symbol(&self) -> Option<&Symbol> {
        match self {
            Value::Sym(s) => Some(s),
            _ => None,
        }
    }

    #[inline]
    pub fn as_bigint(&self) -> Option<&Ptr<BigInt>> {
        match self {
            Value::BigInt(b) => Some(b),
            _ => None,
        }
    }

    /// Numeric payload of a number value. Callers must already know the value
    /// is a number; use `to_number` for the converting form.
    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// `ToBoolean`. Never throws and never calls into script.
    pub fn to_boolean(&self) -> bool {
        match self {
            Value::Undefined | Value::Null | Value::Uninitialized => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            // NaN and both zeros are falsy.
            Value::Float(f) => *f != 0.0 && !f.is_nan(),
            Value::Str(s) => !s.is_empty(),
            Value::BigInt(b) => !b.is_zero(),
            Value::Sym(_) | Value::Object(_) => true,
        }
    }

    /// The string `typeof` produces, except for objects, where callability has
    /// to be consulted and so the caller handles it.
    pub fn type_of_primitive(&self) -> Option<&'static str> {
        Some(match self {
            Value::Undefined | Value::Uninitialized => "undefined",
            Value::Null => "object",
            Value::Bool(_) => "boolean",
            Value::Int(_) | Value::Float(_) => "number",
            Value::Str(_) => "string",
            Value::Sym(_) => "symbol",
            Value::BigInt(_) => "bigint",
            Value::Object(_) => return None,
        })
    }

    // ---- equality ----------------------------------------------------------

    /// `SameValueZero`: like `Object.is` but with `NaN` equal to itself *and*
    /// `+0` equal to `-0`. Used by `includes`, `Map`, and `Set`.
    pub fn same_value_zero(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => x == y,
            (Value::Int(_), Value::Float(_)) | (Value::Float(_), Value::Int(_)) => {
                let (x, y) = (a.as_f64().unwrap(), b.as_f64().unwrap());
                x == y || (x.is_nan() && y.is_nan())
            }
            (Value::Float(x), Value::Float(y)) => x == y || (x.is_nan() && y.is_nan()),
            _ => Value::same_value_non_numeric(a, b),
        }
    }

    /// `SameValue`, the `Object.is` semantics: `NaN` equals itself and `+0` is
    /// distinct from `-0`.
    pub fn same_value(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => x == y,
            (Value::Int(_) | Value::Float(_), Value::Int(_) | Value::Float(_)) => {
                let (x, y) = (a.as_f64().unwrap(), b.as_f64().unwrap());
                if x.is_nan() && y.is_nan() {
                    return true;
                }
                // Distinguish the zeros by sign bit.
                if x == 0.0 && y == 0.0 {
                    return x.is_sign_negative() == y.is_sign_negative();
                }
                x == y
            }
            _ => Value::same_value_non_numeric(a, b),
        }
    }

    /// The part of `SameValue`/`SameValueZero` that does not involve numbers.
    fn same_value_non_numeric(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Undefined, Value::Undefined) => true,
            (Value::Null, Value::Null) => true,
            (Value::Uninitialized, Value::Uninitialized) => true,
            (Value::Bool(x), Value::Bool(y)) => x == y,
            (Value::Str(x), Value::Str(y)) => x.equals(y),
            (Value::Sym(x), Value::Sym(y)) => same_symbol(x, y),
            (Value::BigInt(x), Value::BigInt(y)) => x == y,
            (Value::Object(x), Value::Object(y)) => Gc::ptr_eq(x, y),
            _ => false,
        }
    }

    /// Strict equality (`===`) for two values that are already known not to need
    /// a numeric cross-type comparison. Differs from `SameValue` in that `NaN`
    /// is unequal to itself and the two zeros are equal.
    pub fn strict_equals(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Int(x), Value::Int(y)) => x == y,
            (Value::Int(_) | Value::Float(_), Value::Int(_) | Value::Float(_)) => {
                a.as_f64().unwrap() == b.as_f64().unwrap()
            }
            _ => Value::same_value_non_numeric(a, b),
        }
    }
}

impl Trace for Value {
    fn trace(&self, tracer: &mut dyn Tracer) {
        if let Value::Object(o) = self {
            tracer.visit(o);
        }
    }

    fn clear(&mut self) {
        *self = Value::Undefined;
    }
}

impl core::fmt::Debug for Value {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Value::Uninitialized => write!(f, "<uninitialized>"),
            Value::Undefined => write!(f, "undefined"),
            Value::Null => write!(f, "null"),
            Value::Bool(b) => write!(f, "{b}"),
            Value::Int(i) => write!(f, "{i}"),
            Value::Float(x) => write!(f, "{x}"),
            Value::Str(s) => write!(f, "{s:?}"),
            Value::Sym(s) => write!(
                f,
                "Symbol({})",
                s.description
                    .as_ref()
                    .map(|d| d.to_string_lossy())
                    .unwrap_or_default()
            ),
            Value::BigInt(b) => write!(f, "{b}n"),
            Value::Object(o) => write!(f, "{o:?}"),
        }
    }
}

/// A property key: an array index, a string, or a symbol.
///
/// Array indices are kept out of the string table entirely, which is what makes
/// `a[i]` in a loop allocation-free.
#[derive(Clone)]
pub enum PropKey {
    /// A canonical array index in `0..=ARRAY_INDEX_MAX`.
    Index(u32),
    /// Any other string key. Interned, so equality is usually a pointer compare.
    Str(JsStr),
    Sym(Symbol),
}

/// Largest value an array index can take. `2^32 - 2`, because `2^32 - 1` is a
/// valid `length` but not a valid index.
pub const ARRAY_INDEX_MAX: u32 = u32::MAX - 1;

impl PropKey {
    /// Build a key from a string, recognising canonical array indices so that
    /// `obj["0"]` and `obj[0]` are the same property.
    pub fn from_string(s: &JsStr) -> PropKey {
        match canonical_index(s) {
            Some(i) => PropKey::Index(i),
            None => PropKey::Str(s.clone()),
        }
    }

    #[inline]
    pub fn is_symbol(&self) -> bool {
        matches!(self, PropKey::Sym(_))
    }

    /// The key as a JavaScript value, which is what `Object.keys` and friends
    /// hand back to script.
    pub fn to_value(&self) -> Value {
        match self {
            PropKey::Index(i) => Value::Str(JsString::from_str(&i.to_string())),
            PropKey::Str(s) => Value::Str(s.clone()),
            PropKey::Sym(s) => Value::Sym(s.clone()),
        }
    }

    /// Text of a non-symbol key.
    pub fn to_js_string(&self) -> Option<JsStr> {
        match self {
            PropKey::Index(i) => Some(JsString::from_str(&i.to_string())),
            PropKey::Str(s) => Some(s.clone()),
            PropKey::Sym(_) => None,
        }
    }
}

/// The array index a string denotes, if it is in canonical form.
///
/// Canonical means no leading zeros, no sign, no overflow -- `"01"` and `"1.0"`
/// are ordinary string keys, only `"1"` is an index.
/// Whether a key names an element of a typed array rather than an ordinary
/// property of it.
///
/// Every string that is the canonical form of a number does, even one that
/// names no element there is: `a[-1]` and `a[1.5]` are absorbed by a typed
/// array and read back as `undefined`, rather than becoming properties.
pub fn is_element_key(key: &PropKey) -> bool {
    match key {
        PropKey::Index(_) => true,
        PropKey::Str(s) => is_canonical_numeric(s),
        PropKey::Sym(_) => false,
    }
}

/// Whether `s` is `ToString` of some number -- the spec's
/// `CanonicalNumericIndexString`, minus the number itself.
fn is_canonical_numeric(s: &JsStr) -> bool {
    // `ToString(-0)` is "0", so "-0" is named as the one exception.
    if s.eq_str("-0") {
        return true;
    }
    // Every other spelling starts with a digit, a sign, or the first letter
    // of `Infinity` or `NaN`, which rejects an ordinary name at a glance.
    let Some(first) = s.at(0) else {
        return false;
    };
    let plausible = matches!(first, 0x30..=0x39)
        || first == b'-' as u16
        || first == b'I' as u16
        || first == b'N' as u16;
    if !plausible {
        return false;
    }
    let n = crate::ops::string_to_number(s);
    if n.is_nan() {
        return s.eq_str("NaN");
    }
    s.eq_str(&crate::num::dtoa::number_to_string(n))
}

pub fn canonical_index(s: &JsStr) -> Option<u32> {
    let len = s.len();
    if len == 0 || len > 10 {
        return None;
    }
    let first = s.unit(0);
    if !(b'0' as u16..=b'9' as u16).contains(&first) {
        return None;
    }
    // "0" is an index; "0..." with more digits is not.
    if first == b'0' as u16 && len > 1 {
        return None;
    }
    let mut n: u64 = 0;
    for i in 0..len {
        let c = s.unit(i);
        if !(b'0' as u16..=b'9' as u16).contains(&c) {
            return None;
        }
        n = n * 10 + (c - b'0' as u16) as u64;
        if n > ARRAY_INDEX_MAX as u64 {
            return None;
        }
    }
    Some(n as u32)
}

impl PartialEq for PropKey {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (PropKey::Index(a), PropKey::Index(b)) => a == b,
            (PropKey::Str(a), PropKey::Str(b)) => Ptr::ptr_eq(a, b) || a.equals(b),
            (PropKey::Sym(a), PropKey::Sym(b)) => same_symbol(a, b),
            _ => false,
        }
    }
}
impl Eq for PropKey {}

impl core::hash::Hash for PropKey {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        match self {
            PropKey::Index(i) => {
                state.write_u8(0);
                state.write_u32(*i);
            }
            PropKey::Str(s) => {
                state.write_u8(1);
                state.write_u32(JsString::hash(s));
            }
            PropKey::Sym(s) => {
                state.write_u8(2);
                state.write_usize(Ptr::as_ptr(s) as *const u8 as usize);
            }
        }
    }
}

impl core::fmt::Debug for PropKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PropKey::Index(i) => write!(f, "{i}"),
            PropKey::Str(s) => write!(f, "{s:?}"),
            PropKey::Sym(s) => write!(
                f,
                "Symbol({})",
                s.description
                    .as_ref()
                    .map(|d| d.to_string_lossy())
                    .unwrap_or_default()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn number_narrowing_keeps_negative_zero_a_float() {
        assert!(matches!(Value::number(1.0), Value::Int(1)));
        assert!(matches!(Value::number(-0.0), Value::Float(_)));
        assert!(matches!(Value::number(0.0), Value::Int(0)));
        assert!(matches!(Value::number(1.5), Value::Float(_)));
        assert!(matches!(Value::number(f64::NAN), Value::Float(_)));
        assert!(matches!(Value::number(1e20), Value::Float(_)));
    }

    #[test]
    fn to_boolean_matches_the_falsy_set() {
        assert!(!Value::Undefined.to_boolean());
        assert!(!Value::Null.to_boolean());
        assert!(!Value::Bool(false).to_boolean());
        assert!(!Value::Int(0).to_boolean());
        assert!(!Value::Float(-0.0).to_boolean());
        assert!(!Value::Float(f64::NAN).to_boolean());
        assert!(!Value::string("").to_boolean());
        assert!(
            Value::string("0").to_boolean(),
            "non-empty strings are truthy"
        );
        assert!(Value::Int(1).to_boolean());
        assert!(!Value::bigint(BigInt::zero()).to_boolean());
    }

    #[test]
    fn equality_variants_differ_on_nan_and_zero() {
        let nan = Value::Float(f64::NAN);
        let pos_zero = Value::Int(0);
        let neg_zero = Value::Float(-0.0);

        assert!(!Value::strict_equals(&nan, &nan), "NaN !== NaN");
        assert!(Value::same_value(&nan, &nan), "Object.is(NaN, NaN)");
        assert!(Value::same_value_zero(&nan, &nan));

        assert!(Value::strict_equals(&pos_zero, &neg_zero), "+0 === -0");
        assert!(
            !Value::same_value(&pos_zero, &neg_zero),
            "Object.is(+0, -0) is false"
        );
        assert!(Value::same_value_zero(&pos_zero, &neg_zero));

        // Int and Float spellings of the same number are the same value.
        assert!(Value::strict_equals(&Value::Int(3), &Value::Float(3.0)));
        assert!(Value::same_value(&Value::Int(3), &Value::Float(3.0)));
    }

    #[test]
    fn canonical_indices_reject_non_canonical_spellings() {
        let idx = |s: &str| canonical_index(&JsString::from_str(s));
        assert_eq!(idx("0"), Some(0));
        assert_eq!(idx("42"), Some(42));
        assert_eq!(idx("4294967294"), Some(ARRAY_INDEX_MAX));
        assert_eq!(idx("4294967295"), None, "2^32-1 is a length, not an index");
        assert_eq!(idx("01"), None);
        assert_eq!(idx(""), None);
        assert_eq!(idx("-1"), None);
        assert_eq!(idx("1.0"), None);
        assert_eq!(idx(" 1"), None);
    }

    #[test]
    fn prop_key_from_string_folds_indices() {
        let k = PropKey::from_string(&JsString::from_str("7"));
        assert!(matches!(k, PropKey::Index(7)));
        let k = PropKey::from_string(&JsString::from_str("x"));
        assert!(matches!(k, PropKey::Str(_)));
        // The two spellings hash and compare the same.
        assert_eq!(
            PropKey::from_string(&JsString::from_str("7")),
            PropKey::Index(7)
        );
    }
}
