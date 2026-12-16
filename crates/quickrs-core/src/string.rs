//! JavaScript strings.
//!
//! A JS string is a sequence of 16-bit code units that may contain unpaired
//! surrogates, so it cannot be stored as a Rust `String`. Like QuickJS we keep
//! two representations and pick the narrow one whenever every code unit fits in
//! a byte, which is the overwhelmingly common case.

use crate::sys::prelude::*;
use crate::sys::{Ptr, SlotU32};
use core::cmp::Ordering;
use core::fmt;

/// Storage for a string's code units.
#[derive(Clone)]
pub enum Repr {
    /// Every code unit is <= 0xFF.
    Latin1(Box<[u8]>),
    /// Full 16-bit code units, possibly including unpaired surrogates.
    Utf16(Box<[u16]>),
    /// A window onto another string, so that taking a long substring costs
    /// nothing but a reference. The base is never itself a slice.
    Slice {
        base: JsStr,
        start: usize,
        len: usize,
    },
}

/// The storage kind of a value, for a host that wants to check it. Anything
/// that is not a string reports as normal.
pub fn value_kind(v: &crate::value::Value) -> i32 {
    match v {
        crate::value::Value::Str(s) => s.kind(),
        _ => KIND_NORMAL,
    }
}

/// Build a window onto `base`, which must not itself be a slice.
fn make_slice(base: &JsStr, start: usize, len: usize) -> JsStr {
    Ptr::new(JsString {
        repr: Repr::Slice {
            base: base.clone(),
            start,
            len,
        },
        hash: SlotU32::new(0),
        quoted_units: SlotU32::new(0),
    })
}

/// Below this many code units a substring is copied rather than shared: the
/// window would cost more than the bytes it saves, and it would pin the whole
/// original alive.
const SLICE_THRESHOLD: usize = 512;

/// What a string's storage is, as upstream's test hook reports it.
pub const KIND_NORMAL: i32 = 0;
pub const KIND_SLICE: i32 = 1;

pub struct JsString {
    repr: Repr,
    /// Lazily computed; 0 means "not yet computed".
    hash: SlotU32,
    /// Encoded length including both quotes. Zero denotes an unmeasured string.
    pub(crate) quoted_units: SlotU32,
}

/// Shared, immutable string handle. Strings cannot participate in reference
/// cycles, so plain reference counting is sufficient and no tracing is needed.
pub type JsStr = Ptr<JsString>;

/// The longest string this engine will build, matching upstream's
/// `JS_STRING_LEN_MAX`.
///
/// Every operation that is told how long a string to make checks this before
/// reserving anything, so an absurd request is a `RangeError` rather than an
/// allocation that cannot succeed.
pub const MAX_LENGTH: usize = (1 << 30) - 1;

impl JsString {
    pub fn from_latin1(bytes: Vec<u8>) -> JsStr {
        Ptr::new(JsString {
            repr: Repr::Latin1(bytes.into_boxed_slice()),
            hash: SlotU32::new(0),
            quoted_units: SlotU32::new(0),
        })
    }

    /// Build from 16-bit code units, narrowing to Latin-1 when possible.
    pub fn from_utf16(units: Vec<u16>) -> JsStr {
        if units.iter().all(|&u| u <= 0xFF) {
            Self::from_latin1(units.iter().map(|&u| u as u8).collect())
        } else {
            Ptr::new(JsString {
                repr: Repr::Utf16(units.into_boxed_slice()),
                hash: SlotU32::new(0),
                quoted_units: SlotU32::new(0),
            })
        }
    }

    /// Build from 16-bit code units without attempting to narrow. Used on paths
    /// that already know the string is wide.
    pub fn from_utf16_wide(units: Vec<u16>) -> JsStr {
        Ptr::new(JsString {
            repr: Repr::Utf16(units.into_boxed_slice()),
            hash: SlotU32::new(0),
            quoted_units: SlotU32::new(0),
        })
    }

    // Not `FromStr`: that trait is fallible and returns `Self`, while every
    // `&str` is already a valid string here.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> JsStr {
        if s.is_ascii() {
            return Self::from_latin1(s.as_bytes().to_vec());
        }
        // Latin-1 covers U+0000..U+00FF, which is exactly the set of scalars
        // that encode to one code unit and fit in a byte.
        if s.chars().all(|c| (c as u32) <= 0xFF) {
            return Self::from_latin1(s.chars().map(|c| c as u8).collect());
        }
        Self::from_utf16_wide(s.encode_utf16().collect())
    }

    pub fn empty() -> JsStr {
        Self::from_latin1(Vec::new())
    }

    /// Length in UTF-16 code units, which is what `String.prototype.length` and
    /// every index-taking method use.
    #[inline]
    pub fn len(&self) -> usize {
        match &self.repr {
            Repr::Latin1(b) => b.len(),
            Repr::Utf16(u) => u.len(),
            Repr::Slice { len, .. } => *len,
        }
    }

    /// Which storage this string uses.
    pub fn kind(&self) -> i32 {
        match &self.repr {
            Repr::Slice { .. } => KIND_SLICE,
            _ => KIND_NORMAL,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn is_latin1(&self) -> bool {
        match &self.repr {
            Repr::Latin1(_) => true,
            Repr::Utf16(_) => false,
            Repr::Slice { base, .. } => base.is_latin1(),
        }
    }

    #[inline]
    pub fn repr(&self) -> &Repr {
        &self.repr
    }

    /// Code unit at `i`, or `None` when out of range.
    #[inline]
    pub fn at(&self, i: usize) -> Option<u16> {
        match &self.repr {
            Repr::Latin1(b) => b.get(i).map(|&c| c as u16),
            Repr::Utf16(u) => u.get(i).copied(),
            Repr::Slice { base, start, len } => {
                if i >= *len {
                    return None;
                }
                base.at(start + i)
            }
        }
    }

    /// Code unit at `i` without a bounds check against the caller's own loop
    /// bound. Panics if out of range.
    #[inline]
    pub fn unit(&self, i: usize) -> u16 {
        match &self.repr {
            Repr::Latin1(b) => b[i] as u16,
            Repr::Utf16(u) => u[i],
            Repr::Slice { base, start, .. } => base.unit(start + i),
        }
    }

    /// Code point starting at `i`, following the surrogate-pair rules used by
    /// `codePointAt` and string iteration. Returns the value and its width in
    /// code units.
    pub fn code_point_at(&self, i: usize) -> Option<(u32, usize)> {
        let first = self.at(i)?;
        if (0xD800..0xDC00).contains(&first) {
            if let Some(second) = self.at(i + 1) {
                if (0xDC00..0xE000).contains(&second) {
                    let cp = 0x10000 + ((first as u32 - 0xD800) << 10) + (second as u32 - 0xDC00);
                    return Some((cp, 2));
                }
            }
        }
        Some((first as u32, 1))
    }

    /// Copy the code units into a `Vec`.
    pub fn to_utf16(&self) -> Vec<u16> {
        match &self.repr {
            Repr::Latin1(b) => b.iter().map(|&c| c as u16).collect(),
            Repr::Utf16(u) => u.to_vec(),
            Repr::Slice { .. } => (0..self.len()).map(|i| self.unit(i)).collect(),
        }
    }

    /// Lossy conversion for host-side use (printing, file paths, error text).
    /// Unpaired surrogates become U+FFFD.
    pub fn to_string_lossy(&self) -> String {
        match &self.repr {
            Repr::Latin1(b) => b.iter().map(|&c| c as char).collect(),
            Repr::Utf16(u) => String::from_utf16_lossy(u),
            Repr::Slice { base, start, len } => match base.repr() {
                Repr::Latin1(b) => b[*start..*start + *len]
                    .iter()
                    .map(|&c| c as char)
                    .collect(),
                _ => String::from_utf16_lossy(&self.to_utf16()),
            },
        }
    }

    /// True when the string equals this Rust literal. Used heavily by the parser
    /// and by well-known-name checks.
    /// Inlined so that `s` is known at the call site: `is_ascii` on a literal
    /// then folds away, and so does the comparison of the lengths.
    #[inline]
    pub fn eq_str(&self, s: &str) -> bool {
        if s.is_ascii() {
            // One byte per code unit, so lengths are directly comparable.
            if self.len() != s.len() {
                return false;
            }
            if let Repr::Latin1(bytes) = &self.repr {
                return bytes.as_ref() == s.as_bytes();
            }
            return s
                .as_bytes()
                .iter()
                .enumerate()
                .all(|(i, &b)| self.unit(i) == b as u16);
        }
        let mut i = 0usize;
        for unit in s.encode_utf16() {
            match self.at(i) {
                Some(u) if u == unit => i += 1,
                _ => return false,
            }
        }
        i == self.len()
    }

    /// Slice by code-unit range, clamped to the string's bounds.
    pub fn substring(s: &JsStr, start: usize, end: usize) -> JsStr {
        let this: &JsString = s;
        let len = this.len();
        let start = start.min(len);
        let end = end.clamp(start, len);
        match &this.repr {
            // A slice of a slice points at the ultimate base, so the chain
            // never grows and indexing stays one indirection deep.
            Repr::Slice {
                base,
                start: base_start,
                ..
            } => JsString::substring(base, base_start + start, base_start + end),
            Repr::Latin1(b) => {
                if end - start >= SLICE_THRESHOLD {
                    return make_slice(s, start, end - start);
                }
                JsString::from_latin1(b[start..end].to_vec())
            }
            Repr::Utf16(u) => {
                if end - start >= SLICE_THRESHOLD {
                    return make_slice(s, start, end - start);
                }
                JsString::from_utf16(u[start..end].to_vec())
            }
        }
    }

    /// Decimal integer concatenation without an intermediate heap
    /// string. Keep code units intact, including lone UTF-16 surrogates.
    pub(crate) fn concat_integer(text: &JsStr, value: i32, suffix: bool) -> Option<JsStr> {
        let mut buf = [0u8; 11];
        let mut start = buf.len();
        let mut n = value.unsigned_abs();
        loop {
            start -= 1;
            buf[start] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        if value < 0 {
            start -= 1;
            buf[start] = b'-';
        }
        let digits = &buf[start..];
        let size = text.len().checked_add(digits.len())?;
        if size > MAX_LENGTH {
            return None;
        }
        if let Repr::Latin1(bytes) = &text.repr {
            let mut result = Vec::with_capacity(size);
            if suffix {
                result.extend_from_slice(bytes);
            }
            result.extend_from_slice(digits);
            if !suffix {
                result.extend_from_slice(bytes);
            }
            return Some(Self::from_latin1(result));
        }
        let mut result = Vec::with_capacity(size);
        if suffix {
            text.append_to(&mut result);
        }
        result.extend(digits.iter().map(|&d| u16::from(d)));
        if !suffix {
            text.append_to(&mut result);
        }
        Some(Self::from_utf16(result))
    }

    pub fn concat(a: &JsStr, b: &JsStr) -> JsStr {
        if a.is_empty() {
            return b.clone();
        }
        if b.is_empty() {
            return a.clone();
        }
        match (&a.repr, &b.repr) {
            (Repr::Latin1(x), Repr::Latin1(y)) => {
                let mut out = Vec::with_capacity(x.len() + y.len());
                out.extend_from_slice(x);
                out.extend_from_slice(y);
                JsString::from_latin1(out)
            }
            _ if a.is_latin1() && b.is_latin1() => {
                let mut out = Vec::with_capacity(a.len() + b.len());
                for i in 0..a.len() {
                    out.push(a.unit(i) as u8);
                }
                for i in 0..b.len() {
                    out.push(b.unit(i) as u8);
                }
                JsString::from_latin1(out)
            }
            _ => {
                let mut out = Vec::with_capacity(a.len() + b.len());
                a.append_to(&mut out);
                b.append_to(&mut out);
                JsString::from_utf16_wide(out)
            }
        }
    }

    fn append_to(&self, out: &mut Vec<u16>) {
        match &self.repr {
            Repr::Latin1(b) => out.extend(b.iter().map(|&c| c as u16)),
            Repr::Utf16(u) => out.extend_from_slice(u),
            Repr::Slice { .. } => out.extend((0..self.len()).map(|i| self.unit(i))),
        }
    }

    /// Ordering by code unit, which is what `<` and `Array.prototype.sort` use.
    pub fn compare(&self, other: &JsString) -> Ordering {
        match (&self.repr, &other.repr) {
            (Repr::Latin1(a), Repr::Latin1(b)) => a.cmp(b),
            _ => {
                let n = self.len().min(other.len());
                for i in 0..n {
                    match self.unit(i).cmp(&other.unit(i)) {
                        Ordering::Equal => continue,
                        ord => return ord,
                    }
                }
                self.len().cmp(&other.len())
            }
        }
    }

    pub fn equals(&self, other: &JsString) -> bool {
        if core::ptr::eq(self, other) {
            return true;
        }
        if self.len() != other.len() {
            return false;
        }
        match (&self.repr, &other.repr) {
            // Two property names of the same length usually differ in their
            // first unit, and settling that here is cheaper than the call into
            // `memcmp` that comparing the slices would make.
            (Repr::Latin1(a), Repr::Latin1(b)) => a.first() == b.first() && a == b,
            (Repr::Utf16(a), Repr::Utf16(b)) => a.first() == b.first() && a == b,
            _ => (0..self.len()).all(|i| self.unit(i) == other.unit(i)),
        }
    }

    /// FNV-1a over code units, cached after the first call.
    pub fn hash(&self) -> u32 {
        let cached = self.hash.get();
        if cached != 0 {
            return cached;
        }
        let mut h: u32 = 0x811c9dc5;
        for i in 0..self.len() {
            let u = self.unit(i);
            h ^= (u & 0xFF) as u32;
            h = h.wrapping_mul(0x01000193);
            h ^= (u >> 8) as u32;
            h = h.wrapping_mul(0x01000193);
        }
        // Reserve 0 for "uncomputed".
        let h = if h == 0 { 1 } else { h };
        self.hash.set(h);
        h
    }

    /// Index of the first occurrence of `needle` at or after `from`.
    pub fn index_of(&self, needle: &JsString, from: usize) -> Option<usize> {
        let hlen = self.len();
        let nlen = needle.len();
        if nlen == 0 {
            return Some(from.min(hlen));
        }
        if nlen > hlen {
            return None;
        }
        let mut i = from.min(hlen);
        while i + nlen <= hlen {
            if (0..nlen).all(|j| self.unit(i + j) == needle.unit(j)) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Index of the last occurrence of `needle` starting at or before `from`.
    pub fn last_index_of(&self, needle: &JsString, from: usize) -> Option<usize> {
        let hlen = self.len();
        let nlen = needle.len();
        if nlen > hlen {
            return None;
        }
        let mut i = from.min(hlen - nlen);
        loop {
            if (0..nlen).all(|j| self.unit(i + j) == needle.unit(j)) {
                return Some(i);
            }
            if i == 0 {
                return None;
            }
            i -= 1;
        }
    }
}

impl fmt::Debug for JsString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.to_string_lossy())
    }
}

impl fmt::Display for JsString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_lossy())
    }
}

impl PartialEq for JsString {
    fn eq(&self, other: &Self) -> bool {
        self.equals(other)
    }
}
impl Eq for JsString {}

impl core::hash::Hash for JsString {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        state.write_u32(JsString::hash(self))
    }
}

impl Ord for JsString {
    fn cmp(&self, other: &Self) -> Ordering {
        self.compare(other)
    }
}
impl PartialOrd for JsString {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Incremental string builder that stays narrow until a wide unit forces it to
/// widen. This is the Rust counterpart of QuickJS's `StringBuffer`.
pub struct StringBuilder {
    latin1: Vec<u8>,
    utf16: Vec<u16>,
    wide: bool,
}

impl Default for StringBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl StringBuilder {
    pub fn new() -> Self {
        StringBuilder {
            latin1: Vec::new(),
            utf16: Vec::new(),
            wide: false,
        }
    }

    pub fn with_capacity(n: usize) -> Self {
        StringBuilder {
            latin1: Vec::with_capacity(n),
            utf16: Vec::new(),
            wide: false,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        if self.wide {
            self.utf16.len()
        } else {
            self.latin1.len()
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Roll back in code units, including across Latin-1 to UTF-16 promotion.
    pub(crate) fn rollback(&mut self, checkpoint: usize) {
        if self.wide {
            self.utf16.truncate(checkpoint)
        } else {
            self.latin1.truncate(checkpoint)
        }
    }
    fn widen(&mut self) {
        if !self.wide {
            self.utf16 = self.latin1.iter().map(|&c| c as u16).collect();
            self.latin1 = Vec::new();
            self.wide = true;
        }
    }

    /// Append one UTF-16 code unit.
    #[inline]
    pub fn push_unit(&mut self, u: u16) {
        if self.wide {
            self.utf16.push(u);
        } else if u <= 0xFF {
            self.latin1.push(u as u8);
        } else {
            self.widen();
            self.utf16.push(u);
        }
    }

    /// Append a Unicode code point, encoding as a surrogate pair when needed.
    /// Values in the surrogate range are appended verbatim, matching the engine
    /// paths that legitimately produce lone surrogates.
    pub fn push_code_point(&mut self, cp: u32) {
        if cp <= 0xFFFF {
            self.push_unit(cp as u16);
        } else {
            let v = cp - 0x10000;
            self.push_unit(0xD800 + ((v >> 10) as u16));
            self.push_unit(0xDC00 + ((v & 0x3FF) as u16));
        }
    }

    pub fn push_char(&mut self, c: char) {
        self.push_code_point(c as u32);
    }

    pub fn push_str(&mut self, s: &str) {
        if !self.wide && s.is_ascii() {
            self.latin1.extend_from_slice(s.as_bytes());
            return;
        }
        for c in s.chars() {
            self.push_char(c);
        }
    }

    pub fn push_js_string(&mut self, s: &JsString) {
        if let Repr::Slice { .. } = s.repr() {
            self.push_js_slice(s, 0, s.len());
            return;
        }
        match s.repr() {
            Repr::Latin1(b) => {
                if self.wide {
                    self.utf16.extend(b.iter().map(|&c| c as u16));
                } else {
                    self.latin1.extend_from_slice(b);
                }
            }
            Repr::Utf16(u) => {
                self.widen();
                self.utf16.extend_from_slice(u);
            }
            Repr::Slice { .. } => unreachable!("handled above"),
        }
    }

    /// Append a code-unit range of `s`.
    pub fn push_js_slice(&mut self, s: &JsString, start: usize, end: usize) {
        let end = end.min(s.len());
        let start = start.min(end);
        match s.repr() {
            Repr::Latin1(b) => {
                if self.wide {
                    self.utf16.extend(b[start..end].iter().map(|&c| c as u16));
                } else {
                    self.latin1.extend_from_slice(&b[start..end]);
                }
            }
            Repr::Utf16(u) => {
                self.widen();
                self.utf16.extend_from_slice(&u[start..end]);
            }
            Repr::Slice { .. } => {
                if s.is_latin1() && !self.wide {
                    self.latin1.extend((start..end).map(|i| s.unit(i) as u8));
                } else {
                    self.widen();
                    self.utf16.extend((start..end).map(|i| s.unit(i)));
                }
            }
        }
    }

    pub fn finish(self) -> JsStr {
        if self.wide {
            JsString::from_utf16(self.utf16)
        } else {
            // A short builder often has excess capacity. Copy to the
            // exact layout instead of asking the OS heap to shrink in place.
            if self.latin1.len() < self.latin1.capacity() && self.latin1.len() <= 128 {
                JsString::from_latin1(self.latin1.as_slice().to_vec())
            } else {
                JsString::from_latin1(self.latin1)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_and_wide_round_trip() {
        let a = JsString::from_str("hello");
        assert!(a.is_latin1());
        assert_eq!(a.len(), 5);
        assert_eq!(a.to_string_lossy(), "hello");

        let b = JsString::from_str("héllo");
        assert!(b.is_latin1(), "U+00E9 fits in Latin-1");
        assert_eq!(b.len(), 5);

        let c = JsString::from_str("日本語");
        assert!(!c.is_latin1());
        assert_eq!(c.len(), 3);
        assert_eq!(c.to_string_lossy(), "日本語");
    }

    #[test]
    fn astral_code_points_use_surrogate_pairs() {
        let s = JsString::from_str("\u{1F600}");
        assert_eq!(s.len(), 2, "astral code point is two code units");
        assert_eq!(s.code_point_at(0), Some((0x1F600, 2)));
        assert_eq!(s.at(0), Some(0xD83D));
        assert_eq!(s.at(1), Some(0xDE00));
    }

    #[test]
    fn lone_surrogates_survive() {
        let s = JsString::from_utf16_wide(vec![0xD800]);
        assert_eq!(s.len(), 1);
        assert_eq!(s.code_point_at(0), Some((0xD800, 1)));
    }

    #[test]
    fn comparison_is_by_code_unit() {
        let a = JsString::from_str("a");
        let b = JsString::from_str("b");
        assert_eq!(a.compare(&b), Ordering::Less);
        let long = JsString::from_str("ab");
        assert_eq!(a.compare(&long), Ordering::Less);
    }

    #[test]
    fn builder_widens_on_demand() {
        let mut sb = StringBuilder::new();
        sb.push_str("abc");
        sb.push_code_point(0x4E00);
        let s = sb.finish();
        assert_eq!(s.len(), 4);
        assert!(!s.is_latin1());
        assert_eq!(s.to_string_lossy(), "abc\u{4E00}");
    }

    #[test]
    fn index_of_handles_empty_and_missing() {
        let h = JsString::from_str("banana");
        assert_eq!(h.index_of(&JsString::from_str("an"), 0), Some(1));
        assert_eq!(h.index_of(&JsString::from_str("an"), 2), Some(3));
        assert_eq!(h.index_of(&JsString::from_str("xy"), 0), None);
        assert_eq!(h.index_of(&JsString::empty(), 3), Some(3));
        assert_eq!(h.last_index_of(&JsString::from_str("an"), 6), Some(3));
    }
}
