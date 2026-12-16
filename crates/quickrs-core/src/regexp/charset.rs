//! Character sets for regular expression classes.
//!
//! A set is a sorted, non-overlapping list of inclusive code point ranges. Every
//! class -- `[a-z]`, `\d`, `\p{L}`, and their negations -- reduces to one of
//! these, so matching a character is a binary search regardless of how the class
//! was written.

use crate::sys::prelude::*;
#[cfg(feature = "unicode-properties")]
use crate::unicode::category;

#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct CharSet {
    /// Sorted, non-overlapping, inclusive ranges.
    ranges: Vec<(u32, u32)>,
}

/// The largest code point.
pub const MAX_CODE_POINT: u32 = 0x10FFFF;

impl CharSet {
    pub fn new() -> CharSet {
        CharSet::default()
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    pub fn ranges(&self) -> &[(u32, u32)] {
        &self.ranges
    }

    pub fn from_ranges(mut ranges: Vec<(u32, u32)>) -> CharSet {
        ranges.sort_unstable();
        let mut set = CharSet { ranges: Vec::new() };
        for (lo, hi) in ranges {
            set.push_sorted(lo, hi);
        }
        set
    }

    pub fn single(c: u32) -> CharSet {
        CharSet {
            ranges: vec![(c, c)],
        }
    }

    pub fn range(lo: u32, hi: u32) -> CharSet {
        if lo > hi {
            return CharSet::new();
        }
        CharSet {
            ranges: vec![(lo, hi)],
        }
    }

    /// Everything, which is what `.` matches with the `s` flag.
    pub fn all() -> CharSet {
        CharSet::range(0, MAX_CODE_POINT)
    }

    pub fn add(&mut self, lo: u32, hi: u32) {
        if lo > hi {
            return;
        }
        self.ranges.push((lo, hi));
        self.ranges.sort_unstable();
        let merged = core::mem::take(&mut self.ranges);
        for (a, b) in merged {
            self.push_sorted(a, b);
        }
    }

    /// Append a range that is not less than everything already present,
    /// coalescing with the previous one when they touch or overlap.
    fn push_sorted(&mut self, lo: u32, hi: u32) {
        if let Some(last) = self.ranges.last_mut() {
            // `lo <= last.1 + 1` covers both overlap and adjacency, so
            // `[a-b][c-d]` with b + 1 == c becomes one range.
            if lo <= last.1.saturating_add(1) {
                last.1 = last.1.max(hi);
                return;
            }
        }
        self.ranges.push((lo, hi));
    }

    pub fn union(&mut self, other: &CharSet) {
        for &(lo, hi) in &other.ranges {
            self.add(lo, hi);
        }
    }

    /// Everything not in this set.
    pub fn negate(&self) -> CharSet {
        let mut out = Vec::new();
        let mut next = 0u32;
        for &(lo, hi) in &self.ranges {
            if lo > next {
                out.push((next, lo - 1));
            }
            next = hi.saturating_add(1);
            if next > MAX_CODE_POINT {
                break;
            }
        }
        if next <= MAX_CODE_POINT {
            out.push((next, MAX_CODE_POINT));
        }
        CharSet { ranges: out }
    }

    /// Keep only what is also in `other`.
    pub fn intersect(&self, other: &CharSet) -> CharSet {
        let mut out = Vec::new();
        for &(a, b) in &self.ranges {
            for &(c, d) in &other.ranges {
                let lo = a.max(c);
                let hi = b.min(d);
                if lo <= hi {
                    out.push((lo, hi));
                }
            }
        }
        CharSet::from_ranges(out)
    }

    /// Remove everything that is in `other`.
    pub fn subtract(&self, other: &CharSet) -> CharSet {
        self.intersect(&other.negate())
    }

    pub fn contains(&self, c: u32) -> bool {
        self.ranges
            .binary_search_by(|&(lo, hi)| {
                if c < lo {
                    core::cmp::Ordering::Greater
                } else if c > hi {
                    core::cmp::Ordering::Less
                } else {
                    core::cmp::Ordering::Equal
                }
            })
            .is_ok()
    }

    /// Add every character that case-folds to one already in the set.
    ///
    /// This is what makes `/[a-z]/i` match `A`: the class is closed over case
    /// once, at compile time, rather than every character being folded during
    /// the match.
    pub fn close_over_case(&self, unicode: bool) -> CharSet {
        let mut out = self.clone();
        // Scanning the whole code space would be wasteful; case mappings only
        // exist below this point.
        const CASE_LIMIT: u32 = 0x1E944;
        let limit = if unicode { CASE_LIMIT } else { 0xFFFF };
        for &(lo, hi) in &self.ranges {
            let hi = hi.min(limit);
            for c in lo..=hi {
                let Some(ch) = char::from_u32(c) else {
                    continue;
                };
                for folded in fold_variants(ch) {
                    out.add(folded, folded);
                }
            }
        }
        out
    }

    /// A predefined class escape.
    pub fn escape(kind: ClassEscape, unicode: bool) -> CharSet {
        match kind {
            ClassEscape::Digit => CharSet::range('0' as u32, '9' as u32),
            ClassEscape::NotDigit => CharSet::range('0' as u32, '9' as u32).negate(),
            ClassEscape::Word => word_chars(),
            ClassEscape::NotWord => word_chars().negate(),
            ClassEscape::Space => space_chars(),
            ClassEscape::NotSpace => space_chars().negate(),
            ClassEscape::Property(name, value, negated) => {
                let set = unicode_property(&name, value.as_deref()).unwrap_or_default();
                let _ = unicode;
                if negated {
                    set.negate()
                } else {
                    set
                }
            }
        }
    }
}

/// The class escapes a pattern can use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClassEscape {
    Digit,
    NotDigit,
    Word,
    NotWord,
    Space,
    NotSpace,
    /// `\p{Name}` or `\p{Name=Value}`, and their `\P` negations.
    Property(String, Option<String>, bool),
}

/// `\w`: ASCII letters, digits and underscore.
fn word_chars() -> CharSet {
    CharSet::from_ranges(vec![
        ('a' as u32, 'z' as u32),
        ('A' as u32, 'Z' as u32),
        ('0' as u32, '9' as u32),
        ('_' as u32, '_' as u32),
    ])
}

/// `\s`: every `WhiteSpace` and `LineTerminator`.
fn space_chars() -> CharSet {
    let mut set = CharSet::from_ranges(vec![
        (0x09, 0x0D),
        (0x20, 0x20),
        (0xA0, 0xA0),
        (0x1680, 0x1680),
        (0x2000, 0x200A),
        (0x2028, 0x2029),
        (0x202F, 0x202F),
        (0x205F, 0x205F),
        (0x3000, 0x3000),
        (0xFEFF, 0xFEFF),
    ]);
    // Anything else the tables call whitespace, so the two stay consistent.
    for &(lo, hi) in crate::unicode::tables::WHITE_SPACE {
        set.add(lo, hi);
    }
    set
}

/// Resolve a `\p{...}` property name to a set.
///
/// General categories, scripts, script extensions and selected binary properties.
pub fn unicode_property(name: &str, value: Option<&str>) -> Option<CharSet> {
    // `\p{General_Category=Lu}` and the bare `\p{Lu}` shorthand.
    let category_name = match (name, value) {
        ("General_Category" | "gc", Some(v)) => Some(v),
        (n, None) => Some(n),
        _ => None,
    };

    if let Some(cat) = category_name {
        if let Some(set) = category_set(cat) {
            return Some(set);
        }
    }

    #[cfg(feature = "unicode-properties")]
    if let ("Script" | "sc" | "Script_Extensions" | "scx", Some(script)) = (name, value) {
        return super::scripts::ranges(script, matches!(name, "Script_Extensions" | "scx"))
            .map(ranges_to_set);
    }
    // Binary properties.
    let binary = match name {
        "Any" => CharSet::all(),
        "ASCII" => CharSet::range(0, 0x7F),
        "Assigned" => {
            // Everything with a general category, i.e. not `Cn`.
            let mut set = CharSet::new();
            for letter in ['L', 'M', 'N', 'P', 'S', 'Z', 'C'] {
                if let Some(s) = category_set(&letter.to_string()) {
                    set.union(&s);
                }
            }
            set
        }
        "White_Space" => space_chars(),
        "Alphabetic" | "Alpha" => category_set("L")?,
        "ID_Start" => ranges_to_set(crate::unicode::tables::ID_START),
        "ID_Continue" => ranges_to_set(crate::unicode::tables::ID_CONTINUE),
        "Uppercase" => category_set("Lu")?,
        "Lowercase" => category_set("Ll")?,
        _ => return None,
    };
    Some(binary)
}

/// A general category or category group as a set.
///
/// Either spelling is accepted: `Letter` names the same set as `L`.
///
/// Without the `unicode-properties` feature the tables are not compiled in, so
/// every property name is one this build has not heard of.
#[cfg(not(feature = "unicode-properties"))]
fn category_set(_name: &str) -> Option<CharSet> {
    None
}

/// A general category or category group as a set.
///
/// Either spelling is accepted: `Letter` names the same set as `L`.
#[cfg(feature = "unicode-properties")]
fn category_set(name: &str) -> Option<CharSet> {
    let name = category::canonical_category(name);
    if name == "LC" {
        // The cased letters, which the specification names as a group but the
        // tables hold one by one.
        let mut set = CharSet::new();
        for m in ["Ll", "Lt", "Lu"] {
            if let Some(r) = category::general_category(m) {
                set.union(&ranges_to_set(r));
            }
        }
        return Some(set);
    }
    if name.len() == 1 {
        let letter = name.chars().next()?;
        let members = category::category_group(letter)?;
        let mut set = CharSet::new();
        for m in members {
            if let Some(r) = category::general_category(m) {
                set.union(&ranges_to_set(r));
            }
        }
        return Some(set);
    }
    category::general_category(name).map(ranges_to_set)
}

fn ranges_to_set(ranges: &[(u32, u32)]) -> CharSet {
    CharSet {
        ranges: ranges.to_vec(),
    }
}

/// Every code point that case-folds together with `c`, including itself.
pub fn fold_variants(c: char) -> Vec<u32> {
    let mut out = Vec::new();
    // Simple folding only: a mapping that expands to several characters, as
    // `ß` does, has no single-character counterpart to add to a class.
    let mut lower = c.to_lowercase();
    if lower.clone().count() == 1 {
        out.push(lower.next().unwrap() as u32);
    }
    let mut upper = c.to_uppercase();
    if upper.clone().count() == 1 {
        out.push(upper.next().unwrap() as u32);
    }
    out.push(c as u32);
    out
}

/// The canonical form used to compare two characters case-insensitively.
pub fn canonicalize(c: u32, unicode: bool) -> u32 {
    let Some(ch) = char::from_u32(c) else {
        return c;
    };
    let mut upper = ch.to_uppercase();
    let first = upper.next().unwrap_or(ch);
    // A multi-character uppercase mapping does not canonicalise.
    if upper.next().is_some() {
        return c;
    }
    if !unicode {
        // Without `u`, a non-ASCII character may not fold to an ASCII one.
        if c >= 0x80 && (first as u32) < 0x80 {
            return c;
        }
    }
    first as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_coalesce_and_stay_sorted() {
        let s = CharSet::from_ranges(vec![(5, 10), (1, 3), (4, 4), (20, 25)]);
        assert_eq!(s.ranges(), &[(1, 10), (20, 25)], "adjacent ranges merge");
        assert!(s.contains(1) && s.contains(10) && s.contains(22));
        assert!(!s.contains(11) && !s.contains(0));
    }

    #[test]
    fn negation_covers_the_gaps() {
        let s = CharSet::range(b'a' as u32, b'z' as u32);
        let n = s.negate();
        assert!(!n.contains(b'a' as u32));
        assert!(n.contains(b'A' as u32));
        assert!(n.contains(0));
        assert!(n.contains(MAX_CODE_POINT));
        // Negating twice is the identity.
        assert_eq!(n.negate().ranges(), s.ranges());
    }

    #[test]
    fn set_algebra() {
        let a = CharSet::range(1, 10);
        let b = CharSet::range(5, 15);
        assert_eq!(a.intersect(&b).ranges(), &[(5, 10)]);
        assert_eq!(a.subtract(&b).ranges(), &[(1, 4)]);
    }

    #[test]
    fn predefined_escapes() {
        let d = CharSet::escape(ClassEscape::Digit, false);
        assert!(d.contains('5' as u32) && !d.contains('a' as u32));
        let w = CharSet::escape(ClassEscape::Word, false);
        assert!(w.contains('_' as u32) && w.contains('Z' as u32) && !w.contains('-' as u32));
        let s = CharSet::escape(ClassEscape::Space, false);
        assert!(s.contains(' ' as u32) && s.contains(0x0A) && !s.contains('a' as u32));
        let nd = CharSet::escape(ClassEscape::NotDigit, false);
        assert!(!nd.contains('5' as u32) && nd.contains('a' as u32));
    }

    #[test]
    #[cfg(feature = "unicode-properties")]
    fn unicode_properties() {
        let l = unicode_property("L", None).unwrap();
        assert!(l.contains('a' as u32) && l.contains('日' as u32));
        assert!(!l.contains('1' as u32));
        let lu = unicode_property("Lu", None).unwrap();
        assert!(lu.contains('A' as u32) && !lu.contains('a' as u32));
        let n = unicode_property("General_Category", Some("Nd")).unwrap();
        assert!(n.contains('7' as u32));
        assert!(unicode_property("ASCII", None).unwrap().contains(0x7F));
        assert!(!unicode_property("ASCII", None).unwrap().contains(0x80));
        assert!(unicode_property("NoSuchProperty", None).is_none());
    }

    #[test]
    fn case_closure_adds_the_other_case() {
        let s = CharSet::range('a' as u32, 'c' as u32).close_over_case(true);
        assert!(s.contains('A' as u32) && s.contains('B' as u32));
        assert!(s.contains('a' as u32));
        assert!(!s.contains('D' as u32));
    }

    #[test]
    fn canonicalisation_folds_case() {
        assert_eq!(canonicalize('a' as u32, false), 'A' as u32);
        assert_eq!(canonicalize('A' as u32, false), 'A' as u32);
        // Without the `u` flag a non-ASCII character never folds to ASCII.
        assert_eq!(canonicalize(0x017F, false), 0x017F, "long s stays put");
    }
}
