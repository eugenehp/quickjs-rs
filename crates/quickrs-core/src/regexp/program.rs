//! Compiled regular expression programs.

use crate::string::JsStr;
use crate::sys::prelude::*;

/// Flags a pattern was compiled with.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Flags {
    /// `d` -- report substring indices.
    pub indices: bool,
    /// `g` -- global.
    pub global: bool,
    /// `i` -- case-insensitive.
    pub ignore_case: bool,
    /// `m` -- `^` and `$` match at line breaks.
    pub multiline: bool,
    /// `s` -- `.` matches a line terminator.
    pub dot_all: bool,
    /// `u` -- Unicode mode, matching by code point.
    pub unicode: bool,
    /// `v` -- Unicode sets mode.
    pub unicode_sets: bool,
    /// `y` -- sticky.
    pub sticky: bool,
}

impl Flags {
    /// Parse a flags string, rejecting unknown or repeated letters.
    pub fn parse(s: &JsStr) -> Result<Flags, String> {
        let mut f = Flags::default();
        for i in 0..s.len() {
            let c = s.unit(i);
            let slot = match c as u8 as char {
                'd' => &mut f.indices,
                'g' => &mut f.global,
                'i' => &mut f.ignore_case,
                'm' => &mut f.multiline,
                's' => &mut f.dot_all,
                'u' => &mut f.unicode,
                'v' => &mut f.unicode_sets,
                'y' => &mut f.sticky,
                _ => return Err("invalid regular expression flag".to_string()),
            };
            if *slot {
                return Err("duplicate regular expression flag".to_string());
            }
            *slot = true;
        }
        if f.unicode && f.unicode_sets {
            return Err("the 'u' and 'v' flags are mutually exclusive".to_string());
        }
        Ok(f)
    }
}

/// The canonical flag string, in the order `Symbol.replace` and
/// `RegExp.prototype.flags` produce.
impl core::fmt::Display for Flags {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        for (on, c) in [
            (self.indices, 'd'),
            (self.global, 'g'),
            (self.ignore_case, 'i'),
            (self.multiline, 'm'),
            (self.dot_all, 's'),
            (self.unicode, 'u'),
            (self.unicode_sets, 'v'),
            (self.sticky, 'y'),
        ] {
            if on {
                write!(f, "{c}")?;
            }
        }
        Ok(())
    }
}

/// A compiled pattern.
pub struct Program {
    pub flags: Flags,
    /// Number of capture groups, including group 0.
    pub group_count: usize,
    /// Names of the named capture groups, in group order.
    pub group_names: Vec<Option<JsStr>>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::string::JsString;

    #[test]
    fn flags_round_trip_in_canonical_order() {
        let f = Flags::parse(&JsString::from_str("gimsuy")).unwrap();
        assert!(f.global && f.ignore_case && f.multiline && f.dot_all && f.unicode && f.sticky);
        assert_eq!(f.to_string(), "gimsuy");
        // Canonical order is independent of the order written.
        let f = Flags::parse(&JsString::from_str("yug")).unwrap();
        assert_eq!(f.to_string(), "guy");
    }

    #[test]
    fn invalid_flag_combinations_are_rejected() {
        assert!(
            Flags::parse(&JsString::from_str("gg")).is_err(),
            "duplicate"
        );
        assert!(Flags::parse(&JsString::from_str("x")).is_err(), "unknown");
        assert!(
            Flags::parse(&JsString::from_str("uv")).is_err(),
            "'u' and 'v' are mutually exclusive"
        );
        assert!(Flags::parse(&JsString::from_str("")).is_ok());
    }
}
