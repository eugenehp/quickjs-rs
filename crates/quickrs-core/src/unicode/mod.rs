//! Unicode support.
//!
//! Character-class and normalisation tables are generated (see [`tables`] and
//! [`normalize_tables`]); case mapping reuses the tables built into `core`,
//! which keeps the compiled size down and works the same in a `no_std` build.

#[cfg(feature = "unicode-properties")]
pub mod category;
#[cfg(feature = "unicode-normalize")]
pub mod normalize;
#[cfg(feature = "unicode-normalize")]
pub mod normalize_tables;
pub mod tables;

pub use tables::{
    is_id_continue, is_id_start, is_line_terminator, is_white_space, UNICODE_VERSION,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_identifier_rules() {
        assert!(is_id_start('a' as u32));
        assert!(is_id_start('Z' as u32));
        assert!(is_id_start('$' as u32));
        assert!(is_id_start('_' as u32));
        assert!(!is_id_start('0' as u32));
        assert!(!is_id_start('-' as u32));
        assert!(is_id_continue('0' as u32));
        assert!(is_id_continue('$' as u32));
        assert!(!is_id_continue(' ' as u32));
    }

    #[test]
    fn non_ascii_identifier_rules() {
        assert!(is_id_start('é' as u32));
        assert!(is_id_start('日' as u32), "Lo starts an identifier");
        assert!(is_id_start(0x2118), "Other_ID_Start U+2118");
        assert!(!is_id_start(0x00B7), "U+00B7 only continues");
        assert!(is_id_continue(0x00B7), "Other_ID_Continue U+00B7");
        assert!(is_id_continue(0x0301), "combining marks continue");
        assert!(!is_id_start(0x0301));
        assert!(is_id_continue(0x200C), "ZWNJ is allowed by ECMAScript");
        assert!(is_id_continue(0x200D), "ZWJ is allowed by ECMAScript");
        assert!(
            !is_id_start(0x00D7),
            "multiplication sign is Pattern_Syntax"
        );
    }

    #[test]
    fn whitespace_and_line_terminators_are_disjoint() {
        assert!(is_white_space(0x20));
        assert!(is_white_space(0x09));
        assert!(is_white_space(0xA0), "NBSP");
        assert!(is_white_space(0xFEFF), "ZWNBSP");
        assert!(is_white_space(0x2003), "EM space is Zs");
        assert!(
            !is_white_space(0x0A),
            "LF is a line terminator, not whitespace"
        );
        assert!(is_line_terminator(0x0A));
        assert!(is_line_terminator(0x0D));
        assert!(is_line_terminator(0x2028));
        assert!(is_line_terminator(0x2029));
        assert!(!is_line_terminator(0x20));
    }
}
