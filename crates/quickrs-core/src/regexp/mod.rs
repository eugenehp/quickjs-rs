//! The regular expression engine.
//!
//! Mirrors upstream's `libregexp.c`: a pattern is compiled to a bytecode
//! program, which a backtracking matcher then executes. Keeping the compiled
//! form separate from the `RegExp` object means a literal can be compiled once
//! and shared by every evaluation of the expression that produced it.

pub mod charset;
pub mod compile;
pub mod exec;
pub mod parser;
pub mod program;
#[cfg(feature = "unicode-properties")]
mod scripts;

pub use compile::Program;
pub use program::Flags;

use crate::string::JsStr;
use crate::sys::prelude::*;

/// Parse and compile a pattern.
pub fn compile(pattern: &JsStr, flags: Flags) -> Result<Program, String> {
    let unicode = flags.unicode || flags.unicode_sets;
    let parser =
        parser::Parser::new_with_sets(pattern, unicode, flags.ignore_case, flags.unicode_sets);
    let mut parsed = parser.parse()?;
    // Named references can only be resolved once every group name is known.
    compile::resolve_named_refs(&mut parsed.root, &parsed.group_names)?;
    compile::Compiler::compile(parsed, flags)
}

/// Run `program` against `text`, starting the search at `start`.
///
/// Returns the capture boundaries, in code units. A sticky pattern only tries
/// `start` itself; any other searches forward.
pub fn exec(program: &Program, text: &JsStr, start: usize) -> Option<exec::Captures> {
    let unicode = program.flags.unicode || program.flags.unicode_sets;
    let input = exec::Input::new(text, unicode);
    if start > text.len() {
        return None;
    }
    if program.flags.sticky {
        exec::match_at(program, &input, start)
    } else {
        exec::search(program, &input, start).map(|(_, caps)| caps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::string::JsString;

    /// Compile `pattern` with `flags`, or panic with the error.
    fn prog(pattern: &str, flags: &str) -> Program {
        let f = Flags::parse(&JsString::from_str(flags)).expect("valid flags");
        compile(&JsString::from_str(pattern), f)
            .unwrap_or_else(|e| panic!("{pattern:?} should compile, got: {e}"))
    }

    /// The text of the whole match, or `None`.
    fn first(pattern: &str, flags: &str, subject: &str) -> Option<String> {
        let p = prog(pattern, flags);
        let text = JsString::from_str(subject);
        let caps = exec(&p, &text, 0)?;
        let (a, b) = (caps[0]?, caps[1]?);
        Some(JsString::substring(&text, a, b).to_string_lossy())
    }

    /// Every capture group's text, with `None` for an unmatched group.
    fn groups(pattern: &str, flags: &str, subject: &str) -> Option<Vec<Option<String>>> {
        let p = prog(pattern, flags);
        let text = JsString::from_str(subject);
        let caps = exec(&p, &text, 0)?;
        Some(
            (0..=p.group_count)
                .map(|i| match (caps[i * 2], caps[i * 2 + 1]) {
                    (Some(a), Some(b)) => Some(JsString::substring(&text, a, b).to_string_lossy()),
                    _ => None,
                })
                .collect(),
        )
    }

    fn matches(pattern: &str, flags: &str, subject: &str) -> bool {
        first(pattern, flags, subject).is_some()
    }

    #[test]
    fn literals_and_concatenation() {
        assert_eq!(first("abc", "", "xxabcyy").as_deref(), Some("abc"));
        assert_eq!(first("abc", "", "xxabyy"), None);
        assert_eq!(first("", "", "abc").as_deref(), Some(""));
    }

    #[test]
    fn alternation_prefers_the_earlier_branch() {
        assert_eq!(first("a|ab", "", "ab").as_deref(), Some("a"));
        assert_eq!(first("ab|a", "", "ab").as_deref(), Some("ab"));
        assert_eq!(first("x|y|z", "", "qz").as_deref(), Some("z"));
    }

    #[test]
    fn quantifiers() {
        assert_eq!(first("a*", "", "aaab").as_deref(), Some("aaa"));
        assert_eq!(first("a+", "", "baaa").as_deref(), Some("aaa"));
        assert_eq!(first("ab?", "", "a").as_deref(), Some("a"));
        assert_eq!(first("a{2}", "", "aaa").as_deref(), Some("aa"));
        assert_eq!(first("a{2,}", "", "aaaa").as_deref(), Some("aaaa"));
        assert_eq!(first("a{2,3}", "", "aaaa").as_deref(), Some("aaa"));
        assert_eq!(first("a{4}", "", "aaa"), None);
        // Lazy quantifiers take as little as possible.
        assert_eq!(first("a+?", "", "aaa").as_deref(), Some("a"));
        assert_eq!(first("<.+?>", "", "<a><b>").as_deref(), Some("<a>"));
        assert_eq!(first("<.+>", "", "<a><b>").as_deref(), Some("<a><b>"));
    }

    #[test]
    fn an_empty_loop_body_terminates() {
        // `(a*)*` could iterate forever on an empty body; the matcher must stop.
        assert_eq!(first("(a*)*", "", "b").as_deref(), Some(""));
        assert_eq!(first("(?:)*", "", "x").as_deref(), Some(""));
        assert_eq!(first("(a|)*", "", "aa").as_deref(), Some("aa"));
    }

    #[test]
    fn character_classes() {
        assert_eq!(first("[abc]+", "", "xxabcxx").as_deref(), Some("abc"));
        assert_eq!(first("[a-z]+", "", "AAbcAA").as_deref(), Some("bc"));
        assert_eq!(first("[^a-z]+", "", "abXYab").as_deref(), Some("XY"));
        assert_eq!(first(r"\d+", "", "ab123cd").as_deref(), Some("123"));
        assert_eq!(first(r"\w+", "", " a_1 ").as_deref(), Some("a_1"));
        assert_eq!(first(r"\s+", "", "a  b").as_deref(), Some("  "));
        assert_eq!(first(r"[\d\-]+", "", "a1-2b").as_deref(), Some("1-2"));
        // A `-` at either end of a class is a literal.
        assert_eq!(first("[-a]+", "", "x-ax").as_deref(), Some("-a"));
        assert_eq!(first("[a-]+", "", "x-ax").as_deref(), Some("-a"));
        // `\b` inside a class is a backspace.
        assert!(matches(r"[\b]", "", "\u{8}"));
    }

    #[test]
    fn anchors_and_boundaries() {
        assert!(matches("^abc", "", "abc"));
        assert!(!matches("^abc", "", "xabc"));
        assert!(matches("abc$", "", "xabc"));
        assert!(!matches("abc$", "", "abcx"));
        // Multiline makes the anchors match at line breaks.
        assert!(!matches("^b", "", "a\nb"));
        assert!(matches("^b", "m", "a\nb"));
        assert!(matches("a$", "m", "a\nb"));
        assert_eq!(
            first(r"\bword\b", "", "a word here").as_deref(),
            Some("word")
        );
        assert_eq!(first(r"\bcat\b", "", "concatenate"), None);
        assert_eq!(first(r"\Bcat\B", "", "concatenate").as_deref(), Some("cat"));
    }

    #[test]
    fn dot_excludes_line_terminators_without_the_s_flag() {
        assert_eq!(first("a.b", "", "a\nb"), None);
        assert_eq!(first("a.b", "s", "a\nb").as_deref(), Some("a\nb"));
        assert_eq!(first("a.c", "", "abc").as_deref(), Some("abc"));
    }

    #[test]
    fn capture_groups() {
        assert_eq!(
            groups(r"(\d+)-(\d+)", "", "x12-34y"),
            Some(vec![
                Some("12-34".into()),
                Some("12".into()),
                Some("34".into())
            ])
        );
        // A group that did not participate is absent, not empty.
        assert_eq!(
            groups("(a)|(b)", "", "b"),
            Some(vec![Some("b".into()), None, Some("b".into())])
        );
        // Non-capturing groups do not take an index.
        assert_eq!(
            groups("(?:a)(b)", "", "ab"),
            Some(vec![Some("ab".into()), Some("b".into())])
        );
    }

    #[test]
    fn back_references() {
        assert_eq!(first(r"(a+)\1", "", "aaaa").as_deref(), Some("aaaa"));
        assert_eq!(first(r"(\w)\1", "", "abba").as_deref(), Some("bb"));
        assert_eq!(first(r"(a)\1", "", "ab"), None);
        // Case-insensitive back references fold.
        assert_eq!(first(r"(a)\1", "i", "aA").as_deref(), Some("aA"));
        // A reference to a group that did not participate matches empty.
        assert!(matches(r"(?:(a)|b)\1", "", "b"));
    }

    #[test]
    fn named_groups_and_references() {
        let p = prog(r"(?<year>\d{4})-(?<month>\d{2})", "");
        assert_eq!(p.group_count, 2);
        assert_eq!(
            p.group_names[1].as_ref().map(|s| s.to_string_lossy()),
            Some("year".to_string())
        );
        assert_eq!(
            groups(r"(?<y>\d{4})-(?<m>\d{2})", "", "2024-05"),
            Some(vec![
                Some("2024-05".into()),
                Some("2024".into()),
                Some("05".into())
            ])
        );
        assert_eq!(first(r"(?<c>\w)\k<c>", "", "abba").as_deref(), Some("bb"));
    }

    #[test]
    fn case_insensitive_matching() {
        assert!(matches("abc", "i", "ABC"));
        assert!(matches("[a-z]+", "i", "XYZ"));
        assert!(matches("ÄÖÜ", "i", "äöü"));
        assert!(!matches("abc", "", "ABC"));
    }

    #[test]
    fn lookahead() {
        assert_eq!(first(r"a(?=b)", "", "ab").as_deref(), Some("a"));
        assert_eq!(first(r"a(?=b)", "", "ac"), None);
        assert_eq!(first(r"a(?!b)", "", "ac").as_deref(), Some("a"));
        assert_eq!(first(r"a(?!b)", "", "ab"), None);
        // A lookahead consumes nothing.
        assert_eq!(first(r"(?=\d)\w+", "", "1ab").as_deref(), Some("1ab"));
    }

    #[test]
    fn lookbehind() {
        assert_eq!(first(r"(?<=a)b", "", "ab").as_deref(), Some("b"));
        assert_eq!(first(r"(?<=a)b", "", "cb"), None);
        assert_eq!(first(r"(?<!a)b", "", "cb").as_deref(), Some("b"));
        assert_eq!(first(r"(?<!a)b", "", "ab"), None);
        // A variable-length lookbehind.
        assert_eq!(first(r"(?<=\d+)x", "", "123x").as_deref(), Some("x"));
    }

    #[test]
    fn unicode_mode_matches_by_code_point() {
        // Without `u`, `.` matches one code unit, so half a surrogate pair.
        assert_eq!(
            first(".", "", "\u{1F600}").map(|s| s.chars().count()),
            Some(1)
        );
        assert_eq!(first(".", "u", "\u{1F600}").as_deref(), Some("\u{1F600}"));
        assert!(matches(r"\u{1F600}", "u", "\u{1F600}"));
        assert_eq!(first("^.$", "u", "\u{1F600}").as_deref(), Some("\u{1F600}"));
        assert_eq!(first("^.$", "", "\u{1F600}"), None);
    }

    #[test]
    #[cfg(feature = "unicode-properties")]
    fn unicode_property_escapes() {
        assert!(matches(r"\p{L}+", "u", "abc"));
        assert!(matches(r"\p{L}+", "u", "日本語"));
        assert!(!matches(r"^\p{L}+$", "u", "123"));
        assert!(matches(r"\p{Lu}", "u", "A"));
        assert!(!matches(r"^\p{Lu}$", "u", "a"));
        assert!(matches(r"\P{L}", "u", "1"));
        assert!(matches(r"\p{Nd}+", "u", "123"));
    }

    #[test]
    fn sticky_matches_only_at_the_start_position() {
        let p = prog("b", "y");
        let text = JsString::from_str("ab");
        assert!(
            exec(&p, &text, 0).is_none(),
            "sticky does not search forward"
        );
        assert!(exec(&p, &text, 1).is_some());
    }

    #[test]
    fn invalid_patterns_are_rejected() {
        for (pattern, flags) in [
            ("(", ""),
            (")", ""),
            ("[a", ""),
            ("a{2,1}", ""),
            ("*a", ""),
            (r"\1", "u"),
            ("(?<a>x)(?<a>y)", ""),
            (r"\k<missing>", ""),
            (r"\p{NoSuch}", "u"),
            ("a{1,99999}", ""),
        ] {
            let f = Flags::parse(&JsString::from_str(flags)).expect("valid flags");
            assert!(
                compile(&JsString::from_str(pattern), f).is_err(),
                "{pattern:?} should be rejected"
            );
        }
    }

    #[test]
    fn annex_b_accepts_what_unicode_mode_rejects() {
        // A lone `]` and an unknown escape are literals without `u`.
        assert!(matches("]", "", "]"));
        assert!(matches(r"\-", "", "-"));
        assert!(compile(
            &JsString::from_str("]"),
            Flags::parse(&JsString::from_str("u")).unwrap()
        )
        .is_err());
    }

    #[test]
    fn a_pathological_pattern_gives_up_rather_than_hanging() {
        // Classic catastrophic backtracking: the matcher must bound its work.
        let p = prog("(a+)+b", "");
        let text = JsString::from_str(&"a".repeat(40));
        // Either it fails quickly or it hits the step limit; both return None.
        assert!(exec(&p, &text, 0).is_none());
    }
}
