//! The regular expression pattern parser.
//!
//! Produces a [`Node`] tree, which [`super::compile`] turns into a program. The
//! grammar differs between Unicode mode (`u`/`v`) and Annex B mode, and the two
//! disagree about what is an error rather than a literal: `/]/ ` is a literal
//! bracket without `u` and a syntax error with it. Both are accepted here, with
//! `unicode` selecting which.

use super::charset::{CharSet, ClassEscape, MAX_CODE_POINT};
use crate::string::{JsStr, JsString};
use crate::sys::prelude::*;

/// A parsed pattern.
#[derive(Clone, Debug)]
pub enum Node {
    /// Matches the empty string.
    Empty,
    /// A single code point.
    Char(u32),
    /// A character class or class escape.
    Class(CharSet),
    /// `.`
    Any,
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: u32,
        /// `None` is unbounded.
        max: Option<u32>,
        greedy: bool,
    },
    /// A capturing or non-capturing group.
    Group {
        /// `None` for `(?:...)`.
        index: Option<usize>,
        node: Box<Node>,
    },
    /// A lookahead or lookbehind assertion.
    Look {
        node: Box<Node>,
        behind: bool,
        negative: bool,
    },
    /// `\1`
    BackRef(usize),
    /// `\k<name>`
    NamedBackRef(JsStr),
    /// `^`
    Bol,
    /// `$`
    Eol,
    /// `\b` and `\B`
    WordBoundary {
        negative: bool,
    },
}

pub struct ParsedPattern {
    pub root: Node,
    /// Number of capturing groups, excluding group zero.
    pub group_count: usize,
    /// Name of each capturing group, indexed from one.
    pub group_names: Vec<Option<JsStr>>,
}

pub struct Parser<'a> {
    units: Vec<u32>,
    pos: usize,
    unicode: bool,
    ignore_case: bool,
    /// True under the `v` flag, whose character classes are set expressions and
    /// may match whole strings.
    unicode_sets: bool,
    /// True while a character class is being parsed, which changes which
    /// escapes are legal.
    in_class: bool,
    group_count: usize,
    group_names: Vec<Option<JsStr>>,
    /// Names seen so far with the alternation scope each was declared in. Two
    /// groups may share a name only when they sit in different alternatives,
    /// which is what the scope number records.
    seen_names: Vec<(JsStr, u8)>,
    /// The current alternation scope; every `|` opens a new one.
    group_name_scope: u8,
    /// True when the pattern declares a named group anywhere, which is what
    /// makes the scope limit apply.
    has_named_groups: bool,
    /// Groups assigned an index so far, which is how a body being parsed picks
    /// up the same numbering the pre-scan counted.
    assigned: usize,
    _marker: core::marker::PhantomData<&'a ()>,
}

type PResult<T> = Result<T, String>;

impl<'a> Parser<'a> {
    pub fn new(pattern: &'a JsStr, unicode: bool, ignore_case: bool) -> Parser<'a> {
        Parser::new_with_sets(pattern, unicode, ignore_case, false)
    }

    /// Build a parser, saying whether the `v` flag's class-set grammar applies.
    pub fn new_with_sets(
        pattern: &'a JsStr,
        unicode: bool,
        ignore_case: bool,
        unicode_sets: bool,
    ) -> Parser<'a> {
        // Work in code points under `u`, and in code units otherwise, which is
        // what makes `/^.$/u` match an astral character but `/^.$/` not.
        let mut units = Vec::with_capacity(pattern.len());
        let mut i = 0;
        while i < pattern.len() {
            if unicode {
                let (cp, width) = pattern.code_point_at(i).expect("in range");
                units.push(cp);
                i += width;
            } else {
                units.push(pattern.unit(i) as u32);
                i += 1;
            }
        }
        Parser {
            units,
            pos: 0,
            unicode,
            ignore_case,
            group_count: 0,
            group_names: vec![None],
            seen_names: Vec::new(),
            unicode_sets,
            in_class: false,
            group_name_scope: 0,
            has_named_groups: false,
            assigned: 0,
            _marker: core::marker::PhantomData,
        }
    }

    pub fn parse(mut self) -> PResult<ParsedPattern> {
        // Group numbers are assigned left to right, so a forward reference like
        // `\1(a)` needs the count before the body is parsed.
        self.count_groups();
        let root = self.parse_alternation()?;
        if self.pos < self.units.len() {
            return Err("unmatched ')'".to_string());
        }
        Ok(ParsedPattern {
            root,
            group_count: self.group_count,
            group_names: self.group_names,
        })
    }

    /// Pre-scan for capturing groups and their names.
    fn count_groups(&mut self) {
        let mut i = 0;
        let mut in_class = false;
        while i < self.units.len() {
            let c = self.units[i];
            match c {
                c if c == '\\' as u32 => {
                    i += 2;
                    continue;
                }
                c if c == '[' as u32 => in_class = true,
                c if c == ']' as u32 => in_class = false,
                c if c == '(' as u32 && !in_class => {
                    // `(?` introduces a non-capturing form, except `(?<name>`.
                    let is_capturing = if self.units.get(i + 1) == Some(&('?' as u32)) {
                        matches!(self.units.get(i + 2), Some(&x) if x == '<' as u32)
                            && !matches!(
                                self.units.get(i + 3),
                                Some(&x) if x == '=' as u32 || x == '!' as u32
                            )
                    } else {
                        true
                    };
                    if is_capturing {
                        self.group_count += 1;
                        let name = if self.units.get(i + 1) == Some(&('?' as u32)) {
                            self.read_group_name_at(i + 3)
                        } else {
                            None
                        };
                        if name.is_some() {
                            self.has_named_groups = true;
                        }
                        self.group_names.push(name);
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }

    fn read_group_name_at(&self, mut i: usize) -> Option<JsStr> {
        let mut name = String::new();
        while i < self.units.len() && self.units[i] != '>' as u32 {
            let mut c = self.units[i];
            if (0xD800..0xDC00).contains(&c) {
                if let Some(&low) = self.units.get(i + 1) {
                    if (0xDC00..0xE000).contains(&low) {
                        i += 1;
                        c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
                    }
                }
            }
            name.push(char::from_u32(c)?);
            i += 1;
        }
        Some(JsString::from_str(&name))
    }

    // ---- scanning helpers --------------------------------------------------

    fn peek(&self) -> Option<u32> {
        self.units.get(self.pos).copied()
    }

    fn peek_at(&self, n: usize) -> Option<u32> {
        self.units.get(self.pos + n).copied()
    }

    fn bump(&mut self) -> Option<u32> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c as u32) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    // ---- grammar -----------------------------------------------------------

    fn parse_alternation(&mut self) -> PResult<Node> {
        let mut branches = vec![self.parse_concat()?];
        while self.eat('|') {
            // Each alternative is its own naming scope, and there is a ceiling
            // on how many of them a pattern with named groups may have.
            if self.has_named_groups && self.group_name_scope == u8::MAX {
                return Err("too many named groups".to_string());
            }
            self.group_name_scope = self.group_name_scope.saturating_add(1);
            branches.push(self.parse_concat()?);
        }
        Ok(if branches.len() == 1 {
            branches.pop().expect("one branch")
        } else {
            Node::Alt(branches)
        })
    }

    fn parse_concat(&mut self) -> PResult<Node> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' as u32 || c == ')' as u32 {
                break;
            }
            items.push(self.parse_term()?);
        }
        Ok(match items.len() {
            0 => Node::Empty,
            1 => items.pop().expect("one item"),
            _ => Node::Concat(items),
        })
    }

    /// An atom plus any quantifier applied to it.
    fn parse_term(&mut self) -> PResult<Node> {
        let atom = self.parse_atom()?;

        // An assertion cannot be quantified in Unicode mode; Annex B allows it
        // for lookaheads only.
        let quantifiable = !matches!(atom, Node::Bol | Node::Eol | Node::WordBoundary { .. });

        let Some(c) = self.peek() else {
            return Ok(atom);
        };
        let (min, max) = match c {
            c if c == '*' as u32 => {
                self.pos += 1;
                (0, None)
            }
            c if c == '+' as u32 => {
                self.pos += 1;
                (1, None)
            }
            c if c == '?' as u32 => {
                self.pos += 1;
                (0, Some(1))
            }
            c if c == '{' as u32 => match self.try_parse_braces()? {
                Some(r) => r,
                None => return Ok(atom),
            },
            _ => return Ok(atom),
        };

        if !quantifiable {
            return Err("nothing to repeat".to_string());
        }
        if let Some(max) = max {
            if min > max {
                return Err("numbers out of order in the quantifier".to_string());
            }
        }

        let greedy = !self.eat('?');
        Ok(Node::Repeat {
            node: Box::new(atom),
            min,
            max,
            greedy,
        })
    }

    /// `{n}`, `{n,}` or `{n,m}`. Returns `None` when the brace is a literal,
    /// which Annex B permits.
    fn try_parse_braces(&mut self) -> PResult<Option<(u32, Option<u32>)>> {
        let start = self.pos;
        self.pos += 1; // `{`
        let Some(min) = self.parse_decimal() else {
            self.pos = start;
            if self.unicode {
                return Err("incomplete quantifier".to_string());
            }
            return Ok(None);
        };
        let max = if self.eat(',') {
            if self.peek() == Some('}' as u32) {
                None
            } else {
                match self.parse_decimal() {
                    Some(m) => Some(m),
                    None => {
                        self.pos = start;
                        if self.unicode {
                            return Err("incomplete quantifier".to_string());
                        }
                        return Ok(None);
                    }
                }
            }
        } else {
            Some(min)
        };
        if !self.eat('}') {
            self.pos = start;
            if self.unicode {
                return Err("incomplete quantifier".to_string());
            }
            return Ok(None);
        }
        Ok(Some((min, max)))
    }

    fn parse_decimal(&mut self) -> Option<u32> {
        let start = self.pos;
        let mut v: u64 = 0;
        while let Some(c) = self.peek() {
            let Some(d) = char::from_u32(c).and_then(|c| c.to_digit(10)) else {
                break;
            };
            v = (v * 10 + d as u64).min(u32::MAX as u64);
            self.pos += 1;
        }
        if self.pos == start {
            return None;
        }
        Some(v as u32)
    }

    fn parse_atom(&mut self) -> PResult<Node> {
        let Some(c) = self.bump() else {
            return Ok(Node::Empty);
        };
        match c {
            c if c == '^' as u32 => Ok(Node::Bol),
            c if c == '$' as u32 => Ok(Node::Eol),
            c if c == '.' as u32 => Ok(Node::Any),
            c if c == '(' as u32 => self.parse_group(),
            c if c == '[' as u32 => {
                if self.unicode_sets {
                    return self.parse_class_set();
                }
                let set = self.parse_class()?;
                Ok(Node::Class(set))
            }
            c if c == '\\' as u32 => self.parse_escape(),
            c if c == ')' as u32 => {
                self.pos -= 1;
                Err("unmatched ')'".to_string())
            }
            c if c == ']' as u32 || c == '}' as u32 => {
                // A literal in Annex B mode, an error under `u`.
                if self.unicode {
                    Err("lone quantifier bracket".to_string())
                } else {
                    Ok(Node::Char(c))
                }
            }
            c if c == '*' as u32 || c == '+' as u32 || c == '?' as u32 => {
                Err("nothing to repeat".to_string())
            }
            c => Ok(Node::Char(c)),
        }
    }

    fn parse_group(&mut self) -> PResult<Node> {
        // `(?...` forms.
        if self.peek() == Some('?' as u32) {
            self.pos += 1;
            match self.peek() {
                Some(c) if c == ':' as u32 => {
                    self.pos += 1;
                    let node = self.parse_alternation()?;
                    self.expect_close()?;
                    return Ok(Node::Group {
                        index: None,
                        node: Box::new(node),
                    });
                }
                Some(c) if c == '=' as u32 || c == '!' as u32 => {
                    let negative = c == '!' as u32;
                    self.pos += 1;
                    let node = self.parse_alternation()?;
                    self.expect_close()?;
                    return Ok(Node::Look {
                        node: Box::new(node),
                        behind: false,
                        negative,
                    });
                }
                Some(c) if c == '<' as u32 => {
                    // Either a lookbehind or a named group.
                    match self.peek_at(1) {
                        Some(x) if x == '=' as u32 || x == '!' as u32 => {
                            let negative = x == '!' as u32;
                            self.pos += 2;
                            let node = self.parse_alternation()?;
                            self.expect_close()?;
                            return Ok(Node::Look {
                                node: Box::new(node),
                                behind: true,
                                negative,
                            });
                        }
                        _ => {
                            self.pos += 1;
                            let name = self.parse_group_name()?;
                            let scope = self.group_name_scope;
                            if self
                                .seen_names
                                .iter()
                                .any(|(n, s)| *s == scope && n.equals(&name))
                            {
                                return Err("duplicate group name".to_string());
                            }
                            self.seen_names.push((name, scope));
                            let index = self.next_group_index();
                            let node = self.parse_alternation()?;
                            self.expect_close()?;
                            return Ok(Node::Group {
                                index: Some(index),
                                node: Box::new(node),
                            });
                        }
                    }
                }
                _ => return Err("invalid group".to_string()),
            }
        }

        let index = self.next_group_index();
        let node = self.parse_alternation()?;
        self.expect_close()?;
        Ok(Node::Group {
            index: Some(index),
            node: Box::new(node),
        })
    }

    /// Group indices are assigned in source order, which the pre-scan already
    /// counted; this hands them out as the body is parsed.
    fn next_group_index(&mut self) -> usize {
        self.assigned += 1;
        self.assigned
    }

    fn expect_close(&mut self) -> PResult<()> {
        if !self.eat(')') {
            return Err("unterminated group".to_string());
        }
        Ok(())
    }

    fn parse_group_name(&mut self) -> PResult<JsStr> {
        let mut name = String::new();
        loop {
            let Some(mut c) = self.bump() else {
                return Err("unterminated group name".to_string());
            };
            if c == '>' as u32 {
                break;
            }
            // Without the `u` flag the pattern is scanned as code units, so an
            // astral character arrives as a surrogate pair.
            if (0xD800..0xDC00).contains(&c) {
                if let Some(low) = self.peek() {
                    if (0xDC00..0xE000).contains(&low) {
                        self.pos += 1;
                        c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
                    }
                }
            }
            let Some(ch) = char::from_u32(c) else {
                return Err("invalid character in a group name".to_string());
            };
            let ok = if name.is_empty() {
                crate::unicode::is_id_start(c)
            } else {
                crate::unicode::is_id_continue(c)
            };
            if !ok {
                return Err("invalid character in a group name".to_string());
            }
            name.push(ch);
        }
        if name.is_empty() {
            return Err("empty group name".to_string());
        }
        Ok(JsString::from_str(&name))
    }

    fn parse_escape(&mut self) -> PResult<Node> {
        let Some(c) = self.bump() else {
            return Err("trailing backslash".to_string());
        };
        match c {
            c if c == 'b' as u32 => Ok(Node::WordBoundary { negative: false }),
            c if c == 'B' as u32 => Ok(Node::WordBoundary { negative: true }),
            c if c == 'k' as u32 => {
                if !self.eat('<') {
                    if self.unicode {
                        return Err("invalid named reference".to_string());
                    }
                    return Ok(Node::Char('k' as u32));
                }
                let name = self.parse_group_name()?;
                Ok(Node::NamedBackRef(name))
            }
            // A digit other than zero begins a back reference.
            c if (b'1' as u32..=b'9' as u32).contains(&c) => {
                self.pos -= 1;
                let n = self.parse_decimal().unwrap_or(0) as usize;
                if n <= self.group_count {
                    Ok(Node::BackRef(n))
                } else if self.unicode {
                    Err("invalid back reference".to_string())
                } else {
                    // Annex B: an out-of-range reference is a legacy octal
                    // escape instead.
                    Ok(Node::Char(n as u32 & 0xFF))
                }
            }
            _ => {
                self.pos -= 1;
                match self.parse_class_escape()? {
                    ClassAtom::Char(c) => Ok(Node::Char(c)),
                    ClassAtom::Set(s) => Ok(Node::Class(s)),
                }
            }
        }
    }

    /// A character class `[...]`.
    fn parse_class(&mut self) -> PResult<CharSet> {
        let negated = self.eat('^');
        let was_in_class = self.in_class;
        self.in_class = true;
        let built = self.parse_class_body();
        self.in_class = was_in_class;
        let mut set = built?;
        if self.ignore_case {
            set = set.close_over_case(self.unicode);
        }
        Ok(if negated { set.negate() } else { set })
    }

    fn parse_class_body(&mut self) -> PResult<CharSet> {
        let mut set = CharSet::new();
        loop {
            let Some(c) = self.peek() else {
                return Err("unterminated character class".to_string());
            };
            if c == ']' as u32 {
                self.pos += 1;
                break;
            }

            let first = self.parse_class_atom()?;

            // A range, unless the `-` is the last character.
            if self.peek() == Some('-' as u32) && self.peek_at(1) != Some(']' as u32) {
                self.pos += 1;
                let second = self.parse_class_atom()?;
                match (first, second) {
                    (ClassAtom::Char(a), ClassAtom::Char(b)) => {
                        if a > b {
                            return Err("range out of order in a character class".to_string());
                        }
                        set.add(a, b);
                    }
                    (a, b) => {
                        // `[\d-x]` is not a range; Annex B treats the `-` as a
                        // literal, Unicode mode rejects it.
                        if self.unicode {
                            return Err("invalid character class range".to_string());
                        }
                        add_atom(&mut set, a);
                        set.add('-' as u32, '-' as u32);
                        add_atom(&mut set, b);
                    }
                }
            } else {
                add_atom(&mut set, first);
            }
        }
        Ok(set)
    }

    fn parse_class_atom(&mut self) -> PResult<ClassAtom> {
        let Some(c) = self.bump() else {
            return Err("unterminated character class".to_string());
        };
        if c != '\\' as u32 {
            return Ok(ClassAtom::Char(c));
        }
        // `\b` is a backspace inside a class, not a word boundary.
        if self.peek() == Some('b' as u32) {
            self.pos += 1;
            return Ok(ClassAtom::Char(0x08));
        }
        self.parse_class_escape()
    }

    /// The escapes valid both inside and outside a character class.
    fn parse_class_escape(&mut self) -> PResult<ClassAtom> {
        let Some(c) = self.bump() else {
            return Err("trailing backslash".to_string());
        };
        let ch = char::from_u32(c).unwrap_or('\0');
        Ok(match ch {
            'd' => ClassAtom::Set(CharSet::escape(ClassEscape::Digit, self.unicode)),
            'D' => ClassAtom::Set(CharSet::escape(ClassEscape::NotDigit, self.unicode)),
            'w' => ClassAtom::Set(CharSet::escape(ClassEscape::Word, self.unicode)),
            'W' => ClassAtom::Set(CharSet::escape(ClassEscape::NotWord, self.unicode)),
            's' => ClassAtom::Set(CharSet::escape(ClassEscape::Space, self.unicode)),
            'S' => ClassAtom::Set(CharSet::escape(ClassEscape::NotSpace, self.unicode)),
            'p' | 'P' => {
                let negated = ch == 'P';
                if !self.unicode {
                    // Without `u` these are just the letters.
                    return Ok(ClassAtom::Char(c));
                }
                let (name, value) = self.parse_property()?;
                let set = super::charset::unicode_property(&name, value.as_deref())
                    .ok_or_else(|| format!("unknown Unicode property '{name}'"))?;
                ClassAtom::Set(if negated { set.negate() } else { set })
            }
            'n' => ClassAtom::Char(0x0A),
            'r' => ClassAtom::Char(0x0D),
            't' => ClassAtom::Char(0x09),
            'f' => ClassAtom::Char(0x0C),
            'v' => ClassAtom::Char(0x0B),
            '0' => {
                // `\0` is NUL unless a digit follows, which makes it a legacy
                // octal escape.
                if matches!(self.peek(), Some(d) if (b'0' as u32..=b'7' as u32).contains(&d))
                    && !self.unicode
                {
                    self.pos -= 1;
                    ClassAtom::Char(self.parse_octal())
                } else {
                    ClassAtom::Char(0)
                }
            }
            'x' => {
                let mut v = 0u32;
                for _ in 0..2 {
                    let Some(d) = self
                        .peek()
                        .and_then(char::from_u32)
                        .and_then(|c| c.to_digit(16))
                    else {
                        // An incomplete escape is the letter itself in Annex B.
                        if self.unicode {
                            return Err("invalid hexadecimal escape".to_string());
                        }
                        return Ok(ClassAtom::Char('x' as u32));
                    };
                    v = v * 16 + d;
                    self.pos += 1;
                }
                ClassAtom::Char(v)
            }
            'u' => ClassAtom::Char(self.parse_unicode_escape()?),
            'c' => {
                // `\cX` is a control character.
                match self.peek().and_then(char::from_u32) {
                    Some(letter) if letter.is_ascii_alphabetic() => {
                        self.pos += 1;
                        ClassAtom::Char((letter as u32) % 32)
                    }
                    // Not a control escape; the backslash is literal in Annex
                    // B, and the `c` goes back to be matched on its own.
                    _ => {
                        if self.unicode {
                            return Err("invalid control escape".to_string());
                        }
                        self.pos -= 1;
                        ClassAtom::Char('\\' as u32)
                    }
                }
            }
            '1'..='7' if !self.unicode => {
                self.pos -= 1;
                ClassAtom::Char(self.parse_octal())
            }
            _ => {
                // An identity escape. Unicode mode allows only the syntax
                // characters, plus `-` inside a class and the whole reserved
                // punctuator set inside a `v`-mode class.
                if self.unicode {
                    let allowed = is_syntax_character(ch)
                        || ch == '/'
                        || (self.in_class && ch == '-')
                        || (self.unicode_sets && self.in_class && is_class_set_punctuator(ch));
                    if !allowed {
                        return Err(format!("invalid escape '\\{ch}'"));
                    }
                }
                ClassAtom::Char(c)
            }
        })
    }

    /// A `v`-mode character class, which is a set expression whose members may
    /// be whole strings.
    fn parse_class_set(&mut self) -> PResult<Node> {
        let negated = self.eat('^');
        let mut set = CharSet::new();
        let mut strings: Vec<Vec<u32>> = Vec::new();
        let was_in_class = self.in_class;
        self.in_class = true;

        loop {
            let Some(c) = self.peek() else {
                self.in_class = was_in_class;
                return Err("unterminated character class".to_string());
            };
            if c == ']' as u32 {
                self.pos += 1;
                break;
            }
            // `\q{a|bc}` contributes whole strings rather than characters.
            if c == '\\' as u32 && self.peek_at(1) == Some('q' as u32) {
                self.pos += 2;
                if !self.eat('{') {
                    self.in_class = was_in_class;
                    return Err("expected '{' after \\q".to_string());
                }
                match self.parse_string_disjunction() {
                    Ok(list) => strings.extend(list),
                    Err(e) => {
                        self.in_class = was_in_class;
                        return Err(e);
                    }
                }
                continue;
            }
            // A nested class is unioned in.
            if c == '[' as u32 {
                self.pos += 1;
                match self.parse_class_set()? {
                    Node::Class(inner) => set.union(&inner),
                    Node::Alt(branches) => {
                        for b in branches {
                            match b {
                                Node::Class(inner) => set.union(&inner),
                                Node::Concat(items) => {
                                    strings.push(chars_of(&items));
                                }
                                Node::Char(ch) => set.add(ch, ch),
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
                continue;
            }

            let atom_start = self.pos;
            let first = match self.parse_class_atom() {
                Ok(a) => a,
                Err(e) => {
                    self.in_class = was_in_class;
                    return Err(e);
                }
            };
            let escaped = self.units.get(atom_start) == Some(&('\\' as u32));
            if self.peek() == Some('-' as u32) && self.peek_at(1) != Some(']' as u32) {
                self.pos += 1;
                let second = self.parse_class_atom()?;
                match (first, second) {
                    (ClassAtom::Char(a), ClassAtom::Char(b)) => {
                        if a > b {
                            self.in_class = was_in_class;
                            return Err("range out of order in a character class".to_string());
                        }
                        set.add(a, b);
                    }
                    _ => {
                        self.in_class = was_in_class;
                        return Err("invalid character class range".to_string());
                    }
                }
            } else {
                // A bare trailing `-` is a set operator under `v`, not a
                // literal; an escaped one is the character itself.
                if !escaped
                    && matches!(first, ClassAtom::Char(c) if c == '-' as u32)
                    && self.peek() == Some(']' as u32)
                {
                    self.in_class = was_in_class;
                    return Err("invalid character in class in regular expression".to_string());
                }
                add_atom(&mut set, first);
            }
        }
        self.in_class = was_in_class;

        if negated {
            if !strings.is_empty() {
                return Err("a negated class may not contain strings".to_string());
            }
            return Ok(Node::Class(set.negate()));
        }
        if strings.is_empty() {
            return Ok(Node::Class(set));
        }
        // Longer alternatives are tried first, which is what makes
        // `[\q{abc|ab}]` prefer the longer match.
        strings.sort_by_key(|s| core::cmp::Reverse(s.len()));
        let mut branches: Vec<Node> = strings
            .into_iter()
            .map(|s| match s.len() {
                0 => Node::Empty,
                1 => Node::Char(s[0]),
                _ => Node::Concat(s.into_iter().map(Node::Char).collect()),
            })
            .collect();
        if !set.is_empty() {
            branches.push(Node::Class(set));
        }
        Ok(Node::Alt(branches))
    }

    /// The `a|bc|` body of a `\q{...}`.
    fn parse_string_disjunction(&mut self) -> PResult<Vec<Vec<u32>>> {
        let mut out = vec![Vec::new()];
        loop {
            let Some(c) = self.peek() else {
                return Err("unterminated \\q".to_string());
            };
            if c == '}' as u32 {
                self.pos += 1;
                return Ok(out);
            }
            if c == '|' as u32 {
                self.pos += 1;
                out.push(Vec::new());
                continue;
            }
            let atom = self.parse_class_atom()?;
            match atom {
                ClassAtom::Char(ch) => out.last_mut().expect("one branch").push(ch),
                ClassAtom::Set(_) => return Err("a class escape is not allowed in \\q".to_string()),
            }
        }
    }

    fn parse_octal(&mut self) -> u32 {
        let mut v = 0u32;
        for _ in 0..3 {
            let Some(d) = self
                .peek()
                .and_then(char::from_u32)
                .and_then(|c| c.to_digit(8))
            else {
                break;
            };
            if v * 8 + d > 0xFF {
                break;
            }
            v = v * 8 + d;
            self.pos += 1;
        }
        v
    }

    fn parse_unicode_escape(&mut self) -> PResult<u32> {
        // `\u{...}` is only available in Unicode mode.
        if self.unicode && self.peek() == Some('{' as u32) {
            self.pos += 1;
            let mut v = 0u32;
            let start = self.pos;
            while let Some(c) = self.peek() {
                if c == '}' as u32 {
                    break;
                }
                let Some(d) = char::from_u32(c).and_then(|c| c.to_digit(16)) else {
                    return Err("invalid unicode escape".to_string());
                };
                v = v * 16 + d;
                if v > MAX_CODE_POINT {
                    return Err("unicode escape out of range".to_string());
                }
                self.pos += 1;
            }
            if self.pos == start || !self.eat('}') {
                return Err("invalid unicode escape".to_string());
            }
            return Ok(v);
        }

        let mut v = 0u32;
        for _ in 0..4 {
            let Some(d) = self
                .peek()
                .and_then(char::from_u32)
                .and_then(|c| c.to_digit(16))
            else {
                if self.unicode {
                    return Err("invalid unicode escape".to_string());
                }
                return Ok('u' as u32);
            };
            v = v * 16 + d;
            self.pos += 1;
        }

        // In Unicode mode a leading surrogate followed by `\uDCxx` combines.
        if self.unicode && (0xD800..0xDC00).contains(&v) {
            let save = self.pos;
            if self.eat('\\') && self.eat('u') {
                let mut low = 0u32;
                let mut ok = true;
                for _ in 0..4 {
                    match self
                        .peek()
                        .and_then(char::from_u32)
                        .and_then(|c| c.to_digit(16))
                    {
                        Some(d) => {
                            low = low * 16 + d;
                            self.pos += 1;
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && (0xDC00..0xE000).contains(&low) {
                    return Ok(0x10000 + ((v - 0xD800) << 10) + (low - 0xDC00));
                }
            }
            self.pos = save;
        }
        Ok(v)
    }

    /// The body of `\p{...}`.
    fn parse_property(&mut self) -> PResult<(String, Option<String>)> {
        if !self.eat('{') {
            return Err("expected '{' after \\p".to_string());
        }
        let mut name = String::new();
        let mut value: Option<String> = None;
        loop {
            let Some(c) = self.bump() else {
                return Err("unterminated Unicode property".to_string());
            };
            if c == '}' as u32 {
                break;
            }
            let ch = char::from_u32(c).ok_or("invalid Unicode property")?;
            if ch == '=' && value.is_none() {
                value = Some(String::new());
                continue;
            }
            match &mut value {
                Some(v) => v.push(ch),
                None => name.push(ch),
            }
        }
        Ok((name, value))
    }
}

/// Either a single character or a set, which is what a class element parses to.
enum ClassAtom {
    Char(u32),
    Set(CharSet),
}

fn add_atom(set: &mut CharSet, atom: ClassAtom) {
    match atom {
        ClassAtom::Char(c) => set.add(c, c),
        ClassAtom::Set(s) => set.union(&s),
    }
}

/// The punctuators `v` mode reserves for set operations, which must be escaped
/// inside a class and may not be escaped outside one.
fn is_class_set_punctuator(c: char) -> bool {
    matches!(
        c,
        '&' | '-' | '!' | '#' | '%' | ',' | ':' | ';' | '<' | '=' | '>' | '@' | '`' | '~'
    )
}

/// The code points of a concatenation of single characters.
fn chars_of(items: &[Node]) -> Vec<u32> {
    items
        .iter()
        .filter_map(|n| match n {
            Node::Char(c) => Some(*c),
            _ => None,
        })
        .collect()
}

/// The characters `\` may always escape, in every mode.
fn is_syntax_character(c: char) -> bool {
    matches!(
        c,
        '^' | '$' | '\\' | '.' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|'
    )
}
