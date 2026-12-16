//! The tokenizer.
//!
//! Three things make JavaScript's lexical grammar context-dependent, and all
//! three are handled by letting the parser drive:
//!
//! * `/` starts either a division or a regular expression, decided by what the
//!   parser expects next, so [`Lexer::next`] takes a [`Regexp`] hint.
//! * A `}` closes either a block or a template substitution, so the parser calls
//!   [`Lexer::rescan_template`] when it knows a template is open.
//! * Automatic semicolon insertion needs to know whether a line terminator
//!   preceded a token, which every token records in
//!   [`Token::newline_before`].

use crate::num::bigint::BigInt;
use crate::num::dtoa::{scan_number, NumberSyntax};
use crate::string::{JsStr, JsString, StringBuilder};
use crate::sys::prelude::*;
use crate::sys::{HashMap, Lock, Ptr};
use crate::unicode::{is_id_continue, is_id_start, is_line_terminator, is_white_space};

/// Punctuator tokens, including every compound assignment operator.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Punct {
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Dot,
    /// `...`
    Ellipsis,
    Semi,
    Comma,
    Lt,
    Gt,
    Le,
    Ge,
    /// `==`
    EqEq,
    /// `!=`
    Ne,
    /// `===`
    EqEqEq,
    /// `!==`
    NeEqEq,
    Plus,
    Minus,
    Star,
    Percent,
    /// `**`
    StarStar,
    /// `++`
    PlusPlus,
    /// `--`
    MinusMinus,
    /// `<<`
    Shl,
    /// `>>`
    Shr,
    /// `>>>`
    UShr,
    Amp,
    Pipe,
    Caret,
    Bang,
    Tilde,
    /// `&&`
    AmpAmp,
    /// `||`
    PipePipe,
    /// `??`
    QuestionQuestion,
    Question,
    /// `?.`
    QuestionDot,
    Colon,
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    PercentEq,
    StarStarEq,
    ShlEq,
    ShrEq,
    UShrEq,
    AmpEq,
    PipeEq,
    CaretEq,
    AmpAmpEq,
    PipePipeEq,
    QuestionQuestionEq,
    Slash,
    SlashEq,
    /// `=>`
    Arrow,
}

impl Punct {
    /// The source text of the punctuator, for error messages.
    pub fn as_str(self) -> &'static str {
        use Punct::*;
        match self {
            LBrace => "{",
            RBrace => "}",
            LParen => "(",
            RParen => ")",
            LBracket => "[",
            RBracket => "]",
            Dot => ".",
            Ellipsis => "...",
            Semi => ";",
            Comma => ",",
            Lt => "<",
            Gt => ">",
            Le => "<=",
            Ge => ">=",
            EqEq => "==",
            Ne => "!=",
            EqEqEq => "===",
            NeEqEq => "!==",
            Plus => "+",
            Minus => "-",
            Star => "*",
            Percent => "%",
            StarStar => "**",
            PlusPlus => "++",
            MinusMinus => "--",
            Shl => "<<",
            Shr => ">>",
            UShr => ">>>",
            Amp => "&",
            Pipe => "|",
            Caret => "^",
            Bang => "!",
            Tilde => "~",
            AmpAmp => "&&",
            PipePipe => "||",
            QuestionQuestion => "??",
            Question => "?",
            QuestionDot => "?.",
            Colon => ":",
            Eq => "=",
            PlusEq => "+=",
            MinusEq => "-=",
            StarEq => "*=",
            PercentEq => "%=",
            StarStarEq => "**=",
            ShlEq => "<<=",
            ShrEq => ">>=",
            UShrEq => ">>>=",
            AmpEq => "&=",
            PipeEq => "|=",
            CaretEq => "^=",
            AmpAmpEq => "&&=",
            PipePipeEq => "||=",
            QuestionQuestionEq => "??=",
            Slash => "/",
            SlashEq => "/=",
            Arrow => "=>",
        }
    }
}

/// The three template token shapes, distinguished by which delimiters they sit
/// between.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TemplatePart {
    /// `` `...` `` -- a template with no substitutions.
    NoSubstitution,
    /// `` `...${ `` -- runs up to the first substitution.
    Head,
    /// `}...${` -- between two substitutions.
    Middle,
    /// `` }...` `` -- after the last substitution.
    Tail,
}

#[derive(Clone, Debug)]
pub enum TokenKind {
    Eof,
    /// An identifier, or a word that the parser may treat as a keyword. The
    /// lexer does not classify keywords itself because almost all of them are
    /// contextual.
    Ident {
        name: JsStr,
        /// True when the source spelled any character with `\u`. An escaped
        /// keyword is never a keyword, so the parser has to know.
        escaped: bool,
    },
    /// `#name` inside a class body.
    PrivateName(JsStr),
    Number(f64),
    BigInt(BigInt),
    String(JsStr),
    Template {
        part: TemplatePart,
        /// `None` when the template contains an escape that is invalid in a
        /// plain template. Only a *tagged* template may use such a part, where
        /// the cooked value is `undefined`.
        cooked: Option<JsStr>,
        /// The uninterpreted text, which tagged templates expose as `.raw`.
        raw: JsStr,
    },
    Regexp {
        pattern: JsStr,
        flags: JsStr,
    },
    Punct(Punct),
}

#[derive(Clone, Debug)]
pub struct Token {
    pub kind: TokenKind,
    /// Byte offset of the first character.
    pub start: usize,
    /// Byte offset one past the last character.
    pub end: usize,
    /// 1-based line of `start`.
    pub line: u32,
    /// True when a line terminator appeared between the previous token and this
    /// one, which is what drives automatic semicolon insertion.
    pub newline_before: bool,
}

impl Token {
    pub fn is_punct(&self, p: Punct) -> bool {
        matches!(self.kind, TokenKind::Punct(x) if x == p)
    }

    pub fn is_eof(&self) -> bool {
        matches!(self.kind, TokenKind::Eof)
    }

    /// The identifier text, for a token that is one.
    pub fn ident(&self) -> Option<&JsStr> {
        match &self.kind {
            TokenKind::Ident { name, .. } => Some(name),
            _ => None,
        }
    }
}

/// Whether a `/` at the current position should start a regular expression.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Regexp {
    /// The parser expects an operand, so `/` begins a literal.
    Allowed,
    /// The parser expects an operator, so `/` is division.
    Disallowed,
}

/// A syntax error, with enough position information to report it the way
/// upstream does.
#[derive(Clone, Debug, PartialEq)]
pub struct SyntaxError {
    pub message: String,
    pub line: u32,
    pub column: u32,
    pub offset: usize,
    /// Set when the source nests more deeply than the host stack can walk.
    /// Reported as a `RangeError` rather than a `SyntaxError`, since nothing
    /// is wrong with the syntax: there is simply too much of it.
    pub over_stack: bool,
}

pub type LexResult<T> = Result<T, SyntaxError>;

pub struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    line: u32,
    /// Byte offset of the current line's first character, for column numbers.
    line_start: usize,
    /// Set while scanning past a line terminator, consumed by the next token.
    pending_newline: bool,
    /// Interner, so identical identifiers share one allocation and compare by
    /// pointer.
    intern: Interner,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str, intern: Interner) -> Lexer<'a> {
        Lexer {
            src,
            pos: 0,
            line: 1,
            line_start: 0,
            pending_newline: false,
            intern,
        }
    }

    /// The source text being scanned.
    #[inline]
    pub fn source(&self) -> &'a str {
        self.src
    }

    /// The interner this lexer shares with its parser.
    #[inline]
    pub fn interner(&self) -> Interner {
        self.intern.clone()
    }

    /// Byte offset of the next character to be scanned.
    #[inline]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Reposition the scanner. Used by the parser to re-read a region, e.g. when
    /// an arrow function's parameter list has to be re-parsed as a pattern.
    pub fn seek(&mut self, pos: usize, line: u32) {
        self.pos = pos;
        self.line = line;
    }

    #[inline]
    pub fn line(&self) -> u32 {
        self.line
    }

    fn error<T>(&self, message: impl Into<String>) -> LexResult<T> {
        Err(SyntaxError {
            message: message.into(),
            line: self.line,
            column: (self.pos - self.line_start) as u32 + 1,
            offset: self.pos,
            over_stack: false,
        })
    }

    #[inline]
    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<char> {
        self.src[self.pos..].chars().nth(offset)
    }

    #[inline]
    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        Some(c)
    }

    /// Consume `c` if it is next.
    #[inline]
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.pos += c.len_utf8();
            true
        } else {
            false
        }
    }

    fn newline(&mut self) {
        self.line += 1;
        self.line_start = self.pos;
        self.pending_newline = true;
    }

    /// Skip whitespace, line terminators and comments.
    fn skip_trivia(&mut self) -> LexResult<()> {
        loop {
            let Some(c) = self.peek() else { return Ok(()) };
            let cp = c as u32;

            if is_line_terminator(cp) {
                self.pos += c.len_utf8();
                // CRLF counts as one line terminator.
                if c == '\r' && self.peek() == Some('\n') {
                    self.pos += 1;
                }
                self.newline();
                continue;
            }
            if is_white_space(cp) {
                self.pos += c.len_utf8();
                continue;
            }
            if c == '/' {
                match self.peek_at(1) {
                    Some('/') => {
                        self.pos += 2;
                        while let Some(c) = self.peek() {
                            if is_line_terminator(c as u32) {
                                break;
                            }
                            self.pos += c.len_utf8();
                        }
                        continue;
                    }
                    Some('*') => {
                        self.pos += 2;
                        loop {
                            let Some(c) = self.bump() else {
                                return self.error("unterminated comment");
                            };
                            if is_line_terminator(c as u32) {
                                if c == '\r' && self.peek() == Some('\n') {
                                    self.pos += 1;
                                }
                                self.newline();
                            } else if c == '*' && self.peek() == Some('/') {
                                self.pos += 1;
                                break;
                            }
                        }
                        continue;
                    }
                    _ => return Ok(()),
                }
            }
            // `#!` is a comment only when it is the very first thing in the
            // source. Leading whitespace or a newline disqualifies it.
            if self.pos == 0 && c == '#' && self.peek_at(1) == Some('!') {
                while let Some(c) = self.peek() {
                    if is_line_terminator(c as u32) {
                        break;
                    }
                    self.pos += c.len_utf8();
                }
                continue;
            }
            return Ok(());
        }
    }

    /// Scan the next token.
    pub fn next(&mut self, regexp: Regexp) -> LexResult<Token> {
        self.pending_newline = false;
        self.skip_trivia()?;
        let newline_before = self.pending_newline;
        let start = self.pos;
        let line = self.line;

        // A token that spans several lines -- a template, a string with a line
        // continuation -- reports its *start* when scanning it fails, which is
        // the position a reader needs, not wherever the scan gave up.
        let kind = self.scan_kind(regexp).map_err(|mut e| {
            e.line = line;
            e.offset = start;
            e
        })?;

        Ok(Token {
            kind,
            start,
            end: self.pos,
            line,
            newline_before,
        })
    }

    fn scan_kind(&mut self, regexp: Regexp) -> LexResult<TokenKind> {
        let Some(c) = self.peek() else {
            return Ok(TokenKind::Eof);
        };

        match c {
            '"' | '\'' => self.scan_string(c),
            '`' => self.scan_template(TemplatePart::NoSubstitution),
            '0'..='9' => self.scan_number(),
            '.' => {
                // `.5` is a number, `.` and `...` are punctuators.
                if matches!(self.peek_at(1), Some('0'..='9')) {
                    self.scan_number()
                } else {
                    self.pos += 1;
                    if self.peek() == Some('.') && self.peek_at(1) == Some('.') {
                        self.pos += 2;
                        Ok(TokenKind::Punct(Punct::Ellipsis))
                    } else {
                        Ok(TokenKind::Punct(Punct::Dot))
                    }
                }
            }
            '#' => {
                self.pos += 1;
                let name = self.scan_identifier_name()?;
                Ok(TokenKind::PrivateName(name.0))
            }
            '/' => {
                if regexp == Regexp::Allowed {
                    self.scan_regexp()
                } else {
                    self.pos += 1;
                    if self.eat('=') {
                        Ok(TokenKind::Punct(Punct::SlashEq))
                    } else {
                        Ok(TokenKind::Punct(Punct::Slash))
                    }
                }
            }
            _ => {
                if is_id_start(c as u32) || c == '\\' {
                    let (name, escaped) = self.scan_identifier_name()?;
                    Ok(TokenKind::Ident { name, escaped })
                } else {
                    self.scan_punct()
                }
            }
        }
    }

    // ---- identifiers -------------------------------------------------------

    /// Scan an `IdentifierName`, resolving `\u` escapes. Returns the text and
    /// whether any escape was used.
    fn scan_identifier_name(&mut self) -> LexResult<(JsStr, bool)> {
        let start = self.pos;
        // Most names do not contain escapes or multi-byte code units.
        // Stop before either and let the Unicode scanner take over at
        // the same byte offset, preserving its first-character rule.
        let bytes = self.src.as_bytes();
        if matches!(
            bytes.get(start),
            Some(b'a'..=b'z' | b'A'..=b'Z' | b'_' | b'$')
        ) {
            self.pos += 1;
            while matches!(
                bytes.get(self.pos),
                Some(b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'$')
            ) {
                self.pos += 1;
            }
            if !matches!(bytes.get(self.pos), Some(b'\\' | 128..=255)) {
                return Ok((self.intern.intern(&self.src[start..self.pos]), false));
            }
        }
        let mut escaped = false;
        let mut buf: Option<String> = None;

        while let Some(c) = self.peek() {
            if c == '\\' {
                // Materialise the buffer on the first escape.
                if buf.is_none() {
                    buf = Some(self.src[start..self.pos].to_string());
                }
                self.pos += 1;
                if !self.eat('u') {
                    return self.error("expecting 'u' after '\\' in identifier");
                }
                let cp = self.scan_unicode_escape()?;
                let first = buf.as_ref().map_or(true, |b| b.is_empty());
                let ok = if first {
                    is_id_start(cp)
                } else {
                    is_id_continue(cp)
                };
                if !ok {
                    return self.error("invalid character in identifier");
                }
                match char::from_u32(cp) {
                    Some(ch) => buf.as_mut().unwrap().push(ch),
                    None => return self.error("invalid code point in identifier"),
                }
                escaped = true;
                continue;
            }
            let first = self.pos == start;
            let ok = if first {
                is_id_start(c as u32)
            } else {
                is_id_continue(c as u32)
            };
            if !ok {
                break;
            }
            self.pos += c.len_utf8();
            if let Some(b) = buf.as_mut() {
                b.push(c);
            }
        }

        if self.pos == start && buf.is_none() {
            return self.error("expecting an identifier");
        }
        let text = match &buf {
            Some(b) => self.intern.intern(b),
            None => self.intern.intern(&self.src[start..self.pos]),
        };
        Ok((text, escaped))
    }

    /// Scan the body of a `\u` escape: either four hex digits or `{...}`.
    fn scan_unicode_escape(&mut self) -> LexResult<u32> {
        if self.eat('{') {
            let start = self.pos;
            let mut v: u32 = 0;
            while let Some(c) = self.peek() {
                if c == '}' {
                    break;
                }
                let Some(d) = c.to_digit(16) else {
                    return self.error("invalid hexadecimal digit");
                };
                v = v.saturating_mul(16).saturating_add(d);
                if v > 0x10FFFF {
                    return self.error("code point out of range");
                }
                self.pos += c.len_utf8();
            }
            if self.pos == start {
                return self.error("expecting a hexadecimal digit");
            }
            if !self.eat('}') {
                return self.error("expecting '}'");
            }
            Ok(v)
        } else {
            let mut v: u32 = 0;
            for _ in 0..4 {
                let Some(c) = self.peek() else {
                    return self.error("unexpected end of input in escape");
                };
                let Some(d) = c.to_digit(16) else {
                    return self.error("invalid hexadecimal digit");
                };
                v = v * 16 + d;
                self.pos += c.len_utf8();
            }
            Ok(v)
        }
    }

    // ---- numbers -----------------------------------------------------------

    fn scan_number(&mut self) -> LexResult<TokenKind> {
        let start = self.pos;
        let rest = &self.src[self.pos..];
        let Some(scanned) = scan_number(rest, NumberSyntax::literal()) else {
            return self.error("invalid number literal");
        };
        self.pos += scanned.len;

        // A literal may not be followed directly by an identifier character:
        // `3in` is a syntax error, not `3 in`. The position reported is the
        // start of the literal, which is what a reader is looking for.
        if let Some(c) = self.peek() {
            if is_id_start(c as u32) || c.is_ascii_digit() {
                self.pos = start;
                return self.error("invalid number literal");
            }
        }

        if scanned.bigint {
            let Some(b) = BigInt::parse_radix(&scanned.digits, scanned.radix) else {
                return self.error("invalid BigInt literal");
            };
            Ok(TokenKind::BigInt(b))
        } else {
            Ok(TokenKind::Number(scanned.value))
        }
    }

    // ---- strings -----------------------------------------------------------

    fn scan_string(&mut self, quote: char) -> LexResult<TokenKind> {
        self.pos += quote.len_utf8();
        let mut sb = StringBuilder::new();
        loop {
            let Some(c) = self.peek() else {
                return self.error("unterminated string literal");
            };
            if c == quote {
                self.pos += c.len_utf8();
                break;
            }
            if is_line_terminator(c as u32) && c != '\u{2028}' && c != '\u{2029}' {
                // LS and PS are legal inside a string; LF and CR are not.
                return self.error("unterminated string literal");
            }
            if c == '\\' {
                self.pos += 1;
                self.scan_escape(&mut sb, true)?;
                continue;
            }
            self.pos += c.len_utf8();
            sb.push_char(c);
        }
        Ok(TokenKind::String(sb.finish()))
    }

    /// Process one escape sequence into `sb`.
    ///
    /// `legacy_octal` is false inside templates and in strict mode, where octal
    /// escapes are a syntax error rather than an Annex B extension.
    fn scan_escape(&mut self, sb: &mut StringBuilder, legacy_octal: bool) -> LexResult<()> {
        let Some(c) = self.bump() else {
            return self.error("unterminated escape sequence");
        };
        match c {
            'n' => sb.push_unit(0x0A),
            't' => sb.push_unit(0x09),
            'r' => sb.push_unit(0x0D),
            'b' => sb.push_unit(0x08),
            'f' => sb.push_unit(0x0C),
            'v' => sb.push_unit(0x0B),
            '0'..='7' if legacy_octal => {
                // `\0` not followed by a digit is NUL in every mode; longer
                // sequences are the Annex B octal extension.
                let mut v = c.to_digit(8).unwrap();
                let max_len = if c <= '3' { 2 } else { 1 };
                for _ in 0..max_len {
                    match self.peek() {
                        Some(d) if ('0'..='7').contains(&d) => {
                            v = v * 8 + d.to_digit(8).unwrap();
                            self.pos += 1;
                        }
                        _ => break,
                    }
                }
                sb.push_unit(v as u16);
            }
            '0' => {
                if matches!(self.peek(), Some('0'..='9')) {
                    return self.error("octal escape sequences are not allowed here");
                }
                sb.push_unit(0);
            }
            '1'..='9' => {
                return self.error("octal escape sequences are not allowed here");
            }
            'x' => {
                let mut v: u32 = 0;
                for _ in 0..2 {
                    let Some(d) = self.peek().and_then(|c| c.to_digit(16)) else {
                        return self.error("invalid hexadecimal escape sequence");
                    };
                    v = v * 16 + d;
                    self.pos += 1;
                }
                sb.push_unit(v as u16);
            }
            'u' => {
                let cp = self.scan_unicode_escape()?;
                // `\u{...}` may name a lone surrogate, which stays a single
                // code unit rather than being replaced.
                sb.push_code_point(cp);
            }
            _ if is_line_terminator(c as u32) => {
                // A line continuation contributes nothing to the value.
                if c == '\r' && self.peek() == Some('\n') {
                    self.pos += 1;
                }
                self.newline();
            }
            _ => sb.push_char(c),
        }
        Ok(())
    }

    // ---- templates ---------------------------------------------------------

    /// Scan a template part starting at the current position.
    ///
    /// `part` says which delimiter opened it: a backtick for
    /// [`TemplatePart::NoSubstitution`], or `}` for a continuation.
    fn scan_template(&mut self, opening: TemplatePart) -> LexResult<TokenKind> {
        // Consume the opening delimiter.
        self.pos += 1;
        let raw_start = self.pos;
        let mut sb = StringBuilder::new();
        // Set when an escape is invalid in an untagged template; the cooked
        // value then becomes `undefined` and only a tag may use it.
        let mut invalid_escape = false;

        loop {
            let Some(c) = self.peek() else {
                return self.error("unterminated template literal");
            };
            if c == '`' {
                let raw = self.raw_slice(raw_start, self.pos);
                self.pos += 1;
                let part = match opening {
                    TemplatePart::NoSubstitution => TemplatePart::NoSubstitution,
                    _ => TemplatePart::Tail,
                };
                return Ok(TokenKind::Template {
                    part,
                    cooked: (!invalid_escape).then(|| sb.finish()),
                    raw,
                });
            }
            if c == '$' && self.peek_at(1) == Some('{') {
                let raw = self.raw_slice(raw_start, self.pos);
                self.pos += 2;
                let part = match opening {
                    TemplatePart::NoSubstitution => TemplatePart::Head,
                    _ => TemplatePart::Middle,
                };
                return Ok(TokenKind::Template {
                    part,
                    cooked: (!invalid_escape).then(|| sb.finish()),
                    raw,
                });
            }
            if c == '\\' {
                self.pos += 1;
                // Templates never accept octal escapes, but an invalid escape is
                // only fatal for an untagged template, so record and continue.
                if self.scan_escape(&mut sb, false).is_err() {
                    invalid_escape = true;
                    // Skip the offending sequence so scanning can continue.
                    self.skip_bad_escape();
                }
                continue;
            }
            if is_line_terminator(c as u32) {
                self.pos += c.len_utf8();
                // CRLF and lone CR both normalise to LF in the cooked value.
                if c == '\r' {
                    self.eat('\n');
                    sb.push_unit(0x0A);
                } else {
                    sb.push_char(c);
                }
                self.newline();
                continue;
            }
            self.pos += c.len_utf8();
            sb.push_char(c);
        }
    }

    /// Advance past an escape sequence whose contents were rejected, so that
    /// scanning of the surrounding template can continue.
    fn skip_bad_escape(&mut self) {
        while let Some(c) = self.peek() {
            if c == '`' || c == '\\' || (c == '$' && self.peek_at(1) == Some('{')) {
                break;
            }
            if is_line_terminator(c as u32) {
                break;
            }
            self.pos += c.len_utf8();
        }
    }

    /// The `raw` text of a template part, with line endings normalised to LF as
    /// the spec requires.
    fn raw_slice(&mut self, start: usize, end: usize) -> JsStr {
        let text = &self.src[start..end];
        if text.contains('\r') {
            let mut out = String::with_capacity(text.len());
            let mut chars = text.chars().peekable();
            while let Some(c) = chars.next() {
                if c == '\r' {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    out.push('\n');
                } else {
                    out.push(c);
                }
            }
            self.intern.intern(&out)
        } else {
            self.intern.intern(text)
        }
    }

    /// Continue a template after a substitution's closing `}`.
    ///
    /// The parser calls this instead of [`Lexer::next`] once it has consumed the
    /// substitution expression, because a bare `}` is otherwise a punctuator.
    pub fn rescan_template(&mut self, rbrace_start: usize) -> LexResult<Token> {
        self.pos = rbrace_start;
        let start = self.pos;
        let line = self.line;
        let kind = self.scan_template(TemplatePart::Middle)?;
        Ok(Token {
            kind,
            start,
            end: self.pos,
            line,
            newline_before: false,
        })
    }

    // ---- regular expressions ----------------------------------------------

    fn scan_regexp(&mut self) -> LexResult<TokenKind> {
        // The leading `/`.
        self.pos += 1;
        let body_start = self.pos;
        let mut in_class = false;
        loop {
            let Some(c) = self.peek() else {
                return self.error("unterminated regular expression literal");
            };
            if is_line_terminator(c as u32) {
                return self.error("unterminated regular expression literal");
            }
            match c {
                '\\' => {
                    self.pos += 1;
                    match self.peek() {
                        None => return self.error("unterminated regular expression literal"),
                        Some(c) if is_line_terminator(c as u32) => {
                            return self.error("unterminated regular expression literal")
                        }
                        Some(c) => self.pos += c.len_utf8(),
                    }
                    continue;
                }
                // A `/` inside a character class does not end the literal.
                '[' => in_class = true,
                ']' => in_class = false,
                '/' if !in_class => break,
                _ => {}
            }
            self.pos += c.len_utf8();
        }
        let pattern = self.intern.intern(&self.src[body_start..self.pos]);
        // The closing `/`.
        self.pos += 1;

        let flags_start = self.pos;
        while let Some(c) = self.peek() {
            if !is_id_continue(c as u32) {
                break;
            }
            self.pos += c.len_utf8();
        }
        let flags = self.intern.intern(&self.src[flags_start..self.pos]);
        Ok(TokenKind::Regexp { pattern, flags })
    }

    // ---- punctuators -------------------------------------------------------

    fn scan_punct(&mut self) -> LexResult<TokenKind> {
        use Punct::*;
        let c = self.peek().unwrap();
        self.pos += c.len_utf8();
        let p = match c {
            '{' => LBrace,
            '}' => RBrace,
            '(' => LParen,
            ')' => RParen,
            '[' => LBracket,
            ']' => RBracket,
            ';' => Semi,
            ',' => Comma,
            ':' => Colon,
            '~' => Tilde,
            '?' => {
                if self.eat('?') {
                    if self.eat('=') {
                        QuestionQuestionEq
                    } else {
                        QuestionQuestion
                    }
                } else if self.peek() == Some('.')
                    // `?.5` is the conditional operator applied to `.5`, not
                    // optional chaining.
                    && !matches!(self.peek_at(1), Some('0'..='9'))
                {
                    self.pos += 1;
                    QuestionDot
                } else {
                    Question
                }
            }
            '<' => {
                if self.eat('<') {
                    if self.eat('=') {
                        ShlEq
                    } else {
                        Shl
                    }
                } else if self.eat('=') {
                    Le
                } else {
                    Lt
                }
            }
            '>' => {
                if self.eat('>') {
                    if self.eat('>') {
                        if self.eat('=') {
                            UShrEq
                        } else {
                            UShr
                        }
                    } else if self.eat('=') {
                        ShrEq
                    } else {
                        Shr
                    }
                } else if self.eat('=') {
                    Ge
                } else {
                    Gt
                }
            }
            '=' => {
                if self.eat('=') {
                    if self.eat('=') {
                        EqEqEq
                    } else {
                        EqEq
                    }
                } else if self.eat('>') {
                    Arrow
                } else {
                    Eq
                }
            }
            '!' => {
                if self.eat('=') {
                    if self.eat('=') {
                        NeEqEq
                    } else {
                        Ne
                    }
                } else {
                    Bang
                }
            }
            '+' => {
                if self.eat('+') {
                    PlusPlus
                } else if self.eat('=') {
                    PlusEq
                } else {
                    Plus
                }
            }
            '-' => {
                if self.eat('-') {
                    MinusMinus
                } else if self.eat('=') {
                    MinusEq
                } else {
                    Minus
                }
            }
            '*' => {
                if self.eat('*') {
                    if self.eat('=') {
                        StarStarEq
                    } else {
                        StarStar
                    }
                } else if self.eat('=') {
                    StarEq
                } else {
                    Star
                }
            }
            '%' => {
                if self.eat('=') {
                    PercentEq
                } else {
                    Percent
                }
            }
            '&' => {
                if self.eat('&') {
                    if self.eat('=') {
                        AmpAmpEq
                    } else {
                        AmpAmp
                    }
                } else if self.eat('=') {
                    AmpEq
                } else {
                    Amp
                }
            }
            '|' => {
                if self.eat('|') {
                    if self.eat('=') {
                        PipePipeEq
                    } else {
                        PipePipe
                    }
                } else if self.eat('=') {
                    PipeEq
                } else {
                    Pipe
                }
            }
            '^' => {
                if self.eat('=') {
                    CaretEq
                } else {
                    Caret
                }
            }
            _ => {
                // Step back so the error points at the offending character.
                self.pos -= c.len_utf8();
                return self.error(format!("unexpected character '{c}'"));
            }
        };
        Ok(TokenKind::Punct(p))
    }
}

/// A shared string table.
///
/// Identifiers and property names are interned so that the hot paths can
/// compare keys by pointer. The lexer and its parser hold clones of the same
/// table, which is what makes a name produced by either compare equal to the
/// other's.
#[derive(Clone, Default)]
pub struct Interner {
    table: Ptr<Lock<HashMap<String, JsStr>>>,
}

impl Interner {
    pub fn new() -> Interner {
        Interner {
            table: Ptr::new(Lock::new(HashMap::new())),
        }
    }

    pub fn intern(&self, s: &str) -> JsStr {
        if let Some(v) = self.table.borrow().get(s) {
            return v.clone();
        }
        let v = JsString::from_str(s);
        self.table.borrow_mut().insert(s.to_string(), v.clone());
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lex(src: &str) -> Vec<TokenKind> {
        lex_with(src, Regexp::Allowed)
    }

    fn lex_with(src: &str, mode: Regexp) -> Vec<TokenKind> {
        let mut lx = Lexer::new(src, Interner::new());
        let mut out = Vec::new();
        loop {
            let t = lx.next(mode).expect("lexes cleanly");
            if t.is_eof() {
                break;
            }
            out.push(t.kind);
        }
        out
    }

    fn err(src: &str) -> String {
        let mut lx = Lexer::new(src, Interner::new());
        loop {
            match lx.next(Regexp::Allowed) {
                Ok(t) if t.is_eof() => panic!("expected an error, got a clean lex"),
                Ok(_) => continue,
                Err(e) => return e.message,
            }
        }
    }

    fn idents(src: &str) -> Vec<String> {
        lex(src)
            .iter()
            .filter_map(|k| match k {
                TokenKind::Ident { name, .. } => Some(name.to_string_lossy()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn punctuators_prefer_the_longest_match() {
        use Punct::*;
        let got = lex_with(">>>= >>> >> > === == = =>", Regexp::Disallowed);
        let puncts: Vec<Punct> = got
            .iter()
            .map(|k| match k {
                TokenKind::Punct(p) => *p,
                other => panic!("expected a punctuator, got {other:?}"),
            })
            .collect();
        assert_eq!(puncts, vec![UShrEq, UShr, Shr, Gt, EqEqEq, EqEq, Eq, Arrow]);

        let got = lex_with("?? ??= ?. ** **= &&= ||= ...", Regexp::Disallowed);
        let puncts: Vec<Punct> = got
            .iter()
            .map(|k| match k {
                TokenKind::Punct(p) => *p,
                other => panic!("expected a punctuator, got {other:?}"),
            })
            .collect();
        assert_eq!(
            puncts,
            vec![
                QuestionQuestion,
                QuestionQuestionEq,
                QuestionDot,
                StarStar,
                StarStarEq,
                AmpAmpEq,
                PipePipeEq,
                Ellipsis
            ]
        );
    }

    #[test]
    fn question_dot_does_not_swallow_a_decimal() {
        // `a?.5:b` is the conditional operator, not optional chaining.
        let got = lex_with("a?.5:b", Regexp::Disallowed);
        assert!(
            matches!(got[1], TokenKind::Punct(Punct::Question)),
            "got {:?}",
            got[1]
        );
        assert!(matches!(got[2], TokenKind::Number(n) if n == 0.5));
    }

    #[test]
    fn identifiers_accept_unicode_and_escapes() {
        assert_eq!(
            idents("foo $bar _baz a1"),
            vec!["foo", "$bar", "_baz", "a1"]
        );
        assert_eq!(idents("café 日本語"), vec!["café", "日本語"]);
        assert_eq!(idents(r"\u0061bc"), vec!["abc"], "escape resolves to 'a'");
        assert_eq!(idents(r"a\u{62}c"), vec!["abc"]);

        // The parser needs to know an escape was used, since `if` is an
        // identifier named "if" rather than the keyword.
        let toks = lex(r"\u0069f");
        match &toks[0] {
            TokenKind::Ident { name, escaped } => {
                assert_eq!(name.to_string_lossy(), "if");
                assert!(escaped);
            }
            other => panic!("expected an identifier, got {other:?}"),
        }
        match &lex("if")[0] {
            TokenKind::Ident { escaped, .. } => assert!(!escaped),
            other => panic!("expected an identifier, got {other:?}"),
        }
    }

    #[test]
    fn rejects_an_escape_that_is_not_an_identifier_character() {
        assert!(
            err(r"\u0020").contains("invalid character"),
            "a space cannot start an identifier"
        );
        assert!(
            err(r"a\u0020").contains("invalid character"),
            "nor continue one"
        );
    }

    #[test]
    fn string_escapes() {
        let s = |src: &str| match &lex(src)[0] {
            TokenKind::String(s) => s.to_string_lossy(),
            other => panic!("expected a string, got {other:?}"),
        };
        assert_eq!(s(r#""a\nb""#), "a\nb");
        assert_eq!(s(r#""\t\r\b\f\v""#), "\t\r\u{8}\u{c}\u{b}");
        assert_eq!(s(r#""\x41""#), "A");
        assert_eq!(s(r#""\u0041""#), "A");
        assert_eq!(s(r#""\u{1F600}""#), "\u{1F600}");
        assert_eq!(
            s(r#""\q""#),
            "q",
            "an unknown escape is the character itself"
        );
        assert_eq!(s("\"a\\\nb\""), "ab", "a line continuation is dropped");
        assert_eq!(s(r#"'single'"#), "single");
        assert_eq!(s(r#""\101""#), "A", "Annex B octal escape");
        assert_eq!(s(r#""\0""#), "\0");
    }

    #[test]
    fn lone_surrogate_escapes_survive() {
        match &lex(r#""\uD800""#)[0] {
            TokenKind::String(s) => {
                assert_eq!(s.len(), 1);
                assert_eq!(s.at(0), Some(0xD800));
            }
            other => panic!("expected a string, got {other:?}"),
        }
    }

    #[test]
    fn unterminated_constructs_are_errors() {
        assert!(err(r#""abc"#).contains("unterminated string"));
        assert!(err("\"a\nb\"").contains("unterminated string"));
        assert!(err("/* comment").contains("unterminated comment"));
        assert!(err("`abc").contains("unterminated template"));
        assert!(err("/abc").contains("unterminated regular expression"));
    }

    #[test]
    fn numbers_and_bigints() {
        assert!(matches!(lex("123")[0], TokenKind::Number(n) if n == 123.0));
        assert!(matches!(lex("0xff")[0], TokenKind::Number(n) if n == 255.0));
        assert!(matches!(lex(".5")[0], TokenKind::Number(n) if n == 0.5));
        assert!(matches!(lex("1e3")[0], TokenKind::Number(n) if n == 1000.0));
        match &lex("42n")[0] {
            TokenKind::BigInt(b) => assert_eq!(b.to_string(), "42"),
            other => panic!("expected a BigInt, got {other:?}"),
        }
        // A number may not be glued to an identifier.
        assert!(err("3in").contains("invalid number literal"));
        assert!(err("3abc").contains("invalid number literal"));
    }

    #[test]
    fn regexp_versus_division_is_decided_by_the_caller() {
        // With a regexp allowed, `/re/g` is one literal.
        match &lex_with("/a[/]b/gi", Regexp::Allowed)[0] {
            TokenKind::Regexp { pattern, flags } => {
                assert_eq!(
                    pattern.to_string_lossy(),
                    "a[/]b",
                    "a `/` in a class does not close it"
                );
                assert_eq!(flags.to_string_lossy(), "gi");
            }
            other => panic!("expected a regexp, got {other:?}"),
        }
        // With it disallowed, the same text is division.
        let toks = lex_with("a / b", Regexp::Disallowed);
        assert!(matches!(toks[1], TokenKind::Punct(Punct::Slash)));

        // An escaped delimiter does not end the literal either.
        match &lex_with(r"/a\/b/", Regexp::Allowed)[0] {
            TokenKind::Regexp { pattern, .. } => {
                assert_eq!(pattern.to_string_lossy(), r"a\/b")
            }
            other => panic!("expected a regexp, got {other:?}"),
        }
    }

    #[test]
    fn templates_split_at_substitutions() {
        match &lex("`abc`")[0] {
            TokenKind::Template { part, cooked, raw } => {
                assert_eq!(*part, TemplatePart::NoSubstitution);
                assert_eq!(cooked.as_ref().unwrap().to_string_lossy(), "abc");
                assert_eq!(raw.to_string_lossy(), "abc");
            }
            other => panic!("expected a template, got {other:?}"),
        }
        match &lex("`a${")[0] {
            TokenKind::Template { part, cooked, .. } => {
                assert_eq!(*part, TemplatePart::Head);
                assert_eq!(cooked.as_ref().unwrap().to_string_lossy(), "a");
            }
            other => panic!("expected a template, got {other:?}"),
        }
    }

    #[test]
    fn template_raw_keeps_escapes_and_normalises_line_endings() {
        match &lex("`a\\nb`")[0] {
            TokenKind::Template { cooked, raw, .. } => {
                assert_eq!(cooked.as_ref().unwrap().to_string_lossy(), "a\nb");
                assert_eq!(raw.to_string_lossy(), "a\\nb", "raw keeps the backslash");
            }
            other => panic!("expected a template, got {other:?}"),
        }
        match &lex("`a\r\nb`")[0] {
            TokenKind::Template { cooked, raw, .. } => {
                assert_eq!(cooked.as_ref().unwrap().to_string_lossy(), "a\nb");
                assert_eq!(raw.to_string_lossy(), "a\nb", "CRLF normalises in raw too");
            }
            other => panic!("expected a template, got {other:?}"),
        }
    }

    #[test]
    fn a_bad_escape_only_voids_the_cooked_value() {
        // `\01` is invalid in a template; the part still lexes so that a tagged
        // template can use `.raw`, but the cooked value is absent.
        match &lex(r"`\01`")[0] {
            TokenKind::Template { cooked, raw, .. } => {
                assert!(cooked.is_none(), "cooked value is undefined");
                assert_eq!(raw.to_string_lossy(), r"\01");
            }
            other => panic!("expected a template, got {other:?}"),
        }
    }

    #[test]
    fn template_continuation_is_rescanned_on_demand() {
        let src = "`a${b}c`";
        let mut lx = Lexer::new(src, Interner::new());
        // `a${
        let head = lx.next(Regexp::Allowed).unwrap();
        assert!(matches!(
            head.kind,
            TokenKind::Template {
                part: TemplatePart::Head,
                ..
            }
        ));
        // b
        let b = lx.next(Regexp::Allowed).unwrap();
        assert_eq!(b.ident().unwrap().to_string_lossy(), "b");
        // The `}` would otherwise be a punctuator; the parser knows better.
        let rbrace = lx.next(Regexp::Disallowed).unwrap();
        assert!(rbrace.is_punct(Punct::RBrace));
        let tail = lx.rescan_template(rbrace.start).unwrap();
        match tail.kind {
            TokenKind::Template { part, cooked, .. } => {
                assert_eq!(part, TemplatePart::Tail);
                assert_eq!(cooked.unwrap().to_string_lossy(), "c");
            }
            other => panic!("expected a template tail, got {other:?}"),
        }
    }

    #[test]
    fn newline_before_is_tracked_for_semicolon_insertion() {
        let mut lx = Lexer::new("a\nb c", Interner::new());
        let a = lx.next(Regexp::Allowed).unwrap();
        assert!(!a.newline_before, "the first token has nothing before it");
        let b = lx.next(Regexp::Allowed).unwrap();
        assert!(b.newline_before, "a newline separates a from b");
        let c = lx.next(Regexp::Allowed).unwrap();
        assert!(!c.newline_before, "only a space separates b from c");
    }

    #[test]
    fn line_terminators_inside_comments_count() {
        let mut lx = Lexer::new("a /* \n */ b", Interner::new());
        lx.next(Regexp::Allowed).unwrap();
        let b = lx.next(Regexp::Allowed).unwrap();
        assert!(
            b.newline_before,
            "a multi-line comment carries the line break through"
        );
        assert_eq!(b.line, 2);
    }

    #[test]
    fn comments_and_hashbang_are_skipped() {
        assert_eq!(idents("// c\na"), vec!["a"]);
        assert_eq!(idents("/* c */a"), vec!["a"]);
        assert_eq!(idents("#!/usr/bin/env qjs\na"), vec!["a"]);
        // `#!` is only special on the first line.
        assert!(err("\n#!x").contains("expecting an identifier"));
    }

    #[test]
    fn unicode_whitespace_separates_tokens() {
        assert_eq!(
            idents("a\u{00A0}b\u{2003}c\u{FEFF}d"),
            vec!["a", "b", "c", "d"]
        );
        // LS and PS are line terminators, not whitespace.
        let mut lx = Lexer::new("a\u{2028}b", Interner::new());
        lx.next(Regexp::Allowed).unwrap();
        assert!(lx.next(Regexp::Allowed).unwrap().newline_before);
    }

    #[test]
    fn private_names() {
        match &lex("#foo")[0] {
            TokenKind::PrivateName(n) => assert_eq!(n.to_string_lossy(), "foo"),
            other => panic!("expected a private name, got {other:?}"),
        }
    }

    #[test]
    fn positions_and_lines_are_reported() {
        let mut lx = Lexer::new("a\n  bb", Interner::new());
        let a = lx.next(Regexp::Allowed).unwrap();
        assert_eq!((a.start, a.end, a.line), (0, 1, 1));
        let b = lx.next(Regexp::Allowed).unwrap();
        assert_eq!((b.start, b.end, b.line), (4, 6, 2));
    }
}
