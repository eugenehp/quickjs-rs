//! The backtracking matcher.
//!
//! Backtracking is driven by an explicit stack rather than by Rust recursion, so
//! a pattern like `/a*/` against a long string costs heap, not native stack.
//! Each stack entry is a position to resume from; failure pops one and retries.

use super::charset::canonicalize;
use super::compile::{Op, Program};
use crate::string::JsStr;
use crate::sys::prelude::*;

/// A saved alternative to resume from on failure.
struct Backtrack {
    pc: u32,
    sp: usize,
    /// Captures as they stood when the alternative was recorded.
    captures: Vec<Option<usize>>,
    /// Loop progress marks as they stood, so a failed iteration restores them.
    loops: Vec<usize>,
}

/// The subject of a match, addressed in code units or code points depending on
/// the `u` flag.
pub struct Input<'a> {
    text: &'a JsStr,
    unicode: bool,
}

impl<'a> Input<'a> {
    pub fn new(text: &'a JsStr, unicode: bool) -> Input<'a> {
        Input { text, unicode }
    }

    // No `is_empty`: a match against the empty string is an ordinary case
    // here, decided by the program rather than by asking first.
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.text.len()
    }

    /// The code point at `i` and its width in code units.
    ///
    /// Without the `u` flag a surrogate pair is two separate units, which is
    /// what makes `/./ ` match half an emoji.
    fn at(&self, i: usize) -> Option<(u32, usize)> {
        if i >= self.text.len() {
            return None;
        }
        if self.unicode {
            self.text.code_point_at(i)
        } else {
            Some((self.text.unit(i) as u32, 1))
        }
    }

    /// The code point ending at `i`, for lookbehind.
    fn before(&self, i: usize) -> Option<(u32, usize)> {
        if i == 0 {
            return None;
        }
        if self.unicode && i >= 2 {
            let low = self.text.unit(i - 1);
            let high = self.text.unit(i - 2);
            if (0xDC00..0xE000).contains(&low) && (0xD800..0xDC00).contains(&high) {
                let cp = 0x10000 + ((high as u32 - 0xD800) << 10) + (low as u32 - 0xDC00);
                return Some((cp, 2));
            }
        }
        Some((self.text.unit(i - 1) as u32, 1))
    }
}

/// The result of a successful match: the capture boundaries.
pub type Captures = Vec<Option<usize>>;

/// Try to match `program` against `input` starting exactly at `start`.
pub fn match_at(program: &Program, input: &Input, start: usize) -> Option<Captures> {
    let mut m = Matcher::new(program, input);
    m.run(0, start)
}

/// Search for the first match at or after `start`.
pub fn search(program: &Program, input: &Input, start: usize) -> Option<(usize, Captures)> {
    // One matcher for the whole search: a pattern that has to be tried at many
    // positions would otherwise allocate its capture and loop vectors again at
    // every one of them, which is most of what a search costs.
    let mut m = Matcher::new(program, input);
    let mut at = start;
    loop {
        if at > input.len() {
            return None;
        }
        // Skip positions whose first character cannot begin a match.
        if let Some(first) = &program.first_set {
            while at < input.len() {
                match input.at(at) {
                    Some((c, w)) => {
                        if first.contains(c) {
                            break;
                        }
                        at += w;
                    }
                    None => break,
                }
            }
            if at >= input.len() && !can_match_empty(program) {
                return None;
            }
        }
        m.reset();
        if let Some(caps) = m.run(0, at) {
            return Some((at, caps));
        }
        if at >= input.len() {
            return None;
        }
        // Advance by a whole code point so a surrogate pair is not split.
        at += input.at(at).map(|(_, w)| w).unwrap_or(1);
    }
}

/// Whether the program could match the empty string, which decides if a search
/// should still try the position past the end.
fn can_match_empty(program: &Program) -> bool {
    // Conservative: only a program with no first set is assumed able to.
    program.first_set.is_none()
}

/// Steps before a match is abandoned.
///
/// A backtracking engine can take exponential time on a pattern like
/// `/(a+)+b/`, so the matcher gives up rather than hanging. Upstream has the
/// same exposure; bounding it turns a hang into a failed match.
const STEP_LIMIT: u64 = 2_000_000;

struct Matcher<'a> {
    program: &'a Program,
    input: &'a Input<'a>,
    stack: Vec<Backtrack>,
    captures: Captures,
    /// Position at which each unbounded loop's current iteration began, so a
    /// body that consumed nothing ends the loop instead of spinning.
    loops: Vec<usize>,
    steps: u64,
    /// Where the last successful match ended, which a lookbehind needs in order
    /// to check that the body finished exactly at the assertion's position.
    last_end: Option<usize>,
}

impl<'a> Matcher<'a> {
    fn new(program: &'a Program, input: &'a Input<'a>) -> Matcher<'a> {
        Matcher {
            program,
            input,
            stack: Vec::new(),
            captures: vec![None; (program.group_count + 1) * 2],
            loops: vec![usize::MAX; program.loop_count],
            steps: 0,
            last_end: None,
        }
    }

    /// Put the matcher back as it was, keeping what it has already allocated,
    /// so the next position starts from a clean state.
    fn reset(&mut self) {
        self.stack.clear();
        self.captures.iter_mut().for_each(|c| *c = None);
        self.loops.iter_mut().for_each(|l| *l = usize::MAX);
        self.steps = 0;
        self.last_end = None;
    }

    fn run(&mut self, mut pc: u32, mut sp: usize) -> Option<Captures> {
        loop {
            self.steps += 1;
            if self.steps > STEP_LIMIT {
                return None;
            }

            let op = self.program.ops.get(pc as usize)?;

            let ok = match op {
                Op::Match => {
                    self.last_end = Some(sp);
                    return Some(self.captures.clone());
                }

                Op::Char(c) => match self.input.at(sp) {
                    Some((got, w)) if got == *c => {
                        sp += w;
                        pc += 1;
                        continue;
                    }
                    _ => false,
                },

                Op::CharCanon(c) => match self.input.at(sp) {
                    Some((got, w)) if canonicalize(got, self.program.flags.unicode) == *c => {
                        sp += w;
                        pc += 1;
                        continue;
                    }
                    _ => false,
                },

                Op::Class(i) => match self.input.at(sp) {
                    Some((got, w)) if self.program.classes[*i as usize].contains(got) => {
                        sp += w;
                        pc += 1;
                        continue;
                    }
                    _ => false,
                },

                Op::Any => match self.input.at(sp) {
                    Some((_, w)) => {
                        sp += w;
                        pc += 1;
                        continue;
                    }
                    None => false,
                },

                Op::AnyNoLine => match self.input.at(sp) {
                    Some((c, w)) if !is_line_terminator(c) => {
                        sp += w;
                        pc += 1;
                        continue;
                    }
                    _ => false,
                },

                Op::Bol => {
                    let at_start = sp == 0;
                    let after_break = self.program.flags.multiline
                        && sp > 0
                        && self
                            .input
                            .before(sp)
                            .is_some_and(|(c, _)| is_line_terminator(c));
                    if at_start || after_break {
                        pc += 1;
                        continue;
                    }
                    false
                }

                Op::Eol => {
                    let at_end = sp >= self.input.len();
                    let before_break = self.program.flags.multiline
                        && self
                            .input
                            .at(sp)
                            .is_some_and(|(c, _)| is_line_terminator(c));
                    if at_end || before_break {
                        pc += 1;
                        continue;
                    }
                    false
                }

                Op::WordBoundary { negative } => {
                    let before = self.input.before(sp).is_some_and(|(c, _)| is_word_char(c));
                    let after = self.input.at(sp).is_some_and(|(c, _)| is_word_char(c));
                    let boundary = before != after;
                    if boundary != *negative {
                        pc += 1;
                        continue;
                    }
                    false
                }

                Op::ClearCaptures(from, to) => {
                    for i in *from as usize..(*to as usize).min(self.captures.len()) {
                        self.captures[i] = None;
                    }
                    pc += 1;
                    continue;
                }
                Op::Save(n) => {
                    let n = *n as usize;
                    // The old value is restored by backtracking, which copies the
                    // whole capture vector.
                    self.captures[n] = Some(sp);
                    pc += 1;
                    continue;
                }

                Op::Split(a, b) => {
                    self.stack.push(Backtrack {
                        pc: *b,
                        sp,
                        captures: self.captures.clone(),
                        loops: self.loops.clone(),
                    });
                    pc = *a;
                    continue;
                }

                Op::Jump(t) => {
                    pc = *t;
                    continue;
                }

                Op::LoopEnter(slot) => {
                    self.loops[*slot as usize] = sp;
                    pc += 1;
                    continue;
                }

                Op::LoopRepeat { slot, target } => {
                    // An iteration that consumed nothing does not count: the
                    // attempt fails and the alternatives are tried, which is
                    // what stops `(a*)*` from spinning without cutting the
                    // loop short when another branch could still match.
                    if self.loops[*slot as usize] == sp {
                        false
                    } else {
                        pc = *target;
                        continue;
                    }
                }

                Op::LoopCheck(slot) => {
                    if self.loops[*slot as usize] == sp {
                        false
                    } else {
                        pc += 1;
                        continue;
                    }
                }

                Op::BackRef(n) | Op::BackRefCanon(n) => {
                    let canon = matches!(op, Op::BackRefCanon(_));
                    let i = *n as usize * 2;
                    match (
                        self.captures.get(i).copied().flatten(),
                        self.captures.get(i + 1).copied().flatten(),
                    ) {
                        (Some(from), Some(to)) if to >= from => {
                            match self.match_backref(sp, from, to, canon) {
                                Some(next) => {
                                    sp = next;
                                    pc += 1;
                                    continue;
                                }
                                None => false,
                            }
                        }
                        // An unmatched group matches the empty string.
                        _ => {
                            pc += 1;
                            continue;
                        }
                    }
                }

                Op::Look {
                    negative,
                    behind,
                    end,
                } => {
                    let matched = self.run_assertion(pc + 1, sp, *behind);
                    if matched.is_some() != *negative {
                        // A positive assertion keeps the captures its body made.
                        if let Some(caps) = matched {
                            if !*negative {
                                self.captures = caps;
                            }
                        }
                        pc = *end;
                        continue;
                    }
                    false
                }

                Op::LookEnd => {
                    // Reached only inside an assertion's own matcher.
                    self.last_end = Some(sp);
                    return Some(self.captures.clone());
                }
            };

            if !ok {
                {
                    let b = self.stack.pop()?;
                    pc = b.pc;
                    sp = b.sp;
                    self.captures = b.captures;
                    self.loops = b.loops;
                }
            }
        }
    }

    /// Match the text a group captured, at `sp`.
    fn match_backref(&self, mut sp: usize, from: usize, to: usize, canon: bool) -> Option<usize> {
        let mut i = from;
        while i < to {
            let (want, w1) = self.input.at(i)?;
            let (got, w2) = self.input.at(sp)?;
            let same = if canon {
                canonicalize(want, self.program.flags.unicode)
                    == canonicalize(got, self.program.flags.unicode)
            } else {
                want == got
            };
            if !same {
                return None;
            }
            i += w1;
            sp += w2;
        }
        Some(sp)
    }

    /// Run an assertion's body in its own matcher, so its backtracking does not
    /// disturb the enclosing match.
    fn run_assertion(&mut self, pc: u32, sp: usize, behind: bool) -> Option<Captures> {
        let mut inner = Matcher {
            program: self.program,
            input: self.input,
            stack: Vec::new(),
            captures: self.captures.clone(),
            loops: vec![usize::MAX; self.program.loop_count],
            steps: self.steps,
            last_end: None,
        };
        if !behind {
            return inner.run(pc, sp);
        }
        // A lookbehind succeeds if the body matches ending exactly at `sp`.
        // Trying each start position is quadratic in the worst case but keeps
        // the matcher single-directional.
        let mut start = sp;
        loop {
            let mut attempt = Matcher {
                program: self.program,
                input: self.input,
                stack: Vec::new(),
                captures: self.captures.clone(),
                loops: vec![usize::MAX; self.program.loop_count],
                steps: inner.steps,
                last_end: None,
            };
            if let Some(caps) = attempt.run(pc, start) {
                // The body must finish exactly where the assertion began.
                if attempt.last_end == Some(sp) {
                    return Some(caps);
                }
            }
            if start == 0 {
                return None;
            }
            start -= self.input.before(start).map(|(_, w)| w).unwrap_or(1);
        }
    }
}

fn is_line_terminator(c: u32) -> bool {
    matches!(c, 0x0A | 0x0D | 0x2028 | 0x2029)
}

fn is_word_char(c: u32) -> bool {
    matches!(c,
        0x30..=0x39 | 0x41..=0x5A | 0x5F | 0x61..=0x7A)
}
