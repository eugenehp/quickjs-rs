//! Compiling a parsed pattern into a program.
//!
//! The instruction set is a small backtracking VM: `Split` records an
//! alternative to try on failure, `Save` records a capture boundary, and
//! everything else advances or fails. Counted repetitions are expanded rather
//! than given a loop counter, with a ceiling so that a pattern like `a{1,1e9}`
//! is rejected instead of exhausting memory.

use super::charset::CharSet;
use super::parser::{Node, ParsedPattern};
use crate::string::JsStr;
use crate::sys::prelude::*;

#[derive(Clone, Debug)]
pub enum Op {
    /// Match one code point exactly.
    Char(u32),
    /// Match one code point after case canonicalisation.
    CharCanon(u32),
    /// Match a code point in the set at this index.
    Class(u16),
    /// `.`
    Any,
    /// `.` without the `s` flag, which excludes line terminators.
    AnyNoLine,
    /// Start of input, or of a line with the `m` flag.
    Bol,
    /// End of input, or of a line with the `m` flag.
    Eol,
    WordBoundary {
        negative: bool,
    },
    /// Record the current position as capture boundary `n`.
    ///
    /// Even indices are group starts, odd ones are ends.
    Save(u16),
    /// Try `a`, and on failure `b`.
    Split(u32, u32),
    Jump(u32),
    /// Record the current position in loop slot `n`, at the top of an
    /// unbounded repetition's body.
    LoopEnter(u16),
    /// Jump back to the loop head, but only if the body consumed something.
    ///
    /// An iteration that matched the empty string would otherwise repeat for
    /// ever, so the loop ends instead.
    LoopRepeat {
        slot: u16,
        target: u32,
    },
    /// Fail when the body since `LoopEnter(slot)` consumed nothing, which is
    /// what makes an optional repetition of an empty match not count.
    LoopCheck(u16),
    /// Forget the captures in the half-open range, which is what a repetition
    /// does at the start of every iteration.
    ClearCaptures(u16, u16),
    /// Match group `n` again, literally.
    BackRef(u16),
    BackRefCanon(u16),
    /// Begin an assertion; on success or failure jump past `end`.
    Look {
        negative: bool,
        behind: bool,
        end: u32,
    },
    /// End of an assertion body.
    LookEnd,
    /// The whole pattern matched.
    Match,
}

/// A compiled pattern.
pub struct Program {
    pub ops: Vec<Op>,
    pub classes: Vec<CharSet>,
    /// Number of unbounded loops, which is how many progress slots a match
    /// needs.
    pub loop_count: usize,
    /// Number of capture groups, excluding group zero.
    pub group_count: usize,
    pub group_names: Vec<Option<JsStr>>,
    pub flags: super::program::Flags,
    /// A literal prefix every match must start with, used to skip positions
    /// that cannot possibly match.
    pub first_set: Option<CharSet>,
}

/// Largest number of repetitions a counted quantifier may expand to.
///
/// Expansion keeps the matcher simple, but `a{1,1000000}` would otherwise
/// produce a program proportional to the bound.
const MAX_EXPANSION: u32 = 4096;

pub struct Compiler {
    ops: Vec<Op>,
    classes: Vec<CharSet>,
    ignore_case: bool,
    unicode: bool,
    dot_all: bool,
    loop_count: usize,
}

type CResult<T> = Result<T, String>;

impl Compiler {
    pub fn compile(parsed: ParsedPattern, flags: super::program::Flags) -> CResult<Program> {
        let mut c = Compiler {
            ops: Vec::new(),
            classes: Vec::new(),
            ignore_case: flags.ignore_case,
            unicode: flags.unicode || flags.unicode_sets,
            dot_all: flags.dot_all,
            loop_count: 0,
        };

        // Group zero spans the whole match.
        c.ops.push(Op::Save(0));
        c.emit(&parsed.root)?;
        c.ops.push(Op::Save(1));
        c.ops.push(Op::Match);

        let first_set = c.compute_first_set(&parsed.root);

        Ok(Program {
            ops: c.ops,
            classes: c.classes,
            loop_count: c.loop_count,
            group_count: parsed.group_count,
            group_names: parsed.group_names,
            flags,
            first_set,
        })
    }

    fn here(&self) -> u32 {
        self.ops.len() as u32
    }

    fn add_class(&mut self, set: CharSet) -> u16 {
        // Case-insensitive matching closes classes over case once, here, rather
        // than folding each character during the match.
        let set = if self.ignore_case {
            set.close_over_case(self.unicode)
        } else {
            set
        };
        self.classes.push(set);
        (self.classes.len() - 1) as u16
    }

    fn emit(&mut self, node: &Node) -> CResult<()> {
        match node {
            Node::Empty => {}
            Node::Char(c) => {
                if self.ignore_case {
                    let canon = super::charset::canonicalize(*c, self.unicode);
                    self.ops.push(Op::CharCanon(canon));
                } else {
                    self.ops.push(Op::Char(*c));
                }
            }
            Node::Class(set) => {
                let i = self.add_class(set.clone());
                self.ops.push(Op::Class(i));
            }
            Node::Any => {
                self.ops
                    .push(if self.dot_all { Op::Any } else { Op::AnyNoLine });
            }
            Node::Concat(items) => {
                for item in items {
                    self.emit(item)?;
                }
            }
            Node::Alt(branches) => self.emit_alternation(branches)?,
            Node::Group { index, node } => match index {
                Some(i) => {
                    let n = (*i * 2) as u16;
                    self.ops.push(Op::Save(n));
                    self.emit(node)?;
                    self.ops.push(Op::Save(n + 1));
                }
                None => self.emit(node)?,
            },
            Node::Repeat {
                node,
                min,
                max,
                greedy,
            } => self.emit_repeat(node, *min, *max, *greedy)?,
            Node::Look {
                node,
                behind,
                negative,
            } => {
                let at = self.here();
                self.ops.push(Op::Look {
                    negative: *negative,
                    behind: *behind,
                    end: 0,
                });
                self.emit(node)?;
                self.ops.push(Op::LookEnd);
                let end = self.here();
                if let Op::Look { end: slot, .. } = &mut self.ops[at as usize] {
                    *slot = end;
                }
            }
            Node::BackRef(n) => {
                self.ops.push(if self.ignore_case {
                    Op::BackRefCanon(*n as u16)
                } else {
                    Op::BackRef(*n as u16)
                });
            }
            Node::NamedBackRef(_) => {
                // Resolved to a numbered reference before compilation.
                return Err("unresolved named back reference".to_string());
            }
            Node::Bol => self.ops.push(Op::Bol),
            Node::Eol => self.ops.push(Op::Eol),
            Node::WordBoundary { negative } => self.ops.push(Op::WordBoundary {
                negative: *negative,
            }),
        }
        Ok(())
    }

    fn emit_alternation(&mut self, branches: &[Node]) -> CResult<()> {
        if branches.is_empty() {
            return Ok(());
        }
        if branches.len() == 1 {
            return self.emit(&branches[0]);
        }
        // Each branch but the last is guarded by a `Split` that falls through to
        // the next on failure.
        let mut jumps = Vec::new();
        let mut splits = Vec::new();
        for (i, branch) in branches.iter().enumerate() {
            let last = i + 1 == branches.len();
            let split_at = if last {
                None
            } else {
                let at = self.here();
                self.ops.push(Op::Split(0, 0));
                Some(at)
            };
            let body = self.here();
            self.emit(branch)?;
            if let Some(at) = split_at {
                let next = {
                    // Patch after the trailing jump is emitted.
                    jumps.push(self.here());
                    self.ops.push(Op::Jump(0));
                    self.here()
                };
                splits.push((at, body, next));
            }
        }
        let end = self.here();
        for (at, body, next) in splits {
            self.ops[at as usize] = Op::Split(body, next);
        }
        for at in jumps {
            self.ops[at as usize] = Op::Jump(end);
        }
        Ok(())
    }

    fn emit_repeat(
        &mut self,
        node: &Node,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    ) -> CResult<()> {
        if let Some(max) = max {
            if max > MAX_EXPANSION || min > MAX_EXPANSION {
                return Err("regular expression quantifier is too large".to_string());
            }
        } else if min > MAX_EXPANSION {
            return Err("regular expression quantifier is too large".to_string());
        }

        // Every iteration starts with the groups inside the body unset, so a
        // later repetition that skips one leaves it undefined rather than
        // holding the previous round's text.
        let inner = capture_range(node);

        // The mandatory part is simply repeated.
        for _ in 0..min {
            if let Some((from, to)) = inner {
                self.ops.push(Op::ClearCaptures(from, to));
            }
            self.emit(node)?;
        }

        match max {
            // Unbounded: a loop whose split chooses between another iteration
            // and leaving.
            None => {
                let slot = self.loop_count as u16;
                self.loop_count += 1;
                let loop_start = self.here();
                self.ops.push(Op::Split(0, 0));
                let body = self.here();
                // Record the position so an iteration that consumes nothing can
                // be detected and the loop ended rather than repeated.
                self.ops.push(Op::LoopEnter(slot));
                if let Some((from, to)) = inner {
                    self.ops.push(Op::ClearCaptures(from, to));
                }
                self.emit(node)?;
                self.ops.push(Op::LoopRepeat {
                    slot,
                    target: loop_start,
                });
                let end = self.here();
                self.ops[loop_start as usize] = if greedy {
                    Op::Split(body, end)
                } else {
                    Op::Split(end, body)
                };
            }
            Some(max) => {
                // Each optional repetition is a split that can skip the rest.
                let optional = max.saturating_sub(min);
                let mut splits = Vec::new();
                let slot = self.loop_count as u16;
                self.loop_count += 1;
                for _ in 0..optional {
                    let at = self.here();
                    self.ops.push(Op::Split(0, 0));
                    let body = self.here();
                    if let Some((from, to)) = inner {
                        self.ops.push(Op::ClearCaptures(from, to));
                    }
                    // An optional iteration that matches the empty string does
                    // not count, so the quantifier settles for fewer.
                    self.ops.push(Op::LoopEnter(slot));
                    self.emit(node)?;
                    self.ops.push(Op::LoopCheck(slot));
                    splits.push((at, body));
                }
                let end = self.here();
                for (at, body) in splits {
                    self.ops[at as usize] = if greedy {
                        Op::Split(body, end)
                    } else {
                        Op::Split(end, body)
                    };
                }
            }
        }
        Ok(())
    }

    /// The set of characters a match can begin with, when that is knowable.
    ///
    /// Used to skip start positions outright, which turns a failing search from
    /// quadratic into linear for patterns with a definite first character.
    fn compute_first_set(&mut self, node: &Node) -> Option<CharSet> {
        match node {
            Node::Char(c) => {
                let mut set = CharSet::single(*c);
                if self.ignore_case {
                    set = set.close_over_case(self.unicode);
                }
                Some(set)
            }
            Node::Class(set) => {
                let set = if self.ignore_case {
                    set.close_over_case(self.unicode)
                } else {
                    set.clone()
                };
                Some(set)
            }
            Node::Concat(items) => {
                // Skip leading assertions, which consume nothing.
                for item in items {
                    match item {
                        Node::Bol | Node::Eol | Node::WordBoundary { .. } | Node::Look { .. } => {
                            continue
                        }
                        other => return self.compute_first_set(other),
                    }
                }
                None
            }
            Node::Alt(branches) => {
                let mut set = CharSet::new();
                for b in branches {
                    set.union(&self.compute_first_set(b)?);
                }
                Some(set)
            }
            Node::Group { node, .. } => self.compute_first_set(node),
            // A repetition that may match nothing tells us nothing.
            Node::Repeat { node, min, .. } if *min >= 1 => self.compute_first_set(node),
            _ => None,
        }
    }
}

/// Replace named back references with numbered ones, now that the group names
/// are known.
pub fn resolve_named_refs(node: &mut Node, names: &[Option<JsStr>]) -> Result<(), String> {
    match node {
        Node::NamedBackRef(name) => {
            let index = names
                .iter()
                .position(|n| n.as_ref().is_some_and(|n| n.equals(name)));
            match index {
                Some(i) => *node = Node::BackRef(i),
                None => {
                    return Err(format!(
                        "invalid named reference '{}'",
                        name.to_string_lossy()
                    ))
                }
            }
            Ok(())
        }
        Node::Concat(items) | Node::Alt(items) => {
            for i in items {
                resolve_named_refs(i, names)?;
            }
            Ok(())
        }
        Node::Group { node, .. } | Node::Look { node, .. } | Node::Repeat { node, .. } => {
            resolve_named_refs(node, names)
        }
        _ => Ok(()),
    }
}

/// The capture slots a node writes, as a half-open range of save indices.
fn capture_range(node: &Node) -> Option<(u16, u16)> {
    let mut lowest = usize::MAX;
    let mut highest = 0usize;
    fn walk(node: &Node, lowest: &mut usize, highest: &mut usize) {
        match node {
            Node::Group { index, node } => {
                if let Some(i) = index {
                    *lowest = (*lowest).min(*i);
                    *highest = (*highest).max(*i);
                }
                walk(node, lowest, highest);
            }
            Node::Concat(items) | Node::Alt(items) => {
                for i in items {
                    walk(i, lowest, highest);
                }
            }
            Node::Repeat { node, .. } | Node::Look { node, .. } => walk(node, lowest, highest),
            _ => {}
        }
    }
    walk(node, &mut lowest, &mut highest);
    if lowest > highest {
        return None;
    }
    Some(((lowest * 2) as u16, (highest * 2 + 2) as u16))
}
