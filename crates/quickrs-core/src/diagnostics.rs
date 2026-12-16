use crate::bytecode::Instr;
use std::{
    cell::RefCell,
    collections::HashMap,
    mem::{discriminant, Discriminant},
};

#[derive(Default)]
struct Counts {
    events: HashMap<&'static str, u64>,
    ops: HashMap<Discriminant<Instr>, (String, u64)>,
}

thread_local! {static COUNTS:RefCell<Counts>=RefCell::default();}

pub(crate) fn charge(key: &'static str, ticks: u64) {
    COUNTS.with(|c| *c.borrow_mut().events.entry(key).or_default() += ticks);
}

/// Static instruction positions covered by register blocks and total code
/// length across the complete function tree. Does not initialize VM caches.
pub fn register_coverage(
    f: &crate::bytecode::FunctionBytecode,
    mode: crate::context::VmMode,
) -> (usize, usize) {
    let mut covered = crate::vm::registers::Program::lower(&f.code, mode)
        .map_or(0, |plan| plan.covered_positions());
    let mut total = f.code.len();
    for child in &f.children {
        let (a, b) = register_coverage(child, mode);
        covered += a;
        total += b;
    }
    (covered, total)
}

pub(crate) fn event(key: &'static str) {
    COUNTS.with(|c| *c.borrow_mut().events.entry(key).or_default() += 1);
}
pub(crate) fn opcode(op: Instr) {
    COUNTS.with(|c| {
        c.borrow_mut()
            .ops
            .entry(discriminant(&op))
            .or_insert_with(|| {
                let name = format!("{op:?}");
                (
                    name.split([' ', '('])
                        .next()
                        .unwrap_or("unknown")
                        .to_owned(),
                    0,
                )
            })
            .1 += 1;
    });
}
/// Begin a fresh diagnostic interval on the calling thread.
pub fn reset() {
    COUNTS.with(|c| *c.borrow_mut() = Counts::default());
}
/// Executed VM dispatches and semantic events on this thread.
pub fn snapshot() -> Vec<(String, u64)> {
    COUNTS.with(|c| {
        let c = c.borrow();
        let mut v: Vec<_> = c
            .events
            .iter()
            .map(|(k, n)| (format!("@{k}"), *n))
            .collect();
        v.extend(c.ops.values().cloned());
        v.sort();
        v
    })
}
