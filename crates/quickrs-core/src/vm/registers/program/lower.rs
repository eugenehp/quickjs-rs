use super::*;
use Instr::*;

// Stack height is the live interval of each expression result. Consuming
// the operands releases their slots for reuse by the result. A duplicate
// temporary would alias a live slot, so only immutable sources are duped.
#[derive(Default)]
struct Lower {
    values: Vec<R>,
    ops: Vec<Operation>,
    max_local: usize,
}
impl Lower {
    fn push(&mut self, r: R) -> Option<()> {
        if self.values.len() >= TEMPS {
            return None;
        }
        if let R::Slot(k) = r {
            self.max_local = self.max_local.max(k as usize + 1)
        }
        self.values.push(r);
        Some(())
    }
    fn emit(&mut self, op: Compute) -> Option<()> {
        let dst = self.values.len() as u8;
        self.ops.push(Operation { dst, compute: op });
        self.push(R::Temp(dst))
    }
    fn slot(&mut self, i: u16) -> R {
        self.max_local = self.max_local.max(i as usize + 1);
        R::Slot(i)
    }
    fn pop(&mut self) -> Option<R> {
        self.values.pop()
    }
    fn read(&mut self, instr: Instr) -> Option<()> {
        match instr {
            GetLocal(i) | GetLocalChecked(i) => self.push(R::Slot(i)),
            LoadArg(i) => self.push(R::Arg(i)),
            Int(i) => self.push(R::Int(i)),
            Const(i) => self.push(R::Literal(i)),
            True | False => self.push(R::Bool(matches!(instr, True))),
            Null => self.push(R::Null),
            Undefined => self.push(R::Undefined),
            GetBox(i) | GetBoxChecked(i) => self.emit(Compute::Boxed(i)),
            GetUpvalue(i) | GetUpvalueChecked(i) => self.emit(Compute::Capture(i)),
            GetLocalProp { local, key, keep } => {
                let x = self.slot(local);
                if keep {
                    self.push(x)?
                }
                self.emit(Compute::Property(x, key))
            }
            GetProp(key) => {
                let x = self.pop()?;
                self.emit(Compute::Property(x, key))
            }
            GetPropDyn => {
                let y = self.pop()?;
                let x = self.pop()?;
                self.emit(Compute::Element(x, y))
            }
            Dup => {
                let x = *self.values.last()?;
                if matches!(x, R::Temp(_)) {
                    return None;
                }
                self.push(x)
            }
            Neg | Not => {
                let x = self.pop()?;
                self.emit(if matches!(instr, Neg) {
                    Compute::Neg(x)
                } else {
                    Compute::Not(x)
                })
            }
            LocalBinOpLocal { op, left, right } => {
                let x = self.slot(left);
                let y = self.slot(right);
                self.emit(Compute::Binary(op, x, y))
            }
            LocalBinOpInt { op, left, imm } => {
                let x = self.slot(left);
                self.emit(Compute::Binary(op, x, R::Int(imm)))
            }
            BinOpLocal { op, .. } | BinOpInt { op, .. } | BinOpConst { op, .. } => {
                let x = self.pop()?;
                let y = match instr {
                    BinOpLocal { local, .. } => self.slot(local),
                    BinOpInt { imm, .. } => R::Int(imm),
                    BinOpConst { index, .. } => R::Literal(index),
                    _ => unreachable!(),
                };
                self.emit(Compute::Binary(op, x, y))
            }
            _ => {
                let y = self.pop()?;
                let x = self.pop()?;
                if let Some(op) = bin_kind(&instr) {
                    self.emit(Compute::Binary(op, x, y))
                } else {
                    self.emit(Compute::Compare(cmp_op(&instr)?, x, y))
                }
            }
        }
    }
    fn result(&self, instr: Instr) -> Option<Exit> {
        Some(match (instr, self.values.as_slice()) {
            (InitLocal(i) | SetLocal(i), [x]) => Exit::Local(i, *x),
            (InitBox(i) | SetBox(i), [x]) => Exit::Cell(i, *x),
            (SetUpvalue(i) | SetUpvalueChecked(i), [x]) => {
                Exit::Capture(i, *x, matches!(instr, SetUpvalueChecked(_)))
            }
            (Jump(t), []) => Exit::Jump(t),
            (Return, [x]) => Exit::Return(*x),
            (JumpIfFalse(target) | JumpIfTrue(target), [x]) => {
                Exit::Branch(*x, matches!(instr, JumpIfTrue(_)), target)
            }
            (
                BranchCmp {
                    op,
                    on_true,
                    target,
                },
                [x, y],
            ) => Exit::Compare(op, *x, *y, on_true, target),
            (SetProp(key), [obj, x]) => Exit::Property(*obj, key, *x),
            (SetPropDyn, [obj, key, x]) => Exit::Element(*obj, *key, *x),
            (StepLocal { local, up }, []) => Exit::Step(local, up),
            (
                BranchCmpLocals {
                    op,
                    on_true,
                    a,
                    b,
                    target,
                },
                [],
            ) => Exit::Compare(op, R::Slot(a), R::Slot(b), on_true, target),
            _ => return None,
        })
    }
}
impl Program {
    pub(crate) fn lower(code: &[Instr], mode: VmMode) -> Option<Box<Self>> {
        if mode == VmMode::Stack || code.len() < 2 || code.len() > u16::MAX as usize {
            return None;
        }
        let all = mode == VmMode::Register;
        // Avoid re-lowering small loop bodies that can already be dispatched
        // by a single backedge, and cap one-shot compilation cost.
        if !all
            && (code.len() > 1024
                || (code.len() <= 64
                    && code
                        .iter()
                        .enumerate()
                        .any(|(pc, op)| matches!(*op,Jump(dst) if (dst as usize)<pc))))
        {
            return None;
        }
        let mut edge = vec![false; code.len() + 1];
        for mut op in code.iter().copied() {
            for_each_label(&mut op, |label| {
                if let Some(s) = edge.get_mut(*label as usize) {
                    *s = true;
                }
            });
        }
        let mut out = Self {
            threaded: all,
            entries: vec![0; code.len()],
            blocks: Vec::new(),
            operations: Vec::new(),
            leaf: None,
            params: 0,
        };
        let mut scratch = Lower::default();
        let mut pc = 0;
        while let Some(BindArgument { arg, local }) = code.get(pc) {
            if *arg as usize != pc || *local != *arg || (pc != 0 && edge[pc]) {
                break;
            }
            pc += 1;
        }
        if pc > 0 {
            out.params = pc as u16;
            if pc > 2 || all {
                out.blocks.push(Block {
                    offset: 0,
                    len: 0,
                    width: 0,
                    end: pc as u32,
                    exit: Exit::Bind,
                });
                out.entries[0] = 1;
            }
        }
        while pc < code.len() {
            scratch.ops.clear();
            scratch.values.clear();
            scratch.max_local = 0;
            let mut end = pc;
            let mut exit = None;
            // Last completed expression is an optional boundary before an
            // unsupported opcode. Never include operations from a failed parse.
            let mut push = None;
            while end < code.len() && end - pc < 48 && (end == pc || !edge[end]) {
                let instr = code[end];
                if let Some(commit) = scratch.result(instr) {
                    exit = Some(commit);
                    end += 1;
                    break;
                }
                if scratch.read(instr).is_none() {
                    break;
                }
                end += 1;
                if let [x] = scratch.values.as_slice() {
                    if end - pc >= 3 && !scratch.ops.is_empty() {
                        push = Some((end, *x, scratch.ops.len()))
                    }
                }
            }
            if exit.is_none() {
                if let Some((e, r, n)) = push {
                    end = e;
                    exit = Some(Exit::Push(r));
                    scratch.ops.truncate(n);
                }
            }
            let Some(commit) = exit else {
                pc += 1;
                continue;
            };
            let leaf = pc == out.params as usize
                && matches!(commit, Exit::Return(_))
                && scratch.max_local <= pc;
            if !all
                && !leaf
                && (end - pc < 7
                    || matches!(
                        commit,
                        Exit::Push(_) | Exit::Property(..) | Exit::Element(..)
                    ))
            {
                pc += 1;
                continue;
            }
            if leaf {
                out.leaf = Some(out.blocks.len() as u16);
            }
            out.blocks.push(Block {
                offset: out.operations.len() as u32,
                len: scratch.ops.len() as u8,
                width: scratch.ops.iter().map(|op| op.dst + 1).max().unwrap_or(0),
                end: end as u32,
                exit: commit,
            });
            out.entries[pc] = out.blocks.len() as u16;
            out.operations.append(&mut scratch.ops);
            pc = end;
        }
        (!out.blocks.is_empty()).then(|| Box::new(out))
    }
}
