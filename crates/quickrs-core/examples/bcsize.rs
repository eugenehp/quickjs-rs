//! Count the instructions a corpus compiles to.
//!
//!     cargo run -p quickrs-core --example bcsize -- file.js ...
use quickrs_core::bytecode::FunctionBytecode;

fn total(bc: &FunctionBytecode) -> usize {
    bc.code.len() + bc.children.iter().map(|c| total(c)).sum::<usize>()
}

fn main() {
    let (mut files, mut instrs) = (0usize, 0usize);
    for path in std::env::args().skip(1) {
        let Ok(src) = std::fs::read_to_string(&path) else {
            continue;
        };
        let interner = quickrs_core::lexer::Interner::new();
        let Ok(mut p) = quickrs_core::parser::Parser::new(
            &src,
            quickrs_core::ast::SourceType::Script,
            interner.clone(),
        ) else {
            continue;
        };
        p.set_stack_headroom(64 * 1024 * 1024);
        let Ok(program) = p.parse_program() else {
            continue;
        };
        let mut c = quickrs_core::compiler::Compiler::with_interner(interner);
        c.set_stack_headroom(64 * 1024 * 1024);
        if let Ok(bc) = c.compile_program(&program) {
            files += 1;
            instrs += total(&bc);
        }
    }
    println!("{files} files, {instrs} instructions");
}
