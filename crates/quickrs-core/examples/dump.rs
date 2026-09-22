//! Print the bytecode a snippet compiles to, for reading the shape of a loop.
//!
//!     cargo run -p quickrs-core --example dump -- 'for (var i = 0; i < n; i++) s += i'
use quickrs_core::compiler::Compiler;
use quickrs_core::lexer::Interner;
use quickrs_core::parser::Parser;

fn main() {
    let src = std::env::args().nth(1).expect("a snippet");
    let interner = Interner::new();
    let mut p = Parser::new(
        &src,
        quickrs_core::ast::SourceType::Script,
        interner.clone(),
    )
    .unwrap();
    let program = p.parse_program().unwrap();
    let mut c = Compiler::with_interner(interner);
    let bc = c.compile_program(&program).unwrap();
    fn show(bc: &quickrs_core::bytecode::FunctionBytecode, depth: usize) {
        let pad = "  ".repeat(depth);
        println!("{pad}fn {:?}", bc.name.as_ref().map(|n| n.to_string()));
        for (i, ins) in bc.code.iter().enumerate() {
            println!("{pad}  {i:4} {ins:?}");
        }
        for ch in &bc.children {
            show(ch, depth + 1);
        }
    }
    show(&bc, 0);
}
