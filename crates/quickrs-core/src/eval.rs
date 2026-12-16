//! Evaluating source text.

use crate::ast::SourceType;
use crate::compiler::Compiler;
use crate::context::{Context, ErrorKind};
use crate::lexer::SyntaxError;
use crate::parser::Parser;
use crate::sys::prelude::*;
use crate::sys::Ptr;
use crate::value::{JsResult, Value};

/// Whether a statement list declares `arguments` as a `var` or a function.
fn declares_arguments(body: &[crate::ast::Stmt]) -> bool {
    use crate::ast::StmtKind;
    body.iter().any(|s| match &s.kind {
        StmtKind::Var { kind, decls } if !kind.is_lexical() => decls
            .iter()
            .any(|d| matches!(&d.pattern, crate::ast::Pattern::Ident(n) if n.eq_str("arguments"))),
        StmtKind::Function(f) => {
            matches!(&f.name, Some(n) if n.eq_str("arguments"))
        }
        _ => false,
    })
}

/// The 1-based column of a byte offset.
fn column_of(source: &str, offset: usize) -> usize {
    let offset = offset.min(source.len());
    let line_start = source[..offset].rfind('\n').map(|i| i + 1).unwrap_or(0);
    // Counted in characters, which is what a source position means to a reader.
    source[line_start..offset].chars().count() + 1
}

impl Context {
    /// Parse, compile and run `source` as a script.
    ///
    /// The result is the value of the last expression statement, matching what a
    /// REPL and upstream's `JS_Eval` report.
    pub fn eval(&mut self, source: &str) -> JsResult<Value> {
        self.eval_as(source, SourceType::Script)
    }

    /// Evaluate `source`, then drain the microtask queue.
    ///
    /// `eval` matches upstream's `JS_Eval` and leaves jobs queued for the host
    /// loop; this is the convenience form for callers that just want the
    /// promises to have settled before they look at the result.
    pub fn eval_and_run_jobs(&mut self, source: &str) -> JsResult<Value> {
        let v = self.eval(source)?;
        self.run_jobs()?;
        Ok(v)
    }

    /// Evaluate with an explicit source type.
    pub fn eval_as(&mut self, source: &str, source_type: SourceType) -> JsResult<Value> {
        self.eval_named(source, source_type, "<input>")
    }

    /// Compile and run `source` inside the scope `outer` describes.
    ///
    /// This is what a direct `eval` does: the code sees the caller's bindings,
    /// and assignments to them are visible when it returns.
    pub(crate) fn compile_direct_eval(
        &mut self,
        source: &str,
        outer: &[(crate::string::JsStr, crate::bytecode::BindingRole)],
        scope: crate::compiler::EnclosingCode,
    ) -> JsResult<Ptr<crate::bytecode::FunctionBytecode>> {
        let crate::compiler::EnclosingCode {
            strict,
            in_method,
            in_parameters,
            ..
        } = scope;
        let (program, direct_eval) = {
            let mut parser = Parser::new(source, SourceType::Script, self.interner.clone())
                .map_err(|e| self.syntax_error_value(e, source, "<input>"))?;
            parser.set_stack_headroom(self.stack_headroom());
            parser.inherit_context(in_method, false, strict);
            let program = parser
                .parse_program()
                .map_err(|e| self.syntax_error_value(e, source, "<input>"))?;
            (program, parser.direct_eval)
        };
        // A parameter initialiser's scope has `arguments` fixed, so evaluated
        // code may not declare it.
        if in_parameters && declares_arguments(&program.body) {
            let e = SyntaxError {
                message: "'arguments' may not be declared here".to_string(),
                line: 1,
                column: 0,
                offset: 0,
                over_stack: false,
            };
            return Err(self.syntax_error_value(e, source, "<input>"));
        }
        let mut compiler = Compiler::with_interner(self.interner.clone());
        compiler.set_stack_headroom(self.stack_headroom());
        compiler.set_source(self.intern(source));
        compiler.set_filename(self.intern("<input>"));
        compiler.vm_mode = self.vm_mode();
        compiler.set_has_direct_eval(direct_eval);
        let bytecode = compiler
            .compile_eval_program(&program, outer, scope)
            .map_err(|e| self.syntax_error_value(e, source, "<input>"))?;
        Ok(Ptr::new(bytecode))
    }

    /// Whether `source` has to be treated as a module.
    ///
    /// A file that parses as a script is one; anything that only parses with
    /// module syntax -- top-level `await`, `import`, `export` -- is not. This
    /// mirrors upstream's `JS_DetectModule`, which a host needs because the two
    /// goal symbols are not distinguishable by extension alone.
    pub fn detect_module(&mut self, source: &str) -> bool {
        let headroom = self.stack_headroom();
        let parses = |ty| {
            Parser::new(source, ty, self.interner.clone())
                .and_then(|mut p| {
                    p.set_stack_headroom(headroom);
                    p.parse_program().map(|_| ())
                })
                .is_ok()
        };
        !parses(SourceType::Script) && parses(SourceType::Module)
    }

    /// Evaluate, naming the source for error reporting.
    pub fn eval_named(
        &mut self,
        source: &str,
        source_type: SourceType,
        name: &str,
    ) -> JsResult<Value> {
        self.eval_source(source, source_type, name, false)
    }

    /// Run `source` the way an indirect `eval` does: in the global scope, but
    /// with its lexical declarations scoped to the evaluation itself.
    pub(crate) fn eval_indirect(&mut self, source: &str) -> JsResult<Value> {
        self.eval_source(source, SourceType::Script, "<input>", true)
    }

    fn eval_source(
        &mut self,
        source: &str,
        source_type: SourceType,
        name: &str,
        indirect: bool,
    ) -> JsResult<Value> {
        let (program, direct_eval) = {
            let mut parser = Parser::new(source, source_type, self.interner.clone())
                .map_err(|e| self.syntax_error_value(e, source, name))?;
            parser.set_stack_headroom(self.stack_headroom());
            let program = parser
                .parse_program()
                .map_err(|e| self.syntax_error_value(e, source, name))?;
            (program, parser.direct_eval)
        };

        let mut compiler = Compiler::with_interner(self.interner.clone());
        compiler.set_stack_headroom(self.stack_headroom());
        compiler.set_source(self.intern(source));
        compiler.set_filename(self.intern(name));
        compiler.vm_mode = self.vm_mode();
        compiler.set_has_direct_eval(direct_eval);
        let compiled = if indirect {
            compiler.compile_indirect_eval(&program)
        } else {
            compiler.compile_program(&program)
        };
        let bytecode = compiled.map_err(|e| self.syntax_error_value(e, source, name))?;

        let func = self.make_closure(Ptr::new(bytecode), Vec::new(), None);
        let global = Value::Object(self.global());
        self.call(Value::Object(func), global, &[])
    }

    /// Turn a parse or compile failure into a thrown `SyntaxError` carrying the
    /// position, so that host and script see the same diagnostic.
    ///
    /// The column is recomputed from the byte offset rather than trusted from
    /// the error, because most parse sites know the offset but not the column.
    fn syntax_error_value(&mut self, e: SyntaxError, source: &str, name: &str) -> Value {
        let column = column_of(source, e.offset);
        // The position belongs on the error, not in its message: a script that
        // compares messages should see exactly what the parser said.
        //
        // Source that nests too deeply to walk is a `RangeError`: there is
        // nothing wrong with its syntax, there is only too much of it, which
        // is what every other engine reports too.
        let kind = if e.over_stack {
            ErrorKind::Range
        } else {
            ErrorKind::Syntax
        };
        let err = self.make_error(kind, &e.message);
        if let Value::Object(o) = &err {
            let flags = crate::object::PropFlags::C_W;
            self.define_value(o, "lineNumber", Value::Int(e.line as i32), flags);
            self.define_value(o, "columnNumber", Value::Int(column as i32), flags);
            // The stack is the one place a script can read the position, which
            // is the form the conformance tests expect.
            let stack = self.build_parse_stack(name, e.line, column as u32);
            self.define_value(o, "stack", stack, flags);
        }
        err
    }

    /// Render a thrown value the way an uncaught exception is reported.
    pub fn format_exception(&mut self, err: &Value) -> String {
        // An `Error` object reports `name: message`; anything else uses
        // `ToString`, falling back to a description if that itself throws.
        match self.to_rust_string(err) {
            Ok(s) => s,
            Err(_) => "<exception>".to_string(),
        }
    }
}

#[cfg(test)]
#[allow(clippy::arc_with_non_send_sync)]
mod tests {
    use super::*;

    /// Evaluate and render the result, so tests read like a REPL transcript.
    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => match ctx.to_rust_string(&v) {
                Ok(s) => s,
                Err(_) => "<unprintable>".to_string(),
            },
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn source_too_deeply_nested_to_walk_is_refused_rather_than_fatal() {
        // Recursive descent means nesting in the source is nesting on the host
        // stack, and the tree it builds is walked by the compiler and taken
        // apart by its own drop just as recursively. Each of these used to run
        // the stack out and take the process with it.
        // A budget of its own, so the test says the same thing wherever it
        // runs: what the guard does must not depend on the host's stack.
        let mut ctx = Context::new();
        ctx.set_stack_headroom(64 * 1024);
        let mut eval = |src: &str| match ctx.eval(src) {
            Ok(v) => ctx.to_rust_string(&v).unwrap_or_else(|_| "?".into()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        };
        for (open, close) in [("(", ")"), ("[", "]"), ("{", "}"), ("[[", "]]")] {
            let src = format!("{}{}", open.repeat(20_000), close.repeat(20_000));
            let got = eval(&src);
            assert!(
                got.starts_with("Error: RangeError"),
                "{open}{close} nested deeply: {got}"
            );
        }
        // A chain of operators nests as deeply as it is long without the
        // parser recursing at all, so it is bounded separately.
        let got = eval(&format!("1{}", "+1".repeat(20_000)));
        assert!(got.starts_with("Error: RangeError"), "long chain: {got}");
        // The same, with the syntax error that stops it being compiled: what
        // is left is a tree nobody asked for, which still has to be dropped.
        let got = eval(&format!("1{} @", "+1".repeat(20_000)));
        assert!(got.starts_with("Error: "), "long chain, unparsable: {got}");
        // Ordinary nesting still parses, given room. How much a level costs
        // depends on the target and on whether the build is optimised, which
        // is the whole reason the limit is a budget rather than a number.
        let mut roomy = Context::new();
        roomy.set_stack_headroom(64 * 1024 * 1024);
        let mut eval = |src: &str| match roomy.eval(src) {
            Ok(v) => roomy.to_rust_string(&v).unwrap_or_else(|_| "?".into()),
            Err(e) => format!("Error: {}", roomy.format_exception(&e)),
        };
        assert_eq!(eval("((((((((((1))))))))))"), "1");
        assert_eq!(
            eval("var s = 0; for (var i = 0; i < 3; i++) { if (i) { s += i } } s"),
            "3"
        );
        assert_eq!(eval(&format!("1{}", "+1".repeat(50))), "51");
    }

    #[test]
    fn a_subclass_of_a_built_in_is_an_instance_of_what_it_extends() {
        // `super()` constructs the parent and takes what it made. A built-in
        // parent makes something with state no ordinary object has -- an
        // array's elements, a map's table, an error's message -- and that
        // object, not one made in advance, is the instance.
        assert_eq!(
            run("class A extends Array {} var a = new A(); a.push(1); \
                 [a.length, a instanceof A, Array.isArray(a), a[0]].join()"),
            "1,true,true,1"
        );
        assert_eq!(
            run("class M extends Map {} var m = new M([[1, 2]]); \
                 [m.get(1), m.size, m instanceof M, m instanceof Map].join()"),
            "2,1,true,true"
        );
        assert_eq!(
            run("class S extends Set {} var s = new S([1, 2]); [s.size, s instanceof S].join()"),
            "2,true"
        );
        assert_eq!(
            run("class E extends TypeError {} var e = new E('boom'); \
                 [e.message, e.name, e instanceof E, e instanceof TypeError].join()"),
            "boom,TypeError,true,true"
        );
        // A constructor of its own still runs, and `this` is what the parent
        // made rather than something made for it.
        assert_eq!(
            run(
                "class A extends Array { constructor() { super(3); this.tag = 'x' } } \
                 var a = new A(); [a.length, a.tag, Array.isArray(a)].join()"
            ),
            "3,x,true"
        );
        // And an ordinary class hierarchy is unchanged.
        assert_eq!(
            run("class A { constructor(x) { this.x = x } } \
                 class B extends A { constructor() { super(1); this.y = 2 } } \
                 var b = new B(); [b.x, b.y, b instanceof A, b instanceof B].join()"),
            "1,2,true,true"
        );
        assert_eq!(
            run("class A { m() { return 'a' } } class B extends A { m() { return super.m() + 'b' } } \
                 new B().m()"),
            "ab"
        );
        // `this` before `super()` is still a reference error.
        assert_eq!(
            run(
                "class A {} class B extends A { constructor() { try { this } catch (e) { \
                 globalThis.caught = e.constructor.name } super() } } new B(); caught"
            ),
            "ReferenceError"
        );
    }

    #[test]
    fn a_hole_in_an_array_is_not_an_element_that_is_undefined() {
        // An elision leaves no element behind: `[1, , 3]` has nothing at index
        // 1, which is a different thing from having `undefined` there. The
        // methods are divided on what to do about it, and the division is the
        // specification's, not a convenience.
        assert_eq!(run("1 in [1, , 3]"), "false");
        assert_eq!(run("Object.keys([1, , 3]).join()"), "0,2");
        assert_eq!(run("[1, , 3].length"), "3");
        assert_eq!(run("[1, , 3].hasOwnProperty(1)"), "false");
        assert_eq!(run("JSON.stringify([1, , 3])"), "[1,null,3]");
        assert_eq!(run("[1, , 3].join('-')"), "1--3");
        // Skipped by the ones that ask whether there is an element.
        assert_eq!(run("var n = 0; [1, , 3].forEach(() => n++); n"), "2");
        assert_eq!(run("[1, , 3].filter(() => true).join()"), "1,3");
        assert_eq!(run("[1, , 3].reduce((a, b) => a + b)"), "4");
        assert_eq!(run("[, ,].every(() => false)"), "true");
        assert_eq!(run("[, ,].some(() => true)"), "false");
        assert_eq!(run("[1, , 3].indexOf(undefined)"), "-1");
        assert_eq!(run("[1, , 3].lastIndexOf(undefined)"), "-1");
        // Seen as `undefined` by the ones that just read.
        assert_eq!(run("[1, , 3].includes(undefined)"), "true");
        assert_eq!(
            run("String([1, , 3].find(x => x === undefined))"),
            "undefined"
        );
        assert_eq!(run("[1, , 3].findIndex(x => x === undefined)"), "1");
        // And kept by the ones that give back an array of the same shape.
        assert_eq!(run("1 in [1, , 3].map(x => x)"), "false");
        assert_eq!(run("[1, , 3].map(x => x).length"), "3");
        assert_eq!(run("1 in [1, , 3].slice()"), "false");
        assert_eq!(run("1 in [1, , 3].concat()"), "false");
        assert_eq!(
            run("[3 in [1, 2].concat([3, , 5]), 4 in [1, 2].concat([3, , 5])].join()"),
            "false,true"
        );
        // `delete` makes one in the middle of an array that had none.
        assert_eq!(
            run("var a = [1, 2, 3]; delete a[1]; [1 in a, a.length, a.indexOf(undefined)].join()"),
            "false,3,-1"
        );
        // An array with no holes is unaffected.
        assert_eq!(
            run("var n = 0; [1, undefined, 3].forEach(() => n++); n"),
            "3"
        );
        assert_eq!(run("[1, undefined, 3].indexOf(undefined)"), "1");
        assert_eq!(run("1 in [1, undefined, 3]"), "true");
    }

    #[test]
    fn indexed_access_through_the_loop_keeps_the_conversions() {
        // Reading and writing an element by an integer index is taken by the
        // interpreter loop itself. A typed array converts, clamps and
        // truncates on the way in, and answers `undefined` past its end
        // rather than going to its prototype.
        assert_eq!(run("var a = new Uint8Array(2); a[0] = 300; a[0]"), "44");
        assert_eq!(
            run("var a = new Uint8ClampedArray(2); a[0] = 300; a[0]"),
            "255"
        );
        assert_eq!(
            run("var a = new Uint8ClampedArray(2); a[0] = -5; a[0]"),
            "0"
        );
        assert_eq!(run("var a = new Int8Array(1); a[0] = 200; a[0]"), "-56");
        assert_eq!(run("var a = new Int32Array(1); a[0] = 1.9; a[0]"), "1");
        assert_eq!(run("var a = new Int32Array(1); a[0] = -1.9; a[0]"), "-1");
        assert_eq!(
            run("var a = new Float32Array(1); a[0] = 0.1; a[0] === 0.1"),
            "false"
        );
        assert_eq!(run("var a = new Float64Array(1); a[0] = 0.1; a[0]"), "0.1");
        assert_eq!(
            run("var a = new Uint8Array(1); a[5] = 1; [a[5], a.length].join()"),
            ",1"
        );
        assert_eq!(
            run("var a = new Uint8Array(1); a[-1] = 1; [a[-1], a.length].join()"),
            ",1"
        );
        // A string that spells a number names an element even when there is
        // no such element, so it is absorbed rather than becoming a property;
        // one that is not the canonical spelling is an ordinary name.
        assert_eq!(
            run(
                "var a = new Uint8Array(1); a[1.5] = 1; a['-0'] = 2; a.NaN = 3; \
                 Object.getOwnPropertyNames(a).join()"
            ),
            "0"
        );
        assert_eq!(
            run("var a = new Uint8Array(1); a['1e21'] = 5; [a['1e21'], Object.keys(a).join()].join(' ')"),
            "5 0,1e21"
        );
        assert_eq!(run("var a = new Uint8Array(1); a[-1] = 1; String(Object.getOwnPropertyDescriptor(a, '-1'))"), "undefined");
        assert_eq!(
            run("var a = new Uint8Array(1); [-1 in a, 1.5 in a, 0 in a].join()"),
            "false,false,true"
        );
        assert_eq!(run("var a = new Uint8Array(1); delete a[-1]"), "true");
        assert_eq!(
            run(
                "var a = new Uint8Array(1); try { Object.defineProperty(a, '-1', {value: 1}) } \
                 catch (e) { e.constructor.name }"
            ),
            "TypeError"
        );
        // The value is still converted, because that is observable.
        assert_eq!(
            run("var n = 0; var a = new Uint8Array(1); a[-1] = {valueOf() { n++; return 1 }}; n"),
            "1"
        );
        assert_eq!(run("var a = new Int32Array(1); a[0] = NaN; a[0]"), "0");
        // The BigInt arrays take BigInts and refuse numbers, which is a
        // conversion the loop has to leave alone.
        assert_eq!(
            run("var a = new BigInt64Array(1); a[0] = -1n; a[0].toString()"),
            "-1"
        );
        assert_eq!(
            run("var a = new BigInt64Array(1); try { a[0] = 1 } catch (e) { e.constructor.name }"),
            "TypeError"
        );
        // A value that converts by running code still runs it.
        assert_eq!(
            run(
                "var n = 0; var a = new Int32Array(1); a[0] = {valueOf() { n++; return 7 }}; \
                 [n, a[0]].join()"
            ),
            "1,7"
        );
        assert_eq!(
            run("var a = new Int32Array(1); try { a[0] = Symbol() } catch (e) { e.constructor.name }"),
            "TypeError"
        );
        // A detached buffer reads as `undefined` and absorbs writes.
        assert_eq!(
            run(
                "var b = new ArrayBuffer(4); var a = new Int32Array(b); b.transfer(); \
                 a[0] = 1; String(a[0])"
            ),
            "undefined"
        );
        // A plain array's own elements, its holes and its prototype.
        assert_eq!(run("var a = [1, 2]; a[1] = 9; a.join()"), "1,9");
        assert_eq!(
            run(
                "Array.prototype[3] = 'p'; var a = [1]; var r = a[3]; delete Array.prototype[3]; r"
            ),
            "p"
        );
        assert_eq!(
            run("var a = [1]; a[1] = 2; [a.length, a.join()].join(' ')"),
            "2 1,2"
        );
    }

    #[test]
    fn the_fused_instructions_mean_what_the_ones_they_replace_meant() {
        // `bytecode::optimize` replaces common sequences with single
        // instructions. Each of these is a case where the replacement would be
        // wrong if it assumed the operands were ordinary numbers.
        //
        // The loop step, which is not always an integer increment.
        assert_eq!(
            run("var i = 2n; for (var k = 0; k < 3; k++) i++; i.toString()"),
            "5"
        );
        assert_eq!(run("var i = 2147483647; i++; i"), "2147483648");
        assert_eq!(run("var i = '5'; i++; [typeof i, i].join()"), "number,6");
        assert_eq!(
            run("var n = 0; var o = {valueOf() { n++; return 3 }}; var i = o; i++; [n, i].join()"),
            "1,4"
        );
        assert_eq!(run("var i = -2147483648; i--; i"), "-2147483649");
        // The fused comparison and branch, where an unordered pair makes every
        // comparison false -- so a branch must not be the negation of the one
        // it would otherwise have taken.
        assert_eq!(run("var a = NaN, b = 1; var r = []; if (!(a < b)) r.push('!<'); if (!(a >= b)) r.push('!>='); r.join()"), "!<,!>=");
        assert_eq!(run("var a = '10', b = '9'; a < b"), "true");
        assert_eq!(
            run("var a = 1, b = '1'; [a == b, a === b].join()"),
            "true,false"
        );
        assert_eq!(
            run("var n = 0; var a = {valueOf() { n++; return 1 }}, b = 2; var c = 0;                  for (var i = 0; i < 3; i++) if (a < b) c++; [n, c].join()"),
            "3,3"
        );
        // Division and remainder answer with an integer only when that is
        // what the result is: an infinity, a fraction and a negative zero all
        // have to leave the integers.
        assert_eq!(run("var a = 6, b = 3; a / b"), "2");
        assert_eq!(run("var a = 5, b = 2; a / b"), "2.5");
        assert_eq!(
            run("var a = 1, b = 0; [a / b, -a / b].join()"),
            "Infinity,-Infinity"
        );
        assert_eq!(run("var a = 0, b = 0; String(a / b)"), "NaN");
        assert_eq!(run("var a = 0, b = -1; Object.is(a / b, -0)"), "true");
        assert_eq!(run("var a = -4, b = 2; Object.is(a % b, -0)"), "true");
        assert_eq!(run("var a = -7, b = 2; a % b"), "-1");
        assert_eq!(run("var a = 7, b = -2; a % b"), "1");
        assert_eq!(run("var a = 5, b = 0; String(a % b)"), "NaN");
        assert_eq!(
            run("var a = -2147483648, b = -1; [a / b, a % b].join()"),
            "2147483648,0"
        );
        assert_eq!(run("var a = -2147483648, b = 1; a - b"), "-2147483649");
        // The fused binary operators, on operands that are not two integers.
        assert_eq!(run("var a = 2n, b = 3n; (a * b).toString()"), "6");
        assert_eq!(run("var a = 'x', b = 'y'; a + b"), "xy");
        assert_eq!(run("var a = 2147483647, b = 1; a + b"), "2147483648");
        assert_eq!(run("var a = -2147483648, b = 1; a - b"), "-2147483649");
        assert_eq!(run("var a = 100000, b = 100000; a * b"), "10000000000");
        assert_eq!(run("var a = 1, b = 0; a / b"), "Infinity");
        assert_eq!(run("var a = 7, b = 2; [a % b, a / b].join()"), "1,3.5");
        assert_eq!(
            run("var a = 2n, b = 1; try { a + b } catch (e) { e.constructor.name }"),
            "TypeError"
        );
        // A property read through a local, where a getter runs in between.
        assert_eq!(
            run("var o = {get x() { return 3 }}; var s = 0; for (var i = 0; i < 2; i++) s += o.x; s"),
            "6"
        );
        assert_eq!(
            run("var o = {n: 1, m() { return this.n }}; var s = 0;                  for (var i = 0; i < 2; i++) s += o.m(); s"),
            "2"
        );
        assert_eq!(
            run("var o = null; try { o.x } catch (e) { e.constructor.name }"),
            "TypeError"
        );
    }

    #[test]
    fn the_plain_property_paths_defer_to_the_objects_that_answer_for_themselves() {
        // Reading and writing an own data property of an ordinary object is
        // taken by a fast path that has to refuse every object which decides
        // for itself what a property means, and every property that is not a
        // plain writable value.
        //
        // Accessors, on the object and inherited.
        assert_eq!(run("var o = {get x() { return 7 }}; o.x"), "7");
        assert_eq!(
            run("var o = {set x(v) { this.seen = v }}; o.x = 3; o.seen"),
            "3"
        );
        assert_eq!(run("var o = {get x() { return 1 }}; o.x = 9; o.x"), "1");
        assert_eq!(
            run("var p = {set x(v) { this.seen = v }}; var o = Object.create(p); o.x = 4;                  [o.seen, o.hasOwnProperty('x')].join()"),
            "4,false"
        );
        // Properties that may not be written.
        assert_eq!(
            run("var o = {}; Object.defineProperty(o, 'x', {value: 1, writable: false});                  o.x = 2; o.x"),
            "1"
        );
        assert_eq!(run("'use strict'; var o = Object.freeze({x: 1}); try { o.x = 2 } catch (e) { e.constructor.name }"), "TypeError");
        assert_eq!(run("var o = Object.freeze({x: 1}); o.x = 2; o.x"), "1");
        // Objects that answer for themselves.
        assert_eq!(run("new Proxy({x: 1}, {get: () => 7}).x"), "7");
        assert_eq!(
            run("var log = []; var p = new Proxy({}, {set: (t, k, v) => (log.push(k), true)});                  p.x = 1; log.join()"),
            "x"
        );
        assert_eq!(run("var a = new Uint8Array(2); a[0] = 300; a[0]"), "44");
        assert_eq!(
            run("var a = new Uint8Array(2); a[5] = 1; a[5]"),
            "undefined"
        );
        assert_eq!(
            run("var s = new String('ab'); [s[0], s.length].join()"),
            "a,2"
        );
        // An array's length and its elements, which are not in the map.
        assert_eq!(run("var a = [1, 2]; a.length = 1; a.join()"), "1");
        assert_eq!(run("var a = [1]; a[3] = 4; [a.length, a[1]].join()"), "4,");
        assert_eq!(run("var a = [1, 2]; a[1] = 9; a.join()"), "1,9");
        assert_eq!(run("var a = Object.freeze([1]); a[0] = 2; a[0]"), "1");
        // Inherited values are not own values.
        assert_eq!(
            run("var o = Object.create({x: 5}); [o.x, o.hasOwnProperty('x')].join()"),
            "5,false"
        );
        assert_eq!(
            run("var o = Object.create({x: 5}); o.x = 6; [o.x, Object.getPrototypeOf(o).x].join()"),
            "6,5"
        );
        // A `Reflect.set` with a different receiver must not take the path
        // that assumes the target and the receiver are the same object.
        assert_eq!(
            run("var t = {x: 1}; var r = {}; Reflect.set(t, 'x', 9, r); [t.x, r.x].join()"),
            "1,9"
        );
    }

    #[test]
    fn an_assignment_evaluates_its_target_before_its_value_and_only_once() {
        // `a[k] = v` evaluates `a`, then `k`, then `v`. Emitting the store
        // after the value made it tempting to compile the key there too, which
        // both reordered it and, for a compound assignment that had already
        // evaluated it once, ran its side effects twice.
        assert_eq!(
            run("var l = []; var a = []; a[(l.push('k'), 0)] = (l.push('v'), 1); l.join()"),
            "k,v"
        );
        assert_eq!(
            run("var l = []; var a = [0]; a[(l.push('k'), 0)] += (l.push('v'), 1); l.join()"),
            "k,v"
        );
        assert_eq!(
            run("var n = 0; var a = [1]; a[(n++, 0)] += 1; n"),
            "1",
            "a compound assignment evaluates its key once"
        );
        assert_eq!(run("var n = 0; var a = [1]; a[(n++, 0)]++; n"), "1");
        assert_eq!(run("var n = 0; var a = [1]; ++a[(n++, 0)]; n"), "1");
        // The values themselves, which the reordering also has to preserve.
        assert_eq!(run("var a = [1]; a[0] = 7"), "7");
        assert_eq!(run("var a = [1]; a[0] += 2"), "3");
        assert_eq!(
            run("var a = [1]; [a[0]++, a[0], ++a[0], a[0]].join()"),
            "1,2,3,3"
        );
        assert_eq!(
            run("var o = {x: 1}; [o.x++, o.x, ++o.x, o.x].join()"),
            "1,2,3,3"
        );
        assert_eq!(run("var o = {x: 1}; o.x = 9"), "9");
        assert_eq!(run("var o = {x: 1}; o['x'] ||= 5, o.x"), "1");
        assert_eq!(run("var o = {}; o['x'] ??= 5, o.x"), "5");
        assert_eq!(
            run(
                "class C { #n = 1; bump() { return [this.#n++, this.#n, ++this.#n] } }\
                 new C().bump().join()"
            ),
            "1,2,3"
        );
        assert_eq!(
            run(
                "class A { get x() { return 1 } set x(v) { this.seen = v } }\
                 class B extends A { go() { super.x = 4; super['x'] += 1; return this.seen } }\
                 new B().go()"
            ),
            "2"
        );
    }

    #[test]
    fn an_over_long_string_is_refused_before_it_is_built() {
        // Each of these would otherwise reserve gigabytes, so the check has to
        // come before the allocation rather than after it.
        assert!(run("''.padEnd(2147483620, '0')").starts_with("Error: RangeError"));
        assert!(run("''.padStart(2147483620, '0')").starts_with("Error: RangeError"));
        assert!(run("'ab'.repeat(2000000000)").starts_with("Error: RangeError"));
        // An empty filler answers without consulting the length at all.
        assert_eq!(run("'abc'.padStart(Infinity, '')"), "abc");
        assert_eq!(run("'a'.padEnd(5, '-')"), "a----");
        assert_eq!(run("'ab'.repeat(3)"), "ababab");
    }

    #[test]
    fn recursion_through_a_wide_frame_stops_sooner() {
        // A frame with a thousand arguments must run out of depth at about the
        // same amount of memory a small one would, not a thousand times as
        // much. Both end in a RangeError; what matters is that the wide one
        // does so after far fewer frames.
        let wide = r#"
            var depth = 0;
            var args = Array(512).fill('0').join(',');
            var f = Function('return function f() { depth++; f(' + args + '); }')();
            try { f() } catch (e) { }
            depth
        "#;
        let narrow = "var d = 0; function g() { d++; g() } try { g() } catch (e) {} d";
        let wide: u64 = run(wide).parse().expect("a depth count");
        let narrow: u64 = run(narrow).parse().expect("a depth count");
        assert!(wide < narrow / 4, "wide {wide} narrow {narrow}");
        assert!(wide >= 64, "at least a little recursion is always allowed");
    }

    #[test]
    fn a_shared_array_buffer_grows_without_moving() {
        // The region is reserved at its maximum, so a view keeps working and
        // the bytes already written stay put.
        assert_eq!(
            run("var g = new SharedArrayBuffer(8, {maxByteLength: 32});\
                 var v = new Uint8Array(g); v[0] = 9; g.grow(24);\
                 [g.byteLength, v.length, v[0], v[23]].join(',')"),
            "24,24,9,0"
        );
        assert_eq!(
            run("new SharedArrayBuffer(8, {maxByteLength: 32}).growable"),
            "true"
        );
        // Growing is one-way, and never past the maximum.
        assert!(run(
            "var g = new SharedArrayBuffer(8, {maxByteLength: 32}); g.grow(16); g.grow(8)"
        )
        .starts_with("Error: RangeError"));
        assert!(
            run("new SharedArrayBuffer(8, {maxByteLength: 32}).grow(64)")
                .starts_with("Error: RangeError")
        );
        // The two spellings do not cross over.
        assert_eq!(run("typeof new SharedArrayBuffer(8).resize"), "undefined");
        assert_eq!(run("typeof new ArrayBuffer(8).grow"), "undefined");
    }

    #[test]
    fn transfer_keeps_or_drops_resizability() {
        // `transfer` carries the maximum across; `transferToFixedLength` does
        // not, and `transferToImmutable` takes a length like the others.
        assert_eq!(
            run("new ArrayBuffer(8, {maxByteLength: 32}).transfer().resizable"),
            "true"
        );
        assert_eq!(
            run("new ArrayBuffer(8, {maxByteLength: 32}).transferToFixedLength().resizable"),
            "false"
        );
        assert_eq!(
            run("new ArrayBuffer(8).transferToImmutable(16).byteLength"),
            "16"
        );
        assert_eq!(
            run("new ArrayBuffer(8).transferToImmutable().immutable"),
            "true"
        );
        // The source is detached either way.
        assert_eq!(
            run("var a = new ArrayBuffer(8); a.transferToFixedLength(); a.detached"),
            "true"
        );
    }

    #[test]
    fn a_sort_that_could_not_finish_is_refused() {
        // Copying a gigabyte of `Uint8` into words would need sixteen, so the
        // length is rejected before anything is reserved. An allocation the
        // engine will not make is an `InternalError`, as it is upstream.
        assert_eq!(
            run("new Uint8Array(new ArrayBuffer(0x40000010)).sort((a, b) => a - b)"),
            "Error: InternalError: out of memory",
        );
        assert_eq!(
            run("new Uint8Array([3, 1, 2]).sort((a, b) => a - b).join(',')"),
            "1,2,3"
        );
    }

    #[test]
    fn an_interruption_cannot_be_caught() {
        use crate::context::InterruptHandler;

        /// Stops the run after the handler has been asked a few times.
        struct After(u32);
        impl InterruptHandler for After {
            fn should_interrupt(&mut self) -> bool {
                self.0 = self.0.saturating_sub(1);
                self.0 == 0
            }
        }

        let mut ctx = Context::new();
        ctx.set_interrupt_handler(Some(Box::new(After(3))));
        // The `catch` must not be able to keep the loop alive.
        let e = ctx
            .eval("try { for (;;) {} } catch (e) { 'caught' } 'finished'")
            .expect_err("the interruption escapes");
        assert!(ctx.format_exception(&e).contains("interrupted"));
    }

    #[test]
    fn a_raw_realm_has_nothing_on_its_global() {
        // Objects can still be made and functions called -- the prototype
        // roots are there -- but a script sees no bindings at all.
        let mut ctx = Context::new_raw();
        assert!(ctx.eval("globalThis").is_err());
        assert!(ctx.eval("Object").is_err());
        // A `var` and a function declaration still work: they put their name
        // on the global object rather than reading one off it.
        assert!(ctx.eval("var x = 42; function f() {}").is_ok());
        assert_eq!(
            ctx.eval("x").and_then(|v| ctx.to_rust_string(&v)).unwrap(),
            "42"
        );

        // Filling the realm in afterwards gives an ordinary one.
        ctx.add_intrinsic_base_objects();
        assert_eq!(
            ctx.eval("typeof globalThis")
                .and_then(|v| ctx.to_rust_string(&v))
                .unwrap(),
            "object"
        );
        assert_eq!(
            ctx.eval("[3, 1, 2].sort().join(',')")
                .and_then(|v| ctx.to_rust_string(&v))
                .unwrap(),
            "1,2,3"
        );
    }

    #[test]
    fn a_host_promise_hook_sees_each_stage() {
        use crate::context::{PromiseHook, PromiseStage};
        use crate::gc::Gc;
        use crate::object::JsObject;
        use crate::sys::Ptr;
        use core::cell::RefCell;

        /// Records what happened, and whether a `then` named its parent.
        #[derive(Default)]
        struct Seen {
            init: usize,
            resolve: usize,
            with_parent: usize,
        }
        struct Watch(Ptr<RefCell<Seen>>);
        impl PromiseHook for Watch {
            fn on_promise(
                &mut self,
                _ctx: &mut Context,
                stage: PromiseStage,
                _promise: &Gc<JsObject>,
                parent: Option<&Gc<JsObject>>,
            ) {
                let mut seen = self.0.borrow_mut();
                match stage {
                    PromiseStage::Init => seen.init += 1,
                    PromiseStage::Resolve => seen.resolve += 1,
                    _ => {}
                }
                if parent.is_some() {
                    seen.with_parent += 1;
                }
            }
        }

        let seen: Ptr<RefCell<Seen>> = Ptr::new(RefCell::new(Seen::default()));
        let mut ctx = Context::new();
        ctx.set_promise_hook(Some(Box::new(Watch(seen.clone()))));
        ctx.eval("var p = Promise.resolve(1); p.then(() => {})")
            .expect("the promises are built");

        let seen = seen.borrow();
        // `Promise.resolve` makes one and `then` makes another, which names
        // the first as its parent. A rejection is not a resolution, so only
        // the fulfilled one is counted there.
        assert_eq!(seen.init, 2, "one per promise");
        assert_eq!(seen.with_parent, 1, "only the derived one has a parent");
        assert!(seen.resolve >= 1);
    }

    #[test]
    fn an_unhandled_rejection_is_reported_once() {
        use crate::context::RejectionTracker;
        use crate::gc::Gc;
        use crate::object::JsObject;
        use crate::sys::Ptr;
        use core::cell::RefCell;

        struct Count(Ptr<RefCell<(usize, usize)>>);
        impl RejectionTracker for Count {
            fn on_rejection(
                &mut self,
                _ctx: &mut Context,
                _promise: &Gc<JsObject>,
                _reason: &Value,
                is_handled: bool,
            ) {
                let mut c = self.0.borrow_mut();
                if is_handled {
                    c.1 += 1;
                } else {
                    c.0 += 1;
                }
            }
        }

        let counts: Ptr<RefCell<(usize, usize)>> = Ptr::new(RefCell::new((0, 0)));
        let mut ctx = Context::new();
        ctx.set_rejection_tracker(Some(Box::new(Count(counts.clone()))));
        // Nothing is waiting for it, so the host hears about it at once.
        ctx.eval("var p = Promise.reject(1)").expect("it rejects");
        assert_eq!(*counts.borrow(), (1, 0));
        // Attaching a handler takes the report back, exactly once.
        ctx.eval("p.catch(() => {})").expect("a handler attaches");
        assert_eq!(*counts.borrow(), (1, 1));
        ctx.eval("p.catch(() => {})").expect("a second handler");
        assert_eq!(*counts.borrow(), (1, 1));
    }

    #[test]
    fn a_private_symbol_is_invisible_to_enumeration() {
        let mut ctx = Context::new();
        let sym = crate::symbol::new_private(Some(ctx.intern("hidden")));
        let obj = ctx.new_object();
        ctx.define_own(
            &obj,
            crate::value::PropKey::Sym(sym),
            crate::object::Property::data(Value::Int(1), crate::object::PropFlags::C_W_E),
        );
        let global = ctx.global();
        ctx.define_value(
            &global,
            "o",
            Value::Object(obj),
            crate::object::PropFlags::C_W_E,
        );
        assert_eq!(
            ctx.eval("Object.getOwnPropertySymbols(o).length")
                .and_then(|v| ctx.to_rust_string(&v))
                .unwrap(),
            "0"
        );
        assert_eq!(
            ctx.eval("Reflect.ownKeys(o).length")
                .and_then(|v| ctx.to_rust_string(&v))
                .unwrap(),
            "0"
        );
    }

    #[test]
    fn a_growable_shared_buffer_can_be_held_back() {
        // The engine reserves the region itself, so growth works out of the
        // box; an embedder whose agents share memory another way can wait for
        // its own allocator first.
        let mut ctx = Context::new();
        assert_eq!(
            ctx.eval("new SharedArrayBuffer(16, {maxByteLength: 64}).maxByteLength")
                .and_then(|v| ctx.to_rust_string(&v))
                .unwrap(),
            "64"
        );
        ctx.set_growable_shared_allowed(false);
        assert!(ctx
            .eval("new SharedArrayBuffer(16, {maxByteLength: 64})")
            .is_err());
        // Room it does not have to reserve is still fine, and so is a plain
        // shared buffer.
        assert!(ctx
            .eval("new SharedArrayBuffer(16, {maxByteLength: 16})")
            .is_ok());
        assert!(ctx.eval("new SharedArrayBuffer(16)").is_ok());
    }

    #[test]
    fn arithmetic_and_precedence() {
        assert_eq!(run("1 + 2 * 3"), "7");
        assert_eq!(run("(1 + 2) * 3"), "9");
        assert_eq!(run("2 ** 3 ** 2"), "512");
        assert_eq!(run("7 / 2"), "3.5");
        assert_eq!(run("7 % 3"), "1");
        assert_eq!(run("-7 % 3"), "-1");
        assert_eq!(run("1 / 0"), "Infinity");
        assert_eq!(run("0 / 0"), "NaN");
        assert_eq!(run("0.1 + 0.2"), "0.30000000000000004");
    }

    #[test]
    fn string_concatenation_and_coercion() {
        assert_eq!(run("'a' + 'b'"), "ab");
        assert_eq!(run("1 + '2'"), "12");
        assert_eq!(run("'3' * '4'"), "12");
        assert_eq!(run("1 + null"), "1");
        assert_eq!(run("1 + undefined"), "NaN");
    }

    #[test]
    fn variables_and_scoping() {
        assert_eq!(run("var a = 1; a + 1"), "2");
        assert_eq!(run("let a = 1; { let a = 2; } a"), "1");
        assert_eq!(run("let a = 1; { a = 2; } a"), "2");
        assert_eq!(run("const a = 5; a"), "5");
        assert!(run("{ x; let x = 1; }").contains("before it is initialised"));
        assert!(run("nope").contains("not defined"));
    }

    #[test]
    fn control_flow() {
        assert_eq!(run("var a = 0; if (1) a = 1; else a = 2; a"), "1");
        assert_eq!(run("var a = 0; if (0) a = 1; else a = 2; a"), "2");
        assert_eq!(
            run("var s = 0; for (var i = 0; i < 5; i++) s += i; s"),
            "10"
        );
        assert_eq!(
            run("var s = 0, i = 0; while (i < 5) { s += i; i++; } s"),
            "10"
        );
        assert_eq!(
            run("var s = 0, i = 0; do { s += i; i++; } while (i < 5); s"),
            "10"
        );
        assert_eq!(
            run("var s = 0; for (var i = 0; i < 10; i++) { if (i === 5) break; s += i; } s"),
            "10"
        );
        assert_eq!(
            run("var s = 0; for (var i = 0; i < 5; i++) { if (i === 2) continue; s += i; } s"),
            "8"
        );
        assert_eq!(
            run("var r = ''; switch (2) { case 1: r = 'one'; break; case 2: r = 'two'; break; default: r = 'other'; } r"),
            "two"
        );
        assert_eq!(
            run("var r = ''; switch (9) { case 1: r = 'one'; break; default: r = 'other'; } r"),
            "other"
        );
        // Fallthrough without a `break`.
        assert_eq!(
            run("var r = ''; switch (1) { case 1: r += 'a'; case 2: r += 'b'; break; case 3: r += 'c'; } r"),
            "ab"
        );
    }

    #[test]
    fn labelled_break_and_continue() {
        assert_eq!(
            run("var n = 0; outer: for (var i = 0; i < 3; i++) { for (var j = 0; j < 3; j++) { if (j === 1) continue outer; n++; } } n"),
            "3"
        );
        assert_eq!(
            run("var n = 0; outer: for (var i = 0; i < 3; i++) { for (var j = 0; j < 3; j++) { if (i === 1) break outer; n++; } } n"),
            "3"
        );
    }

    #[test]
    fn functions_and_closures() {
        assert_eq!(run("function f(a, b) { return a + b; } f(1, 2)"), "3");
        assert_eq!(run("var f = function (a) { return a * 2; }; f(21)"), "42");
        assert_eq!(run("var f = a => a * 2; f(21)"), "42");
        assert_eq!(run("(function () { return 7; })()"), "7");
        assert_eq!(run("f(); function f() { return 1; } 'ok'"), "ok");
        assert_eq!(
            run("function counter() { var n = 0; return function () { return ++n; }; } var c = counter(); c(); c(); c()"),
            "3"
        );
        assert_eq!(
            run("function mk() { var n = 0; return [function () { n++; }, function () { return n; }]; } var p = mk(); p[0](); p[0](); p[1]()"),
            "2"
        );
    }

    #[test]
    fn arrow_functions_capture_this_lexically() {
        assert_eq!(
            run("var o = {v: 7, m: function () { var f = () => this.v; return f(); }}; o.m()"),
            "7"
        );
        // An ordinary nested function does not.
        assert_eq!(
            run("var o = {v: 7, m: function () { var f = function () { return typeof this; }; return f(); }}; o.m()"),
            "object"
        );
    }

    #[test]
    fn each_loop_iteration_gets_its_own_let_binding() {
        assert_eq!(
            run("var fs = []; for (let i = 0; i < 3; i++) fs[fs.length] = function () { return i; }; fs[0]() + ',' + fs[1]() + ',' + fs[2]()"),
            "0,1,2"
        );
        assert_eq!(
            run("var fs = []; for (var i = 0; i < 3; i++) fs[fs.length] = function () { return i; }; fs[0]() + ',' + fs[1]() + ',' + fs[2]()"),
            "3,3,3"
        );
    }

    #[test]
    fn objects_and_property_access() {
        assert_eq!(run("var o = {a: 1, b: 2}; o.a + o.b"), "3");
        assert_eq!(run("var o = {}; o.x = 5; o.x"), "5");
        assert_eq!(run("var o = {a: 1}; o['a']"), "1");
        assert_eq!(run("var k = 'a'; var o = {[k]: 9}; o.a"), "9");
        assert_eq!(run("var o = {a: 1}; 'a' in o"), "true");
        assert_eq!(run("var o = {a: 1}; delete o.a; 'a' in o"), "false");
        assert_eq!(run("var o = {a: 1}; o.missing"), "undefined");
        assert_eq!(run("var a = 3; var o = {a}; o.a"), "3");
        assert_eq!(run("var o = {...{a: 1}, b: 2}; o.a + o.b"), "3");
    }

    #[test]
    fn accessors() {
        assert_eq!(run("var o = {get x() { return 42; }}; o.x"), "42");
        assert_eq!(
            run("var o = {_v: 0, get x() { return this._v; }, set x(v) { this._v = v * 2; }}; o.x = 5; o.x"),
            "10"
        );
    }

    #[test]
    fn arrays() {
        assert_eq!(run("var a = [1, 2, 3]; a[0] + a[2]"), "4");
        assert_eq!(run("[1,2,3].length"), "3");
        assert_eq!(run("var a = []; a[0] = 7; a.length"), "1");
        assert_eq!(run("var a = [1,2,3]; a.length = 1; a.length"), "1");
        assert_eq!(run("var s = 0; for (var v of [1,2,3]) s += v; s"), "6");
        assert_eq!(run("[...[1,2], 3].length"), "3");
    }

    #[test]
    fn for_in_enumerates_string_keys() {
        assert_eq!(
            run("var o = {a: 1, b: 2}; var out = ''; for (var k in o) out += k; out"),
            "ab"
        );
        assert_eq!(run("var n = 0; for (var k in null) n++; n"), "0");
    }

    #[test]
    fn exceptions() {
        assert_eq!(run("var r; try { throw 7; } catch (e) { r = e; } r"), "7");
        assert_eq!(
            run("var r = 0; try { throw 1; } catch (e) { r = 1; } finally { r += 10; } r"),
            "11"
        );
        assert_eq!(
            run("var r = 0; try { r = 1; } finally { r += 10; } r"),
            "11"
        );
        assert_eq!(
            run("var r; try { null.x; } catch (e) { r = 'caught'; } r"),
            "caught"
        );
        // An exception thrown inside a called function unwinds to the caller.
        assert_eq!(
            run("function f() { throw 'boom'; } var r; try { f(); } catch (e) { r = e; } r"),
            "boom"
        );
    }

    #[test]
    fn equality_and_comparison() {
        assert_eq!(run("1 == '1'"), "true");
        assert_eq!(run("1 === '1'"), "false");
        assert_eq!(run("null == undefined"), "true");
        assert_eq!(run("null === undefined"), "false");
        assert_eq!(run("NaN === NaN"), "false");
        assert_eq!(run("'a' < 'b'"), "true");
        assert_eq!(run("2 < 10"), "true");
        assert_eq!(run("'2' < '10'"), "false");
        assert_eq!(run("0 == -0"), "true");
    }

    #[test]
    fn logical_operators_short_circuit() {
        assert_eq!(run("0 || 'd'"), "d");
        assert_eq!(run("1 || 'd'"), "1");
        assert_eq!(run("0 && 'd'"), "0");
        assert_eq!(run("1 && 'd'"), "d");
        assert_eq!(run("null ?? 'd'"), "d");
        assert_eq!(run("0 ?? 'd'"), "0");
        assert_eq!(run("var n = 0; false && (n = 1); n"), "0");
        assert_eq!(run("var n = 0; true || (n = 1); n"), "0");
    }

    #[test]
    fn typeof_never_throws_for_an_undeclared_name() {
        assert_eq!(run("typeof undeclaredThing"), "undefined");
        assert_eq!(run("typeof 1"), "number");
        assert_eq!(run("typeof 'a'"), "string");
        assert_eq!(run("typeof true"), "boolean");
        assert_eq!(run("typeof undefined"), "undefined");
        assert_eq!(run("typeof null"), "object");
        assert_eq!(run("typeof {}"), "object");
        assert_eq!(run("typeof function () {}"), "function");
        assert_eq!(run("typeof 1n"), "bigint");
    }

    #[test]
    fn increment_and_compound_assignment() {
        assert_eq!(run("var a = 1; a++; a"), "2");
        assert_eq!(run("var a = 1; var b = a++; b"), "1");
        assert_eq!(run("var a = 1; var b = ++a; b"), "2");
        assert_eq!(run("var a = 5; a -= 2; a"), "3");
        assert_eq!(run("var a = 5; a *= 2; a"), "10");
        assert_eq!(run("var o = {n: 1}; o.n++; o.n"), "2");
        assert_eq!(run("var a = null; a ??= 3; a"), "3");
        assert_eq!(run("var a = 1; a ||= 3; a"), "1");
    }

    #[test]
    fn templates() {
        assert_eq!(run("`abc`"), "abc");
        assert_eq!(run("var x = 2; `a${x}b`"), "a2b");
        assert_eq!(run("`${1}${2}`"), "12");
    }

    #[test]
    fn destructuring() {
        assert_eq!(run("var [a, b] = [1, 2]; a + b"), "3");
        assert_eq!(run("var [a, , c] = [1, 2, 3]; a + c"), "4");
        assert_eq!(run("var {a, b} = {a: 1, b: 2}; a + b"), "3");
        assert_eq!(run("var {a: x} = {a: 7}; x"), "7");
        assert_eq!(run("var [a = 5] = []; a"), "5");
        assert_eq!(run("var {a = 5} = {}; a"), "5");
        assert_eq!(run("var [a, ...r] = [1, 2, 3]; r.length"), "2");
    }

    #[test]
    fn bigint_arithmetic() {
        assert_eq!(run("1n + 2n"), "3");
        assert_eq!(run("2n ** 64n"), "18446744073709551616");
        assert_eq!(run("10n / 3n"), "3");
        assert!(run("1n + 1").contains("BigInt"));
    }

    #[test]
    fn constructors() {
        assert_eq!(run("function F() {} var f = new F(); typeof f"), "object");
        assert_eq!(
            run("function F() { this.x = 1; } var f = new F(); f.x"),
            "1"
        );
        assert_eq!(
            run("function F() { return {y: 2}; } var f = new F(); f.y"),
            "2"
        );
        assert_eq!(
            run("function F() {} F.prototype.m = function () { return 5; }; new F().m()"),
            "5"
        );
    }

    #[test]
    fn recursion_is_bounded_rather_than_crashing() {
        let out = run("function f() { return f(); } f()");
        assert!(
            out.contains("call stack"),
            "runaway recursion should be a catchable error, got: {out}"
        );
    }

    #[test]
    fn syntax_errors_are_reported_as_thrown_values() {
        assert!(run("var = ;").contains("Error"));
        assert!(run("function () {}").contains("Error"));
    }

    #[test]
    fn global_functions_are_available() {
        assert_eq!(run("parseInt('42px')"), "42");
        assert_eq!(run("parseInt('ff', 16)"), "255");
        assert_eq!(run("parseFloat('3.14abc')"), "3.14");
        assert_eq!(run("isNaN('x')"), "true");
        assert_eq!(run("isFinite(1/0)"), "false");
        assert_eq!(run("typeof globalThis"), "object");
    }
}

#[cfg(test)]
mod builtin_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn object_prototype_methods() {
        assert_eq!(run("({}).toString()"), "[object Object]");
        assert_eq!(run("[].toString()"), "");
        assert_eq!(run("({a:1}).hasOwnProperty('a')"), "true");
        assert_eq!(run("({a:1}).hasOwnProperty('b')"), "false");
        assert_eq!(run("({a:1}).propertyIsEnumerable('a')"), "true");
        assert_eq!(run("Object.prototype.isPrototypeOf({})"), "true");
        assert_eq!(run("({}).valueOf() !== null"), "true");
    }

    #[test]
    fn object_statics() {
        assert_eq!(run("Object.keys({a:1, b:2}).join(',')"), "a,b");
        assert_eq!(run("Object.values({a:1, b:2}).join(',')"), "1,2");
        assert_eq!(run("Object.entries({a:1})[0].join(':')"), "a:1");
        assert_eq!(run("Object.assign({}, {a:1}, {b:2}).b"), "2");
        assert_eq!(run("Object.create(null).toString"), "undefined");
        assert_eq!(run("Object.getPrototypeOf([]) === Array.prototype"), "true");
        assert_eq!(run("Object.is(NaN, NaN)"), "true");
        assert_eq!(run("Object.is(0, -0)"), "false");
        assert_eq!(run("Object.fromEntries([['a', 1]]).a"), "1");
    }

    #[test]
    fn define_property_controls_attributes() {
        assert_eq!(
            run("var o = {}; Object.defineProperty(o, 'x', {value: 1}); o.x"),
            "1"
        );
        // Without `enumerable: true` the property is hidden from `Object.keys`.
        assert_eq!(
            run("var o = {}; Object.defineProperty(o, 'x', {value: 1}); Object.keys(o).length"),
            "0"
        );
        // Without `writable: true` the assignment is silently ignored.
        assert_eq!(
            run("var o = {}; Object.defineProperty(o, 'x', {value: 1}); o.x = 2; o.x"),
            "1"
        );
        assert_eq!(
            run("var o = {}; Object.defineProperty(o, 'x', {get: function () { return 9; }}); o.x"),
            "9"
        );
        assert_eq!(
            run("var o = {a:1}; Object.getOwnPropertyDescriptor(o, 'a').writable"),
            "true"
        );
    }

    #[test]
    fn freeze_and_seal() {
        assert_eq!(run("var o = Object.freeze({a:1}); o.a = 2; o.a"), "1");
        assert_eq!(run("Object.isFrozen(Object.freeze({a:1}))"), "true");
        assert_eq!(run("Object.isFrozen({a:1})"), "false");
        assert_eq!(run("Object.isSealed(Object.seal({a:1}))"), "true");
        // A sealed object still allows writes to existing properties.
        assert_eq!(run("var o = Object.seal({a:1}); o.a = 2; o.a"), "2");
        assert_eq!(
            run("var o = Object.preventExtensions({}); o.x = 1; o.x"),
            "undefined"
        );
        assert_eq!(run("Object.isExtensible({})"), "true");
    }

    #[test]
    fn function_prototype_methods() {
        assert_eq!(
            run("function f(a) { return this.v + a; } f.call({v: 1}, 2)"),
            "3"
        );
        assert_eq!(
            run("function f(a, b) { return a + b; } f.apply(null, [1, 2])"),
            "3"
        );
        assert_eq!(
            run("function f(a, b) { return a + b; } f.bind(null, 1)(2)"),
            "3"
        );
        assert_eq!(run("function f() { return this.v; } f.bind({v: 7})()"), "7");
        assert_eq!(run("function f(a, b, c) {} f.bind(null, 1).length"), "2");
        assert_eq!(run("function f() {} f.bind(null).name"), "bound f");
        assert_eq!(run("function f(a, b) {} f.length"), "2");
        assert_eq!(run("function foo() {} foo.name"), "foo");
        assert_eq!(run("(function () {}).name"), "");
        assert_eq!(run("var g = function () {}; g.name"), "g");
        assert_eq!(run("var h = () => {}; h.name"), "h");
    }

    #[test]
    fn array_mutators() {
        assert_eq!(run("var a = [1,2]; a.push(3); a.join(',')"), "1,2,3");
        assert_eq!(run("var a = [1,2]; a.push(3)"), "3");
        assert_eq!(run("var a = [1,2,3]; a.pop()"), "3");
        assert_eq!(run("var a = [1,2,3]; a.pop(); a.length"), "2");
        assert_eq!(run("[].pop()"), "undefined");
        assert_eq!(run("var a = [1,2,3]; a.shift()"), "1");
        assert_eq!(run("var a = [1,2,3]; a.shift(); a.join(',')"), "2,3");
        assert_eq!(run("var a = [2,3]; a.unshift(1); a.join(',')"), "1,2,3");
        assert_eq!(run("var a = [1,2,3]; a.reverse().join(',')"), "3,2,1");
        assert_eq!(run("[1,2,3,4].splice(1, 2).join(',')"), "2,3");
        assert_eq!(run("var a = [1,2,3,4]; a.splice(1, 2); a.join(',')"), "1,4");
        assert_eq!(
            run("var a = [1,2,3]; a.splice(1, 0, 9); a.join(',')"),
            "1,9,2,3"
        );
        assert_eq!(run("[1,2,3].fill(0).join(',')"), "0,0,0");
        assert_eq!(run("[1,2,3].fill(0, 1).join(',')"), "1,0,0");
    }

    #[test]
    fn array_accessors() {
        assert_eq!(run("[1,2,3].slice(1).join(',')"), "2,3");
        assert_eq!(run("[1,2,3].slice(-2).join(',')"), "2,3");
        assert_eq!(run("[1,2,3].slice(0, -1).join(',')"), "1,2");
        assert_eq!(run("[1,2].concat([3,4], 5).join(',')"), "1,2,3,4,5");
        assert_eq!(run("[1,2,3].join('-')"), "1-2-3");
        assert_eq!(run("[null, undefined, 1].join(',')"), ",,1");
        assert_eq!(run("[1,2,3].indexOf(2)"), "1");
        assert_eq!(run("[1,2,3].indexOf(9)"), "-1");
        assert_eq!(run("[1,2,1].lastIndexOf(1)"), "2");
        assert_eq!(run("[NaN].indexOf(NaN)"), "-1");
        assert_eq!(run("[NaN].includes(NaN)"), "true");
        assert_eq!(run("[1,2,3].at(-1)"), "3");
        assert_eq!(run("[1,[2,[3]]].flat().length"), "3");
        assert_eq!(run("[1,[2,[3]]].flat(2).join(',')"), "1,2,3");
    }

    #[test]
    fn array_iteration_methods() {
        assert_eq!(
            run("[1,2,3].map(function (x) { return x * 2; }).join(',')"),
            "2,4,6"
        );
        assert_eq!(
            run("[1,2,3,4].filter(function (x) { return x % 2 === 0; }).join(',')"),
            "2,4"
        );
        assert_eq!(
            run("var s = 0; [1,2,3].forEach(function (x) { s += x; }); s"),
            "6"
        );
        assert_eq!(
            run("[1,2,3].reduce(function (a, b) { return a + b; })"),
            "6"
        );
        assert_eq!(
            run("[1,2,3].reduce(function (a, b) { return a + b; }, 10)"),
            "16"
        );
        assert_eq!(
            run("[1,2,3].reduceRight(function (a, b) { return a + '' + b; })"),
            "321"
        );
        assert_eq!(run("[].reduce(function (a, b) { return a; }, 5)"), "5");
        assert!(run("[].reduce(function (a, b) { return a; })").contains("empty array"));
        assert_eq!(run("[1,2,3].find(function (x) { return x > 1; })"), "2");
        assert_eq!(
            run("[1,2,3].findIndex(function (x) { return x > 1; })"),
            "1"
        );
        assert_eq!(run("[1,2,3].findLast(function (x) { return x < 3; })"), "2");
        assert_eq!(run("[1,2,3].some(function (x) { return x > 2; })"), "true");
        assert_eq!(run("[1,2,3].every(function (x) { return x > 0; })"), "true");
        assert_eq!(
            run("[1,2,3].every(function (x) { return x > 1; })"),
            "false"
        );
        // The callback receives value, index and the array itself.
        assert_eq!(
            run("var r = ''; [7,8].forEach(function (v, i, a) { r += v + ':' + i + ':' + a.length + ' '; }); r.trim ? r : r"),
            "7:0:2 8:1:2 "
        );
    }

    #[test]
    fn array_sort_is_stable_and_string_based_by_default() {
        // The default comparison is by `ToString`, so 10 sorts before 9.
        assert_eq!(run("[10, 9, 1].sort().join(',')"), "1,10,9");
        assert_eq!(
            run("[10, 9, 1].sort(function (a, b) { return a - b; }).join(',')"),
            "1,9,10"
        );
        // `undefined` sorts last regardless of the comparator.
        assert_eq!(run("[undefined, 1].sort().length"), "2");
        // Stability: equal keys keep their relative order.
        assert_eq!(
            run("var a = [{k:1,v:'a'},{k:0,v:'b'},{k:1,v:'c'},{k:0,v:'d'}]; a.sort(function (x, y) { return x.k - y.k; }).map(function (o) { return o.v; }).join('')"),
            "bdac"
        );
        // A throwing comparator propagates rather than being swallowed.
        assert!(
            run("[3,1,2].sort(function () { throw 'boom'; })").contains("boom"),
            "a comparator's exception must propagate"
        );
    }

    #[test]
    fn array_constructor_and_statics() {
        assert_eq!(run("Array.isArray([])"), "true");
        assert_eq!(run("Array.isArray({})"), "false");
        assert_eq!(run("Array.of(1,2,3).join(',')"), "1,2,3");
        assert_eq!(run("Array.from([1,2]).join(',')"), "1,2");
        assert_eq!(run("Array.from('abc').join(',')"), "a,b,c");
        assert_eq!(
            run("Array.from([1,2], function (x) { return x * 2; }).join(',')"),
            "2,4"
        );
        assert_eq!(run("new Array(3).length"), "3");
        assert_eq!(run("new Array(1,2).length"), "2");
        assert_eq!(run("Array(3).length"), "3");
        assert!(run("new Array(-1)").contains("invalid array length"));
    }

    #[test]
    fn array_iterators() {
        assert_eq!(run("[...[1,2,3].keys()].join(',')"), "0,1,2");
        assert_eq!(run("[...[7,8].values()].join(',')"), "7,8");
        assert_eq!(run("[...[7,8].entries()][1].join(':')"), "1:8");
        // An iterator is itself iterable, so spreading one works.
        assert_eq!(run("var it = [1,2].values(); [...it].join(',')"), "1,2");
        // Iterating one partially and then spreading the rest resumes it.
        assert_eq!(
            run("var it = [1,2,3].values(); it.next(); [...it].join(',')"),
            "2,3"
        );
        assert_eq!(
            run("var s = 0; for (var v of [1,2,3].values()) s += v; s"),
            "6"
        );
    }

    #[test]
    fn array_methods_are_generic() {
        // `Array.prototype` methods work on any array-like.
        assert_eq!(
            run("Array.prototype.join.call({length: 2, 0: 'a', 1: 'b'}, '-')"),
            "a-b"
        );
        assert_eq!(
            run("Array.prototype.map.call({length: 2, 0: 1, 1: 2}, function (x) { return x * 3; }).join(',')"),
            "3,6"
        );
    }
}

#[cfg(test)]
mod string_number_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn string_indexing_and_search() {
        assert_eq!(run("'abc'.charAt(1)"), "b");
        assert_eq!(run("'abc'.charAt(9)"), "");
        assert_eq!(run("'abc'.charCodeAt(0)"), "97");
        assert_eq!(run("'abc'.charCodeAt(9)"), "NaN");
        assert_eq!(run("'abc'.at(-1)"), "c");
        assert_eq!(run("'abcabc'.indexOf('b')"), "1");
        assert_eq!(run("'abcabc'.indexOf('b', 2)"), "4");
        assert_eq!(run("'abcabc'.lastIndexOf('b')"), "4");
        assert_eq!(run("'abc'.indexOf('z')"), "-1");
        assert_eq!(run("'abc'.includes('bc')"), "true");
        assert_eq!(run("'abc'.startsWith('ab')"), "true");
        assert_eq!(run("'abc'.endsWith('bc')"), "true");
        assert_eq!(run("'abc'.endsWith('ab', 2)"), "true");
    }

    #[test]
    fn string_slicing() {
        assert_eq!(run("'abcdef'.slice(1, 3)"), "bc");
        assert_eq!(run("'abcdef'.slice(-2)"), "ef");
        assert_eq!(run("'abcdef'.substring(3, 1)"), "bc");
        assert_eq!(run("'abcdef'.substring(-1, 2)"), "ab");
        assert_eq!(run("'abcdef'.substr(1, 2)"), "bc");
        assert_eq!(run("'ab'.concat('cd', 'ef')"), "abcdef");
        assert_eq!(run("'ab'.repeat(3)"), "ababab");
        assert_eq!(run("'ab'.repeat(0)"), "");
        assert!(run("'ab'.repeat(-1)").contains("repeat count"));
    }

    #[test]
    fn string_padding_and_trimming() {
        assert_eq!(run("'5'.padStart(3, '0')"), "005");
        assert_eq!(run("'5'.padEnd(3, '0')"), "500");
        assert_eq!(run("'abc'.padStart(2)"), "abc");
        assert_eq!(run("'ab'.padStart(5)"), "   ab");
        assert_eq!(run("'  ab  '.trim()"), "ab");
        assert_eq!(run("'  ab  '.trimStart()"), "ab  ");
        assert_eq!(run("'  ab  '.trimEnd()"), "  ab");
        assert_eq!(run("'\\t\\n ab'.trim()"), "ab");
    }

    #[test]
    fn string_case_mapping_is_full_unicode() {
        assert_eq!(run("'ABC'.toLowerCase()"), "abc");
        assert_eq!(run("'abc'.toUpperCase()"), "ABC");
        // Sharp s uppercases to two characters, which a per-code-point
        // mapping would get wrong.
        assert_eq!(run("'\\u00DF'.toUpperCase()"), "SS");
        assert_eq!(run("'\\u00C9'.toLowerCase()"), "é");
    }

    #[test]
    fn string_split_and_replace() {
        assert_eq!(run("'a,b,c'.split(',').length"), "3");
        assert_eq!(run("'a,b,c'.split(',')[1]"), "b");
        assert_eq!(run("'abc'.split('').join('-')"), "a-b-c");
        assert_eq!(run("'a,b,c'.split(',', 2).length"), "2");
        assert_eq!(run("'abc'.split('x').length"), "1");
        assert_eq!(run("'aXbXc'.replace('X', '-')"), "a-bXc");
        assert_eq!(run("'aXbXc'.replaceAll('X', '-')"), "a-b-c");
        assert_eq!(run("'abc'.replace('b', '$&$&')"), "abbc");
        assert_eq!(run("'abc'.replace('b', '$`')"), "aac");
        assert_eq!(run("'abc'.replace('b', \"$'\")"), "acc");
        assert_eq!(run("'abc'.replace('b', '$$')"), "a$c");
        assert_eq!(
            run("'abc'.replace('b', function (m, i) { return m + i; })"),
            "ab1c"
        );
    }

    #[test]
    fn string_statics_and_iteration() {
        assert_eq!(run("String.fromCharCode(97, 98)"), "ab");
        assert_eq!(run("String.fromCodePoint(0x1F600).length"), "2");
        assert_eq!(run("String(123)"), "123");
        assert_eq!(run("String()"), "");
        assert_eq!(run("'abc'.length"), "3");
        // Iteration is by code point, so an astral character is one step.
        assert_eq!(run("[...'a\\u{1F600}b'].length"), "3");
        assert_eq!(run("'a\\u{1F600}b'.length"), "4");
        assert_eq!(run("'\\u{1F600}'.codePointAt(0)"), "128512");
    }

    #[test]
    fn number_formatting() {
        assert_eq!(run("(255).toString(16)"), "ff");
        assert_eq!(run("(255).toString(2)"), "11111111");
        assert_eq!(run("(3.14159).toFixed(2)"), "3.14");
        assert_eq!(run("(0.5).toFixed(0)"), "1");
        assert_eq!(run("(2.5).toFixed(0)"), "3");
        assert_eq!(run("(77.1234).toExponential(2)"), "7.71e+1");
        assert_eq!(run("(123.456).toPrecision(4)"), "123.5");
        assert_eq!(run("(1).toString()"), "1");
        assert!(run("(1).toString(1)").contains("radix"));
        assert!(run("(1).toFixed(101)").contains("between 0 and 100"));
    }

    #[test]
    fn number_statics() {
        assert_eq!(run("Number.MAX_SAFE_INTEGER"), "9007199254740991");
        assert_eq!(run("Number.isInteger(1)"), "true");
        assert_eq!(run("Number.isInteger(1.5)"), "false");
        assert_eq!(run("Number.isInteger('1')"), "false");
        assert_eq!(run("Number.isSafeInteger(9007199254740992)"), "false");
        assert_eq!(run("Number.isNaN(NaN)"), "true");
        assert_eq!(run("Number.isNaN('NaN')"), "false");
        assert_eq!(run("Number.isFinite('1')"), "false");
        assert_eq!(run("isFinite('1')"), "true");
        assert_eq!(run("Number('12')"), "12");
        assert_eq!(run("Number('')"), "0");
        assert_eq!(run("Number('x')"), "NaN");
        assert_eq!(run("Number(10n)"), "10");
    }

    #[test]
    fn boolean_wrapper() {
        assert_eq!(run("Boolean(0)"), "false");
        assert_eq!(run("Boolean('a')"), "true");
        assert_eq!(run("true.toString()"), "true");
        assert_eq!(run("new Boolean(false).valueOf()"), "false");
    }

    #[test]
    fn math_functions() {
        assert_eq!(run("Math.abs(-3)"), "3");
        assert_eq!(run("Math.floor(1.7)"), "1");
        assert_eq!(run("Math.ceil(1.2)"), "2");
        assert_eq!(run("Math.trunc(-1.7)"), "-1");
        assert_eq!(run("Math.sqrt(16)"), "4");
        assert_eq!(run("Math.max(1, 3, 2)"), "3");
        assert_eq!(run("Math.min(1, 3, 2)"), "1");
        assert_eq!(run("Math.max()"), "-Infinity");
        assert_eq!(run("Math.min()"), "Infinity");
        assert_eq!(run("Math.max(1, NaN)"), "NaN");
        assert_eq!(run("Math.pow(2, 10)"), "1024");
        assert_eq!(run("Math.sign(-5)"), "-1");
        assert_eq!(run("Math.sign(0)"), "0");
        assert_eq!(run("Math.hypot(3, 4)"), "5");
        assert_eq!(run("Math.imul(3, 4)"), "12");
        assert_eq!(run("Math.clz32(1)"), "31");
        assert_eq!(run("Math.PI > 3.14 && Math.PI < 3.15"), "true");
    }

    #[test]
    fn math_round_rounds_halves_upward() {
        // `Math.round` rounds halves toward positive infinity, so a negative
        // half goes toward zero rather than away from it.
        assert_eq!(run("Math.round(0.5)"), "1");
        assert_eq!(run("Math.round(-0.5)"), "0");
        assert_eq!(run("Math.round(-1.5)"), "-1");
        assert_eq!(run("Math.round(1.5)"), "2");
        assert_eq!(run("Math.round(2.5)"), "3");
    }

    #[test]
    fn math_random_is_in_range_and_varies() {
        assert_eq!(
            run("var ok = true; for (var i = 0; i < 100; i++) { var r = Math.random(); if (r < 0 || r >= 1) ok = false; } ok"),
            "true"
        );
        assert_eq!(
            run("var a = Math.random(), b = Math.random(); a !== b"),
            "true"
        );
    }

    #[test]
    fn number_to_string_matches_the_spec_layout() {
        assert_eq!(run("String(1e21)"), "1e+21");
        assert_eq!(run("String(1e-7)"), "1e-7");
        assert_eq!(run("String(0.000001)"), "0.000001");
        assert_eq!(run("String(-0)"), "0");
        assert_eq!(run("String(1/3)"), "0.3333333333333333");
    }
}

#[cfg(test)]
mod json_error_symbol_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn error_constructors_and_inheritance() {
        assert_eq!(run("new Error('x').message"), "x");
        assert_eq!(run("new Error('x').name"), "Error");
        assert_eq!(run("new TypeError('x').name"), "TypeError");
        assert_eq!(run("String(new TypeError('x'))"), "TypeError: x");
        assert_eq!(run("String(new Error())"), "Error");
        assert_eq!(run("new TypeError() instanceof TypeError"), "true");
        assert_eq!(run("new TypeError() instanceof Error"), "true");
        assert_eq!(run("new Error() instanceof TypeError"), "false");
        // `Error` called without `new` behaves the same as constructing it.
        assert_eq!(run("Error('x').message"), "x");
        assert_eq!(run("new Error('x', {cause: 1}).cause"), "1");
        assert_eq!(run("'cause' in new Error('x')"), "false");
        // A runtime error is a real, catchable Error object.
        assert_eq!(
            run("var r; try { null.x; } catch (e) { r = e instanceof TypeError; } r"),
            "true"
        );
        assert_eq!(
            run("var r; try { undefinedName; } catch (e) { r = e.name; } r"),
            "ReferenceError"
        );
    }

    #[test]
    fn symbols() {
        assert_eq!(run("typeof Symbol()"), "symbol");
        assert_eq!(run("Symbol('d').description"), "d");
        assert_eq!(run("Symbol().description"), "undefined");
        assert_eq!(run("String(Symbol('d'))"), "Symbol(d)");
        assert_eq!(run("Symbol('a') === Symbol('a')"), "false");
        assert_eq!(run("Symbol.for('k') === Symbol.for('k')"), "true");
        assert_eq!(run("Symbol.keyFor(Symbol.for('k'))"), "k");
        assert_eq!(run("Symbol.keyFor(Symbol('k'))"), "undefined");
        assert_eq!(run("typeof Symbol.iterator"), "symbol");
        assert!(run("new Symbol()").contains("not a constructor"));
        // A symbol key is invisible to `Object.keys`.
        assert_eq!(
            run("var s = Symbol(); var o = {}; o[s] = 1; Object.keys(o).length"),
            "0"
        );
        assert_eq!(run("var s = Symbol(); var o = {}; o[s] = 1; o[s]"), "1");
        assert_eq!(
            run("var s = Symbol(); var o = {}; o[s] = 1; Object.getOwnPropertySymbols(o).length"),
            "1"
        );
    }

    #[test]
    fn symbol_to_string_tag_is_honoured() {
        assert_eq!(
            run("var o = {}; o[Symbol.toStringTag] = 'Custom'; Object.prototype.toString.call(o)"),
            "[object Custom]"
        );
        assert_eq!(run("Object.prototype.toString.call(Math)"), "[object Math]");
        assert_eq!(run("Object.prototype.toString.call(JSON)"), "[object JSON]");
        assert_eq!(run("Object.prototype.toString.call([])"), "[object Array]");
        assert_eq!(run("Object.prototype.toString.call(null)"), "[object Null]");
        assert_eq!(
            run("Object.prototype.toString.call(undefined)"),
            "[object Undefined]"
        );
    }

    #[test]
    fn json_stringify_basics() {
        assert_eq!(run("JSON.stringify(1)"), "1");
        assert_eq!(run("JSON.stringify('a')"), r#""a""#);
        assert_eq!(run("JSON.stringify(null)"), "null");
        assert_eq!(run("JSON.stringify(true)"), "true");
        assert_eq!(run("JSON.stringify(undefined)"), "undefined");
        assert_eq!(run("JSON.stringify([1,2])"), "[1,2]");
        assert_eq!(run("JSON.stringify({a:1})"), r#"{"a":1}"#);
        assert_eq!(run("JSON.stringify({a:1,b:'x'})"), r#"{"a":1,"b":"x"}"#);
        // Values with no JSON form vanish from objects and become null in arrays.
        assert_eq!(run("JSON.stringify({a: undefined})"), "{}");
        assert_eq!(run("JSON.stringify([undefined])"), "[null]");
        assert_eq!(run("JSON.stringify({a: function () {}})"), "{}");
        assert_eq!(run("JSON.stringify(NaN)"), "null");
        assert_eq!(run("JSON.stringify(Infinity)"), "null");
        assert_eq!(run("JSON.stringify({a: {b: [1]}})"), r#"{"a":{"b":[1]}}"#);
    }

    #[test]
    fn json_stringify_escapes_and_options() {
        // The JavaScript string is `a"b`; JSON escapes the quote.
        assert_eq!(run(r#"JSON.stringify('a\"b')"#), r#""a\"b""#);
        assert_eq!(run(r#"JSON.stringify('a\nb')"#), r#""a\nb""#);
        // An unpaired surrogate is escaped so the output stays well-formed.
        assert_eq!(run(r#"JSON.stringify('\ud800')"#), r#""\ud800""#);
        assert_eq!(run("JSON.stringify({a:1}, null, 2)"), "{\n  \"a\": 1\n}");
        assert_eq!(run("JSON.stringify([1], null, 1)"), "[\n 1\n]");
        assert_eq!(run("JSON.stringify({a:1,b:2}, ['a'])"), r#"{"a":1}"#);
        assert_eq!(
            run("JSON.stringify({a:1}, function (k, v) { return typeof v === 'number' ? v * 2 : v; })"),
            r#"{"a":2}"#
        );
        assert_eq!(
            run("JSON.stringify({toJSON: function () { return 5; }})"),
            "5"
        );
        assert!(run("var o = {}; o.self = o; JSON.stringify(o)").contains("cyclic"));
        assert!(run("JSON.stringify(1n)").contains("BigInt"));
    }

    #[test]
    fn stringification_observes_key_snapshots_and_wrapper_conversion() {
        assert_eq!(
            run(r#"JSON.stringify(new Proxy(new Proxy({x:1},{}),{}))"#),
            r#"{"x":1}"#
        );
        assert_eq!(
            run(r#"let key=new String("x");key.toString=()=>"y";
            JSON.stringify({y:1},[key,"y"])"#),
            r#"{"y":1}"#
        );
        assert_eq!(
            run(r#"let o={a:1,b:2};JSON.stringify(o,(k,v)=>{
            if(k==="a")delete o.b; return k==="b"?3:v})"#),
            r#"{"a":1,"b":3}"#
        );
        assert_eq!(
            run(r#"JSON.stringify({x:1},null,"123456789😀").charCodeAt(11)"#),
            "55357"
        );
    }

    #[test]
    fn expression_results_and_missing_getters() {
        assert_eq!(
            run("let a=[]; [delete a.length,delete (1+2),delete void 1].join()"),
            "false,true,true"
        );
        assert_eq!(run("45;try{}finally{9}"), "undefined");
        assert_eq!(run("try{4;throw 2}catch(e){}finally{1}"), "undefined");
        assert_eq!(run("try{4}finally{1}"), "4");
        assert_eq!(run("let o=Object.defineProperty({},'x',{set(v){}});try{new Proxy(o,{get(){return 2}}).x}catch(e){e.name}"),"TypeError");
    }

    #[test]
    fn json_parse_basics() {
        assert_eq!(run("JSON.parse('1')"), "1");
        assert_eq!(run(r#"JSON.parse('"a"')"#), "a");
        assert_eq!(run("JSON.parse('null')"), "null");
        assert_eq!(run("JSON.parse('true')"), "true");
        assert_eq!(run("JSON.parse('[1,2,3]').length"), "3");
        assert_eq!(run(r#"JSON.parse('{"a":1}').a"#), "1");
        assert_eq!(run(r#"JSON.parse('{"a":{"b":2}}').a.b"#), "2");
        assert_eq!(run("JSON.parse(' [ 1 , 2 ] ').length"), "2");
        assert_eq!(run(r#"JSON.parse('"\\u0041"')"#), "A");
        assert_eq!(run(r#"JSON.parse('"a\\nb"').length"#), "3");
        assert_eq!(run("JSON.parse('-1.5e2')"), "-150");
    }

    #[test]
    fn json_parse_rejects_invalid_input() {
        // JSON is stricter than JavaScript: no trailing commas, no leading
        // zeros, no single quotes, no unquoted keys.
        for bad in [
            "'[1,]'",
            r#"'{"a":1,}'"#,
            "'01'",
            "'+1'",
            "'.5'",
            "'{a:1}'",
            r#"""'a'"""#,
            "'[1] x'",
            "'{'",
            r#"'"a'"#,
        ] {
            let out = run(&format!("JSON.parse({bad})"));
            assert!(
                out.contains("Error"),
                "JSON.parse({bad}) should fail, got {out}"
            );
        }
    }

    #[test]
    fn json_round_trips() {
        assert_eq!(
            run(r#"JSON.stringify(JSON.parse('{"a":[1,2,{"b":null}]}'))"#),
            r#"{"a":[1,2,{"b":null}]}"#
        );
        assert_eq!(
            run("var o = JSON.parse('{\"a\":1}', function (k, v) { return typeof v === 'number' ? v + 1 : v; }); o.a"),
            "2"
        );
    }
}

#[cfg(test)]
mod class_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn basic_class_and_methods() {
        assert_eq!(
            run("class A { constructor(x) { this.x = x; } get2() { return this.x * 2; } } new A(5).get2()"),
            "10"
        );
        assert_eq!(run("class A {} typeof A"), "function");
        assert_eq!(run("class A {} new A() instanceof A"), "true");
        assert_eq!(run("class A { m() {} } A.prototype.m.name"), "m");
        // A class method is not enumerable.
        assert_eq!(
            run("class A { m() {} } Object.keys(A.prototype).length"),
            "0"
        );
        // A class constructor may not be called without `new`.
        assert!(run("class A {} A()").contains("must be called with 'new'"));
    }

    #[test]
    fn class_expressions_and_names() {
        assert_eq!(run("var C = class {}; typeof C"), "function");
        assert_eq!(run("var C = class Named {}; C.name"), "Named");
        assert_eq!(run("var C = class {}; C.name"), "C");
        // The class name is in scope inside the body.
        assert_eq!(
            run("var C = class Inner { m() { return Inner === C; } }; new C().m()"),
            "true"
        );
    }

    #[test]
    fn static_members() {
        assert_eq!(run("class A { static m() { return 1; } } A.m()"), "1");
        assert_eq!(run("class A { static x = 5; } A.x"), "5");
        assert_eq!(
            run("class A { static m() { return 'a'; } } class B extends A {} B.m()"),
            "a",
            "statics are inherited through the constructor chain"
        );
        assert_eq!(run("var r; class A { static { r = 'ran'; } } r"), "ran");
        assert_eq!(
            run("class A { static { this.v = 3; } } A.v"),
            "3",
            "a static block's `this` is the class"
        );
    }

    #[test]
    fn instance_fields() {
        assert_eq!(run("class A { x = 1; } new A().x"), "1");
        assert_eq!(run("class A { x; } 'x' in new A()"), "true");
        assert_eq!(run("class A { x; } new A().x"), "undefined");
        assert_eq!(
            run("class A { x = 1; constructor() { this.y = this.x + 1; } } new A().y"),
            "2",
            "fields are initialised before the constructor body"
        );
        assert_eq!(run("var k = 'z'; class A { [k] = 9; } new A().z"), "9");
    }

    #[test]
    fn accessors_in_classes() {
        assert_eq!(run("class A { get x() { return 7; } } new A().x"), "7");
        assert_eq!(
            run("class A { set x(v) { this._v = v * 2; } get x() { return this._v; } } var a = new A(); a.x = 5; a.x"),
            "10"
        );
        assert_eq!(run("class A { static get x() { return 3; } } A.x"), "3");
    }

    #[test]
    fn inheritance_and_super() {
        assert_eq!(
            run("class A { m() { return 'a'; } } class B extends A { m() { return super.m() + 'b'; } } new B().m()"),
            "ab"
        );
        assert_eq!(
            run("class A { constructor(x) { this.x = x; } } class B extends A { constructor() { super(5); } } new B().x"),
            "5"
        );
        assert_eq!(
            run("class A { constructor(x) { this.x = x; } } class B extends A {} new B(7).x"),
            "7",
            "the default derived constructor forwards its arguments"
        );
        assert_eq!(
            run("class A {} class B extends A {} new B() instanceof A"),
            "true"
        );
        assert_eq!(
            run("class A { m() { return 1; } } class B extends A {} new B().m()"),
            "1",
            "methods are inherited through the prototype chain"
        );
        assert_eq!(
            run("class A { constructor() { this.a = 1; } } class B extends A { constructor() { super(); this.b = 2; } } var o = new B(); o.a + o.b"),
            "3"
        );
    }

    #[test]
    fn derived_fields_run_after_super() {
        assert_eq!(
            run("class A { constructor() { this.order = 'a'; } } class B extends A { f = (this.order += 'f'); constructor() { super(); this.order += 'c'; } } new B().order"),
            "afc",
            "the parent runs, then the fields, then the rest of the constructor"
        );
    }

    #[test]
    fn super_property_access_uses_the_receiver() {
        // `super.x` reads from the parent prototype but with `this` as the
        // receiver, so an inherited getter sees the subclass instance.
        assert_eq!(
            run("class A { get v() { return this.n; } } class B extends A { constructor() { super(); this.n = 4; } read() { return super.v; } } new B().read()"),
            "4"
        );
    }

    #[test]
    fn extending_a_built_in_prototype_chain() {
        assert_eq!(
            run("class A { toString() { return 'custom'; } } String(new A())"),
            "custom"
        );
        assert_eq!(
            run("class A {} Object.getPrototypeOf(A.prototype) === Object.prototype"),
            "true"
        );
        assert_eq!(
            run("class A extends null {} Object.getPrototypeOf(A.prototype)"),
            "null"
        );
        assert!(run("class A extends 1 {}").contains("constructor or null"));
    }

    #[test]
    fn class_bodies_are_strict() {
        // Assignment to an undeclared name is a ReferenceError in strict code.
        assert!(
            run("class A { m() { undeclared = 1; } } new A().m()").contains("Error"),
            "a class body is strict"
        );
    }
}

#[cfg(test)]
mod collection_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn map_basics() {
        assert_eq!(run("var m = new Map(); m.set('a', 1); m.get('a')"), "1");
        assert_eq!(run("new Map().get('missing')"), "undefined");
        assert_eq!(run("var m = new Map(); m.set('a', 1); m.size"), "1");
        assert_eq!(run("var m = new Map(); m.set('a', 1); m.has('a')"), "true");
        assert_eq!(
            run("var m = new Map(); m.set('a', 1); m.delete('a'); m.size"),
            "0"
        );
        assert_eq!(run("var m = new Map(); m.delete('a')"), "false");
        assert_eq!(
            run("var m = new Map(); m.set('a', 1); m.clear(); m.size"),
            "0"
        );
        // Re-setting keeps one entry.
        assert_eq!(
            run("var m = new Map(); m.set('a', 1); m.set('a', 2); m.size + ':' + m.get('a')"),
            "1:2"
        );
        assert_eq!(run("new Map([['a', 1], ['b', 2]]).size"), "2");
        assert!(run("Map()").contains("requires 'new'"));
    }

    #[test]
    fn map_keys_use_same_value_zero() {
        // Object keys are compared by identity.
        assert_eq!(
            run("var a = {}, b = {}; var m = new Map(); m.set(a, 1); m.get(b)"),
            "undefined"
        );
        assert_eq!(
            run("var a = {}; var m = new Map(); m.set(a, 1); m.get(a)"),
            "1"
        );
        // `NaN` is a usable key even though `NaN !== NaN`.
        assert_eq!(run("var m = new Map(); m.set(NaN, 1); m.get(NaN)"), "1");
        // `+0` and `-0` are the same key.
        assert_eq!(run("var m = new Map(); m.set(-0, 1); m.get(0)"), "1");
        // Distinct types are distinct keys.
        assert_eq!(
            run("var m = new Map(); m.set(1, 'n'); m.set('1', 's'); m.size"),
            "2"
        );
    }

    #[test]
    fn map_iteration_preserves_insertion_order() {
        assert_eq!(
            run("var m = new Map([['b', 2], ['a', 1]]); [...m.keys()].join(',')"),
            "b,a"
        );
        assert_eq!(
            run("var m = new Map([['b', 2], ['a', 1]]); [...m.values()].join(',')"),
            "2,1"
        );
        assert_eq!(
            run("var m = new Map([['a', 1]]); [...m][0].join(':')"),
            "a:1",
            "the default iterator yields entries"
        );
        assert_eq!(
            run("var m = new Map([['a',1],['b',2]]); var r = ''; m.forEach(function (v, k) { r += k + v; }); r"),
            "a1b2"
        );
        // A deletion during iteration is skipped rather than shifting entries.
        assert_eq!(
            run("var m = new Map([['a',1],['b',2],['c',3]]); m.delete('b'); [...m.keys()].join(',')"),
            "a,c"
        );
    }

    #[test]
    fn set_basics() {
        assert_eq!(run("var s = new Set(); s.add(1); s.has(1)"), "true");
        assert_eq!(run("var s = new Set([1,2,2,3]); s.size"), "3");
        assert_eq!(run("var s = new Set([1,2,3]); [...s].join(',')"), "1,2,3");
        assert_eq!(run("var s = new Set([1,2]); s.delete(1); s.size"), "1");
        assert_eq!(run("new Set('aab').size"), "2");
        assert_eq!(
            run("var s = new Set([1,2]); var t = 0; s.forEach(function (v) { t += v; }); t"),
            "3"
        );
        assert_eq!(
            run("var s = new Set([1]); [...s.entries()][0].join(':')"),
            "1:1",
            "a Set entry is the value twice"
        );
    }

    #[test]
    fn weak_collections_reject_primitive_keys() {
        assert_eq!(
            run("var w = new WeakMap(); var k = {}; w.set(k, 1); w.get(k)"),
            "1"
        );
        assert!(run("new WeakMap().set(1, 2)").contains("invalid value used as"));
        assert!(run("new WeakSet().add('x')").contains("invalid value used as"));
        // A symbol is a valid weak key.
        assert_eq!(
            run("var w = new WeakSet(); var s = Symbol(); w.add(s); w.has(s)"),
            "true"
        );
        // Weak collections expose neither size nor iteration.
        assert_eq!(run("new WeakMap().size"), "undefined");
        assert_eq!(run("typeof new WeakSet().forEach"), "undefined");
    }

    #[test]
    fn collection_tags() {
        assert_eq!(
            run("Object.prototype.toString.call(new Map())"),
            "[object Map]"
        );
        assert_eq!(
            run("Object.prototype.toString.call(new Set())"),
            "[object Set]"
        );
        assert_eq!(run("new Map() instanceof Map"), "true");
    }
}

#[cfg(test)]
mod generator_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn deep_recursion_no_longer_costs_host_stack() {
        // With frames on an explicit stack, recursion is bounded by the
        // configured depth rather than by the host stack.
        assert_eq!(
            run("function f(n) { return n === 0 ? 0 : 1 + f(n - 1); } f(5000)"),
            "5000"
        );
    }

    #[test]
    fn generator_basics() {
        assert_eq!(
            run("function* g() { yield 1; yield 2; } [...g()].join(',')"),
            "1,2"
        );
        assert_eq!(run("function* g() {} typeof g()"), "object");
        assert_eq!(
            run("function* g() { yield 1; } var it = g(); it.next().value"),
            "1"
        );
        assert_eq!(
            run("function* g() { yield 1; } var it = g(); it.next(); it.next().done"),
            "true"
        );
        assert_eq!(
            run("function* g() { yield 1; } var it = g(); it.next(); String(it.next().value)"),
            "undefined"
        );
        assert_eq!(run("function* g() { return 7; } g().next().value"), "7");
    }

    #[test]
    fn generator_receives_values_from_next() {
        assert_eq!(
            run("function* g() { var a = yield 1; var b = yield a + 1; return b * 2; } var it = g(); it.next(); it.next(10).value"),
            "11"
        );
        assert_eq!(
            run("function* g() { var a = yield 1; return a; } var it = g(); it.next(); it.next(42).value"),
            "42"
        );
    }

    #[test]
    fn generators_keep_local_state_across_yields() {
        assert_eq!(
            run("function* counter() { var n = 0; while (true) { yield ++n; } } var it = counter(); it.next(); it.next(); it.next().value"),
            "3"
        );
        assert_eq!(
            run("function* g() { for (var i = 0; i < 3; i++) yield i; } [...g()].join(',')"),
            "0,1,2"
        );
    }

    #[test]
    fn generators_are_iterable_and_work_with_for_of() {
        assert_eq!(
            run("function* g() { yield 1; yield 2; yield 3; } var s = 0; for (var v of g()) s += v; s"),
            "6"
        );
        assert_eq!(
            run("function* g() { yield 1; } var it = g(); it[Symbol.iterator]() === it"),
            "true"
        );
    }

    #[test]
    fn generator_return_and_throw() {
        assert_eq!(
            run("function* g() { yield 1; yield 2; } var it = g(); it.next(); var r = it.return(9); r.value + ':' + r.done"),
            "9:true"
        );
        assert_eq!(
            run("function* g() { yield 1; } var it = g(); it.next(); it.return(1); it.next().done"),
            "true"
        );
        assert_eq!(
            run("function* g() { try { yield 1; } catch (e) { yield 'caught ' + e; } } var it = g(); it.next(); it.throw('x').value"),
            "caught x"
        );
        // A `finally` runs when the generator is returned early.
        assert_eq!(
            run("var r = ''; function* g() { try { yield 1; } finally { r = 'cleaned'; } } var it = g(); it.next(); it.return(0); r"),
            "cleaned"
        );
    }

    #[test]
    fn yield_delegation() {
        assert_eq!(
            run("function* inner() { yield 1; yield 2; } function* outer() { yield 0; yield* inner(); yield 3; } [...outer()].join(',')"),
            "0,1,2,3"
        );
        assert_eq!(
            run("function* g() { yield* [1,2]; } [...g()].join(',')"),
            "1,2"
        );
    }

    #[test]
    fn generator_methods_on_objects_and_classes() {
        assert_eq!(
            run("var o = { *g() { yield 1; } }; [...o.g()].join(',')"),
            "1"
        );
        assert_eq!(
            run(
                "class C { *g() { yield this.v; } } var c = new C(); c.v = 5; [...c.g()].join(',')"
            ),
            "5"
        );
    }

    #[test]
    fn a_running_generator_cannot_be_re_entered() {
        assert!(
            run("var it; function* g() { yield it.next(); } it = g(); it.next()")
                .contains("already running")
        );
    }
}

#[cfg(test)]
mod async_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    /// Run `setup`, drain the microtask queue, then evaluate `expr`.
    ///
    /// Promise callbacks run as microtasks, so a result is only observable once
    /// the queue has drained -- reading it as the completion value of the same
    /// evaluation would see the state from before any callback ran.
    fn run(setup: &str, expr: &str) -> String {
        let mut ctx = Context::new();
        if let Err(e) = ctx.eval(setup) {
            return format!("Error: {}", ctx.format_exception(&e));
        }
        if let Err(e) = ctx.run_jobs() {
            return format!("Error: {}", ctx.format_exception(&e));
        }
        match ctx.eval(expr) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    /// Evaluate a program with no microtask involvement, reporting its
    /// completion value.
    fn now(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn promise_basics() {
        assert_eq!(now("typeof Promise"), "function");
        assert_eq!(
            run(
                "var r; Promise.resolve(1).then(function (v) { r = v; });",
                "r"
            ),
            "1"
        );
        assert_eq!(
            run(
                "var r; Promise.reject('e').catch(function (v) { r = v; });",
                "r"
            ),
            "e"
        );
        assert_eq!(
            run(
                "var r; new Promise(function (res) { res(5); }).then(function (v) { r = v; });",
                "r"
            ),
            "5"
        );
        assert_eq!(
            run("var r; new Promise(function (res, rej) { rej('x'); }).catch(function (v) { r = v; });", "r"),
            "x"
        );
        // An executor that throws rejects the promise.
        assert_eq!(
            run(
                "var r; new Promise(function () { throw 'boom'; }).catch(function (v) { r = v; });",
                "r"
            ),
            "boom"
        );
        // Only the first settlement counts.
        assert_eq!(
            run("var r; new Promise(function (res, rej) { res(1); rej(2); res(3); }).then(function (v) { r = 'ok' + v; }, function (v) { r = 'err' + v; });", "r"),
            "ok1"
        );
        assert!(now("Promise()").contains("requires 'new'"));
    }

    #[test]
    fn promise_reactions_are_asynchronous() {
        // The callback must not have run by the time the setup finishes.
        assert_eq!(
            run("var order = ''; Promise.resolve().then(function () { order += 'b'; }); order += 'a';", "order"),
            "ab",
            "the synchronous part runs first, then the microtask"
        );
    }

    #[test]
    fn promise_chaining() {
        assert_eq!(
            run("var r; Promise.resolve(1).then(function (v) { return v + 1; }).then(function (v) { r = v; });", "r"),
            "2"
        );
        // Returning a promise from a handler chains rather than nesting.
        assert_eq!(
            run("var r; Promise.resolve(1).then(function () { return Promise.resolve(9); }).then(function (v) { r = v; });", "r"),
            "9"
        );
        // A throw in a handler rejects the derived promise.
        assert_eq!(
            run("var r; Promise.resolve().then(function () { throw 'e'; }).catch(function (v) { r = v; });", "r"),
            "e"
        );
        // A rejection passes through handlers that do not handle it.
        assert_eq!(
            run(
                "var r; Promise.reject('e').then(function () {}).catch(function (v) { r = v; });",
                "r"
            ),
            "e"
        );
        // A value passes through a `catch` that is not triggered.
        assert_eq!(
            run("var r; Promise.resolve(1).catch(function () { return 2; }).then(function (v) { r = v; });", "r"),
            "1"
        );
    }

    #[test]
    fn promise_finally() {
        assert_eq!(
            run("var r = ''; Promise.resolve(1).finally(function () { r += 'f'; }).then(function (v) { r += v; });", "r"),
            "f1"
        );
        assert_eq!(
            run("var r = ''; Promise.reject('e').finally(function () { r += 'f'; }).catch(function (v) { r += v; });", "r"),
            "fe"
        );
    }

    #[test]
    fn promise_combinators() {
        assert_eq!(
            run("var r; Promise.all([1, Promise.resolve(2)]).then(function (v) { r = v.join(','); });", "r"),
            "1,2"
        );
        assert_eq!(
            run(
                "var r; Promise.all([1, Promise.reject('e')]).catch(function (v) { r = v; });",
                "r"
            ),
            "e"
        );
        assert_eq!(
            run(
                "var r; Promise.all([]).then(function (v) { r = v.length; });",
                "r"
            ),
            "0"
        );
        assert_eq!(
            run(
                "var r; Promise.race([Promise.resolve('a'), 'b']).then(function (v) { r = v; });",
                "r"
            ),
            "a"
        );
        assert_eq!(
            run("var r; Promise.allSettled([Promise.resolve(1), Promise.reject(2)]).then(function (v) { r = v[0].status + ',' + v[1].status; });", "r"),
            "fulfilled,rejected"
        );
        assert_eq!(
            run("var r; Promise.allSettled([Promise.resolve(1)]).then(function (v) { r = v[0].value; });", "r"),
            "1"
        );
        assert_eq!(
            run("var r; Promise.any([Promise.reject(1), Promise.resolve(2)]).then(function (v) { r = v; });", "r"),
            "2"
        );
        // Every input rejecting gives an `AggregateError` carrying them all,
        // not the `TypeError` this engine used to report.
        assert_eq!(
            run(
                "var r; Promise.any([Promise.reject(1)]).catch(function (e) { r = e.name; });",
                "r"
            ),
            "AggregateError"
        );
        assert_eq!(
            run(
                "var r; Promise.any([Promise.reject(1), Promise.reject(2)])\
                 .catch(function (e) { r = e.errors.join() });",
                "r"
            ),
            "1,2"
        );
    }

    #[test]
    fn promise_adopts_thenables() {
        assert_eq!(
            run("var r; Promise.resolve({then: function (res) { res(7); }}).then(function (v) { r = v; });", "r"),
            "7"
        );
        // Resolving a promise with itself is a TypeError. The executor runs
        // before the assignment completes, so the resolving function has to be
        // captured and called afterwards.
        assert_eq!(
            run("var r; var resolve; var p = new Promise(function (res) { resolve = res; }); resolve(p); p.catch(function (e) { r = e.name; });", "r"),
            "TypeError"
        );
    }

    #[test]
    fn async_function_basics() {
        assert_eq!(now("async function f() {} typeof f()"), "object");
        assert_eq!(
            run(
                "var r; async function f() { return 1; } f().then(function (v) { r = v; });",
                "r"
            ),
            "1"
        );
        assert_eq!(
            run(
                "var r; async function f() { throw 'e'; } f().catch(function (v) { r = v; });",
                "r"
            ),
            "e"
        );
        assert_eq!(
            run("var r; async function f() { return await Promise.resolve(3); } f().then(function (v) { r = v; });", "r"),
            "3"
        );
        assert_eq!(
            run("var r; async function f() { var a = await 1; var b = await 2; return a + b; } f().then(function (v) { r = v; });", "r"),
            "3"
        );
    }

    #[test]
    fn await_propagates_rejection_as_an_exception() {
        assert_eq!(
            run("var r; async function f() { try { await Promise.reject('e'); } catch (x) { return 'caught ' + x; } } f().then(function (v) { r = v; });", "r"),
            "caught e"
        );
        assert_eq!(
            run("var r; async function f() { await Promise.reject('e'); } f().catch(function (v) { r = v; });", "r"),
            "e"
        );
        // A `finally` still runs when an await rejects.
        assert_eq!(
            run("var r = ''; async function f() { try { await Promise.reject('e'); } finally { r += 'f'; } } f().catch(function (v) { r += v; });", "r"),
            "fe"
        );
    }

    #[test]
    fn async_functions_preserve_local_state_across_awaits() {
        assert_eq!(
            run("var r; async function f() { var s = 0; for (var i = 1; i <= 3; i++) { s += await i; } return s; } f().then(function (v) { r = v; });", "r"),
            "6"
        );
        assert_eq!(
            run("var r; async function f() { var o = {n: 1}; await 0; o.n++; return o.n; } f().then(function (v) { r = v; });", "r"),
            "2"
        );
    }

    #[test]
    fn async_methods_and_arrows() {
        assert_eq!(
            run(
                "var r; var o = { async m() { return 4; } }; o.m().then(function (v) { r = v; });",
                "r"
            ),
            "4"
        );
        assert_eq!(
            run("var r; class C { async m() { return 5; } } new C().m().then(function (v) { r = v; });", "r"),
            "5"
        );
        assert_eq!(
            run(
                "var r; var f = async () => 6; f().then(function (v) { r = v; });",
                "r"
            ),
            "6"
        );
        // An async arrow keeps its lexical `this`.
        assert_eq!(
            run("var r; var o = { v: 8, m: function () { return (async () => this.v)(); } }; o.m().then(function (v) { r = v; });", "r"),
            "8"
        );
    }

    #[test]
    fn async_body_starts_synchronously_and_suspends_at_await() {
        assert_eq!(
            run("var order = ''; async function f() { order += 'a'; await 0; order += 'c'; } f(); order += 'b';", "order"),
            "abc",
            "the body runs up to the first await, then resumes from a microtask"
        );
    }

    #[test]
    fn async_functions_are_not_constructors() {
        assert!(now("async function f() {} new f()").contains("not a constructor"));
        assert!(now("function* g() {} new g()").contains("not a constructor"));
    }

    #[test]
    fn awaiting_a_plain_value_still_defers() {
        // `await` on a non-thenable costs exactly one microtask tick, so the
        // continuation is queued before the `then` registered after it and runs
        // first -- the order is 1, 3, 2, not 1, 2, 3.
        assert_eq!(
            run("var order = ''; (async function () { order += '1'; await 0; order += '3'; })(); Promise.resolve().then(function () { order += '2'; });", "order"),
            "132"
        );
        // Two awaits in sequence interleave with two separate `then` chains.
        assert_eq!(
            run("var order = ''; (async function () { await 0; order += 'a'; await 0; order += 'c'; })(); Promise.resolve().then(function () { order += 'b'; });", "order"),
            "abc"
        );
    }
}

#[cfg(test)]
mod regexp_js_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn literals_and_construction() {
        assert_eq!(run("typeof /a/"), "object");
        assert_eq!(run("/abc/.source"), "abc");
        assert_eq!(run("/abc/gi.flags"), "gi");
        assert_eq!(run("/abc/g.global"), "true");
        assert_eq!(run("/abc/.global"), "false");
        assert_eq!(run("String(/a+/g)"), "/a+/g");
        assert_eq!(run("new RegExp('a+', 'g').source"), "a+");
        assert_eq!(run("new RegExp(/a/g).flags"), "g");
        assert_eq!(run("new RegExp(/a/g, 'i').flags"), "i");
        assert_eq!(run("new RegExp('').source"), "(?:)");
        assert!(run("new RegExp('(')").contains("Error"));
        assert!(run("new RegExp('a', 'zz')").contains("Error"));
        // Each evaluation of a literal produces a fresh object.
        assert_eq!(run("function f() { return /a/; } f() === f()"), "false");
    }

    #[test]
    fn test_and_exec() {
        assert_eq!(run("/a/.test('bab')"), "true");
        assert_eq!(run("/z/.test('bab')"), "false");
        assert_eq!(run("/b(a)(b)/.exec('xbab')[0]"), "bab");
        assert_eq!(run("/b(a)(b)/.exec('xbab')[1]"), "a");
        assert_eq!(run("/b(a)(b)/.exec('xbab').index"), "1");
        assert_eq!(run("/b(a)(b)/.exec('xbab').input"), "xbab");
        assert_eq!(run("String(/z/.exec('abc'))"), "null");
        // A group that did not participate is undefined.
        assert_eq!(run("String(/(a)|(b)/.exec('b')[1])"), "undefined");
    }

    #[test]
    fn last_index_drives_global_matching() {
        assert_eq!(run("var re = /a/g; re.exec('aa'); re.lastIndex"), "1");
        assert_eq!(
            run("var re = /a/g; re.exec('aa'); re.exec('aa').index"),
            "1"
        );
        // Exhausting the subject resets it.
        assert_eq!(
            run("var re = /a/g; re.exec('a'); re.exec('a'); re.lastIndex"),
            "0"
        );
        // A non-global pattern ignores lastIndex entirely.
        assert_eq!(
            run("var re = /a/; re.lastIndex = 5; re.exec('aaa').index"),
            "0"
        );
        // A sticky pattern only matches at lastIndex.
        assert_eq!(run("var re = /b/y; String(re.exec('ab'))"), "null");
        assert_eq!(
            run("var re = /b/y; re.lastIndex = 1; re.exec('ab')[0]"),
            "b"
        );
    }

    #[test]
    fn named_groups_are_exposed() {
        assert_eq!(
            run("/(?<y>\\d{4})-(?<m>\\d{2})/.exec('2024-05').groups.y"),
            "2024"
        );
        assert_eq!(
            run("/(?<y>\\d+)/.exec('12').groups.m === undefined"),
            "true"
        );
        assert_eq!(run("String(/(a)/.exec('a').groups)"), "undefined");
    }

    #[test]
    fn has_indices_flag() {
        assert_eq!(run("/(a)/d.exec('xa').indices[0].join(',')"), "1,2");
        assert_eq!(run("/(a)/d.exec('xa').indices[1].join(',')"), "1,2");
        assert_eq!(run("/(a)/.exec('xa').indices === undefined"), "true");
    }

    #[test]
    fn string_match_and_search() {
        assert_eq!(run("'abcabc'.match(/b/)[0]"), "b");
        assert_eq!(run("'abcabc'.match(/b/g).join(',')"), "b,b");
        assert_eq!(run("String('abc'.match(/z/))"), "null");
        assert_eq!(run("'abcabc'.search(/c/)"), "2");
        assert_eq!(run("'abc'.search(/z/)"), "-1");
        // A string argument becomes a pattern, not a literal, so `.` is the
        // any-character class and an invalid pattern is a syntax error.
        assert_eq!(run("'a.c'.match('.')[0]"), "a");
        assert!(run("'a+b'.search('+')").contains("Error"));
        // `replace` and `split` with a string keep matching it literally.
        assert_eq!(run("'a.c'.replace('.', 'X')"), "aXc");
        assert_eq!(run("'a.c'.split('.').join(',')"), "a,c");
    }

    #[test]
    fn string_replace_with_patterns() {
        assert_eq!(run("'abcabc'.replace(/b/, 'X')"), "aXcabc");
        assert_eq!(run("'abcabc'.replace(/b/g, 'X')"), "aXcaXc");
        assert_eq!(run("'abc'.replace(/(b)/, '[$1]')"), "a[b]c");
        assert_eq!(run("'abc'.replace(/b/, '$&$&')"), "abbc");
        assert_eq!(run("'abc'.replace(/b/, '$`')"), "aac");
        assert_eq!(run("'abc'.replace(/b/, \"$'\")"), "acc");
        assert_eq!(run("'abc'.replace(/b/, '$$')"), "a$c");
        assert_eq!(
            run("'2024-05'.replace(/(?<y>\\d+)-(?<m>\\d+)/, '$<m>/$<y>')"),
            "05/2024"
        );
        assert_eq!(
            run("'abc'.replace(/(b)/, function (m, g1, i) { return g1 + i; })"),
            "ab1c"
        );
        assert_eq!(run("'aaa'.replaceAll(/a/g, 'b')"), "bbb");
        assert!(run("'a'.replaceAll(/a/, 'b')").contains("global"));
    }

    #[test]
    fn string_split_with_patterns() {
        assert_eq!(run("'a1b2c'.split(/\\d/).join(',')"), "a,b,c");
        assert_eq!(run("'a1b'.split(/(\\d)/).join(',')"), "a,1,b");
        assert_eq!(run("'abc'.split(/x/).length"), "1");
        assert_eq!(run("'a1b2c'.split(/\\d/, 2).join(',')"), "a,b");
    }

    #[test]
    fn match_all_iterates_every_match() {
        assert_eq!(
            run("[...'a1b2'.matchAll(/\\d/g)].map(function (m) { return m[0]; }).join(',')"),
            "1,2"
        );
        assert_eq!(run("[...'a1b2'.matchAll(/(\\w)(\\d)/g)][0][2]"), "1");
        assert!(run("'a'.matchAll(/a/)").contains("global"));
    }

    #[test]
    fn empty_matches_still_advance() {
        assert_eq!(run("'abc'.replace(/x*/g, '-')"), "-a-b-c-");
        assert_eq!(run("'ab'.match(/x*/g).length"), "3");
        assert_eq!(run("[...'ab'.matchAll(/x*/g)].length"), "3");
    }

    #[test]
    #[cfg(feature = "unicode-properties")]
    fn unicode_and_case_flags_reach_the_engine() {
        assert_eq!(run("/ABC/i.test('abc')"), "true");
        assert_eq!(run("/^.$/u.test('\\u{1F600}')"), "true");
        assert_eq!(run("/^.$/.test('\\u{1F600}')"), "false");
        assert_eq!(run("/\\p{L}+/u.exec('日本')[0]"), "日本");
        assert_eq!(run("/a.b/s.test('a\\nb')"), "true");
        assert_eq!(run("/^b/m.test('a\\nb')"), "true");
    }

    #[test]
    fn tagged_templates() {
        assert_eq!(
            run("function tag(s, a) { return s[0] + a + s[1]; } tag`x${1}y`"),
            "x1y"
        );
        assert_eq!(
            run("function tag(s) { return s.raw[0]; } tag`a\\nb`"),
            "a\\nb",
            "raw keeps the escape uninterpreted"
        );
        assert_eq!(
            run("function tag(s) { return s[0]; } tag`a\\nb`"),
            "a\nb",
            "the cooked value interprets it"
        );
        assert_eq!(run("String.raw`a\\nb`"), "a\\nb");
    }
}

#[cfg(test)]
mod date_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn construction_and_time_value() {
        assert_eq!(run("new Date(0).getTime()"), "0");
        assert_eq!(run("new Date(1000).valueOf()"), "1000");
        assert_eq!(run("typeof Date.now()"), "number");
        assert_eq!(run("new Date(0).toISOString()"), "1970-01-01T00:00:00.000Z");
        assert_eq!(
            run("new Date('2024-03-05T10:20:30.400Z').toISOString()"),
            "2024-03-05T10:20:30.400Z"
        );
        // A copy of an existing date keeps its time value.
        assert_eq!(run("new Date(new Date(123)).getTime()"), "123");
        assert_eq!(run("String(new Date(NaN))"), "Invalid Date");
        assert_eq!(run("String(new Date('nonsense').getTime())"), "NaN");
    }

    #[test]
    fn utc_component_getters() {
        let d = "var d = new Date('2024-03-05T10:20:30.400Z'); ";
        assert_eq!(run(&format!("{d}d.getUTCFullYear()")), "2024");
        assert_eq!(run(&format!("{d}d.getUTCMonth()")), "2");
        assert_eq!(run(&format!("{d}d.getUTCDate()")), "5");
        assert_eq!(run(&format!("{d}d.getUTCDay()")), "2");
        assert_eq!(run(&format!("{d}d.getUTCHours()")), "10");
        assert_eq!(run(&format!("{d}d.getUTCMinutes()")), "20");
        assert_eq!(run(&format!("{d}d.getUTCSeconds()")), "30");
        assert_eq!(run(&format!("{d}d.getUTCMilliseconds()")), "400");
    }

    #[test]
    fn date_utc_and_parse() {
        assert_eq!(run("Date.UTC(1970, 0, 1)"), "0");
        assert_eq!(run("Date.UTC(2024, 2, 5)"), "1709596800000");
        assert_eq!(run("Date.parse('1970-01-01T00:00:00Z')"), "0");
        assert_eq!(run("String(Date.parse('rubbish'))"), "NaN");
        // A seven-argument constructor builds from components.
        assert_eq!(
            run("new Date(Date.UTC(2024, 2, 5, 10, 20, 30, 400)).toISOString()"),
            "2024-03-05T10:20:30.400Z"
        );
    }

    #[test]
    fn setters_update_the_time_value() {
        assert_eq!(
            run("var d = new Date(0); d.setUTCFullYear(2000); d.getUTCFullYear()"),
            "2000"
        );
        assert_eq!(
            run("var d = new Date(0); d.setUTCMonth(5); d.getUTCMonth()"),
            "5"
        );
        assert_eq!(
            run("var d = new Date(0); d.setUTCHours(3, 4, 5, 6); d.toISOString()"),
            "1970-01-01T03:04:05.006Z"
        );
        assert_eq!(
            run("var d = new Date(0); d.setTime(5000); d.getTime()"),
            "5000"
        );
        // Out-of-range components roll over.
        assert_eq!(
            run("var d = new Date(Date.UTC(2024, 0, 31)); d.setUTCDate(32); d.getUTCMonth()"),
            "1"
        );
    }

    #[test]
    fn invalid_dates_propagate() {
        assert_eq!(run("String(new Date(NaN).getUTCFullYear())"), "NaN");
        assert!(run("new Date(NaN).toISOString()").contains("Error"));
        assert_eq!(run("String(new Date(NaN).toJSON())"), "null");
        // `setFullYear` revives an invalid date; other setters do not.
        assert_eq!(
            run("var d = new Date(NaN); d.setUTCFullYear(2000); d.getUTCFullYear()"),
            "2000"
        );
        assert_eq!(
            run("var d = new Date(NaN); d.setUTCMonth(1); String(d.getTime())"),
            "NaN"
        );
    }

    #[test]
    fn formatting() {
        assert_eq!(
            run("new Date(Date.UTC(2024, 2, 5, 10, 20, 30)).toUTCString()"),
            "Tue, 05 Mar 2024 10:20:30 GMT"
        );
        assert_eq!(
            run("new Date(Date.UTC(2024, 2, 5)).toDateString()"),
            "Tue Mar 05 2024"
        );
        assert_eq!(
            run("JSON.stringify(new Date(0))"),
            "\"1970-01-01T00:00:00.000Z\""
        );
    }

    #[test]
    fn a_date_prefers_its_string_form() {
        // `Date` is the one built-in whose default hint is `string`, so `+`
        // concatenates rather than adding.
        assert_eq!(run("typeof (new Date(0) + '')"), "string");
        assert_eq!(run("typeof (+new Date(0))"), "number");
        assert_eq!(run("+new Date(1234)"), "1234");
        assert_eq!(run("new Date(0)[Symbol.toPrimitive]('number')"), "0");
    }

    #[test]
    fn dates_round_trip_through_their_own_output() {
        assert_eq!(
            run("var d = new Date(Date.UTC(2024, 2, 5, 10, 20, 30)); Date.parse(d.toUTCString()) === d.getTime()"),
            "true"
        );
        assert_eq!(
            run("var d = new Date(Date.UTC(2024, 2, 5)); Date.parse(d.toISOString()) === d.getTime()"),
            "true"
        );
    }

    #[test]
    fn extreme_values_are_clipped() {
        assert_eq!(
            run("String(new Date(8.64e15).getTime())"),
            "8640000000000000"
        );
        assert_eq!(run("String(new Date(8.64e15 + 1).getTime())"), "NaN");
        assert_eq!(run("new Date(-0).getTime()"), "0");
    }
}

#[cfg(test)]
mod typed_array_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn array_buffer_basics() {
        assert_eq!(run("new ArrayBuffer(8).byteLength"), "8");
        assert_eq!(run("new ArrayBuffer(0).byteLength"), "0");
        assert_eq!(run("ArrayBuffer.isView(new ArrayBuffer(1))"), "false");
        assert_eq!(run("ArrayBuffer.isView(new Uint8Array(1))"), "true");
        assert_eq!(run("new ArrayBuffer(8).slice(2).byteLength"), "6");
        assert_eq!(run("new ArrayBuffer(8).slice(2, 4).byteLength"), "2");
        assert!(run("ArrayBuffer(1)").contains("requires 'new'"));
        assert_eq!(
            run("Object.prototype.toString.call(new ArrayBuffer(1))"),
            "[object ArrayBuffer]"
        );
    }

    #[test]
    fn typed_array_construction() {
        assert_eq!(run("new Uint8Array(4).length"), "4");
        assert_eq!(run("new Uint8Array(4).byteLength"), "4");
        assert_eq!(run("new Int32Array(4).byteLength"), "16");
        assert_eq!(run("new Uint8Array([1,2,3]).length"), "3");
        assert_eq!(run("new Uint8Array([1,2,3])[1]"), "2");
        assert_eq!(run("new Int16Array(new ArrayBuffer(8)).length"), "4");
        assert_eq!(run("new Int16Array(new ArrayBuffer(8), 2).length"), "3");
        assert_eq!(run("new Int16Array(new ArrayBuffer(8), 2, 1).length"), "1");
        assert_eq!(run("Uint8Array.BYTES_PER_ELEMENT"), "1");
        assert_eq!(run("Float64Array.BYTES_PER_ELEMENT"), "8");
        // A misaligned offset is a RangeError.
        assert!(run("new Int32Array(new ArrayBuffer(8), 1)").contains("Error"));
        assert!(run("Uint8Array(1)").contains("requires 'new'"));
    }

    #[test]
    fn element_access_reads_and_writes_the_buffer() {
        assert_eq!(run("var a = new Uint8Array(2); a[0] = 7; a[0]"), "7");
        assert_eq!(run("var a = new Uint8Array(2); a[0] = 300; a[0]"), "44");
        assert_eq!(run("var a = new Int8Array(1); a[0] = 200; a[0]"), "-56");
        assert_eq!(
            run("var a = new Uint8ClampedArray(1); a[0] = 300; a[0]"),
            "255"
        );
        assert_eq!(
            run("var a = new Uint8ClampedArray(1); a[0] = -5; a[0]"),
            "0"
        );
        assert_eq!(run("var a = new Float64Array(1); a[0] = 1.5; a[0]"), "1.5");
        assert_eq!(
            run("var a = new Float32Array(1); a[0] = 0.1; a[0] !== 0.1"),
            "true"
        );
        // Out of range reads are undefined and writes are discarded.
        assert_eq!(run("String(new Uint8Array(1)[5])"), "undefined");
        assert_eq!(run("var a = new Uint8Array(1); a[5] = 1; a.length"), "1");
        assert_eq!(
            run("var a = new Uint8Array(1); a[5] = 1; String(a[5])"),
            "undefined"
        );
    }

    #[test]
    fn two_views_share_one_buffer() {
        assert_eq!(
            run("var b = new ArrayBuffer(4); var u8 = new Uint8Array(b); var u32 = new Uint32Array(b); u32[0] = 0x01020304; u8[0]"),
            "4",
            "little endian, so the low byte comes first"
        );
        assert_eq!(
            run("var b = new ArrayBuffer(2); var a = new Uint8Array(b); var c = new Uint8Array(b); a[0] = 9; c[0]"),
            "9"
        );
        assert_eq!(
            run("var a = new Uint8Array([1,2,3,4]); var s = a.subarray(1, 3); s[0] = 9; a[1]"),
            "9",
            "a subarray shares the buffer"
        );
    }

    #[test]
    fn bigint_typed_arrays() {
        assert_eq!(
            run("var a = new BigInt64Array(1); a[0] = 5n; String(a[0])"),
            "5"
        );
        assert_eq!(run("typeof new BigInt64Array(1)[0]"), "bigint");
        assert_eq!(
            run("var a = new BigInt64Array(1); a[0] = -1n; String(a[0])"),
            "-1"
        );
        assert_eq!(
            run("var a = new BigUint64Array(1); a[0] = -1n; String(a[0])"),
            "18446744073709551615"
        );
        // A number cannot be stored in a BigInt array.
        assert!(run("var a = new BigInt64Array(1); a[0] = 1;").contains("Error"));
    }

    #[test]
    fn typed_array_methods() {
        assert_eq!(run("new Uint8Array([1,2,3]).join('-')"), "1-2-3");
        assert_eq!(run("String(new Uint8Array([1,2,3]))"), "1,2,3");
        assert_eq!(run("new Uint8Array([1,2,3]).slice(1).join(',')"), "2,3");
        assert_eq!(run("new Uint8Array(3).fill(7).join(',')"), "7,7,7");
        assert_eq!(run("new Uint8Array([1,2,3]).at(-1)"), "3");
        assert_eq!(
            run("var a = new Uint8Array(3); a.set([1,2], 1); a.join(',')"),
            "0,1,2"
        );
        // The generic iteration methods work through length and indexing.
        assert_eq!(
            run("new Uint8Array([1,2,3]).map(function (x) { return x * 2; }).join(',')"),
            "2,4,6"
        );
        assert_eq!(
            run("new Uint8Array([1,2,3]).reduce(function (a, b) { return a + b; })"),
            "6"
        );
        assert_eq!(run("new Uint8Array([1,2,3]).indexOf(2)"), "1");
        assert_eq!(run("[...new Uint8Array([1,2])].join(',')"), "1,2");
        assert_eq!(
            run("var s = 0; for (var v of new Uint8Array([1,2])) s += v; s"),
            "3"
        );
    }

    #[test]
    fn typed_array_keys_and_reflection() {
        assert_eq!(run("Object.keys(new Uint8Array(3)).join(',')"), "0,1,2");
        assert_eq!(run("new Uint8Array(3).hasOwnProperty(0)"), "true");
        assert_eq!(run("new Uint8Array(3).hasOwnProperty(5)"), "false");
        assert_eq!(run("0 in new Uint8Array(1)"), "true");
        assert_eq!(run("5 in new Uint8Array(1)"), "false");
        assert_eq!(
            run("Object.prototype.toString.call(new Uint8Array(1))"),
            "[object Uint8Array]"
        );
    }

    #[test]
    fn data_view_reads_and_writes_with_byte_order() {
        assert_eq!(
            run("var d = new DataView(new ArrayBuffer(4)); d.setUint32(0, 0x01020304); d.getUint8(0)"),
            "1",
            "the default is big endian"
        );
        assert_eq!(
            run("var d = new DataView(new ArrayBuffer(4)); d.setUint32(0, 0x01020304, true); d.getUint8(0)"),
            "4",
            "little endian when asked"
        );
        assert_eq!(
            run("var d = new DataView(new ArrayBuffer(8)); d.setFloat64(0, 1.5); d.getFloat64(0)"),
            "1.5"
        );
        assert_eq!(
            run("var d = new DataView(new ArrayBuffer(2)); d.setInt16(0, -2); d.getInt16(0)"),
            "-2"
        );
        assert_eq!(
            run("var d = new DataView(new ArrayBuffer(8)); d.setBigInt64(0, -1n); String(d.getBigInt64(0))"),
            "-1"
        );
        assert_eq!(run("new DataView(new ArrayBuffer(8), 2).byteLength"), "6");
        assert_eq!(run("new DataView(new ArrayBuffer(8), 2).byteOffset"), "2");
        assert!(run("new DataView(new ArrayBuffer(2)).getUint32(0)").contains("Error"));
    }

    #[test]
    fn half_precision_round_trips() {
        assert_eq!(run("var a = new Float16Array(1); a[0] = 1.5; a[0]"), "1.5");
        assert_eq!(run("var a = new Float16Array(1); a[0] = 0; a[0]"), "0");
        assert_eq!(run("var a = new Float16Array(1); a[0] = -2; a[0]"), "-2");
        assert_eq!(
            run("var a = new Float16Array(1); a[0] = 100000; a[0]"),
            "Infinity",
            "values above the range saturate"
        );
        assert_eq!(
            run("var a = new Float16Array(1); a[0] = NaN; String(a[0])"),
            "NaN"
        );
    }

    #[test]
    fn detaching_a_buffer_empties_its_views() {
        assert_eq!(
            run("var b = new ArrayBuffer(4); var a = new Uint8Array(b); b.transfer(); a.length"),
            "0"
        );
        assert_eq!(
            run("var b = new ArrayBuffer(4); b.transfer(); b.detached"),
            "true"
        );
        assert_eq!(
            run("var b = new ArrayBuffer(4); var c = b.transfer(); c.byteLength"),
            "4"
        );
    }
}

#[cfg(test)]
mod proxy_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn get_and_set_traps() {
        assert_eq!(
            run("var p = new Proxy({}, {get: function () { return 42; }}); p.anything"),
            "42"
        );
        assert_eq!(
            run("var log = ''; var p = new Proxy({}, {get: function (t, k) { log = k; return 1; }}); p.foo; log"),
            "foo"
        );
        assert_eq!(
            run("var t = {}; var p = new Proxy(t, {set: function (o, k, v) { o[k] = v * 2; return true; }}); p.x = 5; t.x"),
            "10"
        );
        // With no trap the operation falls through to the target.
        assert_eq!(run("var p = new Proxy({a: 1}, {}); p.a"), "1");
        assert_eq!(
            run("var t = {}; var p = new Proxy(t, {}); p.a = 3; t.a"),
            "3"
        );
    }

    #[test]
    fn has_delete_and_own_keys_traps() {
        assert_eq!(
            run("var p = new Proxy({}, {has: function () { return true; }}); 'zzz' in p"),
            "true"
        );
        assert_eq!(
            run("var t = {a: 1}; var p = new Proxy(t, {deleteProperty: function (o, k) { delete o[k]; return true; }}); delete p.a; 'a' in t"),
            "false"
        );
        assert_eq!(
            run("var p = new Proxy({}, {ownKeys: function () { return ['x', 'y']; }, getOwnPropertyDescriptor: function () { return {value: 1, enumerable: true, configurable: true}; }}); Object.keys(p).join(',')"),
            "x,y"
        );
        assert_eq!(
            run("var p = new Proxy({a: 1, b: 2}, {}); Reflect.ownKeys(p).join(',')"),
            "a,b"
        );
    }

    #[test]
    fn apply_and_construct_traps() {
        assert_eq!(
            run("var p = new Proxy(function () {}, {apply: function () { return 7; }}); p()"),
            "7"
        );
        assert_eq!(
            run("var p = new Proxy(function () {}, {apply: function (t, th, a) { return a.length; }}); p(1, 2, 3)"),
            "3"
        );
        assert_eq!(
            run("var p = new Proxy(function () {}, {construct: function () { return {v: 9}; }}); new p().v"),
            "9"
        );
        assert_eq!(run("typeof new Proxy(function () {}, {})"), "function");
        assert_eq!(run("typeof new Proxy({}, {})"), "object");
        // Constructing a proxy with no trap forwards to the target.
        assert_eq!(
            run("function F() { this.x = 1; } var p = new Proxy(F, {}); new p().x"),
            "1"
        );
    }

    #[test]
    fn prototype_traps() {
        assert_eq!(
            run("var p = new Proxy({}, {getPrototypeOf: function () { return null; }}); String(Object.getPrototypeOf(p))"),
            "null"
        );
        assert_eq!(
            run("var p = new Proxy({}, {}); Object.getPrototypeOf(p) === Object.prototype"),
            "true"
        );
        assert_eq!(
            run("var p = new Proxy({}, {isExtensible: function () { return true; }}); Object.isExtensible(p)"),
            "true"
        );
    }

    #[test]
    fn revoked_proxies_reject_every_operation() {
        assert_eq!(run("var r = Proxy.revocable({a: 1}, {}); r.proxy.a"), "1");
        assert!(
            run("var r = Proxy.revocable({a: 1}, {}); r.revoke(); r.proxy.a").contains("revoked")
        );
        assert!(
            run("var r = Proxy.revocable({}, {}); r.revoke(); 'a' in r.proxy").contains("revoked")
        );
    }

    #[test]
    fn invariants_are_enforced() {
        // A trap may not contradict a non-configurable, non-writable property.
        assert!(run(
            "var t = {}; Object.defineProperty(t, 'a', {value: 1, writable: false, configurable: false}); var p = new Proxy(t, {get: function () { return 2; }}); p.a"
        )
        .contains("non-configurable"));
        // Nor hide one from `has`.
        assert!(run(
            "var t = {}; Object.defineProperty(t, 'a', {value: 1, configurable: false}); var p = new Proxy(t, {has: function () { return false; }}); 'a' in p"
        )
        .contains("non-configurable"));
    }

    #[test]
    fn reflect_mirrors_the_internal_methods() {
        assert_eq!(run("Reflect.get({a: 1}, 'a')"), "1");
        assert_eq!(run("var o = {}; Reflect.set(o, 'a', 2); o.a"), "2");
        assert_eq!(run("Reflect.has({a: 1}, 'a')"), "true");
        assert_eq!(
            run("var o = {a: 1}; Reflect.deleteProperty(o, 'a'); 'a' in o"),
            "false"
        );
        assert_eq!(run("Reflect.ownKeys({a: 1, b: 2}).join(',')"), "a,b");
        assert_eq!(
            run("Reflect.getPrototypeOf([]) === Array.prototype"),
            "true"
        );
        assert_eq!(run("Reflect.isExtensible({})"), "true");
        assert_eq!(
            run("var o = {}; Reflect.preventExtensions(o); Object.isExtensible(o)"),
            "false"
        );
        assert_eq!(
            run("Reflect.apply(function (a, b) { return a + b; }, null, [1, 2])"),
            "3"
        );
        assert_eq!(
            run("function F(x) { this.x = x; } Reflect.construct(F, [5]).x"),
            "5"
        );
        assert_eq!(
            run("var o = {}; Reflect.defineProperty(o, 'a', {value: 1}); o.a"),
            "1"
        );
        assert_eq!(
            run("Reflect.getOwnPropertyDescriptor({a: 1}, 'a').value"),
            "1"
        );
        assert_eq!(
            run("String(Reflect.getOwnPropertyDescriptor({}, 'a'))"),
            "undefined"
        );
        assert_eq!(
            run("Object.prototype.toString.call(Reflect)"),
            "[object Reflect]"
        );
    }

    #[test]
    fn a_proxy_works_as_a_prototype() {
        assert_eq!(
            run("var p = new Proxy({}, {get: function (t, k) { return 'v:' + k; }}); var o = Object.create(p); o.anything"),
            "v:anything"
        );
    }
}

#[cfg(test)]
mod module_tests {
    use crate::context::Context;
    use crate::module::MapLoader;
    use crate::sys::prelude::*;

    /// Evaluate `main` against a set of named modules, then read `expr` from the
    /// main module's namespace.
    fn run(modules: &[(&str, &str)], expr: &str) -> String {
        let mut ctx = Context::new();
        let mut loader = MapLoader::new();
        for (name, src) in modules {
            loader.add(name, src);
        }
        let m = match ctx.load_module("main", &mut loader) {
            Ok(m) => m,
            Err(e) => return format!("Error: {}", ctx.format_exception(&e)),
        };
        if let Err(e) = ctx.link_module(&m) {
            return format!("Error: {}", ctx.format_exception(&e));
        }
        if let Err(e) = ctx.evaluate_module(&m) {
            return format!("Error: {}", ctx.format_exception(&e));
        }
        let ns = match ctx.module_namespace(&m) {
            Ok(n) => n,
            Err(e) => return format!("Error: {}", ctx.format_exception(&e)),
        };
        // Expose the namespace so the expression can reach the exports.
        let global = ctx.global();
        ctx.define_value(
            &global,
            "ns",
            crate::value::Value::Object(ns),
            crate::object::PropFlags::C_W,
        );
        match ctx.eval(expr) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn named_exports_and_imports() {
        assert_eq!(
            run(
                &[
                    ("main", "import { a } from 'dep'; export const b = a + 1;"),
                    ("dep", "export const a = 1;"),
                ],
                "ns.b"
            ),
            "2"
        );
        assert_eq!(
            run(
                &[("main", "export const x = 5; export const y = 6;")],
                "ns.x + ns.y"
            ),
            "11"
        );
        assert_eq!(
            run(
                &[
                    ("main", "import { a as z } from 'dep'; export const r = z;"),
                    ("dep", "export const a = 7;"),
                ],
                "ns.r"
            ),
            "7"
        );
    }

    #[test]
    fn default_exports() {
        assert_eq!(
            run(
                &[
                    ("main", "import d from 'dep'; export const r = d;"),
                    ("dep", "export default 42;"),
                ],
                "ns.r"
            ),
            "42"
        );
        assert_eq!(
            run(
                &[
                    ("main", "import f from 'dep'; export const r = f(2);"),
                    ("dep", "export default function (x) { return x * 3; }"),
                ],
                "ns.r"
            ),
            "6"
        );
        assert_eq!(run(&[("main", "export default 9;")], "ns.default"), "9");
    }

    #[test]
    fn function_and_class_exports() {
        assert_eq!(
            run(
                &[
                    ("main", "import { f } from 'dep'; export const r = f();"),
                    ("dep", "export function f() { return 'hi'; }"),
                ],
                "ns.r"
            ),
            "hi"
        );
        assert_eq!(
            run(
                &[
                    (
                        "main",
                        "import { C } from 'dep'; export const r = new C().v;"
                    ),
                    ("dep", "export class C { v = 3; }"),
                ],
                "ns.r"
            ),
            "3"
        );
        // A function is hoisted, so it can be used before its declaration.
        assert_eq!(
            run(
                &[("main", "export const r = f(); function f() { return 1; }")],
                "ns.r"
            ),
            "1"
        );
    }

    #[test]
    fn namespace_imports() {
        assert_eq!(
            run(
                &[
                    (
                        "main",
                        "import * as d from 'dep'; export const r = d.a + d.b;"
                    ),
                    ("dep", "export const a = 1; export const b = 2;"),
                ],
                "ns.r"
            ),
            "3"
        );
        assert_eq!(
            run(
                &[
                    (
                        "main",
                        "import * as d from 'dep'; export const r = Object.keys(d).join(',');"
                    ),
                    ("dep", "export const b = 1; export const a = 2;"),
                ],
                "ns.r"
            ),
            "a,b",
            "namespace keys are sorted, not in declaration order"
        );
    }

    #[test]
    fn imports_are_live_bindings() {
        // Reassigning in the exporter is visible through the import, which a
        // copied value would not be.
        assert_eq!(
            run(
                &[
                    (
                        "main",
                        "import { n, bump } from 'dep'; export const before = n; bump(); export const after = n;"
                    ),
                    ("dep", "export let n = 1; export function bump() { n = 2; }"),
                ],
                "ns.before + ',' + ns.after"
            ),
            "1,2"
        );
    }

    #[test]
    fn re_exports() {
        assert_eq!(
            run(
                &[
                    ("main", "import { a } from 'mid'; export const r = a;"),
                    ("mid", "export { a } from 'dep';"),
                    ("dep", "export const a = 4;"),
                ],
                "ns.r"
            ),
            "4"
        );
        assert_eq!(
            run(
                &[
                    (
                        "main",
                        "import { a, b } from 'mid'; export const r = a + b;"
                    ),
                    ("mid", "export * from 'dep';"),
                    ("dep", "export const a = 1; export const b = 2;"),
                ],
                "ns.r"
            ),
            "3"
        );
    }

    #[test]
    fn a_module_is_evaluated_once() {
        assert_eq!(
            run(
                &[
                    ("main", "import 'dep'; import 'dep'; import { n } from 'counter'; export const r = n.count;"),
                    ("dep", "import { n } from 'counter'; n.count++;"),
                    ("counter", "export const n = {count: 0};"),
                ],
                "ns.r"
            ),
            "1"
        );
    }

    #[test]
    fn modules_are_strict_and_have_their_own_scope() {
        // A module's top-level `var` does not become a global.
        assert_eq!(
            run(
                &[("main", "var local = 1; export const r = 1;")],
                "typeof globalThis.local"
            ),
            "undefined"
        );
        // Strict mode applies.
        assert!(run(&[("main", "undeclared = 1; export const r = 1;")], "ns.r").contains("Error"));
    }

    #[test]
    fn missing_modules_and_exports_are_reported() {
        assert!(run(&[("main", "import { a } from 'nope';")], "1").contains("not found"));
        assert!(run(
            &[
                (
                    "main",
                    "import { missing } from 'dep'; export const r = missing;"
                ),
                ("dep", "export const a = 1;"),
            ],
            "ns.r"
        )
        .contains("does not export"));
    }

    #[test]
    fn a_namespace_is_sealed() {
        assert_eq!(
            run(
                &[("main", "export const a = 1;")],
                "Object.isExtensible(ns)"
            ),
            "false"
        );
        assert_eq!(
            run(
                &[("main", "export const a = 1;")],
                "Object.prototype.toString.call(ns)"
            ),
            "[object Module]"
        );
    }

    #[test]
    fn cyclic_imports_resolve() {
        // A cycle sees the other module's bindings, which may still be in their
        // dead zone when it runs.
        assert_eq!(
            run(
                &[
                    ("main", "import { b } from 'dep'; export function a() { return 1; } export const r = b();"),
                    ("dep", "import { a } from 'main'; export function b() { return a() + 1; }"),
                ],
                "ns.r"
            ),
            "2"
        );
    }
}

#[cfg(test)]
mod private_member_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn private_fields() {
        assert_eq!(
            run("class C { #x = 1; get() { return this.#x; } } new C().get()"),
            "1"
        );
        assert_eq!(
            run("class C { #x = 1; bump() { this.#x++; return this.#x; } } new C().bump()"),
            "2"
        );
        assert_eq!(
            run("class C { #x = 1; set(v) { this.#x = v; return this.#x; } } new C().set(9)"),
            "9"
        );
        // A private field is invisible to every ordinary reflection.
        assert_eq!(run("class C { #x = 1; } Object.keys(new C()).length"), "0");
        assert_eq!(
            run("class C { #x = 1; } Object.getOwnPropertyNames(new C()).length"),
            "0"
        );
        assert_eq!(run("class C { #x = 1; } JSON.stringify(new C())"), "{}");
    }

    #[test]
    fn private_methods_and_accessors() {
        assert_eq!(
            run("class C { #m() { return 5; } call() { return this.#m(); } } new C().call()"),
            "5"
        );
        assert_eq!(
            run("class C { #v = 2; get #doubled() { return this.#v * 2; } read() { return this.#doubled; } } new C().read()"),
            "4"
        );
    }

    #[test]
    fn private_access_on_a_foreign_object_throws() {
        assert!(
            run("class C { #x = 1; static read(o) { return o.#x; } } C.read({})")
                .contains("private member")
        );
        assert!(
            run("class C { #x = 1; static read(o) { return o.#x; } } C.read(null)")
                .contains("non-object")
        );
    }

    #[test]
    fn the_in_operator_tests_for_a_private_field() {
        assert_eq!(
            run("class C { #x = 1; static has(o) { return #x in o; } } C.has(new C())"),
            "true"
        );
        assert_eq!(
            run("class C { #x = 1; static has(o) { return #x in o; } } C.has({})"),
            "false"
        );
    }

    #[test]
    fn two_classes_have_distinct_private_names() {
        // The same spelling in two classes must not collide.
        assert_eq!(
            run("class A { #x = 1; get() { return this.#x; } } class B { #x = 2; get() { return this.#x; } } new A().get() + ',' + new B().get()"),
            "1,2"
        );
        assert_eq!(
            run("class A { #x = 1; static has(o) { return #x in o; } } class B { #x = 2; } A.has(new B())"),
            "false",
            "B's #x is a different private name"
        );
    }

    #[test]
    fn static_private_members() {
        assert_eq!(
            run("class C { static #n = 3; static get() { return C.#n; } } C.get()"),
            "3"
        );
    }

    #[test]
    fn private_members_are_inherited_through_the_method_not_the_field() {
        // A subclass instance carries the base class's private field, because
        // the base constructor installed it.
        assert_eq!(
            run("class A { #x = 7; read() { return this.#x; } } class B extends A {} new B().read()"),
            "7"
        );
    }
}

#[cfg(test)]
mod remaining_builtin_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn uri_encoding() {
        assert_eq!(run("encodeURIComponent('a b')"), "a%20b");
        assert_eq!(run("encodeURIComponent('a/b')"), "a%2Fb");
        assert_eq!(run("encodeURI('a/b')"), "a/b", "the reserved set is kept");
        assert_eq!(run("encodeURIComponent('\\u00e9')"), "%C3%A9");
        assert_eq!(run("decodeURIComponent('a%20b')"), "a b");
        assert_eq!(run("decodeURIComponent('%C3%A9')"), "é");
        assert_eq!(run("decodeURI('a%2Fb')"), "a%2Fb", "reserved stays escaped");
        assert_eq!(
            run("decodeURIComponent(encodeURIComponent('a b/c?d'))"),
            "a b/c?d"
        );
        assert!(run("decodeURIComponent('%')").contains("malformed"));
        assert!(run("decodeURIComponent('%C3')").contains("malformed"));
        assert!(run("encodeURI('\\ud800')").contains("malformed"));
        assert_eq!(run("escape('a b')"), "a%20b");
        assert_eq!(run("unescape('a%20b')"), "a b");
        assert_eq!(run("unescape(escape('\\u1234'))"), "\u{1234}");
    }

    #[test]
    fn weak_ref() {
        assert_eq!(run("var o = {}; new WeakRef(o).deref() === o"), "true");
        // Reference counting reclaims an unreferenced target immediately, so a
        // `WeakRef` to a temporary reports it as already gone. The
        // specification permits `deref` to return `undefined` at any point
        // after the target becomes unreachable, so this is conforming -- but it
        // happens sooner here than under a tracing collector.
        assert_eq!(run("typeof new WeakRef({}).deref()"), "undefined");
        assert_eq!(run("var o = {}; typeof new WeakRef(o).deref()"), "object");
        assert!(run("new WeakRef(1)").contains("must be an object"));
        assert_eq!(
            run("Object.prototype.toString.call(new WeakRef({}))"),
            "[object WeakRef]"
        );
        assert_eq!(
            run("typeof new FinalizationRegistry(function () {})"),
            "object"
        );
        assert!(run("new FinalizationRegistry(1)").contains("callable"));
    }

    #[test]
    fn atomics_on_a_typed_array() {
        assert_eq!(
            run("var a = new Int32Array(2); Atomics.store(a, 0, 5); Atomics.load(a, 0)"),
            "5"
        );
        assert_eq!(
            run("var a = new Int32Array(1); a[0] = 1; Atomics.add(a, 0, 2); a[0]"),
            "3"
        );
        assert_eq!(
            run("var a = new Int32Array(1); a[0] = 1; Atomics.add(a, 0, 2)"),
            "1",
            "the old value is returned"
        );
        assert_eq!(
            run("var a = new Int32Array(1); a[0] = 6; Atomics.and(a, 0, 3); a[0]"),
            "2"
        );
        assert_eq!(
            run("var a = new Int32Array(1); a[0] = 1; Atomics.exchange(a, 0, 9); a[0]"),
            "9"
        );
        assert_eq!(
            run("var a = new Int32Array(1); a[0] = 1; Atomics.compareExchange(a, 0, 1, 7); a[0]"),
            "7"
        );
        assert_eq!(
            run("var a = new Int32Array(1); a[0] = 1; Atomics.compareExchange(a, 0, 2, 7); a[0]"),
            "1",
            "a mismatched expectation leaves the value alone"
        );
        assert_eq!(run("Atomics.isLockFree(4)"), "true");
        assert!(run("Atomics.add(new Float64Array(1), 0, 1)").contains("element type"));
        assert!(run("Atomics.load(new Int32Array(1), 5)").contains("out of range"));
    }

    #[test]
    fn array_copy_within_and_flat_map() {
        assert_eq!(run("[1,2,3,4,5].copyWithin(0, 3).join(',')"), "4,5,3,4,5");
        assert_eq!(
            run("[1,2,3,4,5].copyWithin(1, 3, 4).join(',')"),
            "1,4,3,4,5"
        );
        assert_eq!(
            run("[1,2].flatMap(function (x) { return [x, x * 2]; }).join(',')"),
            "1,2,2,4"
        );
        assert_eq!(
            run("[1,2].flatMap(function (x) { return [[x]]; }).length"),
            "2",
            "only one level is flattened"
        );
    }

    #[test]
    fn change_by_copy_array_methods() {
        assert_eq!(
            run("var a = [3,1,2]; a.toSorted().join(',') + '|' + a.join(',')"),
            "1,2,3|3,1,2"
        );
        assert_eq!(
            run("var a = [1,2]; a.toReversed().join(',') + '|' + a.join(',')"),
            "2,1|1,2"
        );
        assert_eq!(run("[1,2,3].toSpliced(1, 1).join(',')"), "1,3");
        assert_eq!(run("[1,2,3].toSpliced(1, 0, 9).join(',')"), "1,9,2,3");
        assert_eq!(run("[1,2,3].with(1, 9).join(',')"), "1,9,3");
        assert_eq!(run("[1,2,3].with(-1, 9).join(',')"), "1,2,9");
        assert!(run("[1].with(5, 0)").contains("out of range"));
    }

    #[test]
    fn object_statics_added_later() {
        assert_eq!(run("Object.hasOwn({a: 1}, 'a')"), "true");
        assert_eq!(run("Object.hasOwn({}, 'a')"), "false");
        assert_eq!(
            run("Object.keys(Object.getOwnPropertyDescriptors({a: 1, b: 2})).join(',')"),
            "a,b"
        );
        assert_eq!(run("Object.getOwnPropertyDescriptors({a: 1}).a.value"), "1");
        assert_eq!(
            run("var g = Object.groupBy([1,2,3,4], function (n) { return n % 2 ? 'odd' : 'even'; }); g.odd.join(',')"),
            "1,3"
        );
        assert_eq!(
            run("var g = Object.groupBy([1,2], function () { return 'k'; }); Object.getPrototypeOf(g) === null"),
            "true"
        );
    }

    #[test]
    #[cfg(feature = "unicode-normalize")]
    fn string_well_formedness_and_normalize() {
        assert_eq!(run("'abc'.isWellFormed()"), "true");
        assert_eq!(run("'\\ud800'.isWellFormed()"), "false");
        assert_eq!(run("'\\ud83d\\ude00'.isWellFormed()"), "true");
        assert_eq!(run("'\\ud800'.toWellFormed().charCodeAt(0)"), "65533");
        assert_eq!(run("'abc'.normalize()"), "abc");
        assert_eq!(run("'abc'.normalize('NFC')"), "abc");
        assert!(run("'abc'.normalize('XX')").contains("NFC"));
        assert_eq!(run("'  a  '.trimLeft()"), "a  ");
        assert_eq!(run("'  a  '.trimRight()"), "  a");
    }
}

#[cfg(test)]
mod finally_tests {
    use crate::context::Context;
    use crate::sys::prelude::*;

    fn run(src: &str) -> String {
        let mut ctx = Context::new();
        match ctx.eval(src) {
            Ok(v) => ctx
                .to_rust_string(&v)
                .unwrap_or_else(|_| "<unprintable>".to_string()),
            Err(e) => format!("Error: {}", ctx.format_exception(&e)),
        }
    }

    #[test]
    fn finally_runs_on_every_exit_path() {
        // Normal completion.
        assert_eq!(run("var s=''; try { s+='t'; } finally { s+='f'; } s"), "tf");
        // A caught throw.
        assert_eq!(
            run("var s=''; try { s+='t'; throw 1; } catch (e) { s+='c'; } finally { s+='f'; } s"),
            "tcf"
        );
        // An uncaught throw still runs it.
        assert_eq!(
            run("var s=''; try { try { throw 1; } finally { s+='f'; } } catch (e) {} s"),
            "f"
        );
    }

    #[test]
    fn finally_runs_before_break_and_continue() {
        assert_eq!(
            run("var s=''; for(;;) { try { s+='t'; break; s+='X'; } finally { s+='f'; } } s"),
            "tf"
        );
        assert_eq!(
            run("var s=''; for (var i=0;i<2;i++) { try { s+='t'; continue; s+='X'; } finally { s+='f'; } } s"),
            "tftf"
        );
        // A labelled break out of two protected regions runs both, innermost
        // first.
        assert_eq!(
            run("var s=''; outer: for (var i=0;i<2;i++) { try { for (var j=0;j<2;j++) { try { s+='i'; break outer; } finally { s+='j'; } } } finally { s+='o'; } } s"),
            "ijo"
        );
        // A break targeting a loop *inside* the try runs no finally.
        assert_eq!(
            run("var s=''; try { for(;;) { s+='t'; break; } s+='a'; } finally { s+='f'; } s"),
            "taf"
        );
    }

    #[test]
    fn finally_runs_before_return() {
        assert_eq!(
            run("var s=''; function f() { try { s+='t'; return 1; } finally { s+='f'; } } f(); s"),
            "tf"
        );
        assert_eq!(
            run("function f() { try { return 'a'; } finally { return 'b'; } } f()"),
            "b",
            "a return in the finally overrides the one it interrupted"
        );
        // The returned expression is evaluated before the finally runs.
        assert_eq!(
            run(
                "var s=''; function f() { try { return (s+='t', 1); } finally { s+='f'; } } f(); s"
            ),
            "tf"
        );
        // The value survives the finally.
        assert_eq!(
            run("function f() { var x = 1; try { return x; } finally { x = 2; } } f()"),
            "1"
        );
    }

    #[test]
    fn nested_finallys_run_outward_on_return() {
        assert_eq!(
            run("var s=''; function f() { try { try { return 1; } finally { s+='i'; } } finally { s+='o'; } } f(); s"),
            "io"
        );
    }

    #[test]
    fn a_lexical_declaration_in_an_eval_goes_out_with_it() {
        // `var` is the only declaration an `eval` leaves behind: everything
        // lexical belongs to the evaluation's own scope, even at the top level
        // of a script, where a `var` becomes a property of the global object.
        assert_eq!(run("eval('let a = 1'); typeof a"), "undefined");
        assert_eq!(run("eval('const b = 1'); typeof b"), "undefined");
        assert_eq!(run("eval('class c {}'); typeof c"), "undefined");
        assert_eq!(run("eval('var d = 1'); typeof d"), "number");
        assert_eq!(run("eval('function e() {}'); typeof e"), "function");
        // The binding is there while the evaluated code runs.
        assert_eq!(run("eval('let f = 7; f')"), "7");
        // The same inside a function, where a `var` joins the caller's scope.
        assert_eq!(
            run("function f() { eval('let g = 1; var h = 2'); return [typeof g, typeof h].join() } f()"),
            "undefined,number"
        );
        // An indirect `eval` runs in the global scope but keeps its lexicals
        // to itself all the same.
        assert_eq!(
            run("(0, eval)('let i = 1; typeof i') + ',' + typeof i"),
            "number,undefined"
        );
        // An enclosing binding of the same name is untouched.
        assert_eq!(run("let j = 'out'; eval(\"let j = 'in'\"); j"), "out");
    }

    #[test]
    fn a_var_in_an_eval_may_not_redeclare_a_lexical_binding() {
        // The `var` reaches out to the variable environment, crossing the
        // lexical binding on its way, which is an error rather than a shadow.
        assert!(run("let a = 1; eval('var a = 2')").starts_with("Error: SyntaxError"));
        assert!(run("let b = 1; eval('{ var b = 2 }')").starts_with("Error: SyntaxError"));
        assert!(run("let c = 1; eval('function c() {}')").starts_with("Error: SyntaxError"));
        assert!(run("function f() { let d = 1; eval('var d = 2') } f()")
            .starts_with("Error: SyntaxError"));
        assert!(run("function f() { { let e = 1; eval('var e = 2') } } f()")
            .starts_with("Error: SyntaxError"));
        // A binding of an enclosing function is a different variable
        // environment, so the `var` shadows it instead -- including a `const`,
        // which assigning to it must not reach.
        assert_eq!(
            run("const g = 1; function f() { eval('var g = 2'); return g } f() + ',' + g"),
            "2,1"
        );
        // A `catch` parameter is exempt, and so is a parameter.
        assert_eq!(
            run("try { throw 1 } catch (h) { eval('var h = 2'); h }"),
            "2"
        );
        assert_eq!(
            run("function f(i) { eval('var i = 2'); return i } f(1)"),
            "2"
        );
        // Strict evaluated code has a variable environment of its own.
        assert_eq!(
            run("function f() { let j = 1; eval('\"use strict\"; var j = 2'); return j } f()"),
            "1"
        );
    }

    #[test]
    fn a_scope_may_not_declare_the_same_name_twice() {
        for src in [
            "let a = 1; let a = 2",
            "let a = 1; const a = 2",
            "let a = 1; var a = 2",
            "var a = 1; let a = 2",
            "let a = 1; class a {}",
            "class a {} class a {}",
            "let a = 1; function a() {}",
            "function a() {} let a = 1",
            "{ let a = 1; let a = 2 }",
            "{ let a = 1; var a = 2 }",
            // A `var` in a block belongs to the scope the block is in.
            "{ let a = 1; { var a = 2 } }",
            "{ let a = 1; function a() {} }",
            // Every case of a switch is one scope.
            "switch (1) { case 1: let a = 1; case 2: let a = 2 }",
            // A lexical declaration may not repeat a parameter, or a `catch`
            // parameter, which share the scope it goes into.
            "function f(a) { let a }",
            "try {} catch (a) { let a }",
        ] {
            assert!(
                run(src).starts_with("Error: SyntaxError"),
                "expected a SyntaxError from: {src}"
            );
        }
        for src in [
            // A function body's own `var`s and function declarations may
            // repeat, and Annex B.3.4 lets a sloppy block repeat one too.
            "function a() {} function a() {}",
            "{ function a() {} function a() {} }",
            "function f(a) { var a }",
            "try {} catch (a) { var a }",
            // A nested scope shadows rather than redeclares.
            "let a = 1; { let a = 2 }",
            "function f(a) { { let a } }",
            "try {} catch (a) { { let a } }",
            "for (let a of []) { let a }",
        ] {
            assert!(
                !run(src).starts_with("Error:"),
                "expected no error from: {src}, got {}",
                run(src)
            );
        }
    }

    #[test]
    fn a_parameter_name_may_repeat_only_where_nothing_can_tell() {
        // A simple list in sloppy code is the one place two parameters may
        // share a name, and the last of them wins.
        assert_eq!(run("function f(a, a) { return a } f(1, 2)"), "2");
        for src in [
            "function f(a, a) { 'use strict' }",
            "(a, a) => 1",
            "function f(a = 1, a) {}",
            "function f(a, [a]) {}",
            "({ m(a, a) {} })",
        ] {
            assert!(
                run(src).starts_with("Error: SyntaxError"),
                "expected a SyntaxError from: {src}"
            );
        }
    }

    #[test]
    fn a_parameter_list_with_an_expression_scopes_the_body_separately() {
        // The body's `var a` is a new binding seeded from the parameter, so
        // the closure the list made still sees the argument.
        assert_eq!(
            run("function f(a, b = () => a) { var a = 2; return b() } f(1)"),
            "1"
        );
        // A simple list has one scope, where the two names are one binding.
        assert_eq!(run("function f(a) { var a; return a } f(1)"), "1");
        assert_eq!(run("function f(a) { var a = 2; return a } f(1)"), "2");
        // Every parameter exists, in its dead zone, before the first
        // initialiser runs: one naming a later parameter throws rather than
        // finding a global of that name.
        assert!(
            run("var b = 9; (function (a = b, b = 1) {})()").starts_with("Error: ReferenceError")
        );
        assert!(run("(function (a = a) {})()").starts_with("Error: ReferenceError"));
        // An earlier parameter is initialised and may be used.
        assert_eq!(run("(function (a, b = a + 1) { return b })(1)"), "2");
        // A function in an initialiser captures the parameter, which the
        // pre-scan has to see even though it is not in the body.
        assert_eq!(run("function f(a, b = () => a) { return b() } f(1)"), "1");
        assert_eq!(
            run("function f(a, b = () => { a = 5; return a }) { b(); return a } f(1)"),
            "5"
        );
        assert_eq!(
            run("function f([a], b = () => a) { return b() } f([3])"),
            "3"
        );
    }

    #[test]
    fn a_var_in_an_eval_is_the_parameter_of_that_name() {
        // A parameter is part of the function's variable environment, so a
        // `var` of the same name in evaluated code is that same binding --
        // including for a closure that captured it.
        assert_eq!(
            run("function f(i) { eval('var i = 2'); return i } f(1)"),
            "2"
        );
        assert_eq!(
            run("function f(i = 0) { eval('var i = 2'); return i } f(1)"),
            "2"
        );
        assert_eq!(
            run(
                "function f(i) { function k() { return i } eval('var i = 2'); \
                 return [i, k()].join() } f(1)"
            ),
            "2,2"
        );
    }

    #[test]
    fn an_arguments_object_is_not_an_array() {
        assert_eq!(
            run("function f() { return [Array.isArray(arguments), \
                 Object.prototype.toString.call(arguments), \
                 Object.getPrototypeOf(arguments) === Object.prototype].join() } f(1)"),
            "false,[object Arguments],true"
        );
        // `concat` does not spread it, since it is not an array.
        assert_eq!(
            run("function f() { return [].concat(arguments).length } f(1, 2)"),
            "1"
        );
        // It carries the array iterator itself.
        assert_eq!(
            run(
                "function f() { return [arguments[Symbol.iterator] === Array.prototype.values, \
                 [...arguments].join()].join() } f(1, 2)"
            ),
            "true,1,2"
        );
        // Sloppy code has `callee`; strict code has an accessor that throws.
        assert_eq!(
            run("function f() { return arguments.callee === f } f()"),
            "true"
        );
        assert!(
            run("function f() { 'use strict'; return arguments.callee } f()")
                .starts_with("Error: TypeError")
        );
        // `length` is an ordinary property, not an array's.
        assert_eq!(
            run(
                "function f() { var d = Object.getOwnPropertyDescriptor(arguments, 'length'); \
                 return [d.writable, d.enumerable, d.configurable].join() } f(1)"
            ),
            "true,false,true"
        );
        assert_eq!(
            run("function f() { arguments.length = 0; return arguments[0] } f(1)"),
            "1",
            "assigning length does not truncate what is not an array"
        );
    }

    #[test]
    fn a_sloppy_function_shares_its_arguments_with_its_parameters() {
        // The parameter and the index are one binding, in both directions.
        assert_eq!(
            run("function f(a) { a = 2; return arguments[0] } f(1)"),
            "2"
        );
        assert_eq!(
            run("function f(a) { arguments[0] = 9; return a } f(1)"),
            "9"
        );
        assert_eq!(
            run("function f(a) { var g = function () { a = 3 }; g(); return arguments[0] } f(1)"),
            "3",
            "a closure writing the parameter writes what the object reads"
        );
        // Only the arguments that were passed, and that a parameter was bound
        // to, are shared.
        assert_eq!(
            run("function f(a, b) { b = 7; return arguments[1] } f(1)"),
            "undefined"
        );
        assert_eq!(run("function f(a) { return arguments[1] } f(1, 2)"), "2");
        // The sharing ends where the spec says it does.
        assert_eq!(
            run("function f(a) { delete arguments[0]; a = 3; return [arguments[0], a].join() } f(1)"),
            ",3"
        );
        assert_eq!(
            run("function f(a) { Object.defineProperty(arguments, '0', { value: 4 }); return a } f(1)"),
            "4",
            "redefining the value writes it through to the parameter"
        );
        assert_eq!(
            run(
                "function f(a) { Object.defineProperty(arguments, '0', { writable: false }); \
                 a = 5; return arguments[0] } f(1)"
            ),
            "1"
        );
        assert_eq!(
            run("function f(a) { Object.freeze(arguments); a = 2; return arguments[0] } f(1)"),
            "1"
        );
        // A descriptor still reads as the data property it is.
        assert_eq!(
            run(
                "function f(a) { a = 2; var d = Object.getOwnPropertyDescriptor(arguments, '0'); \
                 return [d.value, d.writable, d.enumerable, d.configurable].join() } f(1)"
            ),
            "2,true,true,true"
        );
        // Strict code, a default, and a rest parameter all take the snapshot.
        assert_eq!(
            run("function f(a) { 'use strict'; a = 2; return arguments[0] } f(1)"),
            "1"
        );
        assert_eq!(
            run("function f(a = 1) { a = 2; return arguments[0] } f(1)"),
            "1"
        );
        assert_eq!(
            run("function f(...a) { a[0] = 2; return arguments[0] } f(1)"),
            "1"
        );
    }

    #[test]
    fn the_restricted_properties_of_a_function_refuse_to_be_read() {
        // `caller` and `arguments` are poisoned accessors on
        // `Function.prototype`, which is what keeps a strict function's caller
        // out of reach.
        assert!(run("function f() { 'use strict' } f.caller").starts_with("Error: TypeError"));
        assert!(run("function f() { 'use strict' } f.arguments").starts_with("Error: TypeError"));
        assert_eq!(
            run(
                "var d = Object.getOwnPropertyDescriptor(Function.prototype, 'caller'); \
                 [typeof d.get, d.get === d.set, d.enumerable, d.configurable].join()"
            ),
            "function,true,false,true"
        );
        // One function serves every one of them.
        assert_eq!(
            run(
                "Object.getOwnPropertyDescriptor(Function.prototype, 'caller').get === \
                 Object.getOwnPropertyDescriptor(Function.prototype, 'arguments').set"
            ),
            "true"
        );
        // A function has no own property of either name.
        assert_eq!(
            run("var f = function () {}; [f.hasOwnProperty('caller'), \
                 f.hasOwnProperty('arguments')].join()"),
            "false,false"
        );
    }
}
