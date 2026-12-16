//! The parser: tokens in, [`Program`] out.
//!
//! Two places in the grammar cannot be decided by lookahead alone:
//!
//! * A parenthesised list is either an expression or an arrow function's
//!   parameters, and `()` or `(a, ...b)` are only legal as the latter.
//! * An object or array literal is either an expression or a destructuring
//!   pattern, decided by whether a `=` or `=>` follows.
//!
//! The first is handled by speculative parsing with a rewind (see
//! [`Parser::checkpoint`]); the second by parsing the expression form and then
//! reinterpreting the node as a pattern, which is what
//! [`Parser::expr_to_pattern`] does. Both mirror the "cover grammar" the
//! specification describes, and both are markedly easier on a tree than they
//! would be when emitting bytecode directly.

use crate::ast::*;
use crate::lexer::{
    Interner, LexResult, Lexer, Punct, Regexp, SyntaxError, TemplatePart, Token, TokenKind,
};
use crate::string::JsStr;
use crate::sys::prelude::*;

/// Parser state that has to be saved and restored for a speculative parse.
struct Checkpoint {
    lexer_pos: usize,
    lexer_line: u32,
    tok: Token,
    strict: bool,
}

/// Which constructs are legal at the current position.
#[derive(Clone, Copy, Default)]
struct Context {
    /// Inside a function body, so `return` is allowed.
    in_function: bool,
    /// Inside a generator, so `yield` is an operator rather than an identifier.
    in_generator: bool,
    /// Inside an async function, so `await` is an operator.
    in_async: bool,
    /// Inside a loop or switch, so an unlabelled `break` is allowed.
    in_breakable: bool,
    /// Inside a loop, so `continue` is allowed.
    in_iteration: bool,
    /// Inside a class with a superclass, so `super()` is allowed.
    in_derived_constructor: bool,
    /// Inside a method, so `super.x` is allowed.
    in_method: bool,
    /// Inside a class body, so `#private` names resolve.
    in_class: bool,
    /// Suppresses the `in` operator while parsing a `for` initialiser.
    no_in: bool,
}

/// What one level of a chain the parser folds without recursing will cost
/// whoever walks the tree afterwards.
///
/// Sized to match what the compiler spends on the same level, so that a chain
/// this parser accepts is one the compiler can still walk -- and comfortably
/// more than the tree's own drop needs, which is the one walk that cannot be
/// made to fail gracefully.
const FOLD_LEVEL_BYTES: usize = 512;

/// What one level of nesting is assumed to cost, for the targets where the
/// stack pointer cannot be read usefully.
///
/// Deliberately conservative: recursive descent spends several kilobytes on
/// an expression level, so this bounds the count well before the bytes run
/// out on the targets where the bytes can be counted at all.
const LEVEL_BYTES: usize = 2048;

pub struct Parser<'a> {
    /// Where the stack stood when parsing began, and how far below that the
    /// parser may go before the source counts as too deeply nested.
    stack_base: usize,
    stack_headroom: usize,
    /// Nesting the parser builds without recursing -- a chain of binary
    /// operators folds to the left in a loop -- charged here because walking
    /// the result later will pay for it on the stack even though building it
    /// did not.
    charged: usize,
    /// Levels of nesting currently open.
    depth: u32,
    lexer: Lexer<'a>,
    tok: Token,
    /// Byte offset just past the previous token, which is where an inserted
    /// semicolon belongs.
    prev_end: usize,
    strict: bool,
    ctx: Context,
    // Decoded, syntactically direct calls only. Comments, member names,
    // regexps and optional calls cannot introduce dynamic bindings.
    pub(crate) direct_eval: bool,
    source_type: SourceType,
    intern: Interner,
}

impl<'a> Parser<'a> {
    /// Build a parser over `src`.
    ///
    /// The interner is shared with the lexer so that a name produced by either
    /// is the same allocation, which is what lets the compiler compare
    /// identifiers by pointer.
    pub fn new(src: &'a str, source_type: SourceType, intern: Interner) -> LexResult<Parser<'a>> {
        let mut lexer = Lexer::new(src, intern.clone());
        let tok = lexer.next(Regexp::Allowed)?;
        Ok(Parser {
            lexer,
            tok,
            prev_end: 0,
            // Modules are always strict, and their top level permits `await`.
            strict: source_type == SourceType::Module,
            ctx: Context {
                in_async: source_type == SourceType::Module,
                ..Context::default()
            },
            source_type,
            direct_eval: false,
            intern,
            stack_base: crate::context::approximate_stack_pointer(),
            stack_headroom: crate::context::DEFAULT_STACK_HEADROOM,
            charged: 0,
            depth: 0,
        })
    }

    /// How much host stack the parser -- and whatever later walks the tree it
    /// builds -- may use before the source is refused as too deeply nested.
    ///
    /// The default matches the interpreter's. A target with a small stack
    /// should say so, since the parser recurses through the host stack even
    /// though the interpreter does not.
    pub fn set_stack_headroom(&mut self, bytes: usize) {
        self.stack_headroom = bytes;
    }

    /// Refuse source that nests more deeply than the stack can walk.
    ///
    /// Recursive descent means a construct inside a construct is a call
    /// inside a call, so deep nesting is deep native recursion -- and the
    /// syntax tree it builds is walked by the compiler, and taken apart by
    /// its own drop, just as recursively. Without this the answer to a
    /// thousand open parentheses is a crashed process, and on a target with
    /// no guard page something worse than that.
    fn check_nesting(&mut self) -> LexResult<()> {
        // Two measures, because neither is enough on its own. The stack
        // pointer is exact where it can be read, but on WebAssembly the
        // addresses of locals live in a shadow stack that most frames never
        // touch, so it barely moves while the real call stack grows. Counting
        // levels catches that, at the price of assuming what a level costs.
        let sp = crate::context::approximate_stack_pointer();
        // The stack grows downwards on every supported target; a
        // `saturating_sub` keeps an unexpected direction from wrapping.
        let used = self.stack_base.saturating_sub(sp) + self.charged;
        if used > self.stack_headroom || self.depth > self.max_depth() {
            let mut e = self.error::<()>("too much nesting").unwrap_err();
            e.message = "maximum call stack size exceeded".into();
            e.over_stack = true;
            return Err(e);
        }
        Ok(())
    }

    /// How many levels of nesting the budget allows, assuming each costs
    /// [`LEVEL_BYTES`].
    fn max_depth(&self) -> u32 {
        ((self.stack_headroom / LEVEL_BYTES) as u32).max(8)
    }

    /// Enter a level of nesting, and refuse to if there is no room for it.
    fn enter(&mut self) -> LexResult<()> {
        self.depth += 1;
        self.check_nesting()
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    /// Allow the constructs a direct `eval` inherits from its caller.
    ///
    /// The evaluated code is part of the calling function, so `super`, `yield`
    /// and `await` mean there exactly what they mean at the call site.
    pub fn inherit_context(&mut self, in_method: bool, in_derived: bool, strict: bool) {
        self.ctx.in_method = in_method;
        self.ctx.in_derived_constructor = in_derived;
        self.ctx.in_function = true;
        self.strict = strict;
    }

    /// Parse a complete program.
    pub fn parse_program(&mut self) -> LexResult<Program> {
        let strict_directive = self.parse_directive_prologue()?;
        if strict_directive {
            self.strict = true;
        }
        let mut body = Vec::new();
        while !self.tok.is_eof() {
            body.push(self.parse_statement_list_item()?);
        }
        Ok(Program {
            body,
            source_type: self.source_type,
            strict: self.strict,
            own_use_strict: strict_directive,
        })
    }

    // ---- token plumbing ----------------------------------------------------

    fn error<T>(&self, message: impl Into<String>) -> LexResult<T> {
        Err(SyntaxError {
            message: message.into(),
            line: self.tok.line,
            column: 0,
            offset: self.tok.start,
            over_stack: false,
        })
    }

    /// Advance, treating a following `/` as the start of a regular expression.
    fn next_operand(&mut self) -> LexResult<()> {
        self.prev_end = self.tok.end;
        self.tok = self.lexer.next(Regexp::Allowed)?;
        Ok(())
    }

    /// Advance, treating a following `/` as division.
    fn next_operator(&mut self) -> LexResult<()> {
        self.prev_end = self.tok.end;
        self.tok = self.lexer.next(Regexp::Disallowed)?;
        Ok(())
    }

    fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            // Rewind to the start of the current token, not the lexer's
            // position, which has already run past it.
            lexer_pos: self.tok.start,
            // The lexer's *current* line, not the token's: restoring seeks to
            // the end of the token, and a multi-line token -- a template, a
            // block comment -- ends on a later line than it began.
            lexer_line: self.lexer.line(),
            tok: self.tok.clone(),
            strict: self.strict,
        }
    }

    fn restore(&mut self, cp: Checkpoint) {
        self.lexer.seek(cp.tok.end, cp.lexer_line);
        self.tok = cp.tok;
        self.strict = cp.strict;
        let _ = cp.lexer_pos;
    }

    #[inline]
    fn at(&self, p: Punct) -> bool {
        self.tok.is_punct(p)
    }

    /// Consume `p` if present.
    fn eat(&mut self, p: Punct) -> LexResult<bool> {
        if self.at(p) {
            self.next_operand()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Consume `p` if present, expecting an operator to follow.
    fn expect(&mut self, p: Punct) -> LexResult<()> {
        if !self.at(p) {
            return self.error(format!("expecting '{}'", p.as_str()));
        }
        self.next_operand()
    }

    fn expect_op(&mut self, p: Punct) -> LexResult<()> {
        if !self.at(p) {
            return self.error(format!("expecting '{}'", p.as_str()));
        }
        self.next_operator()
    }

    /// True when the current token is the given unescaped keyword.
    fn at_keyword(&self, kw: &str) -> bool {
        match &self.tok.kind {
            TokenKind::Ident { name, escaped } => !escaped && name.eq_str(kw),
            _ => false,
        }
    }

    /// True when the current token is a contextual keyword, whether or not it
    /// was escaped. Used where an escaped spelling is still an identifier.
    fn at_word(&self, kw: &str) -> bool {
        match &self.tok.kind {
            TokenKind::Ident { name, .. } => name.eq_str(kw),
            _ => false,
        }
    }

    fn eat_keyword(&mut self, kw: &str) -> LexResult<bool> {
        if self.at_keyword(kw) {
            self.next_operand()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn span_from(&self, start: usize, line: u32) -> Span {
        Span::new(start, self.prev_end, line)
    }

    fn intern(&mut self, s: &str) -> JsStr {
        self.intern.intern(s)
    }

    // ---- automatic semicolon insertion -------------------------------------

    /// Consume a statement-terminating semicolon, inserting one where the rules
    /// allow.
    fn semicolon(&mut self) -> LexResult<()> {
        if self.at(Punct::Semi) {
            self.next_operand()?;
            return Ok(());
        }
        // A semicolon is inserted before `}`, at end of input, and after a line
        // terminator.
        if self.at(Punct::RBrace) || self.tok.is_eof() || self.tok.newline_before {
            return Ok(());
        }
        self.error("expecting ';'")
    }

    /// True when a restricted production must end here: `return`, `throw`,
    /// `break`, `continue` and `yield` cannot be followed by a line terminator.
    fn restricted_end(&self) -> bool {
        self.tok.newline_before
            || self.at(Punct::Semi)
            || self.at(Punct::RBrace)
            || self.tok.is_eof()
    }

    // ---- directives --------------------------------------------------------

    /// Scan a directive prologue, returning whether it contains `"use strict"`.
    ///
    /// Directives are consumed as ordinary expression statements afterwards; this
    /// pass only has to notice the strictness, which must be known before the
    /// body is parsed.
    fn parse_directive_prologue(&mut self) -> LexResult<bool> {
        let mut strict = false;
        // A labelled block rather than a loop: this runs at most once, and
        // every exit below is an early one.
        'directive: {
            let TokenKind::String(_) = &self.tok.kind else {
                break 'directive;
            };
            let cp = self.checkpoint();
            // A directive is a string literal that is the whole statement, so
            // anything other than a terminator means it was an expression.
            let text = match &self.tok.kind {
                TokenKind::String(s) => s.clone(),
                _ => unreachable!(),
            };
            let raw_is_use_strict = self.directive_is_use_strict();
            self.next_operator()?;
            let ends_statement = self.at(Punct::Semi)
                || self.at(Punct::RBrace)
                || self.tok.is_eof()
                || self.tok.newline_before;
            if !ends_statement {
                self.restore(cp);
                break 'directive;
            }
            if raw_is_use_strict && text.eq_str("use strict") {
                strict = true;
            }
            self.restore(cp);
        }
        Ok(strict)
    }

    /// True when the current string token's *source text* is exactly
    /// `"use strict"` with no escapes, which is what makes it a directive.
    fn directive_is_use_strict(&self) -> bool {
        let raw = &self.lexer_source()[self.tok.start..self.tok.end];
        raw == "\"use strict\"" || raw == "'use strict'"
    }

    fn lexer_source(&self) -> &'a str {
        // The lexer owns the source; expose it for raw-text checks.
        self.lexer.source()
    }

    // ---- statements --------------------------------------------------------

    fn parse_statement_list_item(&mut self) -> LexResult<Stmt> {
        if self.at_keyword("function") {
            let start = self.tok.start;
            let line = self.tok.line;
            self.next_operand()?;
            let f = self.parse_function_rest(FunctionKind::Normal, true, start, line)?;
            return Ok(Stmt {
                span: self.span_from(start, line),
                kind: StmtKind::Function(Box::new(f)),
            });
        }
        if self.at_keyword("class") {
            let start = self.tok.start;
            let line = self.tok.line;
            self.next_operand()?;
            let c = self.parse_class_rest(true, start, line)?;
            return Ok(Stmt {
                span: self.span_from(start, line),
                kind: StmtKind::Class(Box::new(c)),
            });
        }
        if self.at_keyword("async") && self.peek_is_function_on_same_line()? {
            let start = self.tok.start;
            let line = self.tok.line;
            self.next_operand()?;
            self.next_operand()?; // `function`
            let kind = if self.at(Punct::Star) {
                self.next_operand()?;
                FunctionKind::AsyncGenerator
            } else {
                FunctionKind::Async
            };
            let f = self.parse_function_rest(kind, true, start, line)?;
            return Ok(Stmt {
                span: self.span_from(start, line),
                kind: StmtKind::Function(Box::new(f)),
            });
        }
        if self.at_keyword("let") && self.peek_starts_binding()? {
            return self.parse_var_statement(VarKind::Let);
        }
        if self.at_keyword("const") {
            return self.parse_var_statement(VarKind::Const);
        }
        // `using x = r` and `await using x = r`: the declaration form only,
        // since `using` is otherwise an ordinary identifier.
        if self.at_keyword("using") && self.peek_starts_binding_name()? {
            return self.parse_var_statement(VarKind::Using);
        }
        if self.at_keyword("await") && self.peek_is_using()? {
            self.next_operand()?;
            return self.parse_var_statement(VarKind::AwaitUsing);
        }
        if self.source_type == SourceType::Module {
            if self.at_keyword("import") && !self.peek_is_import_call()? {
                return self.parse_import_declaration();
            }
            if self.at_keyword("export") {
                return self.parse_export_declaration();
            }
        }
        self.parse_statement()
    }

    fn parse_statement(&mut self) -> LexResult<Stmt> {
        self.enter()?;
        let r = self.parse_statement_nested();
        self.leave();
        r
    }

    fn parse_statement_nested(&mut self) -> LexResult<Stmt> {
        let start = self.tok.start;
        let line = self.tok.line;

        if let TokenKind::Punct(p) = self.tok.kind {
            match p {
                Punct::LBrace => {
                    let body = self.parse_block()?;
                    return Ok(Stmt {
                        span: self.span_from(start, line),
                        kind: StmtKind::Block(body),
                    });
                }
                Punct::Semi => {
                    self.next_operand()?;
                    return Ok(Stmt {
                        span: self.span_from(start, line),
                        kind: StmtKind::Empty,
                    });
                }
                _ => {}
            }
        }

        // Keyword-introduced statements.
        for (kw, f) in [
            (
                "if",
                Parser::parse_if as fn(&mut Self) -> LexResult<StmtKind>,
            ),
            ("do", Parser::parse_do_while),
            ("while", Parser::parse_while),
            ("for", Parser::parse_for),
            ("var", Parser::parse_var_stmt_kind),
            ("switch", Parser::parse_switch),
            ("try", Parser::parse_try),
            ("with", Parser::parse_with),
            ("return", Parser::parse_return),
            ("throw", Parser::parse_throw),
            ("break", Parser::parse_break),
            ("continue", Parser::parse_continue),
            ("debugger", Parser::parse_debugger),
        ] {
            if self.at_keyword(kw) {
                self.next_operand()?;
                let kind = f(self)?;
                return Ok(Stmt {
                    span: self.span_from(start, line),
                    kind,
                });
            }
        }

        // A labelled statement: `ident :`.
        if let TokenKind::Ident { name, escaped } = self.tok.kind.clone() {
            if !escaped || true {
                let cp = self.checkpoint();
                self.next_operator()?;
                if self.at(Punct::Colon) {
                    self.next_operand()?;
                    let body = self.parse_labelled_body()?;
                    return Ok(Stmt {
                        span: self.span_from(start, line),
                        kind: StmtKind::Labeled {
                            label: name,
                            body: Box::new(body),
                        },
                    });
                }
                self.restore(cp);
            }
        }

        let expr = self.parse_expression()?;
        self.semicolon()?;
        Ok(Stmt {
            span: self.span_from(start, line),
            kind: StmtKind::Expr(expr),
        })
    }

    /// The body of a labelled statement. A function declaration is allowed here
    /// in sloppy mode only.
    fn parse_labelled_body(&mut self) -> LexResult<Stmt> {
        if self.at_keyword("function") {
            if self.strict {
                return self.error("function declarations are not allowed here");
            }
            return self.parse_statement_list_item();
        }
        self.parse_statement()
    }

    fn parse_block(&mut self) -> LexResult<Vec<Stmt>> {
        self.expect(Punct::LBrace)?;
        let mut out = Vec::new();
        while !self.at(Punct::RBrace) {
            if self.tok.is_eof() {
                return self.error("expecting '}'");
            }
            out.push(self.parse_statement_list_item()?);
        }
        self.next_operator()?;
        Ok(out)
    }

    fn parse_if(&mut self) -> LexResult<StmtKind> {
        self.expect(Punct::LParen)?;
        let test = self.parse_expression()?;
        self.expect(Punct::RParen)?;
        let consequent = Box::new(self.parse_statement_or_function()?);
        let alternate = if self.eat_keyword("else")? {
            Some(Box::new(self.parse_statement_or_function()?))
        } else {
            None
        };
        Ok(StmtKind::If {
            test,
            consequent,
            alternate,
        })
    }

    /// Annex B allows a bare function declaration as the body of an `if` in
    /// sloppy mode.
    fn parse_statement_or_function(&mut self) -> LexResult<Stmt> {
        if !self.strict && self.at_keyword("function") {
            return self.parse_statement_list_item();
        }
        self.parse_statement()
    }

    fn parse_do_while(&mut self) -> LexResult<StmtKind> {
        let outer = self.ctx;
        self.ctx.in_breakable = true;
        self.ctx.in_iteration = true;
        let body = Box::new(self.parse_statement()?);
        self.ctx = outer;
        if !self.eat_keyword("while")? {
            return self.error("expecting 'while'");
        }
        self.expect(Punct::LParen)?;
        let test = self.parse_expression()?;
        self.expect_op(Punct::RParen)?;
        // The semicolon after `do...while(...)` is always optional.
        let _ = self.eat(Punct::Semi)?;
        Ok(StmtKind::DoWhile { body, test })
    }

    fn parse_while(&mut self) -> LexResult<StmtKind> {
        self.expect(Punct::LParen)?;
        let test = self.parse_expression()?;
        self.expect(Punct::RParen)?;
        let outer = self.ctx;
        self.ctx.in_breakable = true;
        self.ctx.in_iteration = true;
        let body = Box::new(self.parse_statement()?);
        self.ctx = outer;
        Ok(StmtKind::While { test, body })
    }

    fn parse_for(&mut self) -> LexResult<StmtKind> {
        let is_await = self.at_keyword("await") && {
            self.next_operand()?;
            true
        };
        self.expect(Punct::LParen)?;

        // Empty initialiser.
        if self.at(Punct::Semi) {
            self.next_operand()?;
            return self.parse_for_rest(None, is_await);
        }

        // A declaration initialiser.
        let decl_kind = if self.at_keyword("var") {
            Some(VarKind::Var)
        } else if self.at_keyword("const") {
            Some(VarKind::Const)
        } else if self.at_keyword("let") && self.peek_starts_binding()? {
            Some(VarKind::Let)
        } else if self.at_keyword("using") && self.peek_starts_binding()? {
            Some(VarKind::Using)
        } else {
            None
        };

        if let Some(kind) = decl_kind {
            self.next_operand()?;
            let pattern = self.parse_binding_pattern()?;

            // Annex B allows `for (var x = init in obj)` in sloppy mode; the
            // initialiser is evaluated and discarded.
            let mut legacy_init = None;
            if kind == VarKind::Var && !self.strict && self.at(Punct::Eq) {
                let save = self.checkpoint();
                self.next_operand()?;
                let outer = self.ctx.no_in;
                self.ctx.no_in = true;
                let e = self.parse_assignment_expr();
                self.ctx.no_in = outer;
                match e {
                    Ok(e) if self.at_keyword("in") => legacy_init = Some(e),
                    _ => self.restore(save),
                }
            }
            if let Some(init) = legacy_init {
                self.next_operand()?; // `in`
                let stmt = self.parse_for_in_of(
                    ForTarget::Declaration {
                        kind,
                        pattern: pattern.clone(),
                    },
                    false,
                    is_await,
                )?;
                // The discarded initialiser still runs, so it is kept as an
                // assignment ahead of the loop.
                return Ok(StmtKind::Block(vec![
                    Stmt {
                        span: init.span,
                        kind: StmtKind::Var {
                            kind,
                            decls: vec![VarDeclarator {
                                pattern,
                                init: Some(init),
                            }],
                        },
                    },
                    Stmt {
                        span: Span::default(),
                        kind: stmt,
                    },
                ]));
            }

            // `for (let x of ...)` / `for (let x in ...)`
            if self.at_keyword("of") || self.at_keyword("in") {
                let is_of = self.at_keyword("of");
                self.next_operand()?;
                return self.parse_for_in_of(
                    ForTarget::Declaration { kind, pattern },
                    is_of,
                    is_await,
                );
            }
            // A plain `for` with one or more declarators.
            let mut decls = Vec::new();
            let init = if self.at(Punct::Eq) {
                self.next_operand()?;
                let outer_no_in = self.ctx.no_in;
                self.ctx.no_in = true;
                let e = self.parse_assignment_expr()?;
                self.ctx.no_in = outer_no_in;
                Some(e)
            } else {
                None
            };
            decls.push(VarDeclarator { pattern, init });
            while self.eat(Punct::Comma)? {
                decls.push(self.parse_var_declarator(true)?);
            }
            self.expect(Punct::Semi)?;
            return self.parse_for_rest(Some(ForInit::Var { kind, decls }), is_await);
        }

        // An expression initialiser, which may turn out to be a for-in/of target.
        let outer_no_in = self.ctx.no_in;
        self.ctx.no_in = true;
        let expr = self.parse_expression()?;
        self.ctx.no_in = outer_no_in;

        if self.at_keyword("of") || self.at_keyword("in") {
            let is_of = self.at_keyword("of");
            self.next_operand()?;
            let target = self.expr_to_assign_target(expr)?;
            return self.parse_for_in_of(ForTarget::Target(target), is_of, is_await);
        }

        self.expect(Punct::Semi)?;
        self.parse_for_rest(Some(ForInit::Expr(expr)), is_await)
    }

    fn parse_for_rest(&mut self, init: Option<ForInit>, is_await: bool) -> LexResult<StmtKind> {
        if is_await {
            return self.error("'for await' requires 'of'");
        }
        let test = if self.at(Punct::Semi) {
            None
        } else {
            Some(self.parse_expression()?)
        };
        self.expect(Punct::Semi)?;
        let update = if self.at(Punct::RParen) {
            None
        } else {
            Some(self.parse_expression()?)
        };
        self.expect(Punct::RParen)?;
        let outer = self.ctx;
        self.ctx.in_breakable = true;
        self.ctx.in_iteration = true;
        let body = Box::new(self.parse_statement()?);
        self.ctx = outer;
        Ok(StmtKind::For {
            init: init.map(Box::new),
            test: test.map(Box::new),
            update: update.map(Box::new),
            body,
        })
    }

    fn parse_for_in_of(
        &mut self,
        left: ForTarget,
        is_of: bool,
        is_await: bool,
    ) -> LexResult<StmtKind> {
        if is_await && !is_of {
            return self.error("'for await' requires 'of'");
        }
        // `for...of` takes an AssignmentExpression, `for...in` an Expression.
        let right = if is_of {
            self.parse_assignment_expr()?
        } else {
            self.parse_expression()?
        };
        self.expect(Punct::RParen)?;
        let outer = self.ctx;
        self.ctx.in_breakable = true;
        self.ctx.in_iteration = true;
        let body = Box::new(self.parse_statement()?);
        self.ctx = outer;
        let (left, right) = (Box::new(left), Box::new(right));
        if is_of {
            Ok(StmtKind::ForOf {
                left,
                right,
                body,
                is_await,
            })
        } else {
            Ok(StmtKind::ForIn { left, right, body })
        }
    }

    fn parse_var_stmt_kind(&mut self) -> LexResult<StmtKind> {
        let decls = self.parse_var_declarators()?;
        self.semicolon()?;
        Ok(StmtKind::Var {
            kind: VarKind::Var,
            decls,
        })
    }

    /// `let` may not be the name of a lexical binding, in any mode.
    fn check_lexical_name(&self, p: &Pattern) -> LexResult<()> {
        let mut names = Vec::new();
        collect_pattern_names(p, &mut names);
        for n in &names {
            if n.eq_str("let") {
                return self.error("'let' may not be the name of a lexical binding");
            }
        }
        Ok(())
    }

    fn parse_var_statement(&mut self, kind: VarKind) -> LexResult<Stmt> {
        let start = self.tok.start;
        let line = self.tok.line;
        self.next_operand()?;
        let decls = self.parse_var_declarators()?;
        if kind.is_lexical() {
            for d in &decls {
                self.check_lexical_name(&d.pattern)?;
            }
        }
        self.semicolon()?;
        Ok(Stmt {
            span: self.span_from(start, line),
            kind: StmtKind::Var { kind, decls },
        })
    }

    fn parse_var_declarators(&mut self) -> LexResult<Vec<VarDeclarator>> {
        let mut out = vec![self.parse_var_declarator(false)?];
        while self.eat(Punct::Comma)? {
            out.push(self.parse_var_declarator(false)?);
        }
        Ok(out)
    }

    fn parse_var_declarator(&mut self, no_in: bool) -> LexResult<VarDeclarator> {
        let pattern = self.parse_binding_pattern()?;
        let init = if self.at(Punct::Eq) {
            self.next_operand()?;
            let outer = self.ctx.no_in;
            self.ctx.no_in = no_in;
            let e = self.parse_assignment_expr()?;
            self.ctx.no_in = outer;
            Some(e)
        } else {
            None
        };
        Ok(VarDeclarator { pattern, init })
    }

    fn parse_switch(&mut self) -> LexResult<StmtKind> {
        self.expect(Punct::LParen)?;
        let disc = self.parse_expression()?;
        self.expect(Punct::RParen)?;
        self.expect(Punct::LBrace)?;
        let outer = self.ctx;
        self.ctx.in_breakable = true;
        let mut cases = Vec::new();
        let mut seen_default = false;
        while !self.at(Punct::RBrace) {
            if self.tok.is_eof() {
                return self.error("expecting '}'");
            }
            let test = if self.eat_keyword("case")? {
                let e = self.parse_expression()?;
                Some(e)
            } else if self.eat_keyword("default")? {
                if seen_default {
                    return self.error("duplicate default clause in switch");
                }
                seen_default = true;
                None
            } else {
                return self.error("expecting 'case' or 'default'");
            };
            self.expect(Punct::Colon)?;
            let mut body = Vec::new();
            while !self.at(Punct::RBrace) && !self.at_keyword("case") && !self.at_keyword("default")
            {
                if self.tok.is_eof() {
                    return self.error("expecting '}'");
                }
                body.push(self.parse_statement_list_item()?);
            }
            cases.push(SwitchCase { test, body });
        }
        self.next_operator()?;
        self.ctx = outer;
        Ok(StmtKind::Switch {
            disc: Box::new(disc),
            cases,
        })
    }

    fn parse_try(&mut self) -> LexResult<StmtKind> {
        let block = self.parse_block()?;
        let handler = if self.eat_keyword("catch")? {
            let param = if self.eat(Punct::LParen)? {
                let p = self.parse_binding_pattern()?;
                self.expect(Punct::RParen)?;
                Some(p)
            } else {
                None
            };
            let body = self.parse_block()?;
            Some(CatchClause { param, body })
        } else {
            None
        };
        let finalizer = if self.eat_keyword("finally")? {
            Some(self.parse_block()?)
        } else {
            None
        };
        if handler.is_none() && finalizer.is_none() {
            return self.error("expecting 'catch' or 'finally'");
        }
        Ok(StmtKind::Try {
            block,
            handler: handler.map(Box::new),
            finalizer,
        })
    }

    fn parse_with(&mut self) -> LexResult<StmtKind> {
        if self.strict {
            return self.error("'with' is not allowed in strict mode");
        }
        self.expect(Punct::LParen)?;
        let object = self.parse_expression()?;
        self.expect(Punct::RParen)?;
        let body = Box::new(self.parse_statement()?);
        Ok(StmtKind::With { object, body })
    }

    fn parse_return(&mut self) -> LexResult<StmtKind> {
        if !self.ctx.in_function {
            return self.error("'return' outside of a function");
        }
        // `return` is a restricted production: a newline ends it.
        let arg = if self.restricted_end() {
            None
        } else {
            Some(self.parse_expression()?)
        };
        self.semicolon()?;
        Ok(StmtKind::Return(arg))
    }

    fn parse_throw(&mut self) -> LexResult<StmtKind> {
        if self.tok.newline_before {
            return self.error("no line terminator is allowed after 'throw'");
        }
        let e = self.parse_expression()?;
        self.semicolon()?;
        Ok(StmtKind::Throw(e))
    }

    fn parse_break(&mut self) -> LexResult<StmtKind> {
        let label = self.parse_optional_label()?;
        self.semicolon()?;
        Ok(StmtKind::Break(label))
    }

    fn parse_continue(&mut self) -> LexResult<StmtKind> {
        let label = self.parse_optional_label()?;
        self.semicolon()?;
        Ok(StmtKind::Continue(label))
    }

    fn parse_optional_label(&mut self) -> LexResult<Option<JsStr>> {
        if self.restricted_end() {
            return Ok(None);
        }
        match self.tok.kind.clone() {
            TokenKind::Ident { name, .. } => {
                self.next_operator()?;
                Ok(Some(name))
            }
            _ => Ok(None),
        }
    }

    fn parse_debugger(&mut self) -> LexResult<StmtKind> {
        self.semicolon()?;
        Ok(StmtKind::Debugger)
    }
}

// ---------------------------------------------------------------------------
// Lookahead helpers
// ---------------------------------------------------------------------------

impl<'a> Parser<'a> {
    /// Peek at the token after the current one without consuming it.
    fn peek(&mut self, regexp: Regexp) -> LexResult<Token> {
        let cp = self.checkpoint();
        self.prev_end = self.tok.end;
        let t = self.lexer.next(regexp)?;
        self.restore(cp);
        Ok(t)
    }

    /// `async function` -- but only when no line terminator intervenes, since
    /// `async` followed by a newline is just an identifier.
    fn peek_is_function_on_same_line(&mut self) -> LexResult<bool> {
        let t = self.peek(Regexp::Allowed)?;
        Ok(!t.newline_before
            && matches!(&t.kind, TokenKind::Ident { name, escaped }
            if !escaped && name.eq_str("function")))
    }

    /// Whether what follows `let` or `using` can begin a binding, which is what
    /// distinguishes the declaration from an identifier of the same name.
    fn peek_starts_binding(&mut self) -> LexResult<bool> {
        let t = self.peek(Regexp::Allowed)?;
        Ok(match &t.kind {
            TokenKind::Ident { name, .. } => {
                // `let in` and `let instanceof` are the operator, not a binding.
                !(name.eq_str("in") || name.eq_str("instanceof"))
            }
            TokenKind::Punct(Punct::LBracket) | TokenKind::Punct(Punct::LBrace) => true,
            _ => false,
        })
    }

    /// `using` binds a plain name only: `using [a] = x` is not a declaration.
    fn peek_starts_binding_name(&mut self) -> LexResult<bool> {
        let t = self.peek(Regexp::Allowed)?;
        Ok(match &t.kind {
            // A line break after `using` ends the statement instead.
            TokenKind::Ident { name, .. } => {
                !t.newline_before && !(name.eq_str("in") || name.eq_str("instanceof"))
            }
            _ => false,
        })
    }

    /// `await using x = r` at the head of a statement.
    fn peek_is_using(&mut self) -> LexResult<bool> {
        let t = self.peek(Regexp::Allowed)?;
        let is_using = matches!(&t.kind, TokenKind::Ident { name, escaped }
            if !escaped && name.eq_str("using"));
        Ok(is_using && !t.newline_before)
    }

    /// `import(` or `import.` is an expression, not a declaration.
    fn peek_is_import_call(&mut self) -> LexResult<bool> {
        let t = self.peek(Regexp::Disallowed)?;
        Ok(t.is_punct(Punct::LParen) || t.is_punct(Punct::Dot))
    }
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

impl<'a> Parser<'a> {
    /// `Expression` -- assignment expressions joined by the comma operator.
    fn parse_expression(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        let first = self.parse_assignment_expr()?;
        if !self.at(Punct::Comma) {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.eat(Punct::Comma)? {
            items.push(self.parse_assignment_expr()?);
        }
        Ok(Expr {
            span: self.span_from(start, line),
            kind: ExprKind::Sequence(items),
        })
    }

    /// `AssignmentExpression`, which also covers arrows, `yield`, and the
    /// destructuring forms of `=`.
    fn parse_assignment_expr(&mut self) -> LexResult<Expr> {
        self.enter()?;
        let r = self.parse_assignment_expr_nested();
        self.leave();
        r
    }

    fn parse_assignment_expr_nested(&mut self) -> LexResult<Expr> {
        if self.ctx.in_generator && self.at_keyword("yield") {
            return self.parse_yield();
        }

        // An arrow function is the one production that cannot be recognised
        // from its prefix, so try it speculatively.
        if let Some(arrow) = self.try_parse_arrow()? {
            return Ok(arrow);
        }

        let start = self.tok.start;
        let line = self.tok.line;
        let left = self.parse_conditional_expr()?;

        let op = match self.tok.kind {
            TokenKind::Punct(p) => match p {
                Punct::Eq => AssignOp::Assign,
                Punct::PlusEq => AssignOp::Add,
                Punct::MinusEq => AssignOp::Sub,
                Punct::StarEq => AssignOp::Mul,
                Punct::SlashEq => AssignOp::Div,
                Punct::PercentEq => AssignOp::Mod,
                Punct::StarStarEq => AssignOp::Pow,
                Punct::ShlEq => AssignOp::Shl,
                Punct::ShrEq => AssignOp::Shr,
                Punct::UShrEq => AssignOp::UShr,
                Punct::AmpEq => AssignOp::BitAnd,
                Punct::PipeEq => AssignOp::BitOr,
                Punct::CaretEq => AssignOp::BitXor,
                Punct::AmpAmpEq => AssignOp::LogicalAnd,
                Punct::PipePipeEq => AssignOp::LogicalOr,
                Punct::QuestionQuestionEq => AssignOp::Coalesce,
                _ => return Ok(left),
            },
            _ => return Ok(left),
        };
        self.next_operand()?;

        // Only a plain `=` may destructure; `[a] += x` is not a thing.
        let target = if op == AssignOp::Assign {
            self.expr_to_assign_target(left)?
        } else {
            self.check_simple_target(&left)?;
            AssignTarget::Simple(left)
        };
        let value = self.parse_assignment_expr()?;
        Ok(Expr {
            span: self.span_from(start, line),
            kind: ExprKind::Assign {
                op,
                target: Box::new(target),
                value: Box::new(value),
            },
        })
    }

    fn parse_yield(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        self.next_operand()?;
        let delegate = self.at(Punct::Star) && {
            self.next_operand()?;
            true
        };
        // `yield` is restricted: a newline ends it, and `yield *` is not.
        let arg = if !delegate && self.yield_ends_here() {
            None
        } else {
            Some(Box::new(self.parse_assignment_expr()?))
        };
        Ok(Expr {
            span: self.span_from(start, line),
            kind: ExprKind::Yield { arg, delegate },
        })
    }

    /// True when a `yield` has no operand: a line terminator or any token that
    /// cannot start an expression.
    fn yield_ends_here(&self) -> bool {
        if self.tok.newline_before || self.tok.is_eof() {
            return true;
        }
        match self.tok.kind {
            TokenKind::Punct(p) => matches!(
                p,
                Punct::RParen
                    | Punct::RBracket
                    | Punct::RBrace
                    | Punct::Comma
                    | Punct::Semi
                    | Punct::Colon
            ),
            _ => false,
        }
    }

    /// Try to parse an arrow function at the current position, rewinding if the
    /// text turns out to be something else.
    fn try_parse_arrow(&mut self) -> LexResult<Option<Expr>> {
        let start = self.tok.start;
        let line = self.tok.line;

        // `async` may prefix an arrow, but `async` alone is an identifier.
        let is_async = if self.at_keyword("async") {
            let t = self.peek(Regexp::Allowed)?;
            if t.newline_before {
                false
            } else {
                matches!(t.kind, TokenKind::Ident { .. }) || t.is_punct(Punct::LParen)
            }
        } else {
            false
        };

        let cp = self.checkpoint();
        if is_async {
            self.next_operand()?;
        }

        // `x => ...`
        if let TokenKind::Ident { name, .. } = self.tok.kind.clone() {
            let t = self.peek(Regexp::Disallowed)?;
            if t.is_punct(Punct::Arrow) && !t.newline_before {
                self.next_operator()?; // the parameter
                self.next_operand()?; // `=>`
                let params = vec![Param {
                    pattern: Pattern::Ident(name),
                    rest: false,
                }];
                let f = self.parse_arrow_body(params, is_async, start, line)?;
                return Ok(Some(Expr {
                    span: self.span_from(start, line),
                    kind: ExprKind::Arrow(Box::new(f)),
                }));
            }
        }

        // `(...) => ...`
        if self.at(Punct::LParen) {
            if let Some(params) = self.try_parse_arrow_params()? {
                if self.at(Punct::Arrow) && !self.tok.newline_before {
                    self.next_operand()?;
                    let f = self.parse_arrow_body(params, is_async, start, line)?;
                    return Ok(Some(Expr {
                        span: self.span_from(start, line),
                        kind: ExprKind::Arrow(Box::new(f)),
                    }));
                }
            }
        }

        self.restore(cp);
        Ok(None)
    }

    /// Speculatively parse a parenthesised parameter list. Returns `None` when
    /// the text is not a valid parameter list, leaving the position unchanged.
    fn try_parse_arrow_params(&mut self) -> LexResult<Option<Vec<Param>>> {
        let cp = self.checkpoint();
        match self.parse_params() {
            Ok(params) => Ok(Some(params)),
            Err(_) => {
                self.restore(cp);
                Ok(None)
            }
        }
    }

    fn parse_arrow_body(
        &mut self,
        params: Vec<Param>,
        is_async: bool,
        start: usize,
        line: u32,
    ) -> LexResult<Function> {
        let outer = self.ctx;
        self.ctx.in_function = true;
        self.ctx.in_async = is_async;
        // An arrow is never a generator, and it inherits `in_method` and the
        // class context from its enclosing scope.
        self.ctx.in_generator = false;
        self.ctx.in_breakable = false;
        self.ctx.in_iteration = false;

        let body = if self.at(Punct::LBrace) {
            let outer_strict = self.strict;
            let own_use_strict = self.body_has_use_strict()?;
            if own_use_strict {
                self.strict = true;
            }
            let b = FunctionBody::Block(self.parse_block()?);
            self.strict = outer_strict;
            b
        } else {
            FunctionBody::Expr(Box::new(self.parse_assignment_expr()?))
        };
        self.ctx = outer;

        Ok(Function {
            own_use_strict: false,
            is_derived_constructor: false,
            name: None,
            params,
            body,
            kind: if is_async {
                FunctionKind::Async
            } else {
                FunctionKind::Normal
            },
            is_arrow: true,
            is_method: false,
            strict: self.strict,
            span: self.span_from(start, line),
        })
    }

    fn parse_conditional_expr(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        let test = self.parse_binary_expr(0)?;
        if !self.at(Punct::Question) {
            return Ok(test);
        }
        self.next_operand()?;
        // The branches of `?:` are not affected by an enclosing `for` header.
        let outer = self.ctx.no_in;
        self.ctx.no_in = false;
        let consequent = self.parse_assignment_expr()?;
        self.expect(Punct::Colon)?;
        self.ctx.no_in = outer;
        let alternate = self.parse_assignment_expr()?;
        Ok(Expr {
            span: self.span_from(start, line),
            kind: ExprKind::Conditional {
                test: Box::new(test),
                consequent: Box::new(consequent),
                alternate: Box::new(alternate),
            },
        })
    }

    /// Binding power of the current token as a binary operator, or `None` when
    /// it is not one.
    fn binary_precedence(&self) -> Option<(u8, BinaryOrLogical)> {
        use BinaryOrLogical::*;
        let p = match self.tok.kind {
            TokenKind::Punct(p) => p,
            TokenKind::Ident { ref name, escaped } if !escaped => {
                if name.eq_str("instanceof") {
                    return Some((PREC_RELATIONAL, Binary(BinaryOp::InstanceOf)));
                }
                if name.eq_str("in") && !self.ctx.no_in {
                    return Some((PREC_RELATIONAL, Binary(BinaryOp::In)));
                }
                return None;
            }
            _ => return None,
        };
        Some(match p {
            Punct::QuestionQuestion => (PREC_COALESCE, Logical(LogicalOp::Coalesce)),
            Punct::PipePipe => (PREC_OR, Logical(LogicalOp::Or)),
            Punct::AmpAmp => (PREC_AND, Logical(LogicalOp::And)),
            Punct::Pipe => (PREC_BIT_OR, Binary(BinaryOp::BitOr)),
            Punct::Caret => (PREC_BIT_XOR, Binary(BinaryOp::BitXor)),
            Punct::Amp => (PREC_BIT_AND, Binary(BinaryOp::BitAnd)),
            Punct::EqEq => (PREC_EQUALITY, Binary(BinaryOp::Eq)),
            Punct::Ne => (PREC_EQUALITY, Binary(BinaryOp::Ne)),
            Punct::EqEqEq => (PREC_EQUALITY, Binary(BinaryOp::StrictEq)),
            Punct::NeEqEq => (PREC_EQUALITY, Binary(BinaryOp::StrictNe)),
            Punct::Lt => (PREC_RELATIONAL, Binary(BinaryOp::Lt)),
            Punct::Gt => (PREC_RELATIONAL, Binary(BinaryOp::Gt)),
            Punct::Le => (PREC_RELATIONAL, Binary(BinaryOp::Le)),
            Punct::Ge => (PREC_RELATIONAL, Binary(BinaryOp::Ge)),
            Punct::Shl => (PREC_SHIFT, Binary(BinaryOp::Shl)),
            Punct::Shr => (PREC_SHIFT, Binary(BinaryOp::Shr)),
            Punct::UShr => (PREC_SHIFT, Binary(BinaryOp::UShr)),
            Punct::Plus => (PREC_ADDITIVE, Binary(BinaryOp::Add)),
            Punct::Minus => (PREC_ADDITIVE, Binary(BinaryOp::Sub)),
            Punct::Star => (PREC_MULTIPLICATIVE, Binary(BinaryOp::Mul)),
            Punct::Slash => (PREC_MULTIPLICATIVE, Binary(BinaryOp::Div)),
            Punct::Percent => (PREC_MULTIPLICATIVE, Binary(BinaryOp::Mod)),
            Punct::StarStar => (PREC_EXPONENT, Binary(BinaryOp::Pow)),
            _ => return None,
        })
    }

    fn parse_binary_expr(&mut self, min_prec: u8) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        let mut left = self.parse_unary_expr()?;
        let mut saw_coalesce = false;
        let mut saw_logical = false;

        // Each turn of this loop wraps what has been parsed so far in another
        // node, so a chain of operators nests as deeply as it is long even
        // though parsing it does not recurse. Charging for that here is what
        // keeps the compiler -- and the tree's own drop -- from running the
        // stack out later on.
        let mut folds = 0usize;
        while let Some((prec, op)) = self.binary_precedence() {
            if prec < min_prec.max(1) {
                break;
            }
            self.charged += FOLD_LEVEL_BYTES;
            folds += 1;
            self.check_nesting()?;

            // `??` may not be mixed with `&&` or `||` without parentheses.
            match op {
                BinaryOrLogical::Logical(LogicalOp::Coalesce) => {
                    if saw_logical {
                        return self
                            .error("'??' cannot be mixed with '&&' or '||' without parentheses");
                    }
                    saw_coalesce = true;
                }
                BinaryOrLogical::Logical(_) => {
                    if saw_coalesce {
                        return self
                            .error("'??' cannot be mixed with '&&' or '||' without parentheses");
                    }
                    saw_logical = true;
                }
                _ => {}
            }

            self.next_operand()?;
            let next_min = match op {
                // `**` is right-associative, so its own level is allowed again.
                BinaryOrLogical::Binary(BinaryOp::Pow) => prec,
                // The right operand of `??` is a `BitwiseORExpression`, so an
                // unparenthesised `&&` or `||` there is a syntax error rather
                // than something that binds tighter.
                BinaryOrLogical::Logical(LogicalOp::Coalesce) => PREC_BIT_OR,
                _ => prec + 1,
            };
            let right = self.parse_binary_expr(next_min)?;
            let span = self.span_from(start, line);
            left = Expr {
                span,
                kind: match op {
                    BinaryOrLogical::Binary(op) => ExprKind::Binary {
                        op,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                    BinaryOrLogical::Logical(op) => ExprKind::Logical {
                        op,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                },
            };
        }
        // The chain is built; what it cost is the caller's business now.
        self.charged -= folds * FOLD_LEVEL_BYTES;
        Ok(left)
    }

    fn parse_unary_expr(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;

        let unary_op = match self.tok.kind {
            TokenKind::Punct(Punct::Minus) => Some(UnaryOp::Neg),
            TokenKind::Punct(Punct::Plus) => Some(UnaryOp::Pos),
            TokenKind::Punct(Punct::Bang) => Some(UnaryOp::Not),
            TokenKind::Punct(Punct::Tilde) => Some(UnaryOp::BitNot),
            TokenKind::Ident { ref name, escaped } if !escaped => {
                if name.eq_str("typeof") {
                    Some(UnaryOp::Typeof)
                } else if name.eq_str("void") {
                    Some(UnaryOp::Void)
                } else if name.eq_str("delete") {
                    Some(UnaryOp::Delete)
                } else {
                    None
                }
            }
            _ => None,
        };

        if let Some(op) = unary_op {
            self.next_operand()?;
            let arg = self.parse_unary_expr()?;
            // `-a ** b` is a syntax error: the base of `**` may not be unary.
            if self.at(Punct::StarStar) {
                return self.error("unparenthesized unary expression before '**'");
            }
            if op == UnaryOp::Delete && self.strict {
                if let ExprKind::Ident(_) = arg.kind {
                    return self.error("cannot delete a variable in strict mode");
                }
            }
            return Ok(Expr {
                span: self.span_from(start, line),
                kind: ExprKind::Unary {
                    op,
                    arg: Box::new(arg),
                },
            });
        }

        if self.ctx.in_async && self.at_keyword("await") {
            self.next_operand()?;
            let arg = self.parse_unary_expr()?;
            if self.at(Punct::StarStar) {
                return self.error("unparenthesized await expression before '**'");
            }
            return Ok(Expr {
                span: self.span_from(start, line),
                kind: ExprKind::Await(Box::new(arg)),
            });
        }

        // Prefix `++` / `--`.
        if self.at(Punct::PlusPlus) || self.at(Punct::MinusMinus) {
            let increment = self.at(Punct::PlusPlus);
            self.next_operand()?;
            let arg = self.parse_unary_expr()?;
            self.check_simple_target(&arg)?;
            return Ok(Expr {
                span: self.span_from(start, line),
                kind: ExprKind::Update {
                    increment,
                    prefix: true,
                    arg: Box::new(arg),
                },
            });
        }

        let expr = self.parse_postfix_expr()?;
        Ok(expr)
    }

    fn parse_postfix_expr(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        let expr = self.parse_lhs_expr()?;
        // A line terminator before `++` triggers semicolon insertion instead.
        if (self.at(Punct::PlusPlus) || self.at(Punct::MinusMinus)) && !self.tok.newline_before {
            let increment = self.at(Punct::PlusPlus);
            self.check_simple_target(&expr)?;
            self.next_operator()?;
            return Ok(Expr {
                span: self.span_from(start, line),
                kind: ExprKind::Update {
                    increment,
                    prefix: false,
                    arg: Box::new(expr),
                },
            });
        }
        Ok(expr)
    }

    /// `LeftHandSideExpression`: member accesses, calls, and `new`.
    fn parse_lhs_expr(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;

        let mut expr = if self.at_keyword("new") {
            self.parse_new_expr()?
        } else {
            self.parse_primary_expr()?
        };

        let mut in_optional_chain = false;
        loop {
            if self.at(Punct::Dot) {
                self.next_operator()?;
                let property = self.parse_member_key_after_dot()?;
                expr = Expr {
                    span: self.span_from(start, line),
                    kind: ExprKind::Member {
                        object: Box::new(expr),
                        property,
                        optional: false,
                    },
                };
                continue;
            }
            if self.at(Punct::QuestionDot) {
                in_optional_chain = true;
                self.next_operator()?;
                if self.at(Punct::LParen) {
                    let args = self.parse_arguments()?;
                    expr = Expr {
                        span: self.span_from(start, line),
                        kind: ExprKind::Call {
                            callee: Box::new(expr),
                            args,
                            optional: true,
                        },
                    };
                } else if self.at(Punct::LBracket) {
                    self.next_operand()?;
                    let idx = self.parse_expression()?;
                    self.expect_op(Punct::RBracket)?;
                    expr = Expr {
                        span: self.span_from(start, line),
                        kind: ExprKind::Member {
                            object: Box::new(expr),
                            property: MemberKey::Computed(Box::new(idx)),
                            optional: true,
                        },
                    };
                } else {
                    let property = self.parse_member_key_after_dot()?;
                    expr = Expr {
                        span: self.span_from(start, line),
                        kind: ExprKind::Member {
                            object: Box::new(expr),
                            property,
                            optional: true,
                        },
                    };
                }
                continue;
            }
            if self.at(Punct::LBracket) {
                self.next_operand()?;
                let idx = self.parse_expression()?;
                self.expect_op(Punct::RBracket)?;
                expr = Expr {
                    span: self.span_from(start, line),
                    kind: ExprKind::Member {
                        object: Box::new(expr),
                        property: MemberKey::Computed(Box::new(idx)),
                        optional: false,
                    },
                };
                continue;
            }
            if self.at(Punct::LParen) {
                self.direct_eval |= matches!(&expr.kind, ExprKind::Ident(n) if n.eq_str("eval"));
                let args = self.parse_arguments()?;
                expr = Expr {
                    span: self.span_from(start, line),
                    kind: ExprKind::Call {
                        callee: Box::new(expr),
                        args,
                        optional: false,
                    },
                };
                continue;
            }
            // A template immediately after an expression is a tagged template.
            if let TokenKind::Template { .. } = self.tok.kind {
                if in_optional_chain {
                    return self.error("a tagged template may not appear in an optional chain");
                }
                let (quasis, exprs) = self.parse_template_parts()?;
                expr = Expr {
                    span: self.span_from(start, line),
                    kind: ExprKind::TaggedTemplate {
                        tag: Box::new(expr),
                        quasis,
                        exprs,
                    },
                };
                continue;
            }
            break;
        }

        if in_optional_chain {
            expr = Expr {
                span: self.span_from(start, line),
                kind: ExprKind::OptionalChain(Box::new(expr)),
            };
        }
        Ok(expr)
    }

    /// The property name after a `.` or `?.`, which may be a private name and
    /// may be any `IdentifierName` including reserved words.
    fn parse_member_key_after_dot(&mut self) -> LexResult<MemberKey> {
        match self.tok.kind.clone() {
            TokenKind::Ident { name, .. } => {
                self.next_operator()?;
                Ok(MemberKey::Static(name))
            }
            TokenKind::PrivateName(name) => {
                self.next_operator()?;
                Ok(MemberKey::Private(name))
            }
            _ => self.error("expecting a property name"),
        }
    }

    fn parse_new_expr(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        self.next_operand()?;

        // `new.target`
        if self.at(Punct::Dot) {
            self.next_operator()?;
            if !self.at_word("target") {
                return self.error("expecting 'target'");
            }
            self.next_operator()?;
            return Ok(Expr {
                span: self.span_from(start, line),
                kind: ExprKind::MetaProperty(MetaProperty::NewTarget),
            });
        }

        // The callee of `new` is a member expression *without* call arguments,
        // so `new a.b()` constructs `a.b` rather than calling it first.
        let mut callee = if self.at_keyword("new") {
            self.parse_new_expr()?
        } else {
            self.parse_primary_expr()?
        };
        loop {
            if self.at(Punct::Dot) {
                self.next_operator()?;
                let property = self.parse_member_key_after_dot()?;
                callee = Expr {
                    span: self.span_from(start, line),
                    kind: ExprKind::Member {
                        object: Box::new(callee),
                        property,
                        optional: false,
                    },
                };
                continue;
            }
            if self.at(Punct::LBracket) {
                self.next_operand()?;
                let idx = self.parse_expression()?;
                self.expect_op(Punct::RBracket)?;
                callee = Expr {
                    span: self.span_from(start, line),
                    kind: ExprKind::Member {
                        object: Box::new(callee),
                        property: MemberKey::Computed(Box::new(idx)),
                        optional: false,
                    },
                };
                continue;
            }
            break;
        }

        let args = if self.at(Punct::LParen) {
            self.parse_arguments()?
        } else {
            Vec::new()
        };
        Ok(Expr {
            span: self.span_from(start, line),
            kind: ExprKind::New {
                callee: Box::new(callee),
                args,
            },
        })
    }

    fn parse_arguments(&mut self) -> LexResult<Vec<Argument>> {
        self.expect(Punct::LParen)?;
        let mut out = Vec::new();
        while !self.at(Punct::RParen) {
            let spread = self.eat(Punct::Ellipsis)?;
            let expr = self.parse_assignment_expr()?;
            out.push(Argument { expr, spread });
            if !self.eat(Punct::Comma)? {
                break;
            }
        }
        self.expect_op(Punct::RParen)?;
        Ok(out)
    }

    fn parse_primary_expr(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;

        let kind = match self.tok.kind.clone() {
            TokenKind::Number(n) => {
                self.next_operator()?;
                ExprKind::Number(n)
            }
            TokenKind::BigInt(b) => {
                self.next_operator()?;
                ExprKind::BigInt(b)
            }
            TokenKind::String(s) => {
                self.next_operator()?;
                ExprKind::String(s)
            }
            TokenKind::Regexp { pattern, flags } => {
                self.next_operator()?;
                ExprKind::Regexp { pattern, flags }
            }
            TokenKind::Template { .. } => {
                let (quasis, exprs) = self.parse_template_parts()?;
                ExprKind::Template { quasis, exprs }
            }
            TokenKind::PrivateName(name) => {
                // Only legal as the left operand of `in`.
                self.next_operator()?;
                ExprKind::PrivateName(name)
            }
            TokenKind::Punct(Punct::LParen) => {
                self.next_operand()?;
                // A `for` header suppresses `in` only at its top level; inside
                // parentheses it is the operator again.
                let outer_no_in = self.ctx.no_in;
                self.ctx.no_in = false;
                let e = self.parse_expression()?;
                self.ctx.no_in = outer_no_in;
                self.expect_op(Punct::RParen)?;
                // Return the inner node directly; parenthesisation is not
                // semantically significant except for arrow and chain
                // boundaries, which are already resolved by this point.
                return Ok(e);
            }
            TokenKind::Punct(p @ (Punct::LBracket | Punct::LBrace)) => {
                // A for-head excludes "in" at its top level only. Nested
                // literals and cover patterns have +In initializers.
                let saved = self.ctx.no_in;
                self.ctx.no_in = false;
                let literal = if p == Punct::LBracket {
                    self.parse_array_literal()
                } else {
                    self.parse_object_literal()
                };
                self.ctx.no_in = saved;
                return literal;
            }
            TokenKind::Ident { ref name, escaped } => {
                let name = name.clone();
                if !escaped {
                    if name.eq_str("this") {
                        self.next_operator()?;
                        return Ok(Expr {
                            span: self.span_from(start, line),
                            kind: ExprKind::This,
                        });
                    }
                    if name.eq_str("null") {
                        self.next_operator()?;
                        return Ok(Expr {
                            span: self.span_from(start, line),
                            kind: ExprKind::Null,
                        });
                    }
                    if name.eq_str("true") || name.eq_str("false") {
                        let v = name.eq_str("true");
                        self.next_operator()?;
                        return Ok(Expr {
                            span: self.span_from(start, line),
                            kind: ExprKind::Bool(v),
                        });
                    }
                    if name.eq_str("function") {
                        self.next_operand()?;
                        let f =
                            self.parse_function_rest(FunctionKind::Normal, false, start, line)?;
                        return Ok(Expr {
                            span: self.span_from(start, line),
                            kind: ExprKind::Function(Box::new(f)),
                        });
                    }
                    if name.eq_str("class") {
                        self.next_operand()?;
                        let c = self.parse_class_rest(false, start, line)?;
                        return Ok(Expr {
                            span: self.span_from(start, line),
                            kind: ExprKind::Class(Box::new(c)),
                        });
                    }
                    if name.eq_str("async") && self.peek_is_function_on_same_line()? {
                        self.next_operand()?;
                        self.next_operand()?;
                        let kind = if self.at(Punct::Star) {
                            self.next_operand()?;
                            FunctionKind::AsyncGenerator
                        } else {
                            FunctionKind::Async
                        };
                        let f = self.parse_function_rest(kind, false, start, line)?;
                        return Ok(Expr {
                            span: self.span_from(start, line),
                            kind: ExprKind::Function(Box::new(f)),
                        });
                    }
                    if name.eq_str("super") {
                        return self.parse_super();
                    }
                    if name.eq_str("import") {
                        return self.parse_import_expr();
                    }
                }
                self.check_reference_name(&name, escaped)?;
                self.next_operator()?;
                ExprKind::Ident(name)
            }
            TokenKind::Eof => return self.error("unexpected end of input"),
            TokenKind::Punct(p) => return self.error(format!("unexpected token '{}'", p.as_str())),
        };

        Ok(Expr {
            span: self.span_from(start, line),
            kind,
        })
    }

    fn parse_super(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        self.next_operator()?;
        if self.at(Punct::LParen) {
            if !self.ctx.in_derived_constructor {
                return self.error("'super()' is only valid in a derived constructor");
            }
            let args = self.parse_arguments()?;
            return Ok(Expr {
                span: self.span_from(start, line),
                kind: ExprKind::SuperCall(args),
            });
        }
        if !self.ctx.in_method {
            return self.error("'super' is only valid in a method");
        }
        if self.at(Punct::Dot) {
            self.next_operator()?;
            let property = self.parse_member_key_after_dot()?;
            return Ok(Expr {
                span: self.span_from(start, line),
                kind: ExprKind::SuperMember { property },
            });
        }
        if self.at(Punct::LBracket) {
            self.next_operand()?;
            let idx = self.parse_expression()?;
            self.expect_op(Punct::RBracket)?;
            return Ok(Expr {
                span: self.span_from(start, line),
                kind: ExprKind::SuperMember {
                    property: MemberKey::Computed(Box::new(idx)),
                },
            });
        }
        self.error("expecting '.', '[' or '(' after 'super'")
    }

    fn parse_import_expr(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        self.next_operator()?;
        if self.at(Punct::Dot) {
            self.next_operator()?;
            if !self.at_word("meta") {
                return self.error("expecting 'meta'");
            }
            self.next_operator()?;
            return Ok(Expr {
                span: self.span_from(start, line),
                kind: ExprKind::MetaProperty(MetaProperty::ImportMeta),
            });
        }
        self.expect(Punct::LParen)?;
        let specifier = Box::new(self.parse_assignment_expr()?);
        let options = if self.eat(Punct::Comma)? && !self.at(Punct::RParen) {
            let o = Box::new(self.parse_assignment_expr()?);
            let _ = self.eat(Punct::Comma)?;
            Some(o)
        } else {
            None
        };
        self.expect_op(Punct::RParen)?;
        Ok(Expr {
            span: self.span_from(start, line),
            kind: ExprKind::ImportCall { specifier, options },
        })
    }

    fn parse_template_parts(&mut self) -> LexResult<(Vec<TemplateElement>, Vec<Expr>)> {
        let mut quasis = Vec::new();
        let mut exprs = Vec::new();

        let TokenKind::Template { part, cooked, raw } = self.tok.kind.clone() else {
            return self.error("expecting a template literal");
        };
        quasis.push(TemplateElement { cooked, raw });
        if part == TemplatePart::NoSubstitution {
            self.next_operator()?;
            return Ok((quasis, exprs));
        }

        loop {
            // Move past the `${`.
            self.next_operand()?;
            exprs.push(self.parse_expression()?);
            if !self.at(Punct::RBrace) {
                return self.error("expecting '}' in template literal");
            }
            // Re-scan from the `}` as template text rather than a punctuator.
            let t = self.lexer.rescan_template(self.tok.start)?;
            self.tok = t;
            let TokenKind::Template { part, cooked, raw } = self.tok.kind.clone() else {
                return self.error("expecting a template continuation");
            };
            quasis.push(TemplateElement { cooked, raw });
            if part == TemplatePart::Tail {
                self.next_operator()?;
                return Ok((quasis, exprs));
            }
        }
    }

    fn parse_array_literal(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        self.expect(Punct::LBracket)?;
        let mut elements = Vec::new();
        loop {
            if self.at(Punct::RBracket) {
                break;
            }
            if self.at(Punct::Comma) {
                self.next_operand()?;
                elements.push(ArrayElement::Hole);
                continue;
            }
            if self.eat(Punct::Ellipsis)? {
                elements.push(ArrayElement::Spread(self.parse_assignment_expr()?));
            } else {
                elements.push(ArrayElement::Item(self.parse_assignment_expr()?));
            }
            if !self.eat(Punct::Comma)? {
                break;
            }
        }
        self.expect_op(Punct::RBracket)?;
        Ok(Expr {
            span: self.span_from(start, line),
            kind: ExprKind::Array(elements),
        })
    }

    fn parse_object_literal(&mut self) -> LexResult<Expr> {
        let start = self.tok.start;
        let line = self.tok.line;
        self.expect(Punct::LBrace)?;
        let mut props = Vec::new();
        while !self.at(Punct::RBrace) {
            if self.eat(Punct::Ellipsis)? {
                props.push(PropertyDef::Spread(self.parse_assignment_expr()?));
            } else {
                props.push(self.parse_object_property()?);
            }
            if !self.eat(Punct::Comma)? {
                break;
            }
        }
        self.expect_op(Punct::RBrace)?;
        Ok(Expr {
            span: self.span_from(start, line),
            kind: ExprKind::Object(props),
        })
    }

    fn parse_object_property(&mut self) -> LexResult<PropertyDef> {
        let start = self.tok.start;
        let line = self.tok.line;

        // `get`/`set` are accessors only when followed by a property name.
        for (word, kind) in [("get", PropertyKind::Get), ("set", PropertyKind::Set)] {
            if self.at_keyword(word) && self.peek_starts_property_name()? {
                self.next_operand()?;
                let key = self.parse_property_key()?;
                let f = self.parse_method_body(FunctionKind::Normal, start, line, false)?;
                return Ok(PropertyDef::Property {
                    key,
                    value: Expr {
                        span: self.span_from(start, line),
                        kind: ExprKind::Function(Box::new(f)),
                    },
                    kind,
                    shorthand: false,
                });
            }
        }

        // `async` and `*` introduce methods.
        let mut fn_kind = FunctionKind::Normal;
        if self.at_keyword("async") && self.peek_starts_property_name()? {
            let t = self.peek(Regexp::Allowed)?;
            if !t.newline_before {
                self.next_operand()?;
                fn_kind = FunctionKind::Async;
            }
        }
        if self.at(Punct::Star) {
            self.next_operand()?;
            fn_kind = if fn_kind == FunctionKind::Async {
                FunctionKind::AsyncGenerator
            } else {
                FunctionKind::Generator
            };
        }

        let key = self.parse_property_key()?;

        if self.at(Punct::LParen) {
            let f = self.parse_method_body(fn_kind, start, line, false)?;
            return Ok(PropertyDef::Property {
                key,
                value: Expr {
                    span: self.span_from(start, line),
                    kind: ExprKind::Function(Box::new(f)),
                },
                kind: PropertyKind::Method,
                shorthand: false,
            });
        }
        if fn_kind != FunctionKind::Normal {
            return self.error("expecting '(' after a method name");
        }

        if self.eat(Punct::Colon)? {
            let value = self.parse_assignment_expr()?;
            return Ok(PropertyDef::Property {
                key,
                value,
                kind: PropertyKind::Init,
                shorthand: false,
            });
        }

        // Shorthand: `{ a }` or the cover-grammar `{ a = 1 }`.
        let PropertyKey::Ident(name) = key.clone() else {
            return self.error("expecting ':'");
        };
        let ident = Expr {
            span: self.span_from(start, line),
            kind: ExprKind::Ident(name),
        };
        let value = if self.at(Punct::Eq) {
            // Only valid if this literal turns out to be a pattern; the
            // reinterpretation step checks that.
            self.next_operand()?;
            let default = self.parse_assignment_expr()?;
            Expr {
                span: self.span_from(start, line),
                kind: ExprKind::Assign {
                    op: AssignOp::Assign,
                    target: Box::new(AssignTarget::Simple(ident)),
                    value: Box::new(default),
                },
            }
        } else {
            ident
        };
        Ok(PropertyDef::Property {
            key,
            value,
            kind: PropertyKind::Init,
            shorthand: true,
        })
    }

    fn peek_starts_property_name(&mut self) -> LexResult<bool> {
        let t = self.peek(Regexp::Allowed)?;
        Ok(match t.kind {
            TokenKind::Ident { .. }
            | TokenKind::String(_)
            | TokenKind::Number(_)
            | TokenKind::BigInt(_)
            | TokenKind::PrivateName(_) => true,
            TokenKind::Punct(p) => matches!(p, Punct::LBracket | Punct::Star),
            _ => false,
        })
    }

    fn parse_property_key(&mut self) -> LexResult<PropertyKey> {
        match self.tok.kind.clone() {
            TokenKind::Ident { name, .. } => {
                self.next_operator()?;
                Ok(PropertyKey::Ident(name))
            }
            TokenKind::String(s) => {
                self.next_operator()?;
                Ok(PropertyKey::String(s))
            }
            TokenKind::Number(n) => {
                self.next_operator()?;
                Ok(PropertyKey::Number(n))
            }
            TokenKind::BigInt(b) => {
                self.next_operator()?;
                // A BigInt key is its decimal text, as `ToPropertyKey` produces.
                let text = b.to_string_radix(10);
                let s = self.intern(&text);
                Ok(PropertyKey::String(s))
            }
            TokenKind::PrivateName(name) => {
                self.next_operator()?;
                Ok(PropertyKey::Private(name))
            }
            TokenKind::Punct(Punct::LBracket) => {
                self.next_operand()?;
                // ComputedPropertyName always enables In, even in a for head.
                let outside = core::mem::replace(&mut self.ctx.no_in, false);
                let result = self.parse_assignment_expr();
                self.ctx.no_in = outside;
                let e = result?;
                self.expect_op(Punct::RBracket)?;
                Ok(PropertyKey::Computed(Box::new(e)))
            }
            _ => self.error("expecting a property name"),
        }
    }
}

/// Binary operator binding powers, tightest last. These mirror the layering of
/// the `*Expression` productions in the grammar; `??` sits at the same level as
/// `||` but may not be mixed with it, which [`Parser::parse_binary_expr`]
/// enforces separately.
/// `??` shares a level with `||`: the grammar makes `CoalesceExpression` and
/// `LogicalORExpression` siblings, so neither may contain the other. Sharing the
/// level keeps both in a single `parse_binary_expr` loop, which is where the
/// no-mixing rule is enforced.
const PREC_COALESCE: u8 = 2;
const PREC_OR: u8 = 2;
const PREC_AND: u8 = 3;
const PREC_BIT_OR: u8 = 4;
const PREC_BIT_XOR: u8 = 5;
const PREC_BIT_AND: u8 = 6;
const PREC_EQUALITY: u8 = 7;
const PREC_RELATIONAL: u8 = 8;
const PREC_SHIFT: u8 = 9;
const PREC_ADDITIVE: u8 = 10;
const PREC_MULTIPLICATIVE: u8 = 11;
const PREC_EXPONENT: u8 = 12;

/// Discriminates the two operator families [`Parser::binary_precedence`]
/// reports.
#[derive(Clone, Copy)]
enum BinaryOrLogical {
    Binary(BinaryOp),
    Logical(LogicalOp),
}

// ---------------------------------------------------------------------------
// Patterns, and turning expressions into them
// ---------------------------------------------------------------------------

impl<'a> Parser<'a> {
    /// Parse a `BindingIdentifier` or `BindingPattern`, *without* a default.
    ///
    /// A trailing `=` is not consumed here because at the top level of a
    /// declarator it is the initialiser (`var a = 1`), not a pattern default.
    /// Positions where a default *is* part of the pattern -- parameters and
    /// nested pattern elements -- use [`Self::parse_binding_element`].
    fn parse_binding_pattern(&mut self) -> LexResult<Pattern> {
        if self.at(Punct::LBracket) {
            self.parse_array_binding_pattern()
        } else if self.at(Punct::LBrace) {
            self.parse_object_binding_pattern()
        } else {
            Ok(Pattern::Ident(self.parse_binding_identifier()?))
        }
    }

    /// A binding pattern that may carry a default value.
    fn parse_binding_element(&mut self) -> LexResult<Pattern> {
        let pattern = self.parse_binding_pattern()?;
        if self.at(Punct::Eq) {
            self.next_operand()?;
            let default = self.parse_assignment_expr()?;
            return Ok(Pattern::Default {
                pattern: Box::new(pattern),
                default: Box::new(default),
            });
        }
        Ok(pattern)
    }

    fn parse_binding_identifier(&mut self) -> LexResult<JsStr> {
        let TokenKind::Ident { name, escaped } = self.tok.kind.clone() else {
            return self.error("expecting an identifier");
        };
        self.check_binding_name(&name, escaped)?;
        self.next_operator()?;
        Ok(name)
    }

    /// Reject the reserved words that may not be *referenced* as an identifier.
    ///
    /// This is weaker than [`Self::check_binding_name`]: `eval` and `arguments`
    /// may be read and called anywhere, and are only rejected as the target of a
    /// binding or an assignment.
    fn check_reference_name(&self, name: &JsStr, escaped: bool) -> LexResult<()> {
        // All reserved and contextual names are at least two code units
        // long and start with a lowercase ASCII letter. Check decoded
        // units so an escape cannot bypass the keyword restrictions.
        if name.len() < 2 || !(97..=122).contains(&name.unit(0)) {
            return Ok(());
        }
        for kw in crate::names::KEYWORDS {
            if *kw == "using" {
                continue;
            }
            if name.eq_str(kw) {
                return Err(SyntaxError {
                    message: format!("unexpected reserved word '{kw}'"),
                    line: self.tok.line,
                    column: 0,
                    offset: self.tok.start,
                    over_stack: false,
                });
            }
        }
        if self.strict {
            for kw in crate::names::STRICT_KEYWORDS {
                if name.eq_str(kw) {
                    return Err(SyntaxError {
                        message: format!("'{kw}' is a reserved word in strict mode"),
                        line: self.tok.line,
                        column: 0,
                        offset: self.tok.start,
                        over_stack: false,
                    });
                }
            }
        }
        let _ = escaped;
        self.check_context_name(name)
    }

    /// The `yield`/`await` rules, which depend on the enclosing function.
    fn check_context_name(&self, name: &JsStr) -> LexResult<()> {
        if self.ctx.in_generator && name.eq_str("yield") {
            return Err(SyntaxError {
                message: "'yield' may not be used as an identifier here".to_string(),
                line: self.tok.line,
                column: 0,
                offset: self.tok.start,
                over_stack: false,
            });
        }
        if self.ctx.in_async && name.eq_str("await") {
            return Err(SyntaxError {
                message: "'await' may not be used as an identifier here".to_string(),
                line: self.tok.line,
                column: 0,
                offset: self.tok.start,
                over_stack: false,
            });
        }
        if self.source_type == SourceType::Module && name.eq_str("await") {
            return Err(SyntaxError {
                message: "'await' may not be used as an identifier in a module".to_string(),
                line: self.tok.line,
                column: 0,
                offset: self.tok.start,
                over_stack: false,
            });
        }
        Ok(())
    }

    /// Reject the reserved words that may not be used as a binding in the
    /// current mode.
    fn check_binding_name(&self, name: &JsStr, _escaped: bool) -> LexResult<()> {
        // All reserved and contextual names are at least two code units
        // long and start with a lowercase ASCII letter. Check decoded
        // units so an escape cannot bypass the keyword restrictions.
        if name.len() < 2 || !(97..=122).contains(&name.unit(0)) {
            return Ok(());
        }
        for kw in crate::names::KEYWORDS {
            // `using` falls inside upstream's keyword atom range but is a
            // contextual keyword: `var using = 1` is legal, and only
            // `using x = ...` introduces a declaration.
            if *kw == "using" {
                continue;
            }
            if name.eq_str(kw) {
                // `null`, `true` and `false` are literals, not usable as names;
                // the rest are reserved words.
                return Err(SyntaxError {
                    message: format!("unexpected reserved word '{kw}'"),
                    line: self.tok.line,
                    column: 0,
                    offset: self.tok.start,
                    over_stack: false,
                });
            }
        }
        if self.strict {
            for kw in crate::names::STRICT_KEYWORDS {
                if name.eq_str(kw) {
                    return Err(SyntaxError {
                        message: format!("'{kw}' is a reserved word in strict mode"),
                        line: self.tok.line,
                        column: 0,
                        offset: self.tok.start,
                        over_stack: false,
                    });
                }
            }
            if name.eq_str("eval") || name.eq_str("arguments") {
                return Err(SyntaxError {
                    message: format!(
                        "'{}' may not be bound in strict mode",
                        name.to_string_lossy()
                    ),
                    line: self.tok.line,
                    column: 0,
                    offset: self.tok.start,
                    over_stack: false,
                });
            }
        }
        self.check_context_name(name)
    }

    fn parse_array_binding_pattern(&mut self) -> LexResult<Pattern> {
        self.expect(Punct::LBracket)?;
        let mut elements = Vec::new();
        let mut rest = None;
        loop {
            if self.at(Punct::RBracket) {
                break;
            }
            if self.at(Punct::Comma) {
                self.next_operand()?;
                elements.push(None);
                continue;
            }
            if self.eat(Punct::Ellipsis)? {
                rest = Some(Box::new(self.parse_binding_pattern()?));
                // A rest element must be last and may not have a default.
                break;
            }
            elements.push(Some(self.parse_binding_element()?));
            if !self.eat(Punct::Comma)? {
                break;
            }
        }
        self.expect_op(Punct::RBracket)?;
        Ok(Pattern::Array { elements, rest })
    }

    fn parse_object_binding_pattern(&mut self) -> LexResult<Pattern> {
        self.expect(Punct::LBrace)?;
        let mut properties = Vec::new();
        let mut rest = None;
        while !self.at(Punct::RBrace) {
            if self.eat(Punct::Ellipsis)? {
                rest = Some(Box::new(Pattern::Ident(self.parse_binding_identifier()?)));
                break;
            }
            let key = self.parse_property_key()?;
            let (value, shorthand) = if self.eat(Punct::Colon)? {
                (self.parse_binding_element()?, false)
            } else {
                // Shorthand `{ a }` or `{ a = 1 }`.
                let PropertyKey::Ident(name) = key.clone() else {
                    return self.error("expecting ':'");
                };
                // A shorthand key is also a binding, so it faces the same
                // restrictions as a name written out in full.
                self.check_binding_name(&name, false)?;
                let base = Pattern::Ident(name);
                let p = if self.at(Punct::Eq) {
                    self.next_operand()?;
                    let default = self.parse_assignment_expr()?;
                    Pattern::Default {
                        pattern: Box::new(base),
                        default: Box::new(default),
                    }
                } else {
                    base
                };
                (p, true)
            };
            properties.push(ObjectPatternProp {
                key,
                value,
                shorthand,
            });
            if !self.eat(Punct::Comma)? {
                break;
            }
        }
        self.expect_op(Punct::RBrace)?;
        Ok(Pattern::Object { properties, rest })
    }

    /// Check that an expression is a valid simple assignment target, which is
    /// what compound assignment and `++`/`--` require.
    fn check_simple_target(&self, e: &Expr) -> LexResult<()> {
        match &e.kind {
            ExprKind::Ident(name) => {
                if self.strict && (name.eq_str("eval") || name.eq_str("arguments")) {
                    return Err(SyntaxError {
                        message: format!(
                            "'{}' may not be assigned in strict mode",
                            name.to_string_lossy()
                        ),
                        line: e.span.line,
                        column: 0,
                        offset: e.span.start as usize,
                        over_stack: false,
                    });
                }
                Ok(())
            }
            ExprKind::Member { .. } | ExprKind::SuperMember { .. } => Ok(()),
            _ => Err(SyntaxError {
                message: "invalid assignment target".to_string(),
                line: e.span.line,
                column: 0,
                offset: e.span.start as usize,
                over_stack: false,
            }),
        }
    }

    /// Reinterpret an already-parsed expression as an assignment target. This is
    /// the cover-grammar step: `[a, b] = c` parses `[a, b]` as an array literal
    /// and only then discovers it was a pattern.
    fn expr_to_assign_target(&mut self, e: Expr) -> LexResult<AssignTarget> {
        match &e.kind {
            ExprKind::Array(_) | ExprKind::Object(_) => {
                Ok(AssignTarget::Pattern(self.expr_to_pattern(e)?))
            }
            _ => {
                self.check_simple_target(&e)?;
                Ok(AssignTarget::Simple(e))
            }
        }
    }

    fn expr_to_pattern(&mut self, e: Expr) -> LexResult<Pattern> {
        let span = e.span;
        let bad = |msg: &str| SyntaxError {
            message: msg.to_string(),
            line: span.line,
            column: 0,
            offset: span.start as usize,
            over_stack: false,
        };
        match e.kind {
            ExprKind::Ident(name) => Ok(Pattern::Ident(name)),
            ExprKind::Member { .. } | ExprKind::SuperMember { .. } => Ok(Pattern::Member(e)),
            ExprKind::Assign {
                op: AssignOp::Assign,
                target,
                value,
            } => {
                let inner = match *target {
                    AssignTarget::Simple(t) => self.expr_to_pattern(t)?,
                    AssignTarget::Pattern(p) => p,
                };
                Ok(Pattern::Default {
                    pattern: Box::new(inner),
                    default: value,
                })
            }
            ExprKind::Array(elements) => {
                let mut out = Vec::new();
                let mut rest = None;
                let n = elements.len();
                for (i, el) in elements.into_iter().enumerate() {
                    match el {
                        ArrayElement::Hole => out.push(None),
                        ArrayElement::Item(e) => out.push(Some(self.expr_to_pattern(e)?)),
                        ArrayElement::Spread(e) => {
                            if i + 1 != n {
                                return Err(bad("a rest element must be last"));
                            }
                            rest = Some(Box::new(self.expr_to_pattern(e)?));
                        }
                    }
                }
                Ok(Pattern::Array {
                    elements: out,
                    rest,
                })
            }
            ExprKind::Object(props) => {
                let mut out = Vec::new();
                let mut rest = None;
                let n = props.len();
                for (i, p) in props.into_iter().enumerate() {
                    match p {
                        PropertyDef::Spread(e) => {
                            if i + 1 != n {
                                return Err(bad("a rest property must be last"));
                            }
                            rest = Some(Box::new(self.expr_to_pattern(e)?));
                        }
                        PropertyDef::Property {
                            key,
                            value,
                            kind,
                            shorthand,
                        } => {
                            if kind != PropertyKind::Init {
                                return Err(bad("a method is not a valid pattern element"));
                            }
                            out.push(ObjectPatternProp {
                                key,
                                value: self.expr_to_pattern(value)?,
                                shorthand,
                            });
                        }
                    }
                }
                Ok(Pattern::Object {
                    properties: out,
                    rest,
                })
            }
            _ => Err(bad("invalid destructuring assignment target")),
        }
    }
}

// ---------------------------------------------------------------------------
// Functions and classes
// ---------------------------------------------------------------------------

impl<'a> Parser<'a> {
    fn parse_params(&mut self) -> LexResult<Vec<Param>> {
        self.expect(Punct::LParen)?;
        let mut out = Vec::new();
        while !self.at(Punct::RParen) {
            if self.eat(Punct::Ellipsis)? {
                let pattern = self.parse_binding_pattern()?;
                if matches!(pattern, Pattern::Default { .. }) {
                    return self.error("a rest parameter may not have a default value");
                }
                out.push(Param {
                    pattern,
                    rest: true,
                });
                // A rest parameter must be last, and no trailing comma follows.
                break;
            }
            out.push(Param {
                pattern: self.parse_binding_element()?,
                rest: false,
            });
            if !self.eat(Punct::Comma)? {
                break;
            }
        }
        self.expect(Punct::RParen)?;
        Ok(out)
    }

    /// Look ahead into a `{` body for a `"use strict"` directive, without
    /// consuming anything.
    fn body_has_use_strict(&mut self) -> LexResult<bool> {
        let cp = self.checkpoint();
        let mut found = false;
        if self.at(Punct::LBrace) {
            self.next_operand()?;
            while let TokenKind::String(text) = self.tok.kind.clone() {
                let raw = &self.lexer_source()[self.tok.start..self.tok.end];
                let is_directive_text = raw == "\"use strict\"" || raw == "'use strict'";
                self.next_operator()?;
                let ends = self.at(Punct::Semi)
                    || self.at(Punct::RBrace)
                    || self.tok.is_eof()
                    || self.tok.newline_before;
                if !ends {
                    break;
                }
                if is_directive_text && text.eq_str("use strict") {
                    found = true;
                    break;
                }
                if !self.eat(Punct::Semi)? {
                    break;
                }
            }
        }
        self.restore(cp);
        Ok(found)
    }

    /// Parse everything after the `function` keyword (and any `*`).
    fn parse_function_rest(
        &mut self,
        kind: FunctionKind,
        declaration: bool,
        start: usize,
        line: u32,
    ) -> LexResult<Function> {
        let kind = if self.at(Punct::Star) {
            self.next_operand()?;
            match kind {
                FunctionKind::Async => FunctionKind::AsyncGenerator,
                _ => FunctionKind::Generator,
            }
        } else {
            kind
        };

        // The name of a function *expression* is bound inside its own body, and
        // is checked against the inner generator/async context, so read it
        // before switching contexts for a declaration and after for an
        // expression. Reading it under the outer context matches the spec for
        // declarations.
        let name = if matches!(self.tok.kind, TokenKind::Ident { .. }) {
            let outer = self.ctx;
            if !declaration {
                self.ctx.in_generator = kind.is_generator();
                self.ctx.in_async = kind.is_async();
            }
            let name = self.parse_binding_identifier();
            self.ctx = outer;
            Some(name?)
        } else if declaration {
            return self.error("a function declaration requires a name");
        } else {
            None
        };

        self.parse_function_tail(name, kind, false, start, line)
    }

    /// Parse a parameter list and body under the context the given kind implies.
    fn parse_function_tail(
        &mut self,
        name: Option<JsStr>,
        kind: FunctionKind,
        is_method: bool,
        start: usize,
        line: u32,
    ) -> LexResult<Function> {
        let outer_ctx = self.ctx;
        let outer_strict = self.strict;

        self.ctx.in_function = true;
        self.ctx.in_generator = kind.is_generator();
        self.ctx.in_async = kind.is_async();
        self.ctx.in_breakable = false;
        self.ctx.in_iteration = false;
        self.ctx.no_in = false;
        if is_method {
            self.ctx.in_method = true;
        } else {
            // A plain function has no `super` binding.
            self.ctx.in_method = false;
            self.ctx.in_derived_constructor = false;
        }

        let params = self.parse_params()?;

        let own_use_strict = self.body_has_use_strict()?;
        if own_use_strict {
            // A directive prologue cannot make a function strict unless its
            // parameters are simple, and the names bound before the directive
            // was seen have to be re-checked under the stricter rules.
            if !params_are_simple(&params) {
                return self.error(
                    "'use strict' is not allowed in a function with a non-simple parameter list",
                );
            }
            self.check_strict_bindings(&name, &params)?;
            self.strict = true;
        }
        let body = FunctionBody::Block(self.parse_block()?);
        let strict = self.strict;

        self.ctx = outer_ctx;
        self.strict = outer_strict;

        Ok(Function {
            own_use_strict,
            is_derived_constructor: false,
            name,
            params,
            body,
            kind,
            is_arrow: false,
            is_method,
            strict,
            span: self.span_from(start, line),
        })
    }

    /// Re-check the names a function binds once its body turns out to be
    /// strict, since they were parsed under the looser rules.
    fn check_strict_bindings(
        &self,
        name: &Option<JsStr>,
        params: &[crate::ast::Param],
    ) -> LexResult<()> {
        let mut names: Vec<JsStr> = Vec::new();
        if let Some(n) = name {
            names.push(n.clone());
        }
        for p in params {
            collect_pattern_names(&p.pattern, &mut names);
        }
        for n in &names {
            for kw in crate::names::STRICT_KEYWORDS {
                if n.eq_str(kw) {
                    return self.error(format!("'{kw}' is a reserved word in strict mode"));
                }
            }
            if n.eq_str("eval") || n.eq_str("arguments") {
                return self.error("'eval' and 'arguments' may not be bound in strict mode");
            }
        }
        // Duplicate parameters are allowed only in a sloppy function.
        for (i, a) in names.iter().enumerate().skip(1) {
            if names[..i]
                .iter()
                .any(|b| b.compare(a) == core::cmp::Ordering::Equal)
                && name.as_ref() != Some(a)
            {
                return self.error("Duplicate parameter name not allowed in this context");
            }
        }
        Ok(())
    }

    /// The parameter list and body of a method, accessor or constructor.
    fn parse_method_body(
        &mut self,
        kind: FunctionKind,
        start: usize,
        line: u32,
        derived_constructor: bool,
    ) -> LexResult<Function> {
        let outer = self.ctx;
        self.ctx.in_derived_constructor = derived_constructor;
        let f = self.parse_function_tail(None, kind, true, start, line)?;
        self.ctx = outer;
        Ok(f)
    }

    fn parse_class_rest(&mut self, declaration: bool, start: usize, line: u32) -> LexResult<Class> {
        // A class body is always strict.
        let outer_strict = self.strict;
        self.strict = true;
        let outer_ctx = self.ctx;
        self.ctx.in_class = true;

        let name =
            if matches!(self.tok.kind, TokenKind::Ident { .. }) && !self.at_keyword("extends") {
                Some(self.parse_binding_identifier()?)
            } else if declaration {
                return self.error("a class declaration requires a name");
            } else {
                None
            };

        let super_class = if self.eat_keyword("extends")? {
            Some(Box::new(self.parse_lhs_expr()?))
        } else {
            None
        };
        let derived = super_class.is_some();

        self.expect(Punct::LBrace)?;
        let mut members = Vec::new();
        while !self.at(Punct::RBrace) {
            // A stray `;` between members is allowed and contributes nothing.
            if self.eat(Punct::Semi)? {
                continue;
            }
            members.push(self.parse_class_member(derived)?);
        }
        self.expect_op(Punct::RBrace)?;

        self.strict = outer_strict;
        self.ctx = outer_ctx;

        Ok(Class {
            name,
            super_class,
            members,
            span: self.span_from(start, line),
        })
    }

    fn parse_class_member(&mut self, derived: bool) -> LexResult<ClassMember> {
        let start = self.tok.start;
        let line = self.tok.line;

        // `static` is a modifier only when something follows it on the same
        // line; `static` alone is a field name.
        let mut is_static = false;
        if self.at_keyword("static") {
            let t = self.peek(Regexp::Allowed)?;
            let is_modifier = match &t.kind {
                TokenKind::Punct(p) => {
                    matches!(p, Punct::LBracket | Punct::Star | Punct::LBrace)
                }
                TokenKind::Ident { .. }
                | TokenKind::String(_)
                | TokenKind::Number(_)
                | TokenKind::BigInt(_)
                | TokenKind::PrivateName(_) => true,
                _ => false,
            };
            if is_modifier {
                self.next_operand()?;
                is_static = true;
            }
        }

        // `static { ... }` initialisation block.
        if is_static && self.at(Punct::LBrace) {
            let outer = self.ctx;
            self.ctx.in_function = true;
            self.ctx.in_method = true;
            self.ctx.in_generator = false;
            self.ctx.in_async = false;
            let body = self.parse_block()?;
            self.ctx = outer;
            return Ok(ClassMember::StaticBlock(body));
        }

        // Accessors.
        for (word, kind) in [("get", PropertyKind::Get), ("set", PropertyKind::Set)] {
            if self.at_keyword(word) && self.peek_starts_property_name()? {
                self.next_operand()?;
                let key = self.parse_property_key()?;
                let value = self.parse_method_body(FunctionKind::Normal, start, line, false)?;
                return Ok(ClassMember::Method {
                    key,
                    value,
                    kind,
                    is_static,
                });
            }
        }

        let mut fn_kind = FunctionKind::Normal;
        if self.at_keyword("async") && self.peek_starts_property_name()? {
            let t = self.peek(Regexp::Allowed)?;
            if !t.newline_before {
                self.next_operand()?;
                fn_kind = FunctionKind::Async;
            }
        }
        if self.at(Punct::Star) {
            self.next_operand()?;
            fn_kind = if fn_kind == FunctionKind::Async {
                FunctionKind::AsyncGenerator
            } else {
                FunctionKind::Generator
            };
        }

        let key = self.parse_property_key()?;

        if self.at(Punct::LParen) {
            // The constructor is the only method that may call `super()`.
            let is_constructor = !is_static
                && fn_kind == FunctionKind::Normal
                && matches!(&key, PropertyKey::Ident(n) if n.eq_str("constructor"))
                || !is_static && matches!(&key, PropertyKey::String(n) if n.eq_str("constructor"));
            let value = self.parse_method_body(fn_kind, start, line, is_constructor && derived)?;
            return Ok(ClassMember::Method {
                key,
                value,
                kind: PropertyKind::Method,
                is_static,
            });
        }
        if fn_kind != FunctionKind::Normal {
            return self.error("expecting '(' after a method name");
        }

        // A field.
        let value = if self.eat(Punct::Eq)? {
            // A field initialiser runs as a method body: it sees `this` and
            // `super`, but is not a generator or async.
            let outer = self.ctx;
            self.ctx.in_method = true;
            self.ctx.in_generator = false;
            self.ctx.in_async = false;
            let e = self.parse_assignment_expr()?;
            self.ctx = outer;
            Some(e)
        } else {
            None
        };
        self.semicolon()?;
        Ok(ClassMember::Field {
            key,
            value,
            is_static,
        })
    }
}

// ---------------------------------------------------------------------------
// Modules
// ---------------------------------------------------------------------------

impl<'a> Parser<'a> {
    fn parse_import_declaration(&mut self) -> LexResult<Stmt> {
        let start = self.tok.start;
        let line = self.tok.line;
        self.next_operand()?;

        // `import "module"` with no bindings.
        if let TokenKind::String(source) = self.tok.kind.clone() {
            self.next_operator()?;
            let attributes = self.parse_import_attributes()?;
            self.semicolon()?;
            return Ok(Stmt {
                span: self.span_from(start, line),
                kind: StmtKind::Import(ImportDecl {
                    specifiers: Vec::new(),
                    source,
                    attributes,
                }),
            });
        }

        let mut specifiers = Vec::new();
        // A default binding, optionally followed by a namespace or named list.
        if matches!(self.tok.kind, TokenKind::Ident { .. }) {
            let local = self.parse_binding_identifier()?;
            specifiers.push(ImportSpecifier::Default(local));
            if self.eat(Punct::Comma)? {
                self.parse_import_bindings(&mut specifiers)?;
            }
        } else {
            self.parse_import_bindings(&mut specifiers)?;
        }

        if !self.eat_keyword("from")? {
            return self.error("expecting 'from'");
        }
        let TokenKind::String(source) = self.tok.kind.clone() else {
            return self.error("expecting a module specifier");
        };
        self.next_operator()?;
        let attributes = self.parse_import_attributes()?;
        self.semicolon()?;
        Ok(Stmt {
            span: self.span_from(start, line),
            kind: StmtKind::Import(ImportDecl {
                specifiers,
                source,
                attributes,
            }),
        })
    }

    fn parse_import_bindings(&mut self, out: &mut Vec<ImportSpecifier>) -> LexResult<()> {
        if self.at(Punct::Star) {
            self.next_operand()?;
            if !self.eat_keyword("as")? {
                return self.error("expecting 'as'");
            }
            out.push(ImportSpecifier::Namespace(self.parse_binding_identifier()?));
            return Ok(());
        }
        self.expect(Punct::LBrace)?;
        while !self.at(Punct::RBrace) {
            // The imported name may be any `IdentifierName` or a string.
            let imported = match self.tok.kind.clone() {
                TokenKind::Ident { name, .. } => {
                    self.next_operator()?;
                    name
                }
                TokenKind::String(s) => {
                    self.next_operator()?;
                    s
                }
                _ => return self.error("expecting an imported name"),
            };
            let local = if self.eat_keyword("as")? {
                self.parse_binding_identifier()?
            } else {
                imported.clone()
            };
            out.push(ImportSpecifier::Named { imported, local });
            if !self.eat(Punct::Comma)? {
                break;
            }
        }
        self.expect_op(Punct::RBrace)?;
        Ok(())
    }

    /// `with { type: "json" }`, and the deprecated `assert` spelling.
    fn parse_import_attributes(&mut self) -> LexResult<Vec<(JsStr, JsStr)>> {
        if !(self.at_keyword("with") || self.at_keyword("assert")) {
            return Ok(Vec::new());
        }
        // A line terminator before `assert` makes it a separate statement.
        if self.at_keyword("assert") && self.tok.newline_before {
            return Ok(Vec::new());
        }
        self.next_operand()?;
        self.expect(Punct::LBrace)?;
        let mut out = Vec::new();
        while !self.at(Punct::RBrace) {
            let key = match self.tok.kind.clone() {
                TokenKind::Ident { name, .. } => {
                    self.next_operator()?;
                    name
                }
                TokenKind::String(s) => {
                    self.next_operator()?;
                    s
                }
                _ => return self.error("expecting an attribute name"),
            };
            self.expect(Punct::Colon)?;
            let TokenKind::String(value) = self.tok.kind.clone() else {
                return self.error("an import attribute value must be a string");
            };
            self.next_operator()?;
            out.push((key, value));
            if !self.eat(Punct::Comma)? {
                break;
            }
        }
        self.expect_op(Punct::RBrace)?;
        Ok(out)
    }

    fn parse_export_declaration(&mut self) -> LexResult<Stmt> {
        let start = self.tok.start;
        let line = self.tok.line;
        self.next_operand()?;

        // `export * from "m"` / `export * as ns from "m"`.
        if self.at(Punct::Star) {
            self.next_operand()?;
            let alias = if self.eat_keyword("as")? {
                Some(match self.tok.kind.clone() {
                    TokenKind::Ident { name, .. } => {
                        self.next_operator()?;
                        name
                    }
                    TokenKind::String(s) => {
                        self.next_operator()?;
                        s
                    }
                    _ => return self.error("expecting an exported name"),
                })
            } else {
                None
            };
            if !self.eat_keyword("from")? {
                return self.error("expecting 'from'");
            }
            let TokenKind::String(source) = self.tok.kind.clone() else {
                return self.error("expecting a module specifier");
            };
            self.next_operator()?;
            let attributes = self.parse_import_attributes()?;
            self.semicolon()?;
            return Ok(Stmt {
                span: self.span_from(start, line),
                kind: StmtKind::Export(ExportDecl::All {
                    alias,
                    source,
                    attributes,
                }),
            });
        }

        // `export default ...`
        if self.at_keyword("default") {
            self.next_operand()?;
            // A default export may be anonymous, which an ordinary declaration
            // may not, so these are parsed as expressions-with-a-statement-shape
            // rather than routed through `parse_statement_list_item`.
            let inner = if self.at_keyword("function") {
                let s = self.tok.start;
                let l = self.tok.line;
                self.next_operand()?;
                let f = self.parse_function_rest(FunctionKind::Normal, false, s, l)?;
                Stmt {
                    span: self.span_from(s, l),
                    kind: StmtKind::Function(Box::new(f)),
                }
            } else if self.at_keyword("class") {
                let s = self.tok.start;
                let l = self.tok.line;
                self.next_operand()?;
                let c = self.parse_class_rest(false, s, l)?;
                Stmt {
                    span: self.span_from(s, l),
                    kind: StmtKind::Class(Box::new(c)),
                }
            } else if self.at_keyword("async") && self.peek_is_function_on_same_line()? {
                let s = self.tok.start;
                let l = self.tok.line;
                self.next_operand()?;
                self.next_operand()?;
                let kind = if self.at(Punct::Star) {
                    self.next_operand()?;
                    FunctionKind::AsyncGenerator
                } else {
                    FunctionKind::Async
                };
                let f = self.parse_function_rest(kind, false, s, l)?;
                Stmt {
                    span: self.span_from(s, l),
                    kind: StmtKind::Function(Box::new(f)),
                }
            } else {
                let e = self.parse_assignment_expr()?;
                self.semicolon()?;
                Stmt {
                    span: self.span_from(start, line),
                    kind: StmtKind::Expr(e),
                }
            };
            return Ok(Stmt {
                span: self.span_from(start, line),
                kind: StmtKind::Export(ExportDecl::Default(Box::new(inner))),
            });
        }

        // `export { ... }` with an optional `from`.
        if self.at(Punct::LBrace) {
            self.next_operand()?;
            let mut specifiers = Vec::new();
            while !self.at(Punct::RBrace) {
                let local = match self.tok.kind.clone() {
                    TokenKind::Ident { name, .. } => {
                        self.next_operator()?;
                        name
                    }
                    TokenKind::String(s) => {
                        self.next_operator()?;
                        s
                    }
                    _ => return self.error("expecting an exported name"),
                };
                let exported = if self.eat_keyword("as")? {
                    match self.tok.kind.clone() {
                        TokenKind::Ident { name, .. } => {
                            self.next_operator()?;
                            name
                        }
                        TokenKind::String(s) => {
                            self.next_operator()?;
                            s
                        }
                        _ => return self.error("expecting an exported name"),
                    }
                } else {
                    local.clone()
                };
                specifiers.push(ExportSpecifier { local, exported });
                if !self.eat(Punct::Comma)? {
                    break;
                }
            }
            self.expect_op(Punct::RBrace)?;
            let source = if self.eat_keyword("from")? {
                let TokenKind::String(s) = self.tok.kind.clone() else {
                    return self.error("expecting a module specifier");
                };
                self.next_operator()?;
                Some(s)
            } else {
                None
            };
            let attributes = if source.is_some() {
                self.parse_import_attributes()?
            } else {
                Vec::new()
            };
            self.semicolon()?;
            return Ok(Stmt {
                span: self.span_from(start, line),
                kind: StmtKind::Export(ExportDecl::Named {
                    specifiers,
                    source,
                    attributes,
                }),
            });
        }

        // `export <declaration>`
        let inner = self.parse_statement_list_item()?;
        Ok(Stmt {
            span: self.span_from(start, line),
            kind: StmtKind::Export(ExportDecl::Declaration(Box::new(inner))),
        })
    }
}

/// Whether every parameter is a plain name with no default, which is what a
/// `"use strict"` directive in the body requires.
fn params_are_simple(params: &[crate::ast::Param]) -> bool {
    params
        .iter()
        .all(|p| !p.rest && matches!(p.pattern, Pattern::Ident(_)))
}

/// Every name a binding pattern introduces.
fn collect_pattern_names(p: &Pattern, out: &mut Vec<JsStr>) {
    match p {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::Member(_) => {}
        Pattern::Array { elements, rest } => {
            for e in elements.iter().flatten() {
                collect_pattern_names(e, out);
            }
            if let Some(r) = rest {
                collect_pattern_names(r, out);
            }
        }
        Pattern::Object { properties, rest } => {
            for prop in properties {
                collect_pattern_names(&prop.value, out);
            }
            if let Some(r) = rest {
                collect_pattern_names(r, out);
            }
        }
        Pattern::Default { pattern, .. } => collect_pattern_names(pattern, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(src: &str) -> LexResult<Program> {
        let mut p = Parser::new(src, SourceType::Script, Interner::new())?;
        // What a level of nesting costs depends on the target and on whether
        // the build is optimised -- eight kilobytes a level for an unoptimised
        // WebAssembly build. These tests are about what the parser makes of
        // its input, not about where it stops, so they are given room.
        p.set_stack_headroom(64 * 1024 * 1024);
        p.parse_program()
    }

    fn parse_module(src: &str) -> LexResult<Program> {
        Parser::new(src, SourceType::Module, Interner::new())?.parse_program()
    }

    fn ok(src: &str) -> Program {
        match parse(src) {
            Ok(p) => p,
            Err(e) => panic!("{src:?} should parse, got: {}", e.message),
        }
    }

    fn err(src: &str) -> String {
        match parse(src) {
            Ok(_) => panic!("{src:?} should not parse"),
            Err(e) => e.message,
        }
    }

    /// The single expression of a one-statement program.
    fn expr(src: &str) -> ExprKind {
        let p = ok(src);
        assert_eq!(p.body.len(), 1, "expected one statement in {src:?}");
        match p.body.into_iter().next().unwrap().kind {
            StmtKind::Expr(e) => e.kind,
            other => panic!("expected an expression statement, got {other:?}"),
        }
    }

    #[test]
    fn parses_a_range_of_statements() {
        for src in [
            "var a = 1;",
            "let a = 1, b = 2;",
            "const a = 1;",
            "if (a) b; else c;",
            "while (a) b;",
            "do a; while (b)",
            "for (let i = 0; i < 10; i++) x;",
            "for (;;) x;",
            "for (const k in o) x;",
            "for (const v of a) x;",
            "switch (a) { case 1: b; break; default: c; }",
            "try { a } catch (e) { b } finally { c }",
            "try { a } catch { b }",
            "try { a } finally { b }",
            "function f(a, b = 1, ...c) { return a; }",
            "class A extends B { constructor() { super(); } m() {} static s() {} get g() {} set g(v) {} #p = 1; static { x } }",
            "label: for (;;) { break label; continue label; }",
            "with (o) { x }",
            "debugger;",
            "{ let a; }",
            ";",
            "throw new Error('x');",
        ] {
            ok(src);
        }
    }

    #[test]
    fn operator_precedence_and_associativity() {
        // `*` binds tighter than `+`.
        match expr("1 + 2 * 3") {
            ExprKind::Binary { op, right, .. } => {
                assert_eq!(op, BinaryOp::Add);
                assert!(matches!(
                    right.kind,
                    ExprKind::Binary {
                        op: BinaryOp::Mul,
                        ..
                    }
                ));
            }
            other => panic!("got {other:?}"),
        }
        // `**` is right-associative: 2 ** (3 ** 2).
        match expr("2 ** 3 ** 2") {
            ExprKind::Binary { op, right, .. } => {
                assert_eq!(op, BinaryOp::Pow);
                assert!(matches!(
                    right.kind,
                    ExprKind::Binary {
                        op: BinaryOp::Pow,
                        ..
                    }
                ));
            }
            other => panic!("got {other:?}"),
        }
        // `-` is left-associative: (1 - 2) - 3.
        match expr("1 - 2 - 3") {
            ExprKind::Binary { op, left, .. } => {
                assert_eq!(op, BinaryOp::Sub);
                assert!(matches!(
                    left.kind,
                    ExprKind::Binary {
                        op: BinaryOp::Sub,
                        ..
                    }
                ));
            }
            other => panic!("got {other:?}"),
        }
        // Equality binds looser than relational, tighter than `&`.
        match expr("a & b == c") {
            ExprKind::Binary { op, right, .. } => {
                assert_eq!(op, BinaryOp::BitAnd, "& is looser than ==");
                assert!(matches!(
                    right.kind,
                    ExprKind::Binary {
                        op: BinaryOp::Eq,
                        ..
                    }
                ));
            }
            other => panic!("got {other:?}"),
        }
        match expr("a == b < c") {
            ExprKind::Binary { op, right, .. } => {
                assert_eq!(op, BinaryOp::Eq, "== is looser than <");
                assert!(matches!(
                    right.kind,
                    ExprKind::Binary {
                        op: BinaryOp::Lt,
                        ..
                    }
                ));
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn nullish_may_not_be_mixed_with_logical_operators() {
        assert!(err("a ?? b || c").contains("cannot be mixed"));
        assert!(err("a || b ?? c").contains("cannot be mixed"));
        assert!(err("a ?? b && c").contains("cannot be mixed"));
        // Parenthesised, it is fine.
        ok("(a ?? b) || c");
        ok("a ?? (b || c)");
    }

    #[test]
    fn exponent_rejects_an_unparenthesised_unary_base() {
        assert!(err("-a ** b").contains("unary"));
        assert!(err("typeof a ** b").contains("unary"));
        ok("(-a) ** b");
        ok("a ** -b");
    }

    #[test]
    fn arrow_functions_in_their_various_shapes() {
        assert!(matches!(expr("x => x"), ExprKind::Arrow(_)));
        assert!(matches!(expr("() => 1"), ExprKind::Arrow(_)));
        assert!(matches!(expr("(a, b) => a"), ExprKind::Arrow(_)));
        assert!(matches!(expr("(a, ...b) => a"), ExprKind::Arrow(_)));
        assert!(matches!(expr("({a}) => a"), ExprKind::Arrow(_)));
        assert!(matches!(expr("([a]) => a"), ExprKind::Arrow(_)));
        assert!(matches!(expr("(a = 1) => a"), ExprKind::Arrow(_)));
        assert!(matches!(expr("x => { return x; }"), ExprKind::Arrow(_)));
        assert!(matches!(expr("async x => x"), ExprKind::Arrow(_)));
        assert!(matches!(expr("async (a, b) => a"), ExprKind::Arrow(_)));

        // The same text without `=>` is an ordinary expression.
        assert!(matches!(expr("(a, b)"), ExprKind::Sequence(_)));
        assert!(matches!(expr("(a)"), ExprKind::Ident(_)));
        // `async` alone is an identifier.
        assert!(matches!(expr("async"), ExprKind::Ident(_)));
    }

    #[test]
    fn a_newline_before_the_arrow_is_a_syntax_error() {
        // The `=>` of an arrow may not be preceded by a line terminator.
        assert!(parse("var f = x\n=> x").is_err());
    }

    #[test]
    fn destructuring_covers_both_grammars() {
        // As a declaration.
        ok("let [a, , b = 1, ...c] = x;");
        ok("let {a, b: c, d = 1, ...e} = x;");
        ok("let [{a}, [b]] = x;");
        // As an assignment, where the literal is reinterpreted.
        match expr("[a, b] = c") {
            ExprKind::Assign { target, .. } => {
                assert!(matches!(
                    *target,
                    AssignTarget::Pattern(Pattern::Array { .. })
                ));
            }
            other => panic!("got {other:?}"),
        }
        match expr("({a, b} = c)") {
            ExprKind::Assign { target, .. } => {
                assert!(matches!(
                    *target,
                    AssignTarget::Pattern(Pattern::Object { .. })
                ));
            }
            other => panic!("got {other:?}"),
        }
        // A member expression is a valid assignment-pattern element.
        ok("[o.x, o['y']] = z;");
        // But not a valid declaration target.
        assert!(parse("let [o.x] = z;").is_err());
    }

    #[test]
    fn invalid_assignment_targets_are_rejected() {
        assert!(err("1 = 2").contains("invalid assignment target"));
        assert!(err("f() = 2").contains("invalid assignment target"));
        assert!(err("(a + b) = 2").contains("invalid assignment target"));
        assert!(err("1++").contains("invalid assignment target"));
        ok("a.b = 2");
        ok("a[b] = 2");
    }

    #[test]
    fn optional_chaining_and_member_access() {
        assert!(matches!(expr("a?.b"), ExprKind::OptionalChain(_)));
        assert!(matches!(expr("a?.[b]"), ExprKind::OptionalChain(_)));
        assert!(matches!(expr("a?.(b)"), ExprKind::OptionalChain(_)));
        assert!(matches!(expr("a?.b.c.d"), ExprKind::OptionalChain(_)));
        // Without `?.` there is no chain node.
        assert!(matches!(expr("a.b.c"), ExprKind::Member { .. }));
        // A tagged template may not appear in an optional chain.
        assert!(err("a?.b`x`").contains("optional chain"));
    }

    #[test]
    fn new_binds_tighter_than_call() {
        // `new a.b()` constructs `a.b`; the arguments belong to `new`.
        match expr("new a.b()") {
            ExprKind::New { callee, args } => {
                assert!(matches!(callee.kind, ExprKind::Member { .. }));
                assert!(args.is_empty());
            }
            other => panic!("got {other:?}"),
        }
        // `new a()()` is a call on the result of the construction.
        match expr("new a()()") {
            ExprKind::Call { callee, .. } => {
                assert!(matches!(callee.kind, ExprKind::New { .. }));
            }
            other => panic!("got {other:?}"),
        }
        assert!(matches!(expr("new new a()"), ExprKind::New { .. }));
    }

    #[test]
    fn automatic_semicolon_insertion() {
        // A newline ends the statement.
        assert_eq!(ok("a\nb").body.len(), 2);
        assert_eq!(ok("var a = 1\nvar b = 2").body.len(), 2);
        // `}` and end of input also terminate.
        ok("function f() { return }");
        ok("a");
        // No newline and no semicolon is an error.
        assert!(err("a b").contains("expecting ';'"));
        // A restricted production: the operand cannot be on the next line.
        let p = ok("function f() { return\n1 }");
        match &p.body[0].kind {
            StmtKind::Function(f) => match &f.body {
                FunctionBody::Block(b) => {
                    assert!(
                        matches!(b[0].kind, StmtKind::Return(None)),
                        "a newline after `return` inserts a semicolon"
                    );
                    assert_eq!(b.len(), 2);
                }
                _ => panic!("expected a block body"),
            },
            other => panic!("got {other:?}"),
        }
        assert!(err("throw\n1").contains("line terminator"));
        // `++` on the next line applies to the next statement, not this one.
        assert_eq!(ok("a\n++b").body.len(), 2);
    }

    #[test]
    fn templates_and_tagged_templates() {
        assert!(matches!(expr("`abc`"), ExprKind::Template { .. }));
        match expr("`a${1}b${2}c`") {
            ExprKind::Template { quasis, exprs } => {
                assert_eq!(exprs.len(), 2);
                assert_eq!(quasis.len(), 3, "always one more quasi than expression");
            }
            other => panic!("got {other:?}"),
        }
        assert!(matches!(
            expr("tag`a${1}b`"),
            ExprKind::TaggedTemplate { .. }
        ));
        assert!(matches!(
            expr("`${`nested${1}`}`"),
            ExprKind::Template { .. }
        ));
    }

    #[test]
    fn regexp_versus_division_in_context() {
        // After `=` an operand is expected, so `/` starts a literal.
        assert!(matches!(expr("/ab+c/gi"), ExprKind::Regexp { .. }));
        // After an identifier an operator is expected, so `/` is division.
        match expr("a / b / c") {
            ExprKind::Binary { op, .. } => assert_eq!(op, BinaryOp::Div),
            other => panic!("got {other:?}"),
        }
        ok("var x = a / 2;");
        ok("var re = /a/;");
        // After `)` of an `if`, a regexp is allowed again.
        ok("if (a) /re/.test(b);");
    }

    #[test]
    fn strict_mode_restrictions() {
        // The directive must be recognised before the body is parsed.
        assert!(err("'use strict'; with (o) {}").contains("strict"));
        assert!(err("'use strict'; var eval = 1;").contains("strict"));
        assert!(err("'use strict'; delete x;").contains("strict"));
        // Sloppy mode allows all of these.
        ok("with (o) {}");
        ok("var eval = 1;");
        ok("delete x;");
        // A non-directive string does not enable strict mode.
        ok("('use strict'); with (o) {}");
    }

    #[test]
    fn reserved_words_are_rejected_as_bindings() {
        assert!(err("var if = 1;").contains("reserved"));
        assert!(err("var class = 1;").contains("reserved"));
        assert!(err("var super = 1;").contains("reserved"));
        // Strict-only reserved words are fine in sloppy mode.
        ok("var yield = 1;");
        ok("var static = 1;");
        assert!(err("'use strict'; var yield = 1;").contains("reserved"));
        assert!(err("'use strict'; var static = 1;").contains("reserved"));
    }

    #[test]
    fn contextual_keywords_stay_usable_as_names() {
        for name in [
            "async", "get", "set", "of", "from", "as", "let", "static", "target", "meta", "using",
        ] {
            ok(&format!("var {name} = 1;"));
            ok(&format!("({name});"));
        }
        // `let` followed by something that cannot begin a binding is a name.
        // `let` is a binding name in sloppy mode, but `let [` always begins a
        // declaration, which is why that spelling is not listed here.
        ok("var let = 1;");
        ok("let.x;");
    }

    #[test]
    fn generators_and_async_functions() {
        ok("function* g() { yield 1; yield* h(); }");
        ok("async function f() { await x; }");
        ok("async function* g() { for await (const x of y) {} }");
        // `yield` and `await` are only operators in the right context.
        ok("function f() { var yield = 1; }");
        assert!(err("function* g() { var yield = 1; }").contains("yield"));
        assert!(err("async function f() { var await = 1; }").contains("await"));
        // `for await` requires `of`.
        assert!(err("async function f() { for await (;;) {} }").contains("of"));
    }

    #[test]
    fn return_is_only_valid_inside_a_function() {
        assert!(err("return 1;").contains("outside of a function"));
        ok("function f() { return 1; }");
        ok("var f = () => { return 1; };");
    }

    #[test]
    fn super_is_restricted_to_methods_and_derived_constructors() {
        ok("class A extends B { constructor() { super(); } }");
        ok("class A { m() { super.x; } }");
        ok("({ m() { super.x } });");
        assert!(err("class A { constructor() { super(); } }").contains("derived constructor"));
        assert!(err("function f() { super.x; }").contains("method"));
        assert!(err("super.x;").contains("method"));
    }

    #[test]
    fn modules_parse_import_and_export() {
        for src in [
            "import 'm';",
            "import a from 'm';",
            "import * as ns from 'm';",
            "import { a, b as c } from 'm';",
            "import a, { b } from 'm';",
            "import a, * as ns from 'm';",
            "import json from 'm' with { type: 'json' };",
            "export {};",
            "export { a, b as c };",
            "export { a } from 'm';",
            "export * from 'm';",
            "export * as ns from 'm';",
            "export default 1;",
            "export default function f() {}",
            "export default class {}",
            "export const a = 1;",
            "export function f() {}",
        ] {
            if let Err(e) = parse_module(src) {
                panic!("{src:?} should parse as a module, got: {}", e.message);
            }
        }
        // Import and export are not statements in a script.
        assert!(parse("export const a = 1;").is_err());
    }

    #[test]
    fn modules_are_implicitly_strict() {
        let p = parse_module("var a = 1;").unwrap();
        assert!(p.strict);
        assert!(parse_module("with (o) {}").is_err());
        assert!(parse_module("var await = 1;").is_err());
    }

    #[test]
    fn object_literals_cover_every_property_form() {
        match expr("({ a: 1, b, 'c': 2, 3: 4, [d]: 5, m() {}, get g() {}, set g(v) {}, *gen() {}, async am() {}, ...rest })") {
            ExprKind::Object(props) => assert_eq!(props.len(), 11),
            other => panic!("got {other:?}"),
        }
        // `get` and `set` are ordinary names when not followed by a key.
        match expr("({ get: 1, set: 2 })") {
            ExprKind::Object(props) => {
                assert_eq!(props.len(), 2);
                for p in &props {
                    match p {
                        PropertyDef::Property { kind, .. } => {
                            assert_eq!(*kind, PropertyKind::Init)
                        }
                        _ => panic!("expected a plain property"),
                    }
                }
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn array_literals_keep_holes() {
        match expr("[1, , 3, ...r]") {
            ExprKind::Array(els) => {
                assert_eq!(els.len(), 4);
                assert!(matches!(els[1], ArrayElement::Hole));
                assert!(matches!(els[3], ArrayElement::Spread(_)));
            }
            other => panic!("got {other:?}"),
        }
        // A trailing comma is not a hole.
        match expr("[1, 2,]") {
            ExprKind::Array(els) => assert_eq!(els.len(), 2),
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn class_members_and_private_names() {
        let p = ok("class A { #x = 1; #m() {} static #s = 2; get #g() { return 1 } }");
        match &p.body[0].kind {
            StmtKind::Class(c) => assert_eq!(c.members.len(), 4),
            other => panic!("got {other:?}"),
        }
        // `static` is a field name when nothing follows it.
        let p = ok("class A { static = 1; }");
        match &p.body[0].kind {
            StmtKind::Class(c) => {
                assert!(matches!(
                    c.members[0],
                    ClassMember::Field {
                        is_static: false,
                        ..
                    }
                ));
            }
            other => panic!("got {other:?}"),
        }
        // `#x in obj` is the private-name check.
        ok("class A { static m(o) { return #x in o; } #x; }");
    }

    #[test]
    fn labelled_statements_and_labels() {
        ok("a: b: for (;;) break a;");
        // A label is distinguished from an expression by the `:`.
        assert!(matches!(ok("a;").body[0].kind, StmtKind::Expr(_)));
        assert!(matches!(ok("a: b;").body[0].kind, StmtKind::Labeled { .. }));
    }

    #[test]
    fn comma_and_conditional_operators() {
        assert!(matches!(expr("a, b, c"), ExprKind::Sequence(_)));
        match expr("a ? b : c ? d : e") {
            ExprKind::Conditional { alternate, .. } => {
                assert!(
                    matches!(alternate.kind, ExprKind::Conditional { .. }),
                    "?: is right-associative"
                );
            }
            other => panic!("got {other:?}"),
        }
        // Assignment is right-associative and lower than `?:`.
        assert!(matches!(expr("a = b = c"), ExprKind::Assign { .. }));
    }

    #[test]
    fn for_loop_headers_disambiguate_in() {
        // `in` inside a `for` initialiser is the for-in keyword, not the operator.
        assert!(matches!(
            ok("for (a in b) c;").body[0].kind,
            StmtKind::ForIn { .. }
        ));
        assert!(matches!(
            ok("for (var a in b) c;").body[0].kind,
            StmtKind::ForIn { .. }
        ));
        assert!(matches!(
            ok("for (let a of b) c;").body[0].kind,
            StmtKind::ForOf { .. }
        ));
        // Parenthesised, `in` is the operator again.
        assert!(matches!(
            ok("for (var a = (b in c);;) d;").body[0].kind,
            StmtKind::For { .. }
        ));
        // Destructuring targets.
        ok("for ([a, b] of c) d;");
        ok("for ({a} of c) d;");
    }

    #[test]
    fn spans_point_at_the_source() {
        let p = ok("  var a = 1;");
        assert_eq!(p.body[0].span.start, 2);
        assert_eq!(p.body[0].span.line, 1);
        let p = ok("a;\nb;");
        assert_eq!(p.body[1].span.line, 2);
    }

    #[test]
    fn deeply_nested_input_does_not_misparse() {
        let src = format!("{}1{}", "(".repeat(64), ")".repeat(64));
        ok(&src);
        let src = format!("[{}]", "[".repeat(32).to_string() + &"]".repeat(32));
        ok(&src);
    }
}
