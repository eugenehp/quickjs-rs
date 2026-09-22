//! The `quickrs` command-line engine.

use quickrs_core::prelude::{Context, Value};
use quickrs_libc::FileLoader;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut eval_source: Option<String> = None;
    let mut as_module: Option<bool> = None;
    let mut files: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        match args[i].as_str() {
            "-e" | "--eval" => {
                i += 1;
                match args.get(i) {
                    Some(s) => eval_source = Some(s.clone()),
                    None => {
                        eprintln!("qjs: -e needs an argument");
                        return ExitCode::from(1);
                    }
                }
            }
            "-m" | "--module" => as_module = Some(true),
            "--script" => as_module = Some(false),
            "-h" | "--help" => {
                print_help();
                return ExitCode::SUCCESS;
            }
            "-v" | "--version" => {
                println!("qjs {} (pure Rust)", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            other if other.starts_with('-') && other.len() > 1 => {
                eprintln!("qjs: unknown option '{other}'");
                return ExitCode::from(1);
            }
            other => {
                // Everything from the script name on belongs to the script.
                files.push(other.to_string());
                files.extend(args[i + 1..].iter().cloned());
                break;
            }
        }
        i += 1;
    }

    let mut ctx = Context::new();
    quickrs_libc::install(&mut ctx);
    quickrs_libc::set_script_args(&mut ctx, &files);

    if let Some(src) = eval_source {
        return run(&mut ctx, &src, "<cmdline>", as_module.unwrap_or(false));
    }

    if files.is_empty() {
        print_help();
        return ExitCode::SUCCESS;
    }

    // Only the first file is run; the rest are its arguments.
    for path in files.iter().take(1) {
        let source = match quickrs_libc::read_file(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("qjs: cannot read '{path}': {e}");
                return ExitCode::from(1);
            }
        };
        // A file is treated as a module when asked, or when its extension says
        // so, or when it obviously contains module syntax.
        let module = as_module.unwrap_or_else(|| {
            path.ends_with(".mjs") || looks_like_module(&source) || ctx.detect_module(&source)
        });
        let code = run(&mut ctx, &source, path, module);
        if code != ExitCode::SUCCESS {
            return code;
        }
    }
    ExitCode::SUCCESS
}

/// A cheap check for top-level `import`/`export`, used when nothing else says
/// how to treat the file.
fn looks_like_module(source: &str) -> bool {
    source.lines().any(|line| {
        let t = line.trim_start();
        t.starts_with("import ")
            || t.starts_with("import{")
            || t.starts_with("import*")
            || t.starts_with("export ")
            || t.starts_with("export{")
            || t.starts_with("export default")
    })
}

fn run(ctx: &mut Context, source: &str, name: &str, module: bool) -> ExitCode {
    let result = if module {
        let dir = std::path::Path::new(name)
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_default();
        let mut loader = FileLoader::new(dir.clone());
        // A dynamic `import()` resolves against the same directory.
        ctx.set_module_loader(Box::new(FileLoader::new(dir)));
        ctx.compile_module(name, source)
            .and_then(|m| ctx.load_module_deps(&m, &mut loader))
            .and_then(|m| {
                ctx.link_module(&m)?;
                ctx.evaluate_module(&m)
            })
    } else {
        ctx.eval_named(source, quickrs_core::ast::SourceType::Script, name)
    };

    if let Err(e) = result {
        report(ctx, &e, name);
        return ExitCode::from(1);
    }
    // Drain the microtask queue, so promise callbacks and timers run before
    // the process exits.
    if let Err(e) = ctx.run_jobs() {
        report(ctx, &e, name);
        return ExitCode::from(1);
    }
    // Timers keep the process alive after the script returns, which is what
    // makes `os.setTimeout` useful at all.
    if let Err(e) = quickrs_libc::os::run_timers(ctx) {
        report(ctx, &e, name);
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}

fn report(ctx: &mut Context, err: &Value, name: &str) {
    let text = ctx.format_exception(err);
    eprintln!("{name}: uncaught {text}");
    // An `Error` carries a line number when it came from a parse failure.
    if let Value::Object(_) = err {
        if let Ok(line) = ctx.get_property(
            err,
            &quickrs_core::value::PropKey::from_string(&ctx.intern("lineNumber")),
        ) {
            if !line.is_undefined() {
                if let Ok(s) = ctx.to_rust_string(&line) {
                    eprintln!("  at line {s}");
                }
            }
        }
    }
}

fn print_help() {
    println!(
        "usage: qjs [options] [file...]

  -e, --eval SOURCE   evaluate SOURCE
  -m, --module        treat the input as a module
      --script        treat the input as a script
  -v, --version       print the version
  -h, --help          print this message

A file is treated as a module when it ends in .mjs or contains top-level
import or export."
    );
}
