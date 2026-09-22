//! Runs upstream's own test suite against this engine.
//!
//! Each test file gets a fresh context, so one failure cannot affect the next.
//! A test passes when it runs to completion with no uncaught exception, which is
//! what upstream's harness checks: the tests assert internally and throw on
//! failure.

use quickrs_core::context::Context;
use quickrs_libc::FileLoader;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

struct Outcome {
    name: String,
    result: Result<(), String>,
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut verbose = false;
    let mut filter: Option<String> = None;
    args.retain(|a| {
        if a == "-v" || a == "--verbose" {
            verbose = true;
            false
        } else {
            true
        }
    });
    if let Some(pos) = args.iter().position(|a| a == "--filter") {
        filter = args.get(pos + 1).cloned();
        args.drain(pos..=pos + 1);
    }

    let dir = args
        .first()
        .cloned()
        .unwrap_or_else(|| "../quickjs/tests".to_string());
    let dir = PathBuf::from(&dir);
    if !dir.is_dir() {
        eprintln!("quickrs-test: '{}' is not a directory", dir.display());
        eprintln!("usage: quickrs-test [DIR] [--filter SUBSTRING] [-v]");
        return ExitCode::from(2);
    }

    let mut files: Vec<PathBuf> = match std::fs::read_dir(&dir) {
        Ok(entries) => entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "js"))
            .collect(),
        Err(e) => {
            eprintln!("qjs-test: cannot read '{}': {e}", dir.display());
            return ExitCode::from(2);
        }
    };
    files.sort();

    // Upstream lists the files its own suite skips -- fixtures, the worker's
    // own module, and the benchmark -- so this harness skips them too.
    let excluded = read_exclusions(&dir);

    let mut outcomes = Vec::new();
    for path in &files {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        // Files that exist to be imported by another test, not run on their
        // own, plus whatever upstream's own configuration excludes.
        if name.starts_with("fixture_") || name == "assert.js" {
            continue;
        }
        if excluded.iter().any(|e| e == &name) {
            continue;
        }
        if let Some(f) = &filter {
            if !name.contains(f.as_str()) {
                continue;
            }
        }
        if verbose {
            // Printed before the test runs, so a test that aborts the process
            // still names itself.
            eprintln!("run   {name}");
        }
        outcomes.push(Outcome {
            name: name.clone(),
            result: run_one(path),
        });
    }

    let passed = outcomes.iter().filter(|o| o.result.is_ok()).count();
    let failed = outcomes.len() - passed;

    for o in &outcomes {
        match &o.result {
            Ok(()) => {
                if verbose {
                    println!("pass  {}", o.name);
                }
            }
            Err(e) => {
                // A long message is truncated so the summary stays readable.
                let mut msg = e.replace('\n', " ");
                if msg.len() > 160 {
                    msg.truncate(157);
                    msg.push_str("...");
                }
                println!("FAIL  {}: {msg}", o.name);
            }
        }
    }

    println!();
    println!("{passed}/{} passed ({failed} failed)", outcomes.len());
    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// The `negative:` frontmatter a test may carry, naming the error it must
/// raise. A test with one passes only by failing in exactly that way.
fn expected_error(source: &str) -> Option<String> {
    let start = source.find("/*---")?;
    let end = source[start..].find("---*/")? + start;
    let block = &source[start..end];
    if !block.contains("negative:") {
        return None;
    }
    block
        .lines()
        .find_map(|l| l.trim().strip_prefix("type:"))
        .map(|t| t.trim().to_string())
}

/// The `qjs` object upstream's own test runner provides, which a few tests use
/// to look at engine internals.
fn install_test_globals(ctx: &mut Context) {
    let obj = ctx.new_object();
    ctx.define_method(&obj, "getStringKind", get_string_kind, 1, 0);
    let global = ctx.global();
    ctx.define_value(
        &global,
        "qjs",
        quickrs_core::value::Value::Object(obj),
        quickrs_core::object::PropFlags::C_W_E,
    );
}

fn get_string_kind(
    _ctx: &mut Context,
    _this: &quickrs_core::value::Value,
    args: &[quickrs_core::value::Value],
    _magic: i32,
) -> quickrs_core::value::JsResult<quickrs_core::value::Value> {
    let v = args
        .first()
        .cloned()
        .unwrap_or(quickrs_core::value::Value::Undefined);
    Ok(quickrs_core::value::Value::Int(
        quickrs_core::string::value_kind(&v),
    ))
}

/// The file names upstream's `tests.conf` excludes from its suite.
fn read_exclusions(dir: &Path) -> Vec<String> {
    let conf = dir.parent().map(|p| p.join("tests.conf"));
    let Some(text) = conf.and_then(|p| std::fs::read_to_string(p).ok()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut in_exclude = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_exclude = line == "[exclude]";
            continue;
        }
        if in_exclude && !line.is_empty() {
            if let Some(name) = line.rsplit('/').next() {
                out.push(name.to_string());
            }
        }
    }
    out
}

/// Run one test file to completion.
fn run_one(path: &Path) -> Result<(), String> {
    let source = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    match run_source(path, &source) {
        Ok(()) => match expected_error(&source) {
            Some(want) => Err(format!("expected a {want}, but it ran to completion")),
            None => Ok(()),
        },
        Err(e) => match expected_error(&source) {
            // The runner only sees the rendered exception, so the name is
            // matched against its prefix -- "RangeError: ..." and so on.
            Some(want) if e.starts_with(&want) => Ok(()),
            Some(want) => Err(format!("expected a {want}, got: {e}")),
            None => Err(e),
        },
    }
}

fn run_source(path: &Path, source: &str) -> Result<(), String> {
    let mut ctx = Context::new();
    quickrs_libc::install(&mut ctx);
    install_test_globals(&mut ctx);
    // A test sees itself as the only argument, which is what upstream's
    // harness gives it.
    quickrs_libc::set_script_args(&mut ctx, &[path.to_string_lossy().into_owned()]);
    // A test that does not terminate must not block the rest of the suite.
    ctx.set_instruction_budget(Some(2_000_000_000));

    let source = source.to_string();
    let name = path.to_string_lossy().into_owned();
    let dir = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
    // A test that imports or exports is a module. One that uses top-level
    // `await` or `import()` is too, but that is not always obvious from the
    // text, so a script that fails to parse is retried as a module.
    // A mention of `import` in a comment does not make a file a module, so
    // only a line that begins with the keyword counts.
    let looks_like_module = source.lines().any(|line| {
        let t = line.trim_start();
        t.starts_with("import ")
            || t.starts_with("import{")
            || t.starts_with("import*")
            || t.starts_with("export ")
            || t.starts_with("export{")
            || t.starts_with("export default")
    });

    let as_module = |ctx: &mut Context| {
        ctx.set_module_loader(Box::new(FileLoader::new(dir.clone())));
        let mut loader = FileLoader::new(dir.clone());
        ctx.compile_module(&name, &source)
            .and_then(|m| ctx.load_module_deps(&m, &mut loader))
            .and_then(|m| {
                ctx.link_module(&m)?;
                ctx.evaluate_module(&m)
            })
    };

    // A file that cannot be parsed as a script -- top-level `await`, say -- is
    // a module even without an `import` line to give it away.
    let result = if looks_like_module || ctx.detect_module(&source) {
        as_module(&mut ctx)
    } else {
        ctx.eval_named(&source, quickrs_core::ast::SourceType::Script, &name)
    };

    if let Err(e) = result {
        return Err(ctx.format_exception(&e));
    }
    // Queued jobs are part of the test: a promise that rejects with nothing to
    // handle it is a failure.
    if let Err(e) = ctx.run_jobs() {
        return Err(format!("in a queued job: {}", ctx.format_exception(&e)));
    }
    // Timers are part of the test too: one that never fires is a failure.
    if let Err(e) = quickrs_libc::os::run_timers(&mut ctx) {
        return Err(format!("in a timer: {}", ctx.format_exception(&e)));
    }
    Ok(())
}
