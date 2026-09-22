//! `os.Worker`: another agent running on its own OS thread.
//!
//! A worker has a heap of its own -- nothing but message queues and
//! `SharedArrayBuffer` memory crosses the boundary -- so the engine's
//! reference counting stays single-threaded even though the agents are not.
//! Messages are structured clones, produced by the same serialiser `qjs:bjson`
//! uses, with shared regions carried alongside the bytes rather than in them.

use quickrs_core::buffer::SharedRef;
use quickrs_core::context::Context;
use quickrs_core::gc::Gc;
use quickrs_core::object::{JsObject, PropFlags};
use quickrs_core::value::{JsResult, PropKey, Value};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// One `postMessage` in flight.
pub struct Message {
    /// Which worker sent it, so the receiving side knows whose handler to run.
    from: i64,
    data: Vec<u8>,
    regions: Vec<SharedRef>,
}

/// A mailbox one agent writes and another reads.
#[derive(Default)]
pub struct Mailbox {
    messages: Mutex<VecDeque<Message>>,
    arrived: Condvar,
}

impl Mailbox {
    fn post(&self, message: Message) {
        self.messages
            .lock()
            .expect("the mailbox lock is never poisoned")
            .push_back(message);
        self.arrived.notify_all();
    }

    fn take(&self) -> Option<Message> {
        self.messages
            .lock()
            .expect("the mailbox lock is never poisoned")
            .pop_front()
    }

    /// Wait up to `timeout` for a message, returning whether one may be there.
    fn wait(&self, timeout: Duration) {
        let guard = self
            .messages
            .lock()
            .expect("the mailbox lock is never poisoned");
        if !guard.is_empty() {
            return;
        }
        let _ = self.arrived.wait_timeout(guard, timeout);
    }
}

/// A worker as its creator sees it.
struct Record {
    id: i64,
    /// The JavaScript object, which carries `onmessage`.
    object: Gc<JsObject>,
    /// Where this worker reads its messages.
    inbox: Arc<Mailbox>,
    /// Cleared to ask the worker to stop.
    running: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// What a worker needs to talk back to whoever created it.
struct Parent {
    object: Gc<JsObject>,
    outbox: Arc<Mailbox>,
    id: i64,
}

thread_local! {
    /// The workers this agent created.
    static WORKERS: std::cell::RefCell<Vec<Record>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Where this agent's own messages arrive.
    static INBOX: std::cell::RefCell<Option<Arc<Mailbox>>> =
        const { std::cell::RefCell::new(None) };
    /// Set in a worker: the agent that created it.
    static PARENT: std::cell::RefCell<Option<Parent>> =
        const { std::cell::RefCell::new(None) };
    static NEXT_ID: std::cell::Cell<i64> = const { std::cell::Cell::new(1) };
    /// Where a worker's module specifier is resolved from.
    static BASE_DIR: std::cell::RefCell<PathBuf> =
        std::cell::RefCell::new(PathBuf::from("."));
}

/// Name the directory a `new os.Worker(specifier)` resolves against.
pub fn set_base_dir(dir: PathBuf) {
    BASE_DIR.with(|d| *d.borrow_mut() = dir);
}

/// This agent's own mailbox, created on first use.
fn inbox() -> Arc<Mailbox> {
    INBOX.with(|i| {
        let mut slot = i.borrow_mut();
        slot.get_or_insert_with(|| Arc::new(Mailbox::default()))
            .clone()
    })
}

// ---------------------------------------------------------------------------
// The constructor and its prototype
// ---------------------------------------------------------------------------

/// Install `os.Worker` and, in a worker, `os.Worker.parent`.
pub fn install(ctx: &mut Context, os: &Gc<JsObject>) {
    let base = ctx.intrinsics.object_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(
        quickrs_core::object::ClassId::Object,
        base.clone(),
    ));
    ctx.define_method(&proto, "postMessage", post_message, 1, 0);
    ctx.define_value(&proto, "onmessage", Value::Null, PropFlags::C_W_E);
    // Built by hand rather than with `new_constructor`, which would also put
    // the name on the global object; `Worker` lives only on `os`.
    let ctor = ctx.new_native_function(construct, "Worker", 1, 0);
    ctx.set_ctor_kind(&ctor, quickrs_core::object::CtorKind::Constructor);
    ctx.define_value(
        &ctor,
        "prototype",
        Value::Object(proto.clone()),
        PropFlags::NONE,
    );
    ctx.define_value(
        &proto,
        "constructor",
        Value::Object(ctor.clone()),
        PropFlags::C_W,
    );
    let _ = base;

    // A worker reaches the agent that created it through `Worker.parent`; in
    // the agent at the root there is none.
    let parent = PARENT.with(|p| p.borrow().as_ref().map(|p| p.object.clone()));
    let value = match parent {
        Some(o) => Value::Object(o),
        None => Value::Null,
    };
    ctx.define_value(&ctor, "parent", value, PropFlags::C_W);

    ctx.define_value(os, "Worker", Value::Object(ctor), PropFlags::C_W);
}

fn construct(ctx: &mut Context, _t: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if !ctx.is_constructing() {
        return ctx.throw_type("Worker requires 'new'");
    }
    let specifier = match args.first() {
        Some(v) => ctx.to_rust_string(v)?,
        None => return ctx.throw_type("a worker needs a module to run"),
    };
    let path = BASE_DIR.with(|d| d.borrow().join(&specifier));
    let dir = path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));

    // `new.target.prototype` is where the instance's prototype comes from,
    // which also lets a subclass of `Worker` work.
    let proto = match ctx.new_target().clone() {
        Value::Object(t) => {
            let key = PropKey::from_string(&ctx.intern("prototype"));
            match ctx.get_property(&Value::Object(t), &key)? {
                Value::Object(p) => Some(p),
                _ => None,
            }
        }
        _ => None,
    };
    let proto = proto.or_else(|| ctx.intrinsics.object_prototype.clone());
    let object = ctx.alloc_object(JsObject::new(quickrs_core::object::ClassId::Object, proto));
    ctx.define_value(&object, "onmessage", Value::Null, PropFlags::C_W_E);

    let id = NEXT_ID.with(|n| {
        let id = n.get();
        n.set(id + 1);
        id
    });
    let child_inbox = Arc::new(Mailbox::default());
    let parent_inbox = inbox();
    let running = Arc::new(AtomicBool::new(true));

    let thread = {
        let child_inbox = child_inbox.clone();
        let running = running.clone();
        std::thread::Builder::new()
            .name(format!("qjs-worker-{id}"))
            .stack_size(8 * 1024 * 1024)
            .spawn(move || child_main(path, dir, child_inbox, parent_inbox, running, id))
    };
    let thread = match thread {
        Ok(t) => t,
        Err(e) => return ctx.throw_type(&format!("cannot start a worker: {e}")),
    };

    WORKERS.with(|w| {
        w.borrow_mut().push(Record {
            id,
            object: object.clone(),
            inbox: child_inbox,
            running,
            thread: Some(thread),
        })
    });
    Ok(Value::Object(object))
}

/// `Worker.prototype.postMessage` and `Worker.parent.postMessage`.
fn post_message(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let Value::Object(target) = this else {
        return ctx.throw_type("postMessage on a non-worker");
    };
    let value = args.first().cloned().unwrap_or(Value::Undefined);
    let (data, regions) = crate::bjson::clone_for_transfer(ctx, &value)?;

    // Either the receiver is a worker this agent created, or it is the agent
    // that created this one.
    let to_child = WORKERS.with(|w| {
        w.borrow()
            .iter()
            .find(|r| Gc::ptr_eq(&r.object, target))
            .map(|r| (r.inbox.clone(), r.id))
    });
    if let Some((inbox, id)) = to_child {
        inbox.post(Message {
            from: id,
            data,
            regions,
        });
        return Ok(Value::Undefined);
    }
    let to_parent = PARENT.with(|p| {
        p.borrow()
            .as_ref()
            .filter(|p| Gc::ptr_eq(&p.object, target))
            .map(|p| (p.outbox.clone(), p.id))
    });
    match to_parent {
        Some((outbox, id)) => {
            outbox.post(Message {
                from: id,
                data,
                regions,
            });
            Ok(Value::Undefined)
        }
        None => ctx.throw_type("postMessage on a worker that has gone"),
    }
}

// ---------------------------------------------------------------------------
// Delivery
// ---------------------------------------------------------------------------

/// The object a message handler is called with.
fn event_for(ctx: &mut Context, message: &Message) -> JsResult<Value> {
    let data = crate::bjson::restore_transferred(ctx, &message.data, &message.regions)?;
    let event = ctx.new_object();
    ctx.define_value(&event, "data", data, PropFlags::C_W_E);
    Ok(Value::Object(event))
}

fn handler_of(ctx: &mut Context, object: &Gc<JsObject>) -> Value {
    let key = PropKey::from_string(&ctx.intern("onmessage"));
    match ctx.get_property(&Value::Object(object.clone()), &key) {
        Ok(v) if ctx.is_callable(&v) => v,
        _ => Value::Undefined,
    }
}

/// Deliver one message from a worker to its creator, if one is waiting.
///
/// Returns false when there was nothing to do.
fn deliver_to_parent(ctx: &mut Context) -> JsResult<bool> {
    let Some(message) = inbox().take() else {
        return Ok(false);
    };
    let object = WORKERS.with(|w| {
        w.borrow()
            .iter()
            .find(|r| r.id == message.from)
            .map(|r| r.object.clone())
    });
    let Some(object) = object else {
        return Ok(true);
    };
    let handler = handler_of(ctx, &object);
    if handler.is_undefined() {
        // No handler: the message is dropped, as it is in a browser.
        return Ok(true);
    }
    let event = event_for(ctx, &message)?;
    ctx.call(handler, Value::Object(object), &[event])?;
    ctx.run_jobs()?;
    Ok(true)
}

/// Whether any worker could still deliver something this agent would act on.
///
/// A worker whose thread has finished cannot post again, so it does not count
/// even if a handler is still installed: otherwise a worker that failed to
/// start would leave the loop waiting for ever.
fn parent_has_listeners(ctx: &mut Context) -> bool {
    let objects = WORKERS.with(|w| {
        w.borrow()
            .iter()
            .filter(|r| r.thread.as_ref().is_some_and(|t| !t.is_finished()))
            .map(|r| r.object.clone())
            .collect::<Vec<_>>()
    });
    objects
        .into_iter()
        .any(|o| !handler_of(ctx, &o).is_undefined())
}

/// Run the messages workers have sent, waiting up to `timeout` for one.
///
/// Returns false when no worker could send anything this agent would handle,
/// which is what lets the event loop finish.
pub fn pump(ctx: &mut Context, timeout: Duration) -> JsResult<bool> {
    let mut any = false;
    while deliver_to_parent(ctx)? {
        any = true;
    }
    if any {
        return Ok(true);
    }
    if !parent_has_listeners(ctx) {
        return Ok(false);
    }
    inbox().wait(timeout);
    while deliver_to_parent(ctx)? {}
    Ok(true)
}

/// Whether this agent has any worker at all.
pub fn any_workers() -> bool {
    WORKERS.with(|w| !w.borrow().is_empty())
}

/// Stop every worker this agent created and wait for it to finish.
///
/// Called when the event loop ends, so that a process running one script after
/// another does not accumulate threads.
pub fn shutdown(_ctx: &mut Context) {
    let records = WORKERS.with(|w| core::mem::take(&mut *w.borrow_mut()));
    for mut record in records {
        record.running.store(false, Ordering::SeqCst);
        record.inbox.arrived.notify_all();
        if let Some(thread) = record.thread.take() {
            let _ = thread.join();
        }
    }
    INBOX.with(|i| *i.borrow_mut() = None);
}

// ---------------------------------------------------------------------------
// The worker thread
// ---------------------------------------------------------------------------

fn child_main(
    path: PathBuf,
    dir: PathBuf,
    inbox: Arc<Mailbox>,
    outbox: Arc<Mailbox>,
    running: Arc<AtomicBool>,
    id: i64,
) {
    let mut ctx = Context::new();
    INBOX.with(|i| *i.borrow_mut() = Some(inbox.clone()));
    set_base_dir(dir.clone());

    // The object standing for the agent that created this one has to exist
    // before the `os` module is built, since `Worker.parent` reads it.
    let object = {
        let base = ctx.intrinsics.object_prototype.clone();
        let o = ctx.alloc_object(JsObject::new(quickrs_core::object::ClassId::Object, base));
        ctx.define_method(&o, "postMessage", post_message, 1, 0);
        ctx.define_value(&o, "onmessage", Value::Null, PropFlags::C_W_E);
        o
    };
    PARENT.with(|p| {
        *p.borrow_mut() = Some(Parent {
            object: object.clone(),
            outbox,
            id,
        })
    });

    crate::install(&mut ctx);
    crate::set_script_args(&mut ctx, &[path.to_string_lossy().into_owned()]);
    ctx.set_module_loader(Box::new(crate::FileLoader::new(dir.clone())));

    let name = path.to_string_lossy().into_owned();
    let source = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("worker: cannot read {name}: {e}");
            return;
        }
    };
    let mut loader = crate::FileLoader::new(dir);
    let result = ctx
        .compile_module(&name, &source)
        .and_then(|m| ctx.load_module_deps(&m, &mut loader))
        .and_then(|m| {
            ctx.link_module(&m)?;
            ctx.evaluate_module(&m)
        })
        .and_then(|_| ctx.run_jobs());
    if let Err(e) = result {
        eprintln!("worker: {}", ctx.format_exception(&e));
        return;
    }

    child_loop(&mut ctx, &object, &inbox, &running);
    // A worker may itself have created workers.
    shutdown(&mut ctx);
}

/// Deliver messages to the worker's own handler until it is asked to stop.
fn child_loop(
    ctx: &mut Context,
    object: &Gc<JsObject>,
    inbox: &Arc<Mailbox>,
    running: &Arc<AtomicBool>,
) {
    while running.load(Ordering::SeqCst) {
        let Some(message) = inbox.take() else {
            // Timers belong to the worker too, and one of them may be what
            // eventually posts a message back.
            let _ = crate::os::run_due_timers(ctx);
            inbox.wait(Duration::from_millis(20));
            continue;
        };
        let handler = handler_of(ctx, object);
        if handler.is_undefined() {
            continue;
        }
        let event = match event_for(ctx, &message) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("worker: {}", ctx.format_exception(&e));
                continue;
            }
        };
        if let Err(e) = ctx
            .call(handler, Value::Object(object.clone()), &[event])
            .and_then(|_| ctx.run_jobs())
        {
            eprintln!("worker: {}", ctx.format_exception(&e));
        }
    }
}
