//! `CallSite` objects, the structured form of a stack frame.
//!
//! A script that sets `Error.prepareStackTrace` gets these instead of a
//! rendered string, matching the V8 extension upstream implements.

use crate::context::Context;
use crate::gc::{Trace, Tracer};
use crate::names::WellKnownSymbol;
use crate::object::{ClassId, JsObject, ObjectData, PropFlags, Property};
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

/// One frame's worth of information, as a `CallSite` exposes it.
pub struct CallSiteData {
    /// The file the frame's code came from, or null for a native frame.
    pub filename: Value,
    pub func: Value,
    /// The function's name, or null when it has none.
    pub func_name: Value,
    pub native: bool,
    pub constructor: bool,
    /// Negative for a frame with no source position, which reads back as null.
    pub line: i32,
    pub column: i32,
}

impl Trace for CallSiteData {
    fn trace(&self, tracer: &mut dyn Tracer) {
        self.filename.trace(tracer);
        self.func.trace(tracer);
        self.func_name.trace(tracer);
    }

    fn clear(&mut self) {
        self.filename = Value::Undefined;
        self.func = Value::Undefined;
        self.func_name = Value::Undefined;
    }
}

/// Which field a getter reads, passed as the function's magic.
const FILENAME: i32 = 0;
const FUNCTION: i32 = 1;
const FUNC_NAME: i32 = 2;
const LINE: i32 = 3;
const COLUMN: i32 = 4;
const IS_NATIVE: i32 = 5;
const IS_CONSTRUCTOR: i32 = 6;

pub fn install(ctx: &mut Context) {
    let proto = ctx.new_object();
    for (name, magic) in [
        ("getFileName", FILENAME),
        ("getFunction", FUNCTION),
        ("getFunctionName", FUNC_NAME),
        ("getLineNumber", LINE),
        ("getColumnNumber", COLUMN),
        ("isNative", IS_NATIVE),
        ("isConstructor", IS_CONSTRUCTOR),
    ] {
        ctx.define_method(&proto, name, get_field, 0, magic);
    }
    let tag = ctx.well_known.get(WellKnownSymbol::ToStringTag).clone();
    let name = Value::Str(ctx.names.CallSite.clone());
    ctx.define_own(
        &proto,
        PropKey::Sym(tag),
        Property::data(name, PropFlags::CONFIGURABLE),
    );
    // `CallSite` is not exposed globally; only a stack trace hands one out.
    ctx.intrinsics.callsite_prototype = Some(proto);
}

/// Build the object a `prepareStackTrace` hook receives.
pub fn new_callsite(ctx: &mut Context, data: CallSiteData) -> Value {
    let proto = ctx.intrinsics.callsite_prototype.clone();
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::CallSite,
        proto,
        ObjectData::CallSite(Box::new(data)),
    ));
    Value::Object(obj)
}

fn get_field(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let obj = match this {
        Value::Object(o) => o.clone(),
        _ => return ctx.throw_type("not a CallSite"),
    };
    let borrowed = obj.borrow();
    let data = match &borrowed.data {
        ObjectData::CallSite(d) => d,
        _ => {
            drop(borrowed);
            return ctx.throw_type("not a CallSite");
        }
    };
    let value = match magic {
        FILENAME => data.filename.clone(),
        FUNCTION => data.func.clone(),
        FUNC_NAME => data.func_name.clone(),
        // A frame without a position reads back as null, as it does in V8.
        LINE if data.line < 0 => Value::Null,
        LINE => Value::Int(data.line),
        COLUMN if data.column < 0 => Value::Null,
        COLUMN => Value::Int(data.column),
        IS_NATIVE => Value::Bool(data.native),
        _ => Value::Bool(data.constructor),
    };
    Ok(value)
}

/// The array of `CallSite`s for the frames recorded in `frames`.
pub fn callsite_array(ctx: &mut Context, frames: Vec<CallSiteData>) -> Value {
    let values: Vec<Value> = frames.into_iter().map(|d| new_callsite(ctx, d)).collect();
    let arr = ctx.new_array_from(values);
    Value::Object(arr)
}
