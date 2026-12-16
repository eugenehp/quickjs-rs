//! Synchronous yield* keeps the actual iterator and next method on the
//! operand stack. They are traced with the frame and dropped on unwinding.
use super::*;
use crate::generator::Resume;

impl Context {
    pub(super) fn start_delegation(&mut self, frame: &mut Frame) -> JsResult<Flow> {
        let source = frame.pop();
        let symbol = self
            .well_known
            .get(crate::names::WellKnownSymbol::Iterator)
            .clone();
        let method = self.get_property(&source, &PropKey::Sym(symbol))?;
        let iterator = self.call(method, source, &[])?;
        if !iterator.is_object() {
            return self.throw_type("iterator method must return an object");
        }
        let next = self.get_property(&iterator, &PropKey::Str(self.names.next.clone()))?;
        frame.push(iterator);
        frame.push(next);
        Ok(Flow::Next)
    }

    pub(super) fn delegate_step(&mut self, frame: &mut Frame) -> JsResult<Flow> {
        let how = frame.delegation.take().unwrap_or(Resume::Next);
        let sent = frame.pop();
        let next = frame.pop();
        let iterator = frame.pop();
        let method = match how {
            Resume::Next => next.clone(),
            Resume::Return => {
                let method =
                    self.get_property(&iterator, &PropKey::Str(self.names.r#return.clone()))?;
                if method.is_nullish() {
                    return Ok(Flow::Return(sent));
                }
                method
            }
            Resume::Throw => {
                let method =
                    self.get_property(&iterator, &PropKey::Str(self.names.throw.clone()))?;
                if method.is_nullish() {
                    // Close with zero arguments. A failure while closing takes
                    // precedence over the missing-throw protocol error.
                    let close =
                        self.get_property(&iterator, &PropKey::Str(self.names.r#return.clone()))?;
                    if !close.is_nullish() && !self.call(close, iterator, &[])?.is_object() {
                        return self.throw_type("iterator return must return an object");
                    }
                    return self.throw_type("the delegated iterator has no throw method");
                }
                method
            }
        };
        let result = self.call(method, iterator.clone(), &[sent])?;
        if !result.is_object() {
            return self.throw_type("iterator result must be an object");
        }
        let done = self.get_property(&result, &PropKey::Str(self.names.done.clone()))?;
        if !done.to_boolean() {
            // Do not touch value until done. In particular, the caller may
            // observe the result's identity, missing keys or an accessor.
            frame.push(iterator);
            frame.push(next);
            frame.delegation = Some(Resume::Next);
            frame.pc -= 1;
            return Ok(Flow::Yield(result));
        }
        let value = self.get_property(&result, &PropKey::Str(self.names.value.clone()))?;
        if how == Resume::Return {
            Ok(Flow::Return(value))
        } else {
            frame.push(value);
            Ok(Flow::Next)
        }
    }
}
