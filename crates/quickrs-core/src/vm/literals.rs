//! Short, pure construction sequences. Store strings only, never receiver
//! identities or property resolutions, across callbacks or VM invocations.
use super::*;
use crate::string::JsStr;

// Fixed upper bound per context, allocated in pages as needed.
type NamePage = [Option<(JsStr, i32, bool, JsStr)>; 64];
pub(crate) type IndexedNames = [Option<Box<NamePage>>; 8];

impl Context {
    pub(super) fn indexed_name(&mut self, f: &Frame, prefix: &JsStr) -> Option<(JsStr, usize)> {
        use Instr::*;
        let (source, cost) = match &f.func.code[f.pc..] {
            [source, Add, ..] => (source, 2),
            [source, ToJsString, Add, ..] => (source, 3),
            _ => return None,
        };
        if prefix.len() > 32 {
            return None;
        }
        let index = match source {
            GetLocal(i) | GetLocalChecked(i) => match f.locals.get(*i as usize)? {
                Value::Int(v) => *v,
                _ => return None,
            },
            GetBox(i) | GetBoxChecked(i) => {
                match f.boxes.get(*i as usize)?.try_borrow().ok()?.value {
                    Value::Int(v) => v,
                    _ => return None,
                }
            }
            _ => return None,
        };
        if !self.tick_precharged(cost as u64) {
            return None;
        }
        Some((self.decimal_name(prefix, index), cost))
    }

    /// Cache only immutable, short names. The actual property lookup,
    /// including any getters, still runs against the current object.
    pub(crate) fn decimal_name(&mut self, prefix: &JsStr, index: i32) -> JsStr {
        self.join_integer(prefix, index, true)
    }

    pub(crate) fn join_integer(&mut self, prefix: &JsStr, index: i32, suffix: bool) -> JsStr {
        debug_assert!(prefix.len() <= 32);
        // Sequential IDs with no likely reuse bypass the cache.
        if !(-128..384).contains(&index)
            || matches!(prefix.repr(), crate::string::Repr::Slice { .. })
        {
            count_event!("decimal_suffix");
            return JsString::concat_integer(prefix, index, suffix).unwrap();
        }
        let pages = self
            .indexed_names
            .get_or_insert_with(|| Box::new(core::array::from_fn(|_| None)));
        let slot = (prefix.hash().wrapping_mul(0x9e3779b9).rotate_right(11)
            ^ index as u32
            ^ ((suffix as u32) << 8)) as usize
            & 511;
        let page = pages[slot / 64].get_or_insert_with(|| Box::new(core::array::from_fn(|_| None)));
        let entry = &mut page[slot % 64];
        if let Some((s, i, dir, key)) = entry {
            // Producers and consumers in different functions often have
            // equal constants from distinct pools. Compare UTF-16 contents.
            if *i == index && suffix == *dir && s.equals(prefix) {
                count_event!("indexed_name_hit");
                return key.clone();
            }
        }
        let key = JsString::concat_integer(prefix, index, suffix).unwrap();
        *entry = Some((prefix.clone(), index, suffix, key.clone()));
        count_event!("indexed_name_miss");
        key
    }

    // Collect linear prefixes only. Continue with the original bytecode
    // before the first hole, computed expression or custom iterator.
    pub(super) fn dense_literal(&mut self, f: &Frame) -> Option<(usize, Vec<Value>)> {
        use Instr::*;
        let mut values = Vec::new();
        let mut skip = 0;
        while let [source, op @ (ArrayPush | ArraySpread), ..] = &f.func.code[f.pc + skip..] {
            if skip >= 64 || values.len() >= 64 {
                break;
            }
            let item = match source {
                Int(n) => Value::Int(*n),
                Const(i) => f.func.constants.get(*i as usize)?.clone(),
                GetLocal(i) | GetLocalChecked(i) => f.locals.get(*i as usize)?.clone(),
                _ => break,
            };
            if item.is_uninitialized() {
                break;
            }
            if matches!(op, ArrayPush) {
                values.push(item);
            } else {
                let obj = item.as_object()?.try_borrow().ok()?;
                let array = obj.array()?;
                if obj.class != ClassId::Array
                    || !array.dense
                    || array.elements.len() > 32
                    || !crate::builtins::array::standard_iteration(self, &obj)
                {
                    break;
                }
                values.extend_from_slice(&array.elements);
            }
            skip += 2;
        }
        if skip == 0 || !self.tick_precharged(skip as u64) {
            return None;
        }
        count_event!("dense_literal");
        Some((skip, values))
    }
}
