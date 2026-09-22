//! Symbols.
//!
//! A symbol's identity is its allocation, so equality is pointer equality.
//! Symbols reference only a description string and therefore cannot take part
//! in a reference cycle; plain reference counting suffices.

use crate::names::WellKnownSymbol;
use crate::string::JsStr;
use crate::sys::prelude::*;
use crate::sys::{Ptr, SlotBool};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SymbolKind {
    /// Created by `Symbol()` or `Symbol.for()`.
    Normal,
    /// One of the `Symbol.*` well-known symbols.
    WellKnown(WellKnownSymbol),
    /// Backs a `#private` class member. Never observable from script.
    Private,
}

pub struct SymbolData {
    /// `undefined` description is distinct from the empty string, so this is an
    /// `Option` rather than an empty `JsStr`.
    pub description: Option<JsStr>,
    pub kind: SymbolKind,
    /// Set for symbols in the `Symbol.for` registry, whose `keyFor` is their
    /// description.
    pub registered: SlotBool,
}

/// Shared symbol handle; identity is the allocation.
pub type Symbol = Ptr<SymbolData>;

pub fn new_symbol(description: Option<JsStr>) -> Symbol {
    Ptr::new(SymbolData {
        description,
        kind: SymbolKind::Normal,
        registered: SlotBool::new(false),
    })
}

pub fn new_well_known(which: WellKnownSymbol, description: JsStr) -> Symbol {
    Ptr::new(SymbolData {
        description: Some(description),
        kind: SymbolKind::WellKnown(which),
        registered: SlotBool::new(false),
    })
}

pub fn new_private(description: Option<JsStr>) -> Symbol {
    Ptr::new(SymbolData {
        description,
        kind: SymbolKind::Private,
        registered: SlotBool::new(false),
    })
}

#[inline]
pub fn same_symbol(a: &Symbol, b: &Symbol) -> bool {
    Ptr::ptr_eq(a, b)
}

/// The full set of `Symbol.*` values, created once per runtime.
pub struct WellKnown {
    symbols: Vec<Symbol>,
}

impl WellKnown {
    pub fn new(intern: &mut dyn FnMut(&str) -> JsStr) -> WellKnown {
        let symbols = WellKnownSymbol::all()
            .iter()
            .map(|&w| new_well_known(w, intern(w.description())))
            .collect();
        WellKnown { symbols }
    }

    #[inline]
    pub fn get(&self, which: WellKnownSymbol) -> &Symbol {
        &self.symbols[which as usize]
    }

    pub fn iter(&self) -> impl Iterator<Item = (WellKnownSymbol, &Symbol)> {
        WellKnownSymbol::all()
            .iter()
            .copied()
            .zip(self.symbols.iter())
    }
}
