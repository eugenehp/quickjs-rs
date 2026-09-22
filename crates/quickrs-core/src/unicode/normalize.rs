//! Unicode normalisation (UAX #15): NFC, NFD, NFKC and NFKD.
//!
//! The tables live next door in [`super::normalize_tables`]; everything
//! algorithmic -- Hangul, canonical ordering, canonical composition -- is here.

use super::normalize_tables::{COMBINING_CLASS, COMPOSE, DECOMP, DECOMP_DATA};
use crate::sys::prelude::*;

/// Which of the four forms is being produced.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Form {
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
}

impl Form {
    pub fn parse(name: &str) -> Option<Form> {
        match name {
            "NFC" => Some(Form::Nfc),
            "NFD" => Some(Form::Nfd),
            "NFKC" => Some(Form::Nfkc),
            "NFKD" => Some(Form::Nfkd),
            _ => None,
        }
    }

    /// Whether compatibility mappings are applied as well as canonical ones.
    fn compatibility(self) -> bool {
        matches!(self, Form::Nfkc | Form::Nfkd)
    }

    /// Whether the decomposed text is composed again afterwards.
    fn composes(self) -> bool {
        matches!(self, Form::Nfc | Form::Nfkc)
    }
}

// Hangul, whose decomposition is arithmetic rather than tabular.
const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

/// The canonical combining class of a code point; 0 for a starter.
pub fn combining_class(cp: u32) -> u8 {
    // Below the first combining mark, which is the overwhelming majority of
    // text, there is nothing to look up.
    if cp < 0x0300 {
        return 0;
    }
    match COMBINING_CLASS.binary_search_by(|&(start, end, _)| {
        if cp < start {
            core::cmp::Ordering::Greater
        } else if cp > end {
            core::cmp::Ordering::Less
        } else {
            core::cmp::Ordering::Equal
        }
    }) {
        Ok(i) => COMBINING_CLASS[i].2,
        Err(_) => 0,
    }
}

/// The one-step decomposition of a code point, if it has one in this form.
fn decomposition(cp: u32, compatibility: bool) -> Option<&'static [u32]> {
    let i = DECOMP.binary_search_by_key(&cp, |&(c, _, _, _)| c).ok()?;
    let (_, start, len, compat) = DECOMP[i];
    if compat && !compatibility {
        return None;
    }
    let start = start as usize;
    Some(&DECOMP_DATA[start..start + len as usize])
}

/// Append the full decomposition of `cp` to `out`.
fn decompose_into(cp: u32, compatibility: bool, out: &mut Vec<u32>) {
    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let index = cp - S_BASE;
        out.push(L_BASE + index / N_COUNT);
        out.push(V_BASE + (index % N_COUNT) / T_COUNT);
        let t = index % T_COUNT;
        if t != 0 {
            out.push(T_BASE + t);
        }
        return;
    }
    match decomposition(cp, compatibility) {
        // A mapping is only one step, so each part is expanded in turn.
        Some(parts) => {
            for part in parts {
                decompose_into(*part, compatibility, out);
            }
        }
        None => out.push(cp),
    }
}

/// Put combining marks into canonical order: a stable sort by combining class
/// within each run of non-starters.
fn reorder(cps: &mut [u32]) {
    // The runs are short, so the textbook bubble sort is both the clearest and
    // the fastest thing here.
    let mut i = 1;
    while i < cps.len() {
        let class = combining_class(cps[i]);
        if class != 0 {
            let mut j = i;
            while j > 0 {
                let previous = combining_class(cps[j - 1]);
                if previous == 0 || previous <= class {
                    break;
                }
                cps.swap(j - 1, j);
                j -= 1;
            }
        }
        i += 1;
    }
}

/// The composition of a starter and a following character, if there is one.
fn compose_pair(a: u32, b: u32) -> Option<u32> {
    // Hangul again, arithmetically.
    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        let l = a - L_BASE;
        let v = b - V_BASE;
        return Some(S_BASE + (l * V_COUNT + v) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&a)
        && (a - S_BASE) % T_COUNT == 0
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&b)
    {
        return Some(a + (b - T_BASE));
    }
    COMPOSE
        .binary_search_by_key(&(a, b), |&(x, y, _)| (x, y))
        .ok()
        .map(|i| COMPOSE[i].2)
}

/// The canonical composition algorithm, run over already-ordered code points.
fn compose(cps: Vec<u32>) -> Vec<u32> {
    if cps.is_empty() {
        return cps;
    }
    let mut out: Vec<u32> = Vec::with_capacity(cps.len());
    out.push(cps[0]);
    // Where the last starter sits in `out`, and the highest combining class
    // seen since it, which is what blocks a later character from composing.
    let mut starter = if combining_class(cps[0]) == 0 {
        Some(0usize)
    } else {
        None
    };
    let mut last_class = combining_class(cps[0]);
    for &cp in &cps[1..] {
        let class = combining_class(cp);
        let blocked = match starter {
            // A character is blocked when something of an equal or higher
            // class stands between it and the starter.
            Some(_) => last_class != 0 && last_class >= class,
            None => true,
        };
        if !blocked {
            if let Some(index) = starter {
                if let Some(composed) = compose_pair(out[index], cp) {
                    out[index] = composed;
                    // The class of the starter is unchanged, and `last_class`
                    // stays as it was: the blocked character never arrived.
                    continue;
                }
            }
        }
        if class == 0 {
            starter = Some(out.len());
        }
        last_class = class;
        out.push(cp);
    }
    out
}

/// Normalise a sequence of code points.
pub fn normalize(cps: &[u32], form: Form) -> Vec<u32> {
    let mut decomposed = Vec::with_capacity(cps.len());
    for cp in cps {
        decompose_into(*cp, form.compatibility(), &mut decomposed);
    }
    reorder(&mut decomposed);
    if form.composes() {
        compose(decomposed)
    } else {
        decomposed
    }
}

/// Whether a string of code points is certainly already in `form`.
///
/// Nothing below the first code point with a decomposition of that kind can
/// change, and that covers most text, which is worth not allocating for. The
/// first canonical decomposition is U+00C0; the first compatibility one is
/// U+00A0, the no-break space.
pub fn is_trivially_normalized(cps: &[u32], form: Form) -> bool {
    let limit = if form.compatibility() { 0x00A0 } else { 0x00C0 };
    cps.iter().all(|cp| *cp < limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(cps: &[u32], form: Form) -> Vec<u32> {
        normalize(cps, form)
    }

    #[test]
    fn canonical_composition_and_decomposition() {
        // A with ring above.
        assert_eq!(run(&[0x0041, 0x030A], Form::Nfc), vec![0x00C5]);
        assert_eq!(run(&[0x00C5], Form::Nfd), vec![0x0041, 0x030A]);
        // The angstrom sign is a singleton: it composes to the letter.
        assert_eq!(run(&[0x212B], Form::Nfc), vec![0x00C5]);
    }

    #[test]
    fn marks_are_put_in_canonical_order() {
        // Dot below (class 220) sorts before acute (class 230).
        assert_eq!(
            run(&[0x0061, 0x0301, 0x0323], Form::Nfd),
            vec![0x0061, 0x0323, 0x0301]
        );
        assert_eq!(
            run(&[0x0061, 0x0301, 0x0323], Form::Nfc),
            vec![0x1EA1, 0x0301]
        );
    }

    #[test]
    fn hangul_is_arithmetic() {
        assert_eq!(run(&[0xAC00], Form::Nfd), vec![0x1100, 0x1161]);
        assert_eq!(run(&[0x1100, 0x1161], Form::Nfc), vec![0xAC00]);
        assert_eq!(run(&[0xD4DB], Form::Nfd), vec![0x1111, 0x1171, 0x11B6]);
        assert_eq!(run(&[0x1111, 0x1171, 0x11B6], Form::Nfc), vec![0xD4DB]);
    }

    #[test]
    fn compatibility_forms_differ_from_canonical() {
        // The fi ligature is only a compatibility decomposition.
        assert_eq!(run(&[0xFB01], Form::Nfc), vec![0xFB01]);
        assert_eq!(run(&[0xFB01], Form::Nfkc), vec![0x0066, 0x0069]);
        // A no-break space folds to a space under compatibility only.
        assert_eq!(run(&[0x00A0], Form::Nfc), vec![0x00A0]);
        assert_eq!(run(&[0x00A0], Form::Nfkd), vec![0x0020]);
    }

    #[test]
    fn composition_exclusions_are_honoured() {
        // Devanagari qa decomposes but must not compose back.
        assert_eq!(run(&[0x0958], Form::Nfd), vec![0x0915, 0x093C]);
        assert_eq!(run(&[0x0958], Form::Nfc), vec![0x0915, 0x093C]);
    }

    #[test]
    fn blocked_characters_do_not_compose() {
        // The dot below blocks the ring above from reaching the A.
        assert_eq!(
            run(&[0x0041, 0x0323, 0x030A], Form::Nfc),
            vec![0x1EA0, 0x030A]
        );
    }
}
