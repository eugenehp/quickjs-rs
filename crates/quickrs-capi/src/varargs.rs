//! C-variadic entry points.
//!
//! Upstream declares `JS_ThrowTypeError` and its siblings as `printf`-style
//! variadic functions. Stable Rust cannot *define* one, but it can define the
//! symbol in assembly and have that hand the arguments to a Rust function --
//! which is all a variadic prologue does anyway.
//!
//! What each trampoline has to do depends on how the platform passes variadic
//! arguments:
//!
//! * **AArch64 on Apple platforms** puts every variadic argument on the stack,
//!   so `sp` at entry already points at the first one and the trampoline is a
//!   register move and a tail call.
//! * **x86-64 System V** passes the first six integer arguments in registers
//!   and the rest on the stack, so the trampoline spills the registers that
//!   could hold variadic arguments into a save area and passes that along.
//!
//! Anywhere else the arguments after the format cannot be read, and the format
//! string is used as the message verbatim. Only the integer and pointer
//! conversions are supported, which is all upstream's own messages use:
//! `%s`, `%d`, `%u`, `%x` and friends.

use crate::conv::to_js;
use crate::state::ctx;
use crate::types::*;
use core::ffi::c_char;
#[cfg(feature = "libc")]
use core::ffi::{c_int, c_void};
use quickrs_core::context::ErrorKind;

// ---------------------------------------------------------------------------
// Reading the arguments
// ---------------------------------------------------------------------------

/// A cursor over the words a variadic call passed.
///
/// The register save area is read first, then the overflow area on the stack,
/// which is the order the two ABIs lay them out.
pub struct VaArgs {
    gp: *const u64,
    gp_left: usize,
    stack: *const u64,
}

impl VaArgs {
    /// # Safety
    ///
    /// `gp` must point to `gp_left` saved words and `stack` to the overflow
    /// area, both belonging to a call still on the stack.
    pub unsafe fn new(gp: *const u64, gp_left: usize, stack: *const u64) -> VaArgs {
        VaArgs { gp, gp_left, stack }
    }

    /// The next word, or zero once the caller's arguments run out.
    ///
    /// A format string that promises more arguments than were passed is the
    /// caller's mistake; answering zero keeps it from being a crash.
    fn next(&mut self) -> u64 {
        if self.gp_left > 0 {
            // SAFETY: the save area holds `gp_left` more words.
            let v = unsafe { *self.gp };
            self.gp = unsafe { self.gp.add(1) };
            self.gp_left -= 1;
            return v;
        }
        if self.stack.is_null() {
            return 0;
        }
        // SAFETY: the overflow area runs to the end of the caller's frame; a
        // format string asking past it is the caller's error, as it is in C.
        let v = unsafe { *self.stack };
        self.stack = unsafe { self.stack.add(1) };
        v
    }
}

/// Render `fmt` with the arguments `args` supplies.
///
/// Anything not recognised is copied through, so an unsupported conversion
/// shows up in the message rather than being silently dropped.
pub fn format(fmt: &str, args: &mut VaArgs) -> String {
    let mut out = String::with_capacity(fmt.len());
    let mut chars = fmt.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        // Flags, width and precision, which are consumed but only the zero
        // flag and the width change the result.
        let mut spec = String::from('%');
        let mut zero_pad = false;
        let mut width = 0usize;
        while let Some(&f) = chars.peek() {
            if !matches!(f, '-' | '+' | ' ' | '#' | '0') {
                break;
            }
            zero_pad |= f == '0';
            spec.push(f);
            chars.next();
        }
        while let Some(&d) = chars.peek() {
            let Some(v) = d.to_digit(10) else { break };
            width = width * 10 + v as usize;
            spec.push(d);
            chars.next();
        }
        if chars.peek() == Some(&'.') {
            spec.push('.');
            chars.next();
            while let Some(&d) = chars.peek() {
                if !d.is_ascii_digit() {
                    break;
                }
                spec.push(d);
                chars.next();
            }
        }
        // Length modifiers, which change nothing here: every argument arrives
        // as a word.
        while let Some(&m) = chars.peek() {
            if !matches!(m, 'h' | 'l' | 'j' | 'z' | 't' | 'L') {
                break;
            }
            spec.push(m);
            chars.next();
        }

        let Some(conv) = chars.next() else {
            out.push_str(&spec);
            break;
        };
        let rendered = match conv {
            '%' => {
                out.push('%');
                continue;
            }
            's' => {
                let p = args.next() as *const c_char;
                if p.is_null() {
                    "(null)".to_string()
                } else {
                    // SAFETY: the caller promised a NUL-terminated string, as
                    // `printf` requires.
                    unsafe { core::ffi::CStr::from_ptr(p) }
                        .to_string_lossy()
                        .into_owned()
                }
            }
            'd' | 'i' => (args.next() as i64).to_string(),
            'u' => args.next().to_string(),
            'x' => alloc::format!("{:x}", args.next()),
            'X' => alloc::format!("{:X}", args.next()),
            'o' => alloc::format!("{:o}", args.next()),
            'p' => alloc::format!("{:#x}", args.next()),
            'c' => char::from_u32(args.next() as u32)
                .map(String::from)
                .unwrap_or_default(),
            other => {
                // Unsupported: show what was asked for, and do not consume an
                // argument, which would put every later one out of step.
                spec.push(other);
                out.push_str(&spec);
                continue;
            }
        };
        if rendered.len() < width {
            let pad = if zero_pad { '0' } else { ' ' };
            for _ in rendered.len()..width {
                out.push(pad);
            }
        }
        out.push_str(&rendered);
    }
    out
}

extern crate alloc;

// ---------------------------------------------------------------------------
// The trampolines
// ---------------------------------------------------------------------------

/// Which error a trampoline asks for, and whether it throws it.
const THROW_BIT: u32 = 1 << 8;

/// Build the error the kind names, rendering the message from the arguments.
///
/// # Safety
///
/// `c` must be a live context, `fmt` a NUL-terminated string, and the cursor
/// must describe the call still on the stack.
unsafe fn build(c: *mut JSContext, fmt: *const c_char, mut args: VaArgs, kind: u32) -> JSValue {
    let state = unsafe { ctx(c) };
    let template = unsafe { crate::api_core::cstr(fmt) };
    let message = format(&template, &mut args);
    let plain = kind & 0xff == PLAIN;
    let value = if plain {
        state.core.make_plain_error(&message)
    } else {
        state.core.make_error(error_kind(kind & 0xff), &message)
    };
    if kind & THROW_BIT != 0 {
        state.throw(value)
    } else {
        to_js(value)
    }
}

/// The low byte of a trampoline's kind word, matching the order the
/// `error_trampoline!` calls below use.
const PLAIN: u32 = 0;
const TYPE: u32 = 1;
const RANGE: u32 = 2;
const REFERENCE: u32 = 3;
const SYNTAX: u32 = 4;

fn error_kind(kind: u32) -> ErrorKind {
    match kind {
        TYPE => ErrorKind::Type,
        RANGE => ErrorKind::Range,
        REFERENCE => ErrorKind::Reference,
        SYNTAX => ErrorKind::Syntax,
        // Anything else is the internal one, which is what `5` names.
        _ => ErrorKind::Internal,
    }
}

/// The Rust side of every error trampoline.
///
/// # Safety
///
/// Called only from the assembly above, which supplies the save area and the
/// overflow pointer for a call still on the stack.
#[no_mangle]
pub unsafe extern "C" fn qjs_capi_error_va(
    c: *mut JSContext,
    fmt: *const c_char,
    gp: *const u64,
    stack: *const u64,
    kind: u32,
) -> JSValue {
    // On a platform whose variadic arguments are all on the stack the save
    // area is empty, and `gp_left` says so.
    let gp_left = if gp.is_null() { 0 } else { VA_GP_WORDS };
    let args = unsafe { VaArgs::new(gp, gp_left, stack) };
    unsafe { build(c, fmt, args, kind) }
}

/// The Rust side of the `js_std_cmd` trampoline, where one is needed.
///
/// # Safety
///
/// As [`qjs_capi_error_va`].
#[cfg(feature = "libc")]
#[no_mangle]
pub unsafe extern "C" fn qjs_capi_std_cmd_va(cmd: c_int, stack: *const u64) -> usize {
    let mut args = unsafe { VaArgs::new(core::ptr::null(), 0, stack) };
    let arg = args.next() as *mut c_void;
    unsafe { crate::libc_compat::std_cmd(cmd, arg) }
}

/// Where a variadic integer argument arrives in the register a fixed one
/// would, `js_std_cmd` needs no trampoline at all.
#[cfg(all(
    feature = "libc",
    not(all(target_arch = "aarch64", target_vendor = "apple"))
))]
#[no_mangle]
pub unsafe extern "C" fn js_std_cmd(cmd: c_int, arg: *mut c_void) -> usize {
    unsafe { crate::libc_compat::std_cmd(cmd, arg) }
}

// --- AArch64 on Apple ------------------------------------------------------
//
// Every variadic argument is on the stack, so `sp` at entry is the overflow
// area and there is no save area at all.

#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
const VA_GP_WORDS: usize = 0;

#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
macro_rules! error_trampoline {
    ($sym:literal, $kind:expr) => {
        core::arch::global_asm!(
            concat!(".global _", $sym),
            concat!("_", $sym, ":"),
            // x0 = ctx and x1 = fmt are already in place.
            "  mov x2, #0", // no register save area
            "  mov x3, sp", // the variadic arguments
            concat!("  mov w4, #", stringify!($kind)),
            "  b _qjs_capi_error_va",
        );
    };
}

#[cfg(all(feature = "libc", target_arch = "aarch64", target_vendor = "apple"))]
core::arch::global_asm!(
    ".global _js_std_cmd",
    "_js_std_cmd:",
    "  mov x1, sp",
    "  b _qjs_capi_std_cmd_va",
);

// --- x86-64 System V -------------------------------------------------------
//
// The first six integer arguments are in registers. Two are named here, so a
// variadic one can be in rdx, rcx, r8 or r9; those are spilled into a save
// area and anything further is already on the stack.

#[cfg(all(target_arch = "x86_64", unix))]
const VA_GP_WORDS: usize = 4;

#[cfg(all(target_arch = "x86_64", unix))]
macro_rules! error_trampoline {
    ($sym:literal, $kind:expr) => {
        core::arch::global_asm!(
            concat!(".global ", $sym),
            concat!($sym, ":"),
            "  push r9",
            "  push r8",
            "  push rcx",
            "  push rdx",          // [rsp] = rdx, then rcx, r8, r9
            "  mov rdx, rsp",      // the save area
            "  lea rcx, [rsp+40]", // past the four pushes and the return address
            concat!("  mov r8d, ", stringify!($kind)),
            "  sub rsp, 8", // realign for the call
            "  call qjs_capi_error_va",
            "  add rsp, 40",
            "  ret",
        );
    };
}

// --- anywhere else ---------------------------------------------------------

#[cfg(not(any(
    all(target_arch = "aarch64", target_vendor = "apple"),
    all(target_arch = "x86_64", unix)
)))]
const VA_GP_WORDS: usize = 0;

#[cfg(not(any(
    all(target_arch = "aarch64", target_vendor = "apple"),
    all(target_arch = "x86_64", unix)
)))]
macro_rules! error_trampoline {
    ($sym:literal, $kind:expr) => {
        // No trampoline: the symbol is an ordinary function whose message is
        // the format string as given.
        paste_fallback!($sym, $kind);
    };
}

/// Define a plain, non-variadic error constructor.
#[cfg(not(any(
    all(target_arch = "aarch64", target_vendor = "apple"),
    all(target_arch = "x86_64", unix)
)))]
macro_rules! paste_fallback {
    ($sym:literal, $kind:expr) => {
        const _: () = {
            #[export_name = $sym]
            unsafe extern "C" fn f(c: *mut JSContext, fmt: *const c_char) -> JSValue {
                let args = unsafe { VaArgs::new(core::ptr::null(), 0, core::ptr::null()) };
                unsafe { build(c, fmt, args, $kind) }
            }
        };
    };
}

error_trampoline!("JS_ThrowPlainError", 0x100);
error_trampoline!("JS_ThrowTypeError", 0x101);
error_trampoline!("JS_ThrowRangeError", 0x102);
error_trampoline!("JS_ThrowReferenceError", 0x103);
error_trampoline!("JS_ThrowSyntaxError", 0x104);
error_trampoline!("JS_ThrowInternalError", 0x105);
error_trampoline!("JS_NewPlainError", 0x000);
error_trampoline!("JS_NewTypeError", 0x001);
error_trampoline!("JS_NewRangeError", 0x002);
error_trampoline!("JS_NewReferenceError", 0x003);
error_trampoline!("JS_NewSyntaxError", 0x004);
error_trampoline!("JS_NewInternalError", 0x005);

/// Whether this build can read the arguments after a format string.
pub const SUPPORTED: bool = cfg!(any(
    all(target_arch = "aarch64", target_vendor = "apple"),
    all(target_arch = "x86_64", unix)
));
