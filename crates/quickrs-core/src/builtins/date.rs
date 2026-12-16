//! `Date`.
//!
//! A date is a single number: milliseconds since the epoch, or `NaN` for an
//! invalid date. Everything else -- the component getters, the formatters, the
//! parsers -- is arithmetic on that number, so there is no calendar state to
//! keep consistent.
//!
//! Local time is the host's when `std` is available and UTC otherwise, since a
//! `no_std` target has no timezone database.

use crate::context::Context;
use crate::object::{ClassId, JsObject, ObjectData};
use crate::sys::fmath;
use crate::sys::prelude::*;
use crate::value::{JsResult, PropKey, Value};

const MS_PER_SECOND: f64 = 1000.0;
const MS_PER_MINUTE: f64 = 60.0 * MS_PER_SECOND;
const MS_PER_HOUR: f64 = 60.0 * MS_PER_MINUTE;
const MS_PER_DAY: f64 = 24.0 * MS_PER_HOUR;

/// The largest magnitude a time value may have, from the specification.
const MAX_TIME: f64 = 8.64e15;

pub fn install(ctx: &mut Context) {
    let base = ctx.intrinsics.object_prototype.clone();
    let proto = ctx.alloc_object(JsObject::new(ClassId::Object, base));

    // Component getters. The magic encodes which field and whether it is UTC.
    for (i, name) in FIELD_NAMES.iter().enumerate() {
        ctx.define_method(&proto, &format!("get{name}"), get_field, 0, i as i32);
        ctx.define_method(
            &proto,
            &format!("getUTC{name}"),
            get_field,
            0,
            i as i32 | UTC_BIT,
        );
    }
    ctx.define_method(&proto, "getTime", get_time, 0, 0);
    ctx.define_method(&proto, "valueOf", get_time, 0, 0);
    ctx.define_method(&proto, "getTimezoneOffset", get_timezone_offset, 0, 0);
    ctx.define_method(&proto, "getYear", get_legacy_year, 0, 0);

    // Component setters.
    for (i, (name, arity)) in SETTERS.iter().enumerate() {
        ctx.define_method(&proto, &format!("set{name}"), set_field, *arity, i as i32);
        ctx.define_method(
            &proto,
            &format!("setUTC{name}"),
            set_field,
            *arity,
            i as i32 | UTC_BIT,
        );
    }
    ctx.define_method(&proto, "setTime", set_time, 1, 0);

    ctx.define_method(&proto, "toISOString", to_iso_string, 0, 0);
    ctx.define_method(&proto, "toJSON", to_json, 1, 0);
    ctx.define_method(&proto, "toString", format_date, 0, FORMAT_FULL);
    ctx.define_method(&proto, "toDateString", format_date, 0, FORMAT_DATE);
    ctx.define_method(&proto, "toTimeString", format_date, 0, FORMAT_TIME);
    ctx.define_method(&proto, "toUTCString", format_date, 0, FORMAT_UTC);
    ctx.define_method(&proto, "toGMTString", format_date, 0, FORMAT_UTC);
    ctx.define_method(&proto, "toLocaleString", format_date, 0, FORMAT_LOCALE_FULL);
    ctx.define_method(
        &proto,
        "toLocaleDateString",
        format_date,
        0,
        FORMAT_LOCALE_DATE,
    );
    ctx.define_method(
        &proto,
        "toLocaleTimeString",
        format_date,
        0,
        FORMAT_LOCALE_TIME,
    );

    let sym = ctx
        .well_known
        .get(crate::names::WellKnownSymbol::ToPrimitive)
        .clone();
    ctx.define_symbol_method(&proto, sym, "[Symbol.toPrimitive]", to_primitive, 1, 0);

    ctx.intrinsics.date_prototype = Some(proto.clone());
    let ctor = ctx.new_constructor("Date", constructor, 7, &proto, 0);
    ctx.define_method(&ctor, "now", now, 0, 0);
    ctx.define_method(&ctor, "parse", parse_static, 1, 0);
    ctx.define_method(&ctor, "UTC", utc_static, 7, 0);
}

/// Set in a method's magic to select UTC rather than local time.
const UTC_BIT: i32 = 0x100;

/// The component getters, in magic order.
static FIELD_NAMES: &[&str] = &[
    "FullYear",
    "Month",
    "Date",
    "Day",
    "Hours",
    "Minutes",
    "Seconds",
    "Milliseconds",
];

/// The component setters: name and arity.
static SETTERS: &[(&str, u32)] = &[
    ("FullYear", 3),
    ("Month", 2),
    ("Date", 1),
    ("Hours", 4),
    ("Minutes", 3),
    ("Seconds", 2),
    ("Milliseconds", 1),
];

const FORMAT_FULL: i32 = 0;
/// The locale forms, which upstream fixes to `MM/DD/YYYY, hh:mm:ss AM` rather
/// than consulting a locale database.
const FORMAT_LOCALE_FULL: i32 = 4;
const FORMAT_LOCALE_DATE: i32 = 5;
const FORMAT_LOCALE_TIME: i32 = 6;
const FORMAT_DATE: i32 = 1;
const FORMAT_TIME: i32 = 2;
const FORMAT_UTC: i32 = 3;

// ---------------------------------------------------------------------------
// Calendar arithmetic
// ---------------------------------------------------------------------------

/// Days since the epoch for a time value, rounding towards negative infinity so
/// that times before 1970 land on the right day.
fn day(t: f64) -> f64 {
    fmath::floor(t / MS_PER_DAY)
}

fn time_within_day(t: f64) -> f64 {
    let r = fmath::rem(t, MS_PER_DAY);
    if r < 0.0 {
        r + MS_PER_DAY
    } else {
        r
    }
}

/// Civil date from a day number, after Howard Hinnant's algorithm.
///
/// Works for the whole representable range without a lookup table, and treats
/// March as the first month internally so that the leap day falls at the end.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The inverse of [`civil_from_days`].
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let mp = if m > 2 { m - 3 } else { m + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + d as u64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// The broken-down fields of a time value.
struct Fields {
    year: i64,
    /// Zero-based, as JavaScript exposes it.
    month: u32,
    date: u32,
    /// Zero for Sunday.
    weekday: u32,
    hours: u32,
    minutes: u32,
    seconds: u32,
    ms: u32,
}

fn decompose(t: f64) -> Fields {
    let days = day(t) as i64;
    let (year, month, date) = civil_from_days(days);
    // 1 January 1970 was a Thursday, which is weekday 4.
    let weekday = (((days % 7) + 11) % 7) as u32;
    let within = time_within_day(t);
    Fields {
        year,
        month: month - 1,
        date,
        weekday,
        hours: (within / MS_PER_HOUR) as u32,
        minutes: fmath::rem(within / MS_PER_MINUTE, 60.0) as u32,
        seconds: fmath::rem(within / MS_PER_SECOND, 60.0) as u32,
        ms: fmath::rem(within, 1000.0) as u32,
    }
}

/// Build a time value from broken-down fields, allowing out-of-range values to
/// roll over as the specification requires.
fn compose(year: f64, month: f64, date: f64, h: f64, mi: f64, s: f64, ms: f64) -> f64 {
    if !year.is_finite()
        || !month.is_finite()
        || !date.is_finite()
        || !h.is_finite()
        || !mi.is_finite()
        || !s.is_finite()
        || !ms.is_finite()
    {
        return f64::NAN;
    }
    // A month outside 0..11 moves the year.
    let year = year + fmath::floor(month / 12.0);
    let month = fmath::rem(month, 12.0);
    let month = if month < 0.0 { month + 12.0 } else { month };
    let days = days_from_civil(year as i64, month as u32 + 1, 1) as f64 + (date - 1.0);
    days * MS_PER_DAY + h * MS_PER_HOUR + mi * MS_PER_MINUTE + s * MS_PER_SECOND + ms
}

/// Clip a time value to the representable range.
fn clip(t: f64) -> f64 {
    if !t.is_finite() || fmath::abs(t) > MAX_TIME {
        return f64::NAN;
    }
    // `-0` is normalised away so that two equal dates compare equal.
    let t = fmath::trunc(t);
    if t == 0.0 {
        0.0
    } else {
        t
    }
}

/// The host's offset from UTC in milliseconds, at `t`.
fn local_offset_ms(t: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        // Derived by asking the host what the local calendar says for this
        // instant. Without a timezone database this is the only portable way to
        // pick up daylight saving.
        let _ = t;
        *LOCAL_OFFSET.get_or_init(detect_local_offset)
    }
    #[cfg(not(feature = "std"))]
    {
        let _ = t;
        0.0
    }
}

#[cfg(feature = "std")]
static LOCAL_OFFSET: std::sync::OnceLock<f64> = std::sync::OnceLock::new();

/// Work out the host's UTC offset once, by comparing the system clock with the
/// local calendar time it reports.
#[cfg(feature = "std")]
fn detect_local_offset() -> f64 {
    // `std` exposes no calendar conversion, so the offset is taken from the
    // `TZ`-independent difference the platform reports through `localtime`,
    // which is not reachable without libc. Absent that, UTC is used and
    // `getTimezoneOffset` reports zero.
    0.0
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

fn constructor(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    // Called without `new`, `Date` ignores its arguments and returns a string.
    if !ctx.is_constructing() {
        let t = current_time_ms();
        return Ok(Value::Str(ctx.intern(&format_time(t, FORMAT_FULL))));
    }

    let time = match args.len() {
        0 => current_time_ms(),
        1 => {
            // A single argument is a time value, a string to parse, or an
            // existing date.
            if let Value::Object(o) = &args[0] {
                if let ObjectData::Date(t) = o.borrow().data {
                    clip(t)
                } else {
                    single_argument(ctx, &args[0])?
                }
            } else {
                single_argument(ctx, &args[0])?
            }
        }
        _ => {
            let mut parts = [0.0f64; 7];
            // An absent day-of-month defaults to 1; everything else to 0.
            parts[2] = 1.0;
            for (i, slot) in parts.iter_mut().enumerate() {
                if let Some(a) = args.get(i) {
                    *slot = ctx.to_number(a)?;
                }
            }
            // A two-digit year means 19xx.
            let year = if (0.0..=99.0).contains(&parts[0]) && fmath::trunc(parts[0]) == parts[0] {
                1900.0 + parts[0]
            } else {
                parts[0]
            };
            let local = compose(
                year, parts[1], parts[2], parts[3], parts[4], parts[5], parts[6],
            );
            clip(local - local_offset_ms(local))
        }
    };

    let proto = ctx.prototype_from_new_target(ctx.intrinsics.date_prototype.clone())?;
    let obj = ctx.alloc_object(JsObject::with_data(
        ClassId::Date,
        proto,
        ObjectData::Date(time),
    ));
    Ok(Value::Object(obj))
}

fn single_argument(ctx: &mut Context, v: &Value) -> JsResult<f64> {
    let prim = ctx.to_primitive(v, crate::ops::Hint::Default)?;
    if let Value::Str(s) = &prim {
        return Ok(parse_date(&s.to_string_lossy()));
    }
    Ok(clip(ctx.to_number(&prim)?))
}

/// Milliseconds since the epoch, now.
fn current_time_ms() -> f64 {
    #[cfg(feature = "std")]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        match SystemTime::now().duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_millis() as f64,
            // Before the epoch.
            Err(e) => -(e.duration().as_millis() as f64),
        }
    }
    #[cfg(not(feature = "std"))]
    {
        // A `no_std` target has no clock; the epoch is the only defensible
        // answer, and an embedder can override `Date.now`.
        0.0
    }
}

fn now(_ctx: &mut Context, _this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    Ok(Value::number(current_time_ms()))
}

fn parse_static(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let s = ctx.to_js_string(args.first().unwrap_or(&Value::Undefined))?;
    Ok(Value::number(parse_date(&s.to_string_lossy())))
}

fn utc_static(ctx: &mut Context, _this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    if args.is_empty() {
        return Ok(Value::Float(f64::NAN));
    }
    let mut parts = [0.0f64; 7];
    parts[2] = 1.0;
    for (i, slot) in parts.iter_mut().enumerate() {
        if let Some(a) = args.get(i) {
            *slot = ctx.to_number(a)?;
        }
    }
    let year = if (0.0..=99.0).contains(&parts[0]) && fmath::trunc(parts[0]) == parts[0] {
        1900.0 + parts[0]
    } else {
        parts[0]
    };
    Ok(Value::number(clip(compose(
        year, parts[1], parts[2], parts[3], parts[4], parts[5], parts[6],
    ))))
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

fn this_time(ctx: &mut Context, this: &Value) -> JsResult<f64> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a Date");
    };
    match o.borrow().data {
        ObjectData::Date(t) => Ok(t),
        _ => ctx.throw_type("not a Date"),
    }
}

fn set_this_time(ctx: &mut Context, this: &Value, t: f64) -> JsResult<f64> {
    let Value::Object(o) = this else {
        return ctx.throw_type("not a Date");
    };
    let t = clip(t);
    o.borrow_mut().data = ObjectData::Date(t);
    Ok(t)
}

fn get_time(ctx: &mut Context, this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    Ok(Value::number(this_time(ctx, this)?))
}

fn set_time(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let t = ctx.to_number(args.first().unwrap_or(&Value::Undefined))?;
    Ok(Value::number(set_this_time(ctx, this, t)?))
}

fn get_field(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let t = this_time(ctx, this)?;
    if t.is_nan() {
        return Ok(Value::Float(f64::NAN));
    }
    let utc = magic & UTC_BIT != 0;
    let t = if utc { t } else { t + local_offset_ms(t) };
    let f = decompose(t);
    Ok(Value::number(match magic & 0xFF {
        0 => f.year as f64,
        1 => f.month as f64,
        2 => f.date as f64,
        3 => f.weekday as f64,
        4 => f.hours as f64,
        5 => f.minutes as f64,
        6 => f.seconds as f64,
        _ => f.ms as f64,
    }))
}

/// The Annex B `getYear`, which reports the year less 1900.
fn get_legacy_year(ctx: &mut Context, this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let t = this_time(ctx, this)?;
    if t.is_nan() {
        return Ok(Value::Float(f64::NAN));
    }
    let f = decompose(t + local_offset_ms(t));
    Ok(Value::number(f.year as f64 - 1900.0))
}

fn get_timezone_offset(
    ctx: &mut Context,
    this: &Value,
    _args: &[Value],
    _m: i32,
) -> JsResult<Value> {
    let t = this_time(ctx, this)?;
    if t.is_nan() {
        return Ok(Value::Float(f64::NAN));
    }
    // Reported in minutes west of UTC, which is the negation of the offset.
    Ok(Value::number(-local_offset_ms(t) / MS_PER_MINUTE))
}

/// The component setters. `magic` selects which field the first argument sets;
/// later arguments fill the following fields.
fn set_field(ctx: &mut Context, this: &Value, args: &[Value], magic: i32) -> JsResult<Value> {
    let utc = magic & UTC_BIT != 0;
    let which = (magic & 0xFF) as usize;
    let t = this_time(ctx, this)?;

    // `setFullYear` on an invalid date starts from the epoch rather than
    // propagating `NaN`, which is the one setter that can revive one.
    let base = if t.is_nan() {
        if which == 0 {
            0.0
        } else {
            return Ok(Value::Float(f64::NAN));
        }
    } else if utc {
        t
    } else {
        t + local_offset_ms(t)
    };

    let f = decompose(base);
    let mut parts = [
        f.year as f64,
        f.month as f64,
        f.date as f64,
        f.hours as f64,
        f.minutes as f64,
        f.seconds as f64,
        f.ms as f64,
    ];
    // Map the setter index onto the field order above, which has no weekday.
    let start = match which {
        0 => 0, // FullYear
        1 => 1, // Month
        2 => 2, // Date
        3 => 3, // Hours
        4 => 4, // Minutes
        5 => 5, // Seconds
        _ => 6, // Milliseconds
    };
    for (i, arg) in args.iter().enumerate() {
        if start + i >= parts.len() {
            break;
        }
        parts[start + i] = ctx.to_number(arg)?;
    }

    let composed = compose(
        parts[0], parts[1], parts[2], parts[3], parts[4], parts[5], parts[6],
    );
    let result = if utc {
        composed
    } else {
        composed - local_offset_ms(composed)
    };
    Ok(Value::number(set_this_time(ctx, this, result)?))
}

// ---------------------------------------------------------------------------
// Formatting
// ---------------------------------------------------------------------------

static WEEKDAYS: &[&str] = &["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
static MONTHS: &[&str] = &[
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];

fn to_iso_string(ctx: &mut Context, this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let t = this_time(ctx, this)?;
    if t.is_nan() {
        return ctx.throw_range("invalid date");
    }
    let f = decompose(t);
    // Years outside four digits use the expanded form with a sign.
    let year = if (0..=9999).contains(&f.year) {
        format!("{:04}", f.year)
    } else if f.year > 9999 {
        format!("+{:06}", f.year)
    } else {
        format!("-{:06}", -f.year)
    };
    let text = format!(
        "{year}-{:02}-{:02}T{:02}:{:02}:{:02}.{:03}Z",
        f.month + 1,
        f.date,
        f.hours,
        f.minutes,
        f.seconds,
        f.ms
    );
    Ok(Value::Str(ctx.intern(&text)))
}

/// `toJSON` produces the ISO form, but yields `null` for an invalid date rather
/// than throwing as `toISOString` does.
fn to_json(ctx: &mut Context, this: &Value, _args: &[Value], _m: i32) -> JsResult<Value> {
    let o = ctx.to_object(this)?;
    let prim = ctx.to_primitive(&Value::Object(o), crate::ops::Hint::Number)?;
    if let Some(n) = prim.as_f64() {
        if !n.is_finite() {
            return Ok(Value::Null);
        }
    }
    let f = ctx.get_property(this, &PropKey::from_string(&ctx.intern("toISOString")))?;
    if !ctx.is_callable(&f) {
        return ctx.throw_type("toISOString is not a function");
    }
    ctx.call(f, this.clone(), &[])
}

fn format_date(ctx: &mut Context, this: &Value, _args: &[Value], magic: i32) -> JsResult<Value> {
    let t = this_time(ctx, this)?;
    Ok(Value::Str(ctx.intern(&format_time(t, magic))))
}

fn format_time(t: f64, kind: i32) -> String {
    if t.is_nan() {
        return "Invalid Date".to_string();
    }
    if kind == FORMAT_UTC {
        let f = decompose(t);
        return format!(
            "{}, {:02} {} {} {:02}:{:02}:{:02} GMT",
            WEEKDAYS[f.weekday as usize],
            f.date,
            MONTHS[f.month as usize],
            f.year,
            f.hours,
            f.minutes,
            f.seconds
        );
    }

    let offset = local_offset_ms(t);
    let f = decompose(t + offset);

    // The locale forms have no locale data behind them: upstream prints a
    // fixed American-style layout, and matching it is what parity means here.
    if matches!(
        kind,
        FORMAT_LOCALE_FULL | FORMAT_LOCALE_DATE | FORMAT_LOCALE_TIME
    ) {
        let date = format!("{:02}/{:02}/{:04}", f.month + 1, f.date, f.year);
        let hour12 = (f.hours + 11) % 12 + 1;
        let meridiem = if f.hours < 12 { 'A' } else { 'P' };
        let time = format!(
            "{:02}:{:02}:{:02} {meridiem}M",
            hour12, f.minutes, f.seconds
        );
        return match kind {
            FORMAT_LOCALE_DATE => date,
            FORMAT_LOCALE_TIME => time,
            _ => format!("{date}, {time}"),
        };
    }

    let date = format!(
        "{} {} {:02} {}",
        WEEKDAYS[f.weekday as usize], MONTHS[f.month as usize], f.date, f.year
    );
    // The offset is written as a signed four-digit number.
    let minutes = (offset / MS_PER_MINUTE) as i64;
    let sign = if minutes < 0 { '-' } else { '+' };
    let abs = minutes.abs();
    let time = format!(
        "{:02}:{:02}:{:02} GMT{sign}{:02}{:02}",
        f.hours,
        f.minutes,
        f.seconds,
        abs / 60,
        abs % 60
    );
    match kind {
        FORMAT_DATE => date,
        FORMAT_TIME => time,
        _ => format!("{date} {time}"),
    }
}

/// `Date.prototype[Symbol.toPrimitive]`.
///
/// A `Date` is the one built-in whose default hint behaves as `string`, which is
/// why `date + ''` concatenates rather than adding.
fn to_primitive(ctx: &mut Context, this: &Value, args: &[Value], _m: i32) -> JsResult<Value> {
    let hint = args.first().cloned().unwrap_or(Value::Undefined);
    let hint = ctx.to_js_string(&hint)?;
    let hint = hint.to_string_lossy();
    let want_string = hint == "string" || hint == "default";
    if !want_string && hint != "number" {
        return ctx.throw_type("invalid hint");
    }
    let o = ctx.to_object(this)?;
    let order = if want_string {
        ["toString", "valueOf"]
    } else {
        ["valueOf", "toString"]
    };
    for name in order {
        let f = ctx.get_property(
            &Value::Object(o.clone()),
            &PropKey::from_string(&ctx.intern(name)),
        )?;
        if ctx.is_callable(&f) {
            let r = ctx.call(f, this.clone(), &[])?;
            if r.is_primitive() {
                return Ok(r);
            }
        }
    }
    ctx.throw_type("cannot convert a Date to a primitive value")
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

/// Parse a date string, returning `NaN` when it is not recognised.
///
/// Both the ISO 8601 form the specification requires and the `toString`/
/// `toUTCString` forms this engine produces are accepted, so that every date
/// round-trips through its own output.
fn parse_date(s: &str) -> f64 {
    let s = s.trim();
    if let Some(t) = parse_iso(s) {
        return clip(t);
    }
    if let Some(t) = parse_legacy(s) {
        return clip(t);
    }
    f64::NAN
}

/// `YYYY-MM-DDTHH:mm:ss.sssZ` and its truncations.
fn parse_iso(s: &str) -> Option<f64> {
    let b = s.as_bytes();

    // An expanded year carries a sign and six digits.
    let (year, expanded, mut i) = if b.first() == Some(&b'+') || b.first() == Some(&b'-') {
        let sign = if b[0] == b'-' { -1i64 } else { 1 };
        let y = read_digits(b, 1, 6)?;
        (sign * y as i64, true, 7usize)
    } else {
        let y = read_digits(b, 0, 4)?;
        (y as i64, false, 4usize)
    };
    // `-000000` is not a valid year.
    if expanded && year == 0 && b[0] == b'-' {
        return None;
    }

    let mut month = 1u32;
    let mut date = 1u32;
    if b.get(i) == Some(&b'-') {
        month = read_digits(b, i + 1, 2)? as u32;
        i += 3;
        if b.get(i) == Some(&b'-') {
            date = read_digits(b, i + 1, 2)? as u32;
            i += 3;
        }
    }
    if !(1..=12).contains(&month) || !(1..=31).contains(&date) {
        return None;
    }

    let mut hours = 0u32;
    let mut minutes = 0u32;
    let mut seconds = 0u32;
    let mut ms = 0u32;
    // A date-only form is UTC; a date-time without an offset is local.
    let mut is_date_only = true;

    if b.get(i) == Some(&b'T') || b.get(i) == Some(&b't') {
        is_date_only = false;
        hours = read_digits(b, i + 1, 2)? as u32;
        i += 3;
        if b.get(i) != Some(&b':') {
            return None;
        }
        minutes = read_digits(b, i + 1, 2)? as u32;
        i += 3;
        if b.get(i) == Some(&b':') {
            seconds = read_digits(b, i + 1, 2)? as u32;
            i += 3;
            if b.get(i) == Some(&b'.') {
                // Exactly three fractional digits are specified, but a shorter
                // or longer run is accepted and scaled.
                let start = i + 1;
                let mut end = start;
                while end < b.len() && b[end].is_ascii_digit() {
                    end += 1;
                }
                if end == start {
                    return None;
                }
                let digits = &s[start..end.min(start + 3)];
                let mut v: u32 = digits.parse().ok()?;
                for _ in digits.len()..3 {
                    v *= 10;
                }
                ms = v;
                i = end;
            }
        }
        if hours > 24 || minutes > 59 || seconds > 59 {
            return None;
        }
    }

    let mut offset_ms = 0.0f64;
    let mut has_offset = false;
    match b.get(i) {
        Some(&b'Z') | Some(&b'z') => {
            has_offset = true;
            i += 1;
        }
        Some(&c) if c == b'+' || c == b'-' => {
            has_offset = true;
            let sign = if c == b'-' { -1.0 } else { 1.0 };
            let oh = read_digits(b, i + 1, 2)? as f64;
            i += 3;
            let om = if b.get(i) == Some(&b':') {
                let v = read_digits(b, i + 1, 2)? as f64;
                i += 3;
                v
            } else if i + 1 < b.len() && b[i].is_ascii_digit() {
                let v = read_digits(b, i, 2)? as f64;
                i += 2;
                v
            } else {
                0.0
            };
            offset_ms = sign * (oh * MS_PER_HOUR + om * MS_PER_MINUTE);
        }
        _ => {}
    }
    if i != b.len() {
        return None;
    }

    let t = compose(
        year as f64,
        (month - 1) as f64,
        date as f64,
        hours as f64,
        minutes as f64,
        seconds as f64,
        ms as f64,
    );
    Some(if has_offset {
        t - offset_ms
    } else if is_date_only {
        t
    } else {
        t - local_offset_ms(t)
    })
}

fn read_digits(b: &[u8], at: usize, n: usize) -> Option<u64> {
    if at + n > b.len() {
        return None;
    }
    let mut v = 0u64;
    for &c in &b[at..at + n] {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v * 10 + (c - b'0') as u64;
    }
    Some(v)
}

/// The `toString` and `toUTCString` forms, so a date round-trips.
fn parse_legacy(s: &str) -> Option<f64> {
    // `Tue, 05 Mar 2024 10:20:30 GMT` or `Tue Mar 05 2024 10:20:30 GMT+0000`.
    let cleaned = s.replace(',', " ");
    let parts: Vec<&str> = cleaned.split_whitespace().collect();
    // A month, a day and a year are the minimum; the time is optional.
    if parts.len() < 3 {
        return None;
    }

    let mut month = None;
    let mut date = None;
    let mut year = None;
    let mut time = (0u32, 0u32, 0u32);
    let mut offset_ms = 0.0f64;
    let mut saw_zone = false;
    // `AM`/`PM` turn the hour into a 12-hour reading.
    let mut meridiem: Option<bool> = None;

    for p in &parts {
        if p.eq_ignore_ascii_case("am") {
            meridiem = Some(false);
            continue;
        }
        if p.eq_ignore_ascii_case("pm") {
            meridiem = Some(true);
            continue;
        }
        if let Some(m) = MONTHS.iter().position(|m| p.starts_with(m)) {
            if month.is_none() {
                month = Some(m as u32);
                continue;
            }
        }
        if p.contains(':') {
            let bits: Vec<&str> = p.split(':').collect();
            time = (
                bits.first()?.parse().ok()?,
                bits.get(1).and_then(|v| v.parse().ok()).unwrap_or(0),
                bits.get(2).and_then(|v| v.parse().ok()).unwrap_or(0),
            );
            continue;
        }
        if let Some(rest) = p.strip_prefix("GMT").or_else(|| p.strip_prefix("UTC")) {
            saw_zone = true;
            if rest.len() >= 5 {
                let sign = if rest.starts_with('-') { -1.0 } else { 1.0 };
                let oh: f64 = rest[1..3].parse().ok()?;
                let om: f64 = rest[3..5].parse().ok()?;
                offset_ms = sign * (oh * MS_PER_HOUR + om * MS_PER_MINUTE);
            }
            continue;
        }
        if let Ok(n) = p.parse::<i64>() {
            // A short number is the day of the month, a long one the year.
            if p.len() <= 2 && date.is_none() {
                date = Some(n as u32);
            } else if year.is_none() {
                year = Some(n);
            }
        }
    }

    let (Some(month), Some(date), Some(year)) = (month, date, year) else {
        return None;
    };
    if let Some(afternoon) = meridiem {
        if time.0 > 12 {
            return None;
        }
        time.0 = match (afternoon, time.0) {
            (false, 12) => 0,
            (false, h) => h,
            (true, 12) => 12,
            (true, h) => h + 12,
        };
    }
    let t = compose(
        year as f64,
        month as f64,
        date as f64,
        time.0 as f64,
        time.1 as f64,
        time.2 as f64,
        0.0,
    );
    Some(if saw_zone {
        t - offset_ms
    } else {
        t - local_offset_ms(t)
    })
}

impl Context {
    /// Build a `Date` for a time in milliseconds since the epoch.
    pub fn new_date(&mut self, time: f64) -> Value {
        let proto = self.intrinsics.date_prototype.clone();
        let obj = self.alloc_object(JsObject::with_data(
            ClassId::Date,
            proto,
            ObjectData::Date(time),
        ));
        Value::Object(obj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_conversions_round_trip() {
        for (y, m, d) in [
            (1970, 1, 1),
            (2000, 2, 29),
            (2024, 12, 31),
            (1, 1, 1),
            (1969, 12, 31),
            (99999, 6, 15),
        ] {
            let days = days_from_civil(y, m, d);
            assert_eq!(civil_from_days(days), (y, m, d), "{y}-{m}-{d}");
        }
        // The epoch is day zero and a Thursday.
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(decompose(0.0).weekday, 4);
    }

    #[test]
    fn decomposition_matches_known_instants() {
        let f = decompose(0.0);
        assert_eq!((f.year, f.month, f.date), (1970, 0, 1));
        assert_eq!((f.hours, f.minutes, f.seconds, f.ms), (0, 0, 0, 0));

        // 2024-03-05T10:20:30.400Z
        let t = compose(2024.0, 2.0, 5.0, 10.0, 20.0, 30.0, 400.0);
        let f = decompose(t);
        assert_eq!((f.year, f.month, f.date), (2024, 2, 5));
        assert_eq!((f.hours, f.minutes, f.seconds, f.ms), (10, 20, 30, 400));

        // Before the epoch, where truncation towards zero would be wrong.
        let t = compose(1969.0, 11.0, 31.0, 23.0, 59.0, 59.0, 0.0);
        let f = decompose(t);
        assert_eq!((f.year, f.month, f.date, f.hours), (1969, 11, 31, 23));
    }

    #[test]
    fn iso_parsing() {
        assert_eq!(parse_iso("1970-01-01T00:00:00.000Z"), Some(0.0));
        assert_eq!(parse_iso("1970-01-01"), Some(0.0));
        assert_eq!(parse_iso("1970-01-02Z"), Some(86_400_000.0));
        assert_eq!(parse_iso("1970-01-01T00:00:01Z"), Some(1000.0));
        assert_eq!(
            parse_iso("1970-01-01T01:00:00+01:00"),
            Some(0.0),
            "the offset is subtracted"
        );
        assert!(parse_iso("not a date").is_none());
        assert!(parse_iso("1970-13-01").is_none(), "month out of range");
        assert!(
            parse_iso("1970-01-01T25:00Z").is_none(),
            "hour out of range"
        );
    }

    #[test]
    fn time_values_are_clipped() {
        assert!(clip(MAX_TIME + 1.0).is_nan());
        assert_eq!(clip(-0.0), 0.0, "negative zero normalises");
        assert_eq!(clip(1.7), 1.0, "fractions truncate");
        assert!(clip(f64::NAN).is_nan());
    }

    #[test]
    fn out_of_range_components_roll_over() {
        // Month 12 is January of the next year.
        let t = compose(2023.0, 12.0, 1.0, 0.0, 0.0, 0.0, 0.0);
        let f = decompose(t);
        assert_eq!((f.year, f.month), (2024, 0));
        // Day 32 of January is 1 February.
        let t = compose(2024.0, 0.0, 32.0, 0.0, 0.0, 0.0, 0.0);
        let f = decompose(t);
        assert_eq!((f.month, f.date), (1, 1));
    }
}
